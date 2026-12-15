//! K-4 review of the "confident wrong through real channels" fixes: plain-spectrum lines that
//! are no FSK pair (a residual carrier with a spur, the frame comb of periodic data) neither
//! withhold a PSK's confirmation nor halve its support.

mod k4t_common;
mod k_common;

use k_common::*;
use sa_analysis::classify::{ClassifyResult, GUESS_CAP, SignalClass};
use sa_core::Samples;

fn samples(s: &sa_core::Signal) -> Vec<f32> {
    match &s.samples {
        Samples::Real(v) => v.to_vec(),
        Samples::Complex(_) => panic!("real expected"),
    }
}

fn no_fsk_tones(r: &ClassifyResult, what: &str) {
    for x in &r.ranked {
        assert!(
            !x.evidence
                .iter()
                .any(|e| e.starts_with("plain spectrum: two switching")),
            "{what}: {}: {:?}",
            x.label,
            x.evidence
        );
    }
    for x in r
        .ranked
        .iter()
        .filter(|x| matches!(x.class, SignalClass::Fsk2 | SignalClass::Mfsk))
    {
        assert!(x.confidence <= GUESS_CAP + 1e-9, "{what}: {}", summary(r));
    }
}

/// BPSK 1200 Bd at 1800 Hz with a residual carrier and a spur at 2400 Hz (Br/2 apart, the
/// spacing of an integer-index FSK's tones): two steady lines, no switching FSK pair.
#[test]
fn bpsk_with_residual_carrier_and_spur_has_no_fsk_tones() {
    let sr = 8000.0;
    let s = make(&[
        "bpsk", "--sr", "8000", "--freq", "1800", "--baud", "1200", "--pulse", "rrc", "--alpha",
        "0.35", "--dur", "6", "--snr", "25", "--seed", "7",
    ]);
    let mut v = samples(&s);
    let rms = (v.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / v.len() as f64).sqrt();
    for (i, x) in v.iter_mut().enumerate() {
        let t = i as f64 / sr;
        let add = 0.25 * rms * (2.0 * std::f64::consts::PI * 1800.0 * t).cos()
            + 0.25 * rms * (2.0 * std::f64::consts::PI * 2400.0 * t + 0.3).cos();
        *x += add as f32;
    }
    let r = auto(&real(v, sr));
    println!("{}", summary(&r));
    no_fsk_tones(&r, "carrier + spur");
}

/// An 8-PSK at 2400 Bd whose 256-symbol frames start with the same 80 symbols (a serial-tone
/// modem's probe, a 9.375 Hz line comb that contains every k·Br/2): no FSK tones.
#[test]
fn psk8_with_a_frame_comb_has_no_fsk_tones() {
    // 9600 Hz: 4 samples per symbol, a frame of 1024 samples; 1800 Hz is 192 carrier cycles
    // per frame, so a probe copied from another record keeps the carrier phase.
    let args = |seed: &'static str, dur: &'static str| {
        make(&[
            "psk", "--order", "8", "--sr", "9600", "--freq", "1800", "--baud", "2400", "--pulse",
            "rrc", "--alpha", "0.35", "--dur", dur, "--seed", seed,
        ])
    };
    let probe = samples(&args("11", "0.2"));
    let mut v = samples(&args("12", "8"));
    for frame in v.chunks_mut(1024) {
        let n = frame.len().min(320);
        frame[..n].copy_from_slice(&probe[..n]);
    }
    let r = auto(&noisy(&real(v, 9600.0), 25.0, 3));
    println!("{}", summary(&r));
    no_fsk_tones(&r, "frame comb");
    for x in r
        .ranked
        .iter()
        .filter(|x| !matches!(x.class, SignalClass::Psk | SignalClass::Unknown))
    {
        assert!(x.confidence <= GUESS_CAP + 1e-9, "{}", summary(&r));
    }
}

/// A selection inside the flat top of a wide RRC QPSK (2400 Bd at 2000 Hz, α 0.1 / 0.2) looks
/// like a receiver's noise passband: the floor is raised with steep skirts. It is named, never
/// confirmed noise.
#[test]
fn flat_top_of_a_wide_signal_is_no_confirmed_noise() {
    for (alpha, snr, seed) in [("0.1", "40", "1"), ("0.2", "25", "7"), ("0.1", "40", "8")] {
        let s = make(&[
            "qpsk", "--sr", "8000", "--freq", "2000", "--baud", "2400", "--pulse", "rrc",
            "--alpha", alpha, "--snr", snr, "--dur", "10", "--seed", seed,
        ]);
        let r = in_band(&s, 1600.0, 2400.0);
        println!("α {alpha}: {}", summary(&r));
        for x in r.ranked.iter().filter(|x| x.class == SignalClass::Noise) {
            assert!(
                x.confidence <= GUESS_CAP + 1e-9,
                "α {alpha}: {}",
                summary(&r)
            );
            assert!(
                x.evidence.iter().any(|e| e.contains("flat passband")),
                "α {alpha}: {:?}",
                x.evidence
            );
        }
    }
}

/// RRC QPSK / PSK-8 at 2400 Bd sampled at 9600 Hz with the carrier at 1800 Hz (4 samples per
/// symbol, X² and X⁴ lines on multiples of Br): the right class or a guess, never another
/// class confidently.
#[test]
fn rrc_psk_at_2400_bd_and_9600_hz_is_never_confidently_wrong() {
    for (kind, n) in [("qpsk", 4u32), ("psk8", 8)] {
        let mut args: Vec<&str> = if kind == "qpsk" {
            vec!["qpsk"]
        } else {
            vec!["psk", "--order", "8"]
        };
        args.extend([
            "--sr", "9600", "--freq", "1800", "--baud", "2400", "--pulse", "rrc", "--alpha",
            "0.35", "--dur", "6", "--snr", "20", "--seed", "5",
        ]);
        let r = auto(&make(&args));
        println!("{kind}: {}", summary(&r));
        let top = &r.ranked[0];
        if top.confidence > GUESS_CAP {
            assert_eq!(top.class, SignalClass::Psk, "{kind}: {}", summary(&r));
            assert_eq!(r.params.n_ary, Some(n), "{kind}: {}", summary(&r));
        }
    }
}

/// Continuous-phase MFSK whose symbols are drawn with the probabilities `p` (tone k at
/// `fc + (k − (m − 1)/2)·sp`).
fn mfsk_usage(sr: f64, fc: f64, sp: f64, br: f64, p: &[f64], secs: f64, seed: u64) -> Vec<f32> {
    let mut r = sa_gen::Rng::new(seed);
    let m = p.len();
    let n = (secs * sr) as usize;
    let spsym = sr / br;
    let mut out = Vec::with_capacity(n);
    let (mut ph, mut sym, mut next) = (0.0f64, 0usize, 0.0f64);
    for i in 0..n {
        if i as f64 >= next {
            let u = r.uniform();
            let mut acc = 0.0;
            sym = m - 1;
            for (k, &q) in p.iter().enumerate() {
                acc += q;
                if u < acc {
                    sym = k;
                    break;
                }
            }
            next += spsym;
        }
        let f = fc + (sym as f64 - (m as f64 - 1.0) / 2.0) * sp;
        out.push((0.5 * ph.cos()) as f32);
        ph = (ph + std::f64::consts::TAU * f / sr) % std::f64::consts::TAU;
    }
    out
}

/// Reviewer round 4: an MFSK-4 whose symbols are used unequally (outer or inner tones 2.3 or
/// 4 times as often as the others, h = 1 and h = 2) is no confident FSK-2: a rare symbol
/// dwells a whole symbol on its tone, a transition does not.
#[test]
fn mfsk4_with_unequal_usage_is_no_confident_fsk2() {
    let mut cases = Vec::new();
    let mut seed = 900u64;
    for (br, sr) in [(100.0, 8000.0), (300.0, 48000.0)] {
        for h in [1.0, 2.0] {
            for p in [
                [0.35, 0.15, 0.15, 0.35],
                [0.15, 0.35, 0.35, 0.15],
                [0.4, 0.1, 0.1, 0.4],
                [0.1, 0.4, 0.4, 0.1],
            ] {
                seed += 1;
                let sp = h * br;
                let v = mfsk_usage(sr, 1800.0, sp, br, &p, 6.0, seed);
                cases.push((
                    format!("MFSK-4 {p:?} {br} Bd h {h} sr {sr}"),
                    k4t_common::Truth::fsk(4, br, sp),
                    noisy(&real(v, sr), 25.0, seed),
                ));
            }
        }
    }
    let fails = k4t_common::sweep(cases);
    assert!(
        fails.is_empty(),
        "{} failures:\n{}",
        fails.len(),
        fails.join("\n")
    );
}

/// `y[n] = x[n] + g·x[n−d]`.
fn echo(s: &sa_core::Signal, d: usize, g: f32) -> sa_core::Signal {
    let x = samples(s);
    let y: Vec<f32> = (0..x.len())
        .map(|n| x[n] + if n >= d { g * x[n - d] } else { 0.0 })
        .collect();
    real(y, s.info.sample_rate)
}

fn fsk2_candidate(r: &ClassifyResult) -> &sa_analysis::classify::Ranked {
    r.ranked
        .iter()
        .find(|x| x.class == SignalClass::Fsk2)
        .unwrap_or_else(|| panic!("no FSK-2: {}", summary(r)))
}

/// AOF reads the passes between the two tones of a clean FSK-2 (50 Bd, shift 75 Hz, 24 kHz) as
/// three in-between "tones", each 4 % of the blocks and a third of a symbol long at most:
/// plain transitions, dropped, and the FSK-2 is confirmed.
#[test]
fn fsk2_with_plain_transitions_dropped_is_confirmed() {
    let s = make(&[
        "fsk", "--levels", "2", "--baud", "50", "--shift", "75", "--sr", "24000", "--freq", "2344",
        "--dur", "4", "--seed", "1542",
    ]);
    for seed in [1u64, 2, 3] {
        let r = auto(&noisy(&s, 17.5, seed));
        let x = fsk2_candidate(&r);
        assert_eq!(r.class, SignalClass::Fsk2, "seed {seed}: {}", summary(&r));
        assert!(r.confidence > GUESS_CAP, "seed {seed}: {}", summary(&r));
        assert!(
            x.evidence.iter().any(|e| e.contains("transitions of")),
            "seed {seed}: {:?}",
            x.evidence
        );
    }
}

/// An FSK-2 (75 Bd, shift 225 Hz) through an echo of 14 ms: AOF's two outer "tones" are
/// dropped, one of them dwelling about 0.4 of a symbol — between the confirmation bound (0.35)
/// and the drop bound (0.5): the two-tone reading stays a guess.
#[test]
fn fsk2_with_longer_dropped_tones_stays_a_guess() {
    let s = make(&[
        "fsk", "--levels", "2", "--baud", "75", "--shift", "225", "--sr", "22050", "--freq",
        "2282", "--dur", "4", "--seed", "2348",
    ]);
    let r = auto(&noisy(&echo(&s, 312, 0.53), 16.5, 2348));
    let x = fsk2_candidate(&r);
    assert!(x.confidence <= GUESS_CAP + 1e-9, "{}", summary(&r));
    assert!(
        x.evidence.iter().any(|e| e.contains("reduced tone set")),
        "{:?}",
        x.evidence
    );
    assert!(
        r.class == SignalClass::Fsk2 || r.confidence <= GUESS_CAP + 1e-9,
        "{}",
        summary(&r)
    );
}
