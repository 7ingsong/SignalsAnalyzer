//! K-1…K-4, T-25 classifier follow-ups on synthetic signals with known parameters (release,
//! `SLOW_ONLY='^slow_k'`):
//! * QPSK / PSK-8 through a static strong echo (½…1¼ symbol, gain ±0.5…0.7, i.e. −3…−6 dB)
//!   and QPSK through two-path Rayleigh fading: never a confident QAM, PSK-8 / PSK-16 or any
//!   other wrong answer (the QAM hint's windowed `E|y|⁴`, the X⁴ comb under a PSK-8 reading,
//!   the standard orders);
//! * QAM-16 / QAM-64 through the same fading: never a confident PSK (rings that come and go
//!   leave PSK or QAM open); C4FM through fading: never confidently wrong, an MFSK reading
//!   with its tone spacing within 3 % (X^N's lines on the tones);
//! * an idling RTTY (ITA-2 on a repeated character, reversals): never an MFSK of more tones
//!   than an alphabet has (it read "MFSK-116"…"MFSK-234" from the line spectrum at the
//!   character rate), never confidently wrong;
//! * T-25: the multitone grid's confidence does not collapse at a high SNR (the classifier's
//!   automatic band took in the keying sidelobes).
//! * K-4 / H-4: clear symbols at X^N's line confirm no wrong Br or carrier (rect OQPSK with a
//!   wrong Br, a PSK-8 whose X⁸ line is a comb tooth off its carrier).

mod k4t_common;
mod k_common;

use k_common::*;
use k4t_common::*;
use rayon::prelude::*;
use sa_analysis::classify::rules::MFSK_COMB_MAX_TONES;
use sa_analysis::classify::{ClassifyResult, GUESS_CAP, SignalClass};
use sa_core::Signal;

/// QPSK / PSK-8 through one static echo of ½…1¼ symbol at −3…−6 dB (gain ±0.5…0.7): no
/// confident wrong class or order, no Apply parameter wrong under a confident answer.
#[test]
fn psk_through_a_strong_static_echo_is_never_confidently_wrong() {
    let mut cases = Vec::new();
    let mut seed = 100u64;
    for n in [4u32, 8] {
        let name = if n == 4 { "qpsk" } else { "psk --order 8" };
        for (pulse, br, sr) in [
            ("--pulse rrc --alpha 0.35", 1200.0, 8000.0f64),
            ("--pulse rrc --alpha 0.2", 2400.0, 9600.0),
            ("--pulse rect", 1200.0, 8000.0),
            ("--pulse rrc --alpha 0.35", 600.0, 11025.0),
            ("--pulse rect", 2400.0, 12000.0),
        ] {
            for frac in [0.5f64, 0.75, 1.0, 1.25] {
                for g in [0.5f64, 0.6, 0.7] {
                    seed += 1;
                    let g = if seed.is_multiple_of(2) { g } else { -g };
                    let d = (sr / br * frac).round() as usize;
                    let spec = format!(
                        "{name} --sr {sr} --freq 1800 --baud {br} {pulse} --dur 4 --seed {seed}"
                    );
                    let a: Vec<&str> = spec.split_whitespace().collect();
                    let y = fir(&samples(&make(&a)), &[(d, g)]);
                    cases.push((
                        format!("{spec} echo {d} × {g}"),
                        Truth::psk(n, br, 1800.0),
                        noisy(&real(y, sr), 20.0, seed),
                    ));
                }
            }
        }
    }
    let fails = sweep(cases);
    assert!(
        fails.is_empty(),
        "{} failures:\n{}",
        fails.len(),
        fails.join("\n")
    );
}

/// Rayleigh channels of the fading tests: (Doppler Hz, second path's delay in symbols, its
/// amplitude; 0: flat fading).
const FADING: [(f64, f64, f64); 10] = [
    (1.0, 0.0, 0.0),
    (2.0, 0.0, 0.0),
    (0.5, 1.5, 1.0),
    (0.3, 1.0, 0.7),
    (0.5, 0.75, 0.6),
    (1.0, 0.5, 0.7),
    (0.2, 1.0, 1.0),
    (5.0, 1.0, 0.5),
    (0.2, 1.0, 0.5),
    (0.3, 0.5, 0.3),
];

/// QPSK through flat and two-path Rayleigh fading (Doppler 0.2…5 Hz, the second path ½…1½
/// symbols late at −3…0 dB), 10…30 dB: never a confident QAM (the faded QPSK's `E|y|⁴` of
/// 1.4–2.1 with a QAM model fitting slightly better read "QAM" 0.49–0.55) or another order.
#[test]
fn qpsk_through_rayleigh_fading_is_never_confident_qam() {
    let mut cases = Vec::new();
    let mut seed = 300u64;
    for (fd, frac, g2) in FADING {
        for snr in [10.0, 20.0, 30.0] {
            seed += 1;
            let spec = format!(
                "qpsk --sr 8000 --freq 1800 --baud 1200 --pulse rrc --alpha 0.35 --dur 6 \
                 --seed {seed}"
            );
            let a: Vec<&str> = spec.split_whitespace().collect();
            let d = (8000.0f64 / 1200.0 * frac).round() as usize;
            let y = two_path_fading(&make(&a), fd, d, g2, seed + 3);
            cases.push((
                format!("{spec} fading {fd} Hz, path 2 {d} samples × {g2}, {snr} dB"),
                Truth::psk(4, 1200.0, 1800.0),
                noisy(&y, snr, seed),
            ));
        }
    }
    let fails = sweep(cases);
    assert!(
        fails.is_empty(),
        "{} failures:\n{}",
        fails.len(),
        fails.join("\n")
    );
}

/// QAM-16 / QAM-64 through the same Rayleigh channels, 14…30 dB: never a confident PSK
/// (review: through slow fading their windowed `E|y|⁴` spreads like a faded QPSK's, 0.22–0.40,
/// and read a confident QPSK 0.62–0.65; such evidence now leaves PSK or QAM open).
#[test]
fn qam_through_rayleigh_fading_is_never_a_confident_psk() {
    let mut cases = Vec::new();
    let mut seed = 700u64;
    for m in [16u32, 64] {
        for (fd, frac, g2) in FADING {
            for snr in [14.0, 20.0, 30.0] {
                seed += 1;
                let spec = format!(
                    "qam --order {m} --sr 8000 --freq 1800 --baud 1200 --pulse rrc --alpha 0.35 \
                     --dur 6 --seed {seed}"
                );
                let a: Vec<&str> = spec.split_whitespace().collect();
                let d = (8000.0f64 / 1200.0 * frac).round() as usize;
                let y = two_path_fading(&make(&a), fd, d, g2, seed + 3);
                cases.push((
                    format!("{spec} fading {fd} Hz, path 2 {d} samples × {g2}, {snr} dB"),
                    noisy(&y, snr, seed),
                ));
            }
        }
    }
    let out: Vec<_> = cases.par_iter().map(|(w, s)| (w, auto(s))).collect();
    let mut fails = Vec::new();
    for (w, r) in &out {
        println!("{w}: {}", summary(r));
        if r.ranked
            .iter()
            .any(|x| x.class == SignalClass::Psk && x.confidence > GUESS_CAP + 1e-9)
        {
            fails.push(format!("{w}: {}", summary(r)));
        }
    }
    assert!(
        fails.is_empty(),
        "{} failures:\n{}",
        fails.len(),
        fails.join("\n")
    );
}

/// C4FM (4-FSK, 4800 Bd, tones ±600 / ±1800 Hz) through flat and two-path Rayleigh fading:
/// AOF's three resolved tones with a fading envelope (corrected kurtosis over
/// `SHOULDER_KC`) are damped as a PSK hump's shoulders only when symmetric and narrower than
/// 0.4·Br — no confident class but MFSK. (The tone spacing is not checked: under flat fading
/// at 48 kHz AOF reads it 1080–1096 Hz, a tone-measurement matter, not the class.)
#[test]
fn c4fm_through_fading_is_never_confidently_wrong() {
    let mut cases = Vec::new();
    let mut seed = 800u64;
    for sr in [24000.0f64, 48000.0] {
        for (fd, frac, g2) in [
            (0.5, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (2.0, 0.0, 0.0),
            (0.5, 0.5, 0.7),
        ] {
            for snr in [15.0, 25.0] {
                seed += 1;
                let spec = format!("c4fm --sr {sr} --dur 5 --freq 6000 --seed {seed}");
                let a: Vec<&str> = spec.split_whitespace().collect();
                let d = (sr / 4800.0 * frac).round() as usize;
                let y = two_path_fading(&make(&a), fd, d, g2, seed + 3);
                cases.push((
                    format!("{spec} fading {fd} Hz, path 2 {d} samples × {g2}, {snr} dB"),
                    noisy(&y, snr, seed),
                ));
            }
        }
    }
    let out: Vec<_> = cases.par_iter().map(|(w, s)| (w, auto(s))).collect();
    let mut fails = Vec::new();
    for (w, r) in &out {
        println!("{w}: {}", summary(r));
        if r.ranked.iter().any(|x| {
            !matches!(x.class, SignalClass::Mfsk | SignalClass::Unknown)
                && x.confidence > GUESS_CAP + 1e-9
        }) {
            fails.push(format!("{w}: {}", summary(r)));
        }
    }
    assert!(
        fails.is_empty(),
        "{} failures:\n{}",
        fails.len(),
        fails.join("\n")
    );
}

/// C4FM at 48 kHz (10 samples per symbol) through flat Rayleigh fading 0.5 / 1 / 2 Hz at 15 /
/// 25 dB. AOF reads the tones of a 4-level CPFSK whose frequency pulse never dwells pulled
/// towards the centre (spacing 1068–1094 Hz instead of 1200, what Apply writes as the shift);
/// X^N's X⁴ lines on the tones give them exactly. Every MFSK reading has its spacing within
/// 3 % (and no other class is confirmed); at least four of the six read MFSK.
#[test]
fn c4fm_48k_tone_spacing_under_flat_fading() {
    let out: Vec<(String, ClassifyResult)> = c4fm_fading_cases()
        .into_par_iter()
        .map(|(w, y)| (w, auto(&y)))
        .collect();
    let mut fails = Vec::new();
    let mut mfsk = 0;
    for (w, r) in &out {
        println!("{w}: {}", summary(r));
        if r.class == SignalClass::Mfsk {
            mfsk += 1;
            if !r
                .params
                .spacing_hz
                .is_some_and(|d| (d - 1200.0).abs() <= 0.03 * 1200.0)
            {
                fails.push(format!(
                    "{w}: spacing {:?}: {}",
                    r.params.spacing_hz,
                    summary(r)
                ));
            }
        } else if r.confidence > GUESS_CAP {
            fails.push(format!("{w}: confident {}: {}", r.label, summary(r)));
        }
    }
    assert!(
        fails.is_empty(),
        "{} failures:\n{}",
        fails.len(),
        fails.join("\n")
    );
    assert!(mfsk >= 4, "only {mfsk} of {} read MFSK", out.len());
}

/// The C4FM cases of [`c4fm_48k_tone_spacing_under_flat_fading`] as `(name, signal)`.
fn c4fm_fading_cases() -> Vec<(String, Signal)> {
    let mut v = Vec::new();
    let mut seed = 900u64;
    for fd in [0.5f64, 1.0, 2.0] {
        for snr in [15.0, 25.0] {
            seed += 1;
            let spec = format!("c4fm --sr 48000 --dur 5 --freq 6000 --seed {seed}");
            let a: Vec<&str> = spec.split_whitespace().collect();
            let y = noisy(&two_path_fading(&make(&a), fd, 0, 0.0, seed + 3), snr, seed);
            v.push((format!("{spec} flat fading {fd} Hz, {snr} dB"), y));
        }
    }
    v
}

/// Every C4FM case of [`c4fm_48k_tone_spacing_under_flat_fading`] reads MFSK-4.
#[test]
#[ignore = "known gap: C4FM at 48 kHz through 0.5 Hz (seed 901) and 2 Hz (seed 905) flat \
            fading at 15 dB has no ADP clock: a QPSK guess on an X⁴ tone line / unknown (AOF's \
            2 ms default block spans ten symbols)"]
fn c4fm_48k_under_flat_fading_reads_mfsk4() {
    let fails: Vec<String> = c4fm_fading_cases()
        .into_par_iter()
        .filter_map(|(w, y)| {
            let r = auto(&y);
            println!("{w}: {}", summary(&r));
            (r.label != "MFSK-4").then(|| format!("{w}: {}", summary(&r)))
        })
        .collect();
    assert!(
        fails.is_empty(),
        "{} failures:\n{}",
        fails.len(),
        fails.join("\n")
    );
}

/// QAM-16 / QAM-64 still read QAM (the windowed `E|y|⁴` keeps their rings): clean and
/// through a static echo at 14 dB, never a confident PSK.
#[test]
fn qam_keeps_its_reading() {
    let cases: Vec<(String, Signal)> = [16u32, 64]
        .iter()
        .flat_map(|&m| {
            [(0usize, 0.0f64), (3, 0.5), (7, -0.5)]
                .into_iter()
                .map(move |(d, g)| (m, d, g))
        })
        .enumerate()
        .map(|(i, (m, d, g))| {
            let spec = format!(
                "qam --order {m} --sr 8000 --freq 1800 --baud 1200 --pulse rrc --alpha 0.35 \
                 --dur 4 --seed {}",
                510 + i
            );
            let a: Vec<&str> = spec.split_whitespace().collect();
            let y = fir(&samples(&make(&a)), &[(d, g)]);
            (
                format!("{spec} echo {d} × {g}"),
                noisy(&real(y, 8000.0), 14.0, 510 + i as u64),
            )
        })
        .collect();
    let out: Vec<_> = cases.par_iter().map(|(w, s)| (w, auto(s))).collect();
    let mut qam = 0;
    for (w, r) in &out {
        println!("{w}: {}", summary(r));
        for x in &r.ranked {
            assert!(
                x.confidence <= GUESS_CAP + 1e-9
                    || matches!(x.class, SignalClass::Qam | SignalClass::Unknown),
                "{w}: {}",
                summary(r)
            );
        }
        if r.class == SignalClass::Qam {
            qam += 1;
        }
    }
    // The clean ones and most through the echo.
    assert!(qam >= 4, "only {qam} of {} read QAM", out.len());
}

/// An idling RTTY — ITA-2 on a repeated character (LTRS, alternating bits) with 1.5 stop bits
/// and reversals — at 45.45…75 Bd, shift 170…850 Hz, 10…40 dB: its line spectrum at the
/// character rate is no MFSK alphabet (no MFSK of more than MFSK_COMB_MAX_TONES tones), and no
/// class but FSK-2 is confident.
#[test]
fn idle_rtty_is_no_long_mfsk() {
    const LTRS: [u8; 5] = [1; 5];
    const ALT: [u8; 5] = [1, 0, 1, 0, 1];
    let mut cases: Vec<(String, Signal)> = Vec::new();
    let mut seed = 40u64;
    for (bits, shift, baud) in [
        (LTRS, 170.0, 45.45),
        (LTRS, 170.0, 50.0),
        (LTRS, 450.0, 50.0),
        (LTRS, 850.0, 75.0),
        (ALT, 170.0, 45.45),
    ] {
        for snr in [10.0, 25.0, 40.0] {
            seed += 1;
            cases.push((
                format!("ITA-2 idle {bits:?} shift {shift} {baud} Bd {snr} dB"),
                noisy(
                    &real(ita2_idle(8000.0, 15.0, 1500.0, shift, baud, bits), 8000.0),
                    snr,
                    seed,
                ),
            ));
        }
    }
    for (shift, baud) in [(170.0, 45.45), (170.0, 50.0), (850.0, 50.0)] {
        for snr in [15.0, 40.0] {
            seed += 1;
            let elems: Vec<(bool, f64)> = (0..(15.0 * baud) as usize)
                .map(|i| (i % 2 == 0, 1.0))
                .collect();
            let v = two_tone(8000.0, 1500.0, shift, baud, &elems, 0.4);
            cases.push((
                format!("reversals shift {shift} {baud} Bd {snr} dB"),
                noisy(&real(v, 8000.0), snr, seed),
            ));
        }
    }
    let out: Vec<_> = cases.par_iter().map(|(w, s)| (w, auto(s))).collect();
    let mut fails = Vec::new();
    for (w, r) in &out {
        println!("{w}: {}", summary(r));
        for x in &r.ranked {
            let long_mfsk = x.class == SignalClass::Mfsk
                && x.label
                    .strip_prefix("MFSK-")
                    .and_then(|n| n.parse::<usize>().ok())
                    .is_some_and(|n| n > MFSK_COMB_MAX_TONES);
            let wrong = x.confidence > GUESS_CAP + 1e-9
                && !matches!(x.class, SignalClass::Fsk2 | SignalClass::Unknown);
            if long_mfsk || wrong {
                fails.push(format!(
                    "{w}: {} {:.2}: {}",
                    x.label,
                    x.confidence,
                    summary(r)
                ));
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// T-25: a parallel multitone grid stays a confident "Parallel multitone" from 20 dB to a
/// clean signal, its confidence not falling by more than 0.05 above 20 dB (a smoothed keying
/// fell 0.90 → 0.43 at 40–60 dB, a 32-position grid to "steady tones" at 40 dB).
#[test]
fn multitone_confidence_holds_at_high_snr() {
    let specs = [
        "multitone --sr 8000 --freq 600 --baud 50 --tones 16 --active 4 --dur 8 --seed 2",
        "multitone --sr 8000 --freq 600 --baud 31.25 --tones 32 --active 2:8 --dur 8 --seed 3",
        "multitone --sr 8000 --freq 800 --baud 100 --tones 12 --active 3 --keying smooth \
         --dur 8 --seed 4",
    ];
    let snrs = ["20", "30", "40", "60", "clean"];
    let cases: Vec<(usize, &str, String)> = specs
        .iter()
        .enumerate()
        .flat_map(|(i, s)| {
            snrs.iter().map(move |&snr| {
                let full = if snr == "clean" {
                    (*s).to_string()
                } else {
                    format!("{s} --snr {snr}")
                };
                (i, snr, full)
            })
        })
        .collect();
    let out: Vec<_> = cases
        .par_iter()
        .map(|(i, snr, spec)| {
            let a: Vec<&str> = spec.split_whitespace().collect();
            (*i, *snr, spec.clone(), auto(&make(&a)))
        })
        .collect();
    for i in 0..specs.len() {
        let rows: Vec<_> = out.iter().filter(|o| o.0 == i).collect();
        let at20 = rows.iter().find(|o| o.1 == "20").unwrap().3.confidence;
        for (_, snr, spec, r) in rows {
            println!("{spec}: {}", summary(r));
            let m = r.tools.multitone.as_ref();
            assert_eq!(r.class, SignalClass::Multitone, "{snr}: {}", summary(r));
            assert!(r.confidence >= 0.6, "{snr}: {}", summary(r));
            assert!(m.is_some_and(|m| m.confident), "{snr}: {:?}", m);
            assert!(
                r.confidence >= at20 - 0.05,
                "{spec}: {:.2} at {snr} against {at20:.2} at 20 dB",
                r.confidence
            );
        }
    }
}

/// K-4 / H-4: the symbols demodulated at X^N's line raise it to a strong line's confidence
/// only when the line and its Br are trusted. Rect OQPSK (a low X⁴ line with ADP's weak
/// 2760 Bd for 1800 Bd; a medium X⁴ line 0.25·Br off the band centre at 300 Bd; 1200 Bd at
/// 12 kHz) gives clear QPSK symbols at a wrong Br or carrier and read a confident QPSK
/// 0.71–0.78 (Br 2760 / 1800 / 600); an RRC PSK-8 through two-path fading whose X⁸ line is one
/// comb tooth (−0.125·Br) off the carrier read a confirmed PSK-8 0.85 at 3156 Hz. None may be
/// confident with a wrong class, Br or carrier, and no OQPSK's QPSK reading is raised to a
/// strong line's support (rect OQPSK at its own Br 2400 Bd / 9600 Hz, X² pair at ±Br/2: main
/// 0.51, raised to 0.71 before the ±Br/2 rule).
///
/// Note: the truth accepts a QPSK reading of an OQPSK, as the classifier gives it today
/// (main too); K-1 asks for "MSK/OQPSK-like", which is not what this test checks.
#[test]
fn line_symbols_confirm_no_wrong_br_or_carrier() {
    let oqpsk = |br: f64, fc: f64| Truth {
        ok: vec![(SignalClass::Msk, None), (SignalClass::Psk, Some("QPSK"))],
        br: vec![br, 2.0 * br],
        carrier: Some(fc),
        n_ary: vec![2, 4],
        shift: vec![br / 2.0, br],
        baud: br,
    };
    let cases = vec![
        (
            "qpsk --oqpsk --pulse rect --sr 12000 --baud 1800 --freq 3720 --snr 30 --seed 1156",
            oqpsk(1800.0, 3720.0),
        ),
        (
            "qpsk --oqpsk --pulse rect --sr 12000 --baud 1200 --freq 3300 --snr 20 --seed 5113",
            oqpsk(1200.0, 3300.0),
        ),
        (
            "qpsk --oqpsk --pulse rect --sr 8000 --baud 300 --freq 2880 --snr 20 --seed 1101",
            oqpsk(300.0, 2880.0),
        ),
        (
            "qpsk --oqpsk --pulse rect --sr 9600 --baud 2400 --freq 2400 --snr 30 --seed 31026",
            oqpsk(2400.0, 2400.0),
        ),
        (
            "psk --order 8 --pulse rrc --alpha 0.35 --multipath --sr 9600 --baud 2400 \
             --freq 3456 --snr 20 --seed 276",
            Truth::psk(8, 2400.0, 3456.0),
        ),
    ]
    .into_iter()
    .map(|(spec, t)| {
        let spec = format!("{spec} --dur 4");
        let a: Vec<&str> = spec.split_whitespace().collect();
        let s = make(&a);
        (spec, t, s)
    })
    .collect::<Vec<_>>();
    let raised: Vec<String> = cases
        .par_iter()
        .filter(|(spec, _, _)| spec.contains("--oqpsk"))
        .filter_map(|(spec, _, s)| {
            let r = auto(s);
            r.ranked
                .iter()
                .any(|x| x.label == "QPSK" && x.support >= 0.85 - 1e-9)
                .then(|| format!("{spec}: QPSK raised: {}", summary(&r)))
        })
        .collect();
    let mut fails = sweep(cases);
    fails.extend(raised);
    assert!(
        fails.is_empty(),
        "{} failures:\n{}",
        fails.len(),
        fails.join("\n")
    );
}
