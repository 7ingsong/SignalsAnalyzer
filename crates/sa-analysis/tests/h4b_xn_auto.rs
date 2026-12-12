//! H-4 (and H-2), second round: the automatic n-Ary / carrier suggestion of the X^N search
//! (`involution::auto_with`) on signals that real recordings showed to be hard:
//!
//! * MSK / GMSK: the X² line pair 2·Fc ± Br/2 without a centre line is MSK/GMSK/OQPSK-like (also
//!   when the selection spans a gap between bursts), never a BPSK on one of the lines;
//! * FSK with h = 1 (shift = Br): the tones are lines of the plain spectrum and z² has a
//!   line at their midpoint: FSK-like, never a BPSK;
//! * BPSK / QPSK / 8-PSK whose data repeat a short frame (periodic data, as the probe frames
//!   of serial-tone modems): the X^N spectra are line combs, the carrier line still passes;
//! * a tone over a wideband noise-like signal: its removal leaves a residue whose X² line is
//!   no BPSK;
//! * bursty PSK (the selection spans gaps of noise).
//!
//! All signals are generated (`sa_gen`); no recordings.

use rayon::prelude::*;
use sa_analysis::involution::{self, AutoHarmonics, BrSource, Confidence, RejectReason};
use sa_core::{Samples, Selection, Signal};
use sa_dsp::no_progress;
use sa_gen::{Constellation, Pulse, ShapedExtra, ShapedParams};

fn make(args: &[&str]) -> Signal {
    let spec = sa_gen::GenSpec::parse_args(args).unwrap_or_else(|e| panic!("{args:?}: {e}"));
    let g = sa_gen::generate(&spec, &sa_gen::no_progress).unwrap();
    Signal::new(g.samples, g.sample_rate, "gen")
}

fn run(s: &Signal, band: (f64, f64), br: Option<f64>) -> AutoHarmonics {
    let sel = Selection::default().with_freq(band.0, band.1);
    involution::auto_with(s, &sel, br, &no_progress).unwrap()
}

fn summary(a: &AutoHarmonics) -> String {
    format!(
        "n_ary {:?} carrier {:?} confidence {:?} msk {:?} fsk {:?}; {}",
        a.n_ary,
        a.carrier,
        a.confidence,
        a.msk_like.map(|p| (p.carrier, p.br)),
        a.fsk_like,
        a.reasons().join(" | ")
    )
}

fn real(s: &Samples) -> Vec<f32> {
    match s {
        Samples::Real(x) => x.to_vec(),
        Samples::Complex(_) => panic!("real signal expected"),
    }
}

/// `x` with the samples of `[a, b)` (seconds) replaced by `noise` (the gap between bursts).
fn gate(x: &mut [f32], noise: &[f32], sr: f64, gaps: &[(f64, f64)]) {
    for &(a, b) in gaps {
        let (i, j) = ((a * sr) as usize, ((b * sr) as usize).min(x.len()));
        x[i..j].copy_from_slice(&noise[i..j]);
    }
}

/// White noise of RMS `amp` (a zero signal plus AWGN at the SNR that gives it).
fn noise(len: usize, amp: f32, seed: u64) -> Vec<f32> {
    let mut rng = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let mut next = || {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((rng >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    (0..len)
        .map(|_| {
            let (u, v) = (next(), next());
            (amp as f64 * (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()) as f32
        })
        .collect()
}

// ---------------------------------------------------------------------------------------
// MSK / GMSK
// ---------------------------------------------------------------------------------------

/// MSK and GMSK (B·T 0.5) at 1200 / 2400 Bd, 8000 / 11025 / 12000 Hz, carriers off the grid,
/// 15 dB, the H band wider than the signal, the Br given or not: MSK/GMSK/OQPSK-like with the
/// carrier at the pair's centre (within 0.5 Hz) and Br from the pair's spacing (1 %), no
/// n-Ary. One case spans a gap of noise between two bursts.
#[test]
fn msk_and_gmsk_pairs_are_msk_like() {
    let mut cases = Vec::new();
    for (sr, br, fc) in [
        (11025.0_f64, 1200.0_f64, 1812.06_f64),
        (12000.0, 1200.0, 1799.76),
        (8000.0, 2400.0, 1801.5),
    ] {
        for kind in ["msk", "gmsk"] {
            for gap in [false, true] {
                cases.push((kind, sr, br, fc, gap));
            }
        }
    }
    let out: Vec<_> = cases
        .par_iter()
        .flat_map_iter(|&(kind, sr, br, fc, gap)| {
            let (r, b, f) = (format!("{sr}"), format!("{br}"), format!("{fc}"));
            let mut s = make(&[
                kind, "--sr", &r, "--freq", &f, "--baud", &b, "--bt", "0.5", "--dur", "4", "--snr",
                "15", "--seed", "3",
            ]);
            if gap {
                let mut x = real(&s.samples);
                let n = noise(x.len(), 0.05, 9);
                gate(&mut x, &n, sr, &[(1.6, 2.4)]);
                s = Signal::new(Samples::Real(x.into()), sr, "gated");
            }
            let band = (fc - 1.3 * br, (fc + 1.3 * br).min(sr / 2.0 - 50.0));
            [None, Some(br)]
                .into_iter()
                .map(|given| {
                    let a = run(&s, band, given);
                    let what = format!(
                        "{kind} sr {sr} Br {br} Fc {fc} gap {gap} given {}: {}",
                        given.is_some(),
                        summary(&a)
                    );
                    (fc, br, what, a)
                })
                .collect::<Vec<_>>()
        })
        .collect();
    for (fc, br, what, a) in &out {
        eprintln!("{what}");
        assert_eq!(a.n_ary, None, "{what}");
        let p = a.msk_like.unwrap_or_else(|| panic!("MSK-like: {what}"));
        assert!((p.carrier - fc).abs() < 0.5, "{what}");
        assert!((p.br - br).abs() < 0.01 * br, "{what}");
        assert!(a.verdict().starts_with("MSK/GMSK/OQPSK-like"), "{what}");
        assert!(
            a.br.is_some_and(|b| b.source == BrSource::LinePair),
            "{what}"
        );
    }
}

// ---------------------------------------------------------------------------------------
// FSK with an integer index
// ---------------------------------------------------------------------------------------

/// FSK-2 with h = 1 (shift = Br: 800 Bd / 800 Hz, 600 Bd / 600 Hz), clean and at 20 dB, also
/// gated into bursts with noise between them: the tones are lines of the plain spectrum and
/// z² has a line at their midpoint. Never a PSK n-Ary; FSK-like with the two tones, and the
/// midpoint line rejected with its rule.
#[test]
fn fsk_h1_is_fsk_like_not_bpsk() {
    let cases = [
        (11025.0, 800.0, 2501.02, None, false),
        (11025.0, 800.0, 2501.02, Some("20"), false),
        (11025.0, 600.0, 1486.47, Some("20"), true),
    ];
    for (sr, br, fc, snr, gated) in cases {
        let (r, b, f) = (format!("{sr}"), format!("{br}"), format!("{fc}"));
        let mut args = vec![
            "fsk", "--sr", &r, "--freq", &f, "--baud", &b, "--shift", &b, "--dur", "4", "--seed",
            "5",
        ];
        if let Some(x) = snr {
            args.extend(["--snr", x]);
        }
        let mut s = make(&args);
        if gated {
            let mut x = real(&s.samples);
            let n = noise(x.len(), 0.03, 4);
            let gaps: Vec<(f64, f64)> = (0..8)
                .map(|k| (0.25 + 0.5 * k as f64, 0.5 + 0.5 * k as f64))
                .collect();
            gate(&mut x, &n, sr, &gaps);
            s = Signal::new(Samples::Real(x.into()), sr, "gated");
        }
        for given in [None, Some(br)] {
            let a = run(&s, (fc - 2.0 * br, fc + 2.0 * br), given);
            let what = format!(
                "FSK h=1 {br} Bd Fc {fc} snr {snr:?} gated {gated} given {}: {}",
                given.is_some(),
                summary(&a)
            );
            eprintln!("{what}");
            assert_eq!(a.n_ary, None, "{what}");
            assert!(a.msk_like.is_none(), "{what}");
            let (f1, f2) = a.fsk_like.unwrap_or_else(|| panic!("FSK-like: {what}"));
            assert!((f1 - (fc - br / 2.0)).abs() < 1.0, "{what}");
            assert!((f2 - (fc + br / 2.0)).abs() < 1.0, "{what}");
            assert!(
                a.rejected
                    .iter()
                    .any(|r| matches!(r.reason, RejectReason::FskTones { .. })),
                "{what}"
            );
            assert!(a.verdict().starts_with("FSK-like"), "{what}");
        }
    }
}

/// FSK h = 1–4 (shift 300 / 400 Hz at 1800 Hz, 8000 Hz, whole record) at 0 and −5 dB SNR
/// over the full band (6–8 dB more in its band): the noise shrinks the tones' switching
/// correlation (−0.3 at −5 dB before the noise correction), but it is never a PSK: no n-Ary
/// (it gave "n-Ary 2" at the midpoint), FSK-like at 0 dB.
#[test]
fn noisy_fsk_is_no_psk() {
    let cases = [
        ("300", "300"),
        ("150", "300"),
        ("100", "300"),
        ("100", "400"),
    ];
    let out: Vec<_> = cases
        .par_iter()
        .flat_map_iter(|&(br, shift)| {
            ["0", "-5"].into_iter().map(move |snr| {
                let s = make(&[
                    "fsk", "--levels", "2", "--sr", "8000", "--freq", "1800", "--baud", br,
                    "--shift", shift, "--dur", "8", "--snr", snr, "--seed", "4",
                ]);
                let a = run_full(&s);
                let what = format!("FSK {br} Bd shift {shift} at {snr} dB: {}", summary(&a));
                (snr, what, a)
            })
        })
        .collect();
    for (snr, what, a) in &out {
        eprintln!("{what}");
        assert_eq!(a.n_ary, None, "{what}");
        assert!(a.msk_like.is_none(), "{what}");
        if *snr == "0" {
            assert!(a.fsk_like.is_some(), "{what}");
        }
    }
}

/// FSK h = 1 (800 Bd, shift 800, 11025 Hz) under flat Rayleigh-like fading (Doppler up to
/// 1 Hz) at about 15 dB: the tones' line shares drop (fading spreads the lines) but each
/// symbol still sits on one tone: FSK-like, never "n-Ary 2" at the midpoint.
#[test]
fn faded_fsk_h1_is_fsk_like() {
    let (sr, br, fc) = (11025.0, 800.0, 2501.02);
    let s = make(&[
        "fsk", "--sr", "11025", "--freq", "2501.02", "--baud", "800", "--shift", "800", "--dur",
        "8", "--seed", "6",
    ]);
    let x = real(&s.samples);
    // Sum of sinusoids per quadrature (8 terms, 0.2–1 Hz): a Rayleigh amplitude, deep fades.
    let path = |seed: u64| {
        let mut rng = seed;
        let mut next = || {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((rng >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        let terms: Vec<(f64, f64)> = (0..8)
            .map(|_| (0.2 + 0.8 * next(), std::f64::consts::TAU * next()))
            .collect();
        move |t: f64| {
            terms
                .iter()
                .map(|(f, p)| (std::f64::consts::TAU * f * t + p).cos())
                .sum::<f64>()
                / 2.0
        }
    };
    let (gi, gq) = (path(21), path(22));
    let w = noise(x.len(), 0.12, 23);
    let y: Vec<f32> = x
        .iter()
        .enumerate()
        .map(|(k, &v)| {
            let t = k as f64 / sr;
            (gi(t).hypot(gq(t)) * f64::from(v)) as f32 + w[k]
        })
        .collect();
    let s = Signal::new(Samples::Real(y.into()), sr, "faded");
    let a = run(&s, (fc - 1.5 * br, fc + 1.5 * br), None);
    let what = format!("faded FSK h=1: {}", summary(&a));
    eprintln!("{what}");
    assert_eq!(a.n_ary, None, "{what}");
    let (f1, f2) = a.fsk_like.unwrap_or_else(|| panic!("FSK-like: {what}"));
    assert!((f1 - (fc - br / 2.0)).abs() < 1.0, "{what}");
    assert!((f2 - (fc + br / 2.0)).abs() < 1.0, "{what}");
}

// ---------------------------------------------------------------------------------------
// Periodic data
// ---------------------------------------------------------------------------------------

/// A PSK whose data repeat a random frame of `frame` symbols (as the probe frames of a
/// serial-tone modem): RRC 0.35 (or rect), 25 dB.
fn periodic_psk(c: Constellation, sr: f64, fc: f64, br: f64, frame: usize, seed: u64) -> Signal {
    let p = ShapedParams {
        constellation: c,
        pulse: Pulse::rrc(0.35),
        sample_rate: sr,
        carrier: fc,
        baud: br,
        len: (sr * 4.0) as usize,
        amp: 0.3,
        complex: false,
        seed,
    };
    let n = sa_gen::shaped_symbol_count(&p);
    let mut rng = seed.wrapping_add(17);
    let pattern: Vec<(f64, f64)> = (0..frame)
        .map(|_| {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            c.point(((rng >> 33) % u64::from(c.order())) as u32)
        })
        .collect();
    let symbols: Vec<(f64, f64)> = (0..n).map(|k| pattern[k % frame]).collect();
    let x = sa_gen::shaped_with(
        &p,
        &ShapedExtra {
            symbols: Some(symbols),
            ..ShapedExtra::default()
        },
    );
    Signal::new(sa_gen::add_awgn(&x, 25.0, seed ^ 0x55), sr, "periodic")
}

/// BPSK / QPSK / 8-PSK at 2400 Bd (11025 Hz, Fc 1801.2) and 1800 Bd (Fc 1483.3) with the data
/// repeating a frame of 160 symbols (lines every 15 / 11.25 Hz in every X^N): the right
/// n-Ary at the carrier (within 0.1 Hz), the Br given or not; never a wrong High.
#[test]
fn periodic_data_psk_keeps_its_carrier_line() {
    let mut cases = Vec::new();
    for (br, fc) in [(2400.0, 1801.2), (1800.0, 1483.3)] {
        for c in [
            Constellation::Bpsk,
            Constellation::Qpsk,
            Constellation::Psk8,
        ] {
            cases.push((c, br, fc));
        }
    }
    let out: Vec<_> = cases
        .par_iter()
        .flat_map_iter(|&(c, br, fc)| {
            let s = periodic_psk(c, 11025.0, fc, br, 160, 7 + u64::from(c.order()));
            let band = ((fc - 0.75 * br).max(150.0), (fc + 0.75 * br).min(5300.0));
            [None, Some(br)]
                .into_iter()
                .map(|given| {
                    let a = run(&s, band, given);
                    let what = format!(
                        "periodic PSK-{} {br} Bd Fc {fc} given {}: {}",
                        c.order(),
                        given.is_some(),
                        summary(&a)
                    );
                    (c.order(), fc, what, a)
                })
                .collect::<Vec<_>>()
        })
        .collect();
    for (m, fc, what, a) in &out {
        eprintln!("{what}");
        let right = a.n_ary == Some(*m) && a.carrier.is_some_and(|f| (f - fc).abs() < 0.1);
        assert!(right, "{what}");
    }
}

// ---------------------------------------------------------------------------------------
// A tone over a noise-like signal; bursty PSK
// ---------------------------------------------------------------------------------------

/// A tone (share ≈ 0.04) over a wideband noise-like signal: the tone is removed before
/// powering and its residue lines (X², X³ …) suggest no n-Ary (it was "n-Ary 2, high").
#[test]
fn tone_residue_is_no_bpsk() {
    let sr = 48000.0;
    let len = (sr * 2.0) as usize;
    let mut x = noise(len, 0.2, 21);
    // The noise fills the band; the tone holds a few % of the selection's power.
    let (f, a) = (8144.427, 0.1);
    for (i, v) in x.iter_mut().enumerate() {
        *v += (a * (std::f64::consts::TAU * f * i as f64 / sr).cos()) as f32;
    }
    let s = Signal::new(Samples::Real(x.into()), sr, "tone+noise");
    for given in [None, Some(3200.0)] {
        let a = run(&s, (4950.0, 11340.0), given);
        let what = format!("tone + noise given {given:?}: {}", summary(&a));
        eprintln!("{what}");
        assert!(a.tones.iter().any(|t| (t.freq - f).abs() < 0.5), "{what}");
        assert!(
            !(a.n_ary.is_some() && a.carrier.is_some_and(|c| (c - f).abs() < 1.0)),
            "{what}"
        );
        assert_ne!(a.confidence, Some(Confidence::High), "{what}");
    }
}

/// QPSK and 8-PSK (RRC 0.35, 1200 / 2400 Bd) in bursts of 0.3 s every 0.5 s with noise in the
/// gaps, the selection over several bursts: the right n-Ary at the carrier (0.2 Hz).
#[test]
fn bursty_psk_is_found() {
    let cases = [
        (Constellation::Qpsk, 1200.0, 1717.3),
        (Constellation::Psk8, 2400.0, 1801.2),
    ];
    let out: Vec<_> = cases
        .par_iter()
        .map(|&(c, br, fc)| {
            let sr = 11025.0;
            let p = ShapedParams {
                constellation: c,
                pulse: Pulse::rrc(0.35),
                sample_rate: sr,
                carrier: fc,
                baud: br,
                len: (sr * 4.0) as usize,
                amp: 0.3,
                complex: false,
                seed: 31,
            };
            let mut x = real(&sa_gen::add_awgn(&sa_gen::shaped(&p), 25.0, 5));
            let n = noise(x.len(), 0.02, 6);
            let gaps: Vec<(f64, f64)> = (0..8)
                .map(|k| (0.3 + 0.5 * k as f64, 0.5 + 0.5 * k as f64))
                .collect();
            gate(&mut x, &n, sr, &gaps);
            let s = Signal::new(Samples::Real(x.into()), sr, "bursts");
            let a = run(&s, (fc - 0.8 * br, fc + 0.8 * br), None);
            let what = format!("bursty PSK-{} {br} Bd Fc {fc}: {}", c.order(), summary(&a));
            (c.order(), fc, what, a)
        })
        .collect();
    for (m, fc, what, a) in &out {
        eprintln!("{what}");
        assert_eq!(a.n_ary, Some(*m), "{what}");
        assert!(a.carrier.is_some_and(|f| (f - fc).abs() < 0.2), "{what}");
        assert!(!a.qam_hint, "{what}");
    }
}

/// Equalized symbols of bursts with gaps between them have `E|y|⁴` ≈ 1/duty, far above any
/// QAM: no QAM hint however the QAM grid fits (a real 2400 Bd burst signal: 4.00, +0.08).
#[test]
fn bursty_symbols_are_no_qam_evidence() {
    let e = |k4: f64, llr: f64| involution::QamEvidence {
        carrier: 1800.0,
        br: 2400.0,
        symbols: 4000,
        k4,
        llr,
    };
    assert!(e(1.32, 0.1).is_qam());
    assert!(e(1.7, 0.1).is_qam());
    assert!(!e(4.0, 0.082).is_qam());
    assert!(!e(involution::QAM_K4_MAX + 0.01, 0.1).is_qam());
    assert!(!e(1.32, -0.1).is_qam());
    assert!(!e(1.1, 0.1).is_qam());
}

/// The whole record (no H band).
fn run_full(s: &Signal) -> AutoHarmonics {
    involution::auto_with(s, &Selection::default(), None, &no_progress).unwrap()
}

/// Slow MSK / GMSK over the whole record (no H band) at 8000 and 48000 Hz: the X² pair is
/// only Br apart (50–300 Hz) and must not be merged into one line (it gave "2 @ Fc ± Br/4").
/// A narrow MSK in a wide band at 5–10 dB SNR is no co-channel pair (48 kHz 100 Bd and
/// 8 kHz 50 Bd gave "n-Ary 2" on a tone when a median-filtered band was taken for its width).
#[test]
fn slow_msk_without_a_band_is_msk_like() {
    let cases = [
        ("msk", 8000.0, 50.0, 1500.0, "20"),
        ("msk", 8000.0, 50.0, 1500.0, "5"),
        ("gmsk", 8000.0, 50.0, 1500.0, "5"),
        ("msk", 8000.0, 100.0, 1500.0, "20"),
        ("gmsk", 8000.0, 100.0, 1500.0, "20"),
        ("msk", 8000.0, 300.0, 1500.0, "20"),
        ("msk", 48000.0, 300.0, 6000.0, "20"),
        ("msk", 48000.0, 100.0, 6000.0, "20"),
        ("msk", 48000.0, 100.0, 6000.0, "10"),
    ];
    let out: Vec<_> = cases
        .par_iter()
        .map(|&(kind, sr, br, fc, snr)| {
            let (r, b, f) = (format!("{sr}"), format!("{br}"), format!("{fc}"));
            let mut args = vec![
                kind, "--sr", &r, "--freq", &f, "--baud", &b, "--dur", "4", "--snr", snr,
            ];
            if kind == "gmsk" {
                args.extend(["--bt", "0.3"]);
            }
            let a = run_full(&make(&args));
            let what = format!("{kind} {br} Bd at {sr} Hz, {snr} dB: {}", summary(&a));
            (br, fc, what, a)
        })
        .collect();
    for (br, fc, what, a) in &out {
        eprintln!("{what}");
        assert_eq!(a.n_ary, None, "{what}");
        let p = a.msk_like.unwrap_or_else(|| panic!("MSK-like: {what}"));
        assert!((p.carrier - fc).abs() < 0.5, "{what}");
        assert!((p.br - br).abs() < 0.01 * br, "{what}");
    }
}

/// Two 1200 Bd BPSK (RRC 0.35, equal levels) on carriers 20, 40 and 60 Hz apart, the whole
/// record: their X² lines 2·f₁, 2·f₂ are a pair without a centre line, but the band (1600 Hz)
/// is far wider than the pair's Br (40–120 Bd): no MSK, and no n-Ary at the pair's centre
/// (the X⁴ mixing product 2·f₁ + 2·f₂). One of the carriers may be suggested. It gave
/// "MSK/GMSK-like, carrier 1820, Br 80" for 40 Hz.
#[test]
fn slow_cochannel_bpsk_pair_is_no_msk() {
    let out: Vec<_> = [20.0, 40.0, 60.0]
        .par_iter()
        .map(|&d| {
            let bpsk = |fc: f64, seed: &str| {
                let f = format!("{fc}");
                real(
                    &make(&[
                        "psk", "--order", "2", "--pulse", "rrc", "--alpha", "0.35", "--sr", "8000",
                        "--freq", &f, "--baud", "1200", "--dur", "4", "--amp", "0.3", "--seed",
                        seed,
                    ])
                    .samples,
                )
            };
            let (a, b) = (bpsk(1800.0, "3"), bpsk(1800.0 + d, "11"));
            let w = noise(a.len(), 0.02, 5);
            let x: Vec<f32> = (0..a.len()).map(|i| a[i] + b[i] + w[i]).collect();
            let s = Signal::new(Samples::Real(x.into()), 8000.0, "cochannel");
            let a = run_full(&s);
            (d, format!("BPSK pair {d} Hz apart: {}", summary(&a)), a)
        })
        .collect();
    for (d, what, a) in &out {
        eprintln!("{what}");
        assert!(a.msk_like.is_none(), "{what}");
        let centre = 1800.0 + d / 2.0;
        assert!(
            a.carrier.is_none_or(|f| (f - centre).abs() > d / 4.0),
            "{what}"
        );
        if let Some(f) = a.carrier {
            assert_eq!(a.n_ary, Some(2), "{what}");
            assert!(
                (f - 1800.0).abs() < 0.5 || (f - 1800.0 - d).abs() < 0.5,
                "{what}"
            );
        }
    }
}

/// BPSK / QPSK with a residual carrier and a CW interferer, and QPSK between two CWs (the
/// carrier at their midpoint): two strong tones, but no FSK pair (their spacing is no whole
/// multiple of the measured Br): the PSK's n-Ary at its carrier, never FSK-like.
#[test]
fn psk_with_cw_tones_is_no_fsk() {
    let cases: [(&str, &[&str], u32); 4] = [
        (
            "bpsk",
            &["--add-tone", "1800:0.2", "--add-tone", "2300:0.15"],
            2,
        ),
        (
            "qpsk",
            &["--add-tone", "1800:0.2", "--add-tone", "2300:0.15"],
            4,
        ),
        (
            "qpsk",
            &["--add-tone", "1500:0.2", "--add-tone", "2100:0.2"],
            4,
        ),
        (
            "qpsk",
            &[
                "--amp",
                "0.3",
                "--add-tone",
                "2100:0.1",
                "--add-tone",
                "1500:0.07",
            ],
            4,
        ),
    ];
    let out: Vec<_> = cases
        .par_iter()
        .map(|&(c, extra, m)| {
            let mut args = vec![
                c, "--pulse", "rrc", "--alpha", "0.35", "--sr", "8000", "--freq", "1800", "--baud",
                "1200", "--dur", "4",
            ];
            args.extend(extra);
            let a = run_full(&make(&args));
            (m, format!("{c} {extra:?}: {}", summary(&a)), a)
        })
        .collect();
    for (m, what, a) in &out {
        eprintln!("{what}");
        assert!(a.fsk_like.is_none(), "{what}");
        assert_eq!(a.n_ary, Some(*m), "{what}");
        assert!(
            a.carrier.is_some_and(|f| (f - 1800.0).abs() < 0.5),
            "{what}"
        );
    }
}

/// Rect BPSK / QPSK 1200 Bd at 1800 Hz with two CWs at 1200 and 2400 Hz (phases 0 / 1 rad
/// and 2 / 0.5 rad): the CWs are 1·Br apart, symmetric about the carrier, like the tones of
/// an FSK with h = 1; their powers over three symbols do not switch as an FSK's: the PSK's
/// n-Ary, never FSK-like. (With CW phases that match the PSK's the sum is an FSK with
/// h = 1 in all but its pulse, see the limits in the guide.)
#[test]
fn rect_psk_with_cws_one_br_apart_is_no_fsk() {
    let mut cases = Vec::new();
    for (c, m) in [("bpsk", 2u32), ("qpsk", 4)] {
        for ph in [(0.0, 1.0), (2.0, 0.5)] {
            cases.push((c, m, ph));
        }
    }
    let out: Vec<_> = cases
        .par_iter()
        .map(|&(c, m, (p1, p2)): &(&str, u32, (f64, f64))| {
            let s = make(&[
                c, "--pulse", "rect", "--sr", "8000", "--freq", "1800", "--baud", "1200", "--dur",
                "4", "--amp", "0.5", "--seed", "8",
            ]);
            let x = real(&s.samples);
            let w = noise(x.len(), 0.01, 9);
            let tau = std::f64::consts::TAU;
            let y: Vec<f32> = (0..x.len())
                .map(|k| {
                    let t = k as f64 / 8000.0;
                    let cw =
                        0.2 * (tau * 1200.0 * t + p1).cos() + 0.18 * (tau * 2400.0 * t + p2).cos();
                    x[k] + cw as f32 + w[k]
                })
                .collect();
            let a = run_full(&Signal::new(Samples::Real(y.into()), 8000.0, "cw"));
            let what = format!(
                "rect {c} with CWs 1·Br apart, phases {p1} / {p2}: {}",
                summary(&a)
            );
            (m, what, a)
        })
        .collect();
    for (m, what, a) in &out {
        eprintln!("{what}");
        assert!(a.fsk_like.is_none(), "{what}");
        assert_eq!(a.n_ary, Some(*m), "{what}");
        assert!(
            a.carrier.is_some_and(|f| (f - 1800.0).abs() < 0.5),
            "{what}"
        );
    }
}

/// A hum comb below the band (seven tones 484…1084 Hz, 100 Hz apart) under 8-PSK at 1800 Hz,
/// 1200 Bd: no line comb of the signal; the hum is removed and the carrier stays 1800 Hz (it
/// gave "8 @ 1712.5" with the comb kept).
#[test]
fn hum_comb_below_the_band_is_removed() {
    let mut args = vec![
        "psk", "--order", "8", "--pulse", "rrc", "--alpha", "0.35", "--sr", "8000", "--freq",
        "1800", "--baud", "1200", "--dur", "4", "--amp", "0.3", "--snr", "20",
    ];
    let tones: Vec<String> = (0..7).map(|k| format!("{}:0.06", 484 + 100 * k)).collect();
    for t in &tones {
        args.extend(["--add-tone", t.as_str()]);
    }
    let a = run_full(&make(&args));
    let what = summary(&a);
    eprintln!("{what}");
    assert!(!a.plain_comb, "{what}");
    assert_eq!(a.n_ary, Some(8), "{what}");
    assert!(
        a.carrier.is_some_and(|f| (f - 1800.0).abs() < 0.5),
        "{what}"
    );
}

/// Periodic-data BPSK (2400 Bd at 1801.2 Hz, 11025 Hz, a frame of 160 symbols: a line comb
/// 15 Hz apart inside the band) under three hum tones below the band (150, 250, 350 Hz): the
/// in-band comb is kept and the carrier line passes; the hum is no part of the comb.
#[test]
fn hum_below_the_band_with_an_in_band_comb() {
    let s = periodic_psk(Constellation::Bpsk, 11025.0, 1801.2, 2400.0, 160, 9);
    let mut x = real(&s.samples);
    for (k, v) in x.iter_mut().enumerate() {
        let t = k as f64 / 11025.0;
        let hum: f64 = [150.0, 250.0, 350.0]
            .iter()
            .map(|f| 0.06 * (std::f64::consts::TAU * f * t).cos())
            .sum();
        *v += hum as f32;
    }
    let a = run_full(&Signal::new(Samples::Real(x.into()), 11025.0, "hum"));
    let what = summary(&a);
    eprintln!("{what}");
    assert_eq!(a.n_ary, Some(2), "{what}");
    assert!(
        a.carrier.is_some_and(|f| (f - 1801.2).abs() < 0.1),
        "{what}"
    );
}

/// PSK-2/4/8 with the carrier at sr/4 (8000 Hz: 2000 Hz; 44100 Hz: 11025 Hz), rect and RRC,
/// at low SNR over the whole record: the carrier line at z^N's DC keeps its n-Ary (a rule
/// that took a weak line there for the band edges' alias rejected these).
#[test]
fn psk_at_quarter_sample_rate_keeps_its_n_ary() {
    let cases: [(u32, &[&str]); 8] = [
        (2, &["--freq", "2000", "--baud", "600", "--snr", "-5"]),
        (
            4,
            &[
                "--freq", "2000", "--baud", "600", "--dur", "2", "--snr", "3", "--seed", "3",
            ],
        ),
        (
            8,
            &[
                "--freq", "2000", "--baud", "1200", "--pulse", "rrc", "--dur", "2", "--snr", "14",
            ],
        ),
        (
            8,
            &[
                "--freq", "2000", "--baud", "1200", "--pulse", "rrc", "--dur", "2", "--snr", "11",
            ],
        ),
        (
            4,
            &[
                "--freq", "11025", "--baud", "2400", "--sr", "44100", "--pulse", "rrc", "--dur",
                "1", "--snr", "3",
            ],
        ),
        (
            2,
            &[
                "--freq", "11025", "--baud", "2400", "--sr", "44100", "--pulse", "rect", "--dur",
                "1", "--snr", "3",
            ],
        ),
        // Rect at 8000 Hz (not 1200 Bd: X⁴ 8000 Hz is then also a folded clock line).
        (
            4,
            &[
                "--freq", "2000", "--baud", "900", "--pulse", "rect", "--dur", "2", "--snr", "6",
            ],
        ),
        (
            8,
            &[
                "--freq", "2000", "--baud", "600", "--pulse", "rect", "--dur", "2", "--snr", "8",
            ],
        ),
    ];
    let out: Vec<_> = cases
        .par_iter()
        .map(|&(m, extra)| {
            let order = m.to_string();
            let mut a = vec!["psk", "--order", order.as_str()];
            a.extend_from_slice(extra);
            let s = make(&a);
            let fc = s.info.sample_rate / 4.0;
            let r = run_full(&s);
            let ok = r.n_ary == Some(m) && r.carrier.is_some_and(|f| (f - fc).abs() < 0.1);
            (ok, format!("PSK-{m} {extra:?}: {}", summary(&r)))
        })
        .collect();
    for (_, what) in &out {
        eprintln!("{what}");
    }
    let bad: Vec<_> = out
        .iter()
        .filter(|(ok, _)| !ok)
        .map(|(_, w)| w.as_str())
        .collect();
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// A clean BPSK (1800 Hz, 1200 Bd, 8000 Hz, 15 dB, whole record): its X² line at 3600 Hz
/// holds most of z²'s power and is the strongest; a clock-feature centre from a measured Br
/// (1600) must not reject it ("n-Ary 2 at 3400 Hz" before, then "n-Ary 4 at 1800 Hz").
#[test]
fn clean_bpsk_keeps_its_dominant_line() {
    let s = make(&[
        "psk", "--order", "2", "--freq", "1800", "--baud", "1200", "--dur", "2", "--snr", "15",
    ]);
    let r = run_full(&s);
    let what = summary(&r);
    assert_eq!(r.n_ary, Some(2), "{what}");
    assert!(
        r.carrier.is_some_and(|f| (f - 1800.0).abs() < 0.1),
        "{what}"
    );
}
