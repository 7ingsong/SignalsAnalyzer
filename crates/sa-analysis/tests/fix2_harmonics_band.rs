//! X^N carrier line vs. the width of the H band (H-1…H-3): the central line `N·Fc` (with its
//! sidelines at ±Br) must win for every band from slightly narrower than the occupied band
//! (±810 Hz for Br 1200, RRC 0.35) to almost twice as wide.
//!
//! Regression: 8-PSK, RRC 0.35, 30 dB, Br 1200, Fc 1750.5 (real) / 250.5 (I/Q) with the H
//! band ±850 Hz picked the sideline `N·Fc − Br` (Fc off by Br/8 = 150 Hz): the spectral
//! centroid that decides among the comb members was computed from a handful of random
//! spectral peaks when the band fitted the signal tightly.

use sa_analysis::involution::{self, HarmonicsParams};
use sa_core::{Selection, Signal};
use sa_dsp::no_progress;
use sa_gen::{Constellation, Pulse, ShapedParams};

const SR: f64 = 8000.0;
const BR: f64 = 1200.0;

fn signal(c: Constellation, complex: bool, fc: f64) -> Signal {
    let p = ShapedParams {
        constellation: c,
        pulse: Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: fc,
        baud: BR,
        len: 40_000,
        amp: 0.5,
        complex,
        seed: 2,
    };
    Signal::new(sa_gen::add_awgn(&sa_gen::shaped(&p), 30.0, 102), SR, "h")
}

#[test]
fn central_line_wins_for_all_band_widths() {
    let mut bad = Vec::new();
    for complex in [false, true] {
        let fc = if complex { 250.5 } else { 1750.5 };
        for (c, n) in [
            (Constellation::Bpsk, 2u32),
            (Constellation::Qpsk, 4),
            (Constellation::Psk8, 8),
        ] {
            let s = signal(c, complex, fc);
            for half in [
                700.0, 750.0, 800.0, 810.0, 850.0, 900.0, 1000.0, 1200.0, 1500.0,
            ] {
                let sel = Selection::default().with_freq(fc - half, fc + half);
                let hp = HarmonicsParams {
                    n,
                    ..HarmonicsParams::default()
                };
                let r = involution::harmonics(&s, &sel, &hp, &no_progress).unwrap();
                let tag = format!("{} N {n} ±{half}", if complex { "I/Q" } else { "real" });
                let Some(l) = r.line else {
                    bad.push(format!("{tag}: no line"));
                    continue;
                };
                // 0.01 Hz / N (H-3) — a sideline would be off by Br/N.
                if (l.carrier - fc).abs() > 0.01 {
                    bad.push(format!("{tag}: Fc err {:+.3} Hz", l.carrier - fc));
                }
                // The sidelines are the pair N·Fc ± Br around the chosen line.
                match r.sidelines {
                    Some((a, b))
                        if (b - l.freq_n - BR).abs() < 0.5 && (l.freq_n - a - BR).abs() < 0.5 => {}
                    o => bad.push(format!("{tag}: sidelines {o:?} around {}", l.freq_n)),
                }
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// 16-PSK (N = 16, the flat comb where the centroid decides): the centroid change must not
/// regress it across the band widths.
#[test]
fn psk16_n16_all_band_widths() {
    let mut bad = Vec::new();
    for complex in [false, true] {
        let fc = if complex { 250.5 } else { 1750.5 };
        let p = ShapedParams {
            constellation: Constellation::Psk8,
            pulse: Pulse::rrc(0.35),
            sample_rate: SR,
            carrier: fc,
            baud: BR,
            len: 40_000,
            amp: 0.5,
            complex,
            seed: 2,
        };
        let nsym = sa_gen::shaped_symbol_count(&p);
        let mut rng = sa_gen::Rng::new(9);
        let pts: Vec<(f64, f64)> = (0..nsym)
            .map(|_| {
                let a = std::f64::consts::TAU * (rng.next_u64() % 16) as f64 / 16.0;
                (a.cos(), a.sin())
            })
            .collect();
        let x = sa_gen::shaped_with(
            &p,
            &sa_gen::ShapedExtra {
                symbols: Some(pts),
                ..Default::default()
            },
        );
        let s = Signal::new(sa_gen::add_awgn(&x, 30.0, 102), SR, "psk16");
        for half in [700.0, 800.0, 850.0, 1000.0, 1200.0, 1500.0] {
            let sel = Selection::default().with_freq(fc - half, fc + half);
            let hp = HarmonicsParams {
                n: 16,
                ..HarmonicsParams::default()
            };
            let r = involution::harmonics(&s, &sel, &hp, &no_progress).unwrap();
            let e = r.line.map_or(f64::NAN, |l| l.carrier - fc);
            if e.is_nan() || e.abs() > 0.01 {
                bad.push(format!(
                    "{} ±{half}: Fc err {e:+.3} Hz",
                    if complex { "I/Q" } else { "real" }
                ));
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// The regression case through `auto` (suggested n-Ary and carrier).
#[test]
fn auto_psk8_wide_band() {
    for complex in [false, true] {
        let fc = if complex { 250.5 } else { 1750.5 };
        let s = signal(Constellation::Psk8, complex, fc);
        for half in [850.0, 1000.0, 1500.0] {
            let sel = Selection::default().with_freq(fc - half, fc + half);
            let a = involution::auto(&s, &sel, &no_progress).unwrap();
            assert_eq!(a.n_ary, Some(8), "complex {complex} ±{half}: {a:?}");
            let e = a.carrier.unwrap() - fc;
            assert!(e.abs() < 0.01, "complex {complex} ±{half}: Fc err {e}");
        }
    }
}

/// QPSK with an adjacent carrier 10 dB below it inside the H band: the carrier pulls the
/// decision-free centroid, but the strongest line N·Fc, whose triplet clearly dominates,
/// stays a candidate and wins. (At N = 8 the carrier's own products in z^8 are stronger than
/// the 8-PSK line, so the H band must exclude it — not tested.)
#[test]
fn adjacent_carrier_does_not_move_the_line() {
    let mut bad = Vec::new();
    for complex in [false, true] {
        let fc = if complex { 250.5 } else { 1750.5 };
        for (c, n) in [(Constellation::Qpsk, 4u32)] {
            let s = signal(c, complex, fc);
            let p_sig = sa_gen::power(&s.samples);
            for off in [-1100.0, -900.0, 700.0, 900.0, 1100.0] {
                // A carrier 10 dB below the PSK's power.
                let amp_db = 10.0 * (p_sig / 10.0).log10();
                let tone = if complex {
                    sa_gen::complex_tone(SR, 40_000, fc + off, 10f64.powf(amp_db / 20.0))
                } else {
                    sa_gen::tone(
                        SR,
                        40_000,
                        fc + off,
                        (2.0f64).sqrt() * 10f64.powf(amp_db / 20.0),
                        0.3,
                    )
                };
                let x: sa_core::Samples = match (&s.samples, &tone) {
                    (sa_core::Samples::Real(a), sa_core::Samples::Real(b)) => a
                        .iter()
                        .zip(b.iter())
                        .map(|(a, b)| a + b)
                        .collect::<Vec<f32>>()
                        .into(),
                    (sa_core::Samples::Complex(a), sa_core::Samples::Complex(b)) => a
                        .iter()
                        .zip(b.iter())
                        .map(|(a, b)| a + b)
                        .collect::<Vec<_>>()
                        .into(),
                    _ => unreachable!(),
                };
                let sig = Signal::new(x, SR, "psk+carrier");
                let half = off.abs() + 200.0;
                let sel = Selection::default().with_freq(fc - half, fc + half);
                let hp = HarmonicsParams {
                    n,
                    ..HarmonicsParams::default()
                };
                let r = involution::harmonics(&sig, &sel, &hp, &no_progress).unwrap();
                let e = r.line.map_or(f64::NAN, |l| l.carrier - fc);
                if e.is_nan() || e.abs() > 0.01 {
                    bad.push(format!(
                        "{} N {n} carrier {off:+} Hz: Fc err {e:+.3} Hz",
                        if complex { "I/Q" } else { "real" }
                    ));
                }
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// Review of qam16: `sa gen` record (the reviewer's sweep `s_8_12_rect_0_1`) — 8-PSK with
/// rectangular pulses at 12 dB, full band. Rect pulses have a cyclic feature at 2·Br too,
/// and the band edges biased the band centre; `auto` then moved the line to Fc + Br/4
/// (2100 Hz). The fundamental Br and edge-free bins keep 1800.
fn generated(args: &[&str]) -> Signal {
    let spec = sa_gen::GenSpec::parse_args(args).unwrap();
    let g = sa_gen::generate(&spec, &|_| std::ops::ControlFlow::Continue(())).unwrap();
    Signal::new(g.samples, g.sample_rate, "gen")
}

#[test]
fn rect_psk8_12db_full_band_auto() {
    for seed in ["1", "2", "3"] {
        let s = generated(&[
            "psk", "--sr", "8000", "--dur", "3", "--amp", "0.5", "--seed", seed, "--snr", "12",
            "--freq", "1800", "--baud", "1200", "--order", "8", "--pulse", "rect",
        ]);
        let a = involution::auto(&s, &Selection::default(), &no_progress).unwrap();
        assert_eq!(a.n_ary, Some(8), "seed {seed}: {a:?}");
        let fc = a.carrier.unwrap();
        assert!((fc - 1800.0).abs() < 0.05, "seed {seed}: Fc {fc}");
        // The band centre is the clock feature at the fundamental Br, near Fc.
        let o = a.chosen().unwrap();
        if o.centre_clock {
            let b = o.br_used.unwrap();
            assert!((b - BR).abs() < 1.0, "seed {seed}: Br {b}");
            assert!((o.centre.unwrap() - 1800.0).abs() < 0.03 * BR);
        }
    }
}

/// A known Br (the session's Br) that is wrong (2·Br, 0.75·Br) is not used as the comb
/// spacing unless the signal confirms it: QPSK through the generator's multipath channel.
#[test]
fn wrong_known_br_falls_back_to_the_measured_spacing() {
    let s = generated(&[
        "qpsk",
        "--pulse",
        "rrc",
        "--freq",
        "1800",
        "--baud",
        "1200",
        "--dur",
        "10",
        "--amp",
        "0.3",
        "--snr",
        "20",
        "--multipath",
    ]);
    let sel = Selection::default().with_freq(1000.0, 2600.0);
    for br in [2400.0, 900.0, 1200.0] {
        let r = involution::harmonics(
            &s,
            &sel,
            &HarmonicsParams {
                n: 4,
                br: Some(br),
                ..HarmonicsParams::default()
            },
            &no_progress,
        )
        .unwrap();
        let fc = r.line.unwrap().carrier;
        assert!((fc - 1800.0).abs() < 0.05, "br {br}: Fc {fc}");
        if br != 1200.0 {
            assert_ne!(r.br_used, Some(br), "br {br} accepted");
        }
        // Exactly one chosen candidate, at the chosen line (within 2 bins).
        let ch: Vec<_> = r.candidates.iter().filter(|c| c.chosen).collect();
        assert_eq!(ch.len(), 1, "br {br}");
        assert!((ch[0].freq_n - r.line.unwrap().freq_n).abs() <= 2.0 * r.spectrum.df * 2.0);
        // H-4: the X⁴ line 7200 Hz = 6·Br is at a clock multiple and the multipath comb is
        // flat (X⁸ 14400 Hz = 12·Br is no independent confirmation), so `auto` may give no
        // suggestion; a wrong Br must never make it give a wrong carrier.
        let a = involution::auto_with(&s, &sel, Some(br), &no_progress).unwrap();
        assert!(
            a.carrier.is_none_or(|c| (c - 1800.0).abs() < 0.05) && a.n_ary.is_none_or(|n| n == 4),
            "auto br {br}: {a:?}"
        );
    }
}

/// A tiny Br must not hang (`next_power_of_two` overflow) or be used.
#[test]
fn tiny_known_br_finishes() {
    let s = signal(Constellation::Qpsk, false, 1750.5);
    let z: Vec<sa_core::Complex32> = vec![sa_core::Complex32::new(1.0, 0.0); 50_000];
    for br in [1e-300, 1e-9, 0.5] {
        assert_eq!(involution::clock_centre(&z, SR, br, 1000.0), None);
        let r = involution::harmonics(
            &s,
            &Selection::default(),
            &HarmonicsParams {
                n: 4,
                br: Some(br),
                ..HarmonicsParams::default()
            },
            &no_progress,
        )
        .unwrap();
        assert!(r.line.is_some());
        assert_ne!(r.br_used, Some(br));
    }
}
