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
