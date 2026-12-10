//! U-24 tester (GitHub issues #17, #18): golden tests of the WaveForm RRC filter
//! ([`sa_dsp::fir::rrc_filter`]): matched to an RRC-shaped PSK from `sa-gen` it gives the
//! raised-cosine pulse (zero ISI at the symbol instants, no time shift) at several sample
//! rates / Br / α, including fractional samples per symbol; its frequency response (−3 dB at
//! Br/2, stop band above (1 + α)·Br/2); DC gain 1; I/Q linearity; very short signals; the
//! extremes of the Br range; cancellation.

use sa_core::Samples;
use sa_dsp::fir::{MAX_TAPS, RRC_SPAN, rrc_filter, rrc_filter_taps, rrc_fits, rrc_span};
use sa_dsp::no_progress;
use std::f64::consts::PI;
use std::ops::ControlFlow;

/// Raised-cosine pulse (the ideal RRC ⊛ RRC), `t` in symbols.
fn rc(t: f64, alpha: f64) -> f64 {
    let sinc = if t.abs() < 1e-12 {
        1.0
    } else {
        (PI * t).sin() / (PI * t)
    };
    let d = 1.0 - (2.0 * alpha * t).powi(2);
    if d.abs() < 1e-9 {
        PI / 4.0 * sinc
    } else {
        sinc * (PI * alpha * t).cos() / d
    }
}

fn bpsk(sr: f64, br: f64, alpha: f64, len: usize, complex: bool, seed: u64) -> Samples {
    sa_gen::shaped(&params(sr, br, alpha, len, complex, seed))
}

fn params(
    sr: f64,
    br: f64,
    alpha: f64,
    len: usize,
    complex: bool,
    seed: u64,
) -> sa_gen::ShapedParams {
    sa_gen::ShapedParams {
        constellation: if complex {
            sa_gen::Constellation::Qpsk
        } else {
            sa_gen::Constellation::Bpsk
        },
        // The transmitter's RRC as long as the receive filter (small α: 4/α symbols).
        pulse: sa_gen::Pulse::Rrc {
            alpha,
            span: rrc_span(alpha),
        },
        sample_rate: sr,
        carrier: 0.0,
        baud: br,
        len,
        amp: 1.0,
        complex,
        seed,
    }
}

fn re(x: &Samples) -> Vec<f64> {
    match x {
        Samples::Real(v) => v.iter().map(|s| f64::from(*s)).collect(),
        Samples::Complex(v) => v.iter().map(|s| f64::from(s.re)).collect(),
    }
}

fn im(x: &Samples) -> Vec<f64> {
    match x {
        Samples::Real(v) => vec![0.0; v.len()],
        Samples::Complex(v) => v.iter().map(|s| f64::from(s.im)).collect(),
    }
}

/// Error (dB) of the matched-filter output against the ideal raised-cosine waveform
/// `g · Σ aₖ rc(i/sps − k − ½)` (best gain `g`, fitted), away from the record's ends, and
/// the residual ISI (dB) at the symbol instants (integer instants only).
fn rc_error_db(sr: f64, br: f64, alpha: f64, len: usize, lag: f64) -> (f64, Option<f64>, f64) {
    let p = params(sr, br, alpha, len, false, 5);
    let x = sa_gen::shaped(&p);
    let y = re(&rrc_filter(&x, sr, br, alpha, &no_progress).unwrap());
    let syms: Vec<f64> = sa_gen::shaped_symbols(&p)
        .into_iter()
        .map(|s| p.constellation.point(s).0)
        .collect();
    let sps = sr / br;
    let edge = (2 * rrc_span(alpha)) as f64 * sps;
    let (lo, hi) = (edge as usize, len - edge as usize);
    let ideal = |i: usize| -> f64 {
        let tau = (i as f64 - lag) / sps;
        let k0 = (tau - 0.5 - 60.0).ceil().max(0.0) as usize;
        let k1 = ((tau - 0.5 + 60.0).floor().max(0.0) as usize).min(syms.len() - 1);
        (k0..=k1)
            .map(|k| syms[k] * rc(tau - k as f64 - 0.5, alpha))
            .sum()
    };
    let r: Vec<f64> = (lo..hi).map(ideal).collect();
    let yy = &y[lo..hi];
    let g =
        yy.iter().zip(&r).map(|(a, b)| a * b).sum::<f64>() / r.iter().map(|b| b * b).sum::<f64>();
    let err: f64 = yy.iter().zip(&r).map(|(a, b)| (a - g * b).powi(2)).sum();
    let sig: f64 = yy.iter().map(|a| a * a).sum();
    let err_db = 10.0 * (err / sig).log10();
    // ISI at the symbol instants (k + ½)·sps when they are whole samples.
    let half = 0.5 * sps;
    let isi = if sps.fract() == 0.0 && half.fract() == 0.0 {
        let (mut e, mut s) = (0.0, 0.0);
        for (k, a) in syms.iter().enumerate() {
            let i = (k as f64 + 0.5) * sps;
            let i = i as usize;
            if i < lo || i >= hi {
                continue;
            }
            e += (y[i] - g * a).powi(2);
            s += (g * a).powi(2);
        }
        Some(10.0 * (e / s).log10())
    } else {
        None
    };
    // The eye: the worst symbol value relative to g (1 = fully open).
    let eye = syms
        .iter()
        .enumerate()
        .filter_map(|(k, a)| {
            let t = (k as f64 + 0.5) * sps;
            let i = t.floor() as usize;
            (i >= lo && i + 1 < hi).then(|| {
                let f = t - i as f64;
                (y[i] * (1.0 - f) + y[i + 1] * f) * a / g
            })
        })
        .fold(f64::INFINITY, f64::min);
    (err_db, isi, eye)
}

/// Matched filtering of an RRC-shaped BPSK gives the raised cosine: at 8 kHz … 1 MHz, Br from
/// 400 Bd to 50 kBd, α 0.1 … 1, integer and fractional samples per symbol, the output matches
/// the ideal RC waveform (no time shift: the reference is not delayed) and the ISI at the
/// symbol instants is near zero.
#[test]
fn matched_rrc_gives_a_raised_cosine_without_isi_or_shift() {
    let cases = [
        (8000.0, 400.0, 0.5),
        (48_000.0, 2400.0, 0.35),
        (9600.0, 1200.0, 0.25),
        (44_100.0, 1050.0, 0.2),
        (1e6, 50e3, 1.0),
        (8000.0, 400.0, 0.1),
        // Fractional samples per symbol (6.1538…, 18.375).
        (8000.0, 1300.0, 0.35),
        (44_100.0, 2400.0, 0.5),
    ];
    for (sr, br, alpha) in cases {
        let len = (600.0 * sr / br) as usize;
        let (err, isi, eye) = rc_error_db(sr, br, alpha, len, 0.0);
        eprintln!(
            "U-24 RRC sr {sr} br {br} α {alpha}: vs ideal RC {err:.1} dB, ISI {} dB, eye {eye:.4}",
            isi.map_or("-".into(), |v| format!("{v:.1}"))
        );
        assert!(err < -30.0, "sr {sr} br {br} α {alpha}: vs RC {err:.1} dB");
        if let Some(isi) = isi {
            assert!(isi < -30.0, "sr {sr} br {br} α {alpha}: ISI {isi:.1} dB");
        }
        assert!(eye > 0.9, "sr {sr} br {br} α {alpha}: eye {eye}");
        // A shifted reference fits worse: the output is not delayed by a sample.
        let sps = sr / br;
        if sps >= 8.0 {
            let (e1, ..) = rc_error_db(sr, br, alpha, len, 1.0);
            let (e2, ..) = rc_error_db(sr, br, alpha, len, -1.0);
            assert!(
                e1 > err + 3.0 && e2 > err + 3.0,
                "{err} vs ±1 sample {e1} / {e2}"
            );
        }
    }
}

/// Magnitude response measured with tones: flat up to (1 − α)·Br/2, −3 dB at Br/2, and the
/// stop band above (1 + α)·Br/2.
#[test]
fn frequency_response_of_the_rrc_filter() {
    for (sr, br, alpha) in [
        (8000.0, 400.0, 0.5),
        (48_000.0, 4800.0, 0.35),
        (8000.0, 1000.0, 0.2),
    ] {
        let gain_db = |f: f64| {
            let n = 60_000;
            let x = sa_gen::multitone(sr, n, &[(f, 1.0, 0.3)]);
            let y = re(&rrc_filter(&x, sr, br, alpha, &no_progress).unwrap());
            let xi = re(&x);
            let m = 10_000..n - 10_000;
            let p = |v: &[f64]| v[m.clone()].iter().map(|a| a * a).sum::<f64>();
            10.0 * (p(&y) / p(&xi)).log10()
        };
        let pass = gain_db(0.5 * (1.0 - alpha) * br / 2.0);
        let mid = gain_db(br / 2.0);
        let stop = gain_db(1.15 * (1.0 + alpha) * br / 2.0);
        eprintln!(
            "U-24 RRC response sr {sr} br {br} α {alpha}: pass {pass:.3} dB, Br/2 {mid:.3} dB, \
             1.15·(1+α)Br/2 {stop:.1} dB"
        );
        assert!(pass.abs() < 0.1, "pass band {pass}");
        assert!((mid + 3.01).abs() < 0.25, "−3 dB at Br/2: {mid}");
        assert!(stop < -35.0, "stop band {stop}");
    }
}

/// DC gain 1 for integer and fractional sps and every α: the taps sum to 1 and a constant
/// keeps its level away from the ends (the Hz scale of a detector output is kept).
#[test]
fn dc_gain_is_one() {
    for sps in [2.0, 3.7, 8.0, 20.0, 18.375, 100.0, 1000.0] {
        for alpha in [0.05, 0.1, 0.35, 0.5, 1.0] {
            let h = rrc_filter_taps(sps, alpha);
            assert!(h.len() % 2 == 1 && h.len() <= MAX_TAPS);
            let s: f64 = h.iter().sum();
            assert!((s - 1.0).abs() < 1e-12, "sps {sps} α {alpha}: Σh {s}");
            assert!(h.iter().all(|v| v.is_finite()));
            // Symmetric (zero phase).
            let n = h.len();
            for i in 0..n / 2 {
                assert!((h[i] - h[n - 1 - i]).abs() < 1e-15);
            }
            if h.len() < 20_000 {
                let len = 2 * h.len() + 101;
                let y = rrc_filter(
                    &Samples::from(vec![-7.5f32; len]),
                    sps * 1000.0,
                    1000.0,
                    alpha,
                    &no_progress,
                )
                .unwrap();
                let y = re(&y);
                let mid = y[len / 2];
                assert!((mid + 7.5).abs() < 1e-4, "sps {sps} α {alpha}: {mid}");
            }
        }
    }
}

/// I/Q: the filter is linear and acts on I and Q alike (fractional sps).
#[test]
fn iq_is_filtered_like_two_real_signals() {
    let (sr, br, alpha) = (44_100.0, 2400.0, 0.35);
    let x = bpsk(sr, br, alpha, 30_000, true, 9);
    let x = sa_gen::add_awgn(&x, 10.0, 3);
    let y = rrc_filter(&x, sr, br, alpha, &no_progress).unwrap();
    assert!(matches!(y, Samples::Complex(_)), "I/Q in, I/Q out");
    assert_eq!(y.len(), x.len());
    let to_real = |v: Vec<f64>| Samples::from(v.into_iter().map(|a| a as f32).collect::<Vec<_>>());
    let yi = re(&rrc_filter(&to_real(re(&x)), sr, br, alpha, &no_progress).unwrap());
    let yq = re(&rrc_filter(&to_real(im(&x)), sr, br, alpha, &no_progress).unwrap());
    let (ri, rq) = (re(&y), im(&y));
    for i in (0..x.len()).step_by(37) {
        assert!(
            (ri[i] - yi[i]).abs() < 1e-5 && (rq[i] - yq[i]).abs() < 1e-5,
            "{i}"
        );
    }
}

/// Very short signals (shorter than the filter), empty ones, and both ends of the Br range
/// (2 samples per symbol; 4096 samples per symbol, the longest filter): same length, no
/// panic, finite output.
#[test]
fn short_signals_and_extreme_rates_are_finite() {
    for len in [0usize, 1, 2, 3, 7, 100] {
        for complex in [false, true] {
            let x = if complex {
                Samples::from(vec![sa_core::Complex32::new(1.0, -0.5); len])
            } else {
                Samples::from(vec![1.0f32; len])
            };
            for (sr, br, alpha) in [
                (8000.0, 400.0, 0.5),
                (8000.0, 4000.0, 0.05),
                (8000.0, 1.953_125, 1.0),
            ] {
                let y = rrc_filter(&x, sr, br, alpha, &no_progress).unwrap();
                assert_eq!(y.len(), len, "len {len} br {br}");
                assert!(
                    re(&y).iter().chain(im(&y).iter()).all(|v| v.is_finite()),
                    "len {len} br {br}: non-finite"
                );
            }
        }
    }
    // Br = SR/2 (2 samples per symbol), α 0.05 and 1; 100 MHz with 25 MBd.
    for (sr, br) in [(8000.0, 4000.0), (100e6, 25e6), (100e6, 50e6)] {
        for alpha in [0.05, 1.0] {
            let x = sa_gen::white_noise(5000, 1.0, false, 2);
            let y = re(&rrc_filter(&x, sr, br, alpha, &no_progress).unwrap());
            assert!(y.iter().all(|v| v.is_finite()), "sr {sr} br {br} α {alpha}");
            let p = y.iter().map(|v| v * v).sum::<f64>() / y.len() as f64;
            // White noise through a unit-DC-gain filter of bandwidth ≈ Br: power ≈ Br/(SR)…
            assert!(p > 0.1 && p < 1.5, "sr {sr} br {br} α {alpha}: power {p}");
        }
    }
    // At the refusal boundary (4096 sps): MAX_TAPS taps at most, the filter still runs.
    // The boundary rounds the half-length to whole samples: 4096.001 sps still fits.
    assert!(rrc_fits(4096.0) && rrc_fits(4096.001) && !rrc_fits(4096.07));
    assert!(rrc_filter_taps(4096.0, 1.0).len() <= MAX_TAPS);
    assert_eq!(rrc_filter_taps(4096.0, 1.0).len(), RRC_SPAN * 4096 + 1);
    let x = sa_gen::white_noise(70_000, 1.0, false, 4);
    let y = rrc_filter(&x, 8000.0, 8000.0 / 4096.0, 0.5, &no_progress).unwrap();
    assert!(re(&y).iter().all(|v| v.is_finite()));
}

/// Span: max(16, ⌈4/α⌉) symbols, capped at MAX_TAPS taps; α clamped to 0.05…1.
#[test]
fn span_and_length_rules() {
    for (alpha, span) in [
        (1.0, 16),
        (0.5, 16),
        (0.25, 16),
        (0.2, 20),
        (0.1, 40),
        (0.05, 80),
        (0.01, 80),
        (2.0, 16),
    ] {
        assert_eq!(rrc_span(alpha), span, "α {alpha}");
    }
    for (sps, alpha) in [
        (8.0, 0.5),
        (8.0, 0.05),
        (100.0, 0.1),
        (1000.0, 0.05),
        (3.3, 0.2),
    ] {
        let n = rrc_filter_taps(sps, alpha).len();
        let want = (2 * ((rrc_span(alpha) as f64 * sps / 2.0).round() as usize) + 1).min(MAX_TAPS);
        assert_eq!(n, want, "sps {sps} α {alpha}");
    }
    assert!(!rrc_fits(f64::NAN));
    assert!(!rrc_fits(f64::INFINITY));
    assert!(rrc_fits(1.0));
}

/// The filter is cancellable through `progress` (G-6).
#[test]
fn rrc_filter_is_cancellable() {
    let x = sa_gen::white_noise(2_000_000, 1.0, true, 1);
    let stop = |_: f32| ControlFlow::Break(());
    assert!(rrc_filter(&x, 48_000.0, 12.0, 0.5, &stop).is_err());
}

/// Reviewer's minor finding, confirmed: `rrc_fits` computes `2 * (… as usize)` and overflows
/// for a huge sps (the `as usize` saturates to `usize::MAX`): a debug build panics with
/// "attempt to multiply with overflow" instead of returning `false`. Reachable from the CLI:
/// `sa op rrc --param br=1e-300` (check() → rrc_rate_ok → rrc_fits(8000 / 1e-300)).
/// Suspected location: crates/sa-dsp/src/fir.rs `rrc_fits` (compare in f64, or
/// `checked_mul`).
#[test]
#[ignore = "BUG: rrc_fits overflows (2 * usize::MAX) for huge sps, panics in debug builds"]
fn rrc_fits_does_not_overflow_for_a_huge_sps() {
    assert!(!rrc_fits(1e300));
    assert!(!rrc_fits(f64::MAX));
    assert!(!rrc_fits(1e20));
}
