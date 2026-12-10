//! U-23 tester (GitHub issue #15): golden tests of the ACF peak snap and its parabolic
//! sub-sample refinement ([`sa_dsp::peak`]) on the ACF of synthetic frame-periodic signals with
//! a non-integer period, at several sample rates and SNRs, plus randomized invariants of
//! `snap_peak` / `refine_peak` / `parabolic_offset` against a brute-force reference.

use sa_core::Samples;
use sa_dsp::correlate::acf;
use sa_dsp::no_progress;
use sa_dsp::peak::{parabolic_offset, refine_peak, snap_peak};
use std::f64::consts::TAU;

/// A frame-periodic signal: `harm` harmonics of `sr / period` (amplitude `1/√h`, fixed
/// pseudo-random phases), `n` samples, with white noise at `snr_db` (`None`: clean).
fn periodic(sr: f64, period: f64, harm: u32, n: usize, snr_db: Option<f64>, seed: u64) -> Samples {
    let f0 = sr / period;
    let tones: Vec<(f64, f64, f64)> = (1..=harm)
        .map(|h| {
            let h = f64::from(h);
            (
                h * f0,
                1.0 / h.sqrt(),
                (h * 2.399 + seed as f64).rem_euclid(TAU),
            )
        })
        .collect();
    let x = sa_gen::multitone(sr, n, &tones);
    match snr_db {
        Some(s) => sa_gen::add_awgn(&x, s, seed + 101),
        None => x,
    }
}

/// Snap from `aim` (window `half`, lag 0 excluded) and refine; `(sample, refined)`.
fn snap(r: &[f32], aim: usize, half: usize) -> Option<(usize, f64)> {
    let y = |i: usize| f64::from(r[i]);
    let k = snap_peak(y, r.len(), aim, half, 1)?;
    Some((k, refine_peak(y, r.len(), k)))
}

struct Case {
    sr: f64,
    period: f64,
    harm: u32,
    n: usize,
}

/// Clean ACFs of smooth periodic signals (peak ≥ ~20 samples wide): the snapped sample is the
/// one nearest the true multiple of the period, from either side and up to ±10 samples off,
/// and the refined lag is within 1e-3 sample of it (U-23 accuracy target). 8 kHz … 100 MHz.
#[test]
fn clean_acf_refined_period_within_a_thousandth_of_a_sample() {
    let cases = [
        // 106.667 ms at 8 kHz (853.336 samples).
        Case {
            sr: 8000.0,
            period: 0.106_667 * 8000.0,
            harm: 40,
            n: 40_000,
        },
        // 48 kHz, 48000/81 = 592.59259… samples (12.345679 ms).
        Case {
            sr: 48_000.0,
            period: 48_000.0 / 81.0,
            harm: 24,
            n: 96_000,
        },
        // 1 MHz, 1234.567 samples.
        Case {
            sr: 1e6,
            period: 1234.567,
            harm: 50,
            n: 1 << 17,
        },
        // 100 MHz, 1000.37 samples (10.0037 µs).
        Case {
            sr: 100e6,
            period: 1000.37,
            harm: 40,
            n: 1 << 16,
        },
    ];
    let mut worst: f64 = 0.0;
    for c in &cases {
        let x = periodic(c.sr, c.period, c.harm, c.n, None, 1);
        let r = acf(&x, (3.6 * c.period) as usize, true, &no_progress).unwrap();
        for m in 1..=3usize {
            let truth = c.period * m as f64;
            let near = truth.round() as usize;
            for off in [-10i64, -4, 0, 3, 10] {
                let aim = (near as i64 + off) as usize;
                let (k, rf) = snap(&r, aim, 12).unwrap_or_else(|| {
                    panic!("sr {} P {} m {m} aim {aim}: no peak", c.sr, c.period)
                });
                assert_eq!(k, near, "sr {} P {} m {m} aim {aim}", c.sr, c.period);
                let err = (rf - truth).abs();
                worst = worst.max(err);
                assert!(
                    err < 1e-3,
                    "sr {} P {} m {m}: refined {rf} vs {truth} (err {err:.2e} sample)",
                    c.sr,
                    c.period
                );
            }
        }
    }
    eprintln!("U-23 clean ACF: worst refined error {worst:.2e} sample (target 1e-3)");
}

/// Noisy ACFs (SNR 30 / 10 / 0 dB, 5 s at 8 kHz): ripples beside the peak are never taken
/// (the sample is within ±1 of the true one), lag 0 is never a target, and the refined period
/// stays close to the truth (measured error reported).
#[test]
fn noisy_acf_snaps_to_the_period_not_a_ripple() {
    let (sr, period) = (8000.0, 0.106_667 * 8000.0);
    // At 0 dB the white noise's ACF ripple (≈ 1/√N per lag) can lift the sample next to the
    // true one above it: a sample off by one is physics, not a ripple taken.
    for (snr, tol, reach) in [(30.0, 5e-3, 1.0), (10.0, 0.15, 1.0), (0.0, 1.0, 1.5)] {
        let mut worst: f64 = 0.0;
        for seed in 1..=4u64 {
            let x = periodic(sr, period, 40, 40_000, Some(snr), seed);
            let r = acf(&x, 3000, true, &no_progress).unwrap();
            for m in 1..=3usize {
                let truth = period * m as f64;
                for off in [-11i64, -6, 6, 11] {
                    let aim = (truth.round() as i64 + off) as usize;
                    let (k, rf) = snap(&r, aim, 12).expect("a peak");
                    assert!(
                        (k as f64 - truth).abs() <= reach,
                        "SNR {snr} seed {seed} m {m} aim {aim}: took {k} (truth {truth})"
                    );
                    worst = worst.max((rf - truth).abs());
                }
            }
        }
        eprintln!("U-23 ACF SNR {snr} dB: worst refined error {worst:.2e} sample");
        assert!(worst < tol, "SNR {snr}: worst {worst} > {tol}");
    }
}

/// A short period (20.25 samples, harmonics up to 0.3·SR): a peak a few samples wide; the
/// refinement is still within the documented "few hundredths of a sample" and never more than
/// ½ sample from the chosen sample. (Measured: harmonics up to 0.44·SR → 0.07 sample.)
#[test]
fn narrow_peak_refinement_is_bounded() {
    let (sr, period) = (8000.0, 20.25);
    let x = periodic(sr, period, 6, 40_000, None, 3);
    let r = acf(&x, 200, true, &no_progress).unwrap();
    let mut worst: f64 = 0.0;
    for m in 1..=8usize {
        let truth = period * m as f64;
        let (k, rf) = snap(&r, truth.round() as usize, 3).expect("a peak");
        assert!((k as f64 - truth).abs() <= 0.5, "m {m}: {k} vs {truth}");
        assert!((rf - k as f64).abs() <= 0.5);
        worst = worst.max((rf - truth).abs());
    }
    eprintln!("U-23 narrow ACF peak (20.25 samples): worst refined error {worst:.3} sample");
    assert!(worst < 0.06, "narrow peak: {worst}");
}

/// The marker near the fundamental goes to the fundamental's peak, not to a stronger peak of
/// a harmonic / the next period outside the window, nor to lag 0: an ACF with a strong
/// secondary structure (a sub-frame at P/3) still gives P when aimed at P.
#[test]
fn right_peak_near_the_fundamental() {
    let (sr, period) = (8000.0, 600.4);
    // Frame P with a strong component at 3·f0 (sub-frame P/3): ACF peaks at P/3, 2P/3, P.
    let f0 = sr / period;
    let mut tones: Vec<(f64, f64, f64)> = (1..=30)
        .map(|h| (f64::from(h) * f0, 0.2 / f64::from(h), f64::from(h) * 1.1))
        .collect();
    tones[2].1 = 2.0;
    let x = sa_gen::multitone(sr, 40_000, &tones);
    let r = acf(&x, 1400, true, &no_progress).unwrap();
    // The sub-frame peaks: the nearest one (its maximum is pulled a little by the other
    // harmonics, so only the sample is checked).
    for (truth, aim) in [(period / 3.0, 205usize), (2.0 * period / 3.0, 395)] {
        let (k, _) = snap(&r, aim, 12).expect("a peak");
        assert!((k as f64 - truth).abs() <= 1.0, "aim {aim}: {k} vs {truth}");
    }
    // The frame: every harmonic peaks at P.
    for aim in [593usize, 607] {
        let (k, rf) = snap(&r, aim, 12).expect("a peak");
        assert_eq!(k, 600, "aim {aim}");
        // The finite record's ACF estimate itself is off by a few 1e-3 sample here (dominant
        // 3rd harmonic, 5 s: measured −6.95e-3; 50 s: −2.1e-3) — not the refinement's error.
        assert!((rf - period).abs() < 0.01, "aim {aim}: {rf} vs {period}");
    }
    // In the zero-lag lobe: no target (lag 0 excluded, the lobe falls monotonically).
    assert_eq!(snap(&r, 1, 12), None);
    assert_eq!(snap(&r, 0, 12), None);
}

/// Tiny deterministic PRNG (no extra dev-dependency).
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 11
    }
    fn unit(&mut self) -> f64 {
        self.next() as f64 / (1u64 << 53) as f64
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// Property: `snap_peak` equals a brute-force reference on random curves (with plateaus and
/// ties), random windows and `first`: the result is a local maximum (higher than the sample
/// before, not lower than the one after) inside `[max(at−half, first, 1), min(at+half, len−2)]`,
/// the highest such, the nearest to `at` among equals; `None` iff there is none.
#[test]
fn snap_peak_matches_a_brute_force_reference() {
    let mut g = Lcg(0x5eed_0023);
    for case in 0..4000 {
        let len = g.below(60);
        // Quantized values: plenty of ties and plateaus.
        let ys: Vec<f64> = (0..len).map(|_| (g.below(7) as f64) - 3.0).collect();
        let at = g.below(len + 10);
        let half = g.below(15);
        let first = g.below(3);
        let y = |i: usize| ys[i];
        let got = snap_peak(y, len, at, half, first);
        let want = if len < 3 {
            None
        } else {
            let lo = at.saturating_sub(half).max(first).max(1);
            let hi = (at + half).min(len - 2);
            let mut best: Option<usize> = None;
            for k in lo..=hi.max(lo) {
                if k > hi {
                    break;
                }
                if !(ys[k] > ys[k - 1] && ys[k] >= ys[k + 1]) {
                    continue;
                }
                best = match best {
                    None => Some(k),
                    Some(b) if ys[k] > ys[b] => Some(k),
                    Some(b) if ys[k] == ys[b] && k.abs_diff(at) < b.abs_diff(at) => Some(k),
                    keep => keep,
                };
            }
            best
        };
        assert_eq!(
            got, want,
            "case {case}: len {len} at {at} half {half} first {first} y {ys:?}"
        );
    }
}

/// Property: the parabolic refinement is exact on parabolas whose vertex is within ½ sample of
/// the middle sample, never moves the peak by more than ½ sample, and is finite (0 offset) on
/// non-finite or non-concave neighbours.
#[test]
fn parabolic_refinement_invariants() {
    let mut g = Lcg(42);
    for _ in 0..20_000 {
        let x0 = g.unit() - 0.5; // vertex offset −0.5…0.5
        let a = 1e-6 + g.unit() * 100.0; // curvature
        let c = (g.unit() - 0.5) * 1e3; // level
        let f = |x: f64| c - a * (x - x0) * (x - x0);
        let off = parabolic_offset(f(-1.0), f(0.0), f(1.0));
        let tol = 1e-9 * (1.0 + c.abs() / a);
        assert!(
            (off - x0).abs() < tol.max(1e-9),
            "x0 {x0} a {a} c {c}: {off}"
        );
        // refine_peak on a sampled parabola around a random k.
        let k = 1 + g.below(50);
        let ys: Vec<f64> = (0..60)
            .map(|i| c - a * (i as f64 - k as f64 - x0).powi(2))
            .collect();
        let r = refine_peak(|i| ys[i], ys.len(), k);
        assert!((r - (k as f64 + x0)).abs() < tol.max(1e-9) * 10.0);
        // Arbitrary triples: bounded, finite.
        let (p, q, s) = (
            (g.unit() - 0.5) * 10.0,
            (g.unit() - 0.5) * 10.0,
            (g.unit() - 0.5) * 10.0,
        );
        let o = parabolic_offset(p, q, s);
        assert!(o.is_finite() && o.abs() <= 0.5, "{p} {q} {s}: {o}");
    }
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(parabolic_offset(bad, 1.0, 0.0), 0.0);
        assert_eq!(parabolic_offset(0.0, 1.0, bad), 0.0);
        assert_eq!(parabolic_offset(0.0, bad, 0.0), 0.0);
    }
    // A flat top (two equal samples): the vertex is halfway between them.
    assert!((parabolic_offset(0.0, 1.0, 1.0) - 0.5).abs() < 1e-12);
}
