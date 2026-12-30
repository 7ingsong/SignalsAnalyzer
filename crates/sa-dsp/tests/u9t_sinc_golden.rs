//! Tester's golden / edge-case tests of the U-9 band-limited (Kaiser-windowed sinc)
//! reconstruction `sa_dsp::sinc` used by the time plots (WF, Waveform strip, FSK trace, OFDM
//! review).
//!
//! * multi-tone (sa-gen) and linear chirp (test-generated) signals below 0.4·fs: the
//!   reconstruction between the samples is within 1e-3 of the analytic signal (away from the
//!   32-sample mirror zones at the ends), also with random phases (deterministic sweep);
//! * exact at every sample (sinc_at, sinc_fill on an integer grid, sinc_fill_grid);
//! * mirrored ends: a constant stays flat and a ramp stays a ramp up to the ends;
//! * 1, 2, 3 sample series, positions outside the series, huge / NaN positions;
//! * a NaN sample stays local (±32 samples), infinities too;
//! * timing: one 4000-point call at the 4 px / sample threshold.

use std::f64::consts::PI;
use std::time::Instant;

use sa_core::Samples;
use sa_dsp::sinc::{HALF_TAPS, sinc_at, sinc_fill, sinc_fill_grid};

fn real(s: Samples) -> Vec<f32> {
    s.as_real().unwrap().to_vec()
}

/// Deterministic uniform numbers in [0, 1).
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Worst |reconstruction − truth| over `t ∈ [lo, hi]` on a fine non-integer grid.
fn worst_err(x: &[f32], truth: impl Fn(f64) -> f64, lo: f64, hi: f64, dt: f64) -> (f64, f64) {
    let n = ((hi - lo) / dt) as usize;
    let mut out = vec![0.0f32; n];
    sinc_fill(x.len(), |i| x[i], lo, dt, &mut out);
    let mut worst = (0.0f64, lo);
    for (k, &v) in out.iter().enumerate() {
        let t = lo + k as f64 * dt;
        let e = (f64::from(v) - truth(t)).abs();
        if e > worst.0 {
            worst = (e, t);
        }
    }
    worst
}

/// U-9 golden: a sum of four tones from 0.03·fs to 0.39·fs (total amplitude 0.95) is
/// reconstructed between the samples to < 1e-3, at two sample rates.
#[test]
fn multitone_between_samples() {
    for sr in [8000.0, 2.4e6] {
        let tones = [
            (0.03 * sr, 0.3, 0.1),
            (0.137 * sr, 0.25, 1.3),
            (0.271 * sr, 0.2, 2.9),
            (0.39 * sr, 0.2, 4.4),
        ];
        let n = 3000;
        let x = real(sa_gen::multitone(sr, n, &tones));
        let truth = |t: f64| {
            tones
                .iter()
                .map(|&(f, a, p)| a * (2.0 * PI * f * t / sr + p).sin())
                .sum::<f64>()
        };
        let (e, at) = worst_err(&x, truth, 64.0, (n - 64) as f64, 0.0173);
        println!("multitone sr {sr}: worst error {e:.3e} at t = {at:.3}");
        assert!(e < 1e-3, "sr {sr}: error {e} at t = {at}");
    }
}

/// U-9 golden: a linear chirp 0.01·fs → 0.39·fs (slow sweep: band-limited to < 0.4·fs).
#[test]
fn chirp_between_samples() {
    let n = 20_000usize;
    let (f0, f1) = (0.01, 0.39); // cycles / sample
    let k = (f1 - f0) / n as f64;
    let ph = |t: f64| 2.0 * PI * (f0 * t + 0.5 * k * t * t) + 0.7;
    let x: Vec<f32> = (0..n).map(|i| (0.9 * ph(i as f64).sin()) as f32).collect();
    let (e, at) = worst_err(&x, |t| 0.9 * ph(t).sin(), 64.0, (n - 64) as f64, 0.0911);
    println!("chirp: worst error {e:.3e} at t = {at:.3}");
    assert!(e < 1e-3, "chirp error {e} at t = {at}");
}

/// U-9 golden (property-style sweep): 40 random tones in (0, 0.4·fs) with random amplitude
/// and phase, measured at random fractional positions.
#[test]
fn random_tones_property() {
    let mut r = Lcg(0x5eed_0009);
    let n = 600;
    let mut worst_rel = 0.0f64;
    for _ in 0..40 {
        let f = 0.002 + 0.398 * r.next();
        let a = 0.05 + 0.95 * r.next();
        let p = 2.0 * PI * r.next();
        let x = real(sa_gen::tone(1.0, n, f, a, p));
        for _ in 0..300 {
            let t = 64.0 + (n as f64 - 128.0) * r.next();
            let v = f64::from(sinc_at(n, |i| x[i], t));
            let want = a * (2.0 * PI * f * t + p).sin();
            worst_rel = worst_rel.max((v - want).abs() / a);
        }
    }
    println!("random tones: worst relative error {worst_rel:.3e}");
    assert!(worst_rel < 1e-3, "relative error {worst_rel}");
}

/// Exact at every sample: single positions, an integer grid, and the sub-sample grid, for a
/// noisy signal (any values) — bit-identical, including the first and last samples.
#[test]
fn exact_at_every_sample() {
    let x = real(sa_gen::add_awgn(
        &sa_gen::multitone(8000.0, 257, &[(700.0, 0.4, 0.0), (3100.0, 0.3, 1.0)]),
        3.0,
        77,
    ));
    let n = x.len();
    for (i, &v) in x.iter().enumerate() {
        assert_eq!(sinc_at(n, |k| x[k], i as f64).to_bits(), v.to_bits(), "{i}");
    }
    let mut out = vec![0.0f32; n];
    sinc_fill(n, |k| x[k], 0.0, 1.0, &mut out);
    assert_eq!(out, x);
    for sub in [1usize, 2, 4, 5, 13, 64, 512] {
        let mut g = vec![0.0f32; (n - 1) * sub + 1];
        sinc_fill_grid(n, |k| x[k], 0, sub, &mut g);
        for (i, &v) in x.iter().enumerate() {
            assert_eq!(g[i * sub].to_bits(), v.to_bits(), "sub {sub} sample {i}");
        }
    }
}

/// Mirrored ends: a constant stays flat everywhere (no ringing towards zero at the ends), and
/// a ramp stays within a small fraction of one step of the straight line up to its ends.
#[test]
fn mirrored_ends_constant_and_ramp() {
    for len in [5usize, 31, 64, 100, 1000] {
        let c = vec![0.75f32; len];
        let mut g = vec![0.0f32; (len - 1) * 32 + 1];
        sinc_fill_grid(len, |i| c[i], 0, 32, &mut g);
        let worst = g.iter().fold(0.0f32, |a, &v| a.max((v - 0.75).abs()));
        println!(
            "constant len {len}: worst {worst:.3e} (relative {:.3e})",
            worst / 0.75
        );
        assert!(worst / 0.75 < 2e-3, "constant len {len}: {worst}");
    }
    // Ramp 0 … 1 over 200 samples (step 1/199): error vs the line, worst at the ends.
    let len = 200;
    let step = 1.0 / (len - 1) as f64;
    let ramp: Vec<f32> = (0..len).map(|i| (i as f64 * step) as f32).collect();
    let mut g = vec![0.0f32; (len - 1) * 16 + 1];
    sinc_fill_grid(len, |i| ramp[i], 0, 16, &mut g);
    let mut worst = (0.0f64, 0.0f64);
    for (j, &v) in g.iter().enumerate() {
        let t = j as f64 / 16.0;
        let e = (f64::from(v) - t * step).abs();
        if e > worst.0 {
            worst = (e, t);
        }
    }
    println!(
        "ramp: worst {:.3e} = {:.3} steps at t = {}",
        worst.0,
        worst.0 / step,
        worst.1
    );
    // The mirror turns the ramp into |t| at the ends: the band-limited corner is rounded
    // (below a quarter step), but it must not ring — no overshoot outside the ramp's range,
    // no local extrema (monotonic), and beyond 2 samples from an end it is a line again.
    assert!(
        worst.0 < 0.25 * step,
        "ramp: {} steps at t = {}",
        worst.0 / step,
        worst.1
    );
    let min = g.iter().copied().fold(f32::INFINITY, f32::min);
    let max = g.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    println!("ramp range {min:.3e} … {max:.6}");
    assert!(
        min >= -1e-6 && max <= 1.0 + 1e-6,
        "overshoot: {min} … {max}"
    );
    let back = g.windows(2).map(|w| w[0] - w[1]).fold(0.0f32, f32::max);
    println!(
        "ramp: largest backward step {back:.3e} (grid step {:.3e})",
        step / 16.0
    );
    assert!(back <= 1e-6, "not monotonic: steps back by {back}");
    // The rounding of the corner decays away from the ends and is gone beyond the kernel's
    // reach (32 samples).
    let beyond = |d: f64| {
        g.iter()
            .enumerate()
            .filter(|(j, _)| {
                let t = *j as f64 / 16.0;
                t >= d && t <= (len - 1) as f64 - d
            })
            .map(|(j, &v)| (f64::from(v) - j as f64 / 16.0 * step).abs() / step)
            .fold(0.0f64, f64::max)
    };
    let prof: Vec<(f64, f64)> = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
        .iter()
        .map(|&d| (d, beyond(d)))
        .collect();
    println!("ramp: worst error (steps) beyond d samples from the ends: {prof:?}");
    assert!(
        prof.windows(2).all(|w| w[1].1 <= w[0].1 + 1e-9),
        "decays: {prof:?}"
    );
    assert!(prof[1].1 < 0.1, "2 samples in: {prof:?}");
    // Beyond the kernel only the reconstruction's own error is left (as for a constant:
    // ≈ 2e-5 of full scale here).
    assert!(prof[5].1 * step < 3e-5, "beyond the kernel: {prof:?}");
    // Inside the ramp (away from the kinks of the mirror) it is a straight line.
    let inner = g[40 * 16..160 * 16]
        .iter()
        .enumerate()
        .map(|(j, &v)| (f64::from(v) - (40.0 + j as f64 / 16.0) * step).abs())
        .fold(0.0f64, f64::max);
    assert!(inner < 3e-5, "inner ramp error {inner}");
}

/// 1, 2 and 3 samples: exact at the samples, finite and bounded between them and outside;
/// no panic for positions far outside, huge or non-finite.
#[test]
fn very_short_series() {
    let one = [0.4f32];
    let two = [0.2f32, -0.6];
    let three = [1.0f32, -1.0, 0.5];
    let series: [&[f32]; 3] = [&one, &two, &three];
    for x in series {
        let n = x.len();
        let get = |i: usize| x[i];
        for (i, &v) in x.iter().enumerate() {
            assert_eq!(sinc_at(n, get, i as f64), v);
        }
        let (lo, hi) = x
            .iter()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &v| {
                (a.min(v), b.max(v))
            });
        let peak = lo.abs().max(hi.abs());
        let mut worst = 0.0f32;
        for k in -400..=400 {
            let t = k as f64 * 0.0137;
            let v = sinc_at(n, get, t);
            assert!(v.is_finite(), "len {n} t {t}");
            worst = worst.max(v.abs());
        }
        // A mirrored 1–3 sample series is periodic; its band-limited form may overshoot a
        // little, never by orders of magnitude.
        assert!(worst <= 2.0 * peak, "len {n}: {worst} vs peak {peak}");
        for t in [
            1e9,
            -1e9,
            1e16,
            -1e16,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ] {
            assert!(sinc_at(n, get, t).is_finite(), "len {n} t {t}");
        }
        let mut out = vec![0.0f32; 10];
        sinc_fill(n, get, -3.3, 0.71, &mut out);
        assert!(out.iter().all(|v| v.is_finite()));
        sinc_fill_grid(n, get, -5, 7, &mut out);
        assert!(out.iter().all(|v| v.is_finite()));
    }
    // One sample is a constant: flat everywhere.
    for k in 0..50 {
        let v = sinc_at(1, |i| one[i], -1.0 + k as f64 * 0.0613);
        assert!((v - 0.4).abs() < 1e-3, "{v}");
    }
    // Two samples between them: inside [min, max] (DC + Nyquist, zero crossings at .5).
    let mid = sinc_at(2, |i| two[i], 0.5);
    assert!((mid - (-0.2)).abs() < 2e-3, "{mid}");
    // Empty series.
    assert_eq!(sinc_at(0, |_| unreachable!(), 0.3), 0.0);
    let mut out = vec![1.0f32; 4];
    sinc_fill(0, |_| unreachable!(), 0.0, 0.5, &mut out);
    assert!(out.iter().all(|&v| v == 0.0));
}

/// A NaN sample affects only the fractional positions within ±32 samples of it: at its
/// distance ≥ 32 the result is identical to the series with that sample set to 0; every other
/// sample position stays exact. Same for an infinite sample, and for a NaN at an end (its
/// mirror image is local too).
#[test]
fn nan_stays_local() {
    let n = 400;
    let base = real(sa_gen::tone(8000.0, n, 1100.0, 0.5, 0.3));
    for (k, bad) in [
        (200usize, f32::NAN),
        (200, f32::INFINITY),
        (0, f32::NAN),
        (n - 1, f32::NAN),
        (5, f32::NEG_INFINITY),
    ] {
        let mut x = base.clone();
        x[k] = bad;
        let mut z = base.clone();
        z[k] = 0.0;
        let h = HALF_TAPS as f64;
        let mut contaminated = 0usize;
        for j in 0..(n - 1) * 8 {
            let t = j as f64 / 8.0;
            let v = sinc_at(n, |i| x[i], t);
            let d = (t - k as f64).abs();
            // The mirror images of k about 0 and n − 1.
            let dm = d
                .min((t + k as f64).abs())
                .min((t - (2.0 * (n - 1) as f64 - k as f64)).abs());
            if t.fract() == 0.0 && t as usize != k {
                assert_eq!(v, x[t as usize], "sample {t} exact (bad at {k})");
            } else if dm >= h {
                assert_eq!(
                    v.to_bits(),
                    sinc_at(n, |i| z[i], t).to_bits(),
                    "t {t}: bad sample at {k} leaked"
                );
            } else if !v.is_finite() {
                contaminated += 1;
            }
        }
        // Not more than the ±32 sample neighbourhood (8 points per sample).
        assert!(contaminated <= 2 * 32 * 8, "{k}: {contaminated}");
    }
}

/// Timing (U-9 budget: a strongly zoomed plot redraws every frame). One call over 4000 px at
/// the 4 px / sample threshold (1000 samples, 4 points each → 4001 points), and the FSK trace
/// case (view ± one span: 3× that). Gross bound here (50 ms: about 0.4 / 0.8 ms on a desktop
/// in debug, but the shared CI runners, Windows debug in particular, are much slower); the
/// U-9 3 ms budget is `slow_u9t_sinc_timing.rs`.
#[test]
fn timing_4000_px_at_threshold() {
    let x = real(sa_gen::add_awgn(
        &sa_gen::tone(48_000.0, 200_000, 5000.0, 0.5, 0.0),
        20.0,
        3,
    ));
    let mut out = vec![0.0f32; 4001];
    let mut big = vec![0.0f32; 3 * 4000 + 1];
    // Warm the kernel table.
    sinc_fill_grid(x.len(), |i| x[i], 1000, 4, &mut out);
    let reps = 20;
    let t0 = Instant::now();
    for r in 0..reps {
        sinc_fill_grid(x.len(), |i| x[i], 50_000 + r, 4, &mut out);
    }
    let one = t0.elapsed().as_secs_f64() / reps as f64;
    let t0 = Instant::now();
    for r in 0..reps {
        sinc_fill_grid(x.len(), |i| x[i], 50_000 + r, 4, &mut big);
    }
    let three = t0.elapsed().as_secs_f64() / reps as f64;
    // Non-grid positions (sinc_fill, the WF's general case).
    let t0 = Instant::now();
    for r in 0..reps {
        sinc_fill(x.len(), |i| x[i], 70_000.3 + r as f64, 0.25, &mut out);
    }
    let fill = t0.elapsed().as_secs_f64() / reps as f64;
    println!(
        "sinc 4001 points: grid {:.3} ms, 12001 points {:.3} ms, fill {:.3} ms",
        one * 1e3,
        three * 1e3,
        fill * 1e3,
    );
    let limit = 0.05;
    assert!(one < limit, "4001 points took {:.3} ms", one * 1e3);
    assert!(
        fill < limit,
        "sinc_fill 4001 points took {:.3} ms",
        fill * 1e3
    );
    assert!(
        three < 3.0 * limit,
        "12001 points took {:.3} ms",
        three * 1e3
    );
}
