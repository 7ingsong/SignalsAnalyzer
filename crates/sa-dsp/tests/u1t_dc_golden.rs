//! U-1 tester: Remove DC offset (`sa_dsp::dc`) against ground truth.
//!
//! Golden: real and I/Q tones (sa-gen) plus a known offset at several sample rates, lengths and
//! SNRs; the offset is recovered to the exact `f64` mean of the `f32` samples; the spectrum is
//! unchanged except in the 0 Hz bin; the phase of the tone is unchanged.
//! Edge cases: empty, 1 sample, constant, all NaN, mixed NaN/±Inf, offset near full scale (no
//! clipping), a huge N against an exact integer sum, a zero-mean record bit-identical, applied
//! twice → second offset ≈ 0, progress / cancel.

use std::ops::ControlFlow;

use rustfft::FftPlanner;
use rustfft::num_complex::Complex64;
use sa_core::{Complex32, Samples};
use sa_dsp::dc::{DcOffset, compensated_sum, dc_offset, remove_dc, subtract_dc};
use sa_dsp::no_progress;

fn rd(x: &Samples) -> (Samples, DcOffset) {
    remove_dc(x, &no_progress).unwrap()
}

fn add_real(x: &Samples, off: f32) -> Samples {
    x.as_real()
        .unwrap()
        .iter()
        .map(|v| v + off)
        .collect::<Vec<f32>>()
        .into()
}

fn add_iq(x: &Samples, oi: f32, oq: f32) -> Samples {
    x.as_complex()
        .unwrap()
        .iter()
        .map(|c| Complex32::new(c.re + oi, c.im + oq))
        .collect::<Vec<_>>()
        .into()
}

/// Reference mean: plain `f64` sum (exact enough for N ≤ 10⁶ at the tolerances used).
fn ref_mean(v: impl Iterator<Item = f32>) -> f64 {
    let (mut s, mut n) = (0.0f64, 0usize);
    for x in v {
        if x.is_finite() {
            s += f64::from(x);
            n += 1;
        }
    }
    if n == 0 { 0.0 } else { s / n as f64 }
}

fn fft(v: &[Complex64]) -> Vec<Complex64> {
    let mut b = v.to_vec();
    FftPlanner::new().plan_fft_forward(b.len()).process(&mut b);
    b
}

fn spectrum(x: &Samples) -> Vec<Complex64> {
    let v: Vec<Complex64> = match x {
        Samples::Real(r) => r.iter().map(|&a| Complex64::new(a.into(), 0.0)).collect(),
        Samples::Complex(c) => c
            .iter()
            .map(|a| Complex64::new(a.re.into(), a.im.into()))
            .collect(),
    };
    fft(&v)
}

/// Golden: real tone + offset at several SR / lengths / SNRs. Offset recovered to 1e-12 of the
/// reference mean (absolute); the output mean is at f32 rounding level; every output sample is
/// `x − mean` rounded once.
#[test]
fn golden_real_tones_offset_recovered() {
    let mut worst_off = 0.0f64;
    let mut worst_out_mean = 0.0f64;
    for (sr, n, f) in [
        (8000.0, 1, 1000.0),
        (8000.0, 17, 1000.0),
        (8000.0, 40_000, 1234.5),
        (44_100.0, 65_537, 3000.0),
        (2.4e6, 1_048_577, 123_456.7),
        (100e6, 300_001, 7.77e6),
    ] {
        for snr in [f64::INFINITY, 20.0, 0.0] {
            for off in [-0.75f32, -0.0123, 3.0e-5, 0.4] {
                let tone = sa_gen::tone(sr, n, f, 0.2, 0.7);
                let tone = if snr.is_finite() {
                    sa_gen::add_awgn(&tone, snr, 11)
                } else {
                    tone
                };
                let x = add_real(&tone, off);
                let want = ref_mean(x.as_real().unwrap().iter().copied());
                let (y, dc) = rd(&x);
                assert!(dc.q.is_none());
                let e = (dc.i - want).abs();
                worst_off = worst_off.max(e);
                assert!(e < 1e-12, "sr {sr} n {n} off {off}: dc {} vs {want}", dc.i);
                let y = y.as_real().unwrap();
                assert_eq!(y.len(), n);
                for (a, b) in y.iter().zip(x.as_real().unwrap()) {
                    let exp = (f64::from(*b) - dc.i) as f32;
                    assert_eq!(a.to_bits(), exp.to_bits(), "sample not x − mean");
                }
                let m = ref_mean(y.iter().copied()).abs();
                worst_out_mean = worst_out_mean.max(m);
                assert!(m < 1e-7, "output mean {m}");
            }
        }
    }
    println!(
        "U-1 real: worst |dc − ref| = {worst_off:.3e}, worst output mean = {worst_out_mean:.3e}"
    );
}

/// Golden: I/Q tone + (I, Q) offsets: removed separately.
#[test]
fn golden_iq_tones_offsets_separate() {
    let mut worst = 0.0f64;
    for (sr, n, f) in [
        (8000.0, 3, -1000.0),
        (48_000.0, 48_000, -3000.0),
        (2.048e6, 500_001, 250_000.0),
        (100e6, 262_144, -31.25e6),
    ] {
        for snr in [f64::INFINITY, 10.0] {
            for (oi, oq) in [(-0.01f32, 0.02f32), (0.5, 0.0), (0.0, -0.3), (1e-6, -1e-6)] {
                let tone = sa_gen::complex_tone(sr, n, f, 0.45);
                let tone = if snr.is_finite() {
                    sa_gen::add_awgn(&tone, snr, 3)
                } else {
                    tone
                };
                let x = add_iq(&tone, oi, oq);
                let c = x.as_complex().unwrap();
                let (wi, wq) = (
                    ref_mean(c.iter().map(|v| v.re)),
                    ref_mean(c.iter().map(|v| v.im)),
                );
                let (y, dc) = rd(&x);
                let q = dc.q.expect("I/Q gives a Q offset");
                worst = worst.max((dc.i - wi).abs()).max((q - wq).abs());
                assert!((dc.i - wi).abs() < 1e-12, "I {} vs {wi}", dc.i);
                assert!((q - wq).abs() < 1e-12, "Q {q} vs {wq}");
                let y = y.as_complex().unwrap();
                assert!(ref_mean(y.iter().map(|v| v.re)).abs() < 1e-7);
                assert!(ref_mean(y.iter().map(|v| v.im)).abs() < 1e-7);
                for (a, b) in y.iter().zip(c) {
                    assert_eq!(a.re, (f64::from(b.re) - dc.i) as f32);
                    assert_eq!(a.im, (f64::from(b.im) - q) as f32);
                }
            }
        }
    }
    println!("U-1 I/Q: worst |dc − ref| = {worst:.3e}");
}

/// The known offset itself is recovered when the tone has a whole number of periods (its own
/// mean is ~0): accuracy vs the injected offset.
#[test]
fn golden_injected_offset_whole_periods() {
    let sr = 8000.0;
    // 1000 Hz at 8 kHz: 8 samples per period; 80 000 samples = 10 000 periods.
    let tone = sa_gen::tone(sr, 80_000, 1000.0, 0.5, 0.3);
    for off in [0.1234567f32, -0.987, 1e-4] {
        let (_, dc) = rd(&add_real(&tone, off));
        let e = (dc.i - f64::from(off)).abs();
        println!("U-1 injected offset {off}: error {e:.3e}");
        // Each sample x+off is rounded to f32 (≤ 6e-8 per sample, mostly cancelling).
        assert!(e < 2e-8, "offset {off}: got {}", dc.i);
    }
    let iq = sa_gen::complex_tone(sr, 80_000, 1000.0, 0.5);
    let (_, dc) = rd(&add_iq(&iq, -0.25, 0.0625));
    assert!((dc.i + 0.25).abs() < 2e-8, "{dc:?}");
    assert!((dc.q.unwrap() - 0.0625).abs() < 2e-8, "{dc:?}");
}

/// Only the 0 Hz bin changes: compare FFT bins before and after (real and I/Q, a length that
/// is not a power of two). Non-DC bins differ only by the f32 rounding of each sample.
#[test]
fn spectrum_unchanged_except_dc_bin() {
    for x in [
        add_real(
            &sa_gen::add_awgn(&sa_gen::tone(8000.0, 12_345, 1234.5, 0.3, 0.1), 20.0, 5),
            0.2,
        ),
        add_iq(
            &sa_gen::add_awgn(
                &sa_gen::complex_tone(48_000.0, 9_999, -7000.0, 0.3),
                20.0,
                6,
            ),
            -0.1,
            0.05,
        ),
    ] {
        let n = x.len();
        let (y, dc) = rd(&x);
        let (sx, sy) = (spectrum(&x), spectrum(&y));
        // DC bin: changed by exactly N·mean (complex for I/Q).
        let want = Complex64::new(dc.i, dc.q.unwrap_or(0.0)) * n as f64;
        let d0 = sx[0] - sy[0];
        assert!((d0 - want).norm() < 1e-6 * n as f64, "{d0} vs {want}");
        assert!(sy[0].norm() < 1e-4, "DC bin after: {}", sy[0]);
        // Other bins: |Δ| at the rounding level (each sample rounded once: ≤ 3e-8 · √N).
        let peak = sx.iter().skip(1).map(|c| c.norm()).fold(0.0, f64::max);
        let worst = sx
            .iter()
            .zip(&sy)
            .skip(1)
            .map(|(a, b)| (a - b).norm())
            .fold(0.0, f64::max);
        println!("U-1 spectrum N={n}: worst non-DC |Δbin| = {worst:.3e} (peak bin {peak:.1})");
        // Each sample is rounded once to f32 (≤ 3e-8 for |y| < 0.5): bounded by N · 3e-8 and,
        // in practice, ≥ 140 dB below the tone's bin.
        assert!(worst < 3e-8 * n as f64, "worst Δbin {worst}");
        assert!(worst < 1e-7 * peak, "worst Δbin {worst} vs peak {peak}");
    }
}

/// The phase of the tone is unchanged (DFT at the tone frequency, before and after): no filter,
/// no delay.
#[test]
fn phase_unchanged() {
    let dft = |v: &[f32], k: f64, n: usize| -> Complex64 {
        v.iter()
            .enumerate()
            .map(|(i, &a)| {
                let w = -2.0 * std::f64::consts::PI * k * i as f64 / n as f64;
                Complex64::from_polar(f64::from(a), w)
            })
            .sum()
    };
    let sr = 8000.0;
    let n = 16_000;
    for phase in [0.0, 0.7, -2.5] {
        let x = add_real(&sa_gen::tone(sr, n, 500.0, 0.3, phase), 0.33);
        let (y, _) = rd(&x);
        // 500 Hz at N/SR = 2 s: bin 1000.
        let a = dft(x.as_real().unwrap(), 1000.0, n);
        let b = dft(y.as_real().unwrap(), 1000.0, n);
        let dphi = (b / a).arg().abs();
        assert!(dphi < 1e-6, "phase moved by {dphi} rad");
        assert!(((b.norm() / a.norm()) - 1.0).abs() < 1e-6);
        // Sample-wise: no delay (the tone is the output, sample for sample).
        let t = sa_gen::tone(sr, n, 500.0, 0.3, phase);
        let err = y
            .as_real()
            .unwrap()
            .iter()
            .zip(t.as_real().unwrap())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(err < 1e-6, "{err}");
    }
    // I/Q: the analytic tone's phase per sample is unchanged.
    let t = sa_gen::complex_tone(sr, n, 700.0, 0.4);
    let (y, _) = rd(&add_iq(&t, 0.1, -0.2));
    let worst = y
        .as_complex()
        .unwrap()
        .iter()
        .zip(t.as_complex().unwrap())
        .map(|(a, b)| (a * b.conj()).arg().abs())
        .fold(0.0f32, f32::max);
    assert!(worst < 1e-5, "I/Q phase error {worst}");
}

// ------------------------------------------------------------------------------- edge cases

#[test]
fn empty_input() {
    for x in [
        Samples::from(Vec::<f32>::new()),
        Samples::from(Vec::<Complex32>::new()),
    ] {
        let (y, dc) = rd(&x);
        assert_eq!(y.len(), 0);
        assert_eq!(dc.i, 0.0);
        assert_eq!(dc.q.is_some(), matches!(x, Samples::Complex(_)));
        assert_eq!(dc.q.unwrap_or(0.0), 0.0);
        // Progress still reaches the end.
        let last = std::sync::Mutex::new(0.0f32);
        remove_dc(&x, &|f| {
            *last.lock().unwrap() = f;
            ControlFlow::Continue(())
        })
        .unwrap();
        let l = *last.lock().unwrap();
        assert!((l - 1.0).abs() < 1e-6, "{l}");
    }
}

#[test]
fn one_sample_and_constant() {
    let (y, dc) = rd(&vec![0.37f32].into());
    assert_eq!(dc.i, f64::from(0.37f32));
    assert_eq!(y.as_real().unwrap(), &[0.0]);
    let (y, dc) = rd(&vec![Complex32::new(-0.5, 0.25)].into());
    assert_eq!((dc.i, dc.q), (-0.5, Some(0.25)));
    assert_eq!(y.as_complex().unwrap(), &[Complex32::new(0.0, 0.0)]);
    // All identical (an awkward f32 value, many samples spanning several chunks).
    let v = 0.1f32;
    let n = sa_dsp::dc::CHUNK * 2 + 12_345;
    let (y, dc) = rd(&vec![v; n].into());
    assert_eq!(dc.i, f64::from(v), "constant mean must be exact");
    assert!(y.as_real().unwrap().iter().all(|&s| s == 0.0));
    // DC-only full scale.
    let (y, dc) = rd(&vec![-1.0f32; 1000].into());
    assert_eq!(dc.i, -1.0);
    assert!(y.as_real().unwrap().iter().all(|&s| s == 0.0));
}

#[test]
fn all_nan_and_mixed_non_finite() {
    let (y, dc) = rd(&vec![f32::NAN; 100].into());
    assert_eq!(dc.i, 0.0);
    assert!(y.as_real().unwrap().iter().all(|s| s.is_nan()));
    // Mixed: NaN, ±Inf left in place and out of the mean.
    let mut v: Vec<f32> = (0..1000)
        .map(|k| 0.25 + 0.1 * ((k % 7) as f32 - 3.0))
        .collect();
    v[0] = f32::NAN;
    v[10] = f32::INFINITY;
    v[999] = f32::NEG_INFINITY;
    v[500] = f32::NAN;
    let want = ref_mean(v.iter().copied());
    let (y, dc) = rd(&v.clone().into());
    assert!(dc.i.is_finite());
    assert!((dc.i - want).abs() < 1e-12, "{} vs {want}", dc.i);
    let y = y.as_real().unwrap();
    assert!(y[0].is_nan() && y[500].is_nan());
    assert_eq!(y[10], f32::INFINITY);
    assert_eq!(y[999], f32::NEG_INFINITY);
    assert!(ref_mean(y.iter().copied()).abs() < 1e-7);
    // I/Q: NaN in I only leaves Q's mean over all its samples.
    let c: Vec<Complex32> = (0..100)
        .map(|k| {
            Complex32::new(
                if k == 3 { f32::NAN } else { 0.5 },
                if k == 4 { f32::INFINITY } else { -0.25 },
            )
        })
        .collect();
    let (y, dc) = rd(&c.into());
    assert_eq!((dc.i, dc.q), (0.5, Some(-0.25)));
    let y = y.as_complex().unwrap();
    assert!(y[3].re.is_nan() && y[3].im == 0.0);
    assert!(y[4].im == f32::INFINITY && y[4].re == 0.0);
    // All I/Q NaN.
    let (_, dc) = rd(&vec![Complex32::new(f32::NAN, f32::NAN); 10].into());
    assert_eq!((dc.i, dc.q), (0.0, Some(0.0)));
}

/// Offset near full scale: the result is the tone itself (no clipping, no saturation, values
/// are not clamped to ±1 either: a pulse train near −1 with spikes to +1 gives values > 1).
#[test]
fn offset_near_full_scale_no_clipping() {
    let sr = 8000.0;
    let tone = sa_gen::tone(sr, 8000, 1000.0, 0.01, 0.0);
    for off in [0.989f32, -0.989] {
        let x = add_real(&tone, off);
        assert!(x.as_real().unwrap().iter().all(|v| v.abs() <= 1.0));
        let (y, _) = rd(&x);
        let err = y
            .as_real()
            .unwrap()
            .iter()
            .zip(tone.as_real().unwrap())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(err < 1e-6, "{err}");
    }
    // Mostly −1 with a +1 spike: mean ≈ −0.98, spike becomes ≈ +1.98 (float, not clipped).
    let mut v = vec![-1.0f32; 100];
    v[50] = 1.0;
    let (y, dc) = rd(&v.into());
    assert!((dc.i + 0.98).abs() < 1e-12);
    let y = y.as_real().unwrap();
    assert!((y[50] - 1.98).abs() < 1e-6, "{}", y[50]);
    assert!((y[0] + 0.02).abs() < 1e-6, "{}", y[0]);
}

/// Huge N: the compensated sum against an exact integer sum. Values 0.5 + j·2⁻²⁴ are exact in
/// f32; N = 2²⁵ + 3 samples (several chunks, a partial last block).
#[test]
fn huge_n_compensated_sum_exact() {
    let n: usize = (1 << 25) + 3;
    let step = (2.0f64).powi(-24);
    let j = |k: usize| ((k as u64).wrapping_mul(2_654_435_761) % (1 << 23)) as i64;
    let v: Vec<f32> = (0..n).map(|k| (0.5 + j(k) as f64 * step) as f32).collect();
    // Exact: Σ (2²³ + j) · 2⁻²⁴ in integers.
    let s_int: i128 = (0..n).map(|k| (1i128 << 23) + j(k) as i128).sum();
    let exact_sum = s_int as f64 * step; // s_int < 2⁵³ · … : one rounding at most
    let exact_mean = (s_int as f64 / n as f64) * step;
    let got_sum = compensated_sum(&v);
    let rel_sum = ((got_sum - exact_sum) / exact_sum).abs();
    let (_, dc) = rd(&v.into());
    let rel = ((dc.i - exact_mean) / exact_mean).abs();
    // Naive f32 accumulation for comparison.
    println!("U-1 huge N={n}: rel. error of sum {rel_sum:.3e}, of mean {rel:.3e} (target ≲ 1e-15)");
    assert!(rel_sum < 1e-15, "sum {got_sum} vs {exact_sum}");
    assert!(rel < 4e-16, "mean {} vs {exact_mean}", dc.i);
}

/// The compensated sum keeps tiny terms beside large ones (a naive f64 sum loses them).
#[test]
fn compensated_sum_cancellation() {
    // 1, then 10⁶ × 1e-8 (sum 0.01), then −1: exact 0.01 (up to the f32 rounding of 1e-8).
    let mut v = vec![1.0f32];
    v.extend(std::iter::repeat_n(1e-8f32, 1_000_000));
    v.push(-1.0);
    let exact = 1e6 * f64::from(1e-8f32);
    let got = compensated_sum(&v);
    assert!(((got - exact) / exact).abs() < 1e-12, "{got} vs {exact}");
    // Large ± values far beyond the usual range around a tiny residual.
    let mut w = Vec::new();
    for k in 0..200_000 {
        let big = 1e7f32 * if k % 2 == 0 { 1.0 } else { -1.0 };
        w.push(big);
        w.push(3.0e-3);
    }
    let want = 200_000.0 * f64::from(3.0e-3f32);
    let got = compensated_sum(&w);
    assert!(((got - want) / want).abs() < 1e-12, "{got} vs {want}");
}

/// A zero-mean record comes back bit-identical (the same buffer), real and I/Q, also with the
/// ± pairs scattered over different blocks / chunks.
#[test]
fn zero_mean_bit_identical() {
    let n = sa_dsp::dc::CHUNK + 1000;
    // Pairs (v, −v) adjacent.
    let v: Vec<f32> = (0..n)
        .map(|k| {
            let a = 0.1 + 0.8 * ((k / 2) as f32 * 0.618).fract();
            if k % 2 == 0 { a } else { -a }
        })
        .collect();
    let (y, dc) = rd(&v.clone().into());
    assert_eq!(dc.i, 0.0);
    assert_eq!(y.as_real().unwrap(), &v[..]);
    // The first half and the negated first half, so a value and its negative are far apart
    // (different parallel blocks and progress chunks).
    let h = n / 2;
    let mut w: Vec<f32> = v[..h].iter().map(|x| x.abs() * 0.731).collect();
    w.extend(w.clone().iter().map(|x| -x));
    let (y, dc) = rd(&w.clone().into());
    println!("U-1 scattered ± pairs: computed mean {:e}", dc.i);
    assert_eq!(dc.i, 0.0, "exact mean is 0");
    assert_eq!(y.as_real().unwrap(), &w[..]);
    // I/Q.
    let c: Vec<Complex32> = (0..4000)
        .map(|k| {
            let s = if k % 2 == 0 { 1.0 } else { -1.0 };
            Complex32::new(s * 0.3, -s * 0.7)
        })
        .collect();
    let (y, dc) = rd(&c.clone().into());
    assert_eq!((dc.i, dc.q), (0.0, Some(0.0)));
    assert_eq!(y.as_complex().unwrap(), &c[..]);
}

/// Applying it twice: the second offset is ≈ 0 (rounding level of the f32 output).
#[test]
fn twice_second_offset_near_zero() {
    for x in [
        add_real(
            &sa_gen::add_awgn(&sa_gen::tone(8000.0, 100_001, 900.0, 0.3, 0.2), 10.0, 1),
            0.3,
        ),
        add_iq(
            &sa_gen::add_awgn(&sa_gen::complex_tone(48_000.0, 77_777, 900.0, 0.3), 10.0, 2),
            -0.7,
            0.123,
        ),
    ] {
        let (y, first) = rd(&x);
        let (z, second) = rd(&y);
        println!("U-1 twice: first {first:?}, second {second:?}");
        assert!(second.i.abs() < 1e-8, "{second:?}");
        assert!(second.q.unwrap_or(0.0).abs() < 1e-8, "{second:?}");
        // The second pass changes each sample by at most one f32 ulp-scale step.
        let max_diff = match (&y, &z) {
            (Samples::Real(a), Samples::Real(b)) => a
                .iter()
                .zip(b.iter())
                .map(|(p, q)| (p - q).abs())
                .fold(0.0f32, f32::max),
            (Samples::Complex(a), Samples::Complex(b)) => a
                .iter()
                .zip(b.iter())
                .map(|(p, q)| (p - q).norm())
                .fold(0.0f32, f32::max),
            _ => unreachable!(),
        };
        assert!(max_diff < 1e-7, "{max_diff}");
    }
}

/// `dc_offset` + `subtract_dc` = `remove_dc`; the result does not depend on the thread count.
#[test]
fn split_api_and_thread_independence() {
    let x = add_real(
        &sa_gen::add_awgn(&sa_gen::tone(8000.0, 3_000_017, 50.0, 0.3, 0.0), 0.0, 9),
        0.01,
    );
    let dc = dc_offset(&x, &no_progress).unwrap();
    let y = subtract_dc(&x, &dc, &no_progress).unwrap();
    let (y2, dc2) = rd(&x);
    assert_eq!(dc, dc2);
    assert_eq!(y, y2);
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let (y1, dc1) = one.install(|| rd(&x));
    assert_eq!(
        dc1.i.to_bits(),
        dc.i.to_bits(),
        "thread count changed the mean"
    );
    assert_eq!(y1, y);
}

/// Cancel mid-job (in the mean pass and in the subtraction pass); progress is monotone and
/// ends at 1.
#[test]
fn cancel_mid_job_and_progress() {
    let x = add_real(
        &sa_gen::tone(8000.0, sa_dsp::dc::CHUNK * 5, 50.0, 0.3, 0.0),
        0.2,
    );
    let seen = std::sync::Mutex::new(Vec::new());
    remove_dc(&x, &|f| {
        seen.lock().unwrap().push(f);
        ControlFlow::Continue(())
    })
    .unwrap();
    let s = seen.into_inner().unwrap();
    assert!(s.windows(2).all(|w| w[1] >= w[0]), "{s:?}");
    assert!((s.last().unwrap() - 1.0).abs() < 1e-6, "{s:?}");
    assert!(s.len() >= 10, "{s:?}");
    for stop_at in [0.2f32, 0.7] {
        let r = remove_dc(&x, &|f| {
            if f >= stop_at {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        });
        assert!(r.is_err(), "not cancelled at {stop_at}");
    }
}
