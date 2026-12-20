//! Whittaker–Shannon (band-limited) reconstruction of a sampled series between its samples,
//! for drawing strongly zoomed time plots (U-9: WF, the sonogram's Waveform strip, the FSK
//! trace, the OFDM review), and for the FSK / MFSK demodulator's values at the decision
//! instants below 3 samples per symbol (D-1: a phase-detector output near 2 samples per
//! symbol, where cubic interpolation loses the levels).
//!
//! The kernel is a Kaiser-windowed sinc of ±[`HALF_TAPS`] samples (β = [`BETA`]):
//! `k(x) = sinc(x) · I0(β·√(1 − (x/32)²)) / I0(β)` for `|x| < 32`. Accuracy targets:
//!
//! * **exact at the sample points**: an integer position returns the sample itself;
//! * a band-limited tone below 0.4·fs is reconstructed between the samples to better than
//!   1e-3 of its amplitude (tested at 0.02·fs … 0.4·fs), away from the ends of the
//!   series.
//!
//! **Edges:** the series is extended by **even (mirror) symmetry** about its first and last
//! samples (`x[−n] = x[n]`, `x[len − 1 + n] = x[len − 1 − n]`, repeated for series shorter
//! than the kernel), so a constant or slowly varying signal stays flat up to its ends — no
//! ringing towards zero. It is still exact at every sample. Positions outside `[0, len − 1]`
//! read the mirrored series (the plots never draw there).
//!
//! The kernel is read from a table of 1024 phases per sample with linear interpolation
//! (built once; error < 1e-6 per tap), so a position costs 64 multiply-adds and the series is
//! read through a closure: no copy of the samples, no allocation per call.

use std::sync::OnceLock;

use crate::window::bessel_i0;

/// Half length of the kernel in samples (64 taps in all).
pub const HALF_TAPS: usize = 32;
/// Kaiser β of the kernel window (side lobes ≈ −80 dB).
pub const BETA: f64 = 8.0;
/// Table phases per sample.
const PHASES: usize = 1024;

/// The windowed-sinc kernel at offset `x` (samples), computed directly.
pub fn kernel(x: f64) -> f64 {
    let h = HALF_TAPS as f64;
    if !x.is_finite() || x.abs() >= h {
        return 0.0;
    }
    let s = if x == 0.0 {
        1.0
    } else {
        let px = std::f64::consts::PI * x;
        px.sin() / px
    };
    let r = x / h;
    s * bessel_i0(BETA * (1.0 - r * r).max(0.0).sqrt()) / bessel_i0(BETA)
}

/// `kernel(i / PHASES)` for `i = 0 ..= HALF_TAPS·PHASES + 1` (the kernel is even).
fn table() -> &'static [f32] {
    static T: OnceLock<Vec<f32>> = OnceLock::new();
    T.get_or_init(|| {
        (0..=HALF_TAPS * PHASES + 1)
            .map(|i| kernel(i as f64 / PHASES as f64) as f32)
            .collect()
    })
}

/// Kernel from the table (linear interpolation between phases).
#[inline]
fn k_tab(tab: &[f32], x: f64) -> f64 {
    let p = x.abs() * PHASES as f64;
    let i = p as usize;
    if i + 1 >= tab.len() {
        return 0.0;
    }
    let f = p - i as f64;
    f64::from(tab[i]) * (1.0 - f) + f64::from(tab[i + 1]) * f
}

/// Index of the even (mirror) extension: `n` folded into `[0, len)` (period `2·(len − 1)`).
#[inline]
fn mirror(n: i64, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let p = 2 * (len as i64 - 1);
    let m = n.rem_euclid(p);
    if m < len as i64 {
        m as usize
    } else {
        (p - m) as usize
    }
}

#[inline]
fn eval(tab: &[f32], len: usize, get: &impl Fn(usize) -> f32, t: f64) -> f32 {
    if !t.is_finite() || len == 0 || t.abs() > 1e15 {
        return 0.0;
    }
    let n0 = t.floor();
    if t == n0 {
        // Exact at the samples (the kernel is 1 at 0 and 0 at the other integers).
        return get(mirror(n0 as i64, len));
    }
    // Taps n0 − 31 … n0 + 32: offsets t − n in (−32, 32).
    let h = HALF_TAPS as i64;
    let a = n0 as i64 - (h - 1);
    let b = n0 as i64 + h;
    let mut acc = 0.0f64;
    if a >= 0 && b < len as i64 {
        for n in a..=b {
            acc += f64::from(get(n as usize)) * k_tab(tab, t - n as f64);
        }
    } else {
        for n in a..=b {
            acc += f64::from(get(mirror(n, len))) * k_tab(tab, t - n as f64);
        }
    }
    acc as f32
}

/// The reconstruction of the series `get(0) … get(len − 1)` at the fractional sample
/// position `t` (mirror extension outside the series).
pub fn sinc_at(len: usize, get: impl Fn(usize) -> f32, t: f64) -> f32 {
    eval(table(), len, &get, t)
}

/// [`sinc_at`] at the positions `t0 + k·dt` for `k = 0 … out.len() − 1`, written to `out`
/// (the caller keeps the buffer between frames: no allocation here).
pub fn sinc_fill(len: usize, get: impl Fn(usize) -> f32, t0: f64, dt: f64, out: &mut [f32]) {
    let tab = table();
    for (k, o) in out.iter_mut().enumerate() {
        *o = eval(tab, len, &get, t0 + k as f64 * dt);
    }
}

/// [`sinc_at`] on a grid of `sub` points per sample starting at the sample `n0`:
/// `out[j]` is the value at `n0 + j / sub` (`j / sub` exact: every `sub`-th point is a
/// sample position and returns that sample exactly — a polyline through these points passes
/// through every sample).
pub fn sinc_fill_grid(
    len: usize,
    get: impl Fn(usize) -> f32,
    n0: i64,
    sub: usize,
    out: &mut [f32],
) {
    let tab = table();
    let sub = sub.max(1);
    for (j, o) in out.iter_mut().enumerate() {
        let t = (n0 + (j / sub) as i64) as f64 + (j % sub) as f64 / sub as f64;
        *o = eval(tab, len, &get, t);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sa_core::Samples;

    fn real(s: Samples) -> Vec<f32> {
        match s {
            Samples::Real(v) => v.to_vec(),
            Samples::Complex(_) => unreachable!(),
        }
    }

    #[test]
    fn kernel_shape() {
        assert_eq!(kernel(0.0), 1.0);
        for n in 1..32 {
            assert!(kernel(n as f64).abs() < 1e-12, "{n}");
        }
        assert_eq!(kernel(32.0), 0.0);
        assert_eq!(kernel(-40.0), 0.0);
        assert!((kernel(0.5) - kernel(-0.5)).abs() < 1e-15);
        // The table agrees with the direct kernel.
        for i in 0..2000 {
            let x = i as f64 * 0.0157;
            assert!((k_tab(table(), x) - kernel(x)).abs() < 1e-6, "{x}");
        }
    }

    #[test]
    fn exact_at_the_samples() {
        let x = real(sa_gen::add_awgn(
            &sa_gen::tone(8000.0, 300, 1234.0, 0.7, 0.3),
            10.0,
            5,
        ));
        let get = |i: usize| x[i];
        for (i, &v) in x.iter().enumerate() {
            assert_eq!(sinc_at(x.len(), get, i as f64), v, "sample {i}");
        }
        let mut out = vec![0.0; x.len()];
        sinc_fill(x.len(), get, 0.0, 1.0, &mut out);
        assert_eq!(out, x);
    }

    #[test]
    fn band_limited_tone_between_samples() {
        let sr = 8000.0;
        let n = 2000;
        for f in [0.02 * sr, 0.1 * sr, 0.25 * sr, 0.4 * sr] {
            let (amp, ph) = (0.8, 0.4);
            let x = real(sa_gen::tone(sr, n, f, amp, ph));
            let get = |i: usize| x[i];
            // Away from the ends (the mirror extension bends a tone within 32 samples of them).
            let t0 = 100.0;
            let dt = 0.013;
            let mut out = vec![0.0; 120_000];
            sinc_fill(n, get, t0, dt, &mut out);
            let mut worst = 0.0f64;
            for (k, &v) in out.iter().enumerate() {
                let t = t0 + k as f64 * dt;
                if t > (n - 100) as f64 {
                    break;
                }
                let want = amp * (2.0 * std::f64::consts::PI * f * t / sr + ph).sin();
                worst = worst.max((f64::from(v) - want).abs());
            }
            assert!(worst < 1e-3 * amp, "f {f}: error {worst}");
        }
    }

    #[test]
    fn complex_magnitude_of_interpolated_parts() {
        // |I + jQ| of a complex tone is the constant amplitude between the samples too.
        let s = sa_gen::complex_tone(8000.0, 1000, 1700.0, 0.5);
        let Samples::Complex(z) = s else {
            unreachable!()
        };
        for k in 0..500 {
            let t = 200.0 + k as f64 * 0.37;
            let i = sinc_at(z.len(), |n| z[n].re, t);
            let q = sinc_at(z.len(), |n| z[n].im, t);
            assert!(((i.hypot(q)) - 0.5).abs() < 5e-4, "t {t}");
        }
    }

    #[test]
    fn edges_are_mirrored() {
        let x = vec![1.0f32; 100];
        let get = |i: usize| x[i];
        // A constant stays flat up to the ends (no ringing towards zero).
        let mut out = vec![0.0; 99 * 16 + 1];
        sinc_fill_grid(100, get, 0, 16, &mut out);
        let worst = out.iter().fold(0.0f32, |a, &v| a.max((v - 1.0).abs()));
        assert!(worst < 2e-3, "{worst}");
        assert_eq!(sinc_at(100, get, 0.0), 1.0);
        assert_eq!(sinc_at(100, get, 99.0), 1.0);
        // The mirror: x[-n] = x[n], x[len-1+n] = x[len-1-n].
        let r: Vec<f32> = (0..50).map(|i| i as f32).collect();
        let g = |i: usize| r[i];
        assert_eq!(sinc_at(50, g, -3.0), 3.0);
        assert_eq!(sinc_at(50, g, 52.0), 46.0);
        assert!((sinc_at(50, g, -0.5) - sinc_at(50, g, 0.5)).abs() < 1e-6);
        assert_eq!(mirror(-1, 1), 0);
        assert_eq!(mirror(7, 3), 1);
        // Degenerate inputs.
        assert_eq!(sinc_at(0, get, 0.5), 0.0);
        assert_eq!(sinc_at(100, get, f64::NAN), 0.0);
        let one = [2.5f32];
        assert_eq!(sinc_at(1, |i| one[i], 0.0), 2.5);
        assert!((sinc_at(1, |i| one[i], 0.5) - 2.5).abs() < 1e-2);
    }

    #[test]
    fn grid_hits_every_sample() {
        let x = real(sa_gen::tone(8000.0, 200, 3200.0, 0.9, 0.2));
        let get = |i: usize| x[i];
        for sub in [1, 3, 7, 10] {
            let n0 = 37;
            let mut out = vec![0.0; 50 * sub + 1];
            sinc_fill_grid(x.len(), get, n0, sub, &mut out);
            for m in 0..=50 {
                assert_eq!(out[m * sub], x[n0 as usize + m], "sub {sub} sample {m}");
            }
        }
    }
}
