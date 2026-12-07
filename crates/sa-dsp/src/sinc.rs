//! Whittaker–Shannon (band-limited) reconstruction of a sampled series between its samples,
//! for drawing strongly zoomed time plots (U-9: WF, the sonogram's Waveform strip, the FSK
//! trace, the OFDM review). **Display only**: no measurement or processing uses it.
//!
//! The kernel is a Kaiser-windowed sinc of ±[`HALF_TAPS`] samples (β = [`BETA`]):
//! `k(x) = sinc(x) · I0(β·√(1 − (x/32)²)) / I0(β)` for `|x| < 32`. Accuracy targets:
//!
//! * **exact at the sample points**: an integer position returns the sample itself;
//! * a band-limited tone below 0.4·fs is reconstructed between the samples to better than
//!   1e-3 of its amplitude (tested at 0.02·fs … 0.4·fs), away from the ends of the
//!   series.
//!
//! **Edges:** samples outside `[0, len)` count as **zero** (zero padding): the reconstruction
//! within 32 samples of an end rings slightly (it is still exact at the samples); positions
//! more than 32 samples outside the series are 0.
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

#[inline]
fn eval(tab: &[f32], len: usize, get: &impl Fn(usize) -> f32, t: f64) -> f32 {
    if !t.is_finite() || len == 0 {
        return 0.0;
    }
    let h = HALF_TAPS as f64;
    if t <= -h || t >= len as f64 - 1.0 + h {
        return 0.0;
    }
    let n0 = t.floor();
    if t == n0 {
        // Exact at the samples (the kernel is 1 at 0 and 0 at the other integers).
        return if t >= 0.0 && (t as usize) < len {
            get(t as usize)
        } else {
            0.0
        };
    }
    // Taps n0 − 31 … n0 + 32: offsets t − n in (−32, 32).
    let lo = (n0 - (h - 1.0)).max(0.0) as usize;
    let hi = ((n0 + h) as i64).min(len as i64 - 1);
    if hi < lo as i64 {
        return 0.0;
    }
    let mut acc = 0.0f64;
    for n in lo..=hi as usize {
        acc += f64::from(get(n)) * k_tab(tab, t - n as f64);
    }
    acc as f32
}

/// The reconstruction of the series `get(0) … get(len − 1)` at the fractional sample
/// position `t` (zero padding outside the series).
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
            // Away from the ends (zero padding rings within 32 samples of them).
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
    fn edges_are_zero_padded() {
        let x = vec![1.0f32; 100];
        let get = |i: usize| x[i];
        // Exact at the end samples, zero far outside, finite and bounded near the ends.
        assert_eq!(sinc_at(100, get, 0.0), 1.0);
        assert_eq!(sinc_at(100, get, 99.0), 1.0);
        assert_eq!(sinc_at(100, get, -32.0), 0.0);
        assert_eq!(sinc_at(100, get, 131.0), 0.0);
        assert_eq!(sinc_at(100, get, -5.0), 0.0, "integer outside: the padding");
        // Half a sample outside an end: about half the step (the zero-padded edge).
        let v = sinc_at(100, get, -0.5);
        assert!(v > 0.3 && v < 0.7, "{v}");
        // In the middle the DC level is kept.
        assert!((sinc_at(100, get, 50.5) - 1.0).abs() < 2e-3);
        // Degenerate inputs.
        assert_eq!(sinc_at(0, get, 0.5), 0.0);
        assert_eq!(sinc_at(100, get, f64::NAN), 0.0);
        let one = [2.5f32];
        assert_eq!(sinc_at(1, |i| one[i], 0.0), 2.5);
        assert!(sinc_at(1, |i| one[i], 0.5).abs() < 2.5);
    }
}
