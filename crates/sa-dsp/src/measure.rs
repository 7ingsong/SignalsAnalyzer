//! Precise single-tone measurements (groundwork for C-3 Measurement of Freq; used by the
//! golden tests of the signal-preparation operations).
//!
//! [`tone`] finds the strongest spectral line in a band: a coarse search on a ×4 zero-padded
//! FFT, then a golden-section maximization of the windowed DTFT magnitude (`f64`). With the
//! 4-term Blackman-Harris window (side lobes −92 dB) a clean tone is located to better than
//! `1e-6` Hz on signals of ~10⁵ samples. For real signals the refinement maximizes the energy
//! of a windowed least-squares fit of `A·cos ωn + B·sin ωn`, which accounts for the mirror
//! image at −f (a plain |DTFT| peak is biased by it on short signals, up to ~4e-9 relative at
//! 700 samples). Amplitudes are exact for a real sine of amplitude `A` or a complex
//! exponential of magnitude `A`.

use rustfft::FftPlanner;
use sa_core::Samples;

use crate::fir::C64;
use crate::window::{Window, WindowKind};

/// A measured spectral line.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ToneEstimate {
    /// Frequency in Hz.
    pub freq: f64,
    /// Amplitude (real sine amplitude, or complex exponential magnitude).
    pub amp: f64,
}

/// Strongest line of `x` within `[lo, hi]` Hz (real signals: positive frequencies; complex:
/// signed). `None` for an empty signal or a band without FFT bins.
pub fn tone(x: &Samples, sr: f64, lo: f64, hi: f64) -> Option<ToneEstimate> {
    let n = x.len();
    if n == 0 || sr.is_nan() || sr <= 0.0 {
        return None;
    }
    let w = Window::new(WindowKind::BlackmanHarris, n);
    let data: Vec<C64> = match x {
        Samples::Real(v) => v
            .iter()
            .zip(&w.coeffs)
            .map(|(&s, &c)| C64::new(f64::from(s) * c, 0.0))
            .collect(),
        Samples::Complex(v) => v
            .iter()
            .zip(&w.coeffs)
            .map(|(s, &c)| C64::new(f64::from(s.re) * c, f64::from(s.im) * c))
            .collect(),
    };
    let g = (4 * n).next_power_of_two();
    let mut buf = data.clone();
    buf.resize(g, C64::new(0.0, 0.0));
    FftPlanner::<f64>::new()
        .plan_fft_forward(g)
        .process(&mut buf);
    let df = sr / g as f64;
    let freq_of = |k: usize| {
        if k <= g / 2 {
            k as f64 * df
        } else {
            (k as f64 - g as f64) * df
        }
    };
    let best = (0..g)
        .filter(|&k| {
            let f = freq_of(k);
            f >= lo && f <= hi
        })
        .max_by(|&a, &b| buf[a].norm_sqr().total_cmp(&buf[b].norm_sqr()))?;
    let real = matches!(x, Samples::Real(_));
    let win: Vec<C64> = if real {
        w.coeffs.iter().map(|&c| C64::new(c, 0.0)).collect()
    } else {
        Vec::new()
    };
    let sw = w.sum();
    // Real signals: windowed least-squares fit of `A·cos ωn + B·sin ωn` (models the mirror
    // image at −f exactly, so it does not bias the estimate); returns (explained energy,
    // amplitude). Complex: |DTFT| and its amplitude.
    let fit = |f: f64| -> (f64, f64) {
        let xw = dtft(&data, f / sr);
        if !real {
            return (xw.norm(), xw.norm() / sw);
        }
        let w2 = dtft(&win, 2.0 * f / sr);
        let (gcc, gss, gcs) = ((sw + w2.re) / 2.0, (sw - w2.re) / 2.0, -w2.im / 2.0);
        let (b1, b2) = (xw.re, -xw.im);
        let det = gcc * gss - gcs * gcs;
        if det.abs() < 1e-300 {
            return (xw.norm(), 2.0 * xw.norm() / sw);
        }
        let a = (gss * b1 - gcs * b2) / det;
        let b = (gcc * b2 - gcs * b1) / det;
        (a * b1 + b * b2, a.hypot(b))
    };
    let mag = |f: f64| fit(f).0;
    // Golden-section search on [f − df, f + df].
    let (mut a, mut b) = (freq_of(best) - df, freq_of(best) + df);
    let gr = (5f64.sqrt() - 1.0) / 2.0;
    let mut c = b - gr * (b - a);
    let mut d = a + gr * (b - a);
    let (mut fc, mut fd) = (mag(c), mag(d));
    for _ in 0..80 {
        if fc > fd {
            b = d;
            d = c;
            fd = fc;
            c = b - gr * (b - a);
            fc = mag(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + gr * (b - a);
            fd = mag(d);
        }
        if b - a < 1e-10 * sr / n as f64 {
            break;
        }
    }
    let freq = (a + b) / 2.0;
    Some(ToneEstimate {
        freq,
        amp: fit(freq).1,
    })
}

/// `Σ x[n]·e^{−j2πfn}` (`f` in cycles per sample), by phasor rotation with periodic
/// re-normalization.
fn dtft(x: &[C64], f: f64) -> C64 {
    let rot = C64::from_polar(1.0, -std::f64::consts::TAU * f);
    let mut p = C64::new(1.0, 0.0);
    let mut acc = C64::new(0.0, 0.0);
    for (i, &v) in x.iter().enumerate() {
        acc += v * p;
        p *= rot;
        if i % 1024 == 1023 {
            p = C64::from_polar(1.0, -std::f64::consts::TAU * (f * (i + 1) as f64).fract());
        }
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_real_and_complex_tones() {
        let sr = 8000.0;
        let x = sa_gen::tone(sr, 40_000, 1_234.567_891, 0.3, 0.4);
        let t = tone(&x, sr, 1000.0, 1500.0).unwrap();
        assert!((t.freq - 1_234.567_891).abs() < 1e-6, "{}", t.freq);
        assert!((t.amp - 0.3).abs() < 1e-5, "{}", t.amp);
        let x = sa_gen::complex_tone(sr, 30_000, -2000.123, 0.7);
        let t = tone(&x, sr, -4000.0, 4000.0).unwrap();
        assert!((t.freq + 2000.123).abs() < 1e-6, "{}", t.freq);
        assert!((t.amp - 0.7).abs() < 1e-5);
        assert!(tone(&Samples::from(Vec::<f32>::new()), sr, 0.0, 1.0).is_none());
    }

    #[test]
    fn short_real_tone_is_unbiased_for_any_phase() {
        // 720 samples, the mirror image 2f away: the LS fit keeps the error < 1e-9.
        let f = 24.0 * 0.345_678_9;
        for k in 0..40 {
            let x = sa_gen::tone(24.0, 720, f, 0.3, k as f64 * 0.157);
            let e = tone(&x, 24.0, f - 0.24, f + 0.24).unwrap();
            assert!(((e.freq - f) / f).abs() < 1e-9, "phase {k}: {}", e.freq);
            assert!((e.amp - 0.3).abs() < 1e-6, "{}", e.amp);
        }
    }
}
