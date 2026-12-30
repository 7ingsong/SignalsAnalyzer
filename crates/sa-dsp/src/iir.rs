//! Soft IIR filters of the WaveForm window: the low-pass with repeated passes ("cycles" of
//! soft filtering, W-3) and the high-pass / DC-block (W-4). State and coefficients in `f64`.
//!
//! * [`lowpass_cycles`]: every cycle is a **zero-phase** 2nd-order Butterworth low-pass
//!   applied forward and backward (bilinear transform with pre-warping). One cycle has the
//!   magnitude response `1/(1 + (f/fc)⁴)`: −6 dB at the cut-off, −24 dB/octave above it, no
//!   overshoot-free guarantee but very little ringing (it is the classic gentle smoothing of a
//!   discriminator output). `k` cycles give `1/(1 + (f/fc)⁴)ᵏ`. The ends are handled by an
//!   odd-symmetric extension of `2·sr/fc` samples and steady-state initial conditions, so a
//!   DC level or a slope passes through without edge transients.
//! * [`highpass`]: a **causal** 1st-order high-pass (−3 dB at the cut-off, 6 dB/octave), the
//!   model of an AC-coupled hardware discriminator: it turns long constant runs into decaying
//!   tails, as the hardware does. The filter starts in the steady state of the first sample.
//!
//! Complex signals are filtered per component.

use std::sync::atomic::{AtomicUsize, Ordering};

use rayon::prelude::*;
use sa_core::{Complex32, Samples};

use crate::progress::{Cancelled, Progress, no_progress};

/// Largest number of low-pass cycles.
pub const MAX_CYCLES: u32 = 64;

/// Highest cut-off of the IIR filters as a fraction of the sample rate (higher values are
/// clamped to it).
pub const MAX_FC_RATIO: f64 = 0.49;

/// Samples a filter pass runs between two progress / cancellation checks.
const CHECK_EVERY: usize = 1 << 16;

/// 2nd-order section `(b0, b1, b2, a1, a2)` of a Butterworth low-pass at `fc` (Hz).
fn butter2(fc: f64, sr: f64) -> [f64; 5] {
    let k = (std::f64::consts::PI * fc / sr).tan();
    let q = std::f64::consts::SQRT_2;
    let norm = 1.0 / (1.0 + q * k + k * k);
    let b0 = k * k * norm;
    [
        b0,
        2.0 * b0,
        b0,
        2.0 * (k * k - 1.0) * norm,
        (1.0 - q * k + k * k) * norm,
    ]
}

/// Run the section over `x` in place (direct form II transposed), starting in the steady
/// state of `x[0]`. Every [`CHECK_EVERY`] samples `check` gets the fraction done and may stop
/// the run (a long pass can be cancelled).
fn run(
    c: &[f64; 5],
    x: &mut [f64],
    check: &dyn Fn(f64) -> Result<(), Cancelled>,
) -> Result<(), Cancelled> {
    let [b0, b1, b2, a1, a2] = *c;
    let Some(&x0) = x.first() else {
        return Ok(());
    };
    let n = x.len();
    let mut z2 = (b2 - a2) * x0;
    let mut z1 = (b1 - a1) * x0 + z2;
    for (k, chunk) in x.chunks_mut(CHECK_EVERY).enumerate() {
        if k > 0 {
            check((k * CHECK_EVERY) as f64 / n as f64)?;
        }
        for v in chunk.iter_mut() {
            let xi = *v;
            let y = b0 * xi + z1;
            z1 = b1 * xi - a1 * y + z2;
            z2 = b2 * xi - a2 * y;
            *v = y;
        }
    }
    Ok(())
}

/// Reports `done / total` passes; `Err` when the callback asks to stop.
struct Passes<'a> {
    p: Progress<'a>,
    done: AtomicUsize,
    total: usize,
}

impl Passes<'_> {
    /// Progress inside the current pass (`frac` 0…1 of it); `Err` when asked to stop.
    fn within(&self, frac: f64) -> Result<(), Cancelled> {
        let d = self.done.load(Ordering::Relaxed) as f64 + frac.clamp(0.0, 1.0);
        if (self.p)((d / self.total.max(1) as f64) as f32).is_break() {
            Err(Cancelled)
        } else {
            Ok(())
        }
    }

    fn tick(&self) -> Result<(), Cancelled> {
        let d = self.done.fetch_add(1, Ordering::Relaxed) + 1;
        if (self.p)(d as f32 / self.total.max(1) as f32).is_break() {
            Err(Cancelled)
        } else {
            Ok(())
        }
    }
}

fn lowpass_component(
    x: &[f32],
    c: &[f64; 5],
    cycles: u32,
    pad: usize,
    passes: &Passes<'_>,
) -> Result<Vec<f32>, Cancelled> {
    let n = x.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let p = pad.min(n - 1);
    // Odd extension: x[−i] = 2·x[0] − x[i], x[n−1+i] = 2·x[n−1] − x[n−1−i].
    let mut v = Vec::with_capacity(n + 2 * p);
    let (first, last) = (f64::from(x[0]), f64::from(x[n - 1]));
    v.extend((1..=p).rev().map(|i| 2.0 * first - f64::from(x[i])));
    v.extend(x.iter().map(|&s| f64::from(s)));
    v.extend((1..=p).map(|i| 2.0 * last - f64::from(x[n - 1 - i])));
    for _ in 0..cycles {
        run(c, &mut v, &|f| passes.within(0.5 * f))?;
        v.reverse();
        run(c, &mut v, &|f| passes.within(0.5 + 0.5 * f))?;
        v.reverse();
        passes.tick()?;
    }
    Ok(v[p..p + n].iter().map(|&s| s as f32).collect())
}

/// Clamp a cut-off to `(0, 0.49·sr]`.
fn clamp_fc(fc: f64, sr: f64) -> f64 {
    if fc.is_finite() && fc > 0.0 {
        fc.min(MAX_FC_RATIO * sr)
    } else {
        MAX_FC_RATIO * sr
    }
}

/// W-3 low-pass: `cycles` (1..=[`MAX_CYCLES`]) zero-phase Butterworth passes at `fc` Hz.
pub fn lowpass_cycles(x: &Samples, sr: f64, fc: f64, cycles: u32) -> Samples {
    lowpass_cycles_with(x, sr, fc, cycles, &no_progress).expect("never cancelled")
}

/// [`lowpass_cycles`] with progress (one step per pass and component) and cancellation
/// between passes.
pub fn lowpass_cycles_with(
    x: &Samples,
    sr: f64,
    fc: f64,
    cycles: u32,
    progress: Progress<'_>,
) -> Result<Samples, Cancelled> {
    let fc = clamp_fc(fc, sr);
    let c = butter2(fc, sr);
    let cycles = cycles.clamp(1, MAX_CYCLES);
    let pad = (2.0 * sr / fc).ceil() as usize;
    let comps = if matches!(x, Samples::Complex(_)) {
        2
    } else {
        1
    };
    let passes = Passes {
        p: progress,
        done: AtomicUsize::new(0),
        total: cycles as usize * comps,
    };
    Ok(match x {
        Samples::Real(v) => lowpass_component(v, &c, cycles, pad, &passes)?.into(),
        Samples::Complex(v) => {
            let (re, im) = rayon::join(
                || {
                    let r: Vec<f32> = v.iter().map(|z| z.re).collect();
                    lowpass_component(&r, &c, cycles, pad, &passes)
                },
                || {
                    let i: Vec<f32> = v.iter().map(|z| z.im).collect();
                    lowpass_component(&i, &c, cycles, pad, &passes)
                },
            );
            re?.into_iter()
                .zip(im?)
                .map(|(a, b)| Complex32::new(a, b))
                .collect::<Vec<_>>()
                .into()
        }
    })
}

/// Peak memory of [`lowpass_cycles`] in bytes for `len` samples: per component an `f64`
/// buffer with the odd extensions (at most `3·len`), the `f32` component copy (complex), and
/// the output.
pub fn lowpass_memory(len: usize, complex: bool) -> Option<u64> {
    let n = len as u64;
    if complex {
        // 2 × (f32 copy + 3n f64) in parallel + output (8 bytes per sample).
        n.checked_mul(2 * (4 + 24) + 8)
    } else {
        n.checked_mul(24 + 4)
    }
}

fn highpass_component(x: &[f32], fc: f64, sr: f64) -> Vec<f32> {
    let k = (std::f64::consts::PI * fc / sr).tan();
    let b0 = 1.0 / (1.0 + k);
    let a1 = (k - 1.0) / (k + 1.0);
    let Some(&x0) = x.first() else {
        return Vec::new();
    };
    let (mut xp, mut yp) = (f64::from(x0), 0.0f64);
    x.iter()
        .map(|&s| {
            let xi = f64::from(s);
            let y = b0 * (xi - xp) - a1 * yp;
            xp = xi;
            yp = y;
            y as f32
        })
        .collect()
}

/// W-4 high-pass / DC-block: causal 1st-order high-pass at `fc` Hz (module docs).
pub fn highpass(x: &Samples, sr: f64, fc: f64) -> Samples {
    highpass_with(x, sr, fc, &no_progress).expect("never cancelled")
}

/// [`highpass`] with progress (start / end) and a cancellation check before it runs.
pub fn highpass_with(
    x: &Samples,
    sr: f64,
    fc: f64,
    progress: Progress<'_>,
) -> Result<Samples, Cancelled> {
    if progress(0.0).is_break() {
        return Err(Cancelled);
    }
    let y = highpass_inner(x, sr, fc);
    if progress(1.0).is_break() {
        return Err(Cancelled);
    }
    Ok(y)
}

fn highpass_inner(x: &Samples, sr: f64, fc: f64) -> Samples {
    let fc = clamp_fc(fc, sr);
    match x {
        Samples::Real(v) => highpass_component(v, fc, sr).into(),
        Samples::Complex(v) => {
            let parts: Vec<Vec<f32>> = [0, 1]
                .par_iter()
                .map(|&i| {
                    let c: Vec<f32> = v.iter().map(|z| if i == 0 { z.re } else { z.im }).collect();
                    highpass_component(&c, fc, sr)
                })
                .collect();
            parts[0]
                .iter()
                .zip(&parts[1])
                .map(|(&a, &b)| Complex32::new(a, b))
                .collect::<Vec<_>>()
                .into()
        }
    }
}

/// Magnitude response of `cycles` low-pass cycles at `f` Hz from the analog prototype
/// `1/(1 + (f/fc)⁴)` per cycle — accurate for `f, fc ≪ sr/2`; see [`lowpass_gain_digital`] for
/// the exact response of the implemented (bilinear) filter.
pub fn lowpass_gain(f: f64, fc: f64, cycles: u32) -> f64 {
    (1.0 / (1.0 + (f / fc).powi(4))).powi(cycles.clamp(1, MAX_CYCLES) as i32)
}

/// Exact magnitude response of `cycles` low-pass cycles at `f` Hz for sample rate `sr`:
/// `|H(e^{jω})|²` of the bilinear Butterworth section per cycle (forward + backward).
pub fn lowpass_gain_digital(f: f64, fc: f64, cycles: u32, sr: f64) -> f64 {
    let [b0, b1, b2, a1, a2] = butter2(clamp_fc(fc, sr), sr);
    let w = std::f64::consts::TAU * f / sr;
    let e1 = crate::fir::C64::from_polar(1.0, -w);
    let e2 = e1 * e1;
    let h = (b0 + b1 * e1 + b2 * e2) / (1.0 + a1 * e1 + a2 * e2);
    h.norm_sqr().powi(cycles.clamp(1, MAX_CYCLES) as i32)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rms(v: &[f32]) -> f64 {
        (v.iter().map(|&s| f64::from(s).powi(2)).sum::<f64>() / v.len() as f64).sqrt()
    }

    /// U-26: a long pass reports progress inside the pass (every CHECK_EVERY samples,
    /// increasing, below 1 until the pass ends) and stops there when asked, not only between
    /// passes; the checks do not change the result.
    #[test]
    fn lowpass_progress_and_cancel_inside_a_pass() {
        use std::ops::ControlFlow;
        use std::sync::Mutex;
        let n = 1_000_000;
        let x = sa_gen::white_noise(n, 1.0, false, 4);
        let seen = Mutex::new(Vec::new());
        let log = |f: f32| {
            seen.lock().unwrap().push(f);
            ControlFlow::Continue(())
        };
        let y = lowpass_cycles_with(&x, 8000.0, 100.0, 1, &log).unwrap();
        assert_eq!(y, lowpass_cycles(&x, 8000.0, 100.0, 1), "same result");
        let seen = seen.into_inner().unwrap();
        // Two runs (forward, backward) of ~n samples: ≈ 2·n / CHECK_EVERY checks + the tick.
        assert!(seen.len() >= 2 * (n / CHECK_EVERY), "{} checks", seen.len());
        assert!(seen.windows(2).all(|w| w[1] >= w[0]), "increasing");
        assert!(seen[..seen.len() - 1].iter().all(|&f| f > 0.0 && f < 1.0));
        assert_eq!(*seen.last().unwrap(), 1.0);
        // Stop at the 3rd check: inside the first (and only) pass.
        let calls = Mutex::new(0usize);
        let stop = |_: f32| {
            let mut c = calls.lock().unwrap();
            *c += 1;
            if *c >= 3 {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        };
        assert!(lowpass_cycles_with(&x, 8000.0, 100.0, 1, &stop).is_err());
        assert_eq!(*calls.lock().unwrap(), 3, "stopped inside the pass");
    }

    #[test]
    fn lowpass_response_matches_formula() {
        let sr = 8000.0;
        for &(f, cycles) in &[(50.0, 1u32), (100.0, 1), (200.0, 1), (100.0, 3)] {
            let x = sa_gen::tone(sr, 80_000, f, 1.0, 0.0);
            let y = lowpass_cycles(&x, sr, 100.0, cycles);
            let g = rms(&y.as_real().unwrap()[20_000..60_000]) * 2f64.sqrt();
            // Bilinear warping is negligible at fc ≪ sr.
            let want = lowpass_gain(f, 100.0, cycles);
            assert!((g - want).abs() < 2e-3, "{f} Hz ×{cycles}: {g} vs {want}");
        }
        // DC and a ramp pass unchanged (no edge transients).
        let ramp: Samples = (0..4000)
            .map(|i| 0.1 + i as f32 * 1e-4)
            .collect::<Vec<_>>()
            .into();
        let y = lowpass_cycles(&ramp, sr, 20.0, 2);
        for (a, b) in y.as_real().unwrap().iter().zip(ramp.as_real().unwrap()) {
            assert!((a - b).abs() < 1e-4, "{a} {b}");
        }
    }

    #[test]
    fn digital_gain_and_cancellation() {
        // At fc: −6 dB per cycle exactly (pre-warped bilinear); near Nyquist it falls faster
        // than the analog prototype.
        assert!((lowpass_gain_digital(100.0, 100.0, 1, 8000.0) - 0.5).abs() < 1e-9);
        assert!(lowpass_gain_digital(3900.0, 1000.0, 1, 8000.0) < lowpass_gain(3900.0, 1000.0, 1));
        let x = sa_gen::tone(8000.0, 8000, 100.0, 0.5, 0.0);
        let stop = |f: f32| {
            if f > 0.4 {
                std::ops::ControlFlow::Break(())
            } else {
                std::ops::ControlFlow::Continue(())
            }
        };
        assert_eq!(
            lowpass_cycles_with(&x, 8000.0, 50.0, 5, &stop),
            Err(Cancelled)
        );
        assert!(lowpass_memory(1000, true).unwrap() > lowpass_memory(1000, false).unwrap());
    }

    #[test]
    fn highpass_blocks_dc() {
        let sr = 1000.0;
        let x: Samples = (0..20_000)
            .map(|i| 0.5 + 0.1 * (std::f32::consts::TAU * 50.0 * i as f32 / 1000.0).sin())
            .collect::<Vec<_>>()
            .into();
        let y = highpass(&x, sr, 1.0);
        let v = y.as_real().unwrap();
        let mean = v[10_000..].iter().map(|&s| f64::from(s)).sum::<f64>() / 10_000.0;
        assert!(mean.abs() < 1e-3, "{mean}");
        assert!((rms(&v[10_000..]) - 0.1 / 2f64.sqrt()).abs() < 1e-3);
        // Starts in steady state: the first sample of a constant is not a step.
        let c = highpass(&Samples::from(vec![1.0f32; 10]), sr, 10.0);
        assert!(c.as_real().unwrap().iter().all(|v| v.abs() < 1e-9));
        let z = highpass(&sa_gen::complex_tone(sr, 100, 100.0, 1.0), sr, 1.0);
        assert_eq!(z.len(), 100);
    }
}
