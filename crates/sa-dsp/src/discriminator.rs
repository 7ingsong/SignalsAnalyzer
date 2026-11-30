//! T-12 Frequency / phase detector (discriminator): the H band → instantaneous frequency in
//! Hz ("keying voltage" of the WF window).
//!
//! # Algorithm
//! 1. Analytic signal `z` of the H band ([`crate::detect::analytic`]: one-sided FIR, 80 dB,
//!    zero phase; complex input is band-filtered only when a band is given). The edges are
//!    soft by default ([`default_transition`]: a quarter of the H bandwidth, raised-cosine,
//!    outside the band): a brick-wall cut of the sidelobes of a keyed signal makes the
//!    instantaneous frequency ring (tens of Hz in the middle of an FSK symbol), a soft edge
//!    keeps the levels flat.
//! 2. Phase difference of adjacent samples about the band centre `f_c`:
//!    `ω[n] = arg(z[n]·z*[n−1]·e^{−j2πf_c/sr})` in `f64` — exact for any frequency within
//!    ±sr/2 of `f_c` (no wrap inside the band), with no small-angle approximation, so the
//!    detector is linear over the whole band ("high-linearity, wideband").
//! 3. `f = f_c + ω·sr/2π`; the step between `n−1` and `n` is centred half a sample early, so
//!    the output at `n` is the mean of the steps on both sides of `n` (centred, still exact for
//!    a steady tone).
//!
//! # Clicks
//! At low SNR the magnitude `|z|` occasionally dips close to zero and the phase jumps by up
//! to ±π within a sample: a "click" (an impulse of the size of the sample rate). Two
//! measures keep them out of histograms and demodulators:
//! * **hold** (`declick`, default on): where `|z[n]|` or `|z[n−1]|` is below 10 % of the local
//!   RMS magnitude (blocks of [`DECLICK_BLOCK`] samples), the step is replaced by the last
//!   valid one;
//! * **clamp**: the output is limited to the H band widened by 25 % of its width on each side
//!   (the whole band without H markers).
//!
//! Neither changes the output for a signal with a healthy SNR (tested: a clean tone reads
//! within 1e-3 Hz).

use sa_core::{Complex32, Samples};

use crate::detect;
use crate::progress::{Cancelled, Progress, stage};

/// Block length of the local RMS magnitude used by the click hold.
pub const DECLICK_BLOCK: usize = 1024;
/// Fraction of the local RMS magnitude below which a sample counts as a click candidate.
pub const DECLICK_LEVEL: f64 = 0.1;
/// Widening of the H band for the output clamp, as a fraction of its width.
pub const CLAMP_MARGIN: f64 = 0.25;

/// Output range of the detector for `band` (H band widened by [`CLAMP_MARGIN`], or the whole
/// band of the signal kind).
pub fn output_limits(complex: bool, sr: f64, band: Option<(f64, f64)>) -> (f64, f64) {
    let (min, max) = if complex {
        (-sr / 2.0, sr / 2.0)
    } else {
        (0.0, sr / 2.0)
    };
    match band {
        Some((a, b)) if b.max(a) > a.min(b) => {
            let (lo, hi) = (a.min(b), a.max(b));
            let m = CLAMP_MARGIN * (hi - lo);
            ((lo - m).max(min), (hi + m).min(max))
        }
        _ => (min, max),
    }
}

/// Default edge width of the phase detector's band filter: ¼ of the H bandwidth, at least
/// `sr/256` (the whole band without H markers: `sr/256`).
pub fn default_transition(sr: f64, band: Option<(f64, f64)>) -> f64 {
    let min = sr / 256.0;
    band.map_or(min, |(a, b)| (0.25 * (b - a).abs()).max(min))
}

/// T-12 phase detector of `x` (module docs): instantaneous frequency in Hz, same length and
/// sample rate as `x`.
pub fn phase_detector(
    x: &Samples,
    sr: f64,
    band: Option<(f64, f64)>,
    transition_hz: Option<f64>,
    declick: bool,
    progress: Progress<'_>,
) -> Result<Vec<f32>, Cancelled> {
    let tw = transition_hz
        .filter(|t| t.is_finite() && *t > 0.0)
        .unwrap_or_else(|| default_transition(sr, band));
    let z = detect::analytic(x, sr, band, Some(tw), &stage(progress, 0.0, 0.8))?;
    let centre = detect::band_centre(x, sr, band);
    let limits = output_limits(matches!(x, Samples::Complex(_)), sr, band);
    let f = phase_detector_from(&z, sr, centre, limits, declick);
    let _ = progress(1.0);
    Ok(f)
}

/// Steps 2–3 of the module docs on an analytic signal `z` whose band is centred at
/// `centre_hz`; the output is clamped to `limits` (Hz).
pub fn phase_detector_from(
    z: &[Complex32],
    sr: f64,
    centre_hz: f64,
    limits: (f64, f64),
    declick: bool,
) -> Vec<f32> {
    let n = z.len();
    if n == 0 {
        return Vec::new();
    }
    let theta = std::f64::consts::TAU * centre_hz / sr;
    let (c, s) = (theta.cos(), -theta.sin());
    let k = sr / std::f64::consts::TAU;
    // Local RMS magnitude per block (click hold threshold).
    let thr: Vec<f64> = if declick {
        z.chunks(DECLICK_BLOCK)
            .map(|b| {
                let p = b.iter().map(|v| f64::from(v.norm_sqr())).sum::<f64>() / b.len() as f64;
                DECLICK_LEVEL * DECLICK_LEVEL * p
            })
            .collect()
    } else {
        Vec::new()
    };
    let weak = |i: usize| declick && f64::from(z[i].norm_sqr()) < thr[i / DECLICK_BLOCK];
    // steps[i]: frequency (Hz) of the step from i−1 to i (i ≥ 1).
    let mut steps = vec![0.0f64; n];
    let mut last = 0.0f64;
    for i in 1..n {
        let a = z[i];
        let b = z[i - 1];
        let re0 = f64::from(a.re) * f64::from(b.re) + f64::from(a.im) * f64::from(b.im);
        let im0 = f64::from(a.im) * f64::from(b.re) - f64::from(a.re) * f64::from(b.im);
        let (re, im) = (re0 * c - im0 * s, re0 * s + im0 * c);
        let w = if (re == 0.0 && im == 0.0) || weak(i) || weak(i - 1) {
            last
        } else {
            im.atan2(re) * k
        };
        last = w;
        steps[i] = w;
    }
    if n > 1 {
        steps[0] = steps[1];
    }
    let (lo, hi) = limits;
    (0..n)
        .map(|i| {
            let m = if i + 1 < n {
                0.5 * (steps[i] + steps[i + 1])
            } else {
                steps[i]
            };
            (centre_hz + m).clamp(lo, hi) as f32
        })
        .collect()
}

/// Gaussian low-pass of the detector output (the W-3 LPF that follows the phase detector):
/// −6 dB at `fc` (`σ_f = fc/√(2 ln 2)`), applied `passes` times, zero phase, the ends
/// extended with the edge values (a level passes unchanged). A Gaussian has no overshoot:
/// after a level step of size `Δ` the residual half a symbol later is `Δ·Q(0.5/(Br·σ_t))`
/// (`σ_t = √(2 ln 2)/(2π·fc)`) — 0.4 % at `fc = Br` — whereas a Butterworth rings by ≈ 5 %,
/// which misleads MFSK decisions after large jumps.
pub fn gaussian_lowpass(
    x: &[f32],
    sr: f64,
    fc: f64,
    passes: u32,
    progress: Progress<'_>,
) -> Result<Vec<f32>, Cancelled> {
    if x.is_empty() || fc.is_nan() || fc <= 0.0 {
        return Ok(x.to_vec());
    }
    let passes = passes.max(1);
    // σ in samples (repeated passes: σ·√passes).
    let sigma_t = (2.0 * 2f64.ln()).sqrt() / (std::f64::consts::TAU * fc);
    let sigma = (sigma_t * sr * f64::from(passes).sqrt()).max(0.05);
    let half = ((4.0 * sigma).ceil() as usize).max(1);
    let taps: Vec<f64> = {
        let t: Vec<f64> = (0..=2 * half)
            .map(|i| (-0.5 * ((i as f64 - half as f64) / sigma).powi(2)).exp())
            .collect();
        let sum: f64 = t.iter().sum();
        t.iter().map(|v| v / sum).collect()
    };
    let n = x.len();
    let pad = half.min(64 * n);
    let mut ext = Vec::with_capacity(n + 2 * pad);
    ext.extend(std::iter::repeat_n(x[0], pad));
    ext.extend_from_slice(x);
    ext.extend(std::iter::repeat_n(x[n - 1], pad));
    let y = crate::fir::Fir::from_real(&taps).filter_real(&ext, progress)?;
    Ok(y[pad..pad + n].to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::progress::no_progress;

    #[test]
    fn tone_reads_its_frequency() {
        let sr = 8000.0;
        let x = sa_gen::tone(sr, 16_000, 1234.567, 0.5, 0.2);
        let f = phase_detector(&x, sr, Some((1000.0, 1500.0)), None, true, &no_progress).unwrap();
        assert_eq!(f.len(), 16_000);
        for &v in &f[2000..14_000] {
            assert!((f64::from(v) - 1234.567).abs() < 1e-3, "{v}");
        }
        // I/Q, negative frequency, no band: still exact.
        let c = sa_gen::complex_tone(sr, 4000, -3100.25, 0.7);
        let f = phase_detector(&c, sr, None, None, true, &no_progress).unwrap();
        for &v in &f[10..3990] {
            assert!((f64::from(v) + 3100.25).abs() < 1e-3, "{v}");
        }
    }

    #[test]
    fn gaussian_lowpass_keeps_levels_without_overshoot() {
        let sr = 8000.0;
        let x: Vec<f32> = (0..8000)
            .map(|i| if i < 4000 { 1000.0 } else { 1900.0 })
            .collect();
        let y = gaussian_lowpass(&x, sr, 50.0, 1, &no_progress).unwrap();
        assert!((y[0] - 1000.0).abs() < 1e-2 && (y[7999] - 1900.0).abs() < 1e-2);
        assert!(
            y.iter().all(|v| (999.99..=1900.01).contains(v)),
            "no overshoot"
        );
        // Half a symbol (Br = 50) after the step: residual ≈ 0.4 % of 900 Hz.
        let r = 1900.0 - f64::from(y[4080]);
        assert!(r > 0.0 && r < 0.01 * 900.0, "{r}");
        // −6 dB at fc.
        let t: Vec<f32> = (0..16000)
            .map(|i| (std::f64::consts::TAU * 50.0 * i as f64 / sr).sin() as f32)
            .collect();
        let g = gaussian_lowpass(&t, sr, 50.0, 1, &no_progress).unwrap();
        let a = g[6000..10000].iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!((a - 0.5).abs() < 0.01, "{a}");
    }

    #[test]
    fn clicks_are_held_and_clamped() {
        let sr = 8000.0;
        let mut z: Vec<Complex32> = sa_gen::complex_tone(sr, 4000, 500.0, 1.0)
            .as_complex()
            .unwrap()
            .to_vec();
        // A deep fade with a phase flip: a click.
        z[2000] = Complex32::new(1e-4, 0.0);
        z[2001] = -z[2001];
        let f = phase_detector_from(&z, sr, 500.0, (300.0, 700.0), true);
        assert!(f.iter().all(|v| (300.0..=700.0).contains(v)));
        let bad = f
            .iter()
            .filter(|v| (f64::from(**v) - 500.0).abs() > 1.0)
            .count();
        assert!(bad <= 2, "{bad}");
        // Without the hold the flip shows (clamped).
        let g = phase_detector_from(&z, sr, 500.0, (300.0, 700.0), false);
        assert!(g.iter().any(|v| (f64::from(*v) - 500.0).abs() > 150.0));
        assert_eq!(
            output_limits(false, sr, Some((1000.0, 2000.0))),
            (750.0, 2250.0)
        );
        assert_eq!(output_limits(true, sr, None), (-4000.0, 4000.0));
        assert!(phase_detector_from(&[], sr, 0.0, (0.0, 1.0), true).is_empty());
    }
}
