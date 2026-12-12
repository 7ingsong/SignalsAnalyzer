//! Clock detectors for the measurement of the symbol rate Br (B-1): the quadrature amplitude
//! detector (T-6) and the modified amplitude detector for MFSK (T-7), plus the analytic
//! signal they are built on.
//!
//! Both detectors turn the symbol clock of a modulated signal into a *spectral line*: their
//! output contains a periodic component at Br (and harmonics) whose frequency is then measured
//! precisely with [`crate::measure::line`] (C-3) or found automatically by ADP (B-2).
//!
//! # T-6 Quadrature amplitude detector ([`envelope`])
//! `e[n] = |z[n]|`, the magnitude of the analytic signal `z` (complex input: `z = x`). For
//! linearly modulated signals with pulse shaping (PSK/QAM with RRC α > 0, or rectangular
//! pulses after band-limiting) the envelope dips between symbols, periodically with period
//! `1/Br`, so its spectrum has a line at Br. Constant-envelope signals (CP-FSK, MSK, GMSK)
//! give no line — use [`mfsk_clock`]. An optional H band limits the detector to the signal's
//! band (less noise). Removing the mean keeps the strong DC component out of the plots.
//!
//! # T-7 Modified amplitude detector for MFSK ([`mfsk_clock`])
//! SA does not document its algorithm; this one is designed for constant-envelope signals:
//!
//! 1. analytic signal `z` of the H band (or the whole band), as for T-6;
//! 2. instantaneous frequency `ω[n] = arg(z[n]·z*[n−1]·e^{−jθ})` (rad/sample, `f64`) — a
//!    frequency discriminator, insensitive to the amplitude (so AM, fading and AGC do not leak
//!    in). `θ = 2π·f_c/sr` mixes the band centre `f_c` to 0 Hz first, so frequencies near
//!    ±sr/2 do not wrap around (a wrap would be a huge false step);
//! 3. a soft zero-phase low-pass of `ω` (Kaiser FIR, −6 dB at `smooth_hz`, default half the H
//!    bandwidth, i.e. a time constant much shorter than a symbol) to tame discriminator noise;
//! 4. the output `d[n] = |ω[n+1] − ω[n−1]|/(2π) = |f[n+1] − f[n−1]|/sr`: the magnitude of the
//!    derivative of the instantaneous frequency, dimensionless (1 = a change of sr over two
//!    samples), so that its level sits in the usual dBFS range of the sonogram and spectrum.
//!
//! For MFSK the instantaneous frequency is a staircase that can only step at symbol
//! boundaries; its derivative is a train of pulses at `k/Br` (present whenever the symbol
//! changes, probability `1 − 1/M`). A pulse train on the symbol grid has spectral lines at
//! `k·Br` — the T-6 envelope of the same signal is constant and has none. For GMSK/MSK the
//! frequency pulses overlap but their slopes are still concentrated at the bit boundaries, so
//! the line at Br remains. The *magnitude* (rather than the square) of the derivative weights
//! one-step and multi-step MFSK transitions more evenly and is less dominated by discriminator
//! clicks at low SNR, which gives a stronger clock line in the tests.

use sa_core::{Complex32, Samples};

use crate::fir::{self, Fir};
use crate::progress::{Cancelled, Progress, stage};
use crate::spectral::{BandSpec, band_gain, band_gain_circular};

/// Default edge width of the detectors' band filter as a fraction of the sample rate.
pub const DEFAULT_TRANSITION_FRACTION: f64 = 1.0 / 256.0;
/// Stopband attenuation of the detectors' band filter (dB).
pub const DETECTOR_ATTEN_DB: f64 = 80.0;

fn band_spec(sr: f64, transition_hz: Option<f64>) -> BandSpec {
    BandSpec {
        transition_hz: Some(
            transition_hz
                .filter(|t| t.is_finite() && *t > 0.0)
                .unwrap_or(sr * DEFAULT_TRANSITION_FRACTION),
        ),
        atten_db: DETECTOR_ATTEN_DB,
    }
}

/// Sorted band, or `None` if empty / not finite.
fn sorted(band: Option<(f64, f64)>) -> Option<(f64, f64)> {
    let (a, b) = band?;
    let (lo, hi) = (a.min(b), a.max(b));
    (lo.is_finite() && hi.is_finite() && hi > lo).then_some((lo, hi))
}

/// Analytic signal of the band `band` (Hz; `None` → the whole band).
///
/// * Real input: one-sided complex band filter (FFT overlap-save FIR, 80 dB, edges of
///   `transition_hz`, default `sr/256`, placed outside the band and kept clear of 0 Hz and
///   sr/2). A real sine `A·cos(2πft)` inside the band gives `A·e^{j2πft}`.
/// * Complex input: the band filter if a band is given, otherwise the samples unchanged.
pub fn analytic(
    x: &Samples,
    sr: f64,
    band: Option<(f64, f64)>,
    transition_hz: Option<f64>,
    progress: Progress<'_>,
) -> Result<Vec<Complex32>, Cancelled> {
    let spec = band_spec(sr, transition_hz);
    let w = spec.transition(sr);
    match x {
        Samples::Real(v) => {
            let half = sr / 2.0;
            let (lo, hi) = sorted(band).unwrap_or((0.0, half));
            // Keep the zero of the mask at 0 Hz and sr/2 (no leakage into negative frequencies).
            let lo = lo.max(0.75 * w).min(half);
            let hi = hi.min(half - 0.75 * w).max(lo);
            let h = spec.design(sr, |f| {
                if f > 0.0 {
                    2.0 * band_gain(f, lo, hi, w)
                } else {
                    0.0
                }
            });
            h.filter_real_to_complex(v, progress)
        }
        Samples::Complex(v) => match sorted(band) {
            None => {
                let _ = progress(1.0);
                Ok(v.to_vec())
            }
            Some((lo, hi)) => spec
                .design(sr, |f| band_gain_circular(f, lo, hi, w, sr))
                .filter_complex(v, progress),
        },
    }
}

/// Subtract the mean (accumulated in `f64`).
pub fn remove_mean(v: &mut [f32]) {
    if v.is_empty() {
        return;
    }
    let m = v.iter().map(|&s| f64::from(s)).sum::<f64>() / v.len() as f64;
    for s in v.iter_mut() {
        *s = (f64::from(*s) - m) as f32;
    }
}

/// T-6 Quadrature amplitude detector: `|z|` of the analytic signal of `band` (see the module
/// docs), optionally without its mean (`remove_dc`). Same length and sample rate as `x`.
pub fn envelope(
    x: &Samples,
    sr: f64,
    band: Option<(f64, f64)>,
    remove_dc: bool,
    transition_hz: Option<f64>,
    progress: Progress<'_>,
) -> Result<Vec<f32>, Cancelled> {
    let mut e: Vec<f32> = match (x, sorted(band)) {
        (Samples::Complex(v), None) => v.iter().map(|c| c.norm()).collect(),
        _ => analytic(x, sr, band, transition_hz, progress)?
            .iter()
            .map(|c| c.norm())
            .collect(),
    };
    if remove_dc {
        remove_mean(&mut e);
    }
    let _ = progress(1.0);
    Ok(e)
}

/// Double half-wave detector (SA 6.2.1.2): full-wave rectification `|v − c|` of a real
/// signal — usually not a radio signal but the "voltage of manipulation" after an FSK / FM /
/// AM detector (e.g. the phase detector's output or a discriminator recording). With a band
/// (Hz, H markers) `v` is first the band-filtered signal (real part of [`analytic`]),
/// otherwise the samples themselves. The centre `c` is the midpoint `(p5 + p95)/2` of the
/// levels, not the mean: with unbalanced data (70 % of one symbol) the mean moves towards the
/// majority level and the two levels would rectify to different heights, adding the data's
/// own spectrum around the clock line. The bipolar keying wave becomes a train of dips at the
/// symbol transitions, i.e. a spectral line at the clock Br (FSK-2, C4FM…); SA: fast, narrow
/// use, works where the clock is otherwise hard to get. `remove_dc` subtracts the output's
/// mean. Same length and sample rate as `x`.
pub fn double_half_wave(
    x: &[f32],
    sr: f64,
    band: Option<(f64, f64)>,
    remove_dc: bool,
    transition_hz: Option<f64>,
    progress: Progress<'_>,
) -> Result<Vec<f32>, Cancelled> {
    let mut v: Vec<f32> = match sorted(band) {
        Some(b) => analytic(
            &Samples::Real(x.to_vec().into()),
            sr,
            Some(b),
            transition_hz,
            progress,
        )?
        .iter()
        .map(|c| c.re)
        .collect(),
        None => x.to_vec(),
    };
    let c = level_midpoint(&v);
    for s in v.iter_mut() {
        *s = (f64::from(*s) - c).abs() as f32;
    }
    if remove_dc {
        remove_mean(&mut v);
    }
    let _ = progress(1.0);
    Ok(v)
}

/// `(p5 + p95)/2` of the finite values of `v` (decimated to ≤ 2¹⁷ values); 0 if none.
fn level_midpoint(v: &[f32]) -> f64 {
    let step = v.len().div_ceil(1 << 17).max(1);
    let mut s: Vec<f32> = v
        .iter()
        .step_by(step)
        .copied()
        .filter(|x| x.is_finite())
        .collect();
    if s.is_empty() {
        return 0.0;
    }
    s.sort_by(f32::total_cmp);
    let q = |f: f64| f64::from(s[((s.len() - 1) as f64 * f).round() as usize]);
    0.5 * (q(0.05) + q(0.95))
}

/// Default smoothing cut-off of [`mfsk_clock`]: half the H bandwidth, or `sr/8` without a band
/// (clamped to `[sr·1e-4, 0.45·sr]`).
pub fn default_smooth_hz(sr: f64, band: Option<(f64, f64)>) -> f64 {
    sorted(band)
        .map_or(sr / 8.0, |(lo, hi)| (hi - lo) / 2.0)
        .clamp(sr * 1e-4, 0.45 * sr)
}

/// Instantaneous frequency `arg(z[n]·z*[n−1])` in rad/sample (`ω[0] = ω[1]`; 0 where `z` is 0).
pub fn inst_freq(z: &[Complex32]) -> Vec<f32> {
    inst_freq_about(z, 0.0)
}

/// Instantaneous frequency relative to `theta` rad/sample: `arg(z[n]·z*[n−1]·e^{−jθ})`, in
/// `(−π, π]` around `theta` (no wrap for frequencies within ±sr/2 of it).
pub fn inst_freq_about(z: &[Complex32], theta: f64) -> Vec<f32> {
    let (c, s) = (theta.cos(), -theta.sin());
    let mut w = vec![0.0f32; z.len()];
    for n in 1..z.len() {
        let a = z[n];
        let b = z[n - 1];
        let re0 = f64::from(a.re) * f64::from(b.re) + f64::from(a.im) * f64::from(b.im);
        let im0 = f64::from(a.im) * f64::from(b.re) - f64::from(a.re) * f64::from(b.im);
        let (re, im) = (re0 * c - im0 * s, re0 * s + im0 * c);
        w[n] = if re == 0.0 && im == 0.0 {
            0.0
        } else {
            im.atan2(re) as f32
        };
    }
    if w.len() > 1 {
        w[0] = w[1];
    }
    w
}

/// T-7 Modified amplitude detector for the MFSK clock (algorithm in the module docs). `band`
/// as in [`analytic`]; `smooth_hz` is the −6 dB cut-off of the low-pass applied to the
/// instantaneous frequency (default [`default_smooth_hz`]). The output (dimensionless, see the
/// module docs; mean removed)
/// has the length and sample rate of `x`.
pub fn mfsk_clock(
    x: &Samples,
    sr: f64,
    band: Option<(f64, f64)>,
    smooth_hz: Option<f64>,
    transition_hz: Option<f64>,
    progress: Progress<'_>,
) -> Result<Vec<f32>, Cancelled> {
    let z = analytic(x, sr, band, transition_hz, &stage(progress, 0.0, 0.6))?;
    let centre = band_centre(x, sr, band);
    let smooth = smooth_hz
        .filter(|f| f.is_finite() && *f > 0.0)
        .unwrap_or_else(|| default_smooth_hz(sr, band));
    mfsk_clock_from(&z, sr, centre, smooth, &stage(progress, 0.6, 1.0))
}

/// Centre of the band of [`analytic`]: the H band's centre, or sr/4 (real) / 0 (complex).
pub fn band_centre(x: &Samples, sr: f64, band: Option<(f64, f64)>) -> f64 {
    match (sorted(band), x) {
        (Some((lo, hi)), _) => (lo + hi) / 2.0,
        (None, Samples::Real(_)) => sr / 4.0,
        (None, Samples::Complex(_)) => 0.0,
    }
}

/// T-6 on an analytic signal: `|z|`, optionally without the mean.
pub fn envelope_from(z: &[Complex32], remove_dc: bool) -> Vec<f32> {
    let mut e: Vec<f32> = z.iter().map(|c| c.norm()).collect();
    if remove_dc {
        remove_mean(&mut e);
    }
    e
}

/// T-7 on an analytic signal `z` whose band is centred at `centre_hz`, with the smoothing
/// cut-off `smooth_hz` (steps 2–4 of the module docs).
pub fn mfsk_clock_from(
    z: &[Complex32],
    sr: f64,
    centre_hz: f64,
    smooth_hz: f64,
    progress: Progress<'_>,
) -> Result<Vec<f32>, Cancelled> {
    let w = inst_freq_about(z, std::f64::consts::TAU * centre_hz / sr);
    let fc = smooth_hz.clamp(sr * 1e-4, 0.45 * sr);
    // Soft low-pass: −6 dB at fc, stopband (60 dB) from 1.5·fc.
    let tw = (fc / sr).min(0.5 - fc / sr).max(fir::min_transition(60.0));
    let taps = fir::lowpass(fc / sr, tw, 60.0);
    let s = Fir::from_real(&taps).filter_real(&w, &stage(progress, 0.0, 0.95))?;
    drop(w);
    let k = 1.0 / std::f64::consts::TAU;
    let n = s.len();
    let mut d = vec![0.0f32; n];
    for i in 1..n.saturating_sub(1) {
        d[i] = ((f64::from(s[i + 1]) - f64::from(s[i - 1])).abs() * k) as f32;
    }
    if n >= 3 {
        d[0] = d[1];
        d[n - 1] = d[n - 2];
    }
    remove_mean(&mut d);
    let _ = progress(1.0);
    Ok(d)
}

/// Remove up to `max` strong stationary carriers (pilot tones) from an analytic / complex
/// signal before the clock detectors: a carrier inside the band beats with the modulated
/// signal and swamps the envelope's clock line. A line is removed if Measurement of Freq on
/// `z` within `band` finds it with status `Ok`, an SNR ≥ 30 dB in its bin and a power of at
/// least 10 % of the signal's power before any removal; it is subtracted as `c·e^{jωn}` with `c` its least-squares
/// complex amplitude (phase from the sample index in `f64`). Returns the removed frequencies.
/// Modulated signals without a carrier (PSK/QAM, MSK, FSK with non-integer index) have no such
/// line and are left unchanged.
pub fn remove_carriers(z: &mut [Complex32], sr: f64, band: (f64, f64), max: usize) -> Vec<f64> {
    strip_lines(z, sr, band, max, 0.1, false)
}

/// Frequencies of up to `max` significant stationary lines of `z` within `band`: lines found
/// by Measurement of Freq with status `Ok`, an SNR ≥ 30 dB in their bin and at least
/// [`SIGNIFICANT_LINE_SHARE`] of the power (far less than [`remove_carriers`]), and coherent
/// over the record (its complex amplitudes in the two halves within [`LINE_COHERENCE`]); each
/// is subtracted (on a copy) before the next is looked for. Used by ADP to build the tone grid
/// of integer-index FSK.
pub fn significant_lines(z: &[Complex32], sr: f64, band: (f64, f64), max: usize) -> Vec<f64> {
    let mut w = z.to_vec();
    strip_lines(&mut w, sr, band, max, SIGNIFICANT_LINE_SHARE, true)
}

/// Least power share of a [`significant_lines`] line.
pub const SIGNIFICANT_LINE_SHARE: f64 = 0.003;

/// Largest `|c₁ − c₂|` over the mean `|c|` of a [`significant_lines`] line's complex amplitudes
/// in the two halves of the record: a steady tone (carrier, pilot, integer-index FSK tone)
/// keeps its amplitude and phase; the "lines" a slow PSK's finite random data shows in fine
/// bins at high SNR (its symbols' mean at the carrier) do not.
pub const LINE_COHERENCE: f64 = 0.2;

/// Remove up to `max` lines with status `Ok`, SNR ≥ 30 dB and a power of at least
/// `min_share` of the power of `z` before any removal.
fn strip_lines(
    z: &mut [Complex32],
    sr: f64,
    band: (f64, f64),
    max: usize,
    min_share: f64,
    coherent_only: bool,
) -> Vec<f64> {
    let mut removed = Vec::new();
    let n = z.len();
    if n < 64 {
        return removed;
    }
    // The power rule is relative to the signal *before* any removal (otherwise a second,
    // weaker line would qualify only because the first was taken away).
    let power = z.iter().map(|c| f64::from(c.norm_sqr())).sum::<f64>() / n as f64;
    for _ in 0..max {
        let x: Samples = z.to_vec().into();
        let Ok(Some(m)) = crate::measure::line(&x, (0, n), sr, band, &crate::no_progress) else {
            break;
        };
        if !m.status.is_ok() || m.snr_db < 30.0 || m.amp * m.amp < min_share * power {
            break;
        }
        let half = n / 2;
        let mut acc = [crate::fir::C64::new(0.0, 0.0); 2];
        for (i, v) in z.iter().enumerate() {
            let p = crate::spectral::phasor(i, -m.freq, sr);
            acc[usize::from(i >= half)] +=
                crate::fir::C64::new(f64::from(v.re), f64::from(v.im)) * p;
        }
        let c = (acc[0] + acc[1]) / n as f64;
        let (c1, c2) = (acc[0] / half as f64, acc[1] / (n - half) as f64);
        let coherent = (c1 - c2).norm() <= LINE_COHERENCE * 0.5 * (c1.norm() + c2.norm());
        for (i, v) in z.iter_mut().enumerate() {
            let p = c * crate::spectral::phasor(i, m.freq, sr);
            *v = Complex32::new(
                (f64::from(v.re) - p.re) as f32,
                (f64::from(v.im) - p.im) as f32,
            );
        }
        if coherent || !coherent_only {
            removed.push(m.freq);
        }
    }
    removed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::progress::no_progress;

    /// |DFT| of `x` at `f` (normalized by the length).
    fn line(x: &[f32], sr: f64, f: f64) -> f64 {
        let (mut re, mut im) = (0.0, 0.0);
        for (n, &v) in x.iter().enumerate() {
            let ph = std::f64::consts::TAU * f * n as f64 / sr;
            re += f64::from(v) * ph.cos();
            im -= f64::from(v) * ph.sin();
        }
        (re * re + im * im).sqrt() / x.len() as f64
    }

    /// The keying wave of FSK-2 after a discriminator (random ±1 at Br 100 Bd, smoothed, with a
    /// DC offset) has no line at Br; its double half-wave detection has a clear one.
    #[test]
    fn double_half_wave_gives_the_clock_line() {
        let (sr, br) = (8000.0, 100.0);
        let sps = (sr / br) as usize;
        let mut rng = 0x1234_5678_u64;
        let mut sym = Vec::new();
        for _ in 0..400 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let v = if rng & 1 == 0 { 1.0f32 } else { -1.0 };
            sym.extend(std::iter::repeat_n(v, sps));
        }
        // Moving average over a quarter symbol (finite transitions), offset 0.3.
        let w = sps / 4;
        let x: Vec<f32> = (0..sym.len())
            .map(|i| {
                let a = i.saturating_sub(w / 2);
                let b = (i + w / 2).min(sym.len());
                0.3 + sym[a..b].iter().sum::<f32>() / (b - a) as f32
            })
            .collect();
        let near = |y: &[f32]| {
            [br - 7.0, br - 4.0, br + 4.0, br + 7.0]
                .iter()
                .map(|&f| line(y, sr, f))
                .fold(0.0, f64::max)
        };
        // No clock line before.
        assert!(
            line(&x, sr, br) < 3.0 * near(&x),
            "input already has a line"
        );
        let y = double_half_wave(&x, sr, None, true, None, &no_progress).unwrap();
        assert_eq!(y.len(), x.len());
        let (l, n) = (line(&y, sr, br), near(&y));
        assert!(l > 10.0 * n, "clock line {l} vs neighbourhood {n}");
        // Mean removed; all values were |·| ≥ 0 before.
        let m = y.iter().map(|&v| f64::from(v)).sum::<f64>() / y.len() as f64;
        assert!(m.abs() < 1e-4, "{m}");
        // With a band: the same line.
        let y = double_half_wave(&x, sr, Some((0.0, 1000.0)), true, None, &no_progress).unwrap();
        let (l, n) = (
            line(&y[400..y.len() - 400], sr, br),
            near(&y[400..y.len() - 400]),
        );
        assert!(l > 10.0 * n, "band: clock line {l} vs neighbourhood {n}");
    }

    /// Unbalanced data (70 % +1, 30 % −1): the mean is 0.4 and would rectify the two levels
    /// to 0.6 / 1.4 (data spectrum around the clock); the level midpoint keeps them equal and
    /// the clock line clean.
    #[test]
    fn double_half_wave_unbalanced_70_30() {
        let (sr, br) = (8000.0, 100.0);
        let sps = (sr / br) as usize;
        let mut rng = 0x9e37_79b9_u64;
        let mut sym = Vec::new();
        for _ in 0..600 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let v = if rng % 10 < 7 { 1.0f32 } else { -1.0 };
            sym.extend(std::iter::repeat_n(v, sps));
        }
        let w = sps / 4;
        let x: Vec<f32> = (0..sym.len())
            .map(|i| {
                let a = i.saturating_sub(w / 2);
                let b = (i + w / 2).min(sym.len());
                sym[a..b].iter().sum::<f32>() / (b - a) as f32
            })
            .collect();
        let mean = x.iter().map(|&v| f64::from(v)).sum::<f64>() / x.len() as f64;
        assert!(mean > 0.3, "unbalanced: mean {mean}");
        assert!(level_midpoint(&x).abs() < 0.05, "{}", level_midpoint(&x));
        let near = |y: &[f32]| {
            [br - 7.0, br - 4.0, br + 4.0, br + 7.0]
                .iter()
                .map(|&f| line(y, sr, f))
                .fold(0.0, f64::max)
        };
        let y = double_half_wave(&x, sr, None, true, None, &no_progress).unwrap();
        let (l, n) = (line(&y, sr, br), near(&y));
        assert!(l > 10.0 * n, "clock line {l} vs neighbourhood {n}");
        // The two levels rectify to the same height (the steady parts of the symbols).
        let steady: Vec<f32> = (0..sym.len())
            .filter(|i| i % sps == sps / 2)
            .map(|i| y[i])
            .collect();
        let (lo, hi) = steady
            .iter()
            .fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
        assert!(hi - lo < 0.05, "levels rectify to {lo}…{hi}");
    }

    #[test]
    fn analytic_of_real_tone_is_complex_exponential() {
        let sr = 8000.0;
        let x = sa_gen::tone(sr, 8000, 1000.0, 0.5, 0.3);
        let z = analytic(&x, sr, None, None, &no_progress).unwrap();
        // Away from the filter transients: |z| = 0.5, Re z = x.
        let xr = x.as_real().unwrap();
        for n in 2000..6000 {
            assert!((z[n].norm() - 0.5).abs() < 1e-3, "{n}: {}", z[n].norm());
            assert!((z[n].re - xr[n]).abs() < 1e-3);
        }
        // Band-limited: a tone outside the band is removed.
        let y = sa_gen::multitone(sr, 8000, &[(1000.0, 0.5, 0.0), (3000.0, 0.5, 0.0)]);
        let z = analytic(&y, sr, Some((800.0, 1200.0)), None, &no_progress).unwrap();
        for c in &z[2000..6000] {
            assert!((c.norm() - 0.5).abs() < 1e-3);
        }
        // Complex without band: identity.
        let c = sa_gen::complex_tone(sr, 100, 300.0, 0.7);
        assert_eq!(
            analytic(&c, sr, None, None, &no_progress).unwrap(),
            c.as_complex().unwrap()
        );
    }

    #[test]
    fn envelope_of_am_tone_and_dc_removal() {
        let sr = 8000.0;
        // (1 + 0.5 cos 2π·50 t)·cos 2π·1000 t
        let x: Samples = (0..16000)
            .map(|i| {
                let t = i as f64 / sr;
                ((1.0 + 0.5 * (std::f64::consts::TAU * 50.0 * t).cos())
                    * (std::f64::consts::TAU * 1000.0 * t).cos()
                    * 0.4) as f32
            })
            .collect::<Vec<f32>>()
            .into();
        let e = envelope(&x, sr, None, false, None, &no_progress).unwrap();
        for (i, &v) in e.iter().enumerate().take(12000).skip(4000) {
            let t = i as f64 / sr;
            let want = 0.4 * (1.0 + 0.5 * (std::f64::consts::TAU * 50.0 * t).cos());
            assert!((f64::from(v) - want).abs() < 2e-3, "{i}: {v} vs {want}");
        }
        let e0 = envelope(&x, sr, None, true, None, &no_progress).unwrap();
        let mean = e0.iter().map(|&v| f64::from(v)).sum::<f64>() / e0.len() as f64;
        assert!(mean.abs() < 1e-6, "{mean}");
    }

    #[test]
    fn carriers_are_removed_and_wrap_is_avoided() {
        let sr = 8000.0;
        let mut z: Vec<Complex32> = sa_gen::white_noise(16_000, 0.1, true, 3)
            .as_complex()
            .unwrap()
            .to_vec();
        let t = sa_gen::complex_tone(sr, 16_000, 300.25, 0.5);
        for (a, b) in z.iter_mut().zip(t.as_complex().unwrap()) {
            *a += b;
        }
        let f = remove_carriers(&mut z, sr, (0.0, 1000.0), 2);
        assert_eq!(f.len(), 1);
        assert!((f[0] - 300.25).abs() < 1e-3);
        let p = z.iter().map(|c| f64::from(c.norm_sqr())).sum::<f64>() / z.len() as f64;
        assert!((p - 0.01).abs() < 0.002, "{p}");
        // Noise only: nothing to remove.
        assert!(remove_carriers(&mut z, sr, (0.0, 1000.0), 2).is_empty());
        // A tone at 3990 Hz of an 8 kHz complex signal: around 0 its ω wraps; about 3990 Hz not.
        let c = sa_gen::complex_tone(sr, 1000, 3999.0, 1.0);
        let w = inst_freq_about(c.as_complex().unwrap(), std::f64::consts::TAU * 3990.0 / sr);
        assert!(
            w.iter()
                .all(|v| (f64::from(*v) - std::f64::consts::TAU * 9.0 / sr).abs() < 1e-4)
        );
    }

    #[test]
    fn inst_freq_of_complex_tone() {
        let sr = 1000.0;
        let z = sa_gen::complex_tone(sr, 200, -125.0, 1.0);
        let w = inst_freq(z.as_complex().unwrap());
        for &v in &w {
            assert!(
                (f64::from(v) + std::f64::consts::TAU * 0.125).abs() < 1e-5,
                "{v}"
            );
        }
        assert!(inst_freq(&[]).is_empty());
    }

    #[test]
    fn mfsk_clock_is_flat_for_a_steady_tone() {
        let sr = 8000.0;
        let x = sa_gen::tone(sr, 16000, 1500.0, 0.5, 0.0);
        let d = mfsk_clock(&x, sr, Some((1000.0, 2000.0)), None, None, &no_progress).unwrap();
        assert_eq!(d.len(), 16000);
        // The mean (removed) comes from the edge transients; inside, no frequency steps →
        // a flat output (compare with a 100 Hz step over 2 ms: ~1e-3).
        let (mn, mx) = d[4000..12000]
            .iter()
            .fold((f32::MAX, f32::MIN), |a, &v| (a.0.min(v), a.1.max(v)));
        assert!(mx - mn < 2e-6, "{mn}..{mx}");
    }

    /// A steady tone is a significant line; a tone whose phase turns by π half-way (no steady
    /// line: the halves' amplitudes cancel) is not.
    #[test]
    fn significant_lines_are_coherent() {
        let sr = 8000.0;
        let n = 64_000;
        let tone = |flip: bool| -> Vec<Complex32> {
            (0..n)
                .map(|i| {
                    let s = if flip && i >= n / 2 { -1.0 } else { 1.0 };
                    let ph = std::f64::consts::TAU * 1234.5 * i as f64 / sr;
                    Complex32::new((s * ph.cos()) as f32, (s * ph.sin()) as f32)
                })
                .collect()
        };
        let f = significant_lines(&tone(false), sr, (1000.0, 1500.0), 2);
        assert!(
            f.first().is_some_and(|f| (f - 1234.5).abs() < 1e-3),
            "{f:?}"
        );
        assert!(significant_lines(&tone(true), sr, (1000.0, 1500.0), 2).is_empty());
    }
}
