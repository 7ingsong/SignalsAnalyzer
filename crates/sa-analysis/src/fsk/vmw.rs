//! VMW — raster display of the "keying voltage" (V-1…V-5).
//!
//! Row `i` of the raster is the segment `[t0 + i·k·T, t0 + i·k·T + T)` of the signal (`T` the
//! line length, `k` the stroboscopic step 1…1000), stretched to `width` pixels; rows go top
//! down like a fax. A periodic frame structure of period `P` is vertical when `T = P`; with
//! `T ≠ P` a feature moves by `k·(P − T)` per row and the picture is slanted.
//!
//! * [`raster`] builds the pixel values for the visible rows only: each pixel is the mean of
//!   at most [`MAX_TAPS`] equally spaced (linearly interpolated) samples of its time span, so
//!   the cost is `O(width · rows)` whatever the file length or `T` (V-5: large files).
//! * [`period_from_slant`]: a line drawn along a slanted feature (`dx`, `dy` pixels, V-4)
//!   gives the period `P = T·(1 + (dx/dy)·h/(W·k))` (`h` pixels per row, `W` pixels per row
//!   length).
//! * "by angle" mode (V-2): [`period_from_angle`] — the same correction for a slant angle θ
//!   from the vertical, `dx/dy = tan θ` (SA steps ±30°).
//! * [`measure_period`]: automatic alignment from the FFT autocorrelation of the stretch —
//!   the peak near `T` (significance against the noise around it), refined on the peaks at
//!   `2P, 4P, …` ([`measure_period_with`]); ≤ 1e-5 relative even when only a 48-bit sync
//!   word (5 % of a frame) repeats.

use serde::{Deserialize, Serialize};

/// Most samples averaged per raster pixel.
pub const MAX_TAPS: usize = 32;

/// Raster geometry.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RasterParams {
    /// Start of row 0, s.
    pub start_s: f64,
    /// Line length T, s.
    pub period_s: f64,
    /// Stroboscopic step k (rows advance by k·T).
    pub step: u32,
    /// Number of rows.
    pub rows: usize,
    /// Pixels per row.
    pub width: usize,
}

/// Linear interpolation of `x` at fractional index `t` (NaN outside).
fn lin(x: &[f32], t: f64) -> f32 {
    if t < 0.0 || t > (x.len() as f64 - 1.0) || x.is_empty() {
        return f32::NAN;
    }
    let i = t.floor() as usize;
    let mu = (t - i as f64) as f32;
    if i + 1 >= x.len() {
        return x[i];
    }
    x[i] + (x[i + 1] - x[i]) * mu
}

/// Pixel values `rows × width` (row-major); NaN where the row is outside the signal.
pub fn raster(x: &[f32], sr: f64, p: &RasterParams) -> Vec<f32> {
    let w = p.width.max(1);
    let mut out = vec![f32::NAN; w * p.rows];
    let spp = p.period_s * sr / w as f64; // samples per pixel
    let taps = (spp.ceil() as usize).clamp(1, MAX_TAPS);
    for r in 0..p.rows {
        let t_row = (p.start_s + r as f64 * f64::from(p.step.max(1)) * p.period_s) * sr;
        for c in 0..w {
            let t0 = t_row + c as f64 * spp;
            let (mut s, mut n) = (0.0f32, 0u32);
            for j in 0..taps {
                let v = lin(x, t0 + (j as f64 + 0.5) * spp / taps as f64);
                if v.is_finite() {
                    s += v;
                    n += 1;
                }
            }
            if n > 0 {
                out[r * w + c] = s / n as f32;
            }
        }
    }
    out
}

/// V-4: period from a line drawn along a feature, `dx` pixels to the right over `dy` pixels
/// down, with `row_px` pixels per row, `width` pixels per line and step `k`.
pub fn period_from_slant(t: f64, dx: f64, dy: f64, row_px: f64, width: f64, k: u32) -> f64 {
    if dy.abs() < 1e-9 || width <= 0.0 {
        return t;
    }
    t * (1.0 + dx / dy * row_px / (width * f64::from(k.max(1))))
}

/// V-2 "by angle": period that straightens a slant of `deg` degrees from the vertical
/// (positive: the feature moves right going down).
pub fn period_from_angle(t: f64, deg: f64, row_px: f64, width: f64, k: u32) -> f64 {
    period_from_slant(t, deg.to_radians().tan(), 1.0, row_px, width, k)
}

/// Result of [`measure_period`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PeriodFit {
    /// Measured period, s.
    pub period_s: f64,
    /// Periods spanned by the longest lag used (the precision grows with it).
    pub rows: usize,
    /// Normalized autocorrelation at one period (the share of the frame that repeats).
    pub correlation: f64,
}

/// Longest stretch of signal analysed by [`measure_period`], samples.
pub const MAX_ALIGN_SAMPLES: usize = 1 << 21;
/// Significance (robust σ of the autocorrelation around the period) a period must reach.
pub const ALIGN_Z: f64 = 6.0;
/// Share of the zero-lag autocorrelation a purely periodic waveform repeats at the period.
pub const ALIGN_REPEAT: f64 = 0.5;
/// How far the period's peak of a purely periodic waveform must stand above every lag at
/// 0.3…0.7 of the line length.
pub const ALIGN_ABOVE: f64 = 1.25;

/// Automatic alignment ([`measure_period_with`] without progress).
pub fn measure_period(
    x: &[f32],
    sr: f64,
    start_s: f64,
    t: f64,
    rows: usize,
    k: u32,
) -> Option<PeriodFit> {
    measure_period_with(x, sr, start_s, t, rows, k, &|_| {
        std::ops::ControlFlow::Continue(())
    })
    .flatten()
}

/// Automatic alignment: the period of the frame structure seen with line length `t` over
/// `rows` rows of step `k` from `start_s`. Outer `None`: cancelled; inner `None`: no
/// significant period within ±5 % of `t`.
///
/// The autocorrelation of the stretch (mean removed) is computed for every lag with one FFT
/// (`O(N log N)`, at most [`MAX_ALIGN_SAMPLES`]) and normalized per lag. Only the part of a
/// frame that repeats (a sync word — 5 % of a frame is enough) contributes at the lag `P`;
/// the random rest only adds noise, whose level is measured robustly (median and MAD around
/// it) at the lags 0.3…0.7·`t` between the multiples of the period. The highest peak within
/// ±5 % of `t` must exceed that median by [`ALIGN_Z`]·σ — or, for a purely periodic waveform (whose correlation at those lags
/// is no noise), repeat at least [`ALIGN_REPEAT`] of the zero-lag value and stand
/// [`ALIGN_ABOVE`] times above every lag there. It is then refined
/// on the peaks at `2P, 4P, 8P, …` (each predicted from the current estimate, parabolic
/// interpolation): the error of one peak position (a fraction of a sample) is divided by the
/// number of periods spanned, ≈ 1e-7 relative over 100 frames.
pub fn measure_period_with(
    x: &[f32],
    sr: f64,
    start_s: f64,
    t: f64,
    rows: usize,
    k: u32,
    progress: sa_dsp::Progress<'_>,
) -> Option<Option<PeriodFit>> {
    use rustfft::num_complex::Complex;
    let tp = t * sr;
    if tp.is_nan() || tp < 8.0 || x.is_empty() {
        return Some(None);
    }
    let a0 = (start_s * sr).round().max(0.0) as usize;
    if a0 >= x.len() {
        return Some(None);
    }
    let want = ((rows.max(2) as f64 * f64::from(k.max(1)) + 1.2) * tp) as usize;
    let n = want.min(x.len() - a0).min(MAX_ALIGN_SAMPLES);
    if (n as f64) < 2.2 * tp {
        return Some(None);
    }
    let y: Vec<f64> = x[a0..a0 + n].iter().map(|&v| f64::from(v)).collect();
    let mean = y.iter().sum::<f64>() / n as f64;
    let m = (2 * n).next_power_of_two();
    let mut buf: Vec<Complex<f64>> = y
        .iter()
        .map(|v| Complex::new(v - mean, 0.0))
        .chain(std::iter::repeat(Complex::new(0.0, 0.0)))
        .take(m)
        .collect();
    let mut planner = rustfft::FftPlanner::new();
    planner.plan_fft_forward(m).process(&mut buf);
    if progress(0.4).is_break() {
        return None;
    }
    for v in buf.iter_mut() {
        *v = Complex::new(v.norm_sqr(), 0.0);
    }
    planner.plan_fft_inverse(m).process(&mut buf);
    if progress(0.8).is_break() {
        return None;
    }
    let r0 = buf[0].re;
    if r0 <= 0.0 {
        return Some(None);
    }
    // Normalized per lag (unbiased).
    let rn = |l: usize| -> f64 {
        if l >= n {
            0.0
        } else {
            buf[l].re / r0 * n as f64 / (n - l) as f64
        }
    };
    let peak = |lo: usize, hi: usize| -> Option<(f64, f64)> {
        let hi = hi.min(n - 2);
        if lo < 1 || hi <= lo {
            return None;
        }
        let kb = (lo..=hi).max_by(|&a, &b| rn(a).total_cmp(&rn(b)))?;
        let (ym, y0, yp) = (rn(kb - 1), rn(kb), rn(kb + 1));
        let den = ym - 2.0 * y0 + yp;
        let frac = if den < 0.0 {
            (0.5 * (ym - yp) / den).clamp(-0.5, 0.5)
        } else {
            0.0
        };
        Some((kb as f64 + frac, y0))
    };
    // Coarse: ±5 % of the line length, significance against the robust noise there.
    let (lo, hi) = (
        ((tp * 0.95).floor()) as usize,
        ((tp * 1.05).ceil()) as usize,
    );
    let Some((l1, c1)) = peak(lo, hi) else {
        return Some(None);
    };
    // The highest lag must be a local maximum inside the window: at its edge it is only the
    // flank of a peak outside ±5 % (a tone or narrow-band noise of another period).
    let hi_eff = hi.min(n - 2);
    let kb = (lo..=hi_eff)
        .max_by(|&a, &b| rn(a).total_cmp(&rn(b)))
        .unwrap_or(lo);
    if kb <= lo || kb >= hi_eff || rn(kb) < rn(kb - 1) || rn(kb) < rn(kb + 1) {
        return Some(None);
    }
    // Noise baseline: lags between the multiples of the line length (0.3…0.7·T), where a
    // frame structure does not correlate: their median (a constant offset there, e.g. the
    // start / stop bits of asynchronous characters against the mean) and the robust spread
    // around it (MAD).
    let (b0, b1) = ((0.3 * tp) as usize, (0.7 * tp) as usize);
    let stride = ((b1 - b0) / 20_000).max(1);
    let mut band: Vec<f64> = (b0..b1).step_by(stride).map(rn).collect();
    band.sort_by(f64::total_cmp);
    let med = band.get(band.len() / 2).copied().unwrap_or(0.0);
    let band_max = band
        .first()
        .map_or(0.0, |v| v.abs())
        .max(band.last().map_or(0.0, |v| v.abs()));
    let band_top = band.last().copied().unwrap_or(0.0);
    // The spread of |rn| there (the rule before the median was taken out): a peak over a
    // deep, flat trough (a tone, narrow-band noise) is high above the median but not above
    // the band itself.
    let mut abs: Vec<f64> = band.iter().map(|v| v.abs()).collect();
    abs.sort_by(f64::total_cmp);
    let sigma_abs = 1.4826 * abs.get(abs.len() / 2).copied().unwrap_or(0.0) + 1e-12;
    let mut dev: Vec<f64> = band.iter().map(|v| (v - med).abs()).collect();
    dev.sort_by(f64::total_cmp);
    let sigma = 1.4826 * dev.get(dev.len() / 2).copied().unwrap_or(0.0) + 1e-12;
    // A purely periodic waveform (the same line every period, a fax-like image) correlates
    // at every lag, so the baseline above is not noise there. It is accepted instead when
    // most of the power repeats at the period (≥ [`ALIGN_REPEAT`] of the zero-lag value) and
    // the peak stands clearly above every lag between the multiples (a slowly varying or
    // low-pass signal correlates there as much and is still rejected).
    // Above the band's median by ALIGN_Z·σ, and above the band itself (higher than every lag
    // there, or ALIGN_Z·σ of |rn|): a flat positive plateau (asynchronous characters) passes,
    // a trough under the median does not lift a low peak.
    let by_noise = c1 - med >= ALIGN_Z * sigma && (c1 > band_top || c1 >= ALIGN_Z * sigma_abs);
    let periodic = c1 >= ALIGN_REPEAT && c1 >= ALIGN_ABOVE * band_max;
    if !by_noise && !periodic {
        return Some(None);
    }
    // The noise level the refinement peaks must exceed (none for a periodic waveform).
    let (base, floor) = if by_noise { (med, sigma) } else { (0.0, 0.0) };
    // A quarter of the dominant oscillation period of the ACF around the peak (the distance
    // from the peak to the nearest local minimum ≈ half a period): the refinement windows stay
    // below it, so they cannot jump by a carrier cycle on a raw carrier-modulated input.
    let k1 = l1.round() as usize;
    let mut dl = 0usize;
    while k1 > dl + 1 && rn(k1 - dl - 1) < rn(k1 - dl) && dl < hi - lo {
        dl += 1;
    }
    let mut dr = 0usize;
    while k1 + dr + 2 < n && rn(k1 + dr + 1) < rn(k1 + dr) && dr < hi - lo {
        dr += 1;
    }
    let quarter = (dl.min(dr) / 2).max(1);
    let mut p = l1;
    let mut spanned = 1usize;
    let mut mult = 2usize;
    while (mult as f64) * p < 0.9 * n as f64 {
        let pred = mult as f64 * p;
        let w = ((3.0 + mult as f64 * 0.3).ceil() as usize).min(quarter);
        let c = pred.round() as usize;
        match peak(c.saturating_sub(w), c + w) {
            Some((l, v)) if v >= 0.5 * c1 && v - base >= 4.0 * floor => {
                p = l / mult as f64;
                spanned = mult;
            }
            _ => break,
        }
        mult *= 2;
    }
    let _ = progress(1.0);
    Some(Some(PeriodFit {
        period_s: p / sr,
        rows: spanned,
        correlation: c1,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bursts of a 300 Hz tone, 20 ms every `period` s.
    fn bursts(sr: f64, dur: f64, period: f64) -> Vec<f32> {
        (0..(dur * sr) as usize)
            .map(|i| {
                let t = i as f64 / sr;
                let ph = (t / period).fract() * period;
                if ph < 0.02 {
                    (std::f64::consts::TAU * 300.0 * ph).sin() as f32
                } else {
                    0.0
                }
            })
            .collect()
    }

    #[test]
    fn aligned_raster_is_vertical_and_period_is_measured() {
        let sr = 8000.0;
        let p = 0.108;
        let x = bursts(sr, 12.0, p);
        let rp = RasterParams {
            start_s: 0.0,
            period_s: p,
            step: 1,
            rows: 50,
            width: 200,
        };
        let img = raster(&x, sr, &rp);
        // The burst columns (first 20 ms → 37 px) are the same in every row.
        let energy = |r: usize, c0: usize, c1: usize| -> f32 {
            (c0..c1).map(|c| img[r * 200 + c].abs()).sum()
        };
        for r in 0..50 {
            assert!(energy(r, 0, 30) > 5.0, "row {r}");
            assert!(energy(r, 60, 200) < 1e-3);
        }
        // Start 1 % off: the measured period is within 1e-5.
        let f = measure_period(&x, sr, 0.0, p * 1.01, 100, 1).unwrap();
        assert!(((f.period_s - p) / p).abs() < 1e-5, "{}", f.period_s);
        let f = measure_period(&x, sr, 0.0, p * 0.995, 40, 2).unwrap();
        assert!(((f.period_s - p) / p).abs() < 1e-5, "{}", f.period_s);
        // Raw carrier-modulated frames (a 2880 Hz carrier — 108 cycles per frame — keyed by a
        // 6-bit sync and random payload, plus noise): the ACF oscillates every 2.8 samples;
        // the refinement must not jump a carrier cycle. A 0.1-sample-per-period jump would
        // be a 1e-4 relative error.
        let sr2 = 8000.0;
        let p2 = 0.0375; // 300 samples
        let pat: Vec<f64> = (0..20)
            .map(|k| if (k * 7) % 3 == 0 { 1.0 } else { -1.0 })
            .collect();
        let mut rng = sa_gen::Rng::new(5);
        let payload: Vec<f64> = (0..(sr2 * 40.0) as usize / 15 + 1)
            .map(|_| if rng.next_u64() & 1 == 1 { 1.0 } else { -1.0 })
            .collect();
        let y: Vec<f32> = (0..(sr2 * 40.0) as usize)
            .map(|i| {
                // Bits 0…5 of a frame: a fixed sync; the rest pseudo-random per frame.
                let bit = (i % 300) / 15;
                let a = if bit < 6 { pat[bit] } else { payload[i / 15] };
                let n = ((i as u64).wrapping_mul(2654435761) % 1000) as f64 / 1000.0 - 0.5;
                (0.5 * a * (std::f64::consts::TAU * 2880.0 * i as f64 / sr2).cos() + 0.3 * n) as f32
            })
            .collect();
        let f2 = measure_period(&y, sr2, 0.0, p2 * 1.003, 200, 1).unwrap();
        assert!(((f2.period_s - p2) / p2).abs() < 1e-5, "{}", f2.period_s);
        // Slant formula.
        let t = 0.1;
        let pp = period_from_slant(t, 10.0, 100.0, 4.0, 400.0, 1);
        assert!((pp - 0.1 * (1.0 + 0.1 * 4.0 / 400.0)).abs() < 1e-15);
        assert_eq!(period_from_slant(t, 1.0, 0.0, 4.0, 400.0, 1), t);
        assert!((period_from_angle(t, 45.0, 4.0, 400.0, 1) - t * 1.01).abs() < 1e-12);
    }

    /// A purely periodic waveform (the same 106.667-ms line repeated: 40 harmonics) is
    /// found and refined to 1e-6 although it correlates at every lag; white and low-pass
    /// noise are still rejected.
    #[test]
    fn periodic_waveform_accepted_noise_rejected() {
        let sr = 8000.0;
        let p = 0.106_667;
        let tones: Vec<(f64, f64, f64)> = (1..=40)
            .map(|h| {
                let h = f64::from(h);
                (
                    h / p,
                    0.02 / h.sqrt(),
                    (h * 2.399).rem_euclid(std::f64::consts::TAU),
                )
            })
            .collect();
        let x: Vec<f32> = match sa_gen::multitone(sr, 80_000, &tones) {
            sa_core::Samples::Real(v) => v.to_vec(),
            sa_core::Samples::Complex(_) => unreachable!(),
        };
        for t in [0.105, 0.108] {
            let f = measure_period(&x, sr, 0.0, t, 200, 1).expect("periodic accepted");
            assert!((f.period_s / p - 1.0).abs() < 1e-6, "{t}: {}", f.period_s);
            assert!(f.rows >= 8, "refined over {} periods", f.rows);
        }
        // White noise and low-pass (strongly correlated, aperiodic) noise: no period.
        let mut rng = sa_gen::Rng::new(11);
        let white: Vec<f32> = (0..80_000)
            .map(|_| (rng.next_u64() % 2001) as f32 / 1000.0 - 1.0)
            .collect();
        assert!(measure_period(&white, sr, 0.0, 0.105, 200, 1).is_none());
        let mut acc = 0.0f32;
        let lowpass: Vec<f32> = white
            .iter()
            .map(|&w| {
                acc = 0.999 * acc + 0.001 * w;
                acc
            })
            .collect();
        assert!(measure_period(&lowpass, sr, 0.0, 0.105, 200, 1).is_none());
    }

    /// Asynchronous Baudot (50 Bd, 5 random data bits between a start bit and 1.5 stop bits:
    /// 150-ms characters, sent back to back), the discriminator output ±1 with noise: Auto
    /// align finds the character period from 145 ms.
    #[test]
    fn async_baudot_character_period() {
        let sr = 8000.0;
        let bit = 160usize; // 20 ms
        let ch = bit * 15 / 2; // 7.5 bits = 150 ms
        let mut rng = sa_gen::Rng::new(3);
        let mut x = Vec::new();
        while x.len() < 8000 * 20 {
            let data: Vec<f32> = (0..5)
                .map(|_| if rng.next_u64() & 1 == 1 { 1.0 } else { -1.0 })
                .collect();
            for i in 0..ch {
                let b = i / bit;
                let v = match b {
                    0 => -1.0,
                    1..=5 => data[b - 1],
                    _ => 1.0,
                };
                let n = (rng.next_u64() % 1001) as f32 / 1000.0 - 0.5;
                x.push(v + 0.3 * n);
            }
        }
        let f = measure_period(&x, sr, 0.0, 0.145, 100, 1).expect("character period");
        assert!((f.period_s / 0.15 - 1.0).abs() < 1e-4, "{}", f.period_s);
    }

    /// AR(2) narrow-band noise centred at `f0` Hz with correlation time `tau` s.
    fn narrow_band(sr: f64, n: usize, f0: f64, tau: f64, seed: u64) -> Vec<f32> {
        let r = (-1.0 / (tau * sr)).exp();
        let a1 = 2.0 * r * (std::f64::consts::TAU * f0 / sr).cos();
        let a2 = -r * r;
        let mut rng = sa_gen::Rng::new(seed);
        let (mut y1, mut y2) = (0.0f64, 0.0f64);
        (0..n)
            .map(|_| {
                let w = (rng.next_u64() % 2001) as f64 / 1000.0 - 1.0;
                let y = a1 * y1 + a2 * y2 + w;
                y2 = y1;
                y1 = y;
                y as f32
            })
            .collect()
    }

    /// No period for a tone or narrow-band noise whose period lies outside ±5 % of T (the
    /// highest lag in the window is only the flank of a peak outside it).
    #[test]
    fn tones_and_narrow_band_noise_outside_the_window_are_rejected() {
        let sr = 8000.0;
        let t = 0.1;
        let n = 180_000;
        for k in [1.1, 0.92] {
            let f = 1.0 / (k * t);
            let x: Vec<f32> = (0..n)
                .map(|i| (std::f64::consts::TAU * f * i as f64 / sr).sin() as f32)
                .collect();
            let got = measure_period(&x, sr, 0.0, t, 200, 1);
            assert!(got.is_none(), "tone at {k}·T: {got:?}");
        }
        for tau in [t, 3.0 * t] {
            for seed in [1, 2, 3] {
                let x = narrow_band(sr, n, 1.0 / (1.1 * t), tau, seed);
                let got = measure_period(&x, sr, 0.0, t, 200, 1);
                assert!(got.is_none(), "narrow-band τ {tau}, seed {seed}: {got:?}");
            }
        }
        // A tone right at T is a period (the periodic path).
        let x: Vec<f32> = (0..n)
            .map(|i| (std::f64::consts::TAU * 10.0 * i as f64 / sr).sin() as f32)
            .collect();
        let f = measure_period(&x, sr, 0.0, 0.102, 200, 1).expect("a tone at T");
        assert!((f.period_s / t - 1.0).abs() < 1e-5, "{}", f.period_s);
    }
}
