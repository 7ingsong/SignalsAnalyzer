//! VMW — raster display of the "keying voltage" (V-1…V-5).
//!
//! Row `i` of the raster is the segment `[t0 + i·k·T, t0 + i·k·T + T)` of the signal (`T` the
//! line length, `k` the stroboscopic step 1…1000), stretched to `width` pixels; rows go top
//! down like a fax. A periodic frame structure of period `P` is vertical when `T = P`; with
//! `T ≠ P` a feature moves by `k·(P − T)` per row and the picture is slanted.
//!
//! * [`raster`] builds the pixel values for the visible rows only: each pixel is the mean of
//!   at most [`MAX_TAPS`] equally spaced (linearly interpolated) samples of its time span, so
//!   the cost is `O(width · rows)` whatever the file length or `T` (V-5: large files); a
//!   pixel spanning more samples averages every one of them.
//! * [`raster_view`] (V-11): the same with zoom and pan on both axes — an X window within the
//!   line (or past its end, several TS), and zoomed out in Y several rows merged into one
//!   pixel row (their mean, or min / max): nothing is dropped, an isolated pulse stays
//!   visible.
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

/// Pixel values `rows × width` (row-major); NaN where the row is outside the signal. The
/// plain view of [`raster_view`]: one line per row, one row per pixel row.
pub fn raster(x: &[f32], sr: f64, p: &RasterParams) -> Vec<f32> {
    raster_view(x, sr, &RasterView::from(*p), &|_| {
        std::ops::ControlFlow::Continue(())
    })
    .unwrap_or_default()
}

/// How the samples and rows merged into one pixel are combined (V-11).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum Combine {
    /// The mean of everything the pixel covers.
    #[default]
    Mean,
    /// Min / max: the extreme of the pixel (its min or its max) farther from the median of
    /// all pixels' means, so an isolated narrow pulse keeps its full height zoomed out.
    Peak,
}

/// A zoomed / panned view of the raster (V-11): the geometry of [`RasterParams`] plus the X
/// window within a line and the data rows merged into one pixel row.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RasterView {
    /// Start of data row 0, s.
    pub start_s: f64,
    /// Line length T (TS), s.
    pub period_s: f64,
    /// Stroboscopic step k (data rows advance by k·T).
    pub step: u32,
    /// Pixel rows.
    pub rows: usize,
    /// Pixel columns.
    pub width: usize,
    /// Left edge of the view within a line, in lines (TS = 1; 0 = the row's start).
    pub x0: f64,
    /// Lines spanned by the width (1 = one TS; more shows the samples after the line too).
    pub xspan: f64,
    /// Data rows merged into one pixel row (≥ 1; > 1 zoomed out in Y).
    pub merge: u32,
    pub combine: Combine,
}

impl From<RasterParams> for RasterView {
    fn from(p: RasterParams) -> RasterView {
        RasterView {
            start_s: p.start_s,
            period_s: p.period_s,
            step: p.step,
            rows: p.rows,
            width: p.width,
            x0: 0.0,
            xspan: 1.0,
            merge: 1,
            combine: Combine::Mean,
        }
    }
}

impl RasterView {
    /// Start (s) of data row `r` (rows advance by k·T).
    pub fn row_start(&self, r: f64) -> f64 {
        self.start_s + r * f64::from(self.step.max(1)) * self.period_s
    }
}

/// Pixel columns worth computing for a view that merges several rows (V-11): when a column
/// covers less than half a sample, two columns per sample carry everything and the image is
/// stretched to `width` — the cost stays `O(samples in view)` for a short TS zoomed out over
/// the whole record. With one row per pixel row the width is kept (stage 1).
pub fn useful_width(width: usize, xspan: f64, line_samples: f64, merge: u32) -> usize {
    let width = width.max(1);
    let need = (2.0 * xspan * line_samples).ceil().max(16.0);
    if merge <= 1 || !need.is_finite() || need >= width as f64 {
        width
    } else {
        need as usize
    }
}

/// Running sum / min / max of the values a pixel covers.
#[derive(Clone, Copy)]
struct Acc {
    sum: f64,
    n: u64,
    min: f32,
    max: f32,
}

impl Acc {
    const EMPTY: Acc = Acc {
        sum: 0.0,
        n: 0,
        min: f32::INFINITY,
        max: f32::NEG_INFINITY,
    };

    fn add(&mut self, v: f32) {
        self.sum += f64::from(v);
        self.n += 1;
        self.min = self.min.min(v);
        self.max = self.max.max(v);
    }

    fn add_slice(&mut self, s: &[f32]) {
        // f32 sums of short blocks, f64 across them: zoomed out a pixel may cover millions
        // of samples. Non-finite samples are skipped (as by the taps path).
        for c in s.chunks(256) {
            let (mut sum, mut n) = (0.0f32, 0u32);
            let (mut lo, mut hi) = (self.min, self.max);
            for &v in c {
                if v.is_finite() {
                    sum += v;
                    n += 1;
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
            }
            self.sum += f64::from(sum);
            self.n += u64::from(n);
            self.min = lo;
            self.max = hi;
        }
    }

    fn mean(&self) -> f32 {
        if self.n == 0 {
            f32::NAN
        } else {
            (self.sum / self.n as f64) as f32
        }
    }
}

/// The view `v` of the raster (V-1, V-5, V-11): `rows × width` pixel values (row-major), NaN
/// where no sample is covered. `None`: cancelled through `progress`.
///
/// Pixel row `j` merges the data rows `j·merge … (j+1)·merge − 1`; data row `r` starts at
/// `start + r·k·T`; pixel column `c` covers the offsets `[x0 + c·xspan/width, x0 +
/// (c+1)·xspan/width)` lines from the row's start. Nothing is dropped:
/// * a column of up to [`MAX_TAPS`] samples: `ceil(spp)` linearly interpolated taps, at most
///   one sample apart (the stage-1 raster within float rounding — sums in `f64` now —,
///   sub-sample exact for any T);
/// * a wider column: every finite sample of its span (stage 1: 32 taps);
/// * merged rows: all of them — [`Combine::Mean`] the mean, [`Combine::Peak`] the extreme
///   farther from the median of the pixels' means.
///
/// Cost: `O(pixels)` with one row per pixel row and columns of up to [`MAX_TAPS`] samples
/// (V-5), else `O(samples in view)` (with [`useful_width`] at most ≈ 2 operations per sample
/// of the record); the pixel rows run in parallel.
pub fn raster_view(
    x: &[f32],
    sr: f64,
    v: &RasterView,
    progress: sa_dsp::Progress<'_>,
) -> Option<Vec<f32>> {
    use rayon::prelude::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    let w = v.width.max(1);
    let merge = v.merge.max(1) as usize;
    let xspan = if v.xspan.is_finite() && v.xspan > 0.0 {
        v.xspan
    } else {
        1.0
    };
    let x0 = if v.x0.is_finite() { v.x0 } else { 0.0 };
    let line = v.period_s * sr;
    let spp = xspan * line / w as f64; // samples per pixel column
    let exact = spp > MAX_TAPS as f64;
    let taps = (spp.ceil().max(1.0) as usize).min(MAX_TAPS);
    let n = x.len() as f64;
    let (done, stop) = (AtomicUsize::new(0), AtomicBool::new(false));
    let rows: Vec<Vec<Acc>> = (0..v.rows)
        .into_par_iter()
        .map(|j| {
            let mut acc = vec![Acc::EMPTY; w];
            if stop.load(Ordering::Relaxed) {
                return acc;
            }
            for r in j * merge..(j + 1) * merge {
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                let t_row = v.row_start(r as f64) * sr + x0 * line;
                if !t_row.is_finite() || t_row + xspan * line < -1.0 || t_row >= n {
                    continue;
                }
                for (c, a) in acc.iter_mut().enumerate() {
                    let t0 = t_row + c as f64 * spp;
                    if exact {
                        let i0 = t0.ceil().clamp(0.0, n) as usize;
                        let i1 = (t0 + spp).ceil().clamp(0.0, n) as usize;
                        if i1 > i0 {
                            a.add_slice(&x[i0..i1]);
                        }
                    } else {
                        for k in 0..taps {
                            let s = lin(x, t0 + (k as f64 + 0.5) * spp / taps as f64);
                            if s.is_finite() {
                                a.add(s);
                            }
                        }
                    }
                }
            }
            let d = done.fetch_add(1, Ordering::Relaxed) + 1;
            if progress(d as f32 / v.rows.max(1) as f32).is_break() {
                stop.store(true, Ordering::Relaxed);
            }
            acc
        })
        .collect();
    if stop.load(Ordering::Relaxed) {
        return None;
    }
    let mut out: Vec<f32> = rows.iter().flatten().map(Acc::mean).collect();
    if v.combine == Combine::Peak {
        let mut m: Vec<f32> = out.iter().copied().filter(|v| v.is_finite()).collect();
        if !m.is_empty() {
            let mid = m.len() / 2;
            let median = *m.select_nth_unstable_by(mid, f32::total_cmp).1;
            for (o, a) in out.iter_mut().zip(rows.iter().flatten()) {
                if a.n > 0 && a.min.is_finite() && a.max.is_finite() {
                    *o = if a.max - median >= median - a.min {
                        a.max
                    } else {
                        a.min
                    };
                }
            }
        }
    }
    Some(out)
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
/// How far the period's peak of a purely periodic waveform must stand above every |lag| at
/// 0.3…0.7 of the line length (a negative lag at 0.4…0.6 of it, the anti-correlation of a
/// 50 % square wave, does not count).
pub const ALIGN_ABOVE: f64 = 1.25;
/// Least correlation at the period for the repeating-structure path (asynchronous text:
/// the start / stop bits repeat, the data bits do not).
pub const ALIGN_FLOOR: f64 = 0.15;
/// Repeating-structure path: share of the peak at one period the mean over the first
/// [`ALIGN_COMB_K`] multiples must keep (the structure persists, it does not decay).
pub const ALIGN_PERSIST: f64 = 0.5;
/// Repeating-structure path: how far the comb mean at the period must stand above the comb
/// mean at every offset 0.3…0.7 of the line length from the multiples.
pub const ALIGN_COMB: f64 = 1.5;
/// Multiples of the period averaged by the comb of the repeating-structure path.
pub const ALIGN_COMB_K: usize = 16;
/// Most multiples the fine comb of the repeating-structure path averages (each doubling
/// stage costs about 17 comb evaluations of its multiples: linear in the multiples).
pub const ALIGN_FINE_K: usize = 1024;
/// Fewest multiples the comb of the repeating-structure path needs.
pub const ALIGN_COMB_MIN_K: usize = 4;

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
/// ±5 % of `t` must be an interior local maximum of that window and exceed that median by
/// [`ALIGN_Z`]·σ — or, for a purely periodic waveform (whose correlation at those lags is no
/// noise), repeat at least [`ALIGN_REPEAT`] of the zero-lag value and stand [`ALIGN_ABOVE`]
/// times above every |lag| there (the anti-correlation at 0.4…0.6·`t` of a 50 % square wave
/// aside). Failing both, the repeating-structure test on the comb of the multiples decides
/// (asynchronous text, a frame structure under a tone; see [`repeating_structure`]). The
/// first two are then refined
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
    if !r0.is_finite() || r0 <= 0.0 {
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
    let band_top = band.last().copied().unwrap_or(0.0);
    // The largest |rn| there for the purely periodic test, without the anti-correlation
    // around T/2 (0.4…0.6·T): a waveform of half mark, half space (a 50 % square wave)
    // correlates to −1 there and is still a period. A positive correlation there (a period of
    // T/2) still counts.
    let band_max_periodic = (b0..b1)
        .step_by(stride)
        .map(|l| {
            let v = rn(l);
            if (l as f64 / tp - 0.5).abs() <= 0.1 {
                v.max(0.0)
            } else {
                v.abs()
            }
        })
        .fold(0.0f64, f64::max);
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
    let periodic = c1 >= ALIGN_REPEAT && c1 >= ALIGN_ABOVE * band_max_periodic;
    if !by_noise && !periodic {
        // Neither: a repeating structure under a strong deterministic one (the bits of
        // asynchronous text) or under a tone, judged on the comb of the multiples.
        let fit = repeating_structure(&rn, n, tp, (lo, hi), c1, (b0, b1, stride), progress)?;
        let _ = progress(1.0);
        return Some(fit.map(|(p, rows)| PeriodFit {
            period_s: p / sr,
            rows,
            correlation: c1,
        }));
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

/// `rn` (the normalized autocorrelation, zero past `n`) at a fractional lag, linearly
/// interpolated.
fn rn_at(rn: &impl Fn(usize) -> f64, l: f64) -> f64 {
    let i = l.floor();
    let f = l - i;
    let i = i as usize;
    rn(i) * (1.0 - f) + rn(i + 1) * f
}

/// Comb mean of `rn` at the first `k` multiples of the fractional lag `l`, shifted by `d`.
fn comb(rn: &impl Fn(usize) -> f64, l: f64, d: f64, k: usize) -> f64 {
    (1..=k).map(|m| rn_at(rn, m as f64 * l + d)).sum::<f64>() / k as f64
}

/// The repeating-structure path of [`measure_period_with`], taken when neither the noise nor
/// the purely periodic test passed.
///
/// The signal is a periodic part (start / stop bits, a sync word, the mean of each data bit
/// over the text) plus a random part. The random part only correlates near zero lag, while
/// the periodic part correlates at every multiple of the period, and nowhere more than
/// there. Between the multiples (0.3…0.7·T) the periodic part has its own deterministic
/// structure, which the median + MAD of the noise path takes for noise. A tone adds its own
/// cosine at every lag and biases the single peak.
///
/// The comb mean `C(l)` of the autocorrelation at the first [`ALIGN_COMB_K`] multiples of
/// `l` is used: there, a tone's contribution averages out (its phase turns at every
/// multiple), while the periodic part adds up. The period is accepted when
/// * the single peak `c1` is at least [`ALIGN_FLOOR`] (white noise, chirps: near 0);
/// * the comb's peak keeps [`ALIGN_PERSIST`] of `c1` (an aperiodic correlation — low-pass
///   or narrow-band noise — decays over the multiples);
/// * the comb's peak stands [`ALIGN_COMB`] times above `|C|` at every offset 0.3…0.7·T
///   from the multiples (a period of T/2 or T/3 has a peak there as high).
///
/// The period is then refined on the comb over 2k, 4k, … multiples (up to 0.9 of the record,
/// at most [`ALIGN_FINE_K`]) while that comb keeps [`ALIGN_PERSIST`] of the first one's
/// peak: the error of the peak is divided by the number of multiples (1e-4 relative on
/// asynchronous text whose characters are not strictly periodic over the whole stretch,
/// ≈ 1e-6 on frames). Returns the period in samples and the multiples used; outer `None`:
/// cancelled through `progress` (checked between the coarse and the fine stage).
fn repeating_structure(
    rn: &impl Fn(usize) -> f64,
    n: usize,
    tp: f64,
    (lo, hi): (usize, usize),
    c1: f64,
    (b0, b1, stride): (usize, usize, usize),
    progress: sa_dsp::Progress<'_>,
) -> Option<Option<(f64, usize)>> {
    if !c1.is_finite() || c1 < ALIGN_FLOOR {
        return Some(None);
    }
    // Multiples the comb may use: the farthest lag (with the offsets) stays inside the record.
    let fits = |l: f64, extra: f64| ((n as f64 - 3.0 - extra) / l).floor().max(0.0) as usize;
    // The coarse comb (the acceptance test) only uses lags up to n/2: past it the unbiased
    // normalization n/(n−l) inflates the noise of a short record into false peaks.
    let k = (((0.5 * n as f64 - 0.7 * tp) / hi as f64).floor().max(0.0) as usize).min(ALIGN_COMB_K);
    if k < ALIGN_COMB_MIN_K {
        return Some(None);
    }
    // Coarse: the comb over ±5 %, steps of 1/k sample (the m-th multiple moves ≤ 1 sample).
    let steps = (hi - lo) * k;
    let (mut lc, mut cp) = (lo as f64, f64::NEG_INFINITY);
    for j in 0..=steps {
        let l = lo as f64 + j as f64 / k as f64;
        let c = comb(rn, l, 0.0, k);
        if c > cp {
            (lc, cp) = (l, c);
        }
    }
    let step = 1.0 / k as f64;
    if lc <= lo as f64 + step || lc >= hi as f64 - step {
        return Some(None);
    }
    if cp < ALIGN_PERSIST * c1 {
        return Some(None);
    }
    let mut cb = 0.0f64;
    let mut d = b0;
    while d < b1 {
        cb = cb.max(comb(rn, lc, d as f64, k).abs());
        d += stride;
    }
    if cp < ALIGN_COMB * cb {
        return Some(None);
    }
    if progress(0.9).is_break() {
        return None;
    }
    // Fine: the comb over 2k, 4k, … multiples (within 0.9 of the record), each searched
    // around the previous estimate. Asynchronous characters are not strictly periodic over a
    // long stretch (a pause shifts every later character): the doubling stops where the comb
    // no longer keeps [`ALIGN_PERSIST`] of its peak over the first k multiples.
    let kmax = (((0.9 * n as f64) / lc).floor() as usize)
        .min(fits(lc + step, 1.0))
        .min(ALIGN_FINE_K);
    let mut p = best_comb(rn, lc, step, k).0;
    let mut rows = k;
    while rows * 2 <= kmax {
        let (l, v, edge) = best_comb(rn, p, 2.0 / rows as f64, rows * 2);
        // Below the persistence, or the best point at the edge of the search (no peak
        // inside it): keep the last estimate.
        if v < ALIGN_PERSIST * cp || edge {
            break;
        }
        p = l;
        rows *= 2;
    }
    Some(Some((p, rows)))
}

/// The maximum of the comb mean of `k` multiples within `l0 ± half` (steps of 1/(4k)
/// sample, a parabola through the best step and its neighbours): lag, value, and whether the
/// best step lies at the edge of the search.
fn best_comb(rn: &impl Fn(usize) -> f64, l0: f64, half: f64, k: usize) -> (f64, f64, bool) {
    let fs = 1.0 / (4.0 * k as f64);
    let m = (half / fs).ceil() as i64;
    let at = |j: i64| comb(rn, l0 + j as f64 * fs, 0.0, k);
    let (mut jb, mut vb) = (0i64, f64::NEG_INFINITY);
    for j in -m..=m {
        let v = at(j);
        if v > vb {
            (jb, vb) = (j, v);
        }
    }
    let (ym, yp) = (at(jb - 1), at(jb + 1));
    let den = ym - 2.0 * vb + yp;
    let frac = if den < 0.0 {
        (0.5 * (ym - yp) / den).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    (l0 + (jb as f64 + frac) * fs, vb, jb.abs() == m)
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

    /// Asynchronous Baudot carrying 5-figure groups (the digits on the Q…P keys, a space
    /// after each group): 50 Bd, start bit, 5 data bits, 1.5 stop bits, 220 samples per bit
    /// at 11025 Hz (149.66-ms characters), a moving-average LPF of half a bit (the phase
    /// detector's) and noise. The data bits of so few characters have strong means per bit
    /// position: between the multiples of the period the autocorrelation swings ±0.15
    /// around 0.3 at the period, so neither the median + MAD noise test nor the purely
    /// periodic one passes; the comb of the multiples finds the period (to 1e-4).
    #[test]
    fn async_figure_groups_repeating_structure() {
        // ITA2 codes (bit 0 = first data bit) of Q W E R T Y U I O P and space.
        const DIGITS: [u32; 10] = [0x17, 0x13, 0x01, 0x0A, 0x10, 0x15, 0x07, 0x06, 0x18, 0x16];
        const SPACE: u32 = 0x04;
        let sr = 11025.0;
        let bit = 220usize;
        let mut rng = sa_gen::Rng::new(5);
        let mut x = Vec::new();
        let mut k = 0usize;
        while x.len() < 60 * 11025 {
            let code = if k % 6 == 5 {
                SPACE
            } else {
                DIGITS[(rng.next_u64() % 10) as usize]
            };
            k += 1;
            for i in 0..bit * 15 / 2 {
                let b = i / bit;
                x.push(match b {
                    0 => -1.0f32,
                    1..=5 if (code >> (b - 1)) & 1 == 1 => 1.0,
                    1..=5 => -1.0,
                    _ => 1.0,
                });
            }
        }
        let lpf = bit / 2;
        let mut acc = 0.0f32;
        let y: Vec<f32> = (0..x.len())
            .map(|i| {
                acc += x[i];
                if i >= lpf {
                    acc -= x[i - lpf];
                }
                acc / lpf as f32 + 0.5 * ((rng.next_u64() % 2001) as f32 / 1000.0 - 1.0)
            })
            .collect();
        let p = 1650.0 / sr;
        for t in [0.145, 0.14966, 0.155] {
            for start in [0.0, 7.3] {
                let f = measure_period(&y, sr, start, t, 200, 1)
                    .unwrap_or_else(|| panic!("no period from {t} at {start} s"));
                assert!(f.correlation < ALIGN_REPEAT, "c1 {}", f.correlation);
                assert!(
                    (f.period_s / p - 1.0).abs() < 1e-4,
                    "{t} at {start}: {}",
                    f.period_s
                );
            }
        }
        // No period at lags that are not a multiple of the character.
        for t in [0.1, 0.12, 0.2] {
            let got = measure_period(&y, sr, 0.0, t, 200, 1);
            assert!(got.is_none(), "{t}: {got:?}");
        }
    }

    /// White noise in very short records (10 periods of a 10-sample line): false periods stay
    /// as rare as before the repeating-structure path (whose comb stops at n/2, where the
    /// unbiased normalization does not yet inflate the noise).
    #[test]
    fn white_noise_short_records_rarely_give_a_period() {
        let sr = 1000.0;
        let mut rng = sa_gen::Rng::new(77);
        let mut hits = 0;
        for _ in 0..2000 {
            let x: Vec<f32> = (0..100)
                .map(|_| (rng.next_u64() % 2001) as f32 / 1000.0 - 1.0)
                .collect();
            if measure_period(&x, sr, 0.0, 0.01, 200, 1).is_some() {
                hits += 1;
            }
        }
        println!("white noise, short records: {hits}/2000");
        // 11/2000 with the noise and periodic paths alone (22 with the comb up to n − 3).
        assert!(hits <= 15, "{hits}/2000 false periods");
    }

    /// A tone of period T/2 is no period T: its correlation at T/2 is as high as at T (the
    /// anti-correlation around T/2 a 50 % square wave has is tolerated, a positive one not).
    #[test]
    fn tone_at_half_the_line_is_rejected() {
        let sr = 8000.0;
        let x: Vec<f32> = (0..160_000)
            .map(|i| (std::f64::consts::TAU * 20.0 * i as f64 / sr).sin() as f32)
            .collect();
        for t in [0.1, 0.102] {
            let got = measure_period(&x, sr, 0.0, t, 200, 1);
            assert!(got.is_none(), "{t}: {got:?}");
        }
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

    fn go(_: f32) -> std::ops::ControlFlow<()> {
        std::ops::ControlFlow::Continue(())
    }

    fn view(start_s: f64, period_s: f64, rows: usize, width: usize) -> RasterView {
        RasterView::from(RasterParams {
            start_s,
            period_s,
            step: 1,
            rows,
            width,
        })
    }

    /// The stage-1 raster (before V-11), kept as the reference: the mean of `ceil(spp)` ≤
    /// [`MAX_TAPS`] interpolated taps per pixel, summed in `f32`.
    fn stage1_raster(x: &[f32], sr: f64, p: &RasterParams) -> Vec<f32> {
        let w = p.width.max(1);
        let mut out = vec![f32::NAN; w * p.rows];
        let spp = p.period_s * sr / w as f64;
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

    /// V-11: the plain view equals the stage-1 raster within float rounding while a column
    /// spans up to MAX_TAPS samples (its sums are in f64 now), for any start, T and step.
    #[test]
    fn plain_view_is_the_stage1_raster() {
        let sr = 8000.0;
        let x = bursts(sr, 6.0, 0.108);
        for (start_s, period_s, step, width) in [
            (0.013, 0.1037, 1, 300),
            (0.0, 0.108, 3, 200),
            (-0.05, 0.02, 1, 64),
            (0.5, 0.11, 7, 1000),
        ] {
            let rp = RasterParams {
                start_s,
                period_s,
                step,
                rows: 20,
                width,
            };
            let a = raster(&x, sr, &rp);
            let b = stage1_raster(&x, sr, &rp);
            assert_eq!(a.len(), b.len());
            for (i, (p, q)) in a.iter().zip(&b).enumerate() {
                assert!(
                    p.is_nan() && q.is_nan() || (p - q).abs() <= 1e-6 * (1.0 + q.abs()),
                    "{rp:?} pixel {i}: {p} vs {q}"
                );
            }
        }
    }

    /// Non-finite samples are skipped in a column wider than MAX_TAPS samples (the exact
    /// path), as by the taps: plain view (TS 1 s at 48 kHz on 1200 px), merged rows, Mean and
    /// Peak.
    #[test]
    fn non_finite_samples_are_skipped() {
        let sr = 48_000.0;
        let mut x = vec![0.25f32; 3 * 48_000];
        x[100] = f32::NAN;
        x[101] = f32::INFINITY;
        x[48_000 + 1000] = f32::NEG_INFINITY;
        x[48_000 + 1001] = f32::NAN;
        for combine in [Combine::Mean, Combine::Peak] {
            for merge in [1u32, 2] {
                let v = RasterView {
                    merge,
                    combine,
                    ..view(0.0, 1.0, 2, 1200)
                };
                let img = raster_view(&x, sr, &v, &go).unwrap();
                assert!(
                    img[..1200].iter().all(|p| *p == 0.25),
                    "{combine:?} merge {merge}: {:?}",
                    &img[..4]
                );
                if merge == 1 {
                    assert!(img[1200..].iter().all(|p| *p == 0.25), "{combine:?}");
                }
            }
        }
        // A column with nothing finite: NaN (background), not 0.
        let y = vec![f32::NAN; 48_000];
        let img = raster_view(&y, sr, &view(0.0, 1.0, 1, 1200), &go).unwrap();
        assert!(img.iter().all(|p| p.is_nan()));
    }

    /// V-11: a column of more than MAX_TAPS samples averages all of them; X windows within
    /// and past the line; merged rows; Peak keeps an isolated one-sample pulse at full height.
    #[test]
    fn zoom_and_merge_drop_nothing() {
        let sr = 1000.0;
        // Ramp x[i] = i: means are exact.
        let x: Vec<f32> = (0..10_000).map(|i| i as f32).collect();
        // T = 1 s = 1000 samples on 10 columns: 100 samples each (exact path).
        let img = raster_view(&x, sr, &view(0.0, 1.0, 2, 10), &go).unwrap();
        assert_eq!(img[0], 49.5);
        assert_eq!(img[10 + 3], 1000.0 + 349.5);
        // X window: the second half of the line, then two lines (the next line's samples).
        let v = RasterView {
            x0: 0.5,
            xspan: 0.5,
            ..view(0.0, 1.0, 1, 5)
        };
        let img = raster_view(&x, sr, &v, &go).unwrap();
        assert_eq!(img[0], 549.5);
        let v = RasterView {
            xspan: 2.0,
            ..view(0.0, 1.0, 1, 4)
        };
        let img = raster_view(&x, sr, &v, &go).unwrap();
        assert_eq!(img[3], 1749.5);
        // Merged rows: pixel row 0 = data rows 0…3 (step 1: 0…4000 samples).
        let v = RasterView {
            merge: 4,
            ..view(0.0, 1.0, 2, 10)
        };
        let img = raster_view(&x, sr, &v, &go).unwrap();
        assert_eq!(img[0], 1549.5, "mean of rows 0…3, column 0");
        assert_eq!(img[10], 5549.5, "rows 4…7");
        // Beyond the record: NaN.
        let v = RasterView {
            merge: 4,
            ..view(8.0, 1.0, 2, 10)
        };
        let img = raster_view(&x, sr, &v, &go).unwrap();
        assert!(img[0].is_finite() && img[10].is_nan());
        // An isolated one-sample pulse in 10 min @ 8 kHz of noise, the whole record in 100
        // pixel rows of a 1-s line on 200 columns (40 samples × 60 rows per pixel).
        let sr = 8000.0;
        let mut rng = sa_gen::Rng::new(9);
        let mut x: Vec<f32> = (0..600 * 8000)
            .map(|_| ((rng.next_u64() >> 40) as f32 / 16_777_216.0 - 0.5) * 0.2)
            .collect();
        let at = 123 * 8000 + 4567; // row 123, 4567 samples in → column 114
        x[at] = 1.0;
        let (j, c) = (123 / 6, 4567 / 40);
        let v = RasterView {
            merge: 6,
            combine: Combine::Peak,
            ..view(0.0, 1.0, 100, 200)
        };
        let img = raster_view(&x, sr, &v, &go).unwrap();
        let p = img[j * 200 + c];
        let others = img
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != j * 200 + c)
            .fold(0.0f32, |m, (_, v)| m.max(v.abs()));
        assert_eq!(p, 1.0, "Peak: the pulse at full height");
        assert!(others <= 0.1, "{others}");
        // Mean on a silent background: the pulse's 1/240 share, every other pixel 0.
        let mut z = vec![0.0f32; x.len()];
        z[at] = 1.0;
        let img = raster_view(
            &z,
            sr,
            &RasterView {
                combine: Combine::Mean,
                ..v
            },
            &go,
        )
        .unwrap();
        assert!((img[j * 200 + c] - 1.0 / 240.0).abs() < 1e-7);
        assert_eq!(img.iter().filter(|v| **v != 0.0).count(), 1);
        // Cancelled.
        let stop = |_: f32| std::ops::ControlFlow::Break(());
        assert!(raster_view(&x, sr, &view(0.0, 1.0, 64, 200), &stop).is_none());
    }

    #[test]
    fn useful_width_only_when_merging() {
        assert_eq!(useful_width(1200, 1.0, 48.0, 1), 1200);
        assert_eq!(useful_width(1200, 1.0, 48.0, 10), 96);
        assert_eq!(useful_width(1200, 0.1, 48.0, 10), 16);
        assert_eq!(useful_width(1200, 1.0, 4800.0, 10), 1200);
        assert_eq!(useful_width(0, 1.0, f64::NAN, 10), 1);
    }
}
