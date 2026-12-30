//! AOF — approximation by one frequency (A-1…A-4).
//!
//! A block of `L` samples slides over the V fragment with step `S`; each block is
//! approximated by **one** complex exponential, and its frequency is a point `(t, f)` of the
//! AOF plot.
//!
//! # Estimator
//! The analytic signal `z` of the H band ([`sa_dsp::detect::analytic`], soft edges of ¼ of
//! the bandwidth outside the band) is mixed to the band
//! centre `f_c` (phase from the sample index in `f64`). For a block `z_0…z_{L−1}` the
//! least-squares single-tone fit is the maximum of the periodogram
//! `P(ω) = |Σ z_n e^{−jωn}|²` (the maximum-likelihood frequency estimate of one tone in white
//! noise). It is found on a zero-padded FFT (≥ 4·L points) restricted to the H band, then
//! refined by a golden-section search on the exact `P(ω)` within ±1 FFT bin, so the estimate
//! has no grid error — a clean tone reads within 0.01 Hz even for 16-sample blocks.
//! The block **quality** `q = P(ω̂)/(L·Σ|z_n|²) ∈ [0, 1]` is 1 for a pure tone and drops for
//! blocks that straddle a frequency change or are noisy; the histogram uses blocks with
//! `q ≥ min_quality` only. By default the threshold is adaptive (D-32, [`choose_quality`]):
//! 0.8, relaxed to 0.7, 0.6, 0.5 while fewer than a quarter of the blocks reach it — on
//! wide-band real MFSK (a 17-tone modem in a 44 kHz band, blocks of ≈ 0.8 symbol) only ≈ 3 %
//! of the blocks reach 0.8 and the histogram shows 5 of 17 tones; at 0.5 (33 %) 16 tones on
//! the 17-line grid.
//!
//! # Histogram mode (A-3)
//! The block frequencies (q ≥ `min_quality`) form a histogram over the H band. Its peaks
//! ([`super::histogram::find_peaks_auto`], above 5 % of the strongest — of the second
//! strongest when an idle tone is over 4× it — new peaks then only on the grid of the
//! first ones, D-32) are the tones; each tone frequency is refined as
//! the median of the block frequencies within ±1.5 HWHM of the histogram mode (at most ¼ of
//! the distance to a neighbour). The tone
//! spacing comes from a least-squares fit of a regular grid to the tones (the smallest grid
//! on which all tones lie within 20 % of a step), so missing tones do not matter. A grid finer
//! than a quarter of the closest tone spacing (a fine grid passing near a few noisy tones) is
//! refitted with a tolerance of 15 % of that spacing, else no spacing is reported (D-32). Target
//! (A-3): spacing ±1 Hz; on a BUL-DIPLO-like 8-tone signal (240.18 Bd, 242 Hz) the test reads
//! within 0.2 Hz at 20 dB.
//!
//! # Recommended block length (A-2)
//! Points are assigned to the nearest tone (within 30 % of a step); runs of the same tone give
//! element durations `(count − 1)·S + L`. The 10th percentile of the run durations is the
//! "minimum element" (≈ 1/Br), and the recommended block is a third of it.

use rayon::prelude::*;
use rustfft::num_complex::Complex;
use sa_core::{Selection, Signal, SignalKind};
use sa_dsp::progress::{Progress, stage};
use serde::{Deserialize, Serialize};

use super::histogram::{self, GridFit, HistPeak, Histogram};
use crate::ops::OpError;

/// Parameters of AOF.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AofParams {
    /// Block length L, samples (≥ 4).
    pub block: usize,
    /// Step S between blocks, samples (≥ 1).
    pub step: usize,
    /// Smallest block quality used by the histogram and the tone analysis (with
    /// `auto_quality`: the first value tried).
    pub min_quality: f64,
    /// Adaptive quality threshold (D-32, the default): when fewer than
    /// [`AUTO_MIN_GOOD_FRACTION`] of the blocks reach
    /// `min_quality`, it is relaxed step-wise ([`AUTO_QUALITY_STEPS`], down to 0.5); the value
    /// used is [`AofResult::quality`]. `false`: `min_quality` is a fixed value. Settings saved
    /// before D-32 (no field) keep their fixed value.
    #[serde(default)]
    pub auto_quality: bool,
    /// Histogram bin width in Hz (default: H bandwidth / 4000, at least 0.05 Hz).
    pub bin_hz: Option<f64>,
}

impl Default for AofParams {
    fn default() -> Self {
        AofParams {
            block: 32,
            step: 8,
            min_quality: DEFAULT_MIN_QUALITY,
            auto_quality: true,
            bin_hz: None,
        }
    }
}

/// First (and, without `auto_quality`, the default fixed) quality threshold.
pub const DEFAULT_MIN_QUALITY: f64 = 0.8;
/// Thresholds tried by the adaptive quality, in order (those below the requested one).
pub const AUTO_QUALITY_STEPS: [f64; 3] = [0.7, 0.6, 0.5];
/// The adaptive quality accepts a threshold when at least this fraction of the blocks
/// reaches it. A keyed signal analysed with L ≈ ⅓ symbol keeps 50–100 % of its blocks at 0.8;
/// on wide-band real MFSK (blocks near the symbol length, noise of a wide H band) only a few
/// % do, and the histogram then misses most tones.
pub const AUTO_MIN_GOOD_FRACTION: f64 = 0.25;
/// … and at least this many blocks — never more than that fraction of the blocks, so a short
/// fragment whose blocks mostly pass is not relaxed.
pub const AUTO_MIN_GOOD_POINTS: usize = 50;

/// Peaks of the AOF histogram below this fraction of the strongest are dropped before
/// [`histogram::significance_floor`] (bumps of the blocks straddling transitions). When the
/// strongest peak is more than [`AOF_IDLE_RATIO`] times the second (an idle tone), the
/// fraction is taken of the second instead (see [`AOF_IDLE_MAX_PEAKS`]), so the idle tone
/// does not hide the others (D-32).
pub const AOF_PEAK_REL: f64 = 0.05;

/// See [`AOF_PEAK_REL`].
pub const AOF_IDLE_RATIO: f64 = 4.0;

/// The idle-tone search of [`AOF_PEAK_REL`] takes every new peak when the first pass found at
/// most this many; with more, only the new peaks on their tone grid.
pub const AOF_IDLE_MAX_PEAKS: usize = 3;

/// The quality threshold actually used (D-32).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct QualityChoice {
    /// Threshold used for the histogram and the tones.
    pub used: f64,
    /// Threshold requested (`AofParams::min_quality`).
    pub requested: f64,
    /// Adaptive (`AofParams::auto_quality`).
    pub auto: bool,
    /// Fraction of the blocks with `q ≥ used`.
    pub good_fraction: f64,
    /// Fraction of the blocks with `q ≥ requested`.
    pub requested_fraction: f64,
}

impl Default for QualityChoice {
    fn default() -> Self {
        QualityChoice {
            used: DEFAULT_MIN_QUALITY,
            requested: DEFAULT_MIN_QUALITY,
            auto: false,
            good_fraction: 0.0,
            requested_fraction: 0.0,
        }
    }
}

impl QualityChoice {
    /// The threshold was relaxed below the requested one.
    pub fn relaxed(&self) -> bool {
        self.used < self.requested
    }

    /// One-line description, e.g. `q ≥ 0.50 (auto, relaxed from 0.80: 3.4 % of the blocks)`.
    pub fn describe(&self) -> String {
        let mut s = format!("q ≥ {:.2}", self.used);
        if self.relaxed() {
            s.push_str(&format!(
                " (auto, relaxed from {:.2}: {:.1} % of the blocks reached it; {:.1} % used)",
                self.requested,
                100.0 * self.requested_fraction,
                100.0 * self.good_fraction
            ));
        } else if self.auto {
            s.push_str(&format!(
                " (auto; {:.1} % of the blocks)",
                100.0 * self.good_fraction
            ));
        } else {
            s.push_str(&format!(
                " (fixed; {:.1} % of the blocks)",
                100.0 * self.good_fraction
            ));
        }
        s
    }
}

/// Choose the quality threshold for `points` (D-32): `requested`, or with `auto` the first of
/// `requested`, then [`AUTO_QUALITY_STEPS`] below it, that keeps at least
/// [`AUTO_MIN_GOOD_FRACTION`] of the blocks and min([`AUTO_MIN_GOOD_POINTS`], ¼ of them) (the last
/// step, 0.5, when none does).
pub fn choose_quality(points: &[AofPoint], requested: f64, auto: bool) -> QualityChoice {
    let n = points.len();
    let frac = |t: f64| {
        if n == 0 {
            0.0
        } else {
            points.iter().filter(|p| f64::from(p.q) >= t).count() as f64 / n as f64
        }
    };
    let requested_fraction = frac(requested);
    let mut c = QualityChoice {
        used: requested,
        requested,
        auto,
        good_fraction: requested_fraction,
        requested_fraction,
    };
    if !auto || n == 0 {
        return c;
    }
    let need = |f: f64| {
        let good = (f * n as f64).round() as usize;
        let min_good =
            AUTO_MIN_GOOD_POINTS.min((AUTO_MIN_GOOD_FRACTION * n as f64).ceil() as usize);
        f >= AUTO_MIN_GOOD_FRACTION && good >= min_good
    };
    if need(requested_fraction) {
        return c;
    }
    for &t in AUTO_QUALITY_STEPS.iter().filter(|&&t| t < requested) {
        c.used = t;
        c.good_fraction = frac(t);
        if need(c.good_fraction) {
            break;
        }
    }
    c
}

/// Largest number of AOF points of one run.
pub const MAX_POINTS: usize = 4_000_000;

/// One AOF point.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AofPoint {
    /// Time of the block centre in the record, s.
    pub t: f64,
    /// Frequency, Hz.
    pub f: f64,
    /// Block quality 0…1.
    pub q: f32,
}

/// Tones found by the histogram mode (A-3).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AofTones {
    /// Tone frequencies, Hz (ascending).
    pub tones: Vec<f64>,
    /// Points per tone.
    pub counts: Vec<usize>,
    /// Spacing (grid step), Hz, with two or more tones.
    pub spacing: Option<f64>,
    /// The fitted grid (size, start, occupied channels).
    pub grid: Option<GridFit>,
}

/// Result of AOF.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AofResult {
    /// The points, in time order.
    pub points: Vec<AofPoint>,
    /// H band, Hz.
    pub band: (f64, f64),
    /// Sample range `[start, end)` analysed.
    pub range: (usize, usize),
    /// Sample rate.
    pub sr: f64,
    /// Parameters used (`min_quality`: the threshold used, see `quality`).
    pub params: AofParams,
    /// The quality threshold used and how it was chosen (D-32).
    #[serde(default)]
    pub quality: QualityChoice,
    /// Histogram of the good points' frequencies.
    pub histogram: Histogram,
    /// Histogram peaks.
    pub peaks: Vec<HistPeak>,
    /// Tones and spacing.
    pub tones: AofTones,
    /// Minimum element duration, s (A-2).
    pub min_element_s: Option<f64>,
    /// Recommended block length L ≈ ⅓ of the minimum element, samples.
    pub suggested_block: Option<usize>,
}

/// [`default_params`]: blocks per symbol when Br is known (the block is ⅓ of a symbol).
pub const DEFAULT_BLOCKS_PER_SYMBOL: f64 = 3.0;
/// [`default_params`]: steps per block (the step is a quarter of the block).
pub const DEFAULT_STEPS_PER_BLOCK: usize = 4;

/// Default block / step for a document: ⅓ of a symbol when Br is known, else 2 ms; step L/4.
pub fn default_params(sr: f64, br: Option<f64>) -> AofParams {
    let block = match br {
        Some(b) if b > 0.0 => (sr / b / DEFAULT_BLOCKS_PER_SYMBOL).round(),
        _ => (sr * 0.002).round(),
    }
    .clamp(8.0, 65_536.0) as usize;
    AofParams {
        block,
        step: (block / DEFAULT_STEPS_PER_BLOCK).max(1),
        ..AofParams::default()
    }
}

/// Run AOF on the V fragment (whole record without V markers) of `signal` in the H band.
pub fn aof(
    signal: &Signal,
    sel: &Selection,
    p: &AofParams,
    progress: Progress<'_>,
) -> Result<AofResult, OpError> {
    let sr = signal.info.sample_rate;
    let (lo, hi) = sel
        .freq
        .map(|(a, b)| (a.min(b), a.max(b)))
        .ok_or_else(|| OpError::Invalid("set the H markers (band of the signal) first".into()))?;
    let (min, max) = match signal.info.kind {
        SignalKind::Real => (0.0, sr / 2.0),
        SignalKind::Complex => (-sr / 2.0, sr / 2.0),
    };
    let (lo, hi) = (lo.clamp(min, max), hi.clamp(min, max));
    if hi.partial_cmp(&lo) != Some(std::cmp::Ordering::Greater) {
        return Err(OpError::Invalid("the H band is empty".into()));
    }
    let len = signal.info.len;
    let (a, b) = sel.time_clamped(len).unwrap_or((0, len));
    let l = p.block.max(4);
    let s = p.step.max(1);
    if b - a < l {
        return Err(OpError::Invalid(format!(
            "the fragment ({} samples) is shorter than the block ({l} samples)",
            b - a
        )));
    }
    let blocks = (b - a - l) / s + 1;
    if blocks > MAX_POINTS {
        return Err(OpError::Invalid(format!(
            "{blocks} blocks: increase the step S (at most {MAX_POINTS} points)"
        )));
    }
    // Analytic signal with margins (filter transients outside the fragment when possible).
    // At least the half-length of the band filter (edge width sr/256, 80 dB ≈ 1300 taps).
    let pad = 2048 + ((sr / (hi - lo).max(1.0)) * 8.0).ceil() as usize;
    let (pa, pb) = (a.saturating_sub(pad), (b + pad).min(len));
    let frag = sa_dsp::pointwise::copy_range(&signal.samples, (pa, pb));
    // Soft band edges (as the phase detector): a brick-wall cut makes the frequency of a
    // keyed signal ring after every transition.
    let tw = sa_dsp::discriminator::default_transition(sr, Some((lo, hi)));
    let z = sa_dsp::detect::analytic(
        &frag,
        sr,
        Some((lo, hi)),
        Some(tw),
        &stage(progress, 0.0, 0.3),
    )?;
    let fc = (lo + hi) / 2.0;
    let off = a - pa;
    // Mixed to the band centre per block, on the fly (f64 phasor from the absolute sample
    // index, recursive inside the block): no full-length f64 copy of the fragment.
    let rot = Complex::from_polar(1.0, -std::f64::consts::TAU * fc / sr);
    let mix = |st: usize, out: &mut Vec<Complex<f64>>| {
        out.clear();
        let mut ph = sa_dsp::spectral::phasor(a + st, -fc, sr);
        for v in &z[off + st..off + st + l] {
            out.push(Complex::new(f64::from(v.re), f64::from(v.im)) * ph);
            ph *= rot;
        }
    };
    let nfft = (4 * l).next_power_of_two().max(64);
    let half_bw = (hi - lo) / 2.0;
    let est = BlockEstimator::new(l, nfft, sr, half_bw);
    let chunk = 4096usize;
    let mut points = Vec::with_capacity(blocks);
    let stage2 = stage(progress, 0.3, 0.95);
    for c0 in (0..blocks).step_by(chunk) {
        let c1 = (c0 + chunk).min(blocks);
        let part: Vec<AofPoint> = (c0..c1)
            .into_par_iter()
            .map_init(
                || (est.scratch(), Vec::with_capacity(l)),
                |(sc, blk), k| {
                    let st = k * s;
                    mix(st, blk);
                    let (f, q) = est.estimate(blk, sc);
                    AofPoint {
                        t: (a + st) as f64 / sr + l as f64 / (2.0 * sr),
                        f: fc + f * sr,
                        q: q as f32,
                    }
                },
            )
            .collect();
        points.extend(part);
        if stage2(c1 as f32 / blocks as f32).is_break() {
            return Err(OpError::Cancelled);
        }
    }
    let r = analyse(points, (lo, hi), (a, b), sr, *p);
    let _ = progress(1.0);
    Ok(r)
}

/// Histogram, tones and the recommended block of a set of AOF points (A-2, A-3), with the
/// quality threshold of [`choose_quality`] (D-32).
pub fn analyse(
    points: Vec<AofPoint>,
    band: (f64, f64),
    range: (usize, usize),
    sr: f64,
    p: AofParams,
) -> AofResult {
    let (lo, hi) = band;
    let bin = p
        .bin_hz
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(((hi - lo) / 4000.0).max(0.05));
    let bins = (((hi - lo) / bin).ceil() as usize).clamp(16, 1 << 22);
    let quality = choose_quality(&points, p.min_quality, p.auto_quality);
    let mut p = p;
    p.min_quality = quality.used;
    let mut h = Histogram::new(lo, hi, bins);
    for pt in &points {
        if f64::from(pt.q) >= p.min_quality {
            h.add(pt.f, 1.0);
        }
    }
    let max_sigma = bins as f64 / 64.0;
    let mut peaks = histogram::find_peaks_auto(&h, band, 2.0, AOF_PEAK_REL, max_sigma);
    // An idle tone holding 70–90 % of the time can hide the other tones below the floor:
    // when the strongest peak is over [`AOF_IDLE_RATIO`] times the second (or alone), look
    // again with the floor relative to the second peak (alone: a tenth of the floor; a lone
    // carrier stays alone, its noise has no 5σ peaks). With more than
    // [`AOF_IDLE_MAX_PEAKS`] peaks the first ones already give the tone grid: a new peak is
    // kept only on that grid (between its extreme tones), so the bumps of the transitions
    // between the tones are not taken for tones. `significance_floor` still decides in
    // `tone_analysis`.
    let mut proms: Vec<f64> = peaks.iter().map(|p| p.prominence).collect();
    proms.sort_by(|a, b| b.total_cmp(a));
    let rel = match proms[..] {
        [_] => Some(0.1 * AOF_PEAK_REL),
        [p0, p1, ..] if p0 > AOF_IDLE_RATIO * p1 => Some(AOF_PEAK_REL * p1 / p0),
        _ => None,
    };
    if let Some(rel) = rel {
        let more = histogram::find_peaks_auto(&h, band, 2.0, rel, max_sigma);
        if peaks.len() <= AOF_IDLE_MAX_PEAKS {
            peaks = more;
        } else if let Some(g) = tone_analysis(&points, &peaks, p.min_quality).grid {
            let first = &peaks;
            let on_grid = |q: &HistPeak| {
                let u = (q.pos - g.start) / g.step;
                let near_first = first.iter().any(|f| (f.pos - q.pos).abs() <= f.hwhm);
                near_first
                    || (u > -0.15 && u < (g.n - 1) as f64 + 0.15 && (u - u.round()).abs() <= 0.15)
            };
            peaks = more.into_iter().filter(|q| on_grid(q)).collect();
        }
    }
    let tones = tone_analysis(&points, &peaks, p.min_quality);
    let min_element = min_element(&points, &tones, p, sr);
    let suggested = min_element.map(|d| ((d * sr / 3.0).round() as usize).max(4));
    AofResult {
        points,
        band,
        range,
        sr,
        params: p,
        quality,
        histogram: h,
        peaks,
        tones,
        min_element_s: min_element,
        suggested_block: suggested,
    }
}

/// The AOF tone grid's step is at least the closest tone spacing divided by this (D-32).
const MAX_TONE_STEP_RATIO: f64 = 4.0;

fn median(v: &mut [f64]) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    v.sort_by(f64::total_cmp);
    let n = v.len();
    Some(if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    })
}

fn tone_analysis(points: &[AofPoint], peaks: &[HistPeak], min_q: f64) -> AofTones {
    // Significant peaks only (weak bumps of blocks straddling transitions are not tones; a
    // dominant tone never hides the others, see `histogram::significance_floor`).
    let floor =
        histogram::significance_floor(&peaks.iter().map(|p| p.prominence).collect::<Vec<_>>());
    let peaks: Vec<HistPeak> = peaks
        .iter()
        .copied()
        .filter(|p| p.prominence >= floor)
        .collect();
    let peaks = &peaks[..];
    let mut tones = Vec::new();
    let mut counts = Vec::new();
    for (i, pk) in peaks.iter().enumerate() {
        let left = if i > 0 {
            pk.pos - peaks[i - 1].pos
        } else {
            f64::INFINITY
        };
        let right = if i + 1 < peaks.len() {
            peaks[i + 1].pos - pk.pos
        } else {
            f64::INFINITY
        };
        // Around the histogram mode: ±1.5 HWHM, at most ¼ of the distance to a neighbour
        // (blocks that straddle a transition scatter towards the neighbours and would pull
        // the extreme tones inwards).
        let mut w = (1.5 * pk.hwhm).min(0.25 * left.min(right));
        if !w.is_finite() || w <= 0.0 {
            w = 4.0 * pk.hwhm;
        }
        let mut v: Vec<f64> = points
            .iter()
            .filter(|q| f64::from(q.q) >= min_q && (q.f - pk.pos).abs() <= w)
            .map(|q| q.f)
            .collect();
        counts.push(v.len());
        tones.push(median(&mut v).unwrap_or(pk.pos));
    }
    let (spacing, grid) = if tones.len() >= 2 {
        // The same grid selection as Count freqs (acceptance, RMS gate, smallest N of the best
        // absolute residual), with each tone weighted by its points; a tone is significant
        // whatever its share (a dominant tone must not hide the others).
        let hp: Vec<HistPeak> = tones
            .iter()
            .zip(&counts)
            .zip(peaks)
            .map(|((&f, &c), pk)| HistPeak {
                pos: f,
                height: c as f64,
                mass: c as f64,
                prominence: 1.0,
                hwhm: pk.hwhm,
            })
            .collect();
        let (a, b) = (tones[0], *tones.last().unwrap_or(&tones[0]));
        let tol = histogram::default_tolerance(&hp, 0.0).max(1e-9);
        let fit = |tol: f64| match histogram::select_grid(&hp, a, b, tol) {
            Ok((g, _)) => Some(g),
            // Two or three tones: the grid of their gcd spacing.
            Err(histogram::CountFreqsError::TooFew(n)) => {
                Some(histogram::evaluate_grid(&hp, a, b, n, tol))
            }
            Err(_) => None,
        };
        // A grid much finer than the closest tones is not their spacing but a fine grid that
        // happens to pass near a few noisy tones (4 tones at 5 dB gave 107 lines of 2.84 Hz):
        // refit with a tolerance of 15 % of the closest spacing, else no grid (D-32).
        let closest = tones
            .windows(2)
            .map(|w| w[1] - w[0])
            .fold(f64::INFINITY, f64::min);
        let plausible = |g: &GridFit| g.step >= closest / MAX_TONE_STEP_RATIO;
        let mut found = fit(tol);
        if found.as_ref().is_some_and(|g| !plausible(g)) {
            found = fit(tol.max(0.15 * closest)).filter(|g| plausible(g));
        }
        (found.as_ref().map(|g| g.step), found)
    } else {
        (None, None)
    };
    AofTones {
        tones,
        counts,
        spacing,
        grid,
    }
}

fn min_element(points: &[AofPoint], tones: &AofTones, p: AofParams, sr: f64) -> Option<f64> {
    if tones.tones.len() < 2 {
        return None;
    }
    let d = tones.spacing.unwrap_or(f64::INFINITY).min(
        tones
            .tones
            .windows(2)
            .map(|w| w[1] - w[0])
            .fold(f64::INFINITY, f64::min),
    );
    let assign = |pt: &AofPoint| -> Option<usize> {
        if f64::from(pt.q) < p.min_quality {
            return None;
        }
        let (k, e) = tones
            .tones
            .iter()
            .enumerate()
            .map(|(k, &f)| (k, (pt.f - f).abs()))
            .min_by(|x, y| x.1.total_cmp(&y.1))?;
        (e <= 0.3 * d).then_some(k)
    };
    let mut runs = Vec::new();
    let mut cur: Option<(usize, usize)> = None;
    for pt in points {
        match (assign(pt), cur) {
            (Some(k), Some((ck, n))) if k == ck => cur = Some((ck, n + 1)),
            (a, c) => {
                if let Some((_, n)) = c
                    && n >= 2
                {
                    runs.push(((n - 1) * p.step + p.block) as f64 / sr);
                }
                cur = a.map(|k| (k, 1));
            }
        }
    }
    if let Some((_, n)) = cur
        && n >= 2
    {
        runs.push(((n - 1) * p.step + p.block) as f64 / sr);
    }
    if runs.len() < 8 {
        return None;
    }
    runs.sort_by(f64::total_cmp);
    Some(runs[runs.len() / 10])
}

/// Single-tone estimator of one block length.
struct BlockEstimator {
    l: usize,
    nfft: usize,
    fft: std::sync::Arc<dyn rustfft::Fft<f64>>,
    /// FFT bins inside the H band (k, signed bin).
    bins: Vec<(usize, i64)>,
}

struct Scratch {
    buf: Vec<Complex<f64>>,
    work: Vec<Complex<f64>>,
}

impl BlockEstimator {
    fn new(l: usize, nfft: usize, sr: f64, half_bw: f64) -> BlockEstimator {
        let fft = rustfft::FftPlanner::new().plan_fft_forward(nfft);
        let kmax = ((half_bw / sr) * nfft as f64).ceil() as i64;
        let kmax = kmax.min(nfft as i64 / 2 - 1).max(1);
        let bins = (-kmax..=kmax)
            .map(|k| (k.rem_euclid(nfft as i64) as usize, k))
            .collect();
        BlockEstimator { l, nfft, fft, bins }
    }

    fn scratch(&self) -> Scratch {
        Scratch {
            buf: vec![Complex::new(0.0, 0.0); self.nfft],
            work: vec![Complex::new(0.0, 0.0); self.fft.get_inplace_scratch_len()],
        }
    }

    /// `(frequency offset from the band centre in cycles/sample, q)`.
    fn estimate(&self, z: &[Complex<f64>], sc: &mut Scratch) -> (f64, f64) {
        let energy: f64 = z.iter().map(|c| c.norm_sqr()).sum();
        if energy <= 0.0 {
            return (0.0, 0.0);
        }
        sc.buf[..self.l].copy_from_slice(z);
        for v in sc.buf[self.l..].iter_mut() {
            *v = Complex::new(0.0, 0.0);
        }
        self.fft.process_with_scratch(&mut sc.buf, &mut sc.work);
        let (mut bk, mut bp) = (0i64, -1.0);
        for &(k, s) in &self.bins {
            let p = sc.buf[k].norm_sqr();
            if p > bp {
                bp = p;
                bk = s;
            }
        }
        // ω in cycles/sample.
        let dw = 1.0 / self.nfft as f64;
        let pw = |w: f64| -> f64 {
            // Σ z_n e^{−j2πwn} with a recursive rotator (f64; L is a block length).
            let rot = Complex::from_polar(1.0, -std::f64::consts::TAU * w);
            let mut ph = Complex::new(1.0, 0.0);
            let mut acc = Complex::new(0.0, 0.0);
            for v in z {
                acc += v * ph;
                ph *= rot;
            }
            acc.norm_sqr()
        };
        let lim = self.bins.last().map_or(0.5, |b| b.1 as f64 * dw);
        let (mut x0, mut x1) = ((bk as f64 - 1.0) * dw, (bk as f64 + 1.0) * dw);
        x0 = x0.max(-lim);
        x1 = x1.min(lim);
        let g = 0.618_033_988_749_895;
        let mut c = x1 - g * (x1 - x0);
        let mut d = x0 + g * (x1 - x0);
        let (mut fc, mut fd) = (pw(c), pw(d));
        for _ in 0..40 {
            if fc > fd {
                x1 = d;
                d = c;
                fd = fc;
                c = x1 - g * (x1 - x0);
                fc = pw(c);
            } else {
                x0 = c;
                c = d;
                fc = fd;
                d = x0 + g * (x1 - x0);
                fd = pw(d);
            }
            if (x1 - x0).abs() < 1e-12 {
                break;
            }
        }
        let w = 0.5 * (x0 + x1);
        let p = pw(w).max(bp);
        (w, (p / (self.l as f64 * energy)).min(1.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sa_dsp::no_progress;

    #[test]
    fn tone_is_exact_and_quality_one() {
        let sr = 8000.0;
        let x = sa_gen::tone(sr, 8000, 1234.5678, 0.5, 0.0);
        let sig = Signal::new(x, sr, "t");
        let sel = Selection::default()
            .with_freq(1000.0, 1500.0)
            .with_time(1000, 7000);
        let p = AofParams {
            block: 16,
            step: 16,
            ..AofParams::default()
        };
        let r = aof(&sig, &sel, &p, &no_progress).unwrap();
        assert_eq!(r.points.len(), (6000 - 16) / 16 + 1);
        for pt in &r.points {
            assert!((pt.f - 1234.5678).abs() < 0.01, "{}", pt.f);
            assert!(pt.q > 0.999);
        }
        assert_eq!(r.tones.tones.len(), 1);
        // Errors.
        let short = Selection::default()
            .with_freq(1000.0, 1500.0)
            .with_time(0, 8);
        assert!(aof(&sig, &short, &p, &no_progress).is_err());
        assert!(aof(&sig, &Selection::default(), &p, &no_progress).is_err());
        let d = default_params(8000.0, Some(240.0));
        assert_eq!(d.block, 11);
        // A clean tone needs no relaxation.
        assert!(d.auto_quality);
        assert_eq!(r.quality.used, 0.8);
        assert!(!r.quality.relaxed());
    }

    fn pts(qs: &[f32]) -> Vec<AofPoint> {
        qs.iter()
            .enumerate()
            .map(|(i, &q)| AofPoint {
                t: i as f64,
                f: 1000.0,
                q,
            })
            .collect()
    }

    #[test]
    fn adaptive_quality_steps() {
        // 1000 blocks: 5 % ≥ 0.8, 15 % ≥ 0.7, 30 % ≥ 0.6, 60 % ≥ 0.5.
        let mut q = vec![0.85f32; 50];
        q.extend(vec![0.75f32; 100]);
        q.extend(vec![0.65f32; 150]);
        q.extend(vec![0.55f32; 300]);
        q.extend(vec![0.2f32; 400]);
        let p = pts(&q);
        let c = choose_quality(&p, 0.8, true);
        assert_eq!(c.used, 0.6, "{c:?}");
        assert!(c.relaxed());
        assert!((c.requested_fraction - 0.05).abs() < 1e-9);
        assert!((c.good_fraction - 0.3).abs() < 1e-9);
        assert!(
            c.describe().contains("relaxed from 0.80"),
            "{}",
            c.describe()
        );
        // Fixed: never relaxed.
        let f = choose_quality(&p, 0.8, false);
        assert_eq!(f.used, 0.8);
        assert!(f.describe().contains("fixed"));
        // Enough good blocks at 0.8: kept.
        let g = choose_quality(&pts(&[0.9; 400]), 0.8, true);
        assert_eq!(g.used, 0.8);
        assert!(!g.relaxed());
        // Nothing reaches even 0.5: the last step.
        let z = choose_quality(&pts(&[0.1; 400]), 0.8, true);
        assert_eq!(z.used, 0.5);
        assert_eq!(z.good_fraction, 0.0);
        // A requested threshold below the steps is not raised.
        assert_eq!(choose_quality(&pts(&[0.1; 400]), 0.4, true).used, 0.4);
        // A short fragment whose blocks mostly pass is not relaxed (the absolute count is
        // never stricter than the fraction): 40 blocks, 90 % at 0.9.
        let mut short = vec![0.9f32; 36];
        short.extend(vec![0.1f32; 4]);
        assert_eq!(choose_quality(&pts(&short), 0.8, true).used, 0.8);
        // 30 % of 100 blocks at 0.8 (≥ 25 % and ≥ 25 blocks): kept.
        let mut few = vec![0.9f32; 30];
        few.extend(vec![0.65f32; 30]);
        few.extend(vec![0.1f32; 40]);
        assert_eq!(choose_quality(&pts(&few), 0.8, true).used, 0.8);
        // 1000 blocks, 4 % at 0.8, 44 % at 0.6: relaxed to 0.6.
        let mut big = vec![0.9f32; 40];
        big.extend(vec![0.65f32; 400]);
        big.extend(vec![0.1f32; 560]);
        assert_eq!(choose_quality(&pts(&big), 0.8, true).used, 0.6);
        assert_eq!(choose_quality(&[], 0.8, true).used, 0.8);
        // Old settings without the field deserialize as a fixed threshold.
        let old: AofParams =
            serde_json::from_str(r#"{"block":32,"step":8,"min_quality":0.7,"bin_hz":null}"#)
                .unwrap();
        assert!(!old.auto_quality);
        assert_eq!(old.min_quality, 0.7);
    }
}
