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
//! `q ≥ min_quality` only.
//!
//! # Histogram mode (A-3)
//! The block frequencies (q ≥ `min_quality`) form a histogram over the H band. Its peaks
//! ([`super::histogram::find_peaks_auto`]) are the tones; each tone frequency is refined as
//! the median of the block frequencies within ±1.5 HWHM of the histogram mode (at most ¼ of
//! the distance to a neighbour). The tone
//! spacing comes from a least-squares fit of a regular grid to the tones (the smallest grid
//! on which all tones lie within 20 % of a step), so missing tones do not matter. Target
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
    /// Smallest block quality used by the histogram and the tone analysis.
    pub min_quality: f64,
    /// Histogram bin width in Hz (default: H bandwidth / 4000, at least 0.05 Hz).
    pub bin_hz: Option<f64>,
}

impl Default for AofParams {
    fn default() -> Self {
        AofParams {
            block: 32,
            step: 8,
            min_quality: 0.8,
            bin_hz: None,
        }
    }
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
    /// Parameters used.
    pub params: AofParams,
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

/// Default block / step for a document: ⅓ of a symbol when Br is known, else 2 ms; step L/4.
pub fn default_params(sr: f64, br: Option<f64>) -> AofParams {
    let block = match br {
        Some(b) if b > 0.0 => (sr / b / 3.0).round(),
        _ => (sr * 0.002).round(),
    }
    .clamp(8.0, 65_536.0) as usize;
    AofParams {
        block,
        step: (block / 4).max(1),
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

/// Histogram, tones and the recommended block of a set of AOF points (A-2, A-3).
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
    let mut h = Histogram::new(lo, hi, bins);
    for pt in &points {
        if f64::from(pt.q) >= p.min_quality {
            h.add(pt.f, 1.0);
        }
    }
    let peaks = histogram::find_peaks_auto(&h, band, 2.0, 0.05, bins as f64 / 64.0);
    let tones = tone_analysis(&points, &peaks, p.min_quality);
    let min_element = min_element(&points, &tones, p, sr);
    let suggested = min_element.map(|d| ((d * sr / 3.0).round() as usize).max(4));
    AofResult {
        points,
        band,
        range,
        sr,
        params: p,
        histogram: h,
        peaks,
        tones,
        min_element_s: min_element,
        suggested_block: suggested,
    }
}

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
        let found = match histogram::select_grid(&hp, a, b, tol) {
            Ok((g, _)) => Some(g),
            // Two or three tones: the grid of their gcd spacing.
            Err(histogram::CountFreqsError::TooFew(n)) => {
                Some(histogram::evaluate_grid(&hp, a, b, n, tol))
            }
            Err(_) => None,
        };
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
    }
}
