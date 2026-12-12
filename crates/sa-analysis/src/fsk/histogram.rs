//! Level histograms (WF "Sum" mode, W-8; AOF histogram mode, A-3) and **Count freqs**
//! (D-20…D-23): the size of the frequency grid of an MFSK signal from the histogram of its
//! discriminator output.
//!
//! # Peaks ([`find_peaks`], [`find_peaks_auto`])
//! The histogram is smoothed with a Gaussian of `σ` bins (Count freqs: fine enough for 400
//! lines, ≥ 30 counts per σ on average, and widened to half the peaks' HWHM); local maxima
//! whose *prominence* (height above the higher of the two minima separating it from higher
//! peaks) exceeds both a relative floor (a fraction of the highest peak; in Count freqs of the
//! second highest when the highest is an idle tone over 4× it, D-32: an idle tone of 90 % is
//! ≈ 100× the rare channels) and five times the Poisson noise of the smoothed count are peaks. A peak's position is the centroid of the
//! raw counts within ±HWHM of the mode of the smoothed histogram, its mass the raw count
//! within ±2 HWHM (not beyond the minima next to it).
//!
//! # Count freqs ([`count_freqs`], [`count_freqs_values`])
//! SA asks for two H markers on the extreme channels of the grid and reports the grid size
//! N (4…~400 frequencies, *not* the number of occupied channels), and Δf when the scale is in
//! Hz. The algorithm:
//! 0. the *lines* are the peaks above [`significance_floor`] and above 10 % of the median
//!    peak prominence ([`SNAP_NEIGHBOUR_REL`]; with fewer than 4 peaks the significance floor
//!    is 0, and a 2 % bump of the transitions must not become a channel; the median, not the
//!    strongest peak, so an idle tone holding most of the time does not hide the others;
//!    both passes of [`count_freqs_values`] use this floor). Weaker peaks only
//!    count as weak lines between channels (`weak_midlines`), or as a weak extreme channel
//!    under a marker;
//! 1. both markers are snapped to the nearest line within 25 % of that line's distance to its
//!    neighbour (a neighbour with at least 10 % of its prominence, so a weak transition bump
//!    does not count; at most half the distance to the nearest peak of any strength and a
//!    quarter of the finest spacing of adjacent lines, so a marker never jumps over a channel
//!    missing from the histogram onto the next line; at least
//!    4 bins), so a marker a few Hz off a line — e.g. on an AOF tone, which a band-limited
//!    discriminator shows slightly elsewhere — still counts (D-32). An extreme channel may be
//!    weaker than that: when no line is that close, a weaker peak *outside* the lines (beyond
//!    the outermost one on the marker's side) is taken within the same limit (the closer of
//!    the two candidates wins). The snapped
//!    values are reported ([`CountFreqs::markers`]). Otherwise the error names the marker,
//!    its value and the nearest line ("the markers are not on lines"); a histogram with fewer
//!    than two distinct lines is [`CountFreqsError::NoLines`];
//! 2. for N = 2, 3, …, 400 the grid `a + k·(b − a)/(N − 1)` is tested against every line
//!    between the markers ([`evaluate_grid`]): a peak fits if it is within
//!    `min(20 % of the grid step, tol_abs)` of a grid line, where `tol_abs` is twice the
//!    median peak half-width (at least 2 bins, [`default_tolerance`]) — the absolute limit
//!    keeps fine random grids from "fitting" a few irregular lines. N is accepted when the
//!    fitting peaks carry ≥ 97 % of the mass of the significant peaks
//!    ([`significance_floor`]), are ≥ 90 % of them, and the refined RMS residual is
//!    ≤ 0.08 steps. Among the accepted N ([`select_grid`]) the fit least likely by chance
//!    (`GridFit::chance_log10`: residuals relative to the step) wins — the smallest N within
//!    a factor 10 of it (a grid with `(N−1)·k + 1` lines fits as well but is k× more likely by
//!    chance per line; a coarser wrong grid that merely tolerates few lines has large relative
//!    residuals), whose absolute RMS residual is also within 1.5× of the best (or a quarter of
//!    `tol_abs`); other non-refinement N meeting both are reported as `alternatives`
//!    (ambiguous: shown as a warning). Weak peaks below the significance floor on the
//!    midlines of the grid add `2N − 1` ("weak lines between channels"); conversely, a grid of
//!    `2M − 1` whose odd channels hold few lines, off their channels, becomes `M` with
//!    `2M − 1` as the alternative when `M` fits; odd channels that are only weak or few add `M`
//!    as an alternative (D-32). It is found as
//!    long as the occupied channels are not all on a coarser sub-grid — in practice 20–30 %
//!    of random channels suffice;
//! 3. a weighted least-squares fit of `p_i = a + k_i·Δ` (integer `k_i`) refines the start and
//!    the step; the fit's RMS residual (in steps) is reported for the visual check (D-23).
//!    On raw values ([`count_freqs_values`]) a second pass re-measures the lines on the
//!    cores of the dwells (run edges dropped), which removes the ≈ 0.1–0.2 % compression of
//!    Δf by the transitions.
//!
//! [`evaluate_grid`] scores a manually chosen N (manual correction, D-23).

use serde::{Deserialize, Serialize};

/// A histogram of values with equal bins over `[lo, hi)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Histogram {
    /// Lower edge of bin 0.
    pub lo: f64,
    /// Upper edge of the last bin.
    pub hi: f64,
    /// Count (or weight) per bin.
    pub counts: Vec<f64>,
}

impl Histogram {
    /// Empty histogram with `bins` bins (at least 1) over `[lo, hi)` (widened if empty).
    pub fn new(lo: f64, hi: f64, bins: usize) -> Histogram {
        let (lo, hi) = if hi > lo {
            (lo, hi)
        } else {
            (lo - 0.5, lo + 0.5)
        };
        Histogram {
            lo,
            hi,
            counts: vec![0.0; bins.max(1)],
        }
    }

    /// Bin width.
    pub fn bin_width(&self) -> f64 {
        (self.hi - self.lo) / self.counts.len() as f64
    }

    /// Fractional bin coordinate of value `v` (bin `k` spans `[k, k+1)`).
    pub fn bin_of(&self, v: f64) -> f64 {
        (v - self.lo) / self.bin_width()
    }

    /// Centre value of bin `k`.
    pub fn centre(&self, k: usize) -> f64 {
        self.lo + (k as f64 + 0.5) * self.bin_width()
    }

    /// Add `w` at value `v` (ignored outside the range or if not finite).
    pub fn add(&mut self, v: f64, w: f64) {
        let b = self.bin_of(v);
        if b >= 0.0 && b < self.counts.len() as f64 {
            self.counts[b as usize] += w;
        }
    }

    /// Sum of the counts.
    pub fn total(&self) -> f64 {
        self.counts.iter().sum()
    }

    /// Counts summed into `n` equal cells over `[lo, hi)` (for display; bins are split
    /// proportionally at the cell edges).
    pub fn rebin(&self, lo: f64, hi: f64, n: usize) -> Vec<f64> {
        let mut out = vec![0.0; n];
        if n == 0 || hi <= lo {
            return out;
        }
        let bw = self.bin_width();
        let cw = (hi - lo) / n as f64;
        let k0 = self.bin_of(lo).floor().max(0.0) as usize;
        let k1 = (self.bin_of(hi).ceil().max(0.0) as usize).min(self.counts.len());
        for k in k0..k1 {
            let c = self.counts[k];
            if c == 0.0 {
                continue;
            }
            let (b0, b1) = (self.lo + k as f64 * bw, self.lo + (k + 1) as f64 * bw);
            let (j0, j1) = (((b0 - lo) / cw).floor(), ((b1 - lo) / cw).floor());
            #[allow(clippy::needless_range_loop)]
            for j in (j0.max(0.0) as usize)..=((j1.max(0.0) as usize).min(n - 1)) {
                let (c0, c1) = (lo + j as f64 * cw, lo + (j + 1) as f64 * cw);
                let ov = (b1.min(c1) - b0.max(c0)).max(0.0);
                out[j] += c * ov / bw;
            }
        }
        out
    }

    /// Gaussian-smoothed counts (σ in bins; σ ≤ 0 → a copy).
    pub fn smoothed(&self, sigma: f64) -> Vec<f64> {
        gauss_smooth(&self.counts, sigma)
    }
}

/// Finite min/max of `x`, or `None`.
pub fn finite_range(x: &[f32]) -> Option<(f64, f64)> {
    let mut r: Option<(f32, f32)> = None;
    for &v in x {
        if v.is_finite() {
            r = Some(match r {
                None => (v, v),
                Some((a, b)) => (a.min(v), b.max(v)),
            });
        }
    }
    r.map(|(a, b)| (f64::from(a), f64::from(b)))
}

/// Histogram of the values of `x` with `bins` bins over `range` (default: the finite min/max
/// of `x`, the maximum included).
pub fn value_histogram(x: &[f32], range: Option<(f64, f64)>, bins: usize) -> Histogram {
    let (lo, hi) = range.or_else(|| finite_range(x)).unwrap_or((-1.0, 1.0));
    // Include the maximum: widen by a hair.
    let hi = if range.is_none() {
        hi + (hi - lo).abs().max(1e-9) * 1e-9
    } else {
        hi
    };
    let mut h = Histogram::new(lo, hi, bins);
    let inv = 1.0 / h.bin_width();
    let n = h.counts.len();
    for &v in x {
        let b = (f64::from(v) - h.lo) * inv;
        if b >= 0.0 && b < n as f64 {
            h.counts[b as usize] += 1.0;
        }
    }
    h
}

/// Gaussian smoothing (σ in samples, kernel ±4σ, edges renormalized).
pub fn gauss_smooth(v: &[f64], sigma: f64) -> Vec<f64> {
    if sigma <= 0.0 || v.is_empty() {
        return v.to_vec();
    }
    let r = (4.0 * sigma).ceil() as isize;
    let k: Vec<f64> = (-r..=r)
        .map(|i| (-0.5 * (i as f64 / sigma).powi(2)).exp())
        .collect();
    let n = v.len() as isize;
    (0..n)
        .map(|i| {
            let (mut acc, mut wsum) = (0.0, 0.0);
            for (j, &w) in k.iter().enumerate() {
                let p = i + j as isize - r;
                if p >= 0 && p < n {
                    acc += w * v[p as usize];
                    wsum += w;
                }
            }
            acc / wsum.max(1e-300)
        })
        .collect()
}

/// A histogram peak.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HistPeak {
    /// Position (centroid), value units.
    pub pos: f64,
    /// Smoothed height.
    pub height: f64,
    /// Raw count between the neighbouring minima.
    pub mass: f64,
    /// Prominence (smoothed counts).
    pub prominence: f64,
    /// Half width at half maximum (smoothed), value units.
    pub hwhm: f64,
}

/// Peaks of `h` within `range` (module docs). `sigma` is the smoothing in bins, `min_rel` the
/// relative prominence floor (fraction of the highest peak). Sorted by position.
pub fn find_peaks(h: &Histogram, range: (f64, f64), sigma: f64, min_rel: f64) -> Vec<HistPeak> {
    let s = h.smoothed(sigma);
    let n = s.len();
    if n < 3 {
        return Vec::new();
    }
    let k0 = (h.bin_of(range.0.min(range.1)).floor().max(0.0) as usize).min(n - 1);
    let k1 = (h.bin_of(range.0.max(range.1)).ceil().max(0.0) as usize).min(n - 1);
    // Local maxima (plateaus: first bin of the plateau).
    let mut maxima = Vec::new();
    for k in k0.max(1)..k1.min(n - 1) {
        if s[k] > 0.0 && s[k] > s[k - 1] && s[k] >= s[k + 1] {
            maxima.push(k);
        }
    }
    let top = maxima.iter().map(|&k| s[k]).fold(0.0, f64::max);
    if top <= 0.0 {
        return Vec::new();
    }
    let smooth_gain = (2.0 * std::f64::consts::PI.sqrt() * sigma.max(0.5)).max(1.0);
    let mut out = Vec::new();
    for &k in &maxima {
        // Prominence: walk to each side until a higher value; take the minimum on the way.
        let mut lmin = s[k];
        let mut l = k;
        while l > 0 && s[l - 1] <= s[k] {
            l -= 1;
            lmin = lmin.min(s[l]);
        }
        let ltop = l == 0;
        let mut rmin = s[k];
        let mut r = k;
        while r + 1 < n && s[r + 1] <= s[k] {
            r += 1;
            rmin = rmin.min(s[r]);
        }
        let rtop = r + 1 == n;
        let base = match (ltop, rtop) {
            (true, true) => lmin.min(rmin),
            (true, false) => rmin,
            (false, true) => lmin,
            (false, false) => lmin.max(rmin),
        };
        let prom = s[k] - base;
        let noise = (s[k] / smooth_gain).sqrt();
        if prom < min_rel * top || prom < 5.0 * noise {
            continue;
        }
        // HWHM: the narrower side down to half the height (above the base).
        let half = base + 0.5 * prom;
        let mut l = k;
        while l > 0 && s[l] > half {
            l -= 1;
        }
        let mut r = k;
        while r + 1 < n && s[r] > half {
            r += 1;
        }
        let hw_bins = (k - l).min(r - k).max(1);
        let hwhm = hw_bins as f64 * h.bin_width();
        // Mass: the raw counts over ±2·HWHM, not beyond the minima next to the peak.
        let reach = 2 * hw_bins + 1;
        let mut a = k;
        while a > 0 && k - a < reach && s[a - 1] <= s[a] {
            a -= 1;
        }
        let mut b = k;
        while b + 1 < n && b - k < reach && s[b + 1] <= s[b] {
            b += 1;
        }
        let m: f64 = h.counts[a..=b].iter().sum();
        // Position: the mode (parabolic interpolation of the smoothed peak) — robust to the
        // asymmetric tails that transitions add next to the extreme lines.
        let den = s[k - 1] - 2.0 * s[k] + s[k + 1];
        let frac = if den < 0.0 {
            (0.5 * (s[k - 1] - s[k + 1]) / den).clamp(-0.5, 0.5)
        } else {
            0.0
        };
        let mode = h.centre(k) + frac * h.bin_width();
        // Refined: centroid of the raw counts in a window of ±HWHM symmetric about the mode
        // (the core of the dwell cluster; the asymmetric skirt that transitions add next to
        // the extreme lines stays outside).
        let pos = {
            let (w0, w1) = (mode - hwhm, mode + hwhm);
            let j0 = h.bin_of(w0).floor().max(0.0) as usize;
            let j1 = (h.bin_of(w1).ceil().max(0.0) as usize).min(n - 1);
            let (mut m0, mut m1) = (0.0, 0.0);
            for j in j0..=j1 {
                // Partial overlap of the edge bins with the window.
                let (b0, b1) = (
                    h.lo + j as f64 * h.bin_width(),
                    h.lo + (j + 1) as f64 * h.bin_width(),
                );
                let ov = (b1.min(w1) - b0.max(w0)).max(0.0) / h.bin_width();
                m0 += h.counts[j] * ov;
                m1 += h.counts[j] * ov * 0.5 * (b0.max(w0) + b1.min(w1));
            }
            if m0 > 0.0 { m1 / m0 } else { mode }
        };
        out.push(HistPeak {
            pos,
            height: s[k],
            mass: m,
            prominence: prom,
            hwhm,
        });
    }
    out
}

/// [`find_peaks`] with adaptive smoothing: when the peaks found are much wider than the
/// smoothing (median HWHM > 3σ — the histogram is too noisy at this σ), σ is raised to half
/// the median HWHM (at most `max_sigma` bins) and the search repeated (up to 4 times).
pub fn find_peaks_auto(
    h: &Histogram,
    range: (f64, f64),
    sigma: f64,
    min_rel: f64,
    max_sigma: f64,
) -> Vec<HistPeak> {
    let mut sg = sigma;
    let mut peaks = find_peaks(h, range, sg, min_rel);
    for _ in 0..4 {
        let mut w: Vec<f64> = peaks.iter().map(|p| p.hwhm / h.bin_width()).collect();
        // Mass-weighted towards the strong peaks: use the upper half of the peaks by mass.
        if peaks.len() >= 4 {
            let mut m: Vec<(f64, f64)> = peaks
                .iter()
                .map(|p| (p.mass, p.hwhm / h.bin_width()))
                .collect();
            m.sort_by(|x, y| y.0.total_cmp(&x.0));
            w = m
                .iter()
                .take(peaks.len().div_ceil(2))
                .map(|x| x.1)
                .collect();
        }
        w.sort_by(f64::total_cmp);
        let Some(&med) = w.get(w.len() / 2) else {
            break;
        };
        if med <= 3.0 * sg || sg >= max_sigma {
            break;
        }
        sg = (0.5 * med).min(max_sigma);
        peaks = find_peaks(h, range, sg, min_rel);
    }
    peaks
}

/// Fit of a regular grid `start + k·step`, `k = 0…n−1`, to histogram peaks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GridFit {
    /// Grid size N.
    pub n: usize,
    /// First grid line (refined).
    pub start: f64,
    /// Step Δ (refined), value units (Hz on a Hz scale).
    pub step: f64,
    /// Fraction of the peak mass on the grid.
    pub mass_fit: f64,
    /// Fraction of the peaks on the grid.
    pub count_fit: f64,
    /// RMS distance of the fitting peaks from their grid lines, in steps.
    pub rms_residual: f64,
    /// Occupied channels (grid indices of the fitting peaks), sorted.
    pub channels: Vec<usize>,
    /// Chance of the fit: `Σ log10(max(2|r_i|/Δ, 0.02))` over the fitting significant peaks
    /// (`r_i` the
    /// refined residuals) — the log-probability that random lines fall that close to a grid
    /// of this step. More negative = more significant; a finer grid that also fits is less
    /// significant (each line twice as likely by chance).
    #[serde(default)]
    pub chance_log10: f64,
}

impl GridFit {
    /// Grid line positions.
    pub fn lines(&self) -> Vec<f64> {
        (0..self.n)
            .map(|k| self.start + k as f64 * self.step)
            .collect()
    }
}

/// Relative tolerance of a peak around its grid line (fraction of the step).
pub const FIT_TOLERANCE: f64 = 0.2;
/// Largest RMS residual (in steps) of an accepted grid: a true grid fits to a few % of a step,
/// a random fine grid that merely tolerates the lines scatters them over ±20 % (RMS ≈ 0.12).
pub const MAX_RMS_RESIDUAL: f64 = 0.08;
/// Smallest / largest grid size of Count freqs.
pub const MIN_GRID: usize = 4;
/// Largest grid size of Count freqs.
pub const MAX_GRID: usize = 400;

/// Absolute tolerance of a peak around its grid line: twice the median HWHM of the peaks
/// (line positions of a band-limited discriminator are biased by up to a few Hz), at least two
/// histogram bins (`bin_width`).
pub fn default_tolerance(peaks: &[HistPeak], bin_width: f64) -> f64 {
    let mut w: Vec<f64> = peaks.iter().map(|p| p.hwhm).collect();
    w.sort_by(f64::total_cmp);
    let med = w.get(w.len() / 2).copied().unwrap_or(0.0);
    (2.0 * med).max(2.0 * bin_width)
}

/// Prominence floor of the *significant* peaks: sorted descending, the largest ratio between
/// consecutive prominences splits lines from the weak bumps of the transition floor when it
/// exceeds 4 (otherwise every peak counts).
///
/// A peak is never insignificant when its prominence is ≥ 10 % of the highest or ≥ 25 % of
/// the median of the upper half (a dominant tone must not hide the others), and the floor
/// applies only when at least 3 peaks stay above it.
pub fn significance_floor(prominences: &[f64]) -> f64 {
    let mut p: Vec<f64> = prominences.iter().copied().filter(|v| *v > 0.0).collect();
    p.sort_by(|a, b| b.total_cmp(a));
    if p.len() < 4 {
        return 0.0;
    }
    let top = p[0];
    let upper_med = p[(p.len() / 2) / 2];
    let keep = (0.1 * top).min(0.25 * upper_med);
    let mut best = (1.0, 0.0);
    for w in p.windows(2) {
        let r = w[0] / w[1];
        if r > best.0 {
            best = (r, w[0]);
        }
    }
    let floor = if best.0 > 4.0 { best.1.min(keep) } else { 0.0 };
    if p.iter().filter(|&&v| v >= floor).count() < 3 {
        return 0.0;
    }
    floor
}

/// Score the grid of `n` lines from `a` to `b` against `peaks` (those within the grid), with a
/// least-squares refinement of start and step from the fitting peaks. A peak fits if it is
/// within `min(20 % of the step, tol_abs)` of a line ([`default_tolerance`]).
pub fn evaluate_grid(peaks: &[HistPeak], a: f64, b: f64, n: usize, tol_abs: f64) -> GridFit {
    let n = n.max(2);
    let d = (b - a) / (n - 1) as f64;
    let tol = (FIT_TOLERANCE * d.abs()).min(tol_abs.max(1e-300));
    let inside: Vec<&HistPeak> = peaks
        .iter()
        .filter(|p| p.pos >= a.min(b) - tol && p.pos <= a.max(b) + tol)
        .collect();
    let pmin = significance_floor(&inside.iter().map(|p| p.prominence).collect::<Vec<_>>());
    let total_mass: f64 = inside
        .iter()
        .filter(|p| p.prominence >= pmin)
        .map(|p| p.mass)
        .sum::<f64>()
        .max(1e-300);
    let mut fit = Vec::new();
    for p in &inside {
        let r = (p.pos - a) / d;
        let k = r.round();
        if k >= 0.0 && k <= (n - 1) as f64 && ((r - k) * d).abs() <= tol {
            fit.push((k as usize, p.pos, p.mass.max(1e-12), p.prominence));
        }
    }
    let mass_fit = fit.iter().filter(|f| f.3 >= pmin).map(|f| f.2).sum::<f64>() / total_mass;
    let sig_total = inside.iter().filter(|p| p.prominence >= pmin).count();
    let sig_fit = fit.iter().filter(|f| f.3 >= pmin).count();
    let count_fit = sig_fit as f64 / sig_total.max(1) as f64;
    // Weighted LS: pos = s + k·Δ.
    let (mut start, mut step) = (a, d);
    let mut ks: Vec<usize> = fit.iter().map(|f| f.0).collect();
    ks.sort_unstable();
    ks.dedup();
    if ks.len() >= 2 {
        let (mut sw, mut sk, mut sp, mut skk, mut skp) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for &(k, p, w, _) in &fit {
            let k = k as f64;
            sw += w;
            sk += w * k;
            sp += w * p;
            skk += w * k * k;
            skp += w * k * p;
        }
        let den = sw * skk - sk * sk;
        if den.abs() > 1e-300 {
            step = (sw * skp - sk * sp) / den;
            start = (sp - step * sk) / sw;
        }
    }
    let rms = if fit.is_empty() || step == 0.0 {
        f64::NAN
    } else {
        (fit.iter()
            .map(|&(k, p, _, _)| ((p - start - k as f64 * step) / step).powi(2))
            .sum::<f64>()
            / fit.len() as f64)
            .sqrt()
    };
    let chance_log10 = if step == 0.0 {
        0.0
    } else {
        fit.iter()
            .filter(|f| f.3 >= pmin)
            .map(|&(k, p, _, _)| {
                (2.0 * ((p - start - k as f64 * step) / step).abs())
                    .max(0.02)
                    .log10()
            })
            .sum()
    };
    GridFit {
        n,
        start,
        step,
        mass_fit,
        count_fit,
        rms_residual: rms,
        channels: ks,
        chance_log10,
    }
}

/// Why Count freqs gave no result (SA's messages).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum CountFreqsError {
    /// The markers are closer than a few histogram bins.
    MarkersTooClose,
    /// Marker 1 or 2 is not on a histogram line: no line within the snapping limit (module
    /// docs, step 1).
    NotOnLine {
        /// Marker number (1: the lower one).
        marker: u8,
        /// The marker's value.
        value: f64,
        /// The nearest significant line, if any.
        nearest: Option<f64>,
    },
    /// Fewer than two distinct lines between the markers (a noisy discriminator output).
    NoLines,
    /// The grid has fewer than 4 lines (the size found).
    TooFew(usize),
    /// No regular grid of up to 400 lines fits the lines between the markers.
    TooMany,
}

impl std::fmt::Display for CountFreqsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CountFreqsError::MarkersTooClose => f.write_str(
                "the markers are too close: put them on the extreme channels of the grid",
            ),
            CountFreqsError::NotOnLine {
                marker,
                value,
                nearest,
            } => {
                write!(
                    f,
                    "marker {marker} ({}) is not on a line of the histogram",
                    num(*value)
                )?;
                if let Some(l) = nearest {
                    write!(
                        f,
                        " (nearest line {}, {} away)",
                        num(*l),
                        num((l - value).abs())
                    )?;
                }
                f.write_str(": put both markers on the extreme channels")
            }
            CountFreqsError::NoLines => f.write_str(
                "no distinct lines in the histogram between the markers (a noisy discriminator \
                 output: narrow the H band, give Br so the phase detector low-pass filters, or \
                 use AOF)",
            ),
            CountFreqsError::TooFew(n) => write!(
                f,
                "fewer than {MIN_GRID} frequencies between the markers (grid of {n})"
            ),
            CountFreqsError::TooMany => write!(
                f,
                "more than {MAX_GRID} frequencies, or the lines do not form a regular grid"
            ),
        }
    }
}

/// A value with two decimals (four below 1, e.g. a unitless discriminator scale).
fn num(v: f64) -> String {
    if v.abs() >= 1.0 || v == 0.0 {
        format!("{v:.2}")
    } else {
        format!("{v:.4}")
    }
}

impl std::error::Error for CountFreqsError {}

/// Result of Count freqs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CountFreqs {
    /// The grid (size N, start, step Δ, fit quality, occupied channels).
    pub grid: GridFit,
    /// Marker positions after snapping to the extreme lines.
    pub markers: (f64, f64),
    /// Absolute fit tolerance used (value units), for [`evaluate_grid`].
    pub tolerance: f64,
    /// Other grid sizes (not refinements of `grid.n`) that fit about as well: the answer is
    /// ambiguous (more lines or longer data needed); shown as a warning. `2N − 1` is added
    /// when weak lines sit between the channels (`weak_midlines`).
    pub alternatives: Vec<usize>,
    /// Weak peaks (below the significance floor) on the midlines of the grid: every other
    /// channel may be real but weak — the grid may be `2N − 1`.
    #[serde(default)]
    pub weak_midlines: usize,
    /// All peaks between the markers.
    pub peaks: Vec<HistPeak>,
    /// The only occupied channels are split pairs at both extremes (`0, 1, N−2, N−1`, N ≥ 6):
    /// it looks like FSK-2 whose two tones each show as two close lines; the value is the
    /// shift between the pairs' centres. Shown as a warning (D-32).
    #[serde(default)]
    pub split_fsk2_shift: Option<f64>,
}

/// The shift of an FSK-2 whose tones show as split pairs at both extremes of the grid `g`
/// (occupied channels exactly `0, 1, N−2, N−1`, N ≥ 6), else `None`.
pub fn split_fsk2_shift(g: &GridFit) -> Option<f64> {
    let n = g.n;
    (n >= 6 && g.channels == [0, 1, n - 2, n - 1]).then(|| (n - 2) as f64 * g.step)
}

/// The floor of the Count freqs lines (module docs, step 0): [`significance_floor`] and
/// [`SNAP_NEIGHBOUR_REL`] of the median peak prominence.
fn line_floor(peaks: &[HistPeak]) -> f64 {
    let proms: Vec<f64> = peaks.iter().map(|p| p.prominence).collect();
    significance_floor(&proms).max(SNAP_NEIGHBOUR_REL * median(&proms))
}

/// A grid fit acceptable to Count freqs (module docs, step 2): ≥ 97 % of the mass and ≥ 90 %
/// of the lines on the grid, RMS residual ≤ [`MAX_RMS_RESIDUAL`] steps.
fn grid_accepted(g: &GridFit) -> bool {
    g.mass_fit >= 0.97 && g.count_fit >= 0.9 && g.rms_residual <= MAX_RMS_RESIDUAL
}

/// Median of `v` (0 when empty).
fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    match s.len() {
        0 => 0.0,
        l if l % 2 == 1 => s[l / 2],
        l => 0.5 * (s[l / 2 - 1] + s[l / 2]),
    }
}

/// Count freqs: a peak is a line only when its prominence is at least this fraction of the
/// median peak prominence (step 0), and a neighbouring line limits the snapping distance of a line
/// only when its prominence is at least this fraction of the line's (step 1).
pub const SNAP_NEIGHBOUR_REL: f64 = 0.1;

/// Count freqs: a peak narrower than this fraction of a line's HWHM (and weaker than it) is
/// a *spike* next to that line ([`is_spike`]).
pub const SPIKE_REL: f64 = 0.2;

/// `q` is a spike next to the line `p`: weaker than `p` and narrower than [`SPIKE_REL`] of
/// its HWHM — the flat runs a declicked discriminator holds at intermediate values give such
/// needle-thin peaks between the channels; real channels of one histogram have similar
/// widths. Spikes neither limit the snapping of a marker to `p` nor count as channels.
fn is_spike(q: &HistPeak, p: &HistPeak) -> bool {
    q.prominence < p.prominence && q.hwhm < SPIKE_REL * p.hwhm
}

/// Count freqs: peaks below this fraction of the strongest (of the second strongest when the
/// strongest is an idle tone over 4× it, D-32) are not considered.
pub const COUNT_PEAK_REL: f64 = 0.01;

/// Histogram bins over the marker span used by [`count_freqs_values`].
pub const COUNT_BINS: usize = 8192;

/// Count freqs on the raw values `x` (e.g. a phase-detector output) with markers `m1`, `m2`
/// (two passes: the second refines the line positions from the cores of the dwells, so the
/// step is not compressed by the transitions — Δf within ≈ 0.05 %):
/// a histogram of [`COUNT_BINS`] bins over the span (plus 5 % each side) of the *dwell*
/// samples (local slope `|x[n+1] − x[n−1]|` at most 4× its median — samples on transitions
/// between levels are left out), its counts divided by the mean number of consecutive samples
/// moving by less than a quarter of the finest grid step (independent samples), then
/// [`count_freqs`].
///
/// When a marker is not on a line and the nearest line lies inside the marker span, the
/// histogram may have cut the marker's line off (a wide line just outside the markers'
/// ±5 %): Count freqs runs once more over ±[`COUNT_RETRY_MARGIN`] of the span (the snapping
/// limit, a quarter of the finest line spacing, is unchanged).
pub fn count_freqs_values(x: &[f32], m1: f64, m2: f64) -> Result<CountFreqs, CountFreqsError> {
    count_freqs_values_min(x, m1, m2, MIN_GRID)
}

/// [`count_freqs_values`] accepting grids from `min_grid` (≥ 2) lines: with 2 the result of
/// an FSK-2 discriminator output is its two levels and the shift (`grid.n` 2, `grid.step`
/// the shift) instead of [`CountFreqsError::TooFew`]. The CLI reruns with 2 after `TooFew`
/// to report the levels (D-32); SA's Count freqs itself (D-22) needs 4.
pub fn count_freqs_values_min(
    x: &[f32],
    m1: f64,
    m2: f64,
    min_grid: usize,
) -> Result<CountFreqs, CountFreqsError> {
    let min_grid = min_grid.max(2);
    let r = count_freqs_values_margin(x, m1, m2, COUNT_MARGIN, min_grid);
    // Only when the nearest line is on the inner side of the marker: no line was found
    // outside it, where the cut-off one would be (a line outside but too far stays an error).
    let lower = m1.min(m2);
    let cut_off = matches!(r, Err(CountFreqsError::NotOnLine { value, nearest, .. })
        if nearest.is_none_or(|l| if value == lower { l > value } else { l < value }));
    if cut_off {
        let wide = count_freqs_values_margin(x, m1, m2, COUNT_RETRY_MARGIN, min_grid);
        if wide.is_ok() {
            return wide;
        }
    }
    r
}

/// [`fsk2_levels`]: a line outside the markers holding at least this fraction of the weaker
/// level's dwell mass makes the pair no FSK-2.
pub const FSK2_OUTER_REL: f64 = 0.2;

/// The FSK-2 answer of `sa count-freqs` (D-32) when SA's grid of 4…400 is too few: the two
/// levels and the shift ([`count_freqs_values_min`] with 2 lines), accepted only when the
/// dwell histogram over two marker spans on each side has no other strong line (at least
/// [`FSK2_OUTER_REL`] of the weaker level's mass, beyond a quarter span from the markers) —
/// markers on two neighbouring lines of a 4-FSK stay an error. `None`: no FSK-2, or a level
/// not found in the wide histogram (the check cannot be made).
pub fn fsk2_levels(x: &[f32], m1: f64, m2: f64) -> Option<CountFreqs> {
    let c = count_freqs_values_min(x, m1, m2, 2)
        .ok()
        .filter(|c| c.grid.n == 2)?;
    let (a, b) = (c.markers.0.min(c.markers.1), c.markers.0.max(c.markers.1));
    let span = b - a;
    let range = (a - 2.0 * span, b + 2.0 * span);
    let h = dwell_histogram(x, range, 4096, span / (4.0 * MAX_GRID as f64));
    let sigma = (span / h.bin_width() / 50.0).max(0.75);
    let peaks = find_peaks(&h, range, sigma, COUNT_PEAK_REL);
    let level = |f: f64| {
        peaks
            .iter()
            .filter(|p| (p.pos - f).abs() < 0.25 * span)
            .map(|p| p.mass)
            .fold(0.0, f64::max)
    };
    let weaker = level(a).min(level(b));
    let outer = peaks.iter().any(|p| {
        (p.pos < a - 0.25 * span || p.pos > b + 0.25 * span) && p.mass >= FSK2_OUTER_REL * weaker
    });
    (weaker > 0.0 && !outer).then_some(c)
}

/// Count freqs searches peaks over the markers ± this fraction of their span.
const COUNT_MARGIN: f64 = 0.05;

/// The margin of the second try of [`count_freqs_values`].
pub const COUNT_RETRY_MARGIN: f64 = 0.25;

/// [`count_freqs_values`] with peaks searched over the markers ± `margin` of their span.
fn count_freqs_values_margin(
    x: &[f32],
    m1: f64,
    m2: f64,
    margin: f64,
    min_grid: usize,
) -> Result<CountFreqs, CountFreqsError> {
    let (a, b) = (m1.min(m2), m1.max(m2));
    if b.partial_cmp(&a) != Some(std::cmp::Ordering::Greater) {
        return Err(CountFreqsError::MarkersTooClose);
    }
    let m = margin * (b - a);
    let bins = (COUNT_BINS as f64 * (1.0 + 2.0 * margin)) as usize;
    let step = (b - a) / (4.0 * MAX_GRID as f64);
    let h = dwell_histogram(x, (a - m, b + m), bins, step);
    let first = count_freqs_margin(&h, m1, m2, margin, min_grid);
    // Pass 2: line positions from the cores of the dwells only. Every sample is assigned to
    // the nearest significant line (within 35 % of the distance to its neighbour); of each run
    // of samples on one line only the middle half is kept — the run edges carry the tails of
    // the transitions (low-pass / band filter), which pull every level towards the mean of its
    // neighbours (a compression of ≈ 0.1–0.2 % of Δf) and fill the gaps with weak bumps.
    let Ok((peaks, _)) = count_peaks(&h, a, b, margin) else {
        return first;
    };
    let floor = line_floor(&peaks);
    let lines: Vec<f64> = peaks
        .iter()
        .filter(|p| p.prominence >= floor)
        .map(|p| p.pos)
        .collect();
    if lines.len() < 2 {
        return first;
    }
    let reach: Vec<f64> = (0..lines.len())
        .map(|i| {
            let l = if i > 0 {
                lines[i] - lines[i - 1]
            } else {
                f64::INFINITY
            };
            let r = if i + 1 < lines.len() {
                lines[i + 1] - lines[i]
            } else {
                f64::INFINITY
            };
            0.35 * l.min(r)
        })
        .collect();
    let assign = |v: f32| -> Option<usize> {
        let v = f64::from(v);
        let j = lines.partition_point(|&l| l < v);
        let cand = [j.checked_sub(1), (j < lines.len()).then_some(j)];
        cand.into_iter()
            .flatten()
            .min_by(|&p, &q| (lines[p] - v).abs().total_cmp(&(lines[q] - v).abs()))
            .filter(|&k| (lines[k] - v).abs() <= reach[k])
    };
    let mut core: Vec<f32> = Vec::new();
    let mut i = 0;
    while i < x.len() {
        let Some(k) = assign(x[i]) else {
            i += 1;
            continue;
        };
        let mut j = i + 1;
        while j < x.len() && assign(x[j]) == Some(k) {
            j += 1;
        }
        let len = j - i;
        if len >= 8 {
            core.extend_from_slice(&x[i + len / 4..j - len / 4]);
        }
        i = j;
    }
    if core.len() < 64 {
        return first;
    }
    let h2 = dwell_histogram(&core, (a - m, b + m), bins, step);
    // The second pass refines a clear first answer (same N), and replaces a failed or
    // ambiguous one; a different, unambiguous first answer is kept (dense grids can lose
    // lines in the cores when the samples jitter across the assignment limits).
    match (count_freqs_margin(&h2, m1, m2, margin, min_grid), &first) {
        (Ok(mut c), Ok(f)) if c.grid.n == f.grid.n || !f.alternatives.is_empty() => {
            // Keep the first pass's warnings for the same grid (the cores may lose weak
            // lines between the channels).
            if c.grid.n == f.grid.n {
                for &n in &f.alternatives {
                    if !c.alternatives.contains(&n) {
                        c.alternatives.push(n);
                    }
                }
                c.weak_midlines = c.weak_midlines.max(f.weak_midlines);
            }
            Ok(c)
        }
        (Ok(c), Err(_)) => Ok(c),
        _ => first,
    }
}

/// Histogram of the *dwell* samples of `x` over `range` (see [`count_freqs_values`]): samples
/// whose local slope `|x[n+1] − x[n−1]|` exceeds 4× its median are left out, and the counts
/// are divided by the mean number of samples the signal needs to move by `step` (the
/// correlation length, at most 1/64 of the samples; Count freqs uses a quarter of the finest grid step).
pub fn dwell_histogram(x: &[f32], range: (f64, f64), bins: usize, step: f64) -> Histogram {
    let mut h = Histogram::new(range.0, range.1, bins);
    let bw = step.max(h.bin_width());
    // Dwell samples only: samples on a transition between levels (slope above 4× the median
    // slope) fill the gaps between the lines with a lumpy floor that looks like weak lines.
    let slope = |i: usize| (f64::from(x[i + 1]) - f64::from(x[i - 1])).abs();
    let n = x.len();
    let limit = if n >= 3 {
        let stride = (n / 65_536).max(1);
        let mut s: Vec<f64> = (1..n - 1).step_by(stride).map(slope).collect();
        s.sort_by(f64::total_cmp);
        4.0 * s[s.len() / 2] + 1e-12
    } else {
        f64::INFINITY
    };
    let (lo, hi) = (h.lo, h.hi);
    let mut n_in = 0usize;
    let mut moved = 0.0f64;
    for i in 1..n.saturating_sub(1) {
        let v = f64::from(x[i]);
        // Non-finite neighbours (a gap in a float file) make the slope or the move NaN: skip
        // the sample, or one NaN would poison the correlation length of the whole record.
        let (sl, mv) = (slope(i), (v - f64::from(x[i - 1])).abs());
        if !(lo..hi).contains(&v) || !sl.is_finite() || !mv.is_finite() || sl > limit {
            continue;
        }
        n_in += 1;
        moved += mv;
        h.add(v, 1.0);
    }
    // Adjacent samples of a discriminator output are strongly correlated (they move by less
    // than `step`): scale the counts to independent samples so the Poisson significance test
    // of the peaks holds.
    // Samples needed to move by `step` on average.
    let clump = (bw * n_in as f64 / moved.max(1e-300)).clamp(1.0, (n_in as f64 / 64.0).max(1.0));
    for c in h.counts.iter_mut() {
        *c /= clump;
    }
    h
}

/// Grid selection of Count freqs (module docs, step 2) for lines `peaks` between the extreme
/// lines `pa`, `pb`: the grid and the ambiguous alternatives.
pub fn select_grid(
    peaks: &[HistPeak],
    pa: f64,
    pb: f64,
    tol_abs: f64,
) -> Result<(GridFit, Vec<usize>), CountFreqsError> {
    select_grid_min(peaks, pa, pb, tol_abs, MIN_GRID)
}

/// [`select_grid`] accepting grids from `min_grid` lines.
fn select_grid_min(
    peaks: &[HistPeak],
    pa: f64,
    pb: f64,
    tol_abs: f64,
    min_grid: usize,
) -> Result<(GridFit, Vec<usize>), CountFreqsError> {
    // Every acceptable grid; the answer is the smallest N whose absolute residual is close
    // to the best one (a finer grid that also fits has the same absolute residual; a coarser
    // wrong grid that merely tolerates the lines fits worse).
    let accepted: Vec<GridFit> = (2..=MAX_GRID)
        .map(|n| evaluate_grid(peaks, pa, pb, n, tol_abs))
        .filter(grid_accepted)
        .collect();
    // The most significant fit (lowest chance that random lines fit that well): a finer
    // grid fits a little better in absolute terms but by chance far more easily; a coarser
    // wrong grid that merely tolerates the lines has large residuals relative to its step.
    // Among fits within a factor 10 of the most significant, the smallest N.
    let Some(best) = accepted
        .iter()
        .map(|g| g.chance_log10)
        .min_by(f64::total_cmp)
    else {
        return Err(CountFreqsError::TooMany);
    };
    // Also within 1.5× of the best absolute residual (or a quarter of the tolerance): a grid
    // one line off fits the same lines with larger absolute residuals.
    let abs = |g: &GridFit| g.rms_residual * g.step.abs();
    let best_abs = accepted.iter().map(abs).fold(f64::INFINITY, f64::min);
    let close_abs = |g: &GridFit| abs(g) <= (1.5 * best_abs).max(0.25 * tol_abs);
    let Some(g) = accepted
        .iter()
        .find(|g| g.chance_log10 <= best + 1.0 && close_abs(g))
        .or_else(|| accepted.iter().find(|g| g.chance_log10 <= best + 1.0))
        .cloned()
    else {
        return Err(CountFreqsError::TooMany);
    };
    if g.n < min_grid {
        return Err(CountFreqsError::TooFew(g.n));
    }
    let alternatives: Vec<usize> = accepted
        .iter()
        .filter(|o| {
            o.n != g.n
                && o.n < 2 * g.n
                && (o.n - 1) % (g.n - 1) != 0
                && o.chance_log10 <= g.chance_log10 + 1.0
                && close_abs(o)
        })
        .map(|o| o.n)
        .take(8)
        .collect();
    Ok((g, alternatives))
}

/// Count freqs on a histogram (module docs).
pub fn count_freqs(h: &Histogram, m1: f64, m2: f64) -> Result<CountFreqs, CountFreqsError> {
    count_freqs_margin(h, m1, m2, COUNT_MARGIN, MIN_GRID)
}

/// [`count_freqs`] with peaks searched over the markers ± `margin` of their span.
fn count_freqs_margin(
    h: &Histogram,
    m1: f64,
    m2: f64,
    margin: f64,
    min_grid: usize,
) -> Result<CountFreqs, CountFreqsError> {
    let (a, b) = (m1.min(m2), m1.max(m2));
    let bw = h.bin_width();
    let (peaks, sigma) = count_peaks(h, a, b, margin)?;
    let _ = sigma;
    // (Peaks as in [`count_peaks`].) One relative floor for the lines everywhere below (marker
    // snapping, tolerance, grid selection): the significance floor, and at least
    // [`SNAP_NEIGHBOUR_REL`] of the median peak prominence — with fewer than 4 peaks
    // [`significance_floor`] is 0 and a 2 % bump of the transitions would count as a channel.
    // The median, not the strongest peak: an idle tone holding 60–80 % of the time must not
    // push the other channels below the floor. Peaks below it only count as weak lines
    // between channels.
    let pfloor = line_floor(&peaks);
    let sig: Vec<HistPeak> = peaks
        .iter()
        .copied()
        .filter(|p| p.prominence >= pfloor)
        .collect();
    if sig.len() < 2 {
        return Err(CountFreqsError::NoLines);
    }
    // The finest spacing of adjacent lines bounds the grid step from above: a marker never
    // snaps by more than a quarter of it, so it cannot jump over a channel that is missing
    // from the histogram (an idle tone can leave the rare channels below every floor) onto
    // the next line — that would be a confident wrong grid (D-32). Only lines that are not
    // spikes next to the marker's line count ([`is_spike`]): the held values of a declicked
    // discriminator make needle-thin peaks between the channels that would shrink every limit
    // to a fraction of a hertz.
    let finest_for = |p: &HistPeak| {
        let real: Vec<f64> = sig
            .iter()
            .filter(|q| !is_spike(q, p))
            .map(|q| q.pos)
            .collect();
        real.windows(2)
            .map(|w| w[1] - w[0])
            .fold(f64::INFINITY, f64::min)
    };
    // Snap the markers to the nearest line, within 25 % of the distance from that line to
    // its neighbouring line (at least 4 bins): relative to the step, not to the span, so a
    // marker never jumps to the next channel of a dense grid. Only neighbours of at least
    // [`SNAP_NEIGHBOUR_REL`] of the line's prominence set that distance (a weak bump of the
    // transitions next to a strong line must not shrink the limit to nothing), but the limit
    // never exceeds half the distance to the nearest peak of any strength. A marker within
    // the line's own half width (HWHM) is on it, whatever these limits (D-32).
    let within = |lines: &[HistPeak], m: f64| -> Option<f64> {
        let (i, p) = lines
            .iter()
            .enumerate()
            .min_by(|x, y| (x.1.pos - m).abs().total_cmp(&(y.1.pos - m).abs()))?;
        let dn = lines
            .iter()
            .enumerate()
            .filter(|(j, q)| {
                *j != i && q.prominence >= SNAP_NEIGHBOUR_REL * p.prominence && !is_spike(q, p)
            })
            .map(|(_, q)| (q.pos - p.pos).abs())
            .fold(f64::INFINITY, f64::min);
        let d_any = peaks
            .iter()
            .filter(|q| !is_spike(q, p))
            .map(|q| (q.pos - p.pos).abs())
            .filter(|d| *d > 0.0)
            .fold(f64::INFINITY, f64::min);
        let snap = (0.25 * dn)
            .min(0.25 * finest_for(p))
            .min(0.5 * (b - a))
            .min(0.5 * d_any)
            .max(4.0 * bw)
            .max(p.hwhm.min(0.25 * dn).min(0.5 * d_any));
        ((p.pos - m).abs() <= snap).then_some(p.pos)
    };
    let (s_lo, s_hi) = (sig[0].pos, sig[sig.len() - 1].pos);
    let snap = |m: f64, lower: bool| -> Result<f64, CountFreqsError> {
        // A significant line, or a weaker extreme channel beyond the outermost significant
        // line on this side: the closer of the two.
        let strong = within(&sig, m);
        let weak = within(&peaks, m).filter(|&p| if lower { p < s_lo } else { p > s_hi });
        match (strong, weak) {
            (Some(x), Some(y)) => Some(if (y - m).abs() < (x - m).abs() { y } else { x }),
            (x, y) => x.or(y),
        }
        .ok_or_else(|| CountFreqsError::NotOnLine {
            marker: if (m1 <= m2) == lower { 1 } else { 2 },
            value: m,
            nearest: sig
                .iter()
                .map(|p| p.pos)
                .min_by(|x, y| (x - m).abs().total_cmp(&(y - m).abs())),
        })
    };
    let pa = snap(a, true)?;
    let pb = snap(b, false)?;
    let gap = (pb - pa) / bw;
    if gap.is_nan() || gap < 8.0 {
        return Err(CountFreqsError::MarkersTooClose);
    }
    let tol = 4.0 * bw;
    // Spikes next to both extreme channels' lines are not channels ([`is_spike`]).
    let marker_line = |m: f64| peaks.iter().find(|p| p.pos == m).copied();
    let (la, lb) = (marker_line(pa), marker_line(pb));
    let between: Vec<HistPeak> = peaks
        .iter()
        .copied()
        .filter(|p| p.pos >= pa - tol && p.pos <= pb + tol)
        .filter(|p| !(la.is_some_and(|l| is_spike(p, &l)) && lb.is_some_and(|l| is_spike(p, &l))))
        .collect();
    // The line tolerance from the significant lines' widths (weak bumps are narrow).
    let sig_between: Vec<HistPeak> = between
        .iter()
        .copied()
        .filter(|p| p.prominence >= pfloor)
        .collect();
    let tol_abs = default_tolerance(&sig_between, bw);
    // The grid from the lines only (and the markers' lines: an extreme channel may be weak).
    let mut lines = sig_between.clone();
    for m in [pa, pb] {
        if !lines.iter().any(|p| p.pos == m)
            && let Some(p) = between.iter().find(|p| p.pos == m)
        {
            lines.push(*p);
        }
    }
    lines.sort_by(|x, y| x.pos.total_cmp(&y.pos));
    let (mut g, mut alternatives) = select_grid_min(&lines, pa, pb, tol_abs, min_grid)?;
    // A grid of 2M − 1 whose odd channels hold few lines (at most a quarter as many as the
    // even ones) that sit off their channels (mean offset ≥ 0.1 step) is the grid of M with
    // stray lines between the channels, when M fits the even channels' lines: M is the
    // answer, 2M − 1 the alternative (D-32). The fit significance of the two is nearly equal
    // and flips with a marker moved by a fraction of a bin; the line counts and positions do
    // not. Odd channels that are merely weak (median prominence below a quarter of the even
    // ones), or few but on their channels, may be tones sent less often: 2M − 1 stays the
    // answer, M is listed as an alternative.
    if g.n % 2 == 1 && g.n >= 7 {
        let half = g.n.div_ceil(2);
        let (mut even, mut odd, mut odd_off) = (Vec::new(), Vec::new(), Vec::new());
        let mut even_lines = Vec::new();
        for p in &lines {
            let u = (p.pos - g.start) / g.step;
            let k = u.round();
            if k >= 0.0 && k < g.n as f64 {
                if (k as usize).is_multiple_of(2) {
                    even.push(p.prominence);
                    even_lines.push(*p);
                } else {
                    odd.push(p.prominence);
                    odd_off.push((u - k).abs());
                }
            }
        }
        if even.len() >= 2 && !odd.is_empty() {
            let rare = 4 * odd.len() <= even.len();
            let off = odd_off.iter().sum::<f64>() / odd_off.len() as f64 >= 0.1;
            let weak = median(&odd) < 0.25 * median(&even);
            // M must fit the lines of the even channels (the odd ones are the stray lines in
            // question); the result reports its fit to all the lines.
            if rare && off && grid_accepted(&evaluate_grid(&even_lines, pa, pb, half, tol_abs)) {
                alternatives.retain(|&n| n != half && n != g.n);
                alternatives.insert(0, g.n);
                g = evaluate_grid(&lines, pa, pb, half, tol_abs);
            } else if (rare || weak) && !alternatives.contains(&half) {
                alternatives.push(half);
            }
        }
    }
    // Weak lines between channels: peaks below the significance floor (but above 5σ Poisson,
    // as every peak) on the midlines of the grid mean that every other channel may be real
    // but weak — then the grid may be 2N−1.
    let weak_midlines = between
        .iter()
        .filter(|p| p.prominence < pfloor)
        .filter(|p| {
            let u = (p.pos - g.start) / g.step;
            u > 0.0 && u < (g.n - 1) as f64 && (u - u.floor() - 0.5).abs() <= 0.15
        })
        .count();
    if weak_midlines >= 2 && 2 * g.n - 1 <= MAX_GRID && !alternatives.contains(&(2 * g.n - 1)) {
        alternatives.insert(0, 2 * g.n - 1);
    }
    let split_fsk2_shift = split_fsk2_shift(&g);
    Ok(CountFreqs {
        split_fsk2_shift,
        grid: g,
        markers: (pa, pb),
        tolerance: tol_abs,
        alternatives,
        weak_midlines,
        peaks: between,
    })
}

/// Peaks of a Count freqs histogram between the markers `a < b` (± `margin` of the span) and
/// the smoothing used.
fn count_peaks(
    h: &Histogram,
    a: f64,
    b: f64,
    margin: f64,
) -> Result<(Vec<HistPeak>, f64), CountFreqsError> {
    let bw = h.bin_width();
    let span_bins = (b - a) / bw;
    if span_bins.is_nan() || span_bins < 8.0 {
        return Err(CountFreqsError::MarkersTooClose);
    }
    // Smoothing: fine enough for 400 lines, but with ≥ 30 counts per σ on average (a sparse
    // histogram is mostly Poisson noise at a finer σ); widened further to the peaks' widths.
    let in_span: f64 = {
        let k0 = h.bin_of(a).max(0.0) as usize;
        let k1 = (h.bin_of(b).max(0.0) as usize).min(h.counts.len());
        h.counts[k0.min(k1)..k1].iter().sum()
    };
    let max_sigma = span_bins / 12.0;
    let sigma = (span_bins / (MAX_GRID as f64 * 6.0))
        .clamp(0.75, 6.0)
        .max(30.0 * span_bins / in_span.max(1.0))
        .min((span_bins / (2.0 * MAX_GRID as f64)).max(0.75));
    let search = margin * (b - a);
    // A floor of 1 % of the strongest peak (the tiny bumps below it would pull the median of
    // [`line_floor`] down and turn weak midlines into lines) — of the second strongest when
    // the strongest is over 4× it (an idle tone holding 90 % of the time is ≈ 100× the rare
    // channels and must not hide them; alone: 0.1 %).
    let range = (a - search, b + search);
    let mut peaks = find_peaks_auto(h, range, sigma, COUNT_PEAK_REL, max_sigma);
    let mut proms: Vec<f64> = peaks.iter().map(|p| p.prominence).collect();
    proms.sort_by(|x, y| y.total_cmp(x));
    let rel = match proms[..] {
        [_] => Some(0.1 * COUNT_PEAK_REL),
        [p0, p1, ..] if p0 > 4.0 * p1 => Some(COUNT_PEAK_REL * p1 / p0),
        _ => None,
    };
    if let Some(rel) = rel {
        peaks = find_peaks_auto(h, range, sigma, rel, max_sigma);
    }
    Ok((peaks, sigma))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Values clustered at `lines` (σ = `w`) with deterministic pseudo-noise.
    fn clusters(lines: &[f64], per: usize, w: f64) -> Vec<f32> {
        let mut rng = 12345u64;
        let mut out = Vec::new();
        for &l in lines {
            for _ in 0..per {
                // Sum of 4 uniforms ≈ Gaussian.
                let mut s = 0.0;
                for _ in 0..4 {
                    rng = rng
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    s += (rng >> 11) as f64 / (1u64 << 53) as f64 - 0.5;
                }
                out.push((l + s * w * 1.73) as f32);
            }
        }
        out
    }

    #[test]
    fn histogram_basics() {
        let h = value_histogram(&[0.0, 0.5, 1.0, 1.0, f32::NAN], None, 4);
        assert_eq!(h.total(), 4.0);
        assert_eq!(h.counts[3], 2.0);
        let r = h.rebin(h.lo, h.hi, 2);
        assert!((r[0] + r[1] - 4.0).abs() < 1e-9);
        let mut g = Histogram::new(0.0, 10.0, 10);
        g.add(2.5, 1.0);
        g.add(-1.0, 1.0);
        assert_eq!(g.total(), 1.0);
        assert!((g.centre(2) - 2.5).abs() < 1e-12);
        assert_eq!(gauss_smooth(&[1.0], 0.0), vec![1.0]);
    }

    #[test]
    fn grid_of_81_from_channels_0_to_80() {
        // 100-channel grid, step 10 Hz; channels 0…80 with 30 % random occupancy (0 and 80 on).
        let mut used = vec![0usize, 80];
        let mut r = 7u64;
        for k in 1..80 {
            r = r.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
            if (r >> 33) % 10 < 3 {
                used.push(k);
            }
        }
        let lines: Vec<f64> = used.iter().map(|&k| 1000.0 + 10.0 * k as f64).collect();
        let x = clusters(&lines, 400, 0.6);
        let c = count_freqs_values(&x, 1001.0, 1799.0).unwrap();
        assert_eq!(c.grid.n, 81, "{:?}", c.grid);
        assert!((c.grid.step - 10.0).abs() < 0.01, "{}", c.grid.step);
        assert_eq!(c.grid.channels.len(), used.len());
        // Manual correction: 41 lines do not fit, 161 fit too (a finer grid).
        let g41 = evaluate_grid(&c.peaks, c.markers.0, c.markers.1, 41, c.tolerance);
        assert!(g41.mass_fit < 0.97);
        let g161 = evaluate_grid(&c.peaks, c.markers.0, c.markers.1, 161, c.tolerance);
        assert!(g161.mass_fit > 0.99);
    }

    /// D-32: needle-thin spikes between two wide FSK-2 lines (the flat runs of a declicked
    /// discriminator) neither block the snapping of markers a fraction of a line width off
    /// nor count as channels; with `min_grid` 2 the answer is the two levels and the shift.
    #[test]
    fn spikes_do_not_block_snapping_fsk2_levels() {
        let mut x = clusters(&[1000.0, 1170.0], 3000, 2.5);
        for l in [1003.0, 1012.0, 1158.0, 1166.0] {
            x.extend(clusters(&[l], 25, 0.01));
        }
        // Marker 1 0.4 off its line (inside the spikes' snap limit before), marker 2 5 off.
        let e = count_freqs_values(&x, 1000.4, 1175.0).unwrap_err();
        assert_eq!(e, CountFreqsError::TooFew(2), "{e}");
        let c = count_freqs_values_min(&x, 1000.4, 1175.0, 2).unwrap();
        assert_eq!(c.grid.n, 2, "{c:?}");
        assert!((c.grid.step - 170.0).abs() < 1.5, "{c:?}");
        assert!((c.markers.0 - 1000.0).abs() < 1.0, "{c:?}");
        assert!((c.markers.1 - 1170.0).abs() < 1.0, "{c:?}");
        // A marker far off a line still fails, naming the nearest line.
        let e = count_freqs_values_min(&x, 1000.4, 1140.0, 2).unwrap_err();
        assert!(
            matches!(
                e,
                CountFreqsError::NotOnLine { marker: 2, .. } | CountFreqsError::NoLines
            ),
            "{e:?}"
        );
        let c = fsk2_levels(&x, 1000.4, 1175.0).expect("FSK-2");
        assert!((c.grid.step - 170.0).abs() < 1.5, "{c:?}");
    }

    /// D-32: markers on two neighbouring lines of a 4-FSK are no FSK-2 (the outer lines are
    /// as strong), alone the same two lines are.
    #[test]
    fn fsk2_levels_reject_an_inner_pair() {
        let four = clusters(&[1000.0, 1200.0, 1400.0, 1600.0], 2000, 3.0);
        assert!(fsk2_levels(&four, 1000.0, 1200.0).is_none());
        assert!(fsk2_levels(&four, 1200.0, 1400.0).is_none());
        let two = clusters(&[1000.0, 1200.0], 2000, 3.0);
        let c = fsk2_levels(&two, 1002.0, 1198.0).expect("FSK-2");
        assert!((c.grid.step - 200.0).abs() < 1.0, "{c:?}");
        // A weak outer bump (a few % of a level) does not veto it.
        let mut x = two.clone();
        x.extend(clusters(&[1500.0], 40, 3.0));
        assert!(fsk2_levels(&x, 1000.0, 1200.0).is_some());
    }

    #[test]
    fn errors() {
        let x = clusters(&[100.0, 200.0, 300.0], 300, 1.0);
        assert_eq!(
            count_freqs_values(&x, 100.0, 100.0).unwrap_err(),
            CountFreqsError::MarkersTooClose
        );
        let e = count_freqs_values(&x, 100.0, 250.0).unwrap_err();
        assert!(
            matches!(e, CountFreqsError::NotOnLine { marker: 2, value, nearest: Some(l) }
                if value == 250.0 && ((l - 200.0).abs() < 1.0 || (l - 300.0).abs() < 1.0)),
            "{e:?}"
        );
        assert!(e.to_string().contains("marker 2 (250.00)"), "{e}");
        assert!(e.to_string().contains("nearest line"), "{e}");
        // One line only: no grid at all.
        let one = clusters(&[100.0], 900, 1.0);
        assert_eq!(
            count_freqs_values(&one, 90.0, 300.0).unwrap_err(),
            CountFreqsError::NoLines
        );
        assert_eq!(
            count_freqs_values(&x, 100.0, 300.0).unwrap_err(),
            CountFreqsError::TooFew(3)
        );
        // Irregular lines.
        let y = clusters(
            &[
                100.0, 117.3, 300.0, 251.17, 132.9, 207.77, 161.03, 283.61, 229.4,
            ],
            300,
            0.05,
        );
        assert_eq!(
            count_freqs_values(&y, 100.0, 300.0).unwrap_err(),
            CountFreqsError::TooMany
        );
        assert!(
            CountFreqsError::TooFew(3)
                .to_string()
                .contains("fewer than 4")
        );
    }

    #[test]
    fn mfsk_sizes() {
        for n in [8usize, 16, 32] {
            let lines: Vec<f64> = (0..n)
                .map(|k| -500.0 + 1000.0 * k as f64 / (n - 1) as f64)
                .collect();
            let x = clusters(&lines, 500, 0.02 * 1000.0 / n as f64);
            let c = count_freqs_values(&x, -500.0, 500.0);
            assert_eq!(c.as_ref().map(|c| c.grid.n), Ok(n));
        }
    }
}
