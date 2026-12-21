//! K-2 automatic selection: the H band of the strongest signal and the most active stretch of
//! the record, when the user gave no `--f` / `--t` (explicit markers always win).
//!
//! # Time–frequency profile
//! One STFT of the record (Hann, columns of ≈ 50 ms, hop = the column length, at most
//! [`MAX_COLUMNS`] columns: longer records are sampled with a longer hop), in linear power.
//! Its size is bounded by [`MAX_CELLS`] columns × bins whatever the sample rate and length
//! ([`profile_dims`]: a wide-band I/Q record gets a smaller FFT, a long one a longer hop); it
//! is computed in chunks, with progress and cancellation between them.
//!
//! # Band ([`choose_band`])
//! The mean spectrum over the columns of the time range (the V fragment, or the whole record),
//! 3-bin smoothed, in dB. Without the guard zones (0 Hz of a real record, the Nyquist edges):
//! 1. `floor` = 10th percentile of the bins; regions = runs of bins above `floor + 6 dB`.
//!    None → no signal: the whole band is kept.
//! 2. Adjacent regions merge when the gap is at most 5 % of the searched span, or at most 4
//!    times the wider region — but at least twice its width: narrow tones, not two wide signals
//!    side by side — with peaks within 12 dB of each other (the tones of one MFSK, the channels
//!    of a multitone modem; two unrelated signals usually differ in level, are wide, or lie
//!    further apart).
//! 3. The region with the most power above the floor wins.
//! 4. Refinement (up to 3 levels): inside the region the floor is taken again (20th
//!    percentile) and the search repeated; a sub-region that holds at least half of the
//!    region's power above that floor in at most half its width replaces it when the rest of
//!    the region is a flat plateau (80th − 20th percentile within [`PLATEAU_DB`]) at least
//!    12 dB below the sub-region's peak, and steady over time (the std of its power over the
//!    columns within [`PLATEAU_STD_DB`]): a narrow signal in the noise of a receiver's
//!    passband; the sidebands of an AM carrier vary with the modulation.
//! 5. Sidebands: a region on each side of the winner, at the same distance (within 10 %) and
//!    level (within 6 dB), extends it (AM whose audio low cut leaves a gap at the carrier).
//! 6. The band is the region widened by 10 % of its width on each side (at least 2 bins).
//!
//! # Segment ([`choose_segment`])
//! Per column the power in the band. A column is *active* above the dB midpoint of the 10th
//! and 90th percentiles when they are 6 dB apart or more (else every column is). An active
//! column whose strongest 3 bins hold 80 % of the band power is a steady tone (a lead-in
//! carrier, an idle tone) and counts ¼. The window of at most `max_s` seconds with the largest
//! weighted count is taken (the earliest of equals); inactive columns at its edges are trimmed,
//! and tone-only edge columns too when at least half of its active columns are not tone-only
//! (a steady carrier alone is kept whole).

use sa_core::{Samples, Signal, SignalKind};
use sa_dsp::WindowKind;
use sa_dsp::progress::Progress;
use sa_dsp::stft::{Stft, StftParams};
use serde::Serialize;

use crate::ops::OpError;

/// Most STFT columns of the profile.
pub const MAX_COLUMNS: usize = 20_000;
/// Most columns × bins of the profile (one `f32` each: 32 MB).
pub const MAX_CELLS: usize = 8 << 20;
/// The profile's FFT shrinks (not below [`MIN_PROFILE_FFT`]) to keep at least this many
/// columns within [`MAX_CELLS`].
pub const MIN_PROFILE_COLUMNS: usize = 1000;
/// Smallest FFT of the profile.
pub const MIN_PROFILE_FFT: usize = 256;
/// Columns computed per chunk (progress and cancellation between chunks).
const PROFILE_CHUNK: usize = 256;
/// Target column length of the profile, s.
pub const COLUMN_S: f64 = 0.05;
/// A bin belongs to a region this far above the floor, dB.
pub const REGION_DB: f64 = 6.0;
/// A column whose 3 strongest bins hold this share of the band power is a steady tone.
pub const TONAL_SHARE: f64 = 0.8;
/// Weight of a steady-tone column in the segment search.
pub const TONAL_WEIGHT: f64 = 0.25;
/// Spread (80th − 20th percentile) of a flat noise plateau around a refined band, dB.
pub const PLATEAU_DB: f64 = 4.0;
/// Largest std over time of the plateau's power, dB (noise summed over many bins is steady).
pub const PLATEAU_STD_DB: f64 = 1.5;

/// Time–frequency power profile of a record.
#[derive(Debug, Clone)]
pub struct Profile {
    /// Sample rate.
    pub sr: f64,
    /// FFT size of a column.
    pub fft: usize,
    /// Hop between columns, samples.
    pub hop: usize,
    /// Number of bins per column.
    pub bins: usize,
    /// Number of columns.
    pub cols: usize,
    /// Linear power, `lin[c * bins + k]`.
    pub lin: Vec<f32>,
    /// Real or complex record.
    pub kind: SignalKind,
    /// Record length, samples.
    pub len: usize,
}

impl Profile {
    /// Frequency of bin `k`.
    pub fn freq(&self, k: usize) -> f64 {
        match self.kind {
            SignalKind::Real => k as f64 * self.sr / self.fft as f64,
            SignalKind::Complex => (k as f64 - (self.fft / 2) as f64) * self.sr / self.fft as f64,
        }
    }

    /// Bin spacing, Hz.
    pub fn df(&self) -> f64 {
        self.sr / self.fft as f64
    }

    /// Nearest bin of `f` (clamped).
    pub fn bin_of(&self, f: f64) -> usize {
        let k = match self.kind {
            SignalKind::Real => f / self.df(),
            SignalKind::Complex => f / self.df() + (self.fft / 2) as f64,
        };
        (k.round().max(0.0) as usize).min(self.bins.saturating_sub(1))
    }

    /// First sample of column `c`.
    pub fn col_start(&self, c: usize) -> usize {
        c * self.hop
    }

    /// Column of sample `n`.
    pub fn col_of(&self, n: usize) -> usize {
        (n / self.hop.max(1)).min(self.cols.saturating_sub(1))
    }
}

/// Dimensions `(fft, hop, columns)` of the profile of a record of `len` samples: columns of
/// ≈ [`COLUMN_S`], at most [`MAX_COLUMNS`] columns and at most [`MAX_CELLS`] columns × bins
/// (the FFT shrinks first down to [`MIN_PROFILE_FFT`] while there would be fewer than
/// [`MIN_PROFILE_COLUMNS`] columns, then a longer hop samples the record).
pub fn profile_dims(sr: f64, len: usize, kind: SignalKind) -> (usize, usize, usize) {
    let bins = |n: usize| match kind {
        SignalKind::Real => n / 2 + 1,
        SignalKind::Complex => n,
    };
    let mut fft = ((sr * COLUMN_S).max(64.0).log2().round().exp2() as usize).clamp(64, 65536);
    while fft > MIN_PROFILE_FFT
        && bins(fft) * len.div_ceil(fft).clamp(1, MIN_PROFILE_COLUMNS) > MAX_CELLS
    {
        fft /= 2;
    }
    let max_cols = (MAX_CELLS / bins(fft)).clamp(1, MAX_COLUMNS);
    let need = len.div_ceil(fft).max(1);
    let hop = if need > max_cols {
        len.div_ceil(max_cols)
    } else {
        fft
    };
    let params = StftParams {
        avg: 1,
        fft_size: fft,
        hop,
        window: WindowKind::Hann,
    };
    (fft, hop, params.n_columns(len))
}

/// STFT power profile of the whole record (non-finite samples count as 0), computed in
/// chunks of columns (cancellable, with progress) into one bounded buffer.
pub fn profile(sig: &Signal, progress: Progress<'_>) -> Result<Profile, OpError> {
    let sr = sig.info.sample_rate;
    let len = sig.info.len;
    let (fft, hop, _) = profile_dims(sr, len, sig.samples.kind());
    let params = StftParams {
        avg: 1,
        fft_size: fft,
        hop,
        window: WindowKind::Hann,
    };
    let kind = sig.samples.kind();
    let stft = Stft::new(params, kind).map_err(|e| OpError::Invalid(e.to_string()))?;
    // A copy only when there are non-finite samples to zero.
    let cleaned: Option<Samples> = match &sig.samples {
        Samples::Real(v) if v.iter().any(|x| !x.is_finite()) => Some(
            v.iter()
                .map(|x| if x.is_finite() { *x } else { 0.0 })
                .collect::<Vec<f32>>()
                .into(),
        ),
        Samples::Complex(v) if v.iter().any(|x| !(x.re.is_finite() && x.im.is_finite())) => Some(
            v.iter()
                .map(|x| {
                    if x.re.is_finite() && x.im.is_finite() {
                        *x
                    } else {
                        sa_core::Complex32::new(0.0, 0.0)
                    }
                })
                .collect::<Vec<sa_core::Complex32>>()
                .into(),
        ),
        _ => None,
    };
    let src = cleaned.as_ref().unwrap_or(&sig.samples);
    let bins = stft.n_bins();
    let cols = stft.n_columns(len);
    // One buffer of at most MAX_CELLS values: each chunk is computed in dB and turned into
    // linear power in place.
    let mut lin = vec![0.0f32; cols * bins];
    let mut peaks = vec![0.0f32; PROFILE_CHUNK];
    let mut c0 = 0;
    while c0 < cols {
        if progress(c0 as f32 / cols.max(1) as f32).is_break() {
            return Err(OpError::Cancelled);
        }
        let n = PROFILE_CHUNK.min(cols - c0);
        let out = &mut lin[c0 * bins..(c0 + n) * bins];
        stft.compute_pooled(src, c0, 1, out, &mut peaks[..n], &|| false)
            .map_err(|_| OpError::Cancelled)?;
        for d in out.iter_mut() {
            *d = if *d <= -299.0 {
                0.0
            } else {
                10f32.powf(*d / 10.0)
            };
        }
        c0 += n;
    }
    if progress(1.0).is_break() {
        return Err(OpError::Cancelled);
    }
    Ok(Profile {
        sr,
        fft,
        hop,
        bins,
        cols,
        lin,
        kind,
        len,
    })
}

fn percentile(v: &[f64], p: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let mut c = v.to_vec();
    c.sort_by(f64::total_cmp);
    let i = ((p * (c.len() - 1) as f64).round() as usize).min(c.len() - 1);
    c[i]
}

fn db(x: f64) -> f64 {
    10.0 * x.max(1e-300).log10()
}

#[derive(Debug, Clone, Copy)]
struct Region {
    a: usize,
    b: usize,
    peak_db: f64,
    excess: f64,
}

/// Regions of `d` (dB, index offset `k0`) above `thr`, merged (module docs, step 2).
fn regions(d: &[f64], lin: &[f64], k0: usize, thr: f64, floor_lin: f64) -> Vec<Region> {
    let mut out: Vec<Region> = Vec::new();
    let mut i = 0;
    while i < d.len() {
        if d[i] > thr {
            let a = i;
            while i < d.len() && d[i] > thr {
                i += 1;
            }
            let b = i - 1;
            let peak_db = d[a..=b].iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let excess = lin[a..=b].iter().map(|&x| (x - floor_lin).max(0.0)).sum();
            out.push(Region {
                a: a + k0,
                b: b + k0,
                peak_db,
                excess,
            });
        } else {
            i += 1;
        }
    }
    let span = d.len().max(1) as f64;
    let mut merged = true;
    while merged && out.len() > 1 {
        merged = false;
        for j in 0..out.len() - 1 {
            let (r1, r2) = (out[j], out[j + 1]);
            let gap = (r2.a - r1.b) as f64;
            let w = ((r1.b - r1.a + 1).max(r2.b - r2.a + 1)) as f64;
            if gap <= (0.05 * span).max(2.0)
                || (gap <= 4.0 * w && 2.0 * w <= gap && (r1.peak_db - r2.peak_db).abs() <= 12.0)
            {
                let (a, b) = (r1.a, r2.b);
                let excess = lin[a - k0..=b - k0]
                    .iter()
                    .map(|&x| (x - floor_lin).max(0.0))
                    .sum();
                out[j] = Region {
                    a,
                    b,
                    peak_db: r1.peak_db.max(r2.peak_db),
                    excess,
                };
                out.remove(j + 1);
                merged = true;
                break;
            }
        }
    }
    out
}

/// Bins `[k0, k1]` searched for a band (without the guard zones).
fn search_bins(p: &Profile) -> (usize, usize) {
    let guard = ((20.0 / p.df()).ceil() as usize).max(2);
    match p.kind {
        SignalKind::Real => (
            guard.min(p.bins - 1),
            p.bins.saturating_sub(1 + guard).max(guard),
        ),
        SignalKind::Complex => (1, p.bins.saturating_sub(2)),
    }
}

/// Mean spectrum (linear) over columns `c0..c1`, 3-bin smoothed.
pub fn mean_spectrum(p: &Profile, c0: usize, c1: usize) -> Vec<f64> {
    let (c0, c1) = (c0.min(p.cols), c1.min(p.cols).max(c0.min(p.cols)));
    let n = (c1 - c0).max(1) as f64;
    let mut m = vec![0.0f64; p.bins];
    for c in c0..c1 {
        for (k, v) in p.lin[c * p.bins..(c + 1) * p.bins].iter().enumerate() {
            m[k] += f64::from(*v);
        }
    }
    let raw: Vec<f64> = m.iter().map(|v| v / n).collect();
    (0..p.bins)
        .map(|k| {
            let a = k.saturating_sub(1);
            let b = (k + 1).min(p.bins - 1);
            raw[a..=b].iter().sum::<f64>() / (b - a + 1) as f64
        })
        .collect()
}

/// The power of the bins of `region` outside `sub` (± `pad`) is steady over the columns
/// `c0..c1` (std of its dB level within [`PLATEAU_STD_DB`]): receiver noise, not the
/// sidebands of a modulated carrier.
fn rest_is_steady(
    p: &Profile,
    c0: usize,
    c1: usize,
    region: (usize, usize),
    sub: (usize, usize),
    pad: usize,
) -> bool {
    let (c0, c1) = (c0.min(p.cols), c1.min(p.cols).max(c0.min(p.cols)));
    let lv: Vec<f64> = (c0..c1)
        .map(|c| {
            let col = &p.lin[c * p.bins..(c + 1) * p.bins];
            db((region.0..=region.1)
                .filter(|&k| k + pad < sub.0 || k > sub.1 + pad)
                .map(|k| f64::from(col[k]))
                .sum())
        })
        .collect();
    if lv.len() < 4 {
        return true;
    }
    let m = lv.iter().sum::<f64>() / lv.len() as f64;
    let sd = (lv.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (lv.len() - 1) as f64).sqrt();
    sd <= PLATEAU_STD_DB
}

/// K-2 band of the strongest signal in columns `c0..c1` (module docs); `None` when nothing
/// stands out of the floor.
pub fn choose_band(p: &Profile, c0: usize, c1: usize) -> Option<(f64, f64)> {
    if p.bins < 8 {
        return None;
    }
    let m = mean_spectrum(p, c0, c1);
    let (k0, k1) = search_bins(p);
    if k1 <= k0 + 4 {
        return None;
    }
    let lin = &m[k0..=k1];
    let d: Vec<f64> = lin.iter().map(|&x| db(x)).collect();
    let top = d.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    // Digital silence (a band-limited record) does not count as the floor.
    let floor = percentile(&d, 0.1).max(top - 120.0);
    let floor_lin = 10f64.powf(floor / 10.0);
    let regs = regions(&d, lin, k0, floor + REGION_DB, floor_lin);
    let mut best = *regs.iter().max_by(|a, b| a.excess.total_cmp(&b.excess))?;
    for _ in 0..3 {
        let width = best.b - best.a + 1;
        if width < 8 {
            break;
        }
        let sub_lin = &m[best.a..=best.b];
        let sub_d: Vec<f64> = sub_lin.iter().map(|&x| db(x)).collect();
        let lf = percentile(&sub_d, 0.2);
        let lf_lin = 10f64.powf(lf / 10.0);
        let total: f64 = sub_lin.iter().map(|&x| (x - lf_lin).max(0.0)).sum();
        let subs = regions(&sub_d, sub_lin, best.a, lf + REGION_DB, lf_lin);
        let Some(s) = subs.iter().max_by(|a, b| a.excess.total_cmp(&b.excess)) else {
            break;
        };
        let sw = s.b - s.a + 1;
        // The rest of the region must be a flat noise plateau well below the sub-region.
        let pad = (sw / 10).max(1);
        let rest: Vec<f64> = (best.a..=best.b)
            .filter(|&k| k + pad < s.a || k > s.b + pad)
            .map(|k| db(m[k]))
            .collect();
        let plateau = rest.len() >= 4
            && percentile(&rest, 0.8) - percentile(&rest, 0.2) <= PLATEAU_DB
            && s.peak_db >= percentile(&rest, 0.5) + 2.0 * REGION_DB
            && rest_is_steady(p, c0, c1, (best.a, best.b), (s.a, s.b), pad);
        if plateau && total > 0.0 && s.excess >= 0.5 * total && 2 * sw <= width {
            best = *s;
        } else {
            break;
        }
    }
    // Sidebands: a region on each side of the winner at the same distance (within 10 %) and
    // level (within 6 dB) belongs to it (AM with the audio's low cut leaving a gap around the
    // carrier).
    let mid = 0.5 * (best.a + best.b) as f64;
    let side = regs.iter().filter(|r| r.b < best.a).find_map(|l| {
        let dl = mid - 0.5 * (l.a + l.b) as f64;
        regs.iter()
            .filter(|r| r.a > best.b)
            .find(|r| {
                let dr = 0.5 * (r.a + r.b) as f64 - mid;
                (dl - dr).abs() <= (0.1 * dl).max(2.0) && (l.peak_db - r.peak_db).abs() <= 6.0
            })
            .map(|r| (l.a, r.b))
    });
    if let Some((a, b)) = side {
        best.a = a;
        best.b = b;
    }
    let width = (best.b - best.a + 1) as f64;
    let margin = (0.1 * width).max(2.0) * p.df() + 0.5 * p.df();
    let (lo, hi) = (p.freq(best.a) - margin, p.freq(best.b) + margin);
    let (min, max) = match p.kind {
        SignalKind::Real => (0.0, p.sr / 2.0),
        SignalKind::Complex => (-p.sr / 2.0, p.sr / 2.0),
    };
    Some((lo.max(min), hi.min(max)))
}

/// Result of [`choose_segment`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Segment {
    /// Samples `[start, end)`.
    pub range: (usize, usize),
    /// Share of the columns of the segment that are active.
    pub active_share: f64,
    /// Leading columns skipped as inactive or tone-only, s.
    pub skipped_lead_s: f64,
}

/// K-2 most active stretch of at most `max_s` seconds in the band (module docs).
pub fn choose_segment(p: &Profile, band: Option<(f64, f64)>, max_s: f64) -> Segment {
    choose_segment_in(p, band, max_s, (0, p.len))
}

/// [`choose_segment`] within the samples `[a, b)` of the record (an explicit V selection
/// longer than `max_s`).
pub fn choose_segment_in(
    p: &Profile,
    band: Option<(f64, f64)>,
    max_s: f64,
    (a, b): (usize, usize),
) -> Segment {
    let ca = p.col_of(a).min(p.cols);
    let cb = (p.col_of(b.saturating_sub(1).max(a)) + 1).clamp(ca + 1, p.cols.max(ca + 1));
    let (k0, k1) = match band {
        Some((lo, hi)) => (p.bin_of(lo), p.bin_of(hi).max(p.bin_of(lo))),
        None => search_bins(p),
    };
    let power: Vec<f64> = (0..p.cols)
        .map(|c| {
            p.lin[c * p.bins + k0..=c * p.bins + k1]
                .iter()
                .map(|&v| f64::from(v))
                .sum()
        })
        .collect();
    let tonal: Vec<bool> = (0..p.cols)
        .map(|c| {
            let col = &p.lin[c * p.bins + k0..=c * p.bins + k1];
            let (i, _) = col
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap_or((0, &0.0));
            let a = i.saturating_sub(1);
            let b = (i + 1).min(col.len() - 1);
            let s: f64 = col[a..=b].iter().map(|&v| f64::from(v)).sum();
            power[c] > 0.0 && s >= TONAL_SHARE * power[c]
        })
        .collect();
    let d: Vec<f64> = power.iter().map(|&x| db(x)).collect();
    let (lo, hi) = (percentile(&d[ca..cb], 0.1), percentile(&d[ca..cb], 0.9));
    let thr = if hi - lo >= 6.0 {
        0.5 * (lo + hi)
    } else {
        f64::NEG_INFINITY
    };
    let w: Vec<f64> = (0..p.cols)
        .map(|c| match (d[c] > thr, tonal[c]) {
            (false, _) => 0.0,
            (true, true) => TONAL_WEIGHT,
            (true, false) => 1.0,
        })
        .collect();
    let col_s = p.hop as f64 / p.sr;
    let n = cb - ca;
    let wc = ((max_s / col_s).floor() as usize).clamp(1, n.max(1));
    let (mut c0, mut c1) = (ca, cb);
    if n > wc {
        let mut sum: f64 = w[ca..ca + wc].iter().sum();
        let (mut best, mut at) = (sum, ca);
        for s in ca + 1..=cb - wc {
            sum += w[s + wc - 1] - w[s - 1];
            if sum > best + 1e-9 {
                best = sum;
                at = s;
            }
        }
        c0 = at;
        c1 = at + wc;
    }
    let lead0 = c0;
    if w[c0..c1].iter().any(|&x| x > 0.0) {
        while c0 < c1 && w[c0] <= 0.0 {
            c0 += 1;
        }
        while c1 > c0 && w[c1 - 1] <= 0.0 {
            c1 -= 1;
        }
    }
    // Tone-only edges (a lead-in carrier) go only when most active columns carry the signal.
    let full = w[c0..c1].iter().filter(|&&x| x >= 1.0).count();
    let active_n = w[c0..c1].iter().filter(|&&x| x > 0.0).count();
    if full > 0 && 2 * full >= active_n {
        while c0 < c1 && w[c0] < 1.0 {
            c0 += 1;
        }
        while c1 > c0 && w[c1 - 1] < 1.0 {
            c1 -= 1;
        }
    }
    let start = p.col_start(c0).max(a).min(p.len);
    // The span of the columns adds one FFT length: never longer than max_s.
    let max_n = (max_s * p.sr).ceil().max(1.0) as usize;
    let end = if c1 >= p.cols {
        p.len
    } else {
        (p.col_start(c1 - 1) + p.fft).min(p.len)
    }
    .min(b.max(start))
    .min(start.saturating_add(max_n));
    let active = w[c0..c1].iter().filter(|&&x| x > 0.0).count();
    Segment {
        range: (start, end.max(start)),
        active_share: active as f64 / (c1 - c0).max(1) as f64,
        skipped_lead_s: (c0 - lead0) as f64 * col_s,
    }
}
