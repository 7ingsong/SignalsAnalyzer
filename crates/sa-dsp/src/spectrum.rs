//! Averaged power spectrum of high resolution (SP-1, SP-2): Welch's method with a choice of
//! window, segment length up to [`MAX_SEGMENT`] (2²⁰), zero-padding, overlap, and mean or
//! max-hold averaging; plus a peak list with interpolated frequency and level.
//!
//! # Level calibration
//! Levels are in dB relative to full scale **for a tone**: a real sine of amplitude `A` (or a
//! complex exponential of magnitude `A`) exactly on a bin centre reads `20·log10(A)` dB, i.e.
//! a full-scale sine reads 0 dB, whatever the window or FFT size (between bins the window's
//! scalloping loss applies; use Flat-top for < 0.02 dB). A DC offset `c` reads `20·log10|c|`.
//!
//! White noise reads `10·log10(2·PSD₁·ENBW)` (real, one-sided density `PSD₁`) or
//! `10·log10(PSD·ENBW)` (complex, two-sided density): the level depends on the resolution
//! (noise bandwidth [`PowerSpectrum::enbw_hz`]); [`PowerSpectrum::density_db`] converts a
//! level to a density in dB/Hz.
//!
//! Real signals give a one-sided spectrum on `[0, sr/2]`, complex ones a two-sided spectrum on
//! `[−sr/2, sr/2)`. Power is accumulated in `f64`; segments are computed in parallel.

use std::sync::Arc;

use rayon::prelude::*;
use realfft::{RealFftPlanner, RealToComplex};
use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};
use sa_core::{Samples, SignalKind};
use serde::{Deserialize, Serialize};

use crate::progress::{Cancelled, Progress};
use crate::window::{Window, WindowKind};

/// Longest segment (window) of the averaged spectrum.
pub const MAX_SEGMENT: usize = 1 << 20;
/// Longest FFT (segment × zero-padding).
pub const MAX_FFT_LEN: usize = 1 << 22;

/// How the segment spectra are combined.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum Averaging {
    /// Mean power (Welch).
    #[default]
    Mean,
    /// Maximum power per bin over all segments.
    MaxHold,
}

impl Averaging {
    /// UI name.
    pub fn name(self) -> &'static str {
        match self {
            Averaging::Mean => "Mean",
            Averaging::MaxHold => "Max-hold",
        }
    }

    /// Parse `mean` / `max` / `max-hold`.
    pub fn parse(s: &str) -> Option<Averaging> {
        match s.trim().to_ascii_lowercase().as_str() {
            "mean" | "avg" | "average" => Some(Averaging::Mean),
            "max" | "maxhold" | "max-hold" | "max_hold" => Some(Averaging::MaxHold),
            _ => None,
        }
    }
}

/// Parameters of [`welch`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WelchParams {
    /// Segment (window) length; a power of two up to [`MAX_SEGMENT`]. Shorter selections use
    /// one segment of their own length.
    pub fft_size: usize,
    /// Zero-padding factor (FFT length = segment × `zero_pad`, a power of two ≥ 1).
    pub zero_pad: usize,
    /// Window function.
    pub window: WindowKind,
    /// Overlap of consecutive segments, fraction in `[0, 0.95]`.
    pub overlap: f64,
    /// Mean or max-hold.
    pub averaging: Averaging,
}

impl Default for WelchParams {
    fn default() -> Self {
        WelchParams {
            fft_size: 16384,
            zero_pad: 1,
            window: WindowKind::BlackmanHarris,
            overlap: 0.5,
            averaging: Averaging::Mean,
        }
    }
}

/// Why a spectrum could not be computed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpectrumError {
    /// Stopped by the user.
    Cancelled,
    /// Bad parameters or an empty selection (message).
    Invalid(String),
}

impl From<Cancelled> for SpectrumError {
    fn from(_: Cancelled) -> Self {
        SpectrumError::Cancelled
    }
}

impl std::fmt::Display for SpectrumError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SpectrumError::Cancelled => f.write_str("cancelled"),
            SpectrumError::Invalid(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for SpectrumError {}

/// A spectral peak of [`PowerSpectrum::peaks`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpectralPeak {
    /// Interpolated frequency in Hz.
    pub freq: f64,
    /// Interpolated level in dB.
    pub level_db: f64,
    /// How far the peak stands out of its surroundings, dB ([`PowerSpectrum::prominence`]).
    pub prominence_db: f64,
    /// Nearest bin.
    pub bin: usize,
}

/// Order of [`PowerSpectrum::peaks_by`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PeakRanking {
    /// By prominence over the local floor (lines first, ripples of broad humps last).
    #[default]
    Prominence,
    /// By absolute level.
    Level,
}

impl PeakRanking {
    /// UI name.
    pub fn name(self) -> &'static str {
        match self {
            PeakRanking::Prominence => "Prominence",
            PeakRanking::Level => "Level",
        }
    }
}

/// Default smallest prominence of a listed peak, dB.
pub const DEFAULT_MIN_PROMINENCE_DB: f64 = 6.0;

/// Median of a slice (copied), `None` if empty.
fn median(v: &[f32]) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    let mut c = v.to_vec();
    let m = c.len() / 2;
    let (_, med, _) = c.select_nth_unstable_by(m, f32::total_cmp);
    Some(f64::from(*med))
}

/// Result of [`welch`].
#[derive(Debug, Clone, PartialEq)]
pub struct PowerSpectrum {
    /// Real (one-sided) or complex (two-sided).
    pub kind: SignalKind,
    /// Sample rate of the analysed signal.
    pub sample_rate: f64,
    /// Segment length used.
    pub seg_len: usize,
    /// FFT length (segment × zero-padding).
    pub fft_len: usize,
    /// Number of averaged segments.
    pub segments: usize,
    /// Averaging mode.
    pub averaging: Averaging,
    /// Frequency of bin 0 (0 for real, −sr/2 for complex).
    pub f0: f64,
    /// Bin spacing `sr / fft_len`.
    pub df: f64,
    /// Level of bin `k` at `f0 + k·df`, dB (see the module docs).
    pub db: Vec<f32>,
    /// Equivalent noise bandwidth of one bin, Hz (`sr·Σw²/(Σw)²`).
    pub enbw_hz: f64,
}

impl PowerSpectrum {
    /// Frequency of bin `k`.
    pub fn freq(&self, k: usize) -> f64 {
        self.f0 + k as f64 * self.df
    }

    /// Fractional bin of frequency `f`.
    pub fn bin_of(&self, f: f64) -> f64 {
        (f - self.f0) / self.df
    }

    /// Level at the nearest bin to `f`, if inside the spectrum.
    pub fn level_at(&self, f: f64) -> Option<f32> {
        let k = self.bin_of(f).round();
        (k >= 0.0 && (k as usize) < self.db.len()).then(|| self.db[k as usize])
    }

    /// Noise density (dB re FS²/Hz: power per Hz, one-sided for real, two-sided for complex)
    /// that reads `level_db` in this spectrum.
    pub fn density_db(&self, level_db: f64) -> f64 {
        let k = match self.kind {
            SignalKind::Real => 2.0,
            SignalKind::Complex => 1.0,
        };
        level_db - 10.0 * (k * self.enbw_hz).log10()
    }

    /// Zero-padding factor of this spectrum (FFT bins per segment bin).
    fn pad(&self) -> usize {
        (self.fft_len / self.seg_len.max(1)).max(1)
    }

    /// Prominence of bin `k`, dB: its level minus the *higher* of the medians of the 32
    /// segment bins on each side, outside the main lobe (±4 segment bins). The median of a
    /// window is the local noise floor (insensitive to other lines); taking the higher side
    /// makes ripples on a broad hump and its edges count as not prominent, while a narrow
    /// line on a flat floor stands out by its SNR (+1.6 dB, the mean-to-median ratio of
    /// noise power).
    pub fn prominence(&self, k: usize) -> f64 {
        let n = self.db.len();
        if k >= n {
            return f64::NEG_INFINITY;
        }
        let zp = self.pad();
        let guard = 4 * zp;
        let w = 32 * zp;
        let left = if k > guard {
            let b = k - guard;
            median(&self.db[b.saturating_sub(w)..b])
        } else {
            None
        };
        let right = if k + guard + 1 < n {
            let a = k + guard + 1;
            median(&self.db[a..(a + w).min(n)])
        } else {
            None
        };
        let floor = match (left, right) {
            (Some(a), Some(b)) => a.max(b),
            (Some(a), None) | (None, Some(a)) => a,
            (None, None) => return 0.0,
        };
        f64::from(self.db[k]) - floor
    }

    /// Largest [`PowerSpectrum::prominence`] within `±w` bins of frequency `f`.
    pub fn prominence_near(&self, f: f64, w: usize) -> f64 {
        let k = self.bin_of(f).round();
        if !k.is_finite() || k < -(w as f64) || k >= (self.db.len() + w) as f64 {
            return f64::NEG_INFINITY;
        }
        let k = k as isize;
        (k - w as isize..=k + w as isize)
            .filter(|&i| i >= 0 && (i as usize) < self.db.len())
            .map(|i| self.prominence(i as usize))
            .fold(f64::NEG_INFINITY, f64::max)
    }

    /// Up to `n` peaks inside `band` (Hz; `None` → all) ranked by prominence, with at least
    /// [`DEFAULT_MIN_PROMINENCE_DB`] (see [`PowerSpectrum::peaks_by`]).
    pub fn peaks(
        &self,
        n: usize,
        band: Option<(f64, f64)>,
        min_sep_hz: Option<f64>,
    ) -> Vec<SpectralPeak> {
        self.peaks_by(
            n,
            band,
            min_sep_hz,
            PeakRanking::Prominence,
            DEFAULT_MIN_PROMINENCE_DB,
        )
    }

    /// Up to `n` local maxima inside `band` (Hz; `None` → all) with a prominence of at least
    /// `min_prominence_db` (use `f64::NEG_INFINITY` for all), best first by `ranking`, at least
    /// `min_sep_hz` apart (default 4 segment bins, `4·sr/seg_len`). Only maxima of their own
    /// main lobe (±4 segment bins) are considered. Frequency and level are refined by
    /// parabolic interpolation of the dB values around the maximum.
    pub fn peaks_by(
        &self,
        n: usize,
        band: Option<(f64, f64)>,
        min_sep_hz: Option<f64>,
        ranking: PeakRanking,
        min_prominence_db: f64,
    ) -> Vec<SpectralPeak> {
        let len = self.db.len();
        if len < 3 || n == 0 {
            return Vec::new();
        }
        let (lo, hi) = band.map_or((f64::NEG_INFINITY, f64::INFINITY), |(a, b)| {
            (a.min(b), a.max(b))
        });
        let sep = min_sep_hz.unwrap_or(4.0 * self.sample_rate / self.seg_len.max(1) as f64);
        let lobe = 4 * self.pad();
        let mut cands: Vec<SpectralPeak> = (1..len - 1)
            .filter(|&k| {
                let f = self.freq(k);
                f >= lo
                    && f <= hi
                    && self.db[k] > self.db[k - 1]
                    && self.db[k] >= self.db[k + 1]
                    && self.db[k.saturating_sub(lobe)..(k + lobe + 1).min(len)]
                        .iter()
                        .all(|&v| v <= self.db[k])
            })
            .filter_map(|k| {
                let prominence_db = self.prominence(k);
                if prominence_db < min_prominence_db {
                    return None;
                }
                let (a, b, c) = (
                    f64::from(self.db[k - 1]),
                    f64::from(self.db[k]),
                    f64::from(self.db[k + 1]),
                );
                let den = a - 2.0 * b + c;
                let p = if den.abs() > 1e-12 {
                    (0.5 * (a - c) / den).clamp(-0.5, 0.5)
                } else {
                    0.0
                };
                Some(SpectralPeak {
                    freq: self.freq(k) + p * self.df,
                    level_db: b - 0.25 * (a - c) * p,
                    prominence_db,
                    bin: k,
                })
            })
            .collect();
        match ranking {
            PeakRanking::Prominence => {
                cands.sort_by(|a, b| b.prominence_db.total_cmp(&a.prominence_db))
            }
            PeakRanking::Level => cands.sort_by(|a, b| b.level_db.total_cmp(&a.level_db)),
        }
        let mut out: Vec<SpectralPeak> = Vec::new();
        for c in cands {
            if out.iter().all(|o| (o.freq - c.freq).abs() >= sep) {
                out.push(c);
                if out.len() == n {
                    break;
                }
            }
        }
        out
    }

    /// The peak list of `sa measure spectrum` (SP-2): [`PowerSpectrum::peaks_by`] without
    /// the junk a reader does not want first —
    /// * bins within [`PowerSpectrum::edge_guard_hz`] of the Nyquist edges (anti-alias filter
    ///   skirts) and, for a real signal, of 0 Hz (DC offset, sub-audio drift) are skipped,
    ///   also inside a given `band` that reaches them — an I/Q signal keeps its 0 Hz line (the
    ///   carrier tuned to the centre, or LO leakage: a line either way);
    /// * with prominence ranking peaks more than [`NUMERIC_NOISE_REL_DB`] below the strongest
    ///   bin of the band (of the whole spectrum without a band) are skipped (numerical noise,
    ///   whatever the record's overall level);
    /// * with level ranking only peaks with a positive prominence count (a bin that is no
    ///   higher than its surroundings is not a line);
    /// * a *sub-peak* of an accepted stronger peak — no dip of at least [`SUB_PEAK_DIP_DB`]
    ///   below the weaker one between them (the ripple on the skirt of a modulated line) — is
    ///   dropped, besides the usual 4-bin separation.
    pub fn clean_peaks(
        &self,
        n: usize,
        band: Option<(f64, f64)>,
        ranking: PeakRanking,
    ) -> Vec<SpectralPeak> {
        let guard = self.edge_guard_hz();
        let nyq = self.sample_rate / 2.0;
        let keep = |f: f64| match self.kind {
            SignalKind::Real => f >= guard && f <= nyq - guard,
            SignalKind::Complex => f.abs() <= nyq - guard,
        };
        let min_prom = match ranking {
            PeakRanking::Prominence => DEFAULT_MIN_PROMINENCE_DB,
            PeakRanking::Level => 0.0,
        };
        // All candidates in their order (the separation pass below is ours).
        let cands = self.peaks_by(usize::MAX, band, Some(0.0), ranking, min_prom);
        let sep = 4.0 * self.sample_rate / self.seg_len.max(1) as f64;
        let mut out: Vec<SpectralPeak> = Vec::new();
        // Prominence ranking: bumps of the numerical noise (far below the strongest bin: the
        // stop band of a filter, the rounding of float samples) are no lines.
        let (b0, b1) = match band {
            Some((a, b)) => (
                self.bin_of(a.min(b)).ceil().max(0.0) as usize,
                (self.bin_of(a.max(b)).floor().max(0.0) as usize).min(self.db.len() - 1),
            ),
            None => (0, self.db.len().saturating_sub(1)),
        };
        let top = self
            .db
            .get(b0..=b1.max(b0))
            .unwrap_or(&[])
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let numeric_floor = f64::from(top) - NUMERIC_NOISE_REL_DB;
        let audible =
            |c: &SpectralPeak| ranking == PeakRanking::Level || c.level_db >= numeric_floor;
        for c in cands.into_iter().filter(|c| keep(c.freq) && audible(c)) {
            let distinct = out.iter().all(|o| {
                if (o.freq - c.freq).abs() < sep {
                    return false;
                }
                let (a, b) = (o.bin.min(c.bin), o.bin.max(c.bin));
                let dip = self.db[a..=b].iter().copied().fold(f32::INFINITY, f32::min);
                f64::from(dip) <= c.level_db.min(o.level_db) - SUB_PEAK_DIP_DB
            });
            if distinct {
                out.push(c);
                if out.len() == n {
                    break;
                }
            }
        }
        out
    }

    /// Width of the edge zones [`PowerSpectrum::clean_peaks`] skips: 2 Hz, at least 4
    /// segment bins.
    pub fn edge_guard_hz(&self) -> f64 {
        (4.0 * self.sample_rate / self.seg_len.max(1) as f64).max(2.0)
    }

    /// Occupied bandwidth (SP-1) inside `band` (Hz; `None` → the whole spectrum without the
    /// [`PowerSpectrum::edge_guard_hz`] zones at 0 Hz and Nyquist): the −3 dB and −10 dB
    /// bandwidths (ITU "x dB": the outermost bins at most x dB below the strongest bin) and
    /// the 99 % power bandwidth (0.5 % of the power below, 0.5 % above). `None` when the band
    /// holds fewer than 3 bins. Accuracy: ± one bin (`df`) at each edge.
    pub fn occupied_bandwidth(&self, band: Option<(f64, f64)>) -> Option<OccupiedBandwidth> {
        let guard = self.edge_guard_hz();
        let nyq = self.sample_rate / 2.0;
        let (lo, hi) = band.map_or(
            match self.kind {
                SignalKind::Real => (guard, nyq - guard),
                SignalKind::Complex => (-nyq, nyq),
            },
            |(a, b)| (a.min(b), a.max(b)),
        );
        let k0 = self.bin_of(lo).ceil().max(0.0) as usize;
        let k1 = (self.bin_of(hi).floor().max(0.0) as usize).min(self.db.len().saturating_sub(1));
        if k1 < k0 + 2 {
            return None;
        }
        let db = &self.db[k0..=k1];
        let (imax, &top) = db.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1))?;
        let xdb = |x: f32| {
            let a = db.iter().position(|&v| v >= top - x).unwrap_or(imax);
            let b = db.iter().rposition(|&v| v >= top - x).unwrap_or(imax);
            (self.freq(k0 + a), self.freq(k0 + b))
        };
        let p: Vec<f64> = db
            .iter()
            .map(|&v| 10f64.powf(f64::from(v) / 10.0))
            .collect();
        let total: f64 = p.iter().sum();
        let mut cum = 0.0;
        let (mut a, mut b) = (0, p.len() - 1);
        let mut found_a = false;
        for (i, v) in p.iter().enumerate() {
            cum += v;
            if !found_a && cum >= 0.005 * total {
                a = i;
                found_a = true;
            }
            if cum >= 0.995 * total {
                b = i;
                break;
            }
        }
        Some(OccupiedBandwidth {
            peak_hz: self.freq(k0 + imax),
            x3_db: xdb(3.0),
            x10_db: xdb(10.0),
            p99: (self.freq(k0 + a), self.freq(k0 + b)),
        })
    }
}

/// A weaker peak is a separate line only when the spectrum between it and a stronger one
/// dips at least this far below it, dB ([`PowerSpectrum::clean_peaks`]).
pub const SUB_PEAK_DIP_DB: f64 = 3.0;

/// [`PowerSpectrum::clean_peaks`] with prominence ranking skips peaks more than this far
/// below the strongest bin, dB (numerical noise: f32 samples are rounded ≈ 150 dB below
/// their level, 24-bit PCM 144 dB below full scale) — relative, so a float record scaled to
/// 1e-7 keeps its lines.
pub const NUMERIC_NOISE_REL_DB: f64 = 140.0;

/// Occupied bandwidth ([`PowerSpectrum::occupied_bandwidth`]): `(low, high)` edges in Hz.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct OccupiedBandwidth {
    /// Frequency of the strongest bin, Hz.
    pub peak_hz: f64,
    /// −3 dB edges.
    pub x3_db: (f64, f64),
    /// −10 dB edges.
    pub x10_db: (f64, f64),
    /// 99 % power edges.
    pub p99: (f64, f64),
}

/// Segment length actually used for a selection of `len` samples.
pub fn segment_len(p: &WelchParams, len: usize) -> usize {
    p.fft_size.clamp(1, MAX_SEGMENT).min(len)
}

/// Check the parameters; the message explains what is wrong.
pub fn check_params(p: &WelchParams) -> Result<(), String> {
    if !p.fft_size.is_power_of_two() || !(16..=MAX_SEGMENT).contains(&p.fft_size) {
        return Err(format!(
            "the FFT size must be a power of two between 16 and {MAX_SEGMENT}"
        ));
    }
    if !p.zero_pad.is_power_of_two() || p.fft_size * p.zero_pad > MAX_FFT_LEN {
        return Err(format!(
            "zero-padding must be a power of two with FFT size × zero-padding ≤ {MAX_FFT_LEN}"
        ));
    }
    if !(p.overlap.is_finite() && (0.0..=0.95).contains(&p.overlap)) {
        return Err("the overlap must be between 0 and 0.95".into());
    }
    Ok(())
}

enum Plan {
    Real(Arc<dyn RealToComplex<f32>>),
    Complex(Arc<dyn Fft<f32>>),
}

/// Averaged power spectrum of the samples `range` (`[start, end)`, clamped) of `x`.
pub fn welch(
    x: &Samples,
    range: (usize, usize),
    sr: f64,
    p: &WelchParams,
    progress: Progress<'_>,
) -> Result<PowerSpectrum, SpectrumError> {
    check_params(p).map_err(SpectrumError::Invalid)?;
    if !(sr.is_finite() && sr > 0.0) {
        return Err(SpectrumError::Invalid("no valid sample rate".into()));
    }
    let n = x.len();
    let (a, b) = (range.0.min(n), range.1.min(n));
    let (a, b) = (a.min(b), a.max(b));
    let len = b - a;
    if len < 2 {
        return Err(SpectrumError::Invalid("the selection is too short".into()));
    }
    let seg = segment_len(p, len);
    let fft_len = (seg * p.zero_pad).next_power_of_two().max(2);
    let hop = ((seg as f64 * (1.0 - p.overlap)).round() as usize).max(1);
    let count = 1 + (len - seg) / hop;
    let win = Window::new(p.window, seg);
    let w = win.coeffs_f32();
    let s1: f64 = win.coeffs.iter().sum();
    let s2: f64 = win.coeffs.iter().map(|c| c * c).sum();
    let kind = x.kind();
    let bins = match kind {
        SignalKind::Real => fft_len / 2 + 1,
        SignalKind::Complex => fft_len,
    };
    let plan = match kind {
        SignalKind::Real => Plan::Real(RealFftPlanner::<f32>::new().plan_fft_forward(fft_len)),
        SignalKind::Complex => Plan::Complex(FftPlanner::<f32>::new().plan_fft_forward(fft_len)),
    };
    let power_of = |s: usize, buf: &mut Vec<f32>, cbuf: &mut Vec<Complex<f32>>| -> Vec<f32> {
        let start = a + s * hop;
        match (&plan, x) {
            (Plan::Real(fft), Samples::Real(v)) => {
                buf.clear();
                buf.extend(v[start..start + seg].iter().zip(&w).map(|(x, w)| x * w));
                buf.resize(fft_len, 0.0);
                cbuf.resize(bins, Complex::new(0.0, 0.0));
                fft.process(buf, cbuf).expect("buffer sizes match the plan");
                cbuf.iter().map(|c| c.norm_sqr()).collect()
            }
            (Plan::Complex(fft), Samples::Complex(v)) => {
                cbuf.clear();
                cbuf.extend(v[start..start + seg].iter().zip(&w).map(|(x, w)| x * *w));
                cbuf.resize(fft_len, Complex::new(0.0, 0.0));
                fft.process(cbuf);
                cbuf.iter().map(|c| c.norm_sqr()).collect()
            }
            _ => unreachable!("plan matches the signal kind"),
        }
    };
    let mut acc = vec![
        match p.averaging {
            Averaging::Mean => 0.0f64,
            Averaging::MaxHold => f64::NEG_INFINITY,
        };
        bins
    ];
    let batch = rayon::current_num_threads().max(1);
    let mut done = 0usize;
    while done < count {
        if progress(done as f32 / count as f32).is_break() {
            return Err(SpectrumError::Cancelled);
        }
        let end = (done + batch).min(count);
        let parts: Vec<Vec<f32>> = (done..end)
            .into_par_iter()
            .map_init(
                || (Vec::<f32>::new(), Vec::<Complex<f32>>::new()),
                |(buf, cbuf), s| power_of(s, buf, cbuf),
            )
            .collect();
        for part in parts {
            match p.averaging {
                Averaging::Mean => acc.iter_mut().zip(&part).for_each(|(a, &v)| {
                    *a += f64::from(v);
                }),
                Averaging::MaxHold => acc.iter_mut().zip(&part).for_each(|(a, &v)| {
                    *a = a.max(f64::from(v));
                }),
            }
        }
        done = end;
    }
    if progress(1.0).is_break() {
        return Err(SpectrumError::Cancelled);
    }
    let norm = match p.averaging {
        Averaging::Mean => 1.0 / count as f64,
        Averaging::MaxHold => 1.0,
    };
    let scale = match kind {
        SignalKind::Real => 4.0 / (s1 * s1),
        SignalKind::Complex => 1.0 / (s1 * s1),
    };
    let to_db = |v: f64| (10.0 * (v * norm * scale).max(1e-300).log10()).max(-300.0) as f32;
    let (f0, db) = match kind {
        SignalKind::Real => {
            let mut db: Vec<f32> = acc.iter().map(|&v| to_db(v)).collect();
            // DC and Nyquist have no mirror image: a DC offset c reads 20·log10|c|.
            let q = (10.0 * 0.25f64.log10()) as f32;
            db[0] += q;
            if fft_len.is_multiple_of(2) {
                db[bins - 1] += q;
            }
            (0.0, db)
        }
        SignalKind::Complex => {
            // fftshift: bins from −sr/2.
            let h = fft_len / 2;
            let db = (0..fft_len)
                .map(|k| to_db(acc[(k + h) % fft_len]))
                .collect();
            (-sr / 2.0, db)
        }
    };
    Ok(PowerSpectrum {
        kind,
        sample_rate: sr,
        seg_len: seg,
        fft_len,
        segments: count,
        averaging: p.averaging,
        f0,
        df: sr / fft_len as f64,
        db,
        enbw_hz: sr * s2 / (s1 * s1),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::progress::no_progress;

    fn params(fft: usize, w: WindowKind) -> WelchParams {
        WelchParams {
            fft_size: fft,
            window: w,
            ..Default::default()
        }
    }

    /// SP-2 clean peak list: a DC offset (with a sub-audio drift) and the Nyquist edge are
    /// never listed; a tone with a ripple skirt gives one peak, not its sub-peaks; with
    /// level ranking no negative-prominence bin. SP-1: the −3 dB band of a tone is a few
    /// bins, the 99 % band of flat band-limited noise its width.
    #[test]
    fn clean_peaks_and_occupied_bandwidth() {
        let sr = 8000.0;
        let n = 8000 * 8;
        let tone = sa_gen::tone(sr, n, 1000.0, 0.3, 0.0);
        let tone = tone.as_real().unwrap();
        let am = sa_gen::tone(sr, n, 1030.0, 0.01, 0.0);
        let am = am.as_real().unwrap();
        let y: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f32 / sr as f32;
                tone[i] + am[i] + 0.5 + 0.2 * (std::f32::consts::TAU * 0.7 * t).sin()
            })
            .collect();
        let x = Samples::Real(y.into());
        let s = welch(
            &x,
            (0, n),
            sr,
            &params(16384, WindowKind::BlackmanHarris),
            &no_progress,
        )
        .unwrap();
        for r in [PeakRanking::Prominence, PeakRanking::Level] {
            let p = s.clean_peaks(5, None, r);
            assert!(!p.is_empty());
            assert!((p[0].freq - 1000.0).abs() < 0.5, "{r:?}: {p:?}");
            assert!(
                p.iter().all(|q| q.freq >= s.edge_guard_hz()),
                "{r:?}: {p:?}"
            );
            assert!(p.iter().all(|q| q.prominence_db > 0.0), "{r:?}: {p:?}");
            // The weak 1030 Hz tone is a separate line (a deep dip in between).
            assert!(
                p.iter().any(|q| (q.freq - 1030.0).abs() < 0.5),
                "{r:?}: {p:?}"
            );
            // No sub-peak of the 1000 Hz line.
            assert_eq!(
                p.iter().filter(|q| (q.freq - 1000.0).abs() < 20.0).count(),
                1,
                "{r:?}: {p:?}"
            );
        }
        // The plain peak list (without the cleaning) starts at DC.
        let raw = s.peaks_by(3, None, None, PeakRanking::Level, f64::NEG_INFINITY);
        assert!(raw[0].freq < 2.0, "{raw:?}");
        let o = s.occupied_bandwidth(Some((500.0, 1500.0))).unwrap();
        assert!((o.peak_hz - 1000.0).abs() < 0.5, "{o:?}");
        assert!(o.x3_db.1 - o.x3_db.0 < 4.0, "{o:?}");
        // Band-limited flat noise 1000…2000 Hz (sum of tones on a fine grid).
        let tones: Vec<(f64, f64, f64)> = (0..500)
            .map(|k| (1000.0 + 2.0 * k as f64, 0.01, (k * k) as f64 * 0.37))
            .collect();
        let z = sa_gen::multitone(sr, n, &tones);
        let s = welch(
            &z,
            (0, n),
            sr,
            &params(4096, WindowKind::Hann),
            &no_progress,
        )
        .unwrap();
        let o = s.occupied_bandwidth(None).unwrap();
        assert!(
            (o.p99.0 - 1000.0).abs() < 15.0 && (o.p99.1 - 2000.0).abs() < 15.0,
            "{o:?}"
        );
        assert!((o.x10_db.1 - o.x10_db.0 - 1000.0).abs() < 20.0, "{o:?}");
        assert!(s.occupied_bandwidth(Some((100.0, 100.5))).is_none());
    }

    /// A hand-made spectrum: a line at 1000 Hz (`offset` − 20 dB), a weak line at 2000 Hz
    /// 130 dB below it, and bumps of numerical noise 165 dB below it every 100 bins.
    fn synthetic(offset: f32) -> PowerSpectrum {
        let (sr, seg) = (8000.0, 4096);
        let mut db = vec![offset - 200.0; seg / 2 + 1];
        for k in (150..2000).step_by(100) {
            db[k] = offset - 185.0;
        }
        for (k, top) in [(512usize, offset - 20.0), (1024, offset - 150.0)] {
            db[k] = top;
            db[k - 1] = top - 6.0;
            db[k + 1] = top - 6.0;
        }
        PowerSpectrum {
            kind: SignalKind::Real,
            sample_rate: sr,
            seg_len: seg,
            fft_len: seg,
            segments: 1,
            averaging: Averaging::Mean,
            f0: 0.0,
            df: sr / seg as f64,
            db,
            enbw_hz: 1.5 * sr / seg as f64,
        }
    }

    /// Prominence ranking skips the bumps of the numerical noise (more than 140 dB below the
    /// strongest bin) but keeps a weak real line; level ranking lists them all. Relative: a
    /// record 120 dB lower (a float file scaled to 1e-6) gives the same lines.
    #[test]
    fn clean_peaks_skip_numerical_noise() {
        for offset in [0.0f32, -120.0] {
            let s = synthetic(offset);
            let p = s.clean_peaks(10, None, PeakRanking::Prominence);
            let f: Vec<f64> = p.iter().map(|q| q.freq.round()).collect();
            assert_eq!(f, vec![1000.0, 2000.0], "offset {offset}: {p:?}");
            let p = s.clean_peaks(10, None, PeakRanking::Level);
            assert!(p.len() > 2, "offset {offset}: {p:?}");
            // In a band without the strong line the reference is the band's own maximum.
            let p = s.clean_peaks(10, Some((1500.0, 3500.0)), PeakRanking::Prominence);
            assert!(p.iter().any(|q| (q.freq - 2000.0).abs() < 1.0), "{p:?}");
        }
    }

    /// An I/Q signal keeps its 0 Hz line (a carrier at the centre), a real one skips DC.
    #[test]
    fn clean_peaks_keep_iq_dc_line() {
        let sr = 8000.0;
        let n = 8000 * 4;
        let dc = sa_gen::complex_tone(sr, n, 0.0, 0.3);
        let side = sa_gen::complex_tone(sr, n, 700.0, 0.05);
        let z: Vec<Complex<f32>> = dc
            .as_complex()
            .unwrap()
            .iter()
            .zip(side.as_complex().unwrap().iter())
            .map(|(a, b)| a + b)
            .collect();
        let s = welch(
            &Samples::Complex(z.into()),
            (0, n),
            sr,
            &params(8192, WindowKind::BlackmanHarris),
            &no_progress,
        )
        .unwrap();
        let p = s.clean_peaks(2, None, PeakRanking::Level);
        assert!(p[0].freq.abs() < 1.0, "{p:?}");
        assert!(p.iter().any(|q| (q.freq - 700.0).abs() < 1.0), "{p:?}");
    }

    #[test]
    fn tone_on_bin_reads_its_amplitude() {
        let sr = 8192.0;
        for w in WindowKind::ALL {
            let x = sa_gen::tone(sr, 65536, 1024.0, 1.0, 0.2);
            let s = welch(&x, (0, 65536), sr, &params(4096, w), &no_progress).unwrap();
            assert_eq!(s.db.len(), 2049);
            let l = s.level_at(1024.0).unwrap();
            assert!(l.abs() < 0.01, "{w:?}: {l}");
            let c = sa_gen::complex_tone(sr, 16384, -2048.0, 0.5);
            let s = welch(&c, (0, 16384), sr, &params(1024, w), &no_progress).unwrap();
            assert_eq!(s.db.len(), 1024);
            assert_eq!(s.f0, -4096.0);
            let l = s.level_at(-2048.0).unwrap();
            assert!((l - 20.0 * 0.5f32.log10()).abs() < 0.01, "{w:?}: {l}");
        }
    }

    #[test]
    fn dc_and_zero_padding() {
        let x: Samples = vec![0.25f32; 4096].into();
        let mut p = params(1024, WindowKind::Hann);
        p.zero_pad = 4;
        let s = welch(&x, (0, 4096), 1000.0, &p, &no_progress).unwrap();
        assert_eq!(s.fft_len, 4096);
        assert!(
            (s.db[0] - 20.0 * 0.25f32.log10()).abs() < 1e-3,
            "{}",
            s.db[0]
        );
        assert!(
            check_params(&WelchParams {
                fft_size: 1000,
                ..Default::default()
            })
            .is_err()
        );
        assert!(welch(&x, (5, 6), 1000.0, &p, &no_progress).is_err());
    }

    #[test]
    fn peaks_are_interpolated() {
        let sr = 8000.0;
        let x = sa_gen::multitone(sr, 80_000, &[(1234.3, 0.5, 0.0), (2500.7, 0.05, 0.0)]);
        let mut p = params(8192, WindowKind::BlackmanHarris);
        p.zero_pad = 4;
        let s = welch(&x, (0, 80_000), sr, &p, &no_progress).unwrap();
        let pk = s.peaks_by(2, None, None, PeakRanking::Level, DEFAULT_MIN_PROMINENCE_DB);
        assert_eq!(pk.len(), 2);
        assert!((pk[0].freq - 1234.3).abs() < 0.02, "{:?}", pk[0]);
        assert!((pk[1].freq - 2500.7).abs() < 0.02, "{:?}", pk[1]);
        assert!((pk[0].level_db - 20.0 * 0.5f64.log10()).abs() < 0.1);
        let only = s.peaks(5, Some((2000.0, 3000.0)), None);
        assert!((only[0].freq - 2500.7).abs() < 0.02);
    }
}
