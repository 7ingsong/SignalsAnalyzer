//! Multitone grid (T-25, GitHub #28 and #31): parallel on/off-keyed tones on an orthogonal
//! grid — OFDM without a cyclic prefix, several tones on in every symbol. Not in SA 6.2.6.7;
//! AOF ([`crate::fsk::aof`]) assumes one tone per symbol, pseudo-OFDM
//! ([`crate::ofdm::pseudo_ofdm`]) needs gaps between the tones and Find CT a cyclic prefix.
//!
//! # Model
//! Symbols of length `T`; in symbol `k` some of the grid positions `f_m = f_g + m/T` carry a
//! tone (on) and the others are silent (off). The frame of exactly one symbol then has its
//! whole energy on the FFT bins of length `T` (orthogonal grid): the per-symbol spectrum is as
//! *concentrated* as it can be.
//!
//! # Steps
//! 1. **Band.** The H band, or the occupied band of the averaged spectrum (bins above the
//!    midpoint in dB between the floor and the level but at most [`AUTO_BAND_DB`] under the
//!    level, widened by 1 % and 4 bins, at least 32 bins wide; the whole band when the spectrum is flat within
//!    6 dB). The level is the 98th percentile of the spectrum, or the 90th of the bins above
//!    the midpoint between the floor and the peak when higher, so a band of a few bins (a
//!    6 kHz grid at 1 MHz) is not lost. It is mixed to 0 Hz, low-pass filtered (Kaiser, 60 dB; for a real input also
//!    against the negative-frequency image) and resampled (fractional step) to 2 × its
//!    width, so a symbol is `L ≈ 2·N` baseband samples whatever the input rate. At most [`MAX_BASEBAND`] baseband samples are analysed.
//! 2. **Score** of a frame over the `M` FFT bins of the band (`P` = bin power): the sum of
//!    the *concentration* `M·ΣP²/(2·(ΣP)²)` (sparse spectra: `M/(2K)` for `K` equal tones on
//!    bins) and the *null depth* `(ln mean P − mean ln P)/γ` (−ln of the spectral flatness,
//!    `γ` Euler's constant, powers floored 70 dB below the mean: dense spectra, where a
//!    few deep nulls between the tones are the only sign of alignment), minus 1. Both terms
//!    are ≈ 1 on white noise, so the score is ≈ 1 there; `E = S − 1` is the excess.
//! 3. **Coarse T search.** Every integer window `L` (baseband samples) from `T_min` to `T_max`
//!    (default 2…200 ms, or a Br range) with at most [`MAX_POSITIONS`] bins in the band: frames
//!    of length `L` every `L/6` over [`COARSE_SYMBOLS`] windows; in each window of `L` samples
//!    the best-aligned frame counts (robust to the drift of an integer `L` against a
//!    fractional `T`); two grid hypotheses (tones on the bins, or half a bin off). `E(L)` is
//!    the mean over the windows. Integer steps keep the grid mismatch at the band edge below
//!    ¼ bin at the baseband rate. The best `L` and the local peaks of `E` within
//!    [`RUNNER_UP`] of it (at most 8) get a **rough fit** with exactly framed symbols (as in
//!    step 5): for `T` every ¼ sample within ±1.5 samples the best start on 4 symbols, then
//!    `T` and the start refined on 16; the best fitted `T` (mean score) is `L₁`.
//! 4. **Multiples and submultiples.** A window of `k·T` also gives a grid (spacing
//!    `1/(kT)`) and often scores higher than `T` (more bins, persistent tones on bins); steady
//!    tones score more the longer the window. The frames of `L₁` (24 symbols, framed as
//!    fitted) are checked for sub-grids: `L₁/k` (`k ≤` [`MAX_SUBMULTIPLE`]) is a candidate when the largest share
//!    of `ΣP²` on one residue class of the bin index modulo `k` exceeds `1/k` by
//!    [`SUBGRID_EXCESS`] and by three standard deviations of a random share over the
//!    effective number of peaks (few tones make chance sub-grids). `L₁` and the candidates
//!    then compete, each framed exactly from its own best start, on how *two-level* their
//!    frames are: the fraction of bins
//!    4…15 dB below the frame maximum, ≈ 0 for frames of exactly one symbol and larger for
//!    frames spanning several symbols (partial tones, leakage). The **shortest T whose
//!    fraction is within 1.5× (+0.001) of the best longer one wins** — the shortest T that
//!    explains the data. Ambiguity left: tones only every 2nd position with symbols of `T`
//!    look like `T/2` with repeated symbol pairs; the report warns when symbols repeat in
//!    pairs.
//! 5. **Fine T, start and grid offset** (non-integer `T`): frames are interpolated
//!    (16-tap Kaiser-windowed sinc) to `L` points spanning exactly `T` from `o + j·T`, so the
//!    bins sit exactly at `m/T`; the mean score over symbols is maximised over the start of
//!    the centre symbol and `T` (grid + golden section) from the result of steps 3–4 on 16
//!    (`T` ± 0.3 samples), 64, 256 and then all (≤ [`MAX_FINE_SYMBOLS`], evenly spread)
//!    symbols, each stage narrowing the `T` window to `±T/(2n)` (at most ±0.3 samples) and
//!    keeping `T` within the range searched. The fractional grid offset `φ` (tones at bins
//!    `m + φ`) is fitted the same way. Targets: Br within 1e-4 relative on ≥ 200 clean
//!    symbols; the grid offset (`f_g` modulo the spacing) within 0.5 % of the spacing
//!    (≤ 0.44 % over the golden sweep at 20…40 dB) — the error of the spacing times the
//!    number of spacings from 0 Hz adds to it (the offset is the absolute tone frequency
//!    modulo the spacing).
//! 6. **Activation matrix.** Level of every grid position of the band in every symbol
//!    (≤ the `max_symbols` and [`MAX_CELLS`] caps). On/off per symbol: half-way in dB between
//!    the noise floor (the low cluster of a two-level k-means over all cells) and the
//!    symbol's strongest tone; a symbol whose strongest tone is below the global midpoint
//!    (floor + high cluster)/2 or less than [`MIN_ON_DB`] above the floor has no tone on;
//!    a tone more than [`ON_SPAN_DB`] below the symbol's strongest is off, and so is a
//!    position on in fewer than [`RARE_POSITION`] × the median position's symbols.
//! 7. **Statistics and quality.** N = positions ever on; tones per symbol (histogram,
//!    min / median / max / mean, a constant K → "K-of-N"); the tone histogram (how often each
//!    position is on, AOF-style, #31); contrast (median on − median off, dB); ambiguous cells
//!    (within 3 dB of their threshold); the boundary gain `E(aligned)/E(half a symbol off)`.
//!    A matrix of one level (the two k-means clusters within 3 dB: every position on) has
//!    no floor; its cells within [`ON_SPAN_DB`] of the symbol's strongest are on.
//! 8. **All tones on / steady tones.** When steps 3–7 find no grid (or steady tones),
//!    phase-keyed carriers on every position (OFDM without a CP, CP-OFDM, MT-63-like) have
//!    no gaps for the concentration. Their sign: framed exactly, every position keeps its
//!    power from symbol to symbol. The *stability* `Σ(mean P)²/Σ mean(P²)` over the band
//!    bins (1: constant, ≈ ½: noise) is maximised over T (steps of 1/64 over the range, 8
//!    symbols, 8 starts, grid offset 0 or ½ bin; the 3 best refined on 32 symbols). At least
//!    [`ALL_ON_STABILITY`] aligned and [`ALL_ON_GAIN`] more than half a symbol off with
//!    ≥ [`ALL_ON_POSITIONS`] positions: all tones on (the matrix of that T); as stable half a
//!    symbol off: steady tones (a contiguous comb of steady tones has no off cells).
//! # Verdict
//! [`Verdict::Silence`]; [`Verdict::NoGrid`] (noise-like: fewer than [`MIN_SYMBOLS`]
//! symbols, excess < 0.5 or contrast < 8 dB); [`Verdict::SteadyTones`] (boundary gain < 1.3:
//! no symbol keying — checked before the contrast — or step 8); [`Verdict::SingleTone`]
//! (≥ 90 % of the symbols carry exactly one tone: MFSK, use AOF); [`Verdict::AllTonesOn`]
//! (every position on in ≥ 90 % of the symbols, or step 8: phase/amplitude-keyed carriers
//! such as CP-OFDM or MT-63 — Find CT / pseudo-OFDM); otherwise [`Verdict::Grid`]. Only a grid with
//! confidence ≥ [`CONFIDENT`] is *confident*; the confidence is the smallest of the contrast,
//! boundary, ambiguity and length factors (K-4: never confident for a guess).

use std::f64::consts::{EULER_GAMMA, TAU};
use std::sync::Arc;

use rayon::prelude::*;
use rustfft::{Fft, FftPlanner};
use sa_core::{Complex32, Samples, Selection, Signal};
use sa_dsp::progress::{Progress, stage};
use sa_dsp::spectrum::{Averaging, WelchParams, welch};
use serde::{Deserialize, Serialize};

use crate::OpError;
use crate::ofdm::Tracker;

/// Floor added to every bin power in the score, relative to the mean (−70 dB).
const FLATNESS_FLOOR: f64 = 1e-7;

/// Default shortest symbol searched, s.
pub const DEFAULT_T_MIN_S: f64 = 0.002;
/// Default longest symbol searched, s.
pub const DEFAULT_T_MAX_S: f64 = 0.2;
/// Default cap of the activation matrix, symbols.
pub const DEFAULT_MAX_SYMBOLS: usize = 20_000;
/// Most FFT bins inside the band a window may have (bounds the longest window searched).
pub const MAX_POSITIONS: usize = 1024;
/// Most baseband samples analysed (the start of a longer selection is used).
pub const MAX_BASEBAND: usize = 1 << 22;
/// Most cells (symbols × positions) of the activation matrix.
pub const MAX_CELLS: usize = 1 << 23;
/// Windows per candidate of the coarse search.
pub const COARSE_SYMBOLS: usize = 24;
/// Frames per window of the coarse search (the best-aligned frame is at most
/// `L/(2·COARSE_HOPS)` off a symbol boundary).
pub const COARSE_HOPS: usize = 6;
/// The automatic band: bins at most this far under the level of the spectrum, dB.
pub const AUTO_BAND_DB: f64 = 12.0;
/// Baseband rate over the band width: the band lies within ±¼ of the rate, where the frame
/// interpolator is accurate.
const BASEBAND_OVERSAMPLE: f64 = 2.0;
/// Cells whose two level clusters are closer than this (dB) are one level (no floor seen).
const UNIFORM_DB: f64 = 3.0;
/// Warn when the cells switched off by [`ON_SPAN_DB`] are at least 1/this of the on cells.
const SPAN_OFF_WARN: usize = 20;
/// A fitted T this close to the bounds of the range searched (baseband samples) is
/// reported as at the edge.
const EDGE_SAMPLES: f64 = 0.5;
/// Fewest symbols analysed.
pub const MIN_SYMBOLS: usize = 8;
/// Most symbols of one fine-search evaluation.
pub const MAX_FINE_SYMBOLS: usize = 256;
/// Submultiple candidates of the T search (module docs, step 4): share of the peak power on
/// one residue class of the bins modulo k above the `1/k` of tones on every bin.
pub const SUBGRID_EXCESS: f64 = 0.1;
/// Largest k of the submultiples `L₁/k` tried.
pub const MAX_SUBMULTIPLE: usize = 64;
/// Band of "intermediate" bin powers relative to the frame maximum (−15 … −4 dB).
const TWO_LEVEL_LOW: f64 = 0.031_622_776;
const TWO_LEVEL_HIGH: f64 = 0.398_107_17;
/// A shorter submultiple candidate wins when its intermediate fraction is at most
/// `best · TWO_LEVEL_TIE_RATIO + TWO_LEVEL_TIE` (best of the longer ones so far).
const TWO_LEVEL_TIE_RATIO: f64 = 1.5;
const TWO_LEVEL_TIE: f64 = 0.001;
/// Coarse peaks within this ratio of the best score compete on a rough fit (module docs,
/// step 3).
const RUNNER_UP: f64 = 0.7;
/// Most coarse peaks of the rough fit.
const MAX_RUNNERS_UP: usize = 8;
/// A symbol's strongest tone must be this far above the noise floor to count, dB.
pub const MIN_ON_DB: f64 = 8.0;
/// A tone this far below the symbol's strongest is off whatever the floor (leakage of
/// off-grid images near 0 Hz, sidelobes at high SNR), dB.
pub const ON_SPAN_DB: f64 = 14.0;
/// A position on in fewer symbols than this fraction of the median position's count is
/// leakage, not a tone.
pub const RARE_POSITION: f64 = 0.2;
/// Confidence from which a grid is reported as confident.
pub const CONFIDENT: f64 = 0.6;

/// Parameters of [`multitone`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MultitoneParams {
    /// Shortest symbol length searched, s.
    pub t_min_s: f64,
    /// Longest symbol length searched, s.
    pub t_max_s: f64,
    /// Most symbols of the activation matrix.
    pub max_symbols: usize,
}

impl Default for MultitoneParams {
    fn default() -> Self {
        MultitoneParams {
            t_min_s: DEFAULT_T_MIN_S,
            t_max_s: DEFAULT_T_MAX_S,
            max_symbols: DEFAULT_MAX_SYMBOLS,
        }
    }
}

impl MultitoneParams {
    /// The search range from a Br range, Bd (`T = 1/Br`).
    pub fn with_br(mut self, br_min: f64, br_max: f64) -> Self {
        self.t_min_s = 1.0 / br_max;
        self.t_max_s = 1.0 / br_min;
        self
    }
}

/// What the tool sees.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    /// On/off-keyed tones on an orthogonal grid.
    Grid,
    /// One tone per symbol: MFSK (AOF / Count freqs apply).
    SingleTone,
    /// Every position on in (almost) every symbol: carriers keyed in phase / amplitude
    /// (CP-OFDM, MT-63), not on/off.
    AllTonesOn,
    /// Tones without symbol keying.
    SteadyTones,
    /// No tone grid: noise or a noise-like signal.
    NoGrid,
    /// No signal.
    Silence,
}

impl Verdict {
    /// Short label.
    pub fn label(self) -> &'static str {
        match self {
            Verdict::Grid => "Parallel multitone grid",
            Verdict::SingleTone => "One tone per symbol (MFSK)",
            Verdict::AllTonesOn => "All tones on in every symbol",
            Verdict::SteadyTones => "Steady tones, no symbol keying",
            Verdict::NoGrid => "No tone grid (noise-like)",
            Verdict::Silence => "Silence",
        }
    }

    /// What to do next.
    pub fn hint(self) -> &'static str {
        match self {
            Verdict::Grid => {
                "on/off-keyed tones on an orthogonal grid (OFDM without a cyclic prefix)"
            }
            Verdict::SingleTone => "use AOF / Count freqs and the MFSK demodulator",
            Verdict::AllTonesOn => {
                "carriers keyed in phase or amplitude: try Find CT (cyclic prefix) or pseudo-OFDM"
            }
            Verdict::SteadyTones => "no symbol structure: Measurement of Freq on the lines",
            Verdict::NoGrid => "no concentration on a tone grid: check the band and the selection",
            Verdict::Silence => "the selection has no signal",
        }
    }
}

/// Result of [`multitone`]. Frequencies are absolute (Hz), times in document samples.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MultitoneResult {
    /// What the tool sees.
    pub verdict: Verdict,
    /// A confident multitone grid (verdict `Grid` and confidence ≥ [`CONFIDENT`]).
    pub confident: bool,
    /// Confidence of the grid, 0…1 (module docs).
    pub confidence: f64,
    /// Symbol length T, s.
    pub symbol_len_s: f64,
    /// Symbol length T, document samples (fractional).
    pub symbol_len_samples: f64,
    /// Symbol rate Br = 1/T, Bd.
    pub br: f64,
    /// Grid spacing 1/T, Hz.
    pub spacing_hz: f64,
    /// Grid offset: the tones sit at `grid_offset_hz + j·spacing_hz` (in `[0, spacing)`).
    pub grid_offset_hz: f64,
    /// `grid_offset_hz / spacing_hz`: where the tones sit between the bins of a frame
    /// starting at 0 Hz.
    pub grid_offset_frac: f64,
    /// Start of matrix row 0, document samples (fractional).
    pub first_symbol_sample: f64,
    /// Band analysed, Hz.
    pub band: (f64, f64),
    /// The band came from the averaged spectrum (no H markers).
    pub band_auto: bool,
    /// Selection analysed, document samples.
    pub range: (usize, usize),
    /// Number of grid positions ever on (N).
    pub positions: usize,
    /// Lowest and highest active tone, Hz.
    pub active_band: Option<(f64, f64)>,
    /// Frequencies of the matrix columns (the grid from the lowest to the highest active
    /// position, gaps included), Hz.
    pub tone_freqs: Vec<f64>,
    /// Tone histogram (#31): symbols in which each column is on.
    pub tone_counts: Vec<usize>,
    /// Number of symbols (matrix rows).
    pub symbols: usize,
    /// Level of every cell, dB relative to the median level of the on cells; row-major
    /// `symbols × tone_freqs.len()`.
    #[serde(skip)]
    pub levels_db: Vec<f32>,
    /// On/off of every cell, row-major like `levels_db`.
    #[serde(skip)]
    pub on: Vec<bool>,
    /// Tones on in each symbol.
    #[serde(skip)]
    pub tones_per_symbol: Vec<usize>,
    /// Histogram of the tones per symbol: entry `k` = symbols with `k` tones on.
    pub histogram: Vec<usize>,
    /// Fewest tones on in a symbol.
    pub k_min: usize,
    /// Median tones on per symbol.
    pub k_median: usize,
    /// Most tones on in a symbol.
    pub k_max: usize,
    /// Mean tones on per symbol.
    pub k_mean: f64,
    /// `Some(K)` when ≥ 95 % of the symbols carry exactly K tones (a K-of-N code).
    pub k_constant: Option<usize>,
    /// Median on level minus median off level, dB.
    pub contrast_db: f64,
    /// Fraction of cells within 3 dB of their symbol's threshold.
    pub ambiguous_fraction: f64,
    /// Cells above their symbol's midpoint but more than [`ON_SPAN_DB`] under its strongest
    /// tone, counted as off (many on a fading HF channel: check the matrix).
    pub span_off_cells: usize,
    /// Non-finite samples (NaN, ±Inf) of the selection, analysed as 0.
    pub non_finite: usize,
    /// Excess concentration `E` at the fitted grid (noise ≈ 0).
    pub concentration: f64,
    /// `E` aligned over `E` half a symbol off (no keying ≈ 1).
    pub boundary_gain: f64,
    /// Input samples per baseband sample (fractional).
    pub decimation: f64,
    /// The selection was longer than the analysis caps.
    pub truncated: bool,
    /// Remarks (caps, edges of the search range, weak points).
    pub warnings: Vec<String>,
}

impl MultitoneResult {
    /// Columns of the matrix.
    pub fn columns(&self) -> usize {
        self.tone_freqs.len()
    }

    /// Start of symbol `k`, document samples.
    pub fn symbol_start(&self, k: usize) -> f64 {
        self.first_symbol_sample + k as f64 * self.symbol_len_samples
    }

    /// One-line summary of the verdict.
    pub fn verdict_text(&self) -> String {
        format!(
            "{}{}: {}",
            self.verdict.label(),
            if self.verdict == Verdict::Grid {
                if self.confident {
                    " (confident)"
                } else {
                    " (weak)"
                }
            } else {
                ""
            },
            self.verdict.hint()
        )
    }

    fn empty(verdict: Verdict, band: (f64, f64), band_auto: bool, range: (usize, usize)) -> Self {
        MultitoneResult {
            verdict,
            confident: false,
            confidence: 0.0,
            symbol_len_s: 0.0,
            symbol_len_samples: 0.0,
            br: 0.0,
            spacing_hz: 0.0,
            grid_offset_hz: 0.0,
            grid_offset_frac: 0.0,
            first_symbol_sample: range.0 as f64,
            band,
            band_auto,
            range,
            positions: 0,
            active_band: None,
            tone_freqs: Vec::new(),
            tone_counts: Vec::new(),
            symbols: 0,
            levels_db: Vec::new(),
            on: Vec::new(),
            tones_per_symbol: Vec::new(),
            histogram: Vec::new(),
            k_min: 0,
            k_median: 0,
            k_max: 0,
            k_mean: 0.0,
            k_constant: None,
            contrast_db: 0.0,
            ambiguous_fraction: 0.0,
            span_off_cells: 0,
            non_finite: 0,
            concentration: 0.0,
            boundary_gain: 1.0,
            decimation: 1.0,
            truncated: false,
            warnings: Vec::new(),
        }
    }
}

fn cancelled(_: sa_dsp::Cancelled) -> OpError {
    OpError::Cancelled
}

fn tick(p: Progress<'_>, f: f32) -> Result<(), OpError> {
    if p(f).is_break() {
        Err(OpError::Cancelled)
    } else {
        Ok(())
    }
}

/// T-25 multitone grid analysis of the V × H selection (see the module docs).
pub fn multitone(
    sig: &Signal,
    sel: &Selection,
    p: &MultitoneParams,
    progress: Progress<'_>,
) -> Result<MultitoneResult, OpError> {
    multitone_impl(sig, sel, p, false, progress)
}

/// [`multitone`] with the band of `sel` taken as a limit, not as the band: the occupied band
/// is found as without H markers (module docs, step 1), but only among the frequencies of
/// `sel`'s band (the result is `band_auto`). The classifier (K-6) uses it: its automatic band
/// is the signal's extent at a fixed level under the peak, which at a high SNR takes in the
/// keying sidelobes of a rect / smoothed on/off keying, far wider than the tones — the empty
/// positions there dilute the boundary gain until the grid reads weak (T-25: the confidence
/// must not collapse at a high SNR).
pub fn multitone_within(
    sig: &Signal,
    sel: &Selection,
    p: &MultitoneParams,
    progress: Progress<'_>,
) -> Result<MultitoneResult, OpError> {
    multitone_impl(sig, sel, p, true, progress)
}

fn multitone_impl(
    sig: &Signal,
    sel: &Selection,
    p: &MultitoneParams,
    within: bool,
    progress: Progress<'_>,
) -> Result<MultitoneResult, OpError> {
    let sr = sig.info.sample_rate;
    if !(sr.is_finite() && sr > 0.0) {
        return Err(OpError::Invalid(
            "the signal has no valid sample rate".into(),
        ));
    }
    if !(p.t_min_s.is_finite() && p.t_max_s.is_finite() && p.t_min_s > 0.0)
        || p.t_max_s <= p.t_min_s
    {
        return Err(OpError::Invalid(
            "bad symbol length range (need 0 < T min < T max)".into(),
        ));
    }
    let range = crate::measure::selection_range(sig, sel);
    let h_band = crate::measure::selection_band(sig, sel).map_err(OpError::Invalid)?;
    let full = crate::measure::full_band(sig);
    let min_len = (MIN_SYMBOLS as f64 * p.t_min_s * sr).ceil() as usize;
    if range.1 - range.0 < min_len.max(64) {
        return Err(OpError::Invalid(format!(
            "the selection is too short: at least {MIN_SYMBOLS} symbols of T min ({:.1} ms) \
             are needed",
            p.t_min_s * 1e3
        )));
    }
    // Non-finite samples (NaN, ±Inf) count as 0 everywhere: one NaN would otherwise make
    // every score NaN.
    let non_finite = count_non_finite(&sig.samples, range);
    let silent = match &sig.samples {
        Samples::Real(v) => v[range.0..range.1]
            .iter()
            .all(|&x| x == 0.0 || !x.is_finite()),
        Samples::Complex(v) => v[range.0..range.1]
            .iter()
            .all(|z| !finite(*z) || (z.re == 0.0 && z.im == 0.0)),
    };
    // `within`: the H band only limits the automatic band.
    let (h_band, limit) = if within {
        (None, h_band)
    } else {
        (h_band, None)
    };
    let band_auto = h_band.is_none();
    let mut warnings = Vec::new();
    if non_finite > 0 {
        warnings.push(format!(
            "{non_finite} non-finite sample{} (NaN/Inf) treated as 0",
            if non_finite == 1 { "" } else { "s" }
        ));
    }
    if silent {
        let mut r = MultitoneResult::empty(
            Verdict::Silence,
            h_band.or(limit).unwrap_or(full),
            band_auto,
            range,
        );
        r.non_finite = non_finite;
        r.warnings = warnings;
        return Ok(r);
    }
    let band = match h_band {
        Some(b) => b,
        None => auto_band(
            sig,
            range,
            limit.unwrap_or(full),
            non_finite > 0,
            &stage(progress, 0.0, 0.05),
        )?,
    };
    let bb = baseband(sig, range, band, &stage(progress, 0.05, 0.15))?;
    let truncated = bb.truncated;
    if truncated {
        warnings.push(format!(
            "only the first {:.2} s of the selection are analysed",
            bb.z.len() as f64 / bb.fs
        ));
    }
    let fs = bb.fs;
    // Window range in baseband samples.
    let l_pos = (MAX_POSITIONS as f64 * fs / (2.0 * bb.half_bw)).floor() as usize;
    let l_lo = ((p.t_min_s * fs).floor() as usize).max(4);
    let l_hi = ((p.t_max_s * fs).ceil() as usize)
        .min(bb.z.len() / (MIN_SYMBOLS + 1))
        .min(l_pos.max(4));
    if l_hi < l_lo {
        return Err(OpError::Invalid(
            "the selection is too short for the symbol length range".into(),
        ));
    }
    if ((p.t_max_s * fs).ceil() as usize) > l_hi && l_hi == l_pos {
        warnings.push(format!(
            "longest symbol searched {:.1} ms (at most {MAX_POSITIONS} grid positions in the band)",
            l_hi as f64 / fs * 1e3
        ));
    }
    // Every fitted T stays within the user's range (and the longest window searched).
    let tb0 = (p.t_min_s * fs).max(4.0);
    let tb = (tb0, (p.t_max_s * fs).min(l_hi as f64 + 0.5).max(tb0));
    // Coarse search.
    let tr = Tracker::new(progress, l_hi - l_lo + 1, 0.15, 0.5);
    let coarse: Vec<(f64, bool)> = (l_lo..=l_hi)
        .into_par_iter()
        .map(|l| {
            let r = coarse_score(&bb, l);
            tr.add(1)?;
            Ok(r)
        })
        .collect::<Result<_, sa_dsp::Cancelled>>()
        .map_err(cancelled)?;
    let e = |l: usize| coarse[l - l_lo].0 - 1.0;
    let top = (l_lo..=l_hi)
        .max_by(|&a, &b| e(a).total_cmp(&e(b)))
        .unwrap_or(l_lo);
    // The best window and its close runners-up compete on a rough fit with whole symbols
    // (module docs, step 3): an integer window may favour a wrong length.
    let mut peaks: Vec<usize> = (l_lo..=l_hi)
        .filter(|&l| {
            e(l) >= RUNNER_UP * e(top)
                && (l == l_lo || e(l) >= e(l - 1))
                && (l == l_hi || e(l) >= e(l + 1))
        })
        .collect();
    peaks.sort_by(|&a, &b| e(b).total_cmp(&e(a)));
    let mut picked: Vec<usize> = vec![top];
    for l in peaks {
        if picked.len() < MAX_RUNNERS_UP && picked.iter().all(|&q| q.abs_diff(l) > 2) {
            picked.push(l);
        }
    }
    let rough = picked
        .par_iter()
        .map(|&l| {
            let phi = if coarse[l - l_lo].1 { 0.5 } else { 0.0 };
            let (t, oc, v) = Fitter::new(&bb, l as f64).rough(l as f64, phi, tb);
            (t, oc, phi, v)
        })
        .collect::<Vec<_>>();
    let (l1, oc1, phi1, _) = rough
        .iter()
        .copied()
        .max_by(|a, b| a.3.total_cmp(&b.3))
        .unwrap_or((top as f64, 0.0, 0.0, 0.0));
    tick(progress, 0.55)?;
    // Submultiples (module docs, step 4): L1 and every L1/k whose sub-grid holds clearly
    // more than its share of the peaks compete on how two-level their frames are.
    let f1 = Fitter::new(&bb, l1);
    let frames = f1.spectra(l1, oc1, phi1, &f1.symbols(COARSE_SYMBOLS, l1));
    let n_eff = effective_peaks(&frames);
    let mut cands = vec![(l1, phi1)];
    for k in 2..=MAX_SUBMULTIPLE {
        let c = l1 / k as f64;
        if c < tb.0 {
            break;
        }
        let share = 1.0 / k as f64;
        let excess = SUBGRID_EXCESS.max(3.0 * (share * (1.0 - share) / n_eff).sqrt());
        let (frac, res) = residue_fraction(&frames, k);
        if frac >= share + excess {
            // Tones on bins `res (mod k)` of L1 sit at `(res + φ₁)/k` bins of L1/k.
            cands.push((c, ((res as f64 + phi1) / k as f64).rem_euclid(1.0)));
        }
    }
    let mut t0 = l1;
    let mut phi0 = phi1;
    let mut oc0 = oc1;
    let mut best_bad = f64::INFINITY;
    for &(c, phi) in &cands {
        // Its own symbol boundary near the one of L1 (a long L1 hardly fixes the start).
        let f = Fitter::new(&bb, c);
        let js = f.symbols(8, c);
        let oc = maximize_it(
            &|o| f.objective(c, o, phi, &js),
            oc1 - c / 2.0,
            oc1 + c / 2.0,
            33,
            12,
        )
        .0;
        let bad = intermediate_fraction(&f.spectra(c, oc, phi, &f.symbols(COARSE_SYMBOLS, c)));
        // A shorter T wins ties (cands are in increasing k).
        if bad <= best_bad * TWO_LEVEL_TIE_RATIO + TWO_LEVEL_TIE {
            t0 = c;
            phi0 = phi;
            oc0 = oc;
        }
        best_bad = best_bad.min(bad);
    }
    tick(progress, 0.6)?;
    // Fine search.
    let fit = fine_fit(&bb, (t0, oc0, phi0), tb, progress)?;
    tick(progress, 0.75)?;
    let ctx = ResultCtx {
        band,
        band_auto,
        range,
        truncated,
        non_finite,
        max_symbols: p.max_symbols,
    };
    let mut r = grid_result(&bb, &fit, &ctx, &stage(progress, 0.75, 0.85))?;
    let mut t_fit = fit.t;
    // All positions on and keyed in phase (module docs, step 8): the concentration finds no
    // gaps there; the stability of the per-position power over aligned symbols does.
    if matches!(r.verdict, Verdict::NoGrid | Verdict::SteadyTones)
        && let Some(a) = all_on_search(&bb, tb, &stage(progress, 0.85, 0.95))?
    {
        t_fit = a.fit.t;
        r = grid_result(&bb, &a.fit, &ctx, &stage(progress, 0.95, 1.0))?;
        r.warnings.retain(|w| !w.starts_with("weak grid"));
        r.confidence = 0.0;
        r.confident = false;
        if a.steady {
            // Stable at every start: steady tones (a contiguous comb has no off cells).
            r.verdict = Verdict::SteadyTones;
        } else {
            r.verdict = Verdict::AllTonesOn;
            r.warnings.push(format!(
                "every grid position on, keyed in phase / amplitude: the per-position power \
                 is stable over aligned symbols ({:.2}, half a symbol off {:.2}); the spacing \
                 of a CP-OFDM may differ from 1/T (Find CT, pseudo-OFDM)",
                a.r, a.r_half
            ));
        }
    }
    if t_fit <= tb.0 + EDGE_SAMPLES || t_fit >= tb.1 - EDGE_SAMPLES {
        warnings.push(format!(
            "T {:.3} ms is at the edge of the range searched ({:.3}…{:.3} ms): the symbol \
             length may lie outside it",
            t_fit / fs * 1e3,
            tb.0 / fs * 1e3,
            tb.1 / fs * 1e3
        ));
    }
    r.warnings.extend(warnings);
    hints(&mut r);
    tick(progress, 1.0)?;
    Ok(r)
}

/// A boundary gain above this with the grid half a bin off: maybe a pseudo-OFDM.
pub const PSEUDO_OFDM_GAIN: f64 = 50.0;

/// Remarks on look-alikes (labels only; the verdict and confidence are kept).
fn hints(r: &mut MultitoneResult) {
    // A DBPSK pseudo-OFDM with carrier spacing = Br and a half-sine window is on/off-keyed
    // tones on the grid half a spacing off its carriers: a grid indeed, but read it so.
    if r.verdict == Verdict::Grid
        && (r.grid_offset_frac - 0.5).abs() < 0.05
        && r.boundary_gain >= PSEUDO_OFDM_GAIN
    {
        r.warnings.push(format!(
            "grid offset ½ spacing with a boundary gain of {:.0}: may be a pseudo-OFDM with \
             spacing = Br (DBPSK carriers on the bins between these tones; pseudo-OFDM)",
            r.boundary_gain
        ));
    }
    if r.verdict == Verdict::SteadyTones && (1..=3).contains(&r.positions) {
        r.warnings
            .push("single carrier: use X^N / PhasePlane (PSK) or Measurement of Freq".into());
    }
}

/// What [`grid_result`] needs besides the fit.
struct ResultCtx {
    band: (f64, f64),
    band_auto: bool,
    range: (usize, usize),
    truncated: bool,
    non_finite: usize,
    max_symbols: usize,
}

/// The activation matrix, statistics and verdict of `fit` (module docs, steps 6–7).
fn grid_result(
    bb: &Baseband,
    fit: &Fit,
    ctx: &ResultCtx,
    progress: Progress<'_>,
) -> Result<MultitoneResult, OpError> {
    let (band, band_auto, range) = (ctx.band, ctx.band_auto, ctx.range);
    let t_sec = fit.t / bb.fs;
    let m = matrix(bb, fit, ctx.max_symbols, progress)?;
    let mut cap_warning = None;
    if m.capped {
        cap_warning = Some(format!(
            "the matrix holds the first {} symbols of the selection",
            m.rows
        ));
    }
    let truncated = ctx.truncated;
    let non_finite = ctx.non_finite;
    let dec = bb.dec;
    let spacing = 1.0 / t_sec;
    let mut r = MultitoneResult::empty(Verdict::NoGrid, band, band_auto, range);
    r.symbol_len_s = t_sec;
    r.symbol_len_samples = fit.t * dec;
    r.br = 1.0 / t_sec;
    r.spacing_hz = spacing;
    r.decimation = bb.dec;
    r.truncated = truncated || m.capped;
    r.first_symbol_sample = bb.start as f64 + fit.o * dec;
    r.concentration = fit.e_aligned;
    r.boundary_gain = fit.gain;
    // Grid frequencies of the matrix columns.
    let col_freq = |m_idx: i64| bb.fc + (m_idx as f64 + fit.phi) * spacing;
    let g0 = col_freq(0).rem_euclid(spacing);
    r.grid_offset_hz = g0;
    r.grid_offset_frac = g0 / spacing;
    decide(&mut r, &m, col_freq);
    r.non_finite = non_finite;
    let on_cells = r.on.iter().filter(|&&b| b).count();
    if r.span_off_cells > 0 && r.span_off_cells * SPAN_OFF_WARN >= on_cells {
        r.warnings.push(format!(
            "{} cells more than {ON_SPAN_DB} dB under their symbol's strongest tone counted \
             as off (fading?)",
            r.span_off_cells
        ));
    }
    verdict(&mut r);
    r.warnings.extend(cap_warning);
    Ok(r)
}

/// An all-tones-on structure found by [`all_on_search`].
struct AllOn {
    fit: Fit,
    /// Stability of the aligned symbols and half a symbol off.
    r: f64,
    r_half: f64,
    /// Stable at any start too: steady tones, not keyed.
    steady: bool,
}

/// Stability of the per-position power over the symbols `js`: `Σ_b (mean P_b)² / Σ_b
/// mean(P_b²)` — 1 when every position keeps its power (phase-keyed carriers framed
/// exactly), ≈ ½ for noise (complex Gaussian bins), lower for on/off keying.
fn stability(f: &Fitter<'_>, t: f64, oc: f64, phi: f64, js: &[usize]) -> f64 {
    let sp = f.spectra(t, oc, phi, js);
    if sp.len() < 2 {
        return 0.0;
    }
    let n = sp.len() as f64;
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for b in 0..sp[0].len() {
        let (mut s1, mut s2) = (0.0f64, 0.0f64);
        for fr in &sp {
            let p = fr[b].1;
            s1 += p;
            s2 += p * p;
        }
        let m = s1 / n;
        num += m * m;
        den += s2 / n;
    }
    let r = num / den;
    if r.is_finite() { r } else { 0.0 }
}

/// Least stability of the aligned symbols for "all tones on".
pub const ALL_ON_STABILITY: f64 = 0.75;
/// Least stability gain of the aligned symbols over half a symbol off (steady tones: 0).
pub const ALL_ON_GAIN: f64 = 0.15;
/// Fewest positions (−10 dB of the strongest) of an all-tones-on structure (a single
/// phase-keyed carrier is not one).
pub const ALL_ON_POSITIONS: usize = 4;

/// Search T (within `tb`), the symbol start and the grid offset maximising the
/// [`stability`] of the per-position power (module docs, step 8).
fn all_on_search(
    bb: &Baseband,
    tb: (f64, f64),
    progress: Progress<'_>,
) -> Result<Option<AllOn>, OpError> {
    // T steps of 1/64: the drift over 8 symbols stays within 1/8 symbol.
    let mut ts = Vec::new();
    let mut t = tb.0;
    while t <= tb.1 {
        ts.push(t);
        t *= 1.0 + 1.0 / 64.0;
    }
    let tr = Tracker::new(progress, ts.len(), 0.0, 0.8);
    let mut coarse: Vec<(f64, f64, f64, f64)> = ts
        .par_iter()
        .map(|&t| {
            let f = Fitter::new(bb, t);
            let js = f.symbols(8, t);
            let mut best = (0.0, t, 0.0, 0.0);
            if js.len() >= 4 {
                let base = f.jc as f64 * t;
                for i in 0..8 {
                    let oc = base + i as f64 * t / 8.0;
                    for phi in [0.0, 0.5] {
                        let r = stability(&f, t, oc, phi, &js);
                        if r > best.0 {
                            best = (r, t, oc, phi);
                        }
                    }
                }
            }
            tr.add(1)?;
            Ok(best)
        })
        .collect::<Result<_, sa_dsp::Cancelled>>()
        .map_err(cancelled)?;
    coarse.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut picked: Vec<(f64, f64, f64, f64)> = Vec::new();
    for c in coarse {
        if picked.len() >= 3 {
            break;
        }
        if c.0 > 0.5 && picked.iter().all(|p| (p.1 / c.1 - 1.0).abs() > 0.03) {
            picked.push(c);
        }
    }
    tick(progress, 0.85)?;
    let refined: Vec<(f64, f64, f64, f64, f64, usize)> = picked
        .par_iter()
        .map(|&(_, t0, oc0, phi0)| {
            let f = Fitter::new(bb, t0);
            let js = f.symbols(32, t0);
            let mut oc = maximize(
                &|o| stability(&f, t0, o, phi0, &js),
                oc0 - t0 / 16.0,
                oc0 + t0 / 16.0,
                9,
            )
            .0;
            let (a, b) = t_window(t0, t0 / 64.0, tb);
            let t = maximize(&|x| stability(&f, x, oc, phi0, &js), a, b, 9).0;
            let phi = maximize(&|x| stability(&f, t, oc, x, &js), phi0 - 0.5, phi0 + 0.5, 9).0;
            oc = maximize(
                &|o| stability(&f, t, o, phi, &js),
                oc - t / 32.0,
                oc + t / 32.0,
                9,
            )
            .0;
            let r = stability(&f, t, oc, phi, &js);
            let r_half = stability(&f, t, oc + t / 2.0, phi, &js);
            // Positions: mean power within 10 dB of the strongest.
            let sp = f.spectra(t, oc, phi, &js);
            let mean: Vec<f64> = (0..sp.first().map_or(0, Vec::len))
                .map(|b| sp.iter().map(|fr| fr[b].1).sum::<f64>())
                .collect();
            let mx = mean.iter().copied().fold(0.0, f64::max);
            let pos = mean.iter().filter(|&&v| v >= 0.1 * mx && mx > 0.0).count();
            (r, r_half, t, oc, phi, pos)
        })
        .collect();
    let Some(&(r, r_half, t, oc, phi, pos)) = refined.iter().max_by(|a, b| a.0.total_cmp(&b.0))
    else {
        return Ok(None);
    };
    let keyed = r - r_half >= ALL_ON_GAIN && pos >= ALL_ON_POSITIONS;
    let steady = r_half >= ALL_ON_STABILITY && pos >= 1;
    if r < ALL_ON_STABILITY || !(keyed || steady) {
        return Ok(None);
    }
    let f = Fitter::new(bb, t);
    let js = f.symbols(usize::MAX, t);
    let al = f.objective(t, oc, phi, &js) - 1.0;
    let o = oc - (oc / t).floor() * t;
    let count = ((bb.z.len() as f64 - 2.0 - o) / t).floor().max(0.0) as usize;
    Ok(Some(AllOn {
        fit: Fit {
            t,
            o,
            phi,
            l: f.l,
            count,
            e_aligned: al,
            gain: r / r_half.max(1e-9),
        },
        r,
        r_half,
        steady: !keyed,
    }))
}

/// Whether both parts of a sample are finite.
fn finite(z: Complex32) -> bool {
    z.re.is_finite() && z.im.is_finite()
}

/// Non-finite samples (NaN, ±Inf) in `range`.
fn count_non_finite(s: &Samples, range: (usize, usize)) -> usize {
    match s {
        Samples::Real(v) => v[range.0..range.1]
            .iter()
            .filter(|x| !x.is_finite())
            .count(),
        Samples::Complex(v) => v[range.0..range.1].iter().filter(|&&z| !finite(z)).count(),
    }
}

/// Occupied band of the averaged spectrum (module docs, step 1) within `full` (the whole
/// band, or the limit of [`multitone_within`]). With `sanitise` the non-finite samples of the
/// range are set to 0 first (on a copy of the range).
fn auto_band(
    sig: &Signal,
    range: (usize, usize),
    full: (f64, f64),
    sanitise: bool,
    progress: Progress<'_>,
) -> Result<(f64, f64), OpError> {
    let n = range.1 - range.0;
    let clean;
    let (samples, range) = if sanitise {
        clean = match &sig.samples {
            Samples::Real(v) => Samples::Real(
                v[range.0..range.1]
                    .iter()
                    .map(|&x| if x.is_finite() { x } else { 0.0 })
                    .collect::<Vec<_>>()
                    .into(),
            ),
            Samples::Complex(v) => Samples::Complex(
                v[range.0..range.1]
                    .iter()
                    .map(|&z| {
                        if finite(z) {
                            z
                        } else {
                            Complex32::new(0.0, 0.0)
                        }
                    })
                    .collect::<Vec<_>>()
                    .into(),
            ),
        };
        (&clean, (0, n))
    } else {
        (&sig.samples, range)
    };
    let seg = (n.next_power_of_two() / 4).clamp(64, 4096);
    let wp = WelchParams {
        fft_size: seg,
        zero_pad: 1,
        window: sa_dsp::WindowKind::Hann,
        overlap: 0.5,
        averaging: Averaging::Mean,
    };
    let spec = welch(samples, range, sig.info.sample_rate, &wp, progress).map_err(|e| match e {
        sa_dsp::spectrum::SpectrumError::Cancelled => OpError::Cancelled,
        other => OpError::Invalid(other.to_string()),
    })?;
    // The bins within `full`.
    let k0 = (spec.bin_of(full.0) - 1e-6).ceil().max(0.0) as usize;
    let k1 = ((spec.bin_of(full.1) + 1e-6).floor().max(0.0) as usize + 1).min(spec.db.len());
    if k1 < k0 + 8 {
        return Ok(full);
    }
    let db = &spec.db[k0..k1];
    // Light smoothing (5 bins) against the scatter of a short average.
    let sm: Vec<f32> = (0..db.len())
        .map(|i| {
            let a = i.saturating_sub(2);
            let b = (i + 3).min(db.len());
            db[a..b].iter().sum::<f32>() / (b - a) as f32
        })
        .collect();
    let mut sorted = sm.clone();
    sorted.sort_by(f32::total_cmp);
    let q = |f: f64| sorted[((sorted.len() - 1) as f64 * f).round() as usize];
    // The level: the 98th percentile of the spectrum, or the 90th of the bins above the
    // midpoint between the floor and the peak when higher — a band narrower than a few % of
    // the rate (a 6 kHz grid at 1 MHz) leaves only its skirts at the 98th percentile.
    let floor = q(0.03);
    let peak = sorted[sorted.len() - 1];
    let upper: Vec<f32> = sorted
        .iter()
        .copied()
        .filter(|&v| v > (floor + peak) / 2.0)
        .collect();
    let level = if upper.is_empty() {
        peak
    } else {
        upper[((upper.len() - 1) as f64 * 0.9).round() as usize].max(q(0.98))
    };
    if level - floor < 6.0 {
        return Ok(full);
    }
    // Midpoint, but at most AUTO_BAND_DB under the level (the keying sidelobes of strong
    // tones are not the band).
    let thr = ((floor + level) / 2.0).max(level - AUTO_BAND_DB as f32);
    let first = sm.iter().position(|&v| v > thr).unwrap_or(0);
    let last = sm.iter().rposition(|&v| v > thr).unwrap_or(sm.len() - 1);
    let (lo, hi) = (spec.freq(k0 + first), spec.freq(k0 + last));
    // Widened by 1 % and 4 bins, to at least AUTO_BAND_MIN_BINS bins (a lone line at DC
    // would leave too few baseband samples for any symbol length).
    let m = (0.01 * (hi - lo))
        .max(4.0 * spec.df)
        .max((AUTO_BAND_MIN_BINS * spec.df - (hi - lo)) / 2.0);
    Ok(((lo - m).max(full.0), (hi + m).min(full.1)))
}

/// Narrowest automatic band, Welch bins.
const AUTO_BAND_MIN_BINS: f64 = 32.0;

/// The band mixed to 0 Hz and resampled to ≈ [`BASEBAND_OVERSAMPLE`] × its width.
struct Baseband {
    z: Vec<Complex32>,
    /// Baseband rate, Hz.
    fs: f64,
    /// Input samples per baseband sample (fractional).
    dec: f64,
    /// Band centre, Hz.
    fc: f64,
    half_bw: f64,
    /// Document sample of `z[0]`.
    start: usize,
    truncated: bool,
}

/// Phases of the resampling filter table.
const BB_PHASES: usize = 256;

fn baseband(
    sig: &Signal,
    range: (usize, usize),
    band: (f64, f64),
    progress: Progress<'_>,
) -> Result<Baseband, OpError> {
    let sr = sig.info.sample_rate;
    let bw = (band.1 - band.0).max(sr * 1e-6);
    let fc = (band.0 + band.1) / 2.0;
    // A fractional step: the baseband rate is the same multiple of the band whatever the
    // input rate (no resampling below 5 %).
    let mut dec = (sr / (BASEBAND_OVERSAMPLE * bw)).max(1.0);
    if dec < 1.05 {
        dec = 1.0;
    }
    let fs = sr / dec;
    let n_in = range.1 - range.0;
    let n_out_all = (n_in as f64 / dec).floor() as usize;
    let n_out = n_out_all.min(MAX_BASEBAND);
    // Low-pass after the mix: the transition ends before the aliases of the resampling and,
    // for a real input, before the negative-frequency image (2·f_lo below the band, 2·(sr/2 −
    // f_hi) above it); it may not be narrower than 2 % of the band.
    let real = matches!(sig.samples, Samples::Real(_));
    let mut gap = fs - bw;
    if real {
        gap = gap.min(2.0 * band.0).min(sr - 2.0 * band.1);
    }
    let gap = gap.max(0.02 * bw);
    let filtered = dec > 1.0 || real;
    // Kaiser-windowed sinc evaluated at fractional offsets: row `p` holds the taps for an
    // output at `p/BB_PHASES` of an input sample after the integer index.
    let (table, ntaps) = if filtered {
        let cutoff = (bw / 2.0 + gap / 2.0) / sr;
        let n = sa_dsp::fir::kaiser_len(60.0, gap / sr).max(3);
        let beta = sa_dsp::fir::kaiser_beta(60.0);
        let half = (n / 2) as f64;
        let i0b = sa_dsp::bessel_i0(beta);
        let mut t = Vec::with_capacity((BB_PHASES + 1) * n);
        for p in 0..=BB_PHASES {
            let f = p as f64 / BB_PHASES as f64;
            let row: Vec<f64> = (0..n)
                .map(|k| {
                    let x = k as f64 - half - f;
                    let u = x / (half + 1.0);
                    let w = if u.abs() >= 1.0 {
                        0.0
                    } else {
                        sa_dsp::bessel_i0(beta * (1.0 - u * u).sqrt()) / i0b
                    };
                    2.0 * cutoff * sa_dsp::fir::sinc(2.0 * cutoff * x) * w
                })
                .collect();
            let sum: f64 = row.iter().sum();
            t.extend(row.iter().map(|v| (v / sum) as f32));
        }
        (t, n)
    } else {
        (vec![1.0f32], 1)
    };
    let c = (ntaps / 2) as isize;
    let len = sig.info.len as isize;
    let get = |n: isize| -> Complex32 {
        if n < range.0 as isize || n >= range.1.min(len as usize) as isize {
            return Complex32::new(0.0, 0.0);
        }
        let x = match &sig.samples {
            Samples::Real(v) => Complex32::new(v[n as usize], 0.0),
            Samples::Complex(v) => v[n as usize],
        };
        if !finite(x) {
            return Complex32::new(0.0, 0.0);
        }
        let ph = -TAU * (n as f64 * fc / sr).fract();
        x * Complex32::new(ph.cos() as f32, ph.sin() as f32)
    };
    // Output `m` sits at input `range.0 + m·dec`: integer part and filter phase.
    let pos = |m: usize| -> (isize, usize) {
        let x = m as f64 * dec;
        let i = x.floor();
        let p = ((x - i) * BB_PHASES as f64).round() as usize;
        (i as isize, if filtered { p } else { 0 })
    };
    const BLOCK: usize = 4096;
    let blocks = n_out.div_ceil(BLOCK);
    let tr = Tracker::new(progress, blocks, 0.0, 1.0);
    let parts: Vec<Vec<Complex32>> = (0..blocks)
        .into_par_iter()
        .map(|b| {
            let m0 = b * BLOCK;
            let m1 = (m0 + BLOCK).min(n_out);
            // Mixed input span of the block.
            let a = range.0 as isize + pos(m0).0 - c;
            let e = range.0 as isize + pos(m1 - 1).0 - c + ntaps as isize + 1;
            let mixed: Vec<Complex32> = (a..e).map(get).collect();
            let out = (m0..m1)
                .map(|m| {
                    let (i, p) = pos(m);
                    let s = (range.0 as isize + i - c - a) as usize;
                    let row = &table[p * ntaps..(p + 1) * ntaps];
                    let mut acc = Complex32::new(0.0, 0.0);
                    for (h, x) in row.iter().zip(&mixed[s..s + ntaps]) {
                        acc += x * *h;
                    }
                    acc
                })
                .collect();
            tr.add(1)?;
            Ok(out)
        })
        .collect::<Result<_, sa_dsp::Cancelled>>()
        .map_err(cancelled)?;
    let mut z = Vec::with_capacity(n_out);
    for p in parts {
        z.extend(p);
    }
    Ok(Baseband {
        z,
        fs,
        dec,
        fc,
        half_bw: bw / 2.0,
        start: range.0,
        truncated: n_out < n_out_all,
    })
}

/// FFT bins of length `l` inside the band (baseband frequency within ±half_bw).
fn band_bins(l: usize, fs: f64, half_bw: f64) -> Vec<usize> {
    (0..l)
        .filter(|&b| {
            let k = if b <= l / 2 {
                b as f64
            } else {
                b as f64 - l as f64
            };
            (k * fs / l as f64).abs() <= half_bw
        })
        .collect()
}

/// Concentration score of one spectrum over `bins` (module docs, step 2).
fn score(p: &[f32]) -> f64 {
    let (mut s1, mut s2) = (0.0f64, 0.0f64);
    for &v in p {
        let v = f64::from(v);
        s1 += v;
        s2 += v * v;
    }
    if !(s1.is_finite() && s2.is_finite()) || s1 <= 0.0 || p.is_empty() {
        return 0.0;
    }
    let m = p.len() as f64;
    let conc = m * s2 / (2.0 * s1 * s1);
    let mean = s1 / m;
    let floor = mean * FLATNESS_FLOOR;
    let sl: f64 = p.iter().map(|&v| (f64::from(v) + floor).ln()).sum();
    let flat = (mean.ln() - sl / m) / EULER_GAMMA;
    let s = conc + flat - 1.0;
    if s.is_finite() { s } else { 0.0 }
}

/// Band-bin powers of a spectrum.
fn powers(spec: &[Complex32], bins: &[usize]) -> Vec<f32> {
    bins.iter().map(|&b| spec[b].norm_sqr()).collect()
}

/// Coarse score of window `l`: (mean best score per window, best hypothesis was half a bin).
fn coarse_score(bb: &Baseband, l: usize) -> (f64, bool) {
    let z = &bb.z;
    let bins = band_bins(l, bb.fs, bb.half_bw);
    if bins.len() < 2 {
        return (0.0, false);
    }
    let nseg = COARSE_SYMBOLS.min(z.len() / l - 1).max(1);
    let hop = (l / COARSE_HOPS).max(1);
    let fft = FftPlanner::<f32>::new().plan_fft_forward(l);
    let mut scratch = vec![Complex32::new(0.0, 0.0); fft.get_inplace_scratch_len()];
    let mut buf = vec![Complex32::new(0.0, 0.0); l];
    let ramp: Vec<Complex32> = (0..l)
        .map(|i| {
            let ph = -std::f64::consts::PI * i as f64 / l as f64;
            Complex32::new(ph.cos() as f32, ph.sin() as f32)
        })
        .collect();
    let mut best = (0.0, false);
    for half in [false, true] {
        let mut seg_max = vec![0.0f64; nseg];
        let mut frames = Vec::new();
        let mut segs = Vec::new();
        let mut s = 0;
        while s < nseg * l && s + l <= z.len() {
            buf.copy_from_slice(&z[s..s + l]);
            if half {
                for (v, r) in buf.iter_mut().zip(&ramp) {
                    *v *= r;
                }
            }
            fft.process_with_scratch(&mut buf, &mut scratch);
            frames.push(powers(&buf, &bins));
            segs.push(s / l);
            s += hop;
        }
        for (sc, k) in frames
            .iter()
            .map(|f| score(f))
            .collect::<Vec<f64>>()
            .into_iter()
            .zip(segs)
        {
            seg_max[k] = seg_max[k].max(sc);
        }
        let mean = seg_max.iter().sum::<f64>() / nseg as f64;
        if mean > best.0 {
            best = (mean, half);
        }
    }
    best
}

/// Effective number of peaks behind the residue shares: `(ΣP²)² / ΣP⁴` over all frames.
fn effective_peaks(frames: &[Vec<(i64, f64)>]) -> f64 {
    let (mut s2, mut s4) = (0.0f64, 0.0f64);
    for f in frames {
        for &(_, p) in f {
            let w = p * p;
            s2 += w;
            s4 += w * w;
        }
    }
    if s4 > 0.0 {
        (s2 * s2 / s4).max(1.0)
    } else {
        1.0
    }
}

/// Fraction of the band bins whose power is 4…15 dB below their frame's strongest bin:
/// ≈ 0 for frames of exactly one symbol (tones on bins, the rest at the floor), more for
/// frames that straddle symbols or cut a symbol (partial tones and their leakage).
fn intermediate_fraction(frames: &[Vec<(i64, f64)>]) -> f64 {
    let (mut mid, mut n) = (0usize, 0usize);
    for f in frames {
        let mx = f.iter().map(|v| v.1).fold(0.0, f64::max);
        if mx <= 0.0 {
            continue;
        }
        for &(_, p) in f {
            let r = p / mx;
            n += 1;
            if (TWO_LEVEL_LOW..TWO_LEVEL_HIGH).contains(&r) {
                mid += 1;
            }
        }
    }
    if n == 0 { 1.0 } else { mid as f64 / n as f64 }
}

/// Largest share of `ΣP²` on one residue class of the bin index modulo `k` (≈ 1/k for tones
/// on every bin, → 1 when the tones sit on a sub-grid of every k-th bin), and that class.
fn residue_fraction(frames: &[Vec<(i64, f64)>], k: usize) -> (f64, usize) {
    let mut r = vec![0.0f64; k];
    for f in frames {
        for &(b, p) in f {
            r[b.rem_euclid(k as i64) as usize] += p * p;
        }
    }
    let tot: f64 = r.iter().sum();
    if tot <= 0.0 {
        return (0.0, 0);
    }
    let (i, m) = r
        .iter()
        .copied()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap_or((0, 0.0));
    (m / tot, i)
}

/// Half length of the frame interpolator (16 taps).
const INTERP_HALF: usize = 8;
/// Fractional phases of the interpolator table.
const INTERP_PHASES: usize = 1024;

/// Kaiser-windowed sinc (β = 8, 16 taps) for `INTERP_PHASES + 1` fractions: row `p` holds the
/// taps of samples `⌊x⌋ − 7 … ⌊x⌋ + 8` for `x − ⌊x⌋ = p/INTERP_PHASES`, normalised to unit DC
/// gain. Better than −60 dB up to a quarter of the baseband rate, where the band lies.
fn interp_table() -> &'static [f32] {
    static T: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let h = INTERP_HALF as f64;
        let i0b = sa_dsp::bessel_i0(8.0);
        let mut t = Vec::with_capacity((INTERP_PHASES + 1) * 2 * INTERP_HALF);
        for p in 0..=INTERP_PHASES {
            let u = p as f64 / INTERP_PHASES as f64;
            let row: Vec<f64> = (0..2 * INTERP_HALF)
                .map(|k| {
                    let d = k as f64 - (h - 1.0) - u;
                    let r = d / h;
                    let win = if r.abs() >= 1.0 {
                        0.0
                    } else {
                        sa_dsp::bessel_i0(8.0 * (1.0 - r * r).sqrt()) / i0b
                    };
                    sa_dsp::fir::sinc(d) * win
                })
                .collect();
            let sum: f64 = row.iter().sum();
            t.extend(row.iter().map(|v| (v / sum) as f32));
        }
        t
    })
}

/// Frames of exactly `t` baseband samples, interpolated to `l` points.
struct Framer<'a> {
    z: &'a [Complex32],
    l: usize,
    fft: Arc<dyn Fft<f32>>,
}

impl<'a> Framer<'a> {
    fn new(z: &'a [Complex32], l: usize) -> Self {
        Framer {
            z,
            l,
            fft: FftPlanner::<f32>::new().plan_fft_forward(l),
        }
    }

    /// Windowed-sinc interpolation of `z` at `x` ([`interp_table`]; zeros outside).
    fn at(&self, x: f64) -> Complex32 {
        let i = x.floor();
        let p = (((x - i) * INTERP_PHASES as f64).round() as usize).min(INTERP_PHASES);
        let i = i as isize - (INTERP_HALF as isize - 1);
        let w = &interp_table()[p * 2 * INTERP_HALF..(p + 1) * 2 * INTERP_HALF];
        let mut acc = Complex32::new(0.0, 0.0);
        if i >= 0 && (i as usize) + 2 * INTERP_HALF <= self.z.len() {
            for (v, &h) in self.z[i as usize..i as usize + 2 * INTERP_HALF]
                .iter()
                .zip(w)
            {
                acc += v * h;
            }
        } else {
            for (k, &h) in w.iter().enumerate() {
                let j = i + k as isize;
                if j >= 0 && (j as usize) < self.z.len() {
                    acc += self.z[j as usize] * h;
                }
            }
        }
        acc
    }

    /// Spectrum of the frame `[start, start + t)` with the grid offset `phi` (bins) removed.
    fn spectrum(&self, start: f64, t: f64, phi: f64, buf: &mut Vec<Complex32>) {
        let l = self.l;
        buf.clear();
        let step = t / l as f64;
        // The ramp by a complex rotation, renormalised every 64 points.
        let (s, c) = (-TAU * phi / l as f64).sin_cos();
        let rot = Complex32::new(c as f32, s as f32);
        let mut r = Complex32::new(1.0, 0.0);
        for i in 0..l {
            if i % 64 == 0 {
                let (s, c) = (-TAU * phi * i as f64 / l as f64).sin_cos();
                r = Complex32::new(c as f32, s as f32);
            }
            buf.push(self.at(start + i as f64 * step) * r);
            r *= rot;
        }
        self.fft.process(buf);
    }
}

/// Result of the fine fit (baseband samples).
struct Fit {
    /// Symbol length.
    t: f64,
    /// Start of symbol 0 (≥ 0).
    o: f64,
    /// Grid offset, bins.
    phi: f64,
    /// Frame length of the FFT.
    l: usize,
    /// Symbols that fit in the baseband.
    count: usize,
    e_aligned: f64,
    gain: f64,
}

/// Maximise `f` on `[lo, hi]`: a grid of `n` points, then golden section around the best.
fn maximize(f: &dyn Fn(f64) -> f64, lo: f64, hi: f64, n: usize) -> (f64, f64) {
    maximize_it(f, lo, hi, n, 16)
}

/// [`maximize`] with `it` golden-section steps.
fn maximize_it(f: &dyn Fn(f64) -> f64, lo: f64, hi: f64, n: usize, it: usize) -> (f64, f64) {
    let n = n.max(3);
    let step = (hi - lo) / (n - 1) as f64;
    let mut best = (lo, f(lo));
    for i in 1..n {
        let x = lo + i as f64 * step;
        let v = f(x);
        if v > best.1 {
            best = (x, v);
        }
    }
    // The bracket of the best grid point, never outside [lo, hi].
    let (mut a, mut b) = ((best.0 - step).max(lo), (best.0 + step).min(hi));
    let g = (5f64.sqrt() - 1.0) / 2.0;
    let mut c1 = b - g * (b - a);
    let mut c2 = a + g * (b - a);
    let (mut f1, mut f2) = (f(c1), f(c2));
    for _ in 0..it {
        if f1 > f2 {
            b = c2;
            c2 = c1;
            f2 = f1;
            c1 = b - g * (b - a);
            f1 = f(c1);
        } else {
            a = c1;
            c1 = c2;
            f1 = f2;
            c2 = a + g * (b - a);
            f2 = f(c2);
        }
    }
    for (x, v) in [(c1, f1), (c2, f2)] {
        if v > best.1 {
            best = (x, v);
        }
    }
    best
}

/// The objective of the fine fit: the mean score of whole symbols framed exactly.
struct Fitter<'a> {
    z: &'a [Complex32],
    fr: Framer<'a>,
    bins: Vec<usize>,
    l: usize,
    /// Centre symbol of the evaluations.
    jc: usize,
}

impl<'a> Fitter<'a> {
    fn new(bb: &'a Baseband, t0: f64) -> Self {
        let l = (t0.round() as usize).max(4);
        let mut f = Fitter {
            z: &bb.z,
            fr: Framer::new(&bb.z, l),
            bins: band_bins(l, bb.fs, bb.half_bw),
            l,
            jc: 0,
        };
        f.jc = f.total(l as f64) / 2;
        f
    }

    /// Symbols of length `t` in the baseband.
    fn total(&self, t: f64) -> usize {
        ((self.z.len() as f64 - 3.0) / t).floor().max(1.0) as usize
    }

    /// Mean score of the symbols `js` with centre-symbol start `oc`.
    fn objective(&self, t: f64, oc: f64, phi: f64, js: &[usize]) -> f64 {
        let z = self.z;
        let sc: Vec<f64> = js
            .par_iter()
            .map_init(
                || Vec::with_capacity(self.l),
                |buf, &j| {
                    let s = oc + (j as f64 - self.jc as f64) * t;
                    if s < 0.0 || s + t > z.len() as f64 - 2.0 {
                        return None;
                    }
                    self.fr.spectrum(s, t, phi, buf);
                    Some(score(&powers(buf, &self.bins)))
                },
            )
            .flatten()
            .collect();
        if sc.is_empty() {
            0.0
        } else {
            sc.iter().sum::<f64>() / sc.len() as f64
        }
    }

    /// About `n` symbols around the centre (all when `n` exceeds them), at most
    /// [`MAX_FINE_SYMBOLS`] evenly spread.
    fn symbols(&self, n: usize, t: f64) -> Vec<usize> {
        let tot = self.total(t);
        if n >= tot {
            let step = tot.div_ceil(MAX_FINE_SYMBOLS).max(1);
            // The last symbol may run past the end by the shift of the start; keep it out.
            return (0..tot.saturating_sub(1)).step_by(step).collect();
        }
        let a = self.jc.saturating_sub(n / 2);
        let b = (a + n).min(tot.saturating_sub(1));
        let step = (b - a).div_ceil(MAX_FINE_SYMBOLS).max(1);
        (a..b).step_by(step).collect()
    }

    /// Band-bin powers (signed bin index, power) of the symbols `js`.
    fn spectra(&self, t: f64, oc: f64, phi: f64, js: &[usize]) -> Vec<Vec<(i64, f64)>> {
        let l = self.l;
        let z = self.z;
        js.par_iter()
            .map_init(
                || Vec::with_capacity(l),
                |buf, &j| {
                    let s = oc + (j as f64 - self.jc as f64) * t;
                    if s < 0.0 || s + t > z.len() as f64 - 2.0 {
                        return None;
                    }
                    self.fr.spectrum(s, t, phi, buf);
                    let signed = |b: usize| {
                        if b <= l / 2 {
                            b as i64
                        } else {
                            b as i64 - l as i64
                        }
                    };
                    Some(
                        self.bins
                            .iter()
                            .map(|&b| (signed(b), f64::from(buf[b].norm_sqr())))
                            .collect(),
                    )
                },
            )
            .flatten()
            .collect()
    }

    /// T (±1.5 samples around `t0`), the start and the objective on a few symbols: for each
    /// T of a grid the best start on 4 symbols (a wrong T drifts little), then T and the start
    /// refined on 16. Returns (T, centre start, objective).
    fn rough(&self, t0: f64, phi: f64, tb: (f64, f64)) -> (f64, f64, f64) {
        let best_start = |t: f64, js: &[usize], lo: f64, hi: f64, n: usize, it: usize| {
            maximize_it(&|o| self.objective(t, o, phi, js), lo, hi, n, it)
        };
        let t0 = t0.clamp(tb.0, tb.1);
        let js = self.symbols(4, t0);
        let guess = self.jc as f64 * t0;
        let mut scan: Vec<(f64, f64, f64)> = (0..=12)
            .map(|i| {
                let t = (t0 - 1.5 + 0.25 * i as f64).clamp(tb.0, tb.1);
                let (o, v) = best_start(t, &js, guess - t / 2.0, guess + t / 2.0, 33, 8);
                (t, o, v)
            })
            .collect();
        // 4 symbols hardly separate T from T ± 1: the best of the scan and the best at
        // least ¾ sample away are both refined on 16 symbols.
        scan.sort_by(|a, b| b.2.total_cmp(&a.2));
        let mut starts = vec![scan[0]];
        if let Some(&c) = scan.iter().find(|c| (c.0 - scan[0].0).abs() >= 0.75) {
            starts.push(c);
        }
        starts
            .into_iter()
            .map(|(t, oc, _)| {
                let js = self.symbols(16, t);
                let (a, b) = t_window(t, 0.3, tb);
                let t = maximize(&|x| self.objective(x, oc, phi, &js), a, b, 13).0;
                let oc = best_start(t, &js, oc - t / 16.0, oc + t / 16.0, 9, 24).0;
                let (a, b) = t_window(t, 0.1, tb);
                let t = maximize(&|x| self.objective(x, oc, phi, &js), a, b, 9).0;
                let (o1, v) = best_start(t, &js, oc - t / 32.0, oc + t / 32.0, 9, 24);
                (t, o1, v)
            })
            .max_by(|a, b| a.2.total_cmp(&b.2))
            .unwrap_or((t0, guess, 0.0))
    }
}

/// `t ± w` within the bounds `tb` (baseband samples).
fn t_window(t: f64, w: f64, tb: (f64, f64)) -> (f64, f64) {
    let t = t.clamp(tb.0, tb.1);
    ((t - w).max(tb.0), (t + w).min(tb.1))
}

/// The fine fit from `(T, centre-symbol start, grid offset)` of the rough fit (module docs,
/// step 5), `T` within `tb` (baseband samples).
fn fine_fit(
    bb: &Baseband,
    (t0, oc0, phi0): (f64, f64, f64),
    tb: (f64, f64),
    progress: Progress<'_>,
) -> Result<Fit, OpError> {
    let t0 = t0.clamp(tb.0, tb.1);
    let f = Fitter::new(bb, t0);
    let (mut t, mut oc, mut phi) = (t0, oc0, phi0);
    let js = f.symbols(16, t);
    oc = maximize(
        &|o| f.objective(t, o, phi, &js),
        oc - t / 8.0,
        oc + t / 8.0,
        17,
    )
    .0;
    let (a, b) = t_window(t, 0.3, tb);
    t = maximize(&|x| f.objective(x, oc, phi, &js), a, b, 13).0;
    oc = maximize(
        &|o| f.objective(t, o, phi, &js),
        oc - t / 32.0,
        oc + t / 32.0,
        9,
    )
    .0;
    tick(progress, 0.62)?;
    // Grid offset.
    let js = f.symbols(64, t);
    phi = maximize(&|x| f.objective(t, oc, x, &js), phi - 0.5, phi + 0.5, 17).0;
    tick(progress, 0.66)?;
    for (n, fp) in [(64usize, 0.7f32), (256, 0.74), (usize::MAX, 0.78)] {
        let js = f.symbols(n, t);
        let nn = js.last().map_or(1, |&b| b - js[0] + 1).max(2);
        // ±T/(2n): a T off by more drifts the last symbol by half a symbol; never wider
        // than the window of the first stage.
        let w = (t / (2.0 * nn as f64)).clamp(1e-6, 0.3);
        let (a, b) = t_window(t, w, tb);
        t = maximize(&|x| f.objective(x, oc, phi, &js), a, b, 11).0;
        oc = maximize(
            &|o| f.objective(t, o, phi, &js),
            oc - t / 32.0,
            oc + t / 32.0,
            9,
        )
        .0;
        tick(progress, fp)?;
    }
    let js = f.symbols(usize::MAX, t);
    phi = maximize(&|x| f.objective(t, oc, x, &js), phi - 0.1, phi + 0.1, 21).0;
    let al = f.objective(t, oc, phi, &js) - 1.0;
    let mis = f.objective(t, oc + t / 2.0, phi, &js) - 1.0;
    let gain = if mis > 0.05 {
        al / mis
    } else if al > 0.05 {
        al / 0.05
    } else {
        1.0
    };
    let z = &bb.z;
    let o = oc - (oc / t).floor() * t;
    let count = ((z.len() as f64 - 2.0 - o) / t).floor().max(0.0) as usize;
    Ok(Fit {
        t,
        o,
        phi,
        l: f.l,
        count,
        e_aligned: al,
        gain,
    })
}

/// The activation levels (dB, absolute) of the band's grid positions.
struct Matrix {
    rows: usize,
    /// Grid indices (bins relative to the band centre) of the columns.
    cols: Vec<i64>,
    db: Vec<f32>,
    capped: bool,
}

fn matrix(
    bb: &Baseband,
    fit: &Fit,
    max_symbols: usize,
    progress: Progress<'_>,
) -> Result<Matrix, OpError> {
    let l = fit.l;
    let t_s = fit.t / bb.fs;
    let cols: Vec<i64> = (-(l as i64) / 2..=(l as i64 - 1) / 2)
        .filter(|&m| ((m as f64 + fit.phi) / t_s).abs() <= bb.half_bw)
        .collect();
    let ncol = cols.len().max(1);
    let cap = max_symbols.max(1).min(MAX_CELLS / ncol);
    let rows = fit.count.min(cap);
    let fr = Framer::new(&bb.z, l);
    let tr = Tracker::new(progress, rows.div_ceil(256).max(1), 0.0, 1.0);
    let chunks: Vec<Vec<f32>> = (0..rows.div_ceil(256))
        .into_par_iter()
        .map(|c| {
            let mut buf = Vec::with_capacity(l);
            let mut out = Vec::with_capacity(256 * ncol);
            for k in c * 256..((c + 1) * 256).min(rows) {
                fr.spectrum(fit.o + k as f64 * fit.t, fit.t, fit.phi, &mut buf);
                let norm = 1.0 / (l as f32 * l as f32);
                for &m in &cols {
                    let b = m.rem_euclid(l as i64) as usize;
                    out.push(10.0 * (buf[b].norm_sqr() * norm + 1e-30).log10());
                }
            }
            tr.add(1)?;
            Ok(out)
        })
        .collect::<Result<_, sa_dsp::Cancelled>>()
        .map_err(cancelled)?;
    Ok(Matrix {
        rows,
        cols,
        db: chunks.concat(),
        capped: rows < fit.count,
    })
}

/// Two-level k-means in dB: (low mean, high mean).
fn two_means(v: &[f32]) -> (f64, f64) {
    let mut s: Vec<f32> = v.to_vec();
    s.sort_by(f32::total_cmp);
    let q = |f: f64| f64::from(s[((s.len() - 1) as f64 * f).round() as usize]);
    let (mut lo, mut hi) = (q(0.1), q(0.995));
    for _ in 0..50 {
        let thr = (lo + hi) / 2.0;
        let (mut a, mut na, mut b, mut nb) = (0.0, 0usize, 0.0, 0usize);
        for &x in &s {
            let x = f64::from(x);
            if x < thr {
                a += x;
                na += 1;
            } else {
                b += x;
                nb += 1;
            }
        }
        let (l2, h2) = (
            if na > 0 { a / na as f64 } else { lo },
            if nb > 0 { b / nb as f64 } else { hi },
        );
        if (l2 - lo).abs() < 1e-6 && (h2 - hi).abs() < 1e-6 {
            break;
        }
        lo = l2;
        hi = h2;
    }
    (lo, hi)
}

fn median_f(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// On/off decisions, statistics and the matrix of the result.
fn decide(r: &mut MultitoneResult, m: &Matrix, col_freq: impl Fn(i64) -> f64) {
    let nc = m.cols.len();
    if m.rows == 0 || nc == 0 {
        return;
    }
    let (mut floor, high) = two_means(&m.db);
    // One level only (every position on in every symbol, e.g. phase-keyed carriers): no
    // floor is seen; the cells within ON_SPAN_DB of their symbol's strongest are on.
    if high - floor < UNIFORM_DB {
        floor = high - 2.0 * ON_SPAN_DB;
    }
    let mut on = vec![false; m.db.len()];
    let mut ambiguous = 0usize;
    let mut span_off = 0usize;
    for k in 0..m.rows {
        let row = &m.db[k * nc..(k + 1) * nc];
        let mx = f64::from(row.iter().copied().fold(f32::NEG_INFINITY, f32::max));
        if mx < floor + MIN_ON_DB || mx < (floor + high) / 2.0 {
            continue;
        }
        let mid = (mx + floor) / 2.0;
        let thr = mid.max(mx - ON_SPAN_DB);
        for (c, &v) in row.iter().enumerate() {
            let v = f64::from(v);
            on[k * nc + c] = v >= thr;
            if v >= mid && v < thr {
                span_off += 1;
            }
            if (v - thr).abs() < 3.0 {
                ambiguous += 1;
            }
        }
    }
    r.span_off_cells = span_off;
    let mut counts: Vec<usize> = (0..nc)
        .map(|c| (0..m.rows).filter(|&k| on[k * nc + c]).count())
        .collect();
    // Positions on far more rarely than the typical one are leakage (images near 0 Hz,
    // sidelobes of strong tones): off.
    let mut used: Vec<f64> = counts
        .iter()
        .filter(|&&c| c > 0)
        .map(|&c| c as f64)
        .collect();
    let min_count = (RARE_POSITION * median_f(&mut used)).floor().max(1.0) as usize;
    for (c, n) in counts.iter_mut().enumerate() {
        if *n < min_count {
            *n = 0;
            for k in 0..m.rows {
                on[k * nc + c] = false;
            }
        }
    }
    let Some(first) = counts.iter().position(|&c| c > 0) else {
        r.symbols = m.rows;
        r.ambiguous_fraction = ambiguous as f64 / m.db.len() as f64;
        return;
    };
    let last = counts.iter().rposition(|&c| c > 0).unwrap_or(first);
    let span = last - first + 1;
    let mut on_l: Vec<f64> = Vec::new();
    let mut off_l: Vec<f64> = Vec::new();
    for (i, &v) in m.db.iter().enumerate() {
        let c = i % nc;
        if (first..=last).contains(&c) {
            if on[i] {
                on_l.push(f64::from(v));
            } else {
                off_l.push(f64::from(v));
            }
        }
    }
    let on_med = median_f(&mut on_l);
    let off_med = if off_l.is_empty() {
        floor
    } else {
        median_f(&mut off_l)
    };
    r.contrast_db = on_med - off_med;
    r.ambiguous_fraction = ambiguous as f64 / m.db.len() as f64;
    r.symbols = m.rows;
    r.tone_freqs = (first..=last).map(|c| col_freq(m.cols[c])).collect();
    r.tone_counts = counts[first..=last].to_vec();
    r.positions = r.tone_counts.iter().filter(|&&c| c > 0).count();
    r.active_band = Some((r.tone_freqs[0], r.tone_freqs[span - 1]));
    r.levels_db = Vec::with_capacity(m.rows * span);
    r.on = Vec::with_capacity(m.rows * span);
    for k in 0..m.rows {
        for c in first..=last {
            r.levels_db
                .push((f64::from(m.db[k * nc + c]) - on_med) as f32);
            r.on.push(on[k * nc + c]);
        }
    }
    r.tones_per_symbol = (0..m.rows)
        .map(|k| {
            r.on[k * span..(k + 1) * span]
                .iter()
                .filter(|&&b| b)
                .count()
        })
        .collect();
    let mut h = vec![0usize; span + 1];
    for &k in &r.tones_per_symbol {
        h[k] += 1;
    }
    r.histogram = h;
    let mut s = r.tones_per_symbol.clone();
    s.sort_unstable();
    r.k_min = s[0];
    r.k_max = s[s.len() - 1];
    r.k_median = s[s.len() / 2];
    r.k_mean = s.iter().sum::<usize>() as f64 / s.len() as f64;
    let (mode, n) = r
        .histogram
        .iter()
        .enumerate()
        .max_by_key(|&(_, &n)| n)
        .map(|(k, &n)| (k, n))
        .unwrap_or((0, 0));
    r.k_constant = (n as f64 >= 0.95 * m.rows as f64 && mode > 0).then_some(mode);
    // Symbols repeated in pairs: the keying rate may be half of Br (module docs, step 4).
    if m.rows >= 16 {
        let mut changes = [0usize; 2];
        let mut total = [0usize; 2];
        for k in 1..m.rows {
            let a = &r.on[(k - 1) * span..k * span];
            let b = &r.on[k * span..(k + 1) * span];
            total[k % 2] += 1;
            if a != b {
                changes[k % 2] += 1;
            }
        }
        let f = |i: usize| changes[i] as f64 / total[i].max(1) as f64;
        if f(0).min(f(1)) < 0.1 && f(0).max(f(1)) > 0.5 {
            r.warnings.push(format!(
                "the symbols repeat in pairs: the keying rate may be {:.4} Bd (T doubled, \
                 tones every second grid position)",
                r.br / 2.0
            ));
        }
    }
}

/// The verdict and the confidence (module docs).
fn verdict(r: &mut MultitoneResult) {
    let rows = r.symbols.max(1) as f64;
    let ones = r.histogram.get(1).copied().unwrap_or(0) as f64;
    let all_on = r.positions >= 2
        && r.tone_counts
            .iter()
            .all(|&c| c == 0 || c as f64 >= 0.9 * rows);
    if r.symbols < MIN_SYMBOLS {
        r.warnings.push(format!(
            "only {} symbols of T {:.3} ms in the selection (at least {MIN_SYMBOLS} needed)",
            r.symbols,
            r.symbol_len_s * 1e3
        ));
    }
    // Steady tones before the contrast: a contiguous comb of steady tones has no off cells.
    r.verdict = if r.symbols < MIN_SYMBOLS || r.positions == 0 || r.concentration < 0.5 {
        Verdict::NoGrid
    } else if r.boundary_gain < 1.3 {
        Verdict::SteadyTones
    } else if r.contrast_db < 8.0 {
        Verdict::NoGrid
    } else if ones >= 0.9 * rows {
        Verdict::SingleTone
    } else if all_on {
        Verdict::AllTonesOn
    } else {
        Verdict::Grid
    };
    let f_contrast = ((r.contrast_db - 8.0) / 12.0).clamp(0.0, 1.0);
    let f_bound = ((r.boundary_gain - 1.3) / 1.2).clamp(0.0, 1.0);
    let f_amb = (1.0 - 5.0 * r.ambiguous_fraction).clamp(0.0, 1.0);
    let f_len = (r.symbols as f64 / 32.0).clamp(0.0, 1.0);
    let f_pos = if r.positions >= 3 { 1.0 } else { 0.5 };
    r.confidence = if r.verdict == Verdict::Grid {
        f_contrast.min(f_bound).min(f_amb).min(f_len) * f_pos
    } else {
        0.0
    };
    r.confident = r.verdict == Verdict::Grid && r.confidence >= CONFIDENT;
    if r.verdict == Verdict::Grid && !r.confident {
        let mut why = Vec::new();
        if f_contrast < CONFIDENT {
            why.push(format!("contrast {:.1} dB", r.contrast_db));
        }
        if f_bound < CONFIDENT {
            why.push(format!("boundary gain {:.2}", r.boundary_gain));
        }
        if f_amb < CONFIDENT {
            why.push(format!(
                "{:.1} % ambiguous cells",
                100.0 * r.ambiguous_fraction
            ));
        }
        if f_len < CONFIDENT {
            why.push(format!("only {} symbols", r.symbols));
        }
        if r.positions < 3 {
            why.push(format!("only {} grid positions", r.positions));
        }
        r.warnings.push(format!("weak grid: {}", why.join(", ")));
    }
}

/// The matrix as a table: `symbol,time_s,` then one column per grid position (header: its
/// frequency, Hz, rounded to 0.001 Hz) holding the level (dB re the median on level) or
/// on/off (1/0).
pub fn matrix_table(r: &MultitoneResult, sample_rate: f64, levels: bool) -> crate::export::Table {
    use crate::export::num;
    let mut header = vec!["symbol".to_string(), "time_s".to_string()];
    header.extend(r.tone_freqs.iter().map(|&f| format!("{f:.3}")));
    let names: Vec<&str> = header.iter().map(String::as_str).collect();
    let mut t = crate::export::Table::new(&names);
    let nc = r.columns();
    for k in 0..r.symbols {
        let mut row = vec![k.to_string(), num(r.symbol_start(k) / sample_rate)];
        for c in 0..nc {
            row.push(if levels {
                num(f64::from(r.levels_db[k * nc + c]))
            } else {
                u8::from(r.on[k * nc + c]).to_string()
            });
        }
        t.push(row);
    }
    t
}

/// The tone histogram (#31) as a table: `freq_hz,count,fraction` per grid position.
pub fn tone_histogram_table(r: &MultitoneResult) -> crate::export::Table {
    use crate::export::num;
    let mut t = crate::export::Table::new(&["freq_hz", "count", "fraction"]);
    let n = r.symbols.max(1) as f64;
    for (f, &c) in r.tone_freqs.iter().zip(&r.tone_counts) {
        t.push(vec![num(*f), c.to_string(), num(c as f64 / n)]);
    }
    t
}

#[cfg(test)]
mod tests;
