//! FSK-2 (D-1…D-4) and universal MFSK (D-10…D-14) demodulators working on a discriminator
//! output (the phase detector's WF document, or any real WF signal).
//!
//! # Timing modes ([`TimingMode`])
//! * **Phase** (auto phase on, `track` off — the default, SA's `A`): the Br entered is taken as
//!   correct and only the best sampling instant is found, by two Brent searches maximising
//!   the mean absolute soft value at the instants ([`super::phase_search`]). A wrong Br then
//!   shows as level lines that slope and cross in the level display.
//! * **Track** (auto phase and `track` on): the Br tracking below.
//! * **Manual**: the phase (coarse slider + fine phase) at the entered Br.
//!
//! # Br tracking ([`symbol_timing`], `track` on)
//! The magnitude of the derivative `d[n] = |x[n+1] − x[n−1]|` is a train of pulses at the
//! symbol boundaries (present whenever the level changes, absent in runs). Its spectral line
//! at Br carries the boundary phase: per block of 64 symbols
//! `c_j = Σ d[n]·e^{−j2π·Br·n/sr}` and `φ_j = arg c_j` put the boundaries at
//! `n = (k − φ_j/2π)·sr/Br`. Long runs (no transitions) only make `|c_j|` small; they do not
//! bias it, so the timing is robust to idle runs at the start of a message.
//! * **Br error**: a coarse search (±2 %, 8-symbol blocks) and a fine one (±Br/256 around it,
//!   64-symbol blocks) find the clock offset δ as the peak of `Σ_seg |Σ_j c_j e^{−j2πδt_j}|²`
//!   (zero-padded FFTs + golden-section refinement); the stage-2 timing at the entered and at
//!   the corrected rate are compared and the stronger clock line wins.
//! * **Bursts and gaps**: each block's line-to-noise ratio `q_j` (the line against the
//!   derivative's spectrum at 0.7 and 1.3·Br, ≈ 1 for noise) decides whether it carries a
//!   clock (`q ≥ 3`); runs of such blocks are **segments** (packets) timed independently, so
//!   a whole record with silent gaps re-acquires every packet. (When the per-block line is
//!   weak everywhere — C4FM — the whole record as one segment is used if its line is
//!   stronger.)
//! * Inside a segment the block phases are unwrapped (a slowly following reference, no cycle
//!   slips), smoothed with an `|c_j|`-weighted triangular window whose half-width (4…256
//!   blocks) follows the measured block phase noise (timing jitter ≤ 1 % of a symbol), and
//!   interpolated linearly between block centres; between segments the nearer one holds.
//! * **Lock**: the clock line after the correction, `Σ_seg |Σ c_j|²` against the noise
//!   reference next to the line, ≥ 12 dB ([`LOCK_DB`]); otherwise "clock line weak: check
//!   Br" is shown.
//!
//! Without auto phase the boundaries are at `(k + phase)·sr/Br` (coarse slider + fine phase,
//! D-2). The decision instants are the symbol centres, boundary + ½ symbol (+ the fine
//! phase in auto mode too).
//!
//! # Decisions
//! A symbol is decided on the mean of the (rectified) signal over the central `integrate`
//! symbols around its instant (integrate-and-dump; default ½ symbol for FSK-2 — a matched
//! filter for flat levels, ≈ 1 dB better than a point sample — and a point sample for MFSK,
//! where the window would average in the transitions of close levels; [`default_integrate`]).
//! The level display (D-3: level statistics, sync histogram, eye) always shows point samples,
//! i.e. the true levels at the sync instant.
//!
//! *FSK-2*: above the decision line (threshold, default midway between the markers) = 1
//! (D-3). *MFSK*: the nearest of `M` level lines (2…256), equally spaced between the two
//! markers on the extreme levels by default or individually placed (D-10); the extreme
//! levels capture everything beyond them (D-11). Symbol 0 is the lowest level.
//!
//! # Double half-wave detector (D-4)
//! For "stressed" (voltage-type) FSK and C4FM the signal can be rectified about a centre `c`,
//! `y = |x − c|`: the symmetric levels ±1, ±3 of C4FM fold into an inner and an outer level,
//! which makes the four levels and the clock easier to judge in the eye / level display; the
//! demodulator then decides on `y`. `c` lives in the raw domain and is frozen when the
//! detector is switched on ([`FskDemodParams::set_rectify`]: the midpoint of the markers);
//! the markers, level lines and threshold then live in the folded domain, so moving them
//! never moves `c`.
//!
//! # Bits (D-12, D-14)
//! [`map_symbols`]: invert (`s → M−1−s`), differential (`(s_k − s_{k−1}) mod M`), Gray or
//! natural binary, or a custom map per symbol (e.g. APCO-25 C4FM, [`APCO25_MAP`]); the codes
//! go to the code map (default 32 symbols) or HEX with `x` ([`format_bits`]). [`run_stats`] is
//! the inversion check (run lengths of 0s and 1s).

use rayon::prelude::*;
use sa_core::{Selection, Signal};
use sa_dsp::progress::{Cancelled, Progress};
use sa_dsp::resample::ResampleError;
use serde::{Deserialize, Serialize};

use super::histogram::Histogram;
use crate::ops::OpError;
use crate::phaseplane::bits::{BitFormat, CODE_MAP, CODE_MAP_64};

/// Most levels of the universal MFSK demodulator.
pub const MAX_LEVELS: u32 = 256;
/// Symbols per timing block.
pub const TIMING_BLOCK: usize = 64;
/// Smallest half-width (blocks) of the smoothing of the block phases.
pub const SMOOTH_BLOCKS: usize = 4;
/// Largest half-width (blocks) of the smoothing of the block phases.
pub const MAX_SMOOTH_BLOCKS: usize = 256;
/// Eye traces kept (D-3, D-13).
pub const EYE_TRACES: usize = 400;
/// Points per symbol of an eye trace.
pub const EYE_PPS: usize = 32;

/// Parameters of the FSK-2 / MFSK demodulator.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FskDemodParams {
    /// Symbol rate, Bd.
    pub br: f64,
    /// Number of levels M (2 = FSK-2).
    pub levels: u32,
    /// Marker on the lowest level (value units).
    pub lo: f64,
    /// Marker on the highest level.
    pub hi: f64,
    /// Individual level lines (ascending, `levels` entries); `None` → equally spaced.
    pub level_lines: Option<Vec<f64>>,
    /// FSK-2 decision line; `None` → midway between the markers.
    pub threshold: Option<f64>,
    /// Automatic phase synchronization (default on): SA's `A`, the best sampling instant at
    /// the entered Br ([`TimingMode::Phase`]); with [`FskDemodParams::track`] the Br is
    /// tracked too.
    pub auto_phase: bool,
    /// Manual clock phase: position of a symbol boundary, in symbols (0…1) from the start of
    /// the record (used without auto phase).
    pub phase: f64,
    /// Fine phase offset of the decision instant, symbols (±0.5).
    pub fine: f64,
    /// Double half-wave detector (D-4): decide on `|x − c|`; the markers, level lines and
    /// threshold are then in the folded domain.
    pub rectify: bool,
    /// Centre `c` of the double half-wave detector (raw domain). `None` → the midpoint of the
    /// markers at the moment rectification is switched on ([`FskDemodParams::set_rectify`]
    /// freezes it); moving the folded markers never moves it.
    #[serde(default)]
    pub rect_centre: Option<f64>,
    /// Integrate-and-dump window around the decision instant, symbols (0 = point sample);
    /// decisions only — the level display always uses point samples. Default
    /// ([`default_integrate`]): 0.5 for FSK-2 (a matched filter for flat levels, ≈ 1 dB less
    /// implementation loss than a point sample), 0 for MFSK (the window averages in the
    /// transitions of close levels: MFSK-128 at 32 dB gets an error floor of 1 %). Raised-
    /// cosine 4-level FSK (C4FM) gains from 0.5 at low SNR (SER 0.10 → 0.04 at 16 dB).
    #[serde(default)]
    pub integrate: f64,
    /// Track the symbol rate (the FSK dem's `Track` check box, CLI `--track`; off by default,
    /// also in older sessions): with `auto_phase`, the clock line with a Br search over ±2 %
    /// and segment-by-segment timing ([`symbol_timing_with`]). Off (with `auto_phase`): SA's
    /// `A` — only the sampling instant is found, at the entered Br ([`TimingMode`]). Without
    /// `auto_phase` it has no effect (the manual phase).
    #[serde(default)]
    pub track: bool,
}

/// Default integrate-and-dump window for `levels` levels, symbols: 0.5 for FSK-2, 0 for MFSK.
pub fn default_integrate(levels: u32) -> f64 {
    if levels == 2 {
        DEFAULT_INTEGRATE_FSK2
    } else {
        0.0
    }
}

/// Default integrate-and-dump window of FSK-2, symbols.
pub const DEFAULT_INTEGRATE_FSK2: f64 = 0.5;

impl FskDemodParams {
    /// Defaults for `levels` levels between `lo` and `hi` at `br`.
    pub fn new(br: f64, levels: u32, lo: f64, hi: f64) -> FskDemodParams {
        FskDemodParams {
            br,
            levels,
            lo,
            hi,
            level_lines: None,
            threshold: None,
            auto_phase: true,
            phase: 0.0,
            fine: 0.0,
            rectify: false,
            rect_centre: None,
            integrate: default_integrate(levels),
            track: false,
        }
    }

    /// How the decision instants are found: the manual phase without `auto_phase` (a phase
    /// set by hand always wins), Br tracking with `auto_phase` and `track`, else SA's
    /// phase-only `A`. (The FSK dem window ticks the auto phase when Track is ticked, and
    /// unticks Track with it.)
    pub fn timing_mode(&self) -> TimingMode {
        match (self.auto_phase, self.track) {
            (false, _) => TimingMode::Manual,
            (true, true) => TimingMode::Track,
            (true, false) => TimingMode::Phase,
        }
    }

    /// Switch the double half-wave detector on (freezing its centre at the midpoint of the
    /// current, raw-domain markers and moving the markers to the folded domain: 0 and half
    /// the marker span) or off (restoring the raw markers around the centre).
    pub fn set_rectify(&mut self, on: bool) {
        if on == self.rectify {
            return;
        }
        let (lo, hi) = (self.lo.min(self.hi), self.lo.max(self.hi));
        if on {
            let c = self.rect_centre.unwrap_or(0.5 * (lo + hi));
            self.rect_centre = Some(c);
            self.lo = 0.0;
            self.hi = 0.5 * (hi - lo);
        } else {
            let c = self.rect_centre.unwrap_or(0.0);
            self.lo = c - hi;
            self.hi = c + hi;
        }
        self.level_lines = None;
        self.threshold = None;
        self.rectify = on;
    }

    /// Centre of the double half-wave detector (raw domain): the frozen `rect_centre`, or the
    /// midpoint of the markers when it was never set.
    pub fn rect_centre(&self) -> f64 {
        self.rect_centre.unwrap_or(0.5 * (self.lo + self.hi))
    }

    /// The level lines in use (ascending).
    pub fn lines(&self) -> Vec<f64> {
        let m = self.levels.clamp(2, MAX_LEVELS) as usize;
        if let Some(l) = &self.level_lines
            && l.len() == m
        {
            let mut v = l.clone();
            v.sort_by(f64::total_cmp);
            return v;
        }
        let (a, b) = (self.lo.min(self.hi), self.lo.max(self.hi));
        (0..m)
            .map(|k| a + (b - a) * k as f64 / (m - 1) as f64)
            .collect()
    }

    /// Default FSK-2 decision line: midway between the markers.
    pub fn centre(&self) -> f64 {
        0.5 * (self.lo + self.hi)
    }

    /// Check the parameters against a signal.
    pub fn check(&self, sr: f64) -> Result<(), String> {
        if !(self.br.is_finite() && self.br > 0.0) {
            return Err("enter Br (symbol rate) first".into());
        }
        if self.br > MAX_BR_RATIO * sr {
            return Err(format!(
                "Br {} Bd is above 0.6 × the sample rate: resample up first",
                self.br
            ));
        }
        if !(2..=MAX_LEVELS).contains(&self.levels) {
            return Err(format!("the number of levels must be 2…{MAX_LEVELS}"));
        }
        if !(self.lo.is_finite() && self.hi.is_finite()) || self.lo == self.hi {
            return Err("put the two markers on the extreme levels".into());
        }
        Ok(())
    }
}

/// Symbol timing of a discriminator signal.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Timing {
    /// Boundary phase at the start of the fragment, in symbols (0…1) relative to the start of
    /// the record (the coarse phase slider).
    pub phase: f64,
    /// Smoothed boundary phase (radians, unwrapped within a segment) at the block centres
    /// (sample indices): `(t, φ, segment)`.
    pub track: Vec<(f64, f64, usize)>,
    /// Effective symbol rate of the tracked phase, Bd.
    pub br_tracked: f64,
    /// Strength of the clock line after the Br correction (blocks with a clock line only):
    /// `Σ_seg |Σ c_j|²` relative to the derivative's power next to the line (0.7 / 1.3·Br),
    /// dB.
    pub line_db: f64,
    /// The clock line is clear (≥ [`LOCK_DB`]): the timing can be trusted. Otherwise the UI
    /// and CLI warn "clock line weak: check Br".
    pub locked: bool,
    /// Number of signal segments (bursts separated by gaps / idle) timed independently.
    pub segments: usize,
    /// Near 2 samples per symbol: the mirror rate Fd − Br fits the samples as well as the rate
    /// found (aliased keying, or a fragment too short for the two timings to drift apart), so
    /// the timing follows the entered Br and is reported as not locked. The UI and CLI say so
    /// instead of "clock line weak".
    #[serde(default)]
    pub mirror_ambiguous: bool,
    /// SA-style auto phase ([`TimingMode::Phase`], [`super::phase_search`]): the eye contrast
    /// of the phase scan, `(max − min) / max` of the mean |soft value| over the sampling
    /// offsets (≈ 0.3…0.9 at the right Br, near 0 when a wrong Br smears the eye). `None` for
    /// the tracking and the manual timing.
    #[serde(default)]
    pub eye_contrast: Option<f64>,
}

/// How the decision instants are found ([`FskDemodParams::timing_mode`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TimingMode {
    /// Manual phase (`phase`, `fine`) at the entered Br.
    Manual,
    /// SA's `A`: the best sampling instant at the entered Br, which is taken as correct (no
    /// Br estimation; [`super::phase_search::phase_timing`]).
    Phase,
    /// Br tracking ([`symbol_timing_with`]): the clock line, a Br search over ±2 %, segment
    /// by segment (bursts), the phase following the transmitter's clock.
    Track,
}

impl TimingMode {
    /// Name used in the CLI's report and JSON (`manual`, `phase`, `track`).
    pub fn name(self) -> &'static str {
        match self {
            TimingMode::Manual => "manual",
            TimingMode::Phase => "phase",
            TimingMode::Track => "track",
        }
    }
}

/// Line strength (dB above the derivative's spectrum next to the line) above which the timing
/// counts as locked. Noise gives ≈ 0…6 dB (the δ search picks the largest), keyed data
/// 20…40 dB.
pub const LOCK_DB: f64 = 12.0;
/// Line-to-noise ratio of a 64-symbol block (the clock line at Br against the derivative's
/// spectrum at 0.7·Br and 1.3·Br; ≈ 1 for noise, ≫ 3 for keyed data) below which it carries
/// no clock (noise, silence or an idle run) and is left out of the timing.
pub const BLOCK_Q_MIN: f64 = 3.0;
/// Largest Br error found by the coarse search, relative.
pub const MAX_BR_ERROR: f64 = 0.02;
/// Symbols per block of the coarse Br search.
pub const COARSE_BLOCK: usize = 8;
/// Highest Br accepted by the demodulators, × the sample rate (≈ 1.67 samples per symbol).
/// A symbol rate just above Fd/2 (an I/Q record whose Br is about half its sample rate, the
/// phase detector's output at 2 samples per symbol) is demodulated without resampling: below
/// [`UPSAMPLE_BELOW_SPS`] the timing runs on an upsampled copy, and below [`SINC_BELOW_SPS`]
/// the values at the instants are band-limited (windowed-sinc) interpolations.
pub const MAX_BR_RATIO: f64 = 0.6;
/// Below this many samples per symbol the auto phase synchronization runs on the fragment
/// band-limited upsampled to at least [`UPSAMPLE_TO_SPS`] samples per symbol, and the
/// candidate timings (the entered Br, a grid over the ±2 % search, the coarse search's peak
/// and the mirror Fd − Br of each) are compared in the decision domain ([`eye_ratio`]).
/// At ≈ 2 samples per symbol the derivative's line at Br and its mirror at Fd − Br (the
/// conjugate, `2|Br − Fd/2|` apart) are both in the signal (the band above Fd/2 is folded),
/// so the line alone locked on either (an I/Q record at 48 kHz, 24 000.256 Bd: 23 999.746
/// tracked, 12 % of the instants slipped). At 4 samples per symbol and more the timing is the
/// direct one, unchanged.
pub const UPSAMPLE_BELOW_SPS: f64 = 4.0;
/// Eye ratio below which the timing on the copy counts as locked with a clock line 3 dB under
/// [`LOCK_DB`] (the decision domain confirms the weaker line).
pub const EYE_CONFIRM: f64 = 0.95;
/// Below this many samples per symbol the values at the decision instants are band-limited
/// (windowed-sinc, [`sa_dsp::sinc::sinc_at`]) interpolations instead of cubic ones.
pub const SINC_BELOW_SPS: f64 = 3.0;
/// Samples per symbol of the upsampled copy (at least): the ×`ceil(8/sps)` copy.
pub const UPSAMPLE_TO_SPS: f64 = 8.0;
/// Eye ratio ([`eye_ratio`]) below which the timing on the copy can count as locked: the right
/// timing of keyed data gives ≈ 0.5…0.95 (GMSK B·T 0.3, C4FM and bursts with noise gaps near
/// the top), a Br outside the search drifts through the symbols (≈ 0.98…1.02).
pub const EYE_LOCK: f64 = 0.97;

impl Timing {
    /// Boundary phase φ (radians) at sample `n`: linear inside a segment, the value of the
    /// nearer segment end between segments.
    pub fn phase_at(&self, n: f64) -> f64 {
        let j = self.track.partition_point(|p| p.0 <= n);
        self.phase_at_index(n, j)
    }

    /// [`Timing::phase_at`] with a cursor: `hint` is moved to the track index of `n` by
    /// stepping (O(1) for nearby calls in order: the decision instants of a long record).
    fn phase_at_hint(&self, n: f64, hint: &mut usize) -> f64 {
        let tr = &self.track;
        let mut j = (*hint).min(tr.len());
        while j < tr.len() && tr[j].0 <= n {
            j += 1;
        }
        while j > 0 && tr[j - 1].0 > n {
            j -= 1;
        }
        *hint = j;
        self.phase_at_index(n, j)
    }

    /// The phase at `n` with `j` = the number of track points at or before `n`.
    fn phase_at_index(&self, n: f64, j: usize) -> f64 {
        let tr = &self.track;
        match tr.len() {
            0 => 0.0,
            1 => tr[0].1,
            _ => {
                if j == 0 {
                    return tr[0].1;
                }
                if j >= tr.len() {
                    return tr[tr.len() - 1].1;
                }
                let (t0, p0, s0) = tr[j - 1];
                let (t1, p1, s1) = tr[j];
                if s0 != s1 {
                    return if n - t0 <= t1 - n { p0 } else { p1 };
                }
                p0 + (p1 - p0) * (n - t0) / (t1 - t0)
            }
        }
    }
}

/// Block sums `(centre, c, energy)` of the derivative magnitude at `rate` over blocks of
/// `blk` samples.
fn block_sums(x: &[f32], (a, b): (usize, usize), blk: usize, rate: f64, sr: f64) -> Vec<BlockSum> {
    let starts: Vec<usize> = (a..b.saturating_sub(2)).step_by(blk.max(1)).collect();
    starts
        .par_iter()
        .map(|&s0| {
            let s1 = (s0 + blk).min(b.saturating_sub(1));
            use rustfft::num_complex::Complex;
            // At the rate and, for the noise reference, at 0.7 and 1.3 × the rate (the
            // derivative of a keyed signal has lines at k·Br only).
            let rates = [rate, 0.7 * rate, 1.3 * rate];
            let mut acc = [Complex::new(0.0, 0.0); 3];
            // Recursive rotators, re-anchored every 1024 samples (f64).
            let mut n = s0.max(1);
            let rots: Vec<Complex<f64>> = rates
                .iter()
                .map(|r| Complex::from_polar(1.0, -std::f64::consts::TAU * r / sr))
                .collect();
            let mut e = 0.0;
            while n < s1 {
                let end = (n + 1024).min(s1);
                let mut ph: Vec<Complex<f64>> = rates
                    .iter()
                    .map(|&r| sa_dsp::spectral::phasor(n, -r, sr))
                    .collect();
                for i in n..end {
                    let d = (f64::from(x[i + 1]) - f64::from(x[i - 1])).abs();
                    e += d * d;
                    for k in 0..3 {
                        acc[k] += ph[k] * d;
                        ph[k] *= rots[k];
                    }
                }
                n = end;
            }
            // Noise reference power: the derivative's spectrum next to the line.
            let noise = (0.5 * (acc[1].norm_sqr() + acc[2].norm_sqr())).max(1e-18 * e);
            (0.5 * (s0 + s1) as f64, acc[0], e, noise)
        })
        .collect()
}

/// Auto phase synchronization (module docs) on `x[a..b]` (indices into the record). Below
/// [`UPSAMPLE_BELOW_SPS`] samples per symbol it runs on the fragment (and a margin) upsampled
/// to ≥ [`UPSAMPLE_TO_SPS`] samples per symbol by the band-limited resampler, the candidate
/// timings compared in the decision domain, the result mapped back to `x`'s samples;
/// otherwise directly on `x`. Not cancellable: see [`symbol_timing_with`].
pub fn symbol_timing(x: &[f32], range: (usize, usize), sr: f64, br: f64) -> Timing {
    // `no_progress` never cancels.
    symbol_timing_with(x, range, sr, br, &sa_dsp::no_progress)
        .unwrap_or_else(|_| symbol_timing_direct(x, range, sr, br))
}

/// [`symbol_timing`] with progress and cancellation (the upsampling below
/// [`UPSAMPLE_BELOW_SPS`] reports through `progress`). If the upsampled copy cannot be
/// allocated the timing runs on `x` itself and is reported as not locked (at ≈ 2 samples per
/// symbol the clock line and its mirror at Fd − Br cannot be told apart there).
pub fn symbol_timing_with(
    x: &[f32],
    range: (usize, usize),
    sr: f64,
    br: f64,
    progress: Progress<'_>,
) -> Result<Timing, Cancelled> {
    let sps = sr / br;
    let t = if sps < UPSAMPLE_BELOW_SPS && sps > 0.0 {
        let k = (UPSAMPLE_TO_SPS / sps).ceil() as usize;
        match timing_on_copy(x, range, sr, br, k, progress) {
            Ok(t) => t,
            Err(ResampleError::Cancelled) => return Err(Cancelled),
            Err(ResampleError::TooLarge { .. }) => {
                let mut t = symbol_timing_direct(x, range, sr, br);
                t.locked = false;
                t
            }
        }
    } else {
        symbol_timing_direct(x, range, sr, br)
    };
    if progress(1.0).is_break() {
        return Err(Cancelled);
    }
    Ok(t)
}

/// Samples kept on each side of a copied stretch for the upsampler's filter (at least; more if
/// the resampler's kernel reaches farther).
const UPSAMPLE_MARGIN: usize = 256;

/// Most symbols the candidate timings below [`UPSAMPLE_BELOW_SPS`] are compared on. A longer
/// fragment is represented by [`SELECT_WINDOWS`] evenly spread windows of
/// `SELECT_SYMBOLS / SELECT_WINDOWS` symbols each (15 minutes at 48 kHz and 2 samples per
/// symbol are 21.6 M symbols: comparing ~20 candidates on all of them took a minute and
/// gigabytes); the winner is then timed once over the whole fragment, upsampled block by block
/// ([`COPY_CHUNK`]), so time and memory stay bounded.
pub const SELECT_SYMBOLS: f64 = 200_000.0;
/// Windows of the candidate comparison on a long fragment (see [`SELECT_SYMBOLS`]): two keep
/// each window long enough (100 000 symbols) for a mirror rate to drift through the symbols.
pub const SELECT_WINDOWS: usize = 2;
/// Upsampling of the pass over a whole long fragment (≥ 3.3 samples per symbol from the
/// 1.67 of the Br limit).
const FULL_PASS_K: usize = 2;
/// Stopband attenuation of that pass's resampler, dB (the clock line is far above the
/// aliases; the default 100 dB filter is longer).
const FULL_PASS_ATTEN_DB: f64 = 60.0;
/// Copy samples per chunk of the block-wise upsampled pass over the whole fragment (4 MB of
/// `f32` per worker thread).
const COPY_CHUNK: usize = 1 << 20;
/// Step of the candidate-rate grid over the ±2 % search, relative: 2·[`GRID_HALF`] + 1 rates,
/// each fine timing searching ±Br/256 (±0.39 %) around its rate, so the grid covers the
/// search without holes.
const GRID_STEP: f64 = 0.005;
/// Grid rates on each side of the entered Br (±[`GRID_HALF`]·[`GRID_STEP`] = ±2 %).
const GRID_HALF: i32 = 4;
/// Candidates "as good" as the most open eye: eye within this fraction of the best eye's
/// contrast `1 − eye` (a rate and its mirror near Fd/2 differ by ≈ 0.01; a drifting rate is
/// ≈ 1).
const EYE_BAND: f64 = 0.2;
/// … and clock line within this many dB of the strongest of them (the mirror's line is as
/// strong as the rate's; a grid rate that slid onto a side peak is several dB weaker).
const LINE_BAND_DB: f64 = 1.5;
/// Candidates whose clock line is more than this many dB under the strongest candidate's take
/// no part in the selection: a rate and its mirror have lines alike, while a spurious rate
/// whose eye looks open by chance (C4FM, whose eye ratio stays near 0.9…0.95 at any timing)
/// has a line ≥ 10 dB weaker.
const LINE_FLOOR_DB: f64 = 6.0;
/// Two rates are the same timing when their instants drift apart by less than this many
/// symbols over the stretch compared (the tracked rates of one timing differ by a fraction of
/// that).
const SAME_RATE_DRIFT: f64 = 0.1;
/// Candidates within this fraction of `|mirror − winner|` of the mirror rate count as the
/// winner's mirror.
const NEAR_MIRROR: f64 = 0.25;
/// The mirror is ruled out by an eye worse than the winner's by more than this fraction of the
/// winner's contrast `1 − eye` …
const MIRROR_EYE_CONTRAST: f64 = 0.25;
/// … or by a clock line this many dB weaker.
const MIRROR_LINE_DB: f64 = 3.0;
/// Mirror-ambiguous result: a line farther from the followed candidate's rate than one
/// resolution cell is taken only with this much more power (1.8 dB; a candidate between two
/// beating lines sees ≈ 0.55 of a line's power, a noise peak next to C4FM's weak line much
/// less than the line).
const AMBIGUOUS_WIDE_GAIN: f64 = 1.5;
/// Mirror-ambiguous result: the searches for the followed line stay within this fraction of
/// the distance to the mirror on the mirror's side (its line must not be reached).
const AMBIGUOUS_TOWARD_MIRROR: f64 = 0.45;
/// Drift (symbols over a segment) between the rate found and its mirror from which their clock
/// lines are resolved (the first sinc null of a segment's coherent sum is at 1 symbol).
const MIRROR_RESOLVE_DRIFT: f64 = 2.0;
/// With the eye clearly open ([`EYE_CONFIRM`]) the clock line may be this many dB under
/// [`LOCK_DB`] (C4FM's α 0.2 clock line is ≈ 12 dB at any rate).
const CONFIRM_LINE_DB: f64 = 3.0;
/// [`instants_agree`]: share of the first timing's instants with one of the second's within
/// [`AGREE_TOL`] symbol (a real rival drifting through the symbols: ≈ 30 %).
const AGREE_SHARE: f64 = 0.6;
/// [`instants_agree`]: distance of agreeing instants, symbols.
const AGREE_TOL: f64 = 0.15;
/// Instants sampled (evenly spread) by [`eye_ratio`] and [`instants_agree`].
const EYE_SAMPLES: usize = 20_000;

/// The stretch of `x[a..b]` (and a margin) upsampled ×`k`: the copy and its first sample's
/// index in `x` (`ca`); sample `m` of the copy is at `ca + m/k` of `x`, i.e. at sample
/// `ca·k + m` of the whole record upsampled (the "global" copy samples the timings on the copy
/// use).
struct UpCopy {
    y: Vec<f32>,
    ca: usize,
    k: usize,
}

impl UpCopy {
    fn new(
        x: &[f32],
        (a, b): (usize, usize),
        k: usize,
        rs: &sa_dsp::resample::Resampler,
        margin: usize,
        progress: Progress<'_>,
    ) -> Result<UpCopy, ResampleError> {
        let ca = a.saturating_sub(margin);
        let cb = b.saturating_add(margin).min(x.len());
        let y = rs.try_process_real(&x[ca..cb], progress)?;
        Ok(UpCopy { y, ca, k })
    }

    /// Index in the copy of `x`'s (fractional) sample `t`.
    fn pos(&self, t: f64) -> f64 {
        (t - self.ca as f64) * self.k as f64
    }

    /// Block sums ([`block_sums`]) of the copy over `x`'s `[a, b)`, in global copy samples.
    fn block_sums(&self, (a, b): (usize, usize), blk: usize, rate: f64, srk: f64) -> Vec<BlockSum> {
        let off = self.ca * self.k;
        let ya = (a * self.k - off).min(self.y.len());
        let yb = (b * self.k - off).min(self.y.len());
        shift_blocks(
            block_sums(&self.y, (ya, yb), blk, rate, srk),
            off,
            rate,
            srk,
        )
    }
}

/// Block sums of a stretch whose sample 0 is sample `off` of the whole: centres moved by `off`,
/// the line components turned to the whole's time origin.
fn shift_blocks(mut cs: Vec<BlockSum>, off: usize, rate: f64, sr: f64) -> Vec<BlockSum> {
    let p = sa_dsp::spectral::phasor(off, -rate, sr);
    for c in &mut cs {
        c.0 += off as f64;
        c.1 *= p;
    }
    cs
}

/// A timing in global copy samples (×`k`) in `x`'s samples (the phases are relative to the
/// same Br and the same time origin: only the sample indices scale).
fn copy_to_x(mut t: Timing, k: usize) -> Timing {
    for (tt, _, _) in &mut t.track {
        *tt /= k as f64;
    }
    t
}

/// The stretches of `[a, b)` the candidate timings are compared on ([`SELECT_SYMBOLS`]).
fn select_windows((a, b): (usize, usize), sps: f64) -> Vec<(usize, usize)> {
    if ((b - a) as f64) <= SELECT_SYMBOLS * sps {
        return vec![(a, b)];
    }
    let w = (SELECT_SYMBOLS / SELECT_WINDOWS as f64 * sps) as usize;
    let span = b - a;
    (0..SELECT_WINDOWS)
        .map(|i| {
            let c = a + span * (2 * i + 1) / (2 * SELECT_WINDOWS);
            let s = c.saturating_sub(w / 2).max(a);
            (s, (s + w).min(b))
        })
        .collect()
}

/// The stretches (`x`'s samples) of the signal: the segments of the coarse search's block
/// sums `cs` (global copy samples, blocks of `blk`; [`COARSE_Q_MIN`]), each ± half a block,
/// in `x`'s samples (÷`k`). Every candidate's eye is measured on the same stretches: the
/// instants in the gaps and idle runs between bursts, where any timing only holds its phase,
/// say nothing and would dilute the eye of keyed data.
fn signal_spans(cs: &[BlockSum], segs: &[Vec<usize>], blk: usize, k: usize) -> Vec<(f64, f64)> {
    let half = 0.5 * blk as f64;
    let mut spans: Vec<(f64, f64)> = segs
        .iter()
        .filter_map(|sg| {
            let (f, l) = (*sg.first()?, *sg.last()?);
            Some(((cs[f].0 - half) / k as f64, (cs[l].0 + half) / k as f64))
        })
        .collect();
    spans.sort_by(|p, q| p.0.total_cmp(&q.0));
    spans
}

/// The decision instants of `t` inside the windows and inside the signal's `spans`
/// ([`signal_spans`]), at most [`EYE_SAMPLES`] of them evenly spread, each with its window.
fn sampled_instants(
    t: &Timing,
    br: f64,
    sr: f64,
    windows: &[(usize, usize)],
    spans: &[(f64, f64)],
) -> Vec<(f64, usize)> {
    let mut inst: Vec<(f64, usize)> = Vec::new();
    for (wi, &w) in windows.iter().enumerate() {
        let mut j = 0;
        for n in decision_instants(t, br, sr, 0.0, w) {
            while j < spans.len() && spans[j].1 < n {
                j += 1;
            }
            if j < spans.len() && spans[j].0 <= n {
                inst.push((n, wi));
            }
        }
    }
    let stride = (inst.len() / EYE_SAMPLES).max(1);
    inst.into_iter().step_by(stride).collect()
}

/// Eye ratio of a timing (`x`'s samples) on the window copies: the spread (variance about the
/// mean) of the signal half a symbol after the decision instants over the spread at the
/// instants. At the symbol centres of keyed data the values sit on the levels (full spread);
/// half a symbol later, at the boundaries, they are between neighbours (about half the
/// spread): ≈ 0.2…0.6 for the right timing (smaller for sharper keying), ≈ 1 for a wrong Br
/// drifting through the symbols. The figure of merit of SA's Auto (the widest eye opening)
/// without the level lines. Only instants inside the signal's `spans` ([`signal_spans`]), at
/// most [`EYE_SAMPLES`].
fn eye_ratio(
    t: &Timing,
    br: f64,
    sr: f64,
    copies: &[(UpCopy, (usize, usize))],
    spans: &[(f64, f64)],
) -> f64 {
    let windows: Vec<(usize, usize)> = copies.iter().map(|c| c.1).collect();
    let inst = sampled_instants(t, br, sr, &windows, spans);
    if inst.len() < 2 {
        return 1.0;
    }
    let (mut s0, mut q0, mut s1, mut q1, mut n) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for &(t, wi) in &inst {
        let c = &copies[wi].0;
        let sps_k = sr / br * c.k as f64;
        let p = c.pos(t);
        let v0 = f64::from(cubic_at(&c.y, p));
        let v1 = f64::from(cubic_at(&c.y, p + 0.5 * sps_k));
        s0 += v0;
        q0 += v0 * v0;
        s1 += v1;
        q1 += v1 * v1;
        n += 1.0;
    }
    let var0 = q0 / n - (s0 / n).powi(2);
    let var1 = q1 / n - (s1 / n).powi(2);
    if var0 > 0.0 {
        (var1 / var0).max(0.0)
    } else {
        1.0
    }
}

/// The decision instants of `t1` and `t2` in the windows mostly coincide: at least
/// [`AGREE_SHARE`] of `t1`'s (at most [`EYE_SAMPLES`] checked, inside `spans`) have one
/// of `t2` within [`AGREE_TOL`] symbol — the two timings decide the same symbols (a rate and
/// its mirror within the tracking error of Fd/2; the instants in the gaps between bursts,
/// where the timing is held, may differ). A real rival drifts through the symbols: ≈ 30 %
/// within 0.15 symbol.
fn instants_agree(
    t1: &Timing,
    t2: &Timing,
    br: f64,
    sr: f64,
    windows: &[(usize, usize)],
    spans: &[(f64, f64)],
) -> bool {
    let i1 = sampled_instants(t1, br, sr, windows, spans);
    if i1.is_empty() {
        return false;
    }
    let tol = AGREE_TOL * sr / br;
    let mut close = 0usize;
    for &(t, wi) in &i1 {
        // The instants of t2 around t: from a stretch of ±2 symbols.
        let w = windows[wi];
        let lo = ((t - 2.0 * sr / br).floor().max(w.0 as f64)) as usize;
        let hi = ((t + 2.0 * sr / br).ceil() as usize + 2).min(w.1);
        if lo >= hi {
            continue;
        }
        if decision_instants(t2, br, sr, 0.0, (lo, hi))
            .iter()
            .any(|&u| (u - t).abs() <= tol)
        {
            close += 1;
        }
    }
    close as f64 >= AGREE_SHARE * i1.len() as f64
}

/// Block sums ([`block_sums`], global copy samples) of `x[a..b]` upsampled ×`k`, the copy made
/// block-wise in chunks of about [`COPY_CHUNK`] samples (each with its own margin): the same
/// sums as on one copy of the whole stretch, with bounded memory. Progress and cancellation
/// per chunk.
#[allow(clippy::too_many_arguments)]
fn chunked_block_sums(
    x: &[f32],
    (a, b): (usize, usize),
    k: usize,
    blk: usize,
    rate: f64,
    srk: f64,
    rs: &sa_dsp::resample::Resampler,
    margin: usize,
    progress: Progress<'_>,
) -> Result<Vec<BlockSum>, ResampleError> {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    let (ga, gb) = (a * k, b * k);
    if gb < ga + 3 {
        return Ok(Vec::new());
    }
    // The block starts of `block_sums` over [ga, gb): ga, ga + blk, … < gb − 2.
    let n_blocks = (gb - 2 - ga).div_ceil(blk);
    let per = (COPY_CHUNK / blk).max(1);
    let chunks: Vec<(usize, usize)> = (0..n_blocks)
        .step_by(per)
        .map(|j0| (j0, (j0 + per).min(n_blocks)))
        .collect();
    let done = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    let last = std::sync::Mutex::new(0.0f32);
    let parts: Result<Vec<Vec<BlockSum>>, ResampleError> = chunks
        .par_iter()
        .map(|&(j0, j1)| {
            if stop.load(Ordering::Relaxed) {
                return Err(ResampleError::Cancelled);
            }
            let g0 = ga + j0 * blk;
            // `block_sums` ends the last block at `end − 1` and reads up to that sample.
            let g1 = if j1 == n_blocks {
                gb
            } else {
                ga + j1 * blk + 1
            };
            let i0 = (g0.saturating_sub(1) / k).saturating_sub(margin);
            let i1 = (g1.div_ceil(k) + 1 + margin).min(x.len());
            let y = rs.try_process_real(&x[i0..i1], &sa_dsp::no_progress)?;
            let off = i0 * k;
            let cs = block_sums(&y, (g0 - off, (g1 - off).min(y.len())), blk, rate, srk);
            let d = done.fetch_add(1, Ordering::Relaxed) + 1;
            let f = d as f32 / chunks.len() as f32;
            let mut l = last.lock().unwrap_or_else(|e| e.into_inner());
            if f > *l {
                *l = f;
                if progress(f).is_break() {
                    stop.store(true, Ordering::Relaxed);
                    return Err(ResampleError::Cancelled);
                }
            }
            Ok(shift_blocks(cs, off, rate, srk))
        })
        .collect();
    Ok(parts?.concat())
}

/// Timing below [`UPSAMPLE_BELOW_SPS`], on copies upsampled ×`k` of the fragment (or of
/// [`SELECT_WINDOWS`] windows of a long one, [`SELECT_SYMBOLS`]): the stage-2 timing at a grid
/// over the ±2 % search around the entered Br ([`GRID_STEP`]; each searches ±Br/256), at the
/// coarse search's peak and at the mirror `Fd − Br` of each found rate inside the search
/// (rates closer than [`SAME_RATE_DRIFT`] to one already timed are skipped). The candidate
/// with the most open eye ([`eye_ratio`]) wins; among candidates as good ([`EYE_BAND`],
/// [`LINE_BAND_DB`]: near 2 samples per symbol a rate and its mirror can fit the samples
/// alike — the samples at the record's rate hold both, and only once the two timings have
/// drifted apart over the fragment does the eye tell them apart; with aliased keying, rect
/// FSK or C4FM, not even then), the one nearest to the entered Br (at the same distance, the
/// better eye; of those at its rate, the strongest line). Locked only with a clear clock line
/// ([`LOCK_DB`], or [`CONFIRM_LINE_DB`] less with the eye clearly open: [`EYE_CONFIRM`]), an
/// eye that is open at all ([`EYE_LOCK`]: no candidate fits when the Br is outside the search)
/// and the mirror ruled out: outside the search, a clearly worse eye or line
/// ([`MIRROR_EYE_CONTRAST`], [`MIRROR_LINE_DB`]), or so close that its instants stay within
/// [`SAME_RATE_DRIFT`] of the winner's over the fragment (estimated from the tracked rates, or
/// checked on the instants: [`instants_agree`]). A mirror as good is not ruled out by the
/// entered Br: the timing then follows the entered Br, reported as not locked and
/// [`Timing::mirror_ambiguous`]. On a long fragment the winner is timed once more over all of
/// it ([`chunked_block_sums`]).
fn timing_on_copy(
    x: &[f32],
    (a, b): (usize, usize),
    sr: f64,
    br: f64,
    k: usize,
    progress: Progress<'_>,
) -> Result<Timing, ResampleError> {
    use sa_dsp::progress::stage;
    let k = k.max(2);
    let srk = sr * k as f64;
    let sps = sr / br;
    let sps_k = srk / br;
    let rs =
        sa_dsp::resample::Resampler::new(sr, srk, &sa_dsp::resample::ResampleParams::default());
    let margin = UPSAMPLE_MARGIN.max(rs.reach().ceil() as usize + 8);
    let windows = select_windows((a, b), sps);
    let whole = windows.len() == 1;
    // Progress: the window copies, the candidates, then (long fragment) the pass over it all.
    let (p_copy, p_cand) = if whole { (0.6, 1.0) } else { (0.1, 0.35) };
    let copies: Vec<(UpCopy, (usize, usize))> = {
        let n = windows.len() as f32;
        let mut v = Vec::with_capacity(windows.len());
        for (i, &w) in windows.iter().enumerate() {
            let p = stage(progress, p_copy * i as f32 / n, p_copy * (i + 1) as f32 / n);
            v.push((UpCopy::new(x, w, k, &rs, margin, &p)?, w));
        }
        v
    };
    // Length of the stretches compared (the longest window), x's samples: drifts over it.
    let wlen = windows.iter().map(|w| w.1 - w.0).max().unwrap_or(0) as f64;
    let blk = ((TIMING_BLOCK as f64 * sps_k).round() as usize).max(16);
    let windows_timing = |br1: f64| -> Timing {
        let parts: Vec<Vec<BlockSum>> = copies
            .iter()
            .map(|(c, w)| c.block_sums(*w, blk, br1, srk))
            .collect();
        // Carried to the ends at its rate (see [`extend_track`]): the eye must judge the
        // timing that will be used.
        let mut t = copy_to_x(
            fine_timing_blocks(&parts, blk, srk, br, br1 - br, windows[0].0 * k, None),
            k,
        );
        extend_track(&mut t, (windows[0].0, windows[windows.len() - 1].1), br, sr);
        t
    };
    // Coarse search (as in the direct timing) on the windows.
    let blk1 = ((COARSE_BLOCK as f64 * sps_k).round() as usize).max(8);
    let (cs1, segs1) = {
        let parts: Vec<Vec<BlockSum>> = copies
            .iter()
            .map(|(c, w)| c.block_sums(*w, blk1, br, srk))
            .collect();
        joined_segments(&parts, COARSE_Q_MIN)
    };
    let d1 = clock_offset(&cs1, &segs1, blk1 as f64, srk, MAX_BR_ERROR * br);
    let spans = signal_spans(&cs1, &segs1, blk1, k);
    let mut rates: Vec<f64> = (-GRID_HALF..=GRID_HALF)
        .map(|i| br * (1.0 + GRID_STEP * f64::from(i)))
        .collect();
    if d1.abs() > 1e-9 * br {
        rates.push(br + d1);
    }
    // The reach of the candidates: the ±2 % grid, each searching ±Br/256 more.
    let in_search = |r: f64| (r - br).abs() <= (MAX_BR_ERROR + 1.0 / 256.0) * br;
    // Rate difference whose instants drift [`SAME_RATE_DRIFT`] symbols over the windows.
    let same_rate = SAME_RATE_DRIFT * sr / wlen.max(1.0);
    let n_runs = (2 * rates.len()) as f32;
    let done = std::sync::atomic::AtomicUsize::new(0);
    let p_runs = stage(progress, p_copy, p_cand);
    let run = |rates: &[f64]| -> Result<Vec<(Timing, f64)>, ResampleError> {
        rates
            .par_iter()
            .map(|&r| {
                let t = windows_timing(r);
                let e = eye_ratio(&t, br, sr, &copies, &spans);
                let d = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                if p_runs(d as f32 / n_runs).is_break() {
                    return Err(ResampleError::Cancelled);
                }
                Ok((t, e))
            })
            .collect()
    };
    let mut cands = run(&rates)?;
    // The mirrors of the rates found, where they fall inside the search and no candidate is
    // at that rate already (each run once).
    let mut mirrors: Vec<f64> = Vec::new();
    for m in cands.iter().map(|(t, _)| sr - t.br_tracked) {
        if in_search(m)
            && !cands
                .iter()
                .any(|(t, _)| (t.br_tracked - m).abs() < same_rate)
            && !mirrors.iter().any(|&q| (q - m).abs() < same_rate)
        {
            mirrors.push(m);
        }
    }
    cands.extend(run(&mirrors)?);
    // The most open eye; among the candidates as good, the one nearest to the entered Br.
    // Only candidates with a credible clock line take part ([`LINE_FLOOR_DB`]).
    let l_all = cands
        .iter()
        .map(|c| c.0.line_db)
        .fold(f64::NEG_INFINITY, f64::max);
    let credible = |c: &(Timing, f64)| c.0.line_db >= l_all - LINE_FLOOR_DB;
    let e_min = cands
        .iter()
        .filter(|c| credible(c))
        .map(|c| c.1)
        .fold(f64::INFINITY, f64::min);
    let e_tol = e_min + EYE_BAND * (1.0 - e_min).max(0.0);
    let l_max = cands
        .iter()
        .filter(|c| c.1 <= e_tol && credible(c))
        .map(|c| c.0.line_db)
        .fold(f64::NEG_INFINITY, f64::max);
    let good: Vec<usize> = (0..cands.len())
        .filter(|&i| {
            credible(&cands[i]) && cands[i].1 <= e_tol && cands[i].0.line_db >= l_max - LINE_BAND_DB
        })
        .collect();
    let dist = |i: usize| (cands[i].0.br_tracked - br).abs();
    let d_min = good.iter().map(|&i| dist(i)).fold(f64::INFINITY, f64::min);
    // At the same distance (a Br entered at Fd/2 exactly: the rate and its mirror), the better
    // eye.
    let nearest = good
        .iter()
        .copied()
        .filter(|&i| dist(i) <= d_min + same_rate)
        .min_by(|&i, &j| cands[i].1.total_cmp(&cands[j].1))
        .unwrap_or(0);
    // Of the candidates at the same rate, the strongest line.
    let r0 = cands[nearest].0.br_tracked;
    let best = good
        .iter()
        .copied()
        .filter(|&i| (cands[i].0.br_tracked - r0).abs() < same_rate)
        .max_by(|&i, &j| cands[i].0.line_db.total_cmp(&cands[j].0.line_db))
        .unwrap_or(nearest);
    let (mut t, eye) = cands.swap_remove(best);
    let t_line = t.line_db;
    // The winner's mirror among the candidates (rates near Fd − Br_tracked).
    let m_rate = sr - t.br_tracked;
    let drift = (m_rate - t.br_tracked).abs() * (b - a) as f64 / sr;
    let near_m = NEAR_MIRROR * (m_rate - t.br_tracked).abs();
    let mirror_relevant = in_search(m_rate) && drift >= SAME_RATE_DRIFT;
    let mirror_cands_out = cands
        .iter()
        .filter(|(m, _)| (m.br_tracked - m_rate).abs() < near_m)
        .all(|(m, e)| {
            *e > eye + MIRROR_EYE_CONTRAST * (1.0 - eye)
                || m.line_db < t.line_db - MIRROR_LINE_DB
                || instants_agree(&t, m, br, sr, &windows, &spans)
        });
    // Block sums at any rate over what the final timing covers: the window copies (fragment
    // compared whole), or the whole long fragment upsampled block-wise ×[`FULL_PASS_K`] (the
    // clock line needs no more: its mirror about the copy's Fd/2 is ≥ 2.4·Br away) with a
    // shorter filter. `(sums, blocks of, copy rate, upsampling, start)`.
    let kf = if whole { k } else { FULL_PASS_K };
    let srkf = sr * kf as f64;
    let blkf = if whole {
        blk
    } else {
        ((TIMING_BLOCK as f64 * srkf / br).round() as usize).max(16)
    };
    let rsf = sa_dsp::resample::Resampler::new(
        sr,
        srkf,
        &sa_dsp::resample::ResampleParams {
            cutoff: 0.9,
            atten_db: FULL_PASS_ATTEN_DB,
        },
    );
    let marginf = UPSAMPLE_MARGIN.max(rsf.reach().ceil() as usize + 8);
    // Progress of the passes over the long fragment: the winner's, then (only when needed)
    // the mirror's and the followed line's (mirror-ambiguous).
    let pass_stage = |i: usize| {
        let w = (1.0 - p_cand) / 3.0;
        stage(progress, p_cand + w * i as f32, p_cand + w * (i + 1) as f32)
    };
    let sums_at = |r: f64, pass: usize| -> Result<Vec<Vec<BlockSum>>, ResampleError> {
        if whole {
            Ok(copies
                .iter()
                .map(|(c, w)| c.block_sums(*w, blk, r, srk))
                .collect())
        } else {
            let p = pass_stage(pass);
            Ok(vec![chunked_block_sums(
                x,
                (a, b),
                kf,
                blkf,
                r,
                srkf,
                &rsf,
                marginf,
                &p,
            )?])
        }
    };
    // The winner over what the final timing covers (`rate`); on a long fragment its timing
    // over all of it, the fine search kept off the mirror (the copy of aliased keying has its
    // line too: over the whole fragment it may be the stronger one).
    let rate = t.br_tracked;
    let parts = sums_at(rate, 0)?;
    if !whole {
        let reach = 0.4 * (m_rate - rate).abs();
        t = copy_to_x(
            fine_timing_blocks(&parts, blkf, srkf, br, rate - br, a * kf, Some(reach)),
            kf,
        );
    }
    let (cs, segs) = joined_segments(&parts, BLOCK_Q_MIN);
    // Aliased keying (rectangular FSK, C4FM: the phase detector's output reaches beyond Fd/2)
    // leaves a clock line at the mirror rate in the copy too, as strong as the true one: the
    // tracked clock then beats between the two (half-symbol jumps every 1/|Br − mirror|) and
    // neither the eye nor the instants tell them apart. Where a segment is long enough for the
    // two lines to be resolved (their timings drift [`MIRROR_RESOLVE_DRIFT`] symbols apart),
    // the mirror's line, measured on block sums taken at the mirror rate itself (a line far
    // from a block sum's rate is attenuated by the block: sinc² of its drift over a block),
    // must be clearly weaker ([`MIRROR_LINE_DB`]); a band-limited pulse (GMSK) has no line
    // there. The grouping (as in [`fine_timing_blocks`]): the segments or each stretch whole,
    // whichever has the stronger line.
    let all = stretch_groups(&parts);
    // The strongest line near `c` (searched ±`w` Hz) in block sums `cs` taken at `base`,
    // grouped by `g`: (power, frequency).
    let peak = |cs: &[BlockSum], g: &[Vec<usize>], base: f64, c: f64, w: f64| {
        (-16..=16)
            .map(|i| {
                let f = c + w * f64::from(i) / 16.0;
                (seg_power(cs, g, f - base, srkf), f)
            })
            .fold((0.0f64, c), |a, b| if b.0 > a.0 { b } else { a })
    };
    let longest = |g: &[Vec<usize>]| {
        g.iter()
            .filter_map(|sg| Some(cs[*sg.last()?].0 - cs[*sg.first()?].0 + blkf as f64))
            .fold(0.0f64, f64::max)
    };
    // Search width: ±half the distance to the mirror, at most ±4 resolution cells (the rate of
    // a timing between two beating lines is on neither; a short burst's rate is rough).
    let width =
        |g: &[Vec<usize>]| (0.5 * (m_rate - rate).abs()).min(4.0 * srkf / longest(g).max(1.0));
    let segs = if peak(&cs, &all, rate, rate, width(&all)).0
        > peak(&cs, &segs, rate, rate, width(&segs)).0
    {
        all
    } else {
        segs
    };
    // The line found and its mirror: resolved when their timings drift
    // [`MIRROR_RESOLVE_DRIFT`] symbols apart over the longest segment; then the mirror's line
    // must be clearly weaker.
    let cell = srkf / longest(&segs).max(1.0);
    let (p1, f1) = peak(&cs, &segs, rate, rate, width(&segs));
    let seg_drift = (2.0 * f1 - sr).abs() / cell;
    // Block sums at the mirror of the line found (same blocks: the same grouping applies).
    let m1 = sr - f1;
    let mirror_line_out = !mirror_relevant || seg_drift < MIRROR_RESOLVE_DRIFT || {
        let c = joined_segments(&sums_at(m1, 1)?, BLOCK_Q_MIN).0;
        let (pm, _) = peak(&c, &segs, m1, m1, 0.5 * cell);
        10.0 * (p1 / pm.max(1e-300)).log10() >= MIRROR_LINE_DB
    };
    let mirror_out = !mirror_relevant || (mirror_cands_out && mirror_line_out);
    // The eye is a second witness: with it clearly open the line may be weaker.
    let line_ok =
        t.line_db >= LOCK_DB || (t.line_db >= LOCK_DB - CONFIRM_LINE_DB && eye < EYE_CONFIRM);
    // The eye must be open at all where the mirror is a rival; elsewhere a clear clock line
    // suffices, as in the direct timing (C4FM's eye stays near 1 at any timing).
    let eye_ok = eye < EYE_LOCK || (!mirror_relevant && t.line_db >= LOCK_DB);
    t.locked = line_ok && eye_ok && mirror_out;
    if !mirror_out {
        // The rate and its mirror fit alike: follow the entered Br — of the winner's rate and
        // its mirror, the one nearer to it (midway: the one with the stronger candidate), at
        // the rate of the strongest candidate timed near it, refined on block sums taken there, each segment holding the phase of
        // its coherent clock line; no rate tracking that could beat between the two lines.
        let m_w = sr - rate;
        let near_t = NEAR_MIRROR * (m_w - rate).abs();
        let strongest = |target: f64| {
            cands
                .iter()
                .filter(|c| credible(c) && (c.0.br_tracked - target).abs() < near_t)
                .map(|c| (c.0.line_db, c.0.br_tracked))
                .chain(std::iter::once((
                    if target == rate {
                        t_line
                    } else {
                        f64::NEG_INFINITY
                    },
                    target,
                )))
                .fold(
                    (f64::NEG_INFINITY, target),
                    |a, b| if b.0 > a.0 { b } else { a },
                )
        };
        let (la, ra) = strongest(rate);
        let (lb, rb) = strongest(m_w);
        let (da, db) = ((rate - br).abs(), (m_w - br).abs());
        let rc = if (da - db).abs() <= 0.5 * cell {
            if la >= lb { ra } else { rb }
        } else if da < db {
            ra
        } else {
            rb
        };
        let cc = if (rc - rate).abs() < 1e-12 * rate {
            cs
        } else {
            joined_segments(&sums_at(rc, 2)?, BLOCK_Q_MIN).0
        };
        // Near the candidate (±1 cell); farther (up to the distance to its mirror, at most 4
        // cells) only for a clearly stronger line ([`AMBIGUOUS_WIDE_GAIN`]): a candidate rate
        // between two beating lines is on neither, while a weak line (C4FM) must not lose to a
        // noise peak. Towards the mirror neither search passes [`AMBIGUOUS_TOWARD_MIRROR`] of
        // the distance (the mirror is the side the entered Br ruled out, and in this branch
        // its line is as strong). Then refined to 1/16 of the search step.
        let d = sr - 2.0 * rc; // signed: from `rc` to its mirror
        let toward = AMBIGUOUS_TOWARD_MIRROR * d.abs();
        // The interval [rc − lo, rc + hi] with the mirror side capped.
        let span = |to_mirror: f64, away: f64| {
            if d >= 0.0 {
                (away, to_mirror.min(toward))
            } else {
                (to_mirror.min(toward), away)
            }
        };
        let search =
            |(lo, hi): (f64, f64)| peak(&cc, &segs, rc, rc + 0.5 * (hi - lo), 0.5 * (lo + hi));
        let (nlo, nhi) = span(cell, cell);
        let wide = d.abs().min(4.0 * cell).max(cell);
        let (wlo, whi) = span(wide, wide);
        let (pn, fnear) = search((nlo, nhi));
        let (pw, fwide) = search((wlo, whi));
        let (f0, w0) = if pw >= AMBIGUOUS_WIDE_GAIN * pn {
            (fwide, 0.5 * (wlo + whi))
        } else {
            (fnear, 0.5 * (nlo + nhi))
        };
        let (_, f) = peak(&cc, &segs, rc, f0, w0 / 16.0);
        t = copy_to_x(
            fixed_rate_timing(&cc, &segs, rc, f - rc, br, srkf, a * kf),
            kf,
        );
        t.mirror_ambiguous = true;
    }
    extend_track(&mut t, (a, b), br, sr);
    Ok(t)
}

/// The track of a timing on the copy carried to the fragment's ends `[a, b)` at its tracked
/// rate: before the first block centre and after the last one [`Timing::phase_at`] holds the
/// phase, i.e. runs at the entered Br — on a short fragment whose first or last blocks carry no
/// clock (300 symbols at 1.8 samples per symbol, Br entered 0.5 % high: the first 160 symbols)
/// that drifts into a slip.
fn extend_track(t: &mut Timing, (a, b): (usize, usize), br: f64, sr: f64) {
    let slope = std::f64::consts::TAU * (t.br_tracked - br) / sr;
    let (Some(&(t0, p0, s0)), Some(&(t1, p1, s1))) = (t.track.first(), t.track.last()) else {
        return;
    };
    if (a as f64) < t0 {
        t.track
            .insert(0, (a as f64, p0 - slope * (t0 - a as f64), s0));
    }
    let end = b as f64;
    if end > t1 {
        t.track.push((end, p1 + slope * (end - t1), s1));
    }
    let phi0 = t.phase_at(a as f64);
    t.phase = (-phi0 / std::f64::consts::TAU).rem_euclid(1.0);
}

/// One group of block indices per stretch of `parts` (each stretch whole).
fn stretch_groups(parts: &[Vec<BlockSum>]) -> Vec<Vec<usize>> {
    let mut all = Vec::new();
    let mut off = 0;
    for p in parts {
        if !p.is_empty() {
            all.push((off..off + p.len()).collect());
        }
        off += p.len();
    }
    all
}

/// Timing at the fixed rate `base + d` from block sums `cs` taken at `base`, grouped by `segs`
/// (phases relative to `br`; `a`: the fragment's start, in the blocks' samples): each segment
/// holds the phase of its coherent clock line at that rate; reported as not locked.
fn fixed_rate_timing(
    cs: &[BlockSum],
    segs: &[Vec<usize>],
    base: f64,
    d: f64,
    br: f64,
    sr: f64,
    a: usize,
) -> Timing {
    use rustfft::num_complex::Complex;
    let rot = |t: f64| Complex::from_polar(1.0, -std::f64::consts::TAU * d * t / sr);
    // u(n) = Br·n/sr + φ(n)/2π: the rate `base + d` adds this slope to φ.
    let slope = std::f64::consts::TAU * (base + d - br) / sr;
    let (mut amp2, mut noise) = (0.0f64, 0.0f64);
    let mut track: Vec<(f64, f64, usize)> = Vec::new();
    for (si, sg) in segs.iter().enumerate() {
        let c: Complex<f64> = sg.iter().map(|&j| cs[j].1 * rot(cs[j].0)).sum();
        amp2 += c.norm_sqr();
        noise += sg.iter().map(|&j| cs[j].3).sum::<f64>();
        let (Some(&f), Some(&l)) = (sg.first(), sg.last()) else {
            continue;
        };
        track.push((cs[f].0, c.arg() + slope * cs[f].0, si));
        if l != f {
            track.push((cs[l].0, c.arg() + slope * cs[l].0, si));
        }
    }
    let line_db = 10.0 * (amp2 / noise.max(1e-300)).log10();
    let mut t = Timing {
        phase: 0.0,
        track,
        br_tracked: base + d,
        line_db,
        locked: false,
        segments: segs.len(),
        mirror_ambiguous: false,
        eye_contrast: None,
    };
    let phi0 = t.phase_at(a as f64);
    t.phase = (-phi0 / std::f64::consts::TAU).rem_euclid(1.0);
    t
}

/// [`symbol_timing`] on `x` at its own sample rate.
fn symbol_timing_direct(x: &[f32], range: (usize, usize), sr: f64, br: f64) -> Timing {
    let sps = sr / br;
    // Stage 1: coarse Br error (±2 %) on short blocks (8 symbols: a 2 % error turns the line
    // by only 0.16 cycle inside a block). Taken only if it beats δ = 0 clearly.
    let blk1 = ((COARSE_BLOCK as f64 * sps).round() as usize).max(8);
    let cs1 = block_sums(x, range, blk1, br, sr);
    let segs1 = segments(&cs1, COARSE_Q_MIN);
    let d1 = clock_offset(&cs1, &segs1, blk1 as f64, sr, MAX_BR_ERROR * br);
    // Stage 2 at the entered rate and, if the coarse search found something else, at the
    // corrected one: the stronger clock line wins (a coarse peak on noise cannot hurt).
    let t0 = fine_timing(x, range, sr, br, br);
    if d1.abs() > 1e-9 * br {
        let t1 = fine_timing(x, range, sr, br, br + d1);
        if t1.line_db > t0.line_db {
            return t1;
        }
    }
    t0
}

/// Stage 2 of [`symbol_timing`]: 64-symbol blocks at `br1` (phases relative to `br`).
fn fine_timing(x: &[f32], range: (usize, usize), sr: f64, br: f64, br1: f64) -> Timing {
    let sps = sr / br;
    let blk = ((TIMING_BLOCK as f64 * sps).round() as usize).max(16);
    let cs = block_sums(x, range, blk, br1, sr);
    fine_timing_blocks(&[cs], blk, sr, br, br1 - br, range.0, None)
}

/// The block sums of several stretches (`parts`, time order) as one list, with the segments
/// ([`segments`]) of each stretch and each stretch as one segment (never a segment across
/// two stretches).
fn joined_segments(parts: &[Vec<BlockSum>], q_min: f64) -> (Vec<BlockSum>, Vec<Vec<usize>>) {
    let mut cs = Vec::new();
    let mut segs = Vec::new();
    for p in parts {
        let off = cs.len();
        segs.extend(
            segments(p, q_min)
                .into_iter()
                .map(|sg| sg.into_iter().map(|j| j + off).collect::<Vec<usize>>()),
        );
        cs.extend_from_slice(p);
    }
    (cs, segs)
}

/// Stage 2 on block sums at `br + d1` of one or more stretches (`parts`; `a`: the first
/// stretch's start, in the blocks' samples; `reach`: see [`timing_from`]).
fn fine_timing_blocks(
    parts: &[Vec<BlockSum>],
    blk: usize,
    sr: f64,
    br: f64,
    d1: f64,
    a: usize,
    reach: Option<f64>,
) -> Timing {
    // Line-to-noise of each block: blocks without a clock (silence, noise, idle runs) are
    // dropped and split the record into segments that are timed independently. A signal
    // whose derivative has a weak line per block (C4FM) may leave only a few chance blocks:
    // each stretch as one segment is tried too, and the stronger clock line wins.
    let (cs, segs) = joined_segments(parts, BLOCK_Q_MIN);
    let all = stretch_groups(parts);
    if segs != all && !cs.is_empty() {
        let ta = timing_from(&cs, &all, blk, sr, br, d1, a, reach);
        let ts = timing_from(&cs, &segs, blk, sr, br, d1, a, reach);
        return if ts.line_db >= ta.line_db { ts } else { ta };
    }
    timing_from(&cs, &segs, blk, sr, br, d1, a, reach)
}
/// Timing from the block sums `cs` (at `br + d1`) grouped into `segs`; the fine clock search
/// reaches ±Br/256, or `reach` Hz if less.
#[allow(clippy::too_many_arguments)]
fn timing_from(
    cs: &[BlockSum],
    segs: &[Vec<usize>],
    blk: usize,
    sr: f64,
    br: f64,
    d1: f64,
    a: usize,
    reach: Option<f64>,
) -> Timing {
    use rustfft::num_complex::Complex;
    let br1 = br + d1;
    let segs = segs.to_vec();
    let cs = cs.to_vec();
    let d2 = clock_offset(
        &cs,
        &segs,
        blk as f64,
        sr,
        reach.map_or(br1 / (4.0 * TIMING_BLOCK as f64), |r| {
            r.min(br1 / (4.0 * TIMING_BLOCK as f64))
        }),
    );
    let delta = d1 + d2;
    let rot = |t: f64| Complex::from_polar(1.0, -std::f64::consts::TAU * d2 * t / sr);
    // Line strength after the correction, over the kept blocks, each segment coherently and
    // the segments incoherently (independent phases).
    // Against the noise reference next to the line (off-rate components add incoherently):
    // ≈ 0 dB for noise, the coherent gain of the kept blocks for a keyed signal.
    let (mut amp2, mut noise) = (0.0f64, 0.0f64);
    for sg in &segs {
        let s: Complex<f64> = sg.iter().map(|&j| cs[j].1 * rot(cs[j].0)).sum();
        amp2 += s.norm_sqr();
        noise += sg.iter().map(|&j| cs[j].3).sum::<f64>();
    }
    let line_db = 10.0 * (amp2 / noise.max(1e-300)).log10();
    let mut track: Vec<(f64, f64, usize)> = Vec::new();
    let mut weighted_slope = (0.0, 0.0);
    for (si, sg) in segs.iter().enumerate() {
        let cj: Vec<(f64, Complex<f64>)> = sg
            .iter()
            .map(|&j| (cs[j].0, cs[j].1 * rot(cs[j].0)))
            .collect();
        let g = cj.iter().map(|c| c.1).sum::<Complex<f64>>().arg();
        let wmean = cj.iter().map(|c| c.1.norm()).sum::<f64>() / cj.len() as f64;
        let mut prev = g;
        let mut ph: Vec<(f64, f64, f64)> = Vec::with_capacity(cj.len());
        for &(t, c) in &cj {
            let w = c.norm();
            let mut p = if w > 0.0 { c.arg() } else { prev };
            while p - prev > std::f64::consts::PI {
                p -= std::f64::consts::TAU;
            }
            while p - prev < -std::f64::consts::PI {
                p += std::f64::consts::TAU;
            }
            ph.push((t, p, w));
            // The unwrapping reference follows slowly (an exponential average weighted by
            // the block's line strength): one noisy block cannot cause a cycle slip.
            prev += 0.1 * (w / wmean.max(1e-300)).min(1.0) * (p - prev);
        }
        // Smoothing width from the measured phase noise of a block: σ from the median
        // absolute difference of adjacent block phases; enough blocks for σ/√W ≤ 2π·1 % of a
        // symbol.
        let half_w = {
            let mut dif: Vec<f64> = ph.windows(2).map(|w| (w[1].1 - w[0].1).abs()).collect();
            dif.sort_by(f64::total_cmp);
            let sigma = dif.get(dif.len() / 2).copied().unwrap_or(0.0) * 1.4826 / 2f64.sqrt();
            let need = (sigma / (std::f64::consts::TAU * 0.01)).powi(2) * 1.5;
            (need.ceil() as usize).clamp(SMOOTH_BLOCKS, MAX_SMOOTH_BLOCKS)
        };
        for j in 0..ph.len() {
            let (mut s, mut w) = (0.0, 0.0);
            for (k, pk) in ph
                .iter()
                .enumerate()
                .take((j + half_w + 1).min(ph.len()))
                .skip(j.saturating_sub(half_w))
            {
                // Triangular window × line strength.
                let tri = 1.0 - k.abs_diff(j) as f64 / (half_w + 1) as f64;
                let wk = tri * pk.2;
                s += wk * pk.1;
                w += wk;
            }
            // Add back the linear phase of δ (relative to the entered Br).
            let phi = s / w.max(1e-300) + std::f64::consts::TAU * delta * ph[j].0 / sr;
            track.push((ph[j].0, phi, si));
        }
        if ph.len() >= 2 {
            let n0 = track.len() - ph.len();
            let (t0, p0, _) = track[n0];
            let (t1, p1, _) = track[track.len() - 1];
            let wgt = t1 - t0;
            weighted_slope.0 += (p1 - p0) / (t1 - t0) * wgt;
            weighted_slope.1 += wgt;
        }
    }
    // Effective Br: boundaries where br·n/sr + φ(n)/2π is an integer.
    let br_tracked = if weighted_slope.1 > 0.0 {
        br + weighted_slope.0 / weighted_slope.1 * sr / std::f64::consts::TAU
    } else {
        br + delta
    };
    let mut t = Timing {
        phase: 0.0,
        track,
        br_tracked,
        line_db,
        locked: line_db >= LOCK_DB,
        segments: segs.len(),
        mirror_ambiguous: false,
        eye_contrast: None,
    };
    let phi0 = t.phase_at(a as f64);
    t.phase = (-phi0 / std::f64::consts::TAU).rem_euclid(1.0);
    t
}

/// Block sum: centre (sample), line component c_j, energy E_j, noise reference power N_j
/// (mean of |c|² at 0.7 and 1.3·Br; the line-to-noise ratio is `q_j = |c_j|/√N_j`).
type BlockSum = (f64, rustfft::num_complex::Complex<f64>, f64, f64);

/// Line-to-noise ratio of the clock in coarse (8-symbol) blocks below which a block counts as
/// noise for the coarse Br search.
pub const COARSE_Q_MIN: f64 = 2.0;

/// Segments (runs of at least two consecutive block indices) of the blocks whose
/// line-to-noise ratio `q_j` (the line at Br against the derivative's spectrum at 0.7 and
/// 1.3·Br, ≈ 1 for noise) is at least `q_min`. All blocks form one segment when none qualifies
/// (a weak signal is still timed, reported as not locked).
fn segments(cs: &[BlockSum], q_min: f64) -> Vec<Vec<usize>> {
    let mut segs: Vec<Vec<usize>> = Vec::new();
    for (j, c) in cs.iter().enumerate() {
        if c.1.norm() < q_min * c.3.sqrt() {
            continue;
        }
        match segs.last_mut() {
            Some(sg) if sg.last().is_some_and(|&l| l + 1 == j) => sg.push(j),
            _ => segs.push(vec![j]),
        }
    }
    segs.retain(|sg| sg.len() >= 2);
    if segs.is_empty() && !cs.is_empty() {
        segs.push((0..cs.len()).collect());
    }
    segs
}

/// `Σ_segments |Σ_j c_j·e^{−j2πδ·t_j/sr}|²`: segments are combined incoherently (each burst
/// has its own clock phase).
fn seg_power(cs: &[BlockSum], segs: &[Vec<usize>], d: f64, sr: f64) -> f64 {
    use rustfft::num_complex::Complex;
    segs.iter()
        .map(|sg| {
            let t0 = sg.first().map_or(0.0, |&j| cs[j].0);
            sg.iter()
                .map(|&j| {
                    cs[j].1
                        * Complex::from_polar(1.0, -std::f64::consts::TAU * d * (cs[j].0 - t0) / sr)
                })
                .sum::<Complex<f64>>()
                .norm_sqr()
        })
        .sum()
}

/// Clock offset (Hz, |δ| ≤ `dmax`) of the block sums spaced `blk` samples: the peak of
/// [`seg_power`] — coarse on zero-padded FFTs of the segments' block sums (power spectra
/// added), refined by a golden-section search (see [`symbol_timing`]).
fn clock_offset(cs: &[BlockSum], segs: &[Vec<usize>], blk: f64, sr: f64, dmax: f64) -> f64 {
    use rustfft::num_complex::Complex;
    let longest = segs.iter().map(Vec::len).max().unwrap_or(0);
    if longest < 4 {
        return 0.0;
    }
    let m = (4 * longest).next_power_of_two();
    let fft = rustfft::FftPlanner::new().plan_fft_forward(m);
    let mut pw = vec![0.0f64; m];
    for sg in segs.iter().filter(|sg| sg.len() >= 2) {
        let mut buf: Vec<Complex<f64>> = sg.iter().map(|&j| cs[j].1).collect();
        buf.resize(m, Complex::new(0.0, 0.0));
        fft.process(&mut buf);
        for (p, b) in pw.iter_mut().zip(&buf) {
            *p += b.norm_sqr();
        }
    }
    // Bin k ↔ δ = k·sr/(m·blk).
    let per_bin = sr / (m as f64 * blk);
    let kmax = ((dmax / per_bin) as i64).min(m as i64 / 2 - 1);
    let (mut bk, mut bp) = (0i64, -1.0);
    for k in -kmax..=kmax {
        let p = pw[k.rem_euclid(m as i64) as usize];
        if p > bp {
            bp = p;
            bk = k;
        }
    }
    let f = |d: f64| -> f64 { seg_power(cs, segs, d, sr) };
    let (mut x0, mut x1) = ((bk as f64 - 1.0) * per_bin, (bk as f64 + 1.0) * per_bin);
    let g = 0.618_033_988_749_895;
    let mut c = x1 - g * (x1 - x0);
    let mut d = x0 + g * (x1 - x0);
    let (mut fc, mut fd) = (f(c), f(d));
    for _ in 0..30 {
        if fc > fd {
            x1 = d;
            d = c;
            fd = fc;
            c = x1 - g * (x1 - x0);
            fc = f(c);
        } else {
            x0 = c;
            c = d;
            fc = fd;
            d = x0 + g * (x1 - x0);
            fd = f(d);
        }
    }
    0.5 * (x0 + x1)
}

/// Statistics of one level at the decision instants (D-3).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LevelStat {
    /// Level line.
    pub line: f64,
    /// Mean of the values decided as this level (NaN if none).
    pub mean: f64,
    /// Standard deviation.
    pub std: f64,
    /// Number of symbols.
    pub count: usize,
}

/// Result of the FSK-2 / MFSK demodulator.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FskDemodResult {
    /// Parameters used.
    pub params: FskDemodParams,
    /// Sample range analysed.
    pub range: (usize, usize),
    /// Sample rate.
    pub sr: f64,
    /// Decision instants (fractional sample indices of the record).
    pub instants: Vec<f64>,
    /// Point samples at the instants (after rectification if on): the level display (D-3).
    pub values: Vec<f32>,
    /// Values the decisions were made on (integrated over `params.integrate` symbols; equal
    /// to `values` when it is 0).
    #[serde(default)]
    pub decision_values: Vec<f32>,
    /// Decided symbols (level index, 0 = lowest).
    pub symbols: Vec<u32>,
    /// Level lines used (ascending).
    pub lines: Vec<f64>,
    /// FSK-2 decision line (when levels = 2).
    pub threshold: Option<f64>,
    /// Timing.
    pub timing: Timing,
    /// Statistics per level.
    pub level_stats: Vec<LevelStat>,
    /// Fraction of symbols farther than 35 % of the level step from their line (ambiguous).
    pub ambiguous: f64,
    /// Eye traces: `2·EYE_PPS + 1` points from one symbol before to one after each instant.
    pub eye: Vec<Vec<f32>>,
    /// Histogram of the values at the instants (level display).
    pub sync_hist: Histogram,
}

/// Manual phase (D-2, [`FskDemodParams::phase`]: a symbol boundary at `(k + phase)·sr/Br` from
/// the record start) after a Br change `br_old → br_new` that keeps the boundaries at sample
/// `pivot` (a fractional sample index of the record; the FSK dem window uses the first
/// decision instant on its level display) where they were: `phase + pivot·(br_new − br_old)/sr`,
/// mod 1. Without it a Br step would turn the symbol grid about the record start and, for a
/// fragment far into the record, also shift its phase at the fragment (0.001 Bd at 400 s:
/// 0.4 symbol), so the levels could not be straightened by hand with the Br spinner (SA's
/// workflow: a Br error shows as levels opening and closing along time; the right Br makes
/// them straight). Computed in `f64`: exact to < 1e-9 symbol for records of hours.
pub fn rephase_for_br(phase: f64, br_old: f64, br_new: f64, sr: f64, pivot: f64) -> f64 {
    (phase + pivot * (br_new - br_old) / sr).rem_euclid(1.0)
}

/// Decision instants inside `[a, b)`: `u(n) = Br·n/sr + φ(n)/2π = k + ½ + fine` (u is an
/// integer at the boundaries). Strictly increasing by at least half a symbol (a phase step
/// between segments never duplicates an instant).
pub fn decision_instants(
    t: &Timing,
    br: f64,
    sr: f64,
    fine: f64,
    (a, b): (usize, usize),
) -> Vec<f64> {
    let sps = sr / br;
    let hint = std::cell::Cell::new(t.track.partition_point(|p| p.0 <= a as f64));
    let ph = |n: f64| {
        let mut h = hint.get();
        let v = t.phase_at_hint(n, &mut h);
        hint.set(h);
        v
    };
    let u = |n: f64| n * br / sr + ph(n) / std::f64::consts::TAU;
    let mut k = (u(a as f64) - 0.5 - fine).ceil();
    let mut out: Vec<f64> = Vec::new();
    let mut guard = 0usize;
    loop {
        let target = k + 0.5 + fine;
        let mut n = (target - ph((target * sps).max(0.0)) / std::f64::consts::TAU) * sps;
        for _ in 0..4 {
            n += (target - u(n)) * sps;
        }
        if n >= b as f64 - 1.0 {
            break;
        }
        if n >= a as f64 && out.last().is_none_or(|&l| n - l >= 0.5 * sps) {
            out.push(n);
        }
        k += 1.0;
        guard += 1;
        if guard > 100_000_000 {
            break;
        }
    }
    out
}

/// Cubic interpolation of a real signal at fractional index `t` (clamped at the ends).
pub fn cubic_at(x: &[f32], t: f64) -> f32 {
    if x.is_empty() {
        return 0.0;
    }
    let i = t.floor();
    let mu = (t - i) as f32;
    let i = i as isize;
    let n = x.len() as isize;
    let at = |k: isize| x[k.clamp(0, n - 1) as usize];
    sa_dsp::interp::eval(
        sa_dsp::interp::farrow([at(i - 1), at(i), at(i + 1), at(i + 2)]),
        mu,
    )
}

/// Index of the nearest of the ascending `lines`.
pub fn nearest_level(lines: &[f64], v: f64) -> u32 {
    let j = lines.partition_point(|&l| l < v);
    if j == 0 {
        return 0;
    }
    if j >= lines.len() {
        return (lines.len() - 1) as u32;
    }
    if v - lines[j - 1] <= lines[j] - v {
        (j - 1) as u32
    } else {
        j as u32
    }
}

/// What the FSK-2 / MFSK demodulators are given. In SA they are called from the WaveForm of
/// a **phase-detector** (discriminator) output, whose values are the instantaneous frequency
/// in Hz (spec §5.4, help item193).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum DemodInput {
    /// Phase-detector output (or a value-preserving copy of it): values in Hz.
    PhaseDetector,
    /// A real signal without the Hz scale (e.g. an external discriminator recording): it is
    /// demodulated as it is, with a note.
    RealValues,
    /// Complex I/Q: not demodulated (its I component is not a frequency).
    Iq,
}

/// The FSK window's note when the auto phase could not rule out the mirror rate
/// ([`Timing::mirror_ambiguous`]).
pub const MIRROR_AMBIGUOUS_MSG: &str = "Br and its mirror Fd − Br fit alike (≈ 2 samples per \
     symbol): following the entered Br";

/// Message shown / returned for an I/Q input.
pub const IQ_INPUT_MSG: &str = "Input is not a phase-detector output (I/Q signal). Apply the \
     Phase detector (function 17) to the signal band first.";

/// Note for a real input without the Hz scale.
pub const REAL_INPUT_MSG: &str = "Input is not a phase-detector output (values are not in Hz): \
     demodulating the values as they are. For a radio signal apply the Phase detector \
     (function 17) to the signal band first.";

impl DemodInput {
    /// Classify the document `signal` with parameters `params` (`hz_scale` is set by the
    /// phase detector and kept by Copy / LPF / Resample of its output).
    pub fn of(signal: &Signal, params: &sa_core::SignalParams) -> DemodInput {
        match &signal.samples {
            sa_core::Samples::Complex(_) => DemodInput::Iq,
            sa_core::Samples::Real(_) if params.hz_scale => DemodInput::PhaseDetector,
            sa_core::Samples::Real(_) => DemodInput::RealValues,
        }
    }

    /// The warning for this input, if any.
    pub fn warning(self) -> Option<&'static str> {
        match self {
            DemodInput::PhaseDetector => None,
            DemodInput::RealValues => Some(REAL_INPUT_MSG),
            DemodInput::Iq => Some(IQ_INPUT_MSG),
        }
    }
}

/// [`demodulate`] on `crop`, a piece of a record that starts at sample `offset` of it (the
/// U-26 input filter's output: only the V fragment and a margin are filtered and kept). `sel`,
/// the manual phase and the result (range, decision instants, timing phase and track) are in
/// the record's sample indices, so the result is the one of the record with that piece
/// filtered — without a full-length copy of the record. `sel` must lie inside the crop.
pub fn demodulate_at(
    crop: &Signal,
    offset: usize,
    sel: &Selection,
    p: &FskDemodParams,
    progress: Progress<'_>,
) -> Result<FskDemodResult, OpError> {
    if offset == 0 {
        return demodulate(crop, sel, p, progress);
    }
    let sr = crop.info.sample_rate;
    // The crop's sample 0 is `shift` symbols after the record's.
    let shift = offset as f64 * p.br / sr;
    let mut q = p.clone();
    q.phase = (p.phase - shift).rem_euclid(1.0);
    let sel_c = Selection {
        time: sel
            .time
            .map(|(s, e)| (s.saturating_sub(offset), e.saturating_sub(offset))),
        ..*sel
    };
    let mut r = demodulate(crop, &sel_c, &q, progress)?;
    let off = offset as f64;
    r.params.phase = p.phase;
    r.range = (r.range.0 + offset, r.range.1 + offset);
    for t in &mut r.instants {
        *t += off;
    }
    // u(n) = Br·n/sr + φ(n)/2π keeps its boundaries: φ = φ' − 2π·Br·offset/sr (up to whole
    // turns, which only renumber the symbols: the fractional part keeps φ small).
    r.timing.phase = (r.timing.phase + shift).rem_euclid(1.0);
    for (t, ph, _) in &mut r.timing.track {
        *t += off;
        *ph -= std::f64::consts::TAU * shift.fract();
    }
    Ok(r)
}

/// Demodulate the V fragment (whole record without V markers) of a real signal — the
/// phase-detector output in Hz. An I/Q signal is refused ([`IQ_INPUT_MSG`]): demodulating its
/// I component would give a meaningless smear.
pub fn demodulate(
    signal: &Signal,
    sel: &Selection,
    p: &FskDemodParams,
    progress: Progress<'_>,
) -> Result<FskDemodResult, OpError> {
    let sr = signal.info.sample_rate;
    p.check(sr).map_err(OpError::Invalid)?;
    let x: &[f32] = match &signal.samples {
        sa_core::Samples::Real(v) => v,
        sa_core::Samples::Complex(_) => return Err(OpError::Invalid(IQ_INPUT_MSG.into())),
    };
    let len = x.len();
    let range = sel.time_clamped(len).unwrap_or((0, len));
    let (a, b) = range;
    let sps = sr / p.br;
    if ((b - a) as f64) < 4.0 * sps {
        return Err(OpError::Invalid(
            "the fragment is shorter than 4 symbols".into(),
        ));
    }
    if progress(0.1).is_break() {
        return Err(OpError::Cancelled);
    }
    let lines = p.lines();
    let centre = p.rect_centre();
    let tf = |v: f32| -> f32 {
        if p.rectify {
            (f64::from(v) - centre).abs() as f32
        } else {
            v
        }
    };
    let threshold = (p.levels == 2).then(|| p.threshold.unwrap_or(0.5 * (lines[0] + lines[1])));
    let timing = match p.timing_mode() {
        TimingMode::Track => symbol_timing_with(
            x,
            range,
            sr,
            p.br,
            &sa_dsp::progress::stage(progress, 0.1, 0.5),
        )?,
        TimingMode::Phase => {
            // The soft value ([`super::phase_search::Soft`]): the distance from the decision
            // centre, capped at the outer lines; with the double half-wave detector the raw
            // value about its centre (on the folded value a transition between opposite levels
            // passes the fold, far from the folded decision line, and would count fully).
            let (l0, l1) = (lines[0], lines[lines.len() - 1]);
            let soft = if p.rectify {
                let r = l0.abs().max(l1.abs());
                super::phase_search::Soft::new(centre, centre - r, centre + r)
            } else {
                let c = threshold.unwrap_or(0.5 * (l0 + l1));
                super::phase_search::Soft::new(c, l0, l1)
            };
            super::phase_search::phase_timing(
                x,
                range,
                sr,
                p.br,
                |v| soft.of(f64::from(v)),
                &sa_dsp::progress::stage(progress, 0.1, 0.5),
            )?
        }
        TimingMode::Manual => {
            let ph = -std::f64::consts::TAU * p.phase;
            Timing {
                phase: p.phase.rem_euclid(1.0),
                track: vec![(a as f64, ph, 0)],
                br_tracked: p.br,
                line_db: f64::NAN,
                locked: false,
                segments: 1,
                mirror_ambiguous: false,
                eye_contrast: None,
            }
        }
    };
    if progress(0.5).is_break() {
        return Err(OpError::Cancelled);
    }
    // Instants: u(n) = Br·n/sr + φ(n)/2π = k + ½ + fine (u is an integer at the boundaries).
    let instants = decision_instants(&timing, p.br, sr, p.fine, (a, b));
    // The value at a fractional instant: cubic at 3 samples per symbol and more; below, the
    // band-limited (windowed-sinc) reconstruction (cubic interpolation loses the levels of a
    // signal sampled near 2 samples per symbol; above, its mild smoothing of the noise is
    // kept).
    let low_sps = sps < SINC_BELOW_SPS;
    let at = |t: f64| -> f32 {
        if low_sps {
            sa_dsp::sinc::sinc_at(len, |i| x[i], t)
        } else {
            cubic_at(x, t)
        }
    };
    // Integrate-and-dump around the instant (a matched filter for a flat level): the mean of
    // the (rectified) signal over the central `integrate` symbols, ≈ 1 point per sample (at
    // most 33 points).
    let win = p.integrate.clamp(0.0, 0.9) * sps;
    let npts = (win.round() as usize).clamp(1, 33) | 1;
    let value_at = |t: f64| -> f32 {
        if npts == 1 {
            return tf(at(t));
        }
        let mut acc = 0.0f64;
        for j in 0..npts {
            let dt = (j as f64 / (npts - 1) as f64 - 0.5) * win;
            acc += f64::from(tf(at(t + dt)));
        }
        (acc / npts as f64) as f32
    };
    // Point samples (level display, D-3) and decision values (integrated when asked).
    let values: Vec<f32> = instants.par_iter().map(|&t| tf(at(t))).collect();
    let decision_values: Vec<f32> = if npts == 1 {
        values.clone()
    } else {
        instants.par_iter().map(|&t| value_at(t)).collect()
    };
    let symbols: Vec<u32> = decision_values
        .par_iter()
        .map(|&v| match threshold {
            Some(t) => u32::from(f64::from(v) > t),
            None => nearest_level(&lines, f64::from(v)),
        })
        .collect();
    // Level statistics and ambiguity.
    let m = lines.len();
    let mut acc = vec![(0.0f64, 0.0f64, 0usize); m];
    let step = (lines[m - 1] - lines[0]).abs() / (m - 1) as f64;
    let mut amb = 0usize;
    for ((&v, &dv), &s) in values.iter().zip(&decision_values).zip(&symbols) {
        let v = f64::from(v);
        let e = &mut acc[s as usize];
        e.0 += v;
        e.1 += v * v;
        e.2 += 1;
        let line = lines[s as usize];
        // Ambiguity of the decision (on the value that was decided).
        let dv = f64::from(dv);
        let inner = (s > 0 && dv < line) || ((s as usize) < m - 1 && dv > line);
        let v = dv;
        if inner && (v - line).abs() > 0.35 * step {
            amb += 1;
        }
    }
    let level_stats = acc
        .iter()
        .zip(&lines)
        .map(|(&(s, s2, n), &line)| {
            let mean = if n > 0 { s / n as f64 } else { f64::NAN };
            LevelStat {
                line,
                mean,
                std: if n > 1 {
                    (s2 / n as f64 - mean * mean).max(0.0).sqrt()
                } else {
                    f64::NAN
                },
                count: n,
            }
        })
        .collect();
    // Eye traces and the level histogram.
    let eye: Vec<Vec<f32>> = instants
        .iter()
        .take(EYE_TRACES)
        .map(|&t| {
            (0..=2 * EYE_PPS)
                .map(|j| {
                    let dt = (j as f64 / EYE_PPS as f64 - 1.0) * sps;
                    tf(at(t + dt))
                })
                .collect()
        })
        .collect();
    let (l0, l1) = (lines[0], lines[m - 1]);
    let pad = 0.5 * (l1 - l0).abs().max(1e-12);
    let mut sync_hist = Histogram::new(l0.min(l1) - pad, l0.max(l1) + pad, 256);
    for &v in &values {
        sync_hist.add(f64::from(v), 1.0);
    }
    let _ = progress(1.0);
    Ok(FskDemodResult {
        params: p.clone(),
        range,
        sr,
        ambiguous: amb as f64 / values.len().max(1) as f64,
        instants,
        values,
        decision_values,
        symbols,
        lines,
        threshold,
        timing,
        level_stats,
        eye,
        sync_hist,
    })
}

/// Bit mapping options (D-12, D-14).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct BitMapping {
    /// Gray code instead of natural binary.
    pub gray: bool,
    /// Invert the stream: symbol `s → M−1−s` (FSK-2: 0 ↔ 1).
    pub invert: bool,
    /// Differential decoding: `(s_k − s_{k−1}) mod M` (the first symbol is dropped).
    pub differential: bool,
    /// Custom bits per symbol (index = symbol after invert/differential), overrides Gray.
    pub custom: Option<Vec<Vec<u8>>>,
}

/// APCO-25 C4FM dibits per level from the lowest frequency: −1800 Hz → 11, −600 Hz → 10,
/// +600 Hz → 00, +1800 Hz → 01 (deviation +1800 Hz ↔ dibit 01).
pub const APCO25_MAP: &str = "0:11,1:10,2:00,3:01";

/// Parse a custom map: `"0:10,1:00,2:01,3:11"` (also `→` / `=` / `->`), or positional
/// `"10,00,01,11"`. Every entry is a string of 0/1.
pub fn parse_map(s: &str, m: u32) -> Result<Vec<Vec<u8>>, String> {
    let mut out: Vec<Option<Vec<u8>>> = vec![None; m as usize];
    for (i, item) in s
        .split([',', ';', ' '])
        .filter(|t| !t.trim().is_empty())
        .enumerate()
    {
        let item = item.trim().replace("->", ":").replace(['→', '='], ":");
        let (k, v) = match item.split_once(':') {
            Some((k, v)) => (
                k.trim()
                    .parse::<usize>()
                    .map_err(|_| format!("bad symbol '{k}' in the map"))?,
                v.trim().to_string(),
            ),
            None => (i, item.clone()),
        };
        if k >= m as usize {
            return Err(format!("symbol {k} is out of range for {m} levels"));
        }
        if v.is_empty() || !v.chars().all(|c| c == '0' || c == '1') {
            return Err(format!("bad bits '{v}' in the map (use 0/1)"));
        }
        out[k] = Some(v.bytes().map(|c| c - b'0').collect());
    }
    out.into_iter()
        .enumerate()
        .map(|(k, v)| v.ok_or_else(|| format!("symbol {k} is missing in the map")))
        .collect()
}

/// Bits per symbol of `m` levels: ⌈log2 m⌉.
pub fn bits_per_symbol(m: u32) -> u32 {
    32 - (m.max(2) - 1).leading_zeros()
}

/// Map symbols to codes and bits (module docs). Returns `(codes, bits)`.
pub fn map_symbols(symbols: &[u32], m: u32, map: &BitMapping) -> (Vec<u32>, Vec<u8>) {
    let m = m.max(2);
    let inv: Vec<u32> = symbols
        .iter()
        .map(|&s| {
            let s = s.min(m - 1);
            if map.invert { m - 1 - s } else { s }
        })
        .collect();
    let codes: Vec<u32> = if map.differential {
        inv.windows(2).map(|w| (w[1] + m - w[0]) % m).collect()
    } else {
        inv
    };
    let nb = bits_per_symbol(m);
    let mut bits = Vec::with_capacity(codes.len() * nb as usize);
    for &c in &codes {
        if let Some(cm) = &map.custom
            && let Some(b) = cm.get(c as usize)
        {
            bits.extend_from_slice(b);
            continue;
        }
        let v = if map.gray { c ^ (c >> 1) } else { c };
        for k in (0..nb).rev() {
            bits.push(((v >> k) & 1) as u8);
        }
    }
    (codes, bits)
}

/// Format the stream: 0/1, bytes, HEX with `x`, or the code map (one character per symbol:
/// SA's 32 symbols, 64 for up to 64 levels; larger alphabets as HEX symbol codes `xx` with
/// `x` separators).
pub fn format_bits(bits: &[u8], codes: &[u32], m: u32, fmt: BitFormat) -> Vec<u8> {
    if fmt != BitFormat::Symbols {
        return crate::phaseplane::bits::format(bits, codes, fmt);
    }
    if m <= 32 {
        codes
            .iter()
            .map(|&c| CODE_MAP.get(c as usize).copied().unwrap_or(b'?'))
            .collect()
    } else if m <= 64 {
        codes
            .iter()
            .map(|&c| CODE_MAP_64.get(c as usize).copied().unwrap_or(b'?'))
            .collect()
    } else {
        codes
            .iter()
            .map(|c| format!("{c:02X}"))
            .collect::<Vec<_>>()
            .join("x")
            .into_bytes()
    }
}

/// Inversion check (D-14): run-length statistics of 0s and 1s.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct RunStats {
    /// Number of 0 bits.
    pub zeros: usize,
    /// Number of 1 bits.
    pub ones: usize,
    /// Runs of 0s.
    pub runs0: usize,
    /// Runs of 1s.
    pub runs1: usize,
    /// Longest run of 0s.
    pub max_run0: usize,
    /// Longest run of 1s.
    pub max_run1: usize,
}

impl RunStats {
    /// Mean run length of 0s.
    pub fn mean_run0(&self) -> f64 {
        self.zeros as f64 / self.runs0.max(1) as f64
    }

    /// Mean run length of 1s.
    pub fn mean_run1(&self) -> f64 {
        self.ones as f64 / self.runs1.max(1) as f64
    }

    /// One-line summary with a hint which symbol dominates long runs.
    pub fn summary(&self) -> String {
        let hint = if self.max_run1 >= 2 * self.max_run0.max(1) && self.max_run1 >= 16 {
            " — long runs of 1s (idle/mark?)"
        } else if self.max_run0 >= 2 * self.max_run1.max(1) && self.max_run0 >= 16 {
            " — long runs of 0s: try Invert if the idle state should be 1"
        } else {
            ""
        };
        format!(
            "0s: {} (runs {}, mean {:.2}, longest {}); 1s: {} (runs {}, mean {:.2}, longest {}){hint}",
            self.zeros,
            self.runs0,
            self.mean_run0(),
            self.max_run0,
            self.ones,
            self.runs1,
            self.mean_run1(),
            self.max_run1
        )
    }
}

/// Run-length statistics of a bit stream.
pub fn run_stats(bits: &[u8]) -> RunStats {
    let mut r = RunStats::default();
    let mut i = 0;
    while i < bits.len() {
        let b = bits[i] & 1;
        let mut j = i;
        while j < bits.len() && bits[j] & 1 == b {
            j += 1;
        }
        let n = j - i;
        if b == 0 {
            r.zeros += n;
            r.runs0 += 1;
            r.max_run0 = r.max_run0.max(n);
        } else {
            r.ones += n;
            r.runs1 += 1;
            r.max_run1 = r.max_run1.max(n);
        }
        i = j;
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    /// U-26: demodulating a crop of the record (starting at a fractional number of symbols)
    /// with [`demodulate_at`] gives the record's result: same symbols, instants, timing
    /// phase and track (auto and manual phase).
    #[test]
    fn demodulate_at_matches_the_record() {
        let p = sa_gen::FskParams {
            sample_rate: 8000.0,
            carrier: 1500.0,
            shift: 200.0,
            levels: 2,
            baud: 75.0,
            len: 80_000,
            amp: 0.5,
            complex: false,
            seed: 9,
        };
        let z = sa_dsp::discriminator::phase_detector(
            &sa_gen::fsk(&p),
            8000.0,
            Some((1200.0, 1800.0)),
            None,
            true,
            &sa_dsp::no_progress,
        )
        .unwrap();
        let rec = Signal::new(z.clone().into(), 8000.0, "pd");
        let sel = Selection::default().with_time(20_000, 60_000);
        let off = 17_333;
        let crop = Signal::new(z[off..63_001].to_vec().into(), 8000.0, "crop");
        for auto in [true, false] {
            let mut dp = FskDemodParams::new(75.0, 2, 1400.0, 1600.0);
            dp.auto_phase = auto;
            dp.phase = 0.37;
            let a = demodulate(&rec, &sel, &dp, &sa_dsp::no_progress).unwrap();
            let b = demodulate_at(&crop, off, &sel, &dp, &sa_dsp::no_progress).unwrap();
            assert_eq!(b.range, a.range);
            assert_eq!(b.params, a.params);
            assert_eq!(b.symbols, a.symbols, "auto {auto}");
            assert_eq!(b.instants.len(), a.instants.len());
            for (x, y) in a.instants.iter().zip(&b.instants) {
                assert!((x - y).abs() < 1e-6, "auto {auto}: {x} vs {y}");
            }
            let dph = (a.timing.phase - b.timing.phase).rem_euclid(1.0);
            assert!(dph.min(1.0 - dph) < 1e-9, "auto {auto}");
            assert_eq!(a.timing.track.len(), b.timing.track.len());
            for (x, y) in a.timing.track.iter().zip(&b.timing.track) {
                // φ up to whole turns.
                let d = (x.1 - y.1).rem_euclid(std::f64::consts::TAU);
                let d = d.min(std::f64::consts::TAU - d);
                assert!((x.0 - y.0).abs() < 1e-6 && d < 1e-6, "{x:?} {y:?}");
            }
        }
    }

    /// An I/Q input is classified as such and refused (never demodulated as its I
    /// component); a phase-detector output (Hz scale) and plain real values are accepted.
    #[test]
    fn input_check_refuses_iq() {
        let p = sa_gen::FskParams {
            sample_rate: 8000.0,
            carrier: 300.0,
            shift: 200.0,
            levels: 2,
            baud: 100.0,
            len: 16_000,
            amp: 0.5,
            complex: true,
            seed: 3,
        };
        let iq = Signal::new(sa_gen::fsk(&p), 8000.0, "iq");
        let mut params = sa_core::SignalParams::default();
        assert_eq!(DemodInput::of(&iq, &params), DemodInput::Iq);
        assert_eq!(DemodInput::Iq.warning(), Some(IQ_INPUT_MSG));
        let dp = FskDemodParams::new(100.0, 2, 200.0, 400.0);
        let e = demodulate(&iq, &Selection::default(), &dp, &sa_dsp::no_progress).unwrap_err();
        assert!(
            matches!(&e, OpError::Invalid(m) if m == IQ_INPUT_MSG),
            "{e:?}"
        );
        // Even a (wrong) Hz flag does not make I/Q acceptable.
        params.hz_scale = true;
        assert_eq!(DemodInput::of(&iq, &params), DemodInput::Iq);
        // The phase detector's output.
        let x = sa_gen::fsk(&sa_gen::FskParams {
            complex: false,
            carrier: 1500.0,
            ..p
        });
        let z = sa_dsp::discriminator::phase_detector(
            &x,
            8000.0,
            Some((1200.0, 1800.0)),
            None,
            true,
            &sa_dsp::no_progress,
        )
        .unwrap();
        let pd = Signal::new(z.into(), 8000.0, "pd");
        assert_eq!(DemodInput::of(&pd, &params), DemodInput::PhaseDetector);
        assert_eq!(DemodInput::PhaseDetector.warning(), None);
        params.hz_scale = false;
        assert_eq!(DemodInput::of(&pd, &params), DemodInput::RealValues);
        assert!(DemodInput::RealValues.warning().is_some());
        let dp = FskDemodParams::new(100.0, 2, 1400.0, 1600.0);
        let r = demodulate(&pd, &Selection::default(), &dp, &sa_dsp::no_progress).unwrap();
        assert!(r.symbols.len() > 100);
    }

    #[test]
    fn mapping_and_formats() {
        let (c, b) = map_symbols(&[0, 1, 2, 3], 4, &BitMapping::default());
        assert_eq!(c, vec![0, 1, 2, 3]);
        assert_eq!(b, vec![0, 0, 0, 1, 1, 0, 1, 1]);
        let g = BitMapping {
            gray: true,
            ..BitMapping::default()
        };
        assert_eq!(map_symbols(&[2, 3], 4, &g).1, vec![1, 1, 1, 0]);
        let inv = BitMapping {
            invert: true,
            ..BitMapping::default()
        };
        assert_eq!(map_symbols(&[0, 1], 2, &inv).1, vec![1, 0]);
        let diff = BitMapping {
            differential: true,
            ..BitMapping::default()
        };
        assert_eq!(map_symbols(&[1, 3, 0], 4, &diff).0, vec![2, 1]);
        let apco = BitMapping {
            custom: Some(parse_map(APCO25_MAP, 4).unwrap()),
            ..BitMapping::default()
        };
        assert_eq!(map_symbols(&[3, 0], 4, &apco).1, vec![0, 1, 1, 1]);
        assert_eq!(parse_map("10,00,01,11", 4).unwrap()[0], vec![1, 0]);
        assert_eq!(
            parse_map("0→10, 1→00, 2→01, 3→11", 4).unwrap()[3],
            vec![1, 1]
        );
        assert!(parse_map("0:10", 4).is_err());
        assert!(parse_map("0:12,1:0,2:0,3:0", 4).is_err());
        assert_eq!(bits_per_symbol(2), 1);
        assert_eq!(bits_per_symbol(8), 3);
        assert_eq!(bits_per_symbol(66), 7);
        assert_eq!(
            format_bits(&[], &[0, 10, 31], 32, BitFormat::Symbols),
            b"0AV"
        );
        assert_eq!(format_bits(&[], &[40], 64, BitFormat::Symbols), b"e");
        assert_eq!(
            format_bits(&[], &[200, 1], 256, BitFormat::Symbols),
            b"C8x01"
        );
        assert_eq!(nearest_level(&[0.0, 1.0, 2.0], -5.0), 0);
        assert_eq!(nearest_level(&[0.0, 1.0, 2.0], 1.4), 1);
        assert_eq!(nearest_level(&[0.0, 1.0, 2.0], 9.0), 2);
        let r = run_stats(&[1, 1, 1, 0, 1, 0, 0]);
        assert_eq!(
            (r.ones, r.zeros, r.max_run1, r.max_run0, r.runs1, r.runs0),
            (4, 3, 3, 2, 2, 2)
        );
        assert!(r.summary().contains("longest 3"));
    }

    #[test]
    fn params_lines() {
        let p = FskDemodParams::new(100.0, 4, 3.0, 0.0);
        assert_eq!(p.lines(), vec![0.0, 1.0, 2.0, 3.0]);
        let mut q = p.clone();
        q.level_lines = Some(vec![0.0, 1.2, 1.9, 3.0]);
        assert_eq!(q.lines()[1], 1.2);
        assert!(p.check(8000.0).is_ok());
        assert!(FskDemodParams::new(0.0, 4, 0.0, 1.0).check(8000.0).is_err());
        assert!(
            FskDemodParams::new(100.0, 1, 0.0, 1.0)
                .check(8000.0)
                .is_err()
        );
        assert!(
            FskDemodParams::new(100.0, 4, 1.0, 1.0)
                .check(8000.0)
                .is_err()
        );
    }

    /// GMSK (B·T 0.3, deviation ±Br/4 = ±600 Hz) at 2400.12 Bd and 9600 Hz — 3.9998 samples
    /// per symbol, so the instants slide through the sample grid — after the phase detector:
    /// the low-sps case of the forum's 24 kBd OQPSK record.
    fn low_sps_pd() -> (Signal, f64) {
        let (sr, br) = (9600.0, 2400.12);
        let x = sa_gen::msk(&sa_gen::MskParams {
            sample_rate: sr,
            carrier: 0.0,
            baud: br,
            len: 80_000,
            amp: 0.5,
            bt: Some(0.3),
            complex: true,
            seed: 11,
        });
        let z = sa_dsp::discriminator::phase_detector(
            &x,
            sr,
            Some((-2400.0, 2400.0)),
            None,
            true,
            &sa_dsp::no_progress,
        )
        .unwrap();
        (Signal::new(z.into(), sr, "pd"), br)
    }

    /// Fraction of the point samples in the gap between the levels (within 15 % of the
    /// spacing around the decision line; the innermost GMSK stripes, 1010…, are at ±22 %).
    fn gap_fraction(r: &FskDemodResult) -> f64 {
        let thr = r.threshold.unwrap();
        let half = 0.15 * (r.lines[1] - r.lines[0]);
        let n = r
            .values
            .iter()
            .filter(|&&v| (f64::from(v) - thr).abs() < half)
            .count();
        n as f64 / r.values.len() as f64
    }

    /// D-1 / D-2 at 4 samples per symbol: the point samples at the instants have an open gap
    /// with auto phase and with the adopted phase at the right Br; a Br error with manual
    /// phase (one symbol of slip over the fragment) fills it; the Br spinner's re-anchoring
    /// ([`rephase_for_br`]) brings the levels back when the Br is right again.
    #[test]
    fn low_sps_manual_br_is_found_by_hand() {
        let (s, br) = low_sps_pd();
        let sr = s.info.sample_rate;
        let sel = Selection::default().with_time(4_000, 76_000);
        let mut dp = FskDemodParams::new(br, 2, -600.0, 600.0);
        let auto = demodulate(&s, &sel, &dp, &sa_dsp::no_progress).unwrap();
        assert!(auto.timing.locked, "{} dB", auto.timing.line_db);
        let g = gap_fraction(&auto);
        assert!(g < 0.01, "auto phase: {g}");
        // A off: the adopted phase at the entered Br.
        dp.auto_phase = false;
        dp.phase = auto.timing.phase;
        let man = demodulate(&s, &sel, &dp, &sa_dsp::no_progress).unwrap();
        let g = gap_fraction(&man);
        assert!(g < 0.01, "manual phase, right Br: {g}");
        // One spinner step on the 0.1 digit: 0.1/2400 × 18 000 symbols = 0.75 symbol of slip.
        let pivot = sel.time.unwrap().0 as f64;
        let mut off = dp.clone();
        off.br = br - 0.1;
        off.phase = rephase_for_br(dp.phase, br, off.br, sr, pivot);
        let r = demodulate(&s, &sel, &off, &sa_dsp::no_progress).unwrap();
        // The grid is kept at the fragment start…
        assert!(
            (r.instants[0] - man.instants[0]).abs() < 1e-3,
            "{} vs {}",
            r.instants[0],
            man.instants[0]
        );
        let g_off = gap_fraction(&r);
        assert!(g_off > 0.1, "a Br error shows: {g_off}");
        // …and the levels open again where the instants are back on the symbol centres:
        // the first tenth is still clean.
        let tenth = r.values.len() / 10;
        let head = r.values[..tenth]
            .iter()
            .filter(|&&v| f64::from(v).abs() < 150.0)
            .count();
        assert!(
            head * 100 < tenth,
            "the fragment start stays open: {head}/{tenth}"
        );
        // ▲ back to the right Br: straight again.
        let mut back = off.clone();
        back.br = br;
        back.phase = rephase_for_br(off.phase, off.br, br, sr, pivot);
        assert!((back.phase - dp.phase).abs() < 1e-9);
        let r = demodulate(&s, &sel, &back, &sa_dsp::no_progress).unwrap();
        assert!(gap_fraction(&r) < 0.01);
    }

    /// GMSK (B·T 0.5, ±Br/4) at `sr` / `sps` Bd after the phase detector, and the true
    /// symbols: the sign of the same signal's phase-detector output at 8× the rate at the
    /// symbol centres (`τ = k + ½`; the generator's symbols depend on the seed only).
    fn two_sps_pd(sr: f64, sps: f64, len: usize) -> (Signal, f64, Vec<u32>) {
        let br = sr / sps;
        let gen_pd = |rate: f64, n: usize| -> Vec<f32> {
            let x = sa_gen::msk(&sa_gen::MskParams {
                sample_rate: rate,
                carrier: 0.0,
                baud: br,
                len: n,
                amp: 0.5,
                bt: Some(0.5),
                complex: true,
                seed: 5,
            });
            let b = 0.49 * rate;
            sa_dsp::discriminator::phase_detector(
                &x,
                rate,
                Some((-b, b)),
                None,
                true,
                &sa_dsp::no_progress,
            )
            .unwrap()
        };
        let z = gen_pd(sr, len);
        let hi = gen_pd(8.0 * sr, 8 * len);
        let n_sym = (len as f64 / sps) as usize;
        let truth = (0..n_sym)
            .map(|k| u32::from(cubic_at(&hi, (k as f64 + 0.5) * 8.0 * sps) > 0.0))
            .collect();
        (Signal::new(z.into(), sr, "pd"), br, truth)
    }

    /// Fraction of the symbols of `sel` decided at their centre (±¼ symbol) and right, and
    /// the number of instants against the number of symbols.
    fn symbol_match(r: &FskDemodResult, br: f64, truth: &[u32]) -> (f64, usize, usize) {
        let sr = r.sr;
        let (a, b) = r.range;
        let mut ok = 0usize;
        for (&t, &s) in r.instants.iter().zip(&r.symbols) {
            let u = t * br / sr;
            let k = u.floor();
            if (u - k - 0.5).abs() < 0.25 && truth.get(k as usize) == Some(&s) {
                ok += 1;
            }
        }
        let n_sym = ((b - a) as f64 * br / sr) as usize;
        (ok as f64 / n_sym as f64, r.instants.len(), n_sym)
    }

    /// D-1 / D-2 at ≈ 2 samples per symbol (an I/Q record whose Br is about half its sample
    /// rate, through the phase detector): true Br just below, just above and 1 % above Fd/2,
    /// entered on both sides of Fd/2. The timing runs on the upsampled fragment: it tracks the
    /// true Br (not its mirror Fd − Br), is locked, and ≥ 99.9 % of the symbols are decided
    /// at their centres and right; the adopted phase (A off) at the true Br does the same.
    #[test]
    fn two_samples_per_symbol_are_timed_and_decided() {
        let sr = 48_000.0;
        for (sps, entered) in [
            (2.000_01, vec![0.0, -10.0, 10.0]),
            (1.999_98, vec![0.0, -10.0, 10.0]),
            (1.98, vec![0.0]),
        ] {
            let (s, br, truth) = two_sps_pd(sr, sps, 60_000);
            let sel = Selection::default().with_time(1_000, 59_000);
            for d in entered {
                let mut dp = FskDemodParams::new(br + d, 2, -br / 4.0, br / 4.0);
                dp.track = true;
                let r = demodulate(&s, &sel, &dp, &sa_dsp::no_progress).unwrap();
                let t = &r.timing;
                assert!(
                    (t.br_tracked - br).abs() < 0.05,
                    "sps {sps}, entered {}: tracked {} (true {br}, mirror {})",
                    br + d,
                    t.br_tracked,
                    sr - br
                );
                assert!(t.locked, "sps {sps}: line {} dB", t.line_db);
                let (m, n, n_sym) = symbol_match(&r, br, &truth);
                assert!(
                    m >= 0.999,
                    "sps {sps}, entered {}: {m} ({n} instants, {n_sym} symbols)",
                    br + d
                );
                assert!(n.abs_diff(n_sym) <= 1, "{n} instants, {n_sym} symbols");
                if d == 0.0 {
                    let mut man = dp.clone();
                    man.auto_phase = false;
                    man.phase = r.timing.phase;
                    let r = demodulate(&s, &sel, &man, &sa_dsp::no_progress).unwrap();
                    let (m, _, _) = symbol_match(&r, br, &truth);
                    assert!(m >= 0.999, "sps {sps}, manual phase: {m}");
                }
            }
        }
    }

    /// At 4 samples per symbol and more the timing runs on the signal itself, unchanged
    /// (bit-identical to the direct path) — exactly 4 and 8 samples per symbol; the values
    /// there are cubic as before.
    #[test]
    fn timing_at_four_sps_and_more_is_the_direct_one() {
        for sps in [4.0, 8.000_3] {
            let (s, br, _) = two_sps_pd(48_000.0, sps, 60_000);
            let x = s.samples.as_real().unwrap();
            assert_eq!(
                symbol_timing(x, (1_000, 59_000), 48_000.0, br),
                symbol_timing_direct(x, (1_000, 59_000), 48_000.0, br),
                "sps {sps}"
            );
            let sel = Selection::default().with_time(1_000, 59_000);
            let r = demodulate(
                &s,
                &sel,
                &FskDemodParams::new(br, 2, -1.0, 1.0),
                &sa_dsp::no_progress,
            )
            .unwrap();
            for (&t, &v) in r.instants.iter().zip(&r.values).take(100) {
                assert_eq!(v, cubic_at(x, t));
            }
        }
    }

    /// The timing at ≈ 2 samples per symbol (the upsampling) reports progress inside the
    /// demodulator's timing stage (0.1…0.5) and stops when cancelled there.
    /// Away from exactly 2 samples per symbol (1.98 and 2.02: the mirror Fd − Br 1 % away,
    /// inside the search, where a line measured on block sums taken at the rate itself would
    /// be attenuated by the blocks), rectangular FSK-2 h 1 — aliased keying, whose copy has a
    /// clock line at the mirror as strong as the true one — is reported mirror-ambiguous, not
    /// locked, and follows the true Br entered at a fixed rate; GMSK (band-limited) is locked,
    /// not ambiguous.
    #[test]
    fn mirror_line_of_aliased_keying_is_found_off_two_sps() {
        let sr = 9600.0;
        for sps in [1.98, 2.02] {
            let br = sr / sps;
            let n_sym = 6000;
            let mut st = 0x1234_5678_9abc_def1u64;
            let dev: Vec<f64> = (0..n_sym)
                .map(|_| {
                    st ^= st >> 12;
                    st ^= st << 25;
                    st ^= st >> 27;
                    if st.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 63 == 1 {
                        br / 2.0
                    } else {
                        -br / 2.0
                    }
                })
                .collect();
            for pulse in [
                sa_gen::FreqPulse::Rect,
                sa_gen::FreqPulse::Gaussian { bt: 0.3 },
            ] {
                let gauss = !matches!(pulse, sa_gen::FreqPulse::Rect);
                let d: Vec<f64> = dev
                    .iter()
                    .map(|v| if gauss { v / 2.0 } else { *v })
                    .collect();
                let z = sa_gen::fm_symbols(
                    &sa_gen::FmParams {
                        sample_rate: sr,
                        carrier: 0.0,
                        baud: br,
                        len: (n_sym as f64 * sps) as usize,
                        amp: 0.5,
                        pulse,
                        complex: true,
                    },
                    &d,
                );
                let b = 0.49 * sr;
                let x = sa_dsp::discriminator::phase_detector(
                    &z,
                    sr,
                    Some((-b, b)),
                    None,
                    true,
                    &sa_dsp::no_progress,
                )
                .unwrap();
                let range = (100, x.len() - 100);
                let t = symbol_timing(&x, range, sr, br);
                assert!(
                    (t.br_tracked - br).abs() < 1e-4 * br,
                    "sps {sps} gauss {gauss}: tracked {} (true {br})",
                    t.br_tracked
                );
                if gauss {
                    assert!(t.locked && !t.mirror_ambiguous, "sps {sps} GMSK: {t:?}");
                } else {
                    assert!(
                        t.mirror_ambiguous && !t.locked,
                        "sps {sps} rect: locked {} ambiguous {}",
                        t.locked,
                        t.mirror_ambiguous
                    );
                    // Fixed rate: two track points per segment (and one at each end of the
                    // fragment), one slope.
                    assert!(t.track.len() <= 2 * t.segments + 2);
                }
            }
        }
    }

    #[test]
    fn two_sps_timing_reports_progress_and_cancels() {
        use std::sync::Mutex;
        let (s, br, _) = two_sps_pd(48_000.0, 1.999_98, 60_000);
        let sel = Selection::default().with_time(1_000, 59_000);
        let dp = FskDemodParams::new(br, 2, -br / 4.0, br / 4.0);
        let seen = Mutex::new(Vec::new());
        let p = |f: f32| {
            seen.lock().unwrap().push(f);
            std::ops::ControlFlow::Continue(())
        };
        demodulate(&s, &sel, &dp, &p).unwrap();
        let v = seen.into_inner().unwrap();
        assert!(
            v.iter().any(|&f| f > 0.1 && f < 0.5),
            "progress inside the timing stage: {v:?}"
        );
        // Cancelled as soon as the timing stage has started.
        let stop = |f: f32| {
            if f > 0.1 && f < 0.5 {
                std::ops::ControlFlow::Break(())
            } else {
                std::ops::ControlFlow::Continue(())
            }
        };
        assert!(matches!(
            demodulate(&s, &sel, &dp, &stop),
            Err(OpError::Cancelled)
        ));
        // The non-cancellable form gives the same timing as an uncancelled run.
        let x = s.samples.as_real().unwrap();
        assert_eq!(
            symbol_timing(x, (1_000, 59_000), 48_000.0, br),
            symbol_timing_with(x, (1_000, 59_000), 48_000.0, br, &sa_dsp::no_progress).unwrap()
        );
    }

    /// The Br limit is 0.6·Fd (≈ 1.67 samples per symbol): above it the demodulator refuses
    /// with a hint to resample up; just above Fd/2 it runs.
    /// A fragment longer than [`SELECT_SYMBOLS`] at 2 samples per symbol: the candidates are
    /// compared on windows and the winner timed over all of it block by block — locked on the
    /// true rate, progress reported per chunk of the full pass, and cancelled inside it.
    #[test]
    fn long_two_sps_fragment_is_timed_in_chunks_and_cancels() {
        use std::sync::Mutex;
        let sr = 48_000.0;
        let br = sr / 1.999_98;
        let len = 1_200_000;
        let z = sa_gen::msk(&sa_gen::MskParams {
            sample_rate: sr,
            carrier: 0.0,
            baud: br,
            len,
            amp: 0.5,
            bt: Some(0.5),
            complex: true,
            seed: 7,
        });
        let b = 0.49 * sr;
        let x = sa_dsp::discriminator::phase_detector(
            &z,
            sr,
            Some((-b, b)),
            None,
            true,
            &sa_dsp::no_progress,
        )
        .unwrap();
        let range = (1_000, len - 1_000);
        assert!(select_windows(range, sr / br).len() == SELECT_WINDOWS);
        let seen = Mutex::new(Vec::new());
        let p = |f: f32| {
            seen.lock().unwrap().push(f);
            std::ops::ControlFlow::Continue(())
        };
        let t = symbol_timing_with(&x, range, sr, 24_000.0, &p).unwrap();
        assert!((t.br_tracked - br).abs() < 0.01, "tracked {}", t.br_tracked);
        assert!(t.locked && !t.mirror_ambiguous);
        assert!(t.track.first().unwrap().0 < 0.01 * len as f64);
        assert!(t.track.last().unwrap().0 > 0.99 * len as f64);
        let v = seen.into_inner().unwrap();
        let in_pass = v.iter().filter(|&&f| f > 0.35 && f < 1.0).count();
        assert!(in_pass >= 2, "progress per chunk of the full pass: {v:?}");
        let stop = |f: f32| {
            if f > 0.4 {
                std::ops::ControlFlow::Break(())
            } else {
                std::ops::ControlFlow::Continue(())
            }
        };
        assert!(symbol_timing_with(&x, range, sr, 24_000.0, &stop).is_err());
    }

    #[test]
    fn br_limit_is_six_tenths_of_the_sample_rate() {
        let sr = 48_000.0;
        let p = |br: f64| FskDemodParams::new(br, 2, -1.0, 1.0);
        assert!(p(24_000.256).check(sr).is_ok());
        assert!(p(0.6 * sr).check(sr).is_ok());
        let e = p(0.6 * sr + 0.01).check(sr).unwrap_err();
        assert_eq!(
            e,
            "Br 28800.01 Bd is above 0.6 × the sample rate: resample up first"
        );
    }

    /// [`rephase_for_br`] keeps the boundary at the pivot (u(pivot) mod 1) and is the
    /// identity at the record start.
    #[test]
    fn rephase_keeps_the_boundary_at_the_pivot() {
        let (sr, b0, b1, pivot) = (96_000.0, 24_000.255, 24_000.3, 44_502_000.5);
        let p0 = 0.651;
        let p1 = rephase_for_br(p0, b0, b1, sr, pivot);
        let u = |br: f64, ph: f64| (pivot * br / sr - ph).rem_euclid(1.0);
        let d = (u(b0, p0) - u(b1, p1)).rem_euclid(1.0);
        assert!(d.min(1.0 - d) < 1e-9, "{d}");
        assert_eq!(rephase_for_br(p0, b0, b1, sr, 0.0), p0);
        assert!((0.0..1.0).contains(&p1));
    }
}
