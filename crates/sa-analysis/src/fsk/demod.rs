//! FSK-2 (D-1…D-4) and universal MFSK (D-10…D-14) demodulators working on a discriminator
//! output (the phase detector's WF document, or any real WF signal).
//!
//! # Symbol timing ([`symbol_timing`])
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
use sa_dsp::progress::Progress;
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
    /// Automatic phase synchronization (default on).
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
        if self.br * 2.0 > sr {
            return Err(format!("Br {} Bd is above half the sample rate", self.br));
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

impl Timing {
    /// Boundary phase φ (radians) at sample `n`: linear inside a segment, the value of the
    /// nearer segment end between segments.
    pub fn phase_at(&self, n: f64) -> f64 {
        let tr = &self.track;
        match tr.len() {
            0 => 0.0,
            1 => tr[0].1,
            _ => {
                let j = tr.partition_point(|p| p.0 <= n);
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

/// Auto phase synchronization (module docs) on `x[a..b]` (indices into the record).
pub fn symbol_timing(x: &[f32], range: (usize, usize), sr: f64, br: f64) -> Timing {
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
    let a = range.0;
    let sps = sr / br;
    let d1 = br1 - br;
    let blk = ((TIMING_BLOCK as f64 * sps).round() as usize).max(16);
    let cs = block_sums(x, range, blk, br1, sr);
    // Line-to-noise of each block: blocks without a clock (silence, noise, idle runs) are
    // dropped and split the record into segments that are timed independently. A signal
    // whose derivative has a weak line per block (C4FM) may leave only a few chance blocks:
    // the whole record as one segment is tried too, and the stronger clock line wins.
    let segs = segments(&cs, BLOCK_Q_MIN);
    let all = vec![(0..cs.len()).collect::<Vec<usize>>()];
    if segs != all && !cs.is_empty() {
        let ta = timing_from(&cs, &all, blk, sr, br, d1, a);
        let ts = timing_from(&cs, &segs, blk, sr, br, d1, a);
        return if ts.line_db >= ta.line_db { ts } else { ta };
    }
    timing_from(&cs, &segs, blk, sr, br, d1, a)
}

/// Timing from the block sums `cs` (at `br + d1`) grouped into `segs`.
fn timing_from(
    cs: &[BlockSum],
    segs: &[Vec<usize>],
    blk: usize,
    sr: f64,
    br: f64,
    d1: f64,
    a: usize,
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
        br1 / (4.0 * TIMING_BLOCK as f64),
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
    let u = |n: f64| n * br / sr + t.phase_at(n) / std::f64::consts::TAU;
    let mut k = (u(a as f64) - 0.5 - fine).ceil();
    let mut out: Vec<f64> = Vec::new();
    let mut guard = 0usize;
    loop {
        let target = k + 0.5 + fine;
        let mut n = (target - t.phase_at((target * sps).max(0.0)) / std::f64::consts::TAU) * sps;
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
    let timing = if p.auto_phase {
        symbol_timing(x, range, sr, p.br)
    } else {
        let ph = -std::f64::consts::TAU * p.phase;
        Timing {
            phase: p.phase.rem_euclid(1.0),
            track: vec![(a as f64, ph, 0)],
            br_tracked: p.br,
            line_db: f64::NAN,
            locked: false,
            segments: 1,
        }
    };
    if progress(0.5).is_break() {
        return Err(OpError::Cancelled);
    }
    // Instants: u(n) = Br·n/sr + φ(n)/2π = k + ½ + fine (u is an integer at the boundaries).
    let instants = decision_instants(&timing, p.br, sr, p.fine, (a, b));
    let lines = p.lines();
    let centre = p.rect_centre();
    let tf = |v: f32| -> f32 {
        if p.rectify {
            (f64::from(v) - centre).abs() as f32
        } else {
            v
        }
    };
    // Integrate-and-dump around the instant (a matched filter for a flat level): the mean of
    // the (rectified) signal over the central `integrate` symbols, ≈ 1 point per sample (at
    // most 33 points).
    let win = p.integrate.clamp(0.0, 0.9) * sps;
    let npts = (win.round() as usize).clamp(1, 33) | 1;
    let value_at = |t: f64| -> f32 {
        if npts == 1 {
            return tf(cubic_at(x, t));
        }
        let mut acc = 0.0f64;
        for j in 0..npts {
            let dt = (j as f64 / (npts - 1) as f64 - 0.5) * win;
            acc += f64::from(tf(cubic_at(x, t + dt)));
        }
        (acc / npts as f64) as f32
    };
    // Point samples (level display, D-3) and decision values (integrated when asked).
    let values: Vec<f32> = instants.par_iter().map(|&t| tf(cubic_at(x, t))).collect();
    let decision_values: Vec<f32> = if npts == 1 {
        values.clone()
    } else {
        instants.par_iter().map(|&t| value_at(t)).collect()
    };
    let threshold = (p.levels == 2).then(|| p.threshold.unwrap_or(0.5 * (lines[0] + lines[1])));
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
                    tf(cubic_at(x, t + dt))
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
