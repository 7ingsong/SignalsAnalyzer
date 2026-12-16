//! PhasePlane quality curve (P-44, GitHub #25 stage 2): a per-block quality metric along the
//! V range of a record (the whole record without V markers), so the user can pick the parts
//! that are good for demodulation.
//!
//! The range is cut into blocks of `block_symbols` symbols at the entered BR (automatic:
//! about [`AUTO_BLOCKS`] blocks, at least [`MIN_BLOCK_SYMBOLS`] symbols each). Every block is
//! demodulated **on its own** with the window's current parameters (Carrier, BR, n-Ary /
//! QAM, RRC, PLL, Synch BR, AFC, offset mode; one pass), as `Start` on that segment would
//! (P-43), but from a lead-in of [`lead_symbols`] before it, over which the loops shift gear
//! from PLL Fast to the entered speed, so the AFC and the loops have acquired when the
//! statistics of the block start. The lead-in stays inside the range and starts after a
//! silent stretch before the block (digital silence or noise 20 dB below the block, measured
//! over 4 symbols at a time; also past such a stretch at the block's start), so a burst after
//! a gap is acquired at PLL Fast from its start. A lead-in cut short so gets a shorter one:
//! when it is less than a quarter of lead-in plus block (the first block, which has none),
//! the statistics start a quarter of the way in; the gear shift still lasts a whole lead-in
//! from where the loops start, so such a block is measured while the loops still narrow
//! (between Fast and the entered speed) rather than by loops narrowed before they acquired.
//! The metric of a block is the P-20 relative S/N of that demodulation
//! ([`DemodStats::snr_db`]: the MER with carrier lock, else the smaller of the
//! decision-directed and the decision-free M2M4 MER), clamped to
//! [`M2M4_FLOOR_DB`]…[`MAX_DB`]; a block whose strobes look like noise
//! ([`DemodStats::mer_floor`]) or that cannot be demodulated reads [`M2M4_FLOOR_DB`].
//! Non-finite samples count as 0. Blocks run in parallel (rayon); progress and
//! cancellation are per block.
//!
//! **The adaptive equalizer (P-35 stage 1, P-46) is not used** (always off, whatever the
//! window's `Equalizer` box): the curve rates the record as received, so the parts with
//! intersymbol distortion stand out and the curve stays comparable with the equalizer on or
//! off; a block of 256 symbols would also be too short for the CMA to converge in. Toggling
//! the equalizer does not make the curve stale.
//!
//! Accuracy: a block of 256 symbols (the shortest) reads its MER within about ±1.5 dB at
//! Es/N0 20…25 dB (BPSK / QPSK, PLL Quick); a 10 dB S/N difference between two parts of a
//! record is seen on every block.
//!
//! [`DemodStats::snr_db`]: crate::phaseplane::DemodStats::snr_db
//! [`DemodStats::mer_floor`]: crate::phaseplane::DemodStats::mer_floor

use std::ops::ControlFlow;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use rayon::prelude::*;
use sa_core::{Complex32, Samples, Selection, Signal};
use sa_dsp::progress::Progress;
use serde::Serialize;

use crate::isd_view::range_of;
use crate::ops::OpError;
use crate::phaseplane::{
    self, ConstellationKind, DemodParams, M2M4_FLOOR_DB, OffsetMode, PllSpeed, noise_baseline,
};

/// Blocks of the automatic block length over the range.
pub const AUTO_BLOCKS: usize = 300;
/// Fewest symbols of a block (the automatic length; an entered length is raised to it).
pub const MIN_BLOCK_SYMBOLS: usize = 256;
/// Symbols of the lead-in demodulated before a block with PLL Fast (the AFC measures over
/// 512 symbols); the slower loops get longer ones ([`lead_symbols`]).
pub const LEAD_SYMBOLS: usize = 512;

/// Symbols of the lead-in before a block for a PLL speed: 512 (Fast, Hard), 1024 (Medium), 2048
/// (Slow). Over the lead-in the loops shift gear from Fast to the entered speed (Fast for
/// the first half, then their bandwidths narrow geometrically,
/// [`SymbolSync::set_fast_until`]), so the slower loops acquire as fast as PLL Fast and have
/// settled at the entered speed when the block's statistics start; the second half grows
/// with the loops' time constant (clock `B_n·T` 0.01 / 0.004 / 0.001). A clean BPSK record
/// at Es/N0 ≈ 30 dB reads 27…31 dB on every 256-symbol block with every speed.
///
/// [`SymbolSync::set_fast_until`]: crate::phaseplane::SymbolSync::set_fast_until
pub fn lead_symbols(pll: PllSpeed) -> usize {
    match pll {
        PllSpeed::Fast | PllSpeed::Hard => LEAD_SYMBOLS,
        PllSpeed::Medium => 2 * LEAD_SYMBOLS,
        PllSpeed::Slow => 4 * LEAD_SYMBOLS,
    }
}
/// Fewest symbols of the range (one block).
pub const MIN_SYMBOLS: usize = 32;
/// Most blocks of a curve (longer records get longer blocks).
pub const MAX_BLOCKS: usize = 4000;
/// Highest metric value (a noise-free block reads an infinite MER).
pub const MAX_DB: f64 = 60.0;
/// Blocks of the median of [`QualityCurve::smoothed`].
pub const SMOOTH_BLOCKS: usize = 5;
/// The best part of a curve: smoothed values this far below the highest one
/// ([`QualityCurve::good_level`]), dB.
pub const CLUSTER_DB: f64 = 8.0;
/// Most consecutive blocks below the good level a good segment bridges
/// ([`QualityCurve::best_run`]).
pub const MAX_DIP_BLOCKS: usize = 2;

/// Parameters of [`compute`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct QualityParams {
    /// The demodulator settings (passes, NonStop, trajectory and the stored symbols are
    /// set per block).
    pub demod: DemodParams,
    /// Symbols per block at the entered BR; 0: automatic.
    pub block_symbols: usize,
}

/// One block of the curve.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct QualityBlock {
    /// Samples `[start, end)` (absolute).
    pub start: usize,
    pub end: usize,
    /// The metric: relative S/N (MER) of the block, dB, in [`M2M4_FLOOR_DB`]…[`MAX_DB`].
    pub db: f64,
    /// No constellation found (noise, or the block could not be demodulated): `db` is the
    /// floor.
    pub floor: bool,
    /// The carrier lamp of the block's demodulation (P-25).
    pub carrier_locked: bool,
    /// The clock lamp.
    pub clock_locked: bool,
}

/// Result of [`compute`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct QualityCurve {
    /// The parameters it was computed with (the offset mode `Auto` resolved).
    pub params: QualityParams,
    /// Blocks in time order, covering `range` without gaps.
    pub blocks: Vec<QualityBlock>,
    /// The analysed V range (absolute samples).
    pub range: (usize, usize),
    /// Sample rate of the record.
    pub sample_rate: f64,
    /// Symbols per block used.
    pub block_symbols: usize,
    /// MER of this constellation on noise, dB ([`noise_baseline`]): a block well above it
    /// holds a constellation.
    pub baseline_db: f64,
}

impl QualityCurve {
    /// Index of the block holding sample `s` (`None` outside the range).
    pub fn block_at(&self, s: usize) -> Option<usize> {
        let k = self.blocks.partition_point(|b| b.end <= s);
        self.blocks.get(k).filter(|b| b.start <= s).map(|_| k)
    }

    /// Samples `[start, end)` of the blocks `i0..=i1` (either order; clamped to the curve).
    pub fn span(&self, i0: usize, i1: usize) -> Option<(usize, usize)> {
        let n = self.blocks.len();
        if n == 0 {
            return None;
        }
        let (a, b) = (i0.min(i1).min(n - 1), i0.max(i1).min(n - 1));
        Some((self.blocks[a].start, self.blocks[b].end))
    }

    /// Highest metric of the curve (`None` without blocks).
    pub fn max_db(&self) -> Option<f64> {
        self.blocks.iter().map(|b| b.db).reduce(f64::max)
    }

    /// The metric of every block, the floor as [`M2M4_FLOOR_DB`].
    fn values(&self) -> Vec<f64> {
        self.blocks
            .iter()
            .map(|b| if b.floor { M2M4_FLOOR_DB } else { b.db })
            .collect()
    }

    /// The metric smoothed by a median of [`SMOOTH_BLOCKS`] blocks (three on curves of three
    /// or four blocks, none on shorter ones; the window is shifted inside the curve at its
    /// ends, so the first and last blocks get a full median too): one or two blocks' dip or
    /// spike do not decide a segment, and a step between two levels stays where it is.
    pub fn smoothed(&self) -> Vec<f64> {
        let v = self.values();
        let n = v.len();
        let w = if n >= SMOOTH_BLOCKS {
            SMOOTH_BLOCKS
        } else if n >= 3 {
            3
        } else {
            1
        };
        (0..n)
            .map(|i| {
                let lo = i.saturating_sub(w / 2).min(n - w);
                let mut win = v[lo..lo + w].to_vec();
                win.sort_by(f64::total_cmp);
                win[w / 2]
            })
            .collect()
    }

    /// The level a block of the good segment reaches ([`Self::best_run`]): `drop_db` below
    /// the typical level of the best part of the curve, the median of the smoothed values
    /// within [`CLUSTER_DB`] (at least 3 × `drop_db`) of the highest one. A median, not the
    /// highest value: 256-symbol blocks of one clean stretch spread several dB at high S/N
    /// (QAM-16, 8PSK), and the highest of those estimates is not the stretch's level.
    /// `None` when every block is at the floor.
    pub fn good_level(&self, drop_db: f64) -> Option<f64> {
        let drop = drop_db.max(0.0);
        let sm = self.smoothed();
        let hi = sm
            .iter()
            .copied()
            .filter(|&d| d > M2M4_FLOOR_DB)
            .reduce(f64::max)?;
        let span = CLUSTER_DB.max(3.0 * drop);
        let mut top: Vec<f64> = sm
            .into_iter()
            .filter(|&d| d > M2M4_FLOOR_DB && d >= hi - span)
            .collect();
        top.sort_by(f64::total_cmp);
        Some(top[top.len() / 2] - drop)
    }

    /// The good runs of the curve (inclusive block indices, in time order), see
    /// [`Self::best_run`]: with `t` = [`Self::good_level`], a block is good when its
    /// [`Self::smoothed`] metric reaches `t`; a run of good blocks bridges up to
    /// [`MAX_DIP_BLOCKS`] blocks (not at the floor) whose smoothed metric is at most another
    /// `drop_db` below `t`; at each end it takes up to [`MAX_DIP_BLOCKS`] more blocks whose
    /// own metric is at most `drop_db` below `t` (at a step to a bad part the median of the
    /// last good blocks takes the lower good values and can read low); runs that then
    /// overlap or touch are one run. Every good block lies in a run, the runs are disjoint
    /// and not adjacent, and the blocks next to a run are not good. Empty when every block
    /// is at the floor.
    pub fn good_runs(&self, drop_db: f64) -> Vec<(usize, usize)> {
        let Some(t) = self.good_level(drop_db) else {
            return Vec::new();
        };
        let drop = drop_db.max(0.0);
        let (v, sm) = (self.values(), self.smoothed());
        let n = v.len();
        let good = |i: usize| sm[i] > M2M4_FLOOR_DB && sm[i] >= t;
        let weak = |i: usize| sm[i] > M2M4_FLOOR_DB && sm[i] >= t - drop;
        let raw = |i: usize| v[i] > M2M4_FLOOR_DB && v[i] >= t - drop;
        let mut runs: Vec<(usize, usize)> = Vec::new();
        let mut i = 0;
        while i < n {
            if !good(i) {
                i += 1;
                continue;
            }
            // Good blocks, across short dips.
            let mut j = i;
            let mut k = i + 1;
            while k < n && k - j <= MAX_DIP_BLOCKS + 1 {
                if good(k) {
                    j = k;
                } else if !weak(k) {
                    break;
                }
                k += 1;
            }
            // The ends: up to MAX_DIP_BLOCKS neighbours whose own metric is close.
            let (mut a, mut b) = (i, j);
            while a > 0 && i - a < MAX_DIP_BLOCKS && raw(a - 1) {
                a -= 1;
            }
            while b + 1 < n && b - j < MAX_DIP_BLOCKS && raw(b + 1) {
                b += 1;
            }
            // An end taken by its own metric can reach the previous run: one run.
            match runs.last_mut() {
                Some(last) if a <= last.1 + 1 => last.1 = last.1.max(b),
                _ => runs.push((a, b)),
            }
            i = j + 1;
        }
        runs
    }

    /// The good segment to demodulate (inclusive block indices): the longest of
    /// [`Self::good_runs`] in samples, the earliest on a tie; `None` when every block is at
    /// the floor.
    pub fn best_run(&self, drop_db: f64) -> Option<(usize, usize)> {
        let mut out: Option<(usize, usize, usize)> = None;
        for (a, b) in self.good_runs(drop_db) {
            let len = self.blocks[b].end - self.blocks[a].start;
            if out.is_none_or(|(_, _, l)| len > l) {
                out = Some((a, b, len));
            }
        }
        out.map(|(a, b, _)| (a, b))
    }
}

/// The block bounds of `range` for `block_symbols` symbols at `br` (0: automatic).
pub fn block_bounds(
    range: (usize, usize),
    sr: f64,
    br: f64,
    block_symbols: usize,
) -> (usize, Vec<(usize, usize)>) {
    let len = range.1.saturating_sub(range.0);
    let sps = sr / br;
    let symbols = len as f64 / sps;
    let auto = (symbols / AUTO_BLOCKS as f64).ceil() as usize;
    let mut bs = if block_symbols == 0 {
        auto
    } else {
        block_symbols
    }
    .max(MIN_BLOCK_SYMBOLS);
    // Longer records: longer blocks, at most MAX_BLOCKS of them.
    bs = bs.max((symbols / MAX_BLOCKS as f64).ceil() as usize);
    // Whole blocks of at least `bs` symbols (the remainder spread over them).
    let n = ((symbols / bs as f64).floor() as usize).max(1);
    let bounds = (0..n)
        .map(|i| (range.0 + i * len / n, range.0 + (i + 1) * len / n))
        .collect();
    (bs, bounds)
}

/// The quality curve of the V range of `sel` in `signal` (see the module docs).
pub fn compute(
    signal: &Signal,
    sel: &Selection,
    p: &QualityParams,
    progress: Progress<'_>,
) -> Result<QualityCurve, OpError> {
    let sr = signal.info.sample_rate;
    p.demod.check(signal).map_err(OpError::Invalid)?;
    let range = range_of(sel, signal.samples.len());
    let len = range.1 - range.0;
    if (len as f64) * p.demod.br / sr < MIN_SYMBOLS as f64 {
        return Err(OpError::Invalid(format!(
            "the fragment is too short for the quality curve (fewer than {MIN_SYMBOLS} symbols)"
        )));
    }
    let (bs, bounds) = block_bounds(range, sr, p.demod.br, p.block_symbols);
    let lead = (lead_symbols(p.demod.pll) as f64 * sr / p.demod.br).round() as usize;
    let n = bounds.len();
    let stop = AtomicBool::new(false);
    let done = AtomicUsize::new(0);
    let report = Mutex::new(());
    let inner = |_: f32| {
        if stop.load(Ordering::Relaxed) {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    };
    if progress(0.0).is_break() {
        return Err(OpError::Cancelled);
    }
    // The offset mode `Auto` (P-22) is resolved once, on the start of the range.
    let mut dp = p.demod;
    // The record as received (module docs).
    dp.eq = phaseplane::EqParams::default();
    if dp.offset == OffsetMode::Auto {
        let auto = dp.kind == ConstellationKind::Psk && dp.n_ary == 4;
        // On a copy of the stretch it uses, non-finite samples as 0.
        let m = ((phaseplane::OFFSET_DETECT_SYMBOLS as f64 * sr / dp.br).ceil() as usize).min(len);
        let head = finite_copy(signal, (range.0, range.0 + m));
        let detect = || phaseplane::detect_offset(&head, (0, m), &dp, &inner);
        dp.offset = match auto.then(detect) {
            Some(Ok(d)) if d.offset => OffsetMode::On,
            Some(Err(OpError::Cancelled)) => return Err(OpError::Cancelled),
            _ => OffsetMode::Off,
        };
    }
    let blocks: Vec<Option<QualityBlock>> = bounds
        .par_iter()
        .map(|&b| {
            if stop.load(Ordering::Relaxed) {
                return None;
            }
            let q = block_quality(signal, range.0, b, lead, sr / dp.br, &dp, &inner);
            let d = done.fetch_add(1, Ordering::Relaxed) + 1;
            let _g = report.lock().unwrap_or_else(|e| e.into_inner());
            if progress(d as f32 / n as f32).is_break() {
                stop.store(true, Ordering::Relaxed);
            }
            q
        })
        .collect();
    if stop.load(Ordering::Relaxed) {
        return Err(OpError::Cancelled);
    }
    let blocks = blocks
        .into_iter()
        .collect::<Option<Vec<_>>>()
        .ok_or(OpError::Cancelled)?;
    let mut params = *p;
    params.demod.offset = dp.offset;
    Ok(QualityCurve {
        params,
        blocks,
        range,
        sample_rate: sr,
        block_symbols: bs,
        baseline_db: noise_baseline(&p.demod.constellation()).1,
    })
}

/// A copy of samples `[a, e)` of `signal` with non-finite samples as 0.
fn finite_copy(signal: &Signal, (a, e): (usize, usize)) -> Signal {
    let z = |v: f32| if v.is_finite() { v } else { 0.0 };
    let samples: Samples = match &signal.samples {
        Samples::Real(x) => x[a..e].iter().map(|&v| z(v)).collect::<Vec<_>>().into(),
        Samples::Complex(x) => x[a..e]
            .iter()
            .map(|v| Complex32::new(z(v.re), z(v.im)))
            .collect::<Vec<_>>()
            .into(),
    };
    Signal::new(samples, signal.info.sample_rate, "block")
}

/// Symbols of one power measurement of [`live_start`].
const SILENCE_CHUNK_SYMBOLS: usize = 4;
/// A stretch whose power is this far below the block's is silence ([`live_start`]), dB.
const SILENCE_DB: f64 = 20.0;

/// The first sample of the signal before block `[s, e)` since `a`: after the last stretch
/// of `chunk` samples (going back from `s`) whose mean power is [`SILENCE_DB`] below the
/// block's, and past the silent stretches that follow it into the block. A burst after a gap
/// (digital silence, or noise well below the signal) is so acquired at PLL Fast from its
/// start, not by loops that shifted gear down in the silence; without silence: `a`.
/// Non-finite samples count as 0.
fn live_start(signal: &Signal, a: usize, (s, e): (usize, usize), chunk: usize) -> usize {
    let pw = |i: usize, j: usize| -> f64 {
        let sum: f64 = match &signal.samples {
            Samples::Real(x) => x[i..j]
                .iter()
                .filter(|v| v.is_finite())
                .map(|&v| f64::from(v) * f64::from(v))
                .sum(),
            Samples::Complex(x) => x[i..j]
                .iter()
                .filter(|v| v.re.is_finite() && v.im.is_finite())
                .map(|v| f64::from(v.norm_sqr()))
                .sum(),
        };
        sum / (j - i).max(1) as f64
    };
    let block = pw(s, e);
    if block <= 0.0 || e <= s {
        return a;
    }
    let thr = block * 10f64.powf(-SILENCE_DB / 10.0);
    // Back from the block's start to the last silent stretch.
    let mut k = s;
    let mut silent = false;
    while k >= a + chunk {
        if pw(k - chunk, k) < thr {
            silent = true;
            break;
        }
        k -= chunk;
    }
    if !silent {
        return a;
    }
    // On past the silence (also into the block).
    while k + chunk <= e && pw(k, k + chunk) < thr {
        k += chunk;
    }
    k
}

/// Demodulate block `[s, e)` from a lead-in of `lead` samples before it (not before `from`,
/// and not before a silent stretch, [`live_start`]; without one the first quarter of the
/// block, or of its part after the silence, is the lead-in); `sps`: samples per symbol.
/// `None` when cancelled.
#[allow(clippy::too_many_arguments)]
fn block_quality(
    signal: &Signal,
    from: usize,
    (s, e): (usize, usize),
    lead: usize,
    sps: f64,
    p: &DemodParams,
    progress: Progress<'_>,
) -> Option<QualityBlock> {
    let a = s.saturating_sub(lead).max(from.min(s));
    let chunk = ((SILENCE_CHUNK_SYMBOLS as f64 * sps).round() as usize).max(1);
    let a = live_start(signal, a, (s, e), chunk);
    // Without clock recovery (a re-timed signal: the ISD corrector's output at 8 samples per
    // symbol, P-55) the demodulator samples at a fixed phase from where it starts: the start
    // must lie on the signal's symbol grid (from the range's start, as a whole-range
    // demodulation samples), else every strobe is off by `start mod sps` samples.
    let a = if p.clock_recovery || !(sps.is_finite() && sps > 0.0) {
        a
    } else {
        let k = ((a - from) as f64 / sps).floor();
        (from + (k * sps).round() as usize).min(a)
    };
    let stats_at = s.max(a + (e - a) / 4);
    // The gear shift takes a whole lead-in from where the loops start, also when that is
    // cut short (the range's start, a silence): the block is then measured while the loops
    // still narrow, rather than by loops narrowed before they acquired.
    let gear_end = stats_at.max(a + lead);
    let finite = match &signal.samples {
        Samples::Real(x) => x[a..e].iter().all(|v| v.is_finite()),
        Samples::Complex(x) => x[a..e].iter().all(|v| v.re.is_finite() && v.im.is_finite()),
    };
    // The loops shift gear from Fast to the entered speed over the lead-in.
    let r = if finite {
        phaseplane::demod_stats_acquired(signal, (a, e), p, Some(gear_end), stats_at, progress)
    } else {
        // Non-finite samples count as 0 (a copy of this stretch only).
        let clean = finite_copy(signal, (a, e));
        let (at, g) = (stats_at - a, gear_end - a);
        phaseplane::demod_stats_acquired(&clean, (0, e - a), p, Some(g), at, progress)
    };
    let (db, floor, carrier_locked, clock_locked) = match r {
        Ok(st) => {
            let bad = st.mer_floor || st.snr_db.is_nan();
            let db = if bad {
                M2M4_FLOOR_DB
            } else {
                st.snr_db.clamp(M2M4_FLOOR_DB, MAX_DB)
            };
            (db, bad, st.carrier_locked, st.clock_locked)
        }
        Err(OpError::Cancelled) => return None,
        // Cannot be demodulated: the floor.
        Err(_) => (M2M4_FLOOR_DB, true, false, false),
    };
    Some(QualityBlock {
        start: s,
        end: e,
        db,
        floor,
        carrier_locked,
        clock_locked,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::phaseplane::PllSpeed;

    const SR: f64 = 8000.0;
    const BR: f64 = 1000.0;
    const FC: f64 = 1800.0;

    fn clean(c: sa_gen::Constellation, len: usize, complex: bool) -> Samples {
        clean_seed(c, len, complex, 11)
    }

    fn clean_seed(c: sa_gen::Constellation, len: usize, complex: bool, seed: u64) -> Samples {
        sa_gen::shaped(&sa_gen::ShapedParams {
            constellation: c,
            pulse: sa_gen::Pulse::rrc(0.35),
            sample_rate: SR,
            carrier: if complex { 300.0 } else { FC },
            baud: BR,
            len,
            amp: 0.3,
            complex,
            seed,
        })
    }

    /// BPSK whose first half is at `snr_a` dB and second half at `snr_b` dB.
    fn two_halves(len: usize, snr_a: f64, snr_b: f64) -> Signal {
        two_halves_seed(len, snr_a, snr_b, 0)
    }

    fn two_halves_seed(len: usize, snr_a: f64, snr_b: f64, seed: u64) -> Signal {
        let x = clean_seed(sa_gen::Constellation::Bpsk, len, false, 11 + seed);
        let a = sa_gen::add_awgn(&x, snr_a, 1 + 2 * seed);
        let b = sa_gen::add_awgn(&x, snr_b, 2 + 2 * seed);
        let (a, b) = (a.as_real().unwrap(), b.as_real().unwrap());
        let v: Vec<f32> = (0..len)
            .map(|i| if i < len / 2 { a[i] } else { b[i] })
            .collect();
        Signal::new(v.into(), SR, "t")
    }

    fn params(n_ary: u32) -> QualityParams {
        QualityParams {
            demod: DemodParams {
                carrier: FC,
                br: BR,
                n_ary,
                pll: PllSpeed::Fast,
                ..DemodParams::default()
            },
            block_symbols: 0,
        }
    }

    fn mean(v: &[QualityBlock]) -> f64 {
        v.iter().map(|b| b.db).sum::<f64>() / v.len() as f64
    }

    /// Golden (P-44): a BPSK record whose second half has added noise reads clearly worse
    /// there, and the best run is the clean half (four records, the carrier entered 4 Hz
    /// off).
    #[test]
    fn noisy_half_is_worse_and_the_best_run_is_the_clean_half() {
        for seed in 0..4 {
            noisy_half(seed);
        }
    }

    fn noisy_half(seed: u64) {
        let len = 160_000; // 20 s at 1000 Bd: 20 000 symbols
        let s = two_halves_seed(len, 25.0, 3.0, seed);
        let mut p = params(2);
        p.demod.carrier += 4.0;
        let c = compute(&s, &Selection::default(), &p, &sa_dsp::no_progress).unwrap();
        assert_eq!(c.range, (0, len));
        assert!(c.blocks.len() >= 60, "{}", c.blocks.len());
        // Contiguous, covering the range.
        assert_eq!(c.blocks[0].start, 0);
        assert_eq!(c.blocks.last().unwrap().end, len);
        assert!(c.blocks.windows(2).all(|w| w[0].end == w[1].start));
        let half = len / 2;
        let first: Vec<_> = c.blocks.iter().filter(|b| b.end <= half).copied().collect();
        let second: Vec<_> = c
            .blocks
            .iter()
            .filter(|b| b.start >= half)
            .copied()
            .collect();
        let (ma, mb) = (mean(&first), mean(&second));
        assert!(
            ma > mb + 8.0,
            "seed {seed}: clean {ma:.1} dB, noisy {mb:.1} dB"
        );
        // Every clean block beats every noisy one.
        let worst_clean = first.iter().map(|b| b.db).fold(f64::INFINITY, f64::min);
        let best_noisy = second
            .iter()
            .map(|b| b.db)
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(
            worst_clean > best_noisy + 3.0,
            "seed {seed}: {worst_clean} vs {best_noisy}"
        );
        assert!(
            first.iter().all(|b| b.carrier_locked),
            "seed {seed}: {first:?}"
        );
        // The good segment: the clean half, within one block.
        let (i0, i1) = c.best_run(3.0).unwrap();
        let (a, b) = c.span(i0, i1).unwrap();
        let blk = len / c.blocks.len();
        assert!(a <= blk, "seed {seed}: {a} {:?}", c.blocks);
        assert!(
            b.abs_diff(half) <= blk,
            "seed {seed}: {b} vs {half} {:?}",
            c.blocks
        );
    }

    /// The same on I/Q QPSK with the offset mode `Auto` resolved once.
    #[test]
    fn iq_qpsk_and_auto_offset() {
        let len = 80_000;
        let x = clean(sa_gen::Constellation::Qpsk, len, true);
        let s = Signal::new(sa_gen::add_awgn(&x, 22.0, 3), SR, "t");
        let mut p = params(4);
        p.demod.carrier = 300.0;
        p.demod.offset = OffsetMode::Auto;
        let c = compute(&s, &Selection::default(), &p, &sa_dsp::no_progress).unwrap();
        assert_eq!(c.params.demod.offset, OffsetMode::Off);
        let m = mean(&c.blocks);
        assert!(m > 12.0, "{m}");
        assert!(c.blocks.iter().all(|b| !b.floor));
    }

    /// Review: OQPSK with NaN at the start of the range is still detected (the detection
    /// runs on a copy with non-finite samples as 0).
    #[test]
    fn auto_offset_on_oqpsk_with_nan_at_the_start() {
        let len = 80_000;
        let x = sa_gen::shaped_with(
            &sa_gen::ShapedParams {
                constellation: sa_gen::Constellation::Qpsk,
                pulse: sa_gen::Pulse::rrc(0.35),
                sample_rate: SR,
                carrier: 300.0,
                baud: BR,
                len,
                amp: 0.3,
                complex: true,
                seed: 12,
            },
            &sa_gen::ShapedExtra {
                q_offset: true,
                ..sa_gen::ShapedExtra::default()
            },
        );
        let mut v = sa_gen::add_awgn(&x, 22.0, 5).as_complex().unwrap().to_vec();
        for z in &mut v[100..140] {
            *z = Complex32::new(f32::NAN, f32::INFINITY);
        }
        let s = Signal::new(v.into(), SR, "t");
        let mut p = params(4);
        p.demod.carrier = 300.0;
        p.demod.offset = OffsetMode::Auto;
        let c = compute(&s, &Selection::default(), &p, &sa_dsp::no_progress).unwrap();
        assert_eq!(c.params.demod.offset, OffsetMode::On);
        let good = c.blocks.iter().filter(|b| b.carrier_locked).count();
        assert!(good * 10 >= c.blocks.len() * 9, "{:?}", c.blocks);
    }

    /// The V range of the selection and an entered block length.
    #[test]
    fn selection_and_block_length() {
        let s = two_halves(80_000, 25.0, 25.0);
        let sel = Selection::default().with_time(8_000, 48_000);
        let mut p = params(2);
        p.block_symbols = 500;
        let c = compute(&s, &sel, &p, &sa_dsp::no_progress).unwrap();
        assert_eq!(c.range, (8_000, 48_000));
        assert_eq!(c.block_symbols, 500);
        // 5000 symbols / 500.
        assert_eq!(c.blocks.len(), 10);
        assert_eq!(c.blocks[0].start, 8_000);
        assert_eq!(c.blocks[9].end, 48_000);
        assert_eq!(c.block_at(8_000), Some(0));
        assert_eq!(c.block_at(47_999), Some(9));
        assert_eq!(c.block_at(48_000), None);
        assert_eq!(c.block_at(7_999), None);
        assert_eq!(c.span(3, 1), Some((c.blocks[1].start, c.blocks[3].end)));
        assert_eq!(c.span(1, 99), Some((c.blocks[1].start, 48_000)));
        // Too small a block length is raised.
        p.block_symbols = 3;
        let c = compute(&s, &sel, &p, &sa_dsp::no_progress).unwrap();
        assert_eq!(c.block_symbols, MIN_BLOCK_SYMBOLS);
    }

    /// Edge cases: non-finite samples count as 0, silence and noise are at the floor, a
    /// short fragment and invalid parameters are refused, cancellation.
    #[test]
    fn edge_cases() {
        let len = 40_000;
        let x = clean(sa_gen::Constellation::Bpsk, len, false);
        let mut v = sa_gen::add_awgn(&x, 25.0, 4).as_real().unwrap().to_vec();
        // A burst of NaN / ∞ in the middle: those blocks still compute, the rest is good.
        for (i, s) in v[20_000..20_400].iter_mut().enumerate() {
            *s = if i % 2 == 0 { f32::NAN } else { f32::INFINITY };
        }
        // Silence at the end.
        for s in &mut v[36_000..] {
            *s = 0.0;
        }
        let s = Signal::new(v.into(), SR, "t");
        let c = compute(&s, &Selection::default(), &params(2), &sa_dsp::no_progress).unwrap();
        assert!(c.blocks.iter().all(|b| b.db.is_finite()));
        let good = c
            .blocks
            .iter()
            .filter(|b| b.end <= 19_000)
            .all(|b| b.db > 15.0);
        assert!(good, "{:?}", c.blocks);
        let nan_block = c.block_at(20_200).unwrap();
        assert!(c.blocks[nan_block].db.is_finite());
        let silent = c.block_at(39_000).unwrap();
        assert!(c.blocks[silent].floor, "{:?}", c.blocks[silent]);
        assert_eq!(c.blocks[silent].db, M2M4_FLOOR_DB);

        // Noise only: no good segment.
        let noise = sa_gen::add_awgn(&Samples::Real(vec![0.0f32; len].into()), 0.0, 9);
        let n = Signal::new(noise, SR, "n");
        if let Ok(c) = compute(&n, &Selection::default(), &params(2), &sa_dsp::no_progress) {
            assert!(c.blocks.iter().all(|b| !b.carrier_locked));
        }

        // Too short.
        let short = Selection::default().with_time(0, 200);
        assert!(matches!(
            compute(&s, &short, &params(2), &sa_dsp::no_progress),
            Err(OpError::Invalid(_))
        ));
        // Invalid parameters.
        let mut p = params(2);
        p.demod.br = 0.0;
        assert!(compute(&s, &Selection::default(), &p, &sa_dsp::no_progress).is_err());
        // Cancelled.
        let cancel = |f: f32| {
            if f > 0.2 {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        };
        assert!(matches!(
            compute(&s, &Selection::default(), &params(2), &cancel),
            Err(OpError::Cancelled)
        ));
    }

    /// `best_run` rules on a hand-made curve.
    #[test]
    fn best_run_rules() {
        let mk = |db: &[f64]| QualityCurve {
            params: params(2),
            blocks: db
                .iter()
                .enumerate()
                .map(|(i, &d)| QualityBlock {
                    start: i * 10,
                    end: i * 10 + 10,
                    db: d,
                    floor: d <= M2M4_FLOOR_DB,
                    carrier_locked: true,
                    clock_locked: true,
                })
                .collect(),
            range: (0, db.len() * 10),
            sample_rate: SR,
            block_symbols: 64,
            baseline_db: 0.0,
        };
        // The one-block dip at 3 and the two-block dip at 8, 9 are smoothed away; the window
        // stays inside the curve at its ends.
        let c = mk(&[
            20.0, 20.0, 19.0, 5.0, 18.5, 19.5, 18.0, 20.0, 3.0, 2.0, 15.0, 16.0,
        ]);
        let sm = c.smoothed();
        assert_eq!(
            sm,
            [
                19.0, 19.0, 19.0, 19.0, 18.5, 18.5, 18.5, 18.0, 15.0, 15.0, 15.0, 15.0
            ]
        );
        // The level: the median of the smoothed values within 8 dB of the highest.
        assert_eq!(c.good_level(3.0), Some(15.5));
        assert_eq!(c.best_run(3.0), Some((0, 7)));
        // Block 7 (smoothed 18.0 < 18.5) is taken at the end by its own metric (20).
        assert_eq!(c.good_level(0.0), Some(18.5));
        assert_eq!(c.best_run(0.0), Some((0, 7)));
        assert_eq!(c.best_run(1.0), Some((0, 7)));
        // One block's spike does not decide the segment.
        assert_eq!(
            mk(&[10.0, 10.0, 30.0, 10.0, 10.0]).best_run(3.0),
            Some((0, 4))
        );
        let rep = |v: &[f64], k: usize| v.iter().copied().cycle().take(k).collect::<Vec<_>>();
        // A clean part whose blocks spread 9 dB (high S/N): one segment, to its last block.
        let spread = [
            rep(&[34.0, 28.0, 35.0, 29.0, 33.0, 27.0, 36.0, 30.0], 12),
            vec![12.0; 12],
        ];
        assert_eq!(mk(&spread.concat()).best_run(3.0), Some((0, 11)));
        // A step to a bad part: the last good block (smoothed 24 with the bad ones) is kept.
        let step = [vec![30.0, 30.0, 30.0, 24.0, 30.0], vec![10.0; 5]].concat();
        assert_eq!(mk(&step).smoothed()[4], 24.0);
        assert_eq!(mk(&step).best_run(3.0), Some((0, 4)));
        // A shallow two-block dip is bridged, a deep one is not.
        let dip = |d: f64| [vec![30.0; 8], vec![d, d, 30.0, d], vec![30.0; 8]].concat();
        assert_eq!(mk(&dip(25.0)).smoothed()[9..11], [25.0, 25.0]);
        assert_eq!(mk(&dip(25.0)).best_run(3.0), Some((0, 19)));
        assert_eq!(mk(&dip(20.0)).best_run(3.0), Some((10, 19)));
        // Review: a run whose end is taken by its own metric reaches the next run: one run,
        // not the shorter second one.
        let (hh, ll) = (30.0, 10.0);
        let join = [
            hh, hh, hh, hh, hh, ll, hh, hh, ll, ll, hh, hh, hh, hh, hh, hh,
        ];
        let jc = mk(&join);
        assert_eq!(jc.smoothed()[7], ll);
        assert_eq!(jc.good_level(3.0), Some(27.0));
        assert_eq!(jc.good_runs(3.0), vec![(0, 15)]);
        assert_eq!(jc.best_run(3.0), Some((0, 15)));
        assert_eq!(c.max_db(), Some(20.0));
        assert_eq!(mk(&[M2M4_FLOOR_DB; 4]).best_run(3.0), None);
        assert_eq!(mk(&[]).best_run(3.0), None);
        assert_eq!(mk(&[]).span(0, 0), None);
    }

    /// The gear shift over the lead-in: PLL Medium / Slow acquire from every start phase of
    /// the symbol clock (half a symbol off: the clock loop's unstable point, where a Slow
    /// loop hung for thousands of symbols) and read a clean block as well as PLL Fast.
    #[test]
    fn slower_plls_acquire_over_the_lead_in_from_any_clock_phase() {
        let x = clean(sa_gen::Constellation::Bpsk, 60_000, false);
        let s = Signal::new(sa_gen::add_awgn(&x, 25.0, 3), SR, "t");
        for pll in [PllSpeed::Medium, PllSpeed::Slow] {
            let mut p = params(2).demod;
            p.pll = pll;
            let lead = lead_symbols(pll) * 8;
            for phase in 0..8 {
                // A 256-symbol block at 40 000 + phase samples (8 samples per symbol).
                let b = (40_000 + phase, 40_000 + phase + 2048);
                let q = block_quality(&s, 0, b, lead, 8.0, &p, &sa_dsp::no_progress).unwrap();
                assert!(
                    q.db >= 25.0 && q.carrier_locked && !q.floor,
                    "{pll:?} phase {phase}: {q:?}"
                );
            }
        }
        assert_eq!(lead_symbols(PllSpeed::Fast), LEAD_SYMBOLS);
    }

    /// The lead-in starts after a silence before the block (also past one at the block's
    /// start; within one 32-sample stretch); without silence it is not cut.
    #[test]
    fn lead_in_starts_after_a_silence() {
        let x = clean(sa_gen::Constellation::Bpsk, 60_000, false);
        let mut v = sa_gen::add_awgn(&x, 25.0, 5).as_real().unwrap().to_vec();
        for z in &mut v[20_000..40_000] {
            *z = 0.0;
        }
        let s = Signal::new(v.into(), SR, "t");
        let k = live_start(&s, 30_000, (42_000, 44_048), 32);
        assert!(k.abs_diff(40_000) < 32, "{k}");
        // The block starts in the silence: past it.
        let k = live_start(&s, 30_000, (39_000, 41_048), 32);
        assert!(k.abs_diff(40_000) < 32, "{k}");
        // No silence in the lead-in.
        assert_eq!(live_start(&s, 44_000, (50_000, 52_048), 32), 44_000);
        // A silent block: nothing to measure against.
        assert_eq!(live_start(&s, 20_000, (30_000, 32_048), 32), 20_000);
    }

    #[test]
    fn bounds_are_even_and_capped() {
        let (bs, b) = block_bounds((100, 100 + 8_000_000), SR, BR, 0);
        // 1e6 symbols / 300 blocks: blocks of 3334 symbols, 299 whole ones.
        assert_eq!(bs, 3334);
        assert_eq!(b.len(), 299);
        assert!(b.iter().all(|(s, e)| (e - s) as f64 / 8.0 >= 3334.0));
        assert_eq!(b[0].0, 100);
        assert_eq!(b.last().unwrap().1, 8_000_100);
        // 385 symbols: one block (two would be shorter than 256 symbols).
        let (bs, b) = block_bounds((0, 385 * 8), SR, BR, 0);
        assert_eq!((bs, b.len()), (MIN_BLOCK_SYMBOLS, 1));
        assert_eq!(b[0], (0, 385 * 8));
        let (bs, b) = block_bounds((0, 800_000_000), SR, BR, 64);
        assert!(b.len() <= MAX_BLOCKS && bs >= 25_000, "{bs} {}", b.len());
    }

    /// P-46: the curve rates the record as received: the equalizer settings change nothing.
    #[test]
    fn equalizer_is_not_used() {
        let s = two_halves(40_000, 25.0, 10.0);
        let p = params(2);
        let mut q = p;
        q.demod.eq = phaseplane::EqParams {
            enabled: true,
            taps: 21,
            mu: 0.1,
            ..phaseplane::EqParams::default()
        };
        let a = compute(&s, &Selection::default(), &p, &sa_dsp::no_progress).unwrap();
        let b = compute(&s, &Selection::default(), &q, &sa_dsp::no_progress).unwrap();
        assert_eq!(a.blocks, b.blocks);
    }
}
