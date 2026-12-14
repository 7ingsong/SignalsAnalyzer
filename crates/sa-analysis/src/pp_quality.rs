//! PhasePlane quality curve (P-44, GitHub #25 stage 2): a per-block quality metric along the
//! V range of a record (the whole record without V markers), so the user can pick the parts
//! that are good for demodulation.
//!
//! The range is cut into blocks of `block_symbols` symbols at the entered BR (automatic:
//! about [`AUTO_BLOCKS`] blocks, at least [`MIN_BLOCK_SYMBOLS`] symbols each). Every block is
//! demodulated **on its own** with the window's current parameters (Carrier, BR, n-Ary /
//! QAM, RRC, PLL, Synch BR, AFC, offset mode; one pass), as `Start` on that segment would
//! (P-43), but from a lead-in of [`LEAD_SYMBOLS`] before it (inside the range; the first
//! block uses its own first quarter), so the AFC and the loops have acquired when the
//! statistics of the block start. The metric of a block is the P-20 relative S/N of that demodulation
//! ([`DemodStats::snr_db`]: the MER with carrier lock, else the smaller of the
//! decision-directed and the decision-free M2M4 MER), clamped to
//! [`M2M4_FLOOR_DB`]…[`MAX_DB`]; a block whose strobes look like noise
//! ([`DemodStats::mer_floor`]) or that cannot be demodulated reads [`M2M4_FLOOR_DB`].
//! Non-finite samples count as 0. Blocks run in parallel (rayon); progress and
//! cancellation are per block.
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
    self, ConstellationKind, DemodParams, M2M4_FLOOR_DB, OffsetMode, noise_baseline,
};

/// Blocks of the automatic block length over the range.
pub const AUTO_BLOCKS: usize = 300;
/// Fewest symbols of a block (the automatic length; an entered length is raised to it).
pub const MIN_BLOCK_SYMBOLS: usize = 256;
/// Symbols of the lead-in demodulated before a block (the AFC measures over 512 symbols).
pub const LEAD_SYMBOLS: usize = 512;
/// Fewest symbols of the range (one block).
pub const MIN_SYMBOLS: usize = 32;
/// Most blocks of a curve (longer records get longer blocks).
pub const MAX_BLOCKS: usize = 4000;
/// Highest metric value (a noise-free block reads an infinite MER).
pub const MAX_DB: f64 = 60.0;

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

    /// The metric smoothed by a median of three blocks (the floor counts as
    /// [`M2M4_FLOOR_DB`]): one block's dip or spike does not decide a segment.
    pub fn smoothed(&self) -> Vec<f64> {
        let v: Vec<f64> = self
            .blocks
            .iter()
            .map(|b| if b.floor { M2M4_FLOOR_DB } else { b.db })
            .collect();
        (0..v.len())
            .map(|i| {
                let lo = i.saturating_sub(1);
                let hi = (i + 1).min(v.len() - 1);
                let mut w = [v[lo], v[i], v[hi]];
                w.sort_by(f64::total_cmp);
                w[1]
            })
            .collect()
    }

    /// The longest run of consecutive blocks (inclusive indices) whose [`Self::smoothed`]
    /// metric is within `drop_db` of its highest value and above the floor: the "good
    /// segment" to demodulate. `None` when every block is at the floor.
    pub fn best_run(&self, drop_db: f64) -> Option<(usize, usize)> {
        let sm = self.smoothed();
        let best = sm
            .iter()
            .copied()
            .filter(|&d| d > M2M4_FLOOR_DB)
            .reduce(f64::max)?;
        let t = best - drop_db.max(0.0);
        let good = |i: usize| sm[i] > M2M4_FLOOR_DB && sm[i] >= t;
        let mut out: Option<(usize, usize, usize)> = None;
        let mut i = 0;
        while i < self.blocks.len() {
            if !good(i) {
                i += 1;
                continue;
            }
            let mut j = i;
            while j + 1 < self.blocks.len() && good(j + 1) {
                j += 1;
            }
            let len = self.blocks[j].end - self.blocks[i].start;
            if out.is_none_or(|(_, _, l)| len > l) {
                out = Some((i, j, len));
            }
            i = j + 1;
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
    let lead = (LEAD_SYMBOLS as f64 * sr / p.demod.br).round() as usize;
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
            let q = block_quality(signal, range.0, b, lead, &dp, &inner);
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

/// Demodulate block `[s, e)` from a lead-in of `lead` samples before it (not before `from`;
/// without one the first quarter of the block is the lead-in); `None` when cancelled.
fn block_quality(
    signal: &Signal,
    from: usize,
    (s, e): (usize, usize),
    lead: usize,
    p: &DemodParams,
    progress: Progress<'_>,
) -> Option<QualityBlock> {
    let a = s.saturating_sub(lead).max(from.min(s));
    let stats_at = s.max(a + (e - a) / 4);
    let finite = match &signal.samples {
        Samples::Real(x) => x[a..e].iter().all(|v| v.is_finite()),
        Samples::Complex(x) => x[a..e].iter().all(|v| v.re.is_finite() && v.im.is_finite()),
    };
    let r = if finite {
        phaseplane::demod_stats_from(signal, (a, e), p, stats_at, progress)
    } else {
        // Non-finite samples count as 0 (a copy of this stretch only).
        let clean = finite_copy(signal, (a, e));
        phaseplane::demod_stats_from(&clean, (0, e - a), p, stats_at - a, progress)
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
        // The dip at 3 is smoothed away.
        let c = mk(&[
            20.0, 20.0, 19.0, 5.0, 18.5, 19.5, 18.0, 20.0, 3.0, 2.0, 15.0, 16.0,
        ]);
        let sm = c.smoothed();
        assert_eq!(
            sm,
            [
                20.0, 20.0, 19.0, 18.5, 18.5, 18.5, 19.5, 18.0, 3.0, 3.0, 15.0, 16.0
            ]
        );
        assert_eq!(c.best_run(3.0), Some((0, 7)));
        assert_eq!(c.best_run(0.0), Some((0, 1)));
        assert_eq!(c.best_run(1.0), Some((0, 2)));
        // One block's spike does not decide the segment.
        assert_eq!(
            mk(&[10.0, 10.0, 30.0, 10.0, 10.0]).best_run(3.0),
            Some((0, 4))
        );
        assert_eq!(c.max_db(), Some(20.0));
        assert_eq!(mk(&[M2M4_FLOOR_DB; 4]).best_run(3.0), None);
        assert_eq!(mk(&[]).best_run(3.0), None);
        assert_eq!(mk(&[]).span(0, 0), None);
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
}
