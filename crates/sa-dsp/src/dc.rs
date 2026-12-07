//! U-1 Remove DC offset: subtract the exact mean of the record (I and Q separately for an
//! I/Q record).
//!
//! Only 0 Hz changes: the result is `y[n] = x[n] − mean`, so there is no filter, no transient
//! and no phase shift. The mean is a compensated (Neumaier) sum in `f64`, computed over
//! fixed-size blocks in parallel whose partial sums are combined in block order, so the result
//! does not depend on the number of threads or on the progress chunking. Accuracy target: the
//! removed offset is the exact mean of the `f32` samples to within a few `f64` ulps (relative
//! error ≲ 1e-15 of the largest partial sum), whatever the length; each output sample is
//! `x − mean` computed in `f64` and rounded once to `f32` (the DC left in the `f32` result is
//! at the rounding level, below 6e-8 of full scale). A record whose mean is exactly 0 is
//! returned unchanged (bit-identical, the buffer is shared).
//!
//! Non-finite samples (NaN, ±Inf) are left out of the mean (the sum of the finite samples
//! divided by their count) and are left untouched in the output. Both passes (mean, then
//! subtraction) run over chunks of [`CHUNK`] samples, reporting progress and checking for
//! cancellation between chunks.

use std::ops::ControlFlow;

use rayon::prelude::*;
use sa_core::{Complex32, Samples};
use serde::{Deserialize, Serialize};

use crate::progress::{Cancelled, Progress, stage};

/// Samples per block of the parallel compensated sum (fixed: the block split, and so the
/// result, does not depend on the chunking or the threads).
const BLOCK: usize = 1 << 16;
/// Samples per progress / cancellation step (a multiple of the summation block).
pub const CHUNK: usize = 16 * BLOCK;

/// The DC offset removed from a record, in the units of the samples (full scale ≈ ±1 for a
/// recording; Hz for a frequency trace).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DcOffset {
    /// Mean of a real record, or of the I component of an I/Q record.
    pub i: f64,
    /// Mean of the Q component (`None` for a real record).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub q: Option<f64>,
}

impl DcOffset {
    /// The offset as a list: `[dc]` for a real record, `[I, Q]` for an I/Q one (the form
    /// recorded in operation records).
    pub fn to_vec(&self) -> Vec<f64> {
        match self.q {
            None => vec![self.i],
            Some(q) => vec![self.i, q],
        }
    }

    /// From [`DcOffset::to_vec`]'s form; `None` for another length.
    pub fn from_slice(v: &[f64]) -> Option<DcOffset> {
        match *v {
            [i] => Some(DcOffset { i, q: None }),
            [i, q] => Some(DcOffset { i, q: Some(q) }),
            _ => None,
        }
    }
}

/// Neumaier's compensated sum `(sum, compensation)`; the result is `sum + compensation`.
#[derive(Debug, Clone, Copy, Default)]
struct Neumaier {
    sum: f64,
    c: f64,
}

impl Neumaier {
    fn add(&mut self, v: f64) {
        let t = self.sum + v;
        if self.sum.abs() >= v.abs() {
            self.c += (self.sum - t) + v;
        } else {
            self.c += (v - t) + self.sum;
        }
        self.sum = t;
    }

    fn total(self) -> f64 {
        self.sum + self.c
    }
}

/// `Err(Cancelled)` if the callback asks to stop.
fn report(progress: Progress<'_>, f: f32) -> Result<(), Cancelled> {
    match progress(f) {
        ControlFlow::Break(()) => Err(Cancelled),
        ControlFlow::Continue(()) => Ok(()),
    }
}

/// Compensated sum of the finite values of `f(x[k])` and their count: Neumaier per block (in
/// parallel), then the block results — each `sum` and `compensation` — combined with Neumaier
/// in block order. Progress after every [`CHUNK`].
fn finite_sum_by<T: Sync>(
    x: &[T],
    f: impl Fn(&T) -> f64 + Sync,
    progress: Progress<'_>,
) -> Result<(f64, usize), Cancelled> {
    let mut total = Neumaier::default();
    let mut count = 0usize;
    let chunks = x.len().div_ceil(CHUNK).max(1);
    for (k, chunk) in x.chunks(CHUNK).enumerate() {
        let parts: Vec<(Neumaier, usize)> = chunk
            .par_chunks(BLOCK)
            .map(|c| {
                let mut s = Neumaier::default();
                let mut n = 0usize;
                for v in c {
                    let v = f(v);
                    if v.is_finite() {
                        s.add(v);
                        n += 1;
                    }
                }
                (s, n)
            })
            .collect();
        for (p, n) in parts {
            total.add(p.sum);
            total.add(p.c);
            count += n;
        }
        report(progress, (k + 1) as f32 / chunks as f32)?;
    }
    if x.is_empty() {
        report(progress, 1.0)?;
    }
    Ok((total.total(), count))
}

/// Compensated sum of the finite `f32` values in `f64` (see the module docs).
pub fn compensated_sum(x: &[f32]) -> f64 {
    finite_sum_by(x, |v| f64::from(*v), &crate::no_progress).map_or(0.0, |(s, _)| s)
}

/// Mean of the finite values of one component; 0 when there are none.
fn finite_mean_by<T: Sync>(
    x: &[T],
    f: impl Fn(&T) -> f64 + Sync,
    progress: Progress<'_>,
) -> Result<f64, Cancelled> {
    let (s, n) = finite_sum_by(x, f, progress)?;
    Ok(if n == 0 { 0.0 } else { s / n as f64 })
}

/// Exact mean of a record (I and Q separately for I/Q) over its finite samples; 0 for an
/// empty record. Cancellable between chunks.
pub fn dc_offset(x: &Samples, progress: Progress<'_>) -> Result<DcOffset, Cancelled> {
    Ok(match x {
        Samples::Real(v) => DcOffset {
            i: finite_mean_by(v, |v| f64::from(*v), progress)?,
            q: None,
        },
        Samples::Complex(v) => DcOffset {
            i: finite_mean_by(v, |c| f64::from(c.re), &stage(progress, 0.0, 0.5))?,
            q: Some(finite_mean_by(
                v,
                |c| f64::from(c.im),
                &stage(progress, 0.5, 1.0),
            )?),
        },
    })
}

/// U-1 Remove DC offset: `x − mean` (I and Q separately), and the removed offset. Two passes
/// (mean: progress 0…0.5, subtraction: 0.5…1), cancellable between chunks.
///
/// Every frequency except 0 Hz is untouched: no filter, no transient, no phase shift. An
/// offset of exactly 0 returns the same buffer.
pub fn remove_dc(x: &Samples, progress: Progress<'_>) -> Result<(Samples, DcOffset), Cancelled> {
    let dc = dc_offset(x, &stage(progress, 0.0, 0.5))?;
    let y = subtract_dc(x, &dc, &stage(progress, 0.5, 1.0))?;
    Ok((y, dc))
}

/// `y[k] = g(x[k])` over chunks (in parallel inside a chunk), with progress between chunks.
fn map_chunked<T: Copy + Send + Sync + Default>(
    x: &[T],
    g: impl Fn(T) -> T + Sync,
    progress: Progress<'_>,
) -> Result<Vec<T>, Cancelled> {
    let mut y = vec![T::default(); x.len()];
    let chunks = x.len().div_ceil(CHUNK).max(1);
    for (k, (yc, xc)) in y.chunks_mut(CHUNK).zip(x.chunks(CHUNK)).enumerate() {
        yc.par_iter_mut().zip(xc).for_each(|(o, &v)| *o = g(v));
        report(progress, (k + 1) as f32 / chunks as f32)?;
    }
    Ok(y)
}

/// `v − m` for a finite value (in `f64`, rounded once); a non-finite value is kept.
fn sub(v: f32, m: f64) -> f32 {
    if v.is_finite() {
        (f64::from(v) - m) as f32
    } else {
        v
    }
}

/// `x − dc` (each finite sample in `f64`, rounded once to `f32`; non-finite samples kept);
/// `x` itself when `dc` is 0.
pub fn subtract_dc(
    x: &Samples,
    dc: &DcOffset,
    progress: Progress<'_>,
) -> Result<Samples, Cancelled> {
    match x {
        Samples::Real(v) => {
            let m = dc.i;
            if m == 0.0 {
                report(progress, 1.0)?;
                return Ok(x.clone());
            }
            Ok(map_chunked(v, |s| sub(s, m), progress)?.into())
        }
        Samples::Complex(v) => {
            let (mi, mq) = (dc.i, dc.q.unwrap_or(0.0));
            if mi == 0.0 && mq == 0.0 {
                report(progress, 1.0)?;
                return Ok(x.clone());
            }
            let g = |c: Complex32| Complex32::new(sub(c.re, mi), sub(c.im, mq));
            Ok(map_chunked(v, g, progress)?.into())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::no_progress;

    fn real(s: &Samples) -> &[f32] {
        s.as_real().unwrap()
    }

    fn rd(x: &Samples) -> (Samples, DcOffset) {
        remove_dc(x, &no_progress).unwrap()
    }

    fn dco(x: &Samples) -> DcOffset {
        dc_offset(x, &no_progress).unwrap()
    }

    #[test]
    fn real_tone_plus_offset() {
        let (sr, n) = (8000.0, 80_000);
        // 1000 Hz over a whole number of periods: the tone's own mean is ~0.
        let tone = sa_gen::tone(sr, n, 1000.0, 0.5, 0.3);
        let off = -0.0123_f64;
        let x: Samples = real(&tone)
            .iter()
            .map(|&v| (f64::from(v) + off) as f32)
            .collect::<Vec<f32>>()
            .into();
        let tone_mean = compensated_sum(real(&tone)) / n as f64;
        let exact = compensated_sum(real(&x)) / n as f64;
        let (y, dc) = rd(&x);
        assert_eq!(dc.q, None);
        assert_eq!(dc.i, exact);
        assert!((dc.i - off).abs() < 1e-8, "{} vs {off}", dc.i);
        assert!((dc.i - off - tone_mean).abs() < 1e-8);
        // The tone is unchanged (to f32 rounding of x = tone + offset).
        let err = real(&y)
            .iter()
            .zip(real(&tone))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(err < 1e-7, "max error {err}");
        // No DC is left beyond the f32 rounding of the output samples (periodic rounding
        // errors do not average out).
        let left = dco(&y).i;
        assert!(left.abs() < 6e-8, "{left}");
        assert_eq!(y.len(), x.len());
    }

    #[test]
    fn iq_tone_plus_offsets() {
        let (sr, n) = (48_000.0, 96_000);
        let tone = sa_gen::complex_tone(sr, n, -3000.0, 0.7);
        let (oi, oq) = (-0.01_f64, 0.02_f64);
        let t = tone.as_complex().unwrap();
        let x: Samples = t
            .iter()
            .map(|c| Complex32::new((f64::from(c.re) + oi) as f32, (f64::from(c.im) + oq) as f32))
            .collect::<Vec<_>>()
            .into();
        let (y, dc) = rd(&x);
        let q = dc.q.expect("I/Q offset");
        assert!((dc.i - oi).abs() < 1e-8 && (q - oq).abs() < 1e-8, "{dc:?}");
        let yc = y.as_complex().unwrap();
        let err = yc
            .iter()
            .zip(t)
            .map(|(a, b)| (a - b).norm())
            .fold(0.0f32, f32::max);
        assert!(err < 2e-7, "max error {err}");
        let after = dco(&y);
        assert!(
            after.i.abs() < 6e-8 && after.q.unwrap().abs() < 6e-8,
            "{after:?}"
        );
        assert_eq!(dc.to_vec(), vec![dc.i, q]);
        assert_eq!(DcOffset::from_slice(&dc.to_vec()), Some(dc));
    }

    #[test]
    fn zero_offset_is_exact() {
        // Mean exactly 0: the samples come back bit-identical (same buffer).
        let v: Vec<f32> = (0..10_000)
            .map(|k| if k % 2 == 0 { 0.37 } else { -0.37 })
            .collect();
        let x: Samples = v.clone().into();
        let (y, dc) = rd(&x);
        assert_eq!(dc.i, 0.0);
        assert_eq!(real(&y), &v[..]);
        let c: Samples = v
            .iter()
            .map(|&a| Complex32::new(a, -a))
            .collect::<Vec<_>>()
            .into();
        let (yc, dcc) = rd(&c);
        assert_eq!((dcc.i, dcc.q), (0.0, Some(0.0)));
        assert_eq!(yc, c);
        // Empty record.
        let e: Samples = Vec::<f32>::new().into();
        let (ye, de) = rd(&e);
        assert_eq!((de.i, ye.len()), (0.0, 0));
    }

    #[test]
    fn compensated_sum_keeps_small_terms() {
        // A plain f64 sum loses every 1.0 next to 1e30 and returns 0.
        let mut v = vec![1e30_f32];
        v.extend(std::iter::repeat_n(1.0_f32, 1000));
        v.push(-1e30);
        let plain: f64 = v.iter().map(|&a| f64::from(a)).sum();
        assert_eq!(plain, 0.0);
        assert_eq!(compensated_sum(&v), 1000.0);
        let x: Samples = v.into();
        assert_eq!(dco(&x).i, 1000.0 / 1002.0);
    }

    #[test]
    fn large_n_mean_is_exact() {
        // 2^23 + 3 samples (many parallel blocks, several chunks, a partial last one): pairs
        // c ± a whose exact sum is known, plus one extra c. Accumulating in f32 would be off
        // by percents; the compensated f64 sum is exact here.
        let n_pairs = (1usize << 22) + 1;
        let (c, a) = (0.1_f32, 0.7_f32);
        let (p, m) = (c + a, c - a);
        let mut v = Vec::with_capacity(2 * n_pairs + 1);
        for _ in 0..n_pairs {
            v.push(p);
            v.push(m);
        }
        v.push(c);
        let n = v.len() as f64;
        // Exact: n_pairs · (p + m) + c, every term exact in f64 (p + m has ≤ 25 bits; the
        // product ≤ 48 bits).
        let exact = (n_pairs as f64 * (f64::from(p) + f64::from(m)) + f64::from(c)) / n;
        let x: Samples = v.into();
        let dc = dco(&x);
        assert!(
            (dc.i - exact).abs() <= 2.0 * f64::EPSILON * exact.abs(),
            "{} vs {exact}",
            dc.i
        );
        // Naive f32 accumulation for comparison.
        let naive = x.as_real().unwrap().iter().sum::<f32>() as f64 / n;
        assert!((naive - exact).abs() > 1e-4 * exact.abs());
        // Same result on a second run (deterministic).
        assert_eq!(dco(&x).i, dc.i);
    }

    #[test]
    fn non_finite_samples_are_skipped_and_kept() {
        let mut v = vec![0.5_f32; 1000];
        v[3] = f32::NAN;
        v[10] = f32::INFINITY;
        v[11] = f32::NEG_INFINITY;
        let x: Samples = v.into();
        let (y, dc) = rd(&x);
        assert_eq!(dc.i, 0.5, "mean of the finite samples");
        let y = real(&y);
        assert!(y[3].is_nan());
        assert_eq!((y[10], y[11]), (f32::INFINITY, f32::NEG_INFINITY));
        assert!(
            y.iter()
                .enumerate()
                .all(|(k, &s)| [3, 10, 11].contains(&k) || s == 0.0)
        );
        // The offset is finite, so it is recorded as a number (not JSON null).
        assert!(dc.i.is_finite());
        // I/Q: per component; a NaN in Q does not touch the I mean.
        let c: Samples = (0..100)
            .map(|k| Complex32::new(1.0, if k == 0 { f32::NAN } else { -2.0 }))
            .collect::<Vec<_>>()
            .into();
        let (yc, dcc) = rd(&c);
        assert_eq!((dcc.i, dcc.q), (1.0, Some(-2.0)));
        let yc = yc.as_complex().unwrap();
        assert_eq!(yc[0].re, 0.0);
        assert!(yc[0].im.is_nan());
        assert_eq!(yc[1], Complex32::new(0.0, 0.0));
        // Only non-finite samples: offset 0, record unchanged.
        let z: Samples = vec![f32::NAN; 5].into();
        let (yz, dz) = rd(&z);
        assert_eq!(dz.i, 0.0);
        assert!(real(&yz).iter().all(|s| s.is_nan()));
    }

    #[test]
    fn progress_and_cancel() {
        use std::sync::Mutex;
        let n = 3 * CHUNK + 17;
        let x: Samples = vec![0.25_f32; n].into();
        let seen = Mutex::new(Vec::new());
        let p = |f: f32| {
            seen.lock().unwrap().push(f);
            ControlFlow::Continue(())
        };
        let (y, dc) = remove_dc(&x, &p).unwrap();
        assert_eq!(dc.i, 0.25);
        assert!(real(&y).iter().all(|&s| s == 0.0));
        let seen = seen.into_inner().unwrap();
        // Two passes of 4 chunks each, monotonic, half-way after the mean, ending at 1.
        assert_eq!(seen.len(), 8, "{seen:?}");
        assert!(seen.windows(2).all(|w| w[1] >= w[0]), "{seen:?}");
        assert_eq!(seen[3], 0.5);
        assert_eq!(*seen.last().unwrap(), 1.0);
        // Cancel during the subtraction pass, or at once.
        let stop = |f: f32| {
            if f > 0.6 {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        };
        assert_eq!(remove_dc(&x, &stop).unwrap_err(), Cancelled);
        let stop_now = |_: f32| ControlFlow::Break(());
        assert_eq!(dc_offset(&x, &stop_now).unwrap_err(), Cancelled);
        // The chunking does not change the result: same as one pass over the blocks.
        let v: Vec<f32> = (0..n).map(|k| ((k * 7919) % 1000) as f32 * 1e-3).collect();
        let mut whole = Neumaier::default();
        for b in v.chunks(BLOCK) {
            let mut s = Neumaier::default();
            for &a in b {
                s.add(f64::from(a));
            }
            whole.add(s.sum);
            whole.add(s.c);
        }
        let xs: Samples = v.into();
        assert_eq!(dco(&xs).i, whole.total() / n as f64);
    }
}
