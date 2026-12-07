//! U-1 Remove DC offset: subtract the exact mean of the record (I and Q separately for an
//! I/Q record).
//!
//! Only 0 Hz changes: the result is `y[n] = x[n] − mean`, so there is no filter, no transient
//! and no phase shift. The mean is a compensated (Neumaier) sum in `f64`, computed over
//! fixed-size blocks in parallel whose partial sums are combined in order, so the result does
//! not depend on the number of threads. Accuracy target: the removed offset is the exact mean
//! of the `f32` samples to within a few `f64` ulps (relative error ≲ 1e-15 of the largest
//! partial sum), whatever the length; each output sample is `x − mean` computed in `f64` and
//! rounded once to `f32` (the DC left in the `f32` result is at the rounding level, below
//! 6e-8 of full scale). A record whose mean is exactly 0 is returned unchanged
//! (bit-identical, the buffer is shared).

use rayon::prelude::*;
use sa_core::{Complex32, Samples};
use serde::{Deserialize, Serialize};

/// Samples per block of the parallel compensated sum.
const BLOCK: usize = 1 << 16;

/// The DC offset removed from a record, on the sample scale (full scale ≈ ±1).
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

/// Compensated sum of `f32` values in `f64`: Neumaier per block (in parallel), then the
/// block results — each `sum` and `compensation` — combined with Neumaier in block order.
pub fn compensated_sum(x: &[f32]) -> f64 {
    compensated_sum_by(x, |v| f64::from(*v))
}

fn compensated_sum_by<T: Sync>(x: &[T], f: impl Fn(&T) -> f64 + Sync) -> f64 {
    let parts: Vec<Neumaier> = x
        .par_chunks(BLOCK)
        .map(|c| {
            let mut s = Neumaier::default();
            for v in c {
                s.add(f(v));
            }
            s
        })
        .collect();
    let mut s = Neumaier::default();
    for p in parts {
        s.add(p.sum);
        s.add(p.c);
    }
    s.total()
}

/// Exact mean of a record (I and Q separately for I/Q); 0 for an empty record.
pub fn dc_offset(x: &Samples) -> DcOffset {
    let n = x.len().max(1) as f64;
    match x {
        Samples::Real(v) => DcOffset {
            i: compensated_sum(v) / n,
            q: None,
        },
        Samples::Complex(v) => DcOffset {
            i: compensated_sum_by(v, |c| f64::from(c.re)) / n,
            q: Some(compensated_sum_by(v, |c| f64::from(c.im)) / n),
        },
    }
}

/// U-1 Remove DC offset: `x − mean` (I and Q separately), and the removed offset.
///
/// Every frequency except 0 Hz is untouched: no filter, no transient, no phase shift. An
/// offset of exactly 0 returns the same buffer.
pub fn remove_dc(x: &Samples) -> (Samples, DcOffset) {
    let dc = dc_offset(x);
    (subtract_dc(x, &dc), dc)
}

/// `x − dc` (each sample in `f64`, rounded once to `f32`); `x` itself when `dc` is 0.
pub fn subtract_dc(x: &Samples, dc: &DcOffset) -> Samples {
    match x {
        Samples::Real(v) => {
            if dc.i == 0.0 {
                return x.clone();
            }
            let m = dc.i;
            v.par_iter()
                .map(|&s| (f64::from(s) - m) as f32)
                .collect::<Vec<f32>>()
                .into()
        }
        Samples::Complex(v) => {
            let (mi, mq) = (dc.i, dc.q.unwrap_or(0.0));
            if mi == 0.0 && mq == 0.0 {
                return x.clone();
            }
            v.par_iter()
                .map(|c| {
                    Complex32::new((f64::from(c.re) - mi) as f32, (f64::from(c.im) - mq) as f32)
                })
                .collect::<Vec<Complex32>>()
                .into()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn real(s: &Samples) -> &[f32] {
        s.as_real().unwrap()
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
        let (y, dc) = remove_dc(&x);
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
        let left = dc_offset(&y).i;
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
        let (y, dc) = remove_dc(&x);
        let q = dc.q.expect("I/Q offset");
        assert!((dc.i - oi).abs() < 1e-8 && (q - oq).abs() < 1e-8, "{dc:?}");
        let yc = y.as_complex().unwrap();
        let err = yc
            .iter()
            .zip(t)
            .map(|(a, b)| (a - b).norm())
            .fold(0.0f32, f32::max);
        assert!(err < 2e-7, "max error {err}");
        let after = dc_offset(&y);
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
        let (y, dc) = remove_dc(&x);
        assert_eq!(dc.i, 0.0);
        assert_eq!(real(&y), &v[..]);
        let c: Samples = v
            .iter()
            .map(|&a| Complex32::new(a, -a))
            .collect::<Vec<_>>()
            .into();
        let (yc, dcc) = remove_dc(&c);
        assert_eq!((dcc.i, dcc.q), (0.0, Some(0.0)));
        assert_eq!(yc, c);
        // Empty record.
        let e: Samples = Vec::<f32>::new().into();
        let (ye, de) = remove_dc(&e);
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
        assert_eq!(dc_offset(&x).i, 1000.0 / 1002.0);
    }

    #[test]
    fn large_n_mean_is_exact() {
        // 2^23 + 3 samples (many parallel blocks, a partial last one): pairs c ± a whose
        // exact sum is known, plus one extra c. Accumulating in f32 would be off by
        // percents; the compensated f64 sum is exact here.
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
        let dc = dc_offset(&x);
        assert!(
            (dc.i - exact).abs() <= 2.0 * f64::EPSILON * exact.abs(),
            "{} vs {exact}",
            dc.i
        );
        // Naive f32 accumulation for comparison.
        let naive = x.as_real().unwrap().iter().sum::<f32>() as f64 / n;
        assert!((naive - exact).abs() > 1e-4 * exact.abs());
        // Same result whatever the block split (deterministic).
        assert_eq!(dc_offset(&x).i, dc.i);
    }
}
