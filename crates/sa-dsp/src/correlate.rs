//! FFT-based correlations: the autocorrelation function ACF (T-10) and the normalized
//! cross-correlation CCF of a fragment against the whole record (T-22).
//!
//! Both are computed blockwise with `f64` FFTs (memory bounded by the block size, blocks in
//! parallel on rayon), so they work on long records; the result itself is the only buffer
//! proportional to the input.
//!
//! * [`acf`]: `r[k] = Σₙ x[n+k]·x*[n] / Σₙ |x[n]|²` for `k = 0..=max_lag` (the biased,
//!   normalized estimator: `r[0] = 1`). Real input gives the signed ACF, complex input its
//!   magnitude `|r[k]|` (OFDM: the cyclic prefix gives a peak at the useful length LU).
//! * [`ccf`]: `c[k] = Σⱼ x[k+j]·f*[j] / √(Σ|f|² · Σⱼ|x[k+j]|²)` for every start position
//!   `k = 0..=n−m` of the fragment `f` (length `m`). By Cauchy-Schwarz `|c| ≤ 1`, with `c = 1`
//!   exactly where the record repeats the fragment (up to a gain). Real input gives the signed
//!   value, complex input `|c|`.

use std::sync::Arc;

use rayon::prelude::*;
use rustfft::{Fft, FftPlanner};
use sa_core::Samples;

use crate::fir::C64;
use crate::progress::{Cancelled, Progress, Tracker};

/// Smallest block of the blockwise correlations.
const MIN_BLOCK: usize = 1 << 15;

fn load(x: &Samples, start: usize, len: usize, out: &mut [C64]) {
    out.iter_mut().for_each(|v| *v = C64::new(0.0, 0.0));
    let n = x.len();
    let end = (start + len).min(n);
    if start >= end {
        return;
    }
    match x {
        Samples::Real(v) => {
            for (o, s) in out.iter_mut().zip(&v[start..end]) {
                *o = C64::new(f64::from(*s), 0.0);
            }
        }
        Samples::Complex(v) => {
            for (o, s) in out.iter_mut().zip(&v[start..end]) {
                *o = C64::new(f64::from(s.re), f64::from(s.im));
            }
        }
    }
}

/// FFT length used by [`acf`] for a lag range of `max_lag` (for memory estimates).
pub fn acf_fft_len(len: usize, max_lag: usize) -> usize {
    let block = MIN_BLOCK.max(max_lag).min(len.max(1));
    (block + max_lag + 1).next_power_of_two()
}

/// T-10 ACF of `x` (see the module docs) for lags `0..=max_lag` (clamped to `len − 1`); the
/// mean is subtracted first when `remove_mean`. All zeros for a zero signal.
pub fn acf(
    x: &Samples,
    max_lag: usize,
    remove_mean: bool,
    progress: Progress<'_>,
) -> Result<Vec<f32>, Cancelled> {
    let n = x.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let l = max_lag.min(n - 1);
    let mean = if remove_mean {
        let mut m = C64::new(0.0, 0.0);
        match x {
            Samples::Real(v) => v.iter().for_each(|s| m.re += f64::from(*s)),
            Samples::Complex(v) => v.iter().for_each(|s| {
                m += C64::new(f64::from(s.re), f64::from(s.im));
            }),
        }
        m / n as f64
    } else {
        C64::new(0.0, 0.0)
    };
    let block = MIN_BLOCK.max(l).min(n);
    let m = (block + l + 1).next_power_of_two();
    let mut planner = FftPlanner::<f64>::new();
    let fwd: Arc<dyn Fft<f64>> = planner.plan_fft_forward(m);
    let inv: Arc<dyn Fft<f64>> = planner.plan_fft_inverse(m);
    let blocks = n.div_ceil(block);
    let tracker = Tracker::new(progress, blocks);
    let batch = rayon::current_num_threads().max(1);
    let mut acc = vec![C64::new(0.0, 0.0); l + 1];
    let mut b0 = 0;
    while b0 < blocks {
        tracker.check()?;
        let b1 = (b0 + batch).min(blocks);
        let parts: Vec<Vec<C64>> = (b0..b1)
            .into_par_iter()
            .map(|b| {
                let s = b * block;
                let la = block.min(n - s);
                let mut a = vec![C64::new(0.0, 0.0); m];
                let mut c = vec![C64::new(0.0, 0.0); m];
                load(x, s, la, &mut a[..la]);
                let lb = (la + l).min(n - s);
                load(x, s, lb, &mut c[..lb]);
                for v in &mut a[..la] {
                    *v -= mean;
                }
                for v in &mut c[..lb] {
                    *v -= mean;
                }
                fwd.process(&mut a);
                fwd.process(&mut c);
                for (cv, av) in c.iter_mut().zip(&a) {
                    *cv *= av.conj();
                }
                inv.process(&mut c);
                c.truncate(l + 1);
                c
            })
            .collect();
        for p in parts {
            for (a, v) in acc.iter_mut().zip(&p) {
                *a += v;
            }
        }
        tracker.add(b1 - b0)?;
        b0 = b1;
    }
    let r0 = acc[0].re;
    if r0 <= 0.0 {
        return Ok(vec![0.0; l + 1]);
    }
    let real = matches!(x, Samples::Real(_));
    Ok(acc
        .iter()
        .map(|v| {
            if real {
                (v.re / r0) as f32
            } else {
                (v.norm() / r0) as f32
            }
        })
        .collect())
}

/// Block FFT length used by [`ccf`] for a fragment of `m` samples.
pub fn ccf_fft_len(m: usize) -> usize {
    (2 * m).max(4 * MIN_BLOCK).next_power_of_two()
}

/// T-22 normalized CCF of the fragment `x[frag.0..frag.1]` against the whole `x` (module docs).
/// Output length `n − m + 1`; `c[k]` belongs to the start position `k`. Positions where the
/// record is silent (zero energy) give 0.
pub fn ccf(
    x: &Samples,
    frag: (usize, usize),
    progress: Progress<'_>,
) -> Result<Vec<f32>, Cancelled> {
    let n = x.len();
    let (fa, fb) = (frag.0.min(n), frag.1.min(n));
    let (fa, fb) = (fa.min(fb), fa.max(fb));
    let m = fb - fa;
    if m == 0 || n < m {
        return Ok(Vec::new());
    }
    let out_len = n - m + 1;
    let big = ccf_fft_len(m);
    let step = big - m + 1;
    let mut planner = FftPlanner::<f64>::new();
    let fwd: Arc<dyn Fft<f64>> = planner.plan_fft_forward(big);
    let inv: Arc<dyn Fft<f64>> = planner.plan_fft_inverse(big);
    let mut f = vec![C64::new(0.0, 0.0); big];
    load(x, fa, m, &mut f[..m]);
    let ef: f64 = f[..m].iter().map(|v| v.norm_sqr()).sum();
    fwd.process(&mut f);
    let real = matches!(x, Samples::Real(_));
    let mut out = vec![0.0f32; out_len];
    if ef <= 0.0 {
        let _ = progress(1.0);
        return Ok(out);
    }
    let tracker = Tracker::new(progress, out_len);
    out.par_chunks_mut(step)
        .enumerate()
        .try_for_each(|(b, dst)| {
            tracker.check()?;
            let s = b * step;
            let mut buf = vec![C64::new(0.0, 0.0); big];
            let len = (dst.len() + m - 1).min(n - s);
            load(x, s, len, &mut buf[..len]);
            // Sliding energy of x over windows of m samples starting at s + k: a rolling f64
            // sum re-anchored by an exact sum every `max(m, 1024)` positions, so its rounding
            // stays relative to the *local* window energy (a quiet stretch after a loud one is
            // not lost in the error of a long prefix sum). Windows with no energy above the
            // f32 resolution of the fragment's own energy count as silent.
            let anchor = m.max(1024);
            let mut energy = Vec::with_capacity(dst.len());
            let mut e = 0.0f64;
            for k in 0..dst.len() {
                if k % anchor == 0 {
                    e = buf[k..k + m].iter().map(|v| v.norm_sqr()).sum();
                } else {
                    e += buf[k + m - 1].norm_sqr() - buf[k - 1].norm_sqr();
                }
                energy.push(e.max(0.0));
            }
            let silent = ef * 1e-14;
            fwd.process(&mut buf);
            for (bv, fv) in buf.iter_mut().zip(&f) {
                *bv *= fv.conj();
            }
            inv.process(&mut buf);
            let scale = 1.0 / big as f64;
            for (k, o) in dst.iter_mut().enumerate() {
                let den = (ef * energy[k]).sqrt();
                let c = buf[k] * scale;
                *o = if energy[k] <= silent || den <= 0.0 {
                    0.0
                } else if real {
                    (c.re / den).clamp(-1.0, 1.0) as f32
                } else {
                    (c.norm() / den).min(1.0) as f32
                };
            }
            tracker.add(dst.len())
        })?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::progress::no_progress;

    /// Direct O(n·L) ACF for checking.
    fn acf_direct(x: &[f32], l: usize) -> Vec<f64> {
        let r0: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        (0..=l)
            .map(|k| {
                x[k..]
                    .iter()
                    .zip(x)
                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                    .sum::<f64>()
                    / r0
            })
            .collect()
    }

    #[test]
    fn acf_matches_direct_sum() {
        let x = sa_gen::white_noise(70_000, 0.3, false, 3);
        let v = x.as_real().unwrap();
        let r = acf(&x, 500, false, &no_progress).unwrap();
        let d = acf_direct(v, 500);
        assert_eq!(r.len(), 501);
        for (a, b) in r.iter().zip(&d) {
            assert!((f64::from(*a) - b).abs() < 1e-6, "{a} {b}");
        }
        assert_eq!(r[0], 1.0);
    }

    #[test]
    fn acf_complex_is_magnitude_and_peaks_at_period() {
        // Periodic complex noise burst with period 300.
        let base = sa_gen::white_noise(300, 1.0, true, 9);
        let b = base.as_complex().unwrap();
        let x: Samples = (0..9000).map(|i| b[i % 300]).collect::<Vec<_>>().into();
        let r = acf(&x, 1000, true, &no_progress).unwrap();
        let (k, _) = r[50..]
            .iter()
            .enumerate()
            .fold((0, 0.0f32), |a, (i, &v)| if v > a.1 { (i, v) } else { a });
        assert_eq!(k + 50, 300);
        assert!(r[300] > 0.95, "{}", r[300]);
        assert!(
            acf(&Samples::from(Vec::<f32>::new()), 5, true, &no_progress)
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            acf(&Samples::from(vec![0.0f32; 10]), 3, false, &no_progress).unwrap(),
            vec![0.0; 4]
        );
    }

    #[test]
    fn ccf_finds_copies_sample_exact() {
        let noise = sa_gen::white_noise(200_000, 0.1, false, 5);
        let mut v = noise.as_real().unwrap().to_vec();
        let pattern: Vec<f32> = sa_gen::white_noise(1500, 0.5, false, 6)
            .as_real()
            .unwrap()
            .to_vec();
        let pos = [1234usize, 77_777, 150_001];
        for &p in &pos {
            for (j, &s) in pattern.iter().enumerate() {
                v[p + j] = 0.7 * s;
            }
        }
        let x: Samples = v.into();
        let c = ccf(&x, (pos[0], pos[0] + 1500), &no_progress).unwrap();
        assert_eq!(c.len(), 200_000 - 1500 + 1);
        for &p in &pos {
            assert!(c[p] > 0.999, "{p}: {}", c[p]);
            assert!(c[p - 1] < 0.5 && c[p + 1] < 0.5);
        }
        let others = c
            .iter()
            .enumerate()
            .filter(|(k, _)| pos.iter().all(|&p| k.abs_diff(p) > 2))
            .fold(0.0f32, |a, (_, &v)| a.max(v.abs()));
        assert!(others < 0.3, "{others}");
    }
}
