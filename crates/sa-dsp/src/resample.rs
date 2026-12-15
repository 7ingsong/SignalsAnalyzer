//! Fractional-ratio resampler (T-19), the I/Q → REAL converter (T-14, F-5) and the shifted
//! I/Q → real conversion of "Save as real" (E-6, [`iq_to_real_shifted`]).
//!
//! # Resampler
//! Band-limited interpolation with a Kaiser-windowed sinc evaluated at the exact fractional
//! input position of every output sample: output sample `m` sits at input time
//! `t = m · sr_in / sr_out` (computed in `f64` from the index, so there is no drift and the
//! output SR is exactly the requested `f64` value, e.g. 8061.58 Hz). The kernel is tabulated
//! with 1024 phases per sinc zero-crossing and linearly interpolated between phases (a
//! high-resolution polyphase table + linear interpolation, i.e. a first-order Farrow
//! structure): the interpolation error is below −115 dB.
//!
//! **Large decimation** (`sr_in ≥ 4·sr_out`) runs as a cascade of integer polyphase
//! decimators, then the fractional stage. The total integer factor is about
//! `D = ⌊sr_in / (2·sr_out)⌋`, split into stages of at most [`MAX_STAGE_FACTOR`] each
//! (`k = ⌈log D / log 32⌉` nearly equal factors). Each stage is a zero-phase Kaiser low-pass
//! computed only at the kept samples (`f32` taps, vectorizable dot product) with passband up to
//! the final passband edge `fp = cutoff·sr_out/2` and stopband from `r_i − sr_out/2`, where
//! `r_i` is the stage's output rate: everything that this stage folds onto the band
//! `[−sr_out/2, sr_out/2]` is removed, and content between `fp` and `r_i − sr_out/2` is left
//! for the following stages (it never folds into the final passband). Transitions are
//! therefore wide relative to each stage's input rate, so every stage is short and its
//! designed length is never clamped (checked). Sample `j` after all stages sits exactly at
//! input sample `j·ΠD_i`, so the time base is unchanged. Examples: 10 min at 1 MS/s → 48 kHz
//! in ~1.7 s; 1 MS/s → 50 Hz (ratio 20 000) uses three stages.
//!
//! Anti-alias / anti-image low-pass: passband edge `cutoff · min(sr_in, sr_out)/2` (default
//! `cutoff = 0.9`), stopband edge `min(sr_in, sr_out)/2`, attenuation `atten_db` (default
//! 100 dB). Targets (tested): tone frequency preserved to < 1e-9 relative (in practice limited
//! by `f64` only), passband ripple < 0.01 dB, stopband ≥ 90 dB.
//!
//! Work is split into chunks by estimated cost (taps × outputs), so progress and Stop stay
//! responsive (G-6) even for very low output rates with long kernels.
//!
//! # I/Q → REAL
//! A complex signal at `sr` becomes a real one at `2·sr` with the same amount of data:
//! upsample ×2 (complex, cutoff 0.95 by default) and shift by `+sr/2` (multiply by `j^n` at the
//! new rate), then take the real part. Mapping: a complex component at `f ∈ [−sr/2, sr/2]`
//! appears at `f + sr/2 ∈ [0, sr]` in the real output with the **same amplitude**
//! (`A·e^{jωt}` → `A·cos(ω't)`). Content within `(1 − cutoff)·sr/2` of ±sr/2 is attenuated.

use rayon::prelude::*;
use sa_core::{Complex32, Samples};
use serde::{Deserialize, Serialize};

use crate::fir::{kaiser_beta, lowpass, sinc};
use crate::progress::{Cancelled, Progress, stage};
use crate::window::bessel_i0;

/// Kernel table resolution: phases per sinc zero-crossing.
const PHASES: usize = 1024;
/// Most output samples per parallel work item.
const MAX_CHUNK: usize = 1 << 14;
/// Target multiply-adds per work item (keeps Stop latency in the millisecond range).
const CHUNK_COST: usize = 1 << 21;
/// Largest decimation factor of one integer stage.
pub const MAX_STAGE_FACTOR: usize = 32;

/// Resampler filter parameters.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ResampleParams {
    /// Passband edge as a fraction of `min(sr_in, sr_out)/2`, clamped to `[0.5, 0.99]`.
    pub cutoff: f64,
    /// Stopband attenuation in dB, clamped to `[40, 160]`.
    pub atten_db: f64,
}

impl Default for ResampleParams {
    fn default() -> Self {
        ResampleParams {
            cutoff: 0.9,
            atten_db: 100.0,
        }
    }
}

impl ResampleParams {
    fn sanitized(&self) -> (f64, f64) {
        let cutoff = if self.cutoff.is_finite() {
            self.cutoff.clamp(0.5, 0.99)
        } else {
            0.9
        };
        let atten = if self.atten_db.is_finite() {
            self.atten_db.clamp(40.0, 160.0)
        } else {
            100.0
        };
        (cutoff, atten)
    }
}

/// Why a resampling did not produce a result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResampleError {
    /// Stopped by the progress callback.
    Cancelled,
    /// The output (or an intermediate buffer) of this many samples could not be allocated.
    TooLarge {
        /// Samples requested.
        samples: usize,
    },
}

impl From<Cancelled> for ResampleError {
    fn from(_: Cancelled) -> Self {
        ResampleError::Cancelled
    }
}

impl std::fmt::Display for ResampleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ResampleError::Cancelled => f.write_str("cancelled"),
            ResampleError::TooLarge { samples } => {
                write!(f, "not enough memory for {samples} output samples")
            }
        }
    }
}

impl std::error::Error for ResampleError {}

/// Sample types the resampler works on.
trait Sample: Copy + Send + Sync + Default + 'static {
    /// `Σ x[i]·h[i]` in `f32` with independent accumulators (auto-vectorized).
    fn dot(x: &[Self], h: &[f32]) -> Self;
    /// Accumulate `x·w` in `f64`.
    fn madd(acc: &mut (f64, f64), x: Self, w: f64);
    /// From an `f64` accumulator.
    fn from_acc(acc: (f64, f64)) -> Self;
}

impl Sample for f32 {
    #[inline]
    fn dot(x: &[f32], h: &[f32]) -> f32 {
        let mut acc = [0.0f32; 8];
        let ((xc, xr), (hc, hr)) = (x.as_chunks::<8>(), h.as_chunks::<8>());
        for (a, b) in xc.iter().zip(hc) {
            for k in 0..8 {
                acc[k] += a[k] * b[k];
            }
        }
        let mut s: f32 = acc.iter().sum();
        for (a, b) in xr.iter().zip(hr) {
            s += a * b;
        }
        s
    }

    #[inline]
    fn madd(acc: &mut (f64, f64), x: f32, w: f64) {
        acc.0 += w * f64::from(x);
    }

    fn from_acc(acc: (f64, f64)) -> f32 {
        acc.0 as f32
    }
}

impl Sample for Complex32 {
    #[inline]
    fn dot(x: &[Complex32], h: &[f32]) -> Complex32 {
        let mut re = [0.0f32; 4];
        let mut im = [0.0f32; 4];
        let ((xc, xr), (hc, hr)) = (x.as_chunks::<4>(), h.as_chunks::<4>());
        for (a, b) in xc.iter().zip(hc) {
            for k in 0..4 {
                re[k] += a[k].re * b[k];
                im[k] += a[k].im * b[k];
            }
        }
        let mut s = Complex32::new(re.iter().sum(), im.iter().sum());
        for (a, b) in xr.iter().zip(hr) {
            s += a * b;
        }
        s
    }

    #[inline]
    fn madd(acc: &mut (f64, f64), x: Complex32, w: f64) {
        acc.0 += w * f64::from(x.re);
        acc.1 += w * f64::from(x.im);
    }

    fn from_acc(acc: (f64, f64)) -> Complex32 {
        Complex32::new(acc.0 as f32, acc.1 as f32)
    }
}

/// Allocate a zeroed vector, failing instead of aborting.
fn alloc<T: Clone + Default>(n: usize) -> Result<Vec<T>, ResampleError> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| ResampleError::TooLarge { samples: n })?;
    v.resize(n, T::default());
    Ok(v)
}

/// Run `f(m)` for `m in 0..out.len()` in parallel chunks of about `CHUNK_COST / cost`
/// outputs, reporting progress (monotonic) and honouring cancellation.
fn par_fill<T: Send>(
    out: &mut [T],
    cost: usize,
    progress: Progress<'_>,
    f: impl Fn(usize) -> T + Sync,
) -> Result<(), Cancelled> {
    let threads = rayon::current_num_threads().max(1);
    let chunk = (CHUNK_COST / cost.max(1))
        .min(MAX_CHUNK)
        .min(out.len().div_ceil(threads * 8).max(1))
        .max(1);
    let tracker = crate::progress::Tracker::new(progress, out.len());
    out.par_chunks_mut(chunk)
        .enumerate()
        .try_for_each(|(c, dst)| {
            tracker.check()?;
            for (j, o) in dst.iter_mut().enumerate() {
                *o = f(c * chunk + j);
            }
            tracker.add(dst.len())
        })
}

/// The fractional (single) stage: windowed sinc evaluated at arbitrary positions.
#[derive(Debug, Clone)]
struct Interp {
    /// Input samples per output sample.
    step: f64,
    /// Kernel scale: `2·fc / sr_in` (sinc zero-crossings per input sample).
    scale: f64,
    /// Half-width of the kernel in input samples.
    reach: f64,
    /// `K(u)` for `u = i / PHASES`, `0 ≤ u ≤ Z` (+ one guard entry).
    table: Vec<f64>,
}

impl Interp {
    fn new(sr_in: f64, sr_out: f64, cutoff: f64, atten: f64) -> Interp {
        let nyq = sr_in.min(sr_out) / 2.0;
        let fp = cutoff * nyq;
        let fc = (fp + nyq) / 2.0;
        let df = nyq - fp;
        // Kaiser: N = (A − 7.95) / (14.36 Δf/sr_in) taps; Z = N·fc/sr_in zero-crossings/side.
        let z = ((atten - 7.95) * fc / (14.36 * df)).ceil().max(4.0);
        let beta = kaiser_beta(atten);
        let i0b = bessel_i0(beta);
        let n = (z as usize) * PHASES;
        let table = (0..=n + 1)
            .map(|i| {
                let u = i as f64 / PHASES as f64;
                if u >= z {
                    0.0
                } else {
                    let r = u / z;
                    sinc(u) * bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / i0b
                }
            })
            .collect();
        let scale = 2.0 * fc / sr_in;
        Interp {
            step: sr_in / sr_out,
            scale,
            reach: z / scale,
            table,
        }
    }

    #[inline]
    fn kernel(&self, tau: f64) -> f64 {
        let u = tau.abs() * self.scale * PHASES as f64;
        let i = u as usize;
        if i + 1 >= self.table.len() {
            return 0.0;
        }
        let f = u - i as f64;
        (self.table[i] + f * (self.table[i + 1] - self.table[i])) * self.scale
    }

    /// Calls `acc(n, weight)` for every input sample within reach of time `t`.
    #[inline]
    fn taps(&self, t: f64, len: usize, mut acc: impl FnMut(usize, f64)) {
        let lo = (t - self.reach).ceil().max(0.0) as usize;
        let hi = ((t + self.reach).floor() as isize).min(len as isize - 1);
        if hi < lo as isize {
            return;
        }
        for n in lo..=hi as usize {
            acc(n, self.kernel(t - n as f64));
        }
    }

    fn cost(&self) -> usize {
        (2.0 * self.reach) as usize + 1
    }

    fn run<T: Sample>(&self, x: &[T], out: &mut [T], p: Progress<'_>) -> Result<(), Cancelled> {
        par_fill(out, self.cost(), p, |m| {
            let mut acc = (0.0, 0.0);
            self.taps(m as f64 * self.step, x.len(), |n, w| {
                T::madd(&mut acc, x[n], w)
            });
            T::from_acc(acc)
        })
    }
}

/// The integer decimation stage: zero-phase low-pass evaluated at every `factor`-th sample.
#[derive(Debug, Clone)]
struct Decimator {
    factor: usize,
    taps: Vec<f32>,
}

impl Decimator {
    /// Stage decimating `r_in` by `factor` for a final rate `sr_out` with passband edge `fp`.
    fn design(r_in: f64, factor: usize, fp: f64, sr_out: f64, atten: f64) -> Decimator {
        let r_out = r_in / factor as f64;
        let fs = r_out - sr_out / 2.0;
        debug_assert!(fs > fp, "stage stopband {fs} below the passband edge {fp}");
        let tw = (fs - fp) / r_in;
        // A little more attenuation than the final stage: the stages' errors add.
        let a = (atten + 6.0).min(160.0);
        let n = crate::fir::kaiser_len(a, tw);
        assert!(
            n < crate::fir::MAX_TAPS,
            "decimation stage ×{factor} would need a clamped filter ({n} taps)"
        );
        let h = lowpass((fp + fs) / 2.0 / r_in, tw, a);
        Decimator {
            factor,
            taps: h.iter().map(|&v| v as f32).collect(),
        }
    }

    fn output_len(&self, len: usize) -> usize {
        len.div_ceil(self.factor)
    }

    fn run<T: Sample>(&self, x: &[T], out: &mut [T], p: Progress<'_>) -> Result<(), Cancelled> {
        let n = self.taps.len();
        let half = n / 2;
        par_fill(out, n, p, |j| {
            let c = j * self.factor;
            if c >= half && c + half < x.len() {
                T::dot(&x[c - half..c + half + 1], &self.taps)
            } else {
                // Edges: samples outside the signal are zero.
                let mut acc = (0.0, 0.0);
                for (k, &h) in self.taps.iter().enumerate() {
                    let i = c as isize + k as isize - half as isize;
                    if i >= 0 && (i as usize) < x.len() {
                        T::madd(&mut acc, x[i as usize], f64::from(h));
                    }
                }
                T::from_acc(acc)
            }
        })
    }
}

/// A configured resampler from `sr_in` to `sr_out`.
#[derive(Debug, Clone)]
pub struct Resampler {
    /// Input samples per output sample (`sr_in / sr_out`).
    step: f64,
    /// Integer pre-decimation stages (large downsampling ratios; empty otherwise).
    decim: Vec<Decimator>,
    /// The fractional stage (from `sr_in / ΠD_i` to `sr_out`).
    interp: Interp,
}

impl Resampler {
    /// Resampler for `sr_in → sr_out` (both > 0, finite).
    ///
    /// # Panics
    /// If a sample rate is not positive and finite.
    pub fn new(sr_in: f64, sr_out: f64, params: &ResampleParams) -> Resampler {
        assert!(
            sr_in.is_finite() && sr_in > 0.0 && sr_out.is_finite() && sr_out > 0.0,
            "sample rates must be positive"
        );
        let (cutoff, atten) = params.sanitized();
        let fp = cutoff * sr_out / 2.0;
        let mut decim = Vec::new();
        let mut r = sr_in;
        let total = (sr_in / (2.0 * sr_out)).floor();
        if (2.0..1e15).contains(&total) {
            let k = (total.ln() / (MAX_STAGE_FACTOR as f64).ln())
                .ceil()
                .max(1.0) as i32;
            let mut remaining = total;
            for i in 0..k {
                let d = remaining
                    .powf(1.0 / f64::from(k - i))
                    .floor()
                    .clamp(1.0, MAX_STAGE_FACTOR as f64);
                if d >= 2.0 {
                    decim.push(Decimator::design(r, d as usize, fp, sr_out, atten));
                    r /= d;
                }
                remaining = (remaining / d).floor().max(1.0);
            }
        }
        Resampler {
            step: sr_in / sr_out,
            interp: Interp::new(r, sr_out, cutoff, atten),
            decim,
        }
    }

    /// Number of output samples for `len_in` input samples: all `m` with `m·step < len_in`.
    pub fn output_len(&self, len_in: usize) -> usize {
        output_len(len_in, self.step)
    }

    /// Kernel half-width of the fractional stage, in input samples of the original rate.
    pub fn reach(&self) -> f64 {
        self.interp.reach * self.decimation() as f64
    }

    /// Total integer pre-decimation factor `ΠD_i` (1 = single stage).
    pub fn decimation(&self) -> usize {
        self.decim.iter().map(|d| d.factor).product()
    }

    /// Factors of the integer stages, in order.
    pub fn stages(&self) -> Vec<usize> {
        self.decim.iter().map(|d| d.factor).collect()
    }

    fn try_process<T: Sample>(
        &self,
        x: &[T],
        progress: Progress<'_>,
    ) -> Result<Vec<T>, ResampleError> {
        let n_out = self.output_len(x.len());
        let mut out = alloc::<T>(n_out)?;
        if self.decim.is_empty() {
            self.interp.run(x, &mut out, progress)?;
            return Ok(out);
        }
        // Progress split by estimated work (outputs × taps per stage).
        let mut lens = Vec::with_capacity(self.decim.len());
        let mut len = x.len();
        for d in &self.decim {
            len = d.output_len(len);
            lens.push(len);
        }
        let mut work: Vec<f64> = self
            .decim
            .iter()
            .zip(&lens)
            .map(|(d, &n)| (n * d.taps.len()) as f64)
            .collect();
        work.push((n_out * self.interp.cost()) as f64);
        let total: f64 = work.iter().sum::<f64>().max(1.0);
        let mut done = 0.0;
        let mut span = |w: f64| {
            let a = (done / total) as f32;
            done += w;
            (a, (done / total) as f32)
        };
        let mut cur: Option<Vec<T>> = None;
        for (i, d) in self.decim.iter().enumerate() {
            let mut next = alloc::<T>(lens[i])?;
            let (a, b) = span(work[i]);
            d.run(
                cur.as_deref().unwrap_or(x),
                &mut next,
                &stage(progress, a, b),
            )?;
            cur = Some(next);
        }
        let (a, _) = span(0.0);
        let mid = cur.expect("at least one stage");
        self.interp.run(&mid, &mut out, &stage(progress, a, 1.0))?;
        Ok(out)
    }

    /// Resample a real signal; `Err(TooLarge)` if the output cannot be allocated.
    pub fn try_process_real(
        &self,
        x: &[f32],
        progress: Progress<'_>,
    ) -> Result<Vec<f32>, ResampleError> {
        self.try_process(x, progress)
    }

    /// Resample a complex signal; `Err(TooLarge)` if the output cannot be allocated.
    pub fn try_process_complex(
        &self,
        x: &[Complex32],
        progress: Progress<'_>,
    ) -> Result<Vec<Complex32>, ResampleError> {
        self.try_process(x, progress)
    }

    /// Resample a real signal.
    ///
    /// # Panics
    /// If the output cannot be allocated (use [`Resampler::try_process_real`]).
    pub fn process_real(&self, x: &[f32], progress: Progress<'_>) -> Result<Vec<f32>, Cancelled> {
        unwrap_alloc(self.try_process(x, progress))
    }

    /// Resample a complex signal.
    ///
    /// # Panics
    /// If the output cannot be allocated (use [`Resampler::try_process_complex`]).
    pub fn process_complex(
        &self,
        x: &[Complex32],
        progress: Progress<'_>,
    ) -> Result<Vec<Complex32>, Cancelled> {
        unwrap_alloc(self.try_process(x, progress))
    }
}

fn unwrap_alloc<T>(r: Result<T, ResampleError>) -> Result<T, Cancelled> {
    match r {
        Ok(v) => Ok(v),
        Err(ResampleError::Cancelled) => Err(Cancelled),
        Err(e) => panic!("resample: {e}"),
    }
}

/// Number of output samples of a resampling of `len_in` samples with `step = sr_in/sr_out`.
fn output_len(len_in: usize, step: f64) -> usize {
    if len_in == 0 {
        return 0;
    }
    let n = (len_in as f64 / step).ceil();
    if !(n.is_finite() && n < usize::MAX as f64) {
        return usize::MAX;
    }
    let n = n as usize;
    // Guard against rounding at the boundary.
    if n > 0 && (n - 1) as f64 * step >= len_in as f64 {
        n - 1
    } else {
        n
    }
}

/// Output length of resampling `len_in` samples from `sr_in` to `sr_out` (for size checks
/// before running).
pub fn resampled_len(len_in: usize, sr_in: f64, sr_out: f64) -> usize {
    output_len(len_in, sr_in / sr_out)
}

/// T-19 Resample `x` from `sr_in` to `sr_out` (fractional values allowed).
///
/// # Panics
/// If the output cannot be allocated (use [`try_resample`]).
pub fn resample(
    x: &Samples,
    sr_in: f64,
    sr_out: f64,
    params: &ResampleParams,
    progress: Progress<'_>,
) -> Result<Samples, Cancelled> {
    unwrap_alloc(try_resample(x, sr_in, sr_out, params, progress))
}

/// [`resample`] that reports allocation failure instead of panicking.
pub fn try_resample(
    x: &Samples,
    sr_in: f64,
    sr_out: f64,
    params: &ResampleParams,
    progress: Progress<'_>,
) -> Result<Samples, ResampleError> {
    let r = Resampler::new(sr_in, sr_out, params);
    Ok(match x {
        Samples::Real(v) => r.try_process_real(v, progress)?.into(),
        Samples::Complex(v) => r.try_process_complex(v, progress)?.into(),
    })
}

/// Default passband of the ×2 interpolator of [`iq_to_real`] (fraction of sr/2).
pub const IQ_TO_REAL_CUTOFF: f64 = 0.95;

/// T-14 I/Q → REAL: complex `x` at `sr` → real signal at `2·sr` (returned with its SR), a
/// complex component at `f` landing at `f + sr/2`. `cutoff` as in [`ResampleParams::cutoff`].
pub fn iq_to_real(
    x: &[Complex32],
    sr: f64,
    cutoff: f64,
    progress: Progress<'_>,
) -> Result<(Vec<f32>, f64), Cancelled> {
    let r = Resampler::new(
        sr,
        2.0 * sr,
        &ResampleParams {
            cutoff,
            ..Default::default()
        },
    );
    let z = r.process_complex(x, progress)?;
    // Shift by +sr/2 at rate 2·sr: multiply by e^{jπn/2} = j^n, keep the real part.
    let y = z
        .par_iter()
        .enumerate()
        .map(|(n, c)| match n % 4 {
            0 => c.re,
            1 => -c.im,
            2 => -c.re,
            _ => c.im,
        })
        .collect();
    Ok((y, 2.0 * sr))
}

/// Passband edge of [`band_to_full`] (fraction of the output Nyquist): the band edges keep
/// their level up to 1 % of the band from the edge.
pub const BAND_CUTOFF: f64 = 0.98;

/// Sample rate of [`band_to_full`] for the band `(f1, f2)`: `⌈Δ⌉` for complex output and
/// `2·⌈Δ⌉` for real output (`Δ = f2 − f1`). Rounded **up** to whole hertz (SA keeps integer
/// sample rates, and a WAV header stores one), so the result's axis is at most 1 Hz wider
/// than the band; at least 1 Hz. Values within 1e-6 Hz of an integer are not rounded up.
pub fn band_rate(f1: f64, f2: f64, complex: bool) -> f64 {
    let d = (f2 - f1).abs();
    let c = (d - 1e-6).ceil().max(1.0);
    if complex { c } else { 2.0 * c }
}

/// "Shift & resample to H band": the band `[f1, f2]` of `x` (at `sr`) fills the whole
/// frequency axis of the result, `f1` at its bottom edge.
///
/// * **Real** `x` → real output at `sr_out = 2·⌈Δ⌉` ([`band_rate`]): `f → f − f1`, i.e. the
///   band occupies `0…Δ` of the display `0…sr_out/2`.
/// * **Complex** `x` → complex output at `sr_out = ⌈Δ⌉`: `f → f − f1 − sr_out/2`, i.e. `f1`
///   at `−sr_out/2` and the band (centre ≈ 0) fills `−sr_out/2…sr_out/2`.
///
/// Method: mix by `m = f1 + ⌈Δ⌉/2` (phase from the sample index in `f64`; a real input is
/// doubled so that `A·cos` becomes `A·e^{jωt}`), resample the complex result to `⌈Δ⌉` with
/// [`Resampler`] (its low-pass removes everything outside the band, including the mirror
/// image of a real input; integer pre-decimation for large ratios), and for a real input
/// convert it with [`iq_to_real`] (`f → f + ⌈Δ⌉/2`). Amplitudes are preserved in the band
/// (passband edge [`BAND_CUTOFF`] of the Nyquist, ≥ 100 dB stop band); the time base is
/// unchanged (output sample `k` at `k/sr_out` s). Returns the samples and `sr_out`.
///
/// # Panics
/// If `sr` is not positive and finite or `f2 ≤ f1`.
pub fn band_to_full(
    x: &Samples,
    sr: f64,
    (f1, f2): (f64, f64),
    progress: Progress<'_>,
) -> Result<(Samples, f64), ResampleError> {
    assert!(sr.is_finite() && sr > 0.0, "sample rate must be positive");
    assert!(f2 > f1, "empty band {f1}..{f2}");
    let complex = matches!(x, Samples::Complex(_));
    let sr_c = band_rate(f1, f2, true);
    let m = f1 + sr_c / 2.0;
    let mix = |n: usize| crate::spectral::phasor(n, -m, sr);
    let z: Vec<Complex32> = match x {
        Samples::Real(v) => {
            let mut z = alloc::<Complex32>(v.len())?;
            z.par_iter_mut().enumerate().for_each(|(n, o)| {
                let p = mix(n) * (2.0 * f64::from(v[n]));
                *o = Complex32::new(p.re as f32, p.im as f32);
            });
            z
        }
        Samples::Complex(v) => {
            let mut z = alloc::<Complex32>(v.len())?;
            z.par_iter_mut().enumerate().for_each(|(n, o)| {
                let a = v[n];
                let p = mix(n) * crate::fir::C64::new(f64::from(a.re), f64::from(a.im));
                *o = Complex32::new(p.re as f32, p.im as f32);
            });
            z
        }
    };
    if progress(0.1).is_break() {
        return Err(ResampleError::Cancelled);
    }
    let params = ResampleParams {
        cutoff: BAND_CUTOFF,
        ..Default::default()
    };
    let r = Resampler::new(sr, sr_c, &params);
    let span = if complex { 1.0 } else { 0.85 };
    let y = r.try_process_complex(&z, &stage(progress, 0.1, span))?;
    drop(z);
    if complex {
        return Ok((y.into(), sr_c));
    }
    let (y, sr_out) = iq_to_real(&y, sr_c, BAND_CUTOFF, &stage(progress, 0.85, 1.0))?;
    Ok((y.into(), sr_out))
}

/// E-6 "Save as real": complex `x` at `sr_in` → real signal at `sr_out` (any value, fractional
/// allowed), a complex component at `f` landing at `f + shift` with the **same amplitude**
/// (`A·e^{jωt}` → `A·cos(ω't)`), i.e. `y[n] = Re(x̃[n]·e^{j2π·shift·n/sr_out})` with `x̃` the
/// input resampled to `sr_out`.
///
/// Method (as [`band_to_full`]): the input band that the real file can hold,
/// `[−shift, sr_out/2 − shift]`, is mixed by `m = shift − sr_out/4` to `±sr_out/4` (phase from
/// the sample index in `f64`), resampled (complex) to `sr_out/2` by [`Resampler`] with passband
/// [`BAND_CUTOFF`] — which removes everything outside that band instead of letting it fold —
/// and converted with the ×2 interpolator of [`iq_to_real`] (`f → f + sr_out/4`). The mixing
/// runs at the input rate when `sr_out/2 − sr_in/2 ≤ shift ≤ sr_in/2` (the components that
/// wrap around the mixer's frequency circle then land outside `±sr_out/4`), else at
/// `R = max(sr_out/2, sr_in + 2·|m|)` (the input up-sampled to it first), where nothing wraps:
/// either way every component outside the band lands outside `±sr_out/4` and is removed
/// (≥ 90 dB), never aliased into the file. When no input frequency can reach the band (`|m| ≥ sr_in/2 + sr_out/4`) the
/// result is silence. Content within 1 % of the output Nyquist band from 0 Hz or `sr_out/2`
/// is attenuated (it would alias anyway). Accuracy: tone frequency exact to `f64` rounding,
/// passband ripple < 0.01 dB, stop band ≥ 90 dB (the [`Resampler`] targets). The time base is
/// unchanged (output sample `k` at `k/sr_out` s). Memory: up to about four full-length
/// complex copies at the larger of the two rates.
///
/// # Panics
/// If a sample rate is not positive and finite or `shift` is not finite.
pub fn iq_to_real_shifted(
    x: &[Complex32],
    sr_in: f64,
    sr_out: f64,
    shift: f64,
    progress: Progress<'_>,
) -> Result<Vec<f32>, ResampleError> {
    assert!(
        sr_in.is_finite() && sr_in > 0.0 && sr_out.is_finite() && sr_out > 0.0,
        "sample rates must be positive"
    );
    assert!(shift.is_finite(), "shift must be finite");
    let half = sr_out / 2.0;
    let params = ResampleParams {
        cutoff: BAND_CUTOFF,
        ..Default::default()
    };
    // Input frequency f → f + m: the wanted band [−shift, sr_out/2 − shift] → ±sr_out/4.
    let m = shift - sr_out / 4.0;
    if m.abs() >= sr_in / 2.0 + sr_out / 4.0 {
        // No input frequency reaches the band.
        let n = resampled_len(resampled_len(x.len(), sr_in, half), half, sr_out);
        return alloc::<f32>(n);
    }
    let same = |a: f64, b: f64| (a - b).abs() <= 1e-12 * a.max(b);
    // Mixing rate. At `sr_in` a component wraps to `f + m ∓ sr_in`; with
    // `sr_out/2 − sr_in/2 ≤ shift ≤ sr_in/2` every wrapped one lands outside ±sr_out/4 (in
    // the stop band of the resampler to sr_out/2), so the input rate itself will do (this
    // also implies sr_in ≥ sr_out/2). Otherwise up-sample to |m| + sr_in/2 ≤ r/2 (nothing
    // wraps), at least the band's sr_out/2.
    let r = if (half - sr_in / 2.0..=sr_in / 2.0).contains(&shift) {
        sr_in
    } else {
        half.max(sr_in + 2.0 * m.abs())
    };
    let up;
    let src: &[Complex32] = if same(r, sr_in) {
        x
    } else {
        up =
            Resampler::new(sr_in, r, &params).try_process_complex(x, &stage(progress, 0.0, 0.3))?;
        &up
    };
    let mut z = alloc::<Complex32>(src.len())?;
    z.par_iter_mut().enumerate().for_each(|(n, o)| {
        let a = src[n];
        let p = crate::spectral::phasor(n, m, r)
            * crate::fir::C64::new(f64::from(a.re), f64::from(a.im));
        *o = Complex32::new(p.re as f32, p.im as f32);
    });
    if progress(0.35).is_break() {
        return Err(ResampleError::Cancelled);
    }
    let z = if same(r, half) {
        z
    } else {
        Resampler::new(r, half, &params).try_process_complex(&z, &stage(progress, 0.35, 0.6))?
    };
    // ×2 complex interpolation, then the real part of the +sr_out/4 shift (j^n).
    let up2 = Resampler::new(half, sr_out, &params)
        .try_process_complex(&z, &stage(progress, 0.6, 1.0))?;
    drop(z);
    let mut y = alloc::<f32>(up2.len())?;
    y.par_iter_mut().enumerate().for_each(|(n, o)| {
        let c = up2[n];
        *o = match n % 4 {
            0 => c.re,
            1 => -c.im,
            2 => -c.re,
            _ => c.im,
        };
    });
    Ok(y)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::progress::no_progress;
    use std::f64::consts::TAU;

    /// Amplitude and frequency of the strongest component near `f` (single-bin DFT
    /// correlation over the middle of the record, `f64`).
    fn tone_amp(x: &Samples, sr: f64, f: f64) -> f64 {
        let n = x.len();
        let (a, b) = (n / 8, n - n / 8);
        let mut acc = crate::fir::C64::new(0.0, 0.0);
        for k in a..b {
            let v = match x {
                Samples::Real(v) => crate::fir::C64::new(f64::from(v[k]), 0.0),
                Samples::Complex(v) => crate::fir::C64::new(f64::from(v[k].re), f64::from(v[k].im)),
            };
            acc += v * crate::spectral::phasor(k, -f, sr);
        }
        let amp = acc.norm() / (b - a) as f64;
        if matches!(x, Samples::Real(_)) {
            2.0 * amp
        } else {
            amp
        }
    }

    #[test]
    fn band_rate_rounding() {
        assert_eq!(band_rate(1000.0, 1600.0, false), 1200.0);
        assert_eq!(band_rate(1000.0, 1600.0, true), 600.0);
        assert_eq!(band_rate(1000.0, 1600.4, true), 601.0);
        assert_eq!(band_rate(1000.0, 1600.0000001, true), 600.0);
        assert_eq!(band_rate(0.0, 0.2, true), 1.0);
    }

    /// Real: band [f1, f2] → 0…Δ at 2Δ; a tone at f1 + 0.3Δ lands at 0.3Δ with its amplitude,
    /// tones outside the band are suppressed.
    #[test]
    fn band_to_full_real() {
        let (sr, f1, f2) = (8000.0, 1500.0, 2100.0);
        let d = f2 - f1;
        let x: Vec<f32> = (0..40_000)
            .map(|i| {
                let t = i as f64 / sr;
                (0.5 * (TAU * (f1 + 0.3 * d) * t).cos()
                    + 0.3 * (TAU * 1000.0 * t).cos()
                    + 0.3 * (TAU * 2500.0 * t).cos()
                    + 0.3 * (TAU * 3000.0 * t).cos()) as f32
            })
            .collect();
        let (y, sr_out) = band_to_full(&x.into(), sr, (f1, f2), &no_progress).unwrap();
        assert_eq!(sr_out, 2.0 * d);
        assert!(matches!(y, Samples::Real(_)));
        assert_eq!(y.len(), 40_000 * 1200 / 8000);
        let a = tone_amp(&y, sr_out, 0.3 * d);
        assert!((a - 0.5).abs() < 0.005, "in-band amplitude {a}");
        // The out-of-band tones (1000, 2500, 3000 Hz and the mirror images) are gone: all
        // the power is the in-band tone's (0.5²/2).
        let v = y.as_real().unwrap();
        let p = v[600..5400]
            .iter()
            .map(|s| f64::from(*s).powi(2))
            .sum::<f64>()
            / 4800.0;
        assert!((p - 0.125).abs() < 0.002, "power {p}");
        assert!(y.as_real().unwrap().iter().all(|v| v.is_finite()));
    }

    fn real_tones(sr: f64, len: usize, tones: &[(f64, f64)]) -> Samples {
        (0..len)
            .map(|i| {
                tones
                    .iter()
                    .map(|&(f, a)| a * (TAU * (f * i as f64 / sr).fract()).cos())
                    .sum::<f64>() as f32
            })
            .collect::<Vec<f32>>()
            .into()
    }

    /// Fractional Δ: [1500, 2100.4] → ⌈Δ⌉ = 601; a tone at f1 + x lands at x (real, SR 1202)
    /// or at x − 300.5 (complex, SR 601).
    #[test]
    fn band_to_full_fractional_width() {
        let (sr, f1, f2, x) = (8000.0, 1500.0, 2100.4, 123.4);
        let r = real_tones(sr, 40_000, &[(f1 + x, 0.5)]);
        let (y, sr_out) = band_to_full(&r, sr, (f1, f2), &no_progress).unwrap();
        assert_eq!(sr_out, 1202.0);
        assert!((tone_amp(&y, sr_out, x) - 0.5).abs() < 0.005);
        let c: Samples = (0..40_000)
            .map(|i| Complex32::from_polar(0.5, (TAU * ((f1 + x) * i as f64 / sr).fract()) as f32))
            .collect::<Vec<_>>()
            .into();
        let (y, sr_out) = band_to_full(&c, sr, (f1, f2), &no_progress).unwrap();
        assert_eq!(sr_out, 601.0);
        assert!((tone_amp(&y, sr_out, x - 300.5) - 0.5).abs() < 0.005);
        assert!(tone_amp(&y, sr_out, 300.5 - x) < 3e-4, "mirror");
    }

    /// Real bands touching DC and Nyquist: the mirror image of the real input (which lies just
    /// outside the band edge after mixing) is suppressed, the in-band tone is kept.
    #[test]
    fn band_to_full_real_edges() {
        let sr = 8000.0;
        // [0, 600]: a tone at 50 Hz; its image −50 Hz would alias to 550 Hz of the result.
        let x = real_tones(sr, 40_000, &[(50.0, 0.5)]);
        let (y, sr_out) = band_to_full(&x, sr, (0.0, 600.0), &no_progress).unwrap();
        assert_eq!(sr_out, 1200.0);
        assert!((tone_amp(&y, sr_out, 50.0) - 0.5).abs() < 0.005);
        assert!(tone_amp(&y, sr_out, 550.0) < 3e-4, "DC image");
        // [3400, 4000]: a tone at 3950 Hz → 550; its image would alias to 50 Hz.
        let x = real_tones(sr, 40_000, &[(3950.0, 0.5)]);
        let (y, sr_out) = band_to_full(&x, sr, (3400.0, 4000.0), &no_progress).unwrap();
        assert_eq!(sr_out, 1200.0);
        assert!((tone_amp(&y, sr_out, 550.0) - 0.5).abs() < 0.005);
        assert!(tone_amp(&y, sr_out, 50.0) < 3e-4, "Nyquist image");
    }

    /// Complex: band [f1, f2] → −Δ/2…Δ/2 at Δ; a tone at f1 + 0.3Δ lands at −0.2Δ, tones at
    /// both signs outside the band are suppressed, nothing is mirrored.
    #[test]
    fn band_to_full_complex() {
        let (sr, f1, f2) = (48_000.0, -3000.0, 1000.0);
        let d = f2 - f1;
        let tone = |f: f64, a: f64, i: usize| {
            Complex32::from_polar(a as f32, (TAU * (f * i as f64 / sr).fract()) as f32)
        };
        let x: Vec<Complex32> = (0..96_000)
            .map(|i| {
                tone(f1 + 0.3 * d, 0.5, i)
                    + tone(5000.0, 0.3, i)
                    + tone(-9000.0, 0.3, i)
                    + tone(-f1 - 0.3 * d, 0.0, i)
            })
            .collect();
        let (y, sr_out) = band_to_full(&x.into(), sr, (f1, f2), &no_progress).unwrap();
        assert_eq!(sr_out, d);
        assert!(matches!(y, Samples::Complex(_)));
        assert_eq!(y.len(), 8000);
        let a = tone_amp(&y, sr_out, -0.2 * d);
        assert!((a - 0.5).abs() < 0.005, "in-band amplitude {a}");
        // No mirror at +0.2Δ, the out-of-band tones are gone (they would alias anywhere).
        assert!(tone_amp(&y, sr_out, 0.2 * d) < 3e-4);
        let total: f64 = match &y {
            Samples::Complex(v) => {
                v[1000..7000]
                    .iter()
                    .map(|c| f64::from(c.norm_sqr()))
                    .sum::<f64>()
                    / 6000.0
            }
            _ => unreachable!(),
        };
        // All power is the in-band tone (0.25).
        assert!((total - 0.25).abs() < 0.005, "power {total}");
    }

    /// Resampling a complex signal keeps positive and negative frequencies apart (no mirror,
    /// no conversion to real) up and down, and keeps the in-band level.
    #[test]
    fn complex_resample_keeps_sign_and_level() {
        let sr = 8000.0;
        let x: Vec<Complex32> = (0..32_000)
            .map(|i| {
                let ph = |f: f64| (TAU * (f * i as f64 / sr).fract()) as f32;
                Complex32::from_polar(0.5, ph(1000.0)) + Complex32::from_polar(0.25, ph(-700.0))
            })
            .collect();
        let xs: Samples = x.into();
        for out in [48_000.0, 3000.0, 8061.58] {
            let y = resample(&xs, sr, out, &ResampleParams::default(), &no_progress).unwrap();
            assert!(matches!(y, Samples::Complex(_)));
            assert_eq!(y.len(), resampled_len(32_000, sr, out));
            assert!((tone_amp(&y, out, 1000.0) - 0.5).abs() < 0.003, "{out}");
            assert!((tone_amp(&y, out, -700.0) - 0.25).abs() < 0.003, "{out}");
            assert!(tone_amp(&y, out, -1000.0) < 1e-4, "{out} mirror");
            assert!(tone_amp(&y, out, 700.0) < 1e-4, "{out} mirror");
        }
    }

    #[test]
    fn output_length() {
        let r = Resampler::new(8000.0, 4000.0, &ResampleParams::default());
        assert_eq!(r.output_len(10), 5);
        assert_eq!(r.output_len(11), 6);
        assert_eq!(r.output_len(0), 0);
        let r = Resampler::new(8000.0, 16000.0, &ResampleParams::default());
        assert_eq!(r.output_len(10), 20);
        let r = Resampler::new(8000.0, 8061.58, &ResampleParams::default());
        assert_eq!(r.output_len(8000), 8062);
        assert_eq!(resampled_len(8000, 1e-300, 8000.0), usize::MAX);
    }

    #[test]
    fn kernel_shape() {
        let r = Interp::new(8000.0, 8000.0, 0.9, 100.0);
        // DC gain: Σ k(t − n) ≈ 1 for any fractional t.
        for t in [100.0, 100.25, 100.5, 100.731] {
            let mut s = 0.0;
            r.taps(t, 1000, |_, w| s += w);
            assert!((s - 1.0).abs() < 1e-5, "{t}: {s}");
        }
    }

    #[test]
    fn identity_ratio_preserves_signal() {
        let x: Vec<f32> = (0..2000)
            .map(|i| (i as f32 * 0.05).sin() * 0.5 + (i as f32 * 0.31).cos() * 0.2)
            .collect();
        let y = Resampler::new(8000.0, 8000.0, &ResampleParams::default())
            .process_real(&x, &no_progress)
            .unwrap();
        assert_eq!(y.len(), x.len());
        for i in 200..1800 {
            assert!((x[i] - y[i]).abs() < 1e-4, "{i}");
        }
    }

    #[test]
    fn two_stage_matches_definition() {
        // 48 kHz → 4.8 kHz uses D = 5; a 1 kHz tone keeps its amplitude and phase alignment
        // (output m at input time 10·m).
        let r = Resampler::new(48_000.0, 4_800.0, &ResampleParams::default());
        assert_eq!(r.stages(), vec![5]);
        let x: Vec<f32> = (0..96_000)
            .map(|i| (std::f64::consts::TAU * 1000.0 * i as f64 / 48_000.0).sin() as f32)
            .collect();
        let y = r.process_real(&x, &no_progress).unwrap();
        assert_eq!(y.len(), 9600);
        for (m, &v) in y.iter().enumerate().take(7000).skip(2000) {
            let want = (std::f64::consts::TAU * 1000.0 * m as f64 / 4800.0).sin();
            assert!((f64::from(v) - want).abs() < 1e-4, "{m}");
        }
        assert_eq!(
            Resampler::new(8000.0, 3000.0, &ResampleParams::default()).decimation(),
            1
        );
    }

    #[test]
    fn stage_planning() {
        let p = ResampleParams::default();
        // 1 MS/s → 48 kHz: D = 10, one stage.
        assert_eq!(Resampler::new(1e6, 48_000.0, &p).stages(), vec![10]);
        // 1 MS/s → 50 Hz: D = 10 000 → 21 · 22 · 21.
        let r = Resampler::new(1e6, 50.0, &p);
        assert!(
            r.stages()
                .iter()
                .all(|&d| (2..=MAX_STAGE_FACTOR).contains(&d))
        );
        assert_eq!(r.stages().len(), 3);
        let d = r.decimation();
        assert!((5000..=10_000).contains(&d), "{d}");
        // Every stage fits without clamping, even at ratio 10⁶.
        for (a, b) in [(2.4e6, 24.0), (1e8, 50.0), (1e9, 1.0)] {
            let r = Resampler::new(a, b, &p);
            assert!(
                r.decimation() as f64 >= a / b / 8.0,
                "{a}→{b}: {:?}",
                r.stages()
            );
            for st in &r.decim {
                assert!(st.taps.len() < crate::fir::MAX_TAPS);
            }
        }
    }

    #[test]
    fn dot_products() {
        let x: Vec<f32> = (0..19).map(|i| i as f32).collect();
        let h = vec![0.5f32; 19];
        assert_eq!(f32::dot(&x, &h), 85.5);
        let c: Vec<Complex32> = (0..7).map(|i| Complex32::new(i as f32, 1.0)).collect();
        assert_eq!(Complex32::dot(&c, &h[..7]), Complex32::new(10.5, 3.5));
    }

    #[test]
    fn iq_to_real_doubles_length() {
        let x = vec![Complex32::new(0.5, 0.0); 100];
        let (y, sr) = iq_to_real(&x, 1000.0, IQ_TO_REAL_CUTOFF, &no_progress).unwrap();
        assert_eq!(sr, 2000.0);
        assert_eq!(y.len(), 200);
    }

    fn ctone(n: usize, f: f64, sr: f64, a: f64) -> Vec<Complex32> {
        (0..n)
            .map(|k| {
                let p = crate::spectral::phasor(k, f, sr) * a;
                Complex32::new(p.re as f32, p.im as f32)
            })
            .collect()
    }

    /// E-6: +300 Hz complex tone, shift 1500, 9600 → 8000 Hz: one real tone at 1800 Hz with
    /// the same amplitude (0.1 dB), no image at 1200 Hz, the time base kept.
    #[test]
    fn shifted_real_tone_lands_at_shift_plus_f() {
        let (sr, sr_out) = (9600.0, 8000.0);
        let x = ctone(9600, 300.0, sr, 0.5);
        let y = iq_to_real_shifted(&x, sr, sr_out, 1500.0, &no_progress).unwrap();
        assert!((y.len() as f64 - 8000.0).abs() <= 2.0, "{}", y.len());
        let y: Samples = y.into();
        let a = tone_amp(&y, sr_out, 1800.0);
        assert!((20.0 * (a / 0.5).log10()).abs() < 0.1, "amplitude {a}");
        let img = tone_amp(&y, sr_out, 1200.0);
        assert!(20.0 * (img / a).log10() < -80.0, "image {img}");
    }

    /// E-6: a slow input (2400 Hz) is up-sampled first, so a shift beyond its Nyquist does not
    /// wrap; content that would fold over 0 Hz is removed instead of aliased.
    #[test]
    fn shifted_real_upsamples_and_removes_folding_content() {
        let sr = 2400.0;
        let x: Vec<Complex32> = ctone(4800, 100.0, sr, 0.5)
            .into_iter()
            .zip(ctone(4800, -1000.0, sr, 0.5))
            .map(|(a, b)| a + b)
            .collect();
        // Shift 1800 at 8000: +100 → 1900; −1000 → 800 (inside the band, kept).
        let y: Samples = iq_to_real_shifted(&x, sr, 8000.0, 1800.0, &no_progress)
            .unwrap()
            .into();
        assert!((tone_amp(&y, 8000.0, 1900.0) - 0.5).abs() < 0.01);
        assert!((tone_amp(&y, 8000.0, 800.0) - 0.5).abs() < 0.01);
        // Shift 500 at 8000: −1000 would fold to 500 Hz: removed.
        let x = ctone(9600, -1000.0, 9600.0, 0.5);
        let y: Samples = iq_to_real_shifted(&x, 9600.0, 8000.0, 500.0, &no_progress)
            .unwrap()
            .into();
        assert!(tone_amp(&y, 8000.0, 500.0) < 0.5e-4);
        // Review cases: components outside the band never wrap into the file.
        for (f, sr, so, shift, wrap) in [
            (-1000.0, 2400.0, 8000.0, 500.0, 3500.0),
            (4000.0, 9600.0, 16000.0, 6000.0, 400.0),
            (2000.0, 4800.0, 9600.0, 3000.0, 200.0),
        ] {
            let x = ctone(2 * sr as usize, f, sr, 0.5);
            let y: Samples = iq_to_real_shifted(&x, sr, so, shift, &no_progress)
                .unwrap()
                .into();
            let peak = y
                .as_real()
                .unwrap()
                .iter()
                .skip(y.len() / 8)
                .take(y.len() * 3 / 4)
                .fold(0.0f32, |a, v| a.max(v.abs()));
            let db = 20.0 * (f64::from(peak) / 0.5).log10();
            assert!(
                db < -80.0,
                "{f} Hz {sr}→{so} shift {shift}: peak {db:.1} dB"
            );
            assert!(tone_amp(&y, so, wrap) < 0.5e-4, "{f} → {wrap}");
        }
        // Mixing at the input rate (9600 → 8000, shift 1800): the in-band tone kept, the
        // ones at ±4700 Hz (beyond the output band; −4700 wraps at 9600 Hz) leave nothing: the
        // output equals that of the in-band tone alone. Shift 0 at 4800 → 9600 would wrap
        // −2000 Hz to 2800 Hz at the input rate: up-sampled, removed.
        let alone = ctone(19200, 300.0, 9600.0, 0.5);
        let x: Vec<Complex32> = alone
            .iter()
            .zip(ctone(19200, 4700.0, 9600.0, 0.5))
            .zip(ctone(19200, -4700.0, 9600.0, 0.5))
            .map(|((a, b), c)| a + b + c)
            .collect();
        let y = iq_to_real_shifted(&x, 9600.0, 8000.0, 1800.0, &no_progress).unwrap();
        let y0 = iq_to_real_shifted(&alone, 9600.0, 8000.0, 1800.0, &no_progress).unwrap();
        let (a, b) = (y.len() / 8, y.len() - y.len() / 8);
        let diff = y[a..b]
            .iter()
            .zip(&y0[a..b])
            .fold(0.0f32, |m, (p, q)| m.max((p - q).abs()));
        assert!(20.0 * (f64::from(diff) / 0.5).log10() < -80.0, "{diff}");
        assert!((tone_amp(&y0.into(), 8000.0, 2100.0) - 0.5).abs() < 0.005);
        let x = ctone(9600, -2000.0, 4800.0, 0.5);
        let y: Samples = iq_to_real_shifted(&x, 4800.0, 9600.0, 0.0, &no_progress)
            .unwrap()
            .into();
        assert!(tone_amp(&y, 9600.0, 2800.0) < 0.5e-4);
        assert!(tone_amp(&y, 9600.0, 2000.0) < 0.5e-4);
        // Nothing reaches the band: silence of the right length.
        let x = ctone(4800, 100.0, 4800.0, 0.5);
        let y = iq_to_real_shifted(&x, 4800.0, 8000.0, 50_000.0, &no_progress).unwrap();
        assert!((y.len() as i64 - 8000).abs() <= 2);
        assert!(y.iter().all(|&v| v == 0.0));
        // Same rate in and out (no resampling of the mixed signal).
        let x = ctone(8000, 250.0, 16000.0, 0.25);
        let y: Samples = iq_to_real_shifted(&x, 16000.0, 32000.0, 3000.0, &no_progress)
            .unwrap()
            .into();
        assert!((tone_amp(&y, 32000.0, 3250.0) - 0.25).abs() < 0.005);
    }
}

/// Tester (MSRV 1.95 rewrite of `dot` with `as_chunks`): the vectorised dot products equal a
/// naive `f64` dot product for every length 0..=40 (all chunk / remainder splits: 8 for real,
/// 4 for complex), including empty slices.
#[cfg(test)]
mod dot_golden_tests {
    use super::*;

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    #[test]
    fn real_dot_matches_naive_for_lengths_0_to_40() {
        let mut seed = 7u64;
        for n in 0..=40usize {
            let x: Vec<f32> = (0..n).map(|_| lcg(&mut seed)).collect();
            let h: Vec<f32> = (0..n).map(|_| lcg(&mut seed)).collect();
            let want: f64 = x
                .iter()
                .zip(&h)
                .map(|(a, b)| f64::from(*a) * f64::from(*b))
                .sum();
            let got = f64::from(<f32 as Sample>::dot(&x, &h));
            let scale: f64 = x
                .iter()
                .zip(&h)
                .map(|(a, b)| f64::from((a * b).abs()))
                .sum();
            assert!(
                (got - want).abs() <= 1e-6 * scale.max(1.0),
                "n={n}: got {got}, want {want}"
            );
            // Every element counts (a lost remainder or chunk would show): a one-hot `h`
            // picks exactly x[k].
            for k in 0..n {
                let mut e = vec![0.0f32; n];
                e[k] = 1.0;
                assert_eq!(<f32 as Sample>::dot(&x, &e), x[k], "n={n} k={k}");
            }
        }
    }

    #[test]
    fn complex_dot_matches_naive_for_lengths_0_to_40() {
        let mut seed = 11u64;
        for n in 0..=40usize {
            let x: Vec<Complex32> = (0..n)
                .map(|_| Complex32::new(lcg(&mut seed), lcg(&mut seed)))
                .collect();
            let h: Vec<f32> = (0..n).map(|_| lcg(&mut seed)).collect();
            let (mut wr, mut wi) = (0f64, 0f64);
            for (a, b) in x.iter().zip(&h) {
                wr += f64::from(a.re) * f64::from(*b);
                wi += f64::from(a.im) * f64::from(*b);
            }
            let got = <Complex32 as Sample>::dot(&x, &h);
            let tol = 1e-6 * (n as f64).max(1.0);
            assert!(
                (f64::from(got.re) - wr).abs() <= tol && (f64::from(got.im) - wi).abs() <= tol,
                "n={n}: got {got}, want {wr}+{wi}i"
            );
            for k in 0..n {
                let mut e = vec![0.0f32; n];
                e[k] = 1.0;
                assert_eq!(<Complex32 as Sample>::dot(&x, &e), x[k], "n={n} k={k}");
            }
        }
    }
}
