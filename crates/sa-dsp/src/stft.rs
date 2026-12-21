//! Short-time Fourier transform for the sonogram (S-1 SizeFFT, S-2 Shear, S-4 WinF, S-6 ALC).
//!
//! * Column `c` is the windowed FFT of samples `[c·hop, c·hop + N)`; samples past the end of the
//!   signal are zero (the last column may be partial; a signal shorter than N gives one
//!   zero-padded column).
//! * Number of columns: `0` for an empty signal, `1` if `len ≤ N`, else
//!   `min(1 + ⌈(len − N) / hop⌉, ⌈len / hop⌉)` — enough columns to reach the last sample, but
//!   no column starting past the end (the second term only matters when `hop > N`).
//! * Output is power in dB, normalized with the window's coherent gain so that a full-scale
//!   sine (`amp = 1`, real) or complex exponential (`|x| = 1`, I/Q) on a bin centre reads
//!   0 dBFS. Accuracy: within 0.01 dB on a bin centre for every window; between bins the
//!   scalloping loss of the window applies (Flat-top < 0.02 dB, Hann up to 1.42 dB).
//! * Real signals give bins `0..=N/2` (0 .. sr/2). The DC and Nyquist bins have no mirror
//!   image, so they are corrected by −6.02 dB: a DC offset of amplitude `A` reads `20·log10(A)`.
//! * Complex signals give `N` fftshifted bins:
//!   bin `k` is `(k − N/2)·sr/N`, i.e. `−sr/2 .. +sr/2 − sr/N`.
//! * Every column also yields its peak (maximum dB over all bins), used by ALC.
//! * The display converts these levels to SA's scale ([`crate::level`]) or to a power
//!   spectral density in dB/Hz ([`crate::level::psd_offset_db`], S-10); HRes
//!   ([`crate::hres`]) is a display post-process of the pooled columns, not part of the STFT.
//! * **Avg** (S-10, GitHub #45; [`StftParams::avg`] = K > 1): Welch averaging. Column `c` is
//!   the mean power of K blocks of N samples with 50 % overlap (step N/2), centred on the
//!   centre of the plain column's window: block `j` starts at
//!   `c·hop − (K − 1)·N/4 + j·N/2`, the whole column spans `(K + 1)·N/2` samples. The powers
//!   are averaged in linear power, then converted to dB with the same normalization, so a
//!   steady tone keeps its level and the noise floor its mean (its speckle falls by about
//!   √K). Every block that overlaps the signal counts; its samples outside the signal are
//!   zero, as in the plain column's zero padding (so every sample, also the first and last
//!   N/4, is in some block; edge columns read a little lower, as a partial plain column
//!   does). A column with no such block (not reachable for a column inside the signal) is
//!   the plain column. K = 1 is the plain STFT above, bit for bit.
//!
//! FFT plans are shared; per-thread scratch buffers are allocated once per rayon work item
//! (via `map_init`), never per column.

use std::sync::Arc;

use rayon::prelude::*;
use realfft::{RealFftPlanner, RealToComplex};
use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};
use sa_core::{Samples, SignalKind};
use serde::{Deserialize, Serialize};

use crate::window::{Window, WindowKind};

/// Smallest SizeFFT.
pub const MIN_FFT_SIZE: usize = 16;
/// Largest SizeFFT.
pub const MAX_FFT_SIZE: usize = 65536;
/// Level reported for bins with zero power (digital silence).
pub const FLOOR_DB: f32 = -300.0;
/// Correction applied to the DC and Nyquist bins of a real signal (`20·log10(2)`).
const DC_NYQUIST_DB: f32 = 6.020_6;
/// Columns between cancellation checks inside one pooled output column (divided by Avg).
const CANCEL_EVERY: usize = 64;
/// Largest Avg (Welch blocks per column, S-10).
pub const MAX_AVG: usize = 8;
/// The Avg values the UI and the CLI offer (S-10).
pub const AVG_CHOICES: [usize; 4] = [1, 2, 4, 8];

fn default_avg() -> usize {
    1
}

/// STFT parameters (the sonogram's SizeFFT / Shear / WinF).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StftParams {
    /// FFT size N: a power of two in `MIN_FFT_SIZE..=MAX_FFT_SIZE` (default 1024).
    pub fft_size: usize,
    /// Step between columns in samples ("Shear"), ≥ 1. `hop = fft_size` means no overlap.
    pub hop: usize,
    /// Window function.
    pub window: WindowKind,
    /// Avg (S-10): Welch blocks averaged per column, `1..=MAX_AVG` (1: plain STFT; see the
    /// module docs). Absent in data saved before it existed: 1.
    #[serde(default = "default_avg")]
    pub avg: usize,
}

impl Default for StftParams {
    fn default() -> Self {
        StftParams {
            fft_size: 1024,
            hop: 1024,
            window: WindowKind::default(),
            avg: 1,
        }
    }
}

/// Invalid STFT parameters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StftError {
    /// `fft_size` is not a power of two in the allowed range.
    BadFftSize(usize),
    /// `hop` is zero.
    BadHop,
    /// `avg` is not in `1..=MAX_AVG`.
    BadAvg(usize),
}

impl std::fmt::Display for StftError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StftError::BadFftSize(n) => write!(
                f,
                "SizeFFT must be a power of two between {MIN_FFT_SIZE} and {MAX_FFT_SIZE}, got {n}"
            ),
            StftError::BadHop => f.write_str("Shear must be at least 1 sample"),
            StftError::BadAvg(k) => write!(f, "Avg must be between 1 and {MAX_AVG}, got {k}"),
        }
    }
}

impl std::error::Error for StftError {}

/// The computation was cancelled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cancelled;

impl StftParams {
    /// Check the parameters.
    pub fn validate(&self) -> Result<(), StftError> {
        if !self.fft_size.is_power_of_two()
            || !(MIN_FFT_SIZE..=MAX_FFT_SIZE).contains(&self.fft_size)
        {
            return Err(StftError::BadFftSize(self.fft_size));
        }
        if self.hop == 0 {
            return Err(StftError::BadHop);
        }
        if !(1..=MAX_AVG).contains(&self.avg) {
            return Err(StftError::BadAvg(self.avg));
        }
        Ok(())
    }

    /// Samples one column spans: N, with Avg K > 1 `(K + 1)·N/2` (S-10).
    pub fn column_span(&self) -> usize {
        if self.avg <= 1 {
            self.fft_size
        } else {
            (self.avg + 1) * self.fft_size / 2
        }
    }

    /// Start (may be negative) of Welch block `j` of column `c` (see the module docs).
    fn block_start(&self, c: usize, j: usize) -> i64 {
        let n = self.fft_size as i64;
        (c * self.hop) as i64 - (self.avg.max(1) as i64 - 1) * n / 4 + j as i64 * n / 2
    }

    /// Number of columns for a signal of `len` samples (see the module docs).
    pub fn n_columns(&self, len: usize) -> usize {
        if len == 0 {
            0
        } else if len <= self.fft_size {
            1
        } else {
            let hop = self.hop.max(1);
            (1 + (len - self.fft_size).div_ceil(hop)).min(len.div_ceil(hop))
        }
    }

    /// Number of frequency bins: `N/2 + 1` for real signals, `N` for complex.
    pub fn n_bins(&self, kind: SignalKind) -> usize {
        match kind {
            SignalKind::Real => self.fft_size / 2 + 1,
            SignalKind::Complex => self.fft_size,
        }
    }

    /// Centre frequency of bin `k` in Hz.
    pub fn bin_freq(&self, kind: SignalKind, sample_rate: f64, k: usize) -> f64 {
        let df = sample_rate / self.fft_size as f64;
        match kind {
            SignalKind::Real => k as f64 * df,
            SignalKind::Complex => (k as f64 - (self.fft_size / 2) as f64) * df,
        }
    }

    /// Fractional bin index of frequency `f` (inverse of [`StftParams::bin_freq`]).
    pub fn freq_to_bin(&self, kind: SignalKind, sample_rate: f64, f: f64) -> f64 {
        let df = sample_rate / self.fft_size as f64;
        match kind {
            SignalKind::Real => f / df,
            SignalKind::Complex => f / df + (self.fft_size / 2) as f64,
        }
    }

    /// First sample of column `c`.
    pub fn column_start(&self, c: usize) -> usize {
        c * self.hop
    }
}

enum Plan {
    Real(Arc<dyn RealToComplex<f32>>),
    Complex(Arc<dyn Fft<f32>>),
}

/// A configured STFT engine for one signal kind. Cheap to share between threads.
pub struct Stft {
    params: StftParams,
    kind: SignalKind,
    window: Window,
    win: Vec<f32>,
    /// dB offset added to `10·log10(|X|²)` (normalization).
    offset_db: f32,
    plan: Plan,
}

impl std::fmt::Debug for Stft {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Stft")
            .field("params", &self.params)
            .field("kind", &self.kind)
            .finish_non_exhaustive()
    }
}

/// Per-thread buffers for computing columns.
struct Worker {
    real_in: Vec<f32>,
    spec: Vec<Complex<f32>>,
    scratch: Vec<Complex<f32>>,
    col: Vec<f32>,
    acc: Vec<f32>,
    /// Welch power accumulator (Avg > 1).
    pow: Vec<f32>,
}

/// A full (or partial) spectrogram: `cols × bins` dB values, column-major.
#[derive(Debug, Clone, PartialEq)]
pub struct Spectrogram {
    /// Bins per column.
    pub bins: usize,
    /// Number of columns.
    pub cols: usize,
    /// dB values, `data[c * bins + k]`.
    pub data: Vec<f32>,
    /// Per-column maximum dB.
    pub peaks: Vec<f32>,
}

impl Spectrogram {
    /// Column `c`.
    pub fn column(&self, c: usize) -> &[f32] {
        &self.data[c * self.bins..(c + 1) * self.bins]
    }
}

impl Stft {
    /// Plan an STFT for signals of `kind`.
    pub fn new(params: StftParams, kind: SignalKind) -> Result<Stft, StftError> {
        params.validate()?;
        let n = params.fft_size;
        // Symmetric, as SA's sonogram (positions i/(N−1)).
        let window = Window::new_symmetric(params.window, n);
        // Amplitude of a bin-centred tone after windowing: A·Σw/2 (real), A·Σw (complex).
        let ref_amp = match kind {
            SignalKind::Real => window.sum() / 2.0,
            SignalKind::Complex => window.sum(),
        };
        let offset_db = (-20.0 * ref_amp.log10()) as f32;
        let plan = match kind {
            SignalKind::Real => Plan::Real(RealFftPlanner::<f32>::new().plan_fft_forward(n)),
            SignalKind::Complex => Plan::Complex(FftPlanner::<f32>::new().plan_fft_forward(n)),
        };
        Ok(Stft {
            params,
            kind,
            win: window.coeffs_f32(),
            window,
            offset_db,
            plan,
        })
    }

    /// Parameters.
    pub fn params(&self) -> &StftParams {
        &self.params
    }

    /// Signal kind this engine was planned for.
    pub fn kind(&self) -> SignalKind {
        self.kind
    }

    /// The window (coefficients, coherent gain, ENBW).
    pub fn window(&self) -> &Window {
        &self.window
    }

    /// Bins per column.
    pub fn n_bins(&self) -> usize {
        self.params.n_bins(self.kind)
    }

    /// Number of columns for a signal of `len` samples.
    pub fn n_columns(&self, len: usize) -> usize {
        self.params.n_columns(len)
    }

    fn worker(&self) -> Worker {
        let n = self.params.fft_size;
        let (spec_len, scratch_len) = match &self.plan {
            Plan::Real(p) => (n / 2 + 1, p.get_scratch_len()),
            Plan::Complex(p) => (n, p.get_inplace_scratch_len()),
        };
        Worker {
            real_in: vec![
                0.0;
                if matches!(self.plan, Plan::Real(_)) {
                    n
                } else {
                    0
                }
            ],
            spec: vec![Complex::new(0.0, 0.0); spec_len],
            scratch: vec![Complex::new(0.0, 0.0); scratch_len],
            col: vec![0.0; self.n_bins()],
            acc: vec![0.0; self.n_bins()],
            pow: if self.params.avg > 1 {
                vec![0.0; self.n_bins()]
            } else {
                Vec::new()
            },
        }
    }

    /// Column `c` with Avg K > 1 (Welch, see the module docs) into `out`; returns its peak.
    fn welch_column_into(
        &self,
        w: &mut Worker,
        samples: &Samples,
        c: usize,
        out: &mut [f32],
    ) -> f32 {
        let n = self.params.fft_size;
        let len = samples.len() as i64;
        let mut pow = std::mem::take(&mut w.pow);
        pow.fill(0.0);
        let mut count = 0usize;
        for j in 0..self.params.avg {
            let s = self.params.block_start(c, j);
            if s + n as i64 <= 0 || s >= len {
                continue;
            }
            // The part of the block inside the signal: offsets [i0, i1) of samples s + i.
            let i0 = (-s).max(0) as usize;
            let i1 = (len - s).min(n as i64) as usize;
            let s0 = (s + i0 as i64) as usize;
            count += 1;
            match (&self.plan, samples) {
                (Plan::Real(plan), Samples::Real(x)) => {
                    w.real_in.fill(0.0);
                    for ((d, &v), &wi) in w.real_in[i0..i1]
                        .iter_mut()
                        .zip(&x[s0..s0 + (i1 - i0)])
                        .zip(&self.win[i0..i1])
                    {
                        *d = v * wi;
                    }
                    plan.process_with_scratch(&mut w.real_in, &mut w.spec, &mut w.scratch)
                        .expect("buffer sizes match the plan");
                    for (p, v) in pow.iter_mut().zip(&w.spec) {
                        *p += v.norm_sqr();
                    }
                }
                (Plan::Complex(plan), Samples::Complex(x)) => {
                    w.spec.fill(Complex::new(0.0, 0.0));
                    for ((d, &v), &wi) in w.spec[i0..i1]
                        .iter_mut()
                        .zip(&x[s0..s0 + (i1 - i0)])
                        .zip(&self.win[i0..i1])
                    {
                        *d = Complex::new(v.re * wi, v.im * wi);
                    }
                    plan.process_with_scratch(&mut w.spec, &mut w.scratch);
                    let half = n / 2;
                    for (k, p) in pow.iter_mut().enumerate().take(n) {
                        *p += w.spec[(k + half) % n].norm_sqr();
                    }
                }
                _ => panic!("Stft planned for {:?} got other samples", self.kind),
            }
        }
        if count == 0 {
            // No block overlaps the signal: the plain (zero-padded) column.
            w.pow = pow;
            return self.plain_column_into(w, samples, c, out);
        }
        let inv = 1.0 / count as f32;
        for (o, &p) in out.iter_mut().zip(&pow) {
            *o = self.to_db(p * inv);
        }
        w.pow = pow;
        if self.kind == SignalKind::Real {
            for k in [0, n / 2] {
                if out[k] > FLOOR_DB {
                    out[k] = (out[k] - DC_NYQUIST_DB).max(FLOOR_DB);
                }
            }
        }
        out.iter()
            .take(self.n_bins())
            .copied()
            .fold(f32::NEG_INFINITY, f32::max)
    }

    /// Compute column `c` of `samples` into `out` (`n_bins` values) and return its peak.
    ///
    /// # Panics
    /// If `samples` is not of the kind this engine was planned for, or `out` is too short.
    fn column_into(&self, w: &mut Worker, samples: &Samples, c: usize, out: &mut [f32]) -> f32 {
        if self.params.avg > 1 {
            self.welch_column_into(w, samples, c, out)
        } else {
            self.plain_column_into(w, samples, c, out)
        }
    }

    /// Column `c` of the plain STFT (Avg 1) into `out`; returns its peak.
    fn plain_column_into(
        &self,
        w: &mut Worker,
        samples: &Samples,
        c: usize,
        out: &mut [f32],
    ) -> f32 {
        let n = self.params.fft_size;
        let start = self.params.column_start(c);
        match (&self.plan, samples) {
            (Plan::Real(plan), Samples::Real(x)) => {
                let avail = x.len().saturating_sub(start).min(n);
                for i in 0..avail {
                    w.real_in[i] = x[start + i] * self.win[i];
                }
                w.real_in[avail..].fill(0.0);
                plan.process_with_scratch(&mut w.real_in, &mut w.spec, &mut w.scratch)
                    .expect("buffer sizes match the plan");
                let mut peak = f32::NEG_INFINITY;
                for (o, s) in out.iter_mut().zip(&w.spec) {
                    *o = self.to_db(s.norm_sqr());
                }
                // DC and Nyquist have no mirror image: a DC of amplitude A reads 20·log10(A).
                for k in [0, n / 2] {
                    if out[k] > FLOOR_DB {
                        out[k] = (out[k] - DC_NYQUIST_DB).max(FLOOR_DB);
                    }
                }
                for &o in out.iter().take(n / 2 + 1) {
                    peak = peak.max(o);
                }
                peak
            }
            (Plan::Complex(plan), Samples::Complex(x)) => {
                let avail = x.len().saturating_sub(start).min(n);
                for i in 0..avail {
                    let v = x[start + i];
                    w.spec[i] = Complex::new(v.re * self.win[i], v.im * self.win[i]);
                }
                w.spec[avail..].fill(Complex::new(0.0, 0.0));
                plan.process_with_scratch(&mut w.spec, &mut w.scratch);
                let half = n / 2;
                for (k, o) in out.iter_mut().enumerate().take(n) {
                    *o = self.to_db(w.spec[(k + half) % n].norm_sqr());
                }
                out.iter()
                    .take(n)
                    .copied()
                    .fold(f32::NEG_INFINITY, f32::max)
            }
            _ => panic!("Stft planned for {:?} got other samples", self.kind),
        }
    }

    #[inline]
    fn to_db(&self, power: f32) -> f32 {
        if power > 0.0 {
            (10.0 * power.log10() + self.offset_db).max(FLOOR_DB)
        } else {
            FLOOR_DB
        }
    }

    /// Compute `n_out` output columns starting at STFT column `first_col`, where each output
    /// column is the bin-wise **maximum** of `pool` consecutive STFT columns (`pool = 1`: plain
    /// STFT; `pool = 2^L`: LOD level L, so short bursts stay visible when zoomed out). Output
    /// columns past the last STFT column read [`FLOOR_DB`].
    ///
    /// `out` receives `n_out × n_bins` values (column-major), `peaks` `n_out` column maxima.
    /// Runs in parallel on the rayon pool; `cancel` is polled every 64 STFT columns.
    pub fn compute_pooled(
        &self,
        samples: &Samples,
        first_col: usize,
        pool: usize,
        out: &mut [f32],
        peaks: &mut [f32],
        cancel: &(dyn Fn() -> bool + Sync),
    ) -> Result<(), Cancelled> {
        self.compute_region(
            samples,
            first_col,
            pool,
            1,
            0..self.n_bins(),
            out,
            peaks,
            cancel,
        )
    }

    /// Number of bins after max-pooling groups of `bin_pool` bins (the last group may be
    /// partial).
    pub fn pooled_bins(&self, bin_pool: usize) -> usize {
        self.n_bins().div_ceil(bin_pool.max(1))
    }

    /// Like [`Stft::compute_pooled`], but also max-pools the frequency axis: pooled bin `j` is
    /// the maximum of bins `[j·bin_pool, (j+1)·bin_pool)`. Only pooled bins in `bin_range` are
    /// written: `out` holds `n_out × bin_range.len()` values. `peaks` are always the maxima
    /// over **all** bins (so ALC does not depend on the band shown).
    #[allow(clippy::too_many_arguments)]
    pub fn compute_region(
        &self,
        samples: &Samples,
        first_col: usize,
        pool: usize,
        bin_pool: usize,
        bin_range: std::ops::Range<usize>,
        out: &mut [f32],
        peaks: &mut [f32],
        cancel: &(dyn Fn() -> bool + Sync),
    ) -> Result<(), Cancelled> {
        let pool = pool.max(1);
        let bin_pool = bin_pool.max(1);
        let total = self.n_columns(samples.len());
        let nb = bin_range.len();
        assert!(
            bin_range.end <= self.pooled_bins(bin_pool),
            "bin range out of bounds"
        );
        assert_eq!(out.len(), peaks.len() * nb, "out/peaks size mismatch");
        if nb == 0 {
            return if cancel() { Err(Cancelled) } else { Ok(()) };
        }
        let src = bin_range.start * bin_pool..(bin_range.end * bin_pool).min(self.n_bins());
        // Avg K costs K FFTs per column: check as often in FFTs as with K = 1.
        let cancel_every = (CANCEL_EVERY / self.params.avg.max(1)).max(1);
        out.par_chunks_mut(nb)
            .zip(peaks.par_iter_mut())
            .enumerate()
            .try_for_each_init(
                || self.worker(),
                |w, (j, (o, p))| {
                    if cancel() {
                        return Err(Cancelled);
                    }
                    let c0 = first_col + j * pool;
                    let c1 = (c0 + pool).min(total);
                    if c0 >= c1 {
                        o.fill(FLOOR_DB);
                        *p = FLOOR_DB;
                        return Ok(());
                    }
                    let mut col = std::mem::take(&mut w.col);
                    let mut acc = std::mem::take(&mut w.acc);
                    *p = self.column_into(w, samples, c0, &mut acc);
                    for c in c0 + 1..c1 {
                        if (c - c0).is_multiple_of(cancel_every) && cancel() {
                            w.col = col;
                            w.acc = acc;
                            return Err(Cancelled);
                        }
                        let pk = self.column_into(w, samples, c, &mut col);
                        for (a, &b) in acc[src.clone()].iter_mut().zip(&col[src.clone()]) {
                            *a = a.max(b);
                        }
                        *p = p.max(pk);
                    }
                    if bin_pool == 1 {
                        o.copy_from_slice(&acc[src.clone()]);
                    } else {
                        for (oj, g) in o.iter_mut().zip(acc[src.clone()].chunks(bin_pool)) {
                            *oj = g.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        }
                    }
                    w.col = col;
                    w.acc = acc;
                    Ok(())
                },
            )
    }

    /// Compute the whole spectrogram of `samples`, max-pooling `pool` columns per output column.
    pub fn compute_all(&self, samples: &Samples, pool: usize) -> Spectrogram {
        let bins = self.n_bins();
        let cols = self.n_columns(samples.len()).div_ceil(pool.max(1));
        let mut data = vec![0.0; cols * bins];
        let mut peaks = vec![0.0; cols];
        self.compute_region(samples, 0, pool, 1, 0..bins, &mut data, &mut peaks, &|| {
            false
        })
        .expect("not cancelled");
        Spectrogram {
            bins,
            cols,
            data,
            peaks,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn argmax(v: &[f32]) -> usize {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap()
    }

    fn params(n: usize, hop: usize, window: WindowKind) -> StftParams {
        StftParams {
            fft_size: n,
            hop,
            window,
            avg: 1,
        }
    }

    #[test]
    fn validation() {
        assert!(params(1024, 1, WindowKind::Hann).validate().is_ok());
        assert_eq!(
            params(1000, 10, WindowKind::Hann).validate(),
            Err(StftError::BadFftSize(1000))
        );
        assert!(params(8, 8, WindowKind::Hann).validate().is_err());
        assert!(params(1 << 17, 8, WindowKind::Hann).validate().is_err());
        assert_eq!(
            params(1024, 0, WindowKind::Hann).validate(),
            Err(StftError::BadHop)
        );
        assert!(Stft::new(params(1000, 1, WindowKind::Hann), SignalKind::Real).is_err());
    }

    #[test]
    fn column_count_formula() {
        let p = params(1024, 256, WindowKind::Hann);
        assert_eq!(p.n_columns(0), 0);
        assert_eq!(p.n_columns(1), 1);
        assert_eq!(p.n_columns(1024), 1);
        assert_eq!(p.n_columns(1025), 2); // partial last column
        assert_eq!(p.n_columns(1024 + 256), 2);
        assert_eq!(p.n_columns(1024 + 257), 3);
        let p = params(1024, 1024, WindowKind::Hann);
        assert_eq!(p.n_columns(48000 * 600), 28125);
        // Every sample is covered by some column, and the last column starts inside the signal.
        for len in [1usize, 100, 1024, 1025, 5000, 9999] {
            for hop in [1usize, 7, 256, 1024, 3000] {
                let p = params(1024, hop, WindowKind::Hann);
                let n = p.n_columns(len);
                if hop <= 1024 {
                    assert!(p.column_start(n - 1) + 1024 >= len, "len {len} hop {hop}");
                }
                assert!(p.column_start(n - 1) < len, "len {len} hop {hop}");
                assert!(
                    n == 1 || p.column_start(n - 2) + 1024 < len,
                    "len {len} hop {hop}"
                );
            }
        }
    }

    /// Level of a full-scale tone exactly on bin `k`.
    fn real_tone_level(window: WindowKind, n: usize, k: f64) -> (usize, f32) {
        let sr = 8000.0;
        let f = k * sr / n as f64;
        let x = sa_gen::tone(sr, n * 4, f, 1.0, 0.3);
        let stft = Stft::new(params(n, n, window), SignalKind::Real).unwrap();
        let s = stft.compute_all(&x, 1);
        let col = s.column(1);
        let b = argmax(col);
        (b, col[b])
    }

    #[test]
    fn real_sine_lands_in_bin_at_0_dbfs() {
        for window in [
            WindowKind::Hann,
            WindowKind::default(),
            WindowKind::FlatTop,
            WindowKind::Hamming,
            WindowKind::Blackman,
            WindowKind::BlackmanHarris,
            WindowKind::Rectangular,
        ] {
            let (b, level) = real_tone_level(window, 1024, 100.0);
            assert_eq!(b, 100, "{window:?}");
            assert!(level.abs() < 0.01, "{window:?}: {level} dB");
        }
        // Flat-top: within 0.05 dB even half way between bins.
        let (b, level) = real_tone_level(WindowKind::FlatTop, 1024, 100.5);
        assert!(b == 100 || b == 101);
        assert!(level.abs() < 0.05, "flat-top off-bin {level} dB");
        // Hann / Kaiser: within the classic scalloping loss (≤ 1.5 dB) half way between bins.
        for window in [WindowKind::Hann, WindowKind::default()] {
            let (_, level) = real_tone_level(window, 1024, 100.5);
            assert!(level < 0.0 && level > -1.6, "{window:?} off-bin {level} dB");
        }
        // Amplitude 0.1 → −20 dBFS.
        let sr = 8000.0;
        let x = sa_gen::tone(sr, 4096, 1000.0, 0.1, 0.0);
        let stft = Stft::new(params(1024, 1024, WindowKind::Hann), SignalKind::Real).unwrap();
        let s = stft.compute_all(&x, 1);
        assert!((s.column(1)[128] + 20.0).abs() < 0.01);
        assert!((s.peaks[1] + 20.0).abs() < 0.01);
    }

    #[test]
    fn complex_tone_positive_and_negative() {
        let sr = 8000.0;
        let n = 256;
        let stft = Stft::new(params(n, n, WindowKind::Hann), SignalKind::Complex).unwrap();
        assert_eq!(stft.n_bins(), 256);
        for f in [-1000.0, 1000.0, -3000.0, 0.0] {
            let x = sa_gen::complex_tone(sr, n * 3, f, 1.0);
            let s = stft.compute_all(&x, 1);
            let b = argmax(s.column(1));
            assert!(
                (stft.params().bin_freq(SignalKind::Complex, sr, b) - f).abs() < 1e-9,
                "f {f}: bin {b}"
            );
            assert!(s.column(1)[b].abs() < 0.01, "f {f}: {} dB", s.column(1)[b]);
            let back = stft.params().freq_to_bin(SignalKind::Complex, sr, f);
            assert!((back - b as f64).abs() < 1e-9);
        }
        // −sr/2 is bin 0.
        assert_eq!(
            stft.params().bin_freq(SignalKind::Complex, sr, 0),
            -sr / 2.0
        );
    }

    #[test]
    fn noise_floor_sanity() {
        // White noise of variance σ²: E|X_k|² = σ²·Σw², and with the tone reference
        // (Σw/2)² the mean bin level is 4σ²·Σw²/(Σw)² = 4σ²·ENBW/N.
        let n = 1024;
        let sigma = 0.1;
        let x = sa_gen::white_noise(n * 200, sigma, false, 7);
        for window in [
            WindowKind::Hann,
            WindowKind::default(),
            WindowKind::Rectangular,
        ] {
            let stft = Stft::new(params(n, n, window), SignalKind::Real).unwrap();
            let s = stft.compute_all(&x, 1);
            let mut acc = 0.0f64;
            let mut cnt = 0usize;
            for c in 0..s.cols {
                for &v in &s.column(c)[1..s.bins - 1] {
                    acc += 10f64.powf(f64::from(v) / 10.0);
                    cnt += 1;
                }
            }
            let mean_db = 10.0 * (acc / cnt as f64).log10();
            let expect = 10.0 * (4.0 * sigma * sigma * stft.window().enbw_bins / n as f64).log10();
            assert!(
                (mean_db - expect).abs() < 0.3,
                "{window:?}: {mean_db} vs {expect}"
            );
        }
    }

    #[test]
    fn short_signal_and_partial_column_are_zero_padded() {
        let sr = 8000.0;
        // 300 samples < N: one column, tone still found (lower level due to zero padding).
        let x = sa_gen::tone(sr, 300, 1000.0, 1.0, 0.0);
        let stft = Stft::new(params(1024, 512, WindowKind::Rectangular), SignalKind::Real).unwrap();
        let s = stft.compute_all(&x, 1);
        assert_eq!(s.cols, 1);
        assert_eq!(argmax(s.column(0)), 128);
        let expect = 20.0 * (300.0f64 / 1024.0).log10();
        assert!((f64::from(s.column(0)[128]) - expect).abs() < 0.1);
        // Last partial column of a longer signal.
        let x = sa_gen::tone(sr, 1024 + 100, 1000.0, 1.0, 0.0);
        let s = stft.compute_all(&x, 1);
        assert_eq!(s.cols, 2);
        assert!(s.peaks[1] < s.peaks[0]);
        // Empty signal: nothing.
        let e: Samples = Vec::<f32>::new().into();
        assert_eq!(stft.compute_all(&e, 1).cols, 0);
        // Silence reads the floor.
        let z: Samples = vec![0.0f32; 2048].into();
        let s = stft.compute_all(&z, 1);
        assert!(s.data.iter().all(|&v| v == FLOOR_DB));
    }

    #[test]
    fn pooling_keeps_short_bursts() {
        // A 1-column burst in 64 columns of silence survives 16x max pooling.
        let sr = 8000.0;
        let n = 256;
        let mut v = vec![0.0f32; n * 64];
        let burst = sa_gen::tone(sr, n, 2000.0, 1.0, 0.0);
        v[n * 37..n * 38].copy_from_slice(burst.as_real().unwrap());
        let x: Samples = v.into();
        let stft = Stft::new(params(n, n, WindowKind::Hann), SignalKind::Real).unwrap();
        let full = stft.compute_all(&x, 1);
        let pooled = stft.compute_all(&x, 16);
        assert_eq!(pooled.cols, 4);
        assert!((pooled.peaks[2] - full.peaks[37]).abs() < 1e-6);
        assert_eq!(pooled.column(2), full.column(37));
        assert_eq!(pooled.peaks[0], FLOOR_DB);
        // Partial output window: first_col offset and columns past the end.
        let mut out = vec![0.0; 3 * stft.n_bins()];
        let mut peaks = vec![0.0; 3];
        stft.compute_pooled(&x, 36, 1, &mut out, &mut peaks, &|| false)
            .unwrap();
        assert_eq!(&out[stft.n_bins()..2 * stft.n_bins()], full.column(37));
        stft.compute_pooled(&x, 63, 1, &mut out, &mut peaks, &|| false)
            .unwrap();
        assert_eq!(peaks[1], FLOOR_DB);
        assert_eq!(
            stft.compute_pooled(&x, 0, 1, &mut out, &mut peaks, &|| true),
            Err(Cancelled)
        );
    }

    #[test]
    fn dc_and_nyquist_read_their_amplitude() {
        let n = 256;
        let dc: Samples = vec![0.5f32; n * 2].into();
        let stft = Stft::new(params(n, n, WindowKind::Hann), SignalKind::Real).unwrap();
        let s = stft.compute_all(&dc, 1);
        assert!((s.column(0)[0] - 20.0 * 0.5f32.log10()).abs() < 0.01);
        // The symmetric Hann leaks DC into bin 1 at about the corrected DC level.
        let d = s.peaks[0] - s.column(0)[0];
        assert!((0.0..0.2).contains(&d), "{d}");
        let ny: Samples = (0..n * 2)
            .map(|i| if i % 2 == 0 { 0.25f32 } else { -0.25 })
            .collect::<Vec<f32>>()
            .into();
        let s = stft.compute_all(&ny, 1);
        assert!((s.column(0)[n / 2] - 20.0 * 0.25f32.log10()).abs() < 0.01);
    }

    #[test]
    fn region_pools_bins_and_matches_full() {
        let sr = 8000.0;
        let x = sa_gen::add_awgn(&sa_gen::tone(sr, 8192, 1234.0, 0.5, 0.0), 10.0, 3);
        let stft = Stft::new(params(256, 64, WindowKind::Hann), SignalKind::Real).unwrap();
        let full = stft.compute_all(&x, 4);
        assert_eq!(stft.pooled_bins(4), 33);
        let range = 5..20;
        let cols = full.cols;
        let mut out = vec![0.0; cols * range.len()];
        let mut peaks = vec![0.0; cols];
        stft.compute_region(&x, 0, 4, 4, range.clone(), &mut out, &mut peaks, &|| false)
            .unwrap();
        for c in 0..cols {
            assert_eq!(peaks[c], full.peaks[c]);
            for (i, j) in range.clone().enumerate() {
                let want = full.column(c)[j * 4..(j * 4 + 4).min(129)]
                    .iter()
                    .copied()
                    .fold(f32::NEG_INFINITY, f32::max);
                assert_eq!(out[c * range.len() + i], want);
            }
        }
        // Last partial group of bins (bin 128 alone).
        let mut out = vec![0.0; cols];
        stft.compute_region(&x, 0, 4, 4, 32..33, &mut out, &mut peaks, &|| false)
            .unwrap();
        assert_eq!(out[0], full.column(0)[128]);
    }

    #[test]
    fn cancel_is_polled_inside_a_pooled_column() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let x = sa_gen::white_noise(256 * 1024, 0.1, false, 1);
        let stft = Stft::new(params(256, 256, WindowKind::Hann), SignalKind::Real).unwrap();
        let calls = AtomicUsize::new(0);
        let mut out = vec![0.0; stft.n_bins()];
        let mut peaks = vec![0.0; 1];
        // One output column pooling 1024 STFT columns: cancel is seen after the first check
        // inside the column, not only at its start.
        let r = stft.compute_pooled(&x, 0, 1024, &mut out, &mut peaks, &|| {
            calls.fetch_add(1, Ordering::Relaxed) >= 1
        });
        assert_eq!(r, Err(Cancelled));
        assert_eq!(calls.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn overlap_matches_hop() {
        let sr = 8000.0;
        let x = sa_gen::tone(sr, 4096, 500.0, 1.0, 0.0);
        let stft = Stft::new(params(1024, 256, WindowKind::Hann), SignalKind::Real).unwrap();
        let s = stft.compute_all(&x, 1);
        assert_eq!(s.cols, 1 + (4096 - 1024) / 256);
        for c in 0..s.cols {
            assert_eq!(argmax(s.column(c)), 64);
        }
    }

    fn avg_params(n: usize, hop: usize, window: WindowKind, avg: usize) -> StftParams {
        StftParams {
            avg,
            ..params(n, hop, window)
        }
    }

    /// Avg 1 is the plain STFT bit for bit: a reference written out here (window, real FFT,
    /// `10·log10 + offset`, DC/Nyquist correction) gives the same bits.
    #[test]
    fn avg1_is_the_plain_stft_bit_for_bit() {
        let n = 256;
        let x = sa_gen::add_awgn(&sa_gen::tone(8000.0, n * 9 + 77, 1234.5, 0.4, 0.1), 5.0, 11);
        let stft = Stft::new(params(n, 96, WindowKind::default()), SignalKind::Real).unwrap();
        let s = stft.compute_all(&x, 1);
        let v = x.as_real().unwrap();
        let win = Window::new_symmetric(WindowKind::default(), n).coeffs_f32();
        let offset =
            (-20.0 * (Window::new_symmetric(WindowKind::default(), n).sum() / 2.0).log10()) as f32;
        let plan = RealFftPlanner::<f32>::new().plan_fft_forward(n);
        for c in 0..s.cols {
            let mut buf = vec![0.0f32; n];
            for i in 0..n {
                if let Some(&xv) = v.get(c * 96 + i) {
                    buf[i] = xv * win[i];
                }
            }
            let mut spec = plan.make_output_vec();
            plan.process(&mut buf, &mut spec).unwrap();
            let mut want: Vec<f32> = spec
                .iter()
                .map(|z| {
                    let p = z.norm_sqr();
                    if p > 0.0 {
                        (10.0 * p.log10() + offset).max(FLOOR_DB)
                    } else {
                        FLOOR_DB
                    }
                })
                .collect();
            for k in [0, n / 2] {
                if want[k] > FLOOR_DB {
                    want[k] = (want[k] - DC_NYQUIST_DB).max(FLOOR_DB);
                }
            }
            let got = s.column(c);
            for k in 0..want.len() {
                assert_eq!(got[k].to_bits(), want[k].to_bits(), "col {c} bin {k}");
            }
        }
    }

    #[test]
    fn avg_validation_and_span() {
        assert_eq!(
            avg_params(1024, 256, WindowKind::Hann, 0).validate(),
            Err(StftError::BadAvg(0))
        );
        assert_eq!(
            avg_params(1024, 256, WindowKind::Hann, 9).validate(),
            Err(StftError::BadAvg(9))
        );
        for k in AVG_CHOICES {
            assert!(
                avg_params(1024, 256, WindowKind::Hann, k)
                    .validate()
                    .is_ok()
            );
        }
        assert_eq!(
            avg_params(1024, 256, WindowKind::Hann, 1).column_span(),
            1024
        );
        assert_eq!(
            avg_params(1024, 256, WindowKind::Hann, 4).column_span(),
            2560
        );
        assert_eq!(
            avg_params(1024, 256, WindowKind::Hann, 8).column_span(),
            4608
        );
        // Blocks are centred on the plain column's window centre.
        let p = avg_params(1024, 256, WindowKind::Hann, 4);
        let c = 10;
        let first = p.block_start(c, 0);
        let last = p.block_start(c, 3) + 1024;
        assert_eq!(first + last, 2 * (c as i64 * 256 + 512));
        // Old data without the field reads Avg 1.
        let old: StftParams =
            serde_json::from_str(r#"{"fft_size":512,"hop":128,"window":"Hann"}"#).unwrap();
        assert_eq!(old.avg, 1);
    }

    /// Welch: a steady tone keeps its level, a single block equals the plain column when only
    /// one whole block fits, and a mean of K identical blocks of a periodic signal equals one.
    #[test]
    fn welch_keeps_tone_level_and_handles_edges() {
        let sr = 8000.0;
        let n = 256;
        let x = sa_gen::tone(sr, n * 40, 100.0 * sr / n as f64 * 0.25, 1.0, 0.3);
        let plain = Stft::new(params(n, 64, WindowKind::Hann), SignalKind::Real)
            .unwrap()
            .compute_all(&x, 1);
        for k in [2usize, 4, 8] {
            let st = Stft::new(avg_params(n, 64, WindowKind::Hann, k), SignalKind::Real).unwrap();
            let s = st.compute_all(&x, 1);
            assert_eq!(s.cols, plain.cols);
            let mid = s.cols / 2;
            assert_eq!(argmax(s.column(mid)), 25);
            assert!(
                (s.column(mid)[25] - plain.column(mid)[25]).abs() < 0.02,
                "K {k}: {} vs {}",
                s.column(mid)[25],
                plain.column(mid)[25]
            );
            // Every column has some value (edges: fewer blocks or the plain column).
            assert!(s.peaks.iter().all(|&p| p > -10.0), "K {k}");
        }
        // A signal shorter than N: one column of zero-padded blocks, the tone in its bin.
        let short = sa_gen::tone(sr, 200, 1000.0, 1.0, 0.0);
        let b = Stft::new(avg_params(n, 64, WindowKind::Hann, 4), SignalKind::Real)
            .unwrap()
            .compute_all(&short, 1);
        assert_eq!(b.cols, 1);
        assert_eq!(argmax(b.column(0)), 32);
        // Complex signals: the tone at its fftshifted bin, the same level.
        let z = sa_gen::complex_tone(sr, n * 20, -1000.0, 1.0);
        let s = Stft::new(avg_params(n, n, WindowKind::Hann, 4), SignalKind::Complex)
            .unwrap()
            .compute_all(&z, 1);
        let b = argmax(s.column(10));
        assert_eq!(b, n / 2 - 32);
        assert!(s.column(10)[b].abs() < 0.01);
    }

    /// Welch reduces the speckle of a noise floor (std of the dB values) by about √K.
    #[test]
    fn welch_reduces_the_noise_speckle() {
        let n = 512;
        let x = sa_gen::white_noise(n * 400, 0.1, false, 5);
        let std_db = |k: usize| {
            let s = Stft::new(avg_params(n, n, WindowKind::Hann, k), SignalKind::Real)
                .unwrap()
                .compute_all(&x, 1);
            let vals: Vec<f64> = (8..s.cols - 8)
                .flat_map(|c| s.column(c)[1..s.bins - 1].to_vec())
                .map(f64::from)
                .collect();
            let m = vals.iter().sum::<f64>() / vals.len() as f64;
            (vals.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / vals.len() as f64).sqrt()
        };
        let s1 = std_db(1);
        assert!((5.0..6.2).contains(&s1), "K 1: {s1}");
        let mut prev = s1;
        for k in [2usize, 4, 8] {
            let sk = std_db(k);
            // Overlapping Hann blocks are slightly correlated: within 1.35× of σ/√K.
            assert!(sk < prev, "K {k}: {sk} ≥ {prev}");
            assert!(sk < 1.35 * s1 / (k as f64).sqrt(), "K {k}: {sk} vs {s1}");
            assert!(sk > 0.8 * s1 / (k as f64).sqrt(), "K {k}: {sk} vs {s1}");
            prev = sk;
        }
    }

    /// Every sample is in some block: a burst in the first or last N/8 samples (outside every
    /// whole block when Shear is a multiple of N/2) shows in the edge column at every Avg.
    #[test]
    fn welch_edge_bursts_are_visible() {
        let sr = 8000.0;
        let n = 256;
        let len = n * 16;
        let tone = sa_gen::tone(sr, n / 8, 2000.0, 1.0, 0.0);
        for at_end in [false, true] {
            let mut v = vec![0.0f32; len];
            let o = if at_end { len - n / 8 } else { 0 };
            v[o..o + n / 8].copy_from_slice(tone.as_real().unwrap());
            let x: Samples = v.into();
            for hop in [n / 2, n] {
                for k in [2usize, 4, 8] {
                    let s = Stft::new(avg_params(n, hop, WindowKind::Hann, k), SignalKind::Real)
                        .unwrap()
                        .compute_all(&x, 1);
                    let c = if at_end { s.cols - 1 } else { 0 };
                    let col = s.column(c);
                    assert_eq!(argmax(col), 64, "end {at_end} hop {hop} K {k}");
                    assert!(col[64] > -40.0, "end {at_end} hop {hop} K {k}: {}", col[64]);
                }
            }
        }
    }
}
