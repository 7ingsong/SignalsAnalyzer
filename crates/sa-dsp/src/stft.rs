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
//! * With [`StftParams::hres`] each displayed column — after the time max-pooling, before the
//!   frequency pooling — goes through [`crate::hres::hres_column`] (HRes) with its time
//!   context; the peak is taken after it (unchanged for lines, which HRes keeps).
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
/// HRes time context: STFT columns taken on each side of an output column, each a window
/// length `⌈N/hop⌉` hops further (independent noise) — see [`crate::hres`].
const HRES_CONTEXT: usize = 4;
/// The pool-1 HRes power cache is used only when its span of STFT columns is at most this
/// many times the tile's own columns (bounded memory; see `compute_region_ext`).
const HRES_CACHE_SPAN: usize = 2;
/// Columns between cancellation checks inside one pooled output column.
const CANCEL_EVERY: usize = 64;

/// STFT parameters (the sonogram's SizeFFT / Shear / WinF).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StftParams {
    /// FFT size N: a power of two in `MIN_FFT_SIZE..=MAX_FFT_SIZE` (default 1024).
    pub fft_size: usize,
    /// Step between columns in samples ("Shear"), ≥ 1. `hop = fft_size` means no overlap.
    pub hop: usize,
    /// Window function.
    pub window: WindowKind,
    /// HRes (SA 6.1.2.0): every column goes through [`crate::hres::hres_column`] before any
    /// pooling. Off by default (resource-heavy).
    #[serde(default)]
    pub hres: bool,
}

impl Default for StftParams {
    fn default() -> Self {
        StftParams {
            fft_size: 1024,
            hop: 1024,
            window: WindowKind::default(),
            hres: false,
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
}

impl std::fmt::Display for StftError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StftError::BadFftSize(n) => write!(
                f,
                "SizeFFT must be a power of two between {MIN_FFT_SIZE} and {MAX_FFT_SIZE}, got {n}"
            ),
            StftError::BadHop => f.write_str("Shear must be at least 1 sample"),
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
        Ok(())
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
    hres: crate::hres::HresScratch,
    /// HRes time context: power sum of the columns around an output column.
    ctx: Vec<f64>,
    /// HRes: linear power (`|X|²`, DC/Nyquist corrected) of the last column of
    /// [`Stft::column_into`], for the time context without a `powf` per bin.
    pow: Vec<f32>,
    ctx_db: Vec<f32>,
    med: Vec<f32>,
    /// HRes: the displayed (frequency-pooled) column and its context.
    disp: Vec<f32>,
    disp_ctx: Vec<f32>,
}

/// `out` = `v` max-pooled in groups of `bin_pool` (the last group may be partial).
fn pool_bins_max(v: &[f32], bin_pool: usize, out: &mut Vec<f32>) {
    out.clear();
    if bin_pool <= 1 {
        out.extend_from_slice(v);
    } else {
        out.extend(
            v.chunks(bin_pool)
                .map(|g| g.iter().copied().fold(f32::NEG_INFINITY, f32::max)),
        );
    }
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
    /// HRes: per-column median before and after HRes (`[plain, HRes]`, dB) — the automatic
    /// display level's correction; empty without HRes.
    pub medians: Vec<[f32; 2]>,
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
        let window = Window::new(params.window, n);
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
            hres: crate::hres::HresScratch::default(),
            ctx: Vec::new(),
            pow: Vec::new(),
            ctx_db: Vec::new(),
            med: Vec::new(),
            disp: Vec::new(),
            disp_ctx: Vec::new(),
        }
    }

    /// Compute column `c` of `samples` into `out` (`n_bins` values) and return its peak.
    ///
    /// # Panics
    /// If `samples` is not of the kind this engine was planned for, or `out` is too short.
    fn column_into(&self, w: &mut Worker, samples: &Samples, c: usize, out: &mut [f32]) -> f32 {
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
                if self.params.hres {
                    // HRes: the dB column is derived from the linear power (DC / Nyquist
                    // ×¼ = −6.02 dB), exactly as the cached path of `compute_region_ext`
                    // does, so both paths are bit-identical.
                    w.pow.clear();
                    w.pow.extend(w.spec.iter().map(|s| s.norm_sqr()));
                    for k in [0, n / 2] {
                        w.pow[k] *= 0.25;
                    }
                    for (o, &q) in out.iter_mut().zip(&w.pow) {
                        *o = self.to_db(q);
                    }
                } else {
                    for (o, s) in out.iter_mut().zip(&w.spec) {
                        *o = self.to_db(s.norm_sqr());
                    }
                    // DC and Nyquist have no mirror image: a DC of amplitude A reads
                    // 20·log10(A).
                    for k in [0, n / 2] {
                        if out[k] > FLOOR_DB {
                            out[k] = (out[k] - DC_NYQUIST_DB).max(FLOOR_DB);
                        }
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
                if self.params.hres {
                    w.pow.clear();
                    w.pow
                        .extend((0..n).map(|k| w.spec[(k + half) % n].norm_sqr()));
                    for (o, &q) in out.iter_mut().zip(&w.pow) {
                        *o = self.to_db(q);
                    }
                } else {
                    for (k, o) in out.iter_mut().enumerate().take(n) {
                        *o = self.to_db(w.spec[(k + half) % n].norm_sqr());
                    }
                }
                out.iter()
                    .take(n)
                    .copied()
                    .fold(f32::NEG_INFINITY, f32::max)
            }
            _ => panic!("Stft planned for {:?} got other samples", self.kind),
        }
    }

    /// HRes output of one displayed column: the max-pooled dB column `acc` (all bins) and its
    /// time context (power sum of `count` columns) are frequency-pooled, HRes is applied, the
    /// band is written to `o`, the peak to `p` and the band's medians before / after to `dr`.
    #[allow(clippy::too_many_arguments)]
    fn hres_output(
        &self,
        w: &mut Worker,
        acc: &[f32],
        ctx: &[f64],
        count: f64,
        bin_pool: usize,
        bin_range: &std::ops::Range<usize>,
        o: &mut [f32],
        p: &mut f32,
        dr: &mut [f32; 2],
    ) {
        let mut ctx_db = std::mem::take(&mut w.ctx_db);
        ctx_db.clear();
        let off = f64::from(self.offset_db);
        ctx_db.extend(ctx.iter().map(|&s| {
            if s > 0.0 {
                ((10.0 * (s / count).log10() + off) as f32).max(FLOOR_DB)
            } else {
                FLOOR_DB
            }
        }));
        // The displayed column: frequency max-pooling first, then HRes (after HRes the
        // pooling would pick the surviving noise peaks).
        let mut disp = std::mem::take(&mut w.disp);
        let mut disp_ctx = std::mem::take(&mut w.disp_ctx);
        pool_bins_max(acc, bin_pool, &mut disp);
        pool_bins_max(&ctx_db, bin_pool, &mut disp_ctx);
        // Medians over the band computed (the tile's band: what the automatic level looks
        // at), before and after HRes.
        let mut med = std::mem::take(&mut w.med);
        let before = crate::hres::median_above(&disp[bin_range.clone()], FLOOR_DB, &mut med);
        crate::hres::hres_column(&mut disp, Some(&disp_ctx), FLOOR_DB, &mut w.hres);
        let after = crate::hres::median_above(&disp[bin_range.clone()], FLOOR_DB, &mut med);
        *dr = [before, after];
        *p = disp.iter().copied().fold(FLOOR_DB, f32::max);
        o.copy_from_slice(&disp[bin_range.clone()]);
        w.ctx_db = ctx_db;
        w.med = med;
        w.disp = disp;
        w.disp_ctx = disp_ctx;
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
        self.compute_region_ext(
            samples, first_col, pool, bin_pool, bin_range, out, peaks, None, cancel,
        )
    }

    /// [`Stft::compute_region`] that also returns, with HRes, each output column's median over
    /// `bin_range` before and after HRes (`[plain, HRes]`, dB) in `medians` (`peaks.len()`
    /// pairs; [`FLOOR_DB`] without HRes) — the automatic level's correction. HRes is applied to the displayed column — after the max-pooling of
    /// `pool` STFT columns and of `bin_pool` bins — with the power mean of the group's STFT
    /// columns and of [`HRES_CONTEXT`] columns on each side spaced by `m = ⌈N/hop⌉` hops
    /// (independent noise) as its time context (see [`crate::hres`]).
    #[allow(clippy::too_many_arguments)]
    pub fn compute_region_ext(
        &self,
        samples: &Samples,
        first_col: usize,
        pool: usize,
        bin_pool: usize,
        bin_range: std::ops::Range<usize>,
        out: &mut [f32],
        peaks: &mut [f32],
        medians: Option<&mut [[f32; 2]]>,
        cancel: &(dyn Fn() -> bool + Sync),
    ) -> Result<(), Cancelled> {
        let mut own_medians;
        let drops: &mut [[f32; 2]] = match medians {
            Some(d) => {
                assert_eq!(d.len(), peaks.len(), "medians/peaks size mismatch");
                d
            }
            None => {
                own_medians = vec![[0.0f32; 2]; peaks.len()];
                &mut own_medians
            }
        };
        let hres = self.params.hres;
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
        // HRes at pool 1: every context column is also a neighbour's own column — compute the
        // power spectrum of each STFT column the tile needs once ([first − K·m, last + K·m]).
        let m = self.params.fft_size.div_ceil(self.params.hop.max(1)).max(1);
        let n_bins = self.n_bins();
        let lo = first_col.saturating_sub(HRES_CONTEXT * m).min(total);
        let hi = (first_col + peaks.len() + HRES_CONTEXT * m).min(total);
        // Only when the span is at most twice the tile's own columns (small hops, i.e. large m,
        // would need (cols + 2·K·m)·bins values — gigabytes at N = 65536 with Shear 16): then
        // the direct path computes the context columns per output column, without the cache.
        let cache: Option<(usize, usize, Vec<f32>)> =
            if hres && pool == 1 && total > 0 && hi - lo <= HRES_CACHE_SPAN * peaks.len().max(1) {
                let mut pw = vec![0.0f32; (hi - lo) * n_bins];
                pw.par_chunks_mut(n_bins).enumerate().try_for_each_init(
                    || (self.worker(), vec![0.0f32; n_bins]),
                    |(w, tmp), (i, dst)| {
                        if i % CANCEL_EVERY == 0 && cancel() {
                            return Err(Cancelled);
                        }
                        self.column_into(w, samples, lo + i, tmp);
                        dst.copy_from_slice(&w.pow);
                        Ok(())
                    },
                )?;
                Some((lo, hi, pw))
            } else {
                None
            };
        out.par_chunks_mut(nb)
            .zip(peaks.par_iter_mut())
            .zip(drops.par_iter_mut())
            .enumerate()
            .try_for_each_init(
                || self.worker(),
                |w, (j, ((o, p), dr))| {
                    if cancel() {
                        return Err(Cancelled);
                    }
                    *dr = [FLOOR_DB; 2];
                    let c0 = first_col + j * pool;
                    let c1 = (c0 + pool).min(total);
                    if c0 >= c1 {
                        o.fill(FLOOR_DB);
                        *p = FLOOR_DB;
                        return Ok(());
                    }
                    let mut col = std::mem::take(&mut w.col);
                    let mut acc = std::mem::take(&mut w.acc);
                    let mut ctx = std::mem::take(&mut w.ctx);
                    if let Some((lo, hi, pw)) = &cache {
                        // Pool 1 from the cached power spectra: the column and its context.
                        let row = |c: usize| &pw[(c - lo) * n_bins..(c - lo + 1) * n_bins];
                        for (a, &q) in acc.iter_mut().zip(row(c0)) {
                            *a = self.to_db(q);
                        }
                        *p = acc.iter().copied().fold(FLOOR_DB, f32::max);
                        ctx.clear();
                        ctx.extend(row(c0).iter().map(|&q| f64::from(q)));
                        let mut count = 1.0;
                        for i in 1..=HRES_CONTEXT {
                            let after = c0 + i * m;
                            for c in [c0.checked_sub(i * m), Some(after)].into_iter().flatten() {
                                if c >= *lo && c < *hi {
                                    for (a, &q) in ctx.iter_mut().zip(row(c)) {
                                        *a += f64::from(q);
                                    }
                                    count += 1.0;
                                }
                            }
                        }
                        self.hres_output(w, &acc, &ctx, count, bin_pool, &bin_range, o, p, dr);
                        w.ctx = ctx;
                        w.col = col;
                        w.acc = acc;
                        return Ok(());
                    }
                    // With HRes the whole column is pooled (HRes works on the full column).
                    let pool_bins = if hres { 0..self.n_bins() } else { src.clone() };
                    let add_ctx = |ctx: &mut Vec<f64>, v: &[f32]| {
                        for (a, &b) in ctx.iter_mut().zip(v) {
                            *a += f64::from(b);
                        }
                    };
                    *p = self.column_into(w, samples, c0, &mut acc);
                    if hres {
                        ctx.clear();
                        ctx.resize(self.n_bins(), 0.0);
                        add_ctx(&mut ctx, &w.pow);
                    }
                    for c in c0 + 1..c1 {
                        if (c - c0) % CANCEL_EVERY == 0 && cancel() {
                            w.col = col;
                            w.acc = acc;
                            w.ctx = ctx;
                            return Err(Cancelled);
                        }
                        let pk = self.column_into(w, samples, c, &mut col);
                        for (a, &b) in acc[pool_bins.clone()]
                            .iter_mut()
                            .zip(&col[pool_bins.clone()])
                        {
                            *a = a.max(b);
                        }
                        if hres {
                            add_ctx(&mut ctx, &w.pow);
                        }
                        *p = p.max(pk);
                    }
                    if hres {
                        // Time context: HRES_CONTEXT STFT columns before the group and after it,
                        // spaced by a window length `m` (rounded up to whole hops): independent
                        // noise.
                        let mut count = (c1 - c0) as f64;
                        let around = (1..=HRES_CONTEXT).flat_map(|i| {
                            let after = c1 - 1 + i * m;
                            [c0.checked_sub(i * m), (after < total).then_some(after)]
                        });
                        for c in around.flatten() {
                            self.column_into(w, samples, c, &mut col);
                            add_ctx(&mut ctx, &w.pow);
                            count += 1.0;
                        }
                        self.hres_output(w, &acc, &ctx, count, bin_pool, &bin_range, o, p, dr);
                    } else if bin_pool == 1 {
                        o.copy_from_slice(&acc[src.clone()]);
                    } else {
                        for (oj, g) in o.iter_mut().zip(acc[src.clone()].chunks(bin_pool)) {
                            *oj = g.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        }
                    }
                    w.ctx = ctx;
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
        let mut drops = vec![[0.0; 2]; cols];
        self.compute_region_ext(
            samples,
            0,
            pool,
            1,
            0..bins,
            &mut data,
            &mut peaks,
            Some(&mut drops),
            &|| false,
        )
        .expect("not cancelled");
        Spectrogram {
            bins,
            cols,
            data,
            peaks,
            medians: if self.params.hres { drops } else { Vec::new() },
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
            hres: false,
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
        assert!((s.peaks[0] - s.column(0)[0]).abs() < 1e-6);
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
}
