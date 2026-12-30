//! Tiled, level-of-detail sonogram model (ARCHITECTURE §3.2; S-1..S-7).
//!
//! The sonogram is cut into a 2-D grid of tiles:
//!
//! * **Time LOD** `level = L`: every output column is the bin-wise maximum of `2^L` STFT
//!   columns; a tile holds `tile_cols` output columns, i.e. covers `tile_cols · 2^L` STFT
//!   columns. Short bursts stay visible when zoomed out.
//! * **Frequency LOD** `blevel = B`: every output bin is the maximum of `2^B` adjacent bins
//!   (chosen so that roughly one output bin falls on one screen pixel); narrow CW lines stay
//!   visible at SizeFFT 64k. `B = 0` keeps full resolution (zoomed-in views, cursor readout).
//! * **Bands**: when there are more than [`SINGLE_BAND_MAX`] output bins they are split into
//!   bands of [`BAND_BINS`], so only the visible part of the spectrum is computed and stored.
//!
//! Together these bound the visible set by roughly `(2·width/tile_cols + 3) × (2·height/BAND + 2)`
//! tiles of at most `tile_cols × SINGLE_BAND_MAX` values, whatever SizeFFT or the zoom.
//!
//! Tiles are computed lazily for the visible region only, on a dedicated background worker
//! thread (parallel over columns on the rayon pool; the bands of one time tile are computed in
//! one pass) and cached in an LRU cache with a memory cap. Tiles used by the latest view are
//! never evicted; fallback tiles shown in place of missing ones are protected only until all
//! the slots they cover have their exact tile. Prefetch is budgeted against the protected set
//! (old, evictable tiles make room for it) and skipped when the protected set plus the missing
//! and prefetched tiles would exceed the cap, so the cache cannot thrash. The cache can exceed
//! the cap only by the protected set of one view (visible tiles + up to 256 needed fallbacks).
//! The UI thread only looks up cached tiles ([`SonogramModel::tiles_for_view_2d`]) and never
//! waits for computation; dropping the model never joins the worker.
//!
//! Changing SizeFFT / Shear / WinF / Avg ([`SonogramModel::set_params`]) starts a new
//! *generation*:
//! in-flight work for the old generation is cancelled, and old tiles stay in the cache and are
//! returned as fallbacks so the old image stays visible until the new tiles are ready. Image,
//! ALC, the level scale (SA / PSD, S-10) and palette are display-only parameters and never
//! touch this model. With Avg K > 1 (Welch, S-10) a column reads the samples of its K blocks
//! around it; tiles are computed from the whole signal, so a tile edge needs nothing extra.
//!
//! Time mapping: STFT column `c` (window over samples `[c·hop, c·hop + N)`) is displayed
//! centred on its window, spanning samples `[c·hop + (N − hop)/2, (c + 1)·hop + (N − hop)/2)`.
//! The display is clipped to the file, `[0, len/sr]`, so the no-data background (S-7) starts
//! right at the end of the file.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use sa_core::{Samples, SignalKind};
use sa_dsp::{Stft, StftError, StftParams};

/// Default memory cap of the tile cache (per model).
pub const DEFAULT_CACHE_BYTES: usize = 384 << 20;
/// Output columns per tile.
const TILE_COLS: usize = 512;
/// The coarsest time LOD level has at most this many output columns for the whole signal.
const MAX_TOP_COLS: usize = 64;
/// The coarsest frequency LOD level keeps at least this many output bins.
const MIN_TOP_BINS: usize = 64;
/// Up to this many output bins are kept in a single band.
pub const SINGLE_BAND_MAX: usize = 4096;
/// Output bins per band when the spectrum is split.
pub const BAND_BINS: usize = 2048;
/// Columns of the neighbouring tiles kept on each side of a tile ([`Tile::apron`]): the
/// bicubic display needs 2.
pub const TILE_APRON: usize = 2;
/// Upper bound on fallback tiles returned for one view.
const MAX_FALLBACK: usize = 256;

/// Identifies one tile: parameter generation, LOD levels and position in the grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TileKey {
    /// Parameter generation (incremented by every SizeFFT/Shear/WinF change).
    pub generation: u64,
    /// Time LOD level: each output column max-pools `2^level` STFT columns.
    pub level: u8,
    /// Frequency LOD level: each output bin max-pools `2^blevel` bins.
    pub blevel: u8,
    /// Tile index along the time axis at this level.
    pub index: u64,
    /// Band index along the frequency axis at this `blevel`.
    pub band: u32,
    /// 0 for the tiles of the model; a display post-process of a tile (HRes,
    /// [`hres_tile`]) gets a non-zero variant so caches keep both apart.
    pub variant: u32,
}

/// A computed tile: `cols × bins` dB values (column-major) plus per-column peaks (ALC).
#[derive(Debug, Clone, PartialEq)]
pub struct Tile {
    /// Key.
    pub key: TileKey,
    /// First STFT column covered.
    pub first_col: usize,
    /// STFT columns per output column (`2^level`).
    pub pool: usize,
    /// Output columns in this tile (the last tile of a signal may be shorter).
    pub cols: usize,
    /// Output bins per column in this tile (the band).
    pub bins: usize,
    /// Bins per output bin (`2^blevel`).
    pub bin_pool: usize,
    /// First output bin of the band (in pooled bins).
    pub bin0: usize,
    /// Display time (s) of the left edge of the first column (mapping origin; may be < 0 when
    /// Shear > SizeFFT — the display is clipped at 0).
    pub t_start: f64,
    /// Display time (s) where the tile ends: the right edge of the last column, clipped to the
    /// end of the file.
    pub t_end: f64,
    /// Duration of one output column (s): `pool · hop / sr`.
    pub col_dt: f64,
    /// Centre frequency (Hz) of local output bin 0.
    pub f0: f64,
    /// Output bin spacing (Hz).
    pub df: f64,
    /// dB values, `data[c * bins + k]`.
    pub data: Vec<f32>,
    /// Per-column maximum dB over the whole spectrum.
    pub peaks: Vec<f32>,
    /// Columns of the neighbouring tiles kept on each side (the display's bicubic
    /// interpolation reads across the tile edge, GitHub issue #1); 0: none.
    pub apron: usize,
    /// The apron columns: `apron` columns before the tile, then `apron` after it
    /// (`bins` values each; beyond the ends of the signal the edge column is repeated).
    pub apron_data: Vec<f32>,
    /// Peaks of the apron columns, in the same order.
    pub apron_peaks: Vec<f32>,
}

impl Tile {
    /// Memory used by the tile's values in bytes.
    pub fn bytes(&self) -> usize {
        (self.data.len() + self.peaks.len() + self.apron_data.len() + self.apron_peaks.len())
            * std::mem::size_of::<f32>()
    }

    /// Fractional local bin coordinate of frequency `f` (local bin `k` is centred at `k`).
    pub fn freq_to_bin(&self, f: f64) -> f64 {
        (f - self.f0) / self.df
    }

    /// Frequency range covered by the tile's bins (edges, Hz).
    pub fn freq_range(&self) -> (f64, f64) {
        (
            self.f0 - self.df / 2.0,
            self.f0 + (self.bins as f64 - 0.5) * self.df,
        )
    }

    /// Visible time range of the tile: `[max(t_start, 0), t_end]`.
    pub fn time_range(&self) -> (f64, f64) {
        (self.t_start.max(0.0), self.t_end)
    }

    /// Fractional output column at time `t`.
    pub fn time_to_col(&self, t: f64) -> f64 {
        (t - self.t_start) / self.col_dt
    }

    /// Level at time `t` (s) and frequency `f` (Hz), if inside the tile.
    pub fn level_at(&self, t: f64, f: f64) -> Option<f32> {
        let (ts, te) = self.time_range();
        if !(t >= ts && t < te) || self.cols == 0 {
            return None;
        }
        let c = self.time_to_col(t).floor();
        let k = self.freq_to_bin(f).round();
        if !(c >= 0.0 && c < self.cols as f64 && k >= 0.0 && k < self.bins as f64) {
            return None;
        }
        Some(self.data[c as usize * self.bins + k as usize])
    }
}

/// Geometry of the sonogram for one parameter generation.
#[derive(Debug, Clone)]
pub struct Layout {
    /// STFT parameters.
    pub params: StftParams,
    /// Real or complex.
    pub kind: SignalKind,
    /// Sample rate in Hz.
    pub sample_rate: f64,
    /// Signal length in samples.
    pub len: usize,
    /// Number of STFT columns.
    pub n_cols: usize,
    /// Bins per column (full resolution).
    pub bins: usize,
    /// Output columns per tile.
    pub tile_cols: usize,
    /// Highest time LOD level (the whole signal is at most 64 output columns).
    pub max_level: u8,
    /// Highest frequency LOD level (at least 64 output bins remain).
    pub max_blevel: u8,
    stft: Arc<Stft>,
}

impl Layout {
    fn new(
        params: StftParams,
        kind: SignalKind,
        sample_rate: f64,
        len: usize,
    ) -> Result<Layout, StftError> {
        let stft = Arc::new(Stft::new(params, kind)?);
        let n_cols = params.n_columns(len);
        let bins = params.n_bins(kind);
        let mut max_level = 0u8;
        while n_cols.div_ceil(1 << max_level) > MAX_TOP_COLS && max_level < 40 {
            max_level += 1;
        }
        let mut max_blevel = 0u8;
        while bins.div_ceil(1 << (max_blevel + 1)) >= MIN_TOP_BINS && max_blevel < 24 {
            max_blevel += 1;
        }
        Ok(Layout {
            params,
            kind,
            sample_rate: if sample_rate > 0.0 { sample_rate } else { 1.0 },
            len,
            n_cols,
            bins,
            tile_cols: TILE_COLS,
            max_level,
            max_blevel,
            stft,
        })
    }

    /// Display time (s) of the left edge of (fractional) STFT column `c`.
    pub fn col_to_time(&self, c: f64) -> f64 {
        let hop = self.params.hop as f64;
        let off = (self.params.fft_size as f64 - hop) / 2.0;
        (c * hop + off) / self.sample_rate
    }

    /// Fractional STFT column at display time `t` (inverse of [`Layout::col_to_time`]).
    pub fn time_to_col(&self, t: f64) -> f64 {
        let hop = self.params.hop as f64;
        let off = (self.params.fft_size as f64 - hop) / 2.0;
        (t * self.sample_rate - off) / hop
    }

    /// Signal duration in seconds.
    pub fn duration(&self) -> f64 {
        self.len as f64 / self.sample_rate
    }

    /// Full frequency range of the display: `[0, sr/2]` (real) or `[−sr/2, sr/2]` (complex).
    pub fn full_freq_range(&self) -> (f64, f64) {
        match self.kind {
            SignalKind::Real => (0.0, self.sample_rate / 2.0),
            SignalKind::Complex => (-self.sample_rate / 2.0, self.sample_rate / 2.0),
        }
    }

    /// Bin spacing in Hz (full resolution).
    pub fn df(&self) -> f64 {
        self.sample_rate / self.params.fft_size as f64
    }

    /// Centre frequency of bin 0 (full resolution).
    pub fn f0(&self) -> f64 {
        self.params.bin_freq(self.kind, self.sample_rate, 0)
    }

    /// STFT columns covered by one tile at `level`.
    pub fn tile_span(&self, level: u8) -> usize {
        self.tile_cols << level
    }

    /// Number of tiles at `level`.
    pub fn tile_count(&self, level: u8) -> u64 {
        self.n_cols.div_ceil(self.tile_span(level)) as u64
    }

    /// Time LOD level for a view showing `cols_per_px` STFT columns per screen pixel: the
    /// largest level whose pooling factor does not exceed it (the shader max-pools the rest).
    pub fn level_for(&self, cols_per_px: f64) -> u8 {
        if !(cols_per_px.is_finite() && cols_per_px > 1.0) {
            return 0;
        }
        (cols_per_px.log2().floor().min(255.0) as u8).min(self.max_level)
    }

    /// Frequency LOD level for a view showing `bins_per_px` full-resolution bins per pixel.
    pub fn blevel_for(&self, bins_per_px: f64) -> u8 {
        if !(bins_per_px.is_finite() && bins_per_px > 1.0) {
            return 0;
        }
        (bins_per_px.log2().floor().min(255.0) as u8).min(self.max_blevel)
    }

    /// `(first_col, output_cols)` of tile `index` at `level`.
    pub fn tile_cols_range(&self, level: u8, index: u64) -> (usize, usize) {
        let span = self.tile_span(level);
        let first = index as usize * span;
        let covered = self.n_cols.saturating_sub(first).min(span);
        (first, covered.div_ceil(1 << level))
    }

    /// Output bins at frequency level `blevel`.
    pub fn pooled_bins(&self, blevel: u8) -> usize {
        self.bins.div_ceil(1 << blevel)
    }

    /// Output bins per band at `blevel` (all of them when they fit in one band).
    pub fn band_size(&self, blevel: u8) -> usize {
        let p = self.pooled_bins(blevel);
        if p <= SINGLE_BAND_MAX { p } else { BAND_BINS }
    }

    /// Number of bands at `blevel`.
    pub fn band_count(&self, blevel: u8) -> u32 {
        self.pooled_bins(blevel).div_ceil(self.band_size(blevel)) as u32
    }

    /// `(first output bin, output bins)` of band `band` at `blevel`.
    pub fn band_range(&self, blevel: u8, band: u32) -> (usize, usize) {
        let size = self.band_size(blevel);
        let first = band as usize * size;
        (
            first,
            self.pooled_bins(blevel).saturating_sub(first).min(size),
        )
    }

    /// Fractional output-bin coordinate (centred convention) of frequency `f` at `blevel`.
    fn pooled_bin(&self, blevel: u8, f: f64) -> f64 {
        let p = f64::from(1u32 << blevel);
        ((f - self.f0()) / self.df() + 0.5) / p - 0.5
    }

    /// Display time range `(t0, t1)` (clipped to the file) and frequency edges `(f_lo, f_hi)`
    /// of the tile slot `(level, blevel, index, band)`.
    fn slot_ranges(
        &self,
        level: u8,
        blevel: u8,
        index: u64,
        band: u32,
    ) -> ((f64, f64), (f64, f64)) {
        let span = self.tile_span(level);
        let c0 = index as usize * span;
        let c1 = (c0 + span).min(self.n_cols);
        let t0 = self.col_to_time(c0 as f64).max(0.0);
        let t1 = self.col_to_time(c1 as f64).min(self.duration());
        let (b0, n) = self.band_range(blevel, band);
        let w = self.df() * f64::from(1u32 << blevel);
        let base = self.f0() - self.df() / 2.0;
        ((t0, t1), (base + b0 as f64 * w, base + (b0 + n) as f64 * w))
    }

    /// Estimated size in bytes of one tile at `blevel`.
    fn tile_bytes(&self, blevel: u8) -> usize {
        (self.tile_cols * (self.band_size(blevel) + 1)) * std::mem::size_of::<f32>()
    }
}

/// Result of [`SonogramModel::tiles_for_view`] / [`SonogramModel::tiles_for_view_2d`].
#[derive(Debug, Clone, Default)]
pub struct ViewTiles {
    /// Time LOD level chosen for the view.
    pub level: u8,
    /// Frequency LOD level chosen for the view.
    pub blevel: u8,
    /// Tiles to draw, back to front: fallbacks (old generation, other levels) first, then the
    /// `total − missing` exact tiles of the current generation.
    pub tiles: Vec<Arc<Tile>>,
    /// Visible tile slots (time tiles × bands).
    pub total: usize,
    /// Visible slots whose exact tile is not computed yet.
    pub missing: usize,
}

impl ViewTiles {
    /// Fraction of the visible slots that are ready, in `[0, 1]`.
    pub fn progress(&self) -> f32 {
        if self.total == 0 {
            1.0
        } else {
            1.0 - self.missing as f32 / self.total as f32
        }
    }
}

type Notify = Arc<dyn Fn() + Send + Sync>;

struct CacheEntry {
    tile: Arc<Tile>,
    last_used: u64,
}

struct State {
    samples: Samples,
    layout: Layout,
    generation: u64,
    cache: HashMap<TileKey, CacheEntry>,
    cache_bytes: usize,
    cap_bytes: usize,
    clock: u64,
    /// Clock at the start of the latest view request: tiles used since then (the visible set,
    /// tiles computed for it) are never evicted, so a view larger than the cap cannot thrash.
    protect_from: u64,
    /// Fallback tiles of the latest view → the missing exact slots they stand in for. A
    /// fallback is protected like the visible set, but becomes evictable as soon as all of
    /// its slots have their exact tile (so fallbacks cannot keep the cache above the cap once
    /// the view is complete).
    fallbacks: HashMap<TileKey, Vec<TileKey>>,
    queue: VecDeque<TileKey>,
    /// Keys being computed (one time tile, possibly several bands).
    in_flight: Vec<TileKey>,
    stopped: bool,
    shutdown: bool,
}

impl State {
    fn touch(&mut self, key: &TileKey) -> Option<Arc<Tile>> {
        self.clock += 1;
        let clock = self.clock;
        self.cache.get_mut(key).map(|e| {
            e.last_used = clock;
            Arc::clone(&e.tile)
        })
    }

    fn insert(&mut self, tile: Tile) {
        self.clock += 1;
        self.cache_bytes += tile.bytes();
        let key = tile.key;
        if let Some(old) = self.cache.insert(
            key,
            CacheEntry {
                tile: Arc::new(tile),
                last_used: self.clock,
            },
        ) {
            self.cache_bytes -= old.tile.bytes();
        }
        while self.cache_bytes > self.cap_bytes {
            let Some(victim) = self
                .cache
                .iter()
                .filter(|(k, e)| **k != key && self.evictable(k, e))
                .min_by_key(|(_, e)| e.last_used)
                .map(|(k, _)| *k)
            else {
                break;
            };
            if let Some(e) = self.cache.remove(&victim) {
                self.cache_bytes -= e.tile.bytes();
            }
            self.fallbacks.remove(&victim);
        }
    }

    /// A fallback of the latest view whose exact replacements are all cached.
    fn replaced_fallback(&self, key: &TileKey) -> bool {
        self.fallbacks
            .get(key)
            .is_some_and(|slots| slots.iter().all(|s| self.cache.contains_key(s)))
    }

    /// Not used since the latest view request, or a fallback that is no longer needed.
    fn evictable(&self, key: &TileKey, e: &CacheEntry) -> bool {
        e.last_used < self.protect_from || self.replaced_fallback(key)
    }

    /// Bytes of tiles that cannot be evicted now (visible set, needed fallbacks, prefetch).
    fn protected_bytes(&self) -> usize {
        self.cache
            .iter()
            .filter(|(k, e)| !self.evictable(k, e))
            .map(|(_, e)| e.tile.bytes())
            .sum()
    }
}

struct Shared {
    state: Mutex<State>,
    cv: Condvar,
    generation: AtomicU64,
    /// Stop / shutdown: cancels everything.
    cancel: AtomicBool,
    /// Cancels only the tile in flight (it left the view).
    cancel_in_flight: AtomicBool,
    notify: Mutex<Option<Notify>>,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// The sonogram of one document: layout, tile cache and background worker.
pub struct SonogramModel {
    shared: Arc<Shared>,
}

impl std::fmt::Debug for SonogramModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SonogramModel").finish_non_exhaustive()
    }
}

impl SonogramModel {
    /// Create a model for `samples` and start its worker thread. Nothing is computed until a
    /// view asks for tiles.
    pub fn new(
        samples: Samples,
        sample_rate: f64,
        params: StftParams,
    ) -> Result<SonogramModel, StftError> {
        let layout = Layout::new(params, samples.kind(), sample_rate, samples.len())?;
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                samples,
                layout,
                generation: 0,
                cache: HashMap::new(),
                cache_bytes: 0,
                cap_bytes: DEFAULT_CACHE_BYTES,
                clock: 0,
                protect_from: 0,
                fallbacks: HashMap::new(),
                queue: VecDeque::new(),
                in_flight: Vec::new(),
                stopped: false,
                shutdown: false,
            }),
            cv: Condvar::new(),
            generation: AtomicU64::new(0),
            cancel: AtomicBool::new(false),
            cancel_in_flight: AtomicBool::new(false),
            notify: Mutex::new(None),
        });
        // The worker is detached: dropping the model signals it and returns immediately.
        let worker_shared = Arc::clone(&shared);
        std::thread::Builder::new()
            .name("sonogram tiles".into())
            .spawn(move || worker_loop(&worker_shared))
            .expect("failed to spawn sonogram worker");
        Ok(SonogramModel { shared })
    }

    /// Callback invoked (from the worker thread) whenever a tile becomes ready, e.g. to request
    /// a UI repaint.
    pub fn set_notify(&self, f: impl Fn() + Send + Sync + 'static) {
        *self.shared.notify.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(f));
    }

    /// Set the tile cache memory cap in bytes.
    pub fn set_cache_cap(&self, bytes: usize) {
        self.shared.lock().cap_bytes = bytes.max(1);
    }

    /// Current layout.
    pub fn layout(&self) -> Layout {
        self.shared.lock().layout.clone()
    }

    /// Current parameter generation.
    pub fn generation(&self) -> u64 {
        self.shared.generation.load(Ordering::Acquire)
    }

    /// Change SizeFFT / Shear / WinF. Starts a new generation (old tiles stay visible as
    /// fallbacks until replaced). No-op if the parameters are unchanged.
    pub fn set_params(&self, params: StftParams) -> Result<(), StftError> {
        let mut st = self.shared.lock();
        if st.layout.params == params {
            return Ok(());
        }
        let layout = Layout::new(params, st.layout.kind, st.layout.sample_rate, st.layout.len)?;
        // Keep older generations only if the current one has nothing to show yet, so the last
        // image stays on screen through quick successive changes.
        let current = st.generation;
        if st.cache.keys().any(|k| k.generation == current) {
            st.cache.retain(|k, _| k.generation == current);
            st.cache_bytes = st.cache.values().map(|e| e.tile.bytes()).sum();
        }
        st.layout = layout;
        st.generation += 1;
        st.queue.clear();
        self.shared
            .generation
            .store(st.generation, Ordering::Release);
        Ok(())
    }

    /// Stop computing (G-6 "Stop"): clears the queue and cancels the tile in flight. No new
    /// tiles are queued until [`SonogramModel::resume`].
    pub fn stop(&self) {
        let mut st = self.shared.lock();
        st.stopped = true;
        st.queue.clear();
        self.shared.cancel.store(true, Ordering::Release);
    }

    /// Allow computation again after [`SonogramModel::stop`].
    pub fn resume(&self) {
        let mut st = self.shared.lock();
        st.stopped = false;
        self.shared.cancel.store(false, Ordering::Release);
    }

    /// `true` while stopped.
    pub fn is_stopped(&self) -> bool {
        self.shared.lock().stopped
    }

    /// `true` while tiles are queued or being computed.
    pub fn is_busy(&self) -> bool {
        let st = self.shared.lock();
        !st.queue.is_empty() || !st.in_flight.is_empty()
    }

    /// Tiles for the time range `[t0, t1]` (s) on `width_px` pixels at **full frequency
    /// resolution** (frequency level 0, whole band). See [`SonogramModel::tiles_for_view_2d`].
    pub fn tiles_for_view(&self, t0: f64, t1: f64, width_px: f32) -> ViewTiles {
        self.view(t0, t1, width_px, None)
    }

    /// Tiles to draw for time `[t0, t1]` (s) × frequency `[f_lo, f_hi]` (Hz) shown on
    /// `width_px × height_px` pixels. Chooses the time and frequency LOD from the pixels per
    /// column/bin.
    ///
    /// Returns cached tiles only (never blocks on computation) and replaces the work queue
    /// with the missing visible tiles (centre first) plus one time tile of prefetch on each
    /// side when it fits under the memory cap. Non-finite or empty ranges give an empty result.
    pub fn tiles_for_view_2d(
        &self,
        t0: f64,
        t1: f64,
        width_px: f32,
        f_lo: f64,
        f_hi: f64,
        height_px: f32,
    ) -> ViewTiles {
        self.view(t0, t1, width_px, Some((f_lo, f_hi, height_px)))
    }

    fn view(&self, t0: f64, t1: f64, width_px: f32, freq: Option<(f64, f64, f32)>) -> ViewTiles {
        if !(t0.is_finite() && t1.is_finite() && t1 > t0 && width_px.is_finite()) {
            return ViewTiles::default();
        }
        let mut st = self.shared.lock();
        st.clock += 1;
        st.protect_from = st.clock;
        let layout = st.layout.clone();
        let generation = st.generation;
        if layout.n_cols == 0 {
            return ViewTiles::default();
        }
        let (full_lo, full_hi) = layout.full_freq_range();
        let (f_lo, f_hi, blevel) = match freq {
            None => (full_lo, full_hi, 0),
            Some((lo, hi, h)) => {
                if !(lo.is_finite() && hi.is_finite() && hi > lo && h.is_finite()) {
                    return ViewTiles::default();
                }
                let bpp = (hi - lo) / layout.df() / f64::from(h.max(1.0));
                (lo, hi, layout.blevel_for(bpp))
            }
        };
        let c0 = layout.time_to_col(t0);
        let c1 = layout.time_to_col(t1);
        let level = layout.level_for((c1 - c0) / f64::from(width_px.max(1.0)));
        if c1 < 0.0 || c0 >= layout.n_cols as f64 {
            return ViewTiles {
                level,
                blevel,
                ..Default::default()
            };
        }
        let span = layout.tile_span(level) as f64;
        let last = layout.tile_count(level) as i64 - 1;
        let i0 = ((c0 / span).floor().max(0.0) as i64).min(last);
        let i1 = ((c1 / span).floor().max(0.0) as i64).min(last);
        let size = layout.band_size(blevel) as f64;
        let last_band = i64::from(layout.band_count(blevel)) - 1;
        let pb_lo = layout.pooled_bin(blevel, f_lo);
        let pb_hi = layout.pooled_bin(blevel, f_hi);
        let b0 = (((pb_lo + 0.5) / size).floor().max(0.0) as i64).min(last_band);
        let b1 = (((pb_hi + 0.5) / size).floor().max(0.0) as i64).min(last_band);
        let key = |i: i64, b: i64| TileKey {
            generation,
            level,
            blevel,
            index: i as u64,
            band: b as u32,
            variant: 0,
        };

        let mut exact = Vec::new();
        let mut missing = Vec::new();
        for i in i0..=i1 {
            for b in b0..=b1 {
                let k = key(i, b);
                match st.touch(&k) {
                    Some(t) => exact.push(t),
                    None => missing.push(k),
                }
            }
        }

        // Fallbacks: any other cached tile overlapping the view (coarser/finer levels, other
        // frequency levels, older generations). One scan, only when something is missing.
        let mut fallback: Vec<(TileKey, Arc<Tile>)> = Vec::new();
        if !missing.is_empty() {
            let clock = st.clock + 1;
            st.clock = clock;
            for (k, e) in st.cache.iter_mut() {
                if k.generation == generation && k.level == level && k.blevel == blevel {
                    continue; // exact tiles, or outside the view
                }
                let (ts, te) = e.tile.time_range();
                let (fs, fe) = e.tile.freq_range();
                if te > t0 && ts < t1 && fe > f_lo && fs < f_hi {
                    e.last_used = clock;
                    fallback.push((*k, Arc::clone(&e.tile)));
                }
            }
            // Old generations at the back, then coarse to fine, so the best data ends on top.
            fallback.sort_by(|a, b| {
                (a.0.generation == generation)
                    .cmp(&(b.0.generation == generation))
                    .then(b.0.level.cmp(&a.0.level))
                    .then(b.0.blevel.cmp(&a.0.blevel))
                    .then(a.0.cmp(&b.0))
            });
            if fallback.len() > MAX_FALLBACK {
                fallback.drain(..fallback.len() - MAX_FALLBACK);
            }
        }
        type SlotRange = (TileKey, (f64, f64), (f64, f64));
        let slot_ranges: Vec<SlotRange> = missing
            .iter()
            .map(|k| {
                let (t, f) = layout.slot_ranges(k.level, k.blevel, k.index, k.band);
                (*k, t, f)
            })
            .collect();
        st.fallbacks = fallback
            .iter()
            .map(|(k, t)| {
                let (ts, te) = t.time_range();
                let (fs, fe) = t.freq_range();
                let covers = slot_ranges
                    .iter()
                    .filter(|(_, (a, b), (lo, hi))| te > *a && ts < *b && fe > *lo && fs < *hi)
                    .map(|(s, _, _)| *s)
                    .collect();
                (*k, covers)
            })
            .collect();

        let total = ((i1 - i0 + 1) * (b1 - b0 + 1)) as usize;
        let n_missing = missing.len();
        let mut wanted = missing.clone();
        if !st.stopped {
            // Centre-out order.
            let mid = (i0 + i1) as f64 / 2.0;
            missing.sort_by(|a, b| {
                (a.index as f64 - mid)
                    .abs()
                    .total_cmp(&(b.index as f64 - mid).abs())
            });
            // Prefetch neighbours only while they fit under the cap next to the protected set
            // (visible tiles, the fallbacks still needed, the missing tiles to come). Old
            // evictable tiles do not count: they make room for the prefetch.
            let tile_bytes = layout.tile_bytes(blevel);
            let mut budget = st.cap_bytes.saturating_sub(st.protected_bytes());
            budget = budget.saturating_sub(n_missing * tile_bytes);
            for i in [i0 - 1, i1 + 1] {
                if !(0..=last).contains(&i) {
                    continue;
                }
                for b in b0..=b1 {
                    let k = key(i, b);
                    if st.cache.contains_key(&k) {
                        st.touch(&k);
                    } else if budget >= tile_bytes {
                        budget -= tile_bytes;
                        missing.push(k);
                    }
                }
            }
            wanted.clone_from(&missing);
            let in_flight = st.in_flight.clone();
            st.queue = missing
                .into_iter()
                .filter(|k| !in_flight.contains(k))
                .collect();
            if !st.queue.is_empty() {
                self.shared.cv.notify_all();
            }
        }
        // Cancel a tile in flight that is no longer wanted (scrolled away).
        let in_flight = &st.in_flight;
        if !in_flight.is_empty() && !in_flight.iter().any(|k| wanted.contains(k)) {
            self.shared.cancel_in_flight.store(true, Ordering::Release);
        }

        let mut tiles: Vec<Arc<Tile>> = fallback.into_iter().map(|(_, t)| t).collect();
        tiles.extend(exact);
        ViewTiles {
            level,
            blevel,
            tiles,
            total,
            missing: n_missing,
        }
    }

    /// Level (dB) at time `t` and frequency `f` from the finest cached full-resolution tile
    /// of the current generation, falling back to the finest frequency level available
    /// (cursor readout, M-3).
    pub fn level_at(&self, t: f64, f: f64) -> Option<f32> {
        if !(t.is_finite() && f.is_finite()) {
            return None;
        }
        let mut st = self.shared.lock();
        let layout = st.layout.clone();
        let c = layout.time_to_col(t);
        if !(c >= 0.0 && c < layout.n_cols as f64) || t < 0.0 || t >= layout.duration() {
            return None;
        }
        for blevel in 0..=layout.max_blevel {
            let pb = layout.pooled_bin(blevel, f).round();
            if pb < 0.0 || pb >= layout.pooled_bins(blevel) as f64 {
                return None;
            }
            let band = (pb as usize / layout.band_size(blevel)) as u32;
            for level in 0..=layout.max_level {
                let key = TileKey {
                    generation: st.generation,
                    level,
                    blevel,
                    index: (c / layout.tile_span(level) as f64) as u64,
                    band,
                    variant: 0,
                };
                if let Some(tile) = st.touch(&key) {
                    return tile.level_at(t, f);
                }
            }
        }
        None
    }

    /// Block until no work is queued or in flight, or `timeout` elapses (CLI and tests only;
    /// never call from the UI thread). Returns `true` if idle.
    pub fn wait_idle(&self, timeout: Duration) -> bool {
        let t0 = Instant::now();
        while self.is_busy() {
            if t0.elapsed() > timeout {
                return false;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        true
    }

    /// Number of cached tiles and their total size in bytes.
    pub fn cache_usage(&self) -> (usize, usize) {
        let st = self.shared.lock();
        (st.cache.len(), st.cache_bytes)
    }
}

impl Drop for SonogramModel {
    /// Signals the worker and returns without joining (closing a document never blocks the
    /// UI thread); the worker exits at its next cancellation check.
    fn drop(&mut self) {
        {
            let mut st = self.shared.lock();
            st.shutdown = true;
            st.queue.clear();
        }
        self.shared.cancel.store(true, Ordering::Release);
        self.shared.cv.notify_all();
    }
}

fn worker_loop(shared: &Shared) {
    loop {
        let (keys, samples, layout) = {
            let mut st = shared.lock();
            let first = loop {
                if st.shutdown {
                    return;
                }
                if let Some(key) = st.queue.pop_front() {
                    if key.generation == st.generation && !st.cache.contains_key(&key) {
                        break key;
                    }
                    continue;
                }
                st = shared.cv.wait(st).unwrap_or_else(|e| e.into_inner());
            };
            // All queued bands of the same time tile are computed in one pass.
            let mut keys = vec![first];
            st.queue.retain(|k| {
                let same = k.generation == first.generation
                    && k.level == first.level
                    && k.blevel == first.blevel
                    && k.index == first.index;
                if same {
                    keys.push(*k);
                }
                !same
            });
            keys.sort_by_key(|k| k.band);
            keys.dedup();
            st.in_flight.clone_from(&keys);
            shared.cancel_in_flight.store(false, Ordering::Release);
            (keys, st.samples.clone(), st.layout.clone())
        };
        let tiles = compute_tiles(shared, &keys, &samples, &layout);
        let ready = {
            let mut st = shared.lock();
            st.in_flight.clear();
            let mut any = false;
            for t in tiles.into_iter().flatten() {
                if t.key.generation == st.generation {
                    st.insert(t);
                    any = true;
                }
            }
            any
        };
        if ready {
            let notify = shared
                .notify
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            if let Some(f) = notify {
                f();
            }
        }
    }
}

/// Compute the tiles of one time tile (`keys` share generation, levels and index; sorted by
/// band). `None` if cancelled (parameter change, Stop, scrolled away, or shutdown).
fn compute_tiles(
    shared: &Shared,
    keys: &[TileKey],
    samples: &Samples,
    layout: &Layout,
) -> Option<Vec<Tile>> {
    let k0 = keys[0];
    let (first_col, cols) = layout.tile_cols_range(k0.level, k0.index);
    let pool = 1usize << k0.level;
    let bin_pool = 1usize << k0.blevel;
    let ranges: Vec<(usize, usize)> = keys
        .iter()
        .map(|k| layout.band_range(k.blevel, k.band))
        .collect();
    let lo = ranges.iter().map(|r| r.0).min().unwrap_or(0);
    let hi = ranges.iter().map(|r| r.0 + r.1).max().unwrap_or(0);
    let nb = hi - lo;
    let mut data = vec![0.0f32; cols * nb];
    let mut peaks = vec![0.0f32; cols];
    let cancel = || {
        shared.cancel.load(Ordering::Acquire)
            || shared.cancel_in_flight.load(Ordering::Acquire)
            || shared.generation.load(Ordering::Acquire) != k0.generation
    };
    layout
        .stft
        .compute_region(
            samples,
            first_col,
            pool,
            bin_pool,
            lo..hi,
            &mut data,
            &mut peaks,
            &cancel,
        )
        .ok()?;
    // Apron: TILE_APRON columns on each side (bicubic display across tile edges); beyond the
    // ends of the signal the edge column is repeated.
    let a = TILE_APRON;
    let total = layout.n_cols;
    let mut ap_data = vec![0.0f32; 2 * a * nb];
    let mut ap_peaks = vec![0.0f32; 2 * a];
    if cols > 0 {
        if first_col >= a * pool {
            layout
                .stft
                .compute_region(
                    samples,
                    first_col - a * pool,
                    pool,
                    bin_pool,
                    lo..hi,
                    &mut ap_data[..a * nb],
                    &mut ap_peaks[..a],
                    &cancel,
                )
                .ok()?;
        } else {
            for j in 0..a {
                ap_data[j * nb..(j + 1) * nb].copy_from_slice(&data[..nb]);
                ap_peaks[j] = peaks[0];
            }
        }
        layout
            .stft
            .compute_region(
                samples,
                first_col + cols * pool,
                pool,
                bin_pool,
                lo..hi,
                &mut ap_data[a * nb..],
                &mut ap_peaks[a..],
                &cancel,
            )
            .ok()?;
        for j in 0..a {
            if first_col + (cols + j) * pool >= total {
                ap_data[(a + j) * nb..(a + j + 1) * nb]
                    .copy_from_slice(&data[(cols - 1) * nb..cols * nb]);
                ap_peaks[a + j] = peaks[cols - 1];
            }
        }
    }
    let t_start = layout.col_to_time(first_col as f64);
    let t_end = layout
        .col_to_time((first_col + cols * pool) as f64)
        .min(layout.duration());
    let df = layout.df() * bin_pool as f64;
    let pooled_f0 = layout.f0() + layout.df() * (bin_pool as f64 - 1.0) / 2.0;
    Some(
        keys.iter()
            .zip(&ranges)
            .map(|(k, &(b0, n))| {
                let mut d = Vec::with_capacity(cols * n);
                for c in 0..cols {
                    let row = &data[c * nb..(c + 1) * nb];
                    d.extend_from_slice(&row[b0 - lo..b0 - lo + n]);
                }
                Tile {
                    key: *k,
                    first_col,
                    pool,
                    cols,
                    bins: n,
                    bin_pool,
                    bin0: b0,
                    t_start,
                    t_end,
                    col_dt: pool as f64 * layout.params.hop as f64 / layout.sample_rate,
                    f0: pooled_f0 + b0 as f64 * df,
                    df,
                    data: d,
                    peaks: peaks.clone(),
                    apron: if cols > 0 { a } else { 0 },
                    apron_data: if cols > 0 {
                        ap_data
                            .chunks(nb)
                            .flat_map(|row| row[b0 - lo..b0 - lo + n].iter().copied())
                            .collect()
                    } else {
                        Vec::new()
                    },
                    apron_peaks: if cols > 0 {
                        ap_peaks.clone()
                    } else {
                        Vec::new()
                    },
                }
            })
            .collect(),
    )
}

/// HRes (SA's method, [`sa_dsp::hres`]) of a tile, a display post-process: every column (and
/// apron column) is converted to SA's level ([`sa_dsp::level::sa_level`] with factor `k`),
/// sharpened along frequency with an odd kernel of `len_bins` of the tile's (pooled) bins
/// over the whole column — real neighbours beyond the view, the edge repeated at the ends
/// ([`sa_dsp::hres::hres_view_column`], as SA 6.2.6.7 shows no brightening at the plot
/// edges) — rescaled to the maximum of the visible bins `bins` (strong signals outside the
/// view do not darken it), and converted back to the dBFS-equivalent level
/// ([`sa_dsp::level::dbfs_from_sa_level`]) so the display maps it like any other tile; levels
/// ≤ 0 become digital silence. The peaks are the maxima of the visible range (the ALC
/// reference). The result's key has
/// `variant` (non-zero) so caches keep it apart from the plain tile.
///
/// With more than [`SINGLE_BAND_MAX`] pooled bins (deep frequency zoom at large SizeFFT) the
/// visible column spans several tile bands, each processed (and rescaled) on its own.
pub fn hres_tile(
    tile: &Tile,
    len_bins: usize,
    bins: std::ops::Range<usize>,
    k: f32,
    variant: u32,
) -> Tile {
    use rayon::prelude::*;
    let n = tile.bins.max(1);
    let range = bins.start.min(n)..bins.end.min(n).max(bins.start.min(n));
    let process = |col: &mut [f32], scratch: &mut Vec<f64>| -> f32 {
        for v in col.iter_mut() {
            *v = sa_dsp::level::sa_level(*v, k);
        }
        sa_dsp::hres::hres_view_column(col, len_bins, range.clone(), scratch);
        for v in col.iter_mut() {
            *v = sa_dsp::level::dbfs_from_sa_level(*v, k);
        }
        col[range.clone()]
            .iter()
            .copied()
            .fold(sa_dsp::FLOOR_DB, f32::max)
    };
    let mut data = tile.data.clone();
    let mut peaks = vec![sa_dsp::FLOOR_DB; tile.cols];
    data.par_chunks_mut(n)
        .zip(peaks.par_iter_mut())
        .for_each_init(Vec::new, |scratch, (col, peak)| {
            *peak = process(col, scratch)
        });
    let mut apron_data = tile.apron_data.clone();
    let mut scratch = Vec::new();
    let apron_peaks: Vec<f32> = apron_data
        .chunks_mut(n)
        .map(|col| process(col, &mut scratch))
        .collect();
    Tile {
        key: TileKey {
            variant,
            ..tile.key
        },
        first_col: tile.first_col,
        pool: tile.pool,
        cols: tile.cols,
        bins: tile.bins,
        bin_pool: tile.bin_pool,
        bin0: tile.bin0,
        t_start: tile.t_start,
        t_end: tile.t_end,
        col_dt: tile.col_dt,
        f0: tile.f0,
        df: tile.df,
        data,
        peaks,
        apron: tile.apron,
        apron_data,
        apron_peaks,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sa_dsp::WindowKind;
    use std::sync::atomic::AtomicUsize;

    fn params(n: usize, hop: usize) -> StftParams {
        StftParams {
            avg: 1,
            fft_size: n,
            hop,
            window: WindowKind::Hann,
        }
    }

    /// Poll `tiles_for_view` until every visible tile is exact.
    fn settle(m: &SonogramModel, t0: f64, t1: f64, w: f32) -> ViewTiles {
        let start = Instant::now();
        loop {
            let v = m.tiles_for_view(t0, t1, w);
            if v.missing == 0 {
                return v;
            }
            assert!(start.elapsed() < Duration::from_secs(20), "timeout");
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn settle_2d(
        m: &SonogramModel,
        t0: f64,
        t1: f64,
        w: f32,
        f0: f64,
        f1: f64,
        h: f32,
    ) -> ViewTiles {
        let start = Instant::now();
        loop {
            let v = m.tiles_for_view_2d(t0, t1, w, f0, f1, h);
            if v.missing == 0 {
                return v;
            }
            assert!(start.elapsed() < Duration::from_secs(30), "timeout");
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    #[test]
    fn layout_geometry() {
        let l = Layout::new(params(1024, 1024), SignalKind::Real, 48000.0, 48000 * 600).unwrap();
        assert_eq!(l.n_cols, 28125);
        assert_eq!(l.bins, 513);
        assert_eq!(l.tile_cols, 512);
        assert_eq!(l.tile_count(0), 55);
        assert_eq!(l.max_level, 9);
        assert_eq!(l.tile_count(l.max_level), 1);
        assert_eq!(l.level_for(0.5), 0);
        assert_eq!(l.level_for(1.9), 0);
        assert_eq!(l.level_for(2.0), 1);
        assert_eq!(l.level_for(23.4), 4);
        assert_eq!(l.level_for(1e12), l.max_level);
        assert_eq!(l.tile_cols_range(0, 54), (54 * 512, 28125 - 54 * 512));
        assert_eq!(
            l.tile_cols_range(4, 3),
            (3 * 8192, (28125 - 3 * 8192usize).div_ceil(16))
        );
        for c in [0.0, 1.5, 1000.0] {
            assert!((l.time_to_col(l.col_to_time(c)) - c).abs() < 1e-9);
        }
        assert_eq!(l.col_to_time(1.0), 1024.0 / 48000.0);
        // Frequency LOD: 513 bins → levels down to ≥ 64 bins (513 → 257 → 129 → 65).
        assert_eq!(l.max_blevel, 3);
        assert_eq!(l.pooled_bins(3), 65);
        assert_eq!((l.band_count(0), l.band_size(0)), (1, 513));
        assert_eq!(l.blevel_for(0.5), 0);
        assert_eq!(l.blevel_for(5.0), 2);
        let l = Layout::new(params(1024, 256), SignalKind::Complex, 8000.0, 8000).unwrap();
        assert_eq!(l.col_to_time(0.0), 384.0 / 8000.0);
        assert_eq!(l.full_freq_range(), (-4000.0, 4000.0));
        assert_eq!(l.f0(), -4000.0);
        // 64k complex: 65536 bins → 32 bands of 2048 at full resolution, one band at level 4.
        let l = Layout::new(params(65536, 65536), SignalKind::Complex, 8000.0, 8000).unwrap();
        assert_eq!(l.band_count(0), 32);
        assert_eq!(l.band_range(0, 31), (31 * 2048, 2048));
        assert_eq!((l.band_count(4), l.band_size(4)), (1, 4096));
        assert_eq!(l.max_blevel, 10);
    }

    /// The apron of a tile holds the neighbouring tiles' edge columns (bicubic display
    /// without seams); at the ends of the signal the edge column is repeated.
    #[test]
    fn tile_aprons_hold_the_neighbour_columns() {
        let sr = 8000.0;
        // A chirp: every column differs.
        let n = 8000 * 40;
        let x: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f64 / sr;
                (2.0 * std::f64::consts::PI * (200.0 * t + 40.0 * t * t)).sin() as f32
            })
            .collect();
        let m = SonogramModel::new(Samples::from(x), sr, params(256, 256)).unwrap();
        // 1250 columns at pool 1: three tiles.
        let v = settle(&m, 0.0, 40.0, 2000.0);
        let mut tiles = v.tiles.clone();
        tiles.sort_by_key(|t| t.key.index);
        assert!(tiles.len() >= 2 && tiles[0].pool == 1, "{}", tiles.len());
        let a = TILE_APRON;
        for w in tiles.windows(2) {
            let (l, r) = (&w[0], &w[1]);
            let b = l.bins;
            assert_eq!((l.apron, l.apron_data.len()), (a, 2 * a * b));
            // Right apron of l = first columns of r; left apron of r = last columns of l.
            assert_eq!(&l.apron_data[a * b..], &r.data[..a * b]);
            assert_eq!(&r.apron_data[..a * b], &l.data[(l.cols - a) * b..]);
            assert_eq!(&l.apron_peaks[a..], &r.peaks[..a]);
        }
        let first = &tiles[0];
        let b = first.bins;
        assert_eq!(&first.apron_data[..b], &first.data[..b]);
        let last = tiles.last().unwrap();
        assert_eq!(
            &last.apron_data[(2 * a - 1) * b..],
            &last.data[(last.cols - 1) * b..]
        );
    }

    #[test]
    fn computes_visible_tiles_and_reads_levels() {
        let sr = 8000.0;
        let x = sa_gen::tone(sr, 8000 * 20, 1000.0, 1.0, 0.0);
        let m = SonogramModel::new(x, sr, params(256, 256)).unwrap();
        let l = m.layout();
        assert_eq!(l.n_cols, 625);
        let v = settle(&m, 0.0, 20.0, 100.0);
        assert_eq!(v.level, 2);
        assert_eq!(v.total, 1);
        assert_eq!(v.tiles.len(), 1);
        let t = &v.tiles[0];
        assert_eq!(t.pool, 4);
        assert_eq!(t.bins, 129);
        // The tile ends exactly at the end of the file.
        assert_eq!(t.t_end, 20.0);
        let lv = m.level_at(5.0, 1000.0).unwrap();
        assert!(lv.abs() < 0.01, "{lv}");
        assert!(m.level_at(5.0, 3000.0).unwrap() < -60.0);
        assert!(m.level_at(-1.0, 1000.0).is_none());
        assert!(m.level_at(20.0, 1000.0).is_none());
        let v = settle(&m, 0.0, 10.0, 1000.0);
        assert_eq!(v.level, 0);
        assert!(v.tiles.iter().all(|t| t.key.level == 0));
        assert!(m.wait_idle(Duration::from_secs(10)));
        let (n, bytes) = m.cache_usage();
        assert!(n >= 2 && bytes > 0);
    }

    #[test]
    fn frequency_lod_keeps_narrow_lines_and_bounds_memory() {
        // A weak CW line in noise at SizeFFT 64k: at 500 px height the frequency level pools
        // 64 bins per output bin, and the line is still the maximum of its output bin.
        let sr = 48000.0;
        let x = sa_gen::add_awgn(&sa_gen::tone(sr, 48000 * 20, 7000.3, 0.01, 0.0), 0.0, 5);
        let m = SonogramModel::new(x, sr, params(65536, 16384)).unwrap();
        let v = settle_2d(&m, 0.0, 20.0, 800.0, 0.0, 24000.0, 500.0);
        assert_eq!(v.blevel, 6);
        assert!(v.tiles.iter().all(|t| t.bins <= SINGLE_BAND_MAX));
        let t = v.tiles.last().unwrap();
        assert_eq!(t.bin_pool, 64);
        let k = t.freq_to_bin(7000.3).round() as usize;
        let c = t.cols / 2;
        let col = &t.data[c * t.bins..(c + 1) * t.bins];
        let argmax = (0..t.bins)
            .max_by(|&a, &b| col[a].total_cmp(&col[b]))
            .unwrap();
        assert_eq!(argmax, k);
        let (_, bytes) = m.cache_usage();
        assert!(bytes < 8 << 20, "{bytes}");
        // Zoomed into 100 Hz: full resolution, only one band computed.
        let v = settle_2d(&m, 5.0, 6.0, 800.0, 6950.0, 7050.0, 500.0);
        assert_eq!(v.blevel, 0);
        assert_eq!(v.total, 1);
        let t = v.tiles.last().unwrap();
        assert_eq!((t.bins, t.bin_pool), (2048, 1));
        let lv = m.level_at(5.5, 7000.3).unwrap();
        assert!(lv > -45.0, "{lv}");
    }

    #[test]
    fn param_change_keeps_old_image_as_fallback() {
        let sr = 8000.0;
        let x = sa_gen::white_noise(8000 * 30, 0.1, false, 3);
        let m = SonogramModel::new(x, sr, params(256, 256)).unwrap();
        let v = settle(&m, 0.0, 30.0, 200.0);
        let g0 = v.tiles[0].key.generation;
        m.stop();
        m.set_params(params(1024, 512)).unwrap();
        assert_eq!(m.generation(), g0 + 1);
        let v = m.tiles_for_view(0.0, 30.0, 200.0);
        assert!(v.missing > 0);
        assert!(!v.tiles.is_empty(), "old tiles stay visible");
        assert!(v.tiles.iter().all(|t| t.key.generation == g0));
        m.resume();
        let v = settle(&m, 0.0, 30.0, 200.0);
        assert!(v.tiles.iter().any(|t| t.key.generation == g0 + 1));
        assert_eq!(v.tiles.last().unwrap().bins, 513);
        m.set_params(params(1024, 512)).unwrap();
        assert_eq!(m.generation(), g0 + 1);
        assert!(m.set_params(params(1000, 1)).is_err());
    }

    #[test]
    fn coarser_tiles_are_fallbacks_when_zooming_in() {
        let sr = 8000.0;
        let x = sa_gen::white_noise(8000 * 60, 0.1, false, 5);
        let m = SonogramModel::new(x, sr, params(256, 64)).unwrap();
        let v = settle(&m, 0.0, 60.0, 400.0);
        assert!(v.level > 0);
        m.stop();
        let v = m.tiles_for_view(10.0, 11.0, 400.0);
        assert_eq!(v.level, 0);
        assert!(v.missing > 0);
        assert!(!v.tiles.is_empty());
        assert!(v.tiles.iter().all(|t| t.key.level > 0));
    }

    #[test]
    fn lru_cap_bounds_memory() {
        let sr = 8000.0;
        let x = sa_gen::white_noise(8000 * 60, 0.1, false, 9);
        let m = SonogramModel::new(x, sr, params(256, 16)).unwrap();
        m.set_cache_cap(1 << 20);
        for k in 0..6 {
            let t0 = k as f64 * 10.0;
            settle(&m, t0, t0 + 1.0, 500.0);
        }
        let (_, bytes) = m.cache_usage();
        // Over the cap by at most the protected visible set (2 tiles; no prefetch over cap).
        let tile = 512 * 129 * 4 + 512 * 4;
        assert!(bytes <= (1 << 20) + 2 * tile, "{bytes}");
    }

    #[test]
    fn view_larger_than_cap_settles_without_ping_pong() {
        // Small cap, view needing many tiles, not at the file edges (so prefetch neighbours
        // exist): the worker must go idle and stop producing tiles.
        let sr = 8000.0;
        let x = sa_gen::white_noise(8000 * 40, 0.1, false, 4);
        let m = SonogramModel::new(x, sr, params(256, 16)).unwrap();
        let notified = Arc::new(AtomicUsize::new(0));
        let n2 = Arc::clone(&notified);
        m.set_notify(move || {
            n2.fetch_add(1, Ordering::Relaxed);
        });
        m.set_cache_cap(1);
        let v = settle(&m, 10.0, 30.0, 20000.0);
        assert!(v.total > 4);
        assert_eq!(v.tiles.len(), v.total);
        // Keep asking for the same view like the UI does every frame.
        let t0 = Instant::now();
        while t0.elapsed() < Duration::from_millis(300) {
            let v = m.tiles_for_view(10.0, 30.0, 20000.0);
            assert_eq!(v.missing, 0);
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(m.wait_idle(Duration::from_secs(5)));
        let before = notified.load(Ordering::Relaxed);
        for _ in 0..50 {
            let _ = m.tiles_for_view(10.0, 30.0, 20000.0);
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(m.wait_idle(Duration::from_secs(5)));
        assert_eq!(
            notified.load(Ordering::Relaxed),
            before,
            "tiles keep being recomputed"
        );
    }

    #[test]
    fn full_cache_still_prefetches_neighbours() {
        // Browse until the cache is full of old (evictable) tiles, then pan: the neighbours of
        // the new view must still be prefetched (M1 review: the budget used to count old tiles).
        let sr = 8000.0;
        let x = sa_gen::white_noise(8000 * 120, 0.1, false, 21);
        let m = SonogramModel::new(x, sr, params(256, 16)).unwrap();
        let tile = 512 * 129 * 4 + 512 * 4;
        m.set_cache_cap(8 * tile);
        for k in 0..10 {
            let t0 = 5.0 + k as f64 * 10.0;
            settle(&m, t0, t0 + 0.5, 500.0);
            assert!(m.wait_idle(Duration::from_secs(10)));
        }
        let (_, bytes) = m.cache_usage();
        assert!(bytes >= 6 * tile, "cache should be full: {bytes}");
        let v = settle(&m, 60.0, 60.5, 500.0);
        assert!(m.wait_idle(Duration::from_secs(10)));
        let keys: Vec<TileKey> = v.tiles.iter().map(|t| t.key).collect();
        let lo = keys.iter().map(|k| k.index).min().unwrap();
        let hi = keys.iter().map(|k| k.index).max().unwrap();
        let st = m.shared.lock();
        for i in [lo - 1, hi + 1] {
            let k = TileKey {
                index: i,
                ..keys[0]
            };
            assert!(st.cache.contains_key(&k), "neighbour {i} not prefetched");
        }
        assert!(st.cache_bytes <= 8 * tile + tile, "{}", st.cache_bytes);
    }

    #[test]
    fn replaced_fallbacks_become_evictable() {
        // Tiles of several coarser levels serve as fallbacks while zooming in; once the exact
        // tiles exist the fallbacks must not hold the cache above the cap.
        let sr = 8000.0;
        let x = sa_gen::white_noise(8000 * 60, 0.1, false, 22);
        let m = SonogramModel::new(x, sr, params(256, 16)).unwrap();
        let tile = 512 * 129 * 4 + 512 * 4;
        for (a, b) in [
            (0.0, 60.0),
            (20.0, 40.0),
            (26.0, 34.0),
            (28.0, 32.0),
            (29.0, 31.0),
        ] {
            settle(&m, a, b, 400.0);
            assert!(m.wait_idle(Duration::from_secs(10)));
        }
        m.set_cache_cap(3 * tile);
        // Zoom in: the exact level-0 tile is missing at first, coarse tiles are fallbacks.
        let v = m.tiles_for_view(30.05, 30.15, 400.0);
        assert_eq!(v.level, 0);
        assert!(v.missing > 0 && v.tiles.len() >= 4, "{}", v.tiles.len());
        // Let the worker finish without a new view request (no new protect_from).
        assert!(m.wait_idle(Duration::from_secs(10)));
        let st = m.shared.lock();
        assert!(
            st.cache_bytes <= 3 * tile,
            "fallbacks kept the cache over the cap: {} > {}",
            st.cache_bytes,
            3 * tile
        );
    }

    #[test]
    fn non_finite_views_queue_nothing() {
        let sr = 8000.0;
        let x = sa_gen::white_noise(8000 * 60, 0.1, false, 4);
        let m = SonogramModel::new(x, sr, params(256, 1)).unwrap();
        for (a, b) in [
            (0.0, f64::INFINITY),
            (f64::NEG_INFINITY, 1.0),
            (f64::NAN, 1.0),
            (2.0, 1.0),
        ] {
            let v = m.tiles_for_view(a, b, 500.0);
            assert_eq!((v.total, v.missing), (0, 0));
        }
        let v = m.tiles_for_view_2d(0.0, 1.0, 500.0, f64::NAN, 100.0, 300.0);
        assert_eq!(v.total, 0);
        assert!(!m.is_busy());
        assert!(m.level_at(f64::INFINITY, 0.0).is_none());
    }

    #[test]
    fn drop_does_not_block() {
        let sr = 48000.0;
        let x = sa_gen::white_noise(48000 * 60, 0.1, false, 3);
        let m = SonogramModel::new(x, sr, params(65536, 64)).unwrap();
        let _ = m.tiles_for_view(0.0, 60.0, 100_000.0);
        std::thread::sleep(Duration::from_millis(30));
        let t = Instant::now();
        drop(m);
        assert!(t.elapsed() < Duration::from_millis(50));
    }

    #[test]
    fn complex_and_empty_signals() {
        let sr = 8000.0;
        let x = sa_gen::complex_tone(sr, 8000, -1500.0, 1.0);
        let m = SonogramModel::new(x, sr, params(256, 256)).unwrap();
        settle(&m, 0.0, 1.0, 300.0);
        assert!(m.level_at(0.5, -1500.0).unwrap().abs() < 0.01);
        assert!(m.level_at(0.5, 1500.0).unwrap() < -60.0);
        let e: Samples = Vec::<f32>::new().into();
        let m = SonogramModel::new(e, sr, params(256, 256)).unwrap();
        let v = m.tiles_for_view(0.0, 1.0, 300.0);
        assert_eq!((v.total, v.missing, v.tiles.len()), (0, 0, 0));
        assert_eq!(v.progress(), 1.0);
        assert!(!m.is_busy());
    }

    #[test]
    fn notify_is_called() {
        let sr = 8000.0;
        let hits = Arc::new(AtomicU64::new(0));
        let x = sa_gen::tone(sr, 8000, 1000.0, 1.0, 0.0);
        let m = SonogramModel::new(x, sr, params(256, 256)).unwrap();
        let h = Arc::clone(&hits);
        m.set_notify(move || {
            h.fetch_add(1, Ordering::Relaxed);
        });
        settle(&m, 0.0, 1.0, 100.0);
        assert!(hits.load(Ordering::Relaxed) >= 1);
    }
}
