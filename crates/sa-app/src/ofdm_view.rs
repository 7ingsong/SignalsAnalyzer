//! OFDM window (M6, O-1…O-36), opened from the sonogram on the V × H selection.
//!
//! Tabs:
//! * **Find CT** — MinBr/MaxBr (or LS in samples), Symbols (red below 40), Find CT / Stop; the
//!   results table (sortable by Am or K; double-click opens the channel analysis); the
//!   triangle map (auto-scaled, only the positive part drawn, yellow LU marker on the rising
//!   side — click / drag to move it, ←/→ keys step it); stepping by counts and by symbols,
//!   the Symbols slider and the stability readout (O-5); the review monitor (1024 samples
//!   with a start slider, the CP of every symbol shaded, O-6).
//!   **Survey** (O-8, on at open): the spectrum of the Find CT window at a slider in LS of MinBr
//!   (Total LS / Current LS); the slider is the start of Find CT, which switches Survey off.
//!   "Centre on click" on the triangle map (O-9).
//! * **ADP** — block size, iterations; Br, channels, offset, LU/LG/LS, Shift, K (O-10, O-11);
//!   Set Params (Br, Shift, LU/LG into the document), Shift to the optimal position (new
//!   document), Use virtual shift.
//! * **Calculator K** — List of K with the Magic K matches highlighted, the reference table,
//!   the Shift/Br/K calculator, Resample to Fd = LS·Br (new document, Find CT + ADP repeated
//!   there, Br before/after compared) (O-20…O-23).
//! * **Channels** — FFT spectrum of the current symbol (click: the exact bin under the pointer,
//!   a channel or not, e.g. a preamble tone or a pilot outside the channels; the bars in dB
//!   relative to the strongest bin of the symbol, a level scale at the left, Alt + wheel /
//!   Alt + pinch zoom the levels, U-10; the red label gives the selected bin's level) with the channel
//!   strip (click: the nearest channel; ←/→, Home/End step the channels; double-click / click:
//!   the manual channel range CH_Up / CH_Down, O-38), absolute and relative constellations side by side (First / Last, Show / Break
//!   playback, O-39; Each /
//!   Start+), virtual shift, Sync to pilot, Auto (pilots or service symbols), modulation per
//!   channel and model
//!   A/B/C, channels × symbols matrix (O-30…O-36); symbol-by-symbol stepping (◀ ▶, PgUp/PgDn,
//!   wheel, O-37).
//!
//! All heavy work runs in background jobs; the triangle map / stability / spectra /
//! constellations are cached by the generation of the result they come from.

use std::sync::Arc;

use eframe::egui::{
    self, Color32, ColorImage, Pos2, Rect, RichText, Sense, Stroke, TextureHandle, Vec2,
};
use egui_plot::{Line, Plot, PlotPoints, VLine};
use sa_analysis::OpError;
use sa_analysis::ofdm::channels::{
    ChannelMod, MatrixKind, PilotSync, ShownSpectrum, SymbolGrid, SyncSource, alias_bound,
    pilot_sync_threshold, symbol_spectrum_shown,
};
use sa_analysis::ofdm::ct::{Stability, stability};
use sa_analysis::ofdm::{
    self, ChannelAnalysis, ChannelParams, CtCandidate, CtParams, CtResult, KList, KListParams,
    OfdmAdpParams, OfdmAdpResult, Prepared, TriangleMap, kcalc,
};
use sa_analysis::ofdm_survey::{
    DEFAULT_SURVEY_FFT, SURVEY_FFT_SIZES, SurveyLayout, survey_spectrum,
};
use sa_core::{Complex32, DocId, Selection, Signal};
use sa_dsp::spectrum::PowerSpectrum;
use sa_jobs::{JobHandle, JobOutcome};

use crate::plot_cursor::{PlotDrag, PlotHit};
use crate::plot_util::{HZ_DEC, Wheel, clamp_range, fmt_freq, fmt_hz, nav_range};

const YELLOW: Color32 = Color32::from_rgb(250, 210, 50);
const GREEN: Color32 = Color32::from_rgb(90, 220, 110);
const RED: Color32 = Color32::from_rgb(240, 80, 70);
const AMBER: Color32 = Color32::from_rgb(255, 170, 40);
const CYAN: Color32 = Color32::from_rgb(110, 210, 255);
const MAGENTA: Color32 = Color32::from_rgb(240, 70, 240);
/// Samples of the review monitor (O-6).
pub const REVIEW_LEN: usize = 1024;
/// Most matrix columns drawn (symbols are decimated beyond).
const MATRIX_COLS: usize = 1200;

/// Actions for the app.
#[derive(Debug, Clone, PartialEq)]
pub enum OfdmAction {
    /// Write the ADP results into the document's parameters (G-5).
    SetParams {
        br: f64,
        shift: f64,
        info: sa_core::OfdmInfo,
        carrier: f64,
    },
    /// Shift the document by `hz` (new document) and open an OFDM window on it.
    Shift { hz: f64, br_before: f64 },
    /// Resample the document to `sr` (new document) and repeat the analysis there; ADP then
    /// assumes `assume_k` (a Magic K row) for its fine frequency stage.
    Resample {
        sr: f64,
        br_before: f64,
        assume_k: Option<(u64, u64)>,
    },
}

/// Level scale of the Channels spectrum (O-30): the bars as linear amplitude relative to the
/// strongest bin of the shown symbol (SA's look, the default) or in dB relative to it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum SpecScale {
    /// Amplitude / the strongest bin's amplitude, shown in % (0…100).
    #[default]
    Linear,
    /// Power in dB re the strongest bin (the top 60 dB at full view).
    Db,
}

/// Tabs of the window.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Tab {
    FindCt,
    Adp,
    CalcK,
    Channels,
}

/// What to run automatically once the previous step finished (screenshot mode, follow-up
/// windows after Resample / Shift).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Auto {
    None,
    FindCt,
    Adp,
    Channels,
}

type Job<T> = Option<JobHandle<Result<T, String>>>;
/// Identity of the analysis an ADP result was computed for: prepared-signal generation (a
/// new fragment), Find CT generation (a new search), and the candidate's (LU, LS). A result
/// whose key is not the current one is stale.
type AdpKey = (u64, u64, usize, usize);

/// Key of the accumulated constellation points (O-39): channel generation, bin, Each, Start+,
/// First, Equalised (O-42).
type AccKey = (u64, i64, usize, usize, usize, bool);
/// Key of a playback / shown-up-to state: [`AccKey`] and Last (another key restarts it).
type PlayKey = (AccKey, usize);
/// Points of every symbol of a channel, keyed by (channel generation, bin, Equalised): the
/// absolute box's (equalised or not, O-42) and the plain values of the relative box.
type ChanPts = ((u64, i64, bool), Arc<[Complex32]>, Arc<[Complex32]>);
/// The scattered pilots found (O-43): spacing, shift per symbol, cycle, carriers and level;
/// `None` without scattered pilots.
fn scattered_text(a: &ChannelAnalysis) -> Option<String> {
    let s = a.scattered.as_ref()?;
    Some(format!("Scattered pilots: {}", s.describe()))
}

/// Key of the EVM read-out of the selected channel: (channel generation, bin, First, Last,
/// Equalised).
type EvmKey = (u64, i64, usize, usize, bool);
/// Largest Each of the constellation field (O-32).
const MAX_EACH: usize = 64;
/// Default playback speed, symbols shown per second: SA's pace (its Show runs at about
/// 270…320 symbols/s, read off the Current LS counter in a recording of SA).
pub const DEFAULT_PLAY_SPEED: f64 = 300.0;
/// Highest playback speed, symbols per second (at 60 frames/s [`MAX_PLAY_STEP`] allows
/// 18 000).
pub const MAX_PLAY_SPEED: f64 = 5000.0;
/// Most symbols added in one frame (a slow frame does not stall the UI).
const MAX_PLAY_STEP: usize = 300;

/// Points of the two constellation boxes (O-39) over the symbols of `key` up to `upto`,
/// appended incrementally while `upto` grows.
#[derive(Debug, Clone, Default)]
struct AccPoints {
    key: Option<AccKey>,
    /// Last symbol included.
    upto: usize,
    abs: Vec<Complex32>,
    rel: Vec<Complex32>,
}

/// A running playback (O-39).
#[derive(Debug, Clone, Copy, PartialEq)]
struct Play {
    /// Last symbol shown.
    pos: usize,
    /// Fraction of a symbol not yet shown.
    acc: f64,
    /// Input time of the last advance, s.
    t: Option<f64>,
    /// egui frame of the last advance: a gap (the window was not drawn) pauses the clock.
    frame: u64,
}

/// First symbol `j ≥ k` with `j ≡ start_plus (mod each)` (O-32).
fn next_visited(k: usize, each: usize, start_plus: usize) -> usize {
    let e = each.max(1);
    k + (start_plus % e + e - k % e) % e
}

/// Key of the triangle map cache.
type TriKey = (u64, usize, usize, u64, usize, usize);

/// Session state of an OFDM window (E-5): the tab, the parameters of every stage and the
/// selected (LU, LG) candidate; Find CT / ADP / Channels results are recomputed on demand.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct OfdmState {
    sel: Selection,
    tab: Tab,
    ct: CtParams,
    ls_in_samples: bool,
    sort_by_k: bool,
    cand: Option<CtCandidate>,
    tri_start: usize,
    tri_symbols: usize,
    step: usize,
    marker: Option<f64>,
    /// Older sessions (before O-39): all symbols; ignored when `const_first` is stored.
    #[serde(default)]
    const_all: bool,
    #[serde(default)]
    const_span: usize,
    review_start: usize,
    adp_block: usize,
    adp_iterations: usize,
    br_before: Option<f64>,
    assume_k: Option<(u64, u64)>,
    k_br: f64,
    k_shift: f64,
    k_tol: f64,
    k_by_k: bool,
    calc_shift: f64,
    calc_br: f64,
    calc_k: f64,
    calc_use_k: bool,
    calc_n: usize,
    chp: Option<ChannelParams>,
    cur_symbol: usize,
    sel_bin: Option<i64>,
    relative: bool,
    each: usize,
    start_plus: usize,
    /// 0 amplitude, 1 phase, 2 relative phase.
    matrix: u8,
    /// Survey mode (O-8); `None` in sessions saved before it: on without a candidate.
    #[serde(default)]
    survey: Option<bool>,
    /// FFT size of the survey spectrum (0 in older sessions: the default).
    #[serde(default)]
    survey_fft: usize,
    /// A click on the triangle map centres the clicked point (O-9).
    #[serde(default)]
    tri_follow: bool,
    /// Start of the Find CT search that produced the candidate (its apex is relative to it).
    #[serde(default)]
    ct_start: usize,
    /// Manual channel range (O-38).
    #[serde(default)]
    ch_range: Option<ChRange>,
    /// First / Last symbol of the constellations (O-39; `None`: the current / last symbol).
    #[serde(default)]
    const_first: Option<usize>,
    #[serde(default)]
    const_last: Option<usize>,
    /// Playback speed, symbols per second (0 in older sessions: the default).
    #[serde(default)]
    play_speed: f64,
    #[serde(default)]
    play_loop: bool,
    /// Level scale of the symbol spectrum (Linear in older sessions: SA's look).
    #[serde(default)]
    spec_scale: SpecScale,
    /// Channels from the start of the selection (O-41; off in older sessions: from the start
    /// of the search).
    #[serde(default)]
    ch_from_sel: bool,
    /// Equalised absolute constellation (O-42; off in older sessions).
    #[serde(default)]
    equalised: bool,
    /// A typed virtual shift used as the reference of Sync / Auto (O-33; none in older
    /// sessions: ADP's).
    #[serde(default)]
    typed_ref: Option<f64>,
    /// Point style of the constellation boxes (O-44; Density in older sessions).
    #[serde(default)]
    const_style: ConstStyle,
}

pub use crate::point_style::{ConstStyle, PointStyle};

/// Points of the constellation boxes (O-44): `pts` mapped into `rect` (±`range` on both
/// axes) in `style` (the shared [`crate::point_style::draw_points`], every point).
fn draw_points(
    painter: &egui::Painter,
    rect: Rect,
    range: f32,
    pts: &[Complex32],
    style: ConstStyle,
) {
    crate::point_style::draw_points(
        painter,
        rect,
        range,
        pts,
        style,
        Color32::from_rgb(120, 230, 255),
        usize::MAX,
    );
}

/// Manual channel range of the symbol spectrum (O-38), as SA's CH_Up / CH_Down: the first
/// line (a double-click; magenta while alone, red with the second) and the second line (a
/// click; yellow), in signed bins of the analysis with FFT size `lu`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ChRange {
    /// LU of the analysis the bins belong to (another LU clears the range).
    pub lu: usize,
    /// First line (double-click).
    pub first: i64,
    /// Second line (click), if set.
    pub second: Option<i64>,
}

impl ChRange {
    /// `(CH_Down, CH_Up)`: the lower and the higher line (both the first line while alone).
    pub fn down_up(&self) -> (i64, i64) {
        let b = self.second.unwrap_or(self.first);
        (self.first.min(b), self.first.max(b))
    }
}

/// SA's read-out lines of a manual channel range (O-38) with bin spacing `shift` and the
/// virtual shift `offset` (the channel frequencies of the spectrum): `CH_Up = n, Freq = f`,
/// `CH_Down = n, Freq = f`, `CH_Sel = Up − Down + 1, dFreqs = (Up − Down)·shift`. Without a
/// range: zeros, CH_Sel = 1.
fn ch_range_text(r: Option<&ChRange>, shift: f64, offset: f64) -> [String; 3] {
    let f = |b: i64| fmt_freq(b as f64 * shift + offset, HZ_DEC);
    match r.map(ChRange::down_up) {
        Some((down, up)) => [
            format!("CH_Up = {up}, Freq = {}", f(up)),
            format!("CH_Down = {down}, Freq = {}", f(down)),
            format!(
                "CH_Sel = {}, dFreqs = {}",
                up - down + 1,
                fmt_freq((up - down) as f64 * shift, HZ_DEC)
            ),
        ],
        None => [
            "CH_Up = 0, Freq = 0".into(),
            "CH_Down = 0, Freq = 0".into(),
            "CH_Sel = 1, dFreqs = 0".into(),
        ],
    }
}

/// An OFDM window.
pub struct OfdmWin {
    pub id: u64,
    pub doc: DocId,
    pub title: String,
    pub open: bool,
    signal: Signal,
    sel: Selection,
    pub tab: Tab,
    auto: Auto,
    prep: Option<Arc<Prepared>>,
    prep_gen: u64,
    prep_job: Job<Arc<Prepared>>,
    error: Option<String>,
    status: Option<String>,
    // Find CT.
    pub ct: CtParams,
    ls_in_samples: bool,
    ct_job: Job<CtResult>,
    ct_result: Option<CtResult>,
    ct_elapsed: Option<f64>,
    ct_started: Option<std::time::Instant>,
    sort_by_k: bool,
    /// The candidate of the triangle map / ADP / channels.
    pub cand: Option<CtCandidate>,
    tri_start: usize,
    tri_symbols: usize,
    step: usize,
    /// LU marker: FFT start within the symbol, samples from `tri_start` (mod LS).
    marker: Option<f64>,
    tri_cache: Option<TriValue>,
    /// Background job of the triangle map (one at a time; a job of an outdated key is
    /// cancelled and the current key starts when it ends).
    tri_job: Job<TriValue>,
    /// Key of the running triangle job.
    tri_job_key: Option<TriKey>,
    /// Exact LS of the candidate for the stability (ADP refinement), computed once per key.
    exact_ls: Option<ExactLs>,
    /// Start sample of the Find CT search that produced `ct_result` (candidate apexes are
    /// relative to it).
    ct_start: usize,
    /// Set the LU marker from the next triangle map (candidate without a known apex).
    marker_from_tri: bool,
    /// Generation of the Find CT result (bumped by every finished search): an ADP result of
    /// an earlier search is stale even for a candidate with the same (LU, LS).
    ct_gen: u64,
    /// Key of the analysis the shown [`OfdmWin::adp`] result was computed for.
    adp_key: Option<AdpKey>,
    /// Channel parameters an ADP result put into [`OfdmWin::chp`] (`set_adp`, Use virtual
    /// shift): while `chp` still holds them (edits, Sync / Auto change them), dropping that
    /// result as stale resets `chp` too.
    chp_from_adp: Option<ChannelParams>,
    /// LU / LG from the document's parameters, applied once the signal is prepared.
    prefill: Option<sa_core::OfdmInfo>,
    /// Triangle map scale, samples per pixel (`None` = auto).
    tri_spp: Option<f32>,
    /// Triangle map pan, samples from the apex-centred view (the map is circular, U-10).
    tri_pan: f64,
    /// (prep, LU, LG, LS) of the triangle `tri_pan` belongs to: a new triangle of another
    /// symbol starts centred on its apex again (stepping the start keeps the pan, O-5).
    tri_shape: Option<(u64, usize, usize, u64)>,
    /// The review plot's full-view button was pressed (U-3).
    review_full: bool,
    /// Buffers of the review plot's sinc reconstruction (U-9).
    review_sinc: crate::plot_util::SincScratch,
    /// First symbol of the constellations (O-39); `None`: the current symbol.
    const_first: Option<usize>,
    /// Last symbol of the constellations; `None`: the last analysed symbol.
    const_last: Option<usize>,
    /// Playback speed, symbols shown per second.
    play_speed: f64,
    /// Playback starts again at First after Last.
    play_loop: bool,
    /// The running playback.
    playing: Option<Play>,
    /// The constellations show First..=k (playing, stopped by Break, `play_to`) for this
    /// key; `None`: First..=Last.
    shown: Option<(PlayKey, usize)>,
    /// `play_to` screenshot key: show the state after playing up to this symbol.
    play_to: Option<usize>,
    /// O-45: a committed change of the virtual shift during a Loop playback waits for the
    /// running channel analysis to end (at most one pending rerun, at the latest shift).
    loop_rerun: bool,
    /// Heights of the Channels tab's wrapped rows (GitHub #49): they never shrink while the
    /// width stays, so a row that wraps on some symbols does not move the graphs.
    row_h: [StableRow; ROWS],
    /// Points of every symbol of the selected channel (generation, bin, Equalised).
    chan_pts: Option<ChanPts>,
    /// Equalised absolute constellation (O-42): the values divided by a running per-channel
    /// gain (pilot track / blind track and decisions), the QAM grid axis-aligned.
    pub equalised: bool,
    /// EVM of the selected channel over First…Last in the shown mode (O-42).
    evm_cache: Option<(EvmKey, Option<f64>)>,
    /// Points of the two boxes accumulated so far.
    acc_pts: AccPoints,
    review_start: usize,
    // ADP.
    adp_block: usize,
    adp_iterations: usize,
    /// The running ADP; the result carries the key of the analysis it was started for.
    adp_job: Job<(AdpKey, OfdmAdpResult)>,
    pub adp: Option<OfdmAdpResult>,
    /// Br of the parent document's analysis (follow-up windows after Resample / Shift).
    pub br_before: Option<f64>,
    /// K assumed by ADP's fine stage (a Magic K row picked, or typed); `None` by default.
    pub assume_k: Option<(u64, u64)>,
    /// Text of the "Assume K" field.
    assume_k_text: String,
    // Calculator K.
    k_br: f64,
    k_shift: f64,
    k_tol: f64,
    k_list: Option<KList>,
    k_by_k: bool,
    k_selected: Option<usize>,
    /// Run List of K when ADP finishes.
    k_auto: bool,
    /// Apply Auto (pilots / service symbols; blind without them, O-42) once to the next channel
    /// result (screenshot mode; Auto from a shift off ADP's, after the analysis at ADP's shift).
    auto_correct_once: bool,
    /// Auto (blind)'s retry at the reference is running: the parameters to go back to when it
    /// fails too (a failed blind Auto does not move the user's shift, O-42).
    blind_retry_from: Option<ChannelParams>,
    /// (channels, pilots) of the last channel result at a virtual shift within the alias bound
    /// of ADP's (O-33: the warning of a shift off the grid names a changed layout).
    ref_layout: Option<(usize, usize)>,
    /// A virtual shift the user typed: the reference of Sync / Auto instead of ADP's (O-33),
    /// until the next ADP result, a new selection or Reset to ADP shift.
    typed_ref: Option<f64>,
    /// `typed_ref` came from a restored session: kept through the restore's preparation.
    typed_restored: bool,
    /// Jobs of this window that ended since the app last looked (busy indicator, O-44).
    pub(crate) ended: Vec<(u64, crate::busy::Finish)>,
    /// Point style of the constellation boxes (O-44).
    pub const_style: ConstStyle,
    /// Start the channel analysis from the triangle (LU marker) once the map of the current
    /// key is ready (screenshot mode, as a double-click on the candidate).
    ch_from_tri: bool,
    calc_shift: f64,
    calc_br: f64,
    calc_k: f64,
    calc_use_k: bool,
    calc_n: usize,
    // Channels.
    pub chp: Option<ChannelParams>,
    ch_job: Job<Arc<ChannelAnalysis>>,
    ch: Option<Arc<ChannelAnalysis>>,
    /// LU and channels of the last result dropped by a failed run ([`OfdmWin::clear_channels`]):
    /// the next result keeps a non-channel bin only against them (O-38).
    dropped_ch: Option<(usize, Vec<i64>)>,
    ch_gen: u64,
    cur_symbol: usize,
    sel_bin: Option<i64>,
    relative: bool,
    each: usize,
    start_plus: usize,
    matrix_kind: MatrixKind,
    /// The shown spectrum of the current symbol (O-30), on the channel grid or its own.
    spec_cache: Option<((u64, usize), ShownSpectrum)>,
    /// Textures of the two boxes (absolute, relative) of `(key, upto)`.
    pts_tex: Option<((AccKey, usize), [TextureHandle; 2])>,
    /// Values of the matrix of `(generation, kind)` (O-40: textures of zoomed windows).
    matrix_data: Option<MatrixData>,
    /// Matrix texture of `(generation, kind, first symbol, end symbol)`.
    matrix_tex: Option<((u64, u8, usize, usize), TextureHandle)>,
    /// Visible symbol range of the matrix (symbol `k` spans `k…k + 1`); `None` = all symbols
    /// (O-40).
    sym_view: Option<(f64, f64)>,
    /// Drag over the matrix in progress: `(channel generation, symbol under the press)`
    /// (O-40: a horizontal drag sets First and Last).
    mx_drag: Option<(u64, usize, f32)>,
    /// Preparation generation of the running channel job and of the shown result (O-41: the
    /// symbol indices follow a new start of the same grid only on the same prepared signal).
    ch_job_prep: u64,
    ch_prep: Option<u64>,
    /// Channels from the start of the selection instead of the start of the search, with the
    /// same LU / LG / LS, timing and offset (O-41).
    pub ch_from_sel: bool,
    /// Visible channel range of the spectrum and the matrix in bin coordinates (bin `b` spans
    /// `b ± 0.5`); `None` = all channels (U-11).
    ch_view: Option<(f64, f64)>,
    /// Visible level range (Y) of the spectrum relative to the strongest bin of the shown
    /// symbol in the units of `spec_scale` (dB or %), inside [`spec_y_full`]; `None` = the
    /// whole range (U-10). Kept across symbol stepping and playback, reset with the channel
    /// view and when the scale changes.
    ch_yview: Option<(f64, f64)>,
    /// Level scale of the spectrum (O-30): Linear (SA's look) or dB.
    spec_scale: SpecScale,
    /// Screen rectangles of the last Channels tab frame (pointer tests, U-11).
    ch_rects: ChRects,
    /// Session restore: the candidate to select once the signal is prepared.
    restore_cand: Option<CtCandidate>,
    /// Session restore: the LU marker to put back once that candidate is selected (E-5).
    restore_marker: Option<f64>,
    /// Manual channel range of the symbol spectrum (O-38).
    pub ch_range: Option<ChRange>,
    /// Bin under the last click in the spectrum: a double-click's first line goes there (its
    /// first click may have scrolled a zoomed view to the selected channel).
    last_click_bin: Option<i64>,
    // Survey (O-8).
    /// Survey mode: the Find CT tab shows the spectrum of the Find CT window at the slider
    /// (the start of the search, `ct.start`) instead of the triangle; on at open, Find CT
    /// switches it off.
    pub survey: bool,
    /// FFT size (SizeFFT) of the survey spectrum.
    survey_fft: usize,
    /// Survey spectrum of `(prep generation, document range, FFT size)`.
    survey_cache: Option<(SurveyKey, Result<PowerSpectrum, String>)>,
    /// Unused part of trackpad scrolling of the survey slider (steps, O-8).
    survey_wheel: f32,
    /// Screen rectangle of the survey slider row (wheel, tests).
    survey_row: Rect,
    /// Unused part of trackpad scrolling of the symbol stepping (steps, O-37).
    sym_wheel: f32,
    /// A click on the triangle map centres the clicked point (O-9; off by default).
    tri_follow: bool,
    /// Rotation of the whole (circular) triangle map, samples (O-9 in the full view).
    tri_rot: f64,
    /// Screen rectangle of the triangle map (tests).
    tri_rect: Rect,
}

/// Matrix values of `(channel generation, kind)`.
type MatrixData = ((u64, u8), Arc<Vec<f32>>);

/// Key of the survey spectrum cache: preparation generation, document range, FFT size.
type SurveyKey = (u64, (usize, usize), usize);

impl std::fmt::Debug for OfdmWin {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OfdmWin")
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
}

/// Status line of a Sync to pilot / Auto correction, with its warning (an assumption the
/// data do not settle).
fn sync_status(what: &str, s: &sa_analysis::ofdm::channels::PilotSync) -> String {
    let mut t = format!("{what}: {:+.4} Hz, LS {:.4}", s.residual_hz, s.ls);
    if let Some(w) = &s.warning {
        t.push_str(&format!(" — {w}"));
    }
    t
}

/// Auto works blind (O-42): no pilots and no service symbols to correct from.
fn auto_is_blind(a: &ChannelAnalysis) -> bool {
    a.pilots.is_empty() && a.service.is_none()
}

/// Reference of the virtual shift for Sync to pilot / Auto (O-33 / O-36 / O-42): ADP's offset
/// for the analysed LU / LG and the alias bound around it ([`alias_bound`]: 3× ADP's k = 2
/// uncertainty, at least 5 % of the spacing); or a shift the user typed (ADP biased or on a
/// wrong lattice branch: its uncertainty covers only the fine estimate) ± 5 % of the spacing,
/// until the next ADP run or Reset to ADP shift.
#[derive(Debug, Clone, Copy, PartialEq)]
struct ShiftRef {
    offset_hz: f64,
    bound_hz: f64,
    /// The reference is a typed shift (else ADP's).
    typed: bool,
}

impl ShiftRef {
    /// Name of the reference in the status line / warning.
    fn name(&self) -> &'static str {
        if self.typed {
            "the typed shift"
        } else {
            "ADP's"
        }
    }
}

impl ShiftRef {
    /// Distance of `offset` from the reference, when beyond the bound.
    fn off_by(&self, offset: f64) -> Option<f64> {
        let d = offset - self.offset_hz;
        (d.abs() > self.bound_hz).then_some(d)
    }
}

/// Outcome of Sync to pilot / Auto.
#[derive(Debug)]
enum Fix {
    /// Apply the correction; the status name.
    Apply(PilotSync, String),
    /// Nothing changed: the status line says why.
    Refused(String),
    /// No pilots / service symbols to correct from (Auto).
    Nothing,
}

/// Apply `s` unless it leaves the shift beyond the reference's bound (an alias: a Sync on a
/// rotating channel, a pilot model 7.5 Hz off, the M-th power Br/M off).
fn guard_fix(s: PilotSync, what: String, rf: Option<ShiftRef>, a: &ChannelAnalysis) -> Fix {
    if let Some(r) = rf
        && let Some(d) = r.off_by(s.offset_hz)
    {
        return Fix::Refused(format!(
            "{what}: correction {:+.4} Hz refused — the shift {:+.4} Hz would lie {d:+.2} Hz off \
             {} {:+.4} Hz (beyond ±{:.3} Hz; the rotation is known only modulo Br, so this \
             is an alias); kept {:+.4} Hz",
            s.residual_hz,
            s.offset_hz,
            r.name(),
            r.offset_hz,
            r.bound_hz,
            a.params.offset_hz
        ));
    }
    Fix::Apply(s, what)
}

/// Status of a blind correction the M-th power refused (O-42); `whose`: "the channel's" or
/// "the data channels'".
fn blind_refusal(what: &str, whose: &str) -> String {
    format!(
        "{what}: {whose} M-th power is not coherent: no identified PSK / QAM, too noisy, or \
         the residual offset too large (about ±Br/(18·M) for QPSK / 16-QAM, ±Br/(28·M) for \
         64-QAM) — run Find CT / ADP or correct the offset coarsely first"
    )
}

/// The Auto correction (O-36 from the pilots / service symbols, the alias and pilot model
/// nearest the reference; O-42 blind from the data channels without them), guarded by the
/// reference ([`guard_fix`]).
fn auto_fix(a: &ChannelAnalysis, rf: Option<ShiftRef>) -> Fix {
    if auto_is_blind(a) {
        match a.blind_correct() {
            Some(b) => guard_fix(b.sync, format!("Auto (blind, M = {})", b.m), rf, a),
            None => Fix::Nothing,
        }
    } else {
        match a.auto_correct_near(rf.map(|r| r.offset_hz)) {
            Some(s) => guard_fix(s, "Auto".to_string(), rf, a),
            None => Fix::Nothing,
        }
    }
}

/// Sync of the selected bin works blind (O-42): no pilots, and the bin is a data channel
/// (not one identified as a pilot or a carrier, nor the DC carrier: those sync to
/// themselves, O-33).
fn sync_is_blind(a: &ChannelAnalysis, sel: Option<i64>) -> bool {
    sel.is_some_and(|b| a.sync_source(b) == SyncSource::Blind)
}

/// Sync to pilot of the selected bin `b` (O-33): a pilot, carrier or other coherent bin syncs
/// to itself, a data channel to the nearest pilot (its own rotation is the data's), or blind
/// from its M-th power without pilots (O-42); guarded by the reference ([`guard_fix`]). A bin
/// that is not coherent changes nothing.
fn sync_fix(a: &ChannelAnalysis, b: i64, rf: Option<ShiftRef>) -> Fix {
    let reference = rf.map(|r| r.offset_hz);
    match a.sync_source(b) {
        SyncSource::Blind => match a.blind_sync_channel(b) {
            Some(s) => guard_fix(s.sync, format!("Synced (blind, M = {})", s.m), rf, a),
            None => Fix::Refused(blind_refusal("Synced (blind)", "the channel's")),
        },
        SyncSource::NearestPilot { pilot } => match a.sync_to_pilot_near(pilot, reference) {
            Some(s) => guard_fix(
                s,
                format!("Synced to pilot bin {pilot} (bin {b} is a data channel)"),
                rf,
                a,
            ),
            None => Fix::Refused(format!(
                "Sync to pilot: the pilot in bin {pilot} has too few symbols; offset unchanged"
            )),
        },
        // A coherent tone off the channels (a preamble tone, a neighbour transmission) may
        // lie anywhere: its own rotation (the smallest residual), not guarded, with a note.
        SyncSource::Tone(b) => match a.sync_to_tone(b) {
            Some(s) => {
                let what = match rf.and_then(|r| r.off_by(s.offset_hz).map(|d| (r, d))) {
                    Some((r, d)) => format!(
                        "Synced (bin {b}, {d:+.2} Hz off {} {:+.4} Hz: this tone is not on \
                             the channels' grid)",
                        r.name(),
                        r.offset_hz
                    ),
                    None => "Synced".to_string(),
                };
                Fix::Apply(s, what)
            }
            None => incoherent(a, b),
        },
        SyncSource::Pilot(b) => match a.sync_to_pilot_near(b, reference) {
            Some(s) => guard_fix(s, "Synced".to_string(), rf, a),
            None => incoherent(a, b),
        },
    }
}

/// Status of a Sync to pilot on a bin that is not coherent (the threshold for its number of
/// values, as [`ChannelAnalysis::sync_to_pilot_near`] tests it).
fn incoherent(a: &ChannelAnalysis, b: i64) -> Fix {
    let n = a.channel(b).len();
    let c = a.bin_coherence(b).unwrap_or(0.0);
    let t = pilot_sync_threshold(n);
    Fix::Refused(format!(
        "Sync to pilot: bin {b} is not coherent (peak coherence {c:.2} < {t:.2}): not a pilot \
         or a tone; offset unchanged"
    ))
}

/// [`ofdm::analyze_channels`] on the symbols from sample `from` on (O-8): the analysis runs on
/// the whole `z` from the first symbol whose FFT window starts at `from` or later (the samples
/// before only feed the interpolation of a fractional grid, O-41), so the result reads as an
/// analysis of `z`. The phase origin (`p.phase_origin`, in `z` coordinates) is kept, whatever
/// `from` is (O-41); the result's parameters are `p`.
fn channels_from(
    z: &[Complex32],
    sr: f64,
    real: bool,
    p: &ChannelParams,
    from: usize,
    progress: sa_dsp::progress::Progress<'_>,
) -> Result<ChannelAnalysis, OpError> {
    let mut q = *p;
    q.first_sample = from.min(z.len()) as f64;
    let mut a = ofdm::analyze_channels(z, sr, real, &q, progress)?;
    a.params.first_sample = p.first_sample;
    Ok(a)
}

/// Map an analysis result to the job value (cancellation → job cancelled).
fn job_value<T>(r: Result<T, OpError>) -> Result<Result<T, String>, sa_jobs::Cancelled> {
    match r {
        Ok(v) => Ok(Ok(v)),
        Err(OpError::Cancelled) => Err(sa_jobs::Cancelled),
        Err(OpError::Invalid(m)) => Ok(Err(m)),
    }
}

/// State of a job after polling.
enum Taken<T> {
    /// Finished with a result or an error (failure / panic).
    Done(Result<T, String>),
    /// Stopped by the user.
    Cancelled,
    /// Running, or no job.
    Pending,
}

/// Take a finished job's outcome.
/// Take a finished job's outcome; its end is logged in `ended` for the busy indicator
/// (O-44: `(job id, how it ended)`, drained by the app).
fn take<T>(job: &mut Job<T>, ended: &mut Vec<(u64, crate::busy::Finish)>) -> Taken<T> {
    let Some(o) = job.as_mut().and_then(|j| j.take_result()) else {
        return Taken::Pending;
    };
    let id = job.as_ref().map_or(0, |j| j.id());
    let cancelled = job.as_ref().is_some_and(|j| j.is_cancel_requested());
    *job = None;
    let t = match o {
        JobOutcome::Done(r) => Taken::Done(r),
        JobOutcome::Panicked(m) => Taken::Done(Err(format!("internal error: {m}"))),
        JobOutcome::Cancelled => Taken::Cancelled,
    };
    use crate::busy::Finish;
    ended.push((
        id,
        match &t {
            _ if cancelled => Finish::Cancelled,
            Taken::Done(Ok(_)) => Finish::Done,
            Taken::Done(Err(m)) => Finish::Failed(m.clone()),
            Taken::Cancelled | Taken::Pending => Finish::Cancelled,
        },
    ));
    t
}

/// Largest `symbols × LS` of the triangle map / stability (samples per evaluation).
const MAX_TRI_SAMPLES: usize = 4_000_000;

/// Triangle map and stability of a key (computed in a job).
type TriValue = (
    TriKey,
    Option<TriangleMap>,
    Option<Stability>,
    Option<ExactLs>,
);

/// Key of the exact-LS cache: preparation generation, LU, LG, the starting LS (`ls_frac`).
type ExactKey = (u64, usize, usize, u64);
/// Exact LS of a candidate from the ADP Br refinement (`None`: ADP gave none).
type ExactLs = (ExactKey, Option<f64>);

fn running<T>(job: &Job<T>) -> Option<f32> {
    job.as_ref().map(|j| j.progress())
}

impl OfdmWin {
    /// New window on the V × H selection of `signal`; prepares the analytic signal.
    pub fn new(id: u64, doc: DocId, title: &str, signal: Signal, sel: Selection) -> OfdmWin {
        let mut w = OfdmWin {
            id,
            doc,
            title: format!("OFDM: {title}"),
            open: true,
            signal,
            sel,
            tab: Tab::FindCt,
            auto: Auto::None,
            prep: None,
            prep_gen: 0,
            prep_job: None,
            error: None,
            status: None,
            ct: CtParams::default(),
            ls_in_samples: false,
            ct_job: None,
            ct_result: None,
            ct_elapsed: None,
            ct_started: None,
            sort_by_k: false,
            cand: None,
            tri_start: 0,
            tri_symbols: ofdm::DEFAULT_SYMBOLS,
            step: 1,
            marker: None,
            tri_cache: None,
            tri_job_key: None,
            exact_ls: None,
            tri_job: None,
            ct_start: 0,
            marker_from_tri: false,
            ct_gen: 0,
            adp_key: None,
            chp_from_adp: None,
            prefill: None,
            tri_spp: None,
            tri_pan: 0.0,
            tri_shape: None,
            review_full: false,
            review_sinc: crate::plot_util::SincScratch::default(),
            const_first: None,
            const_last: None,
            play_speed: DEFAULT_PLAY_SPEED,
            play_loop: false,
            playing: None,
            shown: None,
            play_to: None,
            chan_pts: None,
            equalised: false,
            evm_cache: None,
            acc_pts: AccPoints::default(),
            review_start: 0,
            adp_block: 25,
            adp_iterations: 3,
            adp_job: None,
            adp: None,
            br_before: None,
            assume_k: None,
            assume_k_text: String::new(),
            k_br: 0.0,
            k_shift: 0.0,
            k_tol: 0.003,
            k_list: None,
            k_by_k: false,
            k_selected: None,
            k_auto: false,
            auto_correct_once: false,
            blind_retry_from: None,
            ref_layout: None,
            typed_ref: None,
            typed_restored: false,
            ended: Vec::new(),
            const_style: ConstStyle::default(),
            ch_from_tri: false,
            calc_shift: 0.0,
            calc_br: 0.0,
            calc_k: 0.25,
            calc_use_k: false,
            calc_n: 16,
            chp: None,
            ch_job: None,
            ch: None,
            dropped_ch: None,
            ch_gen: 0,
            cur_symbol: 0,
            sel_bin: None,
            relative: false,
            each: 1,
            start_plus: 0,
            matrix_kind: MatrixKind::Amplitude,
            spec_cache: None,
            pts_tex: None,
            matrix_data: None,
            matrix_tex: None,
            sym_view: None,
            mx_drag: None,
            ch_job_prep: 0,
            ch_prep: None,
            ch_from_sel: false,
            ch_view: None,
            ch_yview: None,
            spec_scale: SpecScale::default(),
            ch_rects: ChRects::default(),
            loop_rerun: false,
            row_h: [StableRow::default(); ROWS],
            restore_cand: None,
            restore_marker: None,
            ch_range: None,
            last_click_bin: None,
            survey: true,
            survey_fft: DEFAULT_SURVEY_FFT,
            survey_cache: None,
            survey_wheel: 0.0,
            survey_row: Rect::NOTHING,
            sym_wheel: 0.0,
            tri_follow: false,
            tri_rot: 0.0,
            tri_rect: Rect::NOTHING,
        };
        w.start_prepare();
        w
    }

    /// Settings a session stores ([`OfdmState`]).
    pub fn session_state(&self) -> OfdmState {
        OfdmState {
            sel: self.sel,
            tab: self.tab,
            ct: self.ct,
            ls_in_samples: self.ls_in_samples,
            sort_by_k: self.sort_by_k,
            cand: self.cand.or(self.restore_cand),
            tri_start: self.tri_start,
            tri_symbols: self.tri_symbols,
            step: self.step,
            marker: self.marker,
            const_all: false,
            const_span: 0,
            review_start: self.review_start,
            adp_block: self.adp_block,
            adp_iterations: self.adp_iterations,
            br_before: self.br_before,
            assume_k: self.assume_k,
            k_br: self.k_br,
            k_shift: self.k_shift,
            k_tol: self.k_tol,
            k_by_k: self.k_by_k,
            calc_shift: self.calc_shift,
            calc_br: self.calc_br,
            calc_k: self.calc_k,
            calc_use_k: self.calc_use_k,
            calc_n: self.calc_n,
            chp: self.chp,
            cur_symbol: self.cur_symbol,
            sel_bin: self.sel_bin,
            relative: self.relative,
            each: self.each,
            start_plus: self.start_plus,
            matrix: match self.matrix_kind {
                MatrixKind::Amplitude => 0,
                MatrixKind::Phase => 1,
                MatrixKind::RelPhase => 2,
            },
            survey: Some(self.survey),
            survey_fft: self.survey_fft,
            tri_follow: self.tri_follow,
            ct_start: self.ct_start,
            ch_range: self.ch_range,
            const_first: self.const_first,
            const_last: self.const_last,
            play_speed: self.play_speed,
            play_loop: self.play_loop,
            spec_scale: self.spec_scale,
            ch_from_sel: self.ch_from_sel,
            equalised: self.equalised,
            typed_ref: self.typed_ref,
            const_style: self.const_style,
        }
    }

    /// Restore [`OfdmWin::session_state`]. The candidate is selected once the signal is
    /// prepared; the analyses run again when asked for.
    pub fn restore_session(&mut self, st: &OfdmState) {
        let sel_changed = st.sel != self.sel;
        self.sel = st.sel;
        self.tab = st.tab;
        self.ct = st.ct;
        self.ls_in_samples = st.ls_in_samples;
        self.sort_by_k = st.sort_by_k;
        self.tri_start = st.tri_start;
        self.tri_symbols = st.tri_symbols.max(1);
        self.step = st.step.max(1);
        // An older session's "All symbols": from the first symbol.
        self.const_first = st.const_first.or(st.const_all.then_some(0));
        self.const_last = st.const_last;
        self.play_speed = if st.play_speed.is_finite() && st.play_speed > 0.0 {
            st.play_speed.clamp(1.0, MAX_PLAY_SPEED)
        } else {
            DEFAULT_PLAY_SPEED
        };
        self.play_loop = st.play_loop;
        if st.spec_scale != self.spec_scale {
            self.ch_yview = None;
        }
        self.spec_scale = st.spec_scale;
        self.ch_from_sel = st.ch_from_sel;
        self.equalised = st.equalised;
        self.playing = None;
        self.shown = None;
        self.review_start = st.review_start;
        self.adp_block = st.adp_block.max(1);
        self.adp_iterations = st.adp_iterations.max(1);
        self.br_before = st.br_before;
        self.set_assume_k(st.assume_k);
        self.k_br = st.k_br;
        self.k_shift = st.k_shift;
        self.k_tol = st.k_tol;
        self.k_by_k = st.k_by_k;
        self.calc_shift = st.calc_shift;
        self.calc_br = st.calc_br;
        self.calc_k = st.calc_k;
        self.calc_use_k = st.calc_use_k;
        self.calc_n = st.calc_n.max(1);
        self.chp = st.chp;
        self.chp_from_adp = None;
        // A typed reference survives the restore's own preparation (only that one: a later
        // fragment drops it); the next ADP result or Reset drops it too.
        self.typed_ref = st.typed_ref.filter(|t| t.is_finite());
        self.typed_restored = self.typed_ref.is_some() && (sel_changed || self.prep_job.is_some());
        self.const_style = st.const_style;
        self.ref_layout = None;
        self.cur_symbol = st.cur_symbol;
        self.sel_bin = st.sel_bin;
        self.relative = st.relative;
        self.each = st.each;
        self.start_plus = st.start_plus;
        self.clamp_each();
        self.matrix_kind = match st.matrix {
            1 => MatrixKind::Phase,
            2 => MatrixKind::RelPhase,
            _ => MatrixKind::Amplitude,
        };
        self.survey = st.survey.unwrap_or(st.cand.is_none());
        self.survey_fft = if SURVEY_FFT_SIZES.contains(&st.survey_fft) {
            st.survey_fft
        } else {
            DEFAULT_SURVEY_FFT
        };
        self.tri_follow = st.tri_follow;
        self.ct_start = st.ct_start;
        self.ch_range = st.ch_range;
        if sel_changed {
            self.prep = None;
            self.cand = None;
            self.start_prepare();
        }
        self.restore_cand = st.cand;
        // Kept until the candidate is selected (the signal may still be preparing).
        self.restore_marker = st.cand.and(st.marker);
        self.apply_prefill();
        if self.cand.is_some()
            && let Some(m) = self.restore_marker.take()
        {
            self.marker = Some(m);
        }
    }

    /// Run the chain up to `a` automatically.
    /// Set (or clear) the K assumed by the next ADP, and its text field.
    pub fn set_assume_k(&mut self, k: Option<(u64, u64)>) {
        self.assume_k = k;
        self.assume_k_text = k.map_or(String::new(), |(n, d)| format!("{n}/{d}"));
    }

    pub fn set_auto(&mut self, a: Auto) {
        self.auto = a;
        if self.prep.is_some() && a >= Auto::FindCt && self.ct_result.is_none() {
            self.start_find_ct();
        }
    }

    /// The window's running jobs for the busy indicator (U-38 / O-44): `(id, label,
    /// progress)` of the analytic signal, Find CT, the triangle map, ADP and the channel
    /// analysis (Auto / blind restarts are channel analyses).
    pub fn busy_jobs(&self) -> Vec<(u64, String, f32)> {
        fn one<T>(j: &Job<T>, title: &str, out: &mut Vec<(u64, String, f32)>) {
            // A finished job stays listed until its result is collected ([`take`] records
            // its end), so the busy tracker still knows it when the end arrives.
            if let Some(h) = j.as_ref() {
                out.push((h.id(), format!("{} — {title}", h.name()), h.progress()));
            }
        }
        let mut v = Vec::new();
        one(&self.prep_job, &self.title, &mut v);
        one(&self.ct_job, &self.title, &mut v);
        one(&self.tri_job, &self.title, &mut v);
        one(&self.adp_job, &self.title, &mut v);
        one(&self.ch_job, &self.title, &mut v);
        v
    }

    /// Tests: run `job` as this window's analytic-signal preparation.
    #[cfg(test)]
    pub(crate) fn set_prep_job(&mut self, job: JobHandle<Result<Arc<Prepared>, String>>) {
        self.prep_job = Some(job);
    }

    /// Tests: the preparation job has ended (its result not yet collected).
    #[cfg(test)]
    pub(crate) fn prep_job_finished(&self) -> bool {
        self.prep_job.as_ref().is_some_and(|j| j.is_finished())
    }

    /// Tests: run `job` as this window's channel analysis.
    #[cfg(test)]
    pub(crate) fn set_ch_job(&mut self, job: JobHandle<Result<Arc<ChannelAnalysis>, String>>) {
        self.ch_job = Some(job);
    }

    /// Collect finished jobs (and start what follows them), also for a window whose UI does
    /// not run (collapsed): the busy indicator takes their ends from [`OfdmWin::ended`].
    pub fn poll_jobs(&mut self) {
        self.poll();
    }

    /// Stop job `id` (the busy indicator's Stop): `true` when it is one of this window's.
    pub fn cancel_job(&self, id: u64) -> bool {
        fn one<T>(j: &Job<T>, id: u64) -> bool {
            match j.as_ref().filter(|h| h.id() == id) {
                Some(h) => {
                    h.cancel();
                    true
                }
                None => false,
            }
        }
        one(&self.prep_job, id)
            || one(&self.ct_job, id)
            || one(&self.tri_job, id)
            || one(&self.adp_job, id)
            || one(&self.ch_job, id)
    }

    /// No job running and nothing pending.
    pub fn is_settled(&mut self) -> bool {
        self.poll();
        self.prep_job.is_none()
            && self.ct_job.is_none()
            && self.adp_job.is_none()
            && self.ch_job.is_none()
            && self.tri_job.is_none()
            && !(self.ch_from_tri && self.cand.is_some() && self.error.is_none())
            && !(self.auto >= Auto::FindCt && self.ct_result.is_none() && self.error.is_none())
            && !(self.auto >= Auto::Adp && self.adp.is_none() && self.error.is_none())
            && !(self.auto >= Auto::Channels && self.ch.is_none() && self.error.is_none())
    }

    /// Screenshot-mode settings (`--demod KEY=VALUE`).
    pub fn apply_kv(&mut self, k: &str, v: &str) {
        let num = v.parse::<f64>().ok();
        match k {
            "tab" => {
                self.tab = match v {
                    "adp" => Tab::Adp,
                    "k" | "calck" | "calc" => Tab::CalcK,
                    "channels" | "ch" => Tab::Channels,
                    _ => Tab::FindCt,
                }
            }
            "auto" => self.set_auto(match v {
                "findct" | "1" => Auto::FindCt,
                "adp" | "2" => Auto::Adp,
                "channels" | "3" => Auto::Channels,
                _ => Auto::None,
            }),
            "assume_k" => self.set_assume_k(parse_fraction(v)),
            "min_br" => self.ct.min_br = num.unwrap_or(self.ct.min_br),
            "max_br" => self.ct.max_br = num.unwrap_or(self.ct.max_br),
            "symbols" => self.ct.symbols = num.map_or(self.ct.symbols, |n| n as usize),
            "bin" => self.sel_bin = num.map(|b| b as i64),
            "relative" => self.relative = v != "0",
            "each" => self.each = num.map_or(1, |n| (n.max(0.0) as usize).clamp(1, MAX_EACH)),
            // Clamped to Each − 1 when drawn (the keys come in any order).
            "start_plus" => self.start_plus = num.map_or(0, |n| n.max(0.0) as usize),
            "symbol" => self.cur_symbol = num.map_or(0, |n| n as usize),
            "all_symbols" => {
                if v != "0" {
                    self.const_first = Some(0);
                    self.const_last = None;
                }
            }
            "first" => self.const_first = num.map(|n| n.max(0.0) as usize),
            "last" => self.const_last = num.map(|n| n.max(0.0) as usize),
            "play_to" => self.play_to = num.map(|n| n.max(0.0) as usize),
            "speed" => {
                self.play_speed = num
                    .filter(|n| n.is_finite())
                    .map_or(DEFAULT_PLAY_SPEED, |n| n.clamp(1.0, MAX_PLAY_SPEED));
            }
            "tri_start" => {
                if let Some(n) = num {
                    self.set_tri_start(n.max(0.0) as usize);
                }
            }
            "matrix" => {
                self.matrix_kind = match v {
                    "phase" => MatrixKind::Phase,
                    "rel" | "relphase" => MatrixKind::RelPhase,
                    _ => MatrixKind::Amplitude,
                }
            }
            "spectrum_scale" => match v {
                "linear" | "lin" => self.set_spec_scale(SpecScale::Linear),
                "db" | "dB" => self.set_spec_scale(SpecScale::Db),
                _ => eprintln!("unknown OFDM spectrum_scale '{v}' (linear|db)"),
            },
            "autocorrect" => self.auto_correct_once = v != "0",
            "from_selection" => self.ch_from_sel = v != "0",
            "equalised" | "equalized" => self.equalised = v != "0",
            "survey" => self.survey = v != "0",
            "ct_start" => {
                self.ct.start = num.map_or(0, |n| n.max(0.0) as usize);
                self.clamp_ct_start();
            }
            "from_triangle" => self.ch_from_tri = v != "0",
            "klist" => {
                if v != "0" {
                    self.k_auto = true;
                }
            }
            _ => eprintln!("unknown OFDM key '{k}'"),
        }
    }

    /// Switch the level scale of the Channels spectrum (O-30); the level zoom (in the old
    /// units) goes.
    fn set_spec_scale(&mut self, s: SpecScale) {
        if s != self.spec_scale {
            self.spec_scale = s;
            self.ch_yview = None;
        }
    }

    /// Keep the Find CT start inside the Survey range: the whole window (Symbols × LS of
    /// MinBr) after it in the fragment (O-8). Nothing before the signal is prepared.
    fn clamp_ct_start(&mut self) {
        if let Some(pr) = &self.prep
            && let Ok(lay) = SurveyLayout::new(&self.ct, pr.sr, pr.z.len())
        {
            self.ct.start = self.ct.start.min(lay.max_pos);
        }
    }

    fn start_prepare(&mut self) {
        let (s, sel) = (self.signal.clone(), self.sel);
        self.prep_job = Some(sa_jobs::spawn("OFDM: analytic signal", move |ctx| {
            let prog = crate::loader::job_progress(ctx, 1.0);
            job_value(ofdm::prepare(&s, &sel, &prog).map(Arc::new))
        }));
    }

    fn start_find_ct(&mut self) {
        let Some(pr) = self.prep.clone() else {
            return;
        };
        if let Some(j) = &self.ct_job {
            j.cancel();
        }
        self.clamp_ct_start();
        let p = self.ct;
        self.error = None;
        // O-8: Find CT leaves Survey (tick it again to return).
        self.survey = false;
        self.ct_start = p.start;
        self.ct_started = Some(std::time::Instant::now());
        self.ct_job = Some(sa_jobs::spawn("Find CT", move |ctx| {
            let prog = crate::loader::job_progress(ctx, 1.0);
            job_value(ofdm::find_ct(&pr.z, pr.sr, &p, &prog))
        }));
    }

    fn start_adp(&mut self) {
        let (Some(pr), Some(c)) = (self.prep.clone(), self.cand) else {
            return;
        };
        if let Some(j) = &self.adp_job {
            j.cancel();
        }
        let mut p = OfdmAdpParams::new(c.lu, c.lg);
        // The fractional LS of Find CT: ADP's recheck folds `symbols` symbols at it (with many
        // symbols the integer LS smears the triangle at SR ≠ Fd).
        p.ls = Some(c.ls_frac);
        p.block = self.adp_block;
        p.iterations = self.adp_iterations;
        p.symbols = self.ct.symbols;
        p.start = self.tri_start;
        p.band = pr.band;
        p.assumed_k = self.assume_k;
        let key = self.adp_key_of(c);
        self.adp_job = Some(sa_jobs::spawn("OFDM ADP", move |ctx| {
            let prog = crate::loader::job_progress(ctx, 1.0);
            job_value(ofdm::ofdm_adp(&pr.z, pr.sr, pr.real, &p, &prog).map(|r| (key, r)))
        }));
    }

    fn start_channels(&mut self) {
        let (Some(pr), Some(mut p)) = (self.prep.clone(), self.chp) else {
            return;
        };
        // The phase origin stays at the start of the search, whichever start is analysed
        // (O-41): the virtual shift and the symbol-indexed phase models give the same values
        // on the common symbols, so a rotation fitted by Sync to pilot / Auto still holds.
        p.phase_origin = self.ct_start.min(pr.z.len()) as f64;
        self.chp = Some(p);
        self.ch_job_prep = self.prep_gen;
        if let Some(j) = &self.ch_job {
            j.cancel();
        }
        // The symbols from the start of the search (the Survey slider, O-8), as the triangle
        // map and ADP: not a lead-in before it; or, on request, from the start of the
        // selection with the same grid (O-41).
        let from = self.channels_from_sample(pr.z.len());
        self.ch_job = Some(sa_jobs::spawn("OFDM channels", move |ctx| {
            let prog = crate::loader::job_progress(ctx, 1.0);
            let r = channels_from(&pr.z, pr.sr, pr.real, &p, from, &prog);
            // What the Equalised display and the EVM read-out share (O-42: the blind track,
            // the reference constellations), here rather than on the UI thread; kept in the
            // result, so stepping First / Last only sums kept points.
            if let Ok(a) = &r {
                ctx.check()?;
                a.prepare_equalisation();
            }
            job_value(r.map(Arc::new))
        }));
    }

    /// Reference of the virtual shift for Sync to pilot / Auto of analysis `a` (O-33 / O-36):
    /// a typed shift ± 5 % of the spacing, else the current ADP result's offset when it is for
    /// the analysed LU / LG.
    fn shift_ref(&self, a: &ChannelAnalysis) -> Option<ShiftRef> {
        if let Some(t) = self.typed_ref.filter(|t| t.is_finite()) {
            return Some(ShiftRef {
                offset_hz: t,
                bound_hz: alias_bound(0.0, a.shift),
                typed: true,
            });
        }
        let r = self.adp_current()?;
        (r.lu == a.params.lu && r.lg == a.params.lg && r.offset_hz.is_finite()).then(|| ShiftRef {
            offset_hz: r.offset_hz,
            bound_hz: alias_bound(r.offset_unc_hz, a.shift),
            typed: false,
        })
    }

    /// The user typed virtual shift `hz` (O-33): it becomes the reference of Sync / Auto.
    fn note_typed_shift(&mut self, hz: f64) {
        self.typed_ref = Some(hz);
        self.typed_restored = false;
        self.ref_layout = None;
    }

    /// A Loop playback is running (O-45).
    fn loop_playing(&self) -> bool {
        self.play_loop && self.playing.is_some()
    }

    /// O-45: the virtual shift was changed (a committed edit) during a Loop playback: analyse
    /// the channels again at it (the other parameters kept: LU, LG, LS, timing, backoff, the
    /// start of O-41; nothing estimated again) now, or — while an analysis runs — once it
    /// ends (at most one pending rerun, at the latest shift). The playback goes on: the old
    /// result keeps playing until the new one is ready, then it starts again at First.
    fn request_loop_rerun(&mut self) {
        if self.ch_job.is_some() {
            self.loop_rerun = true;
        } else {
            self.start_loop_rerun();
        }
    }

    /// The pending rerun of O-45: only while the Loop playback still runs and the shift
    /// differs from the analysed one.
    fn start_loop_rerun(&mut self) {
        self.loop_rerun = false;
        let (Some(p), Some(a)) = (self.chp, self.ch.as_ref()) else {
            return;
        };
        if !self.loop_playing() || p.offset_hz == a.params.offset_hz {
            return;
        }
        self.status = Some(format!(
            "Loop: analysing again at the virtual shift {:+.4} Hz",
            p.offset_hz
        ));
        self.start_channels();
    }

    /// Reset to ADP shift (O-33): the virtual shift, LS, fractional LU and known symbol
    /// rotation back to the current ADP result's, the rotation to 0, ADP the reference again
    /// (a typed reference dropped), and analyse again (then Auto once with `then_auto`). The
    /// other parameters (timing, backoff, symbols) stay.
    fn reset_to_adp_shift(&mut self, a: &ChannelAnalysis, then_auto: bool) -> bool {
        let Some(r) = self.adp_current().cloned() else {
            return false;
        };
        let mut q = a.params;
        q.offset_hz = r.offset_hz;
        q.ls = r.ls;
        q.lu_frac = Some(r.lu_frac);
        q.symbol_rotation = r.symbol_rotation;
        q.rotation = 0.0;
        if self.typed_ref.take().is_some() {
            self.ref_layout = None;
        }
        self.typed_restored = false;
        self.chp = Some(q);
        self.auto_correct_once = then_auto;
        self.start_channels();
        true
    }

    /// Analyse again at the reference's shift `r` (ADP's: as Reset to ADP shift; a typed one:
    /// that shift with ADP's LS when there is an ADP result, the rotation 0), then Auto once
    /// with `then_auto`.
    fn restart_at_reference(&mut self, a: &ChannelAnalysis, r: ShiftRef, then_auto: bool) -> bool {
        if !r.typed {
            return self.reset_to_adp_shift(a, then_auto);
        }
        let mut q = a.params;
        q.offset_hz = r.offset_hz;
        if let Some(x) = self.adp_current().filter(|x| x.lu == q.lu && x.lg == q.lg) {
            q.ls = x.ls;
            q.lu_frac = Some(x.lu_frac);
        }
        q.rotation = 0.0;
        self.chp = Some(q);
        self.auto_correct_once = then_auto;
        self.start_channels();
        true
    }

    /// O-42: blind Auto found no lock (or a result beyond the bound) from a shift that is not
    /// the reference's — its pull-in (about ±Br/(18·M), 0.42 Hz for a 30 Bd QPSK) is far
    /// narrower than the alias bound: analyse again at the reference's shift and try Auto
    /// once more. `false` (nothing started) when the shift already is the reference's.
    fn retry_blind_at_reference(&mut self, a: &ChannelAnalysis, rf: Option<ShiftRef>) -> bool {
        let Some(r) = rf else {
            return false;
        };
        let d = a.params.offset_hz - r.offset_hz;
        if !auto_is_blind(a) || d.abs() <= a.blind_pull_in_hz() {
            return false;
        }
        let from = a.params;
        if !self.restart_at_reference(a, r, true) {
            return false;
        }
        // Back to this shift when the retry fails too.
        self.blind_retry_from = Some(from);
        self.status = Some(format!(
            "Auto (blind): no lock from the virtual shift {:+.4} Hz ({:+.2} Hz off {} {:+.4} \
             Hz; the blind pull-in is narrower): analysing again from that shift, then Auto",
            a.params.offset_hz,
            -d,
            r.name(),
            r.offset_hz
        ));
        true
    }

    /// First sample of the prepared signal the channel analysis covers: the start of the
    /// search (Find CT / Survey, O-8), or 0 with "From the start of the selection" (O-41: the
    /// symbol grid of the same timing and LS extended backwards, symbol 0 the first whole
    /// symbol after the selection start).
    fn channels_from_sample(&self, len: usize) -> usize {
        if self.ch_from_sel {
            0
        } else {
            self.ct_start.min(len)
        }
    }

    /// Key of an ADP run on candidate `c` of the current prepared signal and Find CT result.
    fn adp_key_of(&self, c: CtCandidate) -> AdpKey {
        (self.prep_gen, self.ct_gen, c.lu, c.ls)
    }

    /// The ADP result belongs to the current candidate (ADP ran on it, on this fragment and
    /// this Find CT result; its LU may be the refined one, which can differ from the
    /// candidate's).
    fn adp_current(&self) -> Option<&OfdmAdpResult> {
        let c = self.cand?;
        self.adp
            .as_ref()
            .filter(|_| self.adp_key == Some(self.adp_key_of(c)))
    }

    /// Drop the ADP result of an earlier analysis (new fragment or new Find CT): it is not
    /// shown or applied any more; a running ADP's result is ignored when it arrives.
    fn drop_stale_adp(&mut self) {
        if self
            .adp_key
            .is_some_and(|k| (k.0, k.1) != (self.prep_gen, self.ct_gen))
        {
            self.adp = None;
            self.adp_key = None;
            self.ref_layout = None;
            if !self.typed_restored {
                self.typed_ref = None;
            }
            // Channel parameters still as that ADP set them (the phase origin is set by every
            // channel run) are stale too: rebuilt from the candidate when needed. Edited ones
            // are the user's and stay.
            if let (Some(c), Some(a)) = (self.chp, self.chp_from_adp)
                && (ChannelParams {
                    phase_origin: a.phase_origin,
                    ..c
                }) == a
            {
                self.chp = None;
            }
            self.chp_from_adp = None;
        }
    }

    /// Channel parameters of the current candidate: ADP timing/offset/fractional LU if ADP
    /// ran on it, otherwise the triangle at the current start (`tri_start + apex`) with the
    /// FFT window starting at the LU marker.
    fn channel_params_from_candidate(&self) -> Option<ChannelParams> {
        let c = self.cand?;
        if let Some(a) = self.adp_current() {
            return Some(ChannelParams::from_adp(
                a,
                self.prep.as_ref().and_then(|pr| pr.band),
            ));
        }
        let tri = self
            .tri_cache
            .as_ref()
            .filter(|(k, _, _, _)| k.1 == c.lu && k.4 == self.tri_start)
            .and_then(|(_, t, _, _)| t.clone());
        let (ls, apex_rel) = match &tri {
            Some(t) => (t.ls, t.apex),
            None => (
                c.ls as f64,
                (self.ct_start as f64 + c.apex - self.tri_start as f64).rem_euclid(c.ls as f64),
            ),
        };
        let mut p = ChannelParams::new(c.lu, c.lg, ls, self.tri_start as f64 + apex_rel);
        p.band = self.prep.as_ref().and_then(|pr| pr.band);
        if let Some(m) = self.marker {
            // The marker is the FFT start (relative to tri_start): backoff = apex − marker.
            p.backoff = (apex_rel - m).rem_euclid(ls).min(c.lg as f64);
        }
        Some(p)
    }

    /// Select a candidate (triangle map, ADP, channels follow). Its apex is relative to the
    /// start of the search; the LU marker is relative to `tri_start`.
    pub fn select(&mut self, c: CtCandidate) {
        self.cand = Some(c);
        let ls = c.ls as f64;
        let apex_abs = self.ct_start as f64 + c.apex;
        self.marker =
            Some((apex_abs - self.tri_start as f64 - (c.lg as f64 / 4.0).round()).rem_euclid(ls));
        self.tri_symbols = c.symbols.max(2);
        self.tri_cache = None;
    }

    /// Move the start of the triangle map; the LU marker keeps its absolute position.
    fn set_tri_start(&mut self, new: usize) {
        let ls = self.tri_ls();
        if let Some(m) = self.marker
            && ls > 0.0
        {
            self.marker = Some((m + self.tri_start as f64 - new as f64).rem_euclid(ls));
        }
        self.tri_start = new;
    }

    /// Use the LU / LG stored with the document (`SignalParams.ofdm`) as the first candidate.
    pub fn prefill(&mut self, info: sa_core::OfdmInfo) {
        self.prefill = Some(info);
        self.apply_prefill();
    }

    fn apply_prefill(&mut self) {
        if self.prep.is_some()
            && let Some(c) = self.restore_cand.take()
        {
            let marker = self.restore_marker.take().or(self.marker);
            self.select(c);
            if marker.is_some() {
                self.marker = marker;
            }
            self.prefill = None;
            return;
        }
        let (Some(info), Some(pr)) = (self.prefill, self.prep.as_ref()) else {
            return;
        };
        if self.cand.is_some() || !info.valid_at(pr.sr) {
            return;
        }
        let (lu, lg) = (info.lu as usize, info.lg as usize);
        let ls = lu + lg;
        self.prefill = None;
        self.select(CtCandidate {
            am: 0.0,
            sr: pr.sr,
            lu,
            lg,
            ls,
            br: pr.sr / ls as f64,
            shift: pr.sr / lu as f64,
            k: lg as f64 / lu as f64,
            apex: 0.0,
            phase: 0.0,
            positive: true,
            symbols: self.ct.symbols,
            ls_frac: ls as f64,
        });
        self.marker_from_tri = true;
        // The structure is known: show its triangle, not the survey.
        self.survey = false;
        self.status = Some(format!("LU {lu} / LG {lg} from the document's parameters"));
    }

    fn set_ct_result(&mut self, r: CtResult) {
        self.ct_elapsed = self.ct_started.map(|t| t.elapsed().as_secs_f64());
        // The triangle map, its stepping and ADP start where the search did (the Survey
        // slider, O-8), not in a preamble before it.
        self.tri_start = self.ct_start;
        // A new search: ADP results of the earlier one are stale (also for the same LU / LS).
        self.ct_gen += 1;
        self.drop_stale_adp();
        if let Some(c) = r.candidates.first() {
            // A manual channel range of another LU no longer applies (O-38).
            if self.ch_range.is_some_and(|g| g.lu != c.lu) {
                self.ch_range = None;
            }
            self.select(*c);
        } else {
            self.cand = None;
            self.auto = Auto::None;
            self.status = Some("No triangle found".into());
        }
        self.ct_result = Some(r);
        if self.auto >= Auto::Adp && self.cand.is_some() {
            self.start_adp();
        }
    }

    fn set_adp(&mut self, r: OfdmAdpResult) {
        self.k_br = r.br;
        self.k_shift = r.shift;
        self.calc_shift = r.shift;
        self.calc_br = r.br;
        self.calc_n = r.channels.max(2);
        let p = ChannelParams::from_adp(&r, self.prep.as_ref().and_then(|pr| pr.band));
        self.chp = Some(p);
        self.chp_from_adp = Some(p);
        self.ref_layout = None;
        self.typed_ref = None;
        self.typed_restored = false;
        if self.cand.is_some_and(|c| c.lu == r.lu) {
            // LU marker on the rising side of the exact triangle.
            let m = r.timing - self.tri_start as f64 - (r.lg as f64 / 4.0).round();
            self.marker = Some(m.rem_euclid(r.ls));
            self.tri_cache = None;
        }
        self.adp = Some(r);
        if self.k_auto {
            self.run_k_list();
        }
        if self.auto >= Auto::Channels {
            self.start_channels();
        }
    }

    fn set_channels(&mut self, a: ChannelAnalysis) {
        self.ch_gen += 1;
        // A bin picked outside the channels (a click on a tone, O-38) survives a new result
        // over the same LU (sync to pilot, virtual shift) while the spectrum still shows it,
        // and so does one restored from a session or a key before any result existed. A
        // channel that is gone, a bin picked while there were no channels, or another LU
        // (also across a failed run in between) gives a channel (U-11).
        let prev = self
            .ch
            .as_ref()
            .map(|o| (o.params.lu, o.channel_bins.as_slice()))
            .or(self.dropped_ch.as_ref().map(|(lu, c)| (*lu, c.as_slice())));
        let deliberate = |b: i64| {
            prev.is_none_or(|(lu, bins)| {
                lu == a.params.lu && !bins.is_empty() && !bins.contains(&b)
            })
        };
        let (lo, hi) = spectrum_bins(&a);
        let keep =
            |b: i64| a.channel_bins.contains(&b) || ((lo..=hi).contains(&b) && deliberate(b));
        if self.sel_bin.is_none_or(|b| !keep(b)) {
            self.sel_bin = a
                .channel_bins
                .get(a.channel_bins.len() / 3)
                .copied()
                .or(a.channel_bins.first().copied());
        }
        // The same grid starting at another symbol (O-41: from the start of the selection or
        // of the search): the current symbol, First / Last and the symbol zoom keep their
        // symbols.
        let d = self
            .ch
            .as_ref()
            .filter(|_| self.ch_prep == Some(self.ch_job_prep))
            .and_then(|o| grid_shift(o, &a))
            .unwrap_or(0);
        // Another preparation, LU or formation model: the rows of the tab start from their
        // own heights again (GitHub #49); a rerun on the same grid (O-45) keeps them.
        let same_kind = self.ch.as_ref().is_some_and(|o| {
            self.ch_prep == Some(self.ch_job_prep)
                && o.params.lu == a.params.lu
                && o.formation == a.formation
        });
        if !same_kind {
            self.row_h = [StableRow::default(); ROWS];
        }
        self.ch_prep = Some(self.ch_job_prep);
        if d != 0 {
            let mv = |k: usize| (k as i64 + d).max(0) as usize;
            self.cur_symbol = (self.cur_symbol as i64 + d).max(0) as usize;
            self.const_first = self.const_first.map(mv);
            self.const_last = self.const_last.map(mv);
            self.sym_view = self.sym_view.map(|(v0, v1)| (v0 + d as f64, v1 + d as f64));
        }
        self.cur_symbol = self.cur_symbol.min(a.nsym.saturating_sub(1));
        self.sym_view = self.sym_view.and_then(|v| {
            let full = sym_full(a.nsym);
            let v = clamp_range(v, full, min_sym_span(a.nsym));
            (v != full).then_some(v)
        });
        self.mx_drag = None;
        let rf = self.shift_ref(&a);
        // The channel layout at a shift within the reference's bound (the warning of a shift
        // off the grid compares with it, O-33).
        if let Some(r) = rf {
            if r.off_by(a.params.offset_hz).is_none() {
                self.ref_layout = Some((a.channel_bins.len(), a.pilots.len()));
            }
        } else {
            self.ref_layout = None;
        }
        let mut applied = false;
        let back = self.blind_retry_from.take();
        if self.auto_correct_once {
            self.auto_correct_once = false;
            let fix = auto_fix(&a, rf);
            // The retry at the reference failed too: back to the user's shift (analysed
            // again there), nothing corrected.
            if let (Some(p), Fix::Refused(_) | Fix::Nothing) = (back, &fix) {
                self.status = Some(format!(
                    "{}; also from {:+.4} Hz — back to the virtual shift {:+.4} Hz, offset \
                     unchanged",
                    blind_refusal("Auto (blind)", "the data channels'"),
                    a.params.offset_hz,
                    p.offset_hz
                ));
                self.chp = Some(p);
                applied = true;
            } else {
                match fix {
                    Fix::Apply(s, what) => {
                        let mut q = a.params;
                        q.offset_hz = s.offset_hz;
                        q.ls = s.ls;
                        q.rotation = s.rotation;
                        self.chp = Some(q);
                        self.status = Some(sync_status(&what, &s));
                        applied = true;
                    }
                    Fix::Refused(m) => {
                        if !self.retry_blind_at_reference(&a, rf) {
                            self.status = Some(m);
                        }
                    }
                    Fix::Nothing => {
                        if !self.retry_blind_at_reference(&a, rf) && auto_is_blind(&a) {
                            self.status = Some(blind_refusal("Auto (blind)", "the data channels'"));
                        }
                    }
                }
            }
        }
        // The channel view (U-11) survives a new result over the same bins (the selection is
        // kept visible); another bin range (Find CT, another LU) shows all channels.
        let same_axis = self
            .ch
            .as_ref()
            .is_some_and(|o| spectrum_full(o) == spectrum_full(&a));
        if !same_axis {
            self.ch_view = None;
            self.ch_yview = None;
        }
        if self.ch_range.is_some_and(|g| g.lu != a.params.lu) {
            self.ch_range = None;
        }
        if let (Some(b), Some(v)) = (self.sel_bin, self.ch_view) {
            let full = spectrum_full(&a);
            self.ch_view = Some(keep_visible(clamp_range(v, full, 0.0), full, b));
        }
        self.ch = Some(Arc::new(a));
        self.dropped_ch = None;
        self.spec_cache = None;
        if applied {
            self.start_channels();
        }
    }

    /// No channel result (failed run): the caches go too.
    fn clear_channels(&mut self) {
        if let Some(o) = self.ch.take() {
            self.dropped_ch = Some((o.params.lu, o.channel_bins.clone()));
        }
        self.ch_view = None;
        self.ch_yview = None;
        self.sym_view = None;
        self.mx_drag = None;
        self.ch_gen += 1;
        self.spec_cache = None;
        self.playing = None;
    }

    fn poll(&mut self) {
        match take(&mut self.prep_job, &mut self.ended) {
            Taken::Done(Ok(p)) => {
                self.review_start = 0;
                self.prep = Some(p);
                self.prep_gen += 1;
                self.ref_layout = None;
                if !self.typed_restored {
                    self.typed_ref = None;
                }
                self.drop_stale_adp();
                // The restore's preparation is done: the next fragment drops a typed reference.
                self.typed_restored = false;
                self.tri_cache = None;
                self.apply_prefill();
                if self.auto >= Auto::FindCt {
                    self.start_find_ct();
                }
            }
            Taken::Done(Err(e)) => {
                self.error = Some(e);
                self.auto = Auto::None;
            }
            Taken::Cancelled => self.auto = Auto::None,
            Taken::Pending => {}
        }
        match take(&mut self.ct_job, &mut self.ended) {
            Taken::Done(Ok(r)) => self.set_ct_result(r),
            Taken::Done(Err(e)) => {
                self.error = Some(e);
                self.ct_result = None;
                self.cand = None;
                self.tri_cache = None;
                self.auto = Auto::None;
            }
            Taken::Cancelled => self.auto = Auto::None,
            Taken::Pending => {}
        }
        match take(&mut self.adp_job, &mut self.ended) {
            Taken::Done(Ok((key, r))) => {
                // A result for a candidate that is no longer selected, or computed on another
                // fragment / Find CT result, is stale (`key` is the analysis the job ran on).
                // ADP may refine the LU: a result with another LU than the candidate's is
                // still its result (it used to be dropped, and the automatic chain then never
                // ended).
                if self.cand.is_some_and(|c| key == self.adp_key_of(c)) {
                    self.adp_key = Some(key);
                    self.set_adp(r);
                } else {
                    self.status = Some("Stale ADP result ignored".into());
                }
            }
            Taken::Done(Err(e)) => {
                self.error = Some(e);
                self.adp = None;
                self.adp_key = None;
                self.auto = Auto::None;
            }
            Taken::Cancelled => self.auto = Auto::None,
            Taken::Pending => {}
        }
        // A pending rerun of O-45 lives only while the Loop playback runs (stopped at Last,
        // Break, Loop unticked, a failed analysis): Show again does not revive it.
        if !self.loop_playing() {
            self.loop_rerun = false;
        }
        // Stop pressed (window or busy panel), also when the job ended before it noticed.
        let stop_asked = self
            .ch_job
            .as_ref()
            .is_some_and(|j| j.is_cancel_requested());
        match take(&mut self.ch_job, &mut self.ended) {
            Taken::Done(Ok(a)) => {
                self.set_channels(Arc::unwrap_or_clone(a));
                // A shift committed during the analysis (O-45); not while a re-analysis of
                // Auto runs, nor after a Stop.
                if stop_asked {
                    self.loop_rerun = false;
                } else if self.loop_rerun && self.ch_job.is_none() {
                    self.start_loop_rerun();
                }
            }
            // A failed or cancelled analysis (also Auto's restart, stopped from the window or
            // the busy panel) leaves no Auto pending for the next, unrelated analysis.
            Taken::Done(Err(e)) => {
                self.error = Some(e);
                self.clear_channels();
                self.loop_rerun = false;
                self.auto = Auto::None;
                self.auto_correct_once = false;
                if let Some(p) = self.blind_retry_from.take() {
                    self.chp = Some(p);
                }
            }
            Taken::Cancelled => {
                self.auto = Auto::None;
                self.auto_correct_once = false;
                // Stopped: no pending rerun of O-45 starts behind the user's back.
                self.loop_rerun = false;
                // A stopped blind retry: the parameters shown go back to the user's shift
                // (the analysis there is still the current one).
                if let Some(p) = self.blind_retry_from.take() {
                    self.chp = Some(p);
                }
            }
            Taken::Pending => {}
        }
        match take(&mut self.tri_job, &mut self.ended) {
            Taken::Done(Ok(v)) => {
                if self.marker_from_tri
                    && let Some(t) = &v.1
                {
                    self.marker_from_tri = false;
                    self.marker = Some((t.apex - (t.lg as f64 / 4.0).round()).rem_euclid(t.ls));
                }
                if let Some(e) = v.3 {
                    self.exact_ls = Some(e);
                }
                self.tri_job_key = None;
                let shape = (v.0.0, v.0.1, v.0.2, v.0.3);
                if self.tri_shape != Some(shape) {
                    self.tri_shape = Some(shape);
                    self.tri_pan = 0.0;
                    self.tri_rot = 0.0;
                }
                self.tri_cache = Some(v);
                if self.ch_from_tri && self.tri_cache.as_ref().map(|c| c.0) == self.tri_key() {
                    self.ch_from_tri = false;
                    self.chp = self.channel_params_from_candidate();
                    self.start_channels();
                }
            }
            Taken::Done(Err(e)) => self.error = Some(e),
            Taken::Cancelled | Taken::Pending => {}
        }
        // The triangle is normally computed when the Find CT tab draws it; the "channels from
        // the triangle" request needs it on any tab.
        if self.ch_from_tri && self.cand.is_some() && self.ct_job.is_none() {
            let _ = self.triangle();
        }
    }

    fn run_k_list(&mut self) {
        let Some(pr) = &self.prep else {
            return;
        };
        match ofdm::k_list(&KListParams {
            sr: pr.sr,
            br: self.k_br,
            shift: (self.k_shift > 0.0).then_some(self.k_shift),
            k: None,
            tolerance: self.k_tol,
        }) {
            Ok(mut l) => {
                if self.k_by_k {
                    kcalc::sort_by_k(&mut l.entries);
                }
                self.k_selected = (!l.entries.is_empty()).then_some(0);
                self.k_list = Some(l);
            }
            Err(e) => {
                self.error = Some(e);
                self.k_list = None;
            }
        }
    }

    /// Draw the window.
    pub fn ui(&mut self, ui: &mut egui::Ui) -> Vec<OfdmAction> {
        self.poll();
        let mut actions = Vec::new();
        ui.horizontal(|ui| {
            for (t, name) in [
                (Tab::FindCt, "Find CT"),
                (Tab::Adp, "ADP"),
                (Tab::CalcK, "Calculator K"),
                (Tab::Channels, "Channels"),
            ] {
                let r = ui.selectable_value(&mut self.tab, t, RichText::new(name).strong());
                if crate::tour::active(ui.ctx()) {
                    crate::tour::anchor(ui, &format!("ofdm:tab:{name}"), r.rect);
                }
            }
            ui.separator();
            if let Some(p) = running(&self.prep_job) {
                ui.add(
                    egui::ProgressBar::new(p)
                        .desired_width(120.0)
                        .text("analytic signal"),
                );
            }
            if let Some(pr) = &self.prep {
                ui.label(
                    RichText::new(format!(
                        "SR {} Hz, {} samples ({:.2} s){}",
                        pr.sr,
                        pr.z.len(),
                        pr.z.len() as f64 / pr.sr,
                        pr.band
                            .map(|(a, b)| {
                                format!(", band {}–{} Hz", fmt_freq(a, HZ_DEC), fmt_freq(b, HZ_DEC))
                            })
                            .unwrap_or_default()
                    ))
                    .weak(),
                );
            }
            // Truncated to the row (a long message must not widen the window and clip the
            // Channels tab's right column, O-31); the whole text on hover.
            if let Some(s) = &self.status {
                ui.add(egui::Label::new(RichText::new(s).color(GREEN)).truncate())
                    .on_hover_text(s);
            }
        });
        if let Some(e) = &self.error {
            ui.label(RichText::new(e).color(RED));
        }
        ui.separator();
        // Playback advances only on the Channels tab: elsewhere its clock pauses (O-39).
        if self.tab != Tab::Channels
            && let Some(p) = &mut self.playing
        {
            p.t = None;
        }
        match self.tab {
            Tab::FindCt => self.find_ct_tab(ui),
            Tab::Adp => self.adp_tab(ui, &mut actions),
            Tab::CalcK => self.calc_tab(ui, &mut actions),
            Tab::Channels => self.channels_tab(ui),
        }
        actions
    }

    // ---------------------------------------------------------------- Find CT

    fn find_ct_tab(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.checkbox(&mut self.ls_in_samples, "LS in samples")
                .on_hover_text("Search range as LS min/max in samples instead of MinBr/MaxBr");
            if self.ls_in_samples {
                let sr = self.prep.as_ref().map_or(8000.0, |p| p.sr);
                let (mut a, mut b) = self.ct.ls_range.unwrap_or((
                    (sr / self.ct.max_br) as usize,
                    (sr / self.ct.min_br) as usize,
                ));
                ui.label("LS min");
                ui.add(crate::ui_kit::NumDrag::new(&mut a).range(6..=ofdm::MAX_LS));
                ui.label("max");
                ui.add(crate::ui_kit::NumDrag::new(&mut b).range(6..=ofdm::MAX_LS))
                    .on_hover_text(format!("LS up to {} samples (O-2)", ofdm::MAX_LS));
                self.ct.ls_range = Some((a, b));
                // SA's Min Br-LS / Max Br-LS pairs: the Br of each end.
                ui.label(
                    RichText::new(format!(
                        "Br {}…{} Bd",
                        fmt_freq(sr / a.max(b).max(1) as f64, HZ_DEC),
                        fmt_freq(sr / a.min(b).max(1) as f64, HZ_DEC)
                    ))
                    .weak(),
                );
            } else {
                self.ct.ls_range = None;
                ui.label("MinBr");
                precise_value(
                    ui,
                    crate::ui_kit::NumDrag::new(&mut self.ct.min_br)
                        .range(0.1..=10000.0)
                        .speed(0.5),
                );
                ui.label("MaxBr");
                precise_value(
                    ui,
                    crate::ui_kit::NumDrag::new(&mut self.ct.max_br)
                        .range(0.2..=20000.0)
                        .speed(1.0),
                );
                ui.label("Bd");
                // SA's Min Br-LS / Max Br-LS pairs: the LS of each end.
                if let Some(pr) = &self.prep
                    && let Ok((lo, hi)) = self.ct.ls_bounds(pr.sr)
                {
                    ui.label(RichText::new(format!("LS {hi}…{lo}")).weak())
                        .on_hover_text("LS of MinBr … LS of MaxBr, samples");
                }
            }
            ui.separator();
            let few = self.ct.few_symbols();
            ui.label(if few {
                RichText::new("Symbols").color(RED)
            } else {
                RichText::new("Symbols")
            });
            ui.add(crate::ui_kit::NumDrag::new(&mut self.ct.symbols).range(2..=2000))
                .on_hover_text("Symbols summed (40 recommended; fewer is shown in red, O-2)");
            ui.separator();
            ui.checkbox(&mut self.survey, "Survey").on_hover_text(
                "The spectrum of the Find CT window at the slider; the slider sets where Find CT \
                 starts (O-8). Find CT switches Survey off; tick it to return",
            );
            if let Some(pr) = &self.prep {
                let at = (pr.start + self.ct.start) as f64 / pr.sr;
                ui.label(RichText::new(format!("from {at:.3} s")).weak())
                    .on_hover_text("Start of the Find CT search (the Survey slider)");
            }
            if let Some(j) = &self.ct_job {
                if ui.button("Stop").clicked() {
                    j.cancel();
                }
                ui.add(
                    egui::ProgressBar::new(j.progress())
                        .desired_width(140.0)
                        .show_percentage(),
                );
            } else if crate::tour::anchored(
                ui.add_enabled(
                    self.prep.is_some(),
                    egui::Button::new(RichText::new("Find CT").strong()),
                )
                .on_hover_text(
                    "2-D search over (LS, LU) of the CP correlation triangle (O-1); \
                         results sorted by Am",
                ),
                "ofdm:findct",
            ) {
                self.start_find_ct();
            }
            if let (Some(r), Some(t)) = (&self.ct_result, self.ct_elapsed) {
                ui.label(
                    RichText::new(format!(
                        "{} pairs{}, {:.2} s",
                        r.evaluated,
                        if r.exhaustive { "" } else { " (pruned)" },
                        t
                    ))
                    .weak(),
                );
            }
        });
        if let Some(r) = &self.ct_result {
            for w in &r.warnings {
                ui.label(RichText::new(format!("⚠ {w}")).color(YELLOW));
            }
        }
        let h = ui.available_height();
        ui.horizontal_top(|ui| {
            ui.vertical(|ui| {
                ui.set_width(430.0);
                ui.set_height(h);
                self.results_table(ui, h * 0.95);
            });
            ui.separator();
            ui.vertical(|ui| {
                if self.survey {
                    self.survey_panel(ui, h);
                } else {
                    self.triangle_panel(ui, h);
                }
            });
        });
    }

    /// Survey (O-8): Total LS / Current LS, the slider (in units of LS_max) that sets the start
    /// of Find CT, and the spectrum of the Find CT window (Symbols × LS_max samples) there.
    fn survey_panel(&mut self, ui: &mut egui::Ui, h: f32) {
        let Some(pr) = self.prep.clone() else {
            ui.label(RichText::new("preparing the signal…").weak());
            return;
        };
        let n = pr.z.len();
        let lay = match SurveyLayout::new(&self.ct, pr.sr, n) {
            Ok(l) => l,
            Err(e) => {
                ui.label(RichText::new(e).color(RED));
                return;
            }
        };
        // A larger window (more Symbols, lower MinBr) moves the start back inside.
        self.ct.start = self.ct.start.min(lay.max_pos);
        let last = lay.current(lay.max_pos);
        let mut cur = lay.current(self.ct.start).min(last);
        // The value box beside the slider (U-39) steps digits with the wheel itself.
        let mut num_hover = false;
        let row = ui.horizontal_wrapped(|ui| {
            ui.label(format!("Total LS {}", lay.total))
                .on_hover_text(format!(
                    "Length of the fragment in LS of MinBr ({} samples)",
                    lay.unit
                ));
            ui.separator();
            ui.label("Current LS");
            if ui
                .add_enabled(cur > 0, egui::Button::new("◀"))
                .on_hover_text("Back by one LS")
                .clicked()
            {
                cur -= 1;
            }
            ui.add(
                egui::Slider::new(&mut cur, 0..=last)
                    .step_by(1.0)
                    .show_value(false),
            )
            .on_hover_text("Start of the Find CT window, in LS of MinBr; the wheel steps it (O-8)");
            num_hover = ui
                .add(crate::ui_kit::NumDrag::new(&mut cur).range(0..=last))
                .on_hover_text("Start of the Find CT window, in LS of MinBr")
                .hovered();
            if ui
                .add_enabled(cur < last, egui::Button::new("▶"))
                .on_hover_text("Forward by one LS")
                .clicked()
            {
                cur += 1;
            }
        });
        self.survey_row = row.response.rect;
        let over = ui.rect_contains_pointer(row.response.rect) && !num_hover;
        let d = wheel_steps(ui, over, false, &mut self.survey_wheel);
        cur = step_index(cur, d, last + 1);
        if cur != lay.current(self.ct.start).min(last) {
            self.ct.start = lay.pos_of(cur);
        }
        let (a, b) = lay.range(self.ct.start, n);
        ui.horizontal_wrapped(|ui| {
            ui.label(
                RichText::new(format!(
                    "Window {:.3}…{:.3} s: {} symbols × LS {} = {} samples{}",
                    (pr.start + a) as f64 / pr.sr,
                    (pr.start + b) as f64 / pr.sr,
                    self.ct.symbols,
                    lay.unit,
                    b - a,
                    if b - a < self.ct.symbols * lay.unit {
                        " (shortened)"
                    } else {
                        ""
                    }
                ))
                .weak(),
            );
            ui.separator();
            ui.label("SizeFFT");
            egui::ComboBox::from_id_salt(("ofdm_survey_fft", self.id))
                .selected_text(self.survey_fft.to_string())
                .show_ui(ui, |ui| {
                    for f in SURVEY_FFT_SIZES {
                        ui.selectable_value(&mut self.survey_fft, f, f.to_string());
                    }
                });
        });
        let key: SurveyKey = (self.prep_gen, (pr.start + a, pr.start + b), self.survey_fft);
        if self.survey_cache.as_ref().is_none_or(|(k, _)| *k != key) {
            // At most MAX_SURVEY_SAMPLES samples: a few milliseconds, drawn at once.
            let sp = survey_spectrum(
                &self.signal,
                key.1,
                self.survey_fft,
                &sa_dsp::progress::no_progress,
            )
            .map_err(|e| e.to_string());
            self.survey_cache = Some((key, sp));
        }
        let Some((_, sp)) = &self.survey_cache else {
            return;
        };
        let sp = match sp {
            Ok(sp) => sp,
            Err(e) => {
                ui.label(RichText::new(e).color(RED));
                return;
            }
        };
        let green = crate::ui_kit::plot_ink(ui.visuals(), GREEN);
        let amber = crate::ui_kit::plot_ink(ui.visuals(), AMBER);
        let pts: PlotPoints<'_> = sp
            .db
            .iter()
            .enumerate()
            .map(|(k, &v)| [sp.freq(k), f64::from(v)])
            .collect();
        let floor = sp.db.iter().copied().fold(f32::MAX, f32::min);
        let band = pr.band;
        Plot::new(("ofdm_survey", self.id))
            .height((h * 0.8).max(160.0).min(ui.available_height().max(160.0)))
            .x_axis_label("Hz")
            .y_axis_label("dB")
            .show(ui, |pu| {
                pu.line(
                    Line::new("spectrum", pts)
                        .color(green)
                        .fill(f32::max(floor, -200.0)),
                );
                if let Some((lo, hi)) = band {
                    pu.vline(VLine::new("H band", lo).color(amber));
                    pu.vline(VLine::new("H band", hi).color(amber));
                }
            })
            .response
            .on_hover_text(
                "Spectrum of the Find CT window: a preamble tone is one line, the OFDM band a \
                 flat block of channels. Move the slider to where the OFDM begins, then press \
                 Find CT",
            );
    }

    fn results_table(&mut self, ui: &mut egui::Ui, h: f32) {
        let Some(r) = &self.ct_result else {
            ui.label(RichText::new("Press Find CT").weak());
            return;
        };
        let mut rows: Vec<CtCandidate> = r.candidates.clone();
        if self.sort_by_k {
            rows.sort_by(|a, b| a.k.total_cmp(&b.k));
        }
        let mut clicked: Option<(CtCandidate, bool)> = None;
        let mut sort = None;
        crate::export::csv_button(ui, "find_ct", || sa_analysis::export::ct_table(&rows));
        egui::ScrollArea::vertical()
            .id_salt(("ofdm_results", self.id))
            .max_height(h)
            .show(ui, |ui| {
                egui::Grid::new(("ofdm_grid", self.id))
                    .striped(true)
                    .spacing([10.0, 2.0])
                    .show(ui, |ui| {
                        if ui
                            .selectable_label(!self.sort_by_k, RichText::new("Am").strong())
                            .on_hover_text("Sort by triangle amplitude")
                            .clicked()
                        {
                            sort = Some(false);
                        }
                        for hd in ["SR", "LU", "LG", "LS", "Br", "Shift"] {
                            ui.label(RichText::new(hd).strong());
                        }
                        if ui
                            .selectable_label(self.sort_by_k, RichText::new("K").strong())
                            .on_hover_text("Sort by K = LG/LU")
                            .clicked()
                        {
                            sort = Some(true);
                        }
                        ui.end_row();
                        for c in &rows {
                            let sel = self.cand.is_some_and(|s| s.lu == c.lu && s.ls == c.ls);
                            let resp = ui.selectable_label(sel, format!("{:.3}", c.am));
                            if resp.double_clicked() {
                                clicked = Some((*c, true));
                            } else if resp.clicked() {
                                clicked = Some((*c, false));
                            }
                            let mono = |s: String| RichText::new(s).monospace().size(11.5);
                            ui.label(mono(format!("{}", c.sr)));
                            ui.label(mono(format!("{}", c.lu)));
                            ui.label(mono(format!("{}", c.lg)));
                            ui.label(mono(format!("{}", c.ls)));
                            ui.label(mono(format!("{:.4}", c.br)));
                            ui.label(mono(format!("{:.3}", c.shift)));
                            let (n, d) = ofdm::reduce(c.lg as u64, c.lu as u64);
                            let magic = kcalc::magic_name(c.lg, c.lu);
                            let t = mono(format!("{:.4} ({n}/{d})", c.k));
                            let l = ui.label(if magic.is_some() { t.color(YELLOW) } else { t });
                            if let Some(m) = magic {
                                l.on_hover_text(format!("Magic K: {m}"));
                            }
                            ui.end_row();
                        }
                    });
            });
        if let Some(s) = sort {
            self.sort_by_k = s;
        }
        if let Some((c, double)) = clicked {
            self.select(c);
            if double {
                self.chp = self.channel_params_from_candidate();
                self.tab = Tab::Channels;
                self.start_channels();
            }
        }
    }

    /// [`OfdmWin::tri_ls`] is the exact LS of an ADP result (not Find CT's LS).
    fn tri_ls_is_exact(&self) -> bool {
        matches!((self.cand, &self.adp), (Some(c), Some(a)) if a.lu == c.lu && (a.ls - c.ls as f64).abs() < 3.0)
    }

    /// LS of the triangle map: the exact (fractional) LS of ADP when it ran on this
    /// candidate, else the candidate's fractional LS from Find CT (`ls_frac`) when the integer
    /// LS would smear the shown symbols, else the integer LS.
    fn tri_ls(&self) -> f64 {
        match (self.cand, &self.adp) {
            (Some(c), Some(a)) if a.lu == c.lu && (a.ls - c.ls as f64).abs() < 3.0 => a.ls,
            // Find CT's fractional LS when the integer one would smear the shown symbols by
            // more than a sample (SR ≠ Fd); at Fd the integer (ls_frac is a hair off it).
            (Some(c), _)
                if c.ls_frac.is_finite()
                    && (c.ls_frac - c.ls as f64).abs() <= 0.5
                    && (c.ls_frac - c.ls as f64).abs() * self.tri_symbols.max(1) as f64 > 1.0 =>
            {
                c.ls_frac
            }
            (Some(c), _) => c.ls as f64,
            _ => 0.0,
        }
    }

    /// Symbols of the triangle map, capped so that `symbols × LS ≤ MAX_TRI_SAMPLES`.
    fn tri_symbols_capped(&self, ls: f64) -> usize {
        self.tri_symbols
            .min(((MAX_TRI_SAMPLES as f64 / ls.max(1.0)) as usize).max(2))
    }

    /// Key of the triangle map for the current state.
    fn tri_key(&self) -> Option<TriKey> {
        let c = self.cand?;
        let ls = self.tri_ls();
        Some((
            self.prep_gen,
            c.lu,
            c.lg,
            ls.to_bits(),
            self.tri_start,
            self.tri_symbols_capped(ls),
        ))
    }

    /// The triangle map and stability of the current state, computed in a background job;
    /// until it is ready the last map (possibly of an older key) is shown.
    fn triangle(&mut self) -> Option<(TriangleMap, Option<Stability>)> {
        let key = self.tri_key()?;
        let stale = self.tri_cache.as_ref().is_none_or(|(k, _, _, _)| *k != key);
        // A job of an outdated key is cancelled (its ADP refinement can take a while).
        if stale
            && let (Some(j), Some(k)) = (&self.tri_job, self.tri_job_key)
            && k != key
        {
            j.cancel();
        }
        if stale
            && self.tri_job.is_none()
            && let (Some(pr), Some(c)) = (self.prep.clone(), self.cand)
        {
            let (lu, lg, ls, start, k) = (key.1, key.2, f64::from_bits(key.3), key.4, key.5);
            // Stability at the exact LS, as the CLI ([`ofdm::adp::candidate_stability`]): the
            // ADP LS of this candidate when there is one, else the ADP refinement seeded with
            // Find CT's ls_frac (cached per candidate; the integer LS of Find CT drifts at
            // SR ≠ Fd and makes a stable triangle look unstable).
            let ekey: ExactKey = (self.prep_gen, c.lu, c.lg, c.ls_frac.to_bits());
            let known: Option<Option<f64>> = if self.tri_ls_is_exact() {
                Some(Some(ls))
            } else {
                self.exact_ls.filter(|(k, _)| *k == ekey).map(|(_, v)| v)
            };
            let seed = c.ls_frac;
            self.tri_job_key = Some(key);
            self.tri_job = Some(sa_jobs::spawn("OFDM triangle", move |ctx| {
                let t = ofdm::triangle_map(&pr.z, lu, lg, ls, start, k);
                let (exact, computed) = match known {
                    Some(v) => (v, None),
                    None => {
                        let prog = crate::loader::job_progress(ctx, 1.0);
                        let v = match ofdm::adp::exact_ls(
                            &pr.z, pr.sr, pr.real, pr.band, lu, lg, seed, &prog,
                        ) {
                            Ok(v) => v,
                            Err(_) => return Err(sa_jobs::Cancelled),
                        };
                        (v, Some((ekey, v)))
                    }
                };
                let s = stability(&pr.z, lu, lg, exact.unwrap_or(ls), start, k);
                Ok(Ok((key, t, s, computed)))
            }));
        }
        let (_, t, s, _) = self.tri_cache.as_ref()?;
        Some((t.clone()?, s.clone()))
    }

    fn triangle_panel(&mut self, ui: &mut egui::Ui, h: f32) {
        let Some(c) = self.cand else {
            ui.label(RichText::new("No candidate").weak());
            return;
        };
        let n = self.prep.as_ref().map_or(0, |p| p.z.len());
        // Stepping controls (O-5).
        ui.horizontal_wrapped(|ui| {
            ui.label("Step");
            ui.add(crate::ui_kit::NumDrag::new(&mut self.step).range(1..=c.ls.max(1)))
                .on_hover_text("Samples per step (counts)");
            if ui.button("◀").on_hover_text("Back by counts").clicked() {
                self.set_tri_start(self.tri_start.saturating_sub(self.step));
            }
            if ui.button("▶").on_hover_text("Forward by counts").clicked() {
                self.set_tri_start((self.tri_start + self.step).min(n.saturating_sub(1)));
            }
            ui.separator();
            if ui
                .button("◀ symbol")
                .on_hover_text("Back by one symbol (LS)")
                .clicked()
            {
                self.set_tri_start(self.tri_start.saturating_sub(c.ls));
            }
            if ui
                .button("symbol ▶")
                .on_hover_text("Forward by one symbol (LS)")
                .clicked()
            {
                self.set_tri_start((self.tri_start + c.ls).min(n.saturating_sub(1)));
            }
            ui.separator();
            ui.label("Symbols");
            ui.add(
                egui::Slider::new(&mut self.tri_symbols, 2..=400)
                    .logarithmic(true)
                    .show_value(false),
            )
            .on_hover_text("The triangle must not move when this changes (O-5)");
            ui.add(crate::ui_kit::NumDrag::new(&mut self.tri_symbols).range(2..=400))
                .on_hover_text("The triangle must not move when this changes (O-5)");
            ui.label(format!("start {}", self.tri_start));
        });
        let Some((t, stab)) = self.triangle() else {
            if self.tri_job.is_some() {
                ui.label(RichText::new("computing the triangle…").weak());
            } else {
                ui.label(RichText::new("The fragment is too short for this start").color(RED));
            }
            return;
        };
        let mut info = format!(
            "LU {}  LG {}  LS {:.4}  Am {:.3}  apex {:.1}  CP phase {:+.1}°  raw triangle {}",
            c.lu,
            c.lg,
            t.ls,
            t.am,
            t.apex,
            t.phase.to_degrees(),
            if t.positive { "positive" } else { "negative" }
        );
        if let Some(m) = self.marker {
            info.push_str(&format!("  LU marker {m:.0}"));
        }
        ui.label(RichText::new(info).monospace().size(11.5));
        if let Some(s) = &stab {
            let txt = format!(
                "Stability (LS {:.4}): apex spread {:.2} samples over {} tests, score {:.2} — {}",
                s.ls,
                s.spread,
                s.apexes.len(),
                s.score,
                if s.stable { "stable" } else { "UNSTABLE" }
            );
            ui.label(RichText::new(txt).color(if s.stable { GREEN } else { RED }))
                .on_hover_text(
                    s.apexes
                        .iter()
                        .map(|(k, a)| format!("{k}: apex {a:.2}"))
                        .collect::<Vec<_>>()
                        .join("\n"),
                );
        }
        // Triangle map (O-4): auto scale shows the whole symbol up to 30 samples/px, beyond
        // that 25 samples/px centred on the apex; the wheel (or the field) zooms.
        let nv = t.values.len().max(1);
        let width = ui.available_width().max(200.0);
        let fit = nv as f32 / width;
        ui.horizontal(|ui| {
            let mut auto = self.tri_spp.is_none();
            if ui
                .checkbox(&mut auto, "Auto scale")
                .on_hover_text("Whole symbol up to 30 samples/px, otherwise 25 samples/px")
                .changed()
            {
                self.tri_spp = if auto { None } else { Some(fit.min(25.0)) };
            }
            if let Some(spp) = &mut self.tri_spp {
                ui.add(
                    crate::ui_kit::NumDrag::new(spp)
                        .range(0.02..=fit.max(0.05))
                        .speed(0.05)
                        .suffix(" samples/px"),
                );
            }
            if crate::plot_util::zoom_reset_button(ui, true) {
                self.tri_spp = None;
                self.tri_pan = 0.0;
                self.tri_rot = 0.0;
            }
            if ui
                .checkbox(&mut self.tri_follow, "Centre on click")
                .on_hover_text(
                    "A click on the map also scrolls it so that the clicked point is in the \
                     centre (O-9)",
                )
                .changed()
                && !self.tri_follow
            {
                self.tri_rot = 0.0;
            }
        });
        let spp = self
            .tri_spp
            .unwrap_or(if fit <= 30.0 { fit } else { 25.0 })
            .clamp(0.02, fit.max(0.02));
        let span = (width * spp) as f64;
        let full_view = span >= nv as f64 - 1e-9;
        let v0 = if full_view {
            // The whole circular map, rotated by a centring click (O-9).
            if self.tri_follow { self.tri_rot } else { 0.0 }
        } else {
            t.apex - span / 2.0 + self.tri_pan
        };
        let size = Vec2::new(width, (h * 0.42).max(140.0));
        let (resp, painter) = ui.allocate_painter(size, Sense::click_and_drag());
        let rect = resp.rect;
        self.tri_rect = rect;
        painter.rect_filled(rect, 2.0, Color32::from_rgb(12, 14, 30));
        let ymax = t.values.iter().copied().fold(0.0f32, f32::max).max(1e-6) * 1.08;
        let rel = |i: f64| (i - v0).rem_euclid(nv as f64);
        let x_of = |i: f64| rect.left() + ((rel(i) + 0.5) / spp as f64) as f32;
        let visible = |i: f64| rel(i) < span;
        let y_of = |v: f32| rect.bottom() - (v.max(0.0) / ymax) * (rect.height() - 14.0);
        let px_per = 1.0 / spp;
        for (i, &v) in t.values.iter().enumerate() {
            if v <= 0.0 || !visible(i as f64) {
                continue;
            }
            let x = x_of(i as f64);
            painter.line_segment(
                [Pos2::new(x, rect.bottom()), Pos2::new(x, y_of(v))],
                Stroke::new(px_per.max(1.0), Color32::from_rgb(70, 150, 255)),
            );
        }
        if visible(t.apex) {
            let apex_x = x_of(t.apex);
            painter.line_segment(
                [
                    Pos2::new(apex_x, rect.top()),
                    Pos2::new(apex_x, rect.bottom()),
                ],
                Stroke::new(1.0, GREEN.gamma_multiply(0.7)),
            );
        }
        if (resp.clicked() || resp.dragged())
            && let Some(p) = resp.interact_pointer_pos()
        {
            let i = (v0 + f64::from((p.x - rect.left()) * spp) - 0.5).round();
            self.marker = Some(i.rem_euclid(t.ls));
            // O-9: the map comes to the pointer (a click, not every frame of a drag).
            if self.tri_follow && resp.clicked() {
                let (rot, pan) = centre_on(i, t.apex, nv, full_view);
                self.tri_rot = rot;
                self.tri_pan = pan.unwrap_or(self.tri_pan);
            }
        }
        // Cursor (U-14): a click / drag puts the LU marker anywhere (crosshair); resize on the
        // marker line and while dragging it.
        let lu_x = self.marker.filter(|&m| visible(m)).map(x_of);
        crate::plot_cursor::apply(
            ui.ctx(),
            resp.hover_pos().map(|p| {
                match crate::plot_cursor::nearest(p.x, lu_x, crate::markers::PICK_PX) {
                    Some(_) => PlotHit::VMarker,
                    None => PlotHit::Select,
                }
            }),
            resp.dragged().then_some(PlotDrag::VMarker),
        );
        // Not while a field has the keyboard (its ←/→ move its caret or digit, U-39).
        if resp.hovered() && !ui.ctx().egui_wants_keyboard_input() {
            let d = ui.input(|i| {
                f64::from(i.key_pressed(egui::Key::ArrowRight) as i32)
                    - f64::from(i.key_pressed(egui::Key::ArrowLeft) as i32)
            });
            if d != 0.0
                && let Some(m) = self.marker
            {
                self.marker = Some((m + d).rem_euclid(t.ls));
            }
        }
        // Wheel / trackpad (U-10): scroll pans the (circular) map, pinch or Cmd/Ctrl + wheel
        // zooms around the pointer.
        let w = crate::plot_util::read_wheel(ui, resp.hovered());
        if w.zoom_x != 1.0 {
            let new = (spp / w.zoom_x as f32).clamp(0.02, fit.max(0.02));
            // From the first sample actually shown (0 in the fitted view, not the apex
            // centring): the sample under the pointer (or the centre) stays there.
            let x = resp
                .hover_pos()
                .map_or(f64::from(width) / 2.0, |p| f64::from(p.x - rect.left()));
            self.tri_pan = tri_pan_for_zoom(v0, spp, new, x, t.apex, width, nv);
            self.tri_spp = Some(new);
        }
        if w.pan != 0.0 && span < nv as f64 - 1e-9 {
            self.tri_pan = (self.tri_pan - f64::from(w.pan * spp)).rem_euclid(nv as f64);
        }
        if let Some(m) = self.marker
            && visible(m)
        {
            let x = x_of(m);
            painter.line_segment(
                [Pos2::new(x, rect.top()), Pos2::new(x, rect.bottom())],
                Stroke::new(2.0, YELLOW),
            );
            painter.text(
                Pos2::new(x + 3.0, rect.top() + 2.0),
                egui::Align2::LEFT_TOP,
                "LU",
                egui::FontId::proportional(12.0),
                YELLOW,
            );
        }
        painter.text(
            rect.right_top() + Vec2::new(-4.0, 2.0),
            egui::Align2::RIGHT_TOP,
            format!(
                "{:.2} samples/px, {} symbols from {}",
                spp, t.symbols, t.start
            ),
            egui::FontId::proportional(11.0),
            Color32::from_gray(170),
        );
        resp.on_hover_text(
            "Correlation triangle: x = FFT start within the symbol. Click / drag (or ←/→) the \
             yellow LU marker; put it on the rising (left) side",
        );
        // Review monitor (O-6).
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label("Review");
            let max = n.saturating_sub(REVIEW_LEN);
            ui.add(egui::Slider::new(&mut self.review_start, 0..=max).show_value(false))
                .on_hover_text("Monitor window of 1024 samples (O-6)");
            ui.add(crate::ui_kit::NumDrag::new(&mut self.review_start).range(0..=max))
                .on_hover_text("Monitor window of 1024 samples (O-6)");
            ui.label("start");
            if crate::plot_util::zoom_reset_button(ui, true) {
                self.review_full = true;
            }
        });
        let review_full = std::mem::take(&mut self.review_full);
        let Some(pr) = &self.prep else {
            return;
        };
        let a = self.review_start.min(pr.z.len());
        let b = (a + REVIEW_LEN).min(pr.z.len());
        let pts: PlotPoints<'_> = (a..b).map(|i| [i as f64, f64::from(pr.z[i].re)]).collect();
        let ls = t.ls;
        let apex0 = self.tri_start as f64 + t.apex;
        let plot = Plot::new(("ofdm_review", self.id))
            .height(ui.available_height().max(80.0))
            .show_axes([true, false]);
        let spec = crate::plot_util::NavSpec {
            id: egui::Id::unique(("ofdm_review_nav", self.id)),
            full_x: (a as f64, (b.max(a + 2) - 1) as f64),
            min_span_x: 4.0,
            full_y: None,
            full_now: review_full,
        };
        // Readable on the white plot of the light theme too (U-12).
        let (cyan, yellow) = (
            crate::ui_kit::plot_ink(ui.visuals(), CYAN),
            crate::ui_kit::plot_ink(ui.visuals(), YELLOW),
        );
        let sinc = &mut self.review_sinc;
        let mut used = None;
        let review = crate::plot_util::nav_plot(ui, plot, spec, |pu| {
            // Zoomed in past 4 points per sample: the band-limited reconstruction of I (U-9).
            let z = &pr.z;
            let re = |i: usize| z[i].re;
            let pts =
                crate::plot_util::plot_sinc(pu, z.len(), (0.0, 1.0), &re, (a, b), sinc, &mut used)
                    .map_or(pts, PlotPoints::from);
            pu.line(Line::new("signal", pts).color(cyan));
            // CP of every symbol in view: from apex − LG to apex.
            let k0 = ((a as f64 - apex0) / ls).floor() as i64;
            let k1 = ((b as f64 - apex0) / ls).ceil() as i64 + 1;
            let inside = |x: f64| x >= a as f64 && x < b as f64;
            for k in k0..=k1 {
                let u = apex0 + k as f64 * ls;
                if inside(u) {
                    pu.vline(VLine::new("useful start", u).color(yellow.gamma_multiply(0.8)));
                }
                let cs = u - c.lg as f64;
                if inside(cs) {
                    pu.vline(VLine::new("CP start", cs).color(GREEN.gamma_multiply(0.5)));
                }
            }
        });
        crate::plot_util::sinc_settle(ui, used, &review.plot.transform);
    }

    // ---------------------------------------------------------------- ADP

    fn adp_tab(&mut self, ui: &mut egui::Ui, actions: &mut Vec<OfdmAction>) {
        ui.horizontal_wrapped(|ui| {
            match self.cand {
                Some(c) => ui.label(format!("Candidate LU {} LG {} LS {}", c.lu, c.lg, c.ls)),
                None => ui.label(RichText::new("Run Find CT and pick a candidate").weak()),
            };
            ui.separator();
            ui.label("Block");
            ui.add(crate::ui_kit::NumDrag::new(&mut self.adp_block).range(adp_min()..=200))
                .on_hover_text("Symbols per block of the Br refinement (20–30, at least 6)");
            ui.label("symbols, iterations");
            ui.add(crate::ui_kit::NumDrag::new(&mut self.adp_iterations).range(1..=6));
            if let Some(j) = &self.adp_job {
                if ui.button("Stop").clicked() {
                    j.cancel();
                }
                ui.add(egui::ProgressBar::new(j.progress()).desired_width(140.0));
            } else if crate::tour::anchored(
                ui.add_enabled(
                    self.cand.is_some(),
                    egui::Button::new(RichText::new("ADP").strong()),
                )
                .on_hover_text(
                    "Recheck CT, exact Br, frequency offset, positive triangle, channels \
                         (O-10)",
                ),
                "ofdm:adp",
            ) {
                self.start_adp();
            }
            ui.separator();
            ui.label("Assume K").on_hover_text(
                "K = LG/LU taken as exact for the fine frequency stage (e.g. a Magic K: \"Assume \
                 this K\" in List of K / Calculator K fills it). Empty: none. Refused if it \
                 disagrees with the measured LU/LS; unverified otherwise.",
            );
            let edit = ui.add(
                egui::TextEdit::singleline(&mut self.assume_k_text)
                    .hint_text("n/d")
                    .desired_width(70.0),
            );
            if edit.changed() {
                self.assume_k = parse_fraction(&self.assume_k_text);
            }
            if self.assume_k.is_some() && ui.small_button("Clear").clicked() {
                self.set_assume_k(None);
            }
            if !self.assume_k_text.trim().is_empty() && self.assume_k.is_none() {
                ui.label(RichText::new("n/d expected").color(RED));
            }
            ui.label(armed_text(self.assume_k));
        });
        let Some(r) = self.adp.clone() else {
            return;
        };
        ui.separator();
        reliability_banner(ui, &r);
        assumed_banner(ui, &r);
        let unrel = match r.reliability {
            ofdm::OfdmReliability::Reliable => "",
            ofdm::OfdmReliability::Weak => "  (uncertain)",
            ofdm::OfdmReliability::None => "  (not meaningful)",
        };
        egui::Grid::new(("ofdm_adp", self.id))
            .striped(true)
            .spacing([24.0, 4.0])
            .show(ui, |ui| {
                let big = |s: String| RichText::new(s).monospace().size(15.0).strong();
                let row = |ui: &mut egui::Ui, k: &str, v: String| {
                    ui.label(k);
                    ui.label(big(v));
                    ui.end_row();
                };
                row(ui, "Br", br_text(r.br, r.br_uncertainty));
                row(
                    ui,
                    "Channels",
                    format!(
                        "{}  (bins {}…{}){unrel}",
                        r.channels, r.first_bin, r.last_bin
                    ),
                );
                row(
                    ui,
                    "Frequency shift",
                    format!(
                        "{:+.4} Hz  ({}, k = 2; {})",
                        r.offset_hz,
                        pm(r.offset_unc_hz),
                        r.offset_method
                    ),
                );
                row(
                    ui,
                    "  coarse (CP)",
                    format!(
                        "{:+.4} Hz  ({}, k = 2; unconditional)",
                        r.offset_coarse_hz,
                        pm(r.offset_coarse_unc_hz)
                    ),
                );
                row(
                    ui,
                    "LU / LG / LS",
                    format!("{} / {} / {:.4}", r.lu, r.lg, r.ls),
                );
                row(ui, "LU (exact at this SR)", format!("{:.4}", r.lu_frac));
                row(ui, "Shift = SR/LU", format!("{:.5} Hz", r.shift));
                let kf = match r.k_frac {
                    Some((a, b)) if r.k_frac_proven => format!(" (= {a}/{b})"),
                    Some((a, b)) => format!(" (≈ {a}/{b})"),
                    None => String::new(),
                };
                row(ui, "K", format!("{:.5}{kf}{unrel}", r.k));
                row(
                    ui,
                    "Channel band",
                    format!(
                        "{} … {} Hz",
                        fmt_freq(r.band_hz.0, HZ_DEC),
                        fmt_freq(r.band_hz.1, HZ_DEC)
                    ),
                );
                row(
                    ui,
                    "Triangle",
                    format!(
                        "Am {:.3}, was {} (CP phase {:+.1}°)",
                        r.am,
                        if r.positive_before {
                            "positive"
                        } else {
                            "negative"
                        },
                        r.phase.to_degrees()
                    ),
                );
                let its: Vec<String> = r.iterations.iter().map(|b| format!("{b:.6}")).collect();
                row(
                    ui,
                    "Iterations",
                    format!(
                        "{}  ({} blocks × {})",
                        its.join(" → "),
                        r.blocks,
                        r.block_symbols
                    ),
                );
                if let Some(b) = self.br_before {
                    let ch = kcalc::br_change(b, r.br);
                    row(
                        ui,
                        "Br before / change",
                        format!("{b:.6} → {:.6}  ({:.5} %)", r.br, ch * 100.0),
                    );
                }
            });
        // The reliability message is the banner above, not repeated here.
        // Neither is the assumed-K note (the amber banner).
        let skip = usize::from(r.reliability != ofdm::OfdmReliability::Reliable);
        for w in r
            .warnings
            .iter()
            .skip(skip)
            .filter(|w| r.assumed_no_gain.as_ref() != Some(*w))
        {
            ui.label(RichText::new(format!("⚠ {w}")).color(YELLOW));
        }
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            if ui
                .button("Set Params")
                .on_hover_text("Br, Shift and LU/LG into the document's parameters (G-5)")
                .clicked()
            {
                let sr = self.prep.as_ref().map_or(0.0, |p| p.sr);
                actions.push(OfdmAction::SetParams {
                    br: r.br,
                    shift: r.shift,
                    info: sa_core::OfdmInfo {
                        lu: r.lu as u32,
                        lg: r.lg as u32,
                        sr,
                        channels: Some(r.channels as u32),
                        offset_hz: Some(r.offset_hz),
                    },
                    carrier: (r.band_hz.0 + r.band_hz.1) / 2.0,
                });
                self.status = Some("Params set".into());
            }
            if ui
                .button("Shift to optimal position")
                .on_hover_text(
                    "New document shifted by −offset: channels on the FFT bins, positive triangle",
                )
                .clicked()
            {
                actions.push(OfdmAction::Shift {
                    hz: -r.offset_hz,
                    br_before: r.br,
                });
            }
            if ui
                .button("Use virtual shift")
                .on_hover_text("Channel analysis with this offset (the signal is not moved)")
                .clicked()
            {
                let p = ChannelParams::from_adp(&r, self.prep.as_ref().and_then(|pr| pr.band));
                self.chp = Some(p);
                self.chp_from_adp = Some(p);
                self.tab = Tab::Channels;
                self.start_channels();
            }
            if ui.button("Calculator K").clicked() {
                self.tab = Tab::CalcK;
                self.run_k_list();
            }
        });
    }

    // ---------------------------------------------------------------- Calculator K

    fn calc_tab(&mut self, ui: &mut egui::Ui, actions: &mut Vec<OfdmAction>) {
        ui.horizontal_wrapped(|ui| {
            ui.label("Br");
            precise_value(
                ui,
                crate::ui_kit::NumDrag::new(&mut self.k_br)
                    .speed(0.001)
                    .max_decimals(6),
            );
            ui.label("Shift");
            precise_value(
                ui,
                crate::ui_kit::NumDrag::new(&mut self.k_shift)
                    .speed(0.001)
                    .max_decimals(5),
            );
            ui.label("tolerance");
            precise_value(
                ui,
                crate::ui_kit::NumDrag::new(&mut self.k_tol)
                    .range(1e-5..=0.05)
                    .speed(0.0005)
                    .max_decimals(4),
            );
            let r = ui
                .button(RichText::new("List of K").strong())
                .on_hover_text(
                    "SRnew = n·Br in [SR, 2·SR]; odd LU and implausible entries removed (O-20)",
                );
            crate::tour::anchor(ui, "ofdm:klist", r.rect);
            if r.clicked() {
                self.run_k_list();
            }
            if ui.checkbox(&mut self.k_by_k, "sort by K").changed()
                && let Some(l) = &mut self.k_list
            {
                if self.k_by_k {
                    kcalc::sort_by_k(&mut l.entries);
                } else {
                    l.entries.sort_by(|a, b| a.score.total_cmp(&b.score));
                }
            }
        });
        let h = ui.available_height();
        ui.horizontal_top(|ui| {
            ui.vertical(|ui| {
                ui.set_width(560.0);
                self.k_table(ui, h * 0.62, actions);
            });
            ui.separator();
            ui.vertical(|ui| {
                self.magic_table(ui);
                ui.separator();
                self.calculator(ui);
            });
        });
    }

    fn k_table(&mut self, ui: &mut egui::Ui, h: f32, actions: &mut Vec<OfdmAction>) {
        let Some(l) = &self.k_list else {
            ui.label(RichText::new("Run ADP, then List of K").weak());
            return;
        };
        ui.label(format!(
            "{} considered → {} odd LU removed, {} implausible removed → {} left",
            l.considered,
            l.removed_odd,
            l.removed_implausible,
            l.entries.len()
        ));
        let mut pick = None;
        egui::ScrollArea::vertical()
            .id_salt(("ofdm_k", self.id))
            .max_height(h)
            .show(ui, |ui| {
                egui::Grid::new(("ofdm_kgrid", self.id))
                    .striped(true)
                    .spacing([10.0, 2.0])
                    .show(ui, |ui| {
                        for hd in ["#", "SRnew (Fd)", "LS", "LU", "LG", "K", "dev", "Magic K"] {
                            ui.label(RichText::new(hd).strong());
                        }
                        ui.end_row();
                        for (i, e) in l.entries.iter().enumerate().take(300) {
                            let sel = self.k_selected == Some(i);
                            if ui.selectable_label(sel, format!("{}", i + 1)).clicked() {
                                pick = Some(i);
                            }
                            let m = |s: String| {
                                let t = RichText::new(s).monospace().size(11.5);
                                if e.magic.is_some() {
                                    t.color(YELLOW)
                                } else {
                                    t
                                }
                            };
                            ui.label(m(format!("{:.6}", e.sr_new)));
                            ui.label(m(format!("{}", e.ls)));
                            ui.label(m(format!("{}", e.lu)));
                            ui.label(m(format!("{}", e.lg)));
                            ui.label(m(format!("{:.5} ({}/{})", e.k, e.k_frac.0, e.k_frac.1)));
                            ui.label(m(format!("{:.3}", e.dev)));
                            ui.label(m(e.magic.clone().unwrap_or_default()));
                            ui.end_row();
                        }
                    });
            });
        if let Some(i) = pick {
            self.k_selected = Some(i);
        }
        let entry = self.k_selected.and_then(|i| l.entries.get(i)).cloned();
        let mut arm = None;
        ui.horizontal(|ui| {
            // Explicit: the selected row's K is assumed only on request.
            if let Some(e) = entry.as_ref()
                && ui
                    .button(format!("Assume this K ({}/{})", e.k_frac.0, e.k_frac.1))
                    .on_hover_text(
                        "The next ADP takes this K as exact for its fine frequency stage \
                         (unverified; shown next to the ADP button)",
                    )
                    .clicked()
            {
                arm = Some(e.k_frac);
            }
            let fd = entry.as_ref().map(|e| kcalc::fd_for(self.k_br, e.ls));
            if ui
                .add_enabled(
                    fd.is_some(),
                    egui::Button::new(
                        RichText::new(match fd {
                            Some(f) => format!("Resample to Fd = LS·Br = {f:.6} Hz"),
                            None => "Resample to Fd = LS·Br".into(),
                        })
                        .strong(),
                    ),
                )
                .on_hover_text(
                    "New document at the fractional rate Fd; Find CT and ADP are repeated there \
                     and Br is compared (O-23)",
                )
                .clicked()
                && let Some(f) = fd
            {
                actions.push(OfdmAction::Resample {
                    sr: f,
                    br_before: self.k_br,
                    // An armed assumption carries over (shown armed in the new window).
                    assume_k: self.assume_k,
                });
            }
            ui.label(armed_text(self.assume_k));
        });
        if let Some(k) = arm {
            self.set_assume_k(Some(k));
        }
    }

    fn magic_table(&self, ui: &mut egui::Ui) {
        ui.label(RichText::new("Magic K (reference)").strong());
        let found: Vec<(u64, u64)> = self
            .k_list
            .iter()
            .flat_map(|l| l.entries.iter().take(10).map(|e| e.k_frac))
            .chain(self.cand.map(|c| ofdm::reduce(c.lg as u64, c.lu as u64)))
            .collect();
        egui::Grid::new(("ofdm_magic", self.id))
            .striped(true)
            .show(ui, |ui| {
                for m in ofdm::MAGIC_K {
                    let hit = found.contains(&(u64::from(m.num), u64::from(m.den)));
                    let c = if hit { YELLOW } else { Color32::from_gray(190) };
                    ui.label(RichText::new(m.name).color(c));
                    ui.label(
                        RichText::new(format!("{}/{}", m.num, m.den))
                            .monospace()
                            .color(c),
                    );
                    ui.label(RichText::new(format!("{:.5}", m.k())).monospace().color(c));
                    ui.label(if hit {
                        RichText::new("◀ match").color(YELLOW)
                    } else {
                        RichText::new("")
                    });
                    ui.end_row();
                }
            });
    }

    fn calculator(&mut self, ui: &mut egui::Ui) {
        ui.label(RichText::new("Shift / Br / K calculator").strong())
            .on_hover_text("LU/LG pairs for even LU from N to 3N; a fractional LG flags an inconsistency (O-22)");
        ui.horizontal_wrapped(|ui| {
            ui.label("Shift");
            precise_value(
                ui,
                crate::ui_kit::NumDrag::new(&mut self.calc_shift)
                    .speed(0.01)
                    .max_decimals(5),
            );
            ui.radio_value(&mut self.calc_use_k, false, "Br");
            let on = !self.calc_use_k;
            ui.add_enabled_ui(on, |ui| {
                precise_value(
                    ui,
                    crate::ui_kit::NumDrag::new(&mut self.calc_br)
                        .speed(0.01)
                        .max_decimals(6),
                )
            });
            ui.radio_value(&mut self.calc_use_k, true, "K");
            let on = self.calc_use_k;
            ui.add_enabled_ui(on, |ui| {
                precise_value(
                    ui,
                    crate::ui_kit::NumDrag::new(&mut self.calc_k)
                        .speed(0.001)
                        .max_decimals(5),
                )
            });
            ui.label("N");
            ui.add(crate::ui_kit::NumDrag::new(&mut self.calc_n).range(2..=4096));
        });
        let pairs = kcalc::lu_lg_pairs(
            self.calc_shift,
            (!self.calc_use_k).then_some(self.calc_br),
            self.calc_use_k.then_some(self.calc_k),
            self.calc_n,
        );
        let mut assume = None;
        egui::ScrollArea::vertical()
            .id_salt(("ofdm_calc", self.id))
            .max_height(ui.available_height().max(60.0))
            .show(ui, |ui| {
                egui::Grid::new(("ofdm_calc_grid", self.id))
                    .striped(true)
                    .show(ui, |ui| {
                        for hd in ["LU", "LG", "Fd", "K", "", ""] {
                            ui.label(RichText::new(hd).strong());
                        }
                        ui.end_row();
                        for p in pairs
                            .iter()
                            .filter(|p| !p.fractional)
                            .chain(pairs.iter().filter(|p| p.fractional).take(40))
                        {
                            let c = if p.fractional {
                                RED
                            } else if p.magic.is_some() {
                                YELLOW
                            } else {
                                GREEN
                            };
                            let m = |s: String| RichText::new(s).monospace().size(11.5).color(c);
                            ui.label(m(format!("{}", p.lu)));
                            ui.label(m(format!("{:.3}", p.lg)));
                            ui.label(m(format!("{:.4}", p.fd)));
                            ui.label(m(format!("{:.5}", p.k)));
                            let mut note = if p.fractional {
                                "fractional LG".to_string()
                            } else {
                                p.magic.clone().unwrap_or_default()
                            };
                            if p.extended {
                                note.push_str(" (extended > 3N)");
                            }
                            ui.label(m(note));
                            // A Magic K row: an explicit button assumes it for the next ADP.
                            if p.magic.is_some() && !p.fractional {
                                let k = sa_analysis::ofdm::reduce(p.lg.round() as u64, p.lu as u64);
                                if ui
                                    .small_button("Assume this K")
                                    .on_hover_text(
                                        "The next ADP takes this K as exact (unverified)",
                                    )
                                    .clicked()
                                {
                                    assume = Some(k);
                                }
                            } else {
                                ui.label("");
                            }
                            ui.end_row();
                        }
                    });
            });
        if let Some(k) = assume {
            self.set_assume_k(Some(k));
        }
    }

    // ---------------------------------------------------------------- Channels

    fn channels_tab(&mut self, ui: &mut egui::Ui) {
        // The pointer over this tab (in this window, not one on top of it): ←/→, Home/End
        // select channels (U-11).
        let over_tab = ui.rect_contains_pointer(ui.max_rect());
        if self.chp.is_none() {
            self.chp = self.channel_params_from_candidate();
        }
        let Some(mut p) = self.chp else {
            ui.label(RichText::new("Run Find CT (and ADP) first").weak());
            return;
        };
        let before = p;
        if let Some(r) = self.adp.clone() {
            reliability_banner(ui, &r);
            assumed_banner(ui, &r);
        }
        let mut slot = self.row_h[ROW_PARAMS];
        stable_wrapped(ui, &mut slot, |ui| {
            ui.label(format!("LU {}  LG {}", p.lu, p.lg));
            ui.label("LS");
            precise_value(
                ui,
                crate::ui_kit::NumDrag::new(&mut p.ls)
                    .speed(0.001)
                    .max_decimals(4),
            );
            ui.label("timing");
            precise_value(
                ui,
                crate::ui_kit::NumDrag::new(&mut p.timing)
                    .speed(0.1)
                    .max_decimals(2),
            )
            .on_hover_text("Start of the useful part of a symbol, samples");
            ui.label("backoff");
            precise_value(
                ui,
                crate::ui_kit::NumDrag::new(&mut p.backoff)
                    .range(0.0..=p.lg as f64)
                    .speed(0.1),
            )
            .on_hover_text("FFT window start before the useful part (inside the CP)");
            ui.label("Virtual shift");
            let r = precise_value(
                ui,
                crate::ui_kit::NumDrag::new(&mut p.offset_hz)
                    .speed(0.01)
                    .max_decimals(4)
                    .suffix(" Hz"),
            )
            .on_hover_text(
                "The signal is multiplied by e^(−j2π·f·t) before the FFT; not moved \
                     physically (O-33). Adjust until the constellation stops rotating. A typed \
                     shift becomes the reference of Sync to pilot / Auto instead of ADP's (when \
                     ADP's offset is on a wrong branch) until Reset to ADP shift or a new ADP. \
                     While Show plays with Loop on, a committed change (the end of a drag, \
                     Enter, a keyboard or wheel step) analyses the channels again at the new \
                     shift by itself (LU, LG, LS and timing kept) and the playback goes on from \
                     First with the new result (O-45)",
            );
            // A committed edit (end of a drag, Enter / focus loss after typing, a step by
            // keyboard or wheel) to a value other than the analysed shift: the reference.
            let committed = r.drag_stopped()
                || r.lost_focus()
                || (r.changed() && !r.dragged() && !r.has_focus());
            let analysed = self.ch.as_ref().map(|a| a.params.offset_hz);
            if committed && analysed != Some(p.offset_hz) && self.typed_ref != Some(p.offset_hz) {
                self.note_typed_shift(p.offset_hz);
            }
            // Loop playback (O-45): the new shift applies to the playback by itself — after
            // a committed edit, or a step (Up / Down, the wheel) while the field is being
            // edited (not a typed character: typing commits on Enter / focus loss).
            let step = crate::ui_kit::stepped(ui, &r);
            if (committed || step) && self.loop_playing() {
                self.chp = Some(p);
                self.request_loop_rerun();
            }
            if ui
                .checkbox(&mut self.ch_from_sel, "From the start of the selection")
                .on_hover_text(
                    "Analyse the symbols from the start of the selection instead of the start \
                     of the search (Survey / Find CT): the same LU, LG, LS, timing and virtual \
                     shift, the symbol grid extended backwards; symbol 0 is the first whole \
                     symbol after the selection start (O-41)",
                )
                .changed()
            {
                self.chp = Some(p);
                self.start_channels();
            }
            // Analyze, or Stop and the progress while the analysis runs, in a slot of one
            // width: the row does not wrap differently while a job runs (GitHub #49).
            let slot_h = ui.spacing().interact_size.y;
            ui.allocate_ui_with_layout(
                Vec2::new(ANALYZE_SLOT_W, slot_h),
                egui::Layout::left_to_right(egui::Align::Center),
                |ui| {
                    ui.set_min_width(ANALYZE_SLOT_W);
                    if let Some(j) = &self.ch_job {
                        if ui.button("Stop").clicked() {
                            j.cancel();
                        }
                        let w = ui.available_width().max(30.0);
                        ui.add(egui::ProgressBar::new(j.progress()).desired_width(w));
                    } else if ui.button(RichText::new("Analyze").strong()).clicked() {
                        self.chp = Some(p);
                        self.start_channels();
                    }
                },
            );
        });
        self.row_h[ROW_PARAMS] = slot;
        if p != before {
            self.chp = Some(p);
        }
        let Some(a) = self.ch.clone() else {
            if self.ch_job.is_none() {
                ui.label(RichText::new("Press Analyze").weak());
            }
            return;
        };
        // Skipped while any widget has keyboard focus (a Tab-focused Symbol slider steps with
        // ←/→ itself, a text field edits).
        if over_tab && ui.memory(|m| m.focused().is_none()) {
            self.channel_keys(ui, &a);
        }
        self.tick_play(ui, &a);
        // PgUp / PgDn step one symbol (O-37), also while the Symbol slider has the focus.
        let focus = ui.memory(|m| m.focused());
        if over_tab && (focus.is_none() || focus == self.ch_rects.slider) {
            self.symbol_keys(ui, &a);
        }
        let mut slot = self.row_h[ROW_SYMBOL];
        stable_wrapped(ui, &mut slot, |ui| {
            // Symbol stepping (O-37): ◀ ▶ by exactly one symbol, the slider (←/→ when it has
            // the focus), the wheel over this group.
            let mut num_hover = false;
            let group = ui.horizontal(|ui| {
                ui.label("Symbol");
                let last = a.nsym.saturating_sub(1);
                if ui
                    .add_enabled(self.cur_symbol > 0, egui::Button::new("◀"))
                    .on_hover_text("Previous symbol (PgUp)")
                    .clicked()
                {
                    self.step_symbol(&a, -1);
                }
                let r = ui
                    .add(
                        egui::Slider::new(&mut self.cur_symbol, 0..=last)
                            .step_by(1.0)
                            .show_value(false),
                    )
                    .on_hover_text(
                        "Current symbol: ←/→ step it while the slider has the focus; the \
                         wheel here or ⌘/Ctrl + wheel over the constellation step one symbol",
                    );
                self.ch_rects.slider = Some(r.id);
                // The value box (U-39): typing, or the wheel on one of its digits.
                num_hover = ui
                    .add(crate::ui_kit::NumDrag::new(&mut self.cur_symbol).range(0..=last))
                    .on_hover_text("Current symbol (numbered from 0)")
                    .hovered();
                if ui
                    .add_enabled(self.cur_symbol < last, egui::Button::new("▶"))
                    .on_hover_text("Next symbol (PgDn)")
                    .clicked()
                {
                    self.step_symbol(&a, 1);
                }
                let time = |k: usize| {
                    a.symbol_starts.get(k).map_or(f64::NAN, |&u| {
                        (self.prep.as_ref().map_or(0, |p| p.start) as f64 + u) / a.sr
                    })
                };
                ui.label(
                    RichText::new(symbol_readout(
                        self.cur_symbol,
                        a.nsym,
                        time(self.cur_symbol),
                        time(last),
                    ))
                    .monospace(),
                )
                .on_hover_text(
                    "Current symbol (numbered from 0) of the analysed symbols, and the start of \
                     its useful part in the document",
                );
            });
            self.ch_rects.symbols = group.response.rect;
            let over = ui.rect_contains_pointer(group.response.rect) && !num_hover;
            let d = wheel_steps(ui, over, false, &mut self.sym_wheel);
            self.step_symbol(&a, d);
            ui.separator();
            let sel = self.sel_bin;
            // A margin bin of the spectrum has no analysed values to sync to (O-38).
            let stored = sel.is_some_and(|b| bin_is_stored(&a, b));
            // Without pilots a data channel is synced blind, from its M-th power (O-42).
            let blind_sync = sync_is_blind(&a, sel);
            let rf = self.shift_ref(&a);
            if ui
                .add_enabled(stored, egui::Button::new("Sync to pilot"))
                .on_hover_text(if blind_sync {
                    "No pilots: stop the rotation of the selected data channel blind, from the \
                     M-th power of its values (M = 4 for QAM / QPSK, 2 for BPSK, 8 for 8-PSK); \
                     its rotation becomes a virtual frequency correction (O-42)"
                } else {
                    "Stop the rotation of the selected pilot channel (a data channel syncs to the \
                     nearest pilot): its rotation becomes a virtual frequency correction, the \
                     alias nearest the reference (ADP's shift or a typed one); a coherent tone \
                     off the channels syncs to itself wherever it lies; a bin that is not \
                     coherent changes nothing (O-33)"
                })
                .on_disabled_hover_text(
                    "The selected bin is not analysed (a margin bin of the spectrum): select a \
                     channel or a bin inside the analysed bins",
                )
                .clicked()
                && let Some(b) = sel
            {
                match sync_fix(&a, b, rf) {
                    Fix::Apply(s, what) => {
                        let mut q = a.params;
                        q.offset_hz = s.offset_hz;
                        q.rotation = s.rotation;
                        self.chp = Some(q);
                        self.status = Some(sync_status(&what, &s));
                        self.start_channels();
                    }
                    Fix::Refused(m) => self.status = Some(m),
                    Fix::Nothing => {}
                }
            }
            let blind = auto_is_blind(&a);
            if ui
                .button(if blind { "Auto (blind)" } else { "Auto" })
                .on_hover_text(if blind {
                    "No pilots or service symbols: frequency and LS from the data channels \
                     themselves — the M-th power of their values (M = 4 for QAM / QPSK, 2 for \
                     BPSK, 8 for 8-PSK) per block of symbols, its common phase and slope over \
                     the channels fitted over the record: stops the absolute constellations \
                     (O-42)"
                } else {
                    "Frequency and LS from all pilots, or from the service symbols of every \
                     channel: stops the absolute constellations; the alias and pilot model \
                     nearest the reference — ADP's shift, or a shift you typed (O-36). From a \
                     shift off the reference, the channels are analysed again at its shift \
                     first"
                })
                .clicked()
            {
                // From a shift beyond the reference's bound the channels, pilots and pilot
                // model of this analysis may be wrong (and a fit on them may leave an LS
                // error): analyse again at the reference's shift first, then Auto.
                let off = rf.and_then(|r| r.off_by(a.params.offset_hz).map(|d| (r, d)));
                if let Some((r, d)) = off
                    && self.restart_at_reference(&a, r, true)
                {
                    self.status = Some(format!(
                        "Auto: the virtual shift {:+.4} Hz is {d:+.2} Hz off {} {:+.4} Hz: \
                         analysing again from that shift, then Auto",
                        a.params.offset_hz,
                        r.name(),
                        r.offset_hz
                    ));
                } else {
                    match auto_fix(&a, rf) {
                        Fix::Apply(s, what) => {
                            let mut q = a.params;
                            q.offset_hz = s.offset_hz;
                            q.ls = s.ls;
                            q.rotation = s.rotation;
                            self.chp = Some(q);
                            self.status = Some(sync_status(&what, &s));
                            self.start_channels();
                        }
                        Fix::Refused(m) => {
                            if !self.retry_blind_at_reference(&a, rf) {
                                self.status = Some(m);
                            }
                        }
                        Fix::Nothing if self.retry_blind_at_reference(&a, rf) => {}
                        Fix::Nothing => {
                            self.status = Some(if blind {
                                blind_refusal("Auto (blind)", "the data channels'")
                            } else {
                                "Auto: no usable pilots".into()
                            });
                        }
                    }
                }
            }
            let can_reset = self.adp_current().is_some_and(|x| {
                x.lu == a.params.lu
                    && x.lg == a.params.lg
                    && (self.typed_ref.is_some()
                        || x.offset_hz != a.params.offset_hz
                        || x.ls != a.params.ls)
            });
            if ui
                .add_enabled(can_reset, egui::Button::new("Reset to ADP shift"))
                .on_hover_text(
                    "Put the virtual shift and LS back to ADP's and analyse again (after a Sync \
                     or Auto that went to an alias, or a shift typed off the grid)",
                )
                .on_disabled_hover_text(
                    "No ADP result for this LU / LG, or the shift and LS are ADP's already",
                )
                .clicked()
                && self.reset_to_adp_shift(&a, false)
            {
                self.status = Some(format!(
                    "Reset to ADP shift {:+.4} Hz",
                    self.adp_current().map_or(0.0, |r| r.offset_hz)
                ));
            }
            ui.separator();
            ui.label(format!(
                "{} channels (bins {}…{}), {} pilots{}, model {}",
                a.channel_bins.len(),
                a.occupancy.first_bin,
                a.occupancy.last_bin,
                a.pilots.len(),
                a.service
                    .map(|(n, s)| format!(", service symbols Each {n} Start+ {s}"))
                    .unwrap_or_default(),
                a.formation.describe()
            ));
        });
        self.row_h[ROW_SYMBOL] = slot;
        // The lines that come and go with the result or the reference (the scattered pilots,
        // the typed reference, the shift warning) keep their tallest height while the width
        // stays (GitHub #49): a Loop rerun (O-45) that drops or brings one does not move the
        // graphs; each is one line, cut to the width with the whole text on hover.
        let mut slot = self.row_h[ROW_NOTES];
        stable_vertical(ui, &mut slot, |ui| self.channel_notes(ui, &a));
        self.row_h[ROW_NOTES] = slot;
        let h = ui.available_height();
        let w = ui.available_width();
        ui.horizontal_top(|ui| {
            ui.vertical(|ui| {
                ui.set_width((w * 0.62).max(300.0));
                self.spectrum(ui, &a, (h * 0.36).max(120.0));
                self.matrix(ui, &a, (h * 0.52).max(100.0));
            });
            ui.separator();
            ui.vertical(|ui| {
                self.constellation(ui, &a, (h * 0.5).clamp(160.0, 420.0));
                self.mod_table(ui, &a);
            });
        });
    }

    /// The note lines between the Channels controls and the graphs: the scattered pilots'
    /// pattern (O-43), the typed reference (O-33) and the warning of a shift off the grid.
    fn channel_notes(&mut self, ui: &mut egui::Ui, a: &ChannelAnalysis) {
        if let Some(text) = scattered_text(a) {
            ui.add(egui::Label::new(&text).truncate())
                .on_hover_text(&text);
        }
        // A typed reference (O-33): shown while it is active, with a way back to ADP's.
        if let Some(t) = self.typed_ref {
            let mut reset = false;
            ui.horizontal(|ui| {
                ui.label(RichText::new(format!("Reference: typed {t:+.2} Hz")).color(AMBER))
                    .on_hover_text(
                        "Sync to pilot and Auto take the alias nearest this typed shift (± 5 % \
                         of the spacing) instead of ADP's offset, until Reset to ADP shift or a \
                         new ADP result",
                    );
                reset = ui
                    .small_button("Use ADP's")
                    .on_hover_text("Reset to ADP shift: ADP's shift, LS and reference again")
                    .clicked();
            });
            if reset && self.reset_to_adp_shift(a, false) {
                self.status = Some(format!(
                    "Reset to ADP shift {:+.4} Hz",
                    self.adp_current().map_or(0.0, |r| r.offset_hz)
                ));
            }
        } else if self.play_loop {
            // Its line reserved while Loop is on: the first committed shift of a Loop playback
            // (O-45) makes a typed reference without moving the graphs (GitHub #49); ticking
            // Loop, before Show, moves them once.
            ui.horizontal(|ui| {
                ui.label(" ");
                ui.add_visible(false, egui::Button::new("Use ADP's").small());
            });
        }
        // A shift off ADP's grid (O-33): the channels and pilots may be misdetected.
        if let Some(r) = self.shift_ref(a)
            && let Some(d) = r.off_by(a.params.offset_hz)
        {
            let text = off_grid_text(a, r, d, self.ref_layout);
            ui.add(egui::Label::new(RichText::new(&text).color(AMBER)).truncate())
                .on_hover_text(&text);
        }
    }

    /// ←/→: previous / next channel, Home/End: lowest / highest channel (U-11); called only
    /// while no widget has keyboard focus. The keys are consumed, so nothing later in the frame
    /// reacts to them too. When zoomed in, the view scrolls to keep the selected channel
    /// visible.
    fn channel_keys(&mut self, ui: &egui::Ui, a: &ChannelAnalysis) {
        if a.channel_bins.is_empty() {
            return;
        }
        let mut moved = false;
        let mut sel = self.sel_bin;
        ui.input_mut(|i| {
            // Every press (key repeat too) is one step, in order; only without any modifier
            // (exact match: Shift / Alt / ⌘ + arrow are left to others).
            i.events.retain(|e| {
                let egui::Event::Key {
                    key,
                    pressed: true,
                    modifiers,
                    ..
                } = e
                else {
                    return true;
                };
                let step = match key {
                    egui::Key::ArrowLeft => ChanStep::Prev,
                    egui::Key::ArrowRight => ChanStep::Next,
                    egui::Key::Home => ChanStep::First,
                    egui::Key::End => ChanStep::Last,
                    _ => return true,
                };
                if !modifiers.is_none() {
                    return true;
                }
                moved = true;
                sel = step_channel(&a.channel_bins, sel, step);
                false
            });
        });
        if moved {
            self.select_bin(a, sel);
        }
    }

    /// Move the current symbol by `d` symbols, clamped to the analysed ones (O-37); the
    /// spectrum, the constellation and the matrix cursor follow it.
    fn step_symbol(&mut self, a: &ChannelAnalysis, d: i64) {
        if d != 0 {
            self.cur_symbol = step_index(self.cur_symbol, d, a.nsym);
        }
    }

    /// PgUp / PgDn: previous / next symbol (O-37); every press (key repeat too) is one step.
    /// The keys are consumed.
    fn symbol_keys(&mut self, ui: &egui::Ui, a: &ChannelAnalysis) {
        let mut d = 0i64;
        ui.input_mut(|i| {
            i.events.retain(|e| {
                let egui::Event::Key {
                    key,
                    pressed: true,
                    modifiers,
                    ..
                } = e
                else {
                    return true;
                };
                let s = match key {
                    egui::Key::PageUp => -1,
                    egui::Key::PageDown => 1,
                    _ => return true,
                };
                if !modifiers.is_none() {
                    return true;
                }
                d += s;
                false
            });
        });
        self.step_symbol(a, d);
    }

    /// Select channel `bin` (every selection path: keys, spectrum, matrix, table); a zoomed
    /// view scrolls to keep it visible (U-11).
    fn select_bin(&mut self, a: &ChannelAnalysis, bin: Option<i64>) {
        self.sel_bin = bin;
        if let (Some(b), Some(v)) = (bin, self.ch_view) {
            let full = spectrum_full(a);
            self.ch_view = Some(keep_visible(clamp_range(v, full, 0.0), full, b));
        }
    }

    /// The visible channel range (U-11): the zoomed view, or all channels.
    fn chan_view(&self, a: &ChannelAnalysis) -> (f64, f64) {
        let full = spectrum_full(a);
        self.ch_view
            .map_or(full, |v| clamp_range(v, full, min_chan_span(full)))
    }

    /// The visible level range (Y) of the spectrum re the strongest bin, in the units of the
    /// level scale (U-10).
    fn spec_y_view(&self) -> (f64, f64) {
        let full = spec_y_full(self.spec_scale);
        self.ch_yview
            .map_or(full, |v| clamp_range(v, full, MIN_Y_SPAN_DB))
    }

    /// Apply a wheel / pinch gesture to the channel view; `anchor` = the pointer's fraction
    /// of the current view, `px` = points per view width.
    fn chan_wheel(&mut self, a: &ChannelAnalysis, w: &Wheel, anchor: f64, px: f32) {
        if w.is_idle() {
            return;
        }
        let full = spectrum_full(a);
        let v = chan_nav(self.chan_view(a), full, w, anchor, px);
        self.ch_view = (v != full).then_some(v);
    }

    fn spectrum(&mut self, ui: &mut egui::Ui, a: &ChannelAnalysis, h: f32) {
        let key = (self.ch_gen, self.cur_symbol);
        if self.spec_cache.as_ref().is_none_or(|(k, _)| *k != key)
            && let Some(pr) = &self.prep
        {
            self.spec_cache = Some((key, symbol_spectrum_shown(&pr.z, a, self.cur_symbol)));
        }
        if self.spec_cache.is_none() {
            return;
        }
        let lu = a.params.lu;
        let bin0 = -((lu / 2) as i64);
        // The stored bins ± a margin (the whole positive half for real records).
        let (lo, hi) = spectrum_bins(a);
        let full = spectrum_full(a);
        let mut reset = false;
        let own_grid = self.spec_cache.as_ref().and_then(|(_, s)| s.own_grid);
        // Wrapped: with the scale toggle the row must not widen a narrow column. Its height
        // is kept (GitHub #49): a symbol number gaining a digit must not move the plot and
        // the matrix during playback.
        let mut slot = self.row_h[ROW_SPECTRUM];
        stable_wrapped(ui, &mut slot, |ui| {
            reset = crate::plot_util::zoom_reset_button(ui, true);
            self.ch_rects.reset = ui.min_rect();
            // At the width of its widest symbol number (GitHub #49): a number gaining a digit
            // during playback must not wrap the row for the first time and move the graphs.
            let title = |k: &str| {
                format!(
                    "FFT spectrum of symbol {k} (FFT Size = LU = {lu}, bin {:.4} Hz)",
                    a.shift
                )
            };
            let digits = a
                .nsym
                .saturating_sub(1)
                .max(self.cur_symbol)
                .to_string()
                .len();
            let font = egui::TextStyle::Body.resolve(ui.style());
            let widest = ('0'..='9')
                .map(|c| {
                    let t = title(&c.to_string().repeat(digits));
                    ui.painter()
                        .layout_no_wrap(t, font.clone(), Color32::WHITE)
                        .size()
                        .x
                })
                .fold(0.0f32, f32::max)
                // A column narrower than the title: cut, the whole text on hover (a point
                // inside the row, so that it never widens the column).
                .min((ui.available_width() - 1.0).floor().max(0.0));
            let label_h = ui.spacing().interact_size.y;
            ui.allocate_ui_with_layout(
                Vec2::new(widest, label_h),
                egui::Layout::left_to_right(egui::Align::Center),
                |ui| {
                    ui.set_min_width(widest);
                    ui.add(
                        egui::Label::new(
                            RichText::new(title(&self.cur_symbol.to_string())).strong(),
                        )
                        .wrap_mode(egui::TextWrapMode::Truncate),
                    );
                },
            );
            // Level scale (O-30): Linear (SA's look) | dB.
            let mut scale = self.spec_scale;
            let gap = ui.spacing().item_spacing.x;
            ui.spacing_mut().item_spacing.x = 2.0;
            let lin = ui
                .selectable_value(&mut scale, SpecScale::Linear, "Linear")
                .on_hover_text(
                    "Bars: amplitude relative to the strongest bin of the shown symbol (0…100%), \
                     as SA draws them",
                );
            ui.label("|");
            let db = ui
                .selectable_value(&mut scale, SpecScale::Db, "dB")
                .on_hover_text("Bars: level in dB relative to the strongest bin of the shown symbol (the top 60 dB)");
            ui.spacing_mut().item_spacing.x = gap;
            self.ch_rects.scale_btns = [lin.rect, db.rect];
            self.set_spec_scale(scale);
        });
        self.row_h[ROW_SPECTRUM] = slot;
        // The `own grid` note of O-30 on a line of its own, reserved on every symbol (empty
        // on the channel grid) and cut to the width (the whole text on hover): it shows on
        // some symbols only, and wrapping the title with it moved the plot and the matrix up
        // and down from symbol to symbol during playback (GitHub #49).
        let note = own_grid.map(|g| own_grid_text(&g));
        let line = ui.add(
            egui::Label::new(RichText::new(note.as_deref().unwrap_or(" ")).color(YELLOW))
                .truncate(),
        );
        let note_h = line.rect.height() + ui.spacing().item_spacing.y;
        if let Some(n) = &note {
            line.on_hover_text(format!("{n}\n\n{OWN_GRID_HOVER}"));
        }
        if reset {
            self.ch_view = None;
            self.ch_yview = None;
        }
        let (v0, v1) = self.chan_view(a);
        let span = (v1 - v0).max(1e-9);
        let strip = 10.0;
        let label_h = 13.0;
        let bar = crate::ui_kit::BAR;
        let width = ui.available_width();
        let plot_h = (h - strip - label_h - bar - 4.0 - note_h).max(40.0);
        // The level scale (Y) takes the left edge; the plot, the channel strip and the scroll
        // bar share the channel axis to its right.
        let right_of_axis =
            |r: Rect| Rect::from_min_max(Pos2::new(r.left() + Y_AXIS_W, r.top()), r.max);
        let (_, whole) = ui.allocate_space(Vec2::new(width, plot_h));
        let plot = right_of_axis(whole);
        let yaxis = Rect::from_min_max(whole.min, Pos2::new(plot.left(), whole.bottom()));
        let resp = ui.interact(
            plot,
            egui::Id::unique(("ofdm_spec", self.id)),
            Sense::click(),
        );
        let yresp = ui.interact(
            yaxis,
            egui::Id::unique(("ofdm_spec_y", self.id)),
            Sense::click(),
        );
        // The level scale draws on `axis_p`; the bars and everything else on `painter`, clipped
        // to the plot (a partly visible bar of a zoomed view must not cover the scale).
        let axis_p = ui.painter_at(whole);
        let painter = axis_p.with_clip_rect(plot);
        let (_, scale_whole) = ui.allocate_space(Vec2::new(width, strip + label_h));
        let scale_rect = right_of_axis(scale_whole);
        let scale = ui.interact(
            scale_rect,
            egui::Id::unique(("ofdm_spec_scale", self.id)),
            Sense::click(),
        );
        let (_, bar_whole) = ui.allocate_space(Vec2::new(width, bar));
        let bar_rect = right_of_axis(bar_whole);
        let scale_p = ui.painter_at(scale_rect);
        painter.rect_filled(plot, 2.0, Color32::from_rgb(12, 14, 30));
        axis_p.rect_filled(yaxis, 0.0, Color32::from_rgb(20, 22, 40));
        scale_p.rect_filled(scale_rect, 0.0, Color32::from_rgb(12, 14, 30));
        let Some((_, ShownSpectrum { db, .. })) = &self.spec_cache else {
            return;
        };
        let vals: Vec<f32> = (lo..=hi).map(|b| db[(b - bin0) as usize]).collect();
        // Levels are drawn relative to the strongest bin of the shown range (0 dB / 100 % at
        // the top of the full view), so a Y zoom keeps its meaning while stepping the symbols.
        let top = vals.iter().copied().fold(f32::MIN, f32::max);
        let unit = self.spec_scale;
        let (y0, y1) = self.spec_y_view();
        let y_of = |rel: f64| {
            plot.bottom() - ((rel - y0) / (y1 - y0)).clamp(0.0, 1.0) as f32 * plot.height()
        };
        // The level scale: ticks and labels in dB or % re the strongest bin.
        let font = egui::FontId::monospace(10.0);
        let (step, ticks) = y_ticks((y0, y1), plot.height());
        let dec = tick_decimals(step);
        for t in ticks {
            let y = y_of(t);
            axis_p.line_segment(
                [
                    Pos2::new(yaxis.right() - 4.0, y),
                    Pos2::new(yaxis.right(), y),
                ],
                Stroke::new(1.0, Color32::from_gray(170)),
            );
            painter.line_segment(
                [Pos2::new(plot.left(), y), Pos2::new(plot.right(), y)],
                Stroke::new(1.0, Color32::from_gray(255).gamma_multiply(0.06)),
            );
            axis_p.text(
                Pos2::new(
                    yaxis.right() - 5.0,
                    y.clamp(whole.top() + 6.0, whole.bottom() - 6.0),
                ),
                egui::Align2::RIGHT_CENTER,
                match unit {
                    SpecScale::Db => fmt_db(t, dec),
                    SpecScale::Linear => format!("{}%", fmt_db(t, dec)),
                },
                font.clone(),
                Color32::from_gray(190),
            );
        }
        let x_of = |b: i64| plot.left() + ((b as f64 - v0) / span) as f32 * plot.width();
        let bw = ((f64::from(plot.width()) / span) as f32 * 0.7).max(1.0);
        // Visible bins only (a zoomed view of a long spectrum draws a few lines).
        let b_first = ((v0 - 0.5).floor() as i64).max(lo);
        let b_last = ((v1 + 0.5).ceil() as i64).min(hi);
        let sel = self.sel_bin;
        let color = |b: i64, other: Color32| {
            if Some(b) == sel {
                RED
            } else if a.pilots.iter().any(|p| p.bin == b) {
                YELLOW
            } else {
                other
            }
        };
        for b in b_first..=b_last {
            let y = y_of(bar_level(unit, vals[(b - lo) as usize] - top));
            let pilot = a.pilots.iter().any(|p| p.bin == b);
            painter.line_segment(
                [Pos2::new(x_of(b), plot.bottom()), Pos2::new(x_of(b), y)],
                Stroke::new(bw, bin_bar_colour(b, sel, pilot)),
            );
        }
        // Channel strip (O-30) and the bin numbers under it when they fit (U-11).
        let sy = scale_rect.top() + strip;
        // `channel_bins` is ascending: the visible ones are a slice.
        let visible = {
            let bins = &a.channel_bins;
            &bins[bins.partition_point(|&b| b < b_first)..bins.partition_point(|&b| b <= b_last)]
        };
        for &b in visible {
            scale_p.line_segment(
                [Pos2::new(x_of(b), scale_rect.top()), Pos2::new(x_of(b), sy)],
                Stroke::new(bw.max(1.5), color(b, GREEN)),
            );
        }
        // A label needs at least a few points: skip laying out thousands that cannot fit.
        if !visible.is_empty() && (visible.len() as f32) * MIN_LABEL_PX < scale_rect.width() {
            let font = egui::FontId::monospace(10.0);
            let galleys: Vec<_> = visible
                .iter()
                .map(|&b| {
                    scale_p.layout_no_wrap(
                        b.to_string(),
                        font.clone(),
                        color(b, Color32::from_gray(190)),
                    )
                })
                .collect();
            let xs: Vec<f32> = visible.iter().map(|&b| x_of(b)).collect();
            let ws: Vec<f32> = galleys.iter().map(|g| g.size().x).collect();
            let shown = labels_fit(&xs, &ws, LABEL_GAP);
            if shown {
                for (g, x) in galleys.into_iter().zip(xs) {
                    let pos = Pos2::new(x - g.size().x / 2.0, sy);
                    scale_p.galley(pos, g, Color32::WHITE);
                }
            }
            self.ch_rects.labels = shown;
        } else {
            self.ch_rects.labels = false;
        }
        // Scroll bar of the channels (the shared thumb, U-6).
        let mut pos = v0 - full.0;
        if crate::ui_kit::scroll_bar_at(
            ui,
            ("ofdm_ch_bar", self.id),
            bar_rect,
            true,
            &mut pos,
            span,
            full.1 - full.0,
        ) {
            let v = clamp_range((full.0 + pos, full.0 + pos + span), full, 0.0);
            self.ch_view = (v != full).then_some(v);
        }
        let pick = |p: Pos2| -> i64 {
            let c = v0 + f64::from((p.x - plot.left()) / plot.width().max(1.0)) * span;
            (c.round() as i64).clamp(lo, hi)
        };
        // Cursor (U-14): a click in the spectrum selects the exact bin under it, as SA does (a
        // channel or not: a preamble tone, a pilot outside the channel block); a click on the
        // channel strip selects the nearest channel (O-38). (Without channels the strip too
        // selects the bin under it.)
        let hover = resp.hover_pos().or(scale.hover_pos());
        crate::plot_cursor::apply(ui.ctx(), hover.map(|_| PlotHit::Clickable), None);
        if yresp.double_clicked() {
            // A double-click on the level scale: the whole level range (U-10).
            self.ch_yview = None;
        }
        if scale.double_clicked() {
            // A double-click on the channel scale: all channels (U-10, U-11).
            self.ch_view = None;
        } else if resp.double_clicked()
            && let Some(p) = resp.interact_pointer_pos()
        {
            // SA's manual channel range (O-38): a double-click on a bin sets the first line
            // (the second goes). It no longer selects the lowest channel (that is Home): the
            // zoomed view would jump away from the bins being marked.
            self.ch_range = Some(ChRange {
                lu,
                first: self.last_click_bin.take().unwrap_or_else(|| pick(p)),
                second: None,
            });
        } else if let Some(p) = [&resp, &scale]
            .into_iter()
            .find(|r| r.clicked())
            .and_then(|r| r.interact_pointer_pos())
        {
            let b = pick(p);
            let sel = if resp.clicked() {
                // The spectrum: the bin under the pointer.
                self.last_click_bin = Some(b);
                b
            } else {
                // The channel strip: the nearest channel.
                nearest_channel(&a.channel_bins, b)
            };
            self.select_bin(a, Some(sel));
            // A click in the spectrum also sets the second (yellow) line of the range on the
            // bin under it once the first exists (O-38).
            if resp.clicked()
                && let Some(g) = self.ch_range.as_mut().filter(|g| g.lu == lu)
            {
                g.second = Some(b);
            }
        }
        if let Some(b) = self.sel_bin {
            // The level of the selected bin (a tone, a pilot) in the scale's units.
            let level = (lo..=hi)
                .contains(&b)
                .then(|| vals[(b - lo) as usize] - top);
            painter.text(
                plot.left_top() + Vec2::new(4.0, 2.0),
                egui::Align2::LEFT_TOP,
                sel_bin_label(
                    a,
                    b,
                    level,
                    unit,
                    own_grid.map_or(a.params.offset_hz, |g| g.offset_hz),
                ),
                egui::FontId::proportional(12.0),
                RED,
            );
        }
        // Manual channel range (O-38): the lines (SA's colours) and the read-outs.
        let range = self.ch_range.filter(|g| g.lu == lu);
        if let Some(g) = range {
            let line = |b: i64, c: Color32| {
                let x = x_of(b);
                if (plot.left()..=plot.right()).contains(&x) {
                    painter.line_segment(
                        [Pos2::new(x, plot.top()), Pos2::new(x, plot.bottom())],
                        Stroke::new(2.0, c),
                    );
                }
            };
            match g.second {
                None => line(g.first, MAGENTA),
                Some(s2) => {
                    line(g.first, RED);
                    line(s2, YELLOW);
                }
            }
        }
        let text = ch_range_text(range.as_ref(), a.shift, a.params.offset_hz);
        // On a translucent backing (it is drawn over the bars), at the top right: the red
        // "channel bin" label holds the top left.
        let galley = painter.layout_no_wrap(
            text.join("\n"),
            egui::FontId::monospace(11.0),
            Color32::from_gray(225),
        );
        let at = plot.right_top() + Vec2::new(-4.0 - galley.size().x, 4.0);
        painter.rect_filled(
            Rect::from_min_size(at, galley.size()).expand(2.0),
            2.0,
            Color32::from_black_alpha(160),
        );
        painter.galley(at, galley, Color32::from_gray(225));
        // Wheel / trackpad (U-10): over the plot, its scales or the bar. Plain scroll / pinch:
        // the channels (X); with Alt: the levels (Y), around the pointer's level.
        let over = [plot, yaxis, scale_rect, bar_rect]
            .into_iter()
            .any(|r| ui.rect_contains_pointer(r));
        let w = crate::plot_util::read_wheel(ui, over);
        let hover = ui.ctx().pointer_hover_pos();
        let anchor = hover.map_or(0.5, |p| {
            f64::from((p.x - plot.left()) / plot.width().max(1.0))
        });
        self.chan_wheel(a, &w, anchor, plot.width());
        let y_anchor = hover.map_or(0.5, |p| {
            f64::from((plot.bottom() - p.y) / plot.height().max(1.0))
        });
        let yv = spec_y_nav(unit, self.spec_y_view(), w.zoom_y, y_anchor);
        self.ch_yview = (yv != spec_y_full(unit)).then_some(yv);
        self.ch_rects.yaxis = yaxis;
        self.ch_rects.plot = plot;
        self.ch_rects.scale = scale_rect;
        self.ch_rects.bar = bar_rect;
        resp.on_hover_text(
            "Click: select the bin under the pointer, a channel or not (a preamble tone, a \
             pilot outside the channels), and set the second, yellow line of the channel range; \
             double-click: the first line of the range (CH_Up / CH_Down / CH_Sel / dFreqs). \
             ←/→: previous / next channel, Home/End: lowest / highest. Scroll: pan; pinch or \
             ⌘/Ctrl + wheel: zoom the channels; Alt + wheel or Alt + pinch: zoom the levels \
             around the pointer. Levels are relative to the strongest bin of the symbol (Linear: \
             amplitude in %, dB: power); the red label gives the selected bin's level",
        );
        scale.on_hover_text("Click: select the nearest channel; double-click: all channels");
        yresp.on_hover_text(match unit {
            SpecScale::Linear => {
                "Amplitude, % of the strongest bin of the symbol. Alt + wheel or Alt + pinch: \
                 zoom the levels; double-click: the whole range"
            }
            SpecScale::Db => {
                "Level, dB relative to the strongest bin of the symbol. Alt + wheel or Alt + \
                 pinch: zoom the levels; double-click: the whole range"
            }
        });
    }

    /// First..=Last of the constellations (O-39), clamped to the analysed symbols, First ≤
    /// Last; the defaults are the current and the last symbol.
    fn const_range(&self, nsym: usize) -> (usize, usize) {
        let last = nsym.saturating_sub(1);
        let f = self.const_first.unwrap_or(self.cur_symbol).min(last);
        let l = self.const_last.unwrap_or(last).min(last).max(f);
        (f, l)
    }

    /// The playback key of the current settings.
    fn play_key(&self, a: &ChannelAnalysis, b: i64) -> PlayKey {
        let (f, l) = self.const_range(a.nsym);
        (
            (
                self.ch_gen,
                b,
                self.each.max(1),
                self.start_plus,
                f,
                self.equalised,
            ),
            l,
        )
    }

    /// Show (O-39): play the selected channel from First, one shown symbol per step. First is
    /// frozen (it no longer follows the current symbol).
    pub fn press_show(&mut self) {
        let Some(a) = self.ch.clone() else {
            return;
        };
        let Some(b) = self.sel_bin else {
            return;
        };
        let (f, _) = self.const_range(a.nsym);
        self.const_first = Some(f);
        let key = self.play_key(&a, b);
        let pos = next_visited(f, self.each, self.start_plus);
        if pos > key.1 {
            // Nothing of Each / Start+ in First..Last.
            self.playing = None;
            self.shown = None;
            return;
        }
        self.playing = Some(Play {
            pos,
            acc: 0.0,
            t: None,
            frame: 0,
        });
        self.shown = Some((key, pos));
        self.cur_symbol = pos;
    }

    /// Break (O-39): stop; the points shown so far stay.
    pub fn press_break(&mut self) {
        self.playing = None;
        // A pending rerun of O-45 belongs to the Loop playback that stopped.
        self.loop_rerun = false;
    }

    /// Advance the playback by `dt` seconds at the playback speed (at most
    /// [`MAX_PLAY_STEP`] symbols); the current symbol follows. Stops at Last (or starts again
    /// at First with Loop). Another channel, Each, Start+ or range starts it again at First.
    fn advance_play(&mut self, a: &ChannelAnalysis, b: i64, dt: f64) {
        let key = self.play_key(a, b);
        let Some(mut p) = self.playing else {
            return;
        };
        let ((_, _, each, sp, f, _), l) = key;
        if self.shown.is_none_or(|(k, _)| k != key) {
            p = Play {
                pos: next_visited(f, each, sp),
                acc: 0.0,
                t: p.t,
                frame: p.frame,
            };
            if p.pos > l {
                self.playing = None;
                self.shown = None;
                return;
            }
        } else {
            p.acc += dt.clamp(0.0, 1.0) * self.play_speed;
            let n = (p.acc.floor() as usize).min(MAX_PLAY_STEP);
            p.acc = (p.acc - n as f64).min(MAX_PLAY_STEP as f64);
            for _ in 0..n {
                let next = next_visited(p.pos + 1, each, sp);
                if next <= l {
                    p.pos = next;
                } else if self.play_loop {
                    p.pos = next_visited(f, each, sp);
                } else {
                    self.playing = None;
                    self.shown = Some((key, p.pos));
                    self.cur_symbol = p.pos;
                    return;
                }
            }
        }
        self.playing = Some(p);
        self.shown = Some((key, p.pos));
        self.cur_symbol = p.pos;
    }

    /// The `play_to` screenshot key and the playback clock (O-39), at the top of the Channels
    /// tab so that the spectrum, the matrix cursor and "symbol k / N" of this frame show the
    /// symbol reached. Repaints while playing (when the next symbol is due, at most 60 Hz) and
    /// once more when the symbol moved or the playback stopped.
    /// Each in 1…[`MAX_EACH`], Start+ in 0…Each − 1 (the fields' ranges, O-32).
    fn clamp_each(&mut self) {
        self.each = self.each.clamp(1, MAX_EACH);
        self.start_plus = self.start_plus.min(self.each - 1);
    }

    fn tick_play(&mut self, ui: &egui::Ui, a: &ChannelAnalysis) {
        let Some(b) = self.sel_bin else {
            return;
        };
        // The fields' ranges first, so the key matches the one the constellation uses.
        self.clamp_each();
        let key = self.play_key(a, b);
        if let Some(k) = self.play_to.take() {
            // Screenshot key: the state after playing up to symbol k.
            let k = k.clamp(key.0.4, key.1);
            self.playing = None;
            self.shown = Some((key, k));
            self.cur_symbol = k;
        }
        if self.playing.is_none() {
            return;
        }
        let before = self.cur_symbol;
        let now = ui.input(|i| i.time);
        let nr = ui.ctx().cumulative_frame_nr();
        // Not drawn in the previous frame (window closed, collapsed or behind another tab):
        // the clock was paused, no jump now.
        if let Some(p) = &mut self.playing
            && nr > p.frame + 1
        {
            p.t = None;
        }
        let dt = self
            .playing
            .and_then(|p| p.t)
            .map_or(0.0, |t| (now - t).max(0.0));
        self.advance_play(a, b, dt);
        match &mut self.playing {
            Some(p) => {
                p.t = Some(now);
                p.frame = nr;
                let due = ((1.0 - p.acc).max(0.0) / self.play_speed).max(1.0 / 60.0);
                ui.ctx()
                    .request_repaint_after(std::time::Duration::from_secs_f64(due));
            }
            // Stopped at Last this frame: draw the final state.
            None => ui.ctx().request_repaint(),
        }
        if self.cur_symbol != before {
            ui.ctx().request_repaint();
        }
    }

    /// The points of the two boxes for First..=`upto` of `key` in `acc_pts`, appended to the
    /// accumulated ones when only `upto` grew (O-39).
    fn points_upto(&mut self, a: &ChannelAnalysis, key: AccKey, upto: usize) {
        let (generation, b, each, sp, first, eq) = key;
        if self
            .chan_pts
            .as_ref()
            .is_none_or(|(k, _, _)| *k != (generation, b, eq))
        {
            let plain: Arc<[Complex32]> = a.constellation(b, false, 1, 0, None).into();
            let abs = if eq {
                a.equalised_symbols(b).into()
            } else {
                plain.clone()
            };
            self.chan_pts = Some(((generation, b, eq), abs, plain));
        }
        let Some((_, va, v)) = &self.chan_pts else {
            return;
        };
        let acc = &mut self.acc_pts;
        let same = acc.key == Some(key);
        if same && acc.upto == upto {
            return;
        }
        let from = if same && acc.upto < upto {
            acc.upto + 1
        } else {
            acc.key = Some(key);
            acc.abs.clear();
            acc.rel.clear();
            first
        };
        let each = each.max(1);
        let mut k = next_visited(from, each, sp);
        // The Equalised box shows data only: the scattered pilots' values left out (O-43).
        let pilot = |k: usize| eq && a.scattered.as_ref().is_some_and(|s| s.is_pilot(b, k));
        while k <= upto && k < v.len() {
            if let Some(&p) = va.get(k)
                && !pilot(k)
            {
                acc.abs.push(p);
            }
            if k > 0 {
                // v(k)·v*(k−1)/|v(k−1)| (the RMS normalisation cancels).
                let pv = v[k - 1];
                let pn = pv.norm();
                if pn > 0.0 {
                    acc.rel.push(v[k] * pv.conj() / pn);
                }
            }
            k += each;
        }
        acc.upto = upto;
    }

    fn constellation(&mut self, ui: &mut egui::Ui, a: &ChannelAnalysis, size: f32) {
        let Some(b) = self.sel_bin else {
            return;
        };
        let nsym = a.nsym;
        let last_i = nsym.saturating_sub(1);
        // The rows above the boxes keep their heights (GitHub #49).
        let mut slots = [
            self.row_h[ROW_CONST_TITLE],
            self.row_h[ROW_CONST_RANGE],
            self.row_h[ROW_CONST_PLAY],
        ];
        stable_wrapped(ui, &mut slots[0], |ui| {
            let title = if a.channel_bins.binary_search(&b).is_ok() {
                format!("Channel {b}")
            } else {
                format!("Bin {b} (not a channel)")
            };
            ui.label(RichText::new(title).strong());
            ui.label("Each");
            ui.add(crate::ui_kit::NumDrag::new(&mut self.each).range(1..=MAX_EACH))
                .on_hover_text("Show every N-th symbol (O-32)");
            ui.label("Start+");
            let m = self.each.max(1) - 1;
            ui.add(crate::ui_kit::NumDrag::new(&mut self.start_plus).range(0..=m))
                .on_hover_text("Offset of the shown symbols, 0…Each−1 (O-32)");
            ui.checkbox(&mut self.equalised, "Equalised").on_hover_text(
                "Absolute box: every value divided by a running gain of its channel (phase \
                 from the pilot track, or without pilots from the data channels' M-th power; \
                 then decision-directed on the identified constellation over ±10 symbols), \
                 rotated so that a QAM grid is axis-aligned: fading and a slow rotation \
                 removed (O-42). Not in SA",
            );
        });
        self.start_plus = self.start_plus.min(self.each.max(1) - 1);
        // First / Last (O-39).
        let (f0, l0) = self.const_range(nsym);
        let (mut f, mut l) = (f0, l0);
        let mut follow = false;
        stable_wrapped(ui, &mut slots[1], |ui| {
            ui.label("First");
            if ui.small_button("◀").clicked() {
                f = f.saturating_sub(1);
            }
            ui.add(crate::ui_kit::NumDrag::new(&mut f).range(0..=last_i))
                .on_hover_text("First symbol shown and played (O-39)");
            if ui.small_button("▶").clicked() {
                f = (f + 1).min(last_i);
            }
            if ui
                .small_button("current")
                .on_hover_text("First follows the current symbol again")
                .clicked()
            {
                follow = true;
            }
            ui.separator();
            ui.label("Last");
            if ui.small_button("◀").clicked() {
                l = l.saturating_sub(1);
            }
            ui.add(crate::ui_kit::NumDrag::new(&mut l).range(0..=last_i))
                .on_hover_text("Last symbol shown and played (O-39)");
            if ui.small_button("▶").clicked() {
                l = (l + 1).min(last_i);
            }
            if ui
                .small_button("end")
                .on_hover_text("Last = the last symbol")
                .clicked()
            {
                l = last_i;
            }
        });
        if f != f0 || l != l0 {
            self.set_const_range(f, l, f != f0, nsym);
        }
        if follow {
            self.const_first = None;
            self.const_last = self.const_last.map(|l| l.max(self.cur_symbol.min(last_i)));
        }
        // Show / Break (O-39).
        stable_wrapped(ui, &mut slots[2], |ui| {
            // Show and Break in one slot of the wider one's width (GitHub #49): pressing Show
            // must not wrap the row and move the boxes.
            let font = egui::TextStyle::Button.resolve(ui.style());
            let slot_w = ["Show", "Break"]
                .map(|t| {
                    ui.painter()
                        .layout_no_wrap(t.into(), font.clone(), Color32::WHITE)
                        .size()
                        .x
                })
                .into_iter()
                .fold(0.0f32, f32::max)
                + 2.0 * ui.spacing().button_padding.x;
            let slot_h = ui.spacing().interact_size.y;
            ui.allocate_ui_with_layout(
                Vec2::new(slot_w, slot_h),
                egui::Layout::left_to_right(egui::Align::Center),
                |ui| {
                    ui.set_min_width(slot_w);
                    let size = Vec2::new(slot_w, 0.0);
                    if self.playing.is_some() {
                        if ui
                            .add(egui::Button::new(RichText::new("Break").strong()).min_size(size))
                            .on_hover_text("Stop; the points shown stay")
                            .clicked()
                        {
                            self.press_break();
                        }
                    } else if ui
                        .add(egui::Button::new(RichText::new("Show").strong()).min_size(size))
                        .on_hover_text(
                            "Play the channel symbol by symbol from First to Last (O-39)",
                        )
                        .clicked()
                    {
                        self.press_show();
                    }
                },
            );
            // Drag speed proportional to the value: 1…5000 stays usable by dragging.
            let drag = (self.play_speed * 0.02).max(0.05);
            ui.add(
                crate::ui_kit::NumDrag::new(&mut self.play_speed)
                    .range(1.0..=MAX_PLAY_SPEED)
                    .speed(drag)
                    .max_decimals(0)
                    .suffix(" sym/s"),
            )
            .on_hover_text("Playback speed, symbols shown per second (1…5000; SA plays about 300)");
            ui.checkbox(&mut self.play_loop, "Loop").on_hover_text(
                "Start again at First after Last. While it loops, a committed change of the \
                 virtual shift analyses the channels again and the playback goes on from First \
                 with the new shift (O-45)",
            );
        });
        [
            self.row_h[ROW_CONST_TITLE],
            self.row_h[ROW_CONST_RANGE],
            self.row_h[ROW_CONST_PLAY],
        ] = slots;
        // A stopped playback of other settings: the whole range again.
        let key = self.play_key(a, b);
        if self.playing.is_none() && self.shown.is_some_and(|(k, _)| k != key) {
            self.shown = None;
        }
        let upto = self.shown.map_or(key.1, |(_, u)| u);
        self.points_upto(a, key.0, upto);
        let tex_key = (key.0, upto);
        if self.pts_tex.as_ref().is_none_or(|(k, _)| *k != tex_key) {
            // Every box is one 256 × 256 density texture (one draw call whatever the number of
            // points; building it is linear in the points). During playback the textures are
            // updated in place, not reallocated, every frame.
            let img = |p: &[Complex32]| crate::phaseplane_view::density_image(p, 1.8, 256, 4.0);
            let ims = [img(&self.acc_pts.abs), img(&self.acc_pts.rel)];
            let opt = egui::TextureOptions::LINEAR;
            match &mut self.pts_tex {
                Some((k, tex)) => {
                    *k = tex_key;
                    for (t, im) in tex.iter_mut().zip(ims) {
                        t.set(im, opt);
                    }
                }
                None => {
                    let ctx = ui.ctx().clone();
                    let [abs, rel] = ims;
                    self.pts_tex = Some((
                        tex_key,
                        [
                            ctx.load_texture(format!("ofdm_pts_abs{}", self.id), abs, opt),
                            ctx.load_texture(format!("ofdm_pts_rel{}", self.id), rel, opt),
                        ],
                    ));
                }
            }
        }
        // The two boxes side by side, shrunk to fit (O-31).
        let size = size
            .min((ui.available_width() - ui.spacing().item_spacing.x) / 2.0)
            .max(60.0);
        let modulation = a
            .modulation
            .iter()
            .find(|m| m.bin == b)
            .map(|m| format!(" — {}", m.modulation.label()))
            .unwrap_or_default();
        // EVM of the channel over First…Last in the shown mode (O-42).
        let evm_key = (self.ch_gen, b, key.0.4, key.1, self.equalised);
        if self.evm_cache.as_ref().is_none_or(|(k, _)| *k != evm_key) {
            let evm = bin_is_stored(a, b)
                .then(|| a.channel_evm(b, self.equalised, Some((key.0.4, key.1 + 1))))
                .flatten();
            self.evm_cache = Some((evm_key, evm));
        }
        let evm = self
            .evm_cache
            .as_ref()
            .and_then(|(_, e)| *e)
            .map(|e| format!(", EVM {e:.1} dB"))
            .unwrap_or_default();
        let abs_title = if self.equalised {
            "Absolute (equalised)"
        } else {
            "Absolute"
        };
        let mut rects = [Rect::NOTHING; 2];
        let mut over = false;
        ui.horizontal(|ui| {
            for (i, title) in [abs_title, "Relative v(k)·v*(k−1)"].into_iter().enumerate() {
                let (resp, painter) = ui.allocate_painter(Vec2::splat(size), Sense::click());
                let rect = resp.rect;
                rects[i] = rect;
                over |= resp.hovered();
                let cs = &mut self.const_style;
                resp.on_hover_text(
                    "⌘/Ctrl + wheel: previous / next symbol. Show plays the channel symbol by \
                     symbol. Right-click: point style",
                )
                .context_menu(|ui| crate::point_style::point_style_menu(ui, cs));
                painter.rect_filled(rect, 0.0, Color32::from_rgb(10, 12, 30));
                let grid = Stroke::new(1.0, Color32::from_gray(60));
                painter.line_segment(
                    [
                        Pos2::new(rect.left(), rect.center().y),
                        Pos2::new(rect.right(), rect.center().y),
                    ],
                    grid,
                );
                painter.line_segment(
                    [
                        Pos2::new(rect.center().x, rect.top()),
                        Pos2::new(rect.center().x, rect.bottom()),
                    ],
                    grid,
                );
                painter.circle_stroke(rect.center(), rect.width() / 2.0 / 1.8, grid);
                let pts = if i == 0 {
                    &self.acc_pts.abs
                } else {
                    &self.acc_pts.rel
                };
                if self.const_style.style == PointStyle::Density {
                    if let Some((_, t)) = &self.pts_tex {
                        painter.image(
                            t[i].id(),
                            rect,
                            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                            Color32::WHITE,
                        );
                    }
                } else {
                    draw_points(&painter, rect, 1.8, pts, self.const_style);
                }
                let clusters = ofdm::channels::angle_clusters(pts);
                painter.text(
                    rect.left_top() + Vec2::new(4.0, 2.0),
                    egui::Align2::LEFT_TOP,
                    format!(
                        "{title}\n{} points, {}{}",
                        pts.len(),
                        if clusters > 0 {
                            format!("{clusters} clusters")
                        } else {
                            "no clusters".into()
                        },
                        if i == 0 {
                            format!("{modulation}{evm}")
                        } else {
                            String::new()
                        }
                    ),
                    egui::FontId::proportional(11.0),
                    Color32::from_gray(210),
                );
            }
        });
        self.ch_rects.constellation = rects[0];
        self.ch_rects.constellation_rel = rects[1];
        if !bin_is_stored(a, b) {
            // A margin bin of the spectrum (O-38): drawn, but not analysed.
            ui.label(
                RichText::new(format!(
                    "Bin {b} is outside the analysed bins {}…{}: no constellation",
                    a.bin_lo,
                    a.bin_lo + a.nbins as i64 - 1
                ))
                .color(AMBER),
            );
        }
        ui.label(
            RichText::new(format!(
                "symbols {}…{} of 0…{last_i}{}",
                key.0.4,
                upto.min(key.1),
                if self.playing.is_some() {
                    format!(", playing to {}", key.1)
                } else if self.shown.is_some() {
                    format!(" (stopped; Last {})", key.1)
                } else {
                    String::new()
                }
            ))
            .weak(),
        );
        // ⌘/Ctrl + wheel over the boxes steps one symbol per notch (O-37).
        let d = wheel_steps(ui, over, true, &mut self.sym_wheel);
        self.step_symbol(a, d);
    }

    /// Set First / Last (O-39), clamped to the analysed symbols; the edited handle
    /// (`first_edited`) pushes the other one so that First ≤ Last. Editing First fixes it;
    /// editing only Last leaves a following First (the current symbol) alone unless Last
    /// pushes it. Last = the last symbol is stored as "the end" (it follows a longer
    /// analysis).
    fn set_const_range(&mut self, f: usize, l: usize, first_edited: bool, nsym: usize) {
        let last_i = nsym.saturating_sub(1);
        let (mut f, mut l) = (f.min(last_i), l.min(last_i));
        if first_edited {
            l = l.max(f);
            self.const_first = Some(f);
        } else if l < f {
            // Last below First pushes First (which then stays there).
            f = l;
            self.const_first = Some(f);
        }
        // Editing only Last keeps First following the current symbol.
        self.const_last = (l != last_i).then_some(l);
    }

    fn mod_table(&mut self, ui: &mut egui::Ui, a: &ChannelAnalysis) {
        ui.label(
            RichText::new(format!(
                "Modulation: {} (heuristic, O-34)",
                modulation_text(
                    a.dominant_modulation().map_or("?", ChannelMod::label),
                    self.adp
                        .as_ref()
                        .filter(|r| r.rotation_assumed && a.params.symbol_rotation.is_some())
                        .and_then(|r| r.assumed_k)
                )
            ))
            .strong(),
        );
        if let Some(h) = a.dominant_modulation().and_then(ChannelMod::hint) {
            ui.label(RichText::new(format!("Hint: {h}")).color(YELLOW));
        }
        crate::export::csv_button(ui, "ofdm_channels", || {
            sa_analysis::export::channels_table(a)
        });
        let mut pick = None;
        egui::ScrollArea::vertical()
            .id_salt(("ofdm_mod", self.id))
            .max_height(ui.available_height().max(60.0))
            .show(ui, |ui| {
                egui::Grid::new(("ofdm_mod_grid", self.id))
                    .striped(true)
                    .spacing([10.0, 1.0])
                    .show(ui, |ui| {
                        for hd in ["bin", "Hz", "dB", "modulation", "A4", "R4"] {
                            ui.label(RichText::new(hd).strong());
                        }
                        ui.end_row();
                        for m in &a.modulation {
                            let c = if m.modulation == ChannelMod::Pilot {
                                Color32::from_rgb(200, 140, 0)
                            } else {
                                ui.visuals().text_color()
                            };
                            let t = |s: String| RichText::new(s).monospace().size(11.0).color(c);
                            if ui
                                .selectable_label(
                                    self.sel_bin == Some(m.bin),
                                    t(format!("{}", m.bin)),
                                )
                                .clicked()
                            {
                                pick = Some(m.bin);
                            }
                            ui.label(t(fmt_freq(
                                m.bin as f64 * a.shift + a.params.offset_hz,
                                HZ_DEC,
                            )));
                            ui.label(t(format!("{:+.1}", m.level_db)));
                            ui.label(t(m.modulation.label().to_string()));
                            ui.label(t(format!("{:.2}", m.abs_coh[2])));
                            ui.label(t(format!("{:.2}", m.rel_coh[2])));
                            ui.end_row();
                        }
                    });
            });
        if pick.is_some() {
            self.select_bin(a, pick);
        }
    }

    fn matrix(&mut self, ui: &mut egui::Ui, a: &ChannelAnalysis, h: f32) {
        let full_syms = sym_full(a.nsym);
        let mut reset = false;
        ui.horizontal(|ui| {
            reset = crate::plot_util::zoom_reset_button(
                ui,
                self.sym_view.is_some() || self.ch_view.is_some(),
            );
            self.ch_rects.matrix_reset = ui.min_rect();
            ui.label(RichText::new("Matrix channels × symbols").strong());
            ui.selectable_value(&mut self.matrix_kind, MatrixKind::Amplitude, "Amplitude");
            ui.selectable_value(&mut self.matrix_kind, MatrixKind::Phase, "Phase");
            ui.selectable_value(
                &mut self.matrix_kind,
                MatrixKind::RelPhase,
                "Relative phase",
            );
            if let Some((s0, s1)) = self.sym_view {
                let (k0, k1) = sym_window((s0, s1), a.nsym);
                ui.label(
                    RichText::new(format!("symbols {k0}…{}", k1.saturating_sub(1)))
                        .monospace()
                        .weak(),
                )
                .on_hover_text("Shown symbols (⌥/Alt + wheel zooms them, Zoom: full reset)");
            }
        });
        if reset {
            self.sym_view = None;
            self.ch_view = None;
        }
        let sv = self.sym_view.unwrap_or(full_syms);
        let kind_id = self.matrix_kind as u8;
        let key = (self.ch_gen, kind_id);
        if self.matrix_data.as_ref().is_none_or(|(k, _)| *k != key) {
            self.matrix_data = Some((key, Arc::new(a.matrix(self.matrix_kind))));
        }
        // All symbols in one texture while they fit; a zoomed view of a longer analysis gets
        // a texture of the symbols around it (O-40), so that zooming in shows every symbol;
        // it is built again only when the view leaves it or gets much narrower.
        let cur = self
            .matrix_tex
            .as_ref()
            .filter(|(k, _)| (k.0, k.1) == key)
            .map(|(k, _)| (k.2, k.3));
        let (k0, k1) = tex_window(cur, sv, a.nsym);
        let tkey = (self.ch_gen, kind_id, k0, k1);
        if self.matrix_tex.as_ref().is_none_or(|(k, _)| *k != tkey)
            && let Some((_, m)) = &self.matrix_data
        {
            let n = k1.saturating_sub(k0).max(1);
            let cols = n.min(MATRIX_COLS);
            let lut = sa_render::Palette::parse("inferno")
                .unwrap_or_default()
                .lut();
            let mut px = Vec::with_capacity(cols * a.nbins);
            // Row 0 at the top = highest bin.
            for j in (0..a.nbins).rev() {
                for c in 0..cols {
                    let k = (k0 + c * n / cols).min(a.nsym.saturating_sub(1));
                    let v = m.get(j * a.nsym + k).copied().unwrap_or(f32::NAN);
                    let col = match self.matrix_kind {
                        MatrixKind::Amplitude => {
                            let t = ((v + 24.0) / 30.0).clamp(0.0, 1.0);
                            let l = lut[(t * 255.0) as usize];
                            Color32::from_rgb(l[0], l[1], l[2])
                        }
                        _ => phase_color(v),
                    };
                    px.push(col);
                }
            }
            let img = ColorImage::new([cols.max(1), a.nbins.max(1)], px);
            self.matrix_tex = Some((
                tkey,
                ui.ctx().load_texture(
                    format!("ofdm_mx{}", self.id),
                    img,
                    egui::TextureOptions::NEAREST,
                ),
            ));
        }
        let size = Vec2::new(ui.available_width(), h.max(60.0));
        let (resp, painter) = ui.allocate_painter(size, Sense::click_and_drag());
        let rect = resp.rect;
        // The channels of the spectrum's view (U-11): zoomed and panned together; the margin
        // bins of the spectrum have no rows here.
        let (v0, v1) = self.chan_view(a);
        let mv = matrix_view((v0, v1), a.bin_lo, a.nbins);
        let row_y = |c: f64, (m0, m1): (f64, f64)| {
            rect.bottom() - ((c - m0) / (m1 - m0)) as f32 * rect.height()
        };
        let sym_x = |s: f64| rect.left() + matrix_x_frac(s, sv) as f32 * rect.width();
        let frac_of = |p: Pos2| f64::from((p.x - rect.left()) / rect.width().max(1.0));
        painter.rect_filled(rect, 0.0, Color32::from_rgb(12, 14, 30));
        if let (Some((_, t)), Some((m0, m1))) = (&self.matrix_tex, mv) {
            let mlo = a.bin_lo as f64 - 0.5;
            let nb = a.nbins.max(1) as f64;
            let tw = k1.saturating_sub(k0).max(1) as f64;
            painter.image(
                t.id(),
                rect,
                Rect::from_min_max(
                    Pos2::new(
                        ((sv.0 - k0 as f64) / tw) as f32,
                        (1.0 - (m1 - mlo) / nb) as f32,
                    ),
                    Pos2::new(
                        ((sv.1 - k0 as f64) / tw) as f32,
                        (1.0 - (m0 - mlo) / nb) as f32,
                    ),
                ),
                Color32::WHITE,
            );
        }
        // Current symbol and selected channel.
        let x = sym_x(self.cur_symbol as f64 + 0.5);
        if (rect.left()..=rect.right()).contains(&x) {
            painter.line_segment(
                [Pos2::new(x, rect.top()), Pos2::new(x, rect.bottom())],
                Stroke::new(1.0, Color32::WHITE.gamma_multiply(0.6)),
            );
        }
        if let (Some(b), Some(m)) = (self.sel_bin, mv) {
            let y = row_y(b as f64, m);
            if (rect.top()..=rect.bottom()).contains(&y) {
                painter.line_segment(
                    [Pos2::new(rect.left(), y), Pos2::new(rect.left() + 8.0, y)],
                    Stroke::new(2.0, RED),
                );
            }
        }
        // Cursor (U-14): a click on a cell selects its symbol and channel.
        if mv.is_some() {
            crate::plot_cursor::apply(ui.ctx(), resp.hover_pos().map(|_| PlotHit::Clickable), None);
        }
        let mut click_at = resp
            .clicked()
            .then(|| resp.interact_pointer_pos())
            .flatten();
        // A horizontal drag sets First and Last of the constellations at once (O-40): the
        // symbols under the press and the release, ordered; the range is shown meanwhile. A
        // press that hardly moved sideways (a long press) is a click.
        if resp.drag_started()
            && let Some(p) = ui.input(|i| i.pointer.press_origin())
        {
            self.mx_drag = Some((self.ch_gen, matrix_symbol(frac_of(p), sv, a.nsym), p.x));
        }
        let pointer = ui
            .ctx()
            .pointer_latest_pos()
            .or(resp.interact_pointer_pos());
        let drag_to = pointer.map(|p| (matrix_symbol(frac_of(p), sv, a.nsym), p.x));
        if let (Some((g, _, x0)), Some((_, x1))) = (self.mx_drag, drag_to)
            && g == self.ch_gen
            && (x1 - x0).abs() < DRAG_MIN_PT
        {
            if resp.drag_stopped() {
                click_at = pointer;
                self.mx_drag = None;
            }
        } else if let (Some((g, s0, _)), Some((s1, _))) = (self.mx_drag, drag_to)
            && g == self.ch_gen
        {
            let (f, l) = (s0.min(s1), s0.max(s1));
            let (xa, xb) = (
                sym_x(f as f64).max(rect.left()),
                sym_x(l as f64 + 1.0).min(rect.right()),
            );
            let band = Rect::from_x_y_ranges(xa..=xb.max(xa + 1.0), rect.y_range());
            painter.rect_filled(band, 0.0, Color32::from_white_alpha(40));
            painter.rect_stroke(
                band,
                0.0,
                Stroke::new(1.0, YELLOW),
                egui::StrokeKind::Inside,
            );
            painter.text(
                band.left_top() + Vec2::new(3.0, 2.0),
                egui::Align2::LEFT_TOP,
                format!("First {f}  Last {l}"),
                egui::FontId::monospace(11.0),
                YELLOW,
            );
            if resp.drag_stopped() {
                self.set_const_range(f, l, true, a.nsym);
                self.mx_drag = None;
            }
        }
        if resp.drag_stopped() || !resp.dragged() && !resp.drag_started() {
            self.mx_drag = None;
        }
        if let Some(p) = click_at
            && let Some((m0, m1)) = mv
        {
            let k = matrix_symbol(frac_of(p), sv, a.nsym);
            let c = m0 + f64::from((rect.bottom() - p.y) / rect.height().max(1.0)) * (m1 - m0);
            self.cur_symbol = k;
            let b = (c.round() as i64).clamp(a.bin_lo, a.bin_lo + a.nbins as i64 - 1);
            self.select_bin(a, Some(b));
        }
        // Wheel / trackpad (U-10, U-11): the channel axis is vertical here (bins upwards);
        // the pointer's bin stays put while zooming. ⌥/Alt + wheel / pinch zooms the symbols
        // (O-40) around the pointer's symbol, a horizontal scroll (Shift + wheel) pans them.
        let over = ui.rect_contains_pointer(rect);
        let (sx, sy, zoom, alt) = if over {
            ui.input(|i| {
                (
                    i.smooth_scroll_delta.x,
                    i.smooth_scroll_delta.y,
                    i.zoom_delta(),
                    i.modifiers.alt,
                )
            })
        } else {
            (0.0, 0.0, 1.0, false)
        };
        let ax = ui
            .ctx()
            .pointer_hover_pos()
            .map_or(0.5, |p| frac_of(p).clamp(0.0, 1.0));
        let sw = if alt {
            let w = crate::plot_util::wheel_from([sx, sy], zoom, true);
            Wheel {
                zoom_x: w.zoom_y,
                ..Wheel::default()
            }
        } else {
            Wheel {
                pan: sx,
                ..Wheel::default()
            }
        };
        if !sw.is_idle() {
            self.sym_view = sym_nav(self.sym_view, a.nsym, &sw, ax, rect.width());
        }
        let w = if alt {
            Wheel::default()
        } else {
            crate::plot_util::wheel_from([0.0, sy], zoom, false)
        };
        if !w.is_idle() {
            let w = Wheel { pan: -w.pan, ..w };
            let anchor = ui.ctx().pointer_hover_pos().map_or(0.5, |p| {
                f64::from((rect.bottom() - p.y) / rect.height().max(1.0))
            });
            match mv {
                // Zoom / pan the matrix's own rows: the row under the pointer stays put.
                Some(m) => {
                    let full = spectrum_full(a);
                    let mfull = matrix_view(full, a.bin_lo, a.nbins).unwrap_or(full);
                    self.ch_view = matrix_nav(m, full, mfull, &w, anchor, rect.height());
                }
                None => self.chan_wheel(a, &w, 0.5, rect.height()),
            }
        }
        self.ch_rects.matrix = rect;
        resp.on_hover_text(format!(
            "Channels (bins {}…{}, bottom → top) × symbols (0…{}, left → right); click: symbol and \
             channel; drag left / right: First and Last of the constellations. Pilots are the \
             steady rows (O-36). Scroll: pan the channels; pinch or ⌘/Ctrl + wheel: zoom them \
             (with the spectrum); ⌥/Alt + wheel or ⌥/Alt + pinch: zoom the symbols; Shift + \
             wheel or a horizontal swipe: pan them",
            a.bin_lo,
            a.bin_lo + a.nbins as i64 - 1,
            a.nsym.saturating_sub(1)
        ));
    }
}

/// Width of the Analyze / Stop + progress slot of the Channels parameters (GitHub #49).
const ANALYZE_SLOT_W: f32 = 150.0;

/// The wrapped rows of the Channels tab whose heights are kept ([`OfdmWin::row_h`]).
const ROW_PARAMS: usize = 0;
const ROW_SYMBOL: usize = 1;
const ROW_SPECTRUM: usize = 2;
const ROW_CONST_TITLE: usize = 3;
const ROW_CONST_RANGE: usize = 4;
const ROW_CONST_PLAY: usize = 5;
const ROW_NOTES: usize = 6;
const ROWS: usize = 7;

/// Height of a wrapped row for the width it was laid out at (GitHub #49).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct StableRow {
    width: f32,
    /// Height of the body text when it was laid out (another zoom / font size starts again).
    font: f32,
    height: f32,
}

/// The [`StableRow`] of `slot` for the current width and text size: kept, or empty when
/// either changed.
fn stable_key(ui: &egui::Ui, slot: &mut StableRow) {
    let width = ui.available_width();
    let font = ui.text_style_height(&egui::TextStyle::Body);
    if (width - slot.width).abs() > 0.5 || (font - slot.font).abs() > 0.01 {
        *slot = StableRow {
            width,
            font,
            height: 0.0,
        };
    }
}

/// `ui.horizontal_wrapped` whose height never shrinks while the available width stays the
/// same (GitHub #49): a row whose content wraps on some frames only (a note shown on some
/// symbols, a number gaining a digit, Analyze ↔ Stop + progress) keeps the height of its
/// tallest layout, so the graphs under it (sized from the remaining height) do not jump up
/// and down during playback. Another width (the window resized) starts again.
fn stable_wrapped<R>(
    ui: &mut egui::Ui,
    slot: &mut StableRow,
    add: impl FnOnce(&mut egui::Ui) -> R,
) -> R {
    stable_key(ui, slot);
    let r = ui.horizontal_wrapped(add);
    let h = r.response.rect.height();
    // The rest of the tallest layout as space under the row (the parent is vertical).
    if h < slot.height {
        ui.add_space(slot.height - h);
    }
    slot.height = slot.height.max(h);
    r.inner
}

/// `ui.vertical` whose height never shrinks while the available width stays the same, as
/// [`stable_wrapped`] (GitHub #49): lines that come and go leave their space.
fn stable_vertical<R>(
    ui: &mut egui::Ui,
    slot: &mut StableRow,
    add: impl FnOnce(&mut egui::Ui) -> R,
) -> R {
    stable_key(ui, slot);
    let r = ui.vertical(add);
    let h = r.response.rect.height();
    if h < slot.height {
        ui.add_space(slot.height - h);
    }
    slot.height = slot.height.max(h);
    r.inner
}

/// The read-out `symbol k / N  t = … s` of the Channels tab (O-37) in a fixed width: padded
/// with trailing spaces to the length it has at the last symbol (`nsym − 1`, its time
/// `t_last`), so that the monospace label keeps its width (and the row its wrapping) during
/// playback (GitHub #49).
fn symbol_readout(k: usize, nsym: usize, t: f64, t_last: f64) -> String {
    let text = |k: usize, t: f64| format!("symbol {k} / {nsym}  t = {t:.4} s");
    let s = text(k, t);
    let widest = text(nsym.saturating_sub(1).max(k), t_last.max(t))
        .chars()
        .count();
    let n = s.chars().count();
    format!("{s}{}", " ".repeat(widest.saturating_sub(n)))
}

fn adp_min() -> usize {
    ofdm::adp::MIN_BLOCK
}

/// Cyclic colour of a phase (rad).
fn phase_color(ph: f32) -> Color32 {
    let h = (ph / std::f32::consts::TAU).rem_euclid(1.0) * 6.0;
    let x = 1.0 - (h % 2.0 - 1.0).abs();
    let (r, g, b) = match h as u32 {
        0 => (1.0, x, 0.0),
        1 => (x, 1.0, 0.0),
        2 => (0.0, 1.0, x),
        3 => (0.0, x, 1.0),
        4 => (x, 0.0, 1.0),
        _ => (1.0, 0.0, x),
    };
    Color32::from_rgb((r * 220.0) as u8, (g * 220.0) as u8, (b * 220.0) as u8)
}

/// A `DragValue` of a high-precision value: shown rounded, but edited as text with full
/// precision, so leaving the field unchanged (Esc or a click elsewhere) never rounds the
/// value. egui 0.37 commits the edit text once more on the frame after the focus is lost, so a
/// rounded edit text would replace the value with its rounding.
fn precise_value(ui: &mut egui::Ui, dv: crate::ui_kit::NumDrag<'_>) -> egui::Response {
    // The DragValue takes the next auto id: in text edit while it has the focus.
    let id = ui.next_auto_id();
    let editing = ui.memory(|m| m.has_focus(id));
    let dv = if editing {
        dv.custom_formatter(|v, _| format!("{v}"))
    } else {
        dv
    };
    ui.add(dv)
}

/// `± U` with a finite uncertainty, "± n/a" otherwise.
fn pm(u: f64) -> String {
    if u.is_finite() {
        format!("± {u:.4}")
    } else {
        "± n/a".to_string()
    }
}

/// Amber (weak) or red (none) banner of the ADP reliability; nothing when reliable.
fn reliability_banner(ui: &mut egui::Ui, r: &ofdm::OfdmAdpResult) {
    let Some(msg) = r.reliability.message(r.am) else {
        return;
    };
    let c = if r.reliability == ofdm::OfdmReliability::Weak {
        AMBER
    } else {
        RED
    };
    ui.label(RichText::new(format!("⚠ {msg}")).color(c).strong());
}

/// `n/d` with positive integers.
fn parse_fraction(s: &str) -> Option<(u64, u64)> {
    let (n, d) = s.trim().split_once('/')?;
    let (n, d) = (n.trim().parse::<u64>().ok()?, d.trim().parse::<u64>().ok()?);
    (n > 0 && d > 0).then_some((n, d))
}

/// Armed-state label next to the ADP button / Resample: the K assumed by the next ADP.
fn armed_text(k: Option<(u64, u64)>) -> RichText {
    match k {
        Some((n, d)) => RichText::new(format!("armed: assume K = {n}/{d}"))
            .color(AMBER)
            .strong(),
        None => RichText::new("no K assumed").weak(),
    }
}

/// Banner text while ADP's offset rests on an assumed K, or when the assumed K added no
/// precision and the CP value was kept (`None` otherwise).
fn assumed_banner_text(r: &ofdm::OfdmAdpResult) -> Option<String> {
    if let Some(msg) = &r.assumed_no_gain {
        let mut m = msg.clone();
        if let Some(c) = m.get(..1) {
            let up = c.to_uppercase();
            m.replace_range(..1, &up);
        }
        return Some(format!("{m}."));
    }
    let (n, d) = r.assumed_k?;
    let what = if r.rotation_assumed {
        "Offset and rotation assume"
    } else {
        "Offset assumes"
    };
    let cp = if r.offset_coarse_unc_hz.is_finite() {
        format!(
            "{:+.4} ± {:.4} Hz",
            r.offset_coarse_hz, r.offset_coarse_unc_hz
        )
    } else {
        format!("{:+.4} Hz (± n/a)", r.offset_coarse_hz)
    };
    Some(format!(
        "{what} K = {n}/{d} (unverified). Unconditional CP: {cp}."
    ))
}

/// Amber banner of an assumed K (ADP and Channels tabs).
fn assumed_banner(ui: &mut egui::Ui, r: &ofdm::OfdmAdpResult) {
    if let Some(t) = assumed_banner_text(r) {
        ui.label(RichText::new(format!("⚠ {t}")).color(AMBER).strong());
    }
}

/// A modulation label, marked when its QPSK / π/4 split rests on an assumed K.
fn modulation_text(label: &str, assumed: Option<(u64, u64)>) -> String {
    match assumed {
        Some((n, d)) => format!("{label} (assuming K = {n}/{d})"),
        None => label.to_string(),
    }
}

/// Br with its uncertainty; an exactly snapped LS shows as exact, not as float noise.
fn br_text(br: f64, unc: f64) -> String {
    if !unc.is_finite() {
        format!("{br:.6} Bd  (± n/a)")
    } else if unc <= 1e-12 * br {
        format!("{br:.6} Bd  (exact: LS snapped)")
    } else {
        format!("{br:.6} Bd  (± {unc:.1e})")
    }
}

/// The window's buttons for the tours (X-1, "Do it for me").
impl OfdmWin {
    /// ADP tab ▸ ADP.
    pub fn press_adp(&mut self) {
        self.tab = Tab::Adp;
        self.start_adp();
    }

    /// Calculator K ▸ List of K.
    pub fn press_list_of_k(&mut self) {
        self.tab = Tab::CalcK;
        self.run_k_list();
    }

    /// Channels of the candidate (as a double-click on it).
    pub fn press_channels(&mut self) {
        self.chp = self.channel_params_from_candidate();
        self.tab = Tab::Channels;
        self.start_channels();
    }

    /// List of K has a result.
    pub fn has_k_list(&self) -> bool {
        self.k_list.is_some()
    }

    /// The channel analysis has a result.
    pub fn has_channels(&self) -> bool {
        self.ch.is_some()
    }
}

/// What the U-11 app tests read from the Channels tab.
#[cfg(test)]
#[derive(Debug, Clone)]
pub(crate) struct ChProbe {
    pub sel_bin: Option<i64>,
    /// The zoomed view (`None` = all channels).
    pub view: Option<(f64, f64)>,
    pub full: (f64, f64),
    pub bins: Vec<i64>,
    pub plot: Rect,
    pub scale: Rect,
    pub bar: Rect,
    pub matrix: Rect,
    pub reset: Rect,
    /// The level scale (Y) and the visible level range, dB re the strongest bin.
    pub yaxis: Rect,
    pub yview: Option<(f64, f64)>,
    pub labels: bool,
    pub cur_symbol: usize,
    pub slider: Option<egui::Id>,
    /// The bin coordinates of the matrix rows (bin `b` spans `b ± 0.5`).
    pub rows: (f64, f64),
    /// The symbol stepping group and the constellation (O-37).
    pub symbols: Rect,
    pub constellation: Rect,
    pub nsym: usize,
}

#[cfg(test)]
impl OfdmWin {
    pub(crate) fn ch_probe(&self) -> Option<ChProbe> {
        let a = self.ch.as_ref()?;
        let r = self.ch_rects;
        Some(ChProbe {
            sel_bin: self.sel_bin,
            view: self.ch_view,
            full: spectrum_full(a),
            bins: a.channel_bins.clone(),
            plot: r.plot,
            scale: r.scale,
            bar: r.bar,
            matrix: r.matrix,
            reset: r.reset,
            yaxis: r.yaxis,
            yview: self.ch_yview,
            labels: r.labels,
            cur_symbol: self.cur_symbol,
            slider: r.slider,
            symbols: r.symbols,
            constellation: r.constellation,
            nsym: a.nsym,
            rows: (
                a.bin_lo as f64 - 0.5,
                a.bin_lo as f64 + a.nbins as f64 - 0.5,
            ),
        })
    }
}

/// The triangle map zoomed from `spp` to `new` samples/px (U-10): the pan (relative to the
/// apex-centred view of [`OfdmWin::triangle_panel`]) that keeps the sample at point `x` of the
/// view starting at `v0` (the first sample actually shown) at the same point.
fn tri_pan_for_zoom(v0: f64, spp: f32, new: f32, x: f64, apex: f64, width: f32, nv: usize) -> f64 {
    let v0_new = v0 + x * f64::from(spp - new);
    let centred = apex - f64::from(width * new) / 2.0;
    (v0_new - centred).rem_euclid(nv.max(1) as f64)
}

// ------------------------------------------------------------------ Channels: keys and zoom

/// Smallest visible channel span, bins (U-11).
const MIN_CHAN_SPAN: f64 = 4.0;
/// Space between two bin labels of the channel scale, points.
const LABEL_GAP: f32 = 4.0;
/// Level range of the Channels spectrum at full view, dB below the strongest bin.
const SPEC_DB_RANGE: f64 = 60.0;
/// Smallest level span of the Y zoom, dB (enough to tell 0.1 dB apart).
const MIN_Y_SPAN_DB: f64 = 0.5;
/// Width of the level scale left of the Channels spectrum, points.
const Y_AXIS_W: f32 = 40.0;
/// Fewest points between two ticks of the level scale.
const Y_TICK_PX: f32 = 22.0;
/// Fewer points per visible channel than this: the labels are not even laid out.
const MIN_LABEL_PX: f32 = 6.0;

/// Screen rectangles of the Channels tab's last frame (U-11 pointer tests); `labels`: the bin
/// numbers were drawn.
#[derive(Debug, Clone, Copy)]
struct ChRects {
    plot: Rect,
    scale: Rect,
    bar: Rect,
    matrix: Rect,
    /// Zoom: full reset of the matrix (O-40).
    matrix_reset: Rect,
    reset: Rect,
    /// The level scale (Y) left of the spectrum.
    yaxis: Rect,
    /// The Linear and dB buttons of the level scale toggle.
    scale_btns: [Rect; 2],
    labels: bool,
    /// The Symbol slider.
    slider: Option<egui::Id>,
    /// The symbol stepping group (◀, slider, ▶, read-out).
    symbols: Rect,
    /// The constellation (absolute box).
    constellation: Rect,
    /// The relative constellation box (O-31).
    constellation_rel: Rect,
}

impl Default for ChRects {
    fn default() -> Self {
        ChRects {
            plot: Rect::NOTHING,
            scale: Rect::NOTHING,
            bar: Rect::NOTHING,
            matrix: Rect::NOTHING,
            matrix_reset: Rect::NOTHING,
            reset: Rect::NOTHING,
            yaxis: Rect::NOTHING,
            scale_btns: [Rect::NOTHING; 2],
            labels: false,
            slider: None,
            symbols: Rect::NOTHING,
            constellation: Rect::NOTHING,
            constellation_rel: Rect::NOTHING,
        }
    }
}

/// A channel-selection key (U-11).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChanStep {
    /// ← : the next lower channel.
    Prev,
    /// → : the next higher channel.
    Next,
    /// Home: the lowest channel.
    First,
    /// End: the highest channel.
    Last,
}

/// The channel selected by `step` from `cur` among the ascending `bins` (U-11): clamped at
/// both ends (no wrap); from a bin that is not a channel (a click on a gap, a stale
/// selection), ←/→ go to the nearest channel below / above it. `None` only without channels.
fn step_channel(bins: &[i64], cur: Option<i64>, step: ChanStep) -> Option<i64> {
    let (&first, &last) = (bins.first()?, bins.last()?);
    let Some(c) = cur else {
        return Some(match step {
            ChanStep::Prev | ChanStep::Last => last,
            ChanStep::Next | ChanStep::First => first,
        });
    };
    Some(match step {
        ChanStep::First => first,
        ChanStep::Last => last,
        ChanStep::Prev => bins.iter().rev().copied().find(|&b| b < c).unwrap_or(first),
        ChanStep::Next => bins.iter().copied().find(|&b| b > c).unwrap_or(last),
    })
}

/// The detected channel nearest to bin `b` (the lower one on a tie), or `b` itself without
/// channels: a click on the channel strip (O-38).
fn nearest_channel(bins: &[i64], b: i64) -> i64 {
    bins.iter()
        .copied()
        .min_by_key(|c| c.abs_diff(b))
        .unwrap_or(b)
}

/// The bin has analysed values (a constellation, a matrix row): inside the stored bins.
fn bin_is_stored(a: &ChannelAnalysis, b: i64) -> bool {
    b >= a.bin_lo && b < a.bin_lo + a.nbins as i64
}

/// Warning of a virtual shift `d` Hz off the reference (ADP's or a typed one; beyond the alias
/// bound, O-33), with the channel layout at the reference's shift when it differs
/// (`ref_layout`: channels, pilots).
fn off_grid_text(
    a: &ChannelAnalysis,
    r: ShiftRef,
    d: f64,
    ref_layout: Option<(usize, usize)>,
) -> String {
    let here = (a.channel_bins.len(), a.pilots.len());
    let layout = match ref_layout {
        Some(l) if l != here => format!(
            "; {} channels, {} pilots here, {} channels, {} pilots at the reference's shift",
            here.0, here.1, l.0, l.1
        ),
        _ => String::new(),
    };
    format!(
        "Virtual shift {:+.4} Hz is {d:+.2} Hz off {} {:+.4} Hz (reference: {}; beyond ±{:.3} \
         Hz): off the channel grid, channels, pilots and constellations may be wrong{layout} — \
         Reset to ADP shift",
        a.params.offset_hz,
        r.name(),
        r.offset_hz,
        if r.typed { "typed" } else { "ADP" },
        r.bound_hz
    )
}

/// Note next to the spectrum title when the current symbol is shown on its own frequency grid
/// (O-30, GitHub #34): the virtual shift used and its distance from the channel grid.
fn own_grid_text(g: &SymbolGrid) -> String {
    format!(
        "own grid: shift {}, {:+.2} Hz off the channels",
        fmt_hz(g.offset_hz, 2),
        g.delta_hz
    )
}

/// Hover text of [`own_grid_text`].
const OWN_GRID_HOVER: &str = "This symbol's tones lie between the channel bins (another \
     frequency grid, e.g. a modem's end section): on the channel grid they would leak into \
     every bin, so the spectrum shows the symbol with the virtual shift its own cyclic prefix \
     gives. The bin numbers stay; the constellations and the matrix use the channel grid.";

/// The red label of the selected bin over the Channels spectrum (O-38): "channel bin N (f)"
/// for a detected channel; a bin picked outside the channels says so, and a margin bin of the
/// spectrum that has no analysed values (hence no constellation) says that too.
#[cfg(test)]
fn sel_bin_text(a: &ChannelAnalysis, b: i64) -> String {
    sel_bin_text_at(a, b, a.params.offset_hz)
}

/// [`sel_bin_text`] with the bin's frequency on the grid of virtual shift `offset_hz` (the
/// shown symbol's own grid, GitHub #34, else the analysis shift).
fn sel_bin_text_at(a: &ChannelAnalysis, b: i64, offset_hz: f64) -> String {
    let f = fmt_hz(b as f64 * a.shift + offset_hz, HZ_DEC);
    if a.channel_bins.binary_search(&b).is_ok() {
        format!("channel bin {b} ({f})")
    } else if bin_is_stored(a, b) {
        format!("bin {b} ({f}) (not a channel)")
    } else {
        format!("bin {b} ({f}) (not a channel, not analysed)")
    }
}

/// Bins `lo..=hi` of the Channels spectrum: the stored bins ± 4, inside the FFT.
fn spectrum_bins(a: &ChannelAnalysis) -> (i64, i64) {
    let bin0 = -((a.params.lu / 2) as i64);
    let lo = (a.bin_lo - 4).max(bin0);
    let hi = (a.bin_lo + a.nbins as i64 + 4).min(bin0 + a.params.lu as i64 - 1);
    (lo, hi.max(lo))
}

/// The whole channel axis in bin coordinates (bin `b` spans `b ± 0.5`).
fn spectrum_full(a: &ChannelAnalysis) -> (f64, f64) {
    let (lo, hi) = spectrum_bins(a);
    (lo as f64 - 0.5, hi as f64 + 0.5)
}

/// Level range of the Channels spectrum at full view, relative to the strongest bin of the
/// shown symbol: dB, the top 60 dB; Linear, 0…100 % of its amplitude.
fn spec_y_full(unit: SpecScale) -> (f64, f64) {
    match unit {
        SpecScale::Db => (-SPEC_DB_RANGE, 0.0),
        SpecScale::Linear => (0.0, 100.0),
    }
}

/// Bar of an odd bin of the Channels spectrum: SA's violet (measured from SA 6.2.6.7's symbol
/// spectrum, O-30).
const BAR_ODD: Color32 = Color32::from_rgb(102, 102, 216);
/// Bar of an even bin: SA's cyan.
const BAR_EVEN: Color32 = Color32::from_rgb(35, 194, 233);

/// Colour of the bar of bin `b` in the Channels spectrum (O-30): the selected bin red, a pilot
/// yellow, otherwise alternately violet (odd bins) and cyan (even bins) as SA draws them, so
/// that a comb on every other bin (an end section's tones, pilots) is one colour. The parity
/// is of the signed bin number (the shown bin numbers), the same on both level scales.
fn bin_bar_colour(b: i64, selected: Option<i64>, pilot: bool) -> Color32 {
    if Some(b) == selected {
        RED
    } else if pilot {
        YELLOW
    } else if b.rem_euclid(2) == 1 {
        BAR_ODD
    } else {
        BAR_EVEN
    }
}

/// The height of a bar of power `rel_db` dB re the strongest bin in the units of `unit`: the
/// dB value, or the amplitude ratio `10^(rel_db/20)` in % (100 % = the strongest bin).
fn bar_level(unit: SpecScale, rel_db: f32) -> f64 {
    let d = f64::from(rel_db);
    match unit {
        SpecScale::Db => d,
        SpecScale::Linear => 100.0 * 10f64.powf(d / 20.0),
    }
}

/// Alt + wheel / Alt + pinch on the Channels spectrum (U-10): zoom the level range `view` by
/// `zoom` (> 1 zooms in) around the level at `anchor` (the pointer's fraction of the plot
/// height from the bottom, clamped to it), inside [`spec_y_full`] with at least
/// [`MIN_Y_SPAN_DB`] (dB, or % on the linear scale).
fn spec_y_nav(unit: SpecScale, view: (f64, f64), zoom: f64, anchor: f64) -> (f64, f64) {
    let w = Wheel {
        zoom_x: zoom,
        ..Wheel::default()
    };
    nav_range(view, spec_y_full(unit), MIN_Y_SPAN_DB, &w, anchor, 1.0)
}

/// Ticks of the level scale over `(lo, hi)` dB on `px` points: a 1-2-5 step with at least
/// [`Y_TICK_PX`] points between ticks, and the multiples of it inside the range.
fn y_ticks((lo, hi): (f64, f64), px: f32) -> (f64, Vec<f64>) {
    let span = (hi - lo).max(1e-9);
    let want = span * f64::from(Y_TICK_PX) / f64::from(px.max(1.0));
    let mut step = 0.1;
    'find: for e in [0.1, 1.0, 10.0, 100.0] {
        for m in [1.0, 2.0, 5.0] {
            step = m * e;
            if step >= want {
                break 'find;
            }
        }
    }
    let first = (lo / step - 1e-9).ceil() as i64;
    let last = (hi / step + 1e-9).floor() as i64;
    (step, (first..=last).map(|i| i as f64 * step).collect())
}

/// Decimals of the tick labels of a 1-2-5 `step`.
fn tick_decimals(step: f64) -> usize {
    if step >= 1.0 { 0 } else { 1 }
}

/// A level in dB with `dec` decimals, without a negative zero.
fn fmt_db(v: f64, dec: usize) -> String {
    let s = format!("{v:.dec$}");
    match s.strip_prefix('-') {
        Some(m) if m.chars().all(|c| c == '0' || c == '.') => m.to_string(),
        _ => s,
    }
}

/// The red label of the selected bin with its `level` (dB re the strongest bin of the shown
/// symbol) in the units of `unit` (`…, -1.1 dB` or `…, 88.1%`), when the bin is on the
/// spectrum; its frequency on the grid of virtual shift `offset_hz` (the shown spectrum's).
fn sel_bin_label(
    a: &ChannelAnalysis,
    b: i64,
    level: Option<f32>,
    unit: SpecScale,
    offset_hz: f64,
) -> String {
    let t = sel_bin_text_at(a, b, offset_hz);
    match (level, unit) {
        (Some(l), SpecScale::Db) => format!("{t}, {} dB", fmt_db(f64::from(l), 1)),
        (Some(l), SpecScale::Linear) => format!("{t}, {}%", fmt_db(bar_level(unit, l), 1)),
        (None, _) => t,
    }
}

/// Smallest span of the channel view: [`MIN_CHAN_SPAN`] bins, at most the whole axis.
fn min_chan_span(full: (f64, f64)) -> f64 {
    MIN_CHAN_SPAN.min(full.1 - full.0)
}

/// The channel view after a wheel / pinch gesture (U-10 rule via [`nav_range`]): zoom around
/// `anchor` (fraction of the view), pan by points of a `px`-point view; stays inside `full`
/// with at least [`MIN_CHAN_SPAN`] bins.
fn chan_nav(view: (f64, f64), full: (f64, f64), w: &Wheel, anchor: f64, px: f32) -> (f64, f64) {
    nav_range(view, full, min_chan_span(full), w, anchor, px)
}

/// The view moved (not resized) so that channel `bin` is inside it (U-11), then kept inside
/// `full`.
fn keep_visible(view: (f64, f64), full: (f64, f64), bin: i64) -> (f64, f64) {
    let (lo, hi) = view;
    let (b0, b1) = (bin as f64 - 0.5, bin as f64 + 0.5);
    let d = if b0 < lo {
        b0 - lo
    } else if b1 > hi {
        b1 - hi
    } else {
        0.0
    };
    clamp_range((lo + d, hi + d), full, 0.0)
}

/// The part of the channel view that has matrix rows (bins `bin_lo..bin_lo + nbins`), or
/// `None` when the view shows only the spectrum's margin.
fn matrix_view(view: (f64, f64), bin_lo: i64, nbins: usize) -> Option<(f64, f64)> {
    let m0 = view.0.max(bin_lo as f64 - 0.5);
    let m1 = view.1.min(bin_lo as f64 + nbins as f64 - 0.5);
    (m1 > m0).then_some((m0, m1))
}

/// Fewest symbols the zoomed matrix shows (O-40).
const MIN_SYM_SPAN: f64 = 8.0;

/// The whole symbol axis of the matrix: symbol `k` spans `k…k + 1` (O-40).
fn sym_full(nsym: usize) -> (f64, f64) {
    (0.0, nsym.max(1) as f64)
}

/// Fewest symbols of a zoomed matrix view: [`MIN_SYM_SPAN`], at most all of them.
fn min_sym_span(nsym: usize) -> f64 {
    MIN_SYM_SPAN.min(nsym.max(1) as f64)
}

/// The symbols `k0..k1` that a matrix view `(v0, v1)` (symbol units) touches, inside the
/// `nsym` symbols; at least one.
fn sym_window((v0, v1): (f64, f64), nsym: usize) -> (usize, usize) {
    let n = nsym.max(1);
    let k0 = (v0.floor().max(0.0) as usize).min(n - 1);
    let k1 = (v1.ceil().max(0.0) as usize).clamp(k0 + 1, n);
    (k0, k1)
}

/// Horizontal fraction (0 = left edge) of the symbol coordinate `s` in a matrix showing
/// `view` (O-40).
fn matrix_x_frac(s: f64, (v0, v1): (f64, f64)) -> f64 {
    (s - v0) / (v1 - v0).max(1e-9)
}

/// The symbol under a pointer at horizontal fraction `fx` (0 = left edge, clamped to the
/// plot) of a matrix showing the symbols `view`, inside `0..nsym` (O-40; the full view
/// `(0, nsym)` gives the unzoomed mapping `⌊fx·nsym⌋`).
fn matrix_symbol(fx: f64, (v0, v1): (f64, f64), nsym: usize) -> usize {
    let fx = if fx.is_finite() {
        fx.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let s = v0 + fx * (v1 - v0);
    // The right edge is the end of the last shown symbol, not the next one.
    let s = s.min(v1 - 1e-9);
    (s.floor().max(0.0) as usize).min(nsym.saturating_sub(1))
}

/// Least sideways movement, points, of a drag over the matrix that sets First / Last (O-40);
/// less is a click. egui's click distance (a quick press moving less than it is a click
/// before any drag starts), so that quick and slow presses follow one rule.
const DRAG_MIN_PT: f32 = 6.0;

/// Symbols `k0..k1` of the matrix texture for the symbol `view` (O-40): all of them while
/// they fit in [`MATRIX_COLS`] columns; else `cur` while it holds the view and is at most 3×
/// its span, or a new window of about 1.5× the span around it (edges on steps of 1/8 of the
/// span), so that panning and zooming rebuild it only now and then.
fn tex_window(cur: Option<(usize, usize)>, view: (f64, f64), nsym: usize) -> (usize, usize) {
    if nsym <= MATRIX_COLS {
        return (0, nsym);
    }
    let (v0, v1) = (view.0.max(0.0), view.1.min(nsym as f64));
    let span = (v1 - v0).max(1.0);
    // Never wider than the texture's columns unless the view itself is (then every column
    // is several symbols anyway).
    let cap = (MATRIX_COLS as f64).max(span.ceil() + 1.0);
    if let Some((k0, k1)) = cur
        && k0 as f64 <= v0
        && v1 <= k1 as f64
        && (k1 - k0) as f64 <= 3.0 * span
        && (k1 - k0) as f64 <= cap
    {
        return (k0, k1);
    }
    // A margin of a quarter of the span each side (1.5× the span), less near the cap.
    let m = (0.25 * span).min(((cap - span.ceil() - 1.0) / 2.0).max(0.0));
    let (mut lo, mut hi) = ((v0 - m).floor(), (v1 + m).ceil());
    let step = (span / 8.0).ceil().max(1.0);
    let (rl, rh) = ((lo / step).floor() * step, (hi / step).ceil() * step);
    if rh - rl <= cap {
        (lo, hi) = (rl, rh);
    }
    lo = lo.max(0.0).min(v0.floor());
    hi = hi.min(nsym as f64).max(v1.ceil());
    let k0 = lo as usize;
    (k0, (hi as usize).clamp(k0 + 1, nsym))
}

/// The symbol view of the matrix after a gesture (O-40, U-10 via [`nav_range`]): zoom
/// (`w.zoom_x`) around the symbol at `anchor` (fraction of the width), pan by `w.pan` points
/// of a `px`-point plot; at least [`MIN_SYM_SPAN`] symbols, inside them all; `None` = all.
fn sym_nav(
    view: Option<(f64, f64)>,
    nsym: usize,
    w: &Wheel,
    anchor: f64,
    px: f32,
) -> Option<(f64, f64)> {
    let full = sym_full(nsym);
    let v = nav_range(
        view.unwrap_or(full),
        full,
        min_sym_span(nsym),
        w,
        anchor,
        px,
    );
    (v != full).then_some(v)
}

/// Symbols by which the grid of `new` starts earlier than that of `old` (O-41: the same LU,
/// LS and timing analysed from another start), or `None` when the grids differ.
fn grid_shift(old: &ChannelAnalysis, new: &ChannelAnalysis) -> Option<i64> {
    let (o, n) = (old.symbol_starts.first()?, new.symbol_starts.first()?);
    let ls = new.params.ls;
    if old.params.lu != new.params.lu || old.params.ls != ls || ls.is_nan() || ls <= 0.0 {
        return None;
    }
    let d = (o - n) / ls;
    ((d - d.round()).abs() < 1e-6).then_some(d.round() as i64)
}

/// The channel view after a wheel / pinch gesture over the matrix (U-11). The gesture acts on
/// the rows the matrix shows (`m`, inside its rows `mfull`), so the row at `anchor` (fraction
/// from the bottom) stays under the pointer even when the spectrum's view includes margin bins
/// without rows; the spectrum then shows the same channels. Zooming out to all rows gives all
/// channels (`None`, the margin bins too).
fn matrix_nav(
    m: (f64, f64),
    full: (f64, f64),
    mfull: (f64, f64),
    w: &Wheel,
    anchor: f64,
    px: f32,
) -> Option<(f64, f64)> {
    let v = nav_range(m, mfull, min_chan_span(mfull), w, anchor, px);
    let all = v == mfull && (w.zoom_x < 1.0 || m == mfull);
    (!all && v != full).then_some(v)
}

/// Centre the triangle map on sample `i` (O-9): `(rotation of the full view, pan of the zoomed
/// view)`; the full view (`full`) keeps the pan, the zoomed one the rotation 0.
fn centre_on(i: f64, apex: f64, nv: usize, full: bool) -> (f64, Option<f64>) {
    let nv = nv.max(1) as f64;
    if full {
        ((i - nv / 2.0).rem_euclid(nv), None)
    } else {
        // v0 = apex − span/2 + pan = i − span/2.
        (0.0, Some((i - apex).rem_euclid(nv)))
    }
}

/// Trackpad scrolling per step of a stepping control (symbols, survey LS), points.
const WHEEL_STEP_PT: f32 = 40.0;

/// `cur` moved by `d` steps, clamped to `0..n` (no wrap); `n = 0` gives 0 (O-37).
fn step_index(cur: usize, d: i64, n: usize) -> usize {
    let last = n.saturating_sub(1) as i64;
    (cur as i64).saturating_add(d).clamp(0, last.max(0)) as usize
}

/// Steps of the wheel events of this frame over a stepping control (O-8, O-37): a mouse-wheel
/// notch (one line) is one step, trackpad scrolling one step per [`WHEEL_STEP_PT`] points
/// (the rest is kept in `acc`); wheel down or a swipe to the left = forward. `need_cmd`: only
/// with ⌘ / Ctrl held. Nothing when the pointer is not `over` the control.
fn wheel_steps(ui: &egui::Ui, over: bool, need_cmd: bool, acc: &mut f32) -> i64 {
    if !over {
        return 0;
    }
    let mut steps = 0i64;
    ui.input(|i| {
        for e in &i.events {
            let egui::Event::MouseWheel {
                unit,
                delta,
                modifiers,
                ..
            } = e
            else {
                continue;
            };
            if need_cmd && !(modifiers.command || modifiers.ctrl) {
                continue;
            }
            // The content moves with the delta: down / left reveals what follows.
            let v = if delta.x.abs() > delta.y.abs() {
                -delta.x
            } else {
                -delta.y
            };
            let lines = match unit {
                egui::MouseWheelUnit::Point => v / WHEEL_STEP_PT,
                egui::MouseWheelUnit::Line | egui::MouseWheelUnit::Page => v.signum(),
            };
            *acc += lines;
            let whole = acc.trunc();
            *acc -= whole;
            steps += whole as i64;
        }
    });
    steps
}

/// `true` when labels of widths `ws` centred at the ascending `xs` do not overlap, with `gap`
/// points between neighbours (U-11: all bin numbers or none).
fn labels_fit(xs: &[f32], ws: &[f32], gap: f32) -> bool {
    xs.windows(2)
        .zip(ws.windows(2))
        .all(|(x, w)| x[1] - x[0] >= (w[0] + w[1]) / 2.0 + gap)
}

/// Tester's O-30 / GitHub #34 tests: symbols on their own grid while stepping.
#[cfg(test)]
mod o30_tester_tests;
/// Tester's channel range (O-38) / two boxes, First / Last, Show / Break (O-31, O-32, O-39)
/// tests.
#[cfg(test)]
mod o39_tester_tests;
/// Tester's Survey (O-8) / symbol stepping (O-37) tests: lead-ins, sessions, keys, edges.
#[cfg(test)]
mod o8_tester_tests;
/// Survey (O-8), symbol stepping (O-37) and Centre on click (O-9) tests.
#[cfg(test)]
mod o8_tests;
/// Tester's U-11 tests (keys, zoom, bin numbers on `sa gen` OFDM signals).
#[cfg(test)]
mod u11_tester_tests;
/// Tester's U-39 tests: Virtual shift / Symbol NumDrags, keys vs. the tab's shortcuts.
#[cfg(test)]
mod u39t_tester_tests;

/// Sync to pilot on a data channel, Auto from an alias, Reset to ADP shift, the shift warning
/// and a long status line (O-33 / O-36 / O-31).
#[cfg(test)]
mod o33_tests;
/// Tester's O-33 / O-36 / O-31 Channels-tab tests (Sync / Auto / Reset / Use ADP's by
/// clicks, the typed reference, refusals, cancel during a restart, narrow status line).
#[cfg(test)]
mod o33t_tester_tests;
/// Tester's O-40 / O-41 workflow and edge tests.
#[cfg(test)]
mod o40_tester_tests;
/// Matrix drag → First / Last, symbol zoom, From the start of the selection (O-40, O-41).
#[cfg(test)]
mod o40_tests;
/// Auto (blind), blind Sync to pilot, the Equalised constellation (O-42).
#[cfg(test)]
mod o42_tests;
/// Tester's O-42 workflow: Auto (blind), Equalised, First / Last stepping, session.
#[cfg(test)]
mod o42t_tester_tests;
/// Tester's O-43: the scattered pilots' pattern line and the Equalised box without pilot
/// cells.
#[cfg(test)]
mod o43t_tester_tests;
/// Tester's P-61 check that the shared point drawing paints the O-44 boxes as before.
#[cfg(test)]
mod o44p61t_tester_tests;
/// Tester's O-44 point-style menu and the window's busy jobs.
#[cfg(test)]
mod o44t_tester_tests;
/// No flicker during playback / analysis (GitHub #49) and the Loop virtual shift (O-45).
#[cfg(test)]
mod o45_tests;
/// Tester's GitHub #49 layout stability and O-45 workflow tests.
#[cfg(test)]
mod o45t_tester_tests;
/// Level (Y) zoom of the Channels spectrum (O-30, U-10).
#[cfg(test)]
mod yzoom_tests;

#[cfg(test)]
mod tests {
    use super::*;

    /// O-30 (ANgazu's HFDVL video): SA draws the bars of the symbol spectrum alternately violet
    /// (odd bins) and cyan (even bins), so the end section's comb on bins 9, 11 … 81 is all
    /// violet; the selected bin (red) and pilots (yellow) stay distinct from both.
    #[test]
    fn bar_colours_alternate_by_bin_parity() {
        for b in (9..=81).step_by(2) {
            assert_eq!(bin_bar_colour(b, None, false), BAR_ODD, "bin {b}");
            assert_eq!(
                bin_bar_colour(b + 1, None, false),
                BAR_EVEN,
                "bin {}",
                b + 1
            );
        }
        // Negative bins (complex records) keep the alternation across 0.
        assert_eq!(bin_bar_colour(-1, None, false), BAR_ODD);
        assert_eq!(bin_bar_colour(-2, None, false), BAR_EVEN);
        assert_eq!(bin_bar_colour(0, None, false), BAR_EVEN);
        // Selected beats pilot beats parity, on either parity.
        for b in [80, 81] {
            assert_eq!(bin_bar_colour(b, Some(b), true), RED);
            assert_eq!(bin_bar_colour(b, Some(b + 2), true), YELLOW);
            assert_ne!(bin_bar_colour(b, Some(b + 2), false), RED);
        }
        let dist = |a: Color32, b: Color32| {
            let d = |x: u8, y: u8| (i32::from(x) - i32::from(y)).abs();
            d(a.r(), b.r()) + d(a.g(), b.g()) + d(a.b(), b.b())
        };
        for c in [BAR_ODD, BAR_EVEN] {
            assert!(dist(c, RED) > 150 && dist(c, YELLOW) > 150, "{c:?}");
        }
        assert!(dist(BAR_ODD, BAR_EVEN) > 150);
    }

    /// GitHub #34 review: on a symbol shown on its own grid the red label of the selected bin
    /// gives the bin's frequency on that grid (as `sa ofdm channels --symbol`).
    #[test]
    fn sel_bin_label_on_own_grid() {
        let mut p = sa_gen::OfdmParams::test2().with_duration(2.0);
        p.modulation = sa_gen::OfdmModulation::Qpsk;
        let x = sa_gen::ofdm(&p);
        let s = sa_core::Signal::new(x, p.sample_rate, "t");
        let pr = ofdm::prepare(&s, &sa_core::Selection::default(), &sa_dsp::no_progress).unwrap();
        let mut c = ChannelParams::new(p.lu, p.lg, p.ls() as f64, p.lg as f64);
        c.offset_hz = 10.0;
        let a = ofdm::analyze_channels(&pr.z, pr.sr, pr.real, &c, &sa_dsp::no_progress).unwrap();
        let b = a.channel_bins[0];
        let chan = sel_bin_label(&a, b, None, SpecScale::Db, 10.0);
        let own = sel_bin_label(&a, b, None, SpecScale::Db, 10.0 - 16.0);
        assert!(
            chan.contains(&fmt_hz(b as f64 * a.shift + 10.0, HZ_DEC)),
            "{chan}"
        );
        assert!(
            own.contains(&fmt_hz(b as f64 * a.shift - 6.0, HZ_DEC)),
            "{own}"
        );
    }

    /// GitHub #34: the note of a symbol shown on its own grid gives the shift and its distance
    /// from the channel grid.
    #[test]
    fn own_grid_note() {
        let g = SymbolGrid {
            offset_hz: 0.89,
            delta_hz: -16.3633,
            coherence: 0.95,
            timing_shift: -51.0,
        };
        assert_eq!(
            own_grid_text(&g),
            "own grid: shift 0.89 Hz, -16.36 Hz off the channels"
        );
    }

    /// U-11: ←/→ step through the channels (gaps skipped), clamped at both ends; Home/End
    /// give the extremes; a selection off the channels steps to the nearest one.
    #[test]
    fn channel_selection_clamps() {
        let bins = [-12, -11, -10, -5, 3, 4];
        let s = |cur, st| step_channel(&bins, cur, st);
        assert_eq!(s(Some(-11), ChanStep::Next), Some(-10));
        assert_eq!(s(Some(-10), ChanStep::Next), Some(-5), "gap skipped");
        assert_eq!(s(Some(-5), ChanStep::Prev), Some(-10));
        assert_eq!(s(Some(4), ChanStep::Next), Some(4), "clamped at the top");
        assert_eq!(
            s(Some(-12), ChanStep::Prev),
            Some(-12),
            "clamped at the bottom"
        );
        assert_eq!(s(Some(3), ChanStep::First), Some(-12));
        assert_eq!(s(Some(-11), ChanStep::Last), Some(4));
        // Not a channel: the nearest one in the direction of the key.
        assert_eq!(s(Some(0), ChanStep::Next), Some(3));
        assert_eq!(s(Some(0), ChanStep::Prev), Some(-5));
        assert_eq!(s(Some(100), ChanStep::Next), Some(4));
        assert_eq!(s(Some(-100), ChanStep::Prev), Some(-12));
        assert_eq!(s(None, ChanStep::Next), Some(-12));
        assert_eq!(s(None, ChanStep::Prev), Some(4));
        assert_eq!(step_channel(&[], Some(1), ChanStep::Next), None);
    }

    /// U-11: the selected channel scrolls into view; the span is kept, the view stays inside
    /// the axis.
    #[test]
    fn keep_visible_scrolls_minimally() {
        let full = (-20.5, 20.5);
        // Inside: unchanged.
        assert_eq!(keep_visible((-5.5, 4.5), full, 0), (-5.5, 4.5));
        // Right of the view: the view ends just after it.
        assert_eq!(keep_visible((-5.5, 4.5), full, 7), (-2.5, 7.5));
        // Left of the view: it starts just before it.
        assert_eq!(keep_visible((-5.5, 4.5), full, -9), (-9.5, 0.5));
        // Near the end of the axis: clamped, span kept.
        assert_eq!(keep_visible((0.5, 10.5), full, 20), (10.5, 20.5));
        assert_eq!(keep_visible((0.5, 10.5), full, -20), (-20.5, -10.5));
    }

    /// U-11: the bin numbers are shown only when no two overlap.
    #[test]
    fn labels_fit_without_overlap() {
        assert!(labels_fit(&[], &[], LABEL_GAP));
        assert!(labels_fit(&[10.0], &[30.0], LABEL_GAP));
        // Centres 20 apart, labels 12 wide: 12 + 4 ≤ 20.
        assert!(labels_fit(&[0.0, 20.0, 40.0], &[12.0, 12.0, 12.0], 4.0));
        // A wider label between them collides.
        assert!(!labels_fit(&[0.0, 20.0, 40.0], &[12.0, 30.0, 12.0], 4.0));
        // Exactly touching with the gap still fits.
        assert!(labels_fit(&[0.0, 16.0], &[12.0, 12.0], 4.0));
        assert!(!labels_fit(&[0.0, 15.9], &[12.0, 12.0], 4.0));
    }

    /// U-11: zoom around the pointer and pan never leave the axis nor go below
    /// [`MIN_CHAN_SPAN`]; the matrix shows the part of the view that has rows.
    #[test]
    fn channel_zoom_clamps() {
        let full = (-20.5, 20.5);
        let zoom = |f: f64| Wheel {
            zoom_x: f,
            ..Wheel::default()
        };
        let pan = |p: f32| Wheel {
            pan: p,
            ..Wheel::default()
        };
        // ×4 around the centre: 41 → 10.25 bins, centred.
        let v = chan_nav(full, full, &zoom(4.0), 0.5, 400.0);
        assert!((v.1 - v.0 - 10.25).abs() < 1e-9 && (v.0 + v.1).abs() < 1e-9);
        // Huge zoom: the minimum span, around the anchor's bin.
        let v = chan_nav(full, full, &zoom(1e6), 0.75, 400.0);
        assert!((v.1 - v.0 - MIN_CHAN_SPAN).abs() < 1e-9);
        // The anchor at 3/4 of the axis: bin coordinate 10.25 stays at 3/4 of the view.
        assert!((v.0 + 0.75 * (v.1 - v.0) - 10.25).abs() < 1e-9, "{v:?}");
        // Zoom out past the axis: all channels.
        assert_eq!(chan_nav((-5.0, 5.0), full, &zoom(0.01), 0.1, 400.0), full);
        // Pans clamp at both ends with the span kept.
        assert_eq!(
            chan_nav((-5.5, 4.5), full, &pan(-1e5), 0.5, 400.0),
            (10.5, 20.5)
        );
        assert_eq!(
            chan_nav((-5.5, 4.5), full, &pan(1e5), 0.5, 400.0),
            (-20.5, -10.5)
        );
        // 40 points of a 400-point view of 10 bins: 1 bin.
        let v = chan_nav((-5.5, 4.5), full, &pan(-40.0), 0.5, 400.0);
        assert!((v.0 + 4.5).abs() < 1e-9 && (v.1 - 5.5).abs() < 1e-9);
        // An axis narrower than the minimum span: the whole axis.
        let tiny = (-1.5, 1.5);
        assert_eq!(chan_nav(tiny, tiny, &zoom(8.0), 0.5, 400.0), tiny);
        // The matrix part of a view (rows of bins −16…15).
        assert_eq!(matrix_view(full, -16, 32), Some((-16.5, 15.5)));
        assert_eq!(matrix_view((0.5, 10.5), -16, 32), Some((0.5, 10.5)));
        assert_eq!(matrix_view((-20.5, -16.5), -16, 32), None);
    }

    /// U-11: a gesture over the matrix acts on its rows: the row under the pointer stays put
    /// although the spectrum's full view has margin bins without rows.
    #[test]
    fn matrix_zoom_keeps_the_row_under_the_pointer() {
        let full = (-20.5, 20.5);
        let mfull = (-16.5, 15.5);
        let zoom = |f: f64| Wheel {
            zoom_x: f,
            ..Wheel::default()
        };
        // ×2 at the bottom row's centre (fraction 0.5/32 from the bottom).
        let a = 0.5 / 32.0;
        let v = matrix_nav(mfull, full, mfull, &zoom(2.0), a, 320.0).expect("zoomed");
        assert!((v.1 - v.0 - 16.0).abs() < 1e-9);
        assert!(((-16.0 - v.0) / (v.1 - v.0) - a).abs() < 1e-9, "{v:?}");
        // Zooming out to all rows: all channels (the margins too).
        assert_eq!(matrix_nav(v, full, mfull, &zoom(0.1), 0.5, 320.0), None);
        // A pan of the full view changes nothing.
        let pan = Wheel {
            pan: 50.0,
            ..Wheel::default()
        };
        assert_eq!(matrix_nav(mfull, full, mfull, &pan, 0.5, 320.0), None);
        // A pan of a zoomed view stays inside the rows.
        let v = matrix_nav((-0.5, 7.5), full, mfull, &pan, 0.5, 320.0).unwrap();
        assert!(
            (v.0 + 1.75).abs() < 1e-9 && (v.1 - 6.25).abs() < 1e-9,
            "{v:?}"
        );
        let far = Wheel {
            pan: 1e6,
            ..Wheel::default()
        };
        assert_eq!(
            matrix_nav((-0.5, 7.5), full, mfull, &far, 0.5, 320.0),
            Some((-16.5, -8.5))
        );
    }

    /// U-10: zooming the triangle map keeps the sample under the pointer, also on the first
    /// zoom from the fitted view (which starts at sample 0, not at the apex centring).
    #[test]
    fn triangle_zoom_keeps_the_pointer_sample() {
        let (nv, width, apex) = (1000usize, 500.0f32, 700.0);
        // Fitted: 2 samples/px from sample 0; the pointer at point 100 = sample 200.
        let pan = tri_pan_for_zoom(0.0, 2.0, 0.5, 100.0, apex, width, nv);
        let v0 = apex - f64::from(width * 0.5) / 2.0 + pan;
        let under = (v0 + 100.0 * 0.5).rem_euclid(nv as f64);
        assert!((under - 200.0).abs() < 1e-9, "{under}");
        // Zoomed already (v0 = 300): zoom in again at point 40.
        let pan = tri_pan_for_zoom(300.0, 0.5, 0.25, 40.0, apex, width, nv);
        let v0 = apex - f64::from(width * 0.25) / 2.0 + pan;
        assert!(((v0 + 40.0 * 0.25).rem_euclid(nv as f64) - 320.0).abs() < 1e-9);
    }

    #[test]
    fn assumed_banner_reads_rotation_assumed() {
        let mut p = sa_gen::OfdmParams::mil39(8000.0).with_duration(8.0);
        p.sample_rate = p.fd;
        let s = Signal::new(sa_gen::ofdm(&p), p.fd, "m");
        let pr = ofdm::prepare(&s, &Selection::default(), &sa_dsp::no_progress).unwrap();
        let mut q = OfdmAdpParams::new(128, 34);
        q.band = pr.band;
        q.assumed_k = Some((17, 64));
        let mut r = ofdm::ofdm_adp(&pr.z, pr.sr, pr.real, &q, &sa_dsp::no_progress).unwrap();
        assert_eq!(r.assumed_k, Some((17, 64)));
        r.rotation_assumed = false;
        let t = assumed_banner_text(&r).unwrap();
        assert!(
            t.starts_with("Offset assumes K = 17/64 (unverified). Unconditional CP: "),
            "{t}"
        );
        r.rotation_assumed = true;
        let t = assumed_banner_text(&r).unwrap();
        assert!(
            t.starts_with("Offset and rotation assume K = 17/64 (unverified)."),
            "{t}"
        );
        r.assumed_k = None;
        assert!(assumed_banner_text(&r).is_none());
        r.assumed_no_gain = Some("assuming K = 21/79 adds no precision at this SNR (x)".into());
        assert_eq!(
            assumed_banner_text(&r).unwrap(),
            "Assuming K = 21/79 adds no precision at this SNR (x)."
        );
    }

    #[test]
    fn assumed_k_texts_read_rotation_assumed() {
        assert_eq!(modulation_text("QPSK/DQPSK", None), "QPSK/DQPSK");
        assert_eq!(
            modulation_text("π/4-DQPSK", Some((17, 64))),
            "π/4-DQPSK (assuming K = 17/64)"
        );
        assert_eq!(
            br_text(43.298284, 1e-17),
            "43.298284 Bd  (exact: LS snapped)"
        );
        assert_eq!(br_text(43.298284, 2e-5), "43.298284 Bd  (± 2.0e-5)");
        assert_eq!(br_text(43.0, f64::NAN), "43.000000 Bd  (± n/a)");
    }

    fn wait(w: &mut OfdmWin) {
        // Generous: a loaded CI runner may take much longer than a desktop.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(120);
        while std::time::Instant::now() < deadline {
            if w.is_settled() {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        panic!("OFDM window did not settle");
    }

    /// The chain Find CT → ADP → channels runs in jobs; results replace caches by generation.
    #[test]
    fn auto_chain_and_caches() {
        let p = sa_gen::OfdmParams::test2().with_duration(4.0);
        let s = Signal::new(sa_gen::ofdm(&p), 6400.0, "t2");
        let mut w = OfdmWin::new(1, DocId(1), "t2", s, Selection::default());
        w.set_auto(Auto::Channels);
        wait(&mut w);
        let c = w.cand.expect("candidate");
        assert_eq!((c.lu, c.lg), (80, 16));
        let a = w.adp.clone().expect("adp");
        assert_eq!(a.channels, 30);
        let ch = w.ch.clone().expect("channels");
        assert_eq!(ch.channel_bins.len(), 30);
        let g = w.ch_gen;
        // A failed channel run clears the result and bumps the generation (and the channel
        // zoom, U-11).
        w.ch_view = Some((10.0, 20.0));
        w.clear_channels();
        assert!(w.ch.is_none() && w.ch_gen == g + 1 && w.ch_view.is_none());
        // Triangle cache is keyed by its inputs (computed in a job).
        let tri = |w: &mut OfdmWin| {
            for _ in 0..60_000 {
                if let Some(t) = w.triangle()
                    && w.tri_cache.as_ref().map(|c| c.0) == w.tri_key()
                {
                    return t.0;
                }
                w.poll();
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            panic!("no triangle");
        };
        let t1 = tri(&mut w);
        w.set_tri_start(w.tri_start + 96);
        let t2 = tri(&mut w);
        assert!(
            (t1.apex - t2.apex).abs() < 1.0,
            "stepping by a symbol keeps the apex"
        );
        assert!(w.tri_cache.as_ref().unwrap().0.4 == w.tri_start);
        // Calculator K from the ADP result: K = 1/5 at Fd 6400.
        w.run_k_list();
        let l = w.k_list.as_ref().unwrap();
        assert!(l.entries.iter().take(3).any(|e| e.lu == 80 && e.lg == 16));
    }

    /// Review A: stepping by a non-multiple of LS keeps the LU marker on the same absolute
    /// sample and the channel parameters from the triangle (no ADP) point at the true symbol
    /// boundaries: the π/4-DQPSK relative constellation has 4 points.
    #[test]
    fn stepping_by_counts_keeps_the_timing() {
        let p = sa_gen::OfdmParams::test2().with_duration(4.0);
        let s = Signal::new(sa_gen::ofdm(&p), 6400.0, "t2");
        let mut w = OfdmWin::new(1, DocId(1), "t2", s, Selection::default());
        w.set_auto(Auto::FindCt);
        wait(&mut w);
        let c = w.cand.expect("candidate");
        assert_eq!((c.lu, c.lg, c.ls), (80, 16, 96));
        // Useful parts start at 16 + k·96; the marker is LG/4 = 4 samples before.
        let abs_marker = |w: &OfdmWin| w.tri_start as f64 + w.marker.unwrap();
        let m0 = abs_marker(&w).rem_euclid(96.0);
        assert!((m0 - 12.0).abs() <= 1.0, "marker {m0}");
        for step in [37usize, 37 + 5, 250] {
            w.set_tri_start(w.tri_start + step);
            assert!(
                (abs_marker(&w).rem_euclid(96.0) - m0).abs() < 1e-9,
                "marker moved with start"
            );
            wait(&mut w);
            let _ = w.triangle();
            wait(&mut w);
            let t = w.triangle().expect("triangle").0;
            assert!(
                ((w.tri_start as f64 + t.apex).rem_euclid(96.0) - 16.0).abs() <= 1.0,
                "apex at start {}: {}",
                w.tri_start,
                t.apex
            );
            let cp = w.channel_params_from_candidate().unwrap();
            assert!(((cp.timing.rem_euclid(96.0)) - 16.0).abs() <= 1.0, "{cp:?}");
            assert!((cp.backoff - 4.0).abs() <= 1.0, "{cp:?}");
            w.chp = Some(cp);
            w.start_channels();
            wait(&mut w);
            let ch = w.ch.clone().expect("channels");
            assert_eq!(ch.channel_bins.len(), 30);
            let rel = ch.constellation(15, true, 1, 0, None);
            assert_eq!(
                ofdm::channels::angle_clusters(&rel),
                4,
                "start {}",
                w.tri_start
            );
        }
    }

    /// Review C: a cancelled / empty Find CT ends the automatic chain (the window settles).
    #[test]
    fn cancelled_or_empty_chain_settles() {
        let s = Signal::new(vec![0.0f32; 16_000].into(), 8000.0, "silence");
        let mut w = OfdmWin::new(1, DocId(1), "s", s, Selection::default());
        w.set_auto(Auto::Channels);
        wait(&mut w);
        assert!(w.cand.is_none() && w.auto == Auto::None);
        let p = sa_gen::OfdmParams::test2().with_duration(4.0);
        let s = Signal::new(sa_gen::ofdm(&p), 6400.0, "t2");
        let mut w = OfdmWin::new(1, DocId(1), "t2", s, Selection::default());
        wait(&mut w);
        w.set_auto(Auto::Adp);
        if let Some(j) = &w.ct_job {
            j.cancel();
        }
        wait(&mut w);
        assert!(w.auto == Auto::None || w.adp.is_some());
    }

    /// Review N: an ADP result for a candidate that is no longer selected is ignored.
    #[test]
    fn stale_adp_is_ignored() {
        let p = sa_gen::OfdmParams::test2().with_duration(4.0);
        let s = Signal::new(sa_gen::ofdm(&p), 6400.0, "t2");
        let mut w = OfdmWin::new(1, DocId(1), "t2", s, Selection::default());
        w.set_auto(Auto::FindCt);
        wait(&mut w);
        let c = w.cand.unwrap();
        w.start_adp();
        let mut other = c;
        other.lu += 1;
        other.ls += 1;
        w.select(other);
        wait(&mut w);
        assert!(w.adp.is_none(), "stale ADP result applied");
        w.select(c);
        w.start_adp();
        wait(&mut w);
        assert!(w.adp_current().is_some());
    }

    /// An ADP result computed before a new Find CT on another fragment is stale, although the
    /// new search finds the same (LU, LS): it is neither applied nor shown.
    #[test]
    fn adp_of_an_earlier_find_ct_is_ignored() {
        let p = sa_gen::OfdmParams::test2().with_duration(4.0);
        let s = Signal::new(sa_gen::ofdm(&p), 6400.0, "t2");
        let mut w = OfdmWin::new(1, DocId(1), "t2", s, Selection::default());
        w.set_auto(Auto::FindCt);
        wait(&mut w);
        let c = w.cand.expect("candidate");
        w.start_adp();
        // Hold the job back until the new search is done (as a slow ADP would).
        let held = w.adp_job.take().expect("ADP job");
        while !held.is_finished() {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        // New fragment (the second half), Find CT again.
        let mut st = w.session_state();
        st.sel.time = Some((12_800, 25_600));
        w.restore_session(&st);
        wait(&mut w);
        w.start_find_ct();
        wait(&mut w);
        let c2 = w.cand.expect("candidate of the second search");
        assert_eq!((c2.lu, c2.ls), (c.lu, c.ls), "same LU / LS");
        let chp = w.chp;
        // The old result arrives now.
        w.adp_job = Some(held);
        w.poll();
        assert!(w.adp_job.is_none(), "delivered");
        assert!(w.adp.is_none(), "stale ADP result applied");
        assert!(w.adp_current().is_none());
        assert_eq!(w.chp, chp, "channel parameters untouched");
        assert_eq!(w.status.as_deref(), Some("Stale ADP result ignored"));
        // ADP on the new search is applied (its channel parameters too).
        w.start_adp();
        wait(&mut w);
        assert!(w.adp_current().is_some());
        let from_adp = w.chp.expect("channel parameters from ADP");
        // A channel run (sets the phase origin) keeps them ADP's.
        w.start_channels();
        wait(&mut w);
        assert!(w.chp.is_some());
        // A shown result is dropped by the next Find CT (same LU / LS), and the channel
        // parameters it set with it: Channels rebuilds them from the new candidate.
        w.start_find_ct();
        wait(&mut w);
        assert_eq!(w.cand.map(|c| (c.lu, c.ls)), Some((c.lu, c.ls)));
        assert!(w.adp.is_none() && w.adp_current().is_none());
        assert_eq!(w.chp, None, "stale ADP parameters kept: {from_adp:?}");
        // Parameters edited after the ADP are the user's: kept when the ADP is dropped.
        w.start_adp();
        wait(&mut w);
        let mut edited = w.chp.expect("channel parameters from ADP");
        edited.offset_hz += 0.5;
        w.chp = Some(edited);
        w.start_find_ct();
        wait(&mut w);
        assert!(w.adp.is_none());
        assert_eq!(w.chp, Some(edited));
    }

    /// Prefill from `SignalParams.ofdm`.
    #[test]
    fn prefill_from_document_params() {
        let p = sa_gen::OfdmParams::test2().with_duration(3.0);
        let s = Signal::new(sa_gen::ofdm(&p), 6400.0, "t2");
        let mut w = OfdmWin::new(1, DocId(1), "t2", s, Selection::default());
        w.prefill(sa_core::OfdmInfo {
            lu: 80,
            lg: 16,
            sr: 6400.0,
            channels: None,
            offset_hz: None,
        });
        wait(&mut w);
        let c = w.cand.expect("prefilled candidate");
        assert_eq!((c.lu, c.lg, c.ls), (80, 16, 96));
        let _ = w.triangle();
        wait(&mut w);
        let m = w.marker.unwrap();
        assert!((m - 12.0).abs() <= 1.0, "marker from the triangle: {m}");
    }

    #[test]
    fn phase_colors_cycle() {
        assert_eq!(phase_color(0.0), phase_color(std::f32::consts::TAU));
        assert_ne!(phase_color(0.0), phase_color(std::f32::consts::PI));
    }

    /// fix5: at SR ≠ Fd (WinDRM-like at 8000 Hz, LS 213.36) with 600 symbols and Find CT only
    /// (no ADP yet), the window finds the true LU and judges the stability at the exact LS
    /// (stable; at the integer LS the 1200-symbol test drifted by hundreds of samples), as
    /// the CLI does.
    #[test]
    fn find_ct_600_symbols_and_exact_ls_stability_at_sr_ne_fd() {
        let mut p = sa_gen::OfdmParams::windrm(8000.0).with_duration(18.0);
        p.seed = 3;
        let s = Signal::new(sa_gen::add_awgn(&sa_gen::ofdm(&p), 20.0, 4), 8000.0, "drm");
        let ls_t = p.ls() as f64 * 8000.0 / p.fd;
        let lu_t = p.lu as f64 * 8000.0 / p.fd;
        let mut w = OfdmWin::new(1, DocId(1), "drm", s, Selection::default());
        w.apply_kv("symbols", "600");
        w.set_auto(Auto::FindCt);
        wait(&mut w);
        let c = w.cand.expect("candidate");
        assert!((c.lu as f64 - lu_t).abs() < 1.0, "{c:?}");
        assert!((c.ls_frac - ls_t).abs() < 0.02, "{c:?} vs {ls_t}");
        assert!(w.adp.is_none());
        let _ = w.triangle();
        wait(&mut w);
        let (t, st) = w.triangle().expect("triangle");
        assert!((t.ls - ls_t).abs() < 0.02, "map LS {}", t.ls);
        let st = st.expect("stability");
        assert!((st.ls - ls_t).abs() < 0.01, "{st:?}");
        assert!(st.stable, "{st:?}");
    }

    /// U-14: the FFT spectrum (a click selects the bin under it) and the matrix (a click
    /// selects a cell) show the pointing hand; outside them the cursor is not set.
    #[test]
    fn channels_tab_cursor_is_a_pointing_hand() {
        use crate::ui_kit::harness::Harness;
        let p = sa_gen::OfdmParams::test2().with_duration(4.0);
        let s = Signal::new(sa_gen::ofdm(&p), 6400.0, "t2");
        let mut w = OfdmWin::new(1, DocId(1), "t2", s, Selection::default());
        w.set_auto(Auto::Channels);
        wait(&mut w);
        assert!(w.ch.is_some(), "channels");
        w.tab = Tab::Channels;
        let mut h = Harness::new();
        let mut f = |ui: &mut egui::Ui| {
            let _ = w.ui(ui);
        };
        for _ in 0..3 {
            h.frame(Vec::new(), &mut f);
        }
        drop(f);
        let ChRects {
            plot: spec,
            scale,
            matrix,
            ..
        } = w.ch_rects;
        assert!(
            spec.is_positive() && matrix.is_positive(),
            "{spec:?} {matrix:?}"
        );
        let mut f = |ui: &mut egui::Ui| {
            let _ = w.ui(ui);
        };
        for (p, want) in [
            (spec.center(), egui::CursorIcon::PointingHand),
            (scale.center(), egui::CursorIcon::PointingHand),
            (matrix.center(), egui::CursorIcon::PointingHand),
            (Harness::nowhere(), egui::CursorIcon::Default),
        ] {
            h.frame(vec![egui::Event::PointerMoved(p)], &mut f);
            h.frame(Vec::new(), &mut f);
            assert_eq!(h.cursor, want, "at {p:?}");
        }
    }
}
