//! PhasePlane window (P-1, P-2, P-10…P-25) with the ISD corrector (P-30…P-35), laid out as
//! SA's fixed-size module (spec §5.1–5.3, shots item11_7/8/9, item139_1, item275_3).
//!
//! **Upper half — ISD corrector.** Left: the graph with the horizontal scroll bar (TIME: it
//! moves the analysed window of `Blocks × 512` samples through the record, P-37) and the
//! vertical one (scale). Frequency zoom / pan are the usual plot gestures (U-10; the ✕ button
//! is the full view). By default it is the **live graph** (P-36, GitHub #25,
//! [`sa_analysis::isd_view`]), re-computed in a background job as soon as `Mode`, `N`,
//! `Blocks`, the time bar or (X^N) the carrier change: in AM mode the spectrum of the envelope
//! (a click on a line sets BR: green cursor, P-38), in X^N mode the spectrum of x^N mixed down
//! by the carrier, drawn around a fixed red centre cursor at `N·Carrier` with blue cursors at
//! ±BR (a click on a line sets `Carrier = f / N` and the line moves under the centre, P-39).
//! After `Auto` it shows the X^N (or envelope) spectrum of the corrected signal until one of
//! those controls changes; its context menu also offers the spectrum of the signal (a click on
//! a peak sets the carrier). With `Angles` on, the histogram of the angles (top: positive, bottom:
//! negative, 180° … 0° from left to right; a left click on a peak adds a numbered record to
//! the output window, max 10, a right click clears them). Middle: `Mode` (AM / X^N), `N`,
//! `(B)`, `Corr-OFF/ON`, `SaveAs` │ `Blocks` 10…50, `Auto` (one correction step), `Break`,
//! `Reset`, `More ▾` (taps, run to convergence, combined AM + X^N, corrected training
//! symbols before/after). Right: the output window (bit stream, angle records, corrector
//! figures).
//!
//! **Lower half — phase viewer.** The constellation (density heatmap P-25, transitions,
//! trajectory or eye diagram P-24 from its popup) with the image-scale scroll bar; the group
//! `Carrier` / `BR` (copied from the global Sc / Br when the window opens, spec §3.3; Enter
//! commits; while a `Start` run goes they follow the demodulator's carrier PLL and clock loop,
//! see below) / `n-Ary` (1…32, plus the QAM / π/4-DQPSK constellations) / `Synch BR` /
//! `NonStop` / `RRC filter` + α / `Equalizer` with `Taps` and `μ` (P-46, [`eq_ui`]) │ `PLL`
//! Slow / Medium / Quick / Hard with `Range, Hz` (the carrier range, #27), `AutoReset`,
//! `Transitions`, `Life`, `Diff` 0–3, `More ▾` (AFC, offset mode); then S/N with `Offset mode
//! detected`, `Angles`, `Vectors of dem`, `Output Dem as` + format, the sliders `Trimming` /
//! `Delay` (clock phase) / `Points...` / `Contrast` / `Speed` (P-40), progress with the position of
//! the run (P-41) and, for an equalized result, the equalizer's mode, MER before → after and
//! its tap plot (P-47); buttons `Start` (`Break` while running), `Pause` / `Resume` (P-41),
//! `Clear`, `Mark segment` (P-42), `Run segment` (P-43), `LoadFile`. Under it the quality
//! strip (P-44) with `Quality`, `Best` and `Whole` ([`run_ctl`]). Status bar: `F = …`, Br,
//! MER / EVM / lock lamps (P-20), file name.
//!
//! Our flow opens the window on the V × H selection directly in the phase-plane mode (SA
//! opens it as a spectrum viewer and switches on `LoadFile`): the signal spectrum lives in the
//! upper graph instead. Demodulation, spectra and every ISD step run as background jobs.
//!
//! **Tracked Carrier / BR.** In SA the `Carrier` and `BR` fields of a running PhasePlane show
//! the demodulator's generators: the carrier PLL (with the AFC) and, with `Synch BR`, the
//! clock loop pull them from the entered values to the signal's, and the last values stay in
//! the fields, so the next `Start` starts from them (user report against SA 6.2.6.7; the help
//! only says that `AutoReset` returns "internal generators and PLL loops into initial
//! states" at the end of the file in `NonStop`). Here, from `Start` until the run ends: while
//! the job runs the fields show its streamed snapshots ([`LiveTrack`]); during the `Life`
//! playback they show the record [`DemodResult::tracked_at`] at the playback position (so
//! they move with the constellation, also in `NonStop`); when the run ends (end of the
//! playback, `Break`, or at once with `Life` off) the shown values become the parameters
//! without a new demodulation. The next `Start` then re-demodulates from them. Demodulations
//! that are not a `Start` run (window opening, parameter edits) leave the fields alone. While
//! a run goes the two fields are read-only (`Break` to edit). The ISD corrector keeps the
//! Carrier / BR it was set up with when a run takes over tracked values (SA continues the
//! corrector with `Auto` after `Start`, help item29); `Reset` starts it from the fields.

use std::sync::{Arc, Mutex};

use eframe::egui::{self, Color32, Pos2, Rect, RichText, Sense, Stroke, Vec2};
use egui_plot::{Line, Plot, PlotPoints};
use sa_analysis::isd::{IsdParams, IsdSession};
use sa_analysis::isd_view::{IsdViewParams, IsdViewSpectrum, ViewMode};
use sa_analysis::phaseplane::{
    self, BitFormat, ConstellationKind, DemodParams, DemodResult, OffsetMode, PllSpeed, TRAJ_PTS,
    TrackPoint,
};
use sa_analysis::pp_quality::{QualityCurve, QualityParams};
use sa_core::{Complex32, DocId, Selection, SignalParams};
use sa_dsp::spectrum::PowerSpectrum;

use crate::info_overlay::{DEFAULT_BR, Shared};
use crate::loader::{IsdTask, IsdView};
use crate::plot_util::{HZ_DEC, HZ_DEC_FINE, fmt_freq, fmt_freq_signed};
use crate::point_style::{ConstStyle, PointStyle};
use crate::ui_kit;

/// Latest running carrier / BR snapshot of a demodulation job (written by the job, read by
/// the window once per frame). Every job gets its own, so a cancelled job cannot overwrite
/// the snapshot of the next one.
pub type LiveTrack = Arc<Mutex<Option<TrackPoint>>>;

/// What the window asks the app to do.
#[derive(Debug, Clone, PartialEq)]
pub enum PpAction {
    /// Demodulate with the current parameters.
    Demod,
    /// Compute the high-resolution spectrum.
    Spectrum,
    /// Compute the live upper graph (P-36…P-39).
    Preview(IsdViewParams),
    /// Run an ISD task.
    Isd(IsdTask),
    /// Stop the running ISD job.
    IsdStop,
    /// Save the ISD result as a new document.
    IsdSave,
    /// Open the Harmonics window on the same selection.
    Harmonics,
    /// Load another document into this window (P-23).
    LoadDoc(DocId),
    /// Cancel the running demodulation (`Break`).
    CancelDemod,
    /// Save the bit stream to a file (E-3).
    SaveBits,
    /// Open the bit stream in the bit viewer (D-30).
    BitViewer(Vec<u8>, String),
    /// Set the document's V markers to these samples `[start, end)` (P-42, P-44; an Undo
    /// step like any marker change).
    SetMarkers(usize, usize),
    /// Compute the quality curve (P-44).
    Quality(QualityParams),
}

/// What the upper graph shows (P-1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum PpMode {
    /// The high-resolution spectrum of the signal.
    Spectrum,
    /// The corrector's X^N spectrum once there is one (else the signal spectrum).
    Plane,
}

/// What the phase plane shows (P-15, P-17, P-24).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Display {
    /// Points (density heatmap).
    Points,
    /// Line segments between consecutive symbols.
    Transitions,
    /// Oversampled path between the symbols.
    Trajectory,
    /// Angles on the unit circle (the histogram is in the upper graph).
    Angles,
    /// Eye diagram of I and Q.
    Eye,
}

impl Display {
    const ALL: [Display; 5] = [
        Display::Points,
        Display::Transitions,
        Display::Trajectory,
        Display::Angles,
        Display::Eye,
    ];

    fn name(self) -> &'static str {
        match self {
            Display::Points => "Points",
            Display::Transitions => "Transitions",
            Display::Trajectory => "Trajectory",
            Display::Angles => "Angles",
            Display::Eye => "Eye",
        }
    }

    /// Parse a name (screenshot mode).
    pub fn parse(s: &str) -> Option<Display> {
        Display::ALL
            .into_iter()
            .find(|d| d.name().eq_ignore_ascii_case(s.trim()))
    }
}

/// ISD panel state.
#[derive(Debug)]
pub struct IsdPanel {
    /// The constellation shows the corrector's training symbols.
    pub show: bool,
    /// Parameters of a new session.
    pub params: IsdParams,
    /// Current session (None while a job holds it).
    pub session: Option<IsdSession>,
    /// A job is running.
    pub busy: bool,
    /// Display data of the last step.
    pub view: IsdView,
    /// Last error.
    pub error: Option<String>,
    /// Show the corrected constellation (else the original).
    pub show_after: bool,
    /// Incremented with every ISD result (invalidates the cached views).
    pub generation: u64,
    /// SA's `(B)` checkbox (P-54): the ±Br sidebands are not counted as noise in the X^N
    /// graph's peak-to-noise figure. It changes nothing else (the improved, decision-directed
    /// corrector is always on).
    pub b: bool,
}

/// Session state of a PhasePlane window (E-5): the demodulator and ISD parameters and the
/// display settings; the constellation itself is recomputed (Start).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PpState {
    pub sel: Selection,
    pub params: DemodParams,
    pub mode: PpMode,
    pub display: Display,
    pub relative: bool,
    pub speed: f64,
    pub tail: usize,
    pub brightness: f32,
    pub continuous: bool,
    pub life: bool,
    pub show_bits: bool,
    pub bit_format: BitFormat,
    pub differential: bool,
    pub swap_iq: bool,
    pub vectors: bool,
    pub scale_pos: f64,
    pub then_n_ary: Option<u32>,
    pub isd_show: bool,
    pub isd_params: IsdParams,
    pub isd_show_after: bool,
    /// First sample of the live graph's window (its time bar, P-37); `None`: the start of
    /// the selection. Absent in sessions before GitHub #25.
    #[serde(default)]
    pub view_start: Option<usize>,
    /// The segment `Run segment` restricted the demodulation to (P-43); `None`: the
    /// selection. Absent in sessions before GitHub #25 stage 2.
    #[serde(default)]
    pub segment: Option<(usize, usize)>,
    /// SA's `(B)` checkbox (P-54). Absent in older sessions: on (SA's default).
    #[serde(default = "default_true")]
    pub isd_b: bool,
    /// Point style of the constellation (P-61). Absent in older sessions: Density.
    #[serde(default)]
    pub point_style: ConstStyle,
}

fn default_true() -> bool {
    true
}

/// State of one PhasePlane window.
pub struct PhasePlaneWin {
    /// Unique window id.
    pub id: u64,
    /// Document.
    pub doc: DocId,
    /// Document title.
    pub doc_title: String,
    /// Selection used (V × H of the document when opened).
    pub sel: Selection,
    /// Demodulator parameters.
    pub params: DemodParams,
    /// Demodulation hints of the document that were applied to `params` (an ISD output turns
    /// clock recovery and RRC off); LoadFile undoes them for a document without hints.
    pub hints: sa_core::DemodHints,
    /// What the upper graph shows.
    pub mode: PpMode,
    /// Display.
    pub display: Display,
    /// Relative constellation (P-16, `Diff` 1).
    pub relative: bool,
    /// Last result.
    pub result: Option<Arc<DemodResult>>,
    /// Demodulation running.
    pub computing: bool,
    /// Parameters changed since the last demodulation.
    pub dirty: bool,
    /// Request counter.
    pub request: u64,
    /// Last error.
    pub error: Option<String>,
    /// Spectrum (P-1).
    pub spectrum: Option<Arc<PowerSpectrum>>,
    /// Spectrum running.
    pub sp_computing: bool,
    /// Spectrum requested.
    pub sp_dirty: bool,
    /// Window open.
    pub open: bool,
    /// Dynamic display running (P-18).
    pub playing: bool,
    pos: f64,
    /// Playback speed, symbols per second.
    pub speed: f64,
    /// Points of the dynamic display (`Points...`, SA's "time of life").
    pub tail: usize,
    /// Brightness of the density display (`Contrast`).
    pub brightness: f32,
    erase_from: usize,
    /// `NonStop`: loop the playback (and demodulate two passes).
    pub continuous: bool,
    /// `Life`: dynamic display on `Start`.
    pub life: bool,
    /// `Output Dem as`: the bit stream goes to the output window.
    pub show_bits: bool,
    /// Bit stream format.
    pub bit_format: BitFormat,
    /// Differential decoding of the bits.
    pub differential: bool,
    /// Swap I/Q before the bit mapping (OQPSK lock state).
    pub swap_iq: bool,
    /// `Vectors of dem`: draw the decision vectors (reference points).
    pub vectors: bool,
    /// Point style of the `Points` / `Angles` constellation (P-61, its context menu; NEW,
    /// not in SA). Density is SA's look and the default.
    pub point_style: ConstStyle,
    /// Image scale of the constellation (its scroll bar).
    scale_pos: f64,
    /// Upper graph: vertical gain position (its vertical bar, [`GraphScale`]): 0 (thumb at
    /// the top) is the largest gain, [`SP_SCALE_MAX`] the smallest. Not stored by sessions.
    sp_scale: f64,
    /// Frequency view of the upper graph per source ([`Upper::slot`]); `None`: the full
    /// view. The live X^N view is relative to the centre `N·Carrier`.
    fviews: [Option<(f64, f64)>; 4],
    /// The live upper graph (P-36).
    pub preview: Option<Arc<IsdViewSpectrum>>,
    /// Its job is running.
    pub pv_computing: bool,
    /// Parameters of the last requested live graph.
    pv_req: Option<IsdViewParams>,
    /// Why the last live graph failed.
    pub pv_error: Option<String>,
    /// First sample of the live graph's window (time bar, P-37); `None`: the selection start.
    pv_start: Option<usize>,
    /// The upper graph shows the corrector's output (set by an `Auto` result, cleared by
    /// `Mode`, `N`, `Blocks` or the time bar).
    pub show_corr: bool,
    /// `Mode` / `N` / `Blocks` seen by the last frame (their change clears `show_corr`).
    pv_ctrl: Option<(bool, bool, u32, usize)>,
    /// Screen rectangle of the upper graph (last frame).
    graph_rect: Rect,
    /// Screen rectangle of the constellation plane (last frame).
    plane_rect: Rect,
    /// Angle records (`Angles`): angles in degrees, max 10.
    angle_marks: Vec<f64>,
    cache: ViewCache,
    /// ISD panel.
    pub isd: IsdPanel,
    texture: Option<egui::TextureHandle>,
    tex_key: Option<TexKey>,
    /// Incremented with every demodulation result: part of every cached view's key.
    result_gen: u64,
    /// Status message (bits saved …).
    pub status: Option<String>,
    /// Screenshot mode: change n-Ary to this after the first result (re-demodulation).
    pub then_n_ary: Option<u32>,
    /// Cursor read-out of the upper graph.
    hover: String,
    /// `hover` was written by the upper graph (cleared when the pointer leaves it).
    graph_hover: bool,
    /// Running snapshot of the current demodulation job.
    pub live: LiveTrack,
    /// A `Start` run is going: `Carrier` / `BR` show the tracked values.
    pub track_run: bool,
    /// Tracked values to take over at the end of this frame (`Break`).
    stopped_at: Option<TrackPoint>,
    /// `Start` asked for a new demodulation: the playback restarts with its result.
    restart_on_result: bool,
    /// Carrier / BR of the ISD corrector when a run's tracked values were taken over: the
    /// corrector keeps working with what it was set up with (`None`: it follows the fields).
    /// In SA the corrector is used again with `Auto` after `Start` (help item29); a user
    /// edit, a peak click or `Reset` makes it follow the fields again.
    isd_cb: Option<(f64, f64)>,
    /// ISD generation of the corrected signal the running demodulation job uses (`None`: the
    /// document itself).
    pub demod_isd: Option<u64>,
    /// ISD generation of the corrected signal [`Self::result`] was demodulated from.
    result_isd: Option<u64>,
    /// Screenshot mode: more single `Auto` steps to run after the current ISD job.
    pub isd_more_steps: usize,
    /// Screenshot mode: press `Start` once the ISD job sequence ends.
    pub start_after_isd: bool,
    /// `Auto` / `Run to convergence` was pressed (GitHub #26, P-49): the run goes on with
    /// the corrected signal when the corrector's job ends ([`Self::isd_done`]).
    pub run_after_auto: bool,
    /// Playback position the run asked for by [`Self::isd_done`] resumes at when its
    /// result arrives (`None`: from the beginning).
    resume_pos: Option<f64>,
    /// The document's Br (ADP / measured) or the session's last measured Br agrees with the
    /// BR field (for [`Self::isd_hint`]).
    pub clock_known: bool,
    /// The session's last measured Br (SA's global Br), set by the app every frame.
    pub session_br: Option<f64>,
    /// The playback of a run is paused (P-41): the position and the tracked values stay.
    pub paused: bool,
    /// `Run segment` (P-43): the demodulation runs on these samples `[start, end)` instead of
    /// the selection's V range (`None`).
    pub segment: Option<(usize, usize)>,
    /// The segment of the running demodulation job.
    pub demod_seg: Option<(usize, usize)>,
    /// The segment [`Self::result`] was demodulated on.
    result_seg: Option<(usize, usize)>,
    /// Sample rate of the document, set by the app every frame (0: unknown).
    pub sample_rate: f64,
    /// The document's V markers, set by the app every frame (`Run segment` uses them).
    pub doc_v: Option<(usize, usize)>,
    /// The quality curve (P-44).
    pub quality: Option<Arc<QualityCurve>>,
    /// Its job is running.
    pub q_computing: bool,
    /// Parameters, selection and corrector generation (`Some` under Corr-ON: the curve is of
    /// the corrected signal, P-55) of the last requested curve.
    q_req: Option<(QualityParams, Selection, Option<u64>)>,
    /// Why the last curve failed.
    pub q_error: Option<String>,
    /// Blocks `(first, current)` of a drag on the curve.
    q_drag: Option<(usize, usize)>,
    /// Screen rectangle of the quality strip (last frame).
    q_rect: Rect,
    /// Screen rectangle of the `Equalizer` box (last frame).
    eq_rect: Rect,
    /// Note under the Training row (P-59: what `From selection…` learned, or why not).
    pub eq_note: Option<(String, bool)>,
}

impl std::fmt::Debug for PhasePlaneWin {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PhasePlaneWin")
            .field("id", &self.id)
            .field("doc", &self.doc)
            .field("params", &self.params)
            .field("computing", &self.computing)
            .finish_non_exhaustive()
    }
}

/// Results derived from the demodulation for the current view, recomputed only when their
/// key changes (not every frame).
#[derive(Debug, Default)]
struct ViewCache {
    points_key: Option<(u64, usize, usize, bool, u64, bool, bool)>,
    points: Arc<[Complex32]>,
    hist_key: Option<(u64, usize, usize, bool)>,
    hist: Option<(phaseplane::AngleHistogram, Vec<f64>)>,
    bits_key: Option<(u64, BitFormat, bool, bool)>,
    bits_text: String,
}

/// Key of the heatmap texture: range, relative, brightness, angles mode, result generation,
/// ISD generation, ISD before/after, ISD view.
type TexKey = (usize, usize, bool, u32, bool, u64, u64, bool, bool);

/// Characters of the bit stream shown in the panel (Copy / Save use the whole stream).
const BITS_SHOWN: usize = 4096;
/// Points of the transitions view.
const MAX_SEGMENTS: usize = 4000;
/// Most points drawn as shapes by the non-Density point styles (P-61): the latest ones.
const MAX_POINT_SHAPES: usize = 20_000;
/// Traces of the eye diagram.
const MAX_EYE: usize = 300;
/// Heatmap resolution.
const TEX: usize = 320;
/// n-Ary of a new window when the document has none (SA's default).
pub const DEFAULT_N_ARY: u32 = 2;
/// `Points...` of a new window (SA's default).
pub const DEFAULT_POINTS: usize = 2000;
/// RRC α taken when the `RRC filter` box is switched on (SA's default; the filter is off in
/// a new window).
pub const DEFAULT_RRC_ALPHA: f64 = 0.5;
/// `Contrast` read-out per unit of brightness: the default brightness 1 reads 80, SA's
/// default value. SA's scale is not documented; brightness 1 with [`density_image`] gives
/// a look like SA's at its default (bright single points live, distinct clusters when
/// accumulated).
pub const CONTRAST_SCALE: f32 = 80.0;
/// Width of the buttons of the right-hand column (Start … LoadFile).
const BUTTON_W: f32 = 98.0;
/// Size of the window's content (SA's module is fixed-size).
pub const CONTENT: Vec2 = Vec2::new(1060.0, 664.0);
/// The document's Br (Measurement of Freq / ADP / the session's Br) is known and agrees with
/// the BR field within 1 % (the clock line is known, for the ISD hint).
pub fn clock_known(p: &SignalParams, br: f64) -> bool {
    p.baud_rate
        .is_some_and(|b| b.value > 0.0 && br > 0.0 && (b.value / br - 1.0).abs() < 0.01)
}

/// The ISD corrector's `N` list: every N from 1 to 32, as in SA 6.2.6.7's `N` combo
/// (article item101 corrects QAM-16 at the 12th degree; odd N remove PSK-3 / 5 / 7).
pub const ISD_DEGREES: std::ops::RangeInclusive<u32> = 1..=32;
/// Height of the upper half.
const UPPER_H: f32 = 290.0;
/// Constellation side.
const PLANE: f32 = 270.0;
/// Most angle records.
const MAX_MARKS: usize = 10;

const YELLOW: Color32 = Color32::from_rgb(240, 240, 40);
const GREEN: Color32 = Color32::from_rgb(60, 220, 90);
const BLUE: Color32 = Color32::from_rgb(70, 130, 255);

/// The spectrum the upper graph draws, shared with its source (no per-frame copy).
enum GraphSpec {
    Live(Arc<IsdViewSpectrum>),
    Signal(Arc<PowerSpectrum>),
    Corrector(Arc<(PowerSpectrum, [f64; 3])>),
}

impl GraphSpec {
    fn get(&self) -> &PowerSpectrum {
        match self {
            GraphSpec::Live(v) => &v.spec,
            GraphSpec::Signal(s) => s,
            GraphSpec::Corrector(c) => &c.0,
        }
    }
}

/// What the upper graph shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Upper {
    /// The live AM / X^N graph of the record (P-36).
    Live,
    /// The corrector's output after `Auto`.
    Corrector,
    /// The spectrum of the signal (context menu).
    Signal,
}

impl Upper {
    /// Index of its frequency view (the live AM and X^N views are kept apart).
    fn slot(self, xn: bool) -> usize {
        match (self, xn) {
            (Upper::Live, false) => 0,
            (Upper::Live, true) => 1,
            (Upper::Corrector, _) => 2,
            (Upper::Signal, _) => 3,
        }
    }
}
/// The upper graph's read-out at display frequency `f`: `F` and, for an X^N graph of degree
/// `n`, `F / n`.
fn graph_hover(f: f64, n: Option<u32>) -> String {
    match n {
        Some(k) => format!(
            "F = {}   F / {k} = {}",
            fmt_freq(f, HZ_DEC),
            fmt_freq(f / f64::from(k), HZ_DEC_FINE)
        ),
        None => format!("F = {}", fmt_freq(f, HZ_DEC)),
    }
}

const CYAN: Color32 = Color32::from_rgb(40, 200, 220);
const RED: Color32 = Color32::from_rgb(230, 40, 40);

impl PhasePlaneWin {
    /// Settings a session stores ([`PpState`]).
    pub fn session_state(&self) -> PpState {
        PpState {
            sel: self.sel,
            params: self.params,
            mode: self.mode,
            display: self.display,
            relative: self.relative,
            speed: self.speed,
            tail: self.tail,
            brightness: self.brightness,
            continuous: self.continuous,
            life: self.life,
            show_bits: self.show_bits,
            bit_format: self.bit_format,
            differential: self.differential,
            swap_iq: self.swap_iq,
            vectors: self.vectors,
            scale_pos: self.scale_pos,
            then_n_ary: self.then_n_ary,
            isd_show: self.isd.show,
            isd_params: self.isd.params,
            isd_show_after: self.isd.show_after,
            view_start: self.pv_start,
            segment: self.segment,
            isd_b: self.isd.b,
            point_style: self.point_style,
        }
    }

    /// Restore [`PhasePlaneWin::session_state`]; the demodulation runs again on Start.
    pub fn restore_session(&mut self, st: &PpState) {
        self.sel = st.sel;
        self.params = st.params;
        // A hand-edited or damaged session: odd taps in range, μ in (0, 1].
        let eq = &mut self.params.eq;
        eq.taps = phaseplane::EqParams::odd_taps(eq.taps);
        if !(eq.mu.is_finite() && eq.mu > 0.0) {
            eq.mu = phaseplane::equalizer::EQ_MU_DEFAULT;
        }
        eq.mu = eq.mu.min(phaseplane::equalizer::EQ_MU_MAX);
        self.mode = st.mode;
        self.display = st.display;
        self.relative = st.relative;
        if st.speed.is_finite() && st.speed > 0.0 {
            self.speed = st.speed;
        }
        self.tail = st.tail;
        if st.brightness.is_finite() {
            self.brightness = st.brightness;
        }
        self.continuous = st.continuous;
        self.life = st.life;
        self.show_bits = st.show_bits;
        self.bit_format = st.bit_format;
        self.differential = st.differential;
        self.swap_iq = st.swap_iq;
        self.vectors = st.vectors;
        self.point_style = st.point_style;
        self.point_style.size = self.point_style.size.clamp(1, 5);
        if st.scale_pos.is_finite() {
            self.scale_pos = st.scale_pos.clamp(0.0, 0.9);
        }
        self.then_n_ary = st.then_n_ary;
        self.isd.show = st.isd_show;
        self.isd.params = st.isd_params;
        // The improved corrector is always on; older sessions stored `(B)` there.
        self.isd.params.improved = true;
        self.isd.b = st.isd_b;
        self.isd.show_after = st.isd_show_after;
        self.pv_start = st.view_start;
        self.segment = st.segment.filter(|(a, b)| b > a);
        self.pv_req = None;
        self.dirty = true;
        self.sp_dirty = true;
        self.tex_dirty();
    }

    /// New window on document `doc` with selection `sel`. Carrier and BR are copied from the
    /// global Sc / Br (spec §3.3) here only; later measurements do not change the window.
    pub fn new(
        id: u64,
        doc: DocId,
        doc_title: String,
        sel: Selection,
        p: &SignalParams,
        shared: &Shared,
        carrier_guess: f64,
    ) -> PhasePlaneWin {
        let br = shared.br_at_open(p);
        let mut params = DemodParams {
            carrier: shared.sc_at_open(p).unwrap_or(carrier_guess),
            br: br.unwrap_or(DEFAULT_BR),
            // SA's defaults (GitHub #26 comparison with SA 6.2.6.7): n-Ary 2, RRC filter off
            // (α 0.5 when it is switched on), NonStop on (two passes).
            n_ary: p.n_ary.unwrap_or(DEFAULT_N_ARY),
            rrc: None,
            passes: 2,
            // SA 6.2.6.3 opens with PLL Quick (shot item275_3).
            pll: PllSpeed::Fast,
            ..DemodParams::default()
        };
        if params.n_ary > phaseplane::MAX_N_ARY {
            params.n_ary = DEFAULT_N_ARY;
        }
        PhasePlaneWin {
            id,
            doc,
            doc_title,
            sel,
            params,
            hints: sa_core::DemodHints::default(),
            mode: PpMode::Plane,
            display: Display::Points,
            relative: false,
            result: None,
            computing: false,
            dirty: br.is_some(),
            request: 0,
            error: None,
            spectrum: None,
            sp_computing: false,
            sp_dirty: true,
            open: true,
            playing: false,
            pos: 0.0,
            speed: 2000.0,
            tail: DEFAULT_POINTS,
            brightness: 1.0,
            erase_from: 0,
            continuous: true,
            life: true,
            show_bits: false,
            bit_format: BitFormat::Hex,
            differential: true,
            swap_iq: false,
            vectors: false,
            point_style: ConstStyle::default(),
            scale_pos: 0.45,
            sp_scale: SP_SCALE_DEFAULT,
            fviews: [None; 4],
            preview: None,
            pv_computing: false,
            pv_req: None,
            pv_error: None,
            pv_start: None,
            show_corr: false,
            pv_ctrl: None,
            graph_rect: Rect::NOTHING,
            plane_rect: Rect::NOTHING,
            angle_marks: Vec::new(),
            isd: IsdPanel {
                show: false,
                // SA's defaults: Mode X^N, Blocks 30 (shots item11_8, item275_3).
                params: IsdParams {
                    am: false,
                    xn: true,
                    blocks: 30,
                    ..IsdParams::default()
                },
                session: None,
                busy: false,
                view: IsdView::default(),
                error: None,
                show_after: true,
                generation: 0,
                b: true,
            },
            cache: ViewCache::default(),
            texture: None,
            tex_key: None,
            result_gen: 0,
            status: None,
            then_n_ary: None,
            hover: String::new(),
            graph_hover: false,
            live: LiveTrack::default(),
            track_run: false,
            stopped_at: None,
            restart_on_result: false,
            isd_cb: None,
            demod_isd: None,
            result_isd: None,
            isd_more_steps: 0,
            start_after_isd: false,
            run_after_auto: false,
            resume_pos: None,
            clock_known: false,
            session_br: None,
            paused: false,
            segment: None,
            demod_seg: None,
            result_seg: None,
            sample_rate: 0.0,
            doc_v: None,
            quality: None,
            q_computing: false,
            q_req: None,
            q_error: None,
            q_drag: None,
            q_rect: Rect::NOTHING,
            eq_rect: Rect::NOTHING,
            eq_note: None,
        }
    }

    /// `Corr-ON`: the corrector has made at least one step since its last Reset. Its
    /// generation (changes with every step) when on: `Start` then demodulates the corrected
    /// signal (SA help item29: after the Auto steps, set n-Ary and press Start; `Reset` turns
    /// the corrector off).
    pub fn corr_on(&self) -> Option<u64> {
        self.isd
            .session
            .as_ref()
            .is_some_and(|s| !s.history().is_empty())
            .then_some(self.isd.generation)
    }

    /// The corrector's `Reset` (P-32): corrector off (`Corr-OFF`), the upper graph back to
    /// the live graph of the record, and a new session with `params` and the fields' (possibly
    /// tracked) Carrier / BR.
    pub fn reset_corrector(&mut self, mut params: IsdParams, actions: &mut Vec<PpAction>) {
        self.isd.session = None;
        self.isd.view = IsdView::default();
        self.isd.show = false;
        self.show_corr = false;
        self.isd_cb = None;
        // A demodulation of the corrected signal still running is of no use now (tester's
        // video: the "PhasePlane, ISD corrected" job went on after Reset): cancelled, and a
        // run going restarts on the record where it was.
        if self.computing && self.demod_isd.is_some() {
            self.computing = false;
            actions.push(PpAction::CancelDemod);
        }
        if self.result_isd.is_some() || self.demod_isd.is_some() {
            self.demod_isd = None;
            self.dirty = true;
            self.params_changed_during_run();
        }
        params.improved = true;
        (params.carrier, params.br) = (self.params.carrier, self.params.br);
        actions.push(PpAction::Isd(IsdTask::New(params)));
    }

    /// Force the heatmap to be rebuilt (new ISD result).
    pub fn tex_dirty(&mut self) {
        self.tex_key = None;
    }

    /// Window title.
    pub fn title(&self) -> String {
        format!("PhasePlane: {}", crate::app::short_title(&self.doc_title))
    }

    /// `true` when nothing is pending (screenshot mode).
    pub fn is_settled(&self) -> bool {
        !self.computing
            && !self.dirty
            && !self.isd.busy
            && !self.sp_computing
            && !self.sp_dirty
            && !self.pv_computing
            && !self.q_computing
            && !self.track_run
            && self.stopped_at.is_none()
    }

    /// The tracked carrier / BR shown in the fields, while a `Start` run goes: the job's
    /// latest snapshot while it runs, else the record at the playback position (the final
    /// values after a full playback). `None`: the fields show the parameters.
    pub fn shown_tracked(&self) -> Option<TrackPoint> {
        if !self.track_run {
            return None;
        }
        if self.computing {
            return self.live.lock().ok().and_then(|g| *g);
        }
        let r = self.result.as_ref()?;
        Some(r.tracked_at(self.shown_range(r.symbols.len()).1))
    }

    /// The values in the `Carrier` / `BR` fields: tracked while a `Start` run goes, else the
    /// parameters.
    pub fn shown_carrier_br(&self) -> (f64, f64) {
        self.shown_tracked()
            .map_or((self.params.carrier, self.params.br), |t| {
                (t.carrier_hz, t.br)
            })
    }

    /// `Start`: demodulate (again if the result is not from the current Carrier / BR, e.g.
    /// after the previous run left its tracked values in them) and, with `Life`, play the
    /// symbols back; the fields follow the tracked values until the run ends.
    pub fn press_start(&mut self) {
        // With the corrector on, the plane shows the demodulation of the corrected signal
        // (not the corrector's training symbols).
        if self.corr_on().is_some() {
            self.isd.show = false;
        }
        let stale = self.computing || !self.result.as_ref().is_some_and(|r| self.is_current(r));
        if stale {
            self.dirty = true;
            self.restart_on_result = self.life;
        }
        self.track_run = true;
        self.stopped_at = None;
        self.paused = false;
        self.resume_pos = None;
        // A `Clear` before is undone: the run is shown afresh (without Life the whole result
        // is shown, and it stayed empty after Clear — tester's video, Corr-ON).
        self.erase_from = 0;
        self.tex_key = None;
        if self.life {
            self.playing = true;
            self.pos = 0.0;
        }
    }

    /// `Auto` (`steps` = 1) or `More ▾ ▸ Run to convergence` (`steps` > 1): corrector steps
    /// from the current taps (a new session with the window's parameters when there is
    /// none). When the job ends the run goes on with the corrected signal
    /// ([`Self::isd_done`], GitHub #26, P-49). A running playback keeps going on the signal
    /// shown until then.
    pub fn press_auto(&mut self, steps: usize, actions: &mut Vec<PpAction>) {
        // Carrier / Br / RRC / constellation changed since the session was made (a click on
        // the upper graph, an edit): Auto is Reset + step in one press (GitHub #26).
        if self.isd_needs_reset() {
            self.isd.session = None;
            self.isd.view = IsdView::default();
            self.isd_cb = None;
        }
        let (params, changed) = self.isd_session_params();
        let has = self.isd.session.is_some();
        if let Some(s) = self.isd.session.as_mut() {
            if changed {
                s.set_mode(params.am, params.xn, params.degree, params.improved);
            }
            s.set_taps(params.taps);
        }
        // No run to go on: the plane shows the training symbols while the step runs (as
        // before GitHub #26); a running playback stays on the plane.
        if !(self.playing || self.track_run) {
            self.isd.show = true;
        }
        self.run_after_auto = true;
        actions.push(PpAction::Isd(match (has, steps) {
            (true, 0 | 1) => IsdTask::Step,
            (false, 0 | 1) => IsdTask::NewStep(params),
            (true, n) => IsdTask::Auto(n),
            (false, n) => IsdTask::NewAuto(params, n),
        }));
    }

    /// The corrector's session was made with another carrier, Br, RRC, training or
    /// constellation than the window has now, or trained on another window than the upper
    /// graph's (time bar, Blocks, P-55): a step needs a new session (Reset).
    pub fn isd_needs_reset(&self) -> bool {
        let (params, _) = self.isd_session_params();
        self.isd
            .session
            .as_ref()
            .is_some_and(|s| s.needs_reset(&params))
            || self.isd_window_moved(&params)
    }

    /// Parameters of a new corrector session (Carrier / BR of the corrector, the window's
    /// n-Ary, RRC, constellation and the panel's settings) and whether the panel's mode
    /// differs from the session's.
    pub(crate) fn isd_session_params(&self) -> (IsdParams, bool) {
        let mut params = self.isd.params;
        (params.carrier, params.br) = self.isd_cb.unwrap_or((self.params.carrier, self.params.br));
        params.kind = self.params.kind;
        params.n_ary = self.params.n_ary;
        params.rrc = self.params.rrc;
        // The improved (decision-directed) corrector is always on; `(B)` is a display option.
        params.improved = true;
        if !params.am && !params.xn {
            params.am = true;
        }
        // P-55: trained on the upper graph's window.
        self.isd_training(&mut params);
        let changed = self.isd.session.as_ref().is_some_and(|s| {
            let q = s.params();
            q.am != params.am
                || q.xn != params.xn
                || q.degree != params.degree
                || q.improved != params.improved
        });
        (params, changed)
    }

    /// A corrector job ended with `session` and its display data. Returns `true` when the
    /// screenshot mode wants one more step. After `Auto` (GitHub #26, P-49) the run goes on
    /// with the corrected signal (Corr-ON): a `Start` run that was playing continues from its
    /// position (also a run on a `Run segment` part: the corrected signal covers the part
    /// being run, P-55; from the beginning when the segment changed since), else a new run
    /// starts. Speed, NonStop and Life keep their settings; a paused run resumes.
    /// `cancelled`: the job was stopped (the corrector's Break, Stop in the status bar) and
    /// returned the taps it had: they are kept, but no step and no run follows.
    pub fn isd_done(&mut self, session: IsdSession, view: IsdView, cancelled: bool) -> bool {
        self.isd.busy = false;
        self.isd.error = None;
        // The upper graph shows the corrector's output (until Mode, N, Blocks or the time
        // bar change, P-36) once it made a step; a new session without one (Reset) leaves
        // the live graph of the record, with its own X^N spectrum and title.
        self.show_corr = !session.history().is_empty();
        self.isd.session = Some(session);
        self.isd.view = view;
        self.isd.generation += 1;
        self.tex_dirty();
        if cancelled {
            self.run_after_auto = false;
            self.start_after_isd = false;
            self.isd_more_steps = 0;
            return false;
        }
        // Screenshot mode: further single steps, then Start.
        if self.isd_more_steps > 0 {
            self.isd_more_steps -= 1;
            return true;
        }
        if self.start_after_isd {
            self.start_after_isd = false;
            self.press_start();
        } else if std::mem::take(&mut self.run_after_auto) {
            let keep =
                (self.life && self.playing && self.result_seg == self.segment).then_some(self.pos);
            self.press_start();
            if let Some(p) = keep {
                // The old constellation stays at the position until the new result comes.
                self.pos = p;
                self.resume_pos = Some(p);
            }
        }
        false
    }

    /// A corrector job failed or was stopped: no run follows it.
    pub fn isd_failed(&mut self, msg: Option<String>) {
        self.isd.busy = false;
        self.isd.error = msg;
        self.run_after_auto = false;
    }

    /// The "try the ISD corrector" hint for the shown result
    /// ([`sa_analysis::phaseplane::isd_hint`]); not while a corrector is on or running.
    pub fn isd_hint(&self) -> Option<&'static str> {
        if self.computing || self.isd.busy || self.corr_on().is_some() {
            return None;
        }
        let r = self.result.as_ref()?;
        // Not for a result of another constellation (n-Ary / kind changed, the new
        // demodulation pending): its lock metrics are of the old decisions (GitHub #26).
        if !self.same_constellation(r) {
            return None;
        }
        phaseplane::isd_hint(r, self.clock_known)
    }

    /// The hint's text with the lock metrics it is based on.
    pub fn isd_hint_text(&self) -> Option<String> {
        let h = self.isd_hint()?;
        let r = self.result.as_ref()?;
        let (_, base) = phaseplane::noise_baseline(&r.constellation);
        Some(format!(
            "{h} — carrier not locked, MER {:.1} dB ({:+.1} dB over the noise cloud)",
            r.stats.mer_db,
            r.stats.mer_db - base
        ))
    }

    /// The constellation's label in the plane's corner: of the result, or — n-Ary / kind
    /// changed and its demodulation pending — the new one at once (GitHub #26).
    pub fn plane_label(&self, r: &DemodResult) -> String {
        format!(
            "{}{}{}",
            if self.same_constellation(r) {
                r.constellation.describe()
            } else {
                format!("{} (demodulating…)", self.params.constellation().describe())
            },
            if r.params.offset == OffsetMode::On {
                " (offset)"
            } else {
                ""
            },
            if self.relative { " relative" } else { "" }
        )
    }

    /// `r` was demodulated with the window's constellation (n-Ary and kind).
    fn same_constellation(&self, r: &DemodResult) -> bool {
        r.params.kind == self.params.kind && r.params.n_ary == self.params.n_ary
    }

    /// `r` was demodulated with the current parameters (the offset mode `Auto` is resolved
    /// in the result) from the current signal (the corrected one while `Corr-ON`, after the
    /// last corrector step).
    fn is_current(&self, r: &DemodResult) -> bool {
        let mut q = r.params;
        if self.params.offset == OffsetMode::Auto {
            q.offset = OffsetMode::Auto;
        }
        q == self.params && self.result_isd == self.corr_on() && self.result_seg == self.segment
    }

    /// The defaults before the SA comparison (n-Ary as set, RRC α 0.35, NonStop off): for
    /// tests written against a single run.
    #[cfg(test)]
    pub(crate) fn single_run_defaults(&mut self) {
        self.params.rrc = Some(0.35);
        self.params.passes = 1;
        self.continuous = false;
    }

    /// The shown result is the demodulation of the corrected signal of the corrector's last
    /// step (Corr-ON).
    pub fn shows_corrected(&self) -> bool {
        self.result_isd.is_some() && self.result_isd == self.corr_on()
    }

    /// The shown result is the demodulation of the current parameters and signal (tours,
    /// X-1).
    pub fn result_is_current(&self) -> bool {
        self.result.as_ref().is_some_and(|r| self.is_current(r))
    }

    /// `Break`: stop the playback and a running demodulation; the values shown now stay in
    /// the fields (taken over at the end of the frame).
    pub fn press_break(&mut self, actions: &mut Vec<PpAction>) {
        self.stopped_at = self.shown_tracked();
        self.track_run = false;
        self.restart_on_result = false;
        self.playing = false;
        self.paused = false;
        self.resume_pos = None;
        // Break also drops the run a pending `Auto` would start (GitHub #26).
        self.run_after_auto = false;
        if self.computing {
            self.computing = false;
            actions.push(PpAction::CancelDemod);
        }
    }

    /// End of a `Start` run: the tracked values become Carrier / BR (no new demodulation:
    /// called after the change detection of [`PhasePlaneWin::ui`]).
    fn finish_run(&mut self) {
        // No result to run on (the parameters were refused, or the job failed): the run ends.
        if self.track_run && self.result.is_none() && !self.computing && !self.dirty {
            self.track_run = false;
            self.playing = false;
            self.restart_on_result = false;
        }
        let t = match self.stopped_at.take() {
            Some(t) => Some(t),
            None if self.track_run && !self.playing && !self.computing && !self.dirty => {
                let t = self.shown_tracked();
                self.track_run = false;
                t
            }
            None => None,
        };
        if let Some(t) = t
            && t.carrier_hz.is_finite()
            && t.br.is_finite()
            && t.br > 0.0
        {
            if self.isd_cb.is_none() && self.isd.session.is_some() {
                self.isd_cb = Some((self.params.carrier, self.params.br));
            }
            // The quality curve is of the record, not of the run's tracked values: taking
            // them over does not make it stale (video: "(other settings now: press Quality)"
            // after a plain Break).
            let fresh = self.quality.is_some() && !self.quality_stale();
            self.params.carrier = t.carrier_hz;
            self.params.br = t.br;
            if fresh {
                let p = self.quality_params();
                if let Some(q) = self.q_req.as_mut() {
                    q.0 = p;
                }
            }
        }
    }

    /// A demodulator setting (PLL speed, n-Ary, …) changed while a `Start` run goes: the run
    /// goes on with the new demodulation from where it is (as after `Auto`, GitHub #26),
    /// held there until the result comes. Before, the old result kept playing until the new
    /// one replaced it under the playback, which then could end at once with `Break` still
    /// shown and take values of the other result over (tester's video, PLL click with
    /// Corr-ON).
    fn params_changed_during_run(&mut self) {
        if !self.track_run || !self.playing {
            return;
        }
        self.restart_on_result = true;
        self.resume_pos = Some(self.pos);
        self.stopped_at = None;
    }

    /// A demodulation finished.
    pub fn set_result(&mut self, r: DemodResult) {
        self.computing = false;
        self.error = None;
        self.erase_from = 0;
        if !self.playing {
            self.pos = r.symbols.len() as f64;
        }
        self.result = Some(Arc::new(r));
        self.result_isd = self.demod_isd;
        self.result_seg = self.demod_seg;
        // Everything derived from the previous result is stale (also what was cached while
        // the new job ran, when `request` had already been bumped).
        self.result_gen += 1;
        self.cache = ViewCache::default();
        self.tex_key = None;
        if let Some(n) = self.then_n_ary.take() {
            self.params.n_ary = n;
            self.dirty = true;
        }
        // The run `Start` asked for (not an older job, nor one already superseded by an
        // edit): play it back from its beginning.
        let current = self.result.as_ref().is_some_and(|r| self.is_current(r));
        if self.restart_on_result && !self.dirty && current {
            self.restart_on_result = false;
            if self.playing {
                // After `Auto` the run goes on where it was (GitHub #26).
                let n = self.result.as_ref().map_or(0, |r| r.symbols.len());
                // A shorter corrected result than the position: from the start (else the run
                // would end at once and take the end values over).
                self.pos = self
                    .resume_pos
                    .take()
                    .filter(|&p| p < n as f64)
                    .unwrap_or(0.0);
                self.erase_from = 0;
            }
        }
    }

    /// Draw the window. The document's parameters are not followed after the window opened
    /// (SA copies Br / Sc only at module start, spec §3.3).
    pub fn ui(
        &mut self,
        ui: &mut egui::Ui,
        doc_params: &SignalParams,
        docs: &[(DocId, String)],
    ) -> Vec<PpAction> {
        self.clock_known = clock_known(doc_params, self.params.br)
            || self
                .session_br
                .is_some_and(|b| b > 0.0 && (b / self.params.br - 1.0).abs() < 0.01);
        let mut actions = Vec::new();
        if self.sp_dirty && !self.sp_computing {
            self.sp_dirty = false;
            self.sp_computing = true;
            actions.push(PpAction::Spectrum);
        }
        let before = self.params;
        ui.spacing_mut().item_spacing = Vec2::new(4.0, 3.0);
        ui.allocate_ui_with_layout(CONTENT, egui::Layout::top_down(egui::Align::Min), |ui| {
            ui.set_min_size(CONTENT);
            ui.horizontal(|ui| {
                ui.set_height(UPPER_H);
                self.upper_graph(ui);
                self.isd_block(ui, &mut actions);
                self.output_window(ui, &mut actions);
            });
            ui.separator();
            ui.horizontal(|ui| {
                self.plane_area(ui, &mut actions);
                self.params_group(ui);
                self.right_area(ui);
                self.buttons(ui, docs, &mut actions);
            });
            self.quality_row(ui, &mut actions);
            self.status_bar(ui);
        });
        if self.params != before {
            self.dirty = true;
            self.params_changed_during_run();
        }
        // Mode / N / Blocks act at once on the upper graph (P-36): it shows the live graph.
        let q = &self.isd.params;
        let ctrl = (q.am, q.xn, q.degree, q.blocks);
        if self.pv_ctrl.is_some_and(|c| c != ctrl) {
            self.show_corr = false;
        }
        self.pv_ctrl = Some(ctrl);
        if self.dirty && !self.computing {
            self.dirty = false;
            self.computing = true;
            actions.push(PpAction::Demod);
        }
        self.finish_run();
        self.request_preview(&mut actions);
        // A paused run only waits for its job (the live snapshot), if any.
        if (self.playing || self.track_run) && (!self.paused || self.computing) {
            ui.ctx().request_repaint();
        }
        actions
    }

    // ---------------------------------------------------------------- upper half

    /// The live graph the controls ask for now: `Mode` (AM, else X^N with `N`), `Blocks`,
    /// the time bar and, in X^N mode, the carrier. `None` while the graph shows something else
    /// (it is computed when it is shown).
    pub fn wanted_preview(&self) -> Option<IsdViewParams> {
        if self.display == Display::Angles || self.upper() != Upper::Live {
            return None;
        }
        let q = &self.isd.params;
        let am = q.am && !q.xn;
        let carrier = self.params.carrier;
        if !am && !carrier.is_finite() {
            return None;
        }
        Some(IsdViewParams {
            mode: if am {
                ViewMode::Am
            } else {
                ViewMode::Xn(q.degree.clamp(1, *ISD_DEGREES.end()))
            },
            blocks: q.blocks.clamp(1, sa_analysis::isd_view::MAX_BLOCKS),
            start: self.pv_start.unwrap_or(0),
            carrier: if am { 0.0 } else { carrier },
        })
    }

    /// Ask for the live graph when its parameters changed (one job at a time: a change made
    /// while one runs is asked for when it ends).
    fn request_preview(&mut self, actions: &mut Vec<PpAction>) {
        if let Some(want) = self.wanted_preview()
            && self.pv_req != Some(want)
            && !self.pv_computing
        {
            self.pv_req = Some(want);
            self.pv_computing = true;
            actions.push(PpAction::Preview(want));
        }
    }

    /// A live graph finished. A late result of a superseded request (a cancelled job that
    /// finished anyway, after the newer one) is dropped: shown, it would put the graph back
    /// to the old time window while the bar shows the new one, and the newer request would
    /// not be asked again (GitHub #26: the time bar "snapped back").
    pub fn set_preview(&mut self, v: IsdViewSpectrum) {
        if self.pv_req.is_some_and(|q| q != v.params) {
            return;
        }
        self.pv_computing = false;
        self.pv_error = None;
        self.preview = Some(Arc::new(v));
    }

    /// The live graph's job failed (`None`: cancelled).
    pub fn preview_failed(&mut self, msg: Option<String>) {
        self.pv_computing = false;
        if msg.is_some() {
            self.pv_error = msg;
        } else {
            // Cancelled. A superseding request of this window never gets here (the app skips
            // a cancelled job while a newer one of the kind runs), so this is a Stop: of all
            // jobs (StopJobs, e.g. to end an ISD step), or of this one in the status bar.
            // The graph would else stay at the old window while the time bar shows the new
            // one, with nothing asking for it again (P-50): it is asked for again. The job
            // is short (Blocks × 512 samples), so a deliberate Stop costs one re-run.
            self.pv_req = None;
        }
    }

    /// The live graph shown is not the one the controls ask for, because its re-computation
    /// failed: the note for its label line (`None`: up to date, or still computing).
    pub fn stale_note(&self) -> Option<String> {
        let e = self.pv_error.as_ref()?;
        self.preview.as_ref()?;
        Some(format!("Not updated: {e}"))
    }

    /// The first sample of the live graph's window (`None`: the start of the selection).
    pub fn view_start(&self) -> Option<usize> {
        self.pv_start
    }

    /// Move the live graph's window (the time bar, P-37); the graph shows the live view.
    pub fn set_view_start(&mut self, start: Option<usize>) {
        self.pv_start = start;
        self.show_corr = false;
    }

    /// `", line 21.4 dB over noise (B)"`: the X^N line's peak-to-noise near `line` (spectrum
    /// Hz) for the symbol rate `br`, with `(B)` (P-54) the ±Br sidebands out of the noise;
    /// empty when there is no figure.
    pub fn line_noise_note(&self, spec: &PowerSpectrum, line: f64, br: f64) -> String {
        let b = self.isd.b;
        sa_analysis::isd_view::line_to_noise_db(spec, line, br, b).map_or(String::new(), |v| {
            format!(
                ", line {v:.1} dB over noise{}",
                if b { " (B: without ±Br)" } else { "" }
            )
        })
    }

    /// Title of the upper graph while it shows the corrector's spectrum (P-30): the mode the
    /// corrector ran with, and in X^N mode the line's peak-to-noise (P-54).
    pub fn corrector_graph_label(&self) -> String {
        let Some(s) = self.isd.session.as_ref() else {
            return String::new();
        };
        let q = s.params();
        if q.am && !q.xn {
            return "AM: envelope of the corrected signal (cyan: clock line at Br)".into();
        }
        let note = self
            .isd
            .view
            .spectrum
            .as_ref()
            .map(|c| self.line_noise_note(&c.0, c.1[0], q.br))
            .unwrap_or_default();
        format!("{} of the corrected signal{note}", q.mode_label())
    }

    /// The frequency frame of the upper graph showing `upper` (its spectrum spanning `(s0, s1)`
    /// on the display axis): the centre of a centred X^N view (`N·Carrier`), the view slot,
    /// the full range and the default view (relative to the centre when there is one). The
    /// corrector's X^N graph uses the live X^N graph's centre and span, so both show the same
    /// Hz per pixel (its own spectrum, at 4 samples per symbol, is wider than the record's).
    fn graph_frame(
        &self,
        upper: Upper,
        (s0, s1): (f64, f64),
    ) -> (Option<f64>, usize, (f64, f64), (f64, f64)) {
        let live_xn = match self.preview.as_ref().map(|v| (v.params.mode, v)) {
            Some((ViewMode::Xn(k), v)) => Some((k, v.spec.df * v.spec.db.len() as f64)),
            _ => None,
        };
        let centre = match upper {
            Upper::Live => live_xn.map(|(k, _)| f64::from(k) * self.params.carrier),
            // Centred as the live graph on N·Carrier, unless the carrier moved far from the
            // corrector's (a tracked runaway taken over): then on the corrector's own axis, so
            // its peak stays in view.
            Upper::Corrector => self.corrector_axis().map(|(k, o)| {
                let c = f64::from(k) * self.params.carrier;
                let span = live_xn.map_or(self.sample_rate, |(_, sp)| sp);
                if c.is_finite() && (c - o).abs() <= span / 4.0 {
                    c
                } else {
                    o
                }
            }),
            Upper::Signal => None,
        };
        let slot = upper.slot(centre.is_some());
        let (full, default) = match (upper, centre, self.sel.freq) {
            (_, Some(_), _) => {
                let h = match (upper, live_xn) {
                    (Upper::Corrector, Some((_, span))) => span / 2.0,
                    (Upper::Corrector, None) if self.sample_rate > 0.0 => self.sample_rate / 2.0,
                    _ => (s1 - s0) / 2.0,
                };
                ((-h, h), (-h, h))
            }
            (Upper::Signal, _, Some((a, b))) if b > a => {
                let pad = (b - a) * 0.15;
                ((s0, s1), ((a - pad).max(s0), (b + pad).min(s1)))
            }
            _ => ((s0, s1), (s0, s1)),
        };
        (centre, slot, full, default)
    }

    /// Display x (pixels from the left of a graph `width` wide) of display frequency `f` in
    /// the default (full) view of [`Self::graph_frame`] (tests).
    #[cfg(test)]
    pub(crate) fn graph_x(&self, upper: Upper, span: (f64, f64), f: f64, width: f64) -> f64 {
        let (centre, _, _, (a, b)) = self.graph_frame(upper, span);
        let c = centre.unwrap_or(0.0);
        (f - (a + c)) / (b - a) * width
    }

    /// The corrector's X^N graph on the display axis: its degree N and the offset
    /// `N × session carrier` of the spectrum's 0 Hz (`None` in AM mode or without a session).
    fn corrector_axis(&self) -> Option<(u32, f64)> {
        let q = self.isd.session.as_ref()?.params();
        if q.am && !q.xn {
            return None;
        }
        let n = q.degree.max(1);
        Some((n, f64::from(n) * q.carrier))
    }

    /// A click at display frequency `f` (snap tolerance `tol` Hz) on the corrector's X^N graph
    /// (`spec`, its 0 Hz at display frequency `off`): the strongest bin there, when it is a
    /// line (P-38 / P-39 prominence test), sets `Carrier = F / N` (P-39); the corrector then
    /// needs a new session (`Auto (new)`).
    /// Returns whether the carrier was set.
    pub fn click_corrector(
        &mut self,
        spec: &sa_dsp::spectrum::PowerSpectrum,
        off: f64,
        f: f64,
        tol: f64,
    ) -> bool {
        let Some((n, _)) = self.corrector_axis() else {
            return false;
        };
        if self.track_run {
            return false;
        }
        // Only a line (the P-38 / P-39 test, 6 dB over its neighbourhood): a click on noise
        // sets nothing.
        let Some(pk) = sa_analysis::isd_view::line_near(
            spec,
            f - off,
            tol,
            sa_analysis::isd_view::LINE_MIN_PROMINENCE_DB,
        ) else {
            return false;
        };
        self.params.carrier = (pk + off) / f64::from(n);
        self.isd_cb = None;
        true
    }

    /// What the upper graph shows.
    fn upper(&self) -> Upper {
        if self.mode == PpMode::Spectrum {
            Upper::Signal
        } else if self.show_corr && self.isd.view.spectrum.is_some() {
            Upper::Corrector
        } else {
            Upper::Live
        }
    }

    /// A click at display frequency `f` (snap tolerance `tol` Hz) on the live graph: AM sets
    /// BR, X^N sets `Carrier = f_peak / N` (P-38, P-39). Not while a `Start` run goes (the
    /// fields are read-only then). Returns whether a value was set.
    pub fn click_live(&mut self, f: f64, tol: f64) -> bool {
        if self.track_run {
            return false;
        }
        let Some(v) = self.preview.clone() else {
            return false;
        };
        let Some(x) = v.pick(f, tol) else {
            return false;
        };
        match v.params.mode {
            ViewMode::Am => self.params.br = x,
            ViewMode::Xn(_) => self.params.carrier = x,
        }
        self.isd_cb = None;
        true
    }

    /// The time bar under the graph: moves the live window through the V range (P-37).
    fn time_bar(&mut self, ui: &mut egui::Ui, bar: Rect) {
        // The spectrum of the signal is of the whole selection: the bar does nothing there.
        let v = self
            .preview
            .clone()
            .filter(|_| self.upper() != Upper::Signal);
        let Some(v) = v else {
            let mut dummy = 0.0;
            ui_kit::scroll_bar_at(ui, ("pp_sp_nav", self.id), bar, true, &mut dummy, 1.0, 1.0);
            return;
        };
        let (a, b) = v.range;
        let blocks = self
            .isd
            .params
            .blocks
            .clamp(1, sa_analysis::isd_view::MAX_BLOCKS);
        let (s, e) =
            sa_analysis::isd_view::window_of(v.range, blocks, self.view_start().unwrap_or(a));
        let mut pos = (s - a) as f64;
        if ui_kit::scroll_bar_at(
            ui,
            ("pp_sp_nav", self.id),
            bar,
            true,
            &mut pos,
            (e - s) as f64,
            (b - a) as f64,
        ) && pos.is_finite()
        {
            self.set_view_start(Some(a + pos.max(0.0).round() as usize));
        }
        // The position of the run (P-41).
        if let Some(p) = self.play_position()
            && b > a
            && (a..=b).contains(&p)
        {
            let x = bar.left() + (p - a) as f32 / (b - a) as f32 * bar.width();
            ui.painter().line_segment(
                [Pos2::new(x, bar.top()), Pos2::new(x, bar.bottom())],
                Stroke::new(2.0, YELLOW),
            );
        }
    }

    fn upper_graph(&mut self, ui: &mut egui::Ui) {
        let size = Vec2::new(600.0 + ui_kit::BAR, UPPER_H - 6.0);
        let (outer, _) = ui.allocate_exact_size(size, Sense::hover());
        let rect = Rect::from_min_max(
            outer.min,
            Pos2::new(outer.right() - ui_kit::BAR, outer.bottom() - ui_kit::BAR),
        );
        let bar = Rect::from_min_max(
            Pos2::new(rect.left(), rect.bottom()),
            Pos2::new(rect.right(), outer.bottom()),
        );
        ui_kit::scroll_bar_at(
            ui,
            ("pp_sp_scale", self.id),
            Rect::from_min_max(
                Pos2::new(rect.right(), rect.top()),
                Pos2::new(outer.right(), rect.bottom()),
            ),
            false,
            &mut self.sp_scale,
            1.0 - SP_SCALE_MAX,
            1.0,
        );
        self.graph_rect = rect;
        let resp = ui.interact(
            rect,
            egui::Id::unique(("pp_graph", self.id)),
            Sense::click(),
        );
        let p = ui.painter_at(rect);
        p.rect_filled(rect, 0.0, Color32::BLACK);
        if self.display == Display::Angles {
            let mut dummy = 0.0;
            ui_kit::scroll_bar_at(ui, ("pp_sp_nav", self.id), bar, true, &mut dummy, 1.0, 1.0);
            self.angle_graph(ui, rect, &resp);
            return;
        }
        self.time_bar(ui, bar);
        let upper = self.upper();
        let (fc, br) = self.shown_carrier_br();
        // The spectrum, the frequency of its 0 Hz on the display axis, the lines and the label.
        let (spec, off, lines, label): (Option<GraphSpec>, f64, Vec<(f64, Color32)>, String) =
            match upper {
                Upper::Corrector => {
                    let c = self.isd.view.spectrum.clone().expect("checked in upper()");
                    let label = self.corrector_graph_label();
                    // X^N: drawn on the axis N·Carrier + f as the live graph (the session's
                    // carrier); AM: the envelope's own axis (Br absolute).
                    let off = self.corrector_axis().map_or(0.0, |(_, o)| o);
                    let l = c.1;
                    (
                        Some(GraphSpec::Corrector(c)),
                        off,
                        vec![(l[0] + off, RED), (l[1] + off, CYAN), (l[2] + off, CYAN)],
                        label,
                    )
                }
                Upper::Signal => {
                    let l = if self.isd.params.am && !self.isd.params.xn {
                        vec![(fc, RED), (fc + br, CYAN), (fc - br, CYAN)]
                    } else {
                        vec![(fc, RED), (fc + br / 2.0, CYAN), (fc - br / 2.0, CYAN)]
                    };
                    (
                        self.spectrum.clone().map(GraphSpec::Signal),
                        0.0,
                        l,
                        "Spectrum of the signal: click on the peak of the carrier".into(),
                    )
                }
                Upper::Live => match self.preview.clone() {
                    None => (None, 0.0, Vec::new(), String::new()),
                    Some(v) => {
                        let sr = v.spec.sample_rate.max(1e-9);
                        let (s, e) = v.window;
                        let when = format!("{:.3}–{:.3} s", s as f64 / sr, e as f64 / sr);
                        let (lines, label) = match v.params.mode {
                            ViewMode::Am => (
                                vec![(self.params.br, GREEN)],
                                format!("AM: envelope, {when}. Click on the line of the Br"),
                            ),
                            ViewMode::Xn(n) => {
                                let c = f64::from(n) * self.params.carrier;
                                (
                                    vec![
                                        (c, RED),
                                        (c - self.params.br, BLUE),
                                        (c + self.params.br, BLUE),
                                    ],
                                    format!(
                                        "X^{n}{}, {when}{}. Click on the line: Carrier = F / {n}",
                                        if self.isd.params.am { " (+AM)" } else { "" },
                                        self.line_noise_note(&v.spec, 0.0, self.params.br)
                                    ),
                                )
                            }
                        };
                        let off = v.axis_offset();
                        (Some(GraphSpec::Live(v)), off, lines, label)
                    }
                },
            };
        let Some(holder) = spec else {
            let msg = match upper {
                Upper::Live if self.pv_computing => "computing…".to_string(),
                Upper::Live => self.pv_error.clone().unwrap_or_default(),
                _ if self.sp_computing => "computing spectrum…".to_string(),
                _ => String::new(),
            };
            p.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                msg,
                egui::FontId::proportional(13.0),
                Color32::GRAY,
            );
            return;
        };
        let s = holder.get();
        let n = s.db.len();
        let (s0, s1) = (off + s.f0, off + s.f0 + s.df * n as f64);
        // The frequency view: the live X^N view is kept relative to its fixed centre N·Carrier,
        // so a click that moves the carrier moves the spectrum under the centre cursor.
        let (centre, slot, full, default) = self.graph_frame(upper, (s0, s1));
        let min_span = (8.0 * s.df).min(full.1 - full.0);
        let mut view =
            crate::plot_util::clamp_range(self.fviews[slot].unwrap_or(default), full, min_span);
        let wheel = crate::plot_util::read_wheel(ui, resp.hovered());
        if !wheel.is_idle() {
            let anchor = resp.hover_pos().map_or(0.5, |h| {
                f64::from((h.x - rect.left()) / rect.width().max(1.0))
            });
            view = crate::plot_util::nav_range(view, full, min_span, &wheel, anchor, rect.width());
            self.fviews[slot] = Some(view);
        }
        let shift = centre.unwrap_or(0.0);
        let (fa, fb) = (view.0 + shift, view.1 + shift);
        let x_of = |f: f64| rect.left() + ((f - fa) / (fb - fa)) as f32 * rect.width();
        let f_of = |x: f32| fa + f64::from(x - rect.left()) / f64::from(rect.width()) * (fb - fa);
        // dB scale (GitHub #44, as in SA): the noise floor of the view at the bottom, the
        // scroll bar is the vertical gain that stretches the trace upwards.
        let k0 = (((fa - s0) / s.df).floor().max(0.0) as usize).min(n.saturating_sub(1));
        let k1 = (((fb - s0) / s.df).ceil().max(0.0) as usize).clamp(k0 + 1, n.max(k0 + 1));
        let q = if upper == Upper::Signal {
            GraphScale::FLOOR_Q_SIGNAL
        } else {
            GraphScale::FLOOR_Q
        };
        let scale = GraphScale::with_floor(&s.db[k0..k1.min(n)], self.sp_scale, q);
        let y_of = |db: f32| scale.y(db, rect.top(), rect.bottom());
        let w = rect.width() as usize;
        let pts = crate::plot_util::max_pool(&s.db, s0, s.df, (fa, fb), w.max(16), &|v| v);
        let line: Vec<Pos2> = pts
            .iter()
            .filter(|q| q[1].is_finite())
            .map(|q| Pos2::new(x_of(q[0]), y_of(q[1] as f32)))
            .collect();
        for (f, c) in &lines {
            let x = x_of(*f);
            if f.is_finite() && rect.x_range().contains(x) {
                p.line_segment(
                    [Pos2::new(x, rect.top()), Pos2::new(x, rect.bottom())],
                    Stroke::new(1.0, *c),
                );
            }
        }
        if line.len() > 1 {
            p.add(egui::Shape::line(line, Stroke::new(1.0, YELLOW)));
        }
        let label_rect = p.text(
            rect.left_top() + Vec2::new(6.0, 4.0),
            egui::Align2::LEFT_TOP,
            label,
            egui::FontId::proportional(11.0),
            Color32::from_gray(150),
        );
        if upper == Upper::Live
            && let Some(note) = self.stale_note()
        {
            p.text(
                label_rect.left_bottom() + Vec2::new(0.0, 2.0),
                egui::Align2::LEFT_TOP,
                note,
                egui::FontId::proportional(11.0),
                RED,
            );
        }
        // Zoomed: the full-view button (U-3).
        if self.fviews[slot].is_some_and(|v| v != default) {
            let r = Rect::from_min_size(
                Pos2::new(rect.right() - 26.0, rect.top() + 2.0),
                Vec2::new(24.0, 22.0),
            );
            let mut child = ui.new_child(egui::UiBuilder::new().max_rect(r));
            if crate::plot_util::zoom_reset_button(&mut child, true) {
                self.fviews[slot] = None;
            }
        }
        // The degree N of an X^N graph (live or the corrector's): the hover adds F / N.
        let degree = match upper {
            Upper::Live if centre.is_some() => match self.preview.as_ref().map(|v| v.params.mode) {
                Some(ViewMode::Xn(k)) => Some(k),
                _ => None,
            },
            Upper::Corrector => self.corrector_axis().map(|(k, _)| k),
            _ => None,
        };
        if let Some(h) = resp.hover_pos() {
            self.hover = graph_hover(f_of(h.x), degree);
            self.graph_hover = true;
        } else if std::mem::take(&mut self.graph_hover) {
            // The pointer left the graph: no stale read-out.
            self.hover.clear();
        }
        // Cursor (U-14): a click picks the line near the pointer.
        let clickable = match upper {
            Upper::Live => !self.track_run,
            Upper::Signal => true,
            // X^N of the corrected signal: Carrier = F / N (P-39).
            Upper::Corrector => degree.is_some() && !self.track_run,
        };
        if clickable {
            crate::plot_cursor::apply(
                ui.ctx(),
                resp.hover_pos()
                    .map(|_| crate::plot_cursor::PlotHit::Clickable),
                None,
            );
        }
        if clickable
            && resp.clicked()
            && let Some(c) = resp.interact_pointer_pos()
        {
            let tol = (f_of(c.x + 5.0) - f_of(c.x)).abs();
            match upper {
                Upper::Live => {
                    self.click_live(f_of(c.x), tol);
                }
                Upper::Signal => {
                    // A click on a peak sets the carrier (signal spectrum).
                    if let Some(f) = sa_analysis::isd_view::snap_peak(s, f_of(c.x), tol) {
                        self.params.carrier = f;
                        self.isd_cb = None;
                    }
                }
                Upper::Corrector => {
                    self.click_corrector(s, off, f_of(c.x), tol);
                }
            }
        }
        let has_corr = self.isd.view.spectrum.is_some();
        resp.context_menu(|ui| {
            if ui
                .radio(upper == Upper::Live, "Live graph (Mode, N, Blocks)")
                .on_hover_text("AM: spectrum of the envelope; X^N: spectrum of x^N")
                .clicked()
            {
                self.mode = PpMode::Plane;
                self.show_corr = false;
                ui.close();
            }
            if ui
                .add_enabled(
                    has_corr,
                    egui::RadioButton::new(
                        upper == Upper::Corrector,
                        "X^N of the corrected signal",
                    ),
                )
                .on_disabled_hover_text("Shown after a corrector step (Auto)")
                .clicked()
            {
                self.mode = PpMode::Plane;
                self.show_corr = true;
                ui.close();
            }
            if ui
                .radio(upper == Upper::Signal, "Spectrum of the signal")
                .clicked()
            {
                self.mode = PpMode::Spectrum;
                ui.close();
            }
        });
    }

    /// Angles mode: the histogram of the angles (spec §5.2, 6.1.0.7).
    fn angle_graph(&mut self, ui: &mut egui::Ui, rect: Rect, resp: &egui::Response) {
        let p = ui.painter_at(rect);
        let Some(r) = self.result.clone() else {
            return;
        };
        let n = r.symbols.len();
        let (a, b) = self.shown_range(n);
        let (h, _) = self.angle_hist(&r, (a, b));
        let mid = rect.center().y;
        p.line_segment(
            [Pos2::new(rect.left(), mid), Pos2::new(rect.right(), mid)],
            Stroke::new(1.0, Color32::from_gray(80)),
        );
        let mx = h.counts.iter().copied().max().unwrap_or(1).max(1) as f32;
        let x_of = |deg: f64| rect.right() - (deg.abs() / 180.0) as f32 * rect.width();
        for (k, &c) in h.counts.iter().enumerate() {
            if c == 0 {
                continue;
            }
            let ang = h.centre(k);
            let len = c as f32 / mx * (rect.height() / 2.0 - 4.0);
            let x = x_of(ang);
            let y1 = if ang >= 0.0 { mid - len } else { mid + len };
            p.line_segment(
                [Pos2::new(x, mid), Pos2::new(x, y1)],
                Stroke::new(1.5, YELLOW),
            );
        }
        let colors = [RED, CYAN, Color32::GREEN, Color32::from_rgb(255, 120, 255)];
        for (i, &m) in self.angle_marks.iter().enumerate() {
            let x = x_of(m);
            let c = colors[i % colors.len()];
            p.line_segment(
                [Pos2::new(x, rect.top()), Pos2::new(x, rect.bottom())],
                Stroke::new(1.0, c),
            );
            p.text(
                Pos2::new(
                    x + 2.0,
                    if m >= 0.0 {
                        rect.top() + 2.0
                    } else {
                        rect.bottom() - 14.0
                    },
                ),
                egui::Align2::LEFT_TOP,
                format!("{}", i + 1),
                egui::FontId::proportional(11.0),
                c,
            );
        }
        let ang_at = |q: Pos2| {
            let d = f64::from((rect.right() - q.x) / rect.width()) * 180.0;
            if q.y > mid { -d } else { d }
        };
        if let Some(q) = resp.hover_pos() {
            let d = ang_at(q);
            self.hover = format!("Angle_D = {:.1}°   Angle_I = {:.1}°", d.abs(), d);
        }
        // Cursor (U-14): a click adds an angle marker (crosshair) while there is room.
        if self.angle_marks.len() < MAX_MARKS {
            crate::plot_cursor::apply(
                ui.ctx(),
                resp.hover_pos()
                    .map(|_| crate::plot_cursor::PlotHit::Select),
                None,
            );
        }
        if resp.clicked()
            && let Some(q) = resp.interact_pointer_pos()
            && self.angle_marks.len() < MAX_MARKS
        {
            // Snap to the strongest bin within ±3°.
            let want = ang_at(q);
            let best = (0..h.counts.len())
                .filter(|&k| (h.centre(k) - want).abs() <= 3.0)
                .max_by_key(|&k| h.counts[k])
                .map_or(want, |k| h.centre(k));
            self.angle_marks.push(best);
        }
        if resp.secondary_clicked() {
            self.angle_marks.clear();
        }
    }

    /// The corrector's training span (P-55, as in SA: the upper part of the window, its
    /// scroll bar included, belongs to the corrector): the upper graph's window (`Blocks` ×
    /// 512 samples where the time bar put it), in symbols at least
    /// [`sa_analysis::isd::MIN_WINDOW_TRAINING`]. Before the live graph is back the window is
    /// taken from the bar (its start, or the start of the selection) and `Blocks`, the same
    /// window the graph will show unless the selection is shorter than it: an early Auto
    /// trains where the graph will be, and the next Auto keeps its steps.
    pub fn isd_training(&self, params: &mut IsdParams) {
        let blocks = params.blocks.clamp(1, sa_analysis::isd_view::MAX_BLOCKS);
        let (s, e, sr) = match self.preview.as_ref() {
            Some(v) => {
                let (s, e) = sa_analysis::isd_view::window_of(
                    v.range,
                    blocks,
                    self.view_start().unwrap_or(v.range.0),
                );
                (s, e, v.spec.sample_rate)
            }
            None => {
                let s = self
                    .view_start()
                    .or(self.sel.time.map(|t| t.0.min(t.1)))
                    .unwrap_or(0);
                (
                    s,
                    s + blocks * sa_analysis::isd_view::BLOCK_LEN,
                    self.sample_rate,
                )
            }
        };
        if !(sr.is_finite() && sr > 0.0 && params.br.is_finite() && params.br > 0.0) {
            return;
        }
        params.start = Some(s);
        params.training = sa_analysis::isd::window_training(e - s, sr, params.br);
    }

    /// The corrector's session was trained on another window than the upper graph's now (the
    /// time bar moved, or `Blocks`, the window's length, changed).
    pub fn isd_window_moved(&self, params: &IsdParams) -> bool {
        self.isd.session.as_ref().is_some_and(|s| {
            let q = s.params();
            q.start != params.start || q.training != params.training || q.blocks != params.blocks
        })
    }

    fn isd_block(&mut self, ui: &mut egui::Ui, actions: &mut Vec<PpAction>) {
        let busy = self.isd.busy;
        let has = self.isd.session.is_some();
        let (params, _) = self.isd_session_params();
        // Carrier, Br, RRC, training or the constellation need a new session: Auto starts
        // one (Reset + step in one press).
        let stale = self.isd_needs_reset();
        // Only the upper graph's window moved (time bar, Blocks, P-55): Auto trains afresh
        // there.
        let moved = stale
            && self.isd.session.as_ref().is_some_and(|s| {
                let mut q = params;
                (q.start, q.training) = (s.params().start, s.params().training);
                !s.needs_reset(&q)
            });
        let run_ok = !busy;
        ui.vertical(|ui| {
            ui.set_width(200.0);
            ui.horizontal_top(|ui| {
                ui.vertical(|ui| {
                    ui.set_width(92.0);
                    group(ui, "Mode", |ui| {
                        let p = &mut self.isd.params;
                        let ([am_on, xn_on], label, tip) = mode_radios(p);
                        if ui.radio(am_on, "AM").clicked() {
                            (p.am, p.xn) = (true, false);
                        }
                        // Combined (More ▾, P-31): the X^N radio stays on, labelled so; the
                        // graph is the X^N one. Clicking it again keeps the combination.
                        if ui.radio(xn_on, label).on_hover_text(tip).clicked() && !xn_on {
                            (p.am, p.xn) = (false, true);
                        }
                    });
                    group(ui, "N", |ui| {
                        let p = &mut self.isd.params;
                        egui::ComboBox::from_id_salt(("isd_deg", self.id))
                            .width(50.0)
                            .selected_text(p.degree.to_string())
                            .show_ui(ui, |ui| {
                                for d in ISD_DEGREES.clone() {
                                    ui.selectable_value(&mut p.degree, d, d.to_string());
                                }
                            })
                            .response
                            .on_hover_text("Harmonic used by the corrector (X^N mode)");
                    });
                    ui.checkbox(&mut self.isd.b, "(B)").on_hover_text(
                        "X^N graph: the ±Br sidebands are not counted as noise in the line's \
                         peak-to-noise figure (in the graph's title). Changes nothing else.",
                    );
                    let on = self.corr_on().is_some();
                    ui.label(if on {
                        RichText::new("Corr-ON")
                            .strong()
                            .color(Color32::from_rgb(40, 190, 60))
                    } else {
                        RichText::new("Corr-OFF").strong().color(RED)
                    });
                    if ui
                        .add_enabled(!busy && has, egui::Button::new("SaveAs"))
                        .on_hover_text(
                            "The corrected signal (I/Q, 8 samples/symbol) opens in a new window",
                        )
                        .clicked()
                    {
                        actions.push(PpAction::IsdSave);
                    }
                });
                ui.vertical(|ui| {
                    group(ui, "Blocks", |ui| {
                        for b in [10, 20, 30, 40, 50] {
                            ui.radio_value(&mut self.isd.params.blocks, b, b.to_string());
                        }
                    })
                    .on_hover_text(
                        "Blocks × 512 samples: the upper graph's window, which the corrector \
                         trains on. More blocks: more accurate (and slower); a change starts a \
                         new corrector at the next Auto",
                    );
                    let tip = if moved {
                        "The upper graph's window moved since the corrector started (time \
                         bar, Blocks): Auto starts a new corrector trained on the window now \
                         shown and makes its first step. Then the run goes on with the \
                         corrected signal (Corr-ON)."
                    } else if stale {
                        "Carrier / Br / RRC / constellation changed since the corrector \
                         started: Auto starts a new corrector with the new values (the old \
                         taps are dropped, as Reset does) and makes its first step. Then the \
                         run goes on with the corrected signal (Corr-ON)."
                    } else {
                        "One correction step from the current taps; repeat to keep \
                         improving. A step that lowers the MER is rolled back. After the \
                         step the run goes on with the corrected signal (Corr-ON): a \
                         playing Start run continues from where it is (a paused one \
                         resumes), otherwise a new run starts, so the constellation shows \
                         whether it got better. Break stops it."
                    };
                    let auto = ui
                        .add_enabled(
                            run_ok,
                            egui::Button::new(if stale { "Auto (new)" } else { "Auto" })
                                .min_size(Vec2::new(64.0, 0.0)),
                        )
                        .on_hover_text(tip)
                        .on_disabled_hover_text("The corrector is running (Break stops it)");
                    crate::tour::anchor(ui, "pp:isd", auto.rect);
                    if auto.clicked() {
                        self.press_auto(1, actions);
                    }
                    if ui
                        .add_enabled(
                            busy,
                            egui::Button::new("Break").min_size(Vec2::new(64.0, 0.0)),
                        )
                        .clicked()
                    {
                        // A stopped corrector starts no run (P-49).
                        self.run_after_auto = false;
                        actions.push(PpAction::IsdStop);
                    }
                    if ui
                        .add_enabled(
                            !busy,
                            egui::Button::new("Reset").min_size(Vec2::new(64.0, 0.0)),
                        )
                        .on_hover_text(
                            "Corrector off (Corr-OFF): Start demodulates the original signal \
                             again; a new session with the current parameters",
                        )
                        .clicked()
                    {
                        self.reset_corrector(params, actions);
                    }
                    ui.menu_button("More ▾", |ui| {
                        let p = &mut self.isd.params;
                        let mut both = p.am && p.xn;
                        if ui
                            .checkbox(&mut both, "Criterion AM and X^N together")
                            .on_hover_text(
                                "The corrector optimizes both criteria at once (P-31): the \
                                 constant envelope (AM) and the X^N line. The Mode group then \
                                 shows X^N + AM and the graph the X^N spectrum",
                            )
                            .changed()
                        {
                            (p.am, p.xn) = if both { (true, true) } else { (false, true) };
                        }
                        ui.add(
                            crate::ui_kit::NumDrag::new(&mut p.taps)
                                .range(3..=sa_analysis::isd::MAX_TAPS)
                                .prefix("Equalizer taps "),
                        )
                        .on_hover_text(
                            "Length of the corrector's equalizer (FIR taps at half the symbol \
                             period, odd): it spans taps / 2 symbols of echo. 21 suits most \
                             records; strong or long echoes need 41–61 taps",
                        );
                        ui.add(
                            crate::ui_kit::NumDrag::new(&mut p.blocks)
                                .range(1..=200)
                                .prefix("Blocks "),
                        )
                        .on_hover_text(
                            "Blocks × 512 samples: the upper graph's window the corrector \
                             trains on (any value; the Blocks radios offer 10…50)",
                        );
                        if ui
                            .add_enabled(run_ok, egui::Button::new("Run to convergence"))
                            .on_hover_text(
                                "Up to 40 steps; then the run goes on with the corrected \
                                 signal, as after Auto",
                            )
                            .clicked()
                        {
                            self.press_auto(40, actions);
                            ui.close();
                        }
                        ui.checkbox(&mut self.isd.show, "Plane shows the training symbols");
                        ui.horizontal(|ui| {
                            ui.selectable_value(&mut self.isd.show_after, false, "Before");
                            ui.selectable_value(&mut self.isd.show_after, true, "After");
                        });
                    });
                    if busy {
                        ui.spinner();
                    }
                });
            });
            if let Some(h) = self.isd_degree_hint() {
                ui.label(
                    RichText::new(h)
                        .size(11.0)
                        .color(ui.visuals().weak_text_color()),
                )
                .on_hover_text(
                    "The X^N criterion of a QAM takes its phase reference from the line of y^N; \
                     at this N the constellation's line holds less than 5 % of the power of y^N \
                     (|E aᴺ|² / E|a|²ᴺ), so the reference is mostly noise. The corrector still \
                     runs.",
                );
            }
            if stale {
                ui.label(
                    RichText::new(if moved {
                        "Window moved: Auto trains afresh there"
                    } else {
                        "Carrier / Br / RRC changed: Auto starts afresh"
                    })
                    .size(11.0)
                    .color(Color32::from_rgb(230, 160, 40)),
                )
                .on_hover_text(
                    "The corrector was set up with other values. Auto (new) or Reset starts a \
                     new corrector with the current carrier, Br, RRC and n-Ary",
                );
            }
            if let Some(e) = &self.isd.error {
                ui.label(
                    RichText::new(e)
                        .size(11.0)
                        .color(crate::ui_kit::error_text(ui.visuals())),
                );
            }
        });
    }

    /// P-56: the ISD corrector's degree hint for the current settings (X^N on a QAM whose
    /// line at this N is almost empty).
    fn isd_degree_hint(&self) -> Option<String> {
        if self.isd.params.xn {
            sa_analysis::isd::xn_degree_hint(
                self.params.kind,
                self.params.n_ary,
                self.isd.params.degree,
            )
        } else {
            None
        }
    }

    /// The output window (15): bit stream, angle records, corrector figures.
    fn output_window(&mut self, ui: &mut egui::Ui, actions: &mut Vec<PpAction>) {
        let w = ui.available_width().max(120.0);
        let (rect, _) = ui.allocate_exact_size(Vec2::new(w, UPPER_H - 6.0), Sense::hover());
        ui.painter_at(rect).rect_filled(rect, 0.0, Color32::BLACK);
        let mut text = String::new();
        if let Some(r) = &self.result {
            for w in &r.warnings {
                text.push_str(&format!("! {w}\n"));
            }
            if let Some(l) = eq_ui::eq_output_line(r) {
                text.push_str(&l);
                text.push('\n');
            }
        }
        if let Some(line) = self.isd.session.as_ref().and_then(|s| s.status_line()) {
            text.push_str(&line);
            text.push('\n');
        }
        if let Some(h) = self.isd_degree_hint() {
            text.push_str(&format!("! {h}\n"));
        }
        if self.corr_on().is_some() {
            text.push_str(if self.shows_corrected() {
                "Constellation: the corrected signal"
            } else {
                "Corr-ON: Start demodulates the corrected signal"
            });
            // Where it was trained (P-55): the correction helps most near there.
            if let Some(s) = self.isd.session.as_ref()
                && self.sample_rate > 0.0
            {
                let (a, b) = s.training_range();
                text.push_str(&format!(
                    " (trained on {:.1}–{:.1} s)",
                    a as f64 / self.sample_rate,
                    b as f64 / self.sample_rate
                ));
            }
            text.push('\n');
        }
        if !self.angle_marks.is_empty() {
            text.push_str("No.  angle   diff\n");
            let mut prev: Option<f64> = None;
            for (i, m) in self.angle_marks.iter().enumerate() {
                text.push_str(&format!(
                    "{:>2}  {:>6.1}  {}\n",
                    i + 1,
                    m,
                    prev.map_or("-".into(), |p| format!("{:.1}", m - p))
                ));
                prev = Some(*m);
            }
        }
        if self.show_bits
            && let Some(r) = self.result.clone()
        {
            text.push_str(&self.cached_bit_text(&r));
        }
        let mut child = ui.new_child(
            egui::UiBuilder::new()
                .max_rect(rect.shrink(3.0))
                .layout(egui::Layout::top_down(egui::Align::Min)),
        );
        let out = egui::ScrollArea::vertical()
            .id_salt(("pp_out", self.id))
            .auto_shrink([false, false])
            .show(&mut child, |ui| {
                ui.add(
                    egui::Label::new(
                        RichText::new(text)
                            .monospace()
                            .size(11.0)
                            .color(Color32::from_rgb(0, 230, 230)),
                    )
                    .wrap_mode(egui::TextWrapMode::Wrap),
                )
            });
        out.inner.context_menu(|ui| {
            ui.checkbox(&mut self.differential, "Differential")
                .on_hover_text("PSK: bits and code-map symbols from the phase steps");
            ui.checkbox(&mut self.swap_iq, "Swap I/Q")
                .on_hover_text("Exchange I and Q before the mapping (the other OQPSK lock state)");
            ui.separator();
            let r = self.result.clone();
            if ui
                .add_enabled(r.is_some(), egui::Button::new("Copy"))
                .clicked()
                && let Some(r) = &r
            {
                ui.ctx().copy_text(self.bit_text(r, usize::MAX));
                self.status = Some("Bit stream copied".into());
                ui.close();
            }
            if ui
                .add_enabled(r.is_some(), egui::Button::new("Save…"))
                .clicked()
            {
                actions.push(PpAction::SaveBits);
                ui.close();
            }
            if ui
                .add_enabled(r.is_some(), egui::Button::new("Bit viewer"))
                .on_hover_text("Open the bit stream in the bit viewer (D-30)")
                .clicked()
                && let Some(r) = &r
            {
                let idx = self.bit_indices(r, usize::MAX);
                let bits = phaseplane::bits::symbol_bits(&idx, &r.constellation, self.differential);
                actions.push(PpAction::BitViewer(bits, self.title()));
                ui.close();
            }
            if ui.button("Clear angle records").clicked() {
                self.angle_marks.clear();
                ui.close();
            }
        });
    }

    // ---------------------------------------------------------------- lower half

    /// Symbols currently shown: `[a, b)`, advancing the playback. `NonStop` loops back to
    /// `wrap` (the start of the last pass when the loops carry over, so the tracked values
    /// do not jump back to the entered ones; 0 with `AutoReset`).
    fn visible(&mut self, n: usize, dt: f64, wrap: usize) -> (usize, usize) {
        // Waiting for the run `Start` asked for: hold the playback at its beginning; paused
        // (P-41): hold it where it is.
        if self.playing && !self.paused && !(self.computing && self.restart_on_result) {
            if run_ctl::is_max_speed(self.speed) {
                // Speed max (P-40): the end of the run at once; NonStop keeps playing there
                // (the last pass's tail shown, no wrap every frame).
                self.pos = n as f64;
                if !self.continuous {
                    self.playing = false;
                }
                return self.shown_range(n);
            }
            self.pos += run_step(self.speed, dt, n);
            if self.pos >= n as f64 {
                if self.continuous {
                    self.pos = if wrap < n { wrap as f64 } else { 0.0 };
                    self.erase_from = 0;
                } else {
                    self.pos = n as f64;
                    self.playing = false;
                }
            }
        }
        self.shown_range(n)
    }

    /// Symbols shown without advancing.
    fn shown_range(&self, n: usize) -> (usize, usize) {
        if self.playing {
            let b = (self.pos as usize).min(n);
            (b.saturating_sub(self.tail).max(self.erase_from.min(b)), b)
        } else {
            // Stopped: everything up to the playback position (all after a full run).
            let p = self.pos as usize;
            let b = if p == 0 || p >= n { n } else { p };
            (self.erase_from.min(b), b)
        }
    }

    fn plane_area(&mut self, ui: &mut egui::Ui, actions: &mut Vec<PpAction>) {
        let (outer, _) =
            ui.allocate_exact_size(Vec2::new(PLANE + ui_kit::BAR, PLANE), Sense::hover());
        let rect = Rect::from_min_size(outer.min, Vec2::splat(PLANE));
        self.plane_rect = rect;
        ui_kit::scroll_bar_at(
            ui,
            ("pp_scale", self.id),
            Rect::from_min_max(Pos2::new(rect.right(), rect.top()), outer.max),
            false,
            &mut self.scale_pos,
            0.1,
            1.0,
        );
        let resp = ui.interact(
            rect,
            egui::Id::unique(("pp_plane", self.id)),
            Sense::click(),
        );
        resp.context_menu(|ui| {
            for d in [
                Display::Points,
                Display::Transitions,
                Display::Trajectory,
                Display::Eye,
            ] {
                if ui.selectable_label(self.display == d, d.name()).clicked() {
                    self.display = d;
                    self.tex_key = None;
                    ui.close();
                }
            }
            ui.separator();
            // P-61: how Points / Angles draw the symbols (the other displays keep theirs).
            ui.add_enabled_ui(
                matches!(self.display, Display::Points | Display::Angles),
                |ui| crate::point_style::point_style_menu(ui, &mut self.point_style),
            );
            ui.separator();
            if ui.button("Harmonics (X^N) window").clicked() {
                actions.push(PpAction::Harmonics);
                ui.close();
            }
        });
        let Some(r) = self.result.clone() else {
            let p = ui.painter_at(rect);
            p.rect_filled(rect, 0.0, Color32::BLACK);
            let msg = match (&self.error, self.computing) {
                (Some(e), _) => e.clone(),
                (None, true) => "demodulating…".into(),
                _ => "Set BR and Carrier".into(),
            };
            p.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                msg,
                egui::FontId::proportional(12.0),
                Color32::LIGHT_GRAY,
            );
            return;
        };
        let dt = ui.input(|i| f64::from(i.stable_dt).min(0.1));
        let wrap = if r.params.non_stop {
            0
        } else {
            r.pass_starts.last().copied().unwrap_or(0)
        };
        let (a, b) = self.visible(r.symbols.len(), dt, wrap);
        let mut child = ui.new_child(
            egui::UiBuilder::new()
                .max_rect(rect)
                .layout(egui::Layout::top_down(egui::Align::Min)),
        );
        match self.display {
            Display::Eye => self.eye(&mut child, &r, rect.size()),
            _ => self.constellation(&mut child, &r, (a, b), rect),
        }
    }

    /// `true` when the plane shows the ISD training symbols.
    fn isd_view(&self) -> bool {
        self.isd.show && self.isd.view.after.len() > 1
    }

    /// Points of the plane for symbols `[a, b)` (cached by key).
    fn points(&mut self, r: &DemodResult, (a, b): (usize, usize)) -> Arc<[Complex32]> {
        let key = (
            self.result_gen,
            a,
            b,
            self.relative,
            self.isd.generation,
            self.isd.show_after,
            self.isd_view(),
        );
        if self.cache.points_key == Some(key) {
            return self.cache.points.clone();
        }
        let pts: Arc<[Complex32]> = if self.isd_view() {
            // The corrector's corrected / original training symbols.
            if self.isd.show_after {
                self.isd.view.after.clone().into()
            } else {
                self.isd
                    .session
                    .as_ref()
                    .map_or_else(|| Arc::from(Vec::new()), |s| s.before().into())
            }
        } else {
            let s = &r.symbols[a.min(r.symbols.len())..b.min(r.symbols.len())];
            if self.relative {
                phaseplane::relative(s).into()
            } else {
                s.iter().map(|x| x.z).collect()
            }
        };
        self.cache.points_key = Some(key);
        self.cache.points = pts.clone();
        pts
    }

    fn constellation(
        &mut self,
        ui: &mut egui::Ui,
        r: &DemodResult,
        (a, b): (usize, usize),
        rect: Rect,
    ) {
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0.0, Color32::BLACK);
        let base = if r.constellation.kind().is_qam() {
            1.7
        } else {
            1.6
        };
        // Image scale (scroll bar): ×0.25 … ×4.
        let range = base * 4f32.powf((self.scale_pos as f32 / 0.9 - 0.5) * 2.0);
        let to_screen = |z: Complex32| {
            Pos2::new(
                rect.center().x + z.re / range * rect.width() / 2.0,
                rect.center().y - z.im / range * rect.height() / 2.0,
            )
        };
        let pts = self.points(r, (a, b));
        match self.display {
            Display::Points | Display::Angles if self.point_style.style != PointStyle::Density => {
                // P-61: the symbols as shapes, the last MAX_POINT_SHAPES of the shown ones.
                let angles = self.display == Display::Angles;
                let from = pts.len().saturating_sub(MAX_POINT_SHAPES);
                let shown: Vec<Complex32> = pts[from..]
                    .iter()
                    .map(|z| {
                        if angles && z.norm() > 0.0 {
                            z / z.norm()
                        } else {
                            *z
                        }
                    })
                    .collect();
                crate::point_style::draw_points(
                    &painter,
                    rect,
                    range,
                    &shown,
                    self.point_style,
                    Color32::from_rgb(200, 255, 120),
                    // Already the latest MAX_POINT_SHAPES.
                    usize::MAX,
                );
            }
            Display::Points | Display::Angles => {
                let key: TexKey = (
                    a,
                    b,
                    self.relative,
                    (self.brightness * 100.0) as u32 ^ range.to_bits(),
                    self.display == Display::Angles,
                    self.result_gen,
                    self.isd.generation,
                    self.isd.show_after,
                    self.isd_view(),
                );
                if self.tex_key != Some(key) || self.texture.is_none() {
                    let pts: Vec<Complex32> = if self.display == Display::Angles {
                        pts.iter()
                            .map(|z| if z.norm() > 0.0 { z / z.norm() } else { *z })
                            .collect()
                    } else {
                        pts.to_vec()
                    };
                    let img = density_image(&pts, range, TEX, self.brightness);
                    match &mut self.texture {
                        Some(t) => t.set(img, egui::TextureOptions::NEAREST),
                        None => {
                            self.texture = Some(ui.ctx().load_texture(
                                format!("pp_{}", self.id),
                                img,
                                egui::TextureOptions::NEAREST,
                            ))
                        }
                    }
                    self.tex_key = Some(key);
                }
                if let Some(t) = &self.texture {
                    painter.image(
                        t.id(),
                        rect,
                        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                        Color32::WHITE,
                    );
                }
            }
            Display::Transitions => {
                let n = pts.len();
                let from = n.saturating_sub(MAX_SEGMENTS);
                let alpha = (40.0 * self.brightness).clamp(8.0, 255.0) as u8;
                let st = Stroke::new(1.0, Color32::from_rgba_unmultiplied(80, 230, 80, alpha));
                for w in pts[from..].windows(2) {
                    painter.line_segment([to_screen(w[0]), to_screen(w[1])], st);
                }
                for z in &pts[from..] {
                    painter.circle_filled(to_screen(*z), 1.5, Color32::from_rgb(200, 255, 120));
                }
            }
            Display::Trajectory => {
                let tn = r.trajectory.len() / TRAJ_PTS;
                let (a2, b2) = (a.min(tn), b.min(tn));
                let from = b2.saturating_sub(MAX_SEGMENTS / 2).max(a2);
                let path: Vec<Pos2> = r.trajectory[from * TRAJ_PTS..b2 * TRAJ_PTS]
                    .iter()
                    .map(|z| to_screen(*z))
                    .collect();
                let alpha = (50.0 * self.brightness).clamp(8.0, 255.0) as u8;
                if path.len() > 1 {
                    painter.add(egui::Shape::line(
                        path,
                        Stroke::new(1.0, Color32::from_rgba_unmultiplied(80, 230, 80, alpha)),
                    ));
                }
                for s in &r.symbols[from.min(r.symbols.len())..b2.min(r.symbols.len())] {
                    painter.circle_filled(to_screen(s.z), 1.5, Color32::from_rgb(200, 255, 120));
                }
            }
            Display::Eye => {}
        }
        // Vectors of dem: the decision vectors (reference points).
        if self.vectors && !self.relative {
            for p in r.constellation.points() {
                painter.line_segment(
                    [rect.center(), to_screen(*p)],
                    Stroke::new(1.0, Color32::from_rgb(90, 160, 255)),
                );
                painter.circle_stroke(to_screen(*p), 3.0, Stroke::new(1.0, RED));
            }
        }
        painter.text(
            rect.left_top() + Vec2::new(4.0, 3.0),
            egui::Align2::LEFT_TOP,
            self.plane_label(r),
            egui::FontId::proportional(11.0),
            Color32::from_gray(150),
        );
    }

    fn eye(&self, ui: &mut egui::Ui, r: &DemodResult, size: Vec2) {
        let traces = r.eye_traces(MAX_EYE);
        let half = size.y / 2.0 - 2.0;
        ui.vertical(|ui| {
            // Readable on the white plot of the light theme too (U-12).
            let trace_c = crate::ui_kit::plot_ink(
                ui.visuals(),
                Color32::from_rgba_unmultiplied(80, 230, 80, 40),
            );
            for (label, f) in [("I", 0usize), ("Q", 1usize)] {
                Plot::new(("pp_eye", self.id, f))
                    .width(size.x)
                    .height(half)
                    .allow_drag(false)
                    .allow_zoom(false)
                    .allow_scroll(false)
                    .show_axes([false, false])
                    .show(ui, |pu| {
                        for t in &traces {
                            let pts: PlotPoints<'_> = t
                                .iter()
                                .enumerate()
                                .map(|(i, z)| {
                                    let x = i as f64 / TRAJ_PTS as f64 - 1.0;
                                    [x, f64::from(if f == 0 { z.re } else { z.im })]
                                })
                                .collect();
                            pu.line(Line::new(label, pts).color(trace_c).width(1.0));
                        }
                    });
            }
        });
    }

    /// The group Carrier / BR / n-Ary / … │ PLL / AutoReset / … (spec §5.3 item 2).
    fn params_group(&mut self, ui: &mut egui::Ui) {
        egui::Frame::group(ui.style())
            .inner_margin(egui::Margin::symmetric(6, 4))
            .show(ui, |ui| {
                ui.set_height(PLANE - 10.0);
                ui.horizontal_top(|ui| {
                    ui.vertical(|ui| {
                        ui.set_width(170.0);
                        let (shown_fc, shown_br) = self.shown_carrier_br();
                        // Read-only while a run shows the tracked values: a focus change must
                        // not commit a value frozen at the moment of the click.
                        let editable = !self.track_run;
                        ui.horizontal(|ui| {
                            let mut fc = shown_fc;
                            let (ch, r) = ui
                                .add_enabled_ui(editable, |ui| {
                                    ui_kit::num_field(
                                        ui,
                                        ("pp_fc", self.id),
                                        &mut fc,
                                        |v| fmt_freq(v, HZ_DEC),
                                        80.0,
                                        false,
                                    )
                                })
                                .inner;
                            r.on_hover_text(
                                "Carrier, Hz (copied from Sc when the window opens). While \
                                 running it follows the carrier PLL (read-only; Break to edit); \
                                 the last value stays",
                            );
                            if ch {
                                self.params.carrier = fc;
                                self.isd_cb = None;
                            }
                            ui.label("Carrier");
                        });
                        ui.horizontal(|ui| {
                            let mut br = shown_br;
                            let (ch, r) = ui
                                .add_enabled_ui(editable, |ui| {
                                    ui_kit::num_field(
                                        ui,
                                        ("pp_br", self.id),
                                        &mut br,
                                        |v| fmt_freq(v, HZ_DEC_FINE),
                                        80.0,
                                        false,
                                    )
                                })
                                .inner;
                            r.on_hover_text(
                                "BR, Bd (copied from Br when the window opens). While running \
                                 with Synch BR it follows the clock loop (read-only; Break to \
                                 edit); the last value stays",
                            );
                            if ch && br > 0.0 {
                                self.params.br = br;
                                self.isd_cb = None;
                            }
                            ui.label("BR");
                        });
                        ui.horizontal(|ui| {
                            self.n_ary_combo(ui);
                            ui.label("n-Ary");
                        });
                        ui.checkbox(&mut self.params.clock_recovery, "Synch BR")
                            .on_hover_text("Clock (symbol timing) synchronization (P-13)");
                        if ui
                            .checkbox(&mut self.continuous, "NonStop")
                            .on_hover_text("Continuous: loop the display, demodulate two passes")
                            .changed()
                        {
                            self.params.passes = if self.continuous { 2 } else { 1 };
                        }
                        let mut rrc = self.params.rrc.is_some();
                        let mut a = self.params.rrc.unwrap_or(DEFAULT_RRC_ALPHA);
                        ui.checkbox(&mut rrc, "RRC filter");
                        ui.horizontal(|ui| {
                            ui.spacing_mut().slider_width = 110.0;
                            ui.add_enabled(
                                rrc,
                                egui::Slider::new(&mut a, 0.05..=1.0).show_value(false),
                            )
                            .on_hover_text("RRC roll-off α (P-14)");
                            ui.label(RichText::new(format!("{a:.2}")).weak());
                        });
                        self.params.rrc = rrc.then_some(a);
                        self.eq_controls(ui);
                    });
                    ui.vertical(|ui| {
                        group(ui, "PLL", |ui| {
                            // SA 6.2.6.3's fourth button, `Hard` (undocumented in SA's help;
                            // described by a user, GitHub #27): the widest loop.
                            for (s, l, tip) in [
                                (
                                    PllSpeed::Slow,
                                    "Slow",
                                    "Narrow loops (carrier B_n·T 0.002, clock 0.001): precise, \
                                     slow to acquire; makes almost no effort to follow the \
                                     signal and does not run away on strong differences \
                                     (SA help, 6.0.4.8)",
                                ),
                                (
                                    PllSpeed::Medium,
                                    "Medium",
                                    "Carrier B_n·T 0.01, clock 0.004",
                                ),
                                (
                                    PllSpeed::Fast,
                                    "Quick",
                                    "Wide loops (carrier B_n·T 0.04, at most 50 Hz once \
                                     locked; clock 0.01): fast acquisition, follows \
                                     Doppler; noisier estimates",
                                ),
                                (
                                    PllSpeed::Hard,
                                    "Hard",
                                    "Widest loops (carrier B_n·T 0.16, 4× Quick as in SA, at \
                                     most 100 Hz; clock 0.02): follows a fast frequency \
                                     drift but passes the most noise into the phase",
                                ),
                            ] {
                                ui.radio_value(&mut self.params.pll, s, l)
                                    .on_hover_text(tip);
                            }
                            self.carrier_range_ui(ui);
                        })
                        .on_hover_text(
                            "Time constant of the carrier PLL, the clock loop and the AGC. The \
                             initial carrier comes from the X^N line (AFC) in every mode.",
                        );
                        // P-19 mapping: NonStop = continuous (two passes), AutoReset = reset
                        // of the generators and the PLL before every pass.
                        if !self.continuous {
                            self.params.non_stop = false;
                        }
                        ui.add_enabled(
                            self.continuous,
                            egui::Checkbox::new(&mut self.params.non_stop, "AutoReset"),
                        )
                        .on_hover_text(
                            "Reset the generators and the PLL at the end of the file, before the \
                             next pass (large Doppler, P-19)",
                        )
                        .on_disabled_hover_text(
                            "Works with NonStop only: without NonStop there is no next pass to \
                             reset for",
                        );
                        let mut tr = self.display == Display::Transitions;
                        if ui
                            .checkbox(&mut tr, "Transitions")
                            .on_hover_text("Show the transitions between the points (P-15)")
                            .changed()
                        {
                            self.display = if tr {
                                Display::Transitions
                            } else {
                                Display::Points
                            };
                            self.tex_key = None;
                        }
                        ui.checkbox(&mut self.life, "Life")
                            .on_hover_text("Dynamic display: Start plays the symbols back (P-18)");
                        ui.horizontal(|ui| {
                            let mut d = u8::from(self.relative);
                            egui::ComboBox::from_id_salt(("pp_diff", self.id))
                                .width(36.0)
                                .selected_text(d.to_string())
                                .show_ui(ui, |ui| {
                                    ui.selectable_value(&mut d, 0, "0")
                                        .on_hover_text("Absolute");
                                    ui.selectable_value(&mut d, 1, "1")
                                        .on_hover_text("First phase difference (DPSK, π/4-DQPSK)");
                                    for k in ["2", "3"] {
                                        ui.add_enabled(false, egui::Button::selectable(false, k))
                                            .on_disabled_hover_text(
                                                "Second / third difference: not available",
                                            );
                                    }
                                });
                            if (d == 1) != self.relative {
                                self.relative = d == 1;
                                self.tex_key = None;
                            }
                            ui.label("Diff");
                        });
                        ui.menu_button("More ▾", |ui| {
                            ui.checkbox(&mut self.params.afc, "AFC")
                                .on_hover_text("Coarse carrier acquisition from the X^M line");
                            ui.horizontal(|ui| {
                                ui.label("Offset");
                                for (m, l) in [
                                    (OffsetMode::Off, "off"),
                                    (OffsetMode::On, "OQPSK"),
                                    (OffsetMode::Auto, "auto"),
                                ] {
                                    ui.selectable_value(&mut self.params.offset, m, l);
                                }
                            });
                        });
                    });
                });
            });
    }

    fn n_ary_combo(&mut self, ui: &mut egui::Ui) {
        let text = if self.params.kind == ConstellationKind::Psk {
            self.params.n_ary.to_string()
        } else {
            self.params.kind.name().to_string()
        };
        egui::ComboBox::from_id_salt(("pp_nary", self.id))
            .width(80.0)
            .selected_text(text)
            .show_ui(ui, |ui| {
                for n in [1u32, 2, 3, 4, 5, 6, 7, 8, 16, 32] {
                    if ui
                        .selectable_label(
                            self.params.kind == ConstellationKind::Psk && self.params.n_ary == n,
                            n.to_string(),
                        )
                        .clicked()
                    {
                        self.params.kind = ConstellationKind::Psk;
                        self.params.n_ary = n;
                    }
                }
                ui.horizontal(|ui| {
                    ui.label("any");
                    if ui
                        .add(
                            crate::ui_kit::NumDrag::new(&mut self.params.n_ary)
                                .range(1..=phaseplane::MAX_N_ARY),
                        )
                        .changed()
                    {
                        self.params.kind = ConstellationKind::Psk;
                    }
                });
                ui.separator();
                for k in ConstellationKind::ALL
                    .into_iter()
                    .filter(|k| *k != ConstellationKind::Psk)
                {
                    ui.selectable_value(&mut self.params.kind, k, k.name());
                }
            })
            .response
            .on_hover_text("n-Ary 1…32 (1 = carrier PLL off); QAM / π/4-DQPSK below (P-10, P-25)");
    }

    /// `Range, Hz` of the PLL group: the carrier range (#27), 0 = auto.
    fn carrier_range_ui(&mut self, ui: &mut egui::Ui) {
        let auto =
            phaseplane::auto_carrier_range(self.params.kind, self.params.n_ary) * self.params.br;
        ui.horizontal(|ui| {
            ui.label("Range, Hz");
            ui.add(
                crate::ui_kit::NumDrag::new(&mut self.params.carrier_range)
                    .range(0.0..=1.0e6)
                    .speed(1.0)
                    .max_decimals(1)
                    .custom_formatter(|v, _| {
                        if v > 0.0 {
                            format!("{v:.1}")
                        } else {
                            "auto".to_owned()
                        }
                    }),
            )
            .on_hover_text(format!(
                "Carrier range: neither the AFC nor the carrier PLL moves the carrier more \
                 than this from the entered value; a PSK loop that locked and then stays \
                 unlocked drifts back towards the AFC's carrier. An entered range (the \
                 carrier is known) keeps Quick / Hard narrow from the start instead of a wide \
                 search: enter about twice the uncertainty of the carrier (a pull-in within \
                 half the range is free). 0 = auto: inside the first false-lock point Br/M \
                 (here ±{auto:.1} Hz)"
            ));
        });
    }

    /// S/N, Angles, Vectors of dem, Output Dem as, the four sliders, progress.
    fn right_area(&mut self, ui: &mut egui::Ui) {
        ui.vertical(|ui| {
            ui.set_width(300.0);
            ui.horizontal(|ui| {
                let snr = self.result.as_ref().map_or(0.0, |r| r.stats.snr_db);
                ui.label(RichText::new(format!("{snr:.4}")).strong())
                    .on_hover_text("Relative S/N (P-20), dB");

                if let Some(r) = &self.result
                    && (r.params.offset == OffsetMode::On
                        || r.offset_detection.is_some_and(|d| d.offset))
                {
                    let unsure = r.offset_detection.is_some_and(|d| d.confidence < 0.5);
                    ui.label(
                        RichText::new(if unsure {
                            "Offset mode detected (uncertain)"
                        } else {
                            "Offset mode detected"
                        })
                        .color(Color32::from_rgb(40, 90, 230)),
                    );
                }
            });
            if let Some(h) = self.isd_hint_text() {
                ui.label(
                    RichText::new(h)
                        .small()
                        .color(Color32::from_rgb(190, 120, 20)),
                )
                .on_hover_text(
                    "The clock is known but the carrier does not lock and the constellation is \
                     near the noise cloud: intersymbol distortion of the channel. In the ISD \
                     corrector above set Mode X^N, N = 4, 8 or 12 and press Auto a few times, \
                     then Start (SA article item101: QAM-16 at the 12th degree).",
                );
            }
            ui.horizontal(|ui| {
                let mut ang = self.display == Display::Angles;
                if ui
                    .checkbox(&mut ang, "Angles")
                    .on_hover_text(
                        "Angle measurement: histogram of the angles in the upper graph (P-17)",
                    )
                    .changed()
                {
                    self.display = if ang {
                        Display::Angles
                    } else {
                        Display::Points
                    };
                    self.tex_key = None;
                }
                ui.checkbox(&mut self.vectors, "Vectors of dem")
                    .on_hover_text("Draw the decision vectors of the demodulator");
            });
            ui.horizontal(|ui| {
                ui.checkbox(&mut self.show_bits, "Output Dem as")
                    .on_hover_text(
                        "Bit stream to the output window (P-21); popup there: Copy / Save",
                    );
                egui::ComboBox::from_id_salt(("pp_fmt", self.id))
                    .width(90.0)
                    .selected_text(self.bit_format.label())
                    .show_ui(ui, |ui| {
                        for f in BitFormat::ALL {
                            ui.selectable_value(&mut self.bit_format, f, f.label());
                        }
                    });
            });
            ui.spacing_mut().slider_width = 170.0;
            ui.horizontal(|ui| {
                ui.add(
                    egui::Slider::new(&mut self.params.phase_offset_deg, -180.0..=180.0)
                        .show_value(false),
                )
                .on_hover_text("Fine phase: rotation of the constellation, degrees");
                ui.label(format!("Trimming {:.0}", self.params.phase_offset_deg));
            });
            ui.horizontal(|ui| {
                ui.add(
                    egui::Slider::new(&mut self.params.timing_offset, -1.0..=1.0).show_value(false),
                )
                .on_hover_text(
                    "Delay: the sampling instant within the symbol (clock phase), in symbols \
                     (the only timing without Synch BR)",
                );
                ui.label(format!("Delay {:.3}", self.params.timing_offset));
            });
            ui.horizontal(|ui| {
                ui.add(
                    egui::Slider::new(&mut self.tail, 10..=200_000)
                        .logarithmic(true)
                        .show_value(false),
                )
                .on_hover_text("Points of the dynamic display (tail)");
                ui.label(format!("Points... {}", self.tail));
            });
            ui.horizontal(|ui| {
                ui.add(
                    egui::Slider::new(&mut self.brightness, 0.1..=8.0)
                        .logarithmic(true)
                        .show_value(false),
                )
                .on_hover_text("Brightness of the points");
                ui.label(format!("Contrast {:.0}", self.brightness * CONTRAST_SCALE));
            });
            self.speed_slider(ui);
            let n = self.result.as_ref().map_or(0, |r| r.symbols.len()).max(1);
            let frac = if self.computing {
                0.0
            } else {
                (self.pos / n as f64).clamp(0.0, 1.0) as f32
            };
            let mut bar = egui::ProgressBar::new(frac)
                .desired_width(240.0)
                .corner_radius(0.0)
                .desired_height(12.0)
                .animate(self.computing);
            // The position of the run in the record (P-41).
            if let Some(t) = self.position_secs() {
                bar = bar.text(
                    RichText::new(format!(
                        "{t:.3} s{}",
                        if self.paused { "  (paused)" } else { "" }
                    ))
                    .size(10.0),
                );
            }
            ui.add(bar)
                .on_hover_text("Position of the run in the record (P-41)");
            self.eq_panel(ui);
        });
    }

    fn buttons(
        &mut self,
        ui: &mut egui::Ui,
        docs: &[(DocId, String)],
        actions: &mut Vec<PpAction>,
    ) {
        ui.vertical(|ui| {
            ui.set_width(BUTTON_W + 4.0);
            ui.add_space(20.0);
            let running = self.playing || self.computing;
            // One width for the whole column; labels on one line.
            let bsize = Vec2::new(BUTTON_W, 22.0);
            let start = ui
                .add(egui::Button::new(if running { "Break" } else { "Start" }).min_size(bsize))
                .on_hover_text(
                    "Start: demodulate and (with Life) play the symbols back; Break stops",
                );
            crate::tour::anchor(ui, "pp:start", start.rect);
            if start.clicked() {
                if running {
                    // Break: stop the playback and cancel a running demodulation.
                    self.press_break(actions);
                } else {
                    self.press_start();
                }
            }
            self.pause_button(ui, bsize);
            if ui
                .add(egui::Button::new("Clear").min_size(bsize))
                .on_hover_text("Erase the display")
                .clicked()
            {
                self.erase_from = self.pos as usize;
                self.tex_key = None;
            }
            ui.add_space(6.0);
            self.segment_buttons(ui, bsize, actions);
            ui.add_space(6.0);
            egui::containers::menu::MenuButton::from_button(
                egui::Button::new("LoadFile").min_size(bsize),
            )
            .ui(ui, |ui| {
                ui.label(RichText::new("SA - select file for PhasePlane").strong());
                ui.separator();
                for (id, t) in docs {
                    if ui
                        .selectable_label(*id == self.doc, format!("{t}  {id}"))
                        .clicked()
                    {
                        if *id != self.doc {
                            actions.push(PpAction::LoadDoc(*id));
                        }
                        ui.close();
                    }
                }
            })
            .0
            .on_hover_text("Load another open signal into this window (P-23)");
        });
    }

    /// SA's status bar: `F = …` (or the cursor read-out of the upper graph) and the file
    /// name. The other figures (Br, MER, EVM, locks P-20, AFC) are in its tooltip; the
    /// demodulator's warnings go to the output window.
    fn status_bar(&mut self, ui: &mut egui::Ui) {
        ui.separator();
        let details = match &self.result {
            Some(r) => {
                let st = &r.stats;
                let lock = |b: bool| if b { "locked" } else { "NOT locked" };
                let mut t = format!(
                    "Br = {:.4} Bd\n{}, EVM {:.2} %, S/N {:.2} dB\ncarrier {} \
                     ({:.2})\nclock {} ({:.1} dB)\nsymbols {}",
                    st.tracked_br,
                    mer_text(st.mer_db, st.mer_floor),
                    st.evm_pct,
                    st.snr_db,
                    lock(st.carrier_locked),
                    st.carrier_lock,
                    lock(st.clock_locked),
                    st.clock_lock_db,
                    st.symbols
                );
                // QAM: the cluster test of the lock (P-25).
                if r.constellation.kind().is_qam() && st.cluster.is_finite() {
                    t.push_str(&format!("\nclusters {:.2}", st.cluster));
                    if st.cluster < phaseplane::cluster_lock_threshold(r.constellation.kind()) {
                        t.push_str(" (not resolved)");
                    }
                }
                if let Some(f) = st.afc_offset_hz {
                    t.push_str(&format!("\nAFC {} Hz", fmt_freq_signed(f, HZ_DEC_FINE)));
                }
                if let Some(sh) = st.residual_carrier_share {
                    t.push_str(&residual_text(sh));
                }
                if r.truncated {
                    t.push_str("\nonly the first symbols are stored");
                }
                if let Some(e) = &r.eq {
                    t.push('\n');
                    t.push_str(&eq_ui::eq_summary(e));
                }
                t
            }
            None => "no result yet".into(),
        };
        let f = if self.hover.is_empty() {
            self.result.as_ref().map_or("F = -".into(), |r| {
                format!("F = {}", fmt_freq(r.stats.final_carrier_hz, HZ_DEC))
            })
        } else {
            self.hover.clone()
        };
        let mut name = self.doc_title.clone();
        if let Some(s) = &self.status {
            name = format!("{name}   ({s})");
        }
        let resp = ui
            .horizontal(|ui| {
                let field = |ui: &mut egui::Ui, t: String, w: f32| {
                    egui::Frame::new()
                        .fill(ui.visuals().extreme_bg_color)
                        .inner_margin(egui::Margin::symmetric(6, 1))
                        .show(ui, |ui| {
                            ui.set_min_width(w);
                            // Not selectable: a selectable label takes the hover from the
                            // bar, so the details would not show over the texts (U-36).
                            ui.add(
                                egui::Label::new(RichText::new(t).monospace().size(11.0))
                                    .selectable(false),
                            );
                        });
                };
                field(ui, f, 200.0);
                let w = ui.available_width() - 20.0;
                field(ui, name, w);
            })
            .response;
        // The figures are shown only here: details, not a tooltip (U-36).
        crate::tooltips::details_text_on_hover(&resp, details);
    }

    // ---------------------------------------------------------------- bits / angles

    fn angle_hist(
        &mut self,
        r: &DemodResult,
        (a, b): (usize, usize),
    ) -> (phaseplane::AngleHistogram, Vec<f64>) {
        let key = (self.result_gen, a, b, self.relative);
        if self.cache.hist_key != Some(key) || self.cache.hist.is_none() {
            let n = b.min(r.symbols.len());
            let s = &r.symbols[a.min(n)..n];
            let ang: Vec<f32> = if self.relative {
                phaseplane::relative(s)
                    .iter()
                    .map(|z| z.im.atan2(z.re).to_degrees())
                    .collect()
            } else {
                s.iter()
                    .map(|x| x.z.im.atan2(x.z.re).to_degrees())
                    .collect()
            };
            let h = phaseplane::histogram(&ang, 500);
            let pk = h.peaks(0.03, 3);
            self.cache.hist = Some((h, pk));
            self.cache.hist_key = Some(key);
        }
        self.cache.hist.clone().expect("just computed")
    }

    /// Bit-panel text, cached per (result, format, differential, Swap I/Q).
    fn cached_bit_text(&mut self, r: &DemodResult) -> String {
        let key = (
            self.result_gen,
            self.bit_format,
            self.differential,
            self.swap_iq,
        );
        if self.cache.bits_key != Some(key) {
            self.cache.bits_text = self.bit_text(r, BITS_SHOWN);
            self.cache.bits_key = Some(key);
        }
        self.cache.bits_text.clone()
    }

    /// Symbol indices for the bit output (Swap I/Q applied), at most `max_symbols`.
    fn bit_indices(&self, r: &DemodResult, max_symbols: usize) -> Vec<u32> {
        let idx: Vec<u32> = r
            .symbols
            .iter()
            .take(max_symbols)
            .map(|s| u32::from(s.index))
            .collect();
        if self.swap_iq {
            phaseplane::bits::swap_iq(&idx, &r.constellation)
        } else {
            idx
        }
    }

    /// Bit stream text (at most `max` characters, computed only from the symbols needed);
    /// bytes are shown as HEX.
    pub fn bit_text(&self, r: &DemodResult, max: usize) -> String {
        let fmt = if self.bit_format == BitFormat::Bytes {
            BitFormat::Hex
        } else {
            self.bit_format
        };
        let c = &r.constellation;
        let bps = c.bits_per_symbol().max(1) as usize;
        // Characters per symbol: bits → bps, HEX → 3 per 8 bits, code map → 1.
        let need = match fmt {
            BitFormat::Bits => max / bps + 2,
            BitFormat::Hex | BitFormat::Bytes => (max / 3 + 1) * 8 / bps + 2,
            BitFormat::Symbols => max + 2,
        };
        let idx = self.bit_indices(r, need);
        let bits = phaseplane::bits::symbol_bits(&idx, c, self.differential);
        if bits.is_empty() && fmt != BitFormat::Symbols {
            return "(no bit labels for this constellation — use the code map)".into();
        }
        let codes = phaseplane::bits::symbol_codes(&idx, c, self.differential);
        let v = phaseplane::bits::format_for(c, &bits, &codes, fmt);
        String::from_utf8_lossy(&v[..v.len().min(max)]).into_owned()
    }

    /// Bytes to write for "Save…" (E-3).
    pub fn bit_file(&self) -> Option<Vec<u8>> {
        let r = self.result.as_ref()?;
        let c = &r.constellation;
        let idx = self.bit_indices(r, usize::MAX);
        let bits = phaseplane::bits::symbol_bits(&idx, c, self.differential);
        let codes = phaseplane::bits::symbol_codes(&idx, c, self.differential);
        Some(phaseplane::bits::format_for(
            c,
            &bits,
            &codes,
            self.bit_format,
        ))
    }
}

/// The ISD `Mode` group's radios (P-31): `[AM on, X^N on]`, the X^N radio's label and its
/// tooltip. With both criteria combined (`More ▾`) the X^N radio stays on and reads
/// `X^N + AM` (the graph is the X^N one), so exactly one radio is always on.
pub fn mode_radios(p: &IsdParams) -> ([bool; 2], &'static str, &'static str) {
    if p.am && p.xn {
        (
            [false, true],
            "X^N + AM",
            "Criterion AM and X^N together (More ▾): both criteria; the graph shows X^N",
        )
    } else {
        (
            // Neither set counts as AM (the corrector's rule).
            [!p.xn, p.xn],
            "X^N",
            "The N-th power of the signal: its line at N·Carrier",
        )
    }
}

/// A titled group box (SA's `Mode`, `N`, `Blocks`, `PLL`).
fn group(ui: &mut egui::Ui, title: &str, add: impl FnOnce(&mut egui::Ui)) -> egui::Response {
    egui::Frame::group(ui.style())
        .inner_margin(egui::Margin::symmetric(5, 2))
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 1.0;
            ui.label(RichText::new(title).strong().size(12.0));
            add(ui);
        })
        .response
}

/// Density heatmap (P-25) of `pts` within `±range` as a `size × size` image: counts are
/// log-scaled (brightness multiplies them), green → yellow → white like SA's points.
pub fn density_image(
    pts: &[Complex32],
    range: f32,
    size: usize,
    brightness: f32,
) -> egui::ColorImage {
    let mut counts = vec![0u32; size * size];
    let s = size as f32;
    for z in pts {
        let x = ((z.re / range + 1.0) * 0.5 * s).floor();
        let y = ((1.0 - z.im / range) * 0.5 * s).floor();
        if x >= 0.0 && y >= 0.0 && x < s && y < s {
            counts[y as usize * size + x as usize] += 1;
        }
    }
    // The reference count: the 99th percentile of the occupied pixels, so that a few hot
    // pixels do not darken the rest and a long accumulation does not paint every pixel the
    // noise ever touched as bright as the clusters (GitHub #26: a solid disc instead of the
    // 8 clusters of PSK-8). Square-root scale: a sparse live view (one point per pixel) is
    // bright, the clusters of an accumulated run stand out of their dim fringes.
    let mut occ: Vec<u32> = counts.iter().copied().filter(|&c| c > 0).collect();
    let reference = if occ.is_empty() {
        1.0
    } else {
        let k = ((occ.len() - 1) as f64 * 0.99).round() as usize;
        *occ.select_nth_unstable(k).1 as f32
    };
    let gain = brightness.max(1e-3) / reference.max(1.0);
    let pixels = counts
        .iter()
        .map(|&c| {
            if c == 0 {
                Color32::from_rgba_unmultiplied(0, 0, 0, 0)
            } else {
                let t = (c as f32 * gain).sqrt().clamp(0.06, 1.0);
                if t < 0.6 {
                    let u = t / 0.6;
                    Color32::from_rgb((u * 120.0) as u8, (90.0 + u * 165.0) as u8, 0)
                } else {
                    let u = (t - 0.6) / 0.4;
                    Color32::from_rgb((120.0 + u * 135.0) as u8, 255, (u * 220.0) as u8)
                }
            }
        })
        .collect();
    egui::ColorImage::new([size, size], pixels)
}

/// The status line of a removed residual carrier (P-12 follow-up): its share of the
/// symbols' power; the MER above is that of the modulation without it.
fn residual_text(share: f64) -> String {
    format!(
        "\nResidual carrier removed ({:.1} %): MER without it",
        100.0 * share
    )
}

/// The MER of the status-bar tooltip (P-20): at the floor of the decision-free estimate
/// (`mer_floor`: noise, or no constellation found) `MER — (no constellation found)`
/// instead of a measured-looking value.
fn mer_text(mer_db: f64, mer_floor: bool) -> String {
    if mer_floor {
        "MER — (no constellation found)".into()
    } else {
        format!("MER {mer_db:.2} dB")
    }
}

/// Default position of the upper graph's gain bar ([`GraphScale`]): the gain 1, the
/// strongest line of the view at [`GraphScale::TOP_FRAC`] of the height.
const SP_SCALE_DEFAULT: f64 = 0.45;
/// Largest position of the gain bar (thumb at the bottom: the smallest gain).
const SP_SCALE_MAX: f64 = 0.9;

/// Vertical scale of an upper-graph spectrum (AM, X^N, the corrector's; GitHub #44, as in
/// SA): the noise floor of the view sits at the bottom edge and the gain bar stretches the
/// trace upwards from it.
///
/// * Floor: the median of the finite dB values of the view (robust: a deep null or `-inf`
///   bin does not pull it down, the lines do not lift it). The noise (or the AM envelope's
///   continuum) sits at the bottom; the half of it under the median clamps to the baseline.
///   "Spectrum of the signal" uses the 10th percentile ([`Self::FLOOR_Q_SIGNAL`]): the
///   signal's hump fills most of its band, so the median would lie on the hump's top.
/// * Height: at gain 1 (the default position) the full height is
///   `max(max − floor, MIN_SPAN_DB) / TOP_FRAC` dB: a line more than [`Self::MIN_SPAN_DB`]
///   above the floor reaches [`Self::TOP_FRAC`] of the height, a weaker line (or plain
///   noise) stays proportionally lower and is not stretched to the top. The gain is
///   `4^((SP_SCALE_DEFAULT − pos) / SP_SCALE_DEFAULT)`: ×4 with the thumb at the top, ×¼ at
///   the bottom; dragging the thumb up raises the lines about the fixed baseline, a line
///   above the top edge is clipped there.
/// * A flat view uses the [`Self::MIN_SPAN_DB`] span: no division by zero, the trace lies
///   at the bottom.
#[derive(Debug, Clone, Copy, PartialEq)]
struct GraphScale {
    /// dB at the bottom edge (the noise floor).
    floor: f32,
    /// dB per full plot height.
    span: f32,
}

impl GraphScale {
    /// Height fraction of the view's maximum at the default gain (when it is at least
    /// [`Self::MIN_SPAN_DB`] above the floor).
    const TOP_FRAC: f32 = 0.85;
    /// Smallest max − floor used for the scale (dB): at the default gain a line this far
    /// above the floor reaches [`Self::TOP_FRAC`] of the height.
    const MIN_SPAN_DB: f32 = 20.0;
    /// Margins of the trace inside the plot (pixels): the floor sits `BOTTOM_PX` above the
    /// bottom edge, a clipped line stops `TOP_PX` under the top.
    const BOTTOM_PX: f32 = 3.0;
    const TOP_PX: f32 = 2.0;

    /// Floor quantile of the AM / X^N / corrector spectra (the median).
    const FLOOR_Q: f64 = 0.5;
    /// Floor quantile of "Spectrum of the signal" (the 10th percentile).
    const FLOOR_Q_SIGNAL: f64 = 0.1;

    /// The scale of the visible dB values `db` at the gain bar position `pos`, floor at the
    /// median ([`Self::FLOOR_Q`]). The window passes the quantile per source.
    #[cfg(test)]
    fn new(db: &[f32], pos: f64) -> Self {
        Self::with_floor(db, pos, Self::FLOOR_Q)
    }

    /// As [`Self::new`] with the floor at quantile `q` (0…1) of the finite values.
    fn with_floor(db: &[f32], pos: f64, q: f64) -> Self {
        let mut v: Vec<f32> = db.iter().copied().filter(|x| x.is_finite()).collect();
        if v.is_empty() {
            return Self {
                floor: 0.0,
                span: Self::MIN_SPAN_DB / Self::TOP_FRAC,
            };
        }
        let max = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let k = ((v.len() as f64 * q.clamp(0.0, 1.0)) as usize).min(v.len() - 1);
        let (_, floor, _) = v.select_nth_unstable_by(k, f32::total_cmp);
        let floor = *floor;
        let pos = if pos.is_finite() {
            pos.clamp(0.0, SP_SCALE_MAX)
        } else {
            SP_SCALE_DEFAULT
        };
        let gain = 4f64.powf((SP_SCALE_DEFAULT - pos) / SP_SCALE_DEFAULT) as f32;
        let span = (max - floor).max(Self::MIN_SPAN_DB) / Self::TOP_FRAC / gain;
        Self { floor, span }
    }

    /// Height fraction of `db` above the floor, clipped to 0…1 (NaN and `-inf`: 0).
    fn frac(&self, db: f32) -> f32 {
        if db.is_nan() {
            return 0.0;
        }
        ((db - self.floor) / self.span).clamp(0.0, 1.0)
    }

    /// Screen y of `db` in a plot from `top` to `bottom`.
    fn y(&self, db: f32, top: f32, bottom: f32) -> f32 {
        let base = bottom - Self::BOTTOM_PX;
        let h = (base - top - Self::TOP_PX).max(0.0);
        base - self.frac(db) * h
    }
}

mod eq_ui;
mod run_ctl;
use run_ctl::run_step;

#[cfg(test)]
mod ht_tester_tests;
#[cfg(test)]
mod isd_e_tests;
#[cfg(test)]
mod p11x_tester_tests;
#[cfg(test)]
mod p12t2_tester_tests;
#[cfg(test)]
mod p12t_pll_tests;
#[cfg(test)]
mod p13x_tester_tests;
#[cfg(test)]
mod p49t_tester_tests;
#[cfg(test)]
mod pp25_tester_tests;
#[cfg(test)]
mod pp27c_tester_tests;
#[cfg(test)]
mod pp40_tester_tests;
#[cfg(test)]
mod pp40_tests;
#[cfg(test)]
mod pp44_tests;
#[cfg(test)]
mod pp44t_tester_tests;
#[cfg(test)]
mod pp46_tests;
#[cfg(test)]
mod pp46t_tester_tests;
#[cfg(test)]
mod pp50_tests;
#[cfg(test)]
mod pp57_tests;
#[cfg(test)]
mod pp61_tests;
/// Tester's P-61 point style tests.
#[cfg(test)]
mod pp61t_tester_tests;

#[cfg(test)]
mod tests {
    #[test]
    fn mer_text_at_the_floor() {
        assert_eq!(super::mer_text(12.345, false), "MER 12.35 dB");
        assert_eq!(
            super::residual_text(0.0912),
            "\nResidual carrier removed (9.1 %): MER without it"
        );
        assert_eq!(
            super::mer_text(-10.0, true),
            "MER — (no constellation found)"
        );
    }

    use super::*;

    /// N1: a new result (same symbol count) replaces the cached points, histogram and bit
    /// text, also when they were cached while the job ran (request already bumped).
    #[test]
    fn view_cache_follows_new_results() {
        use sa_core::Signal;
        let demod = |n_ary: u32, seed: u64| {
            let p = sa_gen::ShapedParams {
                constellation: if n_ary == 2 {
                    sa_gen::Constellation::Bpsk
                } else {
                    sa_gen::Constellation::Qpsk
                },
                pulse: sa_gen::Pulse::rrc(0.35),
                sample_rate: 8000.0,
                carrier: 1800.0,
                baud: 1200.0,
                len: 16_000,
                amp: 0.3,
                complex: false,
                seed,
            };
            let s = Signal::new(sa_gen::shaped(&p), 8000.0, "t");
            let dp = DemodParams {
                carrier: 1800.0,
                br: 1200.0,
                n_ary,
                ..DemodParams::default()
            };
            phaseplane::demodulate(&s, &Selection::default(), &dp, &sa_dsp::no_progress).unwrap()
        };
        let mut w = PhasePlaneWin::new(
            1,
            DocId(1),
            "t".into(),
            Selection::default(),
            &SignalParams::default(),
            &Shared::default(),
            1800.0,
        );
        let r1 = demod(4, 1);
        w.set_result(r1);
        let r1 = w.result.clone().unwrap();
        let n = r1.symbols.len();
        let p1 = w.points(&r1, (0, n));
        let t1 = w.cached_bit_text(&r1);
        let h1 = w.angle_hist(&r1, (0, n)).1;
        // The job of the next request starts: the old result is drawn under the new request.
        w.request += 1;
        let _ = w.points(&r1, (0, n));
        let _ = w.cached_bit_text(&r1);
        let r2 = demod(2, 2);
        w.set_result(r2);
        let r2 = w.result.clone().unwrap();
        assert_eq!(r2.symbols.len(), n, "same symbol count");
        let p2 = w.points(&r2, (0, n));
        assert_ne!(p1[..10], p2[..10]);
        assert_eq!(p2[5], r2.symbols[5].z);
        let t2 = w.cached_bit_text(&r2);
        assert_ne!(t1, t2);
        assert_eq!(t2, w.bit_text(&r2, BITS_SHOWN));
        // QPSK: 4 angle peaks, BPSK: 2.
        assert_eq!(h1.len(), 4);
        assert_eq!(w.angle_hist(&r2, (0, n)).1.len(), 2);
    }

    #[test]
    fn density_counts_land_in_the_right_pixels() {
        let pts = vec![Complex32::new(0.0, 0.0); 10];
        let img = density_image(&pts, 1.0, 8, 1.0);
        assert_eq!(img.size, [8, 8]);
        let lit: Vec<usize> = img
            .pixels
            .iter()
            .enumerate()
            .filter(|(_, c)| c.a() > 0)
            .map(|(i, _)| i)
            .collect();
        assert_eq!(lit, vec![4 * 8 + 4]);
        // Out of range points are ignored.
        let img = density_image(&[Complex32::new(5.0, 0.0)], 1.0, 8, 1.0);
        assert!(img.pixels.iter().all(|c| c.a() == 0));
        assert_eq!(Display::parse("eye"), Some(Display::Eye));
    }

    /// #27: the PLL group shows `Range, Hz` (the carrier range) with "auto" for 0.
    #[test]
    fn pll_group_shows_the_carrier_range() {
        fn texts(s: &egui::Shape, out: &mut Vec<String>) {
            match s {
                egui::Shape::Text(t) => out.push(t.galley.text().to_owned()),
                egui::Shape::Vec(v) => v.iter().for_each(|s| texts(s, out)),
                _ => {}
            }
        }
        let p = SignalParams::default();
        let mut sh = Shared::default();
        sh.set_br(1200.0);
        sh.set_sc(1800.0);
        let mut w = PhasePlaneWin::new(1, DocId(1), "t".into(), Selection::default(), &p, &sh, 0.0);
        let shown = |w: &mut PhasePlaneWin| {
            let ctx = egui::Context::default();
            let mut out = ctx.run_ui(Default::default(), |ui| {
                let _ = w.ui(ui, &p, &[]);
            });
            out.textures_delta.clear();
            let mut t = Vec::new();
            out.shapes.iter().for_each(|c| texts(&c.shape, &mut t));
            t
        };
        let t = shown(&mut w);
        assert!(t.iter().any(|s| s == "Range, Hz"), "{t:?}");
        assert!(t.iter().any(|s| s == "auto"), "{t:?}");
        w.params.carrier_range = 25.0;
        let t = shown(&mut w);
        assert!(t.iter().any(|s| s == "25.0"), "{t:?}");
    }

    /// Carrier and BR come from Sc / Br at open; later measurements do not move them.
    #[test]
    fn carrier_and_br_copied_at_open_only() {
        // The document has its own Br / carrier; the session's measurements win (SA).
        let mut p = SignalParams::default();
        p.set_baud_rate(Some(1200.0), sa_core::ParamSource::Adp);
        p.set_carrier(Some(1700.0), sa_core::ParamSource::Measured);
        let mut sh = Shared::default();
        sh.set_br(2400.0);
        sh.set_sc(1729.3);
        let mut w = PhasePlaneWin::new(1, DocId(1), "t".into(), Selection::default(), &p, &sh, 0.0);
        assert_eq!((w.params.carrier, w.params.br), (1729.3, 2400.0));
        assert!(w.dirty, "Br known: demodulate at once");
        p.set_baud_rate(Some(1200.0), sa_core::ParamSource::Measured);
        let ctx = egui::Context::default();
        let mut out = ctx.run_ui(Default::default(), |ui| {
            let _ = w.ui(ui, &p, &[]);
        });
        out.textures_delta.clear();
        assert_eq!(w.params.br, 2400.0);
        // A document Br without a session measurement is not taken: 33.33, nothing started.
        let w = PhasePlaneWin::new(
            3,
            DocId(1),
            "t".into(),
            Selection::default(),
            &p,
            &Shared::default(),
            1500.0,
        );
        assert_eq!((w.params.carrier, w.params.br), (1500.0, DEFAULT_BR));
        assert!(!w.dirty);
        // No measurement: carrier from the H markers' guess, BR 33.33, nothing started.
        let w = PhasePlaneWin::new(
            2,
            DocId(1),
            "t".into(),
            Selection::default(),
            &SignalParams::default(),
            &Shared::default(),
            1500.0,
        );
        assert_eq!((w.params.carrier, w.params.br), (1500.0, DEFAULT_BR));
        // SA's defaults: PLL Quick, corrector Mode X^N with 30 blocks.
        assert_eq!(w.params.pll, PllSpeed::Fast);
        assert!(w.isd.params.xn && !w.isd.params.am);
        assert_eq!(w.isd.params.blocks, 30);
        assert!(!w.dirty);
    }

    /// QAM-16 1336 Bd at 1336 Hz (SA article item101), 8 kHz, 20 dB, with or without the
    /// multipath channel.
    fn qam16_signal(isi: bool) -> sa_core::Signal {
        let p = sa_gen::ShapedParams {
            constellation: sa_gen::Constellation::Qam16,
            pulse: sa_gen::Pulse::rrc(0.35),
            sample_rate: 8000.0,
            carrier: 1336.0,
            baud: 1336.0,
            len: 60_000,
            amp: 0.3,
            complex: false,
            seed: 7,
        };
        let e = sa_gen::ShapedExtra {
            channel: if isi {
                vec![(0.0, (1.0, 0.0)), (0.7, (0.6, 0.25)), (1.8, (-0.3, 0.15))]
            } else {
                Vec::new()
            },
            ..Default::default()
        };
        sa_core::Signal::new(
            sa_gen::add_awgn(&sa_gen::shaped_with(&p, &e), 20.0, 8),
            8000.0,
            "q",
        )
    }

    /// The "try the ISD corrector" hint in the S/N area: shown for a QAM demodulation that
    /// does not lock although the clock (Br from ADP) is known, gone once it locks; never
    /// without a known clock, and not while the corrector is on.
    #[test]
    fn isd_hint_until_lock() {
        let mut params = SignalParams::default();
        params.set_baud_rate(Some(1336.0), sa_core::ParamSource::Adp);
        let mut w = PhasePlaneWin::new(
            1,
            DocId(1),
            "t".into(),
            Selection::default(),
            &params,
            &Shared::default(),
            1336.0,
        );
        w.params.carrier = 1336.0;
        w.params.br = 1336.0;
        w.params.kind = ConstellationKind::Qam16;
        w.params.n_ary = 16;
        w.single_run_defaults();
        let demod = |w: &PhasePlaneWin, s: &sa_core::Signal| {
            phaseplane::demodulate(s, &Selection::default(), &w.params, &sa_dsp::no_progress)
                .unwrap()
        };
        // The window's frame sets the clock evidence from the document's Br.
        let ctx = egui::Context::default();
        let mut out = ctx.run_ui(Default::default(), |ui| {
            let _ = w.ui(ui, &params, &[]);
        });
        out.textures_delta.clear();
        assert!(w.clock_known);
        w.computing = false;
        let isi = qam16_signal(true);
        let r = demod(&w, &isi);
        assert!(!r.stats.carrier_locked, "MER {}", r.stats.mer_db);
        w.set_result(r);
        assert_eq!(w.isd_hint(), Some(phaseplane::ISD_HINT));
        // Unknown clock (no Br, or a different BR in the field): no hint unless the clock
        // loop locked.
        assert!(!clock_known(&SignalParams::default(), 1336.0));
        assert!(!clock_known(&params, 1500.0));
        w.clock_known = false;
        if !w.result.as_ref().unwrap().stats.clock_locked {
            assert_eq!(w.isd_hint(), None);
        }
        w.clock_known = true;
        // Locked (the clean record): the hint disappears.
        let r = demod(&w, &qam16_signal(false));
        assert!(r.stats.carrier_locked, "MER {}", r.stats.mer_db);
        w.set_result(r);
        assert_eq!(w.isd_hint(), None);
        // After the corrector (Corr-ON → Start demodulates the corrected signal) it locks.
        let ip = IsdParams {
            carrier: 1336.0,
            br: 1336.0,
            am: false,
            xn: true,
            degree: 12,
            blocks: 30,
            kind: ConstellationKind::Qam16,
            n_ary: 16,
            rrc: Some(0.35),
            ..IsdParams::default()
        };
        let mut ses =
            IsdSession::new(&isi, &Selection::default(), &ip, &sa_dsp::no_progress).unwrap();
        for _ in 0..6 {
            ses.step();
        }
        let r = ses
            .demodulate_corrected(&w.params, &sa_dsp::no_progress, &mut |_| {})
            .unwrap();
        assert!(r.stats.carrier_locked, "MER {}", r.stats.mer_db);
        w.set_result(r);
        assert_eq!(w.isd_hint(), None);
        assert_eq!((*ISD_DEGREES.start(), *ISD_DEGREES.end()), (1, 32));
        assert!([3, 5, 7, 12].iter().all(|d| ISD_DEGREES.contains(d)));
    }

    /// PSK-4 1200 Bd at 1800 Hz, 8 kHz, 20 dB.
    fn psk4_signal(len: usize) -> sa_core::Signal {
        let p = sa_gen::ShapedParams {
            constellation: sa_gen::Constellation::Qpsk,
            pulse: sa_gen::Pulse::rrc(0.35),
            sample_rate: 8000.0,
            carrier: 1800.0,
            baud: 1200.0,
            len,
            amp: 0.3,
            complex: false,
            seed: 5,
        };
        sa_core::Signal::new(sa_gen::add_awgn(&sa_gen::shaped(&p), 20.0, 55), 8000.0, "t")
    }

    /// One frame of the window; a requested demodulation runs at once as the app's job would
    /// (writing the window's live snapshot). Returns whether a demodulation was requested.
    fn frame(w: &mut PhasePlaneWin, s: &sa_core::Signal) -> bool {
        let ctx = egui::Context::default();
        let mut actions = Vec::new();
        let mut out = ctx.run_ui(Default::default(), |ui| {
            actions = w.ui(ui, &SignalParams::default(), &[]);
        });
        out.textures_delta.clear();
        if actions.contains(&PpAction::Spectrum) {
            w.sp_computing = false;
        }
        run_previews(w, s, &actions);
        let demod = actions.contains(&PpAction::Demod);
        if demod {
            w.live = LiveTrack::default();
            let live = w.live.clone();
            let r = phaseplane::demodulate_tracked(
                s,
                &Selection::default(),
                &w.params,
                &sa_dsp::no_progress,
                &mut |t| *live.lock().unwrap() = Some(t),
            )
            .unwrap();
            // While the job runs the fields show its snapshot.
            let t = live.lock().unwrap().unwrap();
            if w.track_run {
                assert_eq!(w.shown_carrier_br(), (t.carrier_hz, t.br));
            }
            w.set_result(r);
        }
        demod
    }

    /// The user's SA report: on Start the Carrier / BR fields move from the entered values to
    /// the tracked ones and keep them; the next Start starts from them.
    #[test]
    fn start_shows_tracked_carrier_and_br_in_the_fields() {
        let s = psk4_signal(120_000);
        let mut sh = Shared::default();
        sh.set_br(1200.0 * 1.003);
        sh.set_sc(1800.0 - 37.3);
        let mut w = PhasePlaneWin::new(
            1,
            DocId(1),
            "t".into(),
            Selection::default(),
            &SignalParams::default(),
            &sh,
            0.0,
        );
        w.params.pll = PllSpeed::Fast;
        w.params.n_ary = 4;
        w.single_run_defaults();
        let entered = (w.params.carrier, w.params.br);
        // Opening demodulates at once, but the fields keep the entered values (no Start yet).
        assert!(frame(&mut w, &s));
        assert!(!frame(&mut w, &s));
        assert_eq!(w.shown_carrier_br(), entered);
        assert_eq!((w.params.carrier, w.params.br), entered);

        // Start (Life on): the result is fresh, the playback starts at the entered values.
        w.press_start();
        assert!(w.playing && w.track_run);
        let n = w.result.as_ref().unwrap().symbols.len();
        assert_eq!(w.shown_carrier_br(), entered);
        // Mid playback: already near the truth.
        w.pos = n as f64 / 2.0;
        let (fc, br) = w.shown_carrier_br();
        assert!(
            (fc - 1800.0).abs() < 1.0 && (br - 1200.0).abs() < 0.5,
            "{fc} {br}"
        );
        // The playback ends: the final tracked values become the parameters, no new job.
        w.speed = 1e9;
        assert!(!frame(&mut w, &s));
        assert!(!w.playing && !w.track_run && !w.dirty);
        let fin = w.result.as_ref().unwrap().tracked_final();
        assert_eq!((w.params.carrier, w.params.br), (fin.carrier_hz, fin.br));
        assert_eq!(w.shown_carrier_br(), (fin.carrier_hz, fin.br));
        assert!((fin.carrier_hz - 1800.0).abs() < 0.3, "{fin:?}");
        assert!((fin.br - 1200.0).abs() < 0.05, "{fin:?}");
        assert!(
            !frame(&mut w, &s),
            "taking the tracked values over does not re-demodulate"
        );

        // The next Start demodulates from the tracked values.
        w.speed = 2000.0;
        w.press_start();
        assert!(frame(&mut w, &s));
        let r = w.result.clone().unwrap();
        assert_eq!((r.params.carrier, r.params.br), (fin.carrier_hz, fin.br));
        assert!(
            w.playing && w.pos < 100.0,
            "the new run plays from its start"
        );
        let first = w.shown_carrier_br();
        assert!((first.0 - 1800.0).abs() < 0.3 && (first.1 - 1200.0).abs() < 0.05);

        // Break mid playback: the values shown at that moment stay.
        w.pos = n as f64 / 3.0;
        let shown = w.shown_carrier_br();
        let mut actions = Vec::new();
        w.press_break(&mut actions);
        assert!(actions.is_empty(), "nothing to cancel");
        assert!(!frame(&mut w, &s));
        assert_eq!((w.params.carrier, w.params.br), shown);
        assert_eq!(w.shown_carrier_br(), shown);
        assert!(w.is_settled());

        // Life off: Start takes the tracked values over at once (here: from a new job).
        w.life = false;
        w.press_start();
        assert!(frame(&mut w, &s));
        assert!(w.track_run, "the result arrived after this frame");
        assert!(!frame(&mut w, &s));
        let fin = w.result.as_ref().unwrap().tracked_final();
        assert_eq!((w.params.carrier, w.params.br), (fin.carrier_hz, fin.br));
        assert!(!w.track_run);
    }

    /// During a run the fields show the tracked values (read-only); after Break an edit
    /// commits the typed value, which the fields show.
    #[test]
    fn fields_show_tracked_values_then_edits() {
        let s = psk4_signal(40_000);
        let mut sh = Shared::default();
        sh.set_br(1200.0);
        sh.set_sc(1790.0);
        let mut w = PhasePlaneWin::new(
            1,
            DocId(1),
            "t".into(),
            Selection::default(),
            &SignalParams::default(),
            &sh,
            0.0,
        );
        assert!(frame(&mut w, &s));
        w.press_start();
        w.pos = 1000.0;
        assert_ne!(w.shown_carrier_br().0, 1790.0);
        // Break, then a committed edit.
        let mut actions = Vec::new();
        w.press_break(&mut actions);
        w.stopped_at = None;
        w.params.carrier = 1805.0;
        assert_eq!(w.shown_carrier_br(), (1805.0, 1200.0));
    }

    /// Review: Start during a running job, or with a result of other parameters, asks for a
    /// new demodulation; only the result of the current parameters restarts the playback.
    #[test]
    fn start_restarts_only_with_the_current_result() {
        let s = psk4_signal(40_000);
        let mut sh = Shared::default();
        sh.set_br(1200.0);
        sh.set_sc(1795.0);
        let mut w = PhasePlaneWin::new(
            1,
            DocId(1),
            "t".into(),
            Selection::default(),
            &SignalParams::default(),
            &sh,
            0.0,
        );
        assert!(frame(&mut w, &s));
        let old =
            phaseplane::demodulate(&s, &Selection::default(), &w.params, &sa_dsp::no_progress)
                .unwrap();
        // A job is running: Start asks for another one.
        w.computing = true;
        w.press_start();
        assert!(w.dirty && w.restart_on_result);
        // An old result (another n-Ary) arrives: no restart, the request stays.
        w.params.n_ary = 2;
        w.pos = 500.0;
        w.set_result(old);
        assert!(w.restart_on_result && w.pos == 500.0);
        // The current one restarts the playback.
        w.dirty = false;
        let cur =
            phaseplane::demodulate(&s, &Selection::default(), &w.params, &sa_dsp::no_progress)
                .unwrap();
        w.set_result(cur);
        assert!(!w.restart_on_result && w.pos == 0.0);
        // Any other parameter (not only Carrier / BR) makes the result stale for Start.
        w.playing = false;
        w.track_run = false;
        w.params.pll = PllSpeed::Slow;
        w.press_start();
        assert!(w.dirty);
    }

    /// fix6: with the corrector on (Corr-ON) `Start` demodulates the corrected signal and
    /// the plane shows it (not the corrector's training symbols); after another corrector step
    /// the result is stale and the next `Start` demodulates again; `Reset` (corrector off)
    /// makes `Start` use the original signal. The job is emulated as `start_demod` +
    /// `loader::run_demod` run it.
    #[test]
    fn start_with_corr_on_demodulates_the_corrected_signal() {
        use sa_analysis::isd::{IsdParams, IsdSession};
        let s = psk4_signal(60_000);
        let mut sh = Shared::default();
        sh.set_br(1200.0);
        sh.set_sc(1800.0);
        let mut w = PhasePlaneWin::new(
            1,
            DocId(1),
            "t".into(),
            Selection::default(),
            &SignalParams::default(),
            &sh,
            0.0,
        );
        w.life = false;
        let job = |w: &mut PhasePlaneWin| {
            let ctx = egui::Context::default();
            let mut actions = Vec::new();
            let mut out = ctx.run_ui(Default::default(), |ui| {
                actions = w.ui(ui, &SignalParams::default(), &[]);
            });
            out.textures_delta.clear();
            w.sp_computing = false;
            if !actions.contains(&PpAction::Demod) {
                return false;
            }
            w.demod_isd = w.corr_on();
            let r = match w.demod_isd.and(w.isd.session.as_ref()) {
                Some(ses) => ses
                    .demodulate_corrected(&w.params, &sa_dsp::no_progress, &mut |_| {})
                    .unwrap(),
                None => phaseplane::demodulate(
                    &s,
                    &Selection::default(),
                    &w.params,
                    &sa_dsp::no_progress,
                )
                .unwrap(),
            };
            w.set_result(r);
            true
        };
        assert!(job(&mut w));
        assert!(w.corr_on().is_none());
        // Two Auto steps: Corr-ON, the plane shows the training symbols.
        let ip = IsdParams {
            carrier: w.params.carrier,
            br: w.params.br,
            training: 3000,
            ..IsdParams::default()
        };
        let mut ses =
            IsdSession::new(&s, &Selection::default(), &ip, &sa_dsp::no_progress).unwrap();
        ses.step();
        w.isd.session = Some(ses.clone());
        w.isd.generation += 1;
        w.isd.show = true;
        let g1 = w.corr_on().expect("Corr-ON");
        // Start: the old (uncorrected) result is stale → a new demodulation of the corrected
        // signal; the plane leaves the training symbols.
        w.press_start();
        assert!(!w.isd.show);
        assert!(job(&mut w), "Start must demodulate again");
        assert_eq!(w.result_isd, Some(g1));
        assert!(w.result.as_ref().is_some_and(|r| w.is_current(r)));
        // The run ends: the tracked values (document units) become the fields; nothing more.
        assert!(!job(&mut w));
        assert!(
            (w.params.carrier - 1800.0).abs() < 2.0,
            "{}",
            w.params.carrier
        );
        // Another step: the result is stale again; Start re-demodulates.
        ses.step();
        w.isd.session = Some(ses);
        w.isd.generation += 1;
        w.press_start();
        assert!(job(&mut w));
        assert_eq!(w.result_isd, w.corr_on());
        assert!(!job(&mut w));
        // Reset: corrector off → Start uses the original signal.
        w.isd.session = None;
        w.isd.generation += 1;
        w.press_start();
        assert!(job(&mut w));
        assert_eq!(w.result_isd, None);
    }

    /// Review: Start with parameters the demodulator refuses ends the run (the window settles,
    /// screenshot mode does not hang).
    #[test]
    fn refused_start_settles() {
        let s = psk4_signal(20_000);
        let mut w = PhasePlaneWin::new(
            1,
            DocId(1),
            "t".into(),
            Selection::default(),
            &SignalParams::default(),
            &Shared::default(),
            1800.0,
        );
        w.press_start();
        assert!(w.playing && w.track_run && w.dirty);
        // What the app does when `params.check` fails: no job, an error, no result.
        w.dirty = false;
        w.computing = false;
        w.error = Some("refused".into());
        let _ = frame(&mut w, &s);
        assert!(!w.playing && !w.track_run);
        assert!(w.is_settled() || w.sp_computing);
    }

    /// NonStop without AutoReset loops the playback over the last pass (the loops carry
    /// over, so the fields do not jump back to the entered values); with AutoReset from 0.
    #[test]
    fn nonstop_playback_wraps_to_the_last_pass() {
        let mut w = PhasePlaneWin::new(
            1,
            DocId(1),
            "t".into(),
            Selection::default(),
            &SignalParams::default(),
            &Shared::default(),
            0.0,
        );
        w.continuous = true;
        w.playing = true;
        w.pos = 999.0;
        w.speed = 100.0;
        let _ = w.visible(1000, 0.1, 500);
        assert_eq!(w.pos, 500.0);
        w.pos = 999.0;
        let _ = w.visible(1000, 0.1, 0);
        assert_eq!(w.pos, 0.0);
    }

    // ------------------------------------------------- live upper graph (P-36…P-39, #25)

    /// Run the live-graph jobs a frame asked for, as the app would.
    fn run_previews(w: &mut PhasePlaneWin, s: &sa_core::Signal, actions: &[PpAction]) {
        for a in actions {
            if let PpAction::Preview(p) = a {
                match sa_analysis::isd_view::compute(s, &w.sel, p, &sa_dsp::no_progress) {
                    Ok(v) => w.set_preview(v),
                    Err(e) => w.preview_failed(Some(e.to_string())),
                }
            }
        }
    }

    /// One frame; returns its actions (live-graph jobs run at once).
    fn frame_actions(w: &mut PhasePlaneWin, s: &sa_core::Signal) -> Vec<PpAction> {
        let ctx = egui::Context::default();
        let mut actions = Vec::new();
        let mut out = ctx.run_ui(Default::default(), |ui| {
            actions = w.ui(ui, &SignalParams::default(), &[]);
        });
        out.textures_delta.clear();
        if actions.contains(&PpAction::Spectrum) {
            w.sp_computing = false;
        }
        if actions.contains(&PpAction::Demod) {
            // Not needed by these tests: the demodulation "ends" at once.
            w.computing = false;
        }
        run_previews(w, s, &actions);
        actions
    }

    fn previews(actions: &[PpAction]) -> Vec<IsdViewParams> {
        actions
            .iter()
            .filter_map(|a| match a {
                PpAction::Preview(p) => Some(*p),
                _ => None,
            })
            .collect()
    }

    fn shaped(
        c: sa_gen::Constellation,
        carrier: f64,
        len: usize,
        complex: bool,
        seed: u64,
    ) -> sa_core::Signal {
        let p = sa_gen::ShapedParams {
            constellation: c,
            pulse: sa_gen::Pulse::rrc(0.35),
            sample_rate: 8000.0,
            carrier,
            baud: 1200.0,
            len,
            amp: 0.3,
            complex,
            seed,
        };
        sa_core::Signal::new(sa_gen::add_awgn(&sa_gen::shaped(&p), 25.0, 9), 8000.0, "t")
    }

    fn live_win(carrier: f64, br: f64) -> PhasePlaneWin {
        let mut sh = Shared::default();
        sh.set_br(br);
        sh.set_sc(carrier);
        let mut w = PhasePlaneWin::new(
            1,
            DocId(1),
            "t".into(),
            Selection::default(),
            &SignalParams::default(),
            &sh,
            0.0,
        );
        (w.params.carrier, w.params.br) = (carrier, br);
        w
    }

    /// The strongest line of the live graph between `lo` and `hi` (display Hz).
    fn live_line(w: &PhasePlaneWin, lo: f64, hi: f64) -> f64 {
        let v = w.preview.as_ref().unwrap();
        let off = v.axis_offset();
        let s = &v.spec;
        let k = (0..s.db.len())
            .filter(|&k| (lo..=hi).contains(&(s.freq(k) + off)))
            .max_by(|&a, &b| s.db[a].total_cmp(&s.db[b]))
            .unwrap();
        s.freq(k) + off
    }

    /// P-56: the degree hint follows Mode, N and the constellation.
    #[test]
    fn isd_degree_hint_for_qam_degrees_without_a_line() {
        let mut w = live_win(1800.0, 1200.0);
        w.params.kind = ConstellationKind::Qam32;
        (w.isd.params.am, w.isd.params.xn) = (false, true);
        w.isd.params.degree = 32;
        assert_eq!(
            w.isd_degree_hint().as_deref(),
            Some("X^32 has almost no line for QAM-32: use 12 or 16")
        );
        for n in [4, 8, 20] {
            w.isd.params.degree = n;
            assert!(w.isd_degree_hint().is_some(), "N = {n}");
        }
        for n in [12, 16, 24, 28] {
            w.isd.params.degree = n;
            assert!(w.isd_degree_hint().is_none(), "N = {n}");
        }
        w.isd.params.degree = 32;
        (w.isd.params.am, w.isd.params.xn) = (true, true);
        assert!(w.isd_degree_hint().is_some(), "AM + X^N uses N too");
        (w.isd.params.am, w.isd.params.xn) = (true, false);
        assert!(w.isd_degree_hint().is_none(), "AM mode has no N");
        (w.isd.params.am, w.isd.params.xn) = (false, true);
        w.params.kind = ConstellationKind::Psk;
        w.params.n_ary = 8;
        w.isd.params.degree = 8;
        assert!(w.isd_degree_hint().is_none(), "PSK-8");
    }

    /// Tester, P-56: the hint is painted — a grey label under the corrector's controls and a
    /// `! …` line in the output window — for QAM-32 at N = 32, and neither for a good degree,
    /// in AM mode, for QAM-16 at a multiple of 4, for PSK-8 at N = 8 or for π/4-DQPSK.
    #[test]
    fn isd_degree_hint_is_painted_under_the_controls_and_in_the_output_window() {
        fn texts(s: &egui::Shape, out: &mut Vec<String>) {
            match s {
                egui::Shape::Text(t) => out.push(t.galley.text().to_owned()),
                egui::Shape::Vec(v) => v.iter().for_each(|s| texts(s, out)),
                _ => {}
            }
        }
        let shown = |w: &mut PhasePlaneWin| {
            let ctx = egui::Context::default();
            let mut out = ctx.run_ui(Default::default(), |ui| {
                let _ = w.ui(ui, &SignalParams::default(), &[]);
            });
            out.textures_delta.clear();
            let mut t = Vec::new();
            out.shapes.iter().for_each(|c| texts(&c.shape, &mut t));
            t
        };
        const H: &str = "X^32 has almost no line for QAM-32: use 12 or 16";
        let painted = |t: &[String]| {
            let label = t.iter().any(|s| s == H);
            let line = t.iter().any(|s| s.lines().any(|l| l == format!("! {H}")));
            (label, line)
        };
        let any_hint = |t: &[String]| t.iter().any(|s| s.contains("has almost no line"));
        let mut w = live_win(1800.0, 1200.0);
        w.params.kind = ConstellationKind::Qam32;
        (w.isd.params.am, w.isd.params.xn) = (false, true);
        w.isd.params.degree = 32;
        let t = shown(&mut w);
        assert_eq!(painted(&t), (true, true), "{t:?}");
        // Exactly one label and one output line.
        assert_eq!(t.iter().filter(|s| s.contains(H)).count(), 2, "{t:?}");
        // AM + X^N keeps it.
        w.isd.params.am = true;
        assert_eq!(painted(&shown(&mut w)), (true, true));
        // Gone with a good degree, in AM mode, and for the other constellations.
        w.isd.params.am = false;
        w.isd.params.degree = 12;
        let t = shown(&mut w);
        assert!(!any_hint(&t), "N = 12: {t:?}");
        (w.isd.params.am, w.isd.params.xn, w.isd.params.degree) = (true, false, 32);
        assert!(!any_hint(&shown(&mut w)), "AM");
        (w.isd.params.am, w.isd.params.xn) = (false, true);
        w.params.kind = ConstellationKind::Qam16;
        for n in [4, 12, 32] {
            w.isd.params.degree = n;
            assert!(!any_hint(&shown(&mut w)), "QAM-16 N = {n}");
        }
        w.isd.params.degree = 6;
        let t = shown(&mut w);
        assert!(
            t.iter()
                .any(|s| s == "X^6 has almost no line for QAM-16: use 12 or 16"),
            "QAM-16 N = 6: {t:?}"
        );
        w.params.kind = ConstellationKind::Psk;
        w.params.n_ary = 8;
        w.isd.params.degree = 8;
        assert!(!any_hint(&shown(&mut w)), "PSK-8");
        w.params.kind = ConstellationKind::Pi4Dqpsk;
        w.isd.params.degree = 5;
        assert!(!any_hint(&shown(&mut w)), "π/4-DQPSK");
    }

    /// Mode, N and Blocks re-compute the upper graph at once, without Auto; the graph is the
    /// live one again after a corrector result.
    #[test]
    fn live_graph_follows_mode_n_and_blocks_without_auto() {
        let s = shaped(sa_gen::Constellation::Bpsk, 1800.0, 60_000, false, 3);
        let mut w = live_win(1800.0, 1200.0);
        let a = frame_actions(&mut w, &s);
        let p = previews(&a);
        assert_eq!(p.len(), 1, "the graph is computed at open: {a:?}");
        assert_eq!(p[0].mode, ViewMode::Xn(w.isd.params.degree));
        assert_eq!(p[0].blocks, 30);
        assert!(w.preview.is_some() && !w.pv_computing);
        // Nothing changed: no new job.
        assert!(previews(&frame_actions(&mut w, &s)).is_empty());
        // N.
        w.isd.params.degree = 2;
        let a = frame_actions(&mut w, &s);
        assert_eq!(previews(&a)[0].mode, ViewMode::Xn(2));
        assert!(!a.iter().any(|a| matches!(a, PpAction::Isd(_))), "{a:?}");
        // Blocks.
        w.isd.params.blocks = 10;
        let a = frame_actions(&mut w, &s);
        assert_eq!(previews(&a)[0].blocks, 10);
        let v = w.preview.as_ref().unwrap();
        assert_eq!(v.window.1 - v.window.0, 10 * 512);
        // Mode AM.
        (w.isd.params.am, w.isd.params.xn) = (true, false);
        let a = frame_actions(&mut w, &s);
        assert_eq!(previews(&a)[0].mode, ViewMode::Am);
        // AM does not depend on the carrier.
        w.params.carrier += 5.0;
        assert!(previews(&frame_actions(&mut w, &s)).is_empty());
        // A corrector result is shown until a control changes.
        w.isd.view.spectrum = Some(Arc::new((
            w.preview.as_ref().unwrap().spec.clone(),
            [0.0; 3],
        )));
        w.show_corr = true;
        let _ = frame_actions(&mut w, &s);
        assert!(w.show_corr && w.wanted_preview().is_none());
        w.isd.params.blocks = 20;
        let a = frame_actions(&mut w, &s);
        assert!(!w.show_corr);
        assert_eq!(previews(&a)[0].blocks, 20);
    }

    /// AM mode on BPSK RRC 1200 Bd: a click near the Br line sets BR within one bin (green
    /// cursor) and the demodulator re-runs with it.
    #[test]
    fn am_click_sets_br_from_the_line() {
        let s = shaped(sa_gen::Constellation::Bpsk, 1800.0, 60_000, false, 4);
        let mut w = live_win(1800.0, 1100.0);
        (w.isd.params.am, w.isd.params.xn) = (true, false);
        let _ = frame_actions(&mut w, &s);
        let df = w.preview.as_ref().unwrap().spec.df;
        assert!(w.click_live(1212.0, 30.0));
        assert!(
            (w.params.br - 1200.0).abs() <= df,
            "BR {} df {df}",
            w.params.br
        );
        assert_eq!(w.params.carrier, 1800.0);
        // Far from any line in the tolerance: the strongest bin there (no NaN, no panic).
        assert!(!w.click_live(f64::NAN, 30.0));
        // Not during a Start run (the fields are read-only).
        w.track_run = true;
        let br = w.params.br;
        assert!(!w.click_live(2400.0, 30.0));
        assert_eq!(w.params.br, br);
    }

    /// X^N with N = 2 on BPSK and N = 4 on QPSK (real and I/Q): a click on the line sets the
    /// carrier within df / N; the view keeps the centre cursor N·Carrier, where the line is
    /// once the graph is re-computed (without Auto).
    #[test]
    fn xn_click_sets_the_carrier_and_centres_the_line() {
        for (c, n, complex, fc) in [
            (sa_gen::Constellation::Bpsk, 2u32, false, 1830.0),
            (sa_gen::Constellation::Qpsk, 4, false, 1790.0),
            (sa_gen::Constellation::Qpsk, 4, true, -250.0),
        ] {
            let s = shaped(c, fc, 60_000, complex, 6);
            let mut w = live_win(fc + 35.0, 1200.0);
            w.isd.params.degree = n;
            let _ = frame_actions(&mut w, &s);
            let nf = f64::from(n);
            let df = w.preview.as_ref().unwrap().spec.df;
            let line = live_line(&w, nf * (fc + 35.0) - 1500.0, nf * (fc + 35.0) + 1500.0);
            assert!((line - nf * fc).abs() <= df, "{c:?}: line {line}");
            assert!(w.click_live(line + 8.0, 25.0));
            assert!(
                (w.params.carrier - fc).abs() <= df / nf,
                "{c:?} N={n}: carrier {} df {df}",
                w.params.carrier
            );
            // The next frame asks for the graph at the new carrier.
            let a = frame_actions(&mut w, &s);
            let p = previews(&a);
            assert_eq!(p.len(), 1, "{a:?}");
            assert_eq!(p[0].carrier, w.params.carrier);
            let centre = nf * w.params.carrier;
            let line = live_line(&w, centre - 1500.0, centre + 1500.0);
            assert!(
                (line - centre).abs() <= df,
                "{c:?}: line {line} not under the centre {centre}"
            );
        }
    }

    /// The time bar moves the analysed window: a two-part record whose halves have
    /// different carriers.
    #[test]
    fn time_bar_moves_the_analysed_window() {
        let a = shaped(sa_gen::Constellation::Bpsk, 1500.0, 40_000, false, 7);
        let b = shaped(sa_gen::Constellation::Bpsk, 2100.0, 40_000, false, 8);
        let mut v = a.samples.as_real().unwrap().to_vec();
        v.extend_from_slice(b.samples.as_real().unwrap());
        let s = sa_core::Signal::new(sa_core::Samples::Real(v.into()), 8000.0, "t");
        let mut w = live_win(1800.0, 1200.0);
        w.isd.params.degree = 2;
        let _ = frame_actions(&mut w, &s);
        assert_eq!(w.preview.as_ref().unwrap().window, (0, 15_360));
        let first = live_line(&w, 3600.0 - 2000.0, 3600.0 + 2000.0) / 2.0;
        assert!((first - 1500.0).abs() < 2.0, "first half {first}");
        w.set_view_start(Some(50_000));
        let a = frame_actions(&mut w, &s);
        assert_eq!(previews(&a)[0].start, 50_000);
        assert_eq!(w.preview.as_ref().unwrap().window, (50_000, 65_360));
        let second = live_line(&w, 3600.0 - 2000.0, 3600.0 + 2000.0) / 2.0;
        assert!((second - 2100.0).abs() < 2.0, "second half {second}");
        // Past the end: clamped to the last full window.
        w.set_view_start(Some(1_000_000));
        let _ = frame_actions(&mut w, &s);
        assert_eq!(
            w.preview.as_ref().unwrap().window,
            (80_000 - 15_360, 80_000)
        );
    }

    /// Sessions keep the time position and the Mode / N / Blocks; an older session without
    /// the time position still loads.
    #[test]
    fn session_keeps_the_live_graph_state() {
        let mut w = live_win(1800.0, 1200.0);
        (w.isd.params.am, w.isd.params.xn) = (true, false);
        w.isd.params.degree = 8;
        w.isd.params.blocks = 40;
        w.set_view_start(Some(12_345));
        let st = w.session_state();
        let json = serde_json::to_value(&st).unwrap();
        let back: PpState = serde_json::from_value(json.clone()).unwrap();
        assert_eq!(back, st);
        let mut w2 = live_win(1000.0, 600.0);
        w2.restore_session(&back);
        assert_eq!(w2.view_start(), Some(12_345));
        assert!(w2.isd.params.am && !w2.isd.params.xn);
        assert_eq!((w2.isd.params.degree, w2.isd.params.blocks), (8, 40));
        let p = w2.wanted_preview().unwrap();
        assert_eq!((p.mode, p.blocks, p.start), (ViewMode::Am, 40, 12_345));
        // A session written before GitHub #25.
        let mut old = json;
        old.as_object_mut().unwrap().remove("view_start");
        let old: PpState = serde_json::from_value(old).unwrap();
        assert_eq!(old.view_start, None);
        let mut w3 = live_win(1000.0, 600.0);
        w3.restore_session(&old);
        assert_eq!(w3.view_start(), None);
        assert_eq!(w3.wanted_preview().unwrap().start, 0);
    }

    /// A record shorter than Blocks × 512 is analysed whole; Blocks at its limits; I/Q input;
    /// NaN samples; a record too short for the graph shows the error and asks no more.
    #[test]
    fn live_graph_edge_cases() {
        let s = shaped(sa_gen::Constellation::Bpsk, 1800.0, 6000, false, 9);
        let mut w = live_win(1800.0, 1200.0);
        let _ = frame_actions(&mut w, &s);
        assert_eq!(w.preview.as_ref().unwrap().window, (0, 6000));
        // Blocks 1 and the More ▾ maximum (and beyond, clamped).
        let long = shaped(sa_gen::Constellation::Qpsk, 300.0, 120_000, true, 9);
        for (blocks, len) in [(1, 512), (200, 102_400), (100_000, 102_400)] {
            w.isd.params.blocks = blocks;
            let _ = frame_actions(&mut w, &long);
            let v = w.preview.as_ref().unwrap();
            assert_eq!(v.window.1 - v.window.0, len, "blocks {blocks}");
            assert!(v.spec.db.iter().all(|d| d.is_finite()));
            assert_eq!(v.spec.kind, sa_core::SignalKind::Complex);
        }
        // NaN samples.
        let mut x = s.samples.as_real().unwrap().to_vec();
        x.iter_mut().step_by(50).for_each(|v| *v = f32::NAN);
        let nan = sa_core::Signal::new(sa_core::Samples::Real(x.into()), 8000.0, "t");
        w.isd.params.blocks = 10;
        let _ = frame_actions(&mut w, &nan);
        assert!(w.pv_error.is_none());
        assert!(
            w.preview
                .as_ref()
                .unwrap()
                .spec
                .db
                .iter()
                .all(|d| d.is_finite())
        );
        // Too short: the error is shown, no retry loop, the window settles.
        let tiny =
            sa_core::Signal::new(sa_core::Samples::Real(vec![0.1f32; 20].into()), 8000.0, "t");
        let mut w = live_win(1800.0, 1200.0);
        let _ = frame_actions(&mut w, &tiny);
        assert!(w.pv_error.is_some() && !w.pv_computing);
        assert!(previews(&frame_actions(&mut w, &tiny)).is_empty());
        // A NaN carrier (X^N): nothing asked for.
        w.params.carrier = f64::NAN;
        assert!(w.wanted_preview().is_none());
        // Angles display: the graph shows the histogram, no live graph.
        w.params.carrier = 1800.0;
        w.display = Display::Angles;
        assert!(w.wanted_preview().is_none());
    }

    /// The drawn graph: a real click on the AM line sets BR, the time bar's arrow moves the
    /// window, a pinch zooms the frequency view without touching the window.
    #[test]
    fn drawn_graph_click_bar_and_zoom() {
        use crate::ui_kit::harness::Harness;
        use eframe::egui::{Event, PointerButton};
        let s = shaped(sa_gen::Constellation::Bpsk, 1800.0, 60_000, false, 4);
        let mut w = live_win(1800.0, 1100.0);
        (w.isd.params.am, w.isd.params.xn) = (true, false);
        let mut h = Harness::new();
        let step = |h: &mut Harness,
                    w: &mut PhasePlaneWin,
                    ev: Option<Vec<Event>>,
                    click: Option<Pos2>| {
            let mut acts = Vec::new();
            let mut f = |ui: &mut egui::Ui| acts.extend(w.ui(ui, &SignalParams::default(), &[]));
            match (ev, click) {
                (_, Some(p)) => h.click(p, PointerButton::Primary, &mut f),
                (Some(e), None) => h.frame(e, &mut f),
                (None, None) => h.frame(Vec::new(), &mut f),
            }
            if acts.contains(&PpAction::Demod) {
                w.computing = false;
            }
            run_previews(w, &s, &acts);
            acts
        };
        let _ = step(&mut h, &mut w, None, None);
        let _ = step(&mut h, &mut w, None, None);
        let r = w.graph_rect;
        assert!(r.width() > 100.0, "{r:?}");
        let v = w.preview.clone().unwrap();
        assert_eq!(v.window, (0, 15_360));
        let full = v.spec.df * v.spec.db.len() as f64;
        let x = r.left() + (1205.0 / full) as f32 * r.width();
        let acts = step(&mut h, &mut w, None, Some(Pos2::new(x, r.center().y)));
        // The demodulator re-runs with the new BR.
        assert!(acts.contains(&PpAction::Demod), "{acts:?}");
        assert!(
            (w.params.br - 1200.0).abs() <= v.spec.df,
            "BR {} (df {})",
            w.params.br,
            v.spec.df
        );
        // The right arrow of the time bar: one tenth of the window later.
        let arrow = Pos2::new(
            r.right() - ui_kit::BAR / 2.0,
            r.bottom() + ui_kit::BAR / 2.0,
        );
        let _ = step(&mut h, &mut w, None, Some(arrow));
        assert_eq!(w.view_start(), Some(1536));
        assert_eq!(w.preview.as_ref().unwrap().window, (1536, 1536 + 15_360));
        // A pinch over the graph zooms the frequency axis only.
        let acts = step(
            &mut h,
            &mut w,
            Some(vec![Event::PointerMoved(r.center()), Event::Zoom(2.0)]),
            None,
        );
        assert!(previews(&acts).is_empty(), "{acts:?}");
        assert!(
            w.fviews[0].is_some_and(|(a, b)| b - a < full * 0.6),
            "{:?}",
            w.fviews
        );
        assert_eq!(w.view_start(), Some(1536));
        // "Spectrum of the signal" is of the whole selection: the time bar does nothing.
        w.mode = PpMode::Spectrum;
        let acts = step(&mut h, &mut w, None, Some(arrow));
        assert_eq!(w.view_start(), Some(1536));
        assert!(previews(&acts).is_empty(), "{acts:?}");
    }

    /// A flat (all-zero) record has no line: a click sets neither BR nor Carrier.
    #[test]
    fn click_on_a_flat_record_sets_nothing() {
        let z = sa_core::Signal::new(
            sa_core::Samples::Real(vec![0.0f32; 20_000].into()),
            8000.0,
            "t",
        );
        for am in [true, false] {
            let mut w = live_win(1800.0, 1200.0);
            (w.isd.params.am, w.isd.params.xn) = (am, !am);
            let _ = frame_actions(&mut w, &z);
            assert!(w.preview.is_some());
            for f in [
                10.0,
                600.0,
                1200.0,
                3990.0,
                4.0 * 1800.0,
                4.0 * 1800.0 + 900.0,
            ] {
                assert!(!w.click_live(f, 40.0), "am {am}: click {f}");
            }
            assert_eq!((w.params.carrier, w.params.br), (1800.0, 1200.0));
        }
    }

    /// A failed re-computation keeps the old graph, marked "Not updated" with the reason; the
    /// next good one clears the mark.
    #[test]
    fn failed_recompute_marks_the_graph_stale() {
        let s = shaped(sa_gen::Constellation::Bpsk, 1800.0, 40_000, false, 3);
        let mut w = live_win(1800.0, 1200.0);
        let _ = frame_actions(&mut w, &s);
        assert!(w.preview.is_some() && w.stale_note().is_none());
        let tiny =
            sa_core::Signal::new(sa_core::Samples::Real(vec![0.1f32; 20].into()), 8000.0, "t");
        w.isd.params.blocks = 10;
        let _ = frame_actions(&mut w, &tiny);
        let note = w.stale_note().expect("stale");
        assert!(
            note.starts_with("Not updated:") && note.contains("too short"),
            "{note}"
        );
        assert_eq!(
            w.preview.as_ref().unwrap().params.blocks,
            30,
            "the old graph stays"
        );
        w.isd.params.blocks = 20;
        let _ = frame_actions(&mut w, &s);
        assert!(w.stale_note().is_none());
        assert_eq!(w.preview.as_ref().unwrap().params.blocks, 20);
    }
}
