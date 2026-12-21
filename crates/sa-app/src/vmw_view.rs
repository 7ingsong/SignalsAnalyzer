//! VMW mode of the WaveForm window (V-1…V-9, spec §4.6): raster display of the "keying
//! voltage". SA switches the WF window itself into VMW with `- VMW -` and back with
//! `WaveForm`; this panel is the body of the WF window in that mode.
//!
//! Layout as in SA 6.2.1.8+ (shots item12_6, item203_2):
//! * top row: strobe combo (list `S 1 … S 1000` of SA 6.2.6.7, any step 1…1000 typed;
//!   U-28) · `Y scale - N` (row height 1…10 px) · `As time` (line time = N × Δt of the V
//!   markers, V-8) · `WaveForm` (back to WF) · big `TS SS:mmm.uuu.nnn` read-out where a left /
//!   right click on a digit adds / subtracts one unit of that digit (6.0.5.21) · `Info` (the
//!   window's one Info flag, shared with WF, U-28) · `More ▾` (our extras: fine regulator,
//!   straighten by angle, Auto align, Multitone grid… — T-25 on the document, #31), a toggle
//!   of a panel under the top row that stays open until `More ▴` or its × (V-17, #36);
//! * the raster with the right scroll bar = shift relative to zero (it moves both colour
//!   levels) and the bottom scroll bar = navigation in the file; at the right the colour strip
//!   of the sonogram (V-6, [`crate::color_strip`]): histogram of the raster values, draggable
//!   Top / Bottom, Auto, palette on right click — it replaces SA's Bright (gamma) and our old
//!   Contrast;
//! * the V markers inside the raster (V-7): green ▼ triangles at the top and a line through
//!   all rows. They are the document's V markers (shared with WaveForm and the sonogram): an
//!   absolute time `t` is drawn at the column `frac((t − start) / TS)`, where it lies in the
//!   raster's rows. As in U-13, a marker is grabbed by its ▼ in the band at the top of the
//!   raster (not by its line); dragging it by `dx` pixels moves it by `dx / width × TS`;
//!   between the two ▼ in that band a drag moves both, dT kept (V-18, U-5). A
//!   left-drag elsewhere sets a new pair, or, with a locked marker, moves the other marker to
//!   the time under the pointer. Info shows `dT`, `S = 1/dT` and `TSs = 1/TS`. V-15: the
//!   later marker is drawn relative to the earlier (`pair_columns`): exactly one line
//!   after it, on the right edge; a ▼ released within [`SNAP_EDGE`] of an edge or past it stops on it
//!   exactly (a sub-sample position), so dT = TS can be set by hand as in SA;
//! * bottom row: `TS` field (type, Enter) + the extremely non-linear line-time regulator; with
//!   `As time` on, the regulator steps TS in whole multiples of the markers' Δt (1×, 2×, 3× …,
//!   V-8).
//! * Right-drag draws a line along a slanted feature; on release T is corrected so that the
//!   feature becomes vertical (V-4). **Auto align** measures the period from the FFT
//!   autocorrelation in a background job (≈ 1e-7 relative).
//! * The raster is computed in a background job for the visible rows only, `O(pixels)`
//!   whatever the file length (V-5); the old image stays until the new one is ready.
//!
//! The initial TS (V-9) is the Δt of the V markers with their sub-sample refinement (U-23):
//! from WaveForm the refined Δt of a peak snap, from the ACF window the refined lag.
//!
//! Stage 2 (#14, not in SA except the scales' look):
//! * **Scales** (V-10, the U-21 code of [`crate::scales`], Options ▸ Show scales): X = the
//!   offset within the line, 0…TS (`ms`), with the `TS` label at the line's end; Y = the
//!   absolute file time of each row.
//! * **Zoom / pan** (V-11, the rule of every plot): pinch or ⌘/Ctrl + wheel zooms X around the
//!   pointer (a window of the line, out to the whole line [`X_MAX_LINES`] = TS, as in SA;
//!   GitHub #39), Alt + wheel zooms Y
//!   (pixels per row; below 1 px several rows merge into one pixel row — their mean, or
//!   min / max with `Peak` — nothing is dropped). Vertical scroll pans the rows in whole rows
//!   over the whole record (the phase of row 0 stays), horizontal scroll (Shift + wheel) pans
//!   X. A double-click on a scale resets that axis (X: 0…TS; Y: the `Y scale` preset). `Y
//!   scale - N` and the strobe step stay as presets. The right scroll bar stays the colour
//!   shift of V-6; the bottom scroll bar stays the navigation in the file.
//! * **Row markers** (V-12): two horizontal markers on rows (absolute times of their rows'
//!   starts), with ▶ triangles in the band at the left of the raster: on a triangle that
//!   marker moves, between the two both move, Shift + left-drag in the raster sets a new pair.
//!   With the V markers they form a crosshair. Info shows `H1`, `H2` and `dH` (rows, s). They
//!   are saved in sessions and are Undo steps (as the V markers).
//! * **Cursor read-out** (V-13): row, row time, offset within the line and the value under
//!   the pointer (as on the colour strip), in a box at the bottom of the raster.
//! * **Markers off / on and full reset** (V-16, GitHub issue #24, the rule of every plot): a
//!   double-click in the raster hides the window's markers — the V markers, the WF window's
//!   H pair and the row markers — and the next one shows them ([`VmwOut::toggle_markers`],
//!   the WF window does the V / H part; one Undo step; a hidden marker is none in a session);
//!   `As time` stays on while the WF holds the V markers hidden ([`VmwPanel::set_v_hidden`]);
//!   once they are dropped it goes off unless a new V pair gives a dT. A double-click on a scale still resets only
//!   that axis. `Zoom: full reset` (the red ✕ at the left of the bottom row, as in WF's lower
//!   toolbar) resets both: X = 0…TS, Y = the `Y scale` preset.

use eframe::egui::{self, Color32, ColorImage, RichText, Sense, Stroke, TextureHandle};
use sa_analysis::fsk::vmw::{self, Combine, RasterView};
use sa_analysis::levels::Histogram;
use sa_core::Signal;
use sa_jobs::{JobHandle, JobOutcome};
use sa_render::colormap::{LevelHandle, bipolar_drag, bipolar_levels, is_signed};
use sa_render::{LevelMap, Palette};

use crate::color_strip::{self, ColorStrip, StripAxis, StripScale};
use crate::marker_tri::{self, TriDir, TriSize};
use crate::ui_kit;

/// Raster values and the parameters they were made with.
struct Raster {
    key: RasterView,
    /// Points per data row it was made for (drawn with it while a new one is computed).
    row_h: f32,
    values: Vec<f32>,
    /// 1 % / 99 % quantiles (the automatic levels).
    q: (f32, f32),
    /// Smallest / largest finite value.
    ext: (f32, f32),
    /// Median of the finite values.
    median: f32,
    /// Histogram of the values (signal units).
    hist: Option<Histogram>,
}

/// Strobe steps offered in the list, SA 6.2.6.7's `S 1 … S 1000` (any 1…1000 can be typed,
/// U-28).
pub const STROBES: [u32; 10] = [1, 10, 20, 40, 80, 150, 300, 500, 800, 1000];
/// Largest multiple of Δt offered by the As time regulator (V-8).
pub const MAX_MULT: u32 = 1000;
/// Size of the V markers' ▼ and the row markers' ▶ in the style in use (U-34): the depth of
/// the bands where a marker is grabbed (U-13, [`TriSize::band`], at least 12 points as before
/// U-34) and the pick distance along them ([`TriSize::pick`]) are those of the drawn
/// triangle, outline included.
fn tri() -> TriSize {
    marker_tri::marker().with_min_band(12.0)
}
/// A dragged ▼ released within this distance of a raster edge snaps to it (points, V-15).
pub const SNAP_EDGE: f32 = 4.0;
/// Tolerance (lines) of "the later marker is exactly one line after the earlier" (V-15).
const EDGE_EPS: f64 = 1e-9;
/// Accepted spread of the raster in display units before the strip's unit and origin are
/// chosen again ([`display_unit`]).
const DISPLAY_BAND: (f64, f64) = (10.0, 1e5);
const MARKER: Color32 = Color32::from_rgb(220, 220, 220);
const MARK_TRI: Color32 = Color32::from_rgb(40, 160, 40);
const LOCKED: Color32 = Color32::from_rgb(235, 50, 50);
const BACKGROUND: Color32 = Color32::from_rgb(0, 0, 40);
/// Bins of the raster histogram (V-6).
const HIST_BINS: usize = 400;
/// Widest X view (V-11, GitHub #39), in lines: one line (TS), as in SA.
pub const X_MAX_LINES: f64 = 1.0;
/// Fewest samples the X view spans (V-11).
const X_MIN_SAMPLES: f64 = 8.0;
/// Largest Y zoom (V-11), pixels per row.
pub const Y_MAX_PX: f64 = 40.0;
/// Y zoom a session stores for "zoomed out over the whole record" ([`VmwPanel::y_zoom`]):
/// below the whole-record zoom of any raster (merges are capped at 1e9 rows), so a session
/// read by an older version shows the whole record too.
const Y_FIT: f64 = 1e-9;
/// Colour of the row markers (V-12).
const ROW_MK: Color32 = Color32::from_rgb(240, 200, 60);
/// Colour of the `TS` multiples on the X scale (V-10).
const TS_TICK: Color32 = Color32::from_rgb(240, 200, 60);

/// What the WF window must do after the VMW panel was drawn.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct VmwOut {
    /// `WaveForm` pressed: back to the WF mode.
    pub back: bool,
    /// The V markers were moved in the raster (V-7): their new samples.
    pub markers: Option<(usize, usize)>,
    /// The same pair at sub-sample positions (samples, V-15), in the order of `markers`: a
    /// ▼ snapped to a raster edge lands between samples (start + n·TS, or one line after the
    /// start of the other marker's line) so that dT = TS exactly; the WF keeps the fraction
    /// as the marker's sub-sample refinement (U-23). A marker moved by hand without a snap,
    /// a new pair and the pointer's marker of a locked-marker drag are on their samples (no
    /// fraction); the other / locked marker keeps its refined position.
    pub marker_pos: Option<(f64, f64)>,
    /// The `Info` check box was switched (U-28): the window's one Info flag, shared with the
    /// WaveForm mode.
    pub info: Option<bool>,
    /// A double-click in the raster (V-16, U-2): the window's markers off, the next one: back
    /// on. The WF window toggles its V and H markers and calls
    /// [`VmwPanel::hide_markers`] / [`VmwPanel::show_markers`] for the row markers.
    pub toggle_markers: bool,
    /// A marker drag started in the raster (V or row markers): markers hidden by a
    /// double-click no longer come back (V-16, as in WF).
    pub new_markers: bool,
    /// `More ▾ › Multitone grid…` (T-25, #31): open the tool on the document's V × H
    /// selection.
    pub multitone: bool,
}

/// The document's V markers as the WF window passes them to the raster (V-7).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct VmwMarkers {
    /// Both markers in samples, with their sub-sample refinements (U-23).
    pub span: Option<(f64, f64)>,
    /// Both markers' samples (the document's selection), in the order of `span`.
    pub samples: Option<(usize, usize)>,
    /// The locked (red) marker's sample (U-13): it does not move.
    pub locked: Option<usize>,
}

impl VmwMarkers {
    /// Whether marker `i` (0 / 1) is the locked one.
    fn is_locked(&self, i: usize) -> bool {
        match (self.samples, self.locked) {
            (Some((a, b)), Some(l)) => [a, b][i] == l,
            _ => false,
        }
    }

    /// The locked marker's sample if it is one of the pair.
    fn locked_marker(&self) -> Option<usize> {
        (0..2).find(|&i| self.is_locked(i)).and(self.locked)
    }
}

fn yes_one() -> u32 {
    1
}

/// Session state of the VMW raster ([`VmwPanel::session_state`]). Sessions saved before V-6
/// had `gamma`, `offset` and `contrast` (ignored now) and no palette / levels: they open with
/// the grey palette and automatic levels.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct VmwState {
    pub t0: f64,
    pub coarse: f64,
    pub fine: f64,
    pub angle_step: f64,
    pub step: u32,
    pub row_px: u32,
    pub start_s: f64,
    pub as_time: bool,
    /// Palette of the raster (V-6); `None` in older sessions.
    #[serde(default)]
    pub palette: Option<Palette>,
    /// The palette follows SA's default ([`default_palette`], V-14): not chosen by the user.
    /// Absent (older sessions): `palette` is the user's choice, except the old default SA.
    #[serde(default)]
    pub palette_default: Option<bool>,
    /// Manual Bottom / Top levels in the signal's units; `None`: automatic.
    #[serde(default)]
    pub levels: Option<(f32, f32)>,
    /// `As time` multiple N (TS = N × Δt, V-8).
    #[serde(default = "yes_one")]
    pub mult: u32,
    /// X view (V-11): left edge and span in lines (TS = 1); `None`: 0…TS.
    #[serde(default)]
    pub x_view: Option<(f64, f64)>,
    /// Y zoom (V-11), pixels per row; `None`: `row_px`.
    #[serde(default)]
    pub y_zoom: Option<f64>,
    /// How merged rows / samples are combined (V-11).
    #[serde(default)]
    pub combine: Combine,
    /// Row markers (V-12): absolute times (s) of their rows' starts.
    #[serde(default)]
    pub row_markers: Option<(f64, f64)>,
}

/// A row-marker drag (V-12).
#[derive(Debug, Clone, Copy, PartialEq)]
enum RowDrag {
    /// Marker `i` follows the row under the pointer.
    One(usize),
    /// Both move by whole rows (Δt kept): their times and the row of the press.
    Both { orig: (f64, f64), press_row: f64 },
    /// A new pair from the row of the press (Shift + left-drag).
    New { orig: f64 },
}

/// What the ▶ band at the left of the raster has under the pointer (V-12).
#[derive(Debug, Clone, Copy, PartialEq)]
enum RowHit {
    One(usize),
    Between,
}

/// What the pointer is over in the raster (cursor shape).
#[derive(Debug, Clone, Copy, PartialEq)]
enum Hover {
    None,
    /// A V marker's ▼ (locked or not).
    V(bool),
    /// The ▼ band between the two V markers (V-18): a drag moves both.
    VPair,
    /// The row markers' ▶ band.
    Row(RowHit),
}

/// Cursor read-out (V-13).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Readout {
    /// Data row under the pointer (0 = the first row of the view); zoomed out the first of
    /// the pixel row's rows.
    pub row: i64,
    /// Data rows merged into that pixel row (V-11).
    pub rows: u32,
    /// Absolute time of the row's start, s.
    pub row_time: f64,
    /// Offset within the line, s (past TS when the X view runs past the line).
    pub offset: f64,
    /// Absolute time under the pointer, s.
    pub time: f64,
    /// Value of the pixel under the pointer (signal units); `None` while the raster of the
    /// view is computed (`pending`) or where the pixel has no data (past the record, NaN).
    pub value: Option<f32>,
    /// The raster of this view is not ready yet.
    pub pending: bool,
}

/// Wheel / trackpad of one frame over the raster (V-11): vertical scroll pans the rows,
/// horizontal scroll (Shift + wheel) pans X, pinch or ⌘/Ctrl + wheel zooms X, Alt + wheel
/// zooms Y.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VmwWheel {
    pub pan_x: f32,
    pub pan_y: f32,
    pub zoom_x: f64,
    pub zoom_y: f64,
}

/// [`VmwWheel`] from egui's scroll delta, zoom delta and Alt (the shared rule of
/// [`crate::plot_util::wheel_from`], with the scroll split by direction).
pub fn vmw_wheel(scroll: [f32; 2], zoom: f32, alt: bool) -> VmwWheel {
    let w = crate::plot_util::wheel_from(scroll, zoom, alt);
    let fin = |v: f32| if v.is_finite() { v } else { 0.0 };
    VmwWheel {
        pan_x: if alt { 0.0 } else { fin(scroll[0]) },
        pan_y: if alt { 0.0 } else { fin(scroll[1]) },
        zoom_x: w.zoom_x,
        zoom_y: w.zoom_y,
    }
}

/// What a left-drag in the raster does (V-7).
#[derive(Debug, Clone, Copy, PartialEq)]
enum DragKind {
    /// One marker, grabbed by its ▼: `orig` = its refined position at the press (samples),
    /// `other` = the other marker's sample (unchanged), `other_pos` its refined position,
    /// `grab_dx` = press x − x of the grabbed copy of the ▼ (V-15: the ▼'s screen x during the
    /// drag is the pointer's x − `grab_dx`).
    Move {
        orig: f64,
        other: usize,
        other_pos: f64,
        grab_dx: f32,
    },
    /// V-18: both markers grabbed between their ▼ in the top band move by the same amount
    /// (dT kept): `orig` = their refined positions at the press (samples, in the order of
    /// the span), `xs0` = the screen x of the leftmost drawn copy of the earlier ▼ and `xe0`
    /// of the rightmost drawn copy of the later ▼ at the press (the copies that reach an
    /// edge first).
    MoveBoth {
        orig: (f64, f64),
        xs0: f32,
        xe0: f32,
    },
    /// A new pair from `orig` (the time under the press, samples).
    NewPair { orig: f64 },
    /// U-13: with a locked marker the pair becomes (locked, the time under the pointer);
    /// `locked_pos` = the locked marker's refined position (samples, it keeps it).
    ToPointer { locked: usize, locked_pos: f64 },
}

/// A V-marker drag in the raster in progress.
#[derive(Debug, Clone, Copy)]
struct MarkDrag {
    /// x of the press (points).
    press_x: f32,
    kind: DragKind,
    /// TS at the press (it stays during the drag, V-8).
    ts: f64,
    /// Width of the raster (points).
    width: f32,
    /// Lines spanned by the width (V-11).
    xspan: f64,
}

/// VMW state of a WF window.
pub struct VmwPanel {
    salt: u64,
    /// `Multitone grid…` was clicked (reported once in [`VmwOut::multitone`]).
    multitone_req: bool,
    /// The `More` panel is open (V-17): it stays open until `More ▴` or its × is pressed.
    more_open: bool,
    /// The values shown (a real record is shared, I/Q is converted once in a job).
    x: Option<std::sync::Arc<[f32]>>,
    /// Component of an I/Q record: 0 = I, 2 = |z| (the WF's selection).
    comp: usize,
    /// Conversion of an I/Q record to the component, in the background.
    src_job: Option<JobHandle<std::sync::Arc<[f32]>>>,
    /// Auto align requested before the values were ready.
    pending_align: bool,
    /// Samples in the record, and whether it is I/Q.
    len: usize,
    complex: bool,
    sr: f64,
    /// Base line length, s.
    t0: f64,
    /// Coarse (log) and fine regulators.
    coarse: f64,
    fine: f64,
    angle_step: f64,
    step: u32,
    row_px: u32,
    start_s: f64,
    /// `As time`: the regulator steps the line time in multiples `mult` × Δt of the V markers
    /// (V-8). Switching it on does not change TS (V-15, "the check box breaks nothing").
    as_time: bool,
    mult: u32,
    /// TS is bound to `mult` × Δt (V-8): it follows a new Δt of the markers. Set when TS is
    /// a multiple at the switch-on (or the session restore) and by the arrows / regulator;
    /// `false` while As time is on with a TS of the user's that is not a multiple.
    bound: bool,
    /// The Δt TS was last bound to (a new Δt sets TS = `mult` × it).
    bound_dt: Option<f64>,
    /// Check on the next frame (with the markers' Δt) whether TS is a multiple: a restored
    /// session with As time on, or the switch-on without markers' Δt at hand.
    bind_check: bool,
    /// Palette of the raster (V-6).
    palette: Palette,
    /// The user chose `palette` (strip menu, screenshot key, session); otherwise it follows
    /// [`default_palette`] of the source's units (V-14).
    palette_chosen: bool,
    /// Bottom / Top colour levels in the signal's units (V-6).
    levels: (f32, f32),
    /// The levels follow each new raster (1 % / 99 % quantiles).
    auto_levels: bool,
    /// Display units of the colour strip: `(unit, origin)`, display = `(value − origin) ×
    /// unit` ([`display_unit`], origin = the raster's median). Chosen again with every new
    /// raster while the user has not scrolled / zoomed the strip's axis, and whenever the
    /// raster's spread leaves [`DISPLAY_BAND`] display units.
    disp: Option<(f32, f64)>,
    strip: ColorStrip,
    /// Width of the strip (points): each frame takes the max of this,
    /// [`color_strip::values_reserve`] (room for the usual labels before the first raster: one
    /// raster pass when VMW opens) and the labels' need, so it only grows. 0 when the panel
    /// opens and when the source or the display unit changes: the next frame starts again
    /// from the reserve — a width that followed every frame's labels would resize the
    /// raster, start a new raster job, change the labels again …
    strip_w: f32,
    /// The raster whose histogram the strip shows (its key), `None` after `disp` changed.
    strip_key: Option<RasterView>,
    job: Option<JobHandle<Raster>>,
    /// Raster jobs started (tests: one pass when VMW opens, V-6).
    #[cfg(test)]
    raster_jobs: u32,
    /// What the running raster job computes (a stale one is cancelled, V-11).
    job_key: Option<(RasterView, f32)>,
    /// A cancelled raster job that has not ended yet: no new raster job starts before it
    /// ends, the latest view waits (it is computed then). Each job's rows run on rayon's
    /// global pool; a worker waiting in a `join` of one job steals and runs the others'
    /// tasks on its own stack, so a burst of view changes that piled up jobs (one per frame)
    /// nested them until a worker's stack overflowed. At most one runs now, plus this one
    /// draining (it stops at its next row).
    stale_job: Option<JobHandle<Raster>>,
    raster: Option<Raster>,
    tex: Option<TextureHandle>,
    tex_key: Option<(RasterView, u32, u32, Palette)>,
    /// X view (V-11): left edge and span, in lines (TS = 1).
    xv: (f64, f64),
    /// Y zoom (V-11) the user chose: pixels per data row; below 1 several rows merge
    /// ([`VmwPanel::merge`]). Never clamped by the raster's height: what is drawn and mapped is
    /// [`VmwPanel::y_zoom`].
    yzoom: f64,
    /// Smallest Y zoom at the raster's current height (the whole record, [`VmwPanel::y_min`]),
    /// set each frame; 0 before the first frame.
    y_floor: f64,
    /// Zoomed out over the whole record (the wheel stopped at [`Self::y_floor`]): the Y zoom
    /// follows the floor of every raster height (More panel, window size) until a zoom in,
    /// a `Y scale` preset or a reset.
    y_fit: bool,
    combine: Combine,
    /// Vertical wheel pan not yet a whole row (points).
    pan_acc: f32,
    /// Row markers (V-12): absolute times (s) of their rows' starts.
    rmarks: Option<(f64, f64)>,
    rdrag: Option<RowDrag>,
    /// Row markers hidden by a double-click (V-16): the next double-click brings them back.
    rstash: Option<(f64, f64)>,
    /// The WF window holds the V markers hidden by a double-click (V-16), set by the WF
    /// window every frame ([`VmwPanel::set_v_hidden`]): `As time` stays on without the V
    /// markers' dT and works again when they come back; once the hidden markers are dropped
    /// (a new marker drag) it goes off as without markers.
    v_hidden: bool,
    /// Values in Hz (a phase-detector output): the read-out's unit (V-13).
    hz: bool,
    /// Cursor read-out of the last frame (V-13).
    readout: Option<Readout>,
    /// The raster this frame's view needs (V-13: the read-out only reads a matching one).
    view_key: Option<RasterView>,
    /// Ticks of the X / Y scales of the last frame (V-10).
    last_ticks: [Vec<crate::scales::Tick>; 2],
    line: Option<(egui::Pos2, egui::Pos2)>,
    /// V-marker drag in the raster (V-7).
    mdrag: Option<MarkDrag>,
    status: Option<String>,
    /// Automatic alignment in the background: `(T used, result)`.
    align_job: Option<JobHandle<(f64, Option<vmw::PeriodFit>)>>,
    /// The raster rectangle of the last frame (tests).
    last_rect: egui::Rect,
    /// The earlier V marker of this frame (s), the anchor of a TS change by As time (V-15).
    pair_start: Option<f64>,
}

impl std::fmt::Debug for VmwPanel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VmwPanel")
            .field("salt", &self.salt)
            .finish_non_exhaustive()
    }
}

/// SA's VMW palette for a source (V-14): "SA violet" for a phase-detector output (values in
/// Hz), "SA red" otherwise.
pub fn default_palette(hz: bool) -> Palette {
    if hz {
        Palette::SaVmwPhase
    } else {
        Palette::SaVmwRed
    }
}

/// Display units per signal unit of the colour strip (V-6): a power of ten that puts the
/// spread `ext.1 − ext.0` of the raster at 100…1000 display units, so the strip's limits
/// (range ≥ 0.1, the floor of [`LevelMap`]) never bite, whatever the signal's units (Hz after
/// the phase detector, amplitudes of 1e-4 …).
pub fn display_unit(ext: (f32, f32)) -> f32 {
    let spread = effective_spread(ext);
    if !(spread.is_finite() && spread > 0.0) {
        return 1.0;
    }
    let k = 2.0 - spread.log10().floor();
    10f64.powf(k).clamp(1e-20, 1e20) as f32
}

/// Spread of the raster values for the strip's unit: `ext.1 − ext.0`, at least a millionth of
/// their magnitude (a flat raster); 0 for non-finite extremes.
pub fn effective_spread(ext: (f32, f32)) -> f64 {
    if !(ext.0.is_finite() && ext.1.is_finite()) {
        return 0.0;
    }
    (f64::from(ext.1) - f64::from(ext.0))
        .abs()
        .max(f64::from(ext.0.abs().max(ext.1.abs())) * 1e-6)
}

/// The automatic levels (V-6): Bottom / Top at the 1 % / 99 % quantiles `q`, at least a
/// thousandth of the raster's spread `ext` apart (a flat raster still maps).
pub fn auto_levels(q: (f32, f32), ext: (f32, f32)) -> (f32, f32) {
    // f64: spreads of values near f32::MAX overflow f32.
    let (e0, e1) = (f64::from(ext.0), f64::from(ext.1));
    let min = ((e1 - e0).abs() * 1e-3)
        .max(e0.abs().max(e1.abs()) * 1e-6)
        .max(f64::from(f32::MIN_POSITIVE) * 1e6);
    let (lo, hi) = (q.0.min(q.1), q.0.max(q.1));
    if f64::from(hi) - f64::from(lo) >= min {
        (lo, hi)
    } else {
        let c = 0.5 * (f64::from(lo) + f64::from(hi));
        let lim = f64::from(f32::MAX);
        (
            (c - 0.5 * min).clamp(-lim, lim) as f32,
            (c + 0.5 * min).clamp(-lim, lim) as f32,
        )
    }
}

/// Quantiles, extremes, median and the histogram of the finite raster values.
type RasterStats = ((f32, f32), (f32, f32), f32, Option<Histogram>);

fn raster_stats(values: &[f32]) -> RasterStats {
    let mut v: Vec<f32> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if v.is_empty() {
        return ((0.0, 1.0), (0.0, 1.0), 0.0, None);
    }
    v.sort_by(f32::total_cmp);
    let q = (v[v.len() / 100], v[(v.len() * 99) / 100]);
    let median = v[v.len() / 2];
    let ext = (v[0], v[v.len() - 1]);
    // f64: the spread of values near f32::MAX overflows f32.
    let spread = f64::from(ext.1) - f64::from(ext.0);
    let bin = (spread / HIST_BINS as f64).max(f64::from(f32::MIN_POSITIVE));
    let n = ((spread / bin).floor() as usize + 1).clamp(1, HIST_BINS + 1);
    let mut counts = vec![0u32; n];
    for &x in &v {
        let i = (((f64::from(x) - f64::from(ext.0)) / bin).floor().max(0.0) as usize).min(n - 1);
        counts[i] += 1;
    }
    let bin = bin as f32;
    let hist = Histogram {
        lo_db: ext.0,
        bin_db: bin,
        counts,
    };
    (q, ext, median, Some(hist))
}

/// Column (0…1 of the row) where the absolute time `t` lies in a raster starting at `start`
/// with line time `ts` (V-7): `frac((t − start) / ts)`. Exact for every strobe step (rows
/// start at whole multiples of `ts`).
pub fn marker_column(t: f64, start: f64, ts: f64) -> f64 {
    if !(ts > 0.0 && ts.is_finite()) {
        return 0.0;
    }
    let c = ((t - start) / ts).rem_euclid(1.0);
    // A whole number of lines off by rounding (0.000…1 or 0.999…): column 0, not the right
    // edge (V-15: a row start computed as start + n·TS and stored as sample + fraction).
    if c < 1e-9 || 1.0 - c < 1e-9 { 0.0 } else { c }
}

/// `As time` (V-8): TS = `n` × `dt`.
pub fn multiple_period(dt: f64, n: u32) -> f64 {
    dt * f64::from(n.max(1))
}

/// Largest `As time` multiple (V-8): TS stays within the record, at most [`MAX_MULT`].
pub fn max_multiple(dt: f64, dur: f64) -> u32 {
    if !(dt > 0.0 && dur.is_finite()) {
        return 1;
    }
    ((dur / dt).floor().min(f64::from(MAX_MULT)) as u32).max(1)
}

/// The multiple nearest to the line time `ts` when `As time` is switched on (V-8).
pub fn nearest_multiple(ts: f64, dt: f64, max: u32) -> u32 {
    if !(dt > 0.0 && ts.is_finite()) {
        return 1;
    }
    ((ts / dt).round().clamp(1.0, f64::from(max.max(1)))) as u32
}

/// Whether `ts` is `n` × `dt` within 1e-9 relative (V-15: As time keeps a TS that is not).
pub fn is_multiple(ts: f64, dt: f64, n: u32) -> bool {
    n >= 1 && dt > 0.0 && (ts - multiple_period(dt, n)).abs() <= 1e-9 * ts.abs()
}

/// One click on an arrow of the As time regulator (V-8, V-15): up = N + 1 up to 10 (1×, 2×,
/// 3× … as SA's scroll arrows), then N + ⌊N / 10⌋ (about +10 %, non-linear), within
/// 1…`max`; down = the exact inverse: the largest M < N whose up step is at most N (so ‹
/// undoes ›, except where › stopped at `max`), at least 1.
pub fn step_mult(n: u32, up: bool, max: u32) -> u32 {
    let max = max.max(1);
    let n = n.clamp(1, max);
    // The up step without the `max` limit (u64: no overflow).
    let up_of = |m: u64| m + (m / 10).max(1);
    if up {
        return up_of(u64::from(n)).min(u64::from(max)) as u32;
    }
    let n64 = u64::from(n);
    // up(m) ≈ 1.1 m: start near n / 1.1 and correct by a few steps.
    let mut m = (n64 * 10 / 11).clamp(1, n64.saturating_sub(1).max(1));
    while m + 1 < n64 && up_of(m + 1) <= n64 {
        m += 1;
    }
    while m > 1 && up_of(m) > n64 {
        m -= 1;
    }
    m as u32
}

/// Columns (0…1 of the line) of the V markers `s ≤ e` (absolute times, s) in a raster from
/// `start` with line time `ts` (V-15): the earlier at [`marker_column`]; the later at
/// `col(s) + (e − s) / TS` when that is exactly 1 (within 1e-9 line), i.e. on the right edge
/// of the earlier one's line — so `s` at a row start and `e = s + TS` show on both edges —
/// else at its own [`marker_column`] (wrapped, as V-7). The `bool` is `true` for a later
/// marker on the right edge (column 1).
#[cfg(test)]
pub fn pair_columns(s: f64, e: f64, start: f64, ts: f64) -> (f64, (f64, bool)) {
    let cs = marker_column(s, start, ts);
    if !(ts > 0.0 && ts.is_finite()) {
        return (cs, (marker_column(e, start, ts), false));
    }
    let ce = cs + (e - s) / ts;
    if (ce - 1.0).abs() <= EDGE_EPS {
        (cs, (1.0, true))
    } else {
        (cs, (marker_column(e, start, ts), false))
    }
}

impl VmwPanel {
    /// New panel on component `comp` (I/Q: 0 = I, 2 = |z|): T = `t` (the last Δt measured
    /// in WF, V-9) or 100 ms, starting at `start` s.
    pub fn new(salt: u64, signal: &Signal, comp: usize, t: Option<f64>, start: f64) -> VmwPanel {
        let sr = signal.info.sample_rate;
        let t0 = t
            .filter(|t| *t * sr > 8.0)
            .unwrap_or_else(|| 0.1f64.min(signal.info.duration_secs() / 4.0).max(16.0 / sr));
        let mut strip = ColorStrip::default();
        strip.scale = StripScale::values(1.0, 0.0);
        let mut p = VmwPanel {
            salt,
            multitone_req: false,
            more_open: false,
            x: None,
            comp: usize::MAX,
            src_job: None,
            pending_align: false,
            len: signal.info.len,
            complex: signal.info.kind == sa_core::SignalKind::Complex,
            sr,
            t0,
            coarse: 0.0,
            fine: 0.0,
            angle_step: 1.0,
            step: 1,
            row_px: 2,
            start_s: start,
            as_time: false,
            mult: 1,
            bound: false,
            bound_dt: None,
            bind_check: false,
            // Options ▸ Default palette ▸ VMW (U-35): a palette there is as if chosen (kept
            // whatever the units, saved as such); Auto (SA) follows the units (V-14).
            palette: crate::palette_defaults::vmw().unwrap_or(default_palette(false)),
            palette_chosen: crate::palette_defaults::vmw().is_some(),
            levels: (0.0, 1.0),
            auto_levels: true,
            disp: None,
            strip,
            strip_w: 0.0,
            strip_key: None,
            job: None,
            #[cfg(test)]
            raster_jobs: 0,
            job_key: None,
            stale_job: None,
            raster: None,
            tex: None,
            tex_key: None,
            xv: (0.0, 1.0),
            yzoom: 2.0,
            y_floor: 0.0,
            y_fit: false,
            combine: Combine::Mean,
            pan_acc: 0.0,
            rmarks: None,
            rdrag: None,
            rstash: None,
            v_hidden: false,
            hz: false,
            readout: None,
            view_key: None,
            last_ticks: [Vec::new(), Vec::new()],
            line: None,
            mdrag: None,
            status: None,
            align_job: None,
            last_rect: egui::Rect::NOTHING,
            pair_start: None,
        };
        p.set_source(signal, comp);
        p
    }

    /// Settings a session stores (E-5): line time, regulators, strobe, start, As time with
    /// its multiple, palette and levels.
    pub fn session_state(&self) -> VmwState {
        VmwState {
            t0: self.t0,
            coarse: self.coarse,
            fine: self.fine,
            angle_step: self.angle_step,
            step: self.step,
            row_px: self.row_px,
            start_s: self.start_s,
            as_time: self.as_time,
            palette: Some(self.palette),
            palette_default: Some(!self.palette_chosen),
            levels: (!self.auto_levels).then_some(self.levels),
            mult: self.mult,
            x_view: (self.xv != (0.0, 1.0)).then_some(self.xv),
            y_zoom: if self.y_fit {
                Some(Y_FIT)
            } else {
                (self.yzoom != f64::from(self.row_px)).then_some(self.yzoom)
            },
            combine: self.combine,
            row_markers: self.rmarks,
        }
    }

    /// Restore [`VmwPanel::session_state`] (non-finite / out-of-range values are ignored);
    /// the raster is recomputed.
    pub fn restore_session(&mut self, s: &VmwState) {
        let fin = |v: f64| v.is_finite();
        if fin(s.t0) && s.t0 * self.sr > 1.0 {
            self.t0 = s.t0;
        }
        if fin(s.coarse) {
            self.coarse = s.coarse;
        }
        if fin(s.fine) {
            self.fine = s.fine;
        }
        if fin(s.angle_step) && s.angle_step > 0.0 {
            self.angle_step = s.angle_step;
        }
        self.step = s.step.clamp(1, 1000);
        self.row_px = s.row_px.clamp(1, 10);
        // V-11: row 0 may start up to one row before the record (whole rows, phase kept).
        let kt = self.period() * f64::from(self.step);
        if fin(s.start_s) && s.start_s >= -kt {
            self.start_s = s.start_s;
        }
        self.yzoom = match s.y_zoom {
            Some(z) if fin(z) && z > 0.0 => z.min(Y_MAX_PX),
            _ => f64::from(self.row_px),
        };
        // A zoom at or below [`Y_FIT`]: zoomed out over the whole record.
        self.y_fit = self.yzoom <= Y_FIT;
        self.xv = match s.x_view {
            Some((a, w)) if fin(a) && fin(w) && w > 0.0 => {
                let (lo, hi) = crate::plot_util::clamp_range(
                    (a, a + w),
                    (0.0, X_MAX_LINES),
                    self.x_min_span(),
                );
                (lo, hi - lo)
            }
            _ => (0.0, 1.0),
        };
        self.combine = s.combine;
        self.rmarks = s
            .row_markers
            .filter(|(a, b)| fin(*a) && fin(*b))
            .map(|(a, b)| (a.min(b), a.max(b)));
        self.as_time = s.as_time;
        self.mult = s.mult.clamp(1, MAX_MULT);
        // The saved TS stays (V-15): bound only if it is a multiple of the markers' Δt.
        self.bound = false;
        self.bound_dt = None;
        self.bind_check = s.as_time;
        // Sessions before V-6: the grey look they had; before V-14: the old default SA
        // becomes SA's VMW default, any other palette was the user's choice.
        self.palette_chosen = match (s.palette_default, s.palette) {
            (Some(d), Some(_)) => !d,
            (_, Some(p)) => p != Palette::Sa,
            (_, None) => true,
        };
        self.palette = match s.palette {
            _ if !self.palette_chosen => default_palette(self.hz),
            Some(p) => p,
            None => Palette::Grayscale,
        };
        match s.levels {
            Some((b, t)) if b.is_finite() && t.is_finite() && t > b => {
                self.levels = (b, t);
                self.auto_levels = false;
            }
            _ => self.auto_levels = true,
        }
        self.tex_key = None;
        self.raster = None;
        self.strip_key = None;
    }

    /// Show component `comp` of `signal` (no-op when it is already shown). A real record is
    /// shared without a copy; an I/Q record is converted once, in a cancellable job. The
    /// settings (TS, strobe, palette …) are kept; manual levels of another component are
    /// dropped (automatic levels).
    pub fn set_source(&mut self, signal: &Signal, comp: usize) {
        let comp = if signal.info.kind == sa_core::SignalKind::Real {
            0
        } else {
            comp
        };
        if comp == self.comp {
            return;
        }
        if self.comp != usize::MAX {
            self.auto_levels = true;
        }
        self.comp = comp;
        self.raster = None;
        self.tex_key = None;
        self.disp = None;
        self.strip_w = 0.0;
        self.strip_key = None;
        self.strip.axis = None;
        match &signal.samples {
            sa_core::Samples::Real(v) => {
                self.x = Some(v.clone());
                self.src_job = None;
            }
            sa_core::Samples::Complex(v) => {
                self.x = None;
                let v = v.clone();
                self.src_job = Some(sa_jobs::spawn("VMW values", move |ctx| {
                    let mut out = Vec::with_capacity(v.len());
                    for c in v.chunks(1 << 20) {
                        ctx.check()?;
                        if comp == 0 {
                            out.extend(c.iter().map(|z| z.re));
                        } else {
                            out.extend(c.iter().map(|z| z.norm()));
                        }
                    }
                    Ok(std::sync::Arc::from(out))
                }));
            }
        }
    }

    /// The WF's V markers changed: TS = their Δt (V-9; with `As time` on, N × Δt, V-8) and
    /// the raster starts at the first one (only what is given; the other settings stay).
    /// `explicit`: `t` is a line time of its own (the ACF's lag, V-9), not the markers' Δt:
    /// As time goes off and TS = `t`.
    pub fn retarget(&mut self, t: Option<f64>, start: Option<f64>, explicit: bool) {
        if explicit {
            self.as_time = false;
        }
        if let Some(t) = t.filter(|t| *t * self.sr > 8.0) {
            if self.as_time {
                let dur = self.len as f64 / self.sr;
                self.mult = self.mult.clamp(1, max_multiple(t, dur));
                self.set_period(multiple_period(t, self.mult));
                self.bound = true;
                self.bound_dt = Some(t);
                self.bind_check = false;
            } else {
                self.set_period(t);
            }
        }
        if let Some(s) = start {
            self.start_s = s;
        }
    }

    /// Stroboscopic step.
    #[cfg(test)]
    pub fn step(&self) -> u32 {
        self.step
    }

    /// The component shown (I/Q: 0 = I, 2 = |z|; real records: 0).
    #[cfg(test)]
    pub fn component(&self) -> usize {
        self.comp
    }

    /// Line length T in seconds.
    pub fn period(&self) -> f64 {
        self.t0 * self.coarse.exp() * (1.0 + self.fine)
    }

    fn set_period(&mut self, t: f64) {
        if t.is_finite() && t > 0.0 {
            self.t0 = t;
            self.coarse = 0.0;
            self.fine = 0.0;
        }
    }

    /// `Y scale - N` (V-3 preset): N pixels per row, the Y zoom goes back to it (V-11).
    pub fn set_y_scale(&mut self, n: u32) {
        self.row_px = n.clamp(1, 10);
        self.yzoom = f64::from(self.row_px);
        self.y_fit = false;
    }

    /// Data rows merged into one pixel row (V-11): 1 from 1 px per row up, else the nearest
    /// whole number of rows per pixel.
    pub fn merge(&self) -> u32 {
        let z = self.y_zoom();
        if z >= 1.0 || !z.is_finite() {
            1
        } else {
            ((1.0 / z).round().min(1e9) as u32).max(1)
        }
    }

    /// The Y zoom drawn and mapped: the user's zoom, never zoomed out past the whole record at
    /// the raster's current height (a session, a longer TS or strobe step, a shorter raster).
    /// The clamp is not stored, so the user's zoom comes back when the raster grows again
    /// (the More panel closed, the window enlarged). Zoomed out over the whole record
    /// ([`Self::y_fit`]): the whole record at the current height, whatever it is.
    pub fn y_zoom(&self) -> f64 {
        if self.y_fit && self.y_floor > 0.0 {
            self.y_floor
        } else {
            self.yzoom.max(self.y_floor)
        }
    }

    /// Zoomed out over the whole record at every raster height (tests).
    #[cfg(test)]
    pub fn y_fit(&self) -> bool {
        self.y_fit
    }

    /// Points per data row (V-11): the Y zoom, `1 / merge` when rows merge.
    pub fn row_h(&self) -> f32 {
        match self.merge() {
            1 => self.y_zoom().clamp(1.0, Y_MAX_PX) as f32,
            m => 1.0 / m as f32,
        }
    }

    /// Points per texture row: [`Self::row_h`] × [`Self::merge`].
    fn tex_row_h(&self) -> f32 {
        self.row_h() * self.merge() as f32
    }

    /// Time between the starts of two rows, k·TS (s).
    fn row_step(&self) -> f64 {
        self.period() * f64::from(self.step.max(1))
    }

    /// Smallest X span (lines): [`X_MIN_SAMPLES`], at most one line.
    fn x_min_span(&self) -> f64 {
        (X_MIN_SAMPLES / (self.period() * self.sr)).min(1.0)
    }

    /// X view (V-11): left edge `a` and span `w` in lines, kept within 0…[`X_MAX_LINES`].
    pub fn set_x_view(&mut self, a: f64, w: f64) {
        if !(a.is_finite() && w.is_finite() && w > 0.0) {
            return;
        }
        let (lo, hi) =
            crate::plot_util::clamp_range((a, a + w), (0.0, X_MAX_LINES), self.x_min_span());
        self.xv = (lo, hi - lo);
    }

    /// The X view: left edge and span in lines (TS = 1; tests).
    #[cfg(test)]
    pub fn x_view(&self) -> (f64, f64) {
        self.xv
    }

    /// Range of the start of row 0 (V-11): from the first row that holds the record's first
    /// sample (up to one row before 0) to the last row of the record, both on the current
    /// phase of the rows.
    fn start_range(&self, dur: f64) -> (f64, f64) {
        let kt = self.row_step();
        if !(kt > 0.0 && kt.is_finite() && self.start_s.is_finite()) {
            return (0.0, self.last_start(dur));
        }
        let phase = self.start_s.rem_euclid(kt);
        let lo = if phase > kt * 1e-9 && kt - phase > kt * 1e-9 {
            phase - kt
        } else {
            0.0
        };
        let last = self.last_start(dur).max(lo);
        (lo, lo + ((last - lo) / kt + 1e-9).floor() * kt)
    }

    /// Move row 0 by `n` whole rows, within [`Self::start_range`].
    fn pan_rows(&mut self, n: f64, dur: f64) {
        if n == 0.0 || !n.is_finite() {
            return;
        }
        let (lo, hi) = self.start_range(dur);
        let s = self.start_s + n * self.row_step();
        self.start_s = if s < lo {
            lo
        } else if s > hi {
            hi.max(lo)
        } else {
            s
        };
    }

    /// Smallest Y zoom (V-11): the whole record in `h` points.
    fn y_min(&self, dur: f64, h: f32) -> f64 {
        let kt = self.row_step();
        let total = ((dur + kt) / kt).ceil().max(1.0);
        let m = (total / f64::from(h.max(1.0))).ceil().max(1.0);
        if m <= 1.0 { 1.0 } else { 1.0 / m }
    }

    /// Apply a wheel / trackpad gesture over the raster `rect` with the pointer at `p`
    /// (V-11).
    fn apply_wheel(&mut self, w: VmwWheel, p: egui::Pos2, rect: egui::Rect, dur: f64) {
        if w.zoom_y != 1.0 && w.zoom_y.is_finite() && w.zoom_y > 0.0 {
            // The row under the pointer stays put (whole rows: the phase of row 0 stays).
            let py = f64::from((p.y - rect.top()).clamp(0.0, rect.height()));
            let before = py / f64::from(self.row_h());
            self.y_floor = self.y_min(dur, rect.height());
            let z = self.y_zoom() * w.zoom_y;
            if w.zoom_y < 1.0 && z <= self.y_floor {
                // Out to the whole record: it stays fitted when the raster's height changes.
                self.y_fit = true;
                self.yzoom = self.y_floor;
            } else {
                if w.zoom_y > 1.0 {
                    self.y_fit = false;
                }
                self.yzoom = z.clamp(self.y_floor, Y_MAX_PX);
            }
            let after = py / f64::from(self.row_h());
            self.pan_rows((before - after).round(), dur);
            self.pan_acc = 0.0;
            // The whole record fits: it is shown from its first row.
            let (lo, _) = self.start_range(dur);
            let shown = f64::from(rect.height()) / f64::from(self.row_h()) * self.row_step();
            if w.zoom_y < 1.0 && shown >= dur - lo {
                self.start_s = lo;
            }
        }
        if w.zoom_x != 1.0 || w.pan_x != 0.0 {
            // As in [`Self::line_offset`] (f64 division): the offset under the pointer stays
            // to f64 precision while zooming, whatever the raster's width.
            let anchor = f64::from(p.x - rect.left()) / f64::from(rect.width().max(1.0));
            let wh = crate::plot_util::Wheel {
                pan: w.pan_x,
                zoom_x: w.zoom_x,
                zoom_y: 1.0,
            };
            let (lo, hi) = crate::plot_util::nav_range(
                (self.xv.0, self.xv.0 + self.xv.1),
                (0.0, X_MAX_LINES),
                self.x_min_span(),
                &wh,
                anchor,
                rect.width(),
            );
            self.xv = (lo, hi - lo);
        }
        if w.pan_y != 0.0 {
            // Whole rows (whole pixel rows when merged); the rest waits for the next frame.
            self.pan_acc -= w.pan_y;
            let rh = f64::from(self.row_h());
            let m = f64::from(self.merge());
            let n = ((f64::from(self.pan_acc) / rh) / m).trunc() * m;
            if n != 0.0 {
                self.pan_acc -= (n * rh) as f32;
                self.pan_rows(n, dur);
            }
        }
    }

    /// No job running and the image matches the settings: the raster is the one of the view
    /// drawn last (its key and row height). A cancelled job that just drained leaves the
    /// raster of an older view until the next frame starts the job of the current one; that
    /// is not settled.
    pub fn is_settled(&mut self) -> bool {
        self.poll();
        let rh = self.row_h();
        self.src_job.is_none()
            && self.job.is_none()
            && self.stale_job.is_none()
            && self.align_job.is_none()
            && self
                .raster
                .as_ref()
                .is_some_and(|r| self.view_key.is_none_or(|k| k == r.key) && r.row_h == rh)
    }

    /// Screenshot mode settings (`period` ms, `step`, `rows` px, `start` s, `detune` fraction,
    /// `palette` name).
    pub fn apply_kv(&mut self, k: &str, v: &str) {
        let n = v.parse::<f64>().ok();
        match (k, n) {
            ("period", Some(ms)) => self.set_period(ms / 1000.0),
            ("detune", Some(f)) => self.fine = f,
            ("step", Some(s)) => self.step = (s as u32).clamp(1, 1000),
            ("rows" | "row_px", Some(r)) => self.set_y_scale((r as u32).clamp(1, 10)),
            ("yzoom", Some(z)) if z > 0.0 => {
                self.yzoom = z.min(Y_MAX_PX);
                self.y_fit = false;
            }
            ("xview", _) => {
                let mut it = v.split(',').filter_map(|s| s.trim().parse::<f64>().ok());
                if let (Some(a), Some(w)) = (it.next(), it.next()) {
                    self.set_x_view(a, w);
                }
            }
            ("combine", _) => {
                self.combine = if v.eq_ignore_ascii_case("peak") {
                    Combine::Peak
                } else {
                    Combine::Mean
                }
            }
            ("start", Some(s)) => self.start_s = s,
            ("align", _) => self.auto_align(),
            // V-17: the More panel open (screenshots).
            ("more", _) => self.more_open = !matches!(v, "0" | "off" | "false"),
            ("palette", _) => match Palette::parse(v).or_else(|| {
                Palette::ALL
                    .into_iter()
                    .find(|p| p.name().eq_ignore_ascii_case(v))
            }) {
                Some(p) => {
                    self.palette = p;
                    self.palette_chosen = true;
                    self.palette_changed();
                }
                None => eprintln!("unknown VMW palette '{v}'"),
            },
            _ => eprintln!("unknown VMW key '{k}'"),
        }
    }

    fn poll(&mut self) {
        if let Some(h) = &mut self.src_job
            && let Some(o) = h.take_result()
        {
            self.src_job = None;
            if let JobOutcome::Done(x) = o {
                self.x = Some(x);
                if std::mem::take(&mut self.pending_align) {
                    self.auto_align();
                }
            }
        }
        if self.stale_job.as_ref().is_some_and(|h| h.is_finished()) {
            self.stale_job = None;
        }
        if let Some(h) = &mut self.job
            && let Some(o) = h.take_result()
        {
            self.job = None;
            self.job_key = None;
            if let JobOutcome::Done(r) = o {
                if r.hist.is_some() {
                    self.update_display(r.ext, r.median);
                }
                if self.auto_levels && r.hist.is_some() {
                    self.levels = self.auto_levels_of(r.q, r.ext);
                }
                self.raster = Some(r);
            }
        }
        if let Some(h) = &mut self.align_job
            && let Some(o) = h.take_result()
        {
            self.align_job = None;
            match o {
                JobOutcome::Done((t, Some(f))) => {
                    self.status = Some(format!(
                        "Auto align: T {:.6} ms → {:.6} ms ({} periods spanned, r {:.2})",
                        t * 1000.0,
                        f.period_s * 1000.0,
                        f.rows,
                        f.correlation
                    ));
                    self.as_time = false;
                    self.set_period(f.period_s);
                }
                JobOutcome::Done((_, None)) => {
                    self.status = Some("Auto align: no significant period within ±5 % of T".into())
                }
                _ => self.status = None,
            }
        }
    }

    /// Choose the strip's display unit and origin again for a new raster (V-6) while the user
    /// has not scrolled / zoomed the strip's axis, or when the raster's spread left
    /// [`DISPLAY_BAND`] (then the axis is reset too).
    fn update_display(&mut self, ext: (f32, f32), median: f32) {
        let spread = effective_spread(ext);
        let in_band = self.disp.is_some_and(|(k, _)| {
            let s = spread * f64::from(k);
            (DISPLAY_BAND.0..=DISPLAY_BAND.1).contains(&s)
        });
        if self.strip.axis.is_some() && in_band {
            return;
        }
        let k = display_unit(ext);
        if self.disp.is_some_and(|(k0, _)| k0 != k) {
            self.strip_w = 0.0;
        }
        self.disp = Some((k, f64::from(median)));
        self.strip.axis = None;
        self.strip_key = None;
    }

    /// Start the automatic alignment (FFT autocorrelation, cancellable job).
    fn auto_align(&mut self) {
        let Some(x) = self.x.clone() else {
            self.pending_align = true;
            return;
        };
        let t = self.period();
        let (sr, start, step) = (self.sr, self.start_s, self.step);
        self.status = Some("Auto align: measuring…".into());
        self.align_job = Some(sa_jobs::spawn("VMW auto align", move |ctx| {
            let prog = crate::loader::job_progress(ctx, 1.0);
            let r = vmw::measure_period_with(&x, sr, start, t, 200, step, &prog)
                .ok_or(sa_jobs::Cancelled)?;
            Ok((t, r))
        }));
    }

    /// Top row of the VMW mode.
    fn top_row(&mut self, ui: &mut egui::Ui, dt: Option<f64>, info: &mut bool, out: &mut VmwOut) {
        ui.horizontal(|ui| {
            egui::ComboBox::from_id_salt(("vmw_strobe", self.salt))
                .width(56.0)
                // The whole SA list and the any-step field without a scroll bar.
                .height(400.0)
                .selected_text(format!("S {}", self.step))
                .show_ui(ui, |ui| {
                    for s in STROBES {
                        ui.selectable_value(&mut self.step, s, format!("S {s}"));
                    }
                    ui.add(crate::ui_kit::NumDrag::new(&mut self.step).range(1..=1000))
                        .on_hover_text("Any step 1…1000");
                })
                .response
                .on_hover_text("Build of image: stroboscopic step, rows advance by step × TS");
            egui::ComboBox::from_id_salt(("vmw_y", self.salt))
                .width(96.0)
                .selected_text(self.y_scale_text())
                .show_ui(ui, |ui| {
                    for n in 1..=10u32 {
                        let on = !self.y_fit && self.yzoom == f64::from(n);
                        if ui.selectable_label(on, format!("Y scale - {n}")).clicked() {
                            self.set_y_scale(n);
                        }
                    }
                })
                .response
                .on_hover_text(
                    "Stretching of a line to N pixels (Alt + wheel zooms Y: below 1 pixel \
                     several rows merge into one, averaged or min / max)",
                );
            let r = ui
                .add_enabled(
                    dt.is_some(),
                    egui::Checkbox::new(&mut self.as_time, "As time"),
                )
                .on_hover_text(
                    "Line time = N × dT of the V markers; the regulator below then steps TS in \
                     whole multiples of dT (1×, 2×, 3× …)",
                )
                .on_disabled_hover_text("Set the V markers (here or in WaveForm) first");
            crate::tour::anchor(ui, "vmw:As time", r.rect);
            if r.changed() {
                self.as_time_toggled(dt);
            }
            if ui
                .add(egui::Button::new("WaveForm").fill(Color32::from_rgb(60, 120, 210)))
                .on_hover_text("Back to the WaveForm mode")
                .clicked()
            {
                out.back = true;
            }
            ui.label(RichText::new("TS").strong().size(16.0));
            if let Some(t) = ui_kit::ts_digits(ui, self.period(), 20.0) {
                self.as_time = false;
                self.set_period(t);
            }
            // SA's VMW row ends with Info (U-28): the overlay `dT S TSs`.
            let r = ui
                .checkbox(info, "Info")
                .on_hover_text("Info overlay: dT and S = 1/dT of the V markers, TSs = 1/TS");
            crate::tour::anchor(ui, "vmw:Info", r.rect);
            if r.changed() {
                out.info = Some(*info);
            }
            // V-17: a toggle, not a menu: the panel stays open while the raster is used.
            let r = ui
                .selectable_label(
                    self.more_open,
                    if self.more_open {
                        "More ▴"
                    } else {
                        "More ▾"
                    },
                )
                .on_hover_text(
                    "Fine regulator, straighten by angle, Auto align, Multitone grid… in a \
                     panel under this row; it stays open until closed here or by its ×",
                );
            crate::tour::anchor(ui, "vmw:More", r.rect);
            if r.clicked() {
                self.more_open = !self.more_open;
            }
            if self.job.is_some()
                || self.stale_job.is_some()
                || self.align_job.is_some()
                || self.src_job.is_some()
            {
                // The spinner also keeps frames coming until the jobs end.
                ui.spinner();
            }
        });
        if self.more_open {
            ui.horizontal_wrapped(|ui| self.more_panel(ui));
        }
        out.multitone = std::mem::take(&mut self.multitone_req);
    }

    /// Text of the Y scale combo: the preset `Y scale - N`, or the zoom (V-11).
    fn y_scale_text(&self) -> String {
        match self.merge() {
            1 if !self.y_fit && self.yzoom == f64::from(self.row_px) => {
                format!("Y scale - {}", self.row_px)
            }
            1 => format!("Y scale - {:.1}", self.row_h()),
            m => format!("Y scale - 1/{m}"),
        }
    }

    /// `As time` was switched (V-8, V-15): TS never changes. On: N = the multiple of Δt
    /// nearest to TS (shown by the regulator); TS is bound to N × Δt only if it already is
    /// that multiple ([`is_multiple`]), else the arrows / regulator go to whole multiples
    /// once used. Off: unbound.
    fn as_time_toggled(&mut self, dt: Option<f64>) {
        self.bound = false;
        self.bound_dt = None;
        self.bind_check = false;
        if !self.as_time {
            return;
        }
        match dt.filter(|d| *d > 0.0 && d.is_finite()) {
            Some(d) => self.bind_if_multiple(d),
            None => self.bind_check = true,
        }
    }

    /// N = the multiple of `d` nearest to TS; bound when TS is that multiple (V-15).
    fn bind_if_multiple(&mut self, d: f64) {
        let dur = self.len as f64 / self.sr;
        let max = max_multiple(d, dur);
        let ts = self.period();
        self.mult = nearest_multiple(ts, d, max);
        self.bound = is_multiple(ts, d, self.mult);
        self.bound_dt = self.bound.then_some(d);
    }

    /// TS = `t` set by As time (V-8). V-15: an earlier V marker on the left edge (column 0,
    /// a row start) stays there — row 0 moves to the start of a line of the new TS that is
    /// one of the marker's (less than one new line later than before) — so with dT = TS the
    /// markers stay at column 0 and 1 / N.
    fn set_as_time_period(&mut self, t: f64) {
        let old = self.period();
        if let Some(s) = self.pair_start
            && t.is_finite()
            && t > 0.0
            && t != old
            && marker_column(s, self.start_s, old) == 0.0
        {
            let j = ((s - self.start_s) / t + EDGE_EPS).floor();
            self.start_s = s - j * t;
        }
        self.set_period(t);
    }

    /// One click on an arrow of the As time regulator (V-15): with TS = N × dT, N ± 1 for
    /// small N (SA's scroll arrows), ≈ ±10 % for large N ([`step_mult`]); with a TS between
    /// multiples, › goes to the smallest multiple above it and ‹ to the largest below it (at
    /// least 1 × dT). TS is then bound to N × dT.
    fn step_as_time(&mut self, up: bool, dt: f64) {
        if !(dt > 0.0 && dt.is_finite()) {
            return;
        }
        let dur = self.len as f64 / self.sr;
        let max = max_multiple(dt, dur);
        let ts = self.period();
        let n = nearest_multiple(ts, dt, max);
        self.mult = if self.bound || is_multiple(ts, dt, n) {
            step_mult(if self.bound { self.mult } else { n }, up, max)
        } else {
            let q = (ts / dt).floor().clamp(0.0, f64::from(max)) as u32;
            if up { q + 1 } else { q }.clamp(1, max)
        };
        self.bind_to(dt);
    }

    /// TS = `mult` × `dt`, bound (the regulator was used, V-8).
    fn bind_to(&mut self, dt: f64) {
        self.set_as_time_period(multiple_period(dt, self.mult));
        self.bound = true;
        self.bound_dt = Some(dt);
        self.bind_check = false;
    }

    /// Our extras without a place in SA's VMW toolbar: the `More` panel under the top row
    /// (V-17), open until `More ▴` or its × is pressed, so the raster stays usable while
    /// Fine, ◀ ▶ … are tried.
    fn more_panel(&mut self, ui: &mut egui::Ui) {
        let r = ui
            .add(egui::Button::new(RichText::new("×").size(18.0).strong()).frame(false))
            .on_hover_text("Close the More panel");
        if crate::tour::anchored(r, "vmw:more_close") {
            self.more_open = false;
        }
        ui.horizontal(|ui| {
            ui.label("Fine ±0.1 %");
            let r = ui.add(egui::Slider::new(&mut self.fine, -1e-3..=1e-3).show_value(false));
            crate::tour::anchor(ui, "vmw:fine", r.rect);
            if r.changed() {
                self.as_time = false;
            }
        });
        ui.horizontal(|ui| {
            ui.label("Straighten by angle");
            egui::ComboBox::from_id_salt(("vmw_ang", self.salt))
                .width(60.0)
                .selected_text(format!("{}°", self.angle_step))
                .show_ui(ui, |ui| {
                    for a in [30.0, 10.0, 3.0, 1.0, 0.3, 0.1] {
                        ui.selectable_value(&mut self.angle_step, a, format!("{a}°"));
                    }
                });
            // Pixels per line and per row of the view (V-11).
            let pw = f64::from(self.last_rect.width());
            let w = if pw.is_finite() && pw > 0.0 {
                pw
            } else {
                800.0
            } / self.xv.1;
            let (k, rp) = (self.step, f64::from(self.row_h()));
            let r = ui
                .button("◀")
                .on_hover_text("Straighten a slant to the left");
            if crate::tour::anchored(r, "vmw:straighten_left") {
                let t = vmw::period_from_angle(self.period(), -self.angle_step, rp, w, k);
                self.as_time = false;
                self.set_period(t);
            }
            let r = ui
                .button("▶")
                .on_hover_text("Straighten a slant to the right");
            if crate::tour::anchored(r, "vmw:straighten_right") {
                let t = vmw::period_from_angle(self.period(), self.angle_step, rp, w, k);
                self.as_time = false;
                self.set_period(t);
            }
        });
        ui.horizontal(|ui| {
            ui.label("Zoomed out");
            ui.selectable_value(&mut self.combine, Combine::Mean, "Mean")
                .on_hover_text("Rows / samples merged into one pixel: their mean");
            ui.selectable_value(&mut self.combine, Combine::Peak, "Peak")
                .on_hover_text(
                    "Rows / samples merged into one pixel: their min or max (the one farther \
                     from the median) — a short pulse keeps its full height",
                );
        });
        if ui
            .add_enabled(
                self.xv != (0.0, 1.0) || self.y_fit || self.yzoom != f64::from(self.row_px),
                egui::Button::new("Zoom: X 0…TS, Y scale preset"),
            )
            .clicked()
        {
            self.full_reset();
        }
        let r = ui
            .add_enabled(
                self.rmarks.is_some(),
                egui::Button::new("Clear row markers"),
            )
            .on_hover_text("Shift + left-drag in the raster sets a new pair");
        if crate::tour::anchored(r, "vmw:clear_rows") {
            self.rmarks = None;
        }
        if self.align_job.is_some() {
            if ui.button("■ Stop auto align").clicked() {
                self.align_job = None;
                self.status = None;
            }
        } else if crate::tour::anchored(
            ui.button("Auto align").on_hover_text(
                "Measure the period of the frame structure near TS (autocorrelation of up to \
                 200 rows; a repeating sync word of 5 % of a frame is enough)",
            ),
            "vmw:auto_align",
        ) {
            self.auto_align();
        }
        ui.separator();
        self.multitone_button(ui);
    }

    /// `Multitone grid…` (T-25, #31): the tool on the document's V × H selection.
    fn multitone_button(&mut self, ui: &mut egui::Ui) -> egui::Response {
        let r = ui.button("Multitone grid…").on_hover_text(
            "Parallel on/off tones on an orthogonal grid in the V × H selection (no H: the \
             occupied band): T, Br, the activation matrix, the tone histograms",
        );
        crate::tour::anchor(ui, "vmw:multitone", r.rect);
        if r.clicked() {
            self.multitone_req = true;
        }
        r
    }

    /// Draw the VMW mode; `dt` = Δt of the V markers (refined, U-23), `marks` = the V markers,
    /// `info` = show the overlay.
    pub fn ui(
        &mut self,
        ui: &mut egui::Ui,
        dt: Option<f64>,
        marks: VmwMarkers,
        info: bool,
    ) -> VmwOut {
        self.poll();
        let mut out = VmwOut::default();
        let dur = self.len as f64 / self.sr;
        // V-16: V markers hidden by a double-click keep As time (it works again with them).
        if dt.is_none() && !self.v_hidden {
            self.as_time = false;
        }
        self.pair_start = marks.span.map(|(a, b)| a.min(b) / self.sr);
        // V-8: a bound TS follows N × a new Δt; it stays while a marker is dragged in the
        // raster. V-15: a TS that is not a multiple stays until the regulator is used.
        if self.as_time
            && self.mdrag.is_none()
            && let Some(d) = dt
        {
            if self.bind_check {
                self.bind_check = false;
                self.bind_if_multiple(d);
            }
            if self.bound && self.bound_dt != Some(d) {
                self.mult = self.mult.clamp(1, max_multiple(d, dur));
                self.bind_to(d);
            } else if self.bound && !is_multiple(self.period(), d, self.mult) {
                // TS was set another way (TS field, raster drag): it stays, unbound.
                self.bound = false;
                self.bound_dt = None;
            }
        }
        let mut info = info;
        self.top_row(ui, dt, &mut info, &mut out);
        let bottom_h = 26.0 + ui_kit::BAR;
        let avail = ui.available_size();
        let (outer, _) = ui.allocate_exact_size(
            egui::vec2(avail.x.max(200.0), (avail.y - bottom_h).max(120.0)),
            Sense::hover(),
        );
        // The strip starts wide enough for the usual labels (one raster pass when VMW opens,
        // whatever display unit the first raster brings) and widens to longer labels, never
        // narrower (no resize loop).
        self.strip_w = self
            .strip_w
            .max(color_strip::values_reserve(ui))
            .max(self.strip.needed_width());
        let strip_w = self.strip_w + color_strip::STRIP_GAP;
        // V-10: the Y scale (row times) left of the raster, the X scale (offset in the
        // line) under it, above the bottom scroll bar.
        let scales = crate::scales::show_scales(ui.ctx());
        let (ax_w, ax_h) = if scales {
            (crate::scales::AXIS_W, crate::scales::AXIS_H)
        } else {
            (0.0, 0.0)
        };
        let rect = egui::Rect::from_min_max(
            egui::pos2(outer.left() + ax_w, outer.top()),
            egui::pos2(
                outer.right() - ui_kit::BAR - strip_w,
                outer.bottom() - ui_kit::BAR - ax_h,
            ),
        );
        self.last_rect = rect;
        // Never zoomed out past the whole record (a session, a longer TS or strobe step, a
        // shorter raster): the clamp is applied when drawing / mapping ([`Self::y_zoom`]),
        // the user's zoom stays.
        self.y_floor = self.y_min(dur, rect.height());
        let resp = ui.interact(
            rect,
            egui::Id::unique(("vmw_canvas", self.salt)),
            Sense::click_and_drag(),
        );
        let xaxis = egui::Rect::from_min_max(
            egui::pos2(rect.left(), rect.bottom()),
            egui::pos2(rect.right(), rect.bottom() + ax_h),
        );
        let yaxis = egui::Rect::from_min_max(
            egui::pos2(outer.left(), rect.top()),
            egui::pos2(rect.left(), rect.bottom()),
        );
        let (xresp, yresp) = if scales {
            let s = Sense::click();
            (
                Some(ui.interact(xaxis, egui::Id::unique(("vmw_xaxis", self.salt)), s)),
                Some(ui.interact(yaxis, egui::Id::unique(("vmw_yaxis", self.salt)), s)),
            )
        } else {
            (None, None)
        };
        // V-11: a double-click on a scale resets that axis.
        if xresp.as_ref().is_some_and(|r| r.double_clicked()) {
            self.reset_x();
        }
        if yresp.as_ref().is_some_and(|r| r.double_clicked()) {
            self.reset_y();
        }
        // V-11: wheel / trackpad over the raster or its scales.
        let over = resp.hovered()
            || xresp.as_ref().is_some_and(|r| r.hovered())
            || yresp.as_ref().is_some_and(|r| r.hovered());
        if over && let Some(p) = ui.input(|i| i.pointer.hover_pos()) {
            let w = ui.input(|i| {
                vmw_wheel(
                    [i.smooth_scroll_delta.x, i.smooth_scroll_delta.y],
                    i.zoom_delta(),
                    i.modifiers.alt,
                )
            });
            self.apply_wheel(w, p, rect, dur);
        }
        // Right scroll bar: shift relative to zero = both colour levels move (V-6).
        self.level_bar(
            ui,
            egui::Rect::from_min_max(
                egui::pos2(rect.right(), rect.top()),
                egui::pos2(rect.right() + ui_kit::BAR, rect.bottom()),
            ),
        );
        // Bottom scroll bar: navigation in the file; row 0 may start anywhere up to the last
        // row of the record (V-9: at the first V marker even when the record fits).
        // Pixel rows of the raster (V-11: each merges `merge` data rows when zoomed out).
        let rows = ((rect.height() / self.tex_row_h()) as usize).max(1);
        let page = (rows as f64 * f64::from(self.merge()) * self.row_step()).min(dur);
        let last = self.last_start(dur);
        let mut start = self.start_s.max(0.0);
        if ui_kit::scroll_bar_at(
            ui,
            ("vmw_nav", self.salt),
            egui::Rect::from_min_max(
                egui::pos2(rect.left(), xaxis.bottom()),
                egui::pos2(rect.right(), outer.bottom()),
            ),
            true,
            &mut start,
            page,
            last + page,
        ) {
            self.start_s = start;
        }
        self.raster_view(ui, rect, &resp, rows, dur, marks, &mut out);
        // V-16: a double-click in the raster hides / shows the window's markers (U-2, as in
        // every plot; a double-click on a scale resets that axis instead).
        if resp.double_clicked() {
            out.toggle_markers = true;
        }
        if scales {
            let ticks = [self.x_scale_ticks(rect), self.y_scale_ticks(rect)];
            crate::scales::paint_x(ui, rect, xaxis, &ticks[0]);
            crate::scales::paint_y(ui, rect, yaxis, &ticks[1]);
            self.last_ticks = ticks;
        } else {
            self.last_ticks = [Vec::new(), Vec::new()];
        }
        self.colour_strip(
            ui,
            egui::Rect::from_min_max(
                egui::pos2(
                    rect.right() + ui_kit::BAR + color_strip::STRIP_GAP,
                    rect.top(),
                ),
                egui::pos2(outer.right(), rect.bottom()),
            ),
        );
        if info {
            let p = ui.painter_at(rect);
            crate::info_overlay::paint_lines(&p, rect, &self.info_lines(dt));
        }
        // Bottom row: Zoom: full reset (V-16, as in WF's lower toolbar), the TS field (SA's
        // S:mmm.uuu.nnn) + the non-linear regulator.
        ui.horizontal(|ui| {
            if crate::plot_util::zoom_reset_button(ui, true) {
                self.full_reset();
            }
            // The button is the row's first widget: its rect is the row's so far.
            crate::tour::anchor(ui, "vmw:zoom_reset", ui.min_rect());
            ui.label(RichText::new("TS").strong());
            let mut t = self.period();
            let (ch, r) = ui_kit::num_field_with(
                ui,
                ("vmw_ts", self.salt),
                &mut t,
                ui_kit::ts_field_text,
                ui_kit::parse_ts,
                140.0,
                true,
                true,
            );
            r.on_hover_text("Line time S:mmm.uuu.nnn (type and press Enter)");
            if ch {
                self.as_time = false;
                self.set_period(t);
            }
            ui.spacing_mut().slider_width = (ui.available_width() - 300.0).max(120.0);
            match dt.filter(|_| self.as_time) {
                Some(d) => {
                    // V-8: whole multiples of Δt; V-15: SA's scroll arrows (‹ ›) step N by one.
                    let max = max_multiple(d, dur);
                    let unbound = !self.bound;
                    let down = ui
                        .add_enabled(unbound || self.mult > 1, egui::Button::new("‹").small())
                        .on_hover_text("As time: N − 1 (larger steps for large N)");
                    crate::tour::anchor(ui, "vmw:as_time_down", down.rect);
                    if down.clicked() {
                        self.step_as_time(false, d);
                    }
                    let r = ui
                        .add(
                            egui::Slider::new(&mut self.mult, 1..=max)
                                .logarithmic(true)
                                .show_value(false),
                        )
                        .on_hover_text(
                            "As time: TS = N × dT of the V markers (1×, 2×, 3× …; non-linear)",
                        );
                    crate::tour::anchor(ui, "vmw:regulator", r.rect);
                    if r.changed() {
                        self.bind_to(d);
                    }
                    let up = ui
                        .add_enabled(unbound || self.mult < max, egui::Button::new("›").small())
                        .on_hover_text("As time: N + 1 (larger steps for large N)");
                    crate::tour::anchor(ui, "vmw:as_time_up", up.rect);
                    if up.clicked() {
                        self.step_as_time(true, d);
                    }
                    ui.label(RichText::new(self.as_time_text(d)).monospace());
                }
                None => {
                    let r = ui
                        .add(egui::Slider::new(&mut self.coarse, -0.7..=0.7).show_value(false))
                        .on_hover_text("Regulation of the line time (non-linear, ×0.5…×2)");
                    crate::tour::anchor(ui, "vmw:regulator", r.rect);
                }
            }
            if let Some(s) = &self.status {
                ui.label(RichText::new(s).weak().size(11.0));
            }
        });
        out
    }

    /// X back to one line, 0…TS (V-11: a double-click on the X scale; V-16: full reset).
    fn reset_x(&mut self) {
        self.xv = (0.0, 1.0);
    }

    /// Y back to the `Y scale - N` preset (V-11: a double-click on the Y scale; V-16).
    fn reset_y(&mut self) {
        self.yzoom = f64::from(self.row_px);
        self.y_fit = false;
    }

    /// `Zoom: full reset` (V-16): X = 0…TS and Y = the `Y scale` preset, the two per-axis
    /// resets of the scales at once. The row pan (the bottom scroll bar), TS, the strobe step
    /// and the markers stay.
    pub fn full_reset(&mut self) {
        self.reset_x();
        self.reset_y();
    }

    /// `N × dT` when TS is that multiple (bound, or exactly one), else `≈ 7.3 × dT` (V-15).
    fn as_time_text(&self, d: f64) -> String {
        let ts = self.period();
        if self.bound || is_multiple(ts, d, self.mult) {
            format!("= {} × dT", self.mult)
        } else {
            format!("≈ {:.1} × dT", ts / d)
        }
    }

    /// Latest start of row 0: the last row of the record (`dur − step × TS`).
    fn last_start(&self, dur: f64) -> f64 {
        (dur - self.period() * f64::from(self.step)).max(0.0)
    }

    /// Lines of the Info overlay (V-7): `dT`, `S = 1/dT`, `TSs = 1/TS` as in SA; with As time
    /// the multiple; for I/Q the component.
    fn info_lines(&self, dt: Option<f64>) -> Vec<String> {
        let s = dt.filter(|d| *d > 0.0).map_or(0.0, |d| 1.0 / d);
        let mut lines = vec![
            format!("dT = {}", dt.map_or("0".into(), ui_kit::ts_text)),
            format!("S = {}", crate::plot_util::fmt_freq_upto(s, 4)),
            format!(
                "TSs = {}",
                crate::plot_util::fmt_freq_upto(1.0 / self.period(), 6)
            ),
        ];
        if self.as_time
            && let Some(d) = dt
        {
            lines.push(format!("TS {}", self.as_time_text(d)));
        }
        // V-12: the row markers.
        if let Some((a, b)) = self.rmarks {
            let d = b - a;
            let rows = d / self.row_step();
            let rows = if (rows - rows.round()).abs() < 1e-6 {
                format!("{}", rows.round())
            } else {
                format!("{rows:.2}")
            };
            lines.push(format!("H1 = {a:.6} s"));
            lines.push(format!("H2 = {b:.6} s"));
            lines.push(format!("dH = {rows} rows = {d:.6} s"));
        }
        if self.complex {
            lines.push(format!("of {}", if self.comp == 0 { "I" } else { "|z|" }));
        }
        lines
    }

    /// The right scroll bar (V-6, as before the levels): moves Bottom and Top together over
    /// the raster's values ± one range.
    fn level_bar(&mut self, ui: &mut egui::Ui, bar: egui::Rect) {
        let ext = self.raster.as_ref().map_or((0.0, 1.0), |r| r.ext);
        let (b, t) = self.levels;
        let range = (f64::from(t) - f64::from(b)).max(1e-30);
        let hi = f64::from(ext.1) + range;
        let lo = f64::from(ext.0) - range;
        let total = (hi - lo).max(range);
        let mut pos = (hi - f64::from(t)).clamp(0.0, (total - range).max(0.0));
        if ui_kit::scroll_bar_at(
            ui,
            ("vmw_off", self.salt),
            bar,
            false,
            &mut pos,
            range,
            total,
        ) && self.raster.is_some()
        {
            let lim = f64::from(f32::MAX);
            let top = (hi - pos).clamp(-lim, lim);
            self.levels = ((top - range).clamp(-lim, lim) as f32, top as f32);
            self.auto_levels = false;
        }
    }

    /// The colour strip (V-6) at the right of the raster: in display units
    /// `(value − origin) × unit` ([`VmwPanel::disp`]).
    fn colour_strip(&mut self, ui: &mut egui::Ui, rect: egui::Rect) {
        let (k, o) = self.disp.unwrap_or((1.0, 0.0));
        let kd = f64::from(k);
        let to_d = |v: f32| ((f64::from(v) - o) * kd) as f32;
        let from_d = |d: f32| (o + f64::from(d) / kd) as f32;
        self.strip.scale = StripScale::values(k, o);
        if let Some(r) = &self.raster
            && self.strip_key != Some(r.key)
        {
            self.strip_key = Some(r.key);
            self.strip.hist = r.hist.as_ref().map(|h| Histogram {
                lo_db: to_d(h.lo_db),
                bin_db: h.bin_db * k,
                counts: h.counts.clone(),
            });
        }
        let (b, t) = self.levels;
        let ext = self.raster.as_ref().map_or((b, t), |r| r.ext);
        let (lo, hi) = (to_d(ext.0.min(b)), to_d(ext.1.max(t)));
        let pad = ((hi - lo) * 0.05).max(1.0);
        self.strip.fallback = Some(StripAxis {
            lo: lo - pad,
            hi: hi + pad,
        });
        let mut map = LevelMap {
            top_db: to_d(t),
            range_db: ((f64::from(t) - f64::from(b)) * kd).max(0.1) as f32,
            alc: false,
        };
        let before = map;
        let r = self.strip.ui(
            ui,
            rect,
            egui::Id::unique(("vmw_strip", self.salt)),
            &mut map,
            &mut self.palette,
            None,
            self.auto_levels,
        );
        if r.manual || map != before {
            let new = (from_d(map.bottom()), from_d(map.top()));
            // S-9: Bipolar keeps the levels symmetric about their centre at the press (zero on
            // a signed source): the other line mirrors the dragged one, from the press levels
            // and the grabbed line (never inferred from frame-to-frame deltas).
            let handle = r.drag.and_then(|(g, m0)| {
                let h = match g {
                    color_strip::Grab::Top => LevelHandle::Top,
                    color_strip::Grab::Bottom => LevelHandle::Bottom,
                    color_strip::Grab::Both => LevelHandle::Both,
                    color_strip::Grab::Axis => return None,
                };
                Some((h, (from_d(m0.bottom()), from_d(m0.top()))))
            });
            self.levels = match handle {
                Some((h, start)) if self.palette == Palette::Bipolar => bipolar_drag(start, h, new),
                _ => new,
            };
            self.auto_levels = false;
        }
        if r.auto {
            self.auto_levels = true;
            if let Some(r) = &self.raster {
                self.levels = self.auto_levels_of(r.q, r.ext);
            }
        }
        if r.palette {
            self.palette_chosen = true;
            self.palette_changed();
        }
    }

    /// The automatic levels (V-6) with the palette: Bipolar centres them on zero when the
    /// raster's values cross it (S-9, [`bipolar_levels`]).
    fn auto_levels_of(&self, q: (f32, f32), ext: (f32, f32)) -> (f32, f32) {
        let l = auto_levels(q, ext);
        if self.palette == Palette::Bipolar {
            bipolar_levels(l, is_signed(q))
        } else {
            l
        }
    }

    /// A new palette: automatic levels follow it (Bipolar's are centred on zero, the others'
    /// are the plain quantiles again); manual levels switched to Bipolar on a signed raster
    /// become `±max(|Bottom|, |Top|)` (S-9).
    fn palette_changed(&mut self) {
        let Some(r) = &self.raster else { return };
        let (q, ext) = (r.q, r.ext);
        if self.auto_levels {
            self.levels = self.auto_levels_of(q, ext);
        } else if self.palette == Palette::Bipolar {
            self.levels = bipolar_levels(self.levels, is_signed(q));
        }
    }

    /// Colour of a raster value with the levels and the palette (V-6).
    fn colour_fn(&self) -> impl Fn(f32) -> Color32 + use<> {
        let lut = self.palette.lut();
        let (b, t) = (f64::from(self.levels.0), f64::from(self.levels.1));
        // f64: Top − Bottom of values near f32::MAX overflows f32.
        let span = (t - b).max(f64::MIN_POSITIVE);
        move |v: f32| {
            if !v.is_finite() {
                return BACKGROUND;
            }
            let c = lut[LevelMap::lut_index(((f64::from(v) - b) / span) as f32)];
            Color32::from_rgb(c[0], c[1], c[2])
        }
    }

    /// x of every copy of the absolute sample position `pos` in the raster `rect` (V-7): the
    /// column `frac((t − start) / TS)` of each line the X view shows (V-11: one copy at 0…TS;
    /// none when zoomed in elsewhere; several when the view spans several lines).
    #[cfg(test)]
    fn marker_xs(&self, pos: f64, rect: egui::Rect) -> Vec<f32> {
        let c = marker_column(pos / self.sr, self.start_s, self.period());
        self.column_xs(c, false, rect)
    }

    /// x of every copy of the column `c` in the X view: `c + n` for whole `n` within the view,
    /// left edge included, right edge excluded; `right_edge` (V-15: a marker on the view's
    /// right-edge column): left edge excluded, right edge included. Both within 1e-9 line.
    fn column_xs(&self, c: f64, right_edge: bool, rect: egui::Rect) -> Vec<f32> {
        let (x0, xs) = self.xv;
        let mut out = Vec::new();
        let (mut u, end) = if right_edge {
            (c + (x0 - c + EDGE_EPS).floor() + 1.0, x0 + xs + EDGE_EPS)
        } else {
            (c + (x0 - c - EDGE_EPS).ceil(), x0 + xs - EDGE_EPS)
        };
        while u < end && out.len() < 64 {
            out.push(rect.left() + ((u - x0) / xs * f64::from(rect.width())) as f32);
            u += 1.0;
        }
        out
    }

    /// x of every copy of both V markers `span` (samples, either order), in the order of
    /// `span` (V-15). A marker on the column of the view's right edge is drawn on the right
    /// edge — where [`Self::move_target`] snaps it — instead of on the left edge: always when
    /// the view is not a whole number of lines wide (its left edge is another column), else
    /// (the left edge is the same column) for the later marker when it lies on or left of the
    /// right edge counted from a copy of the earlier one, `x_s + (e − s) / TS` (full-line view:
    /// `pair_columns`, the later one exactly one line after the earlier). Otherwise wrapped
    /// (V-7).
    fn pair_xs(&self, span: (f64, f64), rect: egui::Rect) -> [Vec<f32>; 2] {
        let (a, b) = span;
        let (s, e) = (a.min(b) / self.sr, a.max(b) / self.sr);
        let ts = self.period();
        let (x0, xsp) = self.xv;
        let cs = marker_column(s, self.start_s, ts);
        let ce = marker_column(e, self.start_s, ts);
        let cr = {
            let c = (x0 + xsp).rem_euclid(1.0);
            if c < EDGE_EPS || 1.0 - c < EDGE_EPS {
                0.0
            } else {
                c
            }
        };
        let on_right = |c: f64| {
            let d = (c - cr).abs();
            d < EDGE_EPS || 1.0 - d < EDGE_EPS
        };
        let whole = (xsp - xsp.round()).abs() < EDGE_EPS;
        let d = if ts > 0.0 && ts.is_finite() {
            (e - s) / ts
        } else {
            0.0
        };
        let edge_s = on_right(cs) && !whole;
        let edge_e = on_right(ce) && (!whole || (d > EDGE_EPS && d <= xsp + EDGE_EPS));
        let xs = self.column_xs(cs, edge_s, rect);
        let xe = self.column_xs(ce, edge_e, rect);
        if a <= b { [xs, xe] } else { [xe, xs] }
    }

    /// Offset within the line (lines, TS = 1) at the screen x `x` (V-11).
    fn line_offset(&self, x: f32, rect: egui::Rect) -> f64 {
        self.xv.0 + f64::from(x - rect.left()) / f64::from(rect.width().max(1.0)) * self.xv.1
    }

    /// Data row (0 = row 0) under the screen y `y`; zoomed out (V-11: `merge` rows per pixel
    /// row) the first row of the pixel row.
    fn row_at(&self, y: f32, rect: egui::Rect) -> f64 {
        let j = (f64::from(y - rect.top()) / f64::from(self.tex_row_h()))
            .max(0.0)
            .floor();
        j * f64::from(self.merge())
    }

    /// Absolute time (s) under the point `p` of the raster.
    fn time_at(&self, p: egui::Pos2, rect: egui::Rect) -> f64 {
        self.start_s
            + self.row_at(p.y, rect) * self.row_step()
            + self.line_offset(p.x, rect) * self.period()
    }

    /// Cursor read-out at `p` (V-13): the row, its start time, the offset within the line,
    /// the time under the pointer and the value of the pixel there (`None` while the raster
    /// of this view is being computed).
    pub fn readout_at(&self, p: egui::Pos2, rect: egui::Rect) -> Readout {
        let row = self.row_at(p.y, rect);
        let u = self.line_offset(p.x, rect);
        let value = self
            .raster
            .as_ref()
            .filter(|r| Some(r.key) == self.view_key)
            .and_then(|r| {
                let j = (f64::from(p.y - rect.top()) / f64::from(self.tex_row_h())).floor();
                let c = (f64::from(p.x - rect.left()) / f64::from(rect.width().max(1.0))
                    * r.key.width as f64)
                    .floor();
                if j < 0.0 || c < 0.0 || j >= r.key.rows as f64 || c >= r.key.width as f64 {
                    return None;
                }
                r.values.get(j as usize * r.key.width + c as usize).copied()
            })
            .filter(|v| v.is_finite());
        let pending = self
            .raster
            .as_ref()
            .is_none_or(|r| Some(r.key) != self.view_key);
        Readout {
            pending,
            row: row as i64,
            rows: self.merge(),
            row_time: self.start_s + row * self.row_step(),
            offset: u * self.period(),
            time: self.time_at(p, rect),
            value,
        }
    }

    /// Text of a read-out (V-13): the value as on the colour strip (signal units; Hz after
    /// the phase detector).
    pub fn readout_text(&self, r: &Readout) -> String {
        let value = match r.value {
            Some(v) => {
                let (k, o) = self.disp.unwrap_or((1.0, 0.0));
                let d = ((f64::from(v) - o) * f64::from(k)) as f32;
                let s = StripScale::values(k, o).label(d, 1.0, 0);
                if self.hz { format!("{s} Hz") } else { s }
            }
            None if r.pending => "…".into(),
            // No data under the pointer (past the record, NaN / Inf samples).
            None => "—".into(),
        };
        let row = if r.rows > 1 {
            format!("rows {}…{}", r.row, r.row + i64::from(r.rows) - 1)
        } else {
            format!("row {}", r.row)
        };
        format!(
            "{row}  {:.6} s  +{:.4} ms  value {value}",
            r.row_time,
            r.offset * 1e3
        )
    }

    /// Ticks of the X scale (V-10): the offset within the line (`ms`) and the multiples of TS
    /// past 0 (`TS`, `2 TS` …), plain ticks too close to those left out.
    fn x_scale_ticks(&self, rect: egui::Rect) -> Vec<crate::scales::Tick> {
        use crate::scales::{Tick, XUnit, x_ticks};
        let t = self.period();
        let (x0, xs) = self.xv;
        let w = rect.width();
        let to_x = |u: f64| rect.left() + ((u - x0) / xs * f64::from(w)) as f32;
        let n0 = x0.ceil().max(1.0) as i64;
        let n1 = (x0 + xs + 1e-9).floor() as i64;
        let mut ticks: Vec<Tick> = (n0..=n1)
            .map(|n| Tick {
                pos: to_x(n as f64),
                value: n as f64 * t,
                label: if n == 1 {
                    "TS".to_string()
                } else {
                    format!("{n} TS")
                },
            })
            .collect();
        let ts_pos: Vec<f32> = ticks.iter().map(|k| k.pos).collect();
        ticks.extend(
            x_ticks(XUnit::Lag, x0 * t, (x0 + xs) * t, w)
                .into_iter()
                .map(|(v, label)| Tick {
                    pos: to_x(v / t),
                    value: v,
                    label,
                })
                .filter(|k| ts_pos.iter().all(|p| (p - k.pos).abs() > 50.0)),
        );
        ticks.sort_by(|a, b| a.pos.total_cmp(&b.pos));
        ticks
    }

    /// Ticks of the Y scale (V-10): the absolute file time; a row's start time is at its top
    /// edge (rows advance by k·TS).
    fn y_scale_ticks(&self, rect: egui::Rect) -> Vec<crate::scales::Tick> {
        use crate::scales::{Tick, X_TICK_PX, XUnit, Y_TICK_PX, x_ticks};
        let kt = self.row_step();
        let rh = f64::from(self.row_h());
        let lo = self.start_s;
        let hi = lo + f64::from(rect.height()) / rh * kt;
        x_ticks(XUnit::Time, lo, hi, rect.height() * X_TICK_PX / Y_TICK_PX)
            .into_iter()
            .filter(|(t, _)| *t >= 0.0)
            .map(|(t, label)| Tick {
                pos: rect.top() + ((t - lo) / kt * rh) as f32,
                value: t,
                label,
            })
            .collect()
    }

    /// Screen y of the row marker at the absolute time `t` (V-12): the middle of its row.
    fn row_marker_y(&self, t: f64, rect: egui::Rect) -> f32 {
        let r = (t - self.start_s) / self.row_step();
        rect.top() + ((r + 0.5) * f64::from(self.row_h())) as f32
    }

    /// Start time of the row under the screen y `y`, within the record (V-12).
    fn row_time_at(&self, y: f32, rect: egui::Rect, dur: f64) -> f64 {
        let kt = self.row_step();
        let mut t = self.start_s + self.row_at(y, rect) * kt;
        // A row starting before 0 holds the record's first samples (V-11: row 0 may start up
        // to one row early): it keeps its own start time. Only rows wholly before the record
        // move down to the first such row.
        if t <= -kt * (1.0 - 1e-9) {
            t += ((-t / kt) - (1.0 - 1e-9)).ceil() * kt;
        }
        if t > dur {
            t -= ((t - dur) / kt).ceil() * kt;
        }
        t
    }

    /// What the ▶ band at the left of the raster has under `p` (V-12).
    fn hit_row_marker(&self, p: egui::Pos2, rect: egui::Rect) -> Option<RowHit> {
        if p.x > rect.left() + tri().band() || p.y < rect.top() || p.y > rect.bottom() {
            return None;
        }
        let (a, b) = self.rmarks?;
        let (ya, yb) = (self.row_marker_y(a, rect), self.row_marker_y(b, rect));
        let (da, db) = ((p.y - ya).abs(), (p.y - yb).abs());
        if da.min(db) <= tri().pick() {
            return Some(RowHit::One(usize::from(db < da)));
        }
        // Between the two only with one of them on screen: with both off it (one above, one
        // below) a press in the band is a plain press.
        let shown = |y: f32| (rect.top()..=rect.bottom()).contains(&y);
        (ya.min(yb) < p.y && p.y < ya.max(yb) && (shown(ya) || shown(yb)))
            .then_some(RowHit::Between)
    }

    /// V-18 (U-5 of the sonogram and WF): whether `p` lies in the ▼ band at the top of the
    /// raster strictly between the two V markers (a ▼ itself is checked first by the caller,
    /// [`Self::hit_marker`]), offered only where the pair can move as a unit:
    /// * the later marker less than one line after the earlier one (`0 < dT < TS`; with
    ///   dT = TS the two ▼ sit on both edges and could not move without one passing an edge);
    /// * the two ▼ around `p` both drawn in the view, the later right of the earlier (not
    ///   wrapped, V-7: a wrapped pair, or one whose ▼ is off screen, is not grabbed between —
    ///   one ▼ would have to cross an edge);
    /// * no locked marker in the pair (U-13: a locked marker never moves; as in WF a press
    ///   there then sets the pair (locked, the time under the pointer)).
    ///
    /// Returns the screen x of the leftmost drawn copy of the earlier ▼ and of the rightmost
    /// drawn copy of the later ▼ (V-11: a view of several lines draws several copies).
    fn v_between(&self, p: egui::Pos2, rect: egui::Rect, marks: VmwMarkers) -> Option<(f32, f32)> {
        if p.y < rect.top()
            || p.y > rect.top() + tri().band()
            || p.x < rect.left()
            || p.x > rect.right()
            || marks.locked_marker().is_some()
        {
            return None;
        }
        let (a, b) = marks.span?;
        let ts = self.period();
        if !(ts > 0.0 && ts.is_finite()) {
            return None;
        }
        let (s, e) = (a.min(b) / self.sr, a.max(b) / self.sr);
        let d = (e - s) / ts;
        if !(d > EDGE_EPS && d < 1.0 - EDGE_EPS) {
            return None;
        }
        let r = (self.line_offset(p.x, rect) - marker_column(s, self.start_s, ts)).rem_euclid(1.0);
        if !(r > 0.0 && r < d) {
            return None;
        }
        // Points per line of the view (V-11): the copies of the two ▼ around `p`.
        let wl = f64::from(rect.width()) / self.xv.1;
        let xs0 = p.x - (r * wl) as f32;
        let xe0 = xs0 + (d * wl) as f32;
        if xs0 < rect.left() - 0.5 || xe0 > rect.right() + 0.5 {
            return None;
        }
        let [ca, cb] = self.pair_xs((a, b), rect);
        let (cs, ce) = if a <= b { (ca, cb) } else { (cb, ca) };
        let xs_min = cs.into_iter().fold(xs0, f32::min);
        let xe_max = ce.into_iter().fold(xe0, f32::max);
        Some((xs_min, xe_max))
    }

    /// Where both V markers dragged between their ▼ land (V-18), in samples, in the order of
    /// `orig` (their refined positions at the press): moved by the same whole number of
    /// samples nearest to `shift` (so dT and their sub-sample refinements, U-23, are kept);
    /// as a single ▼ (V-15) the earlier one moving left stops on the left edge and the later
    /// one moving right on the right edge (exactly on that edge's column, both moved by the
    /// same sub-sample amount) — decided by the leftmost drawn copy of the earlier ▼ / the
    /// rightmost drawn copy of the later ▼ (in a view of several lines other copies may pass an
    /// edge, as with a single ▼); the pair stops at the record's ends, dT kept. `xs` = the
    /// screen x of the leftmost drawn earlier ▼ / the rightmost drawn later ▼ at the press
    /// ([`Self::v_between`]), `px` = the pointer's x now.
    fn move_both_target(
        &self,
        d: &MarkDrag,
        orig: (f64, f64),
        shift: f64,
        (xs0, xe0): (f32, f32),
        px: f32,
        rect: egui::Rect,
    ) -> (f64, f64) {
        let len = self.len as f64;
        let (a, b) = orig;
        let (lo, hi) = (a.min(b), a.max(b));
        let dx = px - d.press_x;
        let (xs, xe) = (xs0 + dx, xe0 + dx);
        let delta = if dx < 0.0 && xs <= rect.left() + SNAP_EDGE {
            self.edge_target(d, lo + shift, xs, None, rect) - lo
        } else if dx > 0.0 && xe >= rect.right() - SNAP_EDGE {
            self.edge_target(d, hi + shift, xe, None, rect) - hi
        } else {
            shift.round()
        };
        let delta = if delta.is_finite() { delta } else { 0.0 };
        // The record's ends: the pair stops there, dT kept.
        let delta = delta.min(len - hi).max(-lo);
        (a + delta, b + delta)
    }

    #[allow(clippy::too_many_arguments)]
    fn raster_view(
        &mut self,
        ui: &mut egui::Ui,
        rect: egui::Rect,
        resp: &egui::Response,
        rows: usize,
        dur: f64,
        marks: VmwMarkers,
        out: &mut VmwOut,
    ) {
        let merge = self.merge();
        let width = vmw::useful_width(
            (rect.width() as usize).clamp(64, 2048),
            self.xv.1,
            self.period() * self.sr,
            merge,
        );
        let key = RasterView {
            start_s: self.start_s,
            period_s: self.period(),
            step: self.step,
            rows,
            width,
            x0: self.xv.0,
            xspan: self.xv.1,
            merge,
            combine: self.combine,
        };
        self.view_key = Some(key);
        let rh = self.row_h();
        // A job for an older view is cancelled: the view changed while it ran (V-11).
        if self.stale_job.as_ref().is_some_and(|h| h.is_finished()) {
            self.stale_job = None;
        }
        if self.job.is_some() && self.job_key != Some((key, rh)) {
            if let Some(h) = self.job.take() {
                h.cancel();
                // Kept until it ends ([`Self::stale_job`]); a second stale one cannot exist
                // (no job starts while one drains).
                self.stale_job = Some(h);
            }
            self.job_key = None;
        }
        if self
            .raster
            .as_ref()
            .is_none_or(|r| r.key != key || r.row_h != rh)
            && self.job.is_none()
            && self.stale_job.is_none()
            && let Some(x) = self.x.clone()
        {
            let sr = self.sr;
            self.job_key = Some((key, rh));
            #[cfg(test)]
            {
                self.raster_jobs += 1;
            }
            self.job = Some(sa_jobs::spawn("VMW raster", move |ctx| {
                let prog = crate::loader::job_progress(ctx, 1.0);
                let values = vmw::raster_view(&x, sr, &key, &prog).ok_or(sa_jobs::Cancelled)?;
                let (q, ext, median, hist) = raster_stats(&values);
                Ok(Raster {
                    key,
                    row_h: rh,
                    values,
                    q,
                    ext,
                    median,
                    hist,
                })
            }));
        }
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0.0, BACKGROUND);
        if let Some(r) = &self.raster {
            let tk = (
                r.key,
                self.levels.0.to_bits(),
                self.levels.1.to_bits(),
                self.palette,
            );
            if self.tex_key != Some(tk) {
                let (w, h) = (r.key.width, r.key.rows);
                let col = self.colour_fn();
                let px: Vec<Color32> = r.values.iter().map(|&v| col(v)).collect();
                let img = ColorImage::new([w, h], px);
                self.tex = Some(ui.ctx().load_texture(
                    format!("vmw{}", self.salt),
                    img,
                    egui::TextureOptions::NEAREST,
                ));
                self.tex_key = Some(tk);
            }
            if let Some(t) = &self.tex {
                // Drawn with the zoom it was made for (an older image stays until the new one
                // is ready).
                let h = r.key.rows as f32 * r.row_h * r.key.merge.max(1) as f32;
                let dst = egui::Rect::from_min_size(rect.min, egui::vec2(rect.width(), h));
                painter.image(
                    t.id(),
                    dst,
                    egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                    Color32::WHITE,
                );
            }
        }
        // V-10: the ends of the lines inside a view wider than TS.
        let (x0, xs) = self.xv;
        let mut n = x0.floor() + 1.0;
        while n < x0 + xs - 1e-9 {
            let x = rect.left() + ((n - x0) / xs * f64::from(rect.width())) as f32;
            painter.vline(
                x,
                rect.y_range(),
                Stroke::new(1.0, TS_TICK.gamma_multiply(0.45)),
            );
            n += 1.0;
        }
        let hover_marker = self.markers_input(ui, rect, resp, marks, dur, out);
        self.paint_markers(&painter, rect, marks, out);
        self.paint_row_markers(&painter, rect);
        // V-4: right-drag a line along a slanted feature.
        if resp.drag_started_by(egui::PointerButton::Secondary)
            && let Some(p) = resp.interact_pointer_pos()
        {
            self.line = Some((p, p));
        }
        if resp.dragged_by(egui::PointerButton::Secondary)
            && let (Some(l), Some(p)) = (self.line.as_mut(), resp.interact_pointer_pos())
        {
            l.1 = p;
        }
        if let Some((a, b)) = self.line {
            painter.line_segment([a, b], Stroke::new(1.5, Color32::from_rgb(255, 80, 80)));
        }
        if resp.drag_stopped_by(egui::PointerButton::Secondary)
            && let Some((a, b)) = self.line.take()
        {
            let (dx, dy) = (f64::from(b.x - a.x), f64::from(b.y - a.y));
            if dy.abs() >= 8.0 {
                // Points per line and per row of the view (V-11).
                let w = f64::from(rect.width()) / self.xv.1;
                let t = vmw::period_from_slant(
                    self.period(),
                    dx,
                    dy,
                    f64::from(self.row_h()),
                    w,
                    self.step,
                );
                self.status = Some(format!(
                    "Slant {:.2}°: TS {:.6} → {:.6} ms",
                    (dx / dy).atan().to_degrees(),
                    self.period() * 1000.0,
                    t * 1000.0
                ));
                self.as_time = false;
                self.set_period(t);
            }
        }
        // Cursor (U-14): resize on a V marker / row marker, crosshair elsewhere over the
        // raster (a left drag sets a new pair, a right-drag draws the slant line).
        use crate::plot_cursor::{PlotDrag, PlotHit};
        let drag = if self
            .mdrag
            .is_some_and(|d| matches!(d.kind, DragKind::Move { .. }))
        {
            Some(PlotDrag::VMarker)
        } else if self
            .mdrag
            .is_some_and(|d| matches!(d.kind, DragKind::MoveBoth { .. }))
        {
            Some(PlotDrag::Pair)
        } else if let Some(d) = self.rdrag {
            Some(match d {
                RowDrag::Both { .. } => PlotDrag::Pair,
                _ => PlotDrag::HMarker,
            })
        } else if self.mdrag.is_some()
            || self
                .line
                .is_some_and(|_| resp.dragged_by(egui::PointerButton::Secondary))
        {
            Some(PlotDrag::Select)
        } else {
            None
        };
        crate::plot_cursor::apply(
            ui.ctx(),
            resp.hover_pos().map(|_| match hover_marker {
                Hover::V(true) => PlotHit::Locked,
                Hover::V(false) => PlotHit::VMarker,
                Hover::VPair => PlotHit::Pair,
                Hover::Row(RowHit::One(_)) => PlotHit::HMarker,
                Hover::Row(RowHit::Between) => PlotHit::Pair,
                Hover::None => PlotHit::Select,
            }),
            drag,
        );
        // V-13: the read-out in a box at the bottom, away from the pointer.
        self.readout = resp.hover_pos().map(|p| self.readout_at(p, rect));
        if let (Some(r), Some(p)) = (self.readout, resp.hover_pos()) {
            let text = self.readout_text(&r);
            let font = egui::FontId::monospace(11.0);
            let g = painter.layout_no_wrap(text, font, Color32::from_rgb(230, 230, 230));
            let size = g.size() + egui::vec2(8.0, 4.0);
            let x = if p.x < rect.center().x {
                rect.right() - size.x - 2.0
            } else {
                rect.left() + tri().band() + 2.0
            };
            let bx = egui::Rect::from_min_size(egui::pos2(x, rect.bottom() - size.y - 2.0), size);
            painter.rect_filled(bx, 2.0, Color32::from_black_alpha(170));
            painter.galley(bx.min + egui::vec2(4.0, 2.0), g, Color32::WHITE);
            resp.clone().on_hover_text_at_pointer(
                "Drag a ▼ at the top: move that V marker, between the two ▼: move both (dT \
                 kept); left-drag: new V markers; \
                 Shift + left-drag: new row markers (▶ at the left: move them); right-drag \
                 along a slant to align; scroll: rows; pinch / ⌘ + wheel: zoom X; Alt + \
                 wheel: zoom Y",
            );
        }
    }

    /// The V marker whose ▼ is under `p` (U-13: only the band at the top of the raster grabs a
    /// marker, not its line in the plot): `(index 0 / 1, locked)`. Both within reach: the
    /// unlocked one, else (two markers on one column, TS = dT) the second one, so a drag
    /// opens the pair.
    fn hit_marker(
        &self,
        p: egui::Pos2,
        rect: egui::Rect,
        marks: VmwMarkers,
    ) -> Option<(usize, bool)> {
        if p.y > rect.top() + tri().band() {
            return None;
        }
        let xs = self.pair_xs(marks.span?, rect);
        let dist = |v: &[f32]| {
            v.iter()
                .map(|m| (p.x - m).abs())
                .fold(f32::INFINITY, f32::min)
        };
        let d = [dist(&xs[0]), dist(&xs[1])];
        let lk = [marks.is_locked(0), marks.is_locked(1)];
        let i = match (d[0] <= tri().pick(), d[1] <= tri().pick()) {
            (true, true) if lk[0] != lk[1] => usize::from(lk[0]),
            (true, true) => usize::from(d[1] <= d[0]),
            (true, false) => 0,
            (false, true) => 1,
            (false, false) => return None,
        };
        Some((i, lk[i]))
    }

    /// Left-drag in the raster (V-7, U-13, V-12): an unlocked V marker grabbed by its ▼ moves
    /// by `dx / width × span of the view`; a row marker grabbed by its ▶ follows the row under
    /// the pointer, between the two ▶ both move by whole rows; Shift + drag elsewhere sets a
    /// new pair of row markers; elsewhere (also on a marker's line in the plot) a new pair of
    /// V markers from the time under the press, or with a locked marker the pair (locked, the
    /// time under the pointer). Returns what the pointer is over.
    fn markers_input(
        &mut self,
        ui: &egui::Ui,
        rect: egui::Rect,
        resp: &egui::Response,
        marks: VmwMarkers,
        dur: f64,
        out: &mut VmwOut,
    ) -> Hover {
        let hover = match resp.hover_pos() {
            Some(p) => match self.hit_marker(p, rect, marks) {
                Some((_, locked)) => Hover::V(locked),
                None => match self.hit_row_marker(p, rect) {
                    Some(h) => Hover::Row(h),
                    None if !ui.input(|i| i.modifiers.shift)
                        && self.v_between(p, rect, marks).is_some() =>
                    {
                        Hover::VPair
                    }
                    None => Hover::None,
                },
            },
            None => Hover::None,
        };
        if resp.drag_started_by(egui::PointerButton::Primary)
            && let Some(p) = ui.input(|i| i.pointer.press_origin())
        {
            let shift = ui.input(|i| i.modifiers.shift);
            let t = self.time_at(p, rect) * self.sr;
            let vhit = self.hit_marker(p, rect, marks);
            self.rdrag = None;
            self.mdrag = None;
            let kind = match (vhit, marks.span, marks.samples) {
                (Some((i, false)), Some((a, b)), Some((ka, kb))) => {
                    let (orig, other, other_pos) = if i == 0 { (a, kb, b) } else { (b, ka, a) };
                    // The copy of the ▼ that was grabbed (the nearest to the press).
                    let grab_dx = self.pair_xs((a, b), rect)[i]
                        .iter()
                        .map(|x| p.x - x)
                        .fold(f32::INFINITY, |m, d| if d.abs() < m.abs() { d } else { m });
                    Some(DragKind::Move {
                        orig,
                        other,
                        other_pos,
                        grab_dx: if grab_dx.is_finite() { grab_dx } else { 0.0 },
                    })
                }
                _ if vhit.is_none() && self.hit_row_marker(p, rect).is_some() => {
                    self.rdrag = match self.hit_row_marker(p, rect) {
                        Some(RowHit::One(i)) => Some(RowDrag::One(i)),
                        Some(RowHit::Between) => self.rmarks.map(|orig| RowDrag::Both {
                            orig,
                            press_row: self.row_at(p.y, rect),
                        }),
                        None => None,
                    };
                    None
                }
                // V-18: between the two ▼ in the top band both move (no locked marker).
                _ if vhit.is_none() && !shift && self.v_between(p, rect, marks).is_some() => self
                    .v_between(p, rect, marks)
                    .zip(marks.span)
                    .map(|((xs0, xe0), orig)| DragKind::MoveBoth { orig, xs0, xe0 }),
                _ if vhit.is_none() && shift => {
                    self.rdrag = Some(RowDrag::New {
                        orig: self.row_time_at(p.y, rect, dur),
                    });
                    None
                }
                _ => match marks.locked_marker() {
                    Some(locked) => {
                        let locked_pos = match (marks.span, marks.samples) {
                            (Some((a, _)), Some((ka, _))) if ka == locked => a,
                            (Some((_, b)), Some(_)) => b,
                            _ => locked as f64,
                        };
                        Some(DragKind::ToPointer { locked, locked_pos })
                    }
                    // A new pair, on the record's rows only.
                    None if (0.0..=self.len as f64).contains(&t) => {
                        Some(DragKind::NewPair { orig: t })
                    }
                    None => None,
                },
            };
            self.mdrag = kind.map(|kind| MarkDrag {
                press_x: p.x,
                kind,
                ts: self.period(),
                width: rect.width(),
                xspan: self.xv.1,
            });
            // New markers: a double-click no longer brings back the hidden ones (V-16).
            if self.mdrag.is_some() || self.rdrag.is_some() {
                self.rstash = None;
                out.new_markers = true;
            }
        }
        // The release frame too (V-15: the snap of the last position stays).
        if let Some(d) = self.mdrag
            && (resp.dragged_by(egui::PointerButton::Primary)
                || resp.drag_stopped_by(egui::PointerButton::Primary))
            && let Some(p) = resp
                .interact_pointer_pos()
                .or_else(|| ui.input(|i| i.pointer.latest_pos()))
        {
            let dx = f64::from(p.x - d.press_x);
            let shift = dx / f64::from(d.width.max(1.0)) * d.xspan * d.ts * self.sr;
            let clamp = |v: f64| v.round().clamp(0.0, self.len as f64) as usize;
            out.marker_pos = None;
            out.markers = match d.kind {
                DragKind::Move {
                    orig,
                    other,
                    other_pos,
                    grab_dx,
                } => {
                    let pos = self.move_target(&d, orig + shift, p.x - grab_dx, other_pos, rect);
                    let k = (pos.round().clamp(0.0, self.len as f64)) as usize;
                    out.marker_pos = Some((pos, other_pos));
                    Some((k, other))
                }
                DragKind::MoveBoth { orig, xs0, xe0 } => {
                    let (pa, pb) = self.move_both_target(&d, orig, shift, (xs0, xe0), p.x, rect);
                    out.marker_pos = Some((pa, pb));
                    Some((clamp(pa), clamp(pb)))
                }
                // A new pair and the pointer's marker are on their samples (no fraction: a
                // sample that carried a snap's refinement must not pass it on, V-15).
                DragKind::NewPair { orig } if dx.abs() >= 3.0 => {
                    // The pointer past an edge counts as on it (no wrap to the other side).
                    let xc = p.x.clamp(rect.left(), rect.right());
                    let sh = f64::from(xc - d.press_x) / f64::from(d.width.max(1.0))
                        * d.xspan
                        * d.ts
                        * self.sr;
                    let (a, b) = (clamp(orig), clamp(orig + sh));
                    out.marker_pos = Some((a as f64, b as f64));
                    Some((a, b))
                }
                DragKind::NewPair { .. } => None,
                DragKind::ToPointer { locked, locked_pos } => {
                    // The pointer past the left / right edge counts as on it (no wrap).
                    let pc = egui::pos2(p.x.clamp(rect.left(), rect.right()), p.y);
                    let b = clamp(self.time_at(pc, rect) * self.sr);
                    out.marker_pos = Some((locked_pos, b as f64));
                    Some((locked, b))
                }
            };
        }
        if let Some(d) = self.rdrag
            && resp.dragged_by(egui::PointerButton::Primary)
            && let Some(p) = resp.interact_pointer_pos()
        {
            let t = self.row_time_at(p.y, rect, dur);
            match d {
                RowDrag::One(i) => {
                    if let Some(m) = self.rmarks.as_mut() {
                        if i == 0 {
                            m.0 = t;
                        } else {
                            m.1 = t;
                        }
                    }
                }
                RowDrag::Both { orig, press_row } => {
                    let kt = self.row_step();
                    let (lo, hi) = (orig.0.min(orig.1), orig.0.max(orig.1));
                    // Both stay on rows holding the record (a start above −k·TS, V-11).
                    let n_lo = ((-kt - lo) / kt + 1e-9).floor() + 1.0;
                    let n = (self.row_at(p.y, rect) - press_row)
                        .clamp(n_lo, ((dur - hi) / kt).floor().max(n_lo));
                    self.rmarks = Some((orig.0 + n * kt, orig.1 + n * kt));
                }
                RowDrag::New { orig } => {
                    // A new pair once the pointer left the row of the press.
                    if t != orig || self.rmarks.is_some_and(|m| m.0 == orig) {
                        self.rmarks = Some((orig, t));
                    }
                }
            }
        }
        if resp.drag_stopped_by(egui::PointerButton::Primary) || !resp.dragged() {
            self.mdrag = None;
            if self.rdrag.take().is_some()
                && let Some((a, b)) = self.rmarks
            {
                self.rmarks = Some((a.min(b), a.max(b)));
            }
        }
        hover
    }

    /// Where a ▼ dragged in the raster lands (V-15), in samples: `raw` = its position moved
    /// by the pointer, `x` = the ▼'s screen x now, `other` = the other marker (samples). As in
    /// SA a ▼ cannot be dragged past an edge: within [`SNAP_EDGE`] points of the left edge or
    /// past it, exactly on that edge's column of the marker's line (`start + n·TS` for the full line view); of the right edge: exactly one line after
    /// the start of the other marker's line (`other` at a row start: `other + TS`, so dT = TS
    /// to 1e-9 s and more, a sub-sample position); for a zoomed X view whose right edge is
    /// not a line's end, that edge's column of the nearest line. Elsewhere `raw` on its
    /// sample (a hand move drops a sub-sample refinement, U-23).
    fn move_target(&self, d: &MarkDrag, raw: f64, x: f32, other: f64, rect: egui::Rect) -> f64 {
        self.edge_target(d, raw, x, Some(other), rect)
    }

    /// [`Self::move_target`]; `other` = `None` (both markers move, V-18): on the right edge
    /// too the edge's column of the nearest line (no pair rule, dT is kept by the caller).
    fn edge_target(
        &self,
        d: &MarkDrag,
        raw: f64,
        x: f32,
        other: Option<f64>,
        rect: egui::Rect,
    ) -> f64 {
        let len = self.len as f64;
        let ts = d.ts;
        let start = self.start_s;
        let (x0, xs) = self.xv;
        let frac = |u: f64| {
            let c = u.rem_euclid(1.0);
            if c < EDGE_EPS || 1.0 - c < EDGE_EPS {
                0.0
            } else {
                c
            }
        };
        // The time of the ▼ moved exactly onto the screen x `edge` (s).
        let at_edge =
            |edge: f32| raw / self.sr + f64::from(edge - x) / f64::from(d.width.max(1.0)) * xs * ts;
        // The column `c` of the line nearest to the time `t` (s).
        let on_column = |t: f64, c: f64| start + (((t - start) / ts - c).round() + c) * ts;
        let t = if !(ts > 0.0 && ts.is_finite()) {
            None
        } else if x <= rect.left() + SNAP_EDGE {
            // On, near or past the left edge: it stops on the edge (SA).
            Some(on_column(at_edge(rect.left()), frac(x0)))
        } else if x >= rect.right() - SNAP_EDGE {
            let cr = frac(x0 + xs);
            Some(match other {
                // The end of the other marker's line: drawn on the right edge (pair rule).
                Some(other) if cr == 0.0 => {
                    let n = ((other / self.sr - start) / ts + EDGE_EPS).floor();
                    start + (n + 1.0) * ts
                }
                _ => on_column(at_edge(rect.right()), cr),
            })
        } else {
            None
        };
        match t.map(|t| t * self.sr) {
            Some(v) if (0.0..=len).contains(&v) => v,
            Some(v) if v.is_finite() => v.round().clamp(0.0, len),
            _ => raw.round().clamp(0.0, len),
        }
    }

    /// The V markers (V-7): a line through the rows and a green ▼ at the top (red: locked),
    /// at every line of the X view (V-11).
    fn paint_markers(
        &self,
        painter: &egui::Painter,
        rect: egui::Rect,
        marks: VmwMarkers,
        out: &VmwOut,
    ) {
        let (span, ks) = match out.markers {
            Some((a, b)) => (
                Some(out.marker_pos.unwrap_or((a as f64, b as f64))),
                Some((a, b)),
            ),
            None => (marks.span, marks.samples),
        };
        let (Some(span), Some((ka, kb))) = (span, ks) else {
            return;
        };
        let [xa, xb] = self.pair_xs(span, rect);
        for (xs, k) in [(xa, ka), (xb, kb)] {
            let locked = marks.locked == Some(k);
            for x in xs {
                painter.line_segment(
                    [egui::pos2(x, rect.top()), egui::pos2(x, rect.bottom())],
                    Stroke::new(1.0, if locked { LOCKED } else { MARKER }),
                );
                let fill = if locked { LOCKED } else { MARK_TRI };
                marker_tri::draw_marker_triangle(
                    painter,
                    egui::pos2(x, rect.top()),
                    TriDir::Down,
                    tri(),
                    fill,
                    crate::sonogram_view::palette_floor(self.palette),
                );
            }
        }
    }

    /// The row markers (V-12): a line across the raster and a ▶ at its left edge.
    fn paint_row_markers(&self, painter: &egui::Painter, rect: egui::Rect) {
        let Some((a, b)) = self.rmarks else {
            return;
        };
        for t in [a, b] {
            let y = self.row_marker_y(t, rect);
            if !(rect.top()..=rect.bottom()).contains(&y) {
                continue;
            }
            painter.hline(rect.x_range(), y, Stroke::new(1.0, ROW_MK));
            marker_tri::draw_marker_triangle(
                painter,
                egui::pos2(rect.left(), y),
                TriDir::Right,
                tri(),
                ROW_MK,
                crate::sonogram_view::palette_floor(self.palette),
            );
        }
    }

    /// The raster rectangle of the last frame (tests).
    #[cfg(test)]
    pub fn raster_rect(&self) -> egui::Rect {
        self.last_rect
    }

    /// The row markers (V-12): absolute times (s) of their rows' starts (Undo, sessions).
    pub fn row_markers(&self) -> Option<(f64, f64)> {
        self.rmarks
    }

    /// A double-click hid the window's markers (V-16): the row markers go to the stash (none
    /// shown: the stash is emptied, so an older pair does not come back) and a drag in
    /// progress ends.
    pub fn hide_markers(&mut self) {
        self.rstash = self.rmarks.take();
        self.rdrag = None;
        self.mdrag = None;
    }

    /// New markers were set in the WaveForm mode (V-16): the hidden row markers do not come
    /// back.
    pub fn drop_hidden(&mut self) {
        self.rstash = None;
    }

    /// Whether the WF window holds hidden V markers (V-16, every frame before
    /// [`VmwPanel::ui`]): `As time` stays on while they are hidden.
    pub fn set_v_hidden(&mut self, hidden: bool) {
        self.v_hidden = hidden;
    }

    /// The next double-click (V-16, in VMW or in the WaveForm mode): the hidden row markers
    /// come back.
    pub fn show_markers(&mut self) {
        // Row markers shown now (Undo of the hide, a new pair) win over a stale stash.
        if let Some(m) = self.rstash.take()
            && self.rmarks.is_none()
        {
            self.rmarks = Some(m);
        }
    }

    /// Set the row markers (Undo / Redo, V-12).
    pub fn set_row_markers(&mut self, m: Option<(f64, f64)>) {
        if self.rdrag.is_none() {
            self.rmarks = m.filter(|(a, b)| a.is_finite() && b.is_finite());
        }
    }

    /// The values are frequencies (a phase-detector output): the read-out shows Hz (V-13).
    /// The default palette follows the units (V-14) until the user chooses one.
    pub fn set_hz_units(&mut self, hz: bool) {
        self.hz = hz;
        if !self.palette_chosen {
            self.palette = default_palette(hz);
        }
    }

    /// Cursor read-out of the last frame (V-13; tests).
    #[cfg(test)]
    pub fn readout(&self) -> Option<Readout> {
        self.readout
    }

    /// Ticks of the X / Y scales of the last frame (V-10; tests).
    #[cfg(test)]
    pub fn scale_ticks(&self) -> &[Vec<crate::scales::Tick>; 2] {
        &self.last_ticks
    }

    /// Colour levels `(Bottom, Top)` in the signal's units and whether they are automatic.
    #[cfg(test)]
    pub fn levels(&self) -> ((f32, f32), bool) {
        (self.levels, self.auto_levels)
    }

    /// `As time` and its multiple N (V-8).
    #[cfg(test)]
    pub fn as_time(&self) -> (bool, u32) {
        (self.as_time, self.mult)
    }

    /// Set `As time` as the check box does (tests).
    #[cfg(test)]
    pub fn set_as_time(&mut self, on: bool, dt: Option<f64>) {
        self.as_time = on;
        self.as_time_toggled(dt);
    }

    /// Set the multiple N as the regulator does (tests).
    #[cfg(test)]
    pub fn set_mult(&mut self, n: u32) {
        self.mult = n.max(1);
        self.bound = true;
        self.bound_dt = None;
        self.bind_check = false;
    }

    /// The palette (tests).
    #[cfg(test)]
    pub fn palette(&self) -> Palette {
        self.palette
    }

    /// Info overlay lines (tests).
    #[cfg(test)]
    pub fn info_text(&self, dt: Option<f64>) -> Vec<String> {
        self.info_lines(dt)
    }

    /// Colour of a raster value (tests).
    #[cfg(test)]
    pub fn colour_of(&self, v: f32) -> Color32 {
        self.colour_fn()(v)
    }

    /// Start of row 0 (s).
    #[cfg(test)]
    pub fn start(&self) -> f64 {
        self.start_s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_unit_puts_the_spread_at_100_to_1000() {
        for (ext, want) in [
            ((-1.0f32, 1.0f32), 100.0f32),
            ((0.0, 0.002), 1e5),
            ((-500.0, 700.0), 0.1),
            ((1000.0, 1000.5), 1000.0),
        ] {
            let k = display_unit(ext);
            assert!((k / want - 1.0).abs() < 1e-5, "{ext:?}: {k}");
            let s = (ext.1 - ext.0) * k;
            assert!((100.0..1000.0).contains(&s), "{ext:?}: {s}");
        }
        // Flat or empty rasters: a finite unit.
        assert!(display_unit((5.0, 5.0)).is_finite());
        assert_eq!(display_unit((0.0, 0.0)), 1.0);
        assert_eq!(display_unit((f32::NAN, 1.0)), 1.0);
    }

    #[test]
    fn auto_levels_are_the_quantiles_with_a_floor() {
        assert_eq!(auto_levels((-0.8, 0.9), (-1.0, 1.0)), (-0.8, 0.9));
        assert_eq!(auto_levels((0.9, -0.8), (-1.0, 1.0)), (-0.8, 0.9));
        // A flat raster: a thousandth of the spread (or of the magnitude) around the value.
        let (b, t) = auto_levels((3.0, 3.0), (3.0, 3.0));
        assert!(t > b && (0.5 * (b + t) - 3.0).abs() < 1e-5, "{b} {t}");
        let (b, t) = auto_levels((0.0, 0.0), (0.0, 0.0));
        assert!(t > b, "{b} {t}");
    }

    #[test]
    fn raster_stats_skip_nan() {
        let mut v: Vec<f32> = (0..1000).map(|k| k as f32 / 999.0).collect();
        v.extend([f32::NAN; 50]);
        let (q, ext, median, h) = raster_stats(&v);
        assert!((median - 0.5).abs() < 2e-3, "{median}");
        assert_eq!(ext, (0.0, 1.0));
        assert!(
            (q.0 - 0.01).abs() < 2e-3 && (q.1 - 0.99).abs() < 2e-3,
            "{q:?}"
        );
        let h = h.unwrap();
        assert_eq!(h.counts.iter().sum::<u32>(), 1000);
        assert_eq!(h.lo_db, 0.0);
        assert!(h.counts.len() <= HIST_BINS + 1);
        let (_, _, _, none) = raster_stats(&[f32::NAN; 4]);
        assert!(none.is_none());
    }

    #[test]
    fn marker_column_wraps_at_ts() {
        assert_eq!(marker_column(1.0, 1.0, 0.1), 0.0);
        // One line later by rounding (0.025 s at 0.1 s start): column 0, not 0.999….
        assert_eq!(marker_column(0.125, 0.1, 0.025), 0.0);
        assert!((marker_column(1.025, 1.0, 0.1) - 0.25).abs() < 1e-9);
        // One line later: the same column.
        assert!((marker_column(1.125, 1.0, 0.1) - 0.25).abs() < 1e-9);
        // Before the start.
        assert!((marker_column(0.975, 1.0, 0.1) - 0.75).abs() < 1e-9);
        assert_eq!(marker_column(1.0, 0.0, 0.0), 0.0);
    }

    /// V-8: the Baudot steps 149.735 → 748.7 → 1497 → 2994 ms are 1×, 5×, 10×, 20× dT.
    #[test]
    fn as_time_multiples() {
        let dt = 0.149_735;
        assert!((multiple_period(dt, 5) - 0.748_675).abs() < 1e-12);
        assert!((multiple_period(dt, 10) - 1.497_35).abs() < 1e-12);
        assert!((multiple_period(dt, 20) - 2.994_7).abs() < 1e-12);
        assert_eq!(multiple_period(dt, 0), dt);
        assert_eq!(max_multiple(dt, 60.0), 400);
        assert_eq!(max_multiple(0.001, 60.0), MAX_MULT);
        assert_eq!(max_multiple(10.0, 5.0), 1);
        assert_eq!(max_multiple(0.0, 5.0), 1);
        assert_eq!(nearest_multiple(0.75, dt, 400), 5);
        assert_eq!(nearest_multiple(0.01, dt, 400), 1);
        assert_eq!(nearest_multiple(1e9, dt, 400), 400);
    }

    use crate::ui_kit::harness::Harness;
    use eframe::egui::{Event, Modifiers, PointerButton, Pos2, pos2};

    const SR: f64 = 8000.0;

    /// A keyed ±1 signal (bits of 100 samples), `n` samples.
    fn keyed(n: usize) -> Signal {
        let x: Vec<f32> = (0..n)
            .map(|k| if (k / 100) % 3 == 0 { 1.0 } else { -1.0 })
            .collect();
        Signal::new(x.into(), SR, "keyed")
    }

    /// Draw frames until the raster is ready.
    fn settle(h: &mut Harness, p: &mut VmwPanel, dt: Option<f64>, marks: VmwMarkers) {
        let t0 = std::time::Instant::now();
        loop {
            h.frame(Vec::new(), &mut |ui| {
                p.ui(ui, dt, marks, true);
            });
            if p.is_settled() && p.tex_key.is_some_and(|k| Some(k.0) == p.strip_key) {
                break;
            }
            assert!(t0.elapsed().as_secs() < 30, "raster job");
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        h.frame(Vec::new(), &mut |ui| {
            p.ui(ui, dt, marks, true);
        });
    }

    fn drag(h: &mut Harness, from: Pos2, to: Pos2, f: &mut dyn FnMut(&mut egui::Ui)) {
        let btn = |pos, pressed| Event::PointerButton {
            pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        };
        h.frame(vec![Event::PointerMoved(from)], f);
        h.frame(vec![btn(from, true)], f);
        for k in 1..=6 {
            h.frame(
                vec![Event::PointerMoved(from + (to - from) * (k as f32 / 6.0))],
                f,
            );
        }
        h.frame(vec![btn(to, false)], f);
        h.frame(Vec::new(), f);
    }

    /// The colour strip's rectangle and its body (lines) for the raster `r` (layout of
    /// [`VmwPanel::ui`] and [`ColorStrip::ui`]).
    fn strip_rects(p: &VmwPanel) -> (egui::Rect, f32, f32) {
        let r = p.raster_rect();
        let left = r.right() + ui_kit::BAR + color_strip::STRIP_GAP;
        let rect =
            egui::Rect::from_min_max(pos2(left, r.top()), pos2(left + p.strip_w, r.bottom()));
        (rect, rect.top() + 18.0 + 6.0 + 4.0, rect.bottom() - 4.0)
    }

    /// A keyed signal with values `lo` / `hi` (bits of 100 samples, a third at `hi`).
    fn keyed_between(n: usize, lo: f32, hi: f32) -> Signal {
        let x: Vec<f32> = (0..n)
            .map(|k| if (k / 100) % 3 == 0 { hi } else { lo })
            .collect();
        Signal::new(x.into(), SR, "keyed")
    }

    /// Drag the Top line of the colour strip by `dy` points.
    fn drag_top(h: &mut Harness, p: &mut VmwPanel, marks: VmwMarkers, dy: f32) {
        let (strip, top_y, bot_y) = strip_rects(p);
        let ax = p.strip.fallback.unwrap();
        let (k, o) = p.disp.unwrap();
        let t = p.levels().0.1;
        let y = ax.y(((f64::from(t) - o) * f64::from(k)) as f32, top_y, bot_y);
        let mut f = |ui: &mut egui::Ui| {
            p.ui(ui, None, marks, true);
        };
        drag(
            h,
            pos2(strip.center().x, y),
            pos2(strip.center().x, y + dy),
            &mut f,
        );
    }

    /// S-9: Bipolar on a signed raster centres the automatic levels on zero
    /// (±max(|Bottom|, |Top|)); a drag of one line mirrors the other; Auto centres again; any
    /// other palette has the plain quantiles; manual levels switched to Bipolar become
    /// symmetric. On an unsigned raster Bipolar keeps the plain levels (Bottom blue, Top red).
    #[test]
    fn s9_bipolar_levels_on_the_raster() {
        let rgb = |c: [u8; 4]| Color32::from_rgb(c[0], c[1], c[2]);
        let lut = Palette::Bipolar.lut();
        let marks = VmwMarkers::default();
        let s = keyed_between(40_000, -1.0, 3.0);
        let mut p = VmwPanel::new(1, &s, 0, Some(0.05), 0.0);
        p.apply_kv("palette", "bipolar");
        let mut h = Harness::new();
        settle(&mut h, &mut p, None, marks);
        let ((b, t), auto) = p.levels();
        assert!(auto);
        assert!((b + 3.0).abs() < 1e-3 && (t - 3.0).abs() < 1e-3, "{b} {t}");
        assert_eq!(p.colour_of(0.0), rgb(lut[128]), "zero: the neutral middle");
        assert_eq!(p.colour_of(3.0), rgb(lut[255]));
        assert_eq!(p.colour_of(-3.0), rgb(lut[0]));
        // Drag Top down: Bottom mirrors it about zero.
        drag_top(&mut h, &mut p, marks, 30.0);
        let ((b2, t2), auto) = p.levels();
        assert!(!auto && t2 < t - 0.05, "{b2} {t2}");
        assert!((b2 + t2).abs() < 1e-4, "symmetric: {b2} {t2}");
        // Auto (the strip's Auto button): centred again.
        let (strip, _, _) = strip_rects(&p);
        let mut f = |ui: &mut egui::Ui| {
            p.ui(ui, None, marks, true);
        };
        h.click(
            pos2(strip.center().x, strip.top() + 9.0),
            PointerButton::Primary,
            &mut f,
        );
        drop(f);
        let ((b3, t3), auto) = p.levels();
        assert!(auto && (b3 + 3.0).abs() < 1e-3 && (t3 - 3.0).abs() < 1e-3);
        // Another palette: the plain quantiles at once.
        p.apply_kv("palette", "viridis");
        let ((b4, t4), _) = p.levels();
        assert!(
            (b4 + 1.0).abs() < 1e-3 && (t4 - 3.0).abs() < 1e-3,
            "{b4} {t4}"
        );
        settle(&mut h, &mut p, None, marks);
        // Manual levels (a drag under Viridis) switched to Bipolar: ±max(|B|, |T|).
        drag_top(&mut h, &mut p, marks, 20.0);
        let ((b5, t5), auto) = p.levels();
        assert!(
            !auto && (b5 + 1.0).abs() < 1e-3 && t5 < 3.0 && t5 > 1.0,
            "{b5} {t5}"
        );
        p.apply_kv("palette", "bipolar");
        assert_eq!(p.levels(), ((-t5, t5), false));
        // The right scroll bar shifts the centre (both lines move together).
        let r = p.raster_rect();
        settle(&mut h, &mut p, None, marks);
        let mut f = |ui: &mut egui::Ui| {
            p.ui(ui, None, marks, true);
        };
        h.click(
            pos2(r.right() + ui_kit::BAR / 2.0, r.top() + 4.0),
            PointerButton::Primary,
            &mut f,
        );
        drop(f);
        let ((b6, t6), _) = p.levels();
        assert!(((t6 - b6) - 2.0 * t5).abs() < 1e-3 && t6 > t5, "{b6} {t6}");

        // Unsigned raster (1 … 3): Bipolar keeps the quantiles.
        let s = keyed_between(40_000, 1.0, 3.0);
        let mut q = VmwPanel::new(2, &s, 0, Some(0.05), 0.0);
        q.apply_kv("palette", "bipolar");
        settle(&mut h, &mut q, None, marks);
        let ((b, t), _) = q.levels();
        assert!((b - 1.0).abs() < 1e-3 && (t - 3.0).abs() < 1e-3, "{b} {t}");
        assert_eq!(q.colour_of(1.0), rgb(lut[0]));
        assert_eq!(q.colour_of(3.0), rgb(lut[255]));
    }

    /// S-9 (review): a Bipolar drag of the Top or the Bottom line stays symmetric about zero
    /// after every frame — drags in 5, 6 and 7 steps, with a frame without movement before
    /// the release; the band between the lines shifts both (the centre moves).
    #[test]
    fn s9_bipolar_drag_symmetric_every_frame() {
        let marks = VmwMarkers::default();
        let s = keyed_between(40_000, -1.0, 3.0);
        for (steps, which) in [(5, 0), (6, 1), (7, 0), (6, 2)] {
            let mut p = VmwPanel::new(1, &s, 0, Some(0.05), 0.0);
            p.apply_kv("palette", "bipolar");
            let mut h = Harness::new();
            settle(&mut h, &mut p, None, marks);
            let ((b0, t0), _) = p.levels();
            assert!((b0 + 3.0).abs() < 1e-3 && (t0 - 3.0).abs() < 1e-3);
            let (strip, top_y, bot_y) = strip_rects(&p);
            let ax = p.strip.fallback.unwrap();
            let (k, o) = p.disp.unwrap();
            let y_of = |v: f32| ax.y(((f64::from(v) - o) * f64::from(k)) as f32, top_y, bot_y);
            // 0: Top down, 1: Bottom up, 2: the band between them (a shift).
            let (from, dy) = match which {
                0 => (y_of(t0), 40.0),
                1 => (y_of(b0), -40.0),
                _ => (0.5 * (y_of(t0) + y_of(b0)), -30.0),
            };
            let from = pos2(strip.center().x, from);
            let to = from + egui::vec2(0.0, dy);
            let btn = |pos, pressed| Event::PointerButton {
                pos,
                button: PointerButton::Primary,
                pressed,
                modifiers: Modifiers::NONE,
            };
            let mut evs = vec![vec![Event::PointerMoved(from)], vec![btn(from, true)]];
            for i in 1..=steps {
                evs.push(vec![Event::PointerMoved(
                    from + (to - from) * (i as f32 / steps as f32),
                )]);
            }
            evs.push(Vec::new());
            evs.push(vec![btn(to, false)]);
            evs.push(Vec::new());
            let mut moved = false;
            for ev in evs {
                h.frame(ev, &mut |ui| {
                    p.ui(ui, None, marks, true);
                });
                let ((b, t), _) = p.levels();
                moved |= (t - t0).abs() > 0.05 || (b - b0).abs() > 0.05;
                if which == 2 {
                    assert!(
                        ((t - b) - 6.0).abs() < 1e-3,
                        "shift keeps the range: {b} {t}"
                    );
                } else {
                    assert!((b + t).abs() < 1e-4, "{steps} steps: {b} {t} not symmetric");
                }
            }
            assert!(moved, "{steps} steps / {which}: the drag moved the levels");
            if which == 2 {
                let ((b, t), _) = p.levels();
                assert!(b > b0 && t > t0, "band dragged up: both up, {b} {t}");
            }
        }
    }

    /// U-35: Options ▸ Default palette ▸ VMW — a palette there opens new panels with it, kept
    /// whatever the units and saved as a choice; Auto (SA) is the V-14 rule; a session wins
    /// over the default; panels already open keep theirs.
    #[test]
    fn u35_vmw_default_palette() {
        let s = keyed(16_000);
        let auto = VmwPanel::new(1, &s, 0, Some(0.05), 0.0);
        assert_eq!(auto.palette(), Palette::SaVmwRed);
        let auto_state = auto.session_state();
        crate::palette_defaults::set_vmw(Some(Palette::Bipolar));
        let mut p = VmwPanel::new(2, &s, 0, Some(0.05), 0.0);
        assert_eq!(p.palette(), Palette::Bipolar);
        p.set_hz_units(true);
        assert_eq!(p.palette(), Palette::Bipolar, "kept on a Hz source");
        assert_eq!(p.session_state().palette_default, Some(false));
        assert_eq!(
            auto.palette(),
            Palette::SaVmwRed,
            "an open panel keeps its own"
        );
        // A session saved with SA's default restores SA's default, not the option.
        let mut r = VmwPanel::new(3, &s, 0, Some(0.05), 0.0);
        r.restore_session(&auto_state);
        r.set_hz_units(true);
        assert_eq!(r.palette(), Palette::SaVmwPhase);
        crate::palette_defaults::set_vmw(None);
        let mut q = VmwPanel::new(4, &s, 0, Some(0.05), 0.0);
        q.set_hz_units(true);
        assert_eq!(q.palette(), Palette::SaVmwPhase, "Auto (SA): V-14");
        assert_eq!(q.session_state().palette_default, Some(true));
    }

    /// V-6: automatic levels from the raster (1 % / 99 %), the palette mapping (Bottom → first
    /// colour, Top → last), a drag of the Top line makes them manual, Auto brings them back,
    /// the right scroll bar moves both levels; palette and levels survive a session and old
    /// sessions (gamma / contrast, no palette) still load (grey, automatic).
    #[test]
    fn v6_colour_strip_on_the_raster() {
        let s = keyed(40_000);
        let mut p = VmwPanel::new(1, &s, 0, Some(0.05), 0.0);
        let mut h = Harness::new();
        let marks = VmwMarkers::default();
        settle(&mut h, &mut p, None, marks);
        let ((b, t), auto) = p.levels();
        assert!(auto, "automatic by default");
        assert!((b + 1.0).abs() < 1e-3 && (t - 1.0).abs() < 1e-3, "{b} {t}");
        assert_eq!(p.palette(), Palette::SaVmwRed);
        let lut = Palette::SaVmwRed.lut();
        let rgb = |c: [u8; 4]| Color32::from_rgb(c[0], c[1], c[2]);
        assert_eq!(p.colour_of(t), rgb(lut[255]));
        assert_eq!(p.colour_of(b), rgb(lut[0]));
        assert_eq!(p.colour_of(f32::NAN), BACKGROUND);
        assert_eq!(
            p.disp,
            Some((100.0, -1.0)),
            "spread 2 → 100 display units per unit, origin at the median"
        );
        let hist = p.strip.hist.as_ref().expect("histogram of the raster");
        assert!(hist.counts.iter().sum::<u32>() > 1000);
        // Drag the Top line down: manual levels, Top lower, Bottom stays.
        let r = p.raster_rect();
        let (strip, top_y, bot_y) = strip_rects(&p);
        let ax = p.strip.fallback.unwrap();
        let y = ax.y((t + 1.0) * 100.0, top_y, bot_y);
        let mut f = |ui: &mut egui::Ui| {
            p.ui(ui, None, marks, true);
        };
        drag(
            &mut h,
            pos2(strip.center().x, y),
            pos2(strip.center().x, y + 30.0),
            &mut f,
        );
        drop(f);
        let ((b2, t2), auto) = p.levels();
        assert!(!auto, "a dragged line: manual levels");
        assert!(t2 < t - 0.05 && (b2 - b).abs() < 1e-4, "{b2} {t2}");
        assert_eq!(p.colour_of(t2), rgb(lut[255]));
        // Auto button: the quantiles again.
        let mut f = |ui: &mut egui::Ui| {
            p.ui(ui, None, marks, true);
        };
        h.click(
            pos2(strip.center().x, strip.top() + 9.0),
            PointerButton::Primary,
            &mut f,
        );
        drop(f);
        let ((b3, t3), auto) = p.levels();
        assert!(auto && (b3 - b).abs() < 1e-6 && (t3 - t).abs() < 1e-6);
        // Right scroll bar (upper arrow): both levels move up by a tenth of the range.
        let mut f = |ui: &mut egui::Ui| {
            p.ui(ui, None, marks, true);
        };
        h.click(
            pos2(r.right() + ui_kit::BAR / 2.0, r.top() + 4.0),
            PointerButton::Primary,
            &mut f,
        );
        drop(f);
        let ((b4, t4), auto) = p.levels();
        assert!(!auto);
        assert!((t4 - t3 - 0.2).abs() < 1e-3, "{t3} → {t4}");
        assert!(((t4 - b4) - (t3 - b3)).abs() < 1e-4, "range kept");
        // Session: palette and manual levels.
        p.apply_kv("palette", "viridis");
        let st = p.session_state();
        assert_eq!(st.palette, Some(Palette::Viridis));
        assert_eq!(st.levels, Some((b4, t4)));
        let json = serde_json::to_string(&st).unwrap();
        let back: VmwState = serde_json::from_str(&json).unwrap();
        let mut q = VmwPanel::new(2, &s, 0, None, 0.0);
        q.restore_session(&back);
        assert_eq!(q.palette(), Palette::Viridis);
        assert_eq!(q.levels(), ((b4, t4), false));
        // A session saved before V-6.
        let old = r#"{"t0":0.1,"coarse":0.0,"fine":0.0,"angle_step":1.0,"step":2,"row_px":3,
            "gamma":0.7,"offset":0.1,"contrast":1.5,"start_s":0.5,"as_time":false}"#;
        let st: VmwState = serde_json::from_str(old).unwrap();
        assert_eq!((st.palette, st.levels, st.mult), (None, None, 1));
        q.restore_session(&st);
        assert_eq!(q.palette(), Palette::Grayscale, "the old grey look");
        assert!(q.levels().1, "automatic levels");
        assert_eq!((q.step(), q.start()), (2, 0.5));
    }

    /// V-6 on tiny values (amplitudes of 1e-4): the strip works in display units, the levels
    /// keep their full precision.
    #[test]
    fn v6_tiny_values() {
        let x: Vec<f32> = (0..20_000)
            .map(|k| if (k / 50) % 2 == 0 { 2e-4 } else { -1e-4 })
            .collect();
        let s = Signal::new(x.into(), SR, "tiny");
        let mut p = VmwPanel::new(1, &s, 0, Some(0.02), 0.0);
        let mut h = Harness::new();
        settle(&mut h, &mut p, None, VmwMarkers::default());
        let ((b, t), _) = p.levels();
        assert!(
            (b + 1e-4).abs() < 1e-8 && (t - 2e-4).abs() < 1e-8,
            "{b} {t}"
        );
        assert_eq!(p.disp.map(|d| d.0), Some(1e6));
        let lut = Palette::SaVmwRed.lut();
        assert_eq!(
            p.colour_of(0.5e-4),
            Color32::from_rgb(lut[128][0], lut[128][1], lut[128][2])
        );
    }

    /// T-25 / #31: `More ▾ › Multitone grid…` reports `VmwOut::multitone` once.
    #[test]
    fn more_menu_multitone_grid_is_reported_once() {
        let s = keyed(16_000);
        let mut p = VmwPanel::new(1, &s, 0, Some(0.02), 0.0);
        let mut h = Harness::new();
        let marks = VmwMarkers::default();
        settle(&mut h, &mut p, None, marks);
        let mut rect = egui::Rect::NOTHING;
        h.frame(Vec::new(), &mut |ui| rect = p.multitone_button(ui).rect);
        assert!(!p.multitone_req && rect.is_positive());
        h.click(rect.center(), PointerButton::Primary, &mut |ui| {
            p.multitone_button(ui);
        });
        assert!(p.multitone_req);
        let mut outs = Vec::new();
        for _ in 0..2 {
            h.frame(Vec::new(), &mut |ui| {
                outs.push(p.ui(ui, None, marks, false))
            });
        }
        assert!(outs[0].multitone && !outs[1].multitone);
    }

    /// V-8: with As time on, TS = N × dT; switching it on keeps TS (V-15) and shows the
    /// nearest multiple; the regulator steps N (the right end: the largest multiple within the record); typing a
    /// TS switches As time off.
    #[test]
    fn v8_as_time_steps_whole_multiples() {
        let s = keyed(80_000); // 10 s
        let dt = 0.149_735;
        let mut p = VmwPanel::new(1, &s, 0, Some(0.7), 0.0);
        let mut h = Harness::new();
        crate::tour::set_active(&h.ctx, true);
        let marks = VmwMarkers::default();
        settle(&mut h, &mut p, Some(dt), marks);
        p.set_as_time(true, Some(dt));
        assert_eq!(p.as_time(), (true, 5), "0.7 s ≈ 5 × dT");
        // V-15: switching on keeps TS (0.7 s is not a multiple).
        h.frame(Vec::new(), &mut |ui| {
            p.ui(ui, Some(dt), marks, true);
        });
        assert_eq!(p.period(), 0.7);
        assert!(p.info_text(Some(dt)).contains(&"TS ≈ 4.7 × dT".to_string()));
        for n in [1, 10, 20] {
            p.set_mult(n);
            h.frame(Vec::new(), &mut |ui| {
                p.ui(ui, Some(dt), marks, true);
            });
            assert!((p.period() - f64::from(n) * dt).abs() < 1e-12, "{n}");
        }
        let info = p.info_text(Some(dt));
        assert!(info.contains(&"TS = 20 × dT".to_string()), "{info:?}");
        // The regulator: its right end = the largest multiple (10 s / dT → 66).
        let reg = crate::tour::find_anchor(&h.ctx, "vmw:regulator", None).expect("regulator");
        let mut f = |ui: &mut egui::Ui| {
            p.ui(ui, Some(dt), marks, true);
        };
        h.click(
            pos2(reg.right() - 1.0, reg.center().y),
            PointerButton::Primary,
            &mut f,
        );
        drop(f);
        assert_eq!(p.as_time(), (true, 66));
        assert!((p.period() - 66.0 * dt).abs() < 1e-12);
        // The left end: 1 × dT.
        let mut f = |ui: &mut egui::Ui| {
            p.ui(ui, Some(dt), marks, true);
        };
        h.click(
            pos2(reg.left() + 1.0, reg.center().y),
            PointerButton::Primary,
            &mut f,
        );
        drop(f);
        assert_eq!(p.as_time(), (true, 1));
        assert!((p.period() - dt).abs() < 1e-12);
        // Without markers As time goes off; TS stays.
        h.frame(Vec::new(), &mut |ui| {
            p.ui(ui, None, marks, true);
        });
        assert!(!p.as_time().0);
        assert!((p.period() - dt).abs() < 1e-12);
    }

    /// Frames until a new raster arrived (after a change of the view).
    fn settle_again(h: &mut Harness, p: &mut VmwPanel) {
        let marks = VmwMarkers::default();
        h.frame(Vec::new(), &mut |ui| {
            p.ui(ui, None, marks, true);
        });
        settle(h, p, None, marks);
    }

    /// V-6 review: a flat raster far from zero (|z| of a clean FSK at 1.0 ± 1e-7, a steady
    /// carrier at 5) with the strip zoomed in: display values stay small (origin at the
    /// median), the strip draws (no endless tick loop), even on an axis at 1e8. Opening builds
    /// one raster (the strip does not widen to the first raster's labels).
    #[test]
    fn v6_flat_raster_far_from_zero() {
        for c in [1.0f32, 5.0, 1500.0] {
            let x: Vec<f32> = (0..20_000)
                .map(|k| c + if k % 7 == 0 { 1e-7 * c } else { 0.0 })
                .collect();
            let s = Signal::new(x.into(), SR, "flat");
            let mut p = VmwPanel::new(1, &s, 0, Some(0.02), 0.0);
            let mut h = Harness::new();
            settle(&mut h, &mut p, None, VmwMarkers::default());
            // One raster pass when VMW opens: the strip reserved room for these labels, the
            // display unit chosen from the raster does not widen it.
            let w_open = p.strip_w;
            for _ in 0..4 {
                h.frame(Vec::new(), &mut |ui| {
                    p.ui(ui, None, VmwMarkers::default(), true);
                });
            }
            assert!(p.is_settled(), "{c}: no new view after opening");
            assert_eq!(p.raster_jobs, 1, "{c}: raster jobs when VMW opens");
            assert_eq!(p.strip_w, w_open, "{c}: strip width when VMW opens");
            assert!(w_open >= p.strip.needed_width(), "{c}: labels fit");
            let (k, o) = p.disp.unwrap();
            assert!(
                (o - f64::from(c)).abs() <= f64::from(c) * 1e-6,
                "{c}: origin {o}"
            );
            let ax = p.strip.fallback.unwrap();
            assert!(
                ax.hi.abs() < 1e4 && ax.lo.abs() < 1e4,
                "{c}: {ax:?} (unit {k})"
            );
            // Zoomed in to the smallest span, then an axis at 1e8 (f32: t + step == t).
            for a in [
                StripAxis { lo: -0.5, hi: 0.5 },
                StripAxis {
                    lo: 1e8,
                    hi: 1e8 + 10.0,
                },
            ] {
                p.strip.axis = Some(a);
                for _ in 0..2 {
                    h.frame(Vec::new(), &mut |ui| {
                        p.ui(ui, None, VmwMarkers::default(), true);
                    });
                }
            }
            assert!(p.strip.needed_width() >= color_strip::STRIP_W);
            // The axis scrolled to 1e8 has longer labels: the strip widens to them (it only
            // grows, a few steps at most), then more frames do not resize the raster or start
            // a new job.
            let mut grows = 0;
            loop {
                let w = p.strip_w;
                settle(&mut h, &mut p, None, VmwMarkers::default());
                if p.strip_w == w {
                    break;
                }
                grows += 1;
                assert!(grows < 5, "{c}: the strip keeps growing ({})", p.strip_w);
            }
            let (w0, key0) = (p.strip_w, p.raster.as_ref().map(|r| r.key));
            for _ in 0..4 {
                h.frame(Vec::new(), &mut |ui| {
                    p.ui(ui, None, VmwMarkers::default(), true);
                });
            }
            assert_eq!(p.strip_w, w0, "{c}: strip width stable");
            assert!(p.job.is_none(), "{c}: no new raster job");
            assert_eq!(p.raster.as_ref().map(|r| r.key), key0);
            let ((b, t), _) = p.levels();
            assert!(t > b && (b - c).abs() < 1e-3 * c && (t - c).abs() < 1e-3 * c);
        }
    }

    /// V-6 review: the display unit follows the raster when its spread changes by orders of
    /// magnitude (silence, then ±0.01; a constant 5, then ±1), also after the user zoomed
    /// the strip's axis (the axis is reset then).
    #[test]
    fn v6_display_unit_follows_the_raster() {
        for (quiet, loud, unit) in [(0.0f32, 0.01f32, 1e4f32), (5.0, 1.0, 100.0)] {
            // 2 s of `quiet`, then 2 s of ±`loud`; short lines so the first page is quiet.
            let x: Vec<f32> = (0..32_000)
                .map(|k| {
                    if k < 16_000 {
                        quiet
                    } else if (k / 40) % 2 == 0 {
                        loud
                    } else {
                        -loud
                    }
                })
                .collect();
            let s = Signal::new(x.into(), SR, "steps");
            let mut p = VmwPanel::new(1, &s, 0, Some(0.002), 0.0);
            let mut h = Harness::new();
            settle(&mut h, &mut p, None, VmwMarkers::default());
            let first = p.disp.unwrap();
            // The user zooms the strip; then the raster moves to the loud part.
            p.strip.axis = Some(StripAxis { lo: -5.0, hi: 5.0 });
            p.apply_kv("start", "2.5");
            settle_again(&mut h, &mut p);
            let (k, o) = p.disp.unwrap();
            assert_ne!(first.0, k, "unit chosen again");
            assert_eq!(k, unit, "quiet {quiet}");
            assert!(o.abs() <= f64::from(loud), "{o}");
            let ((b, t), auto) = p.levels();
            assert!(
                auto && (b + loud).abs() < 1e-6 && (t - loud).abs() < 1e-6,
                "{b} {t}"
            );
            let spread = (t - b) * k;
            assert!((100.0..1000.0).contains(&spread), "{spread}");
            // The histogram is in the new units: it spans the raster's spread.
            let hs = p.strip.hist.as_ref().unwrap();
            let span = hs.bin_db * hs.counts.len() as f32;
            assert!((100.0..1100.0).contains(&span), "{span}");
            // Back to the quiet part (axis not zoomed now): chosen again too.
            p.apply_kv("start", "0");
            settle_again(&mut h, &mut p);
            assert_eq!(p.disp.unwrap().0, first.0);
        }
    }

    /// V-6 / V-17 tests: a job cancelled for a newer view that has drained leaves the old
    /// raster and no job until the next frame starts the current view's job; that is not
    /// settled (a settled check there let tests and the screenshot mode see the old raster).
    #[test]
    fn not_settled_after_a_drained_stale_job() {
        let s = keyed(40_000);
        let mut p = VmwPanel::new(1, &s, 0, Some(0.02), 0.0);
        let mut h = Harness::new();
        let marks = VmwMarkers::default();
        settle(&mut h, &mut p, None, marks);
        let old = p.raster.as_ref().unwrap().key;
        p.apply_kv("start", "2");
        h.frame(Vec::new(), &mut |ui| {
            p.ui(ui, None, marks, true);
        });
        // As in `raster_view` when the view changed while the job ran: cancelled, drained.
        let j = p.job.take().expect("a job for the new view");
        j.cancel();
        p.job_key = None;
        let t0 = std::time::Instant::now();
        while !j.is_finished() {
            assert!(t0.elapsed().as_secs() < 30, "cancelled job");
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        p.stale_job = Some(j);
        assert_eq!(p.raster.as_ref().unwrap().key, old);
        assert!(!p.is_settled(), "the old view's raster");
        assert!(p.stale_job.is_none() && p.job.is_none());
        settle(&mut h, &mut p, None, marks);
        let r = p.raster.as_ref().unwrap();
        assert_eq!(Some(r.key), p.view_key);
        assert_eq!(r.key.start_s, 2.0);
    }

    #[test]
    fn strip_labels_in_signal_units() {
        let s = StripScale::values(100.0, 0.0);
        // Ticks 10 display units apart = 0.1 signal units.
        assert_eq!(s.label(50.0, 10.0, 0), "0.5");
        assert_eq!(s.label(50.0, 10.0, 1), "0.50");
        assert_eq!(s.label(-1e-9, 10.0, 0), "0.0");
        let hz = StripScale::values(1.0, 0.0);
        // With an origin: origin + value / unit.
        let o = StripScale::values(1e8, 1.0);
        assert_eq!(o.label(10.0, 10.0, 0), "1.0000001");
        assert_eq!(o.label(0.0, 10.0, 0), "1.0000000");
        assert_eq!(hz.label(1200.0, 100.0, 0), "1200");
        assert_eq!(StripScale::DB.label(42.4, 10.0, 0), "42");
        assert_eq!(StripScale::DB.label(42.44, 10.0, 1), "42.4");
    }
}

#[cfg(test)]
mod v14_tester_tests;

#[cfg(test)]
mod v14_stage2_tests;

#[cfg(test)]
mod v14_stage2_tester_tests;

#[cfg(test)]
mod v14_palette_tests;

#[cfg(test)]
mod v14_more_tester_tests;

#[cfg(test)]
mod v15_tests;

#[cfg(test)]
mod v15_tester_tests;

#[cfg(test)]
mod v16_tests;

#[cfg(test)]
mod v17_v18_tests;

#[cfg(test)]
mod v17_v18_tester_tests;

#[cfg(test)]
mod v17_yzoom_tests;

#[cfg(test)]
mod s9t_tester_tests;
#[cfg(test)]
mod u34o_tester_tests;
#[cfg(test)]
mod u34t_tester_tests;
#[cfg(test)]
mod v11_39_tester_tests;
#[cfg(test)]
mod v6_one_pass_tests;
