//! VMW mode of the WaveForm window (V-1…V-9, spec §4.6): raster display of the "keying
//! voltage". SA switches the WF window itself into VMW with `- VMW -` and back with
//! `WaveForm`; this panel is the body of the WF window in that mode.
//!
//! Layout as in SA 6.2.1.8+ (shots item12_6, item203_2):
//! * top row: strobe combo (step 1…1000) · `Y scale - N` (row height 1…10 px) · `As time`
//!   (line time = N × Δt of the V markers, V-8) · `WaveForm` (back to WF) · big
//!   `TS SS:mmm.uuu.nnn` read-out where a left / right click on a digit adds / subtracts one
//!   unit of that digit (6.0.5.21) · `More ▾` (our extras: fine regulator, straighten by
//!   angle, Auto align);
//! * the raster with the right scroll bar = shift relative to zero (it moves both colour
//!   levels) and the bottom scroll bar = navigation in the file; at the right the colour strip
//!   of the sonogram (V-6, [`crate::color_strip`]): histogram of the raster values, draggable
//!   Top / Bottom, Auto, palette on right click — it replaces SA's Bright (gamma) and our old
//!   Contrast;
//! * the V markers inside the raster (V-7): green ▼ triangles at the top and a line through
//!   all rows. They are the document's V markers (shared with WaveForm and the sonogram): an
//!   absolute time `t` is drawn at the column `frac((t − start) / TS)`, where it lies in the
//!   raster's rows. As in U-13, a marker is grabbed by its ▼ in the band at the top of the
//!   raster (not by its line); dragging it by `dx` pixels moves it by `dx / width × TS`. A
//!   left-drag elsewhere sets a new pair, or, with a locked marker, moves the other marker to
//!   the time under the pointer. Info shows `dT`, `S = 1/dT` and `TSs = 1/TS`;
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

use eframe::egui::{self, Color32, ColorImage, RichText, Sense, Stroke, TextureHandle};
use sa_analysis::fsk::vmw::{self, RasterParams};
use sa_analysis::levels::Histogram;
use sa_core::Signal;
use sa_jobs::{JobHandle, JobOutcome};
use sa_render::{LevelMap, Palette};

use crate::color_strip::{self, ColorStrip, StripAxis, StripScale};
use crate::ui_kit;

/// Raster values and the parameters they were made with.
struct Raster {
    key: RasterParams,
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

/// Strobe steps offered in the list (any 1…1000 can be typed).
const STROBES: [u32; 11] = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000];
/// Largest multiple of Δt offered by the As time regulator (V-8).
pub const MAX_MULT: u32 = 1000;
/// Pick distance of a V marker (points).
const PICK: f32 = 5.0;
/// Height of the ▼ band at the top of the raster where a marker is grabbed (points, U-13).
const TRI_BAND: f32 = 12.0;
/// Accepted spread of the raster in display units before the strip's unit and origin are
/// chosen again ([`display_unit`]).
const DISPLAY_BAND: (f64, f64) = (10.0, 1e5);
const MARKER: Color32 = Color32::from_rgb(220, 220, 220);
const MARK_TRI: Color32 = Color32::from_rgb(40, 160, 40);
const LOCKED: Color32 = Color32::from_rgb(235, 50, 50);
const BACKGROUND: Color32 = Color32::from_rgb(0, 0, 40);
/// Bins of the raster histogram (V-6).
const HIST_BINS: usize = 400;

/// What the WF window must do after the VMW panel was drawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct VmwOut {
    /// `WaveForm` pressed: back to the WF mode.
    pub back: bool,
    /// The V markers were moved in the raster (V-7): their new samples.
    pub markers: Option<(usize, usize)>,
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
    /// Manual Bottom / Top levels in the signal's units; `None`: automatic.
    #[serde(default)]
    pub levels: Option<(f32, f32)>,
    /// `As time` multiple N (TS = N × Δt, V-8).
    #[serde(default = "yes_one")]
    pub mult: u32,
}

/// What a left-drag in the raster does (V-7).
#[derive(Debug, Clone, Copy, PartialEq)]
enum DragKind {
    /// One marker, grabbed by its ▼: `orig` = its refined position at the press (samples),
    /// `other` = the other marker's sample (unchanged).
    Move { orig: f64, other: usize },
    /// A new pair from `orig` (the time under the press, samples).
    NewPair { orig: f64 },
    /// U-13: with a locked marker the pair becomes (locked, the time under the pointer).
    ToPointer { locked: usize },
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
}

/// VMW state of a WF window.
pub struct VmwPanel {
    salt: u64,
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
    /// `As time`: the line time is `mult` × Δt of the V markers (V-8).
    as_time: bool,
    mult: u32,
    /// Palette of the raster (V-6).
    palette: Palette,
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
    /// Width of the strip (points): it only grows to the labels' need, and goes back to
    /// [`color_strip::STRIP_W`] when the source or the display unit changes — a width that
    /// followed every frame's labels would resize the raster, start a new raster job, change
    /// the labels again …
    strip_w: f32,
    /// The raster whose histogram the strip shows (its key), `None` after `disp` changed.
    strip_key: Option<RasterParams>,
    job: Option<JobHandle<Raster>>,
    raster: Option<Raster>,
    tex: Option<TextureHandle>,
    tex_key: Option<(RasterParams, u32, u32, Palette)>,
    line: Option<(egui::Pos2, egui::Pos2)>,
    /// V-marker drag in the raster (V-7).
    mdrag: Option<MarkDrag>,
    status: Option<String>,
    /// Automatic alignment in the background: `(T used, result)`.
    align_job: Option<JobHandle<(f64, Option<vmw::PeriodFit>)>>,
    /// The raster rectangle of the last frame (tests).
    last_rect: egui::Rect,
}

impl std::fmt::Debug for VmwPanel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VmwPanel")
            .field("salt", &self.salt)
            .finish_non_exhaustive()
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
    // A whole number of lines off by rounding (0.999…): column 0, not the right edge.
    if 1.0 - c < 1e-9 { 0.0 } else { c }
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
            palette: Palette::Sa,
            levels: (0.0, 1.0),
            auto_levels: true,
            disp: None,
            strip,
            strip_w: color_strip::STRIP_W,
            strip_key: None,
            job: None,
            raster: None,
            tex: None,
            tex_key: None,
            line: None,
            mdrag: None,
            status: None,
            align_job: None,
            last_rect: egui::Rect::NOTHING,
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
            levels: (!self.auto_levels).then_some(self.levels),
            mult: self.mult,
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
        if fin(s.start_s) && s.start_s >= 0.0 {
            self.start_s = s.start_s;
        }
        self.as_time = s.as_time;
        self.mult = s.mult.clamp(1, MAX_MULT);
        // Older sessions: the grey look they had.
        self.palette = s.palette.unwrap_or(Palette::Grayscale);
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
        self.strip_w = color_strip::STRIP_W;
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

    /// No job running and the image matches the settings.
    pub fn is_settled(&mut self) -> bool {
        self.poll();
        self.src_job.is_none()
            && self.job.is_none()
            && self.align_job.is_none()
            && self.raster.is_some()
    }

    /// Screenshot mode settings (`period` ms, `step`, `rows` px, `start` s, `detune` fraction,
    /// `palette` name).
    pub fn apply_kv(&mut self, k: &str, v: &str) {
        let n = v.parse::<f64>().ok();
        match (k, n) {
            ("period", Some(ms)) => self.set_period(ms / 1000.0),
            ("detune", Some(f)) => self.fine = f,
            ("step", Some(s)) => self.step = (s as u32).clamp(1, 1000),
            ("rows" | "row_px", Some(r)) => self.row_px = (r as u32).clamp(1, 10),
            ("start", Some(s)) => self.start_s = s,
            ("align", _) => self.auto_align(),
            ("palette", _) => match Palette::ALL
                .into_iter()
                .find(|p| p.name().eq_ignore_ascii_case(v))
            {
                Some(p) => self.palette = p,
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
        if let Some(h) = &mut self.job
            && let Some(o) = h.take_result()
        {
            self.job = None;
            if let JobOutcome::Done(r) = o {
                if r.hist.is_some() {
                    self.update_display(r.ext, r.median);
                }
                if self.auto_levels && r.hist.is_some() {
                    self.levels = auto_levels(r.q, r.ext);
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
            self.strip_w = color_strip::STRIP_W;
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
    fn top_row(&mut self, ui: &mut egui::Ui, dt: Option<f64>, out: &mut VmwOut) {
        ui.horizontal(|ui| {
            egui::ComboBox::from_id_salt(("vmw_strobe", self.salt))
                .width(56.0)
                .selected_text(self.step.to_string())
                .show_ui(ui, |ui| {
                    for s in STROBES {
                        ui.selectable_value(&mut self.step, s, s.to_string());
                    }
                    ui.add(egui::DragValue::new(&mut self.step).range(1..=1000))
                        .on_hover_text("Any step 1…1000");
                })
                .response
                .on_hover_text("Build of image: stroboscopic step, rows advance by step × TS");
            egui::ComboBox::from_id_salt(("vmw_y", self.salt))
                .width(96.0)
                .selected_text(format!("Y scale - {}", self.row_px))
                .show_ui(ui, |ui| {
                    for n in 1..=10u32 {
                        ui.selectable_value(&mut self.row_px, n, format!("Y scale - {n}"));
                    }
                })
                .response
                .on_hover_text("Stretching of a line to N pixels");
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
            ui.menu_button("More ▾", |ui| self.more_menu(ui));
            if self.job.is_some() || self.align_job.is_some() || self.src_job.is_some() {
                ui.spinner();
            }
        });
    }

    /// `As time` was switched: on, N = the multiple of Δt nearest to TS (V-8).
    fn as_time_toggled(&mut self, dt: Option<f64>) {
        if self.as_time
            && let Some(d) = dt.filter(|d| *d > 0.0)
        {
            let dur = self.len as f64 / self.sr;
            self.mult = nearest_multiple(self.period(), d, max_multiple(d, dur));
            self.set_period(multiple_period(d, self.mult));
        }
    }

    /// Our extras without a place in SA's VMW toolbar.
    fn more_menu(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label("Fine ±0.1 %");
            if ui
                .add(egui::Slider::new(&mut self.fine, -1e-3..=1e-3).show_value(false))
                .changed()
            {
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
            let w = self.tex_key.map_or(800.0, |k| k.0.width as f64);
            let (k, rp) = (self.step, f64::from(self.row_px));
            if ui
                .button("◀")
                .on_hover_text("Straighten a slant to the left")
                .clicked()
            {
                let t = vmw::period_from_angle(self.period(), -self.angle_step, rp, w, k);
                self.as_time = false;
                self.set_period(t);
            }
            if ui
                .button("▶")
                .on_hover_text("Straighten a slant to the right")
                .clicked()
            {
                let t = vmw::period_from_angle(self.period(), self.angle_step, rp, w, k);
                self.as_time = false;
                self.set_period(t);
            }
        });
        if self.align_job.is_some() {
            if ui.button("■ Stop auto align").clicked() {
                self.align_job = None;
                self.status = None;
            }
        } else if ui
            .button("Auto align")
            .on_hover_text(
                "Measure the period of the frame structure near TS (autocorrelation of up to \
                 200 rows; a repeating sync word of 5 % of a frame is enough)",
            )
            .clicked()
        {
            self.auto_align();
            ui.close();
        }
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
        if dt.is_none() {
            self.as_time = false;
        }
        // V-8: TS = N × Δt; it stays while a marker is dragged in the raster.
        if self.as_time
            && self.mdrag.is_none()
            && let Some(d) = dt
        {
            self.mult = self.mult.clamp(1, max_multiple(d, dur));
            let t = multiple_period(d, self.mult);
            if (t - self.period()).abs() > 1e-15 {
                self.set_period(t);
            }
        }
        self.top_row(ui, dt, &mut out);
        let bottom_h = 26.0 + ui_kit::BAR;
        let avail = ui.available_size();
        let (outer, _) = ui.allocate_exact_size(
            egui::vec2(avail.x.max(200.0), (avail.y - bottom_h).max(120.0)),
            Sense::hover(),
        );
        // The strip widens to its labels (values mode), never narrower (no resize loop).
        self.strip_w = self.strip_w.max(self.strip.needed_width());
        let strip_w = self.strip_w + color_strip::STRIP_GAP;
        let rect = egui::Rect::from_min_max(
            outer.min,
            egui::pos2(
                outer.right() - ui_kit::BAR - strip_w,
                outer.bottom() - ui_kit::BAR,
            ),
        );
        self.last_rect = rect;
        let resp = ui.interact(
            rect,
            egui::Id::unique(("vmw_canvas", self.salt)),
            Sense::click_and_drag(),
        );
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
        let rows = ((rect.height() / self.row_px as f32) as usize).max(1);
        let page = (rows as f64 * self.period() * f64::from(self.step)).min(dur);
        let last = self.last_start(dur);
        let mut start = self.start_s;
        if ui_kit::scroll_bar_at(
            ui,
            ("vmw_nav", self.salt),
            egui::Rect::from_min_max(
                egui::pos2(rect.left(), rect.bottom()),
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
        // Bottom row: TS field (SA's S:mmm.uuu.nnn) + the non-linear regulator.
        ui.horizontal(|ui| {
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
            ui.spacing_mut().slider_width = (ui.available_width() - 260.0).max(120.0);
            match dt.filter(|_| self.as_time) {
                Some(d) => {
                    // V-8: whole multiples of Δt.
                    let max = max_multiple(d, dur);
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
                        self.set_period(multiple_period(d, self.mult));
                    }
                    ui.label(RichText::new(format!("{} × dT", self.mult)).monospace());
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
        if self.as_time && dt.is_some() {
            lines.push(format!("TS = {} × dT", self.mult));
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
            self.levels = (from_d(map.bottom()), from_d(map.top()));
            self.auto_levels = false;
        }
        if r.auto {
            self.auto_levels = true;
            if let Some(r) = &self.raster {
                self.levels = auto_levels(r.q, r.ext);
            }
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

    /// x of the absolute sample position `pos` in the raster `rect` (V-7).
    fn marker_x(&self, pos: f64, rect: egui::Rect) -> f32 {
        let c = marker_column(pos / self.sr, self.start_s, self.period());
        rect.left() + (c * f64::from(rect.width())) as f32
    }

    /// Absolute time (s) under the point `p` of the raster.
    fn time_at(&self, p: egui::Pos2, rect: egui::Rect) -> f64 {
        let col = f64::from(p.x - rect.left()) / f64::from(rect.width());
        let row = ((p.y - rect.top()) / self.row_px as f32).max(0.0).floor() as f64;
        self.start_s + (row * f64::from(self.step) + col) * self.period()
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
        let width = (rect.width() as usize).clamp(64, 2048);
        let key = RasterParams {
            start_s: self.start_s,
            period_s: self.period(),
            step: self.step,
            rows,
            width,
        };
        if self.raster.as_ref().is_none_or(|r| r.key != key)
            && self.job.is_none()
            && let Some(x) = self.x.clone()
        {
            let sr = self.sr;
            self.job = Some(sa_jobs::spawn("VMW raster", move |_ctx| {
                let values = vmw::raster(&x, sr, &key);
                let (q, ext, median, hist) = raster_stats(&values);
                Ok(Raster {
                    key,
                    values,
                    q,
                    ext,
                    median,
                    hist,
                })
            }));
        }
        // Wheel / trackpad (U-10): the X axis (one period per row) is fixed, so any scroll
        // moves through the file (rows), inside it; a pinch does nothing.
        let w = crate::plot_util::read_wheel(ui, resp.hovered());
        if w.pan != 0.0 {
            let rows_per = f64::from(-w.pan) / f64::from(self.row_px);
            self.start_s = (self.start_s + rows_per * self.period() * f64::from(self.step))
                .clamp(0.0, self.last_start(dur));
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
                let h = r.key.rows as f32 * self.row_px as f32;
                let dst = egui::Rect::from_min_size(rect.min, egui::vec2(rect.width(), h));
                painter.image(
                    t.id(),
                    dst,
                    egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                    Color32::WHITE,
                );
            }
        }
        let hover_marker = self.markers_input(ui, rect, resp, marks, out);
        self.paint_markers(&painter, rect, marks, out.markers);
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
                let w = rect.width() as f64;
                let t = vmw::period_from_slant(
                    self.period(),
                    dx,
                    dy,
                    f64::from(self.row_px),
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
        // Cursor (U-14): resize on a V marker, crosshair elsewhere over the raster (a left
        // drag sets a new pair, a right-drag draws the slant line).
        use crate::plot_cursor::{PlotDrag, PlotHit};
        let drag = if self
            .mdrag
            .is_some_and(|d| matches!(d.kind, DragKind::Move { .. }))
        {
            Some(PlotDrag::VMarker)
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
                Some(true) => PlotHit::Locked,
                Some(false) => PlotHit::VMarker,
                None => PlotHit::Select,
            }),
            drag,
        );
        if let Some(p) = resp.hover_pos() {
            let row = ((p.y - rect.top()) / self.row_px as f32) as usize;
            let t = self.time_at(p, rect);
            resp.clone().on_hover_text_at_pointer(format!(
                "row {row}, t {t:.6} s  (drag a ▼ at the top: move that V marker; left-drag: \
                 new V markers; right-drag along a slant to align)"
            ));
        }
    }

    /// The marker whose ▼ is under `p` (U-13: only the band at the top of the raster grabs a
    /// marker, not its line in the plot): `(index 0 / 1, locked)`. Both within reach: the
    /// unlocked one, else (two markers on one column, TS = dT) the second one, so a drag
    /// opens the pair.
    fn hit_marker(
        &self,
        p: egui::Pos2,
        rect: egui::Rect,
        marks: VmwMarkers,
    ) -> Option<(usize, bool)> {
        if p.y > rect.top() + TRI_BAND {
            return None;
        }
        let (a, b) = marks.span?;
        let d = [
            (p.x - self.marker_x(a, rect)).abs(),
            (p.x - self.marker_x(b, rect)).abs(),
        ];
        let lk = [marks.is_locked(0), marks.is_locked(1)];
        let i = match (d[0] <= PICK, d[1] <= PICK) {
            (true, true) if lk[0] != lk[1] => usize::from(lk[0]),
            (true, true) => usize::from(d[1] <= d[0]),
            (true, false) => 0,
            (false, true) => 1,
            (false, false) => return None,
        };
        Some((i, lk[i]))
    }

    /// Left-drag in the raster (V-7, U-13): an unlocked marker grabbed by its ▼ moves by
    /// `dx / width × TS`; elsewhere (also on a marker's line in the plot) a new pair from the
    /// time under the press, or with a locked marker the pair (locked, the time under the
    /// pointer). Returns what the pointer is over (`Some(locked)` on a ▼).
    fn markers_input(
        &mut self,
        ui: &egui::Ui,
        rect: egui::Rect,
        resp: &egui::Response,
        marks: VmwMarkers,
        out: &mut VmwOut,
    ) -> Option<bool> {
        let hover = resp
            .hover_pos()
            .and_then(|p| self.hit_marker(p, rect, marks))
            .map(|h| h.1);
        if resp.drag_started_by(egui::PointerButton::Primary)
            && let Some(p) = ui.input(|i| i.pointer.press_origin())
        {
            let t = self.time_at(p, rect) * self.sr;
            let kind = match (self.hit_marker(p, rect, marks), marks.span, marks.samples) {
                (Some((i, false)), Some((a, b)), Some((ka, kb))) => {
                    let (orig, other) = if i == 0 { (a, kb) } else { (b, ka) };
                    Some(DragKind::Move { orig, other })
                }
                _ => match marks.locked_marker() {
                    Some(locked) => Some(DragKind::ToPointer { locked }),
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
            });
        }
        if let Some(d) = self.mdrag
            && resp.dragged_by(egui::PointerButton::Primary)
            && let Some(p) = resp.interact_pointer_pos()
        {
            let dx = f64::from(p.x - d.press_x);
            let shift = dx / f64::from(d.width.max(1.0)) * d.ts * self.sr;
            let clamp = |v: f64| v.round().clamp(0.0, self.len as f64) as usize;
            out.markers = match d.kind {
                DragKind::Move { orig, other } => Some((clamp(orig + shift), other)),
                DragKind::NewPair { orig } if dx.abs() >= 3.0 => {
                    Some((clamp(orig), clamp(orig + shift)))
                }
                DragKind::NewPair { .. } => None,
                DragKind::ToPointer { locked } => {
                    Some((locked, clamp(self.time_at(p, rect) * self.sr)))
                }
            };
        }
        if resp.drag_stopped_by(egui::PointerButton::Primary) || !resp.dragged() {
            self.mdrag = None;
        }
        hover
    }

    /// The V markers (V-7): a line through the rows and a green ▼ at the top (red: locked).
    fn paint_markers(
        &self,
        painter: &egui::Painter,
        rect: egui::Rect,
        marks: VmwMarkers,
        moved: Option<(usize, usize)>,
    ) {
        let (span, ks) = match moved {
            Some((a, b)) => (Some((a as f64, b as f64)), Some((a, b))),
            None => (marks.span, marks.samples),
        };
        let (Some((a, b)), Some((ka, kb))) = (span, ks) else {
            return;
        };
        for (pos, k) in [(a, ka), (b, kb)] {
            let x = self.marker_x(pos, rect);
            let locked = marks.locked == Some(k);
            painter.line_segment(
                [egui::pos2(x, rect.top()), egui::pos2(x, rect.bottom())],
                Stroke::new(1.0, if locked { LOCKED } else { MARKER }),
            );
            let tri = if locked { LOCKED } else { MARK_TRI };
            painter.add(egui::Shape::convex_polygon(
                vec![
                    egui::pos2(x - 5.0, rect.top()),
                    egui::pos2(x + 5.0, rect.top()),
                    egui::pos2(x, rect.top() + 8.0),
                ],
                tri,
                Stroke::NONE,
            ));
        }
    }

    /// The raster rectangle of the last frame (tests).
    #[cfg(test)]
    pub fn raster_rect(&self) -> egui::Rect {
        self.last_rect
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
        assert_eq!(p.palette(), Palette::Sa);
        let lut = Palette::Sa.lut();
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
        let lut = Palette::Sa.lut();
        assert_eq!(
            p.colour_of(0.5e-4),
            Color32::from_rgb(lut[128][0], lut[128][1], lut[128][2])
        );
    }

    /// V-8: with As time on, TS = N × dT; switching it on takes the nearest multiple; the
    /// regulator steps N (the right end: the largest multiple within the record); typing a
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
        assert!((p.period() - 5.0 * dt).abs() < 1e-12);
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
    /// median), the strip draws (no endless tick loop), even on an axis at 1e8.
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
            // The width settles (it only grows, a few steps at most): then more frames do not
            // resize the raster or start a new job.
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
