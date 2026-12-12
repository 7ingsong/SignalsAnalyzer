//! WF "Sum" mode (W-8, spec §4.5): the histogram of the values of the **visible part** of the
//! signal drawn over the dimmed trace in the same plot, with two H markers and **Count freqs**
//! (D-20…D-23).
//!
//! * The histogram (2²⁰ bins) is built in a background job whenever the visible range changes;
//!   it is drawn from cumulative counts, one bar per pixel row, sharing the WF's vertical
//!   axis — the WF's vertical zoom buttons give the 0.5…0.01 Hz/pixel scale (D-21) and its
//!   right scroll bar the shift. Yellow on a Hz scale (phase-detector output), green
//!   otherwise (SA's colour cue, 6.0.5.6).
//! * H markers: horizontal lines across the plot with ▶ triangles on the left edge. Right-drag
//!   (or Shift-drag) sets them, a marker is dragged by its triangle (as in SA, U-13: a press on
//!   the line inside the plot does not grab it); right-click on a triangle fixes the
//!   marker (green → red) — only one marker can be fixed, a fixed marker does not move (D-20).
//!   On a Hz scale (phase-detector output) this is the one H-marker pair of the WF window,
//!   worked like the sonogram's H markers by [`crate::wave_view`] (U-25: rectangle drag, the
//!   left band and the Hz scale, double-click, Undo); [`HistPanel::interact`] is the mouse
//!   handling of Sum on a plain WF.
//! * Count freqs (popup of the plot) runs in a job; the result is a small floating label
//!   `Freq grid: N / Delta: Δf Hz` that can be moved with the mouse and is removed by a right
//!   click, with −/+ (manual correction, D-23) and `Set n-Ary`. The fitted grid is drawn over
//!   the histogram.

use std::sync::Arc;

use eframe::egui::{self, Color32, Pos2, Rect, Sense, Stroke};
use sa_analysis::fsk::histogram::{self, CountFreqs, GridFit, Histogram};
use sa_core::{Samples, Signal};
use sa_jobs::{JobHandle, JobOutcome};

use crate::plot_util::{HZ_DEC, HZ_DEC_FINE, fmt_freq, fmt_hz};

const BINS: usize = 1 << 20;
const MARK: Color32 = Color32::from_rgb(60, 230, 60);
const FIXED: Color32 = Color32::from_rgb(240, 60, 60);
const GRID: Color32 = Color32::from_rgb(250, 120, 60);
/// Width of the H markers' ▶ triangles' grab zone at the left edge of the plot (points).
const TRI_W: f32 = 14.0;

/// Histogram with cumulative counts.
struct Cum {
    h: Histogram,
    cum: Vec<f64>,
}

impl Cum {
    fn new(h: Histogram) -> Cum {
        let mut cum = Vec::with_capacity(h.counts.len() + 1);
        let mut acc = 0.0;
        cum.push(0.0);
        for c in &h.counts {
            acc += c;
            cum.push(acc);
        }
        Cum { h, cum }
    }

    /// Count in `[a, b)` (linear inside bins).
    fn count(&self, a: f64, b: f64) -> f64 {
        let at = |v: f64| {
            let x = self.h.bin_of(v).clamp(0.0, self.h.counts.len() as f64);
            let i = x.floor() as usize;
            let f = x - i as f64;
            if i >= self.h.counts.len() {
                self.cum[self.cum.len() - 1]
            } else {
                self.cum[i] + f * self.h.counts[i]
            }
        };
        (at(b) - at(a)).max(0.0)
    }
}

/// Actions of the histogram for the app.
#[derive(Debug, Clone, PartialEq)]
pub enum HistAction {
    /// Set n-Ary (grid size) and shift (Δf, Hz scale only) of the document.
    SetGrid(u32, Option<f64>),
}

/// Vertical mapping of the WF plot: value ↔ screen y.
#[derive(Debug, Clone, Copy)]
pub struct YMap {
    /// Value at the vertical centre of the plot.
    pub centre: f64,
    /// Value units per pixel.
    pub upp: f64,
    /// Plot rectangle.
    pub rect: Rect,
}

impl YMap {
    /// Screen y of value `v`.
    pub fn y(&self, v: f64) -> f32 {
        self.rect.center().y - ((v - self.centre) / self.upp) as f32
    }

    /// Value at screen y.
    pub fn v(&self, y: f32) -> f64 {
        self.centre + f64::from(self.rect.center().y - y) * self.upp
    }
}

/// State of the Sum mode of a WF window.
pub struct HistPanel {
    salt: u64,
    job: Option<JobHandle<Cum>>,
    hist: Option<Arc<Cum>>,
    /// Sample range and component of the histogram (requested).
    range: Option<((usize, usize), usize)>,
    /// The two H markers (value units).
    pub markers: [Option<f64>; 2],
    /// Index of the fixed marker.
    fixed: Option<usize>,
    drag: Option<usize>,
    cf_job: Option<JobHandle<Result<CountFreqs, String>>>,
    result: Option<Result<CountFreqs, String>>,
    /// Manually corrected grid (D-23).
    manual: Option<GridFit>,
    /// Floating result label: offset from the plot's top-left corner (`None`: closed).
    label: Option<egui::Vec2>,
}

impl std::fmt::Debug for HistPanel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HistPanel")
            .field("salt", &self.salt)
            .finish_non_exhaustive()
    }
}

/// Samples converted per chunk for I/Q (no full copy of the visible range).
const CHUNK: usize = 1 << 20;
/// Most values given to Count freqs from an I/Q record (decimated beyond that).
const CF_MAX: usize = 1 << 22;

/// Value `i` of component `comp` (real: the value; I/Q: 0 = I, otherwise |z|).
fn value(s: &Samples, comp: usize, i: usize) -> f32 {
    match s {
        Samples::Real(v) => v[i],
        Samples::Complex(v) if comp == 0 => v[i].re,
        Samples::Complex(v) => v[i].norm(),
    }
}

/// "Markers on the lines: a / b" when Count freqs snapped the H markers (D-32) by more than a
/// display digit (0.005 of the value unit or 1e-4 of the span).
fn snapped_text(markers: [Option<f64>; 2], snapped: (f64, f64)) -> Option<String> {
    let [Some(m0), Some(m1)] = markers else {
        return None;
    };
    let (g0, g1) = (m0.min(m1), m0.max(m1));
    let eps = (1e-4 * (g1 - g0).abs()).min(0.005);
    let moved = (snapped.0 - g0).abs().max((snapped.1 - g1).abs());
    (moved > eps).then(|| {
        format!(
            "markers snapped to the lines: {} / {}",
            fmt_freq(snapped.0, HZ_DEC),
            fmt_freq(snapped.1, HZ_DEC)
        )
    })
}

/// The warning for a grid whose only channels are split pairs at both extremes (D-32).
fn split_fsk2_text(shift: f64, hz: bool) -> String {
    if hz {
        format!(
            "looks like FSK-2 with split tones (shift {})",
            fmt_hz(shift, HZ_DEC)
        )
    } else {
        format!("looks like FSK-2 with split tones (shift {shift:.4})")
    }
}

/// Histogram of component `comp` of samples `[a, b)`: a real record is read in place; an
/// I/Q one in chunks of [`CHUNK`] (two passes: range, then counts), never copied whole.
fn comp_histogram(
    s: &Samples,
    comp: usize,
    (a, b): (usize, usize),
    ctx: &sa_jobs::JobContext,
) -> Result<Histogram, sa_jobs::Cancelled> {
    if let Samples::Real(v) = s {
        return Ok(histogram::value_histogram(&v[a..b], None, BINS));
    }
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for c in (a..b).step_by(CHUNK) {
        ctx.check()?;
        for i in c..(c + CHUNK).min(b) {
            let v = f64::from(value(s, comp, i));
            if v.is_finite() {
                lo = lo.min(v);
                hi = hi.max(v);
            }
        }
    }
    if lo > hi {
        (lo, hi) = (-1.0, 1.0);
    }
    // Include the maximum: widen by a hair.
    let hi = hi + (hi - lo).max(1e-12) * 1e-6;
    let mut out: Option<Histogram> = None;
    let mut buf = Vec::with_capacity(CHUNK.min(b - a));
    for c in (a..b).step_by(CHUNK) {
        ctx.check()?;
        buf.clear();
        buf.extend((c..(c + CHUNK).min(b)).map(|i| value(s, comp, i)));
        let h = histogram::value_histogram(&buf, Some((lo, hi)), BINS);
        match &mut out {
            Some(o) => o
                .counts
                .iter_mut()
                .zip(&h.counts)
                .for_each(|(x, y)| *x += y),
            None => out = Some(h),
        }
    }
    Ok(out.unwrap_or_else(|| histogram::value_histogram(&[], Some((lo, hi)), BINS)))
}

/// Values of component `comp` of `[a, b)` for Count freqs: an I/Q record is decimated to at
/// most [`CF_MAX`] values.
fn cf_values(s: &Samples, comp: usize, (a, b): (usize, usize)) -> Vec<f32> {
    let step = (b - a).div_ceil(CF_MAX).max(1);
    (a..b).step_by(step).map(|i| value(s, comp, i)).collect()
}

impl HistPanel {
    /// New panel.
    pub fn new(salt: u64) -> HistPanel {
        HistPanel {
            salt,
            job: None,
            hist: None,
            range: None,
            markers: [None, None],
            fixed: None,
            drag: None,
            cf_job: None,
            result: None,
            manual: None,
            label: None,
        }
    }

    /// No job running.
    pub fn is_settled(&mut self) -> bool {
        self.poll();
        self.job.is_none() && self.cf_job.is_none()
    }

    /// The fitted (or manually corrected) grid.
    pub fn grid(&self) -> Option<&GridFit> {
        self.manual.as_ref().or(self
            .result
            .as_ref()
            .and_then(|r| r.as_ref().ok())
            .map(|c| &c.grid))
    }

    fn poll(&mut self) {
        if let Some(h) = &mut self.job
            && let Some(o) = h.take_result()
        {
            self.job = None;
            if let JobOutcome::Done(c) = o {
                self.hist = Some(Arc::new(c));
            }
        }
        if let Some(h) = &mut self.cf_job
            && let Some(o) = h.take_result()
        {
            self.cf_job = None;
            self.result = match o {
                JobOutcome::Done(r) => Some(r),
                JobOutcome::Panicked(m) => Some(Err(format!("internal error: {m}"))),
                JobOutcome::Cancelled => None,
            };
            self.manual = None;
        }
    }

    /// Keep the histogram of samples `r` (the visible part) up to date: a new job starts when
    /// the range changed and no job is running (the newest range wins).
    /// `comp`: the component (real: 0; I/Q: 0 = I, 2 = |z|).
    pub fn ensure(&mut self, signal: &Signal, r: (usize, usize), comp: usize) {
        self.poll();
        if self.range == Some((r, comp)) || self.job.is_some() || r.1 <= r.0 {
            return;
        }
        self.range = Some((r, comp));
        let s = signal.samples.clone();
        self.job = Some(sa_jobs::spawn("WF histogram", move |ctx| {
            let h = comp_histogram(&s, comp, r, ctx)?;
            ctx.check()?;
            Ok(Cum::new(h))
        }));
    }

    /// Start Count freqs with the two markers on component `comp` of samples `r`.
    pub fn start_count(&mut self, signal: &Signal, r: (usize, usize), comp: usize) {
        self.label.get_or_insert(egui::vec2(60.0, 30.0));
        let (Some(a), Some(b)) = (self.markers[0], self.markers[1]) else {
            self.result = Some(Err("put the two H markers on the extreme channels".into()));
            return;
        };
        let s = signal.samples.clone();
        self.cf_job = Some(sa_jobs::spawn("Count freqs", move |ctx| {
            let res = match &s {
                Samples::Real(v) => histogram::count_freqs_values(&v[r.0..r.1], a, b),
                _ => {
                    let x = cf_values(&s, comp, r);
                    ctx.check()?;
                    histogram::count_freqs_values(&x, a, b)
                }
            };
            Ok(res.map_err(|e| e.to_string()))
        }));
    }

    fn correct(&mut self, n: usize) {
        if let Some(Ok(c)) = &self.result {
            self.manual = Some(histogram::evaluate_grid(
                &c.peaks,
                c.markers.0,
                c.markers.1,
                n,
                c.tolerance,
            ));
        }
    }

    /// Draw the histogram (bars from the left edge), the grid and the H markers.
    pub fn draw(&self, p: &egui::Painter, m: YMap, color: Color32) {
        let rect = m.rect;
        match &self.hist {
            None => {
                p.text(
                    rect.left_bottom() + egui::vec2(20.0, -8.0),
                    egui::Align2::LEFT_BOTTOM,
                    "Sum: computing…",
                    egui::FontId::proportional(12.0),
                    Color32::GRAY,
                );
            }
            Some(c) => {
                let rows = rect.height().max(1.0) as usize;
                let counts: Vec<f64> = (0..rows)
                    .map(|r| {
                        let y = rect.top() + r as f32;
                        c.count(m.v(y + 1.0), m.v(y))
                    })
                    .collect();
                let mx = counts.iter().copied().fold(0.0, f64::max).max(1e-300);
                let x0 = rect.left() + 14.0;
                let bw = rect.width() - 20.0;
                for (r, &n) in counts.iter().enumerate() {
                    if n <= 0.0 {
                        continue;
                    }
                    let y = rect.top() + r as f32 + 0.5;
                    let len = (n / mx) as f32 * bw;
                    p.line_segment(
                        [egui::pos2(x0, y), egui::pos2(x0 + len, y)],
                        Stroke::new(1.0, color),
                    );
                }
            }
        }
        if let Some(g) = self.grid() {
            for v in g.lines() {
                let y = m.y(v);
                if rect.y_range().contains(y) {
                    p.line_segment(
                        [
                            egui::pos2(rect.left() + 14.0, y),
                            egui::pos2(rect.right(), y),
                        ],
                        Stroke::new(1.0, GRID.gamma_multiply(0.7)),
                    );
                }
            }
        }
        self.draw_markers(p, m);
    }

    /// The H markers as `(lower, upper)` when both are set.
    pub fn pair(&self) -> Option<(f64, f64)> {
        match self.markers {
            [Some(a), Some(b)] => Some((a.min(b), a.max(b))),
            _ => None,
        }
    }

    /// Value of the fixed (red) H marker.
    pub fn fixed_value(&self) -> Option<f64> {
        self.fixed.and_then(|i| self.markers[i])
    }

    /// Fix the H marker at value `v` (red, D-20), or free it (`None`). A value that is not
    /// one of the markers leaves no marker fixed (an older session, a stale Undo step).
    pub fn set_fixed_value(&mut self, v: Option<f64>) {
        self.fixed = v.and_then(|f| self.markers.iter().position(|m| *m == Some(f)));
    }

    /// Set the H markers to `p` (lower, upper; `None`: off). The fixed marker stays fixed
    /// when a marker keeps its value; a change clears the Count freqs result (it was fitted
    /// between the old markers).
    pub fn set_pair(&mut self, p: Option<(f64, f64)>) {
        self.set_markers(match p {
            Some((a, b)) => [Some(a.min(b)), Some(a.max(b))],
            None => [None, None],
        });
    }

    /// [`Self::set_pair`] with the raw marker values (Undo / Redo, sessions); non-finite
    /// values are dropped.
    pub fn set_markers(&mut self, m: [Option<f64>; 2]) {
        let m = m.map(|v| v.filter(|v| v.is_finite()));
        if m == self.markers {
            return;
        }
        let fv = self.fixed_value();
        self.fixed = fv.and_then(|f| m.iter().position(|v| *v == Some(f)));
        self.markers = m;
        self.manual = None;
        self.result = None;
    }

    /// Right click at `p`: on the ▶ triangle of an H marker (within [`TRI_W`] of the left
    /// edge) it fixes the marker, or frees the fixed one (D-20). `true` when it hit one.
    pub fn toggle_fixed_at(&mut self, m: YMap, p: Pos2) -> bool {
        if p.x > m.rect.left() + TRI_W {
            return false;
        }
        let Some(i) = self.near(m, p.y) else {
            return false;
        };
        self.fixed = if self.fixed == Some(i) { None } else { Some(i) };
        true
    }

    /// Draw only the H markers (phase-detector WF outside Sum, spec §4.3).
    pub fn draw_markers(&self, p: &egui::Painter, m: YMap) {
        let rect = m.rect;
        for (i, mk) in self.markers.iter().enumerate() {
            let Some(v) = *mk else { continue };
            let y = m.y(v);
            if !rect.y_range().contains(y) {
                continue;
            }
            let col = if self.fixed == Some(i) { FIXED } else { MARK };
            p.line_segment(
                [egui::pos2(rect.left(), y), egui::pos2(rect.right(), y)],
                Stroke::new(1.0, col),
            );
            p.add(egui::Shape::convex_polygon(
                vec![
                    egui::pos2(rect.left(), y - 6.0),
                    egui::pos2(rect.left() + 10.0, y),
                    egui::pos2(rect.left(), y + 6.0),
                ],
                col,
                Stroke::NONE,
            ));
        }
    }

    /// The H marker whose ▶ triangle is under the pointer at `p` for the cursor (U-14):
    /// `Some(true)` when it is the fixed one, which a drag does not move. Its line inside the
    /// plot is not a grab (U-13).
    pub fn hover_hit(&self, m: YMap, p: Pos2) -> Option<bool> {
        (p.x <= m.rect.left() + TRI_W)
            .then(|| self.near(m, p.y))
            .flatten()
            .map(|i| self.fixed == Some(i))
    }

    /// `true` while an H marker is being dragged.
    pub fn dragging(&self) -> bool {
        self.drag.is_some()
    }

    fn near(&self, m: YMap, y: f32) -> Option<usize> {
        (0..2)
            .filter_map(|i| self.markers[i].map(|v| (i, (m.y(v) - y).abs())))
            .filter(|(_, d)| *d <= 5.0)
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(i, _)| i)
    }

    /// Mouse handling of the H markers on the plot response `resp`. Returns `true` when the
    /// pointer action belongs to the H markers (the WF must not treat it as a V-marker drag).
    pub fn interact(&mut self, ui: &egui::Ui, resp: &egui::Response, m: YMap) -> bool {
        let pointer = resp.interact_pointer_pos().or(resp.hover_pos());
        let shift = ui.input(|i| i.modifiers.shift);
        let mut mine = false;
        if resp.secondary_clicked()
            && let Some(pp) = pointer
            && self.toggle_fixed_at(m, pp)
        {
            return true;
        }
        let new_pair = resp.drag_started_by(egui::PointerButton::Secondary)
            || (shift && resp.drag_started_by(egui::PointerButton::Primary));
        // The press position decides (egui reports the drag a few points later).
        if let Some(pp) = ui.input(|i| i.pointer.press_origin()).or(pointer)
            && (new_pair || resp.drag_started_by(egui::PointerButton::Primary))
        {
            let v = m.v(pp.y);
            // A marker is grabbed only by its ▶ triangle at the left edge (U-13, SA).
            let on_tri = pp.x <= m.rect.left() + TRI_W;
            match self.near(m, pp.y).filter(|_| on_tri) {
                Some(i) if !new_pair || self.fixed != Some(i) => {
                    if self.fixed != Some(i) {
                        self.drag = Some(i);
                    }
                    mine = true;
                }
                _ if new_pair => {
                    // A new pair: the fixed marker stays, the other follows the pointer.
                    match self.fixed {
                        Some(f) => self.drag = Some(1 - f),
                        None => {
                            self.markers = [Some(v), Some(v)];
                            self.drag = Some(1);
                        }
                    }
                    mine = true;
                }
                _ => {}
            }
        }
        if let (Some(i), Some(pp)) = (self.drag, pointer)
            && resp.dragged()
        {
            self.markers[i] = Some(m.v(pp.y));
            // Moved markers invalidate the grid (it was fitted between the old ones).
            self.manual = None;
            self.result = None;
            mine = true;
        }
        if resp.drag_stopped() && self.drag.take().is_some() {
            mine = true;
        }
        mine
    }

    /// Hz/pixel and frequency read-outs of the H markers for the Info overlay.
    pub fn info_lines(&self, m: YMap, hz: bool) -> Vec<String> {
        let mut out = Vec::new();
        if let [Some(a), Some(b)] = self.markers {
            let (lo, hi) = (a.min(b), a.max(b));
            let u = if hz { "" } else { " (units)" };
            out.push(format!("Fu = {}{u}", fmt_freq(hi, HZ_DEC)));
            out.push(format!("Fc = {}", fmt_freq(0.5 * (lo + hi), HZ_DEC)));
            out.push(format!("Fl = {}", fmt_freq(lo, HZ_DEC)));
            out.push(format!("dF = {}", fmt_freq(hi - lo, HZ_DEC)));
        }
        out.push(format!("Hz/pix = {:.4}", m.upp));
        out
    }

    /// Info lines of the H markers as levels (the ACF window, U-27): `A` the upper marker,
    /// `B` the lower one, `A-B`, and `B/A` — with `10·log10(B/A)` dB when both are positive
    /// (a normalized ACF is a power ratio: a component holding the fraction p of the power
    /// gives a peak of height p). As many decimals as resolve a pixel of `m` (at least 4);
    /// an upper level that rounds to 0 there gives no ratio (`B/A = -`), a lower one a ratio
    /// of 0 without dB. Empty without the pair.
    pub fn level_lines(&self, m: YMap) -> Vec<String> {
        let Some((b, a)) = self.pair() else {
            return Vec::new();
        };
        let d = (-m.upp.abs().log10()).ceil() + 1.0;
        let d = if d.is_nan() {
            4
        } else {
            d.clamp(4.0, 12.0) as usize
        };
        let mut out = vec![
            format!("A = {a:.d$}"),
            format!("B = {b:.d$}"),
            format!("A-B = {:.d$}", a - b),
        ];
        // A level that rounds to 0 at the shown decimals is not resolved (e.g. the ACF of a
        // silent signal, whose scale spans ±1e-18): no ratio by it, no dB of it.
        let unresolved = |v: f64| v.abs() < 0.5 * 10f64.powi(-(d as i32));
        let r = b / a;
        out.push(if !r.is_finite() || unresolved(a) {
            "B/A = -".to_string()
        } else if unresolved(b) {
            format!("B/A = {:.4}", 0.0)
        } else if a > 0.0 && b > 0.0 {
            format!("B/A = {r:.4} ({:.2} dB)", 10.0 * r.log10())
        } else {
            format!("B/A = {r:.4}")
        });
        out
    }

    /// The floating Count freqs label (help 6.2.5.0): left-drag moves it, right click
    /// removes it.
    pub fn label_ui(&mut self, ui: &mut egui::Ui, rect: Rect, hz: bool) -> Vec<HistAction> {
        let mut actions = Vec::new();
        let Some(off) = self.label else {
            return actions;
        };
        let busy = self.cf_job.is_some();
        let pos: Pos2 = rect.min + off;
        let area = egui::Area::new(egui::Id::unique(("cf_label", self.salt)))
            .order(egui::Order::Foreground)
            .movable(true)
            .sense(Sense::click_and_drag())
            .constrain_to(rect)
            .default_pos(pos)
            .show(ui.ctx(), |ui| {
                egui::Frame::new()
                    .fill(Color32::from_rgb(0, 110, 0))
                    .stroke(Stroke::new(1.0, Color32::BLACK))
                    .inner_margin(egui::Margin::symmetric(6, 3))
                    .show(ui, |ui| {
                        let txt =
                            |s: String| egui::RichText::new(s).color(Color32::YELLOW).strong();
                        if busy {
                            ui.label(txt("Count freqs…".into()));
                        }
                        match (&self.result, self.grid().cloned()) {
                            (Some(Err(e)), _) => {
                                ui.label(txt(format!("Count freqs: {e}")));
                            }
                            (_, Some(g)) => {
                                ui.label(txt(format!("Freq grid: {}", g.n)));
                                if hz {
                                    ui.label(txt(format!(
                                        "Delta: {}",
                                        fmt_hz(g.step, HZ_DEC_FINE)
                                    )));
                                } else {
                                    // SA: amplitude histogram; frequencies need the phase
                                    // detector's output.
                                    ui.label(txt(format!(
                                        "Delta: {:.4} (not Hz: not a phase-detector output)",
                                        g.step
                                    )));
                                }
                                if let Some(Ok(c)) = &self.result
                                    && self.manual.is_none()
                                {
                                    if let Some(s) = snapped_text(self.markers, c.markers) {
                                        ui.label(txt(s));
                                    }
                                    if let Some(shift) = c.split_fsk2_shift {
                                        ui.label(txt(split_fsk2_text(shift, hz)));
                                    }
                                    if c.weak_midlines >= 2 {
                                        ui.label(txt(format!(
                                            "weak lines between channels: N may be {}",
                                            2 * c.grid.n - 1
                                        )));
                                    }
                                    if !c.alternatives.is_empty() {
                                        ui.label(txt(format!(
                                            "ambiguous: N = {:?}",
                                            c.alternatives
                                        )));
                                    }
                                }
                                ui.horizontal(|ui| {
                                    if ui
                                        .small_button("−")
                                        .on_hover_text("Manual correction: N − 1 (D-23)")
                                        .clicked()
                                    {
                                        self.correct(g.n.saturating_sub(1).max(2));
                                    }
                                    if ui
                                        .small_button("+")
                                        .on_hover_text("Manual correction: N + 1 (D-23)")
                                        .clicked()
                                    {
                                        self.correct(g.n + 1);
                                    }
                                    if ui
                                        .small_button("CSV")
                                        .on_hover_text(
                                            "Export the grid (lines, occupied channels, peaks) \
                                             as CSV",
                                        )
                                        .clicked()
                                    {
                                        let peaks = match &self.result {
                                            Some(Ok(c)) => c.peaks.clone(),
                                            _ => Vec::new(),
                                        };
                                        crate::export::request_csv(
                                            ui.ctx(),
                                            "count_freqs",
                                            &sa_analysis::export::count_freqs_table(&g, &peaks, hz),
                                        );
                                    }
                                    if ui
                                        .small_button("Set n-Ary")
                                        .on_hover_text(
                                            "n-Ary (and Shift = Δf on a Hz scale) of the document",
                                        )
                                        .clicked()
                                    {
                                        actions.push(HistAction::SetGrid(
                                            g.n as u32,
                                            hz.then_some(g.step),
                                        ));
                                    }
                                });
                            }
                            _ => {}
                        }
                    });
            });
        if area.response.secondary_clicked() {
            self.label = None;
        }
        actions
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// D-32: the label reports markers that Count freqs moved onto the lines.
    #[test]
    fn snapped_markers_are_reported() {
        assert_eq!(snapped_text([None, Some(1.0)], (0.0, 1.0)), None);
        // Swapped markers, unchanged values: nothing to report.
        assert_eq!(
            snapped_text([Some(2300.0), Some(1700.0)], (1700.0, 2300.0)),
            None
        );
        assert_eq!(
            snapped_text([Some(1703.4), Some(2300.0)], (1700.12, 2300.001)).as_deref(),
            Some("markers snapped to the lines: 1700.12 / 2300.00")
        );
    }

    #[test]
    fn split_fsk2_warning() {
        assert!(
            split_fsk2_text(300.0, true)
                .starts_with("looks like FSK-2 with split tones (shift 300")
        );
        assert_eq!(
            split_fsk2_text(0.25, false),
            "looks like FSK-2 with split tones (shift 0.2500)"
        );
    }
}
