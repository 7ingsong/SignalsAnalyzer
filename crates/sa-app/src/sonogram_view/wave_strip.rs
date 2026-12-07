//! The Waveform strip under the sonogram (U-8): the signal's samples on the sonogram's time
//! axis (same span, scrolling and zoom), with the window's V markers.
//!
//! * **Drawing** — the real samples: min/max-decimated per pixel column through a
//!   [`Pyramid`] built in the background (as the WF window, W-1), the samples joined by lines
//!   when zoomed in, and past 4 points per sample the band-limited reconstruction
//!   ([`crate::plot_util::SincScratch`], U-9; the line passes through every sample). A real signal is drawn around zero; an I/Q one
//!   as its envelope `|I + jQ|` from the zero line at the bottom (the default — one clean
//!   trace that lines up with the bursts of the sonogram), or as I and Q (right-click menu).
//! * **Mouse** — left-drag sets a new V pair, or moves the marker under the pointer; the
//!   sonogram shows the same markers (one Undo step per drag, as every marker edit). A
//!   double-click turns the window's markers off / back on, as in the sonogram (U-2). Middle
//!   drag pans; a right click on a marker fixes / frees it (red, U-13, as in the sonogram).
//!   Pans here move the markers with the screen as the sonogram's (U-13). The wheel follows
//!   the rule of every plot ([`crate::plot_util::read_wheel`], U-10): scroll pans, pinch or
//!   Cmd/Ctrl + wheel zooms time around the pointer.
//! * **Height** — drag the strip's top edge (40…400 pt, default 100).

use std::sync::Arc;

use eframe::egui::{
    self, Color32, CursorIcon, FontId, Id, PointerButton, Pos2, Rect, Sense, Stroke, pos2, vec2,
};
use sa_core::{Samples, Selection};
use sa_jobs::{JobHandle, JobOutcome};

use super::{FIXED_COLOR, SonogramView, V_COLOR};
use crate::markers::{self, Drag, ScaleHit, Zone};
use crate::overview::{Overview, Trace};
use crate::plot_cursor::{PlotDrag, PlotHit};
use crate::plot_util::{Pyramid, SampleFn, SincPart, SincScratch, decimate, wants_sinc};

/// Default height of the strip (points).
pub const DEFAULT_H: f32 = 100.0;
/// Height limits when dragging the top edge.
pub const MIN_H: f32 = 40.0;
pub const MAX_H: f32 = 400.0;
/// Height of the resize handle at the top edge.
const GRIP_H: f32 = 5.0;
/// Headroom of the vertical scale over the record's largest sample (the sinc reconstruction
/// overshoots between samples).
const HEADROOM: f64 = 1.1;
/// Height kept free for the trace name at the top of an |I+jQ| strip.
const LABEL_H: f32 = 16.0;

const REAL_C: Color32 = Color32::from_rgb(80, 170, 255);
const I_C: Color32 = Color32::from_rgb(80, 170, 255);
const Q_C: Color32 = Color32::from_rgb(255, 160, 60);
const MAG_C: Color32 = Color32::from_rgb(60, 220, 90);

/// How an I/Q signal is drawn in the strip.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum IqTrace {
    /// The envelope `|I + jQ|` (default).
    #[default]
    Magnitude,
    /// I and Q over each other.
    IandQ,
}

/// Pyramids of the components (real: `[x]`; I/Q: `[I, Q, |z|]`) and peaks.
struct Built {
    pyrs: Vec<Pyramid>,
    /// Largest |value| of x, or of I and Q.
    peak: f64,
    /// Largest |z| (I/Q).
    peak_mag: f64,
}

enum Pyr {
    None,
    Building(JobHandle<Built>),
    Ready(Arc<Built>),
    Failed,
}

/// State of the strip of one sonogram window.
pub struct WaveStrip {
    samples: Samples,
    pyr: Pyr,
    /// Height (points).
    pub height: f32,
    /// Trace of an I/Q signal.
    pub iq: IqTrace,
    /// Dragging the top edge.
    resizing: bool,
    /// Marker drag / pan in the strip.
    drag: Option<Drag>,
    sinc: SincScratch,
    /// Points of each trace (reused between frames).
    bufs: Vec<Vec<[f64; 2]>>,
    /// The strip rectangle of the last frame (tests).
    pub(crate) last_rect: Rect,
}

impl WaveStrip {
    pub fn new(samples: Samples) -> WaveStrip {
        WaveStrip {
            samples,
            pyr: Pyr::None,
            height: DEFAULT_H,
            iq: IqTrace::default(),
            resizing: false,
            drag: None,
            sinc: SincScratch::default(),
            bufs: Vec::new(),
            last_rect: Rect::NOTHING,
        }
    }

    fn complex(&self) -> bool {
        matches!(self.samples, Samples::Complex(_))
    }

    /// A V marker is being dragged in the strip (not a pan).
    pub(super) fn dragging_marker(&self) -> bool {
        matches!(self.drag, Some(d) if d != Drag::Pan)
    }

    /// Start the background pyramid on first use; take it when done.
    fn poll(&mut self, ctx: &egui::Context) {
        if matches!(self.pyr, Pyr::None) {
            let s = self.samples.clone();
            self.pyr = Pyr::Building(sa_jobs::spawn("waveform strip", move |jc| {
                let len = s.len();
                let mut pyrs = Vec::new();
                for c in 0..components(&s) {
                    jc.check()?;
                    pyrs.push(Pyramid::build(len, |i| comp(&s, c, i)));
                }
                let peak_of = |c: usize| {
                    pyrs.get(c)
                        .and_then(|p| p.range(0, len, &|i| comp(&s, c, i)))
                        .map_or(0.0, |(lo, hi)| f64::from(lo.abs().max(hi.abs())))
                };
                let peak = peak_of(0).max(if pyrs.len() > 1 { peak_of(1) } else { 0.0 });
                let peak_mag = if pyrs.len() > 2 { peak_of(2) } else { peak };
                Ok(Built {
                    pyrs,
                    peak,
                    peak_mag,
                })
            }));
        }
        if let Pyr::Building(h) = &mut self.pyr {
            match h.take_result() {
                Some(JobOutcome::Done(b)) => self.pyr = Pyr::Ready(Arc::new(b)),
                Some(_) => self.pyr = Pyr::Failed,
                None => ctx.request_repaint_after(std::time::Duration::from_millis(50)),
            }
        }
    }

    /// `true` once the strip draws from its pyramid (screenshot mode waits for it).
    pub fn is_ready(&self) -> bool {
        matches!(self.pyr, Pyr::Ready(_) | Pyr::Failed) || self.samples.is_empty()
    }
}

/// Components with a pyramid: real 1, I/Q 3 (I, Q, |z|).
fn components(s: &Samples) -> usize {
    match s {
        Samples::Real(_) => 1,
        Samples::Complex(_) => 3,
    }
}

/// Sample `i` of component `c` (real: the value; I/Q: 0 = I, 1 = Q, 2 = |z|).
fn comp(s: &Samples, c: usize, i: usize) -> f32 {
    match s {
        Samples::Real(v) => v[i],
        Samples::Complex(v) => match c {
            0 => v[i].re,
            1 => v[i].im,
            _ => v[i].norm(),
        },
    }
}

/// Min/max zig-zag of the overview trace `tr` (buckets evenly over `len` samples) over the
/// sample range `(s0, s1)` in `px` columns, into `out` (sample position, value).
fn overview_points(
    tr: &Trace,
    len: usize,
    (s0, s1): (f64, f64),
    px: usize,
    out: &mut Vec<[f64; 2]>,
) {
    let n = tr.mins.len().min(tr.maxs.len());
    if n == 0 || len == 0 || s0.is_nan() || s1.is_nan() || s1 <= s0 {
        return;
    }
    let per = len as f64 / n as f64;
    let spp = (s1 - s0) / px as f64;
    for k in 0..px {
        let a = s0 + k as f64 * spp;
        let b = a + spp;
        if b <= 0.0 || a >= len as f64 {
            continue;
        }
        let b0 = ((a.max(0.0) / per).floor() as usize).min(n - 1);
        let b1 = ((b / per).ceil() as usize).clamp(b0 + 1, n);
        let lo = tr.mins[b0..b1]
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let hi = tr.maxs[b0..b1]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let x = a + 0.5 * spp;
        if k % 2 == 0 {
            out.extend([[x, lo], [x, hi]]);
        } else {
            out.extend([[x, hi], [x, lo]]);
        }
    }
}

impl SonogramView {
    /// The strip's rectangle under the time scale: the plot's X range, `height` tall.
    pub(super) fn wave_strip_rect(&mut self, ui: &mut egui::Ui, plot: Rect, width: f32) -> Rect {
        ui.add_space(2.0);
        let (r, _) = ui.allocate_exact_size(vec2(width, self.wave.height), Sense::hover());
        Rect::from_min_max(pos2(plot.left(), r.top()), pos2(plot.right(), r.bottom()))
    }

    /// Input and drawing of the Waveform strip in `rect` (U-8).
    /// `ov`: the document's overview, drawn while the pyramid is being built and the view is
    /// zoomed out to at least one overview bucket per pixel (right after opening).
    pub(super) fn waveform_strip(
        &mut self,
        ui: &mut egui::Ui,
        rect: Rect,
        sel: &mut Selection,
        ov: &Overview,
    ) {
        self.wave.poll(ui.ctx());
        self.wave.last_rect = rect;
        let id = Id::unique(("wave_strip", self.model_id));
        // Height: drag the top edge.
        let grip = Rect::from_min_max(rect.left_top(), pos2(rect.right(), rect.top() + GRIP_H));
        let gresp = ui.interact(grip, id.with("grip"), Sense::drag());
        if gresp.hovered() || gresp.dragged() {
            ui.ctx().set_cursor_icon(CursorIcon::ResizeVertical);
        }
        if gresp.drag_started() {
            self.wave.resizing = true;
        }
        if self.wave.resizing && gresp.dragged() {
            let dy = ui.input(|i| i.pointer.delta().y);
            self.wave.height = (self.wave.height - dy).clamp(MIN_H, MAX_H);
        }
        if gresp.drag_stopped() {
            self.wave.resizing = false;
        }
        let area = Rect::from_min_max(pos2(rect.left(), grip.bottom()), rect.right_bottom());
        let resp = ui.interact(area, id.with("plot"), Sense::click_and_drag());
        let on_marker = self.strip_input(ui, rect, &resp, sel);
        self.follow_markers(ui.ctx(), sel);
        self.paint_strip(ui, rect, sel, resp.hover_pos(), ov);
        let complex = self.wave.complex();
        if on_marker {
            // The right click fixed / freed a marker: no menu (U-13).
            return;
        }
        resp.context_menu(|ui| {
            if complex {
                ui.radio_value(&mut self.wave.iq, IqTrace::Magnitude, "|I+jQ| (envelope)");
                ui.radio_value(&mut self.wave.iq, IqTrace::IandQ, "I and Q");
                ui.separator();
            }
            if ui.button("Hide the Waveform strip").clicked() {
                self.show_waveform = false;
                ui.close();
            }
        });
    }

    /// Mouse input of the strip; returns `true` if a right click fixed / freed a marker.
    fn strip_input(
        &mut self,
        ui: &mut egui::Ui,
        rect: Rect,
        resp: &egui::Response,
        sel: &mut Selection,
    ) -> bool {
        // Wheel / trackpad (U-10): scroll pans time, pinch or Cmd/Ctrl + wheel zooms time
        // around the pointer — the sonogram's view, so both move together.
        if let Some(p) = resp.hover_pos() {
            let w = crate::plot_util::read_wheel(ui, true);
            if w.zoom_x != 1.0 {
                let t = self.x_to_t(rect, p.x.clamp(rect.left(), rect.right()));
                self.view.zoom_time(w.zoom_x, t);
            }
            if w.pan != 0.0 {
                let dt = -f64::from(w.pan / rect.width().max(1.0)) * self.view.span_t();
                self.pan_by(dt);
            }
        }
        // Right click on a marker: fixed / freed (U-13).
        let on_marker = resp.secondary_clicked()
            && resp
                .interact_pointer_pos()
                .is_some_and(|p| self.toggle_fixed_at(ui.ctx(), rect, sel, p.x, false));
        let press = ui.input(|i| i.pointer.press_origin());
        let lines_v = sel.time.map(|(s, e)| {
            (
                self.t_to_x(rect, s as f64 / self.sr()),
                self.t_to_x(rect, e as f64 / self.sr()),
            )
        });
        if resp.drag_started_by(PointerButton::Middle) {
            self.wave.drag = Some(Drag::Pan);
        } else if resp.drag_started_by(PointerButton::Primary)
            && let Some(p) = press.or_else(|| resp.interact_pointer_pos())
        {
            // On a marker: it moves alone; elsewhere (also between them): a new pair.
            let hit = match markers::scale_hit(lines_v, p.x, markers::PICK_PX) {
                ScaleHit::Between => ScaleHit::Outside,
                h => h,
            };
            let s = self.t_to_sample(self.x_to_t(rect, p.x));
            // A fixed marker (U-13) stays: the other one follows the pointer.
            self.wave.drag = Some(match self.fixed_v {
                Some((f, _)) => Drag::V(f),
                None => markers::begin_scale(
                    sel,
                    Zone::TimeAxis,
                    hit,
                    s,
                    0.0,
                    self.info.len,
                    self.view.full_freq(),
                ),
            });
            // New markers: a double-click no longer brings back the old ones.
            self.stash = None;
        }
        if let (Some(d), Some(p), true) = (
            self.wave.drag,
            ui.input(|i| i.pointer.interact_pos()),
            resp.dragged(),
        ) {
            match d {
                Drag::Pan => {
                    let dx = ui.input(|i| i.pointer.delta().x);
                    let dt = -f64::from(dx / rect.width().max(1.0)) * self.view.span_t();
                    self.pan_by(dt);
                }
                _ => {
                    let s = self.t_to_sample(self.x_to_t(rect, p.x));
                    *sel = markers::update_moved(d, *sel, s, 0.0, None);
                }
            }
        }
        if resp.drag_stopped() {
            self.wave.drag = None;
        }
        // Cursor (U-14, `plot_cursor`): resize over a marker, NotAllowed on the fixed (red)
        // one, crosshair elsewhere (a drag sets a new pair, also between the markers).
        let fixed_x = self
            .fixed_v
            .map(|f| self.t_to_x(rect, f.0 as f64 / self.sr()));
        let hit = resp.hover_pos().map(|p| {
            if fixed_x.is_some_and(|fx| (fx - p.x).abs() <= markers::PICK_PX) {
                return PlotHit::Locked;
            }
            match markers::scale_hit(lines_v, p.x, markers::PICK_PX) {
                ScaleHit::Outside | ScaleHit::Between => PlotHit::Select,
                _ => PlotHit::VMarker,
            }
        });
        let drag = self.wave.drag.filter(|_| resp.dragged()).map(|d| match d {
            Drag::Pan => PlotDrag::Pan,
            _ => PlotDrag::VMarker,
        });
        crate::plot_cursor::apply(ui.ctx(), hit, drag);
        // Double-click: this window's markers off, again: back on (U-2, as the sonogram).
        if resp.double_clicked() {
            markers::toggle(sel, &mut self.stash);
        }
        on_marker
    }

    fn paint_strip(
        &mut self,
        ui: &egui::Ui,
        rect: Rect,
        sel: &Selection,
        hover: Option<Pos2>,
        ov: &Overview,
    ) {
        let painter = ui.painter_at(rect);
        // Dark in both themes on purpose: the strip belongs to the sonogram (always dark, as
        // in SA) and the WF plot is black too; the trace colours are chosen for it.
        painter.rect_filled(rect, 0.0, Color32::from_gray(16));
        let len = self.wave.samples.len();
        let sr = self.sr();
        let r = self.view.r;
        let span = (r.t1 - r.t0).max(1e-300);
        let w = rect.width().max(1.0);
        let x_of = |i: f64| rect.left() + ((i / sr - r.t0) / span) as f32 * w;
        let (s0, s1) = (r.t0 * sr, r.t1 * sr);
        let px = w as usize;
        let built = match &self.wave.pyr {
            Pyr::Ready(b) => Some(Arc::clone(b)),
            _ => None,
        };
        let complex = self.wave.complex();
        let mag = complex && self.wave.iq == IqTrace::Magnitude;
        // Traces: (component, colour).
        let traces: &[(usize, Color32)] = if !complex {
            &[(0, REAL_C)]
        } else if mag {
            &[(2, MAG_C)]
        } else {
            &[(0, I_C), (1, Q_C)]
        };
        let sinc = wants_sinc(s1 - s0, f64::from(w));
        let mut bufs = std::mem::take(&mut self.wave.bufs);
        bufs.resize_with(traces.len(), Vec::new);
        for b in &mut bufs {
            b.clear();
        }
        if sinc && len > 0 {
            // U-9: the band-limited reconstruction, once for I and Q (|z| from the
            // reconstructed I and Q); every sample is a vertex of the line.
            let s = &self.wave.samples;
            let (re, im) = (|i| comp(s, 0, i), |i| comp(s, 1, i));
            let q: Option<SampleFn<'_>> = complex.then_some(&im);
            self.wave.sinc.eval(
                len,
                &re,
                q,
                (s0, s1),
                (0.0, len as f64),
                f64::from(w) / (s1 - s0),
            );
        }
        if len > 0 {
            for (&(c, _), buf) in traces.iter().zip(&mut bufs) {
                let s = &self.wave.samples;
                let raw = |i: usize| comp(s, c, i);
                if sinc {
                    buf.extend_from_slice(self.wave.sinc.points(match c {
                        0 => SincPart::I,
                        1 => SincPart::Q,
                        _ => SincPart::Mag,
                    }));
                } else if built.is_none()
                    && let Some(tr) = ov.traces.get(c)
                    && (s1 - s0) / px.max(1) as f64 >= len as f64 / tr.mins.len().max(1) as f64
                {
                    overview_points(tr, len, (s0, s1), px.max(16), buf);
                } else {
                    *buf = decimate(
                        len,
                        0.0,
                        1.0,
                        (s0, s1),
                        px,
                        &raw,
                        built.as_ref().and_then(|b| b.pyrs.get(c)),
                        &|y| y,
                    );
                }
            }
        }
        // Vertical scale: the whole signal's peak once the pyramid is ready, else the
        // visible one.
        let peak = match &built {
            Some(b) if mag => b.peak_mag,
            Some(b) => b.peak,
            None => bufs
                .iter()
                .flat_map(|p| p.iter())
                .fold(0.0f64, |a, p| a.max(p[1].abs())),
        }
        .max(1e-12);
        // 10 % headroom above the largest sample: the band-limited reconstruction (U-9) can
        // overshoot it between the samples. |I+jQ| leaves the label's line free at the top.
        let peak = peak * HEADROOM;
        let (zero, scale) = if mag {
            (
                rect.bottom() - 3.0,
                f64::from(rect.height() - 3.0 - LABEL_H).max(1.0) / peak,
            )
        } else {
            (
                rect.center().y,
                f64::from(rect.height() * 0.45).max(1.0) / peak,
            )
        };
        let y_of = |v: f64| zero - (v * scale) as f32;
        painter.line_segment(
            [pos2(rect.left(), zero), pos2(rect.right(), zero)],
            Stroke::new(1.0, Color32::from_gray(60)),
        );
        // The V fragment (as in the sonogram).
        if let Some((a, b)) = sel.time {
            let (xa, xb) = (x_of(a as f64), x_of(b as f64));
            painter.rect_filled(
                Rect::from_x_y_ranges(xa.min(xb)..=xa.max(xb), rect.y_range()),
                0.0,
                Color32::from_white_alpha(18),
            );
        }
        for (pts, &(_, col)) in bufs.iter().zip(traces) {
            let line: Vec<Pos2> = pts
                .iter()
                .map(|p| {
                    pos2(
                        x_of(p[0]),
                        y_of(p[1]).clamp(rect.top() - 2.0, rect.bottom() + 2.0),
                    )
                })
                .collect();
            if line.len() > 1 {
                painter.add(egui::Shape::line(line, Stroke::new(1.0, col)));
            }
        }
        self.wave.bufs = bufs;
        if let Some((a, b)) = sel.time {
            for m in [a, b] {
                let x = x_of(m as f64);
                // A fixed marker (U-13) is red, as in the sonogram.
                let c = if self.fixed_v.is_some_and(|f| f.0 == m) {
                    FIXED_COLOR
                } else {
                    V_COLOR
                };
                painter.line_segment(
                    [pos2(x, rect.top()), pos2(x, rect.bottom())],
                    Stroke::new(1.0, c),
                );
            }
        }
        // Top edge (the resize handle) and the trace name.
        painter.line_segment(
            [rect.left_top(), rect.right_top()],
            Stroke::new(1.0, Color32::from_gray(90)),
        );
        let label = match (complex, mag) {
            (false, _) => "Waveform",
            (true, true) => "|I+jQ|",
            (true, false) => "I  Q",
        };
        // On a dark backing, so it stays readable where a trace runs under it.
        let galley = painter.layout_no_wrap(
            label.into(),
            FontId::proportional(11.0),
            Color32::from_gray(190),
        );
        let at = pos2(rect.left() + 4.0, rect.top() + 3.0);
        painter.rect_filled(
            Rect::from_min_size(at - vec2(2.0, 1.0), galley.size() + vec2(4.0, 2.0)),
            2.0,
            Color32::from_black_alpha(170),
        );
        painter.galley(at, galley, Color32::from_gray(190));
        // Cursor read-out in the sonogram's corner: time and value under the pointer.
        if let Some(p) = hover
            && len > 0
        {
            let t = self.x_to_t(rect, p.x);
            let i = (t * sr).round();
            if i >= 0.0 && (i as usize) < len {
                let s = &self.wave.samples;
                let i = i as usize;
                let v = match (complex, mag) {
                    (false, _) => format!("{:.6}", comp(s, 0, i)),
                    (true, true) => format!("|z| {:.6}", comp(s, 2, i)),
                    (true, false) => format!("I {:.6}  Q {:.6}", comp(s, 0, i), comp(s, 1, i)),
                };
                self.readout = Some(format!(
                    "t {}   sample {i}   {v}",
                    sa_core::format::format_mmss(t)
                ));
            }
        }
    }
}
