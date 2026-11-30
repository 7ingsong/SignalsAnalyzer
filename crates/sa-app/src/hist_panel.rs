//! WF "Sum" mode: vertical histogram of the sample values (W-8) with two H markers and
//! **Count freqs** (D-20…D-23).
//!
//! * The histogram (2²⁰ bins over the value range of the V fragment, or the whole signal) is
//!   built in a background job; the panel draws it from cumulative counts, one bar per pixel
//!   row, so zooming is free. Green when the values are in Hz (phase-detector output), light
//!   blue otherwise (SA's colour cue).
//! * H markers: left-drag moves the nearest marker (two new markers when there are none);
//!   right-click on a marker's triangle fixes it (green → red) — only one marker can be fixed,
//!   a fixed marker does not move (D-20).
//! * Vertical zoom 0.5…0.01 Hz/pixel (value units/pixel without a Hz scale) and a slider to
//!   pan, so both extreme channels fit (D-21). Wheel pans, Cmd/Ctrl + wheel zooms.
//! * Count freqs runs in a job on the raw values; the fitted grid is drawn over the
//!   histogram, and N can be corrected by hand (−/+) with the fit quality re-evaluated (D-23).

use std::sync::Arc;

use eframe::egui::{self, Color32, RichText, Sense, Stroke};
use sa_analysis::fsk::histogram::{self, CountFreqs, GridFit, Histogram};
use sa_core::{Samples, Selection, Signal};
use sa_jobs::{JobHandle, JobOutcome};

const BINS: usize = 1 << 20;
const GREEN: Color32 = Color32::from_rgb(70, 200, 90);
const BLUE: Color32 = Color32::from_rgb(120, 200, 255);
const MARK: Color32 = Color32::from_rgb(60, 230, 60);
const FIXED: Color32 = Color32::from_rgb(240, 60, 60);
const GRID: Color32 = Color32::from_rgb(250, 210, 60);

/// Histogram with cumulative counts.
struct Cum {
    h: Histogram,
    cum: Vec<f64>,
    /// 0.5 % / 99.5 % quantiles (initial view).
    q: (f64, f64),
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
        let total = acc.max(1e-300);
        let quant = |f: f64| {
            let k = cum.partition_point(|&c| c < f * total);
            h.lo + k as f64 * h.bin_width()
        };
        let q = (quant(0.005), quant(0.995));
        Cum { h, cum, q }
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

/// Actions of the panel for the app.
#[derive(Debug, Clone, PartialEq)]
pub enum HistAction {
    /// Set n-Ary (grid size) and shift (Δf, Hz scale only) of the document.
    SetGrid(u32, Option<f64>),
}

/// State of the histogram panel of a WF window.
pub struct HistPanel {
    salt: u64,
    job: Option<JobHandle<Histogram>>,
    hist: Option<Arc<Cum>>,
    /// Range of the histogram's samples.
    range: Option<(usize, usize)>,
    /// View: value at the panel centre and value units per pixel.
    centre: f64,
    upp: f64,
    view_set: bool,
    /// The two H markers (value units).
    pub markers: [Option<f64>; 2],
    /// Index of the fixed marker.
    fixed: Option<usize>,
    drag: Option<usize>,
    cf_job: Option<JobHandle<Result<CountFreqs, String>>>,
    result: Option<Result<CountFreqs, String>>,
    /// Manually corrected grid (D-23).
    manual: Option<GridFit>,
}

impl std::fmt::Debug for HistPanel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HistPanel")
            .field("salt", &self.salt)
            .finish_non_exhaustive()
    }
}

fn real_values(s: &Samples, (a, b): (usize, usize)) -> Vec<f32> {
    match s {
        Samples::Real(v) => v[a..b].to_vec(),
        Samples::Complex(v) => v[a..b].iter().map(|c| c.re).collect(),
    }
}

impl HistPanel {
    /// New panel.
    pub fn new(salt: u64) -> HistPanel {
        HistPanel {
            salt,
            job: None,
            hist: None,
            range: None,
            centre: 0.0,
            upp: 1.0,
            view_set: false,
            markers: [None, None],
            fixed: None,
            drag: None,
            cf_job: None,
            result: None,
            manual: None,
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
            if let JobOutcome::Done(h) = o {
                self.hist = Some(Arc::new(Cum::new(h)));
                self.view_set = false;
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

    fn ensure(&mut self, signal: &Signal, sel: &Selection) {
        let len = signal.info.len;
        let r = sel.time_clamped(len).unwrap_or((0, len));
        if self.range == Some(r) {
            return;
        }
        self.range = Some(r);
        // A new fragment: the old Count freqs result does not apply any more.
        self.result = None;
        self.manual = None;
        let s = signal.samples.clone();
        self.job = Some(sa_jobs::spawn("WF histogram", move |ctx| {
            let x = real_values(&s, r);
            ctx.check()?;
            Ok(histogram::value_histogram(&x, None, BINS))
        }));
    }

    /// Start Count freqs with the two markers on the V fragment (or the whole signal).
    pub fn start_count(&mut self, signal: &Signal, sel: &Selection) {
        let (Some(a), Some(b)) = (self.markers[0], self.markers[1]) else {
            self.result = Some(Err("put the two H markers on the extreme channels".into()));
            return;
        };
        let len = signal.info.len;
        let r = sel.time_clamped(len).unwrap_or((0, len));
        let s = signal.samples.clone();
        self.cf_job = Some(sa_jobs::spawn("Count freqs", move |ctx| {
            let x = real_values(&s, r);
            ctx.check()?;
            Ok(histogram::count_freqs_values(&x, a, b).map_err(|e| e.to_string()))
        }));
    }

    /// Draw the panel (width `w`, height `h`). `hz`: the values are in Hz.
    pub fn ui(
        &mut self,
        ui: &mut egui::Ui,
        signal: &Signal,
        sel: &Selection,
        hz: bool,
        h: f32,
    ) -> Vec<HistAction> {
        self.poll();
        self.ensure(signal, sel);
        let mut actions = Vec::new();
        let unit = if hz { " Hz" } else { "" };
        ui.vertical(|ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new("Sum")
                        .strong()
                        .color(if hz { GREEN } else { BLUE }),
                )
                .on_hover_text(if hz {
                    "Histogram of the values; the scale is in Hz (phase-detector output)"
                } else {
                    "Histogram of the values; no Hz scale (loaded from a file): Count freqs \
                         gives the grid size only"
                });
                let (lo_upp, hi_upp) = if hz {
                    (0.01, 0.5)
                } else {
                    let span = self
                        .hist
                        .as_ref()
                        .map_or(1.0, |c| (c.q.1 - c.q.0).abs().max(1e-12));
                    (span / 1e5, span / 50.0)
                };
                ui.label(if hz { "Hz/px" } else { "units/px" });
                let u = self.upp;
                ui.add(
                    egui::DragValue::new(&mut self.upp)
                        .range(lo_upp.min(u)..=hi_upp.max(u))
                        .speed(u * 0.02)
                        .max_decimals(5),
                )
                .on_hover_text("Vertical zoom (D-21): 0.5…0.01 Hz per pixel");
                if ui.small_button("Fit").clicked() {
                    self.view_set = false;
                }
                if ui
                    .small_button("Markers")
                    .on_hover_text("Fit the view to the two markers")
                    .clicked()
                    && let (Some(a), Some(b)) = (self.markers[0], self.markers[1])
                {
                    self.centre = 0.5 * (a + b);
                    self.upp = ((b - a).abs() * 1.15 / f64::from(h.max(50.0))).max(1e-12);
                }
            });
            ui.horizontal(|ui| {
                let busy = self.cf_job.is_some();
                if ui
                    .add_enabled(!busy, egui::Button::new("Count freqs"))
                    .on_hover_text(
                        "Grid size N (4…400) from the lines between the two markers on the \
                         extreme channels; works with 20–30 % of the channels present",
                    )
                    .clicked()
                {
                    self.start_count(signal, sel);
                }
                if busy {
                    ui.spinner();
                }
                if let Some(g) = self.grid().cloned() {
                    if ui
                        .small_button("−")
                        .on_hover_text("Manual correction: N − 1")
                        .clicked()
                    {
                        self.correct(g.n.saturating_sub(1).max(2));
                    }
                    if ui
                        .small_button("+")
                        .on_hover_text("Manual correction: N + 1")
                        .clicked()
                    {
                        self.correct(g.n + 1);
                    }
                    if ui
                        .small_button("Set n-Ary")
                        .on_hover_text("n-Ary (and Shift = Δf on a Hz scale) into the Params bar")
                        .clicked()
                    {
                        actions.push(HistAction::SetGrid(g.n as u32, hz.then_some(g.step)));
                    }
                }
            });
            match (&self.result, self.grid()) {
                (Some(Err(e)), _) => {
                    ui.label(RichText::new(e).color(Color32::from_rgb(255, 120, 90)));
                }
                (_, Some(g)) => {
                    let mut t = format!("N = {}", g.n);
                    if hz {
                        t.push_str(&format!(", Δf = {:.4} Hz", g.step));
                    }
                    ui.label(RichText::new(t).strong());
                    if let Some(Ok(c)) = &self.result
                        && c.weak_midlines >= 2
                        && self.manual.is_none()
                    {
                        ui.label(
                            RichText::new(format!(
                                "Weak lines between channels: N may be {} (use +)",
                                2 * c.grid.n - 1
                            ))
                            .color(Color32::from_rgb(255, 160, 60)),
                        );
                    }
                    if let Some(Ok(c)) = &self.result
                        && !c.alternatives.is_empty()
                        && self.manual.is_none()
                    {
                        ui.label(
                            RichText::new(format!(
                                "Ambiguous: N = {:?} fit about as well (more lines / data needed)",
                                c.alternatives
                            ))
                            .color(Color32::from_rgb(255, 160, 60)),
                        );
                    }
                    ui.label(
                        RichText::new(format!(
                            "{} channels on the grid, fit RMS {:.3} steps, mass {:.0} %{}",
                            g.channels.len(),
                            g.rms_residual,
                            100.0 * g.mass_fit,
                            if self.manual.is_some() {
                                " (manual)"
                            } else {
                                ""
                            }
                        ))
                        .weak(),
                    );
                }
                _ => {
                    ui.label(RichText::new("Drag the H markers onto the extreme channels").weak());
                }
            }
            for (i, m) in self.markers.iter().enumerate() {
                if let Some(v) = m {
                    ui.label(
                        RichText::new(format!(
                            "H{}: {v:.4}{unit}{}",
                            i + 1,
                            if self.fixed == Some(i) {
                                " (fixed)"
                            } else {
                                ""
                            }
                        ))
                        .monospace()
                        .size(11.0),
                    );
                }
            }
            let avail = ui.available_height().min(h).max(120.0);
            ui.horizontal(|ui| {
                self.plot(ui, hz, avail - 4.0);
                // Pan slider (D-21).
                if let Some(c) = &self.hist {
                    let (lo, hi) = (c.h.lo, c.h.hi);
                    ui.add_sized(
                        [18.0, avail - 4.0],
                        egui::Slider::new(&mut self.centre, lo..=hi)
                            .vertical()
                            .show_value(false),
                    );
                }
            });
        });
        actions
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

    fn plot(&mut self, ui: &mut egui::Ui, hz: bool, h: f32) {
        let w = (ui.available_width() - 24.0).max(120.0);
        let (rect, resp) = ui.allocate_exact_size(egui::vec2(w, h), Sense::click_and_drag());
        let p = ui.painter_at(rect);
        p.rect_filled(rect, 2.0, Color32::from_gray(18));
        let Some(c) = self.hist.clone() else {
            p.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                "computing histogram…",
                egui::FontId::proportional(13.0),
                Color32::GRAY,
            );
            return;
        };
        if !self.view_set {
            self.centre = 0.5 * (c.q.0 + c.q.1);
            self.upp = ((c.q.1 - c.q.0).abs() * 1.1 / f64::from(h)).max(1e-12);
            self.view_set = true;
        }
        let rows = h.max(1.0) as usize;
        let (c0, u0) = (self.centre, self.upp);
        let v_of = move |y: f32| c0 + f64::from(rect.center().y - y) * u0;
        let y_of = move |v: f64| rect.center().y - ((v - c0) / u0) as f32;
        let counts: Vec<f64> = (0..rows)
            .map(|r| {
                let y = rect.top() + r as f32;
                c.count(v_of(y + 1.0), v_of(y))
            })
            .collect();
        let mx = counts.iter().copied().fold(0.0, f64::max).max(1e-300);
        let col = if hz { GREEN } else { BLUE };
        let x0 = rect.left() + 14.0;
        let bw = rect.width() - 16.0;
        for (r, &n) in counts.iter().enumerate() {
            if n <= 0.0 {
                continue;
            }
            let y = rect.top() + r as f32;
            let len = (n / mx).sqrt() as f32 * bw;
            p.line_segment(
                [egui::pos2(x0, y + 0.5), egui::pos2(x0 + len, y + 0.5)],
                Stroke::new(1.0, col),
            );
        }
        // Axis labels.
        for k in 0..=4 {
            let y = rect.top() + rect.height() * k as f32 / 4.0;
            p.text(
                egui::pos2(
                    rect.right() - 2.0,
                    y.clamp(rect.top() + 6.0, rect.bottom() - 6.0),
                ),
                egui::Align2::RIGHT_CENTER,
                format!("{:.2}", v_of(y)),
                egui::FontId::monospace(10.0),
                Color32::from_gray(150),
            );
        }
        // Fitted grid (D-23).
        if let Some(g) = self.grid() {
            for v in g.lines() {
                let y = y_of(v);
                if rect.y_range().contains(y) {
                    p.line_segment(
                        [egui::pos2(x0, y), egui::pos2(rect.right() - 40.0, y)],
                        Stroke::new(1.0, GRID.gamma_multiply(0.6)),
                    );
                }
            }
        }
        // Markers with triangles.
        for (i, m) in self.markers.iter().enumerate() {
            let Some(v) = *m else { continue };
            let y = y_of(v);
            if !rect.y_range().contains(y) {
                continue;
            }
            let colr = if self.fixed == Some(i) { FIXED } else { MARK };
            p.line_segment(
                [egui::pos2(x0, y), egui::pos2(rect.right(), y)],
                Stroke::new(1.2, colr),
            );
            p.add(egui::Shape::convex_polygon(
                vec![
                    egui::pos2(rect.left() + 1.0, y - 6.0),
                    egui::pos2(rect.left() + 12.0, y),
                    egui::pos2(rect.left() + 1.0, y + 6.0),
                ],
                colr,
                Stroke::NONE,
            ));
        }
        // Interaction.
        if resp.hovered() {
            let (scroll, zoom_mod) = ui.input(|i| (i.smooth_scroll_delta.y, i.modifiers.command));
            if scroll != 0.0 {
                if zoom_mod {
                    self.upp *= (-(scroll as f64) / 200.0).exp();
                } else {
                    self.centre += f64::from(scroll) * self.upp;
                }
            }
        }
        let pointer = resp.interact_pointer_pos().or(resp.hover_pos());
        let near = |m: &[Option<f64>; 2], y: f32| -> Option<usize> {
            (0..2)
                .filter_map(|i| m[i].map(|v| (i, (y_of(v) - y).abs())))
                .filter(|(_, d)| *d <= 6.0)
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(i, _)| i)
        };
        if resp.secondary_clicked()
            && let Some(pp) = pointer
            && pp.x <= rect.left() + 16.0
            && let Some(i) = near(&self.markers, pp.y)
        {
            self.fixed = if self.fixed == Some(i) { None } else { Some(i) };
        }
        if resp.drag_started_by(egui::PointerButton::Primary)
            && let Some(pp) = pointer
        {
            let v = v_of(pp.y);
            self.drag = match near(&self.markers, pp.y) {
                Some(i) if self.fixed != Some(i) => Some(i),
                Some(_) => None,
                None => match self.markers {
                    [None, _] => {
                        self.markers[0] = Some(v);
                        Some(1)
                    }
                    [Some(_), None] => Some(1),
                    [Some(a), Some(b)] => {
                        let i = if (a - v).abs() <= (b - v).abs() { 0 } else { 1 };
                        if self.fixed == Some(i) {
                            Some(1 - i)
                        } else {
                            Some(i)
                        }
                    }
                },
            };
        }
        if resp.dragged_by(egui::PointerButton::Primary)
            && let (Some(i), Some(pp)) = (self.drag, pointer)
        {
            self.markers[i] = Some(v_of(pp.y));
            // Moved markers invalidate the grid (it was fitted between the old ones).
            self.manual = None;
            self.result = None;
        }
        if resp.drag_stopped() {
            self.drag = None;
        }
        if let Some(pp) = resp.hover_pos() {
            resp.on_hover_text_at_pointer(format!(
                "{:.4}{}  (right-click a triangle to fix the marker)",
                v_of(pp.y),
                if hz { " Hz" } else { "" }
            ));
        }
    }
}
