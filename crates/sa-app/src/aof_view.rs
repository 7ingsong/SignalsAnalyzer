//! AOF window (A-1…A-4): block length L and step S, Start / Stop with progress, the time ×
//! frequency scatter of the block frequencies (the wheel rule of every plot, U-10: scroll pans
//! time, pinch or Cmd/Ctrl + wheel zooms time, Alt + wheel zooms frequency; a double-click on
//! a scale or the ✕ button shows everything, U-3), the histogram mode panel with the tones, their spacing and the recommended block
//! length; Set n-Ary / Shift into the Params bar.

use eframe::egui::{self, Color32, RichText};
use egui_plot::{Plot, PlotPoints, Points};
use sa_analysis::fsk::aof::{self, AofParams, AofResult};
use sa_core::{DocId, Selection, Signal};
use sa_jobs::{JobHandle, JobOutcome};

use crate::plot_util::{HZ_DEC, HZ_DEC_FINE, fmt_freq, fmt_hz};

/// Largest number of scatter points drawn per frame.
const MAX_DRAWN: usize = 60_000;

/// Actions for the app.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AofAction {
    /// Set n-Ary (number of tones or grid size).
    SetNary(u32),
    /// Set the tone spacing (Shift), Hz.
    SetShift(f64),
}

/// An AOF window.
pub struct AofWin {
    pub id: u64,
    pub doc: DocId,
    pub title: String,
    pub open: bool,
    signal: Signal,
    sel: Selection,
    params: AofParams,
    job: Option<JobHandle<Result<AofResult, String>>>,
    result: Option<AofResult>,
    /// Time and frequency extent of the result's points (the full view).
    extent: Option<((f64, f64), (f64, f64))>,
    /// The full-view button was pressed (U-3).
    full_now: bool,
    error: Option<String>,
    show_hist: bool,
    good_only: bool,
}

/// Session state of an AOF window ([`AofWin::session_state`]).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct AofState {
    pub sel: Selection,
    pub params: aof::AofParams,
    pub show_hist: bool,
    pub good_only: bool,
}

impl std::fmt::Debug for AofWin {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AofWin")
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
}

impl AofWin {
    /// New window on the V × H selection; starts the first run (A-2: L from Br if known).
    pub fn new(
        id: u64,
        doc: DocId,
        title: &str,
        signal: Signal,
        sel: Selection,
        br: Option<f64>,
    ) -> AofWin {
        let params = aof::default_params(signal.info.sample_rate, br);
        let mut w = AofWin {
            id,
            doc,
            title: format!("AOF: {title}"),
            open: true,
            signal,
            sel,
            params,
            job: None,
            result: None,
            extent: None,
            full_now: false,
            error: None,
            show_hist: true,
            good_only: false,
        };
        w.start();
        w
    }

    /// Settings a session stores (E-5); the AOF points are recomputed.
    pub fn session_state(&self) -> AofState {
        AofState {
            sel: self.sel,
            params: self.params,
            show_hist: self.show_hist,
            good_only: self.good_only,
        }
    }

    /// Restore [`AofWin::session_state`] and run again.
    pub fn restore_session(&mut self, st: &AofState) {
        self.sel = st.sel;
        self.params = st.params;
        self.show_hist = st.show_hist;
        self.good_only = st.good_only;
        if let Some(h) = &self.job {
            h.cancel();
        }
        self.start();
    }

    /// No job running.
    pub fn is_settled(&mut self) -> bool {
        self.poll();
        self.job.is_none()
    }

    /// Screenshot mode settings (`block`, `step`).
    pub fn apply_kv(&mut self, k: &str, v: &str) {
        let n = v.parse::<usize>().ok();
        match k {
            "block" | "l" => self.params.block = n.unwrap_or(self.params.block),
            "step" | "s" => self.params.step = n.unwrap_or(self.params.step),
            _ => eprintln!("unknown AOF key '{k}'"),
        }
        self.start();
    }

    fn start(&mut self) {
        let (s, sel, p) = (self.signal.clone(), self.sel, self.params);
        self.error = None;
        self.job = Some(sa_jobs::spawn("AOF", move |ctx| {
            let prog = crate::loader::job_progress(ctx, 1.0);
            match aof::aof(&s, &sel, &p, &prog) {
                Ok(r) => Ok(Ok(r)),
                Err(sa_analysis::OpError::Cancelled) => Err(sa_jobs::Cancelled),
                Err(sa_analysis::OpError::Invalid(m)) => Ok(Err(m)),
            }
        }));
    }

    fn poll(&mut self) {
        if let Some(h) = &mut self.job
            && let Some(o) = h.take_result()
        {
            self.job = None;
            match o {
                JobOutcome::Done(Ok(r)) => {
                    self.extent = extent(&r.points);
                    self.result = Some(r);
                }
                JobOutcome::Done(Err(e)) => self.error = Some(e),
                JobOutcome::Panicked(m) => self.error = Some(format!("internal error: {m}")),
                JobOutcome::Cancelled => {}
            }
        }
    }

    /// Draw the window.
    pub fn ui(&mut self, ui: &mut egui::Ui) -> Vec<AofAction> {
        self.poll();
        let mut actions = Vec::new();
        let sr = self.signal.info.sample_rate;
        ui.horizontal_wrapped(|ui| {
            ui.label("L");
            ui.add(crate::ui_kit::NumDrag::new(&mut self.params.block).range(4..=65_536))
                .on_hover_text("Block length in samples (≈ ⅓ of the shortest element, A-2)");
            ui.label(
                RichText::new(format!(
                    "= {:.3} ms",
                    1000.0 * self.params.block as f64 / sr
                ))
                .weak(),
            );
            ui.label("S");
            ui.add(crate::ui_kit::NumDrag::new(&mut self.params.step).range(1..=65_536))
                .on_hover_text("Step between blocks, samples");
            ui.label("min quality");
            ui.add(
                crate::ui_kit::NumDrag::new(&mut self.params.min_quality)
                    .range(0.0..=1.0)
                    .speed(0.01),
            )
            .on_hover_text(
                "Blocks with a lower one-tone quality are left out of the histogram (with Auto: \
                 the first value tried)",
            );
            ui.checkbox(&mut self.params.auto_quality, "Auto")
                .on_hover_text(
                    "Adaptive quality (D-32): when fewer than a quarter of the blocks reach the \
                     min quality, it is relaxed to 0.7, 0.6, 0.5; the value used is shown with \
                     the result. Off: the min quality is a fixed value.",
                );
            if let Some(r) = &self.result {
                ui.label(quality_label(r))
                    .on_hover_text(r.quality.describe());
            }
            let running = self.job.is_some();
            if ui
                .add_enabled(!running, egui::Button::new("▶ Start"))
                .clicked()
            {
                self.start();
            }
            if running {
                if ui.button("■ Stop").clicked() {
                    self.job = None; // dropping the handle cancels the job
                }
                let p = self.job.as_ref().map_or(0.0, |j| j.progress());
                ui.add(
                    egui::ProgressBar::new(p)
                        .desired_width(120.0)
                        .show_percentage(),
                );
            }
            if let Some(l) = self.result.as_ref().and_then(|r| r.suggested_block)
                && l != self.params.block
                && ui
                    .button(format!("Use L = {l}"))
                    .on_hover_text(
                        "Recommended block: ⅓ of the minimum element measured on this run",
                    )
                    .clicked()
            {
                self.params.block = l;
                self.params.step = (l / 4).max(1);
                self.start();
            }
            if crate::plot_util::zoom_reset_button(ui, self.result.is_some()) {
                self.full_now = true;
            }
            ui.checkbox(&mut self.show_hist, "Histogram");
            ui.checkbox(&mut self.good_only, "Good blocks only");
            if let Some(r) = &self.result {
                ui.menu_button("Export CSV...", |ui| {
                    use sa_analysis::export as ex;
                    type MakeTable = fn(&AofResult) -> ex::Table;
                    let items: [(&str, &str, MakeTable); 3] = [
                        ("Points", "aof_points", ex::aof_points_table),
                        ("Histogram", "aof_histogram", ex::aof_histogram_table),
                        ("Tones", "aof_tones", ex::aof_tones_table),
                    ];
                    for (label, name, f) in items {
                        if ui.button(label).clicked() {
                            crate::export::request_csv(ui.ctx(), name, &f(r));
                            ui.close();
                        }
                    }
                })
                .response
                .on_hover_text("Save the points, the histogram or the tones as CSV");
            }
            let (a, b) = self
                .sel
                .time_clamped(self.signal.info.len)
                .unwrap_or((0, self.signal.info.len));
            ui.label(RichText::new(format!("{} samples between V", b - a)).weak());
        });
        if let Some(e) = &self.error {
            ui.label(RichText::new(e).color(Color32::from_rgb(255, 120, 90)));
        }
        let Some(r) = &self.result else {
            ui.label(RichText::new("computing…").weak());
            return actions;
        };
        let h = ui.available_height().max(200.0);
        let side = if self.show_hist { 300.0 } else { 0.0 };
        let link = egui::Id::unique(("aof_link", self.id));
        let ((t0, t1), (f0, f1)) = self.extent.unwrap_or(((0.0, 0.0), (0.0, 0.0)));
        let spec = crate::plot_util::NavSpec {
            id: egui::Id::unique(("aof_nav", self.id)),
            full_x: (t0, t1),
            min_span_x: ((t1 - t0) * 1e-6).max(1e-9),
            full_y: (f1 > f0).then_some((f0, f1)),
            full_now: std::mem::take(&mut self.full_now),
        };
        ui.horizontal(|ui| {
            let w = (ui.available_width() - side).max(200.0);
            ui.allocate_ui(egui::vec2(w, h), |ui| {
                let plot = Plot::new(("aof_plot", self.id))
                    .height(h - 6.0)
                    .x_axis_label("time, s")
                    .y_axis_label("Hz")
                    .link_axis(link, egui::Vec2b::new(false, true));
                // Readable on the white plot of the light theme too (U-12).
                let good_c =
                    crate::ui_kit::plot_ink(ui.visuals(), Color32::from_rgb(110, 220, 255));
                let tone_c = crate::ui_kit::plot_ink(
                    ui.visuals(),
                    Color32::from_rgba_unmultiplied(250, 210, 60, 90),
                );
                crate::plot_util::nav_plot(ui, plot, spec, |pu| {
                    let b = pu.plot_bounds();
                    let (x0, x1) = (b.min()[0], b.max()[0]);
                    let vis: Vec<&aof::AofPoint> = r
                        .points
                        .iter()
                        .filter(|p| p.t >= x0 && p.t <= x1)
                        .filter(|p| !self.good_only || f64::from(p.q) >= r.params.min_quality)
                        .collect();
                    let step = (vis.len() / MAX_DRAWN).max(1);
                    let (good, bad): (Vec<[f64; 2]>, Vec<[f64; 2]>) = {
                        let mut g = Vec::new();
                        let mut bd = Vec::new();
                        for p in vis.iter().step_by(step) {
                            if f64::from(p.q) >= r.params.min_quality {
                                g.push([p.t, p.f]);
                            } else {
                                bd.push([p.t, p.f]);
                            }
                        }
                        (g, bd)
                    };
                    pu.points(
                        Points::new("blocks", PlotPoints::from(good))
                            .radius(1.2)
                            .color(good_c),
                    );
                    pu.points(
                        Points::new("low quality", PlotPoints::from(bad))
                            .radius(1.0)
                            .color(Color32::from_gray(110)),
                    );
                    for &f in &r.tones.tones {
                        pu.hline(egui_plot::HLine::new("", f).color(tone_c));
                    }
                });
            });
            if self.show_hist {
                ui.vertical(|ui| {
                    ui.set_width(side - 10.0);
                    let hist = &r.histogram;
                    let mx = hist.counts.iter().copied().fold(0.0, f64::max).max(1.0);
                    Plot::new(("aof_hist", self.id))
                        .height(h * 0.55)
                        .link_axis(link, egui::Vec2b::new(false, true))
                        .show_axes([false, true])
                        // Y follows the scatter (linked); its own scroll / zoom / drag /
                        // double-click reset would move both unclamped (U-10).
                        .allow_scroll(false)
                        .allow_zoom(false)
                        .allow_drag(false)
                        .allow_boxed_zoom(false)
                        .allow_double_click_reset(false)
                        .allow_axis_zoom_drag(false)
                        .show(ui, |pu| {
                            let bw = hist.bin_width();
                            let bars: Vec<egui_plot::Bar> = hist
                                .counts
                                .iter()
                                .enumerate()
                                .filter(|(_, c)| **c > 0.0)
                                .map(|(k, &c)| {
                                    egui_plot::Bar::new(hist.centre(k), c / mx).width(bw)
                                })
                                .collect();
                            pu.bar_chart(
                                egui_plot::BarChart::new("histogram", bars)
                                    .horizontal()
                                    .color(Color32::from_rgb(70, 200, 90)),
                            );
                        });
                    let t = &r.tones;
                    ui.label(RichText::new(format!("{} frequencies", t.tones.len())).strong());
                    if let Some(sp) = t.spacing {
                        ui.label(
                            RichText::new(format!("spacing {}", fmt_hz(sp, HZ_DEC_FINE))).strong(),
                        );
                    }
                    if let Some(g) = &t.grid
                        && g.n != t.tones.len()
                    {
                        ui.label(format!("grid of {} lines", g.n));
                    }
                    if let (Some(me), Some(l)) = (r.min_element_s, r.suggested_block) {
                        ui.label(
                            RichText::new(format!(
                                "min element {:.3} ms (≈ {} Bd), L ≈ {l}",
                                me * 1000.0,
                                fmt_freq(1.0 / me, HZ_DEC_FINE)
                            ))
                            .weak(),
                        );
                    }
                    ui.horizontal(|ui| {
                        let n = t.grid.as_ref().map_or(t.tones.len(), |g| g.n) as u32;
                        if n >= 2 && ui.button(format!("Set n-Ary {n}")).clicked() {
                            actions.push(AofAction::SetNary(n));
                        }
                        if let Some(sp) = t.spacing
                            && ui.button("Set Shift").clicked()
                        {
                            actions.push(AofAction::SetShift(sp));
                        }
                    });
                    egui::ScrollArea::vertical()
                        .id_salt(("aof_tones", self.id))
                        .show(ui, |ui| {
                            for (f, c) in t.tones.iter().zip(&t.counts) {
                                ui.label(
                                    RichText::new(format!(
                                        "{:>10} Hz  {c:>6}",
                                        fmt_freq(*f, HZ_DEC)
                                    ))
                                    .monospace()
                                    .size(11.0),
                                );
                            }
                        });
                });
            }
        });
        actions
    }
}

/// The quality threshold used by a result (D-32), e.g. `used q ≥ 0.50 (auto, relaxed)`:
/// orange when the adaptive threshold was relaxed below the requested one.
fn quality_label(r: &AofResult) -> RichText {
    let q = &r.quality;
    let t = format!(
        "used q ≥ {:.2}{}",
        q.used,
        if q.relaxed() {
            " (auto, relaxed)"
        } else if q.auto {
            " (auto)"
        } else {
            ""
        }
    );
    if q.relaxed() {
        RichText::new(t).color(Color32::from_rgb(255, 170, 60))
    } else {
        RichText::new(t).weak()
    }
}

/// Time and frequency extent of the AOF points (the full view of the scatter), with a 2 %
/// margin so the outermost points are not on the frame.
fn extent(points: &[aof::AofPoint]) -> Option<((f64, f64), (f64, f64))> {
    let mut t = (f64::INFINITY, f64::NEG_INFINITY);
    let mut f = (f64::INFINITY, f64::NEG_INFINITY);
    for p in points.iter().filter(|p| p.t.is_finite() && p.f.is_finite()) {
        t = (t.0.min(p.t), t.1.max(p.t));
        f = (f.0.min(p.f), f.1.max(p.f));
    }
    if t.0 > t.1 {
        return None;
    }
    let pad = |(a, b): (f64, f64)| {
        let m = ((b - a) * 0.02).max(1e-6 * a.abs().max(1.0));
        (a - m, b + m)
    };
    Some((pad(t), pad(f)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extent_of_points() {
        assert_eq!(extent(&[]), None);
        let pts = [
            aof::AofPoint {
                t: 1.0,
                f: 100.0,
                q: 1.0,
            },
            aof::AofPoint {
                t: 2.0,
                f: 300.0,
                q: 0.5,
            },
        ];
        let ((t0, t1), (f0, f1)) = extent(&pts).unwrap();
        assert!(t0 < 1.0 && t1 > 2.0 && f0 < 100.0 && f1 > 300.0);
        assert!((t1 - t0 - 1.04).abs() < 1e-9);
    }

    /// D-32: a new AOF window uses the adaptive quality; a run whose blocks mostly fall below
    /// 0.8 is analysed at a relaxed threshold, which the toolbar shows.
    #[test]
    fn default_quality_is_adaptive_and_shown() {
        let p = aof::default_params(8000.0, None);
        assert!(p.auto_quality);
        assert_eq!(p.min_quality, 0.8);
        // 10 % of the blocks at 0.9, 40 % at 0.55: relaxed to 0.5.
        let pts: Vec<aof::AofPoint> = (0..1000)
            .map(|i| aof::AofPoint {
                t: i as f64 * 1e-3,
                f: if i % 2 == 0 { 1000.0 } else { 1200.0 },
                q: if i % 10 == 0 {
                    0.9
                } else if i % 10 < 5 {
                    0.55
                } else {
                    0.2
                },
            })
            .collect();
        let r = aof::analyse(pts.clone(), (900.0, 1300.0), (0, 8000), 8000.0, p);
        assert_eq!(r.quality.used, 0.5);
        assert_eq!(r.params.min_quality, 0.5);
        let l = quality_label(&r);
        assert_eq!(l.text(), "used q ≥ 0.50 (auto, relaxed)");
        // Auto off: the threshold stays.
        let fixed = aof::AofParams {
            auto_quality: false,
            ..p
        };
        let r = aof::analyse(pts, (900.0, 1300.0), (0, 8000), 8000.0, fixed);
        assert_eq!(r.quality.used, 0.8);
        assert_eq!(quality_label(&r).text(), "used q ≥ 0.80");
    }
}
