//! Multitone grid window (T-25, GitHub #28 / #31; not in SA): parallel on/off-keyed tones on
//! an orthogonal grid ([`sa_analysis::multitone`]). Tools ▸ Multitone grid opens it on the
//! V × H selection of the active document (no H: the occupied band is found automatically).
//!
//! Layout: the T range (`T min` / `T max`, ms) · Start / Stop with progress · `Levels`
//! (level colours instead of on / off) · Export CSV; the result lines (verdict, T, Br, grid,
//! N, band, tones per symbol, quality, warnings); the activation matrix (symbols along X,
//! grid positions along Y, the highest at the top; the wheel pans, pinch or Cmd/Ctrl + wheel
//! zooms the symbols, U-10; hover: symbol, time, tone frequency, level; a click sets the
//! symbol / tone cursor) and at the right the tones-per-symbol histogram and the tone
//! histogram (how often each grid frequency is on, AOF-style, #31).

use std::sync::Arc;

use eframe::egui::{self, Color32, ColorImage, Pos2, Rect, RichText, Sense, Stroke, Vec2};
use egui_plot::{Bar, BarChart, Plot};
use sa_analysis::multitone::{self, MultitoneParams, MultitoneResult};
use sa_core::{DocId, Selection, Signal};
use sa_jobs::{JobHandle, JobOutcome};

use crate::plot_util::{HZ_DEC, fmt_freq};

/// Most matrix columns of the texture (longer results are sampled).
const MATRIX_COLS: usize = 8192;

/// What `Export CSV...` saves.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Export {
    OnOff,
    Levels,
    Tones,
}

/// A Multitone grid window.
pub struct MultitoneWin {
    pub id: u64,
    pub doc: DocId,
    pub title: String,
    pub open: bool,
    signal: Signal,
    sel: Selection,
    params: MultitoneParams,
    job: Option<JobHandle<Result<MultitoneResult, String>>>,
    result: Option<Arc<MultitoneResult>>,
    /// A CSV export being formatted: (file name, CSV text).
    export: Option<JobHandle<(String, String)>>,
    error: Option<String>,
    /// Level colours instead of on / off.
    levels: bool,
    /// Visible symbols of the matrix `(first, last)` (fractional).
    view: Option<(f64, f64)>,
    /// The selected cell (symbol, column).
    cursor: Option<(usize, usize)>,
    tex: Option<(bool, egui::TextureHandle)>,
}

/// Session state of a Multitone grid window ([`MultitoneWin::session_state`]).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MultitoneState {
    pub sel: Selection,
    pub params: MultitoneParams,
    #[serde(default)]
    pub levels: bool,
}

impl std::fmt::Debug for MultitoneWin {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MultitoneWin")
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
}

impl MultitoneWin {
    /// New window on the V × H selection; starts the first run.
    pub fn new(id: u64, doc: DocId, title: &str, signal: Signal, sel: Selection) -> MultitoneWin {
        let mut w = MultitoneWin {
            id,
            doc,
            title: format!("Multitone grid: {title}"),
            open: true,
            signal,
            sel,
            params: MultitoneParams::default(),
            job: None,
            result: None,
            export: None,
            error: None,
            levels: false,
            view: None,
            cursor: None,
            tex: None,
        };
        w.start();
        w
    }

    /// Settings a session stores (E-5); the result is recomputed.
    pub fn session_state(&self) -> MultitoneState {
        MultitoneState {
            sel: self.sel,
            params: self.params,
            levels: self.levels,
        }
    }

    /// Restore [`MultitoneWin::session_state`] and run again.
    pub fn restore_session(&mut self, st: &MultitoneState) {
        self.sel = st.sel;
        self.params = st.params;
        self.levels = st.levels;
        self.start();
    }

    /// No job running.
    pub fn is_settled(&mut self) -> bool {
        self.poll();
        self.job.is_none()
    }

    /// The last result.
    #[cfg(test)]
    pub fn result(&self) -> Option<&MultitoneResult> {
        self.result.as_deref()
    }

    /// The last error.
    #[cfg(test)]
    pub fn error(&self) -> Option<&str> {
        self.error.as_deref()
    }

    /// Stop the running job (dropping the handle cancels it).
    pub fn stop(&mut self) {
        self.job = None;
    }

    fn start(&mut self) {
        if let Some(h) = &self.job {
            h.cancel();
        }
        let (s, sel, p) = (self.signal.clone(), self.sel, self.params);
        self.error = None;
        self.job = Some(sa_jobs::spawn("Multitone grid", move |ctx| {
            let prog = crate::loader::job_progress(ctx, 1.0);
            match multitone::multitone(&s, &sel, &p, &prog) {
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
                    self.view = None;
                    self.cursor = None;
                    self.tex = None;
                    self.result = Some(Arc::new(r));
                }
                JobOutcome::Done(Err(e)) => self.error = Some(e),
                JobOutcome::Panicked(m) => self.error = Some(format!("internal error: {m}")),
                JobOutcome::Cancelled => {}
            }
        }
    }

    /// Format a CSV export of the result in a background job (the matrix may hold
    /// [`multitone::MAX_CELLS`] cells); the file dialog opens when it is done.
    fn start_export(&mut self, what: Export) {
        let Some(r) = self.result.clone() else {
            return;
        };
        let sr = self.signal.info.sample_rate;
        self.export = Some(sa_jobs::spawn("Export CSV", move |_| {
            let (name, t) = match what {
                Export::OnOff => ("multitone_matrix", multitone::matrix_table(&r, sr, false)),
                Export::Levels => ("multitone_levels", multitone::matrix_table(&r, sr, true)),
                Export::Tones => ("multitone_tones", multitone::tone_histogram_table(&r)),
            };
            Ok((name.to_string(), t.to_csv()))
        }));
    }

    /// A finished export goes to the app's file dialog. The app calls it every frame, also
    /// while the window is collapsed (its `ui` is not drawn then).
    pub fn poll_export(&mut self, ctx: &egui::Context) {
        if let Some(h) = &mut self.export
            && let Some(o) = h.take_result()
        {
            self.export = None;
            match o {
                JobOutcome::Done((name, csv)) => crate::export::request_csv_text(ctx, &name, csv),
                JobOutcome::Panicked(m) => self.error = Some(format!("export failed: {m}")),
                JobOutcome::Cancelled => {}
            }
        }
        if self.export.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(50));
        }
    }

    /// Draw the window.
    pub fn ui(&mut self, ui: &mut egui::Ui) {
        self.poll();
        self.poll_export(ui.ctx());
        self.toolbar(ui);
        if let Some(e) = &self.error {
            ui.label(RichText::new(e).color(Color32::from_rgb(255, 120, 90)));
        }
        let Some(r) = self.result.take() else {
            if self.job.is_some() {
                ui.label(RichText::new("computing…").weak());
            }
            return;
        };
        for line in summary(&r, self.signal.info.sample_rate) {
            ui.label(line);
        }
        for w in &r.warnings {
            ui.label(RichText::new(format!("⚠ {w}")).color(Color32::from_rgb(255, 170, 60)));
        }
        if r.columns() > 0 && r.symbols > 0 {
            let h = ui.available_height().max(180.0);
            let side = 280.0;
            ui.horizontal(|ui| {
                let w = (ui.available_width() - side).max(200.0);
                ui.allocate_ui_with_layout(
                    egui::vec2(w, h),
                    egui::Layout::top_down(egui::Align::Min),
                    |ui| self.matrix(ui, &r, h - 30.0),
                );
                ui.vertical(|ui| {
                    ui.set_width(side - 10.0);
                    histograms(ui, self.id, &r, h);
                });
            });
        }
        self.result = Some(r);
    }

    fn toolbar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            let mut lo = self.params.t_min_s * 1e3;
            let mut hi = self.params.t_max_s * 1e3;
            ui.label("T min");
            ui.add(
                crate::ui_kit::NumDrag::new(&mut lo)
                    .range(0.05..=10_000.0)
                    .speed(0.1)
                    .suffix(" ms"),
            )
            .on_hover_text("Shortest symbol length searched");
            ui.label("T max");
            ui.add(
                crate::ui_kit::NumDrag::new(&mut hi)
                    .range(0.1..=20_000.0)
                    .speed(0.5)
                    .suffix(" ms"),
            )
            .on_hover_text("Longest symbol length searched");
            self.params.t_min_s = lo / 1e3;
            self.params.t_max_s = hi.max(lo * 1.01) / 1e3;
            let running = self.job.is_some();
            if ui
                .add_enabled(!running, egui::Button::new("▶ Start"))
                .on_hover_text("Search T, the grid and the on/off matrix of the V × H selection")
                .clicked()
            {
                self.start();
            }
            if running {
                if ui.button("■ Stop").clicked() {
                    self.stop();
                }
                let p = self.job.as_ref().map_or(0.0, |j| j.progress());
                ui.add(
                    egui::ProgressBar::new(p)
                        .desired_width(120.0)
                        .show_percentage(),
                );
            }
            if ui
                .checkbox(&mut self.levels, "Levels")
                .on_hover_text("Matrix colours: the level of every cell instead of on / off")
                .changed()
            {
                self.tex = None;
            }
            if self.export.is_some() {
                ui.spinner();
                ui.label(RichText::new("formatting CSV…").weak());
            } else if self.result.as_ref().is_some_and(|r| r.columns() > 0) {
                let mut what = None;
                ui.menu_button("Export CSV...", |ui| {
                    for (label, w) in [
                        ("Matrix (on/off)", Export::OnOff),
                        ("Matrix (levels, dB)", Export::Levels),
                        ("Tone histogram", Export::Tones),
                    ] {
                        if ui.button(label).clicked() {
                            what = Some(w);
                            ui.close();
                        }
                    }
                })
                .response
                .on_hover_text("Save the activation matrix or the tone histogram as CSV");
                if let Some(w) = what {
                    self.start_export(w);
                }
            }
            let (a, b) = self
                .sel
                .time_clamped(self.signal.info.len)
                .unwrap_or((0, self.signal.info.len));
            ui.label(RichText::new(format!("{} samples between V", b - a)).weak());
        });
    }

    /// The activation matrix: symbols along X, positions along Y (highest at the top).
    fn matrix(&mut self, ui: &mut egui::Ui, r: &MultitoneResult, h: f32) {
        let nc = r.columns();
        let rows = r.symbols;
        let cols = rows.min(MATRIX_COLS);
        if self.tex.as_ref().is_none_or(|(l, _)| *l != self.levels) {
            let lut = sa_render::Palette::parse("inferno")
                .unwrap_or_default()
                .lut();
            let mut px = Vec::with_capacity(cols * nc);
            for c in (0..nc).rev() {
                for x in 0..cols {
                    let k = x * rows / cols;
                    let i = k * nc + c;
                    let col = if self.levels {
                        let t = ((r.levels_db[i] + 30.0) / 33.0).clamp(0.0, 1.0);
                        let l = lut[(t * 255.0) as usize];
                        Color32::from_rgb(l[0], l[1], l[2])
                    } else if r.on[i] {
                        Color32::from_rgb(250, 210, 60)
                    } else {
                        Color32::from_rgb(20, 22, 44)
                    };
                    px.push(col);
                }
            }
            let img = ColorImage::new([cols.max(1), nc.max(1)], px);
            let t = ui.ctx().load_texture(
                format!("multitone_mx{}", self.id),
                img,
                egui::TextureOptions::NEAREST,
            );
            self.tex = Some((self.levels, t));
        }
        let full = (0.0, rows as f64);
        let (v0, v1) = self.view.unwrap_or(full);
        let size = Vec2::new(ui.available_width(), h.max(60.0));
        let (resp, painter) = ui.allocate_painter(size, Sense::click());
        let rect = resp.rect;
        painter.rect_filled(rect, 0.0, Color32::from_rgb(12, 14, 30));
        if let Some((_, t)) = &self.tex {
            painter.image(
                t.id(),
                rect,
                Rect::from_min_max(
                    Pos2::new((v0 / rows as f64) as f32, 0.0),
                    Pos2::new((v1 / rows as f64) as f32, 1.0),
                ),
                Color32::WHITE,
            );
        }
        let cell = |p: Pos2| -> (usize, usize) {
            let fx = f64::from((p.x - rect.left()) / rect.width().max(1.0));
            let k = (v0 + fx * (v1 - v0)).floor().clamp(0.0, rows as f64 - 1.0) as usize;
            let fy = (rect.bottom() - p.y) / rect.height().max(1.0);
            let c = ((fy * nc as f32).floor() as isize).clamp(0, nc as isize - 1) as usize;
            (k, c)
        };
        let x_of = |k: f64| rect.left() + ((k - v0) / (v1 - v0)) as f32 * rect.width();
        let y_of = |c: usize| rect.bottom() - (c as f32 + 0.5) / nc as f32 * rect.height();
        if let Some((k, c)) = self.cursor {
            let x = x_of(k as f64 + 0.5);
            let y = y_of(c);
            let s = Stroke::new(1.0, Color32::WHITE.gamma_multiply(0.7));
            if (rect.left()..=rect.right()).contains(&x) {
                painter.line_segment([Pos2::new(x, rect.top()), Pos2::new(x, rect.bottom())], s);
            }
            painter.line_segment([Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)], s);
        }
        let sr = self.signal.info.sample_rate;
        let describe = |(k, c): (usize, usize)| {
            let i = k * nc + c;
            format!(
                "symbol {k}  t {:.4} s  tone {} Hz  level {:+.1} dB  {}",
                r.symbol_start(k) / sr,
                fmt_freq(r.tone_freqs[c], HZ_DEC),
                r.levels_db[i],
                if r.on[i] { "on" } else { "off" }
            )
        };
        if let Some(p) = resp.hover_pos() {
            // A read-out, not a tooltip: shown with Help ▸ Show tooltips off too (U-36).
            crate::tooltips::readout_at_pointer(&resp, describe(cell(p)));
        }
        if resp.clicked()
            && let Some(p) = resp.interact_pointer_pos()
        {
            self.cursor = Some(cell(p));
        }
        let w = crate::plot_util::read_wheel(ui, ui.rect_contains_pointer(rect));
        if !w.is_idle() {
            let anchor = ui.ctx().pointer_hover_pos().map_or(0.5, |p| {
                f64::from((p.x - rect.left()) / rect.width().max(1.0))
            });
            let v = crate::plot_util::nav_range(
                (v0, v1),
                full,
                (rows as f64).min(8.0),
                &w,
                anchor,
                rect.width(),
            );
            self.view = Some(v);
        }
        ui.horizontal(|ui| {
            let text = match self.cursor {
                Some(kc) => describe(kc),
                None => format!(
                    "symbols {:.0}…{:.0} of {rows}; click a cell for the cursor, wheel: pan, \
                     pinch / Cmd + wheel: zoom",
                    v0, v1
                ),
            };
            // Never wider than the matrix: a long line would push the histogram column out.
            ui.set_max_width(ui.available_width());
            ui.add(egui::Label::new(RichText::new(text).monospace().size(11.0)).truncate());
            if self.view.is_some() && ui.small_button("✕").on_hover_text("Show all").clicked() {
                self.view = None;
            }
        });
    }
}

/// The result lines (as `sa multitone` prints them).
fn summary(r: &MultitoneResult, sr: f64) -> Vec<RichText> {
    let mut v = vec![
        RichText::new(r.verdict_text())
            .strong()
            .color(if r.confident {
                Color32::from_rgb(110, 220, 120)
            } else {
                Color32::from_rgb(255, 190, 90)
            }),
    ];
    if r.symbols == 0 {
        return v;
    }
    let conf = if r.verdict == multitone::Verdict::Grid {
        format!("  confidence {:.2}", r.confidence)
    } else {
        String::new()
    };
    v.push(RichText::new(format!(
        "T {:.4} ms ({:.3} samples)  Br {:.4} Bd  spacing {:.4} Hz  grid offset {:.3} Hz{conf}",
        r.symbol_len_s * 1e3,
        r.symbol_len_samples,
        r.br,
        r.spacing_hz,
        r.grid_offset_hz
    )));
    if let Some((lo, hi)) = r.active_band {
        v.push(RichText::new(format!(
            "N {} positions  {}…{} Hz  ({} band {:.1}…{:.1} Hz)  {} symbols from {:.4} s",
            r.positions,
            fmt_freq(lo, HZ_DEC),
            fmt_freq(hi, HZ_DEC),
            if r.band_auto { "auto" } else { "H" },
            r.band.0,
            r.band.1,
            r.symbols,
            r.first_symbol_sample / sr
        )));
        let k = match r.k_constant {
            Some(k) => format!("constant {k}-of-{}", r.positions),
            None => format!("mean {:.2}", r.k_mean),
        };
        v.push(RichText::new(format!(
            "Tones per symbol min {} / median {} / max {}  ({k})  contrast {:.1} dB  \
             boundary gain {:.2}  ambiguous {:.1} %  off by the {} dB span {}",
            r.k_min,
            r.k_median,
            r.k_max,
            r.contrast_db,
            r.boundary_gain,
            100.0 * r.ambiguous_fraction,
            multitone::ON_SPAN_DB,
            r.span_off_cells
        )));
    }
    v
}

/// Tones-per-symbol histogram and the tone histogram (#31).
fn histograms(ui: &mut egui::Ui, id: u64, r: &MultitoneResult, h: f32) {
    let green = crate::ui_kit::plot_ink(ui.visuals(), Color32::from_rgb(70, 200, 90));
    let gold = crate::ui_kit::plot_ink(ui.visuals(), Color32::from_rgb(250, 210, 60));
    ui.label(RichText::new("Tones per symbol").strong());
    let bars: Vec<Bar> = r
        .histogram
        .iter()
        .enumerate()
        .filter(|(_, n)| **n > 0)
        .map(|(k, &n)| Bar::new(k as f64, n as f64).width(0.8))
        .collect();
    Plot::new(("multitone_k", id))
        .height((h * 0.4).max(80.0))
        .x_axis_label("tones on")
        .allow_scroll(false)
        .show(ui, |pu| {
            pu.bar_chart(BarChart::new("symbols", bars).color(green))
        });
    ui.label(RichText::new("Tone histogram").strong())
        .on_hover_text("How often each grid frequency is on (AOF-style)");
    let bw = r.spacing_hz * 0.8;
    let bars: Vec<Bar> = r
        .tone_freqs
        .iter()
        .zip(&r.tone_counts)
        .filter(|(_, n)| **n > 0)
        .map(|(&f, &n)| Bar::new(f, n as f64).width(bw))
        .collect();
    Plot::new(("multitone_tones", id))
        .height((h * 0.4).max(80.0))
        .x_axis_label("Hz")
        .allow_scroll(false)
        .show(ui, |pu| {
            pu.bar_chart(BarChart::new("tones", bars).color(gold))
        });
}

#[cfg(test)]
mod t25t_tests;

#[cfg(test)]
mod tests {
    use super::*;

    fn grid_signal() -> Signal {
        let p = sa_gen::MultitoneGridParams::example(1.5);
        Signal::new(sa_gen::multitone_grid(&p), p.sample_rate, "mt")
    }

    fn wait(w: &mut MultitoneWin) {
        let t0 = std::time::Instant::now();
        while !w.is_settled() {
            assert!(t0.elapsed().as_secs() < 120, "multitone job did not finish");
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
    }

    /// T-25: the window runs the analysis in a job and shows a confident grid.
    #[test]
    fn job_finds_the_grid() {
        let mut w = MultitoneWin::new(1, DocId(1), "mt", grid_signal(), Selection::default());
        wait(&mut w);
        let r = w.result().expect("result");
        assert!(r.confident, "{}", r.verdict_text());
        assert!((r.br / (11025.0 / 234.0) - 1.0).abs() < 1e-3, "Br {}", r.br);
        assert_eq!(summary(r, 11025.0).len(), 4);
    }

    /// Export CSV is formatted in a background job (never on the UI thread); the finished
    /// text goes to the app's CSV queue; header frequencies are rounded to 0.001 Hz.
    #[test]
    fn export_csv_runs_as_a_job() {
        let mut w = MultitoneWin::new(5, DocId(1), "mt", grid_signal(), Selection::default());
        wait(&mut w);
        let ctx = egui::Context::default();
        for (what, name) in [
            (Export::OnOff, "multitone_matrix"),
            (Export::Tones, "multitone_tones"),
        ] {
            w.start_export(what);
            assert!(w.export.is_some());
            let t0 = std::time::Instant::now();
            while w.export.is_some() {
                w.poll_export(&ctx);
                assert!(t0.elapsed().as_secs() < 60, "export job");
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            let q = crate::export::take_csv_requests(&ctx);
            assert_eq!(q.len(), 1);
            assert_eq!(q[0].name, name);
            let header = q[0].csv.lines().next().unwrap().to_string();
            if what == Export::OnOff {
                let r = w.result().unwrap();
                assert_eq!(q[0].csv.lines().count(), r.symbols + 1);
                let f = header.split(',').nth(2).unwrap();
                assert_eq!(f, format!("{:.3}", r.tone_freqs[0]), "{header}");
            }
        }
    }

    /// Stop cancels the job: no result, no error.
    #[test]
    fn stop_cancels() {
        let mut w = MultitoneWin::new(2, DocId(1), "mt", grid_signal(), Selection::default());
        w.stop();
        assert!(w.is_settled());
        assert!(w.result().is_none() && w.error().is_none());
    }

    /// A bad T range is reported, not a panic.
    #[test]
    fn bad_range_is_an_error() {
        let mut w = MultitoneWin::new(3, DocId(1), "mt", grid_signal(), Selection::default());
        w.stop();
        let mut st = w.session_state();
        st.params.t_min_s = 0.5;
        st.params.t_max_s = 0.6;
        w.restore_session(&st);
        wait(&mut w);
        assert!(w.error().is_some());
    }

    /// E-5: the session keeps the selection, the T range and the Levels flag.
    #[test]
    fn session_round_trip() {
        let mut w = MultitoneWin::new(4, DocId(1), "mt", grid_signal(), Selection::default());
        w.stop();
        let st = MultitoneState {
            sel: Selection {
                time: Some((1000, 9000)),
                freq: Some((300.0, 3600.0)),
            },
            params: MultitoneParams::default().with_br(30.0, 80.0),
            levels: true,
        };
        w.restore_session(&st);
        w.stop();
        let json = serde_json::to_string(&w.session_state()).unwrap();
        let back: MultitoneState = serde_json::from_str(&json).unwrap();
        assert_eq!(back, st);
    }
}
