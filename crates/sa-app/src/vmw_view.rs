//! VMW window (V-1…V-5): raster display of the "keying voltage".
//!
//! * Line length T: **As Time** = Δt of the V markers (when the window opens), a non-linear
//!   (logarithmic) coarse regulator ±50 %, a fine regulator ±0.1 % and a numeric field; **by
//!   angle**: ◀ / ▶ straighten a slant of the chosen angle step (30°…0.1°) (V-2).
//! * Stroboscopic step k 1…1000 (rows advance by k·T), row height 2…10 px, non-linear
//!   brightness (γ), level offset and contrast, navigation by the start slider / wheel (V-3).
//! * Right-drag draws a line along a slanted feature; on release T is corrected so that the
//!   feature becomes vertical (V-4). **Auto align** measures the period from the FFT
//!   autocorrelation in a background job (≈ 1e-7 relative).
//! * The raster is computed in a background job for the visible rows only, `O(pixels)`
//!   whatever the file length (V-5); the old image stays until the new one is ready.

use eframe::egui::{self, Color32, ColorImage, RichText, Sense, Stroke, TextureHandle};
use sa_analysis::fsk::vmw::{self, RasterParams};
use sa_core::{DocId, Selection, Signal};
use sa_jobs::{JobHandle, JobOutcome};

/// Raster values and the parameters they were made with.
struct Raster {
    key: RasterParams,
    values: Vec<f32>,
    /// 1 % / 99 % quantiles.
    q: (f32, f32),
}

/// A VMW window.
pub struct VmwWin {
    pub id: u64,
    pub doc: DocId,
    pub title: String,
    pub open: bool,
    x: std::sync::Arc<[f32]>,
    sr: f64,
    /// Base line length (V markers), s.
    t0: f64,
    /// Coarse (log) and fine regulators.
    coarse: f64,
    fine: f64,
    angle_step: f64,
    step: u32,
    row_px: u32,
    gamma: f32,
    offset: f32,
    contrast: f32,
    start_s: f64,
    job: Option<JobHandle<Raster>>,
    raster: Option<Raster>,
    tex: Option<TextureHandle>,
    tex_key: Option<(RasterParams, u32, u32, u32)>,
    line: Option<(egui::Pos2, egui::Pos2)>,
    status: Option<String>,
    /// Automatic alignment in the background: `(T used, result)`.
    align_job: Option<JobHandle<(f64, Option<vmw::PeriodFit>)>>,
}

impl std::fmt::Debug for VmwWin {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VmwWin")
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
}

impl VmwWin {
    /// New window: T = Δt of the V markers (or 100 ms), starting at the first V marker.
    pub fn new(id: u64, doc: DocId, title: &str, signal: &Signal, sel: &Selection) -> VmwWin {
        let sr = signal.info.sample_rate;
        let x: std::sync::Arc<[f32]> = match &signal.samples {
            sa_core::Samples::Real(v) => v.clone(),
            sa_core::Samples::Complex(v) => v.iter().map(|c| c.re).collect::<Vec<_>>().into(),
        };
        let (t0, start) = match sel.time_clamped(signal.info.len) {
            Some((a, b)) if b > a + 8 => ((b - a) as f64 / sr, a as f64 / sr),
            _ => (
                0.1f64.min(signal.info.duration_secs() / 4.0).max(16.0 / sr),
                0.0,
            ),
        };
        VmwWin {
            id,
            doc,
            title: format!("VMW: {title}"),
            open: true,
            x,
            sr,
            t0,
            coarse: 0.0,
            fine: 0.0,
            angle_step: 1.0,
            step: 1,
            row_px: 3,
            gamma: 0.7,
            offset: 0.0,
            contrast: 1.0,
            start_s: start,
            job: None,
            raster: None,
            tex: None,
            tex_key: None,
            line: None,
            status: None,
            align_job: None,
        }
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
        self.job.is_none() && self.align_job.is_none() && self.raster.is_some()
    }

    /// Screenshot mode settings (`period` ms, `step`, `rows` px, `start` s, `detune` fraction).
    pub fn apply_kv(&mut self, k: &str, v: &str) {
        let n = v.parse::<f64>().ok();
        match (k, n) {
            ("period", Some(ms)) => self.set_period(ms / 1000.0),
            ("detune", Some(f)) => self.fine = f,
            ("step", Some(s)) => self.step = (s as u32).clamp(1, 1000),
            ("rows" | "row_px", Some(r)) => self.row_px = (r as u32).clamp(2, 10),
            ("start", Some(s)) => self.start_s = s,
            ("align", _) => self.auto_align(),
            _ => eprintln!("unknown VMW key '{k}'"),
        }
    }

    fn poll(&mut self) {
        if let Some(h) = &mut self.job
            && let Some(o) = h.take_result()
        {
            self.job = None;
            if let JobOutcome::Done(r) = o {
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
                    self.set_period(f.period_s);
                }
                JobOutcome::Done((_, None)) => {
                    self.status = Some("Auto align: no significant period within ±5 % of T".into())
                }
                _ => self.status = None,
            }
        }
    }

    /// Start the automatic alignment (FFT autocorrelation, cancellable job).
    fn auto_align(&mut self) {
        let t = self.period();
        let (x, sr, start, step) = (self.x.clone(), self.sr, self.start_s, self.step);
        self.status = Some("Auto align: measuring…".into());
        self.align_job = Some(sa_jobs::spawn("VMW auto align", move |ctx| {
            let prog = crate::loader::job_progress(ctx, 1.0);
            let r = vmw::measure_period_with(&x, sr, start, t, 200, step, &prog)
                .ok_or(sa_jobs::Cancelled)?;
            Ok((t, r))
        }));
    }

    /// Draw the window.
    pub fn ui(&mut self, ui: &mut egui::Ui) {
        self.poll();
        let dur = self.x.len() as f64 / self.sr;
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("As Time").strong());
            let mut ms = self.period() * 1000.0;
            let sp = ms * 1e-4;
            if ui
                .add(
                    egui::DragValue::new(&mut ms)
                        .speed(sp)
                        .max_decimals(6)
                        .suffix(" ms"),
                )
                .on_hover_text("Line length T")
                .changed()
            {
                self.set_period(ms / 1000.0);
            }
            ui.label("coarse");
            ui.add(egui::Slider::new(&mut self.coarse, -0.7..=0.7).show_value(false))
                .on_hover_text("Non-linear line length regulator (×0.5…×2)");
            ui.label("fine");
            ui.add(egui::Slider::new(&mut self.fine, -1e-3..=1e-3).show_value(false))
                .on_hover_text("Fine regulator ±0.1 %");
            ui.separator();
            ui.label(RichText::new("by angle").strong());
            egui::ComboBox::from_id_salt(("vmw_ang", self.id))
                .width(60.0)
                .selected_text(format!("{}°", self.angle_step))
                .show_ui(ui, |ui| {
                    for a in [30.0, 10.0, 3.0, 1.0, 0.3, 0.1] {
                        ui.selectable_value(&mut self.angle_step, a, format!("{a}°"));
                    }
                });
            let w = self.tex_key.map_or(800.0, |k| k.0.width as f64);
            let k = self.step;
            let rp = f64::from(self.row_px);
            if ui
                .button("◀")
                .on_hover_text("Straighten a slant to the left")
                .clicked()
            {
                let t = vmw::period_from_angle(self.period(), -self.angle_step, rp, w, k);
                self.set_period(t);
            }
            if ui
                .button("▶")
                .on_hover_text("Straighten a slant to the right")
                .clicked()
            {
                let t = vmw::period_from_angle(self.period(), self.angle_step, rp, w, k);
                self.set_period(t);
            }
            if self.align_job.is_some() {
                if ui.button("■ Stop").clicked() {
                    self.align_job = None;
                    self.status = None;
                }
                ui.spinner();
            } else if ui
                .button("Auto align")
                .on_hover_text(
                    "Measure the period of the frame structure near T (autocorrelation of up to \
                     200 rows; a repeating sync word of 5 % of a frame is enough)",
                )
                .clicked()
            {
                self.auto_align();
            }
        });
        ui.horizontal_wrapped(|ui| {
            ui.label("step");
            ui.add(egui::DragValue::new(&mut self.step).range(1..=1000))
                .on_hover_text("Stroboscopic step: rows advance by step × T");
            ui.label("row");
            ui.add(
                egui::DragValue::new(&mut self.row_px)
                    .range(2..=10)
                    .suffix(" px"),
            );
            ui.label("brightness γ");
            ui.add(egui::Slider::new(&mut self.gamma, 0.2..=3.0).logarithmic(true));
            ui.label("offset");
            ui.add(egui::Slider::new(&mut self.offset, -1.0..=1.0));
            ui.label("contrast");
            ui.add(egui::Slider::new(&mut self.contrast, 0.2..=5.0).logarithmic(true));
            ui.label("start");
            ui.add(egui::Slider::new(&mut self.start_s, 0.0..=dur.max(1e-6)).suffix(" s"));
        });
        if let Some(s) = &self.status {
            ui.label(RichText::new(s).weak());
        }
        let avail = ui.available_size();
        let (rect, resp) = ui.allocate_exact_size(
            egui::vec2(avail.x.max(200.0), avail.y.max(120.0)),
            Sense::click_and_drag(),
        );
        let width = (rect.width() as usize).clamp(64, 2048);
        let rows = ((rect.height() / self.row_px as f32) as usize).max(1);
        let key = RasterParams {
            start_s: self.start_s,
            period_s: self.period(),
            step: self.step,
            rows,
            width,
        };
        if self.raster.as_ref().is_none_or(|r| r.key != key) && self.job.is_none() {
            let x = self.x.clone();
            let sr = self.sr;
            self.job = Some(sa_jobs::spawn("VMW raster", move |_ctx| {
                let values = vmw::raster(&x, sr, &key);
                let mut v: Vec<f32> = values.iter().copied().filter(|v| v.is_finite()).collect();
                v.sort_by(f32::total_cmp);
                let q = if v.is_empty() {
                    (0.0, 1.0)
                } else {
                    (v[v.len() / 100], v[(v.len() * 99) / 100])
                };
                Ok(Raster { key, values, q })
            }));
        }
        if resp.hovered() {
            let sc = ui.input(|i| i.smooth_scroll_delta.y);
            if sc != 0.0 {
                let rows_per = f64::from(-sc) / f64::from(self.row_px);
                self.start_s = (self.start_s + rows_per * self.period() * f64::from(self.step))
                    .clamp(0.0, dur);
            }
        }
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0.0, Color32::from_rgb(0, 0, 40));
        if let Some(r) = &self.raster {
            let tk = (
                r.key,
                self.gamma.to_bits(),
                self.offset.to_bits(),
                self.contrast.to_bits(),
            );
            if self.tex_key != Some(tk) {
                let (w, h) = (r.key.width, r.key.rows);
                let span = (r.q.1 - r.q.0).max(1e-12);
                let px: Vec<Color32> = r
                    .values
                    .iter()
                    .map(|&v| {
                        if !v.is_finite() {
                            return Color32::from_rgb(0, 0, 40);
                        }
                        let u = ((v - r.q.0) / span - 0.5) * self.contrast + 0.5 + self.offset;
                        let g = (u.clamp(0.0, 1.0).powf(self.gamma) * 255.0) as u8;
                        Color32::from_gray(g)
                    })
                    .collect();
                let img = ColorImage::new([w, h], px);
                self.tex = Some(ui.ctx().load_texture(
                    format!("vmw{}", self.id),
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
        if self.job.is_some() {
            painter.text(
                rect.right_top() + egui::vec2(-8.0, 8.0),
                egui::Align2::RIGHT_TOP,
                "computing…",
                egui::FontId::proportional(12.0),
                Color32::LIGHT_GRAY,
            );
        }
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
                    "Slant {:.2}°: T {:.6} → {:.6} ms",
                    (dx / dy).atan().to_degrees(),
                    self.period() * 1000.0,
                    t * 1000.0
                ));
                self.set_period(t);
            }
        }
        if let Some(p) = resp.hover_pos() {
            let col = f64::from(p.x - rect.left()) / f64::from(rect.width());
            let row = ((p.y - rect.top()) / self.row_px as f32) as usize;
            let t = self.start_s + (row as f64 * f64::from(self.step) + col) * self.period();
            resp.on_hover_text_at_pointer(format!(
                "row {row}, t {:.6} s  (right-drag along a slant to align, V-4)",
                t
            ));
        }
    }
}
