//! VMW mode of the WaveForm window (V-1…V-5, spec §4.6): raster display of the "keying
//! voltage". SA switches the WF window itself into VMW with `- VMW -` and back with
//! `WaveForm`; this panel is the body of the WF window in that mode.
//!
//! Layout as in SA 6.2.1.8+ (shots item12_6, item203_2):
//! * top row: strobe combo (step 1…1000) · `Y scale - N` (row height 1…10 px) · `As time`
//!   (line time = Δt of the V markers) · `Bright` (non-linear) · `WaveForm` (back to WF) ·
//!   big `TS SS:mmm.uuu.nnn` read-out where a left / right click on a digit adds / subtracts
//!   one unit of that digit (6.0.5.21) · `More ▾` (our extras: fine regulator, straighten by
//!   angle, Auto align, contrast);
//! * the raster with the right scroll bar = shift relative to zero (level offset) and the
//!   bottom scroll bar = navigation in the file;
//! * bottom row: `TS` field (type, Enter) + the extremely non-linear line-time regulator.
//! * Right-drag draws a line along a slanted feature; on release T is corrected so that the
//!   feature becomes vertical (V-4). **Auto align** measures the period from the FFT
//!   autocorrelation in a background job (≈ 1e-7 relative).
//! * The raster is computed in a background job for the visible rows only, `O(pixels)`
//!   whatever the file length (V-5); the old image stays until the new one is ready.

use eframe::egui::{self, Color32, ColorImage, RichText, Sense, Stroke, TextureHandle};
use sa_analysis::fsk::vmw::{self, RasterParams};
use sa_core::Signal;
use sa_jobs::{JobHandle, JobOutcome};

use crate::ui_kit;

/// Raster values and the parameters they were made with.
struct Raster {
    key: RasterParams,
    values: Vec<f32>,
    /// 1 % / 99 % quantiles.
    q: (f32, f32),
}

/// Strobe steps offered in the list (any 1…1000 can be typed).
const STROBES: [u32; 11] = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000];

/// What the WF window must do after the VMW panel was drawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct VmwOut {
    /// `WaveForm` pressed: back to the WF mode.
    pub back: bool,
}

/// Session state of the VMW raster ([`VmwPanel::session_state`]).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct VmwState {
    pub t0: f64,
    pub coarse: f64,
    pub fine: f64,
    pub angle_step: f64,
    pub step: u32,
    pub row_px: u32,
    pub gamma: f32,
    pub offset: f32,
    pub contrast: f32,
    pub start_s: f64,
    pub as_time: bool,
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
    gamma: f32,
    offset: f32,
    contrast: f32,
    start_s: f64,
    /// `As time`: the line time follows the Δt of the V markers.
    as_time: bool,
    job: Option<JobHandle<Raster>>,
    raster: Option<Raster>,
    tex: Option<TextureHandle>,
    tex_key: Option<(RasterParams, u32, u32, u32)>,
    line: Option<(egui::Pos2, egui::Pos2)>,
    status: Option<String>,
    /// Automatic alignment in the background: `(T used, result)`.
    align_job: Option<JobHandle<(f64, Option<vmw::PeriodFit>)>>,
}

impl std::fmt::Debug for VmwPanel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VmwPanel")
            .field("salt", &self.salt)
            .finish_non_exhaustive()
    }
}

impl VmwPanel {
    /// New panel on component `comp` (I/Q: 0 = I, 2 = |z|): T = `t` (the last Δt measured
    /// in WF) or 100 ms, starting at `start` s.
    pub fn new(salt: u64, signal: &Signal, comp: usize, t: Option<f64>, start: f64) -> VmwPanel {
        let sr = signal.info.sample_rate;
        let t0 = t
            .filter(|t| *t * sr > 8.0)
            .unwrap_or_else(|| 0.1f64.min(signal.info.duration_secs() / 4.0).max(16.0 / sr));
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
            gamma: 0.7,
            offset: 0.0,
            contrast: 1.0,
            start_s: start,
            as_time: false,
            job: None,
            raster: None,
            tex: None,
            tex_key: None,
            line: None,
            status: None,
            align_job: None,
        };
        p.set_source(signal, comp);
        p
    }

    /// Settings a session stores (E-5): line time, regulators, strobe, brightness, start.
    pub fn session_state(&self) -> VmwState {
        VmwState {
            t0: self.t0,
            coarse: self.coarse,
            fine: self.fine,
            angle_step: self.angle_step,
            step: self.step,
            row_px: self.row_px,
            gamma: self.gamma,
            offset: self.offset,
            contrast: self.contrast,
            start_s: self.start_s,
            as_time: self.as_time,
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
        self.step = s.step.max(1);
        self.row_px = s.row_px.max(1);
        if s.gamma.is_finite() && s.gamma > 0.0 {
            self.gamma = s.gamma;
        }
        if s.offset.is_finite() {
            self.offset = s.offset;
        }
        if s.contrast.is_finite() && s.contrast > 0.0 {
            self.contrast = s.contrast;
        }
        if fin(s.start_s) && s.start_s >= 0.0 {
            self.start_s = s.start_s;
        }
        self.as_time = s.as_time;
        self.tex_key = None;
        self.raster = None;
    }

    /// Show component `comp` of `signal` (no-op when it is already shown). A real record is
    /// shared without a copy; an I/Q record is converted once, in a cancellable job. The
    /// settings (TS, strobe, brightness …) are kept.
    pub fn set_source(&mut self, signal: &Signal, comp: usize) {
        let comp = if signal.info.kind == sa_core::SignalKind::Real {
            0
        } else {
            comp
        };
        if comp == self.comp {
            return;
        }
        self.comp = comp;
        self.raster = None;
        self.tex_key = None;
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

    /// The WF's V markers changed: TS = their Δt and the raster starts at the first one
    /// (only what is given; the other settings stay).
    pub fn retarget(&mut self, t: Option<f64>, start: Option<f64>) {
        if let Some(t) = t.filter(|t| *t * self.sr > 8.0) {
            self.as_time = false;
            self.set_period(t);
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

    /// Screenshot mode settings (`period` ms, `step`, `rows` px, `start` s, `detune` fraction).
    pub fn apply_kv(&mut self, k: &str, v: &str) {
        let n = v.parse::<f64>().ok();
        match (k, n) {
            ("period", Some(ms)) => self.set_period(ms / 1000.0),
            ("detune", Some(f)) => self.fine = f,
            ("step", Some(s)) => self.step = (s as u32).clamp(1, 1000),
            ("rows" | "row_px", Some(r)) => self.row_px = (r as u32).clamp(1, 10),
            ("start", Some(s)) => self.start_s = s,
            ("align", _) => self.auto_align(),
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
            ui.add_enabled(
                dt.is_some(),
                egui::Checkbox::new(&mut self.as_time, "As time"),
            )
            .on_hover_text("Line time = Δt of the V markers")
            .on_disabled_hover_text("Set the V markers in WaveForm first");
            ui.label(RichText::new("Bright").strong());
            let mut b = 1.0 / self.gamma;
            if ui
                .add(
                    egui::Slider::new(&mut b, 0.33..=5.0)
                        .logarithmic(true)
                        .show_value(false),
                )
                .on_hover_text("Brightness (non-linear)")
                .changed()
            {
                self.gamma = 1.0 / b;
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

    /// Our extras without a place in SA's VMW toolbar.
    fn more_menu(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label("Fine ±0.1 %");
            ui.add(egui::Slider::new(&mut self.fine, -1e-3..=1e-3).show_value(false));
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
        });
        ui.horizontal(|ui| {
            ui.label("Contrast");
            ui.add(egui::Slider::new(&mut self.contrast, 0.2..=5.0).logarithmic(true));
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

    /// Draw the VMW mode; `dt` = Δt of the V markers, `info` = show the overlay.
    pub fn ui(&mut self, ui: &mut egui::Ui, dt: Option<f64>, info: bool) -> VmwOut {
        self.poll();
        let mut out = VmwOut::default();
        if self.as_time
            && let Some(t) = dt
            && (t - self.period()).abs() > 1e-15
        {
            self.set_period(t);
        }
        if dt.is_none() {
            self.as_time = false;
        }
        self.top_row(ui, dt, &mut out);
        let dur = self.len as f64 / self.sr;
        let bottom_h = 26.0 + ui_kit::BAR;
        let avail = ui.available_size();
        let (outer, _) = ui.allocate_exact_size(
            egui::vec2(avail.x.max(200.0), (avail.y - bottom_h).max(120.0)),
            Sense::hover(),
        );
        let rect = egui::Rect::from_min_max(
            outer.min,
            egui::pos2(outer.right() - ui_kit::BAR, outer.bottom() - ui_kit::BAR),
        );
        let resp = ui.interact(
            rect,
            egui::Id::unique(("vmw_canvas", self.salt)),
            Sense::click_and_drag(),
        );
        // Right scroll bar: shift relative to zero (level offset).
        let mut off = f64::from(1.0 - self.offset) / 2.0 * 0.9;
        if ui_kit::scroll_bar_at(
            ui,
            ("vmw_off", self.salt),
            egui::Rect::from_min_max(
                egui::pos2(rect.right(), rect.top()),
                egui::pos2(outer.right(), rect.bottom()),
            ),
            false,
            &mut off,
            0.1,
            1.0,
        ) {
            self.offset = (1.0 - 2.0 * off / 0.9) as f32;
        }
        // Bottom scroll bar: navigation in the file.
        let rows = ((rect.height() / self.row_px as f32) as usize).max(1);
        let page = (rows as f64 * self.period() * f64::from(self.step)).min(dur);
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
            dur,
        ) {
            self.start_s = start;
        }
        self.raster_view(ui, rect, &resp, rows, dur);
        if info {
            let p = ui.painter_at(rect);
            let s = dt.filter(|d| *d > 0.0).map_or(0.0, |d| 1.0 / d);
            let mut lines = vec![
                format!("dT = {}", dt.map_or("0".into(), ui_kit::ts_text)),
                format!("S = {}", crate::plot_util::fmt_freq_upto(s, 4)),
                format!(
                    "TSs = {}",
                    crate::plot_util::fmt_freq_upto(1.0 / self.period(), 6)
                ),
            ];
            if self.complex {
                lines.push(format!("of {}", if self.comp == 0 { "I" } else { "|z|" }));
            }
            crate::info_overlay::paint_lines(&p, rect, &lines);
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
            if ui
                .add(egui::Slider::new(&mut self.coarse, -0.7..=0.7).show_value(false))
                .on_hover_text("Regulation of the line time (non-linear, ×0.5…×2)")
                .changed()
            {
                self.as_time = false;
            }
            if let Some(s) = &self.status {
                ui.label(RichText::new(s).weak().size(11.0));
            }
        });
        out
    }

    fn raster_view(
        &mut self,
        ui: &mut egui::Ui,
        rect: egui::Rect,
        resp: &egui::Response,
        rows: usize,
        dur: f64,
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
        // Wheel / trackpad (U-10): the X axis (one period per row) is fixed, so any scroll
        // moves through the file (rows), inside it; a pinch does nothing.
        let w = crate::plot_util::read_wheel(ui, resp.hovered());
        let page = (rows as f64 * self.period() * f64::from(self.step)).min(dur);
        if w.pan != 0.0 {
            let rows_per = f64::from(-w.pan) / f64::from(self.row_px);
            self.start_s = (self.start_s + rows_per * self.period() * f64::from(self.step))
                .clamp(0.0, (dur - page).max(0.0));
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
        // Cursor (U-14): crosshair over the raster (a right-drag draws the slant line) and
        // while drawing it.
        crate::plot_cursor::apply(
            ui.ctx(),
            resp.hover_pos()
                .map(|_| crate::plot_cursor::PlotHit::Select),
            self.line
                .filter(|_| resp.dragged_by(egui::PointerButton::Secondary))
                .map(|_| crate::plot_cursor::PlotDrag::Select),
        );
        if let Some(p) = resp.hover_pos() {
            let col = f64::from(p.x - rect.left()) / f64::from(rect.width());
            let row = ((p.y - rect.top()) / self.row_px as f32) as usize;
            let t = self.start_s + (row as f64 * f64::from(self.step) + col) * self.period();
            resp.clone().on_hover_text_at_pointer(format!(
                "row {row}, t {t:.6} s  (right-drag along a slant to align)"
            ));
        }
    }
}
