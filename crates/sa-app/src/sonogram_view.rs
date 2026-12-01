//! The sonogram window body: upper toolbar (S-1..S-6, S-8), GPU sonogram with axes and
//! V/H markers (S-7, M-1), time scroll bar, info fields A–G (M-2), cursor readout (M-3), the
//! lower panel with SA's functions 1–25 in SA's order (T-1..T-22, G-6; see
//! [`SonogramView::sa_toolbar`]), the extra functions that SA's panel lacks, and the context
//! menu (C-1..C-4).
//!
//! Mouse scheme: see [`crate::markers`] (also shown as a hint line under the toolbar).
//! Wheel / two-finger scroll → pan time; Cmd/Ctrl+wheel or pinch → zoom time;
//! Alt/Option+wheel or Alt+pinch → zoom frequency.

use eframe::egui::{
    self, Align2, Color32, CursorIcon, FontId, Id, PointerButton, Rect, RichText, Sense, Stroke,
    pos2, vec2,
};
use sa_analysis::{OpKind, Operation, SonogramModel};
use sa_core::format::{
    InfoFields, format_hz, format_mmss, freq_tick_label, nice_ticks, time_tick_label, time_ticks,
};
use sa_core::{Selection, Signal, SignalInfo, SignalParams};
use sa_dsp::{MAX_FFT_SIZE, MIN_FFT_SIZE, StftParams, WindowKind};
use sa_render::{BACKGROUND, LevelMap, Palette};

use crate::markers::{self, Drag, LinePos, Zone};
use crate::overview::Overview;
use crate::view_state::{Range, ViewState};

/// Width of the frequency axis gutter.
const AXIS_W: f32 = 70.0;
/// Height of the time axis gutter.
const AXIS_H: f32 = 18.0;
/// Height of the waveform strip.
const WAVE_H: f32 = 70.0;

const V_COLOR: Color32 = Color32::from_rgb(255, 255, 255);
const H_COLOR: Color32 = Color32::from_rgb(255, 110, 255);

/// Something the user asked for that the app has to carry out (jobs, dialogs, audio).
#[derive(Debug, Clone, PartialEq)]
pub enum ViewAction {
    /// Run a signal-preparation operation on this window (result in a new window).
    Op(Operation),
    /// Save the signal (E-1, C-1).
    SaveAs,
    /// Play the V fragment or the whole signal (T-2).
    Play,
    /// Stop playback.
    StopPlay,
    /// Stop the current process (G-6, lower-panel function 5): cancels the running jobs.
    StopJobs,
    /// Run an operation from the WaveForm window: the result opens as a WF window.
    OpWave(Operation),
    /// Open the WaveForm window of this document (C-2).
    OpenWave,
    /// Open a Spectrum window of the V fragment (SP-1).
    Spectrum,
    /// Measurement of Freq on the V × H selection (C-3).
    MeasureFreq,
    /// ADP: estimate Br from the V × H selection (B-2).
    Adp,
    /// CCF of the V fragment drawn over the signal in the WF window (T-22, W-7).
    Ccf,
    /// Show the sonogram of a document whose window shows the WaveForm.
    ShowSonogram,
    /// Open a PhasePlane window on the V × H selection (P-1).
    PhasePlane,
    /// Open the Harmonics (X^N) window on the V × H selection (H-1).
    Harmonics,
    /// Open the AOF window on the V × H selection (A-1).
    Aof,
    /// Open an FSK-2 / MFSK demodulator on the V fragment (W-6); `levels` 0 → n-Ary or 4;
    /// `markers` on the extreme levels.
    FskDemod {
        levels: u32,
        markers: Option<(f64, f64)>,
    },
    /// Open the VMW raster window (V-1).
    Vmw,
    /// Open the OFDM window on the V × H selection (O-1…O-36).
    Ofdm,
    /// Set n-Ary and shift of the document (Count freqs / AOF).
    SetGrid(u32, Option<f64>),
}

/// Initial sonogram settings from the command line (mainly for `--screenshot`).
#[derive(Debug, Clone, Default)]
pub struct StartupView {
    pub fft_size: Option<usize>,
    pub hop: Option<usize>,
    pub window: Option<WindowKind>,
    pub palette: Option<Palette>,
    pub alc: bool,
    pub show_waveform: bool,
    pub image_db: Option<f32>,
    /// Fixed Top level (dB); `None` → automatic level.
    pub top_db: Option<f32>,
    /// Zoom to this time range (s).
    pub view_time: Option<(f64, f64)>,
    /// Zoom to this frequency range (Hz).
    pub view_freq: Option<(f64, f64)>,
}

/// Sonogram state of one document window.
pub struct SonogramView {
    model: SonogramModel,
    model_id: u64,
    info: SignalInfo,
    // Upper toolbar.
    fft_size: usize,
    hop: usize,
    /// `Some(k)`: Shear follows SizeFFT / k ("Size", "Size/2", "Size/4").
    hop_ratio: Option<usize>,
    window: WindowKind,
    beta: f64,
    pub map: LevelMap,
    pub palette: Palette,
    pub view: ViewState,
    show_waveform: bool,
    /// Markers hidden by a double-click.
    stash: Option<Selection>,
    drag: Option<Drag>,
    /// Exact tiles missing in the last frame (0 = the image is complete).
    missing: usize,
    total: usize,
    /// Cursor readout text.
    readout: Option<String>,
    /// Field 24 of the lower panel: new sample rate for Resample (23, T-19) or Δf for Shift
    /// spectrum (25, T-20); fractional values allowed.
    field24: f64,
    /// Automatic Top level from the visible tiles (S-3, see `sa_analysis::levels`).
    pub auto_level: bool,
    /// View and STFT parameters of the last automatic level; `pending`: recompute once the
    /// tiles of the current view are complete.
    level_key: Option<(Range, StftParams, u32)>,
    level_pending: bool,
    /// Input time (s) when `level_key` last changed (debounce while panning / zooming).
    level_key_time: f64,
    /// An automatic level has been computed at least once.
    level_done: bool,
    /// Height of everything below the plot in the last frame (layout).
    bottom_h: f32,
    /// Edge (transition width) of the band operations in Hz; `None` → automatic,
    /// 2 × the current sonogram bin width (`2·sr/SizeFFT`).
    edge_hz: Option<f64>,
    /// Set by the app: this window's signal is playing.
    pub playing: bool,
    /// Correct Br: nominal rate; `None` → the standard rate nearest to the document's Br.
    nominal_br: Option<f64>,
}

impl std::fmt::Debug for SonogramView {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SonogramView")
            .field("model_id", &self.model_id)
            .finish_non_exhaustive()
    }
}

impl SonogramView {
    /// Create the view and its model for a signal.
    pub fn new(
        model_id: u64,
        samples: sa_core::Samples,
        info: SignalInfo,
        ctx: &egui::Context,
    ) -> Self {
        let params = StftParams::default();
        let model = SonogramModel::new(samples, info.sample_rate, params)
            .expect("default STFT parameters are valid");
        let ctx = ctx.clone();
        model.set_notify(move || ctx.request_repaint());
        let layout = model.layout();
        let view = ViewState::new(
            info.duration_secs(),
            info.sample_rate,
            layout.full_freq_range(),
        );
        SonogramView {
            model,
            model_id,
            fft_size: params.fft_size,
            hop: params.hop,
            hop_ratio: Some(1),
            window: params.window,
            beta: 8.0,
            map: LevelMap::default(),
            palette: Palette::default(),
            view,
            show_waveform: false,
            stash: None,
            drag: None,
            missing: 0,
            total: 0,
            readout: None,
            field24: info.sample_rate,
            auto_level: true,
            level_key: None,
            level_pending: false,
            level_key_time: 0.0,
            level_done: false,
            bottom_h: 150.0,
            edge_hz: None,
            playing: false,
            nominal_br: None,
            info,
        }
    }

    /// `true` once every visible tile of the current parameters is computed (screenshot mode).
    pub fn is_settled(&self) -> bool {
        // An empty signal (0 samples) has no tiles to wait for.
        self.info.len == 0 || (self.missing == 0 && self.total > 0 && !self.model.is_busy())
    }

    /// `true` while tiles for the visible range are being computed.
    pub fn is_computing(&self) -> bool {
        self.missing > 0 && !self.model.is_stopped()
    }

    fn sr(&self) -> f64 {
        self.info.sample_rate
    }

    /// Apply initial settings (screenshot / command-line mode).
    pub fn apply_startup(&mut self, st: &StartupView) {
        if let Some(n) = st.fft_size {
            self.fft_size = n;
        }
        if let Some(h) = st.hop {
            self.hop = h;
            self.hop_ratio = None;
        }
        if let Some(w) = st.window {
            if let WindowKind::Kaiser { beta } = w {
                self.beta = beta;
            }
            self.window = w;
        }
        if let Some(p) = st.palette {
            self.palette = p;
        }
        self.map.alc |= st.alc;
        self.show_waveform |= st.show_waveform;
        if let Some(i) = st.image_db {
            self.map.range_db = i;
        }
        if let Some(t) = st.top_db {
            self.map.top_db = t;
            self.auto_level = false;
        }
        if let Some((a, b)) = st.view_time {
            self.view.zoom_to_selection(
                &Selection::default().with_time(
                    (a.max(0.0) * self.sr()) as usize,
                    (b.max(0.0) * self.sr()) as usize,
                ),
                self.sr(),
            );
        }
        if let Some((lo, hi)) = st.view_freq {
            self.view.set_freq(lo, hi);
        }
        if let Err(e) = self.model.set_params(self.params()) {
            eprintln!("invalid sonogram parameters ({e}); using the defaults");
            let d = StftParams::default();
            self.fft_size = d.fft_size;
            self.hop = d.hop;
            self.hop_ratio = Some(1);
            // Keep the toolbar and the model in sync (defaults are always valid).
            let _ = self.model.set_params(self.params());
        }
    }

    fn params(&self) -> StftParams {
        StftParams {
            fft_size: self.fft_size,
            hop: self.hop.max(1),
            window: match self.window {
                WindowKind::Kaiser { .. } => WindowKind::Kaiser { beta: self.beta },
                w => w,
            },
        }
    }

    /// Draw the whole window body; returns the actions the user triggered. `busy`: label and
    /// progress of the current background process, for the process indicator (function 4).
    #[allow(clippy::too_many_arguments)]
    pub fn ui(
        &mut self,
        ui: &mut egui::Ui,
        sel: &mut Selection,
        signal: &Signal,
        params: &SignalParams,
        overview: &Overview,
        render_ok: bool,
        busy: Option<(&str, f32)>,
    ) -> Vec<ViewAction> {
        let mut actions = Vec::new();
        let before = (self.view.r, self.params());
        self.upper_toolbar(ui);
        ui.add_space(2.0);

        // Everything below the plot (measured in the last frame) keeps its height.
        let avail = ui.available_size();
        let plot_h = (avail.y - self.bottom_h).max(120.0);
        let (outer, _) = ui.allocate_exact_size(vec2(avail.x.max(200.0), plot_h), Sense::hover());
        let plot = Rect::from_min_max(
            pos2(outer.left() + AXIS_W, outer.top()),
            pos2(outer.right(), outer.bottom() - AXIS_H),
        );
        let faxis = Rect::from_min_max(outer.left_top(), pos2(plot.left(), plot.bottom()));
        let taxis = Rect::from_min_max(pos2(plot.left(), plot.bottom()), outer.right_bottom());

        let correct_br = self.correct_br_op(signal, sel, params);
        self.handle_input(ui, plot, faxis, taxis, sel, &correct_br, &mut actions);
        self.paint_plot(ui, plot, render_ok);
        self.paint_markers(ui, plot, sel);
        self.paint_axes(ui, plot, faxis, taxis);
        if self.show_waveform {
            ui.add_space(2.0);
            let (r, _) = ui.allocate_exact_size(vec2(avail.x, WAVE_H - 2.0), Sense::hover());
            let r = Rect::from_min_max(pos2(plot.left(), r.top()), r.right_bottom());
            self.paint_waveform(ui, r, overview);
        }
        self.scrollbar(ui, plot);
        self.info_row(ui, sel);
        self.sa_toolbar(ui, sel, signal, busy, &mut actions);
        self.extra_toolbar(ui, sel, signal, &correct_br, &mut actions);
        self.bottom_h =
            (ui.cursor().top() - outer.bottom() + ui.spacing().item_spacing.y).max(40.0);

        // Parameter changes start a new generation; any change resumes a stopped computation.
        let params = self.params();
        if params != before.1 {
            if let Err(e) = self.model.set_params(params) {
                // Should not happen: the toolbar only offers valid values.
                eprintln!("invalid sonogram parameters: {e}");
            }
            self.model.resume();
        } else if self.view.r != before.0 {
            self.model.resume();
        }
        actions
    }

    /// Automatic Top level (S-3): recomputed from the visible tiles when the view or the STFT
    /// parameters changed — at once for the first image, otherwise once the new view's tiles
    /// are complete — with hysteresis, so it never flickers per frame.
    fn update_auto_level(
        &mut self,
        ui: &egui::Ui,
        tiles: &[std::sync::Arc<sa_analysis::Tile>],
        missing: usize,
    ) {
        if !self.auto_level || self.map.alc {
            return;
        }
        let now = ui.input(|i| i.time);
        let key = (self.view.r, self.params(), self.map.range_db.to_bits());
        if self.level_key != Some(key) {
            self.level_key = Some(key);
            self.level_key_time = now;
            self.level_pending = true;
        }
        let stable = now - self.level_key_time;
        let dragging = self.drag.is_some();
        match level_due(
            self.level_done,
            self.level_pending,
            missing,
            stable,
            dragging,
        ) {
            LevelDue::No => return,
            LevelDue::Later => {
                ui.ctx()
                    .request_repaint_after(std::time::Duration::from_secs_f64(LEVEL_SETTLE_S));
                return;
            }
            LevelDue::Now => {}
        }
        let r = self.view.r;
        if let Some(st) = sa_analysis::levels::level_stats(tiles, r.t0, r.t1, r.f_lo, r.f_hi) {
            let top = sa_analysis::levels::auto_top_db(&st, self.map.range_db);
            let cur = self.level_done.then_some(self.map.top_db);
            self.map.top_db = sa_analysis::levels::with_hysteresis(cur, top);
            self.level_done = true;
            // A partial first image is refined once complete.
            self.level_pending = missing > 0;
        }
    }

    /// The Correction of BR operation (C-4) for the document's Br and the nominal rate, and
    /// whether it can run.
    fn correct_br_op(
        &self,
        signal: &Signal,
        sel: &Selection,
        params: &SignalParams,
    ) -> (Operation, f64, Result<(), String>) {
        let measured = params.baud_rate.map(|b| b.value);
        let nominal = self
            .nominal_br
            .unwrap_or_else(|| measured.map_or(2400.0, sa_analysis::measure::nearest_standard_br));
        let mut op = Operation::new(OpKind::CorrectBr);
        op.params.br_measured = measured;
        op.params.br_nominal = Some(nominal);
        let check = if measured.is_none() {
            Err(
                "set the measured Br first (ADP or Measurement of Freq → Set as Br, or type it \
                 in the Params bar)"
                    .to_string(),
            )
        } else {
            op.check(signal, sel)
        };
        (op, nominal, check)
    }

    fn upper_toolbar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.label("SizeFFT");
            egui::ComboBox::from_id_salt(("fft", self.model_id))
                .width(70.0)
                .selected_text(self.fft_size.to_string())
                .show_ui(ui, |ui| {
                    let mut n = MIN_FFT_SIZE;
                    while n <= MAX_FFT_SIZE {
                        ui.selectable_value(&mut self.fft_size, n, n.to_string());
                        n *= 2;
                    }
                });
            if let Some(k) = self.hop_ratio {
                self.hop = (self.fft_size / k).max(1);
            }
            ui.separator();
            ui.label("Shear");
            let r = ui.add(
                egui::DragValue::new(&mut self.hop)
                    .range(1..=MAX_FFT_SIZE * 4)
                    .speed(4.0),
            );
            if r.changed() {
                self.hop_ratio = None;
            }
            for (k, label) in [(1, "Size"), (2, "Size/2"), (4, "Size/4")] {
                if ui
                    .selectable_label(self.hop_ratio == Some(k), label)
                    .clicked()
                {
                    self.hop_ratio = Some(k);
                    self.hop = (self.fft_size / k).max(1);
                }
            }
            ui.separator();
            ui.label("Image");
            ui.add(
                egui::DragValue::new(&mut self.map.range_db)
                    .range(5.0..=200.0)
                    .speed(0.5)
                    .suffix(" dB"),
            )
            .on_hover_text(
                "Dynamic range: levels below Top − Image are drawn with the lowest colour",
            );
            ui.label("Top");
            let r = ui
                .add_enabled(
                    !self.map.alc,
                    egui::DragValue::new(&mut self.map.top_db)
                        .range(-250.0..=50.0)
                        .speed(0.5)
                        .max_decimals(1)
                        .suffix(" dB"),
                )
                .on_hover_text(
                    "Level drawn with the top colour. Editing it switches the automatic level off.",
                );
            if r.changed() {
                self.auto_level = false;
            }
            if ui
                .add_enabled(
                    !self.map.alc,
                    egui::Button::selectable(self.auto_level, "auto"),
                )
                .on_hover_text(
                    "Automatic level: Top = 99.5th percentile of the visible sonogram + 5 dB, \
                     kept between median + 35 dB and median + Image − 6 dB (the noise floor is \
                     never black); recomputed when the view or Image changes; bottom = \
                     Top − Image",
                )
                .clicked()
            {
                self.auto_level = !self.auto_level;
                self.level_key = None;
                self.level_done = false;
            }
            ui.separator();
            ui.label("WinF");
            egui::ComboBox::from_id_salt(("win", self.model_id))
                .width(110.0)
                .selected_text(self.window.name())
                .show_ui(ui, |ui| {
                    for w in WindowKind::ALL {
                        if ui
                            .selectable_label(self.window.same_kind(w), w.name())
                            .clicked()
                        {
                            self.window = w;
                        }
                    }
                });
            if matches!(self.window, WindowKind::Kaiser { .. }) {
                ui.label("β");
                ui.add(
                    egui::DragValue::new(&mut self.beta)
                        .range(0.0..=30.0)
                        .speed(0.05)
                        .max_decimals(2),
                );
            }
            ui.separator();
            let (full_lo, full_hi) = self.view.full_freq();
            let (lo_changed, hi_changed) = self.view.freq_changed();
            let mut lo = self.view.r.f_lo;
            let mut hi = self.view.r.f_hi;
            let speed = (full_hi - full_lo) / 1000.0;
            ui.label("Fmin");
            let r1 = highlighted(ui, lo_changed, |ui| {
                ui.add(
                    egui::DragValue::new(&mut lo)
                        .range(full_lo..=full_hi)
                        .speed(speed)
                        .max_decimals(1)
                        .suffix(" Hz"),
                )
            });
            ui.label("Fmax");
            let r2 = highlighted(ui, hi_changed, |ui| {
                ui.add(
                    egui::DragValue::new(&mut hi)
                        .range(full_lo..=full_hi)
                        .speed(speed)
                        .max_decimals(1)
                        .suffix(" Hz"),
                )
            });
            if r1.changed() || r2.changed() {
                self.view.set_freq(lo, hi);
            }
            ui.separator();
            ui.toggle_value(&mut self.map.alc, "ALC")
                .on_hover_text("Normalize every FFT block by its strongest component");
            egui::ComboBox::from_id_salt(("pal", self.model_id))
                .width(80.0)
                .selected_text(self.palette.name())
                .show_ui(ui, |ui| {
                    for p in Palette::ALL {
                        ui.selectable_value(&mut self.palette, p, p.name());
                    }
                });
        });
    }

    fn x_to_t(&self, plot: Rect, x: f32) -> f64 {
        let r = &self.view.r;
        r.t0 + f64::from((x - plot.left()) / plot.width().max(1.0)) * (r.t1 - r.t0)
    }

    fn t_to_x(&self, plot: Rect, t: f64) -> f32 {
        let r = &self.view.r;
        plot.left() + ((t - r.t0) / (r.t1 - r.t0)) as f32 * plot.width()
    }

    fn y_to_f(&self, plot: Rect, y: f32) -> f64 {
        let r = &self.view.r;
        r.f_hi - f64::from((y - plot.top()) / plot.height().max(1.0)) * (r.f_hi - r.f_lo)
    }

    fn f_to_y(&self, plot: Rect, f: f64) -> f32 {
        let r = &self.view.r;
        plot.top() + ((r.f_hi - f) / (r.f_hi - r.f_lo)) as f32 * plot.height()
    }

    fn t_to_sample(&self, t: f64) -> usize {
        (t * self.sr()).round().clamp(0.0, self.info.len as f64) as usize
    }

    fn clamp_f(&self, f: f64) -> f64 {
        let (lo, hi) = self.view.full_freq();
        f.clamp(lo, hi)
    }

    /// Screen positions of the marker lines (for hit-testing).
    fn line_pos(&self, plot: Rect, sel: &Selection) -> LinePos {
        LinePos {
            v: sel.time.map(|(s, e)| {
                (
                    self.t_to_x(plot, s as f64 / self.sr()),
                    self.t_to_x(plot, e as f64 / self.sr()),
                )
            }),
            h: sel
                .freq
                .map(|(lo, hi)| (self.f_to_y(plot, lo), self.f_to_y(plot, hi))),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_input(
        &mut self,
        ui: &mut egui::Ui,
        plot: Rect,
        faxis: Rect,
        taxis: Rect,
        sel: &mut Selection,
        correct_br: &(Operation, f64, Result<(), String>),
        actions: &mut Vec<ViewAction>,
    ) {
        let id = Id::unique(("sonogram", self.model_id));
        let resp = ui.interact(plot, id.with("plot"), Sense::click_and_drag());
        // Context menu (C-1..C-4): right click without dragging.
        resp.context_menu(|ui| self.context_menu(ui, sel, correct_br, actions));
        let fresp = ui.interact(faxis, id.with("faxis"), Sense::drag());
        let tresp = ui.interact(taxis, id.with("taxis"), Sense::drag());

        // Hover: cursor readout and marker pick cursor.
        self.readout = None;
        let lines = self.line_pos(plot, sel);
        let hover = resp.hover_pos();
        if let Some(p) = hover {
            let t = self.x_to_t(plot, p.x);
            let f = self.y_to_f(plot, p.y);
            let level = self
                .model
                .level_at(t, f)
                .map(|l| format!("{l:.1} dB"))
                .unwrap_or_else(|| "-".into());
            self.readout = Some(format!(
                "t {}   f {}   level {}",
                format_mmss(t),
                format_hz(f, 1),
                level
            ));
        }
        // Cursor: resize over a marker line (and while dragging one), crosshair elsewhere.
        let cursor = match self.drag {
            Some(Drag::V(_)) => Some(CursorIcon::ResizeHorizontal),
            Some(Drag::H(_)) => Some(CursorIcon::ResizeVertical),
            Some(Drag::Rect(..)) => Some(CursorIcon::Crosshair),
            Some(Drag::Pan) => Some(CursorIcon::Grabbing),
            Some(Drag::Thumb(_)) => None,
            None => hover.map(
                |p| match markers::hit_test(&lines, p.x, p.y, markers::PICK_PX) {
                    Some(l) if l.is_v() => CursorIcon::ResizeHorizontal,
                    Some(_) => CursorIcon::ResizeVertical,
                    None => CursorIcon::Crosshair,
                },
            ),
        };
        if fresp.hovered() && self.drag.is_none() {
            ui.ctx().set_cursor_icon(CursorIcon::ResizeVertical);
        } else if tresp.hovered() && self.drag.is_none() {
            ui.ctx().set_cursor_icon(CursorIcon::ResizeHorizontal);
        } else if let Some(c) = cursor
            && (hover.is_some() || self.drag.is_some())
        {
            ui.ctx().set_cursor_icon(c);
        }

        // Wheel / trackpad / pinch.
        if resp.hovered()
            && let Some(p) = hover
        {
            let (scroll, zoom, alt) =
                ui.input(|i| (i.smooth_scroll_delta, i.zoom_delta(), i.modifiers.alt));
            if alt {
                let factor = f64::from(zoom) * (f64::from(scroll.y + scroll.x) * 0.003).exp();
                if (factor - 1.0).abs() > 1e-6 {
                    let f = self.y_to_f(plot, p.y);
                    self.view.zoom_freq(factor, f);
                }
            } else {
                if (zoom - 1.0).abs() > 1e-6 {
                    let t = self.x_to_t(plot, p.x);
                    self.view.zoom_time(f64::from(zoom), t);
                }
                let d = scroll.x + scroll.y;
                if d.abs() > 0.0 {
                    let dt = -f64::from(d / plot.width().max(1.0)) * self.view.span_t();
                    self.view.pan_time(dt);
                }
            }
        }

        // Drag start: the press position decides (egui reports the drag only after the
        // pointer moved a few points, which could already be off the grabbed line).
        let (press, mods) = ui.input(|i| {
            (
                i.pointer.press_origin(),
                markers::Mods {
                    shift: i.modifiers.shift,
                    command: i.modifiers.command,
                },
            )
        });
        let started = [
            (&resp, Zone::Plot),
            (&fresp, Zone::FreqAxis),
            (&tresp, Zone::TimeAxis),
        ]
        .into_iter()
        .find_map(|(r, z)| {
            let button = if r.drag_started_by(PointerButton::Primary) {
                markers::Button::Primary
            } else if r.drag_started_by(PointerButton::Secondary) {
                markers::Button::Secondary
            } else if r.drag_started_by(PointerButton::Middle) {
                markers::Button::Middle
            } else {
                return None;
            };
            let p = press.or_else(|| r.interact_pointer_pos())?;
            Some((z, button, p))
        });
        if let Some((zone, button, p)) = started {
            let hit = (zone == Zone::Plot)
                .then(|| markers::hit_test(&lines, p.x, p.y, markers::PICK_PX))
                .flatten();
            let s = self.t_to_sample(self.x_to_t(plot, p.x));
            let f = self.clamp_f(self.y_to_f(plot, p.y));
            let d = markers::begin(sel, zone, hit, button, mods, s, f);
            if d != Drag::Pan {
                self.stash = None;
            }
            self.drag = Some(d);
        }

        // Drag update.
        let pointer = ui.input(|i| i.pointer.interact_pos());
        let delta = ui.input(|i| i.pointer.delta());
        let dragging = resp.dragged() || fresp.dragged() || tresp.dragged();
        if let (Some(d), Some(p), true) = (self.drag, pointer, dragging) {
            match d {
                Drag::Pan => {
                    let dt = -f64::from(delta.x / plot.width().max(1.0)) * self.view.span_t();
                    self.view.pan_time(dt);
                }
                Drag::Thumb(_) => {}
                _ => {
                    let s = self.t_to_sample(self.x_to_t(plot, p.x));
                    let f = self.clamp_f(self.y_to_f(plot, p.y));
                    *sel = markers::update(d, *sel, s, f);
                }
            }
        }
        if resp.drag_stopped() || fresp.drag_stopped() || tresp.drag_stopped() {
            self.drag = None;
        }

        // Double-click: markers off / back on (M-1).
        if resp.double_clicked() {
            markers::toggle(sel, &mut self.stash);
        }
    }

    /// Context menu of the sonogram (C-1 Save As, C-2 WaveForm, C-3 Measurement of Freq,
    /// C-4 Correction of BR, plus shortcuts to the selection functions).
    fn context_menu(
        &self,
        ui: &mut egui::Ui,
        sel: &Selection,
        correct_br: &(Operation, f64, Result<(), String>),
        actions: &mut Vec<ViewAction>,
    ) {
        let mut item = |ui: &mut egui::Ui, label: &str, tip: &str, ok: Result<(), String>, a| {
            let r = ui
                .add_enabled(ok.is_ok(), egui::Button::new(label))
                .on_hover_text(tip);
            let r = match &ok {
                Err(m) => r.on_disabled_hover_text(format!("{tip}\n\nUnavailable: {m}")),
                Ok(()) => r,
            };
            if r.clicked() {
                actions.push(a);
                ui.close();
            }
        };
        let need_v = || {
            sel.time
                .map(|_| ())
                .ok_or_else(|| "set the V markers first".to_string())
        };
        let need_vh = || {
            (sel.time.is_some() && sel.freq.is_some())
                .then_some(())
                .ok_or_else(|| "set the V and H markers first".to_string())
        };
        item(
            ui,
            "Save As…",
            "Save the signal of this window as WAV or RAW",
            Ok(()),
            ViewAction::SaveAs,
        );
        item(
            ui,
            "WaveForm",
            "Open the WaveForm (WF) window, zoomed to the V fragment if set",
            Ok(()),
            ViewAction::OpenWave,
        );
        item(
            ui,
            "Measurement of Freq",
            "Precise frequency of the strongest line in the V × H selection",
            Ok(()),
            ViewAction::MeasureFreq,
        );
        let (op, nominal, check) = correct_br;
        item(
            ui,
            "Correction of BR",
            &format!(
                "{}\n\nNominal: {nominal} Bd (change it in the lower panel).",
                OpKind::CorrectBr.tooltip()
            ),
            check.clone(),
            ViewAction::Op(*op),
        );
        ui.separator();
        item(
            ui,
            "Spectrum",
            "Averaged spectrum of the V fragment",
            Ok(()),
            ViewAction::Spectrum,
        );
        item(
            ui,
            "Harmonics (X^N)",
            "Involution X^N of the V × H selection",
            need_vh(),
            ViewAction::Harmonics,
        );
        item(
            ui,
            "PhasePlane",
            "PSK/QAM demodulator on the V × H selection",
            need_vh(),
            ViewAction::PhasePlane,
        );
        item(
            ui,
            "AOF",
            "Approximation by one frequency of the V × H selection",
            need_vh(),
            ViewAction::Aof,
        );
        item(
            ui,
            "OFDM",
            "OFDM module on the V × H selection: Find CT, ADP, Calculator K, channels",
            need_vh(),
            ViewAction::Ofdm,
        );
        item(
            ui,
            "Copy fragment",
            OpKind::Copy.tooltip(),
            need_v(),
            ViewAction::Op(Operation::new(OpKind::Copy)),
        );
        let (label, a) = if self.playing {
            ("Stop playback", ViewAction::StopPlay)
        } else {
            ("Play", ViewAction::Play)
        };
        item(
            ui,
            label,
            "Play the V fragment (or the whole signal)",
            Ok(()),
            a,
        );
    }

    fn paint_plot(&mut self, ui: &egui::Ui, plot: Rect, render_ok: bool) {
        let painter = ui.painter_at(plot);
        let [r, g, b, _] = BACKGROUND;
        painter.rect_filled(plot, 0.0, Color32::from_rgb(r, g, b));
        let ppp = ui.ctx().pixels_per_point();
        let width_px = plot.width() * ppp;
        let v = self.view.r;
        let height_px = plot.height() * ppp;
        let tiles = self
            .model
            .tiles_for_view_2d(v.t0, v.t1, width_px, v.f_lo, v.f_hi, height_px);
        self.missing = tiles.missing;
        self.total = tiles.total;
        self.update_auto_level(ui, &tiles.tiles, tiles.missing);
        if render_ok && !tiles.tiles.is_empty() {
            painter.add(egui_wgpu::Callback::new_paint_callback(
                plot,
                sa_render::gpu::SonogramCallback {
                    model_id: self.model_id,
                    tiles: tiles.tiles,
                    t0: v.t0,
                    t1: v.t1,
                    f_lo: v.f_lo,
                    f_hi: v.f_hi,
                    size_px: [plot.width() * ppp, plot.height() * ppp],
                    map: self.map,
                    palette: self.palette,
                    frame: ui.ctx().cumulative_frame_nr(),
                },
            ));
        }
        if !render_ok {
            painter.text(
                plot.center(),
                Align2::CENTER_CENTER,
                "GPU rendering is not available",
                FontId::proportional(16.0),
                Color32::LIGHT_RED,
            );
        }
        // File bounds.
        for t in [0.0, self.view.duration()] {
            let x = self.t_to_x(plot, t);
            if x > plot.left() + 1.0 && x < plot.right() - 1.0 {
                painter.line_segment(
                    [pos2(x, plot.top()), pos2(x, plot.bottom())],
                    Stroke::new(1.0, Color32::from_rgb(70, 90, 160)),
                );
            }
        }
    }

    fn paint_markers(&self, ui: &egui::Ui, plot: Rect, sel: &Selection) {
        let painter = ui.painter_at(plot);
        let stroke_v = Stroke::new(1.0, V_COLOR);
        let stroke_h = Stroke::new(1.5, H_COLOR);
        if let Some((s, e)) = sel.time {
            let xs = self.t_to_x(plot, s as f64 / self.sr());
            let xe = self.t_to_x(plot, e as f64 / self.sr());
            let band = Rect::from_x_y_ranges(xs.min(xe)..=xs.max(xe), plot.y_range());
            painter.rect_filled(band, 0.0, Color32::from_white_alpha(18));
            for x in [xs, xe] {
                painter.line_segment([pos2(x, plot.top()), pos2(x, plot.bottom())], stroke_v);
                // Handle: small triangle at the top.
                painter.add(egui::Shape::convex_polygon(
                    vec![
                        pos2(x - 5.0, plot.top()),
                        pos2(x + 5.0, plot.top()),
                        pos2(x, plot.top() + 8.0),
                    ],
                    V_COLOR,
                    Stroke::NONE,
                ));
            }
        }
        if let Some((lo, hi)) = sel.freq {
            let ylo = self.f_to_y(plot, lo);
            let yhi = self.f_to_y(plot, hi);
            if sel.time.is_none() {
                let band = Rect::from_x_y_ranges(plot.x_range(), yhi.min(ylo)..=yhi.max(ylo));
                painter.rect_filled(band, 0.0, Color32::from_white_alpha(14));
            }
            for y in [ylo, yhi] {
                painter.line_segment([pos2(plot.left(), y), pos2(plot.right(), y)], stroke_h);
                painter.add(egui::Shape::convex_polygon(
                    vec![
                        pos2(plot.left(), y - 5.0),
                        pos2(plot.left(), y + 5.0),
                        pos2(plot.left() + 8.0, y),
                    ],
                    H_COLOR,
                    Stroke::NONE,
                ));
            }
        }
    }

    fn paint_axes(&self, ui: &egui::Ui, plot: Rect, faxis: Rect, taxis: Rect) {
        let painter = ui.painter();
        let text_color = ui.visuals().text_color();
        let tick = Stroke::new(1.0, ui.visuals().weak_text_color());
        let font = FontId::proportional(11.0);
        let r = self.view.r;
        // Frequency axis.
        let n = ((plot.height() / 40.0) as usize).max(2);
        let (ticks, step) = nice_ticks(r.f_lo, r.f_hi, n);
        for f in ticks {
            let y = self.f_to_y(plot, f);
            painter.line_segment([pos2(plot.left() - 4.0, y), pos2(plot.left(), y)], tick);
            painter.text(
                pos2(faxis.right() - 6.0, y),
                Align2::RIGHT_CENTER,
                freq_tick_label(f, step, r.f_hi - r.f_lo),
                font.clone(),
                text_color,
            );
        }
        // Time axis.
        let n = ((plot.width() / 90.0) as usize).max(2);
        let (ticks, step) = time_ticks(r.t0, r.t1, n);
        for t in ticks {
            let x = self.t_to_x(plot, t);
            painter.line_segment([pos2(x, plot.bottom()), pos2(x, plot.bottom() + 4.0)], tick);
            // Keep edge labels inside the axis area.
            let label = time_tick_label(t, step);
            let half = 3.2 * label.len() as f32;
            let lx = x.clamp(taxis.left() + half, taxis.right() - half);
            painter.text(
                pos2(lx, taxis.top() + 4.0),
                Align2::CENTER_TOP,
                label,
                font.clone(),
                text_color,
            );
        }
        painter.rect_stroke(plot, 0.0, tick, egui::StrokeKind::Outside);
    }

    fn paint_waveform(&self, ui: &egui::Ui, rect: Rect, ov: &Overview) {
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0.0, Color32::from_gray(16));
        let colors = [
            Color32::from_rgb(80, 170, 255),
            Color32::from_rgb(255, 160, 60),
        ];
        let n = ov.xs.len();
        if n == 0 {
            return;
        }
        let peak = ov
            .traces
            .iter()
            .flat_map(|t| t.mins.iter().chain(&t.maxs))
            .fold(1e-9f64, |a, &v| a.max(v.abs()));
        let rows = ov.traces.len().max(1) as f32;
        for (k, tr) in ov.traces.iter().enumerate() {
            let h = rect.height() / rows;
            let mid = rect.top() + h * (k as f32 + 0.5);
            let scale = f64::from(h / 2.0 - 1.0) / peak;
            let width = rect.width().max(1.0) as usize;
            for px in 0..width {
                let t0 = self.x_to_t(rect, rect.left() + px as f32);
                let t1 = self.x_to_t(rect, rect.left() + px as f32 + 1.0);
                let dur = self.view.duration();
                if t1 < 0.0 || t0 > dur {
                    continue;
                }
                let b0 = ((t0 / dur * n as f64).floor().max(0.0) as usize).min(n - 1);
                let b1 = ((t1 / dur * n as f64).ceil().max(0.0) as usize).clamp(b0 + 1, n);
                let lo = tr.mins[b0..b1]
                    .iter()
                    .copied()
                    .fold(f64::INFINITY, f64::min);
                let hi = tr.maxs[b0..b1]
                    .iter()
                    .copied()
                    .fold(f64::NEG_INFINITY, f64::max);
                let x = rect.left() + px as f32 + 0.5;
                painter.line_segment(
                    [
                        pos2(x, mid - (hi * scale) as f32),
                        pos2(x, mid - (lo * scale) as f32 + 0.5),
                    ],
                    Stroke::new(1.0, colors[k % 2]),
                );
            }
        }
    }

    fn scrollbar(&mut self, ui: &mut egui::Ui, plot: Rect) {
        let (r, resp) =
            ui.allocate_exact_size(vec2(ui.available_width(), 12.0), Sense::click_and_drag());
        let track = Rect::from_min_max(
            pos2(plot.left(), r.top() + 1.0),
            pos2(plot.right(), r.bottom() - 1.0),
        );
        let dur = self.view.duration();
        let v = self.view.r;
        let lo = v.t0.min(0.0);
        let hi = v.t1.max(dur);
        let to_x = |t: f64| track.left() + ((t - lo) / (hi - lo)) as f32 * track.width();
        let painter = ui.painter();
        painter.rect_filled(track, 3.0, ui.visuals().extreme_bg_color);
        let thumb = Rect::from_min_max(
            pos2(to_x(v.t0), track.top()),
            pos2(to_x(v.t1).max(to_x(v.t0) + 6.0), track.bottom()),
        );
        let hot = resp.hovered() || matches!(self.drag, Some(Drag::Thumb(_)));
        painter.rect_filled(
            thumb,
            3.0,
            if hot {
                ui.visuals().widgets.hovered.bg_fill
            } else {
                ui.visuals().widgets.inactive.bg_fill
            },
        );
        let x_to_t =
            |x: f32| lo + f64::from((x - track.left()) / track.width().max(1.0)) * (hi - lo);
        if resp.drag_started()
            && let Some(p) = resp.interact_pointer_pos()
        {
            let t = x_to_t(p.x);
            let off = if thumb.contains(p) {
                t - v.t0
            } else {
                self.view.span_t() / 2.0
            };
            self.drag = Some(Drag::Thumb(off));
        }
        if let (Some(Drag::Thumb(off)), Some(p)) = (self.drag, resp.interact_pointer_pos())
            && resp.dragged()
        {
            self.view.set_t0(x_to_t(p.x) - off);
        }
        if resp.clicked()
            && let Some(p) = resp.interact_pointer_pos()
        {
            self.view.set_t0(x_to_t(p.x) - self.view.span_t() / 2.0);
        }
        if resp.drag_stopped() {
            self.drag = None;
        }
    }

    fn info_row(&self, ui: &mut egui::Ui, sel: &Selection) {
        let fields = InfoFields::from_selection(sel, self.sr());
        ui.horizontal(|ui| {
            for (label, value) in fields.rows() {
                ui.label(RichText::new(label).strong());
                egui::Frame::new()
                    .fill(ui.visuals().extreme_bg_color)
                    .inner_margin(egui::Margin::symmetric(4, 1))
                    .corner_radius(2.0)
                    .show(ui, |ui| {
                        ui.label(RichText::new(value).monospace());
                    });
                ui.add_space(4.0);
            }
            ui.separator();
            // Cursor readout (M-3).
            ui.label(
                RichText::new(self.readout.as_deref().unwrap_or(""))
                    .monospace()
                    .size(12.0),
            );
        });
    }

    /// Edge (transition width) of the band operations in Hz and its tooltip.
    fn edge(&self) -> (f64, String) {
        let sr = self.sr();
        let auto_edge = 2.0 * sr / self.fft_size as f64;
        let edge = self.edge_hz.unwrap_or(auto_edge);
        let spec = sa_dsp::spectral::BandSpec {
            transition_hz: Some(edge),
            ..Default::default()
        };
        let taps = spec.taps(sr);
        let tip = format!(
            "Edge: transition width of Filter, Remove band/rectangle, Translation of the H band \
             down, Invert and (real signals) Shift spectrum. The band between the H markers \
             stays flat; everything farther than the edge from it is ≥ 90 dB down.\n\
             Now {edge:.2} Hz{}: {taps} taps, impulse response {:.3} s (a narrower edge \
             means a longer filter and longer ringing).",
            if self.edge_hz.is_none() {
                " (auto: 2 × sonogram bin)"
            } else {
                ""
            },
            taps as f64 / sr
        );
        (edge, tip)
    }

    /// The lower panel of SA (help "item22"), functions 1–25 in SA's order:
    /// 1 Zoom to H band · 2 Zoom back · 3 Zoom full · 4 process indicator · 5 Stop ·
    /// 6 Play V · 7 Stop playback · 8 Filter · 9 Remove V×H · 10 Remove H ·
    /// 11 Quadrature amplitude detector · 12 Modified amplitude detector · 13 Harmonics X^N ·
    /// 14 PhasePlane · 15 ACF · 16 AOF · 17 Frequency (phase) detector · 18 Rigid amplitude
    /// limiter · 19 I/Q→REAL · 20 Direct translation of H down · 21 Translation with
    /// inversion · 22 Copy V · 23 Resample to field 24 · 24 field (SR or Δf) · 25 Shift by
    /// field 24. Every button's tooltip is "N. name — what it needs"; buttons are disabled
    /// with the reason when the markers or the signal kind do not fit.
    fn sa_toolbar(
        &mut self,
        ui: &mut egui::Ui,
        sel: &Selection,
        signal: &Signal,
        busy: Option<(&str, f32)>,
        actions: &mut Vec<ViewAction>,
    ) {
        let (edge, _) = self.edge();
        let vh_check = || -> Result<(), String> {
            if sel.time.is_none() || sel.freq.is_none() {
                Err("set the V and H markers (time and band of the signal) first".into())
            } else {
                Ok(())
            }
        };
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 3.0;
            // 1–3: zoom (T-1).
            let has_markers = sel.freq.is_some() || sel.time.is_some();
            let markers_ok = if has_markers {
                Ok(())
            } else {
                Err("set the H markers (and/or V markers) first".to_string())
            };
            if tool(
                ui,
                1,
                "Zoom H",
                "Zoom to the band of the H markers (and the V interval, if set)",
                "H markers",
                markers_ok,
            ) {
                self.view.zoom_to_selection(sel, self.sr());
            }
            let back_ok = if self.view.can_go_back() {
                Ok(())
            } else {
                Err("nothing to go back to".to_string())
            };
            if tool(ui, 2, "Back", "Zoom back (previous view)", "", back_ok) {
                self.view.back();
            }
            if tool(
                ui,
                3,
                "Full",
                "Zoom full reset (whole record, whole band)",
                "",
                Ok(()),
            ) {
                self.view.reset();
            }
            ui.separator();
            // 4–5: process indicator and Stop (G-6): background jobs, else the sonogram.
            let sono = self.is_computing().then(|| {
                let p = if self.total > 0 {
                    1.0 - self.missing as f32 / self.total as f32
                } else {
                    0.0
                };
                ("Sonogram", p)
            });
            let current = busy.or(sono);
            match current {
                Some((text, p)) => ui
                    .add(
                        egui::ProgressBar::new(p)
                            .desired_width(70.0)
                            .desired_height(14.0)
                            .text(RichText::new(short_label(text)).size(10.0)),
                    )
                    .on_hover_text(format!("4. Process indicator — {text}")),
                None => ui
                    .add_sized(
                        [70.0, 14.0],
                        egui::Label::new(RichText::new("idle").weak().size(10.0)),
                    )
                    .on_hover_text("4. Process indicator — no process is running"),
            };
            let stop_ok = if current.is_some() {
                Ok(())
            } else {
                Err("no process is running".to_string())
            };
            if tool(ui, 5, "Stop", "Stop the current process", "", stop_ok) {
                if busy.is_some() {
                    actions.push(ViewAction::StopJobs);
                }
                if sono.is_some() {
                    self.model.stop();
                }
            }
            ui.separator();
            // 6–7: playback (T-2).
            if tool(
                ui,
                6,
                "▶ Play",
                "Play the V fragment through the default audio device (the whole signal without \
                 V markers; I/Q plays its real part). Any other function stops it.",
                "",
                Ok(()),
            ) {
                actions.push(ViewAction::Play);
            }
            let playing_ok = if self.playing {
                Ok(())
            } else {
                Err("nothing is playing".to_string())
            };
            if tool(ui, 7, "■", "Stop playback", "", playing_ok) {
                actions.push(ViewAction::StopPlay);
            }
            ui.separator();
            // 8–10: band operations (T-3, T-5, T-4).
            for (n, kind, short) in [
                (8, OpKind::Filter, "Filter"),
                (9, OpKind::RemoveRect, "Cut V×H"),
                (10, OpKind::RemoveBand, "Cut H"),
            ] {
                let mut op = Operation::new(kind);
                op.params.transition_hz = Some(edge);
                self.op_tool(ui, n, short, op, signal, sel, actions);
            }
            ui.separator();
            // 11–12: clock detectors (T-6, T-7).
            self.op_tool(
                ui,
                11,
                "AmpDet",
                Operation::new(OpKind::Envelope),
                signal,
                sel,
                actions,
            );
            self.op_tool(
                ui,
                12,
                "ModAmpDet",
                Operation::new(OpKind::MfskClock),
                signal,
                sel,
                actions,
            );
            ui.separator();
            // 13–17: analysis windows / detectors.
            if tool(
                ui,
                13,
                "X^N",
                "Harmonics (Involution X^N): spectrum of the V × H selection raised to the \
                 power N; the line N·Fc gives the carrier and the n-Ary of PSK/QAM",
                "V and H markers",
                vh_check(),
            ) {
                actions.push(ViewAction::Harmonics);
            }
            if tool(
                ui,
                14,
                "PhasePlane",
                "PhasePlane: coherent PSK/QAM demodulator (constellation, angles, eye, bit \
                 stream, ISD corrector) on the V × H selection; uses Br / Carrier of the Params \
                 bar",
                "V and H markers",
                vh_check(),
            ) {
                actions.push(ViewAction::PhasePlane);
            }
            self.op_tool(
                ui,
                15,
                "ACF",
                Operation::new(OpKind::Acf),
                signal,
                sel,
                actions,
            );
            if tool(
                ui,
                16,
                "AOF",
                "AOF — approximation by one frequency: a sliding block of the V × H selection \
                 is fitted by one tone; histogram mode gives the number of tones and spacing",
                "V and H markers",
                vh_check(),
            ) {
                actions.push(ViewAction::Aof);
            }
            let pd = Operation::new(OpKind::PhaseDetector);
            let check = pd.check(signal, sel);
            if tool(
                ui,
                17,
                "FreqDet",
                OpKind::PhaseDetector.tooltip(),
                needs_text(OpKind::PhaseDetector),
                check,
            ) {
                actions.push(ViewAction::OpWave(pd));
            }
            ui.separator();
            // 18–22: signal preparation (T-13, T-14, T-15, T-16, T-18).
            self.op_tool(
                ui,
                18,
                "Limiter",
                Operation::new(OpKind::Limiter),
                signal,
                sel,
                actions,
            );
            self.op_tool(
                ui,
                19,
                "IQ→Real",
                Operation::new(OpKind::IqToReal),
                signal,
                sel,
                actions,
            );
            for (n, kind, short) in [
                (20, OpKind::ShiftDown, "H↓"),
                (21, OpKind::ShiftDownInverted, "H↓inv"),
            ] {
                let mut op = Operation::new(kind);
                op.params.transition_hz = Some(edge);
                self.op_tool(ui, n, short, op, signal, sel, actions);
            }
            self.op_tool(
                ui,
                22,
                "Copy V",
                Operation::new(OpKind::Copy),
                signal,
                sel,
                actions,
            );
            ui.separator();
            // 23–25: Resample / field 24 / Shift (T-19, T-20).
            let mut rs = Operation::new(OpKind::Resample);
            rs.params.sr = Some(self.field24);
            self.op_tool(ui, 23, "Resample", rs, signal, sel, actions);
            let sr = self.sr();
            ui.add(
                egui::DragValue::new(&mut self.field24)
                    .range(-64.0 * sr..=64.0 * sr)
                    .speed(1.0)
                    .max_decimals(6)
                    .suffix(" Hz"),
            )
            .on_hover_text(
                "24. Value for 23 (new sample rate, Hz) and 25 (spectrum shift Δf, Hz, may be \
                 negative). Fractional values allowed.",
            );
            let mut sh = Operation::new(OpKind::Shift);
            sh.params.hz = Some(self.field24);
            sh.params.transition_hz = Some(edge);
            self.op_tool(ui, 25, "Shift", sh, signal, sel, actions);
        });
    }

    /// A lower-panel button for an operation (result in a new window, G-3).
    #[allow(clippy::too_many_arguments)]
    fn op_tool(
        &self,
        ui: &mut egui::Ui,
        n: u32,
        short: &str,
        op: Operation,
        signal: &Signal,
        sel: &Selection,
        actions: &mut Vec<ViewAction>,
    ) {
        let mut tip = op.kind.tooltip().to_string();
        if op.kind == OpKind::Shift || op.kind == OpKind::Resample {
            tip.push_str(" Uses the value of field 24.");
        }
        if tool(
            ui,
            n,
            short,
            &tip,
            needs_text(op.kind),
            op.check(signal, sel),
        ) {
            actions.push(ViewAction::Op(op));
        }
    }

    /// Functions this program has beyond SA's 25 (after a separator, so nothing is
    /// unreachable): Edge, spectrum inversion (T-17), derivative (T-21), CCF (T-22),
    /// Spectrum (SP-1), ADP (B-2), Measurement of Freq (C-3), Correction of BR (C-4),
    /// WaveForm (C-2) and the waveform strip.
    fn extra_toolbar(
        &mut self,
        ui: &mut egui::Ui,
        sel: &Selection,
        signal: &Signal,
        correct_br: &(Operation, f64, Result<(), String>),
        actions: &mut Vec<ViewAction>,
    ) {
        let (edge, edge_tip) = self.edge();
        let sr = self.sr();
        let sel_check = |need_v: bool| -> Result<(), String> {
            if need_v && sel.time.is_none() {
                return Err("set the V markers (time interval) first".into());
            }
            if let Some((lo, hi)) = sel.freq {
                let (min, max) = match signal.info.kind {
                    sa_core::SignalKind::Real => (0.0, sr / 2.0),
                    sa_core::SignalKind::Complex => (-sr / 2.0, sr / 2.0),
                };
                if lo.max(min) >= hi.min(max) {
                    return Err("the H band is empty".into());
                }
            }
            Ok(())
        };
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 3.0;
            ui.label(RichText::new("More").weak());
            ui.label("Edge").on_hover_text(&edge_tip);
            let mut e = edge;
            if ui
                .add(
                    egui::DragValue::new(&mut e)
                        .range(sr * 1e-6..=sr / 4.0)
                        .speed(0.1)
                        .max_decimals(3)
                        .suffix(" Hz"),
                )
                .on_hover_text(&edge_tip)
                .changed()
            {
                self.edge_hz = Some(e);
            }
            if ui
                .add(egui::Button::selectable(self.edge_hz.is_none(), "auto").small())
                .on_hover_text("Edge = 2 × the sonogram bin width (follows SizeFFT)")
                .clicked()
            {
                self.edge_hz = None;
            }
            ui.separator();
            let mut inv = Operation::new(OpKind::Invert);
            inv.params.transition_hz = Some(edge);
            let mut tip = OpKind::Invert.tooltip().to_string();
            tip.push_str(if sel.freq.is_some() {
                "\n\nNow: inside the H band."
            } else {
                "\n\nNow: whole spectrum."
            });
            if small_button(ui, "Invert", &tip, inv.check(signal, sel)) {
                actions.push(ViewAction::Op(inv));
            }
            let der = Operation::new(OpKind::Derivative);
            if small_button(
                ui,
                "Derivative",
                OpKind::Derivative.tooltip(),
                der.check(signal, sel),
            ) {
                actions.push(ViewAction::Op(der));
            }
            let ccf = Operation::new(OpKind::Ccf);
            if small_button(ui, "CCF", OpKind::Ccf.tooltip(), ccf.check(signal, sel)) {
                actions.push(ViewAction::Ccf);
            }
            let ofdm_check = if sel.time.is_some() && sel.freq.is_some() {
                Ok(())
            } else {
                Err("set the V and H markers (time and band of the signal) first".to_string())
            };
            if small_button(
                ui,
                "OFDM",
                "OFDM module on the V × H selection: Find CT (correlation triangle), ADP (exact \
                 Br, offset, channels), Calculator K, channel constellations (O-1…O-36). Keep \
                 2–3 empty channels on each side of the H band and no pauses in the V fragment",
                ofdm_check,
            ) {
                actions.push(ViewAction::Ofdm);
            }
            ui.separator();
            if small_button(
                ui,
                "Spectrum",
                "Averaged high-resolution spectrum of the V fragment (whole signal without V \
                 markers), zoomed to the H band",
                sel_check(false),
            ) {
                actions.push(ViewAction::Spectrum);
            }
            if small_button(
                ui,
                "ADP",
                "Auto Define Parameters: estimate Br from the V × H selection (1–20 s \
                 recommended) with both clock detectors. Not guaranteed — check it, or enter \
                 Br by hand in the Params bar.",
                sel_check(false),
            ) {
                actions.push(ViewAction::Adp);
            }
            if small_button(
                ui,
                "Measure Freq",
                "Measurement of Freq: precise frequency of the strongest spectral line in the \
                 H band over the V fragment (≤ 0.01 Hz on clean tones), with SNR and accuracy",
                sel_check(false),
            ) {
                actions.push(ViewAction::MeasureFreq);
            }
            let (op, nominal, check) = correct_br;
            let tip = format!(
                "Correction of BR. {}\n\nMeasured (document Br): {}; nominal: {nominal} Bd.",
                OpKind::CorrectBr.tooltip(),
                op.params
                    .br_measured
                    .map_or("not set".into(), |m| format!("{m} Bd"))
            );
            if small_button(ui, "Correct Br", &tip, check.clone()) {
                actions.push(ViewAction::Op(*op));
            }
            let mut n = *nominal;
            // The suggestion only makes sense once the document has a Br.
            if op.params.br_measured.is_some()
                && ui
                    .add(
                        egui::DragValue::new(&mut n)
                            .range(0.01..=1.0e9)
                            .speed(1.0)
                            .max_decimals(6)
                            .prefix("→ ")
                            .suffix(" Bd"),
                    )
                    .on_hover_text("Nominal Br of Correct Br (default: nearest standard rate)")
                    .changed()
            {
                self.nominal_br = Some(n);
            }
            ui.separator();
            if small_button(
                ui,
                "WF",
                "WaveForm: open the WF window, zoomed to the V fragment if set",
                Ok(()),
            ) {
                actions.push(ViewAction::OpenWave);
            }
            ui.add(egui::Button::selectable(self.show_waveform, "Strip").small())
                .on_hover_text("Show the waveform strip under the sonogram")
                .clicked()
                .then(|| self.show_waveform = !self.show_waveform);
            ui.separator();
            ui.label(
                RichText::new(format!("{:.2} Hz/bin", self.sr() / self.fft_size as f64)).weak(),
            );
        });
        ui.label(RichText::new(markers::HINT).weak().size(11.0));
    }
}

/// What an operation needs, for the tooltip.
fn needs_text(kind: OpKind) -> &'static str {
    let n = kind.needs();
    match (n.time, n.freq, n.complex) {
        (true, true, _) => "V and H markers",
        (false, true, _) => "H markers",
        (true, false, _) => "V markers",
        (false, false, true) => "an I/Q signal",
        _ => match kind {
            OpKind::Envelope | OpKind::MfskClock => {
                "nothing (whole record; V/H markers limit it to the fragment / band)"
            }
            OpKind::Acf => "nothing (V fragment, or the whole record)",
            _ => "",
        },
    }
}

/// First word of a job label, for the narrow process indicator.
fn short_label(s: &str) -> String {
    let w: String = s.chars().take(12).collect();
    if s.chars().count() > 12 {
        format!("{w}…")
    } else {
        w
    }
}

/// A small lower-panel button with the tooltip "N. name — needs: …"; disabled with the reason.
fn tool(
    ui: &mut egui::Ui,
    n: u32,
    short: &str,
    name: &str,
    needs: &str,
    check: Result<(), String>,
) -> bool {
    let tip = if needs.is_empty() {
        format!("{n}. {name}")
    } else {
        format!("{n}. {name} — needs: {needs}")
    };
    let r = ui
        .add_enabled(check.is_ok(), egui::Button::new(short).small())
        .on_hover_text(&tip);
    let r = match &check {
        Err(m) => r.on_disabled_hover_text(format!("{tip}\n\nUnavailable: {m}")),
        Ok(()) => r,
    };
    r.clicked()
}

/// A small button with a tooltip; disabled with the reason.
fn small_button(ui: &mut egui::Ui, label: &str, tip: &str, check: Result<(), String>) -> bool {
    let r = ui
        .add_enabled(check.is_ok(), egui::Button::new(label).small())
        .on_hover_text(tip);
    let r = match &check {
        Err(m) => r.on_disabled_hover_text(format!("{tip}\n\nUnavailable: {m}")),
        Ok(()) => r,
    };
    r.clicked()
}

/// The view must be unchanged this long (s) before the automatic level is recomputed.
const LEVEL_SETTLE_S: f64 = 0.15;

/// Whether the automatic level is to be recomputed in this frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LevelDue {
    /// Nothing to do (up to date, or waiting for tiles).
    No,
    /// Pending, but the view is still moving: ask for a repaint after the settle time.
    Later,
    /// Recompute now.
    Now,
}

/// Debounce of the automatic level: the first image is levelled at once (even from partial
/// tiles); later changes only once the view has been still for [`LEVEL_SETTLE_S`], nothing is
/// being dragged and the tiles of the view are complete — so panning and zooming never
/// recompute it per frame.
fn level_due(done: bool, pending: bool, missing: usize, stable_s: f64, dragging: bool) -> LevelDue {
    if !pending {
        return LevelDue::No;
    }
    if !done {
        return LevelDue::Now;
    }
    if missing > 0 {
        return LevelDue::No;
    }
    if dragging || stable_s < LEVEL_SETTLE_S {
        return LevelDue::Later;
    }
    LevelDue::Now
}

/// Wrap a widget in a highlighted frame when `on` (changed Fmin/Fmax, S-5).
fn highlighted(
    ui: &mut egui::Ui,
    on: bool,
    add: impl FnOnce(&mut egui::Ui) -> egui::Response,
) -> egui::Response {
    if on {
        egui::Frame::new()
            .fill(Color32::from_rgb(120, 90, 0))
            .corner_radius(3.0)
            .inner_margin(egui::Margin::same(1))
            .show(ui, add)
            .inner
    } else {
        add(ui)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_level_debounce() {
        // First image: at once, even while tiles are missing.
        assert_eq!(level_due(false, true, 10, 0.0, false), LevelDue::Now);
        // Up to date.
        assert_eq!(level_due(true, false, 0, 9.0, false), LevelDue::No);
        // Panning / zooming: the key keeps changing → later; dragging → later.
        assert_eq!(level_due(true, true, 0, 0.0, false), LevelDue::Later);
        assert_eq!(level_due(true, true, 0, 0.1, false), LevelDue::Later);
        assert_eq!(level_due(true, true, 0, 1.0, true), LevelDue::Later);
        // Waiting for the tiles of the new view.
        assert_eq!(level_due(true, true, 3, 1.0, false), LevelDue::No);
        // Still for the settle time with complete tiles → now.
        assert_eq!(
            level_due(true, true, 0, LEVEL_SETTLE_S, false),
            LevelDue::Now
        );
    }
}
