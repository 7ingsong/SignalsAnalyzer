//! The sonogram window body: upper toolbar (S-1..S-6, S-8), GPU sonogram with axes and
//! V/H markers (S-7, M-1), time scroll bar, info fields A–G (M-2), cursor readout (M-3) and
//! the lower toolbar with zoom buttons (T-1) and the process indicator + Stop (G-6), the
//! operations toolbar (T-2..T-5, T-13..T-21), the Br/carrier toolbar (T-6, T-7, T-10, T-22,
//! SP-1, B-2, C-3, C-4) and the context menu (C-1..C-4).
//!
//! Mouse scheme (documented in README):
//! * left-drag in the plot → V markers (time); Shift+left-drag → H markers (frequency);
//!   left-drag on the frequency axis → H markers; left-drag on the time axis → V markers;
//! * dragging a marker line (or its handle) moves that marker;
//! * double-click → markers off / back on;
//! * wheel / two-finger scroll → pan time; Cmd/Ctrl+wheel or pinch → zoom time;
//!   Alt/Option+wheel or Alt+pinch → zoom frequency; right- or middle-drag → pan time.

use eframe::egui::{
    self, Align2, Color32, CursorIcon, FontId, Id, PointerButton, Pos2, Rect, RichText, Sense,
    Stroke, pos2, vec2,
};
use sa_analysis::{OpKind, Operation, SonogramModel};
use sa_core::format::{
    InfoFields, format_hz, format_mmss, freq_tick_label, nice_ticks, time_tick_label, time_ticks,
};
use sa_core::{Selection, Signal, SignalInfo, SignalParams};
use sa_dsp::{MAX_FFT_SIZE, MIN_FFT_SIZE, StftParams, WindowKind};
use sa_render::{BACKGROUND, LevelMap, Palette};

use crate::overview::Overview;
use crate::view_state::ViewState;

/// Width of the frequency axis gutter.
const AXIS_W: f32 = 70.0;
/// Height of the time axis gutter.
const AXIS_H: f32 = 18.0;
/// Pick distance for marker lines (points).
const PICK: f32 = 5.0;
/// Height of the waveform strip.
const WAVE_H: f32 = 70.0;

const V_COLOR: Color32 = Color32::from_rgb(255, 255, 255);
const H_COLOR: Color32 = Color32::from_rgb(255, 110, 255);

#[derive(Debug, Clone, Copy)]
enum Drag {
    /// V markers: fixed end in samples.
    V(usize),
    /// H markers: fixed end in Hz.
    H(f64),
    /// Panning with the right/middle button.
    Pan,
    /// Dragging the scroll-bar thumb; offset of the grab point from `t0` in seconds.
    Thumb(f64),
}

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
    /// Resample: target SR field (T-19).
    resample_sr: f64,
    /// Shift spectrum: Δf field (T-20).
    shift_hz: f64,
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
            resample_sr: info.sample_rate,
            shift_hz: 0.0,
            edge_hz: None,
            playing: false,
            nominal_br: None,
            info,
        }
    }

    /// `true` once every visible tile of the current parameters is computed (screenshot mode).
    pub fn is_settled(&self) -> bool {
        self.missing == 0 && self.total > 0 && !self.model.is_busy()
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

    /// Draw the whole window body; returns the actions the user triggered.
    pub fn ui(
        &mut self,
        ui: &mut egui::Ui,
        sel: &mut Selection,
        signal: &Signal,
        params: &SignalParams,
        overview: &Overview,
        render_ok: bool,
    ) -> Vec<ViewAction> {
        let mut actions = Vec::new();
        let before = (self.view.r, self.params());
        self.upper_toolbar(ui);
        ui.add_space(2.0);

        let ops_h = if ui.available_width() < 1750.0 {
            56.0
        } else {
            30.0
        };
        let lower_h =
            14.0 + 26.0 + 30.0 + ops_h + 30.0 + if self.show_waveform { WAVE_H } else { 0.0 };
        let avail = ui.available_size();
        let plot_h = (avail.y - lower_h).max(120.0);
        let (outer, _) = ui.allocate_exact_size(vec2(avail.x.max(200.0), plot_h), Sense::hover());
        let plot = Rect::from_min_max(
            pos2(outer.left() + AXIS_W, outer.top()),
            pos2(outer.right(), outer.bottom() - AXIS_H),
        );
        let faxis = Rect::from_min_max(outer.left_top(), pos2(plot.left(), plot.bottom()));
        let taxis = Rect::from_min_max(pos2(plot.left(), plot.bottom()), outer.right_bottom());

        self.handle_input(ui, plot, faxis, taxis, sel, &mut actions);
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
        self.lower_toolbar(ui, sel);
        self.ops_toolbar(ui, sel, signal, &mut actions);
        self.measure_toolbar(ui, sel, signal, params, &mut actions);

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
            ui.add_enabled(
                !self.map.alc,
                egui::DragValue::new(&mut self.map.top_db)
                    .range(-200.0..=50.0)
                    .speed(0.5)
                    .suffix(" dB"),
            );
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

    fn handle_input(
        &mut self,
        ui: &mut egui::Ui,
        plot: Rect,
        faxis: Rect,
        taxis: Rect,
        sel: &mut Selection,
        actions: &mut Vec<ViewAction>,
    ) {
        let id = Id::unique(("sonogram", self.model_id));
        let resp = ui.interact(plot, id.with("plot"), Sense::click_and_drag());
        // Context menu (C-1, C-2): right click without dragging.
        resp.context_menu(|ui| {
            if ui.button("Save As…").clicked() {
                actions.push(ViewAction::SaveAs);
                ui.close();
            }
            if ui
                .button("WaveForm")
                .on_hover_text("Open the WaveForm (WF) window, zoomed to the V fragment if set")
                .clicked()
            {
                actions.push(ViewAction::OpenWave);
                ui.close();
            }
            if ui.button("Spectrum").clicked() {
                actions.push(ViewAction::Spectrum);
                ui.close();
            }
            let vh = sel.time.is_some() && sel.freq.is_some();
            if ui
                .add_enabled(vh, egui::Button::new("Harmonics (X^N)"))
                .on_disabled_hover_text("Set the V and H markers first")
                .clicked()
            {
                actions.push(ViewAction::Harmonics);
                ui.close();
            }
            if ui
                .add_enabled(vh, egui::Button::new("PhasePlane"))
                .on_disabled_hover_text("Set the V and H markers first")
                .clicked()
            {
                actions.push(ViewAction::PhasePlane);
                ui.close();
            }
            if ui
                .add_enabled(vh, egui::Button::new("AOF"))
                .on_disabled_hover_text("Set the V and H markers first")
                .clicked()
            {
                actions.push(ViewAction::Aof);
                ui.close();
            }
            if ui
                .add_enabled(vh, egui::Button::new("OFDM"))
                .on_disabled_hover_text("Set the V and H markers first")
                .clicked()
            {
                actions.push(ViewAction::Ofdm);
                ui.close();
            }
            if ui
                .add_enabled(sel.freq.is_some(), egui::Button::new("Phase detector"))
                .on_hover_text(OpKind::PhaseDetector.tooltip())
                .on_disabled_hover_text("Set the H markers first")
                .clicked()
            {
                actions.push(ViewAction::OpWave(Operation::new(OpKind::PhaseDetector)));
                ui.close();
            }
            if ui
                .button("Measurement of Freq")
                .on_hover_text("Precise frequency of the strongest line in the V × H selection")
                .clicked()
            {
                actions.push(ViewAction::MeasureFreq);
                ui.close();
            }
            ui.separator();
            let copy = Operation::new(OpKind::Copy);
            if ui
                .add_enabled(sel.time.is_some(), egui::Button::new("Copy fragment"))
                .on_disabled_hover_text("Set the V markers first")
                .clicked()
            {
                actions.push(ViewAction::Op(copy));
                ui.close();
            }
            let play = if self.playing {
                "Stop playback"
            } else {
                "Play"
            };
            if ui.button(play).clicked() {
                actions.push(if self.playing {
                    ViewAction::StopPlay
                } else {
                    ViewAction::Play
                });
                ui.close();
            }
        });
        let fresp = ui.interact(faxis, id.with("faxis"), Sense::drag());
        let tresp = ui.interact(taxis, id.with("taxis"), Sense::drag());

        // Hover: cursor readout and marker pick cursor.
        self.readout = None;
        let hover = resp.hover_pos();
        let near_v = |me: &Self, p: Pos2| -> Option<usize> {
            let (s, e) = sel.time?;
            let xs = me.t_to_x(plot, s as f64 / me.sr());
            let xe = me.t_to_x(plot, e as f64 / me.sr());
            if (p.x - xs).abs() <= PICK {
                Some(e)
            } else if (p.x - xe).abs() <= PICK {
                Some(s)
            } else {
                None
            }
        };
        let near_h = |me: &Self, p: Pos2| -> Option<f64> {
            let (lo, hi) = sel.freq?;
            if (p.y - me.f_to_y(plot, lo)).abs() <= PICK {
                Some(hi)
            } else if (p.y - me.f_to_y(plot, hi)).abs() <= PICK {
                Some(lo)
            } else {
                None
            }
        };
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
            if self.drag.is_none() {
                if near_v(self, p).is_some() {
                    ui.ctx().set_cursor_icon(CursorIcon::ResizeHorizontal);
                } else if near_h(self, p).is_some() {
                    ui.ctx().set_cursor_icon(CursorIcon::ResizeVertical);
                } else {
                    ui.ctx().set_cursor_icon(CursorIcon::Crosshair);
                }
            }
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

        // Drag start.
        let shift = ui.input(|i| i.modifiers.shift);
        if resp.drag_started_by(PointerButton::Primary)
            && let Some(p) = resp.interact_pointer_pos()
        {
            self.drag = Some(if let Some(fixed) = near_v(self, p) {
                Drag::V(fixed)
            } else if let Some(fixed) = near_h(self, p) {
                Drag::H(fixed)
            } else if shift {
                Drag::H(self.clamp_f(self.y_to_f(plot, p.y)))
            } else {
                Drag::V(self.t_to_sample(self.x_to_t(plot, p.x)))
            });
            self.stash = None;
        } else if resp.drag_started_by(PointerButton::Secondary)
            || resp.drag_started_by(PointerButton::Middle)
        {
            self.drag = Some(Drag::Pan);
        } else if fresp.drag_started()
            && let Some(p) = fresp.interact_pointer_pos()
        {
            self.drag = Some(Drag::H(self.clamp_f(self.y_to_f(plot, p.y))));
            self.stash = None;
        } else if tresp.drag_started()
            && let Some(p) = tresp.interact_pointer_pos()
        {
            self.drag = Some(Drag::V(self.t_to_sample(self.x_to_t(plot, p.x))));
            self.stash = None;
        }

        // Drag update.
        let pointer = ui.input(|i| i.pointer.interact_pos());
        let delta = ui.input(|i| i.pointer.delta());
        let dragging = resp.dragged() || fresp.dragged() || tresp.dragged();
        if let (Some(d), Some(p), true) = (self.drag, pointer, dragging) {
            match d {
                Drag::V(fixed) => {
                    let s = self.t_to_sample(self.x_to_t(plot, p.x));
                    *sel = sel.with_time(fixed, s);
                }
                Drag::H(fixed) => {
                    let f = self.clamp_f(self.y_to_f(plot, p.y));
                    *sel = sel.with_freq(fixed, f);
                }
                Drag::Pan => {
                    let dt = -f64::from(delta.x / plot.width().max(1.0)) * self.view.span_t();
                    self.view.pan_time(dt);
                }
                Drag::Thumb(_) => {}
            }
        }
        if resp.drag_stopped() || fresp.drag_stopped() || tresp.drag_stopped() {
            self.drag = None;
        }

        // Double-click: markers off / back on (M-1).
        if resp.double_clicked() {
            if sel.time.is_some() || sel.freq.is_some() {
                self.stash = Some(*sel);
                *sel = Selection::default();
            } else if let Some(s) = self.stash.take() {
                *sel = s;
            }
        }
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
        });
    }

    fn lower_toolbar(&mut self, ui: &mut egui::Ui, sel: &Selection) {
        ui.horizontal(|ui| {
            let has_markers = sel.freq.is_some() || sel.time.is_some();
            if ui
                .add_enabled(has_markers, egui::Button::new("Zoom to H band"))
                .on_hover_text(
                    "Zoom frequency to the H markers (and time to the V markers, if set)",
                )
                .clicked()
            {
                self.view.zoom_to_selection(sel, self.sr());
            }
            if ui
                .add_enabled(self.view.can_go_back(), egui::Button::new("Zoom back"))
                .clicked()
            {
                self.view.back();
            }
            if ui.button("Zoom reset").clicked() {
                self.view.reset();
            }
            ui.separator();
            ui.toggle_value(&mut self.show_waveform, "Waveform");
            ui.separator();
            ui.label(
                RichText::new(self.readout.as_deref().unwrap_or(""))
                    .monospace()
                    .size(12.0),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if self.is_computing() {
                    if ui.button("Stop").clicked() {
                        self.model.stop();
                    }
                    let p = if self.total > 0 {
                        1.0 - self.missing as f32 / self.total as f32
                    } else {
                        0.0
                    };
                    ui.add(
                        egui::ProgressBar::new(p)
                            .desired_width(120.0)
                            .text("Sonogram"),
                    );
                } else if self.model.is_stopped() && self.missing > 0 {
                    ui.label(RichText::new("Stopped").weak());
                } else {
                    ui.label(
                        RichText::new(format!("{:.2} Hz/bin", self.sr() / self.fft_size as f64))
                            .weak(),
                    );
                }
            });
        });
    }
}

impl SonogramView {
    /// Operations toolbar (SA's lower-panel functions). Buttons are disabled with an
    /// explanation when the required selection or signal kind is missing.
    fn ops_toolbar(
        &mut self,
        ui: &mut egui::Ui,
        sel: &Selection,
        signal: &Signal,
        actions: &mut Vec<ViewAction>,
    ) {
        let sr = self.sr();
        let auto_edge = 2.0 * sr / self.fft_size as f64;
        let edge = self.edge_hz.unwrap_or(auto_edge);
        let spec = sa_dsp::spectral::BandSpec {
            transition_hz: Some(edge),
            ..Default::default()
        };
        let taps = spec.taps(sr);
        let edge_tip = format!(
            "Edge: transition width of Filter, Remove band/rectangle, Shift band down, Invert \
             and (real signals) Shift spectrum. The band between the H markers stays flat; \
             everything farther than the edge from it is ≥ 90 dB down.\n\
             Now {edge:.2} Hz{}: {taps} taps, impulse response {:.3} s (a narrower edge \
             means a longer filter and longer ringing).",
            if self.edge_hz.is_none() {
                " (auto: 2 × sonogram bin)"
            } else {
                ""
            },
            taps as f64 / sr
        );
        ui.horizontal_wrapped(|ui| {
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
                .selectable_label(self.edge_hz.is_none(), "auto")
                .on_hover_text("Edge = 2 × the sonogram bin width (follows SizeFFT)")
                .clicked()
            {
                self.edge_hz = None;
            }
            ui.separator();
            for kind in OpKind::ALL {
                let mut op = Operation::new(kind);
                match kind {
                    OpKind::Resample => op.params.sr = Some(self.resample_sr),
                    OpKind::Shift => op.params.hz = Some(self.shift_hz),
                    _ => {}
                }
                if matches!(
                    kind,
                    OpKind::Filter
                        | OpKind::RemoveBand
                        | OpKind::RemoveRect
                        | OpKind::ShiftDown
                        | OpKind::ShiftDownInverted
                        | OpKind::Invert
                        | OpKind::Shift
                ) {
                    op.params.transition_hz = Some(edge);
                }
                let check = op.check(signal, sel);
                let mut tip = kind.tooltip().to_string();
                if kind == OpKind::Invert {
                    tip.push_str(if sel.freq.is_some() {
                        "\n\nNow: inside the H band."
                    } else {
                        "\n\nNow: whole spectrum."
                    });
                }
                let r = ui
                    .add_enabled(check.is_ok(), egui::Button::new(kind.label()).small())
                    .on_hover_text(&tip);
                let r = match &check {
                    Err(m) => r.on_disabled_hover_text(format!("{tip}\n\nUnavailable: {m}")),
                    Ok(()) => r,
                };
                if r.clicked() {
                    actions.push(ViewAction::Op(op));
                }
                match kind {
                    OpKind::Resample => {
                        // Up to 64 × the current SR (the result size is checked as well).
                        ui.add(
                            egui::DragValue::new(&mut self.resample_sr)
                                .range(1.0..=64.0 * sr)
                                .speed(1.0)
                                .max_decimals(6)
                                .suffix(" Hz"),
                        )
                        .on_hover_text("Target sample rate (fractional values allowed)");
                    }
                    OpKind::Shift => {
                        ui.add(
                            egui::DragValue::new(&mut self.shift_hz)
                                .range(-1.0e9..=1.0e9)
                                .speed(1.0)
                                .max_decimals(6)
                                .prefix("Δf ")
                                .suffix(" Hz"),
                        )
                        .on_hover_text("Shift Δf in Hz (fractional, may be negative)");
                    }
                    OpKind::IqToReal | OpKind::Derivative => {
                        ui.separator();
                    }
                    _ => {}
                }
            }
            ui.separator();
            let (label, action, tip) = if self.playing {
                ("■ Stop", ViewAction::StopPlay, "Stop playback")
            } else {
                (
                    "▶ Play",
                    ViewAction::Play,
                    "Play the V fragment (or the whole signal) through the default audio \
                     device; complex signals play their real part. Any other function stops it.",
                )
            };
            if ui
                .add(egui::Button::new(label).small())
                .on_hover_text(tip)
                .clicked()
            {
                actions.push(action);
            }
        });
    }
}

impl SonogramView {
    /// Br / carrier toolbar: detectors, correlations, spectrum, ADP, Measurement of Freq and
    /// Correction of BR. Disabled buttons explain what is missing.
    fn measure_toolbar(
        &mut self,
        ui: &mut egui::Ui,
        sel: &Selection,
        signal: &Signal,
        params: &SignalParams,
        actions: &mut Vec<ViewAction>,
    ) {
        let button = |ui: &mut egui::Ui, label: &str, tip: &str, check: Result<(), String>| {
            let r = ui
                .add_enabled(check.is_ok(), egui::Button::new(label).small())
                .on_hover_text(tip);
            let r = match &check {
                Err(m) => r.on_disabled_hover_text(format!("{tip}\n\nUnavailable: {m}")),
                Ok(()) => r,
            };
            r.clicked()
        };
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
            ui.label(RichText::new("Br / Fc").strong());
            for kind in [
                OpKind::Envelope,
                OpKind::MfskClock,
                OpKind::Acf,
                OpKind::Ccf,
            ] {
                let op = Operation::new(kind);
                if button(ui, kind.label(), kind.tooltip(), op.check(signal, sel)) {
                    if kind == OpKind::Ccf {
                        actions.push(ViewAction::Ccf);
                    } else {
                        actions.push(ViewAction::Op(op));
                    }
                }
            }
            ui.separator();
            if button(
                ui,
                "Spectrum",
                "Averaged high-resolution spectrum of the V fragment (whole signal without V \
                 markers), zoomed to the H band",
                sel_check(false),
            ) {
                actions.push(ViewAction::Spectrum);
            }
            if button(
                ui,
                "ADP",
                "Auto Define Parameters: estimate Br from the V × H selection (1–20 s \
                 recommended) with both clock detectors. Not guaranteed — check it, or enter \
                 Br by hand in the Params bar.",
                sel_check(false),
            ) {
                actions.push(ViewAction::Adp);
            }
            if button(
                ui,
                "Measure Freq",
                "Measurement of Freq: precise frequency of the strongest spectral line in the \
                 H band over the V fragment (≤ 0.01 Hz on clean tones), with SNR and accuracy",
                sel_check(false),
            ) {
                actions.push(ViewAction::MeasureFreq);
            }
            ui.separator();
            let vh = || -> Result<(), String> {
                if sel.time.is_none() || sel.freq.is_none() {
                    return Err(
                        "set the V and H markers (time and band of the signal) first".into(),
                    );
                }
                sel_check(true)
            };
            if button(
                ui,
                "Harmonics",
                "Involution X^N: spectrum of the V × H selection raised to the power N; the line \
                 N·Fc gives the carrier and the n-Ary of PSK/QAM",
                vh(),
            ) {
                actions.push(ViewAction::Harmonics);
            }
            if button(
                ui,
                "PhasePlane",
                "PhasePlane: coherent PSK/QAM demodulator (constellation, angles, eye, bit stream, \
                 ISD corrector) on the V × H selection; uses the Br / Carrier of the Params bar",
                vh(),
            ) {
                actions.push(ViewAction::PhasePlane);
            }
            ui.separator();
            ui.label(RichText::new("FSK").strong());
            let pd = Operation::new(OpKind::PhaseDetector);
            if button(
                ui,
                "Phase detector",
                OpKind::PhaseDetector.tooltip(),
                pd.check(signal, sel),
            ) {
                actions.push(ViewAction::OpWave(pd));
            }
            if button(
                ui,
                "AOF",
                "AOF — approximation by one frequency: a sliding block of the V × H selection \
                 is fitted by one tone (time × frequency points); histogram mode gives the \
                 number of tones and their spacing",
                vh(),
            ) {
                actions.push(ViewAction::Aof);
            }
            if button(
                ui,
                "OFDM",
                "OFDM module on the V × H selection: Find CT (correlation triangle), ADP (exact \
                 Br, offset, channels), Calculator K, channel constellations (O-1…O-36). Keep \
                 2–3 empty channels on each side of the H band and no pauses in the V fragment",
                vh(),
            ) {
                actions.push(ViewAction::Ofdm);
            }
            ui.separator();
            let measured = params.baud_rate.map(|b| b.value);
            let nominal = self.nominal_br.unwrap_or_else(|| {
                measured.map_or(2400.0, sa_analysis::measure::nearest_standard_br)
            });
            let mut op = Operation::new(OpKind::CorrectBr);
            op.params.br_measured = measured;
            op.params.br_nominal = Some(nominal);
            let check = if measured.is_none() {
                Err(
                    "set the measured Br first (ADP or Measurement of Freq → Set as Br, or \
                     type it in the Params bar)"
                        .to_string(),
                )
            } else {
                op.check(signal, sel)
            };
            let tip = format!(
                "{}\n\nMeasured (document Br): {}; nominal: {nominal} Bd.",
                OpKind::CorrectBr.tooltip(),
                measured.map_or("not set".into(), |m| format!("{m} Bd"))
            );
            if button(ui, "Correct Br", &tip, check) {
                actions.push(ViewAction::Op(op));
            }
            let mut n = nominal;
            // The suggestion only makes sense once the document has a Br.
            if measured.is_some()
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
        });
    }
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
