//! WaveForm (WF) window (W-1..W-7, W-9) and, in lag mode, the ACF window (T-10).
//!
//! * Time-domain plot of the document: real signals as one trace, I/Q as I and Q (optionally
//!   |z|), min/max-decimated to the screen through a background-built [`Pyramid`] so that
//!   overloads and spikes stay visible at any zoom (W-1).
//! * Horizontal zoom (Cmd/Ctrl + wheel, buttons), pan (wheel, middle drag), vertical scale and
//!   offset or auto fit, quick zoom to the V fragment, full-screen toggle (W-2).
//! * V markers shared with the sonogram (G-4): left-drag sets them, dragging a marker moves it;
//!   readout of the marker positions, Δt (`MM:SS.mmm.uuu`) and 1/Δt; quick frequency of the V
//!   fragment by zero crossings (W-5).
//! * LPF with cut-off and number of cycles (W-3), HPF / DC-block (W-4), Copy fragment (W-6),
//!   ACF → new window, CCF drawn over the signal with the used fragment in yellow (W-7),
//!   Save As (W-9) — each derived signal opens as a new document (G-3).
//!
//! Lag mode (ACF documents): x in milliseconds of lag, marker readout Δlag and 1/Δlag, and a
//! list of the strongest ACF peaks with their lag and 1/lag.

use std::sync::Arc;

use eframe::egui::{self, Color32, PointerButton, RichText};
use egui_plot::{Line, Plot, PlotPoint, Span, Text, VLine};
use sa_analysis::{OpKind, Operation};
use sa_core::format::{format_hz, format_mmss};
use sa_core::{Samples, Selection, Signal, SignalKind};
use sa_jobs::{JobHandle, JobOutcome};

use crate::plot_util::{Pyramid, decimate, trim_num};
use crate::sonogram_view::ViewAction;

/// Largest V fragment for the quick (zero-crossing) frequency measurement.
const QUICK_MAX: usize = 1 << 22;
const MARKER: Color32 = Color32::from_rgb(230, 60, 60);
const CCF_COLOR: Color32 = Color32::from_rgb(255, 90, 200);
const FRAG_COLOR: Color32 = Color32::from_rgba_premultiplied(120, 110, 0, 70);

/// What the window shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaveMode {
    /// A signal vs time (WF).
    Signal,
    /// A lag-domain series (ACF document): x is the lag.
    Lag,
}

/// CCF result drawn over the signal (W-7).
#[derive(Debug, Clone)]
pub struct CcfOverlay {
    /// Normalized CCF; value `k` belongs to the start position `k`.
    pub values: Arc<[f32]>,
    /// Its min/max pyramid.
    pub pyr: Arc<Pyramid>,
    /// The fragment that was correlated `[start, end)`.
    pub frag: (usize, usize),
}

/// Everything that needs a full pass over the samples, computed in the background job.
struct OverviewData {
    pyrs: Vec<Pyramid>,
    /// Largest |value| of the displayed components.
    peak: f64,
    /// ACF peaks (lag mode).
    peaks: Vec<LagPeak>,
}

enum Pyr {
    Building(JobHandle<OverviewData>),
    Ready(Arc<Vec<Pyramid>>),
    Failed,
}

/// An ACF peak (lag mode).
#[derive(Debug, Clone, Copy)]
struct LagPeak {
    lag: usize,
    value: f32,
}

/// State of one WF (or ACF) window.
pub struct WaveView {
    salt: u64,
    mode: WaveMode,
    sr: f64,
    len: usize,
    kind: SignalKind,
    peak: f64,
    pyr: Pyr,
    show_i: bool,
    show_q: bool,
    show_mag: bool,
    auto_y: bool,
    gain: f64,
    offset: f64,
    pending_x: Option<(f64, f64)>,
    pending_reset: bool,
    lpf_fc: f64,
    lpf_cycles: u32,
    hpf_fc: f64,
    /// CCF overlay (W-7).
    pub ccf: Option<CcfOverlay>,
    quick: Option<String>,
    /// Full-screen toggle (W-2): the app maximizes the window.
    pub fullscreen: bool,
    /// Fixed end of a V-marker drag, samples.
    drag: Option<usize>,
    readout: String,
    peaks: Vec<LagPeak>,
    /// `true` if this view is the main body of its document window (offers "Sonogram").
    pub is_main: bool,
    /// The values are in Hz (phase-detector output, W-8): set by the app from the document.
    pub hz_scale: bool,
    /// "Sum" mode: level histogram with Count freqs (W-8).
    pub sum: bool,
    hist: crate::hist_panel::HistPanel,
}

impl std::fmt::Debug for WaveView {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WaveView")
            .field("salt", &self.salt)
            .field("mode", &self.mode)
            .finish_non_exhaustive()
    }
}

fn components(s: &Samples) -> usize {
    match s {
        Samples::Real(_) => 1,
        Samples::Complex(_) => 3,
    }
}

/// Sample `i` of component `c` (real: 0; complex: 0 = I, 1 = Q, 2 = |z|).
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

impl WaveView {
    /// New view of `signal`; the min/max pyramid is built in the background.
    pub fn new(salt: u64, signal: &Signal, mode: WaveMode) -> WaveView {
        let samples = signal.samples.clone();
        let len = samples.len();
        // All full passes over the samples (pyramids, peak level, ACF peaks) run here, never
        // on the UI thread.
        let handle = sa_jobs::spawn("waveform overview", move |ctx| {
            let mut pyrs = Vec::new();
            for c in 0..components(&samples) {
                ctx.check()?;
                pyrs.push(Pyramid::build(len, |i| comp(&samples, c, i)));
            }
            let samples_ref = &samples;
            let peak = pyrs
                .iter()
                .enumerate()
                .take(2)
                .filter_map(|(c, p)| p.range(0, len, &|i| comp(samples_ref, c, i)))
                .fold(0.0f64, |a, (lo, hi)| {
                    a.max(f64::from(lo.abs())).max(f64::from(hi.abs()))
                })
                .max(1e-12);
            ctx.check()?;
            let peaks = if mode == WaveMode::Lag {
                lag_peaks(samples.as_real().unwrap_or(&[]), 8)
            } else {
                Vec::new()
            };
            Ok(OverviewData { pyrs, peak, peaks })
        });
        let sr = signal.info.sample_rate;
        WaveView {
            salt,
            mode,
            sr,
            len,
            kind: signal.info.kind,
            peak: 1.0,
            pyr: Pyr::Building(handle),
            show_i: true,
            show_q: true,
            show_mag: false,
            auto_y: true,
            gain: 1.0,
            offset: 0.0,
            pending_x: None,
            pending_reset: false,
            lpf_fc: (sr / 20.0).round().max(1.0),
            lpf_cycles: 1,
            hpf_fc: 30.0f64.min(sr / 4.0),
            ccf: None,
            quick: None,
            fullscreen: false,
            drag: None,
            readout: String::new(),
            peaks: Vec::new(),
            is_main: false,
            hz_scale: false,
            sum: false,
            hist: crate::hist_panel::HistPanel::new(salt),
        }
    }

    /// `true` once the overview is ready (screenshot mode).
    pub fn is_settled(&mut self) -> bool {
        self.poll();
        !matches!(self.pyr, Pyr::Building(_)) && (!self.sum || self.hist.is_settled())
    }

    /// Markers of the histogram panel (for the demodulators, W-6).
    pub fn hist_markers(&self) -> Option<(f64, f64)> {
        match self.hist.markers {
            [Some(a), Some(b)] => Some((a.min(b), a.max(b))),
            _ => None,
        }
    }

    /// Grid size found by Count freqs in the histogram panel.
    pub fn hist_grid(&self) -> Option<usize> {
        self.hist.grid().map(|g| g.n)
    }

    /// Screenshot mode: show the histogram with markers and run Count freqs.
    pub fn startup_hist(&mut self, signal: &Signal, sel: &Selection, lo: f64, hi: f64) {
        self.sum = true;
        self.hist.markers = [Some(lo), Some(hi)];
        self.hist.start_count(signal, sel);
    }

    fn poll(&mut self) {
        if let Pyr::Building(h) = &mut self.pyr
            && let Some(o) = h.take_result()
        {
            self.pyr = match o {
                JobOutcome::Done(d) => {
                    self.peak = d.peak;
                    self.peaks = d.peaks;
                    Pyr::Ready(Arc::new(d.pyrs))
                }
                _ => Pyr::Failed,
            };
        }
    }

    /// Default LPF cut-off from the session's Br when the WF module opens (SA 6.0.6.3: "the
    /// remembered values are used as default settings"); clamped to 1 Hz … Fd/2.
    pub fn set_lpf_default(&mut self, br: f64) {
        if br.is_finite() && br > 0.0 {
            self.lpf_fc = br.clamp(1.0, (self.sr / 2.0).max(1.0));
        }
    }

    /// Zoom to the V fragment in the next frame (W-2 quick zoom).
    pub fn zoom_to(&mut self, sel: &Selection) {
        if let Some((a, b)) = sel.time_clamped(self.len) {
            let pad = (b - a) as f64 * 0.02;
            self.pending_x = Some((self.x_of(a as f64 - pad), self.x_of(b as f64 + pad)));
        }
    }

    /// Show the whole signal in the next frame (e.g. to see all CCF peaks).
    pub fn show_all(&mut self) {
        self.pending_reset = true;
    }

    /// x coordinate of (fractional) sample `i`: seconds, or ms of lag.
    fn x_of(&self, i: f64) -> f64 {
        match self.mode {
            WaveMode::Signal => i / self.sr,
            WaveMode::Lag => 1000.0 * i / self.sr,
        }
    }

    fn dx(&self) -> f64 {
        self.x_of(1.0)
    }

    /// Draw the window body.
    pub fn ui(
        &mut self,
        ui: &mut egui::Ui,
        sel: &mut Selection,
        signal: &Signal,
    ) -> Vec<ViewAction> {
        self.poll();
        let mut actions = Vec::new();
        self.toolbar(ui, sel, signal, &mut actions);
        if self.mode == WaveMode::Signal {
            self.filter_bar(ui, sel, signal, &mut actions);
        }
        let info_h = 26.0;
        let side = if self.mode == WaveMode::Lag && !self.peaks.is_empty() {
            310.0
        } else if self.sum && self.mode == WaveMode::Signal {
            330.0
        } else {
            0.0
        };
        let h = (ui.available_height() - info_h).max(120.0);
        ui.horizontal(|ui| {
            let w = (ui.available_width() - side).max(200.0);
            ui.allocate_ui_with_layout(
                egui::vec2(w, h),
                egui::Layout::top_down(egui::Align::Min),
                |ui| self.plot(ui, sel, signal, h, &mut actions),
            );
            if side > 0.0 {
                ui.vertical(|ui| {
                    ui.set_width(side - 10.0);
                    if self.mode == WaveMode::Lag {
                        self.peak_panel(ui, sel);
                    } else {
                        for a in self.hist.ui(ui, signal, sel, self.hz_scale, h) {
                            match a {
                                crate::hist_panel::HistAction::SetGrid(n, shift) => {
                                    actions.push(ViewAction::SetGrid(n, shift));
                                }
                            }
                        }
                    }
                });
            }
        });
        self.info_row(ui, sel);
        actions
    }

    fn toolbar(
        &mut self,
        ui: &mut egui::Ui,
        sel: &Selection,
        signal: &Signal,
        actions: &mut Vec<ViewAction>,
    ) {
        ui.horizontal_wrapped(|ui| {
            if ui
                .add_enabled(sel.time.is_some(), egui::Button::new("Zoom to V"))
                .on_hover_text("Zoom to the fragment between the V markers")
                .on_disabled_hover_text("Set the V markers first (left-drag in the plot)")
                .clicked()
            {
                self.zoom_to(sel);
            }
            if ui
                .button("Full")
                .on_hover_text("Show the whole signal")
                .clicked()
            {
                self.pending_reset = true;
            }
            ui.separator();
            ui.toggle_value(&mut self.auto_y, "Auto Y")
                .on_hover_text("Fit the vertical scale to the visible data");
            ui.add_enabled_ui(!self.auto_y, |ui| {
                ui.label("Scale ×");
                ui.add(
                    egui::DragValue::new(&mut self.gain)
                        .range(0.01..=1.0e6)
                        .speed(0.02)
                        .max_decimals(3),
                )
                .on_hover_text("Vertical magnification relative to the signal's peak");
                ui.label("Offset");
                ui.add(
                    egui::DragValue::new(&mut self.offset)
                        .speed(self.peak / 200.0)
                        .max_decimals(6),
                )
                .on_hover_text("Level shown at the centre of the plot (offset from zero)");
            });
            if self.kind == SignalKind::Complex && self.mode == WaveMode::Signal {
                ui.separator();
                ui.checkbox(&mut self.show_i, "I");
                ui.checkbox(&mut self.show_q, "Q");
                ui.checkbox(&mut self.show_mag, "|z|");
            }
            if self.mode == WaveMode::Signal {
                ui.separator();
                ui.toggle_value(&mut self.sum, "Sum").on_hover_text(
                    "Histogram of the levels with H markers and Count freqs (W-8): green when \
                     the values are in Hz (phase detector), light blue otherwise",
                );
            }
            ui.separator();
            ui.toggle_value(&mut self.fullscreen, "Full screen")
                .on_hover_text("Maximize this window (toggle)");
            if self.is_main && self.mode == WaveMode::Signal && ui.button("Sonogram").clicked() {
                actions.push(ViewAction::ShowSonogram);
            }
            if ui.button("Save As…").clicked() {
                actions.push(ViewAction::SaveAs);
            }
            if self.mode == WaveMode::Lag {
                ui.separator();
                ui.label(
                    RichText::new(format!(
                        "{} lags, {} per sample",
                        signal.info.len,
                        lag_text(1.0 / self.sr)
                    ))
                    .weak(),
                );
            }
        });
    }

    fn filter_bar(
        &mut self,
        ui: &mut egui::Ui,
        sel: &Selection,
        signal: &Signal,
        actions: &mut Vec<ViewAction>,
    ) {
        let sr = self.sr;
        ui.horizontal_wrapped(|ui| {
            let mut lp = Operation::new(OpKind::Lowpass);
            lp.params.cutoff_hz = Some(self.lpf_fc);
            lp.params.passes = Some(self.lpf_cycles);
            op_button(ui, &lp, signal, sel, "LPF", actions);
            ui.add(
                egui::DragValue::new(&mut self.lpf_fc)
                    .range(1.0..=sr / 2.0 * 0.98)
                    .speed(1.0)
                    .max_decimals(3)
                    .suffix(" Hz"),
            )
            .on_hover_text(format!(
                "LPF cut-off (−6 dB per cycle), 1 Hz … Fd/2.\nResponse of {} cycle(s): {:.1} dB at \
                 2 × cut-off, {:.1} dB at 4 × cut-off (bilinear Butterworth, zero phase).",
                self.lpf_cycles,
                10.0 * sa_dsp::iir::lowpass_gain_digital(
                    2.0 * self.lpf_fc,
                    self.lpf_fc,
                    self.lpf_cycles,
                    sr
                )
                .max(1e-30)
                .log10()
                    * 2.0,
                10.0 * sa_dsp::iir::lowpass_gain_digital(
                    (4.0 * self.lpf_fc).min(sr / 2.0),
                    self.lpf_fc,
                    self.lpf_cycles,
                    sr
                )
                .max(1e-30)
                .log10()
                    * 2.0
            ));
            egui::ComboBox::from_id_salt(("lpf_list", self.salt))
                .width(20.0)
                .selected_text("")
                .show_ui(ui, |ui| {
                    for f in [10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0] {
                        if f < sr / 2.0 {
                            ui.selectable_value(&mut self.lpf_fc, f, format!("{f} Hz"));
                        }
                    }
                });
            ui.label("cycles");
            ui.add(egui::DragValue::new(&mut self.lpf_cycles).range(1..=sa_dsp::iir::MAX_CYCLES))
                .on_hover_text("Number of soft filtering passes");
            ui.separator();
            let mut hp = Operation::new(OpKind::Highpass);
            hp.params.cutoff_hz = Some(self.hpf_fc);
            op_button(ui, &hp, signal, sel, "HPF", actions);
            ui.add(
                egui::DragValue::new(&mut self.hpf_fc)
                    .range(0.01..=sr / 2.0 * 0.98)
                    .speed(0.5)
                    .max_decimals(3)
                    .suffix(" Hz"),
            )
            .on_hover_text("HPF / DC-block cut-off (e.g. 8 or 30 Hz)");
            ui.separator();
            op_button(
                ui,
                &Operation::new(OpKind::Copy),
                signal,
                sel,
                "Copy fragment",
                actions,
            );
            op_button(
                ui,
                &Operation::new(OpKind::Acf),
                signal,
                sel,
                "ACF",
                actions,
            );
            let ccf = Operation::new(OpKind::Ccf);
            let check = ccf.check(signal, sel);
            let r = ui
                .add_enabled(check.is_ok(), egui::Button::new("CCF"))
                .on_hover_text(
                    "CCF of the V fragment with the whole signal, drawn over the signal; the \
                     fragment is highlighted in yellow",
                );
            let r = match &check {
                Err(m) => r.on_disabled_hover_text(format!("Unavailable: {m}")),
                Ok(()) => r,
            };
            if r.clicked() {
                actions.push(ViewAction::Ccf);
            }
            if self.ccf.is_some() && ui.small_button("Clear CCF").clicked() {
                self.ccf = None;
            }
            ui.separator();
            let quick_ok = sel
                .time_clamped(self.len)
                .is_some_and(|(a, b)| b - a >= 3 && b - a <= QUICK_MAX);
            if ui
                .add_enabled(quick_ok, egui::Button::new("Freq"))
                .on_hover_text(
                    "Quick frequency of the V fragment (zero crossings; I/Q: mean phase step)",
                )
                .on_disabled_hover_text("Set the V markers around a few periods first")
                .clicked()
                && let Some((a, b)) = sel.time_clamped(self.len)
            {
                let frag = sa_dsp::pointwise::copy_range(&signal.samples, (a, b));
                self.quick = Some(match sa_dsp::measure::quick_freq(&frag, self.sr) {
                    Some(f) => format!("f ≈ {}", format_hz(f, 3)),
                    None => "f: no periods found".into(),
                });
            }
            ui.separator();
            let markers = self.hist_markers();
            if ui
                .button("FSK-2")
                .on_hover_text(
                    "Send the V fragment (whole signal without V markers) to the FSK-2 \
                     demodulator (W-6); the histogram markers become its level markers",
                )
                .clicked()
            {
                actions.push(ViewAction::FskDemod { levels: 2, markers });
            }
            if ui
                .button("MFSK")
                .on_hover_text(
                    "Send the V fragment to the universal MFSK demodulator (W-6); levels from \
                     Count freqs (or n-Ary), markers from the histogram",
                )
                .clicked()
            {
                let levels = self.hist_grid().map_or(0, |n| n as u32);
                actions.push(ViewAction::FskDemod { levels, markers });
            }
            if ui
                .button("VMW")
                .on_hover_text(
                    "Raster display of the signal (V-1): rows of the V-marker Δt, stacked top \
                     down",
                )
                .clicked()
            {
                actions.push(ViewAction::Vmw);
            }
            ui.separator();
            if ui
                .button("Measure Freq")
                .on_hover_text("Measurement of Freq (precise, spectral) of the V fragment")
                .clicked()
            {
                actions.push(ViewAction::MeasureFreq);
            }
            if ui
                .button("Spectrum")
                .on_hover_text("Averaged spectrum of the V fragment (or the whole signal)")
                .clicked()
            {
                actions.push(ViewAction::Spectrum);
            }
        });
    }

    fn plot(
        &mut self,
        ui: &mut egui::Ui,
        sel: &mut Selection,
        signal: &Signal,
        height: f32,
        actions: &mut Vec<ViewAction>,
    ) {
        let samples = &signal.samples;
        let len = self.len;
        let dx = self.dx();
        let dur_x = self.x_of(len as f64);
        let pyr = match &self.pyr {
            Pyr::Ready(p) => Some(Arc::clone(p)),
            _ => None,
        };
        let lag = self.mode == WaveMode::Lag;
        let sr = self.sr;
        let label_fmt = move |name: &str, p: &PlotPoint| -> String {
            let x = if lag {
                lag_text(p.x / 1000.0)
            } else {
                format_mmss(p.x)
            };
            let pre = if name.is_empty() {
                String::new()
            } else {
                format!("{name}\n")
            };
            format!("{pre}{x}\n{:.6}", p.y)
        };
        // With a CCF: its own lane below the signal, x-linked, fixed ±1 axis (W-7).
        let lane_h = if self.ccf.is_some() {
            (height * 0.36).max(80.0)
        } else {
            0.0
        };
        let main_h = (height - lane_h).max(80.0);
        let link = egui::Id::unique(("wf_link", self.salt));
        let plot = Plot::new(("wf_plot", self.salt))
            .height(main_h)
            .y_axis_min_width(56.0)
            .link_axis(link, egui::Vec2b::new(true, false))
            .link_cursor(link, egui::Vec2b::new(true, false))
            .allow_boxed_zoom(false)
            .allow_double_click_reset(true)
            .pan_pointer_button(PointerButton::Middle)
            .allow_zoom(egui::Vec2b::new(true, self.auto_y))
            .allow_scroll(egui::Vec2b::new(true, false))
            .x_axis_label(if lag { "lag, ms" } else { "time, s" })
            .y_axis_label(if lag { "r" } else { "level" })
            .label_formatter(move |h| match h {
                egui_plot::HoverPosition::NearDataPoint {
                    plot_name,
                    position,
                    ..
                } => Some(label_fmt(plot_name, position)),
                egui_plot::HoverPosition::Elsewhere { position } => Some(label_fmt("", position)),
            })
            .auto_bounds(egui::Vec2b::new(false, self.auto_y))
            .default_x_bounds(0.0, dur_x.max(dx));
        let auto_y = self.auto_y;
        let (gain, offset, peak) = (self.gain, self.offset, self.peak);
        let pending_x = self.pending_x.take();
        let reset = std::mem::take(&mut self.pending_reset);
        let shows = [
            self.kind == SignalKind::Real || self.show_i,
            self.kind == SignalKind::Complex && self.show_q,
            self.kind == SignalKind::Complex && self.show_mag,
        ];
        let ccf = self.ccf.clone();
        let mut drag = self.drag;
        let mut readout = String::new();
        let mut new_sel = *sel;
        let x_of = |i: f64| if lag { 1000.0 * i / sr } else { i / sr };
        let sample_of = |x: f64| {
            let i = if lag { x * sr / 1000.0 } else { x * sr };
            i.round().clamp(0.0, len as f64) as usize
        };
        let resp = plot.show(ui, |pu| {
            if reset {
                pu.set_plot_bounds_x(0.0..=dur_x.max(dx));
                pu.set_auto_bounds(egui::Vec2b::new(false, true));
            } else if let Some((a, b)) = pending_x {
                pu.set_plot_bounds_x(a..=b);
            }
            if !auto_y {
                let r = peak / gain.max(1e-9);
                pu.set_plot_bounds_y(offset - r..=offset + r);
            }
            let b = pu.plot_bounds();
            let px = (pu.transform().frame().width() as usize).max(16);
            let xr = (b.min()[0], b.max()[0]);
            let names = match signal.info.kind {
                SignalKind::Real => ["Signal", "", ""],
                SignalKind::Complex => ["I", "Q", "|z|"],
            };
            let colors = [
                Color32::from_rgb(80, 170, 255),
                Color32::from_rgb(255, 160, 60),
                Color32::from_rgb(120, 220, 120),
            ];
            // Fragment used by the CCF (yellow, W-7).
            if let Some(c) = &ccf {
                pu.span(
                    Span::new("", x_of(c.frag.0 as f64)..=x_of(c.frag.1 as f64)).fill(FRAG_COLOR),
                );
            }
            for (c, show) in shows.iter().enumerate() {
                if !*show {
                    continue;
                }
                let raw = |i: usize| comp(samples, c, i);
                let pts = decimate(
                    len,
                    0.0,
                    dx,
                    xr,
                    px,
                    &raw,
                    pyr.as_ref().and_then(|p| p.get(c)),
                    &|y| y,
                );
                pu.line(Line::new(names[c], pts).color(colors[c]).width(1.0));
            }
            // V markers.
            if let Some((s, e)) = new_sel.time {
                pu.span(
                    Span::new("V", x_of(s as f64)..=x_of(e as f64))
                        .fill(Color32::from_rgba_unmultiplied(230, 60, 60, 22)),
                );
                for t in [s, e] {
                    pu.vline(VLine::new("", x_of(t as f64)).color(MARKER).width(1.5));
                }
            }
            if lag {
                for (i, p) in self.peaks.iter().take(3).enumerate() {
                    let x = x_of(p.lag as f64);
                    pu.text(
                        Text::new(
                            "",
                            PlotPoint::new(x, f64::from(p.value)),
                            RichText::new(format!("{}", i + 1)).color(Color32::YELLOW),
                        )
                        .anchor(egui::Align2::CENTER_BOTTOM),
                    );
                }
            }
            // Interaction: left-drag sets the V markers, a marker line can be grabbed.
            let r = pu.response().clone();
            let tr = *pu.transform();
            let pointer = pu.pointer_coordinate();
            if let Some(p) = pointer {
                let i = sample_of(p.x);
                readout = if lag {
                    format!("lag {}   r {:.4}", lag_text(i as f64 / sr), p.y)
                } else {
                    format!("t {}   {:.6}", format_mmss(i as f64 / sr), p.y)
                };
            }
            if r.drag_started_by(PointerButton::Primary)
                && let Some(p) = pointer
            {
                let at = sample_of(p.x);
                let near = |t: usize| {
                    (tr.position_from_point_x(x_of(t as f64)) - tr.position_from_point_x(p.x)).abs()
                        <= 5.0
                };
                drag = Some(match new_sel.time {
                    Some((s, e)) if near(s) => e,
                    Some((s, e)) if near(e) => s,
                    _ => at,
                });
            }
            if r.dragged_by(PointerButton::Primary)
                && let (Some(fixed), Some(p)) = (drag, pointer)
            {
                new_sel = new_sel.with_time(fixed, sample_of(p.x));
            }
            if r.drag_stopped() {
                drag = None;
            }
        });
        if let Some(c) = &ccf {
            let complex = signal.info.kind == SignalKind::Complex;
            let ymin = if complex { -0.05 } else { -1.05 };
            let frag = (x_of(c.frag.0 as f64), x_of(c.frag.1 as f64));
            Plot::new(("wf_ccf", self.salt))
                .height(lane_h - 4.0)
                .y_axis_min_width(56.0)
                .link_axis(link, egui::Vec2b::new(true, false))
                .link_cursor(link, egui::Vec2b::new(true, false))
                .allow_boxed_zoom(false)
                .pan_pointer_button(PointerButton::Middle)
                .allow_zoom(egui::Vec2b::new(true, false))
                .allow_scroll(egui::Vec2b::new(true, false))
                .allow_drag(egui::Vec2b::new(true, false))
                .default_y_bounds(ymin, 1.15)
                .auto_bounds(egui::Vec2b::new(false, false))
                .y_axis_label(if complex { "|CCF|" } else { "CCF" })
                .show(ui, |pu| {
                    pu.set_plot_bounds_y(ymin..=1.15);
                    let b = pu.plot_bounds();
                    let px = (pu.transform().frame().width() as usize).max(16);
                    pu.span(Span::new("", frag.0..=frag.1).fill(FRAG_COLOR));
                    let v = &c.values;
                    let raw = |i: usize| v[i];
                    let pts = decimate(
                        v.len(),
                        0.0,
                        dx,
                        (b.min()[0], b.max()[0]),
                        px,
                        &raw,
                        Some(&c.pyr),
                        &|y| y,
                    );
                    pu.line(Line::new("CCF", pts).color(CCF_COLOR).width(1.2));
                    pu.hline(egui_plot::HLine::new("", 1.0).color(Color32::from_gray(140)));
                    pu.text(
                        Text::new(
                            "",
                            PlotPoint::new(frag.0, 1.12),
                            RichText::new("CCF fragment").color(Color32::from_rgb(200, 160, 0)),
                        )
                        .anchor(egui::Align2::LEFT_TOP),
                    );
                });
        }
        self.drag = drag;
        self.readout = readout;
        if new_sel != *sel {
            *sel = new_sel;
            self.quick = None;
        }
        resp.response.context_menu(|ui| {
            if ui.button("Save As…").clicked() {
                actions.push(ViewAction::SaveAs);
                ui.close();
            }
            if lag {
                return;
            }
            if ui
                .add_enabled(sel.time.is_some(), egui::Button::new("Copy fragment"))
                .clicked()
            {
                actions.push(ViewAction::OpWave(Operation::new(OpKind::Copy)));
                ui.close();
            }
            if ui.button("ACF").clicked() {
                actions.push(ViewAction::OpWave(Operation::new(OpKind::Acf)));
                ui.close();
            }
            if ui
                .add_enabled(
                    Operation::new(OpKind::Ccf).check(signal, sel).is_ok(),
                    egui::Button::new("CCF"),
                )
                .clicked()
            {
                actions.push(ViewAction::Ccf);
                ui.close();
            }
            if ui.button("Spectrum").clicked() {
                actions.push(ViewAction::Spectrum);
                ui.close();
            }
            if ui.button("Measurement of Freq").clicked() {
                actions.push(ViewAction::MeasureFreq);
                ui.close();
            }
        });
    }

    fn peak_panel(&mut self, ui: &mut egui::Ui, sel: &mut Selection) {
        ui.label(RichText::new("ACF peaks").strong());
        egui::Grid::new(("lag_peaks", self.salt))
            .num_columns(4)
            .striped(true)
            .show(ui, |ui| {
                ui.label("#");
                ui.label("lag");
                ui.label("1/lag");
                ui.label("r");
                ui.end_row();
                for (i, p) in self.peaks.clone().iter().enumerate() {
                    let t = p.lag as f64 / self.sr;
                    if ui
                        .selectable_label(false, format!("{}", i + 1))
                        .on_hover_text("Put the V markers at lag 0 and this peak")
                        .clicked()
                    {
                        *sel = sel.with_time(0, p.lag);
                    }
                    ui.label(RichText::new(lag_text(t)).monospace());
                    ui.label(RichText::new(format_hz(1.0 / t, 3)).monospace());
                    ui.label(RichText::new(format!("{:.3}", p.value)).monospace());
                    ui.end_row();
                }
            });
    }

    fn info_row(&self, ui: &mut egui::Ui, sel: &Selection) {
        ui.horizontal(|ui| {
            let field = |ui: &mut egui::Ui, k: &str, v: String| {
                ui.label(RichText::new(k).strong());
                egui::Frame::new()
                    .fill(ui.visuals().extreme_bg_color)
                    .inner_margin(egui::Margin::symmetric(4, 1))
                    .corner_radius(2.0)
                    .show(ui, |ui| ui.label(RichText::new(v).monospace()));
            };
            match sel.time {
                Some((s, e)) => {
                    let (t0, t1) = (s as f64 / self.sr, e as f64 / self.sr);
                    let dt = t1 - t0;
                    if self.mode == WaveMode::Lag {
                        field(ui, "Lag 1", lag_text(t0));
                        field(ui, "Lag 2", lag_text(t1));
                        field(ui, "Δlag", lag_text(dt));
                    } else {
                        field(ui, "F", format_mmss(t0));
                        field(ui, "G", format_mmss(t1));
                        field(ui, "D", format_mmss(dt));
                    }
                    field(
                        ui,
                        if self.mode == WaveMode::Lag {
                            "1/Δlag"
                        } else {
                            "E"
                        },
                        if dt > 0.0 {
                            format_hz(1.0 / dt, 4)
                        } else {
                            "-".into()
                        },
                    );
                }
                None => {
                    ui.label(
                        RichText::new("Left-drag to set the V markers; middle-drag or wheel to pan, Cmd/Ctrl+wheel to zoom")
                            .weak(),
                    );
                }
            }
            if let Some(q) = &self.quick {
                ui.separator();
                ui.label(RichText::new(q).strong());
            }
            ui.separator();
            ui.label(RichText::new(&self.readout).monospace().size(12.0));
            match self.pyr {
                Pyr::Building(_) => {
                    ui.label(RichText::new("building overview… (preview)").weak());
                }
                Pyr::Failed => {
                    ui.label(RichText::new("overview unavailable (preview)").weak());
                }
                Pyr::Ready(_) => {}
            }
        });
    }
}

/// Add an operation button (disabled with the reason when `check` fails).
fn op_button(
    ui: &mut egui::Ui,
    op: &Operation,
    signal: &Signal,
    sel: &Selection,
    label: &str,
    actions: &mut Vec<ViewAction>,
) {
    let check = op.check(signal, sel);
    let tip = op.kind.tooltip();
    let r = ui
        .add_enabled(check.is_ok(), egui::Button::new(label))
        .on_hover_text(tip);
    let r = match &check {
        Err(m) => r.on_disabled_hover_text(format!("{tip}\n\nUnavailable: {m}")),
        Ok(()) => r,
    };
    if r.clicked() {
        actions.push(ViewAction::OpWave(*op));
    }
}

/// Lag/time in ms with µs resolution, e.g. `"12.345 ms"` (seconds above 10 s).
pub fn lag_text(t: f64) -> String {
    if t.abs() >= 10.0 {
        format!("{} s", trim_num(t, 6))
    } else {
        format!("{:.3} ms", t * 1000.0)
    }
}

/// The strongest ACF peaks beyond the zero-lag lobe (first local minimum), at least that far
/// apart, best first.
fn lag_peaks(r: &[f32], n: usize) -> Vec<LagPeak> {
    if r.len() < 4 {
        return Vec::new();
    }
    let mut k0 = 1;
    while k0 + 1 < r.len() && r[k0 + 1] <= r[k0] {
        k0 += 1;
    }
    let sep = k0.max(2);
    let mut cand: Vec<LagPeak> = (k0.max(1)..r.len() - 1)
        .filter(|&k| r[k] > r[k - 1] && r[k] >= r[k + 1] && r[k] > 0.0)
        .map(|k| LagPeak {
            lag: k,
            value: r[k],
        })
        .collect();
    cand.sort_by(|a, b| b.value.total_cmp(&a.value));
    let mut out: Vec<LagPeak> = Vec::new();
    for c in cand {
        if out.iter().all(|o| o.lag.abs_diff(c.lag) >= sep) {
            out.push(c);
            if out.len() == n {
                break;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lag_peaks_skip_zero_lobe() {
        let r: Vec<f32> = (0..2000)
            .map(|k| {
                let t = k as f32 / 100.0;
                (std::f32::consts::TAU * t).cos() * (-t / 10.0).exp()
            })
            .collect();
        let p = lag_peaks(&r, 3);
        assert_eq!(p[0].lag, 100);
        assert_eq!(p[1].lag, 200);
        assert_eq!(lag_text(0.0123456), "12.346 ms");
        assert_eq!(lag_text(12.5), "12.5 s");
    }
}
