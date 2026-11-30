//! PhasePlane window (P-1, P-2, P-10…P-25) with the ISD corrector panel (P-30…P-35).
//!
//! Two modes (P-1): the high-resolution spectrum of the V × H selection (default, as in SA)
//! and the phase plane. The phase plane shows the demodulated symbols of
//! `sa_analysis::phaseplane` as a density heatmap (P-25) or as transitions / trajectory
//! (P-15), absolute or relative (P-16), the angles with their histogram (P-17) and the eye
//! diagram (P-24), with S/N / EVM / MER and lock indicators (P-20). Dynamic display (P-18):
//! Start/Stop plays the symbols back at an adjustable speed with a tail ("relative delay"),
//! brightness and Erase. Br / Carrier / n-Ary are bound to the document's parameters (G-5).
//! Demodulation, spectra and every ISD step run as background jobs (the UI only draws the
//! last result). Several windows can run independently (P-2).

use std::sync::Arc;

use eframe::egui::{self, Color32, Pos2, Rect, RichText, Sense, Stroke, Vec2};
use egui_plot::{Bar, BarChart, Line, Plot, PlotPoints, VLine};
use sa_analysis::isd::{IsdParams, IsdSession, IsdStep};
use sa_analysis::phaseplane::{
    self, BitFormat, ConstellationKind, DemodParams, DemodResult, OffsetMode, PllSpeed, TRAJ_PTS,
};
use sa_core::format::format_hz;
use sa_core::{Complex32, DocId, ParamSource, Selection, SignalParams};
use sa_dsp::spectrum::PowerSpectrum;

use crate::loader::{IsdTask, IsdView};
use crate::plot_util::max_pool;

/// What the window asks the app to do.
#[derive(Debug, Clone, PartialEq)]
pub enum PpAction {
    /// Demodulate with the current parameters.
    Demod,
    /// Compute the high-resolution spectrum.
    Spectrum,
    /// Run an ISD task.
    Isd(IsdTask),
    /// Stop the running ISD job.
    IsdStop,
    /// Save the ISD result as a new document.
    IsdSave,
    /// Open the Harmonics window on the same selection.
    Harmonics,
    /// Load another document into this window (P-23).
    LoadDoc(DocId),
    /// Save the bit stream to a file (E-3).
    SaveBits,
    /// Open the bit stream in the bit viewer (D-30).
    BitViewer(Vec<u8>, String),
}

/// Window mode (P-1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PpMode {
    /// High-resolution spectrum.
    Spectrum,
    /// Phase plane.
    Plane,
}

/// What the phase plane shows (P-15, P-17, P-24).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Display {
    /// Points (density heatmap).
    Points,
    /// Line segments between consecutive symbols.
    Transitions,
    /// Oversampled path between the symbols.
    Trajectory,
    /// Angles on the unit circle with their histogram.
    Angles,
    /// Eye diagram of I and Q.
    Eye,
}

impl Display {
    const ALL: [Display; 5] = [
        Display::Points,
        Display::Transitions,
        Display::Trajectory,
        Display::Angles,
        Display::Eye,
    ];

    fn name(self) -> &'static str {
        match self {
            Display::Points => "Points",
            Display::Transitions => "Transitions",
            Display::Trajectory => "Trajectory",
            Display::Angles => "Angles",
            Display::Eye => "Eye",
        }
    }

    /// Parse a name (screenshot mode).
    pub fn parse(s: &str) -> Option<Display> {
        Display::ALL
            .into_iter()
            .find(|d| d.name().eq_ignore_ascii_case(s.trim()))
    }
}

/// ISD panel state.
#[derive(Debug)]
pub struct IsdPanel {
    /// Shown.
    pub show: bool,
    /// Parameters of a new session.
    pub params: IsdParams,
    /// Current session (None while a job holds it).
    pub session: Option<IsdSession>,
    /// A job is running.
    pub busy: bool,
    /// Display data of the last step.
    pub view: IsdView,
    /// Last error.
    pub error: Option<String>,
    /// Show the corrected constellation (else the original).
    pub show_after: bool,
    /// Incremented with every ISD result (invalidates the cached views).
    pub generation: u64,
}

/// State of one PhasePlane window.
pub struct PhasePlaneWin {
    /// Unique window id.
    pub id: u64,
    /// Document.
    pub doc: DocId,
    /// Document title.
    pub doc_title: String,
    /// Selection used (V × H of the document when opened).
    pub sel: Selection,
    /// Demodulator parameters.
    pub params: DemodParams,
    /// Mode.
    pub mode: PpMode,
    /// Display.
    pub display: Display,
    /// Relative constellation (P-16).
    pub relative: bool,
    /// Last result.
    pub result: Option<Arc<DemodResult>>,
    /// Demodulation running.
    pub computing: bool,
    /// Parameters changed since the last demodulation.
    pub dirty: bool,
    /// Request counter.
    pub request: u64,
    /// Last error.
    pub error: Option<String>,
    /// Spectrum (P-1).
    pub spectrum: Option<Arc<PowerSpectrum>>,
    /// Spectrum running.
    pub sp_computing: bool,
    /// Spectrum requested.
    pub sp_dirty: bool,
    /// Window open.
    pub open: bool,
    /// Dynamic display running (P-18).
    pub playing: bool,
    pos: f64,
    /// Playback speed, symbols per second.
    pub speed: f64,
    /// Tail ("relative delay"), symbols.
    pub tail: usize,
    /// Brightness of the density display.
    pub brightness: f32,
    erase_from: usize,
    /// Continuous: loop the playback (and demodulate two passes).
    pub continuous: bool,
    /// Bit stream panel shown.
    pub show_bits: bool,
    /// Bit stream format.
    pub bit_format: BitFormat,
    /// Differential decoding.
    pub differential: bool,
    /// Swap I/Q before the bit mapping (OQPSK lock state).
    pub swap_iq: bool,
    cache: ViewCache,
    /// ISD panel.
    pub isd: IsdPanel,
    synced: SignalParams,
    texture: Option<egui::TextureHandle>,
    tex_key: Option<TexKey>,
    /// Incremented with every demodulation result: part of every cached view's key.
    result_gen: u64,
    /// Status message (bits saved …).
    pub status: Option<String>,
    /// Screenshot mode: change n-Ary to this after the first result (re-demodulation).
    pub then_n_ary: Option<u32>,
}

impl std::fmt::Debug for PhasePlaneWin {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PhasePlaneWin")
            .field("id", &self.id)
            .field("doc", &self.doc)
            .field("params", &self.params)
            .field("computing", &self.computing)
            .finish_non_exhaustive()
    }
}

/// Results derived from the demodulation for the current view, recomputed only when their
/// key changes (not every frame).
#[derive(Debug, Default)]
struct ViewCache {
    points_key: Option<(u64, usize, usize, bool, u64, bool, bool)>,
    points: Arc<[Complex32]>,
    hist_key: Option<(u64, usize, usize, bool)>,
    hist: Option<(phaseplane::AngleHistogram, Vec<f64>)>,
    bits_key: Option<(u64, BitFormat, bool, bool)>,
    bits_text: String,
}

/// Key of the heatmap texture: range, relative, brightness, angles mode, result generation,
/// ISD generation, ISD before/after, ISD view.
type TexKey = (usize, usize, bool, u32, bool, u64, u64, bool, bool);

/// Characters of the bit stream shown in the panel (Copy / Save use the whole stream).
const BITS_SHOWN: usize = 4096;

/// Points of the transitions view.
const MAX_SEGMENTS: usize = 4000;
/// Traces of the eye diagram.
const MAX_EYE: usize = 300;
/// Heatmap resolution.
const TEX: usize = 320;

impl PhasePlaneWin {
    /// New window on document `doc` with selection `sel` and the document's parameters.
    pub fn new(
        id: u64,
        doc: DocId,
        doc_title: String,
        sel: Selection,
        p: &SignalParams,
        carrier_guess: f64,
    ) -> PhasePlaneWin {
        let mut params = DemodParams {
            carrier: p.carrier.map_or(carrier_guess, |c| c.value),
            br: p.baud_rate.map_or(1200.0, |b| b.value),
            n_ary: p.n_ary.unwrap_or(4),
            ..DemodParams::default()
        };
        if params.n_ary > 4 && !params.n_ary.is_power_of_two() && params.n_ary > 32 {
            params.n_ary = 4;
        }
        PhasePlaneWin {
            id,
            doc,
            doc_title,
            sel,
            params,
            mode: PpMode::Plane,
            display: Display::Points,
            relative: false,
            result: None,
            computing: false,
            dirty: p.baud_rate.is_some(),
            request: 0,
            error: None,
            spectrum: None,
            sp_computing: false,
            sp_dirty: true,
            open: true,
            playing: false,
            pos: 0.0,
            speed: 2000.0,
            tail: 2000,
            brightness: 1.0,
            erase_from: 0,
            continuous: false,
            show_bits: false,
            bit_format: BitFormat::Hex,
            differential: true,
            isd: IsdPanel {
                show: false,
                params: IsdParams::default(),
                session: None,
                busy: false,
                view: IsdView::default(),
                error: None,
                show_after: true,
                generation: 0,
            },
            swap_iq: false,
            cache: ViewCache::default(),
            synced: *p,
            texture: None,
            tex_key: None,
            result_gen: 0,
            status: None,
            then_n_ary: None,
        }
    }

    /// Force the heatmap to be rebuilt (new ISD result).
    pub fn tex_dirty(&mut self) {
        self.tex_key = None;
    }

    /// Window title.
    pub fn title(&self) -> String {
        format!("PhasePlane: {}", crate::app::short_title(&self.doc_title))
    }

    /// `true` when nothing is pending (screenshot mode).
    pub fn is_settled(&self) -> bool {
        !self.computing
            && !self.dirty
            && !self.isd.busy
            && (self.mode == PpMode::Plane || !self.sp_computing)
    }

    /// A demodulation finished.
    pub fn set_result(&mut self, r: DemodResult) {
        self.computing = false;
        self.error = None;
        self.erase_from = 0;
        if !self.playing {
            self.pos = r.symbols.len() as f64;
        }
        self.result = Some(Arc::new(r));
        // Everything derived from the previous result is stale (also what was cached while
        // the new job ran, when `request` had already been bumped).
        self.result_gen += 1;
        self.cache = ViewCache::default();
        self.tex_key = None;
        if let Some(n) = self.then_n_ary.take() {
            self.params.n_ary = n;
            self.dirty = true;
        }
    }

    /// Follow changes of the document's parameters (G-5).
    fn sync(&mut self, doc: &SignalParams) {
        if *doc == self.synced {
            return;
        }
        if let Some(b) = doc.baud_rate
            && Some(b) != self.synced.baud_rate
        {
            self.params.br = b.value;
            self.dirty = true;
        }
        if let Some(c) = doc.carrier
            && Some(c) != self.synced.carrier
        {
            self.params.carrier = c.value;
            self.dirty = true;
        }
        if let Some(n) = doc.n_ary
            && Some(n) != self.synced.n_ary
            && self.params.kind == ConstellationKind::Psk
        {
            self.params.n_ary = n.clamp(1, phaseplane::MAX_N_ARY);
            self.dirty = true;
        }
        self.synced = *doc;
    }

    /// Draw the window.
    pub fn ui(
        &mut self,
        ui: &mut egui::Ui,
        doc_params: &mut SignalParams,
        docs: &[(DocId, String)],
    ) -> Vec<PpAction> {
        let mut actions = Vec::new();
        self.sync(doc_params);
        self.toolbar(ui, doc_params, docs, &mut actions);
        ui.separator();
        if self.mode == PpMode::Spectrum {
            if self.sp_dirty && !self.sp_computing {
                self.sp_dirty = false;
                self.sp_computing = true;
                actions.push(PpAction::Spectrum);
            }
            self.spectrum_plot(ui);
        } else {
            if self.dirty && !self.computing {
                self.dirty = false;
                self.computing = true;
                actions.push(PpAction::Demod);
            }
            self.plane(ui, &mut actions);
        }
        if self.playing {
            ui.ctx().request_repaint();
        }
        actions
    }

    fn toolbar(
        &mut self,
        ui: &mut egui::Ui,
        doc_params: &mut SignalParams,
        docs: &[(DocId, String)],
        actions: &mut Vec<PpAction>,
    ) {
        let before = self.params;
        ui.horizontal_wrapped(|ui| {
            // P-23: file / window selector.
            ui.label("Signal");
            egui::ComboBox::from_id_salt(("pp_doc", self.id))
                .width(220.0)
                .selected_text(crate::app::short_title(&self.doc_title).to_string())
                .show_ui(ui, |ui| {
                    for (id, t) in docs {
                        if ui
                            .selectable_label(*id == self.doc, format!("{t}  {id}"))
                            .clicked()
                            && *id != self.doc
                        {
                            actions.push(PpAction::LoadDoc(*id));
                        }
                    }
                });
            ui.separator();
            ui.selectable_value(&mut self.mode, PpMode::Spectrum, "Spectrum")
                .on_hover_text("High-resolution spectrum of the selection");
            ui.selectable_value(&mut self.mode, PpMode::Plane, "Phase plane");
            ui.separator();
            if ui
                .button("Harmonics (X^N)")
                .on_hover_text("Open the Harmonics window on this selection")
                .clicked()
            {
                actions.push(PpAction::Harmonics);
            }
            ui.separator();
            if self.computing {
                ui.spinner();
                ui.label(RichText::new("demodulating…").weak());
            }
        });
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Br").strong());
            if ui
                .add(
                    egui::DragValue::new(&mut self.params.br)
                        .range(0.01..=1.0e9)
                        .speed(0.1)
                        .max_decimals(6)
                        .suffix(" Bd"),
                )
                .changed()
            {
                doc_params.set_baud_rate(Some(self.params.br), ParamSource::Manual);
            }
            ui.label(RichText::new("Carrier").strong());
            if ui
                .add(
                    egui::DragValue::new(&mut self.params.carrier)
                        .speed(0.1)
                        .max_decimals(4)
                        .suffix(" Hz"),
                )
                .changed()
            {
                doc_params.set_carrier(Some(self.params.carrier), ParamSource::Manual);
            }
            for (l, d) in [("−1", -1.0), ("+1", 1.0), ("−0.1", -0.1), ("+0.1", 0.1)] {
                if ui.small_button(l).clicked() {
                    self.params.carrier += d;
                    doc_params.set_carrier(Some(self.params.carrier), ParamSource::Manual);
                }
            }
            ui.separator();
            egui::ComboBox::from_id_salt(("pp_kind", self.id))
                .width(80.0)
                .selected_text(self.params.kind.name())
                .show_ui(ui, |ui| {
                    for k in ConstellationKind::ALL {
                        ui.selectable_value(&mut self.params.kind, k, k.name());
                    }
                });
            if self.params.kind == ConstellationKind::Psk {
                ui.label("n-Ary");
                if ui
                    .add(
                        egui::DragValue::new(&mut self.params.n_ary)
                            .range(1..=phaseplane::MAX_N_ARY),
                    )
                    .on_hover_text("1 = carrier PLL off (the clock loop stays)")
                    .changed()
                {
                    doc_params.n_ary = Some(self.params.n_ary);
                }
            }
            ui.separator();
            ui.label("PLL");
            for s in PllSpeed::ALL {
                ui.selectable_value(&mut self.params.pll, s, s.name());
            }
        });
        ui.horizontal_wrapped(|ui| {
            let mut rrc = self.params.rrc.is_some();
            let mut a = self.params.rrc.unwrap_or(0.35);
            ui.checkbox(&mut rrc, "RRC");
            if rrc {
                ui.add(
                    egui::DragValue::new(&mut a)
                        .range(0.05..=1.0)
                        .speed(0.01)
                        .prefix("α "),
                );
            }
            self.params.rrc = rrc.then_some(a);
            ui.checkbox(&mut self.params.clock_recovery, "Clock sync")
                .on_hover_text(
                    "Symbol timing recovery (Gardner). Off: nominal Br with the clock phase below",
                );
            ui.add(
                egui::DragValue::new(&mut self.params.timing_offset)
                    .range(-1.0..=1.0)
                    .speed(0.01)
                    .prefix("clock phase "),
            )
            .on_hover_text("Manual clock phase in symbols");
            ui.add(
                egui::DragValue::new(&mut self.params.phase_offset_deg)
                    .range(-180.0..=180.0)
                    .speed(0.5)
                    .prefix("phase ")
                    .suffix("°"),
            )
            .on_hover_text("Exact phase tune: rotation of the constellation");
            ui.label("Offset");
            for (m, l) in [
                (OffsetMode::Off, "off"),
                (OffsetMode::On, "OQPSK"),
                (OffsetMode::Auto, "auto"),
            ] {
                ui.selectable_value(&mut self.params.offset, m, l);
            }
            ui.checkbox(&mut self.params.afc, "AFC")
                .on_hover_text("Coarse carrier acquisition from the X^M line");
            ui.checkbox(&mut self.params.non_stop, "NonStop")
                .on_hover_text(
                    "Reset the generators and the PLL at the end of the file (large Doppler)",
                );
            if ui
                .checkbox(&mut self.continuous, "Continuous")
                .on_hover_text("Loop the playback; demodulate two passes")
                .changed()
            {
                self.params.passes = if self.continuous { 2 } else { 1 };
            }
        });
        if self.params != before {
            self.dirty = true;
        }
        if self.mode == PpMode::Plane {
            ui.horizontal_wrapped(|ui| {
                for d in Display::ALL {
                    if ui.selectable_label(self.display == d, d.name()).clicked() {
                        self.display = d;
                        self.tex_key = None;
                    }
                }
                ui.separator();
                ui.selectable_value(&mut self.relative, false, "Absolute");
                ui.selectable_value(&mut self.relative, true, "Relative")
                    .on_hover_text("First phase difference z_k·z*_(k−1) (DPSK, π/4-DQPSK)");
                ui.separator();
                let label = if self.playing {
                    "■ Stop"
                } else {
                    "▶ Start"
                };
                if ui
                    .button(label)
                    .on_hover_text("Dynamic display: play the symbols back")
                    .clicked()
                {
                    self.playing = !self.playing;
                    if self.playing {
                        let n = self.result.as_ref().map_or(0, |r| r.symbols.len());
                        if self.pos as usize >= n {
                            self.pos = 0.0;
                            self.erase_from = 0;
                        }
                    }
                }
                ui.add(
                    egui::DragValue::new(&mut self.speed)
                        .range(10.0..=1.0e6)
                        .speed(10.0)
                        .suffix(" sym/s"),
                );
                ui.add(
                    egui::DragValue::new(&mut self.tail)
                        .range(1..=1_000_000)
                        .speed(10.0)
                        .prefix("delay "),
                )
                .on_hover_text("Relative delay: number of symbols in the tail");
                ui.add(
                    egui::Slider::new(&mut self.brightness, 0.1..=8.0)
                        .logarithmic(true)
                        .text("brightness"),
                );
                if ui.button("Erase").clicked() {
                    self.erase_from = self.pos as usize;
                    self.tex_key = None;
                }
                ui.separator();
                ui.checkbox(&mut self.show_bits, "Bits");
                ui.checkbox(&mut self.isd.show, "ISD corrector");
            });
        }
    }

    fn spectrum_plot(&mut self, ui: &mut egui::Ui) {
        let Some(s) = self.spectrum.clone() else {
            if self.sp_computing {
                ui.spinner();
            }
            return;
        };
        let carrier = self.params.carrier;
        let band = self.sel.freq;
        Plot::new(("pp_sp", self.id))
            .allow_boxed_zoom(false)
            .x_axis_label("frequency, Hz")
            .y_axis_label("level, dB")
            .show(ui, |pu| {
                let b = pu.plot_bounds();
                let px = (pu.transform().frame().width() as usize).max(16);
                let pts = max_pool(&s.db, s.f0, s.df, (b.min()[0], b.max()[0]), px, &|v| v);
                pu.line(Line::new("spectrum", pts).color(Color32::from_rgb(90, 200, 255)));
                pu.vline(VLine::new("Carrier", carrier).color(Color32::YELLOW));
                if let Some((a, c)) = band {
                    pu.vline(VLine::new("H", a).color(Color32::from_rgb(255, 110, 255)));
                    pu.vline(VLine::new("H", c).color(Color32::from_rgb(255, 110, 255)));
                }
            });
    }

    /// Symbols currently shown: `[a, b)`.
    fn visible(&mut self, n: usize, dt: f64) -> (usize, usize) {
        if self.playing {
            self.pos += self.speed * dt;
            if self.pos >= n as f64 {
                if self.continuous {
                    self.pos = 0.0;
                    self.erase_from = 0;
                } else {
                    self.pos = n as f64;
                    self.playing = false;
                }
            }
            let b = (self.pos as usize).min(n);
            (b.saturating_sub(self.tail).max(self.erase_from.min(b)), b)
        } else {
            // Stopped: everything up to the playback position (all after a full run).
            let p = self.pos as usize;
            let b = if p == 0 || p >= n { n } else { p };
            (self.erase_from.min(b), b)
        }
    }

    fn plane(&mut self, ui: &mut egui::Ui, actions: &mut Vec<PpAction>) {
        let Some(r) = self.result.clone() else {
            if let Some(e) = &self.error {
                ui.label(RichText::new(e).color(Color32::LIGHT_RED));
            } else if self.computing {
                ui.spinner();
            } else {
                ui.label(
                    RichText::new(
                        "Set Br and the carrier (Params bar, Harmonics or Measurement of Freq)",
                    )
                    .weak(),
                );
            }
            return;
        };
        let dt = ui.input(|i| f64::from(i.stable_dt).min(0.1));
        let (a, b) = self.visible(r.symbols.len(), dt);
        let isd_h = if self.isd.show { 250.0 } else { 0.0 };
        let bits_h = if self.show_bits { 90.0 } else { 0.0 };
        let avail = ui.available_size();
        let h = (avail.y - isd_h - bits_h - 8.0).max(200.0);
        let side = 300.0f32.min(avail.x * 0.4);
        ui.horizontal(|ui| {
            let size = (avail.x - side - 12.0).min(h).max(160.0);
            match self.display {
                Display::Eye => self.eye(ui, &r, Vec2::new(avail.x - side - 12.0, h)),
                _ => self.constellation(ui, &r, (a, b), size),
            }
            ui.vertical(|ui| {
                ui.set_width(side);
                self.side_panel(ui, &r, (a, b));
            });
        });
        if self.show_bits {
            self.bits_panel(ui, &r, actions);
        }
        if self.isd.show {
            ui.separator();
            self.isd_panel(ui, actions);
        }
    }

    /// `true` when the plane shows the ISD training symbols.
    fn isd_view(&self) -> bool {
        self.isd.show && self.isd.view.after.len() > 1
    }

    /// Points of the plane for symbols `[a, b)` (cached by key).
    fn points(&mut self, r: &DemodResult, (a, b): (usize, usize)) -> Arc<[Complex32]> {
        let key = (
            self.result_gen,
            a,
            b,
            self.relative,
            self.isd.generation,
            self.isd.show_after,
            self.isd_view(),
        );
        if self.cache.points_key == Some(key) {
            return self.cache.points.clone();
        }
        let pts: Arc<[Complex32]> = if self.isd_view() {
            // The ISD panel replaces the plane by the corrected / original training symbols.
            if self.isd.show_after {
                self.isd.view.after.clone().into()
            } else {
                self.isd
                    .session
                    .as_ref()
                    .map_or_else(|| Arc::from(Vec::new()), |s| s.before().into())
            }
        } else {
            let s = &r.symbols[a.min(r.symbols.len())..b.min(r.symbols.len())];
            if self.relative {
                phaseplane::relative(s).into()
            } else {
                s.iter().map(|x| x.z).collect()
            }
        };
        self.cache.points_key = Some(key);
        self.cache.points = pts.clone();
        pts
    }

    fn constellation(
        &mut self,
        ui: &mut egui::Ui,
        r: &DemodResult,
        (a, b): (usize, usize),
        size: f32,
    ) {
        let (resp, painter) = ui.allocate_painter(Vec2::splat(size), Sense::hover());
        let rect = resp.rect;
        painter.rect_filled(rect, 0.0, Color32::from_rgb(10, 12, 30));
        let range = if r.constellation.kind().is_qam() {
            1.7
        } else {
            1.6
        };
        let to_screen = |z: Complex32| {
            Pos2::new(
                rect.center().x + z.re / range * rect.width() / 2.0,
                rect.center().y - z.im / range * rect.height() / 2.0,
            )
        };
        // Axes and unit circle.
        let grid = Stroke::new(1.0, Color32::from_gray(60));
        painter.line_segment(
            [
                Pos2::new(rect.left(), rect.center().y),
                Pos2::new(rect.right(), rect.center().y),
            ],
            grid,
        );
        painter.line_segment(
            [
                Pos2::new(rect.center().x, rect.top()),
                Pos2::new(rect.center().x, rect.bottom()),
            ],
            grid,
        );
        painter.circle_stroke(rect.center(), rect.width() / 2.0 / range, grid);
        let pts = self.points(r, (a, b));
        match self.display {
            Display::Points | Display::Angles => {
                let key: TexKey = (
                    a,
                    b,
                    self.relative,
                    (self.brightness * 100.0) as u32,
                    self.display == Display::Angles,
                    self.result_gen,
                    self.isd.generation,
                    self.isd.show_after,
                    self.isd_view(),
                );
                if self.tex_key != Some(key) || self.texture.is_none() {
                    let pts: Vec<Complex32> = if self.display == Display::Angles {
                        pts.iter()
                            .map(|z| if z.norm() > 0.0 { z / z.norm() } else { *z })
                            .collect()
                    } else {
                        pts.to_vec()
                    };
                    let img = density_image(&pts, range, TEX, self.brightness);
                    match &mut self.texture {
                        Some(t) => t.set(img, egui::TextureOptions::NEAREST),
                        None => {
                            self.texture = Some(ui.ctx().load_texture(
                                format!("pp_{}", self.id),
                                img,
                                egui::TextureOptions::NEAREST,
                            ))
                        }
                    }
                    self.tex_key = Some(key);
                }
                if let Some(t) = &self.texture {
                    painter.image(
                        t.id(),
                        rect,
                        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                        Color32::WHITE,
                    );
                }
            }
            Display::Transitions => {
                let n = pts.len();
                let from = n.saturating_sub(MAX_SEGMENTS);
                let alpha = (40.0 * self.brightness).clamp(8.0, 255.0) as u8;
                let st = Stroke::new(1.0, Color32::from_rgba_unmultiplied(110, 200, 255, alpha));
                for w in pts[from..].windows(2) {
                    painter.line_segment([to_screen(w[0]), to_screen(w[1])], st);
                }
                for z in &pts[from..] {
                    painter.circle_filled(to_screen(*z), 1.5, Color32::from_rgb(255, 230, 120));
                }
            }
            Display::Trajectory => {
                let tn = r.trajectory.len() / TRAJ_PTS;
                let (a2, b2) = (a.min(tn), b.min(tn));
                let from = b2.saturating_sub(MAX_SEGMENTS / 2).max(a2);
                let path: Vec<Pos2> = r.trajectory[from * TRAJ_PTS..b2 * TRAJ_PTS]
                    .iter()
                    .map(|z| to_screen(*z))
                    .collect();
                let alpha = (50.0 * self.brightness).clamp(8.0, 255.0) as u8;
                if path.len() > 1 {
                    painter.add(egui::Shape::line(
                        path,
                        Stroke::new(1.0, Color32::from_rgba_unmultiplied(110, 200, 255, alpha)),
                    ));
                }
                for s in &r.symbols[from.min(r.symbols.len())..b2.min(r.symbols.len())] {
                    painter.circle_filled(to_screen(s.z), 1.5, Color32::from_rgb(255, 230, 120));
                }
            }
            Display::Eye => {}
        }
        // Reference points.
        if !self.relative
            && !(self.isd.show && !self.isd.view.after.is_empty() && !self.isd.show_after)
        {
            for p in r.constellation.points() {
                painter.circle_stroke(
                    to_screen(*p),
                    3.0,
                    Stroke::new(1.0, Color32::from_rgb(255, 80, 80)),
                );
            }
        }
        painter.text(
            rect.left_top() + Vec2::new(6.0, 4.0),
            egui::Align2::LEFT_TOP,
            format!(
                "{}{} {}",
                r.constellation.describe(),
                if r.params.offset == OffsetMode::On {
                    " (offset)"
                } else {
                    ""
                },
                if self.relative {
                    "relative"
                } else {
                    "absolute"
                }
            ),
            egui::FontId::proportional(13.0),
            Color32::LIGHT_GRAY,
        );
    }

    fn eye(&self, ui: &mut egui::Ui, r: &DemodResult, size: Vec2) {
        let traces = r.eye_traces(MAX_EYE);
        let half = size.y / 2.0 - 4.0;
        ui.vertical(|ui| {
            ui.set_width(size.x);
            for (label, f) in [("I", 0usize), ("Q", 1usize)] {
                Plot::new(("pp_eye", self.id, f))
                    .width(size.x)
                    .height(half)
                    .allow_drag(false)
                    .allow_zoom(false)
                    .allow_scroll(false)
                    .show_axes([true, true])
                    .x_axis_label(format!("{label}: time, symbols"))
                    .show(ui, |pu| {
                        for t in &traces {
                            let pts: PlotPoints<'_> = t
                                .iter()
                                .enumerate()
                                .map(|(i, z)| {
                                    let x = i as f64 / TRAJ_PTS as f64 - 1.0;
                                    [x, f64::from(if f == 0 { z.re } else { z.im })]
                                })
                                .collect();
                            pu.line(
                                Line::new("", pts)
                                    .color(Color32::from_rgba_unmultiplied(110, 200, 255, 40))
                                    .width(1.0),
                            );
                        }
                    });
            }
        });
    }

    fn side_panel(&mut self, ui: &mut egui::Ui, r: &DemodResult, (a, b): (usize, usize)) {
        for w in &r.warnings {
            ui.label(RichText::new(w).color(Color32::from_rgb(230, 180, 60)));
        }
        if self.isd_view() {
            // ISD view: the corrector's own figures; the PhasePlane lamps and Fc/Br refer to
            // the uncorrected signal and are not shown.
            ui.label(
                RichText::new(if self.isd.show_after {
                    "ISD corrector — corrected training symbols"
                } else {
                    "ISD corrector — training symbols before correction"
                })
                .strong(),
            );
            if let Some(ses) = &self.isd.session {
                let last = ses.history().last().copied();
                egui::Grid::new(("pp_isd_stats", self.id))
                    .num_columns(2)
                    .show(ui, |ui| {
                        let mut row = |k: &str, v: String| {
                            ui.label(k);
                            ui.label(RichText::new(v).monospace());
                            ui.end_row();
                        };
                        row("MER before", format!("{:.2} dB", ses.mer_before()));
                        row(
                            "MER after",
                            last.map_or("-".into(), |l| format!("{:.2} dB", l.mer_db)),
                        );
                        row("Best MER", format!("{:.2} dB", ses.best_mer()));
                        row("Step", last.map_or("0".into(), |l| l.step.to_string()));
                        row(
                            "Cost",
                            last.map_or("-".into(), |l| format!("{:.1} dB", l.cost_db)),
                        );
                        row(
                            "Stage",
                            last.map_or("blind".into(), |l| {
                                if l.dd {
                                    "decision-directed".into()
                                } else {
                                    "blind".into()
                                }
                            }),
                        );
                        row("Taps", ses.taps().len().to_string());
                        row("Training", format!("{} symbols", ses.training_symbols()));
                    });
            }
            return;
        }
        let st = &r.stats;
        let lamp = |ui: &mut egui::Ui, on: bool, label: &str| {
            let c = if on {
                Color32::from_rgb(80, 220, 100)
            } else {
                Color32::from_rgb(220, 70, 60)
            };
            ui.horizontal(|ui| {
                let (rr, p) = ui.allocate_painter(Vec2::splat(12.0), Sense::hover());
                p.circle_filled(rr.rect.center(), 5.0, c);
                ui.label(label);
            });
        };
        lamp(
            ui,
            st.carrier_locked,
            &format!("Carrier lock {:.2}", st.carrier_lock),
        );
        lamp(
            ui,
            st.clock_locked,
            &format!("Clock lock {:.1} dB", st.clock_lock_db),
        );
        egui::Grid::new(("pp_stats", self.id))
            .num_columns(2)
            .show(ui, |ui| {
                let mut row = |k: &str, v: String| {
                    ui.label(k);
                    ui.label(RichText::new(v).monospace());
                    ui.end_row();
                };
                row("S/N", format!("{:.2} dB", st.snr_db));
                row("MER", format!("{:.2} dB", st.mer_db));
                row("EVM", format!("{:.2} %", st.evm_pct));
                row("Fc", format_hz(st.final_carrier_hz, 3));
                row("Br", format!("{:.4} Bd", st.final_br));
                if let Some(f) = st.afc_offset_hz {
                    row("AFC", format!("{f:+.3} Hz"));
                }
                row("Symbols", format!("{}–{} of {}", a, b, st.symbols));
                if let Some(d) = r.offset_detection {
                    row(
                        "Offset",
                        format!(
                            "{} (conf. {:.2})",
                            if d.offset { "OQPSK" } else { "none" },
                            d.confidence
                        ),
                    );
                }
            });
        if let Some(d) = r.offset_detection
            && d.confidence < 0.5
        {
            ui.label(
                RichText::new("Offset detection uncertain — check both modes")
                    .color(Color32::from_rgb(230, 180, 60)),
            );
        }
        if r.truncated {
            ui.label(RichText::new("Only the first symbols are stored").weak());
        }
        if self.display == Display::Angles {
            let key = (self.result_gen, a, b, self.relative);
            if self.cache.hist_key != Some(key) || self.cache.hist.is_none() {
                let n = b.min(r.symbols.len());
                let s = &r.symbols[a.min(n)..n];
                let ang: Vec<f32> = if self.relative {
                    phaseplane::relative(s)
                        .iter()
                        .map(|z| z.im.atan2(z.re).to_degrees())
                        .collect()
                } else {
                    s.iter()
                        .map(|x| x.z.im.atan2(x.z.re).to_degrees())
                        .collect()
                };
                let h = phaseplane::histogram(&ang, 180);
                let pk = h.peaks(0.03, 3);
                self.cache.hist = Some((h, pk));
                self.cache.hist_key = Some(key);
            }
            let Some((h, pk)) = self.cache.hist.clone() else {
                return;
            };
            ui.label(RichText::new("Histogram of angles").strong());
            let bars: Vec<Bar> = h
                .counts
                .iter()
                .enumerate()
                .map(|(k, &c)| Bar::new(h.centre(k), f64::from(c)).width(h.bin_deg))
                .collect();
            Plot::new(("pp_hist", self.id))
                .height(170.0)
                .allow_drag(false)
                .allow_zoom(false)
                .allow_scroll(false)
                .x_axis_label("angle, °")
                .show(ui, |pu| {
                    pu.bar_chart(
                        BarChart::new("angles", bars).color(Color32::from_rgb(90, 200, 255)),
                    )
                });
            let txt: Vec<String> = pk.iter().take(16).map(|p| format!("{p:.0}°")).collect();
            ui.label(
                RichText::new(format!("Peaks: {}", txt.join(" ")))
                    .monospace()
                    .size(11.0),
            );
        }
    }

    fn bits_panel(&mut self, ui: &mut egui::Ui, r: &DemodResult, actions: &mut Vec<PpAction>) {
        ui.horizontal(|ui| {
            ui.label(RichText::new("Bit stream").strong());
            for f in BitFormat::ALL {
                ui.selectable_value(&mut self.bit_format, f, f.label());
            }
            ui.checkbox(&mut self.differential, "Differential")
                .on_hover_text("PSK: bits and code-map symbols from the phase steps");
            ui.checkbox(&mut self.swap_iq, "Swap I/Q")
                .on_hover_text("Exchange I and Q before the mapping (the other OQPSK lock state)");
            if ui.button("Copy").clicked() {
                ui.ctx().copy_text(self.bit_text(r, usize::MAX));
                self.status = Some("Bit stream copied".into());
            }
            if ui.button("Save…").clicked() {
                actions.push(PpAction::SaveBits);
            }
            if ui
                .button("Bit viewer")
                .on_hover_text("Open the bit stream in the bit viewer (D-30)")
                .clicked()
            {
                let idx = self.bit_indices(r, usize::MAX);
                let bits = phaseplane::bits::symbol_bits(&idx, &r.constellation, self.differential);
                actions.push(PpAction::BitViewer(bits, self.title()));
            }
            if let Some(s) = &self.status {
                ui.label(RichText::new(s).weak());
            }
        });
        let text = self.cached_bit_text(r);
        egui::ScrollArea::vertical()
            .id_salt(("pp_bits", self.id))
            .max_height(60.0)
            .show(ui, |ui| {
                ui.add(egui::Label::new(RichText::new(text).monospace().size(11.0)).wrap());
            });
    }

    /// Bit-panel text, cached per (result, format, differential, Swap I/Q).
    fn cached_bit_text(&mut self, r: &DemodResult) -> String {
        let key = (
            self.result_gen,
            self.bit_format,
            self.differential,
            self.swap_iq,
        );
        if self.cache.bits_key != Some(key) {
            self.cache.bits_text = self.bit_text(r, BITS_SHOWN);
            self.cache.bits_key = Some(key);
        }
        self.cache.bits_text.clone()
    }

    /// Symbol indices for the bit output (Swap I/Q applied), at most `max_symbols`.
    fn bit_indices(&self, r: &DemodResult, max_symbols: usize) -> Vec<u32> {
        let idx: Vec<u32> = r
            .symbols
            .iter()
            .take(max_symbols)
            .map(|s| u32::from(s.index))
            .collect();
        if self.swap_iq {
            phaseplane::bits::swap_iq(&idx, &r.constellation)
        } else {
            idx
        }
    }

    /// Bit stream text (at most `max` characters, computed only from the symbols needed);
    /// bytes are shown as HEX.
    pub fn bit_text(&self, r: &DemodResult, max: usize) -> String {
        let fmt = if self.bit_format == BitFormat::Bytes {
            BitFormat::Hex
        } else {
            self.bit_format
        };
        let c = &r.constellation;
        let bps = c.bits_per_symbol().max(1) as usize;
        // Characters per symbol: bits → bps, HEX → 3 per 8 bits, code map → 1.
        let need = match fmt {
            BitFormat::Bits => max / bps + 2,
            BitFormat::Hex | BitFormat::Bytes => (max / 3 + 1) * 8 / bps + 2,
            BitFormat::Symbols => max + 2,
        };
        let idx = self.bit_indices(r, need);
        let bits = phaseplane::bits::symbol_bits(&idx, c, self.differential);
        if bits.is_empty() && fmt != BitFormat::Symbols {
            return "(no bit labels for this constellation — use the code map)".into();
        }
        let codes = phaseplane::bits::symbol_codes(&idx, c, self.differential);
        let v = phaseplane::bits::format_for(c, &bits, &codes, fmt);
        let s = String::from_utf8_lossy(&v[..v.len().min(max)]).into_owned();
        if fmt == BitFormat::Bits {
            s.as_bytes()
                .chunks(64)
                .map(|c| String::from_utf8_lossy(c).into_owned())
                .collect::<Vec<_>>()
                .join(" ")
        } else {
            s
        }
    }

    /// Bytes to write for "Save…" (E-3).
    pub fn bit_file(&self) -> Option<Vec<u8>> {
        let r = self.result.as_ref()?;
        let c = &r.constellation;
        let idx = self.bit_indices(r, usize::MAX);
        let bits = phaseplane::bits::symbol_bits(&idx, c, self.differential);
        let codes = phaseplane::bits::symbol_codes(&idx, c, self.differential);
        Some(phaseplane::bits::format_for(
            c,
            &bits,
            &codes,
            self.bit_format,
        ))
    }

    fn isd_panel(&mut self, ui: &mut egui::Ui, actions: &mut Vec<PpAction>) {
        let p = &mut self.isd.params;
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("ISD corrector").strong());
            ui.checkbox(&mut p.am, "AM").on_hover_text("Constant-modulus criterion driven by the clock: works without the exact carrier (PSK class)");
            ui.checkbox(&mut p.xn, "X^N").on_hover_text("Criterion on the N-th power: the line N·Fc (needs the carrier)");
            ui.label("degree");
            egui::ComboBox::from_id_salt(("isd_deg", self.id))
                .width(50.0)
                .selected_text(p.degree.to_string())
                .show_ui(ui, |ui| {
                    for d in [2, 4, 8, 12, 16] {
                        ui.selectable_value(&mut p.degree, d, d.to_string());
                    }
                });
            ui.checkbox(&mut p.improved, "Improved").on_hover_text("Decision-directed LMS once the decisions are reliable");
            ui.add(egui::DragValue::new(&mut p.blocks).range(1..=200).prefix("blocks "))
                .on_hover_text("Gradient iterations per Step (more = slower, more accurate)");
            ui.add(egui::DragValue::new(&mut p.taps).range(3..=sa_analysis::isd::MAX_TAPS).prefix("taps "));
            ui.separator();
            let busy = self.isd.busy;
            let has = self.isd.session.is_some();
            let mut params = *p;
            params.carrier = self.params.carrier;
            params.br = self.params.br;
            params.kind = self.params.kind;
            params.n_ary = self.params.n_ary;
            params.rrc = self.params.rrc;
            if !params.am && !params.xn {
                params.am = true;
            }
            let changed = self.isd.session.as_ref().is_some_and(|s| {
                let q = s.params();
                q.am != params.am || q.xn != params.xn || q.degree != params.degree || q.improved != params.improved
            });
            // Carrier, Br, RRC, training or the constellation need a new session (Reset).
            let stale = self.isd.session.as_ref().is_some_and(|s| s.needs_reset(&params));
            let run_ok = !busy && !stale;
            let apply = |s: &mut IsdSession| {
                if changed {
                    s.set_mode(params.am, params.xn, params.degree, params.improved);
                }
                s.set_taps(params.taps);
                s.set_blocks(params.blocks);
            };
            let step = ui
                .add_enabled(run_ok, egui::Button::new("Step"))
                .on_disabled_hover_text("Press Reset to apply the changed carrier / Br / RRC / constellation");
            if step.clicked() {
                if let Some(s) = self.isd.session.as_mut() {
                    apply(s);
                }
                actions.push(PpAction::Isd(if has { IsdTask::Step } else { IsdTask::NewStep(params) }));
            }
            let auto = ui
                .add_enabled(run_ok, egui::Button::new("Auto"))
                .on_hover_text("Run Steps until converged")
                .on_disabled_hover_text("Press Reset to apply the changed carrier / Br / RRC / constellation");
            if auto.clicked() {
                if let Some(s) = self.isd.session.as_mut() {
                    apply(s);
                }
                actions.push(PpAction::Isd(if has { IsdTask::Auto(40) } else { IsdTask::NewAuto(params, 40) }));
            }
            if ui.add_enabled(busy, egui::Button::new("Stop")).clicked() {
                actions.push(PpAction::IsdStop);
            }
            if ui.add_enabled(!busy, egui::Button::new("Reset")).clicked() {
                self.isd.session = None;
                self.isd.view = IsdView::default();
                actions.push(PpAction::Isd(IsdTask::New(params)));
            }
            if ui
                .add_enabled(!busy && has, egui::Button::new("Save as new document"))
                .on_hover_text("The corrected signal (I/Q, 8 samples/symbol) opens in a new window")
                .clicked()
            {
                actions.push(PpAction::IsdSave);
            }
            ui.selectable_value(&mut self.isd.show_after, false, "Before");
            ui.selectable_value(&mut self.isd.show_after, true, "After");
            if busy {
                ui.spinner();
            }
            if let Some(e) = &self.isd.error {
                ui.label(RichText::new(e).color(Color32::LIGHT_RED));
            }
            if stale {
                ui.label(
                    RichText::new("Carrier / Br / RRC / constellation changed — press Reset to apply")
                        .color(Color32::from_rgb(230, 180, 60)),
                );
            }
        });
        let hist: Vec<IsdStep> = self
            .isd
            .session
            .as_ref()
            .map(|s| s.history().to_vec())
            .unwrap_or_default();
        let before = self
            .isd
            .session
            .as_ref()
            .map_or(f64::NAN, |s| s.mer_before());
        ui.horizontal(|ui| {
            let w = (ui.available_width() / 2.0 - 8.0).max(200.0);
            Plot::new(("isd_conv", self.id))
                .width(w)
                .height(150.0)
                .x_axis_label("step")
                .y_axis_label("MER, dB")
                .allow_drag(false)
                .allow_scroll(false)
                .show(ui, |pu| {
                    let mut pts: Vec<[f64; 2]> = vec![[0.0, before]];
                    pts.extend(hist.iter().map(|h| [h.step as f64, h.mer_db]));
                    pu.line(
                        Line::new("MER", pts)
                            .color(Color32::from_rgb(90, 220, 120))
                            .width(2.0),
                    );
                    let c: Vec<[f64; 2]> =
                        hist.iter().map(|h| [h.step as f64, -h.cost_db]).collect();
                    pu.line(Line::new("−cost, dB", c).color(Color32::from_rgb(230, 180, 60)));
                });
            let spec = self.isd.view.spectrum.clone();
            let deg = self
                .isd
                .session
                .as_ref()
                .map_or(self.isd.params.degree, |s| s.params().degree);
            Plot::new(("isd_xn", self.id))
                .width(w)
                .height(150.0)
                .x_axis_label(format!(
                    "X^{deg} of the corrected signal, Hz (relative to {}·Fc)",
                    deg
                ))
                .allow_scroll(false)
                .show(ui, |pu| {
                    if let Some((s, lines)) = &spec {
                        let b = pu.plot_bounds();
                        let px = (pu.transform().frame().width() as usize).max(16);
                        let pts = max_pool(&s.db, s.f0, s.df, (b.min()[0], b.max()[0]), px, &|v| v);
                        pu.line(Line::new("X^N", pts).color(Color32::from_rgb(90, 200, 255)));
                        pu.vline(VLine::new("carrier line", lines[0]).color(Color32::YELLOW));
                        pu.vline(
                            VLine::new("sidelines", lines[1])
                                .color(Color32::from_rgb(255, 110, 255)),
                        );
                        pu.vline(
                            VLine::new("sidelines", lines[2])
                                .color(Color32::from_rgb(255, 110, 255)),
                        );
                    }
                });
        });
        // Stalled well below a useful gain with few taps: strong echoes need 41–61 taps.
        if hist.len() >= 3 {
            let n = hist.len();
            let flat = (hist[n - 1].mer_db - hist[n - 3].mer_db).abs() < 0.1;
            let taps = self.isd.session.as_ref().map_or(0, |s| s.taps().len());
            if flat && hist[n - 1].mer_db < before + 3.0 && taps < 41 {
                ui.label(
                    RichText::new(format!(
                        "The corrector stalls with {taps} taps: strong or long echoes need more \
                         (try 41–61 taps)"
                    ))
                    .color(Color32::from_rgb(230, 180, 60)),
                );
            }
        }
        if let Some(h) = hist.last() {
            ui.label(
                RichText::new(format!(
                    "Step {}: MER {:.1} dB (before {:.1} dB), cost {:.1} dB{}",
                    h.step,
                    h.mer_db,
                    before,
                    h.cost_db,
                    if h.dd { ", decision-directed" } else { "" }
                ))
                .monospace(),
            );
        }
    }
}

/// Density heatmap (P-25) of `pts` within `±range` as a `size × size` image: counts are
/// log-scaled (brightness multiplies them) through the inferno palette.
pub fn density_image(
    pts: &[Complex32],
    range: f32,
    size: usize,
    brightness: f32,
) -> egui::ColorImage {
    let mut counts = vec![0u32; size * size];
    let s = size as f32;
    for z in pts {
        let x = ((z.re / range + 1.0) * 0.5 * s).floor();
        let y = ((1.0 - z.im / range) * 0.5 * s).floor();
        if x >= 0.0 && y >= 0.0 && x < s && y < s {
            counts[y as usize * size + x as usize] += 1;
        }
    }
    let max = counts.iter().copied().max().unwrap_or(0).max(1) as f32;
    let lut = sa_render::Palette::parse("inferno")
        .unwrap_or_default()
        .lut();
    let norm = (1.0 + max).ln();
    let pixels = counts
        .iter()
        .map(|&c| {
            if c == 0 {
                Color32::from_rgba_unmultiplied(0, 0, 0, 0)
            } else {
                let t = ((1.0 + c as f32 * brightness).ln() / (norm + brightness.ln().max(0.0)))
                    .clamp(0.08, 1.0);
                let k = (t * 255.0) as usize;
                let c = lut[k.min(255)];
                Color32::from_rgb(c[0], c[1], c[2])
            }
        })
        .collect();
    egui::ColorImage::new([size, size], pixels)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// N1: a new result (same symbol count) replaces the cached points, histogram and bit
    /// text, also when they were cached while the job ran (request already bumped).
    #[test]
    fn view_cache_follows_new_results() {
        use sa_core::Signal;
        let demod = |n_ary: u32, seed: u64| {
            let p = sa_gen::ShapedParams {
                constellation: if n_ary == 2 {
                    sa_gen::Constellation::Bpsk
                } else {
                    sa_gen::Constellation::Qpsk
                },
                pulse: sa_gen::Pulse::rrc(0.35),
                sample_rate: 8000.0,
                carrier: 1800.0,
                baud: 1200.0,
                len: 16_000,
                amp: 0.3,
                complex: false,
                seed,
            };
            let s = Signal::new(sa_gen::shaped(&p), 8000.0, "t");
            let dp = DemodParams {
                carrier: 1800.0,
                br: 1200.0,
                n_ary,
                ..DemodParams::default()
            };
            phaseplane::demodulate(&s, &Selection::default(), &dp, &sa_dsp::no_progress).unwrap()
        };
        let mut w = PhasePlaneWin::new(
            1,
            DocId(1),
            "t".into(),
            Selection::default(),
            &SignalParams::default(),
            1800.0,
        );
        let r1 = demod(4, 1);
        w.set_result(r1);
        let r1 = w.result.clone().unwrap();
        let n = r1.symbols.len();
        let p1 = w.points(&r1, (0, n));
        let t1 = w.cached_bit_text(&r1);
        // The job of the next request starts: the old result is drawn under the new request.
        w.request += 1;
        let _ = w.points(&r1, (0, n));
        let _ = w.cached_bit_text(&r1);
        let r2 = demod(2, 2);
        w.set_result(r2);
        let r2 = w.result.clone().unwrap();
        assert_eq!(r2.symbols.len(), n, "same symbol count");
        let p2 = w.points(&r2, (0, n));
        assert_ne!(p1[..10], p2[..10]);
        assert_eq!(p2[5], r2.symbols[5].z);
        let t2 = w.cached_bit_text(&r2);
        assert_ne!(t1, t2);
        assert_eq!(t2, w.bit_text(&r2, BITS_SHOWN));
    }

    #[test]
    fn density_counts_land_in_the_right_pixels() {
        let pts = vec![Complex32::new(0.0, 0.0); 10];
        let img = density_image(&pts, 1.0, 8, 1.0);
        assert_eq!(img.size, [8, 8]);
        let lit: Vec<usize> = img
            .pixels
            .iter()
            .enumerate()
            .filter(|(_, c)| c.a() > 0)
            .map(|(i, _)| i)
            .collect();
        assert_eq!(lit, vec![4 * 8 + 4]);
        // Out of range points are ignored.
        let img = density_image(&[Complex32::new(5.0, 0.0)], 1.0, 8, 1.0);
        assert!(img.pixels.iter().all(|c| c.a() == 0));
        assert_eq!(Display::parse("eye"), Some(Display::Eye));
    }
}
