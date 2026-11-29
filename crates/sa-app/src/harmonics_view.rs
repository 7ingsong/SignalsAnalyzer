//! Harmonics (X^N) window (H-1…H-3): spectrum of the selection raised to the power N with a
//! marker line at N·Fc, harmonic selection (previous / next N), a Carrier field with ±1 /
//! ±0.1 / ±0.01 Hz steps, Measurement of Freq of the line (precise, divided by N) and
//! "Set as Carrier" / "Set n-Ary" into the document's parameters (G-5). The first
//! computation runs the automatic n-Ary search. All computations are background jobs.

use std::sync::Arc;

use eframe::egui::{self, Color32, PointerButton, RichText};
use egui_plot::{Line, Plot, VLine};
use sa_analysis::involution::{AutoHarmonics, HarmonicLine, HarmonicsParams, HarmonicsResult};
use sa_core::format::format_hz;
use sa_core::{DocId, Selection};
use sa_dsp::involution::Normalize;

use crate::plot_util::max_pool;

/// Orders offered by the previous / next buttons.
pub const ORDERS: [u32; 9] = [1, 2, 3, 4, 6, 8, 12, 16, 32];

/// What the window asks the app to do.
#[derive(Debug, Clone, PartialEq)]
pub enum HarmonicsAction {
    /// Compute the spectrum (`true`: automatic n-Ary search).
    Compute(bool),
    /// H-3: Measurement of Freq of the line in this range (Hz of z^N).
    Measure((f64, f64)),
    /// Set the document's carrier (measured).
    SetCarrier(f64),
    /// Set the document's n-Ary.
    SetNary(u32),
    /// Open PhasePlane with this carrier and n-Ary.
    PhasePlane(f64, u32),
}

/// State of one Harmonics window.
#[derive(Debug)]
pub struct HarmonicsWin {
    /// Unique window id.
    pub id: u64,
    /// Document.
    pub doc: DocId,
    /// Title.
    pub title: String,
    /// V × H selection.
    pub sel: Selection,
    /// Power N.
    pub n: u32,
    /// Normalization.
    pub normalize: Normalize,
    /// Last spectrum.
    pub result: Option<Arc<HarmonicsResult>>,
    /// Automatic search result.
    pub auto: Option<AutoHarmonics>,
    /// Job running.
    pub computing: bool,
    /// Needs computation.
    pub dirty: bool,
    /// Next computation is the automatic search.
    pub want_auto: bool,
    /// Request counter.
    pub request: u64,
    /// Carrier field (Hz).
    pub carrier: f64,
    /// Last Measurement of Freq.
    pub measured: Option<HarmonicLine>,
    /// Last error.
    pub error: Option<String>,
    /// Open.
    pub open: bool,
    /// A Measurement of Freq is running.
    pub measuring: bool,
    pending_x: Option<(f64, f64)>,
}

impl HarmonicsWin {
    /// New window; the first computation searches n-Ary automatically.
    pub fn new(id: u64, doc: DocId, title: String, sel: Selection, carrier: f64) -> HarmonicsWin {
        HarmonicsWin {
            id,
            doc,
            title,
            sel,
            n: 4,
            normalize: Normalize::Magnitude,
            result: None,
            auto: None,
            computing: false,
            dirty: true,
            want_auto: true,
            request: 0,
            carrier,
            measured: None,
            error: None,
            open: true,
            measuring: false,
            pending_x: None,
        }
    }

    /// Parameters of the next computation.
    pub fn params(&self) -> HarmonicsParams {
        HarmonicsParams {
            n: self.n,
            normalize: self.normalize,
            ..HarmonicsParams::default()
        }
    }

    /// `true` when nothing is pending (screenshot mode).
    pub fn is_settled(&self) -> bool {
        !self.computing && !self.dirty && !self.measuring
    }

    /// A result arrived.
    pub fn set_result(&mut self, r: HarmonicsResult, auto: Option<AutoHarmonics>) {
        self.computing = false;
        self.error = None;
        self.n = r.n;
        if let Some(l) = r.line.filter(|l| l.clear) {
            self.carrier = l.carrier;
        }
        let w = 1.5 * (r.band.1 - r.band.0) * f64::from(r.n) / 2.0;
        let c = f64::from(r.n) * self.carrier;
        self.pending_x = Some((c - w, c + w));
        if auto.is_some() {
            self.auto = auto;
        }
        self.result = Some(Arc::new(r));
    }

    /// Draw the window.
    pub fn ui(&mut self, ui: &mut egui::Ui) -> Vec<HarmonicsAction> {
        let mut actions = Vec::new();
        let before = (self.n, self.normalize);
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("X^N").strong());
            let i = ORDERS.iter().position(|&o| o == self.n).unwrap_or(3);
            if ui
                .add_enabled(i > 0, egui::Button::new("◀"))
                .on_hover_text("Previous harmonic")
                .clicked()
            {
                self.n = ORDERS[i - 1];
            }
            ui.label(
                RichText::new(format!("N = {}", self.n))
                    .monospace()
                    .strong(),
            );
            if ui
                .add_enabled(i + 1 < ORDERS.len(), egui::Button::new("▶"))
                .on_hover_text("Next harmonic")
                .clicked()
            {
                self.n = ORDERS[(i + 1).min(ORDERS.len() - 1)];
            }
            ui.separator();
            ui.label("Normalize");
            for nm in [Normalize::Magnitude, Normalize::Phase, Normalize::None] {
                ui.selectable_value(&mut self.normalize, nm, nm.name())
                    .on_hover_text(match nm {
                        Normalize::Magnitude => {
                            "z^N/|z|^(N−1): keeps |z|, limits the dynamic range"
                        }
                        Normalize::Phase => "z^N/|z|^N: phase only",
                        Normalize::None => "plain z^N",
                    });
            }
            ui.separator();
            if ui
                .button("Auto")
                .on_hover_text("Find n-Ary: the smallest N (2, 4, 8, 16) with a clear line")
                .clicked()
            {
                self.want_auto = true;
                self.dirty = true;
            }
            if self.computing || self.measuring {
                ui.spinner();
            }
        });
        if (self.n, self.normalize) != before {
            self.dirty = true;
        }
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Carrier").strong());
            ui.add(
                egui::DragValue::new(&mut self.carrier)
                    .speed(0.01)
                    .max_decimals(4)
                    .suffix(" Hz"),
            );
            for (l, d) in [
                ("−1", -1.0),
                ("+1", 1.0),
                ("−0.1", -0.1),
                ("+0.1", 0.1),
                ("−0.01", -0.01),
                ("+0.01", 0.01),
            ] {
                if ui.small_button(l).clicked() {
                    self.carrier += d;
                }
            }
            ui.label(
                RichText::new(format!(
                    "N·Fc = {}",
                    format_hz(f64::from(self.n) * self.carrier, 3)
                ))
                .monospace(),
            );
            ui.separator();
            let bin = self
                .result
                .as_ref()
                .map_or(1.0, |r| r.spectrum.df * 8.0)
                .max(0.5);
            if ui
                .button("Measurement of Freq")
                .on_hover_text(
                    "Precise frequency of the line near the marker (±8 bins), divided by N",
                )
                .clicked()
            {
                let c = f64::from(self.n) * self.carrier;
                self.measuring = true;
                actions.push(HarmonicsAction::Measure((c - bin, c + bin)));
            }
            if ui
                .button("Set as Carrier")
                .on_hover_text("Carrier of the document (and its PhasePlane windows)")
                .clicked()
            {
                actions.push(HarmonicsAction::SetCarrier(self.carrier));
            }
            if ui
                .button("Set n-Ary")
                .on_hover_text("n-Ary of the document = N")
                .clicked()
            {
                actions.push(HarmonicsAction::SetNary(self.n));
            }
            if ui.button("PhasePlane").clicked() {
                actions.push(HarmonicsAction::PhasePlane(self.carrier, self.n));
            }
        });
        if self.dirty && !self.computing {
            self.dirty = false;
            self.computing = true;
            actions.push(HarmonicsAction::Compute(std::mem::take(
                &mut self.want_auto,
            )));
        }
        let h = (ui.available_height() - 64.0).max(160.0);
        let res = self.result.clone();
        let marker = f64::from(self.n) * self.carrier;
        let pending = self.pending_x.take();
        let mut new_carrier = None;
        let resp = Plot::new(("harm_plot", self.id))
            .height(h)
            .allow_boxed_zoom(false)
            .pan_pointer_button(PointerButton::Middle)
            .x_axis_label(format!("frequency of z^{}, Hz", self.n))
            .y_axis_label("level, dB")
            .show(ui, |pu| {
                if let Some((a, b)) = pending {
                    pu.set_plot_bounds_x(a..=b);
                    pu.set_auto_bounds(egui::Vec2b::new(false, true));
                }
                if let Some(r) = &res {
                    let b = pu.plot_bounds();
                    let px = (pu.transform().frame().width() as usize).max(16);
                    let s = &r.spectrum;
                    let off = r.offset_hz;
                    let pts = max_pool(
                        &s.db,
                        s.f0 + off,
                        s.df,
                        (b.min()[0], b.max()[0]),
                        px,
                        &|v| v,
                    );
                    pu.line(
                        Line::new(format!("X^{}", r.n), pts)
                            .color(Color32::from_rgb(90, 200, 255))
                            .width(1.0),
                    );
                    if let Some((lo, hi)) = r.sidelines {
                        pu.vline(
                            VLine::new("N·Fc ± Br", lo).color(Color32::from_rgb(255, 110, 255)),
                        );
                        pu.vline(
                            VLine::new("N·Fc ± Br", hi).color(Color32::from_rgb(255, 110, 255)),
                        );
                    }
                }
                pu.vline(
                    VLine::new("N·Fc", marker)
                        .color(Color32::from_rgba_unmultiplied(255, 220, 0, 160))
                        .style(egui_plot::LineStyle::dashed_loose()),
                );
                let r = pu.response().clone();
                if r.clicked_by(PointerButton::Primary)
                    && let Some(p) = pu.pointer_coordinate()
                {
                    new_carrier = Some(p.x);
                }
            });
        let _ = resp;
        if let Some(x) = new_carrier {
            self.carrier = x / f64::from(self.n.max(1));
        }
        self.info(ui, &mut actions);
        actions
    }

    fn info(&self, ui: &mut egui::Ui, actions: &mut Vec<HarmonicsAction>) {
        ui.horizontal_wrapped(|ui| {
            if let Some(r) = &self.result {
                match r.line {
                    Some(l) => {
                        ui.label(
                            RichText::new(format!(
                                "Line {} → Fc {:.4} ± {:.4} Hz, SNR {:.1} dB, share {:.3}{}",
                                format_hz(l.freq_n, 3),
                                l.carrier,
                                l.uncertainty,
                                l.snr_db,
                                l.share,
                                if l.clear { "" } else { " (no clear line)" }
                            ))
                            .monospace(),
                        );
                    }
                    None => {
                        ui.label("No line");
                    }
                }
                if let Some(br) = r.br {
                    ui.separator();
                    ui.label(RichText::new(format!("sidelines: Br {br:.4} Bd")).monospace());
                }
            }
            if let Some(a) = &self.auto {
                ui.separator();
                match a.n_ary {
                    Some(n) => {
                        ui.label(
                            RichText::new(format!(
                                "Suggested n-Ary {n}{}",
                                if a.qam_hint {
                                    " (weak line: probably QAM)"
                                } else {
                                    ""
                                }
                            ))
                            .color(Color32::from_rgb(90, 220, 120)),
                        );
                        if ui.small_button("Set").clicked() {
                            actions.push(HarmonicsAction::SetNary(n));
                        }
                    }
                    None => {
                        ui.label(
                            RichText::new("No clear line for N = 2…16")
                                .color(Color32::from_rgb(230, 180, 60)),
                        );
                    }
                }
            }
            if let Some(m) = &self.measured {
                ui.separator();
                ui.label(
                    RichText::new(format!(
                        "Measured: Fc {:.5} ± {:.5} Hz",
                        m.carrier, m.uncertainty
                    ))
                    .monospace()
                    .strong(),
                );
            }
            if let Some(e) = &self.error {
                ui.label(RichText::new(e).color(Color32::LIGHT_RED));
            }
        });
    }
}
