//! Floating result windows: Measurement of Freq (C-3) and ADP (B-2), with "Set as Br" /
//! "Set as Carrier" (G-5, B-4) and "Copy".

use eframe::egui::{self, Color32, RichText};
use sa_analysis::measure::{AdpResult, FreqMeasurement, LineKind};
use sa_core::format::format_mmss;
use sa_core::{DocId, ParamSource};

use crate::plot_util::{HZ_DEC, fmt_freq};

/// What a result window asks the app to do.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ResultAction {
    /// Set the document's Br.
    SetBr(DocId, f64, ParamSource),
    /// Set the document's carrier.
    SetCarrier(DocId, f64, ParamSource),
}

/// Content of a result window.
#[derive(Debug, Clone)]
pub enum ResultKind {
    /// Measurement of Freq.
    Freq(FreqMeasurement),
    /// ADP.
    Adp(AdpResult),
}

/// A floating result window.
#[derive(Debug, Clone)]
pub struct ResultWin {
    /// Unique window id.
    pub id: u64,
    /// Document measured.
    pub doc: DocId,
    /// Title of that document.
    pub doc_title: String,
    /// Its sample rate.
    pub sr: f64,
    /// The result.
    pub kind: ResultKind,
    /// Window open.
    pub open: bool,
    /// Message after an action ("Br set").
    note: Option<String>,
    /// An action on an unreliable result waiting for confirmation.
    pending: Option<ResultAction>,
}

/// ADP results below this confidence ask for confirmation before they are used.
pub const ADP_CONFIRM_BELOW: f64 = 0.5;

impl ResultWin {
    /// New window.
    pub fn new(id: u64, doc: DocId, doc_title: String, sr: f64, kind: ResultKind) -> ResultWin {
        ResultWin {
            id,
            doc,
            doc_title,
            sr,
            kind,
            open: true,
            note: None,
            pending: None,
        }
    }

    /// Window title.
    pub fn title(&self) -> &'static str {
        match self.kind {
            ResultKind::Freq(_) => "Measurement of Freq",
            ResultKind::Adp(_) => "ADP — Br",
        }
    }

    /// Plain-text summary (Copy).
    pub fn text(&self) -> String {
        match &self.kind {
            ResultKind::Freq(m) => {
                let l = &m.line;
                format!(
                    "{:.6} Hz ± {:.6} Hz, SNR {:.1} dB, amplitude {:.6}, band {:.3}–{:.3} Hz, {}",
                    l.freq,
                    l.uncertainty_hz,
                    l.snr_db,
                    l.amp,
                    m.band.0,
                    m.band.1,
                    self.span(m.range)
                )
            }
            ResultKind::Adp(r) => match r.best {
                Some(b) => format!(
                    "Br {:.6} Bd{}, confidence {:.2}, {}",
                    b.br,
                    b.uncertainty
                        .map(|u| format!(" ± {u:.6}"))
                        .unwrap_or_default(),
                    r.confidence,
                    b.detector.name()
                ),
                None => match r.periodicity {
                    Some(p) if p.kind != LineKind::Clock => format!(
                        "ADP: no clock found; strongest periodicity {:.6} Hz ({})",
                        p.br,
                        p.kind.note()
                    ),
                    Some(p) => format!(
                        "ADP: no clock found; strongest periodicity {:.6} Hz (a weak clock line)",
                        p.br
                    ),
                    None => "ADP: no clock found".into(),
                },
            },
        }
    }

    fn span(&self, (a, b): (usize, usize)) -> String {
        format!(
            "{} – {} ({:.3} s)",
            format_mmss(a as f64 / self.sr),
            format_mmss(b as f64 / self.sr),
            (b - a) as f64 / self.sr
        )
    }

    /// Why the result should not be used without confirmation (`None` = reliable).
    pub fn warning(&self) -> Option<String> {
        match &self.kind {
            ResultKind::Freq(m) => {
                (!m.line.status.is_ok()).then(|| m.line.status.warning().to_string())
            }
            // "No clock found" says it already (no Br to confirm).
            ResultKind::Adp(r) => {
                (r.best.is_some() && r.confidence < ADP_CONFIRM_BELOW).then(|| {
                    format!(
                        "Low confidence ({:.0} %): the line may be noise, a harmonic, or the \
                     fragment too short",
                        100.0 * r.confidence
                    )
                })
            }
        }
    }

    /// Queue `a`, asking for confirmation first if the result is unreliable.
    fn request(&mut self, a: ResultAction, out: &mut Vec<ResultAction>, done: String) {
        if self.warning().is_some() {
            self.pending = Some(a);
        } else {
            out.push(a);
            self.note = Some(done);
        }
    }

    /// Draw the body.
    pub fn ui(&mut self, ui: &mut egui::Ui) -> Vec<ResultAction> {
        let mut out = Vec::new();
        if let Some(w) = self.warning() {
            egui::Frame::new()
                .fill(Color32::from_rgb(110, 70, 0))
                .inner_margin(egui::Margin::same(6))
                .corner_radius(3.0)
                .show(ui, |ui| {
                    ui.label(RichText::new(format!("⚠ {w}")).color(Color32::WHITE));
                });
        }
        ui.label(RichText::new(&self.doc_title).weak());
        match self.kind.clone() {
            ResultKind::Freq(m) => {
                let l = m.line;
                ui.label(
                    RichText::new(format!("{:.6} Hz", l.freq))
                        .size(22.0)
                        .monospace()
                        .strong(),
                );
                egui::Grid::new(("res_grid", self.id))
                    .num_columns(2)
                    .show(ui, |ui| {
                        let mut row = |k: &str, v: String| {
                            ui.label(k);
                            ui.label(RichText::new(v).monospace());
                            ui.end_row();
                        };
                        row(
                            "Accuracy",
                            format!("± {:.6} Hz (≈95 %, k = 2)", l.uncertainty_hz),
                        );
                        row(
                            "SNR of the line",
                            format!("{:.1} dB in {:.4} Hz", l.snr_db, l.noise_bw_hz),
                        );
                        row(
                            "Amplitude",
                            format!(
                                "{:.6} ({:.2} dBFS)",
                                l.amp,
                                20.0 * l.amp.max(1e-300).log10()
                            ),
                        );
                        row("Band", format!("{:.3} – {:.3} Hz", m.band.0, m.band.1));
                        row("Fragment", self.span(m.range));
                        if l.decimation > 1 {
                            row(
                                "Analysis",
                                format!(
                                    "zoom ×{}, {} samples, {:.3} s",
                                    l.decimation, l.samples_used, l.duration_s
                                ),
                            );
                        }
                    });
                ui.separator();
                ui.horizontal(|ui| {
                    if ui
                        .button("Set as Br")
                        .on_hover_text("Use this frequency as the symbol rate (clock line)")
                        .clicked()
                    {
                        self.request(
                            ResultAction::SetBr(self.doc, l.freq, ParamSource::Measured),
                            &mut out,
                            format!("Br = {:.6} Bd set", l.freq),
                        );
                    }
                    if ui
                        .button("Set as Carrier")
                        .on_hover_text("Use this frequency as the carrier")
                        .clicked()
                    {
                        self.request(
                            ResultAction::SetCarrier(self.doc, l.freq, ParamSource::Measured),
                            &mut out,
                            format!("Carrier = {:.6} Hz set", l.freq),
                        );
                    }
                    if ui.button("Copy").clicked() {
                        ui.ctx().copy_text(format!("{:.6}", l.freq));
                        self.note = Some("Copied".into());
                    }
                    let sr = self.sr;
                    crate::export::csv_button(ui, "measurement_of_freq", || {
                        sa_analysis::export::freq_table(&m, sr)
                    });
                });
            }
            ResultKind::Adp(r) => {
                match r.best {
                    Some(b) => {
                        ui.label(
                            RichText::new(format!("Br {:.6} Bd", b.br))
                                .size(22.0)
                                .monospace()
                                .strong(),
                        );
                        ui.horizontal(|ui| {
                            ui.label("Confidence");
                            ui.add(
                                egui::ProgressBar::new(r.confidence as f32)
                                    .desired_width(140.0)
                                    .show_percentage(),
                            );
                        });
                        ui.label(format!(
                            "{}{}{}",
                            b.detector.name(),
                            if b.both { " (both detectors)" } else { "" },
                            b.uncertainty
                                .map(|u| format!(", ± {u:.6} Bd"))
                                .unwrap_or_default()
                        ));
                    }
                    None => {
                        ui.label(
                            RichText::new("No clock found")
                                .color(crate::ui_kit::error_text(ui.visuals())),
                        );
                        if let Some(p) = r.periodicity {
                            ui.label(format!(
                                "Strongest periodicity {:.6} Hz (period {:.3} ms): {}",
                                p.br,
                                1000.0 / p.br,
                                match p.kind {
                                    LineKind::Clock => "a clock line too weak to trust",
                                    k => k.note(),
                                }
                            ));
                        }
                    }
                }
                ui.label(
                    RichText::new(format!(
                        "Band {} – {} Hz, {}. ADP is not guaranteed: check the line in \
                         the spectrum of the envelope / MFSK clock, or enter Br by hand.",
                        fmt_freq(r.band.0, HZ_DEC),
                        fmt_freq(r.band.1, HZ_DEC),
                        self.span(r.range)
                    ))
                    .weak(),
                );
                ui.separator();
                egui::Grid::new(("adp_grid", self.id))
                    .num_columns(5)
                    .striped(true)
                    .show(ui, |ui| {
                        ui.label("Br, Bd");
                        ui.label("score");
                        ui.label("SNR");
                        ui.label("detector");
                        ui.label("");
                        ui.end_row();
                        let mut pick = None;
                        for c in &r.candidates {
                            ui.label(RichText::new(format!("{:.4}", c.br)).monospace());
                            ui.label(format!("{:.1} dB", c.score_db));
                            ui.label(
                                c.snr_db
                                    .map(|s| format!("{s:.1} dB"))
                                    .unwrap_or_else(|| "-".into()),
                            );
                            let det = ui.label(format!(
                                "{}{}{}",
                                c.detector.name(),
                                if c.both { " +" } else { "" },
                                if c.kind == LineKind::Clock {
                                    String::new()
                                } else {
                                    format!(" ({})", c.kind.name())
                                }
                            ));
                            if c.kind != LineKind::Clock {
                                det.on_hover_text(c.kind.note());
                            }
                            if ui.small_button("Set as Br").clicked() {
                                pick = Some(c.br);
                            }
                            ui.end_row();
                        }
                        if let Some(br) = pick {
                            self.request(
                                ResultAction::SetBr(self.doc, br, ParamSource::Adp),
                                &mut out,
                                format!("Br = {br:.6} Bd set"),
                            );
                        }
                    });
                ui.horizontal(|ui| {
                    if let Some(b) = r.best
                        && ui.button("Set as Br").clicked()
                    {
                        self.request(
                            ResultAction::SetBr(self.doc, b.br, ParamSource::Adp),
                            &mut out,
                            format!("Br = {:.6} Bd set", b.br),
                        );
                    }
                    if ui.button("Copy").clicked() {
                        ui.ctx().copy_text(self.text());
                        self.note = Some("Copied".into());
                    }
                    crate::export::csv_button(ui, "adp", || sa_analysis::export::adp_table(&r));
                });
            }
        }
        if let Some(a) = self.pending {
            ui.separator();
            ui.label(RichText::new("This result is not reliable. Use it anyway?").strong());
            ui.horizontal(|ui| {
                if ui.button("Set anyway").clicked() {
                    out.push(a);
                    self.note = Some("Set (unreliable result)".into());
                    self.pending = None;
                }
                if ui.button("Cancel").clicked() {
                    self.pending = None;
                }
            });
        }
        if let Some(n) = &self.note {
            ui.label(RichText::new(n).color(Color32::from_rgb(120, 220, 120)));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    //! Tester B-2: the ADP result window's text (Copy) for a clock, "no clock found" with the
    //! strongest periodicity and its kind, and a weak clock line.

    use super::*;
    use sa_analysis::measure::{BrCandidate, Detector};

    fn cand(br: f64, kind: LineKind) -> BrCandidate {
        BrCandidate {
            br,
            score_db: 30.0,
            prominence_db: 25.0,
            snr_db: Some(28.0),
            uncertainty: Some(0.0125),
            detector: Detector::Envelope,
            both: false,
            kind,
        }
    }

    fn win(best: Option<BrCandidate>, conf: f64, periodicity: Option<BrCandidate>) -> ResultWin {
        let r = AdpResult {
            best,
            confidence: conf,
            candidates: best.into_iter().chain(periodicity).collect(),
            periodicity,
            activity: None,
            range: (0, 8000),
            band: (1000.0, 2600.0),
            carriers_removed: Vec::new(),
        };
        ResultWin::new(1, DocId(1), "x".into(), 8000.0, ResultKind::Adp(r))
    }

    #[test]
    fn adp_text_clock() {
        let w = win(Some(cand(1200.0001, LineKind::Clock)), 0.93, None);
        assert_eq!(
            w.text(),
            "Br 1200.000100 Bd ± 0.012500, confidence 0.93, Envelope"
        );
        assert!(w.warning().is_none());
        let w = win(Some(cand(1200.0, LineKind::Clock)), 0.3, None);
        assert!(w.warning().unwrap().contains("30 %"));
    }

    #[test]
    fn adp_text_no_clock_with_each_kind() {
        for kind in [
            LineKind::BurstFrame,
            LineKind::PulseTrain,
            LineKind::MainsHum,
            LineKind::ToneBeat,
        ] {
            let w = win(None, 0.0, Some(cand(150.0, kind)));
            assert_eq!(
                w.text(),
                format!(
                    "ADP: no clock found; strongest periodicity 150.000000 Hz ({})",
                    kind.note()
                )
            );
            assert!(w.text().contains("not Br"), "{kind:?}");
        }
        let w = win(None, 0.0, Some(cand(37.5, LineKind::Clock)));
        assert_eq!(
            w.text(),
            "ADP: no clock found; strongest periodicity 37.500000 Hz (a weak clock line)"
        );
        assert_eq!(win(None, 0.0, None).text(), "ADP: no clock found");
        assert!(win(None, 0.0, None).warning().is_none());
        assert_eq!(win(None, 0.0, None).title(), "ADP — Br");
    }
}
