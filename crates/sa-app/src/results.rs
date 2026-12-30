//! Floating result windows: Measurement of Freq (C-3), ADP (B-2) and Classify (K-5), with
//! "Set as Br" / "Set as Carrier" / "Apply to document" (G-5, B-4) and "Copy".

use eframe::egui::{self, Color32, RichText};
use sa_analysis::classify::{ClassifyResult, GUESS_CAP, SignalClass};
use sa_analysis::measure::{AdpResult, FreqMeasurement, LineKind};
use sa_core::format::format_mmss;
use sa_core::{DocId, ParamSource, SignalParams};

use crate::plot_util::{HZ_DEC, fmt_freq};

/// What a result window asks the app to do.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ResultAction {
    /// Set the document's Br.
    SetBr(DocId, f64, ParamSource),
    /// Set the document's carrier.
    SetCarrier(DocId, f64, ParamSource),
    /// Classify's "Apply to document" (K-5): write these parameters (one Undo step).
    ApplyParams(DocId, ParamsToApply),
    /// Classify's "Show as markers": the document's V markers to these samples and its H
    /// markers to this band (an Undo step).
    SetMarkers(DocId, (usize, usize), (f64, f64)),
}

/// The measured parameters a Classify result writes into the document (K-5, G-5): Br, carrier,
/// n-Ary and the tone / subcarrier spacing ("Shift"). Absent values are not written (the
/// document keeps its own).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ParamsToApply {
    /// Br, Bd, with its source (ADP, or measured by a tool).
    pub br: Option<(f64, ParamSource)>,
    /// Carrier, Hz.
    pub carrier: Option<f64>,
    /// n-Ary.
    pub n_ary: Option<u32>,
    /// Spacing of adjacent tones (FSK / MFSK, MSK) or subcarriers (OFDM), Hz.
    pub shift: Option<f64>,
}

impl ParamsToApply {
    /// What `r` measured for its top class.
    pub fn from_result(r: &ClassifyResult) -> ParamsToApply {
        let p = &r.params;
        let fin = |v: Option<f64>| v.filter(|x| x.is_finite());
        let src = if p.br_source.as_deref().is_some_and(|s| s.starts_with("ADP")) {
            ParamSource::Adp
        } else {
            ParamSource::Measured
        };
        ParamsToApply {
            br: fin(p.br).filter(|b| *b > 0.0).map(|b| (b, src)),
            carrier: fin(p.carrier),
            n_ary: p.n_ary.filter(|n| *n >= 2),
            // Two tones: their spacing is the shift.
            shift: fin(p.spacing_hz)
                .or_else(|| fin(p.shift_hz).filter(|_| p.tone_count == Some(2)))
                .filter(|s| *s > 0.0),
        }
    }

    /// Nothing to write.
    pub fn is_empty(&self) -> bool {
        *self == ParamsToApply::default()
    }

    /// `params` with these values written (the others kept).
    pub fn applied(&self, params: &SignalParams) -> SignalParams {
        let mut p = *params;
        if let Some((b, src)) = self.br {
            p.set_baud_rate(Some(b), src);
        }
        if let Some(c) = self.carrier {
            p.set_carrier(Some(c), ParamSource::Measured);
        }
        if let Some(n) = self.n_ary {
            p.n_ary = Some(n);
        }
        if let Some(s) = self.shift {
            p.set_shift(Some(s), ParamSource::Measured);
        }
        p
    }

    /// `Br 1200 Bd, carrier 1800 Hz, n-Ary 4, shift 170 Hz` (the values present).
    pub fn describe(&self) -> String {
        let mut v = Vec::new();
        if let Some((b, _)) = self.br {
            v.push(format!("Br {b:.3} Bd"));
        }
        if let Some(c) = self.carrier {
            v.push(format!("carrier {c:.3} Hz"));
        }
        if let Some(n) = self.n_ary {
            v.push(format!("n-Ary {n}"));
        }
        if let Some(s) = self.shift {
            v.push(format!("shift {s:.3} Hz"));
        }
        v.join(", ")
    }
}

/// Content of a result window.
#[derive(Debug, Clone)]
pub enum ResultKind {
    /// Measurement of Freq.
    Freq(FreqMeasurement),
    /// ADP.
    Adp(AdpResult),
    /// Classify (K-5).
    Classify(Box<ClassifyResult>),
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
            ResultKind::Classify(_) => "Classify",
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
            ResultKind::Classify(r) => r.report(),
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
            // K-4: at or below the guess cap the class has no specific confirmation.
            ResultKind::Classify(r) => {
                (r.class == SignalClass::Unknown || r.confidence <= GUESS_CAP).then(|| {
                    format!(
                        "{} ({:.2}): the parameters may be wrong; check them with the module \
                         (ADP, X^N, AOF, OFDM) before using them",
                        if r.class == SignalClass::Unknown {
                            "Unknown signal"
                        } else {
                            "A guess"
                        },
                        r.confidence
                    )
                })
            }
        }
    }

    /// The action waiting for "Set anyway" (an unreliable result).
    #[cfg(test)]
    pub fn pending(&self) -> Option<&ResultAction> {
        self.pending.as_ref()
    }

    /// Classify's "Apply to document" button: queue the parameters (`apply`) in `out`, or for
    /// a guess / unknown result park them until "Set anyway".
    pub(crate) fn apply_to_document(&mut self, apply: ParamsToApply, out: &mut Vec<ResultAction>) {
        self.request(
            ResultAction::ApplyParams(self.doc, apply),
            out,
            format!("Applied: {}", apply.describe()),
        );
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
            ResultKind::Classify(r) => self.classify_ui(ui, &r, &mut out),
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

impl ResultWin {
    /// K-5 body of the Classify window: the top class and its confidence, the parameters,
    /// what was analysed (and how it was chosen), the ranked alternatives with their evidence,
    /// the tools not run and the timings (collapsed), "Apply to document", "Show as markers"
    /// and "Copy".
    fn classify_ui(&mut self, ui: &mut egui::Ui, r: &ClassifyResult, out: &mut Vec<ResultAction>) {
        ui.label(RichText::new(&r.label).size(22.0).monospace().strong());
        ui.horizontal(|ui| {
            ui.label("Confidence");
            ui.add(
                egui::ProgressBar::new(r.confidence.clamp(0.0, 1.0) as f32)
                    .desired_width(140.0)
                    .text(format!("{:.2}", r.confidence)),
            );
            if r.class.name() != r.label {
                ui.label(RichText::new(r.class.name()).weak());
            }
        });
        for w in &r.warnings {
            ui.label(
                RichText::new(format!("⚠ {w}")).color(crate::ui_kit::error_text(ui.visuals())),
            );
        }
        // What was analysed, and how it was chosen (K-2).
        let s = &r.selection;
        ui.label(format!(
            "Segment {:.3}–{:.3} s{}, band {:.2}–{:.2} Hz{}",
            s.time_s.0,
            s.time_s.1,
            if s.segment_auto {
                " (chosen automatically)"
            } else {
                ""
            },
            s.band.0,
            s.band.1,
            if s.band_auto {
                " (chosen automatically)"
            } else {
                ""
            }
        ));
        for n in &s.notes {
            ui.label(RichText::new(n).weak());
        }
        ui.separator();
        egui::ScrollArea::vertical()
            .id_salt(("cls_scroll", self.id))
            .max_height(460.0)
            .auto_shrink([false, true])
            .show(ui, |ui| {
                egui::CollapsingHeader::new("Parameters")
                    .id_salt(("cls_params", self.id))
                    .default_open(true)
                    .show(ui, |ui| {
                        egui::Grid::new(("cls_grid", self.id))
                            .num_columns(2)
                            .striped(true)
                            .show(ui, |ui| {
                                for (k, v) in classify_rows(r) {
                                    ui.label(k);
                                    ui.label(RichText::new(v).monospace());
                                    ui.end_row();
                                }
                            });
                    });
                if let Some(t) = r.ranked.first() {
                    egui::CollapsingHeader::new(format!("Evidence for {}", t.label))
                        .id_salt(("cls_top", self.id))
                        .default_open(true)
                        .show(ui, |ui| {
                            for e in &t.evidence {
                                ui.label(format!("• {e}"));
                            }
                        });
                }
                egui::CollapsingHeader::new(format!(
                    "Alternatives ({})",
                    r.ranked.len().saturating_sub(1)
                ))
                .id_salt(("cls_alt", self.id))
                .default_open(true)
                .show(ui, |ui| {
                    for (i, c) in r.ranked.iter().enumerate().skip(1) {
                        egui::CollapsingHeader::new(format!(
                            "{}. {} ({:.2})",
                            i + 1,
                            c.label,
                            c.confidence
                        ))
                        .id_salt(("cls_alt_i", self.id, i))
                        .default_open(false)
                        .show(ui, |ui| {
                            for e in &c.evidence {
                                ui.label(format!("• {e}"));
                            }
                        });
                    }
                });
                if !r.tools.skipped.is_empty() {
                    egui::CollapsingHeader::new("Tools not run")
                        .id_salt(("cls_skip", self.id))
                        .default_open(false)
                        .show(ui, |ui| {
                            for t in &r.tools.skipped {
                                ui.label(t);
                            }
                        });
                }
                egui::CollapsingHeader::new("Timings")
                    .id_salt(("cls_time", self.id))
                    .default_open(false)
                    .show(ui, |ui| {
                        for t in &r.timings {
                            ui.label(
                                RichText::new(format!("{:<12} {:>8.0} ms", t.stage, t.ms))
                                    .monospace(),
                            );
                        }
                    });
            });
        ui.separator();
        let apply = ParamsToApply::from_result(r);
        ui.horizontal(|ui| {
            let tip = format!(
                "Write {} into the document's parameters (PhasePlane, the demodulators and \
                 OFDM use them); one Undo step",
                apply.describe()
            );
            if ui
                .add_enabled(!apply.is_empty(), egui::Button::new("Apply to document"))
                .on_hover_text(tip)
                .on_disabled_hover_text("Nothing was measured to write into the document")
                .clicked()
            {
                self.apply_to_document(apply, out);
            }
            if ui
                .button("Show as markers")
                .on_hover_text(
                    "Set the document's V markers to the segment analysed and its H markers to \
                     the band (one Undo step)",
                )
                .clicked()
            {
                out.push(ResultAction::SetMarkers(
                    self.doc,
                    r.selection.range,
                    r.selection.band,
                ));
                self.note = Some("Markers set to the segment and band analysed".into());
            }
            if ui.button("Copy").clicked() {
                ui.ctx().copy_text(r.report());
                self.note = Some("Copied".into());
            }
        });
    }
}

/// The parameter rows of a Classify result `(label, value)`; only the values present.
pub fn classify_rows(r: &ClassifyResult) -> Vec<(&'static str, String)> {
    let mut v = Vec::new();
    let f = &r.features;
    if let Some(o) = f.occupied {
        let bw = |e: (f64, f64)| format!("{:.2} Hz ({:.2} – {:.2})", e.1 - e.0, e.0, e.1);
        v.push(("Bandwidth −3 dB", bw(o.x3_db)));
        v.push(("Bandwidth −10 dB", bw(o.x10_db)));
        v.push(("Bandwidth 99 %", bw(o.p99)));
    }
    v.push((
        "Band edges",
        format!("{:.2} – {:.2} Hz", f.active_band.0, f.active_band.1),
    ));
    v.push(("In-band SNR", format!("{:.1} dB", f.snr_db)));
    let p = &r.params;
    if let Some(b) = p.br {
        v.push((
            "Br",
            format!(
                "{b:.3} Bd{}{}",
                p.br_confidence
                    .map(|c| format!(", confidence {c:.2}"))
                    .unwrap_or_default(),
                p.br_source
                    .as_deref()
                    .map(|s| format!(" ({s})"))
                    .unwrap_or_default()
            ),
        ));
    }
    if let Some(c) = p.carrier {
        v.push(("Carrier", format!("{c:.2} Hz")));
    }
    if let Some(n) = p.tone_count {
        v.push(("Tones", n.to_string()));
    }
    if !p.tones.is_empty() {
        v.push((
            "Tone frequencies",
            p.tones
                .iter()
                .map(|t| format!("{t:.2}"))
                .collect::<Vec<_>>()
                .join(", "),
        ));
    }
    if let Some(sp) = p.spacing_hz {
        v.push(("Spacing", format!("{sp:.2} Hz")));
    }
    if let Some(sh) = p.shift_hz {
        v.push(("Shift (extreme tones)", format!("{sh:.2} Hz")));
    }
    if let Some(h) = p.h {
        v.push(("Index h", format!("{h:.3}")));
    }
    if let Some(n) = p.n_ary {
        v.push(("n-Ary", n.to_string()));
    }
    if let Some(o) = p.ofdm {
        if let Some(n) = o.channels {
            v.push(("OFDM channels N", n.to_string()));
        }
        v.push(("OFDM Δf", format!("{:.4} Hz", o.spacing_hz)));
        v.push(("OFDM symbol rate", format!("{:.4} Bd", o.symbol_rate)));
        v.push((
            "OFDM LU / LG",
            format!("{} / {} (K {:.4})", o.lu, o.lg, o.k),
        ));
    }
    if let Some(prf) = p.prf_hz {
        v.push(("PRF", format!("{prf:.3} Hz (period {:.3} ms)", 1e3 / prf)));
    }
    if let Some(cr) = p.chirp_rate_hz_s {
        v.push(("Chirp rate", format!("{cr:.0} Hz/s")));
    }
    v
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
