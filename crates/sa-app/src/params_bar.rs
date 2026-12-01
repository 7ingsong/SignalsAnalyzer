//! Params bar (G-5, B-4): the document's current Br and carrier with their source badge.
//! Typing a value makes it Manual; measurement results set them through "Set as Br" /
//! "Set as Carrier". Derived documents inherit the values (see `sa_analysis::ops`).

use eframe::egui::{self, Color32, Id, RichText};
use sa_core::{Param, ParamSource, SignalParams};

/// Badge colour of a parameter source.
pub fn source_color(s: ParamSource) -> Color32 {
    match s {
        ParamSource::Measured => Color32::from_rgb(90, 190, 110),
        ParamSource::Adp => Color32::from_rgb(90, 160, 240),
        ParamSource::Manual => Color32::from_rgb(235, 170, 60),
        ParamSource::Session => Color32::from_rgb(170, 170, 170),
        ParamSource::Derived => Color32::from_rgb(190, 130, 230),
    }
}

fn fmt(v: f64) -> String {
    crate::plot_util::trim_num(v, 6)
}

/// A text field committing on Enter / focus loss when its text differs from the shown value:
/// `Some(None)` = cleared, `Some(Some(v))` = new value, `None` = unchanged.
fn field(ui: &mut egui::Ui, id: Id, value: Option<Param>, width: f32) -> Option<Option<f64>> {
    let shown = value.map(|p| fmt(p.value)).unwrap_or_default();
    let mut text: String = ui
        .data(|d| d.get_temp::<String>(id))
        .unwrap_or_else(|| shown.clone());
    let r = ui.add(
        egui::TextEdit::singleline(&mut text)
            .id(id.with("edit"))
            .desired_width(width)
            .hint_text("–"),
    );
    if r.has_focus() {
        ui.data_mut(|d| d.insert_temp(id, text.clone()));
        return None;
    }
    let had = ui.data_mut(|d| d.remove_temp::<String>(id)).is_some();
    if r.lost_focus() || had {
        // Unedited text (focus moved in and out): keep the value *and* its source — a
        // measured / ADP value must not silently become manual.
        if text.trim() == shown {
            return None;
        }
        let t = text.trim().replace(',', ".");
        if t.is_empty() {
            return value.is_some().then_some(None);
        }
        if let Ok(v) = t.parse::<f64>()
            && v.is_finite()
        {
            return Some(Some(v));
        }
    }
    None
}

fn badge(ui: &mut egui::Ui, p: Option<Param>) {
    match p {
        Some(p) => {
            ui.label(
                RichText::new(p.source.label())
                    .small()
                    .color(Color32::BLACK)
                    .background_color(source_color(p.source)),
            )
            .on_hover_text(match p.source {
                ParamSource::Measured => "Set from a measurement (Measurement of Freq)",
                ParamSource::Adp => "Set from ADP (automatic definition of parameters)",
                ParamSource::Manual => "Entered by hand",
                ParamSource::Derived => {
                    "Intrinsic to this signal (e.g. the ISD corrector's output); the session's Br \
                     / Sc do not replace it"
                }
                ParamSource::Session => {
                    "The session's last measurement (Br / Sc of the Info overlay), taken when a \
                     module opened"
                }
            });
        }
        None => {
            ui.label(RichText::new("not set").small().weak());
        }
    }
}

/// Draw the bar; returns `true` if the parameters were changed.
pub fn params_bar(
    ui: &mut egui::Ui,
    salt: impl std::hash::Hash + std::fmt::Debug,
    p: &mut SignalParams,
) -> bool {
    let id = Id::unique(("params_bar", salt));
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(RichText::new("Br").strong())
            .on_hover_text("Current symbol rate of this signal, passed on to derived windows");
        if let Some(v) = field(ui, id.with("br"), p.baud_rate, 90.0) {
            p.set_baud_rate(v, ParamSource::Manual);
            changed = true;
        }
        ui.label("Bd");
        badge(ui, p.baud_rate);
        if p.baud_rate.is_some() && ui.small_button("×").on_hover_text("Clear Br").clicked() {
            p.baud_rate = None;
            changed = true;
        }
        ui.separator();
        ui.label(RichText::new("Carrier").strong())
            .on_hover_text("Current carrier frequency of this signal");
        if let Some(v) = field(ui, id.with("fc"), p.carrier, 100.0) {
            p.set_carrier(v, ParamSource::Manual);
            changed = true;
        }
        ui.label("Hz");
        badge(ui, p.carrier);
        if p.carrier.is_some()
            && ui
                .small_button("×")
                .on_hover_text("Clear the carrier")
                .clicked()
        {
            p.carrier = None;
            changed = true;
        }
    });
    changed
}
