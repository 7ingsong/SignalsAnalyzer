//! X / Y scales (axes with tick labels) of the custom-painted plots (U-21, GitHub issue #13):
//! the WaveForm window and its lag mode (ACF / CCF). They look like the sonogram's scales
//! (same strip sizes, font, colours and tick density, light / dark theme) and use the shared
//! tick rules of [`sa_core::format`].
//!
//! Options ▸ Show scales (on by default, remembered in settings.json) switches them in every
//! such window at once ([`set_show_scales`] / [`show_scales`]); off gives the layout without
//! scales. Tick computation is O(ticks): only the visible grid is generated.

use eframe::egui::{self, Align2, FontId, Pos2, Rect, Stroke};
use sa_core::format::{freq_tick_label, nice_ticks, time_tick_label, time_ticks, value_tick_label};

/// Width of a Y scale strip (the sonogram's frequency scale has the same width).
pub const AXIS_W: f32 = 70.0;
/// Height of an X scale strip (the sonogram's time scale has the same height).
pub const AXIS_H: f32 = 18.0;
/// Points per X tick (target density, as the sonogram's time scale).
const X_TICK_PX: f32 = 90.0;
/// Points per Y tick (target density, as the sonogram's frequency scale).
const Y_TICK_PX: f32 = 40.0;
/// Font size of the tick labels.
const FONT: f32 = 11.0;

fn show_scales_id() -> egui::Id {
    egui::Id::unique("sa_show_scales")
}

/// Options ▸ Show scales (U-21): the app sets it from the settings; the WF / ACF / CCF windows
/// read it every frame through [`show_scales`].
pub fn set_show_scales(ctx: &egui::Context, on: bool) {
    ctx.data_mut(|d| d.insert_temp(show_scales_id(), on));
}

/// Whether the custom plots show their X / Y scales (on unless switched off).
pub fn show_scales(ctx: &egui::Context) -> bool {
    ctx.data(|d| d.get_temp(show_scales_id())).unwrap_or(true)
}

/// A tick of a painted scale: screen position along the scale, value and label.
#[derive(Debug, Clone, PartialEq)]
pub struct Tick {
    /// Screen x (X scale) or y (Y scale).
    pub pos: f32,
    /// Value at that position (s for time and lag, the signal's units or Hz).
    pub value: f64,
    pub label: String,
}

/// What an X scale shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum XUnit {
    /// Time (s) of the signal, labelled as the sonogram's time scale (`"12.5 s"`, `"1:02.5"`).
    Time,
    /// Lag (s) of an ACF / CCF, labelled in ms (`"2.5 ms"`), in s from 10 s on.
    Lag,
}

/// What a Y scale shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum YUnit {
    /// Amplitude / correlation value in the signal's own units.
    Value,
    /// Frequency (Hz) — the phase detector's output, labelled as the sonogram's frequency
    /// scale (`"1.2 kHz"`).
    Hz,
}

/// Ticks `(value, label)` of an X scale over `lo..hi` seconds, `width` points wide.
pub fn x_ticks(unit: XUnit, lo: f64, hi: f64, width: f32) -> Vec<(f64, String)> {
    let n = ((width / X_TICK_PX) as usize).max(2);
    match unit {
        XUnit::Time => {
            let (ticks, step) = time_ticks(lo, hi, n);
            ticks
                .into_iter()
                .map(|t| (t, time_tick_label(t, step)))
                .collect()
        }
        XUnit::Lag if lo.abs().max(hi.abs()) >= 10.0 => {
            let (ticks, step) = nice_ticks(lo, hi, n);
            ticks
                .into_iter()
                .map(|t| (t, format!("{} s", value_tick_label(t, step))))
                .collect()
        }
        XUnit::Lag => {
            let (ticks, step) = nice_ticks(lo * 1e3, hi * 1e3, n);
            ticks
                .into_iter()
                .map(|ms| (ms * 1e-3, format!("{} ms", value_tick_label(ms, step))))
                .collect()
        }
    }
}

/// Ticks `(value, label)` of a Y scale over `lo..hi`, `height` points high.
pub fn y_ticks(unit: YUnit, lo: f64, hi: f64, height: f32) -> Vec<(f64, String)> {
    let n = ((height / Y_TICK_PX) as usize).max(2);
    let (ticks, step) = nice_ticks(lo, hi, n);
    let span = (hi - lo).abs();
    ticks
        .into_iter()
        .map(|v| {
            let label = match unit {
                YUnit::Value => value_tick_label(v, step),
                YUnit::Hz => freq_tick_label(v, step, span),
            };
            (v, label)
        })
        .collect()
}

fn style(ui: &egui::Ui) -> (egui::Color32, Stroke, FontId) {
    (
        ui.visuals().text_color(),
        Stroke::new(1.0, ui.visuals().weak_text_color()),
        FontId::proportional(FONT),
    )
}

/// Paint an X scale in `axis` (the strip under `plot`): a short tick under the plot and a
/// label for every tick; labels at the ends stay inside the strip.
pub fn paint_x(ui: &egui::Ui, plot: Rect, axis: Rect, ticks: &[Tick]) {
    let (text, tick, font) = style(ui);
    let painter = ui.painter().with_clip_rect(axis.expand(1.0));
    for Tick { pos: x, label, .. } in ticks {
        if !(plot.left() - 0.5..=plot.right() + 0.5).contains(x) {
            continue;
        }
        painter.line_segment(
            [
                Pos2::new(*x, plot.bottom()),
                Pos2::new(*x, plot.bottom() + 4.0),
            ],
            tick,
        );
        let half = 3.2 * label.len() as f32;
        let lx = x.clamp(
            axis.left() + half,
            (axis.right() - half).max(axis.left() + half),
        );
        painter.text(
            Pos2::new(lx, axis.top() + 4.0),
            Align2::CENTER_TOP,
            label,
            font.clone(),
            text,
        );
    }
}

/// Paint a Y scale in `axis` (the strip left of `plot`): a short tick left of the plot and a
/// right-aligned label for every tick; labels at the ends stay inside the strip.
pub fn paint_y(ui: &egui::Ui, plot: Rect, axis: Rect, ticks: &[Tick]) {
    let (text, tick, font) = style(ui);
    let painter = ui.painter().with_clip_rect(axis.expand(1.0));
    for Tick { pos: y, label, .. } in ticks {
        if !(plot.top() - 0.5..=plot.bottom() + 0.5).contains(y) {
            continue;
        }
        painter.line_segment(
            [Pos2::new(plot.left() - 4.0, *y), Pos2::new(plot.left(), *y)],
            tick,
        );
        let ly = y.clamp(
            axis.top() + 6.0,
            (axis.bottom() - 6.0).max(axis.top() + 6.0),
        );
        painter.text(
            Pos2::new(axis.right() - 6.0, ly),
            Align2::RIGHT_CENTER,
            label,
            font.clone(),
            text,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn option_defaults_on_and_switches() {
        let ctx = egui::Context::default();
        assert!(show_scales(&ctx));
        set_show_scales(&ctx, false);
        assert!(!show_scales(&ctx));
        set_show_scales(&ctx, true);
        assert!(show_scales(&ctx));
    }

    #[test]
    fn time_ticks_as_the_sonogram() {
        let t = x_ticks(XUnit::Time, 2.0, 4.0, 900.0);
        assert!(t.len() >= 5 && t.len() <= 21, "{t:?}");
        assert!(t.iter().all(|(v, _)| (2.0..=4.0).contains(v)));
        assert!(t.iter().any(|(v, l)| *v == 3.0 && l == "3.0 s"), "{t:?}");
        // Minutes as m:ss.
        let t = x_ticks(XUnit::Time, 60.0, 180.0, 400.0);
        assert!(t.iter().any(|(_, l)| l == "2:00"), "{t:?}");
        // Narrow: at least the ends of a 2-tick grid.
        assert!(!x_ticks(XUnit::Time, 0.0, 1.0, 50.0).is_empty());
        // Empty / broken ranges: no ticks.
        assert!(x_ticks(XUnit::Time, 1.0, 1.0, 500.0).is_empty());
        assert!(x_ticks(XUnit::Time, f64::NAN, 1.0, 500.0).is_empty());
    }

    #[test]
    fn lag_ticks_in_ms() {
        let t = x_ticks(XUnit::Lag, 0.0, 0.05, 500.0);
        assert!(
            t.iter()
                .any(|(v, l)| (*v - 0.01).abs() < 1e-12 && l == "10 ms"),
            "{t:?}"
        );
        assert_eq!(t[0], (0.0, "0 ms".to_string()));
        let t = x_ticks(XUnit::Lag, 0.0, 0.002, 500.0);
        assert!(t.iter().any(|(_, l)| l == "0.5 ms"), "{t:?}");
        // Long lags in seconds.
        let t = x_ticks(XUnit::Lag, 0.0, 40.0, 500.0);
        assert!(t.iter().any(|(_, l)| l == "20 s"), "{t:?}");
    }

    #[test]
    fn value_and_hz_ticks() {
        let t = y_ticks(YUnit::Value, -1.0, 1.0, 400.0);
        assert!(t.iter().any(|(v, l)| *v == 0.0 && l == "0.0"), "{t:?}");
        assert!(
            t.iter()
                .any(|(v, l)| (*v - 0.4).abs() < 1e-12 && l == "0.4"),
            "{t:?}"
        );
        let t = y_ticks(YUnit::Hz, 1000.0, 3000.0, 400.0);
        assert!(
            t.iter().any(|(v, l)| *v == 2000.0 && l == "2000 Hz"),
            "{t:?}"
        );
        let t = y_ticks(YUnit::Hz, -20_000.0, 20_000.0, 400.0);
        assert!(t.iter().any(|(_, l)| l == "10 kHz"), "{t:?}");
        // Dense enough, never crowded: about one tick per 40 points.
        let t = y_ticks(YUnit::Value, 0.0, 1.0, 400.0);
        assert!((5..=16).contains(&t.len()), "{}", t.len());
    }
}
