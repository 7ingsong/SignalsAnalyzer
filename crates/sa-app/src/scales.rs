//! X / Y scales (axes with tick labels) of the custom-painted plots (U-21, GitHub issue #13):
//! the WaveForm window and its lag mode (ACF / CCF). They look like the sonogram's scales
//! (same strip sizes, font, colours and tick density, light / dark theme) and use the shared
//! tick rules of [`sa_core::format`].
//!
//! Options ▸ Show scales (on by default, remembered in settings.json) switches them in every
//! such window at once ([`set_show_scales`] / [`show_scales`]); off gives the layout without
//! scales. Tick computation is O(ticks): only the visible grid is generated.

use eframe::egui::{self, FontId, Pos2, Rect, Stroke};
use sa_core::format::{freq_tick_label, nice_ticks, time_tick_label, time_ticks, value_tick_label};

/// Width of a Y scale strip (the sonogram's frequency scale has the same width).
pub const AXIS_W: f32 = 70.0;
/// Height of an X scale strip (the sonogram's time scale has the same height).
pub const AXIS_H: f32 = 18.0;
/// Points per X tick (target density; the sonogram's time scale uses it too).
pub const X_TICK_PX: f32 = 90.0;
/// Points per Y tick (target density; the sonogram's frequency scale uses it too).
pub const Y_TICK_PX: f32 = 64.0;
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
    let max_abs = lo.abs().max(hi.abs());
    match unit {
        XUnit::Time => {
            let (ticks, step) = time_ticks(lo, hi, n);
            let tmax = ticks.iter().fold(0.0f64, |m, t| m.max(t.abs()));
            ticks
                .into_iter()
                .map(|t| (t, time_tick_label(t, step, tmax)))
                .collect()
        }
        XUnit::Lag if max_abs >= 10.0 => {
            let (ticks, step) = nice_ticks(lo, hi, n);
            ticks
                .into_iter()
                .map(|t| (t, format!("{} s", value_tick_label(t, step, max_abs))))
                .collect()
        }
        XUnit::Lag => {
            let (ticks, step) = nice_ticks(lo * 1e3, hi * 1e3, n);
            ticks
                .into_iter()
                .map(|ms| {
                    let label = value_tick_label(ms, step, max_abs * 1e3);
                    (ms * 1e-3, format!("{label} ms"))
                })
                .collect()
        }
    }
}

/// Ticks `(value, label)` of a Y scale over `lo..hi`, `height` points high. One label form
/// per axis (the same unit / notation for every tick).
pub fn y_ticks(unit: YUnit, lo: f64, hi: f64, height: f32) -> Vec<(f64, String)> {
    let n = ((height / Y_TICK_PX) as usize).max(2);
    let (ticks, step) = nice_ticks(lo, hi, n);
    let max_abs = lo.abs().max(hi.abs());
    // The unit of a Hz axis is chosen once, from its largest value and its span.
    let span = max_abs.max((hi - lo).abs());
    ticks
        .into_iter()
        .map(|v| {
            let label = match unit {
                YUnit::Value => value_tick_label(v, step, max_abs),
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

/// Which of the label rectangles `rects` (in axis order) to draw: a label is left out when it
/// would touch the last one drawn (closer than `gap`), so labels never overlap, e.g. long
/// sub-µs time labels at deep zoom.
pub fn keep_apart(rects: &[Rect], gap: f32) -> Vec<bool> {
    let mut last: Option<Rect> = None;
    rects
        .iter()
        .map(|r| {
            let ok = last.is_none_or(|l| !l.expand(gap / 2.0).intersects(r.expand(gap / 2.0)));
            if ok {
                last = Some(*r);
            }
            ok
        })
        .collect()
}

/// Paint an X scale in `axis` (the strip under `plot`): a short tick under the plot and a
/// label for every tick; labels at the ends stay inside the strip, a label that would overlap
/// its neighbour is left out ([`keep_apart`]). Returns the drawn label rectangles.
pub fn paint_x(ui: &egui::Ui, plot: Rect, axis: Rect, ticks: &[Tick]) -> Vec<Rect> {
    let (text, tick, font) = style(ui);
    let painter = ui.painter().with_clip_rect(axis.expand(1.0));
    let shown: Vec<&Tick> = ticks
        .iter()
        .filter(|t| (plot.left() - 0.5..=plot.right() + 0.5).contains(&t.pos))
        .collect();
    for t in &shown {
        painter.line_segment(
            [
                Pos2::new(t.pos, plot.bottom()),
                Pos2::new(t.pos, plot.bottom() + 4.0),
            ],
            tick,
        );
    }
    // A label wider than the strip loses its unit, else is left out: never drawn cut.
    let width = |l: &str| {
        painter
            .layout_no_wrap(l.to_string(), font.clone(), text)
            .size()
            .x
    };
    let fitted = fit_labels(
        shown.iter().map(|t| t.label.as_str()),
        axis.width() - 2.0,
        width,
    );
    let placed: Vec<_> = shown
        .iter()
        .zip(fitted)
        .filter_map(|(t, l)| {
            let g = painter.layout_no_wrap(l?.to_string(), font.clone(), text);
            let half = g.size().x / 2.0;
            let lx = t.pos.clamp(
                axis.left() + half,
                (axis.right() - half).max(axis.left() + half),
            );
            let r = Rect::from_min_size(Pos2::new(lx - half, axis.top() + 4.0), g.size());
            Some((g, r))
        })
        .collect();
    let rects: Vec<Rect> = placed.iter().map(|(_, r)| *r).collect();
    let keep = keep_apart(&rects, 6.0);
    let mut drawn = Vec::new();
    for ((g, r), k) in placed.into_iter().zip(keep) {
        if k {
            painter.galley(r.min, g, text);
            drawn.push(r);
        }
    }
    drawn
}

/// The label without its unit (`"1500 Hz"` → `"1500"`); `None` if it has none.
fn without_unit(label: &str) -> Option<&str> {
    label
        .rsplit_once(' ')
        .filter(|(_, u)| !u.is_empty() && u.chars().all(char::is_alphabetic))
        .map(|(n, _)| n)
}

/// The texts to draw for `labels` in `room` points: as they are if all fit; else every label
/// without its unit (one form per axis); a label that still does not fit is left out (`None`)
/// — a label is never drawn clipped.
pub fn fit_labels<'a>(
    labels: impl Iterator<Item = &'a str> + Clone,
    room: f32,
    width: impl Fn(&str) -> f32,
) -> Vec<Option<&'a str>> {
    let short = labels.clone().any(|l| width(l) > room);
    labels
        .map(|l| {
            let l = if short {
                without_unit(l).unwrap_or(l)
            } else {
                l
            };
            (width(l) <= room).then_some(l)
        })
        .collect()
}

/// Right-aligned labels at `x` for the ticks in `ys` (clamped into `lo..hi`), left out where
/// they would overlap a neighbour or touch `avoid`; returns the galleys with their rectangles.
fn place_y(
    painter: &egui::Painter,
    labels: &[(f32, &str)],
    x: f32,
    (lo, hi): (f32, f32),
    font: &FontId,
    color: egui::Color32,
    avoid: Option<Rect>,
) -> Vec<(std::sync::Arc<egui::Galley>, Rect)> {
    let placed: Vec<_> = labels
        .iter()
        .map(|(y, l)| {
            let g = painter.layout_no_wrap((*l).to_string(), font.clone(), color);
            let ly = y.clamp(lo, hi.max(lo));
            let r = Rect::from_min_size(Pos2::new(x - g.size().x, ly - g.size().y / 2.0), g.size());
            (g, r)
        })
        .filter(|(_, r)| avoid.is_none_or(|a| !a.expand(2.0).intersects(*r)))
        .collect();
    let rects: Vec<Rect> = placed.iter().map(|(_, r)| *r).collect();
    let keep = keep_apart(&rects, 2.0);
    placed
        .into_iter()
        .zip(keep)
        .filter_map(|(p, k)| k.then_some(p))
        .collect()
}

/// Paint a Y scale in `axis` (the strip left of `plot`): a short tick left of the plot and a
/// right-aligned label for every tick; labels at the ends stay inside the strip, labels too
/// long for the strip are shortened or left out ([`fit_labels`]), overlapping ones left out.
/// Returns the drawn label rectangles.
pub fn paint_y(ui: &egui::Ui, plot: Rect, axis: Rect, ticks: &[Tick]) -> Vec<Rect> {
    let (text, tick, font) = style(ui);
    let painter = ui.painter().with_clip_rect(axis.expand(1.0));
    let room = axis.width() - 8.0;
    let width = |l: &str| {
        painter
            .layout_no_wrap(l.to_string(), font.clone(), text)
            .size()
            .x
    };
    let inside = |y: f32| (plot.top() - 0.5..=plot.bottom() + 0.5).contains(&y);
    let fitted = fit_labels(ticks.iter().map(|t| t.label.as_str()), room, width);
    let mut labels = Vec::new();
    for (t, label) in ticks.iter().zip(fitted) {
        if !inside(t.pos) {
            continue;
        }
        painter.line_segment(
            [
                Pos2::new(plot.left() - 4.0, t.pos),
                Pos2::new(plot.left(), t.pos),
            ],
            tick,
        );
        if let Some(l) = label {
            labels.push((t.pos, l));
        }
    }
    let placed = place_y(
        &painter,
        &labels,
        axis.right() - 6.0,
        (axis.top() + 6.0, axis.bottom() - 6.0),
        &font,
        text,
        None,
    );
    placed
        .into_iter()
        .map(|(g, r)| {
            painter.galley(r.min, g, text);
            r
        })
        .collect()
}

/// Paint the correlation ticks of a CCF overlay (W-7) inside the plot at its right edge, in
/// the overlay's colour: the curve has its own fixed range, apart from the signal's Y scale.
/// Labels touching `avoid` (the Info panel) are left out. Returns the drawn label rectangles.
pub fn paint_overlay_y(
    ui: &egui::Ui,
    plot: Rect,
    ticks: &[Tick],
    color: egui::Color32,
    avoid: Option<Rect>,
) -> Vec<Rect> {
    let painter = ui.painter().with_clip_rect(plot);
    let font = FontId::proportional(FONT);
    let mut labels = Vec::new();
    for t in ticks {
        if !(plot.top() - 0.5..=plot.bottom() + 0.5).contains(&t.pos) {
            continue;
        }
        painter.line_segment(
            [
                Pos2::new(plot.right() - 5.0, t.pos),
                Pos2::new(plot.right(), t.pos),
            ],
            Stroke::new(1.0, color),
        );
        labels.push((t.pos, t.label.as_str()));
    }
    // Labels wider than the plot lose their unit, else are left out: never drawn cut.
    let width = |l: &str| {
        painter
            .layout_no_wrap(l.to_string(), font.clone(), color)
            .size()
            .x
    };
    let fitted = fit_labels(labels.iter().map(|(_, l)| *l), plot.width() - 12.0, width);
    let labels: Vec<(f32, &str)> = labels
        .iter()
        .zip(fitted)
        .filter_map(|((y, _), l)| Some((*y, l?)))
        .collect();
    let placed = place_y(
        &painter,
        &labels,
        plot.right() - 8.0,
        (plot.top() + 7.0, plot.bottom() - 7.0),
        &font,
        color,
        avoid,
    );
    placed
        .into_iter()
        .map(|(g, r)| {
            painter.galley(r.min, g, color);
            r
        })
        .collect()
}

/// Parse a tick label back to its value (tests): `"2.5 s"`, `"1:02.5"`, `"12 ms"`,
/// `"1.5 kHz"`, `"0.25"`, `"2.5e-13"`.
#[cfg(test)]
pub fn parse_label(l: &str) -> f64 {
    if let Some((n, u)) = l.rsplit_once(' ') {
        let k = match u {
            "s" | "Hz" => 1.0,
            "ms" => 1e-3,
            "kHz" => 1e3,
            "MHz" => 1e6,
            "GHz" => 1e9,
            _ => panic!("unit of {l}"),
        };
        return n.parse::<f64>().unwrap() * k;
    }
    if let Some((m, sec)) = l.split_once(':') {
        let neg = m.starts_with('-');
        let v =
            m.trim_start_matches('-').parse::<f64>().unwrap() * 60.0 + sec.parse::<f64>().unwrap();
        return if neg { -v } else { v };
    }
    l.parse().unwrap()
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

    /// Hz axes keep one unit; labels too long for the strip lose their unit (all of them) or
    /// are left out, never clipped.
    #[test]
    fn hz_unit_once_and_labels_fit() {
        let t = y_ticks(YUnit::Hz, 9000.0, 11_000.0, 400.0);
        assert!(t.iter().all(|(_, l)| l.ends_with(" kHz")), "{t:?}");
        let w = |l: &str| 6.0 * l.len() as f32;
        let labels = ["1.0 kHz", "12.25 kHz"];
        assert_eq!(
            fit_labels(labels.iter().copied(), 60.0, w),
            vec![Some("1.0 kHz"), Some("12.25 kHz")]
        );
        assert_eq!(
            fit_labels(labels.iter().copied(), 50.0, w),
            vec![Some("1.0"), Some("12.25")]
        );
        assert_eq!(
            fit_labels(["0.1", "0.100000020000"].iter().copied(), 40.0, w),
            vec![Some("0.1"), None]
        );
        assert_eq!(parse_label("1:02.5"), 62.5);
        assert_eq!(parse_label("12 ms"), 0.012);
    }

    /// Neighbouring labels closer than the gap: the later one is left out; the next one is
    /// compared with the last label drawn.
    #[test]
    fn keep_apart_thins_overlapping_labels() {
        let r = |x: f32| Rect::from_min_size(Pos2::new(x, 0.0), egui::vec2(70.0, 12.0));
        assert_eq!(
            keep_apart(&[r(0.0), r(60.0), r(120.0), r(200.0)], 6.0),
            vec![true, false, true, true]
        );
        assert_eq!(keep_apart(&[r(0.0), r(76.5)], 6.0), vec![true, true]);
        assert!(keep_apart(&[], 6.0).is_empty());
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
