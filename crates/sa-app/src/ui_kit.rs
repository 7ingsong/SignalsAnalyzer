//! Small widgets shared by the SA-style module windows (WaveForm/VMW, PhasePlane, FSK/MFSK
//! dem): classic scroll bars, the semi-transparent `Info` overlay, numeric fields that commit
//! on Enter, compact tool buttons, the `TS` digit read-out of VMW, and the accessors for the
//! global measured values (Br, Sc) that modules copy **only when they open** (spec §3.3).

use eframe::egui::{self, Color32, Rect, Sense, Stroke, Vec2};
use sa_core::SignalParams;

/// SA's default Br when nothing was measured (help item193: "33.33 Hz by default").
pub const DEFAULT_BR: f64 = 33.33;

/// Global Br ("last Measurement of Freq") to copy into a module at open (spec §3.3).
///
/// TODO(global Br/Sc): read the session-wide value once it exists; for now it is the
/// document's `SignalParams` (G-5).
pub fn br_at_open(p: &SignalParams) -> Option<f64> {
    p.baud_rate
        .map(|b| b.value)
        .filter(|v| v.is_finite() && *v > 0.0)
}

/// Global Sc (last carrier measured in the X^N module) to copy into PhasePlane's Carrier.
///
/// TODO(global Br/Sc): see [`br_at_open`].
pub fn sc_at_open(p: &SignalParams) -> Option<f64> {
    p.carrier.map(|c| c.value).filter(|v| v.is_finite())
}

/// Thickness of the scroll bars, points.
pub const BAR: f32 = 14.0;

const TRACK: Color32 = Color32::from_gray(48);
const THUMB: Color32 = Color32::from_gray(120);
const THUMB_HOT: Color32 = Color32::from_gray(160);

/// A classic scroll bar with arrow buttons drawn into `rect` (horizontal when `horizontal`):
/// `pos` is the start of the visible page in `[0, total − page]`. The arrows step by 1/10
/// page, a click on the track pages, the thumb can be dragged. Returns `true` when `pos`
/// changed.
pub fn scroll_bar_at(
    ui: &mut egui::Ui,
    id: impl std::hash::Hash + std::fmt::Debug,
    rect: Rect,
    horizontal: bool,
    pos: &mut f64,
    page: f64,
    total: f64,
) -> bool {
    let id = egui::Id::unique(id);
    let max = (total - page).max(0.0);
    let old = *pos;
    let p = ui.painter_at(rect);
    p.rect_filled(rect, 0.0, TRACK);
    let along = |r: Rect| if horizontal { r.width() } else { r.height() };
    let a = BAR.min(along(rect) / 3.0);
    let (b1, b2, track) = if horizontal {
        (
            Rect::from_min_size(rect.min, Vec2::new(a, rect.height())),
            Rect::from_min_size(
                egui::pos2(rect.right() - a, rect.top()),
                Vec2::new(a, rect.height()),
            ),
            Rect::from_min_max(
                egui::pos2(rect.left() + a, rect.top()),
                egui::pos2(rect.right() - a, rect.bottom()),
            ),
        )
    } else {
        (
            Rect::from_min_size(rect.min, Vec2::new(rect.width(), a)),
            Rect::from_min_size(
                egui::pos2(rect.left(), rect.bottom() - a),
                Vec2::new(rect.width(), a),
            ),
            Rect::from_min_max(
                egui::pos2(rect.left(), rect.top() + a),
                egui::pos2(rect.right(), rect.bottom() - a),
            ),
        )
    };
    let step = (page / 10.0).max(total * 1e-6).max(1e-12);
    for (k, r) in [(0, b1), (1, b2)] {
        let resp = ui.interact(r, id.with(("arrow", k)), Sense::click());
        let c = if resp.hovered() { THUMB_HOT } else { THUMB };
        let cpt = r.center();
        let s = 3.5;
        let tri = match (horizontal, k) {
            (true, 0) => vec![
                cpt + Vec2::new(-s, 0.0),
                cpt + Vec2::new(s, -s),
                cpt + Vec2::new(s, s),
            ],
            (true, _) => vec![
                cpt + Vec2::new(s, 0.0),
                cpt + Vec2::new(-s, -s),
                cpt + Vec2::new(-s, s),
            ],
            (false, 0) => vec![
                cpt + Vec2::new(0.0, -s),
                cpt + Vec2::new(-s, s),
                cpt + Vec2::new(s, s),
            ],
            (false, _) => vec![
                cpt + Vec2::new(0.0, s),
                cpt + Vec2::new(-s, -s),
                cpt + Vec2::new(s, -s),
            ],
        };
        p.add(egui::Shape::convex_polygon(tri, c, Stroke::NONE));
        if resp.clicked() {
            *pos += if k == 0 { -step } else { step };
        }
    }
    let tlen = along(track).max(1.0);
    let frac = if total > 0.0 {
        (page / total).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let th = (frac as f32 * tlen).max(10.0).min(tlen);
    let free = (tlen - th).max(0.0);
    let t0 = if max > 0.0 {
        (*pos / max).clamp(0.0, 1.0) as f32 * free
    } else {
        0.0
    };
    let thumb = if horizontal {
        Rect::from_min_size(
            egui::pos2(track.left() + t0, track.top() + 2.0),
            Vec2::new(th, track.height() - 4.0),
        )
    } else {
        Rect::from_min_size(
            egui::pos2(track.left() + 2.0, track.top() + t0),
            Vec2::new(track.width() - 4.0, th),
        )
    };
    let tr = ui.interact(track, id.with("track"), Sense::click_and_drag());
    let hot = tr.hovered() || tr.dragged();
    p.rect_filled(thumb, 2.0, if hot { THUMB_HOT } else { THUMB });
    let coord = |q: egui::Pos2| if horizontal { q.x } else { q.y };
    if tr.drag_started()
        && let Some(q) = tr.interact_pointer_pos()
    {
        let grab = if thumb.contains(q) {
            coord(q) - coord(thumb.min)
        } else {
            th / 2.0
        };
        ui.data_mut(|d| d.insert_temp(id.with("grab"), grab));
    }
    if tr.dragged()
        && let Some(q) = tr.interact_pointer_pos()
    {
        let grab: f32 = ui.data(|d| d.get_temp(id.with("grab"))).unwrap_or(th / 2.0);
        let start = if horizontal {
            track.left()
        } else {
            track.top()
        };
        let u = if free > 0.0 {
            ((coord(q) - grab - start) / free).clamp(0.0, 1.0)
        } else {
            0.0
        };
        *pos = f64::from(u) * max;
    } else if tr.clicked()
        && let Some(q) = tr.interact_pointer_pos()
        && !thumb.contains(q)
    {
        // A click on the track (not on the thumb) pages.
        *pos += if coord(q) < coord(thumb.min) {
            -page
        } else {
            page
        };
    }
    *pos = pos.clamp(0.0, max);
    *pos != old
}

/// The semi-transparent `Info` block in the upper-right corner of a plot (spec §3.1).
pub fn info_overlay(p: &egui::Painter, rect: Rect, lines: &[String]) {
    if lines.is_empty() {
        return;
    }
    let font = egui::FontId::monospace(12.0);
    let galleys: Vec<_> = lines
        .iter()
        .map(|l| p.layout_no_wrap(l.clone(), font.clone(), Color32::WHITE))
        .collect();
    let w = galleys.iter().map(|g| g.size().x).fold(0.0, f32::max) + 12.0;
    let lh = galleys.first().map_or(14.0, |g| g.size().y);
    let h = lh * galleys.len() as f32 + 8.0;
    let r = Rect::from_min_size(
        egui::pos2(rect.right() - w - 4.0, rect.top() + 4.0),
        Vec2::new(w, h),
    );
    p.rect_filled(r, 2.0, Color32::from_rgba_unmultiplied(40, 40, 40, 150));
    for (k, g) in galleys.into_iter().enumerate() {
        p.galley(
            egui::pos2(r.left() + 6.0, r.top() + 4.0 + k as f32 * lh),
            g,
            Color32::WHITE,
        );
    }
}

/// A compact tool button of a module's lower toolbar.
pub fn tool(ui: &mut egui::Ui, enabled: bool, text: &str, tip: &str) -> egui::Response {
    ui.add_enabled(
        enabled,
        egui::Button::new(egui::RichText::new(text).monospace()).min_size(Vec2::new(26.0, 20.0)),
    )
    .on_hover_text(tip)
    .on_disabled_hover_text(tip)
}

/// Numeric text field that commits when Enter is pressed (and, unless `enter_only`, when it
/// loses focus); a value that does not parse is reverted. Accepts `,` as the decimal mark.
/// Returns `true` when `value` changed.
pub fn num_field(
    ui: &mut egui::Ui,
    id: impl std::hash::Hash + std::fmt::Debug,
    value: &mut f64,
    fmt: impl Fn(f64) -> String,
    width: f32,
    enter_only: bool,
) -> (bool, egui::Response) {
    num_field_with(ui, id, value, fmt, parse_num, width, enter_only, true)
}

/// [`num_field`] with its own parser and an optional frame.
#[allow(clippy::too_many_arguments)]
pub fn num_field_with(
    ui: &mut egui::Ui,
    id: impl std::hash::Hash + std::fmt::Debug,
    value: &mut f64,
    fmt: impl Fn(f64) -> String,
    parse: impl Fn(&str) -> Option<f64>,
    width: f32,
    enter_only: bool,
    frame: bool,
) -> (bool, egui::Response) {
    let id = egui::Id::unique(id);
    let mut text: String = ui
        .data_mut(|d| d.get_temp::<String>(id.with("txt")))
        .unwrap_or_else(|| fmt(*value));
    let mut te = egui::TextEdit::singleline(&mut text)
        .id(id)
        .desired_width(width)
        .font(egui::TextStyle::Monospace);
    if !frame {
        te = te.frame(egui::Frame::NONE);
    }
    let r = ui.add(te);
    let mut changed = false;
    if r.has_focus() {
        ui.data_mut(|d| d.insert_temp(id.with("txt"), text.clone()));
    } else {
        if r.lost_focus()
            && (!enter_only || ui.input(|i| i.key_pressed(egui::Key::Enter)))
            && let Some(v) = parse(&text)
            && v != *value
        {
            *value = v;
            changed = true;
        }
        ui.data_mut(|d| d.remove::<String>(id.with("txt")));
    }
    (changed, r)
}

/// An editable combo in one control (SA's `LPF` box): a text field (Enter or focus loss
/// commits) and a ▼ button that opens `list`, where the caller sets `value` from presets.
/// Returns `true` when `value` changed.
pub fn edit_combo(
    ui: &mut egui::Ui,
    id: impl std::hash::Hash + std::fmt::Debug,
    value: &mut f64,
    fmt: impl Fn(f64) -> String,
    width: f32,
    list: impl FnOnce(&mut egui::Ui, &mut f64),
) -> (bool, egui::Response) {
    let before = *value;
    let stroke = ui.visuals().widgets.inactive.bg_stroke;
    let out = egui::Frame::new()
        .fill(ui.visuals().extreme_bg_color)
        .stroke(stroke)
        .corner_radius(2.0)
        .inner_margin(egui::Margin::symmetric(3, 0))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 0.0;
                let (_, r) = num_field_with(ui, id, value, &fmt, parse_num, width, false, false);
                ui.menu_button(egui::RichText::new("▼").size(10.0), |ui| list(ui, value));
                r
            })
            .inner
        });
    (*value != before, out.inner)
}

/// SA's `TS` field text in VMW's lower row: `S:mmm.uuu.nnn` (`0:125.666.666`).
pub fn ts_field_text(t: f64) -> String {
    let ns = (t.max(0.0) * 1e9).round() as u64;
    format!(
        "{}:{:03}.{:03}.{:03}",
        ns / 1_000_000_000,
        (ns / 1_000_000) % 1000,
        (ns / 1000) % 1000,
        ns % 1000
    )
}

/// Parse [`ts_field_text`] (`S:mmm.uuu.nnn`; a short group counts from the left, "5" =
/// 500) or plain seconds.
pub fn parse_ts(s: &str) -> Option<f64> {
    let s = s.trim();
    let Some((sec, rest)) = s.split_once(':') else {
        return parse_num(s).filter(|v| *v > 0.0);
    };
    let sec: u64 = sec.trim().parse().ok()?;
    let mut ns = sec as f64 * 1e9;
    let mut scale = 1e6;
    for g in rest.split('.') {
        let g = g.trim();
        if g.is_empty() || g.len() > 3 || scale < 1.0 {
            return None;
        }
        let v: u64 = g.parse().ok()?;
        ns += v as f64 * 10f64.powi(3 - g.len() as i32) * scale;
        scale /= 1000.0;
    }
    Some(ns * 1e-9).filter(|v| *v > 0.0)
}

/// Parse a number typed by the user (`,` or `.` as the decimal mark).
pub fn parse_num(s: &str) -> Option<f64> {
    s.trim()
        .replace(',', ".")
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
}

/// `TS` text of VMW: `SS:mmm.uuu.nnn` (seconds, ms, µs, ns), as in SA (`00:010.000.020`).
pub fn ts_text(t: f64) -> String {
    let ns = (t.max(0.0) * 1e9).round() as u64;
    format!(
        "{:02}:{:03}.{:03}.{:03}",
        ns / 1_000_000_000,
        (ns / 1_000_000) % 1000,
        (ns / 1000) % 1000,
        ns % 1000
    )
}

/// Place value (seconds) of character `k` of [`ts_text`], `None` for separators.
pub fn ts_place(text: &str, k: usize) -> Option<f64> {
    let c = text.as_bytes().get(k)?;
    if !c.is_ascii_digit() {
        return None;
    }
    // Digits after position k (separators excluded) give the power of ten in ns.
    let after = text.as_bytes()[k + 1..]
        .iter()
        .filter(|c| c.is_ascii_digit())
        .count();
    let ns = 10f64.powi(after as i32);
    // The two leading digits are seconds: their ns place is 1e9 · 10^(after−9).
    Some(ns * 1e-9)
}

/// The big `TS` read-out of VMW: a left click on a digit adds one unit of its place, a right
/// click subtracts one (help 6.0.5.21). Returns the new line time when clicked.
pub fn ts_digits(ui: &mut egui::Ui, t: f64, size: f32) -> Option<f64> {
    let text = ts_text(t);
    let mut out = None;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 0.0;
        for (k, ch) in text.chars().enumerate() {
            let rt = egui::RichText::new(ch.to_string())
                .monospace()
                .size(size)
                .color(ui.visuals().strong_text_color());
            match ts_place(&text, k) {
                Some(place) => {
                    let r = ui
                        .add(egui::Label::new(rt).sense(Sense::click()))
                        .on_hover_text("Left click: +1 in this digit, right click: −1");
                    if r.clicked() {
                        out = Some(t + place);
                    } else if r.secondary_clicked() {
                        out = Some((t - place).max(1e-9));
                    }
                }
                None => {
                    ui.label(rt);
                }
            }
        }
    });
    out
}

/// A headless egui context driven by synthetic input, for the window tests.
#[cfg(test)]
pub mod harness {
    use eframe::egui::{self, Event, Modifiers, PointerButton, Pos2, RawInput, Rect, pos2, vec2};

    /// Headless context.
    pub struct Harness {
        pub ctx: egui::Context,
        time: f64,
    }

    impl Harness {
        pub fn new() -> Harness {
            Harness {
                ctx: egui::Context::default(),
                time: 0.0,
            }
        }

        /// One frame with `events`; `f` draws the UI.
        pub fn frame(&mut self, events: Vec<Event>, f: &mut dyn FnMut(&mut egui::Ui)) {
            self.time += 0.05;
            let input = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1600.0, 1000.0))),
                time: Some(self.time),
                events,
                ..Default::default()
            };
            let out = self.ctx.run_ui(input, |ui| f(ui));
            out.drop_without_applying_deltas();
        }

        /// Click `button` at `pos` (move, press, release: three frames).
        pub fn click(
            &mut self,
            pos: Pos2,
            button: PointerButton,
            f: &mut dyn FnMut(&mut egui::Ui),
        ) {
            self.frame(vec![Event::PointerMoved(pos)], f);
            for pressed in [true, false] {
                self.frame(
                    vec![Event::PointerButton {
                        pos,
                        button,
                        pressed,
                        modifiers: Modifiers::NONE,
                    }],
                    f,
                );
            }
        }

        /// Type `text`.
        pub fn type_text(&mut self, text: &str, f: &mut dyn FnMut(&mut egui::Ui)) {
            self.frame(vec![Event::Text(text.into())], f);
        }

        /// Press and release a key.
        pub fn key(&mut self, key: egui::Key, f: &mut dyn FnMut(&mut egui::Ui)) {
            for pressed in [true, false] {
                self.frame(
                    vec![Event::Key {
                        key,
                        physical_key: None,
                        pressed,
                        repeat: false,
                        modifiers: Modifiers::NONE,
                    }],
                    f,
                );
            }
        }

        /// A point with no widget (to take the focus away).
        pub fn nowhere() -> Pos2 {
            pos2(1590.0, 990.0)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::harness::Harness;
    use super::*;
    use eframe::egui::PointerButton;

    /// Enter commits; a focus loss commits only without `enter_only` (FSK BR: Enter only).
    #[test]
    fn num_field_commits_on_enter_and_focus_loss() {
        for (enter_only, by_enter, want) in [
            (true, true, 42.0),
            (true, false, 0.0),
            (false, false, 42.0),
            (false, true, 42.0),
        ] {
            let mut h = Harness::new();
            let mut v = 0.0;
            let rect = std::cell::Cell::new(Rect::NOTHING);
            let mut changed = false;
            let mut f = |ui: &mut egui::Ui| {
                let fmt = |x: f64| {
                    if x == 0.0 {
                        String::new()
                    } else {
                        x.to_string()
                    }
                };
                let (c, r) = num_field(ui, "nf", &mut v, fmt, 80.0, enter_only);
                changed |= c;
                rect.set(r.rect);
            };
            h.frame(Vec::new(), &mut f);
            let at = rect.get().center();
            h.click(at, PointerButton::Primary, &mut f);
            h.type_text("42", &mut f);
            if by_enter {
                h.key(egui::Key::Enter, &mut f);
            } else {
                h.click(Harness::nowhere(), PointerButton::Primary, &mut f);
            }
            h.frame(Vec::new(), &mut f);
            drop(f);
            assert_eq!(v, want, "enter_only {enter_only}, by Enter {by_enter}");
            assert_eq!(changed, want != 0.0);
        }
    }

    /// A click on the thumb does not page; a click on the track does.
    #[test]
    fn thumb_click_does_not_page() {
        let mut h = Harness::new();
        let mut pos = 0.0;
        let rect = Rect::from_min_size(egui::pos2(100.0, 100.0), egui::vec2(400.0, BAR));
        let mut f = |ui: &mut egui::Ui| {
            scroll_bar_at(ui, "sb", rect, true, &mut pos, 10.0, 100.0);
        };
        h.frame(Vec::new(), &mut f);
        // Thumb at the left end of the track (pos 0): 10 % of 372 px.
        h.click(
            egui::pos2(100.0 + BAR + 5.0, 107.0),
            PointerButton::Primary,
            &mut f,
        );
        h.frame(Vec::new(), &mut f);
        drop(f);
        assert_eq!(pos, 0.0, "thumb click");
        let mut f = |ui: &mut egui::Ui| {
            scroll_bar_at(ui, "sb", rect, true, &mut pos, 10.0, 100.0);
        };
        h.click(egui::pos2(400.0, 107.0), PointerButton::Primary, &mut f);
        drop(f);
        assert_eq!(pos, 10.0, "track click pages");
    }

    #[test]
    fn ts_field_format() {
        assert_eq!(ts_field_text(0.125_666_666), "0:125.666.666");
        assert!((parse_ts("0:125.666.666").unwrap() - 0.125_666_666).abs() < 1e-15);
        assert!((parse_ts("1:5").unwrap() - 1.5).abs() < 1e-12);
        assert_eq!(parse_ts("0.25"), Some(0.25));
        assert_eq!(parse_ts("0:1234"), None);
        assert_eq!(parse_ts("0:000.000.000"), None);
    }

    #[test]
    fn ts_text_and_places() {
        let t = 0.010_000_020;
        let s = ts_text(t);
        assert_eq!(s, "00:010.000.020");
        // Last digit = 1 ns, the "1" of 010 = 1e-2 s, the second seconds digit = 1 s.
        assert_eq!(ts_place(&s, s.len() - 1), Some(1e-9));
        assert!((ts_place(&s, 4).unwrap() - 1e-2).abs() < 1e-15);
        assert!((ts_place(&s, 1).unwrap() - 1.0).abs() < 1e-12);
        assert_eq!(ts_place(&s, 2), None);
        assert_eq!(ts_text(0.125_666_666), "00:125.666.666");
    }

    #[test]
    fn numbers_accept_a_comma() {
        assert_eq!(parse_num(" 1199,90139 "), Some(1199.90139));
        assert_eq!(parse_num("x"), None);
        let mut p = SignalParams::default();
        assert_eq!(br_at_open(&p), None);
        p.set_baud_rate(Some(1200.0), sa_core::ParamSource::Measured);
        assert_eq!(br_at_open(&p), Some(1200.0));
    }
}
