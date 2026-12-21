//! Numeric controls (U-39, GitHub #47): the one drag value of the program, [`NumDrag`], and the
//! per-digit arithmetic it shares with [`super::num_field`].
//!
//! [`NumDrag`] wraps egui's `DragValue` (same look, text editing, formatting, AccessKit spin
//! button) with the same builder (`range`, `speed`, `min/max/fixed_decimals`, `prefix`,
//! `suffix`, `custom_formatter`) and adds:
//!
//! - **Options ▸ Drag to change values** ([`set_drag_values`] / [`drag_values`], on by
//!   default): off, a pointer drag never changes the value; a click still opens the text edit.
//! - **Per-digit adjustment**: the wheel over a digit raises (up) or lowers (down) the value by
//!   that digit's place, with carry and borrow (1499.9 → 1599.9 on the hundreds; 9.99 → 10.00
//!   on the hundredths), clamped to the range. While the field is being edited (it has the
//!   keyboard focus) the *active digit* is the one left of the caret: Up / Down step it,
//!   Left / Right move to the previous / next digit. The digit under the pointer (or the
//!   active one while editing) is underlined. The wheel over a field never scrolls the panel.
//!
//! A digit's place is found by parsing the number's text with that digit changed by one, so it
//! is right for any positional decimal text (separators, negative values, any number of
//! decimals; the prefix and suffix are not part of it) and needs nothing from the call sites.
//! A text without digits (`auto`) steps by the control's speed. [`super::num_field`] uses the
//! same arithmetic with its own parser.

use eframe::egui::{
    self, Color32, CursorIcon, Event, Key, Modifiers, MouseWheelUnit, Rect, Stroke,
    emath::Numeric,
    text::{CCursor, CCursorRange},
    text_edit::TextEditState,
};
use std::cell::{Cell, RefCell};
use std::ops::RangeInclusive;
use std::rc::Rc;

fn drag_values_id() -> egui::Id {
    egui::Id::unique("sa_drag_values")
}

/// Options ▸ Drag to change values (U-39): the app sets it from the settings; every
/// [`NumDrag`] reads it each frame through [`drag_values`].
pub fn set_drag_values(ctx: &egui::Context, on: bool) {
    ctx.data_mut(|d| d.insert_temp(drag_values_id(), on));
}

/// Whether a pointer drag changes a numeric control (on unless switched off).
pub fn drag_values(ctx: &egui::Context) -> bool {
    ctx.data(|d| d.get_temp(drag_values_id())).unwrap_or(true)
}

/// Wheel travel of one digit step for a trackpad (points; a mouse wheel gives one step per
/// line).
const WHEEL_POINTS_PER_STEP: f32 = 40.0;

/// egui's default number parser (whitespace ignored, `−` read as `-`), so that what the
/// default formatter writes parses back.
pub fn default_parse(text: &str) -> Option<f64> {
    let t: String = text
        .chars()
        .filter(|c| !c.is_whitespace())
        .map(|c| if c == '−' { '-' } else { c })
        .collect();
    t.parse().ok()
}

/// Char indices of the decimal digits of `text`.
pub fn digit_indices(text: &str) -> Vec<usize> {
    text.chars()
        .enumerate()
        .filter(|(_, c)| c.is_ascii_digit())
        .map(|(i, _)| i)
        .collect()
}

/// Value of one unit of the digit at char `k` of `text` (its place, e.g. 100 for the hundreds
/// digit of `1499.9`), found by parsing `text` with that digit changed by one. A step within
/// 1e-6 of a power of ten is that power exactly. `None` for a non-digit or a text that does
/// not parse (or whose digit does not change the parsed value).
pub fn digit_step(text: &str, k: usize, parse: &dyn Fn(&str) -> Option<f64>) -> Option<f64> {
    let chars: Vec<char> = text.chars().collect();
    let d = chars.get(k)?.to_digit(10)?;
    let base = parse(text)?;
    let nd = if d < 9 { d + 1 } else { d - 1 };
    let mut m = chars;
    m[k] = char::from_digit(nd, 10)?;
    let other = parse(&m.into_iter().collect::<String>())?;
    let step = (other - base).abs();
    if !step.is_finite() || step <= 0.0 {
        return None;
    }
    let pw = 10f64.powf(step.log10().round());
    Some(if (step / pw - 1.0).abs() < 1e-6 {
        pw
    } else {
        step
    })
}

/// Digits after the decimal mark (`.` or `,`) of `text`'s number (0 without one).
pub fn text_decimals(text: &str) -> usize {
    let Some(p) = text.rfind(['.', ',']) else {
        return 0;
    };
    text[p + 1..]
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .count()
}

/// `value` moved by `n` steps of `step` (negative `n` lowers it), clamped to `range`. Carry and
/// borrow come from the addition. A value with no more than `decimals` (and the step's)
/// decimal places is rounded to them, so no binary noise is added (0.1 + 0.2 = 0.3); a value
/// with finer digits (a high-precision value shown rounded) keeps them.
pub fn step_value(
    value: f64,
    step: f64,
    n: i64,
    decimals: usize,
    range: &RangeInclusive<f64>,
) -> f64 {
    let step_dec = if step < 1.0 {
        (-step.log10()).ceil().max(0.0) as usize
    } else {
        0
    };
    let d = decimals.max(step_dec).min(15);
    let mut v = value + n as f64 * step;
    if egui::emath::round_to_decimals(value, d) == value {
        v = egui::emath::round_to_decimals(v, d);
    }
    let (lo, hi) = (*range.start(), *range.end());
    if lo <= hi {
        v = v.clamp(lo, hi);
    }
    if v == 0.0 {
        // No "-0".
        v = 0.0;
    }
    v
}

/// The active digit for a caret before char `caret`: the last digit before the caret, or the
/// first digit when none is before it. `None` for a text without digits.
pub fn digit_at_caret(text: &str, caret: usize) -> Option<usize> {
    let ds = digit_indices(text);
    ds.iter()
        .rev()
        .find(|&&i| i < caret)
        .or(ds.first())
        .copied()
}

/// The digit next to the digit at `k`: `dir` < 0 the previous (left), > 0 the next (right);
/// `k` itself at the end of the digits.
pub fn neighbour_digit(text: &str, k: usize, dir: i32) -> usize {
    let ds = digit_indices(text);
    let Some(j) = ds.iter().position(|&i| i == k) else {
        return k;
    };
    let j = if dir < 0 {
        j.saturating_sub(1)
    } else {
        (j + 1).min(ds.len() - 1)
    };
    ds[j]
}

/// The digit of `text` whose place is closest to `step` (keeps the active digit on its place
/// when a step changes the text's length: 9.99 → 10.00).
pub fn digit_with_step(
    text: &str,
    step: f64,
    parse: &dyn Fn(&str) -> Option<f64>,
) -> Option<usize> {
    digit_indices(text)
        .into_iter()
        .filter_map(|k| digit_step(text, k, parse).map(|s| (k, (s / step).ln().abs())))
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(k, _)| k)
}

/// The digit under `x` among glyph spans `(char index, left, right)`: the one containing `x`,
/// otherwise the nearest.
pub fn nearest_digit(spans: &[(usize, f32, f32)], x: f32) -> Option<usize> {
    spans
        .iter()
        .min_by(|a, b| {
            let d = |s: &(usize, f32, f32)| {
                if x < s.1 {
                    s.1 - x
                } else if x > s.2 {
                    x - s.2
                } else {
                    0.0
                }
            };
            d(a).total_cmp(&d(b))
        })
        .map(|s| s.0)
}

/// Whole wheel steps over the control `id` this frame (up positive), from the raw wheel events
/// without Ctrl / Cmd (zoom); a trackpad's travel accumulates. Clears the frame's scroll so the
/// panel under the control does not scroll.
pub(crate) fn take_wheel_steps(ui: &egui::Ui, id: egui::Id) -> i64 {
    let acc_id = id.with("nd_wheel");
    let mut acc: f32 = ui.data_mut(|d| d.get_temp(acc_id)).unwrap_or(0.0);
    ui.input_mut(|i| {
        for e in &i.events {
            if let Event::MouseWheel {
                unit,
                delta,
                modifiers,
                ..
            } = e
            {
                if modifiers.ctrl || modifiers.command {
                    continue;
                }
                let d = if delta.y != 0.0 { delta.y } else { delta.x };
                acc += match unit {
                    MouseWheelUnit::Line => d,
                    MouseWheelUnit::Page => d * 3.0,
                    MouseWheelUnit::Point => d / WHEEL_POINTS_PER_STEP,
                };
            }
        }
        if !i.modifiers.ctrl && !i.modifiers.command {
            i.smooth_scroll_delta = egui::Vec2::ZERO;
        }
    });
    let steps = acc.trunc();
    ui.data_mut(|d| d.insert_temp(acc_id, acc - steps));
    steps as i64
}

/// Consume presses of `key` with no modifier at all (Shift+arrow keeps selecting text).
pub(crate) fn consume_plain(i: &mut egui::InputState, key: Key) -> usize {
    let mut n = 0;
    i.events.retain(|e| {
        let hit = matches!(e, Event::Key { key: k, pressed: true, modifiers, .. }
            if *k == key && *modifiers == Modifiers::NONE);
        n += hit as usize;
        !hit
    });
    n
}

/// Screen spans `(char index in the number, left, right)` of the digits of `text` drawn in
/// `rect` with `font`, aligned as egui aligns a button's or text edit's content in the current
/// layout (inside the button padding); the number starts at char `skip` (after a prefix).
/// Also returns the underline's y.
pub(crate) fn digit_spans(
    ui: &egui::Ui,
    rect: Rect,
    text: &str,
    skip: usize,
    font: egui::FontId,
    margin: egui::Vec2,
    align: egui::Align,
) -> (Vec<(usize, f32, f32)>, f32) {
    let galley = ui
        .painter()
        .layout_no_wrap(text.to_owned(), font, Color32::WHITE);
    let inner = rect.shrink2(margin);
    let w = galley.size().x;
    let x0 = match align {
        egui::Align::Min => inner.left(),
        egui::Align::Center => inner.center().x - w / 2.0,
        egui::Align::Max => inner.right() - w,
    };
    let y = (inner.center().y + galley.size().y / 2.0).min(rect.bottom() - 1.0);
    let spans = text
        .chars()
        .enumerate()
        .skip(skip)
        .filter(|(_, c)| c.is_ascii_digit())
        .map(|(i, _)| {
            let l = galley.pos_from_cursor(CCursor::new(i)).min.x;
            let r = galley.pos_from_cursor(CCursor::new(i + 1)).min.x;
            (i - skip, x0 + l, x0 + r)
        })
        .collect();
    (spans, y)
}

/// Underline the digit `k` of `spans`.
pub(crate) fn underline(ui: &egui::Ui, spans: &[(usize, f32, f32)], y: f32, k: usize) {
    if let Some(s) = spans.iter().find(|s| s.0 == k) {
        let c = ui.visuals().strong_text_color();
        ui.painter().line_segment(
            [egui::pos2(s.1, y), egui::pos2(s.2, y)],
            Stroke::new(1.5, c),
        );
    }
}

/// Put the caret of text edit `id` before char `c`.
pub(crate) fn set_caret(ctx: &egui::Context, id: egui::Id, c: usize) {
    let mut st = TextEditState::load(ctx, id).unwrap_or_default();
    st.cursor
        .set_char_range(Some(CCursorRange::one(CCursor::new(c))));
    st.store(ctx, id);
}

/// The caret (char index) of text edit `id`, `None` without a stored state.
pub(crate) fn caret(ctx: &egui::Context, id: egui::Id) -> Option<usize> {
    TextEditState::load(ctx, id)
        .and_then(|s| s.cursor.char_range())
        .map(|r| r.primary.index.0)
}

/// Whether this frame's input types into the focused text (text, paste, cut, IME, Backspace /
/// Delete).
pub(crate) fn typing(ui: &egui::Ui) -> bool {
    ui.input(|i| {
        i.events.iter().any(|e| {
            matches!(
                e,
                Event::Text(_) | Event::Paste(_) | Event::Cut | Event::Ime(_)
            ) || matches!(
                e,
                Event::Key {
                    key: Key::Backspace | Key::Delete,
                    pressed: true,
                    ..
                }
            )
        })
    })
}

type Formatter<'a> = Rc<dyn 'a + Fn(f64, RangeInclusive<usize>) -> String>;

/// The numeric control of the program (U-39): egui's `DragValue` with the global no-drag
/// option and per-digit adjustment (see the module doc). Same builder as `DragValue`; use it
/// with `ui.add(...)`; `changed()` reports every change (drag, typing, wheel, arrows).
#[must_use = "add it with `ui.add(...)`"]
pub struct NumDrag<'a> {
    get_set: Box<dyn 'a + FnMut(Option<f64>) -> f64>,
    speed: f64,
    range: RangeInclusive<f64>,
    min_decimals: usize,
    max_decimals: Option<usize>,
    prefix: String,
    suffix: String,
    formatter: Option<Formatter<'a>>,
}

impl<'a> NumDrag<'a> {
    /// A control of `value`. Integers get a step of one, a speed of a quarter per point and
    /// their full range, as with `DragValue::new`.
    pub fn new<Num: Numeric>(value: &'a mut Num) -> Self {
        let s = NumDrag {
            get_set: Box::new(move |v: Option<f64>| {
                if let Some(v) = v {
                    *value = Num::from_f64(v);
                }
                value.to_f64()
            }),
            speed: 1.0,
            range: f64::NEG_INFINITY..=f64::INFINITY,
            min_decimals: 0,
            max_decimals: None,
            prefix: String::new(),
            suffix: String::new(),
            formatter: None,
        };
        if Num::INTEGRAL {
            s.max_decimals(0).range(Num::MIN..=Num::MAX).speed(0.25)
        } else {
            s
        }
    }

    /// Value change per point of drag.
    pub fn speed(mut self, speed: impl Into<f64>) -> Self {
        self.speed = speed.into();
        self
    }

    /// The allowed range (drag, typing, wheel and arrows clamp to it).
    pub fn range<Num: Numeric>(mut self, range: RangeInclusive<Num>) -> Self {
        self.range = range.start().to_f64()..=range.end().to_f64();
        self
    }

    /// Text before the number.
    pub fn prefix(mut self, prefix: impl Into<String>) -> Self {
        self.prefix = prefix.into();
        self
    }

    /// Text after the number (a unit).
    pub fn suffix(mut self, suffix: impl Into<String>) -> Self {
        self.suffix = suffix.into();
        self
    }

    /// At least this many decimals.
    pub fn min_decimals(mut self, n: usize) -> Self {
        self.min_decimals = n;
        self
    }

    /// At most this many decimals.
    pub fn max_decimals(mut self, n: usize) -> Self {
        self.max_decimals = Some(n);
        self
    }

    /// Exactly this many decimals.
    pub fn fixed_decimals(self, n: usize) -> Self {
        self.min_decimals(n).max_decimals(n)
    }

    /// Own text of a value (`decimals`: the range egui would use).
    pub fn custom_formatter(
        mut self,
        f: impl 'a + Fn(f64, RangeInclusive<usize>) -> String,
    ) -> Self {
        self.formatter = Some(Rc::new(f));
        self
    }
}

impl egui::Widget for NumDrag<'_> {
    fn ui(self, ui: &mut egui::Ui) -> egui::Response {
        let NumDrag {
            get_set,
            speed,
            range,
            min_decimals,
            max_decimals,
            prefix,
            suffix,
            formatter,
        } = self;
        let gs = RefCell::new(get_set);
        let get = || (gs.borrow_mut())(None);
        let set = |v: f64| {
            (gs.borrow_mut())(Some(v));
        };
        // The DragValue (button and text edit) takes this id.
        let id = ui.next_auto_id();
        let ctx = ui.ctx().clone();
        let enabled = ui.is_enabled();
        let editing = enabled && ui.memory(|m| m.has_focus(id));
        let allow_drag = drag_values(&ctx);
        let dragging = ctx.is_being_dragged(id);
        let start = get();

        // The text the DragValue shows (its decimals rule).
        let aim_rad = ui.input(|i| i.aim_radius() as f64);
        let auto = (aim_rad / speed.abs()).log10().ceil().clamp(0.0, 15.0) as usize;
        let max_dec = max_decimals.unwrap_or(auto + 2).max(min_decimals);
        let auto = auto.clamp(min_decimals, max_dec);
        let number_formatter = ui.style().number_formatter.clone();
        let fmt = |v: f64| match &formatter {
            Some(f) => f(v, auto..=max_dec),
            None => number_formatter.format(v, auto..=max_dec),
        };
        let parse = default_parse;
        let clamp = |v: f64| {
            let (lo, hi) = (*range.start(), *range.end());
            if lo <= hi { v.clamp(lo, hi) } else { v }
        };
        // One step of the digit at `k` of `text` (`n` steps), or of the speed without digits.
        let step_digit = |text: &str, k: Option<usize>, n: i64| -> Option<(f64, f64)> {
            let value = get();
            match k {
                Some(k) => {
                    let step = digit_step(text, k, &parse)?;
                    Some((
                        step_value(value, step, n, text_decimals(text), &range),
                        step,
                    ))
                }
                None => Some((clamp(value + n as f64 * speed), speed)),
            }
        };

        // Editing: Up / Down step the digit left of the caret, Left / Right move it. After
        // typing (the edit text may differ from the formatted value; egui commits every
        // keystroke) Up / Down step the digit at the caret's index in the formatted text and
        // Left / Right move the caret as usual, until a step reformats the text.
        let dirty_id = id.with("nd_typed");
        if !editing {
            ui.data_mut(|d| d.remove::<bool>(dirty_id));
        }
        let font = ui.style().drag_value_text_style.resolve(ui.style());
        let margin = ui.spacing().button_padding;
        let align = ui.layout().horizontal_align();
        if editing {
            if typing(ui) {
                ui.data_mut(|d| d.insert_temp(dirty_id, true));
            }
            let dirty = ui.data(|d| d.get_temp::<bool>(dirty_id)).unwrap_or(false);
            let (up, down) = ui.input_mut(|i| {
                (
                    consume_plain(i, Key::ArrowUp),
                    consume_plain(i, Key::ArrowDown),
                )
            });
            let (left, right) = if dirty {
                (0, 0)
            } else {
                ui.input_mut(|i| {
                    (
                        consume_plain(i, Key::ArrowLeft),
                        consume_plain(i, Key::ArrowRight),
                    )
                })
            };
            let text = fmt(get());
            let len = text.chars().count();
            let c = caret(&ctx, id).unwrap_or(len).min(len);
            let mut active = digit_at_caret(&text, c);
            let mut caret_to = None;
            if left + right > 0
                && let Some(mut k) = active
            {
                for _ in 0..left {
                    k = neighbour_digit(&text, k, -1);
                }
                for _ in 0..right {
                    k = neighbour_digit(&text, k, 1);
                }
                active = Some(k);
                caret_to = Some(k + 1);
            }
            let n = up as i64 - down as i64;
            if n != 0
                && let Some((v, step)) = step_digit(&text, active, n)
            {
                if v != get() {
                    set(v);
                }
                let nt = fmt(get());
                caret_to = digit_with_step(&nt, step, &parse).map(|k| k + 1);
                ui.data_mut(|d| d.remove::<bool>(dirty_id));
            }
            if let Some(c) = caret_to {
                set_caret(&ctx, id, c);
            }
        }

        // Options ▸ Drag to change values off: a drag writes nothing.
        let block = Cell::new(!allow_drag && !editing && dragging);
        let mut dv = egui::DragValue::from_get_set(|v| {
            let v = if block.get() { None } else { v };
            (gs.borrow_mut())(v)
        })
        .speed(speed)
        .range(range.clone())
        .min_decimals(min_decimals)
        .max_decimals_opt(max_decimals);
        if !prefix.is_empty() {
            dv = dv.prefix(prefix.clone());
        }
        if !suffix.is_empty() {
            dv = dv.suffix(suffix.clone());
        }
        if let Some(f) = &formatter {
            let f = f.clone();
            dv = dv.custom_formatter(move |v, r| f(v, r));
        }
        let mut r = egui::Widget::ui(dv, ui);
        let editing = enabled && ui.memory(|m| m.has_focus(id));

        if enabled && r.hovered() && !(allow_drag && r.dragged()) {
            let text_of = |v: f64| {
                if editing {
                    (fmt(v), 0)
                } else {
                    (
                        format!("{prefix}{}{suffix}", fmt(v)),
                        prefix.chars().count(),
                    )
                }
            };
            let (full, skip) = text_of(get());
            let (spans, _) = digit_spans(ui, r.rect, &full, skip, font.clone(), margin, align);
            let px = ui.input(|i| i.pointer.hover_pos()).map(|p| p.x);
            let hovered = px.and_then(|x| nearest_digit(&spans, x));
            let steps = take_wheel_steps(ui, id);
            if steps != 0 {
                let num = fmt(get());
                if let Some((v, step)) = step_digit(&num, hovered, steps) {
                    if v != get() {
                        set(v);
                    }
                    ui.ctx().request_repaint();
                    if editing {
                        let nt = fmt(get());
                        if let Some(k) = digit_with_step(&nt, step, &parse) {
                            set_caret(&ctx, id, k + 1);
                        }
                        ui.data_mut(|d| d.remove::<bool>(dirty_id));
                    }
                }
            }
            if !editing {
                let (full, skip) = text_of(get());
                let (spans, y) = digit_spans(ui, r.rect, &full, skip, font.clone(), margin, align);
                let px = ui.input(|i| i.pointer.hover_pos()).map(|p| p.x);
                if let Some(k) = px.and_then(|x| nearest_digit(&spans, x)) {
                    underline(ui, &spans, y, k);
                }
                if !allow_drag {
                    ui.ctx().set_cursor_icon(CursorIcon::Text);
                }
            }
        }
        if editing && !ui.data(|d| d.get_temp::<bool>(dirty_id)).unwrap_or(false) {
            let text = fmt(get());
            let c = caret(&ctx, id).unwrap_or(text.chars().count());
            if let Some(k) = digit_at_caret(&text, c) {
                let (spans, y) = digit_spans(ui, r.rect, &text, 0, font, margin, align);
                underline(ui, &spans, y, k);
            }
        }
        if get() != start {
            r.mark_changed();
        }
        r
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eframe::egui::{MouseWheelSource, PointerButton, Pos2, TouchPhase, pos2, vec2};

    fn approx(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-9 * b.abs().max(1.0)
    }

    // ---- digit arithmetic ----

    #[test]
    fn digit_places_by_parsing() {
        let p = &default_parse;
        // 1499.9: thousands, hundreds, tens, units, tenths.
        let want = [(0, 1000.0), (1, 100.0), (2, 10.0), (3, 1.0), (5, 0.1)];
        for (k, s) in want {
            assert_eq!(digit_step("1499.9", k, p), Some(s), "digit {k}");
        }
        assert_eq!(digit_step("1499.9", 4, p), None, "the decimal point");
        assert_eq!(digit_step("9.99", 3, p), Some(0.01));
        // A 9 is probed downwards.
        assert_eq!(digit_step("19", 1, p), Some(1.0));
        // Negative values: the place is positive.
        assert_eq!(digit_step("-12.5", 1, p), Some(10.0));
        assert_eq!(digit_step("−12.5", 2, p), Some(1.0));
        // Separators and egui's minus.
        assert_eq!(digit_step("1 234", 2, p), Some(100.0));
        // Integers.
        assert_eq!(digit_step("65536", 0, p), Some(10000.0));
        // Not a number / no digit.
        assert_eq!(digit_step("auto", 0, p), None);
        assert_eq!(digit_step("", 0, p), None);
        assert_eq!(digit_step("12", 5, p), None);
        // A custom parser: the place follows it (a field shown in kHz of a value in Hz).
        let khz = |s: &str| default_parse(s).map(|v| v * 1000.0);
        assert_eq!(digit_step("1.25", 3, &khz), Some(10.0));
        // A digit too small for f64 at this magnitude gives nothing.
        assert_eq!(digit_step("18446744073709551615", 19, p), None);
    }

    #[test]
    fn carry_borrow_clamp_and_rounding() {
        let all = f64::NEG_INFINITY..=f64::INFINITY;
        // Carry and borrow come from the addition.
        assert_eq!(step_value(1499.9, 100.0, 1, 1, &all), 1599.9);
        assert_eq!(step_value(9.99, 0.01, 1, 2, &all), 10.0);
        assert_eq!(step_value(10.0, 0.01, -1, 2, &all), 9.99);
        assert_eq!(step_value(1999.0, 1.0, 1, 0, &all), 2000.0);
        assert_eq!(step_value(1000.0, 1.0, -1, 0, &all), 999.0);
        // No binary noise on clean values.
        assert_eq!(step_value(0.2, 0.1, 1, 1, &all), 0.3);
        assert_eq!(step_value(1.25, 0.1, 1, 2, &all), 1.35);
        // Several steps at once.
        assert_eq!(step_value(5.0, 1.0, -3, 0, &all), 2.0);
        // Negative values: up raises the value, crossing zero; no "-0".
        assert_eq!(step_value(-12.5, 10.0, 1, 1, &all), -2.5);
        assert_eq!(step_value(-0.5, 1.0, 1, 1, &all), 0.5);
        let z = step_value(-1.0, 1.0, 1, 0, &all);
        assert!(z == 0.0 && z.is_sign_positive());
        // Clamped to the range.
        assert_eq!(step_value(95.0, 10.0, 1, 0, &(0.0..=100.0)), 100.0);
        assert_eq!(step_value(5.0, 10.0, -1, 0, &(1.0..=100.0)), 1.0);
        assert_eq!(step_value(-5.0, 10.0, -1, 0, &(-10.0..=10.0)), -10.0);
        // A high-precision value shown rounded keeps its finer digits.
        assert!(approx(
            step_value(1.234_567_89, 0.01, 1, 2, &all),
            1.244_567_89
        ));
    }

    #[test]
    fn active_digit_and_neighbours() {
        let t = "1499.9";
        // Caret at the end: the last digit; after "14": the hundreds; at 0: the first digit.
        assert_eq!(digit_at_caret(t, 6), Some(5));
        assert_eq!(digit_at_caret(t, 2), Some(1));
        assert_eq!(digit_at_caret(t, 0), Some(0));
        // Right after the point: the units (the point is skipped).
        assert_eq!(digit_at_caret(t, 5), Some(3));
        assert_eq!(digit_at_caret("auto", 2), None);
        // Left / Right skip the point and stop at the ends.
        assert_eq!(neighbour_digit(t, 5, -1), 3);
        assert_eq!(neighbour_digit(t, 3, 1), 5);
        assert_eq!(neighbour_digit(t, 0, -1), 0);
        assert_eq!(neighbour_digit(t, 5, 1), 5);
        // A negative value: the sign is not a digit.
        assert_eq!(digit_at_caret("-3.5", 1), Some(1));
        assert_eq!(neighbour_digit("-3.5", 1, -1), 1);
        // The same place after the text changed length.
        let p = &default_parse;
        assert_eq!(digit_with_step("10.00", 0.01, p), Some(4));
        assert_eq!(digit_with_step("10.00", 1.0, p), Some(1));
        // Tens gone (10 → 9): the nearest place, the units.
        assert_eq!(digit_with_step("9.99", 10.0, p), Some(0));
        assert_eq!(text_decimals("1499.9"), 1);
        assert_eq!(text_decimals("12"), 0);
        assert_eq!(text_decimals("0,125"), 3);
        assert_eq!(digit_indices("-1 2.3 Hz"), vec![1, 3, 5]);
    }

    #[test]
    fn digit_under_the_pointer() {
        let spans = [(0, 10.0, 17.0), (1, 17.0, 24.0), (3, 28.0, 35.0)];
        assert_eq!(nearest_digit(&spans, 12.0), Some(0));
        assert_eq!(nearest_digit(&spans, 20.0), Some(1));
        // Over the point: the nearer digit.
        assert_eq!(nearest_digit(&spans, 25.0), Some(1));
        assert_eq!(nearest_digit(&spans, 27.5), Some(3));
        // Outside (padding, suffix): the nearest end.
        assert_eq!(nearest_digit(&spans, 0.0), Some(0));
        assert_eq!(nearest_digit(&spans, 90.0), Some(3));
        assert_eq!(nearest_digit(&[], 5.0), None);
    }

    // ---- the widget with real egui events ----

    struct H {
        ctx: egui::Context,
        time: f64,
        shapes: Vec<egui::Shape>,
        cursor: CursorIcon,
    }

    fn flatten(s: &egui::Shape, out: &mut Vec<egui::Shape>) {
        match s {
            egui::Shape::Vec(v) => v.iter().for_each(|s| flatten(s, out)),
            s => out.push(s.clone()),
        }
    }

    impl H {
        fn new() -> H {
            H {
                ctx: egui::Context::default(),
                time: 0.0,
                shapes: Vec::new(),
                cursor: CursorIcon::Default,
            }
        }

        fn frame(&mut self, events: Vec<Event>, f: &mut dyn FnMut(&mut egui::Ui)) {
            self.time += 0.05;
            let input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(800.0, 600.0))),
                time: Some(self.time),
                events,
                ..Default::default()
            };
            let out = self.ctx.run_ui(input, |ui| f(ui));
            self.shapes.clear();
            for c in &out.shapes {
                flatten(&c.shape, &mut self.shapes);
            }
            self.cursor = out.platform_output.cursor_icon;
            out.drop_without_applying_deltas();
        }

        fn frames(&mut self, n: usize, f: &mut dyn FnMut(&mut egui::Ui)) {
            for _ in 0..n {
                self.frame(vec![], f);
            }
        }

        fn wheel(&mut self, at: Pos2, lines: f32, f: &mut dyn FnMut(&mut egui::Ui)) {
            self.frame(vec![Event::PointerMoved(at)], f);
            self.frame(
                vec![Event::MouseWheel {
                    unit: MouseWheelUnit::Line,
                    delta: vec2(0.0, lines),
                    phase: TouchPhase::Move,
                    source: MouseWheelSource::Wheel,
                    modifiers: Modifiers::NONE,
                }],
                f,
            );
        }

        fn button(&mut self, at: Pos2, pressed: bool, f: &mut dyn FnMut(&mut egui::Ui)) {
            self.frame(
                vec![Event::PointerButton {
                    pos: at,
                    button: PointerButton::Primary,
                    pressed,
                    modifiers: Modifiers::NONE,
                }],
                f,
            );
        }

        fn click(&mut self, at: Pos2, f: &mut dyn FnMut(&mut egui::Ui)) {
            self.frame(vec![Event::PointerMoved(at)], f);
            self.button(at, true, f);
            self.button(at, false, f);
            self.frame(vec![], f);
        }

        fn drag(&mut self, from: Pos2, dx: f32, f: &mut dyn FnMut(&mut egui::Ui)) {
            self.frame(vec![Event::PointerMoved(from)], f);
            self.button(from, true, f);
            for i in 1..=5 {
                let p = from + vec2(dx * i as f32 / 5.0, 0.0);
                self.frame(vec![Event::PointerMoved(p)], f);
            }
            self.button(from + vec2(dx, 0.0), false, f);
            self.frame(vec![], f);
        }

        fn key(&mut self, key: Key, f: &mut dyn FnMut(&mut egui::Ui)) {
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

        /// The text shapes' galley texts and positions.
        fn texts(&self) -> Vec<(String, Pos2)> {
            self.shapes
                .iter()
                .filter_map(|s| match s {
                    egui::Shape::Text(t) => Some((
                        t.galley.text().to_owned(),
                        t.pos + t.galley.rect.min.to_vec2(),
                    )),
                    _ => None,
                })
                .collect()
        }

        /// Underlines drawn (horizontal segments of width 1.5).
        fn underlines(&self) -> Vec<(f32, f32)> {
            self.shapes
                .iter()
                .filter_map(|s| match s {
                    egui::Shape::LineSegment { points, stroke }
                        if stroke.width == 1.5 && points[0].y == points[1].y =>
                    {
                        Some((points[0].x, points[1].x))
                    }
                    _ => None,
                })
                .collect()
        }
    }

    /// What a test control reports each frame: its rect, digit spans, changed() and focus.
    #[derive(Default, Clone)]
    struct Seen {
        rect: Option<Rect>,
        spans: Vec<(usize, f32, f32)>,
        changed: usize,
        focus: bool,
    }

    /// Record `r` of a NumDrag showing `text` (`skip` prefix chars).
    fn seen(ui: &egui::Ui, r: &egui::Response, text: &str, skip: usize, s: &mut Seen) {
        let font = ui.style().drag_value_text_style.resolve(ui.style());
        let (spans, _) = digit_spans(
            ui,
            r.rect,
            text,
            skip,
            font,
            ui.spacing().button_padding,
            ui.layout().horizontal_align(),
        );
        s.rect = Some(r.rect);
        s.spans = spans;
        s.changed += r.changed() as usize;
        s.focus = r.has_focus();
    }

    fn centre(s: &Seen, k: usize) -> Pos2 {
        let sp = s.spans.iter().find(|x| x.0 == k).expect("digit");
        pos2((sp.1 + sp.2) / 2.0, s.rect.unwrap().center().y)
    }

    /// The digit the widget underlines is where egui paints it, in a horizontal row, a centred
    /// column and a fixed-size slot (`add_sized`), with and without a prefix / suffix.
    #[test]
    fn underlined_digit_is_where_egui_paints_it() {
        for layout in 0..3 {
            for (prefix, suffix) in [("", ""), ("", " Hz"), ("Blocks ", "")] {
                let mut h = H::new();
                let v = Cell::new(1499.9f64);
                let mut f = |ui: &mut egui::Ui| {
                    let add = |ui: &mut egui::Ui| {
                        let mut x = v.get();
                        let dv = NumDrag::new(&mut x)
                            .max_decimals(1)
                            .prefix(prefix)
                            .suffix(suffix);
                        if layout == 2 {
                            ui.add_sized([120.0, 18.0], dv);
                        } else {
                            ui.add(dv);
                        }
                        v.set(x);
                    };
                    match layout {
                        0 => {
                            ui.horizontal(|ui| {
                                ui.label("x");
                                add(ui)
                            });
                        }
                        1 => {
                            ui.vertical_centered(add);
                        }
                        _ => add(ui),
                    }
                };
                h.frames(2, &mut f);
                let texts = h.texts();
                let galley = |want: &str| {
                    h.shapes
                        .iter()
                        .find_map(|s| match s {
                            egui::Shape::Text(t) if t.galley.text() == want => Some(t.clone()),
                            _ => None,
                        })
                        .unwrap_or_else(|| panic!("{want}: {texts:?}"))
                };
                let t = galley("1499.9");
                // Each digit: hover its painted centre, the underline spans its painted glyph.
                for k in [0usize, 1, 3, 5] {
                    let l = t.galley.pos_from_cursor(CCursor::new(k)).min.x + t.pos.x;
                    let r = t.galley.pos_from_cursor(CCursor::new(k + 1)).min.x + t.pos.x;
                    let y = t.pos.y + t.galley.size().y / 2.0;
                    h.frame(vec![Event::PointerMoved(pos2((l + r) / 2.0, y))], &mut f);
                    let ul = h.underlines();
                    assert_eq!(ul.len(), 1, "layout {layout} {prefix:?}{suffix:?} {k}");
                    assert!(
                        (ul[0].0 - l).abs() < 1.0 && (ul[0].1 - r).abs() < 1.0,
                        "layout {layout} {prefix:?}{suffix:?} digit {k}: {:?} vs {l}..{r}",
                        ul[0]
                    );
                }
            }
        }
    }

    /// A horizontal row with one control of `v` made by `make`; records into `s`.
    fn row<'a, T: Numeric>(
        v: &'a Cell<T>,
        s: &'a RefCell<Seen>,
        text: impl Fn(T) -> (String, usize) + 'a,
        make: impl Fn(&mut T) -> NumDrag<'_> + 'a,
    ) -> impl FnMut(&mut egui::Ui) + 'a {
        move |ui: &mut egui::Ui| {
            ui.horizontal(|ui| {
                let mut x = v.get();
                let r = ui.add(make(&mut x));
                v.set(x);
                let (t, skip) = text(x);
                seen(ui, &r, &t, skip, &mut s.borrow_mut());
            });
        }
    }

    /// The wheel over a digit changes that place (carry, borrow, negative values, integers,
    /// range), reports changed(), and underlines the digit under the pointer.
    #[test]
    fn wheel_over_a_digit_steps_its_place() {
        // (value, decimals, digit, lines, want)
        let cases: [(f64, usize, usize, f32, f64); 6] = [
            (1499.9, 1, 1, 1.0, 1599.9),
            (1499.9, 1, 5, 1.0, 1500.0),
            (1499.9, 1, 3, -2.0, 1497.9),
            (9.99, 2, 3, 1.0, 10.0),
            (-12.5, 1, 1, 1.0, -2.5),
            (0.5, 1, 0, -1.0, -0.5),
        ];
        for (v0, dec, k, lines, want) in cases {
            let mut h = H::new();
            let v = Cell::new(v0);
            let s = RefCell::new(Seen::default());
            let mut f = row(
                &v,
                &s,
                |x| {
                    (
                        format!(
                            "{} Hz",
                            egui::emath::format_with_decimals_in_range(x, dec..=dec)
                        ),
                        0,
                    )
                },
                |x| NumDrag::new(x).fixed_decimals(dec).suffix(" Hz"),
            );
            h.frames(2, &mut f);
            let c = centre(&s.borrow(), k);
            h.frame(vec![Event::PointerMoved(c)], &mut f);
            let ul = h.underlines();
            let sp = *s.borrow().spans.iter().find(|x| x.0 == k).unwrap();
            assert_eq!(
                ul,
                vec![(sp.1, sp.2)],
                "{v0}: the hovered digit is underlined"
            );
            s.borrow_mut().changed = 0;
            h.wheel(c, lines, &mut f);
            assert!(
                approx(v.get(), want),
                "{v0} digit {k} {lines}: {} != {want}",
                v.get()
            );
            assert_eq!(s.borrow().changed, 1, "changed() once");
        }
        // Integers with a range: the units of 10 down borrow (9); the tens of 10 down give 0,
        // clamped to the minimum 1.
        let mut h = H::new();
        let n = Cell::new(10u32);
        let s = RefCell::new(Seen::default());
        let mut f = row(
            &n,
            &s,
            |x| (x.to_string(), 0),
            |x| NumDrag::new(x).range(1..=65_536),
        );
        h.frames(2, &mut f);
        let c = centre(&s.borrow(), 1);
        h.wheel(c, -1.0, &mut f);
        assert_eq!(n.get(), 9);
        n.set(10);
        h.frames(2, &mut f);
        let c = centre(&s.borrow(), 0);
        h.wheel(c, -1.0, &mut f);
        assert_eq!(n.get(), 1, "clamped to the range");
        h.frames(1, &mut f);
        let c = centre(&s.borrow(), 0);
        h.wheel(c, 3.0, &mut f);
        assert_eq!(n.get(), 4);
        // A prefix is not a digit: the pointer over it takes the first digit.
        let mut h = H::new();
        let taps = Cell::new(21u32);
        let s = RefCell::new(Seen::default());
        let mut f = row(
            &taps,
            &s,
            |x| (format!("Equalizer taps {x}"), 15),
            |x| NumDrag::new(x).prefix("Equalizer taps "),
        );
        h.frames(2, &mut f);
        let rect = s.borrow().rect.unwrap();
        h.wheel(pos2(rect.left() + 10.0, rect.center().y), 1.0, &mut f);
        assert_eq!(taps.get(), 31);
        // A trackpad's travel accumulates: 40 points per step.
        let mut h = H::new();
        let v = Cell::new(5u32);
        let s = RefCell::new(Seen::default());
        let mut f = row(&v, &s, |x| (x.to_string(), 0), |x| NumDrag::new(x));
        h.frames(2, &mut f);
        let c = centre(&s.borrow(), 0);
        h.frame(vec![Event::PointerMoved(c)], &mut f);
        let pad = |dy: f32| Event::MouseWheel {
            unit: MouseWheelUnit::Point,
            delta: vec2(0.0, dy),
            phase: TouchPhase::Move,
            source: MouseWheelSource::Trackpad,
            modifiers: Modifiers::NONE,
        };
        h.frame(vec![pad(25.0)], &mut f);
        assert_eq!(v.get(), 5);
        h.frame(vec![pad(25.0)], &mut f);
        assert_eq!(v.get(), 6);
        // Ctrl / Cmd + wheel is zoom, not a step.
        h.frame(
            vec![Event::MouseWheel {
                unit: MouseWheelUnit::Line,
                delta: vec2(0.0, 1.0),
                phase: TouchPhase::Move,
                source: MouseWheelSource::Wheel,
                modifiers: Modifiers::COMMAND,
            }],
            &mut f,
        );
        assert_eq!(v.get(), 6);
    }

    /// A disabled control ignores the wheel.
    #[test]
    fn disabled_control_ignores_the_wheel() {
        let mut h = H::new();
        let v = Cell::new(5u32);
        let s = RefCell::new(Seen::default());
        let mut inner = row(&v, &s, |x| (x.to_string(), 0), |x| NumDrag::new(x));
        let mut f = |ui: &mut egui::Ui| {
            ui.add_enabled_ui(false, |ui| inner(ui));
        };
        h.frames(2, &mut f);
        let c = centre(&s.borrow(), 0);
        h.wheel(c, 1.0, &mut f);
        assert_eq!(v.get(), 5);
    }

    /// Options ▸ Drag to change values: on, a drag changes the value; off, it does not, a
    /// click still opens the text edit and the cursor is not the resize one.
    #[test]
    fn drag_option_off_blocks_drag_only() {
        for on in [true, false] {
            let mut h = H::new();
            set_drag_values(&h.ctx, on);
            assert_eq!(drag_values(&h.ctx), on);
            let v = Cell::new(100.0f64);
            let s = RefCell::new(Seen::default());
            let mut f = row(
                &v,
                &s,
                |x| (x.to_string(), 0),
                |x| NumDrag::new(x).speed(1.0).range(0.0..=1000.0),
            );
            h.frames(2, &mut f);
            let c = s.borrow().rect.unwrap().center();
            h.frame(vec![Event::PointerMoved(c)], &mut f);
            if on {
                assert_ne!(h.cursor, CursorIcon::Text);
            } else {
                assert_eq!(h.cursor, CursorIcon::Text, "no resize cursor when off");
            }
            s.borrow_mut().changed = 0;
            h.drag(c, 60.0, &mut f);
            if on {
                assert!(
                    v.get() > 100.0,
                    "a drag changes the value when on: {}",
                    v.get()
                );
                assert!(s.borrow().changed > 0);
            } else {
                assert_eq!(v.get(), 100.0, "a drag does nothing when off");
                assert_eq!(s.borrow().changed, 0, "no changed() when off");
                assert!(!s.borrow().focus, "a drag does not open the text edit");
            }
            h.click(c, &mut f);
            assert!(s.borrow().focus, "a click opens the text edit ({on})");
        }
        // Default: on.
        assert!(drag_values(&egui::Context::default()));
    }

    /// While editing: Up / Down step the digit left of the caret (at first the last digit),
    /// Left / Right move it; the caret keeps its place when the text changes length; the
    /// active digit is underlined.
    #[test]
    fn arrows_while_editing_step_and_move_the_digit() {
        let mut h = H::new();
        let n = Cell::new(1234u32);
        let s = RefCell::new(Seen::default());
        let mut f = row(
            &n,
            &s,
            |x| (x.to_string(), 0),
            |x| NumDrag::new(x).range(0..=99_999),
        );
        h.frames(2, &mut f);
        let c = s.borrow().rect.unwrap().center();
        h.click(c, &mut f);
        assert!(s.borrow().focus);
        h.key(Key::ArrowUp, &mut f);
        assert_eq!(n.get(), 1235, "the last digit first");
        h.key(Key::ArrowLeft, &mut f);
        h.key(Key::ArrowUp, &mut f);
        assert_eq!(n.get(), 1245);
        // The active (tens) digit is underlined.
        let ul = h.underlines();
        let sp = *s.borrow().spans.iter().find(|x| x.0 == 2).unwrap();
        assert_eq!(ul, vec![(sp.1, sp.2)], "tens underlined");
        for _ in 0..3 {
            h.key(Key::ArrowLeft, &mut f);
        }
        h.key(Key::ArrowDown, &mut f);
        assert_eq!(n.get(), 245, "Left stops at the first digit");
        // The thousands digit is gone: the caret goes to the hundreds.
        h.key(Key::ArrowDown, &mut f);
        assert_eq!(n.get(), 145);
        for _ in 0..3 {
            h.key(Key::ArrowRight, &mut f);
        }
        h.key(Key::ArrowUp, &mut f);
        assert_eq!(n.get(), 146, "Right stops at the last digit");
        assert!(s.borrow().focus, "still editing");

        // Decimals: 9.99 up on the hundredths gives 10.00, the caret stays on the hundredths.
        let mut h = H::new();
        let v = Cell::new(9.99f64);
        let s = RefCell::new(Seen::default());
        let mut f = row(
            &v,
            &s,
            |x| (format!("{x:.2}"), 0),
            |x| NumDrag::new(x).speed(0.01).fixed_decimals(2),
        );
        h.frames(2, &mut f);
        let c = s.borrow().rect.unwrap().center();
        h.click(c, &mut f);
        h.key(Key::ArrowUp, &mut f);
        assert!(approx(v.get(), 10.0), "{}", v.get());
        h.key(Key::ArrowUp, &mut f);
        assert!(approx(v.get(), 10.01), "{}", v.get());
        h.key(Key::ArrowLeft, &mut f);
        h.key(Key::ArrowDown, &mut f);
        assert!(approx(v.get(), 9.91), "tenths: {}", v.get());
        // Enter ends the edit; the value stays.
        h.key(Key::Enter, &mut f);
        h.frames(2, &mut f);
        assert!(!s.borrow().focus);
        assert!(approx(v.get(), 9.91), "{}", v.get());
    }

    /// The wheel over a control inside a scroll area does not scroll it; elsewhere it does.
    #[test]
    fn wheel_over_a_field_does_not_scroll_the_panel() {
        let mut h = H::new();
        let v = Cell::new(50u32);
        let s = RefCell::new(Seen::default());
        let label_at = Cell::new(Pos2::ZERO);
        let offset = Cell::new(0.0f32);
        let mut inner = row(&v, &s, |x| (x.to_string(), 0), |x| NumDrag::new(x));
        let mut f = |ui: &mut egui::Ui| {
            let out = egui::ScrollArea::vertical()
                .id_salt("panel")
                .max_height(200.0)
                .show(ui, |ui| {
                    inner(ui);
                    for i in 0..100 {
                        let r = ui.label(format!("line {i}"));
                        if i == 3 {
                            label_at.set(r.rect.center());
                        }
                    }
                });
            offset.set(out.state.clamped_offset().y);
        };
        h.frames(2, &mut f);
        let c = centre(&s.borrow(), 1);
        h.wheel(c, -1.0, &mut f);
        h.frames(10, &mut f);
        assert_eq!(v.get(), 49);
        assert_eq!(offset.get(), 0.0, "the panel did not scroll");
        h.wheel(label_at.get(), -1.0, &mut f);
        h.frames(10, &mut f);
        assert!(offset.get() > 0.0, "the panel scrolls elsewhere");
        assert_eq!(v.get(), 49);
    }

    /// `num_field`: the wheel over a digit commits at once; while editing Up / Down step the
    /// digit left of the caret and Left / Right move it; a focus loss afterwards commits
    /// nothing more.
    #[test]
    fn num_field_per_digit() {
        let mut h = H::new();
        let v = Cell::new(1.25f64);
        let changed = Cell::new(0);
        let rect = Cell::new(Rect::NOTHING);
        let spans = RefCell::new(Vec::new());
        let mut f = |ui: &mut egui::Ui| {
            let mut x = v.get();
            let (c, r) =
                super::super::num_field(ui, "nf", &mut x, |x| format!("{x:.2}"), 100.0, true);
            v.set(x);
            changed.set(changed.get() + c as usize);
            rect.set(r.rect);
            let font = egui::TextStyle::Monospace.resolve(ui.style());
            let (sp, _) = digit_spans(
                ui,
                r.rect,
                "1.25",
                0,
                font,
                ui.spacing().button_padding,
                egui::Align::Min,
            );
            *spans.borrow_mut() = sp;
        };
        h.frames(2, &mut f);
        let sp = spans.borrow().clone();
        let at = |k: usize| {
            let s = sp.iter().find(|s| s.0 == k).unwrap();
            pos2((s.1 + s.2) / 2.0, rect.get().center().y)
        };
        let got = || (v.get(), changed.get());
        h.wheel(at(0), 1.0, &mut f);
        assert_eq!(got(), (2.25, 1));
        h.frames(1, &mut f);
        h.wheel(at(3), -1.0, &mut f);
        assert_eq!(got(), (2.24, 2));
        // Editing: click after the text (caret at the end).
        let end = pos2(at(3).x + 3.0, at(3).y);
        h.click(end, &mut f);
        h.key(Key::ArrowUp, &mut f);
        assert_eq!(got(), (2.25, 3), "the last digit, committed at once");
        h.key(Key::ArrowLeft, &mut f);
        h.key(Key::ArrowUp, &mut f);
        assert_eq!(got(), (2.35, 4));
        h.key(Key::ArrowLeft, &mut f);
        for _ in 0..3 {
            h.key(Key::ArrowDown, &mut f);
        }
        assert_eq!(got(), (-0.65, 7), "borrow below zero");
        // Leaving the field commits nothing more.
        h.click(pos2(790.0, 590.0), &mut f);
        assert_eq!(got(), (-0.65, 7));
    }
}
