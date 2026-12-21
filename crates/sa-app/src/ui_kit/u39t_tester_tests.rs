//! Tester's U-39 (GitHub #47) tests of the shared numeric controls ([`NumDrag`],
//! [`num_field`], [`num_field_valid`], [`num_field_with`], [`edit_combo`]):
//!
//! * digit arithmetic goldens (explicit expected values): carry chains, borrow below zero,
//!   negative values, integers, range clamping at both ends, 0…6 decimals, very large / small
//!   magnitudes, separators, egui's minus, finer digits than shown, no digits;
//! * the wheel with real egui events: one step per notch, trackpad travel (accumulation and its
//!   reset at a gesture start), Page = one step, Ctrl / Cmd + wheel ignored, disabled fields,
//!   the latching rule (jitter, ≥ 3 points, a rest of 0.3 s, momentum), two adjacent fields,
//!   a field in a scrolled panel, prefixes / suffixes / `auto`;
//! * the keyboard while editing: Up / Down at every digit, Left / Right across the point and
//!   at the ends, after typing, Shift+arrows, Enter / Escape / Tab, and the keys not left in
//!   the frame's input for a later handler (a window shortcut);
//! * `num_field`: steps blocked by `num_field_valid` while typing stays free, Escape reverts
//!   typing, frameless fields, `edit_combo`.

use super::num_drag::{
    WHEEL_LATCH_MOVE, WHEEL_LATCH_S, default_parse, digit_spans, digit_step, start_digit,
    step_value, text_decimals,
};
use super::{NumDrag, edit_combo, num_field, num_field_valid, num_field_with, parse_num};
use eframe::egui::{
    self, Event, Key, Modifiers, MouseWheelSource, MouseWheelUnit, PointerButton, Pos2, Rect,
    TouchPhase, pos2, text_edit::TextEditState, vec2,
};
use std::cell::{Cell, RefCell};
use std::ops::RangeInclusive;

const ALL: RangeInclusive<f64> = f64::NEG_INFINITY..=f64::INFINITY;

fn approx(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * b.abs().max(1.0)
}

/// What the control at `k` of the number text `text` gives after `n` steps (the arithmetic the
/// widget uses: the place by parsing, the step from the value).
fn step_at(value: f64, text: &str, k: usize, n: i64, range: &RangeInclusive<f64>) -> Option<f64> {
    let step = digit_step(text, k, &default_parse)?;
    Some(step_value(value, step, n, text_decimals(text), range))
}

fn step_text(text: &str, k: usize, n: i64, range: &RangeInclusive<f64>) -> Option<f64> {
    step_at(default_parse(text)?, text, k, n, range)
}

// ------------------------------------------------------------------ digit arithmetic goldens

/// Explicit goldens: (text, digit char index, steps, range, expected).
#[test]
fn u39t_digit_arithmetic_goldens() {
    let r = |a: f64, b: f64| a..=b;
    let cases: Vec<(&str, usize, i64, RangeInclusive<f64>, f64)> = vec![
        // Carry chains.
        ("999.99", 5, 1, ALL, 1000.0),
        ("999.99", 4, 1, ALL, 1000.09),
        ("999.99", 0, 1, ALL, 1099.99),
        ("9.999999", 7, 1, ALL, 10.0),
        ("99999", 4, 1, ALL, 100_000.0),
        ("1499.9", 1, 1, ALL, 1599.9),
        ("1999", 1, 1, ALL, 2099.0),
        // Borrow chains.
        ("1000.00", 6, -1, ALL, 999.99),
        ("1000", 3, -1, ALL, 999.0),
        ("10.00", 1, -1, ALL, 9.0),
        // Below zero.
        ("0.05", 2, -1, ALL, -0.05),
        ("0.05", 3, -1, ALL, 0.04),
        ("0.05", 3, -6, ALL, -0.01),
        ("0.5", 0, -1, ALL, -0.5),
        ("3", 0, -5, ALL, -2.0),
        // Negative values: up raises the value, zero is crossed.
        ("-12.5", 1, 1, ALL, -2.5),
        ("-12.5", 2, 3, ALL, -9.5),
        ("-12.5", 4, -1, ALL, -12.6),
        ("-0.05", 3, 1, ALL, 0.05),
        ("-1", 1, 2, ALL, 1.0),
        ("−3.5", 1, 1, ALL, -2.5),
        ("-999", 1, -1, ALL, -1099.0),
        ("-999", 3, -1, ALL, -1000.0),
        // Integers.
        ("65535", 4, 1, ALL, 65536.0),
        ("65535", 0, -7, ALL, -4465.0),
        ("100", 0, -1, ALL, 0.0),
        ("7", 0, 3, ALL, 10.0),
        // Range clamping at both ends.
        ("95", 0, 1, r(0.0, 100.0), 100.0),
        ("95", 1, 6, r(0.0, 100.0), 100.0),
        ("5", 0, -5, r(1.0, 100.0), 1.0),
        ("5", 0, -1, r(1.0, 100.0), 4.0),
        ("-95", 1, -1, r(-100.0, 100.0), -100.0),
        ("-95", 1, 50, r(-100.0, 100.0), 100.0),
        ("0.95", 2, 1, r(0.0, 1.0), 1.0),
        ("0.05", 2, -1, r(0.0, 1.0), 0.0),
        // A range end reached exactly stays inside.
        ("90", 0, 1, r(0.0, 100.0), 100.0),
        // Very large / very small magnitudes.
        ("123456789012", 0, 1, ALL, 223_456_789_012.0),
        ("123456789012", 11, -3, ALL, 123_456_789_009.0),
        ("1000000000000", 0, 1, ALL, 2e12),
        ("0.000001", 7, -1, ALL, 0.0),
        ("0.000001", 7, -2, ALL, -0.000001),
        ("0.000123", 2, 1, ALL, 0.100123),
        ("0.000123", 5, 2, ALL, 0.000323),
        // Separators (spaces are ignored by the parser).
        ("1 234.5", 0, 1, ALL, 2234.5),
        ("1 234.5", 2, -1, ALL, 1134.5),
    ];
    let mut bad = Vec::new();
    for (text, k, n, range, want) in &cases {
        match step_text(text, *k, *n, range) {
            Some(got) if approx(got, *want) => {
                if *want == 0.0 && got.is_sign_negative() {
                    bad.push(format!("{text} [{k}] {n:+}: -0"));
                }
            }
            got => bad.push(format!("{text} [{k}] {n:+}: {got:?} != {want}")),
        }
    }
    assert!(bad.is_empty(), "{bad:#?}");
}

/// The place of every digit of several texts; no place for a point, sign, unit or `auto`.
#[test]
fn u39t_digit_places() {
    let p = &default_parse;
    let places = |t: &str| -> Vec<Option<f64>> {
        (0..t.chars().count())
            .map(|k| digit_step(t, k, p))
            .collect()
    };
    assert_eq!(
        places("1234.56"),
        vec![
            Some(1000.0),
            Some(100.0),
            Some(10.0),
            Some(1.0),
            None,
            Some(0.1),
            Some(0.01)
        ]
    );
    assert_eq!(
        places("-0.5"),
        vec![None, Some(1.0), None, Some(0.1)],
        "sign and point"
    );
    for d in 0..=6usize {
        let t = format!("{:.d$}", 7.0);
        let last = t.chars().count() - 1;
        let want = 10f64.powi(-(d as i32));
        assert_eq!(digit_step(&t, last, p), Some(want), "{t}");
    }
    for t in ["auto", "", "-", "."] {
        assert!(places(t).iter().all(Option::is_none), "{t:?}");
    }
    // The unit is not part of the number text the widget probes: with it the text does not
    // parse, so no digit has a place.
    assert_eq!(digit_step("12 Hz", 0, p), None);
}

/// 0…6 decimals: up then down on every digit gives the value back exactly (values with at most
/// as many decimals as shown), for a deterministic spread of values and signs.
#[test]
fn u39t_up_down_identity_over_many_values() {
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut checked = 0;
    for _ in 0..400 {
        let d = (next() % 7) as usize;
        let mag = 10f64.powi((next() % 7) as i32);
        let units = (next() % 1_000_000) as f64 / 1_000_000.0 * mag;
        let sign = if next() % 3 == 0 { -1.0 } else { 1.0 };
        let v = egui::emath::round_to_decimals(sign * units, d);
        let text = format!("{v:.d$}");
        for k in super::num_drag::digit_indices(&text) {
            for n in [1i64, 3, -2] {
                let up = step_at(v, &text, k, n, &ALL).unwrap();
                let t2 = format!("{up:.d$}");
                // The same place in the new text (its length may have changed).
                let step = digit_step(&text, k, &default_parse).unwrap();
                let k2 = super::num_drag::digit_with_step(&t2, step, &default_parse).unwrap();
                if digit_step(&t2, k2, &default_parse) != Some(step) {
                    // The place is gone (−151195 + 100000 = −51195): nothing to step back.
                    continue;
                }
                let back = step_at(up, &t2, k2, -n, &ALL).unwrap();
                assert!(
                    (back - v).abs() <= step * 1e-9 + 1e-12,
                    "{text} [{k}] {n:+}: {up} -> {back}"
                );
                if back == 0.0 {
                    assert!(back.is_sign_positive(), "{text}: -0");
                }
                checked += 1;
            }
        }
    }
    assert!(checked > 1000, "{checked}");
}

/// Values with finer digits than shown keep them (the step starts from the value).
#[test]
fn u39t_hidden_finer_digits_are_kept() {
    let cases = [
        (1800.123456, "1800.12", 1usize, 1i64, 1900.123456),
        (1800.123456, "1800.12", 6, -1, 1800.113456),
        (0.123_456_789, "0.12", 2, 1, 0.223_456_789),
        (-7.654_321, "-7.65", 1, 1, -6.654_321),
        (2.5e-7, "0.000000", 7, 1, 0.000_001_25),
        (12.000_003_67, "12.00", 1, -3, 9.000_003_67),
    ];
    for (v, text, k, n, want) in cases {
        let got = step_at(v, text, k, n, &ALL).unwrap();
        assert!(
            approx(got, want),
            "{v} as {text} [{k}] {n:+}: {got} != {want}"
        );
    }
    // An edit starts on the place of the display's finest digit.
    let p = &default_parse;
    assert_eq!(start_digit("1800.123456", "1800.12", p), Some(6));
    assert_eq!(start_digit("1234", "1234", p), Some(3));
    assert_eq!(
        start_digit("0.1", "auto", p),
        Some(2),
        "no display digit: the last"
    );
    assert_eq!(start_digit("auto", "auto", p), None);
}

// ------------------------------------------------------------------ widget harness

struct H {
    ctx: egui::Context,
    time: f64,
    shapes: Vec<egui::Shape>,
    cursor: egui::CursorIcon,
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
            cursor: egui::CursorIcon::Default,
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

    fn move_to(&mut self, p: Pos2, f: &mut dyn FnMut(&mut egui::Ui)) {
        self.frame(vec![Event::PointerMoved(p)], f);
    }

    fn ev(&mut self, e: Event, f: &mut dyn FnMut(&mut egui::Ui)) {
        self.frame(vec![e], f);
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
        self.move_to(at, f);
        self.button(at, true, f);
        self.button(at, false, f);
        self.frame(vec![], f);
    }

    fn drag(&mut self, from: Pos2, dx: f32, f: &mut dyn FnMut(&mut egui::Ui)) {
        self.move_to(from, f);
        self.button(from, true, f);
        for i in 1..=5 {
            self.move_to(from + vec2(dx * i as f32 / 5.0, 0.0), f);
        }
        self.button(from + vec2(dx, 0.0), false, f);
        self.frame(vec![], f);
    }

    fn key_mod(&mut self, key: Key, modifiers: Modifiers, f: &mut dyn FnMut(&mut egui::Ui)) {
        for pressed in [true, false] {
            self.frame(
                vec![Event::Key {
                    key,
                    physical_key: None,
                    pressed,
                    repeat: false,
                    modifiers,
                }],
                f,
            );
        }
    }

    fn key(&mut self, key: Key, f: &mut dyn FnMut(&mut egui::Ui)) {
        self.key_mod(key, Modifiers::NONE, f);
    }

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

fn wheel(unit: MouseWheelUnit, dy: f32, source: MouseWheelSource, m: Modifiers) -> Event {
    Event::MouseWheel {
        unit,
        delta: vec2(0.0, dy),
        phase: TouchPhase::Move,
        source,
        modifiers: m,
    }
}

fn notch(lines: f32) -> Event {
    wheel(
        MouseWheelUnit::Line,
        lines,
        MouseWheelSource::Wheel,
        Modifiers::NONE,
    )
}

fn pad(points: f32, phase: TouchPhase) -> Event {
    Event::MouseWheel {
        unit: MouseWheelUnit::Point,
        delta: vec2(0.0, points),
        phase,
        source: MouseWheelSource::Trackpad,
        modifiers: Modifiers::NONE,
    }
}

/// What one NumDrag reported in the last frame.
#[derive(Default, Clone)]
struct Seen {
    id: Option<egui::Id>,
    rect: Option<Rect>,
    /// (char index in the number, left, right).
    spans: Vec<(usize, f32, f32)>,
    changed: usize,
    focus: bool,
}

impl Seen {
    fn at(&self, k: usize) -> Pos2 {
        let s = self
            .spans
            .iter()
            .find(|s| s.0 == k)
            .unwrap_or_else(|| panic!("no digit {k}: {:?}", self.spans));
        pos2((s.1 + s.2) / 2.0, self.rect.unwrap().center().y)
    }
}

/// Add `dv` (showing `full`, the number starting at char `skip`) and record it into `s`.
fn add_seen(ui: &mut egui::Ui, dv: NumDrag<'_>, full: &str, skip: usize, s: &RefCell<Seen>) {
    let id = ui.next_auto_id();
    let r = ui.add(dv);
    let font = ui.style().drag_value_text_style.resolve(ui.style());
    let (spans, _) = digit_spans(
        ui,
        r.rect,
        full,
        skip,
        font,
        ui.spacing().button_padding,
        ui.layout().horizontal_align(),
    );
    let mut s = s.borrow_mut();
    s.id = Some(id);
    s.rect = Some(r.rect);
    s.spans = spans;
    s.changed += r.changed() as usize;
    s.focus = r.has_focus();
}

/// A NumDrag of an f64 with fixed decimals, a prefix / suffix and an optional range.
#[derive(Clone)]
struct Cfg {
    dec: usize,
    prefix: &'static str,
    suffix: &'static str,
    range: Option<(f64, f64)>,
}

fn cfg(dec: usize, suffix: &'static str) -> Cfg {
    Cfg {
        dec,
        prefix: "",
        suffix,
        range: None,
    }
}

fn f64_row<'a>(
    v: &'a Cell<f64>,
    s: &'a RefCell<Seen>,
    c: &'a Cfg,
) -> impl FnMut(&mut egui::Ui) + 'a {
    move |ui: &mut egui::Ui| {
        ui.horizontal(|ui| {
            ui.label("x");
            let mut x = v.get();
            let num = egui::emath::format_with_decimals_in_range(x, c.dec..=c.dec);
            let full = format!("{}{num}{}", c.prefix, c.suffix);
            let mut dv = NumDrag::new(&mut x)
                .fixed_decimals(c.dec)
                .prefix(c.prefix)
                .suffix(c.suffix);
            if let Some((a, b)) = c.range {
                dv = dv.range(a..=b);
            }
            add_seen(ui, dv, &full, c.prefix.chars().count(), s);
            v.set(x);
        });
    }
}

/// Wheel `lines` over the digit `k` of the number of a fresh control of `v0`.
fn wheel_digit(v0: f64, c: &Cfg, k: usize, lines: f32) -> (f64, usize) {
    let mut h = H::new();
    let v = Cell::new(v0);
    let s = RefCell::new(Seen::default());
    let mut f = f64_row(&v, &s, c);
    h.frames(2, &mut f);
    let p = s.borrow().at(k);
    h.move_to(p, &mut f);
    s.borrow_mut().changed = 0;
    h.ev(notch(lines), &mut f);
    h.frames(1, &mut f);
    let n = s.borrow().changed;
    (v.get(), n)
}

// ------------------------------------------------------------------ wheel goldens

/// The wheel over a digit of a real control: carry, borrow, negative values, clamping at both
/// ends, 6 decimals, large / small magnitudes, prefixes and suffixes ("Hz", "dB", " s", "%").
#[test]
fn u39t_wheel_goldens_through_the_widget() {
    let mut c_pct = cfg(0, "%");
    c_pct.range = Some((0.0, 100.0));
    let mut c_gain = cfg(6, "");
    c_gain.prefix = "Gain ";
    let mut c_lim = cfg(3, "");
    c_lim.range = Some((-10.0, 10.0));
    let cases: Vec<(f64, Cfg, usize, f32, f64)> = vec![
        (999.99, cfg(2, " Hz"), 5, 1.0, 1000.0),
        (999.99, cfg(2, " Hz"), 0, 1.0, 1099.99),
        (1000.0, cfg(2, " Hz"), 6, -1.0, 999.99),
        (0.05, cfg(2, " dB"), 2, -1.0, -0.05),
        (0.05, cfg(2, " dB"), 3, -6.0, -0.01),
        (-12.5, cfg(1, " s"), 1, 1.0, -2.5),
        (-2.5, cfg(1, " s"), 1, 3.0, 0.5),
        (-0.5, cfg(1, " s"), 1, 1.0, 0.5),
        (50.0, c_pct.clone(), 0, 9.0, 100.0),
        (50.0, c_pct.clone(), 1, -60.0, 0.0),
        (100.0, c_pct.clone(), 2, 1.0, 100.0),
        (1.0, c_gain.clone(), 7, 1.0, 1.000_001),
        (1.0, c_gain.clone(), 0, -1.0, 0.0),
        (123_456_789.0, cfg(0, " Hz"), 0, 1.0, 223_456_789.0),
        (1e12, cfg(0, ""), 0, 1.0, 2e12),
        (0.000_123, cfg(6, " s"), 2, 1.0, 0.100_123),
        (0.000_123, cfg(6, " s"), 7, -4.0, 0.000_119),
        (7.0, c_lim.clone(), 0, 5.0, 10.0),
        (7.0, c_lim.clone(), 0, -30.0, -10.0),
    ];
    let mut bad = Vec::new();
    for (v0, c, k, lines, want) in &cases {
        let (got, changed) = wheel_digit(*v0, c, *k, *lines);
        let want_changed = usize::from(*v0 != *want);
        if !approx(got, *want) || changed != want_changed {
            bad.push(format!(
                "{v0} ({}{}{}) [{k}] {lines:+}: {got} (changed {changed}) != {want}",
                c.prefix, c.dec, c.suffix
            ));
        }
        if got == 0.0 && got.is_sign_negative() {
            bad.push(format!("{v0} [{k}]: -0"));
        }
    }
    assert!(bad.is_empty(), "{bad:#?}");
}

/// Every digit of 1234.56 Hz, up and down: the value moves by that digit's place.
#[test]
fn u39t_wheel_at_every_digit() {
    let c = cfg(2, " Hz");
    for (k, place) in [
        (0usize, 1000.0),
        (1, 100.0),
        (2, 10.0),
        (3, 1.0),
        (5, 0.1),
        (6, 0.01),
    ] {
        for lines in [1.0f32, -1.0] {
            let (got, n) = wheel_digit(1234.56, &c, k, lines);
            let want = 1234.56 + place * lines as f64;
            assert!(approx(got, want), "[{k}] {lines:+}: {got} != {want}");
            assert_eq!(n, 1);
        }
    }
}

/// 0…6 decimals: the last digit's place.
#[test]
fn u39t_wheel_decimals_zero_to_six() {
    for d in 0..=6usize {
        let c = cfg(d, "");
        let last = format!("{:.d$}", 5.0).chars().count() - 1;
        let place = 10f64.powi(-(d as i32));
        let (up, _) = wheel_digit(5.0, &c, last, 1.0);
        assert!(approx(up, 5.0 + place), "{d}: {up}");
        let (down, _) = wheel_digit(5.0, &c, last, -2.0);
        assert!(approx(down, 5.0 - 2.0 * place), "{d}: {down}");
    }
}

/// Integer controls: full range of the type (u8 clamps at 255 and 0), i32 negative values,
/// ranges of `usize`.
#[test]
fn u39t_wheel_integer_controls() {
    fn int_case<T: egui::emath::Numeric + std::fmt::Display>(
        v0: T,
        range: Option<RangeInclusive<T>>,
        k: usize,
        lines: f32,
    ) -> T {
        let mut h = H::new();
        let v = Cell::new(v0);
        let s = RefCell::new(Seen::default());
        let mut f = |ui: &mut egui::Ui| {
            ui.horizontal(|ui| {
                let mut x = v.get();
                let full = x.to_string();
                let mut dv = NumDrag::new(&mut x);
                if let Some(r) = &range {
                    dv = dv.range(r.clone());
                }
                add_seen(ui, dv, &full, 0, &s);
                v.set(x);
            });
        };
        h.frames(2, &mut f);
        let p = s.borrow().at(k);
        h.move_to(p, &mut f);
        h.ev(notch(lines), &mut f);
        v.get()
    }
    assert_eq!(
        int_case(250u8, None, 1, 1.0),
        255,
        "u8 clamps at its maximum"
    );
    assert_eq!(int_case(5u8, None, 0, -1.0), 4);
    assert_eq!(int_case(5u8, None, 0, -9.0), 0, "u8 clamps at 0");
    assert_eq!(int_case(-5i32, None, 1, 10.0), 5, "i32 crosses zero");
    assert_eq!(int_case(-15i32, None, 1, 1.0), -5);
    assert_eq!(int_case(-15i32, None, 2, -1.0), -16);
    assert_eq!(int_case(1999usize, Some(1..=4096), 0, 3.0), 4096);
    assert_eq!(int_case(1999usize, Some(1..=4096), 3, 1.0), 2000);
    assert_eq!(int_case(10usize, Some(1..=4096), 0, -1.0), 1);
    assert!(int_case(u64::MAX / 2, None, 0, 1.0) > u64::MAX / 2);
}

/// Finer digits than the control shows are kept (max_decimals 2 of 1.23456).
#[test]
fn u39t_wheel_keeps_hidden_digits() {
    let c = cfg(2, "");
    let (got, _) = wheel_digit(1.234_56, &c, 2, 1.0);
    assert!(approx(got, 1.334_56), "{got}");
    let (got, _) = wheel_digit(1800.123456, &c, 1, -1.0);
    assert!(approx(got, 1700.123456), "{got}");
}

/// A display without digits ("auto" for 0) steps by the control's speed; then the digits.
#[test]
fn u39t_wheel_on_auto_text() {
    let mut h = H::new();
    let v = Cell::new(0.0f64);
    let rect = Cell::new(Rect::NOTHING);
    let mut f = |ui: &mut egui::Ui| {
        ui.horizontal(|ui| {
            let mut x = v.get();
            let r = ui.add(
                NumDrag::new(&mut x)
                    .speed(5.0)
                    .range(0.0..=1000.0)
                    .custom_formatter(|v, _| {
                        if v == 0.0 {
                            "auto".to_string()
                        } else {
                            format!("{v:.0}")
                        }
                    }),
            );
            rect.set(r.rect);
            v.set(x);
        });
    };
    h.frames(2, &mut f);
    let c = rect.get().center();
    h.move_to(c, &mut f);
    h.ev(notch(1.0), &mut f);
    assert_eq!(v.get(), 5.0, "auto: one speed step");
    h.ev(notch(-3.0), &mut f);
    assert_eq!(v.get(), 2.0, "then the digit (units) of \"5\"");
    h.ev(notch(-5.0), &mut f);
    assert_eq!(v.get(), 0.0, "clamped at the range start");
    h.ev(notch(-1.0), &mut f);
    assert_eq!(v.get(), 0.0, "auto: down clamps at 0");
}

// ------------------------------------------------------------------ wheel units and sources

/// Notches: lines per event; a trackpad: 40 points per step, the remainder kept within a
/// gesture and dropped at a new gesture's start; Page: one step per event; Ctrl / Cmd +
/// wheel never steps; momentum never steps.
#[test]
fn u39t_wheel_units_sources_and_modifiers() {
    let c = cfg(0, "");
    let mut h = H::new();
    let v = Cell::new(500.0f64);
    let s = RefCell::new(Seen::default());
    let mut f = f64_row(&v, &s, &c);
    h.frames(2, &mut f);
    let p = s.borrow().at(2);
    h.move_to(p, &mut f);
    // Lines.
    h.ev(notch(3.0), &mut f);
    assert_eq!(v.get(), 503.0, "three notches in one event");
    h.frame(vec![notch(1.0), notch(1.0)], &mut f);
    assert_eq!(v.get(), 505.0, "two events in one frame");
    // Trackpad: 30 + 30 points = one step, remainder 20.
    h.ev(pad(30.0, TouchPhase::Move), &mut f);
    assert_eq!(v.get(), 505.0);
    h.ev(pad(30.0, TouchPhase::Move), &mut f);
    assert_eq!(v.get(), 506.0);
    // A new gesture drops the remainder: 20 + (Start 30) would be a step, 30 alone is not.
    h.ev(pad(30.0, TouchPhase::Start), &mut f);
    assert_eq!(
        v.get(),
        506.0,
        "the remainder is dropped at a gesture start"
    );
    h.ev(pad(10.0, TouchPhase::Move), &mut f);
    assert_eq!(v.get(), 507.0);
    // Downwards: -85 points = -2 steps.
    h.ev(pad(-85.0, TouchPhase::Start), &mut f);
    assert_eq!(v.get(), 505.0);
    // A new hover (off the field and back) starts without the trackpad's remainder.
    h.move_to(pos2(700.0, 500.0), &mut f);
    h.move_to(p, &mut f);
    // Page: one step per event whatever its size.
    h.ev(
        wheel(
            MouseWheelUnit::Page,
            3.0,
            MouseWheelSource::Wheel,
            Modifiers::NONE,
        ),
        &mut f,
    );
    assert_eq!(v.get(), 506.0, "a page is one step");
    h.ev(
        wheel(
            MouseWheelUnit::Page,
            -0.5,
            MouseWheelSource::Wheel,
            Modifiers::NONE,
        ),
        &mut f,
    );
    assert_eq!(v.get(), 505.0);
    // Zoom modifiers.
    // (egui-winit on macOS sets both `mac_cmd` and `command` for ⌘.)
    for m in [
        Modifiers::CTRL,
        Modifiers::COMMAND,
        Modifiers::MAC_CMD | Modifiers::COMMAND,
        Modifiers::CTRL | Modifiers::SHIFT,
    ] {
        h.ev(
            wheel(MouseWheelUnit::Line, 1.0, MouseWheelSource::Wheel, m),
            &mut f,
        );
        assert_eq!(v.get(), 505.0, "{m:?} + wheel is zoom");
    }
    // Momentum (the system continuing a swipe).
    for _ in 0..5 {
        h.ev(
            wheel(
                MouseWheelUnit::Point,
                80.0,
                MouseWheelSource::Momentum,
                Modifiers::NONE,
            ),
            &mut f,
        );
    }
    assert_eq!(v.get(), 505.0, "momentum never steps");
}

/// Disabled controls (add_enabled_ui and ui.disable) ignore the wheel and draw no underline.
#[test]
fn u39t_disabled_fields_ignore_the_wheel() {
    for how in 0..2 {
        let c = cfg(1, " Hz");
        let mut h = H::new();
        let v = Cell::new(12.5f64);
        let s = RefCell::new(Seen::default());
        let mut inner = f64_row(&v, &s, &c);
        let mut f = |ui: &mut egui::Ui| {
            if how == 0 {
                ui.add_enabled_ui(false, |ui| inner(ui));
            } else {
                ui.scope(|ui| {
                    ui.disable();
                    inner(ui)
                });
            }
        };
        h.frames(2, &mut f);
        let p = s.borrow().at(1);
        h.move_to(p, &mut f);
        assert!(h.underlines().is_empty(), "{how}: no underline");
        h.ev(notch(1.0), &mut f);
        h.ev(pad(200.0, TouchPhase::Move), &mut f);
        assert_eq!(v.get(), 12.5, "{how}");
        // A click does not open it either.
        h.click(p, &mut f);
        assert!(!s.borrow().focus, "{how}");
    }
}

// ------------------------------------------------------------------ latching

/// A field 100 points below a resting pointer slides under it (as when a panel scrolls); the
/// latching rule decides whether the next notches step it.
struct Slide {
    h: H,
    v: Cell<f64>,
    s: RefCell<Seen>,
    space: Cell<f32>,
    p: Pos2,
}

impl Slide {
    fn new() -> Slide {
        Slide {
            h: H::new(),
            v: Cell::new(50.0),
            s: RefCell::new(Seen::default()),
            space: Cell::new(0.0),
            p: Pos2::ZERO,
        }
    }

    fn run(&mut self, events: Vec<Event>) {
        let c = cfg(0, "");
        let (v, s, space) = (&self.v, &self.s, &self.space);
        let mut inner = f64_row(v, s, &c);
        let mut f = |ui: &mut egui::Ui| {
            ui.add_space(space.get());
            inner(ui);
        };
        self.h.frame(events, &mut f);
    }

    /// Scroll "elsewhere" (nothing under the pointer) and slide the field under the pointer.
    fn setup(&mut self) {
        self.run(vec![]);
        self.run(vec![]);
        let r = self.s.borrow().rect.unwrap();
        // Under the units digit of "50".
        self.p = pos2(self.s.borrow().at(1).x, r.center().y + 100.0);
        self.run(vec![Event::PointerMoved(self.p)]);
        self.run(vec![notch(-1.0)]);
        self.space.set(100.0);
        self.run(vec![]);
        assert!(self.s.borrow().rect.unwrap().contains(self.p));
    }
}

#[test]
fn u39t_latch_jitter_below_three_points_is_not_pointing() {
    let mut t = Slide::new();
    t.setup();
    // 1 + 1.5 points of travel (2.5 < 3).
    t.run(vec![Event::PointerMoved(t.p + vec2(1.0, 0.0))]);
    t.run(vec![notch(1.0)]);
    t.run(vec![Event::PointerMoved(t.p + vec2(1.0, 1.5))]);
    t.run(vec![notch(1.0)]);
    assert_eq!(WHEEL_LATCH_MOVE, 3.0);
    assert_eq!(t.v.get(), 50.0, "jitter does not latch");
}

#[test]
fn u39t_latch_three_points_of_travel_take_the_wheel() {
    for moves in [vec![vec2(3.0, 0.0)], vec![vec2(1.5, 0.0), vec2(1.5, 0.0)]] {
        let mut t = Slide::new();
        t.setup();
        let mut p = t.p;
        for d in moves.clone() {
            p += d;
            t.run(vec![Event::PointerMoved(p)]);
        }
        t.run(vec![notch(1.0)]);
        assert_eq!(
            t.v.get(),
            51.0,
            "{moves:?}: pointing takes the wheel at once"
        );
        // Taken for the rest of the hover: the next notches step at once too.
        t.run(vec![notch(1.0)]);
        t.run(vec![notch(2.0)]);
        assert_eq!(t.v.get(), 54.0, "{moves:?}");
    }
}

/// A rest of more than WHEEL_LATCH_S since the last scroll elsewhere: the next notch steps;
/// a rest shorter than that: it keeps scrolling (and restarts the rest).
#[test]
fn u39t_latch_after_a_rest() {
    assert_eq!(WHEEL_LATCH_S, 0.3);
    // 0.25 s: not taken.
    let mut t = Slide::new();
    t.setup();
    // setup's last frame is 0.05 s after the scroll; 3 more frames: 0.2 s, the notch at 0.25 s.
    for _ in 0..3 {
        t.run(vec![]);
    }
    t.run(vec![notch(1.0)]);
    assert_eq!(t.v.get(), 50.0, "0.25 s after a scroll elsewhere");
    // The untaken notch restarted the rest: 0.25 s later still not taken.
    for _ in 0..4 {
        t.run(vec![]);
    }
    t.run(vec![notch(1.0)]);
    assert_eq!(t.v.get(), 50.0);
    // 0.35 s after that one: taken.
    for _ in 0..6 {
        t.run(vec![]);
    }
    t.run(vec![notch(1.0)]);
    assert_eq!(t.v.get(), 51.0, "after a rest");
    // Momentum right after never steps, though the field owns the wheel.
    t.run(vec![wheel(
        MouseWheelUnit::Line,
        1.0,
        MouseWheelSource::Momentum,
        Modifiers::NONE,
    )]);
    assert_eq!(t.v.get(), 51.0);
}

/// Leaving the field ends its latch: back on it under a resting pointer right after a scroll
/// elsewhere, it does not take the wheel again without pointing.
#[test]
fn u39t_latch_ends_with_the_hover() {
    let mut t = Slide::new();
    t.setup();
    t.run(vec![Event::PointerMoved(t.p + vec2(5.0, 0.0))]);
    t.run(vec![notch(1.0)]);
    assert_eq!(t.v.get(), 51.0);
    // The field slides away (the pointer is off it), the panel scrolls, it slides back.
    t.space.set(0.0);
    t.run(vec![]);
    t.run(vec![notch(-1.0)]);
    t.space.set(100.0);
    t.run(vec![]);
    t.run(vec![notch(1.0)]);
    assert_eq!(t.v.get(), 51.0, "a new hover needs pointing again");
}

/// Two adjacent fields: the wheel steps only the one under the pointer; moving to the other
/// (more than 3 points) moves the wheel with it.
#[test]
fn u39t_two_adjacent_fields() {
    let mut h = H::new();
    let a = Cell::new(10.0f64);
    let b = Cell::new(20.0f64);
    let sa = RefCell::new(Seen::default());
    let sb = RefCell::new(Seen::default());
    let mut f = |ui: &mut egui::Ui| {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 0.0;
            let mut x = a.get();
            let t = format!("{x:.0}");
            add_seen(ui, NumDrag::new(&mut x).fixed_decimals(0), &t, 0, &sa);
            a.set(x);
            let mut y = b.get();
            let t = format!("{y:.0}");
            add_seen(ui, NumDrag::new(&mut y).fixed_decimals(0), &t, 0, &sb);
            b.set(y);
        });
    };
    h.frames(2, &mut f);
    let ra = sa.borrow().rect.unwrap();
    let rb = sb.borrow().rect.unwrap();
    assert!(
        (ra.right() - rb.left()).abs() < 1.0,
        "adjacent: {ra:?} {rb:?}"
    );
    let pa = sa.borrow().at(1);
    h.move_to(pa, &mut f);
    h.ev(notch(1.0), &mut f);
    assert_eq!((a.get(), b.get()), (11.0, 20.0));
    let pb = sb.borrow().at(0);
    h.move_to(pb, &mut f);
    h.ev(notch(-1.0), &mut f);
    assert_eq!((a.get(), b.get()), (11.0, 10.0));
    // Only the hovered field underlines.
    assert_eq!(h.underlines().len(), 1);
    // Right at the shared edge: one of them steps, never both.
    h.move_to(pos2(ra.right() - 0.5, ra.center().y), &mut f);
    h.ev(notch(1.0), &mut f);
    let moved = usize::from(a.get() != 11.0) + usize::from(b.get() != 10.0);
    assert_eq!(moved, 1, "{} {}", a.get(), b.get());
}

/// A field inside a scroll area that is scrolled down: the wheel over it steps it and the
/// panel keeps its offset; off the field the panel scrolls.
#[test]
fn u39t_field_inside_a_scrolled_panel() {
    let mut h = H::new();
    let v = Cell::new(300.0f64);
    let s = RefCell::new(Seen::default());
    let offset = Cell::new(0.0f32);
    let first = Cell::new(true);
    let label = Cell::new(Pos2::ZERO);
    let c = cfg(0, " Hz");
    let mut inner = f64_row(&v, &s, &c);
    let mut f = |ui: &mut egui::Ui| {
        let mut sa = egui::ScrollArea::vertical()
            .id_salt("scrolled")
            .max_height(250.0);
        if first.get() {
            sa = sa.vertical_scroll_offset(400.0);
            first.set(false);
        }
        let out = sa.show(ui, |ui| {
            for i in 0..30 {
                ui.label(format!("before {i}"));
            }
            inner(ui);
            for i in 0..60 {
                let r = ui.label(format!("after {i}"));
                if i == 2 {
                    label.set(r.rect.center());
                }
            }
        });
        offset.set(out.state.clamped_offset().y);
    };
    h.frames(3, &mut f);
    let off0 = offset.get();
    assert!(off0 > 100.0, "scrolled: {off0}");
    let r = s.borrow().rect.unwrap();
    assert!(
        r.top() > 0.0 && r.bottom() < 250.0,
        "the field is visible: {r:?}"
    );
    let p = s.borrow().at(0);
    h.move_to(p, &mut f);
    h.ev(notch(-1.0), &mut f);
    h.frames(5, &mut f);
    assert_eq!(v.get(), 200.0);
    assert_eq!(offset.get(), off0, "the panel did not scroll");
    // Off the field (a label below it, pointed at): the panel scrolls, the value stays.
    h.move_to(label.get(), &mut f);
    h.frames(8, &mut f);
    h.ev(notch(-1.0), &mut f);
    h.frames(8, &mut f);
    assert!(offset.get() > off0, "the panel scrolls off the field");
    assert_eq!(v.get(), 200.0);
}

// ------------------------------------------------------------------ keyboard while editing

/// A field of 1234.56 being edited; returns the harness, value, seen and the closure state.
struct Edit {
    h: H,
    v: Cell<f64>,
    s: RefCell<Seen>,
    c: Cfg,
    /// Arrow presses left in the input after the field (a window shortcut's view).
    leaked: Cell<usize>,
}

impl Edit {
    fn new(v0: f64, c: Cfg) -> Edit {
        Edit {
            h: H::new(),
            v: Cell::new(v0),
            s: RefCell::new(Seen::default()),
            c,
            leaked: Cell::new(0),
        }
    }

    fn run(&mut self, events: Vec<Event>) {
        let (v, s, c, leaked) = (&self.v, &self.s, &self.c, &self.leaked);
        let mut inner = f64_row(v, s, c);
        let mut f = |ui: &mut egui::Ui| {
            inner(ui);
            let n = ui.input(|i| {
                i.events
                    .iter()
                    .filter(|e| {
                        matches!(
                            e,
                            Event::Key {
                                key: Key::ArrowUp | Key::ArrowDown,
                                pressed: true,
                                ..
                            }
                        )
                    })
                    .count()
            });
            leaked.set(leaked.get() + n);
        };
        self.h.frame(events, &mut f);
    }

    fn key_mod(&mut self, key: Key, m: Modifiers) {
        for pressed in [true, false] {
            self.run(vec![Event::Key {
                key,
                physical_key: None,
                pressed,
                repeat: false,
                modifiers: m,
            }]);
        }
    }

    fn key(&mut self, key: Key) {
        self.key_mod(key, Modifiers::NONE);
    }

    fn open(&mut self) {
        self.run(vec![]);
        self.run(vec![]);
        let c = self.s.borrow().rect.unwrap().center();
        self.run(vec![Event::PointerMoved(c)]);
        for pressed in [true, false] {
            self.run(vec![Event::PointerButton {
                pos: c,
                button: PointerButton::Primary,
                pressed,
                modifiers: Modifiers::NONE,
            }]);
        }
        self.run(vec![]);
        assert!(self.s.borrow().focus, "editing");
    }

    fn range(&self) -> Option<(usize, usize)> {
        let id = self.s.borrow().id.unwrap();
        TextEditState::load(&self.h.ctx, id)
            .and_then(|s| s.cursor.char_range())
            .map(|r| (r.primary.index.0, r.secondary.index.0))
    }
}

/// Up / Down at every digit of 1234.56 (Left from the finest digit), across the point; Left at
/// the first digit and Right at the last move the caret to the text's ends; Up / Down never
/// remain in the frame's input.
#[test]
fn u39t_keys_every_digit_and_the_ends() {
    let mut e = Edit::new(1234.56, cfg(2, ""));
    e.open();
    let places = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0];
    for (i, place) in places.iter().enumerate() {
        if i > 0 {
            e.key(Key::ArrowLeft);
        }
        let v0 = e.v.get();
        e.key(Key::ArrowUp);
        assert!(approx(e.v.get(), v0 + place), "{place}: {}", e.v.get());
        e.key(Key::ArrowDown);
        assert!(approx(e.v.get(), v0), "{place}: {}", e.v.get());
        if *place < 1000.0 {
            // (1234.56 − 1000 has no thousands digit left to step back.)
            e.key(Key::ArrowDown);
            assert!(approx(e.v.get(), v0 - place), "{place}: {}", e.v.get());
            e.key(Key::ArrowUp);
            assert!(approx(e.v.get(), 1234.56), "{place}: {}", e.v.get());
        }
    }
    // At the first digit: Left puts the caret at the start; Up still steps the first digit.
    e.key(Key::ArrowLeft);
    assert_eq!(e.range(), Some((0, 0)), "the caret reaches the start");
    e.key(Key::ArrowUp);
    assert!(approx(e.v.get(), 2234.56), "{}", e.v.get());
    e.key(Key::ArrowDown);
    // Right across the point: thousands → … → units → tenths.
    for _ in 0..4 {
        e.key(Key::ArrowRight);
    }
    e.key(Key::ArrowUp);
    assert!(approx(e.v.get(), 1234.66), "tenths: {}", e.v.get());
    e.key(Key::ArrowRight);
    e.key(Key::ArrowUp);
    assert!(approx(e.v.get(), 1234.67), "hundredths: {}", e.v.get());
    // At the last digit Right moves the caret to the end (7 chars).
    e.key(Key::ArrowRight);
    assert_eq!(e.range(), Some((7, 7)), "the caret reaches the end");
    assert_eq!(e.leaked.get(), 0, "Up / Down were consumed by the field");
    assert!(e.s.borrow().focus);
}

/// Carry while editing keeps the caret on the same place (999.99 → 1000.00 on the hundredths,
/// on the units); borrow below zero (0.05 − 0.1); a range clamps the step.
#[test]
fn u39t_keys_carry_borrow_and_range() {
    let mut e = Edit::new(999.99, cfg(2, ""));
    e.open();
    e.key(Key::ArrowUp);
    assert!(approx(e.v.get(), 1000.0), "{}", e.v.get());
    e.key(Key::ArrowUp);
    assert!(
        approx(e.v.get(), 1000.01),
        "still the hundredths: {}",
        e.v.get()
    );
    for _ in 0..2 {
        e.key(Key::ArrowLeft);
    }
    e.key(Key::ArrowDown);
    assert!(approx(e.v.get(), 999.01), "units: {}", e.v.get());
    e.key(Key::ArrowUp);
    assert!(approx(e.v.get(), 1000.01), "units again: {}", e.v.get());

    let mut e = Edit::new(0.05, cfg(2, ""));
    e.open();
    e.key(Key::ArrowLeft);
    e.key(Key::ArrowDown);
    assert!(approx(e.v.get(), -0.05), "{}", e.v.get());
    e.key(Key::ArrowUp);
    assert!(approx(e.v.get(), 0.05), "{}", e.v.get());

    let mut c = cfg(0, "");
    c.range = Some((0.0, 100.0));
    let mut e = Edit::new(95.0, c);
    e.open();
    e.key(Key::ArrowLeft);
    e.key(Key::ArrowUp);
    assert_eq!(e.v.get(), 100.0, "clamped at the end");
    for _ in 0..3 {
        e.key(Key::ArrowDown);
    }
    assert_eq!(e.v.get(), 70.0);
    for _ in 0..9 {
        e.key(Key::ArrowDown);
    }
    assert_eq!(e.v.get(), 0.0, "clamped at the start");
}

/// After typing, Left / Right move the caret one character (no digit jumps); Shift+arrows
/// select and change nothing.
#[test]
fn u39t_keys_after_typing_and_shift_select() {
    let mut e = Edit::new(12.5, cfg(1, ""));
    e.open();
    // The whole text is selected when the edit starts.
    assert_eq!(e.range().map(|(a, b)| (a.min(b), a.max(b))), Some((0, 4)));
    // Shift+Left selects (from the caret at the end), value unchanged.
    e.key(Key::End);
    e.key_mod(Key::ArrowLeft, Modifiers::SHIFT);
    e.key_mod(Key::ArrowLeft, Modifiers::SHIFT);
    let (a, b) = e.range().unwrap();
    assert_eq!((a.min(b), a.max(b)), (2, 4), "Shift+Left selects");
    assert_eq!(e.v.get(), 12.5);
    // Typing: replace the selection with "75" → 1275? (egui commits every keystroke.)
    e.key(Key::End);
    e.run(vec![Event::Text("3".into())]);
    assert!(approx(e.v.get(), 12.53), "typed: {}", e.v.get());
    e.key(Key::ArrowLeft);
    assert_eq!(e.range(), Some((4, 4)), "one character left after typing");
    e.key(Key::ArrowLeft);
    assert_eq!(e.range(), Some((3, 3)));
}

/// Shift+Up / Shift+Down while editing select as usual (U-39: "Shift+arrows select as usual")
/// and change nothing. They fall through to egui's own DragValue step (its
/// `count_and_consume_key(Modifiers::NONE, ..)` ignores Shift), which adds the drag speed: 12.5
/// with speed 7 becomes 19.5, neither a digit step nor a selection.
#[test]
#[ignore = "bug: Shift+Up/Down while editing a NumDrag step the value by egui's drag speed"]
fn u39t_shift_up_down_while_editing_do_not_step() {
    let mut h = H::new();
    let v = Cell::new(12.5f64);
    let s = RefCell::new(Seen::default());
    let mut f = |ui: &mut egui::Ui| {
        ui.horizontal(|ui| {
            let mut x = v.get();
            let t = format!("{x:.1}");
            add_seen(
                ui,
                NumDrag::new(&mut x).speed(7.0).fixed_decimals(1),
                &t,
                0,
                &s,
            );
            v.set(x);
        });
    };
    h.frames(2, &mut f);
    let c = s.borrow().rect.unwrap().center();
    h.click(c, &mut f);
    assert!(s.borrow().focus);
    h.key(Key::End, &mut f);
    h.key_mod(Key::ArrowUp, Modifiers::SHIFT, &mut f);
    assert_eq!(v.get(), 12.5, "Shift+Up changed the value");
    h.key_mod(Key::ArrowDown, Modifiers::SHIFT, &mut f);
    assert_eq!(v.get(), 12.5, "Shift+Down changed the value");
}

/// A mouse notch is one step (U-39) also right after a trackpad gesture over the same field:
/// the trackpad's fractional remainder (−85 points = −2 steps and −0.125) is kept in the
/// field's accumulator and eats the next opposite notch (−0.125 + 1 = 0.875: no step).
#[test]
#[ignore = "bug: a trackpad remainder swallows the next opposite mouse notch / page on the same field"]
fn u39t_notch_after_a_trackpad_gesture_is_one_step() {
    let c = cfg(0, "");
    let mut h = H::new();
    let v = Cell::new(500.0f64);
    let s = RefCell::new(Seen::default());
    let mut f = f64_row(&v, &s, &c);
    h.frames(2, &mut f);
    let p = s.borrow().at(2);
    h.move_to(p, &mut f);
    h.ev(pad(-85.0, TouchPhase::Start), &mut f);
    h.ev(pad(0.0, TouchPhase::End), &mut f);
    assert_eq!(v.get(), 498.0);
    h.ev(notch(1.0), &mut f);
    assert_eq!(v.get(), 499.0, "the notch after the gesture was lost");
    h.ev(
        wheel(
            MouseWheelUnit::Page,
            1.0,
            MouseWheelSource::Wheel,
            Modifiers::NONE,
        ),
        &mut f,
    );
    assert_eq!(v.get(), 500.0);
}

/// Enter ends the edit keeping the stepped value; Escape ends it keeping the steps already
/// applied; Tab moves the edit to the next field.
#[test]
fn u39t_keys_enter_escape_tab() {
    for end in [Key::Enter, Key::Escape] {
        let mut e = Edit::new(4.0, cfg(0, ""));
        e.open();
        e.key(Key::ArrowUp);
        assert_eq!(e.v.get(), 5.0);
        e.key(end);
        e.run(vec![]);
        assert!(!e.s.borrow().focus, "{end:?} ends the edit");
        assert_eq!(e.v.get(), 5.0, "{end:?}");
        // Up after the edit ended does nothing to the field.
        e.key(Key::ArrowUp);
        assert_eq!(e.v.get(), 5.0, "{end:?}");
    }
    // Tab: from A to B; Up then steps B.
    let mut h = H::new();
    let a = Cell::new(1.0f64);
    let b = Cell::new(7.0f64);
    let sa = RefCell::new(Seen::default());
    let sb = RefCell::new(Seen::default());
    let mut f = |ui: &mut egui::Ui| {
        ui.horizontal(|ui| {
            let mut x = a.get();
            add_seen(ui, NumDrag::new(&mut x).fixed_decimals(0), "1", 0, &sa);
            a.set(x);
            let mut y = b.get();
            add_seen(ui, NumDrag::new(&mut y).fixed_decimals(0), "7", 0, &sb);
            b.set(y);
        });
    };
    h.frames(2, &mut f);
    let c = sa.borrow().rect.unwrap().center();
    h.click(c, &mut f);
    assert!(sa.borrow().focus);
    h.key(Key::Tab, &mut f);
    h.frames(1, &mut f);
    assert!(sb.borrow().focus && !sa.borrow().focus, "Tab moves to B");
    h.key(Key::ArrowUp, &mut f);
    assert_eq!((a.get(), b.get()), (1.0, 8.0));
}

/// A suffixed / prefixed field: the keys work on the number only (the unit is not a digit).
#[test]
fn u39t_keys_with_prefix_and_suffix() {
    let mut c = cfg(1, " dB");
    c.prefix = "Top ";
    let mut e = Edit::new(-12.5, c);
    e.open();
    e.key(Key::ArrowUp);
    assert!(approx(e.v.get(), -12.4), "{}", e.v.get());
    for _ in 0..2 {
        e.key(Key::ArrowLeft);
    }
    e.key(Key::ArrowUp);
    assert!(approx(e.v.get(), -2.4), "tens: {}", e.v.get());
    // Left at the first digit: caret before the digit (after the sign), not into the prefix.
    for _ in 0..5 {
        e.key(Key::ArrowLeft);
    }
    e.key(Key::ArrowUp);
    assert!(
        approx(e.v.get(), -1.4),
        "units (the only integer digit): {}",
        e.v.get()
    );
}

// ------------------------------------------------------------------ drag option

/// Drag off: no change and no changed() also for a long drag, a drag in both directions and a
/// slow (Shift) drag; the cursor is a text cursor; the wheel and a click still work.
#[test]
fn u39t_drag_off_blocks_every_drag() {
    let mut h = H::new();
    super::set_drag_values(&h.ctx, false);
    let v = Cell::new(100.0f64);
    let s = RefCell::new(Seen::default());
    let c = cfg(0, "");
    let mut f = f64_row(&v, &s, &c);
    h.frames(2, &mut f);
    let p = s.borrow().rect.unwrap().center();
    s.borrow_mut().changed = 0;
    for dx in [200.0, -200.0, 15.0] {
        h.drag(p, dx, &mut f);
    }
    assert_eq!(v.get(), 100.0);
    assert_eq!(s.borrow().changed, 0);
    assert!(!s.borrow().focus, "a drag does not open the edit");
    h.move_to(p + vec2(0.5, 0.0), &mut f);
    assert_eq!(h.cursor, egui::CursorIcon::Text);
    // The wheel still steps.
    let q = s.borrow().at(0);
    h.move_to(q, &mut f);
    h.ev(notch(1.0), &mut f);
    assert_eq!(v.get(), 200.0);
    // Turned on again at runtime: the next drag changes the value.
    super::set_drag_values(&h.ctx, true);
    h.drag(p, 40.0, &mut f);
    assert!(v.get() > 200.0, "{}", v.get());
}

// ------------------------------------------------------------------ num_field

/// A `num_field` row; records the response rect and the number of commits.
struct Nf {
    h: H,
    v: Cell<f64>,
    changed: Cell<usize>,
    rect: Cell<Rect>,
    kind: u8,
}

impl Nf {
    fn new(v0: f64, kind: u8) -> Nf {
        Nf {
            h: H::new(),
            v: Cell::new(v0),
            changed: Cell::new(0),
            rect: Cell::new(Rect::NOTHING),
            kind,
        }
    }

    fn run(&mut self, events: Vec<Event>) {
        let (v, changed, rect, kind) = (&self.v, &self.changed, &self.rect, self.kind);
        let mut f = |ui: &mut egui::Ui| {
            let mut x = v.get();
            let fmt = |x: f64| format!("{x}");
            let (c, r) = match kind {
                // Sample rate: steps keep it positive.
                0 => num_field_valid(ui, "u39t_sr", &mut x, fmt, 110.0, false, |v| v > 0.0),
                1 => num_field_with(ui, "u39t_fl", &mut x, fmt, parse_num, 110.0, false, false),
                2 => num_field(ui, "u39t_nf", &mut x, fmt, 110.0, true),
                _ => edit_combo(ui, "u39t_ec", &mut x, fmt, 80.0, |ui, v| {
                    if ui.button("1000").clicked() {
                        *v = 1000.0;
                    }
                }),
            };
            changed.set(changed.get() + c as usize);
            rect.set(r.rect);
            v.set(x);
        };
        self.h.frame(events, &mut f);
    }

    /// Centre of digit `k` of the shown text (`text`).
    fn at(&self, text: &str, k: usize, framed: bool) -> Pos2 {
        let ctx = self.h.ctx.clone();
        let mut out = Pos2::ZERO;
        let r = self.rect.get();
        let _ = ctx.run_ui(egui::RawInput::default(), |ui| {
            let font = egui::TextStyle::Monospace.resolve(ui.style());
            let margin = if framed {
                ui.spacing().button_padding
            } else {
                egui::Vec2::ZERO
            };
            let (spans, _) = digit_spans(ui, r, text, 0, font, margin, egui::Align::Min);
            let s = spans.iter().find(|s| s.0 == k).expect("digit");
            out = pos2((s.1 + s.2) / 2.0, r.center().y);
        });
        out
    }

    fn key(&mut self, key: Key) {
        for pressed in [true, false] {
            self.run(vec![Event::Key {
                key,
                physical_key: None,
                pressed,
                repeat: false,
                modifiers: Modifiers::NONE,
            }]);
        }
    }

    fn click(&mut self, p: Pos2) {
        self.run(vec![Event::PointerMoved(p)]);
        for pressed in [true, false] {
            self.run(vec![Event::PointerButton {
                pos: p,
                button: PointerButton::Primary,
                pressed,
                modifiers: Modifiers::NONE,
            }]);
        }
        self.run(vec![]);
    }
}

/// num_field_valid (the generator's sample rate, > 0): a wheel or arrow step that would leave
/// the valid values does nothing; valid steps commit at once; typed text is not restricted.
#[test]
fn u39t_num_field_valid_blocks_steps_not_typing() {
    let mut n = Nf::new(5.0, 0);
    n.run(vec![]);
    n.run(vec![]);
    let p = n.at("5", 0, true);
    n.run(vec![Event::PointerMoved(p)]);
    n.run(vec![notch(-5.0)]);
    assert_eq!((n.v.get(), n.changed.get()), (5.0, 0), "to 0: refused");
    n.run(vec![notch(-9.0)]);
    assert_eq!((n.v.get(), n.changed.get()), (5.0, 0), "to −4: refused");
    n.run(vec![notch(-4.0)]);
    assert_eq!((n.v.get(), n.changed.get()), (1.0, 1), "to 1: fine");
    n.run(vec![notch(-1.0)]);
    assert_eq!(n.v.get(), 1.0, "1 → 0 refused");
    // While editing: Down on the units refused, Up fine.
    n.click(pos2(n.rect.get().right() - 4.0, p.y));
    n.key(Key::ArrowDown);
    assert_eq!(n.v.get(), 1.0, "arrow step to 0 refused");
    n.key(Key::ArrowUp);
    assert_eq!((n.v.get(), n.changed.get()), (2.0, 2));
    // Typing an invalid value is free (the dialog checks it).
    n.run(vec![Event::Key {
        key: Key::A,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers: Modifiers::COMMAND,
    }]);
    n.run(vec![Event::Text("-5".into())]);
    n.key(Key::Enter);
    n.run(vec![]);
    assert_eq!(n.v.get(), -5.0, "typed −5 is committed");
}

/// Frameless num_field_with: the wheel over a digit steps it (the digit spans have no
/// padding) and commits at once.
#[test]
fn u39t_num_field_frameless_wheel() {
    let mut n = Nf::new(1499.9, 1);
    n.run(vec![]);
    n.run(vec![]);
    let p = n.at("1499.9", 1, false);
    n.run(vec![Event::PointerMoved(p)]);
    n.run(vec![notch(1.0)]);
    assert!(approx(n.v.get(), 1599.9), "{}", n.v.get());
    let p = n.at("1599.9", 5, false);
    n.run(vec![Event::PointerMoved(p)]);
    n.run(vec![notch(1.0)]);
    assert!(approx(n.v.get(), 1600.0), "{}", n.v.get());
    assert_eq!(n.changed.get(), 2);
}

/// num_field (Enter only): typed text then Escape is reverted; a step while editing committed
/// at once and stays after Escape.
#[test]
fn u39t_num_field_escape_reverts_typing_not_steps() {
    let mut n = Nf::new(12.5, 2);
    n.run(vec![]);
    n.run(vec![]);
    let end = pos2(n.rect.get().right() - 4.0, n.rect.get().center().y);
    n.click(end);
    n.key(Key::End);
    n.run(vec![Event::Text("7".into())]);
    n.key(Key::Escape);
    n.run(vec![]);
    assert_eq!(
        (n.v.get(), n.changed.get()),
        (12.5, 0),
        "Escape reverts typing"
    );
    n.click(end);
    n.key(Key::ArrowUp);
    assert_eq!((n.v.get(), n.changed.get()), (12.6, 1), "committed at once");
    n.key(Key::Escape);
    n.run(vec![]);
    assert_eq!(
        (n.v.get(), n.changed.get()),
        (12.6, 1),
        "a step stays after Escape"
    );
}

/// edit_combo (WF / FSK LPF box): the wheel over its text's digit steps and commits.
#[test]
fn u39t_edit_combo_wheel() {
    let mut n = Nf::new(2400.0, 3);
    n.run(vec![]);
    n.run(vec![]);
    let r = n.rect.get();
    // The text starts at the left of the frameless field.
    let p = n.at("2400", 0, false);
    assert!(r.contains(p), "{r:?} {p:?}");
    n.run(vec![Event::PointerMoved(p)]);
    n.run(vec![notch(1.0)]);
    assert_eq!((n.v.get(), n.changed.get()), (3400.0, 1));
}

/// num_field latching: the same rule as NumDrag (a field slid under a resting pointer right
/// after a scroll elsewhere does not take the wheel).
#[test]
fn u39t_num_field_latching() {
    let mut h = H::new();
    let v = Cell::new(50.0f64);
    let space = Cell::new(0.0f32);
    let rect = Cell::new(Rect::NOTHING);
    let mut f = |ui: &mut egui::Ui| {
        ui.add_space(space.get());
        let mut x = v.get();
        let (_, r) = num_field(ui, "u39t_latch", &mut x, |x| format!("{x}"), 110.0, false);
        rect.set(r.rect);
        v.set(x);
    };
    h.frames(2, &mut f);
    let p = pos2(rect.get().left() + 8.0, rect.get().center().y + 100.0);
    h.move_to(p, &mut f);
    h.ev(notch(-1.0), &mut f);
    space.set(100.0);
    h.frames(1, &mut f);
    assert!(rect.get().contains(p));
    h.ev(notch(1.0), &mut f);
    assert_eq!(v.get(), 50.0, "not taken right after a scroll elsewhere");
    h.move_to(p + vec2(4.0, 0.0), &mut f);
    h.ev(notch(1.0), &mut f);
    assert_ne!(v.get(), 50.0, "taken after pointing");
}
