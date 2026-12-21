//! Tester's U-39 (GitHub #47) tests of the OFDM Channels tab through real egui events (the
//! window of `o33t_tester_tests`: HF-modem-like OFDM at +0.8 Hz, Auto chain done):
//!
//! * Virtual shift (a NumDrag): a wheel step on a digit is a committed edit (it becomes the
//!   typed reference at once); Up / Down while editing are not, until the focus leaves; Options
//!   ▸ Drag to change values off: a drag on it changes nothing and makes no reference.
//! * The keys of a focused field never reach the tab's shortcuts (←/→ channels, Home/End,
//!   PgUp/PgDn), and do when no field has the focus.
//! * Symbol: the wheel over the NumDrag box steps its digit once (no O-8 double step from the
//!   slider row), the wheel over the slider steps one symbol, PgUp/PgDn and ←/→ on the focused
//!   slider still step.

use super::o33t_tester_tests::{H, window};
use super::*;
use egui::{Event, Modifiers, MouseWheelSource, MouseWheelUnit, PointerButton, TouchPhase};

fn notch(lines: f32) -> Event {
    Event::MouseWheel {
        unit: MouseWheelUnit::Line,
        delta: Vec2::new(0.0, lines),
        phase: TouchPhase::Move,
        source: MouseWheelSource::Wheel,
        modifiers: Modifiers::NONE,
    }
}

/// Wheel `lines` at `p` (pointer moved there first, more than 3 points), then settle.
fn wheel_at(h: &mut H, p: Pos2, lines: f32) {
    h.time += 1.0;
    h.frame(vec![Event::PointerMoved(p + Vec2::new(-6.0, 0.0))]);
    h.frame(vec![Event::PointerMoved(p)]);
    h.frame(vec![notch(lines)]);
    h.frames(2);
}

/// The rect of the spin button (NumDrag) inside `area`, the leftmost.
fn spin_in(h: &H, area: Rect) -> Rect {
    h.nodes
        .iter()
        .filter(|n| n.role == egui::Role::SpinButton && area.contains(n.rect.center()))
        .min_by(|a, b| a.rect.min.x.total_cmp(&b.rect.min.x))
        .unwrap_or_else(|| panic!("no spin button in {area:?}"))
        .rect
}

fn focused(h: &H) -> bool {
    h.ctx.memory(|m| m.focused().is_some())
}

/// Virtual shift: wheel = committed (typed reference at once); Up while editing = committed
/// only when the focus leaves; drag off = nothing.
#[test]
fn u39t_virtual_shift_wheel_and_keys_commit_rules() {
    let mut h = window();
    let before = h.w.chp.unwrap().offset_hz;
    assert_eq!(h.w.typed_ref, None);
    // The wheel over the field's last digit (its right end, the suffix takes the nearest).
    let f = h.shift_field();
    wheel_at(&mut h, Pos2::new(f.right() - 3.0, f.center().y), 1.0);
    let after = h.w.chp.unwrap().offset_hz;
    let step = after - before;
    assert!(step > 0.0 && step <= 1.0 + 1e-12, "{before} -> {after}");
    let place = 10f64.powf(step.log10().round());
    assert!((step - place).abs() < 1e-9, "a decimal place: {step}");
    assert_eq!(
        h.w.typed_ref,
        Some(after),
        "a wheel step is a committed edit"
    );
    assert!(!focused(&h), "the wheel does not open the edit");
    // Down on the same digit: back, the reference follows.
    let f = h.shift_field();
    wheel_at(&mut h, Pos2::new(f.right() - 3.0, f.center().y), -1.0);
    let back = h.w.chp.unwrap().offset_hz;
    assert!((back - before).abs() < 1e-9, "{back} vs {before}");
    // `before` is the analysed shift: stepping back to it makes no new reference.
    h.press("Use ADP's");
    assert_eq!(h.w.typed_ref, None);

    // Up while editing: no reference while the field has the focus; Tab commits it.
    let f = h.shift_field();
    h.click(f.center());
    assert!(focused(&h), "editing");
    let v0 = h.w.chp.unwrap().offset_hz;
    h.key(egui::Key::ArrowUp, Modifiers::NONE);
    h.frames(1);
    let v1 = h.w.chp.unwrap().offset_hz;
    assert!(v1 > v0, "Up steps: {v0} -> {v1}");
    assert_eq!(h.w.typed_ref, None, "not committed while editing");
    h.key(egui::Key::Tab, Modifiers::NONE);
    h.frames(2);
    assert_eq!(h.w.typed_ref, Some(v1), "committed when the focus leaves");
    h.press("Use ADP's");
    assert_eq!(h.w.typed_ref, None);

    // Drag off: a drag on the field changes nothing, no reference, no edit.
    crate::ui_kit::set_drag_values(&h.ctx, false);
    h.frames(1);
    let v0 = h.w.chp.unwrap().offset_hz;
    let f = h.shift_field();
    let p0 = f.center();
    h.time += 1.0;
    h.frame(vec![Event::PointerMoved(p0)]);
    h.frame(vec![Event::PointerButton {
        pos: p0,
        button: PointerButton::Primary,
        pressed: true,
        modifiers: Modifiers::NONE,
    }]);
    for k in 1..=10 {
        h.frame(vec![Event::PointerMoved(
            p0 + Vec2::new(8.0 * k as f32, 0.0),
        )]);
    }
    h.frame(vec![Event::PointerButton {
        pos: p0 + Vec2::new(80.0, 0.0),
        button: PointerButton::Primary,
        pressed: false,
        modifiers: Modifiers::NONE,
    }]);
    h.frames(2);
    assert_eq!(h.w.chp.unwrap().offset_hz, v0, "drag off: no change");
    assert_eq!(h.w.typed_ref, None, "drag off: no reference");
    assert!(!focused(&h), "a drag does not open the edit");
    // The wheel still works with drag off.
    let f = h.shift_field();
    wheel_at(&mut h, Pos2::new(f.right() - 3.0, f.center().y), 1.0);
    assert!(h.w.chp.unwrap().offset_hz > v0);
    assert_eq!(h.w.typed_ref, Some(h.w.chp.unwrap().offset_hz));
}

/// Keys of a focused field stay with it (no channel / symbol shortcut sees them); with no
/// focus, the same keys select channels and step symbols. The Symbol box: the wheel steps its
/// digit once (not also the slider row's O-8 stepping); the slider: one symbol per notch;
/// PgUp/PgDn; ←/→ on the focused slider.
#[test]
fn u39t_keys_and_symbol_wheel_in_the_channels_tab() {
    let mut h = window();
    let a = h.w.ch.clone().unwrap();
    let mid = a.channel_bins[a.channel_bins.len() / 2];
    h.w.sel_bin = Some(mid);
    h.w.cur_symbol = 5;
    h.frames(2);
    let rest = h.shift_field().center() + Vec2::new(0.0, 120.0);
    let over_tab = |h: &mut H| {
        h.time += 1.0;
        h.frame(vec![Event::PointerMoved(rest)]);
    };

    // No focus, pointer over the tab: → selects the next channel, PgDn the next symbol.
    over_tab(&mut h);
    assert!(!focused(&h));
    h.key(egui::Key::ArrowRight, Modifiers::NONE);
    let next = h.w.sel_bin;
    assert_ne!(
        next,
        Some(mid),
        "→ selects the next channel without a focus"
    );
    h.key(egui::Key::PageDown, Modifiers::NONE);
    assert_eq!(h.w.cur_symbol, 6, "PgDn steps a symbol without a focus");
    h.key(egui::Key::PageUp, Modifiers::NONE);
    assert_eq!(h.w.cur_symbol, 5);

    // The Virtual shift field has the focus: ←/→/Home/End/PgUp/PgDn stay with it.
    let f = h.shift_field();
    h.click(f.center());
    assert!(focused(&h));
    // Keep the pointer over the tab (the shortcuts need it there).
    over_tab(&mut h);
    let (bin0, sym0) = (h.w.sel_bin, h.w.cur_symbol);
    for k in [
        egui::Key::ArrowLeft,
        egui::Key::ArrowRight,
        egui::Key::ArrowLeft,
        egui::Key::Home,
        egui::Key::End,
        egui::Key::PageDown,
        egui::Key::PageUp,
        egui::Key::PageDown,
    ] {
        h.key(k, Modifiers::NONE);
        assert_eq!(
            (h.w.sel_bin, h.w.cur_symbol),
            (bin0, sym0),
            "{k:?} reached a shortcut while the field had the focus"
        );
    }
    assert!(focused(&h), "still editing");
    h.key(egui::Key::Escape, Modifiers::NONE);
    h.frames(2);
    assert!(!focused(&h));
    assert_eq!(
        h.w.typed_ref, None,
        "an edit left unchanged makes no reference"
    );

    // The Symbol box: wheel up over its last digit = +1 exactly (5 → 6), down = −1.
    h.frames(2);
    let rows = h.w.ch_rects.symbols;
    let bx = spin_in(&h, rows);
    let at = Pos2::new(bx.right() - 3.0, bx.center().y);
    wheel_at(&mut h, at, 1.0);
    assert_eq!(h.w.cur_symbol, 6, "box: one digit step, no slider step");
    wheel_at(&mut h, at, -1.0);
    assert_eq!(h.w.cur_symbol, 5);
    // A two-digit value: the tens digit (its left end).
    h.w.cur_symbol = 12;
    h.frames(2);
    let bx = spin_in(&h, h.w.ch_rects.symbols);
    wheel_at(&mut h, Pos2::new(bx.left() + 4.0, bx.center().y), 1.0);
    assert_eq!(h.w.cur_symbol, 22, "tens digit");
    h.w.cur_symbol = 5;
    h.frames(2);

    // The slider (not the box): O-8, wheel down = next symbol.
    let slider = h
        .nodes
        .iter()
        .find(|n| n.role == egui::Role::Slider && rows.contains(n.rect.center()))
        .expect("Symbol slider")
        .rect;
    wheel_at(&mut h, slider.center(), -1.0);
    assert_eq!(h.w.cur_symbol, 6, "slider: one symbol per notch");
    wheel_at(&mut h, slider.center(), 1.0);
    assert_eq!(h.w.cur_symbol, 5);

    // The focused slider: ←/→ step it; PgUp/PgDn still step.
    let sid = h.w.ch_rects.slider.expect("slider id");
    h.ctx.memory_mut(|m| m.request_focus(sid));
    h.frames(1);
    over_tab(&mut h);
    h.key(egui::Key::ArrowRight, Modifiers::NONE);
    assert_eq!(h.w.cur_symbol, 6, "→ on the focused slider");
    h.key(egui::Key::PageDown, Modifiers::NONE);
    assert_eq!(h.w.cur_symbol, 7, "PgDn with the slider focused");
    h.key(egui::Key::ArrowLeft, Modifiers::NONE);
    assert_eq!(h.w.cur_symbol, 6);
}

/// Find CT's triangle: ←/→ over the plot move the LU marker (U-14) — but not while a numeric
/// field of the panel (Symbols, Step) is being edited: U-39 "the keys are consumed by the
/// focused field (no window shortcut sees them)". The plot reads `key_pressed` with no focus
/// check, and a field leaves → at its last digit (← at its first) to its text edit (to reach
/// the end of the text), so with the pointer resting on the plot the marker moves while the
/// user edits the field.
#[test]
#[ignore = "bug: Right at the last digit (Left at the first) of a focused Find CT field also moves the triangle's LU marker"]
fn u39t_triangle_marker_keys_not_while_a_field_is_edited() {
    let mut h = window();
    h.w.tab = Tab::FindCt;
    h.w.survey = false;
    let t0 = std::time::Instant::now();
    while !(h.w.marker.is_some() && h.w.tri_cache.as_ref().is_some_and(|c| c.1.is_some())) {
        assert!(
            t0.elapsed() < std::time::Duration::from_secs(120),
            "no triangle"
        );
        h.frame(Vec::new());
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    h.frames(3);
    let r = h.w.tri_rect;
    let over = r.center();
    // Without a focus: → over the plot moves the marker (the shortcut is live).
    h.time += 1.0;
    h.frame(vec![Event::PointerMoved(over)]);
    let m0 = h.w.marker.unwrap();
    h.key(egui::Key::ArrowRight, Modifiers::NONE);
    let m1 = h.w.marker.unwrap();
    assert_ne!(m1, m0, "→ over the plot moves the marker without a focus");
    // The Symbols field (the rightmost spin button just above the plot).
    let sym = h
        .nodes
        .iter()
        .filter(|n| {
            n.role == egui::Role::SpinButton
                && n.rect.center().y < r.top()
                && n.rect.center().y > r.top() - 80.0
                && n.rect.center().x > r.left() - 10.0
        })
        .max_by(|a, b| a.rect.min.x.total_cmp(&b.rect.min.x))
        .expect("Symbols field")
        .rect;
    h.click(sym.center());
    assert!(focused(&h), "editing Symbols");
    let n0 = h.w.tri_symbols;
    // The pointer rests on the plot while the user types / steps in the field.
    h.frame(vec![Event::PointerMoved(over)]);
    let m1 = h.w.marker.unwrap();
    h.key(egui::Key::ArrowUp, Modifiers::NONE);
    assert_eq!(h.w.tri_symbols, n0 + 1, "Up steps the field's last digit");
    h.key(egui::Key::ArrowRight, Modifiers::NONE);
    assert!(focused(&h));
    assert_eq!(
        h.w.marker.unwrap(),
        m1,
        "→ at the field's last digit moved the marker"
    );
    h.key(egui::Key::ArrowLeft, Modifiers::NONE);
    h.key(egui::Key::ArrowLeft, Modifiers::NONE);
    assert_eq!(
        h.w.marker.unwrap(),
        m1,
        "← at the field's first digit moved the marker"
    );
}
