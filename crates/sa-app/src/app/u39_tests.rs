//! U-39 (GitHub #47): numeric controls in the app, with real egui events.
//!
//! * Options ▸ Drag to change values is on at start (ticked); a real click unticks it, turns
//!   dragging off in every control and records it in the settings; a second click turns it on.
//! * In the Open a segment dialog (Start / Duration are the shared control): with the option
//!   off a drag on Start does not move the segment, with it on it does; the wheel over the
//!   units digit of Start moves it by 1 s, over its last digit by that digit's place, and the
//!   dialog does not scroll.

use super::u7_tests::{app, frame_ev, labels, pump, tmp, tree};
use super::*;
use crate::loader::{LoadOptions, SegmentAsk};
use egui::accesskit::{Role, Toggled};
use egui::{Event, Modifiers, MouseWheelSource, MouseWheelUnit, PointerButton, Pos2, TouchPhase};

fn press(a: &mut SaApp, p: Pos2, pressed: bool) {
    frame_ev(
        a,
        vec![Event::PointerButton {
            pos: p,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        }],
    );
}

fn click(a: &mut SaApp, p: Pos2) {
    frame_ev(a, vec![Event::PointerMoved(p)]);
    press(a, p, true);
    press(a, p, false);
    frame_ev(a, vec![]);
}

fn drag(a: &mut SaApp, from: Pos2, dx: f32) {
    frame_ev(a, vec![Event::PointerMoved(from)]);
    press(a, from, true);
    for i in 1..=6 {
        let p = from + egui::vec2(dx * i as f32 / 6.0, 0.0);
        frame_ev(a, vec![Event::PointerMoved(p)]);
    }
    press(a, from + egui::vec2(dx, 0.0), false);
    frame_ev(a, vec![]);
}

fn wheel(a: &mut SaApp, at: Pos2, lines: f32) {
    frame_ev(a, vec![Event::PointerMoved(at)]);
    frame_ev(
        a,
        vec![Event::MouseWheel {
            unit: MouseWheelUnit::Line,
            delta: egui::vec2(0.0, lines),
            phase: TouchPhase::Move,
            source: MouseWheelSource::Wheel,
            modifiers: Modifiers::NONE,
        }],
    );
    for _ in 0..4 {
        frame_ev(a, vec![]);
    }
}

/// The node labelled `label`: centre and toggle state.
fn item(upd: &egui::accesskit::TreeUpdate, label: &str) -> Option<(Pos2, Option<bool>)> {
    upd.nodes.iter().find_map(|(_, n)| {
        if n.label() != Some(label) {
            return None;
        }
        let b = n.bounds()?;
        Some((
            egui::pos2(((b.x0 + b.x1) / 2.0) as f32, ((b.y0 + b.y1) / 2.0) as f32),
            n.toggled().map(|t| t == Toggled::True),
        ))
    })
}

/// Open the Options menu; the Drag to change values item's centre and tick.
fn open_options(a: &mut SaApp) -> (Pos2, Option<bool>) {
    let upd = tree(a);
    if let Some(i) = item(&upd, "Drag to change values") {
        return i;
    }
    let (p, _) = item(&upd, "Options").expect("Options menu");
    click(a, p);
    let upd = tree(a);
    item(&upd, "Drag to change values").unwrap_or_else(|| panic!("no item: {:?}", labels(&upd)))
}

#[test]
fn u39_options_item_toggles_and_records() {
    let mut a = app();
    assert!(crate::ui_kit::drag_values(&a.ctx), "on at start");
    assert!(a.settings.drag_values);
    let (p, on) = open_options(&mut a);
    assert_eq!(on, Some(true), "ticked");
    click(&mut a, p);
    assert!(!crate::ui_kit::drag_values(&a.ctx));
    assert!(!a.settings.drag_values, "recorded in the settings");
    let (p, on) = open_options(&mut a);
    assert_eq!(on, Some(false), "unticked");
    click(&mut a, p);
    assert!(crate::ui_kit::drag_values(&a.ctx));
    assert!(a.settings.drag_values);
}

/// The rects of the dialog's spin buttons (Start, Duration) in tree order.
fn fields(a: &mut SaApp) -> Vec<egui::Rect> {
    let upd = tree(a);
    upd.nodes
        .iter()
        .filter(|(_, n)| n.role() == Role::SpinButton)
        .filter_map(|(_, n)| {
            let b = n.bounds()?;
            Some(egui::Rect::from_min_max(
                egui::pos2(b.x0 as f32, b.y0 as f32),
                egui::pos2(b.x1 as f32, b.y1 as f32),
            ))
        })
        .collect()
}

#[test]
fn u39_segment_fields_drag_option_and_wheel() {
    let d = tmp("u39-seg");
    let f = d.join("ten.wav");
    let x: sa_core::Samples = (0..80_000)
        .map(|i| (i as f32 * 0.013).sin() * 0.5)
        .collect::<Vec<_>>()
        .into();
    sa_io::write_wav_file(&f, &x, 8000.0, sa_io::WavSampleFormat::Float32).unwrap();
    let mut a = app();
    a.open_wav_with(f, LoadOptions::default().with_segment(SegmentAsk::Ask));
    pump(&mut a, "dialog", |a| a.segment_dialogs.len() == 1);
    a.segment_dialogs[0].pick.set_duration_secs(1.0);
    a.segment_dialogs[0].pick.set_start_secs(0.4);
    let start = |a: &SaApp| a.segment_dialogs[0].pick.seg.start;
    assert_eq!(start(&a), 3200);
    let fs = fields(&mut a);
    assert_eq!(fs.len(), 2, "Start and Duration");
    let s = fs[0];

    // Drag off: a drag on Start leaves the segment alone.
    let ctx = a.ctx.clone();
    a.choose_drag_values(&ctx, false);
    drag(&mut a, s.center(), 80.0);
    assert_eq!(start(&a), 3200, "no drag with the option off");
    // Drag on: it moves.
    a.choose_drag_values(&ctx, true);
    drag(&mut a, s.center(), 80.0);
    assert_ne!(start(&a), 3200, "a drag moves Start with the option on");
    a.segment_dialogs[0].pick.set_start_secs(0.4);
    frame_ev(&mut a, vec![]);

    // The wheel over the units digit (the first one, at the left of the field): +1 s.
    let y = s.center().y;
    wheel(&mut a, egui::pos2(s.left() + 2.0, y), 1.0);
    assert_eq!(start(&a), 3200 + 8000, "units digit: +1 s");
    // Over the last digit (right of the text): its place, a power of ten below 1 s.
    let before = start(&a);
    wheel(&mut a, egui::pos2(s.right() - 2.0, y), -1.0);
    let step = before - start(&a);
    assert!(
        step > 0 && step < 8000,
        "a fraction of a second down: {step}"
    );
    let secs = step as f64 / 8000.0;
    let p = secs.log10().round();
    assert!(
        (secs - 10f64.powf(p)).abs() < 1.0 / 8000.0,
        "the step is a decimal place: {secs} s"
    );
    let _ = std::fs::remove_dir_all(&d);
}
