//! QA of the V/H marker drag state machine (M-1): each of the four lines grabbed alone,
//! dragging past the opposite line, new V / H / V×H pairs, axes, hit zone, double-click
//! toggle, I/Q negative frequencies. `sa-app` is a binary crate, so the module is included
//! by path.

#[allow(dead_code, missing_debug_implementations)]
#[path = "../src/markers.rs"]
mod markers;

use markers::{
    Button, Drag, Line, LinePos, Mods, PICK_PX, Zone, begin, clear_or_restore, hit_test, update,
};
use sa_core::Selection;

const NONE: Mods = Mods {
    shift: false,
    command: false,
};
const SHIFT: Mods = Mods {
    shift: true,
    command: false,
};
const CMD: Mods = Mods {
    shift: false,
    command: true,
};

fn sel() -> Selection {
    Selection::default()
        .with_time(1000, 2000)
        .with_freq(-300.0, 500.0)
}

/// Simulate press at (s0, f0) on `hit`, move through `path`, return the final selection.
#[allow(clippy::too_many_arguments)]
fn drag(
    start: Selection,
    zone: Zone,
    hit: Option<Line>,
    b: Button,
    m: Mods,
    s0: usize,
    f0: f64,
    path: &[(usize, f64)],
) -> Selection {
    let d = begin(&start, zone, hit, b, m, s0, f0);
    let mut cur = start;
    for &(s, f) in path {
        // `update` always starts from the selection at press time + the drag.
        cur = update(d, cur, s, f);
    }
    cur
}

#[test]
fn each_line_independently_and_past_the_opposite() {
    let s = sel();
    // VStart: right line stays at 2000, also when dragged past it.
    let r = drag(
        s,
        Zone::Plot,
        Some(Line::VStart),
        Button::Primary,
        NONE,
        1000,
        0.0,
        &[(1500, 0.0), (2600, 0.0)],
    );
    assert_eq!(r.time, Some((2000, 2600)));
    assert_eq!(r.freq, s.freq);
    // VEnd: left line stays at 1000, dragged past it to 400.
    let r = drag(
        s,
        Zone::Plot,
        Some(Line::VEnd),
        Button::Primary,
        NONE,
        2000,
        0.0,
        &[(1200, 0.0), (400, 0.0)],
    );
    assert_eq!(r.time, Some((400, 1000)));
    assert_eq!(r.freq, s.freq);
    // HLo: the upper line stays at 500 (also past it).
    let r = drag(
        s,
        Zone::Plot,
        Some(Line::HLo),
        Button::Primary,
        NONE,
        0,
        -300.0,
        &[(0, 0.0), (0, 800.0)],
    );
    assert_eq!(r.freq, Some((500.0, 800.0)));
    assert_eq!(r.time, s.time);
    // HHi: the lower line stays at −300 (past it into more negative frequencies).
    let r = drag(
        s,
        Zone::Plot,
        Some(Line::HHi),
        Button::Primary,
        NONE,
        0,
        500.0,
        &[(0, -100.0), (0, -900.0)],
    );
    assert_eq!(r.freq, Some((-900.0, -300.0)));
    assert_eq!(r.time, s.time);
    // Modifiers / right button do not matter when a line is grabbed.
    for (b, m) in [
        (Button::Primary, SHIFT),
        (Button::Primary, CMD),
        (Button::Secondary, NONE),
    ] {
        let d = begin(&s, Zone::Plot, Some(Line::VEnd), b, m, 2000, 0.0);
        assert_eq!(d, Drag::V(1000), "{b:?} {m:?}");
        let d = begin(&s, Zone::Plot, Some(Line::HLo), b, m, 0, -300.0);
        assert_eq!(d, Drag::H(500.0), "{b:?} {m:?}");
    }
}

#[test]
fn new_pairs() {
    let empty = Selection::default();
    // Left drag: the V × H rectangle (both pairs in one motion).
    let r = drag(
        empty,
        Zone::Plot,
        None,
        Button::Primary,
        NONE,
        300,
        10.0,
        &[(100, 99.0)],
    );
    assert_eq!((r.time, r.freq), (Some((100, 300)), Some((10.0, 99.0))));
    // A horizontal left drag: new V pair, H untouched (None).
    let r = drag(
        empty,
        Zone::Plot,
        None,
        Button::Primary,
        NONE,
        300,
        10.0,
        &[(100, 10.0)],
    );
    assert_eq!((r.time, r.freq), (Some((100, 300)), None));
    // Shift-drag / right-drag: new H pair, keeps existing V.
    let base = Selection::default().with_time(5, 50);
    for (b, m) in [(Button::Primary, SHIFT), (Button::Secondary, NONE)] {
        let r = drag(base, Zone::Plot, None, b, m, 7, -2000.0, &[(9, -500.0)]);
        assert_eq!(r.time, Some((5, 50)), "{b:?}");
        assert_eq!(r.freq, Some((-2000.0, -500.0)), "{b:?}");
    }
    // Cmd-drag: V × H rectangle, any direction, across 0 Hz.
    let r = drag(
        empty,
        Zone::Plot,
        None,
        Button::Primary,
        CMD,
        900,
        1200.0,
        &[(100, -800.0)],
    );
    assert_eq!((r.time, r.freq), (Some((100, 900)), Some((-800.0, 1200.0))));
    // Cmd wins over Shift.
    assert!(matches!(
        begin(
            &empty,
            Zone::Plot,
            None,
            Button::Primary,
            Mods {
                shift: true,
                command: true
            },
            1,
            1.0
        ),
        Drag::Rect { .. }
    ));
    // Right-drag + Cmd: still H (right button = H pair).
    assert_eq!(
        begin(&empty, Zone::Plot, None, Button::Secondary, CMD, 1, 1.0),
        Drag::H(1.0)
    );
    // A new V pair replaces the old one but keeps H.
    let r = drag(
        sel(),
        Zone::Plot,
        None,
        Button::Primary,
        NONE,
        5000,
        0.0,
        &[(7000, 0.0)],
    );
    assert_eq!((r.time, r.freq), (Some((5000, 7000)), sel().freq));
    // Zero-length drag: no zero-size selection.
    let r = drag(
        empty,
        Zone::Plot,
        None,
        Button::Primary,
        NONE,
        42,
        0.0,
        &[(42, 0.0)],
    );
    assert_eq!(r, empty);
}

#[test]
fn axes_middle_and_pan() {
    let s = sel();
    // Axes ignore the hit line and modifiers.
    assert_eq!(
        begin(
            &s,
            Zone::FreqAxis,
            Some(Line::VStart),
            Button::Primary,
            CMD,
            3,
            -7.0
        ),
        Drag::H(-7.0)
    );
    assert_eq!(
        begin(
            &s,
            Zone::TimeAxis,
            Some(Line::HHi),
            Button::Secondary,
            SHIFT,
            3,
            7.0
        ),
        Drag::V(3)
    );
    // Middle-drag in the plot pans and never changes the selection.
    let d = begin(&s, Zone::Plot, None, Button::Middle, CMD, 0, 0.0);
    assert_eq!(d, Drag::Pan);
    assert_eq!(update(d, s, 99, 99.0), s);
    assert_eq!(update(Drag::Thumb(0.5), s, 99, 99.0), s);
}

#[test]
fn hit_zone() {
    // I/Q view: H lines at y (screen) for negative and positive frequencies; y grows down.
    let pos = LinePos {
        v: Some((100.0, 300.0)),
        h: Some((600.0, 200.0)),
    };
    // Exactly at the pick distance: hit; just beyond: miss.
    assert_eq!(
        hit_test(&pos, 100.0 + PICK_PX, 400.0, PICK_PX),
        Some(Line::VStart)
    );
    assert_eq!(hit_test(&pos, 100.0 + PICK_PX + 0.01, 400.0, PICK_PX), None);
    assert_eq!(
        hit_test(&pos, 300.0 - PICK_PX, 400.0, PICK_PX),
        Some(Line::VEnd)
    );
    assert_eq!(
        hit_test(&pos, 200.0, 600.0 - PICK_PX, PICK_PX),
        Some(Line::HLo)
    );
    assert_eq!(
        hit_test(&pos, 200.0, 200.0 + PICK_PX, PICK_PX),
        Some(Line::HHi)
    );
    assert_eq!(hit_test(&pos, 200.0, 400.0, PICK_PX), None);
    // Only V or only H markers.
    let v_only = LinePos { v: pos.v, h: None };
    assert_eq!(hit_test(&v_only, 200.0, 600.0, PICK_PX), None);
    let h_only = LinePos { v: None, h: pos.h };
    assert_eq!(hit_test(&h_only, 100.0, 600.0, PICK_PX), Some(Line::HLo));
    // Coincident V lines (zero-length interval): one of them is picked, and dragging it
    // keeps the other end fixed either way.
    let coincident = LinePos {
        v: Some((150.0, 150.0)),
        h: None,
    };
    let l = hit_test(&coincident, 151.0, 0.0, PICK_PX).unwrap();
    assert!(l.is_v());
    let s = Selection::default().with_time(500, 500);
    let r = update(
        begin(&s, Zone::Plot, Some(l), Button::Primary, NONE, 500, 0.0),
        s,
        800,
        0.0,
    );
    assert_eq!(r.time, Some((500, 800)));
    // Non-finite pointer: no hit, no panic.
    assert_eq!(hit_test(&pos, f32::NAN, f32::NAN, PICK_PX), None);
}

/// One window's double-click (U-2 for a single window is M-1's toggle): off, back on.
fn toggle(s: &mut Selection, stash: &mut Vec<((), Selection)>) {
    for (_, n) in clear_or_restore(&[((), *s)], stash) {
        *s = n;
    }
}

#[test]
fn double_click_toggle() {
    let mut s = sel();
    let mut stash = Vec::new();
    toggle(&mut s, &mut stash);
    assert_eq!(s, Selection::default());
    toggle(&mut s, &mut stash);
    assert_eq!(s, sel());
    // Only H markers.
    let mut h = Selection::default().with_freq(-1.0, 1.0);
    let mut stash = Vec::new();
    toggle(&mut h, &mut stash);
    assert_eq!(h, Selection::default());
    toggle(&mut h, &mut stash);
    assert_eq!(h.freq, Some((-1.0, 1.0)));
    // Off, then a new selection, then double-click: the new one goes off and comes back.
    let mut s = sel();
    let mut stash = Vec::new();
    toggle(&mut s, &mut stash);
    s = s.with_time(7, 8);
    toggle(&mut s, &mut stash);
    toggle(&mut s, &mut stash);
    assert_eq!(s.time, Some((7, 8)));
    assert_eq!(s.freq, None);
}
