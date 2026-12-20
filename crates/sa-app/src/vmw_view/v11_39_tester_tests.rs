//! Tester, V-10 / V-11 with the one-line X limit (GitHub #39, `X_MAX_LINES` = 1):
//!
//! * pinch and Ctrl + wheel zoom-out from views zoomed in at the left edge, the middle, the
//!   right edge and at the 8-sample minimum, with the pointer anywhere, always end exactly at
//!   0…TS (bit-exact `(0.0, 1.0)`: the session then stores no X view and the reset button is
//!   off), and never further;
//! * the pan (horizontal swipe, Shift + wheel) of a zoomed view stays within 0…TS and stops
//!   exactly on both ends; at the full view it does nothing (and moves no rows);
//! * sessions saved with the old wider views (2…8 lines, shifted, past the line) open clamped
//!   into the line, keep their span where it fits, and TS, the start, As time, the row markers
//!   and the V markers' columns stay right;
//! * the zoom-out over the X scale stops at TS too; a double-click on the X scale from a
//!   zoomed view gives back exactly 0…TS.

use super::*;
use crate::ui_kit::harness::Harness;
use eframe::egui::{Event, Modifiers, PointerButton, Pos2, pos2, vec2};
use std::time::{Duration, Instant};

const SR: f64 = 8000.0;

struct Rig {
    h: Harness,
    p: VmwPanel,
    marks: VmwMarkers,
}

impl Rig {
    fn new(p: VmwPanel) -> Rig {
        Rig {
            h: Harness::new(),
            p,
            marks: VmwMarkers::default(),
        }
    }

    fn frame(&mut self, ev: Vec<Event>) {
        let (p, m) = (&mut self.p, self.marks);
        self.h.frame(ev, &mut |ui| {
            let _ = p.ui(ui, None, m, true);
        });
    }

    fn settle(&mut self) {
        let t0 = Instant::now();
        loop {
            self.frame(Vec::new());
            let shown = self.p.raster.as_ref().map(|r| r.key);
            if self.p.is_settled() && shown.is_some() && shown == self.p.view_key {
                break;
            }
            assert!(t0.elapsed() < Duration::from_secs(60), "raster job");
            std::thread::sleep(Duration::from_millis(2));
        }
        self.frame(Vec::new());
    }

    fn rect(&self) -> egui::Rect {
        self.p.raster_rect()
    }

    fn wheel(&mut self, at: Pos2, d: egui::Vec2, mods: Modifiers) {
        self.frame(vec![
            Event::ModifiersChanged(mods),
            Event::PointerMoved(at),
            Event::MouseWheel {
                unit: egui::MouseWheelUnit::Point,
                delta: d,
                phase: egui::TouchPhase::Move,
                source: egui::MouseWheelSource::Unknown,
                modifiers: mods,
            },
        ]);
        for _ in 0..12 {
            self.frame(vec![Event::PointerMoved(at)]);
        }
        self.frame(vec![Event::ModifiersChanged(Modifiers::NONE)]);
    }

    fn pinch(&mut self, at: Pos2, z: f32) {
        self.frame(vec![Event::PointerMoved(at), Event::Zoom(z)]);
    }

    fn double_click(&mut self, p: Pos2) {
        for _ in 0..10 {
            self.frame(vec![Event::PointerMoved(p)]);
        }
        for _ in 0..2 {
            for pressed in [true, false] {
                self.frame(vec![Event::PointerButton {
                    pos: p,
                    button: PointerButton::Primary,
                    pressed,
                    modifiers: Modifiers::NONE,
                }]);
            }
        }
        self.frame(Vec::new());
    }
}

/// 10 s of a square wave, TS 10 ms (80 samples a line, 1000 lines).
fn panel(start: f64) -> VmwPanel {
    let x: Vec<f32> = (0..80_000).map(|k| ((k / 7) % 2) as f32).collect();
    let s = Signal::new(x.into(), SR, "t");
    VmwPanel::new(1, &s, 0, Some(0.01), start)
}

/// Zoomed-in views to start from: left edge, middle, right edge, the 8-sample minimum
/// (0.1 line at 80 samples a line), a view ending one ulp short of the line.
const ZOOMED: [(f64, f64); 6] = [
    (0.0, 0.25),
    (0.4, 0.2),
    (0.75, 0.25),
    (0.5, 0.1),
    (0.9, 0.1),
    (0.123_456_789, 0.876_543_21),
];

/// One zoom step through the panel's gesture code (`apply_wheel`, what a pinch / Ctrl + wheel
/// frame calls) without drawing: no raster job per step.
fn zoom_step(r: &mut Rig, x: f32, z: f64) {
    let rect = r.rect();
    let dur = r.p.len as f64 / r.p.sr;
    let w = VmwWheel {
        pan_x: 0.0,
        pan_y: 0.0,
        zoom_x: z,
        zoom_y: 1.0,
    };
    r.p.apply_wheel(w, pos2(x, rect.center().y), rect, dur);
}

#[test]
fn zoom_out_from_any_zoomed_view_stops_exactly_at_one_line() {
    let mut r = Rig::new(panel(0.0));
    r.settle();
    let rect = r.rect();
    let anchors = [
        rect.left() + 1.0,
        rect.center().x,
        rect.right() - 1.0,
        rect.left() + rect.width() * 0.8,
    ];
    let y = rect.center().y;
    for &(a, w) in &ZOOMED {
        for &x in &anchors {
            // Zoom out in big, small and tiny steps.
            for step in [0.5f64, 0.97, 0.01] {
                r.p.set_x_view(a, w);
                let (a0, w0) = r.p.x_view();
                assert!(
                    (a0 - a).abs() < 1e-12 && (w0 - w).abs() < 1e-12,
                    "start view"
                );
                for _ in 0..200 {
                    zoom_step(&mut r, x, step);
                    let (lo, sp) = r.p.x_view();
                    assert!(
                        lo >= 0.0 && sp <= 1.0 && lo + sp <= 1.0 + 1e-12,
                        "{lo} {sp} from ({a}, {w}) at x {x} step {step}"
                    );
                    if (lo, sp) == (0.0, 1.0) {
                        break;
                    }
                }
                assert_eq!(
                    r.p.x_view(),
                    (0.0, 1.0),
                    "zoom-out from ({a}, {w}) at x {x} step {step}: exactly 0…TS"
                );
                zoom_step(&mut r, x, 0.1);
                assert_eq!(r.p.x_view(), (0.0, 1.0), "no further");
                assert_eq!(r.p.session_state().x_view, None, "full view not stored");
            }
            // The real gestures: pinch frames and Ctrl + wheel, the raster settled after each.
            r.p.set_x_view(a, w);
            for _ in 0..40 {
                r.pinch(pos2(x, y), 0.5);
                r.settle();
                if r.p.x_view() == (0.0, 1.0) {
                    break;
                }
            }
            assert_eq!(r.p.x_view(), (0.0, 1.0), "pinch from ({a}, {w}) at x {x}");
            r.pinch(pos2(x, y), 0.5);
            assert_eq!(r.p.x_view(), (0.0, 1.0));
            r.p.set_x_view(a, w);
            for _ in 0..40 {
                r.wheel(pos2(x, y), vec2(0.0, -400.0), Modifiers::CTRL);
                r.settle();
                if r.p.x_view() == (0.0, 1.0) {
                    break;
                }
            }
            assert_eq!(
                r.p.x_view(),
                (0.0, 1.0),
                "Ctrl + wheel from ({a}, {w}) at x {x}"
            );
        }
    }
    // The X scale reads 0…TS with the TS label on the right edge, nothing past it.
    r.settle();
    let xt = r.p.scale_ticks()[0].clone();
    assert!(
        xt.iter().all(|k| !k.label.contains("2 TS")),
        "no second line"
    );
    let ts = xt.iter().find(|k| k.label == "TS").expect("TS label");
    assert!((ts.pos - r.rect().right()).abs() < 0.5);
    assert!(xt.iter().all(|k| k.pos <= r.rect().right() + 0.5));
}

#[test]
fn pan_stays_within_the_line_and_does_nothing_at_the_full_view() {
    let start = 0.0037;
    let mut r = Rig::new(panel(start));
    r.settle();
    let c = r.rect().center();
    // Full view: a horizontal swipe and Shift + wheel either way leave it and the rows alone.
    for d in [
        vec2(-3000.0, 0.0),
        vec2(3000.0, 0.0),
        vec2(0.0, 3000.0),
        vec2(0.0, -3000.0),
    ] {
        for m in [Modifiers::NONE, Modifiers::SHIFT] {
            if m == Modifiers::NONE && d.x == 0.0 {
                continue; // a plain vertical wheel pans the rows (tested elsewhere)
            }
            r.wheel(c, d, m);
            assert_eq!(r.p.x_view(), (0.0, 1.0), "{d:?} {m:?}");
            assert_eq!(r.p.start(), start, "{d:?} {m:?}: rows not moved");
        }
    }
    // Zoomed: pan to both ends with a swipe and with Shift + wheel; exactly on the ends, the
    // span kept.
    for m in [Modifiers::NONE, Modifiers::SHIFT] {
        for &(a, w) in &ZOOMED[..5] {
            r.p.set_x_view(a, w);
            let (right, left) = if m == Modifiers::SHIFT {
                (vec2(0.0, -2500.0), vec2(0.0, 2500.0))
            } else {
                (vec2(-2500.0, 0.0), vec2(2500.0, 0.0))
            };
            for _ in 0..20 {
                r.wheel(c, right, m);
                r.settle();
            }
            let (lo, sp) = r.p.x_view();
            assert!((sp - w).abs() < 1e-12, "{m:?} span kept: {sp} vs {w}");
            assert!(
                (lo + sp - 1.0).abs() < 1e-12 && lo + sp <= 1.0,
                "{m:?} from ({a}, {w}): right end at TS, got {lo} + {sp}"
            );
            for _ in 0..20 {
                r.wheel(c, left, m);
                r.settle();
            }
            let (lo, sp) = r.p.x_view();
            assert_eq!(lo, 0.0, "{m:?} from ({a}, {w}): left end at 0");
            assert!((sp - w).abs() < 1e-12);
            assert_eq!(r.p.start(), start, "rows not moved by the X pan");
        }
    }
}

#[test]
fn old_wide_session_views_open_clamped_with_ts_markers_and_as_time_right() {
    let start = 0.002;
    let mut r = Rig::new(panel(start));
    r.p.as_time = true;
    r.p.mult = 2;
    r.p.set_row_markers(Some((0.25, 0.5)));
    r.settle();
    let base = r.p.session_state();
    // Saved by 0.13.x: X views of 2 … 8 lines, shifted, partly or wholly past the line.
    let cases: [((f64, f64), (f64, f64)); 9] = [
        ((0.0, 8.0), (0.0, 1.0)),
        ((0.0, 2.0), (0.0, 1.0)),
        ((3.0, 4.0), (0.0, 1.0)),
        ((0.5, 1.0), (0.0, 1.0)),
        // Below the 8-sample minimum (0.1 line): widened to it.
        ((7.9, 0.05), (0.9, 0.1)),
        ((0.95, 0.5), (0.5, 0.5)),
        ((1.0, 0.25), (0.75, 0.25)),
        ((-2.0, 0.3), (0.0, 0.3)),
        ((0.2, 1.0 + 1e-9), (0.0, 1.0)),
    ];
    for (saved, want) in cases {
        let st = VmwState {
            x_view: Some(saved),
            ..base
        };
        let mut q = Rig::new(panel(0.0));
        q.p.restore_session(&st);
        let (a, w) = q.p.x_view();
        assert!(
            (a - want.0).abs() < 1e-12 && (w - want.1).abs() < 1e-12 && a + w <= 1.0,
            "{saved:?} → ({a}, {w}), want {want:?}"
        );
        if want == (0.0, 1.0) {
            assert_eq!((a, w), (0.0, 1.0), "{saved:?}: exactly the full view");
            assert_eq!(
                q.p.session_state().x_view,
                None,
                "{saved:?}: saved as default"
            );
        }
        // TS, the start, As time and the row markers come back unchanged.
        assert_eq!(q.p.period(), r.p.period(), "{saved:?}: TS");
        assert_eq!(q.p.start(), start, "{saved:?}: start");
        assert_eq!(q.p.as_time(), r.p.as_time(), "{saved:?}: As time");
        assert_eq!(q.p.row_markers(), Some((0.25, 0.5)));
        q.settle();
        // A V marker at 0.3 of a line from the row start: one ▼, at 0.3 of the full view.
        if (a, w) == (0.0, 1.0) {
            let rect = q.rect();
            let pos = (start + 0.3 * 0.01) * SR;
            let xs = q.p.marker_xs(pos, rect);
            assert_eq!(xs.len(), 1, "{saved:?}: one copy");
            assert!((xs[0] - (rect.left() + 0.3 * rect.width())).abs() < 0.01);
        }
    }
}

#[test]
fn zoom_out_over_the_x_scale_and_double_click_reset() {
    let mut r = Rig::new(panel(0.0));
    r.settle();
    let rect = r.rect();
    let xs = pos2(
        rect.left() + rect.width() * 0.7,
        rect.bottom() + crate::scales::AXIS_H / 2.0,
    );
    r.p.set_x_view(0.6, 0.15);
    for _ in 0..40 {
        r.pinch(xs, 0.6);
        r.settle();
    }
    assert_eq!(r.p.x_view(), (0.0, 1.0), "over the X scale: stops at TS");
    r.p.set_x_view(0.6, 0.15);
    r.frame(Vec::new());
    r.double_click(xs);
    assert_eq!(r.p.x_view(), (0.0, 1.0), "double-click: exactly 0…TS");
}

/// Stress (tester repro of a stack overflow in a rayon worker): pinch frames from every
/// zoomed view and anchor without waiting for the raster — each frame a new view. Before the
/// fix every frame cancelled the raster job and started another at once, the cancelled ones
/// still running on rayon's pool, and the workers nested the piled-up jobs' tasks until a
/// stack overflowed. Now a new raster job waits for the cancelled one to end.
#[test]
fn pinch_bursts_without_settling_run_one_raster_job_at_a_time() {
    let mut r = Rig::new(panel(0.0));
    r.settle();
    let rect = r.rect();
    let y = rect.center().y;
    let anchors = [rect.left() + 1.0, rect.center().x, rect.right() - 1.0];
    for &(a, w) in &ZOOMED {
        for &x in &anchors {
            for step in [0.5f32, 0.97, 0.01] {
                r.p.set_x_view(a, w);
                for _ in 0..200 {
                    r.pinch(pos2(x, y), step);
                    assert!(
                        !(r.p.job.is_some() && r.p.stale_job.is_some()),
                        "two raster jobs at once"
                    );
                    if r.p.x_view() == (0.0, 1.0) {
                        break;
                    }
                }
                assert_eq!(r.p.x_view(), (0.0, 1.0));
            }
        }
    }
    r.settle();
    assert_eq!(r.p.raster.as_ref().map(|x| x.key), r.p.view_key);
}
