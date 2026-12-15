//! Tester's tests of U-34 in a WF window (Hz scale, histogram H markers, U-25): the doubled
//! ▶ (12 × 20 fill, ≈ 14.3 pt half height with the outline, 24 pt band) is grabbed and
//! right-clicked at its outer edge above / below its line; just outside the outer edge a
//! press is a plain plot press, and right of the ▶ band a right click fixes nothing.

use super::*;
use crate::marker_tri::{MarkSize, set_mark_size};
use crate::ui_kit::harness::Harness;
use egui::{Event, Modifiers};

const SR: f64 = 8000.0;
/// The Large ▶ (Options ▸ Cursor marks ▸ Large, set by [`Win::new`]).
const LEVEL: TriSize = MarkSize::Large.level();
const LEVELS: [f32; 4] = [1000.0, 1100.0, 1200.0, 1300.0];

/// A phase-detector-like output: 4 channels 100 Hz apart, 200 samples each, 2 s.
fn pd_signal() -> Signal {
    let v: Vec<f32> = (0..16_000usize)
        .map(|i| LEVELS[(i / 200) % 4] + ((i * 37 % 11) as f32 - 5.0) * 0.4)
        .collect();
    Signal::new(v.into(), SR, "pd")
}

struct Win {
    w: WaveView,
    s: Signal,
    sel: Selection,
    h: Harness,
}

impl Win {
    fn new() -> Win {
        set_mark_size(MarkSize::Large);
        let s = pd_signal();
        let mut w = WaveView::new(1, &s, WaveMode::Signal);
        w.hz_scale = true;
        let mut win = Win {
            w,
            s,
            sel: Selection::default(),
            h: Harness::new(),
        };
        let t0 = std::time::Instant::now();
        while !win.w.is_settled() {
            assert!(t0.elapsed().as_secs() < 30, "overview job");
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        for _ in 0..4 {
            win.frame(Vec::new());
        }
        win
    }

    fn frame(&mut self, ev: Vec<Event>) {
        let (w, sel, s) = (&mut self.w, &mut self.sel, &self.s);
        self.h.frame(ev, &mut |ui: &mut egui::Ui| {
            let _ = w.ui(ui, sel, s);
        });
    }

    fn y(&self, v: f64) -> f32 {
        self.w.last_ym.expect("a frame was drawn").y(v)
    }

    fn rect(&self) -> Rect {
        self.w.last_canvas
    }

    fn drag(&mut self, p0: Pos2, p1: Pos2, mods: Modifiers) {
        self.frame(vec![Event::ModifiersChanged(mods)]);
        let btn = |pos, pressed| Event::PointerButton {
            pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: mods,
        };
        self.frame(vec![Event::PointerMoved(p0)]);
        self.frame(vec![btn(p0, true)]);
        for k in 1..=5 {
            self.frame(vec![Event::PointerMoved(p0 + (p1 - p0) * (k as f32 / 5.0))]);
        }
        self.frame(vec![btn(p1, false)]);
        self.frame(vec![Event::ModifiersChanged(Modifiers::NONE)]);
        for _ in 0..10 {
            self.frame(Vec::new());
        }
    }

    fn right_click(&mut self, p: Pos2) {
        for _ in 0..10 {
            self.frame(Vec::new());
        }
        let (w, sel, s) = (&mut self.w, &mut self.sel, &self.s);
        self.h
            .click(p, PointerButton::Secondary, &mut |ui: &mut egui::Ui| {
                let _ = w.ui(ui, sel, s);
            });
        self.frame(Vec::new());
    }

    /// H markers at about `(lo, hi)` by a Shift-drag; returns the pair set.
    fn set_h(&mut self, lo: f64, hi: f64) -> (f64, f64) {
        let r = self.rect();
        let (x0, x1) = (r.left() + 0.5 * r.width(), r.left() + 0.53 * r.width());
        let (p0, p1) = (Pos2::new(x0, self.y(lo)), Pos2::new(x1, self.y(hi)));
        self.drag(p0, p1, Modifiers::SHIFT);
        let (a, b) = self.w.hist_markers().expect("H markers set");
        assert!((a - lo).abs() < 2.0 && (b - hi).abs() < 2.0, "{a} {b}");
        (a, b)
    }
}

#[test]
fn hist_h_marker_grabs_at_the_outer_edge_of_the_doubled_triangle() {
    let mut w = Win::new();
    let r = w.rect();
    let edge = LEVEL.outer_half() - 0.5;
    assert!(edge > 13.0 && LEVEL.band() >= 24.0, "doubled: {edge}");
    let x = r.left() + 1.0;

    // Above the upper line at the ▶'s outer edge: only the upper marker moves.
    let (lo, hi) = w.set_h(1050.0, 1250.0);
    let p = Pos2::new(x, w.y(hi) - edge);
    w.drag(p, p - Vec2::new(0.0, 30.0), Modifiers::NONE);
    let (lo2, hi2) = w.w.hist_markers().unwrap();
    assert_eq!(lo2, lo, "lower untouched");
    assert!(
        hi2 > hi + 5.0,
        "upper moved by its outer edge: {hi} → {hi2}"
    );

    // Below the lower line at the ▶'s outer edge: only the lower marker moves.
    let p = Pos2::new(x, w.y(lo2) + edge);
    w.drag(p, p + Vec2::new(0.0, 30.0), Modifiers::NONE);
    let (lo3, hi3) = w.w.hist_markers().unwrap();
    assert_eq!(hi3, hi2, "upper untouched");
    assert!(
        lo3 < lo2 - 5.0,
        "lower moved by its outer edge: {lo2} → {lo3}"
    );

    // Right click at the outer edge fixes that marker; again frees it.
    let p = Pos2::new(x, w.y(hi3) - edge);
    w.right_click(p);
    assert_eq!(w.w.hist.fixed_value(), Some(hi3), "fixed by the outer edge");
    w.right_click(p);
    assert_eq!(w.w.hist.fixed_value(), None, "freed");

    // Right of the ▶ band (at the line's height) a right click fixes no H marker.
    w.right_click(Pos2::new(r.left() + LEVEL.band() + 3.0, w.y(hi3)));
    assert_eq!(w.w.hist.fixed_value(), None, "outside the ▶ band");

    // Just outside the outer edge above the pair: a plain press, the lower marker is not
    // kept (a new pair / rectangle from the press), the upper is not dragged alone.
    let p = Pos2::new(x, w.y(hi3) - LEVEL.outer_half() - 3.0);
    w.drag(p, p - Vec2::new(-60.0, 30.0), Modifiers::NONE);
    let after = w.w.hist_markers();
    assert!(
        after.is_none_or(|(a, _)| (a - lo3).abs() > 1.0),
        "not a grab of the upper ▶: {after:?} (was {lo3} {hi3})"
    );
}
