//! U-29 (GitHub issue #21 "CCF pink trace"): with a CCF overlay the vertical zoom (▲▼ / ▼▲,
//! Alt + wheel) acts on the CCF trace and its right-edge scale, the signal keeps its scale; a
//! double-click on the CCF labels resets it; the back icon first clears the CCF.

use super::*;
use crate::ui_kit::harness::Harness;
use egui::{Event, Modifiers};

const SR: f64 = 8000.0;

struct Win {
    w: WaveView,
    s: Signal,
    sel: Selection,
    h: Harness,
}

impl Win {
    /// A WF window with a weak (±0.2) CCF overlay, the tour anchors on, settled.
    fn new() -> Win {
        let x: Vec<f32> = (0..16_000).map(|k| 0.7 * (k as f32 * 0.05).sin()).collect();
        let s = Signal::new(x.into(), SR, "t");
        let mut w = WaveView::new(1, &s, WaveMode::Signal);
        let vals: Vec<f32> = (0..16_000).map(|k| 0.2 * (k as f32 * 0.01).sin()).collect();
        let pyr = Pyramid::build(vals.len(), |i| vals[i]);
        w.set_ccf(Some(CcfOverlay {
            values: vals.into(),
            pyr: Arc::new(pyr),
            frag: (4000, 4400),
        }));
        let h = Harness::new();
        crate::tour::set_active(&h.ctx, true);
        let mut win = Win {
            w,
            s,
            sel: Selection::default().with_time(4000, 4400),
            h,
        };
        win.settle();
        win
    }

    fn frame(&mut self, ev: Vec<Event>) {
        let (w, sel, s) = (&mut self.w, &mut self.sel, &self.s);
        self.h.frame(ev, &mut |ui: &mut egui::Ui| {
            let _ = w.ui(ui, sel, s);
        });
    }

    fn settle(&mut self) {
        let t0 = std::time::Instant::now();
        while !self.w.is_settled() {
            assert!(t0.elapsed().as_secs() < 30, "overview job");
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        for _ in 0..4 {
            self.frame(Vec::new());
        }
    }

    fn click_anchor(&mut self, name: &str) {
        let r = crate::tour::find_anchor(&self.h.ctx, name, None).expect(name);
        let (w, sel, s) = (&mut self.w, &mut self.sel, &self.s);
        self.h.click(
            r.center(),
            PointerButton::Primary,
            &mut |ui: &mut egui::Ui| {
                let _ = w.ui(ui, sel, s);
            },
        );
        self.frame(Vec::new());
    }

    fn alt_wheel(&mut self, p: Pos2, dy: f32) {
        self.frame(vec![
            Event::ModifiersChanged(Modifiers::ALT),
            Event::PointerMoved(p),
        ]);
        self.frame(vec![Event::MouseWheel {
            unit: egui::MouseWheelUnit::Point,
            delta: Vec2::new(0.0, dy),
            phase: egui::TouchPhase::Move,
            source: egui::MouseWheelSource::Unknown,
            modifiers: Modifiers::ALT,
        }]);
        for _ in 0..30 {
            self.frame(Vec::new());
        }
        self.frame(vec![Event::ModifiersChanged(Modifiers::NONE)]);
        self.frame(Vec::new());
    }

    fn double_click(&mut self, p: Pos2) {
        let btn = |pressed| Event::PointerButton {
            pos: p,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        };
        for _ in 0..10 {
            self.frame(Vec::new());
        }
        self.frame(vec![Event::PointerMoved(p)]);
        for pressed in [true, false, true, false] {
            self.frame(vec![btn(pressed)]);
        }
        self.frame(Vec::new());
    }

    /// Screen y of CCF value `v` in the last frame.
    fn ccf_y(&self, v: f64) -> f32 {
        ccf_y(self.w.last_canvas, self.w.ccf_range(), v)
    }
}

/// ▲▼ / ▼▲ zoom the CCF (its labels follow), not the signal; without the CCF the signal.
#[test]
fn buttons_zoom_the_ccf_not_the_signal() {
    let mut w = Win::new();
    let vz = w.w.vzoom;
    assert_eq!(w.w.ccf_range(), (-1.1, 1.1));
    w.click_anchor("tool:▲▼");
    w.click_anchor("tool:▲▼");
    assert_eq!(w.w.ccf_zoom, 4.0);
    let (lo, hi) = w.w.ccf_range();
    assert!(
        (lo + 0.275).abs() < 1e-12 && (hi - 0.275).abs() < 1e-12,
        "{lo} {hi}"
    );
    assert_eq!(w.w.vzoom, vz, "the signal keeps its scale");
    // The CCF labels follow: a ±0.2 tick lies inside the plot.
    let ticks = &w.w.last_ticks[2];
    assert!(
        ticks.iter().any(|t| (t.value - 0.2).abs() < 1e-9),
        "{:?}",
        ticks.iter().map(|t| t.value).collect::<Vec<_>>()
    );
    w.click_anchor("tool:▼▲");
    assert_eq!(w.w.ccf_zoom, 2.0);
    // Below 1 it stays at the full range.
    w.click_anchor("tool:▼▲");
    w.click_anchor("tool:▼▲");
    assert_eq!(w.w.ccf_zoom, 1.0);
    assert_eq!(w.w.ccf_range(), (-1.1, 1.1));
    // Cleared: the buttons zoom the signal again.
    w.w.clear_ccf();
    w.frame(Vec::new());
    w.click_anchor("tool:▲▼");
    assert_eq!(w.w.vzoom, vz * 2.0);
    assert_eq!(w.w.ccf_zoom, 1.0);
}

/// Alt + wheel zooms the CCF at the pointer's CCF value (it stays under the pointer); the
/// signal's vzoom is unchanged.
#[test]
fn alt_wheel_zooms_the_ccf_at_the_pointer() {
    let mut w = Win::new();
    let vz = w.w.vzoom;
    let r = w.w.last_canvas;
    let p = Pos2::new(r.center().x, w.ccf_y(0.5));
    w.alt_wheel(p, 200.0);
    assert!(w.w.ccf_zoom > 1.0, "zoomed {}", w.w.ccf_zoom);
    assert_eq!(w.w.vzoom, vz);
    let y = w.ccf_y(0.5);
    assert!(
        (y - p.y).abs() < 1.5,
        "0.5 stays under the pointer: {y} vs {}",
        p.y
    );
}

/// A double-click on the CCF labels at the right edge resets the CCF to ±1 and leaves the
/// markers; elsewhere a double-click still hides the markers.
#[test]
fn double_click_on_the_ccf_scale_resets_it() {
    let mut w = Win::new();
    w.click_anchor("tool:▲▼");
    w.click_anchor("tool:▲▼");
    let r = w.w.last_canvas;
    let v = w.sel.time;
    let p = Pos2::new(r.right() - 8.0, r.center().y + 20.0);
    w.double_click(p);
    assert_eq!(w.w.ccf_zoom, 1.0);
    assert_eq!(w.w.ccf_range(), (-1.1, 1.1));
    assert_eq!(w.sel.time, v, "the markers stay");
    w.double_click(Pos2::new(r.center().x, r.center().y));
    assert_eq!(w.sel.time, None, "elsewhere the markers hide");
}

/// The back icon: with a CCF the first press only clears it (and its refinements), the next
/// one is the back action; the tooltip says which.
#[test]
fn back_icon_clears_the_ccf_first() {
    let mut w = Win::new();
    w.click_anchor("tool:▲▼");
    w.w.refined.push((4000, 0.3));
    w.click_anchor("icon:Back");
    assert!(w.w.ccf.is_none(), "cleared");
    assert!(w.w.refined.is_empty(), "refinements gone");
    assert_eq!(w.w.ccf_zoom, 1.0);
    assert!(!w.w.take_back(), "no back yet");
    w.click_anchor("icon:Back");
    assert!(w.w.take_back(), "the next press goes back");
}

/// Popup `Clear CCF` path and a new CCF start at the full range.
#[test]
fn new_ccf_starts_at_full_range() {
    let mut w = Win::new();
    w.w.ccf_zoom_by(8.0, Some(0.1));
    assert!(w.w.ccf_zoom == 8.0);
    let c = w.w.ccf.clone();
    w.w.set_ccf(c);
    assert_eq!(w.w.ccf_zoom, 1.0);
    assert_eq!(w.w.ccf_range(), (-1.1, 1.1));
    // Bad factors change nothing; the zoom is capped.
    w.w.ccf_zoom_by(f64::NAN, None);
    w.w.ccf_zoom_by(0.0, None);
    assert_eq!(w.w.ccf_zoom, 1.0);
    w.w.ccf_zoom_by(1e9, None);
    assert_eq!(w.w.ccf_zoom, 1e4);
}
