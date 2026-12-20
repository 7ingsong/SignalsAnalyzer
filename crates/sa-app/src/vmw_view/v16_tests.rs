//! V-16 (GitHub issue #24): a double-click in the VMW raster hides / shows the window's
//! markers (U-2, as in every plot) while a double-click on a scale still resets only that
//! axis (V-11); `Zoom: full reset` brings X back to 0…TS and Y to the `Y scale` preset.
//! Panel tests; the WF window's part (V / H markers, Undo, sessions) is in
//! `app/v16_tests.rs`.

use super::*;
use crate::ui_kit::harness::Harness;
use eframe::egui::{Event, Modifiers, PointerButton, Pos2, pos2, vec2};
use std::time::{Duration, Instant};

const SR: f64 = 8000.0;

fn keyed(n: usize) -> Signal {
    let x: Vec<f32> = (0..n)
        .map(|k| if (k / 100) % 3 == 0 { 1.0 } else { -1.0 })
        .collect();
    Signal::new(x.into(), SR, "keyed")
}

fn btn(pos: Pos2, pressed: bool, modifiers: Modifiers) -> Event {
    Event::PointerButton {
        pos,
        button: PointerButton::Primary,
        pressed,
        modifiers,
    }
}

struct Rig {
    h: Harness,
    p: VmwPanel,
    dt: Option<f64>,
    marks: VmwMarkers,
    /// Frames whose output asked to toggle the markers.
    toggles: usize,
    /// A frame reported a new marker drag.
    new_markers: bool,
}

impl Rig {
    fn new(p: VmwPanel) -> Rig {
        let h = Harness::new();
        crate::tour::set_active(&h.ctx, true);
        Rig {
            h,
            p,
            dt: None,
            marks: VmwMarkers::default(),
            toggles: 0,
            new_markers: false,
        }
    }

    fn frame(&mut self, ev: Vec<Event>) {
        let (p, dt, m) = (&mut self.p, self.dt, self.marks);
        let mut o = VmwOut::default();
        self.h.frame(ev, &mut |ui| {
            o = p.ui(ui, dt, m, true);
        });
        self.toggles += usize::from(o.toggle_markers);
        self.new_markers |= o.new_markers;
    }

    fn settle(&mut self) {
        let t0 = Instant::now();
        loop {
            self.frame(Vec::new());
            let shown = self.p.raster.as_ref().map(|r| r.key);
            if self.p.is_settled()
                && shown.is_some()
                && shown == self.p.view_key
                && self.p.tex_key.map(|k| k.0) == shown
            {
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

    fn double_click(&mut self, p: Pos2) {
        // A pause first: no triple click with an earlier click.
        for _ in 0..10 {
            self.frame(vec![Event::PointerMoved(p)]);
        }
        for _ in 0..2 {
            self.frame(vec![btn(p, true, Modifiers::NONE)]);
            self.frame(vec![btn(p, false, Modifiers::NONE)]);
        }
        self.frame(Vec::new());
    }

    fn click(&mut self, p: Pos2) {
        for _ in 0..10 {
            self.frame(vec![Event::PointerMoved(p)]);
        }
        self.frame(vec![btn(p, true, Modifiers::NONE)]);
        self.frame(vec![btn(p, false, Modifiers::NONE)]);
        self.frame(Vec::new());
    }

    fn drag(&mut self, a: Pos2, z: Pos2, mods: Modifiers) {
        self.frame(vec![Event::ModifiersChanged(mods), Event::PointerMoved(a)]);
        self.frame(vec![btn(a, true, mods)]);
        for k in 1..=6 {
            self.frame(vec![Event::PointerMoved(a + (z - a) * (k as f32 / 6.0))]);
        }
        self.frame(vec![btn(z, false, mods)]);
        self.frame(vec![Event::ModifiersChanged(Modifiers::NONE)]);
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

    fn reset_button(&self) -> Pos2 {
        crate::tour::find_anchor(&self.h.ctx, "vmw:zoom_reset", None)
            .expect("the Zoom: full reset button")
            .center()
    }
}

/// A double-click in the raster asks the WF window to toggle the markers (one request per
/// double-click, the view untouched); a double-click on a scale resets only that axis and
/// toggles nothing.
#[test]
fn v16_double_click_raster_toggles_scales_reset_one_axis() {
    let mut r = Rig::new(VmwPanel::new(1, &keyed(80_000), 0, Some(0.05), 0.0));
    r.p.set_y_scale(3);
    r.settle();
    r.p.set_x_view(0.3, 0.2);
    r.p.yzoom = 7.0;
    r.frame(Vec::new());
    let rect = r.rect();
    r.double_click(rect.center());
    assert_eq!(r.toggles, 1, "one toggle request");
    assert_eq!(
        r.p.x_view(),
        (0.3, 0.2),
        "the raster's double-click keeps X"
    );
    assert_eq!(r.p.yzoom, 7.0, "… and Y");
    r.double_click(rect.center() + vec2(40.0, 20.0));
    assert_eq!(r.toggles, 2, "the next one: back on");
    // The X scale: X only, no toggle.
    let xs = pos2(rect.center().x, rect.bottom() + crate::scales::AXIS_H / 2.0);
    r.double_click(xs);
    assert_eq!(r.p.x_view(), (0.0, 1.0), "X reset");
    assert_eq!(r.p.yzoom, 7.0, "Y kept");
    assert_eq!(r.toggles, 2, "a scale's double-click is no toggle");
    // The Y scale: Y only, no toggle.
    r.p.set_x_view(0.3, 0.2);
    let ys = pos2(rect.left() - crate::scales::AXIS_W / 2.0, rect.center().y);
    r.double_click(ys);
    assert_eq!(r.p.yzoom, 3.0, "Y reset to the preset");
    assert_eq!(r.p.x_view(), (0.3, 0.2), "X kept");
    assert_eq!(r.toggles, 2);
    // A single click is no toggle either.
    r.click(rect.center());
    assert_eq!(r.toggles, 2);
}

/// `Zoom: full reset` after zooming and panning both axes: X = 0…TS, Y = the current
/// `Y scale` preset; the rows' position (bottom scroll bar), TS and the strobe step stay.
#[test]
fn v16_zoom_reset_button_restores_x_and_the_y_preset() {
    let ts = 0.01;
    let mut r = Rig::new(VmwPanel::new(1, &keyed(80_000), 0, Some(ts), 0.5));
    r.p.set_y_scale(4);
    r.p.apply_kv("step", "2");
    r.settle();
    let rect = r.rect();
    let c = rect.center();
    // Pinch zooms X, Shift + wheel pans it, Alt + wheel zooms Y, the wheel pans the rows.
    r.frame(vec![Event::PointerMoved(c), Event::Zoom(3.0)]);
    r.wheel(c, vec2(-300.0, 0.0), Modifiers::NONE);
    r.wheel(c, vec2(0.0, 600.0), Modifiers::ALT);
    r.wheel(c, vec2(0.0, -200.0), Modifiers::NONE);
    r.settle();
    let (a, w) = r.p.x_view();
    assert!(w < 0.5 && a > 0.0, "X zoomed and panned: {a} {w}");
    assert!(r.p.yzoom > 4.0, "Y zoomed: {}", r.p.yzoom);
    let (start, step, ts0) = (r.p.start(), r.p.step(), r.p.period());
    r.click(r.reset_button());
    assert_eq!(r.p.x_view(), (0.0, 1.0), "X = 0…TS");
    assert_eq!(r.p.yzoom, 4.0, "Y = the Y scale - 4 preset");
    assert_eq!(r.p.row_h(), 4.0);
    assert_eq!(r.p.start(), start, "the rows stay");
    assert_eq!(r.p.step(), step, "the strobe step stays");
    assert_eq!(r.p.period(), ts0, "TS stays");
    assert_eq!(r.toggles, 0, "the button toggles no markers");
    // Zoomed out below one pixel per row (merged rows): back to the preset too.
    // (Strobe step 1: 1000 rows, more than the raster's pixel rows.)
    r.p.apply_kv("step", "1");
    r.p.set_y_scale(2);
    for _ in 0..20 {
        r.wheel(c, vec2(0.0, -2000.0), Modifiers::ALT);
    }
    r.settle();
    assert!(r.p.merge() > 1, "rows merged");
    r.p.set_x_view(0.4, 0.3);
    r.click(r.reset_button());
    r.settle();
    assert_eq!(r.p.merge(), 1);
    assert_eq!(r.p.yzoom, 2.0);
    assert_eq!(r.p.x_view(), (0.0, 1.0));
    // Nothing zoomed: the button is still there and changes nothing.
    r.click(r.reset_button());
    assert_eq!((r.p.x_view(), r.p.yzoom), ((0.0, 1.0), 2.0));
}

/// The panel's part of the toggle: the row markers go to the stash and come back; As time
/// stays on while the WF holds the V markers hidden and works again with them (TS
/// unchanged), while markers gone otherwise (or hidden ones dropped) still switch it off; a
/// new marker drag empties the stash.
#[test]
fn v16_row_marker_stash_and_as_time() {
    let mut r = Rig::new(VmwPanel::new(1, &keyed(80_000), 0, Some(0.025), 0.0));
    let rows = (0.5, 0.75);
    r.p.set_row_markers(Some(rows));
    r.dt = Some(0.0125);
    r.marks = VmwMarkers {
        span: Some((0.0, 100.0)),
        samples: Some((0, 100)),
        locked: None,
    };
    r.settle();
    r.p.set_as_time(true, r.dt);
    r.frame(Vec::new());
    assert_eq!(r.p.as_time(), (true, 2), "TS = 2 × dT, bound");
    let ts = r.p.period();
    // Hide (the WF clears the V markers in the same frame and holds them hidden).
    r.p.hide_markers();
    r.p.set_v_hidden(true);
    r.dt = None;
    r.marks = VmwMarkers::default();
    r.settle();
    assert_eq!(r.p.row_markers(), None, "row markers hidden");
    assert!(r.p.as_time().0, "As time kept while hidden");
    // Show.
    r.p.show_markers();
    r.p.set_v_hidden(false);
    r.dt = Some(0.0125);
    r.marks = VmwMarkers {
        span: Some((0.0, 100.0)),
        samples: Some((0, 100)),
        locked: None,
    };
    r.settle();
    assert_eq!(r.p.row_markers(), Some(rows), "row markers back");
    assert_eq!(r.p.as_time(), (true, 2), "As time works again");
    assert_eq!(r.p.period(), ts, "TS unchanged");
    // Hidden again, then the hidden markers are dropped (a new drag): As time off.
    r.p.set_v_hidden(true);
    r.dt = None;
    r.marks = VmwMarkers::default();
    r.frame(Vec::new());
    assert!(r.p.as_time().0, "hidden: kept");
    r.p.set_v_hidden(false);
    r.frame(Vec::new());
    assert!(!r.p.as_time().0, "dropped: As time off");
    r.p.set_as_time(true, Some(0.0125));
    r.dt = Some(0.0125);
    r.marks = VmwMarkers {
        span: Some((0.0, 100.0)),
        samples: Some((0, 100)),
        locked: None,
    };
    r.frame(Vec::new());
    assert!(r.p.as_time().0);
    // A second show brings nothing (the stash is empty).
    r.p.set_row_markers(None);
    r.p.show_markers();
    assert_eq!(r.p.row_markers(), None);
    // The V markers gone otherwise (not hidden): As time off, as before V-16.
    r.dt = None;
    r.marks = VmwMarkers::default();
    r.frame(Vec::new());
    assert!(!r.p.as_time().0, "no markers: As time off");
    // Hidden row markers, then a new pair by Shift + drag: the old pair does not come back.
    r.p.set_row_markers(Some(rows));
    r.p.hide_markers();
    r.settle();
    let rect = r.rect();
    r.new_markers = false;
    r.drag(
        pos2(rect.center().x, rect.top() + 20.0),
        pos2(rect.center().x, rect.top() + 80.0),
        Modifiers::SHIFT,
    );
    assert!(r.new_markers, "the drag reported new markers");
    let new = r.p.row_markers().expect("a new pair");
    assert_ne!(new, rows);
    r.p.hide_markers();
    assert_eq!(r.p.row_markers(), None);
    r.p.show_markers();
    assert_eq!(
        r.p.row_markers(),
        Some(new),
        "the new pair, not the old one"
    );
}
