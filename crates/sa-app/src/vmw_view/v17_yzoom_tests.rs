//! Follow-up of #36 (V-17 / V-11): the Y zoom is never zoomed out past the whole record at
//! the raster's current height, but that clamp is applied when drawing and mapping
//! ([`VmwPanel::y_zoom`]), not stored. Opening and closing the `More ▾` panel or resizing the
//! window changes the raster's height; afterwards the user's zoom comes back and a raster
//! zoomed out over the whole record fills the raster's height again.

use super::*;
use eframe::egui::{Event, Modifiers, Pos2, RawInput, Rect, vec2};
use std::time::{Duration, Instant};

const SR: f64 = 4000.0;
/// Line time: 10 samples, 100 s of record = 40 000 rows (far more than any raster's pixel
/// rows: a few points less height already merges more rows).
const TS: f64 = 0.0025;
const SECS: f64 = 100.0;

struct Rig {
    ctx: egui::Context,
    time: f64,
    p: VmwPanel,
    /// Window size (points).
    size: egui::Vec2,
}

impl Rig {
    fn new() -> Rig {
        let n = (SECS * SR) as usize;
        let x: Vec<f32> = (0..n).map(|k| ((k / 7) % 2) as f32).collect();
        let s = Signal::new(x.into(), SR, "keyed");
        let mut r = Rig {
            ctx: egui::Context::default(),
            time: 0.0,
            p: VmwPanel::new(1, &s, 0, Some(TS), 0.0),
            size: vec2(1400.0, 900.0),
        };
        r.settle();
        r
    }

    fn frame(&mut self, events: Vec<Event>) {
        self.time += 0.05;
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, self.size)),
            time: Some(self.time),
            events,
            ..Default::default()
        };
        let p = &mut self.p;
        let out = self.ctx.run_ui(input, |ui| {
            p.ui(ui, None, VmwMarkers::default(), false);
        });
        out.drop_without_applying_deltas();
    }

    fn settle(&mut self) {
        let t0 = Instant::now();
        loop {
            self.frame(Vec::new());
            if self.p.is_settled() {
                break;
            }
            assert!(t0.elapsed() < Duration::from_secs(30), "raster job");
            std::thread::sleep(Duration::from_millis(2));
        }
        self.frame(Vec::new());
    }

    /// Alt + wheel out over the raster until the whole record is shown.
    fn zoom_all_out(&mut self) {
        let c = self.p.raster_rect().center();
        for _ in 0..30 {
            let m = Modifiers::ALT;
            self.frame(vec![
                Event::ModifiersChanged(m),
                Event::PointerMoved(c),
                Event::MouseWheel {
                    unit: egui::MouseWheelUnit::Point,
                    delta: vec2(0.0, -3000.0),
                    phase: egui::TouchPhase::Move,
                    source: egui::MouseWheelSource::Unknown,
                    modifiers: m,
                },
            ]);
            for _ in 0..4 {
                self.frame(vec![Event::PointerMoved(c)]);
            }
            self.frame(vec![Event::ModifiersChanged(Modifiers::NONE)]);
        }
        self.settle();
    }

    fn h(&self) -> f32 {
        self.p.raster_rect().height()
    }

    /// Fully zoomed out at the current raster height: the whole record in it, with the fewest
    /// merged rows (it fills the height), and the raster built that way.
    fn assert_whole_record_fills(&self, what: &str) {
        let h = self.h();
        let want = self.p.y_min(SECS, h);
        assert_eq!(
            self.p.y_zoom(),
            want,
            "{what}: Y zoom at the whole record in {h} px"
        );
        let m = self.p.merge();
        let rows = (h / self.p.tex_row_h()) as usize;
        let covered = rows as f64 * f64::from(m) * TS;
        assert!(
            covered >= SECS,
            "{what}: whole record ({covered} s in {h} px)"
        );
        // One merge fewer would not hold it: the record fills the raster's height.
        assert!(
            f64::from(h) * f64::from(m - 1) * TS < SECS + TS,
            "{what}: fills the height (merge {m}, {h} px)"
        );
        let ras = self.p.raster.as_ref().expect("a raster");
        assert_eq!(
            ras.key.merge, m,
            "{what}: the raster is built with that merge"
        );
    }
}

/// More opened, then closed: zoomed out over the whole record with the panel open (a shorter
/// raster), the raster gets the full height back once it closes — and back the panel's
/// zoom once it opens again (no ratchet).
#[test]
fn more_open_close_keeps_the_zoom() {
    let mut r = Rig::new();
    let h_full = r.h();
    // Zoomed out with More closed.
    r.zoom_all_out();
    r.assert_whole_record_fills("More closed");
    let z_full = r.p.y_zoom();
    // More open: a shorter raster.
    r.p.apply_kv("more", "1");
    r.settle();
    let h_more = r.h();
    assert!(
        h_more < h_full,
        "the More panel takes height ({h_more} vs {h_full})"
    );
    // Zoomed out over the whole record in the shorter raster.
    r.zoom_all_out();
    r.assert_whole_record_fills("More open");
    let z_more = r.p.y_zoom();
    assert!(z_more < z_full, "more rows merge in the shorter raster");
    // Closed: the full height again, the whole record fills it.
    r.p.apply_kv("more", "0");
    r.settle();
    assert_eq!(r.h(), h_full);
    r.assert_whole_record_fills("More closed again");
    assert_eq!(r.p.y_zoom(), z_full);
    // Open again: the zoom of the shorter raster comes back (it was not raised for good).
    r.p.apply_kv("more", "1");
    r.settle();
    assert_eq!(r.h(), h_more);
    r.assert_whole_record_fills("More open again");
    assert_eq!(r.p.y_zoom(), z_more);
}

/// The window shrunk, then grown back (and the other way round): the user's zoom stays, a
/// raster zoomed out over the whole record fills each height.
#[test]
fn window_shrink_grow_keeps_the_zoom() {
    let mut r = Rig::new();
    let big = r.size;
    let small = vec2(big.x, 500.0);
    // Zoomed out in the small window.
    r.size = small;
    r.settle();
    let h_small = r.h();
    r.zoom_all_out();
    r.assert_whole_record_fills("small window");
    let z_small = r.p.y_zoom();
    // Grown: the clamp follows the height (no zooming out past the whole record).
    r.size = big;
    r.settle();
    assert!(r.h() > h_small);
    r.assert_whole_record_fills("grown");
    assert!(r.p.y_zoom() > z_small);
    // Shrunk back: the small window's zoom again.
    r.size = small;
    r.settle();
    assert_eq!(r.h(), h_small);
    r.assert_whole_record_fills("shrunk back");
    assert_eq!(r.p.y_zoom(), z_small);
    // The session keeps the user's zoom, not the clamp of one height.
    let st = r.p.session_state();
    assert_eq!(st.y_zoom, Some(z_small));
    // Zoom: full reset goes to the preset from any of them (V-16).
    r.size = big;
    r.settle();
    r.p.full_reset();
    r.settle();
    assert_eq!((r.p.yzoom, r.p.y_zoom(), r.p.merge()), (2.0, 2.0, 1));
}

/// A zoom in (≥ 1 px per row) is never touched by the clamp, whatever the height.
#[test]
fn zoom_in_is_not_clamped() {
    let mut r = Rig::new();
    r.p.apply_kv("yzoom", "5");
    for hgt in [300.0, 900.0, 400.0] {
        r.size = vec2(1400.0, hgt);
        r.settle();
        assert_eq!((r.p.yzoom, r.p.y_zoom(), r.p.row_h()), (5.0, 5.0, 5.0));
    }
}
