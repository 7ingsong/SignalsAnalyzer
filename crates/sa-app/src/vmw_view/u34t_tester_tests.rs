//! Tester's tests of U-34 in the VMW raster: the doubled ▼ (V markers, top band) and ▶ (row
//! markers, left band) overlap in the top-left corner. A ▼ in reach wins there (as in the
//! sonogram's corner); past the ▼'s reach, or below its 20 pt band, the ▶ / the row pair
//! takes the press — checked on the drag a real press starts.

use super::*;
use crate::ui_kit::harness::Harness;
use eframe::egui::{Event, Modifiers, PointerButton, Pos2, pos2};
use std::time::{Duration, Instant};

const SR: f64 = 8000.0;
const TS: f64 = 0.01;
/// Row markers on rows 0 and 5 (10 pt rows: y = top + 5 and top + 55).
const ROWS: (f64, f64) = (0.0, 5.0 * TS);

fn keyed(n: usize) -> Signal {
    let x: Vec<f32> = (0..n)
        .map(|k| if (k / 100) % 3 == 0 { 1.0 } else { -1.0 })
        .collect();
    Signal::new(x.into(), SR, "keyed")
}

struct Rig {
    h: Harness,
    p: VmwPanel,
    marks: VmwMarkers,
}

impl Rig {
    fn frame(&mut self, ev: Vec<Event>) {
        let (p, m) = (&mut self.p, self.marks);
        self.h.frame(ev, &mut |ui| {
            p.ui(ui, None, m, true);
        });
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

    /// Row markers back on rows 0 and 5, then a press at `p` and a 12 pt move down: the
    /// drags the press started, then the release.
    fn grab(&mut self, p: Pos2) -> (Option<DragKind>, Option<RowDrag>) {
        self.p.set_row_markers(Some(ROWS));
        let btn = |pressed| Event::PointerButton {
            pos: p,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        };
        for _ in 0..4 {
            self.frame(Vec::new());
        }
        self.frame(vec![Event::PointerMoved(p)]);
        self.frame(vec![btn(true)]);
        for k in 1..=4 {
            self.frame(vec![Event::PointerMoved(
                p + egui::vec2(0.0, 3.0 * k as f32),
            )]);
        }
        let got = (self.p.mdrag.map(|d| d.kind), self.p.rdrag);
        let q = p + egui::vec2(0.0, 12.0);
        self.frame(vec![Event::PointerButton {
            pos: q,
            button: PointerButton::Primary,
            pressed: false,
            modifiers: Modifiers::NONE,
        }]);
        for _ in 0..4 {
            self.frame(Vec::new());
        }
        got
    }
}

#[test]
fn corner_v_triangle_wins_over_row_triangle() {
    // Options ▸ Cursor marks ▸ Large (the doubled triangles).
    marker_tri::set_mark_size(marker_tri::MarkSize::Large);
    let s = keyed(80_000);
    let ts = TS;
    let mut p = VmwPanel::new(1, &s, 0, Some(ts), 0.0);
    p.set_y_scale(10);
    // V markers at sample 0 (column 0 = the raster's left edge) and half a line later.
    let b = 0.5 * ts * SR;
    let marks = VmwMarkers {
        span: Some((0.0, b)),
        samples: Some((0, b as usize)),
        locked: None,
    };
    let mut r = Rig {
        h: Harness::new(),
        p,
        marks,
    };
    r.settle();
    r.p.set_row_markers(Some(ROWS));
    r.frame(Vec::new());
    let rect = r.p.raster_rect();
    let (l, t) = (rect.left(), rect.top());
    let band = marker_tri::marker().band();
    let reach = marker_tri::marker().pick();
    assert!(band >= 19.0 && reach > 12.0, "doubled: {band} {reach}");
    assert!((r.p.row_marker_y(0.0, rect) - (t + 5.0)).abs() < 0.01);

    let is_move = |k: Option<DragKind>| matches!(k, Some(DragKind::Move { .. }));
    // The corner, both triangles in reach: the ▼ (marker 0) is grabbed, no row drag.
    for q in [pos2(l + 3.0, t + 3.0), pos2(l + 3.0, t + band - 1.0)] {
        assert_eq!(r.p.hit_marker(q, rect, marks), Some((0, false)), "{q:?}");
        assert!(
            r.p.hit_row_marker(q, rect).is_some(),
            "{q:?}: ▶ in reach too"
        );
        let (m, row) = r.grab(q);
        assert!(is_move(m), "{q:?}: the ▼ wins: {m:?}");
        assert_eq!(row, None, "{q:?}");
    }
    // Right of the ▼'s reach, still in both bands and on the ▶ of row 0: that row marker.
    let q = pos2(l + reach + 2.0, t + 5.0);
    assert_eq!(r.p.hit_marker(q, rect, marks), None);
    let (m, row) = r.grab(q);
    assert_eq!(m, None, "no V drag");
    assert_eq!(row, Some(RowDrag::One(0)), "the ▶ of row 0");
    // Below the ▼ band (on the ▼'s column) between the rows: both row markers move.
    let q = pos2(l + 3.0, t + band + 1.0);
    assert_eq!(r.p.hit_marker(q, rect, marks), None);
    let (m, row) = r.grab(q);
    assert_eq!(m, None);
    assert!(matches!(row, Some(RowDrag::Both { .. })), "{row:?}");
    // The outer edge of the second ▶ (row 5) below the band: that marker alone.
    let q = pos2(l + 1.0, t + 55.0 - (reach - 0.5));
    let (m, row) = r.grab(q);
    assert_eq!(m, None);
    assert_eq!(row, Some(RowDrag::One(1)), "outer edge of the row-5 ▶");
}
