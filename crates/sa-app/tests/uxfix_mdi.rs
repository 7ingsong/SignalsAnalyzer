//! QA of the inner (MDI) windows (G-3): Maximize fills the content area and follows its
//! resize, Restore returns the previous rectangle (and it stays there), Close, Tile/Cascade
//! geometry. Driven through a headless `egui::Context`. `sa-app` is a binary crate, so the
//! module is included by path.

#[allow(dead_code)]
#[path = "../src/icon_style.rs"]
mod icon_style;
#[allow(dead_code, missing_debug_implementations)]
#[path = "../src/mdi.rs"]
mod mdi;

use eframe::egui::{self, Id, Rect, RichText, pos2, vec2};
use mdi::{Mdi, cascade_rects, tile_rects};

const SCREEN: Rect = Rect {
    min: egui::Pos2 { x: 0.0, y: 0.0 },
    max: egui::Pos2 {
        x: 1600.0,
        y: 1000.0,
    },
};

struct Harness {
    ctx: egui::Context,
    mdi: Mdi,
    open: bool,
    id: Id,
    default_rect: Rect,
}

impl Harness {
    fn new() -> Self {
        Harness {
            ctx: egui::Context::default(),
            mdi: Mdi::default(),
            open: true,
            id: Id::unique("doc-window"),
            default_rect: Rect::from_min_size(pos2(100.0, 120.0), vec2(500.0, 350.0)),
        }
    }

    /// Run one frame; returns the window rectangle (None if closed).
    fn frame(&mut self, area: Rect) -> Option<Rect> {
        let mut out = None;
        let input = egui::RawInput {
            screen_rect: Some(SCREEN),
            ..Default::default()
        };
        let (mdi, open, id, dr) = (&mut self.mdi, &mut self.open, self.id, self.default_rect);
        let mut full = self.ctx.run_pass(input, |ctx| {
            let r = mdi.show(
                ctx,
                id,
                RichText::new("Signal 1"),
                open,
                dr,
                [200.0, 150.0],
                area,
                false,
                |ui| {
                    ui.label("content");
                    // Like the sonogram: take all the room offered.
                    ui.allocate_space(ui.available_size());
                },
            );
            out = r.map(|r| r.response.rect);
        });
        full.textures_delta.clear();
        out
    }

    /// Run a few frames (egui settles sizes over a couple of passes).
    fn settle(&mut self, area: Rect) -> Rect {
        let mut r = None;
        for _ in 0..4 {
            r = self.frame(area);
        }
        r.expect("window not shown")
    }
}

fn close(a: Rect, b: Rect, tol: f32) -> bool {
    (a.min - b.min).length() <= tol && (a.max - b.max).length() <= tol
}

#[test]
fn maximize_follows_area_and_restore_returns() {
    let mut h = Harness::new();
    let area = Rect::from_min_max(pos2(0.0, 30.0), pos2(1600.0, 900.0));
    let normal = h.settle(area);
    assert!(
        (normal.min - h.default_rect.min).length() < 2.0,
        "normal {normal:?} vs default {:?}",
        h.default_rect
    );

    h.mdi.toggle(h.id);
    assert!(h.mdi.is_maximized(h.id));
    let max = h.settle(area);
    assert!(
        close(max, area.shrink(1.0), 1.5),
        "max {max:?} vs area {area:?}"
    );

    // The parent (content area) grows and shrinks: the maximized window follows.
    let bigger = Rect::from_min_max(pos2(0.0, 30.0), pos2(1600.0, 980.0));
    let r = h.settle(bigger);
    assert!(close(r, bigger.shrink(1.0), 1.5), "{r:?} vs {bigger:?}");
    let smaller = Rect::from_min_max(pos2(0.0, 30.0), pos2(900.0, 600.0));
    let r = h.settle(smaller);
    assert!(close(r, smaller.shrink(1.0), 1.5), "{r:?} vs {smaller:?}");

    // Restore: the rectangle before maximizing, and it stays there in later frames.
    h.mdi.toggle(h.id);
    assert!(!h.mdi.is_maximized(h.id));
    let first = h.frame(area).unwrap();
    assert!(
        close(first, normal, 2.0),
        "restored {first:?} vs {normal:?}"
    );
    let later = h.settle(area);
    assert!(
        close(later, normal, 2.0),
        "restored rect drifted: {later:?} vs {normal:?}"
    );
}

#[test]
fn second_maximize_after_restore() {
    let mut h = Harness::new();
    let area = Rect::from_min_max(pos2(0.0, 30.0), pos2(1600.0, 900.0));
    let normal = h.settle(area);
    for it in 0..3 {
        h.mdi.toggle(h.id);
        let m = h.settle(area);
        assert!(close(m, area.shrink(1.0), 1.5), "{m:?}");
        h.mdi.toggle(h.id);
        let r = h.settle(area);
        assert!(close(r, normal, 2.0), "cycle {it}: {r:?} vs {normal:?}");
    }
}

#[test]
fn closed_window_is_not_shown_and_forgotten() {
    let mut h = Harness::new();
    let area = Rect::from_min_max(pos2(0.0, 30.0), pos2(1600.0, 900.0));
    h.settle(area);
    h.mdi.toggle(h.id);
    h.open = false;
    assert!(h.frame(area).is_none());
    h.mdi.forget(h.id);
    assert!(!h.mdi.is_maximized(h.id));
    // Toggle of a never-shown window: maximized with a default restore rect, no panic.
    let mut m = Mdi::default();
    let id = Id::unique("never");
    m.toggle(id);
    assert!(m.is_maximized(id));
    m.toggle(id);
    assert!(!m.is_maximized(id));
}

#[test]
fn tile_and_cascade_cover_area() {
    let area = Rect::from_min_size(pos2(0.0, 30.0), vec2(1500.0, 900.0));
    for n in 1..=12 {
        let t = tile_rects(n, area);
        assert_eq!(t.len(), n);
        for (i, a) in t.iter().enumerate() {
            assert!(area.contains_rect(*a), "n={n} {a:?}");
            assert!(a.width() > 50.0 && a.height() > 50.0, "n={n} {a:?}");
            for b in &t[i + 1..] {
                assert!(!a.intersects(*b), "n={n} {a:?} {b:?}");
            }
        }
        let c = cascade_rects(n, area);
        assert_eq!(c.len(), n);
        assert!(c.iter().all(|r| area.contains_rect(*r)), "n={n}");
    }
    // Tiny area: no panic, no negative sizes.
    let tiny = Rect::from_min_size(pos2(0.0, 0.0), vec2(20.0, 10.0));
    for r in cascade_rects(5, tiny)
        .into_iter()
        .chain(tile_rects(5, tiny))
    {
        assert!(r.width() >= 0.0 && r.height() >= 0.0, "{r:?}");
    }
    // Tile restores maximized windows.
    let mut m = Mdi::default();
    let ids = [Id::unique(1), Id::unique(2), Id::unique(3)];
    m.toggle(ids[1]);
    m.cascade(&ids, area);
    assert!(ids.iter().all(|i| !m.is_maximized(*i)));
}
