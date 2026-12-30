//! Tester's tests of the U-34 follow-up (Options ▸ Cursor marks ▸ Normal / Large) in a WF
//! window, both styles: the V markers' ▼ (drag, right-click lock / unlock, double-click
//! hide / show) and the H markers' ▶ of the histogram panel (drag, right-click fix / free),
//! at points that are on the drawn triangle only in Large; the painted geometry of each style
//! (Normal: the plain 6 × 9 ▼ / 6 × 10 ▶ of before 0.10.0; Large: 12 × 18 / 12 × 20 over an
//! outline); the style switched in the middle of a ▼ drag and of a ▶ drag.

use super::*;
use crate::marker_tri::{MarkSize, set_mark_size};
use egui::{Event, Modifiers};

const SR: f64 = 8000.0;
const LEVELS: [f32; 4] = [1000.0, 1100.0, 1200.0, 1300.0];
const V: (usize, usize) = (3000, 7000);

/// A phase-detector-like output: 4 channels 100 Hz apart, 200 samples each, 2 s.
fn pd_signal() -> Signal {
    let v: Vec<f32> = (0..16_000usize)
        .map(|i| LEVELS[(i / 200) % 4] + ((i * 37 % 11) as f32 - 5.0) * 0.4)
        .collect();
    Signal::new(v.into(), SR, "pd")
}

fn flatten(s: &egui::Shape, out: &mut Vec<egui::Shape>) {
    match s {
        egui::Shape::Vec(v) => v.iter().for_each(|s| flatten(s, out)),
        s => out.push(s.clone()),
    }
}

/// `d` (data units) is a move of `a` … `b` points (± 3 points), `unit` data units per point.
fn moved_by(d: f64, a: f64, b: f64, unit: f64) -> bool {
    d >= (a - 3.0) * unit && d <= (b + 3.0) * unit
}

/// Depths of the painted ▼ triangles whose base lies on the line `top` and whose tip is
/// within `r` points of `x`.
fn down_tris_near(shapes: &[egui::Shape], top: f32, x: f32, r: f32) -> Vec<f32> {
    shapes
        .iter()
        .filter_map(|s| match s {
            egui::Shape::Path(p) if p.points.len() == 3 => {
                let on = p.points.iter().filter(|q| (q.y - top).abs() < 0.6).count();
                let tip = p.points.iter().find(|q| q.y > top + 2.0)?;
                (on == 2 && (tip.x - x).abs() <= r).then_some(tip.y - top)
            }
            _ => None,
        })
        .collect()
}

struct Win {
    w: WaveView,
    s: Signal,
    sel: Selection,
    ctx: egui::Context,
    time: f64,
    shapes: Vec<egui::Shape>,
}

impl Win {
    fn new(size: MarkSize) -> Win {
        set_mark_size(size);
        let s = pd_signal();
        let mut w = WaveView::new(1, &s, WaveMode::Signal);
        w.hz_scale = true;
        let mut win = Win {
            w,
            s,
            sel: Selection::default(),
            ctx: egui::Context::default(),
            time: 0.0,
            shapes: Vec::new(),
        };
        let t0 = std::time::Instant::now();
        while !win.w.is_settled() {
            assert!(t0.elapsed().as_secs() < 30, "overview job");
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        win.frames(4);
        win
    }

    fn frame(&mut self, events: Vec<Event>) {
        self.time += 0.05;
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1600.0, 1000.0))),
            time: Some(self.time),
            events,
            ..Default::default()
        };
        let (w, sel, s) = (&mut self.w, &mut self.sel, &self.s);
        let out = self.ctx.run_ui(input, |ui| {
            let _ = w.ui(ui, sel, s);
        });
        let mut shapes = Vec::new();
        for c in &out.shapes {
            flatten(&c.shape, &mut shapes);
        }
        self.shapes = shapes;
        out.drop_without_applying_deltas();
    }

    fn frames(&mut self, n: usize) {
        for _ in 0..n {
            self.frame(Vec::new());
        }
    }

    fn rect(&self) -> Rect {
        self.w.last_canvas
    }

    fn y(&self, v: f64) -> f32 {
        self.w.last_ym.expect("a frame was drawn").y(v)
    }

    fn x(&self, i: f64) -> f32 {
        let v = self.w.view.expect("view");
        self.rect().left() + ((i - v.x0) / v.spp) as f32
    }

    fn btn(p: Pos2, button: PointerButton, pressed: bool, mods: Modifiers) -> Event {
        Event::PointerButton {
            pos: p,
            button,
            pressed,
            modifiers: mods,
        }
    }

    fn drag(&mut self, p0: Pos2, p1: Pos2, mods: Modifiers) {
        self.frames(10);
        self.frame(vec![Event::ModifiersChanged(mods)]);
        self.frame(vec![Event::PointerMoved(p0)]);
        self.frame(vec![Self::btn(p0, PointerButton::Primary, true, mods)]);
        for k in 1..=5 {
            self.frame(vec![Event::PointerMoved(p0 + (p1 - p0) * (k as f32 / 5.0))]);
        }
        self.frame(vec![Self::btn(p1, PointerButton::Primary, false, mods)]);
        self.frame(vec![Event::ModifiersChanged(Modifiers::NONE)]);
        self.frames(10);
    }

    fn right_click(&mut self, p: Pos2) {
        self.frames(10);
        self.frame(vec![Event::PointerMoved(p)]);
        self.frame(vec![Self::btn(
            p,
            PointerButton::Secondary,
            true,
            Modifiers::NONE,
        )]);
        self.frame(vec![Self::btn(
            p,
            PointerButton::Secondary,
            false,
            Modifiers::NONE,
        )]);
        self.frame(vec![Event::Key {
            key: egui::Key::Escape,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: Modifiers::NONE,
        }]);
        self.frames(2);
    }

    fn double_click(&mut self, p: Pos2) {
        self.frames(10);
        self.frame(vec![Event::PointerMoved(p)]);
        for pressed in [true, false, true, false] {
            self.frame(vec![Self::btn(
                p,
                PointerButton::Primary,
                pressed,
                Modifiers::NONE,
            )]);
        }
        self.frames(2);
    }

    /// The V markers at [`V`] and the H markers at about 1050 / 1250 Hz (Shift-drag).
    fn reset(&mut self) {
        self.w.set_locked(None);
        self.sel = Selection::default().with_time(V.0, V.1);
        self.w.set_h_markers([Some(1050.0), Some(1250.0)]);
        self.w.set_h_fixed(None);
        self.frames(3);
    }

    /// Fills of painted triangles with corners `pts` (±0.3 pt).
    fn tris_at(&self, pts: [Pos2; 3]) -> Vec<Color32> {
        self.shapes
            .iter()
            .filter_map(|s| match s {
                egui::Shape::Path(p)
                    if p.points.len() == 3
                        && p.points
                            .iter()
                            .zip(pts.iter())
                            .all(|(a, b)| (*a - *b).length() < 0.3) =>
                {
                    Some(p.fill)
                }
                _ => None,
            })
            .collect()
    }

    /// Painted triangles with a corner within `r` of `c`.
    fn tris_near(&self, c: Pos2, r: f32) -> usize {
        self.shapes
            .iter()
            .filter(|s| match s {
                egui::Shape::Path(p) => {
                    p.points.len() == 3 && p.points.iter().any(|q| (*q - c).length() <= r)
                }
                _ => false,
            })
            .count()
    }

    /// The ▼ of the V marker at `t` is painted in `size` (and only that).
    fn assert_v_tri(&self, t: usize, size: MarkSize, fill: Color32, what: &str) {
        let base = Pos2::new(self.x(t as f64), self.rect().top());
        let s = size.wf_marker();
        assert_eq!(
            self.tris_at(s.points(base, TriDir::Down)),
            vec![fill],
            "{what}: {size:?} ▼ fill"
        );
        match size {
            MarkSize::Normal => {
                assert_eq!(
                    self.tris_near(base + Vec2::new(0.0, 9.0), 3.0),
                    1,
                    "{what}: no outline"
                );
                let big = MarkSize::Large.wf_marker();
                assert!(self.tris_at(big.points(base, TriDir::Down)).is_empty());
            }
            MarkSize::Large => {
                assert_eq!(
                    self.tris_at(s.outer_points(base, TriDir::Down)).len(),
                    1,
                    "{what}: outline"
                );
                let small = MarkSize::Normal.wf_marker();
                assert!(self.tris_at(small.points(base, TriDir::Down)).is_empty());
            }
        }
    }

    /// The ▶ of the H marker at `v` is painted in `size`.
    fn assert_h_tri(&self, v: f64, size: MarkSize, what: &str) {
        let base = Pos2::new(self.rect().left(), self.y(v));
        let s = size.level();
        assert_eq!(
            self.tris_at(s.points(base, TriDir::Right)).len(),
            1,
            "{what}: {size:?} ▶ fill"
        );
        let outlined = self.tris_at(s.outer_points(base, TriDir::Right)).len();
        match size {
            MarkSize::Normal => {
                assert_eq!(
                    self.tris_near(base + Vec2::new(10.0, 0.0), 3.0),
                    1,
                    "{what}: no outline"
                );
            }
            MarkSize::Large => assert_eq!(outlined, 1, "{what}: outline"),
        }
    }
}

/// The V markers' ▼ in both styles: painted geometry; a drag / right click 8 pt beside the
/// line in the top band is on the ▼ only in Large; 3 pt beside it in both; a double-click
/// on the ▼ hides V and H markers, the next one shows them in the same style.
#[test]
fn wf_v_marker_both_styles() {
    for size in [MarkSize::Normal, MarkSize::Large] {
        let mut w = Win::new(size);
        w.reset();
        let r = w.rect();
        w.assert_v_tri(V.1, size, MARK_TRI, "end marker");
        w.assert_v_tri(V.0, size, MARK_TRI, "start marker");
        let spp = w.w.view.unwrap().spp;

        // Drag right by 60 pt from 8 pt beside the end marker's line, in the band.
        let p = Pos2::new(w.x(V.1 as f64) + 8.0, r.top() + 1.0);
        w.drag(p, p + Vec2::new(60.0, 0.0), Modifiers::NONE);
        let (s, e) = w.sel.time.expect("markers");
        // Moved by the drag (60 pt), or onto the pointer (68 pt).
        let grabbed = s == V.0 && moved_by(e as f64 - V.1 as f64, 60.0, 68.0, spp);
        assert_eq!(
            grabbed,
            size == MarkSize::Large,
            "{size:?}: 8 pt beside the ▼: {s} {e}"
        );
        // 3 pt beside: grabbed in both.
        w.reset();
        let p = Pos2::new(w.x(V.1 as f64) + 3.0, r.top() + 1.0);
        w.drag(p, p + Vec2::new(60.0, 0.0), Modifiers::NONE);
        let (s, e) = w.sel.time.unwrap();
        assert_eq!(s, V.0, "{size:?}");
        assert!(
            moved_by(e as f64 - V.1 as f64, 60.0, 63.0, spp),
            "{size:?}: 3 pt beside the ▼: {e}"
        );

        // Right click 8 pt beside: locks only in Large; again unlocks.
        w.reset();
        let p = Pos2::new(w.x(V.1 as f64) + 8.0, r.top() + 2.0);
        w.right_click(p);
        let locked = w.w.locked_marker();
        match size {
            MarkSize::Normal => assert_eq!(locked, None, "Normal: not on the ▼"),
            MarkSize::Large => {
                assert_eq!(locked, Some(V.1), "Large: on the drawn ▼");
                w.assert_v_tri(V.1, size, LOCKED, "locked ▼");
                w.right_click(p);
                assert_eq!(w.w.locked_marker(), None, "unlocked");
            }
        }
        let p = Pos2::new(w.x(V.1 as f64) + 3.0, r.top() + 2.0);
        w.right_click(p);
        assert_eq!(w.w.locked_marker(), Some(V.1), "{size:?}: 3 pt locks");
        w.right_click(p);
        assert_eq!(w.w.locked_marker(), None, "{size:?}: 3 pt unlocks");
        assert_eq!(w.sel.time, Some(V), "{size:?}: right clicks moved nothing");

        // Double-click on the ▼: V and H hidden; again: back, in the same style.
        w.reset();
        let p = Pos2::new(w.x(V.1 as f64), r.top() + 3.0);
        w.double_click(p);
        assert_eq!(w.sel.time, None, "{size:?}: V hidden");
        assert_eq!(w.w.hist_markers(), None, "{size:?}: H hidden");
        w.double_click(p);
        assert_eq!(w.sel.time, Some(V), "{size:?}: V back");
        assert!(w.w.hist_markers().is_some(), "{size:?}: H back");
        w.assert_v_tri(V.1, size, MARK_TRI, "after show");
    }
    set_mark_size(MarkSize::Normal);
}

/// The H markers' ▶ (histogram panel) in both styles: painted geometry; a drag 9 pt above
/// the upper line in the left band is on the ▶ only in Large; 3 pt in both; a right click
/// on the line 18 pt right of the edge (in the 24 pt Large band, past the 14 pt Normal band)
/// fixes only in Large, 3 pt above the line at the edge in both; again frees.
#[test]
fn wf_h_marker_both_styles() {
    for size in [MarkSize::Normal, MarkSize::Large] {
        let mut w = Win::new(size);
        w.reset();
        let r = w.rect();
        let (lo, hi) = w.w.hist_markers().unwrap();
        w.assert_h_tri(hi, size, "upper");
        w.assert_h_tri(lo, size, "lower");
        let upv = f64::from(w.y(1100.0) - w.y(1101.0)); // points per Hz
        for (dy, want) in [(9.0, size == MarkSize::Large), (3.0, true)] {
            w.reset();
            let p = Pos2::new(r.left() + 1.0, w.y(hi) - dy);
            w.drag(p, p - Vec2::new(0.0, 30.0), Modifiers::NONE);
            let pair = w.w.hist_markers();
            let moved = pair.is_some_and(|(a, b)| {
                (a - lo).abs() < 0.5 && moved_by(b - hi, 30.0, 30.0 + f64::from(dy), 1.0 / upv)
            });
            assert_eq!(moved, want, "{size:?}: ▶ drag {dy} pt above: {pair:?}");
        }
        // Right click on the line in the band beyond the Normal 14 pt.
        w.reset();
        w.right_click(Pos2::new(r.left() + 18.0, w.y(hi)));
        let fixed = w.w.h_fixed();
        match size {
            MarkSize::Normal => assert_eq!(fixed, None, "Normal: outside the 14 pt band"),
            MarkSize::Large => {
                assert_eq!(fixed, Some(hi), "Large: in the 24 pt band");
                w.right_click(Pos2::new(r.left() + 18.0, w.y(hi)));
                assert_eq!(w.w.h_fixed(), None, "Large: freed");
            }
        }
        let p = Pos2::new(r.left() + 1.0, w.y(hi) - 3.0);
        w.right_click(p);
        assert_eq!(w.w.h_fixed(), Some(hi), "{size:?}: 3 pt fixes");
        w.right_click(p);
        assert_eq!(w.w.h_fixed(), None, "{size:?}: 3 pt frees");
    }
    set_mark_size(MarkSize::Normal);
}

/// The style switched in the middle of a drag (▼ grabbed 10 pt beside its line in Large,
/// ▶ grabbed 10 pt above its line in Large, then Normal): the drags go on to the release,
/// the dragged triangle is repainted in Normal during the drag.
#[test]
fn wf_switch_style_mid_drag() {
    let mut w = Win::new(MarkSize::Large);
    w.reset();
    let r = w.rect();
    let spp = w.w.view.unwrap().spp;
    let p0 = Pos2::new(w.x(V.1 as f64) + 10.0, r.top() + 1.0);
    w.frames(10);
    w.frame(vec![Event::PointerMoved(p0)]);
    w.frame(vec![Win::btn(
        p0,
        PointerButton::Primary,
        true,
        Modifiers::NONE,
    )]);
    let step = Vec2::new(8.0, 0.0);
    for k in 1..=5 {
        w.frame(vec![Event::PointerMoved(p0 + step * k as f32)]);
    }
    set_mark_size(MarkSize::Normal);
    for k in 6..=10 {
        w.frame(vec![Event::PointerMoved(p0 + step * k as f32)]);
    }
    // The dragged ▼ (under the pointer) is drawn in Normal: 9 pt deep, no outline.
    let depths = down_tris_near(&w.shapes, r.top(), (p0 + step * 10.0).x, 12.0);
    assert_eq!(depths.len(), 1, "one ▼ at the pointer: {depths:?}");
    assert!((depths[0] - 9.0).abs() < 0.01, "Normal 6 × 9: {depths:?}");
    let p1 = p0 + step * 10.0;
    w.frame(vec![Win::btn(
        p1,
        PointerButton::Primary,
        false,
        Modifiers::NONE,
    )]);
    w.frames(5);
    let (s, e) = w.sel.time.unwrap();
    assert_eq!(s, V.0);
    assert!(
        moved_by(e as f64 - V.1 as f64, 80.0, 90.0, spp),
        "▼ drag went on: {e} (from {})",
        V.1
    );

    // ▶.
    set_mark_size(MarkSize::Large);
    w.reset();
    let (lo, hi) = w.w.hist_markers().unwrap();
    let upv = f64::from(w.y(1100.0) - w.y(1101.0));
    let p0 = Pos2::new(r.left() + 1.0, w.y(hi) - 10.0);
    w.frames(10);
    w.frame(vec![Event::PointerMoved(p0)]);
    w.frame(vec![Win::btn(
        p0,
        PointerButton::Primary,
        true,
        Modifiers::NONE,
    )]);
    let step = Vec2::new(0.0, -5.0);
    for k in 1..=4 {
        w.frame(vec![Event::PointerMoved(p0 + step * k as f32)]);
    }
    set_mark_size(MarkSize::Normal);
    for k in 5..=8 {
        w.frame(vec![Event::PointerMoved(p0 + step * k as f32)]);
    }
    // The dragged ▶ (at the pointer) is drawn in Normal: 10 pt deep, no outline.
    let yp = (p0 + step * 8.0).y;
    let depths: Vec<f32> = w
        .shapes
        .iter()
        .filter_map(|s| match s {
            egui::Shape::Path(p) if p.points.len() == 3 => {
                let on = p
                    .points
                    .iter()
                    .filter(|q| (q.x - r.left()).abs() < 0.6)
                    .count();
                let tip = p.points.iter().find(|q| q.x > r.left() + 2.0)?;
                (on == 2 && (tip.y - yp).abs() <= 12.0).then_some(tip.x - r.left())
            }
            _ => None,
        })
        .collect();
    assert_eq!(depths.len(), 1, "one ▶ at the pointer: {depths:?}");
    assert!((depths[0] - 10.0).abs() < 0.01, "Normal 6 × 10: {depths:?}");
    w.frame(vec![Win::btn(
        p0 + step * 8.0,
        PointerButton::Primary,
        false,
        Modifiers::NONE,
    )]);
    w.frames(5);
    let (lo2, hi2) = w.w.hist_markers().unwrap();
    assert!((lo2 - lo).abs() < 0.5, "lower kept: {lo} → {lo2}");
    assert!(
        moved_by(hi2 - hi, 40.0, 50.0, 1.0 / upv),
        "▶ drag went on: {hi} → {hi2}"
    );
    set_mark_size(MarkSize::Normal);
}
