//! Tester's tests of the U-34 follow-up (Options ▸ Cursor marks ▸ Normal / Large) in the VMW
//! raster, both styles: the V markers' ▼ and the row markers' ▶ painted as before 0.10.0
//! (5 × 8 plain) or doubled and outlined (10 × 16); a press 8 pt beside a ▼ / 9 pt off a ▶ is
//! on the triangle only in Large, 3 pt off in both; a double-click on a ▼ toggles the
//! markers; the style switched in the middle of a ▼ drag and of a ▶ drag.

use super::*;
use crate::marker_tri::{MarkSize, set_mark_size};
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

fn flatten(s: &egui::Shape, out: &mut Vec<egui::Shape>) {
    match s {
        egui::Shape::Vec(v) => v.iter().for_each(|s| flatten(s, out)),
        s => out.push(s.clone()),
    }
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

struct Rig {
    ctx: egui::Context,
    time: f64,
    p: VmwPanel,
    marks: VmwMarkers,
    shapes: Vec<egui::Shape>,
    /// A frame since the last [`Rig::take_toggles`] asked to toggle the markers.
    toggles: usize,
    /// The last marker pair the raster reported (V-7).
    moved: Option<(usize, usize)>,
}

impl Rig {
    fn new(size: MarkSize) -> Rig {
        set_mark_size(size);
        let s = keyed(80_000);
        let mut p = VmwPanel::new(1, &s, 0, Some(TS), 0.0);
        p.set_y_scale(10);
        // V markers a quarter and three quarters of a line from the start: both columns
        // well inside the raster.
        let (a, b) = (0.25 * TS * SR, 0.75 * TS * SR);
        let marks = VmwMarkers {
            span: Some((a, b)),
            samples: Some((a as usize, b as usize)),
            locked: None,
        };
        let mut r = Rig {
            ctx: egui::Context::default(),
            time: 0.0,
            p,
            marks,
            shapes: Vec::new(),
            toggles: 0,
            moved: None,
        };
        r.settle();
        r
    }

    fn frame(&mut self, events: Vec<Event>) {
        self.time += 0.05;
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                Pos2::ZERO,
                egui::vec2(1600.0, 1000.0),
            )),
            time: Some(self.time),
            events,
            ..Default::default()
        };
        let (p, m) = (&mut self.p, self.marks);
        let mut o = VmwOut::default();
        let out = self.ctx.run_ui(input, |ui| {
            o = p.ui(ui, None, m, true);
        });
        let mut shapes = Vec::new();
        for c in &out.shapes {
            flatten(&c.shape, &mut shapes);
        }
        self.shapes = shapes;
        out.drop_without_applying_deltas();
        self.toggles += usize::from(o.toggle_markers);
        if let Some(m) = o.markers {
            self.moved = Some(m);
        }
    }

    fn frames(&mut self, n: usize) {
        for _ in 0..n {
            self.frame(Vec::new());
        }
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
        self.p.set_row_markers(Some(ROWS));
        self.frames(2);
    }

    fn btn(p: Pos2, pressed: bool) -> Event {
        Event::PointerButton {
            pos: p,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        }
    }

    /// x of the ▼ of V marker `i` (its first copy).
    fn vx(&self, i: usize) -> f32 {
        let rect = self.p.raster_rect();
        self.p.pair_xs(self.marks.span.unwrap(), rect)[i][0]
    }

    /// Press at `p`, move by `d` in `n` steps; the drags the press started; release.
    fn grab(&mut self, p: Pos2, d: egui::Vec2) -> (Option<DragKind>, Option<RowDrag>) {
        self.p.set_row_markers(Some(ROWS));
        self.moved = None;
        self.frames(4);
        self.frame(vec![Event::PointerMoved(p)]);
        self.frame(vec![Self::btn(p, true)]);
        for k in 1..=4 {
            self.frame(vec![Event::PointerMoved(p + d * (k as f32 / 4.0))]);
        }
        let got = (self.p.mdrag.map(|d| d.kind), self.p.rdrag);
        self.frame(vec![Self::btn(p + d, false)]);
        self.frames(4);
        got
    }

    fn double_click(&mut self, p: Pos2) {
        self.frames(10);
        self.toggles = 0;
        self.frame(vec![Event::PointerMoved(p)]);
        for pressed in [true, false, true, false] {
            self.frame(vec![Self::btn(p, pressed)]);
        }
        self.frames(2);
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

    /// The triangle at `base` pointing `dir` is painted in `size` with `fill`.
    fn assert_tri(&self, base: Pos2, dir: TriDir, size: MarkSize, fill: Color32, what: &str) {
        let s = size.marker();
        assert_eq!(
            self.tris_at(s.points(base, dir)),
            vec![fill],
            "{what}: {size:?} fill"
        );
        let other = match size {
            MarkSize::Normal => MarkSize::Large,
            MarkSize::Large => MarkSize::Normal,
        };
        assert!(
            self.tris_at(other.marker().points(base, dir)).is_empty(),
            "{what}: no {other:?} triangle"
        );
        let outline = self.tris_at(s.outer_points(base, dir)).len();
        // Normal: no outline (outer_points = points, the one fill found above).
        let want = usize::from(size == MarkSize::Large);
        assert_eq!(
            outline - usize::from(size == MarkSize::Normal),
            want,
            "{what}: outline"
        );
    }
}

fn is_move(k: Option<DragKind>) -> bool {
    matches!(k, Some(DragKind::Move { .. }))
}

/// Both styles: the painted ▼ / ▶; presses 8 pt beside the ▼ of the second V marker and
/// 9 pt above the ▶ of row 5 grab only in Large, 3 pt off in both; a double-click on a ▼
/// asks to toggle the markers (once per double-click).
#[test]
fn vmw_v_and_row_markers_both_styles() {
    for size in [MarkSize::Normal, MarkSize::Large] {
        let mut r = Rig::new(size);
        let rect = r.p.raster_rect();
        let (l, t) = (rect.left(), rect.top());
        let x1 = r.vx(1);
        assert!(
            x1 > l + 30.0 && x1 < rect.right() - 30.0,
            "{x1} in {rect:?}"
        );
        r.assert_tri(pos2(x1, t), TriDir::Down, size, MARK_TRI, "▼");
        r.assert_tri(pos2(r.vx(0), t), TriDir::Down, size, MARK_TRI, "▼ 0");
        let y5 = r.p.row_marker_y(ROWS.1, rect);
        r.assert_tri(pos2(l, y5), TriDir::Right, size, ROW_MK, "row ▶");

        let right = egui::vec2(30.0, 0.0);
        let (m, _) = r.grab(pos2(x1 + 8.0, t + 3.0), right);
        assert_eq!(
            is_move(m),
            size == MarkSize::Large,
            "{size:?} ▼ 8 pt: {m:?}"
        );
        let (m, _) = r.grab(pos2(x1 + 3.0, t + 3.0), right);
        assert!(is_move(m), "{size:?} ▼ 3 pt: {m:?}");
        assert!(r.moved.is_some(), "{size:?}: the move is reported");

        let up = egui::vec2(0.0, -12.0);
        let (m, row) = r.grab(pos2(l + 1.0, y5 - 9.0), up);
        assert_eq!(m, None, "{size:?}");
        assert_eq!(
            row == Some(RowDrag::One(1)),
            size == MarkSize::Large,
            "{size:?} ▶ 9 pt: {row:?}"
        );
        let (_, row) = r.grab(pos2(l + 1.0, y5 - 3.0), up);
        assert_eq!(row, Some(RowDrag::One(1)), "{size:?} ▶ 3 pt");

        r.double_click(pos2(x1, t + 3.0));
        assert_eq!(r.toggles, 1, "{size:?}: double-click on the ▼ toggles once");
    }
    set_mark_size(MarkSize::Normal);
}

/// The style switched (Large → Normal) in the middle of a ▼ drag started 8 pt beside the
/// line (on the Large triangle only) and of a ▶ drag started 9 pt above row 5's line: both
/// drags go on to the release; the dragged ▼ is drawn in Normal on the next frame.
#[test]
fn vmw_switch_style_mid_drag() {
    let mut r = Rig::new(MarkSize::Large);
    let rect = r.p.raster_rect();
    let (l, t) = (rect.left(), rect.top());
    let x1 = r.vx(1);
    let p0 = pos2(x1 + 8.0, t + 3.0);
    r.moved = None;
    r.frames(4);
    r.frame(vec![Event::PointerMoved(p0)]);
    r.frame(vec![Rig::btn(p0, true)]);
    for k in 1..=3 {
        r.frame(vec![Event::PointerMoved(
            p0 + egui::vec2(5.0 * k as f32, 0.0),
        )]);
    }
    assert!(is_move(r.p.mdrag.map(|d| d.kind)), "grabbed in Large");
    set_mark_size(MarkSize::Normal);
    for k in 4..=6 {
        r.frame(vec![Event::PointerMoved(
            p0 + egui::vec2(5.0 * k as f32, 0.0),
        )]);
    }
    assert!(is_move(r.p.mdrag.map(|d| d.kind)), "still the same drag");
    // The dragged ▼ (drawn at the pointer − the grab offset) is a Normal triangle now.
    // The dragged ▼ (near the pointer) is drawn in Normal: 8 pt deep, no outline.
    let depths = down_tris_near(&r.shapes, t, p0.x + 30.0, 12.0);
    assert_eq!(depths.len(), 1, "one ▼ at the pointer: {depths:?}");
    assert!((depths[0] - 8.0).abs() < 0.01, "Normal 5 × 8: {depths:?}");
    r.frame(vec![Rig::btn(p0 + egui::vec2(30.0, 0.0), false)]);
    r.frames(3);
    // The pair reported: the first marker kept, the second moved right (30 pt).
    let got = r.moved.expect("markers moved");
    let (ka, kb) = r.marks.samples.unwrap();
    let (lo, hi) = (got.0.min(got.1), got.0.max(got.1));
    assert_eq!(
        lo,
        ka,
        "the other marker stays: {got:?} from {:?}",
        (ka, kb)
    );
    assert!(hi > kb, "moved right: {got:?} from {:?}", (ka, kb));

    // ▶.
    set_mark_size(MarkSize::Large);
    r.p.set_row_markers(Some(ROWS));
    r.frames(3);
    let y5 = r.p.row_marker_y(ROWS.1, rect);
    let p0 = pos2(l + 1.0, y5 - 9.0);
    r.frame(vec![Event::PointerMoved(p0)]);
    r.frame(vec![Rig::btn(p0, true)]);
    for k in 1..=2 {
        r.frame(vec![Event::PointerMoved(
            p0 + egui::vec2(0.0, 10.0 * k as f32),
        )]);
    }
    assert_eq!(r.p.rdrag, Some(RowDrag::One(1)), "▶ grabbed in Large");
    set_mark_size(MarkSize::Normal);
    for k in 3..=4 {
        r.frame(vec![Event::PointerMoved(
            p0 + egui::vec2(0.0, 10.0 * k as f32),
        )]);
    }
    assert_eq!(r.p.rdrag, Some(RowDrag::One(1)), "still the same ▶ drag");
    r.frame(vec![Rig::btn(p0 + egui::vec2(0.0, 40.0), false)]);
    r.frames(3);
    let (a2, b2) = r.p.row_markers().expect("row markers");
    assert_eq!(a2, ROWS.0, "row 0 kept");
    assert!(b2 > ROWS.1 + 2.5 * TS, "row marker moved down: {b2}");
    set_mark_size(MarkSize::Normal);
}
