//! V-15: the VMW V markers reach the raster's edges, as in SA (Baudot video: TS typed to
//! 149.735513 ms, the ▼ dragged to the left and the right edge give dT = TS exactly, then
//! As time steps TS = N × dT with the markers at column 0 and width / N).
//!
//! The rig plays the WF window's part: the pair the panel reports (`markers`, with the
//! sub-sample `marker_pos`) becomes the document's markers of the next frame and dT is their
//! refined difference, as `WaveView::ui` does.

use super::*;
use eframe::egui::{Event, Modifiers, PointerButton, Pos2, RawInput, Rect, Shape, pos2, vec2};
use std::time::{Duration, Instant};

/// The sample rate of the Baudot recording in the video.
const SR: f64 = 2366.0;
/// TS typed in the video (s).
const TS: f64 = 0.149_735_513;

struct Rig {
    ctx: egui::Context,
    time: f64,
    p: VmwPanel,
    marks: VmwMarkers,
}

fn flatten(s: &Shape, out: &mut Vec<Shape>) {
    match s {
        Shape::Vec(v) => v.iter().for_each(|s| flatten(s, out)),
        s => out.push(s.clone()),
    }
}

fn btn(pos: Pos2, pressed: bool) -> Event {
    Event::PointerButton {
        pos,
        button: PointerButton::Primary,
        pressed,
        modifiers: Modifiers::NONE,
    }
}

/// The document's markers from refined positions (samples), as the WF passes them.
fn marks_at(a: f64, b: f64, locked: Option<usize>) -> VmwMarkers {
    let (a, b) = (a.min(b), a.max(b));
    VmwMarkers {
        span: Some((a, b)),
        samples: Some((a.round() as usize, b.round() as usize)),
        locked,
    }
}

/// A ±1 keyed signal (bits of 40 samples), `secs` long.
fn keyed(secs: f64) -> Signal {
    let n = (secs * SR) as usize;
    let x: Vec<f32> = (0..n)
        .map(|k| if (k / 40) % 3 == 0 { 1.0 } else { -1.0 })
        .collect();
    Signal::new(x.into(), SR, "keyed")
}

impl Rig {
    fn new(start: f64, marks: VmwMarkers) -> Rig {
        let p = VmwPanel::new(1, &keyed(60.0), 0, Some(TS), start);
        let ctx = egui::Context::default();
        crate::tour::set_active(&ctx, true);
        let mut r = Rig {
            ctx,
            time: 0.0,
            p,
            marks,
        };
        r.settle();
        r
    }

    /// dT of the document's markers (refined), s.
    fn dt(&self) -> Option<f64> {
        self.marks
            .span
            .map(|(a, b)| (b - a) / SR)
            .filter(|d| *d > 0.0)
    }

    fn frame(&mut self, events: Vec<Event>) -> Vec<Shape> {
        self.time += 0.05;
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1400.0, 900.0))),
            time: Some(self.time),
            events,
            ..Default::default()
        };
        let dt = self.dt();
        let (p, marks) = (&mut self.p, self.marks);
        let mut o = VmwOut::default();
        let out = self.ctx.run_ui(input, |ui| {
            o = p.ui(ui, dt, marks, true);
        });
        // The WF's part: the reported pair becomes the document's markers.
        if let Some((a, b)) = o.markers {
            let (pa, pb) = o.marker_pos.unwrap_or((a as f64, b as f64));
            assert_eq!(pa.round() as usize, a.min(self.p.len));
            assert_eq!(pb.round() as usize, b.min(self.p.len));
            self.marks = marks_at(pa, pb, self.marks.locked);
        }
        let mut v = Vec::new();
        for c in &out.shapes {
            flatten(&c.shape, &mut v);
        }
        out.drop_without_applying_deltas();
        v
    }

    fn settle(&mut self) {
        let t0 = Instant::now();
        loop {
            self.frame(Vec::new());
            if self.p.is_settled()
                && self
                    .p
                    .tex_key
                    .is_some_and(|k| Some(k.0) == self.p.strip_key)
            {
                break;
            }
            assert!(t0.elapsed() < Duration::from_secs(30), "raster job");
            std::thread::sleep(Duration::from_millis(2));
        }
        self.frame(Vec::new());
    }

    fn drag(&mut self, a: Pos2, z: Pos2) {
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(a)]);
        self.frame(vec![btn(a, true)]);
        for k in 1..=6 {
            self.frame(vec![Event::PointerMoved(a + (z - a) * (k as f32 / 6.0))]);
        }
        self.frame(vec![btn(z, false)]);
        self.frame(Vec::new());
    }

    fn click(&mut self, p: Pos2) {
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(p)]);
        self.frame(vec![btn(p, true)]);
        self.frame(vec![btn(p, false)]);
        self.frame(Vec::new());
    }

    fn rect(&self) -> Rect {
        self.p.raster_rect()
    }

    fn band(&self) -> f32 {
        self.rect().top() + 4.0
    }

    /// x of column `c` (0…1).
    fn x(&self, c: f64) -> f32 {
        let r = self.rect();
        r.left() + (c * f64::from(r.width())) as f32
    }

    /// Apex x of the ▼ drawn at the top of the raster.
    fn triangles(&mut self) -> Vec<f32> {
        let top = self.rect().top();
        let mut v: Vec<f32> = self
            .frame(Vec::new())
            .iter()
            .filter_map(|s| match s {
                Shape::Path(p)
                    if p.closed
                        && p.points.len() == 3
                        && (p.fill == MARK_TRI || p.fill == LOCKED)
                        && (p.points[0].y - top).abs() < 0.5 =>
                {
                    Some(p.points[2].x)
                }
                _ => None,
            })
            .collect();
        v.sort_by(f32::total_cmp);
        v
    }

    /// The refined pair (samples), smaller first.
    fn span(&self) -> (f64, f64) {
        self.marks.span.expect("markers")
    }
}

fn assert_tri(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: ▼ at {got:?}, want {want:?}");
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() < 0.5, "{what}: ▼ at {got:?}, want {want:?}");
    }
}

/// Markers inside row 0 at columns 0.3 and 0.6 of a raster from `start`.
fn rig_in_row0(start: f64) -> Rig {
    let s = (start + 0.3 * TS) * SR;
    let e = (start + 0.6 * TS) * SR;
    Rig::new(start, marks_at(s.round(), e.round(), None))
}

/// Drag the left ▼ to the left edge and the right ▼ to the right edge (2 px inside).
fn to_both_edges(r: &mut Rig) {
    let (a, b) = r.span();
    let col = |v: f64| marker_column(v / SR, r.p.start(), TS);
    let (xa, xb) = (r.x(col(a)), r.x(col(b)));
    let band = r.band();
    let left = r.rect().left();
    r.drag(pos2(xa, band), pos2(left + 2.0, band));
    let right = r.rect().right();
    r.drag(pos2(xb, band), pos2(right - 2.0, band));
}

/// V-15 golden (the video): both ▼ dragged to the edges give dT = TS (to 1e-9 s; the left
/// one exactly at the row start, the right one a sub-sample position), the ▼ are drawn on
/// both edges, Info reads `dT = 00:149.735.513`, S = TSs = 6.678….
#[test]
fn v15_drag_to_both_edges_gives_dt_ts() {
    let start = 0.5;
    let mut r = rig_in_row0(start);
    assert_eq!(ui_kit::ts_text(r.p.period()), "00:149.735.513");
    to_both_edges(&mut r);
    let (a, b) = r.span();
    assert!((a / SR - start).abs() < 1e-12, "left at the row start: {a}");
    let dt = r.dt().unwrap();
    assert!((dt - TS).abs() < 1e-9, "dT {dt} vs TS {TS}");
    assert!(
        (b - a.round()).fract().abs() > 1e-6,
        "a sub-sample position"
    );
    let rect = r.rect();
    let tri = r.triangles();
    assert_tri(&tri, &[rect.left(), rect.right()], "both edges");
    let info = r.p.info_text(Some(dt));
    assert_eq!(info[0], "dT = 00:149.735.513", "{info:?}");
    assert!(info[1].starts_with("S = 6.678"), "{info:?}");
    assert!(info[2].starts_with("TSs = 6.678"), "{info:?}");
    // A raster from a sample-unaligned start: the left edge is the row start, not a sample.
    let start = 0.5 + 0.37 / SR;
    let mut r = rig_in_row0(start);
    to_both_edges(&mut r);
    let (a, _) = r.span();
    assert!((a / SR - start).abs() < 1e-12, "left at the row start: {a}");
    assert!((r.dt().unwrap() - TS).abs() < 1e-9);
}

/// V-15 / V-8: with dT = TS, the regulator's › gives N = 1, 2, 3, 4, 5 by single clicks,
/// TS = N × dT exactly, the left ▼ stays at column 0 and the right one at width / N;
/// TSs = 1 / TS. ‹ steps back by one.
#[test]
fn v15_as_time_steps_keep_markers_at_0_and_width_over_n() {
    let mut r = rig_in_row0(0.5);
    to_both_edges(&mut r);
    let dt = r.dt().unwrap();
    r.p.set_as_time(true, Some(dt));
    assert_eq!(r.p.as_time(), (true, 1));
    r.frames_settle();
    let rect = r.rect();
    assert_tri(&r.triangles(), &[rect.left(), rect.right()], "N = 1");
    for n in 2..=5u32 {
        let up = crate::tour::find_anchor(&r.ctx, "vmw:as_time_up", None).expect("›");
        r.click(up.center());
        assert_eq!(r.p.as_time(), (true, n));
        let ts = r.p.period();
        assert!((ts - f64::from(n) * dt).abs() < 1e-12, "{n}: TS {ts}");
        let want = rect.left() + rect.width() / n as f32;
        assert_tri(&r.triangles(), &[rect.left(), want], &format!("N = {n}"));
        let info = r.p.info_text(Some(dt));
        assert!(
            info[2].starts_with(&format!(
                "TSs = {}",
                crate::plot_util::fmt_freq_upto(1.0 / ts, 6)
            )),
            "{info:?}"
        );
        // The markers did not move.
        assert!((r.dt().unwrap() - dt).abs() < 1e-15);
    }
    assert_eq!(ui_kit::ts_text(r.p.period()), "00:748.677.565");
    let down = crate::tour::find_anchor(&r.ctx, "vmw:as_time_down", None).expect("‹");
    r.click(down.center());
    assert_eq!(r.p.as_time(), (true, 4));
    assert_eq!(ui_kit::ts_text(r.p.period()), "00:598.942.052");
}

impl Rig {
    fn frames_settle(&mut self) {
        self.frame(Vec::new());
        self.settle();
    }
}

/// V-15: the left ▼ on the left edge of a later row (k > 0) stays at column 0 when As time
/// changes TS: row 0 moves to a line start of the new TS that is one of the marker's.
#[test]
fn v15_as_time_keeps_a_left_edge_marker_of_a_later_row() {
    let start = 0.5;
    let s = (start + 3.0 * TS) * SR;
    let e = s + TS * SR;
    let mut r = Rig::new(start, marks_at(s, e, None));
    let rect = r.rect();
    assert_tri(&r.triangles(), &[rect.left(), rect.right()], "row 3, N = 1");
    let dt = r.dt().unwrap();
    r.p.set_as_time(true, Some(dt));
    r.p.set_mult(2);
    r.frames_settle();
    assert!((r.p.period() - 2.0 * dt).abs() < 1e-12);
    assert!(
        (r.p.start() - (start + TS)).abs() < 1e-9,
        "row 0 at s − 1 × 2 TS: {}",
        r.p.start()
    );
    let half = rect.left() + rect.width() / 2.0;
    assert_tri(&r.triangles(), &[rect.left(), half], "N = 2");
    // A marker not on the left edge: As time keeps row 0 (no move of the raster).
    let mut r = rig_in_row0(start);
    let dt = r.dt().unwrap();
    r.p.set_as_time(true, Some(dt));
    r.p.set_mult(3);
    r.frames_settle();
    assert_eq!(r.p.start(), start);
}

/// A rig with the left ▼ at the start of row 0 and dT = TS / 7.3.
fn rig_ts_7_3() -> (Rig, f64) {
    let start = 0.5;
    let s = start * SR;
    let r = Rig::new(start, marks_at(s, s + TS * SR / 7.3, None));
    let dt = r.dt().unwrap();
    assert!((TS / dt - 7.3).abs() < 1e-9);
    (r, dt)
}

/// V-15 ("the check box breaks nothing"): switching As time on with TS = 7.3 × dT leaves TS
/// bit-identical and row 0 in place; Info reads `TS ≈ 7.3 × dT`; switching it off keeps TS.
/// Then › goes to 8 × dT, and from 7.3 × dT ‹ goes to 7 × dT.
#[test]
fn v15_as_time_on_keeps_ts_and_arrows_go_to_the_next_multiple() {
    let (mut r, dt) = rig_ts_7_3();
    let before = r.p.period().to_bits();
    r.p.set_as_time(true, Some(dt));
    r.frames_settle();
    assert_eq!(
        r.p.period().to_bits(),
        before,
        "TS unchanged by the switch-on"
    );
    assert_eq!(r.p.start(), 0.5);
    assert_eq!(
        r.p.as_time(),
        (true, 7),
        "the regulator shows the nearest multiple"
    );
    let info = r.p.info_text(Some(dt));
    assert!(info.contains(&"TS ≈ 7.3 × dT".to_string()), "{info:?}");
    r.p.set_as_time(false, Some(dt));
    r.frames_settle();
    assert_eq!(
        r.p.period().to_bits(),
        before,
        "TS unchanged by the switch-off"
    );
    r.p.set_as_time(true, Some(dt));
    r.frames_settle();
    let up = crate::tour::find_anchor(&r.ctx, "vmw:as_time_up", None).expect("›");
    r.click(up.center());
    r.frames_settle();
    assert_eq!(r.p.as_time(), (true, 8));
    assert!((r.p.period() - 8.0 * dt).abs() < 1e-12, "{}", r.p.period());
    assert_eq!(r.p.start(), 0.5, "the ▼ at column 0 stays there");
    let info = r.p.info_text(Some(dt));
    assert!(info.contains(&"TS = 8 × dT".to_string()), "{info:?}");
    // Bound now: › steps N by one.
    r.click(up.center());
    r.frames_settle();
    assert_eq!(r.p.as_time(), (true, 9));
    // ‹ from 7.3 × dT.
    let (mut r, dt) = rig_ts_7_3();
    r.p.set_as_time(true, Some(dt));
    r.frames_settle();
    let down = crate::tour::find_anchor(&r.ctx, "vmw:as_time_down", None).expect("‹");
    r.click(down.center());
    r.frames_settle();
    assert_eq!(r.p.as_time(), (true, 7));
    assert!((r.p.period() - 7.0 * dt).abs() < 1e-12, "{}", r.p.period());
    // Below 1 × dT: › gives 1 × dT, ‹ also stays at 1 × dT.
    for up in [true, false] {
        let (mut r, _) = rig_ts_7_3();
        let d = TS / 0.4;
        r.p.set_as_time(true, Some(d));
        r.p.step_as_time(up, d);
        assert_eq!(r.p.as_time(), (true, 1), "up {up}");
        assert_eq!(r.p.period(), d);
    }
}

/// V-15: with both ▼ on the edges (dT = TS), switching As time on gives N = 1, TS unchanged,
/// the ▼ still on both edges and Info `TS = 1 × dT`.
#[test]
fn v15_as_time_on_with_markers_on_the_edges_is_n_1() {
    let mut r = rig_in_row0(0.5);
    to_both_edges(&mut r);
    let dt = r.dt().unwrap();
    let before = r.p.period().to_bits();
    r.p.set_as_time(true, Some(dt));
    r.frames_settle();
    assert_eq!(r.p.as_time(), (true, 1));
    assert_eq!(r.p.period().to_bits(), before);
    let rect = r.rect();
    assert_tri(&r.triangles(), &[rect.left(), rect.right()], "N = 1");
    let info = r.p.info_text(Some(dt));
    assert!(info.contains(&"TS = 1 × dT".to_string()), "{info:?}");
}

/// V-15: a session restored with As time on keeps its TS when that is not a multiple of dT,
/// and keeps the saved N × dT when it is.
#[test]
fn v15_session_with_as_time_keeps_ts() {
    let (mut r, dt) = rig_ts_7_3();
    let before = r.p.period().to_bits();
    let mut st = r.p.session_state();
    st.as_time = true;
    st.mult = 3;
    r.p.restore_session(&st);
    r.frames_settle();
    assert_eq!(r.p.period().to_bits(), before, "restore keeps TS");
    assert!(r.p.as_time().0);
    // A saved 3 × dT stays 3 × dT.
    r.p.set_mult(3);
    r.frames_settle();
    let ts = r.p.period();
    assert!((ts - 3.0 * dt).abs() < 1e-12);
    let st = r.p.session_state();
    let (mut q, _) = rig_ts_7_3();
    q.p.restore_session(&st);
    q.frames_settle();
    assert_eq!(q.p.period(), ts);
    assert_eq!(q.p.as_time(), (true, 3));
    assert!(q.p.info_text(Some(dt)).contains(&"TS = 3 × dT".to_string()));
}

/// V-15 pair rule: the later marker is drawn at `x_s + (e − s) / TS × width` when that is
/// on or left of the right edge, else wrapped (V-7): e − s = 1.5 TS, 2 TS, and s off the
/// left edge with e = s + TS (→ wrapped onto s's column).
#[test]
fn v15_wrap_when_the_pair_is_longer_than_ts() {
    let start = 0.5;
    let at = |line: f64| (start + line * TS) * SR;
    let cases: [(f64, f64, &[f64]); 4] = [
        (0.0, 1.5, &[0.0, 0.5]),
        (0.0, 2.0, &[0.0, 0.0]),
        (0.25, 1.25, &[0.25, 0.25]),
        (0.25, 0.99, &[0.25, 0.99]),
    ];
    let mut r = Rig::new(start, marks_at(at(0.0), at(1.0), None));
    for (s, e, want) in cases {
        r.marks = marks_at(at(s), at(e), None);
        let w: Vec<f32> = want.iter().map(|c| r.x(*c)).collect();
        assert_tri(&r.triangles(), &w, &format!("{s} … {e}"));
    }
    // The pure rule.
    assert_eq!(pair_columns(0.5, 0.5 + TS, 0.5, TS), (0.0, (1.0, true)));
    let (cs, (ce, edge)) = pair_columns(0.5, 0.5 + 2.0 * TS, 0.5, TS);
    assert_eq!((cs, ce, edge), (0.0, 0.0, false));
    let (_, (ce, edge)) = pair_columns(0.5, 0.5 + 0.4 * TS, 0.5, TS);
    assert!((ce - 0.4).abs() < 1e-12 && !edge);
    // Asked for two lines: one line at most (GitHub #39), s at the left edge, e = s + TS at
    // the right edge.
    r.marks = marks_at(at(0.0), at(1.0), None);
    r.p.set_x_view(0.0, 2.0);
    r.frames_settle();
    let w = [r.x(0.0), r.x(1.0)];
    assert_tri(&r.triangles(), &w, "one line");
}

/// V-15 with the one-line X limit (GitHub #39): a zoomed view (0.5, 0.5) ends on the line
/// boundary. The later ▼ snapped to the right edge lands on the boundary (the next line's
/// start, column 1 = 0 of the next row), is drawn on the right edge and grabbed there, not on
/// the left edge.
#[test]
fn v15_right_edge_of_a_zoomed_view_is_the_line_boundary() {
    let start = 0.5;
    let s = ((start + 0.6 * TS) * SR).round();
    let e = ((start + 0.8 * TS) * SR).round();
    let mut r = Rig::new(start, marks_at(s, e, None));
    r.p.set_x_view(0.5, 0.5);
    assert_eq!(r.p.x_view(), (0.5, 0.5));
    r.frames_settle();
    let rect = r.rect();
    let band = r.band();
    // View columns 0.5…1: s at x = 0.2, e at x = 0.6 of the width.
    let xv = |r: &Rig, c: f64| r.x((c - 0.5) / 0.5);
    let xe = xv(&r, marker_column(e / SR, start, TS));
    r.drag(pos2(xe, band), pos2(rect.right() - 2.0, band));
    let (a, b) = r.span();
    assert_eq!(a, s);
    assert!(
        (b / SR - (start + TS)).abs() < 1e-12,
        "right edge = the line boundary: {}",
        b / SR
    );
    let xs = xv(&r, marker_column(s / SR, start, TS));
    assert_tri(&r.triangles(), &[xs, rect.right()], "zoomed view");
    let hit =
        r.p.hit_marker(pos2(rect.right() - 1.0, band), rect, r.marks);
    assert_eq!(hit, Some((1, false)), "grabbed on the right edge");
    assert_eq!(
        r.p.hit_marker(pos2(rect.left() + 1.0, band), rect, r.marks),
        None,
        "not on the left edge"
    );
}

/// V-15 as in SA (user report): a ▼ dragged past an edge — 20, 100, 400 pt — stops exactly on
/// it, never wraps to the other side: the left one at the row start, the right one at
/// dT = TS; also with a locked left marker, in a zoomed view (0.25, 0.5) and for the
/// pointer's marker of a locked drag / the end of a new pair (clamped to the edge's time).
#[test]
fn v15_drag_past_an_edge_stops_on_it() {
    let start = 0.5;
    for over in [20.0f32, 100.0, 400.0] {
        let mut r = rig_in_row0(start);
        let (a, b) = r.span();
        let band = r.band();
        let rect = r.rect();
        let xa = r.x(marker_column(a / SR, start, TS));
        r.drag(pos2(xa, band), pos2(rect.left() - over, band));
        let (na, nb) = r.span();
        assert_eq!(nb, b, "{over}: the other stays");
        assert!((na / SR - start).abs() < 1e-12, "{over}: left {na}");
        let xb = r.x(marker_column(nb / SR, start, TS));
        r.drag(pos2(xb, band), pos2(rect.right() + over, band));
        let (sa, sb) = r.span();
        assert_eq!(sa, na);
        assert!(((sb - sa) / SR - TS).abs() < 1e-9, "{over}: dT = TS");
        assert_tri(
            &r.triangles(),
            &[rect.left(), rect.right()],
            "past the edges",
        );
        // Dragged further out from the edges: they stay.
        r.drag(
            pos2(rect.right() - 1.0, band),
            pos2(rect.right() + over, band),
        );
        r.drag(
            pos2(rect.left() + 1.0, band),
            pos2(rect.left() - over, band),
        );
        assert_eq!(r.span(), (sa, sb), "{over}: stay on the edges");
    }
    // A locked left marker on the row start: the other past the right edge → dT = TS.
    let s = 1183.0;
    let mut r = Rig::new(s / SR, marks_at(s, s + 100.0, Some(1183)));
    let (band, rect) = (r.band(), r.rect());
    let xe = r.x(marker_column((s + 100.0) / SR, s / SR, TS));
    r.drag(pos2(xe, band), pos2(rect.right() + 100.0, band));
    let (a, b) = r.span();
    assert_eq!(a, s);
    assert!(((b - a) / SR - TS).abs() < 1e-9, "locked: dT = TS");
    // The locked ▼ pressed, the pointer past the right edge: the other at the edge's time of
    // the pointer's row (not wrapped into the next line).
    let to = pos2(rect.right() + 100.0, band);
    r.drag(pos2(rect.left() + 1.0, band), to);
    let (a, b) = r.span();
    assert_eq!(a, s);
    let want = r.p.time_at(pos2(rect.right(), band), rect) * SR;
    assert!((b - want).abs() <= 1.0, "pointer marker {b} vs {want}");
    // Zoomed view (0.25, 0.5): past the edges = columns 0.25 and 0.75.
    let mut r = rig_in_row0(start);
    r.p.set_x_view(0.25, 0.5);
    r.frames_settle();
    let (band, rect) = (r.band(), r.rect());
    let (a, b) = r.span();
    let xu = |r: &Rig, c: f64| r.x((c - 0.25) / 0.5);
    let xa = xu(&r, marker_column(a / SR, start, TS));
    r.drag(pos2(xa, band), pos2(rect.left() - 100.0, band));
    let xb = xu(&r, marker_column(b / SR, start, TS));
    r.drag(pos2(xb, band), pos2(rect.right() + 100.0, band));
    let (a, b) = r.span();
    assert!(
        (a / SR - (start + 0.25 * TS)).abs() < 1e-12,
        "zoomed left {a}"
    );
    assert!(
        (b / SR - (start + 0.75 * TS)).abs() < 1e-12,
        "zoomed right {b}"
    );
    assert_tri(&r.triangles(), &[rect.left(), rect.right()], "zoomed");
    // A new pair dragged past the right edge ends at the edge's time of the press row.
    let mut r = rig_in_row0(start);
    let rect = r.rect();
    let y = rect.top() + 60.0;
    let p0 = pos2(r.x(0.5), y);
    r.drag(p0, pos2(rect.right() + 100.0, y));
    let (a, b) = r.span();
    assert!(
        ((b - a) / SR - 0.5 * TS).abs() <= 1.5 / SR,
        "new pair {a} {b}"
    );
}

/// V-15 snap tolerance: released within 4 px of an edge the ▼ snaps onto it (exact line
/// position); 7 px off it stays on the sample under it (no fraction).
#[test]
fn v15_snap_tolerance() {
    let start = 0.5;
    for (off, snap) in [(3.5f32, true), (-3.0, true), (7.0, false)] {
        let mut r = rig_in_row0(start);
        let (a, b) = r.span();
        let xa = r.x(marker_column(a / SR, start, TS));
        let band = r.band();
        let left = r.rect().left();
        r.drag(pos2(xa, band), pos2(left + off, band));
        let (na, nb) = r.span();
        assert_eq!(nb, b, "the other marker stays");
        if snap {
            assert!((na / SR - start).abs() < 1e-12, "{off}: snapped {na}");
        } else {
            assert_eq!(na.fract(), 0.0, "{off}: on a sample");
            let want = start * SR + f64::from(off) / f64::from(r.rect().width()) * TS * SR;
            assert!((na - want).abs() <= 1.0, "{off}: {na} vs {want}");
        }
        // Right edge, from the right marker.
        let xb = r.x(marker_column(nb / SR, start, TS));
        let right = r.rect().right();
        r.drag(pos2(xb, band), pos2(right - off, band));
        let (sa, sb) = r.span();
        if snap {
            let line = start + ((sa / SR - start) / TS + 1e-9).floor() * TS;
            assert!(((sb / SR) - (line + TS)).abs() < 1e-12, "{off}: right {sb}");
        } else {
            assert_eq!(sb.fract(), 0.0, "{off}: on a sample");
        }
    }
}

/// V-15 with a locked marker (U-13): the locked left ▼ on the left edge never moves; the
/// unlocked one dragged to the right edge gives dT = TS; a press on the locked ▼ moves the
/// other to the pointer (the locked one stays).
#[test]
fn v15_locked_marker_and_edges() {
    // A start on a sample so that the locked (integer) marker is at the row start.
    let s = 1183.0;
    let start = s / SR;
    let e = s + 0.4 * TS * SR;
    let mut r = Rig::new(start, marks_at(s, e.round(), Some(1183)));
    let band = r.band();
    let rect = r.rect();
    let xe = r.x(marker_column(e.round() / SR, start, TS));
    r.drag(pos2(xe, band), pos2(rect.right() - 1.0, band));
    let (a, b) = r.span();
    assert_eq!(a, s, "the locked marker stays");
    assert!(
        ((b - a) / SR - TS).abs() < 1e-9,
        "dT = TS: {}",
        (b - a) / SR
    );
    assert_tri(
        &r.triangles(),
        &[rect.left(), rect.right()],
        "locked + edge",
    );
    // Press on the locked ▼ (left edge): the other marker goes to the time under the pointer
    // (in the row under the band's pointer).
    let to = pos2(r.x(0.5), band);
    r.drag(pos2(rect.left() + 1.0, band), to);
    let (a, b) = r.span();
    assert_eq!(a, s, "the locked marker stays");
    let want = r.p.time_at(to, rect) * SR;
    assert!((b - want).abs() <= 1.0, "{b} vs {want}");
    assert_eq!(b.fract(), 0.0, "the pointer's marker on its sample");
    // A locked marker with a fraction keeps it in the reported pair.
    r.marks = marks_at(1183.3, 1500.0, Some(1183));
    r.drag(pos2(rect.left() + 1.0, band), to);
    let (a, b) = r.span();
    assert_eq!(a, 1183.3, "the locked marker keeps its position");
    assert_eq!(b.fract(), 0.0);
}

/// V-15: a new pair (left-drag in the plot) is reported on samples (no fraction), whatever
/// fractions the old markers had.
#[test]
fn v15_new_pair_on_samples() {
    let start = 0.5;
    let mut r = Rig::new(start, marks_at(1300.4, 1500.7, None));
    let y = r.rect().top() + 60.0;
    r.drag(pos2(r.x(0.2), y), pos2(r.x(0.45), y));
    let (a, b) = r.span();
    assert_ne!((a, b), (1300.4, 1500.7), "a new pair");
    assert_eq!((a.fract(), b.fract()), (0.0, 0.0), "{a} {b}");
}

/// V-15: the arrows of the As time regulator — 1…10 by one (SA's 1 → 2 → 3 → 4 → 5), then
/// ≈ 10 % steps; within 1…max both ways.
#[test]
fn v15_step_mult() {
    let mut n = 1;
    let mut seq = vec![n];
    while n < 12 {
        n = step_mult(n, true, 1000);
        seq.push(n);
    }
    assert_eq!(seq, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
    assert_eq!(step_mult(20, true, 1000), 22);
    assert_eq!(step_mult(22, false, 1000), 20);
    assert_eq!(step_mult(110, false, 1000), 100);
    assert_eq!(step_mult(100, true, 1000), 110);
    assert_eq!(step_mult(1, false, 1000), 1);
    assert_eq!(step_mult(5, false, 1000), 4);
    assert_eq!(step_mult(400, true, 400), 400);
    assert_eq!(step_mult(395, true, 400), 400);
    assert_eq!(step_mult(1000, true, 1000), 1000);
    assert_eq!(step_mult(7, true, 0), 1);
    // ‹ undoes › wherever › did not stop at max.
    for max in [10u32, 57, 400, 1000] {
        for n in 1..max {
            let u = step_mult(n, true, max);
            if u < max {
                assert_eq!(step_mult(u, false, max), n, "› ‹ from {n} (max {max})");
            }
        }
    }
}
