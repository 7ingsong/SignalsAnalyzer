//! VMW stage 2 (GitHub issue #14) tester suite, panel level (V-10 … V-13).
//!
//! * golden: a 10-min fax-like image (fractional-sample line, a bar on every line, a marker
//!   every 100 lines): the wheel pans in whole rows to the end and back with no drift of the
//!   rows' absolute times; the read-out finds the marker lines at k·100·TS; ⌘ / pinch zoom
//!   keeps the offset under the pointer and the bar under it; Alt + wheel keeps the row under
//!   the pointer;
//! * merged rows: a one-sample pulse in a 10-min record is found through the read-out of the
//!   whole-record view, Shift + drag from its pixel row snaps the row markers to merged rows;
//! * edge cases: a record shorter than TS; a negative row start (row markers there); zoom past
//!   the limits, bad session / screenshot values; NaN / Inf blocks; I/Q (|z|);
//! * gestures while zoomed / panned (stage 1 regression): ▼ drag, new V pair, slant right-drag
//!   with X zoom and merged rows, As time, Auto align from a negative start, double-click on
//!   the scales, the colour strip follows the zoomed raster;
//! * stale jobs: a burst of zoom / pan events ends with the image of the last view, equal to a
//!   direct computation of it.

use super::*;
use crate::ui_kit::harness::Harness;
use eframe::egui::{Event, Modifiers, PointerButton, Pos2, pos2, vec2};
use std::time::{Duration, Instant};

const SR: f64 = 8000.0;

struct Rig {
    h: Harness,
    p: VmwPanel,
    dt: Option<f64>,
    marks: VmwMarkers,
    /// Last V-marker pair reported by the panel.
    moved: Option<(usize, usize)>,
}

fn btn(pos: Pos2, button: PointerButton, pressed: bool, modifiers: Modifiers) -> Event {
    Event::PointerButton {
        pos,
        button,
        pressed,
        modifiers,
    }
}

impl Rig {
    fn new(p: VmwPanel) -> Rig {
        Rig {
            h: Harness::new(),
            p,
            dt: None,
            marks: VmwMarkers::default(),
            moved: None,
        }
    }

    fn frame(&mut self, ev: Vec<Event>) {
        let (p, dt, m) = (&mut self.p, self.dt, self.marks);
        let mut moved = None;
        self.h.frame(ev, &mut |ui| {
            let o = p.ui(ui, dt, m, true);
            if o.markers.is_some() {
                moved = o.markers;
            }
        });
        if moved.is_some() {
            self.moved = moved;
        }
    }

    /// Frames until the raster of this frame's view is shown.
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

    /// y of the middle of data row `r` (row 0 = the first of the view; one row per pixel row).
    fn y(&self, r: f64) -> f32 {
        self.rect().top() + ((r + 0.5) * f64::from(self.p.row_h())) as f32
    }

    /// x of the offset `u` (lines) in the current X view.
    fn x(&self, u: f64) -> f32 {
        let (x0, xs) = self.p.x_view();
        let r = self.rect();
        r.left() + ((u - x0) / xs * f64::from(r.width())) as f32
    }

    fn drag_with(&mut self, a: Pos2, z: Pos2, b: PointerButton, mods: Modifiers) {
        self.moved = None;
        self.frame(vec![Event::ModifiersChanged(mods), Event::PointerMoved(a)]);
        self.frame(vec![btn(a, b, true, mods)]);
        for k in 1..=6 {
            self.frame(vec![Event::PointerMoved(a + (z - a) * (k as f32 / 6.0))]);
        }
        self.frame(vec![btn(z, b, false, mods)]);
        self.frame(vec![Event::ModifiersChanged(Modifiers::NONE)]);
    }

    fn drag(&mut self, a: Pos2, z: Pos2, mods: Modifiers) {
        self.drag_with(a, z, PointerButton::Primary, mods);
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

    fn double_click(&mut self, p: Pos2) {
        // A pause first: no triple click with an earlier click.
        for _ in 0..10 {
            self.frame(vec![Event::PointerMoved(p)]);
        }
        for _ in 0..2 {
            self.frame(vec![btn(p, PointerButton::Primary, true, Modifiers::NONE)]);
            self.frame(vec![btn(p, PointerButton::Primary, false, Modifiers::NONE)]);
        }
        self.frame(Vec::new());
    }

    /// The read-out with the pointer at `p` (a real hover frame).
    fn hover(&mut self, p: Pos2) -> Readout {
        self.frame(vec![Event::PointerMoved(p)]);
        self.p.readout().expect("over the raster")
    }
}

fn sig(x: Vec<f32>) -> Signal {
    Signal::new(x.into(), SR, "t")
}

/// Line length of the fax image, samples (0.500046 s).
const P: f64 = 4000.37;

/// 10 min of a fax-like image: a bar of 40 samples at 0.3 of every line, a second one at 0.7
/// on every 100th line, 0 elsewhere.
fn fax() -> Vec<f32> {
    (0..600 * 8000usize)
        .map(|i| {
            let l = (i as f64 / P).floor();
            let off = i as f64 - l * P;
            let bar = (0.3 * P..0.3 * P + 40.0).contains(&off);
            let mark = (l as u64).is_multiple_of(100) && (0.7 * P..0.7 * P + 40.0).contains(&off);
            if bar || mark { 1.0 } else { 0.0 }
        })
        .collect()
}

/// Golden V-10 / V-11 / V-13 on a 10-min fax image: the wheel pans in whole rows (row 0 at
/// k·TS exactly, after thousands of rows back and forth); the marker lines are found by the
/// read-out at multiples of 100 TS; pinch / ⌘ + wheel keeps the offset under the pointer and
/// the bar stays under it on every row; Alt + wheel keeps the row under the pointer.
#[test]
fn golden_fax_pan_zoom_readout_10_min() {
    let t = P / SR;
    let mut r = Rig::new(VmwPanel::new(1, &sig(fax()), 0, Some(t), 0.0));
    r.settle();
    let c = r.rect().center();
    // To the end of the record: row 0 is the last whole row of it (1198 · T).
    r.wheel(c, vec2(0.0, -5000.0), Modifiers::NONE);
    let s = r.p.start();
    assert!((s - 1198.0 * t).abs() < 1e-9, "last row: {s} = {} T", s / t);
    // Back and forth (thousands of rows): row 0 always on a whole row.
    for d in [700.0, -300.0, 1234.0, -77.0, 333.0] {
        r.wheel(c, vec2(0.0, d), Modifiers::NONE);
        let k = r.p.start() / t;
        assert!((k - k.round()).abs() < 1e-9, "whole rows: {k}");
    }
    r.settle();
    let k0 = (r.p.start() / t).round() as i64;
    let rows_shown = (r.rect().height() / r.p.row_h()) as i64;
    // Every 100th line in view: the read-out at 0.7 + 20 samples shows the marker, its row
    // time is the line's start (to 1 ns), and 0 one row below.
    let rect = r.rect();
    let mut found = 0;
    for row in 0..rows_shown {
        let line = k0 + row;
        if line % 100 != 0 || line > 1198 {
            continue;
        }
        let p = pos2(r.x(0.7 + 20.0 / P), r.y(row as f64));
        let ro = r.hover(p);
        assert_eq!(ro.row, row);
        assert!(
            (ro.row_time - line as f64 * t).abs() < 1e-9,
            "line {line}: row time {}",
            ro.row_time
        );
        assert!((ro.offset - (0.7 * P + 20.0) / SR).abs() < 1e-3);
        assert!(ro.value.is_some_and(|v| v > 0.9), "line {line}: {ro:?}");
        let below = r.p.readout_at(pos2(p.x, r.y(row as f64 + 1.0)), rect);
        assert_eq!(below.value, Some(0.0), "line {}", line + 1);
        found += 1;
    }
    assert!(found >= 1, "a marker line in view (rows {k0}…)");
    // Pinch at the bar: the offset under the pointer stays, the bar stays under it.
    let p = pos2(r.x(0.3 + 20.0 / P), r.y(5.0));
    let before = r.p.line_offset(p.x, rect);
    for _ in 0..3 {
        r.frame(vec![Event::PointerMoved(p), Event::Zoom(3.0)]);
    }
    let after = r.p.line_offset(p.x, rect);
    assert!((before - after).abs() < 1e-9, "{before} → {after}");
    let (_, w) = r.p.x_view();
    assert!((w - 1.0 / 27.0).abs() < 1e-9, "{w}");
    r.settle();
    for row in [0.0, 50.0, rows_shown as f64 - 2.0] {
        let ro = r.p.readout_at(pos2(p.x, r.y(row)), rect);
        assert_eq!(ro.value, Some(1.0), "row {row} zoomed: {ro:?}");
    }
    // Alt + wheel at row 40: that row stays under the pointer (whole rows).
    let q = pos2(p.x, r.y(40.0));
    let row_t = |r: &Rig| r.p.start() + r.p.row_at(q.y, rect) * t;
    let t40 = row_t(&r);
    for d in [600.0, -900.0] {
        r.wheel(q, vec2(0.0, d), Modifiers::ALT);
        let dt = (row_t(&r) - t40) / t;
        assert!(
            dt.abs() <= 1.0 + 1e-9,
            "row under the pointer moved {dt} rows"
        );
    }
}

/// V-11 / V-12 / V-13 merged rows: the whole 10-min record (TS 0.1 s) in the raster with Peak;
/// the brightest pixel is the one-sample pulse; the read-out names its rows `r…r+m−1`, which
/// hold the pulse's time; Shift + drag from that pixel row puts H1 at the first of its rows and
/// H2 10 pixel rows (10·m rows) later.
#[test]
fn merged_rows_find_a_pulse_and_snap_markers() {
    let n = 600 * 8000;
    let mut rng = sa_gen::Rng::new(17);
    let mut x: Vec<f32> = (0..n)
        .map(|_| ((rng.next_u64() >> 40) as f32 / 16_777_216.0 - 0.5) * 0.1)
        .collect();
    let at = 3456 * 800 + 453;
    x[at] = 2.0;
    let t_pulse = at as f64 / SR;
    let mut r = Rig::new(VmwPanel::new(1, &sig(x), 0, Some(0.1), 0.0));
    r.p.combine = Combine::Peak;
    r.p.yzoom = 1e-6;
    r.frame(Vec::new());
    r.settle();
    let m = r.p.merge();
    assert!(m > 1);
    let (i, v, key) = {
        let ras = r.p.raster.as_ref().unwrap();
        let (i, v) = ras
            .values
            .iter()
            .enumerate()
            .filter(|(_, v)| v.is_finite())
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, v)| (i, *v))
            .unwrap();
        (i, v, ras.key)
    };
    assert!(v > 1.0, "the pulse is the brightest pixel: {v}");
    let (j, col) = (i / key.width, i % key.width);
    let rect = r.rect();
    let p = pos2(
        rect.left() + (col as f32 + 0.5) / key.width as f32 * rect.width(),
        rect.top() + (j as f32 + 0.5) * r.p.tex_row_h(),
    );
    let ro = r.hover(p);
    assert_eq!(ro.rows, m);
    assert_eq!(ro.value, Some(v));
    assert!(
        ro.row_time <= t_pulse && t_pulse < ro.row_time + f64::from(m) * 0.1,
        "rows {}…: {} s + {m} rows do not hold {t_pulse}",
        ro.row,
        ro.row_time
    );
    assert!(
        (ro.offset - 0.0566).abs() < 0.1 / key.width as f64 + 1e-4,
        "{}",
        ro.offset
    );
    let txt = r.p.readout_text(&ro);
    assert!(
        txt.starts_with(&format!("rows {}…{}", ro.row, ro.row + i64::from(m) - 1)),
        "{txt}"
    );
    // V-10 zoomed out: a Y tick's time lies in the merged rows of the pixel row at its
    // position (each pixel row = m rows of 0.1 s).
    let yt = r.p.scale_ticks()[1].clone();
    assert!(yt.len() >= 3, "{yt:?}");
    for k in &yt {
        let ro = r.p.readout_at(pos2(p.x, k.pos + 0.01), rect);
        let span = f64::from(m) * 0.1;
        assert!(
            ro.row_time <= k.value + 1e-9 && k.value < ro.row_time + span + 1e-9,
            "tick {} at y {}: pixel row of rows from {} s",
            k.label,
            k.pos,
            ro.row_time
        );
    }
    // Shift + drag from that pixel row down 10 pixel rows.
    let z = p + vec2(3.0, 10.0 * r.p.tex_row_h());
    r.drag(p, z, Modifiers::SHIFT);
    let (h1, h2) = r.p.row_markers().expect("row markers");
    assert!(
        (h1 - ro.row_time).abs() < 1e-9,
        "H1 {h1} vs {}",
        ro.row_time
    );
    assert!(
        (h2 - h1 - 10.0 * f64::from(m) * 0.1).abs() < 1e-9,
        "H2 − H1 = {} s",
        h2 - h1
    );
    let info = r.p.info_text(None);
    assert!(
        info.iter()
            .any(|l| l.starts_with(&format!("dH = {} rows", 10 * m))),
        "{info:?}"
    );
    // Back to 2 px per row: H1 sits in the middle of its row.
    r.p.set_y_scale(2);
    r.p.start_s = h1 - 10.0 * 0.1;
    r.settle();
    let y = r.p.row_marker_y(h1, r.rect());
    assert!((y - r.y(10.0)).abs() < 1e-3, "{y} vs {}", r.y(10.0));
}

/// Edge: a record shorter than TS (50 ms, TS 200 ms) — scales, zoom to every limit, pan, row
/// markers and the read-out all work without a panic; beyond the data the read-out has no
/// value (`—`, no data); the row markers stay within the record.
#[test]
fn record_shorter_than_ts() {
    let x: Vec<f32> = (0..400).map(|k| (k as f32 * 0.3).sin()).collect();
    let mut r = Rig::new(VmwPanel::new(1, &sig(x), 0, Some(0.2), 0.0));
    r.settle();
    assert!((r.p.period() - 0.2).abs() < 1e-12);
    let rect = r.rect();
    let ro = r.hover(pos2(r.x(0.1), r.y(0.0)));
    assert!(ro.value.is_some(), "the data at 10 % of the line");
    let ro = r.hover(pos2(r.x(0.9), r.y(0.0)));
    assert!(ro.value.is_none(), "past the record: {ro:?}");
    assert!(r.p.readout_text(&ro).ends_with("value —"));
    let ro = r.hover(pos2(r.x(0.1), r.y(3.0)));
    assert!(ro.value.is_none());
    // Zoom to every limit and past it.
    let c = rect.center();
    for z in [50.0f32, 0.01, 50.0] {
        for _ in 0..8 {
            r.frame(vec![Event::PointerMoved(c), Event::Zoom(z)]);
        }
    }
    let (a, w) = r.p.x_view();
    assert!((w - 8.0 / 1600.0).abs() < 1e-12 && a >= 0.0, "{a} {w}");
    for d in [3000.0, -3000.0] {
        for _ in 0..4 {
            r.wheel(c, vec2(0.0, d), Modifiers::ALT);
        }
    }
    assert!(r.p.yzoom >= 1.0, "one row fits: no merging ({})", r.p.yzoom);
    for d in [-5000.0, 5000.0] {
        r.wheel(c, vec2(0.0, d), Modifiers::NONE);
        assert_eq!(r.p.start(), 0.0, "one row: nowhere to pan");
    }
    r.settle();
    // Row markers: whatever the drag, inside the record (0 … 50 ms).
    r.p.set_y_scale(10);
    r.settle();
    r.drag(pos2(c.x, r.y(0.0)), pos2(c.x, r.y(20.0)), Modifiers::SHIFT);
    if let Some((a, b)) = r.p.row_markers() {
        assert!(
            (0.0..=0.05).contains(&a) && (0.0..=0.05).contains(&b),
            "{a} {b}"
        );
    }
    assert!(!r.p.info_text(None).is_empty());
}

/// V-11 / V-12: panned to the first row (it starts before the record: row 0 at a negative
/// time, phase kept), Shift + drag from that row puts H1 on the row of the press — the row
/// marker is drawn on the row that was pressed.
#[test]
fn row_marker_on_the_row_before_the_record() {
    let x: Vec<f32> = (0..80_000).map(|k| ((k / 100) % 3) as f32).collect();
    let ts = 0.01;
    let mut r = Rig::new(VmwPanel::new(1, &sig(x), 0, Some(ts), 0.0037));
    r.settle();
    let c = r.rect().center();
    r.wheel(c, vec2(0.0, 5000.0), Modifiers::NONE);
    let s = r.p.start();
    assert!(
        (s - (0.0037 - ts)).abs() < 1e-12,
        "row 0 before the record: {s}"
    );
    r.settle();
    // The read-out of row 0: its start is negative, its data begins at sample 0.
    let rect = r.rect();
    let ro = r.hover(pos2(r.x(0.9), r.y(0.0)));
    assert!((ro.row_time - s).abs() < 1e-12);
    assert!(ro.value.is_some(), "row 0 holds the first samples");
    // Shift + drag from row 0 to row 5.
    r.drag(pos2(c.x, r.y(0.0)), pos2(c.x, r.y(5.0)), Modifiers::SHIFT);
    let (h1, h2) = r.p.row_markers().expect("row markers");
    assert!((h2 - (s + 5.0 * ts)).abs() < 1e-12, "H2 on row 5: {h2}");
    let y1 = r.p.row_marker_y(h1, rect);
    assert!(
        (y1 - r.y(0.0)).abs() < 1.0,
        "H1 is drawn on row {} instead of the pressed row 0 (H1 = {h1} s, row 0 starts at \
         {s} s)",
        (y1 - rect.top()) / r.p.row_h() - 0.5
    );
}

/// V-11 limits and bad input: zoom past both ends of both axes; a strobe step that makes the
/// whole record fit gives back ≥ 1 px per row; screenshot keys and session values that are not
/// finite or out of range are refused or clamped.
#[test]
fn limits_and_bad_values() {
    let x: Vec<f32> = (0..80_000).map(|k| ((k / 37) % 2) as f32).collect();
    let s = sig(x);
    let ts = 0.02;
    let mut r = Rig::new(VmwPanel::new(1, &s, 0, Some(ts), 0.0));
    r.settle();
    let c = r.rect().center();
    // Y: out as far as it goes (500 rows in ~800 px: no merging needed) — never below the
    // whole record.
    for _ in 0..20 {
        r.wheel(c, vec2(0.0, -3000.0), Modifiers::ALT);
    }
    let h = r.rect().height();
    let need = (10.0 + ts) / ts;
    assert!(
        f64::from(h) / f64::from(r.p.row_h()) * f64::from(r.p.merge()) >= need - 1.0,
        "whole record"
    );
    assert!(r.p.merge() == 1, "500 rows fit in {h} px");
    // A tiny zoom from a session / key is clamped by the next frame.
    r.p.apply_kv("yzoom", "0.000001");
    r.frame(Vec::new());
    assert!(r.p.y_zoom() >= r.p.y_min(10.0, h) - 1e-12);
    // Strobe step 100: 5 rows — the merge goes away.
    r.p.yzoom = 0.01;
    r.p.apply_kv("step", "100");
    r.frame(Vec::new());
    assert_eq!(r.p.merge(), 1);
    r.p.apply_kv("step", "1");
    // Bad keys.
    let before = (r.p.x_view(), r.p.yzoom, r.p.combine);
    r.p.apply_kv("yzoom", "-2");
    r.p.apply_kv("yzoom", "nan");
    r.p.apply_kv("xview", "nan,1");
    r.p.apply_kv("xview", "0.5");
    r.p.apply_kv("xview", "0,-1");
    r.p.apply_kv("xview", "inf,inf");
    assert_eq!((r.p.x_view(), r.p.yzoom, r.p.combine), before);
    r.p.apply_kv("yzoom", "1000");
    assert_eq!(r.p.yzoom, Y_MAX_PX);
    r.p.apply_kv("xview", "7,100");
    assert_eq!(r.p.x_view(), (0.0, X_MAX_LINES));
    r.p.apply_kv("xview", "-3,0.0000001");
    let (a, w) = r.p.x_view();
    assert!(a == 0.0 && (w - 8.0 / 160.0).abs() < 1e-12, "{a} {w}");
    r.p.apply_kv("combine", "PEAK");
    assert_eq!(r.p.combine, Combine::Peak);
    r.p.apply_kv("combine", "whatever");
    assert_eq!(r.p.combine, Combine::Mean);
    // Sessions.
    let mut st = r.p.session_state();
    st.x_view = Some((f64::NAN, 1.0));
    st.y_zoom = Some(-1.0);
    st.row_markers = Some((0.5, f64::INFINITY));
    st.start_s = -2.5 * ts;
    let mut q = VmwPanel::new(2, &s, 0, Some(ts), 0.3);
    q.restore_session(&st);
    assert_eq!(q.x_view(), (0.0, 1.0));
    assert_eq!(q.yzoom, f64::from(q.row_px));
    assert_eq!(q.row_markers(), None);
    assert_eq!(
        q.start(),
        0.3,
        "start more than a row before the record refused"
    );
    // A view past the line (or wider than it, as saved before GitHub #39) opens clamped.
    st.x_view = Some((7.5, 0.5));
    st.y_zoom = Some(1e9);
    st.row_markers = Some((2.0, 1.0));
    st.start_s = -0.5 * ts;
    q.restore_session(&st);
    let (a, w) = q.x_view();
    assert!(
        (a + w - X_MAX_LINES).abs() < 1e-12 && (w - 0.5).abs() < 1e-12,
        "{a} {w}"
    );
    assert_eq!(q.yzoom, Y_MAX_PX);
    assert_eq!(q.row_markers(), Some((1.0, 2.0)), "kept in time order");
    assert_eq!(q.start(), -0.5 * ts);
    // The defaults are not written (older readers / smaller sessions).
    let mut d = VmwPanel::new(3, &s, 0, Some(ts), 0.0);
    d.restore_session(&VmwState {
        x_view: None,
        y_zoom: None,
        ..d.session_state()
    });
    let st = d.session_state();
    assert_eq!((st.x_view, st.y_zoom, st.row_markers), (None, None, None));
}

/// NaN / ±Inf blocks: their pixels are background, the read-out over them has no value and
/// the levels stay finite; merged with good rows the good values show.
#[test]
fn nan_and_inf_blocks() {
    // TS 2 ms (16 samples): 5000 rows, so 4 rows can merge into one pixel row.
    let ts = 0.002;
    let mut x: Vec<f32> = (0..80_000).map(|k| ((k / 5) % 2) as f32).collect();
    for v in &mut x[8000..16_000] {
        *v = f32::NAN; // rows 500…999
    }
    for v in &mut x[24_000..32_000] {
        *v = f32::INFINITY; // rows 1500…1999
    }
    let mut r = Rig::new(VmwPanel::new(1, &sig(x), 0, Some(ts), 0.0));
    for first in [498.0, 1498.0] {
        r.p.start_s = first * ts;
        r.settle();
        let ro = r.hover(pos2(r.x(0.5), r.y(5.0)));
        assert!(ro.value.is_none(), "row {}: {ro:?}", first + 5.0);
        // No data (not "computing"): `—`.
        assert!(!ro.pending);
        assert_eq!(r.p.readout_text(&ro).rsplit(' ').next(), Some("—"));
        let ro = r.hover(pos2(r.x(0.5), r.y(0.0)));
        assert!(ro.value.is_some_and(f32::is_finite), "row {first}");
        let (lv, _) = r.p.levels();
        assert!(
            lv.0.is_finite() && lv.1.is_finite() && lv.1 > lv.0,
            "{lv:?}"
        );
    }
    // Merged 4 rows per pixel row: rows 498…501 have two good rows, 502…505 none.
    r.p.start_s = 498.0 * ts;
    r.p.yzoom = 0.25;
    r.settle();
    assert_eq!(r.p.merge(), 4);
    let rect = r.rect();
    let ro = r.p.readout_at(pos2(r.x(0.5), rect.top() + 0.5), rect);
    assert_eq!((ro.row, ro.rows), (0, 4));
    assert!(ro.value.is_some_and(f32::is_finite), "{ro:?}");
    let ro = r.p.readout_at(pos2(r.x(0.5), rect.top() + 1.5), rect);
    assert_eq!(ro.row, 4);
    assert!(ro.value.is_none(), "rows 502…505 are all NaN: {ro:?}");
}

/// I/Q input: the raster of |z| (component 2) zoomed out (merged rows, Peak) and zoomed in X;
/// the read-out's value is |z| there.
#[test]
fn iq_magnitude_zoomed() {
    // |z| = 1.5 in the first 20 % of each 10-ms line, else 1 (1000 rows: they merge).
    let z: Vec<sa_core::Complex32> = (0..80_000)
        .map(|k| {
            let a = if (k % 80) < 16 { 1.5 } else { 1.0 };
            let ph = k as f32 * 0.37;
            sa_core::Complex32::new(a * ph.cos(), a * ph.sin())
        })
        .collect();
    let s = Signal::new(sa_core::Samples::Complex(z.into()), SR, "iq");
    let mut r = Rig::new(VmwPanel::new(1, &s, 2, Some(0.01), 0.0));
    r.settle();
    assert_eq!(r.p.component(), 2);
    r.p.set_x_view(0.0, 0.5);
    r.p.yzoom = 0.5;
    r.p.combine = Combine::Peak;
    r.settle();
    assert_eq!(r.p.merge(), 2);
    let rect = r.rect();
    let hi = r.p.readout_at(pos2(r.x(0.1), rect.top() + 3.5), rect);
    let lo = r.p.readout_at(pos2(r.x(0.4), rect.top() + 3.5), rect);
    assert!((hi.value.unwrap() - 1.5).abs() < 1e-3, "{hi:?}");
    assert!((lo.value.unwrap() - 1.0).abs() < 1e-3, "{lo:?}");
    assert!(r.p.info_text(None).iter().any(|l| l == "of |z|"));
}

/// Stage 1 gestures while zoomed and panned (regression): a ▼ moves by dx / width × the view's
/// span; a new V pair from a plain drag spans the times under press and release; the slant
/// line gives the true period with X zoom 0…0.5 and 4 px rows, and with 2 rows merged; As
/// time keeps the zoom; the colour strip follows the zoomed raster.
#[test]
fn stage1_gestures_while_zoomed() {
    // ▼ drag in the X view 0.25…0.75 of a 50-ms line (400 samples).
    let x: Vec<f32> = (0..80_000).map(|k| ((k / 100) % 3) as f32).collect();
    let mut r = Rig::new(VmwPanel::new(1, &sig(x), 0, Some(0.05), 0.0));
    r.marks = VmwMarkers {
        span: Some((150.0, 300.0)),
        samples: Some((150, 300)),
        locked: None,
    };
    r.dt = Some(150.0 / SR);
    r.settle();
    r.p.set_x_view(0.25, 0.5);
    r.wheel(r.rect().center(), vec2(0.0, -40.0), Modifiers::NONE); // pan 20 rows
    assert!((r.p.start() - 20.0 * 0.05).abs() < 1e-12);
    r.settle();
    let rect = r.rect();
    let x0 = r.x(150.0 / 400.0);
    let a = pos2(x0, rect.top() + 4.0);
    r.drag(a, a + vec2(rect.width() / 4.0, 0.0), Modifiers::NONE);
    // A quarter of the width = 1/8 line = 50 samples.
    assert_eq!(r.moved, Some((200, 300)), "▼ drag zoomed");
    // A new pair from a plain drag in row 3, offsets 0.3 → 0.6 (lines).
    r.marks = VmwMarkers::default();
    let (pa, pz) = (pos2(r.x(0.3), r.y(3.0)), pos2(r.x(0.6), r.y(3.0)));
    r.drag(pa, pz, Modifiers::NONE);
    let (m0, m1) = r.moved.expect("a new pair");
    let want = |u: f64| ((20.0 + 3.0) * 0.05 + u * 0.05) * SR;
    assert!(
        (m0.min(m1) as f64 - want(0.3)).abs() <= 1.5
            && (m0.max(m1) as f64 - want(0.6)).abs() <= 1.5,
        "{m0} {m1} vs {} {}",
        want(0.3),
        want(0.6)
    );
    // As time keeps the zoom.
    let xv = r.p.x_view();
    r.dt = Some(0.025);
    r.p.set_as_time(true, Some(0.025));
    r.frame(Vec::new());
    assert!((r.p.period() - 0.05).abs() < 1e-12, "TS = 2 × dT");
    assert_eq!(r.p.x_view(), xv);
    r.settle();
    assert_eq!(r.p.strip_key, r.p.raster.as_ref().map(|r| r.key), "strip");

    // Slant golden: a pulse every 25 ms viewed with TS 1 % too long.
    for (xv, yz) in [((0.4, 0.5), 4.0), ((0.0, 1.0), 0.5), ((0.3, 0.6), 1.0)] {
        let p_n = 200usize;
        let x: Vec<f32> = (0..200_000)
            .map(|k| if k % p_n < 6 { 1.0 } else { 0.0 })
            .collect();
        let ts = 0.025 * 1.01;
        // Row 0 starts 0.8 TS before a pulse: it is at 0.8 of the line and moves left.
        let start = 0.1 - 0.8 * ts;
        let mut r = Rig::new(VmwPanel::new(1, &sig(x), 0, Some(ts), start));
        r.p.set_x_view(xv.0, xv.1);
        r.p.yzoom = yz;
        r.settle();
        let ras = r.p.raster.as_ref().unwrap();
        let (w, m) = (ras.key.width, ras.key.merge as usize);
        let rows = 12usize;
        // The pulse's leading edge (lines) in pixel rows 0 and `rows`.
        let edge = |j: usize| {
            let v = &ras.values[j * w..(j + 1) * w];
            let c = (0..w).find(|&c| v[c] > 0.5 / m as f32).unwrap();
            xv.0 + (c as f64 + 0.5) / w as f64 * xv.1
        };
        let (u0, u1) = (edge(0), edge(rows));
        assert!(u1 < u0, "slants left");
        let ph = r.p.tex_row_h();
        let rect = r.rect();
        let a = pos2(r.x(u0), rect.top() + 0.5 * ph);
        let b = pos2(r.x(u1), rect.top() + (rows as f32 + 0.5) * ph);
        r.drag_with(a, b, PointerButton::Secondary, Modifiers::NONE);
        let err = (r.p.period() / 0.025 - 1.0).abs();
        println!("slant zoomed X {xv:?}, yzoom {yz}: relative error {err:.2e}");
        assert!(err < 4e-4, "X {xv:?} yzoom {yz}: TS {}", r.p.period());
        let v = r.p.x_view();
        assert!(
            (v.0 - xv.0).abs() < 1e-12 && (v.1 - xv.1).abs() < 1e-12,
            "the zoom stays"
        );
        assert_eq!(r.p.merge() as usize, m);
    }
}

/// S4285-like frames (80-symbol sync per 256-symbol frame at 2400 Bd), `secs` long.
fn s4285(secs: f64) -> Signal {
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let sync: Vec<f32> = (0..80)
        .map(|_| if rnd() & 1 == 0 { 1.0 } else { -1.0 })
        .collect();
    let n_sym = (secs * 2400.0) as usize + 1;
    let syms: Vec<f32> = (0..n_sym)
        .map(|k| {
            if k % 256 < 80 {
                sync[k % 256]
            } else if rnd() & 1 == 0 {
                1.0
            } else {
                -1.0
            }
        })
        .collect();
    let n = (secs * SR) as usize;
    sig((0..n)
        .map(|i| syms[((i as f64 * 2400.0 / SR) as usize).min(n_sym - 1)])
        .collect())
}

/// Auto align (stage 1 keep) from a view panned to the row before the record (negative start)
/// and zoomed in both axes: TS = 106.6667 ms within 1e-5, the zoom kept.
#[test]
fn auto_align_from_a_negative_start_zoomed() {
    let t_true = 256.0 / 2400.0;
    let mut r = Rig::new(VmwPanel::new(1, &s4285(10.0), 0, Some(0.105), 0.05));
    r.settle();
    r.wheel(r.rect().center(), vec2(0.0, 5000.0), Modifiers::NONE);
    assert!(r.p.start() < 0.0, "{}", r.p.start());
    r.p.set_x_view(0.2, 0.3);
    r.p.yzoom = 3.5;
    r.settle();
    r.p.apply_kv("align", "1");
    let t0 = Instant::now();
    while r.p.align_job.is_some() {
        r.frame(Vec::new());
        assert!(t0.elapsed() < Duration::from_secs(60), "align job");
        std::thread::sleep(Duration::from_millis(5));
    }
    r.frame(Vec::new());
    let err = (r.p.period() / t_true - 1.0).abs();
    println!(
        "auto align from a negative start: relative error {err:.2e} ({:?})",
        r.p.status
    );
    assert!(err < 1e-5, "TS {} ({:?})", r.p.period(), r.p.status);
    assert_eq!(r.p.x_view(), (0.2, 0.3));
    assert_eq!(r.p.yzoom, 3.5);
}

/// V-11: a double-click on the X scale resets X to 0…TS (Y kept), on the Y scale the Y zoom to
/// the `Y scale - N` preset (X kept); the wheel over a scale zooms too.
#[test]
fn double_click_on_the_scales() {
    let x: Vec<f32> = (0..80_000).map(|k| ((k / 100) % 3) as f32).collect();
    let mut r = Rig::new(VmwPanel::new(1, &sig(x), 0, Some(0.05), 0.0));
    r.p.set_y_scale(3);
    r.settle();
    r.p.set_x_view(0.3, 0.2);
    r.p.yzoom = 7.0;
    r.frame(Vec::new());
    let rect = r.rect();
    let xs = pos2(rect.center().x, rect.bottom() + crate::scales::AXIS_H / 2.0);
    let ys = pos2(rect.left() - crate::scales::AXIS_W / 2.0, rect.center().y);
    r.double_click(xs);
    assert_eq!(r.p.x_view(), (0.0, 1.0), "X reset");
    assert_eq!(r.p.yzoom, 7.0, "Y kept");
    r.p.set_x_view(0.3, 0.2);
    r.double_click(ys);
    assert_eq!(r.p.yzoom, 3.0, "Y reset to the preset");
    assert_eq!(r.p.x_view(), (0.3, 0.2), "X kept");
    // Pinch over the X scale zooms X.
    r.frame(vec![Event::PointerMoved(xs), Event::Zoom(2.0)]);
    assert!((r.p.x_view().1 - 0.1).abs() < 1e-9, "{:?}", r.p.x_view());
}

/// V-11 stale jobs: a burst of zoom / pan events, one per frame and no waiting; at every frame
/// the job running (if any) is for that frame's view; at the end the shown image is the last
/// view's, equal to a direct computation of it.
#[test]
fn burst_of_zoom_events_ends_with_the_right_image() {
    let n = 600 * 8000;
    let x: Vec<f32> = (0..n)
        .map(|k| ((k * 7 / 13) % 101) as f32 / 100.0)
        .collect();
    let arc: std::sync::Arc<[f32]> = x.clone().into();
    let mut r = Rig::new(VmwPanel::new(1, &sig(x), 0, Some(0.0937), 0.0));
    r.settle();
    let c = r.rect().center();
    let evs: Vec<Vec<Event>> = (0..24)
        .map(|k| {
            let wheel = |dx: f32, dy: f32, mods| Event::MouseWheel {
                unit: egui::MouseWheelUnit::Point,
                delta: vec2(dx, dy),
                phase: egui::TouchPhase::Move,
                source: egui::MouseWheelSource::Unknown,
                modifiers: mods,
            };
            let p = c + vec2(
                (k as f32 * 37.0) % 300.0 - 150.0,
                (k as f32 * 53.0) % 200.0 - 100.0,
            );
            let e = match k % 4 {
                0 => Event::Zoom(if k % 8 == 0 { 1.7 } else { 0.6 }),
                1 => wheel(0.0, if k % 3 == 0 { -900.0 } else { 400.0 }, Modifiers::ALT),
                2 => wheel(0.0, -333.0, Modifiers::NONE),
                _ => wheel(-120.0, 0.0, Modifiers::SHIFT),
            };
            let mods = match k % 4 {
                1 => Modifiers::ALT,
                3 => Modifiers::SHIFT,
                _ => Modifiers::NONE,
            };
            vec![Event::ModifiersChanged(mods), Event::PointerMoved(p), e]
        })
        .collect();
    let mut keys = std::collections::HashSet::new();
    for ev in evs {
        r.frame(ev);
        if let Some((k, _)) = r.p.job_key {
            assert_eq!(
                Some(k),
                r.p.view_key,
                "the running job is for this frame's view"
            );
        }
        if let Some(k) = r.p.view_key {
            keys.insert(format!("{k:?}"));
        }
    }
    r.frame(vec![Event::ModifiersChanged(Modifiers::NONE)]);
    assert!(
        keys.len() > 10,
        "the burst changed the view: {} views",
        keys.len()
    );
    r.settle();
    let ras = r.p.raster.as_ref().unwrap();
    assert_eq!(Some(ras.key), r.p.view_key);
    assert_eq!(ras.row_h, r.p.row_h());
    let want = vmw::raster_view(&arc[..], SR, &ras.key, &|_| {
        std::ops::ControlFlow::Continue(())
    })
    .unwrap();
    assert_eq!(ras.values.len(), want.len());
    assert!(
        ras.values
            .iter()
            .zip(&want)
            .all(|(a, b)| a == b || a.is_nan() && b.is_nan()),
        "the shown image is the last view's"
    );
}

/// V-12: row markers keep their absolute times through TS changes (TS field / regulator, As
/// time, Auto align's period), a strobe step change and zoom / pan; dH is counted in rows of
/// k·TS; Clear (None) and the session round trip of the pair with the zoom and Peak.
#[test]
fn row_markers_absolute_through_ts_and_step() {
    let x: Vec<f32> = (0..80_000).map(|k| ((k / 100) % 3) as f32).collect();
    let s = sig(x);
    let mut r = Rig::new(VmwPanel::new(1, &s, 0, Some(0.05), 0.0));
    r.settle();
    let cx = r.rect().center().x;
    r.drag(pos2(cx, r.y(4.0)), pos2(cx, r.y(16.0)), Modifiers::SHIFT);
    let pair = r.p.row_markers().unwrap();
    assert!(
        (pair.0 - 0.2).abs() < 1e-12 && (pair.1 - 0.8).abs() < 1e-12,
        "{pair:?}"
    );
    // Strobe step 3: dH = 0.6 s = 4 rows of 0.15 s.
    r.p.apply_kv("step", "3");
    r.frame(Vec::new());
    assert!(
        r.p.info_text(None)
            .iter()
            .any(|l| l == "dH = 4 rows = 0.600000 s")
    );
    r.p.apply_kv("step", "1");
    // TS via the regulator (coarse) and As time; zoom and pan.
    r.p.coarse = 0.2;
    r.frame(Vec::new());
    assert_eq!(r.p.row_markers(), Some(pair));
    r.dt = Some(0.0125);
    r.p.set_as_time(true, Some(0.0125));
    r.frame(Vec::new());
    assert_eq!(r.p.row_markers(), Some(pair));
    r.p.set_x_view(0.1, 0.4);
    r.p.yzoom = 0.5;
    r.wheel(r.rect().center(), vec2(0.0, -20.0), Modifiers::NONE);
    r.settle();
    assert_eq!(r.p.row_markers(), Some(pair));
    // Drawn where their times are: (t − start) / (k·TS) rows down.
    let rect = r.rect();
    for t in [pair.0, pair.1] {
        let y = r.p.row_marker_y(t, rect);
        let rows = (t - r.p.start()) / r.p.row_step();
        let want = rect.top() + ((rows + 0.5) * f64::from(r.p.row_h())) as f32;
        assert!((y - want).abs() < 1e-3);
    }
    // Session with the zoom, Peak and the pair.
    r.p.combine = Combine::Peak;
    let st: VmwState =
        serde_json::from_str(&serde_json::to_string(&r.p.session_state()).unwrap()).unwrap();
    let mut q = VmwPanel::new(2, &s, 0, None, 0.0);
    q.restore_session(&st);
    assert_eq!(q.row_markers(), Some(pair));
    assert_eq!(q.x_view(), (0.1, 0.4));
    assert_eq!((q.yzoom, q.combine), (r.p.yzoom, Combine::Peak));
    assert_eq!(q.start(), r.p.start());
    // Clear.
    q.set_row_markers(None);
    assert_eq!(q.row_markers(), None);
    assert!(!q.info_text(None).iter().any(|l| l.starts_with("H1")));
}
