//! V-15 at the WaveForm window level: a ▼ snapped to the VMW raster's right edge sits between
//! samples; the WF keeps the fraction as the marker's refinement (U-23), so its dT (Info,
//! As time, back in WaveForm) is TS exactly while the document's selection stays on samples.

use super::*;
use eframe::egui::{Event, Modifiers, PointerButton, Pos2, RawInput, Rect, Shape, pos2, vec2};
use std::time::{Duration, Instant};

const SR: f64 = 8000.0;

struct Win {
    ctx: egui::Context,
    time: f64,
    w: WaveView,
    s: Signal,
    sel: Selection,
}

impl Win {
    fn frame(&mut self, events: Vec<Event>) -> Vec<Shape> {
        self.time += 0.05;
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1600.0, 1000.0))),
            time: Some(self.time),
            events,
            ..Default::default()
        };
        let (w, sel, s) = (&mut self.w, &mut self.sel, &self.s);
        let out = self.ctx.run_ui(input, |ui| {
            w.ui(ui, sel, s);
        });
        fn flat(s: &Shape, out: &mut Vec<Shape>) {
            match s {
                Shape::Vec(v) => v.iter().for_each(|s| flat(s, out)),
                s => out.push(s.clone()),
            }
        }
        let mut v = Vec::new();
        for c in &out.shapes {
            flat(&c.shape, &mut v);
        }
        out.drop_without_applying_deltas();
        v
    }

    /// Apex x of the ▼ at the top of the VMW raster, sorted.
    fn triangles(&mut self) -> Vec<f32> {
        let top = self.w.vmw_mut().unwrap().raster_rect().top();
        let mut v: Vec<f32> = self
            .frame(Vec::new())
            .iter()
            .filter_map(|s| match s {
                Shape::Path(p)
                    if p.closed
                        && p.points.len() == 3
                        && (p.points[0].y - top).abs() < 0.5
                        && (p.points[2].y - top - crate::marker_tri::marker().depth).abs()
                            < 0.5 =>
                {
                    Some(p.points[2].x)
                }
                _ => None,
            })
            .collect();
        v.sort_by(f32::total_cmp);
        v
    }

    fn settle(&mut self) {
        let t0 = Instant::now();
        loop {
            self.frame(Vec::new());
            if self.w.is_settled() {
                break;
            }
            assert!(t0.elapsed() < Duration::from_secs(30), "jobs");
            std::thread::sleep(Duration::from_millis(2));
        }
        self.frame(Vec::new());
    }

    fn drag(&mut self, a: Pos2, b: Pos2) {
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(a)]);
        let btn = |pos, pressed| Event::PointerButton {
            pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        };
        self.frame(vec![btn(a, true)]);
        for k in 1..=6 {
            self.frame(vec![Event::PointerMoved(a + (b - a) * (k as f32 / 6.0))]);
        }
        self.frame(vec![btn(b, false)]);
        self.frame(Vec::new());
    }
}

/// V-15: VMW from WF markers (800, 1000), TS typed to 26.345678 ms (not a whole number of
/// samples); the right ▼ dragged to the right edge gives dT = TS to 1e-9 s in the WF (the
/// selection on samples, the fraction kept as a refinement); back in WaveForm dT stays; a
/// hand move of that ▼ off the edge drops the fraction.
#[test]
fn v15_edge_snap_reaches_the_document() {
    let x: Vec<f32> = (0..16_000)
        .map(|k| if (k / 160) % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    let s = Signal::new(x.into(), SR, "x");
    let mut win = Win {
        ctx: egui::Context::default(),
        time: 0.0,
        w: WaveView::new(1, &s, WaveMode::Signal),
        s: s.clone(),
        sel: Selection::default().with_time(800, 1000),
    };
    let sel = win.sel;
    win.w.open_vmw(&s, &sel);
    win.settle();
    let ts = 0.026_345_678;
    win.w.vmw_mut().unwrap().apply_kv("period", "26.345678");
    win.settle();
    let v = win.w.vmw_mut().unwrap();
    let r = v.raster_rect();
    let start = v.start();
    assert_eq!(start, 0.1, "row 0 at the first marker");
    let col = crate::vmw_view::marker_column(1000.0 / SR, start, ts) as f32;
    let band = r.top() + 4.0;
    win.drag(
        pos2(r.left() + col * r.width(), band),
        pos2(r.right() - 2.0, band),
    );
    let want_e = ((start + ts) * SR).round() as usize;
    assert_eq!(win.sel.time, Some((800, want_e)), "on samples");
    let dt = win.w.marker_dt(&win.sel).expect("dT");
    assert!((dt - ts).abs() < 1e-9, "dT {dt} vs TS {ts}");
    // Back to WaveForm: the same dT.
    win.w.vmw_mode = false;
    win.frame(Vec::new());
    let dt = win.w.marker_dt(&win.sel).expect("dT");
    assert!((dt - ts).abs() < 1e-9, "WF dT {dt}");
    // VMW again, the ▼ moved by hand off the edge: on its sample.
    let sel = win.sel;
    win.w.open_vmw(&s, &sel);
    win.settle();
    let v = win.w.vmw_mut().unwrap();
    v.apply_kv("period", "26.345678");
    let r = v.raster_rect();
    win.settle();
    win.drag(
        pos2(r.right() - 1.0, band),
        pos2(r.left() + 0.5 * r.width(), band),
    );
    let (a, b) = win.sel.time.unwrap();
    assert_eq!(a, 800);
    let dt = win.w.marker_dt(&win.sel).expect("dT");
    assert_eq!(dt, (b - a) as f64 / SR, "no fraction after a hand move");
}

/// V-15 regression (review): the left ▼ snapped to the left edge of a later row is stored
/// as sample + fraction in the WF; read back (/ SR) its column is a few 1e-15 off 0, which
/// must still count as the left edge, so As time keeps it at column 0 for every N. SR
/// 2366 Hz, TS = 149.735513 ms; row-0 start 10.0 s with the marker in row 3, 3.7 s in rows
/// 1 and 5, 12.345 s in rows 2 and 3; N = 2…5.
#[test]
fn v15_as_time_keeps_a_snapped_left_marker_through_the_wf_round_trip() {
    const SR: f64 = 2366.0;
    const TS: f64 = 0.149_735_513;
    let x: Vec<f32> = (0..(60.0 * SR) as usize)
        .map(|k| if (k / 40) % 3 == 0 { 1.0 } else { -1.0 })
        .collect();
    let s = Signal::new(x.into(), SR, "x");
    for (start, row) in [
        (10.0, 3.0),
        (3.7, 1.0),
        (3.7, 5.0),
        (12.345, 2.0),
        (12.345, 3.0),
    ] {
        let at = |line: f64| ((start + line * TS) * SR).round() as usize;
        let mut win = Win {
            ctx: egui::Context::default(),
            time: 0.0,
            w: WaveView::new(1, &s, WaveMode::Signal),
            s: s.clone(),
            sel: Selection::default().with_time(at(row + 0.3), at(row + 0.6)),
        };
        let sel = win.sel;
        win.w.open_vmw(&s, &sel);
        {
            let v = win.w.vmw_mut().unwrap();
            v.apply_kv("period", "149.735513");
            v.apply_kv("start", &start.to_string());
        }
        win.settle();
        let r = win.w.vmw_mut().unwrap().raster_rect();
        let band = r.top() + 4.0;
        let col = |k: usize| crate::vmw_view::marker_column(k as f64 / SR, start, TS);
        let x = |c: f64| r.left() + (c * f64::from(r.width())) as f32;
        let (k0, k1) = win.sel.time.unwrap();
        win.drag(pos2(x(col(k0)), band), pos2(r.left() + 2.0, band));
        win.drag(pos2(x(col(k1)), band), pos2(r.right() - 2.0, band));
        let (a, b) = win.w.marker_span(&win.sel).unwrap();
        let what = format!("start {start}, row {row}");
        assert!(
            (a / SR - (start + row * TS)).abs() < 1e-9,
            "{what}: left at the row start: {}",
            a / SR
        );
        assert!(((b - a) / SR - TS).abs() < 1e-9, "{what}: dT = TS");
        let tri = win.triangles();
        assert_eq!(tri.len(), 2, "{what}: {tri:?}");
        assert!(
            (tri[0] - r.left()).abs() < 0.5 && (tri[1] - r.right()).abs() < 0.5,
            "{what}: {tri:?}"
        );
        let dt = win.w.marker_dt(&win.sel).unwrap();
        win.w.vmw_mut().unwrap().set_as_time(true, Some(dt));
        for n in 2..=5u32 {
            win.w.vmw_mut().unwrap().set_mult(n);
            win.settle();
            let ts = win.w.vmw_mut().unwrap().period();
            assert!((ts - f64::from(n) * dt).abs() < 1e-12, "{what}: N {n}");
            let tri = win.triangles();
            let want = r.left() + r.width() / n as f32;
            assert_eq!(tri.len(), 2, "{what}, N {n}: {tri:?}");
            assert!(
                (tri[0] - r.left()).abs() < 0.5 && (tri[1] - want).abs() < 0.5,
                "{what}, N {n}: ▼ at {tri:?}, want {} and {want}",
                r.left()
            );
        }
    }
}

/// V-15 (review): a pair the VMW reports on samples — a new pair, or the pointer's marker of
/// a locked-marker drag — drops a refinement its sample carried (a stale snap fraction);
/// the locked / other marker keeps its own; a snapped position sets one.
#[test]
fn v15_markers_on_samples_drop_stale_refinements() {
    use crate::vmw_view::VmwOut;
    let x: Vec<f32> = (0..16_000).map(|k| (k as f32 * 0.01).sin()).collect();
    let s = Signal::new(x.into(), SR, "x");
    let mut w = WaveView::new(1, &s, WaveMode::Signal);
    let mut sel = Selection::default().with_time(800, 1000);
    // Both markers carry snap fractions.
    let key = w.refinements().0;
    w.set_refinements(key, vec![(800, 0.25), (1000, -0.3)]);
    // A new pair ending on 1000 (integer positions): 1000's fraction goes.
    let out = VmwOut {
        markers: Some((900, 1000)),
        marker_pos: Some((900.0, 1000.0)),
        ..Default::default()
    };
    w.apply_vmw_markers(&mut sel, &out);
    assert_eq!(sel.time, Some((900, 1000)));
    assert_eq!(w.marker_dt(&sel), Some(100.0 / SR), "no stale fraction");
    assert!(w.refinements().1.is_empty(), "{:?}", w.refinements());
    // Locked 900 with a fraction, the pointer's marker on 800 (which had one): the locked one
    // keeps its fraction, the pointer's is on its sample.
    w.set_refinements(key, vec![(900, 0.2), (800, 0.4)]);
    let out = VmwOut {
        markers: Some((900, 800)),
        marker_pos: Some((900.2, 800.0)),
        ..Default::default()
    };
    w.apply_vmw_markers(&mut sel, &out);
    assert_eq!(sel.time, Some((800, 900)));
    let (a, b) = w.marker_span(&sel).unwrap();
    assert_eq!(a, 800.0, "pointer marker on its sample");
    assert!((b - 900.2).abs() < 1e-12, "locked keeps its fraction: {b}");
    // A snapped position sets a fraction.
    let out = VmwOut {
        markers: Some((1235, 800)),
        marker_pos: Some((1234.6, 800.0)),
        ..Default::default()
    };
    w.apply_vmw_markers(&mut sel, &out);
    let (_, b) = w.marker_span(&sel).unwrap();
    assert!((b - 1234.6).abs() < 1e-12, "{b}");
    // The pointer's marker rounded onto the locked sample: the locked fraction stays.
    let mut sel = Selection::default().with_time(900, 1000);
    w.set_refinements(key, vec![(900, 0.2)]);
    let out = VmwOut {
        markers: Some((900, 900)),
        marker_pos: Some((900.2, 900.0)),
        ..Default::default()
    };
    w.apply_vmw_markers(&mut sel, &out);
    assert_eq!(sel.time, Some((900, 900)));
    // (A zero-length pair has no span: the marker's own position.)
    let p = w.marker_pos(900);
    assert!((p - 900.2).abs() < 1e-12, "locked fraction kept: {p}");
}

/// V-15 (review): refinements restored by Undo were measured on CCF A; a CCF B computed
/// since must not take them (the step's offsets carry A's key and are dropped).
#[test]
fn v15_undo_refinements_of_a_replaced_ccf_are_dropped() {
    use super::tests::u23_periodic;
    let x = u23_periodic();
    let s = Signal::new(x.clone(), 8000.0, "x");
    let overlay = |frag: (usize, usize)| {
        let vals = sa_dsp::correlate::ccf(&x, frag, &sa_dsp::no_progress).unwrap();
        let pyr = Pyramid::build(vals.len(), |i| vals[i]);
        CcfOverlay {
            values: vals.into(),
            pyr: Arc::new(pyr),
            frag,
        }
    };
    let mut win = Win {
        ctx: egui::Context::default(),
        time: 0.0,
        w: WaveView::new(1, &s, WaveMode::Signal),
        s: s.clone(),
        sel: Selection::default().with_time(3995, 4860),
    };
    win.w.ccf = Some(overlay((4000, 4400)));
    win.settle();
    let mut sel = win.sel;
    assert!(win.w.snap_markers(&mut sel, &s, None));
    win.sel = sel;
    win.frame(Vec::new());
    assert!(win.w.has_refined(&win.sel), "snapped on CCF A");
    // The state an Undo step holds (A's offsets with A's key).
    let (key_a, list_a) = win.w.refinements();
    let list_a = list_a.to_vec();
    assert!(!list_a.is_empty());
    // CCF B: the refinements go.
    win.w.ccf = Some(overlay((8000, 8400)));
    win.frame(Vec::new());
    assert!(!win.w.has_refined(&win.sel), "new CCF");
    // Undo writes A's state back: dropped, B is not A.
    win.w.set_refinements(key_a, list_a.clone());
    win.frame(Vec::new());
    assert!(!win.w.has_refined(&win.sel), "stale A offsets on B");
    // With the curve of now they are taken.
    let key_b = win.w.refinements().0;
    win.w.set_refinements(key_b, list_a);
    assert!(win.w.has_refined(&win.sel));
}

/// V-15 (review): the curve key is a generation, not the buffer's address. CCF A, Peak snap,
/// a marker edit (the Undo step's `before` holds A's offsets), CCF B, then CCF C sharing A's
/// very buffer (same address and length: the worst case of an allocator reusing A's memory),
/// Undo → A's offsets are not taken onto C. Both a direct assignment of the overlay and
/// `set_ccf` count as a new curve.
#[test]
fn v15_undo_refinements_survive_no_address_reuse() {
    use super::tests::u23_periodic;
    let x = u23_periodic();
    let s = Signal::new(x.clone(), 8000.0, "x");
    let overlay = |frag: (usize, usize)| {
        let vals = sa_dsp::correlate::ccf(&x, frag, &sa_dsp::no_progress).unwrap();
        let pyr = Pyramid::build(vals.len(), |i| vals[i]);
        CcfOverlay {
            values: vals.into(),
            pyr: Arc::new(pyr),
            frag,
        }
    };
    for direct in [false, true] {
        let mut win = Win {
            ctx: egui::Context::default(),
            time: 0.0,
            w: WaveView::new(1, &s, WaveMode::Signal),
            s: s.clone(),
            sel: Selection::default().with_time(3995, 4860),
        };
        let a = overlay((4000, 4400));
        let set = |w: &mut WaveView, c: CcfOverlay| {
            if direct {
                w.ccf = Some(c);
            } else {
                w.set_ccf(Some(c));
            }
        };
        set(&mut win.w, a.clone());
        win.settle();
        let mut sel = win.sel;
        assert!(win.w.snap_markers(&mut sel, &s, None));
        win.sel = sel;
        win.frame(Vec::new());
        assert!(win.w.has_refined(&win.sel), "{direct}: snapped on A");
        // The Undo step's `before` (A's offsets with A's key); the edit moves a marker.
        let (key_a, list_a) = win.w.refinements();
        let list_a = list_a.to_vec();
        let before_sel = win.sel;
        let (l, r) = win.sel.time.unwrap();
        win.sel = win.sel.with_time(l, r + 7);
        win.frame(Vec::new());
        // B, then C on A's buffer (same address and length as A).
        set(&mut win.w, overlay((8000, 8400)));
        win.frame(Vec::new());
        set(&mut win.w, a.clone());
        win.frame(Vec::new());
        assert_eq!(
            win.w.ccf.as_ref().unwrap().values.as_ptr(),
            a.values.as_ptr(),
            "C shares A's address"
        );
        // Undo.
        win.sel = before_sel;
        win.w.set_refinements(key_a, list_a);
        win.frame(Vec::new());
        assert!(!win.w.has_refined(&win.sel), "{direct}: A's offsets on C");
    }
}
