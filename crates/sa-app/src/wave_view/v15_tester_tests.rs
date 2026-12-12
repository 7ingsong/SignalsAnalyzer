//! V-15 tester suite (WaveForm window level): the fraction of a ▼ snapped to the VMW
//! raster's edge is the marker's U-23 refinement — dropped when the curve changes (a CCF set
//! or cleared), kept through a session (WaveState JSON) round trip; `apply_vmw_markers`
//! offset limits.

use super::*;
use crate::vmw_view::VmwOut;
use eframe::egui::{Event, Modifiers, PointerButton, Pos2, RawInput, Rect, pos2, vec2};
use std::time::{Duration, Instant};

const SR: f64 = 8000.0;
/// A TS that is not a whole number of samples: 210.765424 samples.
const TS: f64 = 0.026_345_678;

struct Win {
    ctx: egui::Context,
    time: f64,
    w: WaveView,
    s: Signal,
    sel: Selection,
}

impl Win {
    fn new(s: &Signal, sel: Selection) -> Win {
        Win {
            ctx: egui::Context::default(),
            time: 0.0,
            w: WaveView::new(1, s, WaveMode::Signal),
            s: s.clone(),
            sel,
        }
    }

    fn frame(&mut self, events: Vec<Event>) {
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
        out.drop_without_applying_deltas();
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

    /// VMW on the markers, TS typed to [`TS`], the later ▼ dragged to the right edge: dT =
    /// TS (the earlier marker is row 0's start).
    fn snap_right(&mut self) {
        let sel = self.sel;
        self.w.open_vmw(&self.s.clone(), &sel);
        self.settle();
        self.w.vmw_mut().unwrap().apply_kv("period", "26.345678");
        self.settle();
        let v = self.w.vmw_mut().unwrap();
        let r = v.raster_rect();
        let start = v.start();
        let (_, e) = self.sel.time.unwrap();
        let col = crate::vmw_view::marker_column(e as f64 / SR, start, TS) as f32;
        let band = r.top() + 4.0;
        self.drag(
            pos2(r.left() + col * r.width(), band),
            pos2(r.right() - 2.0, band),
        );
    }

    fn dt(&self) -> Option<f64> {
        self.w.marker_dt(&self.sel)
    }
}

fn square() -> Signal {
    let x: Vec<f32> = (0..16_000)
        .map(|k| if (k / 160) % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    Signal::new(x.into(), SR, "x")
}

fn overlay(x: &Samples, frag: (usize, usize)) -> CcfOverlay {
    let vals = sa_dsp::correlate::ccf(x, frag, &sa_dsp::no_progress).unwrap();
    let pyr = Pyramid::build(vals.len(), |i| vals[i]);
    CcfOverlay {
        values: vals.into(),
        pyr: Arc::new(pyr),
        frag,
    }
}

/// A snap's fraction is dropped by a CCF computed (set_ccf) after it, and by Clear CCF; a new
/// snap on the new curve is kept. Hand value: the right edge is 0.1 s + TS = 1010.7654…
/// samples (sample 1011, fraction −0.2346).
#[test]
fn v15t_snap_fraction_dropped_by_a_ccf_change() {
    let s = square();
    let mut win = Win::new(&s, Selection::default().with_time(800, 1000));
    win.snap_right();
    assert_eq!(win.sel.time, Some((800, 1011)));
    let (_, list) = win.w.refinements();
    assert_eq!(list.len(), 1, "{list:?}");
    assert_eq!(list[0].0, 1011);
    let want_off = (0.1 + TS) * SR - 1011.0;
    assert!(
        (list[0].1 - want_off).abs() < 1e-9,
        "{list:?} vs {want_off}"
    );
    assert!((win.dt().unwrap() - TS).abs() < 1e-9);
    // A CCF computed now: the fraction goes on the next frame.
    win.w.set_ccf(Some(overlay(&s.samples, (800, 1000))));
    win.frame(Vec::new());
    assert!(win.w.refinements().1.is_empty(), "dropped by the new CCF");
    assert_eq!(win.dt(), Some(211.0 / SR), "dT on samples");
    // Snap again on this curve: kept while the curve stays.
    win.w.vmw_mode = false;
    win.frame(Vec::new());
    win.snap_right();
    assert!(
        (win.dt().unwrap() - TS).abs() < 1e-9,
        "kept on the same curve"
    );
    for _ in 0..5 {
        win.frame(Vec::new());
    }
    assert!((win.dt().unwrap() - TS).abs() < 1e-9, "still kept");
    // Clear CCF: dropped.
    win.w.set_ccf(None);
    win.frame(Vec::new());
    assert!(win.w.refinements().1.is_empty(), "dropped by Clear CCF");
}

/// Session round trip: WaveState → JSON → a fresh window: the snapped fraction is restored
/// (dT = TS to 1e-9 s), the VMW mode, TS and the start of row 0 too; the restored window's
/// first frame takes the list (key `None` → the curve of now).
#[test]
fn v15t_session_round_trip_keeps_the_snap() {
    let s = square();
    let mut win = Win::new(&s, Selection::default().with_time(800, 1000));
    win.snap_right();
    let dt = win.dt().unwrap();
    assert!((dt - TS).abs() < 1e-9);
    let st = win.w.session_state();
    let json = serde_json::to_string(&st).unwrap();
    let st2: WaveState = serde_json::from_str(&json).unwrap();
    // serde_json (without `float_roundtrip`) may change the last bit of an f64: 1e-12.
    assert_eq!(st2.refined.len(), st.refined.len());
    for (x, y) in st2.refined.iter().zip(&st.refined) {
        assert!(x.0 == y.0 && (x.1 - y.1).abs() < 1e-12, "{x:?} vs {y:?}");
    }
    let mut win2 = Win::new(&s, win.sel);
    win2.w.restore_session(&st2, &s, &win.sel);
    win2.settle();
    let dt2 = win2.dt().expect("dT");
    assert!(
        (dt2 - dt).abs() < 1e-15,
        "the same dT after the restore: {dt2} vs {dt}"
    );
    let v = win2.w.vmw_mut().expect("VMW restored");
    assert!((v.period() - TS).abs() < 1e-15, "TS {}", v.period());
    assert_eq!(v.start(), 0.1);
    // The marker key of the restored window is set; a refinement set with it stays.
    let (k, l) = win2.w.refinements();
    assert!(k.is_some() && l.len() == 1, "{k:?} {l:?}");
}

/// A session with a bad offset (|o| > 0.5, NaN, a sample beyond the record) loads without it.
#[test]
fn v15t_session_with_bad_offsets() {
    let s = square();
    let mut st = WaveState {
        refined: vec![(1000, 0.7), (1001, f64::NAN), (99_999, 0.1), (1011, -0.25)],
        ..Default::default()
    };
    st.vmw_mode = false;
    let sel = Selection::default().with_time(800, 1011);
    let mut win = Win::new(&s, sel);
    win.w.restore_session(&st, &s, &sel);
    win.settle();
    assert_eq!(win.w.refinements().1, &[(1011, -0.25)]);
    assert!((win.dt().unwrap() - 210.75 / SR).abs() < 1e-12);
}

/// `apply_vmw_markers` offset limits: ±0.5 kept (a VMW position halfway between samples), a
/// position within 1e-9 of its sample counts as on it (clears an older fraction), an
/// inconsistent pair (position more than half a sample off the reported sample) is dropped;
/// no markers reported: nothing changes.
#[test]
fn v15t_apply_vmw_markers_offset_limits() {
    let s = square();
    let mut w = WaveView::new(1, &s, WaveMode::Signal);
    let mut sel = Selection::default().with_time(800, 1000);
    let key = w.refinements().0;
    let apply = |w: &mut WaveView, sel: &mut Selection, m: (usize, usize), p: (f64, f64)| {
        w.apply_vmw_markers(
            sel,
            &VmwOut {
                markers: Some(m),
                marker_pos: Some(p),
                ..Default::default()
            },
        );
    };
    apply(&mut w, &mut sel, (1200, 800), (1199.5, 800.0));
    assert_eq!(w.marker_span(&sel), Some((800.0, 1199.5)));
    apply(&mut w, &mut sel, (1200, 800), (1200.5, 800.0));
    assert_eq!(w.marker_span(&sel), Some((800.0, 1200.5)));
    apply(&mut w, &mut sel, (1200, 800), (1200.0 + 5e-10, 800.0));
    assert_eq!(w.marker_span(&sel), Some((800.0, 1200.0)), "on the sample");
    apply(&mut w, &mut sel, (1200, 800), (1200.7, 800.0));
    assert_eq!(
        w.marker_span(&sel),
        Some((800.0, 1200.0)),
        "an offset > 0.5 is not taken"
    );
    // Nothing reported.
    w.set_refinements(key, vec![(1200, 0.3)]);
    w.apply_vmw_markers(&mut sel, &VmwOut::default());
    assert_eq!(sel.time, Some((800, 1200)));
    assert_eq!(w.marker_span(&sel), Some((800.0, 1200.3)));
    // Markers without positions (an older VmwOut): the fraction of a marker that stays on
    // its sample is kept, that of a sample no marker is on is pruned.
    w.apply_vmw_markers(
        &mut sel,
        &VmwOut {
            markers: Some((1200, 900)),
            ..Default::default()
        },
    );
    assert_eq!(w.marker_span(&sel), Some((900.0, 1200.3)));
    w.apply_vmw_markers(
        &mut sel,
        &VmwOut {
            markers: Some((1300, 900)),
            ..Default::default()
        },
    );
    assert!(w.refinements().1.is_empty());
}
