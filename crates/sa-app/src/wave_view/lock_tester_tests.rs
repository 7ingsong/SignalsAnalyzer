//! Tester suite of the marker-lock fixes (U-2, U-13, U-25, D-20) at the WaveForm window level:
//! a double-click hide / show keeps the locked (red) V marker and the fixed (red) H marker,
//! sessions keep the fixed H marker. Cases the developer's suite does not cover:
//!
//! * several hide / show cycles mixed with a lock / unlock and a fix / free while shown;
//! * a lock, then a drag of the other marker (V and H), then a hide / show;
//! * a wheel pan and a zoom after a show: the lock works again (not only its colour); a drag
//!   on the locked / fixed triangle after a show moves nothing;
//! * a fixed H marker alone (no V markers) hidden and shown;
//! * a plain WF with Sum: a double-click hides V only, Sum's fixed H marker stays fixed
//!   throughout, the V lock comes back;
//! * a session saved while the markers are hidden;
//! * hand-edited sessions: a fixed value that is not one of the markers, NaN (in memory and
//!   as JSON text), `null`, a fixed value with no markers.

use super::*;
use crate::ui_kit::harness::Harness;
use egui::{Event, Modifiers};

const SR: f64 = 8000.0;
const LEVELS: [f32; 4] = [1000.0, 1100.0, 1200.0, 1300.0];
const TOL: f64 = 0.5;

/// A phase-detector-like output: 4 channels 100 Hz apart, 200 samples each, 2 s.
fn pd_signal() -> Signal {
    let v: Vec<f32> = (0..16_000usize)
        .map(|i| LEVELS[(i / 200) % 4] + ((i * 37 % 11) as f32 - 5.0) * 0.4)
        .collect();
    Signal::new(v.into(), SR, "pd")
}

struct Win {
    w: WaveView,
    s: Signal,
    sel: Selection,
    h: Harness,
}

impl Win {
    fn new(hz: bool) -> Win {
        let s = pd_signal();
        let mut w = WaveView::new(1, &s, WaveMode::Signal);
        w.hz_scale = hz;
        let mut win = Win {
            w,
            s,
            sel: Selection::default(),
            h: Harness::new(),
        };
        win.settle();
        win
    }

    fn frame(&mut self, ev: Vec<Event>) {
        let (w, sel, s) = (&mut self.w, &mut self.sel, &self.s);
        self.h.frame(ev, &mut |ui: &mut egui::Ui| {
            let _ = w.ui(ui, sel, s);
        });
    }

    fn settle(&mut self) {
        let t0 = std::time::Instant::now();
        while !self.w.is_settled() {
            assert!(t0.elapsed().as_secs() < 30, "overview job");
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        for _ in 0..4 {
            self.frame(Vec::new());
        }
    }

    fn ym(&self) -> YMap {
        self.w.last_ym.expect("a frame was drawn")
    }

    fn rect(&self) -> Rect {
        self.w.last_canvas
    }

    fn y(&self, v: f64) -> f32 {
        self.ym().y(v)
    }

    fn x(&self, i: f64) -> f32 {
        let v = self.w.view.expect("view");
        self.rect().left() + ((i - v.x0) / v.spp) as f32
    }

    /// x of the left plot edge band (▶ triangles of the H markers).
    fn band_x(&self) -> f32 {
        self.rect().left() + 4.0
    }

    /// The ▼ triangle of the V marker at sample `t`.
    fn tri(&self, t: usize) -> Pos2 {
        Pos2::new(self.x(t as f64), self.rect().top() + 4.0)
    }

    fn drag(&mut self, p0: Pos2, p1: Pos2, button: PointerButton, mods: Modifiers) {
        self.frame(vec![Event::ModifiersChanged(mods)]);
        let btn = |pos, pressed| Event::PointerButton {
            pos,
            button,
            pressed,
            modifiers: mods,
        };
        self.frame(vec![Event::PointerMoved(p0)]);
        self.frame(vec![btn(p0, true)]);
        for k in 1..=5 {
            self.frame(vec![Event::PointerMoved(p0 + (p1 - p0) * (k as f32 / 5.0))]);
        }
        self.frame(vec![btn(p1, false)]);
        self.frame(vec![Event::ModifiersChanged(Modifiers::NONE)]);
        // Well apart from the next click.
        for _ in 0..10 {
            self.frame(Vec::new());
        }
    }

    fn left_drag(&mut self, p0: Pos2, p1: Pos2) {
        self.drag(p0, p1, PointerButton::Primary, Modifiers::NONE);
    }

    fn click(&mut self, p: Pos2, button: PointerButton) {
        for _ in 0..10 {
            self.frame(Vec::new());
        }
        let (w, sel, s) = (&mut self.w, &mut self.sel, &self.s);
        self.h.click(p, button, &mut |ui: &mut egui::Ui| {
            let _ = w.ui(ui, sel, s);
        });
        self.frame(Vec::new());
    }

    fn double_click(&mut self, p: Pos2) {
        let btn = |pressed| Event::PointerButton {
            pos: p,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        };
        for _ in 0..10 {
            self.frame(Vec::new());
        }
        self.frame(vec![Event::PointerMoved(p)]);
        for pressed in [true, false, true, false] {
            self.frame(vec![btn(pressed)]);
        }
        self.frame(Vec::new());
    }

    /// A wheel gesture at `p` (`dy` < 0 pans to later times; with Cmd it zooms), run out.
    fn wheel(&mut self, p: Pos2, dy: f32, mods: Modifiers) {
        self.frame(vec![Event::ModifiersChanged(mods)]);
        self.frame(vec![
            Event::PointerMoved(p),
            Event::MouseWheel {
                unit: egui::MouseWheelUnit::Point,
                delta: Vec2::new(0.0, dy),
                phase: egui::TouchPhase::Move,
                source: egui::MouseWheelSource::Unknown,
                modifiers: mods,
            },
        ]);
        for _ in 0..30 {
            self.frame(Vec::new());
        }
        self.frame(vec![Event::ModifiersChanged(Modifiers::NONE)]);
    }

    fn pair(&self) -> Option<(f64, f64)> {
        self.w.hist_markers()
    }

    /// Set the H markers to `(lo, hi)` with a Shift-drag (right-drag in Sum on a plain WF).
    fn set_h(&mut self, lo: f64, hi: f64) {
        let r = self.rect();
        let (x0, x1) = (r.left() + 0.5 * r.width(), r.left() + 0.53 * r.width());
        let (p0, p1) = (Pos2::new(x0, self.y(lo)), Pos2::new(x1, self.y(hi)));
        if self.w.hz_scale {
            self.drag(p0, p1, PointerButton::Primary, Modifiers::SHIFT);
        } else {
            self.drag(p0, p1, PointerButton::Secondary, Modifiers::NONE);
        }
    }

    /// Right click on the ▶ triangle of the H marker at `v` (fix / free it).
    fn fix_h(&mut self, v: f64) {
        let p = Pos2::new(self.band_x(), self.y(v));
        self.click(p, PointerButton::Secondary);
    }

    /// Right click on the ▼ triangle of the V marker at `t` (lock / unlock it).
    fn lock_v(&mut self, t: usize) {
        let p = self.tri(t);
        self.click(p, PointerButton::Secondary);
    }

    /// A point in the plot clear of every marker.
    fn empty(&self) -> Pos2 {
        let r = self.rect();
        Pos2::new(r.left() + 0.9 * r.width(), self.y(1150.0))
    }

    /// Hide and show again.
    fn hide_show(&mut self) {
        let c = self.empty();
        self.double_click(c);
        assert_eq!(self.sel.time, None, "hidden");
        self.double_click(c);
    }
}

fn near(a: f64, b: f64) -> bool {
    (a - b).abs() <= TOL
}

fn assert_pair(got: Option<(f64, f64)>, want: (f64, f64), what: &str) {
    let (lo, hi) = got.unwrap_or_else(|| panic!("{what}: no H markers"));
    assert!(
        near(lo, want.0) && near(hi, want.1),
        "{what}: {lo}..{hi}, want {want:?}"
    );
}

fn fixed_near(w: &Win, want: f64, what: &str) {
    let f =
        w.w.h_fixed()
            .unwrap_or_else(|| panic!("{what}: no fixed H"));
    assert!(near(f, want), "{what}: fixed {f}, want {want}");
}

/// Several hide / show cycles, with a lock / unlock and a fix / free while shown: each show
/// brings back exactly the locks that were on when the markers were hidden.
#[test]
fn cycles_with_lock_and_fix_changes_while_shown() {
    let mut w = Win::new(true);
    w.sel = Selection::default().with_time(3000, 7000);
    w.set_h(1100.0, 1200.0);
    w.lock_v(3000);
    w.fix_h(1200.0);
    assert_eq!(w.w.locked_marker(), Some(3000));
    fixed_near(&w, 1200.0, "set");

    w.hide_show();
    assert_eq!(w.w.locked_marker(), Some(3000), "cycle 1: V");
    fixed_near(&w, 1200.0, "cycle 1: H");

    // Free both while shown: the next cycle brings back nothing locked.
    w.lock_v(3000);
    w.fix_h(1200.0);
    assert_eq!((w.w.locked_marker(), w.w.h_fixed()), (None, None), "freed");
    w.hide_show();
    assert_eq!(w.sel.time, Some((3000, 7000)), "cycle 2: V shown");
    assert_pair(w.pair(), (1100.0, 1200.0), "cycle 2: H shown");
    assert_eq!(w.w.locked_marker(), None, "cycle 2: no stale V lock");
    assert_eq!(w.w.h_fixed(), None, "cycle 2: no stale H fix");

    // The other markers this time; three cycles in a row.
    w.lock_v(7000);
    w.fix_h(1100.0);
    for k in 3..6 {
        w.hide_show();
        assert_eq!(w.sel.time, Some((3000, 7000)), "cycle {k}");
        assert_eq!(w.w.locked_marker(), Some(7000), "cycle {k}: V");
        fixed_near(&w, 1100.0, &format!("cycle {k}: H"));
    }

    // Only V locked, H free: the show fixes no H marker.
    w.fix_h(1100.0);
    assert_eq!(w.w.h_fixed(), None);
    w.hide_show();
    assert_eq!(w.w.locked_marker(), Some(7000), "V only: V");
    assert_eq!(w.w.h_fixed(), None, "V only: no H fixed");
    // Only H fixed, V free.
    w.lock_v(7000);
    w.fix_h(1200.0);
    w.hide_show();
    assert_eq!(w.w.locked_marker(), None, "H only: V free");
    fixed_near(&w, 1200.0, "H only: H");
}

/// A lock, then a drag of the other V marker by its triangle and of the other H marker by
/// its triangle, then a hide / show: the locks stay on the markers they were on, the moved
/// markers keep their new places.
#[test]
fn drag_of_the_other_marker_then_hide_show() {
    let mut w = Win::new(true);
    w.sel = Selection::default().with_time(3000, 7000);
    w.set_h(1100.0, 1200.0);
    w.lock_v(3000);
    w.fix_h(1200.0);
    // The other V marker: 7000 → ~9000 by its ▼ triangle.
    let (p0, p1) = (w.tri(7000), w.tri(9000));
    w.left_drag(p0, p1);
    let (a, b) = w.sel.time.expect("V");
    assert_eq!(a, 3000, "the locked V marker did not move");
    assert!(b.abs_diff(9000) <= 20, "the other one moved: {b}");
    // The other H marker: 1100 → 1050 by its ▶ triangle.
    let x = w.band_x();
    w.left_drag(Pos2::new(x, w.y(1100.0)), Pos2::new(x, w.y(1050.0)));
    assert_pair(w.pair(), (1050.0, 1200.0), "the other H moved");
    fixed_near(&w, 1200.0, "fixed kept after the drag");
    let (v, h) = (w.sel.time, w.w.h_markers());

    w.hide_show();
    assert_eq!((w.sel.time, w.w.h_markers()), (v, h), "shown as they were");
    assert_eq!(w.w.locked_marker(), Some(3000), "V lock back");
    fixed_near(&w, 1200.0, "H fix back");
    // And the locked V marker now beyond the other one (dragged past it): still back.
    let (p0, p1) = (w.tri(b), w.tri(1000));
    w.left_drag(p0, p1);
    let t = w.sel.time.expect("V");
    assert!(t.0.abs_diff(1000) <= 20 && t.1 == 3000, "swapped: {t:?}");
    assert_eq!(w.w.locked_marker(), Some(3000));
    w.hide_show();
    assert_eq!(w.sel.time, Some(t));
    assert_eq!(w.w.locked_marker(), Some(3000), "V lock back after a swap");
}

/// After a show the lock works again, not only its colour: a wheel pan moves only the free V
/// marker, a zoom moves none, a drag on the locked ▼ / fixed ▶ triangle moves nothing.
#[test]
fn locks_work_again_after_show() {
    let mut w = Win::new(true);
    w.w.set_time_span((0.25, 1.0));
    w.settle();
    w.sel = Selection::default().with_time(3000, 5000);
    w.set_h(1100.0, 1200.0);
    w.lock_v(3000);
    w.fix_h(1100.0);
    w.hide_show();
    assert_eq!(w.w.locked_marker(), Some(3000));

    // Pan (markers stay on screen, the default): the locked one keeps its sample.
    let x0 = w.w.view.unwrap().x0;
    let c = w.rect().center();
    w.wheel(c, -200.0, Modifiers::NONE);
    let moved = w.w.view.unwrap().x0 - x0;
    assert!(moved > 100.0, "panned: {moved}");
    let (a, b) = w.sel.time.unwrap();
    assert_eq!(a, 3000, "locked marker kept its sample on a pan");
    assert!(
        (b as f64 - 5000.0 - moved).abs() <= 2.0,
        "the free one rode: {b} vs {moved}"
    );
    assert_eq!(w.w.locked_marker(), Some(3000));

    // A drag on the locked ▼ triangle moves nothing.
    assert!(
        w.x(3000.0) > w.rect().left() + 10.0,
        "the locked marker on screen"
    );
    let p0 = w.tri(3000);
    w.left_drag(p0, p0 + Vec2::new(80.0, 0.0));
    assert_eq!(w.sel.time.unwrap().0, 3000, "locked V not dragged");
    // A drag on the fixed ▶ triangle moves nothing.
    let h = w.w.h_markers();
    let x = w.band_x();
    w.left_drag(Pos2::new(x, w.y(1100.0)), Pos2::new(x, w.y(1250.0)));
    assert_eq!(w.w.h_markers(), h, "fixed H not dragged");
    fixed_near(&w, 1100.0, "still fixed");
    // Zoom: no marker moves.
    let before = w.sel.time;
    let spp = w.w.view.unwrap().spp;
    w.wheel(c, -100.0, Modifiers::COMMAND);
    assert!(
        (w.w.view.unwrap().spp - spp).abs() > 1e-9,
        "zoomed: spp {spp}"
    );
    assert_eq!(w.sel.time, before, "a zoom moves no marker");
}

/// Only H markers (no V) with the upper one fixed: hidden and shown, it comes back fixed;
/// the hidden state has nothing fixed.
#[test]
fn h_only_fixed_round_trip() {
    let mut w = Win::new(true);
    w.set_h(1100.0, 1300.0);
    assert_eq!(w.sel.time, None);
    w.fix_h(1300.0);
    fixed_near(&w, 1300.0, "set");
    let c = w.empty();
    w.double_click(c);
    assert_eq!(w.pair(), None, "hidden");
    assert_eq!(w.w.h_fixed(), None, "nothing fixed while hidden");
    // A right click in the band while hidden fixes nothing.
    w.fix_h(1300.0);
    assert_eq!(w.w.h_fixed(), None);
    w.double_click(c);
    assert_pair(w.pair(), (1100.0, 1300.0), "shown");
    fixed_near(&w, 1300.0, "comes back fixed");
}

/// A plain WF with Sum: the double-click hides only the V markers; Sum's fixed H marker stays
/// fixed the whole time; the locked V marker comes back locked.
#[test]
fn plain_wf_with_sum_keeps_both() {
    let mut w = Win::new(false);
    w.w.sum = true;
    w.settle();
    w.sel = Selection::default().with_time(3000, 7000);
    w.set_h(1050.0, 1250.0);
    assert_pair(w.pair(), (1050.0, 1250.0), "Sum pair");
    w.fix_h(1050.0);
    fixed_near(&w, 1050.0, "Sum fixed");
    w.lock_v(7000);
    assert_eq!(w.w.locked_marker(), Some(7000));
    let c = w.empty();
    for k in 0..3 {
        w.double_click(c);
        assert_eq!(w.sel.time, None, "{k}: V hidden");
        assert_pair(w.pair(), (1050.0, 1250.0), "H stays in Sum");
        fixed_near(&w, 1050.0, "fixed while V hidden");
        w.double_click(c);
        assert_eq!(w.sel.time, Some((3000, 7000)), "{k}: V shown");
        assert_eq!(w.w.locked_marker(), Some(7000), "{k}: V lock back");
        fixed_near(&w, 1050.0, "fixed after the show");
    }
    // Freeing Sum's H marker while V is hidden sticks after the show (no stale fix).
    w.double_click(c);
    w.fix_h(1050.0);
    assert_eq!(w.w.h_fixed(), None, "freed while V hidden");
    w.double_click(c);
    assert_eq!(w.w.h_fixed(), None, "the show does not fix it again");
    assert_eq!(w.w.locked_marker(), Some(7000));
    // Fixing it while V is hidden sticks too.
    w.double_click(c);
    w.fix_h(1250.0);
    w.double_click(c);
    fixed_near(&w, 1250.0, "fixed while V hidden, kept");
}

/// A session saved while the markers are hidden (Hz scale): it holds no markers and no
/// locks; restored, nothing is shown or locked and a double-click shows nothing (the hidden
/// markers are not part of a session). Pins the current behaviour.
#[test]
fn session_saved_while_hidden() {
    let mut w = Win::new(true);
    w.sel = Selection::default().with_time(3000, 7000);
    w.set_h(1100.0, 1200.0);
    w.lock_v(3000);
    w.fix_h(1200.0);
    let c = w.empty();
    w.double_click(c);
    let st = w.w.session_state();
    assert_eq!(st.locked, None, "no lock saved while hidden");
    assert_eq!(st.hist_markers, [None, None]);
    assert_eq!(st.hist_fixed, None);
    let json = serde_json::to_value(&st).unwrap();
    assert!(json["hist_fixed"].is_null());
    let back: WaveState = serde_json::from_value(json).unwrap();
    let mut w2 = Win::new(true);
    let (s, sel) = (w2.s.clone(), w2.sel);
    w2.w.restore_session(&back, &s, &sel);
    w2.settle();
    assert_eq!((w2.sel.time, w2.pair()), (None, None));
    let c2 = w2.empty();
    w2.double_click(c2);
    assert_eq!((w2.sel.time, w2.pair()), (None, None), "nothing to show");
    assert_eq!((w2.w.locked_marker(), w2.w.h_fixed()), (None, None));
    // The saving window still shows its own markers back, locked.
    w.double_click(c);
    assert_eq!(w.w.locked_marker(), Some(3000));
    fixed_near(&w, 1200.0, "the saving window");
}

/// Hand-edited sessions: a fixed value that is not one of the markers, NaN (in memory), a
/// fixed value without markers and `null` load unfixed; a JSON string "NaN" is rejected by
/// the parser (no panic); a value equal to a marker loads fixed.
#[test]
fn hand_edited_hist_fixed() {
    let mut w = Win::new(true);
    w.set_h(1100.0, 1200.0);
    w.fix_h(1200.0);
    let base = serde_json::to_value(w.w.session_state()).unwrap();
    let (s, sel) = (w.s.clone(), w.sel);
    let load = |v: serde_json::Value| -> Option<f64> {
        let st: WaveState = serde_json::from_value(v).unwrap();
        let mut w2 = WaveView::new(2, &s, WaveMode::Signal);
        w2.hz_scale = true;
        w2.restore_session(&st, &s, &sel);
        w2.h_fixed()
    };
    let m = w.w.h_markers();
    let (lo, hi) = (m[0].unwrap(), m[1].unwrap());
    let with = |f: serde_json::Value| {
        let mut v = base.clone();
        v["hist_fixed"] = f;
        v
    };
    assert_eq!(load(with(serde_json::json!(hi))), Some(hi), "a marker");
    assert_eq!(load(with(serde_json::json!(lo))), Some(lo), "the other");
    assert_eq!(load(with(serde_json::json!(1234.5))), None, "not a marker");
    assert_eq!(load(with(serde_json::json!(hi + 1e-9))), None, "almost");
    assert_eq!(load(with(serde_json::Value::Null)), None, "null");
    assert_eq!(load(with(serde_json::json!(1e308))), None, "huge");
    // A fixed value with no markers.
    let mut v = with(serde_json::json!(hi));
    v["hist_markers"] = serde_json::json!([null, null]);
    assert_eq!(load(v), None, "no markers");
    // A fixed value equal to a marker whose partner is off.
    let mut v = with(serde_json::json!(hi));
    v["hist_markers"] = serde_json::json!([null, hi]);
    assert_eq!(load(v), Some(hi), "one marker");
    // NaN cannot be written as a JSON number; as a string the state does not parse.
    let r: Result<WaveState, _> = serde_json::from_value(with(serde_json::json!("NaN")));
    assert!(r.is_err(), "\"NaN\" is rejected");
    // NaN in memory (e.g. a future format) fixes nothing; NaN markers are dropped.
    let mut st: WaveState = serde_json::from_value(base.clone()).unwrap();
    st.hist_fixed = Some(f64::NAN);
    let mut w2 = WaveView::new(3, &s, WaveMode::Signal);
    w2.hz_scale = true;
    w2.restore_session(&st, &s, &sel);
    assert_eq!(w2.h_fixed(), None, "NaN fixes nothing");
    assert_eq!(w2.h_markers(), m);
    st.hist_markers = [Some(f64::NAN), Some(hi)];
    st.hist_fixed = Some(f64::NAN);
    w2.restore_session(&st, &s, &sel);
    assert_eq!(w2.h_markers(), [None, Some(hi)], "NaN marker dropped");
    assert_eq!(w2.h_fixed(), None);
    // Infinity.
    st.hist_markers = m;
    st.hist_fixed = Some(f64::INFINITY);
    w2.restore_session(&st, &s, &sel);
    assert_eq!(w2.h_fixed(), None, "inf fixes nothing");
    // The setter alone: a stale value frees, a marker value fixes.
    w2.set_h_fixed(Some(lo));
    assert_eq!(w2.h_fixed(), Some(lo));
    w2.set_h_fixed(Some(-1.0));
    assert_eq!(w2.h_fixed(), None, "a stale value frees");
}

/// A hand-edited V lock that is not one of the markers, or past the end, is dropped; a lock
/// on a marker with a NaN-free fraction loads.
#[test]
fn hand_edited_v_lock() {
    let w = Win::new(true);
    let (s, sel) = (w.s.clone(), Selection::default().with_time(3000, 7000));
    let st0 = WaveState {
        locked: Some(3000),
        ..w.w.session_state()
    };
    let mut x = Win::new(true);
    x.w.restore_session(&st0, &s, &sel);
    x.sel = sel;
    x.frame(Vec::new());
    assert_eq!(x.w.locked_marker(), Some(3000), "on a marker");
    for bad in [Some(4000), Some(1_000_000)] {
        let st = WaveState {
            locked: bad,
            ..st0.clone()
        };
        let mut x = Win::new(true);
        x.w.restore_session(&st, &s, &sel);
        x.sel = sel;
        x.frame(Vec::new());
        assert_eq!(x.w.locked_marker(), None, "{bad:?}");
    }
}
