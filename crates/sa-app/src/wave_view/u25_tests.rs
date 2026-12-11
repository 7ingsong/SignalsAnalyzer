//! U-25: the H markers of a WF window on a Hz scale (phase-detector output) work as the
//! sonogram's — rectangle / thin vertical / Shift / right drags, the ▶ triangles of the left
//! band and the Hz scale (one marker, both), double-click, Info, Count freqs — and a plain WF
//! keeps its behaviour.

use super::*;
use crate::ui_kit::harness::Harness;
use egui::{CursorIcon, Event, Modifiers};

const SR: f64 = 8000.0;
/// The four channels of the synthetic phase-detector output (Hz).
const LEVELS: [f32; 4] = [1000.0, 1100.0, 1200.0, 1300.0];
/// Largest error of a marker set at a pixel (Hz; a pixel is ≈ 0.4 Hz here).
const TOL: f64 = 0.5;

/// A phase-detector-like output: 4 channels 100 Hz apart, 200 samples each, ±2 Hz of
/// deterministic jitter, 2 s.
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
    /// A WF window of [`pd_signal`], on a Hz scale when `hz`, after its overview is built.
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

    /// Screen y of value `v`.
    fn y(&self, v: f64) -> f32 {
        self.ym().y(v)
    }

    /// Screen x of sample `i`.
    fn x(&self, i: f64) -> f32 {
        let v = self.w.view.expect("view");
        self.rect().left() + ((i - v.x0) / v.spp) as f32
    }

    /// Sample at screen x (as the WF rounds it).
    fn sample(&self, x: f32) -> usize {
        let v = self.w.view.expect("view");
        (v.x0 + f64::from(x - self.rect().left()) * v.spp).round() as usize
    }

    /// Mid-plot x of sample `i` and y of value `f`.
    fn at(&self, i: f64, f: f64) -> Pos2 {
        Pos2::new(self.x(i), self.y(f))
    }

    /// A drag with `button` from `p0` to `p1` (five steps) holding `mods`.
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
    }

    fn left_drag(&mut self, p0: Pos2, p1: Pos2) {
        self.drag(p0, p1, PointerButton::Primary, Modifiers::NONE);
    }

    fn click(&mut self, p: Pos2, button: PointerButton) {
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
        // Well apart from any earlier click (no triple click).
        for _ in 0..10 {
            self.frame(Vec::new());
        }
        self.frame(vec![Event::PointerMoved(p)]);
        for pressed in [true, false, true, false] {
            self.frame(vec![btn(pressed)]);
        }
        self.frame(Vec::new());
    }

    fn cursor_at(&mut self, p: Pos2) -> CursorIcon {
        self.frame(vec![Event::PointerMoved(p)]);
        self.frame(Vec::new());
        self.h.cursor
    }

    fn pair(&self) -> Option<(f64, f64)> {
        self.w.hist_markers()
    }

    /// x in the left band of the ▶ triangles.
    fn band_x(&self) -> f32 {
        self.rect().left() + 4.0
    }

    /// x on the Hz scale left of the plot.
    fn scale_x(&self) -> f32 {
        self.rect().left() - crate::scales::AXIS_W / 2.0
    }

    /// Set the H markers to `(lo, hi)` with a Shift-drag.
    fn set_h(&mut self, lo: f64, hi: f64) {
        let (p0, p1) = (self.at(8000.0, lo), self.at(8500.0, hi));
        self.drag(p0, p1, PointerButton::Primary, Modifiers::SHIFT);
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

/// No H markers when the window opens, on a Hz scale or not; nothing in Info.
#[test]
fn no_h_markers_on_open() {
    for hz in [true, false] {
        let w = Win::new(hz);
        assert_eq!(w.w.h_markers(), [None, None], "hz {hz}");
        let lines = w.w.info_lines(&w.sel, w.ym());
        assert!(!lines.iter().any(|l| l.starts_with("Fu")), "{lines:?}");
    }
}

/// A left-drag rectangle sets V and H in one motion; a flat drag only V, a thin vertical one
/// only H, a click nothing (MIN_RECT_PX, as the sonogram).
#[test]
fn rectangle_flat_and_vertical_drags() {
    let mut w = Win::new(true);
    let (p0, p1) = (w.at(4000.0, 1050.0), w.at(9000.0, 1250.0));
    w.left_drag(p0, p1);
    let (a, b) = w.sel.time.expect("V markers");
    assert_eq!((a, b), (w.sample(p0.x), w.sample(p1.x)));
    assert_pair(w.pair(), (1050.0, 1250.0), "rectangle");
    assert!(w.w.h_markers().iter().all(Option::is_some));

    // Flat (2 points of vertical motion): new V, the H markers stay.
    let (q0, q1) = (
        w.at(2000.0, 1150.0),
        w.at(3000.0, 1150.0) + Vec2::new(0.0, 2.0),
    );
    w.left_drag(q0, q1);
    assert_eq!(w.sel.time, Some((w.sample(q0.x), w.sample(q1.x))));
    assert_pair(w.pair(), (1050.0, 1250.0), "flat drag keeps H");

    // Thin vertical (2 points across): new H, the V markers stay.
    let v = w.sel.time;
    let (q0, q1) = (
        w.at(12_000.0, 1010.0),
        w.at(12_000.0, 1290.0) + Vec2::new(2.0, 0.0),
    );
    w.left_drag(q0, q1);
    assert_eq!(w.sel.time, v, "thin vertical drag keeps V");
    assert_pair(w.pair(), (1010.0, 1290.0), "thin vertical drag");

    // A click changes nothing.
    let before = (w.sel, w.w.h_markers());
    let c = w.at(6000.0, 1100.0);
    w.click(c, PointerButton::Primary);
    assert_eq!((w.sel, w.w.h_markers()), before, "click");
    // The document's own H markers (sonogram) are never touched.
    assert_eq!(w.sel.freq, None);
}

/// Shift + left-drag and right-drag set a new H pair; the V markers stay.
#[test]
fn shift_and_right_drags_set_new_h() {
    let mut w = Win::new(true);
    w.sel = Selection::default().with_time(1000, 5000);
    w.frame(Vec::new());
    let (p0, p1) = (w.at(9000.0, 1300.0), w.at(14_000.0, 1100.0));
    w.drag(p0, p1, PointerButton::Primary, Modifiers::SHIFT);
    assert_eq!(w.sel.time, Some((1000, 5000)), "Shift-drag keeps V");
    assert_pair(w.pair(), (1100.0, 1300.0), "Shift-drag");
    let (p0, p1) = (w.at(9000.0, 1020.0), w.at(14_000.0, 1180.0));
    w.drag(p0, p1, PointerButton::Secondary, Modifiers::NONE);
    assert_eq!(w.sel.time, Some((1000, 5000)), "right-drag keeps V");
    assert_pair(w.pair(), (1020.0, 1180.0), "right-drag");
    // A right-drag does not open the popup.
    assert!(!egui::Popup::is_any_open(&w.h.ctx));
}

/// The left band (▶ triangles): on a triangle that marker moves, between the two both move
/// (dF kept), elsewhere in the band a plain press (a rectangle from the edge). A press on a
/// marker line inside the plot is a press on the empty plot (U-13).
#[test]
fn triangle_and_between_drags() {
    let mut w = Win::new(true);
    w.set_h(1100.0, 1200.0);
    let x = w.band_x();
    // The lower triangle up by 30 Hz: only it moves.
    let (p0, p1) = (Pos2::new(x, w.y(1100.0)), Pos2::new(x + 40.0, w.y(1130.0)));
    let v = w.sel.time;
    w.left_drag(p0, p1);
    assert_pair(w.pair(), (1130.0, 1200.0), "lower triangle");
    assert_eq!(w.sel.time, v, "a triangle drag leaves V");
    // The upper one down past the lower one: the pair swaps order.
    let (p0, p1) = (Pos2::new(x, w.y(1200.0)), Pos2::new(x, w.y(1050.0)));
    w.left_drag(p0, p1);
    assert_pair(w.pair(), (1050.0, 1130.0), "upper triangle past the lower");
    // Between: both move by 100 Hz, dF kept.
    let df = w.pair().map(|(lo, hi)| hi - lo).unwrap();
    let (p0, p1) = (Pos2::new(x, w.y(1090.0)), Pos2::new(x, w.y(1190.0)));
    w.left_drag(p0, p1);
    let (lo, hi) = w.pair().unwrap();
    assert_pair(Some((lo, hi)), (1150.0, 1230.0), "between");
    assert!(
        ((hi - lo) - df).abs() < 1e-9,
        "dF kept: {} vs {df}",
        hi - lo
    );
    // Elsewhere in the band: a rectangle from the edge (new V and H).
    let (p0, p1) = (Pos2::new(x, w.y(1010.0)), w.at(6000.0, 1060.0));
    w.left_drag(p0, p1);
    assert_pair(w.pair(), (1010.0, 1060.0), "band elsewhere");
    assert_eq!(w.sel.time.unwrap().1, w.sample(p1.x));
    // A press on a marker line inside the plot: a new rectangle from there.
    let (p0, p1) = (w.at(8000.0, 1060.0), w.at(10_000.0, 1280.0));
    w.left_drag(p0, p1);
    assert_pair(w.pair(), (1060.0, 1280.0), "on the line inside the plot");
    assert_eq!(
        w.sel.time,
        Some((w.sample(p0.x), w.sample(p1.x))),
        "the line press is a plot press"
    );
}

/// The Hz scale left of the plot: elsewhere a new pair, on a marker that one, between both.
#[test]
fn hz_scale_drags() {
    let mut w = Win::new(true);
    let x = w.scale_x();
    w.sel = Selection::default().with_time(1000, 5000);
    w.frame(Vec::new());
    w.left_drag(Pos2::new(x, w.y(1020.0)), Pos2::new(x + 10.0, w.y(1180.0)));
    assert_pair(w.pair(), (1020.0, 1180.0), "new pair on the scale");
    assert_eq!(w.sel.time, Some((1000, 5000)), "the Hz scale leaves V");
    w.left_drag(Pos2::new(x, w.y(1180.0)), Pos2::new(x, w.y(1250.0)));
    assert_pair(w.pair(), (1020.0, 1250.0), "upper marker on the scale");
    w.left_drag(Pos2::new(x, w.y(1100.0)), Pos2::new(x, w.y(1130.0)));
    assert_pair(w.pair(), (1050.0, 1280.0), "both on the scale");
    // Moved as a pair it stops at the visible range (dF kept).
    let bottom = w.ym().v(w.rect().bottom());
    let below = w.rect().bottom() + 40.0;
    w.left_drag(Pos2::new(x, w.y(1100.0)), Pos2::new(x, below));
    let (lo, hi) = w.pair().unwrap();
    assert!((lo - bottom).abs() < 1e-6, "{lo} vs {bottom}");
    assert!(((hi - lo) - 230.0).abs() < TOL, "dF {}", hi - lo);
}

/// A fixed (red) H marker (right click on its triangle) anchors every H drag; a right click
/// on the triangle does not open the popup.
#[test]
fn fixed_h_marker_anchors() {
    let mut w = Win::new(true);
    w.set_h(1100.0, 1200.0);
    let x = w.band_x();
    let c = Pos2::new(x, w.y(1100.0));
    w.click(c, PointerButton::Secondary);
    assert!(!egui::Popup::is_any_open(&w.h.ctx), "no popup");
    assert_eq!(w.cursor_at(c), CursorIcon::NotAllowed);
    let fixed = w.w.hist.fixed_value().expect("fixed");
    // Shift-drag elsewhere: the fixed marker stays, the other follows.
    let (p0, p1) = (w.at(9000.0, 1280.0), w.at(9000.0, 1250.0));
    w.drag(p0, p1, PointerButton::Primary, Modifiers::SHIFT);
    assert_eq!(w.pair().unwrap().0, fixed);
    assert!(near(w.pair().unwrap().1, 1250.0));
    // Between the triangles: still the other one.
    w.left_drag(Pos2::new(x, w.y(1150.0)), Pos2::new(x, w.y(1290.0)));
    assert_eq!(w.pair().unwrap().0, fixed);
    assert!(near(w.pair().unwrap().1, 1290.0), "{:?}", w.pair());
    // A rectangle: its H side runs from the fixed marker.
    w.left_drag(w.at(3000.0, 1250.0), w.at(6000.0, 1020.0));
    let (lo, hi) = w.pair().unwrap();
    assert_eq!(hi, fixed, "rectangle from the fixed marker");
    assert!(near(lo, 1020.0), "{lo}");
    assert!(w.sel.time.is_some(), "and the V markers");
    // Right click again frees it.
    let c = Pos2::new(x, w.y(fixed));
    w.click(c, PointerButton::Secondary);
    assert_eq!(w.w.hist.fixed_value(), None);
}

/// Double-click: this window's V and H markers off, again: back on; a new drag forgets the
/// hidden ones.
#[test]
fn double_click_hides_and_shows() {
    let mut w = Win::new(true);
    w.left_drag(w.at(3000.0, 1050.0), w.at(7000.0, 1250.0));
    let (v, h) = (w.sel.time, w.w.h_markers());
    assert!(v.is_some() && w.pair().is_some());
    let c = w.at(12_000.0, 1150.0);
    w.double_click(c);
    assert_eq!(w.sel.time, None);
    assert_eq!(w.pair(), None);
    w.double_click(c);
    assert_eq!(w.sel.time, v);
    assert_eq!(w.w.h_markers(), h);
    // Hidden, then a new H pair: the next double-click hides it, the old ones are gone.
    w.double_click(c);
    w.set_h(1000.0, 1100.0);
    w.double_click(c);
    w.double_click(c);
    assert_pair(w.pair(), (1000.0, 1100.0), "the new pair");
    assert_eq!(w.sel.time, None, "the old V markers were forgotten");
}

/// Cursors: the left band and the Hz scale as the sonogram's frequency scale.
#[test]
fn cursors_on_the_band_and_the_scale() {
    let mut w = Win::new(true);
    w.set_h(1100.0, 1200.0);
    let (bx, sx) = (w.band_x(), w.scale_x());
    let p = Pos2::new(bx, w.y(1100.0));
    assert_eq!(w.cursor_at(p), CursorIcon::ResizeVertical, "on a triangle");
    let p = Pos2::new(bx, w.y(1150.0));
    assert_eq!(w.cursor_at(p), CursorIcon::Grab, "between the triangles");
    let p = Pos2::new(bx, w.y(1250.0));
    assert_eq!(w.cursor_at(p), CursorIcon::Crosshair, "band elsewhere");
    let p = Pos2::new(sx, w.y(1150.0));
    assert_eq!(w.cursor_at(p), CursorIcon::Grab, "between on the scale");
    let p = Pos2::new(sx, w.y(1250.0));
    assert_eq!(
        w.cursor_at(p),
        CursorIcon::ResizeVertical,
        "scale elsewhere"
    );
    let p = w.at(8000.0, 1100.0);
    assert_eq!(
        w.cursor_at(p),
        CursorIcon::Crosshair,
        "on a line in the plot"
    );
}

/// Info on a Hz scale: Fu, Fc, Fl, dF (0.01 Hz) and Hz/pix.
#[test]
fn info_shows_the_h_markers() {
    let mut w = Win::new(true);
    w.w.set_h_markers([Some(1300.0), Some(1000.0)]);
    let ym = w.ym();
    let lines = w.w.info_lines(&w.sel, ym);
    for want in [
        "Fu = 1300.00",
        "Fc = 1150.00",
        "Fl = 1000.00",
        "dF = 300.00",
    ] {
        assert!(lines.iter().any(|l| l == want), "{want}: {lines:?}");
    }
    assert!(
        lines.contains(&format!("Hz/pix = {:.4}", ym.upp)),
        "{lines:?}"
    );
    w.w.info = true;
    w.frame(Vec::new());
    assert!(w.w.last_info.is_some(), "the overlay is drawn");
}

/// Sum on a Hz scale: the same marker pair feeds the histogram's Count freqs and FSK dem.
#[test]
fn count_freqs_with_the_dragged_markers() {
    let mut w = Win::new(true);
    w.w.sum = true;
    w.settle();
    // Markers a few Hz off the extreme channels (Count freqs snaps them).
    w.set_h(1003.0, 1296.0);
    assert_pair(w.pair(), (1003.0, 1296.0), "dragged");
    let (s, r) = (w.s.clone(), w.w.visible);
    w.w.hist.start_count(&s, r, 0);
    w.settle();
    let g = w.w.hist.grid().expect("a grid");
    assert_eq!(g.n, 4, "{g:?}");
    assert!((g.step - 100.0).abs() < 1.0, "Δf {}", g.step);
    assert_eq!(w.w.hist_grid(), Some(4));
    // Moving a marker clears the result.
    let x = w.band_x();
    w.left_drag(Pos2::new(x, w.y(1296.0)), Pos2::new(x, w.y(1290.0)));
    assert_eq!(w.w.hist_grid(), None);
    // FSK dem takes the same pair.
    assert_eq!(w.w.hist_markers(), w.pair());
}

/// A plain WF (no Hz scale) is unchanged: a vertical drag sets V only (a new pair at the
/// press), Shift-drag / right-drag set no H markers outside Sum, a double-click hides V only.
#[test]
fn plain_wf_is_unchanged() {
    let mut w = Win::new(false);
    let (p0, p1) = (w.at(4000.0, 1050.0), w.at(9000.0, 1250.0));
    w.left_drag(p0, p1);
    assert_eq!(w.sel.time, Some((w.sample(p0.x), w.sample(p1.x))));
    assert_eq!(w.w.h_markers(), [None, None]);
    w.drag(p0, p1, PointerButton::Primary, Modifiers::SHIFT);
    w.drag(p0, p1, PointerButton::Secondary, Modifiers::NONE);
    assert_eq!(w.w.h_markers(), [None, None], "no H outside Sum");
    // Sum on: its own H markers by right-drag, as before.
    w.w.sum = true;
    w.settle();
    w.drag(p0, p1, PointerButton::Secondary, Modifiers::NONE);
    assert_pair(w.pair(), (1050.0, 1250.0), "Sum right-drag");
    let v = w.sel.time;
    let (q0, q1) = (w.at(2000.0, 1100.0), w.at(3000.0, 1200.0));
    w.left_drag(q0, q1);
    assert_pair(w.pair(), (1050.0, 1250.0), "a left drag leaves Sum's H");
    assert_ne!(w.sel.time, v);
    let c = w.at(12_000.0, 1150.0);
    w.double_click(c);
    assert_eq!(w.sel.time, None);
    assert!(w.pair().is_some(), "plain WF: a double-click keeps H");
}

/// Sessions keep the markers; older sessions (no `hist_markers`) load without them.
#[test]
fn session_state_keeps_the_markers() {
    let mut w = Win::new(true);
    w.set_h(1100.0, 1200.0);
    let st = w.w.session_state();
    let json = serde_json::to_value(&st).unwrap();
    let back: WaveState = serde_json::from_value(json.clone()).unwrap();
    let mut w2 = Win::new(true);
    let (s, sel) = (w2.s.clone(), w2.sel);
    w2.w.restore_session(&back, &s, &sel);
    assert_eq!(w2.w.h_markers(), w.w.h_markers());
    let mut old = json;
    old.as_object_mut().unwrap().remove("hist_markers");
    let back: WaveState = serde_json::from_value(old).unwrap();
    let mut w3 = Win::new(true);
    w3.w.restore_session(&back, &s, &sel);
    assert_eq!(w3.w.h_markers(), [None, None]);
}

/// A press on the fixed marker's own ▶ triangle (or its place on the Hz scale) does nothing,
/// as in Sum (D-20): no marker moves, the cursor stays NotAllowed; a press on the other
/// triangle still moves the other one.
#[test]
fn press_on_the_fixed_marker_does_nothing() {
    let mut w = Win::new(true);
    w.sel = Selection::default().with_time(1000, 5000);
    w.set_h(1100.0, 1200.0);
    let (bx, sx) = (w.band_x(), w.scale_x());
    w.click(Pos2::new(bx, w.y(1100.0)), PointerButton::Secondary);
    let fixed = w.w.hist.fixed_value().expect("fixed");
    let before = (w.sel, w.w.h_markers());
    for x in [bx, sx] {
        let (p0, p1) = (Pos2::new(x, w.y(fixed)), Pos2::new(x + 5.0, w.y(1280.0)));
        w.frame(vec![Event::PointerMoved(p0)]);
        w.frame(vec![Event::PointerButton {
            pos: p0,
            button: PointerButton::Primary,
            pressed: true,
            modifiers: Modifiers::NONE,
        }]);
        assert_eq!(w.h.cursor, CursorIcon::NotAllowed, "x {x}: pressed");
        for k in 1..=5 {
            w.frame(vec![Event::PointerMoved(p0 + (p1 - p0) * (k as f32 / 5.0))]);
        }
        assert_eq!(w.h.cursor, CursorIcon::NotAllowed, "x {x}: while dragging");
        w.frame(vec![Event::PointerButton {
            pos: p1,
            button: PointerButton::Primary,
            pressed: false,
            modifiers: Modifiers::NONE,
        }]);
        w.frame(Vec::new());
        assert_eq!((w.sel, w.w.h_markers()), before, "x {x}: nothing moved");
    }
    // The other marker's triangle: that one moves, the fixed one stays.
    w.left_drag(Pos2::new(bx, w.y(1200.0)), Pos2::new(bx, w.y(1250.0)));
    assert_eq!(w.pair().unwrap().0, fixed);
    assert!(near(w.pair().unwrap().1, 1250.0), "{:?}", w.pair());
}

/// Right click on the ▼ triangle of the V marker at sample `t` (locks / unlocks it, U-13).
fn lock_v(w: &mut Win, t: usize) {
    let p = Pos2::new(w.x(t as f64), w.rect().top() + 4.0);
    w.click(p, PointerButton::Secondary);
}

/// A double-click hides the markers and a second one shows them: the locked V marker and
/// the fixed H marker come back locked / fixed (U-2, U-13, U-25, D-20).
#[test]
fn double_click_keeps_the_locks() {
    let mut w = Win::new(true);
    w.sel = Selection::default().with_time(3000, 7000);
    w.set_h(1100.0, 1200.0);
    lock_v(&mut w, 3000);
    assert_eq!(w.w.locked_marker(), Some(3000));
    w.click(Pos2::new(w.band_x(), w.y(1200.0)), PointerButton::Secondary);
    let fixed = w.w.h_fixed().expect("H fixed");
    let (v, h) = (w.sel.time, w.w.h_markers());
    let c = w.at(12_000.0, 1150.0);
    w.double_click(c);
    assert_eq!((w.sel.time, w.pair()), (None, None), "hidden");
    assert_eq!(w.w.locked_marker(), None);
    assert_eq!(w.w.h_fixed(), None);
    w.double_click(c);
    assert_eq!((w.sel.time, w.w.h_markers()), (v, h), "shown");
    assert_eq!(w.w.locked_marker(), Some(3000), "V comes back locked");
    assert_eq!(w.w.h_fixed(), Some(fixed), "H comes back fixed");
    // And once more: the round trip holds.
    w.double_click(c);
    w.double_click(c);
    assert_eq!(w.w.locked_marker(), Some(3000));
    assert_eq!(w.w.h_fixed(), Some(fixed));
    // New markers while hidden: the old locks do not come back on them.
    w.double_click(c);
    w.set_h(1000.0, 1300.0);
    w.double_click(c);
    w.double_click(c);
    assert_pair(w.pair(), (1000.0, 1300.0), "the new pair");
    assert_eq!(w.w.h_fixed(), None, "the new pair is not fixed");
    assert_eq!(w.w.locked_marker(), None);
}

/// A plain WF (no Hz scale): a double-click hides only the V markers; the locked one comes
/// back locked.
#[test]
fn plain_wf_double_click_keeps_the_lock() {
    let mut w = Win::new(false);
    w.sel = Selection::default().with_time(3000, 7000);
    w.frame(Vec::new());
    lock_v(&mut w, 7000);
    assert_eq!(w.w.locked_marker(), Some(7000));
    let c = w.at(12_000.0, 1150.0);
    w.double_click(c);
    assert_eq!(w.sel.time, None);
    assert_eq!(w.w.locked_marker(), None);
    w.double_click(c);
    assert_eq!(w.sel.time, Some((3000, 7000)));
    assert_eq!(w.w.locked_marker(), Some(7000), "V comes back locked");
}

/// Sessions keep the fixed H marker; older sessions (no `hist_fixed`) load it unfixed.
#[test]
fn session_state_keeps_the_fixed_h_marker() {
    let mut w = Win::new(true);
    w.set_h(1100.0, 1200.0);
    w.click(Pos2::new(w.band_x(), w.y(1100.0)), PointerButton::Secondary);
    let fixed = w.w.h_fixed().expect("fixed");
    let json = serde_json::to_value(w.w.session_state()).unwrap();
    assert_eq!(json["hist_fixed"], serde_json::json!(fixed));
    let back: WaveState = serde_json::from_value(json.clone()).unwrap();
    let mut w2 = Win::new(true);
    let (s, sel) = (w2.s.clone(), w2.sel);
    w2.w.restore_session(&back, &s, &sel);
    assert_eq!(w2.w.h_markers(), w.w.h_markers());
    assert_eq!(w2.w.h_fixed(), Some(fixed), "restored fixed");
    let mut old = json;
    old.as_object_mut().unwrap().remove("hist_fixed");
    let back: WaveState = serde_json::from_value(old).unwrap();
    let mut w3 = Win::new(true);
    w3.w.restore_session(&back, &s, &sel);
    assert_eq!(w3.w.h_markers(), w.w.h_markers());
    assert_eq!(w3.w.h_fixed(), None, "older session: unfixed");
}
