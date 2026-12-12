//! U-27: H markers in the ACF window (lag mode) work as the U-25 markers of a Hz-scale WF —
//! rectangle / flat / thin vertical / Shift / right drags, the ▶ triangles of the left band
//! and the Y scale (one marker, both), fixing, double-click, sessions — with correlation
//! levels as values (Info `A B A-B B/A`), while the peak list, the Δlag read-out, peak
//! snapping (U-23) and VMW keep working and Sum stays off.

use super::*;
use crate::ui_kit::harness::Harness;
use egui::{CursorIcon, Event, Modifiers};

const SR: f64 = 8000.0;

struct Win {
    w: WaveView,
    s: Signal,
    sel: Selection,
    h: Harness,
}

impl Win {
    /// The ACF window of [`super::tests::u23_periodic`] (lags up to 4000), settled.
    fn new() -> Win {
        let r = sa_dsp::correlate::acf(
            &super::tests::u23_periodic(),
            4000,
            true,
            &sa_dsp::no_progress,
        )
        .unwrap();
        let s = Signal::new(r.into(), SR, "acf");
        let w = WaveView::new(1, &s, WaveMode::Lag);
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

    /// Level at the fraction `f` of the visible range (0 = bottom, 1 = top).
    fn lv(&self, f: f64) -> f64 {
        let (r, m) = (self.rect(), self.ym());
        let (lo, hi) = (m.v(r.bottom()), m.v(r.top()));
        lo + f * (hi - lo)
    }

    /// Largest error of a marker set at a pixel.
    fn tol(&self) -> f64 {
        1.5 * self.ym().upp.abs()
    }

    fn y(&self, v: f64) -> f32 {
        self.ym().y(v)
    }

    fn x(&self, i: f64) -> f32 {
        let v = self.w.view.expect("view");
        self.rect().left() + ((i - v.x0) / v.spp) as f32
    }

    fn sample(&self, x: f32) -> usize {
        let v = self.w.view.expect("view");
        (v.x0 + f64::from(x - self.rect().left()) * v.spp).round() as usize
    }

    fn at(&self, i: f64, f: f64) -> Pos2 {
        Pos2::new(self.x(i), self.y(f))
    }

    fn drag(&mut self, p0: Pos2, p1: Pos2, button: PointerButton, mods: Modifiers) {
        self.drag_release(p0, p1, button, mods, mods);
    }

    /// A drag pressed with `mods` and released with `release` (five steps).
    fn drag_release(
        &mut self,
        p0: Pos2,
        p1: Pos2,
        button: PointerButton,
        mods: Modifiers,
        release: Modifiers,
    ) {
        self.frame(vec![Event::ModifiersChanged(mods)]);
        let btn = |pos, pressed, modifiers| Event::PointerButton {
            pos,
            button,
            pressed,
            modifiers,
        };
        self.frame(vec![Event::PointerMoved(p0)]);
        self.frame(vec![btn(p0, true, mods)]);
        for k in 1..=5 {
            self.frame(vec![Event::PointerMoved(p0 + (p1 - p0) * (k as f32 / 5.0))]);
        }
        self.frame(vec![
            Event::ModifiersChanged(release),
            btn(p1, false, release),
        ]);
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

    fn band_x(&self) -> f32 {
        self.rect().left() + 4.0
    }

    /// x on the Y (correlation) scale left of the plot.
    fn scale_x(&self) -> f32 {
        self.rect().left() - crate::scales::AXIS_W / 2.0
    }

    /// Set the H markers to `(lo, hi)` with a Shift-drag.
    fn set_h(&mut self, lo: f64, hi: f64) {
        let (p0, p1) = (self.at(2500.0, lo), self.at(3000.0, hi));
        self.drag(p0, p1, PointerButton::Primary, Modifiers::SHIFT);
    }

    fn assert_pair(&self, want: (f64, f64), what: &str) {
        let (lo, hi) = self
            .pair()
            .unwrap_or_else(|| panic!("{what}: no H markers"));
        let t = self.tol();
        assert!(
            (lo - want.0).abs() <= t && (hi - want.1).abs() <= t,
            "{what}: {lo}..{hi}, want {want:?} (±{t})"
        );
    }
}

/// The ACF window has the H-marker mode; a plain WF does not (Signal mode unchanged).
#[test]
fn lag_mode_is_an_h_mode() {
    let w = Win::new();
    assert!(w.w.h_mode());
    let s = Signal::new(super::tests::u23_periodic(), SR, "x");
    let wf = WaveView::new(2, &s, WaveMode::Signal);
    assert!(!wf.h_mode(), "a plain WF keeps Sum's own handling");
}

/// No H markers when the ACF window opens; Info starts with the lag lines as before.
#[test]
fn no_h_markers_on_open() {
    let w = Win::new();
    assert_eq!(w.w.h_markers(), [None, None]);
    let lines = w.w.info_lines(&w.sel, w.ym());
    assert!(lines[0].starts_with("lag1 = "), "{lines:?}");
    assert!(!lines.iter().any(|l| l.starts_with("A = ")), "{lines:?}");
}

/// A left-drag rectangle sets V and H in one motion; a flat drag only V, a thin vertical one
/// only H, a click nothing; the document's own H markers are not touched.
#[test]
fn rectangle_flat_and_vertical_drags() {
    let mut w = Win::new();
    let (a, b) = (w.lv(0.3), w.lv(0.7));
    let (p0, p1) = (w.at(1000.0, a), w.at(2000.0, b));
    w.left_drag(p0, p1);
    assert_eq!(w.sel.time, Some((w.sample(p0.x), w.sample(p1.x))));
    w.assert_pair((a, b), "rectangle");

    let (q0, q1) = (
        w.at(500.0, w.lv(0.5)),
        w.at(800.0, w.lv(0.5)) + Vec2::new(0.0, 2.0),
    );
    w.left_drag(q0, q1);
    assert_eq!(w.sel.time, Some((w.sample(q0.x), w.sample(q1.x))));
    w.assert_pair((a, b), "flat drag keeps H");

    let v = w.sel.time;
    let (c, d) = (w.lv(0.1), w.lv(0.9));
    let (q0, q1) = (w.at(3000.0, c), w.at(3000.0, d) + Vec2::new(2.0, 0.0));
    w.left_drag(q0, q1);
    assert_eq!(w.sel.time, v, "thin vertical drag keeps V");
    w.assert_pair((c, d), "thin vertical drag");

    let before = (w.sel, w.w.h_markers());
    let p = w.at(1500.0, w.lv(0.4));
    w.click(p, PointerButton::Primary);
    assert_eq!((w.sel, w.w.h_markers()), before, "click");
    assert_eq!(w.sel.freq, None);
}

/// Shift + left-drag and right-drag set a new H pair; the V markers stay; no popup.
#[test]
fn shift_and_right_drags_set_new_h() {
    let mut w = Win::new();
    w.sel = Selection::default().with_time(0, 853);
    w.frame(Vec::new());
    let (a, b) = (w.lv(0.2), w.lv(0.6));
    w.drag(
        w.at(2000.0, b),
        w.at(3000.0, a),
        PointerButton::Primary,
        Modifiers::SHIFT,
    );
    assert_eq!(w.sel.time, Some((0, 853)), "Shift-drag keeps V");
    w.assert_pair((a, b), "Shift-drag");
    let (c, d) = (w.lv(0.35), w.lv(0.8));
    w.drag(
        w.at(2000.0, c),
        w.at(3000.0, d),
        PointerButton::Secondary,
        Modifiers::NONE,
    );
    assert_eq!(w.sel.time, Some((0, 853)), "right-drag keeps V");
    w.assert_pair((c, d), "right-drag");
    assert!(!egui::Popup::is_any_open(&w.h.ctx));
}

/// The ▶ band: on a triangle that marker, between both (A-B kept), elsewhere a rectangle;
/// the Y scale: elsewhere a new pair, on a marker that one, between both.
#[test]
fn band_and_scale_drags() {
    let mut w = Win::new();
    let (a, b) = (w.lv(0.3), w.lv(0.6));
    w.set_h(a, b);
    let x = w.band_x();
    let a2 = w.lv(0.4);
    w.left_drag(Pos2::new(x, w.y(a)), Pos2::new(x + 30.0, w.y(a2)));
    w.assert_pair((a2, b), "lower triangle");
    let diff = w.pair().map(|(lo, hi)| hi - lo).unwrap();
    let (m0, m1) = (w.lv(0.5), w.lv(0.6));
    w.left_drag(Pos2::new(x, w.y(m0)), Pos2::new(x, w.y(m1)));
    let (lo, hi) = w.pair().unwrap();
    assert!(((hi - lo) - diff).abs() < 1e-9, "A-B kept");
    assert!((lo - (a2 + m1 - m0)).abs() <= w.tol(), "both moved: {lo}");

    let sx = w.scale_x();
    w.sel = Selection::default().with_time(0, 853);
    w.frame(Vec::new());
    let (c, d) = (w.lv(0.1), w.lv(0.25));
    w.left_drag(Pos2::new(sx, w.y(c)), Pos2::new(sx + 5.0, w.y(d)));
    w.assert_pair((c, d), "new pair on the scale");
    assert_eq!(w.sel.time, Some((0, 853)), "the scale leaves V");
    let e = w.lv(0.45);
    w.left_drag(Pos2::new(sx, w.y(d)), Pos2::new(sx, w.y(e)));
    w.assert_pair((c, e), "upper marker on the scale");
}

/// Right click on a ▶ triangle fixes it (no popup); the fixed marker anchors a Shift-drag;
/// a press on it does nothing; right click again frees it.
#[test]
fn fixed_h_marker() {
    let mut w = Win::new();
    let (a, b) = (w.lv(0.3), w.lv(0.6));
    w.set_h(a, b);
    let c = Pos2::new(w.band_x(), w.y(w.pair().unwrap().0));
    w.click(c, PointerButton::Secondary);
    assert!(!egui::Popup::is_any_open(&w.h.ctx), "no popup");
    let fixed = w.w.h_fixed().expect("fixed");
    assert_eq!(w.cursor_at(c), CursorIcon::NotAllowed);
    let e = w.lv(0.8);
    w.drag(
        w.at(2000.0, w.lv(0.9)),
        w.at(2000.0, e),
        PointerButton::Primary,
        Modifiers::SHIFT,
    );
    assert_eq!(w.pair().unwrap().0, fixed);
    assert!((w.pair().unwrap().1 - e).abs() <= w.tol());
    let before = w.w.h_markers();
    let c = Pos2::new(w.band_x(), w.y(fixed));
    w.left_drag(c, c + Vec2::new(0.0, -40.0));
    assert_eq!(w.w.h_markers(), before, "a press on the fixed marker");
    w.click(c, PointerButton::Secondary);
    assert_eq!(w.w.h_fixed(), None);
}

/// Double-click hides this window's V and H markers, the next shows them, locks kept.
#[test]
fn double_click_hides_and_shows() {
    let mut w = Win::new();
    w.left_drag(w.at(900.0, w.lv(0.3)), w.at(2000.0, w.lv(0.7)));
    w.click(
        Pos2::new(w.band_x(), w.y(w.pair().unwrap().1)),
        PointerButton::Secondary,
    );
    let fixed = w.w.h_fixed().expect("fixed");
    let (v, h) = (w.sel.time, w.w.h_markers());
    let c = w.at(3500.0, w.lv(0.5));
    w.double_click(c);
    assert_eq!((w.sel.time, w.pair()), (None, None), "hidden");
    w.double_click(c);
    assert_eq!((w.sel.time, w.w.h_markers()), (v, h), "shown");
    assert_eq!(w.w.h_fixed(), Some(fixed), "comes back fixed");
}

/// Cursors on the ▶ band and the Y scale as on a Hz scale.
#[test]
fn cursors_on_the_band_and_the_scale() {
    let mut w = Win::new();
    let (a, b) = (w.lv(0.3), w.lv(0.6));
    w.set_h(a, b);
    let (lo, hi) = w.pair().unwrap();
    let bx = w.band_x();
    let p = Pos2::new(bx, w.y(lo));
    assert_eq!(w.cursor_at(p), CursorIcon::ResizeVertical, "on a triangle");
    let p = Pos2::new(bx, w.y(0.5 * (lo + hi)));
    assert_eq!(w.cursor_at(p), CursorIcon::Grab, "between");
    let p = Pos2::new(w.scale_x(), w.y(w.lv(0.9)));
    assert_eq!(w.cursor_at(p), CursorIcon::ResizeVertical, "scale");
}

/// Info: `A` (upper), `B` (lower), `A-B`, `B/A` with dB when both are positive; without dB
/// for a negative level; the lag lines follow; the overlay is drawn.
#[test]
fn info_shows_the_levels() {
    let mut w = Win::new();
    w.w.set_h_markers([Some(0.25), Some(0.8)]);
    let ym = YMap {
        centre: 0.0,
        upp: 0.01,
        rect: Rect::from_min_size(Pos2::ZERO, Vec2::splat(100.0)),
    };
    let lines = w.w.info_lines(&w.sel, ym);
    for want in [
        "A = 0.8000",
        "B = 0.2500",
        "A-B = 0.5500",
        "B/A = 0.3125 (-5.05 dB)",
    ] {
        assert!(lines.iter().any(|l| l == want), "{want}: {lines:?}");
    }
    assert!(lines[4].starts_with("lag1 = "), "{lines:?}");
    assert!(!lines.iter().any(|l| l.starts_with("Fu")), "no Hz lines");
    // A finer scale: more decimals (one pixel resolved).
    let fine = YMap { upp: 1e-5, ..ym };
    let lines = w.w.info_lines(&w.sel, fine);
    assert!(lines.contains(&"A = 0.800000".to_string()), "{lines:?}");
    // A negative level: the ratio without dB; A at 0: no ratio.
    w.w.set_h_markers([Some(-0.2), Some(0.4)]);
    let lines = w.w.info_lines(&w.sel, ym);
    assert!(lines.contains(&"B/A = -0.5000".to_string()), "{lines:?}");
    w.w.set_h_markers([Some(-0.2), Some(0.0)]);
    let lines = w.w.info_lines(&w.sel, ym);
    assert!(lines.contains(&"B/A = -".to_string()), "{lines:?}");
    w.w.info = true;
    w.frame(Vec::new());
    assert!(w.w.last_info.is_some(), "the overlay is drawn");
}

/// With H markers set, the U-23 Peak snap, the Δlag read-out, the peak list and the VMW
/// period work as before; Shift held only at the release of a rectangle drag snaps the V
/// marker (U-23) while the H markers are set by the same drag.
#[test]
fn peaks_snap_and_vmw_keep_working() {
    let mut w = Win::new();
    w.set_h(w.lv(0.3), w.lv(0.6));
    let h = w.w.h_markers();
    assert!(!w.w.peaks.is_empty(), "the peak list");
    assert_eq!(w.w.peaks[0].lag, 853);
    w.sel = Selection::default().with_time(0, 848);
    let s = w.s.clone();
    assert!(w.w.snap_markers(&mut w.sel, &s, None));
    assert_eq!(w.sel.time, Some((0, 853)));
    assert!(w.w.readout.starts_with("dlag = 106.66"), "{}", w.w.readout);
    let ts = w.w.acf_vmw_period(&w.sel).expect("VMW period");
    assert!((ts * SR - super::tests::U23_P).abs() < 0.01, "{ts}");
    assert_eq!(w.w.h_markers(), h, "the snap leaves H");

    // A rectangle released with Shift near the second period: the dragged V marker snaps.
    w.sel = Selection::default();
    w.w.refined.clear();
    w.frame(Vec::new());
    let (p0, p1) = (w.at(400.0, w.lv(0.2)), w.at(1712.0, w.lv(0.7)));
    w.drag_release(
        p0,
        p1,
        PointerButton::Primary,
        Modifiers::NONE,
        Modifiers::SHIFT,
    );
    let (a, b) = w.sel.time.expect("V");
    assert_eq!(a, w.sample(p0.x), "the press side stays");
    assert_eq!(b, 1707, "snapped to the second period's peak");
    w.assert_pair((w.lv(0.2), w.lv(0.7)), "the rectangle's H side");
}

/// Sum stays off in the ACF window (also from a session claiming it); sessions keep the H
/// markers and the fixed one.
#[test]
fn sessions_keep_the_markers_and_sum_stays_off() {
    let mut w = Win::new();
    w.set_h(w.lv(0.3), w.lv(0.6));
    w.click(
        Pos2::new(w.band_x(), w.y(w.pair().unwrap().0)),
        PointerButton::Secondary,
    );
    let fixed = w.w.h_fixed().expect("fixed");
    let mut json = serde_json::to_value(w.w.session_state()).unwrap();
    json["sum"] = serde_json::json!(true);
    let back: WaveState = serde_json::from_value(json).unwrap();
    let mut w2 = Win::new();
    let (s, sel) = (w2.s.clone(), w2.sel);
    w2.w.restore_session(&back, &s, &sel);
    assert_eq!(w2.w.h_markers(), w.w.h_markers());
    assert_eq!(w2.w.h_fixed(), Some(fixed));
    assert!(!w2.w.sum, "no Sum in the ACF window");
    w2.frame(Vec::new());
    assert_eq!(w2.w.hist_grid(), None, "no Count freqs");
}
