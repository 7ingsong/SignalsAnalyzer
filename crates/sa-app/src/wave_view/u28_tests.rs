//! U-28: every WF window has the H-marker pair (as SA), also a plain signal WF — rectangle /
//! Shift / right drags, the ▶ band and the Y scale, fixing, double-click, sessions; Info shows
//! no H values there (SA's browse mode); Sum and Count freqs use the same pair. The VMW top row
//! has `Info` (one flag with WF); the LPF and VMW step lists are SA's.

use super::*;
use crate::ui_kit::harness::Harness;
use egui::{CursorIcon, Event, Modifiers};

const SR: f64 = 8000.0;
/// Four levels of a synthetic plain signal (its own units, not Hz).
const LEVELS: [f32; 4] = [1000.0, 1100.0, 1200.0, 1300.0];
/// Largest error of a marker set at a pixel (≈ 0.4 units per pixel here).
const TOL: f64 = 0.5;

/// 4 levels 100 units apart, 200 samples each, ±2 units of deterministic jitter, 2 s.
fn levels_signal() -> Signal {
    let v: Vec<f32> = (0..16_000usize)
        .map(|i| LEVELS[(i / 200) % 4] + ((i * 37 % 11) as f32 - 5.0) * 0.4)
        .collect();
    Signal::new(v.into(), SR, "plain")
}

struct Win {
    w: WaveView,
    s: Signal,
    sel: Selection,
    h: Harness,
}

impl Win {
    /// A plain WF window (no Hz scale), settled.
    fn new() -> Win {
        let s = levels_signal();
        let w = WaveView::new(1, &s, WaveMode::Signal);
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
            assert!(t0.elapsed().as_secs() < 30, "background jobs");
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

    fn sample(&self, x: f32) -> usize {
        let v = self.w.view.expect("view");
        (v.x0 + f64::from(x - self.rect().left()) * v.spp).round() as usize
    }

    fn at(&self, i: f64, f: f64) -> Pos2 {
        Pos2::new(self.x(i), self.y(f))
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

    fn scale_x(&self) -> f32 {
        self.rect().left() - crate::scales::AXIS_W / 2.0
    }

    fn set_h(&mut self, lo: f64, hi: f64) {
        let (p0, p1) = (self.at(8000.0, lo), self.at(8500.0, hi));
        self.drag(p0, p1, PointerButton::Primary, Modifiers::SHIFT);
    }
}

fn assert_pair(got: Option<(f64, f64)>, want: (f64, f64), what: &str) {
    let (lo, hi) = got.unwrap_or_else(|| panic!("{what}: no H markers"));
    assert!(
        (lo - want.0).abs() <= TOL && (hi - want.1).abs() <= TOL,
        "{what}: {lo}..{hi}, want {want:?}"
    );
}

/// None on open; a rectangle sets V and H, a flat drag only V, a thin vertical one only H, a
/// click nothing; the document's own H markers are not touched.
#[test]
fn plain_wf_rectangle_flat_and_vertical_drags() {
    let mut w = Win::new();
    assert_eq!(w.w.h_markers(), [None, None], "none on open");
    let (p0, p1) = (w.at(4000.0, 1050.0), w.at(9000.0, 1250.0));
    w.left_drag(p0, p1);
    assert_eq!(w.sel.time, Some((w.sample(p0.x), w.sample(p1.x))));
    assert_pair(w.pair(), (1050.0, 1250.0), "rectangle");

    let (q0, q1) = (
        w.at(2000.0, 1150.0),
        w.at(3000.0, 1150.0) + Vec2::new(0.0, 2.0),
    );
    w.left_drag(q0, q1);
    assert_eq!(w.sel.time, Some((w.sample(q0.x), w.sample(q1.x))));
    assert_pair(w.pair(), (1050.0, 1250.0), "flat drag keeps H");

    let v = w.sel.time;
    let (q0, q1) = (
        w.at(12_000.0, 1010.0),
        w.at(12_000.0, 1290.0) + Vec2::new(2.0, 0.0),
    );
    w.left_drag(q0, q1);
    assert_eq!(w.sel.time, v, "thin vertical drag keeps V");
    assert_pair(w.pair(), (1010.0, 1290.0), "thin vertical");

    let before = (w.sel, w.w.h_markers());
    let c = w.at(6000.0, 1100.0);
    w.click(c, PointerButton::Primary);
    assert_eq!((w.sel, w.w.h_markers()), before, "click");
    assert_eq!(w.sel.freq, None);
}

/// Shift + left-drag and right-drag (no Sum) set a new H pair, V stay, no popup.
#[test]
fn plain_wf_shift_and_right_drags() {
    let mut w = Win::new();
    w.sel = Selection::default().with_time(1000, 5000);
    w.frame(Vec::new());
    let (p0, p1) = (w.at(9000.0, 1300.0), w.at(14_000.0, 1100.0));
    w.drag(p0, p1, PointerButton::Primary, Modifiers::SHIFT);
    assert_eq!(w.sel.time, Some((1000, 5000)));
    assert_pair(w.pair(), (1100.0, 1300.0), "Shift-drag");
    let (p0, p1) = (w.at(9000.0, 1020.0), w.at(14_000.0, 1180.0));
    w.drag(p0, p1, PointerButton::Secondary, Modifiers::NONE);
    assert_eq!(w.sel.time, Some((1000, 5000)));
    assert_pair(w.pair(), (1020.0, 1180.0), "right-drag");
    assert!(!egui::Popup::is_any_open(&w.h.ctx));
}

/// The ▶ band and the amplitude scale: one marker, both, a new pair; cursors as on a Hz scale;
/// right click on a triangle fixes it (a press on it does nothing).
#[test]
fn plain_wf_band_scale_and_fix() {
    let mut w = Win::new();
    w.set_h(1100.0, 1200.0);
    let x = w.band_x();
    w.left_drag(Pos2::new(x, w.y(1100.0)), Pos2::new(x + 30.0, w.y(1130.0)));
    assert_pair(w.pair(), (1130.0, 1200.0), "lower triangle");
    w.left_drag(Pos2::new(x, w.y(1160.0)), Pos2::new(x, w.y(1210.0)));
    assert_pair(w.pair(), (1180.0, 1250.0), "between: both");
    let sx = w.scale_x();
    w.left_drag(Pos2::new(sx, w.y(1020.0)), Pos2::new(sx + 5.0, w.y(1080.0)));
    assert_pair(w.pair(), (1020.0, 1080.0), "new pair on the scale");
    assert_eq!(
        w.cursor_at(Pos2::new(x, w.y(1020.0))),
        CursorIcon::ResizeVertical
    );
    assert_eq!(w.cursor_at(Pos2::new(x, w.y(1050.0))), CursorIcon::Grab);
    let c = Pos2::new(x, w.y(1020.0));
    w.click(c, PointerButton::Secondary);
    assert!(!egui::Popup::is_any_open(&w.h.ctx), "no popup");
    let fixed = w.w.h_fixed().expect("fixed");
    let before = w.w.h_markers();
    w.left_drag(c, c + Vec2::new(0.0, -30.0));
    assert_eq!(w.w.h_markers(), before, "the fixed marker stays");
    w.drag(
        w.at(9000.0, 1300.0),
        w.at(9000.0, 1250.0),
        PointerButton::Primary,
        Modifiers::SHIFT,
    );
    assert_eq!(w.pair().unwrap().0, fixed, "anchors a new pair");
}

/// Double-click hides V and H, the next shows them.
#[test]
fn plain_wf_double_click_hides_v_and_h() {
    let mut w = Win::new();
    w.left_drag(w.at(3000.0, 1050.0), w.at(7000.0, 1250.0));
    let (v, h) = (w.sel.time, w.w.h_markers());
    let c = w.at(12_000.0, 1150.0);
    w.double_click(c);
    assert_eq!((w.sel.time, w.pair()), (None, None));
    w.double_click(c);
    assert_eq!((w.sel.time, w.w.h_markers()), (v, h));
}

/// Info in a plain WF: no H values (SA's browse mode), just `t1 t2 dT S Br`; on a Hz scale
/// the frequencies as before.
#[test]
fn plain_wf_info_shows_no_h_values() {
    let mut w = Win::new();
    w.set_h(1100.0, 1200.0);
    assert!(w.pair().is_some());
    let lines = w.w.info_lines(&w.sel, w.ym());
    assert!(lines[0].starts_with("t1 = "), "{lines:?}");
    assert!(
        !lines
            .iter()
            .any(|l| l.starts_with("Fu") || l.starts_with("A = ") || l.starts_with("Hz/pix")),
        "{lines:?}"
    );
    assert!(lines.iter().any(|l| l.starts_with("Br = ")), "{lines:?}");
    w.w.hz_scale = true;
    let lines = w.w.info_lines(&w.sel, w.ym());
    assert!(lines.iter().any(|l| l.starts_with("Fu = ")), "{lines:?}");
}

/// Sum on a plain WF: right-drag sets the window's pair, Count freqs fits between it, a
/// double-click now hides H too, and turning Sum off keeps the markers.
#[test]
fn sum_uses_the_same_pair() {
    let mut w = Win::new();
    w.w.sum = true;
    w.settle();
    let (p0, p1) = (w.at(9000.0, 1003.0), w.at(14_000.0, 1296.0));
    w.drag(p0, p1, PointerButton::Secondary, Modifiers::NONE);
    assert_pair(w.pair(), (1003.0, 1296.0), "Sum right-drag");
    let (s, r) = (w.s.clone(), w.w.visible);
    w.w.hist.start_count(&s, r, 0);
    w.settle();
    assert_eq!(w.w.hist_grid(), Some(4));
    let g = w.w.hist.grid().expect("grid");
    assert!((g.step - 100.0).abs() < 1.0, "step {}", g.step);
    // The popup's Count freqs is offered while Sum is on.
    w.click(w.at(6000.0, 1150.0), PointerButton::Secondary);
    assert!(egui::Popup::is_any_open(&w.h.ctx), "popup");
    w.frame(vec![Event::Key {
        key: egui::Key::Escape,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers: Modifiers::NONE,
    }]);
    w.w.sum = false;
    w.frame(Vec::new());
    assert!(w.pair().is_some(), "kept when Sum is off");
}

/// Shift held at the press is an H drag in a plain WF too (V stay); with Shift only at the
/// release of a V triangle drag the V marker moves (and would snap on a CCF, U-23).
#[test]
fn shift_at_press_is_an_h_drag() {
    let mut w = Win::new();
    w.sel = Selection::default().with_time(2000, 6000);
    w.frame(Vec::new());
    w.drag(
        w.at(4000.0, 1050.0),
        w.at(9000.0, 1250.0),
        PointerButton::Primary,
        Modifiers::SHIFT,
    );
    assert_eq!(w.sel.time, Some((2000, 6000)), "V stay");
    assert!(w.pair().is_some(), "H set");
    let top = w.rect().top() + 4.0;
    w.left_drag(Pos2::new(w.x(6000.0), top), Pos2::new(w.x(7000.0), top));
    let (a, b) = w.sel.time.unwrap();
    assert_eq!(a, 2000);
    assert!(b.abs_diff(7000) <= 10, "{b}");
}

/// Sessions keep a plain WF's markers and the fixed one.
#[test]
fn plain_wf_session() {
    let mut w = Win::new();
    w.set_h(1100.0, 1200.0);
    w.click(
        Pos2::new(w.band_x(), w.y(w.pair().unwrap().1)),
        PointerButton::Secondary,
    );
    let fixed = w.w.h_fixed().expect("fixed");
    let back: WaveState =
        serde_json::from_value(serde_json::to_value(w.w.session_state()).unwrap()).unwrap();
    let mut w2 = Win::new();
    let (s, sel) = (w2.s.clone(), w2.sel);
    w2.w.restore_session(&back, &s, &sel);
    assert_eq!(w2.w.h_markers(), w.w.h_markers());
    assert_eq!(w2.w.h_fixed(), Some(fixed));
}

/// The VMW top row has `Info` bound to the window's one flag (WF's `Info` too).
#[test]
fn vmw_info_check_box_is_the_window_flag() {
    let mut w = Win::new();
    w.sel = Selection::default().with_time(0, 800);
    let (s, sel) = (w.s.clone(), w.sel);
    w.w.open_vmw(&s, &sel);
    crate::tour::set_active(&w.h.ctx, true);
    // The raster's jobs start in its frames.
    let t0 = std::time::Instant::now();
    loop {
        w.frame(Vec::new());
        if w.w.is_settled() {
            break;
        }
        assert!(t0.elapsed().as_secs() < 30, "VMW raster");
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    w.w.info = false;
    w.frame(Vec::new());
    let r = crate::tour::find_anchor(&w.h.ctx, "vmw:Info", None).expect("Info in the VMW row");
    let as_time = crate::tour::find_anchor(&w.h.ctx, "vmw:As time", None).expect("As time");
    assert!(r.left() > as_time.right(), "Info right of As time");
    assert!((r.center().y - as_time.center().y).abs() < 4.0, "same row");
    w.click(r.center(), PointerButton::Primary);
    assert!(w.w.info, "on");
    assert!(w.w.in_vmw());
    w.click(r.center(), PointerButton::Primary);
    assert!(!w.w.info, "off");
    // Back in WaveForm the same flag.
    w.w.info = true;
    w.w.vmw_mode = false;
    w.frame(Vec::new());
    assert!(w.w.last_info.is_some(), "WF Info on");
}

/// SA 6.2.6.7's lists.
#[test]
fn sa_lists() {
    assert_eq!(
        LPF_LIST,
        [
            5.0, 10.0, 20.0, 35.0, 50.0, 75.0, 100.0, 200.0, 300.0, 600.0, 800.0, 1200.0, 2400.0,
            4800.0, 9600.0
        ]
    );
    assert_eq!(
        crate::vmw_view::STROBES,
        [1, 10, 20, 40, 80, 150, 300, 500, 800, 1000]
    );
}
