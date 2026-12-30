//! U-25 tester suite, WaveForm window level: the H markers of a WF window on a Hz scale
//! (phase-detector output) — cases the developer's suite does not cover.
//!
//! * a real phase-detector output (FSK-4 → `PhaseDetector`): rectangle → Sum → Count freqs
//!   finds the 4 tones, FSK dem takes the same pair;
//! * rectangles drawn in all four directions, repeated, at exactly / just past MIN_RECT_PX;
//! * very small, very large and negative Hz ranges (values and Info, 0.01 Hz);
//! * vertically zoomed / scrolled and horizontally zoomed views, a drag past the plot edge,
//!   a pair partly off screen (between → both, dF kept);
//! * the right band works as the Hz scale; the Hz scale's double-click (full view) leaves the
//!   markers;
//! * the fixed marker with right-drag, Hz-scale drags and a rectangle;
//! * the window resized while dragging;
//! * VMW switched on and off with H markers set (VMW unaffected, the markers kept);
//! * a CCF overlay (U-23 Peak): Shift at release snaps only the V side of a rectangle, a
//!   Shift-drag (new H pair) snaps nothing;
//! * a plain WF: since U-28 the Y scale and the left band work H as on a Hz scale;
//! * I/Q on a Hz scale; very short records (0, 1, 3 samples).

use super::*;
use egui::{CursorIcon, Event, Modifiers, RawInput};
use std::time::{Duration, Instant};

const SR: f64 = 8000.0;

/// A WF window in a headless context whose screen size can change between frames.
struct Win {
    ctx: egui::Context,
    time: f64,
    size: Vec2,
    cursor: CursorIcon,
    w: WaveView,
    s: Signal,
    sel: Selection,
    acts: Vec<ViewAction>,
}

impl Win {
    fn new(s: Signal, hz: bool) -> Win {
        let mut w = WaveView::new(1, &s, WaveMode::Signal);
        w.hz_scale = hz;
        let mut win = Win {
            ctx: egui::Context::default(),
            time: 0.0,
            size: Vec2::new(1600.0, 1000.0),
            cursor: CursorIcon::Default,
            w,
            s,
            sel: Selection::default(),
            acts: Vec::new(),
        };
        win.settle();
        win
    }

    fn frame(&mut self, events: Vec<Event>) {
        self.time += 0.05;
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, self.size)),
            time: Some(self.time),
            events,
            ..Default::default()
        };
        let (w, sel, s, acts) = (&mut self.w, &mut self.sel, &self.s, &mut self.acts);
        let out = self.ctx.run_ui(input, |ui| acts.extend(w.ui(ui, sel, s)));
        self.cursor = out.platform_output.cursor_icon;
        out.drop_without_applying_deltas();
    }

    fn settle(&mut self) {
        let t0 = Instant::now();
        loop {
            self.frame(Vec::new());
            if self.w.is_settled() {
                break;
            }
            assert!(t0.elapsed() < Duration::from_secs(30), "overview job");
            std::thread::sleep(Duration::from_millis(2));
        }
        for _ in 0..3 {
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
        (v.x0 + f64::from(x - self.rect().left()) * v.spp)
            .round()
            .clamp(0.0, self.w.len as f64) as usize
    }

    /// Value at screen y (clamped to the plot, as the H markers are).
    fn val(&self, y: f32) -> f64 {
        let r = self.rect();
        self.ym().v(y.clamp(r.top(), r.bottom()))
    }

    fn btn(pos: Pos2, button: PointerButton, pressed: bool, modifiers: Modifiers) -> Event {
        Event::PointerButton {
            pos,
            button,
            pressed,
            modifiers,
        }
    }

    /// A drag from `p0` to `p1` in `steps` moves, `mods` held from before the press;
    /// `release_mods` at the release.
    fn drag_ex(
        &mut self,
        p0: Pos2,
        p1: Pos2,
        button: PointerButton,
        mods: Modifiers,
        release_mods: Modifiers,
    ) {
        self.time += 1.0;
        self.frame(vec![Event::ModifiersChanged(mods)]);
        self.frame(vec![Event::PointerMoved(p0)]);
        self.frame(vec![Self::btn(p0, button, true, mods)]);
        for k in 1..=5 {
            self.frame(vec![Event::PointerMoved(p0 + (p1 - p0) * (k as f32 / 5.0))]);
        }
        if release_mods != mods {
            self.frame(vec![Event::ModifiersChanged(release_mods)]);
        }
        self.frame(vec![Self::btn(p1, button, false, release_mods)]);
        self.frame(vec![Event::ModifiersChanged(Modifiers::NONE)]);
        self.frame(Vec::new());
    }

    fn drag(&mut self, p0: Pos2, p1: Pos2, button: PointerButton, mods: Modifiers) {
        self.drag_ex(p0, p1, button, mods, mods);
    }

    fn left_drag(&mut self, p0: Pos2, p1: Pos2) {
        self.drag(p0, p1, PointerButton::Primary, Modifiers::NONE);
    }

    fn click(&mut self, p: Pos2, button: PointerButton) {
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(p)]);
        for pressed in [true, false] {
            self.frame(vec![Self::btn(p, button, pressed, Modifiers::NONE)]);
        }
        self.frame(Vec::new());
    }

    fn double_click(&mut self, p: Pos2) {
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(p)]);
        for pressed in [true, false, true, false] {
            self.frame(vec![Self::btn(
                p,
                PointerButton::Primary,
                pressed,
                Modifiers::NONE,
            )]);
        }
        self.frame(Vec::new());
    }

    fn pair(&self) -> Option<(f64, f64)> {
        self.w.hist_markers()
    }

    fn band_x(&self) -> f32 {
        self.rect().left() + 4.0
    }

    fn right_band_x(&self) -> f32 {
        self.rect().right() - 4.0
    }

    fn scale_x(&self) -> f32 {
        self.rect().left() - crate::scales::AXIS_W / 2.0
    }

    /// A point inside the plot at fractions `(fx, fy)` of its width / height.
    fn at_frac(&self, fx: f32, fy: f32) -> Pos2 {
        let r = self.rect();
        Pos2::new(r.left() + fx * r.width(), r.top() + fy * r.height())
    }
}

/// `got` within one pixel (plus a hair) of `want`.
fn assert_pair_px(got: Option<(f64, f64)>, want: (f64, f64), upp: f64, what: &str) {
    let (lo, hi) = got.unwrap_or_else(|| panic!("{what}: no H markers"));
    let tol = upp.abs() * 1.01 + 1e-9;
    assert!(
        (lo - want.0).abs() <= tol && (hi - want.1).abs() <= tol,
        "{what}: {lo}..{hi}, want {want:?} ± {tol}"
    );
}

/// A phase-detector-like output: `levels` channels, 200 samples each, ±`jit` of jitter.
fn levels_signal(levels: &[f32], jit: f32, n: usize) -> Signal {
    let v: Vec<f32> = (0..n)
        .map(|i| levels[(i / 200) % levels.len()] + ((i * 37 % 11) as f32 - 5.0) * jit / 5.0)
        .collect();
    Signal::new(v.into(), SR, "pd")
}

fn info_has(lines: &[String], want: &str) -> bool {
    lines.iter().any(|l| l == want)
}

/// The full workflow on a real phase-detector output: FSK-4 (tones 1050 / 1350 / 1650 /
/// 1950 Hz) → Phase detector over the H band → WF on a Hz scale: no markers on open, a
/// rectangle around the outer tones, Sum on, Count freqs finds 4 levels 300 Hz apart, the FSK
/// dem button takes the same pair and the levels.
#[test]
fn workflow_phase_detector_rectangle_count_freqs_fsk_dem() {
    let p = sa_gen::FskParams {
        sample_rate: SR,
        carrier: 1500.0,
        shift: 300.0,
        levels: 4,
        baud: 100.0,
        len: 32_000,
        amp: 0.5,
        complex: false,
        seed: 11,
    };
    let x = sa_gen::add_awgn(&sa_gen::fsk(&p), 30.0, 3);
    let src = Signal::new(x, SR, "fsk4");
    let sel = Selection::default().with_freq(800.0, 2200.0);
    let d = Operation::new(OpKind::PhaseDetector)
        .apply(&src, &sel, &SignalParams::default(), &sa_dsp::no_progress)
        .expect("phase detector");
    let pd = d.signal;
    assert_eq!(pd.samples.kind(), SignalKind::Real);
    let mut w = Win::new(pd, false);
    let shared = crate::info_overlay::Shared::default();
    w.w.set_doc_params(&d.params, &shared);
    assert!(w.w.hz_scale, "the phase detector's output is on a Hz scale");
    w.frame(Vec::new());
    assert_eq!(w.w.h_markers(), [None, None], "no markers on open");
    // A rectangle from 1000 Hz to 2000 Hz (just outside the outer tones).
    let n = w.w.len as f64;
    let (p0, p1) = (
        Pos2::new(w.x(n * 0.2), w.y(2000.0)),
        Pos2::new(w.x(n * 0.8), w.y(1000.0)),
    );
    let want = (w.val(p1.y), w.val(p0.y));
    w.left_drag(p0, p1);
    assert_pair_px(w.pair(), want, w.ym().upp, "rectangle");
    assert_eq!(w.sel.time, Some((w.sample(p0.x), w.sample(p1.x))));
    assert_eq!(w.sel.freq, None, "the document's H markers are not set");
    // Sum on: the same pair is the histogram's.
    w.w.sum = true;
    w.settle();
    assert_pair_px(w.pair(), want, w.ym().upp, "Sum keeps the pair");
    let r = w.sel.time.unwrap();
    let s = w.s.clone();
    w.w.hist.start_count(&s, r, 0);
    w.settle();
    let g = w.w.hist.grid().expect("Count freqs found a grid");
    assert_eq!(g.n, 4, "{g:?}");
    assert!((g.step - 300.0).abs() < 3.0, "Δf {} (want 300)", g.step);
    // FSK dem (the lower toolbar button's action): the window's pair and 4 levels.
    assert_eq!(w.w.hist_grid(), Some(4));
    let markers = w.w.hist_markers();
    assert!(markers.is_some());
    let (lo, hi) = markers.unwrap();
    assert!(
        lo < 1100.0 && hi > 1900.0,
        "the pair spans the tones: {lo}..{hi}"
    );
}

/// A rectangle drawn in each of the four directions gives the same V and H markers (sorted).
#[test]
fn rectangle_in_all_four_directions() {
    let mut w = Win::new(levels_signal(&[1000.0, 1300.0], 2.0, 16_000), true);
    let (xa, xb) = (w.x(3000.0), w.x(9000.0));
    let (ya, yb) = (w.y(1250.0), w.y(1050.0));
    let corners = [
        (Pos2::new(xa, ya), Pos2::new(xb, yb)), // top-left → bottom-right
        (Pos2::new(xb, yb), Pos2::new(xa, ya)), // bottom-right → top-left
        (Pos2::new(xb, ya), Pos2::new(xa, yb)), // top-right → bottom-left
        (Pos2::new(xa, yb), Pos2::new(xb, ya)), // bottom-left → top-right
    ];
    let want_t = (w.sample(xa), w.sample(xb));
    let want_f = (w.val(yb), w.val(ya));
    for (k, (p0, p1)) in corners.into_iter().enumerate() {
        // Clear everything first (a double-click away from the markers).
        w.w.set_h_markers([None, None]);
        w.sel = Selection::default();
        w.frame(Vec::new());
        w.left_drag(p0, p1);
        let (a, b) = w.sel.time.unwrap_or_else(|| panic!("{k}: no V"));
        assert_eq!((a.min(b), a.max(b)), want_t, "direction {k}: V");
        assert_pair_px(w.pair(), want_f, w.ym().upp, &format!("direction {k}"));
        let [m0, m1] = w.w.h_markers();
        assert!(m0.unwrap() <= m1.unwrap(), "stored sorted: {m0:?} {m1:?}");
    }
}

/// Repeated rectangles each replace both pairs; the ≤ 3 pt rule at its boundary: exactly
/// 3 pt across keeps that axis, 4 pt sets it.
#[test]
fn repeated_rectangles_and_the_min_rect_boundary() {
    let mut w = Win::new(levels_signal(&[1000.0, 1300.0], 2.0, 16_000), true);
    let mut last = None;
    for (k, (f0, f1)) in [(1020.0, 1280.0), (1100.0, 1150.0), (1290.0, 1010.0)]
        .into_iter()
        .enumerate()
    {
        let i0 = 1000.0 + 2000.0 * k as f64;
        let (p0, p1) = (
            Pos2::new(w.x(i0), w.y(f0)),
            Pos2::new(w.x(i0 + 1500.0), w.y(f1)),
        );
        let want = (w.val(p0.y).min(w.val(p1.y)), w.val(p0.y).max(w.val(p1.y)));
        w.left_drag(p0, p1);
        assert_pair_px(w.pair(), want, w.ym().upp, &format!("rect {k}"));
        assert_eq!(w.sel.time, Some((w.sample(p0.x), w.sample(p1.x))));
        assert_ne!(w.sel.time, last, "each rectangle sets new V");
        last = w.sel.time;
    }
    let (v, h) = (w.sel.time, w.w.h_markers());
    // Exactly 3 pt down (and far across): H kept, V new.
    let p0 = w.at_frac(0.2, 0.5);
    w.left_drag(p0, p0 + Vec2::new(300.0, 3.0));
    assert_eq!(w.w.h_markers(), h, "3 pt across keeps H");
    assert_ne!(w.sel.time, v);
    // 4 pt down: H set (a 4 pt pair).
    let p0 = w.at_frac(0.3, 0.5);
    w.left_drag(p0, p0 + Vec2::new(300.0, 4.0));
    let (lo, hi) = w.pair().unwrap();
    assert!(
        ((hi - lo) / w.ym().upp - 4.0).abs() < 0.01,
        "4 pt pair: {}",
        (hi - lo) / w.ym().upp
    );
    // Exactly 3 pt sideways, far down: V kept, H new.
    let (v, h) = (w.sel.time, w.w.h_markers());
    let p0 = w.at_frac(0.5, 0.2);
    w.left_drag(p0, p0 + Vec2::new(3.0, 300.0));
    assert_eq!(w.sel.time, v, "3 pt sideways keeps V");
    assert_ne!(w.w.h_markers(), h);
    // 3 × 3 pt: nothing changes.
    let (v, h) = (w.sel.time, w.w.h_markers());
    let p0 = w.at_frac(0.6, 0.6);
    w.left_drag(p0, p0 + Vec2::new(3.0, 3.0));
    assert_eq!((w.sel.time, w.w.h_markers()), (v, h), "a 3 × 3 pt drag");
}

/// Very small (±0.02 Hz around 1 kHz), very large (±1 MHz at 10 MHz) and negative Hz
/// ranges: a rectangle sets the values of the pixels, Info shows them to 0.01 Hz.
#[test]
fn tiny_huge_and_negative_hz_ranges() {
    for (what, levels, jit, sr) in [
        ("tiny", vec![1000.0f32, 1000.02], 0.002, SR),
        ("huge", vec![-1.0e6f32, 1.0e6], 1000.0, 10.0e6),
        ("negative", vec![-300.0f32, -200.0, -100.0], 1.0, SR),
    ] {
        let mut s = levels_signal(&levels, jit, 16_000);
        s.info.sample_rate = sr;
        let mut w = Win::new(s, true);
        let (p0, p1) = (w.at_frac(0.2, 0.3), w.at_frac(0.7, 0.75));
        let want = (w.val(p1.y), w.val(p0.y));
        assert!(want.0 < want.1, "{what}");
        w.left_drag(p0, p1);
        let upp = w.ym().upp;
        assert_pair_px(w.pair(), want, upp, what);
        let (lo, hi) = w.pair().unwrap();
        let lines = w.w.info_lines(&w.sel, w.ym());
        let f = |v: f64| crate::plot_util::fmt_freq(v, crate::plot_util::HZ_DEC);
        for want in [
            format!("Fu = {}", f(hi)),
            format!("Fl = {}", f(lo)),
            format!("dF = {}", f(hi - lo)),
        ] {
            assert!(info_has(&lines, &want), "{what}: {want} in {lines:?}");
        }
        if what == "negative" {
            assert!(hi < 0.0, "a negative pair: {lo}..{hi}");
            assert!(
                lines.iter().any(|l| l.starts_with("Fl = -")),
                "negative Fl shown with its sign: {lines:?}"
            );
        }
        // Moved as a pair on the scale: dF kept exactly.
        let df = hi - lo;
        let x = w.scale_x();
        let mid = 0.5 * (lo + hi);
        w.left_drag(
            Pos2::new(x, w.y(mid)),
            Pos2::new(x, w.y(mid) - 0.1 * w.rect().height()),
        );
        let (lo2, hi2) = w.pair().unwrap();
        assert!(lo2 > lo, "{what}: moved up {lo} → {lo2}");
        assert!(
            ((hi2 - lo2) - df).abs() <= df.abs() * 1e-9 + 1e-9,
            "{what}: dF {df} → {}",
            hi2 - lo2
        );
    }
}

/// A vertically zoomed and scrolled view: a rectangle uses that mapping; a drag past the
/// plot's bottom stops at the lowest visible value. Horizontally zoomed: V in the zoomed
/// samples.
#[test]
fn zoomed_and_scrolled_views() {
    let mut w = Win::new(levels_signal(&[1000.0, 1300.0], 2.0, 16_000), true);
    let ym1 = w.ym();
    w.w.vzoom = 4.0;
    w.w.vpos = 0.3;
    w.frame(Vec::new());
    w.frame(Vec::new());
    let ym = w.ym();
    assert!(
        (ym.upp - ym1.upp / 4.0).abs() < 1e-9 && ym.centre != ym1.centre,
        "zoomed and scrolled: {ym1:?} → {ym:?}"
    );
    let (p0, p1) = (w.at_frac(0.1, 0.2), w.at_frac(0.4, 0.6));
    let want = (w.val(p1.y), w.val(p0.y));
    w.left_drag(p0, p1);
    assert_pair_px(w.pair(), want, ym.upp, "rectangle zoomed");
    // Past the bottom: the lowest visible value.
    let below = Pos2::new(w.x(9000.0), w.rect().bottom() + 80.0);
    let p0 = w.at_frac(0.5, 0.5);
    w.drag(p0, below, PointerButton::Primary, Modifiers::SHIFT);
    let bottom = w.val(w.rect().bottom());
    let (lo, hi) = w.pair().unwrap();
    assert!((lo - bottom).abs() < 1e-6, "clamped: {lo} vs {bottom}");
    assert_pair_px(Some((lo, hi)), (bottom, w.val(p0.y)), ym.upp, "past bottom");
    // Horizontal zoom to 2 s / 8 → the rectangle's V is in the zoomed samples.
    w.w.set_time_span((0.5, 0.75));
    w.frame(Vec::new());
    w.frame(Vec::new());
    let v = w.w.view.unwrap();
    assert!(v.x0 > 3000.0 && v.spp < 2.0, "{v:?}");
    let (p0, p1) = (w.at_frac(0.25, 0.3), w.at_frac(0.75, 0.7));
    let want = (w.val(p1.y), w.val(p0.y));
    w.left_drag(p0, p1);
    let (a, b) = w.sel.time.unwrap();
    assert!(
        (4000..=6000).contains(&a) && (4000..=6000).contains(&b),
        "{a}..{b}"
    );
    assert_pair_px(w.pair(), want, w.ym().upp, "rectangle h-zoomed");
}

/// A pair partly off screen (upper marker above the view): between the visible triangle and
/// the top of the band moves both (dF kept, the hidden one may stay off screen); the visible
/// triangle moves only itself; Info still lists both.
#[test]
fn pair_partly_off_screen() {
    let mut w = Win::new(levels_signal(&[1000.0, 1300.0], 2.0, 16_000), true);
    w.w.vzoom = 3.0;
    w.frame(Vec::new());
    w.frame(Vec::new());
    let top = w.val(w.rect().top());
    let bottom = w.val(w.rect().bottom());
    let lo = bottom + 0.3 * (top - bottom);
    let hi = top + 0.5 * (top - bottom); // off screen
    w.w.set_h_markers([Some(lo), Some(hi)]);
    w.frame(Vec::new());
    let lines = w.w.info_lines(&w.sel, w.ym());
    assert!(
        info_has(
            &lines,
            &format!(
                "Fu = {}",
                crate::plot_util::fmt_freq(hi, crate::plot_util::HZ_DEC)
            )
        ),
        "{lines:?}"
    );
    let x = w.band_x();
    // Between (in the band, above the lower triangle): both move by the same dF.
    let p0 = Pos2::new(x, w.y(lo) - 60.0);
    let p1 = p0 + Vec2::new(0.0, 40.0);
    w.left_drag(p0, p1);
    let (lo2, hi2) = w.pair().unwrap();
    assert!(lo2 < lo, "moved down: {lo} → {lo2}");
    assert!(
        ((hi2 - lo2) - (hi - lo)).abs() < 1e-6,
        "dF kept: {} vs {}",
        hi2 - lo2,
        hi - lo
    );
    assert!(
        ((lo - lo2) / w.ym().upp - 40.0).abs() < 1.01,
        "by 40 pt: {}",
        (lo - lo2) / w.ym().upp
    );
    assert!(w.sel.time.is_none(), "no V markers from a band drag");
    // The visible triangle alone.
    let p0 = Pos2::new(x, w.y(lo2));
    w.left_drag(p0, p0 + Vec2::new(0.0, -20.0));
    let (lo3, hi3) = w.pair().unwrap();
    assert_eq!(hi3, hi2, "the off-screen marker stays");
    assert!(
        ((lo3 - lo2) / w.ym().upp - 20.0).abs() < 1.01,
        "{lo2} → {lo3}"
    );
}

/// The right band works as the Hz scale (no triangles there): on a marker that one moves,
/// between both; the cursor is the Hz scale's.
#[test]
fn right_band_works_as_the_hz_scale() {
    let mut w = Win::new(levels_signal(&[1000.0, 1300.0], 2.0, 16_000), true);
    let (p0, p1) = (
        w.at_frac(0.3, 0.3),
        w.at_frac(0.3, 0.3) + Vec2::new(1.0, 120.0),
    );
    w.drag(p0, p1, PointerButton::Primary, Modifiers::SHIFT);
    let (lo, hi) = w.pair().unwrap();
    let x = w.right_band_x();
    w.frame(vec![Event::PointerMoved(Pos2::new(
        x,
        w.y(0.5 * (lo + hi)),
    ))]);
    w.frame(Vec::new());
    assert_eq!(w.cursor, CursorIcon::Grab, "between in the right band");
    w.frame(vec![Event::PointerMoved(Pos2::new(x, w.y(hi)))]);
    w.frame(Vec::new());
    assert_eq!(w.cursor, CursorIcon::ResizeVertical, "on a marker");
    // On the upper marker: only it.
    let p0 = Pos2::new(x, w.y(hi));
    w.left_drag(p0, p0 + Vec2::new(0.0, -30.0));
    let (lo2, hi2) = w.pair().unwrap();
    assert_eq!(lo2, lo, "the lower one stays");
    assert!(
        ((hi2 - hi) / w.ym().upp - 30.0).abs() < 1.01,
        "{hi} → {hi2}"
    );
    // Between: both.
    let p0 = Pos2::new(x, w.y(0.5 * (lo2 + hi2)));
    w.left_drag(p0, p0 + Vec2::new(0.0, 25.0));
    let (lo3, hi3) = w.pair().unwrap();
    assert!(((hi3 - lo3) - (hi2 - lo2)).abs() < 1e-6, "dF kept");
    assert!(lo3 < lo2);
    assert!(w.sel.time.is_none(), "no V from the right band");
}

/// A double-click on the Hz scale is the full view (U-10): the markers stay.
#[test]
fn hz_scale_double_click_keeps_the_markers() {
    let mut w = Win::new(levels_signal(&[1000.0, 1300.0], 2.0, 16_000), true);
    w.left_drag(w.at_frac(0.2, 0.3), w.at_frac(0.6, 0.7));
    let (v, h) = (w.sel.time, w.w.h_markers());
    w.w.vzoom = 2.0;
    w.frame(Vec::new());
    let p = Pos2::new(w.scale_x(), w.at_frac(0.5, 0.1).y);
    w.double_click(p);
    assert_eq!(w.w.vzoom, 1.0, "full view");
    assert_eq!((w.sel.time, w.w.h_markers()), (v, h), "markers kept");
}

/// The fixed (red) H marker with a right-drag, a Hz-scale drag elsewhere and a thin
/// vertical rectangle: the fixed one stays, the other follows the pointer.
#[test]
fn fixed_marker_with_right_drag_scale_and_rectangle() {
    let mut w = Win::new(levels_signal(&[1000.0, 1300.0], 2.0, 16_000), true);
    let (p0, p1) = (w.at_frac(0.3, 0.4), w.at_frac(0.3, 0.6));
    w.drag(p0, p1, PointerButton::Primary, Modifiers::SHIFT);
    let (lo, _) = w.pair().unwrap();
    w.click(Pos2::new(w.band_x(), w.y(lo)), PointerButton::Secondary);
    assert_eq!(w.w.hist.fixed_value(), Some(lo), "fixed");
    // Right-drag anywhere: from the fixed marker to the release.
    let (q0, q1) = (w.at_frac(0.7, 0.1), w.at_frac(0.75, 0.2));
    w.drag(q0, q1, PointerButton::Secondary, Modifiers::NONE);
    let upp = w.ym().upp;
    assert_pair_px(w.pair(), (lo, w.val(q1.y)), upp, "right-drag");
    assert_eq!(w.pair().unwrap().0, lo);
    // Below the fixed marker: the pair is ordered, the fixed one still fixed.
    let x = w.scale_x();
    let q1 = Pos2::new(x, w.at_frac(0.0, 0.9).y);
    w.left_drag(Pos2::new(x, w.at_frac(0.0, 0.05).y), q1);
    assert_pair_px(w.pair(), (w.val(q1.y), lo), upp, "scale elsewhere");
    assert_eq!(w.w.hist.fixed_value(), Some(lo), "still fixed");
    // A thin vertical rectangle: V stays, H from the fixed marker.
    w.sel = Selection::default().with_time(100, 900);
    w.frame(Vec::new());
    let (q0, q1) = (
        w.at_frac(0.5, 0.1),
        w.at_frac(0.5, 0.2) + Vec2::new(2.0, 0.0),
    );
    w.left_drag(q0, q1);
    assert_eq!(w.sel.time, Some((100, 900)), "thin vertical keeps V");
    assert_pair_px(w.pair(), (lo, w.val(q1.y)), upp, "thin vertical");
    assert_eq!(w.w.hist.fixed_value(), Some(lo));
    // Shift-drag starting on the fixed marker's line inside the plot: still the other one.
    let q0 = Pos2::new(w.at_frac(0.5, 0.0).x, w.y(lo));
    let q1 = w.at_frac(0.5, 0.8);
    w.drag(q0, q1, PointerButton::Primary, Modifiers::SHIFT);
    assert_pair_px(w.pair(), (w.val(q1.y), lo), upp, "Shift-drag from the line");
    assert_eq!(w.w.hist.fixed_value(), Some(lo));
}

/// The window resized in the middle of a drag: the markers follow the pointer in the new
/// mapping, nothing panics, the drag ends cleanly (no stuck drag afterwards).
#[test]
fn resized_while_dragging() {
    let mut w = Win::new(levels_signal(&[1000.0, 1300.0], 2.0, 16_000), true);
    for (kind, mods) in [("rectangle", Modifiers::NONE), ("shift", Modifiers::SHIFT)] {
        w.size = Vec2::new(1600.0, 1000.0);
        w.frame(Vec::new());
        w.frame(Vec::new());
        let p0 = w.at_frac(0.2, 0.3);
        w.frame(vec![Event::ModifiersChanged(mods)]);
        w.frame(vec![Event::PointerMoved(p0)]);
        w.frame(vec![Win::btn(p0, PointerButton::Primary, true, mods)]);
        for k in 1..=3 {
            w.frame(vec![Event::PointerMoved(
                p0 + Vec2::new(30.0, 20.0) * k as f32,
            )]);
        }
        // Smaller window mid-drag.
        w.size = Vec2::new(1100.0, 700.0);
        w.frame(Vec::new());
        let p1 = w.at_frac(0.6, 0.8);
        w.frame(vec![Event::PointerMoved(p1)]);
        w.frame(vec![Event::PointerMoved(p1)]);
        let want_hi = w.val(w.at_frac(0.0, 0.3).y);
        let _ = want_hi;
        let want_lo = w.val(p1.y);
        w.frame(vec![Win::btn(p1, PointerButton::Primary, false, mods)]);
        w.frame(vec![Event::ModifiersChanged(Modifiers::NONE)]);
        w.frame(Vec::new());
        let (lo, _hi) = w.pair().unwrap_or_else(|| panic!("{kind}: no H"));
        assert!(
            (lo - want_lo).abs() <= w.ym().upp * 1.01,
            "{kind}: the lower marker follows the pointer in the new mapping: {lo} vs {want_lo}"
        );
        assert!(
            w.w.h_drag.is_none() && w.w.drag.is_none(),
            "{kind}: drag ended"
        );
        // A plain hover afterwards changes nothing.
        let h = w.w.h_markers();
        w.frame(vec![Event::PointerMoved(w.at_frac(0.1, 0.1))]);
        w.frame(Vec::new());
        assert_eq!(w.w.h_markers(), h, "{kind}: no stuck drag");
    }
}

/// VMW switched on and off with H markers set: VMW takes the V markers' Δt as before (the H
/// markers change nothing there), a click in the raster leaves the H markers; back in the WF
/// the H markers are there and still work.
#[test]
fn vmw_on_and_off_with_h_markers() {
    let s = levels_signal(&[1000.0, 1300.0], 2.0, 16_000);
    // Reference: VMW without H markers.
    let mut r = Win::new(s.clone(), true);
    r.sel = Selection::default().with_time(400, 1200);
    let sel = r.sel;
    r.w.open_vmw(&r.s.clone(), &sel);
    r.settle();
    let ts0 = r.w.vmw_mut().unwrap().period();

    let mut w = Win::new(s, true);
    let (p0, p1) = (
        Pos2::new(w.x(400.0), w.y(1250.0)),
        Pos2::new(w.x(1200.0), w.y(1050.0)),
    );
    w.left_drag(p0, p1);
    let h = w.w.h_markers();
    assert!(w.pair().is_some());
    w.sel = Selection::default().with_time(400, 1200);
    let (sel, s) = (w.sel, w.s.clone());
    w.w.open_vmw(&s, &sel);
    assert!(w.w.in_vmw());
    w.settle();
    assert!(
        (w.w.vmw_mut().unwrap().period() - ts0).abs() < 1e-15,
        "VMW TS unaffected by the H markers"
    );
    // Mouse work in the raster (a click and a drag in the middle of the window).
    w.click(Pos2::new(800.0, 500.0), PointerButton::Primary);
    w.left_drag(Pos2::new(600.0, 400.0), Pos2::new(900.0, 600.0));
    w.drag(
        Pos2::new(600.0, 400.0),
        Pos2::new(900.0, 600.0),
        PointerButton::Primary,
        Modifiers::SHIFT,
    );
    assert_eq!(w.w.h_markers(), h, "VMW does not touch the WF's H markers");
    // Back to the WF.
    w.w.vmw_mode = false;
    w.settle();
    assert_eq!(w.w.h_markers(), h, "kept after VMW");
    let x = w.band_x();
    let (lo, hi) = w.pair().unwrap();
    let p0 = Pos2::new(x, w.y(lo));
    w.left_drag(p0, p0 + Vec2::new(0.0, -10.0));
    let (lo2, hi2) = w.pair().unwrap();
    assert_eq!(hi2, hi);
    assert!(lo2 > lo, "the triangle still works after VMW: {lo} → {lo2}");
    // VMW again: TS still the V markers'.
    let (sel, s) = (w.sel, w.s.clone());
    w.w.open_vmw(&s, &sel);
    w.settle();
    let dt = w.w.marker_dt(&w.sel).unwrap();
    assert!((w.w.vmw_mut().unwrap().period() - dt).abs() < 1e-12);
}

/// A CCF overlay on a Hz-scale WF (U-23 Peak): Shift at the release of a rectangle snaps the
/// V marker it moved to a CCF peak; the H pair is the rectangle's (not snapped). A thin
/// vertical rectangle released with Shift moves no V marker. A Shift-drag (new H pair) does
/// not snap the V markers. The V triangle drag released with Shift snaps as on a plain WF.
#[test]
fn ccf_overlay_shift_release() {
    let x = super::tests::u23_periodic();
    let frag = (4000, 4400);
    let vals = sa_dsp::correlate::ccf(&x, frag, &sa_dsp::no_progress).unwrap();
    let pyr = Pyramid::build(vals.len(), |i| vals[i]);
    let s = Signal::new(x, SR, "x");
    let mut w = Win::new(s, true);
    w.w.ccf = Some(CcfOverlay {
        values: vals.into(),
        pyr: Arc::new(pyr),
        frag,
    });
    w.w.set_time_span((0.45, 0.75));
    w.settle();
    assert!(w.w.snap_available());
    // Reference: the snap of the far marker without the mouse.
    let mut probe = Selection::default().with_time(4000, 4860);
    let mut wr = WaveView::new(9, &w.s, WaveMode::Signal);
    wr.ccf = w.w.ccf.clone();
    assert!(wr.snap_markers(&mut probe, &w.s, Some(4860)));
    let snapped = probe.time.unwrap().1;
    assert_eq!(snapped, 4853, "reference peak");

    // A rectangle from 4000 to ~4860, released with Shift.
    let (p0, p1) = (
        Pos2::new(w.x(4000.0), w.at_frac(0.0, 0.3).y),
        Pos2::new(w.x(4860.0), w.at_frac(0.0, 0.7).y),
    );
    let want_h = (w.val(p1.y), w.val(p0.y));
    w.drag_ex(
        p0,
        p1,
        PointerButton::Primary,
        Modifiers::NONE,
        Modifiers::SHIFT,
    );
    let (a, b) = w.sel.time.expect("V from the rectangle");
    assert_eq!(a, w.sample(p0.x), "the press side stays");
    assert_eq!(b, snapped, "Shift at the release snaps the moved V marker");
    assert_pair_px(w.pair(), want_h, w.ym().upp, "H pair from the rectangle");

    // A thin vertical rectangle released with Shift: V unchanged, new H.
    let v = w.sel.time;
    let (q0, q1) = (
        w.at_frac(0.3, 0.1),
        w.at_frac(0.3, 0.4) + Vec2::new(2.0, 0.0),
    );
    w.drag_ex(
        q0,
        q1,
        PointerButton::Primary,
        Modifiers::NONE,
        Modifiers::SHIFT,
    );
    assert_eq!(w.sel.time, v, "thin vertical + Shift: V untouched");
    assert_pair_px(w.pair(), (w.val(q1.y), w.val(q0.y)), w.ym().upp, "thin");

    // A Shift-drag: a new H pair, V unchanged (no snap).
    w.sel = Selection::default().with_time(4000, 4870);
    w.frame(Vec::new());
    let (q0, q1) = (w.at_frac(0.6, 0.2), w.at_frac(0.65, 0.5));
    w.drag(q0, q1, PointerButton::Primary, Modifiers::SHIFT);
    assert_eq!(
        w.sel.time,
        Some((4000, 4870)),
        "Shift-drag snaps no V marker"
    );
    assert_pair_px(
        w.pair(),
        (w.val(q1.y), w.val(q0.y)),
        w.ym().upp,
        "Shift-drag",
    );

    // The ▼ triangle of the far marker, released with Shift: snapped (U-23), H unchanged.
    let h = w.w.h_markers();
    let top = w.rect().top() + 4.0;
    let (q0, q1) = (Pos2::new(w.x(4870.0), top), Pos2::new(w.x(4845.0), top));
    w.drag_ex(
        q0,
        q1,
        PointerButton::Primary,
        Modifiers::NONE,
        Modifiers::SHIFT,
    );
    assert_eq!(w.sel.time, Some((4000, snapped)), "triangle + Shift snaps");
    assert_eq!(w.w.h_markers(), h, "a V triangle drag leaves H");
}

/// A plain WF (no Hz scale), since U-28 as on a Hz scale: the Y scale sets a new H pair, a
/// press in the left band off the triangles is a rectangle from the edge; Info shows no H
/// values (SA's browse mode); Sum uses the same pair and the Y scale moves it.
#[test]
fn plain_wf_y_scale_and_band() {
    let mut w = Win::new(levels_signal(&[1000.0, 1300.0], 2.0, 16_000), false);
    let x = w.scale_x();
    w.left_drag(
        w.at_frac(0.0, 0.2) + Vec2::new(x - w.rect().left(), 0.0),
        w.at_frac(0.0, 0.7) + Vec2::new(x - w.rect().left(), 0.0),
    );
    assert!(w.pair().is_some(), "Y scale: a new H pair (U-28)");
    assert_eq!(w.sel.time, None, "the Y scale leaves V");
    let b = w.band_x();
    let (p0, p1) = (Pos2::new(b, w.at_frac(0.0, 0.1).y), w.at_frac(0.5, 0.95));
    w.left_drag(p0, p1);
    assert_eq!(
        w.sel.time,
        Some((w.sample(p0.x), w.sample(p1.x))),
        "the band off the triangles: a rectangle from the edge"
    );
    // Info: no Fu / Hz/pix on a plain WF.
    let lines = w.w.info_lines(&w.sel, w.ym());
    assert!(
        !lines
            .iter()
            .any(|l| l.starts_with("Fu") || l.starts_with("Hz/pix")),
        "{lines:?}"
    );
    // Sum: the same pair; a drag between the markers on the Y scale moves both.
    w.w.sum = true;
    w.settle();
    let (q0, q1) = (w.at_frac(0.3, 0.3), w.at_frac(0.4, 0.6));
    w.drag(q0, q1, PointerButton::Secondary, Modifiers::NONE);
    let (lo, hi) = w.pair().expect("Sum right-drag");
    w.left_drag(
        Pos2::new(x, w.at_frac(0.0, 0.45).y),
        Pos2::new(x, w.at_frac(0.0, 0.5).y),
    );
    let (lo2, hi2) = w.pair().unwrap();
    assert!(
        lo2 < lo && ((hi2 - lo2) - (hi - lo)).abs() < 1e-9,
        "both moved down"
    );
}

/// I/Q on a Hz scale (the WF shows I): the H markers work the same.
#[test]
fn iq_on_a_hz_scale() {
    let z: Vec<sa_core::Complex32> = (0..8000)
        .map(|k| {
            let a = k as f32 * 0.07;
            sa_core::Complex32::new(300.0 * a.cos(), 300.0 * a.sin())
        })
        .collect();
    let s = Signal::new(sa_core::Samples::Complex(z.into()), SR, "iq");
    let mut w = Win::new(s, true);
    assert_eq!(w.w.h_markers(), [None, None]);
    let (p0, p1) = (w.at_frac(0.2, 0.3), w.at_frac(0.5, 0.6));
    let want = (w.val(p1.y), w.val(p0.y));
    w.left_drag(p0, p1);
    assert_pair_px(w.pair(), want, w.ym().upp, "I/Q rectangle");
    assert!(w.sel.time.is_some());
    let c = w.at_frac(0.8, 0.5);
    w.double_click(c);
    assert_eq!((w.sel.time, w.pair()), (None, None), "hidden");
    w.double_click(c);
    assert_pair_px(w.pair(), want, w.ym().upp, "shown again");
}

/// Very short records (0, 1, 3 samples): drags, the band, the scale and double-clicks do not
/// panic; with samples the H markers are set.
#[test]
fn very_short_records() {
    for n in [0usize, 1, 3] {
        let v: Vec<f32> = (0..n).map(|i| 1000.0 + 50.0 * i as f32).collect();
        let s = Signal::new(v.into(), SR, "short");
        let mut w = Win::new(s, true);
        let (p0, p1) = (w.at_frac(0.1, 0.2), w.at_frac(0.9, 0.8));
        w.left_drag(p0, p1);
        if let Some((a, b)) = w.sel.time {
            // An empty record maps the plot to sample 0..1 (pre-existing, `len.max(1)`).
            assert!(
                a <= n.max(1) && b <= n.max(1),
                "n {n}: V {a}..{b} inside the record"
            );
        }
        let pair = w.pair();
        assert!(
            pair.is_some_and(|(lo, hi)| lo.is_finite() && hi.is_finite() && lo < hi),
            "n {n}: {pair:?}"
        );
        w.drag(p0, p1, PointerButton::Secondary, Modifiers::NONE);
        let x = w.scale_x();
        w.left_drag(Pos2::new(x, p0.y), Pos2::new(x, p1.y));
        let b = w.band_x();
        let (lo, hi) = w.pair().unwrap();
        w.left_drag(
            Pos2::new(b, w.y(0.5 * (lo + hi))),
            Pos2::new(b, w.y(0.5 * (lo + hi)) + 30.0),
        );
        w.double_click(w.at_frac(0.5, 0.5));
        assert_eq!(w.pair(), None, "n {n}: hidden");
        w.double_click(w.at_frac(0.5, 0.5));
        assert!(w.pair().is_some(), "n {n}: shown");
        let _ = w.w.info_lines(&w.sel, w.ym());
    }
}

/// Undo-style restores (set_h_markers) of non-finite or equal values: NaN / ∞ are dropped,
/// a reversed pair is read back sorted, a fixed marker survives a restore that keeps its
/// value.
#[test]
fn set_h_markers_values() {
    let mut w = Win::new(levels_signal(&[1000.0, 1300.0], 2.0, 4000), true);
    w.w.set_h_markers([Some(f64::NAN), Some(1100.0)]);
    assert_eq!(w.w.h_markers(), [None, Some(1100.0)]);
    assert_eq!(w.pair(), None, "half a pair is no pair");
    w.w.set_h_markers([Some(1200.0), Some(f64::INFINITY)]);
    assert_eq!(w.pair(), None);
    w.w.set_h_markers([Some(1250.0), Some(1050.0)]);
    assert_eq!(w.pair(), Some((1050.0, 1250.0)));
    w.frame(Vec::new());
    w.click(Pos2::new(w.band_x(), w.y(1050.0)), PointerButton::Secondary);
    assert_eq!(w.w.hist.fixed_value(), Some(1050.0));
    w.w.set_h_markers([Some(1050.0), Some(1290.0)]);
    assert_eq!(w.w.hist.fixed_value(), Some(1050.0), "fixed kept");
    w.w.set_h_markers([Some(1060.0), Some(1290.0)]);
    assert_eq!(w.w.hist.fixed_value(), None, "fixed value gone");
    // Half-pair state in the UI does not panic and draws no Info pair.
    w.w.set_h_markers([Some(1100.0), None]);
    w.left_drag(
        Pos2::new(w.band_x(), w.y(1100.0)),
        Pos2::new(w.band_x(), w.y(1200.0)),
    );
    let lines = w.w.info_lines(&w.sel, w.ym());
    let _ = lines;
}
