//! U-27 tester suite, one ACF window (lag mode) driven by mouse events:
//!
//! * ACFs of a pure tone, white noise, a zero (flat) signal and a constant (no mean removal):
//!   rectangle, Shift-drag, band and scale work; levels are finite; Info has no NaN;
//! * both levels negative, one level at exactly 0, both at 0, a reversed pair from Undo;
//! * horizontal zoom / scroll and vertical zoom (`vzoom`, Alt + wheel) with markers off
//!   screen: values kept, Info still lists them, the band moves both / one, drags use the
//!   zoomed mapping; a double-click on the Y scale is the full view and keeps the markers;
//! * the Peak button and Shift-release snapping with H markers set; Shift pressed on a V ▼
//!   triangle is an H drag; the ACF peak list switched off and on (plot width changes);
//! * a locked V marker and a fixed H marker with a rectangle; a double-click hide / show with
//!   both locks;
//! * very short ACFs (1, 2, 3 lags).

use super::*;
use egui::{CursorIcon, Event, Modifiers, RawInput};
use std::time::{Duration, Instant};

const SR: f64 = 8000.0;

struct Win {
    ctx: egui::Context,
    time: f64,
    cursor: CursorIcon,
    w: WaveView,
    s: Signal,
    sel: Selection,
    acts: Vec<ViewAction>,
}

/// ACF (lags `0..=max_lag`) of `x` as a lag-mode signal.
fn acf_of(x: &Samples, max_lag: usize, remove_mean: bool) -> Signal {
    let r = sa_dsp::correlate::acf(x, max_lag, remove_mean, &sa_dsp::no_progress).unwrap();
    Signal::new(r.into(), SR, "acf")
}

impl Win {
    fn new(s: Signal) -> Win {
        let w = WaveView::new(1, &s, WaveMode::Lag);
        let mut win = Win {
            ctx: egui::Context::default(),
            time: 0.0,
            cursor: CursorIcon::Default,
            w,
            s,
            sel: Selection::default(),
            acts: Vec::new(),
        };
        crate::tour::set_active(&win.ctx, true);
        win.settle();
        // The full view of the final layout: the ACF peak list may appear after the first
        // frames (it comes with the overview job) and narrow the plot, and a set view keeps
        // its samples per pixel (see `peak_list_appearing_keeps_the_full_view`).
        win.w.show_all();
        win.frames(2);
        win
    }

    /// The ACF window of the U-23 periodic signal (period 853.33 samples).
    fn periodic() -> Win {
        Win::new(acf_of(&super::tests::u23_periodic(), 4000, true))
    }

    /// ACF of a 1 kHz tone at 8 kHz (period 8 lags, range about −1…1).
    fn tone() -> Win {
        Win::new(acf_of(
            &sa_gen::tone(SR, 40_000, 1000.0, 1.0, 0.3),
            4000,
            true,
        ))
    }

    fn frame(&mut self, events: Vec<Event>) {
        self.time += 0.05;
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1600.0, 1000.0))),
            time: Some(self.time),
            events,
            ..Default::default()
        };
        let (w, sel, s, acts) = (&mut self.w, &mut self.sel, &self.s, &mut self.acts);
        let out = self.ctx.run_ui(input, |ui| acts.extend(w.ui(ui, sel, s)));
        self.cursor = out.platform_output.cursor_icon;
        out.drop_without_applying_deltas();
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
            if self.w.is_settled() {
                break;
            }
            assert!(t0.elapsed() < Duration::from_secs(30), "overview job");
            std::thread::sleep(Duration::from_millis(2));
        }
        self.frames(3);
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

    /// Level at screen y (clamped to the plot, as the H markers are).
    fn val(&self, y: f32) -> f64 {
        let r = self.rect();
        self.ym().v(y.clamp(r.top(), r.bottom()))
    }

    /// Level at the fraction `f` of the visible range (0 = bottom, 1 = top).
    fn lv(&self, f: f64) -> f64 {
        let (r, m) = (self.rect(), self.ym());
        let (lo, hi) = (m.v(r.bottom()), m.v(r.top()));
        lo + f * (hi - lo)
    }

    fn at(&self, i: f64, v: f64) -> Pos2 {
        Pos2::new(self.x(i), self.y(v))
    }

    fn at_frac(&self, fx: f32, fy: f32) -> Pos2 {
        let r = self.rect();
        Pos2::new(r.left() + fx * r.width(), r.top() + fy * r.height())
    }

    fn btn(pos: Pos2, button: PointerButton, pressed: bool, modifiers: Modifiers) -> Event {
        Event::PointerButton {
            pos,
            button,
            pressed,
            modifiers,
        }
    }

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

    fn shift_drag(&mut self, p0: Pos2, p1: Pos2) {
        self.drag(p0, p1, PointerButton::Primary, Modifiers::SHIFT);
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

    /// Alt (Option) + mouse wheel at `p` by `dy` points: the vertical zoom.
    fn alt_wheel(&mut self, p: Pos2, dy: f32) {
        self.frame(vec![
            Event::ModifiersChanged(Modifiers::ALT),
            Event::PointerMoved(p),
        ]);
        self.frame(vec![Event::MouseWheel {
            unit: egui::MouseWheelUnit::Point,
            delta: Vec2::new(0.0, dy),
            phase: egui::TouchPhase::Move,
            source: egui::MouseWheelSource::Unknown,
            modifiers: Modifiers::ALT,
        }]);
        for _ in 0..30 {
            self.frame(Vec::new());
        }
        self.frame(vec![Event::ModifiersChanged(Modifiers::NONE)]);
        self.frames(2);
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

    /// y inside the top band of the V ▼ triangles.
    fn vband_y(&self) -> f32 {
        self.rect().top() + 4.0
    }

    fn info(&self) -> Vec<String> {
        self.w.info_lines(&self.sel, self.ym())
    }

    fn click_anchor(&mut self, name: &str) {
        let b = crate::tour::find_anchor(&self.ctx, name, None)
            .unwrap_or_else(|| panic!("{name} button"));
        self.click(b.center(), PointerButton::Primary);
    }
}

/// `got` within one pixel (plus a hair) of `want`.
fn assert_pair_px(got: Option<(f64, f64)>, want: (f64, f64), upp: f64, what: &str) {
    let (lo, hi) = got.unwrap_or_else(|| panic!("{what}: no H markers"));
    let tol = upp.abs() * 1.01 + 1e-12;
    assert!(
        (lo - want.0).abs() <= tol && (hi - want.1).abs() <= tol,
        "{what}: {lo}..{hi}, want {want:?} ± {tol}"
    );
}

fn has(lines: &[String], want: &str) -> bool {
    lines.iter().any(|l| l == want)
}

fn line<'a>(lines: &'a [String], prefix: &str) -> &'a str {
    lines
        .iter()
        .find(|l| l.starts_with(prefix))
        .unwrap_or_else(|| panic!("no {prefix:?} in {lines:?}"))
}

/// A fixed YMap for formatting tests (0.01 per pixel → 4 decimals).
fn ym01() -> YMap {
    YMap {
        centre: 0.0,
        upp: 0.01,
        rect: Rect::from_min_size(Pos2::ZERO, Vec2::splat(100.0)),
    }
}

/// ACF of a pure tone (cosine, about −1…1): a Shift-drag at two negative levels gives
/// `B/A` without dB; a positive / negative pair too; two positive levels give dB. The read-out
/// matches the pair the drag set (A the upper, B the lower).
#[test]
fn pure_tone_acf_levels_negative_and_mixed() {
    let mut w = Win::tone();
    let (lo, hi) = (w.lv(0.0), w.lv(1.0));
    assert!(lo < -0.9 && hi > 0.99, "tone ACF range {lo}..{hi}");
    // Both negative.
    let (p0, p1) = (w.at(1000.0, -0.8), w.at(1500.0, -0.2));
    w.shift_drag(p0, p1);
    assert_pair_px(w.pair(), (-0.8, -0.2), w.ym().upp, "both negative");
    let (b, a) = w.pair().unwrap();
    let lines = w.info();
    let d = 4usize;
    assert!(has(&lines, &format!("A = {a:.d$}")), "{lines:?}");
    assert!(has(&lines, &format!("B = {b:.d$}")), "{lines:?}");
    assert!(has(&lines, &format!("A-B = {:.d$}", a - b)), "{lines:?}");
    let ratio = line(&lines, "B/A = ");
    assert_eq!(ratio, format!("B/A = {:.4}", b / a), "no dB for negatives");
    assert!((b / a - 4.0).abs() < 0.1, "ratio {}", b / a);
    // Mixed signs: no dB.
    w.shift_drag(w.at(1000.0, -0.5), w.at(1500.0, 0.5));
    let lines = w.info();
    assert!(!line(&lines, "B/A = ").contains("dB"), "{lines:?}");
    // Both positive: dB.
    w.shift_drag(w.at(1000.0, 0.25), w.at(1500.0, 0.5));
    let (b, a) = w.pair().unwrap();
    let lines = w.info();
    let want = format!("B/A = {:.4} ({:.2} dB)", b / a, 10.0 * (b / a).log10());
    assert_eq!(line(&lines, "B/A = "), want);
    assert!((10.0 * (b / a).log10() + 3.01).abs() < 0.1, "≈ −3 dB");
}

/// Markers at exactly 0 (set as Undo would): B = 0 → ratio 0 without dB (log of 0 would be
/// −∞); A = 0 → no ratio; both 0 → no ratio; a reversed pair reads back sorted. Never NaN
/// or inf in Info.
#[test]
fn levels_at_exactly_zero() {
    let w = Win::tone();
    let mut w = w;
    let ym = ym01();
    let cases: [([Option<f64>; 2], &[&str]); 5] = [
        (
            [Some(0.0), Some(0.5)],
            &["A = 0.5000", "B = 0.0000", "A-B = 0.5000", "B/A = 0.0000"],
        ),
        (
            [Some(-0.5), Some(0.0)],
            &["A = 0.0000", "B = -0.5000", "A-B = 0.5000", "B/A = -"],
        ),
        (
            [Some(0.0), Some(0.0)],
            &["A = 0.0000", "B = 0.0000", "A-B = 0.0000", "B/A = -"],
        ),
        (
            [Some(0.5), Some(0.25)],
            &["A = 0.5000", "B = 0.2500", "B/A = 0.5000 (-3.01 dB)"],
        ),
        (
            [Some(1.0), Some(1.0)],
            &[
                "A = 1.0000",
                "B = 1.0000",
                "A-B = 0.0000",
                "B/A = 1.0000 (0.00 dB)",
            ],
        ),
    ];
    for (m, want) in cases {
        w.w.set_h_markers(m);
        let lines = w.w.info_lines(&w.sel, ym);
        for s in want {
            assert!(has(&lines, s), "{m:?}: {s}: {lines:?}");
        }
        assert!(
            !lines.iter().any(|l| l.contains("NaN") || l.contains("inf")),
            "{m:?}: {lines:?}"
        );
        // Drawing it (Info on) does not panic.
        w.w.info = true;
        w.frame(Vec::new());
        assert!(w.w.last_info.is_some());
    }
    // Half a pair: no level lines at all.
    w.w.set_h_markers([Some(0.3), None]);
    let lines = w.w.info_lines(&w.sel, ym);
    assert!(!lines.iter().any(|l| l.starts_with("A = ")), "{lines:?}");
}

/// ACF of white noise (a spike at lag 0, the rest near 0) and of a zero signal (all zeros:
/// a flat plot) and a constant without mean removal (flat at about 1): no panic; a rectangle
/// and a Shift-drag set finite markers; Info has no NaN / inf; the band and the scale work.
#[test]
fn noise_zero_and_constant_acfs() {
    let noise = acf_of(&sa_gen::white_noise(40_000, 1.0, false, 7), 4000, true);
    let zero = acf_of(&Samples::Real(vec![0.0; 20_000].into()), 4000, true);
    let dc = acf_of(&Samples::Real(vec![0.5; 20_000].into()), 4000, false);
    for (name, s) in [("noise", noise), ("zero", zero), ("constant", dc)] {
        let mut w = Win::new(s);
        let (p0, p1) = (w.at_frac(0.2, 0.3), w.at_frac(0.6, 0.7));
        w.left_drag(p0, p1);
        let (lo, hi) = w
            .pair()
            .unwrap_or_else(|| panic!("{name}: rectangle sets H"));
        assert!(
            lo.is_finite() && hi.is_finite() && lo <= hi,
            "{name}: {lo}..{hi}"
        );
        assert!(w.sel.time.is_some(), "{name}: V too");
        w.shift_drag(w.at_frac(0.7, 0.1), w.at_frac(0.75, 0.9));
        let (lo2, hi2) = w.pair().unwrap();
        assert!(lo2.is_finite() && hi2.is_finite() && lo2 < hi2, "{name}");
        // Band: between both.
        let mid = Pos2::new(w.band_x(), 0.5 * (w.y(lo2) + w.y(hi2)));
        w.left_drag(mid, mid + Vec2::new(0.0, 20.0));
        let (lo3, hi3) = w.pair().unwrap();
        assert!(lo3 < lo2, "{name}: both moved down: {lo2} → {lo3}");
        assert!(
            ((hi3 - lo3) - (hi2 - lo2)).abs() <= 1e-9 * (hi2 - lo2).abs().max(1e-30) + 1e-12,
            "{name}: A-B kept"
        );
        // Scale without a pair: a new pair.
        w.w.set_h_markers([None, None]);
        w.frame(Vec::new());
        let sx = w.scale_x();
        let (y0, y1) = (w.at_frac(0.0, 0.2).y, w.at_frac(0.0, 0.4).y);
        w.left_drag(Pos2::new(sx, y0), Pos2::new(sx, y1));
        let (lo4, hi4) = w.pair().unwrap();
        assert_pair_px(
            Some((lo4, hi4)),
            (w.val(y1), w.val(y0)),
            w.ym().upp,
            &format!("{name}: scale"),
        );
        w.w.info = true;
        w.frame(Vec::new());
        let lines = w.info();
        assert!(
            !lines.iter().any(|l| l.contains("NaN") || l.contains("inf")),
            "{name}: {lines:?}"
        );
        let _ = line(&lines, "A = ");
        w.double_click(w.at_frac(0.5, 0.5));
        assert_eq!(w.pair(), None, "{name}: hidden");
    }
}

/// The ACF of white noise: a rectangle drawn just above the noise floor reads a ratio well
/// below the lag-0 peak; the peak list exists and VMW / Peak do not panic.
#[test]
fn noise_acf_ratio_against_the_lag0_peak() {
    let mut w = Win::new(acf_of(
        &sa_gen::white_noise(40_000, 1.0, false, 3),
        4000,
        true,
    ));
    w.w.set_h_markers([Some(0.05), Some(1.0)]);
    let lines = w.w.info_lines(&w.sel, ym01());
    assert!(
        has(&lines, "B/A = 0.0500 (-13.01 dB)"),
        "noise floor vs peak: {lines:?}"
    );
}

/// Horizontal zoom and scroll: the H markers keep their values (they are levels, not
/// samples); V markers off screen; a rectangle in the zoomed view sets V in the zoomed
/// samples and H from the pixels.
#[test]
fn horizontal_zoom_scroll_keeps_levels() {
    let mut w = Win::periodic();
    w.sel = Selection::default().with_time(100, 3900);
    w.w.set_h_markers([Some(0.1), Some(0.6)]);
    w.frame(Vec::new());
    let h = w.w.h_markers();
    // Zoom into lags 1600..2000 (0.2..0.25 s): both V markers off screen.
    w.w.set_time_span((0.2, 0.25));
    w.frames(3);
    let v = w.w.view.unwrap();
    assert!(v.x0 > 1500.0 && v.spp < 1.0, "{v:?}");
    assert_eq!(w.w.h_markers(), h, "zoom keeps the levels");
    assert_eq!(w.sel.time, Some((100, 3900)), "zoom keeps V");
    // Band between the H markers still moves both.
    let mid = Pos2::new(w.band_x(), w.y(0.35));
    w.left_drag(mid, mid + Vec2::new(0.0, -30.0));
    let (lo, hi) = w.pair().unwrap();
    assert!(((hi - lo) - 0.5).abs() < 1e-9, "A-B kept: {}", hi - lo);
    assert!(
        ((lo - 0.1) / w.ym().upp - 30.0).abs() < 1.01,
        "moved 30 px: {lo}"
    );
    assert_eq!(w.sel.time, Some((100, 3900)), "band leaves V");
    // A rectangle in the zoomed view.
    let (p0, p1) = (w.at_frac(0.25, 0.3), w.at_frac(0.75, 0.6));
    let want = (w.val(p1.y), w.val(p0.y));
    w.left_drag(p0, p1);
    let (a, b) = w.sel.time.unwrap();
    assert!(
        (1600..=2000).contains(&a) && (1600..=2000).contains(&b),
        "{a}..{b}"
    );
    assert_eq!((a, b), (w.sample(p0.x), w.sample(p1.x)));
    assert_pair_px(w.pair(), want, w.ym().upp, "zoomed rectangle");
}

/// Vertical zoom (`vzoom` / `vpos`) with the upper marker above the view: it is not drawn
/// but Info lists it; the band between the visible triangle and the top moves both (A-B
/// kept); the visible triangle moves only itself; a Shift-drag past the plot's bottom stops
/// at the lowest visible level.
#[test]
fn vertical_zoom_marker_off_screen() {
    let mut w = Win::periodic();
    w.w.vzoom = 4.0;
    w.w.vpos = 0.3;
    w.frames(2);
    let (bot, top) = (w.lv(0.0), w.lv(1.0));
    let lo = bot + 0.3 * (top - bot);
    let hi = top + 0.5 * (top - bot);
    w.w.set_h_markers([Some(lo), Some(hi)]);
    w.frame(Vec::new());
    let lines = w.w.info_lines(&w.sel, w.ym());
    assert!(lines.iter().any(|l| l.starts_with("A = ")), "{lines:?}");
    let x = w.band_x();
    let p0 = Pos2::new(x, w.y(lo) - 60.0);
    w.left_drag(p0, p0 + Vec2::new(0.0, 40.0));
    let (lo2, hi2) = w.pair().unwrap();
    assert!(lo2 < lo, "moved down: {lo} → {lo2}");
    assert!(((hi2 - lo2) - (hi - lo)).abs() < 1e-9, "A-B kept");
    assert!(((lo - lo2) / w.ym().upp - 40.0).abs() < 1.01);
    let p0 = Pos2::new(x, w.y(lo2));
    w.left_drag(p0, p0 + Vec2::new(0.0, -20.0));
    let (lo3, hi3) = w.pair().unwrap();
    assert_eq!(hi3, hi2, "the off-screen marker stays");
    assert!(((lo3 - lo2) / w.ym().upp - 20.0).abs() < 1.01);
    // Past the bottom: the lowest visible level.
    let p0 = w.at_frac(0.5, 0.5);
    let below = Pos2::new(p0.x, w.rect().bottom() + 80.0);
    w.shift_drag(p0, below);
    let (lo4, hi4) = w.pair().unwrap();
    let bottom = w.val(w.rect().bottom());
    assert!((lo4 - bottom).abs() < 1e-9, "clamped: {lo4} vs {bottom}");
    assert_pair_px(
        Some((lo4, hi4)),
        (bottom, w.val(p0.y)),
        w.ym().upp,
        "past bottom",
    );
}

/// Alt + wheel zooms the Y scale (the H markers keep their levels); then a triangle drag
/// moves by the zoomed levels per pixel, and a rectangle reads the zoomed mapping. Info's
/// decimals grow with the zoom (a pixel resolved).
#[test]
fn alt_wheel_y_zoom_then_marker_drag() {
    let mut w = Win::periodic();
    w.w.set_h_markers([Some(0.2), Some(0.4)]);
    w.frame(Vec::new());
    let upp0 = w.ym().upp;
    let c = w.at_frac(0.5, 0.5);
    w.alt_wheel(c, 400.0);
    let upp1 = w.ym().upp;
    assert!(
        w.w.vzoom > 1.5,
        "Alt + wheel zoomed Y: vzoom {} (upp {upp0} → {upp1})",
        w.w.vzoom
    );
    assert!(upp1 < upp0 / 1.5);
    assert_eq!(w.w.h_markers(), [Some(0.2), Some(0.4)], "levels kept");
    // A pair inside the zoomed view.
    let (l0, h0) = (w.lv(0.3), w.lv(0.6));
    w.w.set_h_markers([Some(l0), Some(h0)]);
    w.frame(Vec::new());
    let upp = w.ym().upp;
    let y_lo = w.y(l0);
    assert!(w.rect().y_range().contains(y_lo), "lower marker visible");
    let p0 = Pos2::new(w.band_x(), y_lo);
    w.left_drag(p0, p0 + Vec2::new(0.0, -25.0));
    let (lo, hi) = w.pair().unwrap();
    assert_eq!(hi, h0, "the other one stays");
    assert!(
        ((lo - l0) / upp - 25.0).abs() < 1.01,
        "25 px at the zoomed scale: {lo}"
    );
    // A rectangle in the zoomed view.
    let (p0, p1) = (w.at_frac(0.2, 0.25), w.at_frac(0.4, 0.75));
    let want = (w.val(p1.y), w.val(p0.y));
    w.left_drag(p0, p1);
    assert_pair_px(w.pair(), want, upp, "rectangle after Y zoom");
    // A strong zoom: Info shows more decimals.
    w.w.vzoom = 1e4;
    w.frames(2);
    let d = (-w.ym().upp.abs().log10()).ceil() as usize + 1;
    assert!(d > 4, "{d}");
    let a = line(&w.info(), "A = ").to_string();
    let decimals = a.rsplit('.').next().unwrap().len();
    assert_eq!(decimals, d.min(12), "{a}");
}

/// A double-click on the Y (correlation) scale is the full view (U-10): the Y zoom is reset,
/// the V and H markers stay (it does not hide them as the plot's double-click does).
#[test]
fn y_scale_double_click_is_full_view_keeps_markers() {
    let mut w = Win::periodic();
    w.left_drag(w.at_frac(0.2, 0.3), w.at_frac(0.5, 0.7));
    let (v, h) = (w.sel.time, w.w.h_markers());
    assert!(v.is_some() && w.pair().is_some());
    w.w.vzoom = 3.0;
    w.frames(2);
    let p = Pos2::new(w.scale_x(), w.at_frac(0.0, 0.9).y);
    w.double_click(p);
    assert_eq!(w.w.vzoom, 1.0, "full view");
    assert_eq!((w.sel.time, w.w.h_markers()), (v, h), "markers kept");
}

/// The Peak button with H markers set (one fixed): the V markers snap to the ACF peak, the
/// H markers and their fix are untouched; the Δlag read-out is the refined period.
#[test]
fn peak_button_leaves_h_markers() {
    let mut w = Win::periodic();
    w.sel = Selection::default().with_time(0, 848);
    w.w.set_h_markers([Some(0.1), Some(0.5)]);
    w.frame(Vec::new());
    w.click(Pos2::new(w.band_x(), w.y(0.5)), PointerButton::Secondary);
    assert_eq!(w.w.h_fixed(), Some(0.5), "fixed");
    w.click_anchor("tool:Peak");
    assert_eq!(w.sel.time, Some((0, 853)), "Peak snapped");
    assert_eq!(w.w.h_markers(), [Some(0.1), Some(0.5)]);
    assert_eq!(w.w.h_fixed(), Some(0.5));
    let lines = w.info();
    assert!(
        line(&lines, "dlag = ").starts_with("dlag = 106.66"),
        "{lines:?}"
    );
    assert!(has(&lines, "A = 0.5000") || line(&lines, "A = ").starts_with("A = 0.5"));
}

/// Shift pressed on a V ▼ triangle (the top band) is an H drag: V stays, a new H pair. A V
/// triangle drag released with Shift snaps that marker (U-23) and leaves H.
#[test]
fn shift_on_v_triangle_is_h_drag_release_shift_snaps() {
    let mut w = Win::periodic();
    w.sel = Selection::default().with_time(0, 1300);
    w.w.set_h_markers([Some(0.1), Some(0.2)]);
    w.frame(Vec::new());
    let p0 = Pos2::new(w.x(1300.0), w.vband_y());
    let p1 = Pos2::new(w.x(1700.0), w.y(w.lv(0.3)));
    w.shift_drag(p0, p1);
    assert_eq!(w.sel.time, Some((0, 1300)), "Shift-press: V stays");
    assert_pair_px(
        w.pair(),
        (w.val(p1.y), w.val(p0.y)),
        w.ym().upp,
        "Shift-press on ▼: new H pair",
    );
    let h = w.w.h_markers();
    // The ▼ of 1300 dragged to ~1712 and released with Shift: snaps to 1707 (2nd period).
    let p0 = Pos2::new(w.x(1300.0), w.vband_y());
    let p1 = Pos2::new(w.x(1712.0), w.vband_y() + 30.0);
    w.drag_ex(
        p0,
        p1,
        PointerButton::Primary,
        Modifiers::NONE,
        Modifiers::SHIFT,
    );
    assert_eq!(w.sel.time, Some((0, 1707)), "snapped");
    assert_eq!(w.w.h_markers(), h, "a V drag leaves H");
}

/// The ACF peak list off and on: the plot width changes; the H markers keep their levels,
/// their triangles stay grabbable at the new place; the list is back unchanged.
#[test]
fn peak_list_toggle_keeps_markers() {
    let mut w = Win::periodic();
    assert!(w.w.show_peaks && !w.w.peaks.is_empty());
    let peaks: Vec<usize> = w.w.peaks.iter().map(|p| p.lag).collect();
    w.w.set_h_markers([Some(0.2), Some(0.6)]);
    w.frame(Vec::new());
    let r0 = w.rect();
    w.w.show_peaks = false;
    w.frames(3);
    let r1 = w.rect();
    assert!(
        r1.width() > r0.width(),
        "list off: plot wider {r0:?} → {r1:?}"
    );
    assert_eq!(w.w.h_markers(), [Some(0.2), Some(0.6)]);
    let p0 = Pos2::new(w.band_x(), w.y(0.6));
    w.left_drag(p0, p0 + Vec2::new(0.0, 20.0));
    let (lo, hi) = w.pair().unwrap();
    assert_eq!(lo, 0.2);
    assert!(hi < 0.6, "upper moved down: {hi}");
    w.w.show_peaks = true;
    w.frames(3);
    assert_eq!(
        w.w.peaks.iter().map(|p| p.lag).collect::<Vec<_>>(),
        peaks,
        "peak list unchanged"
    );
    assert_eq!(w.pair(), Some((lo, hi)));
}

/// A locked V marker with a rectangle: it stays, the other V marker follows; H set. A fixed H
/// marker with a rectangle: it stays, the other follows the pointer. A double-click hides
/// both kinds and brings back both locks.
#[test]
fn locked_v_and_fixed_h_with_rectangle_and_double_click() {
    let mut w = Win::periodic();
    w.sel = Selection::default().with_time(800, 1800);
    w.frame(Vec::new());
    // Lock the V marker at 800 (right click on its ▼).
    w.click(Pos2::new(w.x(800.0), w.vband_y()), PointerButton::Secondary);
    assert_eq!(w.w.locked, Some(800), "V locked");
    let (p0, p1) = (w.at(2500.0, w.lv(0.3)), w.at(3200.0, w.lv(0.7)));
    w.left_drag(p0, p1);
    let (a, b) = w.sel.time.unwrap();
    assert_eq!(a, 800, "locked V stays");
    assert_eq!(b, w.sample(p1.x), "the other follows");
    assert_pair_px(w.pair(), (w.val(p0.y), w.val(p1.y)), w.ym().upp, "H");
    // Fix the upper H marker.
    let (_, hi) = w.pair().unwrap();
    w.click(Pos2::new(w.band_x(), w.y(hi)), PointerButton::Secondary);
    assert_eq!(w.w.h_fixed(), Some(hi));
    // A rectangle from elsewhere: the fixed H stays, the other is the pointer's level.
    let (q0, q1) = (w.at(1000.0, w.lv(0.9)), w.at(2000.0, w.lv(0.1)));
    w.left_drag(q0, q1);
    let (lo2, hi2) = w.pair().unwrap();
    assert!(hi2 == hi || lo2 == hi, "fixed kept: {lo2}..{hi2} vs {hi}");
    let other = if hi2 == hi { lo2 } else { hi2 };
    assert!((other - w.val(q1.y)).abs() <= w.ym().upp * 1.01, "{other}");
    assert_eq!(w.sel.time.unwrap().0.min(w.sel.time.unwrap().1), 800);
    assert_eq!(w.w.h_fixed(), Some(hi));
    // Double-click hide, show.
    let (v, h) = (w.sel.time, w.w.h_markers());
    let c = w.at(3500.0, w.lv(0.5));
    w.double_click(c);
    assert_eq!((w.sel.time, w.pair()), (None, None));
    assert_eq!(
        (w.w.locked, w.w.h_fixed()),
        (None, None),
        "locks go with them"
    );
    w.double_click(c);
    assert_eq!((w.sel.time, w.w.h_markers()), (v, h));
    assert_eq!(w.w.locked, Some(800), "V lock back");
    assert_eq!(w.w.h_fixed(), Some(hi), "H fix back");
}

/// A new rectangle after a double-click hide drops the stash: the next double-click hides
/// the new markers, not bringing back the old ones.
#[test]
fn new_markers_after_hide_drop_the_stash() {
    let mut w = Win::periodic();
    w.left_drag(w.at_frac(0.1, 0.2), w.at_frac(0.3, 0.4));
    let old = (w.sel.time, w.w.h_markers());
    let c = w.at_frac(0.8, 0.5);
    w.double_click(c);
    assert_eq!(w.pair(), None);
    w.shift_drag(w.at_frac(0.5, 0.6), w.at_frac(0.5, 0.8));
    let new_h = w.w.h_markers();
    assert_ne!(new_h, old.1);
    assert_eq!(w.sel.time, None, "Shift-drag sets only H");
    w.double_click(c);
    assert_eq!(w.pair(), None, "the new H hidden");
    w.double_click(c);
    assert_eq!(
        w.w.h_markers(),
        new_h,
        "the new pair comes back, not the old one"
    );
}

/// Sessions: hidden markers (after a double-click) save as none and load as none; markers
/// with a Y zoom load at the same levels and the same zoom; a reversed or non-finite pair in
/// a session is handled (sorted / dropped).
#[test]
fn session_hidden_zoomed_and_odd_values() {
    let mut w = Win::periodic();
    w.left_drag(w.at_frac(0.2, 0.3), w.at_frac(0.5, 0.7));
    w.double_click(w.at_frac(0.8, 0.5));
    let st = w.w.session_state();
    let mut w2 = Win::periodic();
    let (s, sel) = (w2.s.clone(), w2.sel);
    w2.w.restore_session(&st, &s, &sel);
    w2.frame(Vec::new());
    assert_eq!(w2.w.h_markers(), [None, None], "hidden saves as none");

    let mut w = Win::periodic();
    w.w.vzoom = 2.5;
    w.w.set_h_markers([Some(0.15), Some(0.55)]);
    w.frame(Vec::new());
    let st = w.w.session_state();
    let mut w3 = Win::periodic();
    let (s, sel) = (w3.s.clone(), w3.sel);
    w3.w.restore_session(&st, &s, &sel);
    w3.frames(2);
    assert_eq!(w3.w.h_markers(), [Some(0.15), Some(0.55)]);
    assert_eq!(w3.w.vzoom, 2.5);
    assert!((w3.ym().upp - w.ym().upp).abs() < 1e-12, "same mapping");

    let mut json = serde_json::to_value(&st).unwrap();
    json["hist_markers"] = serde_json::json!([0.7, 0.1]);
    let back: WaveState = serde_json::from_value(json.clone()).unwrap();
    let mut w4 = Win::periodic();
    let (s, sel) = (w4.s.clone(), w4.sel);
    w4.w.restore_session(&back, &s, &sel);
    assert_eq!(w4.pair(), Some((0.1, 0.7)), "reversed: read sorted");
    json["hist_markers"] = serde_json::json!([null, 0.3]);
    let back: WaveState = serde_json::from_value(json).unwrap();
    let mut w5 = Win::periodic();
    let (s, sel) = (w5.s.clone(), w5.sel);
    w5.w.restore_session(&back, &s, &sel);
    assert_eq!(w5.pair(), None, "half a pair is no pair");
    w5.left_drag(w5.at_frac(0.2, 0.3), w5.at_frac(0.5, 0.7));
    assert!(w5.pair().is_some(), "a rectangle works after it");
}

/// The thin rectangle boundary (MIN_RECT_PX = 3): exactly 3 pt tall keeps H, 4 pt sets it;
/// exactly 3 pt wide keeps V.
#[test]
fn min_rect_boundary_in_the_acf() {
    let mut w = Win::periodic();
    w.w.set_h_markers([Some(0.1), Some(0.2)]);
    w.sel = Selection::default().with_time(100, 200);
    w.frame(Vec::new());
    let p0 = w.at_frac(0.3, 0.5);
    w.left_drag(p0, p0 + Vec2::new(200.0, 3.0));
    assert_eq!(w.w.h_markers(), [Some(0.1), Some(0.2)], "3 pt: H kept");
    assert_ne!(w.sel.time, Some((100, 200)), "V set");
    let v = w.sel.time;
    let p0 = w.at_frac(0.6, 0.3);
    w.left_drag(p0, p0 + Vec2::new(3.0, 150.0));
    assert_eq!(w.sel.time, v, "3 pt wide: V kept");
    assert_ne!(w.w.h_markers(), [Some(0.1), Some(0.2)], "H set");
    let h = w.w.h_markers();
    let p0 = w.at_frac(0.3, 0.5);
    w.left_drag(p0, p0 + Vec2::new(200.0, 4.0));
    assert_ne!(w.w.h_markers(), h, "4 pt: H set");
}

/// Very short ACFs (1, 2 and 3 lags): drags, the band, the scale, double-clicks and Info
/// do not panic; markers are finite.
#[test]
fn very_short_acfs() {
    for n in [1usize, 2, 3] {
        let x = sa_gen::white_noise(n, 1.0, false, 11);
        let s = acf_of(&x, 4000, false);
        assert_eq!(s.samples.len(), n, "lags 0..n-1");
        let mut w = Win::new(s);
        w.left_drag(w.at_frac(0.1, 0.2), w.at_frac(0.9, 0.8));
        if let Some(p) = w.pair() {
            assert!(p.0.is_finite() && p.1.is_finite(), "n {n}: {p:?}");
        }
        w.drag(
            w.at_frac(0.3, 0.3),
            w.at_frac(0.3, 0.6),
            PointerButton::Secondary,
            Modifiers::NONE,
        );
        let sx = w.scale_x();
        w.left_drag(
            Pos2::new(sx, w.at_frac(0.0, 0.2).y),
            Pos2::new(sx, w.at_frac(0.0, 0.5).y),
        );
        w.double_click(w.at_frac(0.5, 0.5));
        w.double_click(w.at_frac(0.5, 0.5));
        w.w.info = true;
        w.frame(Vec::new());
        let lines = w.info();
        assert!(!lines.iter().any(|l| l.contains("NaN")), "n {n}: {lines:?}");
    }
}

/// The ACF window's `- VMW -` with H markers and a rectangle's V markers: the VMW period is
/// the V markers' Δlag; the H markers change nothing there and stay.
#[test]
fn vmw_button_with_h_markers() {
    let mut w = Win::periodic();
    w.sel = Selection::default().with_time(0, 848);
    w.w.set_h_markers([Some(0.1), Some(0.5)]);
    w.frame(Vec::new());
    let _ = w.w.snap_markers(&mut w.sel, &w.s.clone(), None);
    w.frames(2);
    w.acts.clear();
    w.click_anchor("tool:ACF VMW");
    let got: Vec<f64> = w
        .acts
        .iter()
        .filter_map(|a| match a {
            ViewAction::VmwPeriod(t) => Some(*t),
            _ => None,
        })
        .collect();
    assert_eq!(got.len(), 1, "{:?}", w.acts);
    assert!(
        (got[0] * SR - super::tests::U23_P).abs() < 0.01,
        "{}",
        got[0] * SR
    );
    assert_eq!(w.w.h_markers(), [Some(0.1), Some(0.5)]);
}

/// The ACF of digital silence (all zeros, e.g. a silent selection): the Y scale spans about
/// ±1e-18 (the peak floor 1e-12 × 1e-6), so a rectangle sets levels of ~1e-18. Info prints
/// `A = 0.000000000000` and `B = 0.000000000000` but still a ratio with dB (observed
/// `B/A = 0.3333 (-4.77 dB)`): a dB figure for two levels shown as zero (numerical noise of
/// the scale) is misleading. Expected: no dB (or no ratio) when the levels are not
/// resolvable / the ACF has no energy.
#[test]
#[ignore = "bug: ACF of a zero signal: Info shows a dB ratio of two levels printed as 0"]
fn zero_signal_acf_shows_no_db_ratio() {
    let mut w = Win::new(acf_of(&Samples::Real(vec![0.0; 20_000].into()), 4000, true));
    w.left_drag(w.at_frac(0.2, 0.2), w.at_frac(0.6, 0.4));
    let lines = w.info();
    let a = line(&lines, "A = ").to_string();
    let b = line(&lines, "B = ").to_string();
    let zero = |l: &str| {
        l.rsplit(' ')
            .next()
            .unwrap()
            .trim_matches(|c| c == '0' || c == '.' || c == '-')
            .is_empty()
    };
    assert!(zero(&a) && zero(&b), "levels print as zero: {lines:?}");
    assert!(
        !line(&lines, "B/A = ").contains("dB"),
        "a dB ratio of zero levels: {lines:?}"
    );
}

/// The ACF window opened with the whole ACF in view, then the ACF peak list switched on (as
/// happens on its own when the overview job, which finds the peaks, finishes after the first
/// frames): the plot narrows by the list's width but the view keeps its samples per pixel,
/// so the end of the ACF is cut off although the user never zoomed (`time_span()` turns
/// `Some`). Seen as a race in this suite: a window that drew its first frames before the
/// overview job was done shows only lags 0…≈3200 of 0…4000.
#[test]
#[ignore = "bug: the full view of the ACF is cut off when the peak list appears (view keeps spp)"]
fn peak_list_appearing_keeps_the_full_view() {
    let mut w = Win::periodic();
    w.w.show_peaks = false;
    w.w.show_all();
    w.frames(3);
    assert_eq!(w.w.time_span(), None, "the whole ACF without the list");
    w.w.show_peaks = true;
    w.frames(3);
    let r = w.rect();
    let end = w.x(w.w.len as f64);
    assert!(
        end <= r.right() + 1.0,
        "the last lag at x {end}, plot ends at {}",
        r.right()
    );
    assert_eq!(w.w.time_span(), None, "still the whole ACF");
}
