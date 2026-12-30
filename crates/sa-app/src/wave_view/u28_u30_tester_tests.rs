//! U-28 / U-29 tester suite at the window level (the app-level workflows, U-30, are in
//! `app/u28_u30_tester_tests.rs`).
//!
//! * U-28: the LPF list as drawn (SA's `Fr` items below Fd/2, plus `(Br)`), picking an item;
//!   the VMW step list as drawn and picking an item; the Info overlay as drawn — a plain WF
//!   shows no H values, a Hz scale shows `Fu Fc Fl dF` with hand-computed values; the VMW Info
//!   check box kept by a session.
//! * U-29: CCF zoom limits through the buttons and Alt + wheel (1…10⁴, back to exactly ±1),
//!   the read-out decimals for each zoom against the hand-computed pixel size, the I/Q range
//!   0…1, a double-click on a label after an off-centre wheel zoom, and the back icon (clear,
//!   then the buttons act on the signal again, then back).

use super::*;
use egui::{Event, Modifiers, RawInput};

const SR: f64 = 8000.0;

/// Every text drawn in a frame with its rectangle.
fn texts_of(shapes: &[egui::epaint::ClippedShape]) -> Vec<(String, Rect)> {
    fn walk(s: &egui::Shape, out: &mut Vec<(String, Rect)>) {
        match s {
            egui::Shape::Text(t) => {
                out.push((t.galley.text().to_string(), t.visual_bounding_rect()))
            }
            egui::Shape::Vec(v) => v.iter().for_each(|s| walk(s, out)),
            _ => {}
        }
    }
    let mut out = Vec::new();
    for c in shapes {
        walk(&c.shape, &mut out);
    }
    out
}

/// A WF window in a headless context that keeps the texts of the last frame.
struct Win {
    w: WaveView,
    s: Signal,
    sel: Selection,
    ctx: egui::Context,
    time: f64,
    texts: Vec<(String, Rect)>,
}

impl Win {
    fn with(s: Signal, mode: WaveMode) -> Win {
        let w = WaveView::new(1, &s, mode);
        let ctx = egui::Context::default();
        crate::tour::set_active(&ctx, true);
        let mut win = Win {
            w,
            s,
            sel: Selection::default(),
            ctx,
            time: 0.0,
            texts: Vec::new(),
        };
        win.settle();
        win
    }

    /// A 2 s real tone.
    fn tone(sr: f64) -> Win {
        let n = (2.0 * sr) as usize;
        let x: Vec<f32> = (0..n)
            .map(|k| 0.7 * (k as f32 * 0.05).sin() + 0.1 * (k as f32 * 0.31).cos())
            .collect();
        Win::with(Signal::new(x.into(), sr, "t"), WaveMode::Signal)
    }

    /// The tone with a weak (±0.2) real CCF overlay.
    fn with_ccf() -> Win {
        let mut w = Win::tone(SR);
        let vals: Vec<f32> = (0..16_000).map(|k| 0.2 * (k as f32 * 0.01).sin()).collect();
        let pyr = Pyramid::build(vals.len(), |i| vals[i]);
        w.w.set_ccf(Some(CcfOverlay {
            values: vals.into(),
            pyr: Arc::new(pyr),
            frag: (4000, 4400),
        }));
        w.sel = Selection::default().with_time(4000, 4400);
        w.frames(4);
        w
    }

    fn frame(&mut self, events: Vec<Event>) {
        self.time += 0.05;
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1600.0, 1000.0))),
            time: Some(self.time),
            events,
            ..Default::default()
        };
        let (w, sel, s) = (&mut self.w, &mut self.sel, &self.s);
        let out = self.ctx.run_ui(input, |ui| {
            let _ = w.ui(ui, sel, s);
        });
        self.texts = texts_of(&out.shapes);
        out.drop_without_applying_deltas();
    }

    fn frames(&mut self, n: usize) {
        for _ in 0..n {
            self.frame(Vec::new());
        }
    }

    fn settle(&mut self) {
        let t0 = std::time::Instant::now();
        loop {
            self.frame(Vec::new());
            if self.w.is_settled() {
                break;
            }
            assert!(t0.elapsed().as_secs() < 30, "background jobs");
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        self.frames(4);
    }

    fn click(&mut self, p: Pos2) {
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(p)]);
        for pressed in [true, false] {
            self.frame(vec![Event::PointerButton {
                pos: p,
                button: PointerButton::Primary,
                pressed,
                modifiers: Modifiers::NONE,
            }]);
        }
        self.frames(2);
    }

    fn click_anchor(&mut self, name: &str) {
        let r = crate::tour::find_anchor(&self.ctx, name, None).expect(name);
        self.click(r.center());
    }

    fn double_click(&mut self, p: Pos2) {
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(p)]);
        for pressed in [true, false, true, false] {
            self.frame(vec![Event::PointerButton {
                pos: p,
                button: PointerButton::Primary,
                pressed,
                modifiers: Modifiers::NONE,
            }]);
        }
        self.frames(2);
    }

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
        self.frames(30);
        self.frame(vec![Event::ModifiersChanged(Modifiers::NONE)]);
        self.frame(Vec::new());
    }

    /// Rectangles of the texts that are exactly `t`.
    fn find(&self, t: &str) -> Vec<Rect> {
        self.texts
            .iter()
            .filter(|(s, _)| s == t)
            .map(|(_, r)| *r)
            .collect()
    }

    /// All drawn text, one item per line.
    fn all_text(&self) -> String {
        self.texts
            .iter()
            .map(|(s, _)| s.as_str())
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// The number after `key` in the drawn text (spaces and a unit dropped).
    fn value_after(&self, key: &str) -> Option<f64> {
        let all = self.all_text();
        let rest = all.split(key).nth(1)?;
        let line = rest.lines().next()?;
        let num: String = line
            .chars()
            .take_while(|c| c.is_ascii_digit() || matches!(c, '.' | '-' | ' '))
            .filter(|c| *c != ' ')
            .collect();
        num.parse().ok()
    }

    /// The CCF value of the read-out and its decimals, with the pointer at `p`.
    fn ccf_readout_at(&mut self, p: Pos2) -> (f64, usize) {
        self.frame(vec![Event::PointerMoved(p)]);
        self.frame(Vec::new());
        let s = self
            .w
            .readout
            .rsplit("CCF ")
            .next()
            .unwrap()
            .trim()
            .to_string();
        let d = s.split('.').nth(1).map_or(0, str::len);
        (
            s.parse()
                .unwrap_or_else(|_| panic!("read-out {:?}", self.w.readout)),
            d,
        )
    }
}

/// `Fr n` items of the open LPF list (its ▼ is the one right of the `LPF` caption).
fn lpf_items(w: &mut Win) -> Vec<String> {
    let cap = crate::tour::find_anchor(&w.ctx, "tool:LPF", None).expect("LPF caption");
    let arrow = w
        .find("▼")
        .into_iter()
        .filter(|r| r.left() > cap.right() && (r.center().y - cap.center().y).abs() < 10.0)
        .min_by(|a, b| a.left().total_cmp(&b.left()))
        .expect("the LPF list's ▼");
    w.click(arrow.center());
    w.texts
        .iter()
        .filter(|(s, _)| s.starts_with("Fr ") || s.ends_with("(Br)"))
        .map(|(s, _)| s.clone())
        .collect()
}

/// U-28 (c): the LPF list as drawn is SA's `Fr` list, cut at Fd/2, after the `(Br)` item;
/// picking an item sets the cut-off.
#[test]
fn lpf_list_as_drawn_is_sa_list_below_fd_half() {
    for (sr, want) in [
        (
            8000.0,
            vec![5, 10, 20, 35, 50, 75, 100, 200, 300, 600, 800, 1200, 2400],
        ),
        (1000.0, vec![5, 10, 20, 35, 50, 75, 100, 200, 300]),
        (
            48_000.0,
            vec![
                5, 10, 20, 35, 50, 75, 100, 200, 300, 600, 800, 1200, 2400, 4800, 9600,
            ],
        ),
        // Fd/2 = 4800 exactly: Fr 4800 is not below it.
        (
            9600.0,
            vec![5, 10, 20, 35, 50, 75, 100, 200, 300, 600, 800, 1200, 2400],
        ),
    ] {
        let mut w = Win::tone(sr);
        let items = lpf_items(&mut w);
        let fr: Vec<String> = items
            .iter()
            .filter(|s| s.starts_with("Fr "))
            .cloned()
            .collect();
        let want_s: Vec<String> = want.iter().map(|f| format!("Fr {f}")).collect();
        assert_eq!(fr, want_s, "SR {sr}");
        assert!(
            items.first().is_some_and(|s| s.ends_with("(Br)")),
            "SR {sr}: (Br) first: {items:?}"
        );
    }
    // Picking `Fr 35` sets the cut-off to 35 Hz.
    let mut w = Win::tone(SR);
    lpf_items(&mut w);
    let r = *w.find("Fr 35").first().expect("Fr 35 drawn");
    w.click(r.center());
    assert_eq!(w.w.lpf_cutoff(), 35.0);
    assert_eq!(w.w.filter_op().params.cutoff_hz, Some(35.0));
}

/// U-28 (d): the VMW step list as drawn is SA's; an item sets the step.
#[test]
fn vmw_step_list_as_drawn() {
    let mut w = Win::tone(SR);
    w.sel = Selection::default().with_time(0, 800);
    let (s, sel) = (w.s.clone(), w.sel);
    w.w.open_vmw(&s, &sel);
    w.settle();
    let cur = *w.find("S 1").first().expect("the step combo shows S 1");
    w.click(cur.center());
    let drawn = |w: &Win| -> Vec<String> {
        w.texts
            .iter()
            .filter(|(s, _)| s.starts_with("S ") && s[2..].parse::<u32>().is_ok())
            .map(|(s, _)| s.clone())
            .skip(1) // the closed combo's own `S 1`
            .collect()
    };
    let first = drawn(&w);
    // The popup may need a scroll for its last items: scroll it down and merge.
    let at = w.find("S 300").first().copied().expect("S 300 drawn");
    w.frame(vec![Event::PointerMoved(at.center())]);
    w.frame(vec![Event::MouseWheel {
        unit: egui::MouseWheelUnit::Point,
        delta: Vec2::new(0.0, -400.0),
        phase: egui::TouchPhase::Move,
        source: egui::MouseWheelSource::Unknown,
        modifiers: Modifiers::NONE,
    }]);
    w.frames(10);
    let mut items = first.clone();
    for s in drawn(&w) {
        if !items.contains(&s) {
            items.push(s);
        }
    }
    let list: Vec<&str> = items.iter().map(String::as_str).collect();
    assert_eq!(
        list,
        [
            "S 1", "S 10", "S 20", "S 40", "S 80", "S 150", "S 300", "S 500", "S 800", "S 1000"
        ],
        "first view {first:?}, after a scroll {items:?}"
    );
    let r = *w.find("S 1000").first().expect("S 1000 after the scroll");
    w.click(r.center());
    assert_eq!(w.w.vmw_panel().unwrap().step(), 1000);
}

/// U-28 (b): the VMW Info check box's state is the window's flag and a session keeps it with
/// the VMW mode; the overlay shows `dT`, `S = 1/dT`, `TSs = 1/TS` (V markers 0…800 at 8 kHz:
/// dT = 100 ms, S = 10 Hz).
#[test]
fn vmw_info_on_is_kept_by_a_session() {
    let mut w = Win::tone(SR);
    w.sel = Selection::default().with_time(0, 800);
    let (s, sel) = (w.s.clone(), w.sel);
    w.w.open_vmw(&s, &sel);
    w.settle();
    w.w.info = false;
    w.frame(Vec::new());
    w.click_anchor("vmw:Info");
    assert!(w.w.info && w.w.in_vmw());
    w.frames(3);
    let s_val = w.value_after("S = ").expect("S in the VMW Info");
    assert!((s_val - 10.0).abs() < 1e-6, "S = {s_val}");
    let tss = w.value_after("TSs = ").expect("TSs");
    let ts = w.w.vmw_panel().unwrap().period();
    assert!(
        (tss - 1.0 / ts).abs() < 1e-3 * (1.0 / ts),
        "TSs {tss} vs 1/TS {}",
        1.0 / ts
    );
    let back: WaveState =
        serde_json::from_value(serde_json::to_value(w.w.session_state()).unwrap()).unwrap();
    let mut w2 = Win::tone(SR);
    let (s2, sel2) = (w2.s.clone(), w.sel);
    w2.w.info = false;
    w2.w.restore_session(&back, &s2, &sel2);
    assert!(w2.w.info, "Info kept");
    assert!(w2.w.in_vmw(), "VMW mode kept");
}

/// U-28 (a): the drawn Info of a plain WF with both H markers set shows `t1 t2 dT S Br` and no
/// H value; on a Hz scale the same markers give `Fu Fc Fl dF` = 1700 / 1500 / 1300 / 400.
#[test]
fn drawn_info_plain_wf_vs_hz_scale() {
    let mut w = Win::tone(SR);
    w.w.info = true;
    w.w.set_h_markers([Some(0.1), Some(0.5)]);
    w.sel = Selection::default().with_time(0, 4000);
    w.frames(3);
    let all = w.all_text();
    assert!(all.contains("t1 = ") && all.contains("Br = "), "{all}");
    for k in ["Fu = ", "Fc = ", "Fl = ", "dF = ", "Hz/pix", "A = ", "B/A"] {
        assert!(!all.contains(k), "plain WF shows {k:?}: {all}");
    }
    let dt_s = w.value_after("S = ").expect("S");
    assert!((dt_s - 2.0).abs() < 1e-9, "S = 1/0.5 s: {dt_s}");

    // A phase-detector-like signal in Hz on the Hz scale.
    let x: Vec<f32> = (0..16_000)
        .map(|k| if (k / 160) % 2 == 0 { 1300.0 } else { 1700.0 })
        .collect();
    let mut h = Win::with(Signal::new(x.into(), SR, "pd"), WaveMode::Signal);
    h.w.hz_scale = true;
    h.w.info = true;
    h.w.set_h_markers([Some(1300.0), Some(1700.0)]);
    h.frames(3);
    for (k, v) in [
        ("Fu = ", 1700.0),
        ("Fc = ", 1500.0),
        ("Fl = ", 1300.0),
        ("dF = ", 400.0),
    ] {
        let got = h
            .value_after(k)
            .unwrap_or_else(|| panic!("{k} missing: {}", h.all_text()));
        assert!((got - v).abs() < 1e-6, "{k}{got}, want {v}");
    }
}

/// U-29: the buttons zoom the CCF up to 10⁴ (14 presses: 2¹⁴ > 10⁴) and back to exactly ±1;
/// the signal's vzoom never moves.
#[test]
fn ccf_zoom_limits_through_the_buttons() {
    let mut w = Win::with_ccf();
    let vz = w.w.vzoom;
    for k in 1..=16 {
        w.click_anchor("tool:▲▼");
        let want = 2f64.powi(k).min(1e4);
        assert_eq!(w.w.ccf_zoom, want, "press {k}");
    }
    let (lo, hi) = w.w.ccf_range();
    assert!(((hi - lo) - 2.2e-4).abs() < 1e-12, "{lo} {hi}");
    assert!((0.5 * (lo + hi)).abs() < 1e-12, "centred");
    assert_eq!(w.w.vzoom, vz);
    for _ in 0..16 {
        w.click_anchor("tool:▼▲");
    }
    assert_eq!(w.w.ccf_zoom, 1.0);
    assert_eq!(w.w.ccf_range(), (-1.1, 1.1));
    assert!(w.w.ccf_centre.is_nan(), "centre reset");
    assert_eq!(w.w.vzoom, vz);
}

/// U-29: Alt + wheel: in to the cap (10⁴) keeping the value under the pointer, out to
/// exactly ±1 again; the signal's vzoom never moves.
#[test]
fn ccf_zoom_limits_through_alt_wheel() {
    let mut w = Win::with_ccf();
    let vz = w.w.vzoom;
    let r = w.w.last_canvas;
    let p = Pos2::new(r.center().x, ccf_y(r, w.w.ccf_range(), 0.15));
    for _ in 0..40 {
        w.alt_wheel(p, 400.0);
        if w.w.ccf_zoom >= 1e4 {
            break;
        }
    }
    assert_eq!(w.w.ccf_zoom, 1e4, "capped");
    let y = ccf_y(w.w.last_canvas, w.w.ccf_range(), 0.15);
    assert!(
        (y - p.y).abs() < 2.0,
        "0.15 stays under the pointer: {y} vs {}",
        p.y
    );
    assert_eq!(w.w.vzoom, vz);
    for _ in 0..60 {
        w.alt_wheel(p, -400.0);
        if w.w.ccf_zoom == 1.0 {
            break;
        }
    }
    assert_eq!(w.w.ccf_zoom, 1.0);
    assert_eq!(w.w.ccf_range(), (-1.1, 1.1));
    assert_eq!(w.w.vzoom, vz);
}

/// U-29: the read-out's CCF decimals at each zoom are the hand-computed ones: one pixel of
/// the CCF scale `upp = 2.2 / zoom / height`, decimals `ceil(−log10 upp) + 1`, at least 4.
/// The value at the centre of the plot is the CCF scale's centre (0) at every zoom.
#[test]
fn ccf_readout_decimals_per_zoom() {
    let mut w = Win::with_ccf();
    let mut last = 0;
    for (k, z) in [1.0, 10.0, 100.0, 1000.0, 1e4].into_iter().enumerate() {
        w.w.reset_ccf_zoom();
        if z > 1.0 {
            w.w.ccf_zoom_by(z, None);
        }
        w.frames(2);
        let r = w.w.last_canvas;
        let upp = 2.2 / z / f64::from(r.height());
        let want = ((-upp.log10()).ceil() + 1.0).max(4.0) as usize;
        let (c, d) = w.ccf_readout_at(Pos2::new(r.center().x + 3.0 * k as f32, r.center().y));
        assert_eq!(d, want, "zoom {z}: decimals (upp {upp})");
        assert!(d >= last, "decimals grow with the zoom");
        last = d;
        assert!(
            c.abs() <= 1.5 * upp,
            "zoom {z}: centre value {c} (upp {upp})"
        );
    }
}

/// U-29: an I/Q CCF (|c|, 0…1) zooms about its own range and a double-click on its labels
/// returns it to 0…1 (−0.05…1.1).
#[test]
fn iq_ccf_range_and_reset() {
    let x: Vec<sa_core::Complex32> = (0..16_000)
        .map(|k| sa_core::Complex32::from_polar(0.5, k as f32 * 0.07))
        .collect();
    let mut w = Win::with(
        Signal::new(Samples::Complex(x.into()), SR, "iq"),
        WaveMode::Signal,
    );
    let vals: Vec<f32> = (0..16_000)
        .map(|k| 0.5 + 0.4 * (k as f32 * 0.01).sin())
        .collect();
    let pyr = Pyramid::build(vals.len(), |i| vals[i]);
    w.w.set_ccf(Some(CcfOverlay {
        values: vals.into(),
        pyr: Arc::new(pyr),
        frag: (4000, 4400),
    }));
    w.sel = Selection::default().with_time(4000, 4400);
    w.frames(3);
    let near =
        |(lo, hi): (f64, f64), (a, b): (f64, f64)| (lo - a).abs() < 1e-12 && (hi - b).abs() < 1e-12;
    assert!(near(w.w.ccf_range(), (-0.05, 1.1)), "{:?}", w.w.ccf_range());
    w.click_anchor("tool:▲▼");
    let (lo, hi) = w.w.ccf_range();
    assert!(
        (lo - 0.2375).abs() < 1e-12 && (hi - 0.8125).abs() < 1e-12,
        "zoom 2 about 0.525: {lo} {hi}"
    );
    let label = *w.w.last_labels[2].first().expect("CCF labels");
    let v = w.sel.time;
    w.double_click(label.center());
    assert_eq!(w.w.ccf_zoom, 1.0);
    assert!(near(w.w.ccf_range(), (-0.05, 1.1)), "{:?}", w.w.ccf_range());
    assert_eq!(w.sel.time, v, "markers stay");
}

/// U-29: after an off-centre Alt + wheel zoom (the centre moved) a double-click on a CCF label
/// returns to the full range, centre included.
#[test]
fn double_click_on_label_after_off_centre_wheel_zoom() {
    let mut w = Win::with_ccf();
    let r = w.w.last_canvas;
    let p = Pos2::new(r.center().x, ccf_y(r, w.w.ccf_range(), 0.8));
    w.alt_wheel(p, 300.0);
    assert!(w.w.ccf_zoom > 1.0);
    let (lo, hi) = w.w.ccf_range();
    assert!(
        0.5 * (lo + hi) > 0.05,
        "centre moved towards 0.8: {lo} {hi}"
    );
    let label = *w.w.last_labels[2].first().expect("CCF labels");
    w.double_click(label.center());
    assert_eq!(w.w.ccf_zoom, 1.0);
    assert_eq!(w.w.ccf_range(), (-1.1, 1.1));
}

/// U-29: the back icon clears a zoomed CCF; the buttons then act on the signal; a new CCF
/// starts at ±1; the next back press is the back action.
#[test]
fn back_icon_then_buttons_act_on_the_signal() {
    let mut w = Win::with_ccf();
    w.click_anchor("tool:▲▼");
    w.click_anchor("tool:▲▼");
    assert_eq!(w.w.ccf_zoom, 4.0);
    let vz = w.w.vzoom;
    w.click_anchor("icon:Back");
    assert!(w.w.ccf.is_none());
    assert!(!w.w.take_back(), "the first press only clears");
    assert_eq!(w.w.ccf_zoom, 1.0);
    w.click_anchor("tool:▲▼");
    assert_eq!(w.w.vzoom, vz * 2.0, "the signal zooms now");
    assert_eq!(w.w.ccf_zoom, 1.0);
    w.click_anchor("icon:Back");
    assert!(w.w.take_back(), "then back");
    assert!(!w.w.take_back(), "once");
}
