//! VMW rework stage 1 (GitHub issue #14) tester suite, WaveForm window level.
//!
//! * V-9: VMW from WaveForm takes the markers' Δt and starts at the first marker (reversed
//!   order, markers at the end of the record, a zero-length pair, a Δt of ≤ 8 samples);
//!   the ACF's `- VMW -`: enabled at a lag of 9 samples, the strongest peak without markers,
//!   disabled without either;
//! * V-7 / V-8: `WaveForm` (back) and VMW again keep As time with N × the new Δt; a marker
//!   moved in the raster is the WF's marker after going back;
//! * I/Q: VMW shows I, or |z| when the |z| trace is on.

use super::*;
use eframe::egui::{Event, Modifiers, PointerButton, Pos2, RawInput, Rect, Shape, pos2, vec2};
use std::time::{Duration, Instant};

const SR: f64 = 8000.0;

fn keyed(n: usize) -> Signal {
    let x: Vec<f32> = (0..n)
        .map(|k| (k as f32 * 0.05).sin() + if (k / 160) % 2 == 0 { 0.5 } else { 0.0 })
        .collect();
    Signal::new(x.into(), SR, "x")
}

/// A WaveForm window in a headless context; frames return the drawn shapes.
struct Win {
    ctx: egui::Context,
    time: f64,
    w: WaveView,
    s: Signal,
    sel: Selection,
    acts: Vec<ViewAction>,
}

impl Win {
    fn new(s: Signal, sel: Selection) -> Win {
        Win {
            ctx: egui::Context::default(),
            time: 0.0,
            w: WaveView::new(1, &s, WaveMode::Signal),
            s,
            sel,
            acts: Vec::new(),
        }
    }

    fn frame(&mut self, events: Vec<Event>) -> Vec<Shape> {
        self.time += 0.05;
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1600.0, 1000.0))),
            time: Some(self.time),
            events,
            ..Default::default()
        };
        let (w, sel, s, acts) = (&mut self.w, &mut self.sel, &self.s, &mut self.acts);
        let out = self.ctx.run_ui(input, |ui| acts.extend(w.ui(ui, sel, s)));
        let mut v = Vec::new();
        fn flat(s: &Shape, out: &mut Vec<Shape>) {
            match s {
                Shape::Vec(v) => v.iter().for_each(|s| flat(s, out)),
                s => out.push(s.clone()),
            }
        }
        for c in &out.shapes {
            flat(&c.shape, &mut v);
        }
        out.drop_without_applying_deltas();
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

    fn vmw(&mut self) -> &mut crate::vmw_view::VmwPanel {
        self.w.vmw_mut().expect("VMW panel")
    }
}

fn find_text(sh: &[Shape], s: &str) -> Option<Rect> {
    sh.iter().find_map(|x| match x {
        Shape::Text(t) if t.galley.text() == s => Some(Rect::from_min_size(t.pos, t.galley.size())),
        _ => None,
    })
}

/// V-9: TS = the markers' Δt and row 0 at the first marker, whatever the order they were set
/// in; at the end of the record; a zero-length pair or a Δt of 8 samples falls back to the
/// default TS (100 ms) but still starts at the first marker; the raster settles each time.
#[test]
fn v9_ts_and_start_from_the_wf_markers() {
    let s = keyed(16_000); // 2 s
    let len = 16_000;
    for (a, b, ts, start) in [
        (1200, 400, 800.0 / SR, 400.0 / SR),
        (len - 300, len, 300.0 / SR, (len - 300) as f64 / SR),
        (500, 500, 0.1, 500.0 / SR),
        (100, 108, 0.1, 100.0 / SR),
        (100, 109, 9.0 / SR, 100.0 / SR),
    ] {
        let mut win = Win::new(s.clone(), Selection::default().with_time(a, b));
        let sel = win.sel;
        win.w.open_vmw(&s, &sel);
        assert!(win.w.in_vmw());
        win.settle();
        let v = win.vmw();
        assert!(
            (v.period() - ts).abs() < 1e-12,
            "({a}, {b}): TS {} vs {ts}",
            v.period()
        );
        assert!(
            (v.start() - start).abs() < 1e-12,
            "({a}, {b}): start {} vs {start}",
            v.start()
        );
    }
}

/// V-8 / V-7: `WaveForm` (the button in the VMW top row) goes back; new markers in WF and VMW
/// again: As time stays on with N × the new Δt and row 0 at the new first marker. A ▼ moved
/// in the raster is the WF's marker after going back.
#[test]
fn v8_back_to_waveform_and_again() {
    let s = keyed(16_000);
    let mut win = Win::new(s.clone(), Selection::default().with_time(800, 1000));
    let sel = win.sel;
    win.w.open_vmw(&s, &sel);
    win.settle();
    {
        let v = win.vmw();
        v.set_as_time(true, Some(0.025));
        v.set_mult(3);
    }
    win.settle();
    assert!((win.vmw().period() - 0.075).abs() < 1e-12);
    // Move the second ▼ (column 1/3 of a 3 × dT line) by 1/12 of the line = 50 samples.
    let r = win.vmw().raster_rect();
    let col = crate::vmw_view::marker_column(1000.0 / SR, 0.1, 0.075) as f32;
    let a = pos2(r.left() + col * r.width(), r.top() + 4.0);
    win.drag(a, a + vec2(r.width() / 12.0, 0.0));
    assert_eq!(win.sel.time, Some((800, 1050)));
    assert!(
        (win.vmw().period() - 3.0 * 250.0 / SR).abs() < 1e-12,
        "TS = 3 × the new dT on release: {}",
        win.vmw().period()
    );
    // WaveForm button.
    let sh = win.frame(Vec::new());
    let b = find_text(&sh, "WaveForm").expect("WaveForm button");
    win.click(b.center());
    assert!(!win.w.in_vmw(), "back to WaveForm");
    assert_eq!(
        win.w.marker_dt(&win.sel),
        Some(250.0 / SR),
        "the moved marker"
    );
    // New markers in WF, VMW again.
    win.sel = Selection::default().with_time(2000, 2160);
    let sel = win.sel;
    win.w.open_vmw(&s, &sel);
    win.settle();
    let v = win.vmw();
    assert_eq!(v.as_time(), (true, 3), "As time kept");
    assert!(
        (v.period() - 3.0 * 160.0 / SR).abs() < 1e-12,
        "{}",
        v.period()
    );
    assert_eq!(v.start(), 2000.0 / SR);
}

/// I/Q record: VMW shows I by default and |z| when the |z| trace is on; the raster values are
/// those of the component.
#[test]
fn iq_component() {
    let z: Vec<sa_core::Complex32> = (0..16_000)
        .map(|k| {
            let a = if (k / 200) % 2 == 0 { 2.0 } else { 1.0 };
            sa_core::Complex32::from_polar(a, k as f32 * 0.3)
        })
        .collect();
    let s = Signal::new(Samples::Complex(z.into()), SR, "iq");
    let mut win = Win::new(s.clone(), Selection::default().with_time(0, 400));
    let sel = win.sel;
    win.w.open_vmw(&s, &sel);
    win.settle();
    assert_eq!(win.vmw().component(), 0, "I");
    let ((b, t), _) = win.vmw().levels();
    assert!(b < -0.5 && t > 0.5, "I swings both ways: {b} {t}");
    win.w.vmw_mode = false;
    win.w.show_mag = true;
    win.w.open_vmw(&s, &sel);
    win.settle();
    assert_eq!(win.vmw().component(), 2, "|z|");
    let ((b, t), _) = win.vmw().levels();
    assert!(
        (b - 1.0).abs() < 0.05 && (t - 2.0).abs() < 0.05,
        "|z| levels {b} {t}"
    );
}

/// V-9: the ACF's `- VMW -` is enabled at a lag of 9 samples (asks for TS = 9 samples), uses
/// the strongest peak's refined lag without markers, and is disabled (no request) outside an
/// ACF window.
#[test]
fn v9_acf_button_limits() {
    let (mut w, s, mut h) = super::tests::u23_acf_window();
    crate::tour::set_active(&h.ctx, true);
    let mut sel = Selection::default().with_time(0, 9);
    let mut acts = Vec::new();
    let mut f = |ui: &mut egui::Ui| acts.extend(w.ui(ui, &mut sel, &s));
    for _ in 0..2 {
        h.frame(Vec::new(), &mut f);
    }
    let b = crate::tour::find_anchor(&h.ctx, "tool:ACF VMW", None).expect("ACF VMW button");
    h.click(b.center(), PointerButton::Primary, &mut f);
    h.frame(Vec::new(), &mut f);
    drop(f);
    let got: Vec<f64> = acts
        .iter()
        .filter_map(|a| match a {
            ViewAction::VmwPeriod(t) => Some(*t),
            _ => None,
        })
        .collect();
    assert_eq!(got, vec![9.0 / SR], "enabled at 9 samples");
    // No markers: the strongest peak (the first period), sub-sample.
    let p = w.acf_vmw_period(&Selection::default()).expect("peak");
    assert!(
        (p * SR - super::tests::U23_P).abs() < 0.01,
        "{} vs {}",
        p * SR,
        super::tests::U23_P
    );
    assert!(p * SR != (p * SR).round(), "refined, not whole samples");
    // A WF window (not lag mode): no ACF period.
    let src = keyed(8000);
    let wf = WaveView::new(2, &src, WaveMode::Signal);
    assert_eq!(
        wf.acf_vmw_period(&Selection::default().with_time(0, 900)),
        None
    );
}
