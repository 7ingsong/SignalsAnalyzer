//! V-15 at the WaveForm window level: a ▼ snapped to the VMW raster's right edge sits between
//! samples; the WF keeps the fraction as the marker's refinement (U-23), so its dT (Info,
//! As time, back in WaveForm) is TS exactly while the document's selection stays on samples.

use super::*;
use eframe::egui::{Event, Modifiers, PointerButton, Pos2, RawInput, Rect, pos2, vec2};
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
