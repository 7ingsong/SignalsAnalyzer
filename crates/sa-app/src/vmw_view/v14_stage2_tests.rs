//! VMW stage 2 (GitHub issue #14): V-10 scales, V-11 zoom / pan, V-12 row markers, V-13
//! cursor read-out — panel tests on synthetic signals.

use super::*;
use crate::ui_kit::harness::Harness;
use eframe::egui::{Event, Modifiers, PointerButton, Pos2, pos2, vec2};
use std::time::{Duration, Instant};

const SR: f64 = 8000.0;

/// A keyed ±1 signal (bits of 100 samples), `n` samples.
fn keyed(n: usize) -> Signal {
    let x: Vec<f32> = (0..n)
        .map(|k| if (k / 100) % 3 == 0 { 1.0 } else { -1.0 })
        .collect();
    Signal::new(x.into(), SR, "keyed")
}

struct Rig {
    h: Harness,
    p: VmwPanel,
    dt: Option<f64>,
    marks: VmwMarkers,
}

impl Rig {
    fn new(p: VmwPanel) -> Rig {
        Rig {
            h: Harness::new(),
            p,
            dt: None,
            marks: VmwMarkers::default(),
        }
    }

    fn frame(&mut self, ev: Vec<Event>) {
        let (p, dt, m) = (&mut self.p, self.dt, self.marks);
        self.h.frame(ev, &mut |ui| {
            p.ui(ui, dt, m, true);
        });
    }

    /// Frames until the raster of this frame's view is shown.
    fn settle(&mut self) {
        let t0 = Instant::now();
        loop {
            self.frame(Vec::new());
            let shown = self.p.raster.as_ref().map(|r| r.key);
            if self.p.is_settled()
                && shown.is_some()
                && shown == self.p.view_key
                && self.p.tex_key.map(|k| k.0) == shown
            {
                break;
            }
            assert!(t0.elapsed() < Duration::from_secs(60), "raster job");
            std::thread::sleep(Duration::from_millis(2));
        }
        self.frame(Vec::new());
    }

    fn rect(&self) -> egui::Rect {
        self.p.raster_rect()
    }

    /// y of the middle of data row `r` (row 0 = the first of the view).
    fn y(&self, r: f64) -> f32 {
        self.rect().top() + ((r + 0.5) * f64::from(self.p.row_h())) as f32
    }

    fn drag(&mut self, a: Pos2, z: Pos2, mods: Modifiers) {
        let btn = |pos, pressed| Event::PointerButton {
            pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: mods,
        };
        self.frame(vec![Event::ModifiersChanged(mods), Event::PointerMoved(a)]);
        self.frame(vec![btn(a, true)]);
        for k in 1..=6 {
            self.frame(vec![Event::PointerMoved(a + (z - a) * (k as f32 / 6.0))]);
        }
        self.frame(vec![btn(z, false)]);
        self.frame(vec![Event::ModifiersChanged(Modifiers::NONE)]);
    }

    fn wheel(&mut self, at: Pos2, d: egui::Vec2, mods: Modifiers) {
        self.frame(vec![
            Event::ModifiersChanged(mods),
            Event::PointerMoved(at),
            Event::MouseWheel {
                unit: egui::MouseWheelUnit::Point,
                delta: d,
                phase: egui::TouchPhase::Move,
                source: egui::MouseWheelSource::Unknown,
                modifiers: mods,
            },
        ]);
        // egui spreads a wheel delta over a few frames (smooth scrolling).
        for _ in 0..12 {
            self.frame(vec![Event::PointerMoved(at)]);
        }
        self.frame(vec![Event::ModifiersChanged(Modifiers::NONE)]);
    }
}

fn labels(t: &[crate::scales::Tick]) -> Vec<&str> {
    t.iter().map(|k| k.label.as_str()).collect()
}

/// V-10: X = 0…TS (ms labels, `TS` at the right edge; `TS`, `2 TS` inside a wider view);
/// Y = the absolute time of each row (row starts at their top edges, step k·TS); Show scales
/// off gives the layout without them.
#[test]
fn v10_scale_labels_and_row_times() {
    let s = keyed(80_000); // 10 s
    let ts = 0.05;
    let mut r = Rig::new(VmwPanel::new(1, &s, 0, Some(ts), 1.0));
    r.settle();
    let rect = r.rect();
    let [xt, yt] = r.p.scale_ticks().clone();
    // X: plain ticks in ms over 0…TS at their offsets, `TS` at the right edge.
    let last = xt.last().unwrap();
    assert_eq!(last.label, "TS", "{:?}", labels(&xt));
    assert!((last.pos - rect.right()).abs() < 0.5);
    assert!(
        xt.iter()
            .any(|k| k.label == "0 ms" && (k.pos - rect.left()).abs() < 0.5)
    );
    for k in xt.iter().filter(|k| k.label != "TS") {
        assert!(k.label.ends_with(" ms"), "{}", k.label);
        assert!((0.0..=ts).contains(&k.value), "{k:?}");
        let x = rect.left() + (k.value / ts * f64::from(rect.width())) as f32;
        assert!((k.pos - x).abs() < 0.5, "{k:?}");
        assert!(rect.right() - k.pos > 50.0, "no plain label on top of TS");
    }
    // Y: absolute times from row 0 = 1.0 s, 2 px per row, rows TS apart.
    assert!(yt.len() >= 3, "{:?}", labels(&yt));
    for k in &yt {
        assert!(k.value >= 1.0, "{k:?}");
        let y = rect.top() + ((k.value - 1.0) / ts * 2.0) as f32;
        assert!((k.pos - y).abs() < 0.01, "{k:?}");
        assert!(
            k.label.ends_with(" s") || k.label.contains(':'),
            "{}",
            k.label
        );
    }
    // The read-out of row 10 agrees with the Y scale: its start is 1.0 + 10 TS.
    let ro = r.p.readout_at(pos2(rect.center().x, r.y(10.0)), rect);
    assert_eq!(ro.row, 10);
    assert!((ro.row_time - 1.5).abs() < 1e-12);
    // Strobe step 3: rows 3 TS apart on the Y scale.
    r.p.apply_kv("step", "3");
    r.settle();
    for k in &r.p.scale_ticks()[1] {
        let y = rect.top() + ((k.value - 1.0) / (3.0 * ts) * 2.0) as f32;
        assert!((k.pos - y).abs() < 0.01, "{k:?}");
    }
    r.p.apply_kv("step", "1");
    // Asked for two lines: one line at most (GitHub #39), `TS` at the right edge, no `2 TS`.
    r.p.set_x_view(0.0, 2.0);
    assert_eq!(r.p.x_view(), (0.0, 1.0));
    r.settle();
    let xt = r.p.scale_ticks()[0].clone();
    let at = |l: &str| xt.iter().find(|k| k.label == l).map(|k| k.pos);
    assert!(
        (at("TS").unwrap() - rect.right()).abs() < 0.5,
        "{:?}",
        labels(&xt)
    );
    assert!(at("2 TS").is_none());
    // Zoomed in to the middle half of the line: no TS label, offsets 12.5…37.5 ms.
    r.p.set_x_view(0.25, 0.5);
    r.settle();
    let xt = r.p.scale_ticks()[0].clone();
    assert!(
        xt.iter().all(|k| !k.label.contains("TS")),
        "{:?}",
        labels(&xt)
    );
    assert!(xt.iter().all(|k| (0.0125..=0.0375).contains(&k.value)));
    assert!(xt.len() >= 3);
    // Options ▸ Show scales off: no ticks, the raster takes the room of the Y scale.
    crate::scales::set_show_scales(&r.h.ctx, false);
    r.frame(Vec::new());
    assert!(r.p.scale_ticks().iter().all(Vec::is_empty));
    assert!((rect.left() - r.rect().left() - crate::scales::AXIS_W).abs() < 0.5);
    assert!((r.rect().bottom() - rect.bottom() - crate::scales::AXIS_H).abs() < 0.5);
}

/// V-11: the gesture rule split by axis; X zoom / pan limits (8 samples … one line, TS;
/// GitHub #39); Y zoom
/// limits (40 px per row … the whole record); vertical pan in whole rows over the whole
/// record, the phase of row 0 kept; the Y scale preset resets the zoom.
#[test]
fn v11_zoom_and_pan_limits() {
    // The rule.
    let w = vmw_wheel([3.0, -7.0], 1.0, false);
    assert_eq!(
        (w.pan_x, w.pan_y, w.zoom_x, w.zoom_y),
        (3.0, -7.0, 1.0, 1.0)
    );
    let w = vmw_wheel([0.0, 0.0], 1.5, false);
    assert_eq!((w.zoom_x, w.zoom_y), (1.5, 1.0));
    let w = vmw_wheel([0.0, 100.0], 1.0, true);
    assert!(w.zoom_y > 1.0 && w.zoom_x == 1.0 && w.pan_y == 0.0);
    let w = vmw_wheel([f32::NAN, 0.0], f32::NAN, false);
    assert_eq!((w.pan_x, w.zoom_x), (0.0, 1.0));

    let s = keyed(80_000); // 10 s
    let ts = 0.01; // 80 samples, 1000 rows
    let start = 0.0037;
    let mut r = Rig::new(VmwPanel::new(1, &s, 0, Some(ts), start));
    r.settle();
    let rect = r.rect();
    let c = rect.center();
    // X: pinch / ⌘ + wheel around the pointer at the middle.
    r.frame(vec![Event::PointerMoved(c), Event::Zoom(2.0)]);
    let (a, w) = r.p.x_view();
    assert!((a - 0.25).abs() < 1e-9 && (w - 0.5).abs() < 1e-9, "{a} {w}");
    for _ in 0..10 {
        r.frame(vec![Event::PointerMoved(c), Event::Zoom(10.0)]);
    }
    let (_, w) = r.p.x_view();
    assert!((w - 8.0 / 80.0).abs() < 1e-9, "8 samples at most: {w}");
    // Horizontal pan: to the end of the widest range, never past it.
    r.p.set_x_view(0.0, 0.5);
    for _ in 0..40 {
        r.wheel(c, vec2(-2000.0, 0.0), Modifiers::NONE);
    }
    let (a, w) = r.p.x_view();
    assert!((a + w - X_MAX_LINES).abs() < 1e-9, "{a} {w}");
    assert_eq!(
        r.p.start(),
        start,
        "a horizontal scroll does not move the rows"
    );
    for _ in 0..10 {
        r.frame(vec![Event::PointerMoved(c), Event::Zoom(0.1)]);
    }
    assert_eq!(r.p.x_view(), (0.0, X_MAX_LINES));
    r.p.set_x_view(0.0, 1.0);
    // Y: Alt + wheel up to 40 px per row …
    for _ in 0..30 {
        r.wheel(c, vec2(0.0, 2000.0), Modifiers::ALT);
    }
    assert_eq!(r.p.row_h(), Y_MAX_PX as f32);
    let rows = (r.p.start() - start) / ts;
    assert!((rows - rows.round()).abs() < 1e-6, "whole rows: {rows}");
    // … down to the whole record in the raster.
    for _ in 0..60 {
        r.wheel(c, vec2(0.0, -2000.0), Modifiers::ALT);
    }
    r.settle();
    let m = r.p.merge();
    assert!(m > 1, "rows merged");
    let key = r.p.raster.as_ref().unwrap().key;
    assert_eq!(key.merge, m);
    let covered = key.rows as f64 * f64::from(m) * ts;
    assert!(
        r.p.start() <= 0.0 && r.p.start() + covered >= 10.0,
        "whole record: start {} + {covered} s",
        r.p.start()
    );
    assert!(r.p.y_scale_text().starts_with("Y scale - 1/"));
    // Vertical pan: whole rows, phase kept, from the first row holding sample 0 …
    r.p.set_y_scale(2);
    for _ in 0..20 {
        r.wheel(c, vec2(0.0, 5000.0), Modifiers::NONE);
    }
    let s0 = r.p.start();
    assert!((s0 - (start - ts)).abs() < 1e-12, "first row: {s0}");
    // … to the last row of the record.
    for _ in 0..40 {
        r.wheel(c, vec2(0.0, -5000.0), Modifiers::NONE);
    }
    let s1 = r.p.start();
    assert!(
        s1 <= 10.0 - ts + 1e-12 && s1 > 10.0 - 2.0 * ts,
        "last row: {s1}"
    );
    let rows = (s1 - start) / ts;
    assert!((rows - rows.round()).abs() < 1e-6, "phase kept: {rows}");
    // The preset.
    r.p.yzoom = 0.3;
    r.p.set_y_scale(4);
    assert_eq!((r.p.merge(), r.p.row_h()), (1, 4.0));
    assert_eq!(r.p.y_scale_text(), "Y scale - 4");
}

/// V-11: zoomed out over a 10-min record, an isolated one-sample pulse is still visible: with
/// `Peak` at its full height, with `Mean` (silent background) the only non-zero pixel.
#[test]
fn v11_zoomed_out_keeps_an_isolated_pulse() {
    let n = 600 * 8000;
    let at = 1234 * 800 + 567; // row 1234 of a 0.1-s line, 567 samples in
    let mut rng = sa_gen::Rng::new(3);
    let mut noisy: Vec<f32> = (0..n)
        .map(|_| ((rng.next_u64() >> 40) as f32 / 16_777_216.0 - 0.5) * 0.1)
        .collect();
    noisy[at] = 1.0;
    let mut silent = vec![0.0f32; n];
    silent[at] = 1.0;
    for (x, combine) in [(noisy, Combine::Peak), (silent, Combine::Mean)] {
        let s = Signal::new(x.into(), SR, "pulse");
        let mut r = Rig::new(VmwPanel::new(1, &s, 0, Some(0.1), 0.0));
        r.p.combine = combine;
        r.p.yzoom = 1e-6; // clamped to the whole record by the next wheel / frame
        r.frame(Vec::new());
        let c = r.rect().center();
        r.wheel(c, vec2(0.0, -1.0), Modifiers::ALT);
        r.settle();
        let ras = r.p.raster.as_ref().unwrap();
        assert!(ras.key.merge > 1, "zoomed out");
        let cover = ras.key.rows as f64 * f64::from(ras.key.merge) * 0.1;
        assert!(cover >= 600.0, "whole record: {cover} s");
        let (i, &v) = ras
            .values
            .iter()
            .enumerate()
            .filter(|(_, v)| v.is_finite())
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        let (j, col) = (i / ras.key.width, i % ras.key.width);
        assert_eq!(j as u32, 1234 / ras.key.merge, "{combine:?}: pixel row");
        let col_want = (567.0 / 800.0 * ras.key.width as f64) as usize;
        assert!(
            col.abs_diff(col_want) <= 2,
            "{combine:?}: column {col} vs {col_want}"
        );
        match combine {
            // A column of 0.6 sample: the nearest tap within 0.3 sample of the pulse.
            Combine::Peak => assert!(v > 0.6, "{v}"),
            Combine::Mean => {
                assert!(v > 0.6 / ras.key.merge as f32, "{v}");
                // Only the pixels of taps within one sample of the pulse.
                let nz = |x: &f32| x.is_finite() && *x != 0.0;
                for (k, _) in ras.values.iter().enumerate().filter(|(_, x)| nz(x)) {
                    let (jj, cc) = (k / ras.key.width, k % ras.key.width);
                    assert!(jj == j && cc.abs_diff(col) <= 3, "{jj} {cc}");
                }
            }
        }
        // The read-out over that pixel shows it.
        let rect = r.rect();
        let p = pos2(
            rect.left() + (col as f32 + 0.5) / ras.key.width as f32 * rect.width(),
            rect.top() + j as f32 + 0.5,
        );
        let ro = r.p.readout_at(p, rect);
        assert_eq!(ro.value, Some(v));
        assert_eq!(
            ro.row as u32,
            j as u32 * ras.key.merge,
            "first row of the pixel row"
        );
        assert_eq!(ro.rows, ras.key.merge);
        let text = r.p.readout_text(&ro);
        let want = format!("rows {}…{}", ro.row, ro.row + i64::from(ro.rows) - 1);
        assert!(text.starts_with(&want), "{text}");
    }
}

/// V-12: Shift + left-drag sets a pair of row markers; a ▶ moves its marker by whole rows;
/// between the two ▶ both move (Δt kept); Info shows H1, H2 and dH in rows and seconds; the
/// pair survives a session (older sessions: none) and Undo's setter; V markers untouched.
#[test]
fn v12_row_markers() {
    let s = keyed(80_000);
    let ts = 0.05;
    let mut r = Rig::new(VmwPanel::new(1, &s, 0, Some(ts), 0.0));
    r.settle();
    let x = r.rect().center().x;
    r.drag(
        pos2(x, r.y(3.0)),
        pos2(x + 2.0, r.y(13.0)),
        Modifiers::SHIFT,
    );
    let (a, b) = r.p.row_markers().unwrap();
    assert!(
        (a - 0.15).abs() < 1e-12 && (b - 0.65).abs() < 1e-12,
        "{a} {b}"
    );
    let info = r.p.info_text(None);
    assert!(info.contains(&"H1 = 0.150000 s".to_string()), "{info:?}");
    assert!(
        info.contains(&"dH = 10 rows = 0.500000 s".to_string()),
        "{info:?}"
    );
    // A plain left-drag would have set V markers; Shift did not.
    assert!(r.p.mdrag.is_none());
    // H2's ▶: 10 rows down.
    let left = r.rect().left() + 4.0;
    r.drag(
        pos2(left, r.y(13.0)),
        pos2(left, r.y(23.0)),
        Modifiers::NONE,
    );
    let (a, b) = r.p.row_markers().unwrap();
    assert!(
        (a - 0.15).abs() < 1e-12 && (b - 1.15).abs() < 1e-12,
        "{a} {b}"
    );
    // Between the two: both 5 rows down.
    r.drag(
        pos2(left, r.y(10.0)),
        pos2(left, r.y(15.0)),
        Modifiers::NONE,
    );
    let (a, b) = r.p.row_markers().unwrap();
    assert!(
        (a - 0.40).abs() < 1e-12 && (b - 1.40).abs() < 1e-12,
        "{a} {b}"
    );
    // H1 dragged below H2: the pair is kept in time order.
    r.drag(pos2(left, r.y(8.0)), pos2(left, r.y(40.0)), Modifiers::NONE);
    let (a, b) = r.p.row_markers().unwrap();
    assert!(
        (a - 1.40).abs() < 1e-12 && (b - 2.0).abs() < 1e-12,
        "{a} {b}"
    );
    // Their rows stay on a TS change (absolute times): dH in fractional rows then.
    r.p.apply_kv("period", "40");
    let info = r.p.info_text(None);
    assert!(
        info.contains(&"dH = 15 rows = 0.600000 s".to_string()),
        "{info:?}"
    );
    r.p.apply_kv("period", "30");
    let info = r.p.info_text(None);
    assert!(
        info.contains(&"dH = 20 rows = 0.600000 s".to_string()),
        "{info:?}"
    );
    r.p.apply_kv("period", "70");
    let info = r.p.info_text(None);
    assert!(
        info.contains(&"dH = 8.57 rows = 0.600000 s".to_string()),
        "{info:?}"
    );
    // Session round trip; older sessions have none.
    let st = r.p.session_state();
    let back: VmwState = serde_json::from_str(&serde_json::to_string(&st).unwrap()).unwrap();
    let mut q = VmwPanel::new(2, &s, 0, None, 0.0);
    q.restore_session(&back);
    // Bit for bit (serde_json's `float_roundtrip`): 1.4000000000000001 stays that.
    assert_eq!(q.row_markers(), r.p.row_markers());
    let old = r#"{"t0":0.1,"coarse":0.0,"fine":0.0,"angle_step":1.0,"step":2,"row_px":3,
        "start_s":0.5,"as_time":false}"#;
    let st: VmwState = serde_json::from_str(old).unwrap();
    assert_eq!((st.row_markers, st.x_view, st.y_zoom), (None, None, None));
    q.restore_session(&st);
    assert_eq!(q.row_markers(), None);
    assert_eq!((q.x_view(), q.row_h()), ((0.0, 1.0), 3.0));
    // Undo's setter; non-finite pairs are refused.
    q.set_row_markers(Some((0.2, 0.3)));
    assert_eq!(q.row_markers(), Some((0.2, 0.3)));
    q.set_row_markers(Some((f64::NAN, 0.3)));
    assert_eq!(q.row_markers(), None);
}

/// V-12 with the V markers: a crosshair; a ▼ in the top band still moves the V marker (the
/// row band only reaches below it); a plain drag still sets a new V pair.
#[test]
fn v12_with_v_markers_stage1_unchanged() {
    let s = keyed(80_000);
    let ts = 0.05;
    let mut r = Rig::new(VmwPanel::new(1, &s, 0, Some(ts), 0.0));
    r.marks = VmwMarkers {
        span: Some((100.0, 300.0)),
        samples: Some((100, 300)),
        locked: None,
    };
    r.dt = Some(0.025);
    r.settle();
    r.p.set_row_markers(Some((0.25, 0.5)));
    let rect = r.rect();
    // ▼ of the first marker (column 0.25) moved a quarter line right: 100 samples later.
    let x = rect.left() + rect.width() * 0.25;
    let mut moved = None;
    {
        let a = pos2(x, rect.top() + 4.0);
        let z = a + vec2(rect.width() / 4.0, 0.0);
        let btn = |pos, pressed| Event::PointerButton {
            pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        };
        let (p, dt, m) = (&mut r.p, r.dt, r.marks);
        let mut f = |ui: &mut egui::Ui| {
            let o = p.ui(ui, dt, m, true);
            if o.markers.is_some() {
                moved = o.markers;
            }
        };
        r.h.frame(vec![Event::PointerMoved(a)], &mut f);
        r.h.frame(vec![btn(a, true)], &mut f);
        for k in 1..=6 {
            r.h.frame(
                vec![Event::PointerMoved(a + (z - a) * (k as f32 / 6.0))],
                &mut f,
            );
        }
        r.h.frame(vec![btn(z, false)], &mut f);
    }
    assert_eq!(moved, Some((200, 300)));
    assert_eq!(
        r.p.row_markers(),
        Some((0.25, 0.5)),
        "row markers untouched"
    );
    // Zoomed out in X as far as it goes (one line, GitHub #39): each V marker drawn once.
    r.p.set_x_view(0.0, 2.0);
    let xs = r.p.marker_xs(100.0, rect);
    assert_eq!(xs.len(), 1);
    assert!((xs[0] - (rect.left() + rect.width() * 0.25)).abs() < 0.01);
    // Zoomed in elsewhere in the line: not drawn.
    r.p.set_x_view(0.5, 0.25);
    assert!(r.p.marker_xs(100.0, rect).is_empty());
    // time_at with the X window: the offset 0.5 + 0.25·frac lines.
    let t = r.p.time_at(pos2(rect.center().x, r.y(2.0)), rect);
    assert!((t - (2.0 * ts + 0.625 * ts)).abs() < 1e-9, "{t}");
}

/// V-13: the read-out of the pointer: row, row time, offset within the line, the value of
/// the pixel (as on the colour strip; Hz for a phase-detector output); none while the view's
/// raster is not ready.
#[test]
fn v13_cursor_readout() {
    // A ramp: the value under the pointer is its time.
    let x: Vec<f32> = (0..40_000).map(|k| k as f32 / SR as f32).collect();
    let s = Signal::new(x.into(), SR, "ramp");
    let ts = 0.1;
    let mut r = Rig::new(VmwPanel::new(1, &s, 0, Some(ts), 0.5));
    r.settle();
    let rect = r.rect();
    let p = pos2(rect.left() + rect.width() * 0.3 + 0.01, r.y(7.0));
    r.frame(vec![Event::PointerMoved(p)]);
    let ro = r.p.readout().expect("hovered");
    assert_eq!(ro.row, 7);
    assert!((ro.row_time - 1.2).abs() < 1e-12);
    assert!((ro.offset - 0.03).abs() < 1e-4, "{}", ro.offset);
    assert!((ro.time - 1.23).abs() < 1e-4);
    let v = ro.value.unwrap();
    assert!((f64::from(v) - 1.23).abs() < 2e-3, "{v}");
    let text = r.p.readout_text(&ro);
    assert!(text.starts_with("row 7  1.200000 s  +30.0"), "{text}");
    assert!(text.contains("value 1.23"), "{text}");
    r.p.set_hz_units(true);
    assert!(r.p.readout_text(&ro).ends_with(" Hz"));
    // Off the raster: none.
    r.frame(vec![Event::PointerMoved(Harness::nowhere())]);
    assert!(r.p.readout().is_none());
    // A new view (zoomed X) before its raster: the value is unknown, not the old pixel.
    r.p.set_x_view(0.5, 0.5);
    r.p.view_key = None;
    let ro = r.p.readout_at(p, rect);
    assert!(ro.value.is_none());
    assert!((ro.offset - (0.5 + 0.3 * 0.5) * ts).abs() < 1e-4);
}

/// V-11 review: a raster job for an older view is cancelled and replaced by one for the
/// current view; a shown raster remembers the row height it was made for (a stale image is
/// drawn with it, not with the new zoom) and a new row height asks for a new raster.
#[test]
fn v11_stale_jobs_and_images() {
    let n = 600 * 8000;
    let x: Vec<f32> = (0..n).map(|k| ((k / 97) % 2) as f32).collect();
    let s = Signal::new(x.into(), SR, "long");
    let mut r = Rig::new(VmwPanel::new(1, &s, 0, Some(0.1), 0.0));
    r.settle();
    assert_eq!(r.p.raster.as_ref().unwrap().row_h, 2.0);
    // Zoomed out over the whole record (a long job), then at once another X view.
    r.p.yzoom = 1e-6;
    r.frame(Vec::new());
    assert!(r.p.job_key.is_some(), "a job runs");
    r.p.set_x_view(0.5, 0.5);
    r.frame(Vec::new());
    // The old job is cancelled; the new one starts once it has ended (never two at once).
    assert!(r.p.job_key.is_none() || r.p.stale_job.is_none());
    let t0 = std::time::Instant::now();
    while r.p.job_key.is_none() && r.p.raster.as_ref().map(|x| x.key) != r.p.view_key {
        assert!(t0.elapsed().as_secs() < 30, "the cancelled job ends");
        std::thread::sleep(std::time::Duration::from_millis(2));
        r.frame(Vec::new());
    }
    if r.p.job_key.is_some() {
        assert_eq!(
            r.p.job_key.map(|k| k.0),
            r.p.view_key,
            "the running job is for the current view"
        );
        assert!(
            r.p.stale_job.is_none(),
            "it started after the old one ended"
        );
    }
    r.settle();
    let ras = r.p.raster.as_ref().unwrap();
    assert_eq!(Some(ras.key), r.p.view_key);
    assert!(ras.key.merge > 1);
    // A new Y scale preset: the old image keeps its row height until the new one is ready.
    r.p.set_y_scale(5);
    assert_ne!(r.p.raster.as_ref().unwrap().row_h, 5.0);
    r.settle();
    assert_eq!(r.p.raster.as_ref().unwrap().row_h, 5.0);
}

/// V-12 tester review: row markers on the row that starts before the record keep that row
/// (its negative start time); the ▶ band between two markers both off screen is a plain
/// press; the read-out tells "no data" (`—`) from "computing" (`…`).
#[test]
fn v12_row_before_the_record_and_band() {
    let s = keyed(80_000);
    let ts = 0.01;
    let mut r = Rig::new(VmwPanel::new(1, &s, 0, Some(ts), 0.0037));
    r.settle();
    r.p.pan_rows(-5.0, 10.0);
    assert!((r.p.start() - (0.0037 - ts)).abs() < 1e-12);
    r.p.set_y_scale(10);
    r.settle();
    let rect = r.rect();
    let x = rect.center().x;
    r.drag(pos2(x, r.y(0.0)), pos2(x, r.y(5.0)), Modifiers::SHIFT);
    let (a, b) = r.p.row_markers().unwrap();
    assert!((a - (0.0037 - ts)).abs() < 1e-12, "H1 keeps row 0: {a}");
    assert!((b - (0.0037 + 4.0 * ts)).abs() < 1e-12, "{b}");
    assert!((r.p.row_marker_y(a, rect) - r.y(0.0)).abs() < 0.01);
    assert!(
        r.p.info_text(None)
            .contains(&"dH = 5 rows = 0.050000 s".to_string())
    );
    // Both moved up past the record: they stop with H1 on row 0.
    let left = rect.left() + 4.0;
    r.drag(pos2(left, r.y(2.0)), pos2(left, r.y(0.0)), Modifiers::NONE);
    let (a2, b2) = r.p.row_markers().unwrap();
    assert!(
        (a2 - a).abs() < 1e-12 && (b2 - b).abs() < 1e-12,
        "{a2} {b2}"
    );
    // Both off screen (one above, one below): the band between them is a plain press.
    r.p.set_row_markers(Some((-1.0, 9.0)));
    r.p.start_s = 3.0;
    assert_eq!(r.p.hit_row_marker(pos2(left, r.y(5.0)), rect), None);
    r.p.start_s = 0.0037 - ts;
    r.p.set_row_markers(Some((a, b)));
    assert_eq!(
        r.p.hit_row_marker(pos2(left, r.y(2.0)), rect),
        Some(RowHit::Between)
    );
    // No data vs computing.
    let mut ro = r.p.readout_at(pos2(x, r.y(0.0)), rect);
    ro.value = None;
    ro.pending = false;
    assert!(r.p.readout_text(&ro).ends_with("value —"));
    ro.pending = true;
    assert!(r.p.readout_text(&ro).ends_with("value …"));
}

/// V-11 (tester report: a stack overflow in a rayon worker): a burst of view changes — one
/// per frame, faster than the raster jobs — never runs two raster jobs at once: the cancelled
/// one drains before the latest view starts, and the image ends on the last view.
#[test]
fn v11_burst_of_view_changes_runs_one_raster_job_at_a_time() {
    let n = 200 * 8000;
    let x: Vec<f32> = (0..n).map(|k| ((k / 37) % 3) as f32).collect();
    let s = Signal::new(x.into(), SR, "burst");
    let mut r = Rig::new(VmwPanel::new(1, &s, 0, Some(0.1), 0.0));
    r.settle();
    let c = r.rect().center();
    r.p.yzoom = 1e-6;
    for k in 0..300 {
        let z = if (k / 10) % 2 == 0 { 1.3 } else { 0.77 };
        let p = c + vec2(((k * 37) % 200) as f32 - 100.0, 0.0);
        r.frame(vec![Event::PointerMoved(p), Event::Zoom(z)]);
        assert!(
            !(r.p.job.is_some() && r.p.stale_job.is_some()),
            "frame {k}: a new raster job while a cancelled one still runs"
        );
    }
    r.settle();
    assert_eq!(r.p.raster.as_ref().map(|x| x.key), r.p.view_key);
}
