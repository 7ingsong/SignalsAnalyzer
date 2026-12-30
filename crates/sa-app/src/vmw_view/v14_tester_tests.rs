//! VMW rework stage 1 (GitHub issue #14) tester suite, panel level (V-1 … V-9).
//!
//! * V-7: the marker column is `frac((t − start) / TS)` and lands on the raster pixel where
//!   that time is drawn, for strobe steps 1, 3 and 1000; ▼ drags move by `dx / width × TS`
//!   whatever the strobe step; a press on a marker's line in the plot is a new pair; the
//!   locked-marker rules (U-13) and the tie-break of two ▼ on one column (dT = 2 TS: at
//!   dT = TS the second ▼ is on the right edge, V-15);
//! * V-8: As time steps TS in whole multiples of dT (the Baudot steps 149.7 → 748.5 → 1497 →
//!   2994 ms), switching on takes the nearest multiple, the regulator only gives whole
//!   multiples up to the record (or 1000×); TS field, TS digits, slant line, straighten by
//!   angle, Fine and Auto align switch it off;
//! * V-6: levels on flat rasters (0, 1, 5, 1e-4, −3), values in Hz after the phase detector
//!   (labels in Hz), NaN / ±Inf samples, an all-NaN record, extreme magnitudes; Auto button,
//!   double-click, the palette menu (right click); sessions with bad values;
//! * keep list: strobe step / Y scale, slant correction golden, Auto align golden, Info
//!   overlay values, bottom scroll bar to the end of the record, large records (V-5) at
//!   8 kHz and 100 MHz without errors (every wait has a timeout).

use super::*;
use eframe::egui::{Event, Modifiers, PointerButton, Pos2, RawInput, Rect, Shape, pos2, vec2};
use std::time::{Duration, Instant};

const SR: f64 = 8000.0;

// ------------------------------------------------------------------------------- the rig

/// A headless egui context with the VMW panel, its markers and Δt; keeps the drawn shapes.
struct Rig {
    ctx: egui::Context,
    time: f64,
    p: VmwPanel,
    dt: Option<f64>,
    marks: VmwMarkers,
    /// Last marker pair reported by the panel (V-7).
    moved: Option<(usize, usize)>,
    back: bool,
}

fn flatten(s: &Shape, out: &mut Vec<Shape>) {
    match s {
        Shape::Vec(v) => v.iter().for_each(|s| flatten(s, out)),
        s => out.push(s.clone()),
    }
}

fn btn(pos: Pos2, button: PointerButton, pressed: bool, modifiers: Modifiers) -> Event {
    Event::PointerButton {
        pos,
        button,
        pressed,
        modifiers,
    }
}

impl Rig {
    fn new(p: VmwPanel, dt: Option<f64>, marks: VmwMarkers) -> Rig {
        Rig {
            ctx: egui::Context::default(),
            time: 0.0,
            p,
            dt,
            marks,
            moved: None,
            back: false,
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
        let (p, dt, marks) = (&mut self.p, self.dt, self.marks);
        let mut o = VmwOut::default();
        let out = self.ctx.run_ui(input, |ui| {
            o = p.ui(ui, dt, marks, true);
        });
        if o.markers.is_some() {
            self.moved = o.markers;
        }
        self.back |= o.back;
        let mut v = Vec::new();
        for c in &out.shapes {
            flatten(&c.shape, &mut v);
        }
        out.drop_without_applying_deltas();
        v
    }

    fn frames(&mut self, n: usize) {
        for _ in 0..n {
            self.frame(Vec::new());
        }
    }

    /// Frames until the raster for the current settings is ready (30 s at most).
    fn settle(&mut self) {
        let t0 = Instant::now();
        loop {
            self.frame(Vec::new());
            if self.p.is_settled()
                && self
                    .p
                    .tex_key
                    .is_some_and(|k| Some(k.0) == self.p.strip_key)
            {
                // The key of the shown raster must match the settings of this frame.
                let r = self.p.raster.as_ref().unwrap().key;
                if (r.period_s - self.p.period()).abs() < 1e-15 && r.start_s == self.p.start_s {
                    break;
                }
            }
            assert!(
                t0.elapsed() < Duration::from_secs(30),
                "raster job did not settle"
            );
            std::thread::sleep(Duration::from_millis(2));
        }
        self.frame(Vec::new());
    }

    fn click(&mut self, p: Pos2, b: PointerButton) {
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(p)]);
        self.frame(vec![btn(p, b, true, Modifiers::NONE)]);
        self.frame(vec![btn(p, b, false, Modifiers::NONE)]);
    }

    /// Drag with `b` from `a` to `z` in six moves; returns the last marker pair reported.
    /// The pair is in the document's order (smaller first), as the WF stores it.
    fn drag(&mut self, a: Pos2, z: Pos2, b: PointerButton) -> Option<(usize, usize)> {
        self.moved = None;
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(a)]);
        self.frame(vec![btn(a, b, true, Modifiers::NONE)]);
        for k in 1..=6 {
            self.frame(vec![Event::PointerMoved(a + (z - a) * (k as f32 / 6.0))]);
        }
        self.frame(vec![btn(z, b, false, Modifiers::NONE)]);
        self.frame(Vec::new());
        self.moved.map(|(a, b)| (a.min(b), a.max(b)))
    }

    fn rect(&self) -> Rect {
        self.p.raster_rect()
    }

    /// x of column `c` (0…1) of the raster.
    fn x(&self, c: f64) -> f32 {
        let r = self.rect();
        r.left() + (c * f64::from(r.width())) as f32
    }

    /// y of the middle of row `row`.
    fn y(&self, row: usize) -> f32 {
        self.rect().top() + (row as f32 + 0.5) * self.p.row_px as f32
    }
}

fn marks(a: usize, b: usize, locked: Option<usize>) -> VmwMarkers {
    VmwMarkers {
        span: Some((a as f64, b as f64)),
        samples: Some((a, b)),
        locked,
    }
}

fn sig(x: Vec<f32>, sr: f64) -> Signal {
    Signal::new(x.into(), sr, "t")
}

/// A ±1 keyed signal (bits of 100 samples), `n` samples.
fn keyed(n: usize) -> Signal {
    sig(
        (0..n)
            .map(|k| if (k / 100) % 3 == 0 { 1.0 } else { -1.0 })
            .collect(),
        SR,
    )
}

fn texts(sh: &[Shape]) -> Vec<(String, Rect)> {
    sh.iter()
        .filter_map(|s| match s {
            Shape::Text(t) => Some((
                t.galley.text().to_string(),
                Rect::from_min_size(t.pos, t.galley.size()),
            )),
            _ => None,
        })
        .collect()
}

fn find_text(sh: &[Shape], s: &str) -> Option<Rect> {
    texts(sh).into_iter().find(|(t, _)| t == s).map(|(_, r)| r)
}

/// Apex x of the green / red ▼ triangles drawn at the top of the raster.
fn triangles(sh: &[Shape], top: f32) -> Vec<f32> {
    sh.iter()
        .filter_map(|s| match s {
            Shape::Path(p)
                if p.closed
                    && p.points.len() == 3
                    && (p.fill == MARK_TRI || p.fill == LOCKED)
                    && (p.points[0].y - top).abs() < 0.5 =>
            {
                Some(p.points[2].x)
            }
            _ => None,
        })
        .collect()
}

// ---------------------------------------------------------------------------------- V-7

/// V-7 golden: a single spike at a known time is drawn in the raster at the column
/// `frac((t − start) / TS)` of its row, and the ▼ of a marker at that time is drawn at the
/// same column, for strobe steps 1, 3 and 1000 (start not a multiple of TS). `time_at` under
/// the ▼ in that row gives the spike's time back.
#[test]
fn v7_marker_column_is_where_the_time_is_drawn_for_strobe_1_3_1000() {
    let ts_n = 200.0; // samples per line (25 ms)
    let ts = ts_n / SR;
    let start = 0.0123;
    for (k, r0, frac) in [(1u32, 7usize, 0.37f64), (3, 5, 0.61), (1000, 1, 0.13)] {
        let s0 = ((start + (r0 as f64 * f64::from(k) + frac) * ts) * SR).round() as usize;
        let n = s0 + 2 * k as usize * ts_n as usize + 1000;
        let mut x = vec![0.0f32; n];
        x[s0 - 1] = 0.5;
        x[s0] = 1.0;
        x[s0 + 1] = 0.5;
        let s = sig(x, SR);
        let mut p = VmwPanel::new(1, &s, 0, Some(ts), start);
        p.apply_kv("step", &k.to_string());
        assert_eq!(p.step(), k);
        let mut r = Rig::new(p, None, marks(s0, s0 + 50, None));
        r.settle();
        let raster = r.p.raster.as_ref().unwrap();
        let w = raster.key.width;
        assert!(raster.key.rows > r0 + 1, "row {r0} visible");
        let row = &raster.values[r0 * w..(r0 + 1) * w];
        let (cm, vm) = row
            .iter()
            .enumerate()
            .fold((0, f32::MIN), |b, (i, &v)| if v > b.1 { (i, v) } else { b });
        assert!(vm > 0.3, "k {k}: spike drawn in row {r0} ({vm})");
        // No spike in the neighbouring rows (they are other parts of the record).
        for rr in [r0 - 1, r0 + 1] {
            let m = raster.values[rr * w..(rr + 1) * w]
                .iter()
                .copied()
                .fold(0.0f32, f32::max);
            assert!(m < 0.1, "k {k}: row {rr} has {m}");
        }
        let want = marker_column(s0 as f64 / SR, start, ts);
        assert!(
            (want - frac).abs() < 1.0 / ts_n,
            "k {k}: column {want} vs {frac}"
        );
        let got = (cm as f64 + 0.5) / w as f64;
        assert!(
            (got - want).abs() < 2.0 / w as f64,
            "k {k}: spike at column {got}, marker column {want}"
        );
        // The ▼ drawn there.
        let sh = r.frame(Vec::new());
        let rect = r.rect();
        let tri = triangles(&sh, rect.top());
        let xm = r.x(want);
        assert!(
            tri.iter().any(|x| (x - xm).abs() < 1.0),
            "k {k}: ▼ at {xm}, drawn {tri:?}"
        );
        // The time under the ▼ in row r0 is the spike's time (within a pixel).
        let t = r.p.time_at(pos2(xm, r.y(r0)), rect);
        let px = ts / f64::from(rect.width());
        assert!(
            (t * SR - s0 as f64).abs() <= px * SR + 1e-6,
            "k {k}: time_at {} vs {s0}",
            t * SR
        );
    }
}

/// V-7 with strobe step 3: dragging a ▼ by dx moves the marker by dx / width × TS (not
/// × step); a drag starting on a marker's line in the plot (below the ▼ band) is a new pair
/// from the time under the press: start + (3 × row + column) × TS.
#[test]
fn v7_drags_with_strobe_step_3() {
    let s = keyed(80_000);
    let ts = 0.025;
    let start = 0.1;
    let mut p = VmwPanel::new(1, &s, 0, Some(ts), start);
    p.apply_kv("step", "3");
    let at = |row: f64, col: f64| ((start + (3.0 * row + col) * ts) * SR).round() as usize;
    let (a, b) = (at(4.0, 0.2), at(9.0, 0.6));
    let mut r = Rig::new(p, None, marks(a, b, None));
    r.settle();
    let band = r.rect().top() + 4.0;
    let got = r
        .drag(
            pos2(r.x(0.2), band),
            pos2(r.x(0.3), band),
            PointerButton::Primary,
        )
        .expect("moved");
    let dx = f64::from(r.x(0.3) - r.x(0.2)) / f64::from(r.rect().width()) * ts * SR;
    assert_eq!(got.1, b, "the other marker stays");
    assert!(
        (got.0 as f64 - (a as f64 + dx)).abs() <= 1.0,
        "{got:?}: moved by {dx} samples (a tenth of TS), not 3 × that"
    );
    // On B's line in the plot, row 30: a new pair at 3 × 30 + 0.6 lines from the start.
    let y = r.y(30);
    let got = r
        .drag(pos2(r.x(0.6), y), pos2(r.x(0.7), y), PointerButton::Primary)
        .expect("new pair");
    let row = ((y - r.rect().top()) / r.p.row_px as f32).floor() as f64;
    let want = at(row, 0.6);
    assert!(
        got.0.abs_diff(want) <= 1 && got.1.abs_diff(want + 20) <= 1,
        "{got:?} vs {want}"
    );
}

/// V-7 / U-13 rules: a lone locked ▼ pressed = the other marker goes to the pointer (the
/// locked one never moves, also when the pointer is past the end of the record); two unlocked
/// ▼ on one column: the second is taken; the first locked: the second is taken; a locked
/// sample that is not one of the pair does not lock anything.
#[test]
fn v7_locked_marker_and_tie_break() {
    let s = keyed(16_000); // 2 s
    let ts = 0.025;
    let mut r = Rig::new(
        VmwPanel::new(1, &s, 0, Some(ts), 0.0),
        None,
        VmwMarkers::default(),
    );
    r.settle();
    let band = r.rect().top() + 4.0;
    // Lone locked ▼ at column 0.25, the other at 0.75.
    r.marks = marks(50, 1150, Some(50));
    let got = r
        .drag(
            pos2(r.x(0.25), band),
            pos2(r.x(0.5), r.y(10)),
            PointerButton::Primary,
        )
        .expect("ToPointer");
    let want = ((10.0 + 0.5) * ts * SR).round() as usize;
    assert!(
        got.0 == 50 || got.1 == 50,
        "the locked marker never moves: {got:?}"
    );
    let got = if got.0 == 50 { got } else { (got.1, got.0) };
    assert!(got.1.abs_diff(want) <= 1, "{got:?} vs {want}");
    // Pointer far below the raster's rows (past the record's end): clamped to the record.
    let bottom = r.rect().bottom() - 1.0;
    let got = r
        .drag(
            pos2(r.x(0.25), r.y(5)),
            pos2(r.x(0.9), bottom),
            PointerButton::Primary,
        )
        .expect("ToPointer");
    assert!(got.0 == 50 || got.1 == 50, "{got:?}");
    assert!(got.0.max(got.1) <= 16_000, "clamped to the record: {got:?}");
    // Both unlocked on column 0 (dT = 2 TS; V-15: at dT = TS the second is drawn on the
    // right edge): the second moves.
    r.marks = marks(400, 800, None);
    r.p.apply_kv("period", "25");
    r.settle();
    let got = r
        .drag(
            pos2(r.x(0.0) + 1.0, band),
            pos2(r.x(0.25) + 1.0, band),
            PointerButton::Primary,
        )
        .unwrap();
    assert_eq!(got, (400, 850), "the second of two unlocked ▼");
    // The first locked, both on one column: the second (unlocked) moves.
    r.marks = marks(400, 800, Some(400));
    let got = r
        .drag(
            pos2(r.x(0.0) + 1.0, band),
            pos2(r.x(0.25) + 1.0, band),
            PointerButton::Primary,
        )
        .unwrap();
    assert_eq!(got, (400, 850), "first locked: the second moves");
    // A locked sample that is not one of the pair: both markers move freely.
    r.marks = marks(400, 650, Some(123));
    let got = r
        .drag(
            pos2(r.x(0.25), band),
            pos2(r.x(0.5), band),
            PointerButton::Primary,
        )
        .unwrap();
    assert_eq!(got, (400, 700), "no lock: the ▼ under the pointer moves");
}

// ---------------------------------------------------------------------------------- V-8

/// V-8 golden (Baudot video): dT = 149.7 ms; switching As time on at TS ≈ 0.75 s takes 5 ×;
/// N = 5, 10, 20 give 748.5, 1497, 2994 ms exactly; every regulator position is a whole
/// multiple of dT; the largest is ⌊record / dT⌋ (60 s → 400) and 1000 for a long record.
#[test]
fn v8_baudot_steps_and_whole_multiples() {
    let dt = 0.1497;
    let s = keyed(480_000); // 60 s
    let mut p = VmwPanel::new(1, &s, 0, Some(0.75), 0.0);
    p.set_as_time(true, Some(dt));
    assert_eq!(p.as_time(), (true, 5));
    let mut r = Rig::new(p, Some(dt), VmwMarkers::default());
    crate::tour::set_active(&r.ctx, true);
    r.frames(2);
    for (n, ms) in [(1u32, 149.7), (5, 748.5), (10, 1497.0), (20, 2994.0)] {
        r.p.set_mult(n);
        r.frames(1);
        assert!(
            (r.p.period() * 1000.0 - ms).abs() < 1e-9,
            "{n}: {}",
            r.p.period()
        );
    }
    assert_eq!(ui_kit::ts_text(r.p.period()), "02:994.000.000");
    // Clicks along the regulator: always a whole multiple, increasing, up to 400.
    let reg = crate::tour::find_anchor(&r.ctx, "vmw:regulator", None).expect("regulator");
    let mut last = 0;
    for k in 0..=10 {
        let x = reg.left() + 1.0 + (reg.width() - 2.0) * k as f32 / 10.0;
        r.click(pos2(x, reg.center().y), PointerButton::Primary);
        let (on, n) = r.p.as_time();
        assert!(on);
        let q = r.p.period() / dt;
        assert!((q - f64::from(n)).abs() < 1e-9, "{k}: TS/dT = {q}");
        assert!(n >= last, "{k}: {n} < {last}");
        last = n;
    }
    assert_eq!(last, 400, "the right end: ⌊60 s / 149.7 ms⌋");
    // Switching on far above the record: clamped to the largest multiple.
    let mut q = VmwPanel::new(2, &s, 0, Some(1e3), 0.0);
    q.set_as_time(true, Some(dt));
    assert_eq!(q.as_time(), (true, 400));
    // A long record with a short dT: at most 1000 ×.
    let mut q = VmwPanel::new(3, &s, 0, Some(10.0), 0.0);
    q.set_as_time(true, Some(0.002));
    assert_eq!(q.as_time(), (true, MAX_MULT));
    assert_eq!(q.period(), 10.0, "V-15: switching on keeps TS");
}

/// Start an As-time panel (5 × 149.7 ms) on a 60 s keyed record, settled.
fn as_time_rig() -> Rig {
    let dt = 0.1497;
    let s = keyed(480_000);
    // V-15: switching on keeps TS, so it starts at 5 × dT.
    let mut p = VmwPanel::new(1, &s, 0, Some(multiple_period(dt, 5)), 0.0);
    p.set_as_time(true, Some(dt));
    let mut r = Rig::new(p, Some(dt), VmwMarkers::default());
    r.settle();
    assert_eq!(r.p.as_time(), (true, 5));
    r
}

/// After a change: As time off, TS = `want` (not pulled back to N × dT by later frames).
fn assert_off(r: &mut Rig, what: &str, want: Option<f64>) {
    r.frames(3);
    assert!(!r.p.as_time().0, "{what}: As time still on");
    let t = r.p.period();
    assert!(
        (t / 0.1497 - 5.0).abs() > 1e-9,
        "{what}: TS {t} is still 5 × dT"
    );
    if let Some(w) = want {
        assert!((t - w).abs() < 1e-9, "{what}: TS {t} vs {w}");
    }
}

/// The big TS read-out's character rectangles (one label per character, 20 pt).
fn ts_digit_rects(sh: &[Shape]) -> Vec<(char, Rect)> {
    let mut v: Vec<(char, Rect)> = texts(sh)
        .into_iter()
        .filter(|(t, r)| t.chars().count() == 1 && r.height() > 18.0)
        .map(|(t, r)| (t.chars().next().unwrap(), r))
        .collect();
    v.sort_by(|a, b| a.1.left().total_cmp(&b.1.left()));
    v
}

/// V-8: each control that sets TS by itself switches As time off: typing in the bottom TS
/// field, a left / right click on a TS digit, the slant line, straighten ◀ / ▶, Fine and
/// Auto align.
#[test]
fn v8_controls_switch_as_time_off() {
    // TS field (bottom row): type 0.2 and Enter.
    let mut r = as_time_rig();
    let sh = r.frame(Vec::new());
    let field = texts(&sh)
        .into_iter()
        .filter(|(t, r)| t == "0:748.500.000" && r.height() < 18.0)
        .map(|(_, r)| r)
        .next()
        .expect("TS field");
    r.click(field.center(), PointerButton::Primary);
    let key = |key| Event::Key {
        key,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers: Modifiers::NONE,
    };
    r.frame(vec![key(egui::Key::End)]);
    r.frame(vec![key(egui::Key::Backspace); 20]);
    r.frame(vec![Event::Text("0.2".into())]);
    r.frame(vec![Event::Key {
        key: egui::Key::Enter,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers: Modifiers::NONE,
    }]);
    assert_off(&mut r, "TS field", Some(0.2));

    // TS digits: left click on the 100-ms digit = +100 ms; right click on the 1-ms digit = −1 ms.
    let mut r = as_time_rig();
    let sh = r.frame(Vec::new());
    let d = ts_digit_rects(&sh);
    let text: String = d.iter().map(|c| c.0).collect();
    assert_eq!(text, "00:748.500.000", "TS digits");
    r.click(d[3].1.center(), PointerButton::Primary);
    assert_off(&mut r, "TS digit +", Some(0.8485));
    let mut r = as_time_rig();
    let sh = r.frame(Vec::new());
    let d = ts_digit_rects(&sh);
    r.click(d[5].1.center(), PointerButton::Secondary);
    assert_off(&mut r, "TS digit −", Some(0.7475));

    // Slant line (right-drag of 40 px down, 10 px right).
    let mut r = as_time_rig();
    let (a, b) = (pos2(r.x(0.5), r.y(10)), pos2(r.x(0.5) + 10.0, r.y(30)));
    r.drag(a, b, PointerButton::Secondary);
    assert_off(&mut r, "slant", None);

    // More ▾: straighten ◀, Fine, Auto align.
    for what in ["◀", "Fine", "Auto align"] {
        let mut r = as_time_rig();
        let sh = r.frame(Vec::new());
        let more = find_text(&sh, "More ▾").expect("More button");
        r.click(more.center(), PointerButton::Primary);
        let sh = r.frame(Vec::new());
        match what {
            "Fine" => {
                let l = find_text(&sh, "Fine ±0.1 %").expect("Fine label");
                // The slider right of its label: its right part = a positive detune.
                r.click(
                    pos2(l.right() + 8.0 + 80.0, l.center().y),
                    PointerButton::Primary,
                );
            }
            w => {
                let b = find_text(&sh, w).unwrap_or_else(|| panic!("{w} in More"));
                r.click(b.center(), PointerButton::Primary);
            }
        }
        if what == "Auto align" {
            let t0 = Instant::now();
            while r.p.align_job.is_some() {
                r.frames(1);
                assert!(t0.elapsed() < Duration::from_secs(30), "align job");
                std::thread::sleep(Duration::from_millis(5));
            }
            // A keyed record with a 300-sample pattern: the period near 748.5 ms is found
            // (or not): either way As time is off only when TS was set.
            if (r.p.period() / 0.1497 - 5.0).abs() < 1e-12 {
                assert!(r.p.status.is_some(), "Auto align: a status");
                continue;
            }
        }
        assert_off(&mut r, what, None);
    }
}

// ---------------------------------------------------------------------------------- V-6

/// Lut colour of `i` of `pal`.
fn lut(pal: Palette, i: usize) -> Color32 {
    let c = pal.lut()[i];
    Color32::from_rgb(c[0], c[1], c[2])
}

/// V-6: flat rasters (a constant 0, 1, 5, 1e-4, −3) map: finite automatic levels around the
/// value, the value in the middle of the palette, finite strip axis and unit, no new raster
/// job after the strip settled.
#[test]
fn v6_flat_rasters_map_to_the_middle() {
    for c in [0.0f32, 1.0, 5.0, 1e-4, -3.0] {
        let s = sig(vec![c; 20_000], SR);
        let mut r = Rig::new(
            VmwPanel::new(1, &s, 0, Some(0.02), 0.0),
            None,
            VmwMarkers::default(),
        );
        r.settle();
        let ((b, t), auto) = r.p.levels();
        assert!(auto, "{c}");
        assert!(b.is_finite() && t.is_finite() && t > b, "{c}: {b} {t}");
        assert!(
            (0.5 * (b + t) - c).abs() <= c.abs() * 1e-5 + 1e-30,
            "{c}: {b} {t}"
        );
        let mid = r.p.colour_of(c);
        let i = (0..256).find(|&i| lut(Palette::SaVmwRed, i) == mid);
        assert!(
            i.is_some_and(|i| (120..=136).contains(&i)),
            "{c}: index {i:?}"
        );
        let (k, o) = r.p.disp.expect("display unit");
        assert!(k.is_finite() && k > 0.0 && o.is_finite(), "{c}: {k} {o}");
        let ax = r.p.strip.fallback.unwrap();
        assert!(
            ax.lo.is_finite() && ax.hi.is_finite() && ax.hi > ax.lo,
            "{c}: {ax:?}"
        );
        for _ in 0..4 {
            r.settle();
        }
        let key = r.p.raster.as_ref().map(|x| x.key);
        r.frames(4);
        assert!(r.p.job.is_none(), "{c}: no new raster job");
        assert_eq!(r.p.raster.as_ref().map(|x| x.key), key);
    }
}

/// V-6: Hz after the phase detector (an FSK frequency track 1500 ± 250 Hz with a little
/// noise): automatic levels at the quantiles in Hz, the strip's labels in Hz.
#[test]
fn v6_hz_values_after_the_phase_detector() {
    let x: Vec<f32> = (0..40_000)
        .map(|k| {
            let f = if (k / 40) % 2 == 0 { 1750.0 } else { 1250.0 };
            f + ((k * 7919) % 101) as f32 * 0.1 - 5.0
        })
        .collect();
    let s = sig(x, SR);
    let mut r = Rig::new(
        VmwPanel::new(1, &s, 0, Some(0.02), 0.0),
        None,
        VmwMarkers::default(),
    );
    r.settle();
    let ((b, t), auto) = r.p.levels();
    assert!(auto);
    assert!(
        (1240.0..1260.0).contains(&b) && (1740.0..1760.0).contains(&t),
        "{b} {t}"
    );
    assert_eq!(
        r.p.disp.map(|d| d.0),
        Some(1.0),
        "500 Hz spread: 1 unit per Hz"
    );
    // Labels drawn in the strip: numbers in Hz around the levels.
    let sh = r.frame(Vec::new());
    let rr = r.rect();
    let strip_x = rr.right() + ui_kit::BAR;
    let nums: Vec<f64> = texts(&sh)
        .into_iter()
        .filter(|(_, q)| q.left() > strip_x && q.top() >= rr.top() && q.bottom() <= rr.bottom())
        .filter_map(|(t, _)| t.trim().parse::<f64>().ok())
        .collect();
    assert!(
        nums.iter()
            .filter(|v| (1100.0..1900.0).contains(*v))
            .count()
            >= 3,
        "strip labels in Hz: {nums:?}"
    );
    assert!(
        nums.iter().any(|v| (v - f64::from(t)).abs() < 0.5),
        "Top's value label: {nums:?} vs {t}"
    );
}

/// V-6: NaN samples are left out of the levels and the histogram and drawn in the
/// background colour; an all-NaN record settles without levels changing; ±Inf samples are
/// left out too.
#[test]
fn v6_nan_and_inf_samples() {
    let x: Vec<f32> = (0..20_000)
        .map(|k| {
            if (k / 500) % 4 == 1 {
                f32::NAN
            } else if k % 997 == 0 {
                f32::INFINITY
            } else if k % 991 == 0 {
                f32::NEG_INFINITY
            } else if (k / 50) % 2 == 0 {
                0.5
            } else {
                -0.5
            }
        })
        .collect();
    let s = sig(x, SR);
    let mut r = Rig::new(
        VmwPanel::new(1, &s, 0, Some(0.02), 0.0),
        None,
        VmwMarkers::default(),
    );
    r.settle();
    let ((b, t), auto) = r.p.levels();
    assert!(auto && b.is_finite() && t.is_finite(), "{b} {t}");
    assert!((b + 0.5).abs() < 0.01 && (t - 0.5).abs() < 0.01, "{b} {t}");
    let raster = r.p.raster.as_ref().unwrap();
    assert!(raster.values.iter().any(|v| v.is_nan()), "NaN pixels");
    let h = raster.hist.as_ref().unwrap();
    let finite = raster.values.iter().filter(|v| v.is_finite()).count();
    assert_eq!(h.counts.iter().sum::<u32>() as usize, finite);
    assert_eq!(r.p.colour_of(f32::NAN), BACKGROUND);
    // All NaN.
    let s = sig(vec![f32::NAN; 10_000], SR);
    let mut r = Rig::new(
        VmwPanel::new(1, &s, 0, Some(0.02), 0.0),
        None,
        VmwMarkers::default(),
    );
    r.settle();
    let ((b, t), _) = r.p.levels();
    assert!(b.is_finite() && t.is_finite() && t > b, "{b} {t}");
    r.frames(3);
}

/// V-6 / V-9 "values of any magnitude": a raster of ±3e38 (near f32::MAX) still gets finite
/// automatic levels with Bottom < Top, a finite display unit and a finite strip axis.
#[test]
fn v6_extreme_magnitudes_give_finite_levels() {
    for a in [1e30f32, 3e38] {
        let x: Vec<f32> = (0..20_000)
            .map(|k| if (k / 50) % 2 == 0 { a } else { -a })
            .collect();
        let s = sig(x, SR);
        let mut r = Rig::new(
            VmwPanel::new(1, &s, 0, Some(0.02), 0.0),
            None,
            VmwMarkers::default(),
        );
        r.settle();
        let ((b, t), auto) = r.p.levels();
        assert!(auto);
        assert!(
            b.is_finite() && t.is_finite() && t > b,
            "±{a}: levels {b} {t}"
        );
        // +a maps to the top of the palette, −a to the bottom.
        assert_eq!(r.p.colour_of(a), lut(Palette::SaVmwRed, 255), "±{a}");
        assert_eq!(r.p.colour_of(-a), lut(Palette::SaVmwRed, 0), "±{a}");
        let ax = r.p.strip.fallback.unwrap();
        assert!(ax.lo.is_finite() && ax.hi.is_finite(), "±{a}: {ax:?}");
    }
}

/// V-6: Auto button / double-click on the strip bring back the automatic levels after a
/// manual drag; the right-click menu lists the palettes (SA, Grayscale, Viridis, Inferno,
/// Green, SA red, SA violet) and a click on one recolours the raster and is saved in the
/// session.
#[test]
fn v6_auto_double_click_and_palette_menu() {
    let s = keyed(40_000);
    let mut r = Rig::new(
        VmwPanel::new(1, &s, 0, Some(0.05), 0.0),
        None,
        VmwMarkers::default(),
    );
    r.settle();
    let ((b0, t0), _) = r.p.levels();
    let rr = r.rect();
    let left = rr.right() + ui_kit::BAR + color_strip::STRIP_GAP;
    let strip = Rect::from_min_max(pos2(left, rr.top()), pos2(left + r.p.strip_w, rr.bottom()));
    let (top_y, bot_y) = (strip.top() + 18.0 + 6.0 + 4.0, strip.bottom() - 4.0);
    let ax = r.p.strip.fallback.unwrap();
    let (k, o) = r.p.disp.unwrap();
    let to_d = |v: f32| ((f64::from(v) - o) * f64::from(k)) as f32;
    let y = ax.y(to_d(t0), top_y, bot_y);
    r.drag(
        pos2(strip.center().x, y),
        pos2(strip.center().x, y + 40.0),
        PointerButton::Primary,
    );
    let ((_, t1), auto) = r.p.levels();
    assert!(!auto && t1 < t0, "manual after a drag: {t1}");
    // Double-click in the strip's body (away from the lines).
    let p = pos2(strip.center().x, bot_y - 3.0);
    r.time += 1.0;
    r.frame(vec![Event::PointerMoved(p)]);
    for _ in 0..2 {
        r.frame(vec![btn(p, PointerButton::Primary, true, Modifiers::NONE)]);
        r.frame(vec![btn(p, PointerButton::Primary, false, Modifiers::NONE)]);
    }
    r.frames(2);
    let ((b2, t2), auto) = r.p.levels();
    assert!(auto, "double-click: automatic levels");
    assert!(
        (b2 - b0).abs() < 1e-6 && (t2 - t0).abs() < 1e-6,
        "{b2} {t2}"
    );
    // Palette menu.
    r.click(
        pos2(strip.center().x, strip.center().y),
        PointerButton::Secondary,
    );
    let sh = r.frame(Vec::new());
    for name in [
        "SA",
        "Grayscale",
        "Viridis",
        "Inferno",
        "Green",
        "SA red",
        "SA violet",
    ] {
        assert!(find_text(&sh, name).is_some(), "palette {name} in the menu");
    }
    let at = find_text(&sh, "Inferno").unwrap();
    r.click(at.center(), PointerButton::Primary);
    r.frames(2);
    assert_eq!(r.p.palette(), Palette::Inferno);
    let ((b, t), _) = r.p.levels();
    assert_eq!(r.p.colour_of(t), lut(Palette::Inferno, 255));
    assert_eq!(r.p.colour_of(b), lut(Palette::Inferno, 0));
    assert_eq!(
        r.p.tex_key.map(|k| k.3),
        Some(Palette::Inferno),
        "raster recoloured"
    );
    assert_eq!(r.p.session_state().palette, Some(Palette::Inferno));
    assert_eq!(
        r.p.session_state().levels,
        None,
        "automatic: no levels saved"
    );
    // V-14: a palette chosen in the menu overrides SA's default, whatever the units.
    assert_eq!(r.p.session_state().palette_default, Some(false));
    r.p.set_hz_units(true);
    assert_eq!(r.p.palette(), Palette::Inferno, "the user's choice is kept");
}

/// V-14: re-selecting the palette already shown (SA violet on a Hz source) in the strip menu
/// is a choice too: it stays when the units change and is saved as chosen.
#[test]
fn v14_reselecting_the_default_palette_is_a_choice() {
    let s = keyed(40_000);
    let mut p = VmwPanel::new(1, &s, 0, Some(0.05), 0.0);
    p.set_hz_units(true);
    let mut r = Rig::new(p, None, VmwMarkers::default());
    r.settle();
    assert_eq!(r.p.palette(), Palette::SaVmwPhase);
    assert_eq!(r.p.session_state().palette_default, Some(true));
    let rr = r.rect();
    let left = rr.right() + ui_kit::BAR + color_strip::STRIP_GAP;
    let strip = Rect::from_min_max(pos2(left, rr.top()), pos2(left + r.p.strip_w, rr.bottom()));
    r.click(strip.center(), PointerButton::Secondary);
    let sh = r.frame(Vec::new());
    let at = find_text(&sh, "SA violet").expect("SA violet in the menu");
    r.click(at.center(), PointerButton::Primary);
    r.frames(2);
    assert_eq!(r.p.palette(), Palette::SaVmwPhase);
    assert_eq!(r.p.session_state().palette_default, Some(false));
    r.p.set_hz_units(false);
    assert_eq!(r.p.palette(), Palette::SaVmwPhase, "the choice is kept");
}

/// Sessions: bad values are ignored or clamped (levels reversed / NaN → automatic, mult 0 →
/// 1, mult 5000 → 1000, a NaN line time keeps the panel's TS), strobe and Y scale stay in
/// their ranges (V-2 1…1000, V-3 1…10).
#[test]
fn session_bad_values() {
    let s = keyed(16_000);
    let base = VmwPanel::new(1, &s, 0, Some(0.05), 0.0).session_state();
    for (levels, mult, want_mult) in [
        (Some((2.0f32, 1.0f32)), 0u32, 1u32),
        (Some((f32::NAN, 1.0)), 5000, MAX_MULT),
        (Some((0.0, f32::INFINITY)), 7, 7),
    ] {
        let mut p = VmwPanel::new(2, &s, 0, Some(0.05), 0.0);
        p.restore_session(&VmwState {
            t0: f64::NAN,
            levels,
            mult,
            palette: Some(Palette::Green),
            palette_default: Some(false),
            ..base
        });
        assert!(p.levels().1, "{levels:?}: automatic");
        assert_eq!(p.as_time().1, want_mult);
        assert_eq!(p.period(), 0.05, "NaN t0 ignored");
        assert_eq!(p.palette(), Palette::Green);
    }
    // Out-of-range strobe and Y scale from a hand-edited session.
    let mut p = VmwPanel::new(3, &s, 0, Some(0.05), 0.0);
    p.restore_session(&VmwState {
        step: 5000,
        row_px: 500,
        ..base
    });
    assert!(p.step() <= 1000, "strobe step {} > 1000", p.step());
    assert!(p.row_px <= 10, "Y scale {} > 10", p.row_px);
}

// ------------------------------------------------------------------------------ keep list

/// Keep list: Y scale N = N pixels per row (rows = raster height / N); strobe step k: row r
/// starts at start + r·k·TS.
#[test]
fn y_scale_and_strobe_rows() {
    let s = keyed(400_000);
    let mut r = Rig::new(
        VmwPanel::new(1, &s, 0, Some(0.025), 0.3),
        None,
        VmwMarkers::default(),
    );
    for (n, k) in [(1u32, 1u32), (2, 64), (10, 1000), (4, 3)] {
        r.p.apply_kv("rows", &n.to_string());
        r.p.apply_kv("step", &k.to_string());
        r.settle();
        let key = r.p.raster.as_ref().unwrap().key;
        let h = r.rect().height();
        assert_eq!(key.rows, ((h / n as f32) as usize).max(1), "Y scale {n}");
        assert_eq!(key.step, k);
        let t = r.p.time_at(pos2(r.x(0.0), r.y(3)), r.rect());
        assert!(
            (t - (0.3 + 3.0 * f64::from(k) * 0.025)).abs() < 1e-9,
            "{n}/{k}: {t}"
        );
    }
}

/// Keep list golden (V-4): a feature repeating every 25 ms viewed with TS 1 % too long
/// slants; a right-drag along it corrects TS to 25 ms within 2e-4 relative.
#[test]
fn slant_correction_golden() {
    let p_n = 200usize;
    let x: Vec<f32> = (0..200_000)
        .map(|k| if k % p_n < 6 { 1.0 } else { 0.0 })
        .collect();
    let s = sig(x, SR);
    let ts = 0.025 * 1.01;
    // Row 0 starts 0.2 TS before a pulse: the pulse is at column ≈ 0.2 and moves left.
    let start = 0.1 - 0.2 * ts;
    let mut r = Rig::new(
        VmwPanel::new(1, &s, 0, Some(ts), start),
        None,
        VmwMarkers::default(),
    );
    r.settle();
    // Columns of the pulse in two rows from the raster itself.
    let peak = |r: &Rig, row: usize| {
        let ras = r.p.raster.as_ref().unwrap();
        let w = ras.key.width;
        let v = &ras.values[row * w..(row + 1) * w];
        let i = (0..w).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap();
        // The pulse's first column (the left edge): first column above half.
        let first = (0..w).find(|&c| v[c] > 0.5).unwrap_or(i);
        (first as f64 + 0.5) / w as f64
    };
    let (c0, c1) = (peak(&r, 0), peak(&r, 15));
    assert!(c1 < c0, "slants left: {c0} → {c1}");
    let (a, b) = (pos2(r.x(c0), r.y(0)), pos2(r.x(c1), r.y(15)));
    r.drag(a, b, PointerButton::Secondary);
    let got = r.p.period();
    let err = (got / 0.025 - 1.0).abs();
    println!("slant: TS {:.9} ms, relative error {err:.2e}", got * 1000.0);
    assert!(err < 2e-4, "TS {got} (rel. error {err})");
    assert!(
        r.p.status
            .as_deref()
            .is_some_and(|s| s.starts_with("Slant"))
    );
}

/// S4285-like frames: ±1 chips at 2400 Bd, 256-symbol frames (= 106.6667 ms) that start with
/// the same 80-symbol sync, the other 176 symbols random; `secs` long at 8 kHz.
fn s4285_frames(secs: f64) -> Signal {
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let sync: Vec<f32> = (0..80)
        .map(|_| if rnd() & 1 == 0 { 1.0 } else { -1.0 })
        .collect();
    let n_sym = (secs * 2400.0) as usize + 1;
    let syms: Vec<f32> = (0..n_sym)
        .map(|k| {
            if k % 256 < 80 {
                sync[k % 256]
            } else if rnd() & 1 == 0 {
                1.0
            } else {
                -1.0
            }
        })
        .collect();
    let n = (secs * SR) as usize;
    let x: Vec<f32> = (0..n)
        .map(|i| syms[((i as f64 * 2400.0 / SR) as usize).min(n_sym - 1)])
        .collect();
    sig(x, SR)
}

/// Frame period of [`s4285_frames`], s.
const S4285_T: f64 = 256.0 / 2400.0;

/// Run Auto align on `p` (As time on before) and wait for it.
fn align(p: VmwPanel, dt: f64) -> Rig {
    let mut r = Rig::new(p, Some(dt), VmwMarkers::default());
    r.settle();
    assert!(r.p.as_time().0);
    r.p.apply_kv("align", "1");
    let t0 = Instant::now();
    while r.p.align_job.is_some() || r.p.src_job.is_some() {
        r.frames(1);
        assert!(t0.elapsed() < Duration::from_secs(60), "align job");
        std::thread::sleep(Duration::from_millis(5));
    }
    r.frames(2);
    r
}

/// Keep list golden: Auto align on S4285-like frames (sync 80 of 256 symbols) from TS = 105 ms
/// (1.6 % off) and from 108 ms measures 106.6667 ms within 1e-5 relative and switches As time
/// off.
#[test]
fn auto_align_golden() {
    let s = s4285_frames(10.0);
    for t in [0.105, 0.108] {
        let mut p = VmwPanel::new(1, &s, 0, Some(t), 0.0);
        p.set_as_time(true, Some(t));
        let r = align(p, t);
        let got = r.p.period();
        let err = (got / S4285_T - 1.0).abs();
        println!(
            "auto align from {t}: TS {:.6} ms, relative error {err:.2e} ({:?})",
            got * 1000.0,
            r.p.status
        );
        assert!(err < 1e-5, "from {t}: {got}");
        assert!(!r.p.as_time().0, "Auto align switches As time off");
    }
}

/// Auto align on a purely periodic signal (the same 106.667-ms line repeated: 40 harmonics,
/// a "fax-like periodic image") from 105 ms: the period is the strongest structure there is,
/// yet the significance test (baseline at 0.3…0.7 T, which for a periodic waveform is not
/// noise) rejects it.
#[test]
fn auto_align_on_a_purely_periodic_signal() {
    let p_s = 0.106_667;
    let f0 = 1.0 / p_s;
    let tones: Vec<(f64, f64, f64)> = (1..=40)
        .map(|h| {
            let h = f64::from(h);
            (
                h * f0,
                0.02 / h.sqrt(),
                (h * 2.399).rem_euclid(std::f64::consts::TAU),
            )
        })
        .collect();
    let s = Signal::new(sa_gen::multitone(SR, 80_000, &tones), SR, "periodic");
    let mut p = VmwPanel::new(1, &s, 0, Some(0.105), 0.0);
    p.set_as_time(true, Some(0.105));
    let r = align(p, 0.105);
    let got = r.p.period();
    println!(
        "auto align (periodic): TS {:.6} ms ({:?})",
        got * 1000.0,
        r.p.status
    );
    assert!((got / p_s - 1.0).abs() < 1e-5, "TS {got}: {:?}", r.p.status);
}

/// V-7 Info overlay golden: dT = 149.7 ms, TS = 5 dT → `dT = 00:149.700.000`, `S = 6.68…`,
/// `TSs = 1.33…`, `TS = 5 × dT`; I/Q records name the component.
#[test]
fn info_overlay_values() {
    let dt = 0.1497;
    let s = keyed(480_000);
    let mut p = VmwPanel::new(1, &s, 0, Some(multiple_period(dt, 5)), 0.0);
    p.set_as_time(true, Some(dt));
    let info = p.info_text(Some(dt));
    assert_eq!(info[0], "dT = 00:149.700.000");
    let num = |l: &str, pre: &str| -> f64 {
        let v = l.strip_prefix(pre).unwrap();
        v.split_whitespace().next().unwrap().parse().unwrap()
    };
    assert!((num(&info[1], "S = ") - 1.0 / dt).abs() < 1e-3, "{info:?}");
    assert!(
        (num(&info[2], "TSs = ") - 1.0 / (5.0 * dt)).abs() < 1e-5,
        "{info:?}"
    );
    assert!(info.contains(&"TS = 5 × dT".to_string()), "{info:?}");
    let z: Vec<sa_core::Complex32> = (0..8000)
        .map(|k| sa_core::Complex32::new((k as f32 * 0.1).cos(), (k as f32 * 0.1).sin()))
        .collect();
    let iq = Signal::new(sa_core::Samples::Complex(z.into()), SR, "iq");
    let p = VmwPanel::new(2, &iq, 2, Some(0.02), 0.0);
    assert!(p.info_text(None).contains(&"of |z|".to_string()));
    assert_eq!(p.info_text(None)[0], "dT = 0");
}

/// Keep list: the bottom scroll bar / wheel take row 0 to the last row of the record and no
/// further; there the first row has values and the rows after it are past the end (NaN);
/// the right arrow of the bar steps forward; back to 0 at the other end.
#[test]
fn scroll_to_the_end_of_the_record() {
    let s = keyed(80_000); // 10 s
    let ts = 0.025;
    let mut r = Rig::new(
        VmwPanel::new(1, &s, 0, Some(ts), 0.0),
        None,
        VmwMarkers::default(),
    );
    r.settle();
    let c = r.rect().center();
    let wheel = |dy: f32| {
        vec![
            Event::PointerMoved(c),
            Event::MouseWheel {
                unit: egui::MouseWheelUnit::Point,
                delta: vec2(0.0, dy),
                phase: egui::TouchPhase::Move,
                source: egui::MouseWheelSource::Unknown,
                modifiers: Modifiers::NONE,
            },
        ]
    };
    let mut guard = 0;
    while (r.p.start() - (10.0 - ts)).abs() > 1e-9 {
        r.frame(wheel(-5000.0));
        r.frames(10);
        guard += 1;
        assert!(guard < 50, "wheel never reaches the end: {}", r.p.start());
    }
    r.frames(5);
    assert!(
        (r.p.start() - (10.0 - ts)).abs() < 1e-9,
        "row 0 = the last row: {}",
        r.p.start()
    );
    r.settle();
    let ras = r.p.raster.as_ref().unwrap();
    let w = ras.key.width;
    assert!(
        ras.values[..w / 2].iter().all(|v| v.is_finite()),
        "last row drawn"
    );
    assert!(
        ras.values[2 * w..3 * w].iter().all(|v| v.is_nan()),
        "past the end"
    );
    // Back to the start with the wheel.
    let mut guard = 0;
    while r.p.start() > 0.0 {
        r.frame(wheel(5000.0));
        r.frames(10);
        guard += 1;
        assert!(guard < 50, "wheel never reaches 0: {}", r.p.start());
    }
    assert_eq!(r.p.start(), 0.0);
    // The bottom bar's right arrow steps forward (under the X scale, V-10).
    let rr = r.rect();
    r.click(
        pos2(
            rr.right() - ui_kit::BAR / 2.0,
            rr.bottom() + crate::scales::AXIS_H + ui_kit::BAR / 2.0,
        ),
        PointerButton::Primary,
    );
    assert!(r.p.start() > 0.0, "the arrow moves row 0");
}

/// V-5: large records — 16 M samples at 8 kHz (33 min) and at 100 MHz (0.16 s): rasters at
/// the start, in the middle and at the last row, strobe 1 and 1000, each within 30 s, no
/// errors; As time on 100 MHz is capped at 1000 ×.
#[test]
fn v5_large_records() {
    for (sr, ts) in [(8000.0, 0.1), (100e6, 1e-6)] {
        let n = 16 << 20;
        let x: Vec<f32> = (0..n)
            .map(|k| if (k / 37) % 3 == 0 { 1.0 } else { -1.0 })
            .collect();
        let s = sig(x, sr);
        let dur = n as f64 / sr;
        let mut r = Rig::new(
            VmwPanel::new(1, &s, 0, Some(ts), 0.0),
            None,
            VmwMarkers::default(),
        );
        for (start, step) in [(0.0, 1u32), (dur / 2.0, 1000), (dur - ts, 1)] {
            r.p.apply_kv("start", &start.to_string());
            r.p.apply_kv("step", &step.to_string());
            let t0 = Instant::now();
            r.settle();
            let ras = r.p.raster.as_ref().unwrap();
            let w = ras.key.width;
            println!(
                "V-5 sr {sr}: start {start} step {step}: {:.0} ms ({}×{})",
                t0.elapsed().as_secs_f64() * 1000.0,
                w,
                ras.key.rows
            );
            // Row 0 (the last row of the record ends at its last sample: the last pixel may
            // be past it).
            assert!(
                ras.values[..w * 9 / 10].iter().all(|v| v.is_finite()),
                "row 0 drawn"
            );
        }
        // As time from TS = 10 000 × dT: capped at 1000 × (record ≥ 1000 dT).
        r.p.apply_kv("period", &(ts * 1e7).to_string());
        r.p.set_as_time(true, Some(ts));
        assert_eq!(r.p.as_time(), (true, MAX_MULT));
    }
}
