//! V-15 tester suite (VMW panel level): golden edge positions for N samples per line (N = 1,
//! 2, 3, 7, 64 and non-integer), the 4 pt snap threshold, As time stepping (no drift over
//! 1000 steps, the left-edge anchor), `step_mult` limits, locked-marker drags and the edges in
//! zoomed / merged / strobed views (V-10 … V-13).
//!
//! Hand-computed expectations: a ▼ snapped to the left edge of the full-line view lands at
//! `start + n·TS` (the nearest line start), to the right edge at `start + (m + 1)·TS` where
//! `m` is the line of the other marker; in a zoomed view `(x0, xs)` the left edge is column
//! `frac(x0)`, the right edge column `frac(x0 + xs)` (one line after the other's line start
//! when that is 0).

use super::*;
use eframe::egui::{Event, Modifiers, PointerButton, Pos2, RawInput, Rect, Shape, pos2, vec2};
use std::time::{Duration, Instant};

/// Sample rate of the Baudot recording in SA's video.
const SR_B: f64 = 2366.0;
/// TS typed in the video (s).
const TS_B: f64 = 0.149_735_513;

struct Rig {
    ctx: egui::Context,
    time: f64,
    p: VmwPanel,
    marks: VmwMarkers,
    sr: f64,
}

fn flatten(s: &Shape, out: &mut Vec<Shape>) {
    match s {
        Shape::Vec(v) => v.iter().for_each(|s| flatten(s, out)),
        s => out.push(s.clone()),
    }
}

fn btn(pos: Pos2, pressed: bool) -> Event {
    Event::PointerButton {
        pos,
        button: PointerButton::Primary,
        pressed,
        modifiers: Modifiers::NONE,
    }
}

/// The document's markers from refined positions (samples), as the WF passes them.
fn marks_at(a: f64, b: f64, locked: Option<usize>) -> VmwMarkers {
    let (a, b) = (a.min(b), a.max(b));
    VmwMarkers {
        span: Some((a, b)),
        samples: Some((a.round() as usize, b.round() as usize)),
        locked,
    }
}

/// A ±1 keyed signal (bits of 40 samples), `n` samples at `sr`.
fn keyed(n: usize, sr: f64) -> Signal {
    let x: Vec<f32> = (0..n)
        .map(|k| if (k / 40) % 3 == 0 { 1.0 } else { -1.0 })
        .collect();
    Signal::new(x.into(), sr, "keyed")
}

impl Rig {
    /// A panel on `n` samples at `sr`, TS = `ts`, row 0 at `start`.
    fn new(sr: f64, n: usize, ts: f64, start: f64, marks: VmwMarkers) -> Rig {
        let mut p = VmwPanel::new(1, &keyed(n, sr), 0, Some(ts), start);
        p.set_period(ts);
        let ctx = egui::Context::default();
        crate::tour::set_active(&ctx, true);
        let mut r = Rig {
            ctx,
            time: 0.0,
            p,
            marks,
            sr,
        };
        r.settle();
        r
    }

    /// The Baudot rig of the video: 60 s at 2366 Hz, TS = 149.735513 ms.
    fn baudot(start: f64, marks: VmwMarkers) -> Rig {
        Rig::new(SR_B, (60.0 * SR_B) as usize, TS_B, start, marks)
    }

    fn dt(&self) -> Option<f64> {
        self.marks
            .span
            .map(|(a, b)| (b - a) / self.sr)
            .filter(|d| *d > 0.0)
    }

    fn frame(&mut self, events: Vec<Event>) -> Vec<Shape> {
        self.time += 0.05;
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1400.0, 900.0))),
            time: Some(self.time),
            events,
            ..Default::default()
        };
        let dt = self.dt();
        let (p, marks) = (&mut self.p, self.marks);
        let mut o = VmwOut::default();
        let out = self.ctx.run_ui(input, |ui| {
            o = p.ui(ui, dt, marks, true);
        });
        if let Some((a, b)) = o.markers {
            let (pa, pb) = o.marker_pos.unwrap_or((a as f64, b as f64));
            assert_eq!(pa.round() as usize, a.min(self.p.len), "{pa} vs {a}");
            assert_eq!(pb.round() as usize, b.min(self.p.len), "{pb} vs {b}");
            self.marks = marks_at(pa, pb, self.marks.locked);
        }
        let mut v = Vec::new();
        for c in &out.shapes {
            flatten(&c.shape, &mut v);
        }
        out.drop_without_applying_deltas();
        v
    }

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
                break;
            }
            assert!(t0.elapsed() < Duration::from_secs(30), "raster job");
            std::thread::sleep(Duration::from_millis(2));
        }
        self.frame(Vec::new());
    }

    fn drag(&mut self, a: Pos2, z: Pos2) {
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(a)]);
        self.frame(vec![btn(a, true)]);
        for k in 1..=6 {
            self.frame(vec![Event::PointerMoved(a + (z - a) * (k as f32 / 6.0))]);
        }
        self.frame(vec![btn(z, false)]);
        self.frame(Vec::new());
    }

    fn click(&mut self, p: Pos2) {
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(p)]);
        self.frame(vec![btn(p, true)]);
        self.frame(vec![btn(p, false)]);
        self.frame(Vec::new());
    }

    fn rect(&self) -> Rect {
        self.p.raster_rect()
    }

    fn band(&self) -> f32 {
        self.rect().top() + 4.0
    }

    /// x of the view column `u` (lines) in the current X view.
    fn xu(&self, u: f64) -> f32 {
        let r = self.rect();
        let (x0, xs) = self.p.xv;
        r.left() + ((u - x0) / xs * f64::from(r.width())) as f32
    }

    fn triangles(&mut self) -> Vec<f32> {
        let top = self.rect().top();
        let mut v: Vec<f32> = self
            .frame(Vec::new())
            .iter()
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
            .collect();
        v.sort_by(f32::total_cmp);
        v
    }

    fn span(&self) -> (f64, f64) {
        self.marks.span.expect("markers")
    }

    fn col(&self, pos: f64) -> f64 {
        marker_column(pos / self.sr, self.p.start(), self.p.period())
    }

    /// Drag the earlier ▼ `left_off` pt right of the left edge, then the later ▼ `right_off`
    /// pt left of the right edge (full-line view).
    fn drag_to_edges(&mut self, left_off: f32, right_off: f32) {
        let (a, b) = self.span();
        let (xa, xb) = (self.xu(self.col(a)), self.xu(self.col(b)));
        let band = self.band();
        let left = self.rect().left();
        self.drag(pos2(xa, band), pos2(left + left_off, band));
        let right = self.rect().right();
        self.drag(pos2(xb, band), pos2(right - right_off, band));
    }
}

fn assert_tri(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: ▼ at {got:?}, want {want:?}");
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() < 0.5, "{what}: ▼ at {got:?}, want {want:?}");
    }
}

// ---------------------------------------------------------------- golden: columns 0 and N

/// `move_target` called directly with a hand-made drag: the left / right edge positions for
/// TS = N samples (N = 1, 2, 3, 7, 64; 2.5, 7.3, 64.37 samples per line), row 0 on a sample
/// and between samples, the other marker at the start of line m = 0, 1, 5. Expected: left
/// edge = start + n·TS (n = the nearest line), right edge = start + (m + 1)·TS, dT = TS to
/// 1e-12 s (target 1e-9).
#[test]
fn v15t_move_target_columns_0_and_n_golden() {
    let sr = 1000.0;
    let sig = keyed(20_000, sr);
    let rect = Rect::from_min_size(pos2(100.0, 50.0), vec2(800.0, 400.0));
    let mut worst: f64 = 0.0;
    for n_spl in [1.0, 2.0, 3.0, 7.0, 64.0, 2.5, 7.3, 64.37] {
        let ts = n_spl / sr;
        for start in [0.25, 0.25 + 0.37 / sr] {
            let mut p = VmwPanel::new(1, &sig, 0, Some(0.1), start);
            p.set_period(ts);
            let d = MarkDrag {
                press_x: rect.center().x,
                kind: DragKind::NewPair { orig: 0.0 },
                ts,
                width: rect.width(),
                xspan: 1.0,
            };
            for m in [0.0, 1.0, 5.0] {
                // Left edge: the ▼ released within 4 pt of it, raw = a time 0.01 TS into line
                // m (the pointer moved it there); the nearest line start is line m.
                let raw = (start + (m + 0.01) * ts) * sr;
                for dx in [-4.0f32, -3.0, 0.0, 2.5, 4.0] {
                    let pos = p.move_target(&d, raw, rect.left() + dx, 0.0, rect);
                    // at_edge moves the ▼ by (left − x) / width × TS: within 4 pt of 800 pt
                    // that is < 0.006 TS, so the nearest line is still m.
                    let want = start + m * ts;
                    let err = (pos / sr - want).abs();
                    worst = worst.max(err);
                    assert!(
                        err < 1e-12,
                        "N {n_spl}, start {start}, m {m}, dx {dx}: left {} vs {want}",
                        pos / sr
                    );
                    assert_eq!(marker_column(pos / sr, start, ts), 0.0, "column 0");
                }
                // Right edge: the other marker at the start of line m.
                let other = (start + m * ts) * sr;
                for dx in [-4.0f32, -1.0, 0.0, 3.0, 4.0] {
                    let pos =
                        p.move_target(&d, other + 0.9 * n_spl, rect.right() + dx, other, rect);
                    let dt = (pos - other) / sr;
                    let err = (dt - ts).abs();
                    worst = worst.max(err);
                    assert!(
                        err < 1e-12,
                        "N {n_spl}, start {start}, m {m}, dx {dx}: dT {dt} vs TS {ts}"
                    );
                    assert_eq!(
                        pair_columns(other / sr, pos / sr, start, ts),
                        (0.0, (1.0, true)),
                        "drawn on both edges"
                    );
                }
                // The other marker inside its line (0.4): the right edge is the end of that
                // line, dT = 0.6 TS.
                let other = (start + (m + 0.4) * ts) * sr;
                let pos = p.move_target(&d, other + 0.5 * n_spl, rect.right() - 1.0, other, rect);
                assert!(
                    (pos / sr - (start + (m + 1.0) * ts)).abs() < 1e-12,
                    "N {n_spl}, m {m}: the end of the other's line"
                );
            }
        }
    }
    println!("v15t golden move_target: worst |error| {worst:e} s (target 1e-9 s)");
}

/// V-15 golden through the UI: N samples per line (N = 1, 2, 3, 7, 64, 7.3, 64.37) at 1 kHz,
/// row 0 at 0.25 s (+ 0.37 sample for the non-integer cases), markers at columns 0.3 / 0.6
/// (sub-sample for N < 4), both ▼ dragged 2 pt inside the edges: the earlier one at the row
/// start exactly, dT = TS to 1e-9 s, ▼ drawn on both edges.
#[test]
fn v15t_drag_to_columns_0_and_n_for_n_samples_per_line() {
    let sr = 1000.0;
    let mut report = Vec::new();
    for (n_spl, off) in [
        (1.0, 0.0),
        (2.0, 0.0),
        (3.0, 0.0),
        (7.0, 0.0),
        (64.0, 0.0),
        (7.3, 0.37),
        (64.37, 0.37),
    ] {
        let ts = n_spl / sr;
        let start = 0.25 + off / sr;
        let s = (start + 0.3 * ts) * sr;
        let e = (start + 0.6 * ts) * sr;
        let mut r = Rig::new(sr, 4000, ts, start, marks_at(s, e, None));
        assert!(
            (r.p.period() - ts).abs() < 1e-18,
            "TS kept: {}",
            r.p.period()
        );
        r.drag_to_edges(2.0, 2.0);
        let (a, b) = r.span();
        let what = format!("N {n_spl}");
        assert!(
            (a / sr - start).abs() < 1e-12,
            "{what}: left at the row start: {} vs {start}",
            a / sr
        );
        let dt = r.dt().expect("dT");
        assert!((dt - ts).abs() < 1e-9, "{what}: dT {dt} vs TS {ts}");
        report.push((n_spl, (dt - ts).abs()));
        let rect = r.rect();
        assert_tri(&r.triangles(), &[rect.left(), rect.right()], &what);
        // dT = TS in the right marker's position: b − a = N samples.
        assert!(((b - a) - n_spl).abs() < 1e-9, "{what}: {} samples", b - a);
    }
    println!("v15t dT − TS per N samples/line: {report:?}");
}

// ---------------------------------------------------------------- snap threshold

/// The 4 pt threshold, exactly: `move_target` snaps at 4.0 pt inside an edge (inclusive) and
/// not at 4.0 + 1/64 pt inside (then the raw position on its sample, as moved by the
/// pointer); on or past an edge it stops on the edge (far past: `v15_drag_past_an_edge_stops_on_it`, where `raw` moves with the pointer); both edges.
#[test]
fn v15t_snap_threshold_exact() {
    let sr = SR_B;
    let sig = keyed(60 * 2366, sr);
    let rect = Rect::from_min_size(pos2(100.0, 50.0), vec2(800.0, 400.0));
    let start = 0.5;
    let mut p = VmwPanel::new(1, &sig, 0, Some(TS_B), start);
    p.set_period(TS_B);
    let d = MarkDrag {
        press_x: 500.0,
        kind: DragKind::NewPair { orig: 0.0 },
        ts: TS_B,
        width: rect.width(),
        xspan: 1.0,
    };
    let other = start * sr;
    let raw = (start + 0.002 * TS_B) * sr + 0.3;
    let eps = 1.0 / 64.0;
    for (x, snap) in [
        (rect.left() + SNAP_EDGE, true),
        (rect.left() - SNAP_EDGE, true),
        (rect.left() + SNAP_EDGE + eps, false),
        (rect.left() - SNAP_EDGE - eps, true),
    ] {
        let pos = p.move_target(&d, raw, x, other, rect);
        if snap {
            assert!((pos / sr - start).abs() < 1e-12, "x {x}: snapped {pos}");
        } else {
            assert_eq!(pos, raw.round(), "x {x}: the raw position on its sample");
        }
    }
    let raw = (start + 0.998 * TS_B) * sr + 0.3;
    for (x, snap) in [
        (rect.right() - SNAP_EDGE, true),
        (rect.right() + SNAP_EDGE, true),
        (rect.right() - SNAP_EDGE - eps, false),
        (rect.right() + SNAP_EDGE + eps, true),
    ] {
        let pos = p.move_target(&d, raw, x, other, rect);
        if snap {
            assert!(((pos - other) / sr - TS_B).abs() < 1e-12, "x {x}: {pos}");
        } else {
            assert_eq!(pos, raw.round(), "x {x}: the raw position on its sample");
        }
    }
    assert_eq!(SNAP_EDGE, 4.0, "the requirement's 4 pt");
}

/// The threshold through the UI: released 3.75 pt inside an edge the ▼ snaps (exact line
/// position, a fraction), 4.25 pt inside it stays on the sample under it (moved by
/// dx / width × TS).
#[test]
fn v15t_snap_threshold_ui_just_inside_and_outside() {
    let start = 0.5;
    for (off, snap) in [(3.75f32, true), (4.25, false)] {
        let s = ((start + 0.3 * TS_B) * SR_B).round();
        let e = ((start + 0.6 * TS_B) * SR_B).round();
        let mut r = Rig::baudot(start, marks_at(s, e, None));
        let rect = r.rect();
        let band = r.band();
        let xa = r.xu(r.col(s));
        r.drag(pos2(xa, band), pos2(rect.left() + off, band));
        let (na, nb) = r.span();
        assert_eq!(nb, e, "{off}: the other marker stays");
        if snap {
            assert!((na / SR_B - start).abs() < 1e-12, "{off}: snapped {na}");
        } else {
            assert_eq!(na.fract(), 0.0, "{off}: on a sample ({na})");
            let want =
                s + f64::from(rect.left() + off - xa) / f64::from(rect.width()) * TS_B * SR_B;
            assert!((na - want).abs() <= 0.5 + 1e-6, "{off}: {na} vs {want}");
            assert!(na > start * SR_B, "{off}: not on the edge");
        }
        let xb = r.xu(r.col(nb));
        r.drag(pos2(xb, band), pos2(rect.right() - off, band));
        let (sa, sb) = r.span();
        if snap {
            assert!(
                ((sb - sa) / SR_B - TS_B).abs() < 1e-9,
                "{off}: dT = TS, {}",
                (sb - sa) / SR_B
            );
        } else {
            assert_eq!(sb.fract(), 0.0, "{off}: on a sample");
            let want =
                e + f64::from(rect.right() - off - xb) / f64::from(rect.width()) * TS_B * SR_B;
            assert!((sb - want).abs() <= 0.5 + 1e-6, "{off}: {sb} vs {want}");
        }
    }
}

// ---------------------------------------------------------------- As time

/// A panel with dT = TS (the markers on both edges at row `row` of a raster from `start`),
/// As time on at N = 1; `pair_start` as `ui` sets it.
fn as_time_panel(start: f64, row: f64) -> (VmwPanel, f64, f64) {
    let sig = keyed((60.0 * SR_B) as usize, SR_B);
    let mut p = VmwPanel::new(1, &sig, 0, Some(TS_B), start);
    p.set_period(TS_B);
    let s = start + row * TS_B;
    p.pair_start = Some(s);
    p.as_time = true;
    p.mult = 1;
    (p, s, TS_B)
}

/// 1000 As time steps, › 500 times then ‹ 500 times (max = 400: the top is held), and a
/// seeded random walk of 1000 clicks: TS = N × dT exactly at every step, the earlier marker
/// stays on column 0 (and the later one, dT after it, on column 1 / N), row 0 moves only
/// forward and by less than one new line; with the marker in row 0 row 0 never moves (the
/// start returns bit-exactly).
#[test]
fn v15t_as_time_1000_steps_no_drift() {
    for row in [0.0, 1.0, 3.0, 17.0] {
        let start = 0.5;
        let (mut p, s, dt) = as_time_panel(start, row);
        let max = max_multiple(dt, p.len as f64 / p.sr);
        assert_eq!(max, 400, "60 s / 149.7 ms");
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut clicks: Vec<bool> = (0..1000).map(|k| k < 500).collect();
        clicks.extend((0..1000).map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed & 1 == 1
        }));
        let mut n_seen = std::collections::BTreeSet::new();
        for (k, up) in clicks.into_iter().enumerate() {
            let before = p.start_s;
            p.step_as_time(up, dt);
            let n = p.mult;
            n_seen.insert(n);
            let ts = p.period();
            assert_eq!(ts, dt * f64::from(n), "step {k}: TS = N × dT exactly");
            let what = format!("row {row}, step {k}, N {n}");
            assert_eq!(marker_column(s, p.start_s, ts), 0.0, "{what}: column 0");
            let (cs, (ce, edge)) = pair_columns(s, s + dt, p.start_s, ts);
            assert_eq!(cs, 0.0, "{what}");
            if n == 1 {
                assert!(edge && ce == 1.0, "{what}: right edge");
            } else {
                assert!(
                    (ce - 1.0 / f64::from(n)).abs() < 1e-9,
                    "{what}: column {ce}"
                );
            }
            assert!(p.start_s >= before - 1e-12, "{what}: row 0 moved back");
            assert!(p.start_s - before < ts, "{what}: by less than a line");
            assert!(p.start_s <= s + 1e-12, "{what}: row 0 after the marker");
            if row == 0.0 {
                assert_eq!(p.start_s.to_bits(), start.to_bits(), "{what}: row 0 fixed");
            }
        }
        assert!(n_seen.contains(&400) && n_seen.contains(&1), "{n_seen:?}");
        // Back to N = 1: TS = dT exactly, the markers on both edges again.
        while p.mult > 1 {
            p.step_as_time(false, dt);
        }
        assert_eq!(p.period(), dt);
        assert_eq!(
            pair_columns(s, s + dt, p.start_s, p.period()),
            (0.0, (1.0, true))
        );
        // Row 0 is still a whole number of TS lines before the marker.
        let j = (s - p.start_s) / dt;
        assert!((j - j.round()).abs() < 1e-9, "row {row}: {j} lines");
        println!(
            "v15t As time, marker in row {row}: start {start} → {} after 2000 clicks ({} lines \
             before the marker)",
            p.start_s,
            j.round()
        );
    }
}

/// Through the UI: › 11 times (N = 1 … 12) and ‹ 11 times back, the ▼ at the left edge and
/// width / N at every step, the start of row 0 unchanged (marker in row 0), TS = N × dT, and
/// Info's `TS = N × dT` line.
#[test]
fn v15t_as_time_arrows_up_and_back_ui() {
    let start = 0.5;
    let s = start * SR_B;
    let e = s + TS_B * SR_B;
    let mut r = Rig::baudot(start, marks_at(s, e, None));
    let dt = r.dt().unwrap();
    r.p.set_as_time(true, Some(dt));
    r.frame(Vec::new());
    r.settle();
    let rect = r.rect();
    let check = |r: &mut Rig, n: u32| {
        assert_eq!(r.p.as_time(), (true, n));
        // V-15: switching on keeps TS = dT as measured (equal within 1e-9); a step sets N × dT.
        let want = dt * f64::from(n);
        assert!((r.p.period() - want).abs() <= 1e-9 * want, "N {n}");
        assert_eq!(r.p.start(), start, "N {n}: row 0 fixed");
        let want = if n == 1 {
            rect.right()
        } else {
            rect.left() + rect.width() / n as f32
        };
        assert_tri(&r.triangles(), &[rect.left(), want], &format!("N = {n}"));
        let info = r.p.info_text(Some(dt));
        assert!(info.contains(&format!("TS = {n} × dT")), "{info:?}");
    };
    check(&mut r, 1);
    for n in 2..=12u32 {
        let up = crate::tour::find_anchor(&r.ctx, "vmw:as_time_up", None).expect("›");
        r.click(up.center());
        r.settle();
        check(&mut r, n);
    }
    for n in (1..=11u32).rev() {
        let down = crate::tour::find_anchor(&r.ctx, "vmw:as_time_down", None).expect("‹");
        r.click(down.center());
        r.settle();
        check(&mut r, n);
    }
    // At N = 1 the ‹ is disabled: a click changes nothing.
    let down = crate::tour::find_anchor(&r.ctx, "vmw:as_time_down", None).expect("‹");
    r.click(down.center());
    check(&mut r, 1);
}

/// As time with the earlier marker NOT on the left edge: row 0 never moves, whatever N.
#[test]
fn v15t_as_time_marker_off_the_edge_keeps_row_0() {
    let (mut p, _, dt) = as_time_panel(0.5, 2.0);
    p.pair_start = Some(0.5 + 2.37 * TS_B);
    for k in 0..300 {
        p.step_as_time(k % 3 != 2, dt);
        assert_eq!(p.start_s, 0.5, "step {k}");
    }
    // No markers at all: the same.
    p.pair_start = None;
    for k in 0..50 {
        p.step_as_time(k % 2 == 0, dt);
        assert_eq!(p.start_s, 0.5);
    }
}

// ---------------------------------------------------------------- step_mult

/// `step_mult` limits, hand-computed: 1…10 by one, then + n / 10 up; down is the inverse of up
/// (the largest m with up(m) ≤ n);
/// the result is always within 1…max; n outside 1…max is clamped first; max 0 counts as 1;
/// u32::MAX does not overflow; from 1 the arrows reach max, from max they reach 1.
#[test]
fn v15t_step_mult_limits() {
    let table = [
        // (n, up, max, want)
        (1, true, 1, 1),
        (1, false, 1, 1),
        (0, true, 1000, 2),
        (0, false, 1000, 1),
        (9, true, 1000, 10),
        (10, true, 1000, 11),
        (11, false, 1000, 10),
        (10, false, 1000, 9),
        (19, true, 1000, 20),
        (21, false, 1000, 19),
        (99, true, 1000, 108),
        (108, false, 1000, 99),
        (999, true, 1000, 1000),
        (1000, false, 1000, 909),
        (2000, false, 1000, 909),
        (2000, true, 1000, 1000),
        (3, true, 3, 3),
        (2, true, 3, 3),
        (5, true, 0, 1),
        (u32::MAX, true, u32::MAX, u32::MAX),
        (u32::MAX, false, u32::MAX, 3_904_515_723),
        (u32::MAX - 1, true, u32::MAX, u32::MAX),
    ];
    for (n, up, max, want) in table {
        assert_eq!(step_mult(n, up, max), want, "step_mult({n}, {up}, {max})");
    }
    for max in [1u32, 2, 9, 10, 11, 57, 400, 1000] {
        for n in 1..=max {
            let u = step_mult(n, true, max);
            let d = step_mult(n, false, max);
            assert!((1..=max).contains(&u) && (1..=max).contains(&d));
            if n < max {
                assert!(u > n, "up from {n} (max {max})");
            } else {
                assert_eq!(u, max);
            }
            if n > 1 {
                assert!(d < n, "down from {n}");
            } else {
                assert_eq!(d, 1);
            }
            if n <= 10 && n < max {
                assert_eq!(u, n + 1, "by one up to 10");
            }
            if n <= 11 && n > 1 {
                assert_eq!(d, n - 1, "by one down to 1");
            }
            // About 10 % for large N.
            if n > 10 && n + n / 10 <= max {
                let r = f64::from(u - n) / f64::from(n);
                assert!((0.05..=0.11).contains(&r), "up {n} → {u}: {r}");
            }
        }
        let (mut n, mut k) = (1u32, 0);
        while n < max {
            n = step_mult(n, true, max);
            k += 1;
        }
        let (mut m, mut j) = (max, 0);
        while m > 1 {
            m = step_mult(m, false, max);
            j += 1;
        }
        println!("v15t step_mult max {max}: {k} clicks up, {j} clicks down");
        assert!(k <= 100 && j <= 100, "max {max}: {k} / {j} clicks");
    }
    // Reversibility: n → › → ‹ comes back wherever › did not stop at max.
    let back: Vec<u32> = (1..=1000)
        .filter(|&n| step_mult(step_mult(n, true, 1000), false, 1000) != n)
        .collect();
    println!(
        "v15t step_mult: › then ‹ does not return for {} of 1…1000 (first {:?})",
        back.len(),
        &back[..back.len().min(8)]
    );
    assert!((1..=28).all(|n| !back.contains(&n)));
    assert!(
        back.iter().all(|&n| step_mult(n, true, 1000) == 1000),
        "› then ‹ returns except at max: {back:?}"
    );
}

// ---------------------------------------------------------------- locked markers

/// A locked later marker on the right edge (a sub-sample position, the row start of the next
/// line): the unlocked earlier one dragged to the left edge lands at the row start, dT = TS;
/// the locked one is bit-identical afterwards.
#[test]
fn v15t_locked_right_marker_unlocked_to_left_edge() {
    let start = 0.5 + 0.21 / SR_B;
    let e = (start + TS_B) * SR_B;
    let s = ((start + 0.35 * TS_B) * SR_B).round();
    let lock = e.round() as usize;
    let mut r = Rig::baudot(start, marks_at(s, e, Some(lock)));
    let rect = r.rect();
    let want = [r.xu(r.col(s)), rect.right()];
    assert_tri(&r.triangles(), &want, "before");
    let band = r.band();
    let xs = r.xu(r.col(s));
    r.drag(pos2(xs, band), pos2(rect.left() + 3.0, band));
    let (a, b) = r.span();
    assert_eq!(b.to_bits(), e.to_bits(), "the locked marker never moves");
    assert!(
        (a / SR_B - start).abs() < 1e-12,
        "left at the row start {a}"
    );
    assert!(((b - a) / SR_B - TS_B).abs() < 1e-9, "dT = TS");
    assert_tri(&r.triangles(), &[rect.left(), rect.right()], "after");
    // Press on the locked ▼ (right edge) and drag to 2 pt from the left edge: the unlocked
    // one goes to the time under the pointer (the row under the band's pointer, no snap, on
    // its sample), the locked one stays.
    let to = pos2(rect.left() + 2.0, band);
    r.drag(pos2(rect.right() - 1.0, band), to);
    let (a, b) = r.span();
    let (locked, moved) = if a.to_bits() == e.to_bits() {
        (a, b)
    } else {
        (b, a)
    };
    assert_eq!(locked.to_bits(), e.to_bits(), "locked stays: {a} {b}");
    assert_eq!(
        moved.fract(),
        0.0,
        "the pointer's marker is on its sample: {moved}"
    );
    let want = (r.p.time_at(to, rect) * SR_B).round();
    assert_eq!(moved, want, "the time under the pointer");
}

/// A locked earlier marker at a sample-unaligned row start of row 4 (sample + 0.37): the
/// unlocked one dragged to the right edge from inside row 4 lands one line after the locked
/// one's line start, dT = TS to 1e-9 s; the locked marker keeps its fraction; the ▼ on both
/// edges. Dragging that ▼ back off the edge puts it on a sample again.
#[test]
fn v15t_locked_left_marker_with_fraction_unlocked_to_right_edge() {
    let start = 0.5;
    let a0 = ((start + 4.0 * TS_B) * SR_B).floor() + 0.37;
    let start = start + (a0 / SR_B - (start + 4.0 * TS_B));
    let e = ((start + 4.5 * TS_B) * SR_B).round();
    let mut r = Rig::baudot(start, marks_at(a0, e, Some(a0.round() as usize)));
    let rect = r.rect();
    let band = r.band();
    assert_eq!(r.col(a0), 0.0, "the locked marker on the left edge");
    let xe = r.xu(r.col(e));
    r.drag(pos2(xe, band), pos2(rect.right() - 2.5, band));
    let (a, b) = r.span();
    assert_eq!(a.to_bits(), a0.to_bits(), "locked unchanged");
    assert!(
        ((b - a) / SR_B - TS_B).abs() < 1e-9,
        "dT {}",
        (b - a) / SR_B
    );
    assert_tri(&r.triangles(), &[rect.left(), rect.right()], "edges");
    r.drag(
        pos2(rect.right() - 1.0, band),
        pos2(rect.left() + 0.5 * rect.width(), band),
    );
    let (a, b) = r.span();
    assert_eq!(a.to_bits(), a0.to_bits());
    assert_eq!(b.fract(), 0.0, "a hand move: on its sample ({b})");
}

// ---------------------------------------------------------------- zoom / merge / strobe

/// Rows merged 4 to a pixel (Y zoom 1/4) and strobe step 3: the edges still give dT = TS
/// exactly (the X view is one line). 60 s at 8 kHz, TS = 2.345678 ms (18.765 samples):
/// 8500 rows of 3 TS, enough to merge.
#[test]
fn v15t_edges_with_merged_rows_and_strobe() {
    let (sr, ts, start): (f64, f64, f64) = (8000.0, 0.002_345_678, 0.5);
    let s = ((start + 0.3 * ts) * sr).round();
    let e = ((start + 0.6 * ts) * sr).round();
    let mut r = Rig::new(sr, 480_000, ts, start, marks_at(s, e, None));
    r.p.apply_kv("step", "3");
    r.p.apply_kv("yzoom", "0.25");
    r.settle();
    assert_eq!(r.p.merge(), 4);
    assert_eq!(r.p.step(), 3);
    r.drag_to_edges(2.0, 2.0);
    let (a, b) = r.span();
    assert!((a / sr - start).abs() < 1e-12, "{a}");
    assert!(((b - a) / sr - ts).abs() < 1e-9, "dT {}", (b - a) / sr);
    let rect = r.rect();
    assert_tri(&r.triangles(), &[rect.left(), rect.right()], "merged");
}

/// A zoomed X view (0.25, 0.5) — the left edge is column 0.25, the right column 0.75: the ▼
/// snapped there land at start + 0.25 TS and start + 0.75 TS of row 0 (dT = TS / 2), drawn on
/// the edges of the view.
#[test]
fn v15t_edges_of_a_zoomed_x_view() {
    let start = 0.5;
    let s = ((start + 0.35 * TS_B) * SR_B).round();
    let e = ((start + 0.6 * TS_B) * SR_B).round();
    let mut r = Rig::baudot(start, marks_at(s, e, None));
    r.p.set_x_view(0.25, 0.5);
    r.settle();
    let rect = r.rect();
    let band = r.band();
    let (xa, xb) = (r.xu(r.col(s)), r.xu(r.col(e)));
    r.drag(pos2(xa, band), pos2(rect.left() + 2.0, band));
    r.drag(pos2(xb, band), pos2(rect.right() - 2.0, band));
    let (a, b) = r.span();
    assert!(
        (a / SR_B - (start + 0.25 * TS_B)).abs() < 1e-12,
        "left edge = column 0.25: {}",
        a / SR_B
    );
    assert!(
        (b / SR_B - (start + 0.75 * TS_B)).abs() < 1e-12,
        "right edge = column 0.75: {}",
        b / SR_B
    );
    assert!(((b - a) / SR_B - 0.5 * TS_B).abs() < 1e-12);
    // The snapped ▼ is drawn on the right edge and can be grabbed there again.
    let tri = r.triangles();
    let grab =
        r.p.hit_marker(pos2(rect.right() - 1.0, band), rect, r.marks);
    assert!(
        tri.len() == 2 && (tri[1] - rect.right()).abs() < 0.5 && grab.is_some(),
        "BUG: the ▼ snapped to the right edge of a zoomed X view (0.25, 0.5) is not drawn \
         (▼ at {tri:?}, right edge {}) and cannot be grabbed (hit {grab:?})",
        rect.right()
    );
    assert_tri(&tri, &[rect.left(), rect.right()], "zoomed");
}

/// The X view zoomed out to two lines (0, 2): the right edge is a line's end, so the ▼
/// dragged there lands one line after the other's line start (dT = TS), drawn in the middle
/// and on the right edge; the earlier ▼ at the left edge and in the middle.
#[test]
fn v15t_edges_of_a_two_line_view() {
    let start = 0.5;
    let s = start * SR_B;
    let e = ((start + 0.3 * TS_B) * SR_B).round();
    let mut r = Rig::baudot(start, marks_at(s, e, None));
    r.p.set_x_view(0.0, 2.0);
    r.settle();
    let rect = r.rect();
    let band = r.band();
    // The copy of the later ▼ in the second line (u = 1.3).
    let xb = r.xu(1.0 + r.col(e));
    r.drag(pos2(xb, band), pos2(rect.right() - 2.0, band));
    let (a, b) = r.span();
    assert_eq!(a, s);
    assert!(
        ((b - a) / SR_B - TS_B).abs() < 1e-9,
        "dT {}",
        (b - a) / SR_B
    );
    let mid = rect.left() + rect.width() / 2.0;
    assert_tri(
        &r.triangles(),
        &[rect.left(), mid, mid, rect.right()],
        "two lines",
    );
}

/// Row markers (V-12) and the cursor read-out (V-13) are untouched by a ▼ snapped to the edges;
/// the read-out's offset at the right edge is one TS (the line's end).
#[test]
fn v15t_edges_leave_row_markers_alone() {
    let start = 0.5;
    let s = ((start + 0.3 * TS_B) * SR_B).round();
    let e = ((start + 0.6 * TS_B) * SR_B).round();
    let mut r = Rig::baudot(start, marks_at(s, e, None));
    let rows = Some((start + 2.0 * TS_B, start + 9.0 * TS_B));
    r.p.set_row_markers(rows);
    r.drag_to_edges(1.0, 1.0);
    assert_eq!(r.p.row_markers(), rows);
    assert!((r.dt().unwrap() - TS_B).abs() < 1e-9);
    let info = r.p.info_text(r.dt());
    assert!(
        info.iter().any(|l| l == "dH = 7 rows = 1.048149 s"),
        "{info:?}"
    );
    assert_eq!(info[0], "dT = 00:149.735.513");
}
