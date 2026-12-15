//! U-20 tester suite: the FSK-2 / MFSK demodulator level display driven through the whole
//! window (`FskWin::ui` in a 700 × 460 area, the MDI default), with golden MFSK-8 / FSK-2
//! signals from `sa_gen` sent through the phase detector as in the app.
//!
//! Covers the user's reports: (1) the ▶ markers ran away, (2) inner lines were not grabbed
//! the first time, (3) "move all" in the left strip, (4) inner lines collapsed onto level 0.

use super::*;
use eframe::egui::accesskit;
use sa_analysis::ops::{OpKind, Operation};
use std::time::{Duration, Instant};

/// The window area (MDI default size of the FSK dem, spec of `app.rs`).
const WIN: Rect = Rect {
    min: Pos2::new(10.0, 10.0),
    max: Pos2::new(710.0, 470.0),
};

// ------------------------------------------------------------------ signals

/// A generated (M)FSK signal after the phase detector (output in Hz), with its ground truth.
struct Gen {
    sig: Signal,
    params: SignalParams,
    /// Source symbols (0 = lowest tone).
    src: Vec<u32>,
    /// Tone frequencies, ascending.
    tones: Vec<f64>,
    /// Samples per symbol.
    sps: f64,
    br: f64,
}

/// `levels`-ary CP-FSK, `br` Bd, `shift` Hz spacing, at 48 kHz around 6 kHz; AWGN at
/// `snr` dB if given; phase detector on the tones ± one shift.
fn make_sig(levels: u32, br: f64, shift: f64, secs: f64, seed: u64, snr: Option<f64>) -> Gen {
    let sr = 48_000.0;
    let p = sa_gen::FskParams {
        sample_rate: sr,
        carrier: 6000.0,
        shift,
        levels,
        baud: br,
        len: (secs * sr) as usize,
        amp: 0.5,
        complex: false,
        seed,
    };
    let mut x = sa_gen::fsk(&p);
    if let Some(s) = snr {
        x = sa_gen::add_awgn(&x, s, seed + 100);
    }
    let tones: Vec<f64> = (0..levels).map(|s| sa_gen::fsk_tone(&p, s)).collect();
    let sig = Signal::new(x, sr, "mfsk");
    let band = (tones[0] - shift, tones[tones.len() - 1] + shift);
    let sel = Selection::default().with_freq(band.0, band.1);
    let d = Operation::new(OpKind::PhaseDetector)
        .apply(&sig, &sel, &SignalParams::default(), &sa_dsp::no_progress)
        .expect("phase detector");
    Gen {
        sig: d.signal,
        params: d.params,
        src: sa_gen::fsk_symbols(&p),
        tones,
        sps: sr / br,
        br,
    }
}

/// The FSK dem window on `g` with `levels` levels and default (quantile) markers, Br typed
/// in (as `open_fsk_on_pd` does).
fn win(g: &Gen, levels: u32) -> FskWin {
    let mut w = FskWin::new(
        7,
        DocId(1),
        "mfsk",
        g.sig.clone(),
        Selection::default(),
        &g.params,
        &Shared::default(),
        levels,
        None,
    );
    w.params.br = g.br;
    w
}

/// Symbol error rate against the source (aligned by the instants, as in m5_fsk).
fn ser(r: &FskDemodResult, src: &[u32], sps: f64) -> (f64, usize) {
    let (mut err, mut n) = (0usize, 0usize);
    for (&t, &s) in r.instants.iter().zip(&r.symbols) {
        let k = (t / sps - 0.5).round() as usize;
        if k < 2 || k + 2 >= src.len() {
            continue;
        }
        n += 1;
        if src[k] != s {
            err += 1;
        }
    }
    (err as f64 / n.max(1) as f64, n)
}

// ------------------------------------------------------------------ driver

/// Headless driver of the whole window: AccessKit on, demodulation starts counted.
struct Rig {
    ctx: egui::Context,
    time: f64,
    cursor: egui::CursorIcon,
    upd: Option<accesskit::TreeUpdate>,
    focused: bool,
    /// Demodulation jobs started (`start()` ran: `dirty` at the top of `ui()` or a new job).
    starts: usize,
    sp: SignalParams,
    sel: Selection,
}

impl Rig {
    fn new() -> Rig {
        Rig {
            ctx: egui::Context::default(),
            time: 0.0,
            cursor: egui::CursorIcon::Default,
            upd: None,
            focused: true,
            starts: 0,
            sp: SignalParams::default(),
            sel: Selection::default(),
        }
    }

    fn frame(&mut self, w: &mut FskWin, events: Vec<egui::Event>) {
        self.time += 0.05;
        let will_start = w.dirty && w.input != fsk::DemodInput::Iq;
        let job_before = w.job.is_some();
        self.ctx.enable_accesskit();
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1600.0, 1000.0))),
            time: Some(self.time),
            events,
            focused: self.focused,
            ..Default::default()
        };
        let (sp, sel) = (self.sp, self.sel);
        let mut out = self.ctx.run_ui(input, |ui| {
            let mut c = ui.new_child(
                egui::UiBuilder::new()
                    .max_rect(WIN)
                    .layout(egui::Layout::top_down(egui::Align::Min)),
            );
            w.ui(&mut c, &sp, &sel);
        });
        self.cursor = out.platform_output.cursor_icon;
        self.upd = out.platform_output.accesskit_update.take();
        out.drop_without_applying_deltas();
        if will_start || (!job_before && w.job.is_some()) {
            self.starts += 1;
        }
    }

    /// Frames until no job runs and the level image is up to date (60 s limit).
    fn settle(&mut self, w: &mut FskWin) {
        let t0 = Instant::now();
        loop {
            self.frame(w, Vec::new());
            if w.is_settled() {
                self.frame(w, Vec::new());
                if w.is_settled() {
                    return;
                }
            }
            assert!(
                t0.elapsed() < Duration::from_secs(60),
                "window did not settle"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// The level display's rectangle (the interact rect of the display area).
    fn disp(&self, w: &FskWin) -> Rect {
        self.ctx
            .read_response(egui::Id::unique(("fsk_disp", w.id)))
            .expect("display drawn")
            .rect
    }

    fn hover(&mut self, w: &mut FskWin, p: Pos2) {
        self.frame(w, vec![egui::Event::PointerMoved(p)]);
        self.frame(w, Vec::new());
    }

    fn press(&mut self, w: &mut FskWin, p: Pos2) {
        self.frame(w, vec![egui::Event::PointerMoved(p)]);
        self.frame(w, vec![button(p, true)]);
    }

    fn move_to(&mut self, w: &mut FskWin, p: Pos2) {
        self.frame(w, vec![egui::Event::PointerMoved(p)]);
    }

    fn release(&mut self, w: &mut FskWin, p: Pos2) {
        self.frame(w, vec![button(p, false)]);
    }

    /// Press at `p`, move through `ys` (same x), release at the last one.
    fn drag(&mut self, w: &mut FskWin, p: Pos2, ys: &[f32]) {
        self.press(w, p);
        for &y in ys {
            self.move_to(w, Pos2::new(p.x, y));
        }
        self.release(w, Pos2::new(p.x, ys.last().copied().unwrap_or(p.y)));
    }

    /// Nodes with `role` and `label`: (rect, enabled).
    fn find(&self, role: accesskit::Role, label: &str) -> Vec<(Rect, bool)> {
        let Some(upd) = &self.upd else {
            return Vec::new();
        };
        upd.nodes
            .iter()
            .filter_map(|(_, n)| {
                if n.role() == role && n.label().or(n.value()) == Some(label) {
                    let b = n.bounds()?;
                    Some((
                        Rect::from_min_max(
                            Pos2::new(b.x0 as f32, b.y0 as f32),
                            Pos2::new(b.x1 as f32, b.y1 as f32),
                        ),
                        !n.is_disabled(),
                    ))
                } else {
                    None
                }
            })
            .collect()
    }

    fn click(&mut self, w: &mut FskWin, p: Pos2) {
        self.frame(w, vec![egui::Event::PointerMoved(p)]);
        self.frame(w, vec![button(p, true)]);
        self.frame(w, vec![button(p, false)]);
        self.frame(w, Vec::new());
    }
}

fn button(p: Pos2, pressed: bool) -> egui::Event {
    egui::Event::PointerButton {
        pos: p,
        button: egui::PointerButton::Primary,
        pressed,
        modifiers: egui::Modifiers::NONE,
    }
}

/// The mapping the display uses now (frozen during a drag).
fn view(w: &FskWin) -> (f64, f64) {
    w.lv_drag
        .as_ref()
        .map_or_else(|| w.value_range(), |d| d.view)
}

fn y_of(r: Rect, v: (f64, f64), x: f64) -> f32 {
    r.bottom() - ((x - v.0) / (v.1 - v.0)) as f32 * r.height()
}

/// Value per point.
fn px(r: Rect, v: (f64, f64)) -> f64 {
    (v.1 - v.0) / f64::from(r.height())
}

/// Smallest gap between neighbouring lines, points.
fn min_gap_pt(l: &[f64], r: Rect, v: (f64, f64)) -> f64 {
    l.windows(2)
        .map(|w| (w[1] - w[0]) / px(r, v))
        .fold(f64::INFINITY, f64::min)
}

fn strip_x(r: Rect) -> f32 {
    r.left() + 8.0
}

/// A settled MFSK-8 window (1200 Bd, 600 Hz spacing) and its driver.
fn mfsk8() -> (Gen, FskWin, Rig) {
    let g = make_sig(8, 1200.0, 600.0, 1.0, 21, None);
    let mut w = win(&g, 8);
    let mut rig = Rig::new();
    rig.settle(&mut w);
    (g, w, rig)
}

// ------------------------------------------------------------------ golden workflow

/// MFSK-8 golden workflow: generated MFSK-8 → phase detector → MFSK dem with 8 levels:
/// SER ≈ 0 (clean and 25 dB). Then the top ▶ is dragged up and down over 60 frames (also
/// far out of the display): it stays under the pointer (clamped to the frozen range), the
/// scale never changes, no demodulation during the drag, exactly one on the release. Moved
/// back onto the true top tone the symbols are still all correct.
#[test]
fn golden_mfsk8_top_marker_drag() {
    for snr in [None, Some(35.0), Some(25.0)] {
        let g = make_sig(8, 1200.0, 600.0, 1.0, 21, snr);
        let mut w = win(&g, 8);
        let mut rig = Rig::new();
        rig.settle(&mut w);
        let r = w.result.clone().expect("result");
        let (s0, n) = ser(&r, &g.src, g.sps);
        println!(
            "MFSK-8 snr {snr:?}: SER {s0:.5} over {n} symbols; markers {:.1} / {:.1} (tones {:.1} / {:.1})",
            w.params.lo, w.params.hi, g.tones[0], g.tones[7]
        );
        assert!(n > 1000, "{n} symbols");
        // High SNR: no errors; 25 dB: point sampling between close tones (quantile markers
        // slightly outside the tones) leaves a few.
        let max = if snr == Some(25.0) { 1e-2 } else { 1e-3 };
        assert!(s0 < max, "SER {s0} at snr {snr:?}");
        if snr.is_some() {
            continue;
        }
        let rect = rig.disp(&w);
        println!("display {rect:?}");
        assert!(rect.height() > 250.0 && rect.height() < 450.0);
        let v0 = view(&w);
        let pxv = px(rect, v0);
        let (lo0, hi0) = (w.params.lo, w.params.hi);
        let p0 = Pos2::new(rect.left() + 4.0, y_of(rect, v0, hi0));
        let starts0 = rig.starts;
        let gen0 = w.result_gen;
        rig.press(&mut w, p0);
        assert_eq!(w.lv_drag.as_ref().unwrap().grab, LvGrab::Line(7));
        // Up and down by many points, out of the display both ways, then back.
        let mut ys: Vec<f32> = (1..=50)
            .map(|k| p0.y - 120.0 * (k as f32 * 0.25).sin())
            .collect();
        ys.extend([
            rect.top() - 300.0,
            -2000.0,
            rect.bottom() + 800.0,
            p0.y - 25.0,
        ]);
        ys.extend((0..6).map(|k| p0.y - 25.0 + k as f32 * 0.0));
        assert!(ys.len() >= 60);
        let mut worst = 0.0f32;
        for &y in &ys {
            rig.move_to(&mut w, Pos2::new(p0.x, y));
            let d = w.lv_drag.as_ref().expect("dragging");
            assert_eq!(d.view, v0, "frozen mapping");
            assert_eq!(rig.starts, starts0, "no demodulation during the drag");
            assert_eq!(rig.cursor, egui::CursorIcon::ResizeVertical);
            assert_eq!(w.params.lo, lo0, "bottom marker stays");
            let hi = w.params.hi;
            assert!(hi.is_finite());
            // Clamped to the view, at least the least span above lo.
            assert!(hi <= v0.1 + 1e-9 && hi > lo0, "hi {hi} view {v0:?}");
            let want = (hi0 + f64::from(p0.y - y) * pxv).clamp(lo0, v0.1);
            if want > lo0 + 0.5 * (hi0 - lo0) {
                let e = (y_of(rect, v0, hi) - y_of(rect, v0, want)).abs();
                worst = worst.max(e);
                assert!(e < 0.01, "y {y}: hi {hi} want {want}");
            }
            // Equally spaced lines stay equally spaced.
            let l = w.params.lines();
            let st = (l[7] - l[0]) / 7.0;
            for (k, x) in l.iter().enumerate() {
                assert!((x - (l[0] + k as f64 * st)).abs() < 1e-6 * st.abs().max(1.0));
            }
        }
        println!(
            "top ▶ vs pointer: worst {worst:.4} pt over {} frames",
            ys.len()
        );
        rig.release(&mut w, Pos2::new(p0.x, p0.y - 25.0));
        assert!(w.lv_drag.is_none());
        assert!(
            (w.params.hi - (hi0 + 25.0 * pxv)).abs() < 1e-6 * hi0,
            "released 25 pt above: {}",
            w.params.hi
        );
        rig.settle(&mut w);
        assert_eq!(rig.starts - starts0, 1, "one demodulation for the drag");
        assert_eq!(w.result_gen - gen0, 1, "one result");
        // Back onto the true top tone (and the bottom ▶ onto the lowest one).
        for (i, tone) in [(7usize, g.tones[7]), (0, g.tones[0])] {
            let v = view(&w);
            let l = w.params.lines();
            let p = Pos2::new(rect.left() + 4.0, y_of(rect, v, l[i]));
            rig.drag(&mut w, p, &[y_of(rect, v, tone) - 0.3, y_of(rect, v, tone)]);
        }
        rig.settle(&mut w);
        let r = w.result.clone().unwrap();
        let (s1, n1) = ser(&r, &g.src, g.sps);
        println!(
            "after the markers were moved onto the tones ({:.1} / {:.1}): SER {s1:.5} over {n1}",
            w.params.lo, w.params.hi
        );
        assert!((w.params.hi - g.tones[7]).abs() < 2.0 * px(rect, view(&w)));
        assert!(s1 < 1e-3, "SER {s1}");
    }
}

// ------------------------------------------------------------------ inner lines

/// User report (2): a press exactly on each inner line, moved 2, 3 or 5 points, moves that
/// line on the first try, in the left strip and across the plot, and only that line.
#[test]
fn inner_lines_grabbed_first_time() {
    let (_g, mut w, mut rig) = mfsk8();
    let rect = rig.disp(&w);
    let mut tries = 0;
    for x in [strip_x(rect), rect.center().x] {
        for i in 1..7 {
            for (k, d) in [2.0f32, -3.0, 5.0].into_iter().enumerate() {
                let v = view(&w);
                let l0 = w.params.lines();
                let p = Pos2::new(x + k as f32, y_of(rect, v, l0[i]));
                rig.press(&mut w, p);
                assert_eq!(
                    w.lv_drag.as_ref().unwrap().grab,
                    LvGrab::Line(i),
                    "x {x} line {i}"
                );
                rig.move_to(&mut w, p + Vec2::new(0.0, -d));
                let l = w.params.lines();
                let want = l0[i] + f64::from(d) * px(rect, v);
                assert!(
                    (l[i] - want).abs() < 1e-6 * want.abs(),
                    "x {x} line {i} d {d}: {} want {want}",
                    l[i]
                );
                for j in (0..8).filter(|&j| j != i) {
                    assert_eq!(l[j], l0[j], "only line {i} moves");
                }
                rig.release(&mut w, p + Vec2::new(0.0, -d));
                tries += 1;
            }
        }
    }
    println!("{tries} presses, every one grabbed its line");
}

/// Check order and gap after a drag; returns the smallest gap in points.
fn check_lines(w: &FskWin, rect: Rect, what: &str) -> f64 {
    let l = w.params.lines();
    for k in 1..l.len() {
        assert!(l[k] > l[k - 1], "{what}: order {l:?}");
    }
    min_gap_pt(&l, rect, view(w))
}

/// User report (4), one pass of each order: lines 1…6 dragged hard down onto level 0
/// (ascending, descending, mixed) keep their order and at least [`LV_MIN_GAP`] points.
#[test]
fn collapse_attempt_single_pass_keeps_6pt() {
    for order in [
        vec![1usize, 2, 3, 4, 5, 6],
        vec![6, 5, 4, 3, 2, 1],
        vec![3, 1, 5, 2, 6, 4],
    ] {
        let (_g, mut w, mut rig) = mfsk8();
        let rect = rig.disp(&w);
        let mut worst = f64::INFINITY;
        for &i in &order {
            let v = view(&w);
            let l = w.params.lines();
            let p = Pos2::new(strip_x(rect), y_of(rect, v, l[i]));
            rig.drag(
                &mut w,
                p,
                &[p.y + 20.0, p.y + 200.0, rect.bottom() + 600.0, 3000.0],
            );
            worst = worst.min(check_lines(&w, rect, &format!("{order:?} line {i}")));
        }
        println!("order {order:?}: smallest gap {worst:.2} pt");
        assert!(
            worst >= f64::from(LV_MIN_GAP) - 1e-6,
            "{order:?}: {worst} pt"
        );
    }
}

/// User report (4) as the user did it: the same collapse drags repeated several times.
/// REQUIREMENTS U-20: "at least 6 pt between neighbours, less for dense MFSK (half the
/// spacing, ≥ 1 pt)" — MFSK-8 here has ≈ 37 pt spacing, so 6 pt must hold.
#[test]
fn collapse_attempt_repeated_keeps_6pt() {
    let (_g, mut w, mut rig) = mfsk8();
    let rect = rig.disp(&w);
    let mut per_round = Vec::new();
    for round in 0..4 {
        let order: Vec<usize> = if round % 2 == 0 {
            (1..7).collect()
        } else {
            (1..7).rev().collect()
        };
        let mut worst = f64::INFINITY;
        for &i in &order {
            let v = view(&w);
            let l = w.params.lines();
            let p = Pos2::new(strip_x(rect), y_of(rect, v, l[i]));
            rig.drag(&mut w, p, &[p.y + 50.0, rect.bottom() + 600.0]);
            worst = worst.min(check_lines(&w, rect, &format!("round {round} line {i}")));
        }
        per_round.push(worst);
    }
    println!("smallest gap per round (pt): {per_round:?}");
    let worst = per_round.iter().copied().fold(f64::INFINITY, f64::min);
    assert!(
        worst >= f64::from(LV_MIN_GAP) - 1e-6,
        "lines came {worst:.2} pt apart after repeated drags: {per_round:?}"
    );
}

/// The same with the ▶ markers: the top ▶ pushed hard down onto the bottom one several
/// times (MFSK-8, ≈ 37 pt spacing) must keep at least [`LV_MIN_GAP`] points between lines.
#[test]
fn marker_squeeze_repeated_keeps_6pt() {
    let (_g, mut w, mut rig) = mfsk8();
    let rect = rig.disp(&w);
    let mut per = Vec::new();
    for _ in 0..4 {
        let v = view(&w);
        let l = w.params.lines();
        let p = Pos2::new(rect.left() + 4.0, y_of(rect, v, l[7]));
        rig.drag(&mut w, p, &[p.y + 20.0, 3000.0]);
        per.push(check_lines(&w, rect, "squeeze"));
    }
    println!("top ▶ squeezed 4 times: smallest gap per squeeze (pt) {per:?}");
    let worst = per.iter().copied().fold(f64::INFINITY, f64::min);
    assert!(worst >= f64::from(LV_MIN_GAP) - 1e-6, "{per:?}");
}

/// After the repeated collapse attempt every line can still be grabbed: from the top, each
/// inner line pressed exactly on its line and dragged up lands where it was dropped, and
/// the lines end up spread out again (the user's "could no longer be grabbed").
#[test]
fn collapsed_lines_can_be_grabbed_again() {
    let (g, mut w, mut rig) = mfsk8();
    let rect = rig.disp(&w);
    let lo0 = w.params.lo;
    for _round in 0..4 {
        for i in 1..7 {
            let v = view(&w);
            let l = w.params.lines();
            let p = Pos2::new(strip_x(rect), y_of(rect, v, l[i]));
            rig.drag(&mut w, p, &[p.y + 50.0, rect.bottom() + 600.0]);
        }
    }
    let v = view(&w);
    let l = w.params.lines();
    println!(
        "collapsed: bottom ▶ {lo0:.1} → {:.1} Hz (a down drag on a line within the group \
         distance takes the lowest line, the ▶)",
        l[0]
    );
    println!(
        "collapsed: gaps (pt) {:?}",
        l.windows(2)
            .map(|x| ((x[1] - x[0]) / px(rect, v) * 100.0).round() / 100.0)
            .collect::<Vec<_>>()
    );
    // Pull them back to their tones, topmost first.
    for i in (1..7).rev() {
        let v = view(&w);
        let l = w.params.lines();
        let p = Pos2::new(strip_x(rect), y_of(rect, v, l[i]));
        let target = y_of(rect, v, l[0] + (l[7] - l[0]) * i as f64 / 7.0);
        rig.press(&mut w, p);
        let grab = w.lv_drag.as_ref().unwrap().grab;
        assert!(
            matches!(grab, LvGrab::Line(j) if j == i)
                || matches!(grab, LvGrab::Group(_, b) if b == i),
            "line {i}: grabbed {grab:?}"
        );
        rig.move_to(&mut w, Pos2::new(p.x, p.y - 4.0));
        rig.move_to(&mut w, Pos2::new(p.x, target));
        rig.release(&mut w, Pos2::new(p.x, target));
        let l = w.params.lines();
        let got = y_of(rect, v, l[i]);
        assert!(
            (got - target).abs() < 0.01,
            "line {i}: at {got} want {target}"
        );
    }
    // The bottom ▶ back to where it was (inner lines scale with it).
    let v = view(&w);
    let y = y_of(rect, v, w.params.lines()[0]);
    rig.drag(
        &mut w,
        Pos2::new(rect.left() + 4.0, y),
        &[y - 3.0, y_of(rect, v, lo0)],
    );
    rig.settle(&mut w);
    let gap = check_lines(&w, rect, "restored");
    assert!(gap > 20.0, "spread out again: {gap} pt");
    let r = w.result.clone().unwrap();
    let (s, _) = ser(&r, &g.src, g.sps);
    println!("restored: smallest gap {gap:.1} pt, SER {s:.5}");
    assert!(s < 1e-3, "SER {s}");
}

/// A pre-collapsed set (individual lines with duplicates from an old session, restored
/// through the session JSON) is pulled apart by the drag direction: up takes the topmost of
/// the stack, down the lowest.
#[test]
fn pre_collapsed_session_lines_pull_apart() {
    for up in [true, false] {
        let (g, w, mut rig) = mfsk8();
        let (lo, hi) = (w.params.lo, w.params.hi);
        let mut st = w.session_state();
        st.params.level_lines = Some(if up {
            vec![lo, lo, lo, lo, lo, lo, lo, hi]
        } else {
            vec![lo, hi, hi, hi, hi, hi, hi, hi]
        });
        let json = serde_json::to_string(&st).unwrap();
        let st: FskState = serde_json::from_str(&json).unwrap();
        let mut w = win(&g, 8);
        w.restore_session(&st);
        rig.settle(&mut w);
        let rect = rig.disp(&w);
        let stack = if up { lo } else { hi };
        let order: Vec<usize> = if up {
            (1..7).rev().collect()
        } else {
            (1..7).collect()
        };
        for i in order {
            let v = view(&w);
            let p = Pos2::new(strip_x(rect), y_of(rect, v, stack));
            let target = y_of(rect, v, lo + (hi - lo) * i as f64 / 7.0);
            rig.press(&mut w, p);
            let grab = w.lv_drag.as_ref().unwrap().grab;
            assert!(matches!(grab, LvGrab::Group(..)), "{up} line {i}: {grab:?}");
            let step = if up { -4.0 } else { 4.0 };
            rig.move_to(&mut w, Pos2::new(p.x, p.y + step));
            rig.move_to(&mut w, Pos2::new(p.x, target));
            rig.release(&mut w, Pos2::new(p.x, target));
            let l = w.params.lines();
            assert!(
                (y_of(rect, v, l[i]) - target).abs() < 0.01,
                "up {up}: line {i} not pulled out: {l:?}"
            );
        }
        let gap = check_lines(&w, rect, "pulled apart");
        println!("pre-collapsed (up {up}): pulled apart, smallest gap {gap:.1} pt");
        assert!(gap > 20.0);
    }
}

/// Edge (old session): every line on one value. (a) The markers too (lo == hi): the
/// parameters are invalid, no result, and the level display has no handles at all — the
/// stack must still be draggable apart. (b) Individual lines all equal, lo / hi apart: the
/// press takes the whole stack; dragging up must take the top line out.
#[test]
fn fully_collapsed_stack_can_be_pulled_apart() {
    let mut fails = Vec::new();
    for markers_too in [false, true] {
        let (_g, mut w, mut rig) = mfsk8();
        let c = 0.5 * (w.params.lo + w.params.hi);
        let (lo, hi) = (w.params.lo, w.params.hi);
        w.params.level_lines = Some(vec![c; 8]);
        if markers_too {
            w.params.lo = c;
            w.params.hi = c;
        }
        w.dirty = true;
        rig.settle(&mut w);
        let rect = rig.disp(&w);
        let v = view(&w);
        let p = Pos2::new(strip_x(rect), y_of(rect, v, c));
        rig.press(&mut w, p);
        let grab = w.lv_drag.as_ref().map(|d| d.grab);
        rig.move_to(&mut w, p + Vec2::new(0.0, -4.0));
        rig.move_to(&mut w, p + Vec2::new(0.0, -60.0));
        let l = w.params.lines();
        rig.release(&mut w, p + Vec2::new(0.0, -60.0));
        println!(
            "fully collapsed (markers too: {markers_too}, lo/hi were {lo:.1}/{hi:.1}): \
             result {}, error {:?}, view {v:?}, grab {grab:?}, lines after a 60 pt drag up \
             {l:?}, lo {} hi {}",
            w.result.is_some(),
            w.error,
            w.params.lo,
            w.params.hi
        );
        if l[7] <= c {
            fails.push(format!(
                "markers too: {markers_too}: grab {grab:?}, top line stays at {} (hi {})",
                l[7], w.params.hi
            ));
        }
    }
    assert!(
        fails.is_empty(),
        "the stack cannot be pulled apart: {fails:?}"
    );
}

// ------------------------------------------------------------------ move all

/// User report (3): a press in the left strip / number column between the ▶ (not on a
/// line) grabs all levels (Grab, then Grabbing cursor) and moves lines and decision line by
/// one Δ; clamped to the view; one demodulation.
#[test]
fn move_all_levels_strip_and_number_column() {
    let (_g, mut w, mut rig) = mfsk8();
    let rect = rig.disp(&w);
    // Individual lines first (line 3 up by 10 pt).
    let v = view(&w);
    let l = w.params.lines();
    let p = Pos2::new(strip_x(rect), y_of(rect, v, l[3]));
    rig.drag(&mut w, p, &[p.y - 5.0, p.y - 10.0]);
    assert!(w.params.level_lines.is_some());
    for x in [rect.left() + 5.0, rect.right() - 5.0] {
        let v = view(&w);
        let l0 = w.params.lines();
        let p = Pos2::new(x, 0.5 * (y_of(rect, v, l0[4]) + y_of(rect, v, l0[5])));
        rig.hover(&mut w, p);
        assert_eq!(rig.cursor, egui::CursorIcon::Grab, "x {x}");
        let s0 = rig.starts;
        rig.press(&mut w, p);
        assert_eq!(w.lv_drag.as_ref().unwrap().grab, LvGrab::All);
        for k in 1..=30 {
            rig.move_to(&mut w, p + Vec2::new(0.0, k as f32));
            assert_eq!(rig.cursor, egui::CursorIcon::Grabbing);
        }
        let d = -30.0 * px(rect, v);
        let l = w.params.lines();
        for (a, b) in l.iter().zip(&l0) {
            assert!(
                (a - (b + d)).abs() < 1e-6 * b.abs(),
                "x {x}: {l:?} vs {l0:?}"
            );
        }
        // Far up: stops when the top line reaches the top of the view.
        rig.move_to(&mut w, p + Vec2::new(0.0, -3000.0));
        let l = w.params.lines();
        assert!((l[7] - v.1).abs() < 1e-6 * v.1.abs(), "{} vs {}", l[7], v.1);
        let dd = l[7] - l0[7];
        for (a, b) in l.iter().zip(&l0) {
            assert!((a - (b + dd)).abs() < 1e-6 * b.abs(), "spacing kept");
        }
        rig.release(&mut w, p + Vec2::new(0.0, -3000.0));
        rig.settle(&mut w);
        assert_eq!(rig.starts - s0, 1, "one demodulation");
        // Back down for the next column.
        let v = view(&w);
        let l = w.params.lines();
        let q = Pos2::new(x, 0.5 * (y_of(rect, v, l[4]) + y_of(rect, v, l[5])));
        rig.drag(&mut w, q, &[q.y + 5.0, q.y + 60.0]);
    }
    // Across the dot clouds between the lines: nothing (default cursor).
    let v = view(&w);
    let l = w.params.lines();
    rig.hover(
        &mut w,
        Pos2::new(
            rect.center().x,
            0.5 * (y_of(rect, v, l[4]) + y_of(rect, v, l[5])),
        ),
    );
    assert_eq!(rig.cursor, egui::CursorIcon::Default);
    // Above the top ▶ in the strip: not "all".
    rig.hover(
        &mut w,
        Pos2::new(rect.left() + 5.0, y_of(rect, v, l[7]) - 15.0),
    );
    assert_ne!(rig.cursor, egui::CursorIcon::Grab);
}

/// FSK-2: "move all" carries a dragged decision line along.
#[test]
fn move_all_fsk2_with_decision_line() {
    let g = make_sig(2, 1200.0, 1200.0, 0.5, 5, None);
    let mut w = win(&g, 2);
    let mut rig = Rig::new();
    rig.settle(&mut w);
    let rect = rig.disp(&w);
    let v = view(&w);
    let (lo, hi) = (w.params.lo, w.params.hi);
    w.params.threshold = Some(lo + 0.3 * (hi - lo));
    let t0 = w.params.threshold.unwrap();
    // Between the decision line and the top ▶ in the strip.
    let p = Pos2::new(rect.left() + 5.0, y_of(rect, v, lo + 0.7 * (hi - lo)));
    rig.press(&mut w, p);
    assert_eq!(w.lv_drag.as_ref().unwrap().grab, LvGrab::All);
    rig.move_to(&mut w, p + Vec2::new(0.0, 5.0));
    rig.move_to(&mut w, p + Vec2::new(0.0, 12.0));
    let d = -12.0 * px(rect, v);
    assert!((w.params.lo - (lo + d)).abs() < 1e-6 * lo);
    assert!((w.params.hi - (hi + d)).abs() < 1e-6 * hi);
    assert!((w.params.threshold.unwrap() - (t0 + d)).abs() < 1e-6 * t0);
    rig.release(&mut w, p + Vec2::new(0.0, 12.0));
}

// ------------------------------------------------------------------ unequal spacing

/// After an inner line moved, a ▶ scales the inner lines proportionally between the
/// markers; "Equal spacing" next to the level count is enabled only then (levels > 2) and
/// resets; the More ▾ one too.
#[test]
fn proportional_scaling_and_equal_spacing_buttons() {
    let (_g, mut w, mut rig) = mfsk8();
    let rect = rig.disp(&w);
    rig.frame(&mut w, Vec::new());
    let b = rig.find(accesskit::Role::Button, "Equal spacing");
    assert_eq!(b.len(), 1, "one button next to the level count: {b:?}");
    assert!(!b[0].1, "disabled with equally spaced lines");
    let v = view(&w);
    let l = w.params.lines();
    let p = Pos2::new(strip_x(rect), y_of(rect, v, l[2]));
    rig.drag(&mut w, p, &[p.y - 4.0, p.y - 15.0]);
    assert!(w.params.level_lines.is_some());
    rig.frame(&mut w, Vec::new());
    assert!(
        rig.find(accesskit::Role::Button, "Equal spacing")[0].1,
        "enabled"
    );
    // The top ▶ down by 40 pt: inner lines keep their relative positions.
    let v = view(&w);
    let l0 = w.params.lines();
    let p = Pos2::new(rect.left() + 4.0, y_of(rect, v, l0[7]));
    rig.drag(&mut w, p, &[p.y + 10.0, p.y + 40.0]);
    let l = w.params.lines();
    let f = (l[7] - l[0]) / (l0[7] - l0[0]);
    assert!((l[7] - (l0[7] - 40.0 * px(rect, v))).abs() < 1e-6 * l0[7]);
    for i in 0..8 {
        let want = l0[0] + (l0[i] - l0[0]) * f;
        assert!((l[i] - want).abs() < 1e-6 * want.abs(), "line {i}: {l:?}");
    }
    // The bottom ▶ up by 30 pt likewise.
    let v = view(&w);
    let l0 = w.params.lines();
    let p = Pos2::new(rect.left() + 4.0, y_of(rect, v, l0[0]));
    rig.drag(&mut w, p, &[p.y - 10.0, p.y - 30.0]);
    let l = w.params.lines();
    let f = (l[7] - l[0]) / (l0[7] - l0[0]);
    for i in 0..8 {
        let want = l[0] + (l0[i] - l0[0]) * f;
        assert!((l[i] - want).abs() < 1e-6 * want.abs(), "line {i}: {l:?}");
    }
    rig.settle(&mut w);
    // Equal spacing (next to the count).
    let s0 = rig.starts;
    let (lo, hi) = (w.params.lo, w.params.hi);
    let (r, en) = rig.find(accesskit::Role::Button, "Equal spacing")[0];
    assert!(en);
    rig.click(&mut w, r.center());
    assert!(w.params.level_lines.is_none(), "reset");
    assert_eq!((w.params.lo, w.params.hi), (lo, hi), "markers stay");
    rig.settle(&mut w);
    assert_eq!(rig.starts - s0, 1, "demodulated once");
    assert!(!rig.find(accesskit::Role::Button, "Equal spacing")[0].1);
    // More ▾ → Equal spacing.
    let v = view(&w);
    let l = w.params.lines();
    let p = Pos2::new(strip_x(rect), y_of(rect, v, l[5]));
    rig.drag(&mut w, p, &[p.y + 4.0, p.y + 9.0]);
    assert!(w.params.level_lines.is_some());
    rig.frame(&mut w, Vec::new());
    let (m, _) = rig.find(accesskit::Role::Button, "More ▾")[0];
    rig.click(&mut w, m.center());
    let all = rig.find(accesskit::Role::Button, "Equal spacing");
    assert_eq!(all.len(), 2, "More ▾ has its own: {all:?}");
    // The menu opens below the top bar: the lower one is the menu's.
    let (mr, _) = all
        .iter()
        .copied()
        .max_by(|a, b| a.0.top().total_cmp(&b.0.top()))
        .unwrap();
    rig.click(&mut w, mr.center());
    assert!(
        w.params.level_lines.is_none(),
        "More ▾ Equal spacing resets"
    );
}

/// FSK-2: the Equal spacing button is shown disabled (only > 2 levels).
#[test]
fn equal_spacing_disabled_for_fsk2() {
    let g = make_sig(2, 1200.0, 1200.0, 0.5, 5, None);
    let mut w = win(&g, 2);
    let mut rig = Rig::new();
    rig.settle(&mut w);
    w.params.level_lines = Some(vec![w.params.lo, w.params.hi]);
    rig.frame(&mut w, Vec::new());
    let b = rig.find(accesskit::Role::Button, "Equal spacing");
    assert_eq!(b.len(), 1);
    assert!(!b[0].1, "disabled for FSK-2");
}

// ------------------------------------------------------------------ dense MFSK

/// Dense MFSK-64 / MFSK-128 in the ≈ 350 pt display: the top ▶ narrows the span exactly
/// with the pointer, an inner line moves (≥ 1 pt) without crossing its neighbours, and a
/// press between two lines in the strip still moves all.
#[test]
fn dense_mfsk_markers_and_inner_lines() {
    let g = make_sig(8, 1200.0, 600.0, 0.5, 21, None);
    for m in [64u32, 128] {
        let mut w = win(&g, m);
        let mut rig = Rig::new();
        rig.settle(&mut w);
        let rect = rig.disp(&w);
        let v = view(&w);
        let spacing = min_gap_pt(&w.params.lines(), rect, v);
        println!(
            "MFSK-{m}: display {:.0} pt, spacing {spacing:.2} pt",
            rect.height()
        );
        assert!(rect.height() > 300.0 && rect.height() < 400.0);
        // Top ▶ 40 pt down.
        let (lo, hi) = (w.params.lo, w.params.hi);
        let p = Pos2::new(rect.left() + 4.0, y_of(rect, v, hi));
        rig.press(&mut w, p);
        assert_eq!(
            w.lv_drag.as_ref().unwrap().grab,
            LvGrab::Line(m as usize - 1)
        );
        rig.move_to(&mut w, p + Vec2::new(0.0, 20.0));
        rig.move_to(&mut w, p + Vec2::new(0.0, 40.0));
        let want = hi - 40.0 * px(rect, v);
        assert!(
            (w.params.hi - want).abs() < 1e-6 * hi,
            "{} vs {want}",
            w.params.hi
        );
        assert_eq!(w.params.lo, lo);
        rig.release(&mut w, p + Vec2::new(0.0, 40.0));
        // Inner line m/2: up by 5 pt moves it (clamped before its neighbour).
        let v = view(&w);
        let l0 = w.params.lines();
        let i = m as usize / 2;
        let p = Pos2::new(strip_x(rect), y_of(rect, v, l0[i]));
        rig.press(&mut w, p);
        assert_eq!(
            w.lv_drag.as_ref().unwrap().grab,
            LvGrab::Line(i),
            "MFSK-{m}"
        );
        rig.move_to(&mut w, p + Vec2::new(0.0, -5.0));
        let l = w.params.lines();
        let moved = (l[i] - l0[i]) / px(rect, v);
        let gap = min_gap_pt(&l, rect, v);
        println!("MFSK-{m}: inner line moved {moved:.2} pt, smallest gap {gap:.2} pt");
        assert!(moved >= 1.0, "MFSK-{m}: moved {moved}");
        assert!(gap >= f64::from(LV_GAP_FLOOR) - 1e-6);
        assert!(l.windows(2).all(|x| x[1] > x[0]));
        rig.release(&mut w, p + Vec2::new(0.0, -5.0));
        // Bottom ▶ far up: the span narrows but the lines never cross.
        let v = view(&w);
        let l0 = w.params.lines();
        let p = Pos2::new(rect.left() + 4.0, y_of(rect, v, l0[0]));
        rig.drag(&mut w, p, &[p.y - 10.0, -3000.0]);
        let l = w.params.lines();
        println!(
            "MFSK-{m}: bottom ▶ pushed up: span {:.1} → {:.1} pt, smallest gap {:.2} pt",
            (l0[l0.len() - 1] - l0[0]) / px(rect, v),
            (l[l.len() - 1] - l[0]) / px(rect, v),
            min_gap_pt(&l, rect, v)
        );
        assert!(l[l.len() - 1] - l[0] < l0[l0.len() - 1] - l0[0]);
        assert!(l.windows(2).all(|x| x[1] > x[0]));
    }
}

// ------------------------------------------------------------------ FSK-2

/// FSK-2: the decision line moves with the pointer, stays one gap inside the markers, wins
/// a tie with a marker it sits on; a click without motion changes nothing.
#[test]
fn fsk2_decision_line() {
    let g = make_sig(2, 1200.0, 1200.0, 0.5, 5, None);
    let mut w = win(&g, 2);
    let mut rig = Rig::new();
    rig.settle(&mut w);
    let (s0, _) = ser(w.result.as_ref().unwrap(), &g.src, g.sps);
    println!("FSK-2 SER {s0:.5}");
    assert!(s0 < 1e-3);
    let rect = rig.disp(&w);
    let v = view(&w);
    let (lo, hi) = (w.params.lo, w.params.hi);
    let t = decision_line(&w.params).unwrap();
    let p = Pos2::new(rect.center().x, y_of(rect, v, t));
    // Click: nothing.
    let before = w.params.clone();
    let s = rig.starts;
    rig.drag(&mut w, p, &[]);
    rig.frame(&mut w, Vec::new());
    assert_eq!(w.params, before);
    assert_eq!(rig.starts, s, "no demodulation for a click");
    // Drag: with the pointer, then clamped below the top marker / above the bottom one.
    rig.press(&mut w, p);
    assert_eq!(w.lv_drag.as_ref().unwrap().grab, LvGrab::Decision);
    rig.move_to(&mut w, p + Vec2::new(0.0, -20.0));
    let want = t + 20.0 * px(rect, v);
    assert!((w.params.threshold.unwrap() - want).abs() < 1e-6 * want);
    rig.move_to(&mut w, Pos2::new(p.x, -2000.0));
    let gap = f64::from(LV_MIN_GAP) * px(rect, v);
    assert!((w.params.threshold.unwrap() - (hi - gap)).abs() < 1e-6 * hi);
    rig.move_to(&mut w, Pos2::new(p.x, 3000.0));
    assert!((w.params.threshold.unwrap() - (lo + gap)).abs() < 1e-6 * hi);
    assert_eq!((w.params.lo, w.params.hi), (lo, hi), "markers stay");
    assert_eq!(rig.starts, s);
    rig.release(&mut w, Pos2::new(p.x, 3000.0));
    rig.settle(&mut w);
    assert_eq!(rig.starts - s, 1);
    // Decision line on the bottom marker: the press takes the decision line.
    w.params.threshold = Some(lo);
    let v = view(&w);
    for x in [rect.left() + 4.0, rect.center().x, rect.right() - 5.0] {
        let p = Pos2::new(x, y_of(rect, v, lo));
        rig.press(&mut w, p);
        assert_eq!(w.lv_drag.as_ref().unwrap().grab, LvGrab::Decision, "x {x}");
        rig.move_to(&mut w, p + Vec2::new(0.0, -3.0));
        rig.move_to(&mut w, p + Vec2::new(0.0, -10.0));
        assert_eq!(w.params.lo, lo, "marker stays");
        assert!(w.params.threshold.unwrap() > lo);
        rig.release(&mut w, p + Vec2::new(0.0, -10.0));
        w.params.threshold = Some(lo);
    }
    // FSK-2 markers drag: the decision line is pushed along and stays inside.
    w.params.threshold = Some(lo + 0.8 * (hi - lo));
    let v = view(&w);
    let p = Pos2::new(rect.left() + 4.0, y_of(rect, v, hi));
    rig.drag(&mut w, p, &[p.y + 10.0, 3000.0]);
    let (l, h, th) = (w.params.lo, w.params.hi, w.params.threshold.unwrap());
    println!("FSK-2 top ▶ pushed down: lo {l:.1} hi {h:.1} threshold {th:.1}");
    assert!(h > l && th >= l && th <= h, "{l} {h} {th}");
}

// ------------------------------------------------------------------ trace display

/// Signal trace display (popup): a level line follows the pointer, the plot's Y range is
/// frozen during the drag, the lines keep their gap, one demodulation on the release.
#[test]
fn trace_display_line_drag() {
    let (_g, mut w, mut rig) = mfsk8();
    w.display = FskDisplay::Trace;
    rig.settle(&mut w);
    rig.frame(&mut w, Vec::new());
    let tr = w.tr_last.expect("trace plot drawn");
    let b0 = (tr.bounds().min()[1], tr.bounds().max()[1]);
    let ppx = (b0.1 - b0.0) / f64::from(tr.frame().height());
    let l0 = w.params.lines();
    let x = tr.frame().center().x;
    let p = Pos2::new(x, tr.position_from_point_y(l0[4]));
    let s0 = rig.starts;
    rig.press(&mut w, p);
    assert_eq!(w.tr_drag.as_ref().unwrap().grab, LvGrab::Line(4));
    for k in 1..=60 {
        let dy = 30.0 * (k as f32 * 0.2).sin();
        rig.move_to(&mut w, p + Vec2::new(0.0, dy));
        let t = w.tr_last.unwrap();
        assert_eq!((t.bounds().min()[1], t.bounds().max()[1]), b0, "frame {k}");
        let l = w.params.lines();
        if dy.abs() > 1.5 {
            let want = l0[4] - f64::from(dy) * ppx;
            let lim_lo = l0[3] + f64::from(LV_MIN_GAP) * ppx;
            let lim_hi = l0[5] - f64::from(LV_MIN_GAP) * ppx;
            let want = want.clamp(lim_lo, lim_hi);
            assert!(
                (l[4] - want).abs() < 1e-6 * want,
                "frame {k}: {} vs {want}",
                l[4]
            );
        }
        assert_eq!(rig.starts, s0, "no demodulation during the drag");
    }
    rig.release(&mut w, p + Vec2::new(0.0, 30.0 * (60.0f32 * 0.2).sin()));
    rig.settle(&mut w);
    assert_eq!(rig.starts - s0, 1, "one demodulation");
}

// ------------------------------------------------------------------ zoom, modes, session

/// ▲▼ / ▼▲ drop the range kept after a drag and fit the lines at the new zoom; the full
/// view fits at zoom 1.
#[test]
fn zoom_buttons_refit_after_a_drag() {
    let (_g, mut w, mut rig) = mfsk8();
    let rect = rig.disp(&w);
    let v = view(&w);
    let p = Pos2::new(rect.left() + 4.0, y_of(rect, v, w.params.hi));
    rig.drag(&mut w, p, &[p.y + 10.0, p.y + 30.0]);
    assert!(w.lv_view.is_some(), "range of the drag kept");
    assert_eq!(w.value_range(), v);
    let fit = |w: &FskWin| {
        let l = w.params.lines();
        let step = (l[7] - l[0]) / 7.0;
        let c = 0.5 * (l[0] + l[7]);
        let half = (0.5 * (l[7] - l[0]) + 0.8 * step) / w.vzoom;
        (c - half, c + half)
    };
    // ▼▲ first (shrink: the markers stay visible and can be dragged), then ▲▼ back to 1.
    for (label, z) in [("▼▲", 1.0 / 1.5), ("▲▼", 1.0)] {
        rig.frame(&mut w, Vec::new());
        let b = rig.find(accesskit::Role::Button, label);
        assert_eq!(b.len(), 1, "{label}");
        rig.click(&mut w, b[0].0.center());
        assert!((w.vzoom - z).abs() < 1e-12, "{label}: {}", w.vzoom);
        assert!(w.lv_view.is_none());
        let (a, b) = (w.value_range(), fit(&w));
        assert!(
            (a.0 - b.0).abs() < 1e-9 && (a.1 - b.1).abs() < 1e-9,
            "{label}"
        );
        let y = y_of(rect, a, w.params.hi);
        rig.drag(
            &mut w,
            Pos2::new(rect.left() + 4.0, y),
            &[y + 5.0, y + 10.0],
        );
        assert!(w.lv_view.is_some());
    }
    w.vzoom = 2.0;
    w.full_view();
    assert_eq!(w.vzoom, 1.0);
    assert!(w.lv_view.is_none());
    let (a, b) = (w.value_range(), fit(&w));
    assert!((a.0 - b.0).abs() < 1e-9 && (a.1 - b.1).abs() < 1e-9);
}

/// Double half-wave (More ▾ check box) and Raw: the ▶ drag follows the pointer with the
/// frozen mapping and demodulates once.
#[test]
fn double_half_wave_and_raw_marker_drag() {
    let (_g, mut w, mut rig) = mfsk8();
    // Raw (top bar check box).
    rig.frame(&mut w, Vec::new());
    let (r, _) = rig.find(accesskit::Role::CheckBox, "Raw")[0];
    rig.click(&mut w, r.center());
    assert_eq!(w.format, BitFormat::Hex);
    // Double half-wave (More ▾).
    let (m, _) = rig.find(accesskit::Role::Button, "More ▾")[0];
    rig.click(&mut w, m.center());
    let (c, _) = *rig
        .find(accesskit::Role::CheckBox, "Double half-wave")
        .first()
        .expect("Double half-wave in More ▾");
    rig.click(&mut w, c.center());
    assert!(w.params.rectify);
    // Close the menu.
    rig.click(&mut w, Pos2::new(1500.0, 900.0));
    rig.settle(&mut w);
    let rect = rig.disp(&w);
    for i in [7usize, 0] {
        let v = view(&w);
        let l0 = w.params.lines();
        let p = Pos2::new(rect.left() + 4.0, y_of(rect, v, l0[i]));
        let s0 = rig.starts;
        rig.press(&mut w, p);
        assert_eq!(w.lv_drag.as_ref().unwrap().grab, LvGrab::Line(i));
        for k in 1..=20 {
            rig.move_to(&mut w, p + Vec2::new(0.0, -(k as f32)));
            assert_eq!(rig.starts, s0);
        }
        let l = w.params.lines();
        let want = l0[i] + 20.0 * px(rect, v);
        assert!(
            (l[i] - want).abs() < 1e-6 * want.abs().max(1.0),
            "{} vs {want}",
            l[i]
        );
        rig.release(&mut w, p + Vec2::new(0.0, -20.0));
        rig.settle(&mut w);
        assert_eq!(rig.starts - s0, 1);
        assert!(w.result.as_ref().unwrap().params.rectify);
    }
    assert_eq!(w.format, BitFormat::Hex);
    assert!(w.bits().is_some_and(|b| !b.text.is_empty()));
}

/// Moved levels survive a session (JSON) and the restored window demodulates with them.
#[test]
fn session_keeps_moved_levels() {
    let (g, mut w, mut rig) = mfsk8();
    let rect = rig.disp(&w);
    let v = view(&w);
    let l = w.params.lines();
    let p = Pos2::new(strip_x(rect), y_of(rect, v, l[3]));
    rig.drag(&mut w, p, &[p.y - 4.0, p.y - 9.0]);
    let p = Pos2::new(rect.left() + 4.0, y_of(rect, v, w.params.hi));
    rig.drag(&mut w, p, &[p.y + 4.0, p.y + 12.0]);
    rig.settle(&mut w);
    let want = w.params.lines();
    let json = serde_json::to_string(&w.session_state()).unwrap();
    let st: FskState = serde_json::from_str(&json).unwrap();
    let mut w2 = win(&g, 8);
    w2.restore_session(&st);
    let mut rig2 = Rig::new();
    rig2.settle(&mut w2);
    assert_eq!(w2.params, w.params);
    assert_eq!(w2.result.as_ref().unwrap().lines, want);
}

/// Focus lost mid-drag (MFSK-8, whole window): the drag ends, one demodulation, no new drag
/// from the same press; after a release the next press drags again.
#[test]
fn focus_loss_mid_drag() {
    let (_g, mut w, mut rig) = mfsk8();
    let rect = rig.disp(&w);
    let v = view(&w);
    let p = Pos2::new(rect.left() + 4.0, y_of(rect, v, w.params.hi));
    let s0 = rig.starts;
    rig.press(&mut w, p);
    for k in 1..=10 {
        rig.move_to(&mut w, p + Vec2::new(0.0, k as f32));
    }
    let hi = w.params.hi;
    rig.focused = false;
    rig.frame(&mut w, Vec::new());
    assert!(w.lv_drag.is_none(), "drag ended by the focus loss");
    rig.focused = true;
    for k in 11..=20 {
        rig.move_to(&mut w, p + Vec2::new(0.0, k as f32));
        assert!(w.lv_drag.is_none(), "no new drag from the same press");
    }
    assert_eq!(w.params.hi, hi);
    rig.release(&mut w, p + Vec2::new(0.0, 20.0));
    rig.settle(&mut w);
    assert_eq!(rig.starts - s0, 1, "one demodulation");
    let v = view(&w);
    let p = Pos2::new(rect.left() + 4.0, y_of(rect, v, w.params.hi));
    rig.press(&mut w, p);
    assert!(w.lv_drag.is_some(), "a new press drags");
    rig.move_to(&mut w, p + Vec2::new(0.0, 6.0));
    assert!(w.params.hi < hi);
    rig.release(&mut w, p + Vec2::new(0.0, 6.0));
}

// ------------------------------------------------------------------ performance

/// 60-frame drags of an inner line, a ▶ and all levels: no demodulation job during any of
/// them, one per release.
#[test]
fn sixty_frame_drags_start_one_job_each() {
    let (_g, mut w, mut rig) = mfsk8();
    let rect = rig.disp(&w);
    let mut per = Vec::new();
    for what in ["inner", "marker", "all"] {
        let v = view(&w);
        let l = w.params.lines();
        let p = match what {
            "inner" => Pos2::new(rect.center().x, y_of(rect, v, l[3])),
            "marker" => Pos2::new(rect.left() + 4.0, y_of(rect, v, l[7])),
            _ => Pos2::new(
                rect.left() + 4.0,
                0.5 * (y_of(rect, v, l[5]) + y_of(rect, v, l[6])),
            ),
        };
        let s0 = rig.starts;
        let t0 = Instant::now();
        rig.press(&mut w, p);
        for k in 1..=60 {
            rig.move_to(
                &mut w,
                p + Vec2::new(0.0, 8.0 * (k as f32 * 0.3).sin() + 2.0),
            );
        }
        let during = rig.starts - s0;
        let ms = t0.elapsed().as_secs_f64() * 1e3 / 61.0;
        rig.release(&mut w, p + Vec2::new(0.0, 4.0));
        rig.settle(&mut w);
        let total = rig.starts - s0;
        println!("{what}: {during} jobs during 60 frames, {total} in all, {ms:.2} ms/frame");
        per.push((what, during, total));
        assert_eq!(during, 0, "{what}");
        assert_eq!(total, 1, "{what}");
    }
}

/// U-34 (review): the doubled ▶ of the outer level lines must not take the "move all" gap in
/// dense MFSK — MFSK-16 with the lines 8 pt apart, a press in the strip 12 pt inside line 0
/// (between lines 1 and 2) grabs all levels; on the drawn ▶ at the line it still grabs line
/// 0, and with sparse lines the whole drawn triangle grabs it.
#[test]
fn u34_dense_mfsk_keeps_the_move_all_gap() {
    // Options ▸ Cursor marks ▸ Large (the doubled ▶).
    crate::marker_tri::set_mark_size(crate::marker_tri::MarkSize::Large);
    let g = make_sig(16, 600.0, 200.0, 0.2, 31, None);
    let mut w = win(&g, 16);
    w.params.levels = 16;
    w.params.level_lines = None;
    w.params.threshold = None;
    (w.params.lo, w.params.hi) = (0.0, 15.0);
    let rect = Rect::from_min_size(Pos2::new(10.0, 10.0), Vec2::new(600.0, 15.0 * 8.0 + 40.0));
    let num_x = rect.right() - 30.0;
    // 8 pt per level: the 120 pt between lo and hi, 20 pt margins.
    let px = 15.0 / 120.0;
    let view = (-20.0 * px, 15.0 + 20.0 * px);
    let y0 = y_of(rect, view, 0.0);
    for x in [rect.left() + 1.0, rect.left() + 4.0, rect.left() + 8.0] {
        assert_eq!(
            w.lv_pick(Pos2::new(x, y0 - 12.0), rect, num_x, view),
            LvGrab::All,
            "x {x}: the gap between lines 1 and 2"
        );
        assert_eq!(
            w.lv_pick(Pos2::new(x, y0 - 1.0), rect, num_x, view),
            LvGrab::Line(0),
            "x {x}: on line 0"
        );
    }
    // Sparse (two levels): 12 pt from the line on the drawn ▶ near the edge grabs it; near
    // the tip only the old 7 pt.
    (w.params.levels, w.params.lo, w.params.hi) = (2, 0.0, 15.0);
    let ya = y_of(rect, view, 0.0);
    assert_eq!(
        w.lv_pick(Pos2::new(rect.left() + 1.0, ya - 12.0), rect, num_x, view),
        LvGrab::Line(0)
    );
    let past = rect.left() + lv_tri().outer_depth() - 1.0;
    assert_ne!(
        w.lv_pick(Pos2::new(past, ya - 12.0), rect, num_x, view),
        LvGrab::Line(0)
    );
    assert_eq!(
        w.lv_pick(Pos2::new(past, ya - 6.5), rect, num_x, view),
        LvGrab::Line(0)
    );
}
