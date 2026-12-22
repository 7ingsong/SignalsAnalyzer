//! Tester's GitHub #49 / O-39 "No flicker" / O-30 own-grid line / O-45 tests, written against
//! REQUIREMENTS.md independently of the developer's `o45_tests.rs`.
//!
//! Part 1 (layout): the spectrum plot, the matrix and the constellation box keep their rects
//! in every frame of a playback — windows of 800…1500 px at UI zoom 1.0 / 1.25 / 1.5, Each /
//! Start+ playback, a First / Last range across the own-grid section, the Loop wrap, a channel
//! analysis running and landing, the shift-warning and typed-reference lines — and the kept
//! row heights start again after a resize, a text-size change or another LU, but not after an
//! O-45 rerun.
//!
//! Part 2 (O-45 workflow, real egui events on the Virtual shift field): drag (no rerun per
//! frame, one at the release), typed + Enter, keyboard / wheel steps, coalescing of rapid
//! commits, a commit equal to the analysed shift, Auto during a pending rerun, Reset to ADP
//! shift during Loop, the busy panel's Stop, a failed analysis, a window closed with a pending
//! rerun, and non-Loop behaviour.
//!
//! Signal (part 1 and most of part 2): `sa gen` OFDM, 8 kHz, LU 256 / LG 32 (31.25 Hz
//! spacing), 50 QPSK channels from bin 12; 45 symbols on the channel grid, then 20 symbols
//! 12.5 Hz (0.4 bin) off it and 50 samples early (their spectrum gets O-30's `own grid`
//! note), 18 dB. Auto / Reset tests use the O-33 tester's HF-modem-like record with ADP.

use super::*;
use egui::{Event, Key, Modifiers, MouseWheelSource, MouseWheelUnit, PointerButton, TouchPhase};
use sa_core::Samples;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

const SR: f64 = 8000.0;
const LU: usize = 256;
const LG: usize = 32;
const MAIN: usize = 45;
const TAIL: usize = 20;

fn burst(symbols: usize, offset: f64, seed: u64) -> Vec<f32> {
    let mut p = sa_gen::OfdmParams::test2();
    (p.fd, p.sample_rate) = (SR, SR);
    (p.lu, p.lg, p.channels, p.first_bin) = (LU, LG, 50, 12);
    p.modulation = sa_gen::OfdmModulation::Qpsk;
    (p.symbols, p.seed, p.amp, p.offset_hz) = (symbols, seed, 0.25, offset);
    match sa_gen::ofdm(&p) {
        Samples::Real(v) => v.to_vec(),
        Samples::Complex(_) => unreachable!(),
    }
}

fn record() -> Signal {
    let mut x = burst(MAIN, 0.0, 11);
    x.truncate(x.len() - 50);
    x.extend(burst(TAIL, 12.5, 2024));
    let x = sa_gen::add_awgn(&Samples::Real(x.into()), 18.0, 5);
    Signal::new(x, SR, "o45t")
}

#[derive(Debug, Clone)]
struct Node {
    role: egui::Role,
    label: Option<String>,
    rect: Rect,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Layout {
    plot: Rect,
    matrix: Rect,
    constellation: Rect,
}

/// One OFDM window as the whole screen of a window of `px` pixels at UI zoom `zoom`.
struct T {
    ctx: egui::Context,
    w: OfdmWin,
    time: f64,
    px: Vec2,
    zoom: f32,
    nodes: Vec<Node>,
}

impl T {
    fn new(px: Vec2) -> T {
        let w = OfdmWin::new(7, DocId(7), "o45t", record(), Selection::default());
        let mut t = T {
            ctx: egui::Context::default(),
            w,
            time: 0.0,
            px,
            zoom: 1.0,
            nodes: Vec::new(),
        };
        t.wait("prepare");
        t
    }

    fn set_zoom(&mut self, zoom: f32) {
        self.zoom = zoom;
        self.ctx.set_zoom_factor(zoom);
        self.frames(3);
    }

    fn wait(&mut self, what: &str) {
        let t0 = Instant::now();
        while !self.w.is_settled() {
            assert!(
                t0.elapsed() < Duration::from_secs(180),
                "{what}: did not settle ({:?})",
                self.w.error
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn frame(&mut self, events: Vec<Event>) {
        self.time += 0.03;
        let input = egui::RawInput {
            // The integration passes the screen in points: pixels / zoom.
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, self.px / self.zoom)),
            time: Some(self.time),
            events,
            ..Default::default()
        };
        let w = &mut self.w;
        self.ctx.enable_accesskit();
        let out = self.ctx.run_ui(input, |ui| {
            let _ = w.ui(ui);
        });
        self.nodes = out
            .platform_output
            .accesskit_update
            .as_ref()
            .map(|u| {
                u.nodes
                    .iter()
                    .filter_map(|(_, n)| {
                        let b = n.bounds()?;
                        Some(Node {
                            role: n.role(),
                            label: n.label().or(n.value()).map(str::to_string),
                            rect: Rect::from_min_max(
                                Pos2::new(b.x0 as f32, b.y0 as f32),
                                Pos2::new(b.x1 as f32, b.y1 as f32),
                            ),
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();
        out.drop_without_applying_deltas();
    }

    fn frames(&mut self, n: usize) {
        for _ in 0..n {
            self.frame(Vec::new());
        }
    }

    fn params(&self, offset: f64) -> ChannelParams {
        let mut c = ChannelParams::new(LU, LG, (LU + LG) as f64, LG as f64);
        c.offset_hz = offset;
        c
    }

    fn analyze_with(&mut self, c: ChannelParams) {
        self.w.chp = Some(c);
        self.w.start_channels();
        self.wait("channels");
        self.w.tab = Tab::Channels;
        self.frames(3);
    }

    fn analyze(&mut self, offset: f64) {
        let c = self.params(offset);
        self.analyze_with(c);
    }

    fn layout(&self) -> Layout {
        let p = self.w.ch_probe().expect("channels drawn");
        Layout {
            plot: p.plot,
            matrix: p.matrix,
            constellation: p.constellation,
        }
    }

    fn offset(&self) -> f64 {
        self.w.ch.as_ref().unwrap().params.offset_hz
    }

    fn job_id(&self) -> Option<u64> {
        self.w.ch_job.as_ref().map(|j| j.id())
    }

    fn field(&self) -> Rect {
        shift_field(&self.nodes)
    }

    fn key(&mut self, key: Key, modifiers: Modifiers) {
        for pressed in [true, false] {
            self.frame(vec![Event::Key {
                key,
                physical_key: None,
                pressed,
                repeat: false,
                modifiers,
            }]);
        }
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
    }

    /// One wheel notch (up positive) at `p`, after pointing at it (U-39 latching).
    fn wheel(&mut self, p: Pos2, notches: f32) {
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(p + Vec2::new(-6.0, 0.0))]);
        self.frame(vec![Event::PointerMoved(p)]);
        self.frame(vec![Event::MouseWheel {
            unit: MouseWheelUnit::Line,
            delta: Vec2::new(0.0, notches),
            phase: TouchPhase::Move,
            source: MouseWheelSource::Wheel,
            modifiers: Modifiers::NONE,
        }]);
    }

    /// The last digit of the shift field.
    fn last_digit(&self) -> Pos2 {
        let f = self.field();
        Pos2::new(f.right() - 3.0, f.center().y)
    }

    fn has_button(&self, label: &str) -> bool {
        self.nodes
            .iter()
            .any(|n| n.role == egui::Role::Button && n.label.as_deref() == Some(label))
    }

    fn start_loop(&mut self, speed: f64) {
        self.w.play_loop = true;
        self.w.play_speed = speed;
        self.w.press_show();
        self.frames(2);
        assert!(self.w.playing.is_some(), "playing");
    }
}

/// The Virtual shift spin button (right of its label, on its line).
fn shift_field(nodes: &[Node]) -> Rect {
    let label = nodes
        .iter()
        .find(|n| n.role == egui::Role::Label && n.label.as_deref() == Some("Virtual shift"))
        .expect("Virtual shift label")
        .rect;
    nodes
        .iter()
        .filter(|n| {
            n.role == egui::Role::SpinButton
                && n.rect.left() >= label.right() - 1.0
                && (n.rect.center().y - label.center().y).abs() < 6.0
        })
        .min_by(|a, b| a.rect.left().total_cmp(&b.rect.left()))
        .expect("Virtual shift field")
        .rect
}

/// The window's analysis at shift `offset` as a job that ends (with the result, or with
/// `fail`'s error) only once `gate` is set.
fn gated(w: &mut OfdmWin, offset: f64, gate: &Arc<AtomicBool>, fail: bool) {
    let pr = w.prep.clone().unwrap();
    let mut p = w.chp.unwrap();
    p.offset_hz = offset;
    p.phase_origin = w.ct_start.min(pr.z.len()) as f64;
    let from = w.channels_from_sample(pr.z.len());
    let a = channels_from(&pr.z, pr.sr, pr.real, &p, from, &sa_dsp::no_progress).unwrap();
    a.prepare_equalisation();
    let a = Arc::new(a);
    let gate = gate.clone();
    w.set_ch_job(sa_jobs::spawn("tester gated channels", move |ctx| {
        while !gate.load(Ordering::SeqCst) {
            ctx.check()?;
            std::thread::sleep(Duration::from_millis(2));
        }
        Ok(if fail {
            Err("tester: analysis failed".to_string())
        } else {
            Ok(a)
        })
    }));
}

/// Frames until no channel job is left (then a few more); the ids of the jobs seen.
fn drain(t: &mut T, what: &str) -> Vec<u64> {
    let mut ids = Vec::new();
    let t0 = Instant::now();
    while let Some(id) = t.job_id() {
        if ids.last() != Some(&id) {
            ids.push(id);
        }
        assert!(t0.elapsed() < Duration::from_secs(120), "{what}");
        std::thread::sleep(Duration::from_millis(2));
        t.frame(Vec::new());
    }
    t.frames(3);
    ids
}

/// The same place and size within 0.25 point (sub-pixel float noise of a few hundredths of a
/// point in the plot's width is seen at UI zoom 1.5; invisible).
fn same(a: &Layout, b: &Layout) -> bool {
    let r = |x: Rect, y: Rect| (x.min - y.min).length() < 0.25 && (x.max - y.max).length() < 0.25;
    r(a.plot, b.plot) && r(a.matrix, b.matrix) && r(a.constellation, b.constellation)
}

fn assert_frames_stable(t: &mut T, n: usize, want: Layout, what: &str) -> Vec<usize> {
    let mut seen = Vec::new();
    for i in 0..n {
        t.frame(Vec::new());
        seen.push(t.w.cur_symbol);
        let got = t.layout();
        assert!(
            same(&got, &want),
            "{what}: frame {i}, symbol {} moved the graphs\n  got  {got:?}\n  want {want:?}",
            t.w.cur_symbol
        );
    }
    seen
}

/// (frame, symbol, plot top moved, constellation top moved).
type Move = (usize, usize, f32, f32);

/// The first frame of a playback whose layout differs from `want`: (frame, symbol, plot top
/// moved, constellation top moved).
fn first_move(t: &mut T, n: usize, want: Layout) -> (Option<Move>, Vec<usize>) {
    let mut seen = Vec::new();
    for i in 0..n {
        t.frame(Vec::new());
        seen.push(t.w.cur_symbol);
        let l = t.layout();
        if !same(&l, &want) {
            return (
                Some((
                    i,
                    t.w.cur_symbol,
                    l.plot.top() - want.plot.top(),
                    l.constellation.top() - want.constellation.top(),
                )),
                seen,
            );
        }
    }
    (None, seen)
}

fn wrapped(seen: &[usize]) -> bool {
    seen.windows(2).any(|w| w[1] < w[0])
}

// ======================================================================= part 1: layout

/// Precondition of the layout tests: the end section is on its own grid (the `own grid` note
/// of O-30 shows on its symbols only).
#[test]
fn record_has_an_own_grid_end_section() {
    let mut t = T::new(Vec2::new(1294.0, 760.0));
    t.analyze(0.0);
    let a = t.w.ch.clone().unwrap();
    let pr = t.w.prep.clone().unwrap();
    assert!(a.nsym >= MAIN + TAIL - 2, "nsym {}", a.nsym);
    assert!(symbol_spectrum_shown(&pr.z, &a, 5).own_grid.is_none());
    assert!(
        symbol_spectrum_shown(&pr.z, &a, MAIN + 4)
            .own_grid
            .is_some(),
        "no own-grid note on the end section"
    );
}

/// O-39 No flicker: Loop playback over both sections and the wrap, in windows of 760…1600 px
/// (every 40 px) at UI zoom 1.0 / 1.25 / 1.5 (down to 507 points wide): the graphs never
/// move from the frame before Show on. The graphs keep a usable size. All moving cases are
/// listed in the failure.
#[test]
fn playback_stable_across_widths_and_zoom() {
    let mut t = T::new(Vec2::new(1294.0, 760.0));
    t.analyze(0.0);
    let mut bad = Vec::new();
    for zoom in [1.0f32, 1.25, 1.5] {
        t.set_zoom(zoom);
        for width in (760..=1600).step_by(40) {
            let width = width as f32;
            let what = format!("{width} px, zoom {zoom}");
            t.w.press_break();
            t.px = Vec2::new(width, 760.0);
            t.w.play_loop = true;
            t.w.const_first = Some(0);
            t.w.const_last = None;
            t.w.cur_symbol = 0;
            t.frames(3);
            let want = t.layout();
            assert!(want.plot.height() >= 40.0, "{what}: {want:?}");
            assert!(want.constellation.height() > 50.0, "{what}: {want:?}");
            t.w.play_speed = 150.0;
            t.w.press_show();
            let (moved, seen) = first_move(&mut t, 70, want);
            if let Some((i, k, dp, dc)) = moved {
                bad.push(format!(
                    "{what}: frame {i} symbol {k}: plot top {dp:+.1}, constellation top {dc:+.1}"
                ));
            } else {
                assert!(wrapped(&seen), "{what}: no Loop wrap {seen:?}");
                assert!(seen.iter().any(|&k| k >= MAIN + 2), "{what}: end section");
            }
        }
    }
    assert!(bad.is_empty(), "the graphs moved:\n{}", bad.join("\n"));
}

/// GitHub #49 minimal repro: 800 px window, zoom 1.0. The spectrum title `FFT spectrum of
/// symbol k (…)` gains a digit at symbol 10 and its row wraps (the `dB` button goes to a
/// second line): the plot and the matrix move down by one line.
#[test]
fn spectrum_title_digit_does_not_move_graphs() {
    let mut t = T::new(Vec2::new(800.0, 760.0));
    t.analyze(0.0);
    t.w.cur_symbol = 9;
    t.frames(3);
    let want = t.layout();
    // One symbol step (▶ / PgDn behave the same; the playback goes through it too).
    t.w.cur_symbol = 10;
    t.frames(2);
    let got = t.layout();
    assert!(
        same(&got, &want),
        "symbol 9 -> 10 moved the graphs\n  got  {got:?}\n  want {want:?}"
    );
}

/// GitHub #49 minimal repro: 800 px window at zoom 1.25 (640 points), Loop ticked, the
/// default speed 300 sym/s: pressing Show (the button becomes Break, 2 points wider) wraps
/// the row of Show / speed / Loop (Loop goes to a second line) and moves the constellation box
/// down by a line.
#[test]
fn show_does_not_move_constellation() {
    let mut t = T::new(Vec2::new(800.0, 760.0));
    t.set_zoom(1.25);
    t.analyze(0.0);
    t.w.play_loop = true;
    t.frames(3);
    let want = t.layout();
    assert_eq!(t.w.play_speed, 300.0, "the default speed");
    t.w.press_show();
    t.frames(2);
    let got = t.layout();
    assert!(
        same(&got, &want),
        "Show moved the graphs\n  got  {got:?}\n  want {want:?}"
    );
}

/// O-39 / O-32: Each / Start+ playback and a First / Last range across the section boundary
/// (with the Loop wrap inside the range) keep the graphs in place; so does the step-by-step
/// playback without Loop until it stops at Last.
#[test]
fn each_start_plus_and_range_playback_stable() {
    for (width, zoom) in [(820.0f32, 1.25f32), (1294.0, 1.0), (1000.0, 1.5)] {
        let mut t = T::new(Vec2::new(width, 760.0));
        t.set_zoom(zoom);
        t.analyze(0.0);
        for (each, start, first, last) in
            [(3, 1, 0, None), (2, 0, 30, Some(55)), (1, 0, 40, Some(50))]
        {
            let what = format!("{width}/{zoom}: each {each} start {start} {first}..{last:?}");
            t.w.press_break();
            t.w.each = each;
            t.w.start_plus = start;
            t.w.const_first = Some(first);
            t.w.const_last = last;
            t.w.play_loop = true;
            t.frames(3);
            let want = t.layout();
            t.w.play_speed = 200.0;
            t.w.press_show();
            let seen = assert_frames_stable(&mut t, 50, want, &what);
            assert!(wrapped(&seen), "{what}: {seen:?}");
            assert!(seen.iter().all(|&k| k >= first), "{what}: {seen:?}");
            if let Some(l) = last {
                assert!(seen.iter().all(|&k| k <= l), "{what}: {seen:?}");
            }
            // Without Loop: plays to Last and stops, the graphs still in place.
            t.w.play_loop = false;
            t.w.press_show();
            assert_frames_stable(&mut t, 40, want, &format!("{what} no loop"));
        }
    }
}

/// O-39: a channel analysis running during a narrow-window, zoomed playback (Stop + progress
/// in Analyze's slot) and landing (a new result over the same grid) keeps the graphs; the
/// previous result stays drawn until the new one is ready.
#[test]
fn analysis_running_and_landing_keeps_layout_narrow_zoomed() {
    for (width, zoom) in [(800.0f32, 1.5f32), (1294.0, 1.25)] {
        let mut t = T::new(Vec2::new(width, 760.0));
        t.set_zoom(zoom);
        t.analyze(0.0);
        t.start_loop(150.0);
        let want = t.layout();
        let gate = Arc::new(AtomicBool::new(false));
        gated(&mut t.w, 0.7, &gate, false);
        for i in 0..25 {
            t.frame(Vec::new());
            assert!(t.has_button("Stop"), "{width}/{zoom}: Stop in frame {i}");
            assert_eq!(t.offset(), 0.0, "old result still drawn");
            assert_eq!(t.layout(), want, "{width}/{zoom}: running, frame {i}");
        }
        gate.store(true, Ordering::SeqCst);
        drain(&mut t, "landing");
        assert_eq!(t.offset(), 0.7);
        assert!(t.has_button("Analyze"));
        assert_eq!(t.layout(), want, "{width}/{zoom}: landed");
        assert_frames_stable(&mut t, 30, want, "after landing");
    }
}

/// O-39 / O-33: with the shift warning and the typed-reference lines shown, playback keeps the
/// graphs; an O-45 rerun that removes the warning (the committed shift is the new typed
/// reference) keeps them too (the line's space stays).
#[test]
fn warning_and_typed_reference_lines_stable_through_rerun() {
    for width in [900.0f32, 1294.0] {
        let mut t = T::new(Vec2::new(width, 760.0));
        // A typed reference at 0 Hz and an analysis 5 Hz off it (> 5 % of 31.25 Hz): warning.
        t.w.typed_ref = Some(0.0);
        t.analyze(5.0);
        t.w.play_loop = true;
        t.frames(3);
        let warn = |t: &T| {
            t.nodes.iter().any(|n| {
                n.label
                    .as_deref()
                    .is_some_and(|l| l.contains("off the channel grid"))
            })
        };
        assert!(warn(&t), "{width}: the shift warning is shown");
        assert!(
            t.nodes.iter().any(|n| n
                .label
                .as_deref()
                .is_some_and(|l| l.starts_with("Reference: typed"))),
            "{width}: typed reference line"
        );
        let want = t.layout();
        t.start_loop(150.0);
        assert_frames_stable(&mut t, 30, want, &format!("{width}: warning shown"));
        // Commit 0.25 Hz by typing: the typed reference becomes 0.25, the warning goes.
        let f = t.field();
        t.click(f.center());
        t.key(Key::A, Modifiers::COMMAND);
        t.frame(vec![Event::Text("0.25".into())]);
        t.key(Key::Enter, Modifiers::NONE);
        assert_eq!(t.layout(), want, "{width}: commit frame");
        assert_eq!(t.w.typed_ref, Some(0.25));
        drain(&mut t, "rerun");
        assert_eq!(t.offset(), 0.25);
        assert!(!warn(&t), "{width}: the warning went");
        assert_eq!(t.layout(), want, "{width}: after the rerun");
        assert_frames_stable(&mut t, 30, want, &format!("{width}: after the rerun"));
    }
}

/// O-39: the first committed shift of a Loop playback (making the typed reference) does not
/// move the graphs, the line being reserved while Loop is ticked — also when Loop was ticked
/// with the playback already running (Show without Loop, Loop ticked during the playback).
#[test]
fn loop_ticked_during_playback_then_first_commit_stable() {
    let mut t = T::new(Vec2::new(1294.0, 760.0));
    t.analyze(0.0);
    t.w.play_speed = 40.0;
    t.w.press_show();
    t.frames(2);
    t.w.play_loop = true;
    t.frames(2);
    let want = t.layout();
    let p = t.last_digit();
    t.wheel(p, 1.0);
    assert!(t.w.typed_ref.is_some());
    assert!(t.w.ch_job.is_some(), "rerun started");
    assert_eq!(t.layout(), want, "commit frame");
    drain(&mut t, "rerun");
    assert_eq!(t.layout(), want, "after rerun");
}

/// O-39: the kept heights start again after a resize, a zoom change and a text-size change
/// (going back gives the original layout, not the taller one of the narrower state).
#[test]
fn heights_restart_after_resize_zoom_and_text_size() {
    let mut t = T::new(Vec2::new(1294.0, 760.0));
    t.analyze(0.0);
    t.w.cur_symbol = 10;
    t.frames(3);
    let base = t.layout();
    // Narrower: rows wrap more, the graphs go down.
    t.px = Vec2::new(800.0, 760.0);
    t.frames(3);
    let narrow = t.layout();
    assert!(
        narrow.plot.top() > base.plot.top(),
        "800 px should wrap more: {narrow:?} vs {base:?}"
    );
    t.px = Vec2::new(1294.0, 760.0);
    t.frames(3);
    assert_eq!(t.layout(), base, "back to 1294 px");
    // Zoom 1.5 and back.
    t.set_zoom(1.5);
    t.set_zoom(1.0);
    assert_eq!(t.layout(), base, "back to zoom 1.0");
    // Larger body text and back (the same width).
    let orig = t.ctx.global_style().text_styles.clone();
    t.ctx.all_styles_mut(|s| {
        for f in s.text_styles.values_mut() {
            f.size *= 1.6;
        }
    });
    t.frames(3);
    let big = t.layout();
    assert!(big.plot.top() > base.plot.top(), "bigger text: {big:?}");
    t.ctx.all_styles_mut(|s| s.text_styles = orig.clone());
    t.frames(3);
    assert_eq!(t.layout(), base, "back to the original text size");
}

/// O-39: an O-45 rerun on the same grid keeps the kept heights (a row once tall stays tall),
/// another LU starts them again. The tall row is simulated by a kept height (white box).
#[test]
fn heights_kept_on_rerun_reset_on_new_lu() {
    let mut t = T::new(Vec2::new(1294.0, 760.0));
    t.analyze(0.0);
    t.frames(2);
    let base = t.layout();
    // As if a note line once took 120 points more.
    t.w.row_h[ROW_NOTES].height += 120.0;
    t.frames(2);
    let tall = t.layout();
    assert!(
        (tall.plot.top() - base.plot.top() - 120.0).abs() < 1.0,
        "{tall:?}"
    );
    // O-45 rerun at another shift: the kept height stays.
    t.start_loop(60.0);
    let p = t.last_digit();
    t.wheel(p, 1.0);
    assert!(t.w.ch_job.is_some(), "rerun");
    drain(&mut t, "rerun");
    assert_ne!(t.offset(), 0.0);
    assert_eq!(t.layout().plot.top(), tall.plot.top(), "kept on the rerun");
    // Another LU (Analyze with LU 128): started again.
    t.w.press_break();
    let mut c = ChannelParams::new(128, 16, 144.0, 16.0);
    c.offset_hz = 0.0;
    t.analyze_with(c);
    let now = t.layout();
    assert!(
        now.plot.top() < tall.plot.top() - 60.0,
        "another LU keeps the old heights: {now:?} vs {tall:?}"
    );
}

/// O-39: a new preparation (another fragment) starts the heights again.
#[test]
fn heights_reset_on_new_preparation() {
    let mut t = T::new(Vec2::new(1294.0, 760.0));
    t.analyze(0.0);
    let base = t.layout();
    t.w.row_h[ROW_NOTES].height += 120.0;
    t.frames(2);
    assert!(t.layout().plot.top() > base.plot.top() + 100.0);
    // A new preparation generation (as after a new fragment), then the same analysis.
    t.w.prep_gen += 1;
    t.analyze(0.0);
    assert!(
        (t.layout().plot.top() - base.plot.top()).abs() < 1.0,
        "{:?} vs {base:?}",
        t.layout()
    );
}

// ======================================================================= part 2: O-45

/// O-45: a drag on the shift field during Loop playback starts no analysis per drag frame,
/// exactly one at the release, at the released value; LU, LG, LS, timing, backoff, rotation
/// and the analysed start (symbol starts) are kept; First / Last kept; the playback restarts
/// at First with the new result; the status line says so; the old result plays meanwhile.
#[test]
fn drag_reruns_once_on_release_with_parameters_kept() {
    let mut t = T::new(Vec2::new(1400.0, 860.0));
    let mut c = t.params(0.0);
    c.backoff = 4.0;
    c.timing += 1.5;
    c.rotation = 0.3;
    t.analyze_with(c);
    let before = t.w.ch.clone().unwrap();
    t.w.const_first = Some(8);
    t.w.const_last = Some(40);
    t.start_loop(80.0);
    t.frames(10);
    assert!(t.w.cur_symbol > 12, "played on: {}", t.w.cur_symbol);
    // Slow, so that the restart at First is seen after the rerun lands.
    t.w.play_speed = 2.0;
    let f = t.field();
    let p0 = f.center();
    t.time += 1.0;
    t.frame(vec![Event::PointerMoved(p0)]);
    t.frame(vec![Event::PointerButton {
        pos: p0,
        button: PointerButton::Primary,
        pressed: true,
        modifiers: Modifiers::NONE,
    }]);
    let mut vals = Vec::new();
    for k in 1..=12 {
        t.frame(vec![Event::PointerMoved(
            p0 + Vec2::new(5.0 * k as f32, 0.0),
        )]);
        vals.push(t.w.chp.unwrap().offset_hz);
        assert!(t.w.ch_job.is_none(), "drag frame {k}: an analysis started");
        assert_eq!(t.offset(), 0.0);
    }
    assert!(
        vals.windows(2).any(|w| w[1] != w[0]),
        "the drag changed the value"
    );
    t.frame(vec![Event::PointerButton {
        pos: p0 + Vec2::new(60.0, 0.0),
        button: PointerButton::Primary,
        pressed: false,
        modifiers: Modifiers::NONE,
    }]);
    let released = t.w.chp.unwrap().offset_hz;
    assert!(released != 0.0);
    assert!(t.w.ch_job.is_some(), "no rerun at the release");
    assert!(
        t.w.status
            .as_deref()
            .unwrap_or("")
            .starts_with("Loop: analysing again at the virtual shift"),
        "{:?}",
        t.w.status
    );
    // The old result keeps playing while the rerun runs (it may be quick: best effort).
    let ids = drain(&mut t, "rerun");
    assert_eq!(ids.len(), 1, "one analysis for the drag: {ids:?}");
    let a = t.w.ch.clone().unwrap();
    assert_eq!(a.params.offset_hz, released);
    assert_eq!(a.params.lu, before.params.lu);
    assert_eq!(a.params.lg, before.params.lg);
    assert_eq!(a.params.ls, before.params.ls);
    assert_eq!(a.params.timing, before.params.timing);
    assert_eq!(a.params.backoff, before.params.backoff);
    assert_eq!(a.params.rotation, before.params.rotation);
    assert_eq!(a.params.phase_origin, before.params.phase_origin);
    assert_eq!(a.nsym, before.nsym);
    assert_eq!(
        a.symbol_starts, before.symbol_starts,
        "the analysed start (O-41)"
    );
    assert_eq!(t.w.typed_ref, Some(released), "typed reference (O-33)");
    assert_eq!(t.w.const_first, Some(8));
    assert_eq!(t.w.const_last, Some(40));
    assert!(t.w.playing.is_some(), "still playing");
    assert!(
        (8..=12).contains(&t.w.cur_symbol),
        "restarted at First: {}",
        t.w.cur_symbol
    );
}

/// O-45: while the rerun runs, the old result keeps playing (the current symbol advances,
/// the old shift is drawn).
#[test]
fn old_result_keeps_playing_during_rerun() {
    let mut t = T::new(Vec2::new(1400.0, 860.0));
    t.analyze(0.0);
    t.start_loop(100.0);
    let gate = Arc::new(AtomicBool::new(false));
    gated(&mut t.w, 0.4, &gate, false);
    let k0 = t.w.cur_symbol;
    let mut moved = false;
    for _ in 0..15 {
        t.frame(Vec::new());
        moved |= t.w.cur_symbol != k0;
        assert_eq!(t.offset(), 0.0);
        assert!(t.w.playing.is_some());
    }
    assert!(moved, "the playback paused during the analysis");
    gate.store(true, Ordering::SeqCst);
    drain(&mut t, "gated");
    assert!(t.w.playing.is_some());
}

/// O-45: typing a value does not rerun while typing; Enter commits it (one rerun at it).
#[test]
fn typed_value_reruns_on_enter_only() {
    let mut t = T::new(Vec2::new(1400.0, 860.0));
    t.analyze(0.0);
    t.start_loop(60.0);
    let f = t.field();
    t.click(f.center());
    t.key(Key::A, Modifiers::COMMAND);
    t.frame(vec![Event::Text("1.375".into())]);
    t.frames(3);
    assert!(t.w.ch_job.is_none(), "rerun while typing");
    // Enter pressed: the frame that commits starts the analysis (polled from the next frame
    // on, so it is still there right after this one).
    t.frame(vec![Event::Key {
        key: Key::Enter,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers: Modifiers::NONE,
    }]);
    assert!(t.w.ch_job.is_some(), "Enter did not rerun");
    let ids = drain(&mut t, "rerun");
    assert_eq!(ids.len(), 1, "{ids:?}");
    assert_eq!(t.offset(), 1.375);
    assert_eq!(t.w.typed_ref, Some(1.375));
}

/// O-45: "a keyboard or wheel step" is a committed change. Up / Down step the active digit
/// while the field is being edited (U-39); each such step should rerun during Loop playback.
#[test]
fn keyboard_step_in_the_field_reruns() {
    let mut t = T::new(Vec2::new(1400.0, 860.0));
    t.analyze(0.0);
    t.start_loop(60.0);
    let f = t.field();
    t.click(f.center());
    t.frames(1);
    t.key(Key::ArrowUp, Modifiers::NONE);
    t.frames(1);
    let v = t.w.chp.unwrap().offset_hz;
    assert!(v != 0.0, "Up did not step the shift");
    assert!(
        t.w.ch_job.is_some() || t.offset() == v,
        "a keyboard step (Up while editing, shift now {v}) did not rerun the analysis"
    );
}

/// O-45: a wheel step on the field while it is being edited (focused) is a committed step too.
#[test]
fn wheel_step_on_the_focused_field_reruns() {
    let mut t = T::new(Vec2::new(1400.0, 860.0));
    t.analyze(0.0);
    t.start_loop(60.0);
    let f = t.field();
    t.click(f.center());
    t.frames(1);
    let p = t.last_digit();
    t.wheel(p, 1.0);
    t.frames(1);
    let v = t.w.chp.unwrap().offset_hz;
    assert!(v != 0.0, "the wheel did not step the shift");
    assert!(
        t.w.ch_job.is_some() || t.offset() == v,
        "a wheel step on the focused field (shift now {v}) did not rerun the analysis"
    );
}

/// O-45: a wheel step on the unfocused field reruns; several rapid steps while an analysis
/// runs leave one pending rerun at the latest value (the running one is not restarted).
#[test]
fn rapid_wheel_steps_coalesce_to_latest() {
    let mut t = T::new(Vec2::new(1400.0, 860.0));
    t.analyze(0.0);
    t.start_loop(60.0);
    let gate = Arc::new(AtomicBool::new(false));
    gated(&mut t.w, 0.0001, &gate, false);
    let running = t.job_id();
    let p = t.last_digit();
    for _ in 0..5 {
        t.wheel(p, 1.0);
    }
    let latest = t.w.chp.unwrap().offset_hz;
    assert!(latest > 0.0004, "five steps: {latest}");
    assert!(t.w.loop_rerun, "one pending rerun");
    assert_eq!(t.job_id(), running, "the running analysis was restarted");
    gate.store(true, Ordering::SeqCst);
    let ids = drain(&mut t, "coalesce");
    assert_eq!(ids.len(), 2, "gated + exactly one rerun: {ids:?}");
    assert_eq!(t.offset(), latest);
    assert!(
        t.w.status
            .as_deref()
            .unwrap_or("")
            .contains(&format!("{latest:+.4} Hz"))
    );
}

/// O-45: a commit back to the analysed shift starts nothing; a pending commit equal to the
/// shift of the analysis that is running is not run again when it lands.
#[test]
fn commit_equal_to_analysed_shift_no_rerun() {
    let mut t = T::new(Vec2::new(1400.0, 860.0));
    t.analyze(0.5);
    t.start_loop(60.0);
    // Typing the analysed value.
    let f = t.field();
    t.click(f.center());
    t.key(Key::A, Modifiers::COMMAND);
    t.frame(vec![Event::Text("0.5".into())]);
    t.key(Key::Enter, Modifiers::NONE);
    t.frames(2);
    assert!(t.w.ch_job.is_none(), "rerun at the analysed shift");
    assert!(!t.w.loop_rerun);
    // A running analysis at 0.75; the user commits 0.75 as well.
    let gate = Arc::new(AtomicBool::new(false));
    gated(&mut t.w, 0.75, &gate, false);
    let f = t.field();
    t.click(f.center());
    t.key(Key::A, Modifiers::COMMAND);
    t.frame(vec![Event::Text("0.75".into())]);
    t.key(Key::Enter, Modifiers::NONE);
    gate.store(true, Ordering::SeqCst);
    let ids = drain(&mut t, "equal");
    assert_eq!(ids.len(), 1, "a second analysis at the same shift: {ids:?}");
    assert_eq!(t.offset(), 0.75);
    assert!(!t.w.loop_rerun);
}

/// O-45: the busy panel's Stop (`cancel_job`) on the running analysis drops the pending rerun.
#[test]
fn busy_panel_stop_drops_pending() {
    let mut t = T::new(Vec2::new(1400.0, 860.0));
    t.analyze(0.0);
    t.start_loop(60.0);
    let gate = Arc::new(AtomicBool::new(false));
    gated(&mut t.w, 0.3, &gate, false);
    let p = t.last_digit();
    t.wheel(p, 1.0);
    assert!(t.w.loop_rerun);
    let id = t.job_id().unwrap();
    assert!(t.w.busy_jobs().iter().any(|j| j.0 == id));
    assert!(t.w.cancel_job(id));
    drain(&mut t, "stop");
    assert!(!t.w.loop_rerun);
    assert!(t.w.ch_job.is_none(), "a rerun after Stop");
    assert_eq!(t.offset(), 0.0, "the old result stays");
    assert!(t.w.playing.is_some(), "the playback goes on");
}

/// O-45: a failed analysis drops the pending rerun (and never panics).
#[test]
fn failed_analysis_drops_pending() {
    let mut t = T::new(Vec2::new(1400.0, 860.0));
    t.analyze(0.0);
    t.start_loop(60.0);
    let gate = Arc::new(AtomicBool::new(false));
    gated(&mut t.w, 0.3, &gate, true);
    let p = t.last_digit();
    t.wheel(p, 1.0);
    assert!(t.w.loop_rerun);
    gate.store(true, Ordering::SeqCst);
    drain(&mut t, "fail");
    assert!(!t.w.loop_rerun);
    assert!(t.w.ch_job.is_none(), "a rerun after a failure");
    assert!(t.w.error.is_some());
}

/// O-45: the window dropped (window closed / file closed) with an analysis running and a
/// rerun pending: no panic, no hang; the jobs are cancelled with their handles.
#[test]
fn window_closed_with_pending_rerun() {
    let mut t = T::new(Vec2::new(1400.0, 860.0));
    t.analyze(0.0);
    t.start_loop(60.0);
    let gate = Arc::new(AtomicBool::new(false));
    gated(&mut t.w, 0.3, &gate, false);
    let p = t.last_digit();
    t.wheel(p, 1.0);
    assert!(t.w.loop_rerun);
    let T { ctx, w, .. } = t;
    drop(w);
    // The context goes on without the window (the app draws other windows).
    let out = ctx.run_ui(egui::RawInput::default(), |_| {});
    out.drop_without_applying_deltas();
    gate.store(true, Ordering::SeqCst);
}

/// O-45: a pending rerun whose playback leaves Loop and then stops at Last is dropped; the
/// running analysis still lands.
#[test]
fn loop_unticked_then_stops_at_last_drops_pending() {
    let mut t = T::new(Vec2::new(1400.0, 860.0));
    t.analyze(0.0);
    t.w.const_first = Some(50);
    t.start_loop(400.0);
    let gate = Arc::new(AtomicBool::new(false));
    gated(&mut t.w, 0.3, &gate, false);
    let p = t.last_digit();
    t.wheel(p, 1.0);
    assert!(t.w.loop_rerun);
    t.w.play_loop = false;
    // Plays to Last and stops.
    t.frames(20);
    assert!(t.w.playing.is_none(), "stopped at Last");
    t.w.play_loop = true;
    gate.store(true, Ordering::SeqCst);
    let ids = drain(&mut t, "last");
    assert_eq!(ids.len(), 1, "{ids:?}");
    assert_eq!(t.offset(), 0.3);
}

/// O-45: without Loop (playing) or not playing, a committed change (typed + Enter, a drag)
/// waits for Analyze; Analyze then analyses at it.
#[test]
fn non_loop_commits_wait_for_analyze() {
    let mut t = T::new(Vec2::new(1400.0, 860.0));
    t.analyze(0.0);
    t.w.play_loop = false;
    t.w.play_speed = 10.0;
    t.w.press_show();
    t.frames(2);
    let f = t.field();
    t.click(f.center());
    t.key(Key::A, Modifiers::COMMAND);
    t.frame(vec![Event::Text("0.9".into())]);
    t.key(Key::Enter, Modifiers::NONE);
    t.frames(3);
    assert!(t.w.ch_job.is_none(), "playing without Loop: rerun");
    assert_eq!(t.offset(), 0.0);
    assert_eq!(t.w.typed_ref, Some(0.9), "still the typed reference (O-33)");
    // Loop ticked, not playing.
    t.w.press_break();
    t.w.play_loop = true;
    t.frames(2);
    let p = t.last_digit();
    t.wheel(p, 1.0);
    t.frames(2);
    assert!(t.w.ch_job.is_none(), "stopped with Loop: rerun");
    // Show with Loop afterwards: the earlier commit does not start by itself.
    t.w.press_show();
    t.frames(5);
    assert!(t.w.ch_job.is_none(), "Show revived an old commit");
    // Analyze applies it.
    t.w.press_break();
    t.frames(1);
    let want = t.w.chp.unwrap().offset_hz;
    let n = t
        .nodes
        .iter()
        .find(|n| n.role == egui::Role::Button && n.label.as_deref() == Some("Analyze"))
        .expect("Analyze")
        .rect;
    t.click(n.center());
    drain(&mut t, "analyze");
    assert_eq!(t.offset(), want);
}

// ------------------------------------------------- with ADP: Auto and Reset to ADP shift

use super::o33t_tester_tests as o33;

fn o33_start_loop(h: &mut o33::H) {
    h.w.play_loop = true;
    h.w.play_speed = 60.0;
    h.w.press_show();
    h.frames(2);
    assert!(h.w.playing.is_some());
}

fn o33_wheel(h: &mut o33::H) {
    let f = h.shift_field();
    let p = Pos2::new(f.right() - 3.0, f.center().y);
    h.time += 1.0;
    h.frame(vec![Event::PointerMoved(p + Vec2::new(-6.0, 0.0))]);
    h.frame(vec![Event::PointerMoved(p)]);
    h.frame(vec![Event::MouseWheel {
        unit: MouseWheelUnit::Line,
        delta: Vec2::new(0.0, 1.0),
        phase: TouchPhase::Move,
        source: MouseWheelSource::Wheel,
        modifiers: Modifiers::NONE,
    }]);
}

fn o33_drain(h: &mut o33::H) -> Vec<u64> {
    let mut ids = Vec::new();
    let t0 = Instant::now();
    while let Some(id) = h.w.ch_job.as_ref().map(|j| j.id()) {
        if ids.last() != Some(&id) {
            ids.push(id);
        }
        assert!(t0.elapsed() < Duration::from_secs(240), "drain");
        std::thread::sleep(Duration::from_millis(2));
        h.frame(Vec::new());
    }
    h.frames(3);
    ids
}

/// O-45: Auto pressed while a rerun is pending: Auto's re-analysis goes first; it changes
/// the shift, so the pending rerun does not run; the result is Auto's (near the truth).
#[test]
fn auto_during_pending_rerun_wins() {
    let mut h = o33::window();
    h.analyse_at(o33::TRUE_OFFSET + 0.3);
    o33_start_loop(&mut h);
    let gate = Arc::new(AtomicBool::new(false));
    gated(&mut h.w, o33::TRUE_OFFSET + 0.35, &gate, false);
    o33_wheel(&mut h);
    assert!(h.w.loop_rerun, "pending");
    let typed = h.w.chp.unwrap().offset_hz;
    h.frames(1);
    let label = h.auto_label();
    let b = h.find(egui::Role::Button, label).expect("Auto").rect;
    h.click(b.center());
    gate.store(true, Ordering::SeqCst);
    o33_drain(&mut h);
    let got = h.offset();
    assert!(
        (got - o33::TRUE_OFFSET).abs() < 0.05,
        "Auto's result expected, got {got:+.4} ({})",
        h.status()
    );
    assert_ne!(got, typed, "the pending rerun ran after Auto");
    assert!(!h.w.loop_rerun);
    assert!(h.w.ch_job.is_none());
}

/// O-45 / O-33: Use ADP's (Reset to ADP shift) during a Loop playback after a committed
/// shift: the analysis goes back to ADP's shift, the typed reference goes, no rerun at the
/// typed shift follows, the playback goes on, and the graphs do not move (the line is
/// reserved while Loop is ticked).
#[test]
fn reset_to_adp_shift_during_loop() {
    let mut h = o33::window_w(true, 1294.0);
    let adp = h.w.adp_current().unwrap().offset_hz;
    h.w.play_loop = true;
    h.frames(3);
    let lay = |h: &o33::H| {
        let p = h.w.ch_probe().unwrap();
        (p.plot, p.matrix, p.constellation)
    };
    let want = lay(&h);
    o33_start_loop(&mut h);
    o33_wheel(&mut h);
    let typed = h.w.chp.unwrap().offset_hz;
    assert_eq!(h.w.typed_ref, Some(typed));
    assert!(h.w.ch_job.is_some(), "rerun");
    o33_drain(&mut h);
    assert_eq!(h.offset(), typed);
    assert_eq!(lay(&h), want, "after the rerun");
    h.frames(1);
    let b = h
        .find(egui::Role::Button, "Use ADP's")
        .expect("Use ADP's")
        .rect;
    h.click(b.center());
    let ids = o33_drain(&mut h);
    assert_eq!(ids.len(), 1, "{ids:?}");
    assert_eq!(h.offset(), adp);
    assert_eq!(h.w.typed_ref, None);
    assert!(h.w.playing.is_some(), "the playback goes on");
    assert_eq!(lay(&h), want, "after Use ADP's");
}
