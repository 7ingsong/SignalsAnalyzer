//! GitHub #49: no flicker of the Channels tab's graphs during playback / a channel analysis
//! (O-39 / O-30: the spectrum, the matrix and the constellation boxes keep their place and
//! size), and the interactive virtual shift in Loop mode (O-45). One OFDM window drawn as the
//! whole screen of a headless egui context, on `sa gen` OFDM signals.

use super::*;
use egui::{Event, Modifiers};
use sa_core::Samples;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

const SR: f64 = 9600.0;
const LU: usize = 256;
const LG: usize = 64;
const DATA: usize = 40;
const TAIL: usize = 20;

fn make_ofdm(symbols: usize, offset: f64, seed: u64) -> Vec<f32> {
    let mut p = sa_gen::OfdmParams::test2();
    (p.fd, p.sample_rate) = (SR, SR);
    (p.lu, p.lg, p.channels, p.first_bin) = (LU, LG, 60, 10);
    p.modulation = sa_gen::OfdmModulation::Qpsk;
    (p.symbols, p.seed, p.amp, p.offset_hz) = (symbols, seed, 0.2, offset);
    match sa_gen::ofdm(&p) {
        Samples::Real(v) => v.to_vec(),
        Samples::Complex(_) => unreachable!(),
    }
}

/// 40 data symbols on the channel grid, then 20 symbols 16.5 Hz (0.44 bin) off it and 40
/// samples early (an end section on its own grid: the spectrum title gets the yellow
/// `own grid: …` note on those symbols only), 20 dB.
fn record() -> Signal {
    let mut x = make_ofdm(DATA, 0.0, 1);
    x.truncate(x.len() - 40);
    x.extend(make_ofdm(TAIL, 16.5, 1001));
    let x = sa_gen::add_awgn(&Samples::Real(x.into()), 20.0, 8);
    Signal::new(x, SR, "o45")
}

struct H {
    ctx: egui::Context,
    w: OfdmWin,
    time: f64,
    size: Vec2,
    nodes: Vec<(egui::Role, Option<String>, Rect)>,
}

/// Where the graphs of the Channels tab were drawn in a frame.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Layout {
    plot: Rect,
    matrix: Rect,
    constellation: Rect,
}

impl H {
    fn new(s: Signal, size: Vec2) -> H {
        let w = OfdmWin::new(1, DocId(1), "o45", s, Selection::default());
        let mut h = H {
            ctx: egui::Context::default(),
            w,
            time: 0.0,
            size,
            nodes: Vec::new(),
        };
        h.wait("prepare");
        h
    }

    fn wait(&mut self, what: &str) {
        let t0 = Instant::now();
        while !self.w.is_settled() {
            assert!(
                t0.elapsed() < Duration::from_secs(180),
                "{what}: the OFDM window did not settle (error {:?})",
                self.w.error
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn frame(&mut self, events: Vec<Event>) {
        self.time += 0.03;
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, self.size)),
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
                        Some((
                            n.role(),
                            n.label().or(n.value()).map(str::to_string),
                            Rect::from_min_max(
                                Pos2::new(b.x0 as f32, b.y0 as f32),
                                Pos2::new(b.x1 as f32, b.y1 as f32),
                            ),
                        ))
                    })
                    .collect()
            })
            .unwrap_or_default();
        out.drop_without_applying_deltas();
    }

    fn has_button(&self, label: &str) -> bool {
        self.nodes
            .iter()
            .any(|(r, l, _)| *r == egui::Role::Button && l.as_deref() == Some(label))
    }

    fn frames(&mut self, n: usize) {
        for _ in 0..n {
            self.frame(Vec::new());
        }
    }

    fn analyze(&mut self, offset: f64) {
        let mut c = ChannelParams::new(LU, LG, (LU + LG) as f64, LG as f64);
        c.offset_hz = offset;
        self.w.chp = Some(c);
        self.w.start_channels();
        self.wait("channels");
        self.w.tab = Tab::Channels;
        self.frames(3);
    }

    fn layout(&self) -> Layout {
        let p = self.w.ch_probe().expect("channels drawn");
        Layout {
            plot: p.plot,
            matrix: p.matrix,
            constellation: p.constellation,
        }
    }

    /// The value box of the virtual shift (the spin button right of its label).
    fn shift_box(&self) -> Rect {
        let label = self
            .nodes
            .iter()
            .find(|(r, l, _)| *r == egui::Role::Label && l.as_deref() == Some("Virtual shift"))
            .expect("Virtual shift label")
            .2;
        self.nodes
            .iter()
            .filter(|(r, _, b)| {
                *r == egui::Role::SpinButton
                    && b.left() >= label.right() - 1.0
                    && (b.center().y - label.center().y).abs() < 6.0
            })
            .min_by(|a, b| a.2.left().total_cmp(&b.2.left()))
            .expect("Virtual shift box")
            .2
    }

    /// One wheel notch up on the last digit of the virtual shift box (a committed step,
    /// U-39).
    fn wheel_shift(&mut self) {
        let f = self.shift_box();
        let p = Pos2::new(f.right() - 3.0, f.center().y);
        self.frame(vec![Event::PointerMoved(p + Vec2::new(-6.0, 0.0))]);
        self.frame(vec![Event::PointerMoved(p)]);
        self.frame(vec![Event::MouseWheel {
            unit: egui::MouseWheelUnit::Line,
            delta: Vec2::new(0.0, 1.0),
            phase: egui::TouchPhase::Move,
            source: egui::MouseWheelSource::Wheel,
            modifiers: Modifiers::NONE,
        }]);
    }
}

/// Plays the whole record with Loop at `speed` for `frames` frames and returns the layouts
/// and the current symbols seen.
fn play(h: &mut H, speed: f64, frames: usize) -> Vec<(usize, Layout)> {
    h.w.play_speed = speed;
    h.w.play_loop = true;
    h.w.const_first = Some(0);
    h.w.press_show();
    let mut seen = Vec::new();
    for _ in 0..frames {
        h.frame(Vec::new());
        seen.push((h.w.cur_symbol, h.layout()));
    }
    seen
}

/// The window's channel analysis at virtual shift `offset` (the other parameters the
/// window's), run as a job that ends only once `gate` is set: a running analysis that the
/// test controls. The window's shown parameters (`chp`) are left alone.
fn gated_job(h: &mut H, offset: f64, gate: &Arc<AtomicBool>) {
    let pr = h.w.prep.clone().unwrap();
    let mut p = h.w.chp.unwrap();
    p.offset_hz = offset;
    p.phase_origin = h.w.ct_start.min(pr.z.len()) as f64;
    let from = h.w.channels_from_sample(pr.z.len());
    let a = channels_from(&pr.z, pr.sr, pr.real, &p, from, &sa_dsp::no_progress).unwrap();
    a.prepare_equalisation();
    let a = Arc::new(a);
    let gate = gate.clone();
    h.w.set_ch_job(sa_jobs::spawn("gated channels", move |ctx| {
        while !gate.load(Ordering::SeqCst) {
            ctx.check()?;
            std::thread::sleep(Duration::from_millis(2));
        }
        Ok(Ok(a))
    }));
}

/// Frames until the window's channel job is gone (then a few more).
fn drain(h: &mut H, what: &str) {
    let t0 = Instant::now();
    while h.w.ch_job.is_some() {
        assert!(t0.elapsed() < Duration::from_secs(120), "{what}");
        std::thread::sleep(Duration::from_millis(2));
        h.frame(Vec::new());
    }
    h.frames(3);
}

/// GitHub #49 / O-39: playing a record with an end section on its own grid, in windows of
/// several widths (ANgazu's video: about 1294 px, where the spectrum title wrapped on the
/// symbols with the `own grid` note; the "symbol k / N  t = …" read-out changes its digits),
/// the spectrum, the matrix and the constellation boxes keep their place and size in every
/// frame from the first one — also on the first symbol with the note, across the section
/// boundary and the Loop wrap.
#[test]
fn playback_keeps_the_graphs_in_place() {
    for width in [900.0, 1000.0, 1120.0, 1294.0, 1400.0] {
        let mut h = H::new(record(), Vec2::new(width, 760.0));
        h.analyze(0.0);
        // Loop ticked (it reserves the line of a typed reference), not yet playing.
        h.w.play_loop = true;
        h.frames(2);
        let want = h.layout();
        let seen = play(&mut h, 120.0, 70);
        let wrapped = seen.windows(2).any(|w| w[1].0 < w[0].0);
        assert!(wrapped, "{width}: the loop wrapped");
        assert!(
            seen.iter().any(|s| s.0 >= DATA) && seen.iter().any(|s| s.0 < DATA),
            "{width}: both sections shown"
        );
        for (k, l) in &seen {
            assert_eq!(*l, want, "{width}: symbol {k} moved the graphs");
        }
        // The note is shown on the end section (on its reserved line).
        let a = h.w.ch.clone().unwrap();
        let pr = h.w.prep.clone().unwrap();
        assert!(
            symbol_spectrum_shown(&pr.z, &a, DATA + 2)
                .own_grid
                .is_some()
        );
    }
}

/// GitHub #49: a channel analysis running during playback (the Analyze button becomes Stop
/// and a progress bar, drawn over several frames) and its result keep the graphs in place;
/// the previous result stays drawn until the new one is ready.
#[test]
fn analysis_during_playback_keeps_the_graphs_in_place() {
    for width in [900.0, 1000.0, 1294.0, 1400.0] {
        let mut h = H::new(record(), Vec2::new(width, 760.0));
        h.analyze(0.0);
        play(&mut h, 120.0, 25);
        let want = h.layout();
        let gate = Arc::new(AtomicBool::new(false));
        gated_job(&mut h, 0.5, &gate);
        for i in 0..20 {
            h.frame(Vec::new());
            assert!(h.w.ch_job.is_some(), "{width}: running in frame {i}");
            assert!(h.has_button("Stop"), "{width}: the running state drawn");
            assert_eq!(h.w.ch.as_ref().unwrap().params.offset_hz, 0.0);
            assert_eq!(h.layout(), want, "{width}: during the analysis, frame {i}");
        }
        gate.store(true, Ordering::SeqCst);
        drain(&mut h, "analysis");
        assert!(h.has_button("Analyze"));
        assert_eq!(h.w.ch.as_ref().unwrap().params.offset_hz, 0.5);
        assert_eq!(h.layout(), want, "{width}: after the analysis");
        assert!(h.w.playing.is_some(), "{width}: still playing");
    }
}

/// The symbol read-out keeps its width: padded with trailing spaces to its length at the
/// last symbol (the number and the time with the most digits).
#[test]
fn symbol_readout_has_a_fixed_width() {
    let a = |k: usize| symbol_readout(k, 1234, 0.5 + k as f64 * 0.01, 0.5 + 1233.0 * 0.01);
    let w = a(1233).chars().count();
    for k in [0, 1, 9, 10, 99, 100, 999, 1000, 1233] {
        assert_eq!(a(k).chars().count(), w, "{k}: {:?}", a(k));
        assert!(
            a(k).starts_with(&format!("symbol {k} / 1234  t = ")),
            "{:?}",
            a(k)
        );
    }
    assert_eq!(a(7).trim_end(), "symbol 7 / 1234  t = 0.5700 s");
    assert_eq!(a(1233), "symbol 1233 / 1234  t = 12.8300 s");
    // NaN time (no symbol start) and a single symbol.
    assert_eq!(
        symbol_readout(0, 1, f64::NAN, f64::NAN),
        "symbol 0 / 1  t = NaN s"
    );
}

/// The trailing spaces really keep the drawn width: the monospace galleys of the read-out
/// have one width over the symbols.
#[test]
fn symbol_readout_galley_width_is_fixed() {
    let ctx = egui::Context::default();
    ctx.run_ui(egui::RawInput::default(), |_| {})
        .drop_without_applying_deltas();
    for size in [11.0, 13.0, 16.0] {
        let font = egui::FontId::monospace(size);
        let w = |k: usize| {
            let t = symbol_readout(k, 1234, 0.5 + k as f64 * 0.01, 12.83);
            ctx.fonts_mut(|f| f.layout_no_wrap(t, font.clone(), Color32::WHITE).size().x)
        };
        let w0 = w(1233);
        for k in [0, 7, 42, 999, 1000] {
            assert!((w(k) - w0).abs() < 0.01, "{size}: {k}: {} vs {w0}", w(k));
        }
    }
}

// ------------------------------------------------------------------ O-45

/// O-45: with Loop on, a committed change of the virtual shift (a wheel step) analyses the
/// channels again at the new shift without Analyze (LU, LG, LS, timing kept) and the playback
/// goes on from First with the new result; the typed shift becomes the reference (O-33).
#[test]
fn loop_shift_change_reanalyses_and_restarts_at_first() {
    let mut h = H::new(record(), Vec2::new(1400.0, 900.0));
    h.analyze(0.0);
    let before = h.w.ch.clone().unwrap();
    h.w.const_first = Some(5);
    h.w.play_loop = true;
    h.w.play_speed = 60.0;
    h.w.press_show();
    h.frames(20);
    assert!(h.w.cur_symbol > 5);
    h.wheel_shift();
    let new = h.w.chp.unwrap().offset_hz;
    assert!(new != 0.0, "the wheel stepped the shift");
    assert_eq!(h.w.typed_ref, Some(new), "a typed reference (O-33)");
    assert!(h.w.ch_job.is_some(), "analysing again without Analyze");
    h.wait("rerun");
    h.frames(1);
    let a = h.w.ch.clone().unwrap();
    assert_eq!(a.params.offset_hz, new);
    for (x, y) in [
        (a.params.lu, before.params.lu),
        (a.params.lg, before.params.lg),
    ] {
        assert_eq!(x, y);
    }
    assert_eq!(a.params.ls, before.params.ls);
    assert_eq!(a.params.timing, before.params.timing);
    assert!(h.w.playing.is_some(), "still playing");
    assert!(
        h.w.cur_symbol <= 7,
        "restarted at First: symbol {}",
        h.w.cur_symbol
    );
    assert_eq!(h.w.const_first, Some(5), "First kept");
    assert!(h.w.status.as_deref().unwrap_or("").contains("Loop"));
}

/// O-45: several committed changes while the analysis runs give at most one pending rerun,
/// started when the running one ends, at the latest value; nothing more afterwards.
#[test]
fn loop_shift_changes_coalesce_into_one_pending_rerun() {
    let mut h = H::new(record(), Vec2::new(1400.0, 900.0));
    h.analyze(0.0);
    h.w.play_loop = true;
    h.w.press_show();
    h.frames(3);
    // Committed changes without a frame in between (the job is not polled meanwhile): the
    // first starts the analysis, the others wait as one pending rerun.
    let set = |h: &mut H, v: f64| {
        let mut q = h.w.chp.unwrap();
        q.offset_hz = v;
        h.w.chp = Some(q);
        h.w.request_loop_rerun();
    };
    set(&mut h, 0.1);
    let first = h.w.ch_job.as_ref().map(|j| j.id());
    assert!(first.is_some(), "the first change starts the analysis");
    assert!(!h.w.loop_rerun);
    set(&mut h, 0.2);
    set(&mut h, 0.3);
    assert!(h.w.loop_rerun, "one pending rerun");
    assert_eq!(
        h.w.ch_job.as_ref().map(|j| j.id()),
        first,
        "the running analysis is not restarted"
    );
    // The first ends: the pending one starts at the latest shift.
    let t0 = Instant::now();
    while h.w.ch_job.as_ref().map(|j| j.id()) == first {
        assert!(t0.elapsed() < Duration::from_secs(120), "first analysis");
        std::thread::sleep(Duration::from_millis(5));
        h.frame(Vec::new());
    }
    assert!(!h.w.loop_rerun);
    assert!(h.w.ch_job.is_some(), "the pending rerun runs");
    assert_eq!(h.w.ch.as_ref().unwrap().params.offset_hz, 0.1);
    h.wait("rerun");
    h.frames(2);
    assert_eq!(h.w.ch.as_ref().unwrap().params.offset_hz, 0.3);
    assert!(h.w.ch_job.is_none(), "no further rerun");
    assert!(h.w.playing.is_some());
    assert!(h.w.status.as_deref().unwrap_or("").contains("+0.3000 Hz"));
}

/// O-45: outside Loop mode (playing without Loop, or not playing) a changed shift waits for
/// Analyze, as before.
#[test]
fn shift_change_without_loop_waits_for_analyze() {
    let mut h = H::new(record(), Vec2::new(1400.0, 900.0));
    h.analyze(0.0);
    // Playing without Loop.
    h.w.play_loop = false;
    h.w.play_speed = 5.0;
    h.w.press_show();
    h.frames(2);
    h.wheel_shift();
    assert!(h.w.ch_job.is_none(), "playing without Loop: no rerun");
    assert_eq!(h.w.ch.as_ref().unwrap().params.offset_hz, 0.0);
    // Loop on but stopped.
    h.w.press_break();
    h.w.play_loop = true;
    h.wheel_shift();
    assert!(h.w.ch_job.is_none(), "stopped: no rerun");
    assert!(!h.w.loop_rerun);
    assert_eq!(h.w.ch.as_ref().unwrap().params.offset_hz, 0.0);
}

/// O-45: a pending rerun is dropped when the playback stops (or leaves Loop) or the running
/// analysis is stopped before it could start.
#[test]
fn pending_rerun_dropped_when_playback_stops_or_analysis_is_stopped() {
    let mut h = H::new(record(), Vec2::new(1400.0, 900.0));
    h.analyze(0.0);
    for case in ["break", "loop off", "stop"] {
        h.w.play_loop = true;
        h.w.press_show();
        h.frames(2);
        let base = h.w.ch.as_ref().unwrap().params.offset_hz;
        let mut q = h.w.chp.unwrap();
        q.offset_hz = base + 0.25;
        h.w.chp = Some(q);
        // A running analysis (as from Analyze), then a committed change: pending.
        h.w.start_channels();
        q.offset_hz = base + 0.5;
        h.w.chp = Some(q);
        h.w.request_loop_rerun();
        assert!(h.w.loop_rerun, "{case}: pending");
        match case {
            "break" => h.w.press_break(),
            "loop off" => h.w.play_loop = false,
            _ => h.w.ch_job.as_ref().unwrap().cancel(),
        }
        h.wait(case);
        h.frames(3);
        assert!(!h.w.loop_rerun, "{case}: dropped");
        assert!(h.w.ch_job.is_none(), "{case}: no rerun");
        let got = h.w.ch.as_ref().unwrap().params.offset_hz;
        assert_ne!(
            got,
            base + 0.5,
            "{case}: the pending shift was not analysed"
        );
        h.w.press_break();
    }
}

/// Starts a Loop playback with a gated analysis at +0.25 Hz running and a committed shift of
/// +0.5 Hz pending behind it (O-45).
fn pending_behind_gate(h: &mut H, gate: &Arc<AtomicBool>) {
    h.w.play_loop = true;
    h.w.press_show();
    h.frames(2);
    gated_job(h, 0.25, gate);
    let mut q = h.w.chp.unwrap();
    q.offset_hz = 0.5;
    h.w.chp = Some(q);
    h.w.request_loop_rerun();
    assert!(h.w.loop_rerun, "pending");
}

/// O-45 (review): Break and Show again before the running analysis ends: the pending rerun
/// went with the stopped playback, it does not start afterwards.
#[test]
fn break_then_show_drops_the_pending_rerun() {
    let mut h = H::new(record(), Vec2::new(1400.0, 900.0));
    h.analyze(0.0);
    let gate = Arc::new(AtomicBool::new(false));
    pending_behind_gate(&mut h, &gate);
    h.w.press_break();
    assert!(!h.w.loop_rerun, "Break drops it");
    h.frames(1);
    h.w.press_show();
    h.frames(2);
    gate.store(true, Ordering::SeqCst);
    drain(&mut h, "analysis");
    assert_eq!(h.w.ch.as_ref().unwrap().params.offset_hz, 0.25);
    assert!(h.w.ch_job.is_none(), "no rerun at the dropped shift");
    assert!(!h.w.loop_rerun);
}

/// O-45 (review): Loop unticked (one frame) and ticked again before the analysis ends: no
/// rerun either.
#[test]
fn loop_off_then_on_drops_the_pending_rerun() {
    let mut h = H::new(record(), Vec2::new(1400.0, 900.0));
    h.analyze(0.0);
    let gate = Arc::new(AtomicBool::new(false));
    pending_behind_gate(&mut h, &gate);
    h.w.play_loop = false;
    h.frames(1);
    assert!(!h.w.loop_rerun, "Loop off drops it");
    h.w.play_loop = true;
    h.frames(1);
    gate.store(true, Ordering::SeqCst);
    drain(&mut h, "analysis");
    assert_eq!(h.w.ch.as_ref().unwrap().params.offset_hz, 0.25);
    assert!(h.w.ch_job.is_none(), "no rerun at the dropped shift");
}

/// O-45 (review): Stop pressed after the analysis had already finished (its result is a
/// Done, not a Cancelled): the result is taken, the pending rerun is not started.
#[test]
fn stop_after_the_job_finished_drops_the_pending_rerun() {
    let mut h = H::new(record(), Vec2::new(1400.0, 900.0));
    h.analyze(0.0);
    let gate = Arc::new(AtomicBool::new(false));
    pending_behind_gate(&mut h, &gate);
    gate.store(true, Ordering::SeqCst);
    let t0 = Instant::now();
    while !h.w.ch_job.as_ref().unwrap().is_finished() {
        assert!(t0.elapsed() < Duration::from_secs(60), "job end");
        std::thread::sleep(Duration::from_millis(2));
    }
    h.w.ch_job.as_ref().unwrap().cancel();
    h.frame(Vec::new());
    assert_eq!(
        h.w.ch.as_ref().unwrap().params.offset_hz,
        0.25,
        "the finished result is taken"
    );
    assert!(!h.w.loop_rerun);
    assert!(h.w.ch_job.is_none(), "no rerun after Stop");
    h.frames(3);
    assert!(h.w.ch_job.is_none());
}

/// GitHub #49 / O-45 (review): while Loop plays, the line of the typed reference is reserved,
/// so the first committed shift (which makes the typed reference) does not move the graphs.
#[test]
fn first_loop_commit_keeps_the_graphs_in_place() {
    let mut h = H::new(record(), Vec2::new(1294.0, 760.0));
    h.analyze(0.0);
    assert_eq!(h.w.typed_ref, None);
    h.w.play_loop = true;
    h.frames(2);
    let want = h.layout();
    h.w.play_speed = 60.0;
    h.w.press_show();
    h.frames(5);
    assert_eq!(h.layout(), want, "Show");
    h.wheel_shift();
    assert!(h.w.typed_ref.is_some(), "a typed reference");
    assert_eq!(h.layout(), want, "the commit frame");
    drain(&mut h, "rerun");
    assert_eq!(h.layout(), want, "after the rerun");
}
