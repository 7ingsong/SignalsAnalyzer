//! GitHub #25 stage 2: run speed (P-40), Pause / Resume (P-41), Mark segment (P-42), Run
//! segment (P-43) and the quality strip (P-44).

use super::run_ctl::SPEED_MAX;
use super::*;
use crate::ui_kit::harness::Harness;
use eframe::egui::{Event, Modifiers, PointerButton};
use sa_analysis::pp_quality;

const SR: f64 = 8000.0;

/// BPSK 1000 Bd at 1800 Hz, 8 kHz, RRC 0.35: the first half at `snr_a` dB, the second at
/// `snr_b` dB.
fn bpsk(len: usize, snr_a: f64, snr_b: f64) -> sa_core::Signal {
    let x = sa_gen::shaped(&sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Bpsk,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: 1800.0,
        baud: 1000.0,
        len,
        amp: 0.3,
        complex: false,
        seed: 21,
    });
    let a = sa_gen::add_awgn(&x, snr_a, 3);
    let b = sa_gen::add_awgn(&x, snr_b, 4);
    let (a, b) = (a.as_real().unwrap(), b.as_real().unwrap());
    let v: Vec<f32> = (0..len)
        .map(|i| if i < len / 2 { a[i] } else { b[i] })
        .collect();
    sa_core::Signal::new(v.into(), SR, "t")
}

fn win() -> PhasePlaneWin {
    let mut sh = Shared::default();
    sh.set_br(1000.0);
    sh.set_sc(1800.0);
    let mut w = PhasePlaneWin::new(
        1,
        DocId(1),
        "t".into(),
        Selection::default(),
        &SignalParams::default(),
        &sh,
        0.0,
    );
    w.single_run_defaults();
    w.params.n_ary = 2;
    w.sample_rate = SR;
    w
}

/// Run what a frame asked for as the app would: the demodulation (on [`PhasePlaneWin::demod_sel`])
/// and the quality curve; the live graph and the spectrum are dropped.
fn run_jobs(w: &mut PhasePlaneWin, s: &sa_core::Signal, actions: &[PpAction]) {
    for a in actions {
        match a {
            PpAction::Demod => {
                w.demod_seg = w.segment;
                let r = phaseplane::demodulate(s, &w.demod_sel(), &w.params, &sa_dsp::no_progress)
                    .unwrap();
                w.set_result(r);
            }
            PpAction::Quality(p) => {
                let c = pp_quality::compute(s, &w.sel, p, &sa_dsp::no_progress).unwrap();
                w.set_quality(c);
            }
            PpAction::Preview(_) => w.preview_failed(None),
            PpAction::Spectrum => w.sp_computing = false,
            _ => {}
        }
    }
}

/// One frame (dt = 0.05 s) and its jobs; returns the actions.
fn frame(h: &mut Harness, w: &mut PhasePlaneWin, s: &sa_core::Signal) -> Vec<PpAction> {
    frame_with(h, w, s, Vec::new())
}

fn frame_with(
    h: &mut Harness,
    w: &mut PhasePlaneWin,
    s: &sa_core::Signal,
    events: Vec<Event>,
) -> Vec<PpAction> {
    let mut acts = Vec::new();
    h.frame(events, &mut |ui| {
        acts.extend(w.ui(ui, &SignalParams::default(), &[]));
    });
    run_jobs(w, s, &acts);
    acts
}

/// A double-click at `pos` (two press / release pairs 0.05 s apart); the actions.
fn double_click(
    h: &mut Harness,
    w: &mut PhasePlaneWin,
    s: &sa_core::Signal,
    pos: Pos2,
) -> Vec<PpAction> {
    let mut acts = frame_with(h, w, s, vec![Event::PointerMoved(pos)]);
    for _ in 0..2 {
        for pressed in [true, false] {
            acts.extend(frame_with(
                h,
                w,
                s,
                vec![Event::PointerButton {
                    pos,
                    button: PointerButton::Primary,
                    pressed,
                    modifiers: Modifiers::NONE,
                }],
            ));
        }
    }
    acts
}

fn markers(acts: &[PpAction]) -> Vec<(usize, usize)> {
    acts.iter()
        .filter_map(|a| match a {
            PpAction::SetMarkers(s, e) => Some((*s, *e)),
            _ => None,
        })
        .collect()
}

#[test]
fn run_step_throttles_and_max_is_the_whole_run() {
    assert_eq!(run_step(100.0, 0.1, 1000), 10.0);
    assert_eq!(run_step(1.0, 0.5, 1000), 0.5);
    assert!(run_step(SPEED_MAX, 0.01, 1000) > 1000.0);
    assert!(run_step(f64::INFINITY, 0.01, 1000) > 1000.0);
    assert!(run_step(f64::NAN, 0.01, 1000) > 1000.0);
    assert_eq!(run_step(100.0, f64::NAN, 1000), 0.0);
    assert_eq!(run_step(-5.0, 0.1, 1000), 0.0);
}

/// P-40: the speed sets how many symbols a frame advances; the right end shows the whole
/// run at once; the clock-phase slider is no longer called `Delay`.
#[test]
fn speed_throttles_the_playback() {
    let s = bpsk(40_000, 25.0, 25.0);
    let mut w = win();
    let mut h = Harness::new();
    let _ = frame(&mut h, &mut w, &s);
    let n = w.result.as_ref().unwrap().symbols.len();
    w.speed = 20.0;
    w.press_start();
    let _ = frame(&mut h, &mut w, &s);
    assert!(w.playing && w.track_run);
    let p0 = w.pos;
    for _ in 0..10 {
        let _ = frame(&mut h, &mut w, &s);
    }
    // 10 frames of 0.05 s at 20 symbols/s: 10 symbols (stable_dt follows the frame times).
    let moved = w.pos - p0;
    assert!(moved > 2.0 && moved < 15.0, "{moved}");
    // Max: the run ends in the next frame and its values are taken over.
    w.speed = SPEED_MAX;
    let _ = frame(&mut h, &mut w, &s);
    assert!(!w.playing && !w.track_run);
    assert_eq!(w.pos, n as f64);
    // Sessions keep the speed; the clock phase stays in `params.timing_offset`.
    w.params.timing_offset = 0.25;
    let st = w.session_state();
    let mut w2 = win();
    w2.restore_session(&st);
    assert_eq!(w2.speed, SPEED_MAX);
    assert_eq!(w2.params.timing_offset, 0.25);
}

/// P-41: Pause holds the position, the constellation and the tracked values; nothing is
/// demodulated again; Resume goes on from the same symbol; Break ends the pause.
#[test]
fn pause_and_resume_keep_the_run_state() {
    let s = bpsk(80_000, 25.0, 25.0);
    let mut w = win();
    w.params.carrier = 1796.0;
    let mut h = Harness::new();
    let _ = frame(&mut h, &mut w, &s);
    let r0 = w.result.clone().unwrap();
    let n = r0.symbols.len();
    w.speed = 1000.0;
    w.press_start();
    w.pos = n as f64 / 3.0;
    let _ = frame(&mut h, &mut w, &s);
    assert!(w.press_pause());
    assert!(w.paused);
    let (pos, shown) = (w.pos, w.shown_carrier_br());
    let range = w.shown_range(n);
    for _ in 0..20 {
        let acts = frame(&mut h, &mut w, &s);
        assert!(!acts.contains(&PpAction::Demod), "{acts:?}");
    }
    assert_eq!(w.pos, pos);
    assert_eq!(w.shown_carrier_br(), shown);
    assert_eq!(w.shown_range(n), range);
    assert!(w.track_run && w.playing, "the run is not over");
    assert!(Arc::ptr_eq(w.result.as_ref().unwrap(), &r0));
    // The tracked carrier at the pause is the loop's, not the entered one.
    assert!((shown.0 - 1800.0).abs() < 1.0, "{shown:?}");
    // The position: on the time bar / sonogram, in seconds.
    let t = w.position_secs().unwrap();
    assert!((t - pos / 1000.0).abs() < 0.01, "{t} vs {}", pos / 1000.0);
    // Resume: from the same symbol on.
    assert!(w.press_pause());
    assert!(!w.paused);
    let _ = frame(&mut h, &mut w, &s);
    assert!(w.pos > pos && w.pos < pos + 200.0, "{} {pos}", w.pos);
    assert!(Arc::ptr_eq(w.result.as_ref().unwrap(), &r0));
    // Pause, then Break: the shown values are taken over, the pause ends.
    w.press_pause();
    let shown = w.shown_carrier_br();
    let mut acts = Vec::new();
    w.press_break(&mut acts);
    assert!(!w.paused && !w.playing);
    let _ = frame(&mut h, &mut w, &s);
    assert_eq!((w.params.carrier, w.params.br), shown);
    // No run: nothing to pause, no position.
    assert!(!w.press_pause());
    assert_eq!(w.play_position(), None);
}

/// P-42: Mark segment gives the samples of the symbols shown (the tail of the playback).
#[test]
fn mark_segment_sets_the_markers_around_the_shown_symbols() {
    let s = bpsk(80_000, 25.0, 25.0);
    let mut w = win();
    let mut h = Harness::new();
    let _ = frame(&mut h, &mut w, &s);
    // Stopped after the whole run: everything.
    let mut acts = Vec::new();
    assert!(w.mark_segment(&mut acts));
    assert_eq!(markers(&acts), vec![(0, 80_000)]);
    // During a run: the tail of `Points...` before the position.
    w.press_start();
    w.paused = true;
    w.tail = 1000;
    w.pos = 4000.0;
    let mut acts = Vec::new();
    assert!(w.mark_segment(&mut acts));
    let (a, b) = markers(&acts)[0];
    assert!(
        a.abs_diff(24_000) <= 8 && b.abs_diff(32_000) <= 8,
        "{a} {b}"
    );
    // Unknown sample rate or the corrector's symbols: nothing to mark.
    w.sample_rate = 0.0;
    assert!(!w.mark_segment(&mut Vec::new()));
}

/// P-43: Run segment demodulates the document's V range only; the result is current for
/// it; Whole returns to the selection; sessions keep the segment and older ones load.
#[test]
fn run_segment_restricts_the_demodulation() {
    let s = bpsk(80_000, 25.0, 25.0);
    let mut w = win();
    w.life = false;
    let mut h = Harness::new();
    let _ = frame(&mut h, &mut w, &s);
    assert_eq!(w.result.as_ref().unwrap().range, (0, 80_000));
    w.doc_v = Some((16_000, 48_000));
    let mut acts = Vec::new();
    w.run_on_segment(&mut acts);
    assert_eq!(w.segment, Some((16_000, 48_000)));
    assert!(w.dirty && w.track_run);
    let acts = frame(&mut h, &mut w, &s);
    assert!(acts.contains(&PpAction::Demod));
    assert_eq!(w.result.as_ref().unwrap().range, (16_000, 48_000));
    assert!(w.result_is_current());
    // The run ends (Life off): the tracked values are taken over.
    let _ = frame(&mut h, &mut w, &s);
    assert!(!w.track_run);
    // Sessions.
    let st = w.session_state();
    assert_eq!(st.segment, Some((16_000, 48_000)));
    let mut j = serde_json::to_value(&st).unwrap();
    j.as_object_mut().unwrap().remove("segment");
    let old: PpState = serde_json::from_value(j).unwrap();
    assert_eq!(old.segment, None);
    let mut w2 = win();
    w2.restore_session(&st);
    assert_eq!(w2.segment, Some((16_000, 48_000)));
    assert_eq!(w2.demod_sel().time, Some((16_000, 48_000)));
    // Whole: the selection again.
    w.clear_segment();
    assert!(w.dirty && w.segment.is_none());
    let _ = frame(&mut h, &mut w, &s);
    assert_eq!(w.result.as_ref().unwrap().range, (0, 80_000));
    // Without V markers Run segment runs on the selection.
    w.doc_v = None;
    w.run_on_segment(&mut Vec::new());
    assert_eq!(w.segment, None);
}

/// P-44 golden: on a BPSK record whose second half is noisy the strip is clearly worse
/// there; `Best` sets the V markers to the clean half; a click on a block and a drag over
/// blocks set them to those blocks; another setting makes the curve stale.
#[test]
fn quality_strip_selects_the_good_half() {
    let len = 120_000;
    let s = bpsk(len, 25.0, 3.0);
    let mut w = win();
    let mut h = Harness::new();
    let _ = frame(&mut h, &mut w, &s);
    assert!(w.quality.is_none());
    let mut acts = Vec::new();
    w.request_quality(&mut acts);
    assert!(w.q_computing);
    run_jobs(&mut w, &s, &acts);
    let c = w.quality.clone().unwrap();
    assert!(!w.q_computing && !w.quality_stale());
    let half = len / 2;
    let mean = |f: &dyn Fn(&pp_quality::QualityBlock) -> bool| {
        let v: Vec<f64> = c.blocks.iter().filter(|b| f(b)).map(|b| b.db).collect();
        v.iter().sum::<f64>() / v.len() as f64
    };
    let (good, bad) = (mean(&|b| b.end <= half), mean(&|b| b.start >= half));
    assert!(good > bad + 8.0, "{good} {bad}");
    // Best: the clean half (within one block).
    let mut acts = Vec::new();
    let (a, b) = w.select_best(&mut acts).unwrap();
    assert_eq!(markers(&acts), vec![(a, b)]);
    let blk = len / c.blocks.len();
    assert!(a <= blk && b.abs_diff(half) <= blk, "{a} {b}");

    // The drawn strip: a click (no markers, P-45), a double-click on a block, a drag over
    // blocks.
    let _ = frame(&mut h, &mut w, &s);
    let r = w.q_rect;
    assert!(r.width() > 300.0 && r.height() > 30.0, "{r:?}");
    let x_at = |f: f32| r.left() + f * r.width();
    let y = r.center().y;
    let mut acts = Vec::new();
    h.click(
        Pos2::new(x_at(0.25), y),
        PointerButton::Primary,
        &mut |ui| {
            acts.extend(w.ui(ui, &SignalParams::default(), &[]));
        },
    );
    assert!(markers(&acts).is_empty(), "{acts:?}");
    run_jobs(&mut w, &s, &acts);
    let acts = double_click(&mut h, &mut w, &s, Pos2::new(x_at(0.25), y));
    let m = markers(&acts);
    assert_eq!(m.len(), 1, "{acts:?}");
    let i = c.block_at(len / 4).unwrap();
    assert_eq!(m[0], (c.blocks[i].start, c.blocks[i].end));
    // Drag from 10 % to 40 %.
    let press = |pressed: bool, x: f32| Event::PointerButton {
        pos: Pos2::new(x, y),
        button: PointerButton::Primary,
        pressed,
        modifiers: Modifiers::NONE,
    };
    let mut all = Vec::new();
    all.extend(frame_with(
        &mut h,
        &mut w,
        &s,
        vec![Event::PointerMoved(Pos2::new(x_at(0.1), y))],
    ));
    all.extend(frame_with(&mut h, &mut w, &s, vec![press(true, x_at(0.1))]));
    for f in [0.15, 0.25, 0.35, 0.4] {
        all.extend(frame_with(
            &mut h,
            &mut w,
            &s,
            vec![Event::PointerMoved(Pos2::new(x_at(f), y))],
        ));
    }
    all.extend(frame_with(
        &mut h,
        &mut w,
        &s,
        vec![press(false, x_at(0.4))],
    ));
    let m = markers(&all);
    assert_eq!(m.len(), 1, "{all:?}");
    let (i0, i1) = (
        c.block_at((len as f64 * 0.1) as usize).unwrap(),
        c.block_at((len as f64 * 0.4) as usize).unwrap(),
    );
    let want = c.span(i0, i1).unwrap();
    assert!(
        m[0].0.abs_diff(want.0) <= blk && m[0].1.abs_diff(want.1) <= blk,
        "{m:?} vs {want:?}"
    );
    // The hover read-out: time and value.
    let _ = frame_with(
        &mut h,
        &mut w,
        &s,
        vec![Event::PointerMoved(Pos2::new(x_at(0.75), y))],
    );
    assert!(w.hover.contains(" s   S/N "), "{}", w.hover);
    // Another BR: the curve is stale until Quality again.
    w.params.br = 1001.0;
    assert!(w.quality_stale());
    let mut acts = Vec::new();
    w.request_quality(&mut acts);
    assert!(matches!(acts[..], [PpAction::Quality(p)] if p.demod.br == 1001.0));
    w.quality_failed(None);
    assert!(!w.q_computing && w.q_error.is_none());
    w.quality_failed(Some("refused".into()));
    assert_eq!(w.q_error.as_deref(), Some("refused"));
}

/// Review: Speed max with NonStop keeps the end of the last pass on the plane (no wrap
/// every frame), with AutoReset (wrap 0) and without (wrap at the last pass).
#[test]
fn max_speed_with_nonstop_shows_the_last_pass() {
    let mut w = win();
    w.continuous = true;
    w.tail = 300;
    for wrap in [0, 500] {
        w.playing = true;
        w.paused = false;
        w.pos = 10.0;
        w.speed = SPEED_MAX;
        for _ in 0..5 {
            let (a, b) = w.visible(1000, 0.05, wrap);
            assert_eq!((a, b), (700, 1000), "wrap {wrap}");
        }
        assert!(w.playing, "NonStop keeps playing");
        // A non-finite (old session) speed is max too.
        w.speed = f64::INFINITY;
        assert_eq!(w.visible(1000, 0.05, wrap), (700, 1000));
        // A normal speed still wraps at the end.
        w.speed = 100.0;
        w.pos = 999.5;
        let _ = w.visible(1000, 0.1, wrap);
        assert_eq!(w.pos, wrap as f64);
    }
    // Without NonStop max ends the run with everything shown.
    w.continuous = false;
    w.playing = true;
    w.speed = SPEED_MAX;
    assert_eq!(w.visible(1000, 0.05, 0), (0, 1000));
    assert!(!w.playing);
}

/// Review: no position while the shown result is not the run's (waiting for the run Start
/// asked for, or a result of another segment); the quality curve is stale on another
/// selection.
#[test]
fn no_stale_position_and_selection_staleness() {
    let s = bpsk(40_000, 25.0, 25.0);
    let mut w = win();
    let mut h = Harness::new();
    let _ = frame(&mut h, &mut w, &s);
    w.press_start();
    w.set_pos(2000.0);
    assert!(w.play_position().is_some());
    w.computing = true;
    w.restart_on_result = true;
    assert_eq!(w.play_position(), None);
    w.computing = false;
    w.restart_on_result = false;
    w.segment = Some((8_000, 16_000));
    assert_eq!(
        w.play_position(),
        None,
        "the result is of the whole selection"
    );
    w.segment = None;
    assert!(w.play_position().is_some());
    // Quality: another selection makes the curve stale.
    let mut acts = Vec::new();
    w.request_quality(&mut acts);
    run_jobs(&mut w, &s, &acts);
    assert!(!w.quality_stale());
    w.sel = Selection::default().with_time(0, 20_000);
    assert!(w.quality_stale());
}

/// P-45: the strip frames the upper graph's window; it follows the time bar and `Blocks`;
/// a click on the strip moves the window there (a new live graph is asked for, no markers
/// change); a drag still sets the markers.
#[test]
fn quality_strip_and_the_upper_graph_window_are_linked() {
    let len = 120_000;
    let s = bpsk(len, 25.0, 3.0);
    let mut w = win();
    w.isd.params.blocks = 10; // 5120 samples
    let mut h = Harness::new();
    // The live graph is computed (as the app does); the rest as run_jobs.
    let live = |w: &mut PhasePlaneWin, acts: &[PpAction]| {
        for a in acts {
            if let PpAction::Preview(p) = a {
                let v =
                    sa_analysis::isd_view::compute(&s, &w.sel, p, &sa_dsp::no_progress).unwrap();
                w.set_preview(v);
            }
        }
        let rest: Vec<PpAction> = acts
            .iter()
            .filter(|a| !matches!(a, PpAction::Preview(_)))
            .cloned()
            .collect();
        run_jobs(w, &s, &rest);
    };
    let step = |h: &mut Harness, w: &mut PhasePlaneWin, ev: Vec<Event>| {
        let mut acts = Vec::new();
        h.frame(ev, &mut |ui| {
            acts.extend(w.ui(ui, &SignalParams::default(), &[]))
        });
        live(w, &acts);
        acts
    };
    let _ = step(&mut h, &mut w, Vec::new());
    assert!(w.preview.is_some());
    // No curve: no frame.
    assert_eq!(w.quality_frame(), None);
    let mut acts = Vec::new();
    w.request_quality(&mut acts);
    run_jobs(&mut w, &s, &acts);
    assert_eq!(w.upper_window(), Some((0, 5120)));
    assert_eq!(w.quality_frame(), Some((0, 5120)));
    // The time bar (or anything that moves the window) moves the frame; Blocks its width.
    w.set_view_start(Some(30_000));
    assert_eq!(w.quality_frame(), Some((30_000, 35_120)));
    w.isd.params.blocks = 20;
    assert_eq!(w.quality_frame(), Some((30_000, 40_240)));
    w.set_view_start(Some(1_000_000));
    assert_eq!(w.quality_frame(), Some((len - 10_240, len)));
    w.set_view_start(Some(30_000));
    let _ = step(&mut h, &mut w, Vec::new());

    // A click at 75 % of the strip: the window is centred there, a live graph is asked for,
    // the markers stay.
    let r = w.q_rect;
    let y = r.center().y;
    let at = |f: f32| Pos2::new(r.left() + f * r.width(), y);
    let mut acts = step(&mut h, &mut w, vec![Event::PointerMoved(at(0.75))]);
    for pressed in [true, false] {
        acts.extend(step(
            &mut h,
            &mut w,
            vec![Event::PointerButton {
                pos: at(0.75),
                button: PointerButton::Primary,
                pressed,
                modifiers: Modifiers::NONE,
            }],
        ));
    }
    assert!(markers(&acts).is_empty(), "{acts:?}");
    let centre = (len as f64 * 0.75) as usize;
    let st = w.view_start().unwrap();
    assert!(st.abs_diff(centre - 5120) <= 400, "{st}");
    let pv: Vec<_> = acts
        .iter()
        .filter_map(|a| match a {
            PpAction::Preview(p) => Some(p.start),
            _ => None,
        })
        .collect();
    assert_eq!(pv, vec![st], "{acts:?}");
    assert_eq!(w.preview.as_ref().unwrap().window, (st, st + 10_240));
    assert_eq!(w.quality_frame(), Some((st, st + 10_240)));
    // At the end of the strip: clamped to the last full window.
    let mut acts = step(&mut h, &mut w, vec![Event::PointerMoved(at(0.999))]);
    for pressed in [true, false] {
        acts.extend(step(
            &mut h,
            &mut w,
            vec![Event::PointerButton {
                pos: at(0.999),
                button: PointerButton::Primary,
                pressed,
                modifiers: Modifiers::NONE,
            }],
        ));
    }
    assert!(markers(&acts).is_empty());
    assert_eq!(w.quality_frame(), Some((len - 10_240, len)));
    // The hover tells the gestures.
    let _ = step(&mut h, &mut w, vec![Event::PointerMoved(at(0.3))]);
    assert!(
        w.hover
            .contains("click: show here, double-click: mark block, drag: mark span")
    );

    // A double-click sets the markers to the block; a drag to the span.
    let c = w.quality.clone().unwrap();
    for _ in 0..4 {
        let _ = step(&mut h, &mut w, Vec::new()); // past the double-click time
    }
    let acts = double_click(&mut h, &mut w, &s, at(0.3));
    let i = c.block_at((len as f64 * 0.3) as usize).unwrap();
    assert_eq!(markers(&acts), vec![(c.blocks[i].start, c.blocks[i].end)]);
    for _ in 0..8 {
        let _ = step(&mut h, &mut w, Vec::new());
    }
    let press = |pressed: bool, f: f32| Event::PointerButton {
        pos: at(f),
        button: PointerButton::Primary,
        pressed,
        modifiers: Modifiers::NONE,
    };
    let before = w.view_start();
    let mut all = step(&mut h, &mut w, vec![Event::PointerMoved(at(0.1))]);
    all.extend(step(&mut h, &mut w, vec![press(true, 0.1)]));
    for f in [0.15, 0.2, 0.25] {
        all.extend(step(&mut h, &mut w, vec![Event::PointerMoved(at(f))]));
    }
    all.extend(step(&mut h, &mut w, vec![press(false, 0.25)]));
    let m = markers(&all);
    assert_eq!(m.len(), 1, "{all:?}");
    let want = c
        .span(
            c.block_at((len as f64 * 0.1) as usize).unwrap(),
            c.block_at((len as f64 * 0.25) as usize).unwrap(),
        )
        .unwrap();
    let blk = len / c.blocks.len();
    assert!(m[0].0.abs_diff(want.0) <= blk && m[0].1.abs_diff(want.1) <= blk);
    // A drag does not move the window.
    assert_eq!(w.view_start(), before);
}
