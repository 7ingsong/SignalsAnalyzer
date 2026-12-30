//! Tester: P-40…P-44 (GitHub #25 stage 2) on the drawn PhasePlane window — the run speed per
//! frame, Pause / Resume, Mark segment on other SR / BR ratios and with a selection that
//! starts mid-file, Run segment, sessions (round-trip, old and odd ones) and the quality
//! curve's staleness / request rules. The jobs are run at once in the test, as the app
//! would.

use super::run_ctl::SPEED_MAX;
use super::*;
use crate::ui_kit::harness::Harness;
use sa_analysis::pp_quality;

/// BPSK RRC 0.35 at `fc`, `secs` seconds, 25 dB.
fn bpsk(sr: f64, br: f64, fc: f64, len: usize, seed: u64) -> sa_core::Signal {
    let x = sa_gen::shaped(&sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Bpsk,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: sr,
        carrier: fc,
        baud: br,
        len,
        amp: 0.3,
        complex: false,
        seed,
    });
    sa_core::Signal::new(sa_gen::add_awgn(&x, 25.0, seed + 1), sr, "t")
}

fn win(sr: f64, br: f64, fc: f64, sel: Selection) -> PhasePlaneWin {
    let mut sh = Shared::default();
    sh.set_br(br);
    sh.set_sc(fc);
    let mut w = PhasePlaneWin::new(
        7,
        DocId(1),
        "t".into(),
        sel,
        &SignalParams::default(),
        &sh,
        0.0,
    );
    w.single_run_defaults();
    w.params.n_ary = 2;
    w.params.carrier = fc;
    w.params.br = br;
    w.sample_rate = sr;
    w
}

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

fn frame(h: &mut Harness, w: &mut PhasePlaneWin, s: &sa_core::Signal) -> Vec<PpAction> {
    let mut acts = Vec::new();
    h.frame(Vec::new(), &mut |ui| {
        acts.extend(w.ui(ui, &SignalParams::default(), &[]));
    });
    run_jobs(w, s, &acts);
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

/// P-40: after the frame time has settled (0.05 s per frame), every frame advances
/// `speed × dt` symbols, for slow, medium and fast speeds.
#[test]
fn every_frame_advances_speed_times_dt() {
    let s = bpsk(8000.0, 1000.0, 1800.0, 400_000, 3); // 50 000 symbols
    for speed in [1.0, 40.0, 2000.0, 20_000.0] {
        let mut w = win(8000.0, 1000.0, 1800.0, Selection::default());
        let mut h = Harness::new();
        let _ = frame(&mut h, &mut w, &s);
        w.speed = speed;
        w.press_start();
        for _ in 0..30 {
            let _ = frame(&mut h, &mut w, &s);
        }
        assert!(w.playing, "speed {speed}");
        let mut steps = Vec::new();
        for _ in 0..10 {
            let p0 = w.pos;
            let _ = frame(&mut h, &mut w, &s);
            steps.push(w.pos - p0);
        }
        let want = speed * 0.05;
        for d in &steps {
            assert!(
                (d - want).abs() <= 0.1 * want,
                "speed {speed}: steps {steps:?}, want {want}"
            );
        }
    }
}

/// P-41: frames during a pause change neither the position, the shown symbols, the fields
/// nor the result — also when the speed slider moves meanwhile; Resume continues from the
/// paused symbol at the new speed; Start while paused starts over; a paused run has a
/// position in seconds on the record.
#[test]
fn pause_freezes_the_run_and_resume_continues() {
    let s = bpsk(8000.0, 1000.0, 1800.0, 160_000, 5);
    let mut w = win(8000.0, 1000.0, 1797.0, Selection::default());
    let mut h = Harness::new();
    let _ = frame(&mut h, &mut w, &s);
    let r0 = w.result.clone().unwrap();
    let n = r0.symbols.len();
    w.speed = 500.0;
    w.press_start();
    for _ in 0..40 {
        let _ = frame(&mut h, &mut w, &s);
    }
    assert!(w.playing && w.pos > 100.0, "{}", w.pos);
    assert!(w.press_pause() && w.paused);
    let (pos, fields, shown) = (w.pos, w.shown_carrier_br(), w.shown_range(n));
    let t = w.position_secs().unwrap();
    assert!(
        (t - pos / 1000.0).abs() <= 1.0 / 1000.0,
        "{t} vs {}",
        pos / 1000.0
    );
    for i in 0..15 {
        if i == 5 {
            w.speed = 5000.0;
        }
        let acts = frame(&mut h, &mut w, &s);
        assert!(!acts.contains(&PpAction::Demod), "{acts:?}");
        assert_eq!(w.pos, pos);
        assert_eq!(w.shown_carrier_br(), fields);
        assert_eq!(w.shown_range(n), shown);
        assert_eq!(w.position_secs(), Some(t));
        assert!(Arc::ptr_eq(w.result.as_ref().unwrap(), &r0));
    }
    // Resume at the new speed.
    assert!(w.press_pause() && !w.paused);
    let _ = frame(&mut h, &mut w, &s);
    let step = w.pos - pos;
    assert!(step > 0.0 && step <= 5000.0 * 0.1 + 1e-9, "{step}");
    assert!(w.position_secs().unwrap() > t);
    // Pause again, then Start: a new run from the beginning, not paused.
    assert!(w.press_pause());
    w.press_start();
    assert!(!w.paused && w.playing);
    assert_eq!(w.pos, 0.0);
}

/// P-42 at 48 kHz / 2400 Bd (20 samples per symbol) with the window's selection starting
/// mid-file: during a run at symbol 4000 with `Points...` = 1000 the markers are the record
/// samples of symbols 3000…4000 of the selection; a tail longer than the position starts
/// at the selection; after `Clear` the markers start where the display was erased; after a
/// Break mid-run (stopped) they cover the symbols up to the position.
#[test]
fn mark_segment_mid_file_selection_48k() {
    let (sr, br) = (48_000.0, 2400.0);
    let s = bpsk(sr, br, 6000.0, 48_000 * 4, 9); // 9600 symbols
    let s0 = 12_345;
    let sel = Selection::default().with_time(s0, 48_000 * 4);
    let mut w = win(sr, br, 6000.0, sel);
    w.life = true;
    let mut h = Harness::new();
    let _ = frame(&mut h, &mut w, &s);
    assert_eq!(w.result.as_ref().unwrap().range, (s0, 48_000 * 4));
    let sps = 20.0;
    w.press_start();
    w.paused = true;
    w.tail = 1000;
    w.set_pos(4000.0);
    let mut acts = Vec::new();
    assert!(w.mark_segment(&mut acts));
    let (a, b) = markers(&acts)[0];
    let (ea, eb) = (s0 + 3000 * 20, s0 + 4000 * 20);
    assert!(
        a.abs_diff(ea) as f64 <= sps && b.abs_diff(eb) as f64 <= sps,
        "{a} {b} vs {ea} {eb}"
    );
    // The position of the run is the end of the shown symbols.
    let p = w.play_position().unwrap();
    assert_eq!(p, b);
    // A tail longer than the position: from the start of the selection.
    w.tail = 5000;
    let mut acts = Vec::new();
    w.mark_segment(&mut acts);
    let (a, b) = markers(&acts)[0];
    assert_eq!(a, s0);
    assert!(b.abs_diff(eb) as f64 <= sps);
    // Clear at symbol 3500: the display (and the markers) start there.
    w.set_pos(3500.0);
    w.erase_from = 3500;
    w.set_pos(4000.0);
    let mut acts = Vec::new();
    w.mark_segment(&mut acts);
    let (a, _) = markers(&acts)[0];
    assert!(a.abs_diff(s0 + 3500 * 20) as f64 <= sps, "{a}");
    w.erase_from = 0;
    // Break mid-run: stopped at symbol 4000, everything up to it is shown.
    let mut acts = Vec::new();
    w.press_break(&mut acts);
    assert!(!w.playing);
    let mut acts = Vec::new();
    w.mark_segment(&mut acts);
    let (a, b) = markers(&acts)[0];
    assert_eq!(a, s0);
    assert!(b.abs_diff(eb) as f64 <= sps, "{b} vs {eb}");
    assert_eq!(w.play_position(), None, "no run plays");
}

/// P-43: Run segment while a run is playing breaks it and starts on the V markers; the
/// result covers exactly the markers and is current; the position of the new run lies in
/// the segment; Mark segment after it stays inside the segment; empty / reversed markers
/// mean no segment; Whole and a later Start use the selection again.
#[test]
fn run_segment_during_a_run() {
    let s = bpsk(8000.0, 1000.0, 1800.0, 96_000, 11);
    let sel = Selection::default().with_time(4_000, 90_000);
    let mut w = win(8000.0, 1000.0, 1800.0, sel);
    w.speed = 200.0;
    let mut h = Harness::new();
    let _ = frame(&mut h, &mut w, &s);
    w.press_start();
    for _ in 0..5 {
        let _ = frame(&mut h, &mut w, &s);
    }
    assert!(w.playing);
    w.doc_v = Some((30_000, 60_000));
    let mut acts = Vec::new();
    w.run_on_segment(&mut acts);
    assert_eq!(w.segment, Some((30_000, 60_000)));
    assert!(w.playing && !w.paused);
    assert_eq!(
        w.play_position(),
        None,
        "the shown result is not the segment's yet"
    );
    let acts = frame(&mut h, &mut w, &s);
    assert!(acts.contains(&PpAction::Demod), "{acts:?}");
    let r = w.result.clone().unwrap();
    assert_eq!(r.range, (30_000, 60_000));
    assert!(w.result_is_current());
    for _ in 0..10 {
        let _ = frame(&mut h, &mut w, &s);
    }
    let p = w.play_position().unwrap();
    assert!((30_000..=60_000).contains(&p), "{p}");
    let mut acts = Vec::new();
    assert!(w.mark_segment(&mut acts));
    let (a, b) = markers(&acts)[0];
    assert!(a >= 30_000 && b <= 60_000 && b > a, "{a} {b}");
    // Changing the segment makes the result stale.
    w.segment = Some((30_000, 50_000));
    assert!(!w.result_is_current());
    w.segment = Some((30_000, 60_000));
    assert!(w.result_is_current());
    // Empty / reversed markers: no segment (the selection).
    for v in [Some((40_000, 40_000)), None] {
        w.doc_v = v;
        w.run_on_segment(&mut Vec::new());
        assert_eq!(w.segment, None, "{v:?}");
        assert_eq!(w.demod_sel().time, Some((4_000, 90_000)));
    }
    let _ = frame(&mut h, &mut w, &s);
    assert_eq!(w.result.as_ref().unwrap().range, (4_000, 90_000));
}

/// Sessions (P-40, P-43): the whole state round-trips through JSON (speed, segment, clock
/// phase); a session from before stage 2 (no `segment`, no `view_start`) loads with no
/// segment; a reversed / empty stored segment is dropped; a non-finite, zero or negative
/// stored speed keeps the window's speed.
#[test]
fn sessions_round_trip_old_and_odd() {
    let mut w = win(
        8000.0,
        1000.0,
        1800.0,
        Selection::default().with_time(100, 50_000),
    );
    w.speed = 37.5;
    w.segment = Some((1_000, 20_000));
    w.params.timing_offset = -0.3;
    let st = w.session_state();
    let json = serde_json::to_string(&st).unwrap();
    let back: PpState = serde_json::from_str(&json).unwrap();
    assert_eq!(back, st);
    let mut w2 = win(8000.0, 1000.0, 1800.0, Selection::default());
    w2.restore_session(&back);
    assert_eq!(w2.speed, 37.5);
    assert_eq!(w2.segment, Some((1_000, 20_000)));
    assert_eq!(w2.params.timing_offset, -0.3);
    assert_eq!(w2.demod_sel().time, Some((1_000, 20_000)));
    assert_eq!(w2.sel.time, Some((100, 50_000)));
    assert!(w2.dirty);
    assert!(!w2.paused && !w2.playing);

    // A session before GitHub #25 (no view_start) and before stage 2 (no segment).
    let mut j = serde_json::to_value(&st).unwrap();
    let o = j.as_object_mut().unwrap();
    o.remove("segment");
    o.remove("view_start");
    let old: PpState = serde_json::from_value(j).unwrap();
    assert_eq!(old.segment, None);
    let mut w3 = win(8000.0, 1000.0, 1800.0, Selection::default());
    w3.segment = Some((5, 10));
    w3.restore_session(&old);
    assert_eq!(w3.segment, None);
    assert_eq!(w3.demod_sel().time, Some((100, 50_000)));

    // Odd stored values.
    let default_speed = win(8000.0, 1000.0, 1800.0, Selection::default()).speed;
    for (speed, seg) in [
        (f64::NAN, Some((20_000, 1_000))),
        (0.0, Some((7, 7))),
        (-5.0, None),
        (f64::INFINITY, None),
    ] {
        let mut st2 = st.clone();
        st2.speed = speed;
        st2.segment = seg;
        let mut w4 = win(8000.0, 1000.0, 1800.0, Selection::default());
        w4.restore_session(&st2);
        assert_eq!(w4.speed, default_speed, "speed {speed}");
        assert_eq!(w4.segment, None, "{seg:?}");
    }
    // A speed above the slider's end is kept (shown as max).
    let mut st2 = st.clone();
    st2.speed = 5.0 * SPEED_MAX;
    let mut w5 = win(8000.0, 1000.0, 1800.0, Selection::default());
    w5.restore_session(&st2);
    assert!(run_ctl::is_max_speed(w5.speed));
}

/// P-44 request rules: one job at a time; the curve uses one pass without NonStop whatever
/// the window's passes / NonStop; display-only settings (speed, Points..., NonStop, Life)
/// do not make the curve stale, demodulator settings (Carrier, BR, n-Ary, RRC, PLL, AFC,
/// Synch BR) do; `Best` without a curve or on an all-floor curve sets nothing; block spans
/// past the curve are clamped.
#[test]
fn quality_request_and_staleness_rules() {
    let s = bpsk(8000.0, 1000.0, 1800.0, 48_000, 13);
    let mut w = win(8000.0, 1000.0, 1800.0, Selection::default());
    w.continuous = true;
    w.params.non_stop = true;
    w.params.passes = 3;
    let mut acts = Vec::new();
    assert!(w.select_best(&mut acts).is_none() && acts.is_empty());
    w.request_quality(&mut acts);
    w.request_quality(&mut acts);
    assert_eq!(acts.len(), 1, "one job at a time: {acts:?}");
    let PpAction::Quality(p) = acts[0] else {
        panic!("{acts:?}")
    };
    assert_eq!((p.demod.passes, p.demod.non_stop), (1, false));
    assert_eq!(p.demod.n_ary, 2);
    assert_eq!(p.block_symbols, 0);
    run_jobs(&mut w, &s, &acts);
    assert!(!w.quality_stale());
    let c = w.quality.clone().unwrap();
    assert_eq!(c.range, (0, 48_000));

    // Display-only settings.
    w.speed = 3.0;
    w.tail = 17;
    w.life = !w.life;
    w.params.non_stop = false;
    w.params.passes = 1;
    assert!(!w.quality_stale(), "display settings made the curve stale");

    // Demodulator settings.
    let base = w.params;
    type Change = (&'static str, fn(&mut DemodParams));
    let changes: [Change; 7] = [
        ("carrier", |p| p.carrier += 1.0),
        ("br", |p| p.br += 1.0),
        ("n-ary", |p| p.n_ary = 4),
        ("rrc", |p| p.rrc = None),
        ("pll", |p| p.pll = PllSpeed::Slow),
        ("afc", |p| p.afc = !p.afc),
        ("synch br", |p| p.clock_recovery = !p.clock_recovery),
    ];
    for (what, f) in changes {
        f(&mut w.params);
        assert!(w.quality_stale(), "{what}");
        w.params = base;
        assert!(!w.quality_stale(), "{what} back");
    }

    // Spans past the curve are clamped; reversed spans are ordered.
    let n = c.blocks.len();
    let mut acts = Vec::new();
    assert_eq!(w.select_blocks(n + 5, 0, &mut acts), Some((0, 48_000)));
    assert_eq!(markers(&acts), vec![(0, 48_000)]);

    // An all-floor curve: Best sets nothing.
    let z = sa_core::Signal::new(vec![0.0f32; 48_000].into(), 8000.0, "z");
    let mut acts = Vec::new();
    w.request_quality(&mut acts);
    run_jobs(&mut w, &z, &acts);
    assert!(w.quality.as_ref().unwrap().blocks.iter().all(|b| b.floor));
    let mut acts = Vec::new();
    assert!(w.select_best(&mut acts).is_none());
    assert!(acts.is_empty(), "{acts:?}");
}

// ------------------------------------------------------------------ P-45 (follow-up)

/// One frame with `events`; the live-graph job is run at once (one at a time, as the app),
/// the rest as [`run_jobs`]. Returns the actions.
fn live_step(
    h: &mut Harness,
    w: &mut PhasePlaneWin,
    s: &sa_core::Signal,
    events: Vec<eframe::egui::Event>,
    run_preview: bool,
) -> Vec<PpAction> {
    let mut acts = Vec::new();
    h.frame(events, &mut |ui| {
        acts.extend(w.ui(ui, &SignalParams::default(), &[]))
    });
    for a in &acts {
        if let PpAction::Preview(p) = a
            && run_preview
        {
            let v = sa_analysis::isd_view::compute(s, &w.sel, p, &sa_dsp::no_progress).unwrap();
            w.set_preview(v);
        }
    }
    let rest: Vec<PpAction> = acts
        .iter()
        .filter(|a| !matches!(a, PpAction::Preview(_)))
        .cloned()
        .collect();
    run_jobs(w, s, &rest);
    acts
}

fn click_events(pos: Pos2) -> [Vec<eframe::egui::Event>; 3] {
    use eframe::egui::{Event, Modifiers, PointerButton};
    let b = |pressed| Event::PointerButton {
        pos,
        button: PointerButton::Primary,
        pressed,
        modifiers: Modifiers::NONE,
    };
    [
        vec![Event::PointerMoved(pos)],
        vec![b(true)],
        vec![b(false)],
    ]
}

fn previews(acts: &[PpAction]) -> Vec<usize> {
    acts.iter()
        .filter_map(|a| match a {
            PpAction::Preview(p) => Some(p.start),
            _ => None,
        })
        .collect()
}

/// A single click at fraction `f` of the strip (three frames); the actions.
fn click_strip(
    h: &mut Harness,
    w: &mut PhasePlaneWin,
    s: &sa_core::Signal,
    f: f32,
    run_preview: bool,
) -> Vec<PpAction> {
    let r = w.q_rect;
    let pos = Pos2::new(r.left() + f * r.width(), r.center().y);
    let mut acts = Vec::new();
    for ev in click_events(pos) {
        acts.extend(live_step(h, w, s, ev, run_preview));
    }
    // Past the double-click time before the next gesture.
    for _ in 0..8 {
        acts.extend(live_step(h, w, s, Vec::new(), run_preview));
    }
    acts
}

/// P-45 with the window's selection mid-file (absolute samples): the frame is the upper
/// window within the curve; a click centres the window on the click (one live graph at the
/// right start, no markers); a click at the very start or end clamps the window to the
/// selection; Blocks × 512 longer than the selection frames the whole curve and a click
/// leaves the window at the selection's start.
#[test]
fn strip_click_and_frame_on_a_mid_file_selection() {
    let len = 120_000;
    let s = bpsk(8000.0, 1000.0, 1800.0, len, 21);
    let (a, b) = (20_000, 100_000);
    let mut w = win(8000.0, 1000.0, 1800.0, Selection::default().with_time(a, b));
    w.isd.params.blocks = 8; // 4096 samples
    let mut h = Harness::new();
    let _ = live_step(&mut h, &mut w, &s, Vec::new(), true);
    assert_eq!(w.preview.as_ref().unwrap().range, (a, b));
    assert_eq!(w.quality_frame(), None, "no curve: no frame");
    let mut acts = Vec::new();
    w.request_quality(&mut acts);
    run_jobs(&mut w, &s, &acts);
    assert_eq!(w.quality.as_ref().unwrap().range, (a, b));
    assert_eq!(w.quality_frame(), Some((a, a + 4096)));
    let _ = live_step(&mut h, &mut w, &s, Vec::new(), true);
    let r = w.q_rect;
    assert!(r.width() > 300.0, "{r:?}");

    // Click at 40 %: centred there.
    let acts = click_strip(&mut h, &mut w, &s, 0.4, true);
    assert!(markers(&acts).is_empty(), "{acts:?}");
    let centre = a + ((b - a) as f64 * 0.4) as usize;
    let st = w.view_start().unwrap();
    let px = (b - a) as f64 / f64::from(r.width());
    assert!(
        (st as f64 - (centre as f64 - 2048.0)).abs() <= 2.0 * px,
        "{st} vs {}",
        centre - 2048
    );
    assert_eq!(previews(&acts), vec![st], "{acts:?}");
    assert_eq!(w.preview.as_ref().unwrap().window, (st, st + 4096));
    assert_eq!(w.quality_frame(), Some((st, st + 4096)));

    // Click at the very start / end: clamped to the selection.
    let _ = click_strip(&mut h, &mut w, &s, 0.001, true);
    assert_eq!(w.quality_frame(), Some((a, a + 4096)));
    assert_eq!(w.preview.as_ref().unwrap().window, (a, a + 4096));
    let _ = click_strip(&mut h, &mut w, &s, 0.999, true);
    assert_eq!(w.quality_frame(), Some((b - 4096, b)));
    assert_eq!(w.preview.as_ref().unwrap().window, (b - 4096, b));

    // Blocks × 512 longer than the selection: the whole curve.
    w.isd.params.blocks = 200; // 102 400 samples > 80 000
    let _ = live_step(&mut h, &mut w, &s, Vec::new(), true);
    assert_eq!(w.quality_frame(), Some((a, b)));
    let acts = click_strip(&mut h, &mut w, &s, 0.6, true);
    assert!(markers(&acts).is_empty());
    assert_eq!(w.preview.as_ref().unwrap().window, (a, b));
    assert_eq!(w.quality_frame(), Some((a, b)));
}

/// P-45: one live-graph job at a time — clicks while one runs ask for nothing until it ends,
/// then one job at the last click's window; a drag asks for no live graph and keeps the
/// window; a double-click sets the markers to the block once.
#[test]
fn strip_clicks_while_the_live_graph_runs_and_drag_double_click() {
    let len = 96_000;
    let s = bpsk(8000.0, 1000.0, 1800.0, len, 23);
    let mut w = win(8000.0, 1000.0, 1800.0, Selection::default());
    w.isd.params.blocks = 10; // 5120
    let mut h = Harness::new();
    let _ = live_step(&mut h, &mut w, &s, Vec::new(), true);
    let mut acts = Vec::new();
    w.request_quality(&mut acts);
    run_jobs(&mut w, &s, &acts);
    let _ = live_step(&mut h, &mut w, &s, Vec::new(), true);

    // First click: a job is asked for and (in the test) left running.
    let a1 = click_strip(&mut h, &mut w, &s, 0.3, false);
    assert_eq!(previews(&a1).len(), 1, "{a1:?}");
    assert!(w.pv_computing);
    // Two more clicks while it runs: no new job; the window (and the frame) follow at once.
    let a2 = click_strip(&mut h, &mut w, &s, 0.5, false);
    let a3 = click_strip(&mut h, &mut w, &s, 0.7, false);
    assert!(
        previews(&a2).is_empty() && previews(&a3).is_empty(),
        "{a2:?} {a3:?}"
    );
    let st = w.view_start().unwrap();
    assert!(
        st.abs_diff((len as f64 * 0.7) as usize - 2560) <= 400,
        "{st}"
    );
    assert_eq!(w.quality_frame(), Some((st, st + 5120)));
    // The job ends: the next frame asks for the last click's window, once.
    w.preview_failed(None);
    let a4 = live_step(&mut h, &mut w, &s, Vec::new(), true);
    assert_eq!(previews(&a4), vec![st], "{a4:?}");
    let a5 = live_step(&mut h, &mut w, &s, Vec::new(), true);
    assert!(previews(&a5).is_empty());

    // A drag: markers, no live graph, the window stays.
    let c = w.quality.clone().unwrap();
    let r = w.q_rect;
    let y = r.center().y;
    let at = |f: f32| Pos2::new(r.left() + f * r.width(), y);
    use eframe::egui::{Event, Modifiers, PointerButton};
    let press = |pressed: bool, f: f32| Event::PointerButton {
        pos: at(f),
        button: PointerButton::Primary,
        pressed,
        modifiers: Modifiers::NONE,
    };
    let before = w.view_start();
    let mut all = live_step(&mut h, &mut w, &s, vec![Event::PointerMoved(at(0.1))], true);
    all.extend(live_step(&mut h, &mut w, &s, vec![press(true, 0.1)], true));
    for f in [0.13, 0.17, 0.2] {
        all.extend(live_step(
            &mut h,
            &mut w,
            &s,
            vec![Event::PointerMoved(at(f))],
            true,
        ));
    }
    all.extend(live_step(&mut h, &mut w, &s, vec![press(false, 0.2)], true));
    assert_eq!(markers(&all).len(), 1, "{all:?}");
    assert!(previews(&all).is_empty(), "{all:?}");
    assert_eq!(w.view_start(), before);
    for _ in 0..8 {
        let _ = live_step(&mut h, &mut w, &s, Vec::new(), true);
    }

    // A double-click: the markers on that block, once.
    let pos = at(0.85);
    let mut acts = live_step(&mut h, &mut w, &s, vec![Event::PointerMoved(pos)], true);
    for _ in 0..2 {
        for pressed in [true, false] {
            acts.extend(live_step(
                &mut h,
                &mut w,
                &s,
                vec![Event::PointerButton {
                    pos,
                    button: PointerButton::Primary,
                    pressed,
                    modifiers: Modifiers::NONE,
                }],
                true,
            ));
        }
    }
    let i = c.block_at((len as f64 * 0.85) as usize).unwrap();
    assert_eq!(markers(&acts), vec![(c.blocks[i].start, c.blocks[i].end)]);
}

/// P-45: no frame and no window move without a live graph, with the signal spectrum in the
/// upper graph (`Spectrum` mode), or when the curve (of an older selection) does not overlap
/// the live graph's range; a partial overlap is clamped to the curve.
#[test]
fn no_frame_without_live_graph_or_overlap() {
    let len = 96_000;
    let s = bpsk(8000.0, 1000.0, 1800.0, len, 25);
    let mut w = win(
        8000.0,
        1000.0,
        1800.0,
        Selection::default().with_time(0, 40_000),
    );
    w.isd.params.blocks = 10;
    // A curve, no live graph yet.
    let mut acts = Vec::new();
    w.request_quality(&mut acts);
    run_jobs(&mut w, &s, &acts);
    assert_eq!(w.upper_window(), None);
    assert_eq!(w.quality_frame(), None);
    assert!(!w.show_at(10_000));
    assert_eq!(w.view_start(), None);

    let mut h = Harness::new();
    let _ = live_step(&mut h, &mut w, &s, Vec::new(), true);
    assert_eq!(w.quality_frame(), Some((0, 5120)));
    // Spectrum mode: the upper graph is the signal spectrum.
    w.mode = PpMode::Spectrum;
    assert_eq!(w.quality_frame(), None);
    assert!(!w.show_at(20_000));
    let _ = live_step(&mut h, &mut w, &s, Vec::new(), true);
    let acts = click_strip(&mut h, &mut w, &s, 0.5, true);
    assert!(
        previews(&acts).is_empty() && markers(&acts).is_empty(),
        "{acts:?}"
    );
    w.mode = PpMode::Plane;

    // Another selection (a restored session): the live graph follows it, the curve (stale)
    // is of the old one.
    let mut st = w.session_state();
    st.sel = Selection::default().with_time(36_000, 90_000);
    st.view_start = None;
    w.restore_session(&st);
    let _ = live_step(&mut h, &mut w, &s, Vec::new(), true);
    assert_eq!(w.preview.as_ref().unwrap().range, (36_000, 90_000));
    assert!(w.quality_stale());
    // Window 36 000…41 120 against the curve 0…40 000: clamped.
    assert_eq!(w.quality_frame(), Some((36_000, 40_000)));
    w.set_view_start(Some(60_000));
    assert_eq!(w.quality_frame(), None, "no overlap");
}
