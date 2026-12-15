//! ISD corrector as in SA 6.2.6.7 (task E, tester's STANAG 4285 video): `(B)` changes only
//! the X^N line's peak-to-noise figure (P-54), `Reset` brings the live graph back (P-32),
//! the Mode group shows the combined state (P-31), the corrector trains on the upper graph's
//! window (P-55) and `Corr-ON` demodulates only the part that is run (P-43).

use super::*;
use crate::ui_kit::harness::Harness;

const SR: f64 = 8000.0;

fn bpsk(len: usize) -> sa_core::Signal {
    let p = sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Bpsk,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: 1800.0,
        baud: 1200.0,
        len,
        amp: 0.3,
        complex: false,
        seed: 41,
    };
    let extra = sa_gen::ShapedExtra {
        channel: vec![(0.0, (1.0, 0.0)), (1.0, (0.35, 0.2))],
        ..Default::default()
    };
    sa_core::Signal::new(
        sa_gen::add_awgn(&sa_gen::shaped_with(&p, &extra), 25.0, 42),
        SR,
        "t",
    )
}

fn win() -> PhasePlaneWin {
    let mut sh = Shared::default();
    sh.set_br(1200.0);
    sh.set_sc(1800.0);
    let mut w = PhasePlaneWin::new(
        3,
        DocId(1),
        "t".into(),
        Selection::default(),
        &SignalParams::default(),
        &sh,
        0.0,
    );
    (w.params.carrier, w.params.br, w.params.n_ary) = (1800.0, 1200.0, 2);
    w.isd.params.degree = 2;
    w.sample_rate = SR;
    w
}

/// Frames until the live graph is there (its jobs run at once).
fn settle(h: &mut Harness, w: &mut PhasePlaneWin, s: &sa_core::Signal) {
    for _ in 0..3 {
        let mut acts = Vec::new();
        h.frame(Vec::new(), &mut |ui| {
            acts.extend(w.ui(ui, &SignalParams::default(), &[]));
        });
        for a in &acts {
            match a {
                PpAction::Preview(p) => {
                    let v =
                        sa_analysis::isd_view::compute(s, &w.sel, p, &sa_dsp::no_progress).unwrap();
                    w.set_preview(v);
                }
                PpAction::Demod => w.computing = false,
                PpAction::Spectrum => w.sp_computing = false,
                _ => {}
            }
        }
    }
}

/// The ISD job as the app runs it (the loader's `run_isd` on a job thread).
fn isd_job(w: &mut PhasePlaneWin, s: &sa_core::Signal, session: Option<IsdSession>, task: IsdTask) {
    let (sig, sel) = (s.clone(), w.sel);
    let out = sa_jobs::spawn("isd", move |ctx| {
        crate::loader::run_isd(3, sig, sel, session.map(Box::new), task, ctx)
    })
    .join();
    match out {
        Some(sa_jobs::JobOutcome::Done(Ok(crate::loader::JobResult::Isd {
            session,
            view,
            ..
        }))) => {
            w.isd_done(*session, *view, false);
        }
        _ => panic!("the ISD job failed"),
    }
}

/// The parameters the panel gives a new session (as `isd_block` does).
fn new_params(w: &PhasePlaneWin) -> IsdParams {
    w.isd_session_params().0
}

fn figure(note: &str) -> f64 {
    let t = note.trim_start_matches(", line ");
    t.split(' ').next().unwrap().parse().unwrap()
}

/// P-54: `(B)` on leaves the ±Br sidebands out of the noise of the X^N line's figure (the
/// figure is never lower), and says so; off counts them. The figure is in the title of the
/// live X^N graph and of the corrector's X^N graph.
#[test]
fn b_changes_only_the_line_figure() {
    let s = bpsk(48_000);
    let mut w = win();
    let mut h = Harness::new();
    settle(&mut h, &mut w, &s);
    let v = w.preview.clone().expect("live graph");
    assert!(w.isd.b, "(B) is on by default, as in SA");
    let on = w.line_noise_note(&v.spec, 0.0, w.params.br);
    w.isd.b = false;
    let off = w.line_noise_note(&v.spec, 0.0, w.params.br);
    assert!(
        on.contains("(B: without ±Br)") && !off.contains("(B"),
        "{on} | {off}"
    );
    assert!(figure(&on) >= figure(&off), "{on} | {off}");
    assert!(figure(&on) > 10.0, "{on}");
    // It changes nothing of the corrector: a session started now is the improved one.
    let p = new_params(&w);
    assert!(p.improved);
}

/// P-54 sessions: `(B)` round-trips; an older session (no `isd_b`, `improved` false from the
/// old meaning of `(B)`) loads with `(B)` on and the improved corrector on.
#[test]
fn b_in_sessions() {
    let mut w = win();
    w.isd.b = false;
    let st = w.session_state();
    let json = serde_json::to_value(&st).unwrap();
    let mut w2 = win();
    w2.restore_session(&serde_json::from_value(json.clone()).unwrap());
    assert!(!w2.isd.b);
    let mut old = json;
    old.as_object_mut().unwrap().remove("isd_b");
    old["isd_params"]["improved"] = serde_json::json!(false);
    let mut w3 = win();
    w3.restore_session(&serde_json::from_value(old).unwrap());
    assert!(w3.isd.b);
    assert!(w3.isd.params.improved);
}

/// P-32 / video item 9: after Auto the upper graph is "X^2 of the corrected signal"; Reset
/// turns the corrector off and the graph returns to the live X^N graph of the record (its
/// own spectrum and title), also once the new session of the Reset is back.
#[test]
fn reset_restores_the_live_graph() {
    let s = bpsk(48_000);
    let mut w = win();
    let mut h = Harness::new();
    settle(&mut h, &mut w, &s);
    assert_eq!(w.upper(), Upper::Live);
    let live = w.preview.clone().unwrap();
    let p = new_params(&w);
    isd_job(&mut w, &s, None, IsdTask::NewStep(p));
    assert!(w.corr_on().is_some());
    assert_eq!(w.upper(), Upper::Corrector);
    let label = w.corrector_graph_label();
    assert!(
        label.starts_with("X^2 of the corrected signal") && label.contains("dB over noise"),
        "{label}"
    );
    let mut acts = Vec::new();
    w.reset_corrector(w.isd.params, &mut acts);
    assert!(w.corr_on().is_none());
    assert_eq!(w.upper(), Upper::Live, "Reset shows the live graph at once");
    let p = match acts.as_slice() {
        [PpAction::Isd(IsdTask::New(p))] => *p,
        a => panic!("{a:?}"),
    };
    assert!(p.improved);
    // The Reset's new session (no step) leaves the live graph.
    isd_job(&mut w, &s, None, IsdTask::New(p));
    assert!(w.corr_on().is_none());
    assert!(w.isd.view.spectrum.is_none());
    assert_eq!(w.upper(), Upper::Live);
    settle(&mut h, &mut w, &s);
    assert_eq!(
        w.preview.as_ref().unwrap().spec,
        live.spec,
        "the record's X^N"
    );
}

/// P-31 / video item 19: the Mode group always has one radio on; combined, the X^N radio is
/// on and reads `X^N + AM`, and the graph is the X^N one.
#[test]
fn mode_group_shows_the_combined_state() {
    let mut p = IsdParams::default();
    for (am, xn, want, label) in [
        (true, false, [true, false], "X^N"),
        (false, true, [false, true], "X^N"),
        (true, true, [false, true], "X^N + AM"),
        (false, false, [true, false], "X^N"),
    ] {
        (p.am, p.xn) = (am, xn);
        let (on, l, _) = mode_radios(&p);
        assert_eq!((on, l), (want, label), "am {am} xn {xn}");
        assert_eq!(on.iter().filter(|&&b| b).count(), 1);
    }
    let mut w = win();
    (w.isd.params.am, w.isd.params.xn) = (true, true);
    assert_eq!(w.wanted_preview().unwrap().mode, ViewMode::Xn(2));
}

/// P-55: a new session trains on the upper graph's window (Blocks × 512 samples where the
/// time bar put it); moving the time bar makes the next Auto start a new session there.
#[test]
fn corrector_trains_on_the_graph_window() {
    let s = bpsk(96_000);
    let mut w = win();
    let mut h = Harness::new();
    settle(&mut h, &mut w, &s);
    let p = new_params(&w);
    assert_eq!(p.start, Some(0));
    // 30 blocks: 15 360 samples = 2304 symbols at 1200 Bd / 8 kHz.
    assert_eq!(p.training, 2304);
    isd_job(&mut w, &s, None, IsdTask::NewStep(p));
    let (a, b) = w.isd.session.as_ref().unwrap().training_range();
    assert!(a < 100 && (b as i64 - 15_360).abs() < 200, "{a}..{b}");
    assert!(!w.isd_window_moved(&new_params(&w)));
    w.set_view_start(Some(50_000));
    settle(&mut h, &mut w, &s);
    let q = new_params(&w);
    assert_eq!(q.start, Some(50_000));
    assert!(w.isd_window_moved(&q), "the next Auto starts a new session");
    assert!(w.isd_needs_reset());
    let mut acts = Vec::new();
    w.press_auto(1, &mut acts);
    let Some(PpAction::Isd(IsdTask::NewStep(q))) = acts.first().cloned() else {
        panic!("Auto must start afresh on the moved window: {acts:?}");
    };
    assert_eq!(q.start, Some(50_000));
    isd_job(&mut w, &s, None, IsdTask::NewStep(q));
    let (a, _) = w.isd.session.as_ref().unwrap().training_range();
    assert!((a as i64 - 50_000).abs() < 100, "{a}");
}

/// P-43 with Corr-ON: the corrected signal of the run segment only is demodulated; the result
/// covers the segment's record samples.
#[test]
fn corr_on_demodulates_the_segment_only() {
    let s = bpsk(96_000);
    let mut w = win();
    let mut h = Harness::new();
    settle(&mut h, &mut w, &s);
    let p = new_params(&w);
    isd_job(&mut w, &s, None, IsdTask::NewStep(p));
    w.segment = Some((40_000, 64_000));
    // One pass (a new window opens with NonStop on, P-53: two passes).
    (w.params.non_stop, w.params.passes) = (false, 1);
    let ses = w.isd.session.clone().unwrap();
    let range = sa_analysis::phaseplane::demod_range(&s, &w.demod_sel());
    let r = ses
        .demodulate_corrected_in(&w.params, range, &sa_dsp::no_progress, &mut |_| {})
        .unwrap();
    // The segment's record samples (the end within two symbols: the symbols demodulated).
    assert!(
        r.range.0 == 40_000 && r.range.1 <= 64_000 && r.range.1 + 14 >= 64_000,
        "{:?}",
        r.range
    );
    // 24 000 samples at 1200 Bd / 8 kHz: 3600 symbols.
    assert!(
        (r.stats.symbols as i64 - 3600).abs() < 20,
        "{}",
        r.stats.symbols
    );
}

/// P-42 / P-41 with Corr-ON (P-55): the corrected result of a `Run segment` part in the middle
/// of the record maps its symbols to the record. `Mark segment` sets the V markers within one
/// symbol of the record times of the symbols shown, and the run's position follows the
/// playback.
#[test]
fn corr_on_marks_and_positions_in_the_record() {
    let s = bpsk(96_000);
    let mut w = win();
    let mut h = Harness::new();
    settle(&mut h, &mut w, &s);
    let p = new_params(&w);
    isd_job(&mut w, &s, None, IsdTask::NewStep(p));
    assert!(w.corr_on().is_some());
    (w.params.non_stop, w.params.passes) = (false, 1);
    w.segment = Some((40_000, 64_000));
    let ses = w.isd.session.clone().unwrap();
    let range = sa_analysis::phaseplane::demod_range(&s, &w.demod_sel());
    let r = ses
        .demodulate_corrected_in(&w.params, range, &sa_dsp::no_progress, &mut |_| {})
        .unwrap();
    (w.demod_isd, w.demod_seg) = (w.corr_on(), w.segment);
    w.set_result(r);
    assert!(w.shows_corrected());
    // 8000 / 1200 samples per symbol.
    let sps = 8000.0 / 1200.0;
    let near = |got: usize, want: f64| (got as f64 - want).abs() <= sps;
    // Stopped at symbol 1200: symbols 0…1200 are shown.
    w.set_pos(1200.0);
    let (a, b) = w
        .shown_segment()
        .expect("Mark segment is available under Corr-ON");
    assert!(
        near(a, 40_000.0) && near(b, 40_000.0 + 1200.0 * sps),
        "{a}..{b}"
    );
    let mut acts = Vec::new();
    assert!(w.mark_segment(&mut acts));
    assert_eq!(acts, vec![PpAction::SetMarkers(a, b)]);
    // A run playing at symbol 1800: the position marker is at its record sample.
    w.playing = true;
    w.set_pos(1800.0);
    let at = w
        .play_position()
        .expect("the position is shown under Corr-ON");
    assert!(near(at, 40_000.0 + 1800.0 * sps), "{at}");
    w.set_pos(2400.0);
    let at2 = w.play_position().unwrap();
    assert!(near(at2, 40_000.0 + 2400.0 * sps), "{at2}");
    let (a, b) = w.shown_segment().unwrap();
    let tail = w.tail.min(2400) as f64;
    assert!(
        near(a, 40_000.0 + (2400.0 - tail) * sps) && near(b, at2 as f64),
        "{a}..{b}"
    );
}

/// The corrector's X^N graph (R3, video item 1): the same Hz axis and centre as the live X^N
/// graph (the Br lines equally far apart in pixels), the red line on the peak (within one
/// pixel of a 600 px graph), F and F / N in the read-out, and a click sets Carrier = F / N.
#[test]
fn corrected_graph_shares_the_live_axis() {
    let s = bpsk(96_000);
    let mut w = win();
    (w.isd.params.am, w.isd.params.xn) = (false, true);
    let mut h = Harness::new();
    settle(&mut h, &mut w, &s);
    let p = new_params(&w);
    isd_job(&mut w, &s, None, IsdTask::NewStep(p));
    assert_eq!(w.upper(), Upper::Corrector);
    let c = w.isd.view.spectrum.clone().unwrap();
    let (spec, l) = (&c.0, c.1);
    let (n, off) = w.corrector_axis().unwrap();
    assert_eq!(n, 2);
    let span = (
        off + spec.f0,
        off + spec.f0 + spec.df * spec.db.len() as f64,
    );
    let width = 600.0;
    let x = |f: f64| w.graph_x(Upper::Corrector, span, f, width);
    // The peak within ±0.25·Br of the red line.
    let br = 1200.0;
    let k = (0..spec.db.len())
        .filter(|&k| (spec.freq(k) - l[0]).abs() <= 0.25 * br)
        .max_by(|&a, &b| spec.db[a].total_cmp(&spec.db[b]))
        .unwrap();
    let (xp, xr) = (x(spec.freq(k) + off), x(l[0] + off));
    assert!(
        (xp - xr).abs() <= 1.0,
        "peak at {xp:.1} px, red line at {xr:.1} px"
    );
    // The Br lines: the same pixel spacing as on the live graph.
    let v = w.preview.clone().unwrap();
    let lspan = {
        let o = v.axis_offset();
        (
            o + v.spec.f0,
            o + v.spec.f0 + v.spec.df * v.spec.db.len() as f64,
        )
    };
    let centre = 2.0 * w.params.carrier;
    let live = w.graph_x(Upper::Live, lspan, centre + br, width)
        - w.graph_x(Upper::Live, lspan, centre, width);
    let corr = x(l[2] + off) - x(l[0] + off);
    assert!(
        (live - corr).abs() <= 1.0,
        "Br: live {live:.1} px, corrected {corr:.1} px"
    );
    // Read-out with F / N.
    assert!(graph_hover(3600.0, Some(2)).contains("F / 2 = "));
    // A click near the line: Carrier = F / N.
    w.params.carrier = 1790.0;
    assert!(w.click_corrector(spec, off, l[0] + off + 3.0, 20.0));
    assert!(
        (w.params.carrier - (l[0] + off) / 2.0).abs() < 2.0 * spec.df,
        "carrier {}",
        w.params.carrier
    );
    assert!(w.isd_needs_reset(), "the next Auto starts afresh");
}

/// Video item 2: repeated Auto continues from the current taps (step 2, 3, …), also with
/// Corr-ON and a run going, and the best MER never decreases.
#[test]
fn repeated_auto_iterates() {
    let s = bpsk(96_000);
    let mut w = win();
    let mut h = Harness::new();
    settle(&mut h, &mut w, &s);
    let mut best = f64::NEG_INFINITY;
    for k in 1..=3 {
        let mut acts = Vec::new();
        w.press_auto(1, &mut acts);
        let task = match acts.first() {
            Some(PpAction::Isd(t)) => *t,
            a => panic!("{a:?}"),
        };
        if k == 1 {
            assert!(matches!(task, IsdTask::NewStep(_)), "{task:?}");
        } else {
            assert_eq!(
                task,
                IsdTask::Step,
                "Auto {k} continues from the current taps"
            );
        }
        let ses = w.isd.session.clone();
        isd_job(&mut w, &s, ses, task);
        // Corr-ON: the run goes on (P-49); the window stays on the same graph window.
        w.computing = false;
        settle(&mut h, &mut w, &s);
        let ses = w.isd.session.as_ref().unwrap();
        assert_eq!(ses.history().len(), k);
        let line = ses.status_line().unwrap();
        assert!(line.starts_with(&format!("ISD step {k} ")), "{line}");
        let b = ses.best_mer();
        assert!(b >= best - 1e-9, "best {b} after {best}");
        best = b;
        assert!(w.corr_on().is_some() && !w.isd_needs_reset());
    }
}

/// Video item 3: with Corr-ON, Run segment runs the corrected signal of the segment, and the
/// next Auto trains on the segment (the upper graph's window moves there).
#[test]
fn auto_for_the_segment() {
    let s = bpsk(96_000);
    let mut w = win();
    let mut h = Harness::new();
    settle(&mut h, &mut w, &s);
    let p = new_params(&w);
    isd_job(&mut w, &s, None, IsdTask::NewStep(p));
    assert!(w.corr_on().is_some());
    w.doc_v = Some((50_000, 80_000));
    let mut acts = Vec::new();
    w.run_on_segment(&mut acts);
    assert_eq!(w.segment, Some((50_000, 80_000)));
    assert_eq!(w.view_start(), Some(50_000));
    assert_eq!(w.demod_sel().time, Some((50_000, 80_000)));
    settle(&mut h, &mut w, &s);
    let mut acts = Vec::new();
    w.press_auto(1, &mut acts);
    let Some(PpAction::Isd(IsdTask::NewStep(q))) = acts.first().cloned() else {
        panic!("Auto starts afresh on the segment: {acts:?}");
    };
    assert_eq!(q.start, Some(50_000));
}

/// Corr-ON result shown on the plane (P-55) with the window's run state: corr_on result set
/// up as the app does (demod of the corrected signal of the selection).
fn corr_on_result(w: &mut PhasePlaneWin, s: &sa_core::Signal, h: &mut Harness) {
    settle(h, w, s);
    let p = new_params(w);
    isd_job(w, s, None, IsdTask::NewStep(p));
    (w.params.non_stop, w.params.passes) = (false, 1);
    w.continuous = false;
    let ses = w.isd.session.clone().unwrap();
    let range = sa_analysis::phaseplane::demod_range(s, &w.demod_sel());
    let r = ses
        .demodulate_corrected_in(&w.params, range, &sa_dsp::no_progress, &mut |_| {})
        .unwrap();
    (w.demod_isd, w.demod_seg) = (w.corr_on(), w.segment);
    w.set_result(r);
    assert!(w.shows_corrected());
}

/// Video item 9: with Corr-ON the plane animates the corrected symbols of the run and the
/// Carrier / BR shown come from that run; Clear and then Start (without Life) shows the
/// whole corrected result again instead of an empty plane.
#[test]
fn corr_on_plane_animates() {
    let s = bpsk(96_000);
    let mut w = win();
    let mut h = Harness::new();
    corr_on_result(&mut w, &s, &mut h);
    w.life = true;
    w.speed = 2000.0;
    w.press_start();
    assert!(w.playing && !w.dirty, "the corrected result is current");
    let n = w.result.as_ref().unwrap().symbols.len();
    let a = w.visible(n, 0.1, 0);
    let b = w.visible(n, 0.1, 0);
    assert!(b.1 > a.1, "the plane advances: {a:?} then {b:?}");
    let r = w.result.clone().unwrap();
    let t = w.shown_tracked().unwrap();
    assert_eq!(
        t,
        r.tracked_at(b.1),
        "the numbers are the run's at the shown symbol"
    );
    assert!(
        (t.carrier_hz - 1800.0).abs() < 20.0 && (t.br - 1200.0).abs() < 5.0,
        "{t:?}"
    );
    // The run played to its end, Clear, then Start without Life: the whole result is shown
    // (the plane stayed empty).
    w.set_pos(n as f64);
    w.playing = false;
    w.finish_run();
    w.erase_from = w.pos as usize;
    assert_eq!(w.shown_range(n).0, n, "cleared");
    w.life = false;
    w.press_start();
    let (a, b) = w.shown_range(n);
    assert!(b > a + 1000, "after Clear + Start: {a}..{b}");
}

/// Video item 6: a plain Break (the tracked values taken into the fields) does not mark the
/// quality curve stale; another setting does.
#[test]
fn break_keeps_the_quality_curve_current() {
    let s = bpsk(96_000);
    let mut w = win();
    let mut acts = Vec::new();
    w.request_quality(&mut acts);
    let [PpAction::Quality(p)] = acts.as_slice() else {
        panic!("{acts:?}");
    };
    let c = sa_analysis::pp_quality::compute(&s, &w.sel, p, &sa_dsp::no_progress).unwrap();
    w.set_quality(c);
    assert!(!w.quality_stale());
    // A run's tracked values taken over by Break.
    w.track_run = true;
    w.stopped_at = Some(sa_analysis::phaseplane::TrackPoint {
        symbol: 100,
        carrier_hz: 1801.3,
        br: 1200.4,
    });
    w.finish_run();
    assert_eq!(w.params.br, 1200.4);
    assert!(
        !w.quality_stale(),
        "Break alone changes no setting of the curve"
    );
    w.params.n_ary = 4;
    assert!(w.quality_stale());
}

/// R2: under Corr-ON `Quality` asks for the curve of the corrected signal (the request
/// carries the corrector generation), its title says so, and Reset marks it stale.
#[test]
fn quality_follows_corr_on() {
    let s = bpsk(96_000);
    let mut w = win();
    let mut h = Harness::new();
    corr_on_result(&mut w, &s, &mut h);
    let mut acts = Vec::new();
    w.request_quality(&mut acts);
    assert!(w.quality_of_corrected());
    let [PpAction::Quality(p)] = acts.as_slice() else {
        panic!("{acts:?}");
    };
    let ses = w.isd.session.clone().unwrap();
    let range = sa_analysis::phaseplane::demod_range(&s, &w.sel);
    let c = ses
        .quality_corrected_in(p, range, &sa_dsp::no_progress)
        .unwrap();
    w.set_quality(c);
    assert!(!w.quality_stale());
    // Best sets the V markers to the good run of the corrected curve.
    let mut acts = Vec::new();
    assert!(w.select_best(&mut acts).is_some());
    assert!(matches!(acts.as_slice(), [PpAction::SetMarkers(_, _)]));
    // Reset: the corrector is off, the curve is of the corrected signal: stale.
    let ip = w.isd_session_params().0;
    w.reset_corrector(ip, &mut Vec::new());
    assert!(w.quality_stale());
}

/// Video item 7 / 5: Reset cancels a running demodulation of the corrected signal and a run
/// going restarts on the record from where it was; a PLL change during a run goes on from
/// the position with the new result.
#[test]
fn reset_and_pll_change_during_a_run() {
    let s = bpsk(96_000);
    let mut w = win();
    let mut h = Harness::new();
    corr_on_result(&mut w, &s, &mut h);
    w.life = true;
    w.press_start();
    w.set_pos(1500.0);
    w.computing = true;
    w.demod_isd = w.corr_on();
    let mut acts = Vec::new();
    let ip = w.isd_session_params().0;
    w.reset_corrector(ip, &mut acts);
    assert!(acts.contains(&PpAction::CancelDemod), "{acts:?}");
    assert!(!w.computing && w.dirty);
    assert!(w.playing && w.track_run);
    assert_eq!(w.resume_pos, Some(1500.0));
    // A PLL change during a run: held at the position until the new result, then on.
    let mut w = win();
    corr_on_result(&mut w, &s, &mut h);
    w.life = true;
    w.press_start();
    w.set_pos(900.0);
    w.params.pll = sa_analysis::phaseplane::PllSpeed::Fast;
    w.params_changed_during_run();
    assert!(w.restart_on_result && w.playing && w.track_run);
    w.computing = true;
    let n = w.result.as_ref().unwrap().symbols.len();
    let held = w.visible(n, 0.5, 0);
    assert_eq!(held.1, 900, "held while the new result is computed");
    let ses = w.isd.session.clone().unwrap();
    let range = sa_analysis::phaseplane::demod_range(&s, &w.demod_sel());
    let r = ses
        .demodulate_corrected_in(&w.params, range, &sa_dsp::no_progress, &mut |_| {})
        .unwrap();
    w.dirty = false;
    w.set_result(r);
    assert!(w.playing && w.track_run);
    assert_eq!(w.pos(), 900.0, "the run goes on from its position");
}

/// The corrector's X^N graph keeps its peak in view after the carrier moved far from the
/// corrector's (a tracked runaway taken over: centred on the corrector's axis then), and a
/// click on noise sets no carrier (the P-38 / P-39 line test).
#[test]
fn corrected_graph_peak_in_view_and_click_on_noise() {
    let s = bpsk(96_000);
    let mut w = win();
    (w.isd.params.am, w.isd.params.xn) = (false, true);
    let mut h = Harness::new();
    settle(&mut h, &mut w, &s);
    let p = new_params(&w);
    isd_job(&mut w, &s, None, IsdTask::NewStep(p));
    let c = w.isd.view.spectrum.clone().unwrap();
    let (spec, l) = (&c.0, c.1);
    let (_, off) = w.corrector_axis().unwrap();
    let span = (
        off + spec.f0,
        off + spec.f0 + spec.df * spec.db.len() as f64,
    );
    let width = 600.0;
    for carrier in [1800.0, 1810.0, 1800.0 + 1500.0, 1800.0 - 1700.0] {
        w.params.carrier = carrier;
        let x = w.graph_x(Upper::Corrector, span, l[0] + off, width);
        assert!(
            (0.0..=width).contains(&x),
            "carrier {carrier}: the peak at {x:.0} px"
        );
    }
    // Near the corrector's carrier the view stays centred on N·Carrier, as the live graph.
    w.params.carrier = 1810.0;
    let x = w.graph_x(Upper::Corrector, span, 2.0 * 1810.0, width);
    assert!((x - width / 2.0).abs() < 1.0, "{x}");
    // A flat spectrum (noise only): no line, no carrier.
    let mut flat = spec.clone();
    flat.db.iter_mut().for_each(|v| *v = -50.0);
    w.params.carrier = 1790.0;
    assert!(!w.click_corrector(&flat, off, l[0] + off, 20.0));
    assert_eq!(w.params.carrier, 1790.0);
    // On the line it sets the carrier.
    assert!(w.click_corrector(spec, off, l[0] + off + 3.0, 20.0));
}
