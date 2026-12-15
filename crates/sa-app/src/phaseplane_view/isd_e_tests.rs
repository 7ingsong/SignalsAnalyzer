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
    assert_eq!(r.range, (40_000, 64_000));
    // 24 000 samples at 1200 Bd / 8 kHz: 3600 symbols.
    assert!(
        (r.stats.symbols as i64 - 3600).abs() < 20,
        "{}",
        r.stats.symbols
    );
}
