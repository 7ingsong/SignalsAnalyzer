//! Tester, P-46 / P-47 (P-35 stage 1) in the drawn PhasePlane window: the equalizer toggled
//! during a `Start` run together with Speed and Pause / Resume (the run goes on from its
//! position, no re-demodulation loop, the read-out and tap plot follow the position), the
//! quality curve unaffected by the equalizer, `Taps` / `μ` edits, Run segment / Mark
//! segment, and sessions with damaged equalizer values (in range of their type and not).
//! The record is a QPSK I/Q record through a min-phase channel applied as an FIR here.

use super::*;
use crate::ui_kit::harness::Harness;
use sa_analysis::phaseplane::{EqMode, EqParams, equalizer::EQ_MU_DEFAULT};
use sa_analysis::pp_quality;
use sa_core::{Complex32, Samples};

const SR: f64 = 8000.0;
const FC: f64 = 1500.0;

/// QPSK RRC 0.35, 1000 Bd at 1500 Hz, I/Q, through `[1, 0.55∠−2.0, 0.25∠0.8]` (symbol-spaced
/// FIR on the samples), 25 dB.
fn multipath(len: usize) -> sa_core::Signal {
    let x = sa_gen::shaped(&sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Qpsk,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: FC,
        baud: 1000.0,
        len,
        amp: 0.3,
        complex: true,
        seed: 71,
    });
    let Samples::Complex(v) = &x else {
        unreachable!()
    };
    let ch = [
        (0usize, Complex32::from_polar(1.0, 0.0)),
        (8, Complex32::from_polar(0.55, -2.0)),
        (16, Complex32::from_polar(0.25, 0.8)),
    ];
    let mut y = vec![Complex32::new(0.0, 0.0); v.len()];
    for (k, g) in ch {
        for n in k..v.len() {
            y[n] += g * v[n - k];
        }
    }
    sa_core::Signal::new(
        sa_gen::add_awgn(&Samples::Complex(y.into()), 25.0, 72),
        SR,
        "t",
    )
}

fn win() -> PhasePlaneWin {
    let mut sh = Shared::default();
    sh.set_br(1000.0);
    sh.set_sc(FC);
    let mut w = PhasePlaneWin::new(
        3,
        DocId(1),
        "t".into(),
        Selection::default(),
        &SignalParams::default(),
        &sh,
        0.0,
    );
    w.single_run_defaults();
    w.params.n_ary = 4;
    w.params.carrier = FC;
    w.params.br = 1000.0;
    w.sample_rate = SR;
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

fn frame_with(
    h: &mut Harness,
    w: &mut PhasePlaneWin,
    s: &sa_core::Signal,
    events: Vec<eframe::egui::Event>,
) -> Vec<PpAction> {
    let mut acts = Vec::new();
    h.frame(events, &mut |ui| {
        acts.extend(w.ui(ui, &SignalParams::default(), &[]));
    });
    run_jobs(w, s, &acts);
    acts
}

/// Click the `Equalizer` box (move, press, release), running the jobs of every frame.
fn click_eq_box(h: &mut Harness, w: &mut PhasePlaneWin, s: &sa_core::Signal) -> Vec<PpAction> {
    assert!(w.eq_rect.is_positive(), "the box is drawn");
    let pos = w.eq_rect.center();
    let mut acts = frame_with(h, w, s, vec![eframe::egui::Event::PointerMoved(pos)]);
    for pressed in [true, false] {
        acts.extend(frame_with(
            h,
            w,
            s,
            vec![eframe::egui::Event::PointerButton {
                pos,
                button: eframe::egui::PointerButton::Primary,
                pressed,
                modifiers: eframe::egui::Modifiers::NONE,
            }],
        ));
    }
    acts
}

fn demods(acts: &[PpAction]) -> usize {
    acts.iter().filter(|a| matches!(a, PpAction::Demod)).count()
}

/// Toggle the equalizer on in the middle of a `Start` run (Speed 2000 sym/s), then pause,
/// toggle it off and on again while paused, change the speed, resume: every toggle
/// re-demodulates once (no loop), the run keeps its position and goes on, the shown tap
/// snapshot is the one at the position (≤ it, within one snapshot interval), and at the end
/// of the run the final taps are shown.
#[test]
fn toggle_during_a_run_with_speed_and_pause() {
    let s = multipath(96_000); // 12 000 symbols
    let mut w = win();
    let mut h = Harness::new();
    let _ = frame(&mut h, &mut w, &s);
    assert!(w.result.as_ref().unwrap().eq.is_none());
    w.speed = 2000.0;
    w.press_start();
    for _ in 0..40 {
        let _ = frame(&mut h, &mut w, &s);
    }
    assert!(w.playing && w.pos > 500.0, "{}", w.pos);
    let pos0 = w.pos;
    // On during the run (a click on the box).
    let acts = click_eq_box(&mut h, &mut w, &s);
    assert!(w.params.eq.enabled);
    assert_eq!(demods(&acts), 1, "{acts:?}");
    let r = w.result.clone().unwrap();
    assert!(r.eq.is_some());
    assert!(w.playing, "the run goes on");
    assert!(
        w.pos >= pos0 && w.pos < pos0 + 500.0,
        "kept its position: {pos0} → {}",
        w.pos
    );
    // A few frames: no further demodulation (the tracked fields do not make it stale).
    let mut n_demods = 0;
    for _ in 0..20 {
        n_demods += demods(&frame(&mut h, &mut w, &s));
    }
    assert_eq!(n_demods, 0);
    assert!(w.result_is_current());
    let snap = w.eq_shown().unwrap().clone();
    assert!(
        snap.symbol <= w.pos as usize && snap.symbol + 64 > w.pos as usize,
        "{} at {}",
        snap.symbol,
        w.pos
    );
    // Pause: toggling off and on again while paused keeps the pause and the position.
    assert!(w.press_pause());
    let pos_p = w.pos;
    let acts = click_eq_box(&mut h, &mut w, &s);
    assert!(!w.params.eq.enabled);
    assert_eq!(demods(&acts), 1);
    assert!(w.paused && w.playing);
    assert_eq!(w.pos, pos_p);
    assert!(w.eq_shown().is_none());
    let _ = click_eq_box(&mut h, &mut w, &s);
    assert!(w.params.eq.enabled);
    assert!(w.paused);
    assert_eq!(w.pos, pos_p);
    let paused_snap = w.eq_shown().unwrap().clone();
    for _ in 0..5 {
        let acts = frame(&mut h, &mut w, &s);
        assert_eq!(demods(&acts), 0);
    }
    assert_eq!(w.eq_shown().unwrap(), &paused_snap);
    // A faster speed, resume: the position and the shown snapshot move on.
    w.speed = 20_000.0;
    assert!(w.press_pause());
    let _ = frame(&mut h, &mut w, &s);
    for _ in 0..3 {
        let _ = frame(&mut h, &mut w, &s);
    }
    assert!(w.pos > pos_p, "resumed");
    let later = w.eq_shown().unwrap().clone();
    assert!(later.symbol > paused_snap.symbol);
    // To the end: the final taps, mode LMS.
    let n = w.result.as_ref().unwrap().symbols.len();
    w.pos = n as f64 - 1.0;
    for _ in 0..5 {
        let _ = frame(&mut h, &mut w, &s);
    }
    assert!(!w.playing);
    let e = w.result.as_ref().unwrap().eq.clone().unwrap();
    assert_eq!(w.eq_shown().unwrap().taps, e.taps);
    assert_eq!(e.mode, EqMode::Lms);
    assert!(w.result.as_ref().unwrap().stats.carrier_locked);
}

/// The tap plot follows the playback position: across a run, every shown snapshot is the last
/// one at or before the position, they never go back while the position goes forward, and the
/// mode goes CMA → LMS.
#[test]
fn tap_plot_follows_the_position() {
    let s = multipath(64_000);
    let mut w = win();
    w.params.eq.enabled = true;
    let mut h = Harness::new();
    let _ = frame(&mut h, &mut w, &s);
    w.speed = 4000.0;
    w.press_start();
    let mut last = 0usize;
    let mut modes = Vec::new();
    while w.playing {
        let _ = frame(&mut h, &mut w, &s);
        let Some(sn) = w.eq_shown() else {
            continue;
        };
        let r = w.result.as_ref().unwrap();
        let e = r.eq.as_ref().unwrap();
        let p = (w.pos as usize).min(r.symbols.len());
        assert!(sn.symbol <= p || sn.symbol == e.snapshots[0].symbol);
        assert!(sn.symbol >= last, "went back: {} after {last}", sn.symbol);
        if w.playing {
            assert_eq!(sn, e.at(p).unwrap());
        }
        last = sn.symbol;
        if modes.last() != Some(&sn.mode) {
            modes.push(sn.mode);
        }
    }
    assert_eq!(modes.first(), Some(&EqMode::Cma));
    assert_eq!(modes.last(), Some(&EqMode::Lms));
}

/// P-44 / P-47: the quality curve never uses the equalizer — toggling it or editing Taps / μ
/// neither makes the shown curve stale nor asks for a new one, and the curve computed with
/// the equalizer settings on equals the one with them off.
#[test]
fn quality_is_unaffected() {
    let s = multipath(64_000);
    let mut w = win();
    let mut h = Harness::new();
    let _ = frame(&mut h, &mut w, &s);
    let mut acts = Vec::new();
    w.request_quality(&mut acts);
    run_jobs(&mut w, &s, &acts);
    let q_off = w.quality.clone().unwrap();
    assert!(!w.quality_stale());
    for (en, taps, mu) in [(true, 11, 0.02), (true, 31, 0.2), (false, 63, 1.0)] {
        w.params.eq = EqParams {
            enabled: en,
            taps,
            mu,
            ..EqParams::default()
        };
        w.dirty = true;
        let acts = frame(&mut h, &mut w, &s);
        assert_eq!(demods(&acts), 1, "re-demodulated");
        assert!(!w.quality_stale(), "{en} {taps} {mu}");
        assert!(
            !acts.iter().any(|a| matches!(a, PpAction::Quality(_))),
            "{acts:?}"
        );
    }
    // Computed with the equalizer settings: the same curve.
    w.params.eq = EqParams {
        enabled: true,
        taps: 21,
        mu: 0.1,
        ..EqParams::default()
    };
    let q_on = pp_quality::compute(&s, &w.sel, &w.quality_params(), &sa_dsp::no_progress).unwrap();
    assert_eq!(q_on.blocks, q_off.blocks);
}

/// Mark segment with the equalizer on maps the shown symbols to the same record samples as
/// without it (the delay is compensated), at several positions; Run segment then
/// demodulates exactly the markers with the equalizer, and Whole returns.
#[test]
fn mark_and_run_segment_with_the_equalizer() {
    let s = multipath(96_000);
    let mut marks: Vec<Vec<PpAction>> = Vec::new();
    for eq in [false, true] {
        let mut w = win();
        w.params.eq.enabled = eq;
        let mut h = Harness::new();
        let _ = frame(&mut h, &mut w, &s);
        w.press_start();
        w.paused = true;
        w.tail = 500;
        let mut acts = Vec::new();
        for pos in [600.0, 3000.0, 11_000.0] {
            w.pos = pos;
            assert!(w.mark_segment(&mut acts));
        }
        marks.push(acts);
        w.press_break(&mut Vec::new());
        let _ = frame(&mut h, &mut w, &s);
        // Run segment on 3…9 s.
        w.doc_v = Some((24_000, 72_000));
        w.run_on_segment(&mut Vec::new());
        let _ = frame(&mut h, &mut w, &s);
        let r = w.result.clone().unwrap();
        assert_eq!(r.range, (24_000, 72_000));
        assert_eq!(r.eq.is_some(), eq);
        if eq {
            let e = r.eq.as_ref().unwrap();
            assert_eq!(e.mode, EqMode::Lms);
            assert!(r.stats.carrier_locked);
            assert_eq!(e.snapshots.last().unwrap().symbol, r.symbols.len());
        }
        // Whole.
        w.clear_segment();
        let _ = frame(&mut h, &mut w, &s);
        assert_eq!(w.result.as_ref().unwrap().range, (0, 96_000));
        assert_eq!(w.result.as_ref().unwrap().eq.is_some(), eq);
    }
    assert_eq!(marks[0], marks[1]);
}

/// Taps / μ edits re-demodulate with the new values; an unavailable mode (n-Ary 1) gives a
/// result without the equalizer and without the read-out, with the warning in the result.
#[test]
fn taps_mu_edits_and_unavailable_mode() {
    let s = multipath(48_000);
    let mut w = win();
    w.params.eq.enabled = true;
    let mut h = Harness::new();
    let _ = frame(&mut h, &mut w, &s);
    for (taps, mu) in [(3, 0.02), (63, 0.02), (11, 1.0), (11, 1e-4)] {
        // Set as the fields would (edits outside a frame are marked by hand).
        w.params.eq.taps = taps;
        w.params.eq.mu = mu;
        w.dirty = true;
        let acts = frame(&mut h, &mut w, &s);
        assert_eq!(demods(&acts), 1, "{taps} {mu}");
        let e = w.result.as_ref().unwrap().eq.clone().unwrap();
        assert_eq!((e.taps.len(), e.params.mu), (taps as usize, mu));
        assert!(w.eq_shown().is_some());
    }
    w.params.n_ary = 1;
    w.dirty = true;
    let _ = frame(&mut h, &mut w, &s);
    let r = w.result.clone().unwrap();
    assert!(r.eq.is_none());
    assert!(r.warnings.iter().any(|x| x.starts_with("Equalizer off")));
    assert!(w.eq_shown().is_none());
    // The box keeps its state; back to n-Ary 4 the equalizer runs again.
    assert!(w.params.eq.enabled);
    w.params.n_ary = 4;
    w.dirty = true;
    let _ = frame(&mut h, &mut w, &s);
    assert!(w.result.as_ref().unwrap().eq.is_some());
}

/// Sessions: damaged values in range of their JSON type are sanitized on restore (odd taps
/// 3…63, μ in (0, 1]); missing fields take the defaults. A setting with a value of the wrong
/// type falls back to the equalizer defaults (off) on its own; the rest of the window state is
/// kept. A μ that is NaN in memory is written as `null` and is handled the same way.
#[test]
fn session_with_damaged_equalizer_values() {
    let mut w = win();
    w.params.eq = EqParams {
        enabled: true,
        taps: 21,
        mu: 0.05,
        ..EqParams::default()
    };
    w.params.carrier = 1234.5;
    let st = w.session_state();
    let base = serde_json::to_value(&st).unwrap();
    let restored = |eq: serde_json::Value| -> Option<EqParams> {
        let mut v = base.clone();
        v["params"]["eq"] = eq;
        let st: PpState = serde_json::from_value(v).ok()?;
        let mut w2 = win();
        w2.restore_session(&st);
        assert_eq!(w2.params.carrier, 1234.5);
        Some(w2.params.eq)
    };
    use serde_json::json;
    for (eq, want) in [
        (json!({"enabled": true, "taps": 0, "mu": 0.05}), (3, 0.05)),
        (json!({"enabled": true, "taps": 1, "mu": 0.05}), (3, 0.05)),
        (json!({"enabled": true, "taps": 2, "mu": 0.05}), (3, 0.05)),
        (json!({"enabled": true, "taps": 22, "mu": 0.05}), (23, 0.05)),
        (json!({"enabled": true, "taps": 64, "mu": 0.05}), (63, 0.05)),
        (
            json!({"enabled": true, "taps": 4294967295u64, "mu": 0.05}),
            (63, 0.05),
        ),
        (
            json!({"enabled": true, "taps": 11, "mu": 0.0}),
            (11, EQ_MU_DEFAULT),
        ),
        (
            json!({"enabled": true, "taps": 11, "mu": -1.0}),
            (11, EQ_MU_DEFAULT),
        ),
        (json!({"enabled": true, "taps": 11, "mu": 1e308}), (11, 1.0)),
        (
            json!({"enabled": true, "taps": 11, "mu": 5e-324}),
            (11, 5e-324),
        ),
        (json!({"enabled": true}), (11, EQ_MU_DEFAULT)),
        (json!({}), (11, EQ_MU_DEFAULT)),
    ] {
        let p = restored(eq.clone()).unwrap_or_else(|| panic!("{eq} not read"));
        assert_eq!((p.taps, p.mu), want, "{eq}");
        p.check().unwrap_or_else(|m| panic!("{eq}: {m}"));
    }
    // Wrong types: the state is read, the equalizer setting alone falls back to its defaults.
    for eq in [
        json!(null),
        json!("on"),
        json!({"enabled": true, "taps": -1, "mu": 0.05}),
        json!({"enabled": true, "taps": 11.5, "mu": 0.05}),
        json!({"enabled": true, "taps": 11, "mu": "fast"}),
        json!({"enabled": true, "taps": 11, "mu": null}),
        json!({"enabled": "yes", "taps": 11, "mu": 0.05}),
    ] {
        let p = restored(eq.clone()).unwrap_or_else(|| panic!("{eq} not read"));
        assert_eq!(p, EqParams::default(), "{eq}");
    }
    // NaN μ in memory → `null` in the JSON → read back with the equalizer defaults.
    w.params.eq.mu = f64::NAN;
    let v = serde_json::to_value(w.session_state()).unwrap();
    assert!(v["params"]["eq"]["mu"].is_null());
    let st: PpState = serde_json::from_value(v).unwrap();
    assert_eq!(st.params.eq, EqParams::default());
}
