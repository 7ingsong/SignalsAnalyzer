//! P-35 stage 1, P-46…P-48: the adaptive equalizer in the PhasePlane window — the
//! `Equalizer` / `Taps` / `μ` controls, the read-out and tap plot during a run, the other
//! run controls (P-40…P-45) with it on, and sessions.

use super::eq_ui::step_odd;
use super::*;
use crate::ui_kit::harness::Harness;
use eframe::egui::PointerButton;
use sa_analysis::phaseplane::{EqMode, EqParams};
use sa_analysis::pp_quality;

const SR: f64 = 8000.0;

/// QPSK 1000 Bd at 1800 Hz, 8 kHz, 25 dB, through `h = [1, 0.4·e^{jπ/3}, 0.2]`.
fn multipath(len: usize) -> sa_core::Signal {
    let a = std::f64::consts::FRAC_PI_3;
    let x = sa_gen::shaped_with(
        &sa_gen::ShapedParams {
            constellation: sa_gen::Constellation::Qpsk,
            pulse: sa_gen::Pulse::rrc(0.35),
            sample_rate: SR,
            carrier: 1800.0,
            baud: 1000.0,
            len,
            amp: 0.3,
            complex: false,
            seed: 41,
        },
        &sa_gen::ShapedExtra {
            channel: vec![
                (0.0, (1.0, 0.0)),
                (1.0, (0.4 * a.cos(), 0.4 * a.sin())),
                (2.0, (0.2, 0.0)),
            ],
            ..sa_gen::ShapedExtra::default()
        },
    );
    sa_core::Signal::new(sa_gen::add_awgn(&x, 25.0, 42), SR, "t")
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
    w.params.n_ary = 4;
    w.sample_rate = SR;
    w
}

/// The jobs a frame asked for, run as the app would.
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

fn frame(h: &mut Harness, w: &mut PhasePlaneWin, s: &sa_core::Signal) -> Vec<PpAction> {
    frame_with(h, w, s, Vec::new())
}

/// A click at `pos` (move, press, release), running the jobs of every frame.
fn click(h: &mut Harness, w: &mut PhasePlaneWin, s: &sa_core::Signal, pos: Pos2) -> Vec<PpAction> {
    let mut acts = frame_with(h, w, s, vec![eframe::egui::Event::PointerMoved(pos)]);
    for pressed in [true, false] {
        acts.extend(frame_with(
            h,
            w,
            s,
            vec![eframe::egui::Event::PointerButton {
                pos,
                button: PointerButton::Primary,
                pressed,
                modifiers: eframe::egui::Modifiers::NONE,
            }],
        ));
    }
    acts
}

#[test]
fn taps_step_over_even_values() {
    assert_eq!(step_odd(11, 12), 13);
    assert_eq!(step_odd(11, 10), 9);
    assert_eq!(step_odd(11, 15), 15);
    assert_eq!(step_odd(3, 2), 3);
    assert_eq!(step_odd(63, 64), 63);
    assert_eq!(step_odd(3, 0), 3);
}

/// P-46: the `Equalizer` box is drawn, a click turns it on and the window demodulates again
/// with it; the result shows the gain, the read-out and the tap plot follow; a second click
/// turns it off. The quality curve's settings ignore it.
#[test]
fn equalizer_box_re_demodulates_with_the_equalizer() {
    let s = multipath(48_000);
    let mut w = win();
    w.life = false;
    let mut h = Harness::new();
    let _ = frame(&mut h, &mut w, &s);
    let r0 = w.result.clone().unwrap();
    assert!(
        r0.eq.is_none() && !r0.stats.carrier_locked,
        "{:?}",
        r0.stats
    );
    assert!(w.eq_rect.is_positive(), "the box is drawn");
    let q0 = w.quality_params();
    let at = w.eq_rect.center();
    let acts = click(&mut h, &mut w, &s, at);
    assert!(w.params.eq.enabled);
    assert!(acts.contains(&PpAction::Demod), "{acts:?}");
    let r = w.result.clone().unwrap();
    let e = r.eq.as_ref().expect("an equalized result");
    assert!(r.stats.carrier_locked, "{:?}", r.stats);
    assert!(e.gain_db() > 10.0, "{}", e.gain_db());
    assert_eq!(e.mode, EqMode::Lms);
    // Stopped: the plot shows the final taps.
    assert_eq!(w.eq_shown().unwrap().taps, e.taps);
    // The quality curve does not use it.
    assert_eq!(w.quality_params(), q0);
    // A new tap count re-demodulates (set as the field would; edits outside a frame are
    // marked by hand).
    w.params.eq.taps = 21;
    w.dirty = true;
    let acts = frame(&mut h, &mut w, &s);
    assert!(acts.contains(&PpAction::Demod));
    assert_eq!(
        w.result.as_ref().unwrap().eq.as_ref().unwrap().taps.len(),
        21
    );
    // Off again.
    let _ = frame(&mut h, &mut w, &s);
    let at = w.eq_rect.center();
    let _ = click(&mut h, &mut w, &s, at);
    assert!(!w.params.eq.enabled);
    assert!(w.result.as_ref().unwrap().eq.is_none());
    assert!(w.eq_shown().is_none());
}

/// P-47 with P-40 / P-41: during a `Start` run the read-out shows the snapshot at the
/// playback position (CMA at the start, the taps move); Pause holds it; Resume goes on; at
/// the end of the run the final taps are shown.
#[test]
fn tap_plot_follows_the_run() {
    let s = multipath(80_000);
    let mut w = win();
    w.params.eq.enabled = true;
    let mut h = Harness::new();
    let _ = frame(&mut h, &mut w, &s);
    let r = w.result.clone().unwrap();
    let n = r.symbols.len();
    let e = r.eq.clone().unwrap();
    w.speed = 2000.0;
    w.press_start();
    let _ = frame(&mut h, &mut w, &s);
    assert!(w.playing);
    let s0 = w.eq_shown().unwrap().clone();
    assert!(s0.symbol < 1000, "{}", s0.symbol);
    assert_eq!(s0.mode, EqMode::Cma);
    // Further on: a later snapshot.
    w.pos = 6000.0;
    let _ = frame(&mut h, &mut w, &s);
    let s1 = w.eq_shown().unwrap().clone();
    assert!(
        s1.symbol > s0.symbol && s1.symbol <= w.pos as usize,
        "{}",
        s1.symbol
    );
    assert_ne!(s1.taps, s0.taps);
    // Pause: nothing moves.
    assert!(w.press_pause());
    for _ in 0..5 {
        let acts = frame(&mut h, &mut w, &s);
        assert!(!acts.contains(&PpAction::Demod));
    }
    assert_eq!(w.eq_shown().unwrap(), &s1);
    // Resume, then the end of the run: the final taps.
    w.press_pause();
    w.pos = n as f64 - 1.0;
    for _ in 0..5 {
        let _ = frame(&mut h, &mut w, &s);
    }
    assert!(!w.playing);
    assert_eq!(w.eq_shown().unwrap().taps, e.taps);
}

/// P-42 / P-43 with the equalizer: Mark segment maps the shown symbols to the same record
/// samples as without it (the equalizer's delay is compensated), and Run segment
/// demodulates the markers with it.
#[test]
fn segments_work_with_the_equalizer() {
    let s = multipath(80_000);
    let mut marks = Vec::new();
    for eq in [false, true] {
        let mut w = win();
        w.params.eq.enabled = eq;
        let mut h = Harness::new();
        let _ = frame(&mut h, &mut w, &s);
        w.press_start();
        w.paused = true;
        w.tail = 1000;
        w.pos = 4000.0;
        let mut acts = Vec::new();
        assert!(w.mark_segment(&mut acts));
        marks.push(acts);
        // Run segment.
        w.press_break(&mut Vec::new());
        let _ = frame(&mut h, &mut w, &s);
        w.doc_v = Some((16_000, 64_000));
        w.run_on_segment(&mut Vec::new());
        let _ = frame(&mut h, &mut w, &s);
        let r = w.result.as_ref().unwrap();
        assert_eq!(r.range, (16_000, 64_000));
        assert_eq!(r.eq.is_some(), eq);
        assert!(w.result_is_current());
    }
    assert_eq!(marks[0], marks[1]);
}

/// Sessions keep the equalizer's settings; sessions before P-46 load with it off.
#[test]
fn sessions_keep_the_equalizer() {
    let mut w = win();
    w.params.eq = EqParams {
        enabled: true,
        taps: 21,
        mu: 0.05,
        ..EqParams::default()
    };
    let st = w.session_state();
    let json = serde_json::to_string(&st).unwrap();
    let back: PpState = serde_json::from_str(&json).unwrap();
    let mut w2 = win();
    w2.restore_session(&back);
    assert_eq!(w2.params.eq, w.params.eq);
    // An older session: no `eq` in the demodulator parameters.
    let mut j = serde_json::to_value(&st).unwrap();
    j["params"].as_object_mut().unwrap().remove("eq");
    let old: PpState = serde_json::from_value(j).unwrap();
    assert_eq!(old.params.eq, EqParams::default());
    let mut w3 = win();
    w3.restore_session(&old);
    assert!(!w3.params.eq.enabled);
}

/// A damaged session (even taps, μ = 0 or out of range) is sanitized on restore.
#[test]
fn damaged_session_eq_is_sanitized() {
    let mut w = win();
    for (taps, mu, want_taps, want_mu) in [
        (
            12,
            0.0,
            13,
            sa_analysis::phaseplane::equalizer::EQ_MU_DEFAULT,
        ),
        (
            2,
            f64::NAN,
            3,
            sa_analysis::phaseplane::equalizer::EQ_MU_DEFAULT,
        ),
        (100, 5.0, 63, 1.0),
    ] {
        w.params.eq = EqParams {
            enabled: true,
            taps,
            mu,
            ..EqParams::default()
        };
        let st = w.session_state();
        let mut w2 = win();
        w2.restore_session(&st);
        assert_eq!(w2.params.eq.taps, want_taps);
        assert_eq!(w2.params.eq.mu, want_mu);
        assert!(w2.params.eq.check().is_ok());
    }
}
