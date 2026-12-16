//! P-35 stage 2, P-57…P-60: the equalizer's Training in the PhasePlane window — the
//! Training row, `From selection…` (learning the probe from the result inside the V
//! markers), the read-out, the output window and sessions.

use super::eq_ui::eq_output_line;
use super::*;
use crate::ui_kit::harness::Harness;
use sa_analysis::phaseplane::probe::{S4285_FRAME, s4285_known};
use sa_analysis::phaseplane::{EqParams, EqTraining};

const SR: f64 = 8000.0;

/// A STANAG-4285-like 8-PSK (`frames` frames, 2400 Bd at 1800 Hz) through
/// `[1, 0.5∠1.2, 0.3∠−2.5]` at 20 dB.
fn s4285(frames: usize) -> sa_core::Signal {
    let mut x = 77u64;
    let mut rnd = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    let known = s4285_known();
    let mut pts = Vec::new();
    for _ in 0..frames {
        let mut f: Vec<u32> = (0..S4285_FRAME).map(|_| (rnd() % 8) as u32).collect();
        for &(k, v) in &known {
            f[k] = u32::from(v);
        }
        pts.extend(f.iter().map(|&i| sa_gen::Constellation::Psk8.point(i)));
    }
    let p = sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Psk8,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: 1800.0,
        baud: 2400.0,
        len: (pts.len() as f64 * SR / 2400.0) as usize,
        amp: 0.3,
        complex: false,
        seed: 3,
    };
    let n = sa_gen::shaped_symbol_count(&p);
    let y = sa_gen::shaped_with(
        &p,
        &sa_gen::ShapedExtra {
            symbols: Some((0..n).map(|k| pts[k % pts.len()]).collect()),
            channel: vec![
                (0.0, (1.0, 0.0)),
                (1.0, (0.5 * 1.2f64.cos(), 0.5 * 1.2f64.sin())),
                (2.0, (0.3 * (-2.5f64).cos(), 0.3 * (-2.5f64).sin())),
            ],
            ..sa_gen::ShapedExtra::default()
        },
    );
    sa_core::Signal::new(sa_gen::add_awgn(&y, 20.0, 7), SR, "t")
}

fn win() -> PhasePlaneWin {
    let mut sh = Shared::default();
    sh.set_br(2400.0);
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
    w.params.n_ary = 8;
    w.params.rrc = Some(0.35);
    w.params.eq.enabled = true;
    w.sample_rate = SR;
    w.life = false;
    w
}

fn frame(h: &mut Harness, w: &mut PhasePlaneWin, s: &sa_core::Signal) -> Vec<PpAction> {
    let mut acts = Vec::new();
    h.frame(Vec::new(), &mut |ui| {
        acts.extend(w.ui(ui, &SignalParams::default(), &[]));
    });
    for a in &acts {
        match a {
            PpAction::Demod => {
                let r = phaseplane::demodulate(s, &w.demod_sel(), &w.params, &sa_dsp::no_progress)
                    .unwrap();
                w.set_result(r);
            }
            PpAction::Preview(_) => w.preview_failed(None),
            PpAction::Spectrum => w.sp_computing = false,
            _ => {}
        }
    }
    acts
}

/// P-57 / P-60: Training STANAG 4285 re-demodulates; the read-out and the output window
/// show the hits; None goes back to the blind result.
#[test]
fn s4285_training_in_the_window() {
    let s = s4285(24);
    let mut w = win();
    let mut h = Harness::new();
    let _ = frame(&mut h, &mut w, &s);
    let blind = w.result.clone().unwrap();
    assert!(blind.eq.as_ref().unwrap().probe.is_none());
    assert!(
        eq_output_line(&blind)
            .unwrap()
            .starts_with("Equalizer 11 taps")
    );
    w.params.eq.training = EqTraining::S4285;
    w.dirty = true;
    let acts = frame(&mut h, &mut w, &s);
    assert!(acts.contains(&PpAction::Demod));
    let r = w.result.clone().unwrap();
    let pr = r.eq.as_ref().unwrap().probe.clone().unwrap();
    assert!(pr.hits >= 21, "{pr:?}");
    let line = eq_output_line(&r).unwrap();
    assert!(line.contains("; Probe STANAG 4285: "), "{line}");
    // The read-out is drawn without panicking.
    let _ = frame(&mut h, &mut w, &s);
    w.params.eq.training = EqTraining::None;
    w.dirty = true;
    let _ = frame(&mut h, &mut w, &s);
    assert_eq!(w.result.as_ref().unwrap().symbols, blind.symbols);
}

/// P-59: `From selection…` takes the decided symbols of the result inside the V markers
/// (here the 80-symbol sync of a late frame) as the probe, the window demodulates again
/// with it and finds it in every frame; without markers or a result it says why.
#[test]
fn learn_from_the_selection() {
    let s = s4285(24);
    let mut w = win();
    let mut h = Harness::new();
    w.learn_probe();
    assert!(
        w.eq_note
            .as_ref()
            .is_some_and(|(t, ok)| !ok && t.contains("Demodulate first")),
        "{:?}",
        w.eq_note
    );
    let _ = frame(&mut h, &mut w, &s);
    w.learn_probe();
    assert!(
        w.eq_note
            .as_ref()
            .is_some_and(|(t, _)| t.contains("V markers")),
        "{:?}",
        w.eq_note
    );
    // The sync of frame 20 in the stored symbols: where the decided sync repeats.
    let r = w.result.clone().unwrap();
    let sync: Vec<u8> = s4285_known()[..80].iter().map(|&(_, v)| v).collect();
    let idx: Vec<u8> = r.symbols.iter().map(|s| s.index).collect();
    let k0 = (20 * S4285_FRAME - 8..20 * S4285_FRAME + 8)
        .max_by_key(|&k| {
            (0..8u8)
                .map(|t| (0..80).filter(|&i| idx[k + i] == (sync[i] + t) % 8).count())
                .max()
                .unwrap()
        })
        .unwrap();
    w.doc_v = Some((r.sample_of(k0, SR), r.sample_of(k0 + 80, SR)));
    w.learn_probe();
    let (note, ok) = w.eq_note.clone().unwrap();
    assert!(ok && note.starts_with("Learned 8"), "{note}");
    let EqTraining::Probe(p) = w.params.eq.training else {
        panic!("{:?}", w.params.eq.training)
    };
    assert!((78..=81).contains(&p.known()), "{p:?}");
    // Chosen in the combo box the change is seen by the frame; here it is marked by hand.
    w.dirty = true;
    let acts = frame(&mut h, &mut w, &s);
    assert!(acts.contains(&PpAction::Demod));
    let pr = w
        .result
        .as_ref()
        .unwrap()
        .eq
        .as_ref()
        .unwrap()
        .probe
        .clone()
        .unwrap();
    assert_eq!(pr.name, "learned");
    assert!(pr.hits >= 21 && pr.trained == pr.hits, "{pr:?}");
    // Sessions keep the learned symbols.
    let st = w.session_state();
    let back: PpState = serde_json::from_str(&serde_json::to_string(&st).unwrap()).unwrap();
    let mut w2 = win();
    w2.restore_session(&back);
    assert_eq!(w2.params.eq.training, EqTraining::Probe(p));
}

/// Sessions: S4285 kept; a session before P-57 (no `training`) loads blind; a damaged
/// training (too few symbols) drops the equalizer setting to its defaults (P-46's lenient
/// rule), not the window's other settings.
#[test]
fn sessions_keep_the_training() {
    let mut w = win();
    w.params.eq = EqParams {
        enabled: true,
        taps: 21,
        training: EqTraining::S4285,
        ..EqParams::default()
    };
    w.params.carrier = 1234.5;
    let st = w.session_state();
    let mut j = serde_json::to_value(&st).unwrap();
    assert_eq!(j["params"]["eq"]["training"], "s4285");
    let back: PpState = serde_json::from_value(j.clone()).unwrap();
    assert_eq!(back.params.eq, w.params.eq);
    j["params"]["eq"]
        .as_object_mut()
        .unwrap()
        .remove("training");
    let old: PpState = serde_json::from_value(j.clone()).unwrap();
    assert_eq!(old.params.eq.training, EqTraining::None);
    assert_eq!(old.params.eq.taps, 21);
    j["params"]["eq"]["training"] = serde_json::json!({"probe": {"symbols": [[1.0, 0.0]]}});
    let bad: PpState = serde_json::from_value(j).unwrap();
    assert_eq!(bad.params.eq, EqParams::default());
    assert_eq!(bad.params.carrier, 1234.5);
}

// ---- Tester (P-57…P-60): app / CLI parity and two documents ----

/// What `sa demod psk FILE --fc 1800 --br 2400 --n-ary 8 --pll fast --eq [--probe …]`
/// demodulates with (the CLI's parameters, `sa-cli` `p57t_probe_cli` checks the CLI
/// against them; `--pll fast`: the window's default PLL, the CLI's is medium).
fn cli_params(training: EqTraining) -> phaseplane::DemodParams {
    phaseplane::DemodParams {
        pll: phaseplane::PllSpeed::Fast,
        carrier: 1800.0,
        br: 2400.0,
        n_ary: 8,
        kind: phaseplane::ConstellationKind::Psk,
        trajectory_symbols: 0,
        eq: EqParams {
            enabled: true,
            training,
            ..EqParams::default()
        },
        ..phaseplane::DemodParams::default()
    }
}

/// The stored symbol where the decided S4285 sync of frame `f` starts.
fn sync_at(r: &phaseplane::DemodResult, f: usize) -> usize {
    let sync: Vec<u8> = s4285_known()[..80].iter().map(|&(_, v)| v).collect();
    let idx: Vec<u8> = r.symbols.iter().map(|s| s.index).collect();
    (f * S4285_FRAME - 8..f * S4285_FRAME + 8)
        .max_by_key(|&k| {
            (0..8u8)
                .map(|t| (0..80).filter(|&i| idx[k + i] == (sync[i] + t) % 8).count())
                .max()
                .unwrap()
        })
        .unwrap()
}

/// App / CLI parity: switching Training None → STANAG 4285 → Learned (From selection…) →
/// STANAG 4285 → None re-demodulates each time, and every result is the CLI's for the same
/// training (same symbols, taps and probe figures); the last None is the first blind run.
#[test]
fn training_switches_match_the_cli() {
    let s = s4285(24);
    let mut w = win();
    let mut h = Harness::new();
    let check = |w: &PhasePlaneWin, what: &str| {
        let r = w.result.as_ref().unwrap();
        let c = phaseplane::demodulate(
            &s,
            &w.demod_sel(),
            &cli_params(w.params.eq.training),
            &sa_dsp::no_progress,
        )
        .unwrap();
        assert_eq!(r.symbols, c.symbols, "{what}: symbols");
        let (er, ec) = (r.eq.as_ref().unwrap(), c.eq.as_ref().unwrap());
        assert_eq!(er.taps, ec.taps, "{what}: taps");
        assert_eq!(er.probe, ec.probe, "{what}: probe");
        assert_eq!(er.lms_from, ec.lms_from, "{what}");
    };
    let _ = frame(&mut h, &mut w, &s);
    check(&w, "None");
    let blind = w.result.clone().unwrap();
    for (t, what) in [
        (EqTraining::S4285, "S4285"),
        (EqTraining::None, "None again"),
    ] {
        w.params.eq.training = t;
        w.dirty = true;
        let acts = frame(&mut h, &mut w, &s);
        assert!(acts.contains(&PpAction::Demod), "{what}");
        check(&w, what);
    }
    assert_eq!(w.result.as_ref().unwrap().symbols, blind.symbols);
    // Learned from the sync of frame 20 of the blind result.
    let k0 = sync_at(&blind, 20);
    w.doc_v = Some((blind.sample_of(k0, SR), blind.sample_of(k0 + 80, SR)));
    w.learn_probe();
    assert!(matches!(w.params.eq.training, EqTraining::Probe(_)));
    w.dirty = true;
    let acts = frame(&mut h, &mut w, &s);
    assert!(acts.contains(&PpAction::Demod));
    check(&w, "Learned");
    let learned = w.result.clone().unwrap();
    assert!(learned.eq.as_ref().unwrap().probe.as_ref().unwrap().hits >= 21);
    w.params.eq.training = EqTraining::S4285;
    w.dirty = true;
    let _ = frame(&mut h, &mut w, &s);
    check(&w, "S4285 after Learned");
}

/// Two documents (two PhasePlane windows) with different learned probes: each window's
/// session keeps its own symbols, a session with both restores each to its own probe, and
/// the restored windows demodulate as before.
#[test]
fn two_documents_keep_their_own_learned_probes() {
    let s = s4285(24);
    let mut h = Harness::new();
    let mut wins = Vec::new();
    for (f, len) in [(20usize, 80usize), (18, 40)] {
        let mut w = win();
        let _ = frame(&mut h, &mut w, &s);
        let r = w.result.clone().unwrap();
        let k0 = sync_at(&r, f);
        w.doc_v = Some((r.sample_of(k0, SR), r.sample_of(k0 + len, SR)));
        w.learn_probe();
        w.dirty = true;
        let _ = frame(&mut h, &mut w, &s);
        wins.push(w);
    }
    let probes: Vec<_> = wins
        .iter()
        .map(|w| match w.params.eq.training {
            EqTraining::Probe(p) => p,
            t => panic!("{t:?}"),
        })
        .collect();
    assert_ne!(probes[0], probes[1]);
    assert_eq!(probes[1].known(), 40, "{:?}", probes[1]);
    let states: Vec<PpState> = wins.iter().map(|w| w.session_state()).collect();
    let text = serde_json::to_string(&states).unwrap();
    let back: Vec<PpState> = serde_json::from_str(&text).unwrap();
    for (i, st) in back.iter().enumerate() {
        let mut w = win();
        w.restore_session(st);
        assert_eq!(
            w.params.eq.training,
            EqTraining::Probe(probes[i]),
            "doc {i}"
        );
        assert_eq!(*probes[i].symbols(), {
            let EqTraining::Probe(p) = w.params.eq.training else {
                unreachable!()
            };
            (*p.symbols()).clone()
        });
        w.dirty = true;
        let _ = frame(&mut h, &mut w, &s);
        let (a, b) = (w.result.as_ref().unwrap(), wins[i].result.as_ref().unwrap());
        assert_eq!(a.symbols, b.symbols, "doc {i}");
        assert_eq!(
            a.eq.as_ref().unwrap().probe,
            b.eq.as_ref().unwrap().probe,
            "doc {i}"
        );
    }
}
