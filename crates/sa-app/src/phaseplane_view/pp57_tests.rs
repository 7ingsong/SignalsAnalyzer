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
