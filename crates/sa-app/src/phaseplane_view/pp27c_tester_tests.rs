//! Tester, P-12 (GitHub #27 follow-up, the AFC's comb member from the cyclic spectrum),
//! app-level workflow: a QPSK record (1200 Bd, RRC 0.35, real 8 kHz, carrier 1800 Hz) opened
//! in the PhasePlane with a carrier entered 0.19…0.21·Br off — near the edge of the AFC's
//! ±0.225·Br search, where the prior centred on the entered carrier alone picks the sideline
//! Br/4 away. With the AFC on (default) `Start` lands on 1800 Hz: the AFC offset is the true
//! one, the tracked carrier and the Carrier field after the run are within Medium's 3 Hz;
//! also on a Run segment that starts mid-record (the wide block's range offset).

use super::*;
use crate::ui_kit::harness::Harness;

const SR: f64 = 8000.0;
const BR: f64 = 1200.0;
const FC: f64 = 1800.0;

fn record(secs: f64, seed: u64) -> sa_core::Signal {
    let len = (secs * SR) as usize;
    let x = sa_gen::shaped(&sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Qpsk,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: FC,
        baud: BR,
        len,
        amp: 0.3,
        complex: false,
        seed,
    });
    // Es/N0 15 dB (a real record: the noise fills half the band of `add_awgn`'s).
    let x = sa_gen::add_awgn(&x, 15.0 - 10.0 * (SR / BR / 2.0).log10(), seed ^ 0x5eed);
    sa_core::Signal::new(x, SR, "pp27c")
}

fn win(fc: f64) -> PhasePlaneWin {
    let mut sh = Shared::default();
    sh.set_br(BR);
    sh.set_sc(fc);
    let mut w = PhasePlaneWin::new(
        27,
        DocId(1),
        "pp27c".into(),
        Selection::default(),
        &SignalParams::default(),
        &sh,
        0.0,
    );
    w.single_run_defaults();
    w.params.n_ary = 4;
    w.params.kind = ConstellationKind::Psk;
    w.params.carrier = fc;
    w.params.br = BR;
    w.params.pll = PllSpeed::Medium;
    w.sample_rate = SR;
    w.life = true;
    w.speed = 2000.0;
    w
}

fn frame(h: &mut Harness, w: &mut PhasePlaneWin, s: &sa_core::Signal) {
    let mut acts = Vec::new();
    h.frame(Vec::new(), &mut |ui| {
        acts.extend(w.ui(ui, &SignalParams::default(), &[]));
    });
    if acts.contains(&PpAction::Demod) {
        w.demod_seg = w.segment;
        let r = phaseplane::demodulate(s, &w.demod_sel(), &w.params, &sa_dsp::no_progress).unwrap();
        w.set_result(r);
    }
}

/// Largest distance of the shown result's tracked carrier from `FC` after 2400 symbols.
fn dev_after_2400(w: &PhasePlaneWin) -> f64 {
    assert!(w.result_is_current(), "the shown result is stale");
    w.result
        .as_ref()
        .unwrap()
        .track
        .iter()
        .filter(|t| t.symbol >= 2400)
        .map(|t| (t.carrier_hz - FC).abs())
        .fold(0.0, f64::max)
}

/// Play the shown run to its end.
fn finish(h: &mut Harness, w: &mut PhasePlaneWin, s: &sa_core::Signal) {
    let n = w.result.as_ref().unwrap().symbols.len() as f64;
    w.set_pos(n);
    for _ in 0..3 {
        frame(h, w, s);
    }
    assert!(!w.playing && !w.track_run, "the run did not end");
}

#[test]
fn afc_with_a_wrong_entered_carrier_lands_on_the_carrier() {
    let mut fails = Vec::new();
    for (i, entered) in [FC + 256.5, FC - 243.0, FC + 231.0].into_iter().enumerate() {
        let s = record(5.0, 40 + i as u64);
        let mut w = win(entered);
        assert!(w.params.afc, "the AFC is on by default");
        let mut h = Harness::new();
        frame(&mut h, &mut w, &s);
        // Start from the entered carrier.
        w.press_start();
        frame(&mut h, &mut w, &s);
        assert!(w.playing, "Start did not play");
        let r = w.result.as_ref().unwrap();
        assert_eq!(r.params.carrier, entered);
        let afc = r.stats.afc_offset_hz;
        let dev = dev_after_2400(&w);
        finish(&mut h, &mut w, &s);
        let field = w.params.carrier;
        println!(
            "entered {entered}: AFC {afc:?}, dev after 2400 {dev:.2}, Carrier field {field:.2}"
        );
        if !afc.is_some_and(|a| (a - (FC - entered)).abs() <= 0.005 * BR + 1.0) {
            fails.push(format!("entered {entered}: AFC {afc:?}"));
        }
        if dev > 3.0 || (field - FC).abs() > 3.0 {
            fails.push(format!(
                "entered {entered}: dev {dev:.2}, Carrier field {field:.2}"
            ));
        }
        // Run segment on 1.5…5 s from the same wrong carrier (the range starts mid-record).
        w.params.carrier = entered;
        let seg = ((1.5 * SR) as usize, s.samples.len());
        w.doc_v = Some(seg);
        let mut acts = Vec::new();
        w.run_on_segment(&mut acts);
        frame(&mut h, &mut w, &s);
        let r = w.result.as_ref().unwrap();
        assert_eq!(r.range, seg);
        let afc = r.stats.afc_offset_hz;
        let dev = dev_after_2400(&w);
        println!("entered {entered}, Run segment: AFC {afc:?}, dev after 2400 {dev:.2}");
        if !afc.is_some_and(|a| (a - (FC - entered)).abs() <= 0.005 * BR + 1.0) || dev > 3.0 {
            fails.push(format!(
                "entered {entered}, Run segment: AFC {afc:?}, dev {dev:.2}"
            ));
        }
        w.clear_segment();
    }
    assert!(fails.is_empty(), "{fails:#?}");
}
