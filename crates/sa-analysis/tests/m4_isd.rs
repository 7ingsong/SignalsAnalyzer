//! M4 ISD corrector (P-30…P-35): blind equalization of PSK-8 and QAM-16 through a known
//! multipath channel `[1, 0.4·e^{j0.7}, −0.2]` (symbol-spaced) with 25 dB noise; the EVM must
//! improve by at least 10 dB (§13.2, §13.3 workflows).

use sa_analysis::isd::{IsdParams, IsdSession, OUTPUT_SPS};
use sa_analysis::phaseplane::{self, ConstellationKind, DemodParams};
use sa_analysis::{OpKind, Operation};
use sa_core::{ParamSource, Selection, Signal, SignalParams};
use sa_dsp::no_progress;
use sa_gen::{Constellation, Pulse, ShapedExtra, ShapedParams};

const SR: f64 = 8000.0;
const BR: f64 = 1200.0;

fn multipath(c: Constellation, fc: f64, seed: u64) -> Signal {
    let p = ShapedParams {
        constellation: c,
        pulse: Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: fc,
        baud: BR,
        len: 120_000,
        amp: 0.3,
        complex: false,
        seed,
    };
    let extra = ShapedExtra {
        channel: vec![
            (0.0, (1.0, 0.0)),
            (1.0, (0.4 * 0.7f64.cos(), 0.4 * 0.7f64.sin())),
            (2.0, (-0.2, 0.0)),
        ],
        ..ShapedExtra::default()
    };
    Signal::new(
        sa_gen::add_awgn(&sa_gen::shaped_with(&p, &extra), 25.0, seed + 1),
        SR,
        "mp",
    )
}

fn mer_before(s: &Signal, fc: f64, kind: ConstellationKind, n: u32) -> f64 {
    let dp = DemodParams {
        carrier: fc,
        br: BR,
        n_ary: n,
        kind,
        ..DemodParams::default()
    };
    phaseplane::demodulate(s, &Selection::default(), &dp, &no_progress)
        .unwrap()
        .stats
        .mer_db
}

/// MER of the corrected document, demodulated as ISD output (re-timed: clock recovery and RRC
/// off).
fn mer_after(y: sa_core::Samples, sr: f64, df: f64, kind: ConstellationKind, n: u32) -> f64 {
    // P-33: 8 × the symbol rate the clock loop measured (the generated BR within 0.1 ‰); the
    // document's own Br is its rate / 8.
    assert!((sr / (OUTPUT_SPS * BR) - 1.0).abs() < 1e-4, "rate {sr}");
    let s = Signal::new(y, sr, "eq");
    let dp = DemodParams {
        carrier: df,
        br: sr / OUTPUT_SPS,
        n_ary: n,
        kind,
        rrc: None,
        clock_recovery: false,
        ..DemodParams::default()
    };
    phaseplane::demodulate(&s, &Selection::default(), &dp, &no_progress)
        .unwrap()
        .stats
        .mer_db
}

/// §13.2: QAM-16, degree 4 then degree 12 (X^N mode), improved algorithm.
#[test]
fn qam16_multipath_degree_4_then_12() {
    let s = multipath(Constellation::Qam16, 1800.0, 3);
    let k = ConstellationKind::Qam16;
    let before = mer_before(&s, 1800.0, k, 16);
    let ip = IsdParams {
        carrier: 1800.0,
        br: BR,
        am: false,
        xn: true,
        degree: 4,
        kind: k,
        n_ary: 16,
        ..IsdParams::default()
    };
    let mut ses = IsdSession::new(&s, &Selection::default(), &ip, &no_progress).unwrap();
    ses.auto(30, &no_progress).unwrap();
    ses.set_mode(false, true, 12, true);
    ses.auto(30, &no_progress).unwrap();
    let h = ses.history();
    assert!(h.len() >= 2 && h.last().unwrap().mer_db > h[0].mer_db - 0.5);
    let (y, sr, df) = ses.output(&no_progress).unwrap();
    assert!(df.abs() < 0.5, "{df}");
    let after = mer_after(y, sr, df, k, 16);
    println!("QAM-16: {before:.1} → {after:.1} dB");
    assert!(after >= before + 10.0, "{before} → {after}");
    // Constellation displays.
    assert_eq!(ses.before().len(), ses.constellation(20_000).len());
}

/// QAM-16 and PSK-8 in AM mode (constant modulus) with the improved algorithm.
#[test]
fn am_mode_corrects_psk8_and_qam16() {
    for (c, k, n) in [
        (Constellation::Psk8, ConstellationKind::Psk, 8),
        (Constellation::Qam16, ConstellationKind::Qam16, 16),
    ] {
        let s = multipath(c, 1800.0, 5);
        let before = mer_before(&s, 1800.0, k, n);
        let ip = IsdParams {
            carrier: 1800.0,
            br: BR,
            kind: k,
            n_ary: n,
            ..IsdParams::default()
        };
        let mut ses = IsdSession::new(&s, &Selection::default(), &ip, &no_progress).unwrap();
        ses.auto(40, &no_progress).unwrap();
        let (y, sr, df) = ses.output(&no_progress).unwrap();
        let after = mer_after(y, sr, df, k, n);
        println!("{c:?} AM: {before:.1} → {after:.1} dB");
        assert!(after >= before + 10.0, "{c:?}: {before} → {after}");
    }
}

/// §13.3: PSK-8 with a carrier known only roughly (+15 Hz): AM mode first, then X^8.
#[test]
fn psk8_unknown_carrier_am_then_x8() {
    let s = multipath(Constellation::Psk8, 1815.0, 7);
    let before = mer_before(&s, 1815.0, ConstellationKind::Psk, 8);
    let ip = IsdParams {
        carrier: 1800.0,
        br: BR,
        n_ary: 8,
        improved: false,
        ..IsdParams::default()
    };
    let mut ses = IsdSession::new(&s, &Selection::default(), &ip, &no_progress).unwrap();
    ses.auto(20, &no_progress).unwrap();
    ses.set_mode(false, true, 8, true);
    ses.auto(30, &no_progress).unwrap();
    let (y, sr, df) = ses.output(&no_progress).unwrap();
    assert!((df - 15.0).abs() < 0.5, "residual carrier {df}");
    let after = mer_after(y, sr, df, ConstellationKind::Psk, 8);
    println!("PSK-8 unknown carrier: {before:.1} → {after:.1} dB");
    assert!(after >= before + 10.0, "{before} → {after}");
    // Reset goes back to the spike.
    ses.reset();
    assert!(ses.history().is_empty());
    let l = ses.taps().len();
    assert_eq!(ses.taps()[l / 2], sa_dsp::fir::C64::new(1.0, 0.0));
}

#[test]
fn isd_correct_operation_creates_a_document() {
    let s = multipath(Constellation::Psk8, 1800.0, 9);
    let mut parent = SignalParams::default();
    parent.set_baud_rate(Some(BR), ParamSource::Adp);
    parent.set_carrier(Some(1800.0), ParamSource::Measured);
    parent.n_ary = Some(8);
    let op = Operation::parse(
        "isd-correct",
        &[("mode".into(), "am".into()), ("taps".into(), "21".into())],
    )
    .unwrap();
    assert_eq!(op.kind, OpKind::IsdCorrect);
    let d = op
        .apply(&s, &Selection::default(), &parent, &no_progress)
        .unwrap();
    let sr = d.signal.info.sample_rate;
    assert!((sr / (OUTPUT_SPS * BR) - 1.0).abs() < 1e-4, "rate {sr}");
    assert!(d.signal.samples.as_complex().is_some());
    assert_eq!(d.params.baud_rate.unwrap().value, sr / OUTPUT_SPS);
    assert!(d.params.carrier.unwrap().value.abs() < 0.5);
    // Br and the residual carrier are intrinsic to the output (never replaced by the
    // session's Br / Sc).
    assert_eq!(d.params.baud_rate.unwrap().source, ParamSource::Derived);
    assert_eq!(d.params.carrier.unwrap().source, ParamSource::Derived);
    assert_eq!(d.record.name, "isd_correct");
    assert!(
        d.record.params["mer_after_db"].as_f64().unwrap() > 20.0,
        "{}",
        d.record.params
    );
    assert!(d.label.starts_with("ISD corrector AM"), "{}", d.label);
    // P-55: an operation run now tracks with the default step (as `sa demod --isd` and
    // SaveAs), `track=MU` sets another; one stored before the tracking (no `track`) replays
    // with the trained taps unchanged.
    assert_eq!(op.params.track, Some(sa_analysis::isd::TRACK_MU));
    assert_eq!(
        d.record.params["isd"]["track"].as_f64(),
        Some(sa_analysis::isd::TRACK_MU)
    );
    let op2 = Operation::parse(
        "isd-correct",
        &[
            ("mode".into(), "am".into()),
            ("taps".into(), "21".into()),
            ("track".into(), "0.1".into()),
        ],
    )
    .unwrap();
    assert_eq!(op2.params.track, Some(0.1));
    let mut old = op;
    old.params.track = None;
    let stored: sa_analysis::Operation =
        serde_json::from_value(serde_json::to_value(old).unwrap()).unwrap();
    assert_eq!(stored.params.track, None);
    let d2 = stored
        .apply(&s, &Selection::default(), &parent, &no_progress)
        .unwrap();
    assert_eq!(d2.record.params["isd"]["track"].as_f64(), Some(0.0));
    // The training span as the app's document records it (isd.start, isd.training):
    // `start_sample=N training=M` reproduce it; `start=SEC` in seconds.
    let op3 = Operation::parse(
        "isd-correct",
        &[
            ("mode".into(), "am".into()),
            ("start_sample".into(), "12000".into()),
            ("training".into(), "2304".into()),
        ],
    )
    .unwrap();
    let d3 = op3
        .apply(&s, &Selection::default(), &parent, &no_progress)
        .unwrap();
    assert_eq!(d3.record.params["isd"]["start"].as_u64(), Some(12_000));
    assert_eq!(d3.record.params["isd"]["training"].as_u64(), Some(2304));
    let op4 = Operation::parse("isd-correct", &[("start".into(), "1.5".into())]).unwrap();
    assert_eq!(
        op4.params.isd_start,
        Some(sa_analysis::ops::IsdStart::Seconds(1.5))
    );
    for bad in [("start", "-1"), ("start_sample", "1.5"), ("training", "10")] {
        assert!(Operation::parse("isd-correct", &[(bad.0.into(), bad.1.into())]).is_err());
    }
    assert!(Operation::parse("isd-correct", &[("track".into(), "0.9".into())]).is_err());
    // Without Br the operation explains what is missing.
    let e = op
        .apply(
            &s,
            &Selection::default(),
            &SignalParams::default(),
            &no_progress,
        )
        .unwrap_err();
    assert!(e.to_string().contains("Br"), "{e}");
}

/// `sa op isd-correct` records the same n-Ary as the app's ISD output
/// ([`IsdParams::output_n_ary`]): the PSK n-Ary it ran with; QAM keeps the parent's (the
/// family is the `isd.kind` hint), and every derived document copies it.
#[test]
fn isd_correct_operation_records_the_n_ary() {
    let s = multipath(Constellation::Psk8, 1800.0, 21);
    let mut parent = SignalParams::default();
    parent.set_baud_rate(Some(BR), ParamSource::Adp);
    parent.set_carrier(Some(1800.0), ParamSource::Measured);
    parent.n_ary = Some(2);
    for (args, want) in [
        (vec![("n_ary", "8")], Some(8)),
        (vec![], Some(2)),
        (vec![("constellation", "qam16")], Some(2)),
        (vec![("constellation", "pi4dqpsk")], Some(4)),
    ] {
        let mut kv: Vec<(String, String)> = vec![("steps".into(), "1".into())];
        kv.extend(args.iter().map(|(k, v)| (k.to_string(), v.to_string())));
        let op = Operation::parse("isd-correct", &kv).unwrap();
        let d = op
            .apply(&s, &Selection::default(), &parent, &no_progress)
            .unwrap();
        assert_eq!(d.params.n_ary, want, "{args:?}");
        let c = Operation::new(OpKind::Copy)
            .apply(
                &d.signal,
                &Selection::default().with_time(0, d.signal.samples.len() / 2),
                &d.params,
                &no_progress,
            )
            .unwrap();
        assert_eq!(c.params.n_ary, want, "Copy of {args:?}");
    }
}
