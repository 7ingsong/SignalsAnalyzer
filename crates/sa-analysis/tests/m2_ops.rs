//! M2 tester: the operation registry (`sa_analysis::ops`) — G-2 source never modified, G-3
//! new document with OpRecord (op + params + effective selection), G-4 required selection,
//! G-5 parameter (carrier, Br, n-Ary) propagation, plus exact semantics of T-13/T-18/T-21 and
//! consistency of every op with the underlying `sa-dsp` call.

use std::ops::ControlFlow;

use sa_analysis::ops::derive;
use sa_analysis::{OpError, OpKind, Operation};
use sa_core::{
    Complex32, DocGraph, OpRecord, Param, ParamSource, Samples, Selection, Signal, SignalKind,
    SignalParams,
};
use sa_dsp::no_progress;
use sa_dsp::resample::{IQ_TO_REAL_CUTOFF, ResampleParams};
use sa_dsp::spectral::{self, BandSpec};
use serde_json::json;

const SR: f64 = 8000.0;

fn real_sig() -> Signal {
    let mut s = Signal::new(
        sa_gen::add_awgn(
            &sa_gen::multitone(SR, 40_000, &[(1800.0, 0.3, 0.0), (3000.0, 0.2, 0.0)]),
            30.0,
            1,
        ),
        SR,
        "r.wav",
    );
    s.info.source_path = Some("/data/r.wav".into());
    s
}

fn iq_sig() -> Signal {
    Signal::new(
        sa_gen::add_awgn(&sa_gen::complex_tone(SR, 40_000, -1200.0, 0.4), 30.0, 2),
        SR,
        "iq.wav",
    )
}

fn params(carrier: f64) -> SignalParams {
    SignalParams {
        baud_rate: Some(Param::new(600.0, ParamSource::Measured)),
        carrier: Some(Param::new(carrier, ParamSource::Measured)),
        n_ary: Some(4),
        ..Default::default()
    }
}

/// A runnable instance of every op (all required parameters set).
fn op(kind: OpKind) -> Operation {
    let mut o = Operation::new(kind);
    match kind {
        OpKind::Resample => o.params.sr = Some(7014.32),
        OpKind::Shift => o.params.hz = Some(-123.456),
        _ => {}
    }
    o
}

fn full_sel(kind: SignalKind) -> Selection {
    let s = Selection::default().with_time(10_000, 20_000);
    match kind {
        SignalKind::Real => s.with_freq(1500.0, 2100.0),
        SignalKind::Complex => s.with_freq(-1500.0, -900.0),
    }
}

#[test]
fn g2_g3_every_op_keeps_source_and_records_params() {
    for sig in [real_sig(), iq_sig()] {
        let before = sig.clone();
        let sel = full_sel(sig.info.kind);
        let carrier = if sig.info.kind == SignalKind::Real {
            1800.0
        } else {
            -1200.0
        };
        for kind in OpKind::ALL {
            let o = op(kind);
            if kind.needs().complex && sig.info.kind != SignalKind::Complex {
                assert!(o.check(&sig, &sel).is_err());
                continue;
            }
            let d = o
                .apply(&sig, &sel, &params(carrier), &no_progress)
                .unwrap_or_else(|e| panic!("{kind:?}: {e}"));
            assert_eq!(sig, before, "{kind:?} modified the source");
            assert_eq!(d.record.name, kind.name());
            let p = &d.record.params;
            assert!(p.is_object(), "{kind:?}: {p}");
            let needs = kind.needs();
            if needs.freq {
                let (lo, hi) = sel.freq.unwrap();
                assert_eq!(p["band"], json!([lo, hi]), "{kind:?}: {p}");
            }
            if needs.time {
                assert_eq!(p["time"], json!([10_000, 20_000]), "{kind:?}: {p}");
            }
            match kind {
                OpKind::Resample => {
                    assert_eq!(p["sr"], json!(7014.32));
                    assert_eq!(p["sr_out"], json!(7014.32));
                    assert_eq!(p["sr_in"], json!(SR));
                }
                OpKind::Shift => assert_eq!(p["hz"], json!(-123.456)),
                OpKind::Invert => assert!(p.get("band").is_some()),
                _ => {}
            }
            // Br and n-Ary always survive (G-5); the output is a new signal with its own SR.
            assert_eq!(d.params.baud_rate, params(carrier).baud_rate, "{kind:?}");
            assert_eq!(d.params.n_ary, Some(4));
            assert_eq!(d.signal.info.len, d.signal.samples.len());
            assert_eq!(d.signal.info.source_path, sig.info.source_path);
            assert!(!d.label.is_empty());
            println!(
                "{:?} on {:?}: label '{}', record {}",
                kind, sig.info.kind, d.label, p
            );
        }
    }
}

#[test]
fn g3_derive_inserts_children_with_titles() {
    let mut g = DocGraph::new();
    let s = real_sig();
    let root = g.insert(
        None,
        OpRecord::new("open_wav", json!({})),
        s.clone(),
        params(1800.0),
        "r.wav",
    );
    g.get_mut(root).unwrap().selection = full_sel(SignalKind::Real);
    let mut kids = Vec::new();
    for kind in OpKind::ALL {
        if kind == OpKind::IqToReal {
            let e = derive(&mut g, root, &op(kind), &no_progress).unwrap_err();
            assert!(matches!(e, OpError::Invalid(_)));
            continue;
        }
        let id = derive(&mut g, root, &op(kind), &no_progress).unwrap();
        let node = g.get(id).unwrap();
        assert_eq!(node.parent, Some(root));
        assert!(node.title.starts_with("r.wav ▸ "), "{}", node.title);
        kids.push(id);
        assert_eq!(g.get(root).unwrap().signal, s);
    }
    assert_eq!(g.children(root), kids);
    // A chain (§13 style): filter → shift down → resample → derived from derived.
    g.get_mut(root).unwrap().selection = Selection::default().with_freq(1500.0, 2100.0);
    let a = derive(&mut g, root, &op(OpKind::Filter), &no_progress).unwrap();
    g.get_mut(a).unwrap().selection = Selection::default().with_freq(1500.0, 2100.0);
    let b = derive(&mut g, a, &op(OpKind::ShiftDown), &no_progress).unwrap();
    let mut rs = Operation::new(OpKind::Resample);
    rs.params.sr = Some(2000.0);
    let c = derive(&mut g, b, &rs, &no_progress).unwrap();
    let n = g.get(c).unwrap();
    assert_eq!(
        n.title,
        "r.wav ▸ Filter 1500–2100 Hz ▸ Shift band down 1500–2100 Hz ▸ Resample 2000 Hz"
    );
    // carrier 1800 → 1800 − 1500 + 30 = 330 → unchanged by resampling (330 < 1000).
    assert_eq!(n.params.carrier.unwrap().value, 330.0);
    assert_eq!(n.signal.info.sample_rate, 2000.0);
    // The 1800 Hz tone is now at 330 Hz in the 2 kHz signal.
    let mid: Samples = n.signal.samples.as_real().unwrap()[2000..8000]
        .to_vec()
        .into();
    let t = sa_dsp::measure::tone(&mid, 2000.0, 300.0, 360.0).unwrap();
    assert!((t.freq - 330.0).abs() < 0.01, "{}", t.freq); // 30 dB AWGN, 6000 samples
    // Missing parent.
    assert!(derive(&mut g, sa_core::DocId(9999), &rs, &no_progress).is_err());
}

#[test]
fn g4_required_selection_is_checked() {
    let s = real_sig();
    let c = iq_sig();
    let none = Selection::default();
    let only_t = Selection::default().with_time(100, 2000);
    let only_f = Selection::default().with_freq(1500.0, 2100.0);
    for kind in OpKind::ALL {
        let o = op(kind);
        let n = kind.needs();
        let sig = if n.complex { &c } else { &s };
        let sel_f = if n.complex {
            Selection::default().with_freq(-1500.0, -900.0)
        } else {
            only_f
        };
        let r_none = o.check(sig, &none);
        assert_eq!(
            r_none.is_ok(),
            !n.time && !n.freq,
            "{kind:?} none: {r_none:?}"
        );
        if n.time {
            assert!(
                o.check(sig, &sel_f).unwrap_err().contains("V markers"),
                "{kind:?}"
            );
        }
        if n.freq {
            assert!(
                o.check(sig, &only_t).unwrap_err().contains("H markers"),
                "{kind:?}"
            );
        }
        // apply() enforces the same check.
        if r_none.is_err() {
            let e = o
                .apply(sig, &none, &SignalParams::default(), &no_progress)
                .unwrap_err();
            assert!(matches!(e, OpError::Invalid(_)));
        }
    }
    // Empty / out-of-range selections.
    let len = s.info.len;
    let empty_t = Selection::default()
        .with_time(len, len + 50)
        .with_freq(1500.0, 2100.0);
    assert!(op(OpKind::Copy).check(&s, &empty_t).is_err());
    assert!(op(OpKind::RemoveRect).check(&s, &empty_t).is_err());
    let zero_w = Selection::default().with_freq(1800.0, 1800.0);
    assert!(op(OpKind::Filter).check(&s, &zero_w).is_err());
    // H band outside the signal range: real above Nyquist → error; partly outside → clamped.
    let above = Selection::default().with_freq(5000.0, 6000.0);
    assert!(op(OpKind::Filter).check(&s, &above).is_err());
    let neg = Selection::default().with_freq(-2100.0, -1500.0);
    assert!(
        op(OpKind::Filter).check(&s, &neg).is_err(),
        "real signal, negative band"
    );
    let part = Selection::default().with_freq(3000.0, 6000.0);
    let d = op(OpKind::Filter)
        .apply(&s, &part, &SignalParams::default(), &no_progress)
        .unwrap();
    assert_eq!(d.record.params["band"], json!([3000.0, 4000.0]));
    let part = Selection::default().with_freq(-6000.0, -3000.0);
    let d = op(OpKind::Filter)
        .apply(&c, &part, &SignalParams::default(), &no_progress)
        .unwrap();
    assert_eq!(d.record.params["band"], json!([-4000.0, -3000.0]));
    // Bad parameters.
    let mut r = Operation::new(OpKind::Resample);
    for bad in [0.0, -8000.0, f64::NAN, f64::INFINITY] {
        r.params.sr = Some(bad);
        assert!(r.check(&s, &none).is_err(), "sr {bad}");
    }
    let mut sh = Operation::new(OpKind::Shift);
    sh.params.hz = Some(f64::NAN);
    assert!(sh.check(&s, &none).is_err());
    // Signal without a valid sample rate.
    let mut bad = s.clone();
    bad.info.sample_rate = 0.0;
    assert!(op(OpKind::Limiter).check(&bad, &none).is_err());
}

#[test]
fn g5_carrier_mapping_per_op() {
    let s = real_sig();
    let c = iq_sig();
    let sel = Selection::default()
        .with_freq(1500.0, 2100.0)
        .with_time(100, 30_000);
    let carrier_after = |o: &Operation, sig: &Signal, sel: &Selection, fc: f64| {
        o.apply(sig, sel, &params(fc), &no_progress)
            .unwrap()
            .params
            .carrier
            .map(|p| {
                assert_eq!(p.source, ParamSource::Measured);
                p.value
            })
    };
    let close = |a: Option<f64>, b: f64| a.is_some_and(|a| (a - b).abs() < 1e-9);
    // Filter: inside kept, outside dropped; Remove band: the reverse.
    assert_eq!(
        carrier_after(&op(OpKind::Filter), &s, &sel, 1800.0),
        Some(1800.0)
    );
    assert_eq!(carrier_after(&op(OpKind::Filter), &s, &sel, 3000.0), None);
    assert_eq!(
        carrier_after(&op(OpKind::RemoveBand), &s, &sel, 1800.0),
        None
    );
    assert_eq!(
        carrier_after(&op(OpKind::RemoveBand), &s, &sel, 3000.0),
        Some(3000.0)
    );
    // Remove rectangle: only part of the time → carrier kept.
    assert_eq!(
        carrier_after(&op(OpKind::RemoveRect), &s, &sel, 1800.0),
        Some(1800.0)
    );
    // Shift down: default guard = 5 % of 600 = 30 Hz.
    assert!(close(
        carrier_after(&op(OpKind::ShiftDown), &s, &sel, 1800.0),
        330.0
    ));
    assert!(close(
        carrier_after(&op(OpKind::ShiftDownInverted), &s, &sel, 1800.0),
        2100.0 + 30.0 - 1800.0
    ));
    assert!(close(
        carrier_after(&op(OpKind::ShiftDownInverted), &s, &sel, 1650.0),
        480.0
    ));
    assert_eq!(
        carrier_after(&op(OpKind::ShiftDown), &s, &sel, 3000.0),
        None
    );
    let mut g = op(OpKind::ShiftDownInverted);
    g.params.guard_hz = Some(100.0);
    assert!(close(carrier_after(&g, &s, &sel, 1650.0), 550.0));
    // Invert: in band mirrored, outside kept; whole: sr/2 − f (real), −f (complex).
    assert!(close(
        carrier_after(&op(OpKind::Invert), &s, &sel, 1650.0),
        1950.0
    ));
    assert!(close(
        carrier_after(&op(OpKind::Invert), &s, &sel, 3000.0),
        3000.0
    ));
    assert!(close(
        carrier_after(&op(OpKind::Invert), &s, &Selection::default(), 1650.0),
        2350.0
    ));
    assert!(close(
        carrier_after(&op(OpKind::Invert), &c, &Selection::default(), -1200.0),
        1200.0
    ));
    // Shift: + Δf.
    assert!(close(
        carrier_after(&op(OpKind::Shift), &s, &sel, 1800.0),
        1800.0 - 123.456
    ));
    // Resample: kept below the new Nyquist, dropped above.
    assert!(close(
        carrier_after(&op(OpKind::Resample), &s, &sel, 1800.0),
        1800.0
    ));
    assert_eq!(carrier_after(&op(OpKind::Resample), &s, &sel, 3600.0), None);
    // I/Q → Real: f + sr/2.
    assert!(close(
        carrier_after(&op(OpKind::IqToReal), &c, &sel, -1200.0),
        2800.0
    ));
    // Pointwise ops keep the carrier.
    for k in [OpKind::Limiter, OpKind::Derivative, OpKind::Copy] {
        assert!(
            close(carrier_after(&op(k), &s, &sel, 1800.0), 1800.0),
            "{k:?}"
        );
    }
    // The measured carrier must match the actual position of the signal after the op.
    for kind in [
        OpKind::ShiftDown,
        OpKind::ShiftDownInverted,
        OpKind::Invert,
        OpKind::Shift,
    ] {
        let d = op(kind)
            .apply(&s, &sel, &params(1800.0), &no_progress)
            .unwrap();
        let fc = d.params.carrier.unwrap().value;
        let v = &d.signal.samples.as_real().unwrap()[10_000..30_000];
        let t = sa_dsp::measure::tone(&v.to_vec().into(), SR, fc - 5.0, fc + 5.0).unwrap();
        assert!(
            (t.freq - fc).abs() < 0.01,
            "{kind:?}: carrier {fc}, tone at {}",
            t.freq
        );
        assert!(t.amp > 0.29, "{kind:?}: amp {}", t.amp);
    }
}

#[test]
fn ops_match_the_dsp_functions() {
    let s = real_sig();
    let sel = full_sel(SignalKind::Real);
    let x = &s.samples;
    let spec = BandSpec::default();
    let p = &SignalParams::default();
    let run = |o: Operation| o.apply(&s, &sel, p, &no_progress).unwrap().signal.samples;
    let band = (1500.0, 2100.0);
    assert_eq!(
        run(op(OpKind::Filter)),
        spectral::filter_band(x, SR, band, true, &spec, &no_progress).unwrap()
    );
    assert_eq!(
        run(op(OpKind::RemoveBand)),
        spectral::filter_band(x, SR, band, false, &spec, &no_progress).unwrap()
    );
    assert_eq!(
        run(op(OpKind::RemoveRect)),
        spectral::remove_rect(x, SR, (10_000, 20_000), band, 40, &spec, &no_progress).unwrap()
    );
    assert_eq!(
        run(op(OpKind::ShiftDownInverted)),
        spectral::translate_down(x, SR, band, 30.0, true, &spec, &no_progress).unwrap()
    );
    assert_eq!(
        run(op(OpKind::Shift)),
        spectral::shift(x, SR, -123.456, &spec, &no_progress).unwrap()
    );
    assert_eq!(
        run(op(OpKind::Resample)),
        sa_dsp::resample::resample(x, SR, 7014.32, &ResampleParams::default(), &no_progress)
            .unwrap()
    );
    let mut o = op(OpKind::Filter);
    o.params.transition_hz = Some(50.0);
    o.params.atten_db = Some(60.0);
    let spec2 = BandSpec {
        transition_hz: Some(50.0),
        atten_db: 60.0,
    };
    assert_eq!(
        run(o),
        spectral::filter_band(x, SR, band, true, &spec2, &no_progress).unwrap()
    );
    let c = iq_sig();
    let d = op(OpKind::IqToReal)
        .apply(&c, &sel, p, &no_progress)
        .unwrap();
    let (y, sr2) = sa_dsp::resample::iq_to_real(
        c.samples.as_complex().unwrap(),
        SR,
        IQ_TO_REAL_CUTOFF,
        &no_progress,
    )
    .unwrap();
    assert_eq!(d.signal.samples, Samples::from(y));
    assert_eq!(d.signal.info.sample_rate, sr2);
}

#[test]
fn t13_t18_t21_exact_semantics() {
    let v: Vec<f32> = vec![0.0, 0.3, -0.7, 1.5, -2.0, 1e-9, -0.0];
    let s = Signal::new(v.clone().into(), 1000.0, "p");
    let none = Selection::default();
    let p = SignalParams::default();
    // Ideal limiter: ±0.5, zero stays zero.
    let y = Operation::new(OpKind::Limiter)
        .apply(&s, &none, &p, &no_progress)
        .unwrap();
    assert_eq!(
        y.signal.samples.as_real().unwrap(),
        &[0.0, 0.5, -0.5, 0.5, -0.5, 0.5, 0.0]
    );
    let o = Operation::parse("limiter", &[("threshold".into(), "0.4".into())]).unwrap();
    let y = o.apply(&s, &none, &p, &no_progress).unwrap();
    assert_eq!(
        y.signal.samples.as_real().unwrap(),
        &[0.0, 0.3, -0.4, 0.4, -0.4, 1e-9, -0.0]
    );
    assert_eq!(y.label, "Limiter 0.4");
    // Complex limiter keeps the phase.
    let c: Vec<Complex32> = (0..100)
        .map(|i| Complex32::from_polar(0.01 + i as f32 * 0.05, i as f32 * 0.3))
        .collect();
    let cs = Signal::new(c.clone().into(), 1000.0, "c");
    let y = Operation::new(OpKind::Limiter)
        .apply(&cs, &none, &p, &no_progress)
        .unwrap();
    for (a, b) in c.iter().zip(y.signal.samples.as_complex().unwrap()) {
        assert!((b.norm() - 0.5).abs() < 1e-6);
        assert!((a.arg() - b.arg()).abs() < 1e-5);
    }
    // Derivative: plain difference and ×sr.
    let y = Operation::new(OpKind::Derivative)
        .apply(&s, &none, &p, &no_progress)
        .unwrap();
    let d = y.signal.samples.as_real().unwrap().to_vec();
    assert_eq!(d[0], 0.0);
    for n in 1..v.len() {
        assert_eq!(
            d[n],
            ((f64::from(v[n]) - f64::from(v[n - 1])) as f32),
            "{n}"
        );
    }
    let o = Operation::parse("derivative", &[("scale_by_sr".into(), "true".into())]).unwrap();
    let y = o.apply(&s, &none, &p, &no_progress).unwrap();
    assert_eq!(
        y.signal.samples.as_real().unwrap()[3],
        ((1.5f64 - (-0.7f32) as f64) * 1000.0) as f32
    );
    // Derivative of a tone: amplitude ·2·sin(πf/sr), 90° phase lead.
    let t = Signal::new(sa_gen::tone(8000.0, 40_000, 1000.0, 0.5, 0.0), 8000.0, "t");
    let y = Operation::new(OpKind::Derivative)
        .apply(&t, &none, &p, &no_progress)
        .unwrap();
    let e = sa_dsp::measure::tone(&y.signal.samples, 8000.0, 990.0, 1010.0).unwrap();
    let exp = 0.5 * 2.0 * (std::f64::consts::PI * 1000.0 / 8000.0).sin();
    assert!((e.amp / exp - 1.0).abs() < 1e-4, "{} vs {exp}", e.amp);
    // Copy: sample-exact at the V boundaries, incl. start 0, end = len, end beyond len.
    let x = real_sig();
    let xv = x.samples.as_real().unwrap();
    let len = xv.len();
    for (a, b) in [
        (0usize, 1usize),
        (0, len),
        (123, 4567),
        (len - 1, len),
        (len - 10, len + 1000),
    ] {
        let sel = Selection::default().with_time(a, b);
        let y = Operation::new(OpKind::Copy)
            .apply(&x, &sel, &p, &no_progress)
            .unwrap();
        assert_eq!(
            y.signal.samples.as_real().unwrap(),
            &xv[a..b.min(len)],
            "{a}..{b}"
        );
        assert_eq!(y.signal.info.sample_rate, SR);
        assert_eq!(y.record.params["time"], json!([a, b.min(len)]));
    }
    // Reversed V fields (set directly) are an empty selection → error, not a panic.
    let rev = Selection {
        time: Some((5000, 100)),
        freq: None,
    };
    assert!(
        Operation::new(OpKind::Copy)
            .apply(&x, &rev, &p, &no_progress)
            .is_err()
    );
    // Copy of I/Q stays I/Q.
    let c = iq_sig();
    let sel = Selection::default().with_time(7, 77);
    let y = Operation::new(OpKind::Copy)
        .apply(&c, &sel, &p, &no_progress)
        .unwrap();
    assert_eq!(
        y.signal.samples.as_complex().unwrap(),
        &c.samples.as_complex().unwrap()[7..77]
    );
}

#[test]
fn remove_rect_fade_parameter() {
    let s = real_sig();
    let sel = full_sel(SignalKind::Real);
    let p = SignalParams::default();
    let xv = s.samples.as_real().unwrap();
    for (fade_ms, fade) in [(0.0, 0usize), (5.0, 40), (12.5, 100), (-3.0, 0)] {
        let mut o = Operation::new(OpKind::RemoveRect);
        o.params.fade_ms = Some(fade_ms);
        let d = o.apply(&s, &sel, &p, &no_progress).unwrap();
        assert_eq!(d.record.params["fade_samples"], json!(fade));
        let yv = d.signal.samples.as_real().unwrap();
        assert_eq!(&xv[..10_000 - fade], &yv[..10_000 - fade], "fade {fade_ms}");
        assert_eq!(&xv[20_000 + fade..], &yv[20_000 + fade..], "fade {fade_ms}");
        if fade > 1 {
            assert_ne!(&xv[10_000 - fade..10_000], &yv[10_000 - fade..10_000]);
        }
    }
    // Huge fade over the whole signal does not panic.
    let mut o = Operation::new(OpKind::RemoveRect);
    o.params.fade_ms = Some(1e9);
    assert!(o.apply(&s, &sel, &p, &no_progress).is_ok());
}

#[test]
fn ops_cancel_through_the_registry() {
    let big = Signal::new(sa_gen::white_noise(4_000_000, 0.3, false, 1), SR, "big");
    let sel = full_sel(SignalKind::Real);
    let stop = |f: f32| {
        if f > 0.1 {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    };
    for kind in [
        OpKind::Filter,
        OpKind::RemoveBand,
        OpKind::RemoveRect,
        OpKind::ShiftDown,
        OpKind::ShiftDownInverted,
        OpKind::Invert,
        OpKind::Resample,
        OpKind::Shift,
    ] {
        let r = op(kind).apply(&big, &sel, &SignalParams::default(), &stop);
        // Remove rectangle only processes the V range (10 000 samples): one block, it may
        // finish before the 10 % report — but the first report ends it anyway.
        assert_eq!(r.unwrap_err(), OpError::Cancelled, "{kind:?}");
    }
}

#[test]
fn op_params_serde_round_trip_and_parse() {
    let mut o = Operation::new(OpKind::RemoveRect);
    for (k, v) in [
        ("transition", "12.5"),
        ("atten", "70"),
        ("fade-ms", "3"),
        ("guard", "10"),
    ] {
        o.params.set(k, v).unwrap();
    }
    let j = serde_json::to_string(&o).unwrap();
    let back: Operation = serde_json::from_str(&j).unwrap();
    assert_eq!(back, o);
    assert!(o.params.set("sr", "inf").is_err());
    assert!(o.params.set("scale", "maybe").is_err());
    for k in OpKind::ALL {
        assert_eq!(Operation::parse(k.name(), &[]).unwrap().kind, k);
        assert_eq!(
            Operation::parse(&k.name().replace('_', "-").to_uppercase(), &[])
                .unwrap()
                .kind,
            k
        );
    }
}
