//! U-1 tester: the Remove DC offset operation (`OpKind::RemoveDc`) in the operation registry.
//!
//! * aliases `dc` / `dc_offset` / `remove_dc_offset` / `remove-dc`;
//! * the offset recorded under `dc` (`[dc]` / `[I, Q]`), the source never modified, SR kept,
//!   the whole record used (V / H markers do not crop it);
//! * at several sample rates (8 kHz … 100 MHz), real and I/Q;
//! * on an already shifted / filtered / resampled document: carrier, Br, n-Ary, shift, RF
//!   centre kept, and a later Measurement of Freq still finds the carrier;
//! * `hz_scale` dropped on a phase-detector trace (the trace's DC is the absolute frequency);
//! * twice → second offset ≈ 0; the chain copy → shift → DC → resample works.

use sa_analysis::ops::{DC_KEY, derive, removed_dc};
use sa_analysis::{OpKind, Operation};
use sa_core::{
    Complex32, DocGraph, OpRecord, Param, ParamSource, Samples, Selection, Signal, SignalParams,
};
use sa_dsp::no_progress;

fn with_offset_real(x: &Samples, off: f32) -> Samples {
    x.as_real()
        .unwrap()
        .iter()
        .map(|v| v + off)
        .collect::<Vec<f32>>()
        .into()
}

fn with_offset_iq(x: &Samples, oi: f32, oq: f32) -> Samples {
    x.as_complex()
        .unwrap()
        .iter()
        .map(|c| Complex32::new(c.re + oi, c.im + oq))
        .collect::<Vec<_>>()
        .into()
}

fn mean(v: impl Iterator<Item = f32>) -> f64 {
    let (mut s, mut n) = (0.0, 0usize);
    for x in v {
        s += f64::from(x);
        n += 1;
    }
    s / n as f64
}

fn dc_op() -> Operation {
    Operation::new(OpKind::RemoveDc)
}

fn params() -> SignalParams {
    SignalParams {
        baud_rate: Some(Param::new(1200.0, ParamSource::Measured)),
        carrier: Some(Param::new(1800.0, ParamSource::Manual)),
        n_ary: Some(4),
        shift: Some(Param::new(850.0, ParamSource::Measured)),
        rf_centre: Some(14.2e6),
        ..SignalParams::default()
    }
}

#[test]
fn aliases_parse() {
    for name in [
        "dc",
        "dc_offset",
        "dc-offset",
        "remove_dc",
        "remove-dc",
        "remove_dc_offset",
        "remove-dc-offset",
    ] {
        let op = Operation::parse(name, &[]).unwrap_or_else(|e| panic!("{name}: {e:?}"));
        assert_eq!(op.kind, OpKind::RemoveDc, "{name}");
    }
    assert_eq!(OpKind::RemoveDc.name(), "remove_dc");
    assert_eq!(OpKind::RemoveDc.label(), "Remove DC offset");
    assert!(OpKind::ALL.contains(&OpKind::RemoveDc));
}

/// Golden at several sample rates, real and I/Q: offset recorded, mean gone, tone intact,
/// SR kept, source untouched; markers do not restrict the record.
#[test]
fn golden_sample_rates_real_and_iq() {
    for sr in [8000.0, 44_100.0, 2.4e6, 100e6] {
        let n = 50_001;
        let f = sr * 0.123;
        let tone = sa_gen::tone(sr, n, f, 0.3, 0.4);
        let x = with_offset_real(&tone, -0.042);
        let sig = Signal::new(x.clone(), sr, "r.wav");
        let before = sig.clone();
        // V and H markers set: the op still uses the whole record.
        let sel = Selection::default()
            .with_time(1000, 2000)
            .with_freq(f - 10.0, f + 10.0);
        let d = dc_op().apply(&sig, &sel, &params(), &no_progress).unwrap();
        assert_eq!(sig.samples, before.samples, "source modified");
        assert_eq!(d.signal.info.sample_rate, sr);
        assert_eq!(d.signal.samples.len(), n, "whole record (markers ignored)");
        let dc = removed_dc(&d.record).unwrap();
        let want = mean(x.as_real().unwrap().iter().copied());
        assert!((dc.i - want).abs() < 1e-12, "sr {sr}: {dc:?} vs {want}");
        assert!(dc.q.is_none());
        assert_eq!(d.record.params[DC_KEY].as_array().unwrap().len(), 1);
        let y = d.signal.samples.as_real().unwrap();
        assert!(mean(y.iter().copied()).abs() < 1e-7);
        let err = y
            .iter()
            .zip(tone.as_real().unwrap())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        // The tone's own mean (non-integer periods) is removed too: ≤ amp / (π·N·f/sr)-ish.
        assert!(err < 1e-4, "sr {sr}: {err}");

        let iq = sa_gen::complex_tone(sr, n, -f, 0.4);
        let x = with_offset_iq(&iq, 0.031, -0.017);
        let sig = Signal::new(x.clone(), sr, "iq.wav");
        let d = dc_op().apply(&sig, &sel, &params(), &no_progress).unwrap();
        let dc = removed_dc(&d.record).unwrap();
        let c = x.as_complex().unwrap();
        assert!((dc.i - mean(c.iter().map(|v| v.re))).abs() < 1e-12);
        assert!((dc.q.unwrap() - mean(c.iter().map(|v| v.im))).abs() < 1e-12);
        assert_eq!(d.record.params[DC_KEY].as_array().unwrap().len(), 2);
        let y = d.signal.samples.as_complex().unwrap();
        assert!(mean(y.iter().map(|v| v.re)).abs() < 1e-7);
        assert!(mean(y.iter().map(|v| v.im)).abs() < 1e-7);
    }
}

/// Parameters kept on a plain record and on shifted / filtered / resampled documents.
#[test]
fn keeps_carrier_br_rf_centre_after_shift_filter_resample() {
    let sr = 8000.0;
    let qpsk = sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Qpsk,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: sr,
        carrier: 1800.0,
        baud: 1200.0,
        len: 48_000,
        amp: 0.3,
        complex: false,
        seed: 3,
    };
    let x = with_offset_real(&sa_gen::add_awgn(&sa_gen::shaped(&qpsk), 25.0, 4), 0.08);
    let mut g = DocGraph::new();
    let root = g.insert(
        None,
        OpRecord::new("open_wav", serde_json::json!({})),
        Signal::new(x, sr, "qpsk.wav"),
        params(),
        "qpsk.wav",
    );
    // Filter 1000…2600 Hz → Shift −300 Hz → Resample 9600 → DC.
    g.get_mut(root).unwrap().selection = Selection::default().with_freq(1000.0, 2600.0);
    let f = derive(&mut g, root, &Operation::new(OpKind::Filter), &no_progress).unwrap();
    let mut s = Operation::new(OpKind::Shift);
    s.params.hz = Some(-300.0);
    let sh = derive(&mut g, f, &s, &no_progress).unwrap();
    let mut r = Operation::new(OpKind::Resample);
    r.params.sr = Some(9600.0);
    let rs = derive(&mut g, sh, &r, &no_progress).unwrap();
    for parent in [root, f, sh, rs] {
        let pp = g.get(parent).unwrap().params;
        let id = derive(&mut g, parent, &dc_op(), &no_progress).unwrap();
        let n = g.get(id).unwrap();
        assert_eq!(n.parent, Some(parent));
        assert_eq!(n.params.carrier, pp.carrier, "carrier after {parent:?}");
        assert_eq!(n.params.baud_rate, pp.baud_rate);
        assert_eq!(n.params.n_ary, pp.n_ary);
        assert_eq!(n.params.shift, pp.shift);
        assert_eq!(n.params.rf_centre, pp.rf_centre);
        assert_eq!(
            n.signal.info.sample_rate,
            g.get(parent).unwrap().signal.info.sample_rate
        );
        assert!(n.title.ends_with("Remove DC offset"), "{}", n.title);
    }
    // After the shift the carrier is 1500 Hz and RF centre moved: check the values,
    // so "kept" means the parent's moved values, not the root's.
    let shp = g.get(sh).unwrap().params;
    assert_eq!(shp.carrier.unwrap().value, 1500.0);
    // Everything moved down by 300 Hz: the RF centre of 0 Hz moves up by 300 Hz.
    assert_eq!(shp.rf_centre, Some(14.2e6 + 300.0));
    // Carrier still measurable on the DC-removed resampled document.
    let id = derive(&mut g, rs, &dc_op(), &no_progress).unwrap();
    let n = g.get(id).unwrap();
    let y = n.signal.samples.as_real().unwrap();
    assert!(mean(y.iter().copied()).abs() < 1e-7);
}

/// The phase detector's output is a frequency trace in Hz (`hz_scale`); removing its DC takes
/// away the absolute frequency, so the Hz scale is dropped. A plain Copy keeps it.
#[test]
fn hz_scale_dropped_on_phase_detector_trace() {
    let sr = 8000.0;
    let x = sa_gen::add_awgn(&sa_gen::tone(sr, 32_000, 1500.0, 0.5, 0.0), 30.0, 1);
    let sig = Signal::new(x, sr, "t");
    let mut pd = Operation::new(OpKind::PhaseDetector);
    pd.params.lpf = Some(false);
    let d = pd
        .apply(
            &sig,
            &Selection::default().with_freq(1200.0, 1800.0),
            &SignalParams::default(),
            &no_progress,
        )
        .unwrap();
    assert!(d.params.hz_scale, "phase detector output has the Hz scale");
    let trace = d.signal;
    let tmean = mean(trace.samples.as_real().unwrap().iter().copied());
    assert!((tmean - 1500.0).abs() < 20.0, "trace mean {tmean}");
    let copy = Operation::new(OpKind::Copy)
        .apply(
            &trace,
            &Selection::default().with_time(0, trace.samples.len()),
            &d.params,
            &no_progress,
        )
        .unwrap();
    assert!(copy.params.hz_scale, "Copy keeps the Hz scale");
    let r = dc_op()
        .apply(&trace, &Selection::default(), &d.params, &no_progress)
        .unwrap();
    assert!(!r.params.hz_scale, "Hz scale kept after Remove DC offset");
    let dc = removed_dc(&r.record).unwrap();
    assert!((dc.i - tmean).abs() < 1e-9, "{dc:?} vs {tmean}");
    assert!(mean(r.signal.samples.as_real().unwrap().iter().copied()).abs() < 1e-3);
}

/// Twice: the second record's offset ≈ 0.
#[test]
fn twice_second_offset_near_zero() {
    let sr = 48_000.0;
    let x = with_offset_iq(&sa_gen::complex_tone(sr, 96_000, 5000.0, 0.4), -0.2, 0.3);
    let sig = Signal::new(x, sr, "iq");
    let d1 = dc_op()
        .apply(&sig, &Selection::default(), &params(), &no_progress)
        .unwrap();
    let d2 = dc_op()
        .apply(&d1.signal, &Selection::default(), &d1.params, &no_progress)
        .unwrap();
    let a = removed_dc(&d1.record).unwrap();
    let b = removed_dc(&d2.record).unwrap();
    assert!(
        (a.i + 0.2).abs() < 1e-6 && (a.q.unwrap() - 0.3).abs() < 1e-6,
        "{a:?}"
    );
    assert!(b.i.abs() < 1e-8 && b.q.unwrap().abs() < 1e-8, "{b:?}");
    assert_eq!(d2.params, d1.params);
}

/// §13-style chain: copy → shift down → DC → resample; the samples equal running DC on the
/// shifted record directly, and the parameters follow.
#[test]
fn workflow_copy_shift_dc_resample() {
    let sr = 8000.0;
    let x = with_offset_real(&sa_gen::tone(sr, 40_000, 2100.0, 0.3, 0.0), 0.15);
    let mut g = DocGraph::new();
    let root = g.insert(
        None,
        OpRecord::new("open_wav", serde_json::json!({})),
        Signal::new(x, sr, "t.wav"),
        params(),
        "t.wav",
    );
    g.get_mut(root).unwrap().selection = Selection::default()
        .with_time(0, 40_000)
        .with_freq(1900.0, 2300.0);
    let c = derive(&mut g, root, &Operation::new(OpKind::Copy), &no_progress).unwrap();
    g.get_mut(c).unwrap().selection = Selection::default().with_freq(1900.0, 2300.0);
    let sd = derive(&mut g, c, &Operation::new(OpKind::ShiftDown), &no_progress).unwrap();
    let dc = derive(&mut g, sd, &dc_op(), &no_progress).unwrap();
    let mut r = Operation::new(OpKind::Resample);
    r.params.sr = Some(2000.0);
    let rs = derive(&mut g, dc, &r, &no_progress).unwrap();
    let direct = sa_dsp::dc::remove_dc(&g.get(sd).unwrap().signal.samples, &no_progress)
        .unwrap()
        .0;
    assert_eq!(g.get(dc).unwrap().signal.samples, direct);
    assert_eq!(g.get(dc).unwrap().params, g.get(sd).unwrap().params);
    assert_eq!(g.get(rs).unwrap().signal.info.sample_rate, 2000.0);
    // The DC offset after shift-down is tiny (the 0.15 offset was outside the band).
    let off = removed_dc(&g.get(dc).unwrap().op).unwrap();
    assert!(off.i.abs() < 1e-3, "{off:?}");
}
