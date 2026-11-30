//! Tester M3: Correct Br (C-4) golden test and §13.2/§13.4-style workflows through the
//! ops / measure APIs on a document graph (G-5, B-4 parameter propagation).

use sa_analysis::measure::{self, AdpParams};
use sa_analysis::ops::derive;
use sa_analysis::{OpKind, Operation};
use sa_core::{
    DocGraph, DocId, OpRecord, Param, ParamSource, Samples, Selection, Signal, SignalParams,
};
use sa_dsp::{measure as dm, no_progress};
use serde_json::json;

fn noisy(x: &Samples, sr: f64, band: (f64, f64), snr_db: f64, seed: u64) -> Samples {
    let full = match x {
        Samples::Real(_) => sr / 2.0,
        Samples::Complex(_) => sr,
    };
    sa_gen::add_awgn(x, snr_db - 10.0 * (full / (band.1 - band.0)).log10(), seed)
}

fn clock(sig: &Signal, band: (f64, f64), near: f64) -> f64 {
    let sr = sig.info.sample_rate;
    let e: Samples =
        sa_dsp::detect::envelope(&sig.samples, sr, Some(band), true, None, &no_progress)
            .unwrap()
            .into();
    let n = e.len();
    dm::line(
        &e,
        (n / 20, n - n / 20),
        sr,
        (near * 0.99, near * 1.01),
        &no_progress,
    )
    .unwrap()
    .unwrap()
    .freq
}

/// SA help example: the clock "drifted" to 2373 Bd because of the sound card's SR error;
/// Correct Br 2373 → 2400 makes the clock exactly nominal and scales every frequency.
#[test]
fn c4_correct_br_2373_to_2400() {
    let sr = 9600.0;
    let br = 2373.0;
    let fc = 1780.0;
    let x = sa_gen::shaped(&sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Qpsk,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: sr,
        carrier: fc,
        baud: br,
        len: (20.0 * sr) as usize,
        amp: 0.3,
        complex: false,
        seed: 21,
    });
    // Two marker tones outside the signal band.
    let tones = sa_gen::multitone(sr, x.len(), &[(60.0, 0.05, 0.0), (4000.0, 0.05, 0.0)]);
    let y: Samples = x
        .as_real()
        .unwrap()
        .iter()
        .zip(tones.as_real().unwrap())
        .map(|(a, b)| a + b)
        .collect::<Vec<f32>>()
        .into();
    let band = (fc - 0.7 * br, fc + 0.7 * br);
    let s = Signal::new(noisy(&y, sr, band, 30.0, 22), sr, "drift");
    let before = clock(&s, band, br);
    let mut op = Operation::new(OpKind::CorrectBr);
    op.params.br_measured = Some(before);
    op.params.br_nominal = Some(measure::nearest_standard_br(before));
    assert_eq!(op.params.br_nominal, Some(2400.0));
    let parent = SignalParams {
        baud_rate: Some(Param::new(before, ParamSource::Measured)),
        carrier: Some(Param::new(fc, ParamSource::Manual)),
        n_ary: Some(4),
        ..Default::default()
    };
    let d = op
        .apply(&s, &Selection::default(), &parent, &no_progress)
        .unwrap();
    let ratio = 2400.0 / before;
    let band2 = (band.0 * ratio, band.1 * ratio);
    let after = clock(&d.signal, band2, 2400.0);
    // The same symbols give the same self-noise, so after/before must equal the ratio.
    let rel = (after / before - ratio).abs() / ratio;
    let abs = (after - 2400.0).abs() / 2400.0;
    println!(
        "Correct Br: before {before:.6} Bd (err vs 2373 {:+.1e}), after {after:.6} Bd, \
         |after/before − ratio| {rel:.1e}, |after − 2400|/2400 {abs:.1e}",
        (before - br) / br
    );
    assert!(rel < 1e-6, "{rel}");
    assert!(abs < 1e-6, "{abs}");
    assert_eq!(d.params.baud_rate.unwrap().value, 2400.0);
    assert_eq!(d.params.n_ary, Some(4));
    assert!((d.params.carrier.unwrap().value - fc * ratio).abs() < 1e-9);
    // Tones scale by nominal/measured.
    let n = d.signal.info.len;
    for f in [60.0, 4000.0] {
        let want = f * ratio;
        let m = dm::line(
            &d.signal.samples,
            (n / 10, n - n / 10),
            sr,
            (want - 10.0, want + 10.0),
            &no_progress,
        )
        .unwrap()
        .unwrap();
        let e = (m.freq - want) / want;
        println!(
            "tone {f} Hz → {:.6} Hz (want {want:.6}, rel {e:+.1e}, ±{:.1e} Hz)",
            m.freq, m.uncertainty_hz
        );
        assert!(e.abs() < 1e-6, "{f}: {e}");
    }
}

fn root(g: &mut DocGraph, s: Signal) -> DocId {
    g.insert(
        None,
        OpRecord::new("open_wav", json!({})),
        s,
        SignalParams::default(),
        "rec.wav",
    )
}

/// §13.2: QAM-16 (RRC) at 1800 Hz / 2400 Bd recorded with a sound card whose SR is off
/// (labelled 9600 but the clock reads 2373 Bd): H band → Envelope → ADP → Set as Br →
/// Measurement of Freq on the envelope line → params propagate to a Filter document →
/// Correct Br → Br = 2400 and carrier = 1800 exactly as the transmitter.
#[test]
fn workflow_13_2_qam16_envelope_adp_measure_correct() {
    let true_sr = 9600.0;
    let k = 2373.0 / 2400.0;
    let x = sa_gen::shaped(&sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Qam16,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: true_sr,
        // Equivalent to sampling at 9600/k but labelling 9600: every frequency × k.
        carrier: 1800.0 * k,
        baud: 2400.0 * k,
        len: (10.0 * true_sr) as usize,
        amp: 0.3,
        complex: false,
        seed: 31,
    });
    // Labelled 9600 but actually sampled at 9600/k: apparent frequencies × k.
    let fc_app = 1800.0 * k;
    let br_app = 2400.0 * k;
    let h = 0.5 * 1.35 * br_app * 1.05;
    let band = (fc_app - h, fc_app + h);
    let s = Signal::new(noisy(&x, true_sr, band, 15.0, 32), true_sr, "qam16.wav");
    let mut g = DocGraph::new();
    let r = root(&mut g, s);
    g.get_mut(r).unwrap().selection = Selection::default().with_freq(band.0, band.1);
    // ADP on the H band.
    let n = g.get(r).unwrap();
    let a = measure::adp(&n.signal, &n.selection, &AdpParams::default(), &no_progress).unwrap();
    let b = a.best.unwrap();
    println!(
        "ADP: {:.6} Bd (apparent {br_app:.6}), conf {:.2}",
        b.br, a.confidence
    );
    assert!(((b.br - br_app) / br_app).abs() < 1e-4, "{a:#?}");
    // Set as Br.
    g.get_mut(r).unwrap().params.baud_rate = Some(Param::new(b.br, ParamSource::Adp));
    // Envelope document, Measurement of Freq on its line.
    let env = derive(&mut g, r, &Operation::new(OpKind::Envelope), &no_progress).unwrap();
    let e = g.get(env).unwrap();
    assert_eq!(
        e.params.baud_rate.unwrap().source,
        ParamSource::Adp,
        "Br propagates to the envelope"
    );
    assert!(e.title.contains("Envelope"), "{}", e.title);
    let m = measure::measure_freq(
        &e.signal,
        &Selection::default().with_freq(b.br - 20.0, b.br + 20.0),
        &no_progress,
    )
    .unwrap();
    println!(
        "Measurement of Freq on the envelope: {:.6} ± {:.1e} Hz, SNR {:.1} dB",
        m.line.freq, m.line.uncertainty_hz, m.line.snr_db
    );
    assert!(((m.line.freq - br_app) / br_app).abs() < 1e-5);
    g.get_mut(r).unwrap().params.baud_rate = Some(Param::new(m.line.freq, ParamSource::Measured));
    g.get_mut(r).unwrap().params.carrier = Some(Param::new(fc_app, ParamSource::Manual));
    // Filter document inherits Br and carrier (carrier inside the band).
    let f = derive(&mut g, r, &Operation::new(OpKind::Filter), &no_progress).unwrap();
    let fp = g.get(f).unwrap().params;
    assert_eq!(fp.baud_rate.unwrap().value, m.line.freq);
    assert_eq!(fp.baud_rate.unwrap().source, ParamSource::Measured);
    assert_eq!(fp.carrier.unwrap().value, fc_app);
    // Correct Br on the filtered document: measured = the document's Br, nominal = standard.
    let mut op = Operation::new(OpKind::CorrectBr);
    op.params.br_measured = Some(fp.baud_rate.unwrap().value);
    op.params.br_nominal = Some(measure::nearest_standard_br(fp.baud_rate.unwrap().value));
    let c = derive(&mut g, f, &op, &no_progress).unwrap();
    let cn = g.get(c).unwrap();
    let cp = cn.params;
    println!(
        "Corrected: Br {:?}, carrier {:?}, title {}",
        cp.baud_rate, cp.carrier, cn.title
    );
    assert_eq!(cp.baud_rate.unwrap().value, 2400.0);
    assert!(
        (cp.carrier.unwrap().value - 1800.0).abs() < 0.01,
        "{:?}",
        cp.carrier
    );
    // And the corrected document really has its clock at 2400 Bd and its ADP agrees.
    let band2 = (1800.0 - 0.7 * 2400.0, 1800.0 + 0.7 * 2400.0);
    let a2 = measure::adp(
        &cn.signal,
        &Selection::default().with_freq(band2.0, band2.1),
        &AdpParams::default(),
        &no_progress,
    )
    .unwrap();
    let b2 = a2.best.unwrap().br;
    println!("ADP after Correct Br: {b2:.6} Bd");
    assert!(((b2 - 2400.0) / 2400.0).abs() < 1e-4);
    // The root is unchanged.
    assert_eq!(g.get(r).unwrap().signal.info.len, (10.0 * true_sr) as usize);
}

/// §13.4: MFSK-8 at 6 kHz in a 48 kHz record: Shift band down → Resample → MFSK clock → ADP.
#[test]
fn workflow_13_4_mfsk8_shift_resample_clock_adp() {
    let sr = 48_000.0;
    let (fc, br, shift) = (6000.0, 125.0, 125.0);
    let x = sa_gen::fsk(&sa_gen::FskParams {
        sample_rate: sr,
        carrier: fc,
        shift,
        levels: 8,
        baud: br,
        len: (16.0 * sr) as usize,
        amp: 0.3,
        complex: false,
        seed: 41,
    });
    let hb = 3.5 * shift + br;
    let band = (fc - hb, fc + hb);
    let s = Signal::new(noisy(&x, sr, band, 12.0, 42), sr, "mfsk8.wav");
    let mut g = DocGraph::new();
    let r = root(&mut g, s);
    {
        let n = g.get_mut(r).unwrap();
        n.selection = Selection::default().with_freq(band.0, band.1);
        n.params.carrier = Some(Param::new(fc, ParamSource::Manual));
        n.params.n_ary = Some(8);
    }
    let sd = derive(&mut g, r, &Operation::new(OpKind::ShiftDown), &no_progress).unwrap();
    let sdn = g.get(sd).unwrap();
    let rec = &sdn.op.params;
    let s_hz = rec["shift_hz"].as_f64().unwrap();
    let c1 = sdn.params.carrier.unwrap().value;
    println!(
        "Shift down: shift {s_hz} Hz, carrier → {c1} Hz, title {}",
        sdn.title
    );
    assert!((c1 - (fc + s_hz)).abs() < 1e-9);
    assert!(c1 > 0.0 && c1 < 2000.0, "{c1}");
    let mut rs = Operation::new(OpKind::Resample);
    rs.params.sr = Some(8000.0);
    let rd = derive(&mut g, sd, &rs, &no_progress).unwrap();
    let rn = g.get(rd).unwrap();
    assert_eq!(rn.signal.info.sample_rate, 8000.0);
    assert_eq!(rn.params.carrier.unwrap().value, c1);
    assert_eq!(rn.params.n_ary, Some(8));
    // MFSK clock on the shifted band, then ADP on the same selection.
    let band_low = (c1 - hb, c1 + hb);
    g.get_mut(rd).unwrap().selection = Selection::default().with_freq(band_low.0, band_low.1);
    let ck = derive(&mut g, rd, &Operation::new(OpKind::MfskClock), &no_progress).unwrap();
    let ckn = g.get(ck).unwrap();
    assert_eq!(ckn.params.carrier, None);
    let m = measure::measure_freq(
        &ckn.signal,
        &Selection::default().with_freq(br - 5.0, br + 5.0),
        &no_progress,
    )
    .unwrap();
    println!(
        "MFSK clock line: {:.6} Hz, SNR {:.1} dB",
        m.line.freq, m.line.snr_db
    );
    assert!(((m.line.freq - br) / br).abs() < 1e-4);
    let rn = g.get(rd).unwrap();
    let a = measure::adp(
        &rn.signal,
        &rn.selection,
        &AdpParams::default(),
        &no_progress,
    )
    .unwrap();
    let b = a.best.unwrap();
    println!(
        "ADP after shift+resample: {:.6} Bd ({:?}), conf {:.2}",
        b.br, b.detector, a.confidence
    );
    assert!(((b.br - br) / br).abs() < 1e-4, "{a:#?}");
}
