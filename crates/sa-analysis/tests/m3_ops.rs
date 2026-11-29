//! M3 operations of the registry: T-6/T-7 detectors, ACF (T-10), CCF (T-22), Correct Br
//! (C-4), LPF/HPF (W-3/W-4), the spectrum (SP-1/SP-2) and parameter propagation (G-5, B-4).

use sa_analysis::measure;
use sa_analysis::ops::derive;
use sa_analysis::{OpError, OpKind, Operation};
use sa_core::{DocGraph, OpRecord, Param, ParamSource, Samples, Selection, Signal, SignalParams};
use sa_dsp::WindowKind;
use sa_dsp::no_progress;
use sa_dsp::spectrum::{Averaging, WelchParams};
use serde_json::json;

fn tone_sig() -> Signal {
    Signal::new(
        sa_gen::tone(8000.0, 16_000, 1000.0, 0.5, 0.0),
        8000.0,
        "t.wav",
    )
}

#[test]
fn every_op_parses_and_has_texts() {
    let all: Vec<OpKind> = OpKind::every().collect();
    assert_eq!(all.len(), OpKind::ALL.len() + OpKind::ANALYSIS.len());
    for k in all {
        assert_eq!(OpKind::parse(k.name()), Some(k));
        assert!(!k.label().is_empty() && !k.tooltip().is_empty());
    }
    assert_eq!(OpKind::parse("mfsk-clock"), Some(OpKind::MfskClock));
    assert_eq!(OpKind::parse("LPF"), Some(OpKind::Lowpass));
    assert_eq!(OpKind::parse("dc-block"), Some(OpKind::Highpass));
    let op = Operation::parse(
        "correct_br",
        &[
            ("measured".into(), "2373".into()),
            ("nominal".into(), "2400".into()),
        ],
    )
    .unwrap();
    assert_eq!(op.params.br_measured, Some(2373.0));
    assert_eq!(op.params.br_nominal, Some(2400.0));
    let op = Operation::parse("lowpass", &[("cycles".into(), "3".into())]).unwrap();
    assert_eq!(op.params.passes, Some(3));
    assert!(Operation::parse("lowpass", &[("cycles".into(), "2.5".into())]).is_err());
    assert!(Operation::parse("envelope", &[("dc".into(), "maybe".into())]).is_err());
    let op = Operation::parse("envelope", &[("dc".into(), "off".into())]).unwrap();
    assert_eq!(op.params.remove_dc, Some(false));
    let j = serde_json::to_string(&op).unwrap();
    assert_eq!(j, r#"{"kind":"envelope","params":{"remove_dc":false}}"#);
}

#[test]
fn checks_of_the_new_ops() {
    let s = tone_sig();
    let none = Selection::default();
    let msg = Operation::new(OpKind::Ccf).check(&s, &none).unwrap_err();
    assert!(msg.contains("V markers"), "{msg}");
    let all = Selection::default().with_time(0, 16_000);
    assert!(Operation::new(OpKind::Ccf).check(&s, &all).is_err());
    assert!(Operation::new(OpKind::Lowpass).check(&s, &none).is_err());
    let mut lp = Operation::new(OpKind::Lowpass);
    lp.params.cutoff_hz = Some(5000.0);
    assert!(lp.check(&s, &none).is_err(), "above sr/2");
    lp.params.cutoff_hz = Some(100.0);
    assert!(lp.check(&s, &none).is_ok());
    let mut cb = Operation::new(OpKind::CorrectBr);
    cb.params.br_nominal = Some(2400.0);
    assert!(cb.check(&s, &none).unwrap_err().contains("measured"));
    cb.params.br_measured = Some(100.0);
    assert!(cb.check(&s, &none).unwrap_err().contains("outside"));
    for k in [OpKind::Envelope, OpKind::MfskClock, OpKind::Acf] {
        assert!(Operation::new(k).check(&s, &none).is_ok(), "{k:?}");
    }
    let mut m = Operation::new(OpKind::MfskClock);
    m.params.smooth_hz = Some(-1.0);
    assert!(m.check(&s, &none).is_err());
}

#[test]
fn t10_acf_of_periodic_burst_peaks_at_period() {
    let sr = 8000.0;
    // A 250-sample noise burst repeated every 1000 samples (125 ms), plus a little noise.
    let burst = sa_gen::white_noise(250, 0.5, false, 1);
    let b = burst.as_real().unwrap();
    let base: Vec<f32> = (0..40_000)
        .map(|i| if i % 1000 < 250 { b[i % 1000] } else { 0.0 })
        .collect();
    let x = sa_gen::add_awgn(&Samples::from(base), 20.0, 2);
    let s = Signal::new(x, sr, "b.wav");
    let sel = Selection::default().with_time(8000, 32_000);
    let d = Operation::new(OpKind::Acf)
        .apply(&s, &sel, &SignalParams::default(), &no_progress)
        .unwrap();
    let r = d.signal.samples.as_real().unwrap();
    assert_eq!(r.len(), 12_001, "max lag = half the fragment");
    assert_eq!(d.label, "ACF 1–4 s");
    assert_eq!(d.record.params["max_lag"], json!(12_000));
    assert!((r[0] - 1.0).abs() < 1e-6);
    let (k, v) =
        r[100..].iter().enumerate().fold(
            (0, f32::MIN),
            |a, (i, &v)| if v > a.1 { (i + 100, v) } else { a },
        );
    assert_eq!(k % 1000, 0, "peak at a multiple of the period: {k}");
    assert_eq!(k, 1000);
    assert!(v > 0.9, "{v}");
    assert_eq!(d.signal.info.sample_rate, sr);
    assert_eq!(d.params.carrier, None);
    let mut op = Operation::new(OpKind::Acf);
    op.params.max_lag_s = Some(0.01);
    let d = op
        .apply(&s, &sel, &SignalParams::default(), &no_progress)
        .unwrap();
    assert_eq!(d.signal.info.len, 81);
}

#[test]
fn t22_ccf_marks_repeats_sample_exact() {
    let sr = 8000.0;
    let mut v = sa_gen::white_noise(64_000, 0.05, false, 3)
        .as_real()
        .unwrap()
        .to_vec();
    let pat = sa_gen::white_noise(800, 0.4, false, 4);
    let p = pat.as_real().unwrap();
    let at = [5_000usize, 21_234, 50_001];
    for &a in &at {
        v[a..a + 800].copy_from_slice(p);
    }
    let s = Signal::new(v.into(), sr, "r.wav");
    let sel = Selection::default().with_time(at[1], at[1] + 800);
    let d = Operation::new(OpKind::Ccf)
        .apply(&s, &sel, &SignalParams::default(), &no_progress)
        .unwrap();
    let c = d.signal.samples.as_real().unwrap();
    assert_eq!(c.len(), 64_000 - 800 + 1);
    let mut peaks: Vec<usize> = (1..c.len() - 1)
        .filter(|&k| c[k] > 0.9 && c[k] >= c[k - 1] && c[k] >= c[k + 1])
        .collect();
    peaks.sort();
    assert_eq!(peaks, at.to_vec());
    assert_eq!(d.record.params["time"], json!([at[1], at[1] + 800]));
    // Complex: magnitude, also 1 at a copy with a phase rotation.
    let mut z = sa_gen::white_noise(20_000, 0.05, true, 5)
        .as_complex()
        .unwrap()
        .to_vec();
    let q = sa_gen::white_noise(300, 0.5, true, 6);
    let q = q.as_complex().unwrap();
    let rot = sa_core::Complex32::from_polar(1.0, 1.0);
    for j in 0..300 {
        z[1000 + j] = q[j];
        z[9000 + j] = q[j] * rot * 0.5;
    }
    let s = Signal::new(z.into(), sr, "iq");
    let d = Operation::new(OpKind::Ccf)
        .apply(
            &s,
            &Selection::default().with_time(1000, 1300),
            &SignalParams::default(),
            &no_progress,
        )
        .unwrap();
    let c = d.signal.samples.as_real().unwrap();
    assert!(
        c[9000] > 0.999 && c[1000] > 0.999,
        "{} {}",
        c[9000],
        c[1000]
    );
    assert!(c[8999] < 0.5);
}

#[test]
fn envelope_and_clock_of_a_fragment() {
    let s = tone_sig();
    let sel = Selection::default()
        .with_time(4000, 8000)
        .with_freq(900.0, 1100.0);
    for k in [OpKind::Envelope, OpKind::MfskClock] {
        let d = Operation::new(k)
            .apply(&s, &sel, &SignalParams::default(), &no_progress)
            .unwrap();
        assert_eq!(d.signal.info.len, 4000, "{k:?}");
        assert_eq!(d.record.params["band"], json!([900.0, 1100.0]));
        assert_eq!(d.record.params["time"], json!([4000, 8000]));
        assert!(d.label.ends_with("900–1100 Hz, 0.5–1 s"), "{}", d.label);
    }
    let mut op = Operation::new(OpKind::Envelope);
    op.params.remove_dc = Some(false);
    let d = op
        .apply(
            &s,
            &Selection::default(),
            &SignalParams::default(),
            &no_progress,
        )
        .unwrap();
    let e = d.signal.samples.as_real().unwrap();
    assert!((e[8000] - 0.5).abs() < 1e-3, "{}", e[8000]);
    assert_eq!(d.label, "Envelope");
}

#[test]
fn w3_w4_filters_as_ops() {
    let s = Signal::new(
        sa_gen::multitone(8000.0, 40_000, &[(50.0, 0.5, 0.0), (1000.0, 0.5, 0.0)]),
        8000.0,
        "m.wav",
    );
    let mut lp = Operation::new(OpKind::Lowpass);
    lp.params.cutoff_hz = Some(200.0);
    lp.params.passes = Some(2);
    let d = lp
        .apply(
            &s,
            &Selection::default(),
            &SignalParams::default(),
            &no_progress,
        )
        .unwrap();
    assert_eq!(d.label, "LPF 200 Hz ×2");
    let y = &d.signal.samples;
    let hi = sa_dsp::measure::tone(y, 8000.0, 900.0, 1100.0).unwrap();
    let lo = sa_dsp::measure::tone(y, 8000.0, 40.0, 60.0).unwrap();
    assert!(hi.amp < 0.5 * 1e-4 * 2.0, "{hi:?}"); // (1/(1+5⁴))² ≈ 2.6e-6
    assert!((lo.amp - 0.5).abs() < 0.01, "{lo:?}");
    let mut hp = Operation::new(OpKind::Highpass);
    hp.params.cutoff_hz = Some(8.0);
    let d = hp
        .apply(
            &s,
            &Selection::default(),
            &SignalParams::default(),
            &no_progress,
        )
        .unwrap();
    assert_eq!(d.label, "HPF 8 Hz");
    assert_eq!(d.signal.info.len, 40_000);
}

#[test]
fn sp1_sp2_welch_calibration_and_max_hold() {
    let sr = 8000.0;
    // Full-scale sine on a bin centre reads 0 dB.
    let s = Signal::new(sa_gen::tone(sr, 65_536, 1000.0, 1.0, 0.0), sr, "fs");
    let p = WelchParams {
        fft_size: 8192,
        window: WindowKind::FlatTop,
        ..Default::default()
    };
    let sp = measure::spectrum(&s, &Selection::default(), &p, &no_progress).unwrap();
    assert!(sp.level_at(1000.0).unwrap().abs() < 0.02);
    // Between bins the flat-top window keeps the level within 0.02 dB.
    let s = Signal::new(sa_gen::tone(sr, 65_536, 1000.5, 1.0, 0.0), sr, "fs");
    let sp = measure::spectrum(&s, &Selection::default(), &p, &no_progress).unwrap();
    // (The raw bin level: parabolic interpolation over-reads the flat lobe slightly.)
    let pk = sp.peaks(1, None, None)[0];
    assert!(sp.db[pk.bin].abs() < 0.03, "{pk:?}");
    // White noise of variance σ²: one-sided density 2σ²/sr.
    let sigma = 0.1;
    let n = sa_gen::white_noise(400_000, sigma, false, 7);
    let s = Signal::new(n, sr, "noise");
    let p = WelchParams {
        fft_size: 4096,
        window: WindowKind::Hann,
        ..Default::default()
    };
    let sp = measure::spectrum(&s, &Selection::default(), &p, &no_progress).unwrap();
    assert!((sp.enbw_hz - 1.5 * sr / 4096.0).abs() < 1e-9);
    let mid: Vec<f64> = sp.db[100..1900].iter().map(|&v| f64::from(v)).collect();
    let mean_pow = mid.iter().map(|d| 10f64.powf(d / 10.0)).sum::<f64>() / mid.len() as f64;
    let dens = sp.density_db(10.0 * mean_pow.log10());
    let want = 10.0 * (2.0 * sigma * sigma / sr).log10();
    assert!((dens - want).abs() < 0.1, "{dens} vs {want}");
    // Max-hold ≥ mean everywhere, and catches a short burst the mean dilutes.
    let mut v = sa_gen::white_noise(80_000, 0.01, false, 8)
        .as_real()
        .unwrap()
        .to_vec();
    let burst = sa_gen::tone(sr, 4096, 2500.0, 0.5, 0.0);
    v[40_000..44_096].copy_from_slice(burst.as_real().unwrap());
    let s = Signal::new(v.into(), sr, "burst");
    let mut p = WelchParams {
        fft_size: 4096,
        overlap: 0.0,
        ..Default::default()
    };
    let mean = measure::spectrum(&s, &Selection::default(), &p, &no_progress).unwrap();
    p.averaging = Averaging::MaxHold;
    let max = measure::spectrum(&s, &Selection::default(), &p, &no_progress).unwrap();
    assert_eq!(max.averaging, Averaging::MaxHold);
    assert!(mean.db.iter().zip(&max.db).all(|(a, b)| b >= a));
    let lm = max.level_at(2500.0).unwrap();
    assert!(lm > -7.5 && lm < -5.0, "{lm}"); // the burst is ~1 segment: ≈ −6 dB
    assert!(lm - mean.level_at(2500.0).unwrap() > 10.0);
    // Selection: only the V fragment.
    let sel = Selection::default().with_time(0, 30_000);
    let part = measure::spectrum(&s, &sel, &p, &no_progress).unwrap();
    assert!(part.level_at(2500.0).unwrap() < -40.0);
    // Complex: two-sided.
    let c = Signal::new(sa_gen::complex_tone(sr, 8192, -1000.0, 0.5), sr, "iq");
    let sp = measure::spectrum(
        &c,
        &Selection::default(),
        &WelchParams::default(),
        &no_progress,
    )
    .unwrap();
    assert_eq!(sp.f0, -4000.0);
    let pk = sp.peaks(1, None, None)[0];
    assert!((pk.freq + 1000.0).abs() < 0.1);
}

#[test]
fn g5_b4_params_propagate_and_manual_overrides() {
    let mut g = DocGraph::new();
    let s = Signal::new(
        sa_gen::shaped(&sa_gen::ShapedParams {
            constellation: sa_gen::Constellation::Qpsk,
            pulse: sa_gen::Pulse::rrc(0.35),
            sample_rate: 8000.0,
            carrier: 1800.0,
            baud: 600.0,
            len: 16_000,
            amp: 0.3,
            complex: false,
            seed: 1,
        }),
        8000.0,
        "q.wav",
    );
    let root = g.insert(
        None,
        OpRecord::new("open_wav", json!({})),
        s,
        SignalParams::default(),
        "q.wav",
    );
    // ADP result set as Br (source Adp), Measurement of Freq as carrier (Measured).
    {
        let n = g.get_mut(root).unwrap();
        n.params.baud_rate = Some(Param::new(600.01, ParamSource::Adp));
        n.params.carrier = Some(Param::new(1800.2, ParamSource::Measured));
    }
    let mut lp = Operation::new(OpKind::Lowpass);
    lp.params.cutoff_hz = Some(3000.0);
    let a = derive(&mut g, root, &lp, &no_progress).unwrap();
    let pa = g.get(a).unwrap().params;
    assert_eq!(pa.baud_rate, Some(Param::new(600.01, ParamSource::Adp)));
    assert_eq!(pa.carrier, Some(Param::new(1800.2, ParamSource::Measured)));
    // The user overrides Br manually on the parent: new derived documents get the manual value.
    g.get_mut(root).unwrap().params.baud_rate = Some(Param::new(600.0, ParamSource::Manual));
    let b = derive(
        &mut g,
        root,
        &Operation::new(OpKind::Envelope),
        &no_progress,
    )
    .unwrap();
    let pb = g.get(b).unwrap().params;
    assert_eq!(pb.baud_rate, Some(Param::new(600.0, ParamSource::Manual)));
    assert_eq!(pb.carrier, None, "an envelope has no carrier");
    // The earlier derived document keeps what it was derived with.
    assert_eq!(g.get(a).unwrap().params.baud_rate.unwrap().value, 600.01);
    // ACF keeps Br, drops the carrier; titles carry the provenance.
    let c = derive(&mut g, b, &Operation::new(OpKind::Acf), &no_progress).unwrap();
    let n = g.get(c).unwrap();
    assert_eq!(n.title, "q.wav ▸ Envelope ▸ ACF");
    assert_eq!(n.params.baud_rate.unwrap().source, ParamSource::Manual);
    // Errors keep the graph unchanged.
    let len = g.len();
    let e = derive(&mut g, root, &Operation::new(OpKind::Ccf), &no_progress).unwrap_err();
    assert!(matches!(e, OpError::Invalid(_)));
    assert_eq!(g.len(), len);
}

#[test]
fn measurement_of_freq_on_envelope_measures_clock() {
    // §13.2 chain: envelope document → Measurement of Freq on the clock line → Set as Br.
    let sr = 8000.0;
    let x = sa_gen::add_awgn(
        &sa_gen::shaped(&sa_gen::ShapedParams {
            constellation: sa_gen::Constellation::Qam16,
            pulse: sa_gen::Pulse::rrc(0.35),
            sample_rate: sr,
            carrier: 1336.0,
            baud: 1234.567,
            len: 40_000,
            amp: 0.3,
            complex: false,
            seed: 2,
        }),
        12.0,
        3,
    );
    let s = Signal::new(x, sr, "qam");
    let env = Operation::new(OpKind::Envelope)
        .apply(
            &s,
            &Selection::default().with_freq(400.0, 2300.0),
            &SignalParams::default(),
            &no_progress,
        )
        .unwrap();
    let m = measure::measure_freq(
        &env.signal,
        &Selection::default().with_freq(1200.0, 1270.0),
        &no_progress,
    )
    .unwrap();
    assert!(
        ((m.line.freq - 1234.567) / 1234.567).abs() < 1e-4,
        "{:?}",
        m.line
    );
    assert!(m.line.snr_db > 15.0);
}
