//! K-1…K-4: the auto-classifier on synthetic signals with known parameters — one golden case
//! per class (class, Br, carrier, tones, n-Ary within tolerance) and the edge cases: noise
//! only, a CW in noise, two signals in the band, very short records, NaN samples, a silent
//! lead-in for the automatic segment, cancellation.

mod k_common;

use std::ops::ControlFlow;

use k_common::*;
use sa_analysis::OpError;
use sa_analysis::classify::{self, ClassifyParams, SignalClass};
use sa_core::{Samples, Selection, Signal};

fn close(v: Option<f64>, want: f64, tol: f64) -> bool {
    v.is_some_and(|v| (v - want).abs() <= tol)
}

#[test]
fn noise_only_is_noise_or_unknown_with_low_confidence() {
    for (sr, complex) in [(8000.0, false), (48000.0, true)] {
        let mut args = vec!["noise", "--sr", if sr > 10000.0 { "48000" } else { "8000" }];
        args.extend(["--dur", "5", "--amp", "0.3"]);
        if complex {
            args.push("--complex");
        }
        let r = auto(&make(&args));
        assert!(
            matches!(
                r.class,
                SignalClass::Noise | SignalClass::NoiseLike | SignalClass::Unknown
            ),
            "{}",
            summary(&r)
        );
        assert!(r.params.br.is_none(), "{}", summary(&r));
    }
}

#[test]
fn cw_in_noise() {
    // A tone at 1 kHz, 10 dB over the full-band noise (≈ 40 dB in its bin).
    let s = make(&[
        "tone", "--sr", "8000", "--dur", "5", "--freq", "1000", "--snr", "10",
    ]);
    let r = auto(&s);
    expect_class(&r, SignalClass::Cw, "CW");
    assert!(close(r.params.carrier, 1000.0, 1.0), "{}", summary(&r));
    assert!(r.confidence >= 0.6, "{}", summary(&r));
    // Weak CW: 0 dB full band.
    let s = make(&[
        "tone", "--sr", "8000", "--dur", "5", "--freq", "1000", "--snr", "0",
    ]);
    expect_class(&auto(&s), SignalClass::Cw, "weak CW");
}

#[test]
fn bpsk_qpsk_psk8() {
    for (order, label, sr, br, fc) in [
        ("2", "BPSK", "8000", 1200.0, 1800.0),
        ("4", "QPSK", "8000", 1200.0, 1800.0),
        ("8", "PSK-8", "11025", 2400.0, 1800.0),
    ] {
        let b = br.to_string();
        let s = make(&[
            "psk", "--order", order, "--sr", sr, "--dur", "10", "--freq", "1800", "--baud", &b,
            "--pulse", "rrc", "--snr", "25",
        ]);
        let r = auto(&s);
        expect_class(&r, SignalClass::Psk, label);
        assert_eq!(r.label, label, "{}", summary(&r));
        assert!(
            close(r.params.br, br, 0.002 * br),
            "{label}: {}",
            summary(&r)
        );
        assert!(close(r.params.carrier, fc, 1.0), "{label}: {}", summary(&r));
        assert_eq!(r.params.n_ary, order.parse().ok(), "{}", summary(&r));
        assert!(r.confidence >= 0.5, "{label}: {}", summary(&r));
    }
}

#[test]
fn qam16() {
    let s = make(&[
        "qam", "--order", "16", "--sr", "8000", "--dur", "10", "--freq", "1800", "--baud", "1200",
        "--pulse", "rrc", "--snr", "30",
    ]);
    let r = auto(&s);
    expect_class(&r, SignalClass::Qam, "QAM-16");
    assert!(close(r.params.br, 1200.0, 2.4), "{}", summary(&r));
}

#[test]
fn msk_and_gmsk() {
    for kind in ["msk", "gmsk"] {
        let s = make(&[
            kind, "--sr", "11025", "--dur", "10", "--freq", "1800", "--baud", "1200", "--bt",
            "0.3", "--snr", "20",
        ]);
        let r = auto(&s);
        expect_class(&r, SignalClass::Msk, kind);
        assert!(close(r.params.br, 1200.0, 2.4), "{kind}: {}", summary(&r));
        assert!(
            close(r.params.carrier, 1800.0, 3.0),
            "{kind}: {}",
            summary(&r)
        );
    }
}

#[test]
fn fsk2() {
    let s = make(&[
        "fsk", "--levels", "2", "--sr", "11025", "--dur", "10", "--freq", "1800", "--baud", "75",
        "--shift", "170", "--snr", "15",
    ]);
    let r = auto(&s);
    expect_class(&r, SignalClass::Fsk2, "FSK-2 75/170");
    assert!(close(r.params.br, 75.0, 0.15), "{}", summary(&r));
    assert!(close(r.params.shift_hz, 170.0, 5.0), "{}", summary(&r));
    assert_eq!(r.params.tone_count, Some(2));
    let t = &r.params.tones;
    assert!(
        close(t.first().copied(), 1715.0, 3.0) && close(t.last().copied(), 1885.0, 3.0),
        "{}",
        summary(&r)
    );
    assert!(r.confidence >= 0.6, "{}", summary(&r));
}

#[test]
fn mfsk8() {
    let s = make(&[
        "fsk", "--levels", "8", "--sr", "11025", "--dur", "10", "--freq", "1800", "--baud", "125",
        "--shift", "250", "--snr", "20",
    ]);
    let r = auto(&s);
    expect_class(&r, SignalClass::Mfsk, "MFSK-8");
    assert_eq!(r.params.tone_count, Some(8), "{}", summary(&r));
    assert!(close(r.params.spacing_hz, 250.0, 2.0), "{}", summary(&r));
    assert!(close(r.params.br, 125.0, 0.25), "{}", summary(&r));
    assert_eq!(r.label, "MFSK-8");
}

#[test]
fn cp_ofdm() {
    let s = make(&[
        "ofdm", "--preset", "test2", "--sr", "8000", "--dur", "10", "--snr", "20",
    ]);
    let r = auto(&s);
    expect_class(&r, SignalClass::Ofdm, "OFDM test2");
    let o = r.params.ofdm.expect("OFDM parameters");
    // test2: 30 channels π/4-DQPSK, Shift 80, Br 66.66 at Fd 6400 (LU 80, LG 16).
    assert!((o.spacing_hz - 80.0).abs() < 0.5, "{}", summary(&r));
    assert!((o.symbol_rate - 66.6667).abs() < 0.1, "{}", summary(&r));
    assert!(
        o.channels.is_some_and(|n| (28..=32).contains(&n)),
        "{}",
        summary(&r)
    );
    assert!(r.confidence >= 0.6, "{}", summary(&r));
}

#[test]
fn pseudo_ofdm_is_multitone() {
    let s = make(&[
        "pseudo-ofdm",
        "--sr",
        "8000",
        "--dur",
        "10",
        "--freq",
        "1000",
        "--shift",
        "31.25",
        "--baud",
        "15.625",
        "--tones",
        "32",
        "--snr",
        "25",
    ]);
    let r = auto(&s);
    expect_class(&r, SignalClass::Multitone, "pseudo-OFDM");
}

#[test]
fn analog_voice_and_am() {
    let v = noisy(&real(voice_like(8000.0, 10.0, 5), 8000.0), 25.0, 6);
    let r = auto(&v);
    expect_class(&r, SignalClass::Analog, "voice");
    assert!(r.confidence <= 0.6, "{}", summary(&r));
    let a = noisy(&real(am(8000.0, 10.0, 1500.0, 3), 8000.0), 25.0, 4);
    let r = auto(&a);
    expect_class(&r, SignalClass::Analog, "AM");
    assert!(close(r.params.carrier, 1500.0, 2.0), "{}", summary(&r));
}

#[test]
fn radar_chirps_and_pulses() {
    let s = noisy(
        &real(lfm(11025.0, 10.0, 500.0, 4500.0, 0.04, 0.5), 11025.0),
        10.0,
        7,
    );
    let r = auto(&s);
    expect_class(&r, SignalClass::Pulsed, "LFM");
    let s = noisy(
        &real(pulses(11025.0, 10.0, 2000.0, 150.0, 0.0005, 0.5), 11025.0),
        10.0,
        8,
    );
    let r = auto(&s);
    expect_class(&r, SignalClass::Pulsed, "pulses");
    assert!(close(r.params.prf_hz, 150.0, 0.5), "{}", summary(&r));
}

#[test]
fn band_noise_is_noise_like() {
    let s = noisy(
        &real(band_noise(8000.0, 10.0, 400.0, 3000.0, 0.3, 9), 8000.0),
        20.0,
        10,
    );
    let r = auto(&s);
    expect_class(&r, SignalClass::NoiseLike, "band noise");
    assert!(r.confidence <= 0.55, "{}", summary(&r));
}

#[test]
fn two_signals_auto_band_takes_the_stronger() {
    // FSK-2 at 1000 Hz (strong) and QPSK at 3000 Hz, 10 dB weaker.
    let a = make(&[
        "fsk", "--levels", "2", "--sr", "11025", "--dur", "8", "--freq", "1000", "--baud", "75",
        "--shift", "170", "--amp", "0.5",
    ]);
    let b = make(&[
        "psk", "--order", "4", "--sr", "11025", "--dur", "8", "--freq", "3500", "--baud", "600",
        "--pulse", "rrc", "--amp", "0.16",
    ]);
    let sum: Vec<f32> = a
        .samples
        .as_real()
        .unwrap()
        .iter()
        .zip(b.samples.as_real().unwrap())
        .map(|(x, y)| x + y)
        .collect();
    let s = noisy(&real(sum, 11025.0), 20.0, 11);
    let r = auto(&s);
    let band = r.selection.band;
    assert!(r.selection.band_auto);
    assert!(
        band.0 > 500.0 && band.1 < 2000.0,
        "{band:?}: {}",
        summary(&r)
    );
    expect_class(&r, SignalClass::Fsk2, "FSK-2 of the two");
    // The weaker one with its band given.
    let r = in_band(&s, 3000.0, 4000.0);
    expect_class(&r, SignalClass::Psk, "QPSK in its band");
}

#[test]
fn short_records() {
    // 0.05 s of QPSK: classified without a panic, low confidence or unknown.
    let s = make(&[
        "psk", "--order", "4", "--sr", "8000", "--dur", "0.05", "--freq", "1800", "--baud", "1200",
        "--pulse", "rrc", "--snr", "25",
    ]);
    let r = auto(&s);
    assert!(r.confidence <= 0.6, "{}", summary(&r));
    assert!(!r.warnings.is_empty(), "{}", summary(&r));
    // Fewer than 256 samples: an error, not a panic.
    let tiny = real(vec![0.1; 100], 8000.0);
    let e = classify::classify(
        &tiny,
        &Selection::default(),
        &ClassifyParams::default(),
        &sa_dsp::no_progress,
    );
    assert!(matches!(e, Err(OpError::Invalid(_))));
}

#[test]
fn nan_samples_count_as_zero() {
    let s = make(&[
        "fsk", "--levels", "2", "--sr", "11025", "--dur", "8", "--freq", "1800", "--baud", "75",
        "--shift", "170", "--snr", "15",
    ]);
    let mut v = s.samples.as_real().unwrap().to_vec();
    for i in (1000..v.len()).step_by(9973) {
        v[i] = f32::NAN;
    }
    v[5] = f32::INFINITY;
    let r = auto(&real(v, 11025.0));
    expect_class(&r, SignalClass::Fsk2, "FSK-2 with NaN");
    assert!(r.features.nonfinite > 0);
    assert!(r.warnings.iter().any(|w| w.contains("non-finite")));
    // All NaN: an error.
    let bad = real(vec![f32::NAN; 4000], 8000.0);
    assert!(
        classify::classify(
            &bad,
            &Selection::default().with_time(0, 4000),
            &ClassifyParams::default(),
            &sa_dsp::no_progress
        )
        .is_err()
    );
}

#[test]
fn silent_lead_in_is_skipped() {
    // 12 s of silence (weak noise), then 20 s of BPSK.
    let sr = 8000.0;
    let sig = make(&[
        "psk", "--order", "2", "--sr", "8000", "--dur", "20", "--freq", "1800", "--baud", "600",
        "--pulse", "rrc",
    ]);
    let mut v = vec![0.0f32; (12.0 * sr) as usize];
    v.extend_from_slice(sig.samples.as_real().unwrap());
    let s = noisy(&real(v, sr), 30.0, 12);
    let r = auto(&s);
    assert!(r.selection.segment_auto);
    assert!(
        r.selection.time_s.0 >= 11.5,
        "segment {:?}: {}",
        r.selection.time_s,
        summary(&r)
    );
    expect_class(&r, SignalClass::Psk, "BPSK after silence");
    // Explicit markers win.
    let r = classify::classify(
        &s,
        &Selection::default()
            .with_time(0, 8000)
            .with_freq(1000.0, 2600.0),
        &ClassifyParams::default(),
        &sa_dsp::no_progress,
    )
    .unwrap();
    assert_eq!(r.selection.range, (0, 8000));
    assert_eq!(r.selection.band, (1000.0, 2600.0));
    assert!(!r.selection.band_auto && !r.selection.segment_auto);
}

#[test]
fn iq_signal() {
    let s = make(&[
        "psk",
        "--order",
        "4",
        "--sr",
        "48000",
        "--dur",
        "5",
        "--freq",
        "-3000",
        "--baud",
        "9600",
        "--pulse",
        "rrc",
        "--snr",
        "25",
        "--complex",
    ]);
    let r = auto(&s);
    expect_class(&r, SignalClass::Psk, "I/Q QPSK");
    assert!(close(r.params.carrier, -3000.0, 2.0), "{}", summary(&r));
}

#[test]
fn cancellation() {
    let s = make(&[
        "psk", "--order", "4", "--sr", "8000", "--dur", "5", "--freq", "1800", "--baud", "1200",
        "--pulse", "rrc", "--snr", "25",
    ]);
    for at in [0.0f32, 0.2, 0.5] {
        let stop = |f: f32| {
            if f >= at {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        };
        let r = classify::classify(&s, &Selection::default(), &ClassifyParams::default(), &stop);
        assert!(matches!(r, Err(OpError::Cancelled)), "stop at {at}");
    }
}

#[test]
fn result_serializes_with_features() {
    let s = make(&[
        "tone", "--sr", "8000", "--dur", "2", "--freq", "1000", "--snr", "20",
    ]);
    let r = auto(&s);
    let v = serde_json::to_value(&r).unwrap();
    assert!(v["features"]["kurtosis"].is_number());
    assert!(v["ranked"].as_array().is_some_and(|a| !a.is_empty()));
    assert_eq!(v["class"], "cw");
    let _ = Signal::new(Samples::Real(vec![0.0f32; 4].into()), 1.0, "x");
}
