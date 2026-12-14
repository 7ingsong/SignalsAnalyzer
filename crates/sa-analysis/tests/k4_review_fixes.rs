//! K-4 review of the "confident wrong through real channels" fixes: plain-spectrum lines that
//! are no FSK pair (a residual carrier with a spur, the frame comb of periodic data) neither
//! withhold a PSK's confirmation nor halve its support.

mod k_common;

use k_common::*;
use sa_analysis::classify::{ClassifyResult, GUESS_CAP, SignalClass};
use sa_core::Samples;

fn samples(s: &sa_core::Signal) -> Vec<f32> {
    match &s.samples {
        Samples::Real(v) => v.to_vec(),
        Samples::Complex(_) => panic!("real expected"),
    }
}

fn no_fsk_tones(r: &ClassifyResult, what: &str) {
    for x in &r.ranked {
        assert!(
            !x.evidence
                .iter()
                .any(|e| e.starts_with("plain spectrum: two switching")),
            "{what}: {}: {:?}",
            x.label,
            x.evidence
        );
    }
    for x in r
        .ranked
        .iter()
        .filter(|x| matches!(x.class, SignalClass::Fsk2 | SignalClass::Mfsk))
    {
        assert!(x.confidence <= GUESS_CAP + 1e-9, "{what}: {}", summary(r));
    }
}

/// BPSK 1200 Bd at 1800 Hz with a residual carrier and a spur at 2400 Hz (Br/2 apart, the
/// spacing of an integer-index FSK's tones): two steady lines, no switching FSK pair.
#[test]
fn bpsk_with_residual_carrier_and_spur_has_no_fsk_tones() {
    let sr = 8000.0;
    let s = make(&[
        "bpsk", "--sr", "8000", "--freq", "1800", "--baud", "1200", "--pulse", "rrc", "--alpha",
        "0.35", "--dur", "6", "--snr", "25", "--seed", "7",
    ]);
    let mut v = samples(&s);
    let rms = (v.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / v.len() as f64).sqrt();
    for (i, x) in v.iter_mut().enumerate() {
        let t = i as f64 / sr;
        let add = 0.25 * rms * (2.0 * std::f64::consts::PI * 1800.0 * t).cos()
            + 0.25 * rms * (2.0 * std::f64::consts::PI * 2400.0 * t + 0.3).cos();
        *x += add as f32;
    }
    let r = auto(&real(v, sr));
    println!("{}", summary(&r));
    no_fsk_tones(&r, "carrier + spur");
}

/// An 8-PSK at 2400 Bd whose 256-symbol frames start with the same 80 symbols (a serial-tone
/// modem's probe, a 9.375 Hz line comb that contains every k·Br/2): no FSK tones.
#[test]
fn psk8_with_a_frame_comb_has_no_fsk_tones() {
    // 9600 Hz: 4 samples per symbol, a frame of 1024 samples; 1800 Hz is 192 carrier cycles
    // per frame, so a probe copied from another record keeps the carrier phase.
    let args = |seed: &'static str, dur: &'static str| {
        make(&[
            "psk", "--order", "8", "--sr", "9600", "--freq", "1800", "--baud", "2400", "--pulse",
            "rrc", "--alpha", "0.35", "--dur", dur, "--seed", seed,
        ])
    };
    let probe = samples(&args("11", "0.2"));
    let mut v = samples(&args("12", "8"));
    for frame in v.chunks_mut(1024) {
        let n = frame.len().min(320);
        frame[..n].copy_from_slice(&probe[..n]);
    }
    let r = auto(&noisy(&real(v, 9600.0), 25.0, 3));
    println!("{}", summary(&r));
    no_fsk_tones(&r, "frame comb");
    for x in r
        .ranked
        .iter()
        .filter(|x| !matches!(x.class, SignalClass::Psk | SignalClass::Unknown))
    {
        assert!(x.confidence <= GUESS_CAP + 1e-9, "{}", summary(&r));
    }
}
