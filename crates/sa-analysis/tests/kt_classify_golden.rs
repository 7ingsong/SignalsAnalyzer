//! Tester, K-1 / K-4 golden cases: generated signals of every family the classifier claims,
//! at rates and SNRs the developer's cases do not cover, with the measured parameters checked
//! against the ground truth (Br ≤ 0.01 %, OFDM symbol rate ≤ 0.001 %, carrier / tones within
//! a fraction of a hertz) and the K-4 rule that a wrong answer is never confident.

mod k_common;

use k_common::*;
use sa_analysis::classify::{ClassifyResult, GUESS_CAP, SignalClass};

fn cls(spec: &str) -> ClassifyResult {
    let a: Vec<&str> = spec.split_whitespace().collect();
    auto(&make(&a))
}

fn rel(v: Option<f64>, want: f64) -> f64 {
    v.map_or(f64::INFINITY, |v| (v - want).abs() / want.abs())
}

fn abs(v: Option<f64>, want: f64) -> f64 {
    v.map_or(f64::INFINITY, |v| (v - want).abs())
}

/// PSK at several SNRs, rates and off-grid carriers: Br within 0.01 %, carrier within 0.5 Hz
/// (1 Hz at 48 kHz), n-Ary.
#[test]
fn psk_parameters_at_several_snrs() {
    for (spec, n, br, fc) in [
        (
            "psk --order 2 --sr 8000 --dur 10 --freq 1800 --baud 1200 --pulse rrc --snr 10",
            2,
            1200.0,
            1800.0,
        ),
        (
            "psk --order 4 --sr 8000 --dur 10 --freq 1800 --baud 600 --pulse rrc --snr 10",
            4,
            600.0,
            1800.0,
        ),
        (
            "psk --order 4 --sr 9600 --dur 10 --freq 1717 --baud 1800 --pulse rrc --snr 20",
            4,
            1800.0,
            1717.0,
        ),
        (
            "psk --order 4 --sr 48000 --dur 6 --freq 9000 --baud 4800 --pulse rrc --snr 20",
            4,
            4800.0,
            9000.0,
        ),
    ] {
        let r = cls(spec);
        expect_class(&r, SignalClass::Psk, spec);
        assert_eq!(r.params.n_ary, Some(n), "{spec}: {}", summary(&r));
        let e = rel(r.params.br, br);
        println!("{spec}: Br error {:.5} %", 100.0 * e);
        assert!(e <= 1e-4, "{spec}: Br {:?}: {}", r.params.br, summary(&r));
        assert!(
            abs(r.params.carrier, fc) <= 1.0,
            "{spec}: Fc {:?}",
            r.params.carrier
        );
        assert!(r.confidence > GUESS_CAP, "{spec}: {}", summary(&r));
    }
}

/// QAM-64 at a high SNR: QAM with Br within 0.01 % and the carrier.
#[test]
fn qam64() {
    let spec = "qam --order 64 --sr 8000 --dur 10 --freq 1800 --baud 1200 --pulse rrc --snr 35";
    let r = cls(spec);
    expect_class(&r, SignalClass::Qam, spec);
    assert!(rel(r.params.br, 1200.0) <= 1e-4, "{}", summary(&r));
    assert!(abs(r.params.carrier, 1800.0) <= 0.5, "{}", summary(&r));
}

/// MSK, GMSK and GFSK (h ½) at 8 kHz, 48 kHz and 1 MS/s I/Q: MSK with h within 0.01 of ½,
/// Br within 0.01 %, carrier within 1 Hz (10 Hz at 1 MS/s).
#[test]
fn msk_family_parameters() {
    for (spec, br, fc, ftol) in [
        (
            "msk --sr 8000 --dur 10 --freq 1500 --baud 600 --snr 15",
            600.0,
            1500.0,
            1.0,
        ),
        (
            "gmsk --sr 48000 --dur 6 --freq 6000 --baud 4800 --bt 0.3 --snr 20",
            4800.0,
            6000.0,
            1.0,
        ),
        (
            "gfsk --sr 48000 --dur 5 --freq 6000 --baud 4800 --h 0.5 --bt 0.5 --snr 25",
            4800.0,
            6000.0,
            1.0,
        ),
        (
            "msk --sr 1000000 --dur 0.5 --freq 100000 --baud 50000 --snr 20 --complex",
            50000.0,
            100000.0,
            10.0,
        ),
    ] {
        let r = cls(spec);
        expect_class(&r, SignalClass::Msk, spec);
        assert!(abs(r.params.h, 0.5) <= 0.01, "{spec}: {}", summary(&r));
        let e = rel(r.params.br, br);
        println!("{spec}: Br error {:.5} %", 100.0 * e);
        assert!(e <= 1e-4, "{spec}: {}", summary(&r));
        assert!(abs(r.params.carrier, fc) <= ftol, "{spec}: {}", summary(&r));
        assert!(r.confidence > GUESS_CAP, "{spec}: {}", summary(&r));
    }
}

/// Continuous-phase FSK-2 at the two sides of the MSK h rule: h = ½ is MSK, h = 0.7 is FSK-2
/// (shift within 1 Hz, Br within 0.01 %).
#[test]
fn fsk2_on_both_sides_of_the_msk_rule() {
    let r = cls("fsk --levels 2 --sr 11025 --dur 10 --freq 1800 --baud 100 --shift 50 --snr 20");
    expect_class(&r, SignalClass::Msk, "FSK-2 h ½");
    let r = cls("fsk --levels 2 --sr 11025 --dur 10 --freq 1800 --baud 100 --shift 70 --snr 20");
    expect_class(&r, SignalClass::Fsk2, "FSK-2 h 0.7");
    assert!(abs(r.params.shift_hz, 70.0) <= 1.0, "{}", summary(&r));
    assert!(rel(r.params.br, 100.0) <= 1e-4, "{}", summary(&r));
    assert!(abs(r.params.h, 0.7) <= 0.02, "{}", summary(&r));
    // A wide shift at 8 kHz, 10 dB.
    let r = cls("fsk --levels 2 --sr 8000 --dur 10 --freq 1500 --baud 50 --shift 450 --snr 10");
    expect_class(&r, SignalClass::Fsk2, "FSK-2 50/450");
    assert!(abs(r.params.shift_hz, 450.0) <= 1.0, "{}", summary(&r));
    assert!(rel(r.params.br, 50.0) <= 1e-4, "{}", summary(&r));
}

/// MFSK-4 / 16 / 32: the tone count, the spacing within 0.5 %, Br within 0.01 %.
#[test]
fn mfsk_counts_and_spacing() {
    for (spec, n, sp, br) in [
        (
            "fsk --levels 4 --sr 8000 --dur 10 --freq 1500 --baud 100 --shift 200 --snr 15",
            4,
            200.0,
            100.0,
        ),
        (
            "fsk --levels 16 --sr 11025 --dur 10 --freq 1800 --baud 31.25 --shift 62.5 --snr 20",
            16,
            62.5,
            31.25,
        ),
        (
            "fsk --levels 32 --sr 8000 --dur 10 --freq 2000 --baud 31.25 --shift 31.25 --snr 25",
            32,
            31.25,
            31.25,
        ),
    ] {
        let r = cls(spec);
        expect_class(&r, SignalClass::Mfsk, spec);
        assert_eq!(r.label, format!("MFSK-{n}"), "{spec}");
        assert_eq!(r.params.tone_count, Some(n), "{spec}: {}", summary(&r));
        assert!(
            rel(r.params.spacing_hz, sp) <= 5e-3,
            "{spec}: {}",
            summary(&r)
        );
        let e = rel(r.params.br, br);
        println!("{spec}: Br error {:.5} %", 100.0 * e);
        assert!(e <= 1e-4, "{spec}: {}", summary(&r));
    }
}

/// DRM-like CP-OFDM at 12 kHz, 15 dB: Δf 41.667 Hz, symbol rate 37.5 Bd within 0.001 %,
/// LU 288 / LG 32.
#[test]
fn ofdm_drm_numerology() {
    let r = cls("ofdm --preset drm --sr 12000 --dur 10 --snr 15");
    expect_class(&r, SignalClass::Ofdm, "DRM");
    let o = r.params.ofdm.expect("OFDM parameters");
    let e = (o.symbol_rate - 37.5).abs() / 37.5;
    println!("DRM: symbol rate error {:.6} %", 100.0 * e);
    assert!(e <= 1e-5, "{}", summary(&r));
    assert!(
        (o.spacing_hz - 12000.0 / 288.0).abs() < 1e-3,
        "{}",
        summary(&r)
    );
    assert_eq!((o.lu, o.lg), (288, 32), "{}", summary(&r));
}

/// CW at 96 kHz (carrier within 0.1 Hz); noise only at 96 kHz real and 22050 Hz I/Q.
#[test]
fn cw_and_noise_at_other_rates() {
    let r = cls("tone --sr 96000 --dur 3 --freq 12345 --snr 10");
    expect_class(&r, SignalClass::Cw, "CW 96 kHz");
    assert!(abs(r.params.carrier, 12345.0) <= 0.1, "{}", summary(&r));
    for spec in [
        "noise --sr 96000 --dur 3 --seed 5",
        "noise --sr 22050 --dur 5 --complex --seed 6",
    ] {
        let r = cls(spec);
        assert!(
            matches!(r.class, SignalClass::Noise | SignalClass::Unknown),
            "{spec}: {}",
            summary(&r)
        );
        for x in r
            .ranked
            .iter()
            .filter(|x| !matches!(x.class, SignalClass::Noise | SignalClass::Unknown))
        {
            assert!(x.confidence <= GUESS_CAP, "{spec}: {}", summary(&r));
        }
    }
}

/// K-4: π/4-DQPSK and rect-pulse OQPSK are PSKs; whatever the answer, a wrong one is not
/// confident.
#[test]
fn pi4_dqpsk_and_rect_oqpsk_are_not_confidently_wrong() {
    let mut bad = Vec::new();
    for spec in [
        "pi4-dqpsk --sr 8000 --dur 10 --freq 1800 --baud 1200 --snr 20",
        "pi4-dqpsk --sr 11025 --dur 10 --freq 1800 --baud 600 --snr 20",
        "pi4-dqpsk --sr 8000 --dur 10 --freq 1800 --baud 1200 --pulse rrc --snr 20",
        "psk --order 4 --sr 8000 --dur 10 --freq 1800 --baud 1200 --pulse rect --snr 25 --oqpsk",
    ] {
        let r = cls(spec);
        let ok = matches!(
            r.class,
            SignalClass::Psk | SignalClass::Msk | SignalClass::Unknown
        ) || r.confidence <= GUESS_CAP + 1e-9;
        if !ok {
            bad.push(format!("{spec}: {}", summary(&r)));
        }
    }
    assert!(
        bad.is_empty(),
        "confident wrong answers:\n{}",
        bad.join("\n")
    );
}

/// K-1: OQPSK (RRC) is reported as "MSK/OQPSK-like" where it cannot be told from MSK — not
/// as a plain MSK/GMSK, and not with a confident other class.
#[test]
fn oqpsk_is_labelled_msk_oqpsk_like() {
    let mut bad = Vec::new();
    for spec in [
        "psk --order 4 --sr 8000 --dur 10 --freq 1800 --baud 600 --pulse rrc --snr 25 --oqpsk",
        "psk --order 4 --sr 11025 --dur 10 --freq 1800 --baud 1200 --pulse rrc --snr 20 --oqpsk",
    ] {
        let r = cls(spec);
        if r.label != "MSK/OQPSK-like" {
            bad.push(format!("{spec}: {}", summary(&r)));
        }
    }
    assert!(
        bad.is_empty(),
        "OQPSK not labelled MSK/OQPSK-like:\n{}",
        bad.join("\n")
    );
}

/// The ranked list: "unknown" leads only when every class is below 0.3, so no class listed
/// after it shows a higher (rounded) confidence.
#[test]
fn unknown_lead_is_consistent_with_the_list() {
    let r = cls(
        "psk --order 4 --sr 8000 --dur 10 --freq 1800 --baud 1200 --pulse rrc --snr 20 --oqpsk",
    );
    if r.class == SignalClass::Unknown {
        for x in r.ranked.iter().skip(1) {
            assert!(
                x.confidence <= r.confidence,
                "'unknown' ({:.3}) is above {} ({:.3}): {}",
                r.confidence,
                x.label,
                x.confidence,
                summary(&r)
            );
            assert!(
                x.confidence < sa_analysis::classify::UNKNOWN_BELOW,
                "'unknown' leads but {} shows {:.3} ≥ 0.3: {}",
                x.label,
                x.confidence,
                summary(&r)
            );
        }
    }
}

/// C4FM (4-FSK, ±600 / ±1800 Hz, 4800 Bd) on a real carrier: MFSK-4, Br within 0.01 %.
#[test]
fn c4fm_is_mfsk4() {
    let r = cls("c4fm --sr 48000 --dur 5 --freq 6000 --snr 25");
    expect_class(&r, SignalClass::Mfsk, "C4FM");
    assert_eq!(r.params.tone_count, Some(4), "{}", summary(&r));
    assert!(rel(r.params.br, 4800.0) <= 1e-4, "{}", summary(&r));
}

/// K-2: a signal centred at 0 Hz in an I/Q record gets a band around 0 Hz (both halves), as
/// QPSK at 0 Hz does.
#[test]
fn iq_signal_at_dc_gets_both_halves_of_its_band() {
    let r =
        cls("psk --order 4 --sr 48000 --dur 5 --freq 0 --baud 4800 --pulse rrc --snr 20 --complex");
    let (lo, hi) = r.selection.band;
    assert!(
        lo < -2000.0 && hi > 2000.0,
        "QPSK at DC: band {lo:.0}–{hi:.0}"
    );
    expect_class(&r, SignalClass::Psk, "I/Q QPSK at DC");
    let mut bad = Vec::new();
    for seed in [1, 2] {
        let spec = format!("c4fm --sr 48000 --dur 5 --freq 0 --snr 25 --complex --seed {seed}");
        let r = cls(&spec);
        let (lo, hi) = r.selection.band;
        // C4FM's outer tones are at ±1800 Hz.
        if !(lo < -1800.0 && hi > 1800.0) {
            bad.push(format!("{spec}: band {lo:.0}–{hi:.0}: {}", summary(&r)));
        }
    }
    assert!(
        bad.is_empty(),
        "the automatic band misses half the signal:\n{}",
        bad.join("\n")
    );
}
