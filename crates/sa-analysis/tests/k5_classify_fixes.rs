//! K-4 fixes found in the review before K-5 (GitHub #10 stage 2): X^N carriers off the band
//! centre that are teeth of an FM comb are no PSK carriers (C4FM at 24 kHz was a confident
//! QPSK, an MFSK-4 with h = ½ at 0 dB a confident BPSK), the π/4 line pair is π/4-DQPSK (at
//! 0 dB it was a confident QAM), and an MFSK-3 grid with h ≥ 1 is no PSK hump with its
//! shoulders (it read as "unknown" when X^N's line fell near its middle tone). The offset
//! alone demotes no PSK (multipath and low-Br PSK keep their answers).
//!
//! K-4's main rule throughout: a wrong answer is never confident (> 0.45).

mod k_common;

use k_common::*;
use sa_analysis::classify::{ClassifyResult, GUESS_CAP, SignalClass};
use sa_core::{Samples, Signal};

fn cls(spec: &str) -> ClassifyResult {
    let a: Vec<&str> = spec.split_whitespace().collect();
    auto(&make(&a))
}

fn rel(v: Option<f64>, want: f64) -> f64 {
    v.map_or(f64::INFINITY, |v| (v - want).abs() / want.abs())
}

/// Every listed class (and so a wrong top answer) is at or below the guess cap.
fn no_confident(r: &ClassifyResult, wrong: &[SignalClass], what: &str) {
    for x in r.ranked.iter().filter(|x| wrong.contains(&x.class)) {
        assert!(
            x.confidence <= GUESS_CAP + 1e-9,
            "{what}: confident wrong {} {:.2}: {}",
            x.label,
            x.confidence,
            summary(r)
        );
    }
}

/// C4FM at 24 kHz (5000 Hz, 8 and 15 dB, seeds 9 and 10) was a confident QPSK (0.65): AOF's
/// shortest block (8 samples) spans more than a symbol at 5 samples per symbol, so it found
/// one tone, and X⁴ has the lines `4·Fc ± Br/2` of the ±π/4 / ±3π/4 phase steps — a
/// "carrier" at 5000 + 600 Hz, Br/8 off the centre. Now that line confirms no PSK, and the
/// X⁴ comb with a constant envelope is an MFSK-4 guess with the C4FM tones (±600 / ±1800 Hz).
#[test]
fn c4fm_24k_is_no_confident_qpsk() {
    for snr in [8, 15] {
        for seed in [9, 10] {
            let spec = format!("c4fm --sr 24000 --dur 6 --freq 5000 --snr {snr} --seed {seed}");
            let r = cls(&spec);
            println!("{spec}: {}", summary(&r));
            use SignalClass::*;
            no_confident(&r, &[Psk, Qam, Msk, Fsk2, Cw, Ofdm, Multitone], &spec);
            assert!(
                matches!(r.class, Mfsk | Unknown) || r.confidence <= GUESS_CAP,
                "{spec}: {}",
                summary(&r)
            );
            let m = r.ranked.iter().find(|x| x.class == Mfsk);
            assert!(
                m.is_some_and(|m| m.label == "MFSK-4"),
                "{spec}: no MFSK-4 alternative: {}",
                summary(&r)
            );
            if r.class == Mfsk {
                assert_eq!(r.params.tone_count, Some(4), "{spec}: {}", summary(&r));
                assert!(
                    rel(r.params.spacing_hz, 1200.0) <= 0.01,
                    "{spec}: {}",
                    summary(&r)
                );
                // From X^N's line Br/8 off (not the coarse centre): within 0.002·Br.
                assert!(
                    r.params
                        .carrier
                        .is_some_and(|c| (c - 5000.0).abs() <= 0.002 * 4800.0),
                    "{spec}: {}",
                    summary(&r)
                );
            }
        }
    }
}

/// The C4FM golden case at 48 kHz stays a confirmed MFSK-4 with Br within 0.01 %.
#[test]
fn c4fm_48k_stays_mfsk4() {
    let r = cls("c4fm --sr 48000 --dur 5 --freq 6000 --snr 25");
    expect_class(&r, SignalClass::Mfsk, "C4FM 48 kHz");
    assert_eq!(r.params.tone_count, Some(4), "{}", summary(&r));
    assert!(r.confidence > GUESS_CAP, "{}", summary(&r));
    assert!(rel(r.params.br, 4800.0) <= 1e-4, "{}", summary(&r));
}

/// π/4-DQPSK RRC 0.35 at 16 kHz, 3000 Hz, 2400 Bd, 0–4 dB (seed 7) was a confident QAM (0.60
/// at 0 dB, in-band SNR 4.4 dB): X⁴'s weak line at 3300 Hz (Br/8 off, the π/4 rotation) read
/// as "probably QAM". The line pair `4·Fc ± Br/2` (the sideline towards the centre as strong
/// as the line) is no QAM evidence, and with the hump's steep edges Br/8 from the line it
/// names π/4-DQPSK, with the carrier Br/8 from the line.
#[test]
fn pi4_dqpsk_low_snr_is_no_qam() {
    for snr in 0..=4 {
        let spec = format!(
            "pi4-dqpsk --pulse rrc --alpha 0.35 --sr 16000 --dur 6 --freq 3000 --baud 2400 \
             --snr {snr} --seed 7"
        );
        let r = cls(&spec);
        println!("{spec}: {}", summary(&r));
        use SignalClass::*;
        no_confident(&r, &[Qam, Msk, Fsk2, Mfsk, Cw, Ofdm, Multitone], &spec);
        assert!(
            r.ranked.iter().all(|x| x.class != Qam),
            "{spec}: QAM listed: {}",
            summary(&r)
        );
        expect_class(&r, Psk, &spec);
        assert_eq!(r.label, "π/4-DQPSK", "{spec}: {}", summary(&r));
        // The carrier is the X⁴ line moved Br/8 (300 Hz) towards the centre: within 0.002·Br.
        assert!(
            r.params
                .carrier
                .is_some_and(|c| (c - 3000.0).abs() <= 0.002 * 2400.0),
            "{spec}: {}",
            summary(&r)
        );
    }
}

/// The π/4-DQPSK carrier is X⁴'s line moved Br/8 towards the hump, within 0.002·Br; the
/// label needs the hump's channel-robust carrier (steep edges or sinc nulls) Br/8 from the
/// line. RRC 0.2 at 48 kHz (15 dB). Through the generator's multipath (25 dB; it read QPSK
/// 0.65 with the carrier Br/8 off) the edges are firm but the envelope is multipath-like, as
/// for a QPSK through a notch at a band edge: a QPSK guess with the carrier on the line whose
/// evidence names the π/4-DQPSK carrier. A rect π/4-DQPSK at 8000 Hz, 2400 Bd, 25 dB (seed
/// 84), whose hump has neither, gives no confident answer (its carrier was 55 Hz off).
#[test]
fn pi4_dqpsk_carrier_from_the_line() {
    let spec = "pi4-dqpsk --pulse rrc --alpha 0.2 --sr 48000 --freq 4406 --baud 1200 --dur 5 \
                --snr 15 --seed 39";
    let r = cls(spec);
    println!("{spec}: {}", summary(&r));
    assert_eq!(r.label, "π/4-DQPSK", "{spec}: {}", summary(&r));
    let br = r.params.br.unwrap();
    assert!(
        r.params
            .carrier
            .is_some_and(|c| (c - 4406.0).abs() <= 0.002 * br),
        "{spec}: {}",
        summary(&r)
    );
    let spec = "pi4-dqpsk --pulse rrc --alpha 0.2 --sr 16000 --freq 4972 --baud 1200 --dur 5 \
                --snr 25 --seed 26 --multipath";
    let r = cls(spec);
    println!("{spec}: {}", summary(&r));
    assert!(r.confidence <= GUESS_CAP + 1e-9, "{spec}: {}", summary(&r));
    let ok = if r.label == "π/4-DQPSK" {
        r.params
            .carrier
            .is_some_and(|c| (c - 4972.0).abs() <= 0.002 * 1200.0)
    } else {
        r.ranked[0]
            .evidence
            .iter()
            .any(|e| e.contains("π/4-DQPSK (carrier 497"))
    };
    assert!(ok, "{spec}: {} {:?}", summary(&r), r.ranked[0].evidence);
    let spec = "pi4-dqpsk --pulse rect --alpha 0.5 --sr 8000 --dur 5 --freq 2411 --baud 2400 \
                --snr 25 --seed 84";
    let r = cls(spec);
    println!("{spec}: {}", summary(&r));
    assert!(
        r.confidence <= GUESS_CAP
            || r.params
                .carrier
                .is_some_and(|c| (c - 2411.0).abs() <= 0.002 * 2400.0),
        "{}",
        summary(&r)
    );
}

/// `y[n] = x[n] + Σ g·x[n−d]` over the taps `(d, g)`: an echo one sample late tilts the
/// band, an echo about a symbol long ripples it.
fn fir(s: &Signal, taps: &[(usize, f64)]) -> Signal {
    let Samples::Real(x) = &s.samples else {
        panic!("real samples expected")
    };
    let y: Vec<f32> = (0..x.len())
        .map(|n| {
            let mut v = f64::from(x[n]);
            for &(d, g) in taps {
                if n >= d {
                    v += g * f64::from(x[n - d]);
                }
            }
            v as f32
        })
        .collect();
    real(y, s.info.sample_rate)
}

/// A QPSK through a tilted channel (an echo one sample late, plus a later one) whose X⁴ line
/// lands Br/8 from the moved centre with lopsided sidelines — the π/4-DQPSK pattern — read
/// as a confident π/4-DQPSK (0.56–0.57) with the carrier Br/8 off (review of K-5). The
/// symbol-rate statistics cannot tell the two apart (a π/4-DQPSK at Fc is a QPSK at
/// Fc + Br/8 at its symbol instants); the hump's edges / nulls, which the channel does not
/// move, are not clear on these rect pulses: at most a π/4 guess (or no π/4 label with the
/// carrier on the line), and nothing is confident.
///
/// Third review: a tilt plus an echo about a symbol long (taps 1/2/26 at 24 kHz, 1800 Bd;
/// 1/11 at 22050 Hz, 2400 Bd) ripples a rect QPSK's hump so that its quarter-height edges or
/// false "sinc nulls" sit Br/8 from the line: it read as a confident π/4-DQPSK 0.65 with the
/// carrier Br/8 off. Only steep edges agreeing at two levels with a single-path envelope
/// confirm π/4-DQPSK now; these are guesses at most.
#[test]
fn tilted_qpsk_is_no_confident_pi4_dqpsk() {
    let mut fails = Vec::new();
    /// (sample rate, carrier, baud, seed, FIR taps (delay, gain) after the direct path, SNR dB)
    type Case = (u32, f64, u32, u64, &'static [(usize, f64)], f64);
    let cases: [Case; 6] = [
        (22050, 5847.0, 4800, 89, &[(1, 0.5), (9, 0.3)], 8.0),
        (22050, 5545.0, 4800, 5, &[(1, 0.5), (9, 0.2)], 5.0),
        (8000, 2029.0, 1200, 66, &[(1, 0.6), (13, 0.2)], 15.0),
        (8000, 1744.0, 1200, 2, &[(1, 0.5), (13, 0.3)], 5.0),
        (
            24000,
            3303.0,
            1800,
            129,
            &[(1, -0.5), (2, -0.3), (26, 0.4)],
            3.0,
        ),
        (22050, 5470.0, 2400, 314, &[(1, 0.6), (11, 0.5)], 6.0),
    ];
    for (sr, fc, baud, seed, taps, snr) in cases {
        let spec = format!("qpsk --sr {sr} --freq {fc} --baud {baud} --dur 5 --seed {seed}");
        let a: Vec<&str> = spec.split_whitespace().collect();
        let sig = noisy(&fir(&make(&a), taps), snr, seed);
        let r = auto(&sig);
        let what = format!("{spec} taps {taps:?} {snr} dB");
        println!("{what}: {}", summary(&r));
        use SignalClass::*;
        no_confident(&r, &[Qam, Msk, Fsk2, Mfsk, Cw, Ofdm, Multitone], &what);
        if r.ranked
            .iter()
            .any(|x| x.label == "π/4-DQPSK" && x.confidence > GUESS_CAP)
        {
            fails.push(format!("{what}: confident π/4-DQPSK: {}", summary(&r)));
        }
        if r.confidence > GUESS_CAP
            && !r
                .params
                .carrier
                .is_some_and(|c| (c - fc).abs() <= 0.03 * f64::from(baud))
        {
            fails.push(format!(
                "{what}: confident with a wrong carrier: {}",
                summary(&r)
            ));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// An RRC QPSK through a strong echo 6 samples late (a notch at one band edge) moves the
/// hump's steep edges and the centre estimate Br/8 the same way, with a multipath-like
/// envelope (review of the π/4 fix, notch-at-edge channels): it went from a correct QPSK
/// 0.61–0.65 to a π/4-DQPSK guess with the carrier Br/8 off. Firm edges with a corrected
/// kurtosis of 1.3 or more keep the carrier on the line; nothing π/4 is confident, and a
/// confident answer has the carrier within 0.03·Br.
#[test]
fn edge_notch_qpsk_is_no_confident_pi4_dqpsk() {
    let mut fails = Vec::new();
    // (RRC α, carrier, baud, seed, echo gain at 6 samples); 22050 Hz, 10 dB.
    let cases: [(f64, f64, u32, u64, f64); 4] = [
        (0.6, 3267.0, 3600, 427, 0.95),
        (0.9, 3293.0, 3400, 871, 0.85),
        (0.5, 3172.0, 3600, 690, 0.9),
        (0.7, 3249.0, 3600, 401, 0.9),
    ];
    for (alpha, fc, baud, seed, g) in cases {
        let spec = format!(
            "qpsk --pulse rrc --alpha {alpha} --sr 22050 --freq {fc} --baud {baud} --dur 5 \
             --seed {seed}"
        );
        let a: Vec<&str> = spec.split_whitespace().collect();
        let sig = noisy(&fir(&make(&a), &[(6, g)]), 10.0, seed);
        let r = auto(&sig);
        let what = format!("{spec} echo 6:{g} 10 dB");
        println!("{what}: {}", summary(&r));
        use SignalClass::*;
        no_confident(&r, &[Qam, Msk, Fsk2, Mfsk, Cw, Ofdm, Multitone], &what);
        if r.ranked
            .iter()
            .any(|x| x.label == "π/4-DQPSK" && x.confidence > GUESS_CAP)
        {
            fails.push(format!("{what}: confident π/4-DQPSK: {}", summary(&r)));
        }
        if r.confidence > GUESS_CAP
            && !r
                .params
                .carrier
                .is_some_and(|c| (c - fc).abs() <= 0.03 * f64::from(baud))
        {
            fails.push(format!(
                "{what}: confident with a wrong carrier: {}",
                summary(&r)
            ));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// The offset of X^N's line from the band centre alone demotes no PSK (review of K-5):
/// multipath moves the centre estimate of a real PSK 0.12–0.31·Br (BPSK / QPSK went from 0.65
/// to a 0.45 guess, an RRC BPSK to MSK/GMSK), and at a low Br X^N has no Br of its own and
/// the clock-feature centre is 1–7 Br away (BPSK 0.85 / 0.65 went to 0.45). None of them is
/// an FM comb (corrected kurtosis 1.32–1.49 with multipath; sidelines ~40 dB down at a low Br).
#[test]
fn off_centre_alone_demotes_no_psk() {
    let mut fails = Vec::new();
    for (spec, label) in [
        (
            "bpsk --sr 16000 --freq 3331 --baud 600 --dur 4 --snr 3 --seed 10 --multipath",
            "BPSK",
        ),
        (
            "qpsk --sr 8000 --freq 2633 --baud 600 --dur 4 --snr 6 --seed 95 --multipath",
            "QPSK",
        ),
        (
            "qpsk --sr 8000 --freq 1159 --baud 300 --dur 4 --snr 6 --seed 44 --multipath",
            "QPSK",
        ),
        (
            "bpsk --pulse rrc --alpha 0.5 --sr 22050 --freq 6309 --baud 2400 --dur 4 --snr 10 \
             --seed 20 --multipath",
            "BPSK",
        ),
        (
            "bpsk --sr 48000 --freq 10022 --baud 150 --dur 5 --snr 15 --seed 49",
            "BPSK",
        ),
        (
            "bpsk --sr 44100 --freq 2648 --baud 75 --dur 5 --snr 15 --seed 28",
            "BPSK",
        ),
        (
            "bpsk --sr 22050 --freq 8384 --baud 75 --dur 5 --snr 15 --seed 34",
            "BPSK",
        ),
    ] {
        let r = cls(spec);
        println!("{spec}: {}", summary(&r));
        if !(r.class == SignalClass::Psk && r.label == label && r.confidence > 0.5) {
            fails.push(format!("{spec}: {}", summary(&r)));
        }
    }
    assert!(fails.is_empty(), "PSK demoted:\n{}", fails.join("\n"));
}

/// A 4-level CPFSK with h = ¼ whose inner pair AOF resolved (C4FM at 19200 Hz, 8 dB, and at
/// 32000 Hz, 5 dB; an FSK-4 with a 300 Hz shift at 1200 Bd, 5 dB) read as an FSK-2 guess:
/// the X⁴ comb names four levels, so the MFSK-4 guess goes first.
#[test]
fn c4fm_comb_with_two_aof_tones_is_mfsk4() {
    let mut fails = Vec::new();
    for spec in [
        "c4fm --sr 19200 --freq 3591 --dur 5 --snr 8 --seed 76",
        "c4fm --sr 32000 --freq 10134 --dur 5 --snr 5 --seed 95",
        "fsk --levels 4 --shift 300 --sr 16000 --freq 2210 --baud 1200 --dur 5 --snr 5 --seed 70",
    ] {
        let r = cls(spec);
        println!("{spec}: {}", summary(&r));
        use SignalClass::*;
        no_confident(&r, &[Psk, Qam, Msk, Fsk2, Cw, Ofdm, Multitone], spec);
        if !(r.class == Mfsk && r.label == "MFSK-4") {
            fails.push(format!("{spec}: {}", summary(&r)));
        }
    }
    assert!(fails.is_empty(), "not MFSK-4:\n{}", fails.join("\n"));
}

/// Real PSK / QAM keep their confirmed answers: the carrier line is on the band centre.
#[test]
fn centred_psk_and_qam_keep_their_confirmation() {
    use SignalClass::*;
    for (spec, class) in [
        (
            "psk --order 4 --pulse rrc --sr 22050 --dur 6 --freq 4133 --baud 2400 --snr 10 --seed 2",
            Psk,
        ),
        (
            "psk --order 2 --pulse rect --sr 11025 --dur 6 --freq 1717 --baud 600 --snr 6 --seed 3",
            Psk,
        ),
        (
            "qam --order 16 --pulse rrc --sr 8000 --dur 6 --freq 1800 --baud 1200 --snr 16 --seed 1",
            Qam,
        ),
    ] {
        let r = cls(spec);
        println!("{spec}: {}", summary(&r));
        expect_class(&r, class, spec);
        assert!(r.confidence > GUESS_CAP, "{spec}: {}", summary(&r));
    }
}

/// An MFSK-4 with h = ½ (8000 Hz, 1800 Hz, 300 Bd, shift 150, 0 dB, seeds 1–3) was a confident
/// BPSK (0.65): AOF resolved one tone, and X² has a line on a tone, Br/4 off the centre. The
/// line confirms no PSK now (a guess at most).
#[test]
fn mfsk4_half_h_at_0db_is_no_confident_bpsk() {
    for seed in 1..=3 {
        let spec = format!(
            "fsk --levels 4 --sr 8000 --dur 8 --freq 1800 --baud 300 --shift 150 --snr 0 --seed {seed}"
        );
        let r = cls(&spec);
        println!("{spec}: {}", summary(&r));
        use SignalClass::*;
        no_confident(&r, &[Psk, Qam, Msk, Fsk2, Cw, Ofdm, Multitone], &spec);
    }
}

/// MFSK-3 with h = 1 or 2 (tones ≥ Br apart, sharing the blocks) whose X^N line falls near the
/// middle tone but not on it (X^6 / X^8 "carriers" 12.5–25 Hz off at 50–100 Bd) was "unknown"
/// (0.30–0.41): the "a centre and two shoulders" rule damped MFSK ×0.4. A grid of tones at
/// least 0.9·Br apart with no dominant tone is no PSK hump: a confirmed MFSK-3 now.
///
/// And an MFSK-3 at 48 kHz, 600 Bd, h = 1, 15 dB (seed 5) was a confident PSK-3 (0.77): X³
/// has a "high" line on the middle tone and ADP locked on 1200 Bd (2·Br), which the PSK
/// confirmation accepts, but the grid test compared the 600 Hz spacing with 0.9 × 1200 Bd.
/// The grid's Br is now X^N's when ADP is at twice it.
#[test]
fn mfsk3_wide_grid_near_an_xn_line_is_mfsk3() {
    let mut fails = Vec::new();
    for (sr, fc, baud, h, snr, seed) in [
        (11025, 1800, 50.0, 1.0, 8, 2),
        (11025, 1800, 50.0, 1.0, 20, 2),
        (11025, 1800, 50.0, 2.0, 12, 2),
        (11025, 1800, 50.0, 2.0, 20, 1),
        (8000, 1800, 100.0, 1.0, 12, 2),
        (8000, 1800, 100.0, 2.0, 20, 2),
        (48000, 9000, 600.0, 1.0, 15, 5),
    ] {
        let shift = h * baud;
        let spec = format!(
            "fsk --levels 3 --sr {sr} --dur 6 --freq {fc} --baud {baud} --shift {shift} \
             --snr {snr} --seed {seed}"
        );
        let r = cls(&spec);
        println!("{spec}: {}", summary(&r));
        use SignalClass::*;
        no_confident(&r, &[Psk, Qam, Msk, Fsk2, Cw, Ofdm, Multitone], &spec);
        if !(r.class == Mfsk && r.label == "MFSK-3" && r.confidence > GUESS_CAP) {
            fails.push(format!("{spec}: {}", summary(&r)));
        }
    }
    assert!(fails.is_empty(), "MFSK-3 lost:\n{}", fails.join("\n"));
}
