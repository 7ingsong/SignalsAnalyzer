//! K-4 fixes found in the review before K-5 (GitHub #10 stage 2): X^N carriers off the band
//! centre are no PSK carriers (C4FM at 24 kHz was a confident QPSK, a π/4-DQPSK at 0 dB a
//! confident QAM, an MFSK-4 with h = ½ at 0 dB a confident BPSK), and an MFSK-3 grid with
//! h ≥ 1 is no PSK hump with its shoulders (it read as "unknown" when X^N's line fell near
//! its middle tone).
//!
//! K-4's main rule throughout: a wrong answer is never confident (> 0.45).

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
                assert!(
                    rel(r.params.carrier, 5000.0) <= 0.01,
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
/// as "probably QAM". An off-centre line is no QAM evidence; the line pair `4·Fc ± Br/2`
/// (the sideline towards the centre as strong as the line) names π/4-DQPSK, with the carrier
/// at the centre.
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
        // The carrier is the centre, not the X⁴ line's Fc ± Br/8 (300 Hz).
        assert!(
            r.params
                .carrier
                .is_some_and(|c| (c - 3000.0).abs() <= 0.03 * 2400.0),
            "{spec}: {}",
            summary(&r)
        );
    }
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
