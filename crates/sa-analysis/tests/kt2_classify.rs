//! Tester, K-1…K-4 second round (review of aa0ebaf + 322d7ab): the reviewer's repros, the
//! new MSK / FSK rules (no 2·Br MSK agreement, no half-rate MSK route, the dominant carrier
//! tone, the −3 dB width ≤ 1.6 × shift for FSK-2 with h < 0.75, GMSK with a low BT), MFSK-3 /
//! MFSK-5, and edge cases (short records, NaN, I/Q at 0 Hz, a V range past the end).
//!
//! K-4's main rule throughout: a wrong answer is never confident (> 0.45); "unknown" and a
//! capped guess are always allowed.

mod k_common;

use k_common::*;
use sa_analysis::OpError;
use sa_analysis::classify::{self, ClassifyParams, ClassifyResult, GUESS_CAP, SignalClass};
use sa_core::{Samples, Selection, Signal};

fn cls(spec: &str) -> ClassifyResult {
    let a: Vec<&str> = spec.split_whitespace().collect();
    auto(&make(&a))
}

fn abs(v: Option<f64>, want: f64) -> f64 {
    v.map_or(f64::INFINITY, |v| (v - want).abs())
}

fn rel(v: Option<f64>, want: f64) -> f64 {
    v.map_or(f64::INFINITY, |v| (v - want).abs() / want.abs())
}

/// The top answer, and every listed class in `wrong`, are at or below the guess cap.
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

fn sel_classify(s: &Signal, sel: Selection) -> Result<ClassifyResult, OpError> {
    classify::classify(s, &sel, &ClassifyParams::default(), &sa_dsp::no_progress)
}

// ---------------------------------------------------------------------------------------
// The reviewer's repros.
// ---------------------------------------------------------------------------------------

/// Review repro 1: FSK-2 with h = ¼ at 600 Bd (8000 Hz, 1800 Hz, shift 150, 9 dB, seed 4).
/// Before the review it was a confident MSK (ADP's Br at 2·Br agreed with the X^N pair, or
/// the half-rate route). Now MSK (and every class other than FSK-2) is at or below the cap.
#[test]
fn review_fsk2_quarter_h_is_no_confident_msk() {
    let spec =
        "fsk --levels 2 --sr 8000 --dur 10 --freq 1800 --baud 600 --shift 150 --snr 9 --seed 4";
    let r = cls(spec);
    println!("{spec}: {}", summary(&r));
    use SignalClass::*;
    no_confident(&r, &[Msk, Psk, Qam, Mfsk, Cw, Ofdm, Multitone], spec);
    if r.class != Fsk2 {
        assert!(r.confidence <= GUESS_CAP + 1e-9, "{}", summary(&r));
    }
}

/// Review repro 2: rect-pulse OQPSK at 48 kHz / 2400 Bd, 10 and 20 dB: not a confident MSK
/// (the carrier tone holds ≥ 2× the AOF blocks of its shoulders) and not a confident MFSK.
#[test]
fn review_rect_oqpsk_is_no_confident_msk_or_mfsk() {
    for snr in [10, 20] {
        for seed in [1, 2] {
            let spec = format!(
                "qpsk --oqpsk --pulse rect --sr 48000 --dur 4 --freq 9000 --baud 2400 \
                 --snr {snr} --seed {seed}"
            );
            let r = cls(&spec);
            println!("{spec}: {}", summary(&r));
            use SignalClass::*;
            no_confident(&r, &[Msk, Mfsk, Fsk2, Qam, Ofdm, Multitone, Cw], &spec);
        }
    }
}

/// Review repro 3: rect BPSK at 11025 Hz / 300 Bd, 10 dB: not a confident FSK-2 / MFSK (the
/// carrier dwell gives AOF a dominant tone at the X^N carrier).
#[test]
fn review_rect_bpsk_is_no_confident_fsk() {
    for seed in [1, 2, 3] {
        let spec = format!(
            "bpsk --pulse rect --sr 11025 --dur 4 --freq 1800 --baud 300 --snr 10 --seed {seed}"
        );
        let r = cls(&spec);
        println!("{spec}: {}", summary(&r));
        use SignalClass::*;
        no_confident(&r, &[Fsk2, Mfsk, Msk, Qam, Ofdm, Multitone, Cw], &spec);
    }
}

/// 322d7ab: GMSK BT 0.25 (22050 Hz, 4000 Hz, 2400 Bd, 15 dB, seeds 9 and 10) has three
/// balanced AOF tones with the middle one at the carrier: no carrier dwell, a confirmed
/// MSK/GMSK with Br within 0.01 % and the carrier within 2 Hz.
#[test]
fn gmsk_low_bt_is_a_confident_msk() {
    for seed in [9, 10] {
        let spec = format!(
            "gmsk --bt 0.25 --sr 22050 --dur 6 --freq 4000 --baud 2400 --snr 15 --seed {seed}"
        );
        let r = cls(&spec);
        println!(
            "{spec}: Br err {:.5} %, Fc err {:.3} Hz: {}",
            100.0 * rel(r.params.br, 2400.0),
            abs(r.params.carrier, 4000.0),
            summary(&r)
        );
        expect_class(&r, SignalClass::Msk, &spec);
        assert!(r.confidence > GUESS_CAP, "{spec}: {}", summary(&r));
        assert!(rel(r.params.br, 2400.0) <= 1e-4, "{spec}: {}", summary(&r));
        assert!(
            abs(r.params.carrier, 4000.0) <= 2.0,
            "{spec}: {}",
            summary(&r)
        );
    }
}

// ---------------------------------------------------------------------------------------
// FSK-2 near the width rule (≤ 1.6 × shift for h < 0.75).
// ---------------------------------------------------------------------------------------

/// FSK-2 with h 0.65–0.74 at 8–15 dB on three rates is still a confirmed FSK-2, with the
/// shift within 3 % and Br within 0.01 %; the −3 dB width / shift ratio (the margin of the
/// 1.6 rule) is printed. h = 0.6 is the edge of the MSK h tolerance (0.1 with an MFSK /
/// Square clock): FSK-2 or the related MSK/GMSK are both accepted there, but confirmed.
/// (The full grid, with more seeds, is in slow_kt2_classify.rs.)
#[test]
fn fsk2_h_065_to_074_stays_confirmed() {
    let mut worst_ratio: f64 = 0.0;
    let mut fails = Vec::new();
    for (sr, fc, baud) in [(8000, 1800, 300.0), (48000, 9000, 1200.0)] {
        for h in [0.6, 0.74] {
            for snr in [8, 15] {
                let shift = h * baud;
                let spec = format!(
                    "fsk --levels 2 --sr {sr} --dur 6 --freq {fc} --baud {baud} \
                     --shift {shift} --snr {snr} --seed 1"
                );
                let r = cls(&spec);
                let ratio = r
                    .features
                    .occupied
                    .as_ref()
                    .map_or(f64::NAN, |o| (o.x3_db.1 - o.x3_db.0) / shift);
                println!(
                    "{sr}/{baud} h {h} {snr} dB: {} {:.2}, −3 dB / shift {ratio:.2}, shift {:?}",
                    r.label, r.confidence, r.params.shift_hz
                );
                let ok_class =
                    r.class == SignalClass::Fsk2 || (h < 0.62 && r.class == SignalClass::Msk);
                if !ok_class || r.confidence <= GUESS_CAP {
                    fails.push(format!("{spec}: {}", summary(&r)));
                    continue;
                }
                if r.class == SignalClass::Fsk2 {
                    worst_ratio = worst_ratio.max(ratio);
                    if rel(r.params.shift_hz, shift) > 0.03 || rel(r.params.br, baud) > 1e-4 {
                        fails.push(format!("{spec}: params {:?}", r.params));
                    }
                }
            }
        }
    }
    println!("largest −3 dB width / shift of a confirmed FSK-2: {worst_ratio:.2} (limit 1.6)");
    assert!(
        fails.is_empty(),
        "FSK-2 h 0.6–0.74 lost:\n{}",
        fails.join("\n")
    );
}

/// BUG (K-4): FSK-2 with h 0.74 (8000 Hz, 1500 Hz, 50 Bd, shift 37, 8 dB, seed 3) is a
/// confident MSK/GMSK (0.78). AOF measures the tones right (1481.5 / 1518.2 Hz, h 0.73) but
/// the X^N line pair (1487.0 / 1512.0 Hz, Br 50.01) with ADP's 50 Bd confirms MSK without
/// checking AOF's shift, and FSK-2 is damped ×0.5 ("tone span within 1.5 × the X^N MSK pair
/// Br"). Seeds 1, 2, 4, 5, 6 are FSK-2 0.69–0.78. Same result before the review (c2405b9).
#[test]
fn fsk2_h074_is_no_confident_msk() {
    let spec = "fsk --levels 2 --sr 8000 --dur 6 --freq 1500 --baud 50 --shift 37 --snr 8 --seed 3";
    let r = cls(spec);
    println!("{spec}: {}", summary(&r));
    use SignalClass::*;
    no_confident(&r, &[Msk, Psk, Qam, Mfsk, Cw, Ofdm, Multitone], spec);
}

// ---------------------------------------------------------------------------------------
// MFSK-3 / MFSK-5 (odd tone sets: the "centred middle tone" dwell rule must not fire).
// ---------------------------------------------------------------------------------------

/// MFSK-3 (h 1) and MFSK-5 (h 1.5) at 10 and 20 dB on two rates: confirmed MFSK with the
/// tone count — the new "centred middle tone with ≥ 50 % of the blocks" dwell rule must not
/// fire on an odd tone set whose symbols share the blocks. (MFSK-3 with h 1.5 at 8000 Hz /
/// 100 Bd is "unknown" both before and after the review changes: a recall loss, not a K-4
/// violation; see the slow sweep.)
#[test]
fn mfsk3_and_mfsk5_are_kept() {
    let mut fails = Vec::new();
    for (levels, hm) in [(3, 1.0), (5, 1.5)] {
        for (sr, fc, baud) in [(8000, 1800, 100.0), (48000, 9000, 600.0)] {
            for snr in [10, 20] {
                let spec = format!(
                    "fsk --levels {levels} --sr {sr} --dur 6 --freq {fc} --baud {baud} \
                     --shift {} --snr {snr} --seed 1",
                    hm * baud
                );
                let r = cls(&spec);
                println!("{spec}: {} {:.2}", r.label, r.confidence);
                if r.class != SignalClass::Mfsk
                    || r.confidence <= GUESS_CAP
                    || r.params.tone_count != Some(levels)
                {
                    fails.push(format!("{spec}: {}", summary(&r)));
                }
            }
        }
    }
    assert!(fails.is_empty(), "MFSK-3/5 lost:\n{}", fails.join("\n"));
}

/// BUG (K-4): an MFSK-3 with h = 2 (11025 Hz, 1800 Hz, 50 Bd, shift 100, 8 dB, seed 2) is a
/// confident PSK-3 (0.77): the continuous-phase middle tone is a discrete line on the
/// carrier, X^3 finds a "high" carrier there, ADP's 50 Bd agrees with X^N's Br, and the MFSK
/// rival is damped ×0.4 by the "3 tones: a centre and two shoulders" rule. A wrong answer
/// must stay ≤ 0.45.
#[test]
fn mfsk3_integer_h_is_no_confident_psk() {
    let spec =
        "fsk --levels 3 --sr 11025 --dur 6 --freq 1800 --baud 50 --shift 100 --snr 8 --seed 2";
    let r = cls(spec);
    println!("{spec}: {}", summary(&r));
    use SignalClass::*;
    no_confident(&r, &[Psk, Qam, Msk, Fsk2, Cw, Ofdm, Multitone], spec);
}

// ---------------------------------------------------------------------------------------
// Edge cases on the new rule paths.
// ---------------------------------------------------------------------------------------

/// Very short records of the review signals (256 samples … 0.1 s): no panic, the confidence
/// in [0, 1], and no confident wrong class (MSK/GMSK accepted for rect OQPSK, as K-4 says).
/// 255 samples are refused.
///
/// BUG (K-4): short fragments of digital signals are a confident "Analog (AM)" (carrier with
/// ~39 % of the power and mirror-symmetric sidebands): the first 256 samples of rect OQPSK
/// 48 kHz / 2400 Bd 20 dB (0.50), 1024 samples of FSK-2 h ¼ 8 kHz / 600 Bd 9 dB (0.48), 1024
/// samples and 0.1 s of rect BPSK 11025 Hz / 300 Bd 10 dB (0.50) (sa-gen default seed).
#[test]
fn very_short_records() {
    let specs = [
        (
            "qpsk --oqpsk --pulse rect --sr 48000 --freq 9000 --baud 2400 --snr 20",
            SignalClass::Psk,
        ),
        (
            "gmsk --bt 0.25 --sr 22050 --freq 4000 --baud 2400 --snr 15",
            SignalClass::Msk,
        ),
        (
            "fsk --levels 2 --sr 8000 --freq 1800 --baud 600 --shift 150 --snr 9",
            SignalClass::Fsk2,
        ),
        (
            "bpsk --pulse rect --sr 11025 --freq 1800 --baud 300 --snr 10",
            SignalClass::Psk,
        ),
    ];
    let mut bad = Vec::new();
    for (spec, truth) in specs {
        let full = cls_signal(&format!("{spec} --dur 0.2"));
        let v = full.samples.as_real().unwrap().to_vec();
        let sr = full.info.sample_rate;
        for n in [256usize, 300, 1024, (0.1 * sr) as usize] {
            let s = real(v[..n].to_vec(), sr);
            let r = auto(&s);
            println!("{spec} n {n}: {} {:.2}", r.label, r.confidence);
            assert!(
                (0.0..=1.0).contains(&r.confidence) && r.confidence.is_finite(),
                "{spec} n {n}: {}",
                summary(&r)
            );
            for x in &r.ranked {
                assert!(x.confidence.is_finite(), "{spec} n {n}: {}", summary(&r));
                let related_oq = truth == SignalClass::Psk
                    && spec.contains("oqpsk")
                    && x.class == SignalClass::Msk;
                if x.class != truth
                    && x.class != SignalClass::Unknown
                    && !related_oq
                    && x.confidence > GUESS_CAP + 1e-9
                {
                    bad.push(format!(
                        "{spec} n {n}: confident wrong {} {:.2}: {}",
                        x.label,
                        x.confidence,
                        summary(&r)
                    ));
                }
            }
        }
        let e = auto_result(&real(v[..255].to_vec(), sr));
        assert!(matches!(e, Err(OpError::Invalid(_))), "{spec}: 255 samples");
    }
    assert!(bad.is_empty(), "short records:\n{}", bad.join("\n"));
}

fn cls_signal(spec: &str) -> Signal {
    let a: Vec<&str> = spec.split_whitespace().collect();
    make(&a)
}

fn auto_result(s: &Signal) -> Result<ClassifyResult, OpError> {
    sel_classify(s, Selection::default())
}

/// NaN / ±inf samples sprinkled into the review signals: the non-finite samples are counted
/// and warned about, GMSK BT 0.25 stays a confident MSK, rect OQPSK / rect BPSK / FSK-2 h ¼
/// stay without a confident wrong answer. A record that is NaN except for a few samples is
/// either an error or a low-confidence answer, never a panic.
#[test]
fn nan_samples_on_the_review_signals() {
    let cases = [
        (
            "gmsk --bt 0.25 --sr 22050 --dur 6 --freq 4000 --baud 2400 --snr 15 --seed 9",
            Some(SignalClass::Msk),
        ),
        (
            "qpsk --oqpsk --pulse rect --sr 48000 --dur 4 --freq 9000 --baud 2400 --snr 20 --seed 1",
            None,
        ),
        (
            "bpsk --pulse rect --sr 11025 --dur 4 --freq 1800 --baud 300 --snr 10 --seed 1",
            None,
        ),
        (
            "fsk --levels 2 --sr 8000 --dur 10 --freq 1800 --baud 600 --shift 150 --snr 9 --seed 4",
            None,
        ),
    ];
    for (spec, want) in cases {
        let s = cls_signal(spec);
        let sr = s.info.sample_rate;
        let mut v = s.samples.as_real().unwrap().to_vec();
        for i in (777..v.len()).step_by(4999) {
            v[i] = f32::NAN;
        }
        v[3] = f32::INFINITY;
        v[10] = f32::NEG_INFINITY;
        let r = auto(&real(v.clone(), sr));
        println!("{spec} + NaN: {}", summary(&r));
        assert!(r.features.nonfinite > 0, "{spec}");
        assert!(
            r.warnings.iter().any(|w| w.contains("non-finite")),
            "{spec}: {:?}",
            r.warnings
        );
        use SignalClass::*;
        match want {
            Some(c) => {
                expect_class(&r, c, spec);
                assert!(r.confidence > GUESS_CAP, "{spec}: {}", summary(&r));
            }
            None if spec.starts_with("fsk") => {
                no_confident(&r, &[Msk, Psk, Qam, Mfsk, Cw, Ofdm, Multitone], spec)
            }
            None => no_confident(&r, &[Fsk2, Mfsk, Msk, Qam, Ofdm, Multitone, Cw], spec),
        }
        // Nearly all NaN: 300 finite samples in the middle.
        let mut w = vec![f32::NAN; v.len()];
        let mid = v.len() / 2;
        w[mid..mid + 300].copy_from_slice(&v[mid..mid + 300]);
        match auto_result(&real(w, sr)) {
            Err(OpError::Invalid(_)) => {}
            Err(e) => panic!("{spec}: unexpected error {e:?}"),
            Ok(r) => assert!(
                r.confidence.is_finite() && r.confidence <= 1.0,
                "{spec}: {}",
                summary(&r)
            ),
        }
    }
}

/// I/Q at 0 Hz (complex baseband, the signal centred on DC): GMSK BT 0.25 is a confirmed
/// MSK/GMSK with the carrier within 2 Hz of 0 and Br within 0.01 %; FSK-2 h 0.7 a confirmed
/// FSK-2; rect OQPSK and rect BPSK are not confidently MSK / FSK.
#[test]
fn iq_at_zero_hz() {
    let r =
        cls("gmsk --bt 0.25 --sr 22050 --dur 6 --freq 0 --baud 2400 --snr 15 --seed 9 --complex");
    println!("GMSK I/Q 0 Hz: {}", summary(&r));
    expect_class(&r, SignalClass::Msk, "GMSK BT 0.25 I/Q at 0 Hz");
    assert!(r.confidence > GUESS_CAP, "{}", summary(&r));
    assert!(rel(r.params.br, 2400.0) <= 1e-4, "{}", summary(&r));
    assert!(abs(r.params.carrier, 0.0) <= 2.0, "{}", summary(&r));

    let r = cls(
        "fsk --levels 2 --sr 8000 --dur 6 --freq 0 --baud 300 --shift 210 --snr 12 --seed 1 --complex",
    );
    println!("FSK-2 h 0.7 I/Q 0 Hz: {}", summary(&r));
    expect_class(&r, SignalClass::Fsk2, "FSK-2 h 0.7 I/Q at 0 Hz");
    assert!(r.confidence > GUESS_CAP, "{}", summary(&r));
    assert!(
        abs(r.params.shift_hz, 210.0) <= 0.03 * 210.0,
        "{}",
        summary(&r)
    );

    use SignalClass::*;
    for spec in [
        "qpsk --oqpsk --pulse rect --sr 48000 --dur 4 --freq 0 --baud 2400 --snr 20 --seed 1 --complex",
        "bpsk --pulse rect --sr 11025 --dur 4 --freq 0 --baud 300 --snr 10 --seed 1 --complex",
    ] {
        let r = cls(spec);
        println!("{spec}: {}", summary(&r));
        no_confident(&r, &[Fsk2, Mfsk, Msk, Qam, Ofdm, Multitone, Cw], spec);
    }
}

/// A V range past the end of the record: entirely past the end is an error (as `sa classify
/// --t` exits 1); a range that starts inside and runs past the end is clamped to the end and
/// classified as usual (GMSK BT 0.25 stays a confirmed MSK); a range that ends exactly at the
/// end works; a range that leaves fewer than 256 samples inside is refused.
#[test]
fn time_range_past_the_end() {
    let s =
        cls_signal("gmsk --bt 0.25 --sr 22050 --dur 6 --freq 4000 --baud 2400 --snr 15 --seed 9");
    let n = s.info.len;
    let e = sel_classify(&s, Selection::default().with_time(n + 10, n + 22050));
    assert!(matches!(e, Err(OpError::Invalid(_))), "{e:?}");
    let e = sel_classify(&s, Selection::default().with_time(n, n + 22050));
    assert!(
        matches!(e, Err(OpError::Invalid(_))),
        "starts at the end: {e:?}"
    );

    let r = sel_classify(&s, Selection::default().with_time(n / 2, n + 5 * 22050)).unwrap();
    assert_eq!(r.selection.range, (n / 2, n), "{:?}", r.selection);
    assert!(!r.selection.segment_auto);
    expect_class(&r, SignalClass::Msk, "GMSK, V past the end");
    assert!(r.confidence > GUESS_CAP, "{}", summary(&r));

    let r = sel_classify(&s, Selection::default().with_time(n - 22050, n)).unwrap();
    assert_eq!(r.selection.range, (n - 22050, n));
    expect_class(&r, SignalClass::Msk, "GMSK, last second");

    let e = sel_classify(&s, Selection::default().with_time(n - 100, n + 1000));
    assert!(
        matches!(e, Err(OpError::Invalid(_))),
        "100 samples inside: {e:?}"
    );
}

/// An I/Q record whose samples are all non-finite but one channel: no panic.
#[test]
fn iq_partly_nan_does_not_panic() {
    let s = cls_signal(
        "gmsk --bt 0.25 --sr 22050 --dur 2 --freq 0 --baud 2400 --snr 15 --seed 9 --complex",
    );
    let Samples::Complex(v) = &s.samples else {
        panic!("not complex")
    };
    let mut w = v.to_vec();
    for (i, x) in w.iter_mut().enumerate() {
        if i % 2 == 0 {
            x.re = f32::NAN;
        }
    }
    let s2 = Signal::new(Samples::Complex(w.into()), s.info.sample_rate, "nan");
    match auto_result(&s2) {
        Ok(r) => assert!(r.confidence.is_finite(), "{}", summary(&r)),
        Err(OpError::Invalid(_)) => {}
        Err(e) => panic!("{e:?}"),
    }
}

// ---------------------------------------------------------------------------------------
// Known issues (out of scope for this task), recorded.
// ---------------------------------------------------------------------------------------

/// C4FM at 24 kHz (5000 Hz, 8 dB, seeds 9 and 10) is a confident QPSK (0.65).
#[test]
#[ignore = "KNOWN: C4FM at 24 kHz, 5000 Hz, 8 dB (seeds 9, 10) is a confident QPSK (0.65)"]
fn known_c4fm_24k_is_no_confident_qpsk() {
    for seed in [9, 10] {
        let spec = format!("c4fm --sr 24000 --dur 6 --freq 5000 --snr 8 --seed {seed}");
        let r = cls(&spec);
        println!("{spec}: {}", summary(&r));
        use SignalClass::*;
        no_confident(&r, &[Psk, Qam, Msk, Fsk2, Cw, Ofdm, Multitone], &spec);
    }
}

/// π/4-DQPSK RRC 0.35 at 16 kHz, 3000 Hz, 2400 Bd, 0 dB, seed 7 is QAM 0.60.
#[test]
#[ignore = "KNOWN: pi/4-DQPSK RRC 0.35, 16 kHz, 3000 Hz, 2400 Bd, 0 dB, seed 7 is QAM 0.60"]
fn known_pi4_dqpsk_0db_is_no_confident_qam() {
    let spec = "pi4-dqpsk --pulse rrc --alpha 0.35 --sr 16000 --dur 6 --freq 3000 --baud 2400 \
                --snr 0 --seed 7";
    let r = cls(spec);
    println!("{spec}: {}", summary(&r));
    use SignalClass::*;
    no_confident(&r, &[Qam, Msk, Fsk2, Mfsk, Cw, Ofdm, Multitone], spec);
}
