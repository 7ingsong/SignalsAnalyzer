//! Tester, K-1…K-4 / T-25 classifier follow-ups, fast set (debug; the sweeps are in
//! `slow_k7t_classify.rs`, the shared checks in `k7t_common`):
//! * clean BPSK / QPSK / PSK-8 stay a confirmed PSK with the right order, Br and carrier;
//! * a QAM-16 through slow two-path fading at 14 dB (ambiguous QAM evidence): a PSK guess with
//!   the QAM alternative listed, neither confirmed, the QAM guess without an n-Ary;
//! * an RTTY idling on LTRS (45.45 Bd, 170 Hz) and sending RY (50 Bd, 850 Hz): FSK-2 or unknown,
//!   never an MFSK of more than 8 tones;
//! * an MFSK-16 keeps its reading after the keying-comb rule;
//! * BPSK at 2400 Bd sampled at 12000 Hz: never confirmed at 1200 Bd;
//! * a parallel multitone stays a confirmed multitone from 10 to 40 dB, its confidence not
//!   falling;
//! * every result: the ranked list ordered, confidences in [0, 1].

mod k4t_common;
mod k7t_common;
mod k_common;

use k_common::*;
use k4t_common::*;
use k7t_common::*;
use sa_analysis::classify::SignalClass;

/// Clean BPSK / QPSK / PSK-8 (RRC, 1200 Bd at 8000 Hz; QPSK also 600 Bd at 11025 Hz): a
/// confirmed PSK, right label and n-Ary, Br within 0.1 %, carrier within 0.01·Br.
#[test]
fn clean_psk_is_confirmed_with_its_parameters() {
    let mut cases: Vec<Case> = Vec::new();
    for (n, br, sr, seed) in [
        (2u32, 1200.0f64, 8000.0f64, 1u64),
        (4, 1200.0, 8000.0, 2),
        (4, 600.0, 11025.0, 3),
        (8, 1200.0, 48000.0, 7049),
    ] {
        let spec = format!(
            "{} --sr {sr} --freq 1800 --baud {br} --pulse rrc --alpha 0.35 --dur 4 --seed {seed}",
            psk_kind(n)
        );
        let t = psk_truth(n, br, 1800.0);
        let label = t.ok[0].1.unwrap();
        cases.push((
            spec.clone(),
            mk(&spec),
            Box::new(move |r| {
                let mut v = psk_checks(&t, r);
                if r.class != SignalClass::Psk || r.label != label || !confident(r.confidence) {
                    v.push(format!(
                        "{} {:.2}, not a confirmed {label}",
                        r.label, r.confidence
                    ));
                }
                if r.params.n_ary != Some(n) {
                    v.push(format!("n-Ary {:?}", r.params.n_ary));
                }
                if !r.params.br.is_some_and(|b| (b - br).abs() <= 1e-3 * br) {
                    v.push(format!("Br {:?}", r.params.br));
                }
                if !r
                    .params
                    .carrier
                    .is_some_and(|c| (c - 1800.0).abs() <= 0.01 * br)
                {
                    v.push(format!("carrier {:?}", r.params.carrier));
                }
                v
            }),
        ));
    }
    assert_none(&run(cases));
}

/// QAM-16 through two-path Rayleigh fading (0.2 Hz, 0.75 symbol, 0.6) at 14 dB: X^N's QAM
/// evidence is ambiguous (rings that are not the same in every window), so a PSK reading is a
/// guess with a QAM guess listed under it (no n-Ary), and nothing is confirmed.
#[test]
fn qam_through_slow_fading_lists_the_qam_alternative() {
    let spec = "qam --order 16 --sr 8000 --freq 1800 --baud 1200 --pulse rrc --alpha 0.35 \
                --dur 6 --seed 7618";
    let r = auto(&faded(spec, 1200.0, 0.2, 0.75, 0.6, 14.0, 7618));
    let s = summary(&r);
    let v = qam_checks(&r);
    assert!(v.is_empty(), "{v:?}: {s}");
    let x = r.tools.harmonics.as_ref().expect("X^N ran");
    let e = x.qam_unsettled.expect("ambiguous QAM evidence");
    assert!(!x.qam_hint, "{s}");
    assert!(
        e.k4.is_finite() && e.k4_low.is_finite() && e.k4_spread.is_finite(),
        "{e:?}"
    );
    let psk = r
        .ranked
        .iter()
        .position(|x| x.class == SignalClass::Psk)
        .expect("a PSK reading");
    let qam = r
        .ranked
        .iter()
        .position(|x| x.class == SignalClass::Qam)
        .expect("the QAM alternative");
    // The PSK reading of the line first, the QAM guess just under it (0.95 × its support).
    assert!(psk < qam, "{s}");
    let (p, q) = (&r.ranked[psk], &r.ranked[qam]);
    assert!(!confident(p.confidence) && !confident(q.confidence), "{s}");
    assert!(q.support <= p.support + EPS, "{s}");
    assert_eq!(q.label, "QAM", "{s}");
    assert!(
        q.evidence
            .iter()
            .any(|e| e.contains("PSK or QAM is not settled")),
        "{:?}",
        q.evidence
    );
    assert!(
        p.evidence
            .iter()
            .any(|e| e.contains("PSK or QAM is not settled")),
        "{:?}",
        p.evidence
    );
    if r.class == SignalClass::Qam {
        assert_eq!(r.params.n_ary, None, "{s}");
    }
}

/// RTTY idling on LTRS (45.45 Bd, 170 Hz, 25 dB) and sending RY (50 Bd, 850 Hz, 30 dB): FSK-2
/// or "unknown" on top (an ITA-2 with 1.5 stop bits is mostly a guess: no ADP clock), never an
/// MFSK of more than 8 tones, nothing confidently wrong.
#[test]
fn idle_rtty_reads_fsk2() {
    let ltrs = ita2_chars(&[ITA2_LTRS]);
    let ry = ita2_chars(&[ITA2_R, ITA2_Y]);
    let mut cases: Vec<Case> = Vec::new();
    for (name, elems, baud, shift, snr) in [
        ("LTRS", ltrs, 45.45f64, 170.0f64, 25.0),
        ("RY", ry, 50.0, 850.0, 30.0),
    ] {
        let t = Truth::fsk(2, baud, shift);
        cases.push((
            format!("RTTY {name} {baud} Bd {shift} Hz {snr} dB"),
            rtty(shift, baud, 12.0, &elems, Some(snr), 5),
            Box::new(move |r| {
                let mut v = fsk2_checks(&t, r);
                if !matches!(r.class, SignalClass::Fsk2 | SignalClass::Unknown) {
                    v.push(format!("read {}", r.label));
                }
                v
            }),
        ));
    }
    assert_none(&run(cases));
}

/// MFSK-16 (15.625 Bd, 15.625 Hz) keeps a confirmed MFSK-16 reading (the keying-comb rule
/// leaves a real alphabet alone).
#[test]
fn mfsk16_keeps_its_reading() {
    let r = auto(&mk(
        "fsk --levels 16 --baud 15.625 --shift 15.625 --sr 8000 --freq 1500 --dur 16 --snr 20 \
         --seed 11",
    ));
    let s = summary(&r);
    assert!(invariants(&r).is_empty(), "{:?}: {s}", invariants(&r));
    assert_eq!(r.class, SignalClass::Mfsk, "{s}");
    assert_eq!(r.label, "MFSK-16", "{s}");
    assert!(confident(r.confidence), "{s}");
    assert!(
        r.params
            .spacing_hz
            .is_some_and(|d| (d - 15.625).abs() <= 0.05 * 15.625),
        "{s}"
    );
}

/// BPSK, rect, 2400 Bd at 12000 Hz (5 samples per symbol), 35 dB: never confirmed at 1200 Bd;
/// no confident wrong class or parameter.
#[test]
fn bpsk_2400_at_12000_is_never_confirmed_at_1200() {
    let spec = "bpsk --sr 12000 --freq 3000 --baud 2400 --pulse rect --dur 4 --snr 35 --seed 9";
    let r = auto(&mk(spec));
    let s = summary(&r);
    let v = psk_checks(&psk_truth(2, 2400.0, 3000.0), &r);
    assert!(v.is_empty(), "{v:?}: {s}");
    assert!(
        !(confident(r.confidence) && r.params.br.is_some_and(|b| (b - 1200.0).abs() < 12.0)),
        "{s}"
    );
}

/// T-25: a parallel multitone (8 tones, 3 on, 100 Bd) at 10 and 40 dB: a confirmed multitone
/// both times, at 40 dB not more than 0.05 below 10 dB.
#[test]
fn multitone_holds_its_confidence_at_a_high_snr() {
    let base = "multitone --sr 8000 --freq 800 --baud 100 --tones 12 --active 3 --keying smooth \
                --dur 6 --seed 4";
    let lo = auto(&mk(&format!("{base} --snr 10")));
    let hi = auto(&mk(&format!("{base} --snr 40")));
    for r in [&lo, &hi] {
        assert!(invariants(r).is_empty(), "{:?}", invariants(r));
        assert_eq!(r.class, SignalClass::Multitone, "{}", summary(r));
        assert!(confident(r.confidence), "{}", summary(r));
    }
    assert!(
        hi.confidence >= lo.confidence - 0.05,
        "{:.2} at 40 dB against {:.2} at 10 dB",
        hi.confidence,
        lo.confidence
    );
}

/// PSK-16 (clean, RRC, 1200 Bd at 8000 Hz): never a confirmed PSK-8 (a medium X^16 line reads
/// as the standard PSK-8, a guess) nor any confirmed order but 16; QPSK through 1 Hz flat
/// Rayleigh fading at 20 dB (on main a confirmed wrong answer): no confident wrong class or
/// order, no PSK-3 / 6 / 16 listed.
#[test]
fn psk16_and_faded_qpsk_never_a_confirmed_wrong_order() {
    let mut cases: Vec<Case> = Vec::new();
    let spec16 = "psk --order 16 --sr 8000 --freq 1800 --baud 1200 --pulse rrc --alpha 0.35 \
                  --dur 4 --seed 7909";
    let t16 = psk_truth(16, 1200.0, 1800.0);
    cases.push((
        spec16.into(),
        mk(spec16),
        Box::new(move |r| psk_checks(&t16, r)),
    ));
    let specq = "qpsk --sr 8000 --freq 1800 --baud 1200 --pulse rrc --alpha 0.35 --dur 6 \
                 --seed 7202";
    let tq = psk_truth(4, 1200.0, 1800.0);
    cases.push((
        format!("{specq} flat fading 1 Hz, 20 dB"),
        faded(specq, 1200.0, 1.0, 0.0, 0.0, 20.0, 7202),
        Box::new(move |r| {
            let mut v = psk_checks(&tq, r);
            for x in &r.ranked {
                if ["PSK-3", "PSK-6", "PSK-16"].contains(&x.label.as_str()) {
                    v.push(format!("{} {:.2} listed", x.label, x.confidence));
                }
            }
            v
        }),
    ));
    assert_none(&run(cases));
}
