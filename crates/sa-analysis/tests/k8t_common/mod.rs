//! Tester, K-1 / K-4 / H-4 classifier known-issue fixes (X^N line symbols, QAM-32/64 never a
//! confirmed PSK, PSK-8 at 4 samples per symbol, RTTY RY not analog FM, C4FM tone spacing,
//! OQPSK Br): the case builders and checks shared by `k8t_classify.rs` (fast, a few cases)
//! and `slow_k8t_classify.rs` (the full sweeps, release). Seeds are the tester's (8xxxx), not
//! the developer's.
//!
//! Every builder returns the full case list; the fast file picks a few by name with
//! [`only`](crate::k7t_common::only).

#![allow(dead_code)]

use sa_analysis::classify::rules::FM_LABEL;
use sa_analysis::classify::{ClassifyResult, SignalClass};
use sa_core::Signal;

use crate::k_common::*;
use crate::k4t_common::*;
use crate::k7t_common::*;

/// The documented K-4 residual (REQUIREMENTS K-4, Known limits): a rect QPSK through
/// multipath whose X⁴ line and band centre are both a quarter Br off its carrier is a
/// confident QPSK at that carrier. `true` when every hard violation of `r` is exactly that.
pub fn quarter_br_residual(spec: &str, t: &Truth, r: &ClassifyResult, hard: &[String]) -> bool {
    if hard.is_empty() || !spec.contains("--multipath") || !spec.contains("--pulse rect") {
        return false;
    }
    if r.label != "QPSK" {
        return false;
    }
    let (Some(c), Some(tc)) = (r.params.carrier, t.carrier) else {
        return false;
    };
    let off = (c - tc).abs() / t.baud;
    (0.2..=0.3).contains(&off) && hard.iter().all(|h| h.starts_with("carrier"))
}

/// The truth of an OQPSK at `br` on `fc` (as `slow_k7_classify_followups.rs`): MSK or a
/// QPSK reading (K-4 Known limits: an OQPSK reads QPSK), Br the symbol rate or the bit rate.
pub fn oqpsk_truth(br: f64, fc: f64) -> Truth {
    Truth {
        ok: vec![(SignalClass::Msk, None), (SignalClass::Psk, Some("QPSK"))],
        br: vec![br, 2.0 * br],
        carrier: Some(fc),
        n_ary: vec![2, 4],
        shift: vec![br / 2.0, br],
        baud: br,
    }
}

/// QAM-32 / QAM-64 at several Br, sample rates, pulses and SNRs (clean channel), plus slow
/// two-path fading: no confident class but QAM (or unknown), the QAM alternative listed under
/// a PSK reading of ambiguous QAM evidence ([`qam_checks`]).
pub fn qam_cases() -> Vec<Case> {
    let mut cases: Vec<Case> = Vec::new();
    let mut seed = 81000u64;
    for m in [32u32, 64] {
        for (br, sr, fc, pulse) in [
            (600.0f64, 8000.0f64, 1700.0f64, "rrc --alpha 0.35"),
            (1200.0, 8000.0, 1800.0, "rrc --alpha 0.25"),
            (2400.0, 9600.0, 2400.0, "rrc --alpha 0.2"),
            (2400.0, 9600.0, 2400.0, "rect"),
            (1200.0, 4800.0, 1200.0, "rrc --alpha 0.35"),
            (3000.0, 48000.0, 10000.0, "rrc --alpha 0.35"),
        ] {
            for snr in [12.0f64, 18.0, 25.0, 35.0] {
                seed += 1;
                let spec = format!(
                    "qam --order {m} --sr {sr} --freq {fc} --baud {br} --pulse {pulse} --dur 4 \
                     --snr {snr} --seed {seed}"
                );
                cases.push((spec.clone(), mk(&spec), Box::new(qam_checks)));
            }
        }
        for (fd, frac, g2) in [(0.2f64, 0.0f64, 0.0f64), (0.5, 1.0, 0.5), (0.1, 0.5, 0.7)] {
            for snr in [18.0f64, 28.0] {
                seed += 1;
                let spec = format!(
                    "qam --order {m} --sr 8000 --freq 1800 --baud 1200 --pulse rrc --alpha 0.35 \
                     --dur 6 --seed {seed}"
                );
                let s = faded(&spec, 1200.0, fd, frac, g2, snr, seed);
                cases.push((
                    format!("{spec} fading {fd} Hz {frac} sym × {g2} {snr} dB"),
                    s,
                    Box::new(qam_checks),
                ));
            }
        }
    }
    cases
}

/// PSK-8 checks: the K-4 check (a confident answer is a PSK-8 with Br / carrier / n-Ary
/// right; never a confident QPSK) and, when the list names any PSK order, PSK-8 among them.
/// (A lone "unknown" guess passes: at 15 dB a rect PSK-8 at 4800 Hz may give X^N no line.)
pub fn psk8_listed_checks(t: &Truth, r: &ClassifyResult) -> Vec<String> {
    let mut v = psk_checks(t, r);
    let psk = r.ranked.iter().any(|x| x.class == SignalClass::Psk);
    if psk && !r.ranked.iter().any(|x| x.label == "PSK-8") {
        v.push("a PSK order listed, but not PSK-8".into());
    }
    v
}

/// PSK-8 at 4 samples per symbol (rect and RRC; 2400 Bd / 9600 Hz, 1200 Bd / 4800 Hz,
/// 3000 Bd / 12000 Hz, 2000 Bd / 8000 Hz) at 15 / 22 / 30 dB.
pub fn psk8_4sps_cases() -> Vec<Case> {
    let mut cases: Vec<Case> = Vec::new();
    let mut seed = 82000u64;
    for (br, sr, fc) in [
        (2400.0f64, 9600.0f64, 2400.0f64),
        (2400.0, 9600.0, 2000.0),
        (1200.0, 4800.0, 1200.0),
        (3000.0, 12000.0, 3300.0),
        (2000.0, 8000.0, 1900.0),
    ] {
        for pulse in ["rect", "rrc --alpha 0.35"] {
            for snr in [15.0f64, 22.0, 30.0] {
                seed += 1;
                let spec = format!(
                    "psk --order 8 --sr {sr} --freq {fc} --baud {br} --pulse {pulse} --dur 4 \
                     --snr {snr} --seed {seed}"
                );
                let t = Truth::psk(8, br, fc);
                cases.push((
                    spec.clone(),
                    mk(&spec),
                    Box::new(move |r| psk8_listed_checks(&t, r)),
                ));
            }
        }
    }
    cases
}

/// QPSK on carriers k·Br/8 (k = ±1, ±2) off a round frequency, clean channel and the
/// generator's multipath, rect and RRC, at three Br / sample rates: never a confident wrong
/// class / order / Br / carrier, except the documented quarter-Br multipath residual
/// ([`quarter_br_residual`], printed as "residual").
pub fn qpsk_offset_cases() -> Vec<(String, Truth, Signal)> {
    let mut cases = Vec::new();
    let mut seed = 83000u64;
    for (br, sr, base) in [
        (600.0f64, 8000.0f64, 1800.0f64),
        (1200.0, 9600.0, 2000.0),
        (2400.0, 12000.0, 3000.0),
    ] {
        for k in [-2.0f64, -1.0, 1.0, 2.0] {
            let fc = base + k * br / 8.0;
            for pulse in ["rect", "rrc --alpha 0.35"] {
                for mp in ["", " --multipath"] {
                    seed += 1;
                    let spec = format!(
                        "qpsk --sr {sr} --freq {fc} --baud {br} --pulse {pulse}{mp} --dur 4 \
                         --snr 20 --seed {seed}"
                    );
                    let s = mk(&spec);
                    cases.push((spec, Truth::psk(4, br, fc), s));
                }
            }
        }
    }
    cases
}

/// Classify the QPSK offset cases and return the failures (the residual printed, counted).
pub fn run_qpsk_offset(cases: Vec<(String, Truth, Signal)>) -> (Vec<String>, usize) {
    use rayon::prelude::*;
    let out: Vec<_> = cases
        .par_iter()
        .map(|(spec, t, s)| {
            let r = auto(s);
            let mut v = violations(t, &r);
            v.extend(invariants(&r));
            v.extend(qam_alternative(&r));
            let res = quarter_br_residual(spec, t, &r, &v);
            (spec.clone(), v, res, summary(&r))
        })
        .collect();
    let mut fails = Vec::new();
    let mut residual = 0;
    for (spec, v, res, s) in out {
        let flag = if v.is_empty() {
            "ok  "
        } else if res {
            residual += 1;
            "resid"
        } else {
            fails.push(format!("{spec}: {v:?}: {s}"));
            "FAIL"
        };
        println!("{flag} {spec}: {v:?}: {s}");
    }
    (fails, residual)
}

/// QPSK at 1800 Hz classified on an explicit band whose centre is ±Br/8 / ±Br/4 off the
/// carrier (band width 1.6·Br): no confident answer at the band centre's carrier.
pub fn qpsk_band_offset_cases() -> Vec<(String, f64, f64, Truth, Signal)> {
    let mut cases = Vec::new();
    let mut seed = 84000u64;
    for (br, sr, pulse) in [
        (1200.0f64, 8000.0f64, "rrc --alpha 0.35"),
        (600.0, 8000.0, "rect"),
        (1200.0, 9600.0, "rect"),
    ] {
        for k in [-2.0f64, -1.0, 1.0, 2.0] {
            seed += 1;
            let fc = 1800.0;
            let spec = format!(
                "qpsk --sr {sr} --freq {fc} --baud {br} --pulse {pulse} --dur 4 --snr 22 \
                 --seed {seed}"
            );
            let c = fc + k * br / 8.0;
            let (lo, hi) = (c - 0.8 * br, c + 0.8 * br);
            cases.push((
                format!("{spec} band {lo}..{hi}"),
                lo,
                hi,
                Truth::psk(4, br, fc),
                mk(&spec),
            ));
        }
    }
    cases
}

/// ITA-2 RY (R, Y alternating, 1.5 stop bits) at 45.45 / 50 / 75 Bd, shifts 170 / 425 /
/// 850 Hz, 12 s at `snrs`: never an analog FM (nor any confident class but FSK-2) anywhere in
/// the list above the guess cap; FSK-2 checks of `k7t_common`.
pub fn rtty_ry_cases(snrs: &[f64]) -> Vec<Case> {
    let mut cases: Vec<Case> = Vec::new();
    let mut seed = 85000u64;
    let ry = ita2_chars(&[ITA2_R, ITA2_Y]);
    for baud in [45.45f64, 50.0, 75.0] {
        for shift in [170.0f64, 425.0, 850.0] {
            for &snr in snrs {
                seed += 1;
                let t = Truth::fsk(2, baud, shift);
                cases.push((
                    format!("RTTY RY {baud} Bd shift {shift} {snr} dB seed {seed}"),
                    rtty(shift, baud, 12.0, &ry, Some(snr), seed),
                    Box::new(move |r| {
                        let mut v = fsk2_checks(&t, r);
                        for x in &r.ranked {
                            if x.class == SignalClass::Analog && confident(x.confidence) {
                                v.push(format!("confident {} {:.2}", x.label, x.confidence));
                            }
                        }
                        if r.label == FM_LABEL {
                            v.push(format!("top reading {} {:.2}", r.label, r.confidence));
                        }
                        v
                    }),
                ));
            }
        }
    }
    cases
}

/// C4FM (4800 Bd, tones ±600 / ±1800 Hz) at 24 / 48 / 96 kHz, clean (25 dB) and through
/// flat Rayleigh fading (0.3 / 1.5 Hz) and a two-path channel at 18 / 28 dB. Every MFSK
/// reading has its tone spacing within 3 % of 1200 Hz (what Apply writes as the shift), no
/// class but MFSK is confirmed.
pub fn c4fm_cases() -> Vec<Case> {
    let mut cases: Vec<Case> = Vec::new();
    let mut seed = 86000u64;
    for sr in [24000.0f64, 48000.0, 96000.0] {
        for (fd, frac, g2) in [
            (0.0f64, 0.0f64, 0.0f64),
            (0.3, 0.0, 0.0),
            (1.5, 0.0, 0.0),
            (0.7, 0.25, 0.5),
        ] {
            for snr in [18.0f64, 28.0] {
                seed += 1;
                let spec = format!("c4fm --sr {sr} --dur 5 --freq 7000 --seed {seed}");
                let s = if fd == 0.0 {
                    noisy(&mk(&spec), snr, seed)
                } else {
                    let d = (sr / 4800.0 * frac).round() as usize;
                    noisy(&two_path_fading(&mk(&spec), fd, d, g2, seed + 3), snr, seed)
                };
                cases.push((
                    format!("{spec} fading {fd} Hz {frac} sym × {g2} {snr} dB"),
                    s,
                    Box::new(c4fm_checks),
                ));
            }
        }
    }
    cases
}

/// C4FM check of [`c4fm_cases`].
pub fn c4fm_checks(r: &ClassifyResult) -> Vec<String> {
    let mut v = invariants(r);
    for x in &r.ranked {
        if confident(x.confidence) && !matches!(x.class, SignalClass::Mfsk | SignalClass::Unknown) {
            v.push(format!("confident wrong {} {:.2}", x.label, x.confidence));
        }
    }
    if r.class == SignalClass::Mfsk
        && !r
            .params
            .spacing_hz
            .is_some_and(|d| (d - 1200.0).abs() <= 0.03 * 1200.0)
    {
        v.push(format!("MFSK tone spacing {:?}", r.params.spacing_hz));
    }
    v
}

/// OQPSK (rect and RRC) at several Br / sample rates / carriers and SNRs: no confident wrong
/// class, Br (neither the symbol nor the bit rate) or carrier.
pub fn oqpsk_cases() -> Vec<(String, Truth, Signal)> {
    let mut cases = Vec::new();
    let mut seed = 87000u64;
    for (br, sr, fc) in [
        (300.0f64, 8000.0f64, 1500.0f64),
        (600.0, 8000.0, 1850.0),
        (1200.0, 9600.0, 2100.0),
        (1800.0, 12000.0, 3500.0),
        (2400.0, 9600.0, 2400.0),
        (2400.0, 12000.0, 3100.0),
    ] {
        for pulse in ["rect", "rrc --alpha 0.35"] {
            for snr in [15.0f64, 25.0] {
                seed += 1;
                let spec = format!(
                    "qpsk --oqpsk --sr {sr} --freq {fc} --baud {br} --pulse {pulse} --dur 4 \
                     --snr {snr} --seed {seed}"
                );
                let s = mk(&spec);
                cases.push((spec, oqpsk_truth(br, fc), s));
            }
        }
    }
    cases
}
