//! Tester, K-1…K-4 / T-25 classifier follow-ups: shared checks and signal builders of
//! `k7t_classify.rs` (fast, a small set) and `slow_k7t_classify.rs` (the sweeps).
//!
//! * [`invariants`]: the ranked list is ordered best first, its first entry is the reported
//!   class, every confidence / support is finite and in `[0, 1]`, a leading "unknown" is at most
//!   `GUESS_CAP`, a QAM guess of ambiguous QAM evidence has no n-Ary;
//! * [`qam_checks`]: a QAM never reads a confident PSK (or any confident class but QAM);
//!   ambiguous evidence lists the QAM alternative;
//! * [`psk_checks`]: a PSK never reads a confident wrong class / order / Br / carrier (the K-4
//!   check of `k4t_common`), and ambiguous QAM evidence lists the QAM alternative, a guess;
//! * [`fsk2_checks`]: an RTTY is FSK-2 or a guess, never an MFSK of more than 8 tones;
//! * builders: Rayleigh fading / static echo around `sa gen` signals, ITA-2 text, RY and LTRS
//!   idles.

#![allow(dead_code)]

use rayon::prelude::*;
use sa_analysis::classify::{ClassifyResult, GUESS_CAP, SignalClass};
use sa_core::Signal;

use crate::k_common::*;
use crate::k4t_common::*;

/// Slack of a "confident" comparison (confidences are rounded to 0.001).
pub const EPS: f64 = 1e-9;

/// `true` when the confidence is above `GUESS_CAP` (a confirmed answer).
pub fn confident(c: f64) -> bool {
    c > GUESS_CAP + EPS
}

/// The N of an `MFSK-N` label.
pub fn mfsk_n(label: &str) -> Option<usize> {
    label.strip_prefix("MFSK-").and_then(|n| n.parse().ok())
}

/// The structural invariants of a result (empty: all hold).
pub fn invariants(r: &ClassifyResult) -> Vec<String> {
    let mut v = Vec::new();
    if r.ranked.is_empty() {
        v.push("empty ranked list".into());
        return v;
    }
    let first = &r.ranked[0];
    if first.class != r.class || first.label != r.label || first.confidence != r.confidence {
        v.push(format!(
            "first ranked {} {:.3} is not the reported {} {:.3}",
            first.label, first.confidence, r.label, r.confidence
        ));
    }
    for (i, x) in r.ranked.iter().enumerate() {
        if !(x.confidence.is_finite() && (0.0..=1.0).contains(&x.confidence)) {
            v.push(format!(
                "{}: confidence {} outside [0, 1]",
                x.label, x.confidence
            ));
        }
        if !(x.support.is_finite() && (0.0..=1.0).contains(&x.support)) {
            v.push(format!("{}: support {} outside [0, 1]", x.label, x.support));
        }
        if i > 0 && x.confidence > r.ranked[i - 1].confidence + EPS {
            v.push(format!(
                "not ordered: {} {:.3} after {} {:.3}",
                x.label,
                x.confidence,
                r.ranked[i - 1].label,
                r.ranked[i - 1].confidence
            ));
        }
        if x.evidence.is_empty() && x.class != SignalClass::Unknown {
            v.push(format!("{}: no evidence", x.label));
        }
    }
    if r.class == SignalClass::Unknown && confident(r.confidence) {
        v.push(format!(
            "leading unknown {:.3} above GUESS_CAP",
            r.confidence
        ));
    }
    let xn = r.tools.harmonics.as_ref();
    if r.class == SignalClass::Qam
        && xn.is_some_and(|x| x.qam_unsettled.is_some() && !x.qam_hint)
        && r.params.n_ary.is_some()
    {
        v.push(format!(
            "QAM guess of ambiguous evidence with n-Ary {:?}",
            r.params.n_ary
        ));
    }
    // The ambiguous QAM evidence is never a confirmed QAM.
    if xn.is_some_and(|x| x.qam_unsettled.is_some() && !x.qam_hint)
        && r.ranked
            .iter()
            .any(|x| x.class == SignalClass::Qam && confident(x.confidence))
    {
        v.push("confirmed QAM from ambiguous QAM evidence".into());
    }
    v
}

/// The QAM alternative check: X^N's ambiguous QAM evidence (`qam_unsettled`) with a PSK
/// guess on top lists a QAM guess (none when no PSK reading was made from the line).
pub fn qam_alternative(r: &ClassifyResult) -> Vec<String> {
    let unsettled = r
        .tools
        .harmonics
        .as_ref()
        .is_some_and(|x| x.qam_unsettled.is_some() && !x.qam_hint);
    let psk_top = r.ranked.iter().find(|x| x.class == SignalClass::Psk);
    let qam = r.ranked.iter().find(|x| x.class == SignalClass::Qam);
    let mut v = Vec::new();
    if unsettled && psk_top.is_some() && qam.is_none() {
        v.push("ambiguous QAM evidence and a PSK reading, but no QAM alternative".into());
    }
    if unsettled && psk_top.is_some_and(|p| confident(p.confidence)) {
        v.push("ambiguous QAM evidence, yet a confirmed PSK".into());
    }
    v
}

/// QAM signal: no confident class but QAM (or unknown), invariants, the QAM alternative.
pub fn qam_checks(r: &ClassifyResult) -> Vec<String> {
    let mut v = invariants(r);
    v.extend(qam_alternative(r));
    for x in &r.ranked {
        if confident(x.confidence) && !matches!(x.class, SignalClass::Qam | SignalClass::Unknown) {
            v.push(format!("confident wrong {} {:.2}", x.label, x.confidence));
        }
    }
    v
}

/// PSK signal: the K-4 check against `t`, the invariants and the QAM alternative.
pub fn psk_checks(t: &Truth, r: &ClassifyResult) -> Vec<String> {
    let mut v = violations(t, r);
    v.extend(invariants(r));
    v.extend(qam_alternative(r));
    v
}

/// RTTY: no MFSK of more than 8 tones anywhere in the list, no confident class but FSK-2,
/// the shift and Br right under a confident answer, the invariants.
pub fn fsk2_checks(t: &Truth, r: &ClassifyResult) -> Vec<String> {
    let mut v = violations(t, r);
    v.extend(invariants(r));
    for x in &r.ranked {
        if x.class == SignalClass::Mfsk && mfsk_n(&x.label).is_some_and(|n| n > 8) {
            v.push(format!("{} {:.2} listed", x.label, x.confidence));
        }
    }
    v
}

/// A case: name, signal, check.
pub type Case = (
    String,
    Signal,
    Box<dyn Fn(&ClassifyResult) -> Vec<String> + Sync>,
);

/// Classify every case in parallel; print each and return the failures.
pub fn run(cases: Vec<Case>) -> Vec<String> {
    let out: Vec<(String, Vec<String>, String)> = cases
        .par_iter()
        .map(|(n, s, chk)| {
            let r = auto(s);
            (n.clone(), chk(&r), summary(&r))
        })
        .collect();
    let mut fails = Vec::new();
    for (n, v, s) in out {
        println!(
            "{} {n}: {v:?}: {s}",
            if v.is_empty() { "ok  " } else { "FAIL" }
        );
        if !v.is_empty() {
            fails.push(format!("{n}: {v:?}: {s}"));
        }
    }
    fails
}

/// Assert no failures.
pub fn assert_none(fails: &[String]) {
    assert!(
        fails.is_empty(),
        "{} failures:\n{}",
        fails.len(),
        fails.join("\n")
    );
}

/// `sa gen` from a spec string.
pub fn mk(spec: &str) -> Signal {
    let a: Vec<&str> = spec.split_whitespace().collect();
    make(&a)
}

/// `spec` through two-path Rayleigh fading (Doppler `fd`, path 2 `frac` symbols of `br` late
/// at amplitude `g2`), then noise at `snr` dB.
pub fn faded(spec: &str, br: f64, fd: f64, frac: f64, g2: f64, snr: f64, seed: u64) -> Signal {
    let s = mk(spec);
    let d = (s.info.sample_rate / br * frac).round() as usize;
    noisy(&two_path_fading(&s, fd, d, g2, seed + 3), snr, seed)
}

/// `spec` (real) through one static echo of `frac` symbols, gain `g`, then noise.
pub fn echoed(spec: &str, br: f64, frac: f64, g: f64, snr: f64, seed: u64) -> Signal {
    let s = mk(spec);
    let sr = s.info.sample_rate;
    let d = (sr / br * frac).round() as usize;
    noisy(&real(fir(&samples(&s), &[(d, g)]), sr), snr, seed)
}

/// ITA-2 characters back to back (start, 5 bits LSB first as given, 1.5 stop bits).
pub fn ita2_chars(chars: &[[u8; 5]]) -> Vec<(bool, f64)> {
    let mut v = Vec::with_capacity(chars.len() * 7);
    for c in chars {
        v.push((false, 1.0));
        for &b in c {
            v.push((b == 1, 1.0));
        }
        v.push((true, 1.5));
    }
    v
}

/// ITA-2 R (01010) and Y (10101), the RY test pattern.
pub const ITA2_R: [u8; 5] = [0, 1, 0, 1, 0];
pub const ITA2_Y: [u8; 5] = [1, 0, 1, 0, 1];
/// LTRS (11111), the usual idle.
pub const ITA2_LTRS: [u8; 5] = [1; 5];

/// Sample rate and centre of the RTTY signals.
pub const RTTY_SR: f64 = 8000.0;
pub const RTTY_FC: f64 = 1500.0;

/// An RTTY of `secs` seconds at [`RTTY_SR`] on [`RTTY_FC`] from an element sequence repeated
/// as needed, then noise (`snr` None: clean).
pub fn rtty(
    shift: f64,
    baud: f64,
    secs: f64,
    elems: &[(bool, f64)],
    snr: Option<f64>,
    seed: u64,
) -> Signal {
    let per: f64 = elems.iter().map(|e| e.1).sum();
    let reps = ((secs * baud) / per).ceil() as usize;
    let all: Vec<(bool, f64)> = elems
        .iter()
        .copied()
        .cycle()
        .take(reps * elems.len())
        .collect();
    let s = real(two_tone(RTTY_SR, RTTY_FC, shift, baud, &all, 0.4), RTTY_SR);
    match snr {
        Some(x) => noisy(&s, x, seed),
        None => s,
    }
}

/// An RTTY sending random ITA-2 text (1.5 stop bits), as [`rtty`].
pub fn rtty_text(shift: f64, baud: f64, secs: f64, snr: Option<f64>, seed: u64) -> Signal {
    let chars = (secs * baud / 7.5).ceil() as usize;
    rtty(shift, baud, secs, &ita2_frames(chars, 1.5, seed), snr, seed)
}

/// A PSK truth of any order (BPSK / QPSK / PSK-N).
pub fn psk_truth(n: u32, br: f64, fc: f64) -> Truth {
    let label: &'static str = match n {
        2 => "BPSK",
        4 => "QPSK",
        8 => "PSK-8",
        3 => "PSK-3",
        6 => "PSK-6",
        16 => "PSK-16",
        _ => unreachable!(),
    };
    Truth {
        ok: vec![(SignalClass::Psk, Some(label))],
        br: vec![br],
        carrier: Some(fc),
        n_ary: vec![n],
        shift: vec![],
        baud: br,
    }
}

/// The `sa gen` kind of a PSK order.
pub fn psk_kind(n: u32) -> String {
    match n {
        2 => "bpsk".into(),
        4 => "qpsk".into(),
        n => format!("psk --order {n}"),
    }
}

/// The cases whose name contains none of `known`.
pub fn without(cases: Vec<Case>, known: &[&str]) -> Vec<Case> {
    cases
        .into_iter()
        .filter(|c| !known.iter().any(|k| c.0.contains(k)))
        .collect()
}

/// The cases whose name contains one of `known` (each must match at least one case).
pub fn only(cases: Vec<Case>, known: &[&str]) -> Vec<Case> {
    for k in known {
        assert!(
            cases.iter().any(|c| c.0.contains(k)),
            "no case matches {k:?}"
        );
    }
    cases
        .into_iter()
        .filter(|c| known.iter().any(|k| c.0.contains(k)))
        .collect()
}
