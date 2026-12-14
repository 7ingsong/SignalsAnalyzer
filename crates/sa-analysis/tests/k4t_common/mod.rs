//! Tester, K-4 golden helpers: the truth of a synthetic signal and the K-4 check — no answer
//! above GUESS_CAP has a wrong class (for PSK also the label / n-Ary), and the parameters
//! "Apply to document" writes (K-5: Br, carrier, n-Ary, shift) are absent or right.
//!
//! Also synthesizers sa-gen has no generator for: a continuous-phase two-tone keying from an
//! arbitrary element sequence (biased data, ITA-2 frames with 1.5 stop bits).

#![allow(dead_code)]

use std::f64::consts::TAU;

use rayon::prelude::*;
use sa_analysis::classify::{ClassifyResult, GUESS_CAP, SignalClass};
use sa_core::Samples;
use sa_gen::Rng;

use crate::k_common::{auto, make, summary};

/// Tolerances of the Apply-relevant parameters.
pub const BR_TOL_REL: f64 = 0.01;
pub const CARRIER_TOL_BR: f64 = 0.03;
pub const SHIFT_TOL_REL: f64 = 0.05;

/// What a signal is. Empty parameter lists: that parameter is not checked.
#[derive(Debug, Clone)]
pub struct Truth {
    /// Acceptable (class, label) — `None` label: any label of that class.
    pub ok: Vec<(SignalClass, Option<&'static str>)>,
    /// Acceptable Br values (an OQPSK's symbol rate or its bit rate).
    pub br: Vec<f64>,
    pub carrier: Option<f64>,
    /// Acceptable n-Ary (PSK order, number of FSK tones).
    pub n_ary: Vec<u32>,
    /// Acceptable tone spacings ("Shift").
    pub shift: Vec<f64>,
    /// Symbol rate for the carrier tolerance.
    pub baud: f64,
}

impl Truth {
    pub fn psk(n: u32, br: f64, fc: f64) -> Self {
        let label = match n {
            2 => "BPSK",
            4 => "QPSK",
            8 => "PSK-8",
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

    /// FSK-2 / MFSK-m with tone spacing `shift`; the carrier is not checked (an FSK-2 has
    /// none, an even MFSK's is between two tones).
    pub fn fsk(m: u32, br: f64, shift: f64) -> Self {
        let class = if m == 2 {
            SignalClass::Fsk2
        } else {
            SignalClass::Mfsk
        };
        Truth {
            ok: vec![(class, None)],
            br: vec![br],
            carrier: None,
            n_ary: vec![m],
            shift: vec![shift],
            baud: br,
        }
    }

    /// MSK at `br` on `fc` (FSK-2 with h ≈ ½ accepted, K-4).
    pub fn msk(br: f64, fc: f64) -> Self {
        Truth {
            ok: vec![(SignalClass::Msk, None), (SignalClass::Fsk2, None)],
            br: vec![br],
            carrier: Some(fc),
            n_ary: vec![2],
            shift: vec![br / 2.0],
            baud: br,
        }
    }

    pub fn accepts(&self, class: SignalClass, label: &str) -> bool {
        class == SignalClass::Unknown
            || self
                .ok
                .iter()
                .any(|(c, l)| *c == class && l.is_none_or(|l| l == label))
    }
}

/// The shift Apply to document writes (`sa-app` `ParamsToApply::from_result`): the tone
/// spacing, else the shift of two tones.
pub fn applied_shift(r: &ClassifyResult) -> Option<f64> {
    let p = &r.params;
    p.spacing_hz
        .or(p.shift_hz.filter(|_| p.tone_count == Some(2)))
        .filter(|s| s.is_finite() && *s > 0.0)
}

/// The K-4 check of a result: `(hard, soft)`. Hard: an answer above GUESS_CAP with a wrong
/// class anywhere in the list, or a wrong Apply-relevant parameter under a confident top
/// answer. Soft: a wrong Apply-relevant parameter under a guess / "unknown" (Apply asks first).
pub fn check(t: &Truth, r: &ClassifyResult) -> (Vec<String>, Vec<String>) {
    let mut hard: Vec<String> = r
        .ranked
        .iter()
        .filter(|x| x.confidence > GUESS_CAP + 1e-9 && !t.accepts(x.class, &x.label))
        .map(|x| format!("confident wrong {} {:.2}", x.label, x.confidence))
        .collect();
    let pe = param_errors(t, r);
    if r.confidence > GUESS_CAP + 1e-9 && r.class != SignalClass::Unknown {
        hard.extend(pe);
        (hard, Vec::new())
    } else {
        (hard, pe)
    }
}

/// Hard violations only (soft ones printed).
pub fn violations(t: &Truth, r: &ClassifyResult) -> Vec<String> {
    let (hard, soft) = check(t, r);
    if !soft.is_empty() {
        println!("  soft (guess with wrong params): {soft:?}");
    }
    hard
}

/// Wrong Apply-relevant parameters (present but off). Absent is always fine.
pub fn param_errors(t: &Truth, r: &ClassifyResult) -> Vec<String> {
    let mut v = Vec::new();
    let p = &r.params;
    if let Some(b) = p.br.filter(|_| !t.br.is_empty())
        && !t.br.iter().any(|&tb| (b - tb).abs() <= BR_TOL_REL * tb)
    {
        v.push(format!("Br {b:.3} (truth {:?})", t.br));
    }
    if let (Some(c), Some(tc)) = (p.carrier, t.carrier)
        && (c - tc).abs() > CARRIER_TOL_BR * t.baud
    {
        v.push(format!(
            "carrier {c:.2} (truth {tc}, {:.3}·Br off)",
            (c - tc).abs() / t.baud
        ));
    }
    if let Some(n) = p.n_ary.filter(|n| *n >= 2)
        && !t.n_ary.contains(&n)
    {
        v.push(format!("n-Ary {n} (truth {:?})", t.n_ary));
    }
    if let Some(s) = applied_shift(r) {
        if t.shift.is_empty() {
            v.push(format!("shift {s:.2} on a signal without tones"));
        } else if !t
            .shift
            .iter()
            .any(|&ts| (s - ts).abs() <= SHIFT_TOL_REL * ts)
        {
            v.push(format!("shift {s:.2} (truth {:?})", t.shift));
        }
    }
    v
}

/// Assert no hard violations, with the summary.
pub fn assert_k4(t: &Truth, r: &ClassifyResult, what: &str) {
    let v = violations(t, r);
    assert!(v.is_empty(), "{what}: {v:?}: {}", summary(r));
}

/// A continuous-phase two-tone keying: `elems` are (mark, length in bits); mark is
/// `fc + shift/2`, space `fc − shift/2`.
pub fn two_tone(
    sr: f64,
    fc: f64,
    shift: f64,
    baud: f64,
    elems: &[(bool, f64)],
    amp: f64,
) -> Vec<f32> {
    let total: f64 = elems.iter().map(|e| e.1).sum();
    let n = (total / baud * sr) as usize;
    let mut out = Vec::with_capacity(n);
    let mut ph = 0.0f64;
    let (mut k, mut end) = (0usize, elems.first().map_or(0.0, |e| e.1) / baud);
    for i in 0..n {
        let t = i as f64 / sr;
        while t >= end && k + 1 < elems.len() {
            k += 1;
            end += elems[k].1 / baud;
        }
        let f = if elems[k].0 {
            fc + shift / 2.0
        } else {
            fc - shift / 2.0
        };
        out.push((amp * ph.cos()) as f32);
        ph = (ph + TAU * f / sr) % TAU;
    }
    out
}

/// Random bits with P(mark) = `p_mark`, one bit each.
pub fn biased_bits(n: usize, p_mark: f64, seed: u64) -> Vec<(bool, f64)> {
    let mut r = Rng::new(seed);
    (0..n).map(|_| (r.uniform() < p_mark, 1.0)).collect()
}

/// ITA-2 (Baudot) characters sent back to back: start (space, 1 bit), 5 random data bits,
/// stop (mark, `stop` bits).
pub fn ita2_frames(chars: usize, stop: f64, seed: u64) -> Vec<(bool, f64)> {
    let mut r = Rng::new(seed);
    let mut v = Vec::with_capacity(chars * 7);
    for _ in 0..chars {
        v.push((false, 1.0));
        for _ in 0..5 {
            v.push((r.uniform() < 0.5, 1.0));
        }
        v.push((true, stop));
    }
    v
}

pub fn samples(s: &sa_core::Signal) -> Vec<f32> {
    match &s.samples {
        Samples::Real(v) => v.to_vec(),
        Samples::Complex(_) => panic!("real expected"),
    }
}

pub fn rms(v: &[f32]) -> f64 {
    (v.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / v.len().max(1) as f64).sqrt()
}

pub fn fir(v: &[f32], taps: &[(usize, f64)]) -> Vec<f32> {
    (0..v.len())
        .map(|n| {
            let mut y = f64::from(v[n]);
            for &(d, g) in taps {
                if n >= d {
                    y += g * f64::from(v[n - d]);
                }
            }
            y as f32
        })
        .collect()
}

/// A case's name, `(hard, soft)` violations and summary.
type Checked = (String, (Vec<String>, Vec<String>), String);

/// Run cases in parallel, print each, and return the hard failures (soft ones — wrong params
/// under a guess — are printed as "soft").
pub fn sweep(cases: Vec<(String, Truth, sa_core::Signal)>) -> Vec<String> {
    let out: Vec<Checked> = cases
        .par_iter()
        .map(|(name, t, s)| {
            let r = auto(s);
            (name.clone(), check(t, &r), summary(&r))
        })
        .collect();
    let mut fails = Vec::new();
    for (name, (hard, soft), sum) in out {
        let flag = if !hard.is_empty() {
            "FAIL"
        } else if !soft.is_empty() {
            "soft"
        } else {
            "ok  "
        };
        println!("{flag} {name}: {hard:?} {soft:?}: {sum}");
        if !hard.is_empty() {
            fails.push(format!("{name}: {hard:?}: {sum}"));
        }
    }
    fails
}

pub fn psk_args(n: u32, sr: f64, fc: f64, br: f64, rrc: bool, snr: f64, seed: u64) -> Vec<String> {
    let mut a: Vec<String> = match n {
        2 => vec!["bpsk".into()],
        4 => vec!["qpsk".into()],
        _ => vec!["psk".into(), "--order".into(), "8".into()],
    };
    for x in [
        "--sr".to_string(),
        sr.to_string(),
        "--freq".into(),
        fc.to_string(),
        "--baud".into(),
        br.to_string(),
        "--pulse".into(),
        if rrc { "rrc" } else { "rect" }.into(),
        "--alpha".into(),
        "0.35".into(),
        "--dur".into(),
        "4".into(),
        "--snr".into(),
        snr.to_string(),
        "--seed".into(),
        seed.to_string(),
    ] {
        a.push(x);
    }
    if !rrc {
        a.retain(|x| x != "--alpha" && x != "0.35");
    }
    a
}

pub fn make_args(a: &[String]) -> sa_core::Signal {
    let v: Vec<&str> = a.iter().map(String::as_str).collect();
    make(&v)
}
