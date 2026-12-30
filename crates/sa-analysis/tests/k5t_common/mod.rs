//! Tester, K-4 property sweep helpers: random linear / FM signals (PSK, QAM, OQPSK,
//! π/4-DQPSK, MSK / GMSK, FSK-2, MFSK) through random channels (echo, tilt, notch, tilt +
//! echo) at an SNR of 0–30 dB, and the K-4 check: no answer above GUESS_CAP has a wrong class
//! (for PSK also the wrong n-Ary / π/4 label), and a confident answer's carrier is within
//! 0.03·Br of the truth.
//!
//! The channels are FIRs applied in code: `y[n] = x[n] + Σ g·x[n − d]`.

#![allow(dead_code)]

use sa_analysis::classify::{ClassifyResult, GUESS_CAP, SignalClass};
use sa_core::{Samples, Signal};
use sa_gen::Rng;

use crate::k_common::{auto, make, noisy, real, summary};

/// The modulation of a case.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Kind {
    Bpsk,
    Qpsk,
    Psk8,
    Qam16,
    Oqpsk,
    Pi4,
    Msk,
    Gmsk,
    Fsk2,
    Mfsk(u32),
}

/// The channel of a case.
#[derive(Debug, Clone, PartialEq)]
pub enum Channel {
    Clean,
    /// An echo about a symbol long.
    Echo(usize, f64),
    /// An echo one sample late (a tilted band).
    Tilt(f64),
    /// A strong short echo: notches (at `(2k+1)·sr/(2d)`), possibly at a band edge.
    Notch(usize, f64),
    /// Tilt plus an echo.
    TiltEcho(f64, usize, f64),
}

impl Channel {
    pub fn taps(&self) -> Vec<(usize, f64)> {
        match *self {
            Channel::Clean => vec![],
            Channel::Echo(d, g) | Channel::Notch(d, g) => vec![(d, g)],
            Channel::Tilt(g) => vec![(1, g)],
            Channel::TiltEcho(g1, d, g) => vec![(1, g1), (d, g)],
        }
    }

    /// The strongest echo gain (|g|).
    pub fn depth(&self) -> f64 {
        self.taps().iter().map(|t| t.1.abs()).fold(0.0, f64::max)
    }
}

#[derive(Debug, Clone)]
pub struct Case {
    pub name: String,
    pub spec: String,
    pub kind: Kind,
    pub sr: f64,
    pub fc: f64,
    pub baud: f64,
    pub channel: Channel,
    pub snr: f64,
    pub seed: u64,
}

fn pick<T: Copy>(r: &mut Rng, v: &[T]) -> T {
    v[((r.uniform() * v.len() as f64) as usize).min(v.len() - 1)]
}

fn unif(r: &mut Rng, a: f64, b: f64) -> f64 {
    a + (b - a) * r.uniform()
}

/// The `i`-th random case; `deep_notch`: notches have a gain of 0.85–0.95 (else 0.5–0.8).
pub fn random_case(r: &mut Rng, i: usize, deep_notch: bool) -> Case {
    let kinds = [
        Kind::Bpsk,
        Kind::Qpsk,
        Kind::Psk8,
        Kind::Qam16,
        Kind::Oqpsk,
        Kind::Pi4,
        Kind::Msk,
        Kind::Gmsk,
        Kind::Fsk2,
        Kind::Mfsk(4),
        Kind::Mfsk(8),
    ];
    let kind = pick(r, &kinds);
    let sr: f64 = pick(r, &[8000.0, 11025.0, 16000.0, 22050.0, 24000.0, 48000.0]);
    let seed = 1000 + i as u64 * 7 + (r.uniform() * 1000.0) as u64;
    let snr: f64 = (unif(r, 0.0, 30.0) * 2.0).round() / 2.0;
    let (baud, span, mut spec) = match kind {
        Kind::Fsk2 | Kind::Mfsk(_) => {
            let m = match kind {
                Kind::Mfsk(m) => m,
                _ => 2,
            };
            let baud = pick(r, &[50.0, 75.0, 100.0, 150.0, 200.0, 300.0]);
            // h ≥ 0.8 (FSK-2) or 1, 2 (MFSK): clear of the MSK rule.
            let h = if m == 2 {
                pick(r, &[0.8, 1.0, 1.5, 2.0, 3.0])
            } else {
                pick(r, &[1.0, 2.0])
            };
            let shift = h * baud;
            let span = f64::from(m - 1) * shift + 2.0 * baud;
            (
                baud,
                span,
                format!("fsk --levels {m} --baud {baud} --shift {shift}"),
            )
        }
        Kind::Msk | Kind::Gmsk => {
            let baud: f64 = pick::<f64>(r, &[300.0, 600.0, 1200.0, 2400.0]).min(sr / 6.0);
            let s = if kind == Kind::Msk {
                format!("msk --baud {baud}")
            } else {
                format!("gmsk --baud {baud} --bt {}", pick(r, &[0.3, 0.5]))
            };
            (baud, 1.5 * baud, s)
        }
        _ => {
            let baud: f64 =
                pick::<f64>(r, &[300.0, 600.0, 1200.0, 1800.0, 2400.0, 3600.0]).min(sr / 4.0);
            let rrc = r.uniform() < 0.7;
            let alpha = pick(r, &[0.2, 0.35, 0.5, 0.8]);
            let pulse = if rrc {
                format!("--pulse rrc --alpha {alpha}")
            } else {
                "--pulse rect".to_string()
            };
            let span = if rrc {
                (1.0 + alpha) * baud
            } else {
                3.0 * baud
            };
            let s = match kind {
                Kind::Bpsk => format!("bpsk --baud {baud} {pulse}"),
                Kind::Qpsk => format!("qpsk --baud {baud} {pulse}"),
                Kind::Psk8 => format!("psk8 --baud {baud} {pulse}"),
                Kind::Qam16 => format!("qam16 --baud {baud} {pulse}"),
                Kind::Oqpsk => format!("qpsk --oqpsk --baud {baud} {pulse}"),
                Kind::Pi4 => format!("pi4-dqpsk --baud {baud} {pulse}"),
                _ => unreachable!(),
            };
            (baud, span, s)
        }
    };
    // The carrier: the band inside (0.04·sr, 0.46·sr).
    let lo = 0.04 * sr + span / 2.0;
    let hi = 0.46 * sr - span / 2.0;
    let fc = if hi > lo {
        unif(r, lo, hi).round()
    } else {
        (sr / 4.0).round()
    };
    let sps = sr / baud;
    let channel = match (r.uniform() * 5.0) as usize {
        0 => Channel::Clean,
        1 => {
            let d = ((sps * unif(r, 0.3, 1.2)).round() as usize).clamp(2, 400);
            Channel::Echo(d, (unif(r, 0.2, 0.6) * 100.0).round() / 100.0)
        }
        2 => {
            let g = (unif(r, 0.3, 0.7) * 100.0).round() / 100.0;
            Channel::Tilt(if r.uniform() < 0.5 { g } else { -g })
        }
        3 => {
            let g = if deep_notch {
                pick(r, &[0.85, 0.9, 0.95])
            } else {
                (unif(r, 0.5, 0.8) * 100.0).round() / 100.0
            };
            Channel::Notch(pick(r, &[3, 4, 5, 6, 8, 10, 12]), g)
        }
        _ => {
            let g1 = (unif(r, 0.3, 0.6) * 100.0).round() / 100.0;
            let d = ((sps * unif(r, 0.5, 1.2)).round() as usize).clamp(3, 400);
            Channel::TiltEcho(g1, d, (unif(r, 0.2, 0.5) * 100.0).round() / 100.0)
        }
    };
    spec = format!("{spec} --sr {sr} --freq {fc} --dur 4 --seed {seed}");
    Case {
        name: format!("#{i} {kind:?} {sr} {fc} {baud} {channel:?} {snr} dB"),
        spec,
        kind,
        sr,
        fc,
        baud,
        channel,
        snr,
        seed,
    }
}

/// `y[n] = x[n] + Σ g·x[n−d]`.
pub fn fir(s: &Signal, taps: &[(usize, f64)]) -> Signal {
    if taps.is_empty() {
        return s.clone();
    }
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

pub fn signal(c: &Case) -> Signal {
    let a: Vec<&str> = c.spec.split_whitespace().collect();
    noisy(&fir(&make(&a), &c.channel.taps()), c.snr, c.seed)
}

/// Whether a ranked answer (class, label) is right for the truth.
pub fn acceptable(kind: Kind, class: SignalClass, label: &str) -> bool {
    use SignalClass::*;
    // "MSK/OQPSK-like" (a PSK class) names MSK and OQPSK alike (K-1).
    if label == "MSK/OQPSK-like" && matches!(kind, Kind::Msk | Kind::Gmsk | Kind::Oqpsk) {
        return true;
    }
    match kind {
        Kind::Bpsk => class == Psk && label == "BPSK",
        Kind::Qpsk => class == Psk && label == "QPSK",
        Kind::Psk8 => class == Psk && label == "PSK-8",
        Kind::Qam16 => class == Qam,
        // "MSK/OQPSK-like" / "MSK/GMSK" (K-1, K-4), or a QPSK.
        Kind::Oqpsk => class == Msk || (class == Psk && label == "QPSK"),
        Kind::Pi4 => class == Psk && label == "π/4-DQPSK",
        // An MSK on which ADP locks at 2·Br is an FSK-2 (K-4, a known recall loss).
        Kind::Msk | Kind::Gmsk => class == Msk || class == Fsk2,
        Kind::Fsk2 => class == Fsk2,
        Kind::Mfsk(_) => class == Mfsk,
    }
}

#[derive(Debug, Clone)]
pub struct Outcome {
    pub case: Case,
    pub label: String,
    pub conf: f64,
    /// Confident (> GUESS_CAP) wrong answers anywhere in the list.
    pub wrong: Vec<String>,
    /// A confident top answer's carrier error (× Br), when it reports one.
    pub carrier_err_br: Option<f64>,
    /// The top answer is right (any confidence).
    pub top_right: bool,
    pub summary: String,
}

impl Outcome {
    pub fn carrier_bad(&self) -> bool {
        self.carrier_err_br.is_some_and(|e| e > 0.03)
    }
    pub fn fails(&self) -> bool {
        !self.wrong.is_empty() || self.carrier_bad()
    }
}

pub fn check(c: &Case, r: &ClassifyResult) -> Outcome {
    let wrong = r
        .ranked
        .iter()
        .filter(|x| x.confidence > GUESS_CAP + 1e-9 && x.class != SignalClass::Unknown)
        .filter(|x| !acceptable(c.kind, x.class, &x.label))
        .map(|x| format!("{} {:.2}", x.label, x.confidence))
        .collect();
    let carrier_err_br = (r.confidence > GUESS_CAP + 1e-9)
        .then_some(r.params.carrier)
        .flatten()
        .map(|fc| (fc - c.fc).abs() / c.baud);
    Outcome {
        case: c.clone(),
        label: r.label.clone(),
        conf: r.confidence,
        wrong,
        carrier_err_br,
        top_right: acceptable(c.kind, r.class, &r.label),
        summary: summary(r),
    }
}

pub fn run(c: &Case) -> Outcome {
    check(c, &auto(&signal(c)))
}

/// Print a sweep's table and statistics; returns the failing lines.
pub fn report(out: &[Outcome]) -> Vec<String> {
    let mut fails = Vec::new();
    let mut confident = 0;
    let mut right = 0;
    for o in out {
        let flag = if o.fails() {
            "FAIL"
        } else if o.conf > GUESS_CAP {
            "conf"
        } else {
            "    "
        };
        println!(
            "{flag} {:<70} -> {} ({:.2}) carrier err {}",
            o.case.name,
            o.label,
            o.conf,
            o.carrier_err_br
                .map_or("-".into(), |e| format!("{e:.4}·Br"))
        );
        if o.conf > GUESS_CAP {
            confident += 1;
        }
        if o.top_right {
            right += 1;
        }
        if o.fails() {
            fails.push(format!(
                "{} [{}]: wrong {:?}, carrier err {:?}·Br: {}",
                o.case.name, o.case.spec, o.wrong, o.carrier_err_br, o.summary
            ));
        }
    }
    println!(
        "{} cases: {} confident, top right {} ({:.0} %), K-4 failures {}",
        out.len(),
        confident,
        right,
        100.0 * right as f64 / out.len().max(1) as f64,
        fails.len()
    );
    fails
}
