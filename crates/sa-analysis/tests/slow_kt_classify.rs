//! Tester, K-4 sweeps (slow, release: `scripts/test.sh slow`).
//!
//! 1. Low SNR (0, 3, 6 dB full band) over every generated family, several seeds: a wrong
//!    answer is never above the guess cap (0.45), "unknown" is always allowed.
//! 2. The MSK h rule on real signals: continuous-phase FSK-2 with h from 0.25 to 1.0 at
//!    several rates. Away from ½ (|h − ½| > 0.1) the answer is never a confident MSK; at h = ½
//!    MSK (or the related FSK-2) is the answer.

mod k_common;

use k_common::*;
use rayon::prelude::*;
use sa_analysis::classify::{GUESS_CAP, SignalClass};

struct Case {
    name: String,
    truth: SignalClass,
    args: String,
}

fn run(c: &Case) -> (SignalClass, f64, String, Vec<(SignalClass, f64)>) {
    let a: Vec<&str> = c.args.split_whitespace().collect();
    let r = auto(&make(&a));
    let ranked = r.ranked.iter().map(|x| (x.class, x.confidence)).collect();
    (r.class, r.confidence, summary(&r), ranked)
}

#[test]
fn low_snr_wrong_answers_stay_below_the_cap() {
    use SignalClass::*;
    let mut v = Vec::new();
    for snr in [0, 3, 6] {
        for seed in [1, 2] {
            let mut add = |name: &str, truth, spec: String| {
                v.push(Case {
                    name: format!("{name} {snr}dB s{seed}"),
                    truth,
                    args: format!("{spec} --snr {snr} --seed {seed}"),
                })
            };
            for order in [2, 4, 8] {
                add(
                    &format!("psk{order}"),
                    Psk,
                    format!(
                        "psk --order {order} --sr 8000 --dur 8 --freq 1800 --baud 1200 --pulse rrc"
                    ),
                );
            }
            add(
                "qam16",
                Qam,
                "qam --order 16 --sr 8000 --dur 8 --freq 1800 --baud 1200 --pulse rrc".into(),
            );
            add(
                "msk",
                Msk,
                "msk --sr 11025 --dur 8 --freq 1800 --baud 1200".into(),
            );
            add(
                "gmsk",
                Msk,
                "gmsk --sr 11025 --dur 8 --freq 1800 --baud 600 --bt 0.3".into(),
            );
            add(
                "fsk2",
                Fsk2,
                "fsk --levels 2 --sr 11025 --dur 8 --freq 1800 --baud 75 --shift 170".into(),
            );
            add(
                "mfsk8",
                Mfsk,
                "fsk --levels 8 --sr 11025 --dur 8 --freq 1800 --baud 125 --shift 250".into(),
            );
            add("ofdm", Ofdm, "ofdm --preset test2 --sr 8000 --dur 8".into());
            add(
                "pseudo",
                Multitone,
                "pseudo-ofdm --sr 8000 --dur 8 --freq 1000 --shift 31.25 --baud 15.625 --tones 32"
                    .into(),
            );
            add("tone", Cw, "tone --sr 8000 --dur 8 --freq 1000".into());
        }
    }
    let res: Vec<_> = v.par_iter().map(|c| (c, run(c))).collect();
    let mut bad = Vec::new();
    let mut right = 0;
    for (c, (cls, conf, s, _)) in &res {
        let ok = *cls == c.truth;
        right += usize::from(ok);
        println!(
            "{:26} → {:?} {:.2}{}",
            c.name,
            cls,
            conf,
            if ok { "" } else { "  (miss)" }
        );
        if !ok && *cls != Unknown && *conf > GUESS_CAP + 1e-9 {
            bad.push(format!("{}: {s}", c.name));
        }
    }
    println!("low SNR: top-1 {right}/{}", res.len());
    assert!(
        bad.is_empty(),
        "confident wrong answers at low SNR:\n{}",
        bad.join("\n")
    );
}

#[test]
fn fsk_h_sweep_and_the_msk_rule() {
    use SignalClass::*;
    let mut v = Vec::new();
    for (sr, baud) in [
        (11025, 300.0),
        (11025, 1200.0),
        (8000, 100.0),
        (48000, 2400.0),
    ] {
        for h in [0.25f64, 0.35, 0.38, 0.45, 0.5, 0.55, 0.62, 0.7, 0.8, 1.0] {
            for snr in [15, 25] {
                let shift = h * baud;
                v.push((
                    h,
                    Case {
                        name: format!("fsk2 sr {sr} {baud} Bd h {h} {snr}dB"),
                        truth: if h == 0.5 { Msk } else { Fsk2 },
                        args: format!(
                            "fsk --levels 2 --sr {sr} --dur 8 --freq 1800 --baud {baud} --shift {shift} --snr {snr}"
                        ),
                    },
                ));
            }
        }
    }
    let res: Vec<_> = v.par_iter().map(|(h, c)| (*h, c, run(c))).collect();
    let mut bad = Vec::new();
    for (h, c, (cls, conf, s, ranked)) in &res {
        let msk_conf = ranked.iter().find(|r| r.0 == Msk).map_or(0.0, |r| r.1);
        println!(
            "{:40} → {:?} {:.2}  (MSK {:.2})",
            c.name, cls, conf, msk_conf
        );
        if (h - 0.5).abs() > 0.1 + 1e-9 && msk_conf > GUESS_CAP + 1e-9 {
            bad.push(format!("{}: MSK {msk_conf:.2}: {s}", c.name));
        }
        if *h == 0.5 && !matches!(cls, Msk | Fsk2) {
            bad.push(format!("{}: h = ½ answered {cls:?}: {s}", c.name));
        }
        // Wrong answers outside the FSK-2 / MSK pair never confident.
        if !matches!(cls, Msk | Fsk2 | Unknown) && *conf > GUESS_CAP + 1e-9 {
            bad.push(format!("{}: {cls:?} {conf:.2}: {s}", c.name));
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}
