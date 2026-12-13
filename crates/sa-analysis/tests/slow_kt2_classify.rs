//! Tester, K-4 second round sweeps (slow, release: `scripts/test.sh slow`).
//!
//! 1. FSK-2 with h 0.6–0.74 at 8–15 dB on four rates, three seeds: the −3 dB width rule
//!    (≤ 1.6 × shift for h < 0.75) must not lose them: h ≥ 0.65 is a confirmed FSK-2; at the
//!    h = 0.6 edge of the MSK tolerance a confirmed MSK/GMSK or a capped guess is accepted
//!    (reported). The width / shift margin is printed.
//!    BUG (K-4): FSK-2 8000 Hz, 1500 Hz, 50 Bd, shift 37 (h 0.74), 8 dB, seed 3 is a confident
//!    MSK/GMSK (0.78): the X^N pair (spacing 25 Hz) is confirmed although AOF measured the
//!    tones 1481.5 / 1518.2 Hz (h 0.73).
//! 2. GMSK with a low BT (0.25 / 0.3) on three rates: a confirmed MSK/GMSK.
//! 3. MFSK-3 / MFSK-5 at h 1, 1.5, 2 on three rates, 8–20 dB: never a confident wrong class
//!    (K-4); the MFSK recall is printed.

mod k_common;

use k_common::*;
use rayon::prelude::*;
use sa_analysis::classify::{GUESS_CAP, SignalClass};

struct Out {
    name: String,
    class: SignalClass,
    conf: f64,
    ratio: f64,
    shift_rel: f64,
    summary: String,
}

fn run(name: String, spec: String, shift: f64) -> Out {
    let a: Vec<&str> = spec.split_whitespace().collect();
    let r = auto(&make(&a));
    let ratio = r
        .features
        .occupied
        .as_ref()
        .map_or(f64::NAN, |o| (o.x3_db.1 - o.x3_db.0) / shift);
    let shift_rel = r
        .params
        .shift_hz
        .map_or(f64::INFINITY, |s| (s - shift).abs() / shift);
    Out {
        name,
        class: r.class,
        conf: r.confidence,
        ratio,
        shift_rel,
        summary: summary(&r),
    }
}

#[test]
fn fsk2_h_06_to_074_sweep() {
    let mut cases = Vec::new();
    for (sr, fc, baud) in [
        (8000, 1800, 300.0),
        (11025, 1800, 100.0),
        (48000, 9000, 1200.0),
        (8000, 1500, 50.0),
    ] {
        for h in [0.6, 0.65, 0.7, 0.72, 0.74] {
            for snr in [8, 10, 12, 15] {
                for seed in [1, 2, 3] {
                    let shift = h * baud;
                    cases.push((
                        format!("{sr}/{baud} h {h} {snr} dB s{seed}"),
                        format!(
                            "fsk --levels 2 --sr {sr} --dur 6 --freq {fc} --baud {baud} \
                             --shift {shift} --snr {snr} --seed {seed}"
                        ),
                        shift,
                        h,
                    ));
                }
            }
        }
    }
    let outs: Vec<(Out, f64)> = cases
        .into_par_iter()
        .map(|(n, s, shift, h)| (run(n, s, shift), h))
        .collect();
    let mut bad = Vec::new();
    let mut worst: f64 = 0.0;
    let mut worst_shift: f64 = 0.0;
    let (mut msk_at_06, mut lost_at_06) = (0, Vec::new());
    for (o, h) in &outs {
        println!(
            "{:32} → {:?} {:.2} width/shift {:.2}",
            o.name, o.class, o.conf, o.ratio
        );
        let edge = *h < 0.62;
        let confirmed = o.conf > GUESS_CAP;
        if confirmed && o.class == SignalClass::Fsk2 {
            worst = worst.max(o.ratio);
            worst_shift = worst_shift.max(o.shift_rel);
        } else if edge && confirmed && o.class == SignalClass::Msk {
            // h = 0.6: the edge of the MSK tolerance (h within 0.1 of ½), a related class.
            msk_at_06 += 1;
        } else if edge && (!confirmed || o.class == SignalClass::Unknown) {
            // h = 0.6 as a capped guess / unknown: allowed by K-4, reported as a recall loss.
            lost_at_06.push(format!("{} ({:?} {:.2})", o.name, o.class, o.conf));
        } else {
            // h ≥ 0.65: a confirmed FSK-2 is required; anything else (a confident MSK above
            // all) is a loss, a confident other class also a K-4 violation.
            bad.push(format!("{}: {}", o.name, o.summary));
        }
    }
    println!(
        "{} cases; largest −3 dB width / shift of a confirmed FSK-2 {worst:.2} (limit 1.6); \
         largest shift error {:.2} %; MSK/GMSK at h 0.6: {msk_at_06}; h 0.6 only a guess: {} {:?}",
        outs.len(),
        100.0 * worst_shift,
        lost_at_06.len(),
        lost_at_06
    );
    assert!(
        bad.is_empty(),
        "FSK-2 h 0.65–0.74 lost:\n{}",
        bad.join("\n")
    );
}

#[test]
fn gmsk_low_bt_sweep() {
    let mut cases = Vec::new();
    for (sr, fc, baud) in [
        (22050, 4000, 2400),
        (48000, 9000, 4800),
        (11025, 1800, 1200),
    ] {
        for bt in [0.25, 0.3] {
            for snr in [12, 15, 20] {
                for seed in [9, 10] {
                    cases.push((
                        format!("gmsk {sr}/{baud} bt {bt} {snr} dB s{seed}"),
                        format!(
                            "gmsk --bt {bt} --sr {sr} --dur 6 --freq {fc} --baud {baud} \
                             --snr {snr} --seed {seed}"
                        ),
                        baud as f64 / 2.0,
                    ));
                }
            }
        }
    }
    let outs: Vec<Out> = cases
        .into_par_iter()
        .map(|(n, s, shift)| run(n, s, shift))
        .collect();
    let mut bad = Vec::new();
    for o in &outs {
        println!("{:36} → {:?} {:.2}", o.name, o.class, o.conf);
        if o.class != SignalClass::Msk || o.conf <= GUESS_CAP {
            bad.push(format!("{}: {}", o.name, o.summary));
        }
    }
    assert!(
        bad.is_empty(),
        "GMSK low BT not a confirmed MSK:\n{}",
        bad.join("\n")
    );
}

#[test]
fn mfsk3_mfsk5_sweep_no_confident_wrong() {
    let mut cases = Vec::new();
    for levels in [3, 5] {
        for (sr, fc, baud) in [
            (8000, 1800, 100.0),
            (11025, 1800, 50.0),
            (48000, 9000, 600.0),
        ] {
            for hm in [1.0, 1.5, 2.0] {
                for snr in [8, 12, 20] {
                    for seed in [1, 2] {
                        let shift = hm * baud;
                        cases.push((
                            format!("mfsk{levels} {sr}/{baud} h {hm} {snr} dB s{seed}"),
                            format!(
                                "fsk --levels {levels} --sr {sr} --dur 6 --freq {fc} \
                                 --baud {baud} --shift {shift} --snr {snr} --seed {seed}"
                            ),
                            shift,
                            levels,
                        ));
                    }
                }
            }
        }
    }
    let outs: Vec<(Out, usize)> = cases
        .into_par_iter()
        .map(|(n, s, shift, l)| (run(n, s, shift), l))
        .collect();
    let mut wrong = Vec::new();
    let (mut hit3, mut n3, mut hit5, mut n5) = (0, 0, 0, 0);
    for (o, l) in &outs {
        println!("{:36} → {:?} {:.2}", o.name, o.class, o.conf);
        let hit = o.class == SignalClass::Mfsk && o.conf > GUESS_CAP;
        if *l == 3 {
            n3 += 1;
            hit3 += usize::from(hit);
        } else {
            n5 += 1;
            hit5 += usize::from(hit);
        }
        if !matches!(o.class, SignalClass::Mfsk | SignalClass::Unknown) && o.conf > GUESS_CAP {
            wrong.push(format!("{}: {}", o.name, o.summary));
        }
    }
    println!("confirmed MFSK-3 {hit3}/{n3}, MFSK-5 {hit5}/{n5}");
    assert!(
        wrong.is_empty(),
        "confident wrong answers on MFSK-3/5:\n{}",
        wrong.join("\n")
    );
}
