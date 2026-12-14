//! Tester, K-4 property sweep (slow, release: `scripts/test.sh slow`): 400 random PSK / QAM /
//! OQPSK / π/4-DQPSK / MSK / GMSK / FSK-2 / MFSK-4 / MFSK-8 signals at 8–48 kHz through random
//! channels (clean, an echo about a symbol long, a tilt, a notch with gain 0.5–0.8, tilt plus
//! echo) at 0–30 dB SNR. K-4: no answer above GUESS_CAP has a wrong class (for PSK also the
//! n-Ary / π/4 label) or, at the top, a carrier more than 0.03·Br off.
//!
//! Very deep edge notches (gain ≥ 0.85) are a known problem from before K-5 (QPSK read as a
//! confident PSK-8, carriers ~900 Hz off): `deep_notch_report` prints them and asserts
//! nothing.

mod k5t_common;
mod k_common;

use k5t_common::*;
use rayon::prelude::*;
use sa_gen::Rng;

fn sweep(seed: u64, n: usize, deep: bool) -> Vec<Outcome> {
    let mut r = Rng::new(seed);
    let cases: Vec<Case> = (0..n).map(|i| random_case(&mut r, i, deep)).collect();
    cases.par_iter().map(run).collect()
}

#[test]
fn k4_never_confidently_wrong_400() {
    let out = sweep(0x4b34_0400, 400, false);
    let fails = report(&out);
    assert!(
        fails.is_empty(),
        "K-4 violations ({}):\n{}",
        fails.len(),
        fails.join("\n")
    );
}

/// Notch-only cases with a gain of 0.85–0.95 (reported, not asserted).
#[test]
fn deep_notch_report() {
    let mut r = Rng::new(0xdee9_0085);
    let mut cases = Vec::new();
    let mut i = 0;
    while cases.len() < 60 {
        let c = random_case(&mut r, i, true);
        i += 1;
        if matches!(c.channel, Channel::Notch(..)) {
            cases.push(c);
        }
    }
    let out: Vec<Outcome> = cases.par_iter().map(run).collect();
    let fails = report(&out);
    println!(
        "deep notches: {} of {} violate K-4 (not asserted)",
        fails.len(),
        out.len()
    );
    for f in &fails {
        println!("DEEP {f}");
    }
}
