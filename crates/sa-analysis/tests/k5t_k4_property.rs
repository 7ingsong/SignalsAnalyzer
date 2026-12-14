//! Tester, K-4 property sweep (short, fast suite): 16 random PSK / QAM / OQPSK / π/4-DQPSK /
//! MSK / GMSK / FSK / MFSK signals through random echo / tilt / notch (gain ≤ 0.8) channels
//! at 0–30 dB. No answer above GUESS_CAP may be a wrong class (for PSK the wrong n-Ary or
//! π/4 label), and a confident answer's carrier is within 0.03·Br. The long sweep (400
//! signals, and the deep edge notches reported only) is `slow_k5t_k4_property.rs`.

mod k5t_common;
mod k_common;

use k5t_common::*;
use sa_gen::Rng;

#[test]
fn k4_never_confidently_wrong_short_sweep() {
    let mut r = Rng::new(0x5eed_0005);
    let cases: Vec<Case> = (0..16).map(|i| random_case(&mut r, i, false)).collect();
    let out: Vec<Outcome> = cases.iter().map(run).collect();
    let fails = report(&out);
    assert!(fails.is_empty(), "K-4 violations:\n{}", fails.join("\n"));
}
