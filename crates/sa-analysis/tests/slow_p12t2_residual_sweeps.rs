//! Slow sweeps of the tester's second round on the P-12 residual-carrier follow-ups (the
//! fast suite runs reduced sets in `p12t2_tester.rs`; shared code `p12t2_common`):
//! - drifting residual carriers at rates the developer's sweep does not use (±1 / ±2 / ±8
//!   Hz/s) on BPSK / QPSK / 8-PSK with 5 / 10 % in the carrier, seeds 47…51;
//! - unmodulated preambles of 500…4000 symbols (around the running mean's 512 and the
//!   release's 1024) before data with a residual carrier; 256 / 384 symbols: BUG, ignored;
//! - carrier-dominated PSKs (50 / 60 %) after a preamble: BUG (22 of 576 cleaned), ignored.

mod ht_common;
mod p12t2_common;
mod p12t_common;

use ht_common::Mod;
use p12t2_common::*;
use sa_analysis::phaseplane::PllSpeed;
use std::collections::BTreeSet;

/// The runs of `slow_drift_rates_on_bpsk_qpsk_8psk` that main (baada8f) does not follow
/// (or a QPSK / 8-PSK it does not clean, or a BPSK it cleans), as `drift_cases` names them.
const MAIN_DRIFT_FAILED: &[&str] = &[
    "8-PSK 14 dB 0.05 +8 Hz/s Hard eq false seed 47",
    "8-PSK 14 dB 0.05 +8 Hz/s Hard eq false seed 48",
    "8-PSK 14 dB 0.05 +8 Hz/s Hard eq false seed 49",
    "8-PSK 14 dB 0.05 +8 Hz/s Hard eq false seed 50",
    "8-PSK 14 dB 0.05 +8 Hz/s Hard eq false seed 51",
    "8-PSK 14 dB 0.05 -8 Hz/s Hard eq false seed 50",
    "8-PSK 14 dB 0.1 +2 Hz/s Hard eq false seed 50",
    "8-PSK 14 dB 0.1 +2 Hz/s Hard eq false seed 51",
    "8-PSK 14 dB 0.1 +8 Hz/s Hard eq false seed 47",
    "8-PSK 14 dB 0.1 +8 Hz/s Hard eq false seed 48",
    "8-PSK 14 dB 0.1 +8 Hz/s Hard eq false seed 49",
    "8-PSK 14 dB 0.1 +8 Hz/s Hard eq false seed 50",
    "8-PSK 14 dB 0.1 +8 Hz/s Hard eq false seed 51",
    "8-PSK 14 dB 0.1 +8 Hz/s Hard eq true seed 47",
    "8-PSK 14 dB 0.1 +8 Hz/s Hard eq true seed 50",
    "8-PSK 14 dB 0.1 +8 Hz/s Hard eq true seed 51",
    "8-PSK 14 dB 0.1 -2 Hz/s Hard eq false seed 49",
    "8-PSK 14 dB 0.1 -8 Hz/s Hard eq false seed 47",
    "8-PSK 14 dB 0.1 -8 Hz/s Hard eq false seed 49",
    "8-PSK 14 dB 0.1 -8 Hz/s Hard eq true seed 51",
    "QPSK 12 dB 0.05 +1 Hz/s Hard eq true seed 50",
    "QPSK 12 dB 0.05 -1 Hz/s Hard eq true seed 50",
    "QPSK 12 dB 0.05 -1 Hz/s Medium eq true seed 50",
    "QPSK 12 dB 0.05 -2 Hz/s Hard eq true seed 49",
    "QPSK 12 dB 0.05 -2 Hz/s Hard eq true seed 50",
    "QPSK 12 dB 0.05 -8 Hz/s Hard eq true seed 47",
];

/// Drifting residual carriers (10 s from 10 Hz off): BPSK at 10 dB, QPSK at 12 dB and 8-PSK at
/// 14 dB with 5 / 10 % in the carrier, ±1 / ±2 / ±8 Hz/s, seeds 47…51, Hard (and Medium at
/// ±1 Hz/s for QPSK / 8-PSK), with and without the equalizer (440 runs). A run fails as in
/// `drift_cases` (more than the speed's limit off after 1.5 s, a QPSK / 8-PSK not cleaned, a
/// BPSK cleaned). Every failure must also fail on main (`MAIN_DRIFT_FAILED`): the follow-ups
/// lose nothing main follows. The failures are printed and counted. Measured: 15 of 440 (main
/// 26): 8-PSK 5 % at +8 Hz/s without the equalizer (no AFC line, ≈ 88 Hz off), 8-PSK 10 % at
/// ±2 Hz/s Hard without the equalizer on seeds 49…51 (an AFC line, then lost: 20…25 Hz off;
/// fine with the equalizer), 8-PSK 10 % −8 Hz/s seed 49, and QPSK 5 % with the equalizer
/// followed but not cleaned (6 runs).
#[test]
fn slow_drift_rates_on_bpsk_qpsk_8psk() {
    let mut cases = Vec::new();
    for (m, esn0) in [(Mod::Bpsk, 10.0), (Mod::Qpsk, 12.0), (Mod::Psk8, 14.0)] {
        for resid in [0.05, 0.1] {
            for rate in [1.0f64, -1.0, 2.0, -2.0, 8.0, -8.0] {
                for seed in 47..=51 {
                    let mut speeds = vec![PllSpeed::Hard];
                    if rate.abs() == 1.0 && m != Mod::Bpsk {
                        speeds.push(PllSpeed::Medium);
                    }
                    for pll in speeds {
                        for eq in [false, true] {
                            cases.push((m, esn0, resid, rate, pll, eq, seed));
                        }
                    }
                }
            }
        }
    }
    let (fails, lines) = drift_cases(&cases);
    lines.iter().for_each(|l| println!("{l}"));
    let main: BTreeSet<&str> = MAIN_DRIFT_FAILED.iter().copied().collect();
    let lost: Vec<&String> = fails
        .iter()
        .filter(|f| !main.contains(f.split(':').next().unwrap_or("")))
        .collect();
    println!(
        "FAILED {} of {} (main {})",
        fails.len(),
        lines.len(),
        main.len()
    );
    for f in &fails {
        println!("FAIL {}", f.split(':').next().unwrap_or(""));
    }
    assert!(
        lost.is_empty(),
        "failing here but not on main:\n{}",
        lost.iter()
            .map(|s| s.as_str())
            .collect::<Vec<_>>()
            .join("\n")
    );
}

/// The preamble-length runs: `lengths` before 8-PSK at 14 dB / QPSK at 10 dB with 10 % in a
/// residual carrier, 25 Hz off, seeds 101…103, Medium / Hard, with and without the equalizer.
fn preamble_length_cases(lengths: &[usize]) -> Vec<PreambleCase> {
    let mut cases = Vec::new();
    for (m, esn0) in [(Mod::Psk8, 14.0), (Mod::Qpsk, 10.0)] {
        for &pre in lengths {
            for seed in 101..=103 {
                for pll in [PllSpeed::Medium, PllSpeed::Hard] {
                    for eq in [false, true] {
                        cases.push((m, esn0, pre, 0.1, 25.0, pll, eq, seed));
                    }
                }
            }
        }
    }
    cases
}

/// Preambles of 500, 511, 513, 520, 700, 1000, 1023, 1025, 1100, 1500, 2048 and 4000 symbols
/// (`preamble_length_cases`, 288 runs, each against the same record without the preamble,
/// `preamble_cases`): none loses the removal or the carrier to the preamble. Main (baada8f)
/// loses the removal on all of them.
#[test]
fn slow_preamble_lengths() {
    let cases = preamble_length_cases(&[
        500, 511, 513, 520, 700, 1000, 1023, 1025, 1100, 1500, 2048, 4000,
    ]);
    let (fails, lines) = preamble_cases(&cases);
    lines.iter().for_each(|l| println!("{l}"));
    println!("FAILED {} of {}", fails.len(), lines.len());
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// BUG (P-12 follow-up: the release of the carrier-dominated state after an unmodulated
/// preamble; the same on main, where every preamble latches): preambles shorter than the
/// running mean's 512 symbols but long enough to put its share over 0.4 (256 and 384 symbols:
/// at symbol 512 the mean of the preamble and the first data reads ≈ 0.45…0.7) set the
/// carrier-dominated state with a peak under the 0.8 that marks a preamble, so it is never
/// released: 44 of the 48 runs of `preamble_length_cases(&[256, 384])` lose the removal that
/// the same record without the preamble has (8-PSK: MER ≈ 8 dB instead of 13.4, carrier not
/// locked). A preamble from ≈ 430 symbols reads over 0.8 and is released. Expected: as without
/// the preamble.
#[test]
#[ignore = "BUG: a 256…430-symbol preamble latches the carrier-dominated state for good (peak share < 0.8)"]
fn slow_short_preamble_lengths() {
    let (fails, lines) = preamble_cases(&preamble_length_cases(&[256, 384]));
    lines.iter().for_each(|l| println!("{l}"));
    println!("FAILED {} of {}", fails.len(), lines.len());
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// Carrier-dominated PSKs after a preamble: QPSK / 8-PSK with 50 / 60 % in the carrier at 8 /
/// 10 / 14 dB, preambles of 600 / 1200 / 2500 symbols, on the carrier and 25 Hz off, seed
/// 105, every speed, with and without the equalizer (576 runs): no removal that the
/// same record without the preamble does not have (`dominated_after_preamble`).
///
/// BUG (a regression of the release; main baada8f: 0 of 576): 22 runs are cleaned — 20 of
/// the 288 with 50 % in the carrier (QPSK at 8 / 10 dB without the equalizer, 8-PSK at 8 / 10 /
/// 14 dB with it, Fast / Hard, once Medium) and 2 QPSK 60 % at 8 dB (Fast / Hard) — mostly with
/// a removed share of 0.399, just under the 0.4 of the carrier-dominated test (a few 0.06…0.19):
/// the preamble's peak over 0.8 lets the state go when the share stays under 0.15 for 1024
/// symbols (the loop wandering after the preamble), the new mean is never over 0.4 again, and
/// the removal stays on. Without the preamble the same records are carrier-dominated (never
/// cleaned). Reproduced in the fast suite by
/// `p12t2_tester::a_preamble_then_a_50_percent_carrier_is_cleaned`.
#[test]
#[ignore = "BUG: carrier-dominated PSKs (50 / 60 %) after a preamble are cleaned (22 of 576; main 0)"]
fn slow_dominated_after_a_preamble() {
    let mut cases = Vec::new();
    for m in [Mod::Qpsk, Mod::Psk8] {
        for resid in [0.5, 0.6] {
            for esn0 in [8.0, 10.0, 14.0] {
                for pre in [600, 1200, 2500] {
                    for off in [0.0, 25.0] {
                        for seed in [105] {
                            for pll in PllSpeed::ALL {
                                for eq in [false, true] {
                                    cases.push((m, esn0, pre, resid, off, pll, eq, seed));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    let (fails, lines) = dominated_after_preamble(&cases);
    lines
        .iter()
        .filter(|l| !l.contains("removed None (without the preamble None)"))
        .for_each(|l| println!("{l}"));
    println!("FAILED {} of {}", fails.len(), lines.len());
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}
