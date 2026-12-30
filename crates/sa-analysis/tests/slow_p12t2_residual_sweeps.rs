//! Slow sweeps of the tester's second round on the P-12 residual-carrier follow-ups (the
//! fast suite runs reduced sets in `p12t2_tester.rs`; shared code `p12t2_common`):
//! - drifting residual carriers at rates the developer's sweep does not use (±1 / ±2 / ±8
//!   Hz/s) on BPSK / QPSK / 8-PSK with 5 / 10 % in the carrier, seeds 47…51;
//! - unmodulated preambles of 500…4000 symbols (around the running mean's 512 and the
//!   release's 1024) before data with a residual carrier, also 256 / 384 symbols;
//! - carrier-dominated PSKs (50 / 60 %) after a preamble: none cleaned (as on main).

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

/// Preambles shorter than the running mean's 512 symbols but long enough to put its share
/// over 0.4 (256 and 384 symbols, `preamble_length_cases(&[256, 384])`): as without the
/// preamble. 44 of the 48 runs lost the removal before the preamble was marked by a
/// 128-symbol mean (the long mean read 0.45…0.7 at symbol 512, under the 0.8 that marks a
/// preamble, so the carrier-dominated state was never released; also on main).
#[test]
fn slow_short_preamble_lengths() {
    let (fails, lines) = preamble_cases(&preamble_length_cases(&[256, 384]));
    lines.iter().for_each(|l| println!("{l}"));
    println!("FAILED {} of {}", fails.len(), lines.len());
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// Carrier-dominated PSKs after a preamble: QPSK / 8-PSK with 50 / 60 % in the carrier at 8 /
/// 10 / 14 dB, preambles of 600 / 1200 / 2500 symbols, on the carrier and 25 Hz off, every
/// speed, with and without the equalizer (576 runs per seed, seeds 105…108, one test each so
/// that they run in parallel): no removal that the same record without the preamble does not
/// have (`dominated_after_preamble`).
///
/// 22 runs of seed 105 were cleaned before the fix (a regression of the release; main
/// baada8f: 0) — 20 with 50 % in the carrier, 2 QPSK 60 % at 8 dB, mostly reported with
/// 0.399: the new mean after the release dipped into the turn-on window while the loop
/// wandered and never read over 0.4 again; with a re-latch from 0.35, 2 runs of seeds 106 /
/// 107 settled at 0.32. Now: re-latch from 0.25 after a release, turn-on only after 512
/// symbols settled in the window, a removal ending in the latched state withdrawn from the
/// report (unless that state is a preamble again).
fn dominated_after_a_preamble(seed: u64) {
    let mut cases = Vec::new();
    for m in [Mod::Qpsk, Mod::Psk8] {
        for resid in [0.5, 0.6] {
            for esn0 in [8.0, 10.0, 14.0] {
                for pre in [600, 1200, 2500] {
                    for off in [0.0, 25.0] {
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
    let (fails, lines) = dominated_after_preamble(&cases);
    lines
        .iter()
        .filter(|l| !l.contains("removed None (without the preamble None)"))
        .for_each(|l| println!("{l}"));
    println!("FAILED {} of {} (seed {seed})", fails.len(), lines.len());
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

#[test]
fn slow_dominated_after_a_preamble_seed_105() {
    dominated_after_a_preamble(105);
}

#[test]
fn slow_dominated_after_a_preamble_seed_106() {
    dominated_after_a_preamble(106);
}

#[test]
fn slow_dominated_after_a_preamble_seed_107() {
    dominated_after_a_preamble(107);
}

#[test]
fn slow_dominated_after_a_preamble_seed_108() {
    dominated_after_a_preamble(108);
}
