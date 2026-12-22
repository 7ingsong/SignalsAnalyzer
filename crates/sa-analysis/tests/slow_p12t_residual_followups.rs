//! Slow sweeps, P-12 residual carrier follow-ups (the fast suite runs reduced sets in
//! `p12t_residual_edges.rs`):
//! - carrier-dominated PSKs (QPSK / 8-PSK with 50 / 60 % of the power in the carrier, Es/N0
//!   6 / 8 / 10 / 14 dB, seeds 57…60, on the carrier and 25 Hz off, every speed, with and
//!   without the equalizer; and QPSK / 8-PSK 60 % at 10 dB with a gap of 0.6 / 1 / 2 s at 3 s):
//!   the release of the carrier-dominated state after an unmodulated preamble cleans exactly
//!   the runs main (baada8f) cleans (`MAIN_CLEANED`: QPSK 50 % 60 of 256 runs, 8-PSK 50 %
//!   23, QPSK 60 % 2, 8-PSK 60 % 0 — a 50 % carrier at a low S/N reads under 40 %; the gaps
//!   none). Without the preamble test the release cleaned 24 more and 3 gap runs;
//! - 8-PSK at Es/N0 14 dB with 5 / 7 / 10 / 15 % in a residual carrier drifting −5 / +4 / +5 /
//!   +6 Hz/s from 10 Hz off, Hard, seeds 47…51, with and without the equalizer: at most 11 of
//!   the 160 runs more than 6 Hz off after 1.5 s (main 80; the piecewise AFC alone 37 with 10
//!   runs main follows lost), none of the runs main follows (`MAIN_FOLLOWED`) lost, and
//!   every 10 % run at ±5 Hz/s followed.

mod ht_common;
mod p12t_common;

use ht_common::Mod;
use p12t_common::{DominatedRun, DriftRun, dominated_removals, drift_sweep};
use sa_analysis::phaseplane::PllSpeed;
use std::collections::BTreeSet;

/// The runs of `slow_carrier_dominated_psks_are_not_cleaned` (no gap) whose residual carrier
/// main (baada8f) removes, as `dominated_removals` names them.
const MAIN_CLEANED: &[&str] = &[
    "8-PSK 0.5 10 dB seed 58 0 Hz Fast eq true",
    "8-PSK 0.5 10 dB seed 58 0 Hz Hard eq true",
    "8-PSK 0.5 10 dB seed 59 0 Hz Fast eq true",
    "8-PSK 0.5 10 dB seed 60 0 Hz Hard eq true",
    "8-PSK 0.5 10 dB seed 60 0 Hz Medium eq true",
    "8-PSK 0.5 14 dB seed 57 25 Hz Hard eq true",
    "8-PSK 0.5 14 dB seed 59 0 Hz Fast eq true",
    "8-PSK 0.5 14 dB seed 59 25 Hz Hard eq true",
    "8-PSK 0.5 14 dB seed 60 25 Hz Fast eq true",
    "8-PSK 0.5 6 dB seed 57 0 Hz Fast eq true",
    "8-PSK 0.5 6 dB seed 57 0 Hz Hard eq true",
    "8-PSK 0.5 6 dB seed 57 0 Hz Medium eq true",
    "8-PSK 0.5 6 dB seed 58 0 Hz Fast eq true",
    "8-PSK 0.5 6 dB seed 59 0 Hz Fast eq true",
    "8-PSK 0.5 6 dB seed 60 0 Hz Fast eq true",
    "8-PSK 0.5 6 dB seed 60 0 Hz Hard eq true",
    "8-PSK 0.5 6 dB seed 60 0 Hz Medium eq true",
    "8-PSK 0.5 8 dB seed 57 0 Hz Fast eq true",
    "8-PSK 0.5 8 dB seed 58 0 Hz Fast eq true",
    "8-PSK 0.5 8 dB seed 59 0 Hz Fast eq true",
    "8-PSK 0.5 8 dB seed 59 0 Hz Hard eq true",
    "8-PSK 0.5 8 dB seed 60 0 Hz Fast eq true",
    "8-PSK 0.5 8 dB seed 60 0 Hz Hard eq true",
    "QPSK 0.5 10 dB seed 57 0 Hz Hard eq true",
    "QPSK 0.5 10 dB seed 57 25 Hz Fast eq true",
    "QPSK 0.5 10 dB seed 57 25 Hz Hard eq false",
    "QPSK 0.5 10 dB seed 57 25 Hz Hard eq true",
    "QPSK 0.5 10 dB seed 58 0 Hz Fast eq false",
    "QPSK 0.5 10 dB seed 58 25 Hz Fast eq false",
    "QPSK 0.5 10 dB seed 58 25 Hz Hard eq false",
    "QPSK 0.5 10 dB seed 58 25 Hz Hard eq true",
    "QPSK 0.5 10 dB seed 59 0 Hz Fast eq true",
    "QPSK 0.5 10 dB seed 59 0 Hz Hard eq false",
    "QPSK 0.5 10 dB seed 59 0 Hz Hard eq true",
    "QPSK 0.5 10 dB seed 60 25 Hz Hard eq false",
    "QPSK 0.5 14 dB seed 57 0 Hz Hard eq true",
    "QPSK 0.5 14 dB seed 58 25 Hz Hard eq false",
    "QPSK 0.5 14 dB seed 59 0 Hz Fast eq true",
    "QPSK 0.5 14 dB seed 60 0 Hz Hard eq false",
    "QPSK 0.5 6 dB seed 57 0 Hz Fast eq false",
    "QPSK 0.5 6 dB seed 57 0 Hz Hard eq false",
    "QPSK 0.5 6 dB seed 57 0 Hz Hard eq true",
    "QPSK 0.5 6 dB seed 57 25 Hz Fast eq false",
    "QPSK 0.5 6 dB seed 57 25 Hz Hard eq false",
    "QPSK 0.5 6 dB seed 57 25 Hz Hard eq true",
    "QPSK 0.5 6 dB seed 57 25 Hz Medium eq false",
    "QPSK 0.5 6 dB seed 58 0 Hz Fast eq false",
    "QPSK 0.5 6 dB seed 58 0 Hz Hard eq false",
    "QPSK 0.5 6 dB seed 58 0 Hz Hard eq true",
    "QPSK 0.5 6 dB seed 58 0 Hz Medium eq false",
    "QPSK 0.5 6 dB seed 58 25 Hz Fast eq true",
    "QPSK 0.5 6 dB seed 58 25 Hz Hard eq false",
    "QPSK 0.5 6 dB seed 58 25 Hz Hard eq true",
    "QPSK 0.5 6 dB seed 58 25 Hz Medium eq true",
    "QPSK 0.5 6 dB seed 59 0 Hz Hard eq false",
    "QPSK 0.5 6 dB seed 59 25 Hz Fast eq false",
    "QPSK 0.5 6 dB seed 59 25 Hz Fast eq true",
    "QPSK 0.5 6 dB seed 59 25 Hz Hard eq false",
    "QPSK 0.5 6 dB seed 60 0 Hz Fast eq false",
    "QPSK 0.5 6 dB seed 60 0 Hz Fast eq true",
    "QPSK 0.5 6 dB seed 60 0 Hz Hard eq false",
    "QPSK 0.5 6 dB seed 60 25 Hz Fast eq false",
    "QPSK 0.5 6 dB seed 60 25 Hz Fast eq true",
    "QPSK 0.5 6 dB seed 60 25 Hz Hard eq false",
    "QPSK 0.5 6 dB seed 60 25 Hz Hard eq true",
    "QPSK 0.5 6 dB seed 60 25 Hz Medium eq false",
    "QPSK 0.5 8 dB seed 57 0 Hz Hard eq false",
    "QPSK 0.5 8 dB seed 57 0 Hz Hard eq true",
    "QPSK 0.5 8 dB seed 57 25 Hz Fast eq false",
    "QPSK 0.5 8 dB seed 57 25 Hz Fast eq true",
    "QPSK 0.5 8 dB seed 57 25 Hz Hard eq false",
    "QPSK 0.5 8 dB seed 58 0 Hz Hard eq false",
    "QPSK 0.5 8 dB seed 58 0 Hz Hard eq true",
    "QPSK 0.5 8 dB seed 58 0 Hz Medium eq false",
    "QPSK 0.5 8 dB seed 58 25 Hz Fast eq true",
    "QPSK 0.5 8 dB seed 58 25 Hz Hard eq false",
    "QPSK 0.5 8 dB seed 59 0 Hz Fast eq false",
    "QPSK 0.5 8 dB seed 59 0 Hz Hard eq false",
    "QPSK 0.5 8 dB seed 59 0 Hz Hard eq true",
    "QPSK 0.5 8 dB seed 60 0 Hz Hard eq false",
    "QPSK 0.5 8 dB seed 60 0 Hz Hard eq true",
    "QPSK 0.5 8 dB seed 60 25 Hz Fast eq false",
    "QPSK 0.5 8 dB seed 60 25 Hz Hard eq false",
    "QPSK 0.6 6 dB seed 57 0 Hz Hard eq true",
    "QPSK 0.6 8 dB seed 57 0 Hz Hard eq true",
];

/// The runs of `slow_drifting_residual_carriers` main (baada8f) follows (within 6 Hz after
/// 1.5 s), as `drift_sweep` names them.
const MAIN_FOLLOWED: &[&str] = &[
    "8-PSK 0.05 +4 Hz/s seed 47 eq false",
    "8-PSK 0.05 +4 Hz/s seed 47 eq true",
    "8-PSK 0.05 +4 Hz/s seed 48 eq false",
    "8-PSK 0.05 +4 Hz/s seed 48 eq true",
    "8-PSK 0.05 +4 Hz/s seed 49 eq false",
    "8-PSK 0.05 +4 Hz/s seed 49 eq true",
    "8-PSK 0.05 +4 Hz/s seed 50 eq false",
    "8-PSK 0.05 +4 Hz/s seed 50 eq true",
    "8-PSK 0.05 +4 Hz/s seed 51 eq false",
    "8-PSK 0.05 +4 Hz/s seed 51 eq true",
    "8-PSK 0.05 +5 Hz/s seed 48 eq true",
    "8-PSK 0.05 +5 Hz/s seed 49 eq true",
    "8-PSK 0.05 +5 Hz/s seed 50 eq false",
    "8-PSK 0.05 +5 Hz/s seed 50 eq true",
    "8-PSK 0.05 +6 Hz/s seed 47 eq true",
    "8-PSK 0.05 +6 Hz/s seed 48 eq true",
    "8-PSK 0.05 +6 Hz/s seed 49 eq true",
    "8-PSK 0.05 +6 Hz/s seed 50 eq true",
    "8-PSK 0.05 +6 Hz/s seed 51 eq true",
    "8-PSK 0.05 -5 Hz/s seed 47 eq false",
    "8-PSK 0.05 -5 Hz/s seed 47 eq true",
    "8-PSK 0.05 -5 Hz/s seed 48 eq false",
    "8-PSK 0.05 -5 Hz/s seed 48 eq true",
    "8-PSK 0.05 -5 Hz/s seed 49 eq false",
    "8-PSK 0.05 -5 Hz/s seed 49 eq true",
    "8-PSK 0.05 -5 Hz/s seed 50 eq false",
    "8-PSK 0.05 -5 Hz/s seed 50 eq true",
    "8-PSK 0.05 -5 Hz/s seed 51 eq false",
    "8-PSK 0.05 -5 Hz/s seed 51 eq true",
    "8-PSK 0.07 +4 Hz/s seed 48 eq true",
    "8-PSK 0.07 +4 Hz/s seed 49 eq false",
    "8-PSK 0.07 +4 Hz/s seed 49 eq true",
    "8-PSK 0.07 +4 Hz/s seed 50 eq false",
    "8-PSK 0.07 +4 Hz/s seed 50 eq true",
    "8-PSK 0.07 +4 Hz/s seed 51 eq false",
    "8-PSK 0.07 +4 Hz/s seed 51 eq true",
    "8-PSK 0.07 +5 Hz/s seed 48 eq true",
    "8-PSK 0.07 +5 Hz/s seed 49 eq true",
    "8-PSK 0.07 +5 Hz/s seed 50 eq false",
    "8-PSK 0.07 +5 Hz/s seed 50 eq true",
    "8-PSK 0.07 +5 Hz/s seed 51 eq true",
    "8-PSK 0.07 +6 Hz/s seed 47 eq true",
    "8-PSK 0.07 +6 Hz/s seed 48 eq true",
    "8-PSK 0.07 +6 Hz/s seed 49 eq true",
    "8-PSK 0.07 +6 Hz/s seed 51 eq true",
    "8-PSK 0.07 -5 Hz/s seed 47 eq false",
    "8-PSK 0.07 -5 Hz/s seed 47 eq true",
    "8-PSK 0.07 -5 Hz/s seed 48 eq false",
    "8-PSK 0.07 -5 Hz/s seed 48 eq true",
    "8-PSK 0.07 -5 Hz/s seed 49 eq true",
    "8-PSK 0.07 -5 Hz/s seed 50 eq false",
    "8-PSK 0.07 -5 Hz/s seed 50 eq true",
    "8-PSK 0.07 -5 Hz/s seed 51 eq false",
    "8-PSK 0.07 -5 Hz/s seed 51 eq true",
    "8-PSK 0.1 +4 Hz/s seed 47 eq true",
    "8-PSK 0.1 +4 Hz/s seed 48 eq true",
    "8-PSK 0.1 +4 Hz/s seed 49 eq true",
    "8-PSK 0.1 +5 Hz/s seed 48 eq true",
    "8-PSK 0.1 +5 Hz/s seed 49 eq true",
    "8-PSK 0.1 +6 Hz/s seed 48 eq true",
    "8-PSK 0.1 +6 Hz/s seed 49 eq true",
    "8-PSK 0.1 -5 Hz/s seed 47 eq false",
    "8-PSK 0.1 -5 Hz/s seed 48 eq false",
    "8-PSK 0.1 -5 Hz/s seed 48 eq true",
    "8-PSK 0.1 -5 Hz/s seed 49 eq false",
    "8-PSK 0.1 -5 Hz/s seed 50 eq false",
    "8-PSK 0.1 -5 Hz/s seed 50 eq true",
    "8-PSK 0.1 -5 Hz/s seed 51 eq false",
    "8-PSK 0.1 -5 Hz/s seed 51 eq true",
    "8-PSK 0.15 +4 Hz/s seed 47 eq true",
    "8-PSK 0.15 +4 Hz/s seed 48 eq true",
    "8-PSK 0.15 +5 Hz/s seed 48 eq true",
    "8-PSK 0.15 -5 Hz/s seed 47 eq false",
    "8-PSK 0.15 -5 Hz/s seed 47 eq true",
    "8-PSK 0.15 -5 Hz/s seed 48 eq false",
    "8-PSK 0.15 -5 Hz/s seed 48 eq true",
    "8-PSK 0.15 -5 Hz/s seed 49 eq false",
    "8-PSK 0.15 -5 Hz/s seed 49 eq true",
    "8-PSK 0.15 -5 Hz/s seed 50 eq false",
    "8-PSK 0.15 -5 Hz/s seed 51 eq false",
];

/// The run name of a sweep line (before its `:`).
fn id(line: &str) -> &str {
    line.split(':').next().unwrap_or(line)
}

#[test]
fn slow_carrier_dominated_psks_are_not_cleaned() {
    let mut fails = Vec::new();
    let mut cleaned = BTreeSet::new();
    for (m, resid) in [
        (Mod::Qpsk, 0.5),
        (Mod::Psk8, 0.5),
        (Mod::Qpsk, 0.6),
        (Mod::Psk8, 0.6),
    ] {
        let mut runs: Vec<DominatedRun> = Vec::new();
        for esn0 in [6.0, 8.0, 10.0, 14.0] {
            for seed in 57..=60 {
                for off in [0.0, 25.0] {
                    for pll in PllSpeed::ALL {
                        for eq in [false, true] {
                            runs.push((m, resid, esn0, seed, off, pll, eq));
                        }
                    }
                }
            }
        }
        let got = dominated_removals(&runs, None);
        for l in &got {
            println!("{l}");
        }
        println!(
            "{} {resid}: {} of {} removed",
            m.name(),
            got.len(),
            runs.len()
        );
        cleaned.extend(got.iter().map(|l| id(l).to_string()));
    }
    let main: BTreeSet<String> = MAIN_CLEANED.iter().map(|s| s.to_string()).collect();
    fails.extend(
        cleaned
            .difference(&main)
            .map(|r| format!("cleaned, main does not: {r}")),
    );
    fails.extend(
        main.difference(&cleaned)
            .map(|r| format!("main cleans, not cleaned: {r}")),
    );
    for gap in [0.6, 1.0, 2.0] {
        let mut runs: Vec<DominatedRun> = Vec::new();
        for m in [Mod::Qpsk, Mod::Psk8] {
            for seed in [57, 58] {
                for pll in PllSpeed::ALL {
                    for eq in [false, true] {
                        runs.push((m, 0.6, 10.0, seed, 25.0, pll, eq));
                    }
                }
            }
        }
        let got = dominated_removals(&runs, Some((3.0, gap)));
        println!("gap {gap} s: {} of {} removed", got.len(), runs.len());
        fails.extend(got.into_iter().map(|l| format!("gap {gap} s: {l}")));
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

#[test]
fn slow_drifting_residual_carriers() {
    let mut runs: Vec<DriftRun> = Vec::new();
    for resid in [0.05, 0.07, 0.1, 0.15] {
        for rate in [-5.0, 4.0, 5.0, 6.0] {
            for seed in 47..=51 {
                for eq in [false, true] {
                    runs.push((resid, rate, seed, eq));
                }
            }
        }
    }
    let (fails, lines) = drift_sweep(&runs);
    for l in &lines {
        println!("{l}");
    }
    let must: Vec<&String> = fails
        .iter()
        .filter(|l| l.starts_with("8-PSK 0.1 -5 ") || l.starts_with("8-PSK 0.1 +5 "))
        .collect();
    assert!(must.is_empty(), "10 % at ±5 Hz/s lost:\n{must:?}");
    let lost_main: Vec<&String> = fails
        .iter()
        .filter(|l| MAIN_FOLLOWED.contains(&id(l)))
        .collect();
    assert!(
        lost_main.is_empty(),
        "runs main follows lost:\n{lost_main:?}"
    );
    assert!(
        fails.len() <= 11,
        "{} of {} runs lost (at most 11):\n{}",
        fails.len(),
        runs.len(),
        fails.join("\n")
    );
}
