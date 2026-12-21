//! Slow sweep, P-12 follow-up: an M-PSK with a residual (unsuppressed) carrier of 3…15 % of
//! its power (BPSK, QPSK, 8-PSK), 25 Hz off the entered carrier from the start and 30 Hz more
//! at 5 s, at every PLL speed with and without the equalizer, two seeds: the tracked carrier
//! stays within the speed's limit (3 Hz Slow / Medium, 6 Hz Fast / Hard) after the
//! acquisition and after the step. The fast suite runs a reduced set
//! (`p12t_pll_followups.rs`).

mod ht_common;
mod p12t_common;

use ht_common::{Mod, limit};
use p12t_common::{ResidualRun, residual_sweep};
use sa_analysis::phaseplane::PllSpeed;

#[test]
fn slow_residual_carrier_sweep() {
    let mut runs: Vec<ResidualRun> = Vec::new();
    for (m, esn0) in [(Mod::Bpsk, 10.0), (Mod::Qpsk, 12.0), (Mod::Psk8, 14.0)] {
        for resid in [0.03, 0.07, 0.1, 0.15] {
            for seed in [31, 32] {
                for pll in [
                    PllSpeed::Slow,
                    PllSpeed::Medium,
                    PllSpeed::Fast,
                    PllSpeed::Hard,
                ] {
                    for eq in [false, true] {
                        runs.push((m, esn0, resid, pll, eq, seed));
                    }
                }
            }
        }
    }
    let (fails, lines) = residual_sweep(&runs, limit);
    for l in &lines {
        println!("{l}");
    }
    assert!(
        fails.is_empty(),
        "{} of {} runs off:\n{}",
        fails.len(),
        lines.len(),
        fails.join("\n")
    );
}
