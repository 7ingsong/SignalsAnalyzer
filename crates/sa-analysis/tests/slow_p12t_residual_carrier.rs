//! Slow sweep, P-12 follow-up: an M-PSK with a residual (unsuppressed) carrier of 3…15 % of
//! its power (BPSK, QPSK, 8-PSK), 25 Hz off the entered carrier from the start and 30 Hz more
//! at 5 s, at every PLL speed with and without the equalizer, two seeds: the tracked carrier
//! stays within the speed's limit (3 Hz Slow / Medium, 6 Hz Fast / Hard) after the
//! acquisition and after the step; and a PSK whose data has a mean of its own (an unmodulated
//! preamble, unbalanced or patterned data; 8-PSK 16 dB, QPSK 10 dB) is demodulated as before
//! the residual carrier removal at every speed. The fast suite runs reduced sets
//! (`p12t_pll_followups.rs`).

mod ht_common;
mod p12t_common;

use ht_common::{Mod, limit};
use p12t_common::{ResidualRun, data_mean_runs, residual_sweep};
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

#[test]
fn slow_data_with_a_mean_is_no_residual_carrier() {
    let speeds = [
        PllSpeed::Slow,
        PllSpeed::Medium,
        PllSpeed::Fast,
        PllSpeed::Hard,
    ];
    let (fails, lines) = data_mean_runs(&[5, 6], |_| true, &speeds);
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
