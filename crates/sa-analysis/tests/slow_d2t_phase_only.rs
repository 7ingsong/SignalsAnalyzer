//! Tester D-2, full matrix (release; the reduced set is in `d2t_phase_only.rs`): SA's `A`,
//! the phase only at the entered Br.
//!
//! * Clean: FSK-2 h 1, MSK, GMSK B·T 0.5 / 0.3, MFSK-4, MFSK-8, C4FM at 1.8 … 40 samples per
//!   symbol, two seeds: eye centre within 0.01 symbol of the expected one (with the
//!   generator's rectangular-keying bias), locked, the Br not estimated, symbols no worse than
//!   Track's (below 2.5 samples per symbol, where rectangular MFSK and C4FM are aliased in the
//!   I/Q record: 0.02 symbol, 0.5 %).
//! * Noisy: Es/N0 30 / 20 dB below 4 samples per symbol (no input filter), Es/N0 20 / 14 dB
//!   with the input LPF (`▶F`) from 4 samples per symbol (26 dB where the full-band SNR would
//!   be below 6 dB, the discriminator's threshold): within 0.05 symbol, locked, as good as
//!   Track (0.5 %).
//! * Wrong Br ±0.1 / ±0.5 / ±1 % for every kind at 2.5, 4, 8 and 20 samples per symbol (Es/N0
//!   30 dB; the input LPF from 4 samples per symbol): slope
//!   of the drift (sign and size), contrast drop, the levels smeared, stepping toward the
//!   truth straightens them.
//! * Track and the phase only agree at the right Br (Es/N0 30 dB; LPF from 4 samples per
//!   symbol).

mod d1t_common;
mod d2t_common;

use d1t_common::*;
use d2t_common::*;

const SR: f64 = 9600.0;
const SPS: [f64; 12] = [
    1.8, 2.0, 2.2, 2.5, 2.75, 3.0, 4.0, 5.5, 8.0, 12.0, 20.0, 40.0,
];

fn report(fails: Vec<String>, n: usize) {
    eprintln!("{n} cases, {} failures", fails.len());
    assert!(
        fails.is_empty(),
        "{} failures:\n{}",
        fails.len(),
        fails.join("\n")
    );
}

#[test]
fn slow_golden_phase_only_clean() {
    let mut fails = Vec::new();
    let mut n = 0;
    for (i, &sps) in SPS.iter().enumerate() {
        for kind in phase_kinds(sps) {
            for seed in [101u64, 202] {
                let c = make(kind, SR, sps, 2500, seed + i as u64, None);
                // Below 2.5 samples per symbol (rectangular MFSK and C4FM aliased in the
                // I/Q record): 0.02 symbol, 0.5 % of the symbols.
                let (tol, margin) = if sps < 2.5 {
                    (0.02, 0.005)
                } else {
                    (0.01, 0.0)
                };
                fails.extend(check_phase_case(&c, &inner(&c, 10.0), tol, margin, "clean"));
                n += 1;
            }
        }
    }
    report(fails, n);
}

#[test]
fn slow_golden_phase_only_noisy() {
    let mut fails = Vec::new();
    let mut n = 0;
    for (i, &sps) in SPS.iter().enumerate() {
        for kind in phase_kinds(sps) {
            for seed in [303u64, 404] {
                if sps < 4.0 {
                    for esn0 in [30.0, 20.0] {
                        let c = make(kind, SR, sps, 2500, seed + i as u64, Some(esn0));
                        fails.extend(check_phase_case(
                            &c,
                            &inner(&c, 10.0),
                            0.05,
                            0.005,
                            &format!("Es/N0 {esn0}"),
                        ));
                        n += 1;
                    }
                } else {
                    // Es/N0 20 / 14 dB, and 26 dB where the phase detector would be past
                    // its threshold at those (full-band SNR below 6 dB: Track fails too).
                    for esn0 in [26.0, 20.0, 14.0] {
                        let fb = full_band_snr(esn0, sps);
                        if fb < 6.0 || (esn0 == 26.0 && full_band_snr(14.0, sps) >= 6.0) {
                            continue;
                        }
                        let c = make(kind, SR, sps, 2500, seed + i as u64, Some(esn0));
                        fails.extend(check_lpf_case(
                            &c,
                            &inner(&c, 10.0),
                            0.05,
                            0.005,
                            &format!("Es/N0 {esn0} LPF"),
                        ));
                        n += 1;
                    }
                }
            }
        }
    }
    report(fails, n);
}

#[test]
fn slow_wrong_br_drift_and_contrast() {
    let mut fails = Vec::new();
    let mut n = 0;
    for (i, &sps) in [2.5, 4.0, 8.0, 20.0].iter().enumerate() {
        for kind in phase_kinds(sps) {
            let c = make(kind, SR, sps, 600, 505 + i as u64, Some(30.0));
            fails.extend(check_wrong_br(&c, &inner(&c, 5.0), sps >= 4.0));
            n += 1;
        }
    }
    report(fails, n);
}

#[test]
fn slow_track_and_phase_only_agree() {
    let mut fails = Vec::new();
    let mut n = 0;
    for (i, &sps) in [2.2, 3.0, 4.0, 8.0, 20.0].iter().enumerate() {
        for kind in phase_kinds(sps) {
            let c = make(kind, SR, sps, 2500, 606 + i as u64, Some(30.0));
            fails.extend(check_agree(&c, &inner(&c, 10.0), sps >= 4.0));
            n += 1;
        }
    }
    report(fails, n);
}
