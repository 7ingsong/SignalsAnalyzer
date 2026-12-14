//! Tester, slow sweep (release, `scripts/test.sh slow`): the properties of
//! `m6t2_rotation_review.rs` (O-11/O-34/O-36 review fixes) over more seeds, m and SNR.
//! About 100 generated 16–20 s bursts.

mod m6t2_common;

use m6t2_common::{all_cases, fading_pilot_case, scattered_only_case, steady_case};
use sa_analysis::ofdm::channels::ChannelMod;
use sa_gen::OfdmModulation;

const OFFSETS: [f64; 4] = [-1.0, 38.5, -36.5, 76.0];

fn grid(base: u64) -> Vec<(f64, u64, f64)> {
    let mut v = Vec::new();
    for (i, &off) in OFFSETS.iter().enumerate() {
        for s in 0..3u64 {
            for snr in [20.0, 15.0] {
                v.push((off, base + 10 * i as u64 + s, snr));
            }
        }
    }
    v
}

/// π/4-DQPSK, scattered pilots alone, wander ±0.3 Hz: π/4-DQPSK for every m, seed, SNR.
#[test]
fn sweep_pi4dqpsk_scattered_only_wander() {
    all_cases(grid(1000), |&(off, seed, snr)| {
        scattered_only_case(
            off,
            0.3,
            OfdmModulation::Pi4Dqpsk,
            ChannelMod::Pi4Dqpsk,
            seed,
            snr,
        )
    });
}

/// QPSK under the same conditions: QPSK, never π/4-DQPSK.
#[test]
fn sweep_qpsk_scattered_only_wander() {
    all_cases(grid(2000), |&(off, seed, snr)| {
        scattered_only_case(off, 0.3, OfdmModulation::Qpsk, ChannelMod::Qpsk, seed, snr)
    });
}

/// Fading fixed pilot with its own rotation: warning and coverage.
#[test]
fn sweep_fading_disagreeing_pilot() {
    let mut v = Vec::new();
    for (i, &off) in [1.0, -20.0, 38.5].iter().enumerate() {
        for rot in [0.3, 0.15] {
            for s in 0..2u64 {
                v.push((off, rot, 3000 + 10 * i as u64 + s));
            }
        }
    }
    all_cases(v, |&(off, rot, seed)| {
        fading_pilot_case(off, rot, seed, 18.0)
    });
}

/// Steady bursts at 12, 20, 30 dB: no disagreement warning.
#[test]
fn sweep_steady_no_disagreement() {
    let mut v = Vec::new();
    for (i, &off) in [1.0, -1.0, 38.5, -20.0].iter().enumerate() {
        for s in 0..3u64 {
            for snr in [12.0, 20.0, 30.0] {
                v.push((off, 4000 + 10 * i as u64 + s, snr));
            }
        }
    }
    all_cases(v, |&(off, seed, snr)| steady_case(off, seed, snr));
}
