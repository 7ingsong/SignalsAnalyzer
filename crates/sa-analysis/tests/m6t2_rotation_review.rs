//! Tester (review fixes of O-11/O-34/O-36): the HF-modem-like OFDM burst
//! (`sa_gen::OfdmParams::hf_modem_like`: Δf 37.5 Hz, LU 256, LG 64, K = 1/4 at 9600 Hz, 73
//! channels on bins 9…81, a fixed pilot on bin 81, scattered pilots on the other odd bins,
//! cycle 3) through a two-path channel.
//!
//! * Scattered pilots alone with a wandering offset: the grid rotation recovered by the CRT
//!   of the pilot cycle and the data's 4th power must keep π/4-DQPSK as π/4-DQPSK and QPSK
//!   as QPSK for every m (0, ±1, 2) and several seeds; the offset stays within its
//!   uncertainty.
//! * A fading fixed pilot that also turns on its own: the disagreement warning, and the
//!   final offset's uncertainty (k = 2) covers the truth and the pilot's value.
//! * Steady bursts (no drift, no own pilot rotation): no disagreement warning (the k = 2
//!   threshold and the drift sigma must not produce spurious ones).
//!
//! The larger seed sweep of the same properties is `slow_m6t2_rotation_sweep.rs`.

mod m6t2_common;

use m6t2_common::{all_cases, fading_pilot_case, scattered_only_case, steady_case};
use sa_analysis::ofdm::channels::ChannelMod;
use sa_gen::OfdmModulation;

/// O-34/O-36: π/4-DQPSK, scattered pilots alone, wandering offset, m = −1 / 0 / 2 with
/// seeds other than the developer's: still π/4-DQPSK.
#[test]
fn pi4dqpsk_scattered_only_wander_seeds() {
    all_cases(
        [(-36.5, 0.3, 11u64), (-1.0, 0.5, 12), (76.0, 0.3, 13)],
        |&(off, w, seed)| {
            scattered_only_case(
                off,
                w,
                OfdmModulation::Pi4Dqpsk,
                ChannelMod::Pi4Dqpsk,
                seed,
                20.0,
            )
        },
    );
}

/// O-34/O-36: QPSK under the same conditions is never taken for π/4-DQPSK (m = ±1, 0).
#[test]
fn qpsk_scattered_only_wander_not_pi4() {
    all_cases(
        [(38.5, 0.3, 21u64), (-36.5, 0.5, 22), (1.0, 0.3, 23)],
        |&(off, w, seed)| {
            scattered_only_case(off, w, OfdmModulation::Qpsk, ChannelMod::Qpsk, seed, 20.0)
        },
    );
}

/// O-11/O-36: a fading pilot that disagrees (0.3 Hz / 0.15 Hz of its own), m = 0 and 1.
#[test]
fn fading_disagreeing_pilot_warns_and_covers() {
    all_cases(
        [(1.0, 0.3, 31u64), (38.5, 0.15, 32)],
        |&(off, rot, seed)| fading_pilot_case(off, rot, seed, 18.0),
    );
}

/// O-11/O-36: steady bursts at 15 and 25 dB, m = 0, ±1: no warning.
#[test]
fn steady_no_disagreement_seeds() {
    all_cases(
        [
            (1.0, 41u64, 15.0),
            (-1.0, 42, 25.0),
            (38.5, 43, 15.0),
            (-20.0, 44, 25.0),
        ],
        |&(off, seed, snr)| steady_case(off, seed, snr),
    );
}
