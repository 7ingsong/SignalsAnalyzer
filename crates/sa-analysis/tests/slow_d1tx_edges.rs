//! Tester D-1 / D-2 (slow, release): the full set of `d1tx_edges.rs` — every kind of the
//! matrix at Br exactly Fd/2 and Fd/2 · 1.001 (3 seeds, clean and Es/N0 30 dB, 4000 symbols,
//! entered Br exact, ±0.5 % and ±1.5 %), MFSK-8 h 0.1 at 1.7 … 2.9 samples per symbol
//! (2 seeds, clean and Es/N0 35 dB), and 300-symbol fragments of FSK-2 / GMSK / MFSK-4 at
//! 1.8 … 3.0 samples per symbol over 8 seeds with the entered Br ±0.5 %. Criteria:
//! `d1t_common::judge` (short fragments: `d1tx_common::judge_short`). Prints one row per
//! demodulation (`--nocapture`).

mod d1t_common;
mod d1tx_common;

use d1t_common::*;
use d1tx_common::*;

const SR: f64 = 9600.0;

#[test]
fn slow_d1tx_half_rate_full() {
    let t0 = std::time::Instant::now();
    let f = half_rate(
        SR,
        &kinds(),
        &[301, 302, 303],
        &[None, Some(30.0)],
        4000,
        &[0.0, 5e-3, -5e-3, 1.5e-2, -1.5e-2],
        "slow",
    );
    eprintln!("half rate: {:.1} s", t0.elapsed().as_secs_f64());
    assert_none(&f);
}

#[test]
fn slow_d1tx_mfsk8_full() {
    let f = mfsk8(
        SR,
        0.1,
        &[1.7, 1.8, 1.99, 2.0, 2.000_01, 2.5, 2.9],
        &[401, 402],
        &[None, Some(35.0)],
        4000,
        &[0.0, 5e-3, -5e-3],
        "slow",
    );
    assert_none(&f);
}

#[test]
fn slow_d1tx_short_fragments_seeds() {
    let f = short(
        SR,
        &[
            Kind::Fsk2 { h: 0.5 },
            Kind::Fsk2 { h: 1.0 },
            Kind::Gmsk { bt: 0.5 },
            Kind::Gmsk { bt: 0.3 },
            Kind::Mfsk4 { h: 0.3 },
        ],
        &[1.8, 2.0, 2.5, 3.0],
        &[51, 52, 53, 54, 55, 56, 57, 58],
        300,
        &ERRS_HALF_PCT,
        "slow",
    );
    assert_none(&f);
}
