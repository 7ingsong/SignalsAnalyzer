//! O-43 in the fast suite (the `m6*` files run only in `scripts/test.sh ofdm`): a short noisy
//! record like ANgazu's HF modem record (the HF layout, 285 symbols, 0 dB) keeps every pilot
//! carrier inside the reported span — the lattice bins the occupancy test left out of the
//! channels and a weak carrier between two marked ones (`bridge_weak`) — with no false
//! carrier; a one-carrier data gap between pilot carriers is not bridged. A reduced set of
//! `slow_m6x_scattered_sweep.rs` (`slow_short_noisy_record_keeps_in_span_carriers`,
//! `slow_narrow_gap_sweep`).

#[path = "m6x_scattered_common/mod.rs"]
mod common;

use common::*;

#[test]
fn short_noisy_record_keeps_in_span_carriers() {
    for seed in 0..3u64 {
        let d = short_noisy_dropped(seed).unwrap();
        assert_eq!(d, Some(Vec::new()), "seed {seed}");
    }
}

#[test]
fn one_carrier_gap_not_bridged() {
    for seed in 0..2u64 {
        let m = gap_marks(285, 0.0, 0.0, &[45], 800 + seed);
        assert!(m.is_empty(), "seed {seed}: {m:?}");
    }
}
