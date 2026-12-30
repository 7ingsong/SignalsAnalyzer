//! O-43 sweep (release): the pooled lattice search over seeds — the HF-modem-like pattern
//! found on records whose pilot carriers have partly coherent data (the per-carrier test
//! fails), and no scattered pilots reported on the same records without them, nor on plain
//! records without pilots at 0…30 dB, nor on a small layout (20 channels, 200 symbols).

#[path = "m6_scattered_common/mod.rs"]
mod common;

use common::*;

#[test]
fn slow_pooled_lattice_sweep() {
    let mut misses = Vec::new();
    let mut false_hits = Vec::new();
    for seed in 10..30u64 {
        for &bias in &[1.1, 1.3, 1.6] {
            let ch = analyse_biased(&hf(600, seed, 1.0), 15.0, seed, None, bias);
            let ok = ch.scattered.as_ref().is_some_and(|s| {
                s.cycle == 3
                    && s.lattice
                        .is_some_and(|l| (l.carrier_step, l.spacing, l.shift) == (2, 6, 2))
                    && s.carriers.len() >= 34
            });
            if !ok {
                misses.push((seed, bias, ch.scattered.clone()));
            }
            let mut none = hf(600, seed, 1.0);
            none.scattered.clear();
            let ch = analyse_biased(&none, 15.0, seed, None, bias);
            if ch.scattered.is_some() {
                false_hits.push((seed, bias, ch.scattered.clone()));
            }
        }
        for &snr in &[0.0, 10.0, 30.0] {
            let mut none = hf(600, seed, 1.0);
            none.scattered.clear();
            let ch = analyse(&none, snr, seed, None);
            if ch.scattered.is_some() {
                false_hits.push((seed, snr, ch.scattered.clone()));
            }
        }
    }
    // A small layout: 20 channels, 200 symbols, no pilots at all.
    for seed in 30..60u64 {
        for &snr in &[0.0, 10.0, 30.0] {
            let mut small = hf(200, seed, 1.0);
            small.scattered.clear();
            small.pilots.clear();
            small.channels = 20;
            let ch = analyse(&small, snr, seed, None);
            if ch.scattered.is_some() {
                false_hits.push((seed, snr, ch.scattered.clone()));
            }
        }
    }
    assert!(misses.is_empty(), "missed: {misses:?}");
    assert!(false_hits.is_empty(), "false: {false_hits:?}");
}
