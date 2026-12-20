//! Tester's O-43: no false scattered pilots — OFDM with only fixed pilots, a comb of pilot
//! symbols on every carrier, data carrying a periodic idle pattern (also on the lattice
//! carriers of a record whose pooled search runs: not to be promoted to fixed pilots),
//! single-carrier PSK, noise, and 20- and 150-channel layouts without pilots (the 150-channel
//! layout with a lattice: found). A reduced set; the seed sweeps are in
//! `slow_m6x_scattered_sweep.rs`.

#[path = "m6x_scattered_common/mod.rs"]
mod common;

use common::*;
use sa_analysis::ofdm::channels::PILOT_COHERENCE;

/// Fixed pilots (4, boosted 3 dB) and no scattered pilots, 10 and 25 dB: no scattered
/// pilots; the fixed pilots are the transmitted ones.
#[test]
fn fixed_pilots_only() {
    for snr in [10.0, 25.0] {
        let mut c = Case::new(73, 9, 600, 14);
        c.p.pilots = vec![0, 24, 48, 72];
        c.p.pilot_boost = 2f64.sqrt();
        c.snr = snr;
        let ch = c.analyse();
        assert!(ch.scattered.is_none(), "{snr} dB: {:?}", ch.scattered);
        assert_eq!(
            ch.pilots.iter().map(|p| p.bin).collect::<Vec<_>>(),
            vec![9, 33, 57, 81],
            "{snr} dB"
        );
    }
}

/// Every carrier a pilot in the symbols k ≡ 0 (mod 3) (a comb of pilot symbols, no shift):
/// not a scattered-pilot lattice.
#[test]
fn comb_of_pilot_symbols_is_no_lattice() {
    let mut c = Case::new(73, 9, 600, 19);
    c.spurs = (9..=81).map(|b| (b, 0)).collect();
    let ch = c.analyse();
    assert!(
        ch.scattered.as_ref().is_none_or(|s| s.lattice.is_none()),
        "{:?}",
        ch.scattered
    );
}

/// Data with a periodic idle pattern (period 3, its lag-1 products incoherent) on all
/// carriers, or on bins 20…40, no pilots: neither scattered nor fixed pilots.
#[test]
fn periodic_idle_data_without_pilots() {
    for idle in [(9..=81).collect::<Vec<i64>>(), (20..=40).collect()] {
        let mut c = Case::new(73, 9, 600, 15);
        c.idle = idle.clone();
        let ch = c.analyse();
        assert!(ch.scattered.is_none(), "{idle:?}: {:?}", ch.scattered);
        assert!(ch.pilots.is_empty(), "{idle:?}: {:?}", ch.pilots);
    }
}

/// The HF lattice found by the pooled search (partly coherent data) with a random period-3
/// idle pattern on four of its pilot carriers (21, 33, 45, 57): those carriers are coherent
/// at lag 3 in every phase, which alone must not make them fixed pilots. A promoted carrier
/// is a reported fixed pilot whose coherence is under the per-carrier pilot threshold
/// (`PILOT_COHERENCE`: the plain pilot test would not have reported it).
#[test]
fn periodic_idle_data_on_lattice_carriers_not_promoted() {
    let idle = vec![21, 33, 45, 57];
    let mut promoted = Vec::new();
    for seed in 0..3u64 {
        let mut c = Case::hf(600, 40 + seed);
        c.bias = 1.3;
        c.snr = 15.0;
        c.idle = idle.clone();
        c.idle_seed = Some(seed);
        let ch = c.analyse();
        let reported: Vec<(i64, f64)> = ch
            .pilots
            .iter()
            .filter(|p| idle.contains(&p.bin))
            .map(|p| (p.bin, p.coherence))
            .collect();
        eprintln!(
            "seed {seed}: pooled {:?}, idle carriers reported as fixed pilots {reported:?}",
            ch.scattered.as_ref().map(|s| s.pooled)
        );
        promoted.extend(
            reported
                .into_iter()
                .filter(|p| p.1 < PILOT_COHERENCE)
                .map(|p| (seed, p)),
        );
    }
    assert!(promoted.is_empty(), "promoted: {promoted:?}");
}

/// Single-carrier BPSK / QPSK (2400 Bd at 1700 Hz, rectangular), 0 and 20 dB, and white
/// noise, analysed at the HF grid: no scattered pilots.
#[test]
fn single_carrier_and_noise() {
    let p = Case::new(73, 9, 600, 1).p;
    let n = p.len();
    for m in [sa_gen::Psk::Bpsk, sa_gen::Psk::Qpsk] {
        let x = sa_gen::psk(&sa_gen::PskParams {
            modulation: m,
            sample_rate: 9600.0,
            carrier: 1700.0,
            baud: 2400.0,
            len: n,
            amp: 0.2,
            complex: false,
            seed: 3,
        });
        for snr in [0.0, 20.0] {
            let ch = analyse_samples(&sa_gen::add_awgn(&x, snr, 5), &p);
            assert!(ch.scattered.is_none(), "{m:?} {snr} dB: {:?}", ch.scattered);
        }
    }
    for seed in 0..2 {
        let ch = analyse_samples(&sa_gen::white_noise(n, 0.2, false, seed), &p);
        assert!(ch.scattered.is_none(), "noise {seed}: {:?}", ch.scattered);
    }
}

/// 20 channels (LU 256) and 150 channels (LU 512 / LG 128, Shift 18.75 Hz) without pilots at
/// 0, 10 and 30 dB: nothing; the 150-channel layout with the HF-like lattice (step 2,
/// cycle 3, +2): found with all its 75 carriers.
#[test]
fn small_and_large_layouts() {
    for snr in [0.0, 10.0, 30.0] {
        let mut c = Case::new(20, 9, 600, 17);
        c.snr = snr;
        let ch = c.analyse();
        assert!(ch.scattered.is_none(), "20 ch {snr} dB: {:?}", ch.scattered);
        let mut c = Case::new(150, 9, 600, 18);
        c.p.lu = 512;
        c.p.lg = 128;
        c.snr = snr;
        let ch = c.analyse();
        assert!(
            ch.scattered.is_none(),
            "150 ch {snr} dB: {:?}",
            ch.scattered
        );
    }
    // A 20-channel record (600 symbols) whose QPSK data the pooled search took for a cycle-5
    // lattice of 3 carriers (bins 11, 16, 21; coherence 0.21) at 0 and 10 dB in the seed
    // sweep (data seed 519 of `slow_no_false_detection_sweep`).
    for snr in [0.0, 10.0] {
        let mut c = Case::new(20, 9, 600, 519);
        c.snr = snr;
        let ch = c.analyse();
        assert!(
            ch.scattered.is_none(),
            "20 ch seed 519 {snr} dB: {:?}",
            ch.scattered
        );
    }
    let mut c = Case::new(150, 9, 600, 18);
    c.p.lu = 512;
    c.p.lg = 128;
    c.lat = Some(Lat {
        step: 2,
        cycle: 3,
        shift: 2,
        b0: 9,
    });
    let ch = c.analyse();
    check_detected(&c, &ch).unwrap();
    assert!(false_carriers(&c, &ch).is_empty());
    assert_eq!(ch.scattered.as_ref().unwrap().carriers.len(), 75);
}
