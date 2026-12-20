//! Tester's O-43 seed sweeps (release; the reduced sets are in `m6x_scattered_*.rs`):
//!
//! - detection rate against SNR (0…30 dB, 20 seeds) on four lattices; stated threshold:
//!   ≥ 95 % detected at ≥ 2 dB, ≥ 80 % at 0 dB, and no record with a false carrier;
//! - robustness over 10 seeds: static two-path, Doppler 0.5 / 1 / 2 Hz, residual offset
//!   0.5 / 1 / 2 Hz, two spurious pilot-like carriers, two CW tones: all detected;
//! - the pooled search over 10 seeds on five lattices: all detected;
//! - no false detection over 20 seeds: fixed pilots only, periodic idle data, single-carrier
//!   QPSK, noise, 20 / 150 channels without pilots at 0 / 10 / 30 dB;
//! - a gap of data-only carriers in the pilot span, 20 seeds: never marked;
//! - a short noisy record like ANgazu's HF modem record (285 symbols, 0 dB): the pilot
//!   carriers inside the reported span kept (≤ 2 dropped over 20 records × 36 carriers;
//!   before the lattice bins left out of the channels by the occupancy test were tried, 18
//!   were dropped, all of them such bins; 3 seeds in `m6x_scattered_lattices.rs`);
//! - gaps of one and two data-only lattice carriers, 20 seeds × 285 symbols / 0 dB and
//!   600 symbols / 15 dB × with and without partly coherent data: never marked.

#[path = "m6x_scattered_common/mod.rs"]
mod common;

use common::*;

fn lat(step: i64, cycle: i64, shift: i64, b0: i64) -> Option<Lat> {
    Some(Lat {
        step,
        cycle,
        shift,
        b0,
    })
}

fn ok(c: &Case) -> Result<(), String> {
    let ch = c.analyse();
    check_detected(c, &ch)?;
    let f = false_carriers(c, &ch);
    if f.is_empty() {
        Ok(())
    } else {
        Err(format!("false carriers {f:?}"))
    }
}

#[test]
fn slow_detection_rate_against_snr() {
    type Make = fn(u64) -> Case;
    let lattices: [(&str, Make); 4] = [
        ("HF (2, 3, +2)", |s| Case::hf(600, s)),
        ("(1, 4, -1) from bin 10", |s| {
            let mut c = Case::new(73, 9, 600, s);
            c.lat = lat(1, 4, -1, 10);
            c
        }),
        ("(1, 8, +3)", |s| {
            let mut c = Case::new(73, 9, 600, s);
            c.lat = lat(1, 8, 3, 9);
            c
        }),
        ("(3, 3, -3) from bin 11", |s| {
            let mut c = Case::new(73, 9, 600, s);
            c.lat = lat(3, 3, -3, 11);
            c
        }),
    ];
    let seeds = 20u64;
    let mut fails = Vec::new();
    for (name, mk) in lattices {
        let mut row = String::new();
        for snr in [0.0, 2.0, 4.0, 6.0, 10.0, 15.0, 20.0, 30.0] {
            let mut hit = 0;
            for seed in 0..seeds {
                let mut c = mk(200 + seed);
                c.snr = snr;
                let ch = c.analyse();
                let f = false_carriers(&c, &ch);
                if !f.is_empty() {
                    fails.push(format!("{name} {snr} dB seed {seed}: false carriers {f:?}"));
                }
                if check_detected(&c, &ch).is_ok() {
                    hit += 1;
                }
            }
            let rate = hit as f64 / seeds as f64;
            row += &format!(" {snr:.0} dB {hit}/{seeds};");
            let need = if snr >= 2.0 { 0.95 } else { 0.8 };
            if rate < need {
                fails.push(format!(
                    "{name} {snr} dB: detected {hit}/{seeds}, need {need}"
                ));
            }
        }
        eprintln!("{name}:{row}");
    }
    assert!(fails.is_empty(), "{fails:#?}");
}

#[test]
fn slow_robustness_sweep() {
    let mut fails = Vec::new();
    for seed in 0..10u64 {
        let mut cases: Vec<(String, Case)> = Vec::new();
        for (echo, dop) in [(0.7, 0.0), (0.65, 0.5), (0.65, 1.0), (0.65, 2.0)] {
            let mut c = Case::hf(600, 300 + seed);
            c.fading = Some(Fading {
                echo,
                delay_s: 2e-3,
                doppler_hz: dop,
            });
            cases.push((format!("echo {echo} Doppler {dop}"), c));
        }
        for off in [0.5, 1.0, 2.0] {
            let mut c = Case::hf(600, 300 + seed);
            c.p.offset_hz = off;
            cases.push((format!("offset {off}"), c));
        }
        let mut c = Case::hf(600, 300 + seed);
        c.spurs = vec![(40, 1), (62, 2)];
        cases.push(("spurs".into(), c));
        let mut c = Case::hf(600, 300 + seed);
        c.tones = vec![(40.5 * 37.5, 1.0), (60.3 * 37.5, 1.5)];
        cases.push(("tones".into(), c));
        for (tag, c) in &cases {
            if let Err(e) = ok(c) {
                fails.push(format!("{tag} seed {seed}: {e}"));
            }
        }
    }
    assert!(fails.is_empty(), "{fails:#?}");
}

#[test]
fn slow_pooled_lattice_sweep() {
    let lattices = [
        lat(2, 3, 2, 9),
        lat(2, 4, -2, 9),
        lat(1, 8, 3, 9),
        lat(2, 8, -6, 10),
        lat(3, 3, -3, 11),
    ];
    let mut fails = Vec::new();
    for l in lattices {
        for seed in 0..10u64 {
            let mut c = Case::new(73, 9, 600, 400 + seed);
            c.lat = l;
            c.bias = 1.3;
            c.snr = 15.0;
            if let Err(e) = ok(&c) {
                fails.push(format!("{l:?} seed {seed}: {e}"));
            }
        }
    }
    assert!(fails.is_empty(), "{fails:#?}");
}

#[test]
fn slow_no_false_detection_sweep() {
    let mut fails = Vec::new();
    let p = Case::new(73, 9, 600, 1).p;
    let n = p.len();
    for seed in 0..20u64 {
        let mut cases: Vec<(String, Case)> = Vec::new();
        for snr in [10.0, 25.0] {
            let mut c = Case::new(73, 9, 600, 500 + seed);
            c.p.pilots = vec![0, 24, 48, 72];
            c.p.pilot_boost = 2f64.sqrt();
            c.snr = snr;
            cases.push((format!("fixed pilots {snr} dB"), c));
        }
        let mut c = Case::new(73, 9, 600, 500 + seed);
        c.idle = (9..=81).collect();
        c.idle_seed = Some(seed);
        cases.push(("random idle on all carriers".into(), c));
        for snr in [0.0, 10.0, 30.0] {
            let mut c = Case::new(20, 9, 600, 500 + seed);
            c.snr = snr;
            cases.push((format!("20 ch {snr} dB"), c));
            let mut c = Case::new(150, 9, 600, 500 + seed);
            c.p.lu = 512;
            c.p.lg = 128;
            c.snr = snr;
            cases.push((format!("150 ch {snr} dB"), c));
        }
        for (tag, c) in &cases {
            let ch = c.analyse();
            if ch.scattered.is_some() {
                fails.push(format!("{tag} seed {seed}: {:?}", ch.scattered));
            }
        }
        let x = sa_gen::psk(&sa_gen::PskParams {
            modulation: sa_gen::Psk::Qpsk,
            sample_rate: 9600.0,
            carrier: 1700.0,
            baud: 2400.0,
            len: n,
            amp: 0.2,
            complex: false,
            seed,
        });
        for snr in [0.0, 20.0] {
            let ch = analyse_samples(&sa_gen::add_awgn(&x, snr, seed + 7), &p);
            if ch.scattered.is_some() {
                fails.push(format!("QPSK {snr} dB seed {seed}: {:?}", ch.scattered));
            }
        }
        let ch = analyse_samples(&sa_gen::white_noise(n, 0.2, false, seed + 50), &p);
        if ch.scattered.is_some() {
            fails.push(format!("noise seed {seed}: {:?}", ch.scattered));
        }
    }
    assert!(fails.is_empty(), "{fails:#?}");
}

#[test]
fn slow_gap_sweep() {
    let gap: Vec<i64> = (39..=55).step_by(2).collect();
    let mut fails = Vec::new();
    for seed in 0..20u64 {
        for pooled in [false, true] {
            let mut c = Case::hf(600, 600 + seed);
            c.gap = gap.clone();
            if pooled {
                c.bias = 1.3;
                c.snr = 15.0;
            }
            let ch = c.analyse();
            let marked: Vec<_> = ch
                .scattered
                .as_ref()
                .map(|s| {
                    s.carriers
                        .iter()
                        .filter(|x| gap.contains(&x.0))
                        .copied()
                        .collect()
                })
                .unwrap_or_default();
            if !marked.is_empty() {
                fails.push(format!("seed {seed} pooled {pooled}: {marked:?}"));
            }
        }
    }
    assert!(fails.is_empty(), "{} records: {fails:#?}", fails.len());
}

#[test]
fn slow_short_noisy_record_keeps_in_span_carriers() {
    let mut dropped = Vec::new();
    let mut detected = 0;
    for seed in 0..20u64 {
        if let Some(d) = short_noisy_dropped(seed).unwrap() {
            detected += 1;
            dropped.extend(d.into_iter().map(|b| (seed, b)));
        }
    }
    eprintln!("detected {detected}/20, in-span carriers dropped {dropped:?}");
    assert!(detected >= 19, "detected {detected}/20");
    assert!(dropped.len() <= 2, "{} dropped: {dropped:?}", dropped.len());
}

/// Gaps of one and two data-only lattice carriers between pilot carriers (the bridging
/// marks a single weak carrier between two marked ones): never marked, at 285 symbols /
/// 0 dB and 600 symbols / 15 dB, with and without partly coherent data.
#[test]
fn slow_narrow_gap_sweep() {
    let mut fails = Vec::new();
    for gap in [vec![45i64], vec![43, 45]] {
        for (symbols, snr) in [(285usize, 0.0), (600, 15.0)] {
            for bias in [0.0, 1.3] {
                for seed in 0..20u64 {
                    let m = gap_marks(symbols, snr, bias, &gap, 800 + seed);
                    if !m.is_empty() {
                        fails.push(format!(
                            "gap {gap:?} {symbols} sym {snr} dB bias {bias} seed {seed}: {m:?}"
                        ));
                    }
                }
            }
        }
    }
    assert!(fails.is_empty(), "{} records: {fails:#?}", fails.len());
}
