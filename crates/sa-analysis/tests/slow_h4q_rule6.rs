//! H-4 rule 6 ("coincident lines") sweeps, release only (`scripts/test.sh slow`): the
//! seed sweeps behind `h4q_rule6_tester.rs`. All signals synthetic (`sa_gen`).
//!
//! * 16-FSK and 8-FSK / 4-FSK (h = 0.5 … 2), real and I/Q, 0.5 / 3.3 s, 8 … 30 dB, several
//!   seeds: no agreement;
//! * PSK-8 / QPSK RRC 0.35 at 0 … 25 dB and QAM-32 at 25 dB … clean, several rates and
//!   lengths: an agreement, if any, has the right n-Ary and a carrier within
//!   `2 Hz + 0.005·Br`;
//! * 8-FSK at 8 dB, the seeds moved out of the involution unit test: no agreement.

use rayon::prelude::*;
use sa_analysis::involution::{self, AutoHarmonics};
use sa_core::{Selection, Signal};
use sa_dsp::no_progress;
use sa_gen::{Constellation, FskParams, Pulse, ShapedParams};

fn summary(a: &AutoHarmonics) -> String {
    format!(
        "n_ary {:?} order {:?} carrier {:?} agreement {:?} | {}",
        a.n_ary,
        a.order,
        a.carrier,
        a.agreement,
        a.verdict()
    )
}

fn run(sig: &Signal, band: Option<(f64, f64)>) -> AutoHarmonics {
    let sel = match band {
        Some((a, b)) => Selection::default().with_freq(a, b),
        None => Selection::default(),
    };
    involution::auto_with(sig, &sel, None, &no_progress).expect("auto_with")
}

#[test]
fn mfsk_sweep_no_agreement() {
    let mut cases = Vec::new();
    for &levels in &[16u32, 8, 4] {
        for &(br, h) in &[
            (31.25, 1.0),
            (15.625, 1.0),
            (50.0, 1.0),
            (25.0, 0.5),
            (20.0, 2.0),
            (62.5, 1.0),
            (75.0, 1.5),
        ] {
            for &dur in &[0.5, 3.3] {
                for &snr in &[8.0, 12.0, 20.0, 30.0] {
                    for &complex in &[false, true] {
                        for seed in 0..3u64 {
                            cases.push((levels, br, br * h, dur, snr, complex, seed));
                        }
                    }
                }
            }
        }
    }
    let t = std::time::Instant::now();
    let bad: Vec<String> = cases
        .par_iter()
        .filter_map(|&(levels, br, shift, dur, snr, complex, seed)| {
            let sr = 8000.0;
            let fc = 1500.0 + 3.7 * seed as f64 - 1.3 * f64::from(levels);
            let x = sa_gen::fsk(&FskParams {
                sample_rate: sr,
                carrier: fc,
                shift,
                levels,
                baud: br,
                len: (sr * dur) as usize,
                amp: 0.3,
                complex,
                seed: 5000 + seed,
            });
            let s = Signal::new(sa_gen::add_awgn(&x, snr, 6000 + seed), sr, "fsk");
            let a = run(&s, None);
            a.agreement.as_ref().map(|_| {
                format!(
                    "{levels}-FSK {br} Bd shift {shift} {dur} s {snr} dB {} seed {seed}: {}",
                    if complex { "I/Q" } else { "real" },
                    summary(&a)
                )
            })
        })
        .collect();
    eprintln!(
        "MFSK: {} signals, {} agreements, {:.1} s",
        cases.len(),
        bad.len(),
        t.elapsed().as_secs_f64()
    );
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

#[test]
fn psk_qam_sweep_never_wrong_agreement() {
    let mut cases = Vec::new();
    for &(c, want, snrs) in &[
        (Constellation::Psk8, 8u32, &[0.0, 3.0, 6.0, 10.0, 25.0][..]),
        (Constellation::Qpsk, 4, &[0.0, 3.0, 6.0, 10.0, 25.0][..]),
        (Constellation::Qam32, 32, &[25.0, 35.0, 200.0][..]),
    ] {
        for &(sr, fc, br) in &[
            (8000.0, 1800.0, 1200.0),
            (11025.0, 1733.0, 2400.0),
            (8000.0, 1500.0, 600.0),
            (8000.0, -433.8, 1800.0),
        ] {
            for &dur in &[0.2, 0.46, 2.0] {
                for &snr in snrs {
                    for seed in 0..2u64 {
                        cases.push((c, want, sr, fc, br, dur, snr, seed));
                    }
                }
            }
        }
    }
    let t = std::time::Instant::now();
    let res: Vec<(bool, f64, Option<String>)> = cases
        .par_iter()
        .enumerate()
        .map(|(i, &(c, want, sr, fc, br, dur, snr, seed))| {
            let complex = fc < 0.0 || i % 2 == 1;
            let x = sa_gen::shaped(&ShapedParams {
                constellation: c,
                pulse: Pulse::rrc(0.35),
                sample_rate: sr,
                carrier: fc,
                baud: br,
                len: (sr * dur) as usize,
                amp: 0.3,
                complex,
                seed: 900 + seed + 10 * i as u64,
            });
            let x = if snr < 150.0 {
                sa_gen::add_awgn(&x, snr, 7000 + i as u64)
            } else {
                x
            };
            let s = Signal::new(x, sr, "psk");
            let band = (i % 3 != 0).then(|| {
                if complex {
                    (fc - 0.9 * br, fc + 0.9 * br)
                } else {
                    ((fc - 0.9 * br).max(20.0), (fc + 0.9 * br).min(sr / 2.0 - 20.0))
                }
            });
            let a = run(&s, band);
            let Some(g) = &a.agreement else {
                return (false, 0.0, None);
            };
            let err = (g.carrier - fc).abs();
            let what = format!(
                "{c:?} {sr} Hz Fc {fc} {br} Bd {dur} s {snr} dB {} band {} seed {seed}: err {err:.3}: {}",
                if complex { "I/Q" } else { "real" },
                band.is_some(),
                summary(&a)
            );
            eprintln!("agreement: {what}");
            // QAM-32: n-Ary 4 (QAM pattern) or 8 (X^8/X^16 only, read as PSK-8 by the PSK-g-first rule).
            let n_ok = if want == 32 { matches!(g.n_ary, 4 | 8) } else { g.n_ary == want };
            let ok = n_ok && err <= 2.0 + 0.005 * br && (!g.qam || g.n_ary == 4);
            (true, err, (!ok).then_some(what))
        })
        .collect();
    let agreed = res.iter().filter(|r| r.0).count();
    let max_err = res.iter().filter(|r| r.0).map(|r| r.1).fold(0.0, f64::max);
    let bad: Vec<&String> = res.iter().filter_map(|r| r.2.as_ref()).collect();
    eprintln!(
        "PSK/QAM: {} signals, {agreed} agreements, max carrier error {max_err:.3} Hz, {} wrong, {:.1} s",
        cases.len(),
        bad.len(),
        t.elapsed().as_secs_f64()
    );
    assert!(
        bad.is_empty(),
        "{}",
        bad.iter()
            .map(|s| s.as_str())
            .collect::<Vec<_>>()
            .join("\n")
    );
}

/// 8-FSK at 8 dB, seeds 6…11 of the former 12-seed sweep of the unit test
/// `involution::tests::no_coincident_lines_on_noise_or_fsk` (which keeps seeds 0…5, each
/// shift × Br once): the second pass over 400 / 250 / 170 Hz × 75 / 50 Bd gives no agreement.
#[test]
fn fsk8_8db_seed_sweep_no_agreement() {
    let sr = 8000.0;
    let bad: Vec<String> = (6..12u64)
        .into_par_iter()
        .filter_map(|seed| {
            let shift = [400.0, 250.0, 170.0][seed as usize % 3];
            let baud = [75.0, 50.0][(seed / 3) as usize % 2];
            let fc = 1500.0 - 7.0 * seed as f64;
            let x = sa_gen::fsk(&FskParams {
                sample_rate: sr,
                carrier: fc,
                shift,
                levels: 8,
                baud,
                len: 26_667,
                amp: 0.3,
                complex: true,
                seed: 300 + seed,
            });
            let s = Signal::new(sa_gen::add_awgn(&x, 8.0, 400 + seed), sr, "fsk8");
            let a = run(&s, None);
            a.agreement.as_ref().map(|g| {
                format!(
                    "FSK-8 {fc} Hz {shift} Hz {baud} Bd seed {}: {g:?} | {}",
                    300 + seed,
                    summary(&a)
                )
            })
        })
        .collect();
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}
