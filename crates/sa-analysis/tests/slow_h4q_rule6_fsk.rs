//! H-4 rule 6 ("coincident lines") MFSK sweeps moved from `h4q_rule6_tester.rs` (the fast
//! file keeps the two bug repros), release only (`scripts/test.sh slow`): a 16-FSK sweep
//! (h = 0.5 … 2, real and I/Q, 0.5 / 3.3 s, 8 / 20 dB) and 4-FSK with h = 1 (50 / 200 /
//! 300 Bd, 0.4 / 3.3 s, 8 … 30 dB) give no agreement. Helpers are copied from
//! `h4q_rule6_tester.rs`.

use rayon::prelude::*;
use sa_analysis::involution::{self, AutoHarmonics};
use sa_core::{Selection, Signal};
use sa_dsp::no_progress;
use sa_gen::FskParams;

#[allow(clippy::too_many_arguments)]
fn fsk(
    levels: u32,
    sr: f64,
    fc: f64,
    shift: f64,
    br: f64,
    dur: f64,
    complex: bool,
    snr: f64,
    seed: u64,
) -> Signal {
    let x = sa_gen::fsk(&FskParams {
        sample_rate: sr,
        carrier: fc,
        shift,
        levels,
        baud: br,
        len: (sr * dur) as usize,
        amp: 0.3,
        complex,
        seed,
    });
    Signal::new(sa_gen::add_awgn(&x, snr, seed.wrapping_add(55)), sr, "fsk")
}

fn run(sig: &Signal, band: Option<(f64, f64)>, br: Option<f64>) -> AutoHarmonics {
    let sel = match band {
        Some((a, b)) => Selection::default().with_freq(a, b),
        None => Selection::default(),
    };
    involution::auto_with(sig, &sel, br, &no_progress).expect("auto_with")
}

fn summary(a: &AutoHarmonics) -> String {
    format!(
        "n_ary {:?} order {:?} carrier {:?} conf {:?} agreement {:?} | {}",
        a.n_ary,
        a.order,
        a.carrier,
        a.confidence,
        a.agreement,
        a.verdict()
    )
}

fn check_agreement_fields(a: &AutoHarmonics, what: &str) {
    let Some(g) = &a.agreement else { return };
    assert!(g.orders.len() >= 2, "{what}");
    assert!(g.orders.windows(2).all(|w| w[0] < w[1]), "{what}");
    assert!(g.fitting.iter().all(|n| g.orders.contains(n)), "{what}");
    assert!(g.fitting.contains(&g.reference), "{what}");
    assert!(!(g.orders.contains(&2) && g.orders.contains(&3)), "{what}");
    if g.qam {
        assert_eq!(g.n_ary, 4, "{what}");
    }
    assert_eq!(a.n_ary, Some(g.n_ary), "{what}");
    assert_eq!(a.order, Some(g.reference), "{what}");
    assert_eq!(
        a.confidence,
        Some(involution::Confidence::Low),
        "agreement must be Low: {what}"
    );
    assert!(g.carrier.is_finite(), "{what}");
}

/// (Br, shift, dur s, SNR, complex, seed) of a 16-FSK at 8000 Hz.
fn mfsk16_cases(n_seeds: u64) -> Vec<(f64, f64, f64, f64, bool, u64)> {
    let mut v = Vec::new();
    for &(br, shift) in &[
        (31.25, 31.25), // h = 1
        (62.5, 62.5),
        (25.0, 12.5), // h = 0.5
        (20.0, 40.0), // h = 2
    ] {
        for &dur in &[0.5, 3.3] {
            for &snr in &[8.0, 20.0] {
                for &complex in &[false, true] {
                    for seed in 0..n_seeds {
                        v.push((br, shift, dur, snr, complex, seed));
                    }
                }
            }
        }
    }
    v
}

fn mfsk_no_agreement(levels: u32, cases: &[(f64, f64, f64, f64, bool, u64)]) -> Vec<String> {
    cases
        .par_iter()
        .filter_map(|&(br, shift, dur, snr, complex, seed)| {
            let sr = 8000.0;
            let fc = 1500.0 + 3.7 * seed as f64;
            let s = fsk(levels, sr, fc, shift, br, dur, complex, snr, 1000 + seed);
            let a = run(&s, None, None);
            let what = format!(
                "{levels}-FSK {br} Bd shift {shift} {dur} s {snr} dB {} seed {seed}: {}",
                if complex { "I/Q" } else { "real" },
                summary(&a)
            );
            check_agreement_fields(&a, &what);
            a.agreement.is_some().then_some(what)
        })
        .collect()
}

/// 16-FSK sweep (the reviewer did not run one): 32 signals, one seed (the seed sweep is in
/// `slow_h4q_rule6.rs`).
#[test]
fn mfsk16_sweep_no_agreement() {
    let cases = mfsk16_cases(1);
    let t = std::time::Instant::now();
    let bad = mfsk_no_agreement(16, &cases);
    eprintln!(
        "16-FSK: {} cases, {} agreements, {:.1} s",
        cases.len(),
        bad.len(),
        t.elapsed().as_secs_f64()
    );
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// 4-FSK with h = 1 (shift = Br: every tone is a line of every power).
#[test]
fn fsk4_h1_no_agreement() {
    let mut cases = Vec::new();
    for &br in &[50.0, 200.0, 300.0] {
        for &dur in &[0.4, 3.3] {
            for &snr in &[8.0, 15.0, 30.0] {
                for &complex in &[false, true] {
                    cases.push((br, br, dur, snr, complex, br as u64));
                }
            }
        }
    }
    let bad = mfsk_no_agreement(4, &cases);
    eprintln!("4-FSK h=1: {} cases, {} agreements", cases.len(), bad.len());
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}
