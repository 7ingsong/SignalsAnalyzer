//! Tester, P-11 sweep (release, slow suite): the golden cases of `p11x_iq_high_br.rs` over
//! QPSK / 8-PSK / QAM-16, Br 24 120…38 400 Bd at Fs = 48 kHz (I/Q, 1.99…1.25 samples per
//! symbol, L = 3 and 4), carriers up to 200 Hz from the edge of the complex band on either
//! side and three seeds; the equalizer through a 1-symbol echo; the ISD corrector Auto. Every
//! case locks, decodes every bit without a slip and gives the MER of the same symbols at
//! 96 kHz within 1 dB (ISD: 1.5 dB).

mod p11x_common;
use p11x_common::*;
use rayon::prelude::*;

/// (Br, α): α so that (1 + α)·Br stays within Fd.
const RATES: [(f64, f64); 5] = [
    (24_120.6, 0.35),
    (28_000.0, 0.35),
    (32_000.0, 0.35),
    (36_000.0, 0.25),
    (38_400.0, 0.2),
];

fn esn0(m: Modu) -> f64 {
    if m == Modu::QAM16 {
        27.0
    } else if m == Modu::PSK8 {
        24.0
    } else {
        22.0
    }
}

#[test]
fn slow_golden_modulations_rates_carriers() {
    let mut cases = Vec::new();
    for m in [Modu::QPSK, Modu::PSK8, Modu::QAM16] {
        for (br, alpha) in RATES {
            for seed in 1..=3u64 {
                let mut c = Case::new(m, br, 200 + seed);
                c.alpha = alpha;
                c.esn0 = esn0(m);
                let edge = room(SR, br, alpha) - 200.0;
                // Seeds 1 / 2: at the edge (+ / −), seed 3: half-way below.
                c.fc = match seed {
                    1 => edge,
                    2 => -edge,
                    _ => -0.5 * edge,
                };
                cases.push(c);
            }
        }
    }
    let bad: Vec<String> = cases
        .par_iter()
        .flat_map(|c| golden(c, 0.0, 1.0).0)
        .collect();
    println!("{} cases, {} failures", cases.len(), bad.len());
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

#[test]
fn slow_equalizer_through_an_echo() {
    let mut cases = Vec::new();
    for m in [Modu::QPSK, Modu::PSK8] {
        for (br, alpha) in RATES {
            for seed in 1..=2u64 {
                let mut c = Case::new(m, br, 300 + seed);
                c.alpha = alpha;
                c.esn0 = esn0(m) + 2.0;
                c.channel = echo();
                c.eq = true;
                c.nsym = 12_000;
                cases.push(c);
            }
        }
    }
    let bad: Vec<String> = cases
        .par_iter()
        .flat_map(|c| golden(c, 0.0, 1.0).0)
        .collect();
    println!("{} cases, {} failures", cases.len(), bad.len());
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

#[test]
fn slow_isd_corrector_auto() {
    let mut cases = Vec::new();
    for m in [Modu::QPSK, Modu::PSK8, Modu::QAM16] {
        for (br, alpha) in [(30_000.0, 0.35), (38_400.0, 0.2)] {
            let mut c = Case::new(m, br, 400);
            c.alpha = alpha;
            c.esn0 = esn0(m) + 3.0;
            c.channel = echo();
            cases.push(c);
        }
    }
    let bad: Vec<String> = cases
        .par_iter()
        .filter_map(|c| {
            let lo = isd_at(c, SR, 10);
            let hi = isd_at(c, 2.0 * SR, 10);
            println!("{}: 48k {lo:?} | 96k {hi:?}", c.tag());
            let ok = lo.after > lo.before + 3.0
                && (lo.after - hi.after).abs() <= 1.5
                && (lo.doc_sr / (8.0 * c.br) - 1.0).abs() < 1e-3
                && lo.doc_locked;
            (!ok).then(|| format!("{}: 48k {lo:?} vs 96k {hi:?}", c.tag()))
        })
        .collect();
    println!("{} cases, {} failures", cases.len(), bad.len());
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}
