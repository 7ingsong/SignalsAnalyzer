//! Tester, K-4 (0.15 follow-up): the classifier's order measured on the equalized symbols, on
//! synthetic records with known ground truth (RRC 0.35, real samples):
//!
//! * PSK without a sync (QPSK, 8-PSK) and π/4-DQPSK take the old path: no symbol measurement,
//!   the same labels;
//! * a 16-PSK under a BPSK sync gives no order (no confident BPSK / QPSK / PSK-8);
//! * QPSK / 8-PSK under a sync at low SNR give the right order or none, never a confident
//!   wrong one;
//! * 8-PSK and 16-QAM under a QPSK sync (an X⁴ line of periodic symbols);
//! * QAM under a BPSK sync names "QAM-like" in the evidence and in `tools.symbols`;
//! * QPSK under a BPSK sync at another sample rate / Br (9600 Hz, 1200 Bd, 1500 Hz).

mod k_common;
#[path = "p57t_common/mod.rs"]
mod p57t_common;

use k_common::*;
use rayon::prelude::*;
use sa_analysis::classify::{ClassifyResult, GUESS_CAP, SignalClass};
use sa_core::{Samples, Signal};
use sa_gen::Constellation;

const PSK_LABELS: [&str; 3] = ["BPSK", "QPSK", "PSK-8"];

/// No ranked label in `bad` above the guess cap.
fn no_confident_labels(r: &ClassifyResult, bad: &[&str], what: &str) {
    for x in r.ranked.iter().filter(|x| bad.contains(&x.label.as_str())) {
        assert!(
            x.confidence <= GUESS_CAP + 1e-9,
            "{what}: confident {} {:.2}: {}",
            x.label,
            x.confidence,
            summary(r)
        );
    }
}

/// M-PSK points at phases `2πk/M + offset` (sa-gen scale: unit magnitude).
fn psk_points(m: u32, offset: f64) -> Vec<(f64, f64)> {
    (0..m)
        .map(|k| {
            let a = std::f64::consts::TAU * f64::from(k) / f64::from(m) + offset;
            (a.cos(), a.sin())
        })
        .collect()
}

/// `frames` frames of `data` random points of `alphabet` then a fixed random sync of `sync`
/// points of `sync_c` (seeded).
fn framed_points(
    alphabet: &[(f64, f64)],
    sync_c: Constellation,
    data: usize,
    sync: usize,
    frames: usize,
    seed: u64,
) -> Vec<(f64, f64)> {
    let mut r = p57t_common::rng(seed);
    let s: Vec<(f64, f64)> = (0..sync)
        .map(|_| sync_c.point((r() % u64::from(sync_c.order())) as u32))
        .collect();
    let mut out = Vec::new();
    for _ in 0..frames {
        out.extend((0..data).map(|_| alphabet[(r() % alphabet.len() as u64) as usize]));
        out.extend(s.iter().copied());
    }
    out
}

/// QPSK / 8-PSK without a sync (sa gen psk): the old path — no symbol measurement — and the
/// same labels, n-Ary, Br (±1 %) and carrier (±0.03·Br) as before.
#[test]
fn psk_without_a_sync_is_unchanged() {
    let cases = [
        (4u32, "QPSK", 8000.0, 1800.0, 1200.0, 20.0),
        (8, "PSK-8", 8000.0, 1800.0, 1200.0, 25.0),
        (4, "QPSK", 9600.0, 1717.0, 1800.0, 20.0),
        (8, "PSK-8", 11025.0, 2000.0, 2400.0, 25.0),
    ];
    let rs: Vec<_> = cases
        .par_iter()
        .map(|&(m, label, sr, fc, br, snr)| {
            let a = format!(
                "psk --order {m} --sr {sr} --dur 8 --freq {fc} --baud {br} --pulse rrc --snr {snr} --seed 4"
            );
            let v: Vec<&str> = a.split_whitespace().collect();
            (a.clone(), m, label, fc, br, auto(&make(&v)))
        })
        .collect();
    for (a, m, label, fc, br, r) in rs {
        println!("{a}: {}", summary(&r));
        assert_eq!(r.label, label, "{a}: {}", summary(&r));
        assert_eq!(r.params.n_ary, Some(m), "{a}");
        assert!(r.confidence > GUESS_CAP, "{a}: {}", summary(&r));
        assert!(r.tools.symbols.is_none(), "{a}: symbol path taken");
        let b = r.params.br.expect("a Br");
        assert!((b - br).abs() <= 0.01 * br, "{a}: Br {b}");
        let c = r.params.carrier.expect("a carrier");
        assert!((c - fc).abs() <= 0.03 * br, "{a}: carrier {c}");
    }
}

/// π/4-DQPSK without a sync (2400 Bd, 1800 Hz, 8000 Hz, 20 dB): no symbol measurement and no
/// confident PSK-8 (its 8 phases at the symbol instants are no 8-PSK).
#[test]
fn pi4_dqpsk_takes_the_old_path() {
    let rs: Vec<_> = [1u64, 2]
        .par_iter()
        .map(|&seed| {
            let (pts, _) = sa_gen::pi4_dqpsk_points(30_000, seed);
            (seed, auto(&p57t_common::record(&pts, 20.0, false)))
        })
        .collect();
    for (seed, r) in rs {
        let what = format!("π/4-DQPSK seed {seed}");
        println!("{what}: {}", summary(&r));
        assert!(r.tools.symbols.is_none(), "{what}: symbol path taken");
        no_confident_labels(&r, &["PSK-8", "BPSK"], &what);
        assert_ne!(r.params.n_ary, Some(8), "{what}: {}", summary(&r));
    }
}

/// 16-PSK data under an 80-symbol BPSK sync in 256-symbol frames (25 and 30 dB): the order
/// measured on the symbols is not clear, so no n-Ary of 2 / 4 / 8 and no confident PSK label.
#[test]
fn psk16_under_a_sync_gives_no_order() {
    let alpha = psk_points(16, 0.1);
    let rs: Vec<_> = [25.0, 30.0]
        .par_iter()
        .map(|&snr| {
            let pts = framed_points(&alpha, Constellation::Bpsk, 176, 80, 120, 41);
            (snr, auto(&p57t_common::record(&pts, snr, false)))
        })
        .collect();
    for (snr, r) in rs {
        let what = format!("16-PSK + BPSK sync at {snr} dB");
        println!("{what}: {}", summary(&r));
        no_confident_labels(&r, &PSK_LABELS, &what);
        assert!(
            !matches!(r.params.n_ary, Some(2 | 4 | 8)),
            "{what}: {}",
            summary(&r)
        );
        if let Some(so) = &r.tools.symbols {
            assert_eq!(so.reading.clear_order(), None, "{what}: {:?}", so.reading);
        }
    }
}

/// QPSK (6, 3 dB) and 8-PSK (12, 8, 5 dB) under an 80-symbol BPSK sync in 256-symbol frames:
/// the n-Ary is the true one or none, and no other PSK label is confident.
#[test]
fn low_snr_psk_under_a_sync_gives_no_wrong_order() {
    let cases = [
        (Constellation::Qpsk, 4u32, "QPSK", 6.0),
        (Constellation::Qpsk, 4, "QPSK", 3.0),
        (Constellation::Psk8, 8, "PSK-8", 12.0),
        (Constellation::Psk8, 8, "PSK-8", 8.0),
        (Constellation::Psk8, 8, "PSK-8", 5.0),
    ];
    let rs: Vec<_> = cases
        .par_iter()
        .map(|&(c, m, label, snr)| {
            let (pts, _) = p57t_common::framed(c, Constellation::Bpsk, 176, 80, 120, 51);
            (m, label, snr, auto(&p57t_common::record(&pts, snr, false)))
        })
        .collect();
    for (m, label, snr, r) in rs {
        let what = format!("{label} + BPSK sync at {snr} dB");
        println!("{what}: {}", summary(&r));
        if r.class == SignalClass::Psk {
            assert!(
                r.params.n_ary.is_none_or(|n| n == m),
                "{what}: n-Ary {:?}: {}",
                r.params.n_ary,
                summary(&r)
            );
        }
        let wrong: Vec<&str> = PSK_LABELS.iter().copied().filter(|&l| l != label).collect();
        no_confident_labels(&r, &wrong, &what);
        if let Some(so) = &r.tools.symbols {
            let c = so.reading.clear_order();
            assert!(c.is_none() || c == Some(m), "{what}: {:?}", so.reading);
        }
    }
}

/// 8-PSK data and 16-QAM data under a 40-symbol QPSK sync in 200-symbol frames (20 / 25 dB):
/// the 8-PSK is a PSK-8 (or at least no confident QPSK / BPSK), the 16-QAM never a confident
/// PSK.
#[test]
fn data_under_a_qpsk_sync() {
    let cases = [
        ("8-PSK + QPSK sync", Constellation::Psk8, 20.0),
        ("16-QAM + QPSK sync", Constellation::Qam16, 25.0),
    ];
    let rs: Vec<_> = cases
        .par_iter()
        .map(|&(what, c, snr)| {
            let (pts, _) = p57t_common::framed(c, Constellation::Qpsk, 160, 40, 150, 61);
            (what, c, auto(&p57t_common::record(&pts, snr, false)))
        })
        .collect();
    for (what, c, r) in rs {
        println!("{what}: {}", summary(&r));
        if c == Constellation::Psk8 {
            no_confident_labels(&r, &["BPSK", "QPSK"], what);
            assert!(
                r.params.n_ary.is_none_or(|n| n == 8),
                "{what}: {}",
                summary(&r)
            );
        } else {
            no_confident_labels(&r, &PSK_LABELS, what);
            assert!(
                r.class != SignalClass::Psk || !matches!(r.params.n_ary, Some(2 | 4 | 8)),
                "{what}: {}",
                summary(&r)
            );
        }
    }
}

/// QAM-16/32/64 under an 80-symbol BPSK sync in 256-symbol frames at 25 dB: the symbols were
/// measured, read QAM-like (radial kurtosis < 2.5, no clear order), and the evidence says so.
#[test]
fn qam_under_a_sync_reads_qam_like() {
    let cases = [
        ("16-QAM", Constellation::Qam16),
        ("32-QAM", Constellation::Qam32),
        ("64-QAM", Constellation::Qam64),
    ];
    let rs: Vec<_> = cases
        .par_iter()
        .map(|&(name, c)| {
            let (pts, _) = p57t_common::framed(c, Constellation::Bpsk, 176, 80, 120, 71);
            (name, auto(&p57t_common::record(&pts, 25.0, false)))
        })
        .collect();
    for (name, r) in rs {
        println!("{name}: {}", summary(&r));
        let so = r
            .tools
            .symbols
            .as_ref()
            .unwrap_or_else(|| panic!("{name}: no symbol measurement: {}", summary(&r)));
        println!("{name}: {:?} MER {:.1}", so.reading, so.mer_db);
        assert!(so.reading.qam_like, "{name}: {:?}", so.reading);
        assert_eq!(so.reading.clear_order(), None, "{name}: {:?}", so.reading);
        let ev = r
            .ranked
            .iter()
            .flat_map(|x| x.evidence.iter())
            .any(|e| e.contains("QAM-like"));
        assert!(ev, "{name}: no QAM-like evidence: {}", summary(&r));
        no_confident_labels(&r, &PSK_LABELS, name);
    }
}

/// QPSK data under a 60-symbol BPSK sync in 240-symbol frames at 9600 Hz, 1200 Bd, 1500 Hz
/// (RRC 0.35, 20 dB, 30 s): a QPSK with its Br (±1 %) and carrier (±0.03·Br).
#[test]
fn qpsk_under_a_sync_at_another_rate() {
    let alpha = psk_points(4, std::f64::consts::FRAC_PI_4);
    let pts = framed_points(&alpha, Constellation::Bpsk, 180, 60, 150, 81);
    let (sr, br, fc) = (9600.0, 1200.0, 1500.0);
    let p = sa_gen::ShapedParams {
        constellation: Constellation::Qpsk,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: sr,
        carrier: fc,
        baud: br,
        len: (pts.len() as f64 * sr / br).round() as usize,
        amp: 0.3,
        complex: false,
        seed: 3,
    };
    let x = sa_gen::shaped_with(
        &p,
        &sa_gen::ShapedExtra {
            symbols: Some(pts),
            ..sa_gen::ShapedExtra::default()
        },
    );
    let Samples::Real(v) = x else { unreachable!() };
    let r = auto(&noisy(&Signal::new(Samples::Real(v), sr, "k6t"), 20.0, 9));
    println!("{}", summary(&r));
    assert_eq!(r.label, "QPSK", "{}", summary(&r));
    assert_eq!(r.params.n_ary, Some(4));
    let b = r.params.br.expect("a Br");
    assert!((b - br).abs() <= 0.01 * br, "Br {b}");
    let c = r.params.carrier.expect("a carrier");
    assert!((c - fc).abs() <= 0.03 * br, "carrier {c}");
}
