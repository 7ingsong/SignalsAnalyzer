//! H-4 rule 6 tester ("coincident lines", `involution::coincident_lines` through
//! `involution::auto_with`) and the P-25 cluster-lock MER floor.
//!
//! Rule 6 as documented: no order has a clear line, but the strongest lines of several
//! orders agree on one carrier. PSK-g is tried first (g = the orders' gcd with a line of its
//! own; g = 2 or an odd g needs three orders); the QAM pattern needs X⁴ or X^12 among at
//! least two multiples of 4 and no X³; the band must centre on the common carrier (without
//! any Br: the centroid within 2 % of the power band).
//!
//! All signals are synthetic (`sa_gen`). Covered:
//! * the pure rule on hand-made lines (PSK-g first, g = 2 / odd g needs 3 orders, QAM
//!   pattern, X³ veto, X²+X³ veto, SNR / status / band / tone filters, tolerance edge, NaN);
//! * 16-FSK sweep (h = 0.5 … 2, real and I/Q, short and long, 8 … 30 dB): no agreement;
//! * 4-FSK with h = 1: no agreement;
//! * PSK-8 and QPSK, RRC 0.35, 0 … 25 dB, short and long: an agreement, if any, has the
//!   right n-Ary and carrier;
//! * QAM-32 at a clean SNR: an agreement, if any, is the QAM pattern at the right carrier;
//! * edge: very short records, a carrier near 0 Hz on I/Q, NaN / inf input, all-NaN;
//! * P-25: the cluster-lock thresholds and the MER floors documented for them.
//!
//! The larger sweeps are in `slow_h4q_rule6.rs` (release).

use rayon::prelude::*;
use sa_analysis::involution::{self, AutoHarmonics, HarmonicLine, OrderLine};
use sa_analysis::phaseplane::{
    CLUSTER_LOCK_THRESHOLD, CLUSTER_LOCK_THRESHOLD_QAM64, ConstellationKind, cluster_lock_threshold,
};
use sa_core::{Complex32, Samples, Selection, Signal};
use sa_dsp::no_progress;
use sa_gen::{Constellation, FskParams, Pulse, ShapedParams};

// ---------------------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn shaped(
    c: Constellation,
    sr: f64,
    fc: f64,
    br: f64,
    dur: f64,
    complex: bool,
    snr: Option<f64>,
    seed: u64,
) -> Signal {
    let p = ShapedParams {
        constellation: c,
        pulse: Pulse::rrc(0.35),
        sample_rate: sr,
        carrier: fc,
        baud: br,
        len: (sr * dur) as usize,
        amp: 0.3,
        complex,
        seed,
    };
    let x = sa_gen::shaped(&p);
    let x = match snr {
        Some(s) => sa_gen::add_awgn(&x, s, seed.wrapping_add(101)),
        None => x,
    };
    Signal::new(x, sr, "h4q")
}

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

/// The invariants of an agreement on any result.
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

// ---------------------------------------------------------------------------------------
// The pure rule (coincident_lines)
// ---------------------------------------------------------------------------------------

fn line(n: u32, carrier: f64, snr_db: f64) -> OrderLine {
    (
        n,
        HarmonicLine {
            freq_n: carrier * f64::from(n),
            carrier,
            uncertainty: 0.1,
            snr_db,
            share: 0.05,
            ok: true,
            clear: false,
        },
        2.0,
    )
}

fn agree(ns: &[u32]) -> Option<(u32, bool, Vec<u32>)> {
    let lines: Vec<OrderLine> = ns.iter().map(|&n| line(n, 1000.0, 15.0)).collect();
    involution::coincident_lines(&lines, Some((500.0, 1500.0)), &[], 1.0)
        .map(|a| (a.n_ary, a.qam, a.fitting))
}

/// A row of [`rule6_pattern_table`]: (orders, expected (n_ary, qam) or None).
type PatternRow<'a> = (&'a [u32], Option<(u32, bool)>);

#[test]
fn rule6_pattern_table() {
    // (orders, expected (n_ary, qam) or None)
    let table: &[PatternRow<'_>] = &[
        // g = 2 needs three orders.
        (&[2, 4], None),
        (&[2, 6], None),
        (&[2, 4, 8], Some((2, false))),
        // Odd g needs three orders.
        (&[3, 6], None),
        (&[3, 6, 9], Some((3, false))),
        (&[3, 9], None),
        (&[3, 6, 12], Some((3, false))),
        // X² and X³ together: tone / residual carrier.
        (&[2, 3, 4], None),
        (&[2, 3, 6, 12], None),
        // g = 4 with its own line: QPSK or QAM (qam = true, the equalizer decides).
        (&[4, 8], Some((4, true))),
        (&[4, 12], Some((4, true))),
        // QAM pattern without X⁴: needs X^12.
        (&[8, 12], Some((4, true))),
        (&[8, 12, 16], Some((4, true))),
        (&[6, 8, 12], Some((4, true))),
        // PSK-8: X^8 / X^16 is PSK-8 (g = 8 has its line), never QAM.
        (&[8, 16], Some((8, false))),
        // PSK-6.
        (&[6, 12], Some((6, false))),
        // No X⁴ / X^12 and g without its own line: nothing.
        (&[6, 8, 16], None),
        (&[6, 16], None),
        // An X³ line vetoes the QAM pattern (8-FSK inner tone had X³/X⁴/X⁶/X⁸).
        (&[3, 4, 6, 8], None),
        (&[3, 8, 12], None),
        // A single order is not an agreement.
        (&[4], None),
        (&[12], None),
    ];
    let mut bad = Vec::new();
    for (ns, want) in table {
        let got = agree(ns).map(|(n, q, _)| (n, q));
        if got != *want {
            bad.push(format!("{ns:?}: got {got:?}, want {want:?}"));
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
    // QAM pattern fitting: the multiples of 4 only (X⁶ reported in orders, not fitting).
    assert_eq!(agree(&[6, 8, 12]).unwrap().2, vec![8, 12]);
}

#[test]
fn rule6_filters_and_tolerance() {
    let band = Some((500.0, 1500.0));
    let base = [line(8, 1000.0, 15.0), line(12, 1000.0, 15.0)];
    assert!(involution::coincident_lines(&base, band, &[], 1.0).is_some());
    // SNR under AGREE_MIN_SNR_DB on one line.
    let mut weak = base;
    weak[1].1.snr_db = involution::AGREE_MIN_SNR_DB - 0.1;
    assert!(involution::coincident_lines(&weak, band, &[], 1.0).is_none());
    weak[1].1.snr_db = involution::AGREE_MIN_SNR_DB;
    assert!(involution::coincident_lines(&weak, band, &[], 1.0).is_some());
    // Status not Ok.
    let mut bad = base;
    bad[0].1.ok = false;
    assert!(involution::coincident_lines(&bad, band, &[], 1.0).is_none());
    // Outside the band (edges inclusive).
    assert!(involution::coincident_lines(&base, Some((1001.0, 1500.0)), &[], 1.0).is_none());
    assert!(involution::coincident_lines(&base, Some((1000.0, 1500.0)), &[], 1.0).is_some());
    assert!(involution::coincident_lines(&base, None, &[], 1.0).is_some());
    // At a tone of the plain spectrum.
    assert!(involution::coincident_lines(&base, band, &[1000.5], 1.0).is_none());
    assert!(involution::coincident_lines(&base, band, &[1010.0], 1.0).is_some());
    // Tolerance: AGREE_BINS·bin/N each; X^8 at bin 2 → 0.75 Hz, X^12 → 0.5 Hz: sum 1.25 Hz.
    let tol = involution::AGREE_BINS * 2.0 / 8.0 + involution::AGREE_BINS * 2.0 / 12.0;
    let mut apart = base;
    apart[1].1.carrier = 1000.0 + tol * 0.99;
    let a = involution::coincident_lines(&apart, band, &[], 1.0).unwrap();
    // Weighted carrier between the two, nearer the more precise X^12.
    assert!(
        a.carrier > 1000.0 + tol * 0.5 && a.carrier < 1000.0 + tol * 0.99,
        "{a:?}"
    );
    assert_eq!(a.reference, 12);
    apart[1].1.carrier = 1000.0 + tol * 1.01;
    assert!(involution::coincident_lines(&apart, band, &[], 1.0).is_none());
    // Non-finite carrier or bin, N < 2.
    let mut nan = base;
    nan[0].1.carrier = f64::NAN;
    assert!(involution::coincident_lines(&nan, band, &[], 1.0).is_none());
    let mut nanbin = base;
    nanbin[0].2 = f64::NAN;
    assert!(involution::coincident_lines(&nanbin, band, &[], 1.0).is_none());
    let mut zero = base;
    zero[0].2 = 0.0;
    assert!(involution::coincident_lines(&zero, band, &[], 1.0).is_none());
    let one = [line(1, 1000.0, 30.0), line(4, 1000.0, 30.0)];
    assert!(involution::coincident_lines(&one, None, &[], 1.0).is_none());
    // Empty input.
    assert!(involution::coincident_lines(&[], band, &[], 1.0).is_none());
    // NaN band / tone tolerance must not panic.
    let _ = involution::coincident_lines(&base, Some((f64::NAN, f64::NAN)), &[f64::NAN], f64::NAN);
    // The largest group wins over a smaller one elsewhere.
    let mixed = [
        line(4, 700.0, 15.0),
        line(8, 700.0, 15.0),
        line(8, 1000.0, 15.0),
        line(12, 1000.0, 15.0),
        line(16, 1000.0, 15.0),
    ];
    let a = involution::coincident_lines(&mixed, None, &[], 1.0).unwrap();
    assert!((a.carrier - 1000.0).abs() < 1e-9, "{a:?}");
    assert_eq!(a.orders, vec![8, 12, 16]);
}

// ---------------------------------------------------------------------------------------
// MFSK: no agreement
// ---------------------------------------------------------------------------------------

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

pub fn mfsk_no_agreement(levels: u32, cases: &[(f64, f64, f64, f64, bool, u64)]) -> Vec<String> {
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

/// BUG repro: a 4-FSK with h = 1 (100 Bd, shift 100 Hz, centre 1870 Hz, 8000 Hz, 3.3 s,
/// real, 15 dB) gets X^4/X^8 agreement "n-Ary 4 (QAM-16/32/64 or QPSK)". The docs: FSK and
/// MFSK give no agreement.
#[test]
fn bug_fsk4_h1_100bd_agreement() {
    let s = fsk(4, 8000.0, 1870.0, 100.0, 100.0, 3.3, false, 15.0, 1100);
    let a = run(&s, None, None);
    assert!(a.agreement.is_none(), "{}", summary(&a));
}

/// BUG repro: a 16-FSK (50 Bd, shift 50 Hz, centre 1500 Hz, 8000 Hz, 0.5 s, I/Q, 20 dB)
/// gets X^6/X^8/X^12 agreement at 1575.45 Hz (a tone, 1.5 shifts off the centre):
/// "n-Ary 4 (QAM-16/32/64 or QPSK)".
#[test]
fn bug_fsk16_50bd_short_iq_agreement_on_a_tone() {
    let s = fsk(16, 8000.0, 1500.0, 50.0, 50.0, 0.5, true, 20.0, 1000);
    let a = run(&s, None, None);
    assert!(a.agreement.is_none(), "{}", summary(&a));
}

// ---------------------------------------------------------------------------------------
// PSK / QAM: an agreement is never wrong
// ---------------------------------------------------------------------------------------

/// Outcome of one PSK / QAM run: `Some(err)` with the carrier error of an agreement, or a
/// failure description.
#[derive(Debug)]
pub struct Outcome {
    pub agreed: bool,
    pub err_hz: f64,
    pub fail: Option<String>,
}

/// One PSK / QAM signal: an agreement must give `want` n-Ary (QAM pattern when `qam`) and a
/// carrier within `2 Hz + 0.005·Br` of the truth (a sideline would be Br/N off).
#[allow(clippy::too_many_arguments)]
pub fn check_shaped(
    c: Constellation,
    want: &[u32],
    sr: f64,
    fc: f64,
    br: f64,
    dur: f64,
    complex: bool,
    snr: Option<f64>,
    seed: u64,
    band: bool,
) -> Outcome {
    let s = shaped(c, sr, fc, br, dur, complex, snr, seed);
    let b = band.then(|| {
        if complex {
            (fc - 0.9 * br, fc + 0.9 * br)
        } else {
            (
                (fc - 0.9 * br).max(20.0),
                (fc + 0.9 * br).min(sr / 2.0 - 20.0),
            )
        }
    });
    let a = run(&s, b, None);
    let what = format!(
        "{c:?} {sr} Hz Fc {fc} {br} Bd {dur} s {snr:?} dB {} band {band} seed {seed}: {}",
        if complex { "I/Q" } else { "real" },
        summary(&a)
    );
    check_agreement_fields(&a, &what);
    let Some(g) = &a.agreement else {
        return Outcome {
            agreed: false,
            err_hz: 0.0,
            fail: None,
        };
    };
    let err = (g.carrier - fc).abs();
    let tol = 2.0 + 0.005 * br;
    let mut fail = None;
    if !want.contains(&g.n_ary) {
        fail = Some(format!("wrong n-Ary {}: {what}", g.n_ary));
    } else if err > tol {
        fail = Some(format!("carrier {err:.3} Hz off (tol {tol}): {what}"));
    } else if a.carrier.is_none_or(|c| (c - g.carrier).abs() > 1e-6) {
        fail = Some(format!("result carrier is not the agreement's: {what}"));
    }
    eprintln!("agreement: err {err:.3} Hz: {what}");
    Outcome {
        agreed: true,
        err_hz: err,
        fail,
    }
}

fn report(name: &str, o: &[Outcome]) {
    let agreed: Vec<&Outcome> = o.iter().filter(|x| x.agreed).collect();
    let max_err = agreed.iter().map(|x| x.err_hz).fold(0.0, f64::max);
    eprintln!(
        "{name}: {} signals, {} agreements, max carrier error {max_err:.3} Hz",
        o.len(),
        agreed.len()
    );
    let fails: Vec<&String> = o.iter().filter_map(|x| x.fail.as_ref()).collect();
    assert!(
        fails.is_empty(),
        "{name}: {}",
        fails
            .iter()
            .map(|s| s.as_str())
            .collect::<Vec<_>>()
            .join("\n")
    );
}

/// PSK-8 and QPSK, RRC 0.35, at several SNRs, short and long fragments.
#[test]
fn psk8_qpsk_rrc_never_wrong_agreement() {
    let mut cases = Vec::new();
    for &(c, want) in &[
        (Constellation::Psk8, &[8u32][..]),
        (Constellation::Qpsk, &[4u32][..]),
    ] {
        for &(sr, fc, br) in &[(8000.0, 1800.0, 1200.0), (11025.0, 1733.0, 2400.0)] {
            for &dur in &[0.25, 0.5, 2.0] {
                for &snr in &[0.0, 3.0, 6.0, 10.0, 25.0] {
                    cases.push((c, want, sr, fc, br, dur, snr));
                }
            }
        }
    }
    let out: Vec<Outcome> = cases
        .par_iter()
        .enumerate()
        .map(|(i, &(c, want, sr, fc, br, dur, snr))| {
            check_shaped(
                c,
                want,
                sr,
                fc,
                br,
                dur,
                i % 2 == 1,
                Some(snr),
                40 + i as u64,
                true,
            )
        })
        .collect();
    report("PSK-8/QPSK RRC", &out);
}

/// QAM-32 at a clean SNR: an agreement, if present, has the right carrier. Its n-Ary may be
/// 8: a clean cross QAM-32 (8000 Hz, Fc 1800, 1200 Bd, 3 s, 35 dB, seed 80) had only X^8 /
/// X^16 lines agree, which the PSK-g-first rule reads as PSK-8 (carrier right to 0.001 Hz).
#[test]
fn qam32_clean_agreement_has_the_right_carrier() {
    let mut cases = Vec::new();
    for &(sr, fc, br) in &[
        (8000.0, 1800.0, 1200.0),
        (11025.0, 1733.0, 2400.0),
        (8000.0, 1500.0, 600.0),
    ] {
        for &dur in &[0.2, 0.46, 1.0, 3.0] {
            for &snr in &[None, Some(35.0), Some(25.0)] {
                cases.push((sr, fc, br, dur, snr));
            }
        }
    }
    let out: Vec<Outcome> = cases
        .par_iter()
        .enumerate()
        .map(|(i, &(sr, fc, br, dur, snr))| {
            check_shaped(
                Constellation::Qam32,
                &[4, 8],
                sr,
                fc,
                br,
                dur,
                i % 3 == 0,
                snr,
                70 + i as u64,
                i % 2 == 0,
            )
        })
        .collect();
    report("QAM-32 clean", &out);
}

// ---------------------------------------------------------------------------------------
// Edge cases
// ---------------------------------------------------------------------------------------

#[test]
fn very_short_records() {
    let mut bad = Vec::new();
    for &len in &[0usize, 1, 2, 16, 64, 255, 1024, 2000] {
        for &complex in &[false, true] {
            let sr = 8000.0;
            let dur = len as f64 / sr;
            let sigs = [
                (
                    "qam32",
                    shaped(
                        Constellation::Qam32,
                        sr,
                        1800.0,
                        1200.0,
                        dur,
                        complex,
                        Some(30.0),
                        3,
                    ),
                ),
                (
                    "psk8",
                    shaped(
                        Constellation::Psk8,
                        sr,
                        1800.0,
                        1200.0,
                        dur,
                        complex,
                        Some(30.0),
                        4,
                    ),
                ),
                (
                    "noise",
                    Signal::new(sa_gen::white_noise(len, 0.1, complex, 5), sr, "n"),
                ),
                (
                    "fsk16",
                    fsk(16, sr, 1500.0, 31.25, 31.25, dur, complex, 20.0, 6),
                ),
            ];
            for (name, s) in sigs {
                let r = involution::auto_with(&s, &Selection::default(), None, &no_progress);
                let what = format!(
                    "{name} len {len} complex {complex}: {:?}",
                    r.as_ref().map(summary)
                );
                if let Ok(a) = &r {
                    check_agreement_fields(a, &what);
                    if let Some(g) = &a.agreement {
                        let ok = match name {
                            "qam32" => g.n_ary == 4 && (g.carrier - 1800.0).abs() < 2.0 + 6.0,
                            "psk8" => g.n_ary == 8 && (g.carrier - 1800.0).abs() < 2.0 + 6.0,
                            _ => false,
                        };
                        if !ok {
                            bad.push(what.clone());
                        }
                    }
                }
                eprintln!("{what}");
            }
        }
    }
    // Zero-length and reversed / out-of-range time selections on a normal record.
    let s = shaped(
        Constellation::Qam32,
        8000.0,
        1800.0,
        1200.0,
        1.0,
        false,
        Some(30.0),
        9,
    );
    for sel in [
        Selection::default().with_time(100, 100),
        Selection::default().with_time(7990, 8000),
        Selection::default().with_time(7999, 20_000),
        Selection::default().with_freq(1800.0, 1800.0),
    ] {
        let r = involution::auto_with(&s, &sel, None, &no_progress);
        eprintln!("{sel:?}: {:?}", r.as_ref().map(summary));
        if let Ok(a) = &r {
            check_agreement_fields(a, "short selection");
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// A carrier near 0 Hz on I/Q (the band spans negative frequencies).
#[test]
fn iq_carrier_near_zero() {
    let mut cases = Vec::new();
    for &c in &[
        Constellation::Qam32,
        Constellation::Qpsk,
        Constellation::Psk8,
    ] {
        for &fc in &[0.0, 0.37, -3.0, 12.5, -60.0] {
            for &dur in &[0.46, 2.0] {
                for &snr in &[Some(10.0), Some(30.0), None] {
                    cases.push((c, fc, dur, snr));
                }
            }
        }
    }
    let out: Vec<Outcome> = cases
        .par_iter()
        .enumerate()
        .map(|(i, &(c, fc, dur, snr))| {
            let want: &[u32] = match c {
                Constellation::Psk8 => &[8],
                _ => &[4],
            };
            check_shaped(
                c,
                want,
                8000.0,
                fc,
                1200.0,
                dur,
                true,
                snr,
                200 + i as u64,
                i % 2 == 0,
            )
        })
        .collect();
    report("I/Q carrier near 0 Hz", &out);
    // 16-FSK centred at 0 Hz on I/Q: no agreement.
    let s = fsk(16, 8000.0, 0.0, 31.25, 31.25, 3.3, true, 20.0, 11);
    let a = run(&s, None, None);
    assert!(a.agreement.is_none(), "{}", summary(&a));
}

/// NaN / inf samples count as 0: the agreement (or its absence) is the one of the record
/// with zeros there; an all-NaN record gives none.
#[test]
fn nan_input() {
    for &complex in &[false, true] {
        for &(c, dur) in &[
            (Constellation::Qam32, 0.46),
            (Constellation::Qam32, 2.0),
            (Constellation::Psk8, 0.46),
        ] {
            let s = shaped(c, 8000.0, 1800.0, 1200.0, dur, complex, Some(30.0), 21);
            let n = s.samples.len();
            let marks: Vec<usize> = (0..n)
                .step_by(997)
                .chain(n / 2..(n / 2 + 200).min(n))
                .collect();
            let (nan, zero) = match &s.samples {
                Samples::Real(x) => {
                    let (mut a, mut b) = (x.to_vec(), x.to_vec());
                    for &i in &marks {
                        a[i] = if i % 2 == 0 { f32::NAN } else { f32::INFINITY };
                        b[i] = 0.0;
                    }
                    (Samples::Real(a.into()), Samples::Real(b.into()))
                }
                Samples::Complex(x) => {
                    let (mut a, mut b) = (x.to_vec(), x.to_vec());
                    for &i in &marks {
                        a[i] = Complex32::new(f32::NAN, f32::NEG_INFINITY);
                        b[i] = Complex32::new(0.0, 0.0);
                    }
                    (Samples::Complex(a.into()), Samples::Complex(b.into()))
                }
            };
            let an = run(&Signal::new(nan, 8000.0, "nan"), None, None);
            let az = run(&Signal::new(zero, 8000.0, "zero"), None, None);
            let what = format!(
                "{c:?} {dur} s I/Q {complex}:\n nan  {}\n zero {}",
                summary(&an),
                summary(&az)
            );
            eprintln!("{what}");
            check_agreement_fields(&an, &what);
            assert_eq!(an.agreement, az.agreement, "{what}");
            assert_eq!(an.n_ary, az.n_ary, "{what}");
        }
    }
    for &complex in &[false, true] {
        let x = if complex {
            Samples::Complex(vec![Complex32::new(f32::NAN, f32::NAN); 8000].into())
        } else {
            Samples::Real(vec![f32::NAN; 8000].into())
        };
        let r = involution::auto_with(
            &Signal::new(x, 8000.0, "all-nan"),
            &Selection::default(),
            None,
            &no_progress,
        );
        eprintln!("all NaN complex {complex}: {:?}", r.as_ref().map(summary));
        if let Ok(a) = r {
            assert!(a.agreement.is_none() && a.n_ary.is_none());
        }
    }
}

// ---------------------------------------------------------------------------------------
// P-25: cluster-lock thresholds as MER floors
// ---------------------------------------------------------------------------------------

/// The documented MER floors follow from `P(|n| < d_min/4) = 1 − exp(−r²·MER/Es)`.
#[test]
fn cluster_lock_threshold_mer_floors() {
    assert_eq!(cluster_lock_threshold(ConstellationKind::Psk), 0.0);
    assert_eq!(cluster_lock_threshold(ConstellationKind::Pi4Dqpsk), 0.0);
    assert_eq!(
        cluster_lock_threshold(ConstellationKind::Qam16),
        CLUSTER_LOCK_THRESHOLD
    );
    assert_eq!(
        cluster_lock_threshold(ConstellationKind::Qam32),
        CLUSTER_LOCK_THRESHOLD
    );
    assert_eq!(
        cluster_lock_threshold(ConstellationKind::Qam64),
        CLUSTER_LOCK_THRESHOLD_QAM64
    );
    // r²/Es with d_min = 2 (r = 0.5) on the integer grids: Es 10, 20, 42.
    let floor = |p: f64, es: f64| 10.0 * (-(1.0 - p).ln() * es / 0.25).log10();
    let q16 = floor(CLUSTER_LOCK_THRESHOLD, 10.0);
    let q32 = floor(CLUSTER_LOCK_THRESHOLD, 20.0);
    let q64 = floor(CLUSTER_LOCK_THRESHOLD_QAM64, 42.0);
    eprintln!("MER floors: QAM-16 {q16:.2} dB, QAM-32 {q32:.2} dB, QAM-64 {q64:.2} dB");
    assert!((q16 - 13.1).abs() < 0.05, "{q16}");
    assert!((q32 - 16.1).abs() < 0.05, "{q32}");
    assert!((q64 - 17.8).abs() < 0.05, "{q64}");
    // Evenly spread points inside a cell read π/16 ≈ 0.2: under every threshold.
    let even = std::f64::consts::PI / 16.0;
    assert!(
        even < CLUSTER_LOCK_THRESHOLD_QAM64
            && CLUSTER_LOCK_THRESHOLD_QAM64 < CLUSTER_LOCK_THRESHOLD
    );
    // Es of the generated grids (the cross 32 grid without its corners: 20).
    let es32: f64 = {
        let v = [-5.0f64, -3.0, -1.0, 1.0, 3.0, 5.0];
        let pts: Vec<f64> = v
            .iter()
            .flat_map(|&i| v.iter().map(move |&q| (i, q)))
            .filter(|(i, q)| !(i.abs() == 5.0 && q.abs() == 5.0))
            .map(|(i, q)| i * i + q * q)
            .collect();
        assert_eq!(pts.len(), 32);
        pts.iter().sum::<f64>() / 32.0
    };
    assert!((es32 - 20.0).abs() < 1e-12);
}
