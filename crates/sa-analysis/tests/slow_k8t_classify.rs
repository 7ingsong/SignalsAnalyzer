//! Tester, K-1 / K-4 / H-4 classifier known-issue fixes, full sweeps (release,
//! `SLOW_ONLY='^slow_k'`; the fast subset is `k8t_classify.rs`, the cases in `k8t_common`):
//! * QAM-32 / QAM-64 at 600…3000 Bd, 4…16 samples per symbol, rect and RRC, 12…35 dB and
//!   through slow fading: never a confident PSK (no confident class but QAM);
//! * PSK-8 at 4 samples per symbol: never a confident QPSK, PSK-8 in the ranked list;
//! * QPSK on carriers ±Br/8 / ±Br/4 off a round frequency (clean and multipath), and on a
//!   band whose centre is ±Br/8 / ±Br/4 off the carrier: never confidently wrong beyond the
//!   documented quarter-Br multipath residual;
//! * ITA-2 RY at 45.45 / 50 / 75 Bd, 170 / 425 / 850 Hz: never analog FM;
//! * C4FM at 24 / 48 / 96 kHz, clean and fading: MFSK tone spacing within 3 %;
//! * OQPSK: no confirmation with a wrong Br or carrier.

mod k4t_common;
mod k7t_common;
mod k8t_common;
mod k_common;

use k_common::*;
use k4t_common::*;
use k7t_common::*;
use k8t_common::*;
use rayon::prelude::*;

#[test]
fn slow_qam32_64_is_never_a_confident_psk() {
    assert_none(&run(qam_cases()));
}

#[test]
fn slow_psk8_at_4_sps_is_never_a_confident_qpsk() {
    assert_none(&run(psk8_4sps_cases()));
}

#[test]
fn slow_qpsk_off_grid_carrier_is_not_confidently_wrong() {
    let (fails, residual) = run_qpsk_offset(qpsk_offset_cases());
    println!("documented quarter-Br multipath residual: {residual}");
    assert_none(&fails);
}

#[test]
fn slow_qpsk_band_off_the_carrier_confirms_no_band_centre() {
    let cases = qpsk_band_offset_cases();
    let out: Vec<_> = cases
        .par_iter()
        .map(|(spec, lo, hi, t, s)| {
            let r = in_band(s, *lo, *hi);
            let mut v = violations(t, &r);
            v.extend(invariants(&r));
            (spec.clone(), v, summary(&r))
        })
        .collect();
    let mut fails = Vec::new();
    for (spec, v, s) in out {
        println!(
            "{} {spec}: {v:?}: {s}",
            if v.is_empty() { "ok  " } else { "FAIL" }
        );
        if !v.is_empty() {
            fails.push(format!("{spec}: {v:?}: {s}"));
        }
    }
    assert_none(&fails);
}

/// The RTTY RY cases with a confident FSK-2 at a wrong Br (pre-existing on main ef25da5 too):
/// kept out of the sweep, checked by [`slow_rtty_ry_75_bd_850_hz_br_bug`].
const RTTY_BR_BUG: [&str; 2] = ["seed 85035", "seed 85036"];

#[test]
fn slow_rtty_ry_is_never_analog_fm() {
    assert_none(&run(without(
        rtty_ry_cases(&[12.0, 20.0, 30.0, 40.0]),
        &RTTY_BR_BUG,
    )));
}

/// BUG (K-4, pre-existing): an ITA-2 RY at 75 Bd, shift 850 Hz, 30 / 40 dB reads a confident
/// FSK-2 0.67 with ADP's Br 35.0 Bd (the 7th line of the 5 Hz two-character period), which
/// Apply to document would write.
#[test]
fn slow_rtty_ry_75_bd_850_hz_br_bug() {
    assert_none(&run(only(
        rtty_ry_cases(&[12.0, 20.0, 30.0, 40.0]),
        &RTTY_BR_BUG,
    )));
}

#[test]
fn slow_c4fm_tone_spacing_within_3_percent() {
    assert_none(&run(c4fm_cases()));
}

/// The OQPSK cases confirmed at a wrong Br (pre-existing on main ef25da5 too): kept out of the
/// sweep, checked by [`slow_oqpsk_rect_wrong_br_bug`].
const OQPSK_BR_BUG: [&str; 3] = ["--seed 87009", "--seed 87010", "--seed 87014"];

#[test]
fn slow_oqpsk_confirms_no_wrong_br() {
    assert_none(&sweep(
        oqpsk_cases()
            .into_iter()
            .filter(|c| !OQPSK_BR_BUG.iter().any(|k| c.0.contains(k)))
            .collect(),
    ));
}

/// BUG (K-4, pre-existing): a rect OQPSK at 1200 Bd / 9600 Hz (15, 25 dB) and 1800 Bd /
/// 12000 Hz (25 dB) reads QPSK 0.49–0.51, above the guess cap, with ADP's Br 1800 / 1600 Bd
/// (neither the symbol nor the bit rate).
#[test]
fn slow_oqpsk_rect_wrong_br_bug() {
    let cases: Vec<_> = oqpsk_cases()
        .into_iter()
        .filter(|c| OQPSK_BR_BUG.iter().any(|k| c.0.contains(k)))
        .collect();
    assert_eq!(cases.len(), OQPSK_BR_BUG.len());
    assert_none(&sweep(cases));
}
