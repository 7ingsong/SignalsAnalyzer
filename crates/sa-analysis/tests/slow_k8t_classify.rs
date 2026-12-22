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

/// The RTTY RY cases that read a confident FSK-2 at a wrong Br (on main ef25da5 too, fixed:
/// ADP's clock off the keyed runs is no Br): checked by [`slow_rtty_ry_75_bd_850_hz_br_bug`].
const RTTY_BR_BUG: [&str; 2] = ["seed 85035", "seed 85036"];

#[test]
fn slow_rtty_ry_is_never_analog_fm() {
    assert_none(&run(without(
        rtty_ry_cases(&[12.0, 20.0, 30.0, 40.0]),
        &RTTY_BR_BUG,
    )));
}

/// K-4 (was a bug on main): an ITA-2 RY at 75 Bd, shift 850 Hz, 30 / 40 dB read a confident
/// FSK-2 0.67 with ADP's Br 35.0 Bd (the 7th line of the 5 Hz two-character period), which
/// Apply to document would write. A weak clock whose symbol is over twice the tone runs' lower
/// quartile is no Br: an FSK-2 guess without Br.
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

/// The OQPSK cases confirmed at a wrong Br (on main ef25da5 too, fixed: an X² pair off the
/// k·Br/4 grid leaves the Br unsettled): checked by [`slow_oqpsk_rect_wrong_br_bug`].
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

/// K-4 (was a bug on main): a rect OQPSK at 1200 Bd / 9600 Hz (15, 25 dB) and 1800 Bd /
/// 12000 Hz (25 dB) read QPSK 0.49–0.51, above the guess cap, with ADP's Br 1800 / 1600 Bd
/// (neither the symbol nor the bit rate). Its X² pair at ± its own Br/2 is off the k·Br/4 grid
/// of ADP's Br: the Br is not settled, a QPSK guess.
#[test]
fn slow_oqpsk_rect_wrong_br_bug() {
    let cases: Vec<_> = oqpsk_cases()
        .into_iter()
        .filter(|c| OQPSK_BR_BUG.iter().any(|k| c.0.contains(k)))
        .collect();
    assert_eq!(cases.len(), OQPSK_BR_BUG.len());
    assert_none(&sweep(cases));
}

/// K-4 regression (developer): a clean rect QPSK at the right Br with its carrier at sr/4 and
/// a non-integer number of samples per symbol has a strong X² pair on the clock lines of z²
/// (2·Br and sr − 2·Br: ±0.667·Br about the carrier at 8000 Hz / 1200 Bd / 2000 Hz). It is
/// the clock's, not an OQPSK's: the QPSK stays confirmed (it read a guess, 0.36–0.38, while
/// the neighbouring carriers read 0.77–0.78).
#[test]
fn slow_rect_qpsk_at_sr_quarter_stays_confirmed() {
    let mut cases: Vec<Case> = Vec::new();
    for (sr, br, fc, snr, seed) in [
        (8000.0, 1200.0, 2000.0, 30.0, 1u64),
        (12000.0, 1800.0, 3000.0, 15.0, 2),
        (12000.0, 1800.0, 3000.0, 30.0, 1),
        (16000.0, 2400.0, 4000.0, 40.0, 1),
        (8000.0, 1200.0, 2600.0, 25.0, 1),
    ] {
        let spec = format!(
            "qpsk --pulse rect --sr {sr} --baud {br} --freq {fc} --snr {snr} --seed {seed} --dur 4"
        );
        let t = Truth::psk(4, br, fc);
        cases.push((
            spec.clone(),
            mk(&spec),
            Box::new(move |r| {
                let mut v = psk_checks(&t, r);
                if !(r.label == "QPSK" && confident(r.confidence)) {
                    v.push(format!("not confirmed ({:.2})", r.confidence));
                }
                v
            }),
        ));
    }
    assert_none(&run(cases));
}
