//! Tester, K-1 / K-4 / H-4 classifier known-issue fixes, fast subset (debug; the full sweeps
//! are `slow_k8t_classify.rs`, the cases in `k8t_common`): one or two cases of each —
//! QAM-32 / QAM-64 never a confident PSK, PSK-8 at 4 samples per symbol never a confident
//! QPSK (PSK-8 listed), QPSK on an off-grid carrier, RTTY RY at 75 Bd never analog FM, C4FM
//! tone spacing, OQPSK Br.

mod k4t_common;
mod k7t_common;
mod k8t_common;
mod k_common;

use k4t_common::*;
use k7t_common::*;
use k8t_common::*;

#[test]
fn qam32_64_is_never_a_confident_psk() {
    let cases = only(
        qam_cases(),
        &[
            "qam --order 32 --sr 8000 --freq 1800 --baud 1200 --pulse rrc --alpha 0.25 --dur 4 \
             --snr 25 ",
            "qam --order 64 --sr 9600 --freq 2400 --baud 2400 --pulse rect --dur 4 --snr 35 ",
        ],
    );
    assert_none(&run(cases));
}

#[test]
fn psk8_at_4_sps_is_never_a_confident_qpsk() {
    let cases = only(
        psk8_4sps_cases(),
        &["--sr 9600 --freq 2400 --baud 2400 --pulse rect --dur 4 --snr 30 "],
    );
    assert_none(&run(cases));
}

#[test]
fn qpsk_off_grid_carrier_is_not_confidently_wrong() {
    let cases: Vec<_> = qpsk_offset_cases()
        .into_iter()
        .filter(|c| c.0.contains("--freq 2300 --baud 1200 --pulse rect --dur"))
        .collect();
    assert_eq!(cases.len(), 1);
    let (fails, _) = run_qpsk_offset(cases);
    assert_none(&fails);
}

#[test]
fn rtty_ry_at_75_bd_is_never_analog_fm() {
    let cases = only(
        rtty_ry_cases(&[30.0]),
        &["RTTY RY 75 Bd shift 170 ", "RTTY RY 75 Bd shift 425 "],
    );
    assert_none(&run(cases));
}

#[test]
fn c4fm_tone_spacing_within_3_percent() {
    let cases = only(
        c4fm_cases(),
        &["c4fm --sr 24000 --dur 5 --freq 7000 --seed 86002 fading 0 Hz"],
    );
    assert_none(&run(cases));
}

#[test]
fn oqpsk_confirms_no_wrong_br() {
    let cases: Vec<_> = oqpsk_cases()
        .into_iter()
        .filter(|c| c.0.contains("--baud 600 --pulse rect --dur 4 --snr 25"))
        .collect();
    assert_eq!(cases.len(), 1);
    assert_none(&sweep(cases));
}
