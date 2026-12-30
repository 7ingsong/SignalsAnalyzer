//! Slow sweeps of the P-12 follow-ups on bursts after a gap or a noise lead-in, deep fades
//! and a CW next to a drifting residual carrier (the fast suite runs reduced sets in
//! `p12t2_tester.rs`; shared code `p12t3_common`), one test per seed:
//! - 8-PSK bursts with 10 % in a residual carrier after a noise lead-in (±25 Hz, Medium /
//!   Hard) and around a 2 s gap (10 Hz off drifting ±3 Hz/s, Hard), with and without the
//!   equalizer: each burst followed (main: 25…31 Hz off after the lead-in, burst 2 30 Hz off
//!   after the gap);
//! - the same gaps (2 and 4 s) without a residual carrier, Medium / Hard (main: burst 2 after
//!   the 4 s gap 22…35 Hz off on most runs);
//! - a deep fade (0.5 s at −20 dB) of a residual carrier drifting ±2 Hz/s, Hard (main: 18.5 Hz
//!   off without the equalizer on seed 47; with the equalizer at −2 Hz/s 16…20 Hz off, now
//!   within 10 Hz, 6.9…7.3 Hz on seeds 48 / 49: a known limitation);
//! - a drifting residual carrier next to a steady CW 60 Hz off: Medium at ±1 Hz/s with the CW
//!   at the in-band noise's level followed with the removal reported (main: 8…20 Hz off, no
//!   AFC line); Hard at ±3 Hz/s and a CW 10 dB over the noise are not followed (the known
//!   limitation, `a_drifting_residual_carrier_next_to_a_cw`), but no run takes the CW.

mod ht_common;
mod p12t2_common;
mod p12t3_common;
mod p12t_common;

use p12t3_common::*;
use sa_analysis::phaseplane::PllSpeed;

const BOTH: &[bool] = &[false, true];

fn report(name: &str, (fails, lines): (Vec<String>, Vec<String>), all: &mut Vec<String>) {
    for l in &lines {
        println!("{l}");
    }
    println!("{name}: {} of {} runs failed", fails.len(), lines.len());
    all.extend(fails);
}

fn bursts_and_gaps(seed: u64) {
    let mut fails = Vec::new();
    let mh = &[PllSpeed::Medium, PllSpeed::Hard];
    report(
        "lead-in, residual carrier",
        lead_in_cases(seed, 0.1, &[25.0, -25.0], mh, BOTH),
        &mut fails,
    );
    report(
        "gap, residual carrier",
        gap_cases(seed, 0.1, 2.0, &[3.0, -3.0], &[PllSpeed::Hard], BOTH),
        &mut fails,
    );
    for gap in [2.0, 4.0] {
        report(
            &format!("gap {gap} s, no residual carrier"),
            gap_cases(seed, 0.0, gap, &[3.0, -3.0], mh, BOTH),
            &mut fails,
        );
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

#[test]
fn slow_bursts_and_gaps_seed_111() {
    bursts_and_gaps(111);
}

#[test]
fn slow_bursts_and_gaps_seed_112() {
    bursts_and_gaps(112);
}

#[test]
fn slow_bursts_and_gaps_seed_113() {
    bursts_and_gaps(113);
}

#[test]
fn slow_bursts_and_gaps_seed_114() {
    bursts_and_gaps(114);
}

/// Deep fades on `seed` (47…50), the CW records on `seed + 62` (109…112: the tester's 109 and
/// three more).
fn fades_and_cw(seed: u64) {
    let mut fails = Vec::new();
    let hard = &[PllSpeed::Hard];
    report(
        "deep fade",
        deep_fade_cases(seed, &[2.0, -2.0], hard, &[false], None),
        &mut fails,
    );
    report(
        "deep fade, equalizer",
        deep_fade_cases(seed, &[2.0], hard, &[true], None),
        &mut fails,
    );
    // Known limitation: with the equalizer at −2 Hz/s the loop slips off the drifting
    // carrier after the first fade on seeds 48 / 49 (the AFC's line there is within 16 bins,
    // 2.3 Hz, of the tracked carrier, so nothing changes; a restart of the residual
    // carrier's mean there lost the lock on QSB-faded records) and ends 6.9…7.3 Hz off
    // (main: 16…20 Hz on all four seeds). The 10 Hz bound leaves room for the platform's
    // floating point (a slipping loop's error is chaotic) and still fails main's 16…20 Hz.
    report(
        "deep fade, equalizer, -2 Hz/s",
        deep_fade_cases(seed, &[-2.0], hard, &[true], Some(10.0)),
        &mut fails,
    );
    report(
        "CW at the noise's level, Medium",
        cw_cases(
            seed + 62,
            &[(0.0, 1.0, PllSpeed::Medium), (0.0, -1.0, PllSpeed::Medium)],
            BOTH,
            true,
        ),
        &mut fails,
    );
    report(
        "CW, never taken",
        cw_cases(
            seed + 62,
            &[
                (0.0, 3.0, PllSpeed::Hard),
                (0.0, -3.0, PllSpeed::Hard),
                (10.0, 1.0, PllSpeed::Medium),
                (10.0, -1.0, PllSpeed::Medium),
                (10.0, 3.0, PllSpeed::Hard),
                (10.0, -3.0, PllSpeed::Hard),
            ],
            BOTH,
            false,
        ),
        &mut fails,
    );
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

#[test]
fn slow_fades_and_cw_seed_47() {
    fades_and_cw(47);
}

#[test]
fn slow_fades_and_cw_seed_48() {
    fades_and_cw(48);
}

#[test]
fn slow_fades_and_cw_seed_49() {
    fades_and_cw(49);
}

#[test]
fn slow_fades_and_cw_seed_50() {
    fades_and_cw(50);
}
