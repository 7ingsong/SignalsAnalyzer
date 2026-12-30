//! Tester, second round on the P-12 residual-carrier follow-ups (the AFC's piecewise
//! removal of a drifting residual carrier, the release of the carrier-dominated state after
//! an unmodulated preamble, the equalizer display's gain): the edge cases
//! `p12t_residual_edges.rs` / `slow_p12t_residual_followups.rs` do not reach. Reduced sets;
//! the sweeps are in `slow_p12t2_residual_sweeps.rs` (shared code `p12t2_common`).
//!
//! Records: `p12t_common::Rec` (complex I/Q, 8 kHz, RRC 0.35, 2400 Bd, carrier 1800 Hz).
//! Limits: P-12's 3 Hz (Slow / Medium) and 6 Hz (Fast / Hard) after the acquisition; a
//! removed carrier's share within 0.04 of the true one (the developer's convention).

mod ht_common;
mod p12t2_common;
mod p12t3_common;
mod p12t_common;

use ht_common::{Mod, limit, params};
use p12t_common::{BR, FC, Rec, dev, run};
use p12t2_common::*;
use sa_analysis::phaseplane::PllSpeed;

/// Residual carrier (10 %) drifting at rates other than the developer's (1 / 2 / 8 Hz/s,
/// both signs) on BPSK (10 dB), QPSK (12 dB) and 8-PSK (14 dB), 10 Hz off at the start, 10 s,
/// seed 47: Medium at ±1 / ±2 Hz/s, Fast at ±2, Hard at all, with and without the equalizer.
/// Within the speed's limit after 1.5 s; QPSK / 8-PSK report the removal, a BPSK does not.
#[test]
fn residual_carrier_drifting_1_2_8_hz_per_s_on_bpsk_qpsk_8psk() {
    let mut cases = Vec::new();
    for (m, esn0) in [(Mod::Bpsk, 10.0), (Mod::Qpsk, 12.0), (Mod::Psk8, 14.0)] {
        for rate in [1.0f64, -1.0, 2.0, -2.0, 8.0, -8.0] {
            let speeds: &[PllSpeed] = match rate.abs() as u32 {
                1 => &[PllSpeed::Medium, PllSpeed::Hard],
                2 => &[PllSpeed::Medium, PllSpeed::Fast, PllSpeed::Hard],
                _ => &[PllSpeed::Hard],
            };
            for &pll in speeds {
                for eq in [false, true] {
                    cases.push((m, esn0, 0.1, rate, pll, eq, 47));
                }
            }
        }
    }
    let (fails, lines) = drift_cases(&cases);
    lines.iter().for_each(|l| println!("{l}"));
    println!("{} of {} failed", fails.len(), lines.len());
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// Unmodulated preambles of lengths just under / over the running mean's 512 symbols and the
/// release's 1024 (480, 500, 520, 560, 1000, 1020, 1030, 1100, and 3000), then 8-PSK data at
/// 14 dB with 10 % in a residual carrier, 25 Hz off, Medium / Hard, with and without the
/// equalizer, each against the same record without the preamble (`preamble_cases`): the
/// preamble costs neither the removal nor the carrier (over 3…8 s).
#[test]
fn preambles_around_512_and_1024_symbols_then_a_residual_carrier() {
    let mut cases = Vec::new();
    for pre in [480, 500, 520, 560, 1000, 1020, 1030, 1100, 3000] {
        for pll in [PllSpeed::Medium, PllSpeed::Hard] {
            for eq in [false, true] {
                cases.push((Mod::Psk8, 14.0, pre, 0.1, 25.0, pll, eq, 101));
            }
        }
    }
    let (fails, lines) = preamble_cases(&cases);
    lines.iter().for_each(|l| println!("{l}"));
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// A preamble at a low S/N: QPSK at Es/N0 8 dB (a preamble's share 1/(1 + N/S) ≈ 0.86, over
/// the 0.8 that marks a preamble) and 10 dB, preamble 1200 symbols, then 10 % in the carrier,
/// on the carrier and 20 Hz off, Medium / Hard, with and without the equalizer: the preamble
/// costs nothing against the same record without it (`preamble_cases`). Measured: without the
/// equalizer removed (share 0.079…0.089) and followed; with it at 8 dB nothing is removed and
/// the carrier is not locked, also without the preamble (and on main): a limit of the record,
/// not of the release. Main (baada8f) fails the runs without the equalizer (never removed after
/// the preamble).
#[test]
fn a_preamble_at_a_low_snr_is_still_released() {
    let mut cases = Vec::new();
    for esn0 in [8.0, 10.0] {
        for off in [0.0, 20.0] {
            for pll in [PllSpeed::Medium, PllSpeed::Hard] {
                for eq in [false, true] {
                    cases.push((Mod::Qpsk, esn0, 1200, 0.1, off, pll, eq, 103));
                }
            }
        }
    }
    let (fails, lines) = preamble_cases(&cases);
    lines.iter().for_each(|l| println!("{l}"));
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// A preamble followed by a carrier-dominated PSK (QPSK / 8-PSK with 60 % of the power in
/// the carrier, Es/N0 10 / 14 dB; preamble 600 / 1200 / 2500 symbols, on the carrier and
/// 25 Hz off, every speed, with and without the equalizer): no removal that the same record
/// without the preamble does not have (the preamble's release restarts the mean, which must
/// see the 60 % carrier as carrier-dominated again).
#[test]
fn a_preamble_then_a_carrier_dominated_psk_stays_uncleaned() {
    let mut cases = Vec::new();
    for (m, esn0) in [(Mod::Qpsk, 10.0), (Mod::Psk8, 14.0)] {
        for pre in [600, 1200, 2500] {
            for off in [0.0, 25.0] {
                for pll in PllSpeed::ALL {
                    for eq in [false, true] {
                        cases.push((m, esn0, pre, 0.6, off, pll, eq, 105));
                    }
                }
            }
        }
    }
    let (fails, lines) = dominated_after_preamble(&cases);
    lines.iter().for_each(|l| println!("{l}"));
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// A carrier-dominated PSK after an unmodulated preamble is not cleaned (as without the
/// preamble): 8-PSK at 14 dB with 50 % in the carrier on the carrier after 600 symbols of
/// preamble (Fast / Hard with the equalizer), QPSK at 10 dB 50 % 25 Hz off after 1200 (Hard,
/// no equalizer) and QPSK at 8 dB 60 % 25 Hz off after 600 (Fast, no equalizer), seed 105.
/// These were reported removed (0.399) when the preamble's release let the new mean of the
/// 50…60 % carrier, which dips while its loop wanders, turn the removal on and never latch the
/// carrier-dominated state again. Fixed: after a release the state latches again from 0.25,
/// the removal waits for the share to stay in its turn-on window for 512 symbols, and a
/// removal that ends in the latched state is withdrawn from the report. The sweep is
/// `slow_p12t2_residual_sweeps::slow_dominated_after_a_preamble_seed_*`.
#[test]
fn a_preamble_then_a_50_percent_carrier_is_cleaned() {
    let (fails, lines) = dominated_after_preamble(&[
        (Mod::Psk8, 14.0, 600, 0.5, 0.0, PllSpeed::Fast, true, 105),
        (Mod::Psk8, 14.0, 600, 0.5, 0.0, PllSpeed::Hard, true, 105),
        (Mod::Qpsk, 10.0, 1200, 0.5, 25.0, PllSpeed::Hard, false, 105),
        (Mod::Qpsk, 8.0, 600, 0.6, 25.0, PllSpeed::Fast, false, 105),
    ]);
    lines.iter().for_each(|l| println!("{l}"));
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// A second unmodulated preamble late in a record whose residual carrier was removed for
/// seconds keeps the report (it used to be withdrawn, as for a 50…60 % carrier that latches
/// again after a release): 600 symbols of preamble at the start and 600 more at 7 s of an
/// 8 s record, 10 % in the carrier, 25 Hz off; 8-PSK at 14 dB / QPSK at 10 dB, seed 101,
/// Medium / Hard with and without the equalizer. The removal is reported with the carrier's
/// share (within 0.04 of 0.1, not the late preamble's rising mean) and the carrier is
/// followed over 3…7 s.
#[test]
fn a_late_second_preamble_keeps_the_report() {
    let mut fails = Vec::new();
    for (m, esn0) in [(Mod::Psk8, 14.0), (Mod::Qpsk, 10.0)] {
        let mut syms = preamble_syms(m, 600, n_syms(8.0), 101);
        let at = (7.0 * BR) as usize;
        syms.iter_mut().skip(at).take(600).for_each(|s| *s = 0);
        let mut rec = Rec::new(m, esn0, 8.0, 101);
        rec.resid = 0.1;
        rec.syms = Some(syms);
        let s = rec.build(|_| Some(0.0), |_| 25.0);
        for pll in [PllSpeed::Medium, PllSpeed::Hard] {
            for eq in [false, true] {
                let r = run(&s, m, pll, eq);
                let share = r.stats.residual_carrier_share;
                let d = dev(&r, 0, 3.0, 7.0, |_| 25.0);
                let l = format!(
                    "{} {esn0} dB {} eq {eq}: removed {share:?}, {d:.2} Hz off",
                    m.name(),
                    pll.name()
                );
                println!("{l}");
                if share.is_none_or(|v| (v - 0.1).abs() > 0.04) || d > limit(pll) {
                    fails.push(l);
                }
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// A preamble shorter than the running mean's 512 symbols but long enough to put its share
/// over 0.4 (256 / 384 symbols) is released like a longer one: 8-PSK at 14 dB / QPSK at 10 dB
/// with 10 % in the carrier, 25 Hz off, seed 101, Medium / Hard with and without the
/// equalizer: removed as without the preamble. It used to latch the carrier-dominated state
/// for good (the long mean's share at symbol 512 is 0.45…0.7, under the 0.8 that marks a
/// preamble; also on main); the preamble is now marked by a 128-symbol mean. The sweep is
/// `slow_p12t2_residual_sweeps::slow_short_preamble_lengths`.
#[test]
fn a_preamble_shorter_than_the_window_latches() {
    let mut cases = Vec::new();
    for (m, esn0) in [(Mod::Psk8, 14.0), (Mod::Qpsk, 10.0)] {
        for pre in [256, 384] {
            for pll in [PllSpeed::Medium, PllSpeed::Hard] {
                for eq in [false, true] {
                    cases.push((m, esn0, pre, 0.1, 25.0, pll, eq, 101));
                }
            }
        }
    }
    let (fails, lines) = preamble_cases(&cases);
    lines.iter().for_each(|l| println!("{l}"));
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// A drifting CW interferer near the PSK: 8-PSK at 14 dB without a residual carrier, 8 s,
/// Medium / Hard, with and without the equalizer; the CW `(PSK's offset, CW's start, Hz/s,
/// dB over the noise in the band)`:
/// - starting at / next to the carrier and drifting away: PSK on the carrier, CW from +2 Hz at
///   +3 Hz/s and from 0 Hz at +6 Hz/s; PSK 15 Hz off, CW from 15.5 Hz at −4 Hz/s; 5 / 10 dB:
///   followed within the speed's limit after 1.5 s. Main (baada8f) has no AFC line there and
///   stays at the entered carrier: 15…20 Hz off on the PSK 15 Hz off and, Hard with the
///   equalizer, 10…11 Hz off on two of the others; here the piecewise removal of the drifting
///   tone gives the AFC its line (≤ 4.6 Hz). A CW starting at the carrier is reported removed
///   with ≈ 1.5 % (5…13 % with the equalizer), here and on main alike: printed only.
/// - far from the carrier: PSK on the carrier, CW from +40 Hz at +4 Hz/s and from −35 Hz at
///   −3 Hz/s, 10 / 15 dB: never reported as a residual carrier; followed within the limit
///   except Hard with the equalizer, printed only (9.5 / 9.8 Hz at 10 dB, the same on main:
///   no AFC line and the loop pulled by the CW, P-12's known limitation of a strong tone).
#[test]
fn a_drifting_cw_near_the_carrier() {
    let mut fails = Vec::new();
    let cases: &[(f64, f64, f64, &[f64])] = &[
        (0.0, 40.0, 4.0, &[10.0, 15.0]),
        (0.0, -35.0, -3.0, &[10.0, 15.0]),
        (0.0, 2.0, 3.0, &[5.0, 10.0]),
        (0.0, 0.0, 6.0, &[5.0, 10.0]),
        (15.0, 15.5, -4.0, &[5.0, 10.0]),
    ];
    for &(off, c0, rate, dbs) in cases {
        for &db in dbs {
            let s = Rec::new(Mod::Psk8, 14.0, 8.0, 115).build(|_| Some(0.0), move |_| off);
            let s = add_tone(&s, 14.0, db, (0.0, 8.0), move |t| c0 + rate * t);
            let far = (c0 - off).abs() >= 30.0;
            for pll in [PllSpeed::Medium, PllSpeed::Hard] {
                for eq in [false, true] {
                    let r = run(&s, Mod::Psk8, pll, eq);
                    let d = dev(&r, 0, 1.5, 8.0, move |_| off);
                    let tag = format!(
                        "PSK {off} Hz, CW {c0:+} Hz {rate:+} Hz/s {db} dB {} eq {eq}",
                        pll.name()
                    );
                    let l = line(&tag, &r, d);
                    println!("{l}");
                    let check_dev = !(far && pll == PllSpeed::Hard && eq);
                    if (check_dev && d > limit(pll))
                        || (far && r.stats.residual_carrier_share.is_some())
                    {
                        fails.push(l);
                    }
                }
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// A drifting residual carrier next to a steady CW 60 Hz off the entered carrier at the level
/// of the noise in the symbol band (4 % of the signal's power, the carrier 10 %): 8-PSK at
/// 14 dB, 10 Hz off drifting ±1 Hz/s, Medium, seed 109, with and without the equalizer:
/// followed within the limit with the carrier removed (share within 0.04 of 0.10; 0.3…0.5 Hz).
/// Before (main f17193f) no AFC line (the X^8 of the PSK and the CW holds the CW's line at 8
/// times its offset, so neither tone removed alone left the PSK's line) and 8…20 Hz off; the
/// AFC now removes both tones, piecewise, and takes the line at the residual carrier's. The
/// CW is never taken (Hard at +3 Hz/s with the CW at 0 / 10 dB, not followed: the known
/// limitation of `a_drifting_residual_carrier_next_to_a_cw`). Seeds 109…112:
/// `slow_p12t3_gap_cw`.
#[test]
fn a_drifting_residual_carrier_next_to_a_weak_cw() {
    use p12t3_common::cw_cases;
    let mut fails = Vec::new();
    let medium = [(0.0, 1.0, PllSpeed::Medium), (0.0, -1.0, PllSpeed::Medium)];
    let (f, lines) = cw_cases(109, &medium, &[false, true], true);
    fails.extend(f);
    let hard = [(0.0, 3.0, PllSpeed::Hard), (10.0, 3.0, PllSpeed::Hard)];
    let (f, more) = cw_cases(109, &hard, &[false], false);
    fails.extend(f);
    for l in lines.iter().chain(&more) {
        println!("{l}");
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// KNOWN LIMITATION (P-12; the same without a residual carrier): a residual carrier drifting
/// ±3 Hz/s (Hard) next to a steady CW 60 Hz off at the noise's level, or any drift next to a
/// CW 10 dB over the noise (40 % of the signal's power), is not followed: 8-PSK at 14 dB with
/// 10 % in the carrier, 10 Hz off, seed 109, with and without the equalizer: 10…30 Hz off
/// after 1.5 s (main: 8…40 Hz off, no AFC line). The AFC now takes the residual carrier's line
/// (both tones removed) and the carrier is never the CW, but the decision-directed loop does
/// not hold it: the CW at the noise's level halves the S/N (the running M2M4 S/N 8…10 dB,
/// under 8-PSK's decision level of 11.9 dB, so Hard runs on its capped gain and slips under
/// a 3 Hz/s drift), a CW 10 dB over the noise leaves the decisions unreliable (S/I 4 dB, the
/// strong-tone limitation of P-12). A plain 8-PSK (no residual carrier) with the CW at 0 dB
/// drifting +3 Hz/s is not followed either (40 Hz off, no AFC line); without the CW the same
/// drifts are followed (`drift_cases`). A fix would need the CW cancelled before the loop.
///
/// Worse than main on one corner (the review's sweep of 864 CW runs, the rest within 0.3 Hz or
/// better): 10 % drifting −3 Hz/s next to a CW 10 dB over the noise at Es/N0 16 dB, Fast /
/// Hard with the equalizer, seeds 21 / 22, 17…18 Hz off over the record on main, 28…30 Hz
/// now. The loop slips off the drifting carrier in both; the AFC's re-checks of the long
/// unlock now measure the carrier with both tones removed, and the last one, near the end of
/// the record, reads the drifting carrier there (Fast: −19.4 Hz, the true carrier ending at
/// −20 Hz; the CW is at +60 Hz), so the readout differs from main's (none) but is no CW's.
#[test]
#[ignore = "KNOWN LIMITATION: a residual carrier drifting 3 Hz/s next to a CW at the noise's level, or next to a CW 10 dB over it, is not followed (decisions unreliable; same without a residual carrier)"]
fn a_drifting_residual_carrier_next_to_a_cw() {
    use p12t3_common::cw_cases;
    let cases = [
        (0.0, 3.0, PllSpeed::Hard),
        (0.0, -3.0, PllSpeed::Hard),
        (10.0, 3.0, PllSpeed::Hard),
        (10.0, -3.0, PllSpeed::Hard),
        (10.0, -1.0, PllSpeed::Medium),
    ];
    let (fails, lines) = cw_cases(109, &cases, &[false, true], true);
    for l in &lines {
        println!("{l}");
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// An 8-PSK (14 dB, seed 111) with 10 % in a residual carrier at `df(t)` Hz off: burst
/// 0…4 s, noise 4…6 s, burst 6…10 s; Hard. Returns the deviations over 1.5…4 s (burst 1) and
/// 7.2…10 s (burst 2) and the run's line.
fn bursts_run(df: fn(f64) -> f64, eq: bool) -> (f64, f64, String) {
    let mut rec = Rec::new(Mod::Psk8, 14.0, 10.0, 111);
    rec.resid = 0.1;
    let s = rec.build(|t| (!(4.0..6.0).contains(&t)).then_some(0.0), df);
    let r = run(&s, Mod::Psk8, PllSpeed::Hard, eq);
    let d1 = dev(&r, 0, 1.5, 4.0, df);
    let d2 = dev(&r, 0, 7.2, 10.0, df);
    let l = format!(
        "{}, burst 1 {d1:.2}, burst 2 {d2:.2}",
        line(&format!("bursts eq {eq}"), &r, d1.max(d2))
    );
    (d1, d2, l)
}

/// Bursts with a residual carrier (`bursts_run`), Hard, with and without the equalizer:
/// - steady 25 Hz off: both bursts followed within Hard's limit and the removal reported;
/// - drifting +3 Hz/s from 10 Hz off: burst 1 followed within the limit (0.7 Hz; main 19.7 Hz
///   without the equalizer, no AFC line). Burst 2 after the gap is
///   `bursts_after_a_gap_or_lead_in_with_a_residual_carrier`.
#[test]
fn bursts_with_a_residual_carrier() {
    let mut fails = Vec::new();
    for eq in [false, true] {
        let (d1, d2, l) = bursts_run(|_| 25.0, eq);
        println!("steady: {l}");
        if d1 > 6.0 || d2 > 6.0 || !l.contains("removed Some") {
            fails.push(format!("steady: {l}"));
        }
        let (d1, _, l) = bursts_run(|t| 10.0 + 3.0 * t, eq);
        println!("drifting: {l}");
        if d1 > 6.0 {
            fails.push(format!("drifting: {l}"));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// P-12: "with the AFC on, a burst 10 dB over a noise lead-in or gap starts a new acquisition
/// … with the AFC measuring the burst again". An 8-PSK burst (14 dB) with 10 % of its power in
/// a residual carrier:
/// - after a noise lead-in (steady 25 Hz off, noise 0…1.5 s, burst 1.5…5 s, noise 5…7 s,
///   burst 7…11 s, Medium / Hard, no equalizer): followed (0.2…0.8 Hz). Before (main
///   baada8f…f17193f) never acquired, 25…31 Hz off with `afc_offset_hz` = Some(0.0): the
///   burst's check (`validate_afc`) compared the X^M lines on the received block, where the
///   carrier has collapsed the burst's line, and kept the entered carrier;
/// - after a gap, drifting +3 Hz/s (`bursts_run`, Hard, with and without the equalizer): burst 2
///   followed (0.6 / 0.8 Hz). Before 30…31 Hz off: the 2 s gap 14 dB under the burst was no
///   rise for the fade guard, so the loop met burst 2 at the first AFC line (+10.28 Hz; the
///   carrier is at +28 Hz by then); now the end of the drop has the AFC measure it again,
///   and its line, far from the tracked carrier, starts a new acquisition.
///
/// Each burst within the limit 1.2…1.5 s after its start.
#[test]
fn bursts_after_a_gap_or_lead_in_with_a_residual_carrier() {
    let mut rec = Rec::new(Mod::Psk8, 14.0, 11.0, 111);
    rec.resid = 0.1;
    let s = rec.build(
        |t| ((1.5..5.0).contains(&t) || t >= 7.0).then_some(0.0),
        |_| 25.0,
    );
    let mut fails = Vec::new();
    for pll in [PllSpeed::Medium, PllSpeed::Hard] {
        let r = run(&s, Mod::Psk8, pll, false);
        let d1 = dev(&r, 0, 3.0, 5.0, |_| 25.0);
        let d2 = dev(&r, 0, 8.5, 11.0, |_| 25.0);
        let l = format!(
            "{}, burst 1 {d1:.2}, burst 2 {d2:.2}",
            line(&format!("lead-in {}", pll.name()), &r, d1.max(d2))
        );
        println!("{l}");
        if d1 > limit(pll) || d2 > limit(pll) {
            fails.push(l);
        }
    }
    for eq in [false, true] {
        let (_, d2, l) = bursts_run(|t| 10.0 + 3.0 * t, eq);
        println!("gap, drifting: {l}");
        if d2 > 6.0 {
            fails.push(format!("gap, drifting: {l}"));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// An 8-PSK (14 dB, seed 47) with 10 % in a residual carrier drifting +2 Hz/s from 10 Hz off,
/// 10 s, with the fades `fades` (`(from s, length s, dB)`); returns the largest deviation over
/// 1.5 s … the first fade and from 1 s after each fade to the next (or the end) (infinite when
/// nothing was removed), and the run's line.
fn faded(fades: &[(f64, f64, f64)], pll: PllSpeed, eq: bool) -> (f64, String) {
    let df = |t: f64| 10.0 + 2.0 * t;
    let mut rec = Rec::new(Mod::Psk8, 14.0, 10.0, 47);
    rec.resid = 0.1;
    let fl = fades.to_vec();
    let s = rec.build(
        move |t| {
            Some(
                fl.iter()
                    .find(|f| (f.0..f.0 + f.1).contains(&t))
                    .map_or(0.0, |f| f.2),
            )
        },
        df,
    );
    let r = run(&s, Mod::Psk8, pll, eq);
    let mut wins = vec![(1.5, fades[0].0)];
    for (i, f) in fades.iter().enumerate() {
        let end = fades.get(i + 1).map_or(10.0, |n| n.0);
        wins.push((f.0 + f.1 + 1.0, end));
    }
    let d = wins
        .iter()
        .map(|&(a, b)| dev(&r, 0, a, b, df))
        .fold(0.0, f64::max);
    let l = line(&format!("fades {fades:?} {} eq {eq}", pll.name()), &r, d);
    let removed = r.stats.residual_carrier_share.is_some();
    (if removed { d } else { f64::INFINITY }, l)
}

const SHALLOW: &[(f64, f64, f64)] = &[(3.0, 0.3, -12.0), (6.0, 0.3, -10.0)];
const DEEP: &[(f64, f64, f64)] = &[(3.0, 0.3, -12.0), (6.0, 0.5, -20.0)];

/// Fades of a continuous 8-PSK with a drifting residual carrier (`faded`), Hard: 0.3 s at
/// −12 dB at 3 s and 0.3 s at −10 dB at 6 s, with and without the equalizer, and with a deep
/// second fade (0.5 s at −20 dB) with the equalizer: followed within 6 Hz from 1 s after each
/// fade and the removal reported (0.7…1.9 Hz). Medium (2 Hz/s is over its 1 Hz/s design drift)
/// printed only: 2.9…3.0 Hz without the equalizer, 8 / 16 Hz with it shortly after the fade
/// (the same on main). Hard without the equalizer after the deep fade:
/// `fades_deep_with_a_drifting_residual_carrier`.
#[test]
fn fades_with_a_drifting_residual_carrier() {
    let mut fails = Vec::new();
    for (fades, pll, eq, check) in [
        (SHALLOW, PllSpeed::Hard, false, true),
        (SHALLOW, PllSpeed::Hard, true, true),
        (DEEP, PllSpeed::Hard, true, true),
        (SHALLOW, PllSpeed::Medium, false, false),
        (SHALLOW, PllSpeed::Medium, true, false),
        (DEEP, PllSpeed::Medium, false, false),
        (DEEP, PllSpeed::Medium, true, false),
    ] {
        let (d, l) = faded(fades, pll, eq);
        println!("{l}");
        if check && d > limit(pll) {
            fails.push(l);
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// After the deep fade (0.5 s at −20 dB at 6 s) of the drifting residual-carrier 8-PSK of
/// `faded`, Hard without the equalizer: within 6 Hz from 1 s after the fade (0.6 Hz). Before (main
/// baada8f…f17193f) the loop, which lost the carrier in the fade, met the signal at the first
/// AFC line (+10.25 Hz; the carrier is at +22 Hz by then) and ended 18.5 Hz off: the end of a
/// fade the loop did not stay locked through now has the AFC measure the signal again, as
/// after a gap (`bursts_after_a_gap_or_lead_in_with_a_residual_carrier`).
#[test]
fn fades_deep_with_a_drifting_residual_carrier() {
    let (d, l) = faded(DEEP, PllSpeed::Hard, false);
    println!("{l}");
    assert!(d <= 6.0, "{l}");
}

/// The equalizer display after the loops are reset by hand in the middle of the record
/// ([`sa_analysis::phaseplane::SymbolSync::reset_loops`], streamed as `demodulate` does):
/// 8-PSK at 14 dB with 10 % in the carrier, 25 Hz off, 8 s, reset at symbol 9600 (4 s),
/// Medium / Hard, seeds 50 / 51. Before the reset (0.75…4 s) and from 0.75 s after it, every
/// block of 300 shown symbols holds 5…20 % of its power in its mean; right after the reset
/// (until the removal turns on again) no block of 100 holds more than 25 % (a stale gain from
/// before the reset would scale the added-back carrier; the display shows the raw output
/// there, ≈ 10 %).
#[test]
fn equalizer_display_after_a_manual_reset_mid_record() {
    let df = |_: f64| 25.0;
    let reset = (4.0 * BR) as usize;
    let mut fails = Vec::new();
    for seed in [50, 51] {
        let mut rec = Rec::new(Mod::Psk8, 14.0, 8.0, seed);
        rec.resid = 0.1;
        let s = rec.build(|_| Some(0.0), df);
        for pll in [PllSpeed::Medium, PllSpeed::Hard] {
            let mut p = params(Mod::Psk8, pll, FC, BR);
            p.eq.enabled = true;
            let (sync, at) = stream_with_reset(&s, &p, Some(reset));
            let at = at.expect("reset");
            let st = sync.stats();
            let y = &sync.symbols;
            let tag = format!("seed {seed} {}", pll.name());
            println!(
                "{tag}: reset at stored symbol {at}, removed {:?}, MER {:.2}, symbols {}",
                st.residual_carrier_share,
                st.mer_db,
                y.len()
            );
            let blocks = |a0: usize, a1: usize, n: usize| {
                let mut v = Vec::new();
                let mut a = a0;
                while a + n <= a1.min(y.len()) {
                    v.push((a, shown_share(y, a, a + n)));
                    a += n;
                }
                v
            };
            let w = (0.75 * BR) as usize;
            let before = blocks(w, at, 300);
            let after = blocks(at + w, y.len(), 300);
            let early = blocks(at, at + w, 100);
            println!(
                "  before {:?}\n  early {:?}\n  after {:?}",
                before
                    .iter()
                    .map(|b| format!("{:.3}", b.1))
                    .collect::<Vec<_>>(),
                early
                    .iter()
                    .map(|b| format!("{:.3}", b.1))
                    .collect::<Vec<_>>(),
                after
                    .iter()
                    .map(|b| format!("{:.3}", b.1))
                    .collect::<Vec<_>>()
            );
            for (a, sh) in before.iter().chain(after.iter()) {
                if !(0.05..0.2).contains(sh) {
                    fails.push(format!("{tag}: symbols {a}…{}: shown {sh:.3}", a + 300));
                }
            }
            for (a, sh) in &early {
                if *sh > 0.25 {
                    fails.push(format!("{tag}: early {a}…{}: shown {sh:.3}", a + 100));
                }
            }
            if st.residual_carrier_share.is_none() {
                fails.push(format!("{tag}: no removal reported"));
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// The equalizer display with AutoReset (NonStop, two passes, the loops reset at the start
/// of pass 2): 8-PSK at 14 dB with 10 % in the carrier, 25 Hz off, 5 s, Medium / Hard, seeds
/// 50 / 51: on each pass every block of 300 shown symbols from 0.75 s on holds 5…20 % of its
/// power in its mean, and no block of 100 in pass 2's first 0.75 s more than 25 % (nothing of
/// pass 1's gain carried over).
#[test]
fn equalizer_display_with_auto_reset() {
    let df = |_: f64| 25.0;
    let mut fails = Vec::new();
    for seed in [50, 51] {
        let mut rec = Rec::new(Mod::Psk8, 14.0, 5.0, seed);
        rec.resid = 0.1;
        let s = rec.build(|_| Some(0.0), df);
        for pll in [PllSpeed::Medium, PllSpeed::Hard] {
            let mut p = params(Mod::Psk8, pll, FC, BR);
            p.eq.enabled = true;
            p.passes = 2;
            p.non_stop = true;
            let r = ht_common::demod(&s, &p);
            assert_eq!(r.pass_starts.len(), 2);
            let y = &r.symbols;
            let tag = format!("AutoReset seed {seed} {}", pll.name());
            let w = (0.75 * BR) as usize;
            let mut msg = format!("{tag}: removed {:?}", r.stats.residual_carrier_share);
            for (i, &base) in r.pass_starts.iter().enumerate() {
                let end = r.pass_starts.get(i + 1).copied().unwrap_or(y.len());
                let mut a = base + w;
                while a + 300 <= end {
                    let sh = shown_share(y, a, a + 300);
                    msg.push_str(&format!(" {sh:.3}"));
                    if !(0.05..0.2).contains(&sh) {
                        fails.push(format!("{tag}: pass {} {a}: shown {sh:.3}", i + 1));
                    }
                    a += 300;
                }
                if i == 1 {
                    let mut a = base;
                    while a + 100 <= base + w {
                        let sh = shown_share(y, a, a + 100);
                        if sh > 0.25 {
                            fails.push(format!("{tag}: pass 2 early {a}: shown {sh:.3}"));
                        }
                        a += 100;
                    }
                }
                msg.push_str(" |");
            }
            println!("{msg}");
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// Main (baada8f) on the golden records of `p12t2_common::goldens` (no residual carrier;
/// steady / drifting CWs, bursts, a preamble, BPSK, QAM): the run fingerprints
/// (`p12t2_common::fingerprint`: every stored symbol's bits and decision, the track, the final
/// carrier, MER, lock and AFC), printed by `print_golden_fingerprints` on a checkout of
/// baada8f with this branch's test helpers.
const MAIN_GOLDEN: &[(u64, &str)] = &[
    (
        0xd6c9cb370afbb125,
        "8-PSK 25 Hz Medium eq false: final 1825.0804, MER 14.113, AFC Some(24.995179545771236), locked true, removed None",
    ),
    (
        0x6920416baa42089b,
        "8-PSK 25 Hz Hard eq true: final 1825.1929, MER 13.960, AFC Some(24.995179545771236), locked true, removed None",
    ),
    (
        0x935b104ca0b32d67,
        "QPSK drift 2 Hard eq false: final 1826.0514, MER 10.058, AFC Some(10.189914909701455), locked true, removed None",
    ),
    (
        0x896b02f0a6514b47,
        "QPSK drift 2 Fast eq true: final 1826.2059, MER 10.288, AFC Some(10.189914909701455), locked true, removed None",
    ),
    (
        0xd9db1a7867f18b8d,
        "8-PSK drift 5 Hard eq false: final 1850.0682, MER 13.913, AFC Some(10.53335127410191), locked true, removed None",
    ),
    (
        0xa1fb4e1e31cb1004,
        "8-PSK drift 5 Hard eq true: final 1850.0855, MER 13.991, AFC Some(10.53335127410191), locked true, removed None",
    ),
    (
        0x537d9f0fe917eae8,
        "8-PSK CW 100 Medium eq false: final 1800.2088, MER 3.548, AFC None, locked false, removed None",
    ),
    (
        0x2661217ea63d387d,
        "8-PSK CW 100 Hard eq true: final 1819.8352, MER 8.464, AFC None, locked false, removed None",
    ),
    (
        0x44f82e9be66553e8,
        "8-PSK weak CW 60 Fast eq false: final 1860.0532, MER 11.443, AFC Some(60.02429653499008), locked false, removed None",
    ),
    (
        0x41630b94ac205fc3,
        "8-PSK weak CW 60 Hard eq true: final 1860.1231, MER 18.152, AFC Some(60.02429653499008), locked false, removed None",
    ),
    (
        0xdca26ce36cccd03a,
        "8-PSK drifting CW Medium eq false: final 1799.6358, MER 4.336, AFC None, locked false, removed None",
    ),
    (
        0x4249ffaf04a69c6b,
        "8-PSK drifting CW Hard eq true: final 1863.5125, MER 13.048, AFC None, locked false, removed None",
    ),
    (
        0xaad2d16c1e0e909f,
        "BPSK 30 Hz Medium eq false: final 1830.1352, MER 10.333, AFC Some(30.018485489737294), locked true, removed None",
    ),
    (
        0xb905bd6f75998ca3,
        "BPSK 30 Hz Hard eq true: final 1830.0605, MER 10.141, AFC Some(30.018485489737294), locked true, removed None",
    ),
    (
        0xf1060128a42df462,
        "QAM-16 Medium eq true: final 1804.9633, MER 19.880, AFC Some(4.992285679010353), locked true, removed None",
    ),
    // The Fast burst run changed on purpose (P-12 follow-up, `SymbolSync::gap_ended`): during
    // the 3 s gap 12 dB under the bursts the fade guard's reference crept down, so burst 2
    // (60 Hz off) was no restart's rise and main's loop met it at its old carrier; the end of
    // the drop now has the AFC measure it again. Over 9…12 s: 60.9 → 1.0 Hz off. Main's entry:
    // (0x97684dce1ce0aaa0, "8-PSK bursts Fast eq false: final 1859.9862, MER 3.745,
    // AFC Some(60.00098433426908), locked false, removed None").
    (
        0x67ca42520faaa218,
        "8-PSK bursts Fast eq false: final 1859.9862, MER 3.745, AFC Some(60.002928565490265), locked false, removed None",
    ),
    (
        0x82b3037dd8c79a49,
        "8-PSK bursts Hard eq true: final 1859.7385, MER 5.930, AFC Some(60.002928565490265), locked false, removed None",
    ),
    (
        0x9c3bdc35a9a67e6b,
        "8-PSK preamble Medium eq false: final 1825.0531, MER 14.088, AFC Some(24.96933688022714), locked true, removed None",
    ),
    (
        0xc895ad3c7e6db4ef,
        "8-PSK preamble Hard eq true: final 1825.0051, MER 13.942, AFC Some(24.96933688022714), locked true, removed None",
    ),
];

/// Prints the golden fingerprints (run on main to fill `MAIN_GOLDEN`).
#[test]
#[ignore = "prints the golden fingerprints (run on a checkout of main)"]
fn print_golden_fingerprints() {
    for g in goldens() {
        let (h, s) = golden_run(&g);
        println!("    (0x{h:016x}, \"{s}\"),");
    }
}

/// The numbers of a golden summary ("final F, MER M, AFC Some(A), …"), in order.
fn summary_numbers(s: &str) -> Vec<f64> {
    let tail = s.split_once(": ").map_or(s, |(_, t)| t);
    tail.split(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-'))
        .filter_map(|w| w.parse::<f64>().ok())
        .collect()
}

/// Two golden summaries agree off Apple silicon: the same label, lock and removal words,
/// the final carrier within 0.01 Hz, the MER within 0.05 dB and the AFC within 1e-4 Hz
/// (libm rounding differs in the last bits between targets).
fn summaries_agree(got: &str, want: &str) -> bool {
    let words = |s: &str| {
        s.split(|c: char| c.is_ascii_digit() || c == '.' || c == '-')
            .collect::<String>()
    };
    let (g, w) = (summary_numbers(got), summary_numbers(want));
    let tol = [0.01, 0.05, 1e-4];
    words(got) == words(want)
        && g.len() == w.len()
        && g.iter()
            .zip(&w)
            .enumerate()
            .all(|(i, (a, b))| (a - b).abs() <= *tol.get(i).unwrap_or(&1e-9))
}

/// Records without a residual carrier are demodulated exactly as on main: the same
/// fingerprint for every golden run (the follow-ups change only what follows a residual
/// carrier: the piecewise AFC pass runs only after the one-tone removal left no line, the
/// display only adds a removed carrier back), but for the Fast burst run, whose gap now has
/// the AFC measure burst 2 again (see `MAIN_GOLDEN`). Bit-identical holds for records without
/// a drop: after a gap or a fade the loop was clearly unlocked through
/// (`SymbolSync::gap_ended`) the AFC measures the signal again, and a line far from the
/// tracked carrier, or none after a long gap, starts a new acquisition (on the review's
/// sweeps of continuously faded records 3 of 864 Rayleigh runs at 2400 Bd, 7 of 384 at
/// 1200 / 600 Bd and 1 of 240 QSB runs without a residual carrier changed, none for the
/// worse; `slow_p12t3_fading.rs` holds such runs to main's).
#[test]
fn records_without_a_residual_carrier_match_main() {
    let gs = goldens();
    assert_eq!(gs.len(), MAIN_GOLDEN.len(), "golden table");
    let mut fails = Vec::new();
    for (g, &(want, want_s)) in gs.iter().zip(MAIN_GOLDEN) {
        let (h, s) = golden_run(g);
        println!("0x{h:016x} (main 0x{want:016x}) {s}");
        // The bit fingerprint was taken on Apple silicon; other targets round the libm
        // functions differently in the last bits, so there the summary (final carrier,
        // MER, AFC, lock, removal) must match instead.
        let same = if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            h == want
        } else {
            summaries_agree(&s, want_s)
        };
        if !same {
            fails.push(format!("differs from main: {s}\n          main: {want_s}"));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// The off-Apple-silicon comparison accepts last-bit libm differences (rows seen on the
/// Linux and Windows CI runners) and rejects a real change.
#[test]
fn golden_summaries_compare_with_a_tolerance() {
    let main = "8-PSK bursts Fast eq false: final 1859.9862, MER 3.745, AFC Some(60.00098433426908), locked false, removed None";
    let linux = "8-PSK bursts Fast eq false: final 1859.9862, MER 3.754, AFC Some(60.00098430900823), locked false, removed None";
    assert!(summaries_agree(linux, main));
    let moved = "8-PSK bursts Fast eq false: final 1859.9862, MER 3.745, AFC Some(60.0110), locked false, removed None";
    assert!(!summaries_agree(moved, main));
    let locked = "8-PSK bursts Fast eq false: final 1859.9862, MER 3.745, AFC Some(60.00098433426908), locked true, removed None";
    assert!(!summaries_agree(locked, main));
}
