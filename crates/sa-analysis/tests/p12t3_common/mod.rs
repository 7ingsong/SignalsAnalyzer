//! Shared cases of the P-12 follow-ups on bursts after a gap or a noise lead-in, deep fades
//! and a CW next to a drifting residual carrier (`p12t2_tester.rs` runs reduced sets,
//! `slow_p12t3_gap_cw.rs` the seeds and both drift signs). Records: `p12t_common::Rec`
//! (complex I/Q, 8 kHz, RRC 0.35, 8-PSK at 2400 Bd, Es/N0 14 dB, carrier 1800 Hz); limits:
//! P-12's 3 Hz (Slow / Medium) and 6 Hz (Fast / Hard).

#![allow(dead_code)]

use crate::ht_common::{Mod, limit};
use crate::p12t_common::{FC, Rec, dev, nearest, run};
use crate::p12t2_common::line;
use sa_analysis::phaseplane::PllSpeed;

/// Bursts after a noise lead-in: noise 0…1.5 s, burst 1.5…5 s, noise 5…7 s, burst 7…11 s,
/// `resid` of the power in a residual carrier, a steady `off` Hz off the entered carrier.
/// Fails when either burst is more than the speed's limit off 1.5 s after its start
/// (3…5 s, 8.5…11 s). Returns the failures and one line per run.
pub fn lead_in_cases(
    seed: u64,
    resid: f64,
    offs: &[f64],
    plls: &[PllSpeed],
    eqs: &[bool],
) -> (Vec<String>, Vec<String>) {
    let (mut fails, mut lines) = (Vec::new(), Vec::new());
    for &off in offs {
        let mut rec = Rec::new(Mod::Psk8, 14.0, 11.0, seed);
        rec.resid = resid;
        let s = rec.build(
            |t| ((1.5..5.0).contains(&t) || t >= 7.0).then_some(0.0),
            move |_| off,
        );
        for &pll in plls {
            for &eq in eqs {
                let r = run(&s, Mod::Psk8, pll, eq);
                let d1 = dev(&r, 0, 3.0, 5.0, move |_| off);
                let d2 = dev(&r, 0, 8.5, 11.0, move |_| off);
                let tag = format!(
                    "lead-in {resid} {off:+} Hz {} eq {eq} seed {seed}",
                    pll.name()
                );
                let l = format!(
                    "{}, burst 1 {d1:.2}, burst 2 {d2:.2}",
                    line(&tag, &r, d1.max(d2))
                );
                if d1 > limit(pll) || d2 > limit(pll) {
                    fails.push(l.clone());
                }
                lines.push(l);
            }
        }
    }
    (fails, lines)
}

/// Bursts around a gap of noise: burst 0…4 s, noise 4…4+`gap` s, burst to 8+`gap` s, `resid`
/// of the power in a residual carrier, 10 Hz off drifting `rate` Hz/s. Fails when burst 2
/// (from 1.2 s after its start) is more than the speed's limit off; burst 1 (1.5…4 s, the
/// first acquisition of the drifting carrier, not the gap's) is printed only (with 10 % at
/// −3 Hz/s, Hard without the equalizer, seed 111: 11.8 Hz, the same on main).
pub fn gap_cases(
    seed: u64,
    resid: f64,
    gap: f64,
    rates: &[f64],
    plls: &[PllSpeed],
    eqs: &[bool],
) -> (Vec<String>, Vec<String>) {
    let (mut fails, mut lines) = (Vec::new(), Vec::new());
    let end = 8.0 + gap;
    for &rate in rates {
        let df = move |t: f64| 10.0 + rate * t;
        let mut rec = Rec::new(Mod::Psk8, 14.0, end, seed);
        rec.resid = resid;
        let s = rec.build(move |t| (!(4.0..4.0 + gap).contains(&t)).then_some(0.0), df);
        for &pll in plls {
            for &eq in eqs {
                let r = run(&s, Mod::Psk8, pll, eq);
                let d1 = dev(&r, 0, 1.5, 4.0, df);
                let d2 = dev(&r, 0, 4.0 + gap + 1.2, end, df);
                let tag = format!(
                    "gap {gap} s {resid} {rate:+} Hz/s {} eq {eq} seed {seed}",
                    pll.name()
                );
                let l = format!(
                    "{}, burst 1 {d1:.2}, burst 2 {d2:.2}",
                    line(&tag, &r, d1.max(d2))
                );
                if d2 > limit(pll) {
                    fails.push(l.clone());
                }
                lines.push(l);
            }
        }
    }
    (fails, lines)
}

/// A continuous 8-PSK with 10 % of its power in a residual carrier drifting `rate` Hz/s from
/// 10 Hz off, 10 s, with a fade of 0.3 s at −12 dB at 3 s and a deep one of 0.5 s at −20 dB at
/// 6 s. Fails when the tracked carrier is more than `max_hz` (None: the speed's limit) off
/// over 1.5…3 s or from 1 s after each fade, or nothing was removed.
pub fn deep_fade_cases(
    seed: u64,
    rates: &[f64],
    plls: &[PllSpeed],
    eqs: &[bool],
    max_hz: Option<f64>,
) -> (Vec<String>, Vec<String>) {
    let (mut fails, mut lines) = (Vec::new(), Vec::new());
    let fades = [(3.0, 0.3, -12.0), (6.0, 0.5, -20.0)];
    for &rate in rates {
        let df = move |t: f64| 10.0 + rate * t;
        let mut rec = Rec::new(Mod::Psk8, 14.0, 10.0, seed);
        rec.resid = 0.1;
        let s = rec.build(
            move |t| {
                Some(
                    fades
                        .iter()
                        .find(|f| (f.0..f.0 + f.1).contains(&t))
                        .map_or(0.0, |f| f.2),
                )
            },
            df,
        );
        for &pll in plls {
            for &eq in eqs {
                let r = run(&s, Mod::Psk8, pll, eq);
                let d = [(1.5, 3.0), (4.3, 6.0), (7.5, 10.0)]
                    .iter()
                    .map(|&(a, b)| dev(&r, 0, a, b, df))
                    .fold(0.0, f64::max);
                let tag = format!("deep fade {rate:+} Hz/s {} eq {eq} seed {seed}", pll.name());
                let l = line(&tag, &r, d);
                if d > max_hz.unwrap_or(limit(pll)) || r.stats.residual_carrier_share.is_none() {
                    fails.push(l.clone());
                }
                lines.push(l);
            }
        }
    }
    (fails, lines)
}

/// The CW's offset from the entered carrier in [`cw_run`], Hz.
pub const CW_OFF: f64 = 60.0;

/// An 8-PSK (14 dB, `seed`) with 10 % of its power in a residual carrier, 10 Hz off drifting
/// `rate` Hz/s, next to a steady CW [`CW_OFF`] Hz off `db` over the noise in the symbol band,
/// 10 s. Returns the deviation over 1.5…10 s, the tracked carrier's closest approach to the
/// CW over that span (0 when the last AFC line is within [`CW_KEEP_OFF`] of the CW), the
/// removed share and the run's line.
pub fn cw_run(
    seed: u64,
    db: f64,
    rate: f64,
    pll: PllSpeed,
    eq: bool,
) -> (f64, f64, Option<f64>, String) {
    let df = move |t: f64| 10.0 + rate * t;
    let mut rec = Rec::new(Mod::Psk8, 14.0, 10.0, seed);
    rec.resid = 0.1;
    rec.tone = Some((0.0, CW_OFF, db));
    let s = rec.build(|_| Some(0.0), df);
    let r = run(&s, Mod::Psk8, pll, eq);
    let d = dev(&r, 0, 1.5, 10.0, df);
    let afc_at_cw = r
        .stats
        .afc_offset_hz
        .is_some_and(|f| (f - CW_OFF).abs() < CW_KEEP_OFF);
    let near = if afc_at_cw {
        0.0
    } else {
        nearest(&r, 1.5, 10.0, FC + CW_OFF)
    };
    let tag = format!(
        "10 % {rate:+} Hz/s + CW {CW_OFF} Hz {db} dB {} eq {eq} seed {seed}",
        pll.name()
    );
    let l = format!("{}, nearest the CW {near:.1}", line(&tag, &r, d));
    (d, near, r.stats.residual_carrier_share, l)
}

/// The tracked carrier comes no closer than this to the CW of [`cw_run`] (Hz): the CW is
/// never taken as the carrier.
pub const CW_KEEP_OFF: f64 = 10.0;

/// CW runs that must never take the CW (the tracked carrier and the AFC's line not within
/// [`CW_KEEP_OFF`] of it);
/// when `follow`, also within the speed's limit with the removal reported (share within
/// 0.04 of 0.10).
pub fn cw_cases(
    seed: u64,
    cases: &[(f64, f64, PllSpeed)],
    eqs: &[bool],
    follow: bool,
) -> (Vec<String>, Vec<String>) {
    let (mut fails, mut lines) = (Vec::new(), Vec::new());
    for &(db, rate, pll) in cases {
        for &eq in eqs {
            let (d, near, share, l) = cw_run(seed, db, rate, pll, eq);
            let followed = d <= limit(pll) && share.is_some_and(|x| (x - 0.1).abs() <= 0.04);
            if near < CW_KEEP_OFF || (follow && !followed) {
                fails.push(l.clone());
            }
            lines.push(l);
        }
    }
    (fails, lines)
}
