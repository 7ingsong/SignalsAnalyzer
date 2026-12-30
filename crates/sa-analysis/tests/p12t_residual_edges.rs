//! Tester, P-12 follow-up (residual carrier of an M-PSK): the edge cases the developer's
//! `p12t_pll_followups.rs` / `slow_p12t_residual_carrier.rs` and the `--lib residual` unit
//! test do not reach.
//!
//! - Offset QPSK and π/4-DQPSK with a residual carrier: no crash, the carrier tracked within
//!   the speed's limit, nothing worse than the same record without the carrier.
//! - A real-valued (not I/Q) record with a residual carrier: removed and followed as the I/Q
//!   one; a plain real record: nothing removed.
//! - Very short records (fewer than the 512 symbols of the running mean): no crash, nothing
//!   removed; just over 512 symbols: no crash.
//! - A residual carrier on a drifting carrier (1 Hz/s, Hard 5 Hz/s): removed and followed.
//! - NonStop (two passes) with and without AutoReset: removed on both passes, both passes
//!   followed.
//! - Run segment (a time selection): a segment with the carrier reports it, a segment after
//!   the carrier vanished reports nothing.
//! - QAM-16 with a residual carrier: never removed (QAM is excluded).
//! - An unmodulated carrier preamble longer than the running mean (> 512 symbols): the
//!   carrier-dominated state it sets is released after it, so the residual carrier of the
//!   data is removed; a carrier-dominated PSK (60 % in the carrier) is still never cleaned.
//! - 8-PSK with a residual carrier drifting 5 Hz/s: the AFC's piecewise tone removal.
//! - With the equalizer the display keeps the residual carrier at its share.
//!
//! Records: `p12t_common::Rec` (8 kHz, RRC 0.35, 2400 Bd, carrier 1800 Hz, complex I/Q unless
//! converted). Limits: P-12's 3 Hz (Slow / Medium) and 6 Hz (Fast / Hard) after the
//! acquisition.

mod ht_common;
mod p12t_common;

use ht_common::{Mod, demod, limit, params};
use p12t_common::{BR, FC, Rec, SR, dev, dominated_removals, drift_sweep, run};
use sa_analysis::phaseplane::{DemodResult, OffsetMode, PllSpeed};
use sa_core::{Samples, Selection, Signal};

/// The real part of an I/Q record (×√2: the same power; the carrier at +1800 Hz is well
/// inside 0…4 kHz, so nothing folds). The complex mixing of the real record keeps half of the
/// signal's power and all of the noise's in the band, so its Es/N0 is 3 dB under the I/Q
/// record's: build it 3 dB higher.
fn to_real(s: &Signal) -> Signal {
    let Samples::Complex(x) = &s.samples else {
        unreachable!()
    };
    let r: Vec<f32> = x.iter().map(|v| v.re * std::f32::consts::SQRT_2).collect();
    Signal::new(Samples::Real(r.into()), SR, "p12t real")
}

/// The share of the stored (displayed) symbols' power in their mean over the symbols
/// `from..to`: the display stays raw, so a residual carrier shows as an offset of the cloud.
fn shown_share(r: &DemodResult, from: usize, to: usize) -> f64 {
    let s = &r.symbols[from.min(r.symbols.len())..to.min(r.symbols.len())];
    let n = s.len().max(1) as f64;
    let (mut re, mut im, mut p) = (0.0, 0.0, 0.0);
    for v in s {
        re += f64::from(v.z.re);
        im += f64::from(v.z.im);
        p += f64::from(v.z.norm_sqr());
    }
    (re * re + im * im) / (n * n) / (p / n).max(1e-30)
}

fn line(tag: &str, r: &DemodResult, d: f64) -> String {
    format!(
        "{tag}: dev {d:.2}, removed {:?}, MER {:.2}, locked {}, AFC {:?}, symbols {}",
        r.stats.residual_carrier_share,
        r.stats.mer_db,
        r.stats.carrier_locked,
        r.stats.afc_offset_hz,
        r.stats.symbols
    )
}

/// Offset QPSK (Q half a symbol late; no equalizer with OQPSK) and π/4-DQPSK (with and
/// without the equalizer) at Es/N0 14 dB, 25 Hz off the entered carrier, with 0 and 10 % of
/// the signal's power in a residual carrier, Medium / Fast / Hard, 6 s: no panic; with the
/// carrier the tracked carrier stays within the speed's limit after 1.5 s, the carrier is
/// locked, and the MER is not more than 1.5 dB under that of the same record without the
/// carrier (the MER is that of the symbols without it when it is removed, the raw one
/// otherwise). Measured on this branch: within 0.4…1.0 Hz (Hard OQPSK 2.6, as without the
/// carrier), MER 0.5…0.6 dB under the plain record's, locked; main (c49643a) on the same
/// records: OQPSK MER 7.9…8.3 dB, not locked; π/4-DQPSK 4…42 Hz off, not locked.
#[test]
fn offset_qpsk_and_pi4_dqpsk_with_a_residual_carrier() {
    let df = |_: f64| 25.0;
    let mut fails = Vec::new();
    for (m, oqpsk, eqs) in [
        (Mod::Qpsk, true, &[false][..]),
        (Mod::Pi4, false, &[false, true][..]),
    ] {
        let name = if oqpsk { "OQPSK" } else { m.name() };
        let mk = |resid: f64| {
            let mut rec = Rec::new(m, 14.0, 6.0, 41);
            rec.oqpsk = oqpsk;
            rec.resid = resid;
            rec.build(|_| Some(0.0), df)
        };
        let (plain, with) = (mk(0.0), mk(0.1));
        for pll in [PllSpeed::Medium, PllSpeed::Fast, PllSpeed::Hard] {
            for &eq in eqs {
                let go = |s: &Signal| {
                    let mut p = params(m, pll, FC, BR);
                    p.eq.enabled = eq;
                    if oqpsk {
                        p.offset = OffsetMode::On;
                    }
                    demod(s, &p)
                };
                let (r0, r) = (go(&plain), go(&with));
                let (d0, d) = (dev(&r0, 0, 1.5, 6.0, df), dev(&r, 0, 1.5, 6.0, df));
                let tag = format!("{name} eq {eq} {}", pll.name());
                println!("{}", line(&format!("{tag} plain"), &r0, d0));
                println!("{}", line(&format!("{tag} 10 %"), &r, d));
                if d > limit(pll)
                    || !r.stats.carrier_locked
                    || r.stats.mer_db < r0.stats.mer_db - 1.5
                {
                    fails.push(line(&tag, &r, d));
                }
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// A real-valued record (the real part of an I/Q one, built at Es/N0 17 dB: 14 dB after the
/// complex mixing): 8-PSK with 10 % in
/// the carrier, 25 Hz off, Medium / Hard, with and without the equalizer: the carrier is
/// removed (its share within 0.04 of 0.10) and the tracked carrier is within the limit after
/// 1.5 s; the same real record without the carrier: nothing removed.
#[test]
fn a_real_valued_record_with_a_residual_carrier() {
    let df = |_: f64| 25.0;
    let mk = |resid: f64| {
        let mut rec = Rec::new(Mod::Psk8, 17.0, 6.0, 43);
        rec.resid = resid;
        to_real(&rec.build(|_| Some(0.0), df))
    };
    let (plain, with) = (mk(0.0), mk(0.1));
    let mut fails = Vec::new();
    for pll in [PllSpeed::Medium, PllSpeed::Hard] {
        for eq in [false, true] {
            let tag = format!("real 8-PSK eq {eq} {}", pll.name());
            let r = run(&with, Mod::Psk8, pll, eq);
            let d = dev(&r, 0, 1.5, 6.0, df);
            println!("{}", line(&format!("{tag} 10 %"), &r, d));
            let share = r.stats.residual_carrier_share;
            if d > limit(pll) || !share.is_some_and(|s| (s - 0.1).abs() <= 0.04) {
                fails.push(line(&format!("{tag} 10 %"), &r, d));
            }
            let r0 = run(&plain, Mod::Psk8, pll, eq);
            let d0 = dev(&r0, 0, 1.5, 6.0, df);
            println!("{}", line(&format!("{tag} plain"), &r0, d0));
            if r0.stats.residual_carrier_share.is_some() || d0 > limit(pll) {
                fails.push(line(&format!("{tag} plain"), &r0, d0));
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// Very short records: 8-PSK at Es/N0 14 dB with 10 % in the carrier, on the carrier, of
/// 0 (an empty selection: the whole 1 s record, the project's convention), 1 (an error:
/// fewer than 16 symbols), 50, 300 and 500 symbols (under the
/// 512 of the running mean: nothing can be removed) and 700 / 1100 symbols (just over it),
/// every speed, with and without the equalizer: no panic; under 512 symbols no removal is
/// reported.
#[test]
fn very_short_records_with_a_residual_carrier() {
    let mut rec = Rec::new(Mod::Psk8, 14.0, 1.0, 45);
    rec.resid = 0.1;
    let s = rec.build(|_| Some(0.0), |_| 0.0);
    let sps = SR / BR;
    let mut fails = Vec::new();
    for n_sym in [0usize, 1, 50, 300, 500, 700, 1100] {
        let n = (n_sym as f64 * sps).round() as usize;
        for pll in PllSpeed::ALL {
            for eq in [false, true] {
                let mut p = params(Mod::Psk8, pll, FC, BR);
                p.eq.enabled = eq;
                let sel = Selection::default().with_time(0, n);
                let r = sa_analysis::phaseplane::demodulate(&s, &sel, &p, &sa_dsp::no_progress);
                let tag = format!("{n_sym} symbols eq {eq} {}", pll.name());
                match r {
                    Ok(r) => {
                        println!(
                            "{tag}: {} symbols, removed {:?}",
                            r.stats.symbols, r.stats.residual_carrier_share
                        );
                        if r.stats.symbols < 512 && r.stats.residual_carrier_share.is_some() {
                            fails.push(format!(
                                "{tag}: removed {:?} with {} symbols",
                                r.stats.residual_carrier_share, r.stats.symbols
                            ));
                        }
                    }
                    Err(e) => println!("{tag}: error {e}"),
                }
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// The drifting records: `(modulation, Es/N0, Hz/s, speeds)`; the failures.
fn drift_runs(cases: &[(Mod, f64, f64, &[PllSpeed])]) -> Vec<String> {
    let mut fails = Vec::new();
    for &(m, esn0, rate, speeds) in cases {
        {
            let df = move |t: f64| 10.0 + rate * t;
            let mut rec = Rec::new(m, esn0, 10.0, 47);
            rec.resid = 0.1;
            let s = rec.build(|_| Some(0.0), df);
            for &pll in speeds {
                for eq in [false, true] {
                    let r = run(&s, m, pll, eq);
                    let d = dev(&r, 0, 1.5, 10.0, df);
                    let tag = format!("{} {rate} Hz/s eq {eq} {}", m.name(), pll.name());
                    println!("{}", line(&tag, &r, d));
                    if d > limit(pll) || r.stats.residual_carrier_share.is_none() {
                        fails.push(line(&tag, &r, d));
                    }
                }
            }
        }
    }
    fails
}

/// A residual carrier on a drifting carrier: 8-PSK at Es/N0 14 dB (1 and 3 Hz/s) and QPSK at
/// 12 dB (1 and 5 Hz/s) with 10 % in the carrier (it drifts with the signal), 10 Hz off at
/// the start, 10 s, Medium / Hard (the fastest drift Hard only), with and without the
/// equalizer: the carrier is removed and the tracked carrier is within the speed's limit
/// after 1.5 s. Measured: at most 1.7 Hz; main (c49643a) 8-PSK 3 Hz/s 38…44 Hz off (no AFC
/// line), not locked.
#[test]
fn a_residual_carrier_on_a_drifting_carrier() {
    let both = &[PllSpeed::Medium, PllSpeed::Hard][..];
    let hard = &[PllSpeed::Hard][..];
    let fails = drift_runs(&[
        (Mod::Psk8, 14.0, 1.0, both),
        (Mod::Psk8, 14.0, 3.0, hard),
        (Mod::Qpsk, 12.0, 1.0, both),
        (Mod::Qpsk, 12.0, 5.0, hard),
    ]);
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// 8-PSK at Es/N0 14 dB with 10 % in a residual carrier, 10 Hz off and drifting +5 Hz/s
/// (seeds 47 / 49 / 50) and −5 Hz/s (seeds 48 / 49, which main follows only because the
/// carrier crosses the entered one at 2 s), Hard, with and without the equalizer: within
/// Hard's limit after 1.5 s and the carrier removed. +5 Hz/s used to get no AFC line (the
/// tone removed from the AFC's block as one tone over its 2048 symbols, 4.3 Hz of drift, was
/// left nearly as strong over the X^8 block), so the loop never pulled in and ended ≈ 60 Hz
/// off; the AFC now tries again with the tone followed piecewise (256-symbol chunks), the
/// removal may turn on after 128 symbols, the re-check takes such a line after a loss, and
/// a blind equalizer's convergence keeps the capped gain. The full sweep (5…15 %, −5…+6 Hz/s,
/// seeds 47…51) is in `slow_p12t_residual_followups.rs`.
#[test]
fn a_residual_carrier_on_a_fast_drift_on_8psk() {
    let mut runs = Vec::new();
    for (rate, seeds) in [(5.0, &[47, 49, 50][..]), (-5.0, &[48, 49][..])] {
        for &seed in seeds {
            for eq in [false, true] {
                runs.push((0.1, rate, seed, eq));
            }
        }
    }
    let (mut fails, lines) = drift_sweep(&runs);
    for l in &lines {
        println!("{l}");
    }
    fails.extend(
        lines
            .iter()
            .filter(|l| l.ends_with("removed None"))
            .map(|l| format!("not removed: {l}")),
    );
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// NonStop (two passes) with and without AutoReset: 8-PSK at Es/N0 14 dB with 10 % in the
/// carrier, 25 Hz off, 6 s, Medium / Hard, with and without the equalizer: two passes, each
/// within the speed's limit after its first 1.5 s (with AutoReset the loops, the AFC and
/// the running mean start over on pass 2; without it they go on), the carrier is reported
/// removed at the end, and without the equalizer both passes' displayed symbols still carry
/// the carrier (raw display: their mean holds 5…20 % of their power; with the equalizer
/// printed only: Hard's loop slips by multiples of 2π/8 at ≈ 3.8 s, the carrier turns with
/// the display by ≈ 100°, so the mean over the pass drops to ≈ 0.03 although each stretch
/// between the slips holds ≈ 0.1 — see `the_equalizer_display_keeps_the_residual_carrier`).
#[test]
fn non_stop_two_passes_with_a_residual_carrier() {
    let df = |_: f64| 25.0;
    let mut rec = Rec::new(Mod::Psk8, 14.0, 6.0, 49);
    rec.resid = 0.1;
    let s = rec.build(|_| Some(0.0), df);
    let mut fails = Vec::new();
    for pll in [PllSpeed::Medium, PllSpeed::Hard] {
        for eq in [false, true] {
            for auto_reset in [true, false] {
                let mut p = params(Mod::Psk8, pll, FC, BR);
                p.eq.enabled = eq;
                p.passes = 2;
                p.non_stop = auto_reset;
                let r = demod(&s, &p);
                assert_eq!(r.pass_starts.len(), 2, "{:?}", r.pass_starts);
                let tag = format!("eq {eq} {} AutoReset {auto_reset}", pll.name());
                let mut bad = r.stats.residual_carrier_share.is_none();
                let mut msg = format!("{tag}: removed {:?}", r.stats.residual_carrier_share);
                for (i, &base) in r.pass_starts.iter().enumerate() {
                    let d = dev(&r, base, 1.5, 6.0, df);
                    let from = base + (1.5 * BR) as usize;
                    let sh = shown_share(&r, from, base + (6.0 * BR) as usize);
                    msg.push_str(&format!(", pass {} dev {d:.2} shown {sh:.3}", i + 1));
                    bad |= d > limit(pll) || (!eq && !(0.05..0.2).contains(&sh));
                }
                println!("{msg}");
                if bad {
                    fails.push(msg);
                }
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// Run segment (a time selection, P-43): 8-PSK at Es/N0 14 dB with 10 % in the carrier for
/// the first 5 s of a 10 s record (then the plain PSK), on the carrier. The segment 0.5…4.5 s
/// reports the carrier removed (share within 0.04 of 0.10); the segment 5.5…10 s (no carrier)
/// reports nothing; both segments are followed within the limit after their first 1.5 s.
/// Medium / Hard, with and without the equalizer.
#[test]
fn run_segment_with_and_without_the_residual_carrier() {
    let mut rec = Rec::new(Mod::Psk8, 14.0, 10.0, 51);
    rec.resid = 0.1;
    rec.resid_until = 5.0;
    let s = rec.build(|_| Some(0.0), |_| 0.0);
    let at = |t: f64| (t * SR) as usize;
    let mut fails = Vec::new();
    for pll in [PllSpeed::Medium, PllSpeed::Hard] {
        for eq in [false, true] {
            for (a, b, want) in [(0.5, 4.5, true), (5.5, 10.0, false)] {
                let mut p = params(Mod::Psk8, pll, FC, BR);
                p.eq.enabled = eq;
                let sel = Selection::default().with_time(at(a), at(b));
                let r = sa_analysis::phaseplane::demodulate(&s, &sel, &p, &sa_dsp::no_progress)
                    .expect("demod");
                assert_eq!(r.range, (at(a), at(b)));
                let d = dev(&r, 0, 1.5, b - a, |_| 0.0);
                let tag = format!("segment {a}…{b} s eq {eq} {}", pll.name());
                println!("{}", line(&tag, &r, d));
                let share = r.stats.residual_carrier_share;
                let ok_share = if want {
                    share.is_some_and(|s| (s - 0.1).abs() <= 0.04)
                } else {
                    share.is_none()
                };
                if d > limit(pll) || !ok_share {
                    fails.push(line(&tag, &r, d));
                }
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// QAM is never cleaned: QAM-16 at Es/N0 20 dB with 10 % of its power in a residual carrier,
/// on the carrier, Medium, with and without the equalizer: no removal is reported (no panic).
#[test]
fn qam_with_a_residual_carrier_is_never_cleaned() {
    let mut rec = Rec::new(Mod::Qam16, 20.0, 4.0, 53);
    rec.resid = 0.1;
    let s = rec.build(|_| Some(0.0), |_| 0.0);
    for eq in [false, true] {
        let r = run(&s, Mod::Qam16, PllSpeed::Medium, eq);
        println!("{}", line(&format!("QAM-16 eq {eq}"), &r, 0.0));
        assert!(
            r.stats.residual_carrier_share.is_none(),
            "QAM-16 eq {eq}: removed {:?}",
            r.stats.residual_carrier_share
        );
    }
}

/// Reviewer's note on 4859da2: an unmodulated carrier preamble longer than the running
/// mean's 512 symbols (here 0.5 s = 1200 symbols of symbol 0) puts the whole signal into the
/// mean (share ≈ 1 > 40 %), which sets the carrier-dominated state; it used to stay latched
/// until the loops were reset, so the 10 % residual carrier of the 8-PSK data after it was
/// never removed. Now released once the share stays under 0.15 for 1024 symbols: the carrier
/// is removed after the preamble (share within 0.04 of 0.10) and the tracked carrier is within
/// the speed's limit over 2…8 s, Medium / Hard, with and without the equalizer.
#[test]
fn a_carrier_preamble_does_not_block_the_removal_after_it() {
    let n = (8.0 * BR) as usize + 10;
    let pre = (0.5 * BR) as usize;
    let mut rng = sa_gen::Rng::new(55);
    let syms: Vec<u32> = (0..n)
        .map(|k| {
            if k < pre {
                0
            } else {
                (rng.next_u64() % 8) as u32
            }
        })
        .collect();
    let mut rec = Rec::new(Mod::Psk8, 14.0, 8.0, 55);
    rec.resid = 0.1;
    rec.syms = Some(syms);
    let df = |_: f64| 25.0;
    let s = rec.build(|_| Some(0.0), df);
    let mut fails = Vec::new();
    for pll in [PllSpeed::Medium, PllSpeed::Hard] {
        for eq in [false, true] {
            let r = run(&s, Mod::Psk8, pll, eq);
            let d = dev(&r, 0, 2.0, 8.0, df);
            let tag = format!("preamble + 10 % eq {eq} {}", pll.name());
            println!("{}", line(&tag, &r, d));
            let share = r.stats.residual_carrier_share;
            if d > limit(pll) || !share.is_some_and(|s| (s - 0.1).abs() <= 0.04) {
                fails.push(line(&tag, &r, d));
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// The release of the carrier-dominated state after a preamble does not clean a
/// carrier-dominated PSK (reduced set; the sweep is in `slow_p12t_residual_followups.rs`):
/// QPSK at Es/N0 10 dB with 60 % of its power in the carrier, on the carrier and 25 Hz off,
/// every speed, with and without the equalizer; QPSK 50 % at 10 dB on the carrier and 60 % at
/// 6 dB (seeds 57 / 58), Hard without the equalizer; QPSK 60 % at 10 dB 25 Hz off with a
/// 1 s gap at 3 s, Slow without the equalizer (8 s each): no removal is reported. The last
/// three were cleaned when the release did not require the state to look like a preamble
/// (their share dips under 0.15 while the loop wanders or in the gap).
#[test]
fn a_carrier_dominated_psk_stays_uncleaned() {
    let mut runs = Vec::new();
    for off in [0.0, 25.0] {
        for pll in PllSpeed::ALL {
            for eq in [false, true] {
                runs.push((Mod::Qpsk, 0.6, 10.0, 57, off, pll, eq));
            }
        }
    }
    runs.push((Mod::Qpsk, 0.5, 10.0, 57, 0.0, PllSpeed::Hard, false));
    runs.push((Mod::Qpsk, 0.6, 6.0, 58, 0.0, PllSpeed::Hard, false));
    let mut fails = dominated_removals(&runs, None);
    fails.extend(dominated_removals(
        &[(Mod::Qpsk, 0.6, 10.0, 57, 25.0, PllSpeed::Slow, false)],
        Some((3.0, 1.0)),
    ));
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// With the equalizer the displayed symbols keep the residual carrier at its share of the
/// received power: 8-PSK at Es/N0 14 dB with 10 % in the carrier, 25 Hz off, 6 s, Medium /
/// Hard: every block of 600 stored symbols
/// from 0.75 s on holds 6…20 % of its power in its mean. The display used to be the taps
/// applied to the raw strobes: taps that adapted before the removal turned on had notched
/// the carrier and relearnt it only over thousands of symbols (Hard: 0.041 / 0.050 over
/// 0.75…1 s, 0.07…0.08 until ≈ 1.5 s); now the removed carrier is added back to the output
/// by the gain the equalizer gives the data (Hard 0.086 / 0.100 there). Seeds 50 / 51 are
/// chosen because Hard's loop does not slip on them after the acquisition: on seed 49 it
/// slips by multiples of 2π/8 at ≈ 3.8 s and the displayed carrier turns with the
/// constellation, so the blocks across the slip hold 0.03…0.05 (the display follows the
/// loop's phase, as in SA; a slip correction from the residual carrier is not done).
#[test]
fn the_equalizer_display_keeps_the_residual_carrier() {
    let df = |_: f64| 25.0;
    let mut fails = Vec::new();
    for seed in [50, 51] {
        let mut rec = Rec::new(Mod::Psk8, 14.0, 6.0, seed);
        rec.resid = 0.1;
        let s = rec.build(|_| Some(0.0), df);
        for pll in [PllSpeed::Medium, PllSpeed::Hard] {
            let r = run(&s, Mod::Psk8, pll, true);
            let tag = format!("seed {seed} {}", pll.name());
            println!("{}", line(&tag, &r, dev(&r, 0, 1.5, 6.0, df)));
            let from = (0.75 * BR) as usize;
            let mut a = from;
            while a + 600 <= r.symbols.len() {
                let sh = shown_share(&r, a, a + 600);
                if !(0.06..0.2).contains(&sh) {
                    fails.push(format!("{tag}: symbols {a}…{}: shown {sh:.3}", a + 600));
                }
                a += 600;
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}
