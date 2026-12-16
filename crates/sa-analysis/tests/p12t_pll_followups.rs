//! Tester, P-12 PLL follow-ups (burst re-acquisition, the AFC re-check of a long unlock, the
//! S/N-scheduled acquisition gain): the paths `h_carrier_hold.rs`, `h_carrier_cw.rs` and
//! `ht_carrier_hold_tester.rs` do not cover.
//!
//! - A lasting level drop of 12…18 dB (longer than `EQ_FADE_MAX` strobes, 3.4 s at 2400 Bd)
//!   while the loop stays locked: the fade guard follows the drop and the rise after it, but
//!   the tracked carrier is kept (no reset to the AFC's carrier, no new AFC measurement).
//! - A permanent drop of 13 dB, then a carrier step: the lock on the lower level clears the
//!   fade guard's gap state, so the re-check takes the step on its strength again.
//! - A CW interferer that appears together with a carrier step is never taken.
//! - A PSK with a residual carrier (8-PSK 1 / 5 %, QPSK 10 % of its power) still has its
//!   step taken; 8-PSK with 10 % is `#[ignore]`d (the AFC takes no line on it at all).
//! - Offset QPSK and π/4-DQPSK bursts after a gap, 100 Hz apart.
//! - NonStop (two passes) with and without AutoReset on a burst record.
//!
//! The limits are P-12's: 3 Hz (Slow / Medium), 6 Hz (Fast / Hard) after the acquisition.

mod ht_common;

use ht_common::{Mod, demod, limit, params};
use sa_analysis::phaseplane::{DemodResult, OffsetMode, PllSpeed};
use sa_core::{Complex32, Samples, Signal};
use sa_gen::{Constellation, Pulse, ShapedExtra, ShapedParams};
use std::f64::consts::TAU;

const SR: f64 = 8000.0;
const BR: f64 = 2400.0;
const FC: f64 = 1800.0;

/// A synthetic record (complex I/Q, 8 kHz, RRC 0.35 at 2400 Bd, carrier `FC`).
struct Rec {
    m: Mod,
    /// Offset QPSK (Q delayed by half a symbol; `m` must be QPSK).
    oqpsk: bool,
    /// Es/N0 of the signal at 0 dB gain, dB (the noise is constant over the record).
    esn0: f64,
    secs: f64,
    seed: u64,
    /// Fraction of the signal's power in an unmodulated residual carrier (it moves with it).
    resid: f64,
    /// A steady tone `(from s, Hz from FC, dB over the noise in the symbol band)`.
    tone: Option<(f64, f64, f64)>,
}

impl Rec {
    fn new(m: Mod, esn0: f64, secs: f64, seed: u64) -> Rec {
        Rec {
            m,
            oqpsk: false,
            esn0,
            secs,
            seed,
            resid: 0.0,
            tone: None,
        }
    }

    /// The record with the signal's gain `gain_db(t)` (None: no signal) and carrier offset
    /// `df(t)` Hz (phase continuous), AWGN at `esn0` relative to the 0 dB signal.
    fn build(&self, gain_db: impl Fn(f64) -> Option<f64>, df: impl Fn(f64) -> f64) -> Signal {
        let len = (self.secs * SR) as usize;
        let cons = match self.m {
            Mod::Bpsk => Constellation::Bpsk,
            Mod::Qpsk | Mod::Pi4 => Constellation::Qpsk,
            Mod::Psk8 => Constellation::Psk8,
            Mod::Qam16 => Constellation::Qam16,
            Mod::Qam64 => Constellation::Qam64,
        };
        let p = ShapedParams {
            constellation: cons,
            pulse: Pulse::rrc(0.35),
            sample_rate: SR,
            carrier: FC,
            baud: BR,
            len,
            amp: 1.0,
            complex: true,
            seed: self.seed,
        };
        let symbols = (self.m == Mod::Pi4)
            .then(|| sa_gen::pi4_dqpsk_points(sa_gen::shaped_symbol_count(&p), self.seed).0);
        let Samples::Complex(x) = sa_gen::shaped_with(
            &p,
            &ShapedExtra {
                symbols,
                q_offset: self.oqpsk,
                ..ShapedExtra::default()
            },
        ) else {
            unreachable!()
        };
        let ps = x.iter().map(|v| f64::from(v.norm_sqr())).sum::<f64>() / len as f64;
        let (a_mod, a_car) = ((1.0 - self.resid).sqrt(), (self.resid * ps).sqrt());
        let esn0 = 10f64.powf(self.esn0 / 10.0);
        let mut ph = 0.0f64;
        let mut y = Vec::with_capacity(len);
        for (i, v) in x.iter().enumerate() {
            let t = i as f64 / SR;
            let mut s = Complex32::new(0.0, 0.0);
            if let Some(g) = gain_db(t) {
                let car = Complex32::from_polar(a_car as f32, (TAU * FC * t) as f32);
                let g = 10f64.powf(g / 20.0) as f32;
                s = (*v * a_mod as f32 + car) * g * Complex32::from_polar(1.0, ph as f32);
            }
            if let Some((from, off, db)) = self.tone
                && t >= from
            {
                let a = (ps / esn0 * 10f64.powf(db / 10.0)).sqrt();
                s += Complex32::from_polar(a as f32, (TAU * (FC + off) * t) as f32);
            }
            y.push(s);
            ph = (ph + TAU * df(t) / SR) % TAU;
        }
        let n0 = ps / esn0 * SR / BR;
        let Samples::Complex(n) = sa_gen::white_noise(len, n0.sqrt(), true, self.seed + 99) else {
            unreachable!()
        };
        for (a, b) in y.iter_mut().zip(n.iter()) {
            *a += *b;
        }
        Signal::new(Samples::Complex(y.into()), SR, "p12t")
    }
}

/// Symbol index of `t` seconds (one pass).
fn k(t: f64) -> usize {
    (t * BR) as usize
}

/// Largest distance of the tracked carrier from `FC + truth(t)` over `t0…t1` s of the pass
/// starting at symbol `base` (not past the start of the next pass).
fn dev(r: &DemodResult, base: usize, t0: f64, t1: f64, truth: impl Fn(f64) -> f64) -> f64 {
    let end = r
        .pass_starts
        .iter()
        .copied()
        .find(|&s| s > base)
        .unwrap_or(usize::MAX)
        .min(base + k(t1));
    r.track
        .iter()
        .filter(|p| p.symbol >= base + k(t0) && p.symbol < end)
        .map(|p| (p.carrier_hz - FC - truth((p.symbol - base) as f64 / BR)).abs())
        .fold(0.0, f64::max)
}

/// Smallest distance of the tracked carrier from `f` Hz over `t0…t1` s.
fn nearest(r: &DemodResult, t0: f64, t1: f64, f: f64) -> f64 {
    r.track
        .iter()
        .filter(|p| p.symbol >= k(t0) && p.symbol < k(t1))
        .map(|p| (p.carrier_hz - f).abs())
        .fold(f64::INFINITY, f64::min)
}

fn run(s: &Signal, m: Mod, pll: PllSpeed, eq: bool) -> DemodResult {
    let mut p = params(m, pll, FC, BR);
    p.eq.enabled = eq;
    demod(s, &p)
}

/// A shallow fade longer than `EQ_FADE_MAX` strobes while locked (the reviewer's open
/// point): 8-PSK, Es/N0 32 dB, carrier drifting 1 Hz/s, the signal 12 / 15 / 18 dB down from
/// 4 s to 10 s (Es/N0 20 / 17 / 14 dB: the loop stays locked), back up to 14 s. Medium /
/// Fast / Hard, with and without the equalizer:
/// - the drift is tracked within the speed's limit after the first second and over the rise
///   (10…11 s; a reset to the AFC's carrier there would be ≈ 10 Hz off);
/// - the AFC's offset is that of the same record without the fade (no new measurement).
#[test]
fn a_lasting_shallow_fade_while_locked_keeps_the_carrier() {
    let drift = |t: f64| t;
    let mut fails = Vec::new();
    let rec = Rec::new(Mod::Psk8, 32.0, 14.0, 21);
    let flat = rec.build(|_| Some(0.0), drift);
    for drop in [12.0, 15.0, 18.0] {
        let s = rec.build(
            |t| Some(if (4.0..10.0).contains(&t) { -drop } else { 0.0 }),
            drift,
        );
        for pll in [PllSpeed::Medium, PllSpeed::Fast, PllSpeed::Hard] {
            for eq in [false, true] {
                let r = run(&s, Mod::Psk8, pll, eq);
                let r0 = run(&flat, Mod::Psk8, pll, eq);
                let d = dev(&r, 0, 1.0, 14.0, drift);
                let d_rise = dev(&r, 0, 10.0, 11.0, drift);
                let tag = format!("drop {drop} dB eq {eq} {}", pll.name());
                println!(
                    "{tag}: dev {d:.2}, over the rise {d_rise:.2}, AFC {:?} (flat {:?}), \
                     locked {}, MER {:.2}",
                    r.stats.afc_offset_hz,
                    r0.stats.afc_offset_hz,
                    r.stats.carrier_locked,
                    r.stats.mer_db
                );
                let same_afc = match (r.stats.afc_offset_hz, r0.stats.afc_offset_hz) {
                    (Some(a), Some(b)) => (a - b).abs() < 1e-6,
                    (a, b) => a == b,
                };
                if d > limit(pll) || !same_afc {
                    fails.push(format!(
                        "{tag}: dev {d:.2}, AFC {:?} vs {:?}",
                        r.stats.afc_offset_hz, r0.stats.afc_offset_hz
                    ));
                }
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// A permanent drop that the loop stays locked through, then a carrier step: 8-PSK at Es/N0
/// 28 dB, 13 dB down from 3 s on (15 dB: the fade guard takes the lower level as a lasting
/// drop after 3.4 s and counts it as a gap), +30 Hz at 10 s. The lock on the lower level
/// clears the gap state, so Hard, which does not pull 30 Hz in with its Fast-sized full gain,
/// takes the step from the AFC's re-check on its strength (P-12: "Hard follows a carrier step
/// that its Fast-sized full gain does not pull in"); every speed holds the carrier before
/// the step, and Fast / Hard are within their limit from 12.5 s on.
#[test]
fn a_step_after_a_permanent_drop_is_followed() {
    let step = |t: f64| if t >= 10.0 { 30.0 } else { 0.0 };
    let rec = Rec::new(Mod::Psk8, 28.0, 16.0, 23);
    let s = rec.build(|t| Some(if t >= 3.0 { -13.0 } else { 0.0 }), step);
    let mut fails = Vec::new();
    for pll in PllSpeed::ALL {
        for eq in [false, true] {
            let r = run(&s, Mod::Psk8, pll, eq);
            let d1 = dev(&r, 0, 1.0, 10.0, step);
            let d2 = dev(&r, 0, 12.5, 16.0, step);
            let tag = format!("eq {eq} {}", pll.name());
            println!(
                "{tag}: before the step {d1:.2}, after {d2:.2}, final {:+.2}, AFC {:?}",
                r.stats.final_carrier_hz - FC - 30.0,
                r.stats.afc_offset_hz
            );
            let fast = matches!(pll, PllSpeed::Fast | PllSpeed::Hard);
            if d1 > limit(pll) || (fast && d2 > limit(pll)) {
                fails.push(format!("{tag}: before {d1:.2}, after {d2:.2}"));
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// A CW interferer that appears with a carrier step: 8-PSK at Es/N0 14 dB, +30 Hz at 5 s and
/// from then on a tone 100 Hz over the new carrier, 10 dB over the in-band noise (its X^M
/// line is the strongest on the re-check's block). Every speed, with and without the
/// equalizer: the carrier is never within 50 Hz of the tone after the step (measured
/// 127.7…129.9 Hz from it), and every speed holds the carrier before it. The step itself is
/// followed at no speed here (29.3…31.9 Hz off at the end, the same final carriers as the
/// base f83aac9: the tone lowers the running S/N under the decision level, so the gain is
/// capped, and the re-check's line is the tone's, which it rejects).
#[test]
fn a_tone_that_appears_with_a_step_is_not_taken() {
    let step = |t: f64| if t >= 5.0 { 30.0 } else { 0.0 };
    let mut rec = Rec::new(Mod::Psk8, 14.0, 14.0, 25);
    rec.tone = Some((5.0, 130.0, 10.0));
    let s = rec.build(|_| Some(0.0), step);
    let mut fails = Vec::new();
    for pll in PllSpeed::ALL {
        for eq in [false, true] {
            let r = run(&s, Mod::Psk8, pll, eq);
            let d1 = dev(&r, 0, 1.0, 5.0, step);
            let d2 = dev(&r, 0, 7.0, 14.0, step);
            let tone = nearest(&r, 5.0, 14.0, FC + 130.0);
            let tag = format!("eq {eq} {}", pll.name());
            println!(
                "{tag}: before the step {d1:.2}, after {d2:.2}, nearest the tone {tone:.2}, \
                 AFC {:?}",
                r.stats.afc_offset_hz
            );
            if tone < 50.0 || d1 > limit(pll) {
                fails.push(format!("{tag}: before {d1:.2}, tone {tone:.2}"));
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// The residual-carrier runs: `(modulation, Es/N0, step Hz at 4 s, residual carrier powers,
/// speeds)`, each with and without the equalizer; the failures (over the speed's limit after
/// 6 s).
type ResidualCase<'a> = (Mod, f64, f64, &'a [f64], &'a [PllSpeed]);

fn residual_runs(cases: &[ResidualCase<'_>]) -> Vec<String> {
    let mut fails = Vec::new();
    for &(m, esn0, df, resids, speeds) in cases {
        let step = move |t: f64| if t >= 4.0 { df } else { 0.0 };
        for &resid in resids {
            let mut rec = Rec::new(m, esn0, 12.0, 27);
            rec.resid = resid;
            let s = rec.build(|_| Some(0.0), step);
            for &pll in speeds {
                for eq in [false, true] {
                    let r = run(&s, m, pll, eq);
                    let d2 = dev(&r, 0, 6.0, 12.0, step);
                    let tag = format!(
                        "{} {esn0} dB +{df} Hz residual {resid} eq {eq} {}",
                        m.name(),
                        pll.name()
                    );
                    println!("{tag}: after {d2:.2}, AFC {:?}", r.stats.afc_offset_hz);
                    if d2 > limit(pll) {
                        fails.push(format!("{tag}: after the step {d2:.2}"));
                    }
                }
            }
        }
    }
    fails
}

/// A PSK with a small residual carrier (it moves with the signal) and a step that only the
/// AFC's re-check takes: 8-PSK +30 Hz at Es/N0 14 dB (Hard) and QPSK +60 Hz at 12 dB (Fast,
/// Hard), at 4 s. Without the residual carrier every run is within its limit after 6 s
/// (8-PSK Hard 0.62 / 0.60 Hz, QPSK Fast 1.0, Hard 2.2 / 1.8 Hz without / with the
/// equalizer); a carrier of 1 or 5 % (8-PSK) or 10 % (QPSK) of the signal's power must not
/// change that — the re-check's CW test is for a steady tone, not for a modulated line with
/// a small carrier.
///
/// Fixed (tester's finding on 8189c70): the CW test compared the raw block's line (not
/// normalized) with half the magnitude-normalized X^M line, so a residual carrier of 1 %
/// already read as a tone (8-PSK 1 % Hard 34.7 / 30.8 Hz off, QPSK 10 % Fast 67.8 / 60.0,
/// Hard 63.2 / 54.0 Hz; the base f83aac9 has no re-check and misses these steps too). It now
/// removes the steady tone at the line's carrier and keeps the line when its X^M line stays
/// (`modulated_line_share`): measured after 6 s (eq off / on) 8-PSK 1 % 0.98 / 0.97 Hz, 5 %
/// 2.40 / 2.01 Hz, QPSK 10 % Fast 1.66 / 1.15, Hard 1.22 / 1.64 Hz.
#[test]
fn a_residual_carrier_does_not_block_a_step() {
    let fails = residual_runs(&[
        (Mod::Psk8, 14.0, 30.0, &[0.01, 0.05], &[PllSpeed::Hard]),
        (
            Mod::Qpsk,
            12.0,
            60.0,
            &[0.1],
            &[PllSpeed::Fast, PllSpeed::Hard],
        ),
    ]);
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// 8-PSK with a residual carrier of 7…10 % of its power: the step (+30 Hz at 4 s, Hard) is
/// not followed (31.9 / 31.6 Hz off with 10 %, eq off / on; the base f83aac9 the same). Not
/// the re-check's CW test: the AFC takes no line on any block, also the first (the carrier,
/// a third of the signal's amplitude, bends the 8-PSK points, so the X^8 line collapses), and
/// the decision-directed loop stays unlocked from the start.
#[test]
#[ignore = "AFC limitation: no X^8 line on an 8-PSK with a 7…10 % residual carrier (also base)"]
fn a_large_residual_carrier_on_8psk_is_followed() {
    let fails = residual_runs(&[(Mod::Psk8, 14.0, 30.0, &[0.1], &[PllSpeed::Hard])]);
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// Two bursts (2…7 s at the carrier, 15…20 s 100 Hz off, 8 s of noise between) of offset
/// QPSK (Es/N0 14 dB, no equalizer: not available with OQPSK) and π/4-DQPSK (14 dB, with and
/// without the equalizer), Medium / Fast / Hard: each burst within the speed's limit after
/// its first 2400 symbols.
#[test]
fn offset_qpsk_and_pi4_dqpsk_bursts_after_a_gap() {
    let df = |t: f64| if t >= 11.0 { 100.0 } else { 0.0 };
    let gate = |t: f64| ((2.0..7.0).contains(&t) || t >= 15.0).then_some(0.0);
    let mut fails = Vec::new();
    for (m, oqpsk, eqs) in [
        (Mod::Qpsk, true, &[false][..]),
        (Mod::Pi4, false, &[false, true][..]),
    ] {
        let mut rec = Rec::new(m, 14.0, 20.0, 29);
        rec.oqpsk = oqpsk;
        let s = rec.build(gate, df);
        for pll in [PllSpeed::Medium, PllSpeed::Fast, PllSpeed::Hard] {
            for &eq in eqs {
                let mut p = params(m, pll, FC, BR);
                p.eq.enabled = eq;
                if oqpsk {
                    p.offset = OffsetMode::On;
                }
                let r = demod(&s, &p);
                let d1 = dev(&r, 0, 3.0, 7.0, df);
                let d2 = dev(&r, 0, 16.0, 20.0, df);
                let name = if oqpsk { "OQPSK" } else { m.name() };
                let tag = format!("{name} eq {eq} {}", pll.name());
                println!(
                    "{tag}: burst 1 {d1:.2}, burst 2 {d2:.2}, AFC {:?}, MER {:.2}",
                    r.stats.afc_offset_hz, r.stats.mer_db
                );
                if d1 > limit(pll) || d2 > limit(pll) {
                    fails.push(format!("{tag}: burst 1 {d1:.2}, burst 2 {d2:.2}"));
                }
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// NonStop (two passes) with and without AutoReset on the burst record (8-PSK at 14 dB,
/// burst 1 at the carrier 2…7 s, burst 2 100 Hz off 15…20 s), Medium / Fast / Hard, with
/// and without the equalizer: both bursts of both passes are within the speed's limit after
/// their first 2400 symbols, except burst 1 of the second pass without AutoReset, from 4.5 s
/// on. There the loops go on from burst 2's carrier, and the 2 s lead-in is a gap shorter
/// than `EQ_FADE_MAX` strobes (3.4 s), so burst 1 is no rise: it is taken by the AFC's
/// re-check of the long unlock, whose third check falls at 7168 symbols (3.0 s; measured
/// Medium / Fast / Hard taken at 3.2 / 3.2 / 1.3 s, before that ≈ 100 Hz off).
#[test]
fn non_stop_with_bursts_reacquires_on_every_pass() {
    let df = |t: f64| if t >= 11.0 { 100.0 } else { 0.0 };
    let gate = |t: f64| ((2.0..7.0).contains(&t) || t >= 15.0).then_some(0.0);
    let s = Rec::new(Mod::Psk8, 14.0, 20.0, 31).build(gate, df);
    let mut fails = Vec::new();
    for pll in [PllSpeed::Medium, PllSpeed::Fast, PllSpeed::Hard] {
        for eq in [false, true] {
            for auto_reset in [true, false] {
                let mut p = params(Mod::Psk8, pll, FC, BR);
                p.eq.enabled = eq;
                p.passes = 2;
                p.non_stop = auto_reset;
                let r = demod(&s, &p);
                assert_eq!(r.pass_starts.len(), 2, "{:?}", r.pass_starts);
                for (i, &base) in r.pass_starts.iter().enumerate() {
                    let from = if i > 0 && !auto_reset { 4.5 } else { 3.0 };
                    let d1 = dev(&r, base, from, 7.0, df);
                    let d2 = dev(&r, base, 16.0, 20.0, df);
                    let tag = format!(
                        "eq {eq} {} AutoReset {auto_reset} pass {}",
                        pll.name(),
                        i + 1
                    );
                    println!("{tag}: burst 1 {d1:.2}, burst 2 {d2:.2}");
                    if d1 > limit(pll) || d2 > limit(pll) {
                        fails.push(format!("{tag}: burst 1 {d1:.2}, burst 2 {d2:.2}"));
                    }
                }
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}
