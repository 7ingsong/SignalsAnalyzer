//! P-12 follow-up (review of the AFC re-check): a steady tone (a CW interferer) in the band is
//! never taken as the carrier.
//!
//! The re-check of a clearly unlocked PSK loop measures the carrier again on a block. In a
//! noise gap the tone's X^M line is the only line and its M2M4 S/N reads high, and an M-PSK
//! loop on a tone reads locked, so a re-check that took it held the loop there for good
//! (8-PSK 14 dB, a tone 100 Hz off 10 / 13 / 15 dB over the in-band noise: burst 2 ended
//! 99…102 Hz off at every speed, with and without the equalizer; main stayed on the
//! carrier). The re-check now rejects a line whose first moment (the raw block's line) is
//! over half its X^M line, and never takes a new carrier on its strength from a gap's block.

mod ht_common;

use ht_common::{Case, Mod, build, bursts, demod, limit, max_dev, max_dev_in, params};
use sa_analysis::phaseplane::PllSpeed;
use sa_core::{Complex32, Samples, Signal};

const BR: f64 = 2400.0;
const TONE_HZ: f64 = 100.0;

/// `s` plus a steady tone `TONE_HZ` off the carrier of `c`, `db` over the noise in the
/// symbol band (the signal's power over the Es/N0 of `c`). The record's first 8 s carry the
/// signal: their power is the signal's and the noise's over the full band.
fn with_tone(c: &Case, s: Signal, db: f64) -> Signal {
    let Samples::Complex(x) = &s.samples else {
        unreachable!()
    };
    let n8 = (8.0 * c.sr) as usize;
    let p_all = x[..n8].iter().map(|v| f64::from(v.norm_sqr())).sum::<f64>() / n8 as f64;
    let esn0 = 10f64.powf(c.esn0 / 10.0);
    let p_sig = p_all / (1.0 + c.sr / c.br / esn0);
    let a = (p_sig / esn0 * 10f64.powf(db / 10.0)).sqrt();
    let f = c.fc + TONE_HZ;
    let y: Vec<Complex32> = x
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let ph = std::f64::consts::TAU * f * (i as f64 / c.sr);
            *v + Complex32::from_polar(a as f32, ph as f32)
        })
        .collect();
    Signal::new(Samples::Complex(y.into()), c.sr, "ht tone")
}

/// The reviewer's record: 8-PSK at Es/N0 14 dB, burst 1 (0…8 s), 8 s of noise, burst 2
/// (16…24 s) at the same carrier, a tone 100 Hz off over the whole record, 10 or 15 dB over
/// the in-band noise. Every speed, with and without the equalizer, burst 2 from its 2400th
/// symbol on:
/// - never within 50 Hz of the tone (before the fix on it, 0…0.01 Hz, in 13 of the 16 runs);
/// - at 10 dB within the speed's limit (measured Slow / Medium / Fast / Hard 0.2 / 1.6 /
///   0.7 / 2.2 Hz without the equalizer, 0.1 / 2.4 / 0.6 / 4.6 Hz with it; main 0.2 / 2.3 /
///   0.7 / 2.2 and the same with it).
///
/// At 15 dB the tone is stronger than the burst and pulls the decision-directed loop a few Hz
/// as on main (Medium 4.1 / 10.9 Hz without / with the equalizer, main 2.4 / 10.9).
#[test]
fn a_tone_in_a_noise_gap_is_not_taken_as_the_carrier() {
    let mut fails = Vec::new();
    for db in [10.0, 15.0] {
        let c = Case::new(Mod::Psk8, BR, 14.0, 24.0, 7);
        let s = with_tone(&c, bursts(&c, &[(0.0, 8.0, 0.0), (16.0, 24.0, 0.0)]), db);
        for pll in PllSpeed::ALL {
            for eq in [false, true] {
                let mut p = params(Mod::Psk8, pll, c.fc, BR);
                p.eq.enabled = eq;
                let r = demod(&s, &p);
                let k2 = (16.0 * BR) as usize + 2400;
                let d2 = max_dev_in(&r, k2, usize::MAX, |_| c.fc);
                let near = max_dev_in(&r, k2, usize::MAX, |_| c.fc + TONE_HZ);
                let tone = r
                    .track
                    .iter()
                    .filter(|t| t.symbol >= k2)
                    .map(|t| (t.carrier_hz - c.fc - TONE_HZ).abs())
                    .fold(f64::INFINITY, f64::min);
                let tag = format!("tone {db} dB eq {eq} {}", pll.name());
                println!(
                    "{tag}: burst 2 dev {d2:.2}, nearest the tone {tone:.2} (max {near:.2}), \
                     AFC {:?}",
                    r.stats.afc_offset_hz
                );
                if tone < 50.0 || (db < 12.0 && d2 > limit(pll)) {
                    fails.push(format!("{tag}: burst 2 dev {d2:.2}, tone {tone:.2}"));
                }
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// A continuous 8-PSK at Es/N0 14 dB (12 s) with the same tone 10 dB over the in-band noise
/// throughout (the decisions see it as noise: the loop is often unlocked and re-checked):
/// every speed stays within its limit after the first 2400 symbols (measured Slow / Medium /
/// Fast / Hard 0.4 / 0.4 / 2.6 / 2.9 Hz; main 0.4 / 6.1 / 50 / 46 Hz, its full-gain
/// acquisition without an AFC line wandered). A +30 Hz step at 4 s is not followed by Hard
/// here (31 Hz off, main 133 Hz): the AFC takes no line and the S/N is too low for the
/// re-check to take one on its strength.
#[test]
fn a_tone_on_a_continuous_signal_is_not_taken_as_the_carrier() {
    let mut fails = Vec::new();
    for pll in PllSpeed::ALL {
        let c = Case::new(Mod::Psk8, BR, 14.0, 12.0, 9);
        let s = with_tone(&c, build(&c), 10.0);
        let r = demod(&s, &params(Mod::Psk8, pll, c.fc, BR));
        let d = max_dev(&r, 2400, |k| c.truth(k));
        let tag = format!("continuous {}", pll.name());
        println!("{tag}: dev {d:.2}, AFC {:?}", r.stats.afc_offset_hz);
        if d > limit(pll) {
            fails.push(format!("{tag}: dev {d:.2}"));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}
