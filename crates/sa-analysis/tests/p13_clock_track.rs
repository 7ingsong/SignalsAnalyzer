//! P-13 / P-11: the clock loop's tracked symbol rate (SA's `BR` field of the running
//! PhasePlane) holds still once the loop has acquired (`PllSpeed::clock_track_tau`).
//!
//! - 8-PSK at 2400 Bd through the task H two-path Rayleigh channel (second path 1 ms later
//!   at −6 dB, Doppler spread 0.5 Hz) with the equalizer, MER 5…7 dB: after the acquisition
//!   the tracked Br stays within [`wander_limit`] of the truth at every speed.
//! - A clean signal 0.05 % off the entered Br is tracked to the truth.
//! - The pull-in from an entered Br 0.1 % off takes no more symbols than with the design
//!   integral gain (the acquisition keeps it), also on a burst after a noise lead-in.

mod ht_common;

use ht_common::{Case, Mod, build, bursts, demod, params};
use sa_analysis::phaseplane::{DemodResult, PllSpeed, TrackPoint};

const BR: f64 = 2400.0;

/// The running track points (without the last, the final statistics' mean Br).
fn running(r: &DemodResult) -> &[TrackPoint] {
    &r.track[..r.track.len().saturating_sub(1)]
}

/// Largest distance of the tracked Br from `truth` over the track points from symbol `from`.
fn br_dev(r: &DemodResult, from: usize, truth: f64) -> f64 {
    running(r)
        .iter()
        .filter(|t| t.symbol >= from)
        .map(|t| (t.br - truth).abs())
        .fold(0.0, f64::max)
}

/// The first symbol from `from` on after which the tracked Br stays within `tol` Bd of
/// `truth`.
fn br_settle(r: &DemodResult, from: usize, tol: f64, truth: f64) -> Option<usize> {
    let mut at = None;
    for t in running(r).iter().filter(|t| t.symbol >= from) {
        if (t.br - truth).abs() > tol {
            at = None;
        } else if at.is_none() {
            at = Some(t.symbol);
        }
    }
    at
}

/// P-13 limits of the tracked Br's distance from the truth at 2400 Bd on the fading channel:
/// `(from 10 s on, from 20 s on)`. Measured worst of the three seeds (10 s / 20 s): Slow
/// 0.19 / 0.03, Medium 0.20 / 0.20, Fast 0.35 / 0.35, Hard 3.3 / 3.3 Bd (its loop, an
/// integral time constant of 38 symbols, slips on this channel; the other seeds 0.94 and
/// 0.29); the loop's integrator with the design gain throughout (the tracked Br before
/// P-13): Slow 1.4, Medium 4.0, Fast 6.3, Hard 42 Bd. Slow's acquisition lasts 12 000
/// symbols (5 s), so its first seconds after it still carry its wander.
fn wander_limit(pll: PllSpeed) -> (f64, f64) {
    match pll {
        PllSpeed::Slow => (0.3, 0.1),
        PllSpeed::Medium => (0.3, 0.3),
        PllSpeed::Fast => (0.5, 0.5),
        PllSpeed::Hard => (4.0, 4.0),
    }
}

/// 8-PSK through the fading two-path channel at a MER of 5…7 dB (equalizer on): the
/// tracked Br holds still at every speed after the acquisition.
#[test]
fn fading_8psk_br_holds_still() {
    let mut fails = Vec::new();
    println!("Es/N0 seed speed    MER  |Br - truth| from 10 s, from 20 s");
    for (esn0, seed) in [(12.0, 1u64), (16.0, 2), (20.0, 3)] {
        let c = Case {
            echo: 0.25,
            fd: 0.5,
            ..Case::new(Mod::Psk8, BR, esn0, 40.0, seed)
        };
        let s = build(&c);
        for pll in PllSpeed::ALL {
            let mut p = params(Mod::Psk8, pll, c.fc, BR);
            p.eq.enabled = true;
            let r = demod(&s, &p);
            let at = |sec: f64| (sec * BR) as usize;
            let d10 = br_dev(&r, at(10.0), BR);
            let d20 = br_dev(&r, at(20.0), BR);
            let tag = format!("{esn0} dB seed {seed} {}", pll.name());
            println!("{tag:22} MER {:5.2}  {d10:6.3} {d20:6.3}", r.stats.mer_db);
            if !(4.5..=9.0).contains(&r.stats.mer_db) {
                fails.push(format!("{tag}: MER {:.2}", r.stats.mer_db));
            }
            let (l10, l20) = wander_limit(pll);
            if d10 > l10 || d20 > l20 {
                fails.push(format!("{tag}: Br dev {d10:.3} / {d20:.3}"));
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// A clean 8-PSK whose true Br is 0.05 % under the entered one: tracked to the truth at
/// every speed (within 0.05 Bd after 8000 symbols; measured 1280…4224).
#[test]
fn clean_br_offset_is_tracked() {
    let mut fails = Vec::new();
    let truth = BR / 1.0005;
    let c = Case::new(Mod::Psk8, truth, 30.0, 12.0, 3);
    let s = build(&c);
    for pll in PllSpeed::ALL {
        let r = demod(&s, &params(Mod::Psk8, pll, c.fc, BR));
        let f = r.tracked_final();
        let at = br_settle(&r, 0, 0.05, truth);
        println!(
            "{}: final Br {:.4} (truth {truth:.4}), within 0.05 Bd from {at:?}, MER {:.2}",
            pll.name(),
            f.br,
            r.stats.mer_db
        );
        if (f.br - truth).abs() > 0.02
            || at.is_none_or(|a| a > 8000)
            || r.stats.mer_db < 25.0
            || !r.stats.clock_locked
        {
            fails.push(format!(
                "{}: final Br {:.4}, settled {at:?}, MER {:.2}",
                pll.name(),
                f.br,
                r.stats.mer_db
            ));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// Symbols the tracked Br of `pll` may take to come within 0.5 Bd of the truth from an
/// entered Br 0.1 % off (clean 8-PSK at Es/N0 20 dB). With the design integral gain
/// throughout: Slow 11 584…13 248, Medium 384, Fast 20 160…20 544 (its noise kept it
/// outside), Hard 23 872 or never; now Slow 11 584…13 248 (its acquisition keeps the
/// design gain for 12 000 symbols), Medium 384, Fast 128…320, Hard 704.
fn pull_in_limit(pll: PllSpeed) -> usize {
    match pll {
        PllSpeed::Slow => 14_000,
        PllSpeed::Medium | PllSpeed::Fast | PllSpeed::Hard => 1000,
    }
}

/// Pull-in from an entered Br 0.1 % off: as fast as with the design gain.
#[test]
fn pull_in_from_a_tenth_of_a_percent() {
    let mut fails = Vec::new();
    for (sign, seed) in [(1.0, 4u64), (-1.0, 5)] {
        let c = Case::new(Mod::Psk8, BR, 20.0, 10.0, seed);
        let s = build(&c);
        for pll in PllSpeed::ALL {
            let entered = BR * (1.0 + sign * 1e-3);
            let r = demod(&s, &params(Mod::Psk8, pll, c.fc, entered));
            let at = br_settle(&r, 0, 0.5, BR);
            let f = r.tracked_final().br;
            println!(
                "{sign:+} {}: within 0.5 Bd from {at:?}, final {f:.3}",
                pll.name()
            );
            if at.is_none_or(|a| a > pull_in_limit(pll)) || (f - BR).abs() > 1.0 {
                fails.push(format!(
                    "{sign:+} {}: settled {at:?}, final {f:.3}",
                    pll.name()
                ));
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// A burst after 12 s of noise, its Br 0.1 % off the entered one: the clock restarts its
/// acquisition at the burst (with and without the AFC), so the tracked Br comes within
/// 0.5 Bd as soon as from the start of a record (measured Medium 1600, Fast 1152 symbols
/// after the burst), not after the tens of seconds of the running mean.
#[test]
fn burst_after_noise_pulls_in() {
    let mut fails = Vec::new();
    let c = Case::new(Mod::Psk8, BR, 20.0, 20.0, 6);
    let s = bursts(&c, &[(12.0, 20.0, 0.0)]);
    let start = (12.0 * BR) as usize;
    for afc in [true, false] {
        for pll in [PllSpeed::Medium, PllSpeed::Fast] {
            let mut p = params(Mod::Psk8, pll, c.fc, BR * 1.001);
            p.afc = afc;
            let r = demod(&s, &p);
            let at = br_settle(&r, start, 0.5, BR);
            println!(
                "AFC {afc} {}: within 0.5 Bd {:?} symbols after the burst, MER {:.2}",
                pll.name(),
                at.map(|a| a - start),
                r.stats.mer_db
            );
            if at.is_none_or(|a| a > start + 2000) {
                fails.push(format!("AFC {afc} {}: settled {at:?}", pll.name()));
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}
