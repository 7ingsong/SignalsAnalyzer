//! Tester, task H (P-12): the PhasePlane carrier PLL holds the carrier at every speed — the
//! paths the developer's `h_carrier_hold.rs` does not cover.
//!
//! - An entered carrier range with the AFC off: the full integral gain stays on until the
//!   first lock (the acquisition window), so a pull-in at a low S/N is as fast as before.
//! - The equalizer's restart (and the rise detection without it): a second burst at another
//!   carrier offset after a long noise gap is acquired again with the AFC measuring it.
//! - π/4-DQPSK (decided on 8 PSK points, so the 8-PSK threshold of 11.9 dB) follows a drift.
//! - QAM is not capped: static QAM-16 / QAM-64 at every speed within the limits.
//!
//! Numbers in the comments "main" are of the same records on main (94c96d9, before task H).
//! Two tests fail on purpose (bugs for the developer):
//! `burst_after_noise_is_reacquired_at_every_speed` and
//! `pi4_dqpsk_medium_follows_20_hz_per_s_at_4800_bd`.

mod ht_common;

use ht_common::{Case, Mod, build, bursts, demod, limit, max_dev, max_dev_in, params, settle};
use sa_analysis::phaseplane::{PLL_ACQ_WINDOW, PllSpeed};

const BR: f64 = 2400.0;

/// An entered carrier range (40 Hz) and the AFC off, carrier 8 or 25 Hz off the entered one,
/// static channel: the loop pulls in (stays within the speed's limit from `by` symbols on) as
/// on main, also where the running S/N is under the decision threshold (QPSK at 5 dB: the cap
/// would apply after a lock) — the full gain stays on through the acquisition window until
/// the first lock. Settling symbols here and on main (the same): QPSK 5 dB +25 Hz Fast 2304,
/// +8 Hz Medium 3648 (never locked); QPSK 9 dB +25 Hz Fast 832, Hard 64, Medium 5440; 8-PSK
/// 14 dB +25 Hz Fast 1792, Hard 768.
#[test]
fn entered_range_with_the_afc_off_keeps_the_full_gain_until_lock() {
    use PllSpeed::{Fast, Hard, Medium};
    // (modulation, Es/N0, carrier error, speed, settled by this symbol)
    let rows = [
        (Mod::Qpsk, 5.0, 25.0, Fast, 3000),
        (Mod::Qpsk, 5.0, 8.0, Medium, 4500),
        (Mod::Qpsk, 9.0, 25.0, Fast, 1200),
        (Mod::Qpsk, 9.0, 25.0, Hard, 600),
        (Mod::Qpsk, 9.0, 25.0, Medium, 6000),
        (Mod::Psk8, 14.0, 25.0, Fast, 2400),
        (Mod::Psk8, 14.0, 25.0, Hard, 1200),
    ];
    const { assert!(6000 < PLL_ACQ_WINDOW) };
    let mut fails = Vec::new();
    for (m, esn0, off, pll, by) in rows {
        let c = Case::new(m, BR, esn0, 6.0, 51);
        let s = build(&c);
        let mut p = params(m, pll, c.fc + off, BR);
        p.afc = false;
        p.carrier_range = 40.0;
        let r = demod(&s, &p);
        let lim = limit(pll);
        let at = settle(&r, lim, |_| c.fc);
        let fin = r.stats.final_carrier_hz - c.fc;
        println!(
            "{} {esn0} dB +{off} Hz {}: settled at {at:?} (by {by}), final {fin:+.2}, locked {}, \
             MER {:.2}",
            m.name(),
            pll.name(),
            r.stats.carrier_locked,
            r.stats.mer_db
        );
        if at.is_none_or(|k| k > by) || fin.abs() > lim {
            fails.push(format!(
                "{} {esn0} dB +{off} Hz {}: settled at {at:?}, final {fin:+.2}",
                m.name(),
                pll.name()
            ));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// The burst record: 2 s of noise, burst 1 at the carrier (2…7 s), 8 s of noise, burst 2
/// `df` Hz off (15…20 s), noise over all at the Es/N0 of the bursts.
fn two_bursts(m: Mod, esn0: f64, df: f64) -> (Case, sa_core::Signal) {
    let c = Case::new(m, BR, esn0, 20.0, 61);
    let s = bursts(&c, &[(2.0, 7.0, 0.0), (15.0, 20.0, df)]);
    (c, s)
}

/// Largest distances from the carrier on burst 1 and from the carrier + `df` on burst 2,
/// each after its first 2400 symbols.
fn burst_devs(r: &sa_analysis::phaseplane::DemodResult, c: &Case, df: f64) -> (f64, f64) {
    let k = |t: f64| (t * BR) as usize;
    (
        max_dev_in(r, k(2.0) + 2400, k(7.0), |_| c.fc),
        max_dev_in(r, k(15.0) + 2400, usize::MAX, |_| c.fc + df),
    )
}

/// With the equalizer on, 8-PSK at 12 and 18 dB: burst 2, 100 Hz off, after 8 s of noise is
/// acquired again at every speed (the equalizer's restart, the AFC measures the burst:
/// ≈ 100.06 Hz), within the limits on both bursts (main: Hard 8.6 Hz off on burst 1 at
/// 12 dB). Without the equalizer the rise detection does the same for Fast at 18 dB (new
/// with task H: main stayed at the first burst's carrier, 101.8 Hz off).
#[test]
fn equalizer_restart_follows_a_burst_at_another_offset() {
    let mut fails = Vec::new();
    for esn0 in [12.0, 18.0] {
        let (c, s) = two_bursts(Mod::Psk8, esn0, 100.0);
        let mut runs: Vec<(PllSpeed, bool)> = PllSpeed::ALL.iter().map(|&p| (p, true)).collect();
        if esn0 > 15.0 {
            runs.push((PllSpeed::Fast, false));
        }
        for (pll, eq) in runs {
            let mut p = params(Mod::Psk8, pll, c.fc, BR);
            p.eq.enabled = eq;
            let r = demod(&s, &p);
            let (d1, d2) = burst_devs(&r, &c, 100.0);
            println!(
                "8-PSK {esn0} dB eq {eq} {}: burst 1 dev {d1:.2}, burst 2 dev {d2:.2}, AFC {:?}",
                pll.name(),
                r.stats.afc_offset_hz
            );
            if d1 > limit(pll) || d2 > limit(pll) {
                fails.push(format!(
                    "8-PSK {esn0} dB eq {eq} {}: burst 1 {d1:.2}, burst 2 {d2:.2}",
                    pll.name()
                ));
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// BUG (P-12: "a burst after a noise lead-in (also the equalizer's restart) starts a new
/// acquisition with the AFC measuring the burst again"; the same on main). The record of
/// `equalizer_restart_follows_a_burst_at_another_offset` (burst 2 100 Hz off after 8 s of
/// noise):
/// - 8-PSK 12 dB without the equalizer: neither Fast nor Hard follows burst 2 (108 / 103 Hz
///   off, the AFC takes no line: `afc_offset_hz` None; main 92 / 109 Hz), while at 18 dB Fast
///   does (0.5 Hz);
/// - QPSK 14 dB with the equalizer: no speed follows burst 2 (Medium 100, Fast 100, Hard
///   104 Hz off; AFC 0.03 Hz: not measured again; main the same), although 8-PSK at 12 dB is
///   followed at every speed.
// Coordinator decision (task H): the same on main, queued as a separate task.
#[test]
#[ignore = "pre-existing, follow-up"]
fn burst_after_noise_is_reacquired_at_every_speed() {
    let mut fails = Vec::new();
    for (m, esn0, eq, speeds) in [
        (
            Mod::Psk8,
            12.0,
            false,
            &[PllSpeed::Fast, PllSpeed::Hard][..],
        ),
        (
            Mod::Qpsk,
            14.0,
            true,
            &[PllSpeed::Medium, PllSpeed::Fast, PllSpeed::Hard][..],
        ),
    ] {
        let (c, s) = two_bursts(m, esn0, 100.0);
        for &pll in speeds {
            let mut p = params(m, pll, c.fc, BR);
            p.eq.enabled = eq;
            let r = demod(&s, &p);
            let (d1, d2) = burst_devs(&r, &c, 100.0);
            let tag = format!("{} {esn0} dB eq {eq} {}", m.name(), pll.name());
            println!(
                "{tag}: burst 1 dev {d1:.2}, burst 2 dev {d2:.2}, AFC {:?}",
                r.stats.afc_offset_hz
            );
            if d2 > limit(pll) {
                fails.push(format!("{tag}: burst 2 dev {d2:.2}"));
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// π/4-DQPSK at 4800 Bd (48 kHz), Es/N0 11 dB, a 20 Hz/s drift over 6 s: Medium tracks it
/// within 3 Hz after the first second (main: 1.7 / 1.2 Hz for seeds 41 / 42).
///
/// BUG (regression against main): it now slips away (104 / 72 Hz). π/4-DQPSK is decided on
/// the 8 PSK points, so its "reliable decisions" level is 8-PSK's 11.9 dB, and at 11 dB
/// Medium's integral gain is capped (200 rad/s²: a 20 Hz/s drift needs ≈ 0.63 rad of phase
/// lag). Fast and Hard are as on main here; at 2400 Bd Medium missed on main too.
#[test]
fn pi4_dqpsk_medium_follows_20_hz_per_s_at_4800_bd() {
    let br = 4800.0;
    let mut fails = Vec::new();
    for seed in [41u64, 42] {
        let c = Case {
            drift: 20.0,
            ..Case::new(Mod::Pi4, br, 11.0, 6.0, seed)
        };
        let s = build(&c);
        let r = demod(&s, &params(Mod::Pi4, PllSpeed::Medium, c.fc, br));
        let dev = max_dev(&r, br as usize, |k| c.truth(k));
        println!(
            "pi/4-DQPSK 4800 Bd 11 dB 20 Hz/s seed {seed} Medium: max dev {dev:.2}, MER {:.2}",
            r.stats.mer_db
        );
        if dev > limit(PllSpeed::Medium) {
            fails.push(format!("seed {seed}: dev {dev:.2}"));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// QAM keeps the loop design's gains (not capped): QAM-16 and QAM-64 at 2400 Bd, Es/N0 22 dB,
/// static, 10 Hz off, every speed with the AFC, Fast and Hard also without it: within the
/// speed's limit after 2400 symbols (the same values as main; without the AFC Slow and
/// Medium pull 10 Hz in slower than 2400 symbols or not at all, on main too). Equality with
/// main: `sa-cli/tests/ht_vs_main_cli.rs`.
#[test]
fn qam_holds_the_carrier_at_every_speed() {
    let mut fails = Vec::new();
    for m in [Mod::Qam16, Mod::Qam64] {
        let c = Case::new(m, BR, 22.0, 4.0, 31);
        let s = build(&c);
        for pll in PllSpeed::ALL {
            for afc in [true, false] {
                let mut p = params(m, pll, c.fc + 10.0, BR);
                p.afc = afc;
                let r = demod(&s, &p);
                let dev = max_dev(&r, 2400, |_| c.fc);
                let fin = r.stats.final_carrier_hz - c.fc;
                println!(
                    "{} AFC {afc} {}: max dev {dev:.2}, final {fin:+.2}, MER {:.2}",
                    m.name(),
                    pll.name(),
                    r.stats.mer_db
                );
                if !afc && matches!(pll, PllSpeed::Slow | PllSpeed::Medium) {
                    continue;
                }
                if dev > limit(pll) || fin.abs() > limit(pll) {
                    fails.push(format!(
                        "{} AFC {afc} {}: dev {dev:.2}, final {fin:+.2}",
                        m.name(),
                        pll.name()
                    ));
                }
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}
