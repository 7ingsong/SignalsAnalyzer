//! Tester, task H (P-12): the PhasePlane carrier PLL holds the carrier at every speed — the
//! sweeps (release build, `scripts/test.sh slow`).
//!
//! - The rows of the developer's `clean_psk_keeps_the_full_gain` and
//!   `low_mer_fading_psk_holds_the_carrier` (`h_carrier_hold.rs`, one / three seeds) over five
//!   (seeds 1, 2, 3, 5, 6) and four more seeds (5…8; seed 4 and others in a test of its own).
//! - Other modulations and rates: BPSK, QPSK, 8-PSK and π/4-DQPSK at 75, 300, 1200, 2400 and
//!   4800 Bd, a clean static channel (the decisions reliable: the full gain) and a fading
//!   two-path channel at a low MER (the gain capped), every speed: after the acquisition the
//!   tracked carrier stays within P-12's limits (3 Hz Slow / Medium, 6 Hz Fast / Hard) and
//!   never sits on a false lock (±20 Hz, ±Br/M, 200 Hz).
//!
//! Rows that main (94c96d9, before task H) already missed are bounded by main's value (no
//! regression), measured with these same files on main's tree; see `PRE_EXISTING_*`.
//! Two tests fail on purpose (bugs for the developer):
//! `low_mer_fading_8psk_with_the_afc_abstaining_holds_the_carrier` (P-12's acceptance on more
//! seeds) and `hard_follows_a_qpsk_60_hz_step_at_24_ksps` (a regression against main).

mod ht_common;

use ht_common::{Case, Mod, build, demod, false_lock, limit, max_dev, params};
use sa_analysis::phaseplane::PllSpeed;

const BR: f64 = 2400.0;

/// Rows of `clean_psk_keeps_the_full_gain_over_seeds` over the developer's limit on main as
/// well, with the same value on main (`"<mod> <Es/N0> <drift> <step> <seed> <speed>"`, main's
/// max deviation in Hz): the loop design's gain lags as much there.
const PRE_EXISTING_CLEAN: &[(&str, f64)] = &[
    ("8-PSK 12 5 0 6 Hard", 10.95),
    ("8-PSK 12 20 0 2 Fast", 8.45),
    ("8-PSK 12 20 0 2 Hard", 15.07),
    ("8-PSK 12 20 0 5 Fast", 11.64),
    ("8-PSK 12 20 0 6 Fast", 7.93),
    // Fast never followed a 60 Hz step of QPSK at 12 dB (the developer's seed 4 does).
    ("QPSK 12 0 60 1 Fast", 55.55),
    ("QPSK 12 0 60 2 Fast", 53.80),
    ("QPSK 12 0 60 3 Fast", 57.42),
    ("QPSK 12 0 60 5 Fast", 53.36),
    ("QPSK 12 0 60 6 Fast", 56.34),
];

/// Rows of `modulations_and_rates_hold_the_carrier` over P-12's limit on main (main's max
/// deviation in Hz; the branch is the same or better). Hard at 75…300 Bd is untouched by task
/// H (its integral cap binds from 150 Bd, `carrier_ki_full` from 625 Bd).
const PRE_EXISTING_RATES: &[(&str, f64)] = &[
    ("BPSK 75 fading Hard", 8.32),
    ("BPSK 300 fading Hard", 44.10),
    ("BPSK 1200 fading Hard", 34.97),
    ("BPSK 4800 clean Hard", 6.65),
    ("BPSK 4800 fading Hard", 39.31),
    ("QPSK 75 fading Hard", 7.78),
    ("QPSK 300 fading Hard", 65.53),
    ("8-PSK 300 fading Hard", 22.74),
    ("pi/4-DQPSK 75 clean Hard", 14.17),
    ("pi/4-DQPSK 300 clean Hard", 43.31),
    ("pi/4-DQPSK 300 fading Hard", 54.09),
];

/// The bound of a row: the limit, or main's value (+0.5 Hz) for a pre-existing miss.
fn bound(table: &[(&str, f64)], key: &str, lim: f64) -> f64 {
    table
        .iter()
        .find(|(k, _)| *k == key)
        .map_or(lim, |&(_, v)| lim.max(v + 0.5))
}

/// The rows of `clean_psk_keeps_the_full_gain` (8-PSK at Es/N0 12 / 14 dB follows 5 and
/// 20 Hz/s, QPSK at 8 / 10 dB 20 Hz/s; carrier steps), seeds 1, 2, 3, 5 and 6 (the
/// developer's is 4), with the developer's limits or, where main missed them too, main's
/// value ([`PRE_EXISTING_CLEAN`]).
#[test]
fn clean_psk_keeps_the_full_gain_over_seeds() {
    use PllSpeed::{Fast, Hard, Medium};
    type Row<'a> = (Mod, f64, f64, f64, &'a [(PllSpeed, f64)]);
    let all: &[(PllSpeed, f64)] = &[(Medium, 3.0), (Fast, 6.0), (Hard, 6.0)];
    let rows: [Row<'_>; 10] = [
        (Mod::Psk8, 12.0, 5.0, 0.0, all),
        (Mod::Psk8, 14.0, 5.0, 0.0, all),
        (Mod::Psk8, 12.0, 20.0, 0.0, &[(Fast, 6.0), (Hard, 10.0)]),
        (Mod::Psk8, 14.0, 20.0, 0.0, all),
        (Mod::Qpsk, 8.0, 20.0, 0.0, all),
        (Mod::Qpsk, 10.0, 20.0, 0.0, all),
        (Mod::Psk8, 12.0, 0.0, 10.0, &[(Fast, 6.0), (Hard, 6.0)]),
        (Mod::Psk8, 16.0, 0.0, 30.0, &[(Hard, 6.0)]),
        (Mod::Qpsk, 10.0, 0.0, 60.0, &[(Hard, 6.0)]),
        (Mod::Qpsk, 12.0, 0.0, 60.0, &[(Fast, 6.0), (Hard, 6.0)]),
    ];
    let mut fails = Vec::new();
    let mut worst = std::collections::BTreeMap::<String, f64>::new();
    for (m, esn0, drift, step, speeds) in rows {
        for seed in [1u64, 2, 3, 5, 6] {
            let c = Case {
                drift,
                jump: (3.0, step),
                ..Case::new(m, BR, esn0, if step != 0.0 { 8.0 } else { 6.0 }, seed)
            };
            let s = build(&c);
            let skip = if step != 0.0 { 5.0 } else { 1.0 };
            for &(pll, lim) in speeds {
                let r = demod(&s, &params(m, pll, c.fc, BR));
                let dev = max_dev(&r, (skip * BR) as usize, |k| c.truth(k));
                println!(
                    "clean {} Es/N0 {esn0} drift {drift} step {step} seed {seed} {:<6}: max dev \
                     {dev:6.2} (limit {lim}), MER {:5.2}",
                    m.name(),
                    pll.name(),
                    r.stats.mer_db
                );
                let key = format!(
                    "{} {esn0} dB {drift} Hz/s step {step} {}",
                    m.name(),
                    pll.name()
                );
                let w = worst.entry(key).or_insert(0.0);
                *w = w.max(dev);
                let row = format!("{} {esn0} {drift} {step} {seed} {}", m.name(), pll.name());
                let b = bound(PRE_EXISTING_CLEAN, &row, lim);
                if dev > b {
                    fails.push(format!("{row}: dev {dev:.2} > {b:.2}"));
                }
            }
        }
    }
    for (k, v) in &worst {
        println!("worst over seeds: {k}: {v:.2}");
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// The rows of `low_mer_fading_psk_holds_the_carrier` (8-PSK at Es/N0 20 dB, QPSK at 16 dB,
/// two paths 1 ms apart, echo −10 dB, Doppler 0.5 Hz: MER 5…9 dB), seeds 5…8 (the developer's
/// are 1…3; seed 4 is in `low_mer_fading_8psk_with_the_afc_abstaining_holds_the_carrier`),
/// every speed: within the limits after 2400 symbols, and the final carrier too. On main
/// 23 of these 32 rows missed (Hard up to 79 Hz).
#[test]
fn low_mer_fading_psk_holds_the_carrier_over_seeds() {
    let mut fails = Vec::new();
    let mut worst = std::collections::BTreeMap::<String, f64>::new();
    for (m, esn0) in [(Mod::Psk8, 20.0), (Mod::Qpsk, 16.0)] {
        for seed in [5u64, 6, 7, 8] {
            let c = Case {
                echo: 0.1,
                fd: 0.5,
                ..Case::new(m, BR, esn0, 10.0, seed)
            };
            let s = build(&c);
            for pll in PllSpeed::ALL {
                let r = demod(&s, &params(m, pll, c.fc - 0.4, BR));
                let dev = max_dev(&r, 2400, |_| c.fc);
                let fin = r.stats.final_carrier_hz - c.fc;
                println!(
                    "fading {} Es/N0 {esn0} seed {seed} {:<6}: max dev {dev:6.2} final {fin:+6.2} \
                     MER {:5.2} AFC {:?}",
                    m.name(),
                    pll.name(),
                    r.stats.mer_db,
                    r.stats.afc_offset_hz
                );
                let key = format!("{} {}", m.name(), pll.name());
                let w = worst.entry(key).or_insert(0.0);
                *w = w.max(dev);
                if dev > limit(pll) || fin.abs() > limit(pll) {
                    fails.push(format!(
                        "{} seed {seed} {}: dev {dev:.2}, final {fin:+.2}",
                        m.name(),
                        pll.name()
                    ));
                }
            }
        }
    }
    for (k, v) in &worst {
        println!("worst over seeds: {k}: {v:.2}");
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// Es/N0 of the clean rows: 6 dB over the level where the decisions are reliable (BPSK and
/// QPSK / π/4-DQPSK well over it, 8-PSK 11.9 + 6 dB), and of the fading rows.
fn esn0_for(m: Mod) -> (f64, f64) {
    match m {
        Mod::Bpsk => (10.0, 14.0),
        Mod::Qpsk | Mod::Pi4 => (13.0, 16.0),
        _ => (18.0, 20.0),
    }
}

/// Symbols of the acquisition at `br`: 2400 (P-12) but at most a third of the record.
fn acq(br: f64, secs: f64) -> usize {
    2400.0_f64.min(br * secs / 3.0) as usize
}

/// BPSK, QPSK, 8-PSK and π/4-DQPSK at 75…4800 Bd, every speed, clean static (from an
/// entered carrier 2 Hz off) and a two-path fading channel at a low MER: after the
/// acquisition within the speed's limit (or main's value, [`PRE_EXISTING_RATES`]), final
/// carrier too, no false lock.
#[test]
fn modulations_and_rates_hold_the_carrier() {
    let mut fails = Vec::new();
    println!("mod        Br    chan    seed speed   max dev  final   MER");
    for m in [Mod::Bpsk, Mod::Qpsk, Mod::Psk8, Mod::Pi4] {
        let (clean_db, fading_db) = esn0_for(m);
        let (n_ary, _) = m.demod();
        for br in [75.0_f64, 300.0, 1200.0, 2400.0, 4800.0] {
            // At least 8000 symbols, 4 s.
            let secs = (8000.0 / br).max(4.0);
            for (fading, seed) in [(false, 21u64), (true, 22)] {
                let c = if fading {
                    Case {
                        echo: 0.1,
                        fd: 0.5,
                        ..Case::new(m, br, fading_db, secs, seed)
                    }
                } else {
                    Case::new(m, br, clean_db, secs, seed)
                };
                let s = build(&c);
                let skip = acq(br, secs);
                for pll in PllSpeed::ALL {
                    let r = demod(&s, &params(m, pll, c.fc + 2.0, br));
                    let dev = max_dev(&r, skip, |_| c.fc);
                    let fin = r.stats.final_carrier_hz - c.fc;
                    println!(
                        "{:<10} {br:5} {:<7} {seed:4} {:<6} {dev:8.2} {fin:+7.2} {:5.2} AFC {:?}",
                        m.name(),
                        if fading { "fading" } else { "clean" },
                        pll.name(),
                        r.stats.mer_db,
                        r.stats.afc_offset_hz
                    );
                    let tag = format!(
                        "{} {br} Bd {} {}",
                        m.name(),
                        if fading { "fading" } else { "clean" },
                        pll.name()
                    );
                    let row = format!(
                        "{} {br} {} {}",
                        m.name(),
                        if fading { "fading" } else { "clean" },
                        pll.name()
                    );
                    let b = bound(PRE_EXISTING_RATES, &row, limit(pll));
                    if dev > b || fin.abs() > b {
                        fails.push(format!(
                            "{tag}: dev {dev:.2}, final {fin:+.2} (bound {b:.2})"
                        ));
                    }
                    if false_lock(fin, br, n_ary, 2.0) && fin.abs() > limit(pll) {
                        fails.push(format!("{tag}: false lock at {fin:+.2} Hz"));
                    }
                }
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// BUG (P-12 acceptance, also on main): 8-PSK at Es/N0 20 dB through the fading two-path
/// channel of `low_mer_fading_psk_holds_the_carrier` (MER 7…9 dB), seeds on which the AFC
/// takes no line (`afc_offset_hz` None): with no lock and no AFC line, Fast and Hard stay in
/// their acquisition (full width and full integral gain, up to `PLL_ACQ_WINDOW` = 16 384
/// symbols, 6.8 s) and wander 9…78 Hz off between symbols 2400 and 16 384 (after the window
/// they are within 3 Hz). P-12 requires 6 Hz after the first 2400 symbols "over three seeds";
/// the developer's seeds 1…3 pass, 7 of 30 seeds (4, 14, 15, 16, 18, 20, 30) do not. Main:
/// the same seeds, larger.
// Coordinator decision (task H): documented limitation, not a P-12 failure to fix here.
#[test]
#[ignore = "known limitation (P-12): no AFC line → full-gain acquisition; see CHANGELOG"]
fn low_mer_fading_8psk_with_the_afc_abstaining_holds_the_carrier() {
    let mut fails = Vec::new();
    for seed in [4u64, 15, 16, 18, 30] {
        let c = Case {
            echo: 0.1,
            fd: 0.5,
            ..Case::new(Mod::Psk8, BR, 20.0, 10.0, seed)
        };
        let s = build(&c);
        for pll in PllSpeed::ALL {
            let r = demod(&s, &params(Mod::Psk8, pll, c.fc - 0.4, BR));
            let dev = max_dev(&r, 2400, |_| c.fc);
            println!(
                "8-PSK fading seed {seed} {:<6}: max dev {dev:6.2}, MER {:5.2}, AFC {:?}, locked {}",
                pll.name(),
                r.stats.mer_db,
                r.stats.afc_offset_hz,
                r.stats.carrier_locked
            );
            if dev > limit(pll) {
                fails.push(format!("seed {seed} {}: dev {dev:.2}", pll.name()));
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// BUG (regression against main): the developer's row "QPSK, Es/N0 10 dB, +60 Hz carrier step
/// at 3 s, Hard within 6 Hz from 2 s after it" recorded at 24 kHz (10 samples per symbol)
/// instead of 8 kHz. Seed 5: Hard ends up to 46 Hz off (it does not follow the step: Hard's
/// full gain is Fast's up to 3 dB over QPSK's 6.9 dB threshold, and Fast never follows a
/// 60 Hz step here); main 3.8 Hz. Seeds 1…3 and 6 follow (≤ 1.1 Hz).
// Coordinator decision (task H): Hard's limited full gain, as the 8-PSK +30 Hz step.
#[test]
#[ignore = "known limitation (P-12): Hard's full gain is Fast's below 6 dB over the threshold; see CHANGELOG"]
fn hard_follows_a_qpsk_60_hz_step_at_24_ksps() {
    let mut fails = Vec::new();
    for seed in [1u64, 2, 3, 5, 6] {
        let c = Case {
            sr: 24_000.0,
            jump: (3.0, 60.0),
            ..Case::new(Mod::Qpsk, BR, 10.0, 8.0, seed)
        };
        let s = build(&c);
        let r = demod(&s, &params(Mod::Qpsk, PllSpeed::Hard, c.fc, BR));
        let dev = max_dev(&r, (5.0 * BR) as usize, |k| c.truth(k));
        println!(
            "QPSK 10 dB step 60 Hz at 24 kHz seed {seed} Hard: max dev {dev:.2}, MER {:.2}",
            r.stats.mer_db
        );
        if dev > limit(PllSpeed::Hard) {
            fails.push(format!("seed {seed}: dev {dev:.2}"));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}
