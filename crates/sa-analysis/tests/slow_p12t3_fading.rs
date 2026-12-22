//! P-12 review regression: the AFC's check after a gap (`SymbolSync::gap_afc`) must leave a
//! continuously faded record as main had it. Before, every drop the loop was unlocked
//! through restarted the carrier acquisition from the AFC's carrier: in Rayleigh fading
//! (1…2 Hz Doppler) and QSB fading (15…30 dB deep, 1…6 s period) at Es/N0 12 / 20 dB that
//! cost MER and lock (QAM-16, 1 Hz Doppler, Medium with the equalizer: 12.7 → 6.5 dB, not
//! locked) and let the carrier wander (8-PSK with an echo, Hard: max error 2 → 20 Hz); a
//! restart 512 samples before the end measured the AFC on that tail (8-PSK in QSB, Medium:
//! final error 0.1 → 10 Hz).
//!
//! Each run is compared with main's (`p12t3_fading_main`, taken on macOS aarch64) by
//! [`worse_than_main`]: tightly where main held the carrier, loosely where its run was
//! chaotic or the platform's floating point differs. 8-PSK and QPSK at 2400 Bd (no QAM: the
//! gap check skips it), Medium / Fast / Hard, with and without the equalizer; one test per
//! seed.

mod ht_common;
mod p12t3_fading_main;
mod p12t_common;

use ht_common::{Case, Mod, build, demod, params};
use sa_analysis::phaseplane::{DemodResult, PllSpeed};
use sa_core::Signal;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

const MODS: [Mod; 2] = [Mod::Psk8, Mod::Qpsk];
const PLLS: [PllSpeed; 3] = [PllSpeed::Medium, PllSpeed::Fast, PllSpeed::Hard];

/// Max |tracked − true carrier| over the track from symbol `from` on.
fn max_err(r: &DemodResult, from: usize, truth: &dyn Fn(usize) -> f64) -> f64 {
    r.track
        .iter()
        .filter(|t| t.symbol >= from)
        .map(|t| (t.carrier_hz - truth(t.symbol)).abs())
        .fold(0.0, f64::max)
}

type Rec = (String, Signal, Box<dyn Fn(usize) -> f64 + Sync>, f64, Mod);

/// A run against main's `(MER dB, locked, max carrier error Hz)`. Tight where main's run
/// held the carrier (locked, max error at most 6 Hz) and the platform is main's (`exact`:
/// macOS aarch64): MER at most 0.2 dB under main's, max error at most 1 Hz over it, locked.
/// Otherwise loose, as an unlocked run is chaotic (a one-ulp change of the input moved such
/// a max error 3.4 → 4.5 Hz, a QAM-16's 77 → 160 Hz; a few ulps a locked QPSK's in a 30 dB
/// fade 1.8 → 4.1 Hz) and another platform's libm differs in the last bits: MER at most
/// 0.5 dB under main's, max error at most 3 Hz or 1.5 times over it. Both catch the
/// restarts the check is about (MER −6 dB, max error 2 → 20 Hz).
fn worse_than_main(run: (f64, bool, f64), main: (f64, bool, f64), exact: bool) -> bool {
    let ((mer, locked, mx), (mer0, locked0, mx0)) = (run, main);
    if exact && locked0 && mx0 <= 6.0 {
        mer < mer0 - 0.2 || mx > mx0 + 1.0 || !locked
    } else {
        mer < mer0 - 0.5 || mx > (mx0 + 3.0).max(1.5 * mx0)
    }
}

/// Runs every record at every speed with and without the equalizer (4 threads) and checks
/// each against main ([`worse_than_main`]).
fn check(recs: Vec<Rec>) {
    let work: Vec<(usize, PllSpeed, bool)> = (0..recs.len())
        .flat_map(|i| {
            PLLS.into_iter()
                .flat_map(move |p| [(i, p, false), (i, p, true)])
        })
        .collect();
    let next = AtomicUsize::new(0);
    let out = Mutex::new(Vec::new());
    std::thread::scope(|sc| {
        for _ in 0..4 {
            sc.spawn(|| {
                loop {
                    let j = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&(i, pll, eq)) = work.get(j) else {
                        break;
                    };
                    let (name, sig, truth, fc, m) = &recs[i];
                    let mut p = params(*m, pll, *fc, 2400.0);
                    p.eq.enabled = eq;
                    let r = demod(sig, &p);
                    let tag = format!("{name} {} eq {eq}", pll.name());
                    let mx = max_err(&r, 5 * 2400, &**truth);
                    out.lock()
                        .unwrap()
                        .push((tag, r.stats.mer_db, r.stats.carrier_locked, mx));
                }
            });
        }
    });
    let exact = cfg!(all(target_os = "macos", target_arch = "aarch64"));
    let mut fails = Vec::new();
    let mut runs = out.into_inner().unwrap();
    runs.sort_by(|a, b| a.0.cmp(&b.0));
    for (tag, mer, locked, mx) in &runs {
        let &(_, mer0, locked0, mx0) = p12t3_fading_main::MAIN
            .iter()
            .find(|m| m.0 == tag)
            .unwrap_or_else(|| panic!("no main result for {tag}"));
        let line = format!(
            "{tag}: MER {mer:.3} (main {mer0:.3}), locked {locked} (main {locked0}), \
             max error {mx:.2} Hz (main {mx0:.2})"
        );
        println!("{line}");
        if worse_than_main((*mer, *locked, *mx), (mer0, locked0, mx0), exact) {
            fails.push(line);
        }
    }
    assert!(
        fails.is_empty(),
        "{} of {} runs worse than main:\n{}",
        fails.len(),
        runs.len(),
        fails.join("\n")
    );
}

/// Rayleigh fading, one path and with a second path 1 ms later at −6 dB, Doppler 1 and 2 Hz, Es/N0
/// 20 dB, 20 s (seed 1 steady carrier, seed 2 drifting 0.5 Hz/s).
fn rayleigh(seed: u64, drift: f64) {
    let mut recs: Vec<Rec> = Vec::new();
    for m in MODS {
        for echo in [0.0, 0.25] {
            for fd in [1.0, 2.0] {
                let c = Case {
                    echo,
                    fd,
                    drift,
                    ..Case::new(m, 2400.0, 20.0, 20.0, seed)
                };
                let name = format!(
                    "ray {} echo {echo} fd {fd} 20 dB drift {drift} seed {seed}",
                    m.name()
                );
                let c2 = c;
                recs.push((name, build(&c), Box::new(move |k| c2.truth(k)), c.fc, m));
            }
        }
    }
    check(recs);
}

/// QSB fading of a steady carrier 10 Hz off (the gain `−depth·((1 − cos 2πt/period)/2)³`
/// dB), Es/N0 12 and 20 dB, 20 s.
fn qsb(seed: u64) {
    let mut recs: Vec<Rec> = Vec::new();
    for m in MODS {
        for (depth, period) in [(15.0, 2.0), (25.0, 3.0), (30.0, 6.0), (20.0, 1.0)] {
            for esn0 in [12.0, 20.0] {
                let r = p12t_common::Rec::new(m, esn0, 20.0, seed);
                let gain = move |t: f64| {
                    Some(
                        -depth * (0.5 * (1.0 - (std::f64::consts::TAU * t / period).cos())).powi(3),
                    )
                };
                let s = r.build(gain, |_| 10.0);
                let name = format!(
                    "qsb {} depth {depth} period {period} resid 0 drift 0 {esn0} dB seed {seed}",
                    m.name()
                );
                let fc = p12t_common::FC;
                recs.push((name, s, Box::new(move |_| fc + 10.0), fc, m));
            }
        }
    }
    check(recs);
}

#[test]
fn slow_rayleigh_seed_1() {
    rayleigh(1, 0.0);
}

#[test]
fn slow_rayleigh_seed_2() {
    rayleigh(2, 0.5);
}

#[test]
fn slow_qsb_seed_5() {
    qsb(5);
}

#[test]
fn slow_qsb_seed_6() {
    qsb(6);
}
