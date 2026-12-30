//! Tester, P-12 gap follow-ups: continuously faded records (no gap) must not be restarted by
//! the AFC's check after a drop (`SymbolSync::gap_ended` / `gap_afc`). Fresh seeds 221…226.
//! Absolute bounds only (the same on every platform):
//! - task H's channel (P-12 acceptance): 8-PSK at Es/N0 20 dB and QPSK at 16 dB, 2400 Bd,
//!   two fading paths 1 ms apart (second at −10 dB), Doppler 0.5 Hz, 10 s, every speed,
//!   without the equalizer: after 2400 symbols within 3 Hz (Slow / Medium) / 6 Hz (Fast /
//!   Hard) of the truth, also the final carrier, no false lock (measured at most 3.5 Hz).
//!   With the equalizer, and drifting 1 Hz/s (Medium / Fast / Hard; task H accepts the
//!   drift on a static channel), only against a gross restart (10 Hz): on these seeds six
//!   runs exceed P-12's limit by 0.5…2.1 Hz, bit for bit as on main (ef25da5);
//! - deeper fading, where drops of 256+ strobes do occur (the check runs): one Rayleigh path,
//!   Doppler 1 / 2 Hz, and QSB 20 / 30 dB deep, 8-PSK at 20 dB, Medium / Hard, with and
//!   without the equalizer, 20 s: locked, MER at least 8 dB, the carrier from 5 s on within
//!   6 Hz (Medium) / 10 Hz (Hard) (measured: all locked, MER ≥ 9.5 dB, at most 3.7 / 5.9 Hz;
//!   the same as main on all 48 runs). A restart at a fade cost lock, MER and up to 20 Hz of
//!   wander in the review's sweeps.
//!
//! All 132 runs on seeds 221…226 printed the same numbers as main ef25da5 (the tester's run,
//! macOS aarch64).

mod ht_common;
mod p12t4_common;

use ht_common::{Case, Mod, build, false_lock, limit, max_dev};
use p12t4_common::{FC, G, qsb_gain, run};
use sa_analysis::phaseplane::PllSpeed;
use sa_core::Signal;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

/// A record, its true carrier at a symbol and its modulation.
type Rec = (Signal, Box<dyn Fn(usize) -> f64 + Sync>, Mod);

/// `(name, record index, PLL, equalizer, bound Hz, from symbol, minimum MER with a lock
/// required)`.
type Job = (String, usize, PllSpeed, bool, f64, usize, Option<f64>);

/// Runs `jobs` (record index into `recs`) on 4 threads; a job fails when the max carrier
/// error from its `from` symbol, or the final error, exceeds its bound, either is near a
/// false-lock offset, or (with a minimum MER) the run is not locked or under it. Returns
/// failures and lines.
fn check(recs: &[Rec], jobs: &[Job]) -> (Vec<String>, Vec<String>) {
    let next = AtomicUsize::new(0);
    let out = Mutex::new(Vec::new());
    std::thread::scope(|sc| {
        for _ in 0..4 {
            sc.spawn(|| {
                loop {
                    let j = next.fetch_add(1, Ordering::Relaxed);
                    let Some((name, i, pll, eq, bound, from, mer)) = jobs.get(j) else {
                        break;
                    };
                    let (sig, truth, m) = &recs[*i];
                    let r = run(sig, *m, 2400.0, *pll, *eq, true);
                    let dev = max_dev(&r, *from, truth);
                    let last = r.track.last().map_or(0, |t| t.symbol);
                    let fin = r.stats.final_carrier_hz - truth(last);
                    let order = m.demod().0;
                    let fl =
                        false_lock(dev, 2400.0, order, 2.0) || false_lock(fin, 2400.0, order, 2.0);
                    let line = format!(
                        "{name} {} eq {eq}: max error {dev:.2} Hz (bound {bound}), final \
                         {fin:+.2}, MER {:.2}, locked {}",
                        pll.name(),
                        r.stats.mer_db,
                        r.stats.carrier_locked
                    );
                    let weak = mer.is_some_and(|x| !r.stats.carrier_locked || r.stats.mer_db < x);
                    let fail = dev > *bound || fin.abs() > *bound || fl || weak;
                    out.lock().unwrap().push((fail, line));
                }
            });
        }
    });
    let mut v = out.into_inner().unwrap();
    v.sort_by(|a, b| a.1.cmp(&b.1));
    let fails = v.iter().filter(|x| x.0).map(|x| x.1.clone()).collect();
    (fails, v.into_iter().map(|x| x.1).collect())
}

fn report((fails, lines): (Vec<String>, Vec<String>), what: &str) {
    for l in &lines {
        println!("{l}");
    }
    println!("{what}: {} of {} runs failed", fails.len(), lines.len());
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// Task H's channel on `seed`.
fn task_h(seed: u64) {
    let mut recs: Vec<Rec> = Vec::new();
    let mut jobs = Vec::new();
    for (m, esn0) in [(Mod::Psk8, 20.0), (Mod::Qpsk, 16.0)] {
        for drift in [0.0, 1.0] {
            let c = Case {
                echo: 0.1,
                fd: 0.5,
                drift,
                ..Case::new(m, 2400.0, esn0, 10.0, seed)
            };
            let i = recs.len();
            recs.push((build(&c), Box::new(move |k| c.truth(k)), m));
            let plls: &[PllSpeed] = if drift == 0.0 {
                &PllSpeed::ALL
            } else {
                &[PllSpeed::Medium, PllSpeed::Fast, PllSpeed::Hard]
            };
            for &pll in plls {
                for eq in [false, true] {
                    let name = format!("task H {} {esn0} dB drift {drift} seed {seed}", m.name());
                    let bound = if drift == 0.0 && !eq {
                        limit(pll)
                    } else {
                        10.0
                    };
                    jobs.push((name, i, pll, eq, bound, 2400, None));
                }
            }
        }
    }
    report(check(&recs, &jobs), &format!("task H seed {seed}"));
}

/// Deeper fading on `seed`: Rayleigh one path (Doppler 1 / 2 Hz) and QSB 10 Hz off.
fn deep(seed: u64) {
    let mut recs: Vec<Rec> = Vec::new();
    let mut names = Vec::new();
    for fd in [1.0, 2.0] {
        let c = Case {
            fd,
            ..Case::new(Mod::Psk8, 2400.0, 20.0, 20.0, seed)
        };
        recs.push((build(&c), Box::new(move |k| c.truth(k)), Mod::Psk8));
        names.push(format!("rayleigh 8-PSK fd {fd} 20 dB seed {seed}"));
    }
    for (depth, period) in [(20.0, 2.0), (30.0, 4.0)] {
        let g = G {
            m: Mod::Psk8,
            br: 2400.0,
            esn0: 20.0,
            secs: 20.0,
            seed,
        };
        recs.push((
            g.build(qsb_gain(depth, period), |_| 10.0),
            Box::new(|_| FC + 10.0),
            Mod::Psk8,
        ));
        names.push(format!(
            "qsb 8-PSK depth {depth} period {period} 20 dB seed {seed}"
        ));
    }
    let mut jobs = Vec::new();
    for (i, name) in names.iter().enumerate() {
        for pll in [PllSpeed::Medium, PllSpeed::Hard] {
            for eq in [false, true] {
                let bound = if pll == PllSpeed::Medium { 6.0 } else { 10.0 };
                jobs.push((name.clone(), i, pll, eq, bound, 5 * 2400, Some(8.0)));
            }
        }
    }
    report(check(&recs, &jobs), &format!("deep fading seed {seed}"));
}

#[test]
fn slow_p12t4_task_h_seed_221() {
    task_h(221);
}

#[test]
fn slow_p12t4_task_h_seed_222() {
    task_h(222);
}

#[test]
fn slow_p12t4_task_h_seed_223() {
    task_h(223);
}

#[test]
fn slow_p12t4_deep_fading_seed_224() {
    deep(224);
}

#[test]
fn slow_p12t4_deep_fading_seed_225() {
    deep(225);
}

#[test]
fn slow_p12t4_deep_fading_seed_226() {
    deep(226);
}
