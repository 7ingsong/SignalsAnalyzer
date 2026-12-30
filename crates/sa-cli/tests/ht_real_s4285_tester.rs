//! Tester, task H (P-12) on a real STANAG 4285 HF record (8-PSK, 2400 Bd, carrier
//! ≈ 1817.4 Hz, 8 kHz real, MER 5…9 dB): the paths the developer's `real_s4285.rs` does not
//! cover — the equalizer on at every speed, NonStop and Run segments at every speed, a chain
//! of restarts each from the carrier the previous run left (as Break / the end of a run puts
//! it into the Carrier field), and an entered carrier range with the AFC off.
//!
//! The recording is not in the repository: set `SA_TEST_S4285` to its path and run
//! `cargo test -p sa-cli --release --test ht_real_s4285_tester -- --ignored --nocapture`.
//! Without the variable every test prints "skipped" and passes.
//!
//! BUG found with them (P-12, limits 3 Hz Slow / Medium, 6 Hz Fast / Hard after 2400
//! symbols): whenever the AFC takes no line (`afc_offset_hz` None), Fast and Hard run their
//! full-width, full-gain acquisition for up to 16 384 symbols and wander far off. On
//! 300…320 s from an entered carrier of 1815.6, 1816.2, 1816.8, 1817.4 (the true carrier),
//! 1817.8, 1818.4 or 1819.0 Hz the AFC abstains and Fast is 67.2 Hz, Hard 44.9 Hz off (the
//! same as main); from 1815.4, 1816.0, 1816.6, 1817.0 … the AFC takes a line and they stay
//! within 1.2 / 2.2 Hz. A restart from the carrier a run left in the field (the chain test)
//! and Run segments at 100 s and 250 s hit this too (Fast up to 83.6 Hz, Hard 133 Hz with
//! the equalizer). Only `windows_with_the_equalizer_hold_the_carrier` passed then. The P-12
//! PLL follow-up (the S/N-scheduled acquisition gain without an AFC line, the re-check of a
//! long unlock) brought the Run segments within the limits except 100 s without the
//! equalizer (`non_stop_and_segments_at_every_speed` bounds those rows by the new values).

use sa_analysis::phaseplane::{self, ConstellationKind, DemodParams, DemodResult, PllSpeed};
use sa_core::{Selection, Signal};
use sa_io::wav::{ChannelSelection, WavFile};

const FC: f64 = 1817.38;
const BR: f64 = 2399.952;

/// Seconds `t0…t1` of the record (None: no record).
fn load(t0: f64, t1: f64) -> Option<Signal> {
    let Some(path) = std::env::var_os("SA_TEST_S4285") else {
        println!("skipped: set SA_TEST_S4285");
        return None;
    };
    let Ok(w) = WavFile::open(&path) else {
        println!("skipped: set SA_TEST_S4285 (the file cannot be opened)");
        return None;
    };
    let sr = f64::from(w.format().sample_rate);
    let x = w
        .read_range(
            ChannelSelection::Single(0),
            (t0 * sr) as u64,
            ((t1 - t0) * sr) as u64,
        )
        .expect("read");
    Some(Signal::new(x, sr, "s4285"))
}

fn params(pll: PllSpeed, fc: f64) -> DemodParams {
    DemodParams {
        carrier: fc,
        br: BR,
        n_ary: 8,
        kind: ConstellationKind::Psk,
        rrc: Some(0.35),
        pll,
        ..DemodParams::default()
    }
}

fn limit(pll: PllSpeed) -> f64 {
    match pll {
        PllSpeed::Slow | PllSpeed::Medium => 3.0,
        PllSpeed::Fast | PllSpeed::Hard => 6.0,
    }
}

/// Largest distance from `FC` after the first 2400 symbols of each pass.
fn dev(r: &DemodResult) -> f64 {
    r.track
        .iter()
        .filter(|t| {
            r.pass_starts
                .iter()
                .rev()
                .find(|&&s| s <= t.symbol)
                .map_or(t.symbol >= 2400, |&s| t.symbol >= s + 2400)
        })
        .map(|t| (t.carrier_hz - FC).abs())
        .fold(0.0, f64::max)
}

/// Checks a run: the deviation and the final carrier within the speed's limit.
fn check(fails: &mut Vec<String>, tag: &str, pll: PllSpeed, r: &DemodResult) {
    let (d, fin) = (dev(r), r.stats.final_carrier_hz);
    println!(
        "{tag} {:<6}: dev {d:6.2}, final {fin:8.2}, MER {:5.2}, AFC {:?}, locked {}",
        pll.name(),
        r.stats.mer_db,
        r.stats.afc_offset_hz,
        r.stats.carrier_locked
    );
    if d > limit(pll) || (fin - FC).abs() > limit(pll) {
        fails.push(format!("{tag} {}: dev {d:.2}, final {fin:.2}", pll.name()));
    }
}

fn sel(sig: &Signal, t0: f64, a: f64, b: f64) -> Selection {
    let sr = sig.info.sample_rate;
    Selection::default().with_time(((a - t0) * sr) as usize, ((b - t0) * sr) as usize)
}

/// The windows of `carrier_holds_at_every_speed` (300:305 … 300:400, 200:210, from 1817 Hz)
/// with the adaptive equalizer on, every speed.
#[test]
#[ignore = "needs SA_TEST_S4285 (a local recording)"]
fn windows_with_the_equalizer_hold_the_carrier() {
    let Some(all) = load(200.0, 400.0) else {
        return;
    };
    let mut windows: Vec<(f64, f64)> = (1..=20).map(|k| (300.0, 300.0 + 5.0 * k as f64)).collect();
    windows.push((200.0, 210.0));
    let mut fails = Vec::new();
    for (a, b) in windows {
        for pll in PllSpeed::ALL {
            let mut p = params(pll, 1817.0);
            p.eq.enabled = true;
            let r = phaseplane::demodulate(&all, &sel(&all, 200.0, a, b), &p, &sa_dsp::no_progress)
                .expect("demod");
            check(&mut fails, &format!("eq {a}:{b}"), pll, &r);
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// NonStop (3 passes over 200…260 s) with and without AutoReset, and Run segments of 20 s at
/// 100, 250, 400 and 500 s, from 1816.7 Hz, every speed, with and without the equalizer.
#[test]
#[ignore = "needs SA_TEST_S4285 (a local recording)"]
fn non_stop_and_segments_at_every_speed() {
    let Some(all) = load(0.0, 600.0) else {
        return;
    };
    let mut fails = Vec::new();
    for eq in [false, true] {
        for pll in PllSpeed::ALL {
            for auto_reset in [true, false] {
                let mut p = params(pll, 1816.7);
                p.eq.enabled = eq;
                p.passes = 3;
                p.non_stop = auto_reset;
                let r = phaseplane::demodulate(
                    &all,
                    &sel(&all, 0.0, 200.0, 260.0),
                    &p,
                    &sa_dsp::no_progress,
                )
                .expect("demod");
                check(
                    &mut fails,
                    &format!("eq {eq} NonStop ×3 AutoReset {auto_reset}"),
                    pll,
                    &r,
                );
            }
            for a in [100.0, 250.0, 400.0, 500.0] {
                let mut p = params(pll, 1816.7);
                p.eq.enabled = eq;
                let r = phaseplane::demodulate(
                    &all,
                    &sel(&all, 0.0, a, a + 20.0),
                    &p,
                    &sa_dsp::no_progress,
                )
                .expect("demod");
                // The MER 2.5 segments (100, 250 s) take no AFC line. Task H bounded Fast /
                // Hard there by main's deviation (94c96d9: 100 s 69.65 / 53.73 Hz, 250 s
                // 82.10 / 90.14 Hz without and 83.62 / 133.25 Hz with the equalizer) and
                // Medium at 250 s by main's 3.25 / 5.46 Hz. With the P-12 PLL follow-up
                // (8189c70) they measure 24.30 / 22.20 Hz (100 s), 1.47 / 3.20 Hz (250 s)
                // without and 5.38 / 3.80 Hz with the equalizer, Medium 0.39 / 0.71 Hz: only
                // 100 s without the equalizer and Fast with it at 250 s (close to its 6 Hz)
                // keep a bound of their own, about 25 % over the measured value; the other
                // rows take the speed's limit (below).
                let bound = match (eq, a as u32, pll) {
                    (false, 100, PllSpeed::Fast) => Some(30.0),
                    (false, 100, PllSpeed::Hard) => Some(28.0),
                    (true, 250, PllSpeed::Fast) => Some(7.0),
                    // The re-check's tone test made scale-free (tester's residual-carrier
                    // finding): at symbol 1284 it now takes the AFC's line at 1817.32 Hz
                    // (the old test read that PSK line as a tone and kept no line), and Hard
                    // then swings to 7.49 Hz off in the fade at 262…265 s (3.80 Hz without
                    // the line; main 133.25 Hz).
                    (true, 250, PllSpeed::Hard) => Some(9.5),
                    _ => None,
                };
                if let Some(lim) = bound {
                    let (d, fin) = (dev(&r), r.stats.final_carrier_hz);
                    println!(
                        "eq {eq} segment {a} {pll:?}: dev {d:.2} (bound {lim}), final {fin:.2}"
                    );
                    if d > lim {
                        fails.push(format!(
                            "eq {eq} segment {a} {pll:?}: dev {d:.2} > {lim:.2}"
                        ));
                    }
                    continue;
                }
                check(
                    &mut fails,
                    &format!("eq {eq} segment {a}…{}", a + 20.0),
                    pll,
                    &r,
                );
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// A chain of restarts on 300…320 s, as in the window: Quick from 1816.7 Hz, then Medium,
/// Hard, Slow, Medium, Quick, each from the final carrier of the run before (reported against
/// an old build: Medium after a restart locked 20 Hz low).
#[test]
#[ignore = "needs SA_TEST_S4285 (a local recording)"]
fn restart_chain_from_the_tracked_carrier() {
    let Some(all) = load(300.0, 320.0) else {
        return;
    };
    let mut fails = Vec::new();
    for eq in [false, true] {
        let mut fc = 1816.7;
        for pll in [
            PllSpeed::Fast,
            PllSpeed::Medium,
            PllSpeed::Hard,
            PllSpeed::Slow,
            PllSpeed::Medium,
            PllSpeed::Fast,
        ] {
            let mut p = params(pll, fc);
            p.eq.enabled = eq;
            let r = phaseplane::demodulate(&all, &Selection::default(), &p, &sa_dsp::no_progress)
                .expect("demod");
            check(&mut fails, &format!("eq {eq} chain from {fc:.2}"), pll, &r);
            fc = r.stats.final_carrier_hz;
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// An entered carrier range (20 and 60 Hz) with the AFC off, from 1816.7 and 1821 Hz, on
/// 300…320 s: every speed within its limit after 2400 symbols (Slow, a 5 Hz loop, only from
/// 1816.7 Hz). Fails for Hard (20…45 Hz off; main 21…61 Hz and up to 45 Hz at the end) and
/// Fast from 1821 Hz (7 Hz; main 14 Hz): P-12 keeps the full gain on through the
/// acquisition window with the AFC off and an entered range "until the first lock", which on
/// this never-locking record is the whole window.
#[test]
#[ignore = "needs SA_TEST_S4285 (a local recording)"]
fn entered_range_with_the_afc_off_holds_the_carrier() {
    let Some(all) = load(300.0, 320.0) else {
        return;
    };
    let mut fails = Vec::new();
    for range in [20.0, 60.0] {
        for fc in [1816.7, 1821.0] {
            for pll in PllSpeed::ALL {
                if pll == PllSpeed::Slow && fc > 1817.0 {
                    continue;
                }
                let mut p = params(pll, fc);
                p.afc = false;
                p.carrier_range = range;
                let r =
                    phaseplane::demodulate(&all, &Selection::default(), &p, &sa_dsp::no_progress)
                        .expect("demod");
                // Task H decision: AFC off → full-gain acquisition for Fast / Hard, a documented
                // limitation (CHANGELOG); they are bounded by main's deviation (94c96d9) plus
                // 10 % + 1 Hz, Slow / Medium keep the normal bound.
                let main = match (range as u32, fc == 1821.0, pll) {
                    (20, false, PllSpeed::Fast) => Some(19.32),
                    (20, false, PllSpeed::Hard) => Some(20.69),
                    (20, true, PllSpeed::Fast) => Some(14.05),
                    (20, true, PllSpeed::Hard) => Some(23.62),
                    (60, false, PllSpeed::Fast) => Some(35.93),
                    (60, false, PllSpeed::Hard) => Some(60.71),
                    (60, true, PllSpeed::Fast) => Some(14.05),
                    (60, true, PllSpeed::Hard) => Some(54.00),
                    _ => None,
                };
                if let Some(main) = main {
                    let (d, lim) = (dev(&r), main * 1.1 + 1.0);
                    println!("AFC off range {range} from {fc} {pll:?}: dev {d:.2} (main {main})");
                    if d > lim {
                        fails.push(format!(
                            "AFC off range {range} from {fc} {pll:?}: dev {d:.2} > {lim:.2} (main {main})"
                        ));
                    }
                    continue;
                }
                check(
                    &mut fails,
                    &format!("AFC off range {range} from {fc}"),
                    pll,
                    &r,
                );
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// An entered carrier within ±2 Hz of the truth (1815.4…1819.4 Hz in 0.2 Hz steps, as a
/// restart from the carrier a previous run left in the field), 300…320 s, every speed.
#[test]
#[ignore = "needs SA_TEST_S4285 (a local recording)"]
fn entered_carrier_near_the_truth_holds_the_carrier() {
    let Some(all) = load(300.0, 320.0) else {
        return;
    };
    let mut fails = Vec::new();
    for k in 0..=20 {
        let fc = 1815.4 + 0.2 * f64::from(k);
        for pll in PllSpeed::ALL {
            let r = phaseplane::demodulate(
                &all,
                &Selection::default(),
                &params(pll, fc),
                &sa_dsp::no_progress,
            )
            .expect("demod");
            check(&mut fails, &format!("from {fc:.1}"), pll, &r);
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}
