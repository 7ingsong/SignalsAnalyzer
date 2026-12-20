//! Local acceptance checks of the PhasePlane carrier (GitHub #27) on a real recording of a
//! STANAG 4285 HF modem (8-PSK, 2400 Bd, carrier ≈ 1817.4 Hz, 8 kHz real, HF multipath).
//!
//! The recording is not in the repository. Set the environment variable `SA_TEST_S4285` to
//! the path of such a WAV file and run
//! `cargo test -p sa-cli --release --test real_s4285 -- --ignored --nocapture`.
//! Without the variable (or with a missing file) every test prints
//! "skipped: set SA_TEST_S4285" and passes; they are `#[ignore]`d so the regular suites never
//! run them.

use sa_analysis::isd::{IsdParams, IsdSession};
use sa_analysis::phaseplane::{
    self, ConstellationKind, DemodParams, DemodResult, PLL_ACQ_WINDOW, PLL_CAP_BLEND, PllSpeed,
};
use sa_core::{Selection, Signal};
use sa_io::wav::{ChannelSelection, WavFile};

const FC: f64 = 1817.38;
const BR: f64 = 2399.952;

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
    let a = (t0 * sr) as u64;
    let n = ((t1 - t0) * sr) as u64;
    let x = w
        .read_range(ChannelSelection::Single(0), a, n)
        .expect("read");
    Some(Signal::new(x, sr, "s4285"))
}

fn params(pll: PllSpeed) -> DemodParams {
    DemodParams {
        carrier: FC,
        br: BR,
        n_ary: 8,
        kind: ConstellationKind::Psk,
        rrc: Some(0.35),
        pll,
        ..DemodParams::default()
    }
}

fn demod(s: &Signal, p: &DemodParams) -> DemodResult {
    phaseplane::demodulate(s, &Selection::default(), p, &sa_dsp::no_progress).expect("demod")
}

/// Allowed largest distance of the tracked carrier from 1817.38 Hz for a speed (task H,
/// P-12: 3 Hz for Slow / Medium, 6 Hz for Fast / Hard). Before #27 Fast and Hard were 96 and
/// 384 Hz loops and Hard ran to the carrier range; before task H their frequency integrators
/// random-walked on the wrong decisions of this low-MER record (Fast up to 67 Hz off, Hard
/// 45 Hz; the bounds were 25 and 100 Hz).
fn allowed_dev(pll: PllSpeed) -> f64 {
    match pll {
        PllSpeed::Slow | PllSpeed::Medium => 3.0,
        PllSpeed::Fast | PllSpeed::Hard => 6.0,
    }
}

/// Largest distance of the tracked carrier from `FC` after the first `skip` symbols.
fn max_dev(r: &DemodResult, skip: usize) -> f64 {
    r.track
        .iter()
        .filter(|t| t.symbol >= skip)
        .map(|t| (t.carrier_hz - FC).abs())
        .fold(0.0, f64::max)
}

fn br_range(r: &DemodResult, skip: usize) -> (f64, f64) {
    r.track
        .iter()
        .filter(|t| t.symbol >= skip)
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), t| {
            (a.min(t.br), b.max(t.br))
        })
}

fn report(tag: &str, r: &DemodResult) {
    let st = &r.stats;
    let (b0, b1) = br_range(r, 2000);
    println!(
        "{tag}: AFC {:?}, final Fc {:.2}, max dev {:.2} Hz, Br {:.3}…{:.3}, MER {:.2} dB, \
         lock {:.2} ({}), clock {}",
        st.afc_offset_hz,
        st.final_carrier_hz,
        max_dev(r, 2000),
        b0,
        b1,
        st.mer_db,
        st.carrier_lock,
        st.carrier_locked,
        st.clock_locked
    );
}

/// A good 10 s stretch (205…215 s): every PLL speed keeps the carrier within a few Hz of
/// 1817.4 Hz; with the adaptive equalizer (our counterpart of SA's corrected signal) the
/// carrier locks with clean 8-PSK clusters.
#[test]
#[ignore = "needs SA_TEST_S4285 (a local recording)"]
fn good_stretch_keeps_the_carrier_and_locks_with_the_equalizer() {
    let Some(s) = load(205.0, 215.0) else {
        return;
    };
    let mut fails = Vec::new();
    for pll in PllSpeed::ALL {
        for eq in [false, true] {
            let mut p = params(pll);
            p.eq.enabled = eq;
            let r = demod(&s, &p);
            let tag = format!("{} eq {eq}", pll.name());
            report(&tag, &r);
            let st = &r.stats;
            let dev = max_dev(&r, 2000);
            if dev > allowed_dev(pll) {
                fails.push(format!("{tag}: carrier dev {dev:.2}"));
            }
            if eq && pll != PllSpeed::Slow && !(st.carrier_locked && st.mer_db >= 10.0) {
                fails.push(format!("{tag}: not locked (MER {:.2})", st.mer_db));
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// The same stretch through the ISD corrector X^8 (Corr-ON): the carrier stays near
/// 1817.4 Hz with Medium, Fast and Hard.
#[test]
#[ignore = "needs SA_TEST_S4285 (a local recording)"]
fn good_stretch_with_the_isd_corrector_keeps_the_carrier() {
    let Some(s) = load(205.0, 215.0) else {
        return;
    };
    let ip = IsdParams {
        carrier: FC,
        br: BR,
        am: false,
        xn: true,
        degree: 8,
        n_ary: 8,
        kind: ConstellationKind::Psk,
        rrc: Some(0.35),
        ..IsdParams::default()
    };
    let mut ses =
        IsdSession::new(&s, &Selection::default(), &ip, &sa_dsp::no_progress).expect("isd");
    for _ in 0..3 {
        ses.step();
    }
    let mut fails = Vec::new();
    for pll in [PllSpeed::Medium, PllSpeed::Fast, PllSpeed::Hard] {
        let r = ses
            .demodulate_corrected(&params(pll), &sa_dsp::no_progress, &mut |_| {})
            .expect("demod");
        let tag = format!("ISD X^8 {}", pll.name());
        report(&tag, &r);
        let dev = max_dev(&r, 2000);
        if dev > allowed_dev(pll) {
            fails.push(format!("{tag}: carrier dev {dev:.2}"));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// 10 minutes (0…600 s, fades and weak stretches): the AFC keeps the entered carrier (it
/// finds no line on the first 512 symbols) and the carrier PLL stays near it. Without the
/// equalizer the record never locks (MER ≈ 6 dB, ISI). Fast keeps its full pull-in width for
/// the acquisition window (16 384 symbols, 6.8 s) and wanders up to about 90 Hz meanwhile
/// (Hard 40 Hz); then it goes back to the entered carrier, narrows to 50 Hz, and with its
/// integral gain capped on the unreliable decisions (task H) it stays within 1.7 Hz (Hard
/// 2.6 Hz, Medium 0.5 Hz; before task H 10 / 45 / 8 Hz). With an entered carrier range
/// (the carrier is known) Fast skips the wide acquisition: within 11.4 Hz at 20 Hz and
/// 11.6 Hz at 60 Hz over the whole record (30.3 Hz before task H). Before #27 Fast ended at
/// 2035 Hz and Medium at 1985 Hz.
#[test]
#[ignore = "needs SA_TEST_S4285 (a local recording)"]
fn ten_minutes_stay_near_the_carrier() {
    let Some(s) = load(0.0, 600.0) else {
        return;
    };
    let mut fails = Vec::new();
    let acq = PLL_ACQ_WINDOW + PLL_CAP_BLEND;
    // (speed, equalizer, carrier range (0 = auto), largest deviation after the acquisition,
    // over all, final)
    for (pll, eq, range, after, all, fin_max) in [
        (PllSpeed::Medium, false, 0.0, 3.0, 4.0, 3.0),
        (PllSpeed::Fast, false, 0.0, 6.0, 100.0, 6.0),
        (PllSpeed::Hard, false, 0.0, 6.0, 50.0, 6.0),
        (PllSpeed::Hard, true, 0.0, 6.0, 35.0, 6.0),
        (PllSpeed::Fast, false, 20.0, 6.0, 13.0, 6.0),
        (PllSpeed::Fast, false, 60.0, 6.0, 15.0, 6.0),
        (PllSpeed::Hard, false, 60.0, 6.0, 35.0, 6.0),
    ] {
        let mut p = params(pll);
        p.eq.enabled = eq;
        p.carrier_range = range;
        let r = demod(&s, &p);
        let tag = format!("0-600 s {} eq {eq} range {range}", pll.name());
        report(&tag, &r);
        let st = &r.stats;
        if st.afc_offset_hz.is_some_and(|d| d.abs() > 3.0) {
            fails.push(format!("{tag}: AFC {:?}", st.afc_offset_hz));
        }
        let (d_all, d_after) = (max_dev(&r, 0), max_dev(&r, acq));
        let fin = (st.final_carrier_hz - FC).abs();
        println!("{tag}: dev after the acquisition {d_after:.2} Hz, over all {d_all:.2} Hz");
        if d_after > after || d_all > all || fin > fin_max {
            fails.push(format!(
                "{tag}: carrier dev {d_after:.2} / {d_all:.2}, final {:.2}",
                st.final_carrier_hz
            ));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// NonStop over a minute (200…260 s, 3 passes, the loops reset every pass): the carrier
/// starts at the entered value every pass and stays near it.
#[test]
#[ignore = "needs SA_TEST_S4285 (a local recording)"]
fn non_stop_passes_stay_near_the_carrier() {
    let Some(s) = load(200.0, 260.0) else {
        return;
    };
    let mut fails = Vec::new();
    for pll in [PllSpeed::Medium, PllSpeed::Fast] {
        let mut p = params(pll);
        p.passes = 3;
        p.non_stop = true;
        let r = demod(&s, &p);
        let tag = format!("NonStop ×3 {}", pll.name());
        report(&tag, &r);
        let dev = max_dev(&r, 0);
        if dev > allowed_dev(pll) {
            fails.push(format!("{tag}: carrier dev {dev:.2}"));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// Task H (P-12): the carrier stays on the carrier at every PLL speed. Windows 300:305 …
/// 300:400 (5 s steps) and 200:210 demodulated from an entered carrier of 1817 Hz: after the
/// acquisition (the first 2400 symbols) the tracked carrier stays within 3 Hz of the truth with
/// Slow / Medium and within 6 Hz with Fast / Hard, and so does the final carrier.
#[test]
#[ignore = "needs SA_TEST_S4285 (a local recording)"]
fn carrier_holds_at_every_speed() {
    let Some(all) = load(200.0, 400.0) else {
        return;
    };
    let sr = all.info.sample_rate;
    let sel = |a: f64, b: f64| {
        Selection::default().with_time(((a - 200.0) * sr) as usize, ((b - 200.0) * sr) as usize)
    };
    let mut windows: Vec<(f64, f64)> = (1..=20).map(|k| (300.0, 300.0 + 5.0 * k as f64)).collect();
    windows.push((200.0, 210.0));
    let mut fails = Vec::new();
    println!("window      speed   final Fc  max dev  MER");
    for &(a, b) in &windows {
        let sl = sel(a, b);
        for pll in PllSpeed::ALL {
            let mut p = params(pll);
            p.carrier = 1817.0;
            let r = phaseplane::demodulate(&all, &sl, &p, &sa_dsp::no_progress).expect("demod");
            let lim = match pll {
                PllSpeed::Slow | PllSpeed::Medium => 3.0,
                PllSpeed::Fast | PllSpeed::Hard => 6.0,
            };
            let dev = max_dev(&r, 2400);
            let fin = r.stats.final_carrier_hz;
            println!(
                "{a:.0}:{b:<7.0} {:<7} {fin:8.2} {dev:8.2} {:5.2} AFC {:?}",
                pll.name(),
                r.stats.mer_db,
                r.stats.afc_offset_hz
            );
            if dev > lim || (fin - FC).abs() > lim {
                fails.push(format!(
                    "{a}:{b} {}: final {fin:.2}, dev {dev:.2}",
                    pll.name()
                ));
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// Task H (P-12): the restart paths. A Run segment (V markers on 300…320 s) and NonStop with
/// AutoReset (two passes, the loops and the AFC reset at the start of the second) from an
/// entered carrier of 1816.7 Hz: every pass starts from the AFC's carrier and stays within the
/// speed's limit after its first 2400 symbols (before task H a false lock about 200 Hz low was
/// seen on such a run; Medium also locked about 20 Hz low after a restart).
#[test]
#[ignore = "needs SA_TEST_S4285 (a local recording)"]
fn restarts_hold_the_carrier() {
    let Some(all) = load(290.0, 330.0) else {
        return;
    };
    let sr = all.info.sample_rate;
    let seg = Selection::default().with_time((10.0 * sr) as usize, (30.0 * sr) as usize);
    let mut fails = Vec::new();
    for pll in PllSpeed::ALL {
        for non_stop in [false, true] {
            let mut p = params(pll);
            p.carrier = 1816.7;
            if non_stop {
                p.passes = 2;
                p.non_stop = true;
            }
            let r = phaseplane::demodulate(&all, &seg, &p, &sa_dsp::no_progress).expect("demod");
            let lim = match pll {
                PllSpeed::Slow | PllSpeed::Medium => 3.0,
                PllSpeed::Fast | PllSpeed::Hard => 6.0,
            };
            // Each pass after its first 2400 symbols.
            let starts: Vec<usize> = r.pass_starts.clone();
            let dev = r
                .track
                .iter()
                .filter(|t| {
                    starts
                        .iter()
                        .rev()
                        .find(|&&s| s <= t.symbol)
                        .is_some_and(|&s| t.symbol >= s + 2400)
                })
                .map(|t| (t.carrier_hz - FC).abs())
                .fold(0.0, f64::max);
            let tag = format!("segment {} NonStop {non_stop}", pll.name());
            report(&tag, &r);
            println!("{tag}: dev after each pass's acquisition {dev:.2} Hz");
            if dev > lim || (r.stats.final_carrier_hz - FC).abs() > lim {
                fails.push(format!(
                    "{tag}: dev {dev:.2}, final {:.2}",
                    r.stats.final_carrier_hz
                ));
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// P-13 / P-11: the tracked BR holds still. Windows 100:200 and 300:400 (MER 7…9 dB without
/// the equalizer) from the entered 2400 Bd, with and without the equalizer: from 10 s on the
/// tracked Br stays within ±0.15 Hz (Slow without the equalizer), ±0.35 Hz (Slow with it,
/// whose loop keeps the design integral gain), ±0.25 Hz (Medium) of its mean, Fast within
/// ±0.3 Hz and Hard within ±0.5 Hz with the equalizer (measured ±0.05…0.12, ±0.13…0.27,
/// ±0.12…0.21, ±0.18…0.19, ±0.31 Hz). Without the equalizer the loops of Fast and Hard
/// slip at times (MER 7 dB, ISI): printed, Fast held to ±1 Hz (measured 0.6), Hard not
/// checked (up to ±10 Hz). Shown as the clock loop's integrator with the design gain the BR
/// wandered ±0.7…1 / ±1.2…2.5 / ±1.9…5 / ±4…20 Hz (SA stays within about ±0.1 Hz).
///
/// Slow's MER: without the equalizer its narrowed integral gain raised it (100:200 6.84 →
/// 9.01 dB, 300:400 7.82 → 7.95 dB; held to the old value − 0.5 dB); with the equalizer the
/// loop is the old one (11.49, 13.18 dB, held to them).
#[test]
#[ignore = "needs SA_TEST_S4285 (a local recording)"]
fn tracked_br_holds_still() {
    let Some(all) = load(100.0, 400.0) else {
        return;
    };
    let sr = all.info.sample_rate;
    let mut fails = Vec::new();
    println!("window   speed   eq     mean Br   ±Hz    MER");
    for (a, b) in [(100.0, 200.0), (300.0, 400.0)] {
        let sel = Selection::default()
            .with_time(((a - 100.0) * sr) as usize, ((b - 100.0) * sr) as usize);
        for pll in PllSpeed::ALL {
            for eq in [false, true] {
                let mut p = params(pll);
                p.carrier = 1817.0;
                p.br = 2400.0;
                p.eq.enabled = eq;
                let r =
                    phaseplane::demodulate(&all, &sel, &p, &sa_dsp::no_progress).expect("demod");
                // The running points from 10 s on (the last one is the statistics' mean).
                let pts: Vec<f64> = r.track[..r.track.len() - 1]
                    .iter()
                    .filter(|t| t.symbol >= 24_000)
                    .map(|t| t.br)
                    .collect();
                let mean = pts.iter().sum::<f64>() / pts.len() as f64;
                let dev = pts.iter().map(|b| (b - mean).abs()).fold(0.0, f64::max);
                let lim = match pll {
                    PllSpeed::Slow if eq => 0.35,
                    PllSpeed::Slow => 0.15,
                    PllSpeed::Medium => 0.25,
                    PllSpeed::Fast if eq => 0.3,
                    PllSpeed::Fast => 1.0,
                    PllSpeed::Hard if eq => 0.5,
                    PllSpeed::Hard => f64::INFINITY,
                };
                println!(
                    "{a:.0}:{b:<4.0} {:<7} {eq:<5} {mean:9.3} {dev:6.3} {:6.2}",
                    pll.name(),
                    r.stats.mer_db
                );
                if dev > lim || (lim.is_finite() && (mean - 2399.98).abs() > 0.1) {
                    fails.push(format!(
                        "{a}:{b} {} eq {eq}: mean {mean:.3}, ±{dev:.3}",
                        pll.name()
                    ));
                }
                // Slow's MER before P-13 in this window.
                let old_mer = match (a as u32, eq) {
                    (100, false) => 6.84,
                    (100, true) => 11.49,
                    (300, false) => 7.82,
                    _ => 13.18,
                };
                let mer = r.stats.mer_db;
                let mer_ok = if eq {
                    (mer - old_mer).abs() < 0.01
                } else {
                    mer >= old_mer - 0.5
                };
                if pll == PllSpeed::Slow && !mer_ok {
                    fails.push(format!(
                        "{a}:{b} Slow eq {eq}: MER {mer:.2} (was {old_mer})"
                    ));
                }
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}
