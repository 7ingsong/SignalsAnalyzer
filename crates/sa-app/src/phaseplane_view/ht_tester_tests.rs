//! Tester, task H (P-12): the carrier PLL holds the carrier on every path of the drawn
//! PhasePlane window. A low-MER 8-PSK record (2400 Bd, 8 kHz I/Q, two paths 1 ms apart with
//! Rayleigh fading, Doppler 0.5 Hz, MER ≈ 7…9 dB), entered carrier 0.7 Hz low (as 1816.7 Hz
//! for the S4285 record's 1817.4 Hz): Quick with a Break mid-run (the tracked carrier goes
//! into the Carrier field), Start again with every speed from that carrier, NonStop with and
//! without AutoReset, Run segment, and the corrector's Reset followed by Start. On every path
//! the tracked carrier stays within 3 Hz (Slow / Medium) or 6 Hz (Quick / Hard) of the truth
//! after each pass's first 2400 symbols, the Carrier field after a run too, and no run sits
//! on a false lock (±20 Hz, ±Br/M = 300 Hz, 200 Hz). Reported against an old build: "Medium
//! after a restart locks 20 Hz low; Run segment / NonStop from 1816.7 locks 200 Hz low".
//! The jobs run at once in the test, as the app would.
//!
//! `every_path_of_the_window_holds_the_carrier` checks Slow / Medium after 2400 symbols, Quick
//! / Hard after the acquisition window, the Carrier field and false locks (passes);
//! `quick_and_hard_hold_the_carrier_after_2400_symbols_on_every_path` is P-12's 2400-symbol
//! check for Quick / Hard (it used to fail: with no lock and no AFC line their acquisition
//! kept the full width and gain for up to 16 384 symbols and wandered 10…45 Hz on seeds 2 and
//! 3, also on Run segment; it passes since the acquisition with the AFC on but without a line
//! follows the running S/N, `SymbolSync::carrier_ki`).

use super::*;
use crate::ui_kit::harness::Harness;
use sa_core::Samples;

const SR: f64 = 8000.0;
const BR: f64 = 2400.0;
const FC: f64 = 1800.0;

/// Sum-of-sinusoids Rayleigh fading gain (unit mean power), Doppler spread `fd` Hz.
fn fader(rng: &mut sa_gen::Rng, fd: f64) -> Vec<(f64, f64)> {
    (0..16)
        .map(|_| {
            let a = std::f64::consts::TAU * rng.uniform();
            (
                std::f64::consts::TAU * fd * a.cos(),
                std::f64::consts::TAU * rng.uniform(),
            )
        })
        .collect()
}

fn gain(w: &[(f64, f64)], t: f64) -> Complex32 {
    let (mut re, mut im) = (0.0, 0.0);
    for &(om, ph) in w {
        let (s, c) = (om * t + ph).sin_cos();
        re += c;
        im += s;
    }
    let n = (w.len() as f64).sqrt();
    Complex32::new((re / n) as f32, (im / n) as f32)
}

/// 8-PSK RRC 0.35 at `FC`, Es/N0 20 dB at the input, the second path −10 dB and 1 ms later,
/// both fading (as `sa-analysis/tests/h_carrier_hold.rs`).
fn record(secs: f64, seed: u64) -> sa_core::Signal {
    let len = (secs * SR) as usize;
    let x = sa_gen::shaped(&sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Psk8,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: FC,
        baud: BR,
        len,
        amp: 1.0,
        complex: true,
        seed,
    });
    let Samples::Complex(x) = x else {
        unreachable!()
    };
    let mut rng = sa_gen::Rng::new(seed ^ 0x5eed_fade);
    let (f1, f2) = (fader(&mut rng, 0.5), fader(&mut rng, 0.5));
    let d = (1e-3 * SR) as usize;
    let a2 = 0.1f32.sqrt();
    let y: Vec<Complex32> = (0..len)
        .map(|i| {
            let t = i as f64 / SR;
            let e = if i >= d {
                x[i - d]
            } else {
                Complex32::new(0.0, 0.0)
            };
            x[i] * gain(&f1, t) + e * gain(&f2, t) * a2
        })
        .collect();
    let snr = 20.0 - 10.0 * (SR / BR).log10();
    let y = sa_gen::add_awgn(&Samples::from(y), snr, seed.wrapping_add(77));
    sa_core::Signal::new(y, SR, "ht")
}

fn win(fc: f64) -> PhasePlaneWin {
    let mut sh = Shared::default();
    sh.set_br(BR);
    sh.set_sc(fc);
    let mut w = PhasePlaneWin::new(
        9,
        DocId(1),
        "ht".into(),
        Selection::default(),
        &SignalParams::default(),
        &sh,
        0.0,
    );
    w.single_run_defaults();
    w.params.n_ary = 8;
    w.params.kind = ConstellationKind::Psk;
    w.params.carrier = fc;
    w.params.br = BR;
    w.params.pll = PllSpeed::Fast;
    w.sample_rate = SR;
    w.life = true;
    w.speed = 2000.0;
    w
}

fn frame(h: &mut Harness, w: &mut PhasePlaneWin, s: &sa_core::Signal) -> Vec<PpAction> {
    let mut acts = Vec::new();
    h.frame(Vec::new(), &mut |ui| {
        acts.extend(w.ui(ui, &SignalParams::default(), &[]));
    });
    for a in &acts {
        if *a == PpAction::Demod {
            w.demod_seg = w.segment;
            let r =
                phaseplane::demodulate(s, &w.demod_sel(), &w.params, &sa_dsp::no_progress).unwrap();
            w.set_result(r);
        }
    }
    acts
}

fn limit(pll: PllSpeed) -> f64 {
    match pll {
        PllSpeed::Slow | PllSpeed::Medium => 3.0,
        PllSpeed::Fast | PllSpeed::Hard => 6.0,
    }
}

/// Within `tol` of a false-lock offset P-12 names (±20 Hz, ±Br/M, 200 Hz).
fn false_lock(dev: f64, tol: f64) -> bool {
    [20.0, BR / 8.0, 200.0]
        .iter()
        .any(|&o| (dev.abs() - o).abs() <= tol)
}

/// Largest distance of the shown result's tracked carrier from `FC` after the first `skip`
/// symbols of each pass; the result must be the current one.
fn result_dev(w: &PhasePlaneWin, skip: usize) -> f64 {
    assert!(w.result_is_current(), "the shown result is stale");
    let r = w.result.as_ref().unwrap();
    let starts = r.pass_starts.clone();
    r.track
        .iter()
        .filter(|t| {
            starts
                .iter()
                .rev()
                .find(|&&s| s <= t.symbol)
                .map_or(t.symbol >= skip, |&s| t.symbol >= s + skip)
        })
        .map(|t| (t.carrier_hz - FC).abs())
        .fold(0.0, f64::max)
}

/// Deviations of a run: after 2400 symbols and after the acquisition window (of each pass).
#[derive(Clone, Copy)]
struct Devs {
    after_2400: f64,
    after_window: f64,
}

fn devs(w: &PhasePlaneWin) -> Devs {
    Devs {
        after_2400: result_dev(w, 2400),
        after_window: result_dev(w, phaseplane::PLL_ACQ_WINDOW + phaseplane::PLL_CAP_BLEND),
    }
}

/// `Start` and play the run to its end (or Break at symbol `brk`): the run's deviations, the
/// Carrier field afterwards.
fn run(
    h: &mut Harness,
    w: &mut PhasePlaneWin,
    s: &sa_core::Signal,
    brk: Option<f64>,
) -> (Devs, f64) {
    w.press_start();
    let _ = frame(h, w, s);
    assert!(w.playing, "Start did not play");
    let d = devs(w);
    let n = w.result.as_ref().unwrap().symbols.len() as f64;
    match brk {
        Some(k) => {
            w.set_pos(k.min(n - 1.0));
            let _ = frame(h, w, s);
            let mut acts = Vec::new();
            w.press_break(&mut acts);
        }
        None => w.set_pos(n),
    }
    for _ in 0..3 {
        let _ = frame(h, w, s);
    }
    assert!(!w.playing && !w.track_run, "the run did not end");
    (d, w.params.carrier)
}

/// What failed: `base` (Slow / Medium after 2400 symbols, Quick / Hard after the acquisition
/// window, the Carrier field, false locks) and `strict` (Quick / Hard after 2400 symbols).
#[derive(Default)]
struct Fails {
    base: Vec<String>,
    strict: Vec<String>,
}

impl Fails {
    /// Checks a path: the run's deviations and the Carrier field afterwards (`None`: not
    /// taken over, AutoReset).
    fn check(&mut self, tag: &str, pll: PllSpeed, d: Devs, field: Option<f64>) {
        let lim = limit(pll);
        let wide = matches!(pll, PllSpeed::Fast | PllSpeed::Hard);
        println!(
            "{tag} {}: dev after 2400 {:.2}, after the window {:.2}, Carrier field {field:.2?}",
            pll.name(),
            d.after_2400,
            d.after_window
        );
        let dev = if wide { d.after_window } else { d.after_2400 };
        if dev > lim {
            self.base
                .push(format!("{tag} {}: dev {dev:.2}", pll.name()));
        }
        if wide && d.after_2400 > lim {
            self.strict.push(format!(
                "{tag} {}: dev after 2400 symbols {:.2}",
                pll.name(),
                d.after_2400
            ));
        }
        if let Some(f) = field {
            let off = f - FC;
            if off.abs() > lim {
                self.base
                    .push(format!("{tag} {}: Carrier field {f:.2}", pll.name()));
            }
            if off.abs() > lim && false_lock(off, 3.0) {
                self.base
                    .push(format!("{tag} {}: false lock at {off:+.2} Hz", pll.name()));
            }
        }
    }
}

/// Quick → Break → Start with every speed (from the carrier the previous run left) →
/// NonStop with AutoReset → NonStop without it → Run segment → Reset (corrector) → Start,
/// three records.
fn every_path() -> Fails {
    let mut fails = Fails::default();
    for seed in [1u64, 2, 3] {
        let s = record(12.0, seed);
        let mut w = win(FC - 0.7);
        let mut h = Harness::new();
        let _ = frame(&mut h, &mut w, &s);
        let tag = |t: &str| format!("seed {seed} {t}");
        // Quick, Break mid-run (symbol 15 000): its tracked carrier goes into the field.
        let (d, field) = run(&mut h, &mut w, &s, Some(15_000.0));
        fails.check(&tag("Quick, Break"), PllSpeed::Fast, d, Some(field));
        // Start again with each speed, each from the carrier the previous run left.
        for pll in [
            PllSpeed::Medium,
            PllSpeed::Fast,
            PllSpeed::Hard,
            PllSpeed::Slow,
            PllSpeed::Medium,
        ] {
            w.params.pll = pll;
            let (d, field) = run(&mut h, &mut w, &s, None);
            fails.check(&tag("restart"), pll, d, Some(field));
        }
        // NonStop (two passes) with and without AutoReset, from 0.7 Hz low again.
        for auto_reset in [true, false] {
            for pll in PllSpeed::ALL {
                w.params.carrier = FC - 0.7;
                w.continuous = true;
                w.params.passes = 2;
                w.params.non_stop = auto_reset;
                w.params.pll = pll;
                // NonStop plays on in a loop: Break at the last symbol of the second pass.
                let (d, field) = run(&mut h, &mut w, &s, Some(f64::INFINITY));
                // With AutoReset the field shows the entered carrier after the Break (here
                // and on main), so it is not checked.
                fails.check(
                    &tag(&format!("NonStop AutoReset {auto_reset}")),
                    pll,
                    d,
                    (!auto_reset).then_some(field),
                );
            }
        }
        w.continuous = false;
        w.params.passes = 1;
        w.params.non_stop = false;
        // Run segment on 3…11 s, from 0.7 Hz low.
        for pll in PllSpeed::ALL {
            w.params.carrier = FC - 0.7;
            w.params.pll = pll;
            w.doc_v = Some(((3.0 * SR) as usize, (11.0 * SR) as usize));
            let mut acts = Vec::new();
            w.run_on_segment(&mut acts);
            let _ = frame(&mut h, &mut w, &s);
            assert_eq!(
                w.result.as_ref().unwrap().range,
                ((3.0 * SR) as usize, (11.0 * SR) as usize)
            );
            let d = devs(&w);
            let n = w.result.as_ref().unwrap().symbols.len() as f64;
            w.set_pos(n);
            for _ in 0..3 {
                let _ = frame(&mut h, &mut w, &s);
            }
            fails.check(&tag("Run segment"), pll, d, Some(w.params.carrier));
        }
        w.clear_segment();
        // The corrector's Reset (Corr-OFF), then Start: the record again, Quick.
        let mut acts = Vec::new();
        w.reset_corrector(IsdParams::default(), &mut acts);
        w.params.pll = PllSpeed::Fast;
        let (d, field) = run(&mut h, &mut w, &s, None);
        fails.check(&tag("Reset, Start"), PllSpeed::Fast, d, Some(field));
    }
    fails
}

/// Every path: Slow / Medium within 3 Hz after 2400 symbols, Quick / Hard within 6 Hz after
/// the acquisition window, the Carrier field after each run within the speed's limit, no
/// false lock. Main: Hard up to 101 Hz off after a restart, Medium 4.3 Hz.
#[test]
fn every_path_of_the_window_holds_the_carrier() {
    let f = every_path();
    assert!(f.base.is_empty(), "{}", f.base.join("\n"));
}

/// P-12: Quick / Hard within 6 Hz after the first 2400 symbols on every path. It failed
/// before the acquisition with the AFC on but without a line got the running-S/N gain
/// schedule: on seed 3 Quick wandered 12.7 Hz on every path from the entered carrier, and on
/// a Run segment (3…11 s) Quick / Hard 12.4 / 10.7 Hz (seed 2) and 44.8 / 43.2 Hz (seed 3) —
/// inside the acquisition window, with no AFC line.
#[test]
fn quick_and_hard_hold_the_carrier_after_2400_symbols_on_every_path() {
    let f = every_path();
    assert!(f.strict.is_empty(), "{}", f.strict.join("\n"));
}
