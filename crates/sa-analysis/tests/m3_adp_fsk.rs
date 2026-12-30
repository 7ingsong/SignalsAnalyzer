//! ADP regressions found in review (B-2): integer-index CP-FSK (discrete tone lines whose
//! spacing is *not* Br), harmonic families (FSK-2 with Br far below the shift), MSK/GMSK whose
//! envelope shows Br/2, and the noise-only false-alarm rate.
//!
//! Rule checked everywhere: Br within 0.01 % **or** confidence < 0.5; never a wrong Br with
//! confidence ≥ 0.7.

use sa_analysis::measure::{AdpParams, AdpResult, adp};
use sa_core::{Samples, Selection, Signal};
use sa_dsp::no_progress;

const SR: f64 = 8000.0;
const LEN: usize = 160_000;

fn fsk(shift: f64, m: u32, baud: f64, seed: u64) -> Samples {
    sa_gen::fsk(&sa_gen::FskParams {
        sample_rate: SR,
        carrier: 1800.0,
        shift,
        levels: m,
        baud,
        len: LEN,
        amp: 0.3,
        complex: false,
        seed,
    })
}

fn msk(bt: Option<f64>, baud: f64, seed: u64) -> Samples {
    sa_gen::msk(&sa_gen::MskParams {
        sample_rate: SR,
        carrier: 1800.0,
        baud,
        len: LEN,
        amp: 0.3,
        bt,
        complex: false,
        seed,
    })
}

fn run(x: Samples, sel: Selection) -> AdpResult {
    adp(
        &Signal::new(x, SR, "x"),
        &sel,
        &AdpParams::default(),
        &no_progress,
    )
    .unwrap()
}

/// `Ok(())`, or the reason the result breaks the rule.
fn check(name: &str, br: f64, r: &AdpResult, must_find: bool) -> Result<(), String> {
    let got = r.best.map(|b| b.br);
    let ok = got.is_some_and(|g| ((g - br) / br).abs() < 1e-4);
    println!(
        "{name:34} want {br:>8}: best {:?} conf {:.2} removed {:?} cands {:?}",
        r.best.map(|b| (format!("{:.4}", b.br), b.detector.name())),
        r.confidence,
        r.carriers_removed
            .iter()
            .map(|f| f.round())
            .collect::<Vec<_>>(),
        r.candidates
            .iter()
            .take(4)
            .map(|c| (c.br.round(), c.score_db.round(), c.detector.name()))
            .collect::<Vec<_>>()
    );
    if must_find && !ok {
        return Err(format!(
            "{name}: must find {br}, got {got:?} conf {:.2}",
            r.confidence
        ));
    }
    if !ok && r.confidence >= 0.5 {
        return Err(format!(
            "{name}: wrong Br {got:?} (want {br}) with confidence {:.2}",
            r.confidence
        ));
    }
    Ok(())
}

#[test]
fn integer_index_fsk_tone_spacing_is_not_br() {
    let mut fails = Vec::new();
    for (sh, b) in [
        (200.0, 100.0),
        (300.0, 100.0),
        (400.0, 200.0),
        (450.0, 50.0),
        (850.0, 50.0),
        (170.0, 45.45),
        (850.0, 45.45),
    ] {
        let x = sa_gen::add_awgn(&fsk(sh, 2, b, 1), 20.0, 2);
        for (tag, sel) in [
            (
                "H",
                Selection::default().with_freq(1800.0 - sh, 1800.0 + sh),
            ),
            ("no H", Selection::default()),
        ] {
            let r = run(x.clone(), sel);
            if let Err(e) = check(&format!("FSK-2 {sh}/{b} {tag}"), b, &r, false) {
                fails.push(e);
            }
        }
    }
    let x = sa_gen::add_awgn(&fsk(850.0, 2, 45.45, 1), 20.0, 2);
    let r = run(x, Selection::default().with_freq(1200.0, 2400.0));
    if let Err(e) = check("FSK-2 850/45.45 H 1200-2400", 45.45, &r, false) {
        fails.push(e);
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

#[test]
fn msk_envelope_half_rate_does_not_win() {
    let mut fails = Vec::new();
    for seed in 1..=5 {
        let r = run(
            msk(None, 1200.0, seed),
            Selection::default().with_freq(1000.0, 2600.0),
        );
        if let Err(e) = check(&format!("MSK 1200 H 1000-2600 s{seed}"), 1200.0, &r, true) {
            fails.push(e);
        }
    }
    for (lo, hi) in [(600.0, 3000.0), (0.0, 4000.0)] {
        for seed in 1..3 {
            let r = run(
                msk(None, 1200.0, seed),
                Selection::default().with_freq(lo, hi),
            );
            if let Err(e) = check(&format!("MSK 1200 H {lo}-{hi} s{seed}"), 1200.0, &r, false) {
                fails.push(e);
            }
        }
    }
    for (name, x, br, sel) in [
        (
            "MSK 600 H 1200-2400",
            msk(None, 600.0, 1),
            600.0,
            Selection::default().with_freq(1200.0, 2400.0),
        ),
        (
            "MSK 300 H 1500-2100",
            msk(None, 300.0, 1),
            300.0,
            Selection::default().with_freq(1500.0, 2100.0),
        ),
        (
            "MSK 300 no H",
            msk(None, 300.0, 1),
            300.0,
            Selection::default(),
        ),
        (
            "GMSK 0.5 600",
            msk(Some(0.5), 600.0, 1),
            600.0,
            Selection::default().with_freq(1200.0, 2400.0),
        ),
        (
            "MSK 600 +awgn 10",
            sa_gen::add_awgn(&msk(None, 600.0, 1), 10.0, 3),
            600.0,
            Selection::default().with_freq(1200.0, 2400.0),
        ),
    ] {
        let r = run(x, sel);
        if let Err(e) = check(name, br, &r, false) {
            fails.push(e);
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

#[test]
fn qpsk_with_pilot_still_found() {
    let x = sa_gen::shaped(&sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Qpsk,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: 1800.0,
        baud: 1200.0,
        len: 40_000,
        amp: 0.3,
        complex: false,
        seed: 3,
    });
    let p = sa_gen::tone(SR, 40_000, 2100.0, 0.42, 0.0);
    let y: Samples = x
        .as_real()
        .unwrap()
        .iter()
        .zip(p.as_real().unwrap())
        .map(|(a, b)| a + b)
        .collect::<Vec<f32>>()
        .into();
    let y = sa_gen::add_awgn(&y, 25.0, 4);
    let r = adp(
        &Signal::new(y, SR, "p"),
        &Selection::default().with_freq(1000.0, 2600.0),
        &AdpParams::default(),
        &no_progress,
    )
    .unwrap();
    check("QPSK 1200 + pilot 2100", 1200.0, &r, true).unwrap();
}

#[test]
fn noise_only_false_alarm_rate() {
    // 40 noise records: a confident (≥ 0.5) answer on noise counts as a false alarm.
    let mut alarms = 0;
    let mut any = 0;
    // All 40 also in debug builds (the fast suite): about 1.5 s.
    let n = 40;
    for seed in 0..n {
        let complex = seed % 2 == 1;
        let x = sa_gen::white_noise(40_000, 0.1, complex, 100 + seed);
        let band = if complex {
            (-1000.0, 1000.0)
        } else {
            (1000.0, 2600.0)
        };
        let r = run(x, Selection::default().with_freq(band.0, band.1));
        if r.best.is_some() {
            any += 1;
        }
        if r.confidence >= 0.5 {
            alarms += 1;
        }
    }
    println!("noise only: {any}/{n} records with a candidate, {alarms} with confidence ≥ 0.5");
    assert_eq!(alarms, 0);
    assert!(any * 10 <= n, "{any}/{n} noise records gave a candidate");
}
