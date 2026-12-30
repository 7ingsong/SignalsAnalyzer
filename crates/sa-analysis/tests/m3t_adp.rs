//! Tester M3: ADP (B-2, B-5) robustness matrix.
//!
//! SNR in these tests is the **in-band SNR**: signal power over the noise power inside the H
//! band given to ADP (not the full-band SNR of `sa_gen::add_awgn`).
//!
//! The matrix (reduced set here: 2 SNRs × 2 lengths × 1 seed; the full 5 × 4 × 3 matrix is in
//! `slow_m3t_adp_matrix.rs`, release) prints a table (run with `--nocapture`) and asserts:
//! * B-5: every case with SNR ≥ 10 dB and ≥ 2000 symbols (the recommended 1–20 s fragment)
//!   finds Br within 0.01 %;
//! * no confident wrong answer anywhere: confidence ≥ 0.7 on a wrong line (|err| ≥ 1 %), or on
//!   an inaccurate one (|err| ≥ 0.01 %) whose reported uncertainty does not cover the error
//!   (|err| > 3·u), is a bug.

mod m3t_adp_common;

use m3t_adp_common::*;
use sa_analysis::measure::{self, AdpParams};
use sa_core::{Selection, Signal};
use sa_dsp::no_progress;

/// Reduced matrix (debug-friendly); the full one is `slow_m3t_adp_matrix.rs`.
#[test]
fn b2_adp_robustness_matrix() {
    robustness_matrix(&[3.0, 10.0], &[50.0, 2000.0], &[1]);
}

/// Carrier offsets: the same QPSK with the H band not centred on the carrier (operator's
/// sloppy markers, ±10 % of Br) still gives Br.
#[test]
fn b2_adp_with_offset_h_band() {
    let c = Case {
        name: "QPSK",
        m: Mod::Lin(sa_gen::Constellation::Qpsk, rrc(0.35)),
        br: 1200.0,
        sr: 8000.0,
        fc: 1800.0,
        complex: false,
    };
    let x = make_sig(&c, 2000.0, 4);
    let h = half_bw(c.m, c.br);
    let x = noisy(&x, c.sr, (c.fc - h, c.fc + h), 10.0, 44);
    let s = Signal::new(x, c.sr, "q");
    for off in [-120.0, -60.0, 60.0, 120.0] {
        let sel = Selection::default().with_freq(c.fc - h + off, c.fc + h + off);
        let r = measure::adp(&s, &sel, &AdpParams::default(), &no_progress).unwrap();
        let (o, e) = classify(&r, c.br);
        println!(
            "H band offset {off:+} Hz: {o:?} err {e:+.2e} conf {:.2}",
            r.confidence
        );
        assert_eq!(o, Outcome::Ok, "offset {off}: {r:#?}");
    }
    // No H band at all (whole 0…4 kHz).
    let r = measure::adp(
        &s,
        &Selection::default(),
        &AdpParams::default(),
        &no_progress,
    )
    .unwrap();
    let (o, e) = classify(&r, c.br);
    println!("no H band: {o:?} err {e:+.2e} conf {:.2}", r.confidence);
    assert_eq!(o, Outcome::Ok, "{r:#?}");
}

/// Noise only: ADP must not be confident.
#[test]
fn b2_adp_noise_only_is_not_confident() {
    for (seed, complex) in [(1u64, false), (2, false), (3, true), (4, true)] {
        let x = sa_gen::white_noise(80_000, 0.1, complex, seed);
        let s = Signal::new(x, 8000.0, "n");
        let band = if complex {
            (-1000.0, 1000.0)
        } else {
            (1000.0, 2600.0)
        };
        let sel = Selection::default().with_freq(band.0, band.1);
        let r = measure::adp(&s, &sel, &AdpParams::default(), &no_progress).unwrap();
        println!(
            "noise seed {seed} complex {complex}: best {:?} conf {:.2}",
            r.best.map(|b| b.br),
            r.confidence
        );
        assert!(
            r.confidence < 0.3,
            "noise gave confidence {}: {r:#?}",
            r.confidence
        );
    }
}

/// AM hum (50 Hz, 30 %) on the record and a strong pilot tone inside the band.
#[test]
fn b2_adp_with_am_hum_and_pilot_tone() {
    let sr = 8000.0;
    let br = 1200.0;
    let c = Case {
        name: "QPSK",
        m: Mod::Lin(sa_gen::Constellation::Qpsk, rrc(0.35)),
        br,
        sr,
        fc: 1800.0,
        complex: false,
    };
    let h = half_bw(c.m, br);
    let band = (c.fc - h, c.fc + h);
    let x = make_sig(&c, 4000.0, 7);
    let v = x.as_real().unwrap();
    // AM hum: (1 + 0.3·cos 2π·50 t)
    let hum: Vec<f32> = v
        .iter()
        .enumerate()
        .map(|(i, &s)| {
            let t = i as f64 / sr;
            (f64::from(s) * (1.0 + 0.3 * (std::f64::consts::TAU * 50.0 * t).cos())) as f32
        })
        .collect();
    let hum = noisy(&hum.into(), sr, band, 15.0, 70);
    let s = Signal::new(hum, sr, "hum");
    let sel = Selection::default().with_freq(band.0, band.1);
    let r = measure::adp(&s, &sel, &AdpParams::default(), &no_progress).unwrap();
    let (o, e) = classify(&r, br);
    println!(
        "AM hum: {o:?} Br {:?} err {e:+.2e} conf {:.2}; candidates {:?}",
        r.best.map(|b| b.br),
        r.confidence,
        r.candidates
            .iter()
            .map(|c| (c.br, c.score_db))
            .collect::<Vec<_>>()
    );
    assert!(
        o == Outcome::Ok || r.confidence < 0.7,
        "AM hum gives a confident wrong Br: {r:#?}"
    );
    assert!(
        r.candidates.iter().any(|c| ((c.br - br) / br).abs() < 1e-4),
        "Br must at least be among the candidates: {r:#?}"
    );
    // Strong pilot tone (+6 dB over the signal power) inside the band, 300 Hz above the carrier.
    let p = sa_gen::tone(sr, v.len(), 2100.0, 0.3 * 2.0 * 0.707, 0.0);
    let y: Vec<f32> = v
        .iter()
        .zip(p.as_real().unwrap())
        .map(|(a, b)| a + b)
        .collect();
    let y = noisy(&y.into(), sr, band, 15.0, 71);
    let s = Signal::new(y, sr, "pilot");
    let r = measure::adp(&s, &sel, &AdpParams::default(), &no_progress).unwrap();
    let (o, e) = classify(&r, br);
    println!(
        "pilot tone: {o:?} Br {:?} err {e:+.2e} conf {:.2}; candidates {:?}",
        r.best.map(|b| b.br),
        r.confidence,
        r.candidates
            .iter()
            .map(|c| (c.br, c.score_db))
            .collect::<Vec<_>>()
    );
    assert!(
        o == Outcome::Ok || r.confidence < 0.7,
        "pilot tone gives a confident wrong Br: {r:#?}"
    );
}

/// GMSK BT 0.25 (TETRAPOL-like) at an in-band SNR of 10 dB: where does ADP start to work?
/// Prints the outcome against record length and H-band width; asserts the recommended
/// 1–20 s fragment (≥ 2000 symbols at 1200 Bd ≈ 1.7 s, here up to 10 s) gives Br.
#[test]
fn b2_adp_gmsk_bt025_length_and_band() {
    let mut found = Vec::new();
    for nsym in [2000.0, 6000.0, 12_000.0] {
        for hw in [0.5, 0.6, 0.75, 1.0] {
            let c = Case {
                name: "GMSK",
                m: Mod::Gmsk(0.25),
                br: 1200.0,
                sr: 8000.0,
                fc: 2000.0,
                complex: false,
            };
            let band = (c.fc - hw * c.br, c.fc + hw * c.br);
            let x = noisy(&make_sig(&c, nsym, 5), c.sr, band, 10.0, 55);
            let s = Signal::new(x, c.sr, "g");
            let r = measure::adp(
                &s,
                &Selection::default().with_freq(band.0, band.1),
                &AdpParams::default(),
                &no_progress,
            )
            .unwrap();
            let (o, e) = classify(&r, c.br);
            println!(
                "GMSK BT0.25 10 dB {nsym} sym H ±{hw}·Br: {o:?} err {e:+.2e} conf {:.2} cands {:?}",
                r.confidence,
                r.candidates
                    .iter()
                    .map(|c| (c.br.round(), c.prominence_db.round()))
                    .collect::<Vec<_>>()
            );
            found.push((nsym, hw, o));
        }
    }
    assert!(
        found.iter().all(|&(_, _, o)| o == Outcome::Ok),
        "GMSK BT 0.25 at 10 dB in-band SNR: {found:?}"
    );
}
