//! Tester B-2 (ADP): golden and edge-case tests on generated signals with known parameters.
//!
//! Requirement B-2 goals checked here:
//! (a) a burst/frame period, a pulse-train PRF, mains hum or a tone beat is never the Br;
//! (b) without a clock: "no clock found" and the strongest periodicity with its kind;
//! (c) a wrong answer has a confidence ≤ 0.45, a clean answer ≥ 0.8;
//! (d) high rates near Fs/4…Fs/2 and the clock of bursty PSK are found.
//! Br accuracy target: 0.01 % (REQUIREMENTS §14). The long sweeps are in `slow_b2_adp.rs`.

mod b2t_common;

use std::ops::ControlFlow;
use std::sync::Mutex;

use b2t_common::*;
use sa_analysis::OpError;
use sa_analysis::measure::{AdpParams, AdpResult, LineKind, adp};
use sa_core::{Complex32, Samples, Selection, Signal};
use sa_dsp::no_progress;

/// The true Br with ≤ 0.01 % error and a confidence ≥ 0.8.
fn clean_ok(r: &AdpResult, br: f64) -> bool {
    r.best.is_some_and(|b| near(b.br, br, BR_REL_TOL)) && r.confidence >= CLEAN_MIN_CONF
}

/// B-2 (c), (d): PSK / QPSK / 8-PSK / MSK / FSK from 5 Bd to Fs/2.2 at 20 dB in-band SNR,
/// analysed in a band around the signal (1000 symbols): Br within 0.01 % and confidence
/// ≥ 0.8. Fs/2.2 (3636 Bd at 8000 Hz) on I/Q; 2400 Bd = Fs/4.6 at 11025 Hz real.
#[test]
fn golden_narrow_band_high_snr() {
    // (modulation, sr, carrier, Br, complex)
    let cases: Vec<(Mod, f64, f64, f64, bool)> = vec![
        (Mod::Bpsk, 1000.0, 250.0, 5.0, false),
        (Mod::Fsk, 1000.0, 250.0, 5.0, false),
        (Mod::Msk, 1000.0, 250.0, 5.0, false),
        (Mod::Qpsk, 8000.0, 1800.0, 300.0, false),
        (Mod::Psk8, 8000.0, 1800.0, 300.0, false),
        (Mod::Fsk, 8000.0, 1800.0, 300.0, false),
        (Mod::Msk, 8000.0, 1800.0, 300.0, false),
        (Mod::Bpsk, 8000.0, 2000.0, 1200.0, false),
        (Mod::Fsk, 8000.0, 2000.0, 1200.0, false),
        (Mod::Qpsk, 11025.0, 2756.0, 2400.0, false),
        (Mod::Psk8, 11025.0, 2756.0, 2400.0, false),
        (Mod::Msk, 11025.0, 2756.0, 2400.0, false),
        (Mod::Bpsk, 8000.0, 0.0, 8000.0 / 2.2, true),
        (Mod::Qpsk, 8000.0, 0.0, 8000.0 / 2.2, true),
        (Mod::Psk8, 8000.0, 0.0, 8000.0 / 2.2, true),
        (Mod::Msk, 8000.0, 0.0, 8000.0 / 2.2, true),
    ];
    let mut fails = Vec::new();
    for (i, (m, sr, fc, br, cx)) in cases.into_iter().enumerate() {
        let secs = 1000.0 / br;
        let obw = m.obw(br);
        let x = gen_mod(m, sr, fc, br, secs, cx, 10 + i as u64);
        let y = awgn_in_band(&x, sr, obw, 20.0, 50 + i as u64);
        let band = (fc - 0.6 * obw, fc + 0.6 * obw);
        let r = run(y, sr, Some(band));
        check_invariants(&r);
        let tag = format!("{m:?} {br:.2} Bd sr {sr} cx {cx}");
        println!(
            "{tag}: err {:?} conf {:.2}",
            r.best.map(|b| rel_err(b.br, br)),
            r.confidence
        );
        if !clean_ok(&r, br) {
            fails.push(format!("{tag}: {}", show(&r)));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// B-2 (c), (d): signals that fill most of the record's band, analysed without an H band
/// (the whole record): the same targets.
#[test]
fn golden_full_band_wideband_signals() {
    let cases: Vec<(Mod, f64, f64, f64, bool)> = vec![
        (Mod::Qpsk, 8000.0, 2000.0, 2400.0, false),
        (Mod::Bpsk, 8000.0, 2000.0, 1200.0, false),
        (Mod::Msk, 8000.0, 2000.0, 1200.0, false),
        (Mod::Fsk, 8000.0, 2000.0, 1200.0, false),
        (Mod::Psk8, 8000.0, 0.0, 8000.0 / 2.2, true),
        (Mod::Msk, 8000.0, 0.0, 8000.0 / 2.2, true),
    ];
    let mut fails = Vec::new();
    for (i, (m, sr, fc, br, cx)) in cases.into_iter().enumerate() {
        let x = gen_mod(m, sr, fc, br, 1000.0 / br, cx, 70 + i as u64);
        let y = awgn_in_band(&x, sr, m.obw(br), 20.0, 80 + i as u64);
        let r = run(y, sr, None);
        check_invariants(&r);
        let tag = format!("{m:?} {br:.2} Bd sr {sr} cx {cx}");
        println!(
            "{tag}: err {:?} conf {:.2}",
            r.best.map(|b| rel_err(b.br, br)),
            r.confidence
        );
        if !clean_ok(&r, br) {
            fails.push(format!("{tag}: {}", show(&r)));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// BUG repro (B-2 (d)): continuous-phase FSK (h = 0.7) at 2400 Bd on I/Q at 8000 Hz is found
/// with confidence 1.0 when the H band is the whole record (−4000…4000 Hz) but not at all
/// (no candidate) without an H band. Without an H band the T-7 smoothing is
/// `default_smooth_hz(sr, None)` = sr/8 = 1000 Hz (below Br), with the explicit full band it
/// is 0.45·sr (measure.rs, `RunCtx::smooth`). Expected: the same result for both.
#[test]
fn fsk_high_rate_no_h_band_same_as_full_h_band() {
    let sr = 8000.0;
    let br = 2400.0;
    let mut fails = Vec::new();
    for seed in 0..2u64 {
        let x = gen_mod(Mod::Fsk, sr, 0.0, br, 1000.0 / br, true, 300 + seed);
        let y = awgn_in_band(&x, sr, Mod::Fsk.obw(br), 20.0, 400 + seed);
        let explicit = run(y.clone(), sr, Some((-4000.0, 4000.0)));
        let none = run(y, sr, None);
        check_invariants(&none);
        println!("explicit: {}\nnone: {}", show(&explicit), show(&none));
        assert!(clean_ok(&explicit, br), "{}", show(&explicit));
        if !clean_ok(&none, br) {
            fails.push(format!(
                "seed {seed}: no H band: {} | H band −4000…4000: best {:?} conf {:.2}",
                show(&none),
                explicit.best.map(|b| b.br),
                explicit.confidence
            ));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// B-2 (c): over SNR 0…20 dB the result is the true Br or "no clock" — anything else at most
/// 0.45. A sample of the slow sweep, both bands.
#[test]
fn low_snr_wrong_answers_are_unconfident() {
    let sr = 8000.0;
    let mut fails = Vec::new();
    for (i, (m, br)) in [(Mod::Qpsk, 1200.0), (Mod::Msk, 600.0), (Mod::Fsk, 300.0)]
        .into_iter()
        .enumerate()
    {
        let x = gen_mod(m, sr, 1800.0, br, 600.0 / br, false, 90 + i as u64);
        for snr in [0.0, 5.0, 10.0] {
            let y = awgn_in_band(&x, sr, m.obw(br), snr, 95 + i as u64);
            for band in [Some((1800.0 - m.obw(br), 1800.0 + m.obw(br))), None] {
                let r = run(y.clone(), sr, band);
                check_invariants(&r);
                if !wrong_is_unconfident(&r, br, 1e-3) {
                    fails.push(format!("{m:?} {br} snr {snr} {band:?}: {}", show(&r)));
                }
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// B-2 (d): bursty PSK (QPSK 1200, BPSK 300, 8-PSK 2400) in bursts of 60 ms…1.5 s every
/// 0.12…2 s (duty 0.2…0.75), narrow band, 25 dB: Br within 0.01 % with confidence ≥ 0.8, and
/// the activity matches the gate (duty ±(0.05 + 1.5 blocks / period), burst length ±10 % plus
/// two blocks, a block being 10/B for the band B). BUG (calibration): 8-PSK 2400 Bd in 200 ms
/// bursts every 1 s gets 0.50 and in 1.5 s bursts every 2 s 0.69 (a stray 19 Hz / 3200 Hz
/// clock line competes).
#[test]
fn bursty_psk_duty_and_period_grid() {
    let sr = 8000.0;
    let sigs = [
        (Mod::Qpsk, 1200.0, 1800.0, (1000.0, 2600.0)),
        (Mod::Bpsk, 300.0, 1800.0, (1500.0, 2100.0)),
        (Mod::Psk8, 2400.0, 2000.0, (300.0, 3700.0)),
    ];
    let gates = [(0.5, 0.3), (1.0, 0.2), (0.2, 0.1), (2.0, 1.5), (0.12, 0.06)];
    let mut fails = Vec::new();
    for (i, (m, br, fc, band)) in sigs.into_iter().enumerate() {
        let x = gen_mod(m, sr, fc, br, 12.0, false, 200 + i as u64);
        for (period, on) in gates {
            let y = awgn_in_band(
                &gate(&x, sr, period, on, 2e-3),
                sr,
                band.1 - band.0,
                25.0,
                9,
            );
            let r = run(y, sr, Some(band));
            check_invariants(&r);
            let tag = format!("{m:?} {br} T {period} on {on}");
            println!(
                "{tag}: best {:?} conf {:.2} act {:?}",
                r.best.map(|b| b.br),
                r.confidence,
                r.activity.as_ref().map(|a| (a.duty, a.median_on_s))
            );
            let block = 10.0 / (band.1 - band.0);
            let act_ok = r.activity.as_ref().is_some_and(|a| {
                (a.duty - on / period).abs() < 0.05 + 1.5 * block / period
                    && (a.median_on_s - on).abs() < 0.1 * on + 2.0 * block
            });
            if !clean_ok(&r, br) || !act_ok {
                fails.push(format!("{tag}: {}", show(&r)));
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// BUG repro (B-2 (c)): QPSK 1200 Bd in 200 ms bursts every 1 s (25 dB, band 1000–2600 Hz)
/// gives Br = 1199.0006 Bd (a gating sideline Br − 1 Hz, 0.083 % off) with confidence 1.00.
/// Expected: 1200 Bd within 0.01 %, or a confidence ≤ 0.45.
#[test]
fn bursty_qpsk_sideline_is_not_a_confident_br() {
    let sr = 8000.0;
    let x = gen_mod(Mod::Qpsk, sr, 1800.0, 1200.0, 20.0, false, 1);
    let y = awgn_in_band(&gate(&x, sr, 1.0, 0.2, 2e-3), sr, 1600.0, 25.0, 9);
    let r = run(y, sr, Some((1000.0, 2600.0)));
    println!("{}", show(&r));
    check_invariants(&r);
    assert!(
        wrong_is_unconfident(&r, 1200.0, BR_REL_TOL),
        "a sideline taken for Br with high confidence: {}",
        show(&r)
    );
}

/// Bursty FSK (100 Bd shift 170, FSK h = 0.7 at 300 Bd) with several cycles: the burst
/// cycle and its low multiples are never the Br; the result is the true Br or "no clock", and
/// anything else is at most 0.45.
#[test]
fn bursty_fsk_cycle_is_never_br() {
    let sr = 8000.0;
    let sigs = [
        (
            fsk(sr, 1700.0, 170.0, 100.0, 15.0, false, 4),
            100.0,
            (1500.0, 1900.0),
        ),
        (
            gen_mod(Mod::Fsk, sr, 1800.0, 300.0, 15.0, false, 5),
            300.0,
            (1300.0, 2300.0),
        ),
    ];
    let mut fails = Vec::new();
    for (x, br, band) in sigs {
        for (period, on) in [(0.5, 0.3), (1.0, 0.2), (0.2, 0.1), (0.45, 0.21)] {
            let y = awgn_in_band(
                &gate(&x, sr, period, on, 2e-3),
                sr,
                band.1 - band.0,
                25.0,
                9,
            );
            for b in [Some(band), None] {
                let r = run(y.clone(), sr, b);
                check_invariants(&r);
                let cycle = 1.0 / period;
                let bad_best = r.best.is_some_and(|c| {
                    let k = (c.br / cycle).round();
                    (1.0..=8.0).contains(&k) && near(c.br, k * cycle, 1e-2)
                });
                if bad_best || !wrong_is_unconfident(&r, br, 1e-3) {
                    fails.push(format!("FSK {br} T {period} on {on} {b:?}: {}", show(&r)));
                }
                if r.best.is_none() {
                    // (b) the strongest periodicity is reported with its kind.
                    let p = r.periodicity;
                    if p.is_none_or(|p| p.kind == LineKind::Clock && near(p.br, cycle, 1e-2)) {
                        fails.push(format!(
                            "FSK {br} T {period} on {on} {b:?}: periodicity {}",
                            show(&r)
                        ));
                    }
                }
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// B-2 (a), (b): pulse trains (a tone keyed in short pulses), PRF 20…1000 Hz, pulses
/// 0.2…5 ms, full band and a band around the tone: no clock; the strongest periodicity is the
/// PRF (or a multiple) and is a pulse-train PRF or burst/frame period.
#[test]
fn pulse_trains_are_never_br() {
    let sr = 8000.0;
    let mut fails = Vec::new();
    for (prf, width) in [
        (20.0, 5e-3),
        (50.0, 1e-3),
        (100.0, 2e-3),
        (300.0, 0.5e-3),
        (400.0, 1e-3),
        (1000.0, 0.2e-3),
    ] {
        let tone = sa_gen::tone(sr, (8.0 * sr) as usize, 1500.0, 0.5, 0.0);
        let y = sa_gen::add_awgn(&gate(&tone, sr, 1.0 / prf, width, 0.1 * width), 15.0, 3);
        for band in [None, Some((1000.0, 2000.0))] {
            let r = run(y.clone(), sr, band);
            check_invariants(&r);
            let tag = format!("PRF {prf} width {width} {band:?}");
            println!(
                "{tag}: best {:?} per {:?}",
                r.best.map(|b| b.br),
                r.periodicity.map(|p| (p.br, p.kind))
            );
            if r.best.is_some() {
                fails.push(format!("{tag}: {}", show(&r)));
                continue;
            }
            // A PRF of 1000 Hz with 0.2 ms pulses in a 1 kHz band has no line left to show.
            if let Some(p) = r.periodicity {
                let k = (p.br / prf).round();
                let on_comb = k >= 1.0 && near(p.br, k * prf, 1e-3);
                if !on_comb || !matches!(p.kind, LineKind::PulseTrain | LineKind::BurstFrame) {
                    fails.push(format!("{tag}: {}", show(&r)));
                }
            } else if band.is_none() {
                fails.push(format!("{tag}: no periodicity: {}", show(&r)));
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// B-2 (b): the PRF of short pulses (< 5 ms) is reported as a *pulse train* (module docs,
/// step 8): 3 ms pulses at PRF 150 Hz and 1 ms pulses at 400 Hz in an 8 kHz record. Both are
/// reported as burst/frame periods: the on/off blocks of the full band (10/B = 2.5 ms) are too
/// long to see the pulses, so no activity is measured.
#[test]
fn short_pulse_prf_kind_is_pulse_train() {
    let sr = 8000.0;
    let mut fails = Vec::new();
    for (prf, width) in [(150.0, 3e-3), (400.0, 1e-3)] {
        let tone = sa_gen::tone(sr, (8.0 * sr) as usize, 1500.0, 0.5, 0.0);
        let y = sa_gen::add_awgn(&gate(&tone, sr, 1.0 / prf, width, 0.1 * width), 15.0, 3);
        let r = run(y, sr, None);
        check_invariants(&r);
        let p = r.periodicity;
        if r.best.is_some() || p.is_none_or(|p| p.kind != LineKind::PulseTrain) {
            fails.push(format!("PRF {prf} width {width}: {}", show(&r)));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// B-2 (a): mains hum (AM of noise at 50 / 60 Hz, depth 0.1…0.2, with and without 2nd/3rd
/// harmonics), whole band and 300–3300 Hz: never a Br, the line is flagged as mains hum.
#[test]
fn mains_hum_on_noise_is_flagged() {
    let sr = 8000.0;
    let noise = sa_gen::white_noise((20.0 * sr) as usize, 0.1, false, 51);
    let mut fails = Vec::new();
    for f in [50.0, 60.0] {
        for depths in [vec![(1.0, 0.2)], vec![(1.0, 0.1), (2.0, 0.05), (3.0, 0.03)]] {
            let y = hum_am(&noise, sr, f, &depths);
            for band in [None, Some((300.0, 3300.0))] {
                let r = run(y.clone(), sr, band);
                check_invariants(&r);
                let tag = format!("{f} Hz {depths:?} {band:?}");
                let hum_listed = r
                    .candidates
                    .iter()
                    .chain(r.periodicity.iter())
                    .any(|c| near(c.br, f, 5e-3) && c.kind == LineKind::MainsHum);
                let no_br = r.best.is_none_or(|b| {
                    let k = (b.br / f).round();
                    !((1.0..=4.0).contains(&k) && near(b.br, k * f, 2e-3))
                });
                if !(hum_listed && no_br) {
                    fails.push(format!("{tag}: {}", show(&r)));
                }
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// BUG repro (B-2 (a)): rectifier hum — AM of noise at 100 / 120 Hz only (depth 0.2, no
/// 50 / 60 Hz line) — is returned as Br = 100 / 120 Bd with confidence 0.90. Expected: no Br
/// (hum, or at most 0.45).
#[test]
fn rectifier_hum_alone_is_not_br() {
    let sr = 8000.0;
    let noise = sa_gen::white_noise((20.0 * sr) as usize, 0.1, false, 51);
    let mut fails = Vec::new();
    for f in [50.0, 60.0] {
        let y = hum_am(&noise, sr, f, &[(2.0, 0.2)]);
        for band in [None, Some((300.0, 3300.0))] {
            let r = run(y.clone(), sr, band);
            check_invariants(&r);
            if r.best.is_some_and(|b| near(b.br, 2.0 * f, 2e-3)) && r.confidence > WRONG_MAX_CONF {
                fails.push(format!("{} Hz ripple {band:?}: {}", 2.0 * f, show(&r)));
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// B-2 (a): QPSK 1200 Bd with mains hum AM (50 / 60 Hz, depth 0.05…0.5, with harmonics or the
/// 2nd harmonic alone): the result is 1200 Bd, never the hum. Depth 0.5 and the 100 / 120 Hz
/// ripple are the BUG cases: they gave Br = 50 / 60 / 100 / 120 Bd with confidence 0.90.
#[test]
fn hum_on_a_psk_signal_keeps_the_clock() {
    let sr = 8000.0;
    let q = gen_mod(Mod::Qpsk, sr, 1800.0, 1200.0, 10.0, false, 7);
    let mut fails = Vec::new();
    for f in [50.0, 60.0] {
        for depths in [
            vec![(1.0, 0.05)],
            vec![(1.0, 0.2)],
            vec![(1.0, 0.1), (2.0, 0.05), (3.0, 0.03)],
            vec![(1.0, 0.5)],
            vec![(2.0, 0.2)],
        ] {
            let y = awgn_in_band(&hum_am(&q, sr, f, &depths), sr, 1620.0, 20.0, 8);
            let r = run(y, sr, Some((1000.0, 2600.0)));
            check_invariants(&r);
            println!(
                "{f} {depths:?}: best {:?} conf {:.2}",
                r.best.map(|b| b.br),
                r.confidence
            );
            if !r.best.is_some_and(|b| near(b.br, 1200.0, BR_REL_TOL)) {
                fails.push(format!("{f} Hz {depths:?}: {}", show(&r)));
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// B-2 (a) converse: a 50 / 60 Bd on-off keyed tone is a clock, not hum (a deep line), in a
/// band around the tone at 10…30 dB: Br within 0.01 % and confidence ≥ 0.8.
#[test]
fn ook_50_and_60_bd_is_not_hum() {
    let sr = 8000.0;
    let mut fails = Vec::new();
    for br in [50.0, 60.0] {
        for snr in [10.0, 20.0, 30.0] {
            let x = awgn_in_band(&ook(sr, 1500.0, br, 20.0, 11), sr, 3.0 * br, snr, 12);
            let band = (1500.0 - 2.0 * br, 1500.0 + 2.0 * br);
            let r = run(x.clone(), sr, Some(band));
            check_invariants(&r);
            if !clean_ok(&r, br) {
                fails.push(format!("OOK {br} snr {snr}: {}", show(&r)));
            }
            // In the whole band (weak in-band SNR) the line is never flagged as hum.
            let full = run(x, sr, None);
            check_invariants(&full);
            if full
                .candidates
                .iter()
                .chain(full.periodicity.iter())
                .any(|c| near(c.br, br, 5e-3) && c.kind == LineKind::MainsHum)
            {
                fails.push(format!("OOK {br} snr {snr} full band: {}", show(&full)));
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// BUG repro (B-2): an RRC BPSK / QPSK / 8-PSK at 50 or 60 Bd (1000 symbols, band ±OBW
/// around 1500 Hz, 20 and 30 dB) is reported as "no clock found, mains hum": its envelope
/// clock line is shallow and has a line at 2·Br, which is what the hum rule looks for. Expected
/// (as for the same signal at 300 Bd): Br within 0.01 % with confidence ≥ 0.8.
#[test]
fn psk_at_50_and_60_bd_is_not_hum() {
    let sr = 8000.0;
    let mut fails = Vec::new();
    for m in [Mod::Bpsk, Mod::Qpsk, Mod::Psk8] {
        for br in [50.0, 60.0] {
            let x = gen_mod(m, sr, 1500.0, br, 20.0, false, 500);
            for snr in [20.0, 30.0] {
                let y = awgn_in_band(&x, sr, m.obw(br), snr, 600);
                let band = (1500.0 - m.obw(br), 1500.0 + m.obw(br));
                let r = run(y, sr, Some(band));
                check_invariants(&r);
                if !clean_ok(&r, br) {
                    fails.push(format!(
                        "{m:?} {br} Bd snr {snr}: best {:?} conf {:.2} periodicity {:?}",
                        r.best.map(|b| b.br),
                        r.confidence,
                        r.periodicity.map(|p| (p.br, p.kind))
                    ));
                }
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// B-2 (a), (b): two steady tones (equal and unequal levels, spacings 13…2400 Hz), 10 and
/// 30 dB, whole band and a band around them: no clock; the strongest periodicity is their
/// spacing and is not a clock (a tone beat, or a burst/frame period for equal tones whose
/// envelope goes to zero).
#[test]
fn two_tone_beats_are_never_br() {
    let sr = 8000.0;
    let mut fails = Vec::new();
    for (f1, f2, a2) in [
        (1000.0, 1050.0, 0.3),
        (1000.0, 1060.0, 0.1),
        (1500.0, 2700.0, 0.3),
        (1200.0, 1213.0, 0.3),
        (700.0, 3100.0, 0.05),
        (1800.0, 2100.0, 0.02),
    ] {
        for snr in [10.0, 30.0] {
            let x = sa_gen::add_awgn(
                &sa_gen::multitone(sr, 80_000, &[(f1, 0.3, 0.0), (f2, a2, 0.4)]),
                snr,
                61,
            );
            for band in [None, Some((f1 - 100.0, f2 + 100.0))] {
                let r = run(x.clone(), sr, band);
                check_invariants(&r);
                let tag = format!("{f1}+{f2} a2 {a2} snr {snr} {band:?}");
                let p = r.periodicity;
                let ok = r.best.is_none()
                    && p.is_some_and(|p| near(p.br, f2 - f1, 2e-3) && p.kind != LineKind::Clock);
                if !ok {
                    fails.push(format!("{tag}: {}", show(&r)));
                }
                // The beat of two unequal tones in a band around them is a tone beat.
                if band.is_some() && p.is_some_and(|p| p.kind != LineKind::ToneBeat) {
                    fails.push(format!("{tag}: kind {}", show(&r)));
                }
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// Name, signal, true Br, H band, CW interferers `(freq, amp)`.
type CwCase<'a> = (&'a str, &'a Samples, f64, (f64, f64), Vec<(f64, f64)>);

/// B-2 (a): CW interferers on PSK / FSK — two, three and five carriers at various spacings
/// (their beats, and beats of beats such as |b₁ − b₂|): no beat is a confident Br; the
/// result is the true Br or confidence ≤ 0.45.
#[test]
fn cw_interferer_beats_are_never_a_confident_br() {
    let sr = 8000.0;
    let q = gen_mod(Mod::Qpsk, sr, 1800.0, 1200.0, 8.0, false, 141);
    let b = gen_mod(Mod::Bpsk, sr, 1500.0, 100.0, 15.0, false, 142);
    let f = fsk(sr, 1850.0, 170.0, 75.0, 15.0, false, 143);
    let tone = |n: usize, cws: &[(f64, f64)]| {
        let t: Vec<(f64, f64, f64)> = cws
            .iter()
            .enumerate()
            .map(|(i, &(f, a))| (f, a, 0.9 * i as f64))
            .collect();
        sa_gen::multitone(sr, n, &t)
    };
    let cases: Vec<CwCase<'_>> = vec![
        (
            "QPSK + 2 CW",
            &q,
            1200.0,
            (300.0, 3600.0),
            vec![(700.0, 0.2), (3010.0, 0.2)],
        ),
        (
            "QPSK + 3 CW (beats 90, 170, 260)",
            &q,
            1200.0,
            (300.0, 3600.0),
            vec![(520.0, 0.2), (610.0, 0.2), (780.0, 0.2)],
        ),
        (
            "QPSK + 5 CW",
            &q,
            1200.0,
            (300.0, 3600.0),
            vec![
                (450.0, 0.1),
                (900.0, 0.1),
                (2950.0, 0.1),
                (3100.0, 0.1),
                (3330.0, 0.1),
            ],
        ),
        (
            "BPSK 100 + 2 CW in band",
            &b,
            100.0,
            (1250.0, 1750.0),
            vec![(1310.0, 0.2), (1690.0, 0.2)],
        ),
        (
            "FSK 75 + 3 CW",
            &f,
            75.0,
            (1450.0, 2300.0),
            vec![(1500.0, 0.2), (2130.0, 0.2), (2270.0, 0.2)],
        ),
    ];
    let mut fails = Vec::new();
    for (name, x, br, band, cws) in cases {
        let y = add(x, &tone(x.len(), &cws));
        let y = sa_gen::add_awgn(&y, 25.0, 144);
        for bnd in [Some(band), None] {
            let r = run(y.clone(), sr, bnd);
            check_invariants(&r);
            println!(
                "{name} {bnd:?}: best {:?} conf {:.2}",
                r.best.map(|b| b.br),
                r.confidence
            );
            if !wrong_is_unconfident(&r, br, 1e-3) {
                fails.push(format!("{name} {bnd:?}: {}", show(&r)));
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// B-2 (c): noise only — white (real and I/Q, 8 kHz and 48 kHz) and band-limited (1–2 kHz,
/// analysed in the whole band, around it and inside it): no clock, no activity.
#[test]
fn noise_only_gives_no_clock() {
    let mut fails = Vec::new();
    for (sr, n) in [(8000.0, 80_000usize), (48_000.0, 240_000)] {
        for cx in [false, true] {
            for seed in 0..3u64 {
                let x = sa_gen::white_noise(n, 0.1, cx, 700 + seed);
                let r = run(x, sr, None);
                check_invariants(&r);
                if r.best.is_some() || r.activity.is_some() {
                    fails.push(format!("white sr {sr} cx {cx} seed {seed}: {}", show(&r)));
                }
            }
        }
    }
    let sr = 8000.0;
    for seed in 0..3u64 {
        let x = bandlimited_noise(sr, 80_000, 1000.0, 2000.0, 800 + seed);
        for band in [None, Some((900.0, 2100.0)), Some((1200.0, 1800.0))] {
            let r = run(x.clone(), sr, band);
            check_invariants(&r);
            if r.best.is_some() || r.activity.is_some() {
                fails.push(format!("band-limited seed {seed} {band:?}: {}", show(&r)));
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

fn sig(x: Samples, sr: f64) -> Signal {
    Signal::new(x, sr, "x")
}

/// Edge: 1…255 samples is an error with a message, 256 is analysed (or fails with a message,
/// never a panic); a zero-length V selection means "no V selection" (the whole record); a
/// selection touching the start or running past the end.
#[test]
fn very_short_fragments() {
    let sr = 8000.0;
    let x = gen_mod(Mod::Qpsk, sr, 1800.0, 1200.0, 2.0, false, 3);
    let s = sig(x, sr);
    let p = AdpParams::default();
    let sel0 = Selection::default().with_time(1000, 1000);
    let r = adp(&s, &sel0, &p, &no_progress).unwrap();
    assert_eq!(
        r.range,
        (0, s.info.len),
        "zero-length V selection = whole record"
    );
    for len in [1usize, 100, 255] {
        let sel = Selection::default().with_time(1000, 1000 + len);
        match adp(&s, &sel, &p, &no_progress) {
            Err(OpError::Invalid(m)) => assert!(m.contains("too short"), "{len}: {m}"),
            other => panic!("{len} samples: {other:?}"),
        }
    }
    for len in [256usize, 257, 1000] {
        let sel = Selection::default().with_time(1000, 1000 + len);
        match adp(&s, &sel, &p, &no_progress) {
            Ok(r) => {
                check_invariants(&r);
                assert_eq!(r.range, (1000, 1000 + len));
            }
            Err(OpError::Invalid(m)) => assert!(!m.is_empty()),
            Err(e) => panic!("{len}: {e:?}"),
        }
    }
    // A selection that runs past the end is clamped; the last 0.5 s still give the clock.
    let n = s.info.len;
    let sel = Selection::default()
        .with_time(n - 4000, n + 10_000)
        .with_freq(1000.0, 2600.0);
    let r = adp(&s, &sel, &p, &no_progress).unwrap();
    check_invariants(&r);
    assert_eq!(r.range, (n - 4000, n));
    assert!(
        r.best.is_some_and(|b| near(b.br, 1200.0, 1e-3)),
        "{}",
        show(&r)
    );
    // The first 0.5 s (touching the start).
    let sel = Selection::default()
        .with_time(0, 4000)
        .with_freq(1000.0, 2600.0);
    let r = adp(&s, &sel, &p, &no_progress).unwrap();
    assert_eq!(r.range, (0, 4000));
    assert!(
        r.best.is_some_and(|b| near(b.br, 1200.0, 1e-3)),
        "{}",
        show(&r)
    );
}

/// Edge: silence, DC only (real and I/Q), a hard-clipped QPSK, a single tone, a QPSK with a
/// DC offset: no panic; no clock and no on/off activity for silence / DC / tone; the clipped
/// and the offset QPSK keep their clock. BUG: a real DC-only record (0.25, 5 s, whole band)
/// is reported as bursty (2 on-runs of 50 ms, duty 0.02 — the edges of the analytic filter).
#[test]
fn silence_dc_clipping_tone() {
    let sr = 8000.0;
    let n = 40_000;
    let cases: Vec<(&str, Samples)> = vec![
        ("silence", Samples::from(vec![0.0f32; n])),
        ("DC", Samples::from(vec![0.25f32; n])),
        ("DC I/Q", Samples::from(vec![Complex32::new(0.25, -0.1); n])),
        ("tone", sa_gen::tone(sr, n, 1234.5, 0.5, 0.0)),
    ];
    for (name, x) in cases {
        for band in [None, Some((1000.0, 2000.0))] {
            let r = run(x.clone(), sr, band);
            check_invariants(&r);
            assert!(r.best.is_none(), "{name} {band:?}: {}", show(&r));
            assert!(r.activity.is_none(), "{name} {band:?}: {}", show(&r));
        }
    }
    let q = gen_mod(Mod::Qpsk, sr, 1800.0, 1200.0, 3.0, false, 9);
    // A DC offset on a QPSK, whole band: the clock, no bursts.
    let dc: Vec<f32> = q.as_real().unwrap().iter().map(|&v| v + 0.3).collect();
    let r = run(dc.into(), sr, None);
    check_invariants(&r);
    assert!(
        r.best.is_some_and(|b| near(b.br, 1200.0, BR_REL_TOL)) && r.activity.is_none(),
        "QPSK + DC: {}",
        show(&r)
    );
    let clipped: Vec<f32> = q
        .as_real()
        .unwrap()
        .iter()
        .map(|&v| (v * 4.0).clamp(-0.3, 0.3))
        .collect();
    let r = run(clipped.into(), sr, Some((1000.0, 2600.0)));
    check_invariants(&r);
    assert!(
        r.best.is_some_and(|b| near(b.br, 1200.0, BR_REL_TOL)),
        "{}",
        show(&r)
    );
}

/// Edge: NaN and ±inf samples never panic; the result (if any) has finite numbers and a
/// confidence in 0…1, and an error carries a message.
#[test]
fn nan_and_inf_samples_do_not_panic() {
    let sr = 8000.0;
    let q = gen_mod(Mod::Qpsk, sr, 1800.0, 1200.0, 3.0, false, 9);
    for (name, bad) in [
        ("NaN", f32::NAN),
        ("+inf", f32::INFINITY),
        ("-inf", f32::NEG_INFINITY),
    ] {
        for every in [997usize, 1] {
            let mut v = q.as_real().unwrap().to_vec();
            for i in (0..v.len()).step_by(every) {
                v[i] = bad;
            }
            for band in [None, Some((1000.0, 2600.0))] {
                let sel = match band {
                    Some((a, b)) => Selection::default().with_freq(a, b),
                    None => Selection::default(),
                };
                let s = sig(Samples::from(v.clone()), sr);
                let res =
                    std::panic::catch_unwind(|| adp(&s, &sel, &AdpParams::default(), &no_progress));
                match res {
                    Err(_) => panic!("{name} every {every} {band:?}: panicked"),
                    Ok(Ok(r)) => {
                        println!("{name} every {every} {band:?}: {}", show(&r));
                        check_invariants(&r);
                    }
                    Ok(Err(e)) => println!("{name} every {every} {band:?}: error {e:?}"),
                }
            }
        }
    }
}

/// `min_br` / `max_br` given: every candidate lies in the range; the true Br in the range is
/// found; a range that excludes it does not return a confident wrong Br; an empty or inverted
/// range is an error with a message.
#[test]
fn br_range_given() {
    let sr = 8000.0;
    let x = awgn_in_band(
        &gen_mod(Mod::Qpsk, sr, 1800.0, 1200.0, 2.0, false, 21),
        sr,
        1620.0,
        20.0,
        22,
    );
    let s = sig(x, sr);
    let sel = Selection::default().with_freq(1000.0, 2600.0);
    let with = |lo: Option<f64>, hi: Option<f64>| {
        adp(
            &s,
            &sel,
            &AdpParams {
                min_br: lo,
                max_br: hi,
                ..AdpParams::default()
            },
            &no_progress,
        )
    };
    for (lo, hi) in [(1000.0, 1400.0), (1100.0, 1300.0), (600.0, 2000.0)] {
        let r = with(Some(lo), Some(hi)).unwrap();
        check_invariants(&r);
        assert!(clean_ok(&r, 1200.0), "{lo}..{hi}: {}", show(&r));
        for c in &r.candidates {
            assert!(
                c.br >= lo * 0.99 && c.br <= hi * 1.01,
                "{lo}..{hi}: {}",
                show(&r)
            );
        }
    }
    // Only one bound.
    let r = with(Some(1000.0), None).unwrap();
    assert!(clean_ok(&r, 1200.0), "{}", show(&r));
    let r = with(None, Some(1500.0)).unwrap();
    assert!(clean_ok(&r, 1200.0), "{}", show(&r));
    // A range without the clock: no confident Br.
    let r = with(Some(200.0), Some(500.0)).unwrap();
    check_invariants(&r);
    assert!(
        r.best.is_none() || r.confidence <= WRONG_MAX_CONF,
        "{}",
        show(&r)
    );
    // Inverted / empty ranges.
    for (lo, hi) in [(1400.0, 1000.0), (1200.0, 1200.0), (5000.0, 6000.0)] {
        match with(Some(lo), Some(hi)) {
            Err(OpError::Invalid(m)) => assert!(m.contains("range"), "{lo}..{hi}: {m}"),
            other => panic!("{lo}..{hi}: {other:?}"),
        }
    }
}

/// Progress is reported in 0…1, never goes back, and ends near 1; a cancel request returns
/// `Cancelled` (at the first, a middle and a late report).
#[test]
fn progress_and_cancel() {
    let sr = 8000.0;
    let x = awgn_in_band(
        &gate(
            &gen_mod(Mod::Qpsk, sr, 1800.0, 1200.0, 4.0, false, 31),
            sr,
            0.5,
            0.3,
            2e-3,
        ),
        sr,
        1620.0,
        25.0,
        32,
    );
    let s = sig(x, sr);
    let sel = Selection::default().with_freq(1000.0, 2600.0);
    let seen = Mutex::new(Vec::<f32>::new());
    let p = |f: f32| {
        seen.lock().unwrap().push(f);
        ControlFlow::Continue(())
    };
    let r = adp(&s, &sel, &AdpParams::default(), &p).unwrap();
    check_invariants(&r);
    let v = seen.into_inner().unwrap();
    assert!(!v.is_empty(), "no progress reported");
    assert!(
        v.iter().all(|f| (0.0..=1.0).contains(f)),
        "progress out of range: {v:?}"
    );
    assert!(
        v.windows(2).all(|w| w[1] >= w[0]),
        "progress goes back: {v:?}"
    );
    let calls = v.len();
    // (The last report, after the work is done, is not a cancellation point.)
    for stop_at in [1usize, calls / 4, calls / 2, 3 * calls / 4] {
        let stop_at = stop_at.max(1);
        let n = Mutex::new(0usize);
        let p = |_f: f32| {
            let mut k = n.lock().unwrap();
            *k += 1;
            if *k >= stop_at {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        };
        match adp(&s, &sel, &AdpParams::default(), &p) {
            Err(OpError::Cancelled) => {}
            other => panic!("cancel at report {stop_at}/{calls}: {other:?}"),
        }
    }
}

/// A user-given Br range keeps the PRF of a pulse train a clock, but mains hum and a tone beat
/// stay flagged (module docs, step 8: "only the step-10 line, hum and beats are flagged").
#[test]
fn br_range_still_flags_hum_and_beats() {
    let sr = 8000.0;
    let noise = sa_gen::white_noise((20.0 * sr) as usize, 0.1, false, 51);
    let hum = hum_am(&noise, sr, 50.0, &[(1.0, 0.2)]);
    let p = AdpParams {
        min_br: Some(30.0),
        max_br: Some(80.0),
        ..AdpParams::default()
    };
    let r = run_with(hum, sr, Some((300.0, 3300.0)), &p);
    check_invariants(&r);
    assert!(
        r.best.is_none_or(|b| !near(b.br, 50.0, 5e-3)),
        "hum: {}",
        show(&r)
    );
    let x = sa_gen::add_awgn(
        &sa_gen::multitone(sr, 80_000, &[(1500.0, 0.3, 0.0), (1560.0, 0.1, 0.4)]),
        30.0,
        61,
    );
    let r = run_with(x, sr, Some((1400.0, 1700.0)), &p);
    check_invariants(&r);
    assert!(
        r.best.is_none_or(|b| !near(b.br, 60.0, 5e-3)),
        "beat: {}",
        show(&r)
    );
}

/// Extreme sample rates: QPSK at 10 MBd on I/Q at 100 MHz (Fs/10) and 600 Bd in a 16 kHz real
/// record at 1 MHz (narrow band): Br within 0.01 %.
#[test]
fn extreme_sample_rates() {
    let sr = 100e6;
    let x = gen_mod(Mod::Qpsk, sr, 5e6, 10e6, 3e-4, true, 41);
    let y = awgn_in_band(&x, sr, 13.5e6, 20.0, 42);
    let r = run(y, sr, Some((-4e6, 14e6)));
    check_invariants(&r);
    assert!(clean_ok(&r, 10e6), "100 MHz: {}", show(&r));
    let sr = 1e6;
    let x = gen_mod(Mod::Bpsk, sr, 100e3, 600.0, 1.0, false, 43);
    let y = awgn_in_band(&x, sr, 810.0, 25.0, 44);
    let r = run(y, sr, Some((99e3, 101e3)));
    check_invariants(&r);
    assert!(
        r.best.is_some_and(|b| near(b.br, 600.0, BR_REL_TOL)),
        "1 MHz: {}",
        show(&r)
    );
}

/// The CSV table of the library (export) has `kind` as its last column, one row per candidate
/// with the kind's UI name, and the best row marked with the confidence.
#[test]
fn csv_table_schema() {
    let sr = 8000.0;
    let tone = sa_gen::tone(sr, (8.0 * sr) as usize, 1500.0, 0.5, 0.0);
    let pulses = sa_gen::add_awgn(&gate(&tone, sr, 1.0 / 150.0, 1e-3, 1e-4), 20.0, 41);
    let q = awgn_in_band(
        &gen_mod(Mod::Qpsk, sr, 1800.0, 1200.0, 3.0, false, 3),
        sr,
        1620.0,
        20.0,
        4,
    );
    for (name, r) in [
        ("pulses", run(pulses, sr, None)),
        ("qpsk", run(q, sr, Some((1000.0, 2600.0)))),
    ] {
        let t = sa_analysis::export::adp_table(&r);
        assert_eq!(t.header.last().map(String::as_str), Some("kind"), "{name}");
        assert_eq!(t.rows.len(), r.candidates.len(), "{name}");
        for (i, c) in r.candidates.iter().enumerate() {
            assert_eq!(t.get(i, "kind"), Some(c.kind.name()), "{name}");
            let best = r.best.is_some_and(|b| b == *c);
            assert_eq!(
                t.get(i, "best"),
                Some(if best { "1" } else { "0" }),
                "{name} row {i}"
            );
            assert_eq!(t.get(i, "confidence") != Some(""), best, "{name} row {i}");
        }
        let back = sa_analysis::export::Table::from_csv(&t.to_csv()).unwrap();
        assert_eq!(back, t, "{name}: CSV round trip");
    }
    // Every kind has a distinct UI name and a note (empty only for a clock).
    let kinds = [
        LineKind::Clock,
        LineKind::BurstFrame,
        LineKind::PulseTrain,
        LineKind::MainsHum,
        LineKind::ToneBeat,
    ];
    for (i, a) in kinds.iter().enumerate() {
        assert_eq!(a.note().is_empty(), *a == LineKind::Clock);
        for b in &kinds[i + 1..] {
            assert_ne!(a.name(), b.name());
        }
    }
}
