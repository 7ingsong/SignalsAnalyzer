//! B-2 ADP: the result is the best-scoring symbol clock, periodicities that are not Br (burst /
//! frame cycles, the PRF of a pulse train, mains hum, the beat of two tones) are flagged and
//! never chosen, the confidence follows the line's strength, and a high Br near Fs/4…Fs/2
//! (2400 Bd at 11025 Hz) is found. Synthetic signals from `sa-gen` with known parameters.

use sa_analysis::measure::{AdpParams, AdpResult, BrCandidate, LineKind, adp};
use sa_core::{Samples, Selection, Signal};
use sa_dsp::no_progress;

fn run(x: Samples, sr: f64, band: Option<(f64, f64)>) -> AdpResult {
    let sel = match band {
        Some((lo, hi)) => Selection::default().with_freq(lo, hi),
        None => Selection::default(),
    };
    adp(
        &Signal::new(x, sr, "x"),
        &sel,
        &AdpParams::default(),
        &no_progress,
    )
    .unwrap()
}

fn show(r: &AdpResult) -> String {
    format!(
        "best {:?} conf {:.2} periodicity {:?} activity {:?}\n{}",
        r.best.map(|b| b.br),
        r.confidence,
        r.periodicity.map(|p| (p.br, p.kind)),
        r.activity.as_ref().map(|a| (a.duty, a.median_on_s)),
        r.candidates
            .iter()
            .map(|c| format!(
                "  {:.4} score {:.1} prom {:.1} {:?}{} {:?}",
                c.br,
                c.score_db,
                c.prominence_db,
                c.detector,
                if c.both { "+" } else { "" },
                c.kind
            ))
            .collect::<Vec<_>>()
            .join("\n")
    )
}

fn near(a: f64, b: f64, rel: f64) -> bool {
    ((a - b) / b).abs() < rel
}

/// Clock candidates come first, sorted by score; the best is the first of them.
fn check_order(r: &AdpResult) {
    let clocks: Vec<&BrCandidate> = r
        .candidates
        .iter()
        .take_while(|c| c.kind == LineKind::Clock)
        .collect();
    assert!(
        r.candidates[clocks.len()..]
            .iter()
            .all(|c| c.kind != LineKind::Clock),
        "clocks first: {}",
        show(r)
    );
    for w in clocks.windows(2) {
        assert!(w[0].score_db >= w[1].score_db, "sorted: {}", show(r));
    }
    if let Some(b) = r.best {
        assert_eq!(Some(&b), r.candidates.first(), "{}", show(r));
    }
}

fn fsk(sr: f64, fc: f64, shift: f64, baud: f64, secs: f64, seed: u64) -> Samples {
    sa_gen::fsk(&sa_gen::FskParams {
        sample_rate: sr,
        carrier: fc,
        shift,
        levels: 2,
        baud,
        len: (secs * sr) as usize,
        amp: 0.3,
        complex: false,
        seed,
    })
}

fn psk(
    sr: f64,
    fc: f64,
    baud: f64,
    c: sa_gen::Constellation,
    pulse: sa_gen::Pulse,
    secs: f64,
    seed: u64,
) -> Samples {
    sa_gen::shaped(&sa_gen::ShapedParams {
        constellation: c,
        pulse,
        sample_rate: sr,
        carrier: fc,
        baud,
        len: (secs * sr) as usize,
        amp: 0.3,
        complex: false,
        seed,
    })
}

fn msk(sr: f64, fc: f64, baud: f64, secs: f64, seed: u64) -> Samples {
    sa_gen::msk(&sa_gen::MskParams {
        sample_rate: sr,
        carrier: fc,
        baud,
        len: (secs * sr) as usize,
        amp: 0.3,
        bt: None,
        complex: false,
        seed,
    })
}

/// `x` (real) multiplied by an on/off gate: on for `on_s` every `period_s`, 2 ms ramps.
fn bursts(x: &Samples, sr: f64, period_s: f64, on_s: f64) -> Samples {
    let v = x.as_real().unwrap();
    let ramp = 2e-3;
    let g: Vec<f32> = v
        .iter()
        .enumerate()
        .map(|(i, &s)| {
            let t = (i as f64 / sr) % period_s;
            let w = if t >= on_s {
                0.0
            } else {
                (t / ramp).min((on_s - t) / ramp).min(1.0)
            };
            (f64::from(s) * w) as f32
        })
        .collect();
    g.into()
}

/// Name, signal, sample rate, H band, true Br.
type Case = (&'static str, Samples, f64, (f64, f64), f64);

#[test]
fn clean_clocks_are_found_with_high_confidence() {
    let cases: Vec<Case> = vec![
        (
            "FSK-2 75 Bd shift 170",
            fsk(8000.0, 1800.0, 170.0, 75.0, 20.0, 1),
            8000.0,
            (1600.0, 2000.0),
            75.0,
        ),
        (
            "FSK-2 100 Bd shift 850",
            fsk(8000.0, 1800.0, 850.0, 100.0, 15.0, 2),
            8000.0,
            (1250.0, 2350.0),
            100.0,
        ),
        (
            "QPSK RRC 1200 Bd",
            psk(
                8000.0,
                1800.0,
                1200.0,
                sa_gen::Constellation::Qpsk,
                sa_gen::Pulse::rrc(0.35),
                5.0,
                3,
            ),
            8000.0,
            (1000.0, 2600.0),
            1200.0,
        ),
        (
            "8-PSK RRC 2400 Bd at 11025 Hz",
            psk(
                11025.0,
                1800.0,
                2400.0,
                sa_gen::Constellation::Psk8,
                sa_gen::Pulse::rrc(0.2),
                5.0,
                4,
            ),
            11025.0,
            (250.0, 3400.0),
            2400.0,
        ),
        (
            "BPSK 2400 Bd at 11025 Hz",
            psk(
                11025.0,
                1800.0,
                2400.0,
                sa_gen::Constellation::Bpsk,
                sa_gen::Pulse::rrc(0.35),
                5.0,
                5,
            ),
            11025.0,
            (200.0, 3400.0),
            2400.0,
        ),
        (
            "MSK 1200 Bd",
            msk(8000.0, 1800.0, 1200.0, 5.0, 6),
            8000.0,
            (1000.0, 2600.0),
            1200.0,
        ),
        (
            "MSK 2400 Bd at 11025 Hz",
            msk(11025.0, 1800.0, 2400.0, 5.0, 7),
            11025.0,
            (500.0, 3200.0),
            2400.0,
        ),
    ];
    let mut fails = Vec::new();
    for (name, x, sr, band, br) in cases {
        let x = sa_gen::add_awgn(&x, 25.0, 11);
        let r = run(x, sr, Some(band));
        println!("{name}: {}", show(&r));
        check_order(&r);
        match r.best {
            Some(b) if near(b.br, br, 1e-4) && r.confidence >= 0.6 => {}
            _ => fails.push(format!("{name}: {}", show(&r))),
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// The upper X² line of MSK near Fs/2 is cut by the record's anti-alias roll-off (−20 dB):
/// the pair is still found from the line the pair's centre predicts.
#[test]
fn msk_2400_at_11025_with_rolloff() {
    let sr = 11025.0;
    let x = msk(sr, 1800.0, 2400.0, 6.0, 8);
    let taps = sa_dsp::fir::lowpass(2150.0 / sr, 400.0 / sr, 60.0);
    let y = sa_dsp::fir::Fir::from_real(&taps)
        .filter_real(x.as_real().unwrap(), &no_progress)
        .unwrap();
    let y = sa_gen::add_awgn(&Samples::from(y), 30.0, 12);
    let r = run(y, sr, Some((500.0, 3200.0)));
    println!("{}", show(&r));
    check_order(&r);
    let b = r.best.unwrap_or_else(|| panic!("{}", show(&r)));
    assert!(near(b.br, 2400.0, 1e-4), "{}", show(&r));
}

/// SITOR-like: FSK-2 at 100 Bd in bursts of 210 ms every 450 ms. The burst cycle (2.22 Hz)
/// and its low harmonics are flagged, never the result.
#[test]
fn bursty_fsk_burst_cycle_is_not_br() {
    let sr = 8000.0;
    let x = bursts(&fsk(sr, 1700.0, 170.0, 100.0, 15.0, 21), sr, 0.45, 0.21);
    let x = sa_gen::add_awgn(&x, 25.0, 22);
    let r = run(x, sr, Some((1500.0, 1900.0)));
    println!("{}", show(&r));
    check_order(&r);
    let act = r.activity.as_ref().expect("bursts detected");
    assert!(
        (act.median_on_s - 0.21).abs() < 0.02,
        "burst length {}",
        act.median_on_s
    );
    for c in &r.candidates {
        if c.br < 10.0 {
            assert_ne!(c.kind, LineKind::Clock, "{}", show(&r));
        }
    }
    if let Some(b) = r.best {
        assert!(near(b.br, 100.0, 1e-3), "{}", show(&r));
    }
    let cycle = r
        .candidates
        .iter()
        .chain(r.periodicity.iter())
        .find(|c| near(c.br, 1.0 / 0.45, 1e-2));
    if let Some(c) = cycle {
        assert_eq!(c.kind, LineKind::BurstFrame, "{}", show(&r));
    }
}

/// QPSK 1200 Bd in 300 ms bursts every 500 ms: the clock inside the bursts is the result.
#[test]
fn bursty_psk_finds_the_clock_inside_the_bursts() {
    let sr = 8000.0;
    let x = psk(
        sr,
        1800.0,
        1200.0,
        sa_gen::Constellation::Qpsk,
        sa_gen::Pulse::rrc(0.35),
        10.0,
        31,
    );
    let x = sa_gen::add_awgn(&bursts(&x, sr, 0.5, 0.3), 25.0, 32);
    let r = run(x, sr, Some((1000.0, 2600.0)));
    println!("{}", show(&r));
    check_order(&r);
    let b = r.best.unwrap_or_else(|| panic!("{}", show(&r)));
    assert!(near(b.br, 1200.0, 1e-4), "{}", show(&r));
    assert!(r.confidence >= 0.5, "{}", show(&r));
}

/// A pulse train (1 ms tone pulses, PRF 150 Hz): no clock; the PRF is the periodicity.
#[test]
fn pulse_train_prf_is_not_br() {
    let sr = 11025.0;
    let n = (8.0 * sr) as usize;
    let tone = sa_gen::tone(sr, n, 1500.0, 0.5, 0.0);
    let x = bursts(&tone, sr, 1.0 / 150.0, 1e-3);
    let x = sa_gen::add_awgn(&x, 20.0, 41);
    let r = run(x, sr, None);
    println!("{}", show(&r));
    check_order(&r);
    assert!(r.best.is_none(), "{}", show(&r));
    let p = r.periodicity.unwrap_or_else(|| panic!("{}", show(&r)));
    assert_eq!(p.kind, LineKind::PulseTrain, "{}", show(&r));
    assert!(
        near(p.br, 150.0, 1e-3) || (p.br / 150.0 - (p.br / 150.0).round()).abs() < 1e-3,
        "{}",
        show(&r)
    );
}

/// With a user-given Br range the user asserts the rate is there: the same pulse train's PRF
/// is then the result (as an on/off keyed signal measured on purpose).
#[test]
fn user_range_is_not_flagged_as_gating() {
    let sr = 11025.0;
    let n = (8.0 * sr) as usize;
    let tone = sa_gen::tone(sr, n, 1500.0, 0.5, 0.0);
    let x = sa_gen::add_awgn(&bursts(&tone, sr, 1.0 / 150.0, 1e-3), 20.0, 41);
    let params = AdpParams {
        min_br: Some(100.0),
        max_br: Some(200.0),
        ..AdpParams::default()
    };
    let r = adp(
        &Signal::new(x, sr, "x"),
        &Selection::default(),
        &params,
        &no_progress,
    )
    .unwrap();
    println!("{}", show(&r));
    let b = r.best.unwrap_or_else(|| panic!("{}", show(&r)));
    assert!(near(b.br, 150.0, 1e-3), "{}", show(&r));
    assert_eq!(b.kind, LineKind::Clock);
}

/// Noise with 50 Hz amplitude modulation (mains hum): flagged, not a Br.
#[test]
fn mains_hum_is_not_br() {
    let sr = 8000.0;
    let n = (20.0 * sr) as usize;
    let noise = sa_gen::white_noise(n, 0.1, false, 51);
    let v = noise.as_real().unwrap();
    let x: Vec<f32> = v
        .iter()
        .enumerate()
        .map(|(i, &s)| {
            let t = i as f64 / sr;
            (f64::from(s) * (1.0 + 0.2 * (std::f64::consts::TAU * 50.0 * t).cos())) as f32
        })
        .collect();
    let r = run(x.into(), sr, Some((300.0, 3300.0)));
    println!("{}", show(&r));
    check_order(&r);
    assert!(
        r.best.is_none_or(|b| !near(b.br, 50.0, 5e-3)),
        "{}",
        show(&r)
    );
    let hum = r
        .candidates
        .iter()
        .find(|c| near(c.br, 50.0, 5e-3))
        .unwrap_or_else(|| panic!("the hum line is listed: {}", show(&r)));
    assert_eq!(hum.kind, LineKind::MainsHum, "{}", show(&r));
}

/// Two steady tones: their beat is no clock.
#[test]
fn tone_beat_is_not_br() {
    let sr = 8000.0;
    for (f2, a2) in [(1800.0, 0.3), (1800.0, 0.075), (2319.5, 0.15)] {
        let x = sa_gen::multitone(sr, 80_000, &[(1500.0, 0.3, 0.0), (f2, a2, 0.4)]);
        let x = sa_gen::add_awgn(&x, 30.0, 61);
        let r = run(x, sr, Some((1000.0, 2600.0)));
        println!("{f2} {a2}: {}", show(&r));
        check_order(&r);
        assert!(r.best.is_none(), "{f2} {a2}: {}", show(&r));
        if let Some(c) = r.candidates.iter().find(|c| near(c.br, f2 - 1500.0, 2e-3)) {
            assert_eq!(c.kind, LineKind::ToneBeat, "{f2} {a2}: {}", show(&r));
        }
    }
}

/// A slow reversal FSK (5 Bd) is a clean T-7 clock, not a frame period.
#[test]
fn slow_fsk_reversals_are_a_clock() {
    let sr = 8000.0;
    let n = (8.0 * sr) as usize;
    // Reversals 1010…: the tone switches every 0.2 s (phase-continuous).
    let mut ph = 0.0f64;
    let x: Vec<f32> = (0..n)
        .map(|i| {
            let f = if ((i as f64 / sr * 5.0) as u64).is_multiple_of(2) {
                1100.0
            } else {
                1270.0
            };
            ph += std::f64::consts::TAU * f / sr;
            (0.3 * ph.cos()) as f32
        })
        .collect();
    let x = sa_gen::add_awgn(&Samples::from(x), 25.0, 71);
    let r = run(x, sr, Some((1050.0, 1320.0)));
    println!("{}", show(&r));
    check_order(&r);
    let b = r.best.unwrap_or_else(|| panic!("{}", show(&r)));
    assert!(near(b.br, 5.0, 1e-3), "{}", show(&r));
    assert!(r.confidence >= 0.3, "{}", show(&r));
}

/// Continuous slow signals are no bursts: the noise power of a block holds `B·T ≥ 10`
/// degrees of freedom, so it does not swing past the on/off contrast at any SNR or band, and
/// the dips of an RRC-BPSK at its phase reversals (full band, high SNR) are not gaps.
/// RRC-BPSK 50 Bd and FSK-2 75 Bd (shift 170), SNR 0 and 10 dB in a 3 kHz band, analysed in
/// a narrow band around the signal and in the full band: never any activity; in the narrow
/// band (and in the full band for the BPSK at 10 dB) the right Br with confidence ≥ 0.6. In
/// the full band the other lines are too weak to be found: no clock, or the right one.
/// Noise alone: no activity, no clock.
#[test]
fn continuous_signals_are_not_bursty() {
    let sr = 8000.0;
    let secs = 20.0;
    let bpsk = psk(
        sr,
        1500.0,
        50.0,
        sa_gen::Constellation::Bpsk,
        sa_gen::Pulse::rrc(0.35),
        secs,
        81,
    );
    let fsk75 = fsk(sr, 1500.0, 170.0, 75.0, secs, 82);
    let cases: [(&str, &Samples, f64, (f64, f64)); 2] = [
        ("BPSK 50", &bpsk, 50.0, (1420.0, 1580.0)),
        ("FSK 75", &fsk75, 75.0, (1350.0, 1650.0)),
    ];
    let mut fails = Vec::new();
    for (name, x, br, narrow) in cases {
        for snr in [0.0, 10.0] {
            // `add_awgn` sets the SNR over 0…sr/2: 3 kHz of it is the channel.
            let y = sa_gen::add_awgn(x, snr - 10.0 * (sr / 2.0 / 3000.0f64).log10(), 83);
            for band in [Some(narrow), None] {
                let r = run(y.clone(), sr, band);
                let tag = format!("{name} SNR {snr} band {band:?}");
                println!("{tag}: {}", show(&r));
                check_order(&r);
                let right = r.best.is_some_and(|b| near(b.br, br, 1e-3));
                let must_find = band.is_some() || (name == "BPSK 50" && snr >= 10.0);
                let ok = r.activity.is_none()
                    && if must_find {
                        right && r.confidence >= 0.6
                    } else {
                        r.best.is_none() || right
                    };
                if !ok {
                    fails.push(format!("{tag}: {}", show(&r)));
                }
            }
        }
    }
    let noise = sa_gen::white_noise((secs * sr) as usize, 0.1, false, 84);
    for band in [Some((1420.0, 1580.0)), None] {
        let r = run(noise.clone(), sr, band);
        println!("noise {band:?}: {}", show(&r));
        if r.activity.is_some() || r.best.is_some() {
            fails.push(format!("noise {band:?}: {}", show(&r)));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// 2 ms pulses of a carrier at PRF 150.24 Hz (a radar-like train), full band: no clock, the
/// PRF is the strongest periodicity and a pulse train. The pulses are not fused into one
/// burst, and no stray line under the comb is taken for Br.
#[test]
fn short_pulses_with_a_carrier_give_no_clock() {
    let sr = 11025.0;
    let n = (10.0 * sr) as usize;
    let tone = sa_gen::tone(sr, n, 2000.0, 0.5, 0.0);
    let prf = 150.24;
    let x = sa_gen::add_awgn(&bursts(&tone, sr, 1.0 / prf, 2e-3), 15.0, 91);
    let r = run(x, sr, None);
    println!("{}", show(&r));
    check_order(&r);
    assert!(r.best.is_none(), "{}", show(&r));
    let p = r.periodicity.unwrap_or_else(|| panic!("{}", show(&r)));
    assert_eq!(p.kind, LineKind::PulseTrain, "{}", show(&r));
    let k = (p.br / prf).round();
    assert!(k >= 1.0 && near(p.br, k * prf, 1e-3), "{}", show(&r));
}

/// QPSK 1200 Bd in 300 ms bursts every 500 ms, full band: the burst cycle (2 Hz) and its low
/// harmonics (a few periods per burst) are far stronger than the clock, which the run inside
/// the bursts finds; it is the result.
#[test]
fn bursty_psk_full_band_finds_the_clock() {
    let sr = 8000.0;
    let x = psk(
        sr,
        1800.0,
        1200.0,
        sa_gen::Constellation::Qpsk,
        sa_gen::Pulse::rrc(0.35),
        20.0,
        101,
    );
    let x = sa_gen::add_awgn(&bursts(&x, sr, 0.5, 0.3), 30.0, 102);
    let r = run(x, sr, None);
    println!("{}", show(&r));
    check_order(&r);
    let b = r.best.unwrap_or_else(|| panic!("{}", show(&r)));
    assert!(near(b.br, 1200.0, 1e-4), "{}", show(&r));
    assert!(r.confidence >= 0.5, "{}", show(&r));
}

/// Integer-index FSK (100 Bd, shift 200 Hz: its envelope beats at multiples of 200 Hz) in
/// 300 ms bursts every 450 ms (45 symbols: Br is a multiple of the burst rate). The result is
/// Br, or anything else only with a confidence below 0.5.
#[test]
fn bursty_integer_index_fsk() {
    let sr = 8000.0;
    let x = fsk(sr, 1500.0, 200.0, 100.0, 20.0, 111);
    let x = sa_gen::add_awgn(&bursts(&x, sr, 0.45, 0.3), 25.0, 112);
    let r = run(x, sr, Some((1000.0, 2000.0)));
    println!("{}", show(&r));
    check_order(&r);
    let ok = match r.best {
        Some(b) => near(b.br, 100.0, 1e-3) || r.confidence < 0.5,
        None => true,
    };
    assert!(ok, "{}", show(&r));
}

/// Bursts of noise (300 ms every 500 ms): the run inside the bursts lists only stray lines,
/// far below the burst cycle's line — no clock, the burst cycle is the periodicity.
#[test]
fn noise_bursts_give_no_clock() {
    let sr = 8000.0;
    let noise = sa_gen::white_noise((20.0 * sr) as usize, 0.3, false, 121);
    let x = sa_gen::add_awgn(&bursts(&noise, sr, 0.5, 0.3), 30.0, 122);
    for band in [None, Some((1000.0, 2000.0))] {
        let r = run(x.clone(), sr, band);
        println!("{band:?}: {}", show(&r));
        check_order(&r);
        assert!(r.best.is_none(), "{band:?}: {}", show(&r));
        let p = r.periodicity.unwrap_or_else(|| panic!("{}", show(&r)));
        assert_eq!(p.kind, LineKind::BurstFrame, "{band:?}: {}", show(&r));
    }
}

/// `x` (real) plus steady CW tones `(freq, amp)`.
fn with_cws(x: &Samples, sr: f64, cws: &[(f64, f64)]) -> Samples {
    let v = x.as_real().unwrap();
    let tones: Vec<(f64, f64, f64)> = cws
        .iter()
        .enumerate()
        .map(|(i, &(f, a))| (f, a, 0.7 * i as f64))
        .collect();
    let t = sa_gen::multitone(sr, v.len(), &tones);
    let t = t.as_real().unwrap();
    let y: Vec<f32> = v.iter().zip(t).map(|(a, b)| a + b).collect();
    y.into()
}

/// A modulated signal with 3–5 steady CW interferers in the band: their beats (and the
/// products of their beats, seen by both detectors) are no Br. The result is the true Br, or
/// anything else only with a confidence below 0.5.
#[test]
fn weak_cw_interferers_keep_the_clock() {
    // QPSK 1200 Bd (amplitude 0.3) with 4 weak CWs (0.08) at random 10 Hz steps in
    // 300…3600 Hz, fixed seeds: the clock survives the beat tests. Sets with a spacing s
    // where 1200 = s/k or k·s (k ≤ 8) are skipped: a rate commensurate with steady tone lines
    // is capped at 0.45 by design (integer-index FSK; USER_GUIDE, ADP).
    let sr = 8000.0;
    let mut fails = Vec::new();
    for seed in 1..=4u64 {
        let mut state = 0x9E37_79B9_7F4A_7C15u64 ^ seed;
        let mut next = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) as usize
        };
        let commensurate = |s: f64| {
            (1..=8).any(|k| {
                let k = f64::from(k);
                (1200.0 - s / k).abs() < 1.0 || (1200.0 - k * s).abs() < 1.0
            })
        };
        let cws: Vec<(f64, f64)> = loop {
            let mut v: Vec<(f64, f64)> = Vec::new();
            while v.len() < 4 {
                let f = 300.0 + 10.0 * (next() % 330) as f64;
                if v.iter().all(|c| (c.0 - f).abs() > 5.0) {
                    v.push((f, 0.08));
                }
            }
            let grid = v
                .iter()
                .enumerate()
                .any(|(i, a)| v[i + 1..].iter().any(|b| commensurate((a.0 - b.0).abs())));
            if !grid {
                break v;
            }
        };
        let x = psk(
            sr,
            1800.0,
            1200.0,
            sa_gen::Constellation::Qpsk,
            sa_gen::Pulse::rrc(0.35),
            8.0,
            140 + seed,
        );
        let x = sa_gen::add_awgn(&with_cws(&x, sr, &cws), 20.0, 150 + seed);
        let r = run(x, sr, Some((250.0, 3650.0)));
        println!("{cws:?}: {}", show(&r));
        check_order(&r);
        let ok = r.best.is_some_and(|b| near(b.br, 1200.0, 1e-4)) && r.confidence >= 0.6;
        if !ok {
            fails.push(format!("{cws:?}: {}", show(&r)));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

#[test]
fn cw_interferers_beats_are_not_br() {
    let sr = 8000.0;
    let qpsk = psk(
        sr,
        1800.0,
        1200.0,
        sa_gen::Constellation::Qpsk,
        sa_gen::Pulse::rrc(0.35),
        10.0,
        131,
    );
    let bpsk = psk(
        sr,
        1500.0,
        100.0,
        sa_gen::Constellation::Bpsk,
        sa_gen::Pulse::rrc(0.35),
        20.0,
        132,
    );
    let fsk75 = fsk(sr, 1850.0, 170.0, 75.0, 20.0, 133);
    let cases: Vec<Case> = vec![
        (
            "QPSK 1200 + 5 CWs",
            with_cws(
                &qpsk,
                sr,
                &[
                    (520.0, 0.15),
                    (760.0, 0.15),
                    (1210.0, 0.15),
                    (2700.0, 0.15),
                    (3150.0, 0.15),
                ],
            ),
            sr,
            (300.0, 3600.0),
            1200.0,
        ),
        (
            "BPSK 100 + 4 CWs",
            with_cws(
                &bpsk,
                sr,
                &[(1330.0, 0.2), (1420.0, 0.2), (1590.0, 0.2), (1680.0, 0.2)],
            ),
            sr,
            (1250.0, 1750.0),
            100.0,
        ),
        (
            "FSK 75 + 4 CWs",
            with_cws(
                &fsk75,
                sr,
                &[(1550.0, 0.2), (1670.0, 0.2), (2080.0, 0.2), (2240.0, 0.2)],
            ),
            sr,
            (1450.0, 2300.0),
            75.0,
        ),
        (
            "FSK 75 + 3 CWs",
            with_cws(&fsk75, sr, &[(1560.0, 0.2), (2090.0, 0.2), (2250.0, 0.2)]),
            sr,
            (1450.0, 2300.0),
            75.0,
        ),
    ];
    let mut fails = Vec::new();
    for (name, x, sr, band, br) in cases {
        let x = sa_gen::add_awgn(&x, 25.0, 134);
        let r = run(x, sr, Some(band));
        println!("{name}: {}", show(&r));
        check_order(&r);
        let ok = match r.best {
            Some(b) => near(b.br, br, 1e-3) || r.confidence < 0.5,
            None => true,
        };
        if !ok {
            fails.push(format!("{name}: {}", show(&r)));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// Two tones 300 Hz apart drifting together (0, 0.01, 0.05 Hz/s over 30 s): their beat is no
/// confident Br, whether the drift smears their lines or not.
#[test]
fn drifting_tones_are_not_br() {
    let sr = 8000.0;
    let n = (30.0 * sr) as usize;
    let tau = std::f64::consts::TAU;
    let mut fails = Vec::new();
    for drift in [0.0, 0.01, 0.05] {
        for a2 in [0.3, 0.1] {
            let x: Vec<f32> = (0..n)
                .map(|i| {
                    let t = i as f64 / sr;
                    let off = 0.5 * drift * t * t;
                    (0.2 * (tau * (1400.0 * t + off)).cos()
                        + 0.2 * a2 * (tau * (1700.0 * t + off) + 1.0).cos())
                        as f32
                })
                .collect();
            let x = sa_gen::add_awgn(&Samples::from(x), 30.0, 91);
            let r = run(x, sr, Some((1200.0, 1900.0)));
            println!("drift {drift} a2 {a2}: {}", show(&r));
            check_order(&r);
            if r.best.is_some() && r.confidence > 0.45 {
                fails.push(format!("drift {drift} a2 {a2}: {}", show(&r)));
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// BPSK 300 Bd in 66 ms bursts every 0.37 s (duty 0.18): the clock and its gating sidelines
/// (Br ± k·g, within a few dB of each other) are no crowd; the clock is found.
#[test]
fn low_duty_bursty_psk_keeps_the_clock() {
    let sr = 8000.0;
    let x = psk(
        sr,
        1800.0,
        300.0,
        sa_gen::Constellation::Bpsk,
        sa_gen::Pulse::rrc(0.35),
        20.0,
        93,
    );
    let x = sa_gen::add_awgn(&bursts(&x, sr, 0.37, 0.066), 25.0, 94);
    let r = run(x, sr, Some((900.0, 2700.0)));
    println!("{}", show(&r));
    check_order(&r);
    assert!(
        r.best.is_some_and(|b| near(b.br, 300.0, 1e-4)),
        "{}",
        show(&r)
    );
}

/// NRZ PM at 300 bit/s with a 0.1 rad index: the residual carrier holds 99 % of the power,
/// but the clock line is strong on both detectors — a clock, not a steady tone.
#[test]
fn low_index_pm_keeps_the_clock() {
    let sr = 8000.0;
    let n = (20.0 * sr) as usize;
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let mut last = usize::MAX;
    let mut sym = 1.0;
    let x: Vec<f32> = (0..n)
        .map(|i| {
            let k = (i as f64 * 300.0 / sr) as usize;
            if k != last {
                last = k;
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                sym = if state & 1 == 0 { 1.0 } else { -1.0 };
            }
            let t = i as f64 / sr;
            (0.3 * (std::f64::consts::TAU * 1500.0 * t + 0.1 * sym).cos()) as f32
        })
        .collect();
    let x = sa_gen::add_awgn(&Samples::from(x), 30.0, 95);
    let r = run(x, sr, Some((1000.0, 2000.0)));
    println!("{}", show(&r));
    check_order(&r);
    assert!(
        r.best.is_some_and(|b| near(b.br, 300.0, 1e-4)) && r.confidence >= 0.8,
        "{}",
        show(&r)
    );
}

/// Two tones `a1·cos(2π·f1·t) + a2·cos(2π·f2·t)` drifting together by `drift` Hz/s, `secs`
/// long (no noise).
fn two_tones(sr: f64, secs: f64, f: (f64, f64), a: (f64, f64), drift: f64) -> Samples {
    let tau = std::f64::consts::TAU;
    let x: Vec<f32> = (0..(secs * sr) as usize)
        .map(|i| {
            let t = i as f64 / sr;
            let off = 0.5 * drift * t * t;
            (a.0 * (tau * (f.0 * t + off)).cos() + a.1 * (tau * (f.1 * t + off) + 1.0).cos()) as f32
        })
        .collect();
    Samples::from(x)
}

/// Two tones drifting together by 0.1 Hz/s beat at a steady 300 Hz, but smear over the
/// bins of the whole fragment's spectrum: no clock (or a capped one), in 12 s and 30 s.
#[test]
fn fast_drifting_tones_are_not_br() {
    let sr = 8000.0;
    let mut fails = Vec::new();
    for secs in [12.0, 30.0] {
        let x = sa_gen::add_awgn(
            &two_tones(sr, secs, (1400.0, 1700.0), (0.2, 0.06), 0.1),
            30.0,
            95,
        );
        let r = run(x, sr, Some((1200.0, 1900.0)));
        println!("{secs} s: {}", show(&r));
        check_order(&r);
        if r.best.is_some() && r.confidence > 0.45 {
            fails.push(format!("{secs} s: {}", show(&r)));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// Two tones keyed together in bursts (every 0.45 s, duty 0.13 and 0.6) beat at 300 Hz
/// inside each burst: a tone beat, not a clock. The noise is keyed too (silent gaps), or
/// fills the gaps.
#[test]
fn bursty_two_tones_are_not_br() {
    let sr = 8000.0;
    let mut fails = Vec::new();
    for on in [0.06, 0.27] {
        for keyed_noise in [true, false] {
            let x = two_tones(sr, 20.0, (1400.0, 1700.0), (0.2, 0.06), 0.0);
            let x = if keyed_noise {
                bursts(&sa_gen::add_awgn(&x, 30.0, 96), sr, 0.45, on)
            } else {
                sa_gen::add_awgn(&bursts(&x, sr, 0.45, on), 30.0, 96)
            };
            let r = run(x, sr, Some((1200.0, 1900.0)));
            println!("on {on} keyed noise {keyed_noise}: {}", show(&r));
            check_order(&r);
            if r.best.is_some() && r.confidence > 0.45 {
                fails.push(format!("on {on} keyed noise {keyed_noise}: {}", show(&r)));
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// DTMF-like bursts (697 + 1209 Hz, 70 ms on every 140 ms): their 512 Hz beat is no clock
/// (not even a capped one).
#[test]
fn dtmf_bursts_are_not_br() {
    let sr = 8000.0;
    let mut fails = Vec::new();
    for band in [None, Some((600.0, 1300.0))] {
        let x = two_tones(sr, 20.0, (697.0, 1209.0), (0.13, 0.13), 0.0);
        let x = sa_gen::add_awgn(&bursts(&x, sr, 0.14, 0.07), 28.0, 97);
        let r = run(x, sr, band);
        println!("{band:?}: {}", show(&r));
        check_order(&r);
        let beat = r.best.is_some_and(|b| near(b.br, 512.0, 1e-2));
        if beat || (r.best.is_some() && r.confidence > 0.45) {
            fails.push(format!("{band:?}: {}", show(&r)));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// Pseudo-OFDM (32 tones 31.25 Hz apart, 15.625 Bd half-sine symbols): the envelope dips at
/// every symbol boundary look like bursts of fewer than one period, but the smooth keying
/// envelope (no harmonics) is the clock, not a burst period.
#[test]
fn pseudo_ofdm_keying_is_the_clock() {
    let sr = 8000.0;
    let g = sa_gen::PseudoOfdmParams {
        sample_rate: sr,
        tones: 32,
        spacing: 31.25,
        first_freq: 1000.0,
        baud: 15.625,
        len: (10.0 * sr) as usize,
        amp: 0.3,
        complex: false,
        seed: 98,
    };
    let x = sa_gen::add_awgn(&sa_gen::pseudo_ofdm(&g), 20.0, 99);
    let r = run(x.clone(), sr, Some((800.0, 2200.0)));
    println!("{}", show(&r));
    check_order(&r);
    assert!(
        r.best.is_some_and(|b| near(b.br, 15.625, 1e-3)),
        "{}",
        show(&r)
    );
    // A 3 s fragment.
    let v = x.as_real().unwrap()[(2.0 * sr) as usize..(5.0 * sr) as usize].to_vec();
    let r = run(Samples::from(v), sr, Some((800.0, 2200.0)));
    println!("{}", show(&r));
    assert!(
        r.best.is_some_and(|b| near(b.br, 15.625, 1e-3)),
        "{}",
        show(&r)
    );
}
