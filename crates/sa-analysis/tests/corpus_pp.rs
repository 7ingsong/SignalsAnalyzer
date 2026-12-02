//! corpus-pp: PhasePlane / ADP gaps found against the SA article corpus (sa_articles/RESULTS.md).
//!
//! 1. Digital silence: the clock-recovery loop must always advance and stay NaN-free (DCF77
//!    signal234_f.wav ends with 0.58 s of zeros; `sa demod psk` hung on it).

use sa_analysis::isd::{IsdParams, IsdSession};
use sa_analysis::phaseplane::{self, ConstellationKind, DemodParams};
use sa_core::{Samples, Selection, Signal};
use sa_dsp::no_progress;
use sa_gen::{Constellation, Pulse, ShapedParams};

const SR: f64 = 8000.0;

fn qpsk(len: usize, seed: u64) -> Vec<f32> {
    let p = ShapedParams {
        constellation: Constellation::Qpsk,
        pulse: Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: 1800.0,
        baud: 1200.0,
        len,
        amp: 0.3,
        complex: false,
        seed,
    };
    let s = sa_gen::add_awgn(&sa_gen::shaped(&p), 25.0, seed + 1);
    match s {
        Samples::Real(v) => v.to_vec(),
        Samples::Complex(_) => unreachable!(),
    }
}

fn params(clock: bool) -> DemodParams {
    DemodParams {
        carrier: 1800.0,
        br: 1200.0,
        n_ary: 4,
        clock_recovery: clock,
        trajectory_symbols: 0,
        ..DemodParams::default()
    }
}

/// Runs `f` on a thread and fails if it takes longer than `secs` (a hang would otherwise
/// block the test run forever).
fn within<T: Send + 'static>(secs: u64, f: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(f());
    });
    rx.recv_timeout(std::time::Duration::from_secs(secs))
        .expect("did not finish in time (hang)")
}

fn all_finite(r: &phaseplane::DemodResult) -> bool {
    r.symbols
        .iter()
        .all(|s| s.z.is_finite() && s.phase_err.is_finite() && s.timing_err.is_finite())
        && r.stats.final_br.is_finite()
        && r.stats.final_carrier_hz.is_finite()
}

#[test]
fn all_zero_input_finishes_nan_free() {
    for (kind, n_ary) in [
        (ConstellationKind::Psk, 2),
        (ConstellationKind::Psk, 4),
        (ConstellationKind::Qam16, 16),
    ] {
        let r = within(20, move || {
            let s = Signal::new(Samples::Real(vec![0.0f32; 24_000].into()), SR, "zeros");
            let p = DemodParams {
                kind,
                n_ary,
                ..params(true)
            };
            phaseplane::demodulate(&s, &Selection::default(), &p, &no_progress).unwrap()
        });
        // One symbol per 1/Br, all finite.
        let want = 24_000.0 / SR * 1200.0;
        assert!(
            (r.stats.symbols as f64 - want).abs() < 0.05 * want,
            "{kind:?}: {} symbols",
            r.stats.symbols
        );
        assert!(all_finite(&r), "{kind:?}");
        assert!(!r.stats.carrier_locked && !r.stats.clock_locked);
        // No "try the ISD corrector" hint on silence.
        assert_eq!(phaseplane::isd_hint(&r, true), None);
    }
}

#[test]
fn zero_gaps_and_tail_keep_the_loops_and_lock() {
    // 2 s of QPSK, 0.5 s of zeros, 2 s of QPSK, 0.6 s zero tail.
    let a = qpsk(16_000, 3);
    let mut x = a.clone();
    x.extend(std::iter::repeat_n(0.0, 4000));
    x.extend(qpsk(16_000, 5));
    x.extend(std::iter::repeat_n(0.0, 4800));
    let r = within(20, move || {
        let s = Signal::new(Samples::Real(x.into()), SR, "gaps");
        phaseplane::demodulate(&s, &Selection::default(), &params(true), &no_progress).unwrap()
    });
    assert!(all_finite(&r));
    let want = 40_800.0 / SR * 1200.0;
    assert!((r.stats.symbols as f64 - want).abs() < 0.03 * want);
    // Br is not dragged by the silence.
    assert!(
        (r.stats.final_br - 1200.0).abs() < 1.0,
        "{}",
        r.stats.final_br
    );
    assert!(r.stats.clock_locked, "{:?}", r.stats);
}

#[test]
fn nan_samples_do_not_hang() {
    let mut x = qpsk(16_000, 7);
    x[5000] = f32::NAN;
    x[9000] = f32::INFINITY;
    let r = within(20, move || {
        let s = Signal::new(Samples::Real(x.into()), SR, "nan");
        phaseplane::demodulate(&s, &Selection::default(), &params(true), &no_progress).unwrap()
    });
    assert!(r.stats.symbols > 1000);
    assert!(r.stats.final_br.is_finite());
}

#[test]
fn isd_on_silence_finishes() {
    within(30, || {
        let s = Signal::new(Samples::Real(vec![0.0f32; 80_000].into()), SR, "zeros");
        let ip = IsdParams {
            carrier: 1800.0,
            br: 1200.0,
            training: 4000,
            ..IsdParams::default()
        };
        let mut ses = IsdSession::new(&s, &Selection::default(), &ip, &no_progress).unwrap();
        for _ in 0..2 {
            ses.step();
        }
        let r = ses
            .demodulate_corrected(&params(true), &no_progress, &mut |_| {})
            .unwrap();
        assert!(r.stats.final_br.is_finite());
    });
}

// ---------------------------------------------------------------- 2. AFC after the corrector

/// Once the corrector's decisions are reliable, the Corr-ON demodulation starts from its
/// residual carrier with the coarse AFC off (item82: the AFC jumped −69.9 Hz after AM-ISD).
#[test]
fn corrected_demod_skips_the_afc_when_reliable() {
    let p = ShapedParams {
        constellation: Constellation::Qpsk,
        pulse: Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: 1800.0,
        baud: 1200.0,
        len: 120_000,
        amp: 0.3,
        complex: false,
        seed: 21,
    };
    let e = sa_gen::ShapedExtra {
        channel: vec![
            (0.0, (1.0, 0.0)),
            (1.0, (0.45 * 0.7f64.cos(), 0.45 * 0.7f64.sin())),
            (2.0, (-0.25, 0.0)),
        ],
        ..Default::default()
    };
    let s = Signal::new(
        sa_gen::add_awgn(&sa_gen::shaped_with(&p, &e), 25.0, 22),
        SR,
        "isi",
    );
    let ip = IsdParams {
        carrier: 1800.0,
        br: 1200.0,
        am: true,
        xn: false,
        blocks: 30,
        training: 4000,
        ..IsdParams::default()
    };
    let mut ses = IsdSession::new(&s, &Selection::default(), &ip, &no_progress).unwrap();
    for _ in 0..5 {
        ses.step();
    }
    assert!(ses.decisions_reliable(), "best MER {}", ses.best_mer());
    let r = ses
        .demodulate_corrected(&params(true), &no_progress, &mut |_| {})
        .unwrap();
    assert_eq!(r.stats.afc_offset_hz, None);
    assert!(r.stats.carrier_locked, "{:?}", r.stats);
    assert!((r.stats.final_carrier_hz - 1800.0).abs() < 0.5);
}

// ---------------------------------------------------------------- 3. ADP

use sa_analysis::measure::{self, AdpParams};

/// A phase-detector output (values in Hz): 4-level FSK at 4800 Bd (C4FM levels ±600 /
/// ±1800 Hz, smoothed) at 48 kHz. With `hz_scale` ADP measures the double half-wave and
/// finds 4800 (item193: 2.79 Bd before).
#[test]
fn adp_on_a_phase_detector_output() {
    let (sr, br) = (48_000.0, 4800.0);
    let n = 48_000 * 4;
    let mut rng = sa_gen::Rng::new(5);
    let levels = [-1800.0, -600.0, 600.0, 1800.0];
    let nsym = (n as f64 * br / sr) as usize + 2;
    let sym: Vec<f64> = (0..nsym)
        .map(|_| levels[(rng.next_u64() % 4) as usize])
        .collect();
    // Raised-cosine transitions between the symbol levels, plus a slow wander and noise.
    let sps = sr / br;
    let x: Vec<f32> = (0..n)
        .map(|i| {
            let t = i as f64 / sps;
            let k = t.floor() as usize;
            let u = t - k as f64;
            let w = 0.5 - 0.5 * (std::f64::consts::PI * u).cos();
            let f = sym[k] * (1.0 - w) + sym[k + 1] * w;
            let wander = 150.0 * (std::f64::consts::TAU * 2.8 * i as f64 / sr).sin();
            (f + wander + 80.0 * ((rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64 - 0.5)) as f32
        })
        .collect();
    let s = Signal::new(Samples::Real(x.into()), sr, "pd");
    let p = AdpParams {
        hz_scale: true,
        ..AdpParams::default()
    };
    let r = measure::adp(&s, &Selection::default(), &p, &no_progress).unwrap();
    let b = r.best.unwrap().br;
    assert!((b - br).abs() < 1e-3 * br, "{r:?}");
}

/// A burst structure (frames at 37 Hz, not a sub-multiple of Br — GSM: 270833/1733.34 =
/// 156.25) on a 2000 Bd QPSK: the default range must not return the burst rate (item281:
/// 1733 Hz instead of 270833).
#[test]
fn adp_default_range_skips_a_burst_rate() {
    let sr = 48_000.0;
    let p = ShapedParams {
        constellation: Constellation::Qpsk,
        pulse: Pulse::rrc(0.35),
        sample_rate: sr,
        carrier: 9000.0,
        baud: 2000.0,
        len: 48_000 * 3,
        amp: 0.3,
        complex: false,
        seed: 31,
    };
    let x = match sa_gen::shaped(&p) {
        Samples::Real(v) => v.to_vec(),
        Samples::Complex(_) => unreachable!(),
    };
    // 37 Hz bursts with 25 % guard time and 1 ms raised-cosine ramps (as GSM's power ramps).
    let period = (sr / 37.0) as usize;
    let ramp = (sr * 1e-3) as usize;
    let on = period * 3 / 4;
    let gate = |k: usize| -> f32 {
        let w = |u: usize| 0.5 - 0.5 * (std::f64::consts::PI * u as f64 / ramp as f64).cos();
        (if k < ramp {
            w(k)
        } else if k < on - ramp {
            1.0
        } else if k < on {
            w(on - k)
        } else {
            0.0
        }) as f32
    };
    let gated: Vec<f32> = x
        .iter()
        .enumerate()
        .map(|(i, &v)| v * gate(i % period))
        .collect();
    let s = Signal::new(
        sa_gen::add_awgn(&Samples::Real(gated.into()), 30.0, 32),
        sr,
        "burst",
    );
    let r = measure::adp(
        &s,
        &Selection::default(),
        &AdpParams::default(),
        &no_progress,
    )
    .unwrap();
    let b = r.best.unwrap().br;
    assert!((b - 2000.0).abs() < 2.0, "{:?}", r.candidates);
}

// ---------------------------------------------------------------- 4. low-index PSK clock

/// A carrier-dominated ±15° PSK (DCF77-like) tracks its clock: the Gardner gain is restored
/// by the modulation share (Br drifted by 0.07 % on DCF77 before). The lock indicator is not
/// asserted: the modulation power at the strobes is < 1 dB above half a symbol off (known
/// limitation, corpus gap `gap_item142_dcf77_clock_lock`).
#[test]
fn low_index_psk_clock_tracks() {
    let syms = sa_gen::shaped_symbols(&ShapedParams {
        constellation: Constellation::Bpsk,
        pulse: Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: 1500.0,
        baud: 645.848,
        len: 8000 * 12,
        amp: 0.3,
        complex: false,
        seed: 41,
    });
    let pts: Vec<(f64, f64)> = syms
        .iter()
        .map(|&b| {
            let a = if b == 0 { 15f64 } else { -15f64 }.to_radians();
            (a.cos(), a.sin())
        })
        .collect();
    let p = ShapedParams {
        constellation: Constellation::Bpsk,
        pulse: Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: 1500.0,
        baud: 645.848,
        len: 8000 * 12,
        amp: 0.3,
        complex: false,
        seed: 41,
    };
    let e = sa_gen::ShapedExtra {
        symbols: Some(pts),
        ..Default::default()
    };
    let s = Signal::new(
        sa_gen::add_awgn(&sa_gen::shaped_with(&p, &e), 25.0, 42),
        SR,
        "lowpm",
    );
    let dp = DemodParams {
        carrier: 1500.0,
        br: 645.848 * 1.0002,
        n_ary: 2,
        trajectory_symbols: 0,
        ..DemodParams::default()
    };
    let r = phaseplane::demodulate(&s, &Selection::default(), &dp, &no_progress).unwrap();
    println!("{:?}", r.stats);
    assert!(
        (r.stats.final_br - 645.848).abs() < 1e-4 * 645.848,
        "Br {}",
        r.stats.final_br
    );
}

/// Review of corpus-pp: an unmodulated carrier must not report a clock lock (a
/// modulation-component metric read ≈ 2 dB on a pure tone and locked; it was removed).
#[test]
fn pure_tone_does_not_lock_the_clock() {
    for (sr, br) in [(48_000.0, 2400.0), (8000.0, 1200.0)] {
        for seed in 1..=4u64 {
            let len = (sr * 1.25) as usize;
            let x = sa_gen::add_awgn(&sa_gen::tone(sr, len, 1803.0, 0.3, 0.0), 40.0, seed);
            let s = Signal::new(x, sr, "tone");
            let dp = DemodParams {
                carrier: 1800.0,
                br,
                n_ary: 2,
                trajectory_symbols: 0,
                ..DemodParams::default()
            };
            let r = phaseplane::demodulate(&s, &Selection::default(), &dp, &no_progress).unwrap();
            assert!(
                !r.stats.clock_locked,
                "{sr} Hz / {br} Bd seed {seed}: {:?}",
                r.stats
            );
        }
    }
}
