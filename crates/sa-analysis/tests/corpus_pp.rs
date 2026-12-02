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
    assert!((r.stats.final_br - 1200.0).abs() < 1.0, "{}", r.stats.final_br);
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
