//! fix6: ISD corrector as SA's help describes it (item25/item29: `Auto` = one correction
//! step, repeated presses keep improving; AM mode works "by the clock frequency"; Corr-ON →
//! `Start` demodulates the corrected signal; `Reset` = corrector off).
//!
//! Regressions of the user report: (a) after the first Step every further Step was a no-op
//! (the line search's μ stayed at its 1e-6 floor; the gradient ignored the output's power
//! normalization, so on a constant-envelope signal no step lowered the cost); (b) AM mode
//! showed the X^N spectrum instead of the clock line; (c) Start ignored the correction;
//! (d) a Step that lowered the MER stayed applied.

use sa_analysis::isd::{IsdParams, IsdSession};
use sa_analysis::phaseplane::{self, ConstellationKind, DemodParams, PllSpeed};
use sa_core::{Selection, Signal};
use sa_dsp::no_progress;
use sa_gen::{Constellation, Pulse, ShapedExtra, ShapedParams};

const SR: f64 = 8000.0;
const BR: f64 = 1200.0;
const FC: f64 = 1800.0;

/// QPSK (RRC 0.35) through the symbol-spaced channel `[1, 0.45·e^{j0.7}, −0.25]`, 25 dB.
fn isi_qpsk(seed: u64) -> Signal {
    let p = ShapedParams {
        constellation: Constellation::Qpsk,
        pulse: Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: FC,
        baud: BR,
        len: 120_000,
        amp: 0.3,
        complex: false,
        seed,
    };
    let extra = ShapedExtra {
        channel: vec![
            (0.0, (1.0, 0.0)),
            (1.0, (0.45 * 0.7f64.cos(), 0.45 * 0.7f64.sin())),
            (2.0, (-0.25, 0.0)),
        ],
        ..ShapedExtra::default()
    };
    Signal::new(
        sa_gen::add_awgn(&sa_gen::shaped_with(&p, &extra), 25.0, seed + 1),
        SR,
        "isi",
    )
}

fn session(s: &Signal, am: bool, xn: bool, degree: u32, blocks: usize) -> IsdSession {
    let ip = IsdParams {
        carrier: FC,
        br: BR,
        am,
        xn,
        degree,
        blocks,
        // Blind criteria only: no decision-directed switch, which restarts μ by itself.
        improved: false,
        training: 4000,
        ..IsdParams::default()
    };
    IsdSession::new(s, &Selection::default(), &ip, &no_progress).unwrap()
}

/// (a) Repeated single Steps (the `Auto` button) keep improving the MER on an ISI channel in
/// both modes, and a Step never leaves the MER below the best so far.
#[test]
fn repeated_auto_steps_keep_improving() {
    let s = isi_qpsk(11);
    for (am, xn) in [(false, true), (true, false)] {
        let mut ses = session(&s, am, xn, 4, 3);
        let before = ses.mer_before();
        let mut mers = Vec::new();
        for _ in 0..8 {
            let st = ses.step();
            mers.push(st.mer_db);
        }
        println!("am {am} xn {xn}: before {before:.2} → {mers:.2?}");
        assert!(mers[0] > before, "first step: {before} → {}", mers[0]);
        // Progress continues after the first Step (was: every later Step a no-op).
        assert!(
            mers[7] > mers[0] + 1.0,
            "am {am}: later steps had no effect: {mers:?}"
        );
        // Never below the best so far (rollback).
        let mut best = before;
        for m in &mers {
            assert!(*m >= best - 0.1 - 1e-9, "MER {m} below the best {best}");
            best = best.max(*m);
        }
        let line = ses.status_line().unwrap();
        assert!(line.contains("ISD step 8"), "{line}");
    }
}

/// (a) A constant-envelope (MSK) input: the AM criterion's exact gradient of the normalized
/// output lowers the cost on every Step (the old gradient found no descent at all).
#[test]
fn normalized_gradient_descends_on_a_constant_envelope_signal() {
    let p = sa_gen::MskParams {
        sample_rate: SR,
        carrier: FC,
        baud: BR,
        len: 60_000,
        amp: 0.3,
        bt: Some(0.3),
        complex: false,
        seed: 4,
    };
    let s = Signal::new(sa_gen::add_awgn(&sa_gen::msk(&p), 25.0, 5), SR, "gmsk");
    let mut ses = session(&s, true, false, 4, 10);
    let c1 = ses.step().cost_db;
    let c2 = ses.step().cost_db;
    let c3 = ses.step().cost_db;
    println!("GMSK AM costs: {c1:.3} {c2:.3} {c3:.3}");
    assert!(c1 < -0.1, "first step did not move: {c1}");
    assert!(c3 < c1 - 0.01, "later steps did not move: {c1} {c2} {c3}");
}

/// (b) AM mode works "by the clock frequency": it corrects the ISI channel without using the
/// carrier, and its display is the envelope spectrum with the clock line at Br.
#[test]
fn am_mode_corrects_and_shows_the_clock_line() {
    let s = isi_qpsk(21);
    let mut ses = session(&s, true, false, 4, 10);
    let before = ses.mer_before();
    for _ in 0..4 {
        ses.step();
    }
    let after = ses.best_mer();
    println!("AM: {before:.1} → {after:.1} dB");
    assert!(after > before + 6.0, "{before} → {after}");
    let (spec, lines) = ses.mode_spectrum().unwrap();
    assert_eq!(lines, [0.0, BR, BR]);
    // The clock line: the level at Br stands out of its neighbourhood (±Br/4).
    let k = spec.bin_of(BR).round() as usize;
    let peak = (k.saturating_sub(2)..=k + 2)
        .map(|i| spec.db[i])
        .fold(f32::NEG_INFINITY, f32::max);
    let w = (0.25 * BR / spec.df) as usize;
    let mut around: Vec<f32> = (k - w..k - w / 2)
        .chain(k + w / 2..k + w)
        .map(|i| spec.db[i])
        .collect();
    around.sort_by(f32::total_cmp);
    let floor = around[around.len() / 2];
    println!("clock line {peak:.1} dB over {floor:.1} dB");
    assert!(peak > floor + 10.0, "no clock line: {peak} vs {floor}");
    // X^N mode keeps the X^N display.
    ses.set_mode(false, true, 4, false);
    let (_, l) = ses.mode_spectrum().unwrap();
    assert!((l[1] - l[0] + BR).abs() < 1e-9);
}

/// (d) A Step that lowers the MER is rolled back to the best taps: on a clean QPSK record
/// the wrong degree X^5 can only distort the output (QPSK's `y⁵` is not constant).
#[test]
fn a_step_that_lowers_the_mer_is_rolled_back() {
    let p = ShapedParams {
        constellation: Constellation::Qpsk,
        pulse: Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: FC,
        baud: BR,
        len: 120_000,
        amp: 0.3,
        complex: false,
        seed: 31,
    };
    let s = Signal::new(sa_gen::add_awgn(&sa_gen::shaped(&p), 25.0, 32), SR, "clean");
    let mut ses = session(&s, false, true, 5, 10);
    let before = ses.mer_before();
    let mut rolled = 0;
    for _ in 0..3 {
        let st = ses.step();
        println!(
            "X^5 step {}: MER {:.3} (before {before:.3}) rolled back {}",
            st.step, st.mer_db, st.rolled_back
        );
        assert!(st.mer_db >= ses.best_mer() - 0.1 - 1e-9);
        if st.rolled_back {
            rolled += 1;
            assert_eq!(ses.taps(), ses.saved_taps(), "rolled back to the best taps");
            assert!(ses.status_line().unwrap().contains("rolled back"));
        }
    }
    assert!(rolled >= 1, "no rollback");
    // After a rollback the next Step stays at the reduced relative step for all its
    // iterations (review: ×1.25 per success used to grow it back and retrace the path).
    let mut ses = session(&s, false, true, 5, 10);
    let r = ses.step();
    assert!(r.rolled_back);
    let next = ses.step();
    assert!(next.mu <= r.mu + 1e-15, "μ {} grew past {}", next.mu, r.mu);
    assert!(ses.best_mer() >= before - 1e-9);
}

/// (c) Corr-ON: `Start` demodulates the corrected signal. The result reports the document's
/// Carrier / BR (tracked values mapped back) and a much better MER than the original.
#[test]
fn start_with_corr_on_demodulates_the_corrected_signal() {
    let s = isi_qpsk(41);
    let mut ses = session(&s, true, false, 4, 10);
    for _ in 0..4 {
        ses.step();
    }
    let dp = DemodParams {
        carrier: FC,
        br: BR,
        n_ary: 4,
        kind: ConstellationKind::Psk,
        pll: PllSpeed::Medium,
        ..DemodParams::default()
    };
    let plain = phaseplane::demodulate(&s, &Selection::default(), &dp, &no_progress).unwrap();
    let mut last = None;
    let corr = ses
        .demodulate_corrected(&dp, &no_progress, &mut |t| last = Some(t))
        .unwrap();
    println!(
        "plain MER {:.1} dB, corrected {:.1} dB, final carrier {:.3}",
        plain.stats.mer_db, corr.stats.mer_db, corr.stats.final_carrier_hz
    );
    assert!(corr.stats.carrier_locked);
    assert!(corr.stats.mer_db > plain.stats.mer_db + 6.0);
    // Same parameters as asked for (the window's "is this result current" check).
    assert_eq!(corr.params, dp);
    // Carrier / BR in document units.
    assert!((corr.stats.final_carrier_hz - FC).abs() < 1.0);
    assert!((corr.tracked_final().carrier_hz - FC).abs() < 1.0);
    assert!((corr.tracked_final().br - BR).abs() < 0.01);
    assert!((last.unwrap().carrier_hz - FC).abs() < 1.0);
    assert!(
        corr.symbols
            .iter()
            .skip(500)
            .all(|x| (f64::from(x.freq_hz) - FC).abs() < 20.0)
    );
    // Fields that already hold the tracked carrier (after a Start run): no double counting.
    let mut dp2 = dp;
    dp2.carrier = corr.tracked_final().carrier_hz;
    let again = ses
        .demodulate_corrected(&dp2, &no_progress, &mut |_| {})
        .unwrap();
    assert!((again.stats.final_carrier_hz - FC).abs() < 1.0);
}

/// The corrected signal is computed once per set of saved taps and shared by the session's
/// clones (the app's jobs get clones): `Start` after `Start` reuses it; a step recomputes it.
#[test]
fn corrected_signal_is_cached_per_taps() {
    let s = isi_qpsk(51);
    let mut ses = session(&s, true, false, 4, 10);
    ses.step();
    let ptr = |sig: &Signal| match &sig.samples {
        sa_core::Samples::Complex(c) => c.as_ptr() as usize,
        sa_core::Samples::Real(r) => r.as_ptr() as usize,
    };
    let a = ses.corrected_signal(&no_progress).unwrap();
    let clone = ses.clone();
    let b = clone.corrected_signal(&no_progress).unwrap();
    assert_eq!(ptr(&a), ptr(&b), "the clone reuses the cached signal");
    ses.step();
    let c = ses.corrected_signal(&no_progress).unwrap();
    assert_ne!(ptr(&a), ptr(&c), "new taps: recomputed");
}
