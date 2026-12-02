//! QAM-16 workflow of SA article item101 (English; RU item99) on synthetic data: QAM-16 with
//! Br ≈ Fc (1336 Bd at 1336 Hz, 8 kHz) through a multipath channel at 20 dB SNR.
//!
//! * Harmonics (H-1…H-3, step 8 of `involution`): the candidate list contains the true
//!   carrier, flagged as the line at the band centre, with its sidelines N·Fc ± Br; the band
//!   centre comes from the clock feature (cyclic spectrum at Br), not from the tilted power.
//! * `auto` tries N = 12 (AUTO_ORDERS) and reports the candidates of every order.
//! * PhasePlane / ISD (P-20, P-31…P-33): without the corrector the carrier does not lock and
//!   the "try the ISD corrector" hint is given; the best of X^4 / X^8 / X^12 (`auto_degree`)
//!   locks and the hint disappears.

use sa_analysis::involution::{self, AUTO_ORDERS, HarmonicsParams};
use sa_analysis::isd::{self, IsdParams, IsdSession};
use sa_analysis::phaseplane::{self, ConstellationKind, DemodParams, ISD_HINT};
use sa_core::{Selection, Signal};
use sa_dsp::no_progress;
use sa_gen::{Constellation, Pulse, ShapedExtra, ShapedParams};

const SR: f64 = 8000.0;
const FC: f64 = 1336.0;
const BR: f64 = 1336.0;

/// The channel of the synthetic "HF" record: fractional echoes, so the band is tilted
/// (several dB across it) and the symbols are smeared over ~2 symbols.
fn channel() -> Vec<(f64, (f64, f64))> {
    vec![(0.0, (1.0, 0.0)), (0.7, (0.6, 0.25)), (1.8, (-0.3, 0.15))]
}

fn qam16(ch: Vec<(f64, (f64, f64))>, seed: u64) -> Signal {
    let p = ShapedParams {
        constellation: Constellation::Qam16,
        pulse: Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: FC,
        baud: BR,
        len: 88_000, // 11 s, as the article's record
        amp: 0.3,
        complex: false,
        seed,
    };
    let e = ShapedExtra {
        channel: ch,
        ..ShapedExtra::default()
    };
    Signal::new(
        sa_gen::add_awgn(&sa_gen::shaped_with(&p, &e), 20.0, seed + 1),
        SR,
        "qam16",
    )
}

fn band() -> Selection {
    Selection::default().with_freq(400.0, 2300.0)
}

#[test]
fn harmonics_lists_the_true_carrier_at_the_band_centre() {
    let s = qam16(channel(), 3);
    for n in [4u32, 12] {
        for br in [Some(BR), None] {
            let r = involution::harmonics(
                &s,
                &band(),
                &HarmonicsParams {
                    n,
                    br,
                    ..HarmonicsParams::default()
                },
                &no_progress,
            )
            .unwrap();
            let lines: Vec<String> = r
                .candidates
                .iter()
                .map(|c| {
                    format!(
                        "{:.2}{}{} {:.1}dB",
                        c.carrier,
                        if c.at_centre { "*" } else { "" },
                        if c.chosen { "!" } else { "" },
                        c.prominence_db
                    )
                })
                .collect();
            println!(
                "X^{n} br {br:?}: centre {:?}, several {}, {lines:?}",
                r.centre, r.several_lines
            );
            let c = r
                .candidates
                .iter()
                .find(|c| (c.carrier - FC).abs() < 0.05)
                .unwrap_or_else(|| panic!("X^{n}: no candidate at {FC}: {lines:?}"));
            assert!(c.at_centre, "X^{n}, br {br:?}: {lines:?}");
            // Sidelines N·Fc ± Br stand out of the noise (≥ 6 dB).
            let (lo, hi) = c.side_db.expect("Br known");
            assert!(lo.max(hi) >= 6.0, "X^{n}: sidelines {lo} / {hi}");
            // The band centre is the clock feature's: within the flag's tolerance
            // (min(Br/(2N), 0.06·Br)) of the carrier.
            let ctr = r.centre.unwrap();
            assert!(
                (ctr - FC).abs() < involution::centre_tol(BR, n),
                "X^{n}: centre {ctr}"
            );
            // With the known Br the chosen line is the carrier and nothing to warn about.
            if br.is_some() {
                let l = r.line.unwrap();
                assert!((l.carrier - FC).abs() < 0.05, "X^{n}: line {}", l.carrier);
                assert!(c.chosen);
            }
        }
    }
}

#[test]
fn auto_tries_12_and_reports_candidates() {
    assert!(AUTO_ORDERS.contains(&12));
    let s = qam16(channel(), 3);
    let a = involution::auto_with(&s, &band(), Some(BR), &no_progress).unwrap();
    println!(
        "auto: n-Ary {:?} order {:?} carrier {:?} QAM {} advice {:?}",
        a.n_ary,
        a.order,
        a.carrier,
        a.qam_hint,
        a.advice()
    );
    // QAM-16: n-Ary 4 with the QAM hint, the carrier from the chosen line.
    assert_eq!(a.n_ary, Some(4));
    assert!(a.qam_hint);
    assert!((a.carrier.unwrap() - FC).abs() < 0.05);
    // Every tried order with lines lists the true carrier among them.
    let o = a.chosen().unwrap();
    assert!(
        o.candidates
            .iter()
            .any(|c| (c.carrier - FC).abs() < 0.05 && c.at_centre)
    );
}

fn demod_params() -> DemodParams {
    DemodParams {
        carrier: FC,
        br: BR,
        kind: ConstellationKind::Qam16,
        n_ary: 16,
        rrc: Some(0.35),
        trajectory_symbols: 0,
        ..DemodParams::default()
    }
}

#[test]
fn isd_at_degree_12_locks_and_the_hint_goes() {
    let s = qam16(channel(), 7);
    let dp = demod_params();
    let plain = phaseplane::demodulate(&s, &Selection::default(), &dp, &no_progress).unwrap();
    println!(
        "plain: MER {:.2} dB, carrier locked {}, clock locked {}",
        plain.stats.mer_db, plain.stats.carrier_locked, plain.stats.clock_locked
    );
    assert!(!plain.stats.carrier_locked);
    // Clock known (Br from ADP): the hint is given.
    assert_eq!(phaseplane::isd_hint(&plain, true), Some(ISD_HINT));
    // Without a known clock and without clock lock: no hint.
    if !plain.stats.clock_locked {
        assert_eq!(phaseplane::isd_hint(&plain, false), None);
    }
    let ip = IsdParams {
        carrier: FC,
        br: BR,
        am: false,
        xn: true,
        degree: 12,
        blocks: 30,
        kind: ConstellationKind::Qam16,
        n_ary: 16,
        rrc: Some(0.35),
        ..IsdParams::default()
    };
    // Degree 12, six single Auto steps (the article's semi-automatic corrector).
    let mut ses = IsdSession::new(&s, &Selection::default(), &ip, &no_progress).unwrap();
    let base = ses.clone();
    for _ in 0..6 {
        ses.step();
    }
    let r12 = ses
        .demodulate_corrected(&dp, &no_progress, &mut |_| {})
        .unwrap();
    println!(
        "X^12: MER {:.2} dB, locked {}",
        r12.stats.mer_db, r12.stats.carrier_locked
    );
    assert!(r12.stats.carrier_locked && r12.stats.clock_locked);
    assert!(r12.stats.mer_db > plain.stats.mer_db + 4.0);
    assert_eq!(phaseplane::isd_hint(&r12, true), None);
    // Auto-ISD: the best of 4 / 8 / 12 locks too, never worse than degree 12 alone by more
    // than the preference margin.
    let a = isd::auto_degree(&base, &isd::AUTO_DEGREES, 6, &no_progress).unwrap();
    println!("auto degree: {:?} → X^{}", a.trials, a.degree);
    assert_eq!(a.trials.len(), 3);
    assert!(isd::AUTO_DEGREES.contains(&a.degree));
    let best = a
        .trials
        .iter()
        .map(|t| t.best_mer)
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(a.session.best_mer() >= best - isd::AUTO_DEGREE_MARGIN_DB - 1e-9);
    let ra = a
        .session
        .demodulate_corrected(&dp, &no_progress, &mut |_| {})
        .unwrap();
    assert!(ra.stats.carrier_locked, "auto: MER {}", ra.stats.mer_db);
    assert_eq!(phaseplane::isd_hint(&ra, true), None);
}

#[test]
fn no_hint_for_a_clean_lock_or_a_high_mer() {
    // The same QAM-16 without the channel locks at once: no hint.
    let s = qam16(Vec::new(), 9);
    let r =
        phaseplane::demodulate(&s, &Selection::default(), &demod_params(), &no_progress).unwrap();
    assert!(r.stats.carrier_locked, "MER {}", r.stats.mer_db);
    assert_eq!(phaseplane::isd_hint(&r, true), None);
    // n-Ary 1 (carrier PLL off): never.
    let p = DemodParams {
        kind: ConstellationKind::Psk,
        n_ary: 1,
        ..demod_params()
    };
    let r = phaseplane::demodulate(&s, &Selection::default(), &p, &no_progress).unwrap();
    assert_eq!(phaseplane::isd_hint(&r, true), None);
}
