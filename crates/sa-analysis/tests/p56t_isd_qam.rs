//! Tester, P-31…P-33 (ISD corrector on QAM: residual carrier from the periodogram peak of
//! y⁴, X^N phase reference unwrapped along the span) and P-56 (X^N degree hint for QAM).
//!
//! - Golden: QAM-16/32/64 through a multipath channel with a residual carrier offset (0.5 Hz
//!   at 2400 Bd, 2 Hz at 4800 Bd, −1 Hz at 2400 Bd), a static phase and AWGN at 15…25 dB,
//!   corrected in X^N mode at N = 12, 16, 24, 28: the MER improves by ≥ 6 dB to a floor per
//!   constellation. Before these fixes (main fa8fb0d) the same records ended at 11…18 dB
//!   (QAM-16), ≈ 15 dB (QAM-32) and ≈ 16 dB (QAM-64).
//! - PSK-4/8 (AM, X^N, AM + X^N) give the figures main gave (pinned below; the QAM changes do
//!   not touch the PSK path).
//! - P-56 hint: line shares, suggestions, the session's hint per mode; edge cases (short span,
//!   N not a multiple of 4, X^32 on QAM-32 still runs, π/4-DQPSK and AM never hint).

use sa_analysis::isd::{self, IsdParams, IsdSession};
use sa_analysis::phaseplane::{Constellation, ConstellationKind};
use sa_core::{Complex32, Samples, Selection, Signal};
use sa_dsp::no_progress;

const FC: f64 = 1000.0;

fn gen_kind(k: ConstellationKind) -> sa_gen::Constellation {
    match k {
        ConstellationKind::Qam16 => sa_gen::Constellation::Qam16,
        ConstellationKind::Qam32 => sa_gen::Constellation::Qam32,
        ConstellationKind::Qam64 => sa_gen::Constellation::Qam64,
        _ => unreachable!("QAM only"),
    }
}

/// The multipath channel: [1, 0.45·e^{j0.7}, −0.25] at 0 / 1 / 2 symbols.
fn channel() -> Vec<(f64, (f64, f64))> {
    vec![
        (0.0, (1.0, 0.0)),
        (1.0, (0.45 * 0.7f64.cos(), 0.45 * 0.7f64.sin())),
        (2.0, (-0.25, 0.0)),
    ]
}

/// Complex QAM at 4 samples per symbol (RRC 0.35), carrier `FC + offset`, rotated by `rot`,
/// through [`channel`], AWGN at `snr` dB (full band; Es/N0 ≈ snr + 6 dB).
fn qam_signal(
    kind: ConstellationKind,
    br: f64,
    nsym: usize,
    (offset, rot): (f64, f64),
    snr: f64,
    seed: u64,
) -> Signal {
    let sr = 4.0 * br;
    let p = sa_gen::ShapedParams {
        constellation: gen_kind(kind),
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: sr,
        carrier: FC + offset,
        baud: br,
        len: nsym * 4,
        amp: 0.3,
        complex: true,
        seed,
    };
    let extra = sa_gen::ShapedExtra {
        channel: channel(),
        ..Default::default()
    };
    let Samples::Complex(x) = sa_gen::add_awgn(&sa_gen::shaped_with(&p, &extra), snr, seed + 1)
    else {
        unreachable!("complex signal")
    };
    let r = Complex32::from_polar(1.0, rot as f32);
    let x: Vec<Complex32> = x.iter().map(|v| v * r).collect();
    Signal::new(Samples::Complex(x.into()), sr, "qam")
}

fn xn_params(kind: ConstellationKind, br: f64, n: u32) -> IsdParams {
    IsdParams {
        carrier: FC,
        br,
        am: false,
        xn: true,
        degree: n,
        kind,
        n_ary: 4,
        training: 4000,
        ..IsdParams::default()
    }
}

fn run(s: &Signal, p: &IsdParams, steps: usize) -> IsdSession {
    let mut ses = IsdSession::new(s, &Selection::default(), p, &no_progress).unwrap();
    ses.auto(steps, &no_progress).unwrap();
    ses
}

/// P-31…P-33 golden: X^N on QAM-16/32/64 at the degrees with a usable line, with a residual
/// carrier and a static phase. Floors are ≈ 0.7…1 dB under the measured figures (QAM-16 at
/// 15 dB 16.7…17.4, QAM-32 at 20 dB 19.5…20.3, QAM-64 at 25 dB 20.5…21.0 dB).
#[test]
fn qam_xn_corrects_with_offset_and_static_phase() {
    let mut bad = Vec::new();
    for (kind, snr, floor) in [
        (ConstellationKind::Qam16, 15.0, 16.0),
        (ConstellationKind::Qam32, 20.0, 19.0),
        (ConstellationKind::Qam64, 25.0, 19.5),
    ] {
        for (br, off_rot) in [
            (2400.0, (0.5, 0.3)),
            (4800.0, (2.0, 1.1)),
            (2400.0, (-1.0, 2.5)),
        ] {
            let s = qam_signal(kind, br, 6000, off_rot, snr, 5);
            for n in [12, 16, 24, 28] {
                let ses = run(&s, &xn_params(kind, br, n), 6);
                let (b, a) = (ses.mer_before(), ses.best_mer());
                println!(
                    "{kind:?} {snr} dB {br} Bd off/rot {off_rot:?} N {n}: {b:.2} -> {a:.2} dB"
                );
                assert!(ses.history().iter().all(|h| h.mer_db.is_finite()));
                if !(a >= floor && a >= b + 6.0) {
                    bad.push(format!(
                        "{kind:?} {br} Bd {off_rot:?} N {n}: {b:.2} -> {a:.2} (floor {floor})"
                    ));
                }
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// The corrected document (P-33) of a QAM-32 corrected at N = 12 demodulates (clock off, no
/// RRC, at its own rate / 8) about as well as the session reports, and its rate is 8 × the
/// generated Br within 0.01 %.
#[test]
fn qam32_corrected_document_demodulates() {
    let br = 2400.0;
    let s = qam_signal(ConstellationKind::Qam32, br, 6000, (0.5, 0.3), 20.0, 7);
    let ses = run(&s, &xn_params(ConstellationKind::Qam32, br, 12), 6);
    let (y, sr, df) = ses.output(&no_progress).unwrap();
    assert!(
        (sr / (isd::OUTPUT_SPS * br) - 1.0).abs() < 1e-4,
        "rate {sr} for {br} Bd"
    );
    let doc = Signal::new(y, sr, "eq");
    let dp = sa_analysis::phaseplane::DemodParams {
        carrier: df,
        br: sr / isd::OUTPUT_SPS,
        kind: ConstellationKind::Qam32,
        n_ary: 4,
        rrc: None,
        clock_recovery: false,
        ..sa_analysis::phaseplane::DemodParams::default()
    };
    let r = sa_analysis::phaseplane::demodulate(&doc, &Selection::default(), &dp, &no_progress)
        .unwrap();
    println!(
        "session {:.2} -> {:.2}, document {:.2} dB",
        ses.mer_before(),
        ses.best_mer(),
        r.stats.mer_db
    );
    assert!(
        r.stats.mer_db > ses.best_mer() - 2.0 && r.stats.mer_db > 18.0,
        "document MER {:.2} vs session {:.2}",
        r.stats.mer_db,
        ses.best_mer()
    );
}

/// PSK-4 / PSK-8 through the channel (real, 8 kHz, 1200 Bd at 1800 Hz, 20 dB).
fn psk_signal(n: u32, seed: u64) -> Signal {
    let p = sa_gen::ShapedParams {
        constellation: if n == 8 {
            sa_gen::Constellation::Psk8
        } else {
            sa_gen::Constellation::Qpsk
        },
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: 8000.0,
        carrier: 1800.0,
        baud: 1200.0,
        len: 48_000,
        amp: 0.3,
        complex: false,
        seed,
    };
    let extra = sa_gen::ShapedExtra {
        channel: channel(),
        ..Default::default()
    };
    Signal::new(
        sa_gen::add_awgn(&sa_gen::shaped_with(&p, &extra), 20.0, seed + 1),
        8000.0,
        "psk",
    )
}

/// (n-Ary, am, xn) → (MER before, best MER, mean output power) of main fa8fb0d (6 Auto
/// steps, training 4000, degree = n-Ary). `SA_P56_DUMP=1` prints the current figures.
type PskRow = (u32, bool, bool, f64, f64, f64);
const PSK_GOLDEN: [PskRow; 6] = [
    (4, true, false, 5.354337, 20.473053, 0.917421),
    (4, false, true, 5.354337, 20.492903, 0.917602),
    (4, true, true, 5.354337, 20.475856, 0.917637),
    (8, true, false, 8.051135, 19.171693, 0.917753),
    (8, false, true, 8.051135, 19.245731, 0.917332),
    (8, true, true, 8.051135, 19.179708, 0.917593),
];

/// PSK behaviour is unchanged against main: the session's MER before / after and the power
/// of the corrected output equal main's (within float noise), and PSK never gets the hint.
#[test]
fn psk_results_match_main() {
    let dump = std::env::var_os("SA_P56_DUMP").is_some();
    let mut bad = Vec::new();
    for &(n, am, xn, g_before, g_best, g_pow) in &PSK_GOLDEN {
        let s = psk_signal(n, 11);
        let p = IsdParams {
            carrier: 1800.0,
            br: 1200.0,
            am,
            xn,
            degree: n,
            kind: ConstellationKind::Psk,
            n_ary: n,
            training: 4000,
            ..IsdParams::default()
        };
        let ses = run(&s, &p, 6);
        let (y, _, _) = ses.output(&no_progress).unwrap();
        let y = y.as_complex().unwrap();
        let pow = y.iter().map(|v| f64::from(v.norm_sqr())).sum::<f64>() / y.len() as f64;
        let (b, a) = (ses.mer_before(), ses.best_mer());
        if dump {
            println!("    ({n}, {am}, {xn}, {b:.6}, {a:.6}, {pow:.6}),");
            continue;
        }
        if (b - g_before).abs() > 1e-3
            || (a - g_best).abs() > 1e-3
            || (pow / g_pow - 1.0).abs() > 1e-4
        {
            bad.push(format!(
                "PSK-{n} am {am} xn {xn}: before {b:.6} / {g_before:.6}, best {a:.6} / \
                 {g_best:.6}, power {pow:.6} / {g_pow:.6}"
            ));
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// P-56 accepted values: QAM-32 shares and hints, QAM-16 never at a multiple of 4, PSK-8 at
/// N = 8 never; the text is the one of the requirement.
#[test]
fn hint_acceptance_values() {
    let q32 = Constellation::new(ConstellationKind::Qam32, 4);
    for (n, share) in [(32, 0.0002), (4, 0.012), (8, 0.027), (20, 0.014)] {
        let s = isd::xn_line_share(&q32, n);
        assert!((s - share).abs() < 0.001, "QAM-32 N = {n}: share {s}");
        assert_eq!(
            isd::xn_degree_hint(ConstellationKind::Qam32, 4, n),
            Some(format!("X^{n} has almost no line for QAM-32: use 12 or 16")),
        );
    }
    for n in [12, 16, 24, 28] {
        assert!(isd::xn_line_share(&q32, n) >= isd::XN_MIN_LINE_SHARE);
        assert_eq!(isd::xn_degree_hint(ConstellationKind::Qam32, 4, n), None);
    }
    for n in (4..=64).step_by(4) {
        assert_eq!(
            isd::xn_degree_hint(ConstellationKind::Qam16, 4, n),
            None,
            "QAM-16 N = {n}"
        );
    }
    // The constellation's n-Ary field does not matter for QAM.
    for na in [2, 8, 16, 32] {
        assert!(isd::xn_degree_hint(ConstellationKind::Qam32, na, 32).is_some());
        assert!(isd::xn_degree_hint(ConstellationKind::Qam16, na, 12).is_none());
    }
    assert_eq!(isd::xn_degree_hint(ConstellationKind::Psk, 8, 8), None);
    // PSK-M with M | N: share 1; PSK never hints at any N.
    for m in [2, 4, 8] {
        let c = Constellation::new(ConstellationKind::Psk, m);
        assert!((isd::xn_line_share(&c, m) - 1.0).abs() < 1e-9, "PSK-{m}");
        for n in 0..=40 {
            assert_eq!(isd::xn_degree_hint(ConstellationKind::Psk, m, n), None);
        }
    }
    // QAM-64: suggestions only from the degrees ≥ 0.05, up to 16 (4 and 8).
    let q64 = Constellation::new(ConstellationKind::Qam64, 4);
    assert_eq!(isd::xn_suggested_degrees(&q64), vec![4, 8], "QAM-64");
    for n in (4..=32).step_by(4) {
        let weak = isd::xn_line_share(&q64, n) < isd::XN_MIN_LINE_SHARE;
        let h = isd::xn_degree_hint(ConstellationKind::Qam64, 4, n);
        assert_eq!(h.is_some(), weak, "QAM-64 N = {n}: {h:?}");
        if let Some(h) = h {
            assert_eq!(
                h,
                format!("X^{n} has almost no line for QAM-64: use 4 or 8")
            );
        }
    }
    // Every suggestion is itself free of the hint, in increasing order, at most two.
    for k in [
        ConstellationKind::Qam16,
        ConstellationKind::Qam32,
        ConstellationKind::Qam64,
    ] {
        let s = isd::xn_suggested_degrees(&Constellation::new(k, 4));
        assert!((1..=2).contains(&s.len()) && s.windows(2).all(|w| w[0] < w[1]));
        for n in s {
            assert!(isd::xn_degree_hint(k, 4, n).is_none(), "{k:?} N = {n}");
            assert!(isd::XN_HINT_DEGREES.contains(&n));
        }
    }
}

/// Edge: N not a multiple of 4 on QAM — share 0, the hint is there, and the corrector runs
/// (nothing blocked, the MER does not end below the start).
#[test]
fn qam_degree_not_multiple_of_4_hints_and_runs() {
    let s = qam_signal(ConstellationKind::Qam16, 2400.0, 3000, (0.5, 0.3), 20.0, 3);
    let c = Constellation::new(ConstellationKind::Qam16, 4);
    for n in [1, 2, 3, 6, 10, 14] {
        assert_eq!(isd::xn_line_share(&c, n), 0.0, "N = {n}");
        assert_eq!(
            isd::xn_degree_hint(ConstellationKind::Qam16, 4, n),
            Some(format!("X^{n} has almost no line for QAM-16: use 12 or 16"))
        );
    }
    for n in [6, 10] {
        let ses = run(&s, &xn_params(ConstellationKind::Qam16, 2400.0, n), 4);
        assert!(ses.degree_hint().is_some(), "N = {n}");
        assert!(!ses.history().is_empty());
        println!(
            "QAM-16 N = {n}: {:.2} -> {:.2}",
            ses.mer_before(),
            ses.best_mer()
        );
        assert!(
            ses.best_mer().is_finite() && ses.best_mer() >= ses.mer_before() - 1e-9,
            "N = {n}: {} -> {}",
            ses.mer_before(),
            ses.best_mer()
        );
    }
}

/// Edge: X^32 on QAM-32 (the user report): hint present, the corrector still runs, Steps and
/// the corrected document are produced, the result never ends below the start.
#[test]
fn qam32_degree_32_hints_and_still_runs() {
    let br = 2400.0;
    let s = qam_signal(ConstellationKind::Qam32, br, 4000, (0.5, 0.3), 20.0, 9);
    let mut ses = run(&s, &xn_params(ConstellationKind::Qam32, br, 32), 4);
    assert_eq!(
        ses.degree_hint().as_deref(),
        Some("X^32 has almost no line for QAM-32: use 12 or 16")
    );
    println!(
        "QAM-32 N = 32: {:.2} -> {:.2}",
        ses.mer_before(),
        ses.best_mer()
    );
    assert!(ses.history().len() >= 2);
    assert!(ses.best_mer() >= ses.mer_before() - 1e-9);
    ses.keep_best();
    let (y, sr, _) = ses.output(&no_progress).unwrap();
    assert!(sr > 0.0 && !y.is_empty());
    // Changing N to a suggested degree removes the hint; AM mode removes it too.
    ses.set_mode(false, true, 12, true);
    assert_eq!(ses.degree_hint(), None);
    ses.set_mode(true, true, 32, true);
    assert!(ses.degree_hint().is_some(), "AM + X^N uses N");
    ses.set_mode(true, false, 32, true);
    assert_eq!(ses.degree_hint(), None, "AM only");
    // A Step after the mode changes still works.
    let st = ses.step();
    assert!(st.mer_db.is_finite());
}

/// Edge: AM-only mode never hints, whatever N; `am = xn = false` is AM.
#[test]
fn am_only_mode_has_no_hint() {
    let s = qam_signal(ConstellationKind::Qam32, 2400.0, 2000, (0.5, 0.3), 20.0, 13);
    for (am, xn) in [(true, false), (false, false)] {
        let p = IsdParams {
            am,
            xn,
            ..xn_params(ConstellationKind::Qam32, 2400.0, 32)
        };
        let ses = IsdSession::new(&s, &Selection::default(), &p, &no_progress).unwrap();
        assert!(ses.params().am && !ses.params().xn);
        assert_eq!(ses.degree_hint(), None, "am {am} xn {xn}");
    }
}

/// Edge: π/4-DQPSK never hints (any N), and its X^N corrector runs.
#[test]
fn pi4_dqpsk_has_no_hint() {
    let (pts, _) = sa_gen::pi4_dqpsk_points(10_000, 4);
    let p = sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Qpsk,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: 9600.0,
        carrier: FC,
        baud: 2400.0,
        len: 2400 * 4,
        amp: 0.3,
        complex: true,
        seed: 4,
    };
    let extra = sa_gen::ShapedExtra {
        symbols: Some(pts),
        ..Default::default()
    };
    let s = Signal::new(
        sa_gen::add_awgn(&sa_gen::shaped_with(&p, &extra), 25.0, 5),
        9600.0,
        "dqpsk",
    );
    for n in [1, 4, 5, 8, 32] {
        assert_eq!(
            isd::xn_degree_hint(ConstellationKind::Pi4Dqpsk, 4, n),
            None,
            "N = {n}"
        );
    }
    let ip = xn_params(ConstellationKind::Pi4Dqpsk, 2400.0, 8);
    let ses = run(&s, &ip, 2);
    assert_eq!(ses.degree_hint(), None);
    assert!(ses.best_mer().is_finite());
}

/// Edge: a very short span. Fewer symbols than the corrector needs is a clear error (no
/// panic); just above the minimum, QAM X^N (its periodogram residual carrier on a few hundred
/// symbols) runs and never ends below the start; a span touching the end of the record too.
#[test]
fn qam_very_short_span() {
    let br = 2400.0;
    let s = qam_signal(ConstellationKind::Qam32, br, 3000, (1.0, 0.7), 22.0, 17);
    let p = xn_params(ConstellationKind::Qam32, br, 12);
    // 100 symbols: too short (4·21 + 64 = 148 needed).
    let sel = Selection::default().with_time(4000, 4400);
    match IsdSession::new(&s, &sel, &p, &no_progress) {
        Err(e) => assert!(e.to_string().contains("too short"), "{e}"),
        Ok(ses) => panic!("{} symbols accepted", ses.symbols()),
    }
    // Zero-length selection: whatever it means, no panic.
    let sel = Selection::default().with_time(4000, 4000);
    let _ = IsdSession::new(&s, &sel, &p, &no_progress).map(|s| s.symbols());
    // ≈ 300 symbols.
    let sel = Selection::default().with_time(4000, 5200);
    let mut ses = IsdSession::new(&s, &sel, &p, &no_progress).unwrap();
    ses.auto(4, &no_progress).unwrap();
    println!(
        "short: {} symbols, {:.2} -> {:.2} dB",
        ses.symbols(),
        ses.mer_before(),
        ses.best_mer()
    );
    assert!(ses.best_mer().is_finite() && ses.best_mer() >= ses.mer_before() - 1e-9);
    let (y, _, _) = ses.output(&no_progress).unwrap();
    assert!(!y.is_empty());
    // A span touching the end of the record.
    let n = s.samples.len();
    let sel = Selection::default().with_time(n - 1600, n);
    let mut ses = IsdSession::new(&s, &sel, &p, &no_progress).unwrap();
    ses.auto(2, &no_progress).unwrap();
    assert!(ses.best_mer().is_finite());
}

/// Edge: degrees far above 32 on QAM (`sa op` accepts up to 10000): the hint is there and
/// the corrector does not panic; its figures stay finite.
#[test]
fn qam_huge_degree_does_not_panic() {
    let s = qam_signal(ConstellationKind::Qam16, 2400.0, 2000, (0.5, 0.3), 20.0, 19);
    for n in [64, 256, 1024] {
        let h = isd::xn_degree_hint(ConstellationKind::Qam16, 4, n);
        println!("N = {n}: hint {h:?}");
        let ses = run(&s, &xn_params(ConstellationKind::Qam16, 2400.0, n), 2);
        println!(
            "N = {n}: {:.2} -> {:.2}, steps {:?}",
            ses.mer_before(),
            ses.best_mer(),
            ses.history().iter().map(|h| h.mer_db).collect::<Vec<_>>()
        );
        assert!(ses.best_mer().is_finite(), "N = {n}");
        assert!(
            ses.history().iter().all(|h| h.mer_db.is_finite()),
            "N = {n}"
        );
    }
}
