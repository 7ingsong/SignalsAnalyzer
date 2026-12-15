//! M4 tester: ISD corrector (P-30…P-35) channel sweep — 2…4 paths, echo delay 0.5…3
//! symbols, level −12…−3 dB, various phases; Es/N0 ≈ 20…35 dB; QPSK / PSK-8 / QAM-16; modes
//! AM / X^N / AM + X^N, improved on/off. Checks: MER before/after, a clean signal is never made
//! worse by more than 0.5 dB, Auto terminates, and the output document demodulates (clock and
//! RRC off) with a MER close to the corrector's own value.

mod m4t_common;
use m4t_common::*;
use sa_analysis::isd::{IsdParams, IsdSession, OUTPUT_SPS};
use sa_analysis::phaseplane::{ConstellationKind, DemodParams};
use sa_core::{Selection, Signal};
use sa_dsp::no_progress;

const BR: f64 = 1200.0;
const FC: f64 = 1800.0;

#[derive(Debug, Clone, Copy)]
struct Mode {
    am: bool,
    xn: bool,
    improved: bool,
}

fn degree(m: Modu) -> u32 {
    if m.kind == ConstellationKind::Psk {
        m.n
    } else {
        4
    }
}

fn build(m: Modu, channel: &[(f64, f64, f64)], snr_full: f64, seed: u64) -> Signal {
    let mut sp = Spec::new(m, None, seed);
    sp.nsym = 18_000;
    sp.extra.channel = channel
        .iter()
        .map(|&(d, db, ph)| {
            let a = 10f64.powf(db / 20.0);
            (d, (a * ph.cos(), a * ph.sin()))
        })
        .collect();
    let (s, _) = sp.build();
    Signal::new(
        sa_gen::add_awgn(&s.samples, snr_full, seed + 3),
        sp.sr,
        "isd",
    )
}

fn mer_plain(s: &Signal, m: Modu) -> f64 {
    demod(s, &m.dp(FC, BR)).stats.mer_db
}

fn mer_output(y: sa_core::Samples, sr: f64, df: f64, m: Modu) -> f64 {
    // P-33: 8 × the symbol rate the clock loop measured (the generated BR within 0.1 ‰); the
    // document's own Br is its rate / 8.
    assert!((sr / (OUTPUT_SPS * BR) - 1.0).abs() < 1e-4, "rate {sr}");
    let s = Signal::new(y, sr, "eq");
    let dp = DemodParams {
        carrier: df,
        rrc: None,
        clock_recovery: false,
        ..m.dp(df, sr / OUTPUT_SPS)
    };
    demod(&s, &dp).stats.mer_db
}

struct Outcome {
    before: f64,
    session_before: f64,
    after_session: f64,
    after_doc: f64,
    steps: usize,
    secs: f64,
}

fn correct(s: &Signal, m: Modu, mode: Mode, max_steps: usize) -> Outcome {
    let ip = IsdParams {
        carrier: FC,
        br: BR,
        am: mode.am,
        xn: mode.xn,
        degree: degree(m),
        improved: mode.improved,
        kind: m.kind,
        n_ary: m.n,
        ..IsdParams::default()
    };
    let before = mer_plain(s, m);
    let ((ses, steps), secs) = timed(|| {
        let mut ses = IsdSession::new(s, &Selection::default(), &ip, &no_progress).unwrap();
        ses.auto(max_steps, &no_progress).unwrap();
        let n = ses.history().len();
        (ses, n)
    });
    let after_session = ses.history().last().map_or(f64::NAN, |h| h.mer_db);
    let (y, sr, df) = ses.output(&no_progress).unwrap();
    Outcome {
        before,
        session_before: ses.mer_before(),
        after_session,
        after_doc: mer_output(y, sr, df, m),
        steps,
        secs,
    }
}

const AM_IMPROVED: Mode = Mode {
    am: true,
    xn: false,
    improved: true,
};

/// Channels: (delay in symbols, level dB, phase rad) per path; the first is the direct path.
type Channel = Vec<(f64, f64, f64)>;

fn channels() -> Vec<(String, Channel)> {
    let mut v = Vec::new();
    for &(d, db, ph) in &[
        (0.5, -12.0, 0.0),
        (0.5, -6.0, 1.2),
        (0.5, -3.0, 2.5),
        (1.0, -12.0, 2.5),
        (1.0, -6.0, 0.0),
        (1.0, -3.0, 1.2),
        (2.0, -12.0, 1.2),
        (2.0, -6.0, 2.5),
        (2.0, -3.0, 0.0),
        (3.0, -12.0, 0.0),
        (3.0, -6.0, 1.2),
        (3.0, -3.0, 2.5),
    ] {
        v.push((
            format!("2-path d {d} {db} dB φ {ph}"),
            vec![(0.0, 0.0, 0.0), (d, db, ph)],
        ));
    }
    v.push((
        "3-path (1, −8 dB) (2, −14 dB)".into(),
        vec![(0.0, 0.0, 0.0), (1.0, -8.0, 0.7), (2.0, -14.0, 3.0)],
    ));
    v.push((
        "3-path (0.5, −6 dB) (1.5, −10 dB)".into(),
        vec![(0.0, 0.0, 0.0), (0.5, -6.0, -1.0), (1.5, -10.0, 2.0)],
    ));
    v.push((
        "4-path (1, −6) (2, −10) (3, −14)".into(),
        vec![
            (0.0, 0.0, 0.0),
            (1.0, -6.0, 0.5),
            (2.0, -10.0, -2.0),
            (3.0, -14.0, 1.0),
        ],
    ));
    v.push((
        "4-path (0.5, −9) (1.5, −12) (2.5, −15)".into(),
        vec![
            (0.0, 0.0, 0.0),
            (0.5, -9.0, 2.2),
            (1.5, -12.0, -0.6),
            (2.5, -15.0, 1.4),
        ],
    ));
    v
}

#[test]
fn channel_sweep_am_improved() {
    if cfg!(debug_assertions) {
        return; // ~100 corrector runs: release only
    }
    let mut bad = Vec::new();
    let mut gains = Vec::new();
    println!(
        "mod     snr  channel                               before  after(ses) after(doc) steps   s"
    );
    for m in [Modu::QPSK, Modu::PSK8, Modu::QAM16] {
        for snr in [15.0, 25.0] {
            let esn0 = snr + 10.0 * (8000.0 / (2.0 * BR)).log10();
            for (name, ch) in channels() {
                let s = build(m, &ch, snr, 71);
                let o = correct(&s, m, AM_IMPROVED, 40);
                println!(
                    "{:7} {snr:4.0}  {name:36} {:6.2} {:8.2} {:9.2} {:5} {:5.2}",
                    m.name(),
                    o.before,
                    o.after_session,
                    o.after_doc,
                    o.steps,
                    o.secs
                );
                gains.push(o.after_doc - o.before);
                let tag = format!("{} SNR {snr} {name}", m.name());
                if o.after_doc < o.before - 0.5 {
                    bad.push(format!("{tag}: worse {:.2} → {:.2}", o.before, o.after_doc));
                }
                if o.after_session >= 18.0 && (o.after_doc - o.after_session).abs() > 1.5 {
                    bad.push(format!(
                        "{tag}: output document MER {:.2} vs corrector {:.2}",
                        o.after_doc, o.after_session
                    ));
                }
                // A moderate channel (Σ|echo| ≤ 0.5, delay ≤ 2 symbols, or −12 dB at 3) that
                // costs at least 3 dB must gain ≥ 3 dB or come within 3 dB of Es/N0. Strong
                // echoes need more than the default 21 taps (see `strong_echoes_need_more_taps`).
                let sum: f64 = ch.iter().skip(1).map(|p| 10f64.powf(p.1 / 20.0)).sum();
                let dmax = ch.iter().map(|p| p.0).fold(0.0, f64::max);
                let moderate = sum <= 0.51 && (dmax <= 2.0 || sum <= 0.26);
                if moderate
                    && o.before < esn0 - 3.0
                    && o.after_doc < (o.before + 3.0).min(esn0 - 3.0)
                {
                    bad.push(format!(
                        "{tag}: {:.2} → {:.2} (Es/N0 {esn0:.1})",
                        o.before, o.after_doc
                    ));
                }
                if o.steps >= 40 {
                    bad.push(format!("{tag}: Auto did not stop within 40 steps"));
                }
            }
        }
    }
    gains.sort_by(f64::total_cmp);
    println!(
        "MER gain (doc − before) median {:.2} dB, min {:.2}, max {:.2}",
        gains[gains.len() / 2],
        gains[0],
        gains[gains.len() - 1]
    );
    assert!(
        bad.is_empty(),
        "{} problems:\n{}",
        bad.len(),
        bad.join("\n")
    );
}

/// Modes AM / X^N / AM + X^N, improved on/off, on one hard channel and on a clean signal.
#[test]
fn mode_matrix_and_clean_signal() {
    let modes = [
        (
            "AM",
            Mode {
                am: true,
                xn: false,
                improved: false,
            },
        ),
        (
            "AM+impr",
            Mode {
                am: true,
                xn: false,
                improved: true,
            },
        ),
        (
            "X^N",
            Mode {
                am: false,
                xn: true,
                improved: false,
            },
        ),
        (
            "X^N+impr",
            Mode {
                am: false,
                xn: true,
                improved: true,
            },
        ),
        (
            "AM+X^N",
            Mode {
                am: true,
                xn: true,
                improved: false,
            },
        ),
        (
            "AM+X^N+impr",
            Mode {
                am: true,
                xn: true,
                improved: true,
            },
        ),
    ];
    let hard = vec![(0.0, 0.0, 0.0), (1.0, -6.0, 0.7), (2.0, -12.0, 3.0)];
    let mut bad = Vec::new();
    println!("mod     channel  mode          before  after(doc) steps");
    for m in [Modu::QPSK, Modu::PSK8, Modu::QAM16] {
        for (cname, ch) in [("clean", vec![]), ("hard", hard.clone())] {
            for snr in [15.0, 30.0] {
                let s = build(m, &ch, snr, 72);
                for (mname, mode) in modes {
                    let o = correct(&s, m, mode, 40);
                    println!(
                        "{:7} {cname:5} {snr:4.0} {mname:12} {:6.2} {:9.2} {:5}  (session before {:.2})",
                        m.name(),
                        o.before,
                        o.after_doc,
                        o.steps,
                        o.session_before
                    );
                    let tag = format!("{} {cname} SNR {snr} {mname}", m.name());
                    if cname == "clean" && o.after_doc < o.before - 0.5 {
                        bad.push(format!(
                            "{tag}: clean signal made worse {:.2} → {:.2}",
                            o.before, o.after_doc
                        ));
                    }
                    if cname == "hard" && mode.improved && o.after_doc < o.before + 3.0 {
                        bad.push(format!("{tag}: {:.2} → {:.2}", o.before, o.after_doc));
                    }
                    if o.steps >= 40 {
                        bad.push(format!("{tag}: Auto did not stop"));
                    }
                }
            }
        }
    }
    assert!(
        bad.is_empty(),
        "{} problems:\n{}",
        bad.len(),
        bad.join("\n")
    );
}

/// Auto with a cancelling progress returns Cancelled; Step adds history; Reset clears it.
#[test]
fn auto_cancel_step_reset() {
    let s = build(Modu::PSK8, &[(0.0, 0.0, 0.0), (1.0, -6.0, 1.0)], 25.0, 73);
    let ip = IsdParams {
        carrier: FC,
        br: BR,
        n_ary: 8,
        ..IsdParams::default()
    };
    let mut ses = IsdSession::new(&s, &Selection::default(), &ip, &no_progress).unwrap();
    let stop = |_: f32| std::ops::ControlFlow::Break(());
    let e = ses.auto(10, &stop).unwrap_err();
    assert!(e.to_string().to_lowercase().contains("cancel"), "{e}");
    let st = ses.step();
    assert_eq!(st.step, 1);
    assert_eq!(ses.history().len(), 1);
    ses.reset();
    assert!(ses.history().is_empty());
    // Too short a fragment is refused with an explanation.
    let short = Selection::default().with_time(0, 600);
    let e = IsdSession::new(&s, &short, &ip, &no_progress).unwrap_err();
    assert!(e.to_string().contains("too short"), "{e}");
}

/// Strong echoes (−3 dB at 2–3 symbols; spectral nulls −10…−15 dB) are beyond the default 21 taps
/// (the corrector stalls after 1–2 Steps at ≈ +2…+4 dB); with 41 taps they are corrected.
#[test]
fn strong_echoes_need_more_taps() {
    if cfg!(debug_assertions) {
        return;
    }
    let mut bad = Vec::new();
    for (m, ch) in [
        (Modu::QPSK, vec![(0.0, 0.0, 0.0), (3.0, -3.0, 2.5)]),
        (Modu::PSK8, vec![(0.0, 0.0, 0.0), (2.0, -3.0, 0.0)]),
        (
            Modu::PSK8,
            vec![(0.0, 0.0, 0.0), (1.0, -4.0, 0.7), (2.0, -10.0, 3.0)],
        ),
        // Not here: the 4-path (1, −6)(2, −10)(3, −14) of the sweep has a −44 dB spectral null
        // (not linearly equalizable; it stays at ≈ 8 dB with 21/41/61 taps).
    ] {
        let s = build(m, &ch, 25.0, 74);
        let before = mer_plain(&s, m);
        let mut res = Vec::new();
        for taps in [21usize, 41, 61] {
            let ip = IsdParams {
                carrier: FC,
                br: BR,
                kind: m.kind,
                n_ary: m.n,
                taps,
                ..IsdParams::default()
            };
            let mut ses = IsdSession::new(&s, &Selection::default(), &ip, &no_progress).unwrap();
            ses.auto(40, &no_progress).unwrap();
            let (y, sr, df) = ses.output(&no_progress).unwrap();
            res.push((taps, mer_output(y, sr, df, m), ses.history().len()));
        }
        println!(
            "{} {ch:?}: before {before:.2}, (taps, after, steps) {res:.2?}",
            m.name()
        );
        if res[1].1 < before + 6.0 {
            bad.push(format!(
                "{} {ch:?}: 41 taps {:.2} → {:.2}",
                m.name(),
                before,
                res[1].1
            ));
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// BUG (see report): `IsdSession::mer_before()` (the "before" of the P-33 comparison) is
/// computed on outputs that are not normalized to unit power, so it saturates near 26 dB
/// while PhasePlane measures 31–35 dB on the same clean record.
#[test]
fn mer_before_matches_phaseplane_on_clean_signal() {
    let mut bad = Vec::new();
    for m in [Modu::QPSK, Modu::PSK8, Modu::QAM16] {
        let s = build(m, &[], 30.0, 76);
        let plain = mer_plain(&s, m);
        let ip = IsdParams {
            carrier: FC,
            br: BR,
            kind: m.kind,
            n_ary: m.n,
            ..IsdParams::default()
        };
        let ses = IsdSession::new(&s, &Selection::default(), &ip, &no_progress).unwrap();
        println!(
            "{} clean, Es/N0 35.2 dB: PhasePlane MER {plain:.2}, ISD MER before {:.2}",
            m.name(),
            ses.mer_before()
        );
        if (ses.mer_before() - plain).abs() > 1.5 {
            bad.push(format!(
                "{}: ISD before {:.2} vs PhasePlane {plain:.2}",
                m.name(),
                ses.mer_before()
            ));
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// BUG (see report): §13.2 — ISD in X^N mode (degree 4) on QAM-16 through the standard test
/// channel [1, 0.4·e^{j0.7}, −0.2] at 25 dB stalls at ≈ 10 dB after 4 Steps for some records
/// (5 of 12 seeds/lengths), while AM mode always reaches ≥ 24 dB on the same records.
#[test]
fn xn_mode_qam16_is_robust_across_records() {
    let mut bad = Vec::new();
    for nsym in [12_000usize, 18_000] {
        for seed in 1u64..=6 {
            let mut sp = Spec::new(Modu::QAM16, None, seed);
            sp.nsym = nsym;
            sp.extra.channel = vec![
                (0.0, (1.0, 0.0)),
                (1.0, (0.4 * 0.7f64.cos(), 0.4 * 0.7f64.sin())),
                (2.0, (-0.2, 0.0)),
            ];
            let (s, _) = sp.build();
            let s = Signal::new(sa_gen::add_awgn(&s.samples, 25.0, seed + 1), sp.sr, "x");
            let ip = IsdParams {
                carrier: FC,
                br: BR,
                am: false,
                xn: true,
                degree: 4,
                kind: ConstellationKind::Qam16,
                n_ary: 16,
                ..IsdParams::default()
            };
            let mut ses = IsdSession::new(&s, &Selection::default(), &ip, &no_progress).unwrap();
            ses.auto(30, &no_progress).unwrap();
            let after = ses.history().last().unwrap().mer_db;
            let before = mer_plain(&s, Modu::QAM16);
            println!(
                "QAM-16 X^4 {nsym} symbols seed {seed}: {before:.2} → {after:.2} ({} Steps)",
                ses.history().len()
            );
            if after < before + 10.0 {
                bad.push(format!(
                    "{nsym} symbols seed {seed}: {before:.2} → {after:.2}"
                ));
            }
        }
    }
    assert!(
        bad.is_empty(),
        "{} of 12 records not corrected:\n{}",
        bad.len(),
        bad.join("\n")
    );
}
