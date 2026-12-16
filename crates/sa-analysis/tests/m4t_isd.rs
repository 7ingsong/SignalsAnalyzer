//! M4 tester: ISD corrector (P-30…P-35) channel sweep — 2…4 paths, echo delay 0.5…3
//! symbols, level −12…−3 dB, various phases; Es/N0 ≈ 20…35 dB; QPSK / PSK-8 / QAM-16; modes
//! AM / X^N / AM + X^N, improved on/off. Checks: MER before/after, a clean signal is never made
//! worse by more than 0.5 dB, Auto terminates, and the output document demodulates (clock and
//! RRC off) with a MER close to the corrector's own value. The channel sweeps (release only)
//! and the full mode matrix are in `slow_m4t_isd.rs`; a sample of the matrix runs here.

mod m4t_common;
mod m4t_isd_common;
use m4t_common::*;
use m4t_isd_common::*;
use rayon::prelude::*;
use sa_analysis::isd::{IsdParams, IsdSession};
use sa_analysis::phaseplane::ConstellationKind;
use sa_core::{Selection, Signal};
use sa_dsp::no_progress;

/// A sample of `slow_m4t_isd.rs::mode_matrix_and_clean_signal` (the full matrix: 3
/// modulations × clean / hard channel × 15 / 30 dB × 6 modes): the improved modes on the hard
/// channel at 15 dB gain at least 3 dB, AM + X^N improved does not make a clean 30 dB signal
/// worse by more than 0.5 dB, and Auto stops.
#[test]
fn mode_matrix_sample() {
    let improved = [
        (
            "AM+impr",
            Mode {
                am: true,
                xn: false,
                improved: true,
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
            "AM+X^N+impr",
            Mode {
                am: true,
                xn: true,
                improved: true,
            },
        ),
    ];
    let hard = vec![(0.0, 0.0, 0.0), (1.0, -6.0, 0.7), (2.0, -12.0, 3.0)];
    let mut runs = Vec::new();
    for m in [Modu::QPSK, Modu::PSK8, Modu::QAM16] {
        for (mname, mode) in improved {
            runs.push((m, "hard", 15.0, mname, mode));
        }
        runs.push((m, "clean", 30.0, improved[2].0, improved[2].1));
    }
    let bad: Vec<String> = runs
        .par_iter()
        .filter_map(|&(m, cname, snr, mname, mode)| {
            let ch = if cname == "hard" {
                hard.clone()
            } else {
                vec![]
            };
            let s = build(m, &ch, snr, 72);
            let o = correct(&s, m, mode, 40);
            let tag = format!("{} {cname} SNR {snr} {mname}", m.name());
            println!(
                "{tag}: {:.2} → {:.2}, {} steps",
                o.before, o.after_doc, o.steps
            );
            if cname == "clean" && o.after_doc < o.before - 0.5 {
                Some(format!(
                    "{tag}: clean signal made worse {:.2} → {:.2}",
                    o.before, o.after_doc
                ))
            } else if cname == "hard" && o.after_doc < o.before + 3.0 {
                Some(format!("{tag}: {:.2} → {:.2}", o.before, o.after_doc))
            } else if o.steps >= 40 {
                Some(format!("{tag}: Auto did not stop"))
            } else {
                None
            }
        })
        .collect();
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
