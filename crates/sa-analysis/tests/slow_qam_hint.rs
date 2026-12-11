//! Slow sweep of the QAM hint of the automatic n-Ary suggestion (H-4,
//! `involution::auto_with`): QPSK through multipath, at a low SNR or in a short fragment has a
//! weak X⁴ line like QAM; the hint needs the equalized constellation (`qam_evidence`).
//!
//! QPSK / QAM-16 / QAM-64, 8000–48000 Hz, 1200–2400 Bd, RRC 0.35 and rect pulses, five
//! channels (clean, the sa-gen `--multipath` channel, the H-4 tester's channel, a ½-symbol
//! echo and a 1-symbol echo), 6–30 dB SNR, 4 s and 0.4 s, the Br given on every other case.
//! Prints the confusion of the old rule (`qam_line`: a weak X⁴ line or a first line at
//! X^12) and of the hint. `scripts/test.sh slow` (release) runs it.

use rayon::prelude::*;
use sa_analysis::involution::{self, QamEvidence};
use sa_core::{Selection, Signal};
use sa_dsp::no_progress;
use sa_gen::{Constellation, Pulse, ShapedExtra, ShapedParams};

type Channel = Vec<(f64, (f64, f64))>;

fn channels() -> Vec<(&'static str, Channel)> {
    let a = 0.7f64;
    vec![
        ("clean", vec![]),
        (
            "gen",
            vec![
                (0.0, (1.0, 0.0)),
                (1.0, (0.4 * a.cos(), 0.4 * a.sin())),
                (2.0, (-0.2, 0.0)),
            ],
        ),
        (
            "h4t",
            vec![(0.0, (1.0, 0.0)), (0.7, (0.4, 0.2)), (1.6, (-0.2, 0.1))],
        ),
        ("echo05", vec![(0.0, (1.0, 0.0)), (0.5, (0.0, 0.6))]),
        ("echo1", vec![(0.0, (1.0, 0.0)), (1.0, (-0.5, 0.4))]),
    ]
}

#[derive(Debug, Clone, Copy)]
struct Case {
    c: Constellation,
    sr: f64,
    br: f64,
    fc: f64,
    ch: usize,
    snr: f64,
    dur: f64,
    rect: bool,
    seed: u64,
}

/// One result: (suggested n-Ary 4, old rule, hint, evidence, description).
type Out = (bool, bool, bool, Option<QamEvidence>, String);

fn run(k: &Case, chs: &[(&'static str, Channel)]) -> Out {
    let p = ShapedParams {
        constellation: k.c,
        pulse: if k.rect {
            Pulse::Rect
        } else {
            Pulse::rrc(0.35)
        },
        sample_rate: k.sr,
        carrier: k.fc,
        baud: k.br,
        len: (k.sr * k.dur) as usize,
        amp: 0.3,
        complex: false,
        seed: k.seed,
    };
    let x = sa_gen::shaped_with(
        &p,
        &ShapedExtra {
            channel: chs[k.ch].1.clone(),
            ..ShapedExtra::default()
        },
    );
    let x = sa_gen::add_awgn(&x, k.snr, k.seed + 77);
    let s = Signal::new(x, k.sr, "q");
    let given = k.seed.is_multiple_of(2);
    let sel = Selection::default().with_freq(
        (k.fc - 0.9 * k.br).max(20.0),
        (k.fc + 0.9 * k.br).min(k.sr / 2.0 - 20.0),
    );
    let a = involution::auto_with(&s, &sel, given.then_some(k.br), &no_progress).unwrap();
    let what = format!(
        "{:?} {} Hz {} Bd {} {} dB {} s {} Br given {given}: n-Ary {:?} X^{:?} {:?} qam_line {} \
         hint {} {:?}",
        k.c,
        k.sr,
        k.br,
        chs[k.ch].0,
        k.snr,
        k.dur,
        if k.rect { "rect" } else { "rrc" },
        a.n_ary,
        a.order,
        a.confidence,
        a.qam_line,
        a.qam_hint,
        a.qam_evidence
    );
    (
        a.n_ary == Some(4),
        a.qam_line,
        a.qam_hint,
        a.qam_evidence,
        what,
    )
}

#[test]
fn qam_hint_confusion() {
    let mut cases = Vec::new();
    for c in [
        Constellation::Qpsk,
        Constellation::Qam16,
        Constellation::Qam64,
    ] {
        for (sr, br, fc) in [
            (8000.0, 1200.0, 1817.7),
            (8000.0, 2400.0, 1911.0),
            (11025.0, 1800.0, 1733.3),
            (16000.0, 1200.0, 2011.0),
            (22050.0, 2400.0, 2133.0),
            (48000.0, 1800.0, 5511.1),
        ] {
            for ch in 0..channels().len() {
                for snr in [30.0, 20.0, 12.0, 8.0, 6.0] {
                    for dur in [4.0, 0.4] {
                        for rect in [false, true] {
                            if rect && ch > 1 {
                                continue;
                            }
                            let seed = 1000 + cases.len() as u64;
                            cases.push(Case {
                                c,
                                sr,
                                br,
                                fc,
                                ch,
                                snr,
                                dur,
                                rect,
                                seed,
                            });
                        }
                    }
                }
            }
        }
    }
    let chs = channels();
    let out: Vec<_> = cases.par_iter().map(|k| (*k, run(k, &chs))).collect();
    // [class][old hint, new hint, n-Ary 4]
    let mut tab = [[0usize; 4]; 3];
    let mut bad = Vec::new();
    // Evidence ranges per class: (k4 min, k4 max, llr min, llr max), all and from 12 dB.
    let mut ranges = [[[
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ]; 2]; 3];
    // Largest llr of a QPSK whose k4 passes the threshold.
    let mut qpsk_llr_k4 = f64::NEG_INFINITY;
    for (k, (n4, old, new, ev, what)) in &out {
        let i = match k.c {
            Constellation::Qpsk => 0,
            Constellation::Qam16 => 1,
            _ => 2,
        };
        tab[i][0] += 1;
        tab[i][1] += usize::from(*n4);
        tab[i][2] += usize::from(*old);
        tab[i][3] += usize::from(*new);
        if let Some(e) = ev {
            for (j, r) in ranges[i].iter_mut().enumerate() {
                if j == 1 && k.snr < 12.0 {
                    continue;
                }
                r[0] = r[0].min(e.k4);
                r[1] = r[1].max(e.k4);
                r[2] = r[2].min(e.llr);
                r[3] = r[3].max(e.llr);
            }
            if i == 0 && e.k4 >= involution::QAM_K4_MIN {
                qpsk_llr_k4 = qpsk_llr_k4.max(e.llr);
            }
        }
        if i == 0 && *new {
            eprintln!("QPSK hinted QAM: {what}");
            // From 12 dB, or a 4 s record, a QPSK is never hinted QAM.
            if k.snr >= 12.0 || k.dur >= 4.0 {
                bad.push(what.clone());
            }
        }
        if i > 0 && *old && !*new {
            eprintln!("QAM lost the hint: {what}");
            // From 12 dB the QAM hint is kept.
            if k.snr >= 12.0 {
                bad.push(what.clone());
            }
        }
    }
    for (name, t) in ["QPSK", "QAM-16", "QAM-64"].iter().zip(&tab) {
        eprintln!(
            "{name:7} cases {:4}  n-Ary 4 {:4}  QAM note before {:4}  after {:4}",
            t[0], t[1], t[2], t[3]
        );
    }
    for (name, r) in ["QPSK", "QAM-16", "QAM-64"].iter().zip(&ranges) {
        for (j, x) in r.iter().enumerate() {
            eprintln!(
                "{name:7} {}: k4 {:.3}…{:.3}  llr {:+.4}…{:+.4}",
                if j == 0 { "all     " } else { "≥ 12 dB " },
                x[0],
                x[1],
                x[2],
                x[3]
            );
        }
    }
    eprintln!("QPSK with k4 ≥ QAM_K4_MIN: largest llr {qpsk_llr_k4:+.4}");
    let qpsk_false = tab[0][3];
    assert!(
        qpsk_false * 100 <= tab[0][1],
        "QPSK hinted QAM in {qpsk_false} of {}",
        tab[0][1]
    );
    // Every QAM whose line suggested it keeps the note (USER_GUIDE / CHANGELOG claim).
    for t in &tab[1..] {
        assert_eq!(t[3], t[2], "QAM lost the note: {} of {}", t[2] - t[3], t[2]);
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}
