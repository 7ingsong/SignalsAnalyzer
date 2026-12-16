//! M4 tester, ISD corrector (P-30…P-35), slow part of `m4t_isd.rs` (release:
//! `scripts/test.sh slow`): the AM-improved channel sweep (2…4 paths, ~100 corrector runs),
//! strong echoes that need 41 taps, and the full mode matrix (AM / X^N / AM + X^N, improved
//! on / off, clean and hard channel, 15 / 30 dB). The first two returned early in debug
//! builds and so ran nowhere while they were in the fast suite.

mod m4t_common;
mod m4t_isd_common;
use m4t_common::*;
use m4t_isd_common::*;
use sa_analysis::isd::{IsdParams, IsdSession};
use sa_core::Selection;
use sa_dsp::no_progress;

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
