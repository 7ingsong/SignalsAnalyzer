//! Slow part of the H-4 QAM-hint tester (`h4qt_qam_hint.rs`), release only
//! (`scripts/test.sh slow`): the runtime of the suggestion with the evidence passes on 20 s
//! at 48 kHz, and the fixed rect-QPSK echo bug over 12 seeds (4 of them run in the fast
//! file).

mod h4qt_common;

use std::ops::ControlFlow;
use std::sync::Mutex;
use std::time::Instant;

use h4qt_common::*;
use rayon::prelude::*;
use sa_analysis::involution::{self, Confidence};
use sa_core::Selection;
use sa_dsp::no_progress;
use sa_gen::Constellation;

/// The suggestion with the evidence passes on 20 s at 48 kHz (QAM-16, 2400 Bd, and QPSK
/// through multipath): measured and printed. The bounds are loose (other runs may share the
/// machine): the whole suggestion under 20 s, its evidence passes under 2 s.
#[test]
fn runtime_20s_at_48k() {
    let chs = channels();
    let mut q = Spec::new(Constellation::Qam16, 48000.0, 5511.1, 2400.0);
    q.dur = 20.0;
    let mut p = Spec::new(Constellation::Qpsk, 48000.0, 5511.1, 2400.0);
    p.dur = 20.0;
    p.channel = chs[0].1.clone();
    for s in [q, p] {
        let sig = s.signal();
        let (fa, fb) = s.band();
        let sel = Selection::default().with_freq(fa, fb);
        for br in [None, Some(2400.0)] {
            let t = Instant::now();
            // Time when the orders end (progress 0.85) and the evidence passes start.
            let orders_end = Mutex::new(None::<f64>);
            let p = |x: f32| {
                if x > 0.85 {
                    orders_end
                        .lock()
                        .unwrap()
                        .get_or_insert(t.elapsed().as_secs_f64());
                }
                ControlFlow::Continue(())
            };
            let a = involution::auto_with(&sig, &sel, br, &p).unwrap();
            let total = t.elapsed().as_secs_f64();
            let oe = orders_end.into_inner().unwrap().unwrap_or(total);
            // The evidence passes alone (per Br candidate).
            let t = Instant::now();
            let e = a
                .carrier
                .map(|c| involution::qam_evidence(&sig, &sel, c, 2400.0, &no_progress));
            let one = t.elapsed().as_secs_f64();
            eprintln!(
                "RUNTIME {} Br {br:?}: auto {total:.2} s (orders {oe:.2} s, evidence {:.2} s), \
                 one evidence pass {one:.2} s; {}; evidence ok {:?}",
                s.name(),
                total - oe,
                summary(&a),
                e.map(|e| e.is_ok())
            );
            check_consistency(&a, &s.name());
            // The whole suggestion (the orders dominate: ≈ 4.5 s alone, debug and release
            // alike; up to 30 s while the other tests of this file load every core) and the
            // evidence passes added by the QAM-hint fix (≈ 0.1–0.25 s). The total bound only
            // catches a hang (a loaded CI runner took 94 s for a 7 s local run); the evidence
            // bound is the one of the fix.
            assert!(total < 300.0, "{} took {total:.1} s", s.name());
            assert!(
                total - oe < 2.0,
                "{}: evidence took {:.1} s",
                s.name(),
                total - oe
            );
        }
    }
}

/// The fixed bug over 12 more seeds: rect QPSK, 22050 Hz, 2400 Bd, one-symbol echo, no Br:
/// never the QAM note; a suggestion at the wrong carrier Fc − Br/2 (the documented H-4
/// limit) is `qam_off_centre` with the "not centred on its carrier" reason, never High.
#[test]
fn qpsk_echo_wrong_carrier_is_off_centre_across_seeds() {
    let chs = channels();
    let mut s = Spec::new(Constellation::Qpsk, 22050.0, 3011.3, 2400.0);
    s.rect = true;
    s.channel = chs[3].1.clone();
    let out: Vec<_> = (1..=12u64)
        .into_par_iter()
        .flat_map(|k| {
            let mut t = s.clone();
            t.seed = 5000 + k;
            let sig = t.signal();
            let (a, b) = t.band();
            [None, Some((a, b)), Some((a + 300.0, b + 300.0))]
                .into_iter()
                .map(|band| (k, band, run_band(&sig, band, None)))
                .collect::<Vec<_>>()
        })
        .collect();
    let mut off = 0;
    for (k, band, a) in &out {
        let what = format!("seed {k} band {band:?}: {}", summary(a));
        eprintln!("{what}");
        check_consistency(a, &what);
        assert!(!a.qam_hint, "{what}");
        let wrong = a.carrier.is_some_and(|c| (c - s.fc).abs() > 0.25 * s.br);
        if wrong {
            assert_ne!(a.confidence, Some(Confidence::High), "{what}");
            if a.qam_line {
                assert!(a.qam_off_centre, "wrong carrier checked for QAM: {what}");
                off += 1;
            }
        }
    }
    eprintln!("wrong carrier and off-centre: {off} of {}", out.len());
}
