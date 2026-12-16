//! K-1…K-4 smoke test of the auto-classifier, kept in the fast suite so that a broken
//! classifier fails within seconds: one golden case each for PSK, FSK-2, MSK, CW and noise
//! (class, label and the measured Br / carrier / tones within the golden tolerances of
//! `slow_k_classify_golden.rs`), a record too short to classify, and cancellation.
//!
//! The full goldens, the K-4 "never confidently wrong" sets and the sweeps are the
//! `slow_k*.rs` files (release, `scripts/test.sh slow`).

mod k_common;

use std::ops::ControlFlow;

use k_common::*;
use sa_analysis::OpError;
use sa_analysis::classify::{self, ClassifyParams, GUESS_CAP, SignalClass};
use sa_core::Selection;

fn close(v: Option<f64>, want: f64, tol: f64) -> bool {
    v.is_some_and(|v| (v - want).abs() <= tol)
}

#[test]
fn smoke_bpsk() {
    let r = auto(&make(&[
        "psk", "--order", "2", "--sr", "8000", "--dur", "10", "--freq", "1800", "--baud", "1200",
        "--pulse", "rrc", "--snr", "25",
    ]));
    expect_class(&r, SignalClass::Psk, "BPSK");
    assert_eq!(r.label, "BPSK", "{}", summary(&r));
    assert_eq!(r.params.n_ary, Some(2), "{}", summary(&r));
    assert!(close(r.params.br, 1200.0, 2.4), "{}", summary(&r));
    assert!(close(r.params.carrier, 1800.0, 1.0), "{}", summary(&r));
    assert!(r.confidence > GUESS_CAP, "{}", summary(&r));
}

#[test]
fn smoke_fsk2() {
    let r = auto(&make(&[
        "fsk", "--levels", "2", "--sr", "11025", "--dur", "10", "--freq", "1800", "--baud", "75",
        "--shift", "170", "--snr", "15",
    ]));
    expect_class(&r, SignalClass::Fsk2, "FSK-2 75/170");
    assert!(close(r.params.br, 75.0, 0.15), "{}", summary(&r));
    assert!(close(r.params.shift_hz, 170.0, 5.0), "{}", summary(&r));
    assert_eq!(r.params.tone_count, Some(2), "{}", summary(&r));
    assert!(r.confidence > GUESS_CAP, "{}", summary(&r));
}

#[test]
fn smoke_msk() {
    let r = auto(&make(&[
        "msk", "--sr", "11025", "--dur", "10", "--freq", "1800", "--baud", "1200", "--snr", "20",
    ]));
    expect_class(&r, SignalClass::Msk, "MSK");
    assert!(close(r.params.br, 1200.0, 2.4), "{}", summary(&r));
    assert!(close(r.params.carrier, 1800.0, 3.0), "{}", summary(&r));
}

#[test]
fn smoke_cw_and_noise() {
    let r = auto(&make(&[
        "tone", "--sr", "8000", "--dur", "5", "--freq", "1000", "--snr", "10",
    ]));
    expect_class(&r, SignalClass::Cw, "CW");
    assert!(close(r.params.carrier, 1000.0, 1.0), "{}", summary(&r));
    let r = auto(&make(&[
        "noise", "--sr", "8000", "--dur", "5", "--amp", "0.3",
    ]));
    assert!(
        matches!(
            r.class,
            SignalClass::Noise | SignalClass::NoiseLike | SignalClass::Unknown
        ),
        "{}",
        summary(&r)
    );
    assert!(r.params.br.is_none(), "{}", summary(&r));
}

#[test]
fn smoke_short_record_and_cancellation() {
    // Fewer than 256 samples: an error, not a panic.
    let tiny = real(vec![0.1; 100], 8000.0);
    let e = classify::classify(
        &tiny,
        &Selection::default(),
        &ClassifyParams::default(),
        &sa_dsp::no_progress,
    );
    assert!(matches!(e, Err(OpError::Invalid(_))));
    let s = make(&[
        "psk", "--order", "4", "--sr", "8000", "--dur", "2", "--freq", "1800", "--baud", "1200",
        "--pulse", "rrc", "--snr", "25",
    ]);
    let stop = |f: f32| {
        if f >= 0.2 {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    };
    let r = classify::classify(&s, &Selection::default(), &ClassifyParams::default(), &stop);
    assert!(matches!(r, Err(OpError::Cancelled)));
}
