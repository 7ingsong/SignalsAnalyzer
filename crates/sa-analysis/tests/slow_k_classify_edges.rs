//! K-1 / K-2 review cases: the envelope kurtosis of narrow signals at a high sample rate
//! (the noise through the band filter's skirts is accounted for), Gaussian bands, the bounded
//! time–frequency profile, digital silence, an explicit selection longer than the longest
//! segment, and two separated signals of the same level.

mod k_common;

use k_common::*;
use sa_analysis::classify::{self, ClassifyParams, SignalClass, select};
use sa_core::{Samples, Selection, Signal, SignalKind};

/// A constant envelope reads ≈ 1 at a low in-band SNR in a narrow band at 48 kHz: the noise
/// the analytic filter lets through (skirts included) is removed, not just the in-band bins.
#[test]
fn narrow_constant_envelope_at_48k_low_snr() {
    // FSK-2 75 Bd / 170 Hz in a 300 Hz band; tone in a 100 Hz band. The full-band SNR is
    // chosen for an in-band SNR of about 3–6 dB.
    let cases: [(&[&str], (f64, f64)); 2] = [
        (
            &[
                "fsk", "--levels", "2", "--sr", "48000", "--dur", "6", "--freq", "1800", "--baud",
                "75", "--shift", "170", "--snr", "-14", "--seed", "3",
            ],
            (1650.0, 1950.0),
        ),
        (
            &[
                "tone", "--sr", "48000", "--dur", "6", "--freq", "1000", "--snr", "-19", "--seed",
                "4",
            ],
            (950.0, 1050.0),
        ),
    ];
    for (args, (lo, hi)) in cases {
        let s = make(args);
        let r = in_band(&s, lo, hi);
        let f = &r.features;
        assert!(
            (1.5..9.0).contains(&f.snr_db),
            "{args:?}: in-band SNR {:.1} dB: {}",
            f.snr_db,
            summary(&r)
        );
        assert!(
            f.kurtosis_corrected < 1.15,
            "{args:?}: k {:.3} (raw {:.3}): {}",
            f.kurtosis_corrected,
            f.kurtosis,
            summary(&r)
        );
    }
}

/// A Gaussian band reads ≈ 2 at 8 kHz and at 48 kHz (the correction does not over-subtract).
#[test]
fn gaussian_band_kurtosis_is_two() {
    for (sr, lo, hi) in [(8000.0, 500.0, 2500.0), (48000.0, 3000.0, 9000.0)] {
        let s = noisy(&real(band_noise(sr, 4.0, lo, hi, 0.3, 21), sr), 20.0, 22);
        let r = in_band(&s, lo - 100.0, hi + 100.0);
        let k = r.features.kurtosis_corrected;
        assert!(
            (k - 2.0).abs() <= 0.15,
            "{sr} Hz: k {k:.3}: {}",
            summary(&r)
        );
    }
}

/// The profile stays within MAX_CELLS columns × bins whatever the rate and length, with at
/// least MIN_PROFILE_COLUMNS columns when the record has them.
#[test]
fn profile_dimensions_are_bounded() {
    let cases = [
        (2.4e6, 2.4e6 * 600.0, SignalKind::Complex),
        (2.4e6, 2.4e6 * 60.0, SignalKind::Complex),
        (2.4e6, 2.4e6 * 1.0, SignalKind::Complex),
        (192_000.0, 192_000.0 * 3600.0, SignalKind::Real),
        (48_000.0, 48_000.0 * 3600.0, SignalKind::Real),
        (8000.0, 8000.0 * 10.0, SignalKind::Real),
    ];
    for (sr, len, kind) in cases {
        let len = len as usize;
        let (fft, hop, cols) = select::profile_dims(sr, len, kind);
        let bins = match kind {
            SignalKind::Real => fft / 2 + 1,
            SignalKind::Complex => fft,
        };
        assert!(
            bins * cols <= select::MAX_CELLS,
            "{sr} Hz × {len}: fft {fft} hop {hop} cols {cols}"
        );
        assert!(cols <= select::MAX_COLUMNS);
        assert!(
            cols >= select::MIN_PROFILE_COLUMNS.min(len / fft),
            "{sr} Hz × {len}: fft {fft} hop {hop} cols {cols}"
        );
        assert!(fft >= select::MIN_PROFILE_FFT && hop >= fft);
    }
    // A real computation at 2.4 MS/s I/Q gets the same bounded dimensions.
    let n = 1_200_000;
    let v: Vec<sa_core::Complex32> = (0..n)
        .map(|i| {
            let p = 0.01 * i as f32;
            sa_core::Complex32::new(p.cos(), p.sin())
        })
        .collect();
    let s = Signal::new(Samples::Complex(v.into()), 2.4e6, "iq");
    let p = select::profile(&s, &sa_dsp::no_progress).unwrap();
    let (fft, hop, cols) = select::profile_dims(2.4e6, n, SignalKind::Complex);
    assert_eq!((p.fft, p.hop, p.cols, p.bins), (fft, hop, cols, fft));
    assert!(p.lin.len() <= select::MAX_CELLS);
}

/// The profile can be cancelled between its chunks.
#[test]
fn profile_is_cancellable() {
    let s = real(vec![0.1f32; 8000 * 200], 8000.0);
    let r = select::profile(&s, &|f| {
        if f > 0.2 {
            std::ops::ControlFlow::Break(())
        } else {
            std::ops::ControlFlow::Continue(())
        }
    });
    assert!(matches!(r, Err(sa_analysis::OpError::Cancelled)));
}

/// Digital silence: no panic, the envelope features are undefined (NaN → JSON null), a
/// warning says so, and the answer is noise (or unknown).
#[test]
fn digital_silence() {
    let s = real(vec![0.0f32; 8000 * 3], 8000.0);
    let r = auto(&s);
    assert!(r.features.kurtosis.is_nan(), "{}", summary(&r));
    assert!(
        r.warnings.iter().any(|w| w.contains("digital silence")),
        "{:?}",
        r.warnings
    );
    assert!(
        matches!(r.class, SignalClass::Noise | SignalClass::Unknown),
        "{}",
        summary(&r)
    );
    let v = serde_json::to_value(&r).unwrap();
    assert!(v["features"]["kurtosis"].is_null());
}

/// An explicit V selection longer than max_segment_s is cut to its most active stretch, with
/// a note.
#[test]
fn long_explicit_selection_is_capped() {
    let sr = 8000.0;
    let mut v = vec![0.0f32; (sr * 40.0) as usize];
    let b = make(&[
        "psk", "--order", "2", "--sr", "8000", "--dur", "12", "--freq", "1800", "--baud", "600",
        "--pulse", "rrc", "--snr", "25",
    ]);
    let at = (sr * 20.0) as usize;
    for (o, x) in v[at..].iter_mut().zip(b.samples.as_real().unwrap().iter()) {
        *o = *x;
    }
    let s = noisy(&real(v, sr), 30.0, 5);
    let r = classify::classify(
        &s,
        &Selection::default().with_time(0, s.info.len),
        &ClassifyParams {
            max_segment_s: 10.0,
        },
        &sa_dsp::no_progress,
    )
    .unwrap();
    let (a, e) = r.selection.range;
    assert!(
        (e - a) as f64 <= 10.5 * sr,
        "{:?}: {:?}",
        r.selection.range,
        r.selection.notes
    );
    assert!(a as f64 >= 19.0 * sr, "{:?}", r.selection.range);
    assert!(
        r.selection.segment_auto,
        "a cut selection is marked as automatic"
    );
    assert!(
        r.selection.notes.iter().any(|n| n.contains("longer than")),
        "{:?}",
        r.selection.notes
    );
    expect_class(&r, SignalClass::Psk, "BPSK in the active stretch");
}

/// Two separated signals of the same level are not merged into one band.
#[test]
fn separated_signals_of_equal_level_are_not_merged() {
    let a = make(&[
        "psk", "--order", "4", "--sr", "8000", "--dur", "6", "--freq", "1000", "--baud", "600",
        "--pulse", "rrc", "--amp", "0.3",
    ]);
    let b = make(&[
        "fsk", "--levels", "2", "--sr", "8000", "--dur", "6", "--freq", "2900", "--baud", "75",
        "--shift", "400", "--amp", "0.3",
    ]);
    let sum: Vec<f32> = a
        .samples
        .as_real()
        .unwrap()
        .iter()
        .zip(b.samples.as_real().unwrap())
        .map(|(x, y)| x + y)
        .collect();
    let s = noisy(&real(sum, 8000.0), 25.0, 13);
    let r = auto(&s);
    let (lo, hi) = r.selection.band;
    assert!(
        !(lo < 1300.0 && hi > 2700.0),
        "both signals in one band {lo:.0}–{hi:.0}: {}",
        summary(&r)
    );
}
