//! Tester, E-6 "Save as real" (`sa_analysis::real_save`): edge cases the developer's unit
//! tests do not cover — very short and empty records, DC only, a band as wide as the rate, a
//! negative shift, the band at the output Nyquist, large down / up rate ratios, 16-bit output
//! of a hot signal with the level kept, cancellation — and a short random sweep of tones
//! (the long one is `slow_e6t_real_sweep.rs`).

mod e6t_common;

use e6t_common::{ctone, measure, mid_peak, sweep};
use sa_analysis::OpError;
use sa_analysis::real_save::{
    self, PCM16_FULL_SCALE, RealSaveParams, RealScale, ShiftOrigin, defaults, warnings,
};
use sa_core::Complex32;
use std::ops::ControlFlow;

fn keep(shift: f64, sr: f64) -> RealSaveParams {
    RealSaveParams {
        shift_hz: shift,
        sample_rate: sr,
        scale: RealScale::Keep,
    }
}

fn conv(x: &[Complex32], sr_in: f64, p: &RealSaveParams) -> Vec<f32> {
    real_save::convert(x, sr_in, p, false, &sa_dsp::no_progress)
        .expect("convert")
        .samples
}

fn db(v: f64) -> f64 {
    20.0 * v.log10()
}

fn add(a: &[Complex32], b: &[Complex32]) -> Vec<Complex32> {
    a.iter().zip(b).map(|(p, q)| p + q).collect()
}

fn max_diff(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    let (s, e) = (n / 8, n - n / 8);
    a[s..e]
        .iter()
        .zip(&b[s..e])
        .fold(0.0f64, |m, (p, q)| m.max(f64::from((p - q).abs())))
}

/// Records of 0 … 99 samples at several rate pairs: no panic, finite output of the resampled
/// length, defaults without a measurable band (fewer than 64 samples) fall back to Fs/4.
#[test]
fn very_short_and_empty_records() {
    for n in [0usize, 1, 2, 3, 10, 50, 63, 64, 99] {
        let x = ctone(n, 700.0, 8000.0, 0.4);
        let d = defaults(&x, 8000.0, None);
        if n < 64 {
            assert_eq!(d.band, None, "{n}");
            assert_eq!(d.params.shift_hz, 2000.0, "{n}");
            assert_eq!(d.params.sample_rate, 8000.0, "{n}");
        }
        assert!(d.params.shift_hz.is_finite() && d.params.sample_rate >= 8000.0);
        for (sr_in, sr_out, shift) in [
            (8000.0, 8000.0, 1500.0),
            (48000.0, 8000.0, 2000.0),
            (8000.0, 48000.0, 10000.0),
            (9600.0, 11025.0, -500.0),
        ] {
            let x = ctone(n, 700.0, sr_in, 0.4);
            for p in [
                keep(shift, sr_out),
                RealSaveParams {
                    scale: RealScale::Peak(-1.0),
                    ..keep(shift, sr_out)
                },
            ] {
                let o = real_save::convert(&x, sr_in, &p, true, &sa_dsp::no_progress)
                    .unwrap_or_else(|e| panic!("{n} samples {sr_in}→{sr_out}: {e:?}"));
                let want = n as f64 * sr_out / sr_in;
                // The three resampling stages round their lengths up: at most 3 extra.
                assert!(
                    (o.samples.len() as f64 - want).abs() <= 3.0,
                    "{n} samples {sr_in}→{sr_out}: {} out",
                    o.samples.len()
                );
                assert!(o.samples.iter().all(|v| v.is_finite()), "{n}");
                assert!(o.gain_db.is_finite(), "{n}: gain {}", o.gain_db);
                assert!(
                    o.samples
                        .iter()
                        .all(|v| f64::from(v.abs()) <= PCM16_FULL_SCALE + 1e-6),
                    "{n}"
                );
            }
        }
    }
}

/// DC only: the band is at 0 Hz, the default puts it at Fs/4 as a tone of the DC's magnitude
/// (level kept); a shift of 0 puts it on the 0 Hz edge, which is warned about.
#[test]
fn dc_only_record() {
    let dc = Complex32::new(0.3, -0.2);
    let x = vec![dc; 24_000];
    let d = defaults(&x, 8000.0, None);
    assert_eq!(d.origin, ShiftOrigin::QuarterRate);
    let (lo, hi) = d.band.expect("band");
    assert!(lo.abs() < 5.0 && hi.abs() < 5.0, "{lo}…{hi}");
    assert_eq!(d.params.shift_hz, 2000.0);
    assert!(warnings(d.band, &d.params).is_empty());
    let y = conv(&x, 8000.0, &keep(2000.0, 8000.0));
    let (amp, df) = measure(&y, 8000.0, 2000.0);
    let want = f64::from(dc.norm());
    assert!(db(amp / want).abs() < 0.1, "amplitude {amp} vs {want}");
    assert!(df.abs() < 0.5, "Δf {df}");
    // Shift 0: on the 0 Hz edge.
    assert!(
        warnings(d.band, &keep(0.0, 8000.0))
            .iter()
            .any(|w| w.contains("0 Hz")),
        "{:?}",
        warnings(d.band, &keep(0.0, 8000.0))
    );
    let y = conv(&x, 8000.0, &keep(0.0, 8000.0));
    assert!(y.iter().all(|v| v.is_finite()));
    eprintln!(
        "DC at the 0 Hz edge: peak {:.1} dB",
        db(mid_peak(&y) / want)
    );
    assert!(mid_peak(&y) <= want * 1.01, "no gain at the edge");
}

/// A band as wide as the rate (complex white noise): the default rate is raised to hold it
/// (no warning); forced to the document's rate the dialog warns, and the conversion still
/// keeps the content inside the band and removes the rest (power about half).
#[test]
fn band_spanning_the_whole_rate() {
    let noise = sa_gen::white_noise(64_000, 0.2, true, 11);
    let x = noise.as_complex().unwrap();
    let d = defaults(x, 8000.0, None);
    let (lo, hi) = d.band.unwrap();
    assert!(hi - lo > 7500.0, "{lo}…{hi}");
    assert_eq!(d.params.sample_rate, 16000.0);
    assert!(warnings(d.band, &d.params).is_empty(), "{:?}", d.params);
    let p = keep(2000.0, 8000.0);
    let w = warnings(d.band, &p);
    assert_eq!(w.len(), 2, "both edges: {w:?}");
    assert!(real_save::check(&p).is_ok(), "a warning, not an error");
    let y = conv(x, 8000.0, &p);
    let n = y.len();
    let pw = |s: &[f32]| s.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / s.len() as f64;
    let p_in = x.iter().map(|c| f64::from(c.norm_sqr())).sum::<f64>() / x.len() as f64;
    // Re() of a complex signal holds half its power; only half the band is kept: ~1/4.
    let ratio = pw(&y[n / 8..n - n / 8]) / p_in;
    assert!((ratio - 0.25).abs() < 0.03, "power ratio {ratio}");
    // At the default (16 kHz, shift 4000) all of it is kept: ~1/2.
    let y = conv(x, 8000.0, &keep(d.params.shift_hz, d.params.sample_rate));
    let n = y.len();
    let ratio = pw(&y[n / 8..n - n / 8]) / p_in;
    assert!((ratio - 0.5).abs() < 0.03, "power ratio {ratio}");
}

/// A negative shift moves the band down: +3000 Hz → 2000 Hz; a tone that would land below
/// 0 Hz is removed, not folded; the band's fold is warned about.
#[test]
fn negative_shift() {
    let sr = 16000.0;
    let a = ctone(32_000, 3000.0, sr, 0.5);
    let y = conv(&a, sr, &keep(-1000.0, sr));
    let (amp, df) = measure(&y, sr, 2000.0);
    assert!(db(amp / 0.5).abs() < 0.1 && df.abs() < 0.5, "{amp} {df}");
    let b = ctone(32_000, 500.0, sr, 0.5);
    let y = conv(&b, sr, &keep(-1000.0, sr));
    assert!(
        db(mid_peak(&y) / 0.5) < -70.0,
        "{:.1} dB",
        db(mid_peak(&y) / 0.5)
    );
    // Both: the output is the +3000 tone's alone.
    let y2 = conv(&add(&a, &b), sr, &keep(-1000.0, sr));
    let y1 = conv(&a, sr, &keep(-1000.0, sr));
    assert!(db(max_diff(&y1, &y2) / 0.5) < -70.0);
    let w = warnings(Some((400.0, 3100.0)), &keep(-1000.0, sr));
    assert!(w.iter().any(|w| w.contains("0 Hz")), "{w:?}");
    // Different output rate and a fractional negative shift.
    let y = conv(&a, sr, &keep(-1234.5, 11025.0));
    let (amp, df) = measure(&y, 11025.0, 1765.5);
    assert!(db(amp / 0.5).abs() < 0.1 && df.abs() < 0.5, "{amp} {df}");
}

/// The band at the output Nyquist: its top exactly at Fs/2 is no warning; centred on Fs/2 it
/// is warned about, the lower half kept and the upper half removed (not folded onto the
/// lower one); a tone exactly at Fs/2 is attenuated, never amplified.
#[test]
fn band_at_the_output_nyquist() {
    assert!(warnings(Some((-500.0, 500.0)), &keep(3500.0, 8000.0)).is_empty());
    assert!(!warnings(Some((-500.0, 500.0)), &keep(3501.0, 8000.0)).is_empty());
    let sr = 8000.0;
    let lo = ctone(24_000, -300.0, sr, 0.5);
    let hi = ctone(24_000, 300.0, sr, 0.5);
    let p = keep(4000.0, sr);
    assert!(
        warnings(Some((-300.0, 300.0)), &p)
            .iter()
            .any(|w| w.contains("Nyquist"))
    );
    let y1 = conv(&lo, sr, &p);
    let (amp, df) = measure(&y1, sr, 3700.0);
    assert!(db(amp / 0.5).abs() < 0.1 && df.abs() < 0.5, "{amp} {df}");
    let y2 = conv(&add(&lo, &hi), sr, &p);
    let d = db(max_diff(&y1, &y2) / 0.5);
    assert!(
        d < -70.0,
        "+300 Hz (→ 4300, would fold onto 3700): {d:.1} dB"
    );
    // Exactly at Nyquist.
    let dc = ctone(24_000, 0.0, sr, 0.5);
    let y = conv(&dc, sr, &p);
    let pk = db(mid_peak(&y) / 0.5);
    eprintln!("tone exactly at Fs/2: {pk:.1} dB");
    assert!(pk < 0.1, "{pk:.1} dB");
}

/// 48000 → 8000: the in-band tone kept (0.1 dB, 0.5 Hz); tones that would alias from above
/// the output Nyquist or fold over 0 Hz leave nothing.
#[test]
fn large_down_ratio_48k_to_8k() {
    let sr = 48_000.0;
    let n = 96_000;
    let t = ctone(n, 1000.0, sr, 0.5);
    let p = keep(2000.0, 8000.0);
    let y0 = conv(&t, sr, &p);
    assert!((y0.len() as i64 - 16_000).abs() <= 2);
    let (amp, df) = measure(&y0, 8000.0, 3000.0);
    assert!(db(amp / 0.5).abs() < 0.1 && df.abs() < 0.5, "{amp} {df}");
    for f in [10_000.0, 6_000.0, -9_000.0, -2_500.0, 20_000.0, -23_000.0] {
        let y = conv(&add(&t, &ctone(n, f, sr, 0.5)), sr, &p);
        let d = db(max_diff(&y0, &y) / 0.5);
        assert!(d < -70.0, "{f} Hz (→ {} Hz): {d:.1} dB", f + 2000.0);
    }
}

/// 8000 → 48000: the tone lands at f + shift (0.1 dB, 0.5 Hz); no images of the 8 kHz input
/// (at ±8 kHz, ±16 kHz from it) nor its mirror in the file.
#[test]
fn large_up_ratio_8k_to_48k() {
    let sr = 8000.0;
    let t = ctone(16_000, 1000.0, sr, 0.5);
    let p = keep(10_000.0, 48_000.0);
    let y = conv(&t, sr, &p);
    assert!((y.len() as i64 - 96_000).abs() <= 2);
    let (amp, df) = measure(&y, 48_000.0, 11_000.0);
    assert!(db(amp / 0.5).abs() < 0.1 && df.abs() < 0.5, "{amp} {df}");
    for img in [3000.0, 19_000.0, 9000.0, 1000.0, 10_000.0, 2000.0] {
        let (a, _) = measure(&y, 48_000.0, img);
        assert!(
            db(a / 0.5) < -70.0,
            "image at {img} Hz: {:.1} dB",
            db(a / 0.5)
        );
    }
    // Out of band at the input (|f| near its Nyquist) still lands right.
    let t = ctone(16_000, -3700.0, sr, 0.5);
    let y = conv(&t, sr, &p);
    let (amp, df) = measure(&y, 48_000.0, 6300.0);
    assert!(db(amp / 0.5).abs() < 0.1 && df.abs() < 0.5, "{amp} {df}");
}

/// 16-bit output with the level kept on a hot signal (peak 1.5): lowered to full scale, never
/// clipped; float output keeps 1.5; a peak target of 0 dBFS is capped at full scale too.
#[test]
fn pcm16_keep_level_on_a_hot_signal_never_clips() {
    let x = ctone(16_000, 300.0, 8000.0, 1.5);
    let p = keep(1500.0, 8000.0);
    let o = real_save::convert(&x, 8000.0, &p, true, &sa_dsp::no_progress).unwrap();
    let pk = o
        .samples
        .iter()
        .fold(0.0f64, |m, v| m.max(f64::from(v.abs())));
    assert!(pk <= PCM16_FULL_SCALE + 1e-7, "peak {pk}");
    assert!((pk - PCM16_FULL_SCALE).abs() < 1e-4, "peak {pk}");
    assert!(o.gain_db < -3.0, "gain {}", o.gain_db);
    let o2 = real_save::convert(&x, 8000.0, &p, false, &sa_dsp::no_progress).unwrap();
    assert_eq!(o2.gain_db, 0.0);
    let (amp, _) = measure(&o2.samples, 8000.0, 1800.0);
    assert!(db(amp / 1.5).abs() < 0.1, "{amp}");
    // Quantized as a PCM16 writer does (×32768, rounded): no sample beyond 32767, a clean
    // tone (the 3rd / 5th harmonics that clipping makes, at 2600 / 1000 Hz, below −90 dB).
    let q: Vec<f32> = o
        .samples
        .iter()
        .map(|v| (f64::from(*v) * 32768.0).round())
        .inspect(|q| assert!(*q <= 32767.0 && *q >= -32767.0, "{q}"))
        .map(|q| (q / 32768.0) as f32)
        .collect();
    let (a1, _) = measure(&q, 8000.0, 1800.0);
    for h in [2600.0, 1000.0] {
        let (ah, _) = measure(&q, 8000.0, h);
        assert!(
            db(ah / a1) < -90.0,
            "harmonic at {h} Hz: {:.1} dB",
            db(ah / a1)
        );
    }
    let pk0 = RealSaveParams {
        scale: RealScale::Peak(0.0),
        ..p
    };
    let o = real_save::convert(&x, 8000.0, &pk0, false, &sa_dsp::no_progress).unwrap();
    let pk = o
        .samples
        .iter()
        .fold(0.0f64, |m, v| m.max(f64::from(v.abs())));
    assert!(pk <= PCM16_FULL_SCALE + 1e-7, "Peak 0 dBFS: {pk}");
}

/// Cancelled through the progress callback at any stage: `Cancelled`, never a result.
#[test]
fn cancelled_conversion() {
    let x = ctone(200_000, 300.0, 9600.0, 0.5);
    for (sr_out, shift) in [(8000.0, 1800.0), (48_000.0, 12_000.0), (9600.0, 2400.0)] {
        for stop_at in [0.0f32, 0.2, 0.5, 0.9] {
            let p = keep(shift, sr_out);
            let r = real_save::convert(&x, 9600.0, &p, false, &|f| {
                if f >= stop_at {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            });
            assert!(
                matches!(r, Err(OpError::Cancelled)),
                "{sr_out} Hz shift {shift} stop at {stop_at}: {:?}",
                r.map(|o| o.samples.len())
            );
        }
    }
}

/// Invalid settings are refused with a message, never a panic (the dsp function asserts).
#[test]
fn invalid_settings_are_errors_not_panics() {
    let x = ctone(1000, 300.0, 8000.0, 0.5);
    for p in [
        keep(0.0, 0.0),
        keep(0.0, -8000.0),
        keep(0.0, f64::NAN),
        keep(0.0, f64::INFINITY),
        keep(f64::NAN, 8000.0),
        keep(f64::NEG_INFINITY, 8000.0),
        RealSaveParams {
            scale: RealScale::Peak(1.0),
            ..keep(0.0, 8000.0)
        },
        RealSaveParams {
            scale: RealScale::Peak(f64::NAN),
            ..keep(0.0, 8000.0)
        },
    ] {
        let r = real_save::convert(&x, 8000.0, &p, false, &sa_dsp::no_progress);
        assert!(matches!(r, Err(OpError::Invalid(_))), "{p:?}");
    }
    for sr in [0.0, -1.0, f64::NAN] {
        let r = real_save::convert(&x, sr, &keep(0.0, 8000.0), false, &sa_dsp::no_progress);
        assert!(matches!(r, Err(OpError::Invalid(_))), "sr_in {sr}");
    }
}

/// Metadata with a negative shift: the carrier moves down, the RF of 0 Hz up.
#[test]
fn metadata_with_a_negative_shift() {
    let mut params = sa_core::SignalParams::default();
    params.set_carrier(Some(3000.0), sa_core::ParamSource::Derived);
    params.rf_centre = Some(14.1e6);
    let op = sa_core::OpRecord::new("copy", serde_json::json!({}));
    let meta = sa_analysis::ops::doc_meta(&op, &params);
    let p = keep(-1000.0, 8000.0);
    let x = ctone(8000, 3000.0, 16_000.0, 0.5);
    let o = real_save::convert(&x, 16_000.0, &p, false, &sa_dsp::no_progress).unwrap();
    let m = real_save::real_meta(&meta, &p, &o, 16_000.0);
    assert_eq!(m.params.carrier.unwrap().value, 2000.0);
    assert_eq!(m.params.rf_centre, Some(14.1e6 + 1000.0));
    assert!(!m.is_iq());
    assert_eq!(m.op.params["shift_hz"].as_f64(), Some(-1000.0));
    assert_eq!(m.op.params["sr_out"].as_f64(), Some(8000.0));
}

/// Short random sweep (40 tones; the long one is in `slow_e6t_real_sweep.rs`): in band within
/// 0.5 Hz / 0.1 dB, out of band below −70 dB.
#[test]
fn random_tones_short_sweep() {
    let (ni, no, _, _, _, _) = sweep(0xE6_0001, 40);
    assert!(ni >= 8 && no >= 8, "{ni} in band, {no} out of band");
}

/// The measurement helper itself: a real tone 0.3 Hz off and 0.05 dB low reads as such.
#[test]
fn measure_helper_self_check() {
    let sr = 8000.0;
    let a = 0.5 * 10f64.powf(-0.05 / 20.0);
    let y: Vec<f32> = (0..16_000)
        .map(|k| (a * (std::f64::consts::TAU * 1234.3 * k as f64 / sr + 0.7).cos()) as f32)
        .collect();
    let (amp, df) = measure(&y, sr, 1234.0);
    assert!((df - 0.3).abs() < 0.01, "Δf {df}");
    assert!((db(amp / 0.5) + 0.05).abs() < 0.01, "{} dB", db(amp / 0.5));
}
