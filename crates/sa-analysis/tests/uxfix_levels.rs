//! QA of the automatic sonogram level (S-3, S-6) on real tiles from `SonogramModel`:
//! known noise floor and tone power, Top / bottom placement, all-zero / constant input,
//! a huge carrier vs weak signals, leading digital silence, hysteresis / stability.

use std::time::{Duration, Instant};

use sa_analysis::SonogramModel;
use sa_analysis::levels::{
    FLOOR_MARGIN_DB, HYSTERESIS_DB, MIN_ABOVE_FLOOR_DB, auto_top_db, level_stats, with_hysteresis,
};
use sa_core::{Complex32, Samples};
use sa_dsp::{StftParams, WindowKind};

const IMAGE: f32 = 50.0;

fn params(n: usize) -> StftParams {
    StftParams {
        fft_size: n,
        hop: n,
        window: WindowKind::Hann,
        hres: false,
    }
}

/// Stats of the whole signal at full resolution (level 0) once every tile is ready.
fn stats(x: Samples, sr: f64, n: usize) -> sa_analysis::levels::LevelStats {
    stats_range(x, sr, n, None)
}

fn stats_range(
    x: Samples,
    sr: f64,
    n: usize,
    t: Option<(f64, f64)>,
) -> sa_analysis::levels::LevelStats {
    stats_view(x, sr, n, t, None)
}

/// Stats of the view, frequencies restricted to `band` (the app's Filter provenance rule).
fn stats_view(
    x: Samples,
    sr: f64,
    n: usize,
    t: Option<(f64, f64)>,
    band: Option<(f64, f64)>,
) -> sa_analysis::levels::LevelStats {
    let m = SonogramModel::new(x, sr, params(n)).unwrap();
    let l = m.layout();
    let (t0, t1) = t.unwrap_or((l.col_to_time(0.0), l.col_to_time(l.n_cols as f64)));
    let (f_lo, f_hi) = l.full_freq_range();
    let (f_lo, f_hi) = band.map_or((f_lo, f_hi), |(a, b)| (f_lo.max(a), f_hi.min(b)));
    let start = Instant::now();
    let v = loop {
        let v = m.tiles_for_view(t0, t1, l.n_cols as f32 * 2.0);
        if v.missing == 0 {
            break v;
        }
        assert!(start.elapsed() < Duration::from_secs(60), "tiles timeout");
        std::thread::sleep(Duration::from_millis(2));
    };
    level_stats(&v.tiles, t0, t1, f_lo, f_hi).expect("no stats")
}

fn db(a: f64) -> f32 {
    (20.0 * a.log10()) as f32
}

/// Complex tone of amplitude A (−40 dBFS) in complex white noise: median ≈ per-bin noise
/// power, high percentile ≈ tone, Top = tone + 5 dB within the clamps, bottom = Top − Image
/// lies below the floor.
#[test]
fn tone_in_noise_known_levels() {
    let sr = 48_000.0;
    let n = 256;
    let len = 48_000 * 4;
    let amp = 0.01; // −40 dBFS
    let rms = 1e-3; // per-bin floor: 10·log10(rms²·ENBW/N)
    let tone = sa_gen::complex_tone(sr, len, 6_000.0, amp);
    let noise = sa_gen::white_noise(len, rms, true, 3);
    let x: Samples = match (&tone, &noise) {
        (Samples::Complex(a), Samples::Complex(b)) => a
            .iter()
            .zip(b.iter())
            .map(|(u, v)| *u + *v)
            .collect::<Vec<Complex32>>()
            .into(),
        _ => unreachable!(),
    };
    let s = stats(x, sr, n);
    let floor = (10.0 * (rms * rms * 1.5 / n as f64).log10()) as f32;
    // Median of |X|² of complex Gaussian noise is ln2 ≈ −1.6 dB below the mean.
    assert!(
        (s.median_db - (floor - 1.6)).abs() < 2.0,
        "median {} vs floor {floor}",
        s.median_db
    );
    assert!((s.max_db - db(amp)).abs() < 1.0, "max {}", s.max_db);
    // Tone (±1–2 bins of 256 = ~1.2 %) is above the 99.5th percentile.
    // p99.5 lands on the main lobe (Hann side bins are −6 dB).
    assert!((s.high_db - db(amp)).abs() < 7.0, "high {}", s.high_db);
    let top = auto_top_db(&s, IMAGE);
    let expected = (s.high_db + 5.0).clamp(
        s.median_db + MIN_ABOVE_FLOOR_DB,
        s.median_db + IMAGE - FLOOR_MARGIN_DB,
    );
    assert_eq!(top, expected);
    assert!(
        (top - db(amp)).abs() <= 6.0,
        "top {top} vs tone {}",
        db(amp)
    );
    let bottom = top - IMAGE;
    assert!(
        bottom < s.median_db - FLOOR_MARGIN_DB + 0.01,
        "bottom {bottom} median {}",
        s.median_db
    );
}

/// Weak SDR-like recording (floor ≈ −110 dB, signals ≈ −80 dB): the top follows the data,
/// not 0 dBFS.
#[test]
fn weak_recording_is_not_black() {
    let sr = 50_000.0;
    let len = 50_000 * 2;
    let x = sa_gen::add_awgn(&sa_gen::complex_tone(sr, len, -7_000.0, 1e-4), 20.0, 5);
    let s = stats(x, sr, 512);
    let top = auto_top_db(&s, IMAGE);
    assert!(top < -60.0 && top > -100.0, "top {top} {s:?}");
    assert!(s.median_db > top - IMAGE, "floor below the palette");
}

/// All-zero, constant (DC) and noise-only inputs: finite levels, no panic, floor inside the
/// palette.
#[test]
fn zero_constant_and_noise_only() {
    let sr = 8_000.0;
    let len = 8_000 * 2;
    // Zeros (STFT floor −300 dB everywhere).
    let z: Samples = vec![0.0f32; len].into();
    let s = stats(z, sr, 256);
    let top = auto_top_db(&s, IMAGE);
    assert!(top.is_finite(), "{top}");
    // Constant DC: one strong bin.
    let c: Samples = vec![0.5f32; len].into();
    let s = stats(c, sr, 256);
    let top = auto_top_db(&s, IMAGE);
    assert!(top.is_finite(), "{top} {s:?}");
    // Noise only: top = median + 35.
    let w = sa_gen::white_noise(len, 0.01, false, 1);
    let s = stats(w, sr, 256);
    let top = auto_top_db(&s, IMAGE);
    assert!(
        (top - (s.median_db + MIN_ABOVE_FLOOR_DB)).abs() < 1e-3,
        "{top} {s:?}"
    );
}

/// A full-scale carrier next to weak signals: the weak ones stay visible (floor in the
/// palette), the carrier saturates.
#[test]
fn huge_carrier_vs_weak_signals() {
    let sr = 48_000.0;
    let len = 48_000 * 2;
    let x = sa_gen::multitone(
        sr,
        len,
        &[
            (3_000.0, 0.9, 0.0),
            (9_000.0, 3e-4, 0.0),
            (12_000.0, 3e-4, 0.0),
        ],
    );
    let x = sa_gen::add_awgn(&x, 40.0, 2); // floor ~ far below the weak tones
    let s = stats(x, sr, 512);
    let top = auto_top_db(&s, IMAGE);
    assert!(top <= s.median_db + IMAGE - FLOOR_MARGIN_DB + 1e-3);
    assert!(top < s.max_db, "carrier should saturate: top {top} {s:?}");
    // Weak tones at −76 dBFS (amplitude 3e-4 real → −76.5 dB) are above the bottom.
    assert!(
        db(3e-4) > top - IMAGE,
        "weak tones below the palette: top {top}"
    );
}

/// A recording with leading digital silence (zeros) over 60 % of the view: the level must
/// follow the actual signal, not the −300 dB STFT floor of the silent part.
#[test]
fn leading_digital_silence_does_not_wreck_the_level() {
    let sr = 8_000.0;
    let len = 8_000 * 10;
    let sig = sa_gen::add_awgn(&sa_gen::tone(sr, len, 1_000.0, 0.01, 0.0), 20.0, 4);
    let mut v = match sig {
        Samples::Real(r) => r.to_vec(),
        _ => unreachable!(),
    };
    for x in v.iter_mut().take(len * 6 / 10) {
        *x = 0.0;
    }
    let s = stats(v.into(), sr, 256);
    let top = auto_top_db(&s, IMAGE);
    // The real signal is a −46 dBFS tone (0.01 real → −46 dB) over a noise floor ~−80 dB.
    assert!(
        top > -80.0,
        "top {top} dB: digital silence (STFT floor −300 dB) pulled the level down, the \
         signal saturates; stats {s:?}"
    );
}

/// Stability: the same signal with a different noise seed / slightly shifted view does not
/// move the level by more than the hysteresis.
#[test]
fn stable_under_small_changes() {
    let sr = 8_000.0;
    let len = 8_000 * 8;
    let mk = |seed| sa_gen::add_awgn(&sa_gen::tone(sr, len, 1_500.0, 0.05, 0.0), 15.0, seed);
    let a = auto_top_db(&stats(mk(1), sr, 256), IMAGE);
    let b = auto_top_db(&stats(mk(2), sr, 256), IMAGE);
    assert!((a - b).abs() < HYSTERESIS_DB, "{a} vs {b}");
    assert_eq!(with_hysteresis(Some(a), b), a);
    // A 5 % shift of the view.
    let c = auto_top_db(&stats_range(mk(1), sr, 256, Some((0.4, 7.6))), IMAGE);
    assert!((a - c).abs() < HYSTERESIS_DB, "{a} vs {c}");
    // Hysteresis boundaries.
    assert_eq!(with_hysteresis(Some(-40.0), -40.0 - HYSTERESIS_DB), -41.5);
    assert_eq!(with_hysteresis(Some(-40.0), -41.49), -40.0);
}

/// Filter (function 8) result: a QPSK of ±6 kHz in noise, kept band ±8 kHz of an I/Q record
/// at 48 kHz (≈ 33 % of the view); the stop band is ≈ 100 dB down and would be the median.
/// With the statistics of the kept band (the document's provenance, `levels::level_band`)
/// the pass band keeps its texture: the in-band median well inside the palette, almost
/// nothing saturated; the whole-view statistics would cap Top at the stop band.
#[test]
fn filtered_band_is_not_saturated() {
    let sr = 48_000.0;
    let p = sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Qpsk,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: sr,
        carrier: 0.0,
        baud: 9_000.0,
        len: 48_000 * 2,
        amp: 0.01,
        complex: true,
        seed: 3,
    };
    let x = sa_gen::add_awgn(&sa_gen::shaped(&p), 25.0, 4);
    let y = sa_dsp::spectral::filter_band(
        &x,
        sr,
        (-8_000.0, 8_000.0),
        true,
        &sa_dsp::spectral::BandSpec::default(),
        &sa_dsp::no_progress,
    )
    .unwrap();
    let n = 512;
    let whole = stats(y.clone(), sr, n);
    assert!(
        whole.median_db < whole.high_db - 60.0,
        "the whole-view median is the stop band: {whole:?}"
    );
    let op = sa_core::OpRecord::new("filter", serde_json::json!({"band": [-8000.0, 8000.0]}));
    let band = sa_analysis::levels::level_band(&op);
    let s = stats_view(y.clone(), sr, n, None, band);
    let top = auto_top_db(&s, IMAGE);
    assert!(
        top >= s.high_db + 5.0 - 1e-3,
        "pass band not saturated: {top} {s:?}"
    );
    assert!(
        auto_top_db(&whole, IMAGE) < top - 20.0,
        "whole view would cap Top at the stop band"
    );
    // In-band values (|f| < 5 kHz) through the STFT of the filtered signal.
    let stft = sa_dsp::Stft::new(params(n), y.kind()).unwrap();
    let spec = stft.compute_all(&y, 1);
    let df = sr / n as f64;
    let mut inband: Vec<f32> = Vec::new();
    for c in 0..spec.cols {
        for (k, &v) in spec.column(c).iter().enumerate() {
            // Bins are ordered −sr/2 … sr/2 for complex signals.
            let f = (k as f64 - (spec.bins / 2) as f64) * df;
            if f.abs() < 5_000.0 {
                inband.push(v);
            }
        }
    }
    inband.sort_by(f32::total_cmp);
    let med = inband[inband.len() / 2];
    let sat = inband.iter().filter(|&&v| v >= top).count() as f32 / inband.len() as f32;
    assert!(
        med < top - 6.0 && med > top - IMAGE,
        "in-band median {med} not inside the palette (top {top})"
    );
    assert!(
        sat < 0.02,
        "{:.1} % of the pass band saturated",
        100.0 * sat
    );
}

/// Up-sampling Resample (function 23) of a QPSK in noise, real 8 kHz → 48 kHz and I/Q
/// 8 kHz → 48 kHz: 5/6 of the result is the resampler's empty stop band, whose median
/// capped Top ~60 dB below the signal (the user's "bright red signal after the resampler").
/// With the statistics of the original band (`levels::level_band` of the resample record)
/// the signal keeps its texture; the result is finite and keeps the input's RMS.
#[test]
fn upsampled_signal_is_not_saturated() {
    use sa_analysis::{OpKind, Operation};
    for complex in [false, true] {
        let sr = 8000.0;
        let p = sa_gen::ShapedParams {
            constellation: sa_gen::Constellation::Qpsk,
            pulse: sa_gen::Pulse::rrc(0.35),
            sample_rate: sr,
            carrier: if complex { -1000.0 } else { 1800.0 },
            baud: 1200.0,
            len: 8000 * 3,
            amp: 0.3,
            complex,
            seed: 5,
        };
        let x = sa_gen::add_awgn(&sa_gen::shaped(&p), 25.0, 6);
        let sig = sa_core::Signal::new(x.clone(), sr, "q");
        let mut op = Operation::new(OpKind::Resample);
        op.params.sr = Some(48_000.0);
        let d = op
            .apply(
                &sig,
                &sa_core::Selection::default(),
                &sa_core::SignalParams::default(),
                &sa_dsp::no_progress,
            )
            .unwrap();
        let y = d.signal.samples.clone();
        assert_eq!(y.kind(), x.kind(), "complex {complex}: kind kept");
        let rms = |s: &Samples, a: f64, b: f64| -> f64 {
            let n = s.len();
            let (i0, i1) = ((a * n as f64) as usize, (b * n as f64) as usize);
            let e: f64 = match s {
                Samples::Real(v) => v[i0..i1].iter().map(|v| f64::from(*v).powi(2)).sum(),
                Samples::Complex(v) => v[i0..i1].iter().map(|v| f64::from(v.norm_sqr())).sum(),
            };
            (e / (i1 - i0) as f64).sqrt()
        };
        let (rx, ry) = (rms(&x, 0.1, 0.9), rms(&y, 0.1, 0.9));
        assert!(
            (ry / rx - 1.0).abs() < 0.01,
            "complex {complex}: RMS {rx} → {ry}"
        );
        let finite = match &y {
            Samples::Real(v) => v.iter().all(|v| v.is_finite()),
            Samples::Complex(v) => v.iter().all(|v| v.re.is_finite() && v.im.is_finite()),
        };
        assert!(finite);
        let band = sa_analysis::levels::level_band(&d.record);
        assert_eq!(band, Some((-4000.0, 4000.0)));
        let n = 512;
        let whole = stats(y.clone(), 48_000.0, n);
        let s = stats_view(y.clone(), 48_000.0, n, None, band);
        let top = auto_top_db(&s, IMAGE);
        assert!(
            top >= s.high_db + 5.0 - 1e-3,
            "complex {complex}: signal not saturated: {top} {s:?}"
        );
        assert!(
            auto_top_db(&whole, IMAGE) < top - 20.0,
            "complex {complex}: the whole view would cap Top at the empty band"
        );
    }
    // A down-sampling (or a small correction) keeps the whole-view rule.
    let rec = |a: f64, b: f64| {
        sa_core::OpRecord::new("resample", serde_json::json!({"sr_in": a, "sr_out": b}))
    };
    assert_eq!(
        sa_analysis::levels::level_band(&rec(48_000.0, 8000.0)),
        None
    );
    assert_eq!(sa_analysis::levels::level_band(&rec(8000.0, 8061.58)), None);
}

/// The up-sampling level band is inherited by children that keep the frequency axis (Copy,
/// Shift moves it, a further resample keeps / narrows it) and dropped by those that change it.
#[test]
fn upsampled_level_band_is_inherited() {
    use sa_analysis::levels::{level_band_chain, level_band_inherited};
    use sa_core::OpRecord;
    use serde_json::json;
    let up = OpRecord::new("resample", json!({"sr_in": 8000.0, "sr_out": 48_000.0}));
    let copy = OpRecord::new("copy", json!({"time": [0, 100]}));
    let shift = OpRecord::new("shift", json!({"hz": 1000.0}));
    let env = OpRecord::new("envelope", json!({}));
    let filt = OpRecord::new("filter", json!({"band": [1000.0, 2000.0]}));
    let up2 = OpRecord::new("resample", json!({"sr_in": 48_000.0, "sr_out": 96_000.0}));
    let down = OpRecord::new("resample", json!({"sr_in": 48_000.0, "sr_out": 24_000.0}));
    let b = Some((-4000.0, 4000.0));
    assert_eq!(level_band_chain([&up, &copy]), b);
    assert_eq!(
        level_band_chain([&up, &copy, &shift]),
        Some((-3000.0, 5000.0))
    );
    assert_eq!(level_band_chain([&up, &env]), None);
    assert_eq!(level_band_chain([&up, &filt]), Some((1000.0, 2000.0)));
    assert_eq!(level_band_chain([&up, &up2]), b);
    assert_eq!(level_band_chain([&up, &down]), b);
    assert_eq!(level_band_inherited(&copy, None), None);
    // Shift & resample: the band moves onto the new axis and is clipped; inside the parent's
    // band it is the whole axis (no restriction).
    let sr_real = OpRecord::new(
        "shift_resample",
        json!({"band": [3000.0, 5000.0], "sr_out": 4000.0, "iq": false}),
    );
    assert_eq!(level_band_chain([&up, &sr_real]), Some((0.0, 1000.0)));
    let sr_iq = OpRecord::new(
        "shift_resample",
        json!({"band": [3000.0, 5000.0], "sr_out": 2000.0, "iq": true}),
    );
    assert_eq!(level_band_chain([&up, &sr_iq]), Some((-1000.0, 0.0)));
    let inside = OpRecord::new(
        "shift_resample",
        json!({"band": [1000.0, 2000.0], "sr_out": 1000.0, "iq": true}),
    );
    assert_eq!(level_band_chain([&up, &inside]), None);
    // Saved with the file: an opened document takes the band from its metadata.
    let meta = sa_core::DocMeta {
        writer: "t".into(),
        op: copy.clone(),
        params: Default::default(),
        hints: Default::default(),
        iq: true,
        level_band: Some((-4000.0, 4000.0)),
    };
    let open = OpRecord::new(
        "open_wav",
        json!({"meta": serde_json::to_value(&meta).unwrap()}),
    );
    assert_eq!(level_band_chain([&open, &copy]), b);
}
