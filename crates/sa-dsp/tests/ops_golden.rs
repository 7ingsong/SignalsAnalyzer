//! Golden tests of the M2 signal-preparation math (T-3/4/5, T-13..T-21) on `sa-gen` signals
//! with known parameters.

use sa_core::{Complex32, Samples};
use sa_dsp::measure::tone;
use sa_dsp::no_progress;
use sa_dsp::resample::{IQ_TO_REAL_CUTOFF, ResampleParams, iq_to_real, resample};
use sa_dsp::spectral::{BandSpec, filter_band, invert, remove_rect, shift, translate_down};
use sa_dsp::{Stft, StftParams, WindowKind};

const SR: f64 = 8000.0;

fn db(x: f64) -> f64 {
    20.0 * x.max(1e-30).log10()
}

fn slice(x: &Samples, a: usize, b: usize) -> Samples {
    match x {
        Samples::Real(v) => v[a..b].to_vec().into(),
        Samples::Complex(v) => v[a..b].to_vec().into(),
    }
}

/// Amplitude of the strongest line within ±5 Hz of `f`, measured on the middle half.
fn amp_at(x: &Samples, sr: f64, f: f64) -> f64 {
    let n = x.len();
    tone(&slice(x, n / 4, 3 * n / 4), sr, f - 5.0, f + 5.0)
        .unwrap()
        .amp
}

fn freq_near(x: &Samples, sr: f64, f: f64, span: f64) -> f64 {
    let n = x.len();
    tone(&slice(x, n / 4, 3 * n / 4), sr, f - span, f + span)
        .unwrap()
        .freq
}

fn three_tones(n: usize) -> Samples {
    sa_gen::multitone(
        SR,
        n,
        &[(1000.0, 0.3, 0.1), (1800.0, 0.3, 0.2), (3000.0, 0.3, 0.3)],
    )
}

#[test]
fn filter_keeps_band_flat_and_kills_the_rest() {
    let x = three_tones(64_000);
    let y = filter_band(
        &x,
        SR,
        (1500.0, 2100.0),
        true,
        &BandSpec::default(),
        &no_progress,
    )
    .unwrap();
    assert_eq!(y.len(), x.len());
    assert!(db(amp_at(&y, SR, 1800.0) / 0.3).abs() < 0.001);
    assert!(db(amp_at(&y, SR, 1000.0) / 0.3) < -85.0);
    assert!(db(amp_at(&y, SR, 3000.0) / 0.3) < -85.0);

    let r = filter_band(
        &x,
        SR,
        (1500.0, 2100.0),
        false,
        &BandSpec::default(),
        &no_progress,
    )
    .unwrap();
    assert!(db(amp_at(&r, SR, 1800.0) / 0.3) < -85.0);
    assert!(db(amp_at(&r, SR, 1000.0) / 0.3).abs() < 0.001);
    assert!(db(amp_at(&r, SR, 3000.0) / 0.3).abs() < 0.001);
}

#[test]
fn filter_edges_at_markers_and_transition() {
    // Tones exactly on the markers pass flat; one transition width outside they are gone.
    let w = SR / 1024.0;
    let x = sa_gen::multitone(
        SR,
        64_000,
        &[
            (1500.0, 0.2, 0.0),
            (2100.0, 0.2, 0.0),
            (1500.0 - w - 1.0, 0.2, 0.0),
            (2100.0 + w + 1.0, 0.2, 0.0),
        ],
    );
    let y = filter_band(
        &x,
        SR,
        (1500.0, 2100.0),
        true,
        &BandSpec::default(),
        &no_progress,
    )
    .unwrap();
    let n = y.len();
    let mid = slice(&y, n / 4, 3 * n / 4);
    let t = |f: f64| tone(&mid, SR, f - 0.5, f + 0.5).unwrap().amp;
    assert!(db(t(1500.0) / 0.2).abs() < 0.01, "{}", db(t(1500.0) / 0.2));
    assert!(db(t(2100.0) / 0.2).abs() < 0.01);
    assert!(db(t(1500.0 - w - 1.0) / 0.2) < -80.0);
    assert!(db(t(2100.0 + w + 1.0) / 0.2) < -80.0);
}

#[test]
fn filter_on_noise_via_stft() {
    // White noise → filter [1500, 2100] → average STFT power: passband unchanged, stopband
    // ≥ 80 dB below.
    let x = sa_gen::white_noise(80_000, 0.2, false, 3);
    let y = filter_band(
        &x,
        SR,
        (1500.0, 2100.0),
        true,
        &BandSpec::default(),
        &no_progress,
    )
    .unwrap();
    let p = StftParams {
        fft_size: 1024,
        hop: 512,
        window: WindowKind::BlackmanHarris,
        hres: false,
    };
    let stft = Stft::new(p, sa_core::SignalKind::Real).unwrap();
    let avg = |s: &Samples| {
        // 1024 + 76·512 samples: whole columns only (a zero-padded last column would leak).
        let sp = stft.compute_all(&slice(s, 20_000, 20_000 + 1024 + 76 * 512), 1);
        let mut acc = vec![0.0f64; sp.bins];
        for c in 0..sp.cols {
            for (a, v) in acc.iter_mut().zip(sp.column(c)) {
                *a += 10f64.powf(f64::from(*v) / 10.0);
            }
        }
        acc.iter()
            .map(|a| 10.0 * (a / sp.cols as f64).log10())
            .collect::<Vec<_>>()
    };
    let (ax, ay) = (avg(&x), avg(&y));
    let bin = |f: f64| (f / SR * 1024.0).round() as usize;
    let mean = |v: &[f64], a: usize, b: usize| v[a..b].iter().sum::<f64>() / (b - a) as f64;
    let pass = mean(&ay, bin(1550.0), bin(2050.0)) - mean(&ax, bin(1550.0), bin(2050.0));
    assert!(pass.abs() < 0.1, "passband {pass}");
    for (a, b) in [(100.0, 1400.0), (2200.0, 3900.0)] {
        let stop = mean(&ay, bin(a), bin(b)) - mean(&ax, bin(a), bin(b));
        assert!(stop < -80.0, "stopband {a}-{b}: {stop}");
    }
}

#[test]
fn complex_filter_is_one_sided() {
    let x = sa_gen::complex_tone(SR, 48_000, 700.0, 0.5);
    let x2 = sa_gen::complex_tone(SR, 48_000, -700.0, 0.5);
    let sum: Samples = x
        .as_complex()
        .unwrap()
        .iter()
        .zip(x2.as_complex().unwrap())
        .map(|(a, b)| a + b)
        .collect::<Vec<_>>()
        .into();
    let y = filter_band(
        &sum,
        SR,
        (500.0, 900.0),
        true,
        &BandSpec::default(),
        &no_progress,
    )
    .unwrap();
    assert!(db(amp_at(&y, SR, 700.0) / 0.5).abs() < 0.001);
    assert!(db(amp_at(&y, SR, -700.0) / 0.5) < -85.0);
}

#[test]
fn shift_moves_tone_by_exactly_delta_f() {
    let df = 123.456_789;
    // Complex: exact multiplication.
    let x = sa_gen::complex_tone(SR, 64_000, 1000.25, 0.5);
    let y = shift(&x, SR, df, &BandSpec::default(), &no_progress).unwrap();
    let f0 = freq_near(&x, SR, 1000.25, 2.0);
    let f1 = freq_near(&y, SR, 1000.25 + df, 2.0);
    assert!((f1 - f0 - df).abs() < 1e-6, "{}", f1 - f0 - df);
    assert!(db(amp_at(&y, SR, 1000.25 + df) / 0.5).abs() < 0.001);
    // Real: via the analytic signal.
    let x = sa_gen::tone(SR, 64_000, 1000.25, 0.5, 0.3);
    let y = shift(&x, SR, -df, &BandSpec::default(), &no_progress).unwrap();
    let f0 = freq_near(&x, SR, 1000.25, 2.0);
    let f1 = freq_near(&y, SR, 1000.25 - df, 2.0);
    assert!((f1 - f0 + df).abs() < 1e-6, "{}", f1 - f0 + df);
    assert!(db(amp_at(&y, SR, 1000.25 - df) / 0.5).abs() < 0.001);
    // No image at the mirrored frequency.
    assert!(db(amp_at(&y, SR, 1000.25 + df) / 0.5) < -85.0);
}

#[test]
fn real_shift_drops_components_that_would_fold() {
    // 300 Hz shifted by −500 Hz would fold to 200 Hz in a real signal: removed instead.
    let x = sa_gen::multitone(SR, 48_000, &[(300.0, 0.3, 0.0), (2000.0, 0.3, 0.0)]);
    let y = shift(&x, SR, -500.0, &BandSpec::default(), &no_progress).unwrap();
    assert!(db(amp_at(&y, SR, 1500.0) / 0.3).abs() < 0.001);
    assert!(db(amp_at(&y, SR, 200.0) / 0.3) < -80.0);
}

#[test]
fn shift_round_trip_is_identity() {
    let x = sa_gen::add_awgn(
        &sa_gen::psk(&sa_gen::PskParams {
            modulation: sa_gen::Psk::Qpsk,
            sample_rate: SR,
            carrier: 0.0,
            baud: 600.0,
            len: 40_000,
            amp: 0.4,
            complex: true,
            seed: 4,
        }),
        20.0,
        5,
    );
    let s = BandSpec::default();
    let y = shift(&x, SR, 777.7, &s, &no_progress).unwrap();
    let z = shift(&y, SR, -777.7, &s, &no_progress).unwrap();
    let (a, b) = (x.as_complex().unwrap(), z.as_complex().unwrap());
    let err = a
        .iter()
        .zip(b)
        .map(|(p, q)| (p - q).norm())
        .fold(0.0f32, f32::max);
    assert!(err < 1e-5, "{err}");

    // Real: band-limited content away from 0 and sr/2 survives a round trip.
    let x = sa_gen::multitone(SR, 40_000, &[(1500.0, 0.3, 0.0), (2200.0, 0.2, 1.0)]);
    let y = shift(&x, SR, 333.3, &s, &no_progress).unwrap();
    let z = shift(&y, SR, -333.3, &s, &no_progress).unwrap();
    let (a, b) = (x.as_real().unwrap(), z.as_real().unwrap());
    let err = a[10_000..30_000]
        .iter()
        .zip(&b[10_000..30_000])
        .map(|(p, q)| (p - q).abs())
        .fold(0.0f32, f32::max);
    assert!(db(f64::from(err) / 0.5) < -80.0, "{err}");
}

#[test]
fn translate_down_direct_and_inverted() {
    let x = sa_gen::multitone(SR, 64_000, &[(1700.0, 0.3, 0.0), (3000.0, 0.3, 0.0)]);
    let s = BandSpec::default();
    let y = translate_down(&x, SR, (1500.0, 2100.0), 30.0, false, &s, &no_progress).unwrap();
    let f = freq_near(&y, SR, 230.0, 3.0);
    assert!((f - 230.0).abs() < 1e-6, "{f}");
    assert!(db(amp_at(&y, SR, 230.0) / 0.3).abs() < 0.001);
    assert!(db(amp_at(&y, SR, 1530.0) / 0.3) < -80.0); // 3000 Hz tone is out of band
    let y = translate_down(&x, SR, (1500.0, 2100.0), 30.0, true, &s, &no_progress).unwrap();
    let f = freq_near(&y, SR, 430.0, 3.0);
    assert!((f - 430.0).abs() < 1e-6, "{f}");
    assert!(db(amp_at(&y, SR, 430.0) / 0.3).abs() < 0.001);

    // Complex input stays complex; the band lands at [guard, guard + B].
    let x = sa_gen::complex_tone(SR, 48_000, -1200.0, 0.4);
    let y = translate_down(&x, SR, (-1500.0, -900.0), 20.0, false, &s, &no_progress).unwrap();
    assert!(y.as_complex().is_some());
    assert!((freq_near(&y, SR, 320.0, 3.0) - 320.0).abs() < 1e-6);
    let y = translate_down(&x, SR, (-1500.0, -900.0), 20.0, true, &s, &no_progress).unwrap();
    assert!((freq_near(&y, SR, 320.0, 3.0) - 320.0).abs() < 1e-6);
}

#[test]
fn inversion_in_band_and_whole() {
    let s = BandSpec::default();
    let x = sa_gen::multitone(SR, 64_000, &[(1650.0, 0.3, 0.0), (3000.0, 0.2, 0.5)]);
    let y = invert(&x, SR, Some((1500.0, 2100.0)), &s, &no_progress).unwrap();
    // f → lo + hi − f = 1950 Hz; the 3000 Hz tone outside the band is untouched.
    assert!((freq_near(&y, SR, 1950.0, 3.0) - 1950.0).abs() < 1e-6);
    assert!(db(amp_at(&y, SR, 1950.0) / 0.3).abs() < 0.001);
    assert!(db(amp_at(&y, SR, 1650.0) / 0.3) < -80.0);
    assert!(db(amp_at(&y, SR, 3000.0) / 0.2).abs() < 0.001);
    // Whole spectrum, real: f → sr/2 − f.
    let y = invert(&x, SR, None, &s, &no_progress).unwrap();
    assert!((freq_near(&y, SR, 2350.0, 3.0) - 2350.0).abs() < 1e-6);
    assert!((freq_near(&y, SR, 1000.0, 3.0) - 1000.0).abs() < 1e-6);
    // Complex in band: −1200 in [−1500, −900] → −1200 mirrored about −1200 stays; use −1000.
    let x = sa_gen::complex_tone(SR, 48_000, -1000.0, 0.4);
    let y = invert(&x, SR, Some((-1500.0, -900.0)), &s, &no_progress).unwrap();
    assert!((freq_near(&y, SR, -1400.0, 3.0) + 1400.0).abs() < 1e-6);
    let y = invert(&x, SR, None, &s, &no_progress).unwrap();
    assert!((freq_near(&y, SR, 1000.0, 3.0) - 1000.0).abs() < 1e-6);
}

#[test]
fn remove_rectangle_only_inside_time_range() {
    let x = sa_gen::multitone(SR, 64_000, &[(1800.0, 0.3, 0.0), (3000.0, 0.3, 0.0)]);
    let (a, b, fade) = (24_000usize, 40_000usize, 400usize);
    let y = remove_rect(
        &x,
        SR,
        (a, b),
        (1500.0, 2100.0),
        fade,
        &BandSpec::default(),
        &no_progress,
    )
    .unwrap();
    let (xv, yv) = (x.as_real().unwrap(), y.as_real().unwrap());
    // Bit-exact outside the range + fades.
    assert_eq!(&xv[..a - fade], &yv[..a - fade]);
    assert_eq!(&xv[b + fade..], &yv[b + fade..]);
    // Inside: 1800 Hz gone, 3000 Hz kept.
    let inside = slice(&y, a + 2000, b - 2000);
    let t = |f: f64| tone(&inside, SR, f - 5.0, f + 5.0).unwrap().amp;
    assert!(db(t(1800.0) / 0.3) < -80.0);
    assert!(db(t(3000.0) / 0.3).abs() < 0.001);
}

#[test]
fn resample_to_fractional_rate_preserves_tone() {
    let sr_out = 8061.58;
    let f = 1234.567;
    let x = sa_gen::tone(SR, 80_000, f, 0.5, 0.2);
    let y = resample(&x, SR, sr_out, &ResampleParams::default(), &no_progress).unwrap();
    assert_eq!(y.len(), (80_000.0 * sr_out / SR).ceil() as usize);
    let g = freq_near(&y, sr_out, f, 2.0);
    assert!(((g - f) / f).abs() < 1e-9, "relative error {}", (g - f) / f);
    assert!(db(amp_at(&y, sr_out, f) / 0.5).abs() < 0.001);
    // Complex too.
    let x = sa_gen::complex_tone(SR, 60_000, -2345.6, 0.5);
    let y = resample(&x, SR, sr_out, &ResampleParams::default(), &no_progress).unwrap();
    let g = freq_near(&y, sr_out, -2345.6, 2.0);
    assert!(((g + 2345.6) / 2345.6).abs() < 1e-9);
}

#[test]
fn resample_passband_ripple_and_alias_rejection() {
    // Down 8000 → 3000.5: passband to 0.9·1500.25 flat within 0.01 dB; tones above the new
    // Nyquist (aliases) ≥ 90 dB down.
    let sr_out = 3000.5;
    for f in [50.0, 400.0, 900.0, 1200.0, 1340.0] {
        let x = sa_gen::tone(SR, 48_000, f, 0.5, 0.0);
        let y = resample(&x, SR, sr_out, &ResampleParams::default(), &no_progress).unwrap();
        let a = db(amp_at(&y, sr_out, f) / 0.5);
        assert!(a.abs() < 0.01, "{f}: {a}");
    }
    for f in [1600.0, 2000.0, 3500.0] {
        let x = sa_gen::tone(SR, 48_000, f, 0.5, 0.0);
        let y = resample(&x, SR, sr_out, &ResampleParams::default(), &no_progress).unwrap();
        let alias = (f % sr_out).min(sr_out - f % sr_out);
        let n = y.len();
        let mid = slice(&y, n / 4, 3 * n / 4);
        let t = tone(&mid, sr_out, 0.0, sr_out / 2.0).unwrap();
        assert!(
            db(t.amp / 0.5) < -90.0,
            "{f} (alias at {alias}): {}",
            db(t.amp / 0.5)
        );
    }
    // Up 8000 → 22050: no images above 4000 Hz.
    let x = sa_gen::tone(SR, 40_000, 3000.0, 0.5, 0.0);
    let y = resample(&x, SR, 22_050.0, &ResampleParams::default(), &no_progress).unwrap();
    assert!(db(amp_at(&y, 22_050.0, 3000.0) / 0.5).abs() < 0.01);
    let n = y.len();
    let mid = slice(&y, n / 4, 3 * n / 4);
    let t = tone(&mid, 22_050.0, 4100.0, 11_000.0).unwrap();
    assert!(
        db(t.amp / 0.5) < -90.0,
        "image {} at {}",
        db(t.amp / 0.5),
        t.freq
    );
}

#[test]
fn iq_to_real_maps_f_to_f_plus_half_sr() {
    let sr = 10_000.0;
    let mut v = vec![Complex32::new(0.0, 0.0); 40_000];
    for (f, a) in [(-3000.0, 0.3), (1234.5, 0.2)] {
        let t = sa_gen::complex_tone(sr, v.len(), f, a);
        for (o, s) in v.iter_mut().zip(t.as_complex().unwrap()) {
            *o += s;
        }
    }
    let (y, sr2) = iq_to_real(&v, sr, IQ_TO_REAL_CUTOFF, &no_progress).unwrap();
    assert_eq!(sr2, 20_000.0);
    assert_eq!(y.len(), 2 * v.len());
    let y: Samples = y.into();
    for (f, a) in [(-3000.0, 0.3), (1234.5, 0.2)] {
        let g = freq_near(&y, sr2, f + sr / 2.0, 3.0);
        assert!((g - (f + sr / 2.0)).abs() < 1e-6, "{f}: {g}");
        assert!(db(amp_at(&y, sr2, f + sr / 2.0) / a).abs() < 0.01);
    }
    // No mirrored components (the real signal's spectrum is the complex one shifted).
    assert!(db(amp_at(&y, sr2, sr / 2.0 - 1234.5) / 0.2) < -85.0);
}

#[test]
fn inversion_of_a_narrow_band() {
    // 40 Hz band: the edge shrinks to 10 Hz and the FIR is designed for it.
    let x = sa_gen::multitone(SR, 160_000, &[(1015.0, 0.3, 0.0), (1100.0, 0.2, 0.0)]);
    let y = invert(
        &x,
        SR,
        Some((1000.0, 1040.0)),
        &BandSpec::default(),
        &no_progress,
    )
    .unwrap();
    assert!((freq_near(&y, SR, 1025.0, 3.0) - 1025.0).abs() < 1e-6);
    assert!(db(amp_at(&y, SR, 1025.0) / 0.3).abs() < 0.01);
    assert!(db(amp_at(&y, SR, 1100.0) / 0.2).abs() < 0.01);
    let n = y.len();
    let mid = slice(&y, n / 4, 3 * n / 4);
    let t = tone(&mid, SR, 1014.0, 1016.0).unwrap();
    assert!(db(t.amp / 0.3) < -60.0, "{}", db(t.amp / 0.3));
    assert!(sa_dsp::spectral::min_invert_band(SR, &BandSpec::default()) > 4.0);
}

/// Cascaded decimation golden test: `sr_in → sr_out` over `dur` seconds of a real signal with
/// a passband tone (frequency accuracy), a tone at the passband edge (ripple) and alias tones
/// aimed at every fold of every stage (each would land on its own frequency in the output).
fn decimation_golden(sr_in: f64, sr_out: f64, dur: f64) {
    use rayon::prelude::*;
    let p = ResampleParams::default();
    let r = sa_dsp::resample::Resampler::new(sr_in, sr_out, &p);
    let stages = r.stages();
    assert!(stages.len() >= 2, "{stages:?}");
    // High in the passband: far from its own mirror image at −f (the real-signal image
    // would otherwise bias the frequency estimate on the short output).
    let f_tone = sr_out * 0.345_678_9;
    let f_edge = 0.9 * sr_out / 2.0;
    // Alias tones: r_i − t_i for every stage output rate r_i (cumulative), plus one above the
    // final Nyquist and one far up. Each folds to its own target t_i in the output.
    let mut aliases = Vec::new();
    let mut rate = sr_in;
    let mut t = 0.03 * sr_out;
    for &d in &stages {
        rate /= d as f64;
        aliases.push((rate - t, t));
        t += 0.05 * sr_out;
    }
    aliases.push((sr_out * 0.6, sr_out * 0.4)); // just above Nyquist → 0.4·sr_out
    aliases.push((sr_out * 1777.0 + 0.27 * sr_out, 0.27 * sr_out));
    assert!(
        t < 0.27 * sr_out,
        "too many stages for distinct alias targets"
    );
    let win = 0.01 * sr_out;
    let n = (sr_in * dur) as usize;
    let run = |tones: &[(f64, f64)]| {
        let x: Vec<f32> = (0..n)
            .into_par_iter()
            .map(|i| {
                tones
                    .iter()
                    .map(|&(f, a)| {
                        a * (std::f64::consts::TAU * (i as f64 * f / sr_in).fract()).sin()
                    })
                    .sum::<f64>() as f32
            })
            .collect();
        let x: Samples = x.into();
        let t0 = std::time::Instant::now();
        let y = resample(&x, sr_in, sr_out, &p, &no_progress).unwrap();
        let el = t0.elapsed().as_secs_f64();
        let m = y.len();
        (slice(&y, m / 4, 3 * m / 4), el)
    };
    // Frequency accuracy on a pure tone (other strong lines would bias the estimate through
    // window leakage on the short output).
    let (mid, el) = run(&[(f_tone, 0.3)]);
    let est = tone(&mid, sr_out, f_tone - win, f_tone + win).unwrap();
    let rel = ((est.freq - f_tone) / f_tone).abs();
    // Ripple and aliases on the mixture.
    let mut tones = vec![(f_tone, 0.3), (f_edge, 0.3)];
    tones.extend(aliases.iter().map(|&(f, _)| (f, 0.3)));
    let (mid, _) = run(&tones);
    let pass = db(tone(&mid, sr_out, f_tone - win, f_tone + win).unwrap().amp / 0.3);
    let edge = db(tone(&mid, sr_out, f_edge - win, f_edge + win).unwrap().amp / 0.3);
    println!(
        "{sr_in} → {sr_out}: stages {stages:?}, {el:.2} s; tone rel err {rel:.1e}, \
         passband {pass:.5} dB, edge {edge:.5} dB"
    );
    assert!(rel < 1e-9, "tone rel err {rel}");
    assert!(pass.abs() < 0.01, "passband {pass}");
    assert!(edge.abs() < 0.01, "passband edge {edge}");
    for (f, target) in aliases {
        let a = db(tone(&mid, sr_out, target - win, target + win).unwrap().amp / 0.3);
        println!("  alias of {f:.3} Hz at {target:.3} Hz: {a:.1} dB");
        assert!(a <= -90.0, "alias of {f} Hz at {target} Hz: {a} dB");
    }
}

#[test]
fn decimation_1msps_to_50hz() {
    decimation_golden(1e6, 50.0, 60.0);
}

#[test]
fn decimation_2_4msps_to_24hz() {
    decimation_golden(2.4e6, 24.0, 60.0);
}
