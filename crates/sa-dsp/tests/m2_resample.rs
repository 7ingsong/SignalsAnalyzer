//! M2 tester: T-19 Resample (fractional ratios) and T-14 I/Q → REAL.

use rayon::prelude::*;
use sa_core::{Complex32, Samples};
use sa_dsp::measure::tone;
use sa_dsp::no_progress;
use sa_dsp::resample::{IQ_TO_REAL_CUTOFF, ResampleParams, Resampler, iq_to_real, resample};
use sa_gen::{Constellation, Pulse, ShapedParams};

fn db(x: f64) -> f64 {
    20.0 * x.max(1e-30).log10()
}

fn seg(x: &Samples, a: usize, b: usize) -> Samples {
    match x {
        Samples::Real(v) => v[a..b].to_vec().into(),
        Samples::Complex(v) => v[a..b].to_vec().into(),
    }
}

fn mid(x: &Samples) -> Samples {
    let n = x.len();
    seg(x, n / 8, 7 * n / 8)
}

/// The resampling cases of the task: (sr_in, sr_out).
const CASES: [(f64, f64); 6] = [
    (8000.0, 8061.58),
    (48_000.0, 7014.32),
    (44_100.0, 48_000.0),
    (96_000.0, 11_025.0),
    (1e6, 48_000.0),
    (8000.0, 3000.5),
];

/// Input length giving ≈ `out` output samples.
fn len_for(sr_in: f64, sr_out: f64, out: usize) -> usize {
    (out as f64 * sr_in / sr_out).ceil() as usize
}

#[test]
fn t19_output_length() {
    for (a, b) in CASES {
        for len in [0usize, 1, 2, 7, 1000, 123_457] {
            let r = Resampler::new(a, b, &ResampleParams::default());
            let n = r.output_len(len);
            let exp = (len as f64 * b / a).round() as i64;
            assert!(
                (n as i64 - exp).abs() <= 1,
                "{a}→{b} len {len}: {n} vs {exp}"
            );
            let x: Samples = vec![0.1f32; len].into();
            let y = resample(&x, a, b, &ResampleParams::default(), &no_progress).unwrap();
            assert_eq!(y.len(), n);
        }
    }
}

#[test]
fn t19_tone_frequency_and_passband_ripple() {
    for (sr_in, sr_out) in CASES {
        let nyq = sr_in.min(sr_out) / 2.0;
        let n_out = 120_000;
        let n = len_for(sr_in, sr_out, n_out);
        // 10 tones across the passband (cutoff 0.9 · lower Nyquist), irrational-ish offsets.
        let freqs: Vec<f64> = (0..10)
            .map(|i| nyq * (0.03 + 0.087 * i as f64) + 0.123_456 * (i + 1) as f64)
            .collect();
        assert!(freqs.iter().all(|&f| f < 0.9 * nyq));
        let tones: Vec<(f64, f64, f64)> = freqs.iter().map(|&f| (f, 0.05, 0.3)).collect();
        let x = sa_gen::multitone(sr_in, n, &tones);
        let t = std::time::Instant::now();
        let y = resample(&x, sr_in, sr_out, &ResampleParams::default(), &no_progress).unwrap();
        let el = t.elapsed().as_secs_f64();
        let m = mid(&y);
        let span = 4.0 * sr_out / m.len() as f64 * 4.0;
        let (mut fe, mut rip) = (0.0f64, 0.0f64);
        for &f in &freqs {
            let e = tone(&m, sr_out, f - span, f + span).unwrap();
            fe = fe.max(((e.freq - f) / f).abs());
            rip = rip.max(db(e.amp / 0.05).abs());
        }
        println!(
            "{sr_in}→{sr_out}: max rel. freq error {fe:.2e}, max ripple {rip:.5} dB ({n} → {} \
             samples, {el:.2} s)",
            y.len()
        );
        assert!(fe < 1e-9, "{sr_in}→{sr_out}: freq error {fe}");
        assert!(rip < 0.01, "{sr_in}→{sr_out}: ripple {rip}");
    }
}

#[test]
fn t19_complex_tones_negative_and_positive() {
    for (sr_in, sr_out) in [
        (48_000.0f64, 7014.32f64),
        (8000.0, 8061.58),
        (44_100.0, 48_000.0),
    ] {
        let nyq = sr_in.min(sr_out) / 2.0;
        let n = len_for(sr_in, sr_out, 100_000);
        for f in [
            -0.85 * nyq,
            -0.3 * nyq + 0.1,
            0.0,
            0.5 * nyq - 0.7,
            0.88 * nyq,
        ] {
            let x = sa_gen::complex_tone(sr_in, n, f, 0.5);
            let y = resample(&x, sr_in, sr_out, &ResampleParams::default(), &no_progress).unwrap();
            let e = tone(&mid(&y), sr_out, f - 2.0, f + 2.0).unwrap();
            let rel = if f == 0.0 {
                e.freq.abs() * 1e-3
            } else {
                ((e.freq - f) / f).abs()
            };
            // DC: absolute error < 1e-6 Hz.
            assert!(rel < 1e-9, "{sr_in}→{sr_out} f {f}: {}", e.freq);
            assert!(db(e.amp / 0.5).abs() < 0.01, "{f}: {}", db(e.amp / 0.5));
        }
    }
}

#[test]
fn t19_alias_and_image_rejection() {
    for (sr_in, sr_out) in CASES {
        let n = len_for(sr_in, sr_out, 100_000);
        if sr_out < sr_in {
            // Tones between the new and the old Nyquist must not alias into the output.
            let nyq_out = sr_out / 2.0;
            let mut worst = f64::NEG_INFINITY;
            for k in [1.005, 1.1, 1.5, 3.0] {
                let f = (nyq_out * k).min(sr_in / 2.0 * 0.99);
                let x = sa_gen::tone(sr_in, n, f, 0.5, 0.0);
                let y =
                    resample(&x, sr_in, sr_out, &ResampleParams::default(), &no_progress).unwrap();
                let t = tone(&mid(&y), sr_out, 0.0, nyq_out).unwrap();
                worst = worst.max(db(t.amp / 0.5));
            }
            println!("{sr_in}→{sr_out}: worst alias {worst:.1} dB");
            assert!(worst < -90.0, "{sr_in}→{sr_out}: alias {worst} dB");
        } else {
            // Images above the old Nyquist.
            let nyq_in = sr_in / 2.0;
            let mut worst = f64::NEG_INFINITY;
            for k in [0.1, 0.5, 0.89] {
                let f = nyq_in * k;
                let x = sa_gen::tone(sr_in, n, f, 0.5, 0.0);
                let y =
                    resample(&x, sr_in, sr_out, &ResampleParams::default(), &no_progress).unwrap();
                if sr_out / 2.0 > nyq_in * 1.01 {
                    let t = tone(&mid(&y), sr_out, nyq_in * 1.01, sr_out / 2.0).unwrap();
                    worst = worst.max(db(t.amp / 0.5));
                }
                // The tone itself is unique: no other line in [0, nyq_in] above −90 dB.
                let m = mid(&y);
                let lo = tone(&m, sr_out, 0.0, (f - 20.0).max(0.0)).map(|t| t.amp);
                let hi = tone(&m, sr_out, f + 20.0, nyq_in * 0.99).map(|t| t.amp);
                for a in [lo, hi].into_iter().flatten() {
                    worst = worst.max(db(a / 0.5));
                }
            }
            println!("{sr_in}→{sr_out}: worst image/spur {worst:.1} dB");
            assert!(worst < -90.0, "{sr_in}→{sr_out}: image {worst} dB");
        }
    }
}

/// Peak position (fractional output samples) of the strongest |y| by a parabolic fit.
fn peak_pos(y: &[f32]) -> f64 {
    let (i, _) = y
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
        .unwrap();
    if i == 0 || i + 1 >= y.len() {
        return i as f64;
    }
    let (a, b, c) = (
        f64::from(y[i - 1].abs()),
        f64::from(y[i].abs()),
        f64::from(y[i + 1].abs()),
    );
    i as f64 + 0.5 * (a - c) / (a - 2.0 * b + c)
}

#[test]
fn t19_click_stays_at_its_time() {
    for (sr_in, sr_out) in CASES {
        let n = len_for(sr_in, sr_out, 60_000);
        let mut worst = 0.0f64;
        for frac in [0.1, 0.5, 0.97] {
            let n0 = (n as f64 * frac) as usize + 3;
            let mut v = vec![0.0f32; n];
            v[n0] = 1.0;
            let y = resample(
                &v.into(),
                sr_in,
                sr_out,
                &ResampleParams::default(),
                &no_progress,
            )
            .unwrap();
            let exp = n0 as f64 * sr_out / sr_in;
            let got = peak_pos(y.as_real().unwrap());
            worst = worst.max((got - exp).abs());
        }
        println!("{sr_in}→{sr_out}: click position error {worst:.4} output samples");
        assert!(worst < 1.0, "{sr_in}→{sr_out}: {worst}");
    }
}

/// Symbol rate from the spectral line of |z|² (cyclostationarity of a shaped signal).
fn baud_line(z: &Samples, sr: f64, br: f64) -> f64 {
    let v = z.as_complex().unwrap();
    let p: Vec<f32> = v.iter().map(|c| c.norm_sqr()).collect();
    let mean = p.iter().map(|&a| f64::from(a)).sum::<f64>() / p.len() as f64;
    let p: Samples = p
        .iter()
        .map(|&a| (f64::from(a) - mean) as f32)
        .collect::<Vec<_>>()
        .into();
    tone(&p, sr, br - 10.0, br + 10.0).unwrap().freq
}

#[test]
fn t19_psk_symbol_rate_preserved() {
    let br = 1234.5678;
    for (sr_in, sr_out) in [
        (48_000.0f64, 7014.32f64),
        (8000.0, 8061.58),
        (44_100.0, 48_000.0),
        (96_000.0, 11_025.0),
    ] {
        let n = len_for(sr_in, sr_out, 150_000).max(150_000);
        // (1 + α)·Br/2 = 926 Hz stays inside 0.9 · min Nyquist for every case.
        assert!(0.75 * br < 0.9 * sr_in.min(sr_out) / 2.0);
        let x = sa_gen::shaped(&ShapedParams {
            constellation: Constellation::Bpsk,
            pulse: Pulse::rrc(0.5),
            sample_rate: sr_in,
            carrier: 0.0,
            baud: br,
            len: n,
            amp: 0.5,
            complex: true,
            seed: 3,
        });
        let y = resample(&x, sr_in, sr_out, &ResampleParams::default(), &no_progress).unwrap();
        let b0 = baud_line(&mid(&x), sr_in, br);
        let b1 = baud_line(&mid(&y), sr_out, br);
        let rel = ((b1 - b0) / b0).abs();
        println!(
            "{sr_in}→{sr_out}: Br true {br:.6}, input {b0:.6}, output {b1:.6}, rel. change {rel:.2e}"
        );
        assert!(rel < 1e-7, "{sr_in}→{sr_out}: {rel}");
    }
}

#[test]
fn t19_round_trip_up_down_in_band() {
    // 8000 → 8061.58 → 8000 reproduces a band-limited signal (in the passband) closely.
    let x = sa_gen::multitone(
        8000.0,
        60_000,
        &[(500.0, 0.2, 0.0), (1777.0, 0.2, 1.0), (3000.0, 0.2, 2.0)],
    );
    let p = ResampleParams::default();
    let y = resample(&x, 8000.0, 8061.58, &p, &no_progress).unwrap();
    let z = resample(&y, 8061.58, 8000.0, &p, &no_progress).unwrap();
    let (a, b) = (x.as_real().unwrap(), z.as_real().unwrap());
    let len = a.len().min(b.len());
    let err = a[5000..len - 5000]
        .iter()
        .zip(&b[5000..len - 5000])
        .map(|(p, q)| f64::from((p - q).abs()))
        .fold(0.0, f64::max);
    println!(
        "8000→8061.58→8000 round trip: max err {:.1} dB re 0.6 peak",
        db(err / 0.6)
    );
    assert!(db(err / 0.6) < -80.0);
}

#[test]
fn t19_edge_cases() {
    let p = ResampleParams::default();
    // Identity ratio.
    let x = sa_gen::tone(8000.0, 5000, 1000.0, 0.5, 0.0);
    let y = resample(&x, 8000.0, 8000.0, &p, &no_progress).unwrap();
    assert_eq!(y.len(), x.len());
    // Very short signals do not panic.
    for len in [0usize, 1, 3] {
        let x: Samples = vec![Complex32::new(0.5, 0.0); len].into();
        let y = resample(&x, 1e6, 48_000.0, &p, &no_progress).unwrap();
        assert!(y.len() <= 1);
    }
    // Extreme ratio (×1/8000) and odd parameter values.
    let x = sa_gen::tone(8000.0, 80_000, 0.2, 0.5, 0.0);
    let y = resample(&x, 8000.0, 1.0, &p, &no_progress).unwrap();
    assert!((y.len() as i64 - 10).abs() <= 1);
    let odd = ResampleParams {
        cutoff: f64::NAN,
        atten_db: 1e9,
    };
    let y = resample(&x, 8000.0, 5000.0, &odd, &no_progress).unwrap();
    assert!(y.as_real().unwrap().iter().all(|v| v.is_finite()));
}

#[test]
fn t19_runtime_10min_1msps_to_48k() {
    if cfg!(debug_assertions) {
        println!("t19_runtime_10min_1msps_to_48k: run with --release for the timing");
        return;
    }
    let sr_in = 1e6;
    let n = 600_000_000usize;
    let f = 12_345.678;
    let x: Vec<f32> = (0..n)
        .into_par_iter()
        .map(|i| (0.5 * (std::f64::consts::TAU * (i as f64 * f / sr_in).fract()).sin()) as f32)
        .collect();
    let mut x = x;
    let click = n - 1_000_003;
    x[click] = 1.0;
    let x: Samples = x.into();
    let t = std::time::Instant::now();
    let y = resample(
        &x,
        sr_in,
        48_000.0,
        &ResampleParams::default(),
        &no_progress,
    )
    .unwrap();
    let el = t.elapsed().as_secs_f64();
    let v = y.as_real().unwrap();
    // Tone at the end of the 10 min still at the right frequency.
    let tail: Samples = v[v.len() - 200_000..v.len() - 100_000].to_vec().into();
    let e = tone(&tail, 48_000.0, f - 2.0, f + 2.0).unwrap();
    println!(
        "10 min @ 1 MS/s → 48 kHz (real): {el:.2} s, {} → {} samples; tone at end {:.6} Hz \
         (rel err {:.1e}), amp {:.6}",
        n,
        v.len(),
        e.freq,
        ((e.freq - f) / f).abs(),
        e.amp
    );
    assert!(((e.freq - f) / f).abs() < 1e-9);
    if el > 10.0 {
        println!("FLAG: resampling 10 min @ 1 MS/s → 48 kHz took {el:.1} s (> 10 s)");
    }
    assert!(el <= 10.0, "{el} s");
}

// ------------------------------------------------------------------------------ T-14

#[test]
fn t14_iq_to_real_mapping_amplitude_and_images() {
    let sr = 10_000.0;
    let n = 100_000;
    let freqs = [-4300.0, -2500.5, -100.0, 0.0, 1234.5, 3001.0, 4400.0];
    let mut v = vec![Complex32::new(0.0, 0.0); n];
    for (i, &f) in freqs.iter().enumerate() {
        let a = 0.05 + 0.01 * i as f64;
        let t = sa_gen::complex_tone(sr, n, f, a);
        for (o, s) in v.iter_mut().zip(t.as_complex().unwrap()) {
            *o += s;
        }
    }
    let (y, sr2) = iq_to_real(&v, sr, IQ_TO_REAL_CUTOFF, &no_progress).unwrap();
    assert_eq!(sr2, 2.0 * sr);
    assert_eq!(y.len(), 2 * n);
    let y: Samples = y.into();
    let m = mid(&y);
    let mut worst_amp = 0.0f64;
    let mut worst_freq = 0.0f64;
    let mut worst_img = f64::NEG_INFINITY;
    for (i, &f) in freqs.iter().enumerate() {
        let a = 0.05 + 0.01 * i as f64;
        let fo = f + sr / 2.0;
        let e = tone(&m, sr2, fo - 1.0, fo + 1.0).unwrap();
        worst_amp = worst_amp.max(db(e.amp / a).abs());
        worst_freq = worst_freq.max((e.freq - fo).abs());
        let img = sr / 2.0 - f;
        if freqs.iter().all(|&g| ((g + sr / 2.0) - img).abs() > 5.0) {
            let e = tone(&m, sr2, img - 1.0, img + 1.0).unwrap();
            worst_img = worst_img.max(db(e.amp / a));
        }
    }
    println!(
        "I/Q→Real: max amp dev {worst_amp:.5} dB, max freq err {worst_freq:.2e} Hz, worst image \
         {worst_img:.1} dB"
    );
    assert!(worst_amp < 0.01);
    assert!(worst_freq < 1e-6);
    assert!(worst_img < -80.0);
}

#[test]
fn t14_iq_to_real_short_inputs() {
    for len in [0usize, 1, 2, 5] {
        let v = vec![Complex32::new(0.3, -0.1); len];
        let (y, sr) = iq_to_real(&v, 1000.0, IQ_TO_REAL_CUTOFF, &no_progress).unwrap();
        assert_eq!(sr, 2000.0);
        assert_eq!(y.len(), 2 * len);
        assert!(y.iter().all(|s| s.is_finite()));
    }
}
