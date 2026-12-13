//! Shared helpers of the K (auto-classifier) tests: signals made as `sa gen` makes them, plus
//! the classes sa-gen has no generator for (analog voice-like / AM, LFM chirps, pulse trains,
//! band-limited noise), built here from first principles with known parameters.

#![allow(dead_code)]

use std::f64::consts::TAU;

use sa_analysis::classify::{self, ClassifyParams, ClassifyResult, SignalClass};
use sa_core::{Samples, Selection, Signal};
use sa_gen::Rng;

/// `sa gen ARGS…` as a signal.
pub fn make(args: &[&str]) -> Signal {
    let spec = sa_gen::GenSpec::parse_args(args).unwrap_or_else(|e| panic!("{args:?}: {e}"));
    let g = sa_gen::generate(&spec, &sa_gen::no_progress).unwrap();
    Signal::new(g.samples, g.sample_rate, "gen")
}

/// Real signal from samples.
pub fn real(v: Vec<f32>, sr: f64) -> Signal {
    Signal::new(Samples::Real(v.into()), sr, "test")
}

/// Add white noise at a full-band SNR (dB), as `sa gen --snr`.
pub fn noisy(s: &Signal, snr_db: f64, seed: u64) -> Signal {
    Signal::new(
        sa_gen::add_awgn(&s.samples, snr_db, seed),
        s.info.sample_rate,
        "test",
    )
}

/// Band-limited Gaussian-like noise: 600 random-phase sines evenly spread over `lo..hi`.
pub fn band_noise(sr: f64, secs: f64, lo: f64, hi: f64, amp: f64, seed: u64) -> Vec<f32> {
    let n = (sr * secs) as usize;
    let mut rng = Rng::new(seed);
    let k = 600;
    let comps: Vec<(f64, f64)> = (0..k)
        .map(|i| {
            let f = lo + (hi - lo) * (i as f64 + rng.uniform()) / k as f64;
            (f, TAU * rng.uniform())
        })
        .collect();
    let a = amp * (2.0 / k as f64).sqrt();
    let mut out = vec![0.0f32; n];
    for (f, ph) in comps {
        let w = TAU * f / sr;
        let (mut c, mut s) = (ph.cos(), ph.sin());
        let (dc, ds) = (w.cos(), w.sin());
        for v in out.iter_mut() {
            *v += (a * c) as f32;
            let nc = c * dc - s * ds;
            s = s * dc + c * ds;
            c = nc;
        }
    }
    out
}

/// Voice-like SSB audio: a glottal pulse train (pitch 110–180 Hz, drifting) through two
/// moving formants, in syllables of 120–300 ms with pauses, band 300–3000 Hz.
pub fn voice_like(sr: f64, secs: f64, seed: u64) -> Vec<f32> {
    let n = (sr * secs) as usize;
    let mut rng = Rng::new(seed);
    let mut out = vec![0.0f32; n];
    let mut t = 0usize;
    while t < n {
        let syl = ((0.12 + 0.18 * rng.uniform()) * sr) as usize;
        let pause = ((0.03 + 0.25 * rng.uniform()) * sr) as usize;
        let pitch0 = 110.0 + 70.0 * rng.uniform();
        let f1 = 400.0 + 500.0 * rng.uniform();
        let f2 = 1100.0 + 1400.0 * rng.uniform();
        let amp = 0.2 + 0.4 * rng.uniform();
        let mut ph = 0.0f64;
        for i in 0..syl.min(n - t) {
            let u = i as f64 / syl as f64;
            let env = (std::f64::consts::PI * u).sin().powf(0.7);
            let pitch = pitch0 * (1.0 + 0.15 * (TAU * 1.5 * u).sin());
            ph += TAU * pitch / sr;
            // Harmonics of the pitch shaped by the two formants (bandwidth ~150 Hz).
            let mut v = 0.0;
            let mut h = 1.0;
            while h * pitch < 3000.0 {
                let fh = h * pitch;
                if fh > 300.0 {
                    let g1 = 1.0 / (1.0 + ((fh - f1) / 150.0).powi(2));
                    let g2 = 0.5 / (1.0 + ((fh - f2) / 200.0).powi(2));
                    v += (g1 + g2 + 0.02) * (h * ph).sin();
                }
                h += 1.0;
            }
            out[t + i] = (amp * env * v * 0.3) as f32;
        }
        t += syl + pause;
    }
    out
}

/// Double-sideband AM of voice-like audio low-passed to ≈ 1 kHz on `fc`: the audio is scaled
/// to an RMS modulation index of 0.3 (peaks clipped at 0.95).
pub fn am(sr: f64, secs: f64, fc: f64, seed: u64) -> Vec<f32> {
    let n = (sr * secs) as usize;
    let voice = voice_like(sr, secs, seed);
    // Two one-pole low-passes at 1 kHz.
    let a = (-TAU * 1000.0 / sr).exp();
    let (mut y1, mut y2) = (0.0f64, 0.0f64);
    let m: Vec<f64> = voice
        .iter()
        .map(|&x| {
            y1 = a * y1 + (1.0 - a) * f64::from(x);
            y2 = a * y2 + (1.0 - a) * y1;
            y2
        })
        .collect();
    let rms = (m.iter().map(|x| x * x).sum::<f64>() / n.max(1) as f64)
        .sqrt()
        .max(1e-12);
    (0..n)
        .map(|i| {
            let t = i as f64 / sr;
            let d = (0.3 * m[i] / rms).clamp(-0.95, 0.95);
            (0.4 * (1.0 + d) * (TAU * fc * t).cos()) as f32
        })
        .collect()
}

/// Sawtooth LFM: sweeps `f0 → f1` every `period` s, amplitude `amp`.
pub fn lfm(sr: f64, secs: f64, f0: f64, f1: f64, period: f64, amp: f64) -> Vec<f32> {
    let n = (sr * secs) as usize;
    let k = (f1 - f0) / period;
    (0..n)
        .map(|i| {
            let t = (i as f64 / sr) % period;
            (amp * (TAU * (f0 * t + 0.5 * k * t * t)).cos()) as f32
        })
        .collect()
}

/// Pulse train on `fc`: pulses of `width` s every `1/prf` s.
pub fn pulses(sr: f64, secs: f64, fc: f64, prf: f64, width: f64, amp: f64) -> Vec<f32> {
    let n = (sr * secs) as usize;
    (0..n)
        .map(|i| {
            let t = i as f64 / sr;
            if (t % (1.0 / prf)) < width {
                (amp * (TAU * fc * t).cos()) as f32
            } else {
                0.0
            }
        })
        .collect()
}

/// Classify with the automatic selection.
pub fn auto(s: &Signal) -> ClassifyResult {
    classify::classify(
        s,
        &Selection::default(),
        &ClassifyParams::default(),
        &sa_dsp::no_progress,
    )
    .unwrap()
}

/// Classify the band `lo..hi`.
pub fn in_band(s: &Signal, lo: f64, hi: f64) -> ClassifyResult {
    classify::classify(
        s,
        &Selection::default().with_freq(lo, hi),
        &ClassifyParams::default(),
        &sa_dsp::no_progress,
    )
    .unwrap()
}

/// One-line summary for assertion messages.
pub fn summary(r: &ClassifyResult) -> String {
    let ranked: Vec<String> = r
        .ranked
        .iter()
        .take(4)
        .map(|x| format!("{} {:.2}", x.label, x.confidence))
        .collect();
    format!(
        "{} ({:.2}) [{}] params {:?}; kc {:.2} snr {:.1} lines {} flat {:.2} duty {:.2} chirp {:.2} lvl {:.1}; xn {:?}; aof {:?}; adp {:?}; ct {:?}; pseudo {:?}",
        r.label,
        r.confidence,
        ranked.join(", "),
        r.params,
        r.features.kurtosis_corrected,
        r.features.snr_db,
        r.features.lines.len(),
        r.features.flatness,
        r.features.duty,
        r.features.chirp_share,
        r.features.level_std_db,
        r.tools.harmonics.as_ref().map(|x| &x.verdict),
        r.tools.aof.as_ref().map(|a| (&a.tones, a.good_fraction)),
        r.tools
            .adp
            .as_ref()
            .map(|a| (a.br, a.confidence, a.periodicity)),
        r.tools.find_ct.as_ref().map(|c| (c.am, &c.reliability)),
        r.tools
            .pseudo
            .as_ref()
            .map(|p| (p.tones, p.contrast_db, p.plausible)),
    )
}

/// Assert the class.
pub fn expect_class(r: &ClassifyResult, c: SignalClass, what: &str) {
    assert_eq!(r.class, c, "{what}: {}", summary(r));
}
