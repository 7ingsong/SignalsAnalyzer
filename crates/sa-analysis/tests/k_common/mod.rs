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

/// [`am`] with an RMS modulation index `m` (lightly modulated at 0.05–0.1).
pub fn am_index(sr: f64, secs: f64, fc: f64, m_rms: f64, seed: u64) -> Vec<f32> {
    am_envelope(sr, secs, seed, m_rms)
        .into_iter()
        .enumerate()
        .map(|(i, e)| (0.4 * e * (TAU * fc * i as f64 / sr).cos()) as f32)
        .collect()
}

/// `1 + d(t)`: the AM envelope of [`am`] with the RMS index `m_rms`.
fn am_envelope(sr: f64, secs: f64, seed: u64, m_rms: f64) -> Vec<f64> {
    let n = (sr * secs) as usize;
    let voice = voice_like(sr, secs, seed);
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
    m.iter()
        .map(|&x| 1.0 + (m_rms * x / rms).clamp(-0.95, 0.95))
        .collect()
}

/// A carrier at `fc` under QSB: its amplitude follows `1 − depth·(½ + ½·sin(2π·rate·t))`
/// (slow fading, `rate` 0.1–1 Hz).
pub fn qsb_carrier(sr: f64, secs: f64, fc: f64, rate: f64, depth: f64) -> Vec<f32> {
    let n = (sr * secs) as usize;
    (0..n)
        .map(|i| {
            let t = i as f64 / sr;
            let g = 1.0 - depth * (0.5 + 0.5 * (TAU * rate * t).sin());
            (0.4 * g * (TAU * fc * t).cos()) as f32
        })
        .collect()
}

/// An FM facsimile (WEFAX-like): 120 lines per minute, black `fc − 400` / white `fc + 400` Hz,
/// each line a phasing pulse (5 % black) then a mostly white image of black text runs, grey
/// runs and gradients; an image's lines resemble each other, so each line repeats the one
/// before with 15 % of its runs redrawn. Smoothed to about 1500 pixels per second; continuous
/// phase.
pub fn fax_fm(sr: f64, secs: f64, fc: f64, seed: u64) -> Vec<f32> {
    let n = (sr * secs) as usize;
    let mut rng = Rng::new(seed);
    let line = (0.5 * sr) as usize;
    let sync = line / 20;
    // A run: (length in samples, kind 0…3, grey value).
    let new_run = |rng: &mut Rng| {
        let len = (((0.002 + 0.03 * rng.uniform()) * sr) as usize).max(1);
        let r = rng.uniform();
        let kind = if r < 0.25 {
            0
        } else if r < 0.45 {
            1
        } else if r < 0.6 {
            2
        } else {
            3
        };
        (len, kind, 0.3 + 0.4 * rng.uniform())
    };
    let mut runs = Vec::new();
    let mut used = sync;
    while used < line {
        let r = new_run(&mut rng);
        used += r.0;
        runs.push(r);
    }
    let mut level = vec![1.0f64; n];
    let mut t = 0usize;
    while t < n {
        let end = (t + line).min(n);
        for v in &mut level[t..(t + sync).min(end)] {
            *v = 0.0;
        }
        let mut i = t + sync;
        for run in runs.iter_mut() {
            if i >= end {
                break;
            }
            if rng.uniform() < 0.15 {
                let len = run.0;
                *run = new_run(&mut rng);
                run.0 = len;
            }
            let stop = (i + run.0).min(end);
            for (k, v) in level[i..stop].iter_mut().enumerate() {
                *v = match run.1 {
                    0 => 0.0,
                    1 => k as f64 / run.0 as f64,
                    2 => run.2,
                    _ => 1.0,
                };
            }
            i = stop;
        }
        t = end;
    }
    // Smooth to about 1500 pixels per second (a one-pole low-pass, both ways).
    let a = (-TAU * 750.0 / sr).exp();
    let mut y = level[0];
    for v in level.iter_mut() {
        y = a * y + (1.0 - a) * *v;
        *v = y;
    }
    let mut y = level[n - 1];
    for v in level.iter_mut().rev() {
        y = a * y + (1.0 - a) * *v;
        *v = y;
    }
    let mut ph = 0.0f64;
    level
        .iter()
        .map(|&l| {
            ph += TAU * (fc - 400.0 + 800.0 * l) / sr;
            (0.4 * ph.cos()) as f32
        })
        .collect()
}

/// An ITA-2 FSK idling on one repeated character `bits` (5 bits; LTRS = all ones): start bit,
/// the 5 bits, 1.5 stop bits at `baud`, mark `fc + shift/2`, space `fc − shift/2`, phase
/// continuous. The frequency track repeats every character (7.5 bits: 0.15 s at 50 Bd).
pub fn ita2_idle(sr: f64, secs: f64, fc: f64, shift: f64, baud: f64, bits: [u8; 5]) -> Vec<f32> {
    let mut half = vec![0u8, 0];
    for b in bits {
        half.extend([b, b]);
    }
    half.extend([1, 1, 1]);
    let n = (sr * secs) as usize;
    let mut ph = 0.0f64;
    (0..n)
        .map(|i| {
            let k = ((i as f64 / sr * baud * 2.0) as usize) % half.len();
            let f = fc + if half[k] == 1 { 0.5 } else { -0.5 } * shift;
            ph += TAU * f / sr;
            (0.4 * ph.cos()) as f32
        })
        .collect()
}

/// Narrow-band FM of voice-like audio ([`voice_like`]) on `fc`, peak deviation about `dev` Hz.
pub fn fm_voice(sr: f64, secs: f64, fc: f64, dev: f64, seed: u64) -> Vec<f32> {
    let v = voice_like(sr, secs, seed);
    let peak = v.iter().fold(0.0f32, |m, x| m.max(x.abs())).max(1e-9);
    let mut ph = 0.0f64;
    v.iter()
        .map(|&x| {
            ph += TAU * (fc + dev * f64::from(x / peak)) / sr;
            (0.4 * ph.cos()) as f32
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

/// A two-path Rayleigh fading channel (sum of sinusoids, 12 per path, Doppler spread `fd` Hz)
/// on the analytic signal of the real `s`: path 1 of unit mean power, path 2 `g2` × it
/// delayed `d` samples (`g2` 0: flat fading). The real part is returned.
pub fn two_path_fading(s: &Signal, fd: f64, d: usize, g2: f64, seed: u64) -> Signal {
    let sr = s.info.sample_rate;
    let z = sa_dsp::detect::analytic(&s.samples, sr, None, None, &sa_dsp::no_progress).unwrap();
    let mut rng = Rng::new(seed);
    let mut path = |amp: f64| {
        let comps: Vec<(f64, f64, f64)> = (0..12)
            .map(|_| {
                (
                    fd * (TAU * rng.uniform()).cos(),
                    TAU * rng.uniform(),
                    TAU * rng.uniform(),
                )
            })
            .collect();
        let k = amp / 12f64.sqrt();
        move |t: f64| {
            comps.iter().fold((0.0, 0.0), |(re, im), &(f, p1, p2)| {
                (
                    re + k * (TAU * f * t + p1).cos(),
                    im + k * (TAU * f * t + p2).cos(),
                )
            })
        }
    };
    let a1 = path(1.0);
    let a2 = path(g2);
    let y: Vec<f32> = (0..z.len())
        .map(|n| {
            let t = n as f64 / sr;
            let (r1, i1) = a1(t);
            let mut v = sa_core::Complex32::new(r1 as f32, i1 as f32) * z[n];
            if g2 > 0.0 && n >= d {
                let (r2, i2) = a2(t);
                v += sa_core::Complex32::new(r2 as f32, i2 as f32) * z[n - d];
            }
            v.re
        })
        .collect();
    real(y, sr)
}
