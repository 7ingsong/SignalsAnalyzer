//! Shared helpers of the E-6 tester suites (tone synthesis, tone measurement, the random
//! sweep of "Save as real").

#![allow(dead_code)]

use sa_analysis::real_save::{self, COMMON_RATES, RealSaveParams, RealScale};
use sa_core::Complex32;
use std::f64::consts::TAU;

/// Complex tone `a·e^{j2πft}`, `n` samples at `sr` (phase from the index in `f64`).
pub fn ctone(n: usize, f: f64, sr: f64, a: f64) -> Vec<Complex32> {
    (0..n)
        .map(|k| {
            let ph = TAU * (k as f64 * f / sr).rem_euclid(1.0);
            Complex32::new((a * ph.cos()) as f32, (a * ph.sin()) as f32)
        })
        .collect()
}

/// Windowed DFT of `y[a..b]` at `f` (window `w` over the span), normalized so that a real
/// `A·cos` at `f` gives `A` in magnitude.
fn dft(y: &[f32], sr: f64, f: f64, a: usize, b: usize, w: impl Fn(f64) -> f64) -> (f64, f64) {
    let n = (b - a) as f64;
    let (mut re, mut im, mut ws) = (0.0, 0.0, 0.0);
    for (k, &v) in y.iter().enumerate().take(b).skip(a) {
        let x = (k - a) as f64 / n;
        let wk = w(x);
        let ph = TAU * (k as f64 * f / sr).rem_euclid(1.0);
        re += wk * f64::from(v) * ph.cos();
        im -= wk * f64::from(v) * ph.sin();
        ws += wk;
    }
    (2.0 * re / ws, 2.0 * im / ws)
}

fn flattop(x: f64) -> f64 {
    let c = [
        0.215_578_95,
        0.416_631_58,
        0.277_263_158,
        0.083_578_947,
        0.006_947_368,
    ];
    c[0] - c[1] * (TAU * x).cos() + c[2] * (2.0 * TAU * x).cos() - c[3] * (3.0 * TAU * x).cos()
        + c[4] * (4.0 * TAU * x).cos()
}

fn blackman_harris(x: f64) -> f64 {
    0.35875 - 0.48829 * (TAU * x).cos() + 0.14128 * (2.0 * TAU * x).cos()
        - 0.01168 * (3.0 * TAU * x).cos()
}

/// Amplitude (flat-top window, < 0.01 dB scalloping) and frequency offset (Hz, from the phase
/// advance between the two halves; unambiguous within ±sr/(2·half)) of the real tone near
/// `f` in the middle three quarters of `y`.
pub fn measure(y: &[f32], sr: f64, f: f64) -> (f64, f64) {
    let n = y.len();
    let (a, b) = (n / 8, n - n / 8);
    let (re, im) = dft(y, sr, f, a, b, flattop);
    let amp = re.hypot(im);
    let h = (b - a) / 2;
    let (r1, i1) = dft(y, sr, f, a, a + h, blackman_harris);
    let (r2, i2) = dft(y, sr, f, a + h, a + 2 * h, blackman_harris);
    // X2·conj(X1)
    let (pr, pi) = (r2 * r1 + i2 * i1, i2 * r1 - r2 * i1);
    let df = pi.atan2(pr) / TAU * sr / h as f64;
    (amp, df)
}

/// Peak |y| over the middle three quarters.
pub fn mid_peak(y: &[f32]) -> f64 {
    let n = y.len();
    y[n / 8..n - n / 8]
        .iter()
        .fold(0.0f64, |m, v| m.max(f64::from(v.abs())))
}

/// SplitMix64.
pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[lo, hi)`.
    pub fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    pub fn pick<T: Copy>(&mut self, v: &[T]) -> T {
        v[(self.next_u64() % v.len() as u64) as usize]
    }
}

/// Outcome of one random case.
#[derive(Debug)]
pub enum Case {
    /// In band: frequency error (Hz) and amplitude error (dB).
    In { df: f64, db: f64 },
    /// Out of band: the output's peak relative to the tone (dB).
    Out { db: f64 },
    /// Near a band edge: not judged.
    Edge,
}

/// One random case of the sweep: a complex tone (amplitude 0.5) at `f` (|f| ≤ 0.47·sr_in,
/// aimed at the output band in about half the cases),
/// rates from [`COMMON_RATES`], a shift in [−sr_out/2, sr_out]; 1.5 s of input. Converted
/// with the level kept. Returns a description and the outcome.
pub fn random_case(rng: &mut Rng) -> (String, Case) {
    let sr_in = rng.pick(&COMMON_RATES);
    let sr_out = rng.pick(&COMMON_RATES);
    let shift = (rng.range(-0.5, 1.0) * sr_out).round();
    // Half the cases aim at the output band (when the input can hold such a tone).
    let mut f = (rng.range(-0.47, 0.47) * sr_in * 10.0).round() / 10.0;
    if rng.next_u64().is_multiple_of(2) {
        for _ in 0..20 {
            let g = rng.range(0.008, 0.492) * sr_out;
            let t = ((g - shift) * 10.0).round() / 10.0;
            if t.abs() <= 0.47 * sr_in {
                f = t;
                break;
            }
        }
    }
    let a = 0.5;
    let x = ctone((1.5 * sr_in) as usize, f, sr_in, a);
    let p = RealSaveParams {
        shift_hz: shift,
        sample_rate: sr_out,
        scale: RealScale::Keep,
    };
    let o = real_save::convert(&x, sr_in, &p, false, &sa_dsp::no_progress).expect("convert");
    let y = &o.samples;
    let g = f + shift;
    let what = format!("f {f} Hz, shift {shift} Hz, {sr_in} → {sr_out} Hz (lands at {g} Hz)");
    let case = if g >= 0.008 * sr_out && g <= 0.492 * sr_out {
        let (amp, df) = measure(y, sr_out, g);
        Case::In {
            df,
            db: 20.0 * (amp / a).log10(),
        }
    } else if g <= -0.02 * sr_out || g >= 0.52 * sr_out {
        Case::Out {
            db: 20.0 * (mid_peak(y) / a).log10(),
        }
    } else {
        Case::Edge
    };
    (what, case)
}

/// Run `n` random cases from `seed`; assert the E-6 targets (in band: within 0.5 Hz and
/// 0.1 dB; out of band: < −70 dB). Returns (in, out, edge) counts and the worst values.
pub fn sweep(seed: u64, n: usize) -> (usize, usize, usize, f64, f64, f64) {
    let mut rng = Rng(seed);
    let (mut ni, mut no, mut ne) = (0, 0, 0);
    let (mut wdf, mut wdb, mut wout) = (0.0f64, 0.0f64, f64::NEG_INFINITY);
    let mut fails = Vec::new();
    for _ in 0..n {
        let (what, c) = random_case(&mut rng);
        match c {
            Case::In { df, db } => {
                ni += 1;
                wdf = wdf.max(df.abs());
                wdb = wdb.max(db.abs());
                if df.abs() > 0.5 || db.abs() > 0.1 {
                    fails.push(format!("{what}: in band, Δf {df:.3} Hz, {db:.3} dB"));
                }
            }
            Case::Out { db } => {
                no += 1;
                wout = wout.max(db);
                if db > -70.0 {
                    fails.push(format!("{what}: out of band, peak {db:.1} dB"));
                }
            }
            Case::Edge => ne += 1,
        }
    }
    eprintln!(
        "E-6 sweep seed {seed}: {ni} in band (worst Δf {wdf:.4} Hz, {wdb:.4} dB), {no} out of \
         band (worst {wout:.1} dB), {ne} at an edge"
    );
    assert!(
        fails.is_empty(),
        "{} failures:\n{}",
        fails.len(),
        fails.join("\n")
    );
    (ni, no, ne, wdf, wdb, wout)
}
