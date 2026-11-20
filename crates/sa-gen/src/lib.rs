//! `sa-gen` — synthetic test signals with known parameters (the OCG equivalent).
//!
//! All generators are deterministic: random content (noise, symbols) comes from a seeded
//! [`Rng`] so tests are reproducible across platforms and crate versions.

mod rng;

use std::f64::consts::{PI, TAU};

use sa_core::{Complex32, Samples};

pub use rng::Rng;

/// Real sine `amp * sin(2π f t + phase)` with `n` samples at `sample_rate`.
///
/// The phase of sample `i` is computed directly as `2π·frac(i·f/sr)` in `f64` (not accumulated),
/// so there is no drift and the frequency error is far below 0.001 Hz for any practical length.
pub fn tone(sample_rate: f64, n: usize, freq: f64, amp: f64, phase: f64) -> Samples {
    multitone(sample_rate, n, &[(freq, amp, phase)])
}

/// Sum of real sines; each tone is `(freq_hz, amplitude, phase_rad)`.
pub fn multitone(sample_rate: f64, n: usize, tones: &[(f64, f64, f64)]) -> Samples {
    (0..n)
        .map(|i| {
            tones
                .iter()
                .map(|&(f, a, p)| a * (cycle_phase(i, f, sample_rate) + p).sin())
                .sum::<f64>() as f32
        })
        .collect::<Vec<f32>>()
        .into()
}

/// Phase `2π·frac(i·f/sr)` of sample `i` of a tone at `f` Hz, in `[0, 2π)` (`(-2π, 0]` for
/// negative `f`). Taking the fractional part first keeps full `f64` precision for long signals.
fn cycle_phase(i: usize, f: f64, sample_rate: f64) -> f64 {
    TAU * (i as f64 * f / sample_rate).fract()
}

/// Index of the symbol that sample `i` belongs to: `floor(i·baud/sr)`.
///
/// Computed from the sample index (not from a rounded time `i/sr`), so integer SR/Br ratios give
/// exact symbol boundaries (e.g. 9600/1200 → a new symbol every 8 samples).
pub fn symbol_index(i: usize, sample_rate: f64, baud: f64) -> u64 {
    (i as f64 * baud / sample_rate).floor() as u64
}

/// Complex exponential `amp * exp(j 2π f t)`; negative `freq` gives a tone below DC.
pub fn complex_tone(sample_rate: f64, n: usize, freq: f64, amp: f64) -> Samples {
    (0..n)
        .map(|i| {
            let ph = cycle_phase(i, freq, sample_rate);
            Complex32::new((amp * ph.cos()) as f32, (amp * ph.sin()) as f32)
        })
        .collect::<Vec<_>>()
        .into()
}

/// White Gaussian noise with the given RMS. Complex noise has `rms` total
/// (`rms / √2` per component).
pub fn white_noise(n: usize, rms: f64, complex: bool, seed: u64) -> Samples {
    let mut rng = Rng::new(seed);
    if complex {
        let s = rms / 2f64.sqrt();
        (0..n)
            .map(|_| Complex32::new((rng.gaussian() * s) as f32, (rng.gaussian() * s) as f32))
            .collect::<Vec<_>>()
            .into()
    } else {
        (0..n)
            .map(|_| (rng.gaussian() * rms) as f32)
            .collect::<Vec<f32>>()
            .into()
    }
}

/// Mean power (mean |x|²) of a signal, accumulated in `f64`.
pub fn power(samples: &Samples) -> f64 {
    let n = samples.len().max(1) as f64;
    match samples {
        Samples::Real(s) => s.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / n,
        Samples::Complex(s) => s.iter().map(|v| f64::from(v.norm_sqr())).sum::<f64>() / n,
    }
}

/// Add white Gaussian noise so that signal power / noise power = `snr_db`.
///
/// **SNR definition:** the ratio of the *measured* mean signal power ([`power`] of `samples`)
/// to the noise power over the full band — `[0, sr/2]` for real signals, `[-sr/2, sr/2]` for
/// complex ones. It is **not** Es/N0 or Eb/N0: for a signal occupying bandwidth B the in-band
/// SNR is higher by `10·log10(sr / (2B))` dB (real) or `10·log10(sr / B)` dB (complex).
///
/// The noise is real or complex to match `samples`. A zero-power (silent or empty) signal gets
/// zero noise and is returned unchanged.
pub fn add_awgn(samples: &Samples, snr_db: f64, seed: u64) -> Samples {
    let p = power(samples);
    let rms = (p / 10f64.powf(snr_db / 10.0)).sqrt();
    let noise = white_noise(
        samples.len(),
        rms,
        matches!(samples, Samples::Complex(_)),
        seed,
    );
    match (samples, &noise) {
        (Samples::Real(s), Samples::Real(n)) => s
            .iter()
            .zip(n.iter())
            .map(|(a, b)| a + b)
            .collect::<Vec<f32>>()
            .into(),
        (Samples::Complex(s), Samples::Complex(n)) => s
            .iter()
            .zip(n.iter())
            .map(|(a, b)| a + b)
            .collect::<Vec<Complex32>>()
            .into(),
        _ => unreachable!("noise kind matches signal kind"),
    }
}

/// PSK modulation order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Psk {
    /// Binary PSK: phases {0, π}.
    Bpsk,
    /// Quadrature PSK: phases {π/4, 3π/4, 5π/4, 7π/4}.
    Qpsk,
}

impl Psk {
    /// Number of constellation points.
    pub fn order(self) -> u32 {
        match self {
            Psk::Bpsk => 2,
            Psk::Qpsk => 4,
        }
    }

    fn phase(self, symbol: u32) -> f64 {
        match self {
            Psk::Bpsk => PI * f64::from(symbol),
            Psk::Qpsk => PI / 4.0 + PI / 2.0 * f64::from(symbol),
        }
    }
}

/// Parameters of a PSK test signal.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PskParams {
    /// Modulation.
    pub modulation: Psk,
    /// Sample rate in Hz.
    pub sample_rate: f64,
    /// Carrier frequency in Hz (for complex output: offset from DC, may be negative).
    pub carrier: f64,
    /// Symbol rate Br in Bd (need not divide the sample rate).
    pub baud: f64,
    /// Number of output samples.
    pub len: usize,
    /// Amplitude.
    pub amp: f64,
    /// `true` → complex I/Q output `exp(j(ωt+φ))`; `false` → real `cos(ωt+φ)`.
    pub complex: bool,
    /// Seed for the random symbol sequence.
    pub seed: u64,
}

/// PSK with rectangular pulses and random symbols: symbol `k` occupies
/// `t ∈ [k/baud, (k+1)/baud)`, with symbol timing computed in `f64` (exact fractional Br).
pub fn psk(p: &PskParams) -> Samples {
    let mut rng = Rng::new(p.seed);
    let order = p.modulation.order();
    let mut sym_index = u64::MAX;
    let mut phase = 0.0;
    let mut out_re = Vec::with_capacity(if p.complex { 0 } else { p.len });
    let mut out_c = Vec::with_capacity(if p.complex { p.len } else { 0 });
    for i in 0..p.len {
        let k = symbol_index(i, p.sample_rate, p.baud);
        // Draw one symbol per symbol period (also covers periods shorter than a sample).
        while sym_index == u64::MAX || sym_index < k {
            phase = p
                .modulation
                .phase((rng.next_u64() % u64::from(order)) as u32);
            sym_index = sym_index.wrapping_add(1);
        }
        let th = cycle_phase(i, p.carrier, p.sample_rate) + phase;
        if p.complex {
            out_c.push(Complex32::new(
                (p.amp * th.cos()) as f32,
                (p.amp * th.sin()) as f32,
            ));
        } else {
            out_re.push((p.amp * th.cos()) as f32);
        }
    }
    if p.complex {
        out_c.into()
    } else {
        out_re.into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Frequency (Hz) of the strongest bin of a direct DFT, searching `[f_lo, f_hi]` in
    /// `step` Hz increments. Real input uses positive frequencies; complex input any sign.
    fn dft_peak(s: &Samples, sr: f64, f_lo: f64, f_hi: f64, step: f64) -> f64 {
        let x: Vec<(f64, f64)> = match s {
            Samples::Real(v) => v.iter().map(|&a| (f64::from(a), 0.0)).collect(),
            Samples::Complex(v) => v
                .iter()
                .map(|c| (f64::from(c.re), f64::from(c.im)))
                .collect(),
        };
        let mut best = (f64::MIN, 0.0);
        let mut f = f_lo;
        while f <= f_hi {
            let w = -TAU * f / sr;
            let (mut re, mut im) = (0.0, 0.0);
            for (n, &(a, b)) in x.iter().enumerate() {
                let (s, c) = (w * n as f64).sin_cos();
                re += a * c - b * s;
                im += a * s + b * c;
            }
            let m = re * re + im * im;
            if m > best.0 {
                best = (m, f);
            }
            f += step;
        }
        best.1
    }

    fn map(s: &Samples, f: impl Fn(Complex32) -> Complex32) -> Samples {
        match s {
            Samples::Real(v) => v
                .iter()
                .map(|&a| f(Complex32::new(a, 0.0)).re)
                .collect::<Vec<f32>>()
                .into(),
            Samples::Complex(v) => v.iter().map(|&c| f(c)).collect::<Vec<_>>().into(),
        }
    }

    #[test]
    fn tone_frequency() {
        let s = tone(8000.0, 2000, 1234.0, 0.5, 0.0);
        assert_eq!(dft_peak(&s, 8000.0, 100.0, 3900.0, 2.0), 1234.0);
        assert!((power(&s) - 0.125).abs() < 1e-3);
    }

    #[test]
    fn multitone_strongest() {
        let s = multitone(8000.0, 2000, &[(500.0, 0.2, 0.0), (1500.0, 0.6, 1.0)]);
        assert_eq!(dft_peak(&s, 8000.0, 100.0, 3900.0, 4.0), 1500.0);
        assert_eq!(dft_peak(&s, 8000.0, 100.0, 1000.0, 4.0), 500.0);
    }

    #[test]
    fn complex_tone_negative() {
        let s = complex_tone(10000.0, 1000, -2500.0, 1.0);
        assert_eq!(dft_peak(&s, 10000.0, -4900.0, 4900.0, 10.0), -2500.0);
    }

    #[test]
    fn noise_is_reproducible_and_scaled() {
        let a = white_noise(20000, 0.3, false, 7);
        assert_eq!(a, white_noise(20000, 0.3, false, 7));
        assert_ne!(a, white_noise(20000, 0.3, false, 8));
        assert!((power(&a).sqrt() - 0.3).abs() < 0.01);
        let c = white_noise(20000, 0.3, true, 7);
        assert!((power(&c).sqrt() - 0.3).abs() < 0.01);
    }

    #[test]
    fn awgn_snr() {
        let clean = tone(8000.0, 40000, 1000.0, 1.0, 0.0);
        for snr in [0.0, 10.0, 20.0] {
            let noisy = add_awgn(&clean, snr, 1);
            let (Samples::Real(a), Samples::Real(b)) = (&clean, &noisy) else {
                panic!()
            };
            let noise: Samples = a
                .iter()
                .zip(b.iter())
                .map(|(x, y)| y - x)
                .collect::<Vec<f32>>()
                .into();
            let measured = 10.0 * (power(&clean) / power(&noise)).log10();
            assert!(
                (measured - snr).abs() < 0.2,
                "snr {snr}: measured {measured}"
            );
        }
    }

    #[test]
    fn bpsk_carrier_via_squaring() {
        // BPSK²: phase 2φ ∈ {0, 2π} → a clean line at 2·fc.
        let p = PskParams {
            modulation: Psk::Bpsk,
            sample_rate: 8000.0,
            carrier: 1800.0,
            baud: 300.0,
            len: 2000,
            amp: 1.0,
            complex: false,
            seed: 3,
        };
        let s = psk(&p);
        assert_eq!(s.len(), 2000);
        let sq = map(&s, |c| c * c);
        assert_eq!(dft_peak(&sq, 8000.0, 2000.0, 3990.0, 4.0), 3600.0);
        // Coherent demodulation per symbol: both phases must occur.
        let v = s.as_real().unwrap();
        let spb = 8000.0 / 300.0;
        let signs: std::collections::BTreeSet<bool> = (0..70)
            .map(|k| {
                let (a, b) = (
                    (k as f64 * spb).ceil() as usize,
                    ((k + 1) as f64 * spb) as usize,
                );
                (a..b)
                    .map(|i| f64::from(v[i]) * (TAU * 1800.0 * i as f64 / 8000.0).cos())
                    .sum::<f64>()
                    > 0.0
            })
            .collect();
        assert_eq!(signs.len(), 2);
    }

    #[test]
    fn qpsk_carrier_via_fourth_power() {
        let p = PskParams {
            modulation: Psk::Qpsk,
            sample_rate: 9600.0,
            carrier: 1000.0,
            baud: 1200.0,
            len: 1920,
            amp: 1.0,
            complex: true,
            seed: 11,
        };
        let s = psk(&p);
        let q4 = map(&s, |c| c * c * c * c);
        assert_eq!(dft_peak(&q4, 9600.0, -4795.0, 4795.0, 5.0), 4000.0);
        // Without the 4th power the spectrum has no line at fc·4 and symbols vary:
        let v = s.as_complex().unwrap();
        let distinct: std::collections::BTreeSet<i32> = (0..v.len())
            .step_by(8)
            .map(|i| {
                let t = i as f64 / 9600.0;
                let base = Complex32::from_polar(1.0, (-TAU * 1000.0 * t) as f32);
                ((v[i] * base).arg().to_degrees().round() as i32).rem_euclid(360)
            })
            .collect();
        assert_eq!(distinct, [45, 135, 225, 315].into_iter().collect());
    }

    #[test]
    fn symbol_rate_equal_to_sample_rate() {
        // Br == SR: every sample is its own symbol, so roughly half the samples flip phase.
        let p = PskParams {
            modulation: Psk::Bpsk,
            sample_rate: 1000.0,
            carrier: 0.0,
            baud: 1000.0,
            len: 1000,
            amp: 1.0,
            complex: false,
            seed: 5,
        };
        let s = psk(&p);
        let v = s.as_real().unwrap();
        let flips = v.windows(2).filter(|w| w[0] != w[1]).count();
        assert!(flips > 400 && flips < 600, "{flips}");
    }

    #[test]
    fn symbol_starts_integer_ratio() {
        // 9600 / 1200: a new symbol exactly every 8 samples (t = i/sr rounding used to give
        // e.g. symbol 54 instead of 55 at i = 440).
        for i in 0..200_000usize {
            assert_eq!(symbol_index(i, 9600.0, 1200.0), (i / 8) as u64, "i = {i}");
        }
    }

    #[test]
    fn symbol_starts_fractional_ratio() {
        // 8000 / 1234.5 = 16000 / 2469: exact rational reference floor(i·2469 / 16000).
        for i in 0..200_000usize {
            let reference = (i as u64 * 2469) / 16000;
            assert_eq!(symbol_index(i, 8000.0, 1234.5), reference, "i = {i}");
        }
    }

    #[test]
    fn psk_symbols_are_constant_within_reference_periods() {
        // Baseband BPSK (carrier 0): the value may only change where the exact reference
        // symbol index changes.
        for (sr, baud, num, den) in [(9600.0, 1200.0, 1u64, 8u64), (8000.0, 1234.5, 2469, 16000)] {
            let s = psk(&PskParams {
                modulation: Psk::Bpsk,
                sample_rate: sr,
                carrier: 0.0,
                baud,
                len: 50_000,
                amp: 1.0,
                complex: false,
                seed: 9,
            });
            let v = s.as_real().unwrap();
            let mut changes = 0;
            for i in 1..v.len() {
                let same_symbol = (i as u64 * num) / den == ((i - 1) as u64 * num) / den;
                if v[i] != v[i - 1] {
                    assert!(
                        !same_symbol,
                        "change inside a symbol at i = {i} ({sr}/{baud})"
                    );
                    changes += 1;
                }
            }
            assert!(changes > 100, "symbols vary");
        }
    }

    #[test]
    fn awgn_zero_power_signal_unchanged() {
        let z: Samples = vec![0.0f32; 100].into();
        assert_eq!(add_awgn(&z, 10.0, 1), z);
    }
}
