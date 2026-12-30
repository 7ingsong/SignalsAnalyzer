//! Cyclic-spectrum carrier estimate (P-12, GitHub #27 follow-up): the AFC's independent,
//! decision-free check of which member of its X^M comb is the carrier.
//!
//! # Method
//! A linearly modulated signal `x(t) = Σ a_k p(t − kT)·e^{j2πFc·t}` (zero-mean, uncorrelated
//! symbols, pulse spectrum `P(f)`) is cyclostationary with period T: its spectral correlation
//! at the cycle frequency α = Br = 1/T,
//!
//! ```text
//! S^α(f) = E[X(f + α/2)·X*(f − α/2)] = (σ²/T)·P(f + α/2 − Fc)·P*(f − α/2 − Fc),
//! ```
//!
//! is non-zero only where both factors are, i.e. where the upper band edge shifted down by
//! Br/2 overlaps the lower band edge shifted up by Br/2: a bump of width (excess band) α_r·Br
//! centred on the carrier (α_r the roll-off). For an RRC pulse `|S^Br(f)| ∝ cos(π(f − Fc)/(α_r·Br))`
//! over `|f − Fc| < α_r·Br/2`. Its centre does not depend on the symbols, the decisions, the
//! carrier phase or the symbol timing, and unlike the PSD's centroid (the mean phase
//! increment of [`super::coarse_offset`]) a channel's tilt moves it only by a fraction of the
//! excess band.
//!
//! The estimate uses the spectral **coherence** `γ²(f) = |S^Br(f)|² / (S(f + Br/2)·S(f − Br/2))`
//! (`S` the PSD), which divides the channel's gain at the two edges out — exactly where the
//! S/N per bin is low and approximately in between; on the edge where a channel notch sits the
//! coherence drops instead of tilting the bump. Computed by Welch averaging: Hann segments of
//! about 32 symbols (rounded up to a power of two), 50 % overlap; per segment the FFTs of
//! `x·e^{∓jπ·Br·t}` (t the absolute sample time, so the phase of the feature is the same in
//! every segment and the cross spectrum averages coherently) give `X(f ± Br/2)`. The noise
//! floor of `γ²` (≈ 1/K for K segments) is the median over all bins / ln 2 (the feature takes
//! under a tenth of them) and is subtracted; the carrier is the maximum of the floor-free
//! coherence correlated with the cos kernel of width α_r·Br (any symmetric kernel is unbiased
//! for a symmetric bump; the shape only sets the variance), refined parabolically.
//!
//! **Accuracy** (2048 symbols, unit tests on sa-gen BPSK / QPSK / 8-PSK / QAM-16, RRC 0.2…0.5,
//! Es/N0 6…20 dB): flat channel within 0.02·Br (rms ≈ 0.004·Br); through symbol-spaced
//! multipath (3-path 1, 0.2…0.6, 0.1…0.4; 2-path 1, 0.6…0.85) the bias grows with the roll-off
//! to ≈ 0.1·Br (α_r 0.5) — what the AFC asks of it is to stay under half the X^M comb step,
//! Br/(2M) in carrier units (QPSK / QAM 0.125·Br, 8-PSK 0.0625·Br; PSK-16's 0.031·Br is too
//! small: the AFC does not use it there, `CYCLIC_MAX_ORDER`); a deep notch at the band edge can remove the feature (low significance:
//! the AFC then falls back to its coarse estimate). Pure noise: significance under 6 in 2000
//! blocks. The floor is measured on the block's noise: a noiseless synthetic block (leakage
//! instead of noise outside the band) reads as not significant.

use rustfft::FftPlanner;
use rustfft::num_complex::Complex;
use sa_core::Complex32;

/// A carrier offset from the spectral correlation at cycle frequency Br.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CyclicCarrier {
    /// Carrier offset from the block's 0 Hz, Hz.
    pub offset_hz: f64,
    /// Significance of the feature: its kernel score over the score's noise σ (pure noise:
    /// median ≈ 1.3, under 6 in 2000 blocks).
    pub z: f64,
}

/// Segment length of the Welch average, symbols (before rounding up to a power of two).
const SEGMENT_SYMBOLS: f64 = 32.0;

/// Carrier offset of the baseband block `w` (sample rate `sr`, symbol rate `br`, pulse
/// roll-off `alpha` for the kernel) within ±`lim` Hz of its 0 Hz, from the band-edge
/// coherence at cycle frequency Br (module docs). `w` must be wide: a matched filter centred
/// away from the carrier cuts the edge the feature lives on. `None` for a block shorter than
/// four segments (≈ 128 symbols) or without power.
pub fn cyclic_carrier(
    w: &[Complex32],
    sr: f64,
    br: f64,
    alpha: f64,
    lim: f64,
) -> Option<CyclicCarrier> {
    if !(sr > 0.0 && br > 0.0 && br < sr && alpha > 0.0) {
        return None;
    }
    let sps = sr / br;
    let l = ((SEGMENT_SYMBOLS * sps).round() as usize)
        .next_power_of_two()
        .max(64);
    if w.len() < 4 * l {
        return None;
    }
    let hop = l / 2;
    let win: Vec<f64> = (0..l)
        .map(|i| (std::f64::consts::PI * i as f64 / l as f64).sin().powi(2))
        .collect();
    let fft = FftPlanner::<f64>::new().plan_fft_forward(l);
    let zero = Complex::new(0.0, 0.0);
    let (mut cross, mut pu, mut pd) = (vec![zero; l], vec![0.0; l], vec![0.0; l]);
    let (mut up, mut dn) = (vec![zero; l], vec![zero; l]);
    let dph = std::f64::consts::PI * br / sr;
    // e^{−jπ·Br·n/sr} for every sample once (each lies in two segments): a recursive
    // rotation, re-anchored every 1024 samples with the phase reduced first.
    let step = Complex::from_polar(1.0, -dph);
    let mut rot = Complex::new(1.0, 0.0);
    let rots: Vec<Complex<f64>> = (0..w.len())
        .map(|n| {
            if n % 1024 == 0 {
                rot = Complex::from_polar(1.0, -(dph * n as f64).rem_euclid(std::f64::consts::TAU));
            }
            let r = rot;
            rot *= step;
            r
        })
        .collect();
    let mut start = 0usize;
    while start + l <= w.len() {
        for i in 0..l {
            let n = start + i;
            let v = Complex::new(f64::from(w[n].re), f64::from(w[n].im)) * win[i];
            let r = rots[n];
            // up(f) = X(f + Br/2), dn(f) = X(f − Br/2).
            up[i] = v * r;
            dn[i] = v * r.conj();
        }
        fft.process(&mut up);
        fft.process(&mut dn);
        for j in 0..l {
            cross[j] += up[j] * dn[j].conj();
            pu[j] += up[j].norm_sqr();
            pd[j] += dn[j].norm_sqr();
        }
        start += hop;
    }
    let coh: Vec<f64> = (0..l)
        .map(|j| {
            let d = pu[j] * pd[j];
            if d > 0.0 {
                cross[j].norm_sqr() / d
            } else {
                0.0
            }
        })
        .collect();
    let mut sorted = coh.clone();
    sorted.sort_by(f64::total_cmp);
    // γ² of a bin without the feature is ≈ exponential: mean = median / ln 2.
    let floor = sorted[l / 2] / std::f64::consts::LN_2;
    if floor <= 0.0 || !floor.is_finite() {
        return None;
    }
    let df = sr / l as f64;
    let half = 0.5 * alpha * br;
    let kern = |u: f64| {
        if u.abs() < half {
            (std::f64::consts::PI * u / (alpha * br)).cos()
        } else {
            0.0
        }
    };
    let nk = (half / df).ceil() as isize;
    let score = |c: isize| {
        (-nk..=nk)
            .map(|d| {
                let j = (c + d).rem_euclid(l as isize) as usize;
                (coh[j] - floor) * kern(d as f64 * df)
            })
            .sum::<f64>()
    };
    let nc = (lim / df)
        .ceil()
        .min((l / 2) as f64 - nk as f64 - 1.0)
        .max(0.0) as isize;
    let (bi, bs) = (-nc..=nc)
        .map(|c| (c, score(c)))
        .max_by(|a, b| a.1.total_cmp(&b.1))?;
    let (s0, s2) = (score(bi - 1), score(bi + 1));
    let den = s0 - 2.0 * bs + s2;
    let delta = if den < 0.0 {
        (0.5 * (s0 - s2) / den).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    // Noise σ of the score: a bin's γ² has σ ≈ its mean (the floor); adjacent Hann bins are
    // correlated (× 1.5 on the variance).
    let sk2: f64 = (-nk..=nk).map(|d| kern(d as f64 * df).powi(2)).sum();
    let sigma = floor * (1.5 * sk2).sqrt();
    Some(CyclicCarrier {
        offset_hz: ((bi as f64 + delta) * df).clamp(-lim, lim),
        z: bs / sigma,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use sa_core::Samples;
    use sa_gen::{Constellation as G, Pulse};

    const BR: f64 = 1200.0;
    const SPS: usize = 8;

    /// 2048 symbols of `g` (RRC `alpha`, or rectangular) at `df` Hz from 0, through the
    /// symbol-spaced channel `ch`, Es/N0 `snr` dB, complex baseband at 8 samples per symbol.
    fn block(
        g: G,
        alpha: Option<f64>,
        df: f64,
        ch: &[(usize, f64, f64)],
        snr: f64,
        seed: u64,
    ) -> Vec<Complex32> {
        let p = sa_gen::ShapedParams {
            constellation: g,
            pulse: alpha.map_or(Pulse::Rect, Pulse::rrc),
            sample_rate: BR * SPS as f64,
            carrier: df,
            baud: BR,
            len: 2048 * SPS,
            amp: 0.3,
            complex: true,
            seed,
        };
        let Samples::Complex(v) = sa_gen::shaped(&p) else {
            unreachable!()
        };
        let mut y = vec![Complex32::new(0.0, 0.0); v.len()];
        for &(d, a, ph) in ch {
            let gn = Complex32::from_polar(a as f32, ph as f32);
            for i in d * SPS..y.len() {
                y[i] += gn * v[i - d * SPS];
            }
        }
        let full = snr - 10.0 * (SPS as f64).log10();
        let Samples::Complex(y) =
            sa_gen::add_awgn(&Samples::Complex(y.into()), full, seed ^ 0x5eed)
        else {
            unreachable!()
        };
        y.to_vec()
    }

    const FLAT: [(usize, f64, f64); 1] = [(0, 1.0, 0.0)];

    #[test]
    fn flat_channel_within_two_percent_of_br() {
        let mut worst: f64 = 0.0;
        let mut zmin = f64::INFINITY;
        for (gi, g) in [G::Bpsk, G::Qpsk, G::Psk8, G::Qam16]
            .into_iter()
            .enumerate()
        {
            for (ai, a) in [0.2, 0.35, 0.5].into_iter().enumerate() {
                for (fi, frac) in [-0.25, -0.1, 0.0, 0.13, 0.25].into_iter().enumerate() {
                    let seed = (100 * gi + 10 * ai + fi) as u64 + 1;
                    let w = block(g, Some(a), frac * BR, &FLAT, 6.0, seed);
                    let c = cyclic_carrier(&w, BR * SPS as f64, BR, a, 0.5 * BR).unwrap();
                    let e = (c.offset_hz - frac * BR).abs();
                    assert!(e <= 0.02 * BR, "{g:?} α {a} {frac}·Br: {c:?}");
                    worst = worst.max(e);
                    zmin = zmin.min(c.z);
                }
            }
        }
        println!("worst {worst:.1} Hz, z ≥ {zmin:.1}");
        assert!(zmin >= 3.0 * super::super::CYCLIC_MIN_Z, "z {zmin}");
    }

    #[test]
    fn rectangular_pulses_and_a_mismatched_kernel() {
        // Rectangular chips (RRC off: the kernel assumes 0.35) and an RRC 0.5 signal seen
        // with a 0.2 kernel.
        let w = block(G::Qpsk, None, 170.0, &FLAT, 10.0, 7);
        let c = cyclic_carrier(&w, BR * SPS as f64, BR, 0.35, 0.5 * BR).unwrap();
        assert!((c.offset_hz - 170.0).abs() <= 0.02 * BR, "{c:?}");
        let w = block(G::Psk8, Some(0.5), -120.0, &FLAT, 10.0, 8);
        let c = cyclic_carrier(&w, BR * SPS as f64, BR, 0.2, 0.5 * BR).unwrap();
        assert!((c.offset_hz + 120.0).abs() <= 0.02 * BR, "{c:?}");
    }

    #[test]
    fn multipath_tilt_stays_within_half_the_qpsk_comb_step() {
        // A deep 2-path tilt (0.8 echo one symbol late) and a 3-path channel: the bias stays
        // under Br/(2M) = Br/8 for QPSK (half the X^4 comb step in carrier units).
        let chans: [&[(usize, f64, f64)]; 3] = [
            &[(0, 1.0, 0.0), (1, 0.8, 1.0)],
            &[(0, 1.0, 0.0), (1, 0.8, -2.2)],
            &[(0, 1.0, 0.0), (1, 0.5, 2.0), (2, 0.35, -1.0)],
        ];
        for (ci, ch) in chans.iter().enumerate() {
            for a in [0.2, 0.35, 0.5] {
                for frac in [-0.2, 0.05, 0.2] {
                    let w = block(G::Qpsk, Some(a), frac * BR, ch, 20.0, 40 + ci as u64);
                    let c = cyclic_carrier(&w, BR * SPS as f64, BR, a, 0.5 * BR).unwrap();
                    assert!(
                        c.z >= super::super::CYCLIC_MIN_Z,
                        "channel {ci} α {a}: {c:?}"
                    );
                    assert!(
                        (c.offset_hz - frac * BR).abs() < BR / 8.0,
                        "channel {ci} α {a} {frac}·Br: {c:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn pure_noise_is_not_significant() {
        let mut zmax: f64 = 0.0;
        for seed in 0..200u64 {
            let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            let mut uni = || {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                ((x >> 11) as f64 + 0.5) / (1u64 << 53) as f64
            };
            let w: Vec<Complex32> = (0..2048 * SPS)
                .map(|_| {
                    let (r, t) = ((-2.0 * uni().ln()).sqrt(), std::f64::consts::TAU * uni());
                    Complex32::new((r * t.cos()) as f32, (r * t.sin()) as f32)
                })
                .collect();
            let c = cyclic_carrier(&w, BR * SPS as f64, BR, 0.35, 0.5 * BR).unwrap();
            zmax = zmax.max(c.z);
        }
        assert!(zmax < super::super::CYCLIC_MIN_Z, "z {zmax}");
    }

    #[test]
    fn short_or_silent_blocks_give_nothing() {
        let w = block(G::Qpsk, Some(0.35), 0.0, &FLAT, 20.0, 3);
        assert!(cyclic_carrier(&w[..100 * SPS], BR * SPS as f64, BR, 0.35, 600.0).is_none());
        let silent = vec![Complex32::new(0.0, 0.0); 2048 * SPS];
        assert!(cyclic_carrier(&silent, BR * SPS as f64, BR, 0.35, 600.0).is_none());
        assert!(cyclic_carrier(&w, BR * SPS as f64, 0.0, 0.35, 600.0).is_none());
    }
}
