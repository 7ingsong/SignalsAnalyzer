//! Involution / Harmonics module math (H-1): the analytic signal raised to the power N.
//!
//! For an M-ary PSK `z(t) = A·e^{j(2πFc·t + φₖ)}` with `φₖ ∈ {2πm/M}`, `z^N` removes the
//! modulation when `M | N`: it has a discrete spectral line at `N·Fc` and, with pulse shaping,
//! clock sidelines at `N·Fc ± k·Br`. QAM-16 shows a (weaker) line at N = 4.
//!
//! Raising to a high power expands the dynamic range enormously (`|z|^N`), so the amplitude
//! can be normalized first ([`Normalize`]): `z^N/|z|^(N−1)` keeps `|z|` (default), `z^N/|z|^N`
//! keeps only the phase.

use sa_core::Complex32;
use serde::{Deserialize, Serialize};

/// Amplitude normalization before powering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Normalize {
    /// Plain `z^N`.
    None,
    /// `z^N / |z|^(N−1)`: magnitude `|z|`, phase `N·arg z` (default).
    #[default]
    Magnitude,
    /// `z^N / |z|^N`: unit magnitude, phase `N·arg z`.
    Phase,
}

impl Normalize {
    /// UI / CLI name.
    pub fn name(self) -> &'static str {
        match self {
            Normalize::None => "none",
            Normalize::Magnitude => "magnitude",
            Normalize::Phase => "phase",
        }
    }

    /// Parse a [`Normalize::name`].
    pub fn parse(s: &str) -> Option<Normalize> {
        match s.trim().to_ascii_lowercase().as_str() {
            "none" | "off" => Some(Normalize::None),
            "magnitude" | "mag" | "on" => Some(Normalize::Magnitude),
            "phase" | "unit" => Some(Normalize::Phase),
            _ => None,
        }
    }
}

/// `z^n` of one sample with normalization (computed in `f64`; zero stays zero).
#[inline]
pub fn power_one(z: Complex32, n: u32, norm: Normalize) -> Complex32 {
    let r = f64::from(z.norm());
    if r == 0.0 {
        return Complex32::new(0.0, 0.0);
    }
    let ph = f64::from(z.im).atan2(f64::from(z.re)) * f64::from(n);
    let mag = match norm {
        Normalize::None => r.powi(n as i32),
        Normalize::Magnitude => r,
        Normalize::Phase => 1.0,
    };
    let (s, c) = ph.sin_cos();
    Complex32::new((mag * c) as f32, (mag * s) as f32)
}

/// `z^n` of every sample (see [`power_one`]).
pub fn power(z: &[Complex32], n: u32, norm: Normalize) -> Vec<Complex32> {
    use rayon::prelude::*;
    z.par_iter().map(|&v| power_one(v, n, norm)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn power_removes_psk_modulation() {
        // QPSK points at π/4 + kπ/2: z⁴ = −1 for all of them (any normalization).
        for k in 0..4 {
            let z = Complex32::from_polar(0.5, std::f32::consts::FRAC_PI_4 * (1 + 2 * k) as f32);
            for norm in [Normalize::None, Normalize::Magnitude, Normalize::Phase] {
                let w = power_one(z, 4, norm);
                assert!(w.arg().abs() > 3.1, "{w}");
            }
            assert!((power_one(z, 4, Normalize::None).norm() - 0.0625).abs() < 1e-6);
            assert!((power_one(z, 4, Normalize::Magnitude).norm() - 0.5).abs() < 1e-6);
            assert!((power_one(z, 4, Normalize::Phase).norm() - 1.0).abs() < 1e-6);
        }
        assert_eq!(
            power_one(Complex32::new(0.0, 0.0), 8, Normalize::Magnitude),
            Complex32::new(0.0, 0.0)
        );
        assert_eq!(Normalize::parse("phase"), Some(Normalize::Phase));
        assert_eq!(
            power(&[Complex32::new(0.0, 2.0)], 2, Normalize::None)[0].re,
            -4.0
        );
    }
}
