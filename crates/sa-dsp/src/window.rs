//! Window functions for spectral analysis (S-4, WinF).
//!
//! All windows are generated in the *periodic* (DFT-even) form `w[n] = f(n / N)`, which is the
//! right choice for FFT-based spectral analysis: a tone exactly on a bin centre then has zero
//! scalloping loss, and the coherent gain / ENBW values match the classic tables
//! (Harris 1978, "On the use of windows for harmonic analysis with the DFT").
//!
//! The sonogram uses the *symmetric* form `w[n] = f(n / (N − 1))` ([`Window::new_symmetric`]),
//! as SA does (positions `i/(N−1)`); its levels are normalized by the window sum either way.
//!
//! Coefficients are computed in `f64`.

use serde::{Deserialize, Serialize};

/// Window function kind (SA "WinF"). The default is Kaiser with β = 8.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum WindowKind {
    /// Rectangular (no window).
    Rectangular,
    /// Hann (raised cosine).
    Hann,
    /// Hamming (0.54 / 0.46).
    Hamming,
    /// Classic Blackman (0.42 / 0.5 / 0.08).
    Blackman,
    /// 4-term Blackman-Harris (-92 dB side lobes).
    BlackmanHarris,
    /// Flat-top (MATLAB `flattopwin` coefficients): amplitude error < 0.02 dB anywhere between
    /// bins, at the cost of a wide main lobe (ENBW ≈ 3.77 bins).
    FlatTop,
    /// Triangular (Bartlett, SA's "Triangular"): `2x` rising, mirrored.
    Triangular,
    /// Kaiser window with shape parameter β (SA default β = 8).
    Kaiser {
        /// Shape parameter β (0 = rectangular; larger = lower side lobes, wider main lobe).
        beta: f64,
    },
}

impl Default for WindowKind {
    fn default() -> Self {
        WindowKind::Kaiser { beta: 8.0 }
    }
}

impl WindowKind {
    /// Window kinds in the order shown in the WinF combo; Kaiser with the default β.
    pub const ALL: [WindowKind; 8] = [
        WindowKind::Kaiser { beta: 8.0 },
        WindowKind::Hann,
        WindowKind::Hamming,
        WindowKind::Triangular,
        WindowKind::Blackman,
        WindowKind::BlackmanHarris,
        WindowKind::FlatTop,
        WindowKind::Rectangular,
    ];

    /// English UI name.
    pub fn name(self) -> &'static str {
        match self {
            WindowKind::Rectangular => "Rectangular",
            WindowKind::Hann => "Hann",
            WindowKind::Hamming => "Hamming",
            WindowKind::Blackman => "Blackman",
            WindowKind::BlackmanHarris => "Blackman-Harris",
            WindowKind::FlatTop => "Flat-top",
            WindowKind::Triangular => "Triangular",
            WindowKind::Kaiser { .. } => "Kaiser",
        }
    }

    /// Parse a CLI name (`kaiser`, `hann`, `hamming`, `blackman`, `blackman-harris`/`bh`,
    /// `flattop`/`flat-top`, `triangular`/`tri`/`bartlett`, `rect`/`rectangular`). Kaiser gets
    /// β = `beta`.
    pub fn parse(s: &str, beta: f64) -> Option<WindowKind> {
        Some(match s.to_ascii_lowercase().as_str() {
            "kaiser" => WindowKind::Kaiser { beta },
            "hann" | "hanning" => WindowKind::Hann,
            "hamming" => WindowKind::Hamming,
            "blackman" => WindowKind::Blackman,
            "blackman-harris" | "blackmanharris" | "bh" => WindowKind::BlackmanHarris,
            "flattop" | "flat-top" => WindowKind::FlatTop,
            "triangular" | "tri" | "bartlett" => WindowKind::Triangular,
            "rect" | "rectangular" | "none" => WindowKind::Rectangular,
            _ => return None,
        })
    }

    /// `true` if both are the same kind, ignoring the Kaiser β.
    pub fn same_kind(self, other: WindowKind) -> bool {
        std::mem::discriminant(&self) == std::mem::discriminant(&other)
    }

    /// Window value at normalized position `x = n / N` in `[0, 1)`.
    fn eval(self, x: f64) -> f64 {
        use std::f64::consts::TAU;
        let cos_sum = |a: &[f64]| -> f64 {
            a.iter()
                .enumerate()
                .map(|(k, &ak)| {
                    let s = if k % 2 == 0 { 1.0 } else { -1.0 };
                    s * ak * (TAU * k as f64 * x).cos()
                })
                .sum()
        };
        match self {
            WindowKind::Rectangular => 1.0,
            WindowKind::Triangular => 1.0 - (2.0 * x - 1.0).abs(),
            WindowKind::Hann => cos_sum(&[0.5, 0.5]),
            WindowKind::Hamming => cos_sum(&[0.54, 0.46]),
            WindowKind::Blackman => cos_sum(&[0.42, 0.5, 0.08]),
            WindowKind::BlackmanHarris => cos_sum(&[0.35875, 0.48829, 0.14128, 0.01168]),
            WindowKind::FlatTop => cos_sum(&[
                0.215_578_95,
                0.416_631_58,
                0.277_263_158,
                0.083_578_947,
                0.006_947_368,
            ]),
            WindowKind::Kaiser { beta } => {
                let r = 2.0 * x - 1.0;
                bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / bessel_i0(beta)
            }
        }
    }
}

/// Modified Bessel function of the first kind, order 0, by its power series
/// `Σ ((x/2)^k / k!)²`; relative accuracy ~1e-15 for |x| ≤ 50.
pub fn bessel_i0(x: f64) -> f64 {
    let q = x * x / 4.0;
    let mut term = 1.0;
    let mut sum = 1.0;
    let mut k = 1.0;
    loop {
        term *= q / (k * k);
        sum += term;
        if term < sum * 1e-17 {
            break;
        }
        k += 1.0;
        if k > 500.0 {
            break;
        }
    }
    sum
}

/// I0 exactly as SA 6.2.6.7 computes it for its Kaiser 4 / 6 / 8 sonogram windows: the power
/// series `Σ x^(2k) / (4^k·(k!)²)` truncated after the x^20 term, whose divisor SA has as
/// 1.3807847e18 instead of 4^10·(10!)² = 1.3807847e19 (found by ANgazu, GitHub issue #4). Kept
/// for bit-level compatibility with SA; at β = 8 the window differs from the exact one by at
/// most 6e-4 (0.006 dB on a full-scale tone).
pub fn sa_bessel_i0(x: f64) -> f64 {
    let x2 = x * x;
    let mut p = 1.0; // x^(2k)
    let mut sum = 1.0;
    let mut d = 1.0; // 4^k·(k!)²
    for k in 1..=10u32 {
        p *= x2;
        let kf = f64::from(k);
        d *= 4.0 * kf * kf;
        sum += p / if k == 10 { 1.380_784_7e18 } else { d };
    }
    sum
}

/// A generated window with its figures of merit.
#[derive(Debug, Clone, PartialEq)]
pub struct Window {
    /// Kind the window was generated from.
    pub kind: WindowKind,
    /// Coefficients (`f64`), length N.
    pub coeffs: Vec<f64>,
    /// Coherent gain `Σw / N` (1 for rectangular, 0.5 for Hann).
    pub coherent_gain: f64,
    /// Equivalent noise bandwidth in bins, `N·Σw² / (Σw)²` (1 for rectangular, 1.5 for Hann).
    pub enbw_bins: f64,
}

impl Window {
    /// Generate a periodic window of length `n` (`n ≥ 1`).
    pub fn new(kind: WindowKind, n: usize) -> Window {
        let n = n.max(1);
        Self::from_coeffs(
            kind,
            (0..n).map(|i| kind.eval(i as f64 / n as f64)).collect(),
        )
    }

    /// Generate a symmetric window of length `n` (`n ≥ 1`): positions `i / (N − 1)`, as SA's
    /// sonogram (`n = 1`: the centre value).
    pub fn new_symmetric(kind: WindowKind, n: usize) -> Window {
        let n = n.max(1);
        let pos = |i: usize| {
            if n == 1 {
                0.5
            } else {
                i as f64 / (n - 1) as f64
            }
        };
        let eval = |x: f64| match kind {
            // SA's Kaiser: its own truncated I0 series (see `sa_bessel_i0`).
            WindowKind::Kaiser { beta } => {
                let r = 2.0 * x - 1.0;
                sa_bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / sa_bessel_i0(beta)
            }
            _ => kind.eval(x),
        };
        Self::from_coeffs(kind, (0..n).map(|i| eval(pos(i))).collect())
    }

    fn from_coeffs(kind: WindowKind, coeffs: Vec<f64>) -> Window {
        let n = coeffs.len();
        let sum: f64 = coeffs.iter().sum();
        let sum_sq: f64 = coeffs.iter().map(|w| w * w).sum();
        Window {
            kind,
            coherent_gain: sum / n as f64,
            enbw_bins: if sum != 0.0 {
                n as f64 * sum_sq / (sum * sum)
            } else {
                f64::INFINITY
            },
            coeffs,
        }
    }

    /// Length N.
    pub fn len(&self) -> usize {
        self.coeffs.len()
    }

    /// `true` if empty (never, since N ≥ 1).
    pub fn is_empty(&self) -> bool {
        self.coeffs.is_empty()
    }

    /// Sum of the coefficients (`N · coherent_gain`).
    pub fn sum(&self) -> f64 {
        self.coherent_gain * self.len() as f64
    }

    /// Coefficients as `f32` for the FFT inner loop.
    pub fn coeffs_f32(&self) -> Vec<f32> {
        self.coeffs.iter().map(|&w| w as f32).collect()
    }
}

#[cfg(test)]
mod tests {

    /// SA's truncated I0 with its x^20 divisor 10× too small (issue #4).
    #[test]
    fn sa_kaiser_series_matches_sa() {
        // Below the x^20 term the series is the exact one (x = 2: x^20 term ~1e-12).
        assert!((sa_bessel_i0(2.0) - bessel_i0(2.0)).abs() < 1e-9);
        // At β = 8 the bug adds 9 × the x^20 term of the exact series.
        let exact_term = 8f64.powi(20) / 13_807_847_410_237_440_000.0;
        let trunc: f64 = (0..=10)
            .map(|k: i32| {
                let f: f64 = (1..=k).map(f64::from).product();
                8f64.powi(2 * k) / (4f64.powi(k) * f * f)
            })
            .sum();
        assert!((sa_bessel_i0(8.0) - (trunc + 9.0 * exact_term)).abs() < 1e-9 * trunc);
        // The symmetric Kaiser 8 differs from the exact one by < 1e-3.
        let n = 1024;
        let sa = Window::new_symmetric(WindowKind::Kaiser { beta: 8.0 }, n);
        let exact: Vec<f64> = (0..n)
            .map(|i| WindowKind::Kaiser { beta: 8.0 }.eval(i as f64 / (n - 1) as f64))
            .collect();
        let err = sa
            .coeffs
            .iter()
            .zip(&exact)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(err > 1e-4 && err < 1e-3, "{err}");
    }
    use super::*;

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn bessel_known_values() {
        // Abramowitz & Stegun table 9.8.
        assert!(close(bessel_i0(0.0), 1.0, 1e-15));
        assert!(close(bessel_i0(1.0), 1.266_065_877_752_008_4, 1e-14));
        assert!(close(bessel_i0(8.0), 427.564_115_721_804_7, 1e-9));
        assert!(close(bessel_i0(-2.0), 2.279_585_302_336_067, 1e-13));
    }

    #[test]
    fn coherent_gain_and_enbw_match_tables() {
        let n = 4096;
        // (kind, coherent gain, ENBW in bins) from Harris (1978) / the closed forms.
        let table = [
            (WindowKind::Rectangular, 1.0, 1.0),
            (WindowKind::Hann, 0.5, 1.5),
            (WindowKind::Hamming, 0.54, 1.3628),
            (WindowKind::Blackman, 0.42, 1.7268),
            (WindowKind::BlackmanHarris, 0.35875, 2.0044),
            (WindowKind::FlatTop, 0.215_578_95, 3.7702),
        ];
        for (kind, cg, enbw) in table {
            let w = Window::new(kind, n);
            assert!(
                close(w.coherent_gain, cg, 1e-9),
                "{kind:?} CG {}",
                w.coherent_gain
            );
            assert!(
                close(w.enbw_bins, enbw, 1e-3),
                "{kind:?} ENBW {}",
                w.enbw_bins
            );
        }
    }

    #[test]
    fn kaiser_properties() {
        let n = 4096;
        // β = 0 is rectangular.
        let w0 = Window::new(WindowKind::Kaiser { beta: 0.0 }, n);
        assert!(w0.coeffs.iter().all(|&v| close(v, 1.0, 1e-15)));
        let w = Window::new(WindowKind::default(), n);
        // Peak 1 in the middle, 1/I0(β) at the edge, symmetric (periodic form).
        assert!(close(w.coeffs[n / 2], 1.0, 1e-15));
        assert!(close(w.coeffs[0], 1.0 / bessel_i0(8.0), 1e-15));
        for i in 1..n / 2 {
            assert!(close(w.coeffs[i], w.coeffs[n - i], 1e-13));
        }
        // Continuous-window closed form (N → ∞): CG = sinh(β) / (β·I0(β)) ≈ 0.4358 for β = 8.
        let cg = 8f64.sinh() / (8.0 * bessel_i0(8.0));
        assert!(close(w.coherent_gain, cg, 1e-5), "CG {}", w.coherent_gain);
        // Harris (1978) tabulates ENBW 1.65 for α = 2.5 (β ≈ 7.85) and 1.80 for α = 3 (β ≈ 9.4).
        assert!(
            w.enbw_bins > 1.65 && w.enbw_bins < 1.69,
            "ENBW {}",
            w.enbw_bins
        );
        // Larger β → wider main lobe → larger ENBW.
        let w12 = Window::new(WindowKind::Kaiser { beta: 12.0 }, n);
        assert!(w12.enbw_bins > w.enbw_bins);
    }

    #[test]
    fn parse_and_names() {
        assert_eq!(
            WindowKind::parse("Kaiser", 6.0),
            Some(WindowKind::Kaiser { beta: 6.0 })
        );
        assert_eq!(
            WindowKind::parse("bh", 8.0),
            Some(WindowKind::BlackmanHarris)
        );
        assert_eq!(
            WindowKind::parse("flat-top", 8.0),
            Some(WindowKind::FlatTop)
        );
        assert_eq!(WindowKind::parse("nope", 8.0), None);
        assert_eq!(WindowKind::default().name(), "Kaiser");
        assert!(WindowKind::Kaiser { beta: 1.0 }.same_kind(WindowKind::default()));
        assert!(!WindowKind::Hann.same_kind(WindowKind::Hamming));
        assert_eq!(Window::new(WindowKind::Hann, 0).len(), 1);
    }

    /// SA's sonogram windows: symmetric (`w[0] = w[N−1]`), Triangular `2i/(N−1)` mirrored.
    #[test]
    fn symmetric_windows_and_triangular() {
        let n = 9;
        for kind in WindowKind::ALL {
            let w = Window::new_symmetric(kind, n);
            for i in 0..n {
                assert!(
                    close(w.coeffs[i], w.coeffs[n - 1 - i], 1e-12),
                    "{kind:?} {i}"
                );
            }
        }
        let t = Window::new_symmetric(WindowKind::Triangular, n);
        let want = [0.0, 0.25, 0.5, 0.75, 1.0, 0.75, 0.5, 0.25, 0.0];
        for (a, b) in t.coeffs.iter().zip(want) {
            assert!(close(*a, b, 1e-12));
        }
        assert!(close(
            Window::new_symmetric(WindowKind::Hamming, n).coeffs[0],
            0.08,
            1e-12
        ));
        assert_eq!(Window::new_symmetric(WindowKind::Hann, 1).coeffs, vec![1.0]);
        assert_eq!(WindowKind::parse("tri", 8.0), Some(WindowKind::Triangular));
        // Periodic triangular: coherent gain 1/2.
        assert!(close(
            Window::new(WindowKind::Triangular, 4096).coherent_gain,
            0.5,
            1e-9
        ));
    }
}
