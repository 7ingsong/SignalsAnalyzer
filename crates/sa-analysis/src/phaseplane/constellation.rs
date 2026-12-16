//! Reference constellations of the PhasePlane demodulator (P-10, P-25): PSK-n (n = 1…32) and
//! square / cross QAM-16/32/64, normalized to unit mean power, with hard decisions and Gray
//! bit labels (E-3).
//!
//! * **PSK-n**: points `e^{j(2πk/n + θ₀)}`, `θ₀ = π/4` for n = 4 (the usual "×" QPSK picture,
//!   as `sa-gen`'s QPSK) and 0 otherwise. Index `k` counts counter-clockwise; its label is the
//!   Gray code `k ⊕ (k >> 1)` (n a power of two; other n have no bit labels — use the symbol
//!   code map). n = 1 means "carrier PLL off": one point, no decisions.
//! * **QAM-16/64**: `L×L` grid, levels `2i − (L−1)` (i = 0…L−1), index `i + L·q`; label =
//!   Gray(i) (I bits, MSB first) followed by Gray(q). Same index order as `sa-gen`'s QAM-16.
//! * **QAM-32**: the cross constellation (6×6 grid without the four corners), index in
//!   row-major order of the remaining points, label = index (not Gray).

use std::f64::consts::{PI, TAU};

use sa_core::Complex32;
use sa_dsp::fir::C64;
use serde::{Deserialize, Serialize};

/// Constellation family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConstellationKind {
    /// n-ary PSK (n = n-Ary).
    #[default]
    Psk,
    /// Square 16-QAM.
    Qam16,
    /// Cross 32-QAM.
    Qam32,
    /// Square 64-QAM.
    Qam64,
    /// π/4-DQPSK: decided on the 8 PSK points, bits from the phase steps (always
    /// differential).
    Pi4Dqpsk,
}

impl ConstellationKind {
    /// All kinds (UI order).
    pub const ALL: [ConstellationKind; 5] = [
        ConstellationKind::Psk,
        ConstellationKind::Pi4Dqpsk,
        ConstellationKind::Qam16,
        ConstellationKind::Qam32,
        ConstellationKind::Qam64,
    ];

    /// UI / CLI name.
    pub fn name(self) -> &'static str {
        match self {
            ConstellationKind::Psk => "PSK",
            ConstellationKind::Qam16 => "QAM-16",
            ConstellationKind::Qam32 => "QAM-32",
            ConstellationKind::Qam64 => "QAM-64",
            ConstellationKind::Pi4Dqpsk => "π/4-DQPSK",
        }
    }

    /// Modulation order (symbols of the alphabet) for [`sa_core::SignalParams::n_ary`]: the
    /// n-Ary `n_ary` for PSK, 4 for π/4-DQPSK (4-ary phase steps on 8 points), 16 / 32 / 64
    /// for QAM.
    pub fn symbol_order(self, n_ary: u32) -> u32 {
        match self {
            ConstellationKind::Psk => n_ary,
            ConstellationKind::Pi4Dqpsk => 4,
            ConstellationKind::Qam16 => 16,
            ConstellationKind::Qam32 => 32,
            ConstellationKind::Qam64 => 64,
        }
    }

    /// Parse a name (`psk`, `qam16`, `qam-16`, …).
    pub fn parse(s: &str) -> Option<ConstellationKind> {
        match s
            .trim()
            .to_ascii_lowercase()
            .replace(['-', '_'], "")
            .as_str()
        {
            "psk" => Some(ConstellationKind::Psk),
            "qam16" | "qam" => Some(ConstellationKind::Qam16),
            "qam32" => Some(ConstellationKind::Qam32),
            "qam64" => Some(ConstellationKind::Qam64),
            "pi4dqpsk" | "π/4dqpsk" | "dqpsk" => Some(ConstellationKind::Pi4Dqpsk),
            _ => None,
        }
    }

    /// `true` for the QAM kinds.
    pub fn is_qam(self) -> bool {
        matches!(
            self,
            ConstellationKind::Qam16 | ConstellationKind::Qam32 | ConstellationKind::Qam64
        )
    }

    /// `true` for the kinds decided as PSK (PSK-n and π/4-DQPSK).
    pub fn is_psk(self) -> bool {
        !self.is_qam()
    }
}

/// Largest n-Ary (P-10).
pub const MAX_N_ARY: u32 = 32;

/// A reference constellation.
#[derive(Debug, Clone, PartialEq)]
pub struct Constellation {
    kind: ConstellationKind,
    n: u32,
    points: Vec<Complex32>,
    labels: Vec<u32>,
    bits: u32,
    /// QAM grid: levels per axis (0 for PSK / cross).
    side: u32,
    /// QAM: scale from unit-power coordinates to grid levels.
    grid_scale: f64,
    /// PSK rotation θ₀.
    theta0: f64,
}

fn gray(k: u32) -> u32 {
    k ^ (k >> 1)
}

impl Constellation {
    /// The constellation of `kind`; `n_ary` is used for PSK (clamped to 1…32).
    pub fn new(kind: ConstellationKind, n_ary: u32) -> Constellation {
        match kind {
            ConstellationKind::Pi4Dqpsk => {
                let mut c = Constellation::new(ConstellationKind::Psk, 8);
                c.kind = kind;
                c.bits = 2;
                c
            }
            ConstellationKind::Psk => {
                let n = n_ary.clamp(1, MAX_N_ARY);
                let theta0 = if n == 4 { PI / 4.0 } else { 0.0 };
                let points = (0..n)
                    .map(|k| {
                        let a = TAU * f64::from(k) / f64::from(n) + theta0;
                        Complex32::new(a.cos() as f32, a.sin() as f32)
                    })
                    .collect();
                let pow2 = n.is_power_of_two() && n >= 2;
                Constellation {
                    kind,
                    n,
                    points,
                    labels: (0..n).map(|k| if pow2 { gray(k) } else { k }).collect(),
                    bits: if pow2 { n.trailing_zeros() } else { 0 },
                    side: 0,
                    grid_scale: 1.0,
                    theta0,
                }
            }
            ConstellationKind::Qam16 | ConstellationKind::Qam64 => {
                let side: u32 = if kind == ConstellationKind::Qam16 {
                    4
                } else {
                    8
                };
                let b = side.trailing_zeros();
                let lv = |i: u32| f64::from(2 * i) - f64::from(side - 1);
                let mut pts = Vec::new();
                let mut labels = Vec::new();
                for q in 0..side {
                    for i in 0..side {
                        pts.push((lv(i), lv(q)));
                        labels.push((gray(i) << b) | gray(q));
                    }
                }
                Self::from_grid(kind, pts, labels, 2 * b, side)
            }
            ConstellationKind::Qam32 => {
                let lv = |i: u32| f64::from(2 * i) - 5.0;
                let mut pts = Vec::new();
                for q in 0..6 {
                    for i in 0..6 {
                        let (a, b) = (lv(i), lv(q));
                        if a.abs() == 5.0 && b.abs() == 5.0 {
                            continue;
                        }
                        pts.push((a, b));
                    }
                }
                let labels = (0..32).collect();
                Self::from_grid(kind, pts, labels, 5, 0)
            }
        }
    }

    fn from_grid(
        kind: ConstellationKind,
        pts: Vec<(f64, f64)>,
        labels: Vec<u32>,
        bits: u32,
        side: u32,
    ) -> Constellation {
        let p = pts.iter().map(|(a, b)| a * a + b * b).sum::<f64>() / pts.len() as f64;
        let s = 1.0 / p.sqrt();
        Constellation {
            kind,
            n: pts.len() as u32,
            points: pts
                .iter()
                .map(|(a, b)| Complex32::new((a * s) as f32, (b * s) as f32))
                .collect(),
            labels,
            bits,
            side,
            grid_scale: 1.0 / s,
            theta0: 0.0,
        }
    }

    /// Family.
    pub fn kind(&self) -> ConstellationKind {
        self.kind
    }

    /// Number of points.
    pub fn order(&self) -> u32 {
        self.n
    }

    /// Points (unit mean power).
    pub fn points(&self) -> &[Complex32] {
        &self.points
    }

    /// Bit label of point `index` (`bits_per_symbol` bits, MSB first).
    pub fn label(&self, index: u32) -> u32 {
        self.labels.get(index as usize).copied().unwrap_or(0)
    }

    /// Bits per symbol (0 if the order is not a power of two, or for n = 1).
    pub fn bits_per_symbol(&self) -> u32 {
        self.bits
    }

    /// Rotational symmetry: the decision is ambiguous by multiples of `2π / symmetry`
    /// (n for PSK, 4 for QAM).
    pub fn symmetry(&self) -> u32 {
        if self.kind.is_qam() { 4 } else { self.n }
    }

    /// `true` for PSK with n = 1 (carrier PLL off, P-10).
    pub fn is_unmodulated(&self) -> bool {
        self.kind == ConstellationKind::Psk && self.n == 1
    }

    /// Smallest distance between two points (unit mean power; 2 for n = 1).
    pub fn min_distance(&self) -> f32 {
        let mut d = f32::INFINITY;
        for (i, p) in self.points.iter().enumerate() {
            for q in &self.points[i + 1..] {
                d = d.min((p - q).norm());
            }
        }
        if d.is_finite() { d } else { 2.0 }
    }

    /// Index of the point nearest to `z`.
    pub fn decide(&self, z: Complex32) -> u32 {
        match self.kind {
            ConstellationKind::Psk | ConstellationKind::Pi4Dqpsk => {
                if self.n == 1 {
                    return 0;
                }
                let a = f64::from(z.im).atan2(f64::from(z.re)) - self.theta0;
                let k = (a * f64::from(self.n) / TAU).round();
                (k.rem_euclid(f64::from(self.n))) as u32
            }
            ConstellationKind::Qam16 | ConstellationKind::Qam64 => {
                let s = self.side;
                let axis = |v: f32| {
                    let l = f64::from(v) * self.grid_scale;
                    (((l + f64::from(s - 1)) / 2.0).round()).clamp(0.0, f64::from(s - 1)) as u32
                };
                axis(z.re) + s * axis(z.im)
            }
            ConstellationKind::Qam32 => {
                let mut best = 0;
                let mut d = f32::INFINITY;
                for (i, p) in self.points.iter().enumerate() {
                    let e = (z - p).norm_sqr();
                    if e < d {
                        d = e;
                        best = i as u32;
                    }
                }
                best
            }
        }
    }

    /// Point `index`.
    pub fn point(&self, index: u32) -> Complex32 {
        self.points
            .get(index as usize)
            .copied()
            .unwrap_or(Complex32::new(1.0, 0.0))
    }

    /// `E[aᴺ]` over the points (the X^N line of the constellation).
    pub fn moment(&self, n: u32) -> Complex32 {
        let s = self.points.iter().fold(C64::new(0.0, 0.0), |acc, p| {
            acc + C64::new(f64::from(p.re), f64::from(p.im)).powu(n)
        });
        let m = s / f64::from(self.n.max(1));
        Complex32::new(m.re as f32, m.im as f32)
    }

    /// `E|a|⁴ / E|a|²`: the CMA dispersion constant R₂.
    pub fn cma_radius(&self) -> f64 {
        let (m2, m4) = self.points.iter().fold((0.0, 0.0), |(a, b), p| {
            let r = f64::from(p.norm_sqr());
            (a + r, b + r * r)
        });
        if m2 > 0.0 { m4 / m2 } else { 1.0 }
    }

    /// Multi-modulus constant per axis `E[a_R⁴] / E[a_R²]`.
    pub fn mma_radius(&self) -> f64 {
        let (m2, m4) = self.points.iter().fold((0.0, 0.0), |(a, b), p| {
            let r = f64::from(p.re * p.re);
            (a + r, b + r * r)
        });
        if m2 > 0.0 { m4 / m2 } else { 1.0 }
    }

    /// Short description, e.g. `"PSK-8"` or `"QAM-16"`.
    pub fn describe(&self) -> String {
        match self.kind {
            ConstellationKind::Psk => format!("PSK-{}", self.n),
            k => k.name().to_string(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn symbol_order_per_kind() {
        for n in [1, 2, 4, 8] {
            assert_eq!(ConstellationKind::Psk.symbol_order(n), n);
        }
        for k in [
            ConstellationKind::Qam16,
            ConstellationKind::Qam32,
            ConstellationKind::Qam64,
        ] {
            assert_eq!(k.symbol_order(2), Constellation::new(k, 2).order(), "{k:?}");
        }
        assert_eq!(ConstellationKind::Pi4Dqpsk.symbol_order(2), 4);
    }

    #[test]
    fn psk_points_decisions_and_gray() {
        let c = Constellation::new(ConstellationKind::Psk, 8);
        assert_eq!(c.order(), 8);
        assert_eq!(c.bits_per_symbol(), 3);
        for k in 0..8 {
            let p = c.point(k);
            assert_eq!(c.decide(p * 0.7), k);
            // Neighbours differ in one bit.
            let n = (k + 1) % 8;
            assert_eq!((c.label(k) ^ c.label(n)).count_ones(), 1);
        }
        let q = Constellation::new(ConstellationKind::Psk, 4);
        // QPSK at 45°, like sa-gen.
        assert!((q.point(0).arg() - std::f32::consts::FRAC_PI_4).abs() < 1e-6);
        assert_eq!(q.decide(Complex32::new(-1.0, 1.0)), 1);
        assert!((q.moment(4).re + 1.0).abs() < 1e-6);
        assert!((q.cma_radius() - 1.0).abs() < 1e-6);
        let one = Constellation::new(ConstellationKind::Psk, 1);
        assert!(one.is_unmodulated());
        assert_eq!(one.bits_per_symbol(), 0);
        assert_eq!(
            Constellation::new(ConstellationKind::Psk, 6).bits_per_symbol(),
            0
        );
        assert_eq!(Constellation::new(ConstellationKind::Psk, 99).order(), 32);
    }

    #[test]
    fn qam_grids() {
        for (k, n, bits) in [
            (ConstellationKind::Qam16, 16, 4),
            (ConstellationKind::Qam32, 32, 5),
            (ConstellationKind::Qam64, 64, 6),
        ] {
            let c = Constellation::new(k, 0);
            assert_eq!(c.order(), n);
            assert_eq!(c.bits_per_symbol(), bits);
            let p: f64 = c
                .points()
                .iter()
                .map(|p| f64::from(p.norm_sqr()))
                .sum::<f64>()
                / f64::from(n);
            assert!((p - 1.0).abs() < 1e-6);
            for i in 0..n {
                assert_eq!(c.decide(c.point(i)), i, "{k:?} {i}");
                assert_eq!(c.decide(c.point(i) * 1.05), i, "{k:?} {i}");
            }
            assert_eq!(c.symmetry(), 4);
            assert!(c.cma_radius() > 1.0);
        }
        // QAM-16 index order matches sa-gen: index i + 4q with levels 2i−3.
        let c = Constellation::new(ConstellationKind::Qam16, 0);
        for s in 0..16 {
            let (a, b) = sa_gen::Constellation::Qam16.point(s);
            let z = Complex32::new(a as f32, b as f32);
            assert_eq!(c.decide(z), s);
        }
        // Gray: horizontal neighbours differ in one bit.
        assert_eq!((c.label(0) ^ c.label(1)).count_ones(), 1);
        assert_eq!((c.label(0) ^ c.label(4)).count_ones(), 1);
        assert_eq!(
            ConstellationKind::parse("qam-64"),
            Some(ConstellationKind::Qam64)
        );
    }
}
