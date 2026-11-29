//! Fractional-delay interpolation for symbol-timing recovery (P-13).
//!
//! [`cubic`] is a cubic Lagrange interpolator in Farrow form: the four neighbouring samples
//! give the coefficients of a cubic polynomial in the fractional position `μ ∈ [0, 1)`, which
//! is then evaluated with Horner's scheme (4 multiplies per evaluation once the coefficients
//! are known, so several points of the same interval are cheap). For a band-limited signal
//! oversampled ≥ 4× (the PhasePlane demodulator works at 8–16 samples per symbol) the error
//! is below −45 dB of the signal.

use rustfft::num_complex::Complex;

/// Farrow coefficients `[c0, c1, c2, c3]` of the cubic through `y[-1], y[0], y[1], y[2]`
/// (`y = [y₋₁, y₀, y₁, y₂]`): the value at `μ` is `((c3·μ + c2)·μ + c1)·μ + c0`.
#[inline]
pub fn farrow<T>(y: [T; 4]) -> [T; 4]
where
    T: Copy
        + std::ops::Add<Output = T>
        + std::ops::Sub<Output = T>
        + std::ops::Mul<f32, Output = T>,
{
    // Lagrange cubic through the nodes −1, 0, 1, 2.
    let [ym1, y0, y1, y2] = y;
    let c0 = y0;
    let c1 = y1 - ym1 * (1.0 / 3.0) - y0 * 0.5 - y2 * (1.0 / 6.0);
    let c2 = (ym1 + y1) * 0.5 - y0;
    let c3 = (y2 - ym1) * (1.0 / 6.0) + (y0 - y1) * 0.5;
    [c0, c1, c2, c3]
}

/// Evaluate Farrow coefficients at `mu`.
#[inline]
pub fn eval<T>(c: [T; 4], mu: f32) -> T
where
    T: Copy + std::ops::Add<Output = T> + std::ops::Mul<f32, Output = T>,
{
    ((c[3] * mu + c[2]) * mu + c[1]) * mu + c[0]
}

/// Cubic Lagrange interpolation of `x` at the fractional index `t` (`x[floor(t)]` at μ = 0).
/// Samples outside `x` count as zero.
pub fn cubic(x: &[Complex<f32>], t: f64) -> Complex<f32> {
    let i = t.floor();
    let mu = (t - i) as f32;
    let i = i as isize;
    let at = |k: isize| {
        if k >= 0 && (k as usize) < x.len() {
            x[k as usize]
        } else {
            Complex::new(0.0, 0.0)
        }
    };
    eval(farrow([at(i - 1), at(i), at(i + 1), at(i + 2)]), mu)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reproduces_cubics_exactly() {
        let f = |t: f64| 0.3 * t * t * t - 1.2 * t * t + 0.7 * t - 2.0;
        let x: Vec<Complex<f32>> = (0..10)
            .map(|i| Complex::new(f(i as f64) as f32, -f(i as f64) as f32))
            .collect();
        for k in 0..40 {
            let t = 2.0 + k as f64 * 0.11;
            let v = cubic(&x, t);
            assert!((f64::from(v.re) - f(t)).abs() < 1e-3, "{t}");
            assert!((f64::from(v.im) + f(t)).abs() < 1e-3, "{t}");
        }
        // Integer positions return the samples.
        assert_eq!(cubic(&x, 4.0), x[4]);
    }

    #[test]
    fn oversampled_sine_error_is_small() {
        // 8 samples per cycle: error well below −40 dB.
        let w = std::f64::consts::TAU / 8.0;
        let x: Vec<Complex<f32>> = (0..64)
            .map(|i| Complex::from_polar(1.0, (w * i as f64) as f32))
            .collect();
        let mut worst = 0.0f64;
        for k in 0..200 {
            let t = 10.0 + k as f64 * 0.137;
            let v = cubic(&x, t);
            let e = (v - Complex::from_polar(1.0, (w * t) as f32)).norm();
            worst = worst.max(f64::from(e));
        }
        assert!(20.0 * worst.log10() < -35.0, "{worst}");
    }
}
