//! Sample-wise operations: rigid amplitude limiter (T-13), first derivative (T-21) and
//! fragment copy (T-18).

use rayon::prelude::*;
use sa_core::{Complex32, Samples};

/// Output level of the ideal limiter (−6 dBFS, safe for 16-bit PCM).
pub const LIMITER_LEVEL: f32 = 0.5;

/// T-13 Rigid amplitude limiter.
///
/// * `threshold = None` — ideal limiter: real samples become `±LIMITER_LEVEL` (sign; zeros
///   stay 0), complex samples are normalized to magnitude `LIMITER_LEVEL` with their phase
///   kept (removes all AM, keeps FM/PM).
/// * `threshold = Some(t)` — hard clip at `t`: real samples are clamped to `[−t, t]`, complex
///   samples with `|x| > t` are scaled to magnitude `t` (phase kept).
pub fn limiter(x: &Samples, threshold: Option<f32>) -> Samples {
    match x {
        Samples::Real(v) => v
            .par_iter()
            .map(|&s| match threshold {
                None => {
                    if s > 0.0 {
                        LIMITER_LEVEL
                    } else if s < 0.0 {
                        -LIMITER_LEVEL
                    } else {
                        0.0
                    }
                }
                Some(t) => s.clamp(-t.abs(), t.abs()),
            })
            .collect::<Vec<f32>>()
            .into(),
        Samples::Complex(v) => v
            .par_iter()
            .map(|&c| {
                let m = c.norm();
                match threshold {
                    None if m > 0.0 => c * (LIMITER_LEVEL / m),
                    None => Complex32::new(0.0, 0.0),
                    Some(t) if m > t.abs() => c * (t.abs() / m),
                    Some(_) => c,
                }
            })
            .collect::<Vec<Complex32>>()
            .into(),
    }
}

/// T-21 First derivative: `y[n] = scale · (x[n] − x[n−1])`, `y[0] = 0` (same length).
/// Use `scale = sr` for units per second, `1` for the plain difference.
pub fn derivative(x: &Samples, scale: f64) -> Samples {
    match x {
        Samples::Real(v) => (0..v.len())
            .into_par_iter()
            .map(|n| {
                if n == 0 {
                    0.0
                } else {
                    ((f64::from(v[n]) - f64::from(v[n - 1])) * scale) as f32
                }
            })
            .collect::<Vec<f32>>()
            .into(),
        Samples::Complex(v) => (0..v.len())
            .into_par_iter()
            .map(|n| {
                if n == 0 {
                    Complex32::new(0.0, 0.0)
                } else {
                    let d = v[n] - v[n - 1];
                    Complex32::new(
                        (f64::from(d.re) * scale) as f32,
                        (f64::from(d.im) * scale) as f32,
                    )
                }
            })
            .collect::<Vec<Complex32>>()
            .into(),
    }
}

/// T-18 Copy the samples `[start, end)` (clamped to the signal) — sample-exact.
pub fn copy_range(x: &Samples, (start, end): (usize, usize)) -> Samples {
    let len = x.len();
    let (s, e) = (start.min(len), end.min(len));
    let (s, e) = (s.min(e), s.max(e));
    match x {
        Samples::Real(v) => v[s..e].to_vec().into(),
        Samples::Complex(v) => v[s..e].to_vec().into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limiter_real_and_complex() {
        let x: Samples = vec![0.3f32, -0.01, 0.0, 2.0].into();
        assert_eq!(limiter(&x, None).as_real().unwrap(), &[0.5, -0.5, 0.0, 0.5]);
        assert_eq!(
            limiter(&x, Some(0.2)).as_real().unwrap(),
            &[0.2, -0.01, 0.0, 0.2]
        );
        let c: Samples = vec![Complex32::new(3.0, 4.0), Complex32::new(0.0, 0.1)].into();
        let y = limiter(&c, None);
        let y = y.as_complex().unwrap();
        assert!((y[0] - Complex32::new(0.3, 0.4)).norm() < 1e-6);
        assert!((y[1] - Complex32::new(0.0, 0.5)).norm() < 1e-6);
        let y = limiter(&c, Some(1.0));
        let y = y.as_complex().unwrap();
        assert!((y[0] - Complex32::new(0.6, 0.8)).norm() < 1e-6);
        assert_eq!(y[1], Complex32::new(0.0, 0.1));
    }

    #[test]
    fn derivative_values() {
        let x: Samples = vec![1.0f32, 3.0, 2.0].into();
        assert_eq!(derivative(&x, 1.0).as_real().unwrap(), &[0.0, 2.0, -1.0]);
        assert_eq!(derivative(&x, 10.0).as_real().unwrap(), &[0.0, 20.0, -10.0]);
        let c: Samples = vec![Complex32::new(1.0, 1.0), Complex32::new(2.0, -1.0)].into();
        assert_eq!(
            derivative(&c, 1.0).as_complex().unwrap()[1],
            Complex32::new(1.0, -2.0)
        );
        assert!(derivative(&Samples::from(Vec::<f32>::new()), 1.0).is_empty());
    }

    #[test]
    fn copy_is_sample_exact() {
        let x: Samples = (0..10).map(|i| i as f32).collect::<Vec<f32>>().into();
        assert_eq!(copy_range(&x, (3, 6)).as_real().unwrap(), &[3.0, 4.0, 5.0]);
        assert_eq!(copy_range(&x, (8, 100)).len(), 2);
        assert!(copy_range(&x, (20, 30)).is_empty());
    }
}
