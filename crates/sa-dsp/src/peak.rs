//! Peaks of sampled curves (U-23, GitHub issue #15): the peak a marker snaps to in the ACF /
//! CCF window ([`snap_peak`]) and its sub-sample position by parabolic interpolation through
//! the three samples around it ([`refine_peak`]).
//!
//! **Accuracy:** for a smooth peak (a correlation of a signal much narrower than the sample
//! rate, e.g. the ACF of a periodic frame structure) the parabolic vertex is within about
//! `1e-3` sample of the true maximum; for a peak only a few samples wide the parabola's bias
//! grows to a few hundredths of a sample (the interpolation never moves the peak by more than
//! ½ sample). All arithmetic is `f64`.

/// Offset (−½…½ sample) of the vertex of the parabola through `(−1, a)`, `(0, b)`, `(1, c)`
/// from the middle sample; 0 when the three points do not bend down (no maximum) or are not
/// finite.
pub fn parabolic_offset(a: f64, b: f64, c: f64) -> f64 {
    let den = a - 2.0 * b + c;
    if !(den < 0.0 && den.is_finite() && a.is_finite() && c.is_finite()) {
        return 0.0;
    }
    (0.5 * (a - c) / den).clamp(-0.5, 0.5)
}

/// Sub-sample position of the peak at sample `k` of a curve of `len` samples (`y(i)` is
/// sample `i`): `k +` [`parabolic_offset`] of its neighbours; `k` itself at either end.
pub fn refine_peak(y: impl Fn(usize) -> f64, len: usize, k: usize) -> f64 {
    if k == 0 || k + 1 >= len {
        return k as f64;
    }
    k as f64 + parabolic_offset(y(k - 1), y(k), y(k + 1))
}

/// `true` if sample `k` (with both neighbours) is a local maximum: higher than the sample
/// before and not lower than the one after (the left edge of a flat top).
fn is_local_max(y: &impl Fn(usize) -> f64, k: usize) -> bool {
    let v = y(k);
    v > y(k - 1) && v >= y(k + 1)
}

/// The peak a marker at sample `at` snaps to: the highest local maximum of the curve (`len`
/// samples, `y(i)` = sample `i`) within `±half` samples of `at`, not before sample `first`
/// (ACF: 1, so lag 0 is never a target); of equal ones the nearest to `at`. `None` when the
/// window has no local maximum (a monotonic stretch, or a curve shorter than 3 samples).
///
/// The highest rather than the strictly nearest local maximum: on a noisy correlation the
/// ripples next to a peak are local maxima too, and the window (a few screen pixels in the
/// app) is where the user aimed.
pub fn snap_peak(
    y: impl Fn(usize) -> f64,
    len: usize,
    at: usize,
    half: usize,
    first: usize,
) -> Option<usize> {
    if len < 3 {
        return None;
    }
    let lo = at.saturating_sub(half).max(first).max(1);
    let hi = at.saturating_add(half).min(len - 2);
    if lo > hi {
        return None;
    }
    let mut best: Option<(usize, f64)> = None;
    for k in lo..=hi {
        if !is_local_max(&y, k) {
            continue;
        }
        let v = y(k);
        let better = match best {
            None => true,
            Some((b, bv)) => v > bv || (v == bv && k.abs_diff(at) < b.abs_diff(at)),
        };
        if better {
            best = Some((k, v));
        }
    }
    best.map(|(k, _)| k)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    /// A smooth periodic correlation: harmonics 1…20 of the period `p` samples.
    fn comb(p: f64, k: usize) -> f64 {
        (1..=20)
            .map(|h| (TAU * f64::from(h) * k as f64 / p).cos() / f64::from(h).sqrt())
            .sum()
    }

    #[test]
    fn parabola_vertex() {
        // y = 1 − (x − 0.3)²: exact.
        let f = |x: f64| 1.0 - (x - 0.3) * (x - 0.3);
        assert!((parabolic_offset(f(-1.0), f(0.0), f(1.0)) - 0.3).abs() < 1e-12);
        // No maximum: 0.
        assert_eq!(parabolic_offset(0.0, 0.0, 0.0), 0.0);
        assert_eq!(parabolic_offset(1.0, 0.0, 1.0), 0.0);
        assert_eq!(parabolic_offset(f64::NAN, 1.0, 0.0), 0.0);
        // Clamped to ½ sample.
        assert_eq!(parabolic_offset(0.9, 1.0, 1.0 - 1e-9).signum(), 1.0);
        assert!(parabolic_offset(0.0, 1.0, 1.0).abs() <= 0.5);
    }

    /// 106.667 ms at 8 kHz = 853.336 samples: the refined peak is within 1e-3 sample.
    #[test]
    fn refined_period_of_a_smooth_comb() {
        let p = 0.106_667 * 8000.0;
        let n = 3000;
        let y = |k: usize| comb(p, k);
        for (m, aim) in [(1usize, 850usize), (2, 1712), (3, 2555)] {
            let k = snap_peak(y, n, aim, 12, 1).expect("a peak");
            let truth = p * m as f64;
            assert_eq!(k, truth.round() as usize, "peak {m}");
            let r = refine_peak(y, n, k);
            assert!((r - truth).abs() < 1e-3, "peak {m}: {r} vs {truth}");
        }
    }

    #[test]
    fn snap_rules() {
        // Smooth bumps at lag 0 and at 201.2.
        let y = |k: usize| {
            let k = k as f64;
            (-k * k / 50.0).exp() + (-(k - 201.2) * (k - 201.2) / 50.0).exp()
        };
        let n = 1000;
        // Lag 0 is never a target, even with the window over it.
        assert_eq!(snap_peak(y, n, 3, 10, 1), None);
        // The window decides: from 180 with ±10 the peak at 201 is out of reach.
        assert_eq!(snap_peak(y, n, 180, 10, 1), None);
        assert_eq!(snap_peak(y, n, 195, 10, 1), Some(201));
        // Of two peaks in the window the higher wins.
        let two = |k: usize| match k {
            10 => 1.0,
            20 => 2.0,
            _ => 0.0,
        };
        assert_eq!(snap_peak(two, 40, 12, 10, 1), Some(20));
        // Equal peaks: the nearer.
        let eq = |k: usize| if k == 10 || k == 20 { 1.0 } else { 0.0 };
        assert_eq!(snap_peak(eq, 40, 13, 10, 1), Some(10));
        assert_eq!(snap_peak(eq, 40, 17, 10, 1), Some(20));
        // Too short / monotonic.
        assert_eq!(snap_peak(|k| k as f64, 40, 20, 10, 1), None);
        assert_eq!(snap_peak(|_| 0.0, 2, 1, 10, 1), None);
        // Ends are not refined.
        assert_eq!(refine_peak(y, n, 0), 0.0);
        assert_eq!(refine_peak(y, n, n - 1), (n - 1) as f64);
    }

    /// A noisy peak: the ripples beside it are local maxima, the peak itself is taken.
    #[test]
    fn noisy_peak_is_the_highest_in_the_window() {
        let noise = |k: usize| 0.05 * ((k as f64 * 12.9898).sin() * 43_758.545).fract();
        let y = |k: usize| (-(k as f64 - 500.3).powi(2) / 200.0).exp() + noise(k);
        let k = snap_peak(y, 1000, 488, 20, 1).unwrap();
        assert!(k.abs_diff(500) <= 1, "{k}");
    }
}
