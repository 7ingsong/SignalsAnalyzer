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

/// A peak of a correlation curve (T-10 ACF / T-22 CCF peak list).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LagPeak {
    /// Sample index of the peak.
    pub lag: usize,
    /// Sub-sample position (parabolic refinement, [`refine_peak`]; U-23).
    pub lagf: f64,
    /// Correlation value at `lag`.
    pub value: f32,
}

/// The `n` strongest positive local maxima of `r` outside the samples `skip.0..=skip.1`, at
/// least `sep` samples apart, best first; levels equal to 4 decimals (a strictly periodic
/// signal) put the peak nearer to `origin` first, so the fundamental period leads.
fn strongest_peaks(
    r: &[f32],
    skip: (usize, usize),
    origin: usize,
    sep: usize,
    n: usize,
) -> Vec<LagPeak> {
    if n == 0 || r.len() < 3 {
        return Vec::new();
    }
    let mut cand: Vec<LagPeak> = (1..r.len() - 1)
        .filter(|&k| k < skip.0 || k > skip.1)
        .filter(|&k| r[k] > r[k - 1] && r[k] >= r[k + 1] && r[k] > 0.0)
        .map(|k| LagPeak {
            lag: k,
            lagf: refine_peak(|i| f64::from(r[i]), r.len(), k),
            value: r[k],
        })
        .collect();
    let level = |p: &LagPeak| (f64::from(p.value) * 1e4).round() as i64;
    cand.sort_by(|a, b| {
        level(b)
            .cmp(&level(a))
            .then(a.lag.abs_diff(origin).cmp(&b.lag.abs_diff(origin)))
    });
    let mut out: Vec<LagPeak> = Vec::new();
    for c in cand {
        if out.iter().all(|o| o.lag.abs_diff(c.lag) >= sep) {
            out.push(c);
            if out.len() == n {
                break;
            }
        }
    }
    out
}

/// The `n` strongest peaks of an ACF `r` (lag 0 first) beyond the zero-lag lobe (up to its
/// first local minimum), at least as far apart as that lobe is wide (≥ 2 samples), best
/// first — the ACF peak panel of the app and `sa op acf --peaks`.
pub fn lag_peaks(r: &[f32], n: usize) -> Vec<LagPeak> {
    if n == 0 || r.len() < 4 {
        return Vec::new();
    }
    let mut k0 = 1;
    while k0 + 1 < r.len() && r[k0 + 1] <= r[k0] {
        k0 += 1;
    }
    strongest_peaks(r, (0, k0.saturating_sub(1)), 0, k0.max(2), n)
}

/// The `n` strongest peaks of a CCF `c` (`c[k]` = the fragment against the record at start
/// `k`) other than the fragment's match with itself at `at`: the samples of that lobe (down
/// to the first local minimum on each side) are skipped, and the peaks are at least as far
/// apart as the lobe's half width (≥ 2 samples), best first. The lag of a peak relative to
/// the fragment is `lag − at` (`sa op ccf --peaks`).
pub fn ccf_peaks(c: &[f32], at: usize, n: usize) -> Vec<LagPeak> {
    if n == 0 || c.len() < 4 || at >= c.len() {
        return Vec::new();
    }
    let mut l = at;
    while l > 0 && c[l - 1] <= c[l] {
        l -= 1;
    }
    let mut r = at;
    while r + 1 < c.len() && c[r + 1] <= c[r] {
        r += 1;
    }
    let sep = (at - l).max(r - at).max(2);
    strongest_peaks(c, (l, r), at, sep, n)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A slowly decaying cosine of period 100.25 samples: the ACF peaks are at the multiples of the
    /// period, the zero-lag lobe skipped, the refined lag on the true peak.
    #[test]
    fn lag_peaks_skip_zero_lobe_and_refine() {
        let r: Vec<f32> = (0..2000)
            .map(|k| {
                let t = k as f32 / 100.25;
                (std::f32::consts::TAU * t).cos() * (-t / 200.0).exp()
            })
            .collect();
        let p = lag_peaks(&r, 3);
        assert_eq!(p.len(), 3);
        assert_eq!(p[0].lag, 100);
        assert!((p[0].lagf - 100.25).abs() < 0.05, "{}", p[0].lagf);
        assert_eq!(p[1].lag, 200);
        assert!(p[0].value > p[1].value);
        assert!(lag_peaks(&[1.0, 0.5], 3).is_empty());
    }

    /// The CCF of a fragment against a periodic record: the self-match at its start is not a
    /// peak; the repetitions one period before and after are.
    #[test]
    fn ccf_peaks_skip_the_self_match() {
        let c: Vec<f32> = (0..1000)
            .map(|k| {
                let d = (k as f32 - 400.0) / 150.0;
                (std::f32::consts::TAU * d).cos().max(0.0) * (1.0 - 0.1 * d.abs())
            })
            .collect();
        let p = ccf_peaks(&c, 400, 4);
        assert!(p.iter().all(|q| q.lag != 400), "{p:?}");
        let lags: Vec<i64> = p.iter().map(|q| q.lag as i64 - 400).collect();
        assert!(lags.contains(&150) && lags.contains(&-150), "{lags:?}");
        assert!(ccf_peaks(&c, 2000, 4).is_empty());
    }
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
