//! Tester suite for the ACF / CCF peak list moved to `sa_dsp::peak` (T-10, T-22, U-23):
//! ranking by the level rounded to 4 decimals, ties going to the lag nearest the origin
//! (ACF: lag 0; CCF: the fragment's own position), the zero-lag / self-match lobe skipped,
//! the minimum separation, and the refined lag.

use sa_dsp::peak::{ccf_peaks, lag_peaks};

/// A slightly negative, rippled baseline (its local maxima are negative, so never peaks,
/// and it is nowhere flat, so the lobe searches stop at the first minimum).
fn base(k: usize) -> f32 {
    -0.05 + 0.01 * (k % 2) as f32
}

/// A curve of `len` samples on [`base`] with narrow triangular bumps `(centre, height)` of
/// half width 3 samples (a local maximum exactly at `centre`).
fn bumps(len: usize, peaks: &[(usize, f32)]) -> Vec<f32> {
    let mut r: Vec<f32> = (0..len).map(base).collect();
    for &(c, h) in peaks {
        for d in 0..3usize {
            let v = h * (1.0 - d as f32 / 3.0);
            r[c + d] = r[c + d].max(v);
            r[c - d] = r[c - d].max(v);
        }
    }
    r
}

/// An ACF: lag 0 = 1 with a falling lobe (first minimum at lag 4).
fn acf_with(len: usize, peaks: &[(usize, f32)]) -> Vec<f32> {
    let mut r = bumps(len, peaks);
    for (k, v) in [1.0f32, 0.7, 0.4, 0.1].iter().enumerate() {
        r[k] = *v;
    }
    r
}

/// Levels equal to 4 decimals: the lag nearest 0 leads even when a farther one is a little
/// higher (0.50004 vs 0.50000 → both 0.5000).
#[test]
fn acf_tie_to_four_decimals_goes_to_the_nearest_lag() {
    let r = acf_with(1000, &[(100, 0.5), (200, 0.500_04), (300, 0.499_96)]);
    let p = lag_peaks(&r, 3);
    let lags: Vec<usize> = p.iter().map(|q| q.lag).collect();
    assert_eq!(lags, vec![100, 200, 300], "{p:?}");
    // The reported level is the raw value, not the rounded one.
    assert_eq!(p[1].value, 0.500_04);
}

/// A difference visible at 4 decimals still wins over the distance (0.5001 vs 0.5000).
#[test]
fn acf_level_difference_at_four_decimals_wins() {
    let r = acf_with(1000, &[(100, 0.5), (200, 0.500_1)]);
    let lags: Vec<usize> = lag_peaks(&r, 2).iter().map(|q| q.lag).collect();
    assert_eq!(lags, vec![200, 100]);
    // Clearly stronger far peak: first.
    let r = acf_with(1000, &[(100, 0.3), (700, 0.9)]);
    let lags: Vec<usize> = lag_peaks(&r, 2).iter().map(|q| q.lag).collect();
    assert_eq!(lags, vec![700, 100]);
}

/// A strictly periodic correlation (equal peaks at every multiple of the period): the
/// fundamental first, then the multiples in order — not a far multiple first.
#[test]
fn equal_multiples_list_the_fundamental_first() {
    let period = 80;
    let peaks: Vec<(usize, f32)> = (1..12).rev().map(|m| (m * period, 0.75)).collect();
    let r = acf_with(1000, &peaks);
    let lags: Vec<usize> = lag_peaks(&r, 4).iter().map(|q| q.lag).collect();
    assert_eq!(lags, vec![80, 160, 240, 320]);
}

/// Lag 0 and its lobe are never listed; only positive maxima count; `n` limits the list;
/// too short curves give nothing.
#[test]
fn acf_zero_lobe_negative_and_short() {
    let mut r = acf_with(600, &[(150, 0.4)]);
    // A negative local maximum (−0.1 between −0.2s) is no peak.
    r[300] = -0.2;
    r[301] = -0.1;
    r[302] = -0.2;
    let p = lag_peaks(&r, 10);
    assert_eq!(p.len(), 1, "{p:?}");
    assert_eq!(p[0].lag, 150);
    assert!(lag_peaks(&[1.0, 0.5, 0.7], 3).is_empty());
    // All-zero ACF (silence): no peak.
    assert!(lag_peaks(&[0.0; 64], 3).is_empty());
}

/// The separation is the zero-lag lobe's width: a weaker maximum closer than that to a
/// listed peak is dropped, with or without a tie.
#[test]
fn acf_separation() {
    // Lobe: first minimum at lag 9 → separation 9.
    let mut r: Vec<f32> = (0..500).map(base).collect();
    for (k, v) in r.iter_mut().enumerate().take(10) {
        *v = 1.0 - k as f32 / 9.0 - if k == 9 { 0.1 } else { 0.0 };
    }
    r[100] = 0.6;
    r[105] = 0.6; // 5 apart: dropped (tie → 100 kept, nearer 0)
    r[120] = 0.5; // 20 apart: kept
    let lags: Vec<usize> = lag_peaks(&r, 5).iter().map(|q| q.lag).collect();
    assert_eq!(lags, vec![100, 120]);
}

/// The refined lag of a smooth peak is within 0.01 sample of its true position (U-23).
#[test]
fn acf_refined_lag_of_a_smooth_peak() {
    let true_lag = 123.37f64;
    let r: Vec<f32> = (0..400)
        .map(|k| {
            let k = k as f64;
            let lobe = (-k * k / 8.0).exp();
            let bump = 0.6 * (-(k - true_lag).powi(2) / 50.0).exp();
            (lobe + bump) as f32
        })
        .collect();
    let p = lag_peaks(&r, 1);
    assert_eq!(p[0].lag, 123);
    assert!((p[0].lagf - true_lag).abs() < 0.01, "{}", p[0].lagf);
}

/// CCF: equal levels to 4 decimals go to the lag nearest the fragment (either side); the
/// self-match is never listed.
#[test]
fn ccf_tie_goes_to_the_nearest_side() {
    let at = 500;
    // Self-match 1.0 at 500; equal 0.7 at −100 and +150 → −100 (nearer) first.
    let c = bumps(1000, &[(at, 1.0), (400, 0.7), (650, 0.700_02)]);
    let p = ccf_peaks(&c, at, 3);
    let lags: Vec<i64> = p.iter().map(|q| q.lag as i64 - at as i64).collect();
    assert_eq!(lags, vec![-100, 150], "{p:?}");
    // Mirrored: +100 nearer than −150.
    let c = bumps(1000, &[(at, 1.0), (350, 0.700_02), (600, 0.7)]);
    let lags: Vec<i64> = ccf_peaks(&c, at, 3)
        .iter()
        .map(|q| q.lag as i64 - at as i64)
        .collect();
    assert_eq!(lags, vec![100, -150]);
    // A real level difference wins over the distance.
    let c = bumps(1000, &[(at, 1.0), (400, 0.6), (900, 0.9)]);
    let lags: Vec<i64> = ccf_peaks(&c, at, 3)
        .iter()
        .map(|q| q.lag as i64 - at as i64)
        .collect();
    assert_eq!(lags, vec![400, -100]);
    // Fragment at the very start / end of the record.
    let c = bumps(1000, &[(3, 1.0), (300, 0.5)]);
    let p = ccf_peaks(&c, 3, 3);
    assert_eq!(p.len(), 1);
    assert_eq!(p[0].lag, 300);
    let c = bumps(1000, &[(996, 1.0), (500, 0.5)]);
    let p = ccf_peaks(&c, 996, 3);
    assert_eq!(p.iter().map(|q| q.lag).collect::<Vec<_>>(), vec![500]);
}

/// `n` = 0 asks for no peak (`sa op acf/ccf --peaks 0`): the list is empty, not every peak.
#[test]
fn zero_peaks_requested_gives_none() {
    let r = acf_with(1000, &[(100, 0.5), (200, 0.4), (300, 0.3)]);
    let p = lag_peaks(&r, 0);
    assert!(p.is_empty(), "lag_peaks(r, 0) returned {} peaks", p.len());
    let c = bumps(1000, &[(500, 1.0), (300, 0.5), (700, 0.4)]);
    let p = ccf_peaks(&c, 500, 0);
    assert!(
        p.is_empty(),
        "ccf_peaks(c, at, 0) returned {} peaks",
        p.len()
    );
}
