//! GitHub #44 (P-30, P-36): the upper graph's spectra sit on the noise floor at the bottom
//! and the gain bar stretches them upwards ([`GraphScale`]).

use super::*;

/// A noise floor around −60 dB (ripple ±1 dB), a deep null and a line at −10 dB.
fn spectrum() -> Vec<f32> {
    let mut v: Vec<f32> = (0..1000)
        .map(|i| -60.0 + ((i * 7) % 3) as f32 - 1.0)
        .collect();
    v[100] = -140.0; // deep null
    v[500] = -10.0; // the line
    v
}

const TOP: f32 = 100.0;
const BOTTOM: f32 = 300.0;

#[test]
fn floor_at_the_bottom_and_max_below_the_top_at_default() {
    let s = GraphScale::new(&spectrum(), SP_SCALE_DEFAULT);
    // The floor is the noise (not the null).
    assert!((-62.0..=-59.0).contains(&s.floor), "floor {}", s.floor);
    let y_floor = s.y(s.floor, TOP, BOTTOM);
    assert!((BOTTOM - y_floor - GraphScale::BOTTOM_PX).abs() < 1e-3);
    // The null clamps to the floor's y, not below the plot.
    assert_eq!(s.y(-140.0, TOP, BOTTOM), y_floor);
    // The line at 85 % of the height.
    assert!((s.frac(-10.0) - GraphScale::TOP_FRAC).abs() < 1e-4);
    let y_line = s.y(-10.0, TOP, BOTTOM);
    assert!(y_line > TOP + 10.0 && y_line < TOP + 0.3 * (BOTTOM - TOP));
}

#[test]
fn gain_stretches_upwards_monotonically_and_clips_at_top() {
    let db = spectrum();
    let mut last_line = f32::INFINITY;
    let mut last_noise = f32::INFINITY;
    // Thumb from the bottom (smallest gain) to the top (largest gain).
    for i in (0..=18).rev() {
        let pos = SP_SCALE_MAX * f64::from(i) / 18.0;
        let s = GraphScale::new(&db, pos);
        let (yl, yn) = (s.y(-10.0, TOP, BOTTOM), s.y(-58.0, TOP, BOTTOM));
        assert!(yl <= last_line && yn <= last_noise, "pos {pos}");
        // The baseline does not move with the gain.
        assert!((s.y(s.floor, TOP, BOTTOM) - (BOTTOM - GraphScale::BOTTOM_PX)).abs() < 1e-3);
        last_line = yl;
        last_noise = yn;
    }
    // Largest gain: the line is clipped at the top margin, not drawn above the plot.
    let s = GraphScale::new(&db, 0.0);
    assert_eq!(s.frac(-10.0), 1.0);
    assert!((s.y(-10.0, TOP, BOTTOM) - (TOP + GraphScale::TOP_PX)).abs() < 1e-3);
    assert_eq!(s.y(1e6, TOP, BOTTOM), s.y(-10.0, TOP, BOTTOM));
    // Smallest gain: the line is low but above the floor.
    let s = GraphScale::new(&db, SP_SCALE_MAX);
    assert!(s.frac(-10.0) > 0.15 && s.frac(-10.0) < 0.3);
}

#[test]
fn non_finite_bins_are_ignored() {
    let mut db = spectrum();
    let clean = GraphScale::new(&db, SP_SCALE_DEFAULT);
    db.extend([f32::NAN, f32::NEG_INFINITY, f32::INFINITY, f32::NAN]);
    let s = GraphScale::new(&db, SP_SCALE_DEFAULT);
    assert!(s.span.is_finite() && s.floor.is_finite());
    assert!((s.floor - clean.floor).abs() < 1.5);
    assert!((s.span - clean.span).abs() < 1e-3);
    assert_eq!(s.frac(f32::NAN), 0.0);
    assert_eq!(s.frac(f32::NEG_INFINITY), 0.0);
    // Only non-finite values, or none: a finite default.
    for v in [vec![f32::NAN, f32::NEG_INFINITY], Vec::new()] {
        let s = GraphScale::new(&v, SP_SCALE_DEFAULT);
        assert!(s.span.is_finite() && s.span > 0.0 && s.floor.is_finite());
    }
    // A damaged position falls back to the default gain.
    assert_eq!(GraphScale::new(&spectrum(), f64::NAN), clean);
}

#[test]
fn flat_spectrum_does_not_divide_by_zero() {
    let db = vec![-42.0f32; 256];
    for pos in [0.0, SP_SCALE_DEFAULT, SP_SCALE_MAX] {
        let s = GraphScale::new(&db, pos);
        assert!(s.span.is_finite() && s.span > 0.0);
        assert_eq!(s.floor, -42.0);
        let y = s.y(-42.0, TOP, BOTTOM);
        assert!((y - (BOTTOM - GraphScale::BOTTOM_PX)).abs() < 1e-3);
    }
    // A single bin, and a degenerate plot rect.
    let s = GraphScale::new(&[-3.0], SP_SCALE_DEFAULT);
    assert!(s.y(-3.0, 10.0, 10.0).is_finite());
}

#[test]
fn weak_line_and_plain_noise_stay_low_at_default() {
    // A line 10 dB over a −60 dB floor: half of the 20 dB minimum span, 0.425 of the height.
    let mut db = vec![-60.0f32; 1000];
    db[400] = -50.0;
    let s = GraphScale::new(&db, SP_SCALE_DEFAULT);
    assert_eq!(s.floor, -60.0);
    assert!((s.frac(-50.0) - 0.5 * GraphScale::TOP_FRAC).abs() < 1e-4);
    // Noise ±3 dB around −60: the median at the bottom, the peaks under a third.
    let db: Vec<f32> = (0..1000)
        .map(|i| -60.0 + ((i * 37) % 7) as f32 - 3.0)
        .collect();
    let s = GraphScale::new(&db, SP_SCALE_DEFAULT);
    assert!((s.floor + 60.0).abs() <= 1.0, "floor {}", s.floor);
    assert!(s.frac(-57.0) < 0.2);
    // The median: half of the noise clamps to the baseline.
    let at_base = db.iter().filter(|&&v| s.frac(v) == 0.0).count();
    assert!(at_base >= 500, "{at_base} at the baseline");
}
