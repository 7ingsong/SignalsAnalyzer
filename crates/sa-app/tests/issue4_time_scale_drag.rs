//! QA of GitHub issue #4 (SA 6.2.6.7 sonogram), app part without a window:
//!
//! * SA's time scale (S-1, S-2): one FFT column per point, `span = width · hop / sr`
//!   (`sonogram_view::fit_span`, mirrored here), applied with `ViewState::set_time_scale` for
//!   SizeFFT 64…16384, Shear Size…Size/64, sample rates 8 kHz…100 MHz, plot widths, short
//!   files (shorter than the window: shown from the left edge), hops so small that the span
//!   would be below the 16-sample minimum, a later Shear change (the zoom-out limit follows),
//!   resizing (seconds per point kept).
//! * Left-drag rectangle thresholds (`markers::Drag::with_scale`): an axis is set only when
//!   the pointer moved more than `max(12 pt, 0.15 × the other axis)` along it — checked on a
//!   grid of motions, in all four directions, with I/Q (negative) frequencies.
//!
//! `sa-app` is a binary crate, so the modules are included by path.

#[allow(dead_code, missing_debug_implementations)]
#[path = "../src/view_state.rs"]
mod view_state;

#[allow(dead_code, missing_debug_implementations)]
#[path = "../src/markers.rs"]
mod markers;

use markers::{Button, Drag, MIN_RECT_PX, Mods, RECT_RATIO, Zone, begin, update};
use sa_core::Selection;
use view_state::ViewState;

/// `sonogram_view::fit_span` (private): one FFT column per point.
fn fit_span(plot_w: f32, hop: usize, sr: f64) -> f64 {
    f64::from(plot_w.max(1.0)) * hop.max(1) as f64 / if sr > 0.0 { sr } else { 1.0 }
}

const SHEARS: [usize; 7] = [1, 2, 4, 8, 16, 32, 64];

/// On open (t0 = 0): the span is exactly one hop per point whenever that is between the
/// 16-sample minimum and the signal (or longer: then the signal starts at the left edge and the
/// rest of the window has no data); never NaN, never past the limits.
#[test]
fn open_shows_one_fft_column_per_point() {
    let mut checked = 0;
    for sr in [8000.0f64, 44_100.0, 2.4e6, 100e6] {
        for dur_samples in [1usize, 10, 1000, 100_000, 10_000_000] {
            let dur = dur_samples as f64 / sr;
            for w in [1600.0f32, 801.0, 37.0, 4.0] {
                let mut n = 64usize;
                while n <= 16384 {
                    for k in SHEARS {
                        let hop = (n / k).max(1);
                        let mut v = ViewState::new(dur, sr, (0.0, sr / 2.0));
                        let span = fit_span(w, hop, sr);
                        v.set_time_scale(0.0, span);
                        let got = v.span_t();
                        let ctx = format!("sr {sr} len {dur_samples} w {w} N {n} hop {hop}");
                        assert!(v.r.t0.is_finite() && v.r.t1.is_finite(), "{ctx}");
                        let min = 16.0 / sr;
                        let want = span.max(min);
                        assert!(
                            (got - want).abs() <= 1e-9 * want,
                            "{ctx}: span {got} vs {want}"
                        );
                        if span >= min {
                            // Exactly one column (hop samples) per point.
                            let cols_per_pt = got * sr / hop as f64 / f64::from(w);
                            assert!((cols_per_pt - 1.0).abs() < 1e-9, "{ctx}: {cols_per_pt}");
                        }
                        // Opened at the start of the file.
                        assert!(
                            v.r.t0.abs() < 1e-12 || v.r.t0 < 0.0 && got <= v.duration() * 1.5,
                            "{ctx}: t0 {}",
                            v.r.t0
                        );
                        if got > 1.5 * v.duration() {
                            assert_eq!(v.r.t0, 0.0, "{ctx}: short signal not at the left edge");
                        }
                        checked += 1;
                    }
                    n *= 2;
                }
            }
        }
    }
    assert!(checked > 5000);
}

/// A hop below one sample per point (narrow plot at Shear Size/64 of SizeFFT 64): the span
/// would be below the 16-sample minimum, so it is clamped (≥ 1 point per column).
#[test]
fn span_below_the_minimum_is_clamped() {
    let sr = 48_000.0;
    let mut v = ViewState::new(1.0, sr, (0.0, sr / 2.0));
    v.set_time_scale(0.0, fit_span(8.0, 1, sr));
    assert!((v.span_t() - 16.0 / sr).abs() < 1e-15, "{}", v.span_t());
    assert_eq!(v.r.t0, 0.0);
}

/// Shear changes keep the left edge; the zoom-out limit follows SA's scale only while it is
/// larger than 1.5 × the duration; a resize keeps the seconds per point.
#[test]
fn shear_change_keeps_left_edge_and_resize_keeps_scale() {
    let sr = 8000.0;
    let mut v = ViewState::new(10.0, sr, (0.0, 4000.0)); // 10 s
    // N 1024, Shear Size on 1000 pt: 128 s ≫ 10 s → whole signal from 0.
    v.set_time_scale(0.0, fit_span(1000.0, 1024, sr));
    assert_eq!((v.r.t0, v.r.t1), (0.0, 128.0));
    // Zoom out further is not possible; zoom in is.
    v.zoom_time(0.5, 0.0);
    assert!((v.span_t() - 128.0).abs() < 1e-9, "{}", v.span_t());
    v.zoom_time(4.0, 0.0);
    assert!((v.span_t() - 32.0).abs() < 1e-9);
    // Shear Size/64 (hop 16): 2 s from the current left edge.
    v.set_t0(0.0);
    v.set_time_scale(3.0, fit_span(1000.0, 16, sr));
    assert_eq!((v.r.t0, v.r.t1), (3.0, 5.0));
    // Now the zoom-out limit is back to 1.5 × duration (15 s), not 128 s.
    v.zoom_time(1e-6, 4.0);
    assert!(v.span_t() <= 15.0 + 1e-9, "{}", v.span_t());
    // Resize 1000 → 1500 pt with the same seconds per point (as SonogramView::time_scale).
    v.set_time_scale(3.0, fit_span(1000.0, 16, sr));
    let span = v.span_t() * 1500.0 / 1000.0;
    v.set_time_scale(v.r.t0, span);
    assert!((v.span_t() - 3.0).abs() < 1e-12);
    assert_eq!(v.r.t0, 3.0);
    // Keeping the left edge near the end clamps like a pan (≤ 1/4 window past the end).
    v.set_time_scale(9.9, 2.0);
    assert!(v.r.t1 <= 10.0 + 0.25 * 2.0 + 1e-12, "{:?}", v.r);
    // Invalid inputs are ignored.
    let before = v.r;
    v.set_time_scale(f64::NAN, 1.0);
    v.set_time_scale(0.0, f64::INFINITY);
    v.set_time_scale(0.0, -1.0);
    assert_eq!(v.r, before);
}

/// Very short files: 1, 10 and 15 samples (below the 16-sample minimum view) at 8 kHz and
/// 100 MHz: finite view from 0, panning stays at 0 while the window is wider than the signal.
#[test]
fn very_short_files() {
    for sr in [8000.0f64, 100e6] {
        for len in [1usize, 10, 15, 16, 17] {
            let mut v = ViewState::new(len as f64 / sr, sr, (0.0, sr / 2.0));
            v.set_time_scale(0.0, fit_span(1600.0, 1024, sr));
            assert_eq!(v.r.t0, 0.0, "sr {sr} len {len}");
            assert!((v.span_t() - 1600.0 * 1024.0 / sr).abs() < 1e-9 * v.span_t());
            v.pan_time(1.0);
            assert_eq!(v.r.t0, 0.0, "sr {sr} len {len}: pan moved a short signal");
            v.set_t0(5.0);
            assert_eq!(v.r.t0, 0.0);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Drag rectangle thresholds
// ---------------------------------------------------------------------------------------------

fn expected(dx: f64, dy: f64) -> (bool, bool) {
    let min = f64::from(MIN_RECT_PX);
    (dx > min.max(RECT_RATIO * dy), dy > min.max(RECT_RATIO * dx))
}

#[test]
fn drag_threshold_grid() {
    assert_eq!(MIN_RECT_PX, 12.0);
    assert_eq!(RECT_RATIO, 0.15);
    let old = Selection::default()
        .with_time(100_000, 120_000)
        .with_freq(-700.0, -300.0);
    let m = Mods::default();
    // 50 samples and 4 Hz per point; press at sample 500 000, −1000 Hz.
    let (ps, pf) = (1.0 / 50.0, 1.0 / 4.0);
    let (s0, f0) = (500_000usize, -1000.0f64);
    let d = begin(&old, Zone::Plot, None, Button::Primary, m, s0, f0).with_scale(ps, pf);
    assert!(matches!(d, Drag::Rect { .. }));
    let mut n = 0;
    for dx in [
        0.0f64, 5.0, 11.9, 12.0, 12.1, 13.0, 15.0, 30.0, 80.0, 100.0, 300.0, 1000.0,
    ] {
        for dy in [
            0.0f64, 1.0, 11.0, 12.5, 14.0, 20.0, 45.0, 80.0, 100.0, 300.0, 1000.0,
        ] {
            for (sx, sy) in [(1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)] {
                let s = (s0 as f64 + sx * dx / ps).round() as usize;
                let f = f0 + sy * dy / pf;
                let r = update(d, old, s, f);
                // Exact motions as the state machine sees them (sample rounding).
                let (rx, ry) = ((s.abs_diff(s0) as f64) * ps, (f - f0).abs() * pf);
                let (set_t, set_f) = expected(rx, ry);
                let ctx = format!("dx {dx} dy {dy} dir ({sx},{sy})");
                let want_t = if set_t {
                    Some((s0.min(s), s0.max(s)))
                } else {
                    old.time
                };
                assert_eq!(r.time, want_t, "{ctx}");
                if set_f {
                    let (a, b) = r.freq.expect("H set");
                    assert!(
                        (a - f0.min(f)).abs() < 1e-9 && (b - f0.max(f)).abs() < 1e-9,
                        "{ctx}"
                    );
                } else {
                    assert_eq!(r.freq, old.freq, "{ctx}");
                }
                n += 1;
            }
        }
    }
    assert!(n > 500);
    // Plain diagonal drag: both axes in one motion.
    let r = update(d, old, s0 + 100 * 50, f0 + 100.0 * 4.0);
    assert_eq!(r.time, Some((s0, s0 + 5000)));
    assert_eq!(r.freq, Some((f0, f0 + 400.0)));
    // Without a scale (unit tests / no plot) any motion counts.
    let raw = begin(&old, Zone::Plot, None, Button::Primary, m, s0, f0);
    let r = update(raw, old, s0 + 1, f0);
    assert_eq!((r.time, r.freq), (Some((s0, s0 + 1)), old.freq));
    // Cmd-drag is the same rectangle; Shift-drag / right-drag: only H whatever the motion.
    let cmd = Mods { command: true, ..m };
    let dc = begin(&old, Zone::Plot, None, Button::Primary, cmd, s0, f0).with_scale(ps, pf);
    assert_eq!(update(dc, old, s0 + 5, f0 + 400.0).time, old.time);
    let shift = Mods { shift: true, ..m };
    let dh = begin(&old, Zone::Plot, None, Button::Primary, shift, s0, f0).with_scale(ps, pf);
    let r = update(dh, old, s0 + 100_000, f0 + 0.5);
    assert_eq!((r.time, r.freq), (old.time, Some((f0, f0 + 0.5))));
}
