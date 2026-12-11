//! VMW stage 2 (#14) tester suite, analysis level: [`vmw::raster_view`] (V-10, V-11).
//!
//! * golden: a fax-like periodic image (a bar at a known offset of every line, a marker line
//!   every 100 lines) over 10 min with a fractional-sample line length: the bar stays on its
//!   column from the first to the last row (no drift), a panned view is the same rows of the
//!   full view, an X window is the same columns of a wider raster, an 8-line view continues
//!   each row with the following lines;
//! * merged rows: Mean is the mean of the rows' pixels; Peak keeps a one-sample dip
//!   (negative) and a one-sample pulse of a single row of 600 at full height;
//! * edge cases: empty record, no rows, zero width, TS longer than the record, a negative row
//!   start, a start past the end, bad X windows, NaN / ±Inf blocks, NaN / zero TS, a huge
//!   merge, cancellation in the middle.

use sa_analysis::fsk::vmw::{self, Combine, RasterParams, RasterView};
use std::ops::ControlFlow;

const SR: f64 = 8000.0;

fn go(_: f32) -> ControlFlow<()> {
    ControlFlow::Continue(())
}

fn view(start_s: f64, period_s: f64, rows: usize, width: usize) -> RasterView {
    RasterView::from(RasterParams {
        start_s,
        period_s,
        step: 1,
        rows,
        width,
    })
}

fn rv(x: &[f32], v: &RasterView) -> Vec<f32> {
    vmw::raster_view(x, SR, v, &go).expect("not cancelled")
}

/// Line length of the fax image, samples (fractional on purpose: 0.500046 s).
const P: f64 = 4000.37;
/// Offset of the bar within the line, lines.
const BAR: f64 = 0.3;
/// Bar width, samples.
const BAR_W: f64 = 8.0;
/// Every 100th line has a second bar here (a row feature with a known time).
const MARK: f64 = 0.7;

/// Fax-like image: 0 background, a bar of [`BAR_W`] samples at [`BAR`] of every line, a second
/// bar at [`MARK`] on every 100th line; `secs` long.
fn fax(secs: f64) -> Vec<f32> {
    let n = (secs * SR) as usize;
    (0..n)
        .map(|i| {
            let l = (i as f64 / P).floor();
            let off = i as f64 - l * P;
            let bar = (BAR * P..BAR * P + BAR_W).contains(&off);
            let mark =
                (l as u64).is_multiple_of(100) && (MARK * P..MARK * P + BAR_W).contains(&off);
            if bar || mark { 1.0 } else { 0.0 }
        })
        .collect()
}

/// Centroid (columns, pixel centres at c + 0.5) of the values of row `r` in `lo..hi`.
fn centroid(img: &[f32], w: usize, r: usize, lo: usize, hi: usize) -> f64 {
    let row = &img[r * w..(r + 1) * w];
    let (mut s, mut m) = (0.0f64, 0.0f64);
    for (c, v) in row.iter().enumerate().take(hi).skip(lo) {
        if v.is_finite() {
            s += f64::from(*v) * (c as f64 + 0.5);
            m += f64::from(*v);
        }
    }
    s / m
}

/// Golden (V-10 / V-11): 10 min of a fax image with TS = the exact line length; the bar's
/// column does not drift over 1199 rows; panning to the end gives the same pixels; an X window
/// and an 8-line view are the same samples as the plain view.
#[test]
fn fax_image_stays_aligned_over_10_min() {
    let x = fax(600.0);
    let t = P / SR;
    let lines = (x.len() as f64 / P).floor() as usize; // 1199 full lines
    assert_eq!(lines, 1199);
    let w = 1000;
    let full = rv(&x, &view(0.0, t, lines, w));
    // The bar's centre in each line from the samples themselves (its first sample lies
    // anywhere in [BAR·P, BAR·P + 1) of the line: ±0.5 sample from line to line), in columns
    // of P / 1000 samples; the raster's centroid must follow it with no trend over the rows.
    let bar_centre = |r: usize| -> f64 {
        let s0 = r as f64 * P;
        let lo = (s0 + 0.25 * P) as usize;
        let ones: Vec<usize> = (lo..lo + (0.1 * P) as usize)
            .filter(|&i| x[i] == 1.0)
            .collect();
        assert_eq!(ones.len(), BAR_W as usize, "row {r}");
        let c = ones.iter().sum::<usize>() as f64 / ones.len() as f64;
        (c - s0) / P * w as f64
    };
    let (mut worst, mut sxy, mut sxx, mut sy) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mid = (lines - 1) as f64 / 2.0;
    for r in 0..lines {
        let e = centroid(&full, w, r, 280, 320) - bar_centre(r);
        worst = worst.max(e.abs());
        sy += e;
        sxy += (r as f64 - mid) * e;
        sxx += (r as f64 - mid).powi(2);
    }
    let slope = sxy / sxx; // columns per row
    println!(
        "fax 10 min: bar centroid vs samples worst |error| {worst:.4} col, mean {:.4} col, \
         trend over 1199 rows {:.2e} col ({:.3} µs)",
        sy / lines as f64,
        slope * 1198.0,
        slope * 1198.0 / w as f64 * t * 1e6
    );
    assert!(worst < 0.15, "bar centroid: {worst} columns off");
    assert!(
        (slope * 1198.0).abs() < 0.01,
        "drift {} columns",
        slope * 1198.0
    );
    // The marker line every 100 rows, nowhere else.
    for r in 0..lines {
        let m = full[r * w + 700..r * w + 703]
            .iter()
            .copied()
            .fold(0.0f32, f32::max);
        if r % 100 == 0 {
            assert!(m > 0.6, "row {r}: marker {m}");
        } else {
            assert!(m == 0.0, "row {r}: {m}");
        }
    }
    // Panned to row 1100: the absolute time of its row 0 is 1100·T, same pixels as rows
    // 1100… of the full view.
    let pan = view(1100.0 * t, t, 99, w);
    assert!((pan.row_start(0.0) - 1100.0 * t).abs() < 1e-12);
    assert!((pan.row_start(98.0) - 1198.0 * t).abs() < 1e-12);
    let img = rv(&x, &pan);
    for r in 0..99 {
        for c in 0..w {
            let (a, b) = (img[r * w + c], full[(1100 + r) * w + c]);
            assert!((a - b).abs() < 1e-5, "row {r} col {c}: {a} vs {b}");
        }
    }
    // X window 0.25…0.75 on 500 columns: the same taps as columns 250…749 of the full view.
    let win = RasterView {
        x0: 0.25,
        xspan: 0.5,
        ..view(0.0, t, lines, 500)
    };
    let img = rv(&x, &win);
    for r in (0..lines).step_by(37) {
        for c in 0..500 {
            let (a, b) = (img[r * 500 + c], full[r * w + 250 + c]);
            assert!((a - b).abs() < 1e-5, "window row {r} col {c}: {a} vs {b}");
        }
    }
    // Zoomed far in on the bar (0.299…0.302: 12 samples on 120 columns, 0.1 sample each):
    // the bar's edges at their sample positions in the first and the last row.
    let zin = RasterView {
        x0: 0.299,
        xspan: 0.003,
        ..view(0.0, t, lines, 120)
    };
    let img = rv(&x, &zin);
    for r in [0, 600, lines - 1] {
        // The leading edge: halfway between the last 0 and the first 1 sample of the bar.
        let s0 = r as f64 * P;
        let first = ((s0 + 0.299 * P) as usize..)
            .find(|&i| x[i] == 1.0)
            .unwrap();
        let want = ((first as f64 - 0.5 - s0) / P - 0.299) / 0.003 * 120.0;
        let lead = (0..120).find(|&c| img[r * 120 + c] >= 0.5).unwrap() as f64;
        assert!(
            (lead - want).abs() <= 1.5,
            "row {r}: leading edge {lead} vs {want}"
        );
    }
    // 8 lines wide (V-11 maximum): column 1000·k + c of row r = column c of row r + k.
    let wide = RasterView {
        xspan: 8.0,
        ..view(0.0, t, 50, 8 * w)
    };
    let img = rv(&x, &wide);
    for r in 0..50 {
        for k in 0..8 {
            for c in (0..w).step_by(7) {
                let (a, b) = (img[r * 8 * w + k * w + c], full[(r + k) * w + c]);
                assert!((a - b).abs() < 1e-4, "row {r} line {k} col {c}: {a} vs {b}");
            }
        }
    }
}

/// Merged rows (V-11), taps path: pixel row j with merge m is the mean of the plain view's
/// rows j·m … j·m + m − 1 (every row has the same number of taps); the last pixel row merges
/// only the rows that exist.
#[test]
fn merged_mean_is_the_mean_of_the_rows() {
    let mut rng = sa_gen::Rng::new(21);
    let x: Vec<f32> = (0..200_000)
        .map(|_| (rng.next_u64() >> 40) as f32 / 16_777_216.0 - 0.5)
        .collect();
    let t = 0.0123; // 98.4 samples
    let plain = rv(&x, &view(0.0031, t, 2000, 200));
    for m in [2u32, 3, 7, 16] {
        let rows = 2000 / m as usize;
        let v = RasterView {
            merge: m,
            ..view(0.0031, t, rows, 200)
        };
        let img = rv(&x, &v);
        for j in 0..rows {
            for c in (0..200).step_by(13) {
                let rs: Vec<f32> = (0..m as usize)
                    .map(|i| plain[(j * m as usize + i) * 200 + c])
                    .filter(|v| v.is_finite())
                    .collect();
                if rs.is_empty() {
                    assert!(img[j * 200 + c].is_nan());
                    continue;
                }
                let want = rs.iter().map(|v| f64::from(*v)).sum::<f64>() / rs.len() as f64;
                let got = f64::from(img[j * 200 + c]);
                assert!(
                    (got - want).abs() < 1e-5,
                    "m {m} j {j} c {c}: {got} vs {want}"
                );
            }
        }
    }
}

/// Peak (V-11): a one-sample dip below a positive background is kept as the min (it is
/// farther from the median); a one-sample pulse in one row of 600 merged rows and a 1200-sample
/// column (exact path) is kept at full height; Mean dilutes both.
#[test]
fn peak_keeps_dips_and_single_row_pulses() {
    let mut rng = sa_gen::Rng::new(5);
    let mut x: Vec<f32> = (0..600 * 8000)
        .map(|_| 0.5 + ((rng.next_u64() >> 40) as f32 / 16_777_216.0 - 0.5) * 0.1)
        .collect();
    // A dip in row 417 (TS 1 s), 6123 samples in; a pulse in row 88, 100 samples in.
    let dip = 417 * 8000 + 6123;
    let pulse = 88 * 8000 + 100;
    x[dip] = -1.0;
    x[pulse] = 3.0;
    // 600 rows in one pixel row, 1 s on 200 columns... and also 2 pixel rows of 300.
    for (merge, rows) in [(600u32, 1usize), (300, 2), (25, 24)] {
        for width in [200usize, 7] {
            let v = RasterView {
                merge,
                combine: Combine::Peak,
                ..view(0.0, 1.0, rows, width)
            };
            let img = rv(&x, &v);
            let spp = 8000.0 / width as f64;
            let at = |s: usize| {
                let (r, o) = (s / 8000, (s % 8000) as f64);
                (r / merge as usize) * width + (o / spp) as usize
            };
            assert_eq!(img[at(dip)], -1.0, "dip: merge {merge}, width {width}");
            assert_eq!(img[at(pulse)], 3.0, "pulse: merge {merge}, width {width}");
            // Every other pixel is the background's max (0.55 at most), none below 0.4.
            for (i, v) in img.iter().enumerate() {
                if i != at(dip) && i != at(pulse) {
                    assert!((0.44..=0.551).contains(v), "pixel {i}: {v}");
                }
            }
            let mean = rv(
                &x,
                &RasterView {
                    combine: Combine::Mean,
                    ..v
                },
            );
            assert!(mean[at(dip)] > 0.4 && mean[at(pulse)] < 0.6, "Mean dilutes");
        }
    }
}

/// Edge cases: nothing panics, the image has `rows × max(width, 1)` pixels and NaN exactly
/// where no sample is covered.
#[test]
fn edge_cases() {
    let x: Vec<f32> = (0..8000).map(|i| (i % 100) as f32 / 100.0 + 1.0).collect(); // 1 s
    // Empty record; no rows; zero width.
    assert!(rv(&[], &view(0.0, 0.1, 4, 64)).iter().all(|v| v.is_nan()));
    assert!(rv(&x, &view(0.0, 0.1, 0, 64)).is_empty());
    assert_eq!(rv(&x, &view(0.0, 0.1, 3, 0)).len(), 3);
    // TS = 2 s, twice the record: row 0 is half data, half NaN; rows 1, 2 NaN.
    let img = rv(&x, &view(0.0, 2.0, 3, 100));
    assert!(img[..49].iter().all(|v| v.is_finite()), "{:?}", &img[..50]);
    assert!(img[51..].iter().all(|v| v.is_nan()));
    // A record shorter than one row zoomed out over 8 lines and merged: one finite region.
    let v = RasterView {
        xspan: 8.0,
        merge: 4,
        ..view(0.0, 2.0, 2, 64)
    };
    let img = rv(&x, &v);
    assert!(img[..3].iter().all(|v| v.is_finite()) && img[5..].iter().all(|v| v.is_nan()));
    // Negative start (row 0 half a line before the record): its first half NaN, its second
    // half the first samples (1.00 …).
    let img = rv(&x, &view(-0.05, 0.1, 2, 100));
    assert!(img[..49].iter().all(|v| v.is_nan()), "{:?}", &img[..52]);
    assert!(img[50..100].iter().all(|v| v.is_finite()));
    assert!(
        (img[50] - 1.04).abs() < 1e-3,
        "mean of the first 8 samples: {}",
        img[50]
    );
    // Start past the end; a row starting two samples before the end (one sample per column,
    // taps at the centres: the first column only).
    assert!(rv(&x, &view(5.0, 0.1, 2, 50)).iter().all(|v| v.is_nan()));
    let img = rv(&x, &view(7998.0 / SR, 0.1, 1, 800));
    assert!(
        img[0].is_finite() && img[1..].iter().all(|v| v.is_nan()),
        "{:?}",
        &img[..3]
    );
    // Bad X windows fall back to 0…TS.
    let plain = rv(&x, &view(0.0, 0.1, 5, 80));
    for (x0, xspan) in [(f64::NAN, 1.0), (0.0, f64::NAN), (0.0, -1.0), (0.0, 0.0)] {
        let v = RasterView {
            x0,
            xspan,
            ..view(0.0, 0.1, 5, 80)
        };
        let img = rv(&x, &v);
        let same = img
            .iter()
            .zip(&plain)
            .all(|(a, b)| a == b || a.is_nan() && b.is_nan());
        assert!(same, "x0 {x0} xspan {xspan}");
    }
    // A NaN / zero / infinite TS: no panic, the right size.
    for t in [f64::NAN, 0.0, f64::INFINITY, -0.1] {
        let img = rv(&x, &view(0.0, t, 3, 16));
        assert_eq!(img.len(), 48, "TS {t}");
    }
    // A huge merge (the whole record many times over): the first pixel row is the mean of
    // the record per column, the rest NaN.
    let v = RasterView {
        merge: 1_000_000,
        ..view(0.0, 0.01, 2, 10)
    };
    let img = rv(&x, &v);
    assert!(img[..10].iter().all(|v| v.is_finite()) && img[10..].iter().all(|v| v.is_nan()));
}

/// NaN / ±Inf blocks: rows of non-finite samples are NaN pixels (not 0, not Inf); merged with
/// good rows, Mean and Peak use the good samples only.
#[test]
fn non_finite_blocks() {
    let mut x = vec![0.25f32; 80_000]; // 10 s
    for v in &mut x[8000..16_000] {
        *v = f32::NAN; // rows 10…19 of a 0.1-s line
    }
    for v in &mut x[24_000..32_000] {
        *v = f32::INFINITY; // rows 30…39
    }
    for v in &mut x[40_000..40_800] {
        *v = f32::NEG_INFINITY; // row 50
    }
    // Plain view, taps (spp 4) and exact (spp 80) paths.
    for w in [200usize, 10] {
        let img = rv(&x, &view(0.0, 0.1, 100, w));
        for r in 0..100 {
            let row = &img[r * w..(r + 1) * w];
            let bad = (10..20).contains(&r) || (30..40).contains(&r) || r == 50;
            if bad {
                // Columns at the block's edges may interpolate a good sample: inner ones NaN.
                assert!(
                    row[1..w - 1].iter().all(|v| v.is_nan()),
                    "row {r} w {w}: {row:?}"
                );
            } else if r != 9 && r != 29 && r != 49 && r != 20 && r != 40 && r != 51 {
                assert!(row.iter().all(|v| *v == 0.25), "row {r} w {w}: {row:?}");
            }
            assert!(
                row.iter().all(|v| v.is_nan() || v.is_finite()),
                "no Inf: row {r}"
            );
        }
        // Merged 10 rows per pixel row: rows 10…19 all NaN → NaN; 30…39 → NaN; 50…59 has
        // one bad row → 0.25.
        for combine in [Combine::Mean, Combine::Peak] {
            let v = RasterView {
                merge: 10,
                combine,
                ..view(0.0, 0.1, 10, w)
            };
            let img = rv(&x, &v);
            for j in 0..10 {
                let row = &img[j * w..(j + 1) * w];
                if j == 1 || j == 3 {
                    assert!(
                        row[1..w - 1].iter().all(|v| v.is_nan()),
                        "{combine:?} j {j}"
                    );
                } else {
                    assert!(row.iter().all(|v| *v == 0.25), "{combine:?} j {j}: {row:?}");
                }
            }
        }
    }
}

/// Cancellation (V-11 stale jobs): a progress callback that breaks half-way stops the job
/// (`None`); one that never breaks returns the image; progress reaches 1.
#[test]
fn cancel_in_the_middle() {
    let x = fax(60.0);
    let v = RasterView {
        merge: 2,
        ..view(0.0, P / SR, 60, 500)
    };
    let half = |p: f32| {
        if p >= 0.5 {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    };
    assert!(vmw::raster_view(&x, SR, &v, &half).is_none());
    let last = std::sync::Mutex::new(0.0f32);
    let track = |p: f32| {
        let mut l = last.lock().unwrap();
        *l = l.max(p);
        ControlFlow::Continue(())
    };
    assert!(vmw::raster_view(&x, SR, &v, &track).is_some());
    assert!((*last.lock().unwrap() - 1.0).abs() < 1e-6);
}
