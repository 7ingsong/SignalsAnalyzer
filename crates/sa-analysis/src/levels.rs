//! Automatic display level of the sonogram (S-3, S-6): a reference ("Top") level computed
//! from the visible tiles, so that weak SDR recordings (signals at −60…−100 dBFS) are not
//! drawn black with the fixed 0 dBFS top.
//!
//! Algorithm ([`level_stats`] + [`auto_top_db`]):
//! 1. take the dB values of the visible part (time × frequency) of the visible tiles,
//!    uniformly sub-sampled to at most [`MAX_SAMPLES`] values (O(visible) with a fixed cost);
//! 2. robust statistics: the median (≈ noise floor of the view) and the 99.5th percentile
//!    (strong lines / bursts; ignores a handful of very strong pixels). Digital silence
//!    (values at or below [`SILENCE_DB`], the STFT floor of exact zeros is −300 dB) is left
//!    out unless the whole view is silent, so leading / trailing zeros do not drag the level
//!    down;
//! 3. `top = p99.5 + HEADROOM_DB`, clamped to `[median + MIN_ABOVE_FLOOR_DB,
//!    median + Image − FLOOR_MARGIN_DB]` (with a narrow Image, < 41 dB, the upper bound
//!    wins: the floor stays visible). The bottom of the palette is `top − Image`
//!    (Image default 50 dB), so the noise floor always lands in the lower part of the palette
//!    (never black, never bright) and the signals in the upper part; a single very strong
//!    carrier (60–90 dB above the floor in 16-bit SDR recordings) saturates instead of
//!    pushing everything else to black.
//! 4. **Band-limited pictures** (the result of Filter, function 8, or a band edge in view):
//!    when the strong part — values within [`STRONG_SPAN_DB`] of p99.5 — covers at least
//!    [`BAND_SHARE`] of the view, it is a band, not a carrier, and the median is the stop band
//!    (often 80–100 dB down). The upper clamp is then not applied: `top = max(p99.5 +
//!    HEADROOM_DB, lower bound)`, so the pass band keeps its texture (SA) instead of being
//!    solid saturated red over a dark stop band. A pass band narrower than ≈ 4 % of the view
//!    is treated like a carrier; zooming in on it makes it the strong part.
//!
//! The UI recomputes it only when the view (range / parameters) changed and the tiles of the
//! new view are complete, with a hysteresis of [`HYSTERESIS_DB`], so the picture does not
//! flicker while panning or while tiles arrive.

use std::sync::Arc;

use crate::sonogram::Tile;

/// At most this many values are examined.
pub const MAX_SAMPLES: usize = 1 << 18;
/// Headroom above the high percentile (dB).
pub const HEADROOM_DB: f32 = 5.0;
/// The top level is at least this far above the median (dB): noise-only views stay dark-ish.
pub const MIN_ABOVE_FLOOR_DB: f32 = 35.0;
/// The noise floor (median) stays at least this far above the bottom of the palette (dB).
pub const FLOOR_MARGIN_DB: f32 = 6.0;
/// Changes smaller than this are ignored (dB).
pub const HYSTERESIS_DB: f32 = 1.5;
/// High percentile used as the signal reference.
pub const HIGH_PERCENTILE: f64 = 0.995;
/// The strong part of a view: values within this of the high percentile (dB).
pub const STRONG_SPAN_DB: f32 = 20.0;
/// Share of the view the strong part must cover to count as a band rather than a carrier.
pub const BAND_SHARE: f32 = 0.04;
/// Values at or below this (dB) are digital silence and do not count (unless everything is).
pub const SILENCE_DB: f32 = -240.0;

/// Level statistics of the visible part of a sonogram.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LevelStats {
    /// Median (dB) — the noise floor of the view.
    pub median_db: f32,
    /// [`HIGH_PERCENTILE`] (dB).
    pub high_db: f32,
    /// Maximum (dB).
    pub max_db: f32,
    /// Values examined.
    pub samples: usize,
    /// Share (0…1) of the values within [`STRONG_SPAN_DB`] of `high_db` (the strong part).
    pub strong_share: f32,
}

/// Visible index range `[a, b)` of `n` cells starting at `x0` with width `dx`, clipped to
/// `[lo, hi]`.
fn cell_range(x0: f64, dx: f64, n: usize, lo: f64, hi: f64) -> (usize, usize) {
    if dx.is_nan() || dx <= 0.0 || n == 0 || hi.is_nan() || lo.is_nan() || hi <= lo {
        return (0, 0);
    }
    let a = ((lo - x0) / dx).floor().max(0.0);
    let b = ((hi - x0) / dx).ceil().max(0.0);
    let a = (a as usize).min(n);
    let b = (b as usize).min(n);
    (a, b.max(a))
}

/// Statistics of the tiles' values inside `[t0, t1] × [f_lo, f_hi]`; `None` if no finite
/// value is visible.
pub fn level_stats(
    tiles: &[Arc<Tile>],
    t0: f64,
    t1: f64,
    f_lo: f64,
    f_hi: f64,
) -> Option<LevelStats> {
    // Visible column / bin ranges per tile.
    let ranges: Vec<((usize, usize), (usize, usize))> = tiles
        .iter()
        .map(|t| {
            let (ts, te) = t.time_range();
            let cols = if te > ts {
                let (a, b) = cell_range(t.t_start, t.col_dt, t.cols, t0.max(ts), t1.min(te));
                (a, b)
            } else {
                (0, 0)
            };
            let bins = cell_range(t.f0 - t.df / 2.0, t.df, t.bins, f_lo, f_hi);
            (cols, bins)
        })
        .collect();
    let total: usize = ranges
        .iter()
        .map(|((a, b), (c, d))| (b - a) * (d - c))
        .sum();
    if total == 0 {
        return None;
    }
    let stride = total.div_ceil(MAX_SAMPLES).max(1);
    let mut vals = Vec::with_capacity(total.min(MAX_SAMPLES) + 1);
    let mut k = 0usize;
    for (t, ((c0, c1), (b0, b1))) in tiles.iter().zip(&ranges) {
        for c in *c0..*c1 {
            let row = &t.data[c * t.bins..(c + 1) * t.bins];
            // Skip to the next sampled index inside this row.
            let n = b1 - b0;
            let mut i = (stride - k % stride) % stride;
            while i < n {
                let v = row[b0 + i];
                if v.is_finite() {
                    vals.push(v);
                }
                i += stride;
            }
            k += n;
        }
    }
    stats_of(vals)
}

/// Statistics of a whole sonogram given as plain dB values (e.g. the CLI's rendered
/// columns, `sa sonogram`): the same sub-sampling and statistics as [`level_stats`], so the
/// CLI and the app pick the same automatic level. `None` if no value is finite.
pub fn level_stats_values(data: &[f32]) -> Option<LevelStats> {
    let stride = data.len().div_ceil(MAX_SAMPLES).max(1);
    let vals: Vec<f32> = data
        .iter()
        .step_by(stride)
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    stats_of(vals)
}

/// Automatic Top level (dB) of a whole sonogram of dB values (see [`level_stats_values`],
/// [`auto_top_db`]); `None` if no value is finite.
pub fn auto_top_db_values(data: &[f32], image_db: f32) -> Option<f32> {
    level_stats_values(data).map(|s| auto_top_db(&s, image_db))
}

/// Median / high percentile / maximum of finite dB values (digital silence left out unless
/// everything is silent).
fn stats_of(mut vals: Vec<f32>) -> Option<LevelStats> {
    if vals.is_empty() {
        return None;
    }
    if vals.iter().any(|&v| v > SILENCE_DB) {
        vals.retain(|&v| v > SILENCE_DB);
    }
    let n = vals.len();
    let pick = |vals: &mut [f32], q: f64| -> f32 {
        let i = ((q * (n - 1) as f64).round() as usize).min(n - 1);
        *vals.select_nth_unstable_by(i, f32::total_cmp).1
    };
    let median_db = pick(&mut vals, 0.5);
    let high_db = pick(&mut vals, HIGH_PERCENTILE);
    let max_db = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let strong = vals
        .iter()
        .filter(|&&v| v >= high_db - STRONG_SPAN_DB)
        .count();
    Some(LevelStats {
        strong_share: strong as f32 / n as f32,
        median_db,
        high_db,
        max_db,
        samples: n,
    })
}

/// Reference ("Top") level for the statistics, see the module docs.
/// `image_db` is the dynamic range of the palette (Image).
pub fn auto_top_db(s: &LevelStats, image_db: f32) -> f32 {
    // Upper bound: the floor FLOOR_MARGIN_DB above the bottom of the palette. The lower bound
    // gives way to it when Image is narrow, so the floor is never drawn black.
    let hi = s.median_db + image_db.max(FLOOR_MARGIN_DB + 1.0) - FLOOR_MARGIN_DB;
    let lo = (s.median_db + MIN_ABOVE_FLOOR_DB).min(hi);
    if s.strong_share >= BAND_SHARE {
        // A band (step 4): no upper clamp from a stop-band median.
        (s.high_db + HEADROOM_DB).max(lo)
    } else {
        (s.high_db + HEADROOM_DB).clamp(lo, hi)
    }
}

/// Apply hysteresis: the new top if it differs from `current` by at least [`HYSTERESIS_DB`].
pub fn with_hysteresis(current: Option<f32>, new: f32) -> f32 {
    match current {
        Some(c) if (c - new).abs() < HYSTERESIS_DB => c,
        _ => new,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sonogram::TileKey;

    fn tile(cols: usize, bins: usize, f: impl Fn(usize, usize) -> f32) -> Arc<Tile> {
        let mut data = Vec::with_capacity(cols * bins);
        for c in 0..cols {
            for k in 0..bins {
                data.push(f(c, k));
            }
        }
        Arc::new(Tile {
            key: TileKey {
                generation: 0,
                level: 0,
                blevel: 0,
                index: 0,
                band: 0,
            },
            first_col: 0,
            pool: 1,
            cols,
            bins,
            bin_pool: 1,
            bin0: 0,
            t_start: 0.0,
            t_end: cols as f64,
            col_dt: 1.0,
            f0: 0.0,
            df: 1.0,
            peaks: vec![0.0; cols],
            data,
        })
    }

    #[test]
    fn noise_with_a_line() {
        // Noise floor −100 dB, a line at bin 10 at −60 dB (1 % of the bins).
        let t = tile(200, 100, |c, k| {
            if k == 10 {
                -60.0
            } else {
                -100.0 + ((c * 7 + k * 13) % 5) as f32
            }
        });
        let s = level_stats(&[t], 0.0, 200.0, -0.5, 99.5).unwrap();
        assert!((s.median_db - -98.0).abs() <= 2.0, "{s:?}");
        assert_eq!(s.max_db, -60.0);
        assert_eq!(s.high_db, -60.0);
        let top = auto_top_db(&s, 50.0);
        assert!((top - -55.0).abs() < 1e-3, "{top}");
        // With Image 50 dB the floor sits ≈ 5–7 dB above the bottom.
        assert!(s.median_db > top - 50.0);
    }

    #[test]
    fn noise_only_view_keeps_floor_low() {
        let t = tile(100, 100, |c, k| -90.0 + ((c + k) % 3) as f32);
        let s = level_stats(&[t], 0.0, 100.0, -0.5, 99.5).unwrap();
        let top = auto_top_db(&s, 50.0);
        // The noise floor stays 35 dB below the top (lower half of a 50 dB palette).
        assert!(
            (top - (s.median_db + MIN_ABOVE_FLOOR_DB)).abs() < 1e-3,
            "{top} {s:?}"
        );
    }

    #[test]
    fn strong_carrier_saturates_instead_of_blacking_out() {
        // Floor −100 dB, a carrier at −10 dB on 2 % of the bins.
        let t = tile(100, 100, |_, k| if k < 2 { -10.0 } else { -100.0 });
        let s = level_stats(&[t], 0.0, 100.0, -0.5, 99.5).unwrap();
        let top = auto_top_db(&s, 50.0);
        assert!(
            (top - (-100.0 + 50.0 - FLOOR_MARGIN_DB)).abs() < 1e-3,
            "{top}"
        );
        // A wider Image lets more of the range in.
        let top = auto_top_db(&s, 120.0);
        assert!((top - -5.0).abs() < 1e-3, "{top}");
    }

    #[test]
    fn narrow_image_keeps_the_floor_visible() {
        // Floor −100 dB, weak line −95 dB: the floor rule alone (median + 35) would put the
        // floor below the bottom for Image < 41 dB.
        let t = tile(100, 100, |_, k| if k < 2 { -95.0 } else { -100.0 });
        let s = level_stats(&[t], 0.0, 100.0, -0.5, 99.5).unwrap();
        for image in [20.0f32, 30.0, 40.0, 50.0, 80.0] {
            let top = auto_top_db(&s, image);
            let bottom = top - image;
            assert!(
                s.median_db >= bottom + FLOOR_MARGIN_DB - 1e-3,
                "Image {image}: top {top}, floor {} not above bottom {bottom}",
                s.median_db
            );
            assert!(top >= s.median_db, "Image {image}: top {top}");
        }
        assert!((auto_top_db(&s, 20.0) - (-100.0 + 14.0)).abs() < 1e-3);
        assert!((auto_top_db(&s, 30.0) - (-100.0 + 24.0)).abs() < 1e-3);
        // Degenerate Image values stay finite and above the floor.
        assert!(auto_top_db(&s, 0.0) > s.median_db);
    }

    #[test]
    fn restricted_to_the_visible_part() {
        // Left half strong (−20), right half weak (−80).
        let t = tile(100, 50, |c, _| if c < 50 { -20.0 } else { -80.0 });
        let s = level_stats(std::slice::from_ref(&t), 60.0, 100.0, -0.5, 49.5).unwrap();
        assert_eq!(s.max_db, -80.0);
        let s = level_stats(std::slice::from_ref(&t), 0.0, 40.0, -0.5, 49.5).unwrap();
        assert_eq!(s.median_db, -20.0);
        // Frequency restriction.
        let t = tile(10, 100, |_, k| if k >= 50 { -10.0 } else { -70.0 });
        let s = level_stats(&[t], 0.0, 10.0, 0.0, 30.0).unwrap();
        assert_eq!(s.max_db, -70.0);
        // Outside every tile.
        let t = tile(10, 10, |_, _| 0.0);
        assert!(level_stats(&[t], 20.0, 30.0, 0.0, 5.0).is_none());
        assert!(level_stats(&[], 0.0, 1.0, 0.0, 1.0).is_none());
    }

    #[test]
    fn subsampling_bounds_the_work() {
        let t = tile(2048, 1024, |c, k| -(((c + k) % 100) as f32));
        let s = level_stats(&[t], 0.0, 2048.0, -0.5, 1023.5).unwrap();
        assert!(
            s.samples <= MAX_SAMPLES && s.samples > MAX_SAMPLES / 2,
            "{}",
            s.samples
        );
        assert!((s.median_db - -49.5).abs() <= 1.5, "{s:?}");
        // Non-finite values (−inf for exact zeros) are skipped.
        let t = tile(10, 10, |c, _| if c < 5 { f32::NEG_INFINITY } else { -30.0 });
        let s = level_stats(&[t], 0.0, 10.0, -0.5, 9.5).unwrap();
        assert_eq!(s.median_db, -30.0);
    }

    #[test]
    fn digital_silence_is_ignored() {
        // 60 % of the columns are exact zeros (−300 dB), the rest a −80 dB floor with a line.
        let t = tile(100, 100, |c, k| {
            if c < 60 {
                -300.0
            } else if k == 10 {
                -40.0
            } else {
                -80.0
            }
        });
        let s = level_stats(&[t], 0.0, 100.0, -0.5, 99.5).unwrap();
        assert_eq!(s.median_db, -80.0, "{s:?}");
        let top = auto_top_db(&s, 50.0);
        assert!(top > -80.0 && top - 50.0 < -80.0, "{top}");
        // All silent: still a (finite) answer.
        let t = tile(10, 10, |_, _| -300.0);
        let s = level_stats(&[t], 0.0, 10.0, -0.5, 9.5).unwrap();
        assert_eq!(s.median_db, -300.0);
        assert!(auto_top_db(&s, 50.0).is_finite());
    }

    /// The plain-values entry point (CLI `sa sonogram`) gives the same statistics and level
    /// as the tile one for the same data.
    #[test]
    fn plain_values_match_tiles() {
        let f = |c: usize, k: usize| {
            if k == 7 {
                -60.0
            } else {
                -110.0 + ((c * 31 + k * 17) % 9) as f32
            }
        };
        let t = tile(200, 64, f);
        let a = level_stats(std::slice::from_ref(&t), 0.0, 200.0, -0.5, 63.5).unwrap();
        let b = level_stats_values(&t.data).unwrap();
        assert_eq!(a, b);
        let top = auto_top_db_values(&t.data, 50.0).unwrap();
        assert_eq!(top, auto_top_db(&a, 50.0));
        assert!(top > -70.0 && top < -40.0, "{top}");
        assert!(auto_top_db_values(&[f32::NEG_INFINITY; 4], 50.0).is_none());
        assert!(auto_top_db_values(&[], 50.0).is_none());
    }

    #[test]
    fn hysteresis() {
        assert_eq!(with_hysteresis(None, -40.0), -40.0);
        assert_eq!(with_hysteresis(Some(-40.0), -40.9), -40.0);
        assert_eq!(with_hysteresis(Some(-40.0), -42.0), -42.0);
    }
}
