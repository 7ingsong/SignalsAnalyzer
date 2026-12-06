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
//! 4. **Filter results** (function 8): the stop band is 80–100 dB down and, when it covers
//!    most of the view, it is the median — the upper bound would put Top far below the pass
//!    band (solid saturated red over a dark stop band). The statistics are therefore taken
//!    over the kept band only ([`level_band`], the provenance of the document: its operation
//!    record), so the pass band's own floor and signals set the level, with the same rules.
//!    The picture's statistics alone cannot tell a stop band from the noise floor of a
//!    wideband recording with one strong wide signal, so no shape-based switch is used.
//! 5. **HRes** (`sa_dsp::hres`) lowers the floor on purpose and keeps line levels. The tiles
//!    carry each column's median before and after HRes, over the tile's computed band;
//!    [`level_stats`] adds the visible columns' drop back ([`hres_floor_drop`]: median of the
//!    plain medians − median of the HRes medians), so the rule sees the plain floor and
//!    toggling HRes keeps Top (the colours of the lines) — only the floor darkens. The drop
//!    depends on the window and the zoom, so it is measured, not assumed. (The tile band can
//!    be wider than the visible band; the drop is a property of the noise floor, nearly the
//!    same across a band.)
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
    // HRes: the measured drop of the floor over the visible columns (median of the plain
    // medians − median of the HRes medians), so the level rule sees the floor the plain view
    // would have (step 5 of the module docs).
    let floor_drop = hres_floor_drop(tiles.iter().zip(&ranges).flat_map(|(t, ((c0, c1), _))| {
        let m: &[[f32; 2]] = if t.hres_medians.len() == t.cols {
            &t.hres_medians[*c0..*c1]
        } else {
            &[]
        };
        m.iter().copied()
    }));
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
    stats_of(vals).map(|mut st| {
        st.median_db += floor_drop;
        st
    })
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
    auto_top_db_values_with(data, image_db, 0.0)
}

/// HRes floor drop of columns given as `[plain, HRes]` medians: the median of the plain
/// medians minus the median of the HRes medians (0 for no columns). Medians, not a mean of
/// per-column differences: pooled columns' differences are skewed (a mean ran 1–2 dB low).
pub fn hres_floor_drop(medians: impl Iterator<Item = [f32; 2]>) -> f32 {
    let (mut a, mut b): (Vec<f32>, Vec<f32>) = medians
        .filter(|m| m[0] > SILENCE_DB && m[1] > SILENCE_DB)
        .map(|m| (m[0], m[1]))
        .unzip();
    if a.is_empty() {
        return 0.0;
    }
    let mid = a.len() / 2;
    let pa = *a.select_nth_unstable_by(mid, f32::total_cmp).1;
    let pb = *b.select_nth_unstable_by(mid, f32::total_cmp).1;
    pa - pb
}

/// [`auto_top_db_values`] of an HRes sonogram: `floor_drop_db` is its measured floor drop
/// ([`hres_floor_drop`] of `sa_dsp::stft::Spectrogram::medians`), added back to the median
/// (step 5).
pub fn auto_top_db_values_with(data: &[f32], image_db: f32, floor_drop_db: f32) -> Option<f32> {
    level_stats_values(data).map(|mut s| {
        s.median_db += floor_drop_db;
        auto_top_db(&s, image_db)
    })
}

/// [`auto_top_db_values`] of column-major data (`bins` values per column) restricted to the
/// bins whose centre frequency `freq_of(bin)` lies in `band` (step 4; `None` → all bins, or
/// all bins if none is inside the band).
pub fn auto_top_db_band(
    data: &[f32],
    bins: usize,
    freq_of: impl Fn(usize) -> f64,
    band: Option<(f64, f64)>,
    image_db: f32,
) -> Option<f32> {
    auto_top_db_band_with(data, bins, freq_of, band, image_db, 0.0)
}

/// [`auto_top_db_band`] of an HRes sonogram with the measured median drop `floor_drop_db`
/// ([`auto_top_db_values_with`]).
pub fn auto_top_db_band_with(
    data: &[f32],
    bins: usize,
    freq_of: impl Fn(usize) -> f64,
    band: Option<(f64, f64)>,
    image_db: f32,
    floor_drop_db: f32,
) -> Option<f32> {
    let keep: Vec<bool> = (0..bins)
        .map(|k| band.is_none_or(|(lo, hi)| (lo..=hi).contains(&freq_of(k))))
        .collect();
    if bins == 0 || !keep.iter().any(|&k| k) || keep.iter().all(|&k| k) {
        return auto_top_db_values_with(data, image_db, floor_drop_db);
    }
    let vals: Vec<f32> = data
        .chunks(bins)
        .flat_map(|col| col.iter().zip(&keep).filter(|(_, k)| **k).map(|(v, _)| *v))
        .collect();
    auto_top_db_values_with(&vals, image_db, floor_drop_db)
}

/// The band whose statistics set the automatic level of a document made by `op` (step 4):
/// the kept band of Filter (function 8), and the original band `±sr_in/2` of an
/// **up**-sampling Resample (function 23): above the old Nyquist the result is empty (the
/// resampler's 100 dB stop band), and when that covers most of the view (8 kHz → 48 kHz:
/// 5/6 of it) its median put Top ~60 dB down and drew the signal solid red. `None` for
/// every other operation. A document opened from a file written by this program (its
/// metadata under `op.params["meta"]`) takes the band saved there ([`level_band_of_meta`]).
pub fn level_band(op: &sa_core::OpRecord) -> Option<(f64, f64)> {
    let f = |k: &str| op.params.get(k).and_then(|v| v.as_f64());
    if let Some(m) = op
        .params
        .get("meta")
        .and_then(|m| serde_json::from_value::<sa_core::DocMeta>(m.clone()).ok())
    {
        return level_band_of_meta(&m);
    }
    match op.name.as_str() {
        "filter" => {
            let b = op.params.get("band")?.as_array()?;
            let (lo, hi) = (b.first()?.as_f64()?, b.get(1)?.as_f64()?);
            (lo.is_finite() && hi.is_finite() && hi > lo).then_some((lo, hi))
        }
        "resample" => {
            let (a, b) = (f("sr_in")?, f("sr_out")?);
            // A few % up (a fractional correction) leaves too little empty band to matter.
            (a.is_finite() && b.is_finite() && a > 0.0 && b > 1.1 * a)
                .then_some((-a / 2.0, a / 2.0))
        }
        _ => None,
    }
}

/// [`level_band`] of a document made by `op` from a parent whose level band is `parent`:
/// operations that keep the frequency axis and do not fill the empty part of the spectrum
/// (Copy, Remove band / rectangle, in-band Invert, Derivative, LPF / HPF, a further Resample)
/// inherit the parent's band, Shift moves it by Δf; an up-sampling Resample of such a child
/// keeps the narrower of the two. So a Copy of an up-sampled record does not saturate either.
///
/// Not carried (the result uses the operation's own rule, i.e. none for these): Shift band
/// down (20 / 21) keeps only the H band, moved to the low range, so the parent's empty part
/// is gone (its own stop band is not handled here, as before); Limiter spreads harmonics over
/// the whole axis; I/Q → Real doubles the rate and fills `0…sr` with the band and its mirror;
/// the detectors (envelope, MFSK clock, phase detector…) and correlations change the axis.
pub fn level_band_inherited(
    op: &sa_core::OpRecord,
    parent: Option<(f64, f64)>,
) -> Option<(f64, f64)> {
    let own = level_band(op);
    let Some((lo, hi)) = parent else {
        return own;
    };
    match op.name.as_str() {
        "resample" => Some(match own {
            Some((a, b)) => (a.max(lo), b.min(hi)),
            None => (lo, hi),
        })
        .filter(|(a, b)| b > a),
        "copy" | "remove_band" | "remove_rect" | "derivative" | "lowpass" | "highpass" => {
            own.or(Some((lo, hi)))
        }
        "invert" if op.params.get("band").is_some_and(|b| !b.is_null()) => Some((lo, hi)),
        "shift" => {
            let hz = op.params.get("hz").and_then(|v| v.as_f64())?;
            Some((lo + hz, hi + hz))
        }
        // Shift & resample to H band: the band moves with the H band onto the new axis
        // (real: f − f1 on 0…sr/2; I/Q: f − f1 − sr/2 on ±sr/2) and is clipped to it; an
        // H band partly outside the parent's band keeps the rest of the axis out.
        "shift_resample" => {
            let b = op.params.get("band")?.as_array()?;
            let f1 = b.first()?.as_f64()?;
            let sr = op.params.get("sr_out")?.as_f64()?;
            let iq = op
                .params
                .get("iq")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let (off, min) = if iq {
                (f1 + sr / 2.0, -sr / 2.0)
            } else {
                (f1, 0.0)
            };
            let (a, b) = ((lo - off).max(min), (hi - off).min(sr / 2.0));
            // Covering the whole new axis (the usual case: the H band lies in the parent's
            // band) is no restriction.
            let whole = a <= min + 1e-9 && b >= sr / 2.0 - 1e-9;
            (b > a && !whole).then_some((a, b))
        }
        _ => own,
    }
}

/// The level band of a saved document: the band stored in its metadata, else the band of its
/// operation (files written before [`sa_core::DocMeta::level_band`]).
pub fn level_band_of_meta(m: &sa_core::DocMeta) -> Option<(f64, f64)> {
    m.level_band.or_else(|| level_band(&m.op))
}

/// [`level_band_inherited`] along a chain of operations, root first.
pub fn level_band_chain<'a>(
    ops: impl IntoIterator<Item = &'a sa_core::OpRecord>,
) -> Option<(f64, f64)> {
    ops.into_iter()
        .fold(None, |band, op| level_band_inherited(op, band))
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
    Some(LevelStats {
        median_db,
        high_db,
        max_db,
        samples: n,
    })
}

/// Reference ("Top") level for the statistics, see the module docs.
/// `image_db` is the dynamic range of the palette (Image).
pub fn auto_top_db(s: &LevelStats, image_db: f32) -> f32 {
    auto_top_rule(s, image_db)
}

/// Shared rule of [`auto_top_db`] (the statistics' median already corrected for HRes).
fn auto_top_rule(s: &LevelStats, image_db: f32) -> f32 {
    // Upper bound: the floor FLOOR_MARGIN_DB above the bottom of the palette. The lower bound
    // gives way to it when Image is narrow, so the floor is never drawn black.
    let hi = s.median_db + image_db.max(FLOOR_MARGIN_DB + 1.0) - FLOOR_MARGIN_DB;
    let lo = (s.median_db + MIN_ABOVE_FLOOR_DB).min(hi);
    (s.high_db + HEADROOM_DB).clamp(lo, hi)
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

    /// HRes: tiles carry each column's plain and HRes medians; the statistics' median is
    /// corrected by median(plain) − median(HRes) of the visible columns.
    #[test]
    fn hres_floor_drop_corrects_the_median() {
        let mut t = (*tile(10, 20, |_, k| -80.0 + k as f32)).clone();
        let plain = level_stats(&[Arc::new(t.clone())], 0.0, 10.0, -1e9, 1e9).unwrap();
        t.hres_medians = (0..10)
            .map(|c| [-70.0 + c as f32, -82.5 + c as f32])
            .collect();
        let hres = level_stats(&[Arc::new(t)], 0.0, 10.0, -1e9, 1e9).unwrap();
        assert!((hres.median_db - plain.median_db - 12.5).abs() < 1e-4);
        assert_eq!(hres.high_db, plain.high_db);
        assert_eq!(
            hres_floor_drop([[-50.0, -60.0], [-40.0, -45.0], [-30.0, -50.0]].into_iter()),
            10.0
        );
        assert_eq!(hres_floor_drop(std::iter::empty()), 0.0);
    }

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
            hres_medians: Vec::new(),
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

    /// A wideband picture with one wide strong signal (0…10 % of the bins), weak signals on
    /// 1 % and a floor: the floor never falls out of the palette, the weak signals stay well
    /// above the bottom and Top does not jump with the share (no switch while scrolling).
    #[test]
    fn wide_strong_signal_keeps_floor_and_weak_signals() {
        let (bins, cols) = (1024usize, 400usize);
        let mut prev: Option<f32> = None;
        for i in 0..=20 {
            let frac = 0.005 * f64::from(i);
            let nb = (bins as f64 * frac) as usize;
            let mut r: u64 = 7;
            let mut rnd = || {
                r ^= r << 13;
                r ^= r >> 7;
                r ^= r << 17;
                (r % 1000) as f32 / 1000.0
            };
            let mut d = Vec::with_capacity(bins * cols);
            for _ in 0..cols {
                for k in 0..bins {
                    d.push(if k < nb {
                        -50.0 - 20.0 * rnd()
                    } else if k % 100 == 50 {
                        -80.0 + 3.0 * rnd()
                    } else {
                        -110.0 + 6.0 * rnd()
                    });
                }
            }
            let s = level_stats_values(&d).unwrap();
            let top = auto_top_db(&s, 50.0);
            let bottom = top - 50.0;
            assert!(
                s.median_db >= bottom + FLOOR_MARGIN_DB - 1e-3,
                "share {frac}: floor {} black (bottom {bottom})",
                s.median_db
            );
            assert!(
                -80.0 >= bottom + 25.0,
                "share {frac}: weak signals near the bottom"
            );
            // Once the strong signal holds the 99.5th percentile (share > 0.5 %), Top does not
            // jump with the share (no shape-based switch).
            if frac >= 0.01 {
                if let Some(p) = prev {
                    assert!((top - p).abs() < 3.0, "share {frac}: Top jumps {p} → {top}");
                }
                prev = Some(top);
            }
        }
    }

    /// Filter results: statistics of the kept band only; other operations: the whole view.
    #[test]
    fn filter_band_restricts_the_statistics() {
        let op = sa_core::OpRecord::new("filter", serde_json::json!({"band": [-9967.0, 9895.0]}));
        assert_eq!(level_band(&op), Some((-9967.0, 9895.0)));
        let cp = sa_core::OpRecord::new("copy", serde_json::json!({"time": [0, 10]}));
        assert_eq!(level_band(&cp), None);
        // 100 bins at 1 Hz from 0: stop band −150 on 60 %, pass band 40..80 at −100…−60.
        let (bins, cols) = (100usize, 50usize);
        let mut d = Vec::new();
        for c in 0..cols {
            for k in 0..bins {
                d.push(if (40..80).contains(&k) {
                    -100.0 + ((c * 7 + k * 3) % 41) as f32
                } else {
                    -150.0
                });
            }
        }
        let all = auto_top_db_values(&d, 50.0).unwrap();
        let band = auto_top_db_band(&d, bins, |k| k as f64, Some((40.0, 79.0)), 50.0).unwrap();
        assert!(all < -100.0, "stop-band median caps Top: {all}");
        assert!(band > -60.0, "pass band sets Top: {band}");
        // No bin in the band, or a band covering everything: the whole picture.
        let none = auto_top_db_band(&d, bins, |k| k as f64, Some((500.0, 600.0)), 50.0);
        assert_eq!(none, Some(all));
    }

    #[test]
    fn hysteresis() {
        assert_eq!(with_hysteresis(None, -40.0), -40.0);
        assert_eq!(with_hysteresis(Some(-40.0), -40.9), -40.0);
        assert_eq!(with_hysteresis(Some(-40.0), -42.0), -42.0);
    }
}
