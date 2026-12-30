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
//! 5. **SA levels** (GitHub issue #4): the sonogram shows SA's level
//!    `20·log10(|X|/N + 1)` (`sa_dsp::level`, 0 dB = silence, ≈ 96 dB = 16-bit range). The
//!    same statistics are taken on those levels ([`sa_values`], [`stats_sa`]) and
//!    [`auto_levels`] sets **both** Top and the range: `Top = p99.5 + 5 dB`, at least
//!    median + 35 dB, the range 30–120 dB so that the noise floor (median) sits 6 dB above
//!    Bottom. An **empty band** (median on SA's floor, ≤ [`EMPTY_FLOOR_DB`], with signals
//!    more than 30 dB above it — e.g. a band outside a filter's pass band) takes the floor from
//!    the occupied values. [`histogram`] gives the distribution of the visible levels for the
//!    colour control. HRes (`sa_dsp::hres`) is a display post-process: the levels are taken
//!    from the plain tiles, so toggling it keeps Top and the range.
//! 6. **Quiet recordings** (S-8): near SA's 0 dB the scale is not logarithmic —
//!    `20·log10(x + 1) ≈ 8.7·x` for an amplitude `x` (in 16-bit steps) well below 1 — so a
//!    recording at −90 dBFS has its noise floor at ≈ 0.1 dB and its signals at 2–4 dB, and
//!    "median + 35 dB" put Top at ≈ 35 dB with everything in the darkest tenth of the palette
//!    (bursts invisible). With the median below [`LINEAR_FLOOR_DB`]`.1` the rules are applied
//!    to the amplitude over SA's "+1" instead ([`amp_db`]: `20·log10(10^(L/20) − 1)`, a true
//!    log scale) and mapped back ([`sa_of_amp_db`]): Top = the high percentile +
//!    [`QUIET_HEADROOM_DB`], at least the floor + 35 dB, and Bottom 6 dB below the floor (in
//!    amplitude), so the floor is dark and the signals fill the palette (with a fixed Image
//!    the palette starts at that Bottom, [`auto_top_sa`]). Below [`LINEAR_FLOOR_DB`]`.0` only that rule
//!    counts, above [`LINEAR_FLOOR_DB`]`.1` only the plain one (normal recordings keep their
//!    levels exactly), in between they are blended (smoothstep), so Top never jumps. An
//!    all-silent view (median 0 dB) keeps the plain rule.
//! 7. **PSD scale** (S-10, GitHub #45): the values are the dBFS levels plus the PSD constant
//!    (`sa_dsp::level::psd_offset_db`, [`psd_values`]), in dB/Hz, and [`auto_levels_plain`]
//!    applies the plain rule of step 5 (Top = p99.5 + 5 dB, at least median + 35 dB, the range
//!    30–120 dB with the floor 6 dB above Bottom) without the empty-band and quiet-recording
//!    branches: a density has no SA "+1" floor, quiet recordings are on a true log scale. With
//!    a fixed Image, [`auto_top_db`].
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
    visible_values(tiles, t0, t1, f_lo, f_hi).and_then(stats_of)
}

/// The finite dB values of the tiles inside `[t0, t1] × [f_lo, f_hi]`, uniformly
/// sub-sampled to at most [`MAX_SAMPLES`]; `None` if nothing is visible.
pub fn visible_values(
    tiles: &[Arc<Tile>],
    t0: f64,
    t1: f64,
    f_lo: f64,
    f_hi: f64,
) -> Option<Vec<f32>> {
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
    Some(vals)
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
    let keep: Vec<bool> = (0..bins)
        .map(|k| band.is_none_or(|(lo, hi)| (lo..=hi).contains(&freq_of(k))))
        .collect();
    if bins == 0 || !keep.iter().any(|&k| k) || keep.iter().all(|&k| k) {
        return auto_top_db_values(data, image_db);
    }
    let vals: Vec<f32> = data
        .chunks(bins)
        .flat_map(|col| col.iter().zip(&keep).filter(|(_, k)| **k).map(|(v, _)| *v))
        .collect();
    auto_top_db_values(&vals, image_db)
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
        "copy" | "remove_band" | "remove_rect" | "derivative" | "lowpass" | "highpass"
        | "remove_dc" => own.or(Some((lo, hi))),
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

/// Shared rule of [`auto_top_db`].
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

/// Share of the palette's range below which a change of Top is ignored
/// ([`hysteresis_db`]).
pub const HYSTERESIS_SHARE: f32 = 0.1;

/// Hysteresis for a palette of `range_db`: [`HYSTERESIS_DB`], at most [`HYSTERESIS_SHARE`] of
/// the range. A quiet recording's Auto range is ≈ 4 dB (step 6): 1.5 dB of a stale Top while
/// panning would be 40 % of the palette and saturate the bursts.
pub fn hysteresis_db(range_db: f32) -> f32 {
    if range_db.is_finite() && range_db > 0.0 {
        HYSTERESIS_DB.min(HYSTERESIS_SHARE * range_db)
    } else {
        HYSTERESIS_DB
    }
}

/// [`with_hysteresis`] for a palette of `range_db` ([`hysteresis_db`]).
pub fn with_hysteresis_in(current: Option<f32>, new: f32, range_db: f32) -> f32 {
    match current {
        Some(c) if (c - new).abs() < hysteresis_db(range_db) => c,
        _ => new,
    }
}

/// SA levels below this (dB) are SA's floor (an amplitude under ≈ 0.41 16-bit steps per bin,
/// `10^(3/20) − 1`): an empty band (step 5).
pub const EMPTY_FLOOR_DB: f32 = 3.0;
/// Signals this far above an empty band's floor make it "empty" rather than a quiet view.
pub const EMPTY_SIGNAL_DB: f32 = 30.0;
/// Range of the automatic levels (dB).
pub const AUTO_RANGE_DB: (f32, f32) = (30.0, 120.0);

/// dBFS values (e.g. [`visible_values`]) converted to SA levels with factor `k`
/// (`sa_dsp::level::sa_level`); digital silence (≤ [`SILENCE_DB`]) is left out unless
/// everything is silent.
pub fn sa_values(mut vals: Vec<f32>, k: f32) -> Vec<f32> {
    if vals.iter().any(|&v| v > SILENCE_DB) {
        vals.retain(|&v| v > SILENCE_DB);
    }
    for v in &mut vals {
        *v = sa_dsp::level::sa_level(*v, k);
    }
    vals
}

/// dBFS values (e.g. [`visible_values`]) as PSD levels in dB/Hz: `v + offset_db` with the
/// PSD constant `offset_db` (`sa_dsp::level::psd_offset_db`); digital silence (≤
/// [`SILENCE_DB`]) is left out unless everything is silent (then it stays at the floor).
pub fn psd_values(mut vals: Vec<f32>, offset_db: f32) -> Vec<f32> {
    if vals.iter().any(|&v| v > SILENCE_DB) {
        vals.retain(|&v| v > SILENCE_DB);
    }
    for v in &mut vals {
        *v = sa_dsp::level::psd_level(*v, offset_db);
    }
    vals
}

/// Statistics of plain log levels (PSD in dB/Hz, [`psd_values`]): median, 99.5th percentile
/// and maximum, digital silence left out.
pub fn stats_plain(vals: Vec<f32>) -> Option<LevelStats> {
    stats_of(vals)
}

/// The plain rule of [`auto_levels`] (step 7, the PSD scale): `(top, range)` with
/// `top = p99.5 + 5 dB`, at least median + [`MIN_ABOVE_FLOOR_DB`], the range putting the
/// median [`FLOOR_MARGIN_DB`] above Bottom within [`AUTO_RANGE_DB`]; no quiet-recording
/// branch.
pub fn auto_levels_plain(s: &LevelStats) -> (f32, f32) {
    let (rmin, rmax) = AUTO_RANGE_DB;
    let top = (s.high_db + HEADROOM_DB)
        .max(s.median_db + MIN_ABOVE_FLOOR_DB)
        .min(s.median_db + rmax - FLOOR_MARGIN_DB);
    let range = (top - s.median_db + FLOOR_MARGIN_DB).clamp(rmin, rmax);
    (top, range)
}

/// Statistics of SA levels ([`sa_values`]) with the empty-band rule of step 5: when the median
/// is on SA's floor (≤ [`EMPTY_FLOOR_DB`]) and the high percentile is more than
/// [`EMPTY_SIGNAL_DB`] above it, the median is taken over the occupied values (> the floor).
pub fn stats_sa(vals: Vec<f32>) -> Option<LevelStats> {
    let occupied: Vec<f32> = vals
        .iter()
        .copied()
        .filter(|&v| v > EMPTY_FLOOR_DB)
        .collect();
    let mut st = stats_of(vals)?;
    if st.median_db <= EMPTY_FLOOR_DB
        && st.high_db > st.median_db + EMPTY_SIGNAL_DB
        && let Some(o) = stats_of(occupied)
    {
        st.median_db = o.median_db;
    }
    Some(st)
}

/// Automatic levels of the colour control, `(top, range)` in dB (step 5):
/// `top = p99.5 + 5 dB`, at least median + [`MIN_ABOVE_FLOOR_DB`]; the range puts the median
/// [`FLOOR_MARGIN_DB`] above Bottom, limited to [`AUTO_RANGE_DB`] (Top comes down when the
/// range is at its maximum).
pub fn auto_levels(s: &LevelStats) -> (f32, f32) {
    let (top, range) = auto_levels_plain(s);
    let Some(w) = quiet_weight(s) else {
        return (top, range);
    };
    // Quiet recording (step 6): the same rules on the amplitude scale.
    let (qt, qb) = quiet_levels(s, None);
    (lerp(qt, top, w), lerp(qt - qb, range, w))
}

/// [`auto_top_db`] on SA's scale (the colour control's Auto with a fixed range `image_db`):
/// the same rule, with step 6 for quiet recordings (the palette from 6 dB below the floor in
/// amplitude, Top = that Bottom + `image_db`).
pub fn auto_top_sa(s: &LevelStats, image_db: f32) -> f32 {
    let top = auto_top_rule(s, image_db);
    match quiet_weight(s) {
        Some(w) => lerp(quiet_levels(s, Some(image_db)).0, top, w),
        None => top,
    }
}

/// SA levels (dB) of a view's median below this are quiet (step 6): `.0` — only the
/// amplitude rule, `.1` — only the plain rule; blended in between. 0.5 dB is a noise
/// amplitude of ≈ 0.06 16-bit steps per bin (a recording at −90 dBFS reads ≈ 0.1 dB);
/// [`EMPTY_FLOOR_DB`] (3 dB, ≈ 0.4 steps) is SA's floor, above which nothing changes (a
/// 16-bit recording with −60 dBFS of noise reads ≈ 3.5 dB at SizeFFT 1024).
pub const LINEAR_FLOOR_DB: (f32, f32) = (0.5, EMPTY_FLOOR_DB);

/// Headroom above the high percentile in the amplitude rule (dB of amplitude, step 6). Near
/// SA's 0 dB the palette is linear in amplitude: 1 dB puts the 99.5th percentile at ≈ 89 %
/// of it, as [`HEADROOM_DB`] does on a 50 dB log palette (5 dB of amplitude would leave the
/// top 44 % of the palette empty).
pub const QUIET_HEADROOM_DB: f32 = 1.0;

/// Amplitude (dB re one 16-bit step) of SA level `l`: `20·log10(10^(l/20) − 1)` (the
/// inverse of SA's "+1"); −∞ for `l ≤ 0`.
pub fn amp_db(l: f32) -> f64 {
    let a = 10f64.powf(f64::from(l) / 20.0) - 1.0;
    if a > 0.0 {
        20.0 * a.log10()
    } else {
        f64::NEG_INFINITY
    }
}

/// SA level of amplitude `x` dB (re one 16-bit step): `20·log10(10^(x/20) + 1)`.
pub fn sa_of_amp_db(x: f64) -> f32 {
    (20.0 * (10f64.powf(x / 20.0) + 1.0).log10()) as f32
}

fn lerp(a: f32, b: f32, w: f32) -> f32 {
    a + (b - a) * w
}

/// Weight of the plain rule (0 = only the amplitude rule) for a quiet view, `None` for a
/// normal one (median at or above [`LINEAR_FLOOR_DB`]`.1`) or an all-silent one (median 0).
fn quiet_weight(s: &LevelStats) -> Option<f32> {
    let (a, b) = LINEAR_FLOOR_DB;
    let m = s.median_db;
    if !(m > 0.0 && m < b && s.high_db.is_finite()) {
        return None;
    }
    let t = ((m - a) / (b - a)).clamp(0.0, 1.0);
    Some(t * t * (3.0 - 2.0 * t))
}

/// `(top, bottom)` of the amplitude rule (step 6). With a fixed range `image` the palette
/// starts at that Bottom: Top = Bottom + range. (A Top under it would lift the noise into
/// the palette — with Image 4 and Top 2 the floor sat at half of it —, one above it would
/// push the floor below the bottom, the plain rule's upper bound.)
fn quiet_levels(s: &LevelStats, image: Option<f32>) -> (f32, f32) {
    let (_, rmax) = AUTO_RANGE_DB;
    let m = s.median_db;
    let xm = amp_db(m);
    let xh = amp_db(s.high_db.max(m));
    let bottom = sa_of_amp_db(xm - f64::from(FLOOR_MARGIN_DB));
    if let Some(r) = image {
        return (bottom + r.max(1.0), bottom);
    }
    let lo = sa_of_amp_db(xm + f64::from(MIN_ABOVE_FLOOR_DB));
    let top = sa_of_amp_db(xh + f64::from(QUIET_HEADROOM_DB))
        .max(lo)
        .min(m + rmax - FLOOR_MARGIN_DB);
    (top, bottom.max(top - rmax))
}

/// Histogram of levels (dB) for the colour control.
#[derive(Debug, Clone, PartialEq)]
pub struct Histogram {
    /// Lower edge of bin 0 (dB).
    pub lo_db: f32,
    /// Bin width (dB).
    pub bin_db: f32,
    /// Values per bin.
    pub counts: Vec<u32>,
}

impl Histogram {
    /// Largest count (0 when empty).
    pub fn max_count(&self) -> u32 {
        self.counts.iter().copied().max().unwrap_or(0)
    }
}

/// Bin width of the colour control's histogram (dB).
pub const HISTOGRAM_BIN_DB: f32 = 0.5;

/// Histogram of the finite `vals` in bins of `bin_db` from the lowest value (aligned to a
/// multiple of `bin_db`) to the highest; at most 4096 bins (wider bins beyond). `None` if no
/// value is finite.
pub fn histogram(vals: &[f32], bin_db: f32) -> Option<Histogram> {
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    for &v in vals.iter().filter(|v| v.is_finite()) {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    if !lo.is_finite() {
        return None;
    }
    let mut bin = bin_db.max(1e-3);
    while (hi - lo) / bin > 4096.0 {
        bin *= 2.0;
    }
    let lo_db = (lo / bin).floor() * bin;
    let n = (((hi - lo_db) / bin).floor() as usize + 1).max(1);
    let mut counts = vec![0u32; n];
    for &v in vals.iter().filter(|v| v.is_finite()) {
        let i = (((v - lo_db) / bin).floor().max(0.0) as usize).min(n - 1);
        counts[i] += 1;
    }
    Some(Histogram {
        lo_db,
        bin_db: bin,
        counts,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sonogram::TileKey;
    use sa_core::Samples;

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
                variant: 0,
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
            apron: 0,
            apron_data: Vec::new(),
            apron_peaks: Vec::new(),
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
        // Scaled with the palette: 1.5 dB from a 15 dB range up, 10 % of a narrower one.
        assert_eq!(hysteresis_db(50.0), HYSTERESIS_DB);
        assert!((hysteresis_db(4.0) - 0.4).abs() < 1e-6);
        assert_eq!(hysteresis_db(f32::NAN), HYSTERESIS_DB);
        assert_eq!(with_hysteresis_in(Some(-40.0), -40.9, 50.0), -40.0);
        assert_eq!(with_hysteresis_in(Some(4.2), 4.0, 4.0), 4.2);
        assert_eq!(with_hysteresis_in(Some(4.2), 3.7, 4.0), 3.7);
    }

    /// SA levels: silence is dropped, the strong values map 1:1 in dB, the automatic levels
    /// put the floor 6 dB above Bottom.
    #[test]
    fn sa_levels_and_auto_range() {
        let k = 16384.0; // rectangular window, real signal
        let floor = -100.0f32; // ≈ 0.25 16-bit steps → ≈ 1.9 dB SA
        let mut vals = vec![floor; 990];
        vals.extend(std::iter::repeat_n(-20.0f32, 10));
        vals.extend(std::iter::repeat_n(sa_dsp::FLOOR_DB, 500));
        let sa = sa_values(vals, k);
        assert_eq!(sa.len(), 1000, "silence dropped");
        let st = stats_sa(sa.clone()).unwrap();
        // The floor (≈ 1.9 dB) with strong signals ≈ 64 dB: an empty band, the occupied values
        // set the median.
        assert!(st.median_db > 60.0, "{st:?}");
        // A quiet view without strong signals keeps its own floor.
        let quiet: Vec<f32> = sa.iter().copied().filter(|&v| v < 10.0).collect();
        let st = stats_sa(quiet).unwrap();
        assert!(st.median_db < 3.0, "{st:?}");

        // A normal view: floor 30 dB, lines at 70 dB.
        let mut v = vec![30.0f32; 990];
        v.extend(std::iter::repeat_n(70.0f32, 10));
        let st = stats_sa(v).unwrap();
        let (top, range) = auto_levels(&st);
        assert!((top - 75.0).abs() < 1e-3, "{top}");
        assert!((range - 51.0).abs() < 1e-3, "{range}");
        assert!((top - range - (st.median_db - FLOOR_MARGIN_DB)).abs() < 1e-3);
        // Noise only: Top 35 dB above the floor, range 41 dB.
        let st = stats_sa(vec![30.0; 100]).unwrap();
        assert_eq!(auto_levels(&st), (65.0, 41.0));
        // A huge carrier: range capped at 120 dB, Top comes down so the floor stays visible.
        // (The floor was 0.5 dB here before S-8's quiet rule; a floor below SA's 3 dB is a
        // quiet view now, whose Bottom stays at ≥ 0 dB, below.)
        let mut v = vec![3.0f32; 990];
        v.extend(std::iter::repeat_n(300.0f32, 10));
        let st = stats_of(v).unwrap();
        let (top, range) = auto_levels(&st);
        assert_eq!(range, 120.0);
        assert!((top - (3.0 + 114.0)).abs() < 1e-3);
        // The same on a quiet floor (0.5 dB): Top still capped, Bottom not below SA's 0 dB
        // (nothing reads less), the floor just above it.
        let mut v = vec![0.5f32; 990];
        v.extend(std::iter::repeat_n(300.0f32, 10));
        let st = stats_of(v).unwrap();
        let (top, range) = auto_levels(&st);
        assert!((top - (0.5 + 114.0)).abs() < 1e-3, "{top}");
        assert!(top - range >= 0.0 && top - range < 0.5, "{top} {range}");
    }

    /// A quiet I/Q recording (S-8): noise at −105 dBFS, QAM-32 bursts at −82 dBFS (≈ 25 dB
    /// over the noise in their band; total RMS ≈ −90 dBFS). On SA's scale the floor reads
    /// ≈ 0.03 dB and the bursts ≈ 0.5–2 dB; the plain rule (median + 35 dB) put Top at
    /// ≈ 35 dB and the bursts in the darkest tenth of the palette. Auto must put the bursts well inside the palette and
    /// keep the noise dark, in both the automatic range and a fixed Image.
    #[test]
    fn quiet_recording_shows_bursts() {
        let (sr, br, fc) = (24_000.0, 9600.0, -433.6);
        let n = 10 * 24_000;
        let noise = sa_gen::white_noise(n, 10f64.powf(-105.0 / 20.0), true, 7);
        let burst = sa_gen::shaped(&sa_gen::ShapedParams {
            constellation: sa_gen::Constellation::Qam32,
            pulse: sa_gen::Pulse::rrc(0.35),
            sample_rate: sr,
            carrier: fc,
            baud: br,
            len: n,
            amp: 1.0,
            complex: true,
            seed: 3,
        });
        let (Samples::Complex(nz), Samples::Complex(b)) = (&noise, &burst) else {
            panic!("complex");
        };
        let b_rms = (b.iter().map(|v| f64::from(v.norm_sqr())).sum::<f64>() / n as f64).sqrt();
        let g = (10f64.powf(-82.0 / 20.0) / b_rms) as f32;
        let on = |i: usize| {
            (4 * 24_000..(4 * 24_000 + 12_000)).contains(&i)
                || (7 * 24_000..8 * 24_000).contains(&i)
        };
        let x: Vec<sa_core::Complex32> = (0..n)
            .map(|i| if on(i) { nz[i] + b[i] * g } else { nz[i] })
            .collect();
        let x = Samples::Complex(x.into());
        let p = sa_dsp::StftParams {
            avg: 1,
            fft_size: 1024,
            hop: 512,
            window: sa_dsp::WindowKind::Kaiser { beta: 8.0 },
        };
        let kind = sa_core::SignalKind::Complex;
        let stft = sa_dsp::Stft::new(p, kind).unwrap();
        let spec = stft.compute_all(&x, 1);
        let k = sa_dsp::level::sa_level_k(&p, kind) as f32;
        let sa: Vec<f32> = spec
            .data
            .iter()
            .map(|&d| sa_dsp::level::sa_level(d, k))
            .collect();
        let st = stats_sa(sa_values(spec.data.clone(), k)).unwrap();
        // Burst pixels (in time and band) and noise pixels (outside the bursts).
        let (mut on_px, mut off_px) = (Vec::new(), Vec::new());
        for c in 0..spec.cols {
            let t = (c * p.hop + p.fft_size / 2) as f64 / sr;
            let burst_t = (4.05..4.45).contains(&t) || (7.05..7.95).contains(&t);
            let quiet_t = !(3.9..4.6).contains(&t) && !(6.9..8.1).contains(&t);
            for kb in 0..spec.bins {
                let f = p.bin_freq(kind, sr, kb);
                let v = sa[c * spec.bins + kb];
                if burst_t && (f - fc).abs() < 0.4 * br {
                    on_px.push(v);
                } else if quiet_t {
                    off_px.push(v);
                }
            }
        }
        let med = |v: &mut Vec<f32>| {
            v.sort_by(f32::total_cmp);
            v[v.len() / 2]
        };
        let (b_med, n_med) = (med(&mut on_px), med(&mut off_px));
        assert!(st.median_db < 0.5 && b_med < 5.0, "{st:?} bursts {b_med}");
        let pos = |v: f32, top: f32, range: f32| (v - (top - range)) / range;
        // The old rule: the bursts in the darkest tenth (the bug).
        let old_top = (st.high_db + HEADROOM_DB).max(st.median_db + MIN_ABOVE_FLOOR_DB);
        let old_range = (old_top - st.median_db + FLOOR_MARGIN_DB).clamp(30.0, 120.0);
        assert!(pos(b_med, old_top, old_range) < 0.2);
        let (top, range) = auto_levels(&st);
        println!(
            "quiet: median {:.3} p99.5 {:.3}; bursts {b_med:.3}, noise {n_med:.3} -> Top \
             {top:.2} range {range:.2} (old {old_top:.1}/{old_range:.1})",
            st.median_db, st.high_db
        );
        let (pb, pn) = (pos(b_med, top, range), pos(n_med, top, range));
        // The bursts' median pixel well inside the palette (≈ 1/3: a noise-like signal's
        // median is ≈ 8 dB of amplitude under its 99.5th percentile), the noise at the bottom.
        assert!((0.25..=0.9).contains(&pb), "bursts at {pb} of the palette");
        assert!((0.0..0.05).contains(&pn), "noise at {pn} of the palette");
        // A fixed Image (the Image box): the palette starts at the floor (noise dark), the
        // bursts above it, higher than with the plain rule.
        for image in [2.0f32, 4.0, 10.0] {
            let top = auto_top_sa(&st, image);
            let (pb, pn) = (pos(b_med, top, image), pos(n_med, top, image));
            let old = pos(b_med, auto_top_db(&st, image), image);
            println!("Image {image}: Top {top:.2}, bursts {pb:.3} (old {old:.3}), noise {pn:.3}");
            assert!(pn < 0.02 && pb > pn + 0.04, "Image {image}: {pb} / {pn}");
            assert!(pb > 0.1 * 4.0 / image, "Image {image}: bursts at {pb}");
        }
    }

    /// The quiet rule is continuous in the median (no jump of Top while scrolling), equals the
    /// plain rule from [`LINEAR_FLOOR_DB`]`.1` and keeps an all-silent view as before.
    #[test]
    fn quiet_rule_is_continuous_and_limited_to_quiet_views() {
        let st = |m: f32, h: f32| LevelStats {
            median_db: m,
            high_db: h,
            max_db: h,
            samples: 1,
        };
        let plain = |s: &LevelStats| {
            let top = (s.high_db + HEADROOM_DB)
                .max(s.median_db + MIN_ABOVE_FLOOR_DB)
                .min(s.median_db + 114.0);
            (
                top,
                (top - s.median_db + FLOOR_MARGIN_DB).clamp(30.0, 120.0),
            )
        };
        for (m, h) in [
            (3.0, 5.0),
            (3.5, 80.0),
            (20.0, 22.0),
            (60.0, 61.0),
            (0.0, 0.0),
        ] {
            assert_eq!(auto_levels(&st(m, h)), plain(&st(m, h)), "{m} {h}");
            assert_eq!(auto_top_sa(&st(m, h), 50.0), auto_top_db(&st(m, h), 50.0));
        }
        for lead in [0.5f32, 3.0, 30.0] {
            let mut prev = auto_levels(&st(0.01, 0.01 + lead));
            let mut prev_t = auto_top_sa(&st(0.01, 0.01 + lead), 40.0);
            // Steps of 0.2 % of the median from 0.01 to 4 dB: Top and the range move by at
            // most 1 % (plus 0.02 dB) per step.
            let mut m = 0.01f32;
            while m < 4.0 {
                m *= 1.002;
                let cur = auto_levels(&st(m, m + lead));
                let t = auto_top_sa(&st(m, m + lead), 40.0);
                let close = |a: f32, b: f32| (a - b).abs() < 0.02 + 0.01 * a.abs().max(b.abs());
                assert!(
                    close(cur.0, prev.0) && close(cur.1, prev.1),
                    "m {m}: {prev:?} -> {cur:?}"
                );
                assert!(close(t, prev_t), "m {m}: {prev_t} -> {t}");
                assert!(cur.0 > m && cur.0 - cur.1 < m, "m {m}: {cur:?}");
                prev = cur;
                prev_t = t;
            }
        }
        // Amplitude <-> SA level round trip.
        for l in [0.01f32, 0.5, 3.0, 20.0, 90.0] {
            assert!((sa_of_amp_db(amp_db(l)) - l).abs() < 1e-3 * l.max(1.0));
        }
        assert_eq!(amp_db(0.0), f64::NEG_INFINITY);
        assert_eq!(sa_of_amp_db(f64::NEG_INFINITY), 0.0);
    }

    #[test]
    fn histogram_bins() {
        let h = histogram(&[0.0, 0.2, 0.6, 2.4, f32::NAN], 0.5).unwrap();
        assert_eq!((h.lo_db, h.bin_db), (0.0, 0.5));
        assert_eq!(h.counts, vec![2, 1, 0, 0, 1]);
        assert_eq!(h.max_count(), 2);
        assert!(histogram(&[f32::NAN], 0.5).is_none());
        let h = histogram(&[-3.3, 5.0], 0.5).unwrap();
        assert_eq!(h.lo_db, -3.5);
        assert_eq!(h.counts.iter().sum::<u32>(), 2);
        // Very wide spread: bins widen, at most 4096 of them.
        let h = histogram(&[-300.0, 3000.0], 0.5).unwrap();
        assert!(h.counts.len() <= 4097 && h.bin_db > 0.5);
    }

    /// S-10: PSD levels are the dBFS values plus the constant; the automatic levels use the
    /// plain rule even where SA's scale would take its quiet-recording branch.
    #[test]
    fn psd_levels_use_the_plain_rule() {
        let vals = vec![-300.0, -100.0, -90.0, -95.0, -40.0];
        let v = psd_values(vals, -36.0);
        assert_eq!(v, vec![-136.0, -126.0, -131.0, -76.0]);
        let st = LevelStats {
            median_db: -130.0,
            high_db: -100.0,
            max_db: -90.0,
            samples: 100,
        };
        let (top, range) = auto_levels_plain(&st);
        assert_eq!(top, -95.0);
        assert_eq!(range, 41.0);
        // Strong signals: capped so the range stays ≤ 120 dB.
        let st = LevelStats {
            high_db: 50.0,
            ..st
        };
        let (top, range) = auto_levels_plain(&st);
        assert_eq!(top, -130.0 + 114.0);
        assert_eq!(range, 120.0);
        // A quiet SA-scale view takes the amplitude rule; the plain rule does not.
        let quiet = LevelStats {
            median_db: 0.1,
            high_db: 2.0,
            max_db: 3.0,
            samples: 100,
        };
        assert_ne!(auto_levels(&quiet), auto_levels_plain(&quiet));
        // All silent: the floor.
        assert_eq!(psd_values(vec![-300.0; 3], -30.0), vec![-300.0; 3]);
    }
}
