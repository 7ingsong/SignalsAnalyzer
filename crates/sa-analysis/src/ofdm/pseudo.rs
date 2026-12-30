//! Pseudo-OFDM (O-35): multi-tone signals without a cyclic prefix (MT-63-like), analysed the
//! classical way — there is no correlation triangle.
//!
//! * **Spacing dF**: the averaged spectrum of the selection (Welch, bins ≤ min_spacing/8) is a
//!   comb: the ACF of its (mean-removed) linear power over the occupied band peaks at the lag
//!   dF; the smallest-lag peak within 80 % of the largest one in `[min_spacing, max_spacing]`
//!   is taken (not a multiple), then refined to the period that maximizes the comb's
//!   fundamental `|Σ P(f)·e^{−j2πf/dF}|` within ±15 % (the fine structure of the tone spectra
//!   can bias the ACF peak).
//! * **Br**: the classical ADP on the envelope ([`crate::measure::adp`], the tones are keyed
//!   synchronously, so the envelope has a clock line).
//! * **Bandwidth and channel count**: the occupied band (above the dB midpoint, at most 10 dB below the level, between the
//!   floor and the signal level); SA's formula `BW = (N − 1)·dF + 2·Br` gives
//!   `N = (BW − 2·Br)/dF + 1`, and the tones of the comb grid (phase of the comb) are counted
//!   directly: from the outermost grid points above the threshold, every grid point between
//!   them whose level (maximum within ±dF/4) is [`TONE_OVER_FLOOR_DB`] above the floor and
//!   at most [`TONE_BELOW_MEDIAN_DB`] below the median line level (a noise maximum in a gap
//!   of the comb is no channel).
//! * **Plausibility**: the comb *contrast* — mean level on the tone grid minus the mean level
//!   halfway between the tones, dB — is the quality figure (white noise: ≈ 0 dB; a keyed tone
//!   comb: ≳ 3 dB, deeper the narrower the tones are against their spacing — MT63's windowed
//!   10 Bd tones 15.6 Hz apart give ≈ 3 dB, slow tones far apart 10 dB and more). The result
//!   is marked implausible, with the reasons in `warnings`, when the contrast is below
//!   [`MIN_CONTRAST_DB`], fewer than 3 tones are counted, `N` from the formula is below 1,
//!   `Br > 2·dF` (overlapping tones: not the tone keying rate), `N` and the counted tones
//!   disagree by more than a quarter (at least 2), or no Br was found (`N` cannot be checked;
//!   a periodic signal's line spectrum is a comb too) unless the comb looks like independently
//!   keyed parallel tones (VFT, no common clock line): contrast ≥ [`NO_BR_MIN_CONTRAST_DB`],
//!   spacing ≥ [`NO_BR_MIN_SPACING_HZ`] and at most [`NO_BR_MAX_TONES`] tones — the line
//!   spectrum of a repeated sequence (a preamble of period T) fills the band with many lines
//!   1/T apart instead. `N` is reported rounded to an integer
//!   (`channels_n`); a negative `N` is never reported as a channel count.

use sa_core::{Samples, Selection, Signal};
use sa_dsp::progress::{Progress, stage};
use sa_dsp::spectrum::{Averaging, WelchParams, welch};
use serde::Serialize;

use crate::OpError;

/// Parameters of [`pseudo_ofdm`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, serde::Deserialize)]
pub struct PseudoParams {
    /// Smallest tone spacing searched, Hz.
    pub min_spacing: f64,
    /// Largest tone spacing searched, Hz.
    pub max_spacing: f64,
    /// Br range of the envelope ADP, Bd (`None` → ADP defaults).
    pub min_br: Option<f64>,
    /// See `min_br`.
    pub max_br: Option<f64>,
}

impl Default for PseudoParams {
    fn default() -> Self {
        PseudoParams {
            min_spacing: 5.0,
            max_spacing: 400.0,
            min_br: None,
            max_br: None,
        }
    }
}

/// Result of [`pseudo_ofdm`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PseudoOfdmResult {
    /// Tone spacing dF, Hz.
    pub spacing_hz: f64,
    /// Symbol rate from the envelope, Bd (if a line was found).
    pub br: Option<f64>,
    /// Occupied band, Hz.
    pub band: (f64, f64),
    /// Occupied bandwidth, Hz.
    pub bandwidth_hz: f64,
    /// `N = (BW − 2·Br)/dF + 1` (needs Br).
    pub channels_formula: Option<f64>,
    /// Tones of the comb grid inside the band.
    pub channels_counted: usize,
    /// Lowest / highest counted tone, Hz.
    pub tones_hz: (f64, f64),
    /// Spectrum resolution used, Hz.
    pub resolution_hz: f64,
    /// `channels_formula` rounded, when it is at least 1.
    pub channels_n: Option<usize>,
    /// Comb contrast, dB: mean level on the tone grid minus the mean level halfway between
    /// the tones, over the occupied band (the quality figure; module docs).
    pub contrast_db: f64,
    /// All plausibility checks passed (module docs).
    pub plausible: bool,
    /// Why the result is weak or implausible.
    pub warnings: Vec<String>,
}

/// A grid point between the comb's outer tones counts as a channel this far above the
/// spectrum floor (the 10th percentile of the band), dB.
pub const TONE_OVER_FLOOR_DB: f64 = 3.0;

/// A grid point between the comb's outer tones counts as a channel at most this far below
/// the median level of the grid points of the span, dB.
pub const TONE_BELOW_MEDIAN_DB: f64 = 10.0;

/// Comb contrast below which the "comb" is not a tone comb, dB.
pub const MIN_CONTRAST_DB: f64 = 2.0;

/// Without Br (no common clock line), a comb shallower than this is implausible, dB.
pub const NO_BR_MIN_CONTRAST_DB: f64 = 6.0;

/// Without Br, a comb with a closer spacing is taken for a periodic signal's lines, Hz.
pub const NO_BR_MIN_SPACING_HZ: f64 = 50.0;

/// Without Br, a comb of more tones is taken for a periodic signal's lines.
pub const NO_BR_MAX_TONES: usize = 32;

/// O-35 pseudo-OFDM analysis of the V × H selection (see the module docs).
pub fn pseudo_ofdm(
    sig: &Signal,
    sel: &Selection,
    p: &PseudoParams,
    progress: Progress<'_>,
) -> Result<PseudoOfdmResult, OpError> {
    let sr = sig.info.sample_rate;
    if sr.is_nan() || sr <= 0.0 || !(p.min_spacing > 0.0 && p.max_spacing > p.min_spacing) {
        return Err(OpError::Invalid("bad sample rate or spacing range".into()));
    }
    let (a, b) = crate::measure::selection_range(sig, sel);
    let band = crate::measure::selection_band(sig, sel)
        .map_err(OpError::Invalid)?
        .unwrap_or_else(|| crate::measure::full_band(sig));
    let want = (sr / (p.min_spacing / 8.0)).log2().ceil().exp2() as usize;
    let seg = want
        .clamp(1024, 1 << 18)
        .min((b - a).max(2).next_power_of_two() / 2)
        .max(256);
    let wp = WelchParams {
        fft_size: seg,
        zero_pad: 1,
        window: sa_dsp::WindowKind::Hann,
        overlap: 0.5,
        averaging: Averaging::Mean,
    };
    let spec =
        welch(&sig.samples, (a, b), sr, &wp, &stage(progress, 0.0, 0.5)).map_err(|e| match e {
            sa_dsp::spectrum::SpectrumError::Cancelled => OpError::Cancelled,
            other => OpError::Invalid(other.to_string()),
        })?;
    let k0 = spec.bin_of(band.0).ceil().max(0.0) as usize;
    let k1 = (spec.bin_of(band.1).floor() as usize).min(spec.db.len() - 1);
    if k1 <= k0 + 8 {
        return Err(OpError::Invalid("the band is too narrow".into()));
    }
    let db = &spec.db[k0..=k1];
    let mut sorted: Vec<f32> = db.to_vec();
    sorted.sort_by(f32::total_cmp);
    let q = |f: f64| sorted[((sorted.len() - 1) as f64 * f).round() as usize];
    let (floor, level) = (q(0.10), q(0.95));
    // Midpoint, at most 10 dB below the level (the edge of the outer tones at ±Br is ≈ −10 dB,
    // which the formula BW = (N − 1)·dF + 2·Br assumes; clean records have a very low floor).
    let thr = ((floor + level) / 2.0).max(level - 10.0);
    let first = db.iter().position(|&v| v > thr).unwrap_or(0);
    let last = db.iter().rposition(|&v| v > thr).unwrap_or(db.len() - 1);
    let f_of = |i: usize| spec.freq(k0 + i);
    let occ_band = (f_of(first), f_of(last));
    // Comb: ACF of the mean-removed linear power over the occupied band.
    let pw: Vec<f64> = db[first..=last]
        .iter()
        .map(|&v| 10f64.powf(f64::from(v) / 10.0))
        .collect();
    let mean = pw.iter().sum::<f64>() / pw.len().max(1) as f64;
    let x: Vec<f64> = pw.iter().map(|v| v - mean).collect();
    let df = spec.df;
    let lag_lo = (p.min_spacing / df).floor().max(2.0) as usize;
    let lag_hi = ((p.max_spacing / df).ceil() as usize).min(x.len() / 2);
    if lag_hi <= lag_lo + 2 {
        return Err(OpError::Invalid(
            "the occupied band is too narrow for the spacing range".into(),
        ));
    }
    let r: Vec<f64> = (0..=lag_hi + 1)
        .map(|l| {
            x[..x.len() - l]
                .iter()
                .zip(&x[l..])
                .map(|(a, b)| a * b)
                .sum::<f64>()
                / (x.len() - l) as f64
        })
        .collect();
    let peaks: Vec<(usize, f64)> = (lag_lo..=lag_hi)
        .filter(|&l| r[l] > 0.0 && r[l] >= r[l - 1] && r[l] > r[l + 1])
        .map(|l| (l, r[l]))
        .collect();
    let best = peaks.iter().map(|p| p.1).fold(0.0f64, f64::max);
    let Some(&(l, _)) = peaks.iter().find(|p| p.1 >= 0.8 * best) else {
        return Err(OpError::Invalid("no comb of tones found".into()));
    };
    let (y0, y1, y2) = (r[l - 1], r[l], r[l + 1]);
    let den = y0 - 2.0 * y1 + y2;
    let frac = if den.abs() > 0.0 {
        (0.5 * (y0 - y2) / den).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    let d0 = (l as f64 + frac) * df;
    // Refine: the period d that maximizes the comb's fundamental |Σ x·e^{−j2πf/d}| within
    // ±15 % of the ACF lag (the fine structure of the tone spectra can shift the ACF peak).
    let comb = |d: f64| -> f64 {
        let (mut cr, mut ci) = (0.0, 0.0);
        for (i, v) in x.iter().enumerate() {
            let ph = std::f64::consts::TAU * f_of(first + i) / d;
            cr += v * ph.cos();
            ci += v * ph.sin();
        }
        cr.hypot(ci)
    };
    let steps = 600;
    let (mut spacing, mut best_c) = (d0, comb(d0));
    for i in 0..=steps {
        let d = d0 * (0.85 + 0.3 * i as f64 / steps as f64);
        if d < p.min_spacing || d > p.max_spacing {
            continue;
        }
        let c = comb(d);
        if c > best_c {
            best_c = c;
            spacing = d;
        }
    }
    // Golden-section polish around the grid maximum.
    let h = d0 * 0.3 / steps as f64;
    let (mut a, mut b) = (spacing - h, spacing + h);
    let g = (5f64.sqrt() - 1.0) / 2.0;
    for _ in 0..30 {
        let c1 = b - g * (b - a);
        let c2 = a + g * (b - a);
        if comb(c1) > comb(c2) {
            b = c2;
        } else {
            a = c1;
        }
    }
    let spacing = (a + b) / 2.0;
    if progress(0.6).is_break() {
        return Err(OpError::Cancelled);
    }
    // Comb phase: Σ P(f)·e^{−j2πf/dF} → tones at f0 + k·dF.
    let (mut cr, mut ci) = (0.0, 0.0);
    for (i, v) in x.iter().enumerate() {
        let f = f_of(first + i);
        let ph = std::f64::consts::TAU * f / spacing;
        cr += v * ph.cos();
        ci += v * ph.sin();
    }
    let f0 = (ci.atan2(cr) / std::f64::consts::TAU * spacing).rem_euclid(spacing);
    // Tones: the level of each grid point is the maximum within ±dF/4 (a short fragment's
    // spectrum scatters by a few dB from bin to bin, and the grid may drift by a bin over
    // many tones). The comb's ends are the outermost grid points above the occupied-band
    // threshold; between them every grid point at least TONE_OVER_FLOOR_DB above the floor
    // and at most TONE_BELOW_MEDIAN_DB below the median line level of the span is a channel
    // (a keyed tone idle or faded during a short fragment still is one — the span is what
    // BW = (N − 1)·dF + 2·Br measures — but a noise maximum in a gap of the comb is not).
    let peak_near = |f: f64| -> Option<f32> {
        let lo = spec.bin_of(f - spacing / 4.0).ceil().max(0.0) as usize;
        let hi = (spec.bin_of(f + spacing / 4.0).floor().max(0.0) as usize).min(spec.db.len() - 1);
        (lo <= hi).then(|| {
            spec.db[lo..=hi]
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max)
        })
    };
    let mut grid: Vec<(f64, f32)> = Vec::new();
    let mut k = ((occ_band.0 - f0) / spacing).floor() as i64 - 1;
    loop {
        let f = f0 + k as f64 * spacing;
        if f > occ_band.1 + spacing {
            break;
        }
        if f >= band.0
            && f <= band.1
            && let Some(v) = peak_near(f)
        {
            grid.push((f, v));
        }
        k += 1;
    }
    let tones: Vec<f64> = match (
        grid.iter().position(|g| g.1 > thr),
        grid.iter().rposition(|g| g.1 > thr),
    ) {
        (Some(i0), Some(i1)) => {
            let mut lv: Vec<f32> = grid[i0..=i1].iter().map(|g| g.1).collect();
            lv.sort_by(f32::total_cmp);
            let median = f64::from(lv[lv.len() / 2]);
            let min = (f64::from(floor) + TONE_OVER_FLOOR_DB).max(median - TONE_BELOW_MEDIAN_DB);
            grid[i0..=i1]
                .iter()
                .filter(|g| f64::from(g.1) >= min)
                .map(|g| g.0)
                .collect()
        }
        _ => Vec::new(),
    };
    // Br from the envelope (classical ADP).
    let adp = crate::measure::adp(
        sig,
        sel,
        &crate::measure::AdpParams {
            min_br: p.min_br,
            max_br: p.max_br,
            ..Default::default()
        },
        &stage(progress, 0.6, 1.0),
    );
    let br = match adp {
        Ok(r) => r.best.map(|c| c.br),
        Err(OpError::Cancelled) => return Err(OpError::Cancelled),
        Err(_) => None,
    };
    let bw = occ_band.1 - occ_band.0;
    let _ = matches!(sig.samples, Samples::Real(_));
    // Contrast: levels on the grid against halfway between (linear power means, in dB).
    let (mut on, mut off, mut n_on, mut n_off) = (0.0f64, 0.0f64, 0usize, 0usize);
    let mut k = ((occ_band.0 - f0) / spacing).ceil() as i64;
    loop {
        let f = f0 + k as f64 * spacing;
        if f > occ_band.1 {
            break;
        }
        if let Some(v) = spec.level_at(f) {
            on += 10f64.powf(f64::from(v) / 10.0);
            n_on += 1;
        }
        let h = f + spacing / 2.0;
        if h <= occ_band.1
            && let Some(v) = spec.level_at(h)
        {
            off += 10f64.powf(f64::from(v) / 10.0);
            n_off += 1;
        }
        k += 1;
    }
    let contrast_db = if n_on > 0 && n_off > 0 && off > 0.0 {
        10.0 * ((on / n_on as f64) / (off / n_off as f64)).log10()
    } else {
        0.0
    };
    let formula = br.map(|b| (bw - 2.0 * b) / spacing + 1.0);
    let channels_n = formula.filter(|n| *n >= 1.0).map(|n| n.round() as usize);
    let mut warnings = Vec::new();
    if contrast_db < MIN_CONTRAST_DB {
        warnings.push(format!(
            "weak comb: the tones are only {contrast_db:.1} dB above the gaps between them \
             (white noise ≈ 0 dB, a tone comb ≳ 3 dB) — noise, a single carrier or OFDM with a cyclic prefix \
             (try `ofdm find-ct`)"
        ));
    }
    if tones.len() < 3 {
        warnings.push(format!("only {} tones on the grid", tones.len()));
    }
    if br.is_none() {
        warnings.push(
            "no clock line on the envelope (Br): N cannot be checked against \
             BW = (N − 1)·dF + 2·Br — a line spectrum of a periodic signal looks like a comb too"
                .into(),
        );
    }
    if let (Some(n), Some(b)) = (formula, br) {
        if n < 1.0 {
            warnings.push(format!(
                "N = (BW − 2·Br)/dF + 1 = {n:.1} < 1: Br {b:.3} Bd and dF {spacing:.3} Hz do \
                 not fit the band {bw:.1} Hz (Br is probably not the tone keying rate)"
            ));
        } else if b > 2.0 * spacing {
            warnings.push(format!(
                "Br {b:.3} Bd exceeds 2·dF ({:.3} Hz): the tones would overlap, Br is probably \
                 not the tone keying rate",
                2.0 * spacing
            ));
        }
        let c = tones.len() as f64;
        if n >= 1.0 && (n - c).abs() > (0.25 * c).max(2.0) {
            warnings.push(format!(
                "N {} from the formula and {} tones counted disagree",
                n.round(),
                tones.len()
            ));
        }
    }
    Ok(PseudoOfdmResult {
        channels_n,
        contrast_db,
        // The no-Br warning alone does not reject a VFT-like comb (module docs).
        plausible: warnings.len()
            == usize::from(
                br.is_none()
                    && contrast_db >= NO_BR_MIN_CONTRAST_DB
                    && spacing >= NO_BR_MIN_SPACING_HZ
                    && tones.len() <= NO_BR_MAX_TONES,
            ),
        warnings,
        spacing_hz: spacing,
        br,
        band: occ_band,
        bandwidth_hz: bw,
        channels_formula: formula,
        channels_counted: tones.len(),
        tones_hz: (
            tones.first().copied().unwrap_or(0.0),
            tones.last().copied().unwrap_or(0.0),
        ),
        resolution_hz: df,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use sa_gen::{PseudoOfdmParams, add_awgn, pseudo_ofdm as gen_pseudo};

    #[test]
    fn mt63_like() {
        let g = PseudoOfdmParams::mt63_like(20.0);
        let x = add_awgn(&gen_pseudo(&g), 25.0, 4);
        let s = Signal::new(x, 8000.0, "mt63");
        let sel = Selection::default().with_freq(300.0, 1700.0);
        let r = pseudo_ofdm(
            &s,
            &sel,
            &PseudoParams {
                min_br: Some(3.0),
                max_br: Some(40.0),
                ..Default::default()
            },
            &sa_dsp::no_progress,
        )
        .unwrap();
        assert!((r.spacing_hz - 15.625).abs() < 0.3, "{r:?}");
        let br = r.br.unwrap();
        assert!((br - 10.0).abs() < 0.05, "Br {br}");
        assert!(r.channels_counted.abs_diff(64) <= 1, "{r:?}");
        let n = r.channels_formula.unwrap();
        assert!((n - 64.0).abs() < 4.0, "N {n}");
        assert!(r.channels_n.unwrap().abs_diff(64) <= 4, "{r:?}");
        assert!(r.plausible, "{r:?}");
        assert!(r.contrast_db > 2.5, "{r:?}");
    }

    /// A deep comb without Br (parallel tones with no common clock line in the Br range)
    /// keeps the no-Br warning but stays plausible.
    #[test]
    fn deep_comb_without_br_is_plausible() {
        let tones: Vec<(f64, f64, f64)> = (0..8)
            .map(|k| (900.0 + 300.0 * f64::from(k), 0.1, 0.7 * f64::from(k * k)))
            .collect();
        let x = add_awgn(&sa_gen::multitone(8000.0, 8000 * 8, &tones), 30.0, 5);
        let s = Signal::new(x, 8000.0, "vft");
        let sel = Selection::default().with_freq(700.0, 3200.0);
        let p = PseudoParams {
            min_br: Some(3.0),
            max_br: Some(100.0),
            ..Default::default()
        };
        let r = pseudo_ofdm(&s, &sel, &p, &sa_dsp::no_progress).unwrap();
        assert!((r.spacing_hz - 300.0).abs() < 2.0, "{r:?}");
        assert!(r.contrast_db >= NO_BR_MIN_CONTRAST_DB, "{r:?}");
        assert!(r.br.is_none(), "{r:?}");
        assert!(
            r.warnings.iter().any(|w| w.contains("no clock line")),
            "{r:?}"
        );
        assert!(r.plausible, "{r:?}");
        // A dense line spectrum (a repeated 80 ms sequence: lines 12.5 Hz apart) without Br
        // is not taken for parallel tones.
        let lines: Vec<(f64, f64, f64)> = (0..120)
            .map(|k| (600.0 + 12.5 * f64::from(k), 0.03, 0.9 * f64::from(k * k)))
            .collect();
        let x = add_awgn(&sa_gen::multitone(8000.0, 8000 * 8, &lines), 30.0, 6);
        let s = Signal::new(x, 8000.0, "lines");
        let sel = Selection::default().with_freq(500.0, 2200.0);
        let p = PseudoParams {
            min_br: Some(3.0),
            max_br: Some(10.0),
            ..Default::default()
        };
        let r = pseudo_ofdm(&s, &sel, &p, &sa_dsp::no_progress).unwrap();
        assert!((r.spacing_hz - 12.5).abs() < 0.5, "{r:?}");
        assert!(r.br.is_none() && !r.plausible, "{r:?}");
    }

    /// A comb of 24 steady tones with 6 missing in the middle: the noise in the gap is no
    /// channel (18 counted).
    #[test]
    fn gap_in_the_comb_is_not_counted() {
        let tones: Vec<(f64, f64, f64)> = (0..24)
            .filter(|k| !(9..15).contains(k))
            .map(|k| (1000.0 + 50.0 * f64::from(k), 0.05, 0.7 * f64::from(k * k)))
            .collect();
        let x = add_awgn(&sa_gen::multitone(8000.0, 8000 * 4, &tones), 25.0, 8);
        let s = Signal::new(x, 8000.0, "gap");
        let sel = Selection::default().with_freq(900.0, 2300.0);
        let r = pseudo_ofdm(&s, &sel, &PseudoParams::default(), &sa_dsp::no_progress).unwrap();
        assert!((r.spacing_hz - 50.0).abs() < 1.0, "{r:?}");
        assert_eq!(r.channels_counted, 18, "{r:?}");
    }

    /// White noise is no tone comb: low contrast, marked implausible with a warning.
    #[test]
    fn noise_is_implausible() {
        let x = sa_gen::white_noise(8000 * 8, 0.1, false, 7);
        let s = Signal::new(x, 8000.0, "noise");
        let sel = Selection::default().with_freq(300.0, 3000.0);
        match pseudo_ofdm(&s, &sel, &PseudoParams::default(), &sa_dsp::no_progress) {
            Ok(r) => {
                assert!(!r.plausible, "{r:?}");
                assert!(r.contrast_db < MIN_CONTRAST_DB, "{r:?}");
                assert!(r.warnings.iter().any(|w| w.contains("weak comb")), "{r:?}");
                assert!(r.channels_n.is_none_or(|n| n >= 1));
            }
            // No comb at all is a correct answer too.
            Err(e) => assert!(e.to_string().contains("comb"), "{e}"),
        }
    }
}
