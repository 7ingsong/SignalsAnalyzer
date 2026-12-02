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
//!   `N = (BW − 2·Br)/dF + 1`, and the tones of the comb grid (phase of the comb) above the
//!   threshold are counted directly.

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
}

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
    let mut tones = Vec::new();
    let mut k = ((occ_band.0 - f0) / spacing).floor() as i64 - 1;
    loop {
        let f = f0 + k as f64 * spacing;
        if f > occ_band.1 + spacing {
            break;
        }
        if let Some(v) = spec.level_at(f)
            && v > thr
            && f >= band.0
            && f <= band.1
        {
            tones.push(f);
        }
        k += 1;
    }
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
    Ok(PseudoOfdmResult {
        spacing_hz: spacing,
        br,
        band: occ_band,
        bandwidth_hz: bw,
        channels_formula: br.map(|b| (bw - 2.0 * b) / spacing + 1.0),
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
    }
}
