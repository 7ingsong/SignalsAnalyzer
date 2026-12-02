//! Involution / Harmonics module (H-1…H-3): spectrum of the selection raised to the power N,
//! its carrier line `N·Fc`, the clock sidelines `N·Fc ± Br` and a suggested n-Ary.
//!
//! # Algorithm
//! 1. The V fragment is turned into the analytic signal `z` of the H band (whole band without
//!    H markers), mixed by the band centre `f₀` to 0 Hz and resampled to
//!    `sr_w = 1.25·N·B` (B = H bandwidth), so that the whole spectrum of `z^N` (width N·B) is
//!    represented without wrap-around: the line `N·(Fc − f₀)` is then unambiguous.
//! 2. `w = z^N` with amplitude normalization ([`Normalize`], default `z^N/|z|^(N−1)`), and its
//!    averaged spectrum (Blackman-Harris, segments of up to 2¹⁶). The display frequency is
//!    `N·f₀ + f`, i.e. the frequency of `z^N` of the original signal: lines at `N·Fc`.
//! 3. **Line:** the most prominent peak within `±N·B/2`, refined by Measurement of Freq
//!    ([`sa_dsp::measure::line`], ±3 bins; H-3) on `w`. With pulse shaping `z^N` has a comb
//!    `N·Fc + k·Br` that is almost flat for PSK-16 (α ≤ 0.35), so the strongest peak can be a
//!    sideline: the comb member that is the carrier is chosen by
//!    [`crate::phaseplane::comb_centre`] — triplet evidence plus the decision-free spectral
//!    centroid of `z` (smoothed spectrum, threshold at most 10 dB below its top, so an H
//!    band that fits the signal tightly does not bias it; accurate to a few Hz, the ambiguity
//!    is Br/N); the ±3-member search is centred on the comb member nearest `N·centroid`
//!    (measured, not extrapolated: m₀ + k·Br accumulates k times the error of Br). For N ≤ 8
//!    the symmetric pair `N·Fc ± Br` is extra evidence: a strongest line
//!    with a balanced pair and a 6 dB better triplet is not moved to a candidate whose pair
//!    is lopsided (a sideline). `Fc = f_line / N`, the
//!    line's uncertainty divided by N (≈ 1e-3 Hz for a clean 10 s record; target ≤ 0.01/N).
//! 4. **Sidelines:** the strongest symmetric pair of peaks `f_line ± Δ` (Δ from 10 symbols
//!    per fragment to B), each refined; `Br = (f₊ − f₋)/2`.
//! 5. **Clear line:** Measurement of Freq status Ok and an SNR at least [`CLEAR_MARGIN_DB`]
//!    (3 dB) above the significance level of the searched band — relative to the noise
//!    floor, so the weak lines of PSK-16 (≈ 22 dB, share ≈ 0.002) count while noise peaks
//!    (≤ 11 dB in the tests) do not. The share `|⟨w·e^{−jωn}⟩|² / ⟨|w|²⟩` is reported.
//! 6. **MSK / GMSK** (§13.7): two comparable lines with nothing at their midpoint
//!    ([`LinePair`]): `N·Fc ± N·Br/4`. [`auto`] reports them as MSK/GMSK-like (carrier =
//!    centre / N, Br = 2·spacing/N) instead of an n-Ary.
//! 7. **Suggested n-Ary** ([`auto`]): the smallest N in [`AUTO_ORDERS`] with a clear line
//!    (BPSK → 2, QPSK → 4, PSK-8 → 8, PSK-16 → 16). QAM-16 also gives 4 but with a much
//!    weaker line (share ≈ 0.03 against ≈ 0.3 for QPSK, RRC 0.35 at 20 dB SNR); below
//!    [`QAM_SHARE`] at N = 4 the result hints at QAM. If an order fails (e.g. too many
//!    samples), the orders found so far are returned.

use sa_core::{Samples, Selection, Signal};
use sa_dsp::involution::{self, Normalize};
use sa_dsp::measure::{self, LineMeasurement};
use sa_dsp::progress::{Progress, stage};
use sa_dsp::resample::{ResampleParams, Resampler};
use sa_dsp::spectrum::{self, Averaging, PeakRanking, PowerSpectrum, WelchParams};
use sa_dsp::{WindowKind, detect, pointwise};
use serde::Serialize;

use crate::measure::{full_band, selection_band, selection_range};
use crate::ops::OpError;

/// Orders tried by [`auto`].
pub const AUTO_ORDERS: [u32; 4] = [2, 4, 8, 16];
/// Line share at N = 4 below which the signal is probably QAM rather than QPSK.
pub const QAM_SHARE: f64 = 0.12;
/// Longest fragment analysed (samples after resampling to `sr_w`).
pub const MAX_HARMONICS_SAMPLES: usize = 1 << 23;

/// Parameters of [`harmonics`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct HarmonicsParams {
    /// Power N (H-1), ≥ 1.
    pub n: u32,
    /// Amplitude normalization before powering.
    #[serde(skip)]
    pub normalize: Normalize,
    /// Largest spectrum segment (power of two).
    pub fft_size: usize,
}

impl Default for HarmonicsParams {
    fn default() -> Self {
        HarmonicsParams {
            n: 4,
            normalize: Normalize::Magnitude,
            fft_size: 1 << 16,
        }
    }
}

/// The carrier line of `z^N`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct HarmonicLine {
    /// Frequency of the line `N·Fc` (Hz, document frequency of `z^N`).
    pub freq_n: f64,
    /// Carrier `freq_n / N`.
    pub carrier: f64,
    /// Uncertainty of `carrier` (Hz, ≈ 95 %).
    pub uncertainty: f64,
    /// SNR of the line in its bin, dB.
    pub snr_db: f64,
    /// Share of the power of `z^N` in the line (0…1).
    pub share: f64,
    /// Measurement of Freq status is Ok.
    pub ok: bool,
    /// Clear line: Measurement of Freq status Ok and an SNR at least [`CLEAR_MARGIN_DB`] above
    /// the significance level of the searched band (relative to the noise floor, so weak
    /// lines of PSK-16 count).
    pub clear: bool,
}

/// Two comparable lines `N·Fc ± N·Br/4` without a line between them: the X^N signature of
/// MSK / GMSK (frequency deviation ±Br/4), not of PSK.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct LinePair {
    /// The two lines (display frequencies of z^N).
    pub lines: (f64, f64),
    /// Carrier: centre of the pair divided by N.
    pub carrier: f64,
    /// Spacing of the lines (Hz of z^N).
    pub spacing: f64,
    /// Br = 2·spacing/N (MSK modulation index ½).
    pub br: f64,
}

/// Two comparable peaks (levels within 6 dB, the next one ≥ 10 dB less prominent) at least
/// `lo` apart, with nothing at their midpoint within 15 dB of their prominence.
fn line_pair(spec: &PowerSpectrum, reach: f64, lo: f64) -> Option<(f64, f64)> {
    let pk = spec.peaks_by(
        6,
        Some((-reach, reach)),
        None,
        PeakRanking::Prominence,
        sa_dsp::spectrum::DEFAULT_MIN_PROMINENCE_DB,
    );
    let top = pk
        .iter()
        .map(|p| p.level_db)
        .fold(f64::NEG_INFINITY, f64::max);
    let pk: Vec<_> = pk
        .into_iter()
        .filter(|p| p.level_db >= top - 40.0)
        .collect();
    let (p1, p2) = (pk.first()?, pk.get(1)?);
    if (p1.level_db - p2.level_db).abs() > 6.0 || (p1.freq - p2.freq).abs() < lo {
        return None;
    }
    let weaker = p1.prominence_db.min(p2.prominence_db);
    if pk.get(2).is_some_and(|p3| p3.prominence_db > weaker - 10.0) {
        return None;
    }
    // No line at the midpoint (the continuous hump there may stand a few dB above its
    // surroundings, a line would be comparable to the pair).
    let mid = (p1.freq + p2.freq) / 2.0;
    if spec.prominence_near(mid, 4) > weaker - 15.0 {
        return None;
    }
    Some((p1.freq.min(p2.freq), p1.freq.max(p2.freq)))
}

/// Margin above the significance level of the band for a *clear* line, dB.
pub const CLEAR_MARGIN_DB: f64 = 3.0;

/// Result of [`harmonics`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct HarmonicsResult {
    /// Power N.
    pub n: u32,
    /// Spectrum of `z^N` (baseband frequencies; add `offset_hz` for the display axis).
    #[serde(skip)]
    pub spectrum: PowerSpectrum,
    /// `N·f₀`: display frequency of baseband 0 Hz.
    pub offset_hz: f64,
    /// Strongest line.
    pub line: Option<HarmonicLine>,
    /// Clock sidelines `(f₋, f₊)` (display frequencies).
    pub sidelines: Option<(f64, f64)>,
    /// Br from the sidelines.
    pub br: Option<f64>,
    /// A symmetric line pair without a centre line (MSK / GMSK, §13.7).
    pub pair: Option<LinePair>,
    /// H band used (Hz).
    pub band: (f64, f64),
    /// Samples analysed `[start, end)`.
    pub range: (usize, usize),
    /// Sample rate of `z^N`.
    pub sr_w: f64,
}

/// The prepared signal of [`harmonics`]: `z` at baseband (mixed by `f₀`) at `sr_w`.
#[derive(Debug, Clone)]
pub struct Prepared {
    z: Vec<sa_core::Complex32>,
    sr_w: f64,
    f0: f64,
    band: (f64, f64),
    range: (usize, usize),
    n: u32,
}

/// Step 1 of the module docs for order `n`.
pub fn prepare(
    sig: &Signal,
    sel: &Selection,
    n: u32,
    progress: Progress<'_>,
) -> Result<Prepared, OpError> {
    prepare_for(sig, sel, n, None, progress)
}

/// [`prepare`]; with `carrier`, `sr_w = 1.25·N·(B + 2·|carrier − f₀|)` so that the N-th power
/// relative to that carrier does not wrap around either.
fn prepare_for(
    sig: &Signal,
    sel: &Selection,
    n: u32,
    carrier: Option<f64>,
    progress: Progress<'_>,
) -> Result<Prepared, OpError> {
    let sr = sig.info.sample_rate;
    if !(sr.is_finite() && sr > 0.0) {
        return Err(OpError::Invalid(
            "the signal has no valid sample rate".into(),
        ));
    }
    let n = n.max(1);
    let range = selection_range(sig, sel);
    if range.1 - range.0 < 256 {
        return Err(OpError::Invalid("the fragment is too short".into()));
    }
    let hband = selection_band(sig, sel).map_err(OpError::Invalid)?;
    let band = hband.unwrap_or_else(|| full_band(sig));
    let bw = band.1 - band.0;
    let frag = pointwise::copy_range(&sig.samples, range);
    let z = detect::analytic(&frag, sr, hband, None, &stage(progress, 0.0, 0.4))?;
    let f0 = detect::band_centre(&frag, sr, hband);
    drop(frag);
    let mixed: Vec<sa_core::Complex32> = z
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let m = sa_dsp::spectral::phasor(i, -f0, sr);
            let a = sa_dsp::fir::C64::new(f64::from(v.re), f64::from(v.im)) * m;
            sa_core::Complex32::new(a.re as f32, a.im as f32)
        })
        .collect();
    drop(z);
    let reach = bw + carrier.map_or(0.0, |c| 2.0 * (c - f0).abs());
    let target = 1.25 * f64::from(n) * reach;
    let (z, sr_w) = if (target / sr - 1.0).abs() < 0.05 {
        (mixed, sr)
    } else {
        let out_len = sa_dsp::resample::resampled_len(mixed.len(), sr, target);
        if out_len > MAX_HARMONICS_SAMPLES {
            return Err(OpError::Invalid(format!(
                "the selection is too long for X^{n} ({out_len} samples after resampling); \
                 select a shorter V fragment or a narrower H band"
            )));
        }
        let r = Resampler::new(sr, target, &ResampleParams::default());
        (
            r.process_complex(&mixed, &stage(progress, 0.4, 0.8))?,
            target,
        )
    };
    Ok(Prepared {
        z,
        sr_w,
        f0,
        band,
        range,
        n,
    })
}

/// H-1: spectrum of `z^N` of the V × H selection with its line and sidelines.
pub fn harmonics(
    sig: &Signal,
    sel: &Selection,
    params: &HarmonicsParams,
    progress: Progress<'_>,
) -> Result<HarmonicsResult, OpError> {
    let prep = prepare(sig, sel, params.n, &stage(progress, 0.0, 0.7))?;
    let r = analyse(&prep, params, &stage(progress, 0.7, 1.0));
    let _ = progress(1.0);
    r
}

/// Steps 2–5 on a prepared signal.
pub fn analyse(
    prep: &Prepared,
    params: &HarmonicsParams,
    progress: Progress<'_>,
) -> Result<HarmonicsResult, OpError> {
    let n = prep.n;
    let w = involution::power(&prep.z, n, params.normalize);
    let len = w.len();
    let x: Samples = w.into();
    let fft = len
        .next_power_of_two()
        .clamp(256, params.fft_size.clamp(256, spectrum::MAX_SEGMENT));
    let wp = WelchParams {
        fft_size: fft,
        zero_pad: 2,
        window: WindowKind::BlackmanHarris,
        overlap: 0.5,
        averaging: Averaging::Mean,
    };
    let spec =
        spectrum::welch(&x, (0, len), prep.sr_w, &wp, &stage(progress, 0.0, 0.6)).map_err(|e| {
            match e {
                spectrum::SpectrumError::Cancelled => OpError::Cancelled,
                spectrum::SpectrumError::Invalid(m) => OpError::Invalid(m),
            }
        })?;
    let bw = prep.band.1 - prep.band.0;
    let reach = (f64::from(n) * bw / 2.0).min(prep.sr_w / 2.0);
    let offset = f64::from(n) * prep.f0;
    let seg_bin = prep.sr_w / spec.seg_len.max(1) as f64;
    let dur = len as f64 / prep.sr_w;
    let lo = (10.0 / dur).max(3.0 * seg_bin);
    let clear_db = sa_dsp::measure::significance_db(2.0 * reach / seg_bin) + CLEAR_MARGIN_DB;
    let fine = |f: f64| {
        measure::line(
            &x,
            (0, len),
            prep.sr_w,
            (f - 3.0 * seg_bin, f + 3.0 * seg_bin),
            &sa_dsp::no_progress,
        )
        .ok()
        .flatten()
    };
    let to_line = |m: &LineMeasurement| {
        let ok = m.status.is_ok();
        HarmonicLine {
            freq_n: offset + m.freq,
            carrier: (offset + m.freq) / f64::from(n),
            uncertainty: m.uncertainty_hz / f64::from(n),
            snr_db: m.snr_db,
            share: line_share(&x, prep.sr_w, m.freq),
            ok,
            clear: ok && m.snr_db >= clear_db,
        }
    };
    // MSK / GMSK (§13.7): a symmetric pair without a centre line.
    let pair = line_pair(&spec, reach, lo).and_then(|(a, b)| {
        let (ma, mb) = (fine(a)?, fine(b)?);
        (ma.status.is_ok() && mb.status.is_ok()).then(|| {
            let mid = (ma.freq + mb.freq) / 2.0;
            let spacing = (mb.freq - ma.freq).abs();
            LinePair {
                lines: (offset + ma.freq, offset + mb.freq),
                carrier: (offset + mid) / f64::from(n),
                spacing,
                br: 2.0 * spacing / f64::from(n),
            }
        })
    });
    let top = spec
        .peaks_by(
            1,
            Some((-reach, reach)),
            None,
            PeakRanking::Prominence,
            f64::NEG_INFINITY,
        )
        .first()
        .copied();
    let mut line = None;
    let mut sidelines = None;
    let mut br = None;
    if let Some(pk) = top
        && let Some(m0) = fine(pk.freq)
    {
        let _ = progress(0.7);
        let mut m = m0;
        // The strongest peak can be a clock sideline of a comb N·Fc + k·Br (PSK-16 with
        // α ≤ 0.35 has an almost flat comb): choose the comb member that is the carrier with
        // the triplet evidence and the decision-free spectral centroid of z.
        let spacing = side_pair(&spec, &x, prep.sr_w, m0.freq, (lo, bw), seg_bin)
            .map(|(a, b)| (b.freq - a.freq) / 2.0)
            .or_else(|| comb_spacing(&spec, m0.freq, reach, (lo, bw), seg_bin));
        if m0.status.is_ok()
            && let Some(d) = spacing
        {
            let nsym = (dur * d).max(1.0);
            let coarse = signal_centroid(&prep.z, prep.sr_w, bw / 2.0)
                .unwrap_or_else(|| crate::phaseplane::coarse_offset(&prep.z, prep.sr_w));
            let sigma = (0.25 * d / nsym.sqrt()).max(1e-3 * d);
            let w = x.as_complex().unwrap_or(&[]);
            // comb_centre looks at ±3 members: centre its search on the member nearest the
            // decision-free estimate N·coarse (the most prominent peak of a flat PSK-16 comb
            // can be 4 members out with a tight H band). The anchor is measured there (m0 +
            // k·d carries k times the error of d, enough to land on a null of the line's
            // DTFT for k = 4 over a few seconds) and used only if the measurement is Ok and
            // the strongest line m0 does not clearly dominate it: an adjacent interferer can
            // pull the centroid several Br away, and m0 must then stay a candidate.
            let guess = m0.freq + ((f64::from(n) * coarse - m0.freq) / d).round() * d;
            let anchor = if guess.abs() <= reach && (guess - m0.freq).abs() > 0.5 * d {
                measure::line(
                    &x,
                    (0, len),
                    prep.sr_w,
                    (guess - 0.25 * d, guess + 0.25 * d),
                    &sa_dsp::no_progress,
                )?
                .filter(|l| l.status.is_ok())
                .map(|l| l.freq)
                .filter(|&a| {
                    triplet(w, prep.sr_w, m0.freq, d)
                        < crate::phaseplane::COMB_CLEAR_RATIO * triplet(w, prep.sr_w, a, d)
                })
                .unwrap_or(m0.freq)
            } else {
                m0.freq
            };
            let c = crate::phaseplane::comb_centre(
                w,
                prep.sr_w,
                anchor,
                d,
                f64::from(n),
                coarse,
                sigma,
                None,
                |c| c.abs() <= reach,
            );
            // Symmetric-pair evidence (SA: the carrier line stands between its two clock
            // sidelines): the strongest line keeps its place when its pair N·Fc ± Br is
            // balanced while the moved-to candidate's is lopsided (a sideline N·Fc − Br has
            // the carrier on one side and the weak N·Fc − 2·Br on the other).
            // Only for N ≤ 8 and when the strongest line's triplet evidence also clearly
            // (6 dB) beats the candidate's: in the flat comb of PSK-16 at N = 16 the members'
            // pairs scatter with noise (a true centre was measured lopsided by > 10 dB) and the
            // decision-free centroid has to decide.
            let keep = n <= PAIR_GUARD_MAX_N
                && triplet(w, prep.sr_w, m0.freq, d)
                    >= TRIPLET_MARGIN * triplet(w, prep.sr_w, c, d)
                && pair_balanced(w, prep.sr_w, m0.freq, d, PAIR_BALANCED)
                && !pair_balanced(w, prep.sr_w, c, d, PAIR_LOPSIDED);
            if (c - m0.freq).abs() > 0.5 * d
                && !keep
                && let Some(mc) = measure::line(
                    &x,
                    (0, len),
                    prep.sr_w,
                    (c - 0.25 * d, c + 0.25 * d),
                    &sa_dsp::no_progress,
                )?
            {
                m = mc;
            }
        }
        line = Some(to_line(&m));
        if m.status.is_ok()
            && let Some((a, b)) = side_pair(&spec, &x, prep.sr_w, m.freq, (lo, bw), seg_bin)
        {
            sidelines = Some((offset + a.freq, offset + b.freq));
            br = Some((b.freq - a.freq) / 2.0);
        }
    }
    let _ = progress(1.0);
    Ok(HarmonicsResult {
        n,
        spectrum: spec,
        offset_hz: offset,
        line,
        sidelines,
        br,
        pair,
        band: prep.band,
        range: prep.range,
        sr_w: prep.sr_w,
    })
}

/// Spacing of a line comb through `f` (comb members of PSK-16 at N = 16 stand only a few dB
/// out): the smallest distance `d ∈ [lo, hi]` from `f` to a peak (≥ 3 dB prominence) that is
/// confirmed by another member at `f ± 2d` or on the opposite side `f ∓ d`.
fn comb_spacing(
    spec: &PowerSpectrum,
    f: f64,
    reach: f64,
    (lo, hi): (f64, f64),
    bin: f64,
) -> Option<f64> {
    let pk: Vec<f64> = spec
        .peaks_by(
            24,
            Some((-reach, reach)),
            None,
            PeakRanking::Prominence,
            3.0,
        )
        .iter()
        .map(|p| p.freq)
        .collect();
    let tol = 3.0 * bin;
    let has = |x: f64| pk.iter().any(|p| (p - x).abs() <= tol.max(1e-3 * x.abs()));
    let mut ds: Vec<f64> = pk
        .iter()
        .map(|p| p - f)
        .filter(|d| d.abs() >= lo && d.abs() <= hi)
        .collect();
    ds.sort_by(|a, b| a.abs().total_cmp(&b.abs()));
    ds.into_iter()
        .find(|&d| has(f + 2.0 * d) || has(f - d))
        .map(f64::abs)
}

/// Spectral centroid (Hz) of `z` from the in-band (`±half`) part of its spectrum that stands
/// out of the in-band noise floor, so that noise filling a wide or clipped H band does not
/// pull it to the band centre. `None` if no bin qualifies.
///
/// The spectrum is first smoothed over [`CENTROID_SMOOTH`] of the in-band bins (a raw Welch
/// periodogram of a PSK signal scatters by several dB from bin to bin). The noise floor is
/// the 20th percentile of the smoothed in-band bins and the threshold
/// `max(floor + 10 dB, top − 30 dB)`, but at most `top − CENTROID_SPAN_DB`: when the H band
/// fits the signal tightly (e.g. ±850 Hz around an 8-PSK of ±810 Hz) the 20th percentile is
/// the signal itself, `floor + 10 dB` would lie above most of it, and the centroid of the few
/// remaining random spectral peaks was off by up to ≈ Br/10 — enough for
/// [`crate::phaseplane::comb_centre`] to pick the clock sideline `N·Fc − Br` (Fc off by Br/N).
fn signal_centroid(z: &[sa_core::Complex32], sr: f64, half: f64) -> Option<f64> {
    let x: Samples = z.to_vec().into();
    let wp = WelchParams {
        fft_size: z.len().next_power_of_two().clamp(256, 1 << 14),
        zero_pad: 1,
        window: WindowKind::Hann,
        overlap: 0.5,
        averaging: Averaging::Mean,
    };
    let s = spectrum::welch(&x, (0, z.len()), sr, &wp, &sa_dsp::no_progress).ok()?;
    let inband: Vec<(f64, f64)> = (0..s.db.len())
        .map(|k| (s.freq(k), 10f64.powf(f64::from(s.db[k]) / 10.0)))
        .filter(|(f, _)| f.abs() <= half)
        .collect();
    if inband.len() < 8 {
        return None;
    }
    // Moving average of the power over a fraction of the band (odd width, centred).
    let w = ((inband.len() as f64 * CENTROID_SMOOTH) as usize / 2).max(1);
    let mut cum = Vec::with_capacity(inband.len() + 1);
    cum.push(0.0);
    for &(_, p) in &inband {
        cum.push(cum[cum.len() - 1] + p);
    }
    let smooth: Vec<(f64, f64)> = (0..inband.len())
        .map(|k| {
            let (a, b) = (k.saturating_sub(w), (k + w + 1).min(inband.len()));
            let p = (cum[b] - cum[a]) / (b - a) as f64;
            (inband[k].0, 10.0 * p.max(1e-300).log10())
        })
        .collect();
    let mut lv: Vec<f64> = smooth.iter().map(|p| p.1).collect();
    lv.sort_by(f64::total_cmp);
    let top = lv[lv.len() - 1];
    let thr = (lv[lv.len() / 5] + 10.0)
        .max(top - 30.0)
        .min(top - CENTROID_SPAN_DB);
    let (mut sw, mut sf) = (0.0, 0.0);
    for &(f, db) in &smooth {
        if db >= thr {
            let p = 10f64.powf(db / 10.0);
            sw += p;
            sf += p * f;
        }
    }
    (sw > 0.0).then(|| sf / sw)
}

/// Largest N for which the symmetric-pair guard of [`analyse`] applies (combs with a clear
/// centre; PSK-16 at N = 16 is flat).
const PAIR_GUARD_MAX_N: u32 = 8;
/// Amplitude ratio (6 dB) up to which the two sidelines `f ± br` of a carrier line count as
/// a balanced pair.
const PAIR_BALANCED: f64 = 2.0;
/// Triplet-evidence ratio (6 dB) by which the strongest line must beat the candidate for the
/// symmetric-pair guard of [`analyse`].
const TRIPLET_MARGIN: f64 = 2.0;
/// Amplitude ratio (10 dB) beyond which a candidate's pair is lopsided (it is a sideline).
const PAIR_LOPSIDED: f64 = 3.162_277_7;

/// Triplet evidence `|A(f)| + 2·min(|A(f − br)|, |A(f + br)|)` of a carrier candidate (as in
/// [`crate::phaseplane::comb_centre`]).
fn triplet(w: &[sa_core::Complex32], sr: f64, f: f64, br: f64) -> f64 {
    let a = |x: f64| crate::phaseplane::dtft(w, sr, x).norm();
    a(f) + 2.0 * a(f - br).min(a(f + br))
}

/// The lines `f − br` and `f + br` of `w` are within `ratio` of each other (amplitude).
fn pair_balanced(w: &[sa_core::Complex32], sr: f64, f: f64, br: f64, ratio: f64) -> bool {
    let a = crate::phaseplane::dtft(w, sr, f - br).norm();
    let b = crate::phaseplane::dtft(w, sr, f + br).norm();
    a.max(b) <= ratio * a.min(b)
}

/// Smoothing width of [`signal_centroid`], fraction of the in-band bins.
const CENTROID_SMOOTH: f64 = 1.0 / 64.0;
/// The centroid's threshold is at least this far below the (smoothed) top, dB.
const CENTROID_SPAN_DB: f64 = 10.0;

/// `|⟨w·e^{−j2πfn/sr}⟩|² / ⟨|w|²⟩`.
fn line_share(x: &Samples, sr: f64, f: f64) -> f64 {
    let Some(w) = x.as_complex() else {
        return 0.0;
    };
    let mut acc = sa_dsp::fir::C64::new(0.0, 0.0);
    let mut p = 0.0;
    for (i, v) in w.iter().enumerate() {
        let c = sa_dsp::fir::C64::new(f64::from(v.re), f64::from(v.im));
        acc += c * sa_dsp::spectral::phasor(i, -f, sr);
        p += c.norm_sqr();
    }
    let n = w.len().max(1) as f64;
    if p > 0.0 {
        (acc.norm_sqr() / (n * n)) / (p / n)
    } else {
        0.0
    }
}

/// Strongest symmetric pair `f ± Δ`, `Δ ∈ [lo, hi]`, refined.
fn side_pair(
    spec: &PowerSpectrum,
    x: &Samples,
    sr: f64,
    f: f64,
    (lo, hi): (f64, f64),
    bin: f64,
) -> Option<(LineMeasurement, LineMeasurement)> {
    if hi <= lo {
        return None;
    }
    let thr = crate::measure::line_threshold_db((hi - lo) / bin);
    let up = spec.peaks_by(
        16,
        Some((f + lo, f + hi)),
        None,
        PeakRanking::Prominence,
        thr,
    );
    let down = spec.peaks_by(
        16,
        Some((f - hi, f - lo)),
        None,
        PeakRanking::Prominence,
        thr,
    );
    let mut best: Option<(f64, f64, f64)> = None;
    for u in &up {
        let d = u.freq - f;
        if let Some(v) = down
            .iter()
            .find(|v| ((f - v.freq) - d).abs() <= (3.0 * bin).max(1e-3 * d))
        {
            let s = u.prominence_db.min(v.prominence_db);
            if best.is_none_or(|b| s > b.0) {
                best = Some((s, v.freq, u.freq));
            }
        }
    }
    let (_, a, b) = best?;
    let fine = |g: f64| {
        measure::line(
            x,
            (0, x.len()),
            sr,
            (g - 3.0 * bin, g + 3.0 * bin),
            &sa_dsp::no_progress,
        )
        .ok()
        .flatten()
    };
    let (ma, mb) = (fine(a)?, fine(b)?);
    Some((ma, mb))
}

/// One order of [`auto`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct OrderCheck {
    /// Power N.
    pub n: u32,
    /// Its line, if any.
    pub line: Option<HarmonicLine>,
}

/// Result of [`auto`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AutoHarmonics {
    /// Suggested n-Ary (smallest N with a clear line).
    pub n_ary: Option<u32>,
    /// Carrier from that line.
    pub carrier: Option<f64>,
    /// Probably QAM (weak line at N = 4).
    pub qam_hint: bool,
    /// MSK / GMSK-like: a line pair spaced Br at X² (carrier = centre); no n-Ary suggested.
    pub msk_like: Option<LinePair>,
    /// Every order tried.
    pub orders: Vec<OrderCheck>,
    /// Full result of the chosen (or last) order.
    #[serde(skip)]
    pub result: Option<HarmonicsResult>,
}

/// Suggested n-Ary (module docs, step 6).
pub fn auto(
    sig: &Signal,
    sel: &Selection,
    progress: Progress<'_>,
) -> Result<AutoHarmonics, OpError> {
    let mut orders = Vec::new();
    let k = AUTO_ORDERS.len() as f32;
    let mut chosen = None;
    let mut last = None;
    let mut msk = None;
    for (i, &n) in AUTO_ORDERS.iter().enumerate() {
        let p = HarmonicsParams {
            n,
            ..HarmonicsParams::default()
        };
        let r = match harmonics(
            sig,
            sel,
            &p,
            &stage(progress, i as f32 / k, (i + 1) as f32 / k),
        ) {
            Ok(r) => r,
            Err(OpError::Cancelled) => return Err(OpError::Cancelled),
            // E.g. too many samples at a high order: keep what was found so far.
            Err(e) if !orders.is_empty() => {
                let _ = e;
                break;
            }
            Err(e) => return Err(e),
        };
        orders.push(OrderCheck { n, line: r.line });
        if n <= 4
            && let Some(pr) = r.pair
        {
            msk = Some(pr);
            last = Some(r);
            break;
        }
        if r.line.is_some_and(|l| l.clear) {
            chosen = Some(r);
            break;
        }
        last = Some(r);
    }
    let _ = progress(1.0);
    let line = chosen.as_ref().and_then(|r| r.line);
    Ok(AutoHarmonics {
        n_ary: chosen.as_ref().map(|r| r.n),
        carrier: line.map(|l| l.carrier).or(msk.map(|p| p.carrier)),
        qam_hint: chosen.as_ref().is_some_and(|r| r.n == 4)
            && line.is_some_and(|l| l.share < QAM_SHARE),
        msk_like: msk,
        orders,
        result: chosen.or(last),
    })
}

/// H-3: Measurement of Freq of the `z^N` line in the display range `(lo, hi)` (Hz of `z^N`);
/// returns the line with the carrier `f/N`.
pub fn measure_line(
    sig: &Signal,
    sel: &Selection,
    n: u32,
    normalize: Normalize,
    (lo, hi): (f64, f64),
    progress: Progress<'_>,
) -> Result<HarmonicLine, OpError> {
    let prep = prepare(sig, sel, n, &stage(progress, 0.0, 0.6))?;
    let w = involution::power(&prep.z, prep.n, normalize);
    let x: Samples = w.into();
    let off = f64::from(prep.n) * prep.f0;
    let (a, b) = (lo.min(hi) - off, lo.max(hi) - off);
    let m = measure::line(
        &x,
        (0, x.len()),
        prep.sr_w,
        (a, b),
        &stage(progress, 0.6, 1.0),
    )?
    .ok_or_else(|| OpError::Invalid("no line in the range".into()))?;
    let share = line_share(&x, prep.sr_w, m.freq);
    let ok = m.status.is_ok();
    Ok(HarmonicLine {
        freq_n: off + m.freq,
        carrier: (off + m.freq) / f64::from(prep.n),
        uncertainty: m.uncertainty_hz / f64::from(prep.n),
        snr_db: m.snr_db,
        share,
        ok,
        clear: ok
            && m.snr_db
                >= sa_dsp::measure::significance_db((b - a) * m.duration_s) + CLEAR_MARGIN_DB,
    })
}

/// The signal of SA's Harmonics window `<file>(q)` (H-1): the V × H selection raised to the
/// power N **relative to a carrier** `fc`, `w = (z·e^{−j2π·fc·t})^N`, as a complex signal at
/// the rate `sr_w = 1.25·N·(B + 2·|fc − f₀|)` (f₀ = centre of the H band), so no line wraps
/// around `±sr_w/2` even with the carrier off the centre. A component at `f` of the original
/// appears at `N·(f − fc)`: the window's frequency read-outs are "complex" frequencies (SA
/// help, 6.0.6.1) and may be negative.
#[derive(Debug, Clone)]
pub struct InvolutionSignal {
    /// `w` (complex, `sr_w`).
    pub signal: Signal,
    /// Power N.
    pub n: u32,
    /// Carrier `fc` (Hz of the original) the signal is relative to.
    pub carrier: f64,
    /// Samples of the original analysed `[start, end)`.
    pub range: (usize, usize),
    /// H band used (Hz of the original).
    pub band: (f64, f64),
}

impl InvolutionSignal {
    /// Real carrier of a line measured at `f_w` (Hz of `w`): `fc + f_w / N`.
    pub fn carrier_of(&self, f_w: f64) -> f64 {
        carrier_of_line(self.carrier, self.n, f_w)
    }
}

/// `fc + f_w / N`: the frequency of the original whose N-th power relative to `fc` lies at
/// `f_w` (inverse of `f_w = N·(f − fc)`).
pub fn carrier_of_line(carrier: f64, n: u32, f_w: f64) -> f64 {
    carrier + f_w / f64::from(n.max(1))
}

/// Build the [`InvolutionSignal`] of the V × H selection for order `n` and carrier `carrier`
/// (H-1). Accuracy: the mixing phase is computed in `f64` per sample, so a line measured in
/// `w` with Measurement of Freq maps back to the carrier with the measurement's uncertainty
/// divided by N (SA: "approximately 1-2 hertz"; here ≤ 0.01 Hz on a clean PSK record of a
/// few seconds).
pub fn involution_signal(
    sig: &Signal,
    sel: &Selection,
    n: u32,
    carrier: f64,
    normalize: Normalize,
    progress: Progress<'_>,
) -> Result<InvolutionSignal, OpError> {
    if !carrier.is_finite() {
        return Err(OpError::Invalid("enter a carrier frequency".into()));
    }
    let n = n.max(1);
    let prep = prepare_for(sig, sel, n, Some(carrier), &stage(progress, 0.0, 0.85))?;
    // Mix the band-centred z by (fc − f₀): z' = z·e^{−j2π(fc−f₀)t} at sr_w.
    let d = carrier - prep.f0;
    let mixed: Vec<sa_core::Complex32> = prep
        .z
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let m = sa_dsp::spectral::phasor(i, -d, prep.sr_w);
            let a = sa_dsp::fir::C64::new(f64::from(v.re), f64::from(v.im)) * m;
            sa_core::Complex32::new(a.re as f32, a.im as f32)
        })
        .collect();
    if progress(0.9).is_break() {
        return Err(OpError::Cancelled);
    }
    let w = involution::power(&mixed, n, normalize);
    let mut signal = Signal::new(
        w.into(),
        prep.sr_w,
        format!("X^{n} relative to {carrier:.2} Hz"),
    );
    signal.info.source_path = sig.info.source_path.clone();
    let _ = progress(1.0);
    Ok(InvolutionSignal {
        signal,
        n,
        carrier,
        range: prep.range,
        band: prep.band,
    })
}
