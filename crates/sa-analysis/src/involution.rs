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
//!    whose carrier lies near the clock band centre of a known Br ([`AUTO_CENTRE_TOL_BR`];
//!    step 8)
//!    (BPSK → 2, QPSK → 4, PSK-8 → 8, PSK-16 → 16). QAM-16 also gives 4 but with a much
//!    weaker line (share ≈ 0.03 against ≈ 0.3 for QPSK, RRC 0.35 at 20 dB SNR); below
//!    [`QAM_SHARE`] at N = 4 the result hints at QAM. A first clear line at N = 12 (none at
//!    4 or 8) also means a π/2-symmetric constellation (QAM; no PSK has a line at 12 only):
//!    n-Ary 4 with the QAM hint. If an order fails (e.g. too many samples), the orders found
//!    so far are returned.
//! 8. **Candidates** ([`LineCandidate`]): every line of `z^N` that stands out of the noise
//!    peaks of the spectrum ([`noise_peak_db`]), strongest first, with its implied carrier
//!    and the levels of its sidelines `N·Fc ± Br`. The strongest line is not necessarily the
//!    carrier (SA article item101, QAM-16 on an HF channel: X^4 shows lines for 1667 and
//!    1336 Hz, the carrier is ≈ 1336): a tilted channel makes the sideline `4·Fc + Br`
//!    stronger than `4·Fc` and pulls the power centroid of the band towards it. The
//!    candidate whose carrier is nearest the **band centre** ([`clock_centre`]: the centre of
//!    the cyclic spectrum at α = Br, i.e. of the band overlap that produces the clock line;
//!    it is symmetric about Fc whatever the channel's tilt) within half the comb ambiguity
//!    `Br/(2N)` is flagged; [`HarmonicsResult::several_lines`] warns when more than one line
//!    is comparable to the strongest.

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

/// Orders tried by [`auto`]. 3 finds the odd PSK-3 and 6 the PSK-6 (z³ / z⁶ have no line
/// for BPSK / QPSK / PSK-8 / QAM — BPSK and QPSK stop earlier anyway — so they do not change
/// their result; without 6 a PSK-6 had its first line at 12 and was reported as QAM, n-Ary
/// 4); 12 is SA's X^N degree for QAM-16 (article item101: the ISD corrector at the 12th
/// degree).
pub const AUTO_ORDERS: [u32; 7] = [2, 3, 4, 6, 8, 12, 16];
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
    /// Known Br (Bd; e.g. ADP or the session's Br): the spacing of the sidelines
    /// `N·Fc ± Br` of the candidates and the cyclic frequency of the band centre. `None`:
    /// the measured sidelines (or comb spacing) are used.
    pub br: Option<f64>,
}

impl Default for HarmonicsParams {
    fn default() -> Self {
        HarmonicsParams {
            n: 4,
            normalize: Normalize::Magnitude,
            fft_size: 1 << 16,
            br: None,
        }
    }
}

/// A significant line of `z^N` and the carrier it implies (module docs, step 8).
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct LineCandidate {
    /// Frequency of the line (Hz, document frequency of `z^N`).
    pub freq_n: f64,
    /// Implied carrier `freq_n / N`.
    pub carrier: f64,
    /// Prominence of the line over its local floor in the averaged spectrum, dB.
    pub prominence_db: f64,
    /// SNR of the refined line in its bin (Measurement of Freq), dB.
    pub snr_db: f64,
    /// Clear line (as [`HarmonicLine::clear`]).
    pub clear: bool,
    /// Prominence (dB) of the spectrum at the sidelines `freq_n − Br` and `freq_n + Br`
    /// (`None` without a Br).
    pub side_db: Option<(f64, f64)>,
    /// The implied carrier is the candidate nearest the band centre, within `Br/(2N)`.
    pub at_centre: bool,
    /// This is the line of [`HarmonicsResult::line`].
    pub chosen: bool,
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

/// Two comparable peaks (the strongest two by level, within 6 dB) at least `lo` apart, no
/// third peak comparable to them (level within 15 dB and prominence within 10 dB), and
/// nothing at their midpoint within 15 dB of their prominence.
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
    // The two strongest by level: a band that fits the signal tightly (H band = ±Br) adds
    // weak but very prominent lines of the band edges (±3·Br/2 of z², 30 dB down), which
    // must not displace the pair in a ranking by prominence.
    let mut pk: Vec<_> = pk
        .into_iter()
        .filter(|p| p.level_db >= top - 40.0)
        .collect();
    pk.sort_by(|a, b| b.level_db.total_cmp(&a.level_db));
    let (p1, p2) = (pk.first()?, pk.get(1)?);
    if (p1.level_db - p2.level_db).abs() > 6.0 || (p1.freq - p2.freq).abs() < lo {
        return None;
    }
    let weaker = p1.prominence_db.min(p2.prominence_db);
    let weaker_level = p1.level_db.min(p2.level_db);
    // A third line comparable to the pair (level within 15 dB, similar prominence): a comb.
    if pk[2..]
        .iter()
        .any(|p3| p3.level_db > weaker_level - 15.0 && p3.prominence_db > weaker - 10.0)
    {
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
    /// Significant lines, strongest (most prominent) first (module docs, step 8).
    pub candidates: Vec<LineCandidate>,
    /// Br used for the candidates' sidelines and the band centre (Bd): the known Br
    /// ([`HarmonicsParams::br`]), else the measured sidelines / comb spacing when
    /// [`clock_centre`] confirms a clock feature at it.
    pub br_used: Option<f64>,
    /// `br_used` is the known Br ([`HarmonicsParams::br`]) confirmed by the signal.
    pub br_known: bool,
    /// Band centre (Hz): [`clock_centre`] with `br_used`, else the spectral centroid.
    pub centre: Option<f64>,
    /// `centre` is the clock feature's ([`clock_centre`]); only then is a candidate flagged
    /// [`LineCandidate::at_centre`] (the power centroid is biased by a tilted channel).
    pub centre_clock: bool,
    /// More than one line within [`SEVERAL_LINES_DB`] of the strongest: the strongest may not
    /// be the carrier.
    pub several_lines: bool,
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
    let mut comb_d = None;
    let half = bw / 2.0;
    // `clock_centre` of z at a cyclic frequency, computed once per Br.
    let cache = std::cell::RefCell::new(Vec::<(f64, Option<f64>)>::new());
    let clock = |b: f64| -> Option<f64> {
        if let Some(&(_, c)) = cache.borrow().iter().find(|(k, _)| *k == b) {
            return c;
        }
        let c = clock_centre(&prep.z, prep.sr_w, b, half);
        cache.borrow_mut().push((b, c));
        c
    };
    // Br with a clock feature of its own, not a harmonic of one (rect pulses also have a
    // cyclic feature at 2·Br): the fundamental `b/2` if that has a feature too.
    let fundamental = |b: f64| if clock(b / 2.0).is_some() { b / 2.0 } else { b };
    // A known Br (ADP, the session's Br) is used only if the signal confirms it: a clock
    // feature at it (and not at Br/2), or agreement with the measured sidelines. A stale or
    // wrong Br (2·Br, 0.75·Br) falls back to the measured spacing.
    let known_raw = params.br.filter(|b| b.is_finite() && *b >= MIN_BR);
    let known_clock = known_raw.filter(|&b| clock(b).is_some() && clock(b / 2.0).is_none());
    let mut known_used = None;
    if let Some(pk) = top
        && let Some(m0) = fine(pk.freq)
    {
        let _ = progress(0.7);
        let mut m = m0;
        // The strongest peak can be a clock sideline of a comb N·Fc + k·Br (PSK-16 with
        // α ≤ 0.35 has an almost flat comb): choose the comb member that is the carrier with
        // the triplet evidence and the decision-free spectral centroid of z.
        let measured = side_pair(&spec, &x, prep.sr_w, m0.freq, (lo, bw), seg_bin)
            .map(|(a, b)| (b.freq - a.freq) / 2.0)
            .or_else(|| comb_spacing(&spec, m0.freq, reach, (lo, bw), seg_bin))
            .map(|d| {
                if clock(d).is_some() {
                    fundamental(d)
                } else {
                    d
                }
            });
        known_used = known_raw.filter(|&b| {
            known_clock.is_some() || measured.is_some_and(|d| (d - b).abs() <= KNOWN_BR_AGREE * b)
        });
        let spacing = known_used.or(measured);
        comb_d = spacing;
        if m0.status.is_ok()
            && let Some(d) = spacing
        {
            let nsym = (dur * d).max(1.0);
            // Decision-free carrier estimate: with a known Br confirmed by the signal, the
            // band centre of its clock feature (immune to a tilted channel, step 8: QAM-16 of
            // article item101); otherwise the spectral centroid (a symbol-spaced echo can
            // shift the clock centre by ≈ Br/4, enough to pick a sideline of a QPSK).
            let clock_prior = known_used.and_then(|_| clock(d));
            let coarse = clock_prior
                .or_else(|| signal_centroid(&prep.z, prep.sr_w, half))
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
            // With a known Br the comb is not measured from m0's own sidelines (m0 may be a
            // spur): the moved-to line must also imply a carrier at the band centre.
            // (the comb member nearest the centre, within half the comb spacing, and a comb
            // member itself: both sidelines f ± Br stand out — an isolated spur has none).
            let pad = (spec.fft_len / spec.seg_len.max(1)).max(1);
            let at_centre = |f: f64| {
                known_used.is_none()
                    || (clock(d)
                        .is_none_or(|ctr| (f / f64::from(n) - ctr).abs() <= 0.5 * d / f64::from(n))
                        && spec
                            .prominence_near(f - d, 3 * pad)
                            .min(spec.prominence_near(f + d, 3 * pad))
                            >= MOVE_SIDE_DB)
            };
            if (c - m0.freq).abs() > 0.5 * d
                && !keep
                && let Some(mc) = measure::line(
                    &x,
                    (0, len),
                    prep.sr_w,
                    (c - 0.25 * d, c + 0.25 * d),
                    &sa_dsp::no_progress,
                )?
                && at_centre(mc.freq)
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
    let _ = progress(0.85);
    // Step 8: the candidates, the band centre and the several-lines warning.
    // Br: the confirmed known one, else the measured sidelines / comb spacing if the signal
    // has a clock feature at it (a spacing of noise peaks is not a Br), as its fundamental.
    let (br_used, centre_bb) = match known_used.or(known_clock) {
        Some(b) => (Some(b), clock(b)),
        None => br
            .or(comb_d)
            .filter(|&b| clock(b).is_some())
            .map(fundamental)
            .map_or((None, None), |b| (Some(b), clock(b))),
    };
    let centre_clock = centre_bb.is_some();
    let candidates = candidates(
        &CandidateInput {
            spec: &spec,
            n,
            reach,
            bw,
            seg_bin,
            clear_db,
            br: br_used,
            centre_bb,
            chosen: line.map(|l| l.freq_n - offset),
        },
        &fine,
    );
    let several_lines = several(&candidates);
    let _ = progress(1.0);
    Ok(HarmonicsResult {
        n,
        spectrum: spec,
        offset_hz: offset,
        line,
        sidelines,
        br,
        pair,
        candidates: candidates
            .into_iter()
            .map(|c| LineCandidate {
                freq_n: c.freq_n + offset,
                carrier: (c.freq_n + offset) / f64::from(n),
                ..c
            })
            .collect(),
        br_used,
        br_known: br_used.is_some() && br_used == known_used.or(known_clock),
        centre: centre_bb
            .or_else(|| signal_centroid(&prep.z, prep.sr_w, half))
            .map(|c| prep.f0 + c),
        centre_clock,
        several_lines,
        band: prep.band,
        range: prep.range,
        sr_w: prep.sr_w,
    })
}

/// Lines within this many dB of the strongest candidate count for
/// [`HarmonicsResult::several_lines`].
pub const SEVERAL_LINES_DB: f64 = 6.0;
/// Most candidates reported.
pub const MAX_CANDIDATES: usize = 6;
/// Probability that the most prominent noise bin of the band exceeds [`noise_peak_db`].
const NOISE_PEAK_P: f64 = 0.05;

/// Level (dB above the median noise level) that the largest of `bins` noise bins of a Welch
/// spectrum averaged over `segments` segments exceeds with probability `p`: the averaged
/// noise power is Gamma(K, 1/K) distributed, `S(x) = e^{−Kx}·Σ_{i<K} (Kx)^i/i!`, and the
/// level solves `S(x) = p/bins` (Bonferroni), referenced to the Gamma median. K = 1, 10⁵
/// bins: ≈ 13 dB; K = 2: ≈ 10 dB; K = 10: ≈ 5.4 dB.
pub fn noise_peak_db(segments: usize, bins: f64, p: f64) -> f64 {
    let k = segments.clamp(1, 200) as f64;
    let ki = k as usize;
    let sf = |x: f64| {
        // Survival function of Gamma(K, 1/K), summed in f64 (K ≤ 200).
        let kx = k * x;
        let mut term = 1.0;
        let mut sum = 1.0;
        for i in 1..ki {
            term *= kx / i as f64;
            sum += term;
        }
        (-kx + sum.ln()).exp()
    };
    let solve = |target: f64| {
        let (mut a, mut b) = (0.0f64, 1.0f64);
        while sf(b) > target && b < 1e6 {
            b *= 2.0;
        }
        for _ in 0..100 {
            let m = 0.5 * (a + b);
            if sf(m) > target {
                a = m;
            } else {
                b = m;
            }
        }
        0.5 * (a + b)
    };
    let tail = (p / bins.max(1.0)).clamp(1e-300, 0.5);
    10.0 * (solve(tail) / solve(0.5)).log10()
}

/// Inputs of [`candidates`] (baseband frequencies of `z^N`).
struct CandidateInput<'a> {
    spec: &'a PowerSpectrum,
    n: u32,
    reach: f64,
    bw: f64,
    seg_bin: f64,
    clear_db: f64,
    br: Option<f64>,
    /// Band centre relative to f₀ (Hz of z), from the clock feature.
    centre_bb: Option<f64>,
    /// The chosen line (Hz of z^N, baseband).
    chosen: Option<f64>,
}

/// Step 8: the significant lines, most prominent first (baseband `freq_n`; the caller adds
/// the display offset).
fn candidates(
    c: &CandidateInput<'_>,
    fine: &dyn Fn(f64) -> Option<LineMeasurement>,
) -> Vec<LineCandidate> {
    let nf = f64::from(c.n);
    let spec = c.spec;
    // Lines spread by fading (HF) show as a cluster of peaks: one candidate per cluster.
    let min_sep = (nf * c.bw / 80.0)
        .min(c.br.map_or(f64::INFINITY, |b| b / 8.0))
        .max(4.0 * c.seg_bin);
    let thr = noise_peak_db(spec.segments, 2.0 * c.reach / spec.df, NOISE_PEAK_P);
    let mut peaks = spec.peaks_by(
        MAX_CANDIDATES,
        Some((-c.reach, c.reach)),
        Some(min_sep),
        PeakRanking::Prominence,
        thr,
    );
    // The chosen line (it may be a weaker comb member, or merged into a stronger peak's
    // cluster) is always a candidate of its own.
    let near_chosen = |f: f64| {
        c.chosen
            .is_some_and(|g| (g - f).abs() <= CHOSEN_BINS * c.seg_bin)
    };
    if let Some(f) = c.chosen
        && !peaks
            .iter()
            .any(|p| (p.freq - f).abs() <= CHOSEN_BINS * c.seg_bin)
    {
        let k = spec.bin_of(f).round().max(0.0) as usize;
        peaks.push(sa_dsp::spectrum::SpectralPeak {
            freq: f,
            level_db: spec.level_at(f).map_or(f64::NEG_INFINITY, f64::from),
            prominence_db: spec.prominence(k.min(spec.db.len().saturating_sub(1))),
            bin: k,
        });
    }
    // Sidelines within ±3 segment bins of f ± Br (the line's main lobe; Br is accurate).
    let side_w = 3 * (spec.fft_len / spec.seg_len.max(1)).max(1);
    let mut out: Vec<LineCandidate> = peaks
        .iter()
        .map(|p| {
            let m = fine(p.freq);
            let f = m
                .filter(|m| (m.freq - p.freq).abs() <= 4.0 * c.seg_bin)
                .map_or(p.freq, |m| m.freq);
            let snr = m.map_or(f64::NEG_INFINITY, |m| m.snr_db);
            LineCandidate {
                freq_n: f,
                carrier: f / nf,
                prominence_db: p.prominence_db,
                snr_db: snr,
                clear: m.is_some_and(|m| m.status.is_ok()) && snr >= c.clear_db,
                side_db: c.br.map(|b| {
                    (
                        spec.prominence_near(f - b, side_w),
                        spec.prominence_near(f + b, side_w),
                    )
                }),
                at_centre: false,
                chosen: false,
            }
        })
        .collect();
    out.sort_by(|a, b| b.prominence_db.total_cmp(&a.prominence_db));
    // Exactly one chosen candidate: the one nearest the chosen line (refinement moves the
    // peaks by a fraction of a bin).
    if let Some(g) = c.chosen
        && let Some(i) = out
            .iter()
            .enumerate()
            .filter(|(_, x)| near_chosen(x.freq_n))
            .min_by(|a, b| (a.1.freq_n - g).abs().total_cmp(&(b.1.freq_n - g).abs()))
            .map(|(i, _)| i)
    {
        out[i].chosen = true;
    }
    // Keep the chosen one when truncating.
    let mut kept: Vec<LineCandidate> = Vec::with_capacity(MAX_CANDIDATES + 1);
    for x in &out {
        if kept.len() < MAX_CANDIDATES || x.chosen {
            kept.push(*x);
        }
    }
    let mut out = kept;
    // The candidate nearest the band centre, within half the comb ambiguity Br/N.
    if let (Some(ctr), Some(b)) = (c.centre_bb, c.br) {
        let tol = centre_tol(b, c.n);
        if let Some(best) = out
            .iter_mut()
            .min_by(|a, b| (a.carrier - ctr).abs().total_cmp(&(b.carrier - ctr).abs()))
            && (best.carrier - ctr).abs() <= tol
        {
            best.at_centre = true;
        }
    }
    out
}

/// Tolerance of the band-centre flag (Hz of the carrier): half the comb ambiguity
/// `Br/(2N)`, at most [`CENTRE_TOL_BR`]·Br (the centre itself is accurate to a few % of Br;
/// at low N half the ambiguity would accept lines far from the centre).
pub fn centre_tol(br: f64, n: u32) -> f64 {
    (0.5 * br / f64::from(n.max(1))).min(CENTRE_TOL_BR * br)
}

/// With a known Br, a line the comb search moves to must have both sidelines at least this
/// prominent (dB).
const MOVE_SIDE_DB: f64 = 5.0;
/// Largest band-centre tolerance, fraction of Br ([`centre_tol`]).
pub const CENTRE_TOL_BR: f64 = 0.06;
/// A known Br agrees with the measured sidelines within this fraction.
pub const KNOWN_BR_AGREE: f64 = 5e-3;
/// Smallest Br accepted (Bd): below it the cyclic analysis needs absurd segment lengths.
pub const MIN_BR: f64 = 1.0;
/// The chosen line is the candidate within this many segment bins of it.
const CHOSEN_BINS: f64 = 2.0;

/// [`HarmonicsResult::several_lines`] of a candidate list (sorted, strongest first): more
/// than one line within [`SEVERAL_LINES_DB`] of the strongest, unless the strongest is both
/// the chosen line and the one at the band centre (all evidence agrees, e.g. QPSK with its
/// sidelines).
fn several(c: &[LineCandidate]) -> bool {
    let Some(top) = c.first() else {
        return false;
    };
    let comparable = c
        .iter()
        .filter(|x| x.prominence_db >= top.prominence_db - SEVERAL_LINES_DB)
        .count();
    comparable >= 2 && !(top.chosen && top.at_centre)
}

/// Decision-free **band centre** of a linearly modulated signal (Hz of `z`, within
/// `±half`): the power-weighted centre of the magnitude of its cyclic spectrum at the cyclic
/// frequency `br`, `S(f) = ⟨Z(f + Br/2)·Z*(f − Br/2)⟩`. Only the overlap of the two band
/// edges (`|f − Fc| < α·Br/2`) contributes, the same part of the spectrum that produces the
/// clock line, so the centre is that of the modulation, not of the channel's power: on the
/// QAM-16 recording of SA article item101 (12 dB of tilt across the band) the power
/// centroid is ≈ 1570 Hz and this ≈ 1370 Hz for a carrier of 1336 Hz (accuracy a few % of
/// Br on a tilted channel, far better than the comb ambiguity Br/N of X^4…X^12).
///
/// `z` is mixed by ∓Br/2 in `f64` per sample, segments of ≈ 64 bins per Br (Hann, 50 %
/// overlap) are averaged coherently in blocks of [`CENTRE_BLOCK`] (≈ 1 s at 1–2 kBd; an
/// error of Br of up to ≈ 0.2 Hz does not cancel the average) and the blocks' magnitudes
/// summed. Only bins with `|f| + Br/2 ≤ half` count (both shifted copies inside the band).
/// The centre is the midpoint of the coherent zone around the maximum (block coherence ≥
/// ½; the coherence is ≈ 1 over the whole overlap zone whatever the channel, so a
/// symbol-spaced echo does not move it — the magnitude's centroid moved by ≈ Br/4); if that
/// zone fills the usable range (rect pulses), the centroid of the contiguous bins around the
/// maximum that stay ≥ ½ of it. Measured on the reviewer's sweep (PSK-2…16 / QAM-16, RRC 0.35
/// and rect, with and without the generator's multipath, 8–20 dB): within 30 Hz of Fc at
/// Br 1200. The feature must be real: the
/// largest block coherence `Σ|ΣA·B̄| / Σ√(Σ|A|²·Σ|B|²)` of the band must reach
/// [`CENTRE_MIN_COHERENCE`] (noise ≈ 0.2, the clock band of a PSK/QAM signal ≈ 1), so a
/// wrong Br gives `None`. `None` also if `z` is too short (< 16 segment lengths, ≈ 32
/// segments of ≈ 64/Br s: 0.8 s at 1336 Bd).
pub fn clock_centre(z: &[sa_core::Complex32], sr: f64, br: f64, half: f64) -> Option<f64> {
    if !(sr.is_finite() && sr > 0.0 && br.is_finite() && br > 0.0 && br < sr) {
        return None;
    }
    // Length check in f64 before any cast (a tiny Br would overflow `next_power_of_two`).
    let lf = (sr * 64.0 / br).max(64.0);
    // At least ≈ 32 segments: the coherence of fewer noise segments reaches the threshold.
    let need = lf.log2().ceil().exp2() * CENTRE_MIN_LEN as f64;
    if !need.is_finite() || need > z.len() as f64 {
        return None;
    }
    let l = (lf as usize).next_power_of_two();
    // Only bins whose both shifted copies f ± Br/2 lie in the band: near the band edges one
    // copy is the filtered-out skirt, which biased the centroid (and accepted α = 2·Br of
    // rect pulses through the edges).
    let half = half - br / 2.0;
    if half <= 0.0 {
        return None;
    }
    let win: Vec<f64> = (0..l)
        .map(|i| 0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / l as f64).cos())
        .collect();
    let fft = rustfft::FftPlanner::<f64>::new().plan_fft_forward(l);
    let zero = sa_dsp::fir::C64::new(0.0, 0.0);
    let (mut a, mut b) = (vec![zero; l], vec![zero; l]);
    let mut coh = vec![zero; l];
    let (mut pa, mut pb) = (vec![0.0f64; l], vec![0.0f64; l]);
    let (mut acc, mut den) = (vec![0.0f64; l], vec![0.0f64; l]);
    let hop = l / 2;
    let mut seg = 0usize;
    let mut s = 0usize;
    while s + l <= z.len() {
        for i in 0..l {
            let v = sa_dsp::fir::C64::new(f64::from(z[s + i].re), f64::from(z[s + i].im)) * win[i];
            a[i] = v * sa_dsp::spectral::phasor(s + i, -br / 2.0, sr);
            b[i] = v * sa_dsp::spectral::phasor(s + i, br / 2.0, sr);
        }
        fft.process(&mut a);
        fft.process(&mut b);
        for k in 0..l {
            coh[k] += a[k] * b[k].conj();
            pa[k] += a[k].norm_sqr();
            pb[k] += b[k].norm_sqr();
        }
        seg += 1;
        s += hop;
        if seg.is_multiple_of(CENTRE_BLOCK) || s + l > z.len() {
            for k in 0..l {
                acc[k] += coh[k].norm();
                den[k] += (pa[k] * pb[k]).sqrt();
                (coh[k], pa[k], pb[k]) = (zero, 0.0, 0.0);
            }
        }
    }
    let freq = |k: usize| {
        let k = if k < l / 2 {
            k as f64
        } else {
            k as f64 - l as f64
        };
        k * sr / l as f64
    };
    let inband: Vec<usize> = (0..l).filter(|&k| freq(k).abs() <= half).collect();
    let top = inband.iter().map(|&k| acc[k]).fold(0.0f64, f64::max);
    let dmax = inband.iter().map(|&k| den[k]).fold(0.0f64, f64::max);
    if top <= 0.0 || dmax <= 0.0 {
        return None;
    }
    let coherence = inband
        .iter()
        .filter(|&&k| den[k] >= 1e-3 * dmax)
        .map(|&k| acc[k] / den[k])
        .fold(0.0f64, f64::max);
    if coherence < CENTRE_MIN_COHERENCE {
        return None;
    }
    // Centroid of the contiguous region around the maximum that stays above half of it (in
    // frequency order): the feature of a shaped pulse is one hump at Fc; rect pulses have a
    // broad sinc² product whose far parts are cut and aliased by the band edges, which biased
    // a centroid over all bins (rect BPSK, full band: 2209 Hz for Fc 1800).
    let mut ord: Vec<usize> = inband.clone();
    ord.sort_by(|&a, &b| freq(a).total_cmp(&freq(b)));
    let imax = (0..ord.len()).max_by(|&a, &b| acc[ord[a]].total_cmp(&acc[ord[b]]))?;
    // Channel-invariant centre: the spectral coherence |S|/√(P₊·P₋) is ≈ 1 over the whole
    // overlap zone of the band edges (|f − Fc| < α·Br/2) whatever the channel, while |S| is
    // weighted by |H(f + Br/2)·H(f − Br/2)| (a symbol-spaced echo moved its centroid by
    // ≈ Br/4). The midpoint of the coherent zone around the maximum is the centre, unless the
    // zone fills the whole usable range (rect pulses: no edges inside the band).
    let cohk = |k: usize| {
        if den[k] >= 1e-3 * dmax {
            acc[k] / den[k]
        } else {
            0.0
        }
    };
    {
        let thr = CENTRE_ZONE_COHERENCE;
        let (mut a, mut b) = (imax, imax);
        if cohk(ord[imax]) >= thr {
            while a > 0 && cohk(ord[a - 1]) >= thr {
                a -= 1;
            }
            while b + 1 < ord.len() && cohk(ord[b + 1]) >= thr {
                b += 1;
            }
            if a > 0 && b + 1 < ord.len() && b > a {
                // Sub-bin edges: linear interpolation of the threshold crossing.
                let edge = |inner: usize, outer: usize| {
                    let (ci, co) = (cohk(ord[inner]), cohk(ord[outer]));
                    let t = ((ci - thr) / (ci - co).max(1e-12)).clamp(0.0, 1.0);
                    freq(ord[inner]) + t * (freq(ord[outer]) - freq(ord[inner]))
                };
                return Some(0.5 * (edge(a, a - 1) + edge(b, b + 1)));
            }
        }
    }
    let (mut lo, mut hi) = (imax, imax);
    while lo > 0 && acc[ord[lo - 1]] >= CENTRE_REGION * top {
        lo -= 1;
    }
    while hi + 1 < ord.len() && acc[ord[hi + 1]] >= CENTRE_REGION * top {
        hi += 1;
    }
    let (mut sw, mut sf) = (0.0, 0.0);
    for &k in &ord[lo..=hi] {
        sw += acc[k];
        sf += acc[k] * freq(k);
    }
    (sw > 0.0).then(|| sf / sw)
}

/// Coherence that delimits the overlap zone of [`clock_centre`].
const CENTRE_ZONE_COHERENCE: f64 = 0.5;
/// Region of [`clock_centre`]'s centroid: contiguous bins ≥ this fraction of the maximum.
const CENTRE_REGION: f64 = 0.5;

/// Shortest input of [`clock_centre`], segment lengths (≈ 2× as many segments).
const CENTRE_MIN_LEN: usize = 16;
/// Segments per coherent block of [`clock_centre`].
const CENTRE_BLOCK: usize = 32;
/// Least block coherence of a real clock feature in [`clock_centre`].
pub const CENTRE_MIN_COHERENCE: f64 = 0.5;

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
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct OrderCheck {
    /// Power N.
    pub n: u32,
    /// Its line, if any.
    pub line: Option<HarmonicLine>,
    /// Its significant lines ([`HarmonicsResult::candidates`]).
    pub candidates: Vec<LineCandidate>,
    /// [`HarmonicsResult::several_lines`].
    pub several_lines: bool,
    /// [`HarmonicsResult::centre`].
    pub centre: Option<f64>,
    /// [`HarmonicsResult::centre_clock`].
    pub centre_clock: bool,
    /// [`HarmonicsResult::br_used`].
    pub br_used: Option<f64>,
}

impl OrderCheck {
    /// The candidate at the band centre, if it is not the chosen line.
    pub fn centre_alternative(&self) -> Option<&LineCandidate> {
        self.candidates.iter().find(|c| c.at_centre && !c.chosen)
    }
}

/// Result of [`auto`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AutoHarmonics {
    /// Suggested n-Ary (smallest N with a clear line; 4 with the QAM hint for N = 12).
    pub n_ary: Option<u32>,
    /// The order N whose line was chosen.
    pub order: Option<u32>,
    /// Carrier from that line.
    pub carrier: Option<f64>,
    /// Probably QAM (weak line at N = 4, or the first clear line at N = 12).
    pub qam_hint: bool,
    /// MSK / GMSK-like: a line pair spaced Br at X² (carrier = centre); no n-Ary suggested.
    pub msk_like: Option<LinePair>,
    /// Every order tried.
    pub orders: Vec<OrderCheck>,
    /// Full result of the chosen (or last) order.
    #[serde(skip)]
    pub result: Option<HarmonicsResult>,
}

impl AutoHarmonics {
    /// The note after the suggested n-Ary: `" (first line at X^12: probably QAM)"`,
    /// `" (weak line: probably QAM)"` or empty.
    pub fn qam_note(&self) -> &'static str {
        match (self.qam_hint, self.order) {
            (true, Some(12)) => " (first line at X^12: probably QAM)",
            (true, _) => " (weak line: probably QAM)",
            _ => "",
        }
    }

    /// The chosen order's check.
    pub fn chosen(&self) -> Option<&OrderCheck> {
        self.order
            .and_then(|n| self.orders.iter().find(|o| o.n == n))
    }

    /// One-line advice when the strongest line may not be the carrier (several comparable
    /// lines, or another candidate at the band centre), e.g. for the status bar.
    pub fn advice(&self) -> Option<String> {
        let o = self.chosen().or(self.orders.last())?;
        let alt = o.centre_alternative();
        if !o.several_lines && alt.is_none() {
            return None;
        }
        let mut s = format!(
            "X^{}: several lines: the strongest may not be the carrier",
            o.n
        );
        if let Some(c) = alt {
            s.push_str(&format!(
                "; the line at the band centre gives Fc {:.2} Hz",
                c.carrier
            ));
        }
        Some(s)
    }
}

/// Largest distance (fraction of Br) of a chosen line's carrier from the clock band centre
/// for [`auto`] to accept it: lines far outside the modulation's band (an aliasing image of
/// rect pulses at X^2, a band-edge line, a spur) are clear but are not its carrier. The
/// coherent-zone centre is within ≈ 0.03·Br on the reviewer's sweep.
pub const AUTO_CENTRE_TOL_BR: f64 = 0.25;

/// The chosen line's carrier is within [`AUTO_CENTRE_TOL_BR`]·Br of the clock band centre
/// of a known Br (always `true` without one: a measured spacing can itself be wrong, e.g.
/// 1600 for rect BPSK at Br 1200 on the full band, and its centre with it).
fn near_band_centre(r: &HarmonicsResult) -> bool {
    match (r.br_known && r.centre_clock, r.centre, r.br_used, r.line) {
        (true, Some(c), Some(b), Some(l)) => (l.carrier - c).abs() <= AUTO_CENTRE_TOL_BR * b,
        _ => true,
    }
}

/// A line of `z^N` this close to 0 Hz is a DC line ([`dc_artefact_possible`]).
const DC_LINE_HZ: f64 = 1.0;
/// Longest stretch of the V fragment examined by [`dc_artefact_possible`] (samples).
const DC_CHECK_SAMPLES: usize = 1 << 20;
/// Power ratio of the two sides of 0 Hz above which a DC line of `z^N` is an artefact, dB.
const DC_ASYMMETRY_DB: f64 = 10.0;

/// A DC line of `z^N` of a complex (I/Q) record may be a receiver artefact rather than a
/// carrier at 0 Hz: an I/Q gain / phase imbalance adds a mirror image `b·s̄` of the signal,
/// and `z² = (a·s + b·s̄)²` then holds `2ab·|s|²` — a line at 0 Hz (with its clock lines at
/// ±k·Br) for any PSK; a DC offset `d` gives `d²`. It is an artefact when the signal is not
/// around 0 Hz: the power of the selection in `[0, B]` and `[−B, 0]` (`B` = 0.4 × the H band
/// width; the DC bins excluded) differs by more than [`DC_ASYMMETRY_DB`]. A carrier at 0 Hz has (nearly)
/// symmetric sides even through an echo channel, which tilts the spectrum by a few dB
/// (and moves its centroid by ~Br/4, so the centroid is no criterion).
fn dc_artefact_possible(sig: &Signal, sel: &Selection) -> bool {
    if sig.info.kind != sa_core::SignalKind::Complex {
        return false;
    }
    let band = selection_band(sig, sel)
        .ok()
        .flatten()
        .unwrap_or_else(|| full_band(sig));
    let b = 0.4 * (band.1 - band.0);
    // At most DC_CHECK_SAMPLES around the middle of the V fragment: a quick, uninterruptible
    // estimate even on very long I/Q selections.
    let (a, b0) = selection_range(sig, sel);
    let len = (b0 - a).min(DC_CHECK_SAMPLES);
    let start = a + (b0 - a - len) / 2;
    let range = (start, start + len);
    let wp = WelchParams {
        fft_size: len.next_power_of_two().clamp(256, 4096),
        ..WelchParams::default()
    };
    let Ok(spec) = spectrum::welch(
        &sig.samples,
        range,
        sig.info.sample_rate,
        &wp,
        &sa_dsp::no_progress,
    ) else {
        return false;
    };
    // The DC bins themselves (a DC offset and its window leakage, ±5 bins) count on neither
    // side: an offset is not a signal around 0 Hz.
    let dc = 5.0 * spec.df;
    let (mut pos, mut neg) = (0.0f64, 0.0f64);
    for (k, &db) in spec.db.iter().enumerate() {
        let f = spec.freq(k);
        let p = 10f64.powf(f64::from(db) / 10.0);
        if f > dc && f <= b {
            pos += p;
        } else if f < -dc && f >= -b {
            neg += p;
        }
    }
    if pos <= 0.0 || neg <= 0.0 {
        return pos != neg;
    }
    (10.0 * (pos / neg).log10()).abs() > DC_ASYMMETRY_DB
}

/// The DC line of `r` was rejected as an artefact: the next clear line of the same order
/// that is comparable to it (prominence within 10 dB; the artefact's own clock lines at
/// ±k·Br are much weaker), re-measured as a [`HarmonicLine`]; `None` if there is none.
fn next_line(sig: &Signal, sel: &Selection, r: &HarmonicsResult) -> Option<HarmonicsResult> {
    let p0 = r
        .candidates
        .iter()
        .filter(|c| c.freq_n.abs() < DC_LINE_HZ)
        .map(|c| c.prominence_db)
        .fold(f64::NEG_INFINITY, f64::max);
    let c = r
        .candidates
        .iter()
        .find(|c| c.clear && c.freq_n.abs() >= DC_LINE_HZ && c.prominence_db >= p0 - 10.0)?;
    let d = (0.01 * (r.band.1 - r.band.0)).max(5.0);
    let l = measure_line(
        sig,
        sel,
        r.n,
        Normalize::Magnitude,
        (c.freq_n - d, c.freq_n + d),
        &sa_dsp::no_progress,
    )
    .ok()
    .filter(|l| l.clear)?;
    let mut out = r.clone();
    out.line = Some(l);
    for k in &mut out.candidates {
        k.chosen = k.freq_n == c.freq_n;
    }
    near_band_centre(&out).then_some(out)
}

/// Suggested n-Ary (module docs, step 7).
pub fn auto(
    sig: &Signal,
    sel: &Selection,
    progress: Progress<'_>,
) -> Result<AutoHarmonics, OpError> {
    auto_with(sig, sel, None, progress)
}

/// [`auto`] with a known Br for the candidates' sidelines and the band centre.
pub fn auto_with(
    sig: &Signal,
    sel: &Selection,
    br: Option<f64>,
    progress: Progress<'_>,
) -> Result<AutoHarmonics, OpError> {
    let mut orders = Vec::new();
    let k = AUTO_ORDERS.len() as f32;
    let mut chosen = None;
    let mut last = None;
    let mut msk = None;
    // Whether a DC line of z^N may be an I/Q artefact (computed on the first DC line).
    let mut artefact: Option<bool> = None;
    for (i, &n) in AUTO_ORDERS.iter().enumerate() {
        let p = HarmonicsParams {
            n,
            br,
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
        orders.push(OrderCheck {
            n,
            line: r.line,
            candidates: r.candidates.clone(),
            several_lines: r.several_lines,
            centre: r.centre,
            centre_clock: r.centre_clock,
            br_used: r.br_used,
        });
        // The MSK line pair is an X² / X⁴ feature (frequency deviation ±Br/4).
        if n % 2 == 0
            && n <= 4
            && let Some(pr) = r.pair
        {
            msk = Some(pr);
            last = Some(r);
            break;
        }
        if r.line.is_some_and(|l| l.clear) && near_band_centre(&r) {
            let dc = r.line.is_some_and(|l| l.freq_n.abs() < DC_LINE_HZ)
                && *artefact.get_or_insert_with(|| dc_artefact_possible(sig, sel));
            if !dc {
                chosen = Some(r);
                break;
            }
            // The DC line is a receiver artefact: another line of the same order, else on.
            if let Some(r2) = next_line(sig, sel, &r) {
                chosen = Some(r2);
                break;
            }
        }
        last = Some(r);
    }
    let _ = progress(1.0);
    let line = chosen.as_ref().and_then(|r| r.line);
    let order = chosen.as_ref().map(|r| r.n);
    Ok(AutoHarmonics {
        // N = 12 first: a π/2-symmetric constellation (QAM), PhasePlane n-Ary 4.
        n_ary: order.map(|n| if n == 12 { 4 } else { n }),
        order,
        carrier: line.map(|l| l.carrier).or(msk.map(|p| p.carrier)),
        qam_hint: order == Some(12)
            || (order == Some(4) && line.is_some_and(|l| l.share < QAM_SHARE)),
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
    q_from(sig, &prep, carrier, normalize, progress)
}

/// [`involution_signal`] and the X^N analysis ([`analyse`], the candidates of step 8) of the
/// same prepared signal (one preparation for the Harmonics window's job). The analysis'
/// error (other than a cancel) gives `None`.
pub fn involution_signal_and_lines(
    sig: &Signal,
    sel: &Selection,
    carrier: f64,
    params: &HarmonicsParams,
    progress: Progress<'_>,
) -> Result<(InvolutionSignal, Option<HarmonicsResult>), OpError> {
    if !carrier.is_finite() {
        return Err(OpError::Invalid("enter a carrier frequency".into()));
    }
    let n = params.n.max(1);
    let prep = prepare_for(sig, sel, n, Some(carrier), &stage(progress, 0.0, 0.5))?;
    let q = q_from(
        sig,
        &prep,
        carrier,
        params.normalize,
        &stage(progress, 0.5, 0.6),
    )?;
    let lines = match analyse(&prep, params, &stage(progress, 0.6, 1.0)) {
        Ok(r) => Some(r),
        Err(OpError::Cancelled) => return Err(OpError::Cancelled),
        Err(_) => None,
    };
    Ok((q, lines))
}

/// The (q) signal of a prepared signal (the mixing and powering of [`involution_signal`]).
fn q_from(
    sig: &Signal,
    prep: &Prepared,
    carrier: f64,
    normalize: Normalize,
    progress: Progress<'_>,
) -> Result<InvolutionSignal, OpError> {
    let n = prep.n;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn noise_peak_levels() {
        // Exponential noise (K = 1): the largest of 10⁵ bins exceeds ln(10⁵/0.05)/ln 2 of the
        // median ≈ 13.2 dB with 5 % probability; averaging lowers it.
        let k1 = noise_peak_db(1, 1e5, 0.05);
        assert!((k1 - 13.2).abs() < 0.2, "{k1}");
        let k2 = noise_peak_db(2, 1e5, 0.05);
        let k10 = noise_peak_db(10, 1e5, 0.05);
        assert!(k1 > k2 && k2 > k10 && k10 > 4.0, "{k1} {k2} {k10}");
        // More bins, higher level.
        assert!(noise_peak_db(2, 1e6, 0.05) > k2);
    }

    /// Complex QPSK (RRC 0.35) at baseband offset `off` through a tilting echo.
    fn qpsk_bb(off: f64, br: f64, sr: f64, tilt: bool) -> Vec<sa_core::Complex32> {
        let p = sa_gen::ShapedParams {
            constellation: sa_gen::Constellation::Qpsk,
            pulse: sa_gen::Pulse::rrc(0.35),
            sample_rate: sr,
            carrier: off,
            baud: br,
            len: 80_000,
            amp: 0.3,
            complex: true,
            seed: 4,
        };
        let e = sa_gen::ShapedExtra {
            channel: if tilt {
                vec![(0.0, (1.0, 0.0)), (0.5, (0.6, 0.3))]
            } else {
                Vec::new()
            },
            ..Default::default()
        };
        let s = sa_gen::add_awgn(&sa_gen::shaped_with(&p, &e), 25.0, 5);
        s.as_complex().unwrap().to_vec()
    }

    #[test]
    fn clock_centre_is_the_carrier_and_needs_the_right_br() {
        let (sr, br) = (8000.0, 1200.0);
        for (off, tilt) in [(150.0, false), (-230.0, true)] {
            let z = qpsk_bb(off, br, sr, tilt);
            let c = clock_centre(&z, sr, br, 1500.0).unwrap();
            // Flat channel: a few Hz; tilted: a few % of Br.
            let tol = if tilt { 0.03 * br } else { 5.0 };
            assert!((c - off).abs() < tol, "off {off} tilt {tilt}: {c}");
        }
        // A wrong Br has no clock feature: None.
        let z = qpsk_bb(150.0, br, sr, false);
        assert_eq!(clock_centre(&z, sr, 700.0, 1500.0), None);
        // Noise: None.
        let n = sa_gen::white_noise(80_000, 0.1, true, 9);
        assert_eq!(clock_centre(n.as_complex().unwrap(), sr, br, 1500.0), None);
        // Too short (or a tiny Br: few long segments): None.
        assert_eq!(clock_centre(&z[..1000], sr, br, 1500.0), None);
        assert_eq!(clock_centre(&z, sr, 80.0, 1500.0), None);
    }

    fn cand(prom: f64, chosen: bool, at_centre: bool) -> LineCandidate {
        LineCandidate {
            freq_n: 0.0,
            carrier: 0.0,
            prominence_db: prom,
            snr_db: 0.0,
            clear: false,
            side_db: None,
            at_centre,
            chosen,
        }
    }

    #[test]
    fn several_lines_rule() {
        // One line: nothing to warn about.
        assert!(!several(&[cand(20.0, true, true)]));
        // The strongest is chosen and at the centre: the evidence agrees.
        assert!(!several(&[
            cand(20.0, true, true),
            cand(17.0, false, false)
        ]));
        // The strongest is not at the centre (SA article item101, X^4).
        assert!(several(&[cand(17.0, true, false), cand(16.6, false, true)]));
        // Not comparable (> 6 dB): no warning.
        assert!(!several(&[
            cand(30.0, true, false),
            cand(20.0, false, true)
        ]));
        assert!(!several(&[]));
    }
}
