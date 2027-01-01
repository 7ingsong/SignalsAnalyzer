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
//!    ([`LinePair`]): `N·Fc ± N·Br/4`. [`auto`] reports them as MSK/GMSK/OQPSK-like (carrier =
//!    centre / N, Br = 2·spacing/N) instead of an n-Ary.
//! 7. **Suggested n-Ary** ([`auto`]): the smallest N in [`AUTO_ORDERS`] with a clear line
//!    whose carrier lies near the clock band centre of a known Br ([`AUTO_CENTRE_TOL_BR`];
//!    step 8)
//!    (BPSK → 2, QPSK → 4, PSK-8 → 8, PSK-16 → 16). QAM-16 also gives 4 but with a much
//!    weaker line (share ≈ 0.03 against ≈ 0.3 for QPSK, RRC 0.35 at 20 dB SNR); below
//!    [`QAM_SHARE`] at N = 4 the line suggests QAM. A first clear line at N = 12 (none at
//!    2, 3, 4, 6 or 8) also suggests a π/2-symmetric constellation: n-Ary 4 (PSK-12 also has
//!    its first line at 12; without QAM evidence the confidence is Low). Multipath, noise or a short fragment weaken the X⁴ line of QPSK as much, so
//!    the QAM hint needs the equalized constellation to agree ([`qam_evidence`]: ISD
//!    corrector in AM mode, then `E|y|⁴` in [`QAM_K4_MIN`]..=[`QAM_K4_MAX`] and a QAM model fitting better than
//!    QPSK). If an order fails (e.g. too many samples), the orders found so far are returned.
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
//! 9. **Robust selection** (H-4, [`auto_with`]): the plain (X¹) spectrum is examined first;
//!    strong discrete lines (CW tones, pilots; [`PlainTone`]) are subtracted from `z` before
//!    powering. A clear line of an order is then rejected ([`RejectReason`]) when it lies at
//!    `k·Br` (also folded at the sample rate when the record is aliased: rect pulses at 4.6
//!    samples per symbol alias the clock lines) unless it holds much of z^N's power, or the
//!    envelope `|z|²` has no line there, X^{2N} has a line at the same carrier that is no
//!    clock line itself (`2k·Br` in X^{2N} would be the same evidence again) and the carrier
//!    is at the clock-feature centre (a carrier at a multiple of Br/N puts its lines at clock
//!    multiples), or the line lies beyond `N/2` times the reach of `|z|²` (the band width,
//!    below 2·Br with a band-limited pulse), where `|z|^N` has no clock line, with the
//!    carrier at the centre; the clock line at Br itself
//!    is never taken, nor a higher order's line Br/N from a rejected clock line; when its
//!    carrier is a tone of the plain spectrum, unless the line is a centred carrier with
//!    symmetric ±Br sidelines or survived the tone's removal; when its carrier lies
//!    outside the occupied band centre ± Br/2; or when a comparable non-clock line lies within
//!    ≈ Br/2 (a comb of periodic data, e.g. MIL-STD-188-110 test patterns with lines every
//!    15 Hz in X¹ and X²). Another candidate of the order is accepted only with symmetric ±Br
//!    sidelines. The first order with a line that passes gives the n-Ary, with a
//!    [`Confidence`]; the rejected lines are reported.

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
/// third peak comparable to them (level within 15 dB and prominence within 8 dB), and
/// nothing at their midpoint within [`PAIR_MID_GAP_DB`] of them in both prominence and level.
fn line_pair(spec: &PowerSpectrum, reach: f64, lo: f64, min_sep: f64) -> Option<(f64, f64)> {
    // One peak per line: a line spread by fading or drift (or the side bins of a strong line
    // in the zero-padded spectrum) gave several peaks at one frequency, and its own second
    // peak counted as a "third comparable line" (MSK at 1200 Bd over HF: X² 3024 Hz listed
    // twice, the pair was not seen).
    let pk = spec.peaks_by(
        6,
        Some((-reach, reach)),
        Some(min_sep),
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
    let mid = (p1.freq + p2.freq) / 2.0;
    // A third line comparable to the pair (level within 15 dB, prominence within 8 dB): a
    // comb. A line at the midpoint is judged below. (GMSK at 50 Bd in a tight band has humps
    // 4–7 dB below its pair in level but 8–9 dB in prominence; noise peaks of an FSK burst's
    // X² are as prominent as its "pair".)
    let bin = spec.sample_rate / spec.seg_len.max(1) as f64;
    if pk[2..].iter().any(|p3| {
        (p3.freq - mid).abs() > 4.0 * bin
            && p3.level_db > weaker_level - 15.0
            && p3.prominence_db > weaker - 8.0
    }) {
        return None;
    }
    // No line at the midpoint (the continuous hump there may stand a few dB above its
    // surroundings, a line would be comparable to the pair).
    let k = spec.bin_of(mid).round().max(0.0) as usize;
    let mid_level = spec
        .db
        .iter()
        .skip(k.saturating_sub(4))
        .take(9)
        .fold(f64::NEG_INFINITY, |m, &v| m.max(f64::from(v)));
    if spec.prominence_near(mid, 4) > weaker - PAIR_MID_GAP_DB
        && mid_level > weaker_level - PAIR_MID_GAP_DB
    {
        return None;
    }
    Some((p1.freq.min(p2.freq), p1.freq.max(p2.freq)))
}

/// A line at the midpoint of a line pair must be this far below the weaker line of the pair,
/// in prominence or in level (dB). A slow MSK has a weak line at its centre too: the mean of
/// its random phase walk over a few hundred bits (200 bits at 50 Bd over 4 s: 12–15 dB below
/// in level, less in prominence where the pair's lines are spread).
const PAIR_MID_GAP_DB: f64 = 10.0;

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
    // First with peaks merged only within 4 segment bins (a slow MSK has its pair Br apart:
    // 50 Hz at 50 Bd), then, without a pair, merged within the clustering distance of the
    // candidates (step 8) without a Br, the spread of a fading line (MSK over HF).
    let pair_sep = (f64::from(n) * bw / 80.0).max(4.0 * seg_bin);
    let pair = line_pair(&spec, reach, lo, 4.0 * seg_bin)
        .or_else(|| line_pair(&spec, reach, lo, pair_sep))
        .and_then(|(a, b)| {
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
    // The envelope `|z|²` (computed only when needed): its line at the given Br against the
    // one at Br/2 tells a symbol clock from a cyclic feature of periodic data (a frame of 160
    // symbols has features at every multiple of Br/160, Br/2 among them).
    let env = std::cell::OnceCell::new();
    let env_db = |f: f64| {
        env.get_or_init(|| envelope_spectrum(&prep.z, prep.sr_w))
            .as_ref()
            .map_or(f64::NEG_INFINITY, |s| envelope_prominence(s, f))
    };
    let known_clock = known_raw.filter(|&b| {
        clock(b).is_some()
            && (clock(b / 2.0).is_none() || env_db(b) >= env_db(b / 2.0) + KNOWN_ENV_LEAD_DB)
    });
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
            side_br: known_raw.or(br_used),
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

/// A given Br whose half also has a clock feature ([`clock_centre`]) is still confirmed when
/// the envelope `|z|²` has a line at it this much (dB of prominence) stronger than at Br/2:
/// periodic data (a probe frame of 160 symbols) has cyclic features at every multiple of the
/// frame rate, the symbol clock is the envelope's strong line (8-PSK 2400 Bd with a 66.67 ms
/// frame: ≈ 44 dB at Br). A given 2·Br of rect pulses has its envelope line at Br/2… the true
/// Br, at least as strong, and is not confirmed.
const KNOWN_ENV_LEAD_DB: f64 = 6.0;

/// Spectrum of the envelope `|z|²` (mean removed) of `z` at `sr` (Blackman-Harris, segments
/// of up to 2¹⁶, zero padding 2).
fn envelope_spectrum(z: &[sa_core::Complex32], sr: f64) -> Option<PowerSpectrum> {
    if z.is_empty() {
        return None;
    }
    let p = (z.iter().map(|v| f64::from(v.norm_sqr())).sum::<f64>() / z.len() as f64) as f32;
    let e: Samples = z
        .iter()
        .map(|v| v.norm_sqr() - p)
        .collect::<Vec<f32>>()
        .into();
    let wp = WelchParams {
        fft_size: z.len().next_power_of_two().clamp(256, 1 << 16),
        zero_pad: 2,
        window: WindowKind::BlackmanHarris,
        overlap: 0.5,
        averaging: Averaging::Mean,
    };
    spectrum::welch(&e, (0, z.len()), sr, &wp, &sa_dsp::no_progress).ok()
}

/// Prominence (dB) of the envelope spectrum `s` at `|f|` (within two segment bins or 0.1 %
/// of `f`); `−∞` outside it.
fn envelope_prominence(s: &PowerSpectrum, f: f64) -> f64 {
    let f = f.abs();
    if f < DC_LINE_HZ || f > 0.9 * s.sample_rate / 2.0 {
        return f64::NEG_INFINITY;
    }
    let pad = (s.fft_len / s.seg_len.max(1)).max(1);
    let w = ((1e-3 * f / s.df).ceil() as usize).max(2 * pad);
    s.prominence_near(f, w)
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
    /// Br of the listed sidelines `f ± Br`: the given one (even unconfirmed: the caller asked
    /// for it), else `br`.
    side_br: Option<f64>,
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
                side_db: c.side_br.map(|b| {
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
    (sw > 0.0).then_some(sf / sw)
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
    centroid_of(&smoothed_inband(z, sr, half)?)
}

/// The centroid of [`signal_centroid`] from the smoothed in-band spectrum.
fn centroid_of(smooth: &[(f64, f64)]) -> Option<f64> {
    if smooth.is_empty() {
        return None;
    }
    let mut lv: Vec<f64> = smooth.iter().map(|p| p.1).collect();
    lv.sort_by(f64::total_cmp);
    let top = lv[lv.len() - 1];
    let thr = (lv[lv.len() / 5] + 10.0)
        .max(top - 30.0)
        .min(top - CENTROID_SPAN_DB);
    let (mut sw, mut sf) = (0.0, 0.0);
    for &(f, db) in smooth {
        if db >= thr {
            let p = 10f64.powf(db / 10.0);
            sw += p;
            sf += p * f;
        }
    }
    (sw > 0.0).then_some(sf / sw)
}

/// The in-band (`±half`) spectrum of `z` (Hz, dB), smoothed over [`CENTROID_SMOOTH`] of the
/// in-band bins ([`signal_centroid`]). `None` with fewer than 8 in-band bins.
fn smoothed_inband(z: &[sa_core::Complex32], sr: f64, half: f64) -> Option<Vec<(f64, f64)>> {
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
    Some(smooth)
}

/// [`smoothed_inband`] without the narrow lines: the in-band power is first median-filtered
/// over [`ROBUST_MEDIAN`] of the in-band bins (a line or a hum comb covers a few bins of each
/// window and is ignored; the continuous spectrum of the signal and its edges stay), then
/// smoothed as [`smoothed_inband`]. For the occupied band of H-4 rule 3.
fn smoothed_inband_robust(x: &Samples, sr: f64, half: f64) -> Option<Vec<(f64, f64)>> {
    let wp = WelchParams {
        fft_size: x.len().next_power_of_two().clamp(256, 1 << 14),
        zero_pad: 1,
        window: WindowKind::Hann,
        overlap: 0.5,
        averaging: Averaging::Mean,
    };
    let s = spectrum::welch(x, (0, x.len()), sr, &wp, &sa_dsp::no_progress).ok()?;
    let mut inband: Vec<(f64, f64)> = (0..s.db.len())
        .map(|k| (s.freq(k), 10f64.powf(f64::from(s.db[k]) / 10.0)))
        .filter(|(f, _)| f.abs() <= half)
        .collect();
    if inband.len() < 8 {
        return None;
    }
    inband.sort_by(|a, b| a.0.total_cmp(&b.0));
    let m = ((inband.len() as f64 * ROBUST_MEDIAN) as usize / 2).max(2);
    let mut buf = Vec::with_capacity(2 * m + 1);
    let med: Vec<f64> = (0..inband.len())
        .map(|k| {
            let (a, b) = (k.saturating_sub(m), (k + m + 1).min(inband.len()));
            buf.clear();
            buf.extend(inband[a..b].iter().map(|p| p.1));
            let mid = buf.len() / 2;
            *buf.select_nth_unstable_by(mid, f64::total_cmp).1
        })
        .collect();
    let w = ((inband.len() as f64 * CENTROID_SMOOTH) as usize / 2).max(1);
    let mut cum = Vec::with_capacity(med.len() + 1);
    cum.push(0.0);
    for &p in &med {
        cum.push(cum[cum.len() - 1] + p);
    }
    Some(
        (0..med.len())
            .map(|k| {
                let (a, b) = (k.saturating_sub(w), (k + w + 1).min(med.len()));
                let p = (cum[b] - cum[a]) / (b - a) as f64;
                (inband[k].0, 10.0 * p.max(1e-300).log10())
            })
            .collect(),
    )
}

/// The in-band (`±half`) power spectrum of `x` (Hz, linear power), not smoothed: Welch, Hann,
/// as [`smoothed_inband_robust`], and the equivalent noise bandwidth of a bin (Hz). Empty
/// with fewer than 8 in-band bins.
fn inband_psd(x: &Samples, sr: f64, half: f64) -> (Vec<(f64, f64)>, f64) {
    let wp = WelchParams {
        fft_size: x.len().next_power_of_two().clamp(256, 1 << 14),
        zero_pad: 1,
        window: WindowKind::Hann,
        overlap: 0.5,
        averaging: Averaging::Mean,
    };
    let Ok(s) = spectrum::welch(x, (0, x.len()), sr, &wp, &sa_dsp::no_progress) else {
        return (Vec::new(), 0.0);
    };
    let mut inband: Vec<(f64, f64)> = (0..s.db.len())
        .map(|k| (s.freq(k), 10f64.powf(f64::from(s.db[k]) / 10.0)))
        .filter(|(f, _)| f.abs() <= half)
        .collect();
    if inband.len() < 8 {
        return (Vec::new(), 0.0);
    }
    inband.sort_by(|a, b| a.0.total_cmp(&b.0));
    (inband, s.enbw_hz)
}

/// Noise variance per sample of the complex `x` (sampled at `sr`): the
/// [`NOISE_FLOOR_QUANTILE`] of its in-band (`±half`) spectrum as a white floor (a complex
/// spectrum reads `PSD·ENBW` for noise of density `PSD`, variance `PSD·sr`). Over the noise
/// floor when the signal fills the band.
fn noise_floor(x: &Samples, sr: f64, half: f64) -> Option<f64> {
    let (psd, enbw) = inband_psd(x, sr, half);
    if psd.is_empty() || enbw <= 0.0 {
        return None;
    }
    let mut p: Vec<f64> = psd.iter().map(|q| q.1).collect();
    let k = ((p.len() as f64 * NOISE_FLOOR_QUANTILE) as usize).min(p.len() - 1);
    let floor = *p.select_nth_unstable_by(k, f64::total_cmp).1;
    Some(floor * sr / enbw)
}

/// Quantile of the in-band spectrum taken as the noise floor ([`noise_floor`]).
const NOISE_FLOOR_QUANTILE: f64 = 0.1;

/// The smoothed in-band spectrum the occupied band is taken from: [`smoothed_inband_robust`]
/// (lines ignored), unless it keeps less than [`ROBUST_KEEP`] of the power of the plain
/// [`smoothed_inband`]: then the signal is a line comb itself (periodic data over the whole
/// record: the median left the noise floor, centred at sr/4) and the plain one is used.
fn occupied_spectrum(x: &Samples, sr: f64, half: f64) -> Option<Vec<(f64, f64)>> {
    let robust = smoothed_inband_robust(x, sr, half);
    let plain = x.as_complex().and_then(|z| smoothed_inband(z, sr, half));
    let power = |s: &[(f64, f64)]| s.iter().map(|p| 10f64.powf(p.1 / 10.0)).sum::<f64>();
    match (robust, plain) {
        (Some(r), Some(p)) if power(&r) < ROBUST_KEEP * power(&p) => Some(p),
        (r, p) => r.or(p),
    }
}

/// Least fraction of the power the robust spectrum keeps for [`occupied_spectrum`] (a hum comb
/// of nine lines at −16 dB each takes about 20 %; a line comb of periodic data at 25 dB SNR
/// keeps the noise floor only).
const ROBUST_KEEP: f64 = 0.25;

/// Median window of [`smoothed_inband_robust`], fraction of the in-band bins.
const ROBUST_MEDIAN: f64 = 1.0 / 32.0;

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
    /// Suggested n-Ary (smallest N with a clear line; 4 with the QAM hint for N = 12; the
    /// symmetry of coincident lines, [`Self::agreement`]).
    pub n_ary: Option<u32>,
    /// The order N whose line was chosen.
    pub order: Option<u32>,
    /// Carrier from that line.
    pub carrier: Option<f64>,
    /// Probably QAM: the line suggests it ([`Self::qam_line`]) and the equalized
    /// constellation confirms it ([`QamEvidence::is_qam`]).
    pub qam_hint: bool,
    /// The line suggests QAM: a weak line at N = 4 (share below [`QAM_SHARE`]) or the first
    /// clear line at N = 12. Not enough alone: QPSK through multipath, at a low SNR or in a
    /// short fragment has a weak X⁴ line too.
    pub qam_line: bool,
    /// The equalized constellation's evidence, measured when [`Self::qam_line`] (`None`
    /// otherwise, or when the fragment is too short for the equalizer).
    pub qam_evidence: Option<QamEvidence>,
    /// [`Self::qam_line`], but no Br candidate centres the signal's band on the carrier (the
    /// line may be a sideline, not the carrier): not checked for QAM, no hint.
    pub qam_off_centre: bool,
    /// MSK / GMSK-like: a line pair spaced Br at X² (carrier = centre); no n-Ary suggested.
    pub msk_like: Option<LinePair>,
    /// FSK-like: an X^N line at the midpoint of these two tones of the plain spectrum was
    /// rejected ([`RejectReason::FskTones`]: an FSK with an integer index) and no n-Ary was
    /// suggested.
    pub fsk_like: Option<(f64, f64)>,
    /// The plain spectrum has a line comb in the occupied band: its tones were not
    /// subtracted.
    pub plain_comb: bool,
    /// Two strong comparable tones of the plain spectrum that switch (an FSK with an integer
    /// index: its tones are lines), whatever order was suggested; `None` with a line comb.
    pub plain_fsk: Option<(f64, f64)>,
    /// The Br of the result and where it comes from (`None` when nothing confirms one).
    pub br: Option<ResultBr>,
    /// Sidelines `N·Fc ± Δ` of the result's line whose spacing Δ (Hz) no clock feature of the
    /// signal confirms as Br (periodic data, a spur): reported, not taken as Br.
    pub sidelines_unconfirmed: Option<f64>,
    /// Confidence of the suggested n-Ary (H-4; `None` without one).
    pub confidence: Option<Confidence>,
    /// Clear lines that were not taken, with the reason (H-4), in the order tried.
    pub rejected: Vec<Rejection>,
    /// Discrete lines of the plain (X¹) spectrum; the `removed` ones were subtracted before
    /// powering (H-4).
    pub tones: Vec<PlainTone>,
    /// The selection is a tone and nothing else: what is left after removing it is
    /// [`TONE_ONLY_DB`] below it (no order is tried).
    pub tone_only: bool,
    /// Every order tried.
    pub orders: Vec<OrderCheck>,
    /// Coincident lines ([`coincident_lines`]): no order's line passed alone, but the
    /// strongest lines of these orders agree on the carrier; the suggestion is theirs
    /// (confidence low; [`Self::order`] is the most precise one, [`Self::carrier`] their
    /// weighted carrier).
    pub agreement: Option<Agreement>,
    /// Full result of the chosen (or last) order.
    #[serde(skip)]
    pub result: Option<HarmonicsResult>,
}

impl AutoHarmonics {
    /// The note after the suggested n-Ary: `" (first line at X^12: probably QAM)"`,
    /// `" (weak line: probably QAM)"`, for coincident lines `" (X^8/X^12 lines agree:
    /// probably QAM-16/32/64)"` (an agreement is reported only with the equalizer's QAM
    /// evidence), or empty.
    pub fn qam_note(&self) -> String {
        if let Some(a) = &self.agreement {
            return format!(" ({} lines agree: probably QAM-16/32/64)", a.label());
        }
        match (self.qam_hint, self.order) {
            (true, Some(12)) => " (first line at X^12: probably QAM)",
            (true, _) => " (weak line: probably QAM)",
            _ => "",
        }
        .to_string()
    }

    /// The one-line verdict: the suggested n-Ary with its carrier and confidence, the MSK /
    /// FSK-like result, or why there is none.
    pub fn verdict(&self) -> String {
        if let (Some(n), Some(fc)) = (self.n_ary, self.carrier) {
            return format!(
                "n-Ary {n}{}, carrier {fc:.3} Hz, confidence {}",
                self.qam_note(),
                self.confidence.map_or("low", |c| c.label())
            );
        }
        if let Some(p) = self.msk_like {
            let n = f64::from(self.result.as_ref().map_or(2, |r| r.n).max(1));
            return format!(
                "MSK/GMSK/OQPSK-like: X^{n} line pair {:.3} / {:.3} Hz without a centre line, \
                 carrier {:.3} Hz (the centre), Br {:.3} Bd (bit rate; OQPSK symbol rate Br/2), \
                 tones {:.3} / {:.3} Hz (shift {:.3} Hz); no PSK n-Ary",
                p.lines.0,
                p.lines.1,
                p.carrier,
                p.br,
                p.lines.0 / n,
                p.lines.1 / n,
                (p.lines.1 - p.lines.0) / n
            );
        }
        if let Some((f1, f2)) = self.fsk_like {
            return format!(
                "FSK-like: two tones {f1:.3} / {f2:.3} Hz (shift {:.3} Hz) in the plain spectrum, \
                 an FSK with an integer index; no PSK n-Ary",
                f2 - f1
            );
        }
        if self.tone_only {
            return "Only a tone: no modulation, no n-Ary".to_string();
        }
        if self.rejected.is_empty() {
            "No n-Ary: no order has a clear line (not PSK/QAM, too noisy, or select the band)"
                .to_string()
        } else {
            "No n-Ary: no clear line passed the selection rules (not PSK/QAM, or select the band \
             / give Br)"
                .to_string()
        }
    }

    /// The candidate `c` of order `n` was rejected (H-4): the rule.
    pub fn rejection_of(&self, n: u32, c: &LineCandidate) -> Option<&RejectReason> {
        let tol = 1e-6 * c.freq_n.abs().max(1.0);
        self.rejected
            .iter()
            .find(|r| r.n == n && (r.freq_n - c.freq_n).abs() <= tol.max(0.01))
            .map(|r| &r.reason)
    }

    /// The chosen order's check.
    pub fn chosen(&self) -> Option<&OrderCheck> {
        self.order
            .and_then(|n| self.orders.iter().find(|o| o.n == n))
    }

    /// The reasons behind the result (H-4 rule 5), one line each: without a suggestion why
    /// (first), the tones subtracted and the rejected lines.
    pub fn reasons(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.tone_only {
            out.push(
                "Only a tone: nothing is left after removing it (no modulation, no n-Ary)"
                    .to_string(),
            );
        } else if self.n_ary.is_none() && self.msk_like.is_none() && self.fsk_like.is_none() {
            out.push(if self.rejected.is_empty() {
                "No order has a clear line: not PSK/QAM, too noisy, or select the signal's band"
                    .to_string()
            } else {
                "No clear line passed the selection rules: not PSK/QAM, or select the signal's \
                 band / give Br"
                    .to_string()
            });
        }
        if self.plain_comb {
            out.push(format!(
                "The plain spectrum has a line comb in the band ({} lines): its lines are not \
                 removed",
                self.tones.len()
            ));
        }
        out.extend(self.tones.iter().filter(|t| t.removed).map(|t| {
            format!(
                "Tone at {:.3} Hz in the plain spectrum (share {:.3}): removed before powering",
                t.freq, t.share
            )
        }));
        out.extend(self.rejected.iter().map(|r| r.to_string()));
        if let Some(a) = &self.agreement {
            let all: Vec<String> = a.orders.iter().map(|n| format!("X^{n}")).collect();
            let stray: Vec<String> = a
                .orders
                .iter()
                .filter(|n| !a.fitting.contains(n))
                .map(|n| format!("X^{n}"))
                .collect();
            out.push(format!(
                "No line is clear alone, but the strongest lines of {} agree on the carrier \
                 {:.3} Hz: {}{}; confidence low",
                all.join(", "),
                a.carrier,
                if a.qam {
                    format!(
                        "the pattern of a π/2-symmetric constellation ({}: QAM-16/32/64, \
                         n-Ary 4)",
                        a.label()
                    )
                } else {
                    format!("PSK-{}", a.n_ary)
                },
                if stray.is_empty() {
                    String::new()
                } else {
                    format!(" ({} does not fit it)", stray.join(", "))
                }
            ));
        }
        if self.qam_line {
            let what = match &self.agreement {
                Some(a) => format!("Coincident {} lines", a.label()),
                None if self.order == Some(12) => "First line at X^12".to_string(),
                None => "Weak X^4 line".to_string(),
            };
            let x12 = self.order == Some(12) && self.agreement.is_none();
            out.push(match self.qam_evidence {
                Some(e) => format!(
                    "{what}; equalized constellation (ISD corrector, AM, {} symbols): E|y|^4 \
                     {:.2}, QAM vs QPSK fit {:+.3}/symbol: {}",
                    e.symbols,
                    e.k4,
                    e.llr,
                    match (e.is_qam(), x12) {
                        (true, _) => "QAM-like".to_string(),
                        (false, false) if e.k4 > QAM_K4_MAX => {
                            "no constellation (bursts with gaps, or noise?), no QAM hint".into()
                        }
                        (false, false) if e.k4 >= QAM_K4_MIN && e.llr > 0.0 => format!(
                            "rings that come and go over windows of {QAM_WINDOW_SYMBOLS} \
                             symbols (lower decile of E|y|^4 {:.2}, spread {:.2}): residual \
                             ISI of a fading channel (QPSK?), not QAM's rings, no QAM hint",
                            e.k4_low, e.k4_spread
                        ),
                        (false, false) => {
                            "not QAM-like (QPSK through multipath / noise?), no QAM hint".into()
                        }
                        (false, true) if e.k4 < QAM_K4_MIN => {
                            "constant modulus after equalization: not QAM (PSK-12?); X^12 \
                             alone does not fix the n-Ary, confidence low"
                                .into()
                        }
                        (false, true) => {
                            "not QAM-like; X^12 alone does not fix the n-Ary, confidence low".into()
                        }
                    }
                ),
                None if self.qam_off_centre => format!(
                    "{what}, but the band is not centred on its carrier (a sideline?): not \
                     checked for QAM, no QAM hint{}",
                    if x12 { ", confidence low" } else { "" }
                ),
                None if x12 => format!(
                    "{what}, but the fragment could not be equalized to check for QAM: X^12 \
                     alone does not fix the n-Ary, confidence low"
                ),
                None => format!(
                    "{what}, but the fragment could not be equalized to check for QAM: no QAM \
                     hint"
                ),
            });
        }
        out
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
/// ±k·Br are much weaker), re-measured as a [`HarmonicLine`] (with the plain `tones`
/// subtracted, as the order was computed); `None` if there is none.
fn next_line(
    sig: &Signal,
    sel: &Selection,
    r: &HarmonicsResult,
    tones: &[f64],
) -> Option<HarmonicsResult> {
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
    let l = measure_line_without(
        sig,
        sel,
        r.n,
        Normalize::Magnitude,
        (c.freq_n - d, c.freq_n + d),
        tones,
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
///
/// H-4: before the orders are tried, the plain (X¹) spectrum of the selection is examined
/// ([`PlainTone`]): strong discrete lines (CW tones, pilots, a DC offset) are subtracted from
/// the signal before it is raised to the power N, and every clear line of an order must pass
/// the selection rules of [`RejectReason`] (clock line, tone, outside the occupied band, line
/// comb, confirmation at X^{2N}). A rejected line is reported in
/// [`AutoHarmonics::rejected`]; a candidate of the same order other than the strongest is
/// accepted only with symmetric ±Br sidelines. The result carries a [`Confidence`].
pub fn auto_with(
    sig: &Signal,
    sel: &Selection,
    br: Option<f64>,
    progress: Progress<'_>,
) -> Result<AutoHarmonics, OpError> {
    // A NaN / ±inf sample spreads over every spectrum it enters (one sample wiped out the
    // whole suggestion): such samples count as 0 (the selected range is copied).
    if let Some((frag, fsel, start)) = finite_fragment(sig, sel) {
        let mut a = auto_with_finite(&frag, &fsel, br, progress)?;
        if let Some(r) = a.result.as_mut() {
            r.range = (r.range.0 + start, r.range.1 + start);
        }
        return Ok(a);
    }
    auto_with_finite(sig, sel, br, progress)
}

/// [`auto_with`] on finite samples.
fn auto_with_finite(
    sig: &Signal,
    sel: &Selection,
    br: Option<f64>,
    progress: Progress<'_>,
) -> Result<AutoHarmonics, OpError> {
    let known = br.filter(|b| b.is_finite() && *b >= MIN_BR);
    // Progress never goes back (an X^{2N} of a confirmation is computed ahead of its turn).
    let reached = std::sync::atomic::AtomicU32::new(0.0f32.to_bits());
    // A Break is remembered: some closing ticks (an order's last 1.0) ignore it.
    let broke = std::sync::atomic::AtomicBool::new(false);
    let mono = |x: f32| {
        use std::sync::atomic::Ordering::Relaxed;
        let v = x.max(f32::from_bits(reached.load(Relaxed)));
        reached.store(v.to_bits(), Relaxed);
        let c = progress(v);
        if c.is_break() {
            broke.store(true, Relaxed);
        }
        c
    };
    let progress: Progress<'_> = &mono;
    let stopped = || broke.load(std::sync::atomic::Ordering::Relaxed);
    let plain = plain_spectrum(sig, sel, known, &stage(progress, 0.0, PLAIN_PROGRESS))?;
    if stopped() {
        return Err(OpError::Cancelled);
    }
    // Only a tone (nothing left after removing it): no modulation.
    if plain.tone_only {
        if progress(1.0).is_break() {
            return Err(OpError::Cancelled);
        }
        return Ok(AutoHarmonics {
            n_ary: None,
            order: None,
            carrier: None,
            qam_hint: false,
            qam_line: false,
            qam_evidence: None,
            qam_off_centre: false,
            msk_like: None,
            fsk_like: None,
            plain_comb: plain.comb,
            plain_fsk: plain.fsk,
            br: None,
            sidelines_unconfirmed: None,
            confidence: None,
            rejected: Vec::new(),
            tones: plain.tones.clone(),
            tone_only: true,
            orders: Vec::new(),
            agreement: None,
            result: None,
        });
    }
    let removed: Vec<f64> = plain
        .tones
        .iter()
        .filter(|t| t.removed)
        .map(|t| t.freq)
        .collect();
    // Every order computed (also the X^{2N} of a confirmation, computed ahead of its turn).
    let cache: std::cell::RefCell<Vec<(u32, std::rc::Rc<HarmonicsResult>)>> = Default::default();
    let compute = |n: u32, p: Progress<'_>| -> Result<std::rc::Rc<HarmonicsResult>, OpError> {
        if let Some(r) = cache.borrow().iter().find(|(m, _)| *m == n) {
            return Ok(r.1.clone());
        }
        let params = HarmonicsParams {
            n,
            br,
            ..HarmonicsParams::default()
        };
        let r = std::rc::Rc::new(harmonics_without(sig, sel, &params, &removed, p)?);
        cache.borrow_mut().push((n, r.clone()));
        Ok(r)
    };
    let k = AUTO_ORDERS.len() as f32;
    let span = |a: f32| PLAIN_PROGRESS + (ORDERS_PROGRESS_END - PLAIN_PROGRESS) * a;
    // The X^{2N} of a confirmation, with the progress share of its own turn; a cancellation
    // is kept and returned after the order's rules.
    let cancelled = std::cell::Cell::new(false);
    let lookup = |n: u32| {
        let i = AUTO_ORDERS.iter().position(|&m| m == n)? as f32;
        match compute(n, &stage(progress, span(i / k), span((i + 1.0) / k))) {
            Ok(r) => Some(r),
            Err(OpError::Cancelled) => {
                cancelled.set(true);
                None
            }
            Err(_) => None,
        }
    };
    let rules = Rules {
        plain: &plain,
        known,
        seen: std::cell::Cell::new(None),
        cochannel: std::cell::Cell::new(None),
        sr: sig.info.sample_rate,
        order: &lookup,
    };
    let mut orders = Vec::new();
    let mut chosen = None;
    let mut confidence = None;
    let mut rejected = Vec::new();
    let mut last = None;
    let mut msk = None;
    // A lower order dividing the chosen one had the same carrier, rejected as a clock line.
    let mut clock_lower = false;
    // Whether a DC line of z^N may be an I/Q artefact (computed on the first DC line).
    let mut artefact: Option<bool> = None;
    for (i, &n) in AUTO_ORDERS.iter().enumerate() {
        let r = match compute(
            n,
            &stage(progress, span(i as f32 / k), span((i + 1) as f32 / k)),
        ) {
            Ok(_) if stopped() => return Err(OpError::Cancelled),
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
        // The MSK line pair is an X² / X⁴ feature (frequency deviation ±Br/4); two clock
        // lines, or a pair whose spacing contradicts the given Br, are none.
        if n % 2 == 0
            && n <= 4
            && let Some(pr) = r.pair
        {
            match rules.not_msk_pair(&r, &pr) {
                None => {
                    msk = Some(pr);
                    last = Some(r);
                    break;
                }
                Some(reason) => rejected.push(Rejection {
                    n,
                    freq_n: pr.lines.0,
                    carrier: pr.carrier,
                    reason,
                }),
            }
        }
        let ctx = Ctx {
            sig,
            sel,
            tones: &removed,
        };
        let picked = select_line(&ctx, &r, &rules, &mut artefact, &mut rejected);
        if cancelled.get() || stopped() {
            return Err(OpError::Cancelled);
        }
        if let Some((r2, c)) = picked {
            // A line at the same carrier rejected at a lower order dividing N: N may be a
            // multiple of the n-Ary, so not high.
            let fc = r2.line.map_or(f64::NAN, |l| l.carrier);
            let same = |x: &&Rejection| {
                x.n < n && n % x.n == 0 && (x.carrier - fc).abs() <= SAME_CARRIER_HZ
            };
            let lower = rejected.iter().any(|x| same(&x));
            clock_lower = rejected
                .iter()
                .filter(same)
                .any(|x| matches!(x.reason, RejectReason::ClockLine { .. }));
            chosen = Some(r2);
            confidence = Some(if lower { c.min(Confidence::Medium) } else { c });
            break;
        }
        if rules.seen.get().is_none() {
            rules.seen.set(r.br_used.filter(|_| r.centre_clock));
        }
        last = Some(r);
    }
    // Coincident lines: no line passed (none was clear), but the strongest lines of several
    // orders imply the same carrier — evidence together, never over a line that passed.
    let agreement = if chosen.is_none() && msk.is_none() && plain.fsk.is_none() && !plain.comb {
        // Only weak lines: a clear line was judged by the rules (a rejected one, e.g. the
        // mixing product of two signals on close carriers that every X^{4k} has at their
        // centre, stays rejected).
        let rejected_line = |n: u32, l: &HarmonicLine, bin: f64| {
            rejected
                .iter()
                .any(|x| x.n == n && (x.freq_n - l.freq_n).abs() <= bin)
        };
        let lines: Vec<OrderLine> = cache
            .borrow()
            .iter()
            .filter_map(|(n, r)| {
                let bin = r.spectrum.sample_rate / r.spectrum.seg_len.max(1) as f64;
                let l = r.line?;
                (!l.clear && !rejected_line(*n, &l, bin)).then_some((*n, l, bin))
            })
            .collect();
        let tones: Vec<f64> = plain.tones.iter().map(|t| t.freq).collect();
        // The band must centre on the common carrier ([`agreement_centred`]): lines that
        // agree on a sideline or on an FSK tone are no carrier.
        coincident_lines(&lines, plain.power_band, &tones, plain.bin).filter(|a| {
            cache
                .borrow()
                .iter()
                .find(|(n, _)| *n == a.reference)
                .is_some_and(|(_, r)| {
                    agreement_centred(&plain, rules.br(r), a.carrier, sig.info.sample_rate)
                })
        })
    } else {
        None
    };
    // The equalized constellation at the carrier and the Br candidates ([`evidence_brs`]):
    // the most compact result (lowest `E|y|⁴`), and whether no candidate fitted the carrier.
    let evidence_at =
        |fc: f64, r: &HarmonicsResult| -> Result<(Option<QamEvidence>, bool), OpError> {
            let brs = evidence_brs(&plain, rules.known, rules.br(r), fc);
            let from = f32::from_bits(reached.load(std::sync::atomic::Ordering::Relaxed))
                .clamp(ORDERS_PROGRESS_END, 0.99);
            let k = brs.len().max(1) as f32;
            let mut best: Option<QamEvidence> = None;
            for (i, &b) in brs.iter().enumerate() {
                let a = from + (1.0 - from) * i as f32 / k;
                let z = from + (1.0 - from) * (i + 1) as f32 / k;
                match qam_evidence(sig, sel, fc, b, &stage(progress, a, z)) {
                    Ok(e) => {
                        if best.is_none_or(|x| e.k4 < x.k4) {
                            best = Some(e);
                        }
                    }
                    Err(OpError::Cancelled) => return Err(OpError::Cancelled),
                    // Too short for the equalizer: no evidence.
                    Err(_) => {}
                }
            }
            Ok((best, brs.is_empty()))
        };
    // An agreement is reported only when the equalized constellation is QAM ([`QamEvidence::
    // is_qam`]): lines of several orders also agree on the tones of an M-FSK (h = 1: each tone
    // is a line of every power; h = 0.5…2 too), whose equalized constellation is a constant
    // modulus (`E|y|⁴` 1.00…1.03 against 1.30…1.35 for QAM-16/32). The PSK-g patterns only
    // keep a weak PSK-8 / BPSK from reading as QAM; their constant modulus is the FSK's, so
    // they are never reported. X^8/X^16 alone (QAM-32 without its X⁴ / X^12 lines, else
    // PSK-8) is checked too: QAM evidence makes it the QAM pattern.
    let mut agreement_evidence = None;
    let agreement = match agreement {
        Some(a) if a.qam || a.n_ary == 8 => {
            let r = cache
                .borrow()
                .iter()
                .find(|(n, _)| *n == a.reference)
                .map(|(_, r)| std::rc::Rc::clone(r));
            match r {
                Some(r) => match evidence_at(a.carrier, &r)? {
                    (Some(e), false) if e.is_qam() => {
                        agreement_evidence = Some(e);
                        Some(Agreement {
                            n_ary: 4,
                            qam: true,
                            ..a
                        })
                    }
                    _ => None,
                },
                None => None,
            }
        }
        _ => None,
    };
    if let Some(a) = &agreement {
        chosen = cache
            .borrow()
            .iter()
            .find(|(n, _)| *n == a.reference)
            .map(|(_, r)| (**r).clone());
        confidence = Some(Confidence::Low);
    }
    let line = chosen.as_ref().and_then(|r| r.line);
    let order = chosen.as_ref().map(|r| r.n);
    let fc = agreement
        .as_ref()
        .map(|a| a.carrier)
        .or(line.map(|l| l.carrier));
    // The line suggests QAM: the first line at X^12 (not when X⁴ had the carrier and lost
    // it to the clock rule only), a weak line at X⁴, or coincident lines of the multiples of
    // 4 …
    let qam_line = agreement.as_ref().map_or(
        (order == Some(12) && !clock_lower)
            || (order == Some(4) && line.is_some_and(|l| l.share < QAM_SHARE)),
        |a| a.qam,
    );
    // … which multipath, noise or a short fragment also give QPSK: the equalized
    // constellation decides.
    let mut qam_off_centre = false;
    let qam_evidence = match (qam_line, fc, chosen.as_ref()) {
        // The agreement was checked at its carrier already.
        _ if agreement.is_some() => agreement_evidence,
        (true, Some(fc), Some(r)) => {
            let (e, off) = evidence_at(fc, r)?;
            qam_off_centre = off;
            e
        }
        _ => None,
    };
    if progress(1.0).is_break() || stopped() {
        return Err(OpError::Cancelled);
    }
    let qam_hint = qam_line && qam_evidence.is_some_and(|e| e.is_qam());
    // A first line at X^12 without QAM evidence (a constant modulus after the equalizer, e.g.
    // PSK-12, or no evidence at all): X^12 alone does not fix the n-Ary.
    let confidence = if order == Some(12) && !qam_hint {
        confidence.map(|c| c.min(Confidence::Low))
    } else {
        confidence
    };
    let result = chosen.or_else(|| last.map(|r| (*r).clone()));
    let fsk_like = plain.fsk.filter(|_| {
        order.is_none()
            && msk.is_none()
            && rejected
                .iter()
                .any(|r| matches!(r.reason, RejectReason::FskTones { .. }))
    });
    let (result_br, sidelines_unconfirmed) = match msk {
        Some(p) => (
            Some(ResultBr {
                br: p.br,
                source: BrSource::LinePair,
            }),
            None,
        ),
        // Only a suggestion has a Br of its own: the last order tried of a selection without
        // one is no evidence (FSK h = 1: its X^16 "sidelines" at 2·Br).
        None => chosen_ref(&result, order).map_or((None, None), |r| report_br(&plain, r)),
    };
    Ok(AutoHarmonics {
        // N = 12 first: a π/2-symmetric constellation (QAM, PhasePlane n-Ary 4) when the
        // equalized constellation agrees; PSK-12 has its first line at 12 too.
        n_ary: agreement
            .as_ref()
            .map(|a| a.n_ary)
            .or(order.map(|n| if n == 12 { 4 } else { n })),
        order,
        carrier: fc.or(msk.map(|p| p.carrier)),
        agreement,
        qam_hint,
        qam_line,
        qam_evidence,
        qam_off_centre,
        msk_like: msk,
        fsk_like,
        plain_comb: plain.comb,
        plain_fsk: plain.fsk,
        br: result_br,
        sidelines_unconfirmed,
        confidence,
        rejected,
        tones: plain.tones.clone(),
        tone_only: false,
        orders,
        result,
    })
}

/// Coincident lines (H-4): no order has a line that passed the rules, but the strongest
/// lines of several orders imply the same carrier ([`coincident_lines`]).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Agreement {
    /// The orders whose strongest lines agree, ascending.
    pub orders: Vec<u32>,
    /// The orders of the suggested symmetry among them (QAM: the multiples of 4).
    pub fitting: Vec<u32>,
    /// Carrier (Hz): the agreeing lines' carriers weighted by their precision (`1/tol²`).
    pub carrier: f64,
    /// Suggested n-Ary: 4 for the QAM pattern, else the orders' greatest common divisor
    /// ([`coincident_lines`]). [`auto`] reports only the QAM pattern with the equalizer's QAM
    /// evidence (n-Ary 4; an X^8/X^16 PSK-8 pattern with QAM evidence too).
    pub n_ary: u32,
    /// The QAM pattern: n-Ary 4 from at least two multiples of 4 (QAM-16/32/64 have lines at
    /// N = 4, 8, 12, 16 only, cross QAM-32 a very weak one at 4), with X⁴ or X^12 among
    /// them; QPSK or QAM, the equalized constellation decides the note.
    pub qam: bool,
    /// The order whose line is the most precise (its result is the one reported).
    pub reference: u32,
}

impl Agreement {
    /// `"X^8/X^12"` of [`Self::fitting`].
    pub fn label(&self) -> String {
        self.fitting
            .iter()
            .map(|n| format!("X^{n}"))
            .collect::<Vec<_>>()
            .join("/")
    }
}

/// Least SNR (dB in its bin) of an order's strongest line for [`coincident_lines`]. Noise
/// lines reach it too (the agreement in frequency is the evidence); it drops the lines that
/// are no peak at all.
pub const AGREE_MIN_SNR_DB: f64 = 9.0;
/// Tolerance of [`coincident_lines`] per order, in bins of its spectrum divided by N: two
/// orders agree when their carriers differ by at most the sum of their tolerances. The
/// lines of a short HF burst with multipath (0.46 s, bin 2.2 Hz) were 1.0 Hz apart at X^8 and
/// X^12 (3.7 bins of X^8); clean signals agree within 0.02 Hz. On noise, the strongest lines
/// of two orders fall that close by chance with a probability ≈ 2·(tol₁ + tol₂)/region per
/// pair: X^8/X^12 at a 2.17 Hz bin (tolerances 0.81 + 0.54 Hz) over an ≈ 840 Hz occupied
/// band ≈ 3e-3, a few 1e-2 over the pairs of the seven orders. The other conditions (SNR,
/// band, tones, a pattern with a line of its own, the centring) remove most of these:
/// measured 0 agreements on 300 noise and 60 OFDM records (8000 Hz, 3.3 s).
pub const AGREE_BINS: f64 = 3.0;

/// An order's strongest line for [`coincident_lines`]: `(N, line, bin of z^N in Hz)`.
pub type OrderLine = (u32, HarmonicLine, f64);

fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// Coincident lines (H-4): `lines` are the orders' strongest lines `(N, line, bin of the
/// spectrum of z^N in Hz)` that are not clear ([`auto`] passes only those: a clear line was
/// judged by the selection rules). A line takes part when its Measurement of Freq status is Ok, its
/// SNR at least [`AGREE_MIN_SNR_DB`], its carrier inside `band` (the occupied band, when
/// known) and not at one of `tones` (the plain spectrum's discrete lines, within
/// `tone_tol`). The largest group of lines that agree with one of them (within
/// [`AGREE_BINS`]·bin/N each) counts when it has:
/// * at least two orders whose greatest common divisor g ≥ 2 has a line itself, three for
///   g = 2 or an odd g (PSK-g; g = 4 is QPSK or QAM, [`Agreement::qam`]): a weak PSK-8 with X^8/X^16
///   or a BPSK with X²/X⁴/X⁸ is no QAM;
/// * or else at least two multiples of 4 including 4 or 12 — the QAM pattern (n-Ary 4): QAM
///   has lines at N = 4·k only, cross QAM-32 hardly at 4, PSK-8 none at 4 or 12 (a stray
///   line of another order, e.g. X^6 of an HF burst, is reported but does not count), and no
///   X³ line among the group (an 8-FSK tone).
///
/// Lines at both X² and X³ are a tone or a residual carrier (every power has its line), not a
/// suppressed carrier: no agreement.
pub fn coincident_lines(
    lines: &[OrderLine],
    band: Option<(f64, f64)>,
    tones: &[f64],
    tone_tol: f64,
) -> Option<Agreement> {
    let tol = |n: u32, bin: f64| AGREE_BINS * bin / f64::from(n.max(1));
    let ok: Vec<&OrderLine> = lines
        .iter()
        .filter(|(n, l, bin)| {
            l.ok && l.snr_db >= AGREE_MIN_SNR_DB
                && l.carrier.is_finite()
                && bin.is_finite()
                && *bin > 0.0
                && *n >= 2
                && band.is_none_or(|(a, b)| (a..=b).contains(&l.carrier))
                && !tones
                    .iter()
                    .any(|t| (t - l.carrier).abs() <= tone_tol.max(tol(*n, *bin)))
        })
        .collect();
    // The largest group agreeing with one reference line; ties: the most precise reference.
    let mut best: Option<(usize, f64, Vec<&OrderLine>)> = None;
    for r in &ok {
        let tr = tol(r.0, r.2);
        let group: Vec<_> = ok
            .iter()
            .copied()
            .filter(|m| (m.1.carrier - r.1.carrier).abs() <= tr + tol(m.0, m.2))
            .collect();
        let better = best
            .as_ref()
            .is_none_or(|(k, t, _)| group.len() > *k || (group.len() == *k && tr < *t));
        if group.len() >= 2 && better {
            best = Some((group.len(), tr, group));
        }
    }
    let (_, _, group) = best?;
    let mut orders: Vec<u32> = group.iter().map(|m| m.0).collect();
    orders.sort_unstable();
    if orders.contains(&2) && orders.contains(&3) {
        return None;
    }
    // PSK-g first: the orders' greatest common divisor with a line of its own (a weak PSK-8
    // with X^8/X^16 only, a BPSK with X²/X⁴/X⁸ — not QAM). g = 2 or an odd g needs three
    // orders: an FSK's tone (h = 1: the tones are lines of every power) gave X²/X⁴, X²/X⁶ and
    // X³/X⁶. g = 4 is QPSK or QAM: the QAM check decides.
    let g = orders.iter().copied().fold(0, gcd);
    let qam4: Vec<u32> = orders.iter().copied().filter(|n| n % 4 == 0).collect();
    let few = (g == 2 || g % 2 == 1) && orders.len() < 3;
    let (n_ary, fitting, qam) = if g >= 2 && orders.contains(&g) && !few {
        (g, orders.clone(), g == 4)
    } else if qam4.len() >= 2 && qam4.iter().any(|n| *n == 4 || *n == 12) && !orders.contains(&3) {
        // The QAM pattern needs X⁴ or X^12 (PSK-8 has lines at 8 and 16 only) and no X³ line
        // (QAM has none; an 8-FSK's inner tone had X³/X⁴/X⁶/X⁸). An X⁶ line may agree: an HF
        // QAM-32 burst had one.
        (4, qam4, true)
    } else {
        return None;
    };
    // Every agreeing line measures the carrier (a stray order too); the reference is the
    // most precise line of the suggested symmetry.
    let (mut sw, mut sf) = (0.0, 0.0);
    for m in &group {
        let w = tol(m.0, m.2).powi(-2);
        sw += w;
        sf += w * m.1.carrier;
    }
    let reference = group
        .iter()
        .filter(|m| fitting.contains(&m.0))
        .min_by(|a, b| tol(a.0, a.2).total_cmp(&tol(b.0, b.2)))?
        .0;
    Some(Agreement {
        orders,
        fitting,
        carrier: sf / sw,
        n_ary,
        qam,
        reference,
    })
}

/// The Br an [`AutoHarmonics`] reports (H-4).
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct ResultBr {
    /// Br (Bd).
    pub br: f64,
    /// Where it comes from.
    pub source: BrSource,
}

/// Source of a [`ResultBr`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum BrSource {
    /// The given Br, confirmed by the signal's clock feature.
    Given,
    /// Twice the spacing / N of the MSK line pair.
    LinePair,
    /// The sidelines `N·Fc ± Br` of the result's line, at a clock line of the envelope `|z|²`
    /// with a clock feature.
    Sidelines,
    /// The sidelines are spaced `k·Br` (k ≥ 2) of the envelope's clock line (Br from it).
    SidelineHarmonic {
        /// Harmonic.
        k: u32,
        /// Spacing of the sidelines (Hz).
        spacing: f64,
    },
    /// The clock feature of the order (no sidelines at it).
    ClockFeature,
}

impl std::fmt::Display for ResultBr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let br = self.br;
        match self.source {
            BrSource::Given => write!(f, "Br = {br:.6} Bd (given, confirmed by the clock feature)"),
            BrSource::LinePair => write!(f, "Br = {br:.6} Bd (spacing of the line pair)"),
            BrSource::Sidelines => write!(
                f,
                "Sidelines: Br = {br:.6} Bd (a clock line of the envelope confirms it)"
            ),
            BrSource::SidelineHarmonic { k, spacing } => write!(
                f,
                "Br = {br:.6} Bd (envelope clock line; the sidelines are {spacing:.3} Hz = {k}·Br \
                 away)"
            ),
            BrSource::ClockFeature => write!(f, "Br = {br:.6} Bd (clock feature)"),
        }
    }
}

/// `result` when it is the suggestion's order.
fn chosen_ref(result: &Option<HarmonicsResult>, order: Option<u32>) -> Option<&HarmonicsResult> {
    result.as_ref().filter(|r| Some(r.n) == order)
}

/// Relative tolerance of a sideline spacing against `k·Br` of an envelope clock line
/// ([`report_br`]).
const REPORT_BR_TOL: f64 = 2e-3;
/// Highest harmonic of an envelope clock line a sideline spacing is matched to.
const REPORT_BR_MAX_K: u32 = 8;

/// The Br of the result `r` (H-4): the given Br the signal confirms; the sidelines' spacing
/// when an envelope clock line with a clock feature confirms it (or a harmonic `k·Br` of one:
/// BPSK 100 Bd with a strong pair at ±300 Hz, Br from the envelope); else the order's
/// measured clock-feature Br if it is an envelope clock line. Sidelines nothing confirms are
/// returned apart (the second value): a comb of periodic data has symmetric pairs at any
/// multiple of its frame rate (8-PSK 2400 Bd: "Br = 1170").
fn report_br(plain: &Plain, r: &HarmonicsResult) -> (Option<ResultBr>, Option<f64>) {
    if r.br_known
        && let Some(b) = r.br_used
    {
        return (
            Some(ResultBr {
                br: b,
                source: BrSource::Given,
            }),
            None,
        );
    }
    let near = |x: f64, y: f64| (x - y).abs() <= REPORT_BR_TOL * x.abs().max(y.abs());
    // Only clock features of the envelope confirm a Br (a given Br has a clock entry of its
    // own, which is no evidence).
    let clocks: Vec<f64> = plain
        .clock
        .iter()
        .filter(|c| c.1.is_some() && plain.env_clock.iter().any(|&e| near(e, c.0)))
        .map(|c| c.0)
        .collect();
    if let Some(d) = r.br {
        for k in 1..=REPORT_BR_MAX_K {
            if let Some(&b) = clocks.iter().find(|&&b| near(d, f64::from(k) * b)) {
                let out = if k == 1 {
                    ResultBr {
                        br: d,
                        source: BrSource::Sidelines,
                    }
                } else {
                    ResultBr {
                        br: b,
                        source: BrSource::SidelineHarmonic { k, spacing: d },
                    }
                };
                return (Some(out), None);
            }
        }
    }
    let clock = r
        .br_used
        .filter(|&b| r.centre_clock && clocks.iter().any(|&c| near(b, c)))
        .map(|b| ResultBr {
            br: b,
            source: BrSource::ClockFeature,
        });
    (clock, r.br)
}

// ---------------------------------------------------------------------------------------
// H-4: robust selection of the suggested line.

/// The selected time range of `sig` as its own record with the non-finite samples set to 0,
/// the selection without V markers and the range's start; `None` when every sample of the
/// range is finite (only the range is scanned and copied).
fn finite_fragment(sig: &Signal, sel: &Selection) -> Option<(Signal, Selection, usize)> {
    let (a, b) = selection_range(sig, sel);
    let samples = match &sig.samples {
        Samples::Real(x) if x[a..b].iter().any(|v| !v.is_finite()) => Samples::Real(
            x[a..b]
                .iter()
                .map(|v| if v.is_finite() { *v } else { 0.0 })
                .collect(),
        ),
        Samples::Complex(x)
            if x[a..b]
                .iter()
                .any(|v| !(v.re.is_finite() && v.im.is_finite())) =>
        {
            Samples::Complex(
                x[a..b]
                    .iter()
                    .map(|v| {
                        if v.re.is_finite() && v.im.is_finite() {
                            *v
                        } else {
                            sa_core::Complex32::new(0.0, 0.0)
                        }
                    })
                    .collect(),
            )
        }
        _ => return None,
    };
    let mut out = Signal::new(samples, sig.info.sample_rate, sig.info.source.clone());
    out.info.source_path = sig.info.source_path.clone();
    out.info.source_format = sig.info.source_format.clone();
    let sel = Selection {
        time: None,
        freq: sel.freq,
    };
    Some((out, sel, a))
}

/// A Br candidate of [`evidence_brs`] fits the carrier `fc` when the clock feature at it is
/// centred within this fraction of Br of `fc`. Measured (slow_qam_hint): QAM-16 / QAM-64
/// through multipath up to 0.245; the wrong carrier Fc − Br/2 of a rect QPSK through a
/// one-symbol echo (22050 Hz, 2400 Bd, h4qt) 0.49.
pub const EVIDENCE_CLOCK_CENTRE_TOL: f64 = 0.35;
/// Without any clock feature (aliased rect pulses), the carrier must lie within this
/// fraction of Br of the spectral centroid. Measured: QAM ≤ 0.03; QPSK with a wrong carrier
/// or Br that looked QAM-like 0.21–0.44.
pub const EVIDENCE_CENTROID_TOL: f64 = 0.15;

/// Most Br candidates [`evidence_brs`] returns.
const EVIDENCE_MAX_BRS: usize = 4;
/// Relative distance below which two Br candidates of [`evidence_brs`] are the same.
const EVIDENCE_BR_TOL: f64 = 1e-3;

/// Br candidates for [`qam_evidence`], at most [`EVIDENCE_MAX_BRS`]: the given Br, the clock
/// lines of the envelope `|z|²` (most prominent first) and the rules' Br. The equalizer of
/// the right Br gives the most compact constellation (lowest `E|y|⁴`); a wrong one leaves a
/// noise-like cloud that looks like QAM: the rules' Br of rect QAM without a given Br is
/// often none (aliased clock feature), and was Br/2 for a rect QPSK through multipath at
/// 8 dB; the envelope's strongest line was the folded `sr − 2·Br` for a rect QPSK at 8000 Hz,
/// 2400 Bd.
///
/// Only candidates that fit the carrier `fc` are returned ([`br_fits`]): the clock feature
/// at that Br centred within [`EVIDENCE_CLOCK_CENTRE_TOL`]·Br of `fc`; without a clock
/// feature at that Br (the given Br, or no clock feature anywhere), the spectral centroid
/// within [`EVIDENCE_CENTROID_TOL`]·Br. A carrier the band does not centre
/// on (a sideline taken as the carrier) is no basis for a QAM check: the equalizer then
/// sees half the band and a QPSK looked QAM-like (rect QPSK through a one-symbol echo, 22050
/// Hz, 2400 Bd: "4 @ Fc − Br/2" with k4 1.27, llr +0.03 at Br 3300).
fn evidence_brs(plain: &Plain, known: Option<f64>, rules_br: Option<f64>, fc: f64) -> Vec<f64> {
    let mut out: Vec<f64> = Vec::new();
    let all = known
        .into_iter()
        .chain(plain.clock.iter().map(|x| x.0))
        .chain(rules_br);
    for b in all.filter(|b| b.is_finite() && *b >= MIN_BR && br_fits(plain, *b, fc, known)) {
        if out.len() < EVIDENCE_MAX_BRS && out.iter().all(|c| (c - b).abs() > EVIDENCE_BR_TOL * b) {
            out.push(b);
        }
    }
    out
}

/// The band fits the carrier `fc` at Br `b` ([`evidence_brs`]): the clock feature at `b`, if
/// there is one, centred within [`EVIDENCE_CLOCK_CENTRE_TOL`]·b of `fc`; else the spectral
/// centroid within [`EVIDENCE_CENTROID_TOL`]·b — for the given Br `known` always, for another
/// candidate only when no Br has a clock feature. An envelope line without a clock feature
/// of its own while another Br has one is no symbol rate (rect QPSK through an HF channel,
/// 11025 Hz, 1200 Bd: "4 @ Fc − Br/4" equalized at a line 975 Hz looked QAM-like, k4 1.34,
/// llr +0.01).
fn br_fits(plain: &Plain, b: f64, fc: f64, known: Option<f64>) -> bool {
    let given = known.is_some_and(|k| (k - b).abs() <= EVIDENCE_BR_TOL * b);
    match plain.clock_centre(b) {
        Some(c) => (fc - c).abs() <= EVIDENCE_CLOCK_CENTRE_TOL * b,
        None if given || plain.clock.iter().all(|x| x.1.is_none()) => plain
            .centre
            .is_some_and(|c| (fc - c).abs() <= EVIDENCE_CENTROID_TOL * b),
        None => false,
    }
}

/// The band centres on the carrier `fc` of [`coincident_lines`] (H-4 rule 6), at the Br `b`
/// of the agreement's own reference result (the rules' Br): the clock feature at `b`
/// within [`EVIDENCE_CLOCK_CENTRE_TOL`]·b of `fc`, else the spectral centroid within
/// [`EVIDENCE_CENTROID_TOL`]·b; or else a measured clock feature of the selection (at the
/// given Br or an envelope clock line) centred within [`EVIDENCE_CLOCK_CENTRE_TOL`]·Br of
/// `fc` (a short QAM-32 whose X⁴/X^16 results had no Br of their own). Without either
/// there is no scale to judge the centring by: no agreement. Unlike [`evidence_brs`] an
/// envelope line without a clock feature is never a Br for the centroid test: an 8-FSK at
/// 75 Bd, 400 Hz shift, 8 dB had its X³/X⁶ lines agree on a tone 726 Hz off the centroid and
/// passed there at an envelope "Br" of 8647 Hz (above the sample rate; centroid tolerance
/// 1297 Hz). Sidelines agreeing 435 Hz under Fc (QAM-16 through a one-symbol echo,
/// 11025 Hz, 1800 Bd, 8 dB, 0.4 s) are off the centre too.
fn agreement_centred(plain: &Plain, b: Option<f64>, fc: f64, sr: f64) -> bool {
    let by_br = b
        .filter(|b| b.is_finite() && *b >= MIN_BR && *b < sr)
        .is_some_and(|b| match plain.clock_centre(b) {
            Some(c) => (fc - c).abs() <= EVIDENCE_CLOCK_CENTRE_TOL * b,
            None => plain
                .centre
                .is_some_and(|c| (fc - c).abs() <= EVIDENCE_CENTROID_TOL * b),
        });
    let by_clock = plain.clock.iter().any(|&(b, c)| {
        b.is_finite()
            && b >= MIN_BR
            && b < sr
            && c.is_some_and(|c| (fc - c).abs() <= EVIDENCE_CLOCK_CENTRE_TOL * b)
    });
    // No Br at all (a short record: no sidelines, too short for a clock feature): the
    // centroid within AGREE_CENTRE_BAND_TOL of the power band's width.
    let by_band = b.is_none()
        && plain.power_band.is_some_and(|(lo, hi)| {
            plain
                .centre
                .is_some_and(|c| (fc - c).abs() <= AGREE_CENTRE_BAND_TOL * (hi - lo))
        });
    by_br || by_clock || by_band
}

/// [`agreement_centred`] without any Br: the carrier within this share of the power band's
/// width (the middle 80 % of the power, ≈ 0.8·Br for RRC 0.35) of the spectral centroid, i.e.
/// ≈ 0.016·Br. An M-FSK's inner tones lie ±shift/2 from its centre, ≈ 1/(1.6·M) of its power
/// band (8-FSK: 0.08; 16-FSK: 0.04): 0.1 accepted them (8-FSK at 31.25 Bd, 31.25 Hz shift, an
/// inner tone 15.6 Hz off the centre of a ≈ 250 Hz band).
const AGREE_CENTRE_BAND_TOL: f64 = 0.02;

/// Carriers of two orders within this (Hz) are the same carrier.
const SAME_CARRIER_HZ: f64 = 1.0;

/// Share of [`auto_with`]'s progress spent on the plain spectrum.
const PLAIN_PROGRESS: f32 = 0.05;
/// End of the orders' share of [`auto_with`]'s progress; the rest is the QAM evidence
/// (equalizer passes, [`qam_evidence`]) when the line suggests QAM.
const ORDERS_PROGRESS_END: f32 = 0.85;

/// A discrete line of the plain (X¹) spectrum of the selection (H-4 rule 2): a CW tone, a
/// pilot, a DC offset, a line of periodic data. Its N-th power is a line of every X^N that a
/// suppressed carrier does not explain.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct PlainTone {
    /// Frequency (Hz).
    pub freq: f64,
    /// Share of the selection's power in the line (0…1).
    pub share: f64,
    /// SNR of the line over the local continuous spectrum (Measurement of Freq), dB.
    pub snr_db: f64,
    /// Strong enough to be subtracted before powering ([`TONE_REMOVE_SHARE`]).
    pub removed: bool,
}

/// A line of the plain spectrum is a tone with at least this SNR over the local continuous
/// spectrum (Measurement of Freq, dB). The bins of a PSK / QAM spectrum are exponentially
/// distributed around it: 20 dB (×100) is never reached by chance.
pub const TONE_SNR_DB: f64 = 20.0;
/// … and at least this share of the selection's power (−30 dB).
pub const TONE_SHARE: f64 = 1e-3;
/// A line with at least [`TONE_STRONG_SHARE`] of the power (a coherent share over the whole
/// record that no modulation gives by chance) is a tone from this SNR on (dB).
const TONE_STRONG_SNR_DB: f64 = 15.0;
/// See [`TONE_STRONG_SNR_DB`].
const TONE_STRONG_SHARE: f64 = 0.1;
/// Tones with at least this share (−20 dB) are subtracted from the signal before powering:
/// their N-th powers and their products with the modulation bury the X^N lines of the
/// signal (PSK-8 + a tone at 0.6 of its amplitude: the X⁸ carrier line was 9 dB down and
/// not clear).
pub const TONE_REMOVE_SHARE: f64 = 0.01;
/// Most tones subtracted of the 2·`MAX_TONES` most prominent peaks.
const MAX_TONES: usize = 4;
/// Most tones subtracted in all, counting the lines outside the occupied band among the
/// 2·`MAX_OUT_TONES` most prominent peaks (a 50 Hz hum comb below the band has up to 9 lines
/// of a few % each: with 4 removed the rest mixed into z⁸ and hid an 8-PSK's carrier). The
/// extra peaks count only outside the band, so the tones in the band, the comb and the FSK
/// tests see the same lines as with `MAX_TONES` alone (a faded FSK's spread tones gave more
/// than [`COMB_TONES`] peaks among 20 and lost its FSK verdict).
const MAX_OUT_TONES: usize = 10;
/// With at least this many tones (of the 2·[`MAX_TONES`] most prominent peaks) inside the
/// occupied band the plain spectrum has a line comb (periodic data) and no in-band tone is
/// subtracted. Pilots and CW tones
/// come one or two at a time (FSK with an integer index: two).
const COMB_TONES: usize = 5;
/// The selection is only a tone when removing the tones leaves this much less power (dB).
pub const TONE_ONLY_DB: f64 = 40.0;
/// The subtracted tone's amplitude and phase are estimated over blocks of this length (s), so
/// that a slowly fading or drifting tone is removed as well.
const TONE_BLOCK_S: f64 = 0.5;
/// The occupied band is where the smoothed plain spectrum is within this many dB of its top.
const OCCUPIED_DB: f64 = 10.0;

/// The plain spectrum of the selection: tones, the occupied band and the envelope.
struct Plain {
    tones: Vec<PlainTone>,
    /// Spectral centroid (Hz).
    centre: Option<f64>,
    /// Occupied bandwidth (Hz, [`OCCUPIED_DB`]).
    width: Option<f64>,
    /// In-band power spectrum without the removed tones, not smoothed (absolute Hz, linear
    /// power), for [`Plain::msk_contrast`].
    psd: Vec<(f64, f64)>,
    /// The band holding the middle 80 % of the power of `psd` above its noise floor
    /// (absolute Hz, [`POWER_BAND_CUT`] either side cut off).
    power_band: Option<(f64, f64)>,
    /// Segment bin of the spectrum the tones were found in (Hz).
    bin: f64,
    /// Spectrum of the envelope `|z|²` and the prominence (dB) of a line of it.
    env: Option<(PowerSpectrum, f64)>,
    /// Width (Hz) of the band `z` was taken from: `|z|²` has no line beyond it.
    width_z: f64,
    /// Only a tone: the removed tones leave [`TONE_ONLY_DB`] less power (a noiseless tone's
    /// residue gave PSK suggestions from the leftovers of the subtraction).
    tone_only: bool,
    /// [`clock_centre`] of the selection (absolute Hz) at the given Br and at the Br of the
    /// envelope's clock line, computed up front (`z` is not kept).
    clock: Vec<(f64, Option<f64>)>,
    /// The Br candidates found as lines of the envelope `|z|²` (not the given Br): the
    /// clock entries that confirm a Br measured from sidelines.
    env_clock: Vec<f64>,
    /// The tones in the occupied band are a line comb ([`COMB_TONES`], periodic data); none
    /// of them is subtracted.
    comb: bool,
    /// Two strong comparable tones ([`fsk_tones`]): an FSK with an integer modulation index
    /// (h = 1: the tones are lines), whose X^N lines at the midpoint are no PSK carrier.
    fsk: Option<(f64, f64)>,
}

impl Plain {
    /// Width (Hz) of the hump of the spectrum around `carrier`: the in-band spectrum is
    /// smoothed over Br/10, its peak within ±Br/2 of `carrier` found, and the hump followed
    /// either way down to 10 % of the peak's excess over the floor (the 10th percentile).
    /// `None` without a spectrum or a peak above the floor.
    fn hump_width(&self, carrier: f64, br: f64) -> Option<f64> {
        let n = self.psd.len();
        if n < 8 {
            return None;
        }
        let df = (self.psd[n - 1].0 - self.psd[0].0) / (n - 1) as f64;
        let k = ((0.05 * br / df.max(1e-9)).round() as usize).max(1);
        let mut cum = Vec::with_capacity(n + 1);
        cum.push(0.0);
        for &(_, p) in &self.psd {
            cum.push(cum[cum.len() - 1] + p);
        }
        let sm: Vec<f64> = (0..n)
            .map(|i| {
                let (a, b) = (i.saturating_sub(k), (i + k + 1).min(n));
                (cum[b] - cum[a]) / (b - a) as f64
            })
            .collect();
        let mut sorted = sm.clone();
        let q = ((n as f64 * NOISE_FLOOR_QUANTILE) as usize).min(n - 1);
        let floor = *sorted.select_nth_unstable_by(q, f64::total_cmp).1;
        let (ip, peak) = (0..n)
            .filter(|&i| (self.psd[i].0 - carrier).abs() <= 0.5 * br)
            .map(|i| (i, sm[i]))
            .max_by(|a, b| a.1.total_cmp(&b.1))?;
        if peak <= floor {
            return None;
        }
        let thr = floor + 0.1 * (peak - floor);
        let lo = (0..ip).rev().find(|&i| sm[i] < thr).map_or(0, |i| i + 1);
        let hi = (ip + 1..n).find(|&i| sm[i] < thr).map_or(n - 1, |i| i - 1);
        Some(self.psd[hi].0 - self.psd[lo].0)
    }

    /// Contrast (dB) of an MSK hump centred on `carrier` with bit rate `br`: mean power within
    /// ±[`MSK_HUMP_BR`]·Br over the mean power [`MSK_HUMP_BR`]–[`MSK_RING_BR`]·Br away, in the
    /// selection. `None` when either has fewer than 3 bins (the selection is the hump).
    fn msk_contrast(&self, carrier: f64, br: f64) -> Option<f64> {
        let (mut hump, mut ring) = ((0.0, 0usize), (0.0, 0usize));
        for &(f, p) in &self.psd {
            let d = (f - carrier).abs();
            if d <= MSK_HUMP_BR * br {
                hump = (hump.0 + p, hump.1 + 1);
            } else if d <= MSK_RING_BR * br {
                ring = (ring.0 + p, ring.1 + 1);
            }
        }
        (hump.1 >= 3 && ring.1 >= 3 && ring.0 > 0.0).then(|| {
            10.0 * ((hump.0 / hump.1 as f64) / (ring.0 / ring.1 as f64))
                .max(1e-30)
                .log10()
        })
    }

    /// Band centre of the clock feature at `br` (absolute Hz): one of the precomputed ones
    /// within [`CLOCK_CENTRE_BR_TOL`] of `br`.
    fn clock_centre(&self, br: f64) -> Option<f64> {
        self.clock
            .iter()
            .find(|(b, _)| (b - br).abs() <= CLOCK_CENTRE_BR_TOL)
            .and_then(|&(_, c)| c)
    }

    /// The envelope `|z|²` has a line at `|f|` (a clock line; `false` outside its range).
    fn envelope_line(&self, f: f64) -> bool {
        let Some((s, thr)) = &self.env else {
            return false;
        };
        let f = f.abs();
        if f < DC_LINE_HZ || f > 0.9 * s.sample_rate / 2.0 {
            return false;
        }
        let pad = (s.fft_len / s.seg_len.max(1)).max(1);
        s.prominence_near(f, 2 * pad) >= *thr
    }

    /// The record is aliased at its sample rate `sr` (rect pulses at a few samples per
    /// symbol: the symbol transitions fall on the sample grid, a timing pattern at
    /// `|sr − k·Br|`): the envelope has a line at such a frequency that is no multiple of
    /// `br` itself. Only then is a line folded at the sample rate a clock line (rule 1); RRC
    /// pulses have no such lines, and at 8000 Hz, 1200 Bd every 150 Hz of carrier puts the
    /// X⁸ line at a folded multiple (PSK-8 at 1600 Hz: X⁸ 12800 Hz = 8000 + 4·Br). The line
    /// needs [`ALIASED_DB`] of prominence.
    fn aliased(&self, br: f64, sr: f64) -> bool {
        self.folded_line_db(br, sr) >= ALIASED_DB
    }

    /// Highest prominence (dB) of the envelope at the folded positions `|sr − k·br|`
    /// (k ≤ [`MAX_FOLDED_K`]) that are no multiples of `br`, inside the envelope's range.
    fn folded_line_db(&self, br: f64, sr: f64) -> f64 {
        let Some((s, _)) = &self.env else {
            return f64::NEG_INFINITY;
        };
        let tol = 2.0 * s.sample_rate / s.seg_len.max(1) as f64;
        let pad = (s.fft_len / s.seg_len.max(1)).max(1);
        (0..=MAX_FOLDED_K as u32)
            .map(|k| (sr - f64::from(k) * br).abs())
            .filter(|&f| {
                f >= DC_LINE_HZ
                    && f <= 0.9 * s.sample_rate / 2.0
                    && clock_multiple(f, br, &[], tol).is_none()
            })
            .map(|f| s.prominence_near(f, 2 * pad))
            .fold(f64::NEG_INFINITY, f64::max)
    }

    /// Bound (Hz) of the spectrum of the envelope `|z|²`: the width of the band of `z`, and
    /// below 2·Br with a band-limited pulse ([`Self::band_limited`]: `(1 + α)·Br`, α < 1).
    /// The clock lines of z^N for an even N are those of `|z|^N = (|z|²)^{N/2}` (the terms of
    /// z^N without the carrier), so none lies beyond `N/2` times this.
    fn clock_reach(&self, br: f64) -> f64 {
        if self.band_limited(br) {
            self.width_z.min(2.0 * br)
        } else {
            self.width_z
        }
    }

    /// The pulse is band-limited (RRC): the envelope has its clock line at `br` but no
    /// harmonic of [`ENV_HARMONIC_DB`] at `2·br`, where one would be seen (inside the
    /// envelope's range and the band of `z`; rect pulses have lines at every multiple):
    /// `|z|²` occupies `(1 + α)·Br` < 2·Br.
    fn band_limited(&self, br: f64) -> bool {
        let Some((s, _)) = &self.env else {
            return false;
        };
        let f2 = 2.0 * br;
        let pad = (s.fft_len / s.seg_len.max(1)).max(1);
        f2 <= 0.9 * s.sample_rate / 2.0
            && f2 <= 0.9 * self.width_z
            && self.envelope_line(br)
            && s.prominence_near(f2, 2 * pad) < ENV_HARMONIC_DB
    }
}

/// Prominence (dB) of a folded line of the envelope that marks a record as aliased
/// ([`Plain::aliased`]). In the Fc sweeps (≈ 380 records, Br given) the noise peaks of RRC
/// records at the folded positions reached 12.5 dB, the lines of rect records at 4.6–6.7
/// samples per symbol were ≥ 13 dB in 186 of 196 (rect at 6.7 samples per symbol can stay
/// below: its folded lines in X^N are weak too).
const ALIASED_DB: f64 = 13.0;

/// Prominence (dB) of a clock harmonic `2·Br` of the envelope that marks a pulse as not
/// band-limited ([`Plain::band_limited`]). Where 2·Br is observable the Fc sweeps gave
/// ≥ 15 dB for rect pulses and ≤ 7 dB (the noise peaks of the envelope spectrum) for RRC.
const ENV_HARMONIC_DB: f64 = 10.0;

/// A precomputed clock centre serves a Br within this (Hz): [`clock_centre`] tolerates an
/// error of Br of ≈ 0.2 Hz.
const CLOCK_CENTRE_BR_TOL: f64 = 0.2;
/// Lines of the envelope `|z|²` whose frequencies get a precomputed clock centre.
const ENV_BR_CANDIDATES: usize = 4;

/// Step 0 of [`auto_with`] (H-4): the tones, the occupied band, the envelope of the plain
/// spectrum and the clock centres at `known` and at the envelope's Br. `z` is prepared as
/// for X² so that the envelope `|z|²` (twice the band) does not wrap around.
fn plain_spectrum(
    sig: &Signal,
    sel: &Selection,
    known: Option<f64>,
    progress: Progress<'_>,
) -> Result<Plain, OpError> {
    let prep = prepare(sig, sel, 2, &stage(progress, 0.0, 0.5))?;
    let half = (prep.band.1 - prep.band.0) / 2.0;
    let (sr, f0) = (prep.sr_w, prep.f0);
    let len = prep.z.len();
    let x: Samples = prep.z.into();
    let wp = WelchParams {
        fft_size: len.next_power_of_two().clamp(256, 1 << 16),
        zero_pad: 2,
        window: WindowKind::BlackmanHarris,
        overlap: 0.5,
        averaging: Averaging::Mean,
    };
    let welch = |x: &Samples| {
        spectrum::welch(x, (0, x.len()), sr, &wp, &sa_dsp::no_progress).map_err(|e| match e {
            spectrum::SpectrumError::Cancelled => OpError::Cancelled,
            spectrum::SpectrumError::Invalid(m) => OpError::Invalid(m),
        })
    };
    let spec = welch(&x)?;
    let bin = sr / spec.seg_len.max(1) as f64;
    let thr = noise_peak_db(spec.segments, 2.0 * half / spec.df, NOISE_PEAK_P);
    let peaks = spec.peaks_by(
        2 * MAX_OUT_TONES,
        Some((-half, half)),
        None,
        PeakRanking::Prominence,
        thr,
    );
    let mut tones: Vec<PlainTone> = Vec::new();
    // The tones of the peaks past the 2·MAX_TONES most prominent: candidates for removal
    // outside the occupied band only.
    let mut extra: Vec<PlainTone> = Vec::new();
    for (i, p) in peaks.iter().enumerate() {
        if progress(0.5 + 0.4 * i as f32 / peaks.len() as f32).is_break() {
            return Err(OpError::Cancelled);
        }
        let Some(m) = measure::line(
            &x,
            (0, len),
            sr,
            (p.freq - 3.0 * bin, p.freq + 3.0 * bin),
            &sa_dsp::no_progress,
        )?
        else {
            continue;
        };
        if !m.status.is_ok() || m.snr_db < TONE_STRONG_SNR_DB {
            continue;
        }
        let share = line_share(&x, sr, m.freq);
        // A line holding a large share of the power is a tone at a lower SNR too (a faded
        // tone spreads over ±1 Hz: an FSK h = 4 at 50 Bd lost its weaker tone at 17.7 dB).
        if m.snr_db < TONE_SNR_DB && share < TONE_STRONG_SHARE {
            continue;
        }
        let freq = f0 + m.freq;
        if share < TONE_SHARE
            || tones
                .iter()
                .chain(&extra)
                .any(|t| (t.freq - freq).abs() < 2.0 * bin)
        {
            continue;
        }
        let list = if i < 2 * MAX_TONES {
            &mut tones
        } else {
            &mut extra
        };
        list.push(PlainTone {
            freq,
            share,
            snr_db: m.snr_db,
            removed: false,
        });
    }
    tones.sort_by(|a, b| b.share.total_cmp(&a.share));
    // Many lines inside the occupied band: a line comb (the probe frames of a serial-tone
    // modem's periodic data), part of the modulation; subtracting its strongest members bent
    // the X^N lines of the signal (8-PSK 2400 Bd: the X⁸ carrier line lost its lead over the
    // comb). Lines outside the band (a hum or spur comb below it) are removed as before. An
    // FSK pair gated into bursts has its tones' gating sidelines around each tone: many lines,
    // but no comb.
    let fsk = fsk_tones(&tones, bin, 2.0 * half).filter(|&(f1, f2)| {
        let near = |t: &PlainTone, f: f64| (t.freq - f).abs() <= FSK_CLUSTER * (f2 - f1);
        // The power of each tone with its gating sidelines: an FSK with h = 1 holds much of
        // its power in its tones (≈ 0.25 each, 0.14 on HF), CWs added to a PSK less.
        let share = |f: f64| {
            tones
                .iter()
                .filter(|t| near(t, f))
                .map(|t| t.share)
                .sum::<f64>()
        };
        // The tones of an FSK switch: when one is on the other is off. CWs on a PSK stay;
        // the share decides only when the record is too short to tell.
        let noise = noise_floor(&x, sr, half);
        let z = x.as_complex().unwrap_or(&[]);
        let fsk_switch = match tone_switching(z, sr, f1 - f0, f2 - f0, noise) {
            Some(r) => r <= FSK_SWITCH_CORR,
            None => share(f1).min(share(f2)) >= FSK_TONE_SHARE,
        };
        fsk_switch && (tones.len() < COMB_TONES || tones.iter().all(|t| near(t, f1) || near(t, f2)))
    });
    let band0 = occupied_spectrum(&x, sr, half).and_then(|s| {
        let c = centroid_of(&s)?;
        let w = occupied_width(&s)?;
        Some((f0 + c - w / 2.0, f0 + c + w / 2.0))
    });
    let in_band = |f: f64| band0.is_some_and(|(a, b)| (a..=b).contains(&f));
    let comb = fsk.is_none() && tones.iter().filter(|t| in_band(t.freq)).count() >= COMB_TONES;
    for t in tones.iter_mut().take(MAX_TONES) {
        t.removed = !(comb && in_band(t.freq)) && t.share >= TONE_REMOVE_SHARE;
    }
    // More lines outside the occupied band (a hum comb below it), up to MAX_OUT_TONES in all;
    // not with an FSK (its gating sidelines) or without a band.
    if fsk.is_none() && band0.is_some() {
        extra.sort_by(|a, b| b.share.total_cmp(&a.share));
        let mut n = tones.iter().filter(|t| t.removed).count();
        for t in tones.iter_mut().skip(MAX_TONES) {
            if n < MAX_OUT_TONES && !in_band(t.freq) && t.share >= TONE_REMOVE_SHARE {
                t.removed = true;
                n += 1;
            }
        }
        for mut t in extra {
            if n < MAX_OUT_TONES && !in_band(t.freq) && t.share >= TONE_REMOVE_SHARE {
                t.removed = true;
                n += 1;
                tones.push(t);
            }
        }
    }
    // The occupied band and the envelope of the signal without the tones (a strong tone would
    // be the top of the spectrum).
    let mut z: Vec<sa_core::Complex32> = x.as_complex().unwrap_or(&[]).to_vec();
    drop(x);
    let removed: Vec<f64> = tones
        .iter()
        .filter(|t| t.removed)
        .map(|t| t.freq - f0)
        .collect();
    let power = |z: &[sa_core::Complex32]| {
        z.iter().map(|v| f64::from(v.norm_sqr())).sum::<f64>() / z.len().max(1) as f64
    };
    let p_all = power(&z);
    remove_tones(&mut z, sr, &removed);
    let tone_only = !removed.is_empty() && power(&z) < p_all * 10f64.powf(-TONE_ONLY_DB / 10.0);
    let zs: Samples = z.into();
    let z = zs.as_complex().unwrap_or(&[]);
    // The occupied band from the spectrum without its narrow lines (a hum comb 84 + k·100 Hz
    // pulled the centroid of a flat 300–3100 Hz band to 1035 Hz).
    let smooth = occupied_spectrum(&zs, sr, half);
    let psd: Vec<(f64, f64)> = inband_psd(&zs, sr, half)
        .0
        .into_iter()
        .map(|(f, p)| (f0 + f, p))
        .collect();
    // Over the noise floor only: white noise over a wide selection would spread the band.
    let power_band = {
        let mut lv: Vec<f64> = psd.iter().map(|p| p.1).collect();
        let q = ((lv.len() as f64 * NOISE_FLOOR_QUANTILE) as usize).min(lv.len().saturating_sub(1));
        let floor = lv
            .get(q)
            .is_some()
            .then(|| *lv.select_nth_unstable_by(q, f64::total_cmp).1);
        let excess = |p: f64| (p - floor.unwrap_or(0.0)).max(0.0);
        let total: f64 = psd.iter().map(|p| excess(p.1)).sum();
        let edge = |q: f64| {
            let mut acc = 0.0;
            psd.iter().find(|p| {
                acc += excess(p.1);
                acc >= q * total
            })
        };
        (total > 0.0)
            .then(|| Some((edge(POWER_BAND_CUT)?.0, edge(1.0 - POWER_BAND_CUT)?.0)))
            .flatten()
    };
    let width = smooth.as_deref().and_then(occupied_width);
    let centre = smooth.as_deref().and_then(centroid_of).map(|c| f0 + c);
    let p = (z.iter().map(|v| f64::from(v.norm_sqr())).sum::<f64>() / z.len().max(1) as f64) as f32;
    let e: Samples = z
        .iter()
        .map(|v| v.norm_sqr() - p)
        .collect::<Vec<f32>>()
        .into();
    // A clock line of the envelope vetoes rule 1's waiver from a present-level prominence
    // on (a noise peak of the averaged envelope spectrum at a given bin stays far below).
    let env = welch(&e).ok().map(|s| {
        let thr = noise_peak_db(s.segments, s.db.len() as f64, NOISE_PEAK_P) + CLEAR_MARGIN_DB;
        (s, thr.min(CONFIRM_PRESENT_DB))
    });
    // Candidate Br: the strongest lines of the envelope (the clock line at Br and its
    // harmonics; which one is strongest depends on the pulse), refined.
    let env_br: Vec<f64> = env
        .as_ref()
        .map(|(s, thr)| {
            let hi = 0.9 * sr / 2.0;
            let d = 3.0 * sr / s.seg_len.max(1) as f64;
            s.peaks_by(
                ENV_BR_CANDIDATES,
                Some((MIN_BR, hi)),
                None,
                PeakRanking::Prominence,
                *thr,
            )
            .into_iter()
            .filter_map(|p| {
                measure::line(
                    &e,
                    (0, e.len()),
                    sr,
                    (p.freq - d, p.freq + d),
                    &sa_dsp::no_progress,
                )
                .ok()
                .flatten()
                .filter(|m| m.status.is_ok())
                .map(|m| m.freq.abs())
                .filter(|b| *b >= MIN_BR)
            })
            .collect()
        })
        .unwrap_or_default();
    drop(e);
    let env_clock = env_br.clone();
    let mut clock: Vec<(f64, Option<f64>)> = Vec::new();
    for b in known.into_iter().chain(env_br) {
        if progress(0.95).is_break() {
            return Err(OpError::Cancelled);
        }
        if clock
            .iter()
            .all(|(c, _)| (c - b).abs() > CLOCK_CENTRE_BR_TOL)
        {
            clock.push((b, clock_centre(z, sr, b, half).map(|c| f0 + c)));
        }
    }
    drop(zs);
    let _ = progress(1.0);
    Ok(Plain {
        env_clock,
        comb,
        fsk,
        tones,
        centre,
        width,
        psd,
        power_band,
        bin,
        env,
        width_z: 2.0 * half,
        tone_only,
        clock,
    })
}

/// The two strongest tones when they are an FSK tone pair: both hold at least
/// [`TONE_REMOVE_SHARE`] of the power, within [`FSK_PAIR_DB`] of each other, more than 4
/// segment bins (`bin`) apart and inside the band (`width`). An FSK with an integer index
/// (h = 1: shift = Br) has lines at its tones; its X² line `f₁ + f₂` (and X⁴ `2·(f₁ + f₂)`)
/// lies at the midpoint and was taken for a BPSK carrier (800 Bd, shift 800: "n-Ary 2").
fn fsk_tones(tones: &[PlainTone], bin: f64, width: f64) -> Option<(f64, f64)> {
    let (a, b) = (tones.first()?, tones.get(1)?);
    let ratio = a.share.max(b.share) / a.share.min(b.share).max(1e-30);
    let d = (a.freq - b.freq).abs();
    (a.share.min(b.share) >= TONE_REMOVE_SHARE
        && 10.0 * ratio.log10() <= FSK_PAIR_DB
        && d > 4.0 * bin
        && d <= width)
        .then(|| (a.freq.min(b.freq), a.freq.max(b.freq)))
}

/// With [`COMB_TONES`] or more tones, an FSK pair needs every other tone within this
/// fraction of its shift of one of its tones (the gating sidelines of FSK in bursts of 0.25 s
/// every 0.5 s: ±2 Hz at a 600 Hz shift), else the tones are a comb.
const FSK_CLUSTER: f64 = 0.05;
/// Least share of the power each tone of an FSK pair holds, with its gating sidelines, when
/// [`tone_switching`] cannot tell (a record shorter than [`SWITCH_MIN_WINDOWS`] windows):
/// FSK with h = 1 0.25 clean, 0.11–0.16 on a fading HF recording; CWs added to a PSK 0.12
/// and below.
const FSK_TONE_SHARE: f64 = 0.125;
/// Largest correlation of the two tones' switching ([`tone_switching`]) for an FSK pair: FSK
/// h = 1–4 at 10 to −5 dB SNR (full band), on fading HF and gated −0.64…−0.9 (in a band the
/// signal fills, where the floor is overestimated, the plain correlation, −0.4…−0.5 at −5 dB);
/// two CWs on a BPSK / QPSK −0.07…+0.83.
const FSK_SWITCH_CORR: f64 = -0.4;
/// Length of the [`tone_switching`] window in units of `1 / shift` (the symbol of an FSK
/// with h = 1): over 1 / shift what a rect PSK leaks into the windows at its CWs
/// `Fc ± Br/2` swings with each symbol (−0.5 with two CWs at 1200 / 2400 Hz on 1200 Bd);
/// over 3 symbols it averages out, while an FSK still holds the tones in turns.
const SWITCH_WINDOW_SHIFTS: f64 = 3.0;
/// [`tone_switching`] needs the record to span this many of its detrending windows (of 4 to
/// 16 switching windows).
const SWITCH_MIN_WINDOWS: usize = 8;

/// Correlation of the switching of two tones `f1`, `f2` (Hz of `z`): the power of `z` in a
/// moving window of [`SWITCH_WINDOW_SHIFTS`]` / (f2 − f1)` at each tone, minus its mean over
/// 16 windows (fading and gating are slow), correlated between the tones. An FSK puts each
/// symbol on one tone: strongly negative, whatever the fading. CWs added to a PSK are steady:
/// about 0 or positive. Noise of variance `noise` per sample ([`noise_floor`]) adds variance
/// `N² + 2·S·N` to each window power (window noise `N`, mean signal power `S`) but nothing to
/// the covariance: it is subtracted (FSK at −5 dB: −0.3 → −0.8) and the result clamped to
/// ±1; when that leaves less than [`SWITCH_MIN_SIGNAL_VAR`] of a variance (the floor
/// overestimated in a band the signal fills) the plain correlation is returned. `None` when the record is shorter than [`SWITCH_MIN_WINDOWS`] detrending
/// windows.
fn tone_switching(
    z: &[sa_core::Complex32],
    sr: f64,
    f1: f64,
    f2: f64,
    noise: Option<f64>,
) -> Option<f64> {
    let l = (SWITCH_WINDOW_SHIFTS * sr / (f2 - f1).abs())
        .round()
        .max(2.0) as usize;
    // Detrend over 16 windows, fewer on a short record (but at least 4); at least
    // [`SWITCH_MIN_WINDOWS`] detrending spans (0.5 s of FSK at 100 Bd, h = 3: 50 windows).
    if z.len() < 4 * SWITCH_MIN_WINDOWS * l {
        return None;
    }
    let m = (16 * l).min(z.len() / SWITCH_MIN_WINDOWS).max(4 * l);
    // Power in the moving window of `l` samples at a tone (cumulative sums of the mixed z).
    let power = |f: f64| -> Vec<f64> {
        let w = -std::f64::consts::TAU * f / sr;
        let mut cum = Vec::with_capacity(z.len() + 1);
        cum.push(rustfft::num_complex::Complex64::new(0.0, 0.0));
        for (k, v) in z.iter().enumerate() {
            let rot = rustfft::num_complex::Complex64::from_polar(1.0, w * k as f64);
            let s = cum[k]
                + rustfft::num_complex::Complex64::new(f64::from(v.re), f64::from(v.im)) * rot;
            cum.push(s);
        }
        (0..=z.len() - l)
            .map(|k| (cum[k + l] - cum[k]).norm_sqr())
            .collect()
    };
    // Minus the mean over `m` windows around each.
    let detrend = |p: Vec<f64>| -> Vec<f64> {
        let mut cum = Vec::with_capacity(p.len() + 1);
        cum.push(0.0);
        for &v in &p {
            cum.push(cum[cum.len() - 1] + v);
        }
        (m / 2..p.len() - m / 2)
            .map(|k| p[k] - (cum[k + m / 2] - cum[k - m / 2]) / m as f64)
            .collect()
    };
    let (pa, pb) = (power(f1), power(f2));
    let mean = |p: &[f64]| p.iter().sum::<f64>() / p.len().max(1) as f64;
    let (ma, mb) = (mean(&pa), mean(&pb));
    let (a, b) = (detrend(pa), detrend(pb));
    let n = a.len().max(1) as f64;
    let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(&b) {
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    let (ab, aa, bb) = (ab / n, aa / n, bb / n);
    if aa <= 0.0 || bb <= 0.0 {
        return None;
    }
    let plain = ab / (aa * bb).sqrt();
    let Some(var) = noise else {
        return Some(plain);
    };
    let w = l as f64 * var;
    let bias = |m: f64| w * w + 2.0 * (m - w).max(0.0) * w;
    let (ca, cb) = (aa - bias(ma), bb - bias(mb));
    // A small remainder is an overestimated floor (the signal fills the band): the corrected
    // correlation would grow without bound.
    Some(
        if ca >= SWITCH_MIN_SIGNAL_VAR * aa && cb >= SWITCH_MIN_SIGNAL_VAR * bb {
            (ab / (ca * cb).sqrt()).clamp(-1.0, 1.0)
        } else {
            plain
        },
    )
}

/// [`tone_switching`] corrects for the noise only when at least this fraction of each
/// window power's variance is left (else the floor is taken as overestimated).
const SWITCH_MIN_SIGNAL_VAR: f64 = 0.25;
/// Largest level difference (dB) of the two tones of an FSK pair ([`fsk_tones`]).
const FSK_PAIR_DB: f64 = 10.0;
/// A carrier within this fraction of the shift of the midpoint of an FSK tone pair is the
/// pair's (H-4, [`RejectReason::FskTones`]).
const FSK_MID_TOL: f64 = 0.002;
/// Largest index h (shift / Br) of an FSK pair whose z^N lines are rejected.
const FSK_MAX_H: f64 = 4.0;
/// Tolerance of `shift = h·Br`, fraction of the shift.
const FSK_H_TOL: f64 = 0.02;
/// An envelope clock line may be this harmonic of an FSK's Br at most.
const FSK_CLOCK_HARMONICS: u32 = 3;
/// After a tone's removal, a line at its N-th power is a residual carrier's PSK only when it
/// holds at least this share of z^N's power (BPSK / QPSK under a residual carrier 0.3–0.9;
/// the residue of a removed comb tone 0.05).
pub const TONE_RESIDUE_SHARE: f64 = 0.1;

/// Width (Hz) of the part of a smoothed spectrum within [`OCCUPIED_DB`] of its top (outermost
/// bins).
fn occupied_width(smooth: &[(f64, f64)]) -> Option<f64> {
    let top = smooth.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);
    let mut it = smooth
        .iter()
        .filter(|p| p.1 >= top - OCCUPIED_DB)
        .map(|p| p.0);
    let first = it.next()?;
    let last = it.next_back().unwrap_or(first);
    (last > first).then_some(last - first)
}

/// Subtract the tones `freqs` (Hz of `z`) from `z`: amplitude and phase by least squares per
/// block of [`TONE_BLOCK_S`]. The tone's phasor is advanced by a complex rotation (`f64`) and
/// set afresh from the sample index at each block start.
fn remove_tones(z: &mut [sa_core::Complex32], sr: f64, freqs: &[f64]) {
    if z.is_empty() {
        return;
    }
    let want = ((TONE_BLOCK_S * sr) as usize).max(256);
    let blocks = z.len().div_ceil(want).max(1);
    let size = z.len().div_ceil(blocks);
    for &f in freqs {
        let step = sa_dsp::spectral::phasor(1, f, sr);
        for (b, chunk) in z.chunks_mut(size).enumerate() {
            let s0 = b * size;
            let start = sa_dsp::spectral::phasor(s0, f, sr);
            let mut acc = sa_dsp::fir::C64::new(0.0, 0.0);
            let mut ph = start;
            for v in chunk.iter() {
                let c = sa_dsp::fir::C64::new(f64::from(v.re), f64::from(v.im));
                acc += c * ph.conj();
                ph *= step;
            }
            let a = acc / chunk.len() as f64;
            let mut ph = start;
            for v in chunk.iter_mut() {
                let t = a * ph;
                v.re -= t.re as f32;
                v.im -= t.im as f32;
                ph *= step;
            }
        }
    }
}

/// [`harmonics`] with the plain tones `tones` (Hz) subtracted before powering.
fn harmonics_without(
    sig: &Signal,
    sel: &Selection,
    params: &HarmonicsParams,
    tones: &[f64],
    progress: Progress<'_>,
) -> Result<HarmonicsResult, OpError> {
    let mut prep = prepare(sig, sel, params.n, &stage(progress, 0.0, 0.7))?;
    if !tones.is_empty() {
        let bb: Vec<f64> = tones.iter().map(|t| t - prep.f0).collect();
        remove_tones(&mut prep.z, prep.sr_w, &bb);
    }
    let r = analyse(&prep, params, &stage(progress, 0.7, 1.0));
    let _ = progress(1.0);
    r
}

/// Why [`auto`] did not take a clear X^N line (H-4).
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[serde(tag = "rule", rename_all = "snake_case")]
pub enum RejectReason {
    /// Rule 1: the line lies at `k·Br` (also folded at the record's sample rate or the rate of
    /// z^N; `k = 0` there is a folded DC line): a clock line or its harmonic. It is still the
    /// carrier line only when its carrier is at the clock-feature band centre, the envelope
    /// has no line there and X^{2N} confirms it ([`Rules::judge`]).
    ClockLine {
        /// Harmonic of Br.
        k: u32,
        /// Br used (Bd).
        br: f64,
        /// Folded at a multiple of a sample rate.
        folded: bool,
    },
    /// Rule 2: the carrier `f/N` is a discrete line (tone) of the plain spectrum, and the X^N
    /// line has no symmetric ±Br sidelines at the band centre: a tone, not a suppressed
    /// carrier.
    Tone {
        /// The tone (Hz).
        tone: f64,
    },
    /// Rule 3: the carrier lies outside the occupied band centre ± tolerance.
    OutsideBand {
        /// Band centre (Hz).
        centre: f64,
        /// Tolerance (Hz).
        tol: f64,
    },
    /// Rule 4: another comparable line (not a clock line) closer than about Br/2: the line is
    /// a member of a dense line comb (periodic data, FSK), not a carrier line with its
    /// sidelines.
    LineComb {
        /// Distance to the comparable line (Hz of z^N).
        spacing: f64,
    },
    /// Rule 4: a line other than the order's strongest needs symmetric sidelines `f ± Br`.
    NoSidelines,
    /// X³ and X⁶ (orders of the rare PSK-3 / PSK-6): the carrier must also give a line at
    /// `2N·Fc` in X^{2N}.
    NotConfirmed {
        /// The order that has no line (2N).
        order: u32,
    },
    /// A DC line of an I/Q record that is a receiver artefact ([`dc_artefact_possible`]).
    DcArtefact,
    /// The line is far below the order's strongest line ([`WEAK_LINE_DB`]): picked for
    /// its place, not its strength (rect OQPSK at 6011 Hz, 2400 Bd, 48000 Hz, whole record:
    /// X² 9622 Hz = 2·Fc − Br, 19 dB below the strongest, gave "BPSK at 4811 Hz").
    WeakLine {
        /// How far below the strongest (dB).
        below_db: f64,
    },
    /// An X² / X⁴ line pair that is no MSK pair: both lines are clock lines `k·Br`, or the
    /// pair's spacing contradicts the given Br.
    NotMskPair {
        /// Spacing of the pair (Hz of z^N).
        spacing: f64,
        /// The Br it was tested against (Bd).
        br: f64,
    },
    /// An X² / X⁴ line pair whose hump is many times wider than an MSK of its Br
    /// ([`MSK_HUMP_WIDTH_BR`]): two signals on close carriers (two 600 Bd BPSK 80 Hz apart:
    /// a hump of 800 Hz for a pair Br of 160), no MSK.
    NotMskWidth {
        /// Br of the pair (Bd).
        br: f64,
        /// Width of the hump at −10 dB of its excess over the floor (Hz).
        width: f64,
    },
    /// An X² / X⁴ line pair while the plain spectrum is a line comb (periodic data): two
    /// members of the comb's z^N, no MSK (an MSK has no lines in its plain spectrum).
    NotMskComb {
        /// Br of the pair (Bd).
        br: f64,
    },
    /// An X² / X⁴ line pair whose centre is no MSK hump: the spectrum within ±1.5·Br of the
    /// centre is less than [`MSK_CONTRAST_DB`] above the spectrum 1.5–4·Br away. Two signals
    /// on close carriers (two 1200 Bd BPSK 40 Hz apart: X² lines 80 Hz apart without a centre
    /// line, in a flat band of 1600 Hz), no MSK.
    NotMskSpectrum {
        /// Br of the pair (Bd).
        br: f64,
        /// Mean power within ±1.5·Br over that 1.5–4·Br away (dB).
        contrast_db: f64,
    },
    /// The line is at the centre of an X² / X⁴ line pair rejected by
    /// [`RejectReason::NotMskSpectrum`]: the mixing product `2·f₁ + 2·f₂` of two signals on close
    /// carriers, no carrier of either.
    CochannelCentre {
        /// Centre of the pair, as a carrier (Hz).
        centre: f64,
    },
    /// The line is a sum `a·f₁ + (N − a)·f₂` of two strong comparable tones of the plain
    /// spectrum: an FSK with an integer modulation index (h = 1 has lines at its tones; z² has
    /// one at the midpoint `f₁ + f₂`, z⁴ at `3·f₁ + f₂` …), not a PSK carrier.
    FskTones {
        /// Lower tone (Hz).
        f1: f64,
        /// Upper tone (Hz).
        f2: f64,
    },
    /// A line whose carrier is Br/N away from a carrier that a lower order dividing N
    /// rejected as a clock line (rule 1): the next line of that comb, not a carrier of its
    /// own (PSK-8 at 1600 Hz, 8000 Hz, 1200 Bd: X⁸ 12800 Hz rejected, X¹⁶ took 1675 Hz).
    NearClockLine {
        /// The lower order.
        order: u32,
        /// Its rejected carrier (Hz).
        carrier: f64,
    },
}

impl std::fmt::Display for RejectReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            RejectReason::ClockLine { k, br, folded } => write!(
                f,
                "clock line {k}·Br (Br {br:.3}{})",
                if folded {
                    ", folded at the sample rate"
                } else {
                    ""
                }
            ),
            RejectReason::Tone { tone } => write!(
                f,
                "a tone of the plain spectrum at {tone:.3} Hz, not a suppressed carrier"
            ),
            RejectReason::OutsideBand { centre, tol } => write!(
                f,
                "carrier outside the occupied band centre {centre:.1} ± {tol:.1} Hz"
            ),
            RejectReason::LineComb { spacing } => write!(
                f,
                "a comparable line {spacing:.3} Hz away (line comb of periodic data or FSK)"
            ),
            RejectReason::NoSidelines => {
                f.write_str("not the strongest line and no symmetric ±Br sidelines")
            }
            RejectReason::NotConfirmed { order } => {
                write!(f, "no line at the same carrier in X^{order}")
            }
            RejectReason::DcArtefact => f.write_str("DC line of an I/Q record: receiver artefact"),
            RejectReason::WeakLine { below_db } => {
                write!(f, "{below_db:.1} dB below the strongest line of its order")
            }
            RejectReason::NotMskPair { spacing, br } => write!(
                f,
                "line pair spaced {spacing:.3} Hz is no MSK pair (clock lines of Br {br:.3}, or \
                 not spaced N·Br/2)"
            ),
            RejectReason::NotMskWidth { br, width } => write!(
                f,
                "line pair implying Br {br:.3} is no MSK pair: the hump at its centre is \
                 {width:.1} Hz wide (two signals on close carriers?)"
            ),
            RejectReason::NotMskComb { br } => write!(
                f,
                "line pair implying Br {br:.3} is no MSK pair: the plain spectrum is a line \
                 comb (periodic data)"
            ),
            RejectReason::NotMskSpectrum { br, contrast_db } => write!(
                f,
                "line pair implying Br {br:.3} is no MSK pair: the spectrum within ±1.5·Br of its \
                 centre is only {contrast_db:.1} dB above that 1.5–4·Br away (two signals on \
                 close carriers?)"
            ),
            RejectReason::CochannelCentre { centre } => write!(
                f,
                "at the centre {centre:.3} Hz of a line pair of two signals on close carriers (a \
                 mixing product of both, no carrier)"
            ),
            RejectReason::FskTones { f1, f2 } => write!(
                f,
                "a line of the tones {f1:.3} / {f2:.3} Hz of the plain spectrum (FSK with an \
                 integer index, shift {:.3} Hz), not a PSK carrier",
                f2 - f1
            ),
            RejectReason::NearClockLine { order, carrier } => write!(
                f,
                "Br/N from the carrier {carrier:.3} Hz rejected as a clock line at X^{order}: the \
                 next line of its comb"
            ),
        }
    }
}

/// A clear X^N line that [`auto`] did not take, with the reason.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Rejection {
    /// Power N.
    pub n: u32,
    /// Frequency of the line (Hz of z^N).
    pub freq_n: f64,
    /// Implied carrier `freq_n / N`.
    pub carrier: f64,
    /// Why.
    pub reason: RejectReason,
}

impl std::fmt::Display for Rejection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "X^{}: line {:.3} Hz (Fc {:.3} Hz) rejected: {}",
            self.n, self.freq_n, self.carrier, self.reason
        )
    }
}

/// Confidence of the suggested n-Ary and carrier (H-4 rule 5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Confidence {
    /// The line passed the rules but has neither symmetric ±Br sidelines nor a carrier at the
    /// band centre.
    Low,
    /// One of the two, or a line that is not confirmed by X^{2N}, lies at a clock multiple, is
    /// not the order's strongest by [`HIGH_LEAD_DB`] or is one of several comparable lines.
    Medium,
    /// The order's strongest line by [`HIGH_LEAD_DB`] (or by as much over its ±Br
    /// neighbours), the only one of its level, with symmetric ±Br sidelines (not clock
    /// lines), the carrier at the clock-feature band centre and a line at the same carrier in
    /// X^{2N}.
    High,
}

impl Confidence {
    /// `"high"`, `"medium"`, `"low"`.
    pub fn label(self) -> &'static str {
        match self {
            Confidence::Low => "low",
            Confidence::Medium => "medium",
            Confidence::High => "high",
        }
    }
}

/// A carrier is at the band centre when it is within this fraction of `Br/N` of the centre
/// of the clock feature ([`clock_centre`]). The implied carriers of the clock lines `k·Br` of
/// X^N are Br/N apart, so a clock line is within 0.2·Br/N of the centre for only 40 % of the
/// carrier offsets, and that is not enough alone (rule 1 also needs the envelope and X^{2N}).
pub const CENTRE_BR_N: f64 = 0.2;
/// The wider centre tolerance (fraction of `Br/N`) for a line at a clock multiple that X^{2N}
/// confirms with a clear line (a symbol-spaced echo moves the centre by ≈ 0.08·Br: QPSK at
/// 1800 Hz, 1200 Bd through the generator's multipath channel, X⁴ line 7200 Hz = 6·Br).
pub const CENTRE_BR_N_CONFIRMED: f64 = 0.4;
/// A line at a clock multiple without a line in X^{2N} is still kept when it is a local
/// maximum of its comb, over both neighbours `f ± Br` by this much (dB), at the clock
/// centre: the carrier lines of rect PSK-8 at 1800 Hz, 1200 Bd, 8000 Hz, 12 dB (X⁸ 14400 Hz
/// = 12·Br, 9 dB over its sidelines) and at 2400 Bd, 11025 Hz, 10 dB (X⁸ 14400 Hz = 6·Br,
/// 3 dB over); X¹⁶ has no line in either. Clock lines `k·Br` decay with k rather than peak
/// at the centre's k.
pub const DOMINANT_DB: f64 = 2.0;
/// High confidence needs the line to lead the order's next candidate, or its ±Br
/// neighbours, by this much (dB; [`COMB_DB`]): a lead of a few dB is what multipath gives a
/// sideline.
pub const HIGH_LEAD_DB: f64 = COMB_DB;
/// A line at `2N·Fc` in X^{2N} is present (not clear) with at least this prominence (dB).
pub const CONFIRM_PRESENT_DB: f64 = 6.0;
/// Tolerance of the clock-line test `|f − k·Br|`: this fraction of `k·Br` (an error of the
/// given Br, e.g. 1200 typed for 1200.003, grows with k), at least 4 segment bins. Lines are
/// measured to a few mHz, so a carrier line 3.5 Hz from 6·Br (QPSK at 1799.13 Hz, 1200 Bd:
/// X⁴ line 7196.5 Hz) is not a clock line.
pub const CLOCK_TOL_REL: f64 = 1e-4;
/// A line holding at least this share of the power of z^N is a carrier line, not a clock
/// line (rule 1): the clock lines of rect / RRC PSK-2/4/8 at 1200–2400 Bd, 8000–11025 Hz hold
/// at most 0.03, the carrier lines of BPSK / QPSK 0.3–0.9 (BPSK at 1500 Hz, 2400 Bd, 11025 Hz:
/// X² 3000 Hz, share 0.63, at a multiple of Br folded at the working rate 15000 Hz).
pub const CARRIER_SHARE: f64 = 0.15;
/// Highest harmonic of Br tested as a clock line.
const MAX_CLOCK_K: f64 = 64.0;
/// Highest harmonic of Br tested as a clock line folded at the sample rate. The folded clock
/// lines of rect PSK (pulses aliased in the record) are `±sr ± k·Br` with k ≤ 4 for most, up
/// to 8; beyond (8000 Hz, 1200 Bd: every multiple of 400 Hz is some `±k·Br ± sr`) a folded
/// "clock line" is as often a carrier line (QPSK at 1900 Hz: X⁴ 7600 = 13·Br − sr).
pub const MAX_FOLDED_K: f64 = 8.0;
/// A carrier outside the band holding 80 % of the power ([`Plain::power_band`]) by more than
/// this fraction of its width is outside the band, whatever the clock feature's centre (rect
/// 8-PSK at 6011 Hz, 2400 Bd, 48000 Hz: a wrong Br 4800 put a "centre" at 12000 Hz; rect
/// OQPSK there an X² line 3·Br off at 9611 Hz).
const BAND_OUT_MARGIN: f64 = 0.1;
/// Share of the power above the floor cut off either side of [`Plain::power_band`] (10 %
/// each side: the band holds 80 % of the excess power; noise and a rect pulse's sinc² tails
/// widen a 90 % band far beyond the signal).
const POWER_BAND_CUT: f64 = 0.1;
/// Share of z^N's power from which the order's strongest line inside the power band is not
/// rejected by the clock-feature centre of a Br that was not given (rule 3; a clean BPSK's
/// X² line holds 0.5–0.9, a clock or comb line well under 0.1).
const DOMINANT_LINE_SHARE: f64 = 0.3;
/// Rule 3 tolerance with a Br that is not confirmed by the clock feature: Br/2.
pub const BAND_TOL_BR: f64 = 0.5;
/// … at least this fraction of the occupied bandwidth with a measured Br (it can be wrong).
const BAND_TOL_OCC_MEASURED: f64 = 0.15;
/// … and this fraction of it without any Br.
pub const BAND_TOL_OCC: f64 = 0.25;
/// Line comb: another line within this many dB of the line's prominence…
pub const COMB_DB: f64 = 6.0;
/// … except for the comb's carrier (rule 4: the order's strongest line, symmetric ±Br
/// sidelines, at the centre of the clock feature of an envelope line), which needs to lead
/// the comb's other lines by this much (dB). The X² combs of periodic 8-PSK are flat (their
/// strongest line leads by 0.6–1.5 dB), the X⁸ carrier line stands out.
pub const COMB_LEAD_DB: f64 = 3.0;
/// … closer than this fraction of Br (clamped to [`COMB_OCC`] of the occupied bandwidth):
/// the comb of a carrier line `N·Fc + k·Br` is spaced Br.
pub const COMB_BR: f64 = 0.45;
/// Clamp of the comb window (fractions of the occupied bandwidth; Br ≥ about half of it).
const COMB_OCC: (f64, f64) = (0.2, 0.4);
/// Sidelines `f ± Br` are symmetric when both stand out by at least this (dB)…
pub const SIDE_MIN_DB: f64 = 5.0;
/// … and differ by at most this (dB).
pub const SIDE_BALANCE_DB: f64 = 10.0;
/// Without a Br, a carrier within this fraction of the occupied bandwidth of the spectral
/// centroid is "at the centre" (confidence).
const CENTRED_OCC: f64 = 0.05;
/// Orders of the rare PSK-3 / PSK-6 whose line must be confirmed at X^{2N}.
const CONFIRMED_ORDERS: [u32; 2] = [3, 6];

/// `f` (Hz) is `k·br` (k = 1…[`MAX_CLOCK_K`]), or folded `±rate ± k·br`
/// (k = 0…[`MAX_FOLDED_K`]; k = 0 is a folded DC line) for one of `rates`, within `max(min_tol,
/// CLOCK_TOL_REL·k·br)`: `Some((k, folded))`. A DC line (|f| < [`DC_LINE_HZ`]) is not
/// tested: it is the carrier of a complex record at 0 Hz even when a rate is a multiple of
/// Br (QPSK 2400 Bd at 9600 Hz); a receiver DC artefact is rejected by its own rule.
fn clock_multiple(f: f64, br: f64, rates: &[f64], min_tol: f64) -> Option<(u32, bool)> {
    if !(br.is_finite() && br > 0.0 && f.is_finite()) || f.abs() < DC_LINE_HZ {
        return None;
    }
    let near = |d: f64, k_min: f64, k_max: f64| {
        let k = (d / br).round();
        ((k_min..=k_max).contains(&k) && (d - k * br).abs() <= min_tol.max(CLOCK_TOL_REL * k * br))
            .then_some(k as u32)
    };
    if let Some(k) = near(f.abs(), 1.0, MAX_CLOCK_K) {
        return Some((k, false));
    }
    rates
        .iter()
        .filter(|r| r.is_finite() && **r > 0.0)
        // Not ±2·rate: in the Fc sweeps those explained as many carrier lines as clock lines.
        .flat_map(|&r| [r, -r])
        .find_map(|m| near((f - m).abs(), 0.0, MAX_FOLDED_K).map(|k| (k, true)))
}

/// A line holding `share` of the power of z^N may be a clock line ([`CARRIER_SHARE`]).
fn may_be_clock_line(share: f64) -> bool {
    share < CARRIER_SHARE
}

/// The carrier is at the clock-feature centre: `dist` (units of Br/N) ≤ [`CENTRE_BR_N`].
fn is_centred(dist: Option<f64>) -> bool {
    dist.is_some_and(|d| d <= CENTRE_BR_N)
}

/// Rule 1: a line at a clock multiple (that the envelope does not have) is kept as the
/// carrier line only with X^{2N}'s line at the same carrier and the carrier at the clock
/// centre (`dist`, units of Br/N): a clear X^{2N} line allows [`CENTRE_BR_N_CONFIRMED`]
/// (unfolded multiple) or [`CENTRE_BR_N`] (folded); a merely present one [`CENTRE_BR_N`]
/// (unfolded only). Without a line in X^{2N} (or without X^{2N}: X¹², X¹⁶) only an unfolded,
/// centred line that is `dominant` over its ±Br neighbours ([`DOMINANT_DB`]) is kept.
fn clock_line_kept(folded: bool, confirm: Confirm, dominant: bool, dist: Option<f64>) -> bool {
    match confirm {
        Confirm::Clear if folded => is_centred(dist),
        Confirm::Clear => dist.is_some_and(|d| d <= CENTRE_BR_N_CONFIRMED),
        Confirm::Present => !folded && is_centred(dist),
        Confirm::Unavailable | Confirm::Absent => !folded && dominant && is_centred(dist),
    }
}

/// Rule 3 tolerance of `|Fc − band centre|` (Hz): ±[`AUTO_CENTRE_TOL_BR`]·Br with the
/// caller's Br confirmed by the clock feature (`confirmed`), ±[`BAND_TOL_BR`]·Br with the
/// caller's Br (`known`), the larger of that and [`BAND_TOL_OCC_MEASURED`] of the occupied
/// width `occ` with a measured Br, [`BAND_TOL_OCC`] of it without a Br.
fn band_tol(b: Option<f64>, known: bool, confirmed: bool, occ: Option<f64>) -> Option<f64> {
    match (b, known) {
        (Some(b), true) if confirmed => Some(AUTO_CENTRE_TOL_BR * b),
        (Some(b), true) => Some(BAND_TOL_BR * b),
        (Some(b), false) => {
            Some((BAND_TOL_BR * b).max(occ.map_or(0.0, |w| BAND_TOL_OCC_MEASURED * w)))
        }
        (None, _) => occ.map(|w| BAND_TOL_OCC * w),
    }
}

/// Rule 4 window (Hz of z^N either side of the line): [`COMB_BR`]·Br clamped to
/// [`COMB_OCC`] of the occupied width.
fn comb_window(b: Option<f64>, occ: Option<f64>) -> Option<f64> {
    match (b, occ) {
        (Some(b), Some(w)) => Some((COMB_BR * b).clamp(COMB_OCC.0 * w, COMB_OCC.1 * w)),
        (Some(b), None) => Some(COMB_BR * b),
        (None, Some(w)) => Some(COMB_OCC.0 * w),
        (None, None) => None,
    }
}

/// Sidelines with prominences `a`, `b` (dB) are symmetric: both ≥ [`SIDE_MIN_DB`], at most
/// [`SIDE_BALANCE_DB`] apart.
fn sidelines_balanced(a: f64, b: f64) -> bool {
    a.min(b) >= SIDE_MIN_DB && (a - b).abs() <= SIDE_BALANCE_DB
}

/// Inputs of the re-measurements of [`select_line`].
struct Ctx<'a> {
    sig: &'a Signal,
    sel: &'a Selection,
    /// The plain tones subtracted before powering (Hz).
    tones: &'a [f64],
}

/// Rule context of [`auto_with`].
struct Rules<'a> {
    plain: &'a Plain,
    /// The Br given by the caller.
    known: Option<f64>,
    /// The first Br confirmed by a clock feature at a lower order ([`HarmonicsResult::br_used`]):
    /// an order without sidelines of its own (PSK-8 at X⁶) still has its clock lines tested.
    seen: std::cell::Cell<Option<f64>>,
    /// An X² / X⁴ line pair rejected as no MSK by its spectrum
    /// ([`RejectReason::NotMskSpectrum`]):
    /// two signals on close carriers, whose higher orders have a line at the pair's centre
    /// (`2·f₁ + 2·f₂` of two BPSK) that is no carrier of either: (centre, carrier spacing).
    cochannel: std::cell::Cell<Option<(f64, f64)>>,
    /// Sample rate of the record.
    sr: f64,
    /// The result of an order (computed on demand), for the confirmation at X^{2N}.
    order: &'a dyn Fn(u32) -> Option<std::rc::Rc<HarmonicsResult>>,
}

/// A line at `2N·Fc` in X^{2N} (the carrier's own line one order up).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Confirm {
    /// No such line.
    Absent,
    /// A peak with at least [`CONFIRM_PRESENT_DB`] of prominence.
    Present,
    /// A clear candidate line.
    Clear,
    /// X^{2N} is not computed (2N > 16) or `2N·Fc` is outside it.
    Unavailable,
}

/// What a line that passed the rules has for it.
#[derive(Debug, Clone, Copy)]
struct Evidence {
    balanced: bool,
    centred: bool,
    confirmed: bool,
    /// The order's strongest candidate, or dominant over its ±Br neighbours.
    top: bool,
    /// The order has several comparable lines ([`HarmonicsResult::several_lines`]), or the
    /// line stands in a comb of periodic data (rule 4, kept as the comb's carrier).
    several: bool,
}

impl Evidence {
    fn confidence(self) -> Confidence {
        if self.balanced && self.top && self.centred && self.confirmed && !self.several {
            Confidence::High
        } else if self.balanced || self.centred {
            Confidence::Medium
        } else {
            Confidence::Low
        }
    }
}

impl Rules<'_> {
    /// Br of the rules: the order's ([`HarmonicsResult::br_used`]: the caller's if the
    /// signal confirms it, else the measured sidelines / comb with a clock feature), else the
    /// caller's, else one confirmed at a lower order, else the order's sidelines. A wrong Br
    /// given by the caller (2·Br, 0.75·Br) that the signal contradicts must not make the
    /// carrier line a "clock line" (QPSK 1800 Hz, 1200 Bd: X⁴ 7200 Hz = 8·900).
    fn br(&self, r: &HarmonicsResult) -> Option<f64> {
        r.br_used
            .or(self.known)
            .or(self.seen.get())
            .or(r.br)
            .filter(|b| b.is_finite() && *b >= MIN_BR)
    }

    /// Band centre for rule 3: the clock feature of the selection at `b` (the same for every
    /// order), else the order's (clock feature or spectral centroid), else the plain
    /// centroid. (An order's own centre can be far off: rect BPSK at 1800 Hz, 2400 Bd,
    /// 11025 Hz gave 999 Hz at X², and X⁶ then took the carrier.)
    fn centre(&self, r: &HarmonicsResult, b: Option<f64>) -> Option<f64> {
        b.and_then(|b| self.plain.clock_centre(b))
            .or(self.plain.centre)
            .or(r.centre)
    }

    /// Why the line pair `pr` of order `r` is no MSK pair, if it is none: both lines at clock
    /// multiples of a Br (the given one, the envelope's or the order's) with a spacing that
    /// does not fit it (rect 8-PSK at 3011.3 Hz, 2400 Bd, 44100 Hz: X² 2400 Hz and 9600 Hz,
    /// 1·Br and 4·Br, spaced 3·Br) or the midpoint at a clock multiple as well (rect 8-PSK at
    /// 2040 Hz, 2000 Bd, 32000 Hz: X² 2000 / 6000 Hz, spaced 2·Br around 2·Br); or a spacing
    /// that gives neither the given Br nor twice it. An MSK pair is spaced `N·Br/2` (OQPSK at
    /// X²: 2·Br); both its lines are clock multiples only around an odd multiple of Br/2
    /// (MSK at −3300 Hz, 1200 Bd: X² −7200 / −6000 Hz around −5.5·Br).
    fn not_msk_pair(&self, r: &HarmonicsResult, pr: &LinePair) -> Option<RejectReason> {
        // Two switching tones in the plain spectrum: an FSK with an integer index, whose X^N
        // comb (2·f₁, f₁ + f₂, 2·f₂ …) gives pairs too when fading or noise hides a member
        // (faded FSK h = 1 / 2 / 3). An MSK has no tones.
        if let Some((f1, f2)) = self.plain.fsk {
            return Some(RejectReason::FskTones { f1, f2 });
        }
        // A line comb in the plain spectrum (periodic data): its z^N is a comb as well, any
        // two members may pass as a pair (QPSK 1800 Bd, a frame of 160 symbols: "MSK, Br 900").
        if self.plain.comb {
            return Some(RejectReason::NotMskComb { br: pr.br });
        }
        // An MSK holds its power within ±0.75·Br of its centre: its spectrum there stands
        // well above the spectrum 1.5–4·Br away. Two PSK signals on carriers 40 Hz apart have
        // X² lines `2·f₁`, `2·f₂` 80 Hz apart without a centre line too, but their spectrum is
        // flat over many times that Br (0.3–1 dB; MSK 7.5 dB at 0 dB SNR, 14–33 dB above).
        if let Some(contrast_db) = self.plain.msk_contrast(pr.carrier, pr.br)
            && contrast_db < MSK_CONTRAST_DB
        {
            self.cochannel
                .set(Some((pr.carrier, pr.spacing / f64::from(r.n.max(1)))));
            return Some(RejectReason::NotMskSpectrum {
                br: pr.br,
                contrast_db,
            });
        }
        // The hump must be as narrow as an MSK of the pair's Br (−10 dB of its excess over
        // the floor at about 1.2·Br): two 600 Bd BPSK 65–100 Hz apart (pair Br 130–200) have
        // a hump of 800 Hz that stands out of the ring of the contrast test as well.
        if let Some(width) = self.plain.hump_width(pr.carrier, pr.br)
            && width > MSK_HUMP_WIDTH_BR * pr.br
        {
            self.cochannel
                .set(Some((pr.carrier, pr.spacing / f64::from(r.n.max(1)))));
            return Some(RejectReason::NotMskWidth { br: pr.br, width });
        }
        let s = &r.spectrum;
        let tol = 4.0 * s.sample_rate / s.seg_len.max(1) as f64;
        let fits = |b: f64| {
            [1.0, 2.0]
                .iter()
                .any(|m| (pr.br - m * b).abs() <= MSK_BR_TOL * m * b)
        };
        let brs = self
            .known
            .into_iter()
            .chain(self.plain.clock.iter().map(|c| c.0))
            .chain(r.br_used)
            .chain(r.br)
            .filter(|b| b.is_finite() && *b >= MIN_BR);
        for b in brs {
            let rates: &[f64] = if self.plain.aliased(b, self.sr) {
                &[self.sr]
            } else {
                &[]
            };
            let clock = |f: f64| clock_multiple(f, b, rates, tol).is_some();
            let mid = 0.5 * (pr.lines.0 + pr.lines.1);
            if clock(pr.lines.0) && clock(pr.lines.1) && (!fits(b) || clock(mid)) {
                return Some(RejectReason::NotMskPair {
                    spacing: pr.spacing,
                    br: b,
                });
            }
        }
        let known = self.known?;
        (!fits(known)).then_some(RejectReason::NotMskPair {
            spacing: pr.spacing,
            br: known,
        })
    }

    /// Centre of the clock feature at `b` (not the power centroid, which a tilted or clipped
    /// band moves).
    fn clock_centre(&self, r: &HarmonicsResult, b: f64) -> Option<f64> {
        self.plain
            .clock_centre(b)
            .or(r.centre.filter(|_| r.centre_clock && r.br_used == Some(b)))
    }

    /// The lines `f ± br` (Hz of z^N) both stand out and are balanced; a sideline at DC does
    /// not count.
    fn sidelines(r: &HarmonicsResult, freq_n: f64, br: f64) -> bool {
        if (freq_n - br).abs() < DC_LINE_HZ || (freq_n + br).abs() < DC_LINE_HZ {
            return false;
        }
        let s = &r.spectrum;
        let w = 3 * (s.fft_len / s.seg_len.max(1)).max(1);
        let bb = freq_n - r.offset_hz;
        let (a, b) = (s.prominence_near(bb - br, w), s.prominence_near(bb + br, w));
        sidelines_balanced(a, b)
    }

    /// The line `freq_n` (Hz of z^N) stands out of the lines `freq_n ± br` by at least
    /// [`DOMINANT_DB`].
    fn dominant(r: &HarmonicsResult, freq_n: f64, br: f64) -> bool {
        Self::lead_db(r, freq_n, br) >= DOMINANT_DB
    }

    /// How far (dB) the line `freq_n` (Hz of z^N) stands out of the lines `freq_n ± br`.
    fn lead_db(r: &HarmonicsResult, freq_n: f64, br: f64) -> f64 {
        let s = &r.spectrum;
        let pad = (s.fft_len / s.seg_len.max(1)).max(1);
        let bb = freq_n - r.offset_hz;
        let own = s.prominence_near(bb, 2 * pad);
        let side = s
            .prominence_near(bb - br, 3 * pad)
            .max(s.prominence_near(bb + br, 3 * pad));
        own - side
    }

    /// The line `2N·fc` in X^{2N}. A line there at a clock multiple of `b` counts only if it
    /// is itself no clock line: a share of at least [`CARRIER_SHARE`] or [`DOMINANT_DB`] over
    /// its ±Br neighbours (for an X^N line at `k·Br`, `2k·Br` in X^{2N} is the same clock
    /// evidence again: rect PSK-8 at 1133 Hz, 1800 Bd, X² 1800 Hz and X⁴ 3600 Hz).
    fn confirm(&self, n: u32, fc: f64, b: Option<f64>) -> Confirm {
        let c = self.confirm_line(n, fc);
        if !matches!(c, Confirm::Clear | Confirm::Present) {
            return c;
        }
        let m = 2 * n;
        let f = f64::from(m) * fc;
        let (Some(b), Some(r2)) = (b, (self.order)(m)) else {
            return c;
        };
        let s = &r2.spectrum;
        let tol = 4.0 * s.sample_rate / s.seg_len.max(1) as f64;
        let rates: &[f64] = if self.plain.aliased(b, self.sr) {
            &[self.sr]
        } else {
            &[]
        };
        if clock_multiple(f, b, rates, tol).is_none() {
            return c;
        }
        let share = r2
            .line
            .filter(|l| (l.freq_n - f).abs() <= tol)
            .map_or(0.0, |l| l.share);
        if !may_be_clock_line(share) || Self::dominant(&r2, f, b) {
            c
        } else {
            Confirm::Absent
        }
    }

    /// [`Self::confirm`] without the clock-line test.
    fn confirm_line(&self, n: u32, fc: f64) -> Confirm {
        let m = 2 * n;
        if m > AUTO_ORDERS[AUTO_ORDERS.len() - 1] {
            return Confirm::Unavailable;
        }
        let Some(r2) = (self.order)(m) else {
            return Confirm::Unavailable;
        };
        let f = f64::from(m) * fc;
        let s = &r2.spectrum;
        let bb = f - r2.offset_hz;
        let reach = (f64::from(m) * (r2.band.1 - r2.band.0) / 2.0).min(s.sample_rate / 2.0);
        if bb.abs() > reach {
            return Confirm::Unavailable;
        }
        let seg_bin = s.sample_rate / s.seg_len.max(1) as f64;
        let tol = (4.0 * seg_bin).max(1e-3 * f64::from(m));
        if r2
            .candidates
            .iter()
            .any(|c| c.clear && (c.freq_n - f).abs() <= tol)
        {
            return Confirm::Clear;
        }
        let pad = (s.fft_len / s.seg_len.max(1)).max(1);
        // The strongest line of X^{2N} counts even when it is weak (16-QAM through
        // multipath: X⁸ line 5 dB).
        if s.prominence_near(bb, 2 * pad) >= CONFIRM_PRESENT_DB
            || r2.line.is_some_and(|l| (l.freq_n - f).abs() <= tol)
        {
            Confirm::Present
        } else {
            Confirm::Absent
        }
    }

    /// The H-4 rules for the line `freq_n` (Hz of z^N) of `r`; `strongest`: it is the order's
    /// own line (another one needs symmetric sidelines).
    fn judge(
        &self,
        r: &HarmonicsResult,
        freq_n: f64,
        strongest: bool,
    ) -> Result<Evidence, RejectReason> {
        let nf = f64::from(r.n.max(1));
        let fc = freq_n / nf;
        let b = self.br(r);
        let c = self.centre(r, b);
        let occ = self.plain.width;
        let spec = &r.spectrum;
        let seg_bin = spec.sample_rate / spec.seg_len.max(1) as f64;
        // Two BPSK on carriers f₁, f₂ give X² lines at 2·f₁, 2·f₂ (rejected as an MSK pair by
        // the band) and an X⁴ line at 2·f₁ + 2·f₂ six times the others, a carrier of neither.
        if let Some((centre, spacing)) = self.cochannel.get()
            && (fc - centre).abs() <= COCHANNEL_CENTRE_TOL * spacing
        {
            return Err(RejectReason::CochannelCentre { centre });
        }
        // Not far below the order's strongest line.
        if let Some(top) = r.candidates.first() {
            let own = r
                .candidates
                .iter()
                .filter(|c| (c.freq_n - freq_n).abs() <= 4.0 * seg_bin)
                .map(|c| c.prominence_db)
                .fold(f64::NEG_INFINITY, f64::max);
            let below = top.prominence_db - own;
            if own.is_finite() && below >= WEAK_LINE_DB {
                return Err(RejectReason::WeakLine { below_db: below });
            }
        }
        // Folded at the record's sample rate only: z^N is computed at a rate of its own
        // (`sr_w`, e.g. 15000 Hz = 6.25·2400), and lines folded there were carrier lines more
        // often than clock lines in the Fc sweeps. And only when the record is aliased
        // ([`Plain::aliased`]): otherwise a folded multiple is a coincidence (8000 Hz,
        // 1200 Bd: every multiple of 400 Hz).
        let aliased = b.is_some_and(|b| self.plain.aliased(b, self.sr));
        let rates: &[f64] = if aliased { &[self.sr] } else { &[] };
        let clock_tol = 4.0 * seg_bin;
        // A line that holds much of z^N's power is no clock line (only the order's own line
        // has a measured share).
        let share = r
            .line
            .filter(|l| l.freq_n == freq_n)
            .map_or(0.0, |l| l.share);
        let clock = b
            .filter(|_| may_be_clock_line(share))
            .and_then(|b| clock_multiple(freq_n, b, rates, clock_tol));
        // Distance of the carrier from the clock-feature centre, in units of Br/N.
        let dist = b.and_then(|b| self.clock_centre(r, b).map(|cc| (fc - cc).abs() / (b / nf)));
        let confirm = std::cell::OnceCell::new();
        let confirm = || *confirm.get_or_init(|| self.confirm(r.n, fc, b));
        let balanced = clock.is_none() && b.is_some_and(|b| Self::sidelines(r, freq_n, b));
        let centred = is_centred(dist);
        let tone_tol = 2.0 * self.plain.bin.max(seg_bin / nf);
        // An FSK with an integer index: z^N has lines at the sums of N tones, `a·f₁ + (N − a)·f₂`
        // (0 < a < N; the midpoint for even N): no PSK carrier. `N·f₁` and `N·f₂` are each
        // tone's own line (rule 2). The shift of such an FSK is h·Br with an integer h: a
        // clock of the signal that the shift is no multiple of (a PSK with a residual carrier or a
        // pilot and a CW 500 Hz apart, 1200 Bd) shows the tones are no FSK pair.
        if let Some((f1, f2)) = self.plain.fsk {
            let d = f2 - f1;
            let k = (freq_n - nf * f1) / d;
            let kr = k.round();
            let h_ok = |br: f64| {
                let h = d / br;
                let hr = h.round();
                (1.0..=FSK_MAX_H).contains(&hr) && (h - hr).abs() * br <= FSK_H_TOL * d
            };
            // The given Br, else the clock lines of the envelope of the signal without its
            // tones (an order's sideline spacing is no Br of an FSK), or its 2nd / 3rd
            // harmonic (faded FSK h = 4 at 100 Bd, −5 dB: the envelope's clock line at 300 Hz).
            let integer_h = match self.known {
                Some(k) => h_ok(k),
                None => {
                    self.plain.env_clock.is_empty()
                        || self
                            .plain
                            .env_clock
                            .iter()
                            .any(|&e| (1..=FSK_CLOCK_HARMONICS).any(|m| h_ok(e / f64::from(m))))
                }
            };
            if integer_h
                && kr >= 1.0
                && kr <= nf - 1.0
                && (k - kr).abs() * d <= (nf * tone_tol).max(FSK_MID_TOL * d)
            {
                return Err(RejectReason::FskTones { f1, f2 });
            }
        }
        // Rule 1: a clock line. The carrier lines `N·Fc` of an `Fc` at a multiple of Br/N lie
        // at clock multiples too (PSK-8 at 1800 Hz, 2400 Bd: X⁸ 14400 Hz = 6·Br); such a line
        // is kept only if the envelope has no line there (a clock line of X² up to the band
        // width is one of `|z|²`), the carrier is at the clock-feature centre and X^{2N} has
        // the same carrier (the clock harmonics of X^{2N} are weak). A line at a folded
        // multiple (a working rate of 12.5·Br puts every line of QPSK at 1650 Hz, 1200 Bd
        // there), also a folded DC line (an image of the sample rate; QPSK at 2000 Hz, 8000 Hz:
        // X⁴ 8000 Hz), needs a clear X^{2N} line and the narrow centre tolerance.
        if let Some((k, folded)) = clock {
            // The clock line at Br itself (X² of PSK-8 / QAM) is never a carrier line: no
            // centre, X^{2N} or dominance test is waived for it. A carrier line there that
            // holds much of z^N's power ([`CARRIER_SHARE`]: BPSK with Fc = Br/2, X² at Br) is
            // not tested as a clock line at all (`clock` is `None` above).
            let at_br = k == 1 && !folded;
            let envelope = self.plain.envelope_line(freq_n);
            let dominant = b.is_some_and(|b| Self::dominant(r, freq_n, b));
            // Beyond the reach of `|z|^N` ([`Plain::clock_reach`]) no clock line of an even
            // order N can lie: like a clear X^{2N} line, enough with the carrier within
            // [`CENTRE_BR_N_CONFIRMED`] of the clock centre, the nearest line of the comb (RRC QPSK
            // at 1800 Hz, 1200 Bd through multipath: X⁴ 7200 Hz = 6·Br, its comb flat, X⁸
            // 12·Br no confirmation). At most medium: a line at a clock multiple has no
            // balanced sidelines. Not in an aliased record (its folded energy is outside any
            // bound), and not at X²: the X² lines of rect PSK-4/8 at 11025 Hz, 2400 Bd through
            // multipath lie at 2·Br = 4800 Hz, beyond the 3000 Hz band, so the bound does not
            // hold there (the X² line at Br is never kept anyway).
            let beyond = !folded
                && !aliased
                && r.n.is_multiple_of(2)
                && r.n >= 4
                && b.is_some_and(|b| freq_n.abs() > f64::from(r.n / 2) * self.plain.clock_reach(b))
                && dist.is_some_and(|d| d <= CENTRE_BR_N_CONFIRMED);
            if at_br || envelope || !(beyond || clock_line_kept(folded, confirm(), dominant, dist))
            {
                return Err(RejectReason::ClockLine {
                    k,
                    br: b.unwrap_or(f64::NAN),
                    folded,
                });
            }
        }
        // A clock sideline `N·f ± Br` of a removed tone's line (its residue is modulated by
        // the signal around it: a comb tone of a spread signal gave "8 @ f − Br/8"), when the
        // tone lies nearer the band centre than the line's carrier (a pilot tone Br/N off a
        // centred QPSK carrier, 1500 / 1800 Hz at 1200 Bd, leaves the carrier alone).
        if let Some(b) = b
            && let Some(t) = self.plain.tones.iter().find(|t| {
                t.removed
                    && ((freq_n - nf * t.freq).abs() - b).abs() <= nf * tone_tol
                    && c.is_none_or(|c| (t.freq - c).abs() < (fc - c).abs())
            })
        {
            return Err(RejectReason::Tone { tone: t.freq });
        }
        // Rule 2: a tone of the plain spectrum, unless the line is a carrier at the centre
        // with symmetric sidelines, or one that survived the tone's removal with a clear line
        // in X^{2N} (BPSK with a residual carrier at 1800 Hz, 1200 Bd: X² 3600 Hz = 3·Br), or
        // with symmetric sidelines although it falls on a clock multiple (8-PSK with a residual
        // carrier at 1800 Hz, 1200 Bd: X⁸ 14400 Hz = 12·Br, X¹⁶ only present).
        // A subtracted tone leaves a residue whose N-th power is a weak line at N·f (a comb
        // tone of a spread signal: X² share 0.05 with "sidelines" from the neighbouring comb
        // tones, suggested as BPSK, high): after the removal a residual carrier's PSK holds
        // much of z^N's power ([`TONE_RESIDUE_SHARE`]), checked at X². At a higher order the
        // residue shows as a line at the tone in an order N is no multiple of (X² and X³ of
        // the spread signal; a PSK-M has lines only at multiples of M), while a PSK-8 at 0 Hz
        // under a removed DC offset has its X⁸ line alone (share below 0.1).
        let own = r.line.is_some_and(|l| l.freq_n == freq_n);
        let residue = |t: &PlainTone| {
            t.removed
                && if r.n == 2 {
                    own && share < TONE_RESIDUE_SHARE
                } else {
                    AUTO_ORDERS
                        .iter()
                        .filter(|&&m| m < r.n && !r.n.is_multiple_of(m))
                        .filter_map(|&m| (self.order)(m))
                        .any(|rm| {
                            let mf = f64::from(rm.n.max(1));
                            let s = &rm.spectrum;
                            let bin_m = s.sample_rate / s.seg_len.max(1) as f64;
                            let tol = 2.0 * self.plain.bin.max(bin_m / mf);
                            rm.candidates
                                .iter()
                                .any(|c| c.clear && (c.freq_n / mf - t.freq).abs() <= tol)
                        })
                }
        };
        if let Some(t) = self
            .plain
            .tones
            .iter()
            .find(|t| (t.freq - fc).abs() <= tone_tol)
            && !(centred
                && !residue(t)
                && (balanced
                    || (t.removed
                        && (confirm() == Confirm::Clear
                            || (clock.is_some()
                                && b.is_some_and(|b| Self::sidelines(r, freq_n, b)))))))
        {
            return Err(RejectReason::Tone { tone: t.freq });
        }
        // Rule 3 without the clock feature: outside the band that holds 80 % of the power,
        // by more than a tenth of it (a clock centre of a wrong Br can sit anywhere).
        if let Some((lo, hi)) = self.plain.power_band
            && let margin = BAND_OUT_MARGIN * (hi - lo)
            && (fc < lo - margin || fc > hi + margin)
        {
            return Err(RejectReason::OutsideBand {
                centre: 0.5 * (lo + hi),
                tol: 0.5 * (hi - lo) + margin,
            });
        }
        // Rule 3: inside the occupied band. Not against the order's strongest line holding
        // much of z^N's power inside the power band when the centre comes from a Br that was
        // not given (BPSK at 1800 Hz, 1200 Bd, 15 dB: X² 3600 Hz with share 0.74 rejected by
        // a centre 2997 Hz of a measured Br 1600).
        let top_line = r
            .candidates
            .first()
            .is_some_and(|c| (c.freq_n - freq_n).abs() <= 4.0 * seg_bin);
        let dominant = top_line
            && share >= DOMINANT_LINE_SHARE
            && self
                .plain
                .power_band
                .is_some_and(|(lo, hi)| (lo..=hi).contains(&fc));
        if let Some(c) = c {
            let known = b.is_some() && b == self.known;
            let tol = band_tol(b, known, known && r.br_known && r.centre_clock, occ);
            if let Some(tol) = tol
                && (fc - c).abs() > tol
                && !(dominant && !known)
            {
                return Err(RejectReason::OutsideBand { centre: c, tol });
            }
        }
        // Rule 4: not a member of a dense line comb. Periodic data (the probe frames of a
        // serial-tone modem, 15 Hz apart) turns every X^N into such a comb, the carrier line
        // among them: the order's strongest line with symmetric ±Br sidelines at the
        // clock-feature centre is the carrier, and only a comb line at least as prominent
        // rejects it (8-PSK at 1800 Hz, 2400 Bd, X⁸ 36 dB with lines 4 dB down 345 Hz away).
        let comb_carrier = top_line
            && balanced
            && dist.is_some_and(|d| d <= CENTRE_BR_N_CONFIRMED)
            && b.is_some_and(|b| self.plain.clock_centre(b).is_some());
        let mut in_comb = false;
        if let Some(window) = comb_window(b, occ) {
            let bb = freq_n - r.offset_hz;
            let bw = r.band.1 - r.band.0;
            let reach = (nf * bw / 2.0).min(spec.sample_rate / 2.0);
            let min_sep = (nf * bw / 80.0)
                .min(b.map_or(f64::INFINITY, |b| b / 8.0))
                .max(4.0 * seg_bin);
            let pad = (spec.fft_len / spec.seg_len.max(1)).max(1);
            let own = spec.prominence_near(bb, 2 * pad);
            let thr = noise_peak_db(spec.segments, 2.0 * reach / spec.df, NOISE_PEAK_P);
            let near = spec.peaks_by(
                16,
                Some((bb - window, bb + window)),
                Some(min_sep),
                PeakRanking::Prominence,
                thr,
            );
            let comb_line = |p: &&sa_dsp::spectrum::SpectralPeak| {
                let f = p.freq + r.offset_hz;
                (p.freq - bb).abs() > min_sep
                    && p.prominence_db >= own - COMB_DB
                    && f.abs() >= DC_LINE_HZ
                    && b.is_none_or(|b| clock_multiple(f, b, rates, clock_tol).is_none())
            };
            in_comb = near.iter().any(|p| comb_line(&p));
            if let Some(p) = near
                .iter()
                .find(|p| comb_line(p) && !(comb_carrier && p.prominence_db <= own - COMB_LEAD_DB))
            {
                return Err(RejectReason::LineComb {
                    spacing: (p.freq - bb).abs(),
                });
            }
        }
        if !strongest && !balanced {
            return Err(RejectReason::NoSidelines);
        }
        // The rare orders (PSK-3 / PSK-6) need their line at X^{2N} as well.
        if CONFIRMED_ORDERS.contains(&r.n) && !matches!(confirm(), Confirm::Clear) {
            return Err(RejectReason::NotConfirmed { order: 2 * r.n });
        }
        let centred = centred
            || (b.is_none()
                && matches!((c, occ), (Some(c), Some(w)) if (fc - c).abs() <= CENTRED_OCC * w));
        let confirmed = matches!(confirm(), Confirm::Clear | Confirm::Present);
        // The order's line is "top" only if it is its strongest candidate or stands out of
        // its ±Br neighbours: a line picked from a flat comb for being nearest the clock
        // centre is no evidence of being centred (rect QPSK through multipath with Br given:
        // X⁴ comb within 1.5 dB, the pick N·Fc − Br).
        // The lead must be [`HIGH_LEAD_DB`]: multipath makes a sideline `N·Fc ± Br` the
        // strongest by a few dB (rect QPSK at 1717 Hz, 600 Bd, 9600 Hz: 1.1 dB; at 1875 Hz,
        // 1200 Bd, 16000 Hz: 2.1 dB over its −Br neighbour, with the clock centre 52 Hz off).
        let first = match r.candidates.as_slice() {
            [a, rest @ ..] => {
                (a.freq_n - freq_n).abs() <= 4.0 * seg_bin
                    && rest
                        .first()
                        .is_none_or(|x| a.prominence_db - x.prominence_db >= HIGH_LEAD_DB)
            }
            [] => false,
        };
        let top =
            strongest && (first || b.is_some_and(|b| Self::lead_db(r, freq_n, b) >= HIGH_LEAD_DB));
        Ok(Evidence {
            balanced,
            centred,
            confirmed,
            top,
            several: r.several_lines || in_comb,
        })
    }
}

/// H-4: the line of order `r` that passes the rules ([`Rules::judge`]): the order's own
/// line, else another clear candidate with symmetric ±Br sidelines (re-measured). Rejected
/// lines are appended to `rejected`.
fn select_line(
    ctx: &Ctx<'_>,
    r: &HarmonicsResult,
    rules: &Rules<'_>,
    artefact: &mut Option<bool>,
    rejected: &mut Vec<Rejection>,
) -> Option<(HarmonicsResult, Confidence)> {
    let nf = f64::from(r.n.max(1));
    let bin_tol = 4.0 * r.spectrum.sample_rate / r.spectrum.seg_len.max(1) as f64;
    // Carrier tolerance of the comb step Br/N ([`near_clock_line`]).
    let near_tol = (bin_tol / nf).max(NEAR_CLOCK_TOL_HZ);
    let reject = |rejected: &mut Vec<Rejection>, f: f64, reason: RejectReason| {
        rejected.push(Rejection {
            n: r.n,
            freq_n: f,
            carrier: f / nf,
            reason,
        });
    };
    if let Some(l) = r.line.filter(|l| l.clear) {
        if l.freq_n.abs() < DC_LINE_HZ
            && *artefact.get_or_insert_with(|| dc_artefact_possible(ctx.sig, ctx.sel))
        {
            reject(rejected, l.freq_n, RejectReason::DcArtefact);
            // The DC line is a receiver artefact: another line of the same order.
            if let Some(r2) = next_line(ctx.sig, ctx.sel, r, ctx.tones)
                && let Some(l2) = r2.line
            {
                match rules.judge(&r2, l2.freq_n, true) {
                    Ok(ev) => return Some((r2, ev.confidence())),
                    Err(e) => reject(rejected, l2.freq_n, e),
                }
            }
            return None;
        }
        // (Not a line with much of z^N's power: QPSK at 1800 Hz, 2400 Bd has its X⁴ line,
        // share 0.27, Br/4 from the X² clock line at Br, "carrier 1200".)
        if may_be_clock_line(l.share)
            && let Some(reason) = near_clock_line(rejected, r.n, l.carrier, near_tol)
        {
            reject(rejected, l.freq_n, reason);
            return None;
        }
        match rules.judge(r, l.freq_n, true) {
            Ok(ev) => return Some((r.clone(), ev.confidence())),
            Err(e) => reject(rejected, l.freq_n, e),
        }
    }
    // Another clear line of the same order (strongest first) with symmetric sidelines.
    let own = r.line.map(|l| l.freq_n);
    for c in r.candidates.iter().filter(|c| {
        c.clear
            && c.freq_n.abs() >= DC_LINE_HZ
            && own.is_none_or(|g| (g - c.freq_n).abs() > bin_tol)
    }) {
        if let Some(reason) = near_clock_line(rejected, r.n, c.freq_n / nf, near_tol) {
            reject(rejected, c.freq_n, reason);
            continue;
        }
        match rules.judge(r, c.freq_n, false) {
            Ok(ev) => {
                if let Some(out) = take_candidate(ctx, r, c, bin_tol) {
                    return Some((out, ev.confidence()));
                }
            }
            Err(e) => reject(rejected, c.freq_n, e),
        }
    }
    None
}

/// A line this far (dB) below its order's strongest candidate is not taken
/// ([`RejectReason::WeakLine`]; twice [`HIGH_LEAD_DB`]: sidelines through multipath and a
/// tilted channel stay within a few dB of the carrier line).
pub const WEAK_LINE_DB: f64 = 2.0 * HIGH_LEAD_DB;

/// Relative tolerance of the Br of an MSK line pair against the given Br
/// ([`Rules::not_msk_pair`]).
const MSK_BR_TOL: f64 = 0.05;
/// Least contrast (dB) of an MSK / GMSK hump: mean power within ±[`MSK_HUMP_BR`]·Br of the
/// pair's centre over that [`MSK_HUMP_BR`]–[`MSK_RING_BR`]·Br away. MSK / GMSK 50–600 Bd at
/// 0–20 dB SNR: 7.5–33 dB; two 1200 Bd BPSK 20–60 Hz apart: 0.3–1 dB.
const MSK_CONTRAST_DB: f64 = 4.0;
/// Widest MSK / GMSK / OQPSK hump at −10 dB of its excess over the floor, in units of the
/// pair's Br ([`Plain::hump_width`]): MSK about 1.2, GMSK and OQPSK less; two 600 Bd BPSK
/// 65–100 Hz apart 4–6, two 1200 Bd BPSK 20–60 Hz apart 13–40.
const MSK_HUMP_WIDTH_BR: f64 = 2.5;
/// Half width of the MSK hump of [`MSK_CONTRAST_DB`] (units of Br; the main lobe is ±0.75·Br).
const MSK_HUMP_BR: f64 = 1.5;
/// Outer edge of the ring [`MSK_CONTRAST_DB`] compares the hump with (units of Br).
const MSK_RING_BR: f64 = 4.0;
/// A line within this fraction of the carrier spacing of the centre of a co-channel pair is
/// their mixing product ([`RejectReason::CochannelCentre`]); the carriers themselves are ½ away.
const COCHANNEL_CENTRE_TOL: f64 = 0.25;

/// Least carrier tolerance (Hz) of [`near_clock_line`] (the carriers are measured to
/// ≈ 0.01 Hz, a measured Br/N to less).
const NEAR_CLOCK_TOL_HZ: f64 = 0.1;

/// [`RejectReason::NearClockLine`] for a carrier `fc` of order `n`: a lower order dividing
/// `n` rejected a carrier `Br/n ± tol` (Hz) from `fc` as a clock line (the lines of a comb at
/// clock multiples are `Br/n` apart in carrier units; a carrier of its own lies there only by
/// coincidence).
fn near_clock_line(rejected: &[Rejection], n: u32, fc: f64, tol: f64) -> Option<RejectReason> {
    rejected.iter().find_map(|x| match x.reason {
        RejectReason::ClockLine { br, .. }
            if x.n < n
                && n.is_multiple_of(x.n)
                && ((x.carrier - fc).abs() - br / f64::from(n)).abs() <= tol =>
        {
            Some(RejectReason::NearClockLine {
                order: x.n,
                carrier: x.carrier,
            })
        }
        _ => None,
    })
}

/// `r` with the candidate `c` as its line (re-measured with Measurement of Freq, the plain
/// tones subtracted; `None` if the measurement is not clear or moves more than `tol`).
fn take_candidate(
    ctx: &Ctx<'_>,
    r: &HarmonicsResult,
    c: &LineCandidate,
    tol: f64,
) -> Option<HarmonicsResult> {
    let d = (0.01 * (r.band.1 - r.band.0)).max(5.0);
    let l = measure_line_without(
        ctx.sig,
        ctx.sel,
        r.n,
        Normalize::Magnitude,
        (c.freq_n - d, c.freq_n + d),
        ctx.tones,
        &sa_dsp::no_progress,
    )
    .ok()
    .filter(|l| l.clear && (l.freq_n - c.freq_n).abs() <= tol)?;
    let mut out = r.clone();
    out.line = Some(l);
    out.sidelines = None;
    out.br = None;
    for k in &mut out.candidates {
        k.chosen = k.freq_n == c.freq_n;
    }
    Some(out)
}

/// H-3: Measurement of Freq of the `z^N` line in the display range `(lo, hi)` (Hz of `z^N`);
/// returns the line with the carrier `f/N`.
pub fn measure_line(
    sig: &Signal,
    sel: &Selection,
    n: u32,
    normalize: Normalize,
    range: (f64, f64),
    progress: Progress<'_>,
) -> Result<HarmonicLine, OpError> {
    measure_line_without(sig, sel, n, normalize, range, &[], progress)
}

/// [`measure_line`] with the plain tones `tones` (Hz) subtracted before powering.
fn measure_line_without(
    sig: &Signal,
    sel: &Selection,
    n: u32,
    normalize: Normalize,
    (lo, hi): (f64, f64),
    tones: &[f64],
    progress: Progress<'_>,
) -> Result<HarmonicLine, OpError> {
    let mut prep = prepare(sig, sel, n, &stage(progress, 0.0, 0.6))?;
    if !tones.is_empty() {
        let bb: Vec<f64> = tones.iter().map(|t| t - prep.f0).collect();
        remove_tones(&mut prep.z, prep.sr_w, &bb);
    }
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

// ---------------------------------------------------------------------------------------
// QAM evidence of the hint (H-4).

/// Symbols of the equalized fragment measured by [`qam_evidence`] (at most).
pub const QAM_EVIDENCE_SYMBOLS: usize = 4000;
/// ISD corrector Auto steps of [`qam_evidence`].
const QAM_EVIDENCE_STEPS: usize = 8;
/// `E|y|⁴` of the unit-power equalized symbols from which the constellation is not a
/// constant-modulus one ([`QamEvidence::is_qam`]). Noise-free: PSK 1, QAM-16 1.32, QAM-64
/// 1.38. Measured (slow_qam_hint sweep, 8000–48000 Hz, 1200–2400 Bd, five channels, 6–30 dB,
/// 0.4 / 4 s): QAM-16 / QAM-64 ≥ 1.29; QPSK ≤ 1.19 from 12 dB, up to 1.31 at 6–8 dB (where
/// the likelihood test decides).
pub const QAM_K4_MIN: f64 = 1.25;
/// Symbols of the local power that normalises each symbol for [`QamEvidence::k4_low`]
/// (centred; 32 symbols are 27 ms at 1200 Bd, short against an HF fade of 0.1–2 Hz).
pub const QAM_LOCAL_SYMBOLS: usize = 32;
/// Symbols per window of [`QamEvidence::k4_low`].
pub const QAM_WINDOW_SYMBOLS: usize = 256;
/// Fewest windows for the lower decile of [`QamEvidence::k4_low`].
pub const QAM_MIN_WINDOWS: usize = 4;
/// Fewest windows for [`QamEvidence::k4_spread`] (with fewer, its deciles would be the
/// extreme windows: 0, not tested).
pub const QAM_SPREAD_MIN_WINDOWS: usize = 10;
/// Least [`QamEvidence::k4_low`] of QAM ([`QamEvidence::is_qam`]). A noiseless QAM-16 window
/// of 256 symbols scatters by ≈ 0.07 about 1.32 (two windows of 16 below 1.12 are rare);
/// the measured lower deciles are ≥ 1.27 for QAM-16 / QAM-64 at 6–14 dB.
pub const QAM_K4_LOW_MIN: f64 = 1.12;
/// Largest [`QamEvidence::k4_spread`] of QAM ([`QamEvidence::is_qam`]): QAM-16 / 32 / 64 at
/// 6–40 dB, clean and through an echo, 1.2–4 s: ≤ 0.11; QPSK through two-path Rayleigh
/// fading (0.2–1 Hz, ½–1½ symbols, −3…0 dB, 10–30 dB): ≥ 0.27.
pub const QAM_K4_SPREAD_MAX: f64 = 0.2;
/// [`QamEvidence::llr`] from which the QAM model fits so much better than QPSK that the
/// windowed tests ([`QAM_K4_LOW_MIN`], [`QAM_K4_SPREAD_MAX`]) are not needed
/// ([`QamEvidence::is_qam`]). QPSK through two-path Rayleigh fading (K-1 sweep) ≤ 0.035; a
/// rect QAM-16 at 40 samples per symbol, 16 dB, through a tilt: 0.44 (its windows spread by
/// 0.29: the local power of 32 symbols scatters).
pub const QAM_LLR_STRONG: f64 = 0.15;
/// `E|y|⁴` above which the equalized symbols are no constellation at all: Gaussian noise gives
/// 2, QAM-16 at an equalized SNR of 3 dB ≈ 1.70, symbols of bursts with gaps between them
/// `1/duty` (bursts of 0.16 s every 0.5 s: 4.0, a "probably QAM" that was none).
pub const QAM_K4_MAX: f64 = 1.8;

/// Evidence for the QAM hint of [`auto_with`]: the selection equalized blind (ISD
/// corrector, AM mode = constant modulus, at the suggested carrier and Br) and its symbols
/// measured.
///
/// A weak X⁴ line alone does not tell QAM from a QPSK whose line multipath, a short fragment
/// or noise weakened (QPSK through the sa-gen test channel has a share ≈ 0.06, below
/// [`QAM_SHARE`]). After the equalizer QPSK has a constant modulus (`E|y|⁴` ≈ 1 plus noise)
/// and fits Gaussian clusters around 4 points better than around a QAM grid; QAM keeps its
/// rings.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct QamEvidence {
    /// Carrier (Hz) and Br (Bd) the fragment was equalized with.
    pub carrier: f64,
    /// Br (Bd).
    pub br: f64,
    /// Symbols measured.
    pub symbols: usize,
    /// `E|y|⁴` of the unit-power equalized symbols (1 for PSK, 1.32 for QAM-16, 1.38 for
    /// QAM-64 without noise; Gaussian noise alone gives 2).
    pub k4: f64,
    /// Mean log-likelihood per symbol of the best QAM model (16 or 64 points) minus that of
    /// QPSK, each a mixture of circular Gaussian clusters around the unit-power points with
    /// the noise variance fitted (maximum likelihood); > 0 favours QAM.
    pub llr: f64,
    /// The lower decile of `E|y|⁴` over windows of [`QAM_WINDOW_SYMBOLS`], each symbol
    /// normalised by the mean power of the [`QAM_LOCAL_SYMBOLS`] around it ([`low_k4`]; with
    /// fewer than [`QAM_MIN_WINDOWS`] windows the whole fragment normalised so). A QAM keeps
    /// its rings in every window (≥ 1.24 at 6–14 dB through echoes); a QPSK through a fading
    /// channel that the fixed equalizer does not follow (a flat fade, a Doppler-spread echo)
    /// has rings of residual ISI that come and go, and stretches where its modulus is nearly
    /// constant (≤ 1.11 in the K-1 sweep of two-path Rayleigh channels; its `k4` 1.4–2.1 and
    /// its `llr` up to 0.035 read QAM).
    pub k4_low: f64,
    /// The spread of the windows' `E|y|⁴` of [`Self::k4_low`]: upper minus lower decile (0
    /// with fewer than [`QAM_SPREAD_MIN_WINDOWS`] windows). A QAM's rings are the same in every
    /// window (≤ 0.11 at 6–40 dB, the scatter of 256 symbols' fourth moment); the residual ISI
    /// of a QPSK through a two-path fading channel comes and goes with the fades (≥ 0.27 in
    /// the K-1 sweep, also where the channel never leaves a clean stretch).
    pub k4_spread: f64,
}

impl QamEvidence {
    /// The constellation is QAM-like: `E|y|⁴` from [`QAM_K4_MIN`] up to [`QAM_K4_MAX`], a
    /// QAM model fits better than QPSK, and the rings stay in every window (lower decile
    /// [`QAM_K4_LOW_MIN`], spread [`QAM_K4_SPREAD_MAX`]) unless the QAM model fits far better
    /// ([`QAM_LLR_STRONG`]).
    pub fn is_qam(&self) -> bool {
        (QAM_K4_MIN..=QAM_K4_MAX).contains(&self.k4)
            && self.llr > 0.0
            && (self.llr >= QAM_LLR_STRONG
                || (self.k4_low >= QAM_K4_LOW_MIN && self.k4_spread <= QAM_K4_SPREAD_MAX))
    }

    /// Not [`Self::is_qam`], but neither a constant modulus: a QAM model fits better than
    /// QPSK and the windows keep rings in their lower decile (≥ [`QAM_K4_LOW_MIN`], or ≥
    /// [`QAM_K4_MIN`] where the whole fragment's `E|y|⁴` is above [`QAM_K4_MAX`]: fades
    /// between the windows), only not the same rings in every window. A QAM through slow
    /// fading (two-path Rayleigh 0.2–0.3 Hz: lower decile 1.28–1.41, spread 0.22–0.40) and a
    /// QPSK through it (lower decile up to 1.26) both give this: PSK or QAM is open (K-4).
    pub fn is_ambiguous(&self) -> bool {
        let low_min = if self.k4 <= QAM_K4_MAX {
            QAM_K4_LOW_MIN
        } else {
            QAM_K4_MIN
        };
        !self.is_qam()
            && self.k4 >= QAM_K4_MIN
            && self.llr > 0.0
            && (low_min..=QAM_K4_MAX).contains(&self.k4_low)
    }
}

/// [`QamEvidence`] of the selection's time range for a carrier and Br (ISD corrector in AM
/// mode, [`QAM_EVIDENCE_SYMBOLS`] training symbols, a few Auto steps). Fails like
/// [`crate::isd::IsdSession::new`] (e.g. a fragment too short for the equalizer).
pub fn qam_evidence(
    sig: &Signal,
    sel: &Selection,
    carrier: f64,
    br: f64,
    progress: Progress<'_>,
) -> Result<QamEvidence, OpError> {
    use crate::isd::{IsdParams, IsdSession};
    use crate::phaseplane::{Constellation, ConstellationKind};
    let p = IsdParams {
        carrier,
        br,
        am: true,
        xn: false,
        improved: false,
        kind: ConstellationKind::Psk,
        n_ary: 4,
        training: QAM_EVIDENCE_SYMBOLS,
        ..IsdParams::default()
    };
    let mut s = IsdSession::new(sig, sel, &p, &stage(progress, 0.0, 0.5))?;
    s.auto(QAM_EVIDENCE_STEPS, &stage(progress, 0.5, 0.9))?;
    let y: Vec<(f64, f64)> = s
        .constellation(usize::MAX)
        .iter()
        .map(|v| (f64::from(v.re), f64::from(v.im)))
        .collect();
    let n = y.len().max(1) as f64;
    let pw = y.iter().map(|v| v.0 * v.0 + v.1 * v.1).sum::<f64>() / n;
    let k = if pw > 0.0 { 1.0 / pw.sqrt() } else { 1.0 };
    let y: Vec<(f64, f64)> = y.iter().map(|v| (v.0 * k, v.1 * k)).collect();
    let k4 = y
        .iter()
        .map(|v| (v.0 * v.0 + v.1 * v.1).powi(2))
        .sum::<f64>()
        / n;
    let (k4_low, k4_spread) = low_k4(&y);
    let points = |kind, m| -> Vec<(f64, f64)> {
        Constellation::new(kind, m)
            .points()
            .iter()
            .map(|p| (f64::from(p.re), f64::from(p.im)))
            .collect()
    };
    let psk4 = mixture_log_likelihood(&y, &points(ConstellationKind::Psk, 4));
    let qam = mixture_log_likelihood(&y, &points(ConstellationKind::Qam16, 16)).max(
        mixture_log_likelihood(&y, &points(ConstellationKind::Qam64, 64)),
    );
    if progress(1.0).is_break() {
        return Err(OpError::Cancelled);
    }
    Ok(QamEvidence {
        carrier,
        br,
        symbols: y.len(),
        k4,
        llr: qam - psk4,
        k4_low,
        k4_spread,
    })
}

/// [`QamEvidence::k4_low`] and [`QamEvidence::k4_spread`] of the unit-power symbols `y`
/// (time order).
fn low_k4(y: &[(f64, f64)]) -> (f64, f64) {
    let mut v: Vec<f64> = y
        .as_chunks::<QAM_WINDOW_SYMBOLS>()
        .0
        .iter()
        .map(|c| local_k4(c, QAM_LOCAL_SYMBOLS))
        .collect();
    if v.len() < QAM_MIN_WINDOWS {
        return (local_k4(y, QAM_LOCAL_SYMBOLS), 0.0);
    }
    v.sort_by(f64::total_cmp);
    // Interpolated quantile of the sorted windows.
    let q = |p: f64| {
        let x = p * (v.len() - 1) as f64;
        let (i, t) = (x.floor() as usize, x.fract());
        v[i] + t * (v[(i + 1).min(v.len() - 1)] - v[i])
    };
    let low = q(0.1);
    let spread = if v.len() >= QAM_SPREAD_MIN_WINDOWS {
        q(0.9) - low
    } else {
        0.0
    };
    (low, spread)
}

/// `E|y|⁴` of the symbols `y`, each normalised by the mean power of the `w` symbols around
/// it (a centred window, clipped at the ends; [`QamEvidence::k4_low`]). 0 when empty.
fn local_k4(y: &[(f64, f64)], w: usize) -> f64 {
    let n = y.len();
    if n == 0 {
        return 0.0;
    }
    let p: Vec<f64> = y.iter().map(|v| v.0 * v.0 + v.1 * v.1).collect();
    let mut cum = vec![0.0f64; n + 1];
    for (i, &v) in p.iter().enumerate() {
        cum[i + 1] = cum[i] + v;
    }
    let h = w.max(2) / 2;
    let mut acc = 0.0;
    let mut used = 0usize;
    for (i, &v) in p.iter().enumerate() {
        let a = i.saturating_sub(h);
        let b = (i + h).min(n);
        let m = (cum[b] - cum[a]) / (b - a) as f64;
        if m > 0.0 {
            acc += (v / m).powi(2);
            used += 1;
        }
    }
    if used == 0 { 0.0 } else { acc / used as f64 }
}

/// Mean log-likelihood per symbol of unit-power symbols `y` under equiprobable circular
/// Gaussian clusters of variance `σ²` around `points·√(1 − σ²)` (unit total power), maximized
/// over `σ²` ∈ [0.002, 0.6] (golden-section search on `ln σ²`).
fn mixture_log_likelihood(y: &[(f64, f64)], points: &[(f64, f64)]) -> f64 {
    if y.is_empty() || points.is_empty() {
        return f64::NEG_INFINITY;
    }
    let m = points.len() as f64;
    let ll = |ls2: f64| {
        let s2 = ls2.exp();
        let g = (1.0 - s2).max(0.05).sqrt();
        let norm = (m * std::f64::consts::PI * s2).ln();
        let sum: f64 = y
            .iter()
            .map(|&(vr, vi)| {
                // Log-sum-exp around the nearest point (no underflow at small σ²).
                let dist =
                    |&(pr, pi): &(f64, f64)| ((vr - g * pr).powi(2) + (vi - g * pi).powi(2)) / s2;
                let d0 = points.iter().map(dist).fold(f64::INFINITY, f64::min);
                let acc: f64 = points.iter().map(|p| (d0 - dist(p)).exp()).sum();
                acc.ln() - d0
            })
            .sum();
        sum / y.len() as f64 - norm
    };
    let (mut a, mut b) = (0.002f64.ln(), 0.6f64.ln());
    let r = (5f64.sqrt() - 1.0) / 2.0;
    let mut c = b - r * (b - a);
    let mut d = a + r * (b - a);
    let (mut fc, mut fd) = (ll(c), ll(d));
    for _ in 0..18 {
        if fc > fd {
            b = d;
            d = c;
            fd = fc;
            c = b - r * (b - a);
            fc = ll(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + r * (b - a);
            fd = ll(d);
        }
    }
    fc.max(fd).max(ll(0.002f64.ln())).max(ll(0.6f64.ln()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Unit-power points of a constellation with complex Gaussian noise of variance `s2`.
    fn noisy(kind: crate::phaseplane::ConstellationKind, m: u32, s2: f64) -> Vec<(f64, f64)> {
        let c = crate::phaseplane::Constellation::new(kind, m);
        let pts = c.points();
        let n = sa_gen::white_noise(4000, 1.0, true, 9);
        let noise = n.as_complex().unwrap();
        let p = noise.iter().map(|v| f64::from(v.norm_sqr())).sum::<f64>() / noise.len() as f64;
        let k = (s2 / p).sqrt();
        let g = (1.0 - s2).sqrt();
        (0..4000)
            .map(|i| {
                let a = pts[(i * 7 + i / 3) % pts.len()];
                let v = noise[i];
                (
                    g * f64::from(a.re) + k * f64::from(v.re),
                    g * f64::from(a.im) + k * f64::from(v.im),
                )
            })
            .collect()
    }

    /// Non-finite samples count as 0: one NaN no longer wipes out the suggestion.
    #[test]
    fn non_finite_samples_are_zeroed() {
        let p = sa_gen::ShapedParams {
            constellation: sa_gen::Constellation::Qpsk,
            pulse: sa_gen::Pulse::rrc(0.35),
            sample_rate: 8000.0,
            carrier: 1800.37,
            baud: 1200.0,
            len: 24_000,
            amp: 0.3,
            complex: false,
            seed: 3,
        };
        let mut x: Vec<f32> = match sa_gen::shaped(&p) {
            Samples::Real(x) => x.to_vec(),
            Samples::Complex(_) => unreachable!(),
        };
        let clean = Signal::new(Samples::Real(x.clone().into()), 8000.0, "t");
        assert!(finite_fragment(&clean, &Selection::default()).is_none());
        x[100] = f32::NAN;
        x[5000] = f32::INFINITY;
        x[20_000] = f32::NAN;
        let s = Signal::new(Samples::Real(x.into()), 8000.0, "t");
        // Only the selected range is scanned and copied: a NaN outside it needs no copy.
        let sel = Selection::default()
            .with_time(1000, 19_000)
            .with_freq(1000.0, 2600.0);
        assert!(finite_fragment(&s, &Selection::default().with_time(6000, 19_000)).is_none());
        let (c, csel, start) = finite_fragment(&s, &sel).unwrap();
        let Samples::Real(y) = &c.samples else {
            unreachable!()
        };
        assert_eq!((y.len(), start), (18_000, 1000));
        assert!(y.iter().all(|v| v.is_finite()) && y[4000] == 0.0);
        assert_eq!((csel.time, csel.freq), (None, sel.freq));
        let a = auto_with(&s, &sel, None, &sa_dsp::no_progress).unwrap();
        assert_eq!(a.n_ary, Some(4), "{a:?}");
        assert!((a.carrier.unwrap() - 1800.37).abs() < 0.1);
        // The analysed range is reported in the record's samples.
        let r = a.result.unwrap().range;
        assert!(r.0 >= 1000 && r.1 <= 19_000 && r.1 > r.0, "{r:?}");
        let b = auto_with(&s, &Selection::default(), None, &sa_dsp::no_progress).unwrap();
        assert_eq!(b.n_ary, Some(4), "{b:?}");
    }

    /// H-4 rule 3: a flat band (−1400…+1400 Hz around f₀, as 300–3100 Hz around 1700 Hz) with
    /// a hum comb 84 + k·100 Hz (k = 1…11, the lines 25 dB over the band's density) in its
    /// lower part. The plain centroid was pulled ≈ 700 Hz down by the comb; the median-filtered
    /// spectrum gives the band's own centre and width.
    #[test]
    fn occupied_band_ignores_a_hum_comb() {
        let (sr, n) = (8000.0, 1usize << 16);
        let fft_i = rustfft::FftPlanner::<f64>::new().plan_fft_inverse(n);
        let mut rng = 12345u64;
        let mut next = || {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((rng >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        // Random phases over the flat band.
        let mut spec: Vec<sa_dsp::fir::C64> = (0..n)
            .map(|k| {
                let f = if k < n / 2 {
                    k as f64
                } else {
                    k as f64 - n as f64
                } * sr
                    / n as f64;
                if f.abs() <= 1400.0 {
                    sa_dsp::fir::C64::from_polar(1.0, std::f64::consts::TAU * next())
                } else {
                    sa_dsp::fir::C64::new(0.0, 0.0)
                }
            })
            .collect();
        fft_i.process(&mut spec);
        let rms = (spec.iter().map(|v| v.norm_sqr()).sum::<f64>() / n as f64).sqrt();
        let density = rms * rms / 2800.0;
        // Lines 25 dB over the density in a 1 Hz bin.
        let amp = (density * 10f64.powf(2.5)).sqrt();
        let z: Vec<sa_core::Complex32> = spec
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let mut a = *v;
                for k in 1..=11 {
                    let f = 84.0 + 100.0 * f64::from(k) - 1700.0;
                    a += sa_dsp::spectral::phasor(i, f, sr) * amp;
                }
                sa_core::Complex32::new(a.re as f32, a.im as f32)
            })
            .collect();
        let plain = smoothed_inband(&z, sr, 2000.0).and_then(|s| centroid_of(&s));
        let robust = smoothed_inband_robust(&z.clone().into(), sr, 2000.0).unwrap();
        let c = centroid_of(&robust).unwrap();
        let w = occupied_width(&robust).unwrap();
        assert!(c.abs() < 60.0, "robust centre {c} (plain {plain:?})");
        assert!((2600.0..3000.0).contains(&w), "width {w}");
        // The plain centroid is pulled towards the comb (the reason for the robust one).
        assert!(
            plain.is_some_and(|p| p < c - 100.0),
            "plain {plain:?} robust {c}"
        );
    }

    /// The FSK tone pair: the two strongest tones, comparable and inside the band.
    #[test]
    fn fsk_tone_pair() {
        let t = |freq: f64, share: f64| PlainTone {
            freq,
            share,
            snr_db: 30.0,
            removed: true,
        };
        assert_eq!(
            fsk_tones(&[t(2901.0, 0.16), t(2101.0, 0.14)], 0.2, 2400.0),
            Some((2101.0, 2901.0))
        );
        // One tone, a weak second one, tones further apart than the band, or too close.
        assert_eq!(fsk_tones(&[t(2901.0, 0.16)], 0.2, 2400.0), None);
        assert_eq!(
            fsk_tones(&[t(2901.0, 0.5), t(2101.0, 0.02)], 0.2, 2400.0),
            None
        );
        assert_eq!(
            fsk_tones(&[t(2901.0, 0.16), t(301.0, 0.14)], 0.2, 2400.0),
            None
        );
        assert_eq!(
            fsk_tones(&[t(2901.0, 0.16), t(2900.5, 0.14)], 0.2, 2400.0),
            None
        );
    }

    /// Each Br candidate is checked on its own: its clock feature's centre if it has one,
    /// else the spectral centroid (a given Br without a clock feature of its own is not
    /// dropped because another Br has one).
    #[test]
    fn br_fits_each_candidate_on_its_own() {
        let plain = Plain {
            tones: Vec::new(),
            centre: Some(3000.0),
            width: None,
            psd: Vec::new(),
            power_band: None,
            bin: 1.0,
            env: None,
            width_z: 4000.0,
            tone_only: false,
            clock: vec![(2400.0, Some(2975.0)), (3300.0, None)],
            env_clock: Vec::new(),
            comb: false,
            fsk: None,
        };
        // Clock centre 2975: the carrier within 0.35·2400 = 840 Hz.
        assert!(br_fits(&plain, 2400.0, 3011.0, None));
        assert!(!br_fits(&plain, 2400.0, 1811.0, None));
        // The given Br 1800 has no clock feature of its own: the centroid 3000 within 0.15·Br
        // (it is not dropped because 2400 has a clock feature).
        assert!(br_fits(&plain, 1800.0, 3100.0, Some(1800.0)));
        assert!(!br_fits(&plain, 1800.0, 3400.0, Some(1800.0)));
        // An envelope line without a clock feature while 2400 has one: no symbol rate.
        assert!(!br_fits(&plain, 3300.0, 3011.0, None));
        assert!(!br_fits(&plain, 3300.0, 1811.0, Some(3300.0)));
        assert_eq!(
            evidence_brs(&plain, Some(1800.0), None, 3011.0),
            vec![1800.0, 2400.0]
        );
        // A sideline (Fc − Br/2) gets no candidate at all.
        assert!(evidence_brs(&plain, None, Some(3300.0), 1811.0).is_empty());
        // Without any clock feature every candidate uses the centroid.
        let flat = Plain {
            tones: Vec::new(),
            centre: Some(3000.0),
            width: None,
            psd: Vec::new(),
            power_band: None,
            bin: 1.0,
            env: None,
            width_z: 4000.0,
            tone_only: false,
            clock: vec![(2400.0, None), (3300.0, None)],
            env_clock: Vec::new(),
            comb: false,
            fsk: None,
        };
        assert!(br_fits(&flat, 3300.0, 3011.0, None));
        assert_eq!(
            evidence_brs(&flat, None, None, 3011.0),
            vec![2400.0, 3300.0]
        );
        let none = Plain {
            centre: None,
            clock: Vec::new(),
            env_clock: Vec::new(),
            ..plain
        };
        assert!(!br_fits(&none, 2400.0, 3011.0, Some(2400.0)));
    }

    /// [`local_k4`] / [`low_k4`]: a constant modulus is 1 under any slow gain; QAM-16's rings
    /// stay; a slowly faded constant modulus loses the fade that the global `E|y|⁴` sees, and
    /// rings that come and go leave the windows without them at the lower decile.
    #[test]
    fn local_and_low_k4_remove_a_fade_and_keep_rings() {
        let n = 4000;
        let fade = |i: usize| 0.2 + (std::f64::consts::TAU * i as f64 / 1500.0).sin().abs();
        let psk: Vec<(f64, f64)> = (0..n)
            .map(|i| {
                let a = fade(i);
                let ph =
                    std::f64::consts::FRAC_PI_2 * (i * 7 % 4) as f64 + 0.25 * std::f64::consts::PI;
                (a * ph.cos(), a * ph.sin())
            })
            .collect();
        let global = {
            let p = psk.iter().map(|v| v.0 * v.0 + v.1 * v.1).sum::<f64>() / n as f64;
            psk.iter()
                .map(|v| ((v.0 * v.0 + v.1 * v.1) / p).powi(2))
                .sum::<f64>()
                / n as f64
        };
        assert!(global > 1.3, "faded PSK global k4 {global}");
        let l = local_k4(&psk, QAM_LOCAL_SYMBOLS);
        assert!(l < 1.02, "faded PSK local k4 {l}");
        let q = noisy(crate::phaseplane::ConstellationKind::Qam16, 16, 0.002);
        let l = local_k4(&q, QAM_LOCAL_SYMBOLS);
        assert!(l > 1.25, "QAM-16 local k4 {l}");
        let (l, sp) = low_k4(&q);
        assert!(l > QAM_K4_LOW_MIN + 0.1, "QAM-16 low k4 {l}");
        assert!(sp < QAM_K4_SPREAD_MAX - 0.1, "QAM-16 k4 spread {sp}");
        let (l, _) = low_k4(&psk);
        assert!(l < 1.02, "faded PSK low k4 {l}");
        // A constant modulus whose ring structure (residual ISI) comes and goes: in the
        // first 3 of every 4 windows two rings, in the 4th none.
        let isi: Vec<(f64, f64)> = (0..n)
            .map(|i| {
                let ring = (i / QAM_WINDOW_SYMBOLS) % 4 != 3 && i % 2 == 0;
                let a = if ring { 2.0 } else { 1.0 };
                let ph = std::f64::consts::FRAC_PI_2 * (i * 7 % 4) as f64;
                (a * ph.cos(), a * ph.sin())
            })
            .collect();
        assert!(local_k4(&isi, QAM_LOCAL_SYMBOLS) > 1.2);
        let (l, sp) = low_k4(&isi);
        assert!(l < QAM_K4_LOW_MIN, "ISI that comes and goes: low k4 {l}");
        assert!(
            sp > QAM_K4_SPREAD_MAX,
            "ISI that comes and goes: k4 spread {sp}"
        );
        // 4–9 windows: the interpolated lower decile, no spread (it would be max − min).
        let (l, sp) = low_k4(&isi[..QAM_WINDOW_SYMBOLS * (QAM_SPREAD_MIN_WINDOWS - 1)]);
        assert_eq!(sp, 0.0);
        assert!(l < QAM_K4_LOW_MIN, "9 windows: low k4 {l}");
        // Fewer than QAM_MIN_WINDOWS windows: the whole fragment, no spread.
        let short = &q[..QAM_WINDOW_SYMBOLS * QAM_MIN_WINDOWS - 1];
        assert_eq!(low_k4(short), (local_k4(short, QAM_LOCAL_SYMBOLS), 0.0));
        assert_eq!(local_k4(&[], QAM_LOCAL_SYMBOLS), 0.0);
        assert_eq!(local_k4(&[(0.0, 0.0); 10], QAM_LOCAL_SYMBOLS), 0.0);
    }

    #[test]
    fn mixture_likelihood_prefers_the_true_constellation() {
        use crate::phaseplane::ConstellationKind as K;
        let pts = |kind, m| -> Vec<(f64, f64)> {
            crate::phaseplane::Constellation::new(kind, m)
                .points()
                .iter()
                .map(|p| (f64::from(p.re), f64::from(p.im)))
                .collect()
        };
        for s2 in [0.01, 0.05, 0.15] {
            let q = noisy(K::Psk, 4, s2);
            let a = mixture_log_likelihood(&q, &pts(K::Psk, 4));
            let b = mixture_log_likelihood(&q, &pts(K::Qam16, 16));
            assert!(a > b, "QPSK σ² {s2}: {a} vs QAM-16 {b}");
            let q = noisy(K::Qam16, 16, s2);
            let a = mixture_log_likelihood(&q, &pts(K::Psk, 4));
            let b = mixture_log_likelihood(&q, &pts(K::Qam16, 16));
            assert!(b > a, "QAM-16 σ² {s2}: {b} vs QPSK {a}");
        }
        assert_eq!(
            mixture_log_likelihood(&[], &pts(K::Psk, 4)),
            f64::NEG_INFINITY
        );
    }

    /// The QAM evidence (H-4 QAM hint): QPSK through the sa-gen `--multipath` channel (its
    /// X⁴ line share ≈ 0.06, below [`QAM_SHARE`]) equalizes to a constant modulus; QAM-16
    /// through the same channel keeps its rings.
    #[test]
    fn qam_evidence_tells_qpsk_through_multipath_from_qam16() {
        let a = 0.7f64;
        let ch = vec![
            (0.0, (1.0, 0.0)),
            (1.0, (0.4 * a.cos(), 0.4 * a.sin())),
            (2.0, (-0.2, 0.0)),
        ];
        let (sr, fc, br) = (11025.0, 1733.0, 1200.0);
        for (c, qam) in [
            (sa_gen::Constellation::Qpsk, false),
            (sa_gen::Constellation::Qam16, true),
        ] {
            let p = sa_gen::ShapedParams {
                constellation: c,
                pulse: sa_gen::Pulse::rrc(0.35),
                sample_rate: sr,
                carrier: fc,
                baud: br,
                len: 22_050,
                amp: 0.3,
                complex: false,
                seed: 4,
            };
            let x = sa_gen::shaped_with(
                &p,
                &sa_gen::ShapedExtra {
                    channel: ch.clone(),
                    ..sa_gen::ShapedExtra::default()
                },
            );
            let s = Signal::new(sa_gen::add_awgn(&x, 20.0, 5), sr, "t");
            let e = qam_evidence(&s, &Selection::default(), fc, br, &sa_dsp::no_progress).unwrap();
            assert_eq!(e.is_qam(), qam, "{c:?}: {e:?}");
            assert!(e.symbols >= 2000 && e.br == br && e.carrier == fc, "{e:?}");
        }
        // Too short for the equalizer: an error, not a guess.
        let p = sa_gen::ShapedParams {
            constellation: sa_gen::Constellation::Qam16,
            pulse: sa_gen::Pulse::rrc(0.35),
            sample_rate: sr,
            carrier: fc,
            baud: br,
            len: 600,
            amp: 0.3,
            complex: false,
            seed: 4,
        };
        let s = Signal::new(sa_gen::shaped(&p), sr, "t");
        assert!(qam_evidence(&s, &Selection::default(), fc, br, &sa_dsp::no_progress).is_err());
    }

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

    #[test]
    fn clock_multiples_and_folding() {
        let (br, sr) = (2400.0, [11025.0]);
        // The X² clock line at Br of an 8-PSK and its harmonics.
        assert_eq!(clock_multiple(2400.001, br, &sr, 0.1), Some((1, false)));
        assert_eq!(clock_multiple(4799.998, br, &sr, 0.1), Some((2, false)));
        // Folded at the sample rate: 11025 − 2·2400 = 6225, 11025 − 4·2400 = 1425.
        assert_eq!(clock_multiple(6225.002, br, &sr, 0.1), Some((2, true)));
        assert_eq!(clock_multiple(1425.0, br, &sr, 0.1), Some((4, true)));
        // A DC line folded at the sample rate (k = 0): X⁴ line 11024.996 Hz of a rect PSK-8.
        assert_eq!(clock_multiple(11024.996, br, &sr, 0.1), Some((0, true)));
        // … also folded at a second rate (the rate of z^N).
        assert_eq!(
            clock_multiple(15000.0, br, &[11025.0, 15000.0], 0.1),
            Some((0, true))
        );
        assert_eq!(clock_multiple(15000.0, br, &sr, 0.1), None);
        // Folded harmonics only up to MAX_FOLDED_K: 8000 − 8·1200 = −1600, 13·1200 − 8000.
        assert_eq!(
            clock_multiple(1600.0, 1200.0, &[8000.0], 0.1),
            Some((8, true))
        );
        assert_eq!(clock_multiple(7600.0, 1200.0, &[8000.0], 0.1), None);
        assert_eq!(
            clock_multiple(9200.0, 1200.0, &[8000.0], 0.1),
            Some((1, true))
        );
        // The BPSK carrier line 2·1800 = 3600 is no clock line; the tolerance grows with k
        // (CLOCK_TOL_REL·k·Br) but a line 3.5 Hz from 6·1200 is not one (QPSK at 1799.13 Hz).
        assert_eq!(clock_multiple(3600.0, br, &sr, 0.1), None);
        assert_eq!(clock_multiple(7196.5, 1200.0, &[8000.0], 0.1), None);
        assert_eq!(clock_multiple(7200.5, 1200.0, &[], 0.1), Some((6, false)));
        // Boundary of the relative tolerance: 1e-4·6·1200 = 0.72 Hz.
        assert_eq!(clock_multiple(7200.7, 1200.0, &[], 0.1), Some((6, false)));
        assert_eq!(clock_multiple(7200.75, 1200.0, &[], 0.1), None);
        // k = 0 unfolded (DC) is not a clock line; nonsense Br gives None.
        assert_eq!(clock_multiple(0.2, br, &sr, 0.5), None);
        // A DC line is not tested even when the rate is a multiple of Br (complex QPSK at
        // 0 Hz, 2400 Bd, 9600 Hz: 9600 − 4·2400 = 0).
        assert_eq!(clock_multiple(-0.0004, 2400.0, &[9600.0], 0.1), None);
        assert_eq!(clock_multiple(2400.0, 0.0, &sr, 0.1), None);
        assert_eq!(clock_multiple(2400.0, f64::NAN, &sr, 0.1), None);
    }

    /// Boundaries of the H-4 rule constants.
    #[test]
    fn rule_constant_boundaries() {
        // Carrier share: a clock line holds less than CARRIER_SHARE.
        assert!(may_be_clock_line(0.149));
        assert!(!may_be_clock_line(CARRIER_SHARE));
        // Centre: ≤ 0.2·Br/N.
        assert!(is_centred(Some(CENTRE_BR_N)));
        assert!(!is_centred(Some(CENTRE_BR_N + 1e-9)));
        assert!(!is_centred(None));
        // Rule 1 waiver.
        let d = |x: f64| Some(x);
        assert!(clock_line_kept(false, Confirm::Clear, false, d(0.4)));
        assert!(!clock_line_kept(false, Confirm::Clear, false, d(0.41)));
        assert!(clock_line_kept(true, Confirm::Clear, false, d(0.2)));
        assert!(!clock_line_kept(true, Confirm::Clear, false, d(0.21)));
        assert!(clock_line_kept(false, Confirm::Present, false, d(0.2)));
        assert!(!clock_line_kept(false, Confirm::Present, false, d(0.21)));
        assert!(!clock_line_kept(true, Confirm::Present, true, d(0.0)));
        // Without X^{2N}'s line: only a dominant, centred, unfolded line.
        assert!(!clock_line_kept(false, Confirm::Unavailable, false, d(0.0)));
        assert!(!clock_line_kept(false, Confirm::Absent, false, d(0.0)));
        assert!(clock_line_kept(false, Confirm::Absent, true, d(0.2)));
        assert!(!clock_line_kept(false, Confirm::Absent, true, d(0.21)));
        assert!(clock_line_kept(false, Confirm::Unavailable, true, d(0.0)));
        assert!(!clock_line_kept(true, Confirm::Absent, true, d(0.0)));
        assert!(!clock_line_kept(false, Confirm::Clear, true, None));
        // Rule 3 tolerance.
        let near = |x: Option<f64>, y: f64| x.is_some_and(|x| (x - y).abs() < 1e-9);
        let (br, occ) = (Some(2400.0), Some(3000.0));
        assert!(near(
            band_tol(br, true, true, occ),
            AUTO_CENTRE_TOL_BR * 2400.0
        ));
        assert!(near(band_tol(br, true, false, occ), 1200.0));
        // Measured Br: max(0.5·Br, 0.15·occupied).
        assert!(near(band_tol(br, false, false, occ), 1200.0));
        assert!(near(band_tol(Some(600.0), false, false, occ), 450.0));
        assert!(near(band_tol(None, false, false, occ), 750.0));
        assert_eq!(band_tol(None, false, false, None), None);
        // Rule 4 window: 0.45·Br clamped to 0.2…0.4 of the occupied width.
        assert!(near(comb_window(Some(2400.0), Some(3000.0)), 1080.0));
        assert!(near(comb_window(Some(4000.0), Some(3000.0)), 1200.0));
        assert!(near(comb_window(Some(1000.0), Some(3000.0)), 600.0));
        assert!(near(comb_window(Some(1000.0), None), 450.0));
        assert!(near(comb_window(None, Some(3000.0)), 600.0));
        assert_eq!(comb_window(None, None), None);
        // Sidelines: both ≥ 5 dB, ≤ 10 dB apart.
        assert!(sidelines_balanced(5.0, 15.0));
        assert!(!sidelines_balanced(4.9, 10.0));
        assert!(!sidelines_balanced(5.0, 15.1));
    }

    #[test]
    fn occupied_width_of_a_hump() {
        // 10 dB hump from −1000 to 1000 Hz over a floor 30 dB down.
        let s: Vec<(f64, f64)> = (-200..=200)
            .map(|k| {
                let f = f64::from(k) * 10.0;
                (f, if f.abs() <= 1000.0 { 0.0 } else { -30.0 })
            })
            .collect();
        assert_eq!(occupied_width(&s), Some(2000.0));
        assert_eq!(occupied_width(&[(5.0, 0.0)]), None);
        assert_eq!(occupied_width(&[]), None);
    }

    #[test]
    fn remove_tones_leaves_the_modulation() {
        // QPSK + a tone of comparable power at an off-bin frequency: after the subtraction the
        // tone's line share is gone and the QPSK power is kept.
        let (sr, f) = (8000.0, 437.123);
        let mut z = qpsk_bb(150.0, 1200.0, sr, false);
        let p0: f64 = z.iter().map(|v| f64::from(v.norm_sqr())).sum::<f64>();
        for (i, v) in z.iter_mut().enumerate() {
            let t = sa_dsp::spectral::phasor(i, f, sr) * 0.25;
            v.re += t.re as f32;
            v.im += t.im as f32;
        }
        let share = |z: &[sa_core::Complex32]| line_share(&z.to_vec().into(), sr, f);
        assert!(share(&z) > 0.3, "{}", share(&z));
        remove_tones(&mut z, sr, &[f]);
        assert!(share(&z) < 1e-4, "{}", share(&z));
        let p1: f64 = z.iter().map(|v| f64::from(v.norm_sqr())).sum::<f64>();
        assert!((p1 / p0 - 1.0).abs() < 0.02, "{p0} {p1}");
        // Nothing to remove, nothing changes; an empty signal is fine.
        let before = z.clone();
        remove_tones(&mut z, sr, &[]);
        assert_eq!(z, before);
        remove_tones(&mut [], sr, &[f]);
    }

    #[test]
    fn confidence_levels() {
        let ev = |balanced, centred, confirmed, top, several| {
            Evidence {
                balanced,
                centred,
                confirmed,
                top,
                several,
            }
            .confidence()
        };
        assert_eq!(ev(true, true, true, true, false), Confidence::High);
        // A line that is not the order's top (strongest or dominant), one of several
        // comparable lines, or not confirmed at X^{2N} is at most Medium.
        assert_eq!(ev(true, true, true, false, false), Confidence::Medium);
        assert_eq!(ev(true, true, true, true, true), Confidence::Medium);
        assert_eq!(ev(true, true, false, true, false), Confidence::Medium);
        assert_eq!(ev(false, true, true, true, false), Confidence::Medium);
        assert_eq!(ev(true, false, true, true, false), Confidence::Medium);
        assert_eq!(ev(false, false, true, true, false), Confidence::Low);
        assert_eq!(Confidence::High.label(), "high");
        assert!(Confidence::High > Confidence::Low);
    }

    #[test]
    fn rejection_text() {
        let r = Rejection {
            n: 2,
            freq_n: 2400.0,
            carrier: 1200.0,
            reason: RejectReason::ClockLine {
                k: 1,
                br: 2400.0,
                folded: false,
            },
        };
        assert_eq!(
            r.to_string(),
            "X^2: line 2400.000 Hz (Fc 1200.000 Hz) rejected: clock line 1·Br (Br 2400.000)"
        );
        let t = RejectReason::Tone { tone: 1597.0 }.to_string();
        assert!(t.contains("1597.000") && t.contains("tone"), "{t}");
    }

    fn line_at(n: u32, carrier: f64, snr_db: f64) -> HarmonicLine {
        HarmonicLine {
            freq_n: carrier * f64::from(n),
            carrier,
            uncertainty: 0.1,
            snr_db,
            share: 0.005,
            ok: true,
            clear: false,
        }
    }

    /// The rule of [`coincident_lines`] on the lines of an HF QAM-32 burst (0.46 s, bin
    /// 2.17 Hz): X^6, X^8 and X^12 agree within 1.1 Hz; the multiples of 4 make the QAM
    /// pattern, X^6 is reported as not fitting. Tones, X² + X³ (a carrier), weak lines,
    /// lines outside the band and lines further apart than the tolerance give none.
    #[test]
    fn coincident_lines_rule() {
        let bin = 2.17;
        let hf = [
            (2, line_at(2, -8525.6, 8.1), bin),
            (6, line_at(6, -433.83, 13.9), bin),
            (8, line_at(8, -432.76, 12.3), bin),
            (12, line_at(12, -433.81, 14.8), bin),
            (16, line_at(16, -434.33, 3.9), bin),
        ];
        let a = coincident_lines(&hf, Some((-7000.0, 6000.0)), &[], 1.0).unwrap();
        assert_eq!(a.orders, vec![6, 8, 12]);
        assert_eq!(a.fitting, vec![8, 12]);
        assert!(a.qam && a.n_ary == 4 && a.reference == 12, "{a:?}");
        assert!((a.carrier + 433.5).abs() < 0.3, "{a:?}");
        assert_eq!(a.label(), "X^8/X^12");
        // Outside the occupied band, at a tone of the plain spectrum: none.
        assert!(coincident_lines(&hf, Some((0.0, 6000.0)), &[], 1.0).is_none());
        assert!(coincident_lines(&hf, None, &[-433.7], 1.0).is_none());
        // Further apart than 3 bins/N each: none.
        let far = [
            (8, line_at(8, -432.0, 12.3), bin),
            (12, line_at(12, -433.81, 14.8), bin),
        ];
        assert!(coincident_lines(&far, None, &[], 1.0).is_none());
        // Every power with a line at one carrier (X² and X³ too): a tone, none.
        let tone: Vec<_> = [2, 3, 4, 6, 8]
            .iter()
            .map(|&n| (n, line_at(n, 1000.0, 20.0), bin))
            .collect();
        assert!(coincident_lines(&tone, None, &[], 1.0).is_none());
        // PSK-6: X^6 and X^12 agree (6 has its own line); X^4 and X^6 do not (gcd 2 without
        // an X² line).
        let psk6 = [
            (6, line_at(6, 500.0, 12.0), bin),
            (12, line_at(12, 500.05, 12.0), bin),
        ];
        let a = coincident_lines(&psk6, None, &[], 1.0).unwrap();
        assert!(!a.qam && a.n_ary == 6, "{a:?}");
        let odd = [
            (4, line_at(4, 500.0, 12.0), bin),
            (6, line_at(6, 500.05, 12.0), bin),
        ];
        assert!(coincident_lines(&odd, None, &[], 1.0).is_none());
        // PSK-g wins over the QAM pattern when g has its own line: a weak PSK-8 (X^8/X^16)
        // and a BPSK (X²/X⁴/X⁸) are no QAM; QAM needs X⁴ or X^12 (X^8/X^16 alone: PSK-8).
        let at = |orders: &[u32]| -> Vec<OrderLine> {
            orders
                .iter()
                .map(|&n| (n, line_at(n, 500.0 + 0.01 * f64::from(n), 12.0), bin))
                .collect()
        };
        let a = coincident_lines(&at(&[8, 16]), None, &[], 1.0).unwrap();
        assert!(!a.qam && a.n_ary == 8, "{a:?}");
        let a = coincident_lines(&at(&[2, 4, 8]), None, &[], 1.0).unwrap();
        assert!(!a.qam && a.n_ary == 2, "{a:?}");
        let a = coincident_lines(&at(&[4, 8, 16]), None, &[], 1.0).unwrap();
        assert!(
            a.qam && a.n_ary == 4 && a.fitting == vec![4, 8, 16],
            "{a:?}"
        );
        let a = coincident_lines(&at(&[8, 12, 16]), None, &[], 1.0).unwrap();
        assert!(
            a.qam && a.n_ary == 4 && a.fitting == vec![8, 12, 16],
            "{a:?}"
        );
        assert!(coincident_lines(&at(&[6, 8, 16]), None, &[], 1.0).is_none());
        // An odd g needs three orders: X³/X⁶ alone (an FSK tone) is none, X³/X⁶/X^12 PSK-3.
        assert!(coincident_lines(&at(&[3, 6]), None, &[], 1.0).is_none());
        // g = 2 needs three orders too (an h = 1 FSK tone gave X²/X⁴ and X²/X⁶), and the QAM
        // pattern no X³ line (an 8-FSK inner tone: X³/X⁴/X⁶/X⁸); X⁶ beside it is allowed.
        assert!(coincident_lines(&at(&[2, 4]), None, &[], 1.0).is_none());
        assert!(coincident_lines(&at(&[2, 6]), None, &[], 1.0).is_none());
        assert!(coincident_lines(&at(&[3, 4, 6, 8]), None, &[], 1.0).is_none());
        let a = coincident_lines(&at(&[4, 6, 8]), None, &[], 1.0).unwrap();
        assert!(a.qam && a.fitting == vec![4, 8], "{a:?}");
        let a = coincident_lines(&at(&[3, 6, 12]), None, &[], 1.0).unwrap();
        assert!(!a.qam && a.n_ary == 3, "{a:?}");
        // Lines below AGREE_MIN_SNR_DB or not measured (status not Ok) do not count.
        let weak = [
            (8, line_at(8, 500.0, 8.0), bin),
            (12, line_at(12, 500.0, 14.0), bin),
        ];
        assert!(coincident_lines(&weak, None, &[], 1.0).is_none());
        let mut l = line_at(8, 500.0, 14.0);
        l.ok = false;
        let bad = [(8, l, bin), (12, line_at(12, 500.0, 14.0), bin)];
        assert!(coincident_lines(&bad, None, &[], 1.0).is_none());
    }

    /// H-4: a short QAM-32 burst (4000 symbols, RRC 0.35) has no clear line at any order
    /// (X⁴ of cross QAM-32 is very weak), but its X^4 / X^8 / X^16 lines agree: n-Ary 4 with
    /// a QAM note, the carrier within a few Hz, confidence low.
    #[test]
    fn coincident_lines_suggest_qam_for_a_short_qam32_burst() {
        let sr = 8000.0;
        for seed in [1u64, 2] {
            let x = sa_gen::shaped(&sa_gen::ShapedParams {
                constellation: sa_gen::Constellation::Qam32,
                pulse: sa_gen::Pulse::rrc(0.35),
                sample_rate: sr,
                carrier: 1133.0,
                baud: 1200.0,
                len: 26_667,
                amp: 0.3,
                complex: true,
                seed,
            });
            let s = Signal::new(sa_gen::add_awgn(&x, 20.0, seed + 10), sr, "q32");
            let a = auto(&s, &Selection::default(), &sa_dsp::no_progress).unwrap();
            println!(
                "seed {seed}: {} | {:?} | {:?}",
                a.verdict(),
                a.agreement,
                a.qam_evidence
            );
            let g = a.agreement.as_ref().expect("coincident lines");
            assert!(g.qam && g.fitting.len() >= 2, "{g:?}");
            assert_eq!(a.n_ary, Some(4));
            assert_eq!(a.confidence, Some(Confidence::Low));
            assert!((a.carrier.unwrap() - 1133.0).abs() < 3.0, "{:?}", a.carrier);
            assert!(a.verdict().contains("lines agree"), "{}", a.verdict());
            assert!(
                a.reasons()
                    .iter()
                    .any(|r| r.contains("agree on the carrier"))
            );
        }
    }

    /// Coincident lines need a signal: noise and FSK (whose powers have lines at the tones and
    /// their combinations) give no agreement.
    #[test]
    fn no_coincident_lines_on_noise_or_fsk() {
        use rayon::prelude::*;
        let sr = 8000.0;
        (1..=6u64).into_par_iter().for_each(|seed| {
            let s = Signal::new(sa_gen::white_noise(26_667, 0.1, true, seed), sr, "n");
            let a = auto(&s, &Selection::default(), &sa_dsp::no_progress).unwrap();
            assert!(
                a.agreement.is_none(),
                "noise seed {seed}: {:?}",
                a.agreement
            );
            assert_eq!(a.n_ary, None, "noise seed {seed}: {}", a.verdict());
        });
        [(2u32, 400.0, 1u64), (2, 170.0, 2), (4, 200.0, 3)]
            .into_par_iter()
            .for_each(|(levels, shift, seed)| {
                let x = sa_gen::fsk(&sa_gen::FskParams {
                    sample_rate: sr,
                    carrier: 1500.0,
                    shift,
                    levels,
                    baud: 100.0,
                    len: 26_667,
                    amp: 0.3,
                    complex: true,
                    seed,
                });
                let s = Signal::new(sa_gen::add_awgn(&x, 15.0, seed + 20), sr, "fsk");
                let a = auto(&s, &Selection::default(), &sa_dsp::no_progress).unwrap();
                assert!(a.agreement.is_none(), "FSK-{levels}: {:?}", a.agreement);
            });
        // 8-FSK at 8 dB: the case whose X³/X⁶ lines agreed on a tone 200 Hz off the centre
        // (75 Bd, 400 Hz shift, carrier 1297 Hz, seed 29 / noise 49) and a seed sweep.
        // Also narrow 8-FSK (h = 1) whose tones agreed: 31.25 Bd / 31.25 Hz in 4000 samples
        // (X³/X⁴/X⁶/X⁸ on an inner tone), 125 Bd / 125 Hz (X²/X⁶), both at 12 dB.
        // (fc, shift, Br, seed, noise seed, len, SNR)
        let mut cases = vec![
            (1297.0, 400.0, 75.0, 29u64, 49u64, 26_667usize, 8.0),
            (1300.0, 31.25, 31.25, 1000, 2000, 4000, 12.0),
            (1577.2, 125.0, 125.0, 1084, 2084, 26_667, 12.0),
        ];
        // Seeds 0…5: each shift × Br once; seeds 6…11 (the second pass of the former 12-seed
        // sweep) are `tests/slow_h4q_rule6.rs::fsk8_8db_seed_sweep_no_agreement`.
        for seed in 0..6u64 {
            let shift = [400.0, 250.0, 170.0][seed as usize % 3];
            let baud = [75.0, 50.0][(seed / 3) as usize % 2];
            cases.push((
                1500.0 - 7.0 * seed as f64,
                shift,
                baud,
                300 + seed,
                400 + seed,
                26_667,
                8.0,
            ));
        }
        let bad: Vec<String> = cases
            .par_iter()
            .filter_map(|&(fc, shift, baud, seed, nseed, len, snr)| {
                let x = sa_gen::fsk(&sa_gen::FskParams {
                    sample_rate: sr,
                    carrier: fc,
                    shift,
                    levels: 8,
                    baud,
                    len,
                    amp: 0.3,
                    complex: true,
                    seed,
                });
                let s = Signal::new(sa_gen::add_awgn(&x, snr, nseed), sr, "fsk8");
                let a = auto(&s, &Selection::default(), &sa_dsp::no_progress).unwrap();
                a.agreement.as_ref().map(|g| {
                    format!(
                        "FSK-8 {fc} Hz {shift} Hz {baud} Bd seed {seed}: {g:?} | {}",
                        a.verdict()
                    )
                })
            })
            .collect();
        assert!(bad.is_empty(), "{}", bad.join("\n"));
    }
}
