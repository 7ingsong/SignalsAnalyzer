//! Measurements on a document's V/H selection (G-4), shared by the app and `sa-cli`:
//! Measurement of Freq (C-3), the averaged spectrum (SP-1/SP-2) and ADP — automatic
//! definition of the symbol rate Br (B-2).
//!
//! # ADP algorithm (B-2)
//! SA does not document its ADP; this one combines three clock detectors:
//!
//! 1. The V fragment (or the whole record, at most [`MAX_ADP_SAMPLES`]) is turned into the
//!    analytic signal `z` of the H band (or the whole band).
//! 2. **Runs.** A *run* computes on one analytic signal the T-6 envelope, the T-7 MFSK clock
//!    and (optionally) the X² line pair, finds their lines, resolves harmonic families, merges
//!    and refines them (steps 3–6). The first run uses the original `z`. Strong stationary
//!    carriers (≥ 10 % of the power before any removal, ≥ 30 dB in their bin) are also
//!    looked for ([`sa_dsp::detect::remove_carriers`]):
//!    * **one** such line is a pilot tone, which beats with the signal and swamps the
//!      envelope's clock line: a second run on the cleaned signal is made and its candidates
//!      are added (a candidate within 0.1 % of an original one is merged);
//!    * **two or more** are the modulation's own tone lines (integer-index FSK/MFSK): the
//!      cleaned signal would beat at the tone spacing and its multiples, so it is *not* used,
//!      and any Br commensurate with their spacing gets at most [`TONE_GRID_CONFIDENCE`] (the
//!      line structure of such signals cannot tell Br from multiples of the tone grid).
//!
//!    The grid of that cap is built from *every* significant stationary line (status Ok,
//!    ≥ 30 dB in its bin, up to [`MAX_TONE_LINES`], [`sa_dsp::detect::significant_lines`])
//!    whatever its share of the power — the 10 % rule only decides what is removed — so two
//!    plain tones of very different levels cannot make their beat a confident Br.
//!
//!    X² runs only on a signal without tone lines (with them it gives the doubled tone
//!    spacing).
//! 3. **Lines.** For each detector output a search spectrum with the full resolution of the
//!    fragment (one Blackman-Harris segment, ×2 zero-padding; Welch with 2²⁰-sample segments
//!    beyond) is computed. Lines are peaks whose prominence over the side medians
//!    ([`sa_dsp::spectrum::PowerSpectrum::prominence`]) reaches
//!    [`line_threshold_db`]`(K) + `[`MULTI_DETECTOR_DB`] for the `K` independent bins of the
//!    search range (`min_br` = 10 symbols per fragment by default, `max_br` = the H
//!    bandwidth). Measured false-alarm rate on noise only: 0 of 200 records (40 000 samples,
//!    real and I/Q) produced any candidate.
//! 4. **Score and families.** A line scores its prominence plus half the prominence at `2f`
//!    and `3f`; a T-7 line without a line at `2f` loses 3 dB. A line `f` is replaced by the
//!    lowest `g = f/d` (d ≤ [`MAX_FAMILY_DIVISOR`]) that is a local maximum (≥ 6 dB) no more
//!    than 8 dB below `f` and whose intermediate harmonics (members of the comb `k·g`, k ≤ 16,
//!    that are not multiples of `f`) are on average within 6 dB of `f`'s own comb — so a comb
//!    at `k·Br` (MFSK, FSK with Br far below its shift) gives Br, while a clock line with
//!    noise between its harmonics stays. The descent is repeated from the new line until it
//!    stops, so harmonics above `MAX_FAMILY_DIVISOR·Br` also reach Br (375 → 46.875 →
//!    15.625 Bd for MFSK-16 at 15.625 Bd). After the merge, a lower candidate that the best
//!    one is an integer multiple of wins if it scores within
//!    [`FUNDAMENTAL_PREFERENCE_DB`] of it.
//! 5. **X² line pair** (continuous-phase signals whose T-6/T-7 lines are weak, GMSK with small
//!    B·T): squaring the complex envelope doubles the modulation index, so MSK/GMSK show two
//!    discrete lines spaced exactly Br (§13.7). Accepted only if exactly two comparable lines
//!    (within 6 dB) dominate `z²` — the third at least 10 dB less prominent, peaks 40 dB below
//!    the strongest ignored. Br is the spacing of the two refined lines.
//! 6. **Merge.** Both detectors' lines are merged (agreement +3 dB). A T-7 line of comparable
//!    strength (within 8 dB) that is a sub-multiple of an envelope line wins over it (FSK
//!    envelopes beat at multiples of Br); an X² pair at Br wins over a line at Br/2 (the
//!    envelope of MSK/GMSK shows Br/2). The top candidates are refined with Measurement of
//!    Freq ([`sa_dsp::measure::line`]) on their detector's output (±3 bins).
//! 7. **Confidence** (0…1) = `s_snr · s_sym · s_u · (½ + ½·s_margin)`:
//!    `s_snr = clamp((SNR − 6 dB)/20 dB)` of the refined line; `s_sym = clamp(N_sym/200)` with
//!    `N_sym = Br·T`; `s_u = clamp(10⁻⁴·Br/u)` (uncertainty above the 0.01 % target of B-5);
//!    `s_margin = clamp(margin/10 dB)` where the margin is the score gap to the strongest
//!    competitor — an unrelated line *or* a lower line that Br is a multiple of (a different
//!    fundamental); harmonics `k·Br` are consistent and do not compete. If the top lines form a
//!    comb on a grid `g` with Br a multiple of `g`, the margin is 0. Heuristic: ADP is not
//!    guaranteed to be right, the UI always allows manual entry and asks for confirmation
//!    below 0.5.

use sa_core::{Samples, Selection, Signal, SignalKind};
use sa_dsp::measure::{self, LineMeasurement};
use sa_dsp::progress::{Progress, stage};
use sa_dsp::spectrum::{self, Averaging, PowerSpectrum, SpectrumError, WelchParams};
use sa_dsp::{WindowKind, detect, pointwise};
use serde::Serialize;

use crate::ops::OpError;

/// Longest fragment ADP analyses (the first part of a longer selection is used).
pub const MAX_ADP_SAMPLES: usize = 1 << 23;
/// Detection threshold of a clock line (prominence over the side medians, dB) in a search
/// range of `k` independent bins: the largest of K noise bins (exponential power) exceeds its
/// median by `10·log10(ln K / ln 2)` dB on average; 2.5 dB more keeps false lines at ≈ 1 %.
pub fn line_threshold_db(k: f64) -> f64 {
    10.0 * (k.max(2.0).ln() / std::f64::consts::LN_2).log10() + 2.5
}

/// Symbols in the fragment below which ADP's confidence is reduced proportionally.
pub const FULL_CONFIDENCE_SYMBOLS: f64 = 200.0;

/// V interval of the selection clamped to the signal, or the whole signal.
pub fn selection_range(sig: &Signal, sel: &Selection) -> (usize, usize) {
    sel.time_clamped(sig.info.len).unwrap_or((0, sig.info.len))
}

/// Frequency range of a signal: `[0, sr/2]` (real) or `[−sr/2, sr/2]` (complex).
pub fn full_band(sig: &Signal) -> (f64, f64) {
    let h = sig.info.sample_rate / 2.0;
    match sig.info.kind {
        SignalKind::Real => (0.0, h),
        SignalKind::Complex => (-h, h),
    }
}

/// H band of the selection clamped to the signal's range, `None` if not set; error if empty.
pub fn selection_band(sig: &Signal, sel: &Selection) -> Result<Option<(f64, f64)>, String> {
    let Some((a, b)) = sel.freq else {
        return Ok(None);
    };
    let (min, max) = full_band(sig);
    let (lo, hi) = (a.min(b).clamp(min, max), a.max(b).clamp(min, max));
    if lo.is_nan() || hi.is_nan() || hi <= lo {
        return Err("the H band is empty".into());
    }
    Ok(Some((lo, hi)))
}

fn check_sr(sig: &Signal) -> Result<f64, OpError> {
    let sr = sig.info.sample_rate;
    if sr.is_finite() && sr > 0.0 {
        Ok(sr)
    } else {
        Err(OpError::Invalid(
            "the signal has no valid sample rate".into(),
        ))
    }
}

/// Result of [`measure_freq`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct FreqMeasurement {
    /// The measured line.
    #[serde(serialize_with = "ser_line")]
    pub line: LineMeasurement,
    /// Band searched (Hz).
    pub band: (f64, f64),
    /// Samples analysed `[start, end)` of the document.
    pub range: (usize, usize),
}

fn ser_line<S: serde::Serializer>(l: &LineMeasurement, s: S) -> Result<S::Ok, S::Error> {
    use serde::ser::SerializeStruct;
    let mut st = s.serialize_struct("LineMeasurement", 10)?;
    st.serialize_field("freq", &l.freq)?;
    st.serialize_field("amp", &l.amp)?;
    st.serialize_field("snr_db", &l.snr_db)?;
    st.serialize_field("noise_bw_hz", &l.noise_bw_hz)?;
    st.serialize_field("uncertainty_hz", &l.uncertainty_hz)?;
    st.serialize_field("samples_used", &l.samples_used)?;
    st.serialize_field("decimation", &l.decimation)?;
    st.serialize_field("duration_s", &l.duration_s)?;
    st.serialize_field("status", &format!("{:?}", l.status))?;
    st.serialize_field("window", &format!("{:?}", l.window))?;
    st.end()
}

/// C-3 Measurement of Freq of the strongest line inside the H band (whole band without H
/// markers) over the V fragment (whole record without V markers). Target accuracy ≤ 0.01 Hz
/// on clean tones of ≥ 1 s (SA: 0.1 Hz); see [`sa_dsp::measure::line`].
pub fn measure_freq(
    sig: &Signal,
    sel: &Selection,
    progress: Progress<'_>,
) -> Result<FreqMeasurement, OpError> {
    let sr = check_sr(sig)?;
    let range = selection_range(sig, sel);
    if range.1 - range.0 < 16 {
        return Err(OpError::Invalid("the fragment is too short".into()));
    }
    let band = selection_band(sig, sel)
        .map_err(OpError::Invalid)?
        .unwrap_or_else(|| full_band(sig));
    let line = measure::line(&sig.samples, range, sr, band, progress)?
        .ok_or_else(|| OpError::Invalid("no spectral line in the band".into()))?;
    Ok(FreqMeasurement { line, band, range })
}

/// SP-1 averaged spectrum of the V fragment (whole record without V markers). The H markers
/// do not restrict the computation (the window zooms to them).
pub fn spectrum(
    sig: &Signal,
    sel: &Selection,
    params: &WelchParams,
    progress: Progress<'_>,
) -> Result<PowerSpectrum, OpError> {
    let sr = check_sr(sig)?;
    let range = selection_range(sig, sel);
    spectrum::welch(&sig.samples, range, sr, params, progress).map_err(|e| match e {
        SpectrumError::Cancelled => OpError::Cancelled,
        SpectrumError::Invalid(m) => OpError::Invalid(m),
    })
}

/// Common nominal symbol rates (Bd), for the Correct Br suggestion (C-4).
pub const STANDARD_BR: [f64; 20] = [
    45.45, 50.0, 75.0, 100.0, 110.0, 150.0, 200.0, 300.0, 600.0, 1200.0, 1800.0, 2400.0, 3200.0,
    3600.0, 4800.0, 7200.0, 8000.0, 9600.0, 16000.0, 19200.0,
];

/// The standard rate nearest to `br` (in ratio), e.g. 2373 → 2400.
pub fn nearest_standard_br(br: f64) -> f64 {
    STANDARD_BR
        .iter()
        .copied()
        .min_by(|a, b| (br / a).ln().abs().total_cmp(&(br / b).ln().abs()))
        .unwrap_or(br)
}

/// Which clock detector produced an ADP candidate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum Detector {
    /// T-6 envelope.
    Envelope,
    /// T-7 MFSK clock.
    MfskClock,
    /// Spacing of the two lines of the squared complex envelope (MSK/GMSK, §13.7).
    Square,
}

impl Detector {
    /// UI name.
    pub fn name(self) -> &'static str {
        match self {
            Detector::Envelope => "Envelope",
            Detector::MfskClock => "MFSK clock",
            Detector::Square => "X² line pair",
        }
    }
}

/// A candidate symbol rate.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct BrCandidate {
    /// Symbol rate in Bd (refined for the top candidates).
    pub br: f64,
    /// Score in dB (prominence + harmonic support).
    pub score_db: f64,
    /// Prominence of the line over the local floor of the search spectrum, dB.
    pub prominence_db: f64,
    /// SNR of the refined line, dB (`None` if not refined).
    pub snr_db: Option<f64>,
    /// Uncertainty of `br` in Bd (`None` if not refined).
    pub uncertainty: Option<f64>,
    /// Detector with the strongest evidence.
    pub detector: Detector,
    /// Found by both detectors.
    pub both: bool,
}

/// Parameters of [`adp`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct AdpParams {
    /// Lowest Br to consider (default ≈ 20 bins of the search spectrum).
    pub min_br: Option<f64>,
    /// Highest Br to consider (default the H bandwidth, at most 0.95·sr/2).
    pub max_br: Option<f64>,
    /// The samples are frequencies (a phase-detector output, `SignalParams::hz_scale`): the
    /// clock is measured on the **double half-wave** `|x − mean|` (SA's way for a PD output,
    /// article item193) and its derivative instead of the envelope of an analytic signal,
    /// which only shows the slow wander of the frequency (APCO-25: 2.79 Bd for 4800).
    pub hz_scale: bool,
}

/// Result of [`adp`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AdpResult {
    /// Best candidate, if any line was found.
    pub best: Option<BrCandidate>,
    /// Confidence 0…1 of `best` (heuristic, see the module docs).
    pub confidence: f64,
    /// Candidates, best first (at most 8).
    pub candidates: Vec<BrCandidate>,
    /// Samples analysed `[start, end)`.
    pub range: (usize, usize),
    /// Band of the detectors (Hz).
    pub band: (f64, f64),
    /// Frequencies of the stationary carriers (pilots) removed before the detectors (Hz).
    pub carriers_removed: Vec<f64>,
}

struct Line {
    freq: f64,
    prominence: f64,
    score: f64,
}

/// Extra dB added to [`line_threshold_db`] for each detector: up to three detectors look for
/// lines in every fragment, so each must be ≈ 3× (10·log10 3 dB) stricter for the same overall
/// false-alarm rate.
pub const MULTI_DETECTOR_DB: f64 = 4.77;

/// Largest divisor tried when resolving a harmonic family to its fundamental.
pub const MAX_FAMILY_DIVISOR: u32 = 8;

/// Clock lines of one detector output (module docs, steps 2–3).
fn lines_of(s: &PowerSpectrum, lo: f64, hi: f64, det: Detector, thr: f64) -> Vec<Line> {
    let seg_bin = s.sample_rate / s.seg_len.max(1) as f64;
    let pad = (s.fft_len / s.seg_len.max(1)).max(1);
    let nyq = s.sample_rate / 2.0;
    // All local maxima down to the threshold (also the candidates for fundamentals).
    let peaks = s.peaks_by(
        256,
        Some((lo, hi)),
        Some(2.0 * seg_bin),
        spectrum::PeakRanking::Prominence,
        thr,
    );
    let prom = |f: f64| s.prominence_near(f, 2 * pad);
    let mut out: Vec<Line> = peaks
        .iter()
        .take(64)
        .map(|p| {
            let mut score = p.prominence_db;
            let mut supported = false;
            let mut checked = false;
            for h in [2.0, 3.0] {
                if h * p.freq < nyq * 0.98 && h * p.freq <= hi * 3.0 {
                    let ph = prom(h * p.freq);
                    if h == 2.0 {
                        checked = true;
                    }
                    if ph >= 3.0 {
                        supported = true;
                    }
                    score += 0.5 * ph.max(0.0);
                }
            }
            if det == Detector::MfskClock && checked && !supported {
                score -= 3.0;
            }
            Line {
                freq: p.freq,
                prominence: p.prominence_db,
                score,
            }
        })
        .collect();
    // Harmonic families: the fundamental is the lowest g = f/d (d ≤ 8) that is a local maximum
    // (≥ 6 dB) no more than 8 dB below f and whose *intermediate* harmonics (the members k·g,
    // k ≤ 16, that are not multiples of f) are on average within 6 dB of f's own comb: a comb
    // at k·Br (MFSK, FSK far below its shift) is resolved to Br even if Br itself is not its
    // strongest member, while a clock line with noise between its harmonics stays.
    let weak = s.peaks_by(
        512,
        Some((lo, hi)),
        Some(2.0 * seg_bin),
        spectrum::PeakRanking::Prominence,
        6.0,
    );
    let local_max = |f: f64| {
        weak.iter()
            .find(|p| (p.freq - f).abs() <= (2.0 * seg_bin).max(1e-3 * f))
            .copied()
    };
    // Mean prominence (negative values as 0) of the comb k·g, k ≤ 16 within the range,
    // skipping the members that are multiples of `skip` (the line being resolved).
    let comb = |g: f64, skip: Option<u32>| -> f64 {
        let m = ((hi / g).floor() as u32).clamp(1, 16);
        let ks: Vec<u32> = (1..=m)
            .filter(|k| skip.is_none_or(|d| k % d != 0))
            .collect();
        if ks.is_empty() {
            return f64::NEG_INFINITY;
        }
        ks.iter()
            .map(|&k| prom(f64::from(k) * g).max(0.0))
            .sum::<f64>()
            / ks.len() as f64
    };
    for l in &mut out {
        // Repeated descent (to a fixpoint): a high harmonic `f = m·Br` with `m` above
        // MAX_FAMILY_DIVISOR first reaches an intermediate member `f/d` of the comb and then
        // continues from there (e.g. 375 → 46.875 → 15.625 for MFSK-16 at 15.625 Bd). Every
        // step lowers the frequency at least 2×, so the loop terminates.
        loop {
            let own = comb(l.freq, None);
            let mut moved = false;
            for d in (2..=MAX_FAMILY_DIVISOR).rev() {
                let g = l.freq / f64::from(d);
                if g < lo {
                    continue;
                }
                let Some(p) = local_max(g).filter(|p| p.prominence_db >= l.prominence - 8.5) else {
                    continue;
                };
                // The intermediate harmonics (members of g's comb that are not multiples of
                // f) must be lines too, not noise.
                if comb(p.freq, Some(d)) >= own - 6.0 {
                    l.freq = p.freq;
                    l.prominence = p.prominence_db;
                    moved = true;
                    break;
                }
            }
            if !moved {
                break;
            }
        }
    }
    out.sort_by(|a, b| b.score.total_cmp(&a.score));
    // Families can map several lines to the same frequency: keep the best of each.
    let mut uniq: Vec<Line> = Vec::with_capacity(out.len());
    for l in out {
        if uniq
            .iter()
            .all(|u| (u.freq - l.freq).abs() >= 0.001 * l.freq)
        {
            uniq.push(l);
        }
    }
    uniq
}

/// The X² line-pair detector (module docs): `(Br, prominence, SNR, uncertainty)`.
fn square_pair(
    z: &[sa_core::Complex32],
    sr: f64,
    centre: f64,
    (lo, hi): (f64, f64),
    wp: &WelchParams,
) -> Option<(f64, f64, f64, f64)> {
    let n = z.len();
    let w: Vec<sa_core::Complex32> = z
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let m = sa_dsp::spectral::phasor(i, -centre, sr);
            let a = sa_dsp::fir::C64::new(f64::from(v.re), f64::from(v.im)) * m;
            let q = a * a;
            sa_core::Complex32::new(q.re as f32, q.im as f32)
        })
        .collect();
    let x: Samples = w.into();
    let s = spectrum::welch(&x, (0, n), sr, wp, &sa_dsp::no_progress).ok()?;
    let seg_bin = sr / s.seg_len as f64;
    let reach = (2.0 * hi).min(sr / 2.0);
    let thr = line_threshold_db(2.0 * reach / seg_bin) + MULTI_DETECTOR_DB;
    let pk = s.peaks_by(
        8,
        Some((-reach, reach)),
        Some(3.0 * seg_bin),
        spectrum::PeakRanking::Prominence,
        thr,
    );
    // Ignore "peaks" far below the strongest one (numerical floor of filter stopbands).
    let top = pk
        .iter()
        .map(|p| p.level_db)
        .fold(f64::NEG_INFINITY, f64::max);
    let pk: Vec<_> = pk
        .into_iter()
        .filter(|p| p.level_db >= top - 40.0)
        .collect();
    if pk.len() < 2 {
        return None;
    }
    let (p1, p2) = (pk[0], pk[1]);
    let weaker = p1.prominence_db.min(p2.prominence_db);
    if (p1.level_db - p2.level_db).abs() > 6.0 {
        return None;
    }
    if let Some(p3) = pk.get(2)
        && p3.prominence_db > weaker - 10.0
    {
        return None;
    }
    let spacing = (p2.freq - p1.freq).abs();
    if spacing < lo || spacing > hi {
        return None;
    }
    let fine = |f: f64| {
        measure::line(
            &x,
            (0, n),
            sr,
            (f - 2.0 * seg_bin, f + 2.0 * seg_bin),
            &sa_dsp::no_progress,
        )
        .ok()
        .flatten()
    };
    let (m1, m2) = (fine(p1.freq)?, fine(p2.freq)?);
    if !m1.status.is_ok() || !m2.status.is_ok() {
        return None;
    }
    Some((
        (m2.freq - m1.freq).abs(),
        weaker,
        m1.snr_db.min(m2.snr_db),
        m1.uncertainty_hz.hypot(m2.uncertainty_hz),
    ))
}

fn related(a: f64, b: f64) -> bool {
    let r = a.max(b) / a.min(b);
    (r - r.round()).abs() < 0.005 * r
}

/// `f` within 0.1 % of `k·s` or `s/k` (k = 1…8) for a spacing `s = |fᵢ − fⱼ|` of the removed
/// carriers.
fn matches_spacing(f: f64, removed: &[f64]) -> bool {
    for (i, a) in removed.iter().enumerate() {
        for b in &removed[i + 1..] {
            let sp = (a - b).abs();
            for k in 1..=MAX_FAMILY_DIVISOR {
                let k = f64::from(k);
                if (f - k * sp).abs() < 1e-3 * f || (f - sp / k).abs() < 1e-3 * f {
                    return true;
                }
            }
        }
    }
    false
}

/// Shared settings of one ADP pass.
struct RunCtx {
    sr: f64,
    n: usize,
    centre: f64,
    smooth: f64,
    /// Br search range.
    lo: f64,
    hi: f64,
    wp: WelchParams,
}

/// Detectors → lines → families → merge → refinement on one analytic signal (`square`: also
/// run the X² line-pair detector).
fn run_detectors(
    z: &[sa_core::Complex32],
    c: &RunCtx,
    square: bool,
    progress: Progress<'_>,
) -> Result<Vec<BrCandidate>, OpError> {
    let (sr, n) = (c.sr, c.n);
    let env = detect::envelope_from(z, true);
    let clk = detect::mfsk_clock_from(z, sr, c.centre, c.smooth, &stage(progress, 0.0, 0.4))?;
    let mut detectors = Vec::new();
    for (det, d) in [(Detector::Envelope, env), (Detector::MfskClock, clk)] {
        let x: Samples = d.into();
        let s =
            spectrum::welch(&x, (0, n), sr, &c.wp, &sa_dsp::no_progress).map_err(|e| match e {
                SpectrumError::Cancelled => OpError::Cancelled,
                SpectrumError::Invalid(m) => OpError::Invalid(m),
            })?;
        let seg_bin = sr / s.seg_len as f64;
        let lo = c.lo.max(3.0 * seg_bin);
        let thr = line_threshold_db((c.hi - lo).max(seg_bin) / seg_bin) + MULTI_DETECTOR_DB;
        let lines = if c.hi > lo {
            lines_of(&s, lo, c.hi, det, thr)
        } else {
            Vec::new()
        };
        detectors.push((det, x, seg_bin, lines));
    }
    let sq = if square {
        square_pair(z, sr, c.centre, (c.lo, c.hi), &c.wp)
    } else {
        None
    };
    if progress(0.6).is_break() {
        return Err(OpError::Cancelled);
    }
    // Merge both detectors' lines.
    let mut cands: Vec<BrCandidate> = Vec::new();
    for (det, _, _, lines) in &detectors {
        for l in lines.iter().take(12) {
            if let Some(o) = cands
                .iter_mut()
                .find(|o| (o.br - l.freq).abs() < 0.001 * l.freq)
            {
                if !o.both {
                    o.both = true;
                    o.score_db += 3.0;
                }
                if l.score + 3.0 > o.score_db {
                    *o = BrCandidate {
                        br: l.freq,
                        score_db: l.score + 3.0,
                        prominence_db: l.prominence,
                        detector: *det,
                        both: true,
                        ..*o
                    };
                }
                continue;
            }
            cands.push(BrCandidate {
                br: l.freq,
                score_db: l.score,
                prominence_db: l.prominence,
                snr_db: None,
                uncertainty: None,
                detector: *det,
                both: false,
            });
        }
    }
    // T-7 line that is a sub-multiple of an envelope line: prefer T-7 (the envelope of FSK
    // with tone lines can beat at multiples of Br).
    // (Only for a T-7 line of comparable strength: within 8 dB of the envelope line's
    // prominence.)
    // Not when the envelope line is confirmed by T-7 itself (`both`) and is at least as
    // prominent as the sub-multiple: that is the clock of a linear modulation with a frame
    // or MFSK-like sub-structure at Br/k (SA article item82: PSK-8 at 1627.32 Bd, a T-7 line
    // at 1627.32/8 = 203.46 ranked first).
    let env_scores: Vec<(f64, f64, f64, bool)> = cands
        .iter()
        .filter(|o| o.detector == Detector::Envelope)
        .map(|o| (o.br, o.score_db, o.prominence_db, o.both))
        .collect();
    for o in cands
        .iter_mut()
        .filter(|o| o.detector == Detector::MfskClock)
    {
        for &(eb, es, ep, both) in &env_scores {
            let k = (eb / o.br).round();
            let linear_clock = both && ep >= o.prominence_db;
            if k >= 2.0
                && (eb - k * o.br).abs() < 1e-3 * eb
                && o.prominence_db >= ep - 8.0
                && !linear_clock
            {
                o.score_db = o.score_db.max(es + 1.0);
            }
        }
    }
    if let Some((br, prom, snr, u)) = sq {
        let x2 = BrCandidate {
            br,
            score_db: prom + 3.0,
            prominence_db: prom,
            snr_db: Some(snr),
            uncertainty: Some(u),
            detector: Detector::Square,
            both: false,
        };
        // MSK/GMSK: the envelope shows Br/2 — the X² pair wins over it.
        for o in cands.iter_mut() {
            if (o.br - br / 2.0).abs() < 1e-3 * br {
                o.score_db = o.score_db.min(x2.score_db - 3.0);
            }
        }
        match cands.iter_mut().find(|o| (o.br - br).abs() < 0.001 * br) {
            // Agreement with a clock line: keep the more precise value, add the bonus.
            Some(o) => {
                let score = o.score_db.max(x2.score_db) + 3.0;
                *o = BrCandidate {
                    score_db: score,
                    both: true,
                    ..x2
                };
            }
            None => cands.push(x2),
        }
    }
    cands.sort_by(|x, y| y.score_db.total_cmp(&x.score_db));
    cands.truncate(8);
    // Refine the top candidates on the output of their detector.
    let top = cands.len().min(4);
    for (k, o) in cands.iter_mut().take(top).enumerate() {
        let i = match o.detector {
            Detector::Envelope => 0,
            Detector::MfskClock => 1,
            Detector::Square => continue,
        };
        let (_, x, bin, _) = &detectors[i];
        let p = stage(
            progress,
            0.6 + 0.4 * k as f32 / top as f32,
            0.6 + 0.4 * (k + 1) as f32 / top as f32,
        );
        if let Some(m) = measure::line(x, (0, n), sr, (o.br - 3.0 * bin, o.br + 3.0 * bin), &p)? {
            o.br = m.freq;
            o.snr_db = Some(m.snr_db);
            o.uncertainty = Some(m.uncertainty_hz);
        }
    }
    Ok(dedupe(cands))
}

/// `true` if at least 3 of the top 4 candidates are integer multiples of a common spacing
/// `g ≥ lo` (their smallest pairwise difference) and the best one is `k·g` with `k ≥ 2`: the
/// lines are a comb of some fundamental and the best line is only one of its harmonics.
fn comb_ambiguous(cands: &[BrCandidate], lo: f64) -> bool {
    let top: Vec<f64> = cands.iter().take(4).map(|c| c.br).collect();
    if top.len() < 3 {
        return false;
    }
    let mut g = f64::INFINITY;
    for (i, a) in top.iter().enumerate() {
        for b in &top[i + 1..] {
            let d = (a - b).abs();
            if d >= lo {
                g = g.min(d);
            }
        }
    }
    if !g.is_finite() {
        return false;
    }
    let on_grid = |f: f64| {
        let k = (f / g).round();
        k >= 1.0 && (f - k * g).abs() < 2e-3 * f
    };
    top.iter().filter(|&&f| on_grid(f)).count() >= 3 && on_grid(top[0]) && top[0] / g >= 1.5
}

/// Confidence cap of a Br commensurate with the tone lines of integer-index FSK.
pub const TONE_GRID_CONFIDENCE: f64 = 0.45;

/// Most significant stationary lines looked for to build the tone grid of the cap.
pub const MAX_TONE_LINES: usize = 4;

/// Score window (dB) within which a lower candidate that the best one is an integer multiple
/// of wins over it: comb members of MFSK / FSK clocks are often within 1–2 dB of each other,
/// and the fundamental of the comb is Br.
pub const FUNDAMENTAL_PREFERENCE_DB: f64 = 2.0;

/// Move to the front the lowest candidate `g ≥ lo` such that the best candidate is `k·g`
/// (k ≥ 2, within 0.1 %) and `g` scores within [`FUNDAMENTAL_PREFERENCE_DB`] of it.
fn prefer_fundamental(cands: &mut [BrCandidate], lo: f64) {
    let Some(best) = cands.first().copied() else {
        return;
    };
    let pick = cands
        .iter()
        .enumerate()
        .skip(1)
        .filter(|(_, c)| {
            let k = (best.br / c.br).round();
            // A linear modulation's clock confirmed by both detectors does not give way to
            // a less prominent T-7 sub-multiple (frame structure, item82).
            let linear_clock = best.detector == Detector::Envelope
                && best.both
                && c.detector == Detector::MfskClock
                && c.prominence_db <= best.prominence_db;
            c.br >= lo
                && k >= 2.0
                && (best.br - k * c.br).abs() < 1e-3 * best.br
                && c.score_db >= best.score_db - FUNDAMENTAL_PREFERENCE_DB
                && !linear_clock
        })
        .min_by(|a, b| a.1.br.total_cmp(&b.1.br))
        .map(|(i, _)| i);
    if let Some(i) = pick {
        cands[..=i].rotate_right(1);
    }
}

/// `br` within 0.1 % of `m·s/k` (k ≤ 8, m ≤ 64) for the spacing `s` of two tone lines.
fn commensurate_with_tones(br: f64, tones: &[f64]) -> bool {
    for (i, a) in tones.iter().enumerate() {
        for b in &tones[i + 1..] {
            let sp = (a - b).abs();
            for k in 1..=MAX_FAMILY_DIVISOR {
                let g = sp / f64::from(k);
                let m = (br / g).round();
                if (1.0..=64.0).contains(&m) && (br - m * g).abs() < 1e-3 * br {
                    return true;
                }
            }
        }
    }
    false
}

/// A best Br below `OBW / LOW_BR_RATIO` triggers the second search of [`adp`] from OBW/4
/// (no common modulation has Br that far below its bandwidth: MFSK-16 ≈ 16, JT65 ≈ 65 —
/// those keep their low Br unless a strong unrelated line exists above OBW/4).
pub const LOW_BR_RATIO: f64 = 50.0;
/// Least prominence of the line found by that second search, dB.
pub const HIGH_BR_MIN_PROMINENCE_DB: f64 = 20.0;

/// `a` within 0.02 % of an integer multiple `k·b` with 1 ≤ k ≤ 64 (both are refined lines,
/// accurate to mHz; a looser tolerance makes almost any `a` a multiple for large k).
fn is_multiple(a: f64, b: f64) -> bool {
    let k = (a / b).round();
    (1.0..=64.0).contains(&k) && (a - k * b).abs() < 2e-4 * a
}

/// Occupied bandwidth of `z` inside `band` (Hz): the span of the averaged spectrum within
/// 10 dB of its top (99.5th percentile of the in-band bins). `None` if too short.
fn occupied_bw(z: &[sa_core::Complex32], sr: f64, band: (f64, f64)) -> Option<f64> {
    if z.len() < 1024 {
        return None;
    }
    let x: Samples = z.to_vec().into();
    let wp = WelchParams {
        fft_size: 4096.min(z.len().next_power_of_two() / 2).max(256),
        zero_pad: 1,
        window: WindowKind::Hann,
        overlap: 0.5,
        averaging: Averaging::Mean,
    };
    let s = spectrum::welch(&x, (0, z.len()), sr, &wp, &sa_dsp::no_progress).ok()?;
    let bins: Vec<(f64, f64)> = (0..s.db.len())
        .map(|k| (s.freq(k), f64::from(s.db[k])))
        .filter(|(f, _)| *f >= band.0 && *f <= band.1)
        .collect();
    if bins.len() < 8 {
        return None;
    }
    let mut lv: Vec<f64> = bins.iter().map(|b| b.1).collect();
    lv.sort_by(f64::total_cmp);
    let top = lv[((lv.len() as f64 * 0.995) as usize).min(lv.len() - 1)];
    let on: Vec<f64> = bins
        .iter()
        .filter(|b| b.1 >= top - 10.0)
        .map(|b| b.0)
        .collect();
    let (a, b) = (
        on.iter().copied().fold(f64::INFINITY, f64::min),
        on.iter().copied().fold(f64::NEG_INFINITY, f64::max),
    );
    (b > a).then_some(b - a)
}

/// Keep the first (best) of candidates within 0.1 % of each other.
fn dedupe(cands: Vec<BrCandidate>) -> Vec<BrCandidate> {
    let mut out: Vec<BrCandidate> = Vec::with_capacity(cands.len());
    for c in cands {
        if out.iter().all(|u| (u.br - c.br).abs() >= 0.001 * c.br) {
            out.push(c);
        }
    }
    out
}

/// B-2 ADP: estimate Br from the V×H selection (algorithm in the module docs).
pub fn adp(
    sig: &Signal,
    sel: &Selection,
    params: &AdpParams,
    progress: Progress<'_>,
) -> Result<AdpResult, OpError> {
    let sr = check_sr(sig)?;
    let (a, b) = selection_range(sig, sel);
    let b = b.min(a.saturating_add(MAX_ADP_SAMPLES));
    if b - a < 256 {
        return Err(OpError::Invalid(
            "the fragment is too short for ADP (1–20 s recommended)".into(),
        ));
    }
    let hband = selection_band(sig, sel).map_err(OpError::Invalid)?;
    let band = hband.unwrap_or_else(|| full_band(sig));
    let n = b - a;
    let dur = n as f64 / sr;
    let frag: Samples = pointwise::copy_range(&sig.samples, (a, b));
    let (z0, centre) = if params.hz_scale {
        // |z| of the mean-removed values is the double half-wave; T-7 sees the sign changes.
        let v: Vec<f64> = match &frag {
            Samples::Real(v) => v.iter().map(|&x| f64::from(x)).collect(),
            Samples::Complex(v) => v.iter().map(|x| f64::from(x.re)).collect(),
        };
        let mean = v.iter().sum::<f64>() / v.len().max(1) as f64;
        let z: Vec<sa_core::Complex32> = v
            .iter()
            .map(|&x| sa_core::Complex32::new((x - mean) as f32, 0.0))
            .collect();
        (z, 0.0)
    } else {
        (
            detect::analytic(&frag, sr, hband, None, &stage(progress, 0.0, 0.25))?,
            detect::band_centre(&frag, sr, hband),
        )
    };
    drop(frag);
    let fft_size = n.next_power_of_two().clamp(16, spectrum::MAX_SEGMENT);
    let wp = WelchParams {
        fft_size,
        zero_pad: (spectrum::MAX_FFT_LEN / fft_size).clamp(1, 2),
        window: WindowKind::BlackmanHarris,
        overlap: 0.5,
        averaging: Averaging::Mean,
    };
    let seg_bin = sr / fft_size.min(n) as f64;
    let lo = params.min_br.unwrap_or(10.0 / dur).max(3.0 * seg_bin);
    let hi = params
        .max_br
        .unwrap_or(band.1 - band.0)
        .min(0.95 * sr / 2.0);
    if hi <= lo {
        return Err(OpError::Invalid(
            "the Br search range is empty (fragment too short or band too narrow)".into(),
        ));
    }
    let ctx = RunCtx {
        sr,
        n,
        centre,
        smooth: detect::default_smooth_hz(sr, hband),
        lo,
        hi,
        wp,
    };
    let mut zc = z0.clone();
    let mut carriers_removed = if params.hz_scale {
        Vec::new()
    } else {
        detect::remove_carriers(&mut zc, sr, band, 2)
    };
    // Two or more significant stationary lines = tone lines (integer-index FSK/MFSK, or plain
    // tones): the grid of the confidence cap is built from *every* significant line, whatever
    // its share of the power (the 10 % rule only decides what is removed).
    let mut tone_lines = if params.hz_scale {
        Vec::new()
    } else {
        detect::significant_lines(&z0, sr, band, MAX_TONE_LINES)
    };
    for &f in &carriers_removed {
        if tone_lines
            .iter()
            .all(|t| (t - f).abs() > 1e-6 * f.abs().max(1.0))
        {
            tone_lines.push(f);
        }
    }
    if tone_lines.len() < 2 {
        tone_lines.clear();
    }
    if progress(0.3).is_break() {
        return Err(OpError::Cancelled);
    }
    // Run on the original signal (X² only if it has no discrete lines: with tone lines, as in
    // integer-index FSK, X² gives the doubled tone spacing).
    let mut cands = run_detectors(
        &z0,
        &ctx,
        carriers_removed.is_empty(),
        &stage(progress, 0.3, 0.65),
    )?;
    if !carriers_removed.is_empty() {
        // Two or more stationary lines are the modulation's own tone lines (integer-index
        // FSK / MFSK), not pilots: removing them leaves residual tones that beat with the
        // removed ones at *any* multiple of the tone spacing (e.g. MFSK-16 with shift = Br:
        // 600, 700 Hz… after removing two tones 500 Hz apart), so the cleaned run is not used.
        // This is stricter than rejecting candidates matching the removed spacing, which
        // `matches_spacing` still does for a single pilot's harmonics of nothing (no pairs).
        let forbidden = carriers_removed.len() >= 2
            || cands
                .iter()
                .any(|c| matches_spacing(c.br, &carriers_removed));
        if forbidden {
            carriers_removed.clear();
        } else {
            let clean = run_detectors(
                &zc,
                &ctx,
                carriers_removed.len() == 1,
                &stage(progress, 0.65, 1.0),
            )?;
            for c in clean {
                if let Some(o) = cands.iter_mut().find(|o| (o.br - c.br).abs() < 1e-3 * c.br) {
                    if c.score_db > o.score_db {
                        *o = c;
                    }
                } else if !matches_spacing(c.br, &carriers_removed) {
                    // New only after the removal, and not a beat of the removed carriers.
                    cands.push(c);
                }
            }
        }
    }
    drop(zc);
    cands.sort_by(|x, y| y.score_db.total_cmp(&x.score_db));
    cands.truncate(8);
    let mut candidates = dedupe(cands);
    prefer_fundamental(&mut candidates, lo);
    // Default range only: a best Br far below the occupied bandwidth is a burst / frame rate
    // (GSM: the TDMA burst rate 1733 Hz in a 270833 Bd, ≈ 210 kHz wide signal) — search again
    // from OBW/4 and prefer a strong line there that is not a harmonic of the low one.
    if params.min_br.is_none()
        && params.max_br.is_none()
        && let Some(b) = candidates.first().copied()
        && let Some(obw) = occupied_bw(&z0, sr, band)
        && b.br < obw / LOW_BR_RATIO
    {
        let lo2 = (obw / 4.0).max(lo);
        if lo2 < hi {
            let ctx2 = RunCtx { lo: lo2, ..ctx };
            let high = run_detectors(
                &z0,
                &ctx2,
                carriers_removed.is_empty(),
                &sa_dsp::no_progress,
            )?;
            if let Some(h) = high.first().copied()
                && h.prominence_db >= HIGH_BR_MIN_PROMINENCE_DB
                && !is_multiple(h.br, b.br)
            {
                candidates.insert(0, h);
                candidates = dedupe(candidates);
                candidates.truncate(8);
            }
        }
    }
    drop(z0);
    let best = candidates.first().copied();
    let confidence = best.map_or(0.0, |b| {
        let snr = b.snr_db.unwrap_or(b.prominence_db);
        let s_snr = ((snr - 6.0) / 20.0).clamp(0.0, 1.0);
        let s_sym = (b.br * dur / FULL_CONFIDENCE_SYMBOLS).clamp(0.0, 1.0);
        let s_u = b
            .uncertainty
            .map_or(0.5, |u| (1e-4 * b.br / u.max(1e-300)).clamp(0.0, 1.0));
        // Competitors: unrelated candidates, and sub-multiples of Br (a different, lower
        // fundamental); harmonics k·Br of the best are consistent with it.
        let margin = candidates
            .iter()
            .skip(1)
            .filter(|c| {
                let is_harmonic = c.br > b.br && related(c.br, b.br);
                !is_harmonic
            })
            .map(|c| b.score_db - c.score_db)
            .fold(20.0, f64::min);
        // Comb: the top lines lie on a grid g with Br a multiple of it — Br is ambiguous.
        let margin = if comb_ambiguous(&candidates, lo) {
            0.0
        } else {
            margin
        };
        let c = s_snr * s_sym * s_u * (0.5 + 0.5 * (margin / 10.0).clamp(0.0, 1.0));
        // Integer-index FSK: its tone lines lie on a grid commensurate with Br, and the
        // detectors also see lines at multiples of that grid — the line structure alone cannot
        // tell Br from them.
        if commensurate_with_tones(b.br, &tone_lines) {
            c.min(TONE_GRID_CONFIDENCE)
        } else {
            c
        }
    });
    let _ = progress(1.0);
    Ok(AdpResult {
        best,
        confidence,
        candidates,
        range: (a, b),
        band,
        carriers_removed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use sa_dsp::no_progress;

    #[test]
    fn measure_freq_uses_selection() {
        let sr = 8000.0;
        let s = Signal::new(
            sa_gen::multitone(sr, 16_000, &[(1000.25, 0.5, 0.0), (2000.75, 0.1, 0.0)]),
            sr,
            "t",
        );
        let m = measure_freq(&s, &Selection::default(), &no_progress).unwrap();
        assert!((m.line.freq - 1000.25).abs() < 1e-3);
        assert_eq!(m.band, (0.0, 4000.0));
        let sel = Selection::default()
            .with_time(4000, 12_000)
            .with_freq(1900.0, 2100.0);
        let m = measure_freq(&s, &sel, &no_progress).unwrap();
        assert!((m.line.freq - 2000.75).abs() < 1e-3);
        assert_eq!(m.range, (4000, 12_000));
        let json = serde_json::to_value(m).unwrap();
        assert!(json["line"]["freq"].as_f64().is_some());
        let bad = Selection::default().with_freq(5000.0, 6000.0);
        assert!(measure_freq(&s, &bad, &no_progress).is_err());
    }

    #[test]
    fn standard_rates() {
        assert_eq!(nearest_standard_br(2373.0), 2400.0);
        assert_eq!(nearest_standard_br(74.2), 75.0);
        assert_eq!(nearest_standard_br(1e6), 19200.0);
    }

    #[test]
    fn floor_and_relations() {
        assert!(
            (line_threshold_db(1000.0) - (10.0 * (1000f64.ln() / 2f64.ln()).log10() + 2.5)).abs()
                < 1e-12
        );
        assert!(related(1200.0, 2400.0));
        assert!(related(3600.0, 1200.0));
        assert!(!related(1200.0, 1700.0));
    }

    #[test]
    fn adp_finds_qpsk_clock() {
        let sr = 8000.0;
        let x = sa_gen::add_awgn(
            &sa_gen::shaped(&sa_gen::ShapedParams {
                constellation: sa_gen::Constellation::Qpsk,
                pulse: sa_gen::Pulse::rrc(0.35),
                sample_rate: sr,
                carrier: 1800.0,
                baud: 1200.0,
                len: 32_000,
                amp: 0.3,
                complex: false,
                seed: 1,
            }),
            15.0,
            2,
        );
        let s = Signal::new(x, sr, "q");
        let sel = Selection::default().with_freq(1000.0, 2600.0);
        let r = adp(&s, &sel, &AdpParams::default(), &no_progress).unwrap();
        let b = r.best.unwrap();
        assert!(((b.br - 1200.0) / 1200.0).abs() < 1e-4, "{r:?}");
        assert!(r.confidence > 0.5, "{r:?}");
    }
}
