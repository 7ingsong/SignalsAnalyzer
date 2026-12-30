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
//!    with 0.3 % of the power or more — the 10 % rule only decides what is removed — so two
//!    plain tones of different levels cannot make their beat a confident Br (the finite
//!    random data of a slow PSK, in fine bins at high SNR, gives "lines" far weaker).
//!
//!    X² runs only on a signal without tone lines (with them it gives the doubled tone
//!    spacing).
//!
//!    2a. **Bursts.** The power of `z` in blocks of `max(`[`BURST_BLOCK_S`]`,
//!    `[`BURST_BLOCK_BT`]`/B)` (`B` the analysed band, so that noise alone spreads only a few
//!    dB) is split at the middle (in dB) of its 10th and 99th percentiles; with at least
//!    [`BURST_CONTRAST_DB`] between them, dips closed (off gaps no longer than [`DIP_RATIO`]
//!    of their shorter neighbouring on-run) and at least [`MIN_OFF_FRACTION`] of the time off
//!    (below [`DIP_OFF_FRACTION`] the contrast must also hold in blocks [`COARSE_BLOCKS`]
//!    times longer: the dips of a slow linear modulation do not; with an occupied bandwidth
//!    narrow against `B`, so that a block holds fewer than [`BURST_BLOCK_BT`] degrees of
//!    freedom of it, the contrast must hold in blocks long enough for it, up to
//!    [`MAX_DOF_BLOCKS`] times longer, unless the on/off pattern is periodic, as of pulses
//!    ([`PERIODIC_MASK_RATIO`]); on-runs only at the fragment's edges are no bursts), the
//!    fragment is *bursty* ([`Activity`]: duty, the on-time-weighted median burst length
//!    `L`). A further run then analyses only the bursts (each burst's detector output
//!    minus its own mean, edges tapered, the gaps zeroed — the noise of the gaps no longer
//!    dilutes the clock) from `MIN_PERIODS_PER_BURST / L`, if `L ≥ `[`MIN_GATED_BURST_S`].
//! 3. **Lines.** For each detector output a search spectrum with the full resolution of the
//!    fragment (one Blackman-Harris segment, ×2 zero-padding; Welch with 2²⁰-sample segments
//!    beyond) is computed. Lines are peaks whose prominence over the side medians
//!    ([`sa_dsp::spectrum::PowerSpectrum::prominence`]) reaches
//!    [`line_threshold_db`]`(K) + `[`MULTI_DETECTOR_DB`] for the `K` independent bins of the
//!    search range (`min_br` = 10 symbols per fragment by default, `max_br` = the H
//!    bandwidth). Measured false-alarm rate on noise only: 0 of 200 records (40 000 samples,
//!    real and I/Q) produced any candidate.
//! 4. **Score and families.** A line scores its prominence plus half the prominence at `2f`
//!    and `3f`, at most [`HARMONIC_BONUS_MAX_DB`] (prominence leads; a clock line of PSK at
//!    2400 Bd in a 3 kHz band has no observable `2f`), harmonics counted only up to the width
//!    of the band (the detector outputs have no line above it) and not at all in a *line
//!    forest* of [`LINE_FOREST`] or more lines (periodic data: every line has "harmonics");
//!    a T-7 line without a line at `2f` loses 3 dB. A line `f` is replaced by the
//!    lowest `g = f/d` (d ≤ [`MAX_FAMILY_DIVISOR`]) that is a local maximum (≥ 6 dB) no more
//!    than 8 dB below `f` and whose intermediate harmonics (members of the comb `k·g`, k ≤ 16,
//!    that are not multiples of `f`) are on average within 6 dB of `f`'s own comb — so a comb
//!    at `k·Br` (MFSK, FSK with Br far below its shift) gives Br, while a clock line with
//!    noise between its harmonics stays. The descent is repeated from the new line until it
//!    stops, so harmonics above `MAX_FAMILY_DIVISOR·Br` also reach Br (375 → 46.875 →
//!    15.625 Bd for MFSK-16 at 15.625 Bd). After the merge, a lower candidate that the best
//!    one is an integer multiple of, and that is a line itself (prominence within 8.5 dB of
//!    the best's), wins if it scores within [`FUNDAMENTAL_PREFERENCE_DB`] of it (it takes the
//!    best's score, so the list stays sorted).
//! 5. **X² line pair** (continuous-phase signals whose T-6/T-7 lines are weak, GMSK with small
//!    B·T): squaring the complex envelope doubles the modulation index, so MSK/GMSK show two
//!    discrete lines spaced exactly Br (§13.7). Accepted if exactly two comparable lines
//!    (within 6 dB) dominate `z²` — the third at least 10 dB less prominent, peaks 40 dB below
//!    the strongest ignored — or if the strongest line, dominating the others by 6 dB, has a
//!    partner at its mirror image about the H band's centre (the pair is symmetric about
//!    2·Fc), within ±20 % of the half spacing, above the threshold of that window: near Fs/2
//!    the record's anti-alias roll-off takes 10 dB or more from one line (MSK at 2400 Bd in
//!    11025 Hz). Br is the spacing of the two refined lines.
//! 6. **Merge.** All lines of both detectors are merged (agreement +3 dB: a line both see is
//!    strong evidence even if neither ranks it high). A T-7 line of comparable
//!    strength (within 8 dB) that is a sub-multiple of an envelope line wins over it (FSK
//!    envelopes beat at multiples of Br); an X² pair at Br wins over a line at Br/2 (the
//!    envelope of MSK/GMSK shows Br/2). The top candidates are refined with Measurement of
//!    Freq ([`sa_dsp::measure::line`]) on their detector's output (±3 bins).
//! 7. **Confidence** (0…1) of the best clock =
//!    `s_line · s_len · s_u · s_agree · s_crowd · (½ + ½·s_margin)`:
//!    `s_line = clamp((SNR − (T − 3 dB))/`[`LINE_SNR_SPAN_DB`]`)` of the refined line, `T`
//!    the detection threshold of step 3 (a line 7 dB above it is fully trusted); `s_len =
//!    √clamp(N/`[`FULL_CONFIDENCE_PERIODS`]`)` with `N = Br·T_on` periods in the fragment's
//!    on-time; `s_u` = 0.7 if the uncertainty exceeds 0.1 % of Br; `s_agree` =
//!    [`SINGLE_DETECTOR_FACTOR`] for a line of the envelope alone, 1 otherwise (both
//!    detectors, the X² pair, or T-7 alone — the expected view of a constant-envelope FSK);
//!    `s_margin = clamp(margin/6 dB)` where the margin is the score gap to the strongest
//!    competing clock — an unrelated line *or* a lower line that Br is a multiple of (a
//!    different fundamental); harmonics `k·Br` are consistent and do not compete, nor do a
//!    line within 1 % of Br (the other detector's view of the same clock), a symmetric pair
//!    `Br ± d` (sidelines of a framed clock) and `Br ± k·g`, k = ½, 1, 2, 3, for a burst /
//!    pulse rate `g` (gating sidelines); the stray lines of step 8 (last item) do compete; if
//!    the top lines (within [`COMB_AMBIGUITY_DB`]) form a comb on
//!    a grid `g` with Br a multiple of `g`, the margin is 0; `s_crowd = 1/(1 + ¼·(m − 1))`
//!    for `m ≥ 1` competing clock lines within [`CROWD_DB`] (OFDM and noise-like signals have
//!    many comparable lines), and [`CROWD_NO_CLOCK`] or more such lines give 0; a harmonic
//!    `k·Br` above `sr/2` folded back (2400 Bd at 8000 Hz: 2·Br seen at 3200 Hz) is no rival. An envelope (or X²) Br commensurate with the spacing of two
//!    significant tone lines (`s/k`, `m·s`, k, m ≤ 8: integer-index FSK) gets at most
//!    [`TONE_GRID_CONFIDENCE`], and so does an envelope (or both-detector) Br commensurate
//!    with the spacings of [`BEAT_GRID_TONES`] or more strong steady tones seen beating (CW
//!    interferers), and a single-detector clock more than [`BEAT_DOMINANCE_DB`] below the
//!    strongest tone-beat line of strong beating tones (two or more). Heuristic: ADP
//!    is not guaranteed to be right, the UI always allows manual entry and asks for
//!    confirmation below 0.5.
//! 8. **What each line is** ([`LineKind`]; the strongest 16 lines), in this order. `p = |z|²`
//!    is the power envelope and `C(f) = |(1/N)·Σ p·e^{−j2πft}|` its line at `f`, the depth
//!    `C(f)/mean p`:
//!    * **burst/frame period**: the low line below which the second search of step 10 found
//!      a strong unrelated line;
//!    * **mains hum**: an envelope-only line within 0.5 % of 50, 60, 100 or 120 Hz (rectifier
//!      ripple) with a depth below [`GATING_DEPTH`] that the T-7 output does not confirm (its
//!      strongest line within ±[`T7_CONFIRM_SPAN`] is not that line with status Ok): AM leaves
//!      the instantaneous frequency alone, while the symbols of a 50 Bd PSK or OOK move it;
//!      and a clock line at 2–4 times a hum line within 0.02 %;
//!    * **pulse train PRF / burst-frame period**: on/off gating — a depth ≥ [`GATING_DEPTH`]
//!      (rectangular gating of duty `d` gives `|sinc d|`, a band-limited clock line at most
//!      ≈ 0.5, two tones exactly 0.5), or fewer than [`MIN_PERIODS_PER_BURST`] periods per
//!      burst of a bursty fragment with a depth ≥ [`FEW_PERIODS_DEPTH`]; a pulse train if the
//!      bursts are shorter than [`PULSE_MAX_S`] or the duty below [`PULSE_DUTY`] (without
//!      on/off blocks, pulses shorter than a block: the duty from the depth, `sinc d`).
//!      Not if the envelope's 2nd and 3rd harmonics are below [`SMOOTH_KEYING_RATIO`] of the
//!      line: a smooth (half-sine) keying envelope, as of tones keyed in parallel
//!      (pseudo-OFDM), is a clock (a tone beat if steady tones explain it);
//!    * **tone beat**: an envelope line whose `C(f)` is explained (between ¼ and 2 times) by
//!      `Σ aᵢ·aⱼ` over the pairs of stationary lines of `z` (≥ 15 dB, amplitudes `aᵢ`) spaced
//!      `f` — two simultaneous tones beat exactly so; FSK tones that alternate do not. In
//!      fragments of [`BEAT_SEGMENTS_MIN_S`] or more also summed over [`STATIONARY_SEG_S`]
//!      segments (tones drifting together beat steadily but smear in a long spectrum). In
//!      bursty fragments (the lines of a gated tone are the gating's comb) the test runs
//!      inside the bursts for a line of ≥ [`GATED_MIN_PERIODS`] periods per burst: lines of
//!      `z` in Welch segments no longer than a burst, `C(f)` of `|z|²` gated with each
//!      burst's mean removed (tones keyed together, DTMF). These two use strong pairs only
//!      (`aᵢ·aⱼ ≥ `[`BEAT_STRONG_PAIR`]` · mean p`). Whatever
//!      the detector (T-7 sees a beat too); a T-7 line the envelope does not see only from
//!      pairs with `aᵢ·aⱼ ≥ `[`BEAT_STRONG_PAIR`]` · mean p`, and a T-7 frame-rate line (below)
//!      stays a frame period. A clock line at `|m·b₁ ± n·b₂|` (m, n ≤ 2) of two beat lines,
//!      below the stronger, is a beat product (the envelope `|z|` is not quadratic), and so
//!      is one at a harmonic of a beat folded about `sr/2`; a pair of clock lines `B ± y`
//!      (or `y ± B`) within [`SIDEBAND_DB`] of each other, below a beat `B`, with `y` listed,
//!      are sidebands of the beat modulated by `y` (BPSK 100 Bd with a 380 Hz beat: 280 and
//!      480), and their products with the beats are beat products too, but `y` is not;
//!    * **burst/frame period** also: an envelope-only rate below [`LOW_RATE_BD`] or a rate
//!      below `OBW / `[`FRAME_BW_RATIO`] (sweeps, hops, frames of wideband signals);
//!    * with a user-given Br range (`min_br` / `max_br`) only the step-10 line, hum and beats
//!      are flagged: the user asserts the clock is in the range;
//!    * a clock line at a multiple `k·g` (2 ≤ k ≤ [`MAX_MULTIPLE`]) of such a periodicity `g`
//!      (any kind) is a member of its comb (a sweep, a pulse train or a beat has strong lines
//!      at many multiples of its rate) unless it stands [`COMB_MEMBER_DB`] above the other
//!      multiples of `g` listed (a framed signal's clock is a multiple of its frame rate but
//!      much stronger than the frame's lines), or, in a bursty fragment, has
//!      [`COMB_FREE_PERIODS`] periods per burst (far past the gating comb, which falls off as
//!      `1/k`) or is a clock of the run inside the bursts ([`gated_clocks`]: one of its 2
//!      strongest lines with [`GATED_MIN_PERIODS`] periods per burst, not in a crowd); a line
//!      with fewer than [`GATED_MIN_PERIODS`] periods per burst at `k ≤`
//!      [`FEW_PERIODS_MAX_K`] times a burst / pulse rate is a member even if it stands out;
//!    * a clock line within [`NEAR_KIND_REL`] of a stronger line of another kind is that line
//!      seen by the other detector and takes its kind;
//!    * an X² pair spaced `k·f` (k ≥ 2) for another clock line `f` (at most
//!      [`PAIR_BASE_DB`] less prominent) is the tone pair of an FSK with `2h = k` (MSK,
//!      `h = ½`, has its pair spaced Br): it ranks just below `f`;
//!    * when the strongest line is a burst / pulse rate, every clock line more than
//!      [`GATING_DOMINANCE_DB`] below it takes its kind (a stray line of the comb or of the
//!      noise) unless it is a clock of the run inside the bursts or the step-10 line; the
//!      next clock is then the best.
//! 9. **Result.** The candidates are the clock lines by score, then the other lines by score
//!    (at most [`MAX_CANDIDATES`]: the clocks first, at least 2 places kept for the other
//!    lines when there are any, the rest of the list filled by them); a step-10 line first,
//!    with the best clock score. The best clock and the strongest line are refined if their
//!    run did not refine them. The best is the first clock. A best clock below
//!    [`MIN_CREDIBLE_CONFIDENCE`] is not credible, nor is any clock when the stationary lines
//!    of `z` hold [`TONES_ONLY_SHARE`] of its power and the strongest line is their beat
//!    (steady tones only), or one line holds [`STEADY_TONES_SHARE`] of it and no clock line is
//!    fully trusted (7 dB over the threshold) by both detectors: the result is "no clock found" (`best` = `None`) and the strongest
//!    line of any kind is reported as the periodicity.
//! 10. (Step 6½, before 8.) Default range only: a best line below `OBW/`[`LOW_BR_RATIO`]
//!     triggers a second search from OBW/4; a strong line there (or its strong sub-harmonic
//!     at 1/2 or 1/3) that is not a harmonic of the low one (`exact_multiple`, up to the
//!     256th) is added and ranked first among the clocks; the low line is the frame rate
//!     (GSM: the TDMA burst rate 1733 Hz in a 270833 Bd signal; the burst comb's lines can
//!     outscore the clock). The sub-harmonic is also looked for among the first runs' lines
//!     (a bursty FSK's clock may show only in the run inside the bursts).
//! 11. (After 9.) Bursty fragment: the best clock line of a periodically gated clock is a
//!     comb `Br + k·g` whose first sidelines are nearly as strong as Br (duty 0.2: −0.6 dB).
//!     With `g` the burst/pulse line nearest to 1/period, the centre among `b + j·g`,
//!     `|j| ≤` [`GATING_CENTRE_K`], whose neighbours best match the gating's `|sinc(k·d)|`
//!     profile on the gated detector output is taken and refined there.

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
    /// What the line is taken for: a symbol clock, or a periodicity that is not Br (module
    /// docs, step 8). Only a [`LineKind::Clock`] can be the result.
    pub kind: LineKind,
}

/// What an ADP line is taken for (module docs, step 8).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
pub enum LineKind {
    /// A symbol clock: a candidate for Br.
    #[default]
    Clock,
    /// The period of bursts or frames (fewer than [`MIN_PERIODS_PER_BURST`] periods per
    /// burst, a rate below [`LOW_RATE_BD`] in the envelope, or far below the occupied
    /// bandwidth): not Br.
    BurstFrame,
    /// The repetition frequency of a pulse train (short pulses, low duty): not Br.
    PulseTrain,
    /// Mains hum (50 / 60 Hz amplitude modulation): not Br.
    MainsHum,
    /// The beat of two stationary tones of the band (its strength is explained by them).
    ToneBeat,
}

impl LineKind {
    /// UI name.
    pub fn name(self) -> &'static str {
        match self {
            LineKind::Clock => "clock",
            LineKind::BurstFrame => "burst/frame period",
            LineKind::PulseTrain => "pulse train PRF",
            LineKind::MainsHum => "mains hum",
            LineKind::ToneBeat => "tone beat",
        }
    }

    /// Explanation of a line that is not taken for Br (empty for a clock).
    pub fn note(self) -> &'static str {
        match self {
            LineKind::Clock => "",
            LineKind::BurstFrame => "probably a burst/frame period, not Br",
            LineKind::PulseTrain => "probably the PRF of a pulse train, not Br",
            LineKind::MainsHum => "probably mains hum, not Br",
            LineKind::ToneBeat => "probably the beat of two tones, not Br",
        }
    }
}

/// On/off structure of the analysed fragment (bursts or pulses), from the power of `z` in
/// blocks of at least [`BURST_BLOCK_S`] (module docs, step 2a).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Activity {
    /// Fraction of the time the signal is on.
    pub duty: f64,
    /// Median length of the on-runs (bursts or pulses), s.
    pub median_on_s: f64,
    /// Number of on-runs.
    pub runs: usize,
    /// On level over the off level (99th over 10th percentile of the block power), dB.
    pub contrast_db: f64,
    /// Block length, samples.
    #[serde(skip)]
    block: usize,
    /// Samples dropped at each edge of a burst by the gated run (at most 5 ms).
    #[serde(skip)]
    edge: usize,
    /// On/off per block.
    #[serde(skip)]
    on: Vec<bool>,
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
    /// Best symbol-clock candidate, if a credible one was found (module docs, step 9).
    pub best: Option<BrCandidate>,
    /// Confidence 0…1 of `best` (heuristic, see the module docs).
    pub confidence: f64,
    /// Candidates (at most 8): the clock candidates by score, then the lines taken for
    /// another periodicity ([`LineKind`]) by score.
    pub candidates: Vec<BrCandidate>,
    /// Without a credible clock: the strongest periodicity found (a line that is not Br, or a
    /// clock line too weak to be trusted), for the "no clock found" note.
    pub periodicity: Option<BrCandidate>,
    /// Burst / pulse structure of the fragment, if it is on/off.
    pub activity: Option<Activity>,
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

/// Largest harmonic support (dB) added to a line's prominence in its score.
pub const HARMONIC_BONUS_MAX_DB: f64 = 6.0;
/// Lines above the threshold from which a detector output is a *line forest* (a periodic
/// pattern: every line has "harmonics"), where harmonic support is not used.
pub const LINE_FOREST: usize = 12;

/// Clock lines of one detector output (module docs, steps 2–3). `reach`: highest frequency
/// the detector output can have a line at (harmonics beyond it are not looked for).
fn lines_of(
    s: &PowerSpectrum,
    (lo, hi): (f64, f64),
    reach: f64,
    det: Detector,
    thr: f64,
) -> Vec<Line> {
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
    // In a line forest (periodic data, frame or pattern repetition) every line has lines at
    // its multiples: harmonic support does not tell the clock from the pattern's lines.
    let forest = peaks.len() >= LINE_FOREST;
    let reach = reach.min(nyq * 0.98);
    let mut out: Vec<Line> = peaks
        .iter()
        .take(64)
        .map(|p| {
            let mut bonus = 0.0;
            let mut supported = false;
            let mut checked = false;
            for h in [2.0, 3.0] {
                if !forest && h * p.freq <= reach {
                    let ph = prom(h * p.freq);
                    if h == 2.0 {
                        checked = true;
                    }
                    if ph >= 3.0 {
                        supported = true;
                    }
                    bonus += 0.5 * ph.max(0.0);
                }
            }
            let mut score = p.prominence_db + bonus.min(HARMONIC_BONUS_MAX_DB);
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
    analytic: bool,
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
    let p1 = *pk.first()?;
    let strict = pk.get(1).copied().filter(|p2| {
        let weaker = p1.prominence_db.min(p2.prominence_db);
        let spacing = (p2.freq - p1.freq).abs();
        (p1.level_db - p2.level_db).abs() <= 6.0
            && pk.get(2).is_none_or(|p3| p3.prominence_db <= weaker - 10.0)
            && (lo..=hi).contains(&spacing)
    });
    // Partner of the strongest line mirrored about the centre of the H band (the pair is
    // symmetric about 2·Fc, and the operator centres the H band on the signal; ±20 % of the
    // half spacing for an off-centre band): near Fs/2 the record's anti-alias roll-off can take
    // 10 dB or more from one line of the pair (MSK at 2400 Bd in 11025 Hz), so it neither
    // matches the level nor passes the global threshold.
    let p2 = match strict {
        Some(p2) => p2,
        None if analytic => {
            let half = p1.freq.abs();
            let target = -p1.freq;
            let win = (0.2 * half).max(8.0 * seg_bin);
            let thr2 = line_threshold_db(2.0 * win / seg_bin);
            let p2 = *s
                .peaks_by(
                    1,
                    Some((target - win, target + win)),
                    Some(3.0 * seg_bin),
                    spectrum::PeakRanking::Prominence,
                    thr2,
                )
                .first()?;
            // The strongest line must dominate the others (not one of a comb).
            let rivals = pk
                .iter()
                .skip(1)
                .filter(|p| (p.freq - p2.freq).abs() > 3.0 * seg_bin)
                .any(|p| p.prominence_db > p1.prominence_db - 6.0);
            let spacing = (p2.freq - p1.freq).abs();
            if rivals || !(lo..=hi).contains(&spacing) {
                return None;
            }
            p2
        }
        None => return None,
    };
    let weaker = p1.prominence_db.min(p2.prominence_db);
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

/// `a` within 0.1 % of a harmonic `k·b` (k = 2…[`MAX_FAMILY_DIVISOR`]) above `sr/2` folded
/// back into `0…sr/2`: the detector outputs are sampled at `sr`, so a high Br's harmonics
/// alias (2400 Bd at 8000 Hz: 2·Br = 4800 is seen at 3200 Hz).
fn aliased_harmonic(a: f64, b: f64, sr: f64) -> bool {
    (2..=MAX_FAMILY_DIVISOR).any(|k| {
        let h = f64::from(k) * b;
        let r = h.rem_euclid(sr);
        let folded = if r > sr / 2.0 { sr - r } else { r };
        h > sr / 2.0 && (a - folded).abs() < 1e-3 * a
    })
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
    /// Highest frequency a detector output can have a line at (the width of the band).
    reach: f64,
    /// `z` is an analytic signal (not the real values of a PD output).
    analytic: bool,
    wp: WelchParams,
}

/// Per-sample on-mask of a bursty fragment: the on blocks of `a`, each on-run shortened by
/// `edge` samples (one block, at most 5 ms) at both ends (filter transients at the edges).
fn sample_mask(a: &Activity, n: usize) -> Vec<bool> {
    let mut m = vec![false; n];
    let nb = a.on.len();
    let mut b = 0;
    while b < nb {
        if !a.on[b] {
            b += 1;
            continue;
        }
        let start = b;
        while b < nb && a.on[b] {
            b += 1;
        }
        let (s, e) = (
            start * a.block + a.edge,
            (b * a.block).saturating_sub(a.edge),
        );
        if e > s {
            for v in &mut m[s.min(n)..e.min(n)] {
                *v = true;
            }
        }
    }
    m
}

/// Zero a detector output outside the bursts, remove each burst's own mean and taper its
/// edges (Hann, `taper` samples): the noise of the gaps no longer dilutes the clock line, and
/// neither the bursts' levels nor their steps add a comb at the burst rate.
fn gate_output(v: &mut [f32], mask: &[bool], taper: usize) {
    let n = v.len().min(mask.len());
    let mut i = 0;
    while i < n {
        if !mask[i] {
            v[i] = 0.0;
            i += 1;
            continue;
        }
        let s = i;
        while i < n && mask[i] {
            i += 1;
        }
        let run = &mut v[s..i];
        let mean = run.iter().map(|&x| f64::from(x)).sum::<f64>() / run.len() as f64;
        let t = taper.min(run.len() / 4).max(1);
        let len = run.len();
        for (k, x) in run.iter_mut().enumerate() {
            let e = k.min(len - 1 - k);
            let w = if e < t {
                0.5 - 0.5 * (std::f64::consts::PI * (e as f64 + 0.5) / t as f64).cos()
            } else {
                1.0
            };
            *x = ((f64::from(*x) - mean) * w) as f32;
        }
    }
    for x in &mut v[n..] {
        *x = 0.0;
    }
}

/// Detectors → lines → families → merge → refinement on one analytic signal (`square`: also
/// run the X² line-pair detector; `gate`: analyse only the bursts, module docs step 2a).
fn run_detectors(
    z: &[sa_core::Complex32],
    c: &RunCtx,
    square: bool,
    gate: Option<&Activity>,
    progress: Progress<'_>,
) -> Result<Vec<BrCandidate>, OpError> {
    let (sr, n) = (c.sr, c.n);
    let mut env = detect::envelope_from(z, true);
    let mut clk = detect::mfsk_clock_from(z, sr, c.centre, c.smooth, &stage(progress, 0.0, 0.4))?;
    let mask = gate.map(|a| sample_mask(a, n));
    let zg: Option<Vec<sa_core::Complex32>> = mask.as_ref().map(|m| {
        let taper = gate.map_or(1, |a| 2 * a.edge);
        gate_output(&mut env, m, taper);
        gate_output(&mut clk, m, taper);
        z.iter()
            .zip(m)
            .map(|(v, &on)| {
                if on {
                    *v
                } else {
                    sa_core::Complex32::new(0.0, 0.0)
                }
            })
            .collect()
    });
    let z = zg.as_deref().unwrap_or(z);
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
            lines_of(&s, (lo, c.hi), c.reach.max(c.hi), det, thr)
        } else {
            Vec::new()
        };
        detectors.push((det, x, seg_bin, lines));
    }
    let sq = if square {
        square_pair(z, sr, c.centre, (c.lo, c.hi), &c.wp, c.analytic)
    } else {
        None
    };
    if progress(0.6).is_break() {
        return Err(OpError::Cancelled);
    }
    // Merge both detectors' lines (all of them: a line both detectors see is strong evidence
    // even if neither ranks it high on its own).
    let mut cands: Vec<BrCandidate> = Vec::new();
    for (det, _, _, lines) in &detectors {
        for l in lines {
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
                kind: LineKind::Clock,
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
            kind: LineKind::Clock,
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
    cands.truncate(RUN_CANDIDATES);
    // Refine the top candidates on the output of their detector.
    let top = cands.len().min(REFINED_CANDIDATES);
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
/// `g ≥ lo` (their smallest pairwise difference, `k ≤` [`MAX_MULTIPLE`]: a fine grid holds
/// any line by chance) and the best one is `k·g` with `k ≥ 2`: the
/// lines are a comb of some fundamental and the best line is only one of its harmonics.
/// Lines more than [`COMB_AMBIGUITY_DB`] below the best do not make it ambiguous.
fn comb_ambiguous(cands: &[BrCandidate], lo: f64) -> bool {
    let Some(best) = cands.first() else {
        return false;
    };
    let top: Vec<f64> = cands
        .iter()
        .take(4)
        .filter(|c| c.score_db >= best.score_db - COMB_AMBIGUITY_DB)
        .map(|c| c.br)
        .collect();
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
        (1.0..=MAX_MULTIPLE).contains(&k) && (f - k * g).abs() < (2e-3 * f).min(0.05 * g)
    };
    top.iter().filter(|&&f| on_grid(f)).count() >= 3 && on_grid(top[0]) && top[0] / g >= 1.5
}

/// Score window (dB) of the lines that can make the best one a comb member
/// ([`comb_ambiguous`]).
pub const COMB_AMBIGUITY_DB: f64 = 10.0;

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
            // The fundamental must be a line itself (not only the end of a family descent).
            c.br >= lo
                && c.prominence_db >= best.prominence_db - 8.5
                && k >= 2.0
                && (best.br - k * c.br).abs() < 1e-3 * best.br
                && c.score_db >= best.score_db - FUNDAMENTAL_PREFERENCE_DB
                && !linear_clock
        })
        .min_by(|a, b| a.1.br.total_cmp(&b.1.br))
        .map(|(i, _)| i);
    if let Some(i) = pick {
        cands[..=i].rotate_right(1);
        // The list stays sorted by score: the fundamental takes the best one's score.
        cands[0].score_db = cands[0].score_db.max(best.score_db);
    }
}

/// `br` within 0.1 % of `s/k` (k ≤ 8) or `m·s` (2 ≤ m ≤ 8) for the spacing `s` of two tone
/// lines at least `min_sp` apart: the simple relations of integer-index FSK (the shift is
/// `h·Br`; the envelope beats at multiples of the shift). Looser relations (`m·s/k` with large
/// `m`) are met by almost any rate when two lines are close.
fn commensurate_with_tones(br: f64, tones: &[f64], min_sp: f64) -> bool {
    for (i, a) in tones.iter().enumerate() {
        for b in &tones[i + 1..] {
            let sp = (a - b).abs();
            if sp < min_sp {
                continue;
            }
            for k in 1..=MAX_FAMILY_DIVISOR {
                let k = f64::from(k);
                if (br - sp / k).abs() < 1e-3 * br || (k >= 2.0 && (br - k * sp).abs() < 1e-3 * br)
                {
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

/// Highest harmonic number taken for a multiple ([`is_multiple`], [`comb_multiple`]): with
/// k up to 1024 and a 0.1 % tolerance about one frequency in ten was a "multiple" of a
/// 2.4 Hz line.
pub const MAX_MULTIPLE: f64 = 64.0;

/// `a` within 0.02 % (at most 5 % of `b`) of an integer multiple `k·b`, 1 ≤ k ≤
/// [`MAX_MULTIPLE`] (both are refined lines, accurate to mHz).
fn is_multiple(a: f64, b: f64) -> bool {
    let k = (a / b).round();
    (1.0..=MAX_MULTIPLE).contains(&k) && (a - k * b).abs() < (2e-4 * a).min(0.05 * b)
}

/// Largest `k` of [`exact_multiple`].
pub const MAX_EXACT_MULTIPLE: f64 = 256.0;

/// `a` within 0.005 % of `k·b`, 1 ≤ k ≤ [`MAX_EXACT_MULTIPLE`] (at most 5 % of `b`): the
/// tolerance is tight enough that an unrelated line falls on the grid of `b` by chance less
/// than 3 % of the time (`2·5e-5·k`), so a high multiple of a frame rate (a 1800 Hz line on
/// a 25 Hz sweep, k = 72) is still told from a clock of its own (GSM: 156.25).
fn exact_multiple(a: f64, b: f64) -> bool {
    let k = (a / b).round();
    (1.0..=MAX_EXACT_MULTIPLE).contains(&k) && (a - k * b).abs() < (5e-5 * a).min(0.05 * b)
}

/// As [`is_multiple`] within 0.1 % (at most 5 % of `b`): comb members of the candidate list
/// are not all refined (an unrefined line is off by a fraction of a bin).
fn comb_multiple(a: f64, b: f64) -> bool {
    let k = (a / b).round();
    (1.0..=MAX_MULTIPLE).contains(&k) && (a - k * b).abs() < (1e-3 * a).min(0.05 * b)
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

/// Candidates kept per detector run (before the classification of step 8).
const RUN_CANDIDATES: usize = 12;
/// Candidates refined with Measurement of Freq per run.
const REFINED_CANDIDATES: usize = 4;
/// Candidates reported.
pub const MAX_CANDIDATES: usize = 8;

/// Shortest block of the burst analysis (step 2a), s.
pub const BURST_BLOCK_S: f64 = 1e-3;
/// Least time-bandwidth product `B·T` of a block (step 2a): the power of noise (or of a
/// noise-like modulation) in a block of `B·T` degrees of freedom spreads ≈ 5 dB between its
/// 10th and 99th percentiles at 10, but 16–23 dB at `B·T ≤ 1` — a 1 ms block of a 200 Hz band
/// made steady signals look bursty.
pub const BURST_BLOCK_BT: f64 = 10.0;
/// Least on/off contrast of the block power for a fragment to be bursty, dB (twice the
/// spread of noise at [`BURST_BLOCK_BT`]).
pub const BURST_CONTRAST_DB: f64 = 10.0;
/// Least fraction of the time off for a fragment to be bursty.
pub const MIN_OFF_FRACTION: f64 = 0.15;
/// Most blocks averaged in [`activity`]'s check of a narrow signal's contrast (blocks of
/// [`BURST_BLOCK_BT`] degrees of freedom for its occupied bandwidth).
pub const MAX_DOF_BLOCKS: usize = 8;
/// Below this fraction of the time off, the gaps must keep [`BURST_CONTRAST_DB`] in blocks
/// [`COARSE_BLOCKS`] times longer (the dips of a slow BPSK in full band are off ≈ 25 % of
/// the time and vanish in longer blocks; real gaps do not).
pub const DIP_OFF_FRACTION: f64 = 0.3;
/// See [`DIP_OFF_FRACTION`].
pub const COARSE_BLOCKS: usize = 4;
/// An off gap no longer than this fraction of the shorter of its two neighbouring on-runs is
/// a dip, not a gap (the dips of a linear modulation are short against the signal around
/// them; the gaps of a pulse train or of OOK are as long as the pulses or longer, and with
/// blocks a few ms long a pulse spans only a few blocks: one off block between runs of 2–3
/// must stay a gap).
pub const DIP_RATIO: f64 = 0.25;
/// Shortest typical burst for which the gated run looks for a clock inside the bursts, s
/// (shorter on-runs are pulses or fragments of fades).
pub const MIN_GATED_BURST_S: f64 = 0.05;
/// A line with fewer periods than this per burst (median on-run) is a burst/frame period or
/// a PRF, not a symbol clock (a clock ticks many times within a burst).
pub const MIN_PERIODS_PER_BURST: f64 = 3.0;
/// Depth of the power envelope's line (`|Σ p·e^{−jωt}| / Σ p`) from which a line of a bursty
/// fragment is on/off gating: rectangular gating of duty `d` gives `|sinc d|` (≥ 0.6 for
/// `d ≤ 0.5`), a band-limited PSK clock at most ≈ 0.5 (alternating BPSK), 0.1–0.3 typically.
pub const GATING_DEPTH: f64 = 0.6;
/// Bursts shorter than this, or a duty below [`PULSE_DUTY`], make a pulse train (PRF).
pub const PULSE_MAX_S: f64 = 5e-3;
/// See [`PULSE_MAX_S`].
pub const PULSE_DUTY: f64 = 0.25;
/// Rates below this (Bd) seen only by the envelope are taken for a frame/burst period.
pub const LOW_RATE_BD: f64 = 10.0;
/// A rate below `OBW / FRAME_BW_RATIO` is a frame, sweep or hop period (MFSK-64 at 25 Bd
/// spans ≈ 64·Br, the widest common clock-to-bandwidth ratio).
pub const FRAME_BW_RATIO: f64 = 150.0;
/// A gating-deep line of the power envelope whose 2nd and 3rd harmonics are both below this
/// fraction of it is a smooth keying envelope, not on/off gating (rectangular gating of any
/// duty has a harmonic ≥ ≈ 0.25 of the line; half-sine symbols ≈ 0.01).
pub const SMOOTH_KEYING_RATIO: f64 = 0.1;
/// Least depth of the power envelope's line for "fewer than [`MIN_PERIODS_PER_BURST`]
/// periods per burst" to flag it as gating (a clock line of a bursty signal is shallow).
pub const FEW_PERIODS_DEPTH: f64 = 0.3;
/// Mains frequencies (Hz) and the relative tolerance of a hum line.
pub const MAINS_HZ: [f64; 2] = [50.0, 60.0];
/// See [`MAINS_HZ`].
pub const MAINS_TOL: f64 = 0.005;
/// Half-width (relative) of the band around a mains-frequency line in which the T-7 output's
/// strongest line must be that line to confirm it as a clock.
pub const T7_CONFIRM_SPAN: f64 = 0.1;

/// `f` within [`MAINS_TOL`] of a mains frequency or of its rectifier harmonic (`k·m`, k = 1, 2).
fn is_mains(f: f64) -> bool {
    MAINS_HZ.iter().any(|m| {
        [1.0, 2.0]
            .iter()
            .any(|k| (f - k * m).abs() <= MAINS_TOL * k * m)
    })
}
/// Stationary lines of `z` looked at for tone beats.
const BEAT_LINES: usize = 48;
/// Least prominence of a stationary line of `z` for the tone-beat test, dB.
const BEAT_LINE_PROMINENCE_DB: f64 = 15.0;
/// Span (dB) of the line SNR over which its confidence factor grows from 0 (3 dB below the
/// detection threshold) to 1 (7 dB above it).
pub const LINE_SNR_SPAN_DB: f64 = 10.0;
/// A clock line more than this (dB) below the strongest line, when that line is a burst /
/// pulse rate, is a stray line of its comb unless it is a clock of the run inside the bursts.
pub const GATING_DOMINANCE_DB: f64 = 10.0;
/// A clock within this fraction of a stronger line of another kind takes that kind (the
/// detectors see one line slightly apart).
pub const NEAR_KIND_REL: f64 = 5e-3;
/// A best clock below this confidence is not credible: "no clock found" with the note.
pub const MIN_CREDIBLE_CONFIDENCE: f64 = 0.1;

/// Share of the band's power in stationary lines (≥ 15 dB) from which the fragment is taken
/// for steady tones only, with no clock, when the strongest line is their beat (two tones:
/// the beat and its T-7 artefacts).
pub const TONES_ONLY_SHARE: f64 = 0.9;
/// Share of the power in a single stationary line (no other with [`detect::SIGNIFICANT_LINE_SHARE`]) from which
/// there is no clock whatever the lines ([`TONES_ONLY_SHARE`] needs a beat as the strongest).
pub const STEADY_TONES_SHARE: f64 = 0.999;
/// Symbols in the fragment (in the bursts) for full confidence (`√(N/·)` below).
pub const FULL_CONFIDENCE_PERIODS: f64 = 100.0;
/// Unrelated clock lines within this many dB of the best one make a crowd (confidence step 7).
pub const CROWD_DB: f64 = 3.0;
/// This many rivals within [`CROWD_DB`] of the best clock: no clock (a crowd).
pub const CROWD_NO_CLOCK: usize = 4;
/// Confidence factor of a clock seen by the envelope only (both detectors, or T-7 alone — the
/// expected view of a constant-envelope FSK — 1).
pub const SINGLE_DETECTOR_FACTOR: f64 = 0.9;

/// Marks as on the off runs between two on runs that are no longer than [`DIP_RATIO`] of
/// the shorter of the two (run lengths before this pass). `true` if anything changed.
fn close_dips(on: &mut [bool]) -> bool {
    // Runs as (value, start, len).
    let mut runs: Vec<(bool, usize, usize)> = Vec::new();
    for (i, &v) in on.iter().enumerate() {
        match runs.last_mut() {
            Some(r) if r.0 == v => r.2 += 1,
            _ => runs.push((v, i, 1)),
        }
    }
    let mut changed = false;
    for w in runs.windows(3) {
        let (l, g, r) = (w[0], w[1], w[2]);
        if l.0 && !g.0 && r.0 && g.2 as f64 <= DIP_RATIO * l.2.min(r.2) as f64 {
            on[g.1..g.1 + g.2].iter_mut().for_each(|v| *v = true);
            changed = true;
        }
    }
    changed
}

/// Number of on runs and the length of the run a typical on block lies in (the
/// on-time-weighted median: a few stray short runs, noise spikes or fragments of fades, do
/// not shorten a burst structure).
fn on_runs(on: &[bool]) -> (usize, usize) {
    let mut runs = Vec::new();
    let mut len = 0usize;
    for &v in on.iter().chain(std::iter::once(&false)) {
        if v {
            len += 1;
        } else if len > 0 {
            runs.push(len);
            len = 0;
        }
    }
    let n_on: usize = runs.iter().sum();
    runs.sort_unstable();
    let mut acc = 0;
    let typical = runs
        .iter()
        .copied()
        .find(|&r| {
            acc += r;
            2 * acc >= n_on
        })
        .unwrap_or(1);
    (runs.len(), typical)
}

/// Least peak-to-mean ratio of the power spectrum of an on/off mask for [`periodic_mask`]
/// (the mask of noise: about `ln(N/2)`, ≈ 10 for 10⁴ blocks).
pub const PERIODIC_MASK_RATIO: f64 = 100.0;

/// The on/off mask has a periodic pattern: its spectrum (mean removed) has a line
/// [`PERIODIC_MASK_RATIO`] times its mean power.
fn periodic_mask(on: &[bool]) -> bool {
    use rustfft::num_complex::Complex;
    let n = on.len();
    if n < 16 {
        return false;
    }
    let m = on.iter().filter(|&&v| v).count() as f64 / n as f64;
    let mut v: Vec<Complex<f64>> = on
        .iter()
        .map(|&b| Complex::new(f64::from(u8::from(b)) - m, 0.0))
        .collect();
    rustfft::FftPlanner::<f64>::new()
        .plan_fft_forward(n)
        .process(&mut v);
    let p: Vec<f64> = v[1..n / 2].iter().map(|c| c.norm_sqr()).collect();
    let mean = p.iter().sum::<f64>() / p.len().max(1) as f64;
    p.iter().copied().fold(0.0, f64::max) > PERIODIC_MASK_RATIO * mean
}

/// On/off contrast (99th over 10th percentile, dB) of the block powers `db` (dB) averaged
/// `k` at a time; `None` with fewer than 4 such blocks.
fn coarse_contrast(db: &[f64], k: usize) -> Option<f64> {
    let mut c: Vec<f64> = db
        .chunks_exact(k)
        .map(|w| {
            let p = w.iter().map(|d| 10f64.powf(d / 10.0)).sum::<f64>();
            10.0 * (p / k as f64).log10()
        })
        .collect();
    if c.len() < 4 {
        return None;
    }
    c.sort_by(f64::total_cmp);
    let q = |x: f64| c[((c.len() - 1) as f64 * x).round() as usize];
    Some(q(0.99) - q(0.10))
}

/// Burst analysis (module docs, step 2a): `None` for a continuous fragment. Blocks are
/// at least [`BURST_BLOCK_BT`]`/bw` long, so a block's noise power has that many degrees of
/// freedom and steady noise does not swing past the on/off contrast; with the occupied
/// bandwidth `obw` narrower, the contrast must hold in blocks long enough for it.
fn activity(z: &[sa_core::Complex32], sr: f64, bw: f64, obw: Option<f64>) -> Option<Activity> {
    let t = BURST_BLOCK_S.max(BURST_BLOCK_BT / bw.max(1e-9));
    let block = ((sr * t).round() as usize).max(1);
    let nb = z.len() / block;
    if nb < 16 {
        return None;
    }
    let db: Vec<f64> = (0..nb)
        .map(|b| {
            let p = z[b * block..(b + 1) * block]
                .iter()
                .map(|c| f64::from(c.norm_sqr()))
                .sum::<f64>()
                / block as f64;
            10.0 * p.max(1e-30).log10()
        })
        .collect();
    let mut s = db.clone();
    s.sort_by(f64::total_cmp);
    let pct = |q: f64| s[((s.len() - 1) as f64 * q).round() as usize];
    let (off, top) = (pct(0.10), pct(0.99));
    let contrast = top - off;
    if contrast < BURST_CONTRAST_DB {
        return None;
    }
    let thr = off + 0.5 * contrast;
    let mut on: Vec<bool> = db.iter().map(|&d| d >= thr).collect();
    // Close dips (envelope dips of linear modulations, fades): short against the signal on
    // both sides. Merged runs can make further dips short against them: a few passes.
    for _ in 0..4 {
        if !close_dips(&mut on) {
            break;
        }
    }
    // A signal (or noise) narrow against the band has fewer degrees of freedom per block than
    // the band's width gives: its noise swings past the contrast. Real on/off keeps its
    // contrast in blocks long enough for the occupied bandwidth (at most MAX_DOF_BLOCKS).
    if let Some(w) = obw {
        let dof = w * block as f64 / sr;
        if dof < BURST_BLOCK_BT {
            let k = ((BURST_BLOCK_BT / dof).ceil() as usize).clamp(2, MAX_DOF_BLOCKS);
            // (A periodic on/off pattern is no noise even then: short pulses of a narrow signal.)
            if coarse_contrast(&db, k).is_none_or(|c| c < BURST_CONTRAST_DB) && !periodic_mask(&on)
            {
                return None;
            }
        }
    }
    let n_on = on.iter().filter(|&&v| v).count();
    let duty = n_on as f64 / nb as f64;
    if n_on == 0 || 1.0 - duty < MIN_OFF_FRACTION {
        return None;
    }
    // On only at the fragment's edges (filter transients, a signal that starts or stops): no
    // burst structure.
    let first_off = on.iter().position(|&v| !v).unwrap_or(0);
    let last_off = on.iter().rposition(|&v| !v).unwrap_or(0);
    if !on[first_off..=last_off].contains(&true) {
        return None;
    }
    // Off a small part of the time: the dips of a slow linear modulation (an RRC-BPSK passes
    // through zero at its phase reversals) look the same in short blocks; real gaps keep
    // their contrast in blocks COARSE_BLOCKS times longer, the dips are averaged away.
    if 1.0 - duty < DIP_OFF_FRACTION
        && coarse_contrast(&db, COARSE_BLOCKS).is_none_or(|c| c < BURST_CONTRAST_DB)
    {
        return None;
    }
    let (runs, typical) = on_runs(&on);
    let median_on_s = typical as f64 * block as f64 / sr;
    Some(Activity {
        duty,
        median_on_s,
        runs,
        contrast_db: contrast,
        block,
        edge: block.min((0.005 * sr).round() as usize).max(1),
        on,
    })
}

/// `|(1/N)·Σ p[n]·e^{−j2πfn/sr}|`, the largest over `f` and `f ± ⅓` of a bin of the
/// fragment (the line frequency is known to a fraction of a bin); one pass over `p`.
fn line_coef(p: &[f32], sr: f64, f: f64) -> f64 {
    use sa_dsp::fir::C64;
    let n = p.len();
    if n == 0 {
        return 0.0;
    }
    let bin = sr / n as f64;
    let offs = [-1.0 / 3.0, 0.0, 1.0 / 3.0];
    let step: Vec<C64> = offs
        .iter()
        .map(|d| {
            let w = std::f64::consts::TAU * (f + d * bin) / sr;
            C64::new(w.cos(), -w.sin())
        })
        .collect();
    let mut rot = [C64::new(1.0, 0.0); 3];
    let mut acc = [C64::new(0.0, 0.0); 3];
    for (i, &v) in p.iter().enumerate() {
        let v = f64::from(v);
        for k in 0..3 {
            acc[k] += rot[k] * v;
            rot[k] *= step[k];
        }
        if i % 1024 == 1023 {
            for r in &mut rot {
                *r /= r.norm();
            }
        }
    }
    acc.iter().map(|a| a.norm() / n as f64).fold(0.0, f64::max)
}

/// Segment length (s) of the spectrum [`stationary_lines`] are found in, in fragments of
/// [`STATIONARY_LONG_S`] or more: a tone drifting slowly (0.05 Hz/s over 30 s) stays a line,
/// which it is not in the fragment's full resolution (its spread `drift·T` grows with the
/// length, the bin `1/T` shrinks).
pub const STATIONARY_SEG_S: f64 = 2.0;
/// Shortest fragment (s) whose stationary lines are looked for in [`STATIONARY_SEG_S`]
/// segments; shorter ones use their full resolution.
pub const STATIONARY_LONG_S: f64 = 15.0;

/// Stationary lines of `z` (frequency, amplitude) for the tone-beat test.
fn stationary_lines(z: &[sa_core::Complex32], c: &RunCtx, band: (f64, f64)) -> Vec<(f64, f64)> {
    let x: Samples = z.to_vec().into();
    let long = c.n as f64 >= STATIONARY_LONG_S * c.sr;
    let fft = if long {
        c.wp.fft_size.min(
            ((c.sr * STATIONARY_SEG_S) as usize)
                .next_power_of_two()
                .max(16),
        )
    } else {
        c.wp.fft_size
    };
    welch_lines(&x, (0, c.n), c, fft, band).0
}

/// Lines (frequency, amplitude) of `x[range]` in a Welch spectrum of `fft`-sample segments,
/// and its segment bin (Hz).
fn welch_lines(
    x: &Samples,
    range: (usize, usize),
    c: &RunCtx,
    fft: usize,
    band: (f64, f64),
) -> (Vec<(f64, f64)>, f64) {
    let wp = WelchParams {
        fft_size: fft,
        ..c.wp
    };
    let Ok(s) = spectrum::welch(x, range, c.sr, &wp, &sa_dsp::no_progress) else {
        return (Vec::new(), c.sr / fft.max(1) as f64);
    };
    let seg_bin = c.sr / s.seg_len as f64;
    let lines = s
        .peaks_by(
            BEAT_LINES,
            Some(band),
            Some(2.0 * seg_bin),
            spectrum::PeakRanking::Level,
            BEAT_LINE_PROMINENCE_DB,
        )
        .iter()
        .map(|p| (p.freq, 10f64.powf(p.level_db / 20.0)))
        .collect();
    (lines, seg_bin)
}

/// Shortest fragment (s) whose tone-beat test also runs per [`STATIONARY_SEG_S`] segment
/// ([`SegmentLines`]): tones drifting together (0.1 Hz/s) beat at a steady rate, but smear
/// over many bins of a long spectrum, so their beat is not predicted from it.
pub const BEAT_SEGMENTS_MIN_S: f64 = 4.0;
/// Most segments of [`BEAT_SEGMENTS_MIN_S`]'s test (evenly spread over the fragment).
pub const BEAT_SEGMENTS_MAX: usize = 16;

/// Sample range of a segment and its stationary lines (frequency, amplitude).
type SegmentLine = ((usize, usize), Vec<(f64, f64)>);

/// Stationary lines of `z` in [`STATIONARY_SEG_S`] segments (fragments of
/// [`BEAT_SEGMENTS_MIN_S`] or more): a tone drifting by `0.1 Hz/s` moves 0.2 Hz in one, less
/// than its ≈ 2 Hz bin (Welch over half-segments).
struct SegmentLines {
    /// Sample range and lines of each segment.
    segs: Vec<SegmentLine>,
    /// Bin of the segments' spectra, Hz.
    bin: f64,
}

fn segment_lines(z: &[sa_core::Complex32], c: &RunCtx, band: (f64, f64)) -> Option<SegmentLines> {
    let len = (STATIONARY_SEG_S * c.sr) as usize;
    if (c.n as f64) < BEAT_SEGMENTS_MIN_S * c.sr || len < 64 {
        return None;
    }
    let count = c.n / len;
    let used = count.min(BEAT_SEGMENTS_MAX);
    let fft = c.wp.fft_size.min(prev_pow2(len / 2).max(16));
    let x: Samples = z.to_vec().into();
    let mut segs = Vec::with_capacity(used);
    let mut bin = c.sr / fft as f64;
    for k in 0..used {
        let s = (k * count / used) * len;
        let (lines, b) = welch_lines(&x, (s, s + len), c, fft, band);
        bin = b;
        segs.push(((s, s + len), lines));
    }
    Some(SegmentLines { segs, bin })
}

/// Largest power of two `≤ v` (1 for `v` = 0).
fn prev_pow2(v: usize) -> usize {
    if v <= 1 {
        1
    } else {
        1 << (usize::BITS - 1 - v.leading_zeros())
    }
}

/// The run inside the bursts' view for the tone-beat test (bursty fragments): two tones
/// keyed together beat inside each burst, but the lines of the whole `z` are the gating's
/// comb, and the power envelope's line is the comb's too.
struct GatedBeat {
    /// Power envelope `|z|²` zeroed outside the bursts, each burst's own mean removed (no
    /// gating comb).
    power: Vec<f32>,
    /// Mean power inside the bursts.
    mean: f64,
    /// `n / n_on`: a gated coefficient over the fragment times this is the in-burst one.
    scale: f64,
    /// Stationary lines of `z` inside the bursts (Welch segments no longer than a burst),
    /// amplitudes inside the bursts.
    lines: Vec<(f64, f64)>,
    /// Tolerance unit of the beat test (a quarter of the segments' bin: interpolated peaks).
    bin: f64,
}

/// [`GatedBeat`] of a bursty fragment (`None` if the bursts are shorter than 64 samples).
fn gated_beat(
    z: &[sa_core::Complex32],
    power: &[f32],
    a: &Activity,
    c: &RunCtx,
    band: (f64, f64),
) -> Option<GatedBeat> {
    let mask = sample_mask(a, c.n);
    let n_on = mask.iter().filter(|&&m| m).count();
    let fft =
        c.wp.fft_size
            .min(prev_pow2((a.median_on_s * c.sr) as usize));
    if n_on == 0 || fft < 64 {
        return None;
    }
    let scale = c.n as f64 / n_on as f64;
    let x: Samples = z
        .iter()
        .zip(&mask)
        .map(|(&v, &on)| {
            if on {
                v
            } else {
                sa_core::Complex32::new(0.0, 0.0)
            }
        })
        .collect::<Vec<_>>()
        .into();
    let (lines, bin) = welch_lines(&x, (0, c.n), c, fft, band);
    let lines = lines
        .into_iter()
        .map(|(f, v)| (f, v * scale.sqrt()))
        .collect();
    let mean = power
        .iter()
        .zip(&mask)
        .filter(|(_, m)| **m)
        .map(|(&v, _)| f64::from(v))
        .sum::<f64>()
        / n_on as f64;
    let mut p = power.to_vec();
    gate_output(&mut p, &mask, 2 * a.edge);
    Some(GatedBeat {
        power: p,
        mean,
        scale,
        lines,
        bin: 0.25 * bin,
    })
}

/// The predicted beat `pred` explains a power-envelope coefficient `cm` (within a factor
/// 0.5…4: FSK tones that alternate predict a beat the envelope does not have).
fn beat_explains(pred: f64, cm: f64) -> bool {
    pred > 0.0 && pred >= 0.5 * cm && pred <= 4.0 * cm
}

/// Sum of `aᵢ·aⱼ` over the pairs of stationary lines spaced `f` (within 0.1 % or 2 bins)
/// with `aᵢ·aⱼ ≥ min_pair`: the coefficient their beats give the power envelope `|z|²` at
/// `f`.
fn beat_prediction(lines: &[(f64, f64)], f: f64, bin: f64, min_pair: f64) -> f64 {
    let tol = (1e-3 * f).max(2.0 * bin);
    let mut sum = 0.0;
    for (i, a) in lines.iter().enumerate() {
        for b in &lines[i + 1..] {
            if ((a.0 - b.0).abs() - f).abs() <= tol && a.1 * b.1 >= min_pair {
                sum += a.1 * b.1;
            }
        }
    }
    sum
}

/// Clock lines at an intermodulation product `|m·b₁ ± n·b₂|` (`m, n ∈ {1, 2}`, within 0.1 %
/// or 2 bins) of two tone-beat lines `b₁ ≠ b₂` and scoring below the stronger are tone beats:
/// the envelope detector `|z|` is not quadratic, and the beats of steady tones mix (tones
/// 90 Hz apart and 170 Hz apart give a line at 2·90 − 170 = 10 Hz). `true` if any changed.
fn beat_products(cands: &mut [BrCandidate], bin: f64, sr: f64, protect: &[f64]) -> bool {
    let beats: Vec<(f64, f64)> = cands
        .iter()
        .filter(|c| c.kind == LineKind::ToneBeat)
        .map(|c| (c.br, c.score_db))
        .collect();
    let mixes = [(1.0, 1.0), (2.0, 1.0), (1.0, 2.0)];
    let mut changed = false;
    for c in cands
        .iter_mut()
        .filter(|c| c.kind == LineKind::Clock && !protect.contains(&c.br))
    {
        let f = c.br;
        let tol = (1e-3 * f).max(2.0 * bin);
        // A harmonic of a beat above sr/2 folds back (the detector outputs are sampled).
        let folded = beats
            .iter()
            .any(|&(x, sx)| c.score_db < sx && aliased_harmonic(f, x, sr));
        let hit = folded
            || beats.iter().enumerate().any(|(i, &(x, sx))| {
                beats[i + 1..].iter().any(|&(y, sy)| {
                    c.score_db < sx.max(sy)
                        && mixes.iter().any(|&(m, n)| {
                            ((m * x - n * y).abs() - f).abs() <= tol
                                || (m * x + n * y - f).abs() <= tol
                        })
                })
            });
        if hit {
            c.kind = LineKind::ToneBeat;
            changed = true;
        }
    }
    changed
}

/// Clock lines that are sidebands `B ± y` of a tone-beat line `B` modulated by another listed
/// line `y` (the envelope detector mixes them; BPSK 100 Bd with CWs 380 Hz apart gives 280
/// and 480): about equal scores ([`SIDEBAND_DB`]), both below `B`. Run once, after
/// [`beat_products`]; the modulating lines `y` are returned: the products of the sidebands
/// are tone beats, but not `y` (their difference).
fn beat_sidebands(cands: &mut [BrCandidate], bin: f64) -> Vec<f64> {
    let beats: Vec<(f64, f64)> = cands
        .iter()
        .filter(|c| c.kind == LineKind::ToneBeat)
        .map(|c| (c.br, c.score_db))
        .collect();
    // A beat B modulated by another line y (the envelope detector mixes them): sidebands
    // B ± y of about equal score (|B − y| when y > B), both below B, with y listed.
    let all: Vec<(f64, f64)> = cands.iter().map(|c| (c.br, c.score_db)).collect();
    let near = |a: f64, b: f64| (a - b).abs() <= (1e-3 * a.max(b)).max(2.0 * bin);
    // (lower, upper, y, weaker sideband's score)
    let mut triples: Vec<(f64, f64, f64, f64)> = Vec::new();
    for &(b, sb) in &beats {
        for (i, &(f1, s1)) in all.iter().enumerate() {
            for &(f2, s2) in &all[i + 1..] {
                let (lo, hi) = if f1 < f2 { (f1, f2) } else { (f2, f1) };
                if s1.max(s2) >= sb || (s1 - s2).abs() > SIDEBAND_DB || near(lo, b) || near(hi, b) {
                    continue;
                }
                // y < B: B − y, B + y; y > B: y − B, y + B.
                let y = if near(lo + hi, 2.0 * b) {
                    b - lo
                } else if near(hi - lo, 2.0 * b) {
                    lo + b
                } else {
                    continue;
                };
                if y > 0.0
                    && all
                        .iter()
                        .any(|&(f, _)| !near(f, lo) && !near(f, hi) && near(f, y))
                {
                    triples.push((lo, hi, y, s1.min(s2)));
                }
            }
        }
    }
    // Strongest sidebands first; a modulating line y is no sideband itself (the line y of a
    // pair B ± y is a sideband of B and the sideband B − y: B − y ± B is a weaker
    // second-order pair), and a sideband belongs to one pair (B + y ± B is a pair around
    // B + 2y; [`beat_products`] takes such products).
    triples.sort_by(|x, y| y.3.total_cmp(&x.3));
    let mut sidebands: Vec<f64> = Vec::new();
    let mut modulating: Vec<f64> = Vec::new();
    for (lo, hi, y, _) in triples {
        if modulating.iter().any(|&m| near(m, lo) || near(m, hi))
            || sidebands
                .iter()
                .any(|&s| near(s, y) || near(s, lo) || near(s, hi))
        {
            continue;
        }
        sidebands.extend([lo, hi]);
        modulating.push(y);
    }
    for c in cands
        .iter_mut()
        .filter(|c| c.kind == LineKind::Clock && sidebands.contains(&c.br))
    {
        c.kind = LineKind::ToneBeat;
    }
    cands
        .iter()
        .filter(|c| modulating.iter().any(|&m| near(m, c.br)))
        .map(|c| c.br)
        .collect()
}

/// Sidelines `±k·g` (k ≤ this) the best clock line under a periodic gating is tried as
/// ([`gating_centre`]).
pub const GATING_CENTRE_K: f64 = 2.0;

/// The centre of the comb `f₀ + k·g` (`|sinc(k·d)|` weights for a gating of rate `g` and duty
/// `d`, |k| ≤ 3) among `b + j·g`, |j| ≤ [`GATING_CENTRE_K`]: the one whose neighbourhood best
/// matches that profile on the gated detector output `x`.
fn gating_centre(x: &[f32], sr: f64, b: f64, g: f64, duty: f64) -> f64 {
    let jmax = GATING_CENTRE_K as i32;
    let reach = jmax + 3;
    let w = |k: i32| {
        if k == 0 {
            1.0
        } else {
            let a = std::f64::consts::PI * f64::from(k) * duty;
            (a.sin() / a).abs()
        }
    };
    let amp: Vec<f64> = (-reach..=reach)
        .map(|m| line_coef(x, sr, b + f64::from(m) * g))
        .collect();
    let score = |j: i32| {
        (-3..=3)
            .map(|k| w(k) * amp[(j + k + reach) as usize])
            .sum::<f64>()
    };
    let j = (-jmax..=jmax)
        .max_by(|&p, &q| score(p).total_cmp(&score(q)))
        .unwrap_or(0);
    b + f64::from(j) * g
}

/// Largest score difference (dB) of the two sidebands `B ± y` of a beat in [`beat_products`].
pub const SIDEBAND_DB: f64 = 6.0;

/// The stationary `lines` two of which, with a beat `aᵢ·aⱼ ≥ min_pair`, are spaced as one of
/// the tone-beat lines `beats` (within 0.1 % or 2 bins): strong steady tones seen beating.
fn beating_tones(lines: &[(f64, f64)], beats: &[f64], bin: f64, min_pair: f64) -> Vec<f64> {
    let mut v: Vec<f64> = Vec::new();
    for (i, a) in lines.iter().enumerate() {
        for b in &lines[i + 1..] {
            let d = (a.0 - b.0).abs();
            if a.1 * b.1 >= min_pair
                && beats
                    .iter()
                    .any(|&f| (d - f).abs() <= (1e-3 * f).max(2.0 * bin))
            {
                for t in [a.0, b.0] {
                    if !v.contains(&t) {
                        v.push(t);
                    }
                }
            }
        }
    }
    v
}

/// Least beat `aᵢ·aⱼ` (relative to the mean power) of a pair of stationary lines that can
/// explain a T-7 line as a tone beat.
pub const BEAT_STRONG_PAIR: f64 = 0.1;

/// A single-detector clock more than this (dB) below the strongest tone-beat line, with
/// strong tones beating (two are enough: their distortion products beat too), gets at most
/// [`TONE_GRID_CONFIDENCE`].
pub const BEAT_DOMINANCE_DB: f64 = 15.0;

/// Stationary lines from which steady tones (whose beats are seen) put the clock lines
/// commensurate with their spacings under [`TONE_GRID_CONFIDENCE`].
pub const BEAT_GRID_TONES: usize = 3;

/// Everything step 8 needs to tell a clock from another periodicity.
struct Evidence<'a> {
    /// Power envelope `|z|²` of the analysed signal and its mean (`None` for a PD output).
    power: Option<(&'a [f32], f64)>,
    /// Stationary lines of `z`.
    lines: Vec<(f64, f64)>,
    /// Stationary lines of `z` per segment (long fragments).
    seg_lines: Option<SegmentLines>,
    /// The bursts' view (bursty fragments).
    gated: Option<GatedBeat>,
    /// Envelope lines at a mains frequency that the T-7 output confirms (no hum).
    t7_confirmed: Vec<f64>,
    activity: Option<&'a Activity>,
    obw: Option<f64>,
    /// Rates found to be the frame rate below a strong unrelated high-rate line.
    frames: Vec<f64>,
    /// The user gave the Br range (`min_br` / `max_br`): a line inside it is not flagged as
    /// a burst/frame period or a pulse train (the user knows the rate is there).
    user_range: bool,
    sr: f64,
    bin: f64,
}

/// What a candidate line is (module docs, step 8).
fn classify(c: &BrCandidate, ev: &Evidence<'_>) -> LineKind {
    let f = c.br;
    let envelope_only = c.detector == Detector::Envelope && !c.both;
    if ev.frames.iter().any(|g| (f - g).abs() < 1e-3 * g) {
        return LineKind::BurstFrame;
    }
    // Depth of the power envelope's line at f.
    let depth = ev
        .power
        .map(|(p, mean)| line_coef(p, ev.sr, f) / mean.max(1e-30));
    // Mains hum (50 / 60 Hz, or the 100 / 120 Hz of rectifiers): an envelope line the T-7
    // output does not have (AM leaves the instantaneous frequency alone; a 50 Bd PSK / OOK
    // clock is a rate of it too), and no on/off gating.
    if let Some(d) = depth
        && envelope_only
        && is_mains(f)
        && d < GATING_DEPTH
        && !in_set(&ev.t7_confirmed, f)
    {
        return LineKind::MainsHum;
    }
    let depth = depth.unwrap_or(0.0);
    // On/off gating: a deep line of the power envelope, or fewer than 3 periods per burst of
    // a line that is gating-deep at least in part (two tones beat at most 0.5 deep, so this
    // comes before the beat test).
    let few_periods = ev
        .activity
        .is_some_and(|a| f * a.median_on_s < MIN_PERIODS_PER_BURST);
    // A smooth keying envelope (half-sine symbols: the power envelope is a sinusoid at the
    // symbol rate, no harmonics) is no on/off gating, which has a comb of harmonics: the
    // keying clock of tones keyed in parallel (pseudo-OFDM). Unless steady tones beat there.
    let gating = depth >= GATING_DEPTH || (few_periods && depth >= FEW_PERIODS_DEPTH);
    let smooth = gating
        && ev.power.is_some_and(|(p, mean)| {
            let h = [2.0, 3.0]
                .iter()
                .map(|k| line_coef(p, ev.sr, k * f) / mean.max(1e-30))
                .fold(0.0, f64::max);
            h < SMOOTH_KEYING_RATIO * depth
        });
    if smooth
        && let Some((_, mean)) = ev.power
        && beat_explains(beat_prediction(&ev.lines, f, ev.bin, 0.0), depth * mean)
    {
        return LineKind::ToneBeat;
    }
    if !ev.user_range && gating && !smooth {
        let pulses = match ev.activity {
            Some(a) => a.median_on_s < PULSE_MAX_S || a.duty < PULSE_DUTY,
            // No on/off blocks (pulses shorter than a block): the duty d from the depth
            // (`sinc(d)` for rectangular pulses), the pulse length d/f. Narrow pulses: the
            // line is nearly as strong as the mean (|sinc d| → 1).
            None => depth >= 0.85 || duty_of_depth(depth) / f < PULSE_MAX_S,
        };
        return if pulses {
            LineKind::PulseTrain
        } else {
            LineKind::BurstFrame
        };
    }
    // (Whatever the detector: a beat of steady tones is also a rate of the instantaneous
    // frequency, so T-7 sees it too. The power envelope's line must match the prediction:
    // the tones of FSK/MFSK, which alternate, are lines of `z` whose "beat" is no line of
    // the envelope. Steady signals only: the lines of `z` of a gated tone are the gating's
    // own comb, which "beats" at the gating rate.)
    // A T-7 frame-rate line (a sweep's period: its comb of lines of `z` "beats" at it) stays a
    // frame period.
    let frame_rate =
        (f < LOW_RATE_BD && envelope_only) || ev.obw.is_some_and(|w| f < w / FRAME_BW_RATIO);
    if let Some((_, mean)) = ev.power
        && ev.activity.is_none()
        && !(c.detector != Detector::Envelope && frame_rate && !ev.user_range)
    {
        // Two simultaneous tones beat at their spacing; their predicted beat explains the
        // line if it is of the same size (FSK tones that alternate predict a beat the power
        // envelope does not have).
        let cm = depth * mean;
        // A T-7 line the envelope does not see (a transition rate, also a beat's) is tested
        // against strong pairs only
        // (interferers): many weak stationary lines predict, by chance, some beat of the size
        // of a small envelope coefficient.
        let min_pair = if c.detector == Detector::Envelope || c.both {
            0.0
        } else {
            BEAT_STRONG_PAIR * mean
        };
        let pred = beat_prediction(&ev.lines, f, ev.bin, min_pair);
        if beat_explains(pred, cm) {
            return LineKind::ToneBeat;
        }
        // Per segment (tones drifting together: one line in each segment, a smear in the
        // whole fragment), summed over the segments; strong pairs only (the many weak lines
        // of an MFSK's tones predict, by chance, a beat of the size of its clock line).
        if let Some(sl) = &ev.seg_lines
            && let Some((p, _)) = ev.power
        {
            let (mut pred, mut cm) = (0.0, 0.0);
            for &((s, e), ref lines) in &sl.segs {
                pred += beat_prediction(lines, f, sl.bin, BEAT_STRONG_PAIR * mean);
                cm += line_coef(&p[s..e], ev.sr, f);
            }
            if beat_explains(pred, cm) {
                return LineKind::ToneBeat;
            }
        }
    }
    // Bursty fragments: the same test inside the bursts, for a line with enough periods per
    // burst (two tones keyed together, DTMF).
    if let (Some(g), Some(a)) = (&ev.gated, ev.activity)
        && f * a.median_on_s >= GATED_MIN_PERIODS
        && !(c.detector != Detector::Envelope && frame_rate && !ev.user_range)
    {
        let cm = line_coef(&g.power, ev.sr, f) * g.scale;
        // (Strong pairs only, as in the segments.)
        let min_pair = BEAT_STRONG_PAIR * g.mean;
        if beat_explains(beat_prediction(&g.lines, f, g.bin, min_pair), cm) {
            return LineKind::ToneBeat;
        }
    }
    if ev.user_range {
        return LineKind::Clock;
    }
    if frame_rate {
        return LineKind::BurstFrame;
    }
    LineKind::Clock
}

/// Duty `d` of a rectangular on/off gating whose power envelope's line at its rate has the
/// relative coefficient `depth` = `sin(πd)/(πd)` (bisection; `depth` ≥ 1 gives 0).
fn duty_of_depth(depth: f64) -> f64 {
    let sinc = |d: f64| {
        let a = std::f64::consts::PI * d;
        a.sin() / a
    };
    let (mut lo, mut hi) = (1e-6, 1.0);
    for _ in 0..40 {
        let mid = 0.5 * (lo + hi);
        if sinc(mid) > depth {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    if depth >= 1.0 { 0.0 } else { 0.5 * (lo + hi) }
}

/// Periods per burst from which a line is past the gating comb ([`comb_of_periodicity`]).
pub const COMB_FREE_PERIODS: f64 = 100.0;

/// Least periods per burst of a line of the run inside the bursts to count as its clock
/// ([`gated_clocks`]); fewer, and a line is likely a low harmonic of the burst rate.
pub const GATED_MIN_PERIODS: f64 = 10.0;
/// Lines of the run inside the bursts taken as its clock (the strongest ones).
pub const GATED_TOP: usize = 2;
/// A line of the run inside the bursts with [`GATED_CROWD`] or more other lines of that run
/// within this many dB of it is one of a crowd, not a clock.
pub const GATED_CROWD_DB: f64 = 6.0;
/// See [`GATED_CROWD_DB`].
pub const GATED_CROWD: usize = 3;
/// Tolerance (in units of the burst rate, which [`Activity`] gives to a few %) of a gating
/// sideline in [`gated_clocks`].
pub const GATED_SIDELINE_TOL: f64 = 0.15;
/// Largest `k` of the burst rate `g` for which a line with fewer than
/// [`GATED_MIN_PERIODS`] periods per burst is a member of the gating comb outright.
pub const FEW_PERIODS_MAX_K: f64 = MAX_MULTIPLE;

/// The clock lines of the run inside the bursts (`gated`, sorted by score): of its
/// [`GATED_TOP`] strongest lines with at least [`GATED_MIN_PERIODS`] periods per burst
/// (`on_s` long), those not in a crowd. Only they are spared the gating comb tests
/// ([`comb_of_periodicity`], [`GATING_DOMINANCE_DB`]): the gated detector outputs hold no
/// gating comb, but a weak run still lists stray lines. A line's own gating sidelines
/// (`±k·g`, k ≤ 3, `g` the burst rate: at low duty nearly as strong as the line), its
/// harmonics up to the 3rd and their sidelines are no crowd.
fn gated_clocks(gated: &[BrCandidate], on_s: f64, g: f64) -> Vec<f64> {
    // `o` at `m·c + k·g`, m = 1…3, |k| ≤ 3 (not `c` itself): a harmonic of the line or a
    // sideline of it or of a harmonic.
    let sideline = |c: f64, o: f64| {
        let m = (o / c).round();
        let k = (o - m * c) / g;
        (1.0..=3.0).contains(&m)
            && k.abs().round() <= 3.0
            && (m > 1.0 || k.abs().round() >= 1.0)
            && (k - k.round()).abs() < GATED_SIDELINE_TOL
    };
    let mut v: Vec<BrCandidate> = gated.to_vec();
    v.sort_by(|x, y| y.score_db.total_cmp(&x.score_db));
    v.iter()
        .filter(|c| c.br * on_s >= GATED_MIN_PERIODS)
        .take(GATED_TOP)
        .filter(|c| {
            v.iter()
                .filter(|o| {
                    o.br != c.br
                        && o.score_db >= c.score_db - GATED_CROWD_DB
                        && !sideline(c.br, o.br)
                })
                .count()
                < GATED_CROWD
        })
        .map(|c| c.br)
        .collect()
}

/// `f` within 0.1 % of one of `set`.
fn in_set(set: &[f64], f: f64) -> bool {
    set.iter().any(|&g| (g - f).abs() < 1e-3 * f)
}

/// Score window (dB) of the comb members in [`comb_of_periodicity`].
pub const COMB_MEMBER_DB: f64 = 6.0;

/// A clock line that is a harmonic `k·g` (k ≥ 2) of a line `g` taken for another periodicity
/// is a member of that periodicity's comb (a sweep or a pulse train has strong lines at many
/// multiples of its rate), not a clock, unless it stands out of the comb: no other harmonic of
/// `g` among the candidates, or [`COMB_MEMBER_DB`] over the strongest of them (the symbol
/// clock of a framed signal is a multiple of the frame rate, and much stronger than the
/// frame's other lines).
///
/// In a bursty fragment a line with [`COMB_FREE_PERIODS`] or more periods per burst `L` is
/// past the gating's comb (its `k`-th line falls off as `1/(π·k·g·L)`, ≈ −50 dB there): a
/// clock inside the bursts is not judged as a member even if the comb's first lines are
/// stronger, nor is a clock of the run inside the bursts (`gated`, [`gated_clocks`]). A line
/// with fewer than [`GATED_MIN_PERIODS`] periods per burst at `k ≤` [`FEW_PERIODS_MAX_K`]
/// times a burst / pulse rate is a member even if it stands out of the comb (a low harmonic
/// of the gating).
fn comb_of_periodicity(cands: &mut [BrCandidate], activity: Option<&Activity>, gated: &[f64]) {
    let roots: Vec<(f64, LineKind, f64)> = cands
        .iter()
        .filter(|c| c.kind != LineKind::Clock)
        .map(|c| (c.br, c.kind, c.score_db))
        .collect();
    let snapshot: Vec<BrCandidate> = cands.to_vec();
    let past_gating = |f: f64| activity.is_some_and(|a| f * a.median_on_s >= COMB_FREE_PERIODS);
    for c in cands
        .iter_mut()
        .filter(|c| c.kind == LineKind::Clock && !past_gating(c.br) && !in_set(gated, c.br))
    {
        let few = activity.is_some_and(|a| c.br * a.median_on_s < GATED_MIN_PERIODS);
        for &(g, kind, g_score) in &roots {
            if c.br < 1.5 * g || !comb_multiple(c.br, g) {
                continue;
            }
            if few
                && matches!(kind, LineKind::BurstFrame | LineKind::PulseTrain)
                && (c.br / g).round() <= FEW_PERIODS_MAX_K
            {
                c.kind = kind;
                break;
            }
            // Mains hum has harmonics (100 Hz of rectifiers): a low multiple of the measured
            // hum line, within the line accuracy, is hum whatever else is listed.
            if kind == LineKind::MainsHum && c.br <= 4.5 * g && is_multiple(c.br, g) {
                c.kind = kind;
                break;
            }
            // So has a beat of two tones, below it (the detectors are not linear: unequal
            // tones' instantaneous frequency ripples at 2·b, 3·b…).
            if kind == LineKind::ToneBeat
                && c.br <= 4.5 * g
                && is_multiple(c.br, g)
                && c.score_db < g_score
            {
                c.kind = kind;
                break;
            }
            let strongest_other = snapshot
                .iter()
                .filter(|o| o.br != c.br && o.br >= 1.5 * g && comb_multiple(o.br, g))
                .map(|o| o.score_db)
                .fold(f64::NEG_INFINITY, f64::max);
            if c.score_db < strongest_other + COMB_MEMBER_DB {
                c.kind = kind;
                break;
            }
        }
    }
}

/// A clock line within [`NEAR_KIND_REL`] of a stronger line of another kind is that line seen
/// by the other detector (a PRF seen at 313.00 by the envelope and 312.57 by T-7): it takes
/// its kind. The step-10 line keeps its own.
fn near_periodicity(cands: &mut [BrCandidate], pinned: Option<f64>) {
    let others: Vec<BrCandidate> = cands
        .iter()
        .filter(|c| c.kind != LineKind::Clock)
        .copied()
        .collect();
    for c in cands
        .iter_mut()
        .filter(|c| c.kind == LineKind::Clock && pinned != Some(c.br))
    {
        if let Some(o) = others
            .iter()
            .filter(|o| o.score_db > c.score_db && (o.br - c.br).abs() <= NEAR_KIND_REL * c.br)
            .max_by(|x, y| x.score_db.total_cmp(&y.score_db))
        {
            c.kind = o.kind;
        }
    }
}

/// Refines a candidate that was not refined in its run, on the (ungated) output of its
/// detector.
fn refine_late(
    z: &[sa_core::Complex32],
    c: &RunCtx,
    cand: &mut BrCandidate,
) -> Result<(), OpError> {
    let x: Samples = match cand.detector {
        Detector::Envelope => detect::envelope_from(z, true).into(),
        Detector::MfskClock => {
            detect::mfsk_clock_from(z, c.sr, c.centre, c.smooth, &sa_dsp::no_progress)?.into()
        }
        Detector::Square => return Ok(()),
    };
    let bin = c.sr / c.wp.fft_size.min(c.n) as f64;
    if let Some(m) = measure::line(
        &x,
        (0, c.n),
        c.sr,
        (cand.br - 3.0 * bin, cand.br + 3.0 * bin),
        &sa_dsp::no_progress,
    )? {
        cand.br = m.freq;
        cand.snr_db = Some(m.snr_db);
        cand.uncertainty = Some(m.uncertainty_hz);
    }
    Ok(())
}

/// Most `2h` of an FSK whose X² tone pair [`fsk_tone_pairs`] tells from an MSK pair.
pub const MAX_PAIR_INDEX: f64 = 64.0;
/// Least prominence of the clock line below an X² pair, relative to the pair's (dB).
pub const PAIR_BASE_DB: f64 = 12.0;

/// The X² line pair of an FSK with `2h` integer is spaced `2h·Br` (MSK: `h = ½`, spaced Br):
/// an X² pair spacing that is a multiple `k ≥ 2` of another clock line seen by the
/// envelope / T-7 is the tone pair of such an FSK, and ranks below that line (it stays listed
/// as its harmonic).
fn fsk_tone_pairs(cands: &mut [BrCandidate]) {
    let snapshot: Vec<BrCandidate> = cands.to_vec();
    for c in cands
        .iter_mut()
        .filter(|c| c.kind == LineKind::Clock && c.detector == Detector::Square)
    {
        let base = snapshot
            .iter()
            .filter(|f| {
                f.kind == LineKind::Clock
                    && f.detector != Detector::Square
                    && f.prominence_db >= c.prominence_db - PAIR_BASE_DB
                    && c.br >= 1.5 * f.br
                    && c.br / f.br <= MAX_PAIR_INDEX + 0.5
                    && comb_multiple(c.br, f.br)
            })
            .map(|f| f.score_db)
            .fold(f64::NEG_INFINITY, f64::max);
        if base.is_finite() && c.score_db >= base {
            c.score_db = base - 0.1;
        }
    }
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
        // An I/Q record without an H selection: its whole band, as an explicit full band (the
        // default sr/8 is below a high Br). A real one keeps sr/8: sr/4 lets more noise lines
        // of T-7 into the search inside the bursts, and the analytic image of a strong tone
        // leaves T-7 lines at 2f.
        smooth: detect::default_smooth_hz(
            sr,
            hband.or(matches!(sig.samples, Samples::Complex(_)).then_some(band)),
        ),
        lo,
        hi,
        // The envelope / T-7 of a band of width W has no line above W; a PD output's double
        // half-wave can have lines up to Nyquist.
        reach: if params.hz_scale {
            sr / 2.0
        } else {
            band.1 - band.0
        },
        analytic: !params.hz_scale,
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
    // Bursts / pulses (step 2a): the gated run looks for the clock inside the bursts only,
    // above MIN_PERIODS_PER_BURST periods per burst.
    let obw = if params.hz_scale {
        None
    } else {
        occupied_bw(&z0, sr, band)
    };
    let act = if params.hz_scale {
        None
    } else {
        activity(&z0, sr, band.1 - band.0, obw)
    };
    if progress(0.3).is_break() {
        return Err(OpError::Cancelled);
    }
    // Run on the original signal (X² only if it has no discrete lines: with tone lines, as in
    // integer-index FSK, X² gives the doubled tone spacing).
    let mut cands = run_detectors(
        &z0,
        &ctx,
        carriers_removed.is_empty(),
        None,
        &stage(progress, 0.3, 0.55),
    )?;
    // The run inside the bursts' best lines (step 8: a clock under a burst / pulse comb).
    let mut gated_top: Vec<f64> = Vec::new();
    if let Some(a) = &act {
        let lo_g = lo.max(MIN_PERIODS_PER_BURST / a.median_on_s);
        if lo_g < hi && a.median_on_s >= MIN_GATED_BURST_S {
            let ctx_g = RunCtx { lo: lo_g, ..ctx };
            let gated = run_detectors(
                &z0,
                &ctx_g,
                carriers_removed.is_empty(),
                Some(a),
                &stage(progress, 0.55, 0.65),
            )?;
            gated_top = gated_clocks(&gated, a.median_on_s, a.duty / a.median_on_s);
            merge_run(&mut cands, gated, &[]);
        }
    }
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
                None,
                &stage(progress, 0.65, 0.9),
            )?;
            // New only after the removal, and not a beat of the removed carriers.
            merge_run(&mut cands, clean, &carriers_removed);
        }
    }
    drop(zc);
    cands.sort_by(|x, y| y.score_db.total_cmp(&x.score_db));
    let mut candidates = dedupe(cands);
    // Default range only: a best Br far below the occupied bandwidth is a burst / frame rate
    // (GSM: the TDMA burst rate 1733 Hz in a 270833 Bd, ≈ 210 kHz wide signal) — search again
    // from OBW/4 and add a strong line there that is not a harmonic of the low one; the low
    // one is then the frame rate.
    let mut frames = Vec::new();
    let mut pinned: Option<f64> = None;
    if params.min_br.is_none()
        && params.max_br.is_none()
        && let Some(b) = candidates.first().copied()
        && let Some(obw) = obw
        && b.br < obw / LOW_BR_RATIO
    {
        let lo2 = (obw / 4.0).max(lo);
        if lo2 < hi {
            let ctx2 = RunCtx { lo: lo2, ..ctx };
            let high = run_detectors(
                &z0,
                &ctx2,
                carriers_removed.is_empty(),
                None,
                &sa_dsp::no_progress,
            )?;
            // The strongest line, or its strong sub-harmonic h/2, h/3 (the transitions of a
            // GMSK give a stronger line at 2·Br than at Br).
            let fundamental = |h: BrCandidate| {
                // (The first runs' lines too: a sub-harmonic may be seen only inside bursts.)
                high.iter()
                    .chain(candidates.iter())
                    .filter(|f| f.prominence_db >= HIGH_BR_MIN_PROMINENCE_DB && f.br < h.br)
                    .filter(|f| {
                        let k = (h.br / f.br).round();
                        (2.0..=3.0).contains(&k) && (h.br - k * f.br).abs() < 1e-3 * h.br
                    })
                    .copied()
                    .min_by(|x, y| x.br.total_cmp(&y.br))
                    .unwrap_or(h)
            };
            if let Some(h) = high.first().copied().map(fundamental)
                && h.prominence_db >= HIGH_BR_MIN_PROMINENCE_DB
                && !exact_multiple(h.br, b.br)
            {
                frames.push(b.br);
                // The high line is the clock and the low one its frame rate: it ranks first
                // among the clocks whatever their scores (lines of the frame comb can be
                // stronger than the clock line of a wideband signal, and so can its harmonic);
                // its own score still sets the confidence.
                // (The first run's view of the same line, if any, is kept: it is merged over
                // all runs.)
                let i = match candidates
                    .iter()
                    .position(|c| (c.br - h.br).abs() < 1e-3 * h.br)
                {
                    Some(i) => i,
                    None => {
                        candidates.push(h);
                        candidates.len() - 1
                    }
                };
                candidates[..=i].rotate_right(1);
                pinned = Some(candidates[0].br);
            }
        }
    }
    // Step 8: what each line is (the strongest 2·MAX_CANDIDATES lines).
    candidates.truncate(2 * MAX_CANDIDATES);
    // Envelope lines at a mains frequency that the T-7 output also has (the clock of a 50 Bd
    // PSK or OOK: its symbols move the instantaneous frequency; hum AM leaves it alone).
    let mains: Vec<f64> = candidates
        .iter()
        .filter(|c| c.detector == Detector::Envelope && !c.both && is_mains(c.br))
        .map(|c| c.br)
        .collect();
    let t7_confirmed: Vec<f64> = if mains.is_empty() || params.hz_scale {
        Vec::new()
    } else {
        let x7: Samples =
            detect::mfsk_clock_from(&z0, sr, centre, ctx.smooth, &sa_dsp::no_progress)?.into();
        let mut v = Vec::new();
        for f in mains {
            let m = measure::line(
                &x7,
                (0, n),
                sr,
                ((1.0 - T7_CONFIRM_SPAN) * f, (1.0 + T7_CONFIRM_SPAN) * f),
                &sa_dsp::no_progress,
            )?;
            if m.is_some_and(|m| {
                m.status.is_ok() && (m.freq - f).abs() <= (1e-3 * f).max(2.0 * sr / n as f64)
            }) {
                v.push(f);
            }
        }
        v
    };
    let power: Option<Vec<f32>> =
        (!params.hz_scale).then(|| z0.iter().map(|c| c.norm_sqr()).collect());
    let lines = if params.hz_scale {
        Vec::new()
    } else {
        stationary_lines(&z0, &ctx, band)
    };
    let seg_lines = if params.hz_scale || act.is_some() {
        None
    } else {
        segment_lines(&z0, &ctx, band)
    };
    let gated = match (&act, &power) {
        (Some(a), Some(p)) => gated_beat(&z0, p, a, &ctx, band),
        _ => None,
    };
    let ev = Evidence {
        power: power.as_deref().map(|p| {
            (
                p,
                p.iter().map(|&v| f64::from(v)).sum::<f64>() / p.len().max(1) as f64,
            )
        }),
        lines,
        seg_lines,
        gated,
        t7_confirmed,
        activity: act.as_ref(),
        obw,
        frames,
        user_range: params.min_br.is_some() || params.max_br.is_some(),
        sr,
        bin: sr / fft_size.min(n) as f64,
    };
    let nc = candidates.len().max(1);
    for (k, c) in candidates.iter_mut().enumerate() {
        c.kind = classify(c, &ev);
        if progress(0.9 + 0.05 * k as f32 / nc as f32).is_break() {
            return Err(OpError::Cancelled);
        }
    }
    comb_of_periodicity(&mut candidates, act.as_ref(), &gated_top);
    near_periodicity(&mut candidates, pinned);
    fsk_tone_pairs(&mut candidates);
    // Products mix again (a few passes).
    for _ in 0..3 {
        if !beat_products(&mut candidates, ev.bin, sr, &[]) {
            break;
        }
    }
    let modulating = beat_sidebands(&mut candidates, ev.bin);
    if !modulating.is_empty() {
        for _ in 0..3 {
            if !beat_products(&mut candidates, ev.bin, sr, &modulating) {
                break;
            }
        }
    }
    // Under a burst or pulse comb far stronger than them, clock lines that are no clock of the
    // run inside the bursts (nor step 10's line) are stray lines of the comb or of the noise:
    // they take its kind, and the next clock is the best. They still count as rivals of the
    // best clock (comparable unexplained lines: a crowd).
    let mut stray: Vec<f64> = Vec::new();
    if let Some(s) = candidates
        .iter()
        .max_by(|x, y| x.score_db.total_cmp(&y.score_db))
        .copied()
        && matches!(s.kind, LineKind::PulseTrain | LineKind::BurstFrame)
    {
        for c in candidates.iter_mut().filter(|c| {
            c.kind == LineKind::Clock
                && c.score_db < s.score_db - GATING_DOMINANCE_DB
                && !in_set(&gated_top, c.br)
                && pinned != Some(c.br)
        }) {
            c.kind = s.kind;
            stray.push(c.br);
        }
    }
    // Each line's own score (before step 10's line and `prefer_fundamental` take the best
    // one's): the confidence and the strongest periodicity use it.
    let mut own: Vec<(f64, f64)> = candidates.iter().map(|c| (c.br, c.score_db)).collect();
    let own_of = |own: &[(f64, f64)], c: &BrCandidate| {
        own.iter().find(|o| o.0 == c.br).map_or(c.score_db, |o| o.1)
    };
    let bin = ev.bin;
    // Share of the power held by stationary lines: steady tones only carry no symbols.
    let tone_share = ev.power.map_or(0.0, |(_, mean)| {
        ev.lines.iter().map(|&(_, a)| a * a).sum::<f64>() / mean.max(1e-30)
    });
    let single_tone = ev.power.is_some_and(|(_, mean)| {
        ev.lines
            .iter()
            .filter(|&&(_, a)| a * a >= detect::SIGNIFICANT_LINE_SHARE * mean)
            .count()
            == 1
    });
    // Steady tones whose beats are seen (the tones of the lines flagged as beats).
    let beats: Vec<f64> = candidates
        .iter()
        .filter(|c| c.kind == LineKind::ToneBeat)
        .map(|c| c.br)
        .collect();
    let mut beat_tones = ev.power.map_or_else(Vec::new, |(_, mean)| {
        beating_tones(&ev.lines, &beats, ev.bin, BEAT_STRONG_PAIR * mean)
    });
    // Else as the segments (drifting tones) or the bursts see them: the most tones of one.
    if beat_tones.is_empty()
        && let Some((_, mean)) = ev.power
    {
        let seg = ev.seg_lines.iter().flat_map(|sl| {
            sl.segs
                .iter()
                .map(|(_, l)| beating_tones(l, &beats, sl.bin, BEAT_STRONG_PAIR * mean))
        });
        let gated = ev
            .gated
            .iter()
            .map(|g| beating_tones(&g.lines, &beats, g.bin, BEAT_STRONG_PAIR * g.mean));
        if let Some(v) = seg.chain(gated).max_by_key(Vec::len) {
            beat_tones = v;
        }
    }
    // Two strong tones beating are enough for the dominance cap; the grid cap needs
    // BEAT_GRID_TONES.
    let tones_beating = !beat_tones.is_empty();
    if beat_tones.len() < BEAT_GRID_TONES {
        beat_tones.clear();
    }
    drop(ev);
    drop(power);
    // Step 9: clocks by score, then the other periodicities by score.
    candidates.sort_by(|x, y| {
        (y.kind == LineKind::Clock)
            .cmp(&(x.kind == LineKind::Clock))
            .then(y.score_db.total_cmp(&x.score_db))
    });
    let mut n_clock = candidates
        .iter()
        .filter(|c| c.kind == LineKind::Clock)
        .count();
    // The step-10 line ranks first with the best clock score (as `prefer_fundamental` does);
    // its own score still sets the confidence.
    if let Some(i) = pinned.and_then(|h| candidates[..n_clock].iter().position(|c| c.br == h)) {
        candidates[..=i].rotate_right(1);
        candidates[0].score_db = candidates[..n_clock]
            .iter()
            .map(|c| c.score_db)
            .fold(f64::NEG_INFINITY, f64::max);
    }
    prefer_fundamental(&mut candidates[..n_clock], lo);
    // The reported lines are refined (only the top lines of each run were, before step 8).
    let strongest_i = (0..candidates.len())
        .max_by(|&x, &y| own_of(&own, &candidates[x]).total_cmp(&own_of(&own, &candidates[y])));
    for i in [(n_clock > 0).then_some(0), strongest_i]
        .into_iter()
        .flatten()
    {
        if candidates[i].snr_db.is_none() {
            let was = candidates[i].br;
            refine_late(&z0, &ctx, &mut candidates[i])?;
            let now = candidates[i].br;
            if pinned == Some(was) {
                pinned = Some(now);
            }
            for o in own.iter_mut().filter(|o| o.0 == was) {
                o.0 = now;
            }
            for o in stray.iter_mut().filter(|o| **o == was) {
                *o = now;
            }
        }
    }
    // Under a periodic gating the clock line is a comb `Br + k·g` whose first sidelines are
    // nearly as strong as Br (duty 0.2: −0.6 dB): the best line may be one of them. Its
    // centre is where the comb matches the gating's profile.
    if n_clock > 0
        && let Some(a) = act.as_ref()
        && candidates[0].detector != Detector::Square
    {
        let b = candidates[0];
        let period = a.median_on_s / a.duty.max(1e-9);
        let g = candidates
            .iter()
            .filter(|c| matches!(c.kind, LineKind::BurstFrame | LineKind::PulseTrain))
            .filter(|c| (c.br * period - 1.0).abs() < 0.2)
            .max_by(|x, y| x.score_db.total_cmp(&y.score_db))
            .map(|c| c.br);
        if let Some(g) = g
            && b.br > (GATING_CENTRE_K + 3.0) * g
        {
            let mut x = match b.detector {
                Detector::Envelope => detect::envelope_from(&z0, true),
                _ => detect::mfsk_clock_from(&z0, sr, centre, ctx.smooth, &sa_dsp::no_progress)?,
            };
            gate_output(&mut x, &sample_mask(a, n), 2 * a.edge);
            let c = gating_centre(&x, sr, b.br, g, a.duty);
            if (c - b.br).abs() > 0.5 * g {
                let xs: Samples = x.into();
                if let Some(m) = measure::line(
                    &xs,
                    (0, n),
                    sr,
                    (c - 0.4 * g, c + 0.4 * g),
                    &sa_dsp::no_progress,
                )? && m.status.is_ok()
                {
                    let now = m.freq;
                    candidates[0].br = now;
                    candidates[0].snr_db = Some(m.snr_db);
                    candidates[0].uncertainty = Some(m.uncertainty_hz);
                    for o in own.iter_mut().filter(|o| o.0 == b.br) {
                        o.0 = now;
                    }
                    // The centre's own entry (under another kind) goes.
                    let mut i = 1;
                    while i < candidates.len() {
                        if (candidates[i].br - now).abs() < 1e-3 * now {
                            candidates.remove(i);
                            if i < n_clock {
                                n_clock -= 1;
                            }
                        } else {
                            i += 1;
                        }
                    }
                }
            }
        }
    }
    drop(z0);
    let (clocks, others) = candidates.split_at(n_clock);
    let strongest = strongest_i.map(|i| candidates[i]);
    // Periodicities a clock can be gated by: its sidelines at ±k·g are no rivals.
    let gating: Vec<f64> = others
        .iter()
        .filter(|c| matches!(c.kind, LineKind::PulseTrain | LineKind::BurstFrame))
        .map(|c| c.br)
        .collect();
    // Time the signal is on: a burst's clock ticks only inside the bursts.
    let on_dur = dur * act.as_ref().map_or(1.0, |a| a.duty);
    let mut confidence = clocks.first().map_or(0.0, |b| {
        let b_score = own_of(&own, b);
        let thr = line_threshold_db((hi - lo).max(bin) / bin) + MULTI_DETECTOR_DB;
        let snr = b.snr_db.unwrap_or(b.prominence_db);
        let s_line = ((snr - (thr - 3.0)) / LINE_SNR_SPAN_DB).clamp(0.0, 1.0);
        let s_len = (b.br * on_dur / FULL_CONFIDENCE_PERIODS)
            .clamp(0.0, 1.0)
            .sqrt();
        let s_u = match b.uncertainty {
            Some(u) if u > 1e-3 * b.br => 0.7,
            _ => 1.0,
        };
        // T-7 alone is the expected view of a constant-envelope FSK; an envelope line alone
        // is less specific (beats, hum, AM).
        let s_agree = if b.both || b.detector != Detector::Envelope {
            1.0
        } else {
            SINGLE_DETECTOR_FACTOR
        };
        // Competitors: unrelated clock candidates, and sub-multiples of Br (a different,
        // lower fundamental); harmonics k·Br of the best are consistent with it.
        // Not rivals either: a line within 1 % of Br (the same clock seen slightly apart by
        // the other detector), a symmetric pair Br ± d (sidelines of a clock modulated by a
        // frame or pattern) and Br ± k·g, k = ½, 1, 2, 3, for a burst / pulse rate g (gating
        // sidelines; ½: a rate g measured on bursts that alternate in two kinds).
        let sideline = |c: &BrCandidate| {
            let d = c.br - b.br;
            let tol = 1e-3 * b.br;
            clocks
                .iter()
                .any(|o| (o.br - (b.br - d)).abs() < tol && (o.br - c.br).abs() > 1e-6)
                || gating.iter().any(|&g| {
                    [0.5, 1.0, 2.0, 3.0]
                        .iter()
                        .any(|&k| (d.abs() - k * g).abs() < tol.max(2.0 * bin))
                })
        };
        let rivals: Vec<f64> = clocks
            .iter()
            .skip(1)
            .chain(others.iter().filter(|c| stray.contains(&c.br)))
            .filter(|c| {
                !(c.br > b.br && related(c.br, b.br))
                    && !aliased_harmonic(c.br, b.br, sr)
                    && (c.br - b.br).abs() >= 0.01 * b.br
                    && !sideline(c)
            })
            .map(|c| b_score - own_of(&own, c))
            .collect();
        let margin = rivals.iter().copied().fold(20.0, f64::min);
        // Comb: the top lines lie on a grid g with Br a multiple of it — Br is ambiguous.
        let margin = if comb_ambiguous(clocks, lo) {
            0.0
        } else {
            margin
        };
        // A crowd of comparable unrelated lines (OFDM, noise-like signals) is no clock.
        let crowd = rivals.iter().filter(|&&m| m < CROWD_DB).count();
        let s_crowd = if crowd >= CROWD_NO_CLOCK {
            0.0
        } else {
            1.0 / (1.0 + 0.25 * crowd.saturating_sub(1) as f64)
        };
        let mut c = s_line
            * s_len
            * s_u
            * s_agree
            * s_crowd
            * (0.5 + 0.5 * (margin / COMB_MEMBER_DB).clamp(0.0, 1.0));
        // Integer-index FSK: its tone lines lie on a grid commensurate with Br, and the
        // envelope also sees lines at multiples of that grid — the line structure alone cannot
        // tell Br from them. (A T-7 line is a frequency transition rate: alternating tones do
        // not beat.)
        if b.detector != Detector::MfskClock && commensurate_with_tones(b.br, &tone_lines, lo) {
            c = c.min(TONE_GRID_CONFIDENCE);
        }
        // Steady tones that beat (CW interferers): a rate the envelope sees that is
        // commensurate with their spacings may be one of their beats' products.
        if (b.detector != Detector::MfskClock || b.both)
            && commensurate_with_tones(b.br, &beat_tones, lo)
        {
            c = c.min(TONE_GRID_CONFIDENCE);
        }
        // A line of one detector far below the beats of such tones may be one of their
        // higher products (as GATING_DOMINANCE_DB under a burst comb).
        let strongest_beat = clocks
            .iter()
            .chain(others)
            .filter(|o| o.kind == LineKind::ToneBeat)
            .map(|o| own_of(&own, o))
            .fold(f64::NEG_INFINITY, f64::max);
        if tones_beating && !b.both && b_score < strongest_beat - BEAT_DOMINANCE_DB {
            c = c.min(TONE_GRID_CONFIDENCE);
        }
        c
    });
    let mut best = clocks.first().copied();
    // Steady tones only: the strongest line is their beat and the tones hold the power (a slow
    // FSK's alternating tones hold it too, but do not beat).
    // One steady tone with all but 0.1 % of the power: nothing carries symbols (the T-7 lines of
    // a clean tone are the ripple of its analytic image, at 2f and its aliases). (Two or more
    // lines with that share may be an FSK's alternating tones.)
    // (Not under a clock line fully trusted by both detectors: the clock of a low-index PM,
    // 0.1 rad, whose residual carrier holds 99 % of the power.)
    let strong_clock = clocks.first().is_some_and(|b| {
        b.both
            && b.snr_db.unwrap_or(b.prominence_db)
                >= line_threshold_db((hi - lo).max(bin) / bin) + MULTI_DETECTOR_DB - 3.0
                    + LINE_SNR_SPAN_DB
    });
    let tones_only = (tone_share >= STEADY_TONES_SHARE && single_tone && !strong_clock)
        || (tone_share >= TONES_ONLY_SHARE
            && strongest.is_some_and(|s| s.kind == LineKind::ToneBeat));
    if confidence < MIN_CREDIBLE_CONFIDENCE || tones_only {
        best = None;
        confidence = 0.0;
    }
    let periodicity = if best.is_none() { strongest } else { None };
    // Report up to MAX_CANDIDATES: the best clocks, and room for the strongest other lines.
    let keep_clocks = clocks
        .len()
        .min(MAX_CANDIDATES.saturating_sub(others.len().min(MAX_CANDIDATES / 4)));
    let mut list: Vec<BrCandidate> = clocks[..keep_clocks].to_vec();
    list.extend(others.iter().take(MAX_CANDIDATES - keep_clocks).copied());
    let _ = progress(1.0);
    Ok(AdpResult {
        best,
        confidence,
        candidates: list,
        periodicity,
        activity: act,
        range: (a, b),
        band,
        carriers_removed,
    })
}

/// Add the candidates of a further run: a line within 0.1 % of a known one replaces it if it
/// scores higher; a new one is added unless it matches the spacing of `removed` carriers.
fn merge_run(cands: &mut Vec<BrCandidate>, run: Vec<BrCandidate>, removed: &[f64]) {
    for c in run {
        if let Some(o) = cands.iter_mut().find(|o| (o.br - c.br).abs() < 1e-3 * c.br) {
            if c.score_db > o.score_db {
                *o = c;
            }
        } else if !matches_spacing(c.br, removed) {
            cands.push(c);
        }
    }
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
    fn duty_from_depth() {
        for d in [0.05, 0.2, 0.45, 0.6] {
            let a = std::f64::consts::PI * d;
            assert!((duty_of_depth(a.sin() / a) - d).abs() < 1e-6, "{d}");
        }
        assert_eq!(duty_of_depth(1.0), 0.0);
    }

    #[test]
    fn periodic_masks() {
        let pulses: Vec<bool> = (0..4000).map(|i| i % 9 < 3).collect();
        assert!(periodic_mask(&pulses));
        // A random mask (LCG) is not periodic.
        let mut s = 7u64;
        let noise: Vec<bool> = (0..4000)
            .map(|_| {
                s = s
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (s >> 33) % 5 < 2
            })
            .collect();
        assert!(!periodic_mask(&noise));
    }

    #[test]
    fn aliased_harmonics() {
        // 2400 Bd at 8000 Hz: 2·Br = 4800 is seen at 3200 Hz, 3·Br = 7200 at 800 Hz.
        assert!(aliased_harmonic(3200.0, 2400.0, 8000.0));
        assert!(aliased_harmonic(800.0, 2400.0, 8000.0));
        // An in-band harmonic is not an aliased one; nor is an unrelated line.
        assert!(!aliased_harmonic(2400.0, 1200.0, 8000.0));
        assert!(!aliased_harmonic(3100.0, 2400.0, 8000.0));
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
