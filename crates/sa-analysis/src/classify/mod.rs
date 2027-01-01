//! Auto-classifier (K-1…K-4): one quick report on a selection — occupied band, Br, carrier
//! or tones, n-Ary, OFDM numerology — and the most probable signal class with a ranked list
//! of the others, each with a confidence and the evidence behind it.
//!
//! # Procedure
//! The classifier is a documented rule set over a feature vector, not a trained model (there
//! are far too few labelled recordings). Every rule rests on a physical property that the
//! synthetic tests (`tests/k_classify.rs`, `tests/slow_k_classify.rs`) check.
//!
//! 1. **Selection** (K-2, [`select`]): explicit V / H markers win; without them the band of
//!    the strongest signal and the most active stretch of at most
//!    [`ClassifyParams::max_segment_s`] are chosen and reported (a longer explicit V selection
//!    is cut to its most active stretch of that length). Non-finite samples count as 0.
//! 2. **Cheap features** ([`features`]): the averaged spectrum of the segment (noise floor,
//!    in-band SNR, SP-1 occupied bandwidth, the active band holding 99 % of the power above the
//!    floor, flatness, discrete lines and their share of the power, mirror symmetry about the
//!    strongest line) and the analytic signal of the band (envelope kurtosis over the on
//!    blocks, noise-corrected; on/off duty, bursts; 20 ms level spread; spread of the
//!    frequency centroid of short frames; linear sweeps of that centroid = chirps).
//! 3. **Tools**, only where the cheap features make them relevant (each one's cost is
//!    reported in [`ClassifyResult::timings`]):
//!    * ADP ([`crate::measure::adp`], B-2) on the first [`ADP_MAX_S`] s — always (Br, its
//!      confidence, and the kind of the strongest periodicity: pulse train, burst/frame, hum,
//!      tone beat);
//!    * X^N `--auto` ([`crate::involution::auto_with`], H-4) on [`XN_MAX_S`] s with ADP's Br
//!      — for a single-carrier hump: not a lone tone, not noise-like (envelope kurtosis below
//!      [`XN_MAX_KURTOSIS`] or a clock found), not pulsed;
//!    * AOF ([`crate::fsk::aof`], A-1…A-3) on [`AOF_MAX_S`] s — for a near-constant envelope
//!      (kurtosis below [`AOF_MAX_KURTOSIS`]), or when X^N saw an FSK-like pair of tones;
//!    * the order of the data on the equalized symbols ([`symbol_order`], PhasePlane's blind
//!      equalizer, P-46) — when X^N's line is that of periodic symbols
//!      ([`rules::periodic_symbols`]: a serial-tone modem's sync and probes), else to check
//!      the order of an X⁸ line or of a weak or not-high X⁴ line
//!      ([`rules::line_symbols_at`]: QAM-32's first line is at X⁸, a rect PSK-8 at 4 samples
//!      per symbol has an X⁴ line). One demodulation of the fragment: 116–844 ms on real
//!      records (release build), on the classifier's job thread like every tool, cancellable
//!      through its progress;
//!    * Find CT and ADP for OFDM ([`crate::ofdm`], O-1…O-11) on [`CT_MAX_S`] s — for a wide
//!      ([`CT_MIN_BW_HZ`]), Gaussian-like (kurtosis ≥ [`CT_MIN_KURTOSIS`]), line-less band;
//!    * pseudo-OFDM ([`crate::ofdm::pseudo_ofdm`], O-35) — for a comb of at least 3 lines in
//!      the band, or a Gaussian-like band without a CP structure;
//!    * Multitone grid ([`crate::multitone`], T-25, K-6) on the same fragment and under the
//!      same condition — on/off-keyed tones on an orthogonal grid (OFDM without a CP); its
//!      band is the tool's own occupied band within the classifier's band
//!      ([`crate::multitone::multitone_within`]: the keying sidelobes a high SNR adds to the
//!      classifier's band would make the grid read weak).
//! 4. **Rules** ([`rules`]): every class gets a *support* 0…1 from its defining evidence,
//!    capped by how specific that evidence is (a class that rests on the absence of things —
//!    noise-like, analog — never gets a high support).
//! 5. **Confidence** (K-4): the support of a class times `1 − ½·s₂/s₁`-type rivalry
//!    (`conf = s·(1 − κ·min(1, s_rival/s))`, `κ` ½ against an unrelated rival, ¼ against a
//!    related one: FSK-2 / MSK, PSK / QAM, CP-OFDM / multitone, noise / noise-like). When the
//!    best confidence is below [`UNKNOWN_BELOW`] the answer is **unknown**. A wrong class is
//!    meant to stay at or below 0.45 (the B-2 rule): a class without its specific
//!    confirmation is capped at [`rules::GUESS_CAP`]; the confirmations are listed per class
//!    in [`rules`] (ADP's clock agreeing with the X^N Br, two AOF tones with an ADP clock, a
//!    reliable CP triangle, a PRF with gating or linear sweeps, a lone carrier, AM sidebands,
//!    an in-band SNR below 1 dB for noise, a comb clocked on its envelope).

pub mod features;
pub mod hump;
mod report;
pub mod rules;
pub mod select;
pub mod symbol_order;

use std::time::Instant;

use sa_core::{Samples, Selection, Signal, SignalKind};
use sa_dsp::progress::{Progress, stage};
use serde::Serialize;

pub use features::{Features, Occupied, SpecLine};

pub use rules::{GUESS_CAP, UNKNOWN_BELOW};

use crate::measure::{self, AdpParams, LineKind};
use crate::ofdm::OfdmReliability;
use crate::ops::OpError;

/// Longest fragment of ADP, s.
pub const ADP_MAX_S: f64 = 30.0;
/// Longest fragment of X^N, s.
pub const XN_MAX_S: f64 = 8.0;
/// Longest fragment of AOF, s.
pub const AOF_MAX_S: f64 = 10.0;
/// Longest fragment of Find CT and pseudo-OFDM, s.
pub const CT_MAX_S: f64 = 20.0;
/// X^N runs below this envelope kurtosis (or with an ADP clock).
pub const XN_MAX_KURTOSIS: f64 = 1.85;
/// AOF runs below this envelope kurtosis.
pub const AOF_MAX_KURTOSIS: f64 = 1.6;
/// Find CT runs from this envelope kurtosis on.
pub const CT_MIN_KURTOSIS: f64 = 1.6;
/// Find CT needs an active band at least this wide, Hz.
pub const CT_MIN_BW_HZ: f64 = 300.0;
/// Shortest segment analysed, samples.
pub const MIN_SAMPLES: usize = 256;

/// Signal classes (K-1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SignalClass {
    /// Noise only, no signal.
    Noise,
    /// CW / an unmodulated carrier.
    Cw,
    /// Analog: AM, or SSB / voice-like.
    Analog,
    /// FSK with two tones.
    Fsk2,
    /// MFSK (N tones).
    Mfsk,
    /// MSK / GMSK.
    Msk,
    /// PSK (BPSK, QPSK, 8-PSK…, OQPSK as "MSK/OQPSK-like").
    Psk,
    /// QAM.
    Qam,
    /// OFDM with a cyclic prefix.
    Ofdm,
    /// Parallel multitone (VFT, pseudo-OFDM comb).
    Multitone,
    /// Pulsed / radar (pulse trains, chirps).
    Pulsed,
    /// Noise-like / spread: wideband, no lines, no structure found.
    NoiseLike,
    /// The evidence is weak or contradictory.
    Unknown,
}

impl SignalClass {
    /// Every class, in report order.
    pub const ALL: [SignalClass; 13] = [
        SignalClass::Noise,
        SignalClass::Cw,
        SignalClass::Analog,
        SignalClass::Fsk2,
        SignalClass::Mfsk,
        SignalClass::Msk,
        SignalClass::Psk,
        SignalClass::Qam,
        SignalClass::Ofdm,
        SignalClass::Multitone,
        SignalClass::Pulsed,
        SignalClass::NoiseLike,
        SignalClass::Unknown,
    ];

    /// Generic English name.
    pub fn name(self) -> &'static str {
        match self {
            SignalClass::Noise => "Noise / no signal",
            SignalClass::Cw => "CW / carrier",
            SignalClass::Analog => "Analog (AM / SSB voice-like)",
            SignalClass::Fsk2 => "FSK-2",
            SignalClass::Mfsk => "MFSK",
            SignalClass::Msk => "MSK/GMSK",
            SignalClass::Psk => "PSK",
            SignalClass::Qam => "QAM",
            SignalClass::Ofdm => "CP-OFDM",
            SignalClass::Multitone => "Parallel multitone",
            SignalClass::Pulsed => "Pulsed / radar",
            SignalClass::NoiseLike => "Noise-like / spread",
            SignalClass::Unknown => "Unknown",
        }
    }

    /// Short machine name (`snake_case`, as in JSON).
    pub fn key(self) -> &'static str {
        match self {
            SignalClass::Noise => "noise",
            SignalClass::Cw => "cw",
            SignalClass::Analog => "analog",
            SignalClass::Fsk2 => "fsk2",
            SignalClass::Mfsk => "mfsk",
            SignalClass::Msk => "msk",
            SignalClass::Psk => "psk",
            SignalClass::Qam => "qam",
            SignalClass::Ofdm => "ofdm",
            SignalClass::Multitone => "multitone",
            SignalClass::Pulsed => "pulsed",
            SignalClass::NoiseLike => "noise_like",
            SignalClass::Unknown => "unknown",
        }
    }
}

/// Parameters of [`classify`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct ClassifyParams {
    /// Longest segment analysed, s (K-2): the automatic one, and the most active stretch of
    /// an explicit V selection that is longer.
    pub max_segment_s: f64,
}

impl Default for ClassifyParams {
    fn default() -> Self {
        ClassifyParams {
            max_segment_s: 30.0,
        }
    }
}

/// What was analysed and how it was chosen (K-2).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Chosen {
    /// Samples `[start, end)` of the record.
    pub range: (usize, usize),
    /// The same in seconds.
    pub time_s: (f64, f64),
    /// H band, Hz.
    pub band: (f64, f64),
    /// The band was chosen automatically.
    pub band_auto: bool,
    /// The segment was chosen automatically (also when a too-long explicit selection was cut
    /// to its most active stretch).
    pub segment_auto: bool,
    /// How (one line each).
    pub notes: Vec<String>,
}

/// ADP summary (B-2).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AdpSummary {
    /// Br of the best clock, Bd.
    pub br: Option<f64>,
    /// Its confidence (0…1).
    pub confidence: f64,
    /// Detector of the best clock (serialised by its UI name).
    #[serde(serialize_with = "ser_detector")]
    pub detector: Option<measure::Detector>,
    /// Both detectors saw it.
    pub both: bool,
    /// Strongest periodicity without a credible clock: rate and kind.
    pub periodicity: Option<(f64, &'static str)>,
    /// A pulse-train PRF among the lines (the strongest such), Hz.
    pub pulse_prf: Option<f64>,
    /// A burst / frame rate among the lines (the strongest such), Hz.
    pub burst_rate: Option<f64>,
    /// ADP found the fragment bursty.
    pub bursty: bool,
    /// Duty of the bursts (when bursty).
    pub duty: Option<f64>,
    /// Seconds analysed.
    pub seconds: f64,
}

/// X^N `--auto` summary (H-4).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct XnSummary {
    /// Suggested n-Ary.
    pub n_ary: Option<u32>,
    /// Order N of the chosen line.
    pub order: Option<u32>,
    /// Carrier, Hz.
    pub carrier: Option<f64>,
    /// Confidence label of the n-Ary (`high` / `medium` / `low`).
    pub confidence: Option<&'static str>,
    /// Probably QAM.
    pub qam_hint: bool,
    /// The QAM evidence of a weak X⁴ line that is neither QAM nor a constant modulus
    /// ([`crate::involution::QamEvidence::is_ambiguous`]: rings that are not the same in every
    /// window, a QAM or a QPSK through slow fading): PSK or QAM is not settled.
    pub qam_unsettled: Option<crate::involution::QamEvidence>,
    /// MSK / GMSK / OQPSK-like line pair: `(carrier, Br, tone 1, tone 2)`.
    pub msk_like: Option<(f64, f64, f64, f64)>,
    /// FSK-like tones of the plain spectrum.
    pub fsk_like: Option<(f64, f64)>,
    /// X^N's FSK pair of the plain spectrum whatever order it suggested: two strong comparable
    /// lines that switch (an FSK with an integer index), never a line comb.
    pub plain_fsk: Option<(f64, f64)>,
    /// The plain spectrum has a line comb in the occupied band (periodic data: the probe
    /// frames of a serial-tone modem).
    pub plain_comb: bool,
    /// Only a tone.
    pub tone_only: bool,
    /// Br of the result, Bd.
    pub br: Option<f64>,
    /// Band centre the chosen order used (Hz): the clock feature's centre when
    /// `centre_clock`, else the spectral centroid.
    pub centre: Option<f64>,
    /// `centre` is the clock feature's (robust against a tilted channel).
    pub centre_clock: bool,
    /// Prominence (dB) of the chosen line of `z^N` over its local floor.
    pub line_db: Option<f64>,
    /// Prominence (dB) of `z^N` at the chosen line's sidelines `N·Fc − Br` and `N·Fc + Br`.
    pub sides_db: Option<(f64, f64)>,
    /// Any n-Ary with X^N's Br: the carrier of the hump from its steep edges or sinc nulls,
    /// which a channel tilt does not move ([`hump::hump_carrier`]), with the method and
    /// whether two edge levels agree; `None` if neither is clear.
    pub hump_carrier: Option<hump::Hump>,
    /// K-4: with an MSK-like line pair, the plain spectrum has a rect pulse's sinc nulls at
    /// exactly the pair's carrier ± its Br ([`hump::sinc_nulls_at`]; one may lie beyond 0 Hz or
    /// the Nyquist frequency): a rect PSK at the symbol rate Br, not an MSK (nulls at
    /// ±0.75·Br).
    pub pair_sinc_nulls: bool,
    /// The significant lines of every order tried (H-4 candidates), most prominent first per
    /// order: what the other orders saw (K-4 uses them to check the chosen order).
    pub order_lines: Vec<XnLine>,
    /// Share of the power of `z^N` in the chosen line (0…1).
    pub line_share: Option<f64>,
    /// The X^N tool's measured sidelines around the chosen line, or, when they are its clock's
    /// (spaced more than [`FRAME_PAIR_MAX_BW`] × the active band), the strongest symmetric
    /// pair of peaks closer than that: with periodic data a frame comb at a spacing far below
    /// Br ([`rules::periodic_symbols`]).
    pub side_pair: Option<SidePair>,
    /// The strongest symmetric pair of lines `N·Fc ± Δ` around the chosen line with Δ a
    /// plausible Br for the active band (0.4…1.1 × its width): the clock sidelines of X^N's
    /// own, measured without ADP's Br (which a frame comb can mislead).
    pub clock_pair: Option<SidePair>,
    /// The tool's one-line verdict.
    pub verdict: String,
    /// Seconds analysed.
    pub seconds: f64,
}

/// A symmetric pair of lines `L ± spacing` around X^N's chosen line `L`
/// ([`XnSummary::side_pair`], [`XnSummary::clock_pair`]).
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct SidePair {
    /// Spacing from the line, Hz of `z^N`.
    pub spacing: f64,
    /// Prominence (dB) of the lower line over the local floor.
    pub lower_db: f64,
    /// Prominence (dB) of the upper line over the local floor.
    pub upper_db: f64,
    /// Prominence (dB) of the chosen line measured the same way.
    pub line_db: f64,
}

impl SidePair {
    /// The weaker side line, dB under the chosen line.
    pub fn below_line_db(&self) -> f64 {
        self.line_db - self.weaker_db()
    }

    /// Prominence (dB) of the weaker side line.
    pub fn weaker_db(&self) -> f64 {
        self.lower_db.min(self.upper_db)
    }
}

/// Lowest plausible Br of [`XnSummary::clock_pair`], × the width of the active band.
pub const CLOCK_PAIR_MIN_BW: f64 = 0.4;
/// Highest plausible Br of [`XnSummary::clock_pair`], × the width of the active band.
pub const CLOCK_PAIR_MAX_BW: f64 = 1.1;
/// Widest spacing (× the active band) of a frame comb's pair looked for among the peaks when
/// the X^N tool's own sidelines are its clock's ([`XnSummary::side_pair`]).
pub const FRAME_PAIR_MAX_BW: f64 = 0.05;
/// Lines of a [`SidePair`] need at least this prominence, dB.
const SIDE_PAIR_MIN_DB: f64 = 6.0;

/// The pairs of [`XnSummary::side_pair`] and [`XnSummary::clock_pair`] of one X^N result.
fn side_pairs(
    r: &crate::involution::HarmonicsResult,
    active_bw: f64,
) -> (Option<SidePair>, Option<SidePair>) {
    let Some(line) = r.line else {
        return (None, None);
    };
    let s = &r.spectrum;
    let l = line.freq_n - r.offset_hz;
    let prom = |f: f64| s.prominence_near(f, 2);
    let line_db = prom(l);
    let side = r.sidelines.map(|(lo, hi)| SidePair {
        spacing: 0.5 * (hi - lo),
        lower_db: prom(lo - r.offset_hz),
        upper_db: prom(hi - r.offset_hz),
        line_db,
    });
    let peaks = s.peaks(48, None, None);
    let tol = |d: f64| (3.0 * s.df).max(1e-3 * d);
    // The strongest symmetric pair of prominent peaks `l ± d` with d in `dmin..=dmax`.
    let best_pair = |dmin: f64, dmax: f64| -> Option<SidePair> {
        let mut best: Option<SidePair> = None;
        for lo in peaks
            .iter()
            .filter(|p| p.freq < l && p.prominence_db >= SIDE_PAIR_MIN_DB)
        {
            let d1 = l - lo.freq;
            if !(dmin..=dmax).contains(&d1) {
                continue;
            }
            for hi in peaks
                .iter()
                .filter(|p| p.freq > l && p.prominence_db >= SIDE_PAIR_MIN_DB)
            {
                let d2 = hi.freq - l;
                if (d1 - d2).abs() > tol(d1) {
                    continue;
                }
                let c = SidePair {
                    spacing: 0.5 * (d1 + d2),
                    lower_db: lo.prominence_db,
                    upper_db: hi.prominence_db,
                    line_db,
                };
                if best.is_none_or(|b| c.weaker_db() > b.weaker_db()) {
                    best = Some(c);
                }
            }
        }
        best
    };
    // The tool's sidelines are its clock's when it found them at ±Br; a frame comb next to
    // the line is then looked for among the peaks.
    let comb_max = FRAME_PAIR_MAX_BW * active_bw;
    let side = match side {
        Some(p) if p.spacing <= comb_max => Some(p),
        other => best_pair(2.0 * s.df, comb_max).or(other),
    };
    let best = best_pair(CLOCK_PAIR_MIN_BW * active_bw, CLOCK_PAIR_MAX_BW * active_bw);
    (side, best)
}

/// A significant line of one X^N order ([`XnSummary::order_lines`]).
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct XnLine {
    /// Power N.
    pub n: u32,
    /// Implied carrier `f/N`, Hz.
    pub carrier: f64,
    /// Prominence over the local floor, dB.
    pub prominence_db: f64,
    /// A clear line (Measurement of Freq status Ok, SNR above the significance margin).
    pub clear: bool,
}

/// AOF summary (A-1…A-3).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AofSummary {
    /// Tones, Hz.
    pub tones: Vec<f64>,
    /// Points per tone.
    pub counts: Vec<usize>,
    /// Grid step, Hz.
    pub spacing: Option<f64>,
    /// Grid size N.
    pub grid_n: Option<usize>,
    /// Quality threshold used.
    pub quality: f64,
    /// Share of the blocks with that quality.
    pub good_fraction: f64,
    /// Minimum element, s.
    pub min_element_s: Option<f64>,
    /// The lower quartile of the tone runs (consecutive good blocks on one tone), s, with at
    /// least [`MIN_TONE_RUNS`] runs ([`tone_run_quartile`]). With random data a quarter of the
    /// runs or more are one symbol long, so about 1/Br; much longer runs mean the Br a tool
    /// gave is a harmonic of the keying rate (an ITA-2 at 50 Bd on which ADP locks at 300).
    pub run_p25_s: Option<f64>,
    /// The 90th percentile of the runs of each tone (as `tones`), s: consecutive good blocks on
    /// that tone, a single block counting as one block long ([`tone_run_p90s`]); `None` for
    /// a tone without runs. A symbol dwells about 1/Br on its tone; the pass of a keying
    /// between two tones through an echo or a filter is much shorter. Not the median: the
    /// passes of the keying between the outer tones of an MFSK cross its inner tones far more
    /// often than its rare inner symbols are sent (usage 0.15: median one block, the long
    /// runs a symbol).
    pub tone_run_p90_s: Vec<Option<f64>>,
    /// The fundamental period at which AOF's frequency track repeats and its normalised
    /// autocorrelation there ([`track_period`]): the lines of an
    /// image (facsimile 60–240 lines per minute, SSTV) repeat with the picture; random data
    /// does not.
    pub track_period: Option<TrackPeriod>,
    /// The grid on which the intervals between the keying's transitions lie ([`run_grid`]):
    /// keyed data dwell in runs of whole bits, an image's frequency in runs of any length.
    pub run_grid: Option<RunGrid>,
    /// Block length, samples.
    pub block: usize,
    /// Seconds analysed.
    pub seconds: f64,
}

/// Find CT / ADP for OFDM summary (O-1…O-11).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CtSummary {
    /// Best Am.
    pub am: f64,
    /// LU, LG, LS (samples).
    pub lu: usize,
    /// See `lu`.
    pub lg: usize,
    /// See `lu`.
    pub ls: usize,
    /// Br = SR/LS of Find CT, Bd.
    pub br: f64,
    /// Shift = SR/LU, Hz.
    pub shift: f64,
    /// K = LG/LU.
    pub k: f64,
    /// ADP for OFDM: reliability (`Reliable` / `Weak` / `None`).
    pub reliability: Option<OfdmReliability>,
    /// ADP for OFDM: exact Br, Bd.
    pub br_exact: Option<f64>,
    /// ADP for OFDM: subcarrier spacing, Hz.
    pub shift_exact: Option<f64>,
    /// ADP for OFDM: channels.
    pub channels: Option<usize>,
    /// ADP for OFDM: stable triangle.
    pub stable: Option<bool>,
    /// Seconds analysed.
    pub seconds: f64,
}

/// Pseudo-OFDM summary (O-35).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PseudoSummary {
    /// Tone spacing, Hz.
    pub spacing_hz: f64,
    /// Br from the envelope, Bd.
    pub br: Option<f64>,
    /// Tones counted.
    pub tones: usize,
    /// Lowest / highest tone, Hz.
    pub tones_hz: (f64, f64),
    /// Comb contrast, dB.
    pub contrast_db: f64,
    /// All plausibility checks passed.
    pub plausible: bool,
    /// Seconds analysed.
    pub seconds: f64,
}

/// Multitone grid summary (T-25, K-6).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MultitoneSummary {
    /// What the tool sees.
    pub verdict: crate::multitone::Verdict,
    /// A confident grid.
    pub confident: bool,
    /// Its confidence, 0…1.
    pub confidence: f64,
    /// Br = 1/T, Bd.
    pub br: f64,
    /// Grid spacing 1/T, Hz.
    pub spacing_hz: f64,
    /// Grid positions in use (N).
    pub positions: usize,
    /// Lowest / highest active tone, Hz.
    pub tones_hz: Option<(f64, f64)>,
    /// Median tones on per symbol.
    pub k_median: usize,
    /// A constant K (K-of-N).
    pub k_constant: Option<usize>,
    /// On/off contrast, dB.
    pub contrast_db: f64,
    /// Seconds analysed.
    pub seconds: f64,
}

/// What the tools said.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Tools {
    /// ADP (B-2).
    pub adp: Option<AdpSummary>,
    /// X^N `--auto` (H-4).
    pub harmonics: Option<XnSummary>,
    /// AOF (A-1…A-3).
    pub aof: Option<AofSummary>,
    /// Find CT and ADP for OFDM.
    pub find_ct: Option<CtSummary>,
    /// Pseudo-OFDM.
    pub pseudo: Option<PseudoSummary>,
    /// Multitone grid (T-25).
    pub multitone: Option<MultitoneSummary>,
    /// The order of the data measured on the equalized symbols ([`symbol_order`], K-4): only
    /// for X^N's line of periodic symbols ([`rules::periodic_symbols`]).
    pub symbols: Option<symbol_order::SymbolOrder>,
    /// The order of X^N's line checked on the equalized symbols ([`symbol_order`], K-4 /
    /// H-4): an X⁸ line or a weak or not-high X⁴ line ([`rules::line_symbols_at`]).
    pub line_order: Option<symbol_order::SymbolOrder>,
    /// Tools not run, or failed: `tool: reason`.
    pub skipped: Vec<String>,
}

/// OFDM numerology of the report.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct OfdmParams {
    /// Number of subcarriers.
    pub channels: Option<usize>,
    /// Subcarrier spacing Δf, Hz.
    pub spacing_hz: f64,
    /// OFDM symbol rate, Bd.
    pub symbol_rate: f64,
    /// LU / LG in samples.
    pub lu: usize,
    /// See `lu`.
    pub lg: usize,
    /// Guard ratio K = LG/LU.
    pub k: f64,
}

/// The measured parameters of the report.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Parameters {
    /// Br, Bd.
    pub br: Option<f64>,
    /// Confidence of Br (ADP's, or the tool's).
    pub br_confidence: Option<f64>,
    /// Where Br comes from.
    pub br_source: Option<String>,
    /// Carrier, Hz.
    pub carrier: Option<f64>,
    /// Tones, Hz.
    pub tones: Vec<f64>,
    /// Number of tones (or grid size).
    pub tone_count: Option<usize>,
    /// Tone spacing, Hz.
    pub spacing_hz: Option<f64>,
    /// FSK shift (extreme tones), Hz.
    pub shift_hz: Option<f64>,
    /// Modulation index h = shift / Br (FSK-2).
    pub h: Option<f64>,
    /// n-Ary.
    pub n_ary: Option<u32>,
    /// OFDM numerology.
    pub ofdm: Option<OfdmParams>,
    /// Pulse repetition frequency, Hz.
    pub prf_hz: Option<f64>,
    /// Chirp sweep rate, Hz/s.
    pub chirp_rate_hz_s: Option<f64>,
}

/// One class of the ranked list.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Ranked {
    /// Class.
    pub class: SignalClass,
    /// Label (e.g. `PSK-8`, `MFSK-8`, `MSK/OQPSK-like`).
    pub label: String,
    /// Confidence 0…1 (K-4).
    pub confidence: f64,
    /// Support before the rivalry, 0…1.
    pub support: f64,
    /// Evidence: which tool said what.
    pub evidence: Vec<String>,
}

/// Time of one stage, ms.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Timing {
    /// Stage.
    pub stage: &'static str,
    /// Wall time, ms.
    pub ms: f64,
}

/// Result of [`classify`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ClassifyResult {
    /// Most probable class.
    pub class: SignalClass,
    /// Its label.
    pub label: String,
    /// Its confidence.
    pub confidence: f64,
    /// Measured parameters.
    pub params: Parameters,
    /// Every class with some support, best first (the first is `class`).
    pub ranked: Vec<Ranked>,
    /// What was analysed.
    pub selection: Chosen,
    /// The feature vector.
    pub features: Features,
    /// What the tools said.
    pub tools: Tools,
    /// Stage timings.
    pub timings: Vec<Timing>,
    /// Warnings (short fragment, non-finite samples…).
    pub warnings: Vec<String>,
}

/// Copy of `[a, b)` with non-finite samples set to 0, and their count.
fn finite_copy(sig: &Signal, (a, b): (usize, usize)) -> (Signal, usize) {
    let (samples, bad): (Samples, usize) = match &sig.samples {
        Samples::Real(v) => {
            let bad = v[a..b].iter().filter(|x| !x.is_finite()).count();
            (
                v[a..b]
                    .iter()
                    .map(|x| if x.is_finite() { *x } else { 0.0 })
                    .collect::<Vec<f32>>()
                    .into(),
                bad,
            )
        }
        Samples::Complex(v) => {
            let ok = |x: &sa_core::Complex32| x.re.is_finite() && x.im.is_finite();
            let bad = v[a..b].iter().filter(|x| !ok(x)).count();
            (
                v[a..b]
                    .iter()
                    .map(|x| {
                        if ok(x) {
                            *x
                        } else {
                            sa_core::Complex32::new(0.0, 0.0)
                        }
                    })
                    .collect::<Vec<sa_core::Complex32>>()
                    .into(),
                bad,
            )
        }
    };
    (
        Signal::new(samples, sig.info.sample_rate, sig.info.source.clone()),
        bad,
    )
}

/// Selection of the first `secs` seconds of the fragment in `band`.
fn head_sel(frag: &Signal, band: (f64, f64), secs: f64) -> (Selection, f64) {
    let sr = frag.info.sample_rate;
    let n = ((secs * sr) as usize).min(frag.info.len);
    (
        Selection::default()
            .with_time(0, n)
            .with_freq(band.0, band.1),
        n as f64 / sr,
    )
}

/// Fewest tone runs for [`tone_run_quartile`].
pub const MIN_TONE_RUNS: usize = 40;

/// The lower quartile (s) of AOF's tone runs: consecutive points of at least the quality used
/// whose frequency is within 0.3 of the closest tone spacing of one tone (as AOF's minimum
/// element, A-2, which takes the 10th percentile and so a glitch); a run's length is
/// `(points − 1)·step + block`; single points (glitches) are no run. `None` with fewer than two tones or [`MIN_TONE_RUNS`] runs.
pub fn tone_run_quartile(r: &crate::fsk::aof::AofResult) -> Option<f64> {
    let tones = &r.tones.tones;
    if tones.len() < 2 || r.sr <= 0.0 {
        return None;
    }
    let d = tones
        .windows(2)
        .map(|w| w[1] - w[0])
        .fold(f64::INFINITY, f64::min);
    let assign = |f: f64, q: f32| -> Option<usize> {
        if f64::from(q) < r.quality.used {
            return None;
        }
        let (k, e) = tones
            .iter()
            .enumerate()
            .map(|(k, &t)| (k, (f - t).abs()))
            .min_by(|x, y| x.1.total_cmp(&y.1))?;
        (e <= 0.3 * d).then_some(k)
    };
    let (step, block) = (r.params.step, r.params.block);
    let len = |n: usize| ((n - 1) * step + block) as f64 / r.sr;
    let mut runs = Vec::new();
    let mut cur: Option<(usize, usize)> = None;
    for p in &r.points {
        match (assign(p.f, p.q), cur) {
            (Some(k), Some((ck, n))) if k == ck => cur = Some((ck, n + 1)),
            (a, c) => {
                if let Some((_, n)) = c.filter(|c| c.1 >= 2) {
                    runs.push(len(n));
                }
                cur = a.map(|k| (k, 1));
            }
        }
    }
    if let Some((_, n)) = cur.filter(|c| c.1 >= 2) {
        runs.push(len(n));
    }
    if runs.len() < MIN_TONE_RUNS {
        return None;
    }
    runs.sort_by(f64::total_cmp);
    Some(runs[runs.len() / 4])
}

/// The 90th percentile of the runs (s) of each of AOF's tones
/// ([`AofSummary::tone_run_p90_s`]): points are assigned as in [`tone_run_quartile`]; a run's
/// length is `(points − 1)·step + block`, a single point one block.
pub fn tone_run_p90s(r: &crate::fsk::aof::AofResult) -> Vec<Option<f64>> {
    let tones = &r.tones.tones;
    let mut per: Vec<Vec<f64>> = vec![Vec::new(); tones.len()];
    if tones.len() < 2 || r.sr <= 0.0 {
        return vec![None; tones.len()];
    }
    let d = tones
        .windows(2)
        .map(|w| w[1] - w[0])
        .fold(f64::INFINITY, f64::min);
    let assign = |f: f64, q: f32| -> Option<usize> {
        if f64::from(q) < r.quality.used {
            return None;
        }
        let (k, e) = tones
            .iter()
            .enumerate()
            .map(|(k, &t)| (k, (f - t).abs()))
            .min_by(|x, y| x.1.total_cmp(&y.1))?;
        (e <= 0.3 * d).then_some(k)
    };
    let (step, block) = (r.params.step, r.params.block);
    let len = |n: usize| ((n - 1) * step + block) as f64 / r.sr;
    let mut cur: Option<(usize, usize)> = None;
    for p in &r.points {
        match (assign(p.f, p.q), cur) {
            (Some(k), Some((ck, n))) if k == ck => cur = Some((ck, n + 1)),
            (a, c) => {
                if let Some((ck, n)) = c {
                    per[ck].push(len(n));
                }
                cur = a.map(|k| (k, 1));
            }
        }
    }
    if let Some((ck, n)) = cur {
        per[ck].push(len(n));
    }
    per.into_iter()
        .map(|mut v| {
            (!v.is_empty()).then(|| {
                v.sort_by(f64::total_cmp);
                v[(v.len() * 9 / 10).min(v.len() - 1)]
            })
        })
        .collect()
}

/// The grid of a keying's transitions in AOF's track ([`AofSummary::run_grid`], [`run_grid`]).
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct RunGrid {
    /// The grid step, s: every interval between two transitions is about a whole number of
    /// it (keyed data: the bit or half a bit; ITA-2's 1.5 stop bits put its intervals on
    /// half bits).
    pub step_s: f64,
    /// `|mean e^{j2π·d/step}|` over the intervals `d` (1: every interval a whole number of
    /// steps; intervals of any length: about `1/√intervals`).
    pub coherence: f64,
    /// Intervals measured.
    pub intervals: usize,
}

/// Fewest intervals of [`run_grid`].
pub const RUN_GRID_MIN_INTERVALS: usize = 40;
/// The smallest step [`run_grid`] tries, in AOF steps (the transition instants are known to
/// about half a step).
pub const RUN_GRID_MIN_STEPS: f64 = 4.0;
/// Largest gap between the last good point on one tone and the first on the next for a
/// transition of [`run_grid`], in AOF blocks (a keying passes in about a block; a gradient
/// or a grey run of an image leaves a longer gap and gives no instant).
pub const RUN_GRID_MAX_GAP_BLOCKS: f64 = 2.0;

/// [`AofSummary::run_grid`]: points assigned to AOF's tones as in [`tone_run_quartile`] (runs
/// of at least two points; a single point is a glitch), a transition where a run on one tone
/// is followed by a run on another within [`RUN_GRID_MAX_GAP_BLOCKS`] blocks, at the midpoint
/// of the gap (the block-centre times are biased the same way on both sides, so the midpoint
/// is not); the intervals are those between the two transitions of each run that has one at
/// both ends. The step is searched from [`RUN_GRID_MIN_STEPS`] AOF steps up to the lower
/// decile of the intervals (a coarser step fits any narrow set of intervals), on a grid fine
/// enough that the phase of the longest intervals (upper decile) moves by at most 0.05
/// cycle, and the best coherence is reported. Keyed data dwell in runs of whole bits (an
/// ITA-2 idling on RY at 75 Bd, 170 Hz, 30 dB: 0.9 or more); an image's runs have any length
/// (the synthetic facsimile of the tests about 0.3). `None` with fewer than two tones or
/// [`RUN_GRID_MIN_INTERVALS`] intervals.
pub fn run_grid(r: &crate::fsk::aof::AofResult) -> Option<RunGrid> {
    let tones = &r.tones.tones;
    if tones.len() < 2 || r.sr <= 0.0 {
        return None;
    }
    let d = tones
        .windows(2)
        .map(|w| w[1] - w[0])
        .fold(f64::INFINITY, f64::min);
    let assign = |f: f64, q: f32| -> Option<usize> {
        if f64::from(q) < r.quality.used {
            return None;
        }
        let (k, e) = tones
            .iter()
            .enumerate()
            .map(|(k, &t)| (k, (f - t).abs()))
            .min_by(|x, y| x.1.total_cmp(&y.1))?;
        (e <= 0.3 * d).then_some(k)
    };
    // Runs: (tone, first point's time, last point's time, index of the last point).
    let mut runs: Vec<(usize, f64, f64, usize)> = Vec::new();
    let mut cur: Option<(usize, f64, f64, usize, usize)> = None;
    let close = |c: Option<(usize, f64, f64, usize, usize)>, runs: &mut Vec<_>| {
        if let Some((k, t0, t1, i1, n)) = c
            && n >= 2
        {
            runs.push((k, t0, t1, i1));
        }
    };
    for (i, p) in r.points.iter().enumerate() {
        match (assign(p.f, p.q), cur) {
            (Some(k), Some((ck, t0, _, i1, n))) if k == ck && i1 + 1 == i => {
                cur = Some((ck, t0, p.t, i, n + 1));
            }
            (a, c) => {
                close(c, &mut runs);
                cur = a.map(|k| (k, p.t, p.t, i, 1));
            }
        }
    }
    close(cur, &mut runs);
    let max_gap = RUN_GRID_MAX_GAP_BLOCKS * r.params.block as f64 / r.sr;
    // The transition between runs j and j + 1 (None: same tone or a long gap).
    let transition = |j: usize| -> Option<f64> {
        let (a, b) = (runs.get(j)?, runs.get(j + 1)?);
        (a.0 != b.0 && b.1 - a.2 <= max_gap).then_some(0.5 * (a.2 + b.1))
    };
    let mut iv: Vec<f64> = (1..runs.len().saturating_sub(1))
        .filter_map(|j| Some(transition(j)? - transition(j - 1)?))
        .filter(|v| *v > 0.0)
        .collect();
    if iv.len() < RUN_GRID_MIN_INTERVALS {
        return None;
    }
    iv.sort_by(f64::total_cmp);
    let p10 = iv[iv.len() / 10];
    let p90 = iv[(iv.len() * 9 / 10).min(iv.len() - 1)];
    let lo = RUN_GRID_MIN_STEPS * r.params.step.max(1) as f64 / r.sr;
    if !(p10 > lo && p90 > 0.0) {
        return None;
    }
    let coherence = |g: f64| {
        let (mut c, mut s) = (0.0f64, 0.0f64);
        for &v in &iv {
            let ph = std::f64::consts::TAU * v / g;
            c += ph.cos();
            s += ph.sin();
        }
        (c * c + s * s).sqrt() / iv.len() as f64
    };
    let mut best = (lo, 0.0f64);
    let mut g = lo;
    while g <= p10 {
        let c = coherence(g);
        if c > best.1 {
            best = (g, c);
        }
        // d(phase of p90) = p90 · dg / g² ≤ 0.05 cycle.
        g *= 1.0 + 0.05 * g / p90;
    }
    Some(RunGrid {
        step_s: best.0,
        coherence: best.1,
        intervals: iv.len(),
    })
}

/// Periods of an image line read by [`track_period`], s: 0.2…1.1 s (facsimile at 240…60 lines
/// per minute: 0.25…1 s; SSTV lines 0.15…0.5 s from 0.2 s). A shorter fundamental is no image
/// line (the repeated idle character of an ITA-2 at 50 Bd: 0.15 s).
pub const TRACK_PERIOD_S: (f64, f64) = (0.2, 1.1);
/// Shortest lag of the autocorrelation of [`track_period`], s: the fundamental is looked for
/// from here, so a short repetition whose multiples fall into [`TRACK_PERIOD_S`] is seen as
/// the short one.
pub const TRACK_MIN_LAG_S: f64 = 0.02;
/// A peak of [`track_period`] within this share of the best one counts for the fundamental.
pub const TRACK_FUNDAMENTAL: f64 = 0.9;
/// Each lag of [`track_period`] needs bin pairs both holding points over at least this share
/// of the `bins − lag` pairs (a gappy track correlates a few lucky pairs).
pub const TRACK_MIN_OVERLAP: f64 = 0.5;
/// Bin of the frequency track of [`track_period`], s.
const TRACK_BIN_S: f64 = 0.005;

/// The repetition of AOF's frequency track ([`AofSummary::track_period`], [`track_period`]).
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct TrackPeriod {
    /// The fundamental period, s.
    pub period_s: f64,
    /// The normalised autocorrelation there.
    pub corr: f64,
    /// The autocorrelation at half the period (a real period is a peak above it).
    pub half_corr: f64,
}

/// [`AofSummary::track_period`]: AOF's good points averaged into [`TRACK_BIN_S`] bins (empty
/// bins left out), the mean removed, and the normalised autocorrelation over the lags from
/// [`TRACK_MIN_LAG_S`] to the longest of [`TRACK_PERIOD_S`], each over the bin pairs both
/// holding points (at least [`TRACK_MIN_OVERLAP`] of them). After the decay from lag 0 (up to
/// its first minimum) the local maxima are the candidate periods; the fundamental is the
/// shortest whose value is within [`TRACK_FUNDAMENTAL`] of the best. `None` when the track is
/// shorter than three of the longest lags, flat, or without a peak.
pub fn track_period(r: &crate::fsk::aof::AofResult) -> Option<TrackPeriod> {
    let good: Vec<&crate::fsk::aof::AofPoint> = r
        .points
        .iter()
        .filter(|p| f64::from(p.q) >= r.quality.used)
        .collect();
    let (t0, t1) = (good.first()?.t, good.last()?.t);
    if t1 - t0 < 3.0 * TRACK_PERIOD_S.1 {
        return None;
    }
    let nb = ((t1 - t0) / TRACK_BIN_S) as usize + 1;
    let mut sum = vec![0.0f64; nb];
    let mut cnt = vec![0usize; nb];
    for p in &good {
        let k = (((p.t - t0) / TRACK_BIN_S) as usize).min(nb - 1);
        sum[k] += p.f;
        cnt[k] += 1;
    }
    let x: Vec<Option<f64>> = sum
        .iter()
        .zip(&cnt)
        .map(|(&s, &c)| (c > 0).then_some(s / c as f64))
        .collect();
    let valid: Vec<f64> = x.iter().flatten().copied().collect();
    let mean = valid.iter().sum::<f64>() / valid.len().max(1) as f64;
    let x: Vec<Option<f64>> = x.iter().map(|v| v.map(|v| v - mean)).collect();
    let (l0, l1) = (
        ((TRACK_MIN_LAG_S / TRACK_BIN_S).round() as usize).max(1),
        ((TRACK_PERIOD_S.1 / TRACK_BIN_S).round() as usize).min(nb.saturating_sub(1)),
    );
    if l1 <= l0 + 2 {
        return None;
    }
    // c[lag − l0]: the autocorrelation, None without enough overlap.
    let c: Vec<Option<f64>> = (l0..=l1)
        .map(|lag| {
            let (mut sxy, mut sxx, mut syy, mut pairs) = (0.0f64, 0.0f64, 0.0f64, 0usize);
            for i in 0..nb - lag {
                if let (Some(a), Some(b)) = (x[i], x[i + lag]) {
                    sxy += a * b;
                    sxx += a * a;
                    syy += b * b;
                    pairs += 1;
                }
            }
            (sxx > 0.0 && syy > 0.0 && pairs as f64 >= TRACK_MIN_OVERLAP * (nb - lag) as f64)
                .then(|| sxy / (sxx * syy).sqrt())
        })
        .collect();
    let at = |lag: usize| -> Option<f64> {
        lag.checked_sub(l0)
            .and_then(|i| c.get(i).copied().flatten())
    };
    // The decay from lag 0 ends at the first local minimum.
    let start = (l0 + 1..l1).find(|&l| match (at(l - 1), at(l), at(l + 1)) {
        (Some(a), Some(b), Some(d)) => b <= a && b <= d,
        _ => false,
    })?;
    // Local maxima over ±2 bins after it.
    let peaks: Vec<(usize, f64)> = (start + 1..l1)
        .filter_map(|l| {
            let v = at(l)?;
            let lo = l.saturating_sub(2).max(start);
            let hi = (l + 2).min(l1);
            (lo..=hi)
                .all(|k| k == l || at(k).is_none_or(|w| w <= v))
                .then_some((l, v))
        })
        .collect();
    let best = peaks.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);
    let &(lag, corr) = peaks
        .iter()
        .find(|p| best > 0.0 && p.1 >= TRACK_FUNDAMENTAL * best)?;
    let half_corr = at(((lag as f64) / 2.0).round() as usize)
        .or_else(|| at((lag / 2).max(l0)))
        .unwrap_or(1.0);
    Some(TrackPeriod {
        period_s: lag as f64 * TRACK_BIN_S,
        corr,
        half_corr,
    })
}

/// Serialises an ADP detector by its UI name ("Envelope", "MFSK clock", "X² line pair").
fn ser_detector<S: serde::Serializer>(
    d: &Option<measure::Detector>,
    s: S,
) -> Result<S::Ok, S::Error> {
    match d {
        Some(d) => s.serialize_some(d.name()),
        None => s.serialize_none(),
    }
}

/// Seconds for a note: up to 3 decimals, trailing zeros dropped (30, 0.5, 1.25).
fn secs(x: f64) -> String {
    let s = format!("{x:.3}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s.is_empty() || s == "-" {
        "0".into()
    } else {
        s.into()
    }
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

/// Run a tool: a cancellation stops everything, an error is reported as skipped.
fn tool<T>(
    skipped: &mut Vec<String>,
    name: &str,
    r: Result<T, OpError>,
) -> Result<Option<T>, OpError> {
    match r {
        Ok(v) => Ok(Some(v)),
        Err(OpError::Cancelled) => Err(OpError::Cancelled),
        Err(OpError::Invalid(m)) => {
            skipped.push(format!("{name}: {m}"));
            Ok(None)
        }
    }
}

/// K-1 classify the V × H selection of `sig` (module docs). Without V / H markers the
/// segment / band are chosen automatically (K-2). Cancellable through `progress`.
pub fn classify(
    sig: &Signal,
    sel: &Selection,
    params: &ClassifyParams,
    progress: Progress<'_>,
) -> Result<ClassifyResult, OpError> {
    let sr = sig.info.sample_rate;
    if !(sr.is_finite() && sr > 0.0) {
        return Err(OpError::Invalid(
            "the signal has no valid sample rate".into(),
        ));
    }
    let mut timings = Vec::new();
    let mut warnings = Vec::new();
    let mut notes = Vec::new();
    let t0 = Instant::now();
    let explicit_band = measure::selection_band(sig, sel).map_err(OpError::Invalid)?;
    let explicit_time = sel.time_clamped(sig.info.len);
    // An explicit V selection that is empty or lies past the end is an error, not a request
    // for the automatic segment.
    if let (Some((a, b)), None) = (sel.time, explicit_time) {
        return Err(OpError::Invalid(format!(
            "the time selection {}–{} s is empty or lies past the end of the signal ({} s)",
            secs(a as f64 / sr),
            secs(b as f64 / sr),
            secs(sig.info.len as f64 / sr)
        )));
    }
    if sig.info.len < MIN_SAMPLES || explicit_time.is_some_and(|(a, b)| b - a < MIN_SAMPLES) {
        return Err(OpError::Invalid(format!(
            "the fragment is too short to classify (at least {MIN_SAMPLES} samples)"
        )));
    }
    // 1. Selection (K-2).
    // An explicit V selection longer than the longest segment is analysed on its most active
    // `max_segment_s` (the features and tools hold the fragment in memory).
    // One limit for the cut and the automatic segment: never below MIN_SAMPLES.
    let max_s = params.max_segment_s.max(MIN_SAMPLES as f64 / sr);
    let max_len = (max_s * sr).ceil() as usize;
    let too_long = explicit_time.is_some_and(|(a, b)| b - a > max_len);
    let need_auto = explicit_band.is_none() || explicit_time.is_none() || too_long;
    let prof = if need_auto {
        Some(select::profile(sig, &stage(progress, 0.0, 0.05))?)
    } else {
        None
    };
    let full = measure::full_band(sig);
    let (band, band_auto) = match (explicit_band, &prof) {
        (Some(b), _) => (b, false),
        (None, Some(p)) => {
            let (c0, c1) = explicit_time.map_or((0, p.cols), |(a, b)| {
                (p.col_of(a), (p.col_of(b.saturating_sub(1)) + 1).min(p.cols))
            });
            match select::choose_band(p, c0, c1) {
                Some(b) => {
                    notes.push(format!(
                        "band {:.1}–{:.1} Hz: the occupied band of the strongest signal \
                         (averaged spectrum)",
                        b.0, b.1
                    ));
                    (b, true)
                }
                None => {
                    notes.push(
                        "band: nothing stands out of the noise floor, the whole band is used"
                            .into(),
                    );
                    (full, true)
                }
            }
        }
        (None, None) => (full, false),
    };
    let (range, segment_auto) = match (explicit_time, &prof) {
        (Some(r), Some(p)) if too_long => {
            let s = select::choose_segment_in(p, Some(band), max_s, r);
            notes.push(format!(
                "the selection {:.3}–{:.3} s is longer than {} s: its most active stretch \
                 {:.3}–{:.3} s is analysed",
                r.0 as f64 / sr,
                r.1 as f64 / sr,
                secs(max_s),
                s.range.0 as f64 / sr,
                s.range.1 as f64 / sr
            ));
            (s.range, true)
        }
        (Some(r), _) => (r, false),
        (None, Some(p)) => {
            let s = select::choose_segment(p, Some(band), max_s);
            let mut note = format!(
                "segment {:.3}–{:.3} s: the most active stretch (≤ {} s, {:.0} % active)",
                s.range.0 as f64 / sr,
                s.range.1 as f64 / sr,
                secs(max_s),
                100.0 * s.active_share
            );
            if s.skipped_lead_s > 0.0 {
                note.push_str(&format!(
                    "; {:.2} s of silence or steady tone skipped at its start",
                    s.skipped_lead_s
                ));
            }
            notes.push(note);
            (s.range, true)
        }
        (None, None) => ((0, sig.info.len), false),
    };
    let range = if range.1 - range.0 < MIN_SAMPLES {
        (
            range.0.min(sig.info.len.saturating_sub(MIN_SAMPLES)),
            (range.0 + MIN_SAMPLES).min(sig.info.len).max(range.1),
        )
    } else {
        range
    };
    if prof.is_some() {
        timings.push(Timing {
            stage: "selection",
            ms: ms(t0),
        });
    }
    let (frag, nonfinite) = finite_copy(sig, range);
    if nonfinite > 0 {
        warnings.push(format!(
            "{nonfinite} non-finite samples (NaN / ±inf) in the segment count as 0"
        ));
    }
    if nonfinite == frag.info.len {
        return Err(OpError::Invalid(
            "every sample of the segment is non-finite".into(),
        ));
    }
    let dur = frag.info.len as f64 / sr;
    if dur < 0.2 {
        warnings.push(format!(
            "short segment ({:.3} s): Br, tones and OFDM need a longer fragment; confidences \
             are low",
            dur
        ));
    }
    // 2. Cheap features.
    let t = Instant::now();
    let sp = features::spectrum_part(&frag, band, &stage(progress, 0.05, 0.1))?;
    let z = features::analytic(&frag, band, &stage(progress, 0.1, 0.15))?;
    let abw = (sp.active_band.1 - sp.active_band.0).max(sp.ps.df);
    let env = features::envelope_part(
        &z,
        sr,
        abw,
        (band.1 - band.0).abs(),
        sp.noise_power,
        sp.snr_db,
    );
    drop(z);
    if env.kurtosis.is_nan() {
        warnings.push(
            "no power in the band (digital silence): the envelope features are undefined".into(),
        );
    }
    let feats = Features {
        duration_s: dur,
        sample_rate: sr,
        iq: sig.info.kind == SignalKind::Complex,
        nonfinite,
        band,
        floor_db: sp.floor_db,
        snr_db: sp.snr_db,
        floor_rise_db: sp.floor_rise_db,
        flat_passband: sp.flat_passband,
        occupied: sp.occupied,
        active_band: sp.active_band,
        flatness: sp.flatness,
        lines: sp.lines.clone(),
        strongest_line_share: sp.strongest_line_share,
        line_share: sp.line_share,
        residual_snr_db: sp.residual_snr_db,
        am_symmetry: sp.am_symmetry,
        kurtosis: env.kurtosis,
        kurtosis_corrected: env.kurtosis_corrected,
        duty: env.duty,
        bursts: env.bursts,
        median_burst_s: env.median_burst_s,
        on_off_db: env.on_off_db,
        level_std_db: env.level_std_db,
        centroid_spread: env.centroid_spread,
        chirp_share: env.chirp_share,
        chirp_rate_hz_s: env.chirp_rate_hz_s,
        dropout_share: env.dropout_share,
        line_cluster_share: sp.line_cluster_share,
        cluster_residual_snr_db: sp.cluster_residual_snr_db,
        sideband_symmetry: sp.sideband_symmetry,
        kurtosis_normalised: env.kurtosis_normalised,
    };
    timings.push(Timing {
        stage: "features",
        ms: ms(t),
    });
    if progress(0.15).is_break() {
        return Err(OpError::Cancelled);
    }
    // 3. Tools.
    let mut tools = Tools::default();
    let kc = feats.kurtosis_corrected;
    let lone_tone = feats.strongest_line_share >= 0.9;
    // ADP.
    let t = Instant::now();
    let (asel, asecs) = head_sel(&frag, band, ADP_MAX_S);
    let adp = tool(
        &mut tools.skipped,
        "ADP",
        measure::adp(
            &frag,
            &asel,
            &AdpParams::default(),
            &stage(progress, 0.15, 0.35),
        ),
    )?;
    timings.push(Timing {
        stage: "adp",
        ms: ms(t),
    });
    tools.adp = adp.as_ref().map(|r| {
        let strongest = |k: LineKind| {
            r.candidates
                .iter()
                .filter(|c| c.kind == k)
                .max_by(|a, b| a.score_db.total_cmp(&b.score_db))
                .map(|c| c.br)
        };
        AdpSummary {
            br: r.best.map(|b| b.br),
            confidence: r.confidence,
            detector: r.best.map(|b| b.detector),
            both: r.best.is_some_and(|b| b.both),
            periodicity: r.periodicity.map(|p| (p.br, p.kind.name())),
            pulse_prf: strongest(LineKind::PulseTrain),
            burst_rate: strongest(LineKind::BurstFrame),
            bursty: r.activity.is_some(),
            duty: r.activity.as_ref().map(|a| a.duty),
            seconds: asecs,
        }
    });
    let adp_br = tools
        .adp
        .as_ref()
        .filter(|a| a.confidence >= 0.5)
        .and_then(|a| a.br);
    let clock = tools.adp.as_ref().is_some_and(|a| a.br.is_some());
    let pulsed = feats.duty < 0.35 && feats.median_burst_s.is_some_and(|m| m < 0.02);
    // X^N.
    let run_xn = !lone_tone && !pulsed && (kc < XN_MAX_KURTOSIS || clock);
    if run_xn {
        let t = Instant::now();
        let (xsel, xsecs) = head_sel(&frag, band, XN_MAX_S);
        let x = tool(
            &mut tools.skipped,
            "X^N",
            crate::involution::auto_with(&frag, &xsel, adp_br, &stage(progress, 0.35, 0.6)),
        )?;
        timings.push(Timing {
            stage: "harmonics",
            ms: ms(t),
        });
        tools.harmonics = x.map(|a| {
            let n = a.result.as_ref().map_or(2, |r| r.n).max(1);
            let chosen_order = a.orders.iter().find(|o| Some(o.n) == a.order);
            let chosen_line = chosen_order.and_then(|o| o.candidates.iter().find(|c| c.chosen));
            let chosen_res = a.result.as_ref().filter(|r| Some(r.n) == a.order);
            let (side_pair, clock_pair) = chosen_res.map_or((None, None), |r| side_pairs(r, abw));
            XnSummary {
                line_share: chosen_res.and_then(|r| r.line.map(|l| l.share)),
                side_pair,
                clock_pair,
                centre: chosen_order.and_then(|o| o.centre),
                centre_clock: chosen_order.is_some_and(|o| o.centre_clock),
                line_db: chosen_line.map(|c| c.prominence_db),
                sides_db: chosen_line.and_then(|c| c.side_db),
                hump_carrier: match (a.n_ary, a.carrier, a.br.map(|b| b.br)) {
                    (Some(_), Some(fc), Some(b)) => hump::of_spectrum(&sp.ps, sp.floor_db, fc, b),
                    _ => None,
                },
                pair_sinc_nulls: a.msk_like.is_some_and(|p| {
                    hump::sinc_nulls_of_spectrum(&sp.ps, sp.floor_db, p.carrier, p.br)
                }),
                order_lines: a
                    .orders
                    .iter()
                    .flat_map(|o| {
                        o.candidates.iter().map(move |c| XnLine {
                            n: o.n,
                            carrier: c.carrier,
                            prominence_db: c.prominence_db,
                            clear: c.clear,
                        })
                    })
                    .collect(),
                n_ary: a.n_ary,
                order: a.order,
                carrier: a.carrier,
                confidence: a.confidence.map(|c| c.label()),
                qam_hint: a.qam_hint,
                qam_unsettled: a
                    .qam_evidence
                    .filter(|e| a.qam_line && !a.qam_hint && e.is_ambiguous()),
                msk_like: a.msk_like.map(|p| {
                    (
                        p.carrier,
                        p.br,
                        p.lines.0 / f64::from(n),
                        p.lines.1 / f64::from(n),
                    )
                }),
                fsk_like: a.fsk_like,
                plain_fsk: a.plain_fsk,
                plain_comb: a.plain_comb,
                tone_only: a.tone_only,
                br: a.br.map(|b| b.br),
                verdict: a.verdict(),
                seconds: xsecs,
            }
        });
    } else {
        tools.skipped.push(format!(
            "X^N: not run ({})",
            if lone_tone {
                "a lone tone"
            } else if pulsed {
                "pulsed"
            } else {
                "noise-like envelope and no clock"
            }
        ));
    }
    // AOF.
    let fsk_hint = tools
        .harmonics
        .as_ref()
        .is_some_and(|x| x.fsk_like.is_some() || x.msk_like.is_some());
    let run_aof = !lone_tone && !pulsed && (kc < AOF_MAX_KURTOSIS || fsk_hint);
    if run_aof {
        let t = Instant::now();
        let (osel, osecs) = head_sel(&frag, band, AOF_MAX_S);
        let p = crate::fsk::aof::default_params(sr, adp_br);
        let r = tool(
            &mut tools.skipped,
            "AOF",
            crate::fsk::aof(&frag, &osel, &p, &stage(progress, 0.6, 0.7)),
        )?;
        timings.push(Timing {
            stage: "aof",
            ms: ms(t),
        });
        tools.aof = r.map(|r| AofSummary {
            tones: r.tones.tones.clone(),
            counts: r.tones.counts.clone(),
            spacing: r.tones.spacing,
            grid_n: r.tones.grid.as_ref().map(|g| g.n),
            quality: r.quality.used,
            good_fraction: r.quality.good_fraction,
            min_element_s: r.min_element_s,
            run_p25_s: tone_run_quartile(&r),
            tone_run_p90_s: tone_run_p90s(&r),
            track_period: track_period(&r),
            run_grid: run_grid(&r),
            block: r.params.block,
            seconds: osecs,
        });
    } else {
        tools
            .skipped
            .push("AOF: not run (envelope not constant)".into());
    }
    // The order of the data under a line of periodic symbols, measured on the symbols.
    if let Some(x) = &tools.harmonics
        && let Some(ps) = rules::periodic_symbols(&feats, x, &tools)
        && let Some(fc) = x.carrier
    {
        let t = Instant::now();
        tools.symbols = tool(
            &mut tools.skipped,
            "symbol order",
            symbol_order::measure(
                &frag,
                ps.br,
                fc,
                Some(ps.frame_symbols),
                &stage(progress, 0.7, 0.72),
            ),
        )?;
        timings.push(Timing {
            stage: "symbol_order",
            ms: ms(t),
        });
    } else if let Some(x) = &tools.harmonics
        && let Some((br, fc)) = rules::line_symbols_at(&feats, x, &tools)
    {
        // The order of an X⁸ line or a weak X⁴ line, checked on the symbols (K-4 / H-4).
        let t = Instant::now();
        tools.line_order = tool(
            &mut tools.skipped,
            "symbol order",
            symbol_order::measure(&frag, br, fc, None, &stage(progress, 0.7, 0.72)),
        )?;
        timings.push(Timing {
            stage: "symbol_order",
            ms: ms(t),
        });
    }
    // Find CT and ADP for OFDM.
    let line_less = feats.line_share < 0.3;
    let run_ct = !pulsed && kc >= CT_MIN_KURTOSIS && abw >= CT_MIN_BW_HZ && line_less;
    if run_ct {
        let t = Instant::now();
        let (csel, csecs) = head_sel(&frag, band, CT_MAX_S);
        let mut adp_err: Option<String> = None;
        let ct = crate::ofdm::prepare(&frag, &csel, &stage(progress, 0.7, 0.72)).and_then(|pr| {
            let r = crate::ofdm::find_ct(
                &pr.z,
                pr.sr,
                &crate::ofdm::CtParams::default(),
                &stage(progress, 0.72, 0.85),
            )?;
            let Some(c) = r.candidates.first().copied() else {
                return Ok(None);
            };
            let adp = if c.am >= crate::ofdm::adp::WEAK_AM {
                let mut p = crate::ofdm::OfdmAdpParams::new(c.lu, c.lg);
                p.ls = Some(c.ls_frac.max(c.ls as f64));
                p.band = pr.band;
                match crate::ofdm::ofdm_adp(&pr.z, pr.sr, pr.real, &p, &stage(progress, 0.85, 0.9))
                {
                    Ok(a) => Some(a),
                    Err(OpError::Cancelled) => return Err(OpError::Cancelled),
                    Err(OpError::Invalid(m)) => {
                        adp_err = Some(m);
                        None
                    }
                }
            } else {
                None
            };
            Ok(Some((c, adp)))
        });
        let ct = tool(&mut tools.skipped, "Find CT", ct)?.flatten();
        if let Some(m) = adp_err {
            tools.skipped.push(format!("ADP for OFDM: {m}"));
        }
        timings.push(Timing {
            stage: "find_ct",
            ms: ms(t),
        });
        tools.find_ct = ct.map(|(c, a)| CtSummary {
            am: c.am,
            lu: c.lu,
            lg: c.lg,
            ls: c.ls,
            br: c.br,
            shift: c.shift,
            k: c.k,
            reliability: a.as_ref().map(|a| a.reliability),
            br_exact: a.as_ref().map(|a| a.br),
            shift_exact: a.as_ref().map(|a| a.shift),
            channels: a.as_ref().map(|a| a.channels),
            stable: a.as_ref().and_then(|a| a.stable),
            seconds: csecs,
        });
    } else {
        tools.skipped.push(format!(
            "Find CT: not run ({})",
            if pulsed {
                "pulsed"
            } else if kc < CT_MIN_KURTOSIS {
                "envelope not Gaussian-like"
            } else if abw < CT_MIN_BW_HZ {
                "narrow band"
            } else {
                "lines in the band"
            }
        ));
    }
    // Pseudo-OFDM.
    let comb = feats.lines.len() >= 3;
    let ct_weak = tools
        .find_ct
        .as_ref()
        .is_none_or(|c| c.reliability != Some(OfdmReliability::Reliable));
    let run_pseudo = !pulsed && abw >= CT_MIN_BW_HZ && (comb || (kc >= CT_MIN_KURTOSIS && ct_weak));
    if run_pseudo {
        let t = Instant::now();
        let (psel, psecs) = head_sel(&frag, band, CT_MAX_S);
        let r = tool(
            &mut tools.skipped,
            "pseudo-OFDM",
            crate::ofdm::pseudo_ofdm(
                &frag,
                &psel,
                &crate::ofdm::pseudo::PseudoParams::default(),
                &stage(progress, 0.9, 0.94),
            ),
        )?;
        timings.push(Timing {
            stage: "pseudo_ofdm",
            ms: ms(t),
        });
        // K-6: the multitone grid on the same fragment.
        let t = Instant::now();
        let m = tool(
            &mut tools.skipped,
            "Multitone grid",
            crate::multitone::multitone_within(
                &frag,
                &psel,
                &crate::multitone::MultitoneParams::default(),
                &stage(progress, 0.94, 0.98),
            ),
        )?;
        timings.push(Timing {
            stage: "multitone",
            ms: ms(t),
        });
        tools.multitone = m.map(|m| MultitoneSummary {
            verdict: m.verdict,
            confident: m.confident,
            confidence: m.confidence,
            br: m.br,
            spacing_hz: m.spacing_hz,
            positions: m.positions,
            tones_hz: m.active_band,
            k_median: m.k_median,
            k_constant: m.k_constant,
            contrast_db: m.contrast_db,
            seconds: psecs,
        });
        tools.pseudo = r.map(|r| PseudoSummary {
            spacing_hz: r.spacing_hz,
            br: r.br,
            tones: r.channels_counted,
            tones_hz: r.tones_hz,
            contrast_db: r.contrast_db,
            plausible: r.plausible,
            seconds: psecs,
        });
    } else {
        tools
            .skipped
            .push("pseudo-OFDM, Multitone grid: not run (no comb, no noise-like band)".into());
    }
    // 4–5. Rules and confidence.
    let t = Instant::now();
    let (ranked, params_out) = rules::decide(&feats, &tools);
    timings.push(Timing {
        stage: "rules",
        ms: ms(t),
    });
    timings.push(Timing {
        stage: "total",
        ms: ms(t0),
    });
    let _ = progress(1.0);
    let top = ranked[0].clone();
    Ok(ClassifyResult {
        class: top.class,
        label: top.label.clone(),
        confidence: top.confidence,
        params: params_out,
        ranked,
        selection: Chosen {
            range,
            time_s: (range.0 as f64 / sr, range.1 as f64 / sr),
            band,
            band_auto,
            segment_auto,
            notes,
        },
        features: feats,
        tools,
        timings,
        warnings,
    })
}

#[cfg(test)]
mod run_grid_tests {
    use super::*;
    use crate::fsk::aof::{AofParams, AofPoint, analyse};

    /// AOF points (step 4 samples at 8000 Hz) of a two-tone track whose runs last `runs` s in
    /// turn, a transition block of low quality between them.
    fn track(runs: &[f64]) -> crate::fsk::aof::AofResult {
        let (sr, step) = (8000.0, 4usize);
        let dt = step as f64 / sr;
        let mut pts = Vec::new();
        let mut t = 0.0;
        for (i, &d) in runs.iter().enumerate() {
            let f = if i % 2 == 0 { 1415.0 } else { 1585.0 };
            let end = t + d;
            // One low-quality block straddling the transition.
            pts.push(AofPoint {
                t,
                f: 1500.0,
                q: 0.2,
            });
            t += dt;
            while t < end {
                pts.push(AofPoint { t, f, q: 1.0 });
                t += dt;
            }
        }
        let p = AofParams {
            block: 16,
            step,
            ..AofParams::default()
        };
        analyse(pts, (1300.0, 1700.0), (0, 1), sr, p)
    }

    /// Keyed runs (whole half bits of 75 Bd, an RY idle's 1, 1.5, 2, 2.5 bits) lie on a grid
    /// of half a bit; runs of any length (2–32 ms, as an image's) do not.
    #[test]
    fn keyed_runs_lie_on_a_grid_image_runs_do_not() {
        let bit = 1.0 / 75.0;
        let pattern = [
            2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.5, 1.0, 1.0, 1.0, 1.0, 1.0, 2.5,
        ];
        let keyed: Vec<f64> = pattern.iter().cycle().take(600).map(|k| k * bit).collect();
        let g = run_grid(&track(&keyed)).expect("a grid");
        assert!(g.coherence >= rules::RUN_GRID_KEYED, "{g:?}");
        assert!(g.intervals >= RUN_GRID_MIN_INTERVALS, "{g:?}");
        // The step is a whole fraction of half a bit.
        let k = 0.5 * bit / g.step_s;
        assert!((k - k.round()).abs() < 0.05, "{g:?}");
        // Pseudo-random lengths 2–32 ms.
        let mut x = 12345u64;
        let image: Vec<f64> = (0..600)
            .map(|_| {
                x = x
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                0.002 + 0.03 * ((x >> 11) as f64 / (1u64 << 53) as f64)
            })
            .collect();
        let g = run_grid(&track(&image)).expect("a grid");
        assert!(g.coherence < 0.5, "{g:?}");
        // Too few transitions: none.
        assert_eq!(run_grid(&track(&keyed[..20])), None);
    }
}
