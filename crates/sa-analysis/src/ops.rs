//! Signal-preparation operations of the sonogram's lower toolbar (M2: T-3..T-5, T-13..T-21)
//! and the derived-signal operations of the Br/carrier measurement (M3: T-6 envelope, T-7
//! MFSK clock, T-10 ACF, T-22 CCF, C-4 Correction of BR, W-3/W-4 low-/high-pass of the
//! WaveForm window), as a registry shared by the app and `sa-cli`.
//!
//! An [`Operation`] is an [`OpKind`] plus [`OpParams`] (serde). [`Operation::apply`] takes the
//! parent signal, its V/H selection (G-4) and its [`SignalParams`], and returns a [`Derived`]
//! result: the new signal, the [`OpRecord`] (`op + params`, including the effective selection,
//! G-3), a title suffix like `"Filter 1500–2100 Hz"` and the propagated parameters (G-5: Br
//! always survives; the carrier follows the frequency mapping of the operation). The source
//! signal is never modified (G-2): operations read `&Signal` and build new sample buffers.
//!
//! Long operations report progress and can be cancelled through [`Progress`]; nothing here
//! runs on the UI thread by itself — the app wraps `apply` in a background job.

use std::collections::BTreeMap;

use sa_core::{DocGraph, DocId, OpRecord, Param, Selection, Signal, SignalKind, SignalParams};
use sa_dsp::progress::Progress;
use sa_dsp::resample::{IQ_TO_REAL_CUTOFF, ResampleParams};
use sa_dsp::spectral::{self, BandSpec};
use sa_dsp::{Cancelled, correlate, detect, iir, pointwise, resample};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Default crossfade of Remove rectangle at the time edges, ms.
pub const DEFAULT_FADE_MS: f64 = 5.0;
/// Fewest samples Shift & resample to H band may produce (a narrower band is refused).
pub const MIN_BAND_RESULT: usize = 64;
/// Largest result of an operation, in samples.
pub const MAX_OUTPUT_SAMPLES: usize = 1 << 31;

/// Installed physical memory in bytes, if it can be determined (cached).
pub fn physical_memory() -> Option<u64> {
    static MEM: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *MEM.get_or_init(|| {
        #[cfg(target_os = "linux")]
        {
            let s = std::fs::read_to_string("/proc/meminfo").ok()?;
            let line = s.lines().find(|l| l.starts_with("MemTotal:"))?;
            let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
            Some(kb * 1024)
        }
        #[cfg(target_os = "macos")]
        {
            let out = std::process::Command::new("sysctl")
                .args(["-n", "hw.memsize"])
                .output()
                .ok()?;
            String::from_utf8(out.stdout).ok()?.trim().parse().ok()
        }
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        {
            None
        }
    })
}

fn rayon_threads() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get())
}

/// Memory an operation's result may use: half of the physical memory (16 GiB if unknown).
// TODO(M8): Windows — physical memory via GlobalMemoryStatusEx (currently the 16 GiB fallback).
pub fn memory_budget() -> u64 {
    physical_memory().unwrap_or(32 << 30) / 2
}

/// The operations of the lower toolbar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpKind {
    /// T-3 Filter: keep only the H band.
    Filter,
    /// T-4 Remove band.
    RemoveBand,
    /// T-5 Remove rectangle (V × H).
    RemoveRect,
    /// T-15 Direct translation of the H band to the low range.
    ShiftDown,
    /// T-16 Translation of the H band to the low range with spectrum inversion.
    ShiftDownInverted,
    /// T-17 Spectrum inversion (in the H band, or the whole spectrum).
    Invert,
    /// T-14 I/Q → REAL.
    IqToReal,
    /// T-13 Rigid amplitude limiter.
    Limiter,
    /// T-21 First derivative.
    Derivative,
    /// T-18 Copy the V fragment.
    Copy,
    /// T-19 Resample to a (fractional) sample rate.
    Resample,
    /// T-20 Shift the spectrum by ±Δf.
    Shift,
    /// T-24 Shift & resample to the H band: the band between the H markers fills the whole
    /// frequency axis of the result, the lower marker at its bottom edge
    /// ([`resample::band_to_full`]).
    ShiftResampleBand,
    /// U-1 Remove DC offset: subtract the exact mean of the record (I and Q separately)
    /// ([`sa_dsp::dc::remove_dc`]); only 0 Hz changes.
    RemoveDc,
    /// T-6 Quadrature amplitude detector (envelope) of the record or the V fragment.
    Envelope,
    /// T-7 Modified amplitude detector for the MFSK clock.
    MfskClock,
    /// T-10 ACF of the V fragment (or the whole record): a lag-domain series.
    Acf,
    /// T-22 CCF of the V fragment against the whole record.
    Ccf,
    /// C-4 Correction of BR: resample so that a measured clock becomes the nominal one.
    CorrectBr,
    /// W-3 Low-pass with repeated soft passes (cycles).
    Lowpass,
    /// W-4 High-pass / DC-block.
    Highpass,
    /// U-24 RRC filter of the WaveForm window: zero-phase root-raised-cosine matched filter
    /// for Br (`br`) with roll-off α (`rrc`) ([`sa_dsp::fir::rrc_filter`]).
    Rrc,
    /// P-30…P-35 ISD corrector (blind equalizer, Auto) → corrected I/Q at 8 samples/symbol.
    IsdCorrect,
    /// T-12 Frequency / phase detector: instantaneous frequency of the H band in Hz.
    PhaseDetector,
    /// Double half-wave detector (SA 6.2.1.2, D-4): full-wave rectification of a real signal
    /// (detector output) for the clock line.
    DoubleHalfWave,
}

/// What an operation needs from the window.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Needs {
    /// V markers (time).
    pub time: bool,
    /// H markers (frequency).
    pub freq: bool,
    /// A complex (I/Q) signal.
    pub complex: bool,
}

impl OpKind {
    /// The M2 signal-preparation operations (T-*) of the sonogram's lower toolbar, in toolbar
    /// order. The M3 measurement operations are in [`OpKind::ANALYSIS`]; [`OpKind::every`]
    /// iterates over both.
    pub const ALL: [OpKind; 14] = [
        OpKind::Filter,
        OpKind::RemoveBand,
        OpKind::RemoveRect,
        OpKind::ShiftDown,
        OpKind::ShiftDownInverted,
        OpKind::Invert,
        OpKind::IqToReal,
        OpKind::Limiter,
        OpKind::Derivative,
        OpKind::Copy,
        OpKind::Resample,
        OpKind::Shift,
        OpKind::ShiftResampleBand,
        OpKind::RemoveDc,
    ];

    /// The M3 operations that derive analysis signals (detectors, correlations, Br
    /// correction, WF filters).
    pub const ANALYSIS: [OpKind; 11] = [
        OpKind::Envelope,
        OpKind::MfskClock,
        OpKind::Acf,
        OpKind::Ccf,
        OpKind::CorrectBr,
        OpKind::Lowpass,
        OpKind::Highpass,
        OpKind::Rrc,
        OpKind::IsdCorrect,
        OpKind::PhaseDetector,
        OpKind::DoubleHalfWave,
    ];

    /// Every operation: [`OpKind::ALL`] then [`OpKind::ANALYSIS`].
    pub fn every() -> impl Iterator<Item = OpKind> {
        OpKind::ALL.into_iter().chain(OpKind::ANALYSIS)
    }

    /// Stable name (CLI, `OpRecord::name`).
    pub fn name(self) -> &'static str {
        match self {
            OpKind::Filter => "filter",
            OpKind::RemoveBand => "remove_band",
            OpKind::RemoveRect => "remove_rect",
            OpKind::ShiftDown => "shift_down",
            OpKind::ShiftDownInverted => "shift_down_inv",
            OpKind::Invert => "invert",
            OpKind::IqToReal => "iq_to_real",
            OpKind::Limiter => "limiter",
            OpKind::Derivative => "derivative",
            OpKind::Copy => "copy",
            OpKind::Resample => "resample",
            OpKind::Shift => "shift",
            OpKind::ShiftResampleBand => "shift_resample",
            OpKind::RemoveDc => "remove_dc",
            OpKind::Envelope => "envelope",
            OpKind::MfskClock => "mfsk_clock",
            OpKind::Acf => "acf",
            OpKind::Ccf => "ccf",
            OpKind::CorrectBr => "correct_br",
            OpKind::Lowpass => "lowpass",
            OpKind::Highpass => "highpass",
            OpKind::Rrc => "rrc",
            OpKind::IsdCorrect => "isd_correct",
            OpKind::PhaseDetector => "phase_detector",
            OpKind::DoubleHalfWave => "double_half_wave",
        }
    }

    /// Parse a [`OpKind::name`] (also accepts `-` for `_`, and `lpf` / `hpf`).
    pub fn parse(s: &str) -> Option<OpKind> {
        let s = s.trim().to_ascii_lowercase().replace('-', "_");
        match s.as_str() {
            "lpf" => return Some(OpKind::Lowpass),
            "hpf" | "dc_block" => return Some(OpKind::Highpass),
            "isd" | "isd_corrector" => return Some(OpKind::IsdCorrect),
            "pd" | "phase" | "fm" | "discriminator" | "freq_detector" => {
                return Some(OpKind::PhaseDetector);
            }
            "dhw" | "full_wave" | "rectify" => return Some(OpKind::DoubleHalfWave),
            "dc" | "dc_offset" | "remove_dc_offset" => return Some(OpKind::RemoveDc),
            _ => {}
        }
        OpKind::every().find(|k| k.name() == s)
    }

    /// Button label.
    pub fn label(self) -> &'static str {
        match self {
            OpKind::Filter => "Filter",
            OpKind::RemoveBand => "Remove band",
            OpKind::RemoveRect => "Remove rectangle",
            OpKind::ShiftDown => "Shift band down",
            OpKind::ShiftDownInverted => "Shift band down (inv.)",
            OpKind::Invert => "Invert spectrum",
            OpKind::IqToReal => "I/Q → Real",
            OpKind::Limiter => "Limiter",
            OpKind::Derivative => "Derivative",
            OpKind::Copy => "Copy fragment",
            OpKind::Resample => "Resample",
            OpKind::Shift => "Shift spectrum",
            OpKind::ShiftResampleBand => "Shift & resample to H band",
            OpKind::RemoveDc => "Remove DC offset",
            OpKind::Envelope => "Envelope",
            OpKind::MfskClock => "MFSK clock",
            OpKind::Acf => "ACF",
            OpKind::Ccf => "CCF",
            OpKind::CorrectBr => "Correct Br",
            OpKind::Lowpass => "LPF",
            OpKind::Highpass => "HPF",
            OpKind::Rrc => "RRC",
            OpKind::IsdCorrect => "ISD corrector",
            OpKind::PhaseDetector => "Phase detector",
            OpKind::DoubleHalfWave => "Double half-wave detector",
        }
    }

    /// Tooltip with the SA name of the function.
    pub fn tooltip(self) -> &'static str {
        match self {
            OpKind::Filter => {
                "Filter: keep only the H band (high-order filter, rectangular response). \
                 Opens the result in a new window."
            }
            OpKind::RemoveBand => "Remove band: cut the H band out of the whole recording.",
            OpKind::RemoveRect => {
                "Remove rectangle: cut the H band only between the V markers \
                 (short crossfades at the time edges)."
            }
            OpKind::ShiftDown => {
                "Direct translation of the H band to the low range (no inversion): the lower \
                 H marker lands just above 0 Hz."
            }
            OpKind::ShiftDownInverted => {
                "Translation of the H band to the low range with spectrum inversion: the \
                 upper H marker lands just above 0 Hz."
            }
            OpKind::Invert => {
                "Spectrum inversion inside the H band, or of the whole spectrum when the H \
                 markers are off (fast path)."
            }
            OpKind::IqToReal => {
                "I/Q → REAL: convert an I/Q signal to a real one at twice the sample rate \
                 (frequency f → f + SR/2)."
            }
            OpKind::Limiter => "Rigid amplitude limiter: removes amplitude modulation.",
            OpKind::Derivative => "First derivative (difference of adjacent samples).",
            OpKind::Copy => "Copy the fragment between the V markers to a new window.",
            OpKind::Resample => {
                "Resample to the sample rate in the field (fractional values allowed), \
                 high-quality polyphase resampler."
            }
            OpKind::Shift => "Shift the spectrum by ±Δf Hz (fractional values allowed).",
            OpKind::ShiftResampleBand => {
                "Shift & resample to H band: the band between the H markers fills the whole \
                 frequency axis of the result, the lower marker at the bottom edge. Real: \
                 shifted to 0…Δf at SR = 2·Δf; I/Q: centred at SR = Δf (lower marker at \
                 −SR/2). The SR is rounded up to whole hertz."
            }
            OpKind::RemoveDc => {
                "Remove DC offset: subtract the exact mean of the whole record (I and Q \
                 separately for I/Q). Only 0 Hz changes: no filter, no transient, no phase \
                 shift. The removed offset is shown in Info."
            }
            OpKind::Envelope => {
                "Quadrature amplitude detector: envelope |z| of the analytic signal of the H band \
                 (or the whole band), for the V fragment or the whole record, mean removed. The \
                 symbol clock of PSK/QAM shows up as a spectral line at Br."
            }
            OpKind::MfskClock => {
                "Modified amplitude detector for MFSK: magnitude of the derivative of the \
                 smoothed instantaneous frequency of the H band. Pulses at the symbol \
                 transitions give a spectral line at Br also for constant-envelope signals \
                 (FSK, MFSK, MSK, GMSK)."
            }
            OpKind::Acf => {
                "ACF: normalized autocorrelation of the V fragment (or the whole record), as a \
                 function of the lag. Peaks show periods (1/lag)."
            }
            OpKind::Ccf => {
                "CCF: normalized cross-correlation of the V fragment with the whole record; \
                 peaks (up to 1) show where the fragment repeats."
            }
            OpKind::CorrectBr => {
                "Correction of BR: resample the record so that the measured clock becomes the \
                 nominal one (e.g. 2373 → 2400 Bd after a sound-card SR error). The sample \
                 rate stays the same; all frequencies scale by nominal / measured."
            }
            OpKind::Lowpass => {
                "Low-pass filter: zero-phase 2nd-order Butterworth, −6 dB at the cut-off per \
                 cycle; repeat for softer, steeper filtering."
            }
            OpKind::Rrc => {
                "RRC filter: zero-phase root-raised-cosine matched filter for Br with roll-off \
                 α (−3 dB at Br/2, nothing above (1 + α)·Br/2), DC gain 1, no time shift; \
                 cleans the symbols of a PSK / FSK signal or a detector output. 16 symbols \
                 long (4/α for α < 0.2: slower, longer transients at the ends); at most 4096 \
                 samples per symbol."
            }
            OpKind::IsdCorrect => {
                "ISD corrector: blind adaptive equalizer (AM = constant modulus, X^N = line of \
                 the N-th power; improved = decision-directed after convergence) run to \
                 convergence (Auto). The corrected signal opens as a new I/Q window at 8 \
                 samples per symbol (demodulate it with clock recovery and RRC off)."
            }
            OpKind::PhaseDetector => {
                "Frequency / phase detector (discriminator): instantaneous frequency of the H \
                 band in Hz, high-linearity and wideband (exact phase difference about the band \
                 centre); clicks at low SNR are held and the output is limited to the band. \
                 When Br is known a soft Gaussian LPF (−6 dB at 1.5·Br, at Br for FSK-2 / n-Ary 2; no overshoot) follows. The result opens as a \
                 WF window in Hz (histogram, Count freqs, FSK-2 / MFSK demodulators)."
            }
            OpKind::Highpass => {
                "High-pass / DC-block: causal 1st-order high-pass (−3 dB at the cut-off), \
                 models the AC coupling of a hardware discriminator."
            }
            OpKind::DoubleHalfWave => {
                "Double half-wave detector (SA 6.2.1.2): full-wave rectification |x − mean| of \
                 a real signal that is the keying voltage after an FSK / FM / AM detector \
                 (phase-detector output, discriminator recording), of the H band if set, for \
                 the V fragment or the whole record, mean removed. Fast; gives the clock line \
                 at Br for FSK-2, C4FM and similar signals where other detectors fail."
            }
        }
    }

    /// Required selection / signal kind.
    pub fn needs(self) -> Needs {
        let (time, freq, complex) = match self {
            OpKind::Filter | OpKind::RemoveBand => (false, true, false),
            OpKind::RemoveRect => (true, true, false),
            OpKind::ShiftDown
            | OpKind::ShiftDownInverted
            | OpKind::PhaseDetector
            | OpKind::ShiftResampleBand => (false, true, false),
            OpKind::Copy | OpKind::Ccf => (true, false, false),
            OpKind::IqToReal => (false, false, true),
            _ => (false, false, false),
        };
        Needs {
            time,
            freq,
            complex,
        }
    }

    /// `true` if the operation reads the V markers itself (a fragment, or a time range of
    /// the record); the others process the whole record whatever the V markers. `sa op --t`
    /// cuts the fragment first for those.
    pub fn uses_time(self) -> bool {
        matches!(
            self,
            OpKind::RemoveRect
                | OpKind::Copy
                | OpKind::Envelope
                | OpKind::MfskClock
                | OpKind::DoubleHalfWave
                | OpKind::Acf
                | OpKind::Ccf
                | OpKind::IsdCorrect
                | OpKind::PhaseDetector
        )
    }
}

/// ISD: where the training span starts (`start=SEC` or `start_sample=N`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IsdStart {
    /// Seconds from the start of the record.
    Seconds(f64),
    /// Record sample.
    Sample(u64),
}

/// Parameters of an operation; each operation reads the fields it uses (`None` → default).
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct OpParams {
    /// Band filters: edge (transition) width in Hz; default `sr/1024`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub transition_hz: Option<f64>,
    /// Band filters / resampler: stopband attenuation in dB (default 90 / 100).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub atten_db: Option<f64>,
    /// Shift band down: guard between 0 Hz and the band, Hz; default 5 % of the bandwidth.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub guard_hz: Option<f64>,
    /// Resample: target sample rate in Hz (required).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sr: Option<f64>,
    /// Shift spectrum: Δf in Hz (required).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hz: Option<f64>,
    /// Limiter: clip threshold; `None` → ideal limiter (sign / unit magnitude).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub threshold: Option<f64>,
    /// Derivative: multiply by the sample rate (units per second).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scale_by_sr: Option<bool>,
    /// Resample / I/Q → Real: passband edge as a fraction of the lower Nyquist.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cutoff: Option<f64>,
    /// Remove rectangle: crossfade at the time edges, ms (default 5).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fade_ms: Option<f64>,
    /// Envelope: subtract the mean (default `true`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub remove_dc: Option<bool>,
    /// MFSK clock: −6 dB cut-off of the instantaneous-frequency smoothing, Hz (default half
    /// the H bandwidth, or sr/8).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub smooth_hz: Option<f64>,
    /// LPF / HPF: cut-off frequency in Hz (required).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cutoff_hz: Option<f64>,
    /// LPF: number of passes ("cycles"), default 1.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub passes: Option<u32>,
    /// ACF: largest lag in seconds (default half the fragment).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_lag_s: Option<f64>,
    /// Correct Br: measured clock in Bd (default: the document's Br).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub br_measured: Option<f64>,
    /// Correct Br: nominal clock in Bd (required).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub br_nominal: Option<f64>,
    /// ISD / RRC: symbol rate (default: the document's Br).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub br: Option<f64>,
    /// ISD: carrier in Hz (default: the document's carrier).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub carrier: Option<f64>,
    /// ISD: AM (constant modulus) criterion (default on unless X^N only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub am: Option<bool>,
    /// ISD: X^N criterion.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub xn: Option<bool>,
    /// ISD: degree N of the X^N criterion (default 4).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub degree: Option<u32>,
    /// ISD: number of T/2 taps (default 21).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub taps: Option<u32>,
    /// ISD: gradient iterations per Step (default 10).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blocks: Option<u32>,
    /// ISD: most Steps of Auto (default 40).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub steps: Option<u32>,
    /// ISD: improved (decision-directed) algorithm (default on).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub improved: Option<bool>,
    /// ISD: first record sample of the training span (P-55; `start=SEC` in seconds, or
    /// `start_sample=N`), as the app's corrector trained on its upper graph's window; absent:
    /// the start of the fragment.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub isd_start: Option<IsdStart>,
    /// ISD: training symbols (default 20 000; the app's window gives 2048…20 000).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub training: Option<u32>,
    /// ISD: tracking step of the corrected output (P-55, `track=MU`). [`Operation::parse`] sets
    /// [`crate::isd::TRACK_MU`] when it is not given; absent in a stored operation (made before
    /// the tracking): 0, the trained taps unchanged, so such documents replay identically.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub track: Option<f64>,
    /// ISD: n-Ary of PSK (default: the document's n-Ary, else 4).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n_ary: Option<u32>,
    /// ISD: constellation family (default PSK).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub constellation: Option<crate::phaseplane::ConstellationKind>,
    /// ISD: matched RRC roll-off of the front-end (0 = off; default 0.35). RRC filter: its
    /// roll-off α (0.05…1, default 0.5).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rrc: Option<f64>,
    /// Phase detector: LPF after the detector (default on when Br is known; Gaussian, cut-off
    /// `cutoff_hz`, default 1.5·Br, `passes` passes).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lpf: Option<bool>,
    /// Phase detector: hold clicks (default on).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub declick: Option<bool>,
}

impl OpParams {
    /// Set a parameter from `key=value` text (CLI, screenshot mode).
    pub fn set(&mut self, key: &str, value: &str) -> Result<(), String> {
        let num = || -> Result<f64, String> {
            value
                .trim()
                .parse::<f64>()
                .ok()
                .filter(|v| v.is_finite())
                .ok_or_else(|| format!("bad value '{value}' for '{key}'"))
        };
        let flag = || -> Result<bool, String> {
            match value.trim() {
                "1" | "true" | "yes" | "on" => Ok(true),
                "0" | "false" | "no" | "off" => Ok(false),
                _ => Err(format!("bad value '{value}' for '{key}'")),
            }
        };
        match key.trim().replace('-', "_").as_str() {
            "transition" | "transition_hz" => self.transition_hz = Some(num()?),
            "atten" | "atten_db" => self.atten_db = Some(num()?),
            "guard" | "guard_hz" => self.guard_hz = Some(num()?),
            "sr" => self.sr = Some(num()?),
            "hz" | "df" => self.hz = Some(num()?),
            "threshold" => self.threshold = Some(num()?),
            "cutoff" => self.cutoff = Some(num()?),
            "fade" | "fade_ms" => self.fade_ms = Some(num()?),
            "scale_by_sr" | "scale" => self.scale_by_sr = Some(flag()?),
            "remove_dc" | "dc" => self.remove_dc = Some(flag()?),
            "smooth" | "smooth_hz" => self.smooth_hz = Some(num()?),
            "cutoff_hz" | "fc" => self.cutoff_hz = Some(num()?),
            "passes" | "cycles" => {
                let v = num()?;
                if !(v >= 1.0 && v <= f64::from(iir::MAX_CYCLES) && v.fract() == 0.0) {
                    return Err(format!(
                        "'{key}' must be a whole number from 1 to {}",
                        iir::MAX_CYCLES
                    ));
                }
                self.passes = Some(v as u32);
            }
            "max_lag" | "max_lag_s" => self.max_lag_s = Some(num()?),
            "measured" | "br_measured" => self.br_measured = Some(num()?),
            "nominal" | "br_nominal" => self.br_nominal = Some(num()?),
            "br" => self.br = Some(num()?),
            "carrier" | "fc_hz" => self.carrier = Some(num()?),
            "mode" => match value.trim().to_ascii_lowercase().as_str() {
                "am" => (self.am, self.xn) = (Some(true), Some(false)),
                "xn" | "x^n" => (self.am, self.xn) = (Some(false), Some(true)),
                "both" | "am+xn" => (self.am, self.xn) = (Some(true), Some(true)),
                _ => return Err(format!("bad mode '{value}' (am, xn, both)")),
            },
            "am" => self.am = Some(flag()?),
            "xn" => self.xn = Some(flag()?),
            "improved" => self.improved = Some(flag()?),
            "start" | "start_s" => {
                let v = num()?;
                if !(v.is_finite() && v >= 0.0) {
                    return Err(format!("'{key}' must be seconds ≥ 0"));
                }
                self.isd_start = Some(IsdStart::Seconds(v));
            }
            "start_sample" => {
                let v = num()?;
                if !(v >= 0.0 && v.fract() == 0.0 && v < 1e15) {
                    return Err(format!("'{key}' must be a whole sample number ≥ 0"));
                }
                self.isd_start = Some(IsdStart::Sample(v as u64));
            }
            "training" => {
                let v = num()?;
                if !((64.0..=1_000_000.0).contains(&v) && v.fract() == 0.0) {
                    return Err(format!(
                        "'{key}' must be a whole number of symbols (64 … 10⁶)"
                    ));
                }
                self.training = Some(v as u32);
            }
            "track" => {
                let v = num()?;
                if !(0.0..=0.5).contains(&v) {
                    return Err(format!("'{key}' must be from 0 to 0.5"));
                }
                self.track = Some(v);
            }
            "degree" | "taps" | "blocks" | "steps" | "n_ary" | "nary" => {
                let v = num()?;
                if !((1.0..=10_000.0).contains(&v) && v.fract() == 0.0) {
                    return Err(format!("'{key}' must be a whole number ≥ 1"));
                }
                let v = Some(v as u32);
                match key.trim().replace('-', "_").as_str() {
                    "degree" => self.degree = v,
                    "taps" => self.taps = v,
                    "blocks" => self.blocks = v,
                    "steps" => self.steps = v,
                    _ => self.n_ary = v,
                }
            }
            "constellation" | "kind" => {
                self.constellation = Some(
                    crate::phaseplane::ConstellationKind::parse(value).ok_or_else(|| {
                        format!("bad constellation '{value}' (psk, qam16, qam32, qam64)")
                    })?,
                )
            }
            "rrc" | "alpha" => self.rrc = Some(num()?),
            "lpf" => self.lpf = Some(flag()?),
            "declick" => self.declick = Some(flag()?),
            _ => return Err(format!("unknown parameter '{key}'")),
        }
        Ok(())
    }

    fn band_spec(&self) -> BandSpec {
        BandSpec {
            transition_hz: self.transition_hz,
            atten_db: self.atten_db.unwrap_or(sa_dsp::fir::DEFAULT_ATTEN_DB),
        }
    }
}

/// An operation with its parameters.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Operation {
    /// Which operation.
    pub kind: OpKind,
    /// Its parameters.
    pub params: OpParams,
}

/// Why an operation did not produce a result.
#[derive(Debug, Clone, PartialEq)]
pub enum OpError {
    /// Stopped by the user.
    Cancelled,
    /// Missing selection, wrong signal kind or bad parameters (user-facing message).
    Invalid(String),
}

impl std::fmt::Display for OpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            OpError::Cancelled => f.write_str("cancelled"),
            OpError::Invalid(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for OpError {}

impl From<Cancelled> for OpError {
    fn from(_: Cancelled) -> Self {
        OpError::Cancelled
    }
}

/// Result of an operation: everything needed for a new document node.
#[derive(Debug, Clone)]
pub struct Derived {
    /// The new signal.
    pub signal: Signal,
    /// `op + params` with the effective selection (G-3).
    pub record: OpRecord,
    /// Title suffix, e.g. `"Filter 1500–2100 Hz"`.
    pub label: String,
    /// Propagated parameters (G-5).
    pub params: SignalParams,
}

/// Largest deviation of a Filter / Remove band DC gain from 1 for its output to keep the
/// phase detector's Hz scale (0.1 % of the absolute frequency).
const DC_KEPT_TOL: f64 = 1e-3;

/// Key of the removed DC offset in an operation record (Remove DC offset, and a file opened
/// with "Remove DC offset"): `[dc]` for a real record, `[I, Q]` for I/Q, in the units of the samples.
pub const DC_KEY: &str = "dc";

/// The DC offset removed by the document's operation record, if any (U-1): the Remove DC
/// offset operation, or a file opened with "Remove DC offset".
pub fn removed_dc(op: &OpRecord) -> Option<sa_dsp::dc::DcOffset> {
    let v: Vec<f64> = op
        .params
        .get(DC_KEY)?
        .as_array()?
        .iter()
        .map(|v| v.as_f64())
        .collect::<Option<_>>()?;
    sa_dsp::dc::DcOffset::from_slice(&v)
}

/// Separator between a parent title and the operation label.
pub const TITLE_SEP: &str = " ▸ ";

/// Compact number: up to `dec` decimals, trailing zeros removed.
fn num(v: f64, dec: usize) -> String {
    let s = format!("{v:.dec$}");
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        s
    }
}

fn band_text(lo: f64, hi: f64) -> String {
    format!("{}–{} Hz", num(lo, 2), num(hi, 2))
}

impl Operation {
    /// Operation with default parameters.
    pub fn new(kind: OpKind) -> Self {
        Operation {
            kind,
            params: OpParams::default(),
        }
    }

    /// Build from a name and `key=value` pairs.
    pub fn parse(name: &str, args: &[(String, String)]) -> Result<Operation, String> {
        let kind = OpKind::parse(name).ok_or_else(|| {
            let names: Vec<_> = OpKind::every().map(|k| k.name()).collect();
            format!("unknown operation '{name}' (one of: {})", names.join(", "))
        })?;
        let mut op = Operation::new(kind);
        for (k, v) in args {
            op.params.set(k, v)?;
        }
        // P-55: a corrector run now (CLI, app) tracks with the default step, as `sa demod
        // --isd` and SaveAs; the step is stored with the operation, so only an operation
        // stored before the tracking (no `track`) replays with the trained taps unchanged.
        if kind == OpKind::IsdCorrect && op.params.track.is_none() {
            op.params.track = Some(crate::isd::TRACK_MU);
        }
        Ok(op)
    }

    /// H band of `sel` clamped to the signal's frequency range (`[0, sr/2]` for real signals,
    /// `[−sr/2, sr/2]` for complex ones). A band entirely outside the range (e.g. a negative
    /// band on a real signal) is rejected, so `sa-dsp` always gets an in-range band.
    fn band(&self, sig: &Signal, sel: &Selection) -> Result<(f64, f64), String> {
        let (lo, hi) = sel.freq.ok_or("set the H markers (frequency band) first")?;
        let sr = sig.info.sample_rate;
        let (min, max) = match sig.info.kind {
            SignalKind::Real => (0.0, sr / 2.0),
            SignalKind::Complex => (-sr / 2.0, sr / 2.0),
        };
        let (lo, hi) = (lo.min(hi).clamp(min, max), lo.max(hi).clamp(min, max));
        if lo.is_nan() || hi.is_nan() || hi <= lo {
            return Err("the H band is empty".into());
        }
        Ok((lo, hi))
    }

    /// The H band if the H markers are set (clamped as in [`Operation::band`]).
    fn opt_band(&self, sig: &Signal, sel: &Selection) -> Result<Option<(f64, f64)>, String> {
        if sel.freq.is_none() {
            Ok(None)
        } else {
            self.band(sig, sel).map(Some)
        }
    }

    /// The V interval, or the whole signal without V markers.
    fn range_or_all(&self, sig: &Signal, sel: &Selection) -> (usize, usize) {
        sel.time_clamped(sig.info.len).unwrap_or((0, sig.info.len))
    }

    /// ACF: largest lag in samples for a fragment of `len` samples.
    fn max_lag(&self, len: usize, sr: f64) -> usize {
        self.params
            .max_lag_s
            .filter(|s| s.is_finite() && *s > 0.0)
            .map_or(len / 2, |s| {
                (s * sr).round().min(usize::MAX as f64) as usize
            })
            .min(len.saturating_sub(1))
    }

    /// Correct Br: `(measured, nominal)`.
    fn br_pair(&self) -> Result<(f64, f64), String> {
        let ok = |v: Option<f64>| v.filter(|v| v.is_finite() && *v > 0.0);
        let m = ok(self.params.br_measured)
            .ok_or("enter the measured Br (or set the document's Br first)")?;
        let n = ok(self.params.br_nominal).ok_or("enter the nominal Br")?;
        if !(0.25..=4.0).contains(&(n / m)) {
            return Err(format!(
                "nominal / measured = {:.4} is outside 0.25…4; check the values",
                n / m
            ));
        }
        Ok((m, n))
    }

    fn time(&self, sig: &Signal, sel: &Selection) -> Result<(usize, usize), String> {
        if sel.time.is_none() {
            return Err("set the V markers (time interval) first".into());
        }
        sel.time_clamped(sig.info.len)
            .ok_or_else(|| "the V interval is empty".into())
    }

    /// Estimated result size `(samples, bytes)` including the largest intermediate buffer.
    /// `None` if it cannot be computed (invalid parameters, overflow).
    pub fn output_size(&self, sig: &Signal, sel: &Selection) -> Option<(usize, u64)> {
        let len = sig.info.len;
        let sr = sig.info.sample_rate;
        let width: u64 = match sig.info.kind {
            SignalKind::Real => 4,
            SignalKind::Complex => 8,
        };
        Some(match self.kind {
            OpKind::Resample => {
                let target = self.params.sr?;
                if !(target.is_finite() && target > 0.0) {
                    return None;
                }
                let n = resample::resampled_len(len, sr, target);
                (n, (n as u64).checked_mul(width)?)
            }
            // The mixed complex copy of the input, then the (smaller) result.
            OpKind::ShiftResampleBand => {
                let (lo, hi) = self.band(sig, sel).ok()?;
                let complex = sig.info.kind == SignalKind::Complex;
                let n_c = resample::resampled_len(len, sr, resample::band_rate(lo, hi, true));
                let n = if complex { n_c } else { n_c.checked_mul(2)? };
                (
                    n,
                    (len as u64)
                        .checked_mul(8)?
                        .checked_add((n_c as u64).checked_mul(8 * 2)?)?,
                )
            }
            // Complex ×2 interpolation, then the real result.
            OpKind::IqToReal => {
                let n = len.checked_mul(2)?;
                (n, (n as u64).checked_mul(8 + 4)?)
            }
            OpKind::Copy => {
                let n = sel.time_clamped(len).map_or(0, |(a, b)| b - a);
                (n, n as u64 * width)
            }
            // Analytic signal (complex f32), output, and (MFSK) two f32 intermediates.
            OpKind::Envelope
            | OpKind::MfskClock
            | OpKind::PhaseDetector
            | OpKind::DoubleHalfWave => {
                let (a, b) = self.range_or_all(sig, sel);
                let n = b - a;
                (n, (n as u64).checked_mul(28)?)
            }
            OpKind::Acf => {
                let (a, b) = self.range_or_all(sig, sel);
                let n = b - a;
                let l = self.max_lag(n, sr);
                let threads = rayon_threads() as u64;
                let fft = correlate::acf_fft_len(n, l) as u64;
                let out = l as u64 + 1;
                (
                    l + 1,
                    out.checked_mul(20)?
                        .checked_add(threads.checked_mul(fft)?.checked_mul(32)?)?,
                )
            }
            OpKind::Ccf => {
                let m = sel.time_clamped(len).map_or(0, |(a, b)| b - a);
                let n = len.saturating_sub(m) + 1;
                let threads = rayon_threads() as u64;
                let fft = correlate::ccf_fft_len(m) as u64;
                (
                    n,
                    (n as u64)
                        .checked_mul(4)?
                        .checked_add(threads.checked_mul(fft)?.checked_mul(24)?)?,
                )
            }
            OpKind::CorrectBr => {
                let (m, nom) = self.br_pair().ok()?;
                let n = resample::resampled_len(len, sr * nom / m, sr);
                (n, (n as u64).checked_mul(width)?)
            }
            OpKind::Lowpass => (
                len,
                iir::lowpass_memory(len, sig.info.kind == SignalKind::Complex)?,
            ),
            // Component copies, per-component results and the output.
            OpKind::Highpass => (len, (len as u64).checked_mul(3 * width)?),
            OpKind::IsdCorrect => {
                let (a, b) = self.range_or_all(sig, sel);
                let n = match self.params.br {
                    Some(br) if br > 0.0 && sr > 0.0 => {
                        ((b - a) as f64 * crate::isd::OUTPUT_SPS * br / sr).ceil() as usize
                    }
                    _ => b - a,
                };
                (n, (n as u64).checked_mul(8 * 3)?)
            }
            _ => (len, len as u64 * width),
        })
    }

    /// Check that the operation can run on `sig` with `sel`; the error explains what is
    /// missing (shown as the disabled button's tooltip).
    pub fn check(&self, sig: &Signal, sel: &Selection) -> Result<(), String> {
        let needs = self.kind.needs();
        if needs.complex && sig.info.kind != SignalKind::Complex {
            return Err("needs an I/Q (complex) signal".into());
        }
        if needs.freq {
            self.band(sig, sel)?;
        }
        if needs.time {
            self.time(sig, sel)?;
        }
        let sr = sig.info.sample_rate;
        if !(sr.is_finite() && sr > 0.0) {
            return Err("the signal has no valid sample rate".into());
        }
        match self.kind {
            OpKind::Resample => match self.params.sr {
                Some(t) if t.is_finite() && t > 0.0 => {}
                _ => return Err("enter a target sample rate > 0".into()),
            },
            OpKind::Shift => match self.params.hz {
                Some(h) if h.is_finite() => {}
                _ => return Err("enter the shift Δf in Hz".into()),
            },
            OpKind::CorrectBr => {
                self.br_pair()?;
            }
            OpKind::ShiftResampleBand => {
                let (lo, hi) = self.band(sig, sel)?;
                let rate = resample::band_rate(lo, hi, sig.info.kind == SignalKind::Complex);
                let n = resample::resampled_len(sig.info.len, sr, rate);
                if n < MIN_BAND_RESULT {
                    return Err(format!(
                        "the band is too narrow for this record: the result would have {n} \
                         samples at {} Hz (at least {MIN_BAND_RESULT})",
                        num(rate, 3)
                    ));
                }
            }
            OpKind::Lowpass | OpKind::Highpass => match self.params.cutoff_hz {
                Some(f) if f.is_finite() && f > 0.0 && f < sr / 2.0 => {}
                _ => {
                    return Err(format!(
                        "enter a cut-off frequency between 0 and {} Hz",
                        num(sr / 2.0, 3)
                    ));
                }
            },
            OpKind::Rrc => {
                let complex = sig.info.kind == SignalKind::Complex;
                let max = rrc_max_br(sr, complex);
                if let Some(br) = self.params.br
                    && !(br.is_finite() && br > 0.0 && br <= max)
                {
                    return Err(if complex {
                        format!(
                            "enter a Br between 0 and {} Bd ({}·Fd, the limit for I/Q)",
                            num(max, 3),
                            crate::phaseplane::MAX_BR_IQ
                        )
                    } else {
                        format!(
                            "enter a Br between 0 and {} Bd (at least 2 samples per symbol \
                             on a real record)",
                            num(max, 3)
                        )
                    });
                }
                if let Some(br) = self.params.br {
                    rrc_rate_ok(sr, br)?;
                }
                if let Some(a) = self.params.rrc
                    && !(a.is_finite() && (0.05..=1.0).contains(&a))
                {
                    return Err("the RRC roll-off α must be 0.05…1".into());
                }
            }
            OpKind::DoubleHalfWave => {
                if sig.info.kind == SignalKind::Complex {
                    return Err("needs a real signal (a detector output, e.g. of the Phase \
                                detector); for I/Q use the quadrature amplitude detector (11)"
                        .into());
                }
                self.opt_band(sig, sel)?;
            }
            OpKind::MfskClock => {
                if let Some(f) = self.params.smooth_hz
                    && !(f.is_finite() && f > 0.0)
                {
                    return Err("the smoothing cut-off must be > 0 Hz".into());
                }
            }
            OpKind::Acf => {
                let (a, b) = self.range_or_all(sig, sel);
                if b - a < 2 {
                    return Err("the fragment is too short for an ACF".into());
                }
            }
            OpKind::Ccf => {
                let (a, b) = self.time(sig, sel)?;
                if b - a < 2 {
                    return Err("the V fragment is too short for a CCF".into());
                }
                if b - a >= sig.info.len {
                    return Err(
                        "the V fragment covers the whole record; select a shorter fragment".into(),
                    );
                }
            }
            OpKind::Invert if sel.freq.is_some() => {
                let (lo, hi) = self.band(sig, sel)?;
                let min = spectral::min_invert_band(sr, &self.params.band_spec());
                if hi - lo < min {
                    return Err(format!(
                        "the H band is too narrow to invert inside it: at least {min:.1} Hz \
                         is needed at this sample rate"
                    ));
                }
            }
            _ => {}
        }
        let gb = |b: u64| b as f64 / f64::from(1u32 << 30);
        let (n, bytes) = self
            .output_size(sig, sel)
            .ok_or("the result would be too large")?;
        let budget = memory_budget();
        if n > MAX_OUTPUT_SAMPLES || bytes > budget {
            return Err(format!(
                "the result would have {n} samples ({:.2} GB); the limit is {} samples and \
                 {:.1} GB (half of the memory) — choose a lower sample rate or a shorter \
                 fragment",
                gb(bytes),
                MAX_OUTPUT_SAMPLES,
                gb(budget)
            ));
        }
        Ok(())
    }

    /// Run the operation on `sig` with the window's selection `sel` and parameters `parent`.
    pub fn apply(
        &self,
        sig: &Signal,
        sel: &Selection,
        parent: &SignalParams,
        progress: Progress<'_>,
    ) -> Result<Derived, OpError> {
        self.check(sig, sel).map_err(OpError::Invalid)?;
        let x = &sig.samples;
        let sr = sig.info.sample_rate;
        let p = &self.params;
        let spec = p.band_spec();
        let mut rec: BTreeMap<String, Value> = match serde_json::to_value(p) {
            Ok(Value::Object(m)) => m.into_iter().collect(),
            _ => BTreeMap::new(),
        };
        // Carrier and Br mappings of the operation (None → the parameter is removed).
        let mut carrier: Box<dyn Fn(f64) -> Option<f64>> = Box::new(Some);
        let mut br_map: Box<dyn Fn(f64) -> Option<f64>> = Box::new(Some);
        let mut out_sr = sr;
        let mut isd_carrier: Option<f64> = None;
        let mut isd_br: Option<Param> = None;
        let mut isd_n_ary: Option<u32> = None;
        // Every frequency moves by this (Shift, Shift band down, Shift & resample, I/Q → Real):
        // the RF centre (F-11) moves the other way.
        let mut freq_move = 0.0;
        let (samples, label) = match self.kind {
            OpKind::Filter | OpKind::RemoveBand => {
                let band = self.band(sig, sel).map_err(OpError::Invalid)?;
                rec.insert("band".into(), json!([band.0, band.1]));
                let keep = self.kind == OpKind::Filter;
                let y = spectral::filter_band(x, sr, band, keep, &spec, progress)?;
                let inside = move |c: f64| c >= band.0 && c <= band.1;
                carrier = if keep {
                    Box::new(move |c| inside(c).then_some(c))
                } else {
                    Box::new(move |c| (!inside(c)).then_some(c))
                };
                (
                    y,
                    format!("{} {}", self.kind.label(), band_text(band.0, band.1)),
                )
            }
            OpKind::RemoveRect => {
                let band = self.band(sig, sel).map_err(OpError::Invalid)?;
                let t = self.time(sig, sel).map_err(OpError::Invalid)?;
                let fade_ms = p.fade_ms.unwrap_or(DEFAULT_FADE_MS).max(0.0);
                let fade = (fade_ms * sr / 1000.0).round() as usize;
                rec.insert("band".into(), json!([band.0, band.1]));
                rec.insert("time".into(), json!([t.0, t.1]));
                rec.insert("fade_samples".into(), json!(fade));
                let y = spectral::remove_rect(x, sr, t, band, fade, &spec, progress)?;
                (
                    y,
                    format!(
                        "Remove rectangle {}–{} s, {}",
                        num(t.0 as f64 / sr, 3),
                        num(t.1 as f64 / sr, 3),
                        band_text(band.0, band.1)
                    ),
                )
            }
            OpKind::ShiftDown | OpKind::ShiftDownInverted => {
                let band = self.band(sig, sel).map_err(OpError::Invalid)?;
                let inverted = self.kind == OpKind::ShiftDownInverted;
                let guard = p
                    .guard_hz
                    .unwrap_or_else(|| spectral::default_guard(band.0, band.1));
                let s = spectral::translate_shift(band.0, band.1, guard, inverted);
                rec.insert("band".into(), json!([band.0, band.1]));
                rec.insert("guard_hz".into(), json!(guard));
                rec.insert("shift_hz".into(), json!(s));
                let y = spectral::translate_down(x, sr, band, guard, inverted, &spec, progress)?;
                freq_move = s;
                carrier = Box::new(move |c| {
                    (c >= band.0 && c <= band.1).then_some(if inverted { s - c } else { c + s })
                });
                let what = if inverted {
                    "Shift band down (inverted)"
                } else {
                    "Shift band down"
                };
                (y, format!("{what} {}", band_text(band.0, band.1)))
            }
            OpKind::Invert => {
                let band = if sel.freq.is_some() {
                    Some(self.band(sig, sel).map_err(OpError::Invalid)?)
                } else {
                    None
                };
                let y = spectral::invert(x, sr, band, &spec, progress)?;
                match band {
                    Some((lo, hi)) => {
                        rec.insert("band".into(), json!([lo, hi]));
                        carrier = Box::new(move |c| {
                            Some(if c >= lo && c <= hi { lo + hi - c } else { c })
                        });
                        (y, format!("Invert {}", band_text(lo, hi)))
                    }
                    None => {
                        rec.insert("band".into(), Value::Null);
                        carrier = match sig.info.kind {
                            SignalKind::Real => Box::new(move |c| Some(sr / 2.0 - c)),
                            SignalKind::Complex => Box::new(|c| Some(-c)),
                        };
                        (y, "Invert spectrum".to_string())
                    }
                }
            }
            OpKind::IqToReal => {
                let v = x
                    .as_complex()
                    .ok_or_else(|| OpError::Invalid("needs an I/Q (complex) signal".into()))?;
                let cutoff = p.cutoff.unwrap_or(IQ_TO_REAL_CUTOFF);
                let (y, sr2) = resample::iq_to_real(v, sr, cutoff, progress)?;
                out_sr = sr2;
                rec.insert("sr_out".into(), json!(sr2));
                freq_move = sr / 2.0;
                carrier = Box::new(move |c| Some(c + sr / 2.0));
                (y.into(), "I/Q → Real".to_string())
            }
            OpKind::Limiter => {
                let y = pointwise::limiter(x, p.threshold.map(|t| t as f32));
                (
                    y,
                    match p.threshold {
                        Some(t) => format!("Limiter {}", num(t, 4)),
                        None => "Limiter".to_string(),
                    },
                )
            }
            OpKind::Derivative => {
                let scale = if p.scale_by_sr.unwrap_or(false) {
                    sr
                } else {
                    1.0
                };
                (pointwise::derivative(x, scale), "Derivative".to_string())
            }
            OpKind::Copy => {
                let t = self.time(sig, sel).map_err(OpError::Invalid)?;
                rec.insert("time".into(), json!([t.0, t.1]));
                (
                    pointwise::copy_range(x, t),
                    format!(
                        "Copy {}–{} s",
                        num(t.0 as f64 / sr, 3),
                        num(t.1 as f64 / sr, 3)
                    ),
                )
            }
            OpKind::Resample => {
                let target = p.sr.unwrap_or(sr);
                let rp = ResampleParams {
                    cutoff: p.cutoff.unwrap_or(ResampleParams::default().cutoff),
                    atten_db: p.atten_db.unwrap_or(ResampleParams::default().atten_db),
                };
                let y =
                    resample::try_resample(x, sr, target, &rp, progress).map_err(|e| match e {
                        resample::ResampleError::Cancelled => OpError::Cancelled,
                        e => OpError::Invalid(e.to_string()),
                    })?;
                out_sr = target;
                rec.insert("sr_in".into(), json!(sr));
                rec.insert("sr_out".into(), json!(target));
                // Physical frequencies are preserved; content above the new Nyquist is gone.
                let nyq = target.min(sr) / 2.0;
                carrier = Box::new(move |c| (c.abs() < nyq).then_some(c));
                (y, format!("Resample {} Hz", num(target, 6)))
            }
            OpKind::Shift => {
                let hz = p.hz.unwrap_or(0.0);
                let y = spectral::shift(x, sr, hz, &spec, progress)?;
                freq_move = hz;
                carrier = match sig.info.kind {
                    // Real: content leaving (0, sr/2) is removed.
                    SignalKind::Real => {
                        Box::new(move |c| Some(c + hz).filter(|v| *v > 0.0 && *v < sr / 2.0))
                    }
                    // Complex: the shift wraps around the frequency circle.
                    SignalKind::Complex => {
                        Box::new(move |c| Some((c + hz + sr / 2.0).rem_euclid(sr) - sr / 2.0))
                    }
                };
                (
                    y,
                    format!(
                        "Shift {}{} Hz",
                        if hz >= 0.0 { "+" } else { "" },
                        num(hz, 6)
                    ),
                )
            }
            OpKind::ShiftResampleBand => {
                let (f1, f2) = self.band(sig, sel).map_err(OpError::Invalid)?;
                let (y, sr2) =
                    resample::band_to_full(x, sr, (f1, f2), progress).map_err(|e| match e {
                        resample::ResampleError::Cancelled => OpError::Cancelled,
                        e => OpError::Invalid(e.to_string()),
                    })?;
                out_sr = sr2;
                rec.insert("band".into(), json!([f1, f2]));
                rec.insert("iq".into(), json!(sig.info.kind == SignalKind::Complex));
                rec.insert("sr_in".into(), json!(sr));
                rec.insert("sr_out".into(), json!(sr2));
                // f → f − f1 (real) or f − f1 − sr2/2 (complex) inside the band.
                let off = match sig.info.kind {
                    SignalKind::Real => f1,
                    SignalKind::Complex => f1 + sr2 / 2.0,
                };
                freq_move = -off;
                carrier = Box::new(move |c| (c >= f1 && c <= f2).then_some(c - off));
                (
                    y,
                    format!(
                        "Shift & resample {} → SR {}",
                        band_text(f1, f2),
                        num(sr2, 6)
                    ),
                )
            }
            OpKind::Envelope | OpKind::MfskClock | OpKind::DoubleHalfWave => {
                let band = self.opt_band(sig, sel).map_err(OpError::Invalid)?;
                let (a, b) = self.range_or_all(sig, sel);
                rec.insert("time".into(), json!([a, b]));
                rec.insert("band".into(), json!(band.map(|(lo, hi)| [lo, hi])));
                let frag = if (a, b) == (0, x.len()) {
                    x.clone()
                } else {
                    pointwise::copy_range(x, (a, b))
                };
                let y = if self.kind == OpKind::Envelope {
                    let dc = p.remove_dc.unwrap_or(true);
                    rec.insert("remove_dc".into(), json!(dc));
                    detect::envelope(&frag, sr, band, dc, p.transition_hz, progress)?
                } else if self.kind == OpKind::DoubleHalfWave {
                    let sa_core::Samples::Real(v) = &frag else {
                        return Err(OpError::Invalid(
                            "the double half-wave detector needs a real signal".into(),
                        ));
                    };
                    let dc = p.remove_dc.unwrap_or(true);
                    rec.insert("remove_dc".into(), json!(dc));
                    detect::double_half_wave(v, sr, band, dc, p.transition_hz, progress)?
                } else {
                    let smooth = p
                        .smooth_hz
                        .unwrap_or_else(|| detect::default_smooth_hz(sr, band));
                    rec.insert("smooth_hz".into(), json!(smooth));
                    detect::mfsk_clock(&frag, sr, band, Some(smooth), p.transition_hz, progress)?
                };
                carrier = Box::new(|_| None);
                let mut label = self.kind.label().to_string();
                if let Some((lo, hi)) = band {
                    label.push(' ');
                    label.push_str(&band_text(lo, hi));
                }
                if (a, b) != (0, x.len()) {
                    label.push_str(&format!(
                        ", {}–{} s",
                        num(a as f64 / sr, 3),
                        num(b as f64 / sr, 3)
                    ));
                }
                (y.into(), label)
            }
            OpKind::Acf => {
                let (a, b) = self.range_or_all(sig, sel);
                let l = self.max_lag(b - a, sr);
                rec.insert("time".into(), json!([a, b]));
                rec.insert("max_lag".into(), json!(l));
                let frag = pointwise::copy_range(x, (a, b));
                let y = correlate::acf(&frag, l, true, progress)?;
                carrier = Box::new(|_| None);
                let label = if (a, b) == (0, x.len()) {
                    "ACF".to_string()
                } else {
                    format!("ACF {}–{} s", num(a as f64 / sr, 3), num(b as f64 / sr, 3))
                };
                (y.into(), label)
            }
            OpKind::Ccf => {
                let t = self.time(sig, sel).map_err(OpError::Invalid)?;
                rec.insert("time".into(), json!([t.0, t.1]));
                let y = correlate::ccf(x, t, progress)?;
                carrier = Box::new(|_| None);
                (
                    y.into(),
                    format!(
                        "CCF of {}–{} s",
                        num(t.0 as f64 / sr, 3),
                        num(t.1 as f64 / sr, 3)
                    ),
                )
            }
            OpKind::CorrectBr => {
                let (m, nom) = self.br_pair().map_err(OpError::Invalid)?;
                let ratio = nom / m;
                // The samples are re-read as if taken at sr·nominal/measured and resampled
                // back to sr: the sample rate is unchanged, every frequency (clock, carrier)
                // is multiplied by `ratio`, and the duration by 1/ratio.
                let assumed = sr * ratio;
                let rp = ResampleParams {
                    cutoff: p.cutoff.unwrap_or(ResampleParams::default().cutoff),
                    atten_db: p.atten_db.unwrap_or(ResampleParams::default().atten_db),
                };
                let y =
                    resample::try_resample(x, assumed, sr, &rp, progress).map_err(|e| match e {
                        resample::ResampleError::Cancelled => OpError::Cancelled,
                        e => OpError::Invalid(e.to_string()),
                    })?;
                rec.insert("ratio".into(), json!(ratio));
                rec.insert("sr_assumed".into(), json!(assumed));
                rec.insert("sr_out".into(), json!(sr));
                let nyq = sr.min(assumed) / 2.0;
                carrier = Box::new(move |c| Some(c * ratio).filter(|v| v.abs() < nyq));
                // A Br equal to the measured one becomes exactly the nominal one.
                br_map = Box::new(move |b| {
                    Some(if (b - m).abs() <= 1e-9 * m {
                        nom
                    } else {
                        b * ratio
                    })
                });
                (y, format!("Correct Br {} → {} Bd", num(m, 6), num(nom, 6)))
            }
            OpKind::Lowpass => {
                let fc = p.cutoff_hz.unwrap_or(sr / 4.0);
                let passes = p.passes.unwrap_or(1).clamp(1, iir::MAX_CYCLES);
                rec.insert("passes".into(), json!(passes));
                let y = iir::lowpass_cycles_with(x, sr, fc, passes, progress)?;
                carrier = Box::new(move |c| (c.abs() < fc).then_some(c));
                let label = if passes > 1 {
                    format!("LPF {} Hz ×{passes}", num(fc, 3))
                } else {
                    format!("LPF {} Hz", num(fc, 3))
                };
                (y, label)
            }
            OpKind::Rrc => {
                let br =
                    p.br.or(parent.baud_rate.map(|b| b.value))
                        .filter(|b| {
                            b.is_finite()
                                && *b > 0.0
                                && *b <= rrc_max_br(sr, matches!(x, sa_core::Samples::Complex(_)))
                        })
                        .ok_or_else(|| OpError::Invalid("set Br first (br=…)".into()))?;
                rrc_rate_ok(sr, br).map_err(OpError::Invalid)?;
                let alpha = p.rrc.unwrap_or(0.5).clamp(0.05, 1.0);
                rec.insert("br".into(), json!(br));
                rec.insert("rrc".into(), json!(alpha));
                let y = sa_dsp::fir::rrc_filter(x, sr, br, alpha, progress)?;
                let edge = (1.0 + alpha) * br / 2.0;
                carrier = Box::new(move |c| (c.abs() < edge).then_some(c));
                (y, format!("RRC {} Bd α {}", num(br, 3), num(alpha, 2)))
            }
            OpKind::IsdCorrect => {
                let br =
                    p.br.or(parent.baud_rate.map(|b| b.value))
                        .ok_or_else(|| OpError::Invalid("set Br first (br=…)".into()))?;
                let fc = p
                    .carrier
                    .or(parent.carrier.map(|c| c.value))
                    .ok_or_else(|| OpError::Invalid("set the carrier first (carrier=…)".into()))?;
                let d = crate::isd::IsdParams::default();
                let xn = p.xn.unwrap_or(false);
                let ip = crate::isd::IsdParams {
                    carrier: fc,
                    br,
                    am: p.am.unwrap_or(!xn),
                    xn,
                    degree: p.degree.unwrap_or(d.degree),
                    taps: p.taps.map_or(d.taps, |t| t as usize),
                    blocks: p.blocks.map_or(d.blocks, |t| t as usize),
                    improved: p.improved.unwrap_or(d.improved),
                    // Absent (operations stored before the tracking): none, as they were made.
                    track: p.track.unwrap_or(0.0),
                    start: p.isd_start.map(|s| match s {
                        IsdStart::Seconds(t) => (t * sig.info.sample_rate).round() as usize,
                        IsdStart::Sample(n) => n as usize,
                    }),
                    training: p.training.map_or(d.training, |t| t as usize),
                    kind: p.constellation.unwrap_or_default(),
                    n_ary: p.n_ary.or(parent.n_ary).unwrap_or(d.n_ary),
                    rrc: match p.rrc {
                        Some(a) if a > 0.0 => Some(a.min(1.0)),
                        Some(_) => None,
                        None => d.rrc,
                    },
                    ..d
                };
                let steps = p.steps.unwrap_or(40) as usize;
                let mut ses = crate::isd::IsdSession::new(
                    sig,
                    sel,
                    &ip,
                    &sa_dsp::progress::stage(progress, 0.0, 0.4),
                )?;
                ses.auto(steps, &sa_dsp::progress::stage(progress, 0.4, 0.8))?;
                let (y, sr2, df) = ses.output(&sa_dsp::progress::stage(progress, 0.8, 1.0))?;
                out_sr = sr2;
                let last = ses.history().last().copied();
                rec.insert("time".into(), json!([ses.range().0, ses.range().1]));
                // The kind of the corrector's input: the carrier is a real-signal carrier
                // only for a real input (E-6 "Save as real" uses it as the default shift).
                rec.insert(
                    crate::real_save::ISD_INPUT_KEY.into(),
                    json!(crate::real_save::isd_input_name(
                        sig.info.kind == SignalKind::Complex
                    )),
                );
                rec.insert(
                    "isd".into(),
                    serde_json::to_value(ses.params()).unwrap_or(Value::Null),
                );
                rec.insert("mer_before_db".into(), json!(ses.mer_before()));
                rec.insert(
                    "mer_after_db".into(),
                    json!(
                        ses.best_mer()
                            .max(last.map_or(f64::NEG_INFINITY, |l| l.mer_db))
                    ),
                );
                rec.insert("steps_run".into(), json!(ses.history().len()));
                rec.insert(
                    "taps_out".into(),
                    json!(ses.taps().iter().map(|t| [t.re, t.im]).collect::<Vec<_>>()),
                );
                rec.insert("residual_carrier_hz".into(), json!(df));
                // The output is at baseband: the carrier becomes the residual offset.
                carrier = Box::new(|_| None);
                isd_carrier = Some(df);
                // The n-Ary the corrector worked with (PSK / π/4-DQPSK; QAM keeps the
                // parent's).
                isd_n_ary = ses.params().output_n_ary();
                // Br (the re-timing clock) and the residual carrier are intrinsic to the
                // output: the session's Br / Sc never replace them.
                isd_br = Some(Param::new(
                    sr2 / crate::isd::OUTPUT_SPS,
                    sa_core::ParamSource::Derived,
                ));
                (y, ses.output_label(ip.taps | 1))
            }
            OpKind::PhaseDetector => {
                let band = self.band(sig, sel).map_err(OpError::Invalid)?;
                let (a, b) = self.range_or_all(sig, sel);
                rec.insert("time".into(), json!([a, b]));
                rec.insert("band".into(), json!([band.0, band.1]));
                let declick = p.declick.unwrap_or(true);
                let br = p.br.or(parent.baud_rate.map(|b| b.value));
                // A Br given to the detector becomes the document's (manual) Br.
                if let Some(b) = p.br.filter(|b| b.is_finite() && *b > 0.0) {
                    isd_br = Some(Param::new(b, sa_core::ParamSource::Manual));
                }
                let lpf_hz = match (p.lpf, p.cutoff_hz, br) {
                    (Some(false), ..) => None,
                    (_, Some(fc), _) => Some(fc),
                    (_, None, Some(br)) => {
                        Some(crate::fsk::auto_lpf_factor(p.n_ary.or(parent.n_ary)) * br)
                    }
                    (Some(true), None, None) => {
                        return Err(OpError::Invalid(
                            "the LPF needs Br or a cut-off (fc=…)".into(),
                        ));
                    }
                    _ => None,
                }
                .map(|f| f.min(0.49 * sr));
                // A V fragment is processed with margins of the filters' reach (band filter
                // and LPF) taken from the record and trimmed afterwards: no edge transients.
                let tw = p
                    .transition_hz
                    .filter(|t| t.is_finite() && *t > 0.0)
                    .unwrap_or_else(|| sa_dsp::discriminator::default_transition(sr, Some(band)));
                let reach_band =
                    sa_dsp::fir::kaiser_len(sa_dsp::detect::DETECTOR_ATTEN_DB, tw / sr) / 2;
                let reach_lpf = lpf_hz.map_or(0, |fc| {
                    (4.0 * (2.0 * 2f64.ln()).sqrt() / (std::f64::consts::TAU * fc) * sr).ceil()
                        as usize
                });
                let pad = reach_band + reach_lpf + 8;
                let (pa, pb) = (a.saturating_sub(pad), (b + pad).min(x.len()));
                let frag = if (pa, pb) == (0, x.len()) {
                    x.clone()
                } else {
                    pointwise::copy_range(x, (pa, pb))
                };
                let f = sa_dsp::discriminator::phase_detector(
                    &frag,
                    sr,
                    Some(band),
                    p.transition_hz,
                    declick,
                    &sa_dsp::progress::stage(progress, 0.0, 0.8),
                )?;
                let passes = p.passes.unwrap_or(1).clamp(1, iir::MAX_CYCLES);
                let y: sa_core::Samples = match lpf_hz {
                    Some(fc) => {
                        rec.insert("lpf_hz".into(), json!(fc));
                        rec.insert("passes".into(), json!(passes));
                        rec.insert("lpf_kind".into(), json!("gauss"));
                        sa_dsp::discriminator::gaussian_lowpass(
                            &f,
                            sr,
                            fc,
                            passes,
                            &sa_dsp::progress::stage(progress, 0.8, 1.0),
                        )?[a - pa..b - pa]
                            .to_vec()
                            .into()
                    }
                    None => f[a - pa..b - pa].to_vec().into(),
                };
                rec.insert("declick".into(), json!(declick));
                carrier = Box::new(|_| None);
                let mut label = format!("Phase detector {}", band_text(band.0, band.1));
                if let Some(fc) = lpf_hz {
                    label.push_str(&format!(", LPF {} Hz", num(fc, 2)));
                }
                if (a, b) != (0, x.len()) {
                    label.push_str(&format!(
                        ", {}–{} s",
                        num(a as f64 / sr, 3),
                        num(b as f64 / sr, 3)
                    ));
                }
                (y, label)
            }
            OpKind::Highpass => {
                let fc = p.cutoff_hz.unwrap_or(1.0);
                let y = iir::highpass_with(x, sr, fc, progress)?;
                carrier = Box::new(move |c| (c.abs() > fc).then_some(c));
                (y, format!("HPF {} Hz", num(fc, 3)))
            }
            OpKind::RemoveDc => {
                let (y, dc) = sa_dsp::dc::remove_dc(x, progress)?;
                rec.insert(DC_KEY.into(), json!(dc.to_vec()));
                (y, self.kind.label().to_string())
            }
        };
        let mut signal = Signal::new(samples, out_sr, label.clone());
        signal.info.source_path = sig.info.source_path.clone();
        let params = SignalParams {
            baud_rate: isd_br.or_else(|| {
                parent
                    .baud_rate
                    .and_then(|b| br_map(b.value).map(|v| Param::new(v, b.source)))
            }),
            carrier: match isd_carrier {
                Some(df) => Some(Param::new(df, sa_core::ParamSource::Derived)),
                None => parent
                    .carrier
                    .and_then(|c| carrier(c.value).map(|v| Param::new(v, c.source))),
            },
            n_ary: isd_n_ary.or(parent.n_ary),
            rf_centre: parent.rf_centre.and_then(|c| match self.kind {
                // The frequency axis is kept…
                OpKind::Filter
                | OpKind::RemoveBand
                | OpKind::RemoveRect
                | OpKind::Copy
                | OpKind::Limiter
                | OpKind::Derivative
                | OpKind::Resample
                | OpKind::Lowpass
                | OpKind::Highpass
                | OpKind::Rrc
                | OpKind::RemoveDc
                // … or moved by `freq_move`.
                | OpKind::Shift
                | OpKind::ShiftDown
                | OpKind::ShiftResampleBand
                | OpKind::IqToReal => Some(c - freq_move),
                // Mirrored, scaled, or not a spectrum any more.
                _ => None,
            }),
            // The tone spacing follows frequency-scaling operations and is meaningless for the
            // lag / detector outputs.
            shift: match self.kind {
                OpKind::Acf
                | OpKind::Ccf
                | OpKind::Envelope
                | OpKind::MfskClock
                | OpKind::DoubleHalfWave => None,
                OpKind::CorrectBr => parent.shift.and_then(|s| {
                    self.br_pair()
                        .ok()
                        .map(|(m, n)| Param::new(s.value * n / m, s.source))
                }),
                _ => parent.shift,
            },
            // Values in Hz (absolute): the phase detector, and value-preserving operations of
            // its output — Copy, LPF, RRC, Resample, and real Filter / Remove band that keep 0 Hz
            // (the trace's DC is the absolute frequency). Not HPF / DC-block (removes the
            // absolute level) nor Correction of BR (scales every frequency), nor the detectors.
            hz_scale: self.kind == OpKind::PhaseDetector
                || (parent.hz_scale
                    && (matches!(
                        self.kind,
                        OpKind::Copy | OpKind::Lowpass | OpKind::Rrc | OpKind::Resample
                    ) || (sig.info.kind == SignalKind::Real
                        && matches!(self.kind, OpKind::Filter | OpKind::RemoveBand)
                        && sel.freq.is_some_and(|band| {
                            // 0 Hz kept: the filter's DC gain is 1 (a band starting at 0
                            // or within a fraction of the transition width of it).
                            let g = spectral::real_dc_gain(
                                sig.info.sample_rate,
                                band,
                                self.kind == OpKind::Filter,
                                &p.band_spec(),
                            );
                            (g - 1.0).abs() < DC_KEPT_TOL
                        })))),
            // A lag axis (U-30): the ACF's output, kept by every operation of it (they keep
            // the time axis, which is the lag).
            lag: self.kind == OpKind::Acf || parent.lag,
            // OFDM structure (M6): kept where the signal is still the same OFDM signal; LU / LG
            // are tagged with their sample rate, so after Resample they are not used as they
            // are. The frequency offset changes with frequency-moving operations.
            ofdm: match self.kind {
                OpKind::Copy
                | OpKind::Filter
                | OpKind::RemoveBand
                | OpKind::RemoveRect
                | OpKind::Limiter
                | OpKind::Derivative
                | OpKind::Lowpass
                | OpKind::Highpass
                | OpKind::Rrc
                | OpKind::RemoveDc
                | OpKind::Resample => parent.ofdm,
                OpKind::Shift
                | OpKind::ShiftDown
                | OpKind::ShiftDownInverted
                | OpKind::Invert
                | OpKind::IqToReal => parent.ofdm.map(|o| sa_core::OfdmInfo {
                    offset_hz: None,
                    ..o
                }),
                _ => None,
            },
        };
        Ok(Derived {
            signal,
            record: OpRecord::new(self.kind.name(), Value::Object(rec.into_iter().collect())),
            label,
            params,
        })
    }
}

/// Highest Br of the RRC filter op (P-14): Fd/2 on a real record (at least 2 samples per
/// symbol), [`crate::phaseplane::MAX_BR_IQ`]·Fd on an I/Q record (its band −Fd/2…Fd/2 holds
/// the filter's pass band ±(1 + α)·Br/2 up to Br = Fd/(1 + α); the taps are the RRC sampled
/// at the record's rate, exact while that band fits).
pub(crate) fn rrc_max_br(sr: f64, complex: bool) -> f64 {
    if complex {
        crate::phaseplane::MAX_BR_IQ * sr
    } else {
        sr / 2.0
    }
}

/// Warning for the RRC filter (op and WF row, P-14) when its pass band ±(1 + α)·Br/2 is
/// wider than the record's band (only possible on I/Q, Br above Fd/(1 + α)): the taps
/// sampled at the record's rate fold, so the filter is no longer the RRC. `None` when it fits.
pub fn rrc_fold_warning(sr: f64, br: f64, alpha: f64) -> Option<String> {
    let band = (1.0 + alpha) * br;
    (sr.is_finite() && sr > 0.0 && band.is_finite() && band > sr * (1.0 + 1e-9)).then(|| {
        format!(
            "the RRC band (1+α)·Br = {} Hz is wider than the sample rate ({} Hz): the filter \
             folds (lower α to at most {} or Br to at most {} Bd)",
            num(band, 1),
            num(sr, 3),
            num((sr / br - 1.0).max(0.0), 3),
            num(sr / (1.0 + alpha), 1)
        )
    })
}

/// The WF RRC filter needs at least 16 symbols within its longest length
/// ([`sa_dsp::fir::rrc_fits`]): a Br too low for the sample rate is refused.
pub(crate) fn rrc_rate_ok(sr: f64, br: f64) -> Result<(), String> {
    if sa_dsp::fir::rrc_fits(sr / br) {
        Ok(())
    } else {
        Err(format!(
            "Br too low for this sample rate: resample (decimate) first (at least {} Bd at \
             {} Hz)",
            num(
                sr * sa_dsp::fir::RRC_SPAN as f64 / (sa_dsp::fir::MAX_TAPS - 1) as f64,
                3
            ),
            num(sr, 3)
        ))
    }
}

/// Demodulation hints of a document (G-5, E-1): ISD corrector output is re-timed and
/// matched-filtered (clock recovery and RRC off) with a known constellation; a file reopened
/// with Signals Analyzer metadata carries the hints of the document it was saved from.
pub fn demod_hints(op: &OpRecord) -> sa_core::DemodHints {
    if op.name == OpKind::IsdCorrect.name() {
        return sa_core::DemodHints {
            clock_off: true,
            rrc_off: true,
            constellation: op.params["isd"]["kind"].as_str().map(str::to_string),
        };
    }
    op.params
        .get("meta")
        .and_then(|m| serde_json::from_value::<sa_core::DocMeta>(m.clone()).ok())
        .map(|m| m.hints)
        .unwrap_or_default()
}

/// Mark the Br and carrier of a document made by `op_name` as intrinsic
/// ([`sa_core::ParamSource::Derived`]) when the operation fixes them by construction. Only the
/// ISD corrector does: its output is complex at baseband (carrier = the residual offset) and
/// re-timed at Br. Used when such a document is reopened from its Signals Analyzer metadata
/// (also files saved before the `Derived` source existed). Returns `true` if `op_name` is one.
pub fn mark_intrinsic(op_name: &str, params: &mut SignalParams) -> bool {
    if op_name != OpKind::IsdCorrect.name() {
        return false;
    }
    for p in [&mut params.baud_rate, &mut params.carrier]
        .into_iter()
        .flatten()
    {
        p.source = sa_core::ParamSource::Derived;
    }
    true
}

/// Metadata to persist with a saved document ([`sa_core::DocMeta`]).
///
/// A document reopened from such a file has its metadata under `op.params["meta"]`: the
/// operation recorded is then the original one (never the nested metadata), so repeated
/// Save As / open cycles do not grow the record. The level band is the one saved with the
/// original, else the operation's own ([`crate::levels::level_band`]); a caller that knows
/// the chain of operations (an inherited band) sets [`sa_core::DocMeta::level_band`] itself.
pub fn doc_meta(op: &OpRecord, params: &SignalParams) -> sa_core::DocMeta {
    let hints = demod_hints(op);
    let original = op
        .params
        .get("meta")
        .and_then(|m| serde_json::from_value::<sa_core::DocMeta>(m.clone()).ok());
    let level_band = match &original {
        Some(m) => crate::levels::level_band_of_meta(m),
        None => crate::levels::level_band(op),
    };
    let op = original.map(|m| m.op).unwrap_or_else(|| {
        let mut o = op.clone();
        if let Some(obj) = o.params.as_object_mut() {
            obj.remove("meta");
        }
        o
    });
    sa_core::DocMeta {
        writer: format!("Signals Analyzer {}", env!("CARGO_PKG_VERSION")),
        op,
        params: *params,
        hints,
        iq: false,
        level_band,
    }
}

/// Apply `op` to the node `parent` of `graph` (with its selection and parameters) and insert
/// the result as a new child node titled `"<parent title> ▸ <label>"`. The parent node is not
/// modified.
pub fn derive(
    graph: &mut DocGraph,
    parent: DocId,
    op: &Operation,
    progress: Progress<'_>,
) -> Result<DocId, OpError> {
    let node = graph
        .get(parent)
        .ok_or_else(|| OpError::Invalid(format!("no document {parent}")))?;
    let d = op.apply(&node.signal, &node.selection, &node.params, progress)?;
    let title = format!("{}{TITLE_SEP}{}", node.title, d.label);
    Ok(graph.insert(Some(parent), d.record, d.signal, d.params, title))
}

#[cfg(test)]
mod tests {
    use super::*;
    use sa_core::ParamSource;
    use sa_dsp::no_progress;

    fn sig() -> Signal {
        Signal::new(
            sa_gen::multitone(8000.0, 16_000, &[(1800.0, 0.3, 0.0), (3000.0, 0.2, 0.0)]),
            8000.0,
            "q.wav",
        )
    }

    /// `uses_time`: the operations that do not read the V markers produce the same result
    /// with and without them (the CLI cuts the fragment first for those); the ones that do
    /// give the fragment.
    #[test]
    fn uses_time_matches_apply() {
        let s = sig();
        let band = Selection::default().with_freq(1500.0, 2100.0);
        let timed = band.with_time(4000, 8000);
        let len = |k: OpKind, sel: &Selection| {
            let mut op = Operation::new(k);
            op.params.hz = Some(100.0);
            op.params.sr = Some(4000.0);
            op.apply(&s, sel, &SignalParams::default(), &no_progress)
                .unwrap()
                .signal
                .info
                .len
        };
        for k in [
            OpKind::Filter,
            OpKind::RemoveBand,
            OpKind::ShiftDown,
            OpKind::Invert,
            OpKind::Limiter,
            OpKind::Shift,
            OpKind::Resample,
            OpKind::RemoveDc,
        ] {
            assert!(!k.uses_time(), "{k:?}");
            assert_eq!(len(k, &band), len(k, &timed), "{k:?}");
        }
        for k in [OpKind::Copy, OpKind::Envelope, OpKind::PhaseDetector] {
            assert!(k.uses_time(), "{k:?}");
            assert_eq!(len(k, &timed), 4000, "{k:?}");
        }
    }

    #[test]
    fn names_round_trip() {
        for k in OpKind::every() {
            assert_eq!(OpKind::parse(k.name()), Some(k));
            assert!(!k.label().is_empty() && !k.tooltip().is_empty());
        }
        assert_eq!(
            OpKind::parse("Shift-Down-Inv"),
            Some(OpKind::ShiftDownInverted)
        );
        assert_eq!(OpKind::parse("nope"), None);
        let op = Operation::parse("resample", &[("sr".into(), "8061.58".into())]).unwrap();
        assert_eq!(op.params.sr, Some(8061.58));
        assert!(Operation::parse("resample", &[("bogus".into(), "1".into())]).is_err());
        assert!(Operation::parse("shift", &[("hz".into(), "abc".into())]).is_err());
        let json = serde_json::to_string(&op).unwrap();
        assert_eq!(json, r#"{"kind":"resample","params":{"sr":8061.58}}"#);
        let back: Operation = serde_json::from_str(&json).unwrap();
        assert_eq!(back, op);
    }

    #[test]
    fn requirements_are_checked() {
        let s = sig();
        let none = Selection::default();
        let msg = Operation::new(OpKind::Filter).check(&s, &none).unwrap_err();
        assert!(msg.contains("H markers"), "{msg}");
        let msg = Operation::new(OpKind::Copy).check(&s, &none).unwrap_err();
        assert!(msg.contains("V markers"), "{msg}");
        let msg = Operation::new(OpKind::IqToReal)
            .check(&s, &none)
            .unwrap_err();
        assert!(msg.contains("I/Q"), "{msg}");
        assert!(Operation::new(OpKind::Resample).check(&s, &none).is_err());
        assert!(Operation::new(OpKind::Shift).check(&s, &none).is_err());
        assert!(Operation::new(OpKind::Invert).check(&s, &none).is_ok());
        let sel = none.with_time(100, 200).with_freq(1500.0, 2100.0);
        for k in OpKind::ALL {
            let mut op = Operation::new(k);
            op.params.sr = Some(4000.0);
            op.params.hz = Some(10.0);
            assert_eq!(op.check(&s, &sel).is_ok(), k != OpKind::IqToReal, "{k:?}");
        }
        // Empty band after clamping to [0, sr/2].
        let sel = none.with_freq(5000.0, 6000.0);
        assert!(Operation::new(OpKind::Filter).check(&s, &sel).is_err());
    }

    #[test]
    fn derive_creates_child_and_keeps_source() {
        let mut g = DocGraph::new();
        let s = sig();
        let root = g.insert(
            None,
            OpRecord::new("open_wav", json!({})),
            s.clone(),
            SignalParams {
                baud_rate: Some(Param::new(600.0, ParamSource::Measured)),
                carrier: Some(Param::new(1800.0, ParamSource::Measured)),
                n_ary: Some(4),
                ..Default::default()
            },
            "q.wav",
        );
        g.get_mut(root).unwrap().selection = Selection::default().with_freq(1500.0, 2100.0);
        let mut ops = vec![
            Operation::new(OpKind::Filter),
            Operation::new(OpKind::ShiftDown),
            Operation::new(OpKind::Invert),
        ];
        let mut sh = Operation::new(OpKind::Shift);
        sh.params.hz = Some(-100.5);
        ops.push(sh);
        let mut rs = Operation::new(OpKind::Resample);
        rs.params.sr = Some(8061.58);
        ops.push(rs);
        let mut ids = Vec::new();
        for op in &ops {
            ids.push(derive(&mut g, root, op, &no_progress).unwrap());
            assert_eq!(
                g.get(root).unwrap().signal,
                s,
                "source changed by {:?}",
                op.kind
            );
        }
        let f = g.get(ids[0]).unwrap();
        assert_eq!(f.title, "q.wav ▸ Filter 1500–2100 Hz");
        assert_eq!(f.parent, Some(root));
        assert_eq!(f.op.name, "filter");
        assert_eq!(f.op.params["band"], json!([1500.0, 2100.0]));
        assert_eq!(f.params.carrier.unwrap().value, 1800.0);
        assert_eq!(f.params.baud_rate.unwrap().value, 600.0);
        // Shift down: guard 5 % of 600 Hz = 30 Hz → 1800 − 1500 + 30.
        let d = g.get(ids[1]).unwrap();
        assert_eq!(d.op.params["guard_hz"], json!(30.0));
        assert_eq!(d.params.carrier.unwrap().value, 330.0);
        assert_eq!(d.params.carrier.unwrap().source, ParamSource::Measured);
        // Invert in band: 1500 + 2100 − 1800.
        assert_eq!(g.get(ids[2]).unwrap().params.carrier.unwrap().value, 1800.0);
        let s3 = g.get(ids[3]).unwrap();
        assert_eq!(s3.title, "q.wav ▸ Shift -100.5 Hz");
        assert_eq!(s3.params.carrier.unwrap().value, 1699.5);
        let r = g.get(ids[4]).unwrap();
        assert_eq!(r.signal.info.sample_rate, 8061.58);
        assert_eq!(r.op.params["sr_out"], json!(8061.58));
        assert_eq!(r.title, "q.wav ▸ Resample 8061.58 Hz");
        assert_eq!(g.children(root), ids);
    }

    /// U-30: the ACF's output has a lag axis, kept by the operations of it.
    #[test]
    fn acf_output_and_its_derivatives_have_a_lag_axis() {
        let s = sig();
        let sel = Selection::default().with_time(0, 4000);
        let acf = Operation::new(OpKind::Acf)
            .apply(&s, &sel, &SignalParams::default(), &no_progress)
            .unwrap();
        assert!(acf.params.lag);
        let mut lp = Operation::new(OpKind::Lowpass);
        lp.params.cutoff_hz = Some(500.0);
        for op in [Operation::new(OpKind::Copy), lp] {
            let d = op
                .apply(
                    &acf.signal,
                    &Selection::default().with_time(0, 1000),
                    &acf.params,
                    &no_progress,
                )
                .unwrap();
            assert!(d.params.lag, "{:?}", op.kind);
        }
        let d = Operation::new(OpKind::Copy)
            .apply(&s, &sel, &SignalParams::default(), &no_progress)
            .unwrap();
        assert!(!d.params.lag);
    }

    #[test]
    fn carrier_outside_band_is_dropped_and_whole_inversion_maps_it() {
        let s = sig();
        let parent = SignalParams {
            carrier: Some(Param::new(3000.0, ParamSource::Manual)),
            ..Default::default()
        };
        let sel = Selection::default().with_freq(1500.0, 2100.0);
        let d = Operation::new(OpKind::Filter)
            .apply(&s, &sel, &parent, &no_progress)
            .unwrap();
        assert_eq!(d.params.carrier, None);
        let d = Operation::new(OpKind::Invert)
            .apply(&s, &Selection::default(), &parent, &no_progress)
            .unwrap();
        assert_eq!(d.params.carrier.unwrap().value, 1000.0);
        assert_eq!(d.label, "Invert spectrum");
    }

    #[test]
    fn copy_and_iq_to_real() {
        let s = sig();
        let sel = Selection::default().with_time(8000, 12000);
        let d = Operation::new(OpKind::Copy)
            .apply(&s, &sel, &SignalParams::default(), &no_progress)
            .unwrap();
        assert_eq!(
            d.signal.samples.as_real().unwrap(),
            &s.samples.as_real().unwrap()[8000..12000]
        );
        assert_eq!(d.label, "Copy 1–1.5 s");
        let c = Signal::new(sa_gen::complex_tone(1000.0, 500, 100.0, 0.5), 1000.0, "iq");
        let parent = SignalParams {
            carrier: Some(Param::new(100.0, ParamSource::Manual)),
            ..Default::default()
        };
        let d = Operation::new(OpKind::IqToReal)
            .apply(&c, &Selection::default(), &parent, &no_progress)
            .unwrap();
        assert_eq!(d.signal.info.sample_rate, 2000.0);
        assert_eq!(d.signal.info.len, 1000);
        assert_eq!(d.signal.info.kind, SignalKind::Real);
        assert_eq!(d.params.carrier.unwrap().value, 600.0);
    }

    #[test]
    fn huge_results_are_rejected() {
        let s = sig();
        let mut op = Operation::new(OpKind::Resample);
        op.params.sr = Some(8000.0 * 1e6);
        let msg = op.check(&s, &Selection::default()).unwrap_err();
        assert!(msg.contains("the limit is"), "{msg}");
        op.params.sr = Some(1e300);
        assert!(op.check(&s, &Selection::default()).is_err());
        let r = op.apply(
            &s,
            &Selection::default(),
            &SignalParams::default(),
            &no_progress,
        );
        assert!(matches!(r, Err(OpError::Invalid(_))));
        op.params.sr = Some(16_000.0);
        assert_eq!(
            op.output_size(&s, &Selection::default()),
            Some((32_000, 128_000))
        );
        assert!(physical_memory().is_none_or(|m| m > 1 << 28));
        assert!(memory_budget() > 0);
    }

    #[test]
    fn narrow_inversion_band_is_rejected() {
        let s = sig();
        let op = Operation::new(OpKind::Invert);
        let msg = op
            .check(&s, &Selection::default().with_freq(1000.0, 1004.0))
            .unwrap_err();
        assert!(msg.contains("too narrow"), "{msg}");
        assert!(
            op.check(&s, &Selection::default().with_freq(1000.0, 1040.0))
                .is_ok()
        );
    }

    /// F-11: the RF centre is kept by axis-preserving operations, moved against the shift
    /// (an RF component stays at the same RF), dropped by inversions and Correction of BR.
    #[test]
    fn rf_centre_follows_the_frequency_axis() {
        let parent = SignalParams {
            rf_centre: Some(8428.19e6),
            ..Default::default()
        };
        let c = Signal::new(sa_gen::complex_tone(8000.0, 4000, 100.0, 0.5), 8000.0, "iq");
        let run = |op: &Operation, sel: &Selection| {
            op.apply(&c, sel, &parent, &no_progress)
                .unwrap()
                .params
                .rf_centre
        };
        let all = Selection::default();
        for k in [OpKind::Copy, OpKind::Filter, OpKind::Resample] {
            let sel = Selection::default()
                .with_time(0, 2000)
                .with_freq(-1000.0, 1000.0);
            let mut op = Operation::new(k);
            op.params.sr = Some(6000.0);
            assert_eq!(run(&op, &sel), Some(8428.19e6), "{k:?}");
        }
        let mut shift = Operation::new(OpKind::Shift);
        shift.params.hz = Some(800.0);
        // The 100 Hz tone (RF centre + 100) is at 900 Hz after the shift: centre − 800.
        assert_eq!(run(&shift, &all), Some(8428.19e6 - 800.0));
        let band = Selection::default().with_freq(0.0, 1000.0);
        let sr = Operation::new(OpKind::ShiftResampleBand)
            .apply(&c, &band, &parent, &no_progress)
            .unwrap();
        // f → f − f1 − sr2/2: RF centre + (f1 + sr2/2).
        let sr2 = sr.signal.info.sample_rate;
        assert_eq!(sr.params.rf_centre, Some(8428.19e6 + sr2 / 2.0));
        assert_eq!(run(&Operation::new(OpKind::Invert), &all), None);
        assert_eq!(run(&Operation::new(OpKind::Envelope), &band), None);
    }

    #[test]
    fn shift_carrier_follows_kind() {
        let parent = SignalParams {
            carrier: Some(Param::new(3500.0, ParamSource::Manual)),
            ..Default::default()
        };
        let mut op = Operation::new(OpKind::Shift);
        op.params.hz = Some(800.0);
        let d = op
            .apply(&sig(), &Selection::default(), &parent, &no_progress)
            .unwrap();
        assert_eq!(
            d.params.carrier, None,
            "4300 Hz is above sr/2 of a real signal"
        );
        let c = Signal::new(sa_gen::complex_tone(8000.0, 4000, 100.0, 0.5), 8000.0, "iq");
        let d = op
            .apply(&c, &Selection::default(), &parent, &no_progress)
            .unwrap();
        assert_eq!(d.params.carrier.unwrap().value, -3700.0);
    }

    /// Shift & resample to H band: real → 0…Δ at 2Δ, complex → −Δ/2…Δ/2 at Δ; the carrier
    /// follows; the H markers are required.
    #[test]
    fn shift_resample_band() {
        let parent = SignalParams {
            carrier: Some(Param::new(1800.0, ParamSource::Manual)),
            ..Default::default()
        };
        let op = Operation::new(OpKind::ShiftResampleBand);
        let s = sig();
        assert!(op.check(&s, &Selection::default()).is_err());
        let sel = Selection::default().with_freq(1500.0, 2100.0);
        let d = op.apply(&s, &sel, &parent, &no_progress).unwrap();
        assert_eq!(d.signal.info.sample_rate, 1200.0);
        assert_eq!(d.signal.info.kind, SignalKind::Real);
        assert_eq!(d.params.carrier.unwrap().value, 300.0);
        assert_eq!(d.record.name, "shift_resample");
        assert_eq!(d.record.params["sr_out"], json!(1200.0));
        let (n, _) = op.output_size(&s, &sel).unwrap();
        assert_eq!(n, d.signal.info.len);
        let c = Signal::new(
            sa_gen::complex_tone(8000.0, 8000, 1800.0, 0.5),
            8000.0,
            "iq",
        );
        let d = op.apply(&c, &sel, &parent, &no_progress).unwrap();
        assert_eq!(d.signal.info.sample_rate, 600.0);
        assert_eq!(d.signal.info.kind, SignalKind::Complex);
        assert_eq!(d.params.carrier.unwrap().value, 0.0);
        assert_eq!(op.output_size(&c, &sel).unwrap().0, d.signal.info.len);
        // A carrier outside the band is dropped.
        let out = SignalParams {
            carrier: Some(Param::new(3000.0, ParamSource::Manual)),
            ..Default::default()
        };
        let d = op.apply(&s, &sel, &out, &no_progress).unwrap();
        assert_eq!(d.params.carrier, None);
        // Fractional Δ = 600.4: SR ⌈Δ⌉ = 601 (complex) / 1202 (real); carrier 1800 → 300 /
        // 1800 − 1500 − 300.5.
        let fsel = Selection::default().with_freq(1500.0, 2100.4);
        let d = op.apply(&s, &fsel, &parent, &no_progress).unwrap();
        assert_eq!(d.signal.info.sample_rate, 1202.0);
        assert_eq!(d.params.carrier.unwrap().value, 300.0);
        let d = op.apply(&c, &fsel, &parent, &no_progress).unwrap();
        assert_eq!(d.signal.info.sample_rate, 601.0);
        assert!((d.params.carrier.unwrap().value + 0.5).abs() < 1e-9);
        // A band too narrow for the record (2 s at 2 Hz) is refused.
        let msg = op
            .check(&s, &Selection::default().with_freq(1500.0, 1500.5))
            .unwrap_err();
        assert!(msg.contains("too narrow"), "{msg}");
    }

    #[test]
    fn cancellation_is_reported() {
        let s = sig();
        let sel = Selection::default().with_freq(1500.0, 2100.0);
        let stop = |_: f32| std::ops::ControlFlow::Break(());
        let r = Operation::new(OpKind::Filter).apply(&s, &sel, &SignalParams::default(), &stop);
        assert_eq!(r.unwrap_err(), OpError::Cancelled);
    }

    #[test]
    fn remove_dc_records_offset_and_keeps_params() {
        let sr = 8000.0;
        let tone = sa_gen::tone(sr, 16_000, 1000.0, 0.5, 0.0);
        let x: sa_core::Samples = tone
            .as_real()
            .unwrap()
            .iter()
            .map(|&v| v + 0.25)
            .collect::<Vec<f32>>()
            .into();
        let s = Signal::new(x, sr, "t");
        let parent = SignalParams {
            carrier: Some(Param::new(1000.0, ParamSource::Measured)),
            baud_rate: Some(Param::new(100.0, ParamSource::Manual)),
            rf_centre: Some(1e6),
            ..SignalParams::default()
        };
        let op = Operation::parse("dc", &[]).unwrap();
        assert_eq!(op.kind, OpKind::RemoveDc);
        let d = op
            .apply(&s, &Selection::default(), &parent, &no_progress)
            .unwrap();
        assert_eq!(d.record.name, "remove_dc");
        let dc = removed_dc(&d.record).unwrap();
        assert!((dc.i - 0.25).abs() < 1e-7 && dc.q.is_none(), "{dc:?}");
        assert_eq!(d.label, "Remove DC offset");
        assert_eq!(d.params.carrier, parent.carrier);
        assert_eq!(d.params.baud_rate, parent.baud_rate);
        assert_eq!(d.params.rf_centre, Some(1e6));
        assert_eq!(d.signal.info.sample_rate, sr);
        let y = d.signal.samples.as_real().unwrap();
        let t = tone.as_real().unwrap();
        assert!(y.iter().zip(t).all(|(a, b)| (a - b).abs() < 1e-6));
        // I/Q: [I, Q].
        let c = Signal::new(sa_gen::complex_tone(sr, 8000, 500.0, 0.5), sr, "c");
        let d = op
            .apply(&c, &Selection::default(), &parent, &no_progress)
            .unwrap();
        assert_eq!(d.record.params[DC_KEY].as_array().unwrap().len(), 2);
        assert!(removed_dc(&d.record).unwrap().q.is_some());
        assert_eq!(removed_dc(&OpRecord::new("copy", json!({}))), None);
        // Cancellable through the op's progress.
        let stop = |_: f32| std::ops::ControlFlow::Break(());
        assert_eq!(
            op.apply(&c, &Selection::default(), &parent, &stop)
                .unwrap_err(),
            OpError::Cancelled
        );
    }
}
