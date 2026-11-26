//! Signal-preparation operations of the sonogram's lower toolbar (M2: T-3..T-5, T-13..T-21),
//! as a registry shared by the app and `sa-cli`.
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
use sa_dsp::{Cancelled, pointwise, resample};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Default crossfade of Remove rectangle at the time edges, ms.
pub const DEFAULT_FADE_MS: f64 = 5.0;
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
    /// All operations in toolbar order.
    pub const ALL: [OpKind; 12] = [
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
    ];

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
        }
    }

    /// Parse a [`OpKind::name`] (also accepts `-` for `_`).
    pub fn parse(s: &str) -> Option<OpKind> {
        let s = s.trim().to_ascii_lowercase().replace('-', "_");
        OpKind::ALL.into_iter().find(|k| k.name() == s)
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
        }
    }

    /// Required selection / signal kind.
    pub fn needs(self) -> Needs {
        let (time, freq, complex) = match self {
            OpKind::Filter | OpKind::RemoveBand => (false, true, false),
            OpKind::RemoveRect => (true, true, false),
            OpKind::ShiftDown | OpKind::ShiftDownInverted => (false, true, false),
            OpKind::Copy => (true, false, false),
            OpKind::IqToReal => (false, false, true),
            _ => (false, false, false),
        };
        Needs {
            time,
            freq,
            complex,
        }
    }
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
        match key.trim().replace('-', "_").as_str() {
            "transition" | "transition_hz" => self.transition_hz = Some(num()?),
            "atten" | "atten_db" => self.atten_db = Some(num()?),
            "guard" | "guard_hz" => self.guard_hz = Some(num()?),
            "sr" => self.sr = Some(num()?),
            "hz" | "df" => self.hz = Some(num()?),
            "threshold" => self.threshold = Some(num()?),
            "cutoff" => self.cutoff = Some(num()?),
            "fade" | "fade_ms" => self.fade_ms = Some(num()?),
            "scale_by_sr" | "scale" => {
                self.scale_by_sr = Some(match value.trim() {
                    "1" | "true" | "yes" => true,
                    "0" | "false" | "no" => false,
                    _ => return Err(format!("bad value '{value}' for '{key}'")),
                })
            }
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
            let names: Vec<_> = OpKind::ALL.iter().map(|k| k.name()).collect();
            format!("unknown operation '{name}' (one of: {})", names.join(", "))
        })?;
        let mut op = Operation::new(kind);
        for (k, v) in args {
            op.params.set(k, v)?;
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
            // Complex ×2 interpolation, then the real result.
            OpKind::IqToReal => {
                let n = len.checked_mul(2)?;
                (n, (n as u64).checked_mul(8 + 4)?)
            }
            OpKind::Copy => {
                let n = sel.time_clamped(len).map_or(0, |(a, b)| b - a);
                (n, n as u64 * width)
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
        // Carrier mapping of the operation (None → the carrier is removed).
        let mut carrier: Box<dyn Fn(f64) -> Option<f64>> = Box::new(Some);
        let mut out_sr = sr;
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
        };
        let mut signal = Signal::new(samples, out_sr, label.clone());
        signal.info.source_path = sig.info.source_path.clone();
        let params = SignalParams {
            baud_rate: parent.baud_rate,
            carrier: parent
                .carrier
                .and_then(|c| carrier(c.value).map(|v| Param::new(v, c.source))),
            n_ary: parent.n_ary,
        };
        Ok(Derived {
            signal,
            record: OpRecord::new(self.kind.name(), Value::Object(rec.into_iter().collect())),
            label,
            params,
        })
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

    #[test]
    fn names_round_trip() {
        for k in OpKind::ALL {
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

    #[test]
    fn cancellation_is_reported() {
        let s = sig();
        let sel = Selection::default().with_freq(1500.0, 2100.0);
        let stop = |_: f32| std::ops::ControlFlow::Break(());
        let r = Operation::new(OpKind::Filter).apply(&s, &sel, &SignalParams::default(), &stop);
        assert_eq!(r.unwrap_err(), OpError::Cancelled);
    }
}
