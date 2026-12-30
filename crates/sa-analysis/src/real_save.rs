//! "Save as real" (E-6): write a complex (I/Q) document as a standard real signal for external
//! demodulators — `y[n] = Re(x̃[n]·e^{j2π·shift·n/Fs_out})`, `x̃` the I/Q resampled to the
//! output rate ([`sa_dsp::resample::iq_to_real_shifted`]), then scaled.
//!
//! Defaults ([`defaults`]): the shift is the carrier the signal had in its real source when
//! the document knows it (ISD corrector output: the carrier the corrector ran at; a Copy /
//! Filter / Resample… of such a document, or its file reopened, inherit it,
//! [`source_centre`]), else the one that puts the occupied band's centre at `Fs_out/4`
//! (rounded to 10 Hz); the output rate is the document's, raised to a common rate
//! ([`COMMON_RATES`]) when the shifted band does not fit below its Nyquist. [`warnings`] tells when the band would fold over 0 Hz
//! or `Fs_out/2`. The scale is a peak normalization (−1 dBFS by default) or the level kept;
//! for 16-bit output a kept level above full scale is lowered so that nothing clips.
//!
//! Shared by the app's Save As dialog and `sa op … --real`.

use serde::{Deserialize, Serialize};
use serde_json::json;

use sa_core::{Complex32, DocMeta, OpRecord, Samples, SignalParams};
use sa_dsp::Progress;
use sa_dsp::resample::{ResampleError, iq_to_real_shifted};
use sa_dsp::spectrum::{self, Averaging, WelchParams};
use sa_dsp::window::WindowKind;

use crate::OpError;

/// Name of the operation recorded in the metadata of a file saved as real.
pub const SAVE_REAL_OP: &str = "save_real";

/// Output rates offered by the dialog (Hz), besides the document's and a typed value.
pub const COMMON_RATES: [f64; 8] = [
    8000.0, 11025.0, 12000.0, 16000.0, 22050.0, 24000.0, 44100.0, 48000.0,
];

/// Default target of the peak normalization, dBFS.
pub const DEFAULT_PEAK_DBFS: f64 = -1.0;

/// Largest sample value written to 16-bit PCM without clipping (32767 / 32768).
pub const PCM16_FULL_SCALE: f64 = 32767.0 / 32768.0;

/// Samples analysed for the occupied band (the middle of a longer record).
const BAND_SAMPLES: usize = 1 << 18;

/// Level of the output.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum RealScale {
    /// Normalize the peak to this level, dBFS (≤ 0).
    Peak(f64),
    /// Keep the level (a 16-bit output is lowered to full scale if it would clip).
    Keep,
}

impl Default for RealScale {
    fn default() -> Self {
        RealScale::Peak(DEFAULT_PEAK_DBFS)
    }
}

/// Settings of a conversion.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RealSaveParams {
    /// Shift (Hz): a complex component at `f` is at `f + shift_hz` in the real file.
    pub shift_hz: f64,
    /// Output sample rate (Hz, fractional allowed).
    pub sample_rate: f64,
    /// Output level.
    pub scale: RealScale,
}

/// Where the default shift comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShiftOrigin {
    /// The carrier of the real source the document was derived from.
    SourceCarrier,
    /// The occupied band's centre put at `Fs_out/4`.
    QuarterRate,
}

/// Default settings for a document, with the occupied band they were chosen for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RealDefaults {
    /// The settings.
    pub params: RealSaveParams,
    /// Occupied band of the I/Q signal (99 % of the power), Hz, if it could be measured.
    pub band: Option<(f64, f64)>,
    /// Where the shift comes from.
    pub origin: ShiftOrigin,
}

/// Operations that keep the frequency axis of their input (a source carrier still applies).
fn keeps_axis(name: &str) -> bool {
    matches!(
        name,
        "copy"
            | "filter"
            | "remove_band"
            | "remove_rect"
            | "limiter"
            | "derivative"
            | "resample"
            | "lowpass"
            | "highpass"
            | "rrc"
            | "remove_dc"
    )
}

/// Key of the ISD corrector's operation record that names the kind of its input
/// ([`isd_input_name`]).
pub const ISD_INPUT_KEY: &str = "input";

/// Value of [`ISD_INPUT_KEY`]: `"iq"` for a complex input, `"real"` for a real one.
pub fn isd_input_name(complex: bool) -> &'static str {
    if complex { "iq" } else { "real" }
}

/// Carrier (Hz) that the signal of a document made by `op` had in its real source: the ISD
/// corrector's carrier (its output is the corrected signal moved to 0 Hz) when its input was
/// real (an I/Q input's carrier is an offset in the complex band, not a real-signal carrier;
/// records from before [`ISD_INPUT_KEY`] count as real). For a file reopened with Signals
/// Analyzer metadata the operation it was saved with counts.
pub fn source_centre(op: &OpRecord) -> Option<f64> {
    if let Some(m) = op
        .params
        .get("meta")
        .and_then(|m| serde_json::from_value::<DocMeta>(m.clone()).ok())
    {
        return source_centre(&m.op);
    }
    if op.name == crate::OpKind::IsdCorrect.name() {
        if op.params[ISD_INPUT_KEY].as_str() == Some(isd_input_name(true)) {
            return None;
        }
        return op.params["isd"]["carrier"]
            .as_f64()
            .filter(|c| c.is_finite() && *c > 0.0);
    }
    None
}

/// [`source_centre`] along a chain of operations, newest first (a document, its parent…): the
/// first operation that knows it, as long as the newer ones keep the frequency axis.
pub fn source_centre_of_chain<'a>(ops: impl IntoIterator<Item = &'a OpRecord>) -> Option<f64> {
    for op in ops {
        if let Some(c) = source_centre(op) {
            return Some(c);
        }
        if !keeps_axis(&op.name) {
            return None;
        }
    }
    None
}

/// Occupied band of the I/Q signal `x` (99 % of the power, Hz), measured on at most
/// [`BAND_SAMPLES`] samples from its middle (fast enough for a dialog). Accuracy: one bin,
/// `sr/4096`. `None` for a record too short or silent.
pub fn occupied_band(x: &[Complex32], sr: f64) -> Option<(f64, f64)> {
    let n = x.len();
    if n < 64 || !(sr.is_finite() && sr > 0.0) {
        return None;
    }
    let a = n.saturating_sub(BAND_SAMPLES) / 2;
    let b = (a + BAND_SAMPLES).min(n);
    let s: Samples = x[a..b].to_vec().into();
    let p = WelchParams {
        fft_size: 4096,
        zero_pad: 1,
        window: WindowKind::BlackmanHarris,
        overlap: 0.5,
        averaging: Averaging::Mean,
    };
    let ps = spectrum::welch(&s, (0, s.len()), sr, &p, &sa_dsp::no_progress).ok()?;
    let ob = ps.occupied_bandwidth(None)?;
    let (lo, hi) = ob.p99;
    (lo.is_finite() && hi.is_finite() && hi >= lo).then_some((lo, hi))
}

/// Lowest output rate that holds `band` shifted by `shift` below its Nyquist (Hz).
pub fn min_rate(band: (f64, f64), shift: f64) -> f64 {
    2.0 * (band.0 + shift).abs().max((band.1 + shift).abs())
}

/// Largest relative distance of a default rate from a common rate that is snapped to it
/// ([`snap_rate`]).
const SNAP_COMMON_REL: f64 = 1e-4;

/// Largest relative distance of a default rate from whole hertz that is snapped to it: small
/// enough to keep deliberate fractional rates (OFDM: 8061.58 Hz is 5e-5 from 8062).
const SNAP_WHOLE_REL: f64 = 1e-6;

/// `r` snapped to a common rate (within [`SNAP_COMMON_REL`]), else to whole hertz (within
/// [`SNAP_WHOLE_REL`]; a document rate such as 9600.00168 Hz from a measured Br): the WAV
/// header (whole hertz) and the metadata then agree. Other values are returned as they are.
pub fn snap_rate(r: f64) -> f64 {
    let near = |c: f64, rel: f64| (r - c).abs() <= rel * c;
    if let Some(c) = COMMON_RATES.into_iter().find(|&c| near(c, SNAP_COMMON_REL)) {
        return c;
    }
    let w = r.round();
    if w >= 1.0 && near(w, SNAP_WHOLE_REL) {
        w
    } else {
        r
    }
}

/// The document's rate `sr` (snapped, [`snap_rate`]) if it is at least `need`, else the
/// lowest of [`COMMON_RATES`] that is, else `need` rounded up to whole hertz.
fn rate_at_least(sr: f64, need: f64) -> f64 {
    let s = snap_rate(sr);
    if s >= need {
        return s;
    }
    COMMON_RATES
        .into_iter()
        .find(|&r| r >= need)
        .unwrap_or_else(|| need.ceil())
}

/// Default settings for the I/Q document `x` at `sr` whose source carrier is `centre`
/// ([`source_centre`]), if known. See the module documentation.
pub fn defaults(x: &[Complex32], sr: f64, centre: Option<f64>) -> RealDefaults {
    defaults_for_band(occupied_band(x, sr), sr, centre)
}

/// [`defaults`] for a known occupied band.
pub fn defaults_for_band(band: Option<(f64, f64)>, sr: f64, centre: Option<f64>) -> RealDefaults {
    // A source carrier that would fold the band over 0 Hz is no real-signal carrier (an
    // older record of an ISD run on I/Q): the quarter-rate default instead.
    let centre = centre.filter(|&c| band.is_none_or(|(lo, _)| lo + c >= 0.0));
    let (shift, sample_rate, origin) = match centre {
        Some(c) => {
            let need = band.map_or(2.0 * c, |b| min_rate(b, c));
            (c, rate_at_least(sr, need), ShiftOrigin::SourceCarrier)
        }
        None => {
            // Band centre at Fs_out/4: the band fits when it is at most Fs_out/2 wide.
            let (mid, width) = band.map_or((0.0, 0.0), |(lo, hi)| ((lo + hi) / 2.0, hi - lo));
            let out = rate_at_least(sr, 2.0 * width);
            // Rounded to 10 Hz: the measured band edges are good to a bin (sr/4096) only.
            (
                ((out / 4.0 - mid) / 10.0).round() * 10.0,
                out,
                ShiftOrigin::QuarterRate,
            )
        }
    };
    RealDefaults {
        params: RealSaveParams {
            shift_hz: shift,
            sample_rate,
            scale: RealScale::default(),
        },
        band,
        origin,
    }
}

/// Warnings for converting a signal whose occupied band is `band` with `p` (input rate
/// `sr_in`): the band folds over 0 Hz or over the output Nyquist (aliasing), or part of it is
/// outside what the output rate can hold. Empty when all is well.
pub fn warnings(band: Option<(f64, f64)>, p: &RealSaveParams) -> Vec<String> {
    let mut w = Vec::new();
    let Some((lo, hi)) = band else {
        return w;
    };
    let nyq = p.sample_rate / 2.0;
    let (a, b) = (lo + p.shift_hz, hi + p.shift_hz);
    if a < 0.0 {
        w.push(format!(
            "The band folds over 0 Hz: it would reach {} Hz (raise the shift by at least {} Hz)",
            fmt_hz(a),
            fmt_hz(-a)
        ));
    }
    if b > nyq {
        w.push(format!(
            "The band crosses the output Nyquist ({} Hz): it would reach {} Hz (lower the \
             shift or raise the sample rate to at least {} Hz)",
            fmt_hz(nyq),
            fmt_hz(b),
            fmt_hz(min_rate((lo, hi), p.shift_hz).ceil())
        ));
    }
    w
}

/// Hz with at most 2 decimals, trailing zeros trimmed.
fn fmt_hz(v: f64) -> String {
    let s = format!("{v:.2}");
    s.trim_end_matches('0').trim_end_matches('.').to_string()
}

/// Validate the settings (user-facing message).
pub fn check(p: &RealSaveParams) -> Result<(), String> {
    if !(p.sample_rate.is_finite() && p.sample_rate >= 1.0) {
        return Err("Save as real: the sample rate must be at least 1 Hz".into());
    }
    if !p.shift_hz.is_finite() {
        return Err("Save as real: the shift must be a number".into());
    }
    if let RealScale::Peak(db) = p.scale
        && !(db.is_finite() && (-60.0..=0.0).contains(&db))
    {
        return Err("Save as real: the peak level must be between −60 and 0 dBFS".into());
    }
    Ok(())
}

/// A converted signal.
#[derive(Debug, Clone, PartialEq)]
pub struct RealOutput {
    /// The real samples.
    pub samples: Vec<f32>,
    /// Their sample rate (Hz).
    pub sample_rate: f64,
    /// Gain applied by the scaling, dB (0 when the level was kept as it is).
    pub gain_db: f64,
    /// Peak of the output, dBFS (−∞ for silence).
    pub peak_dbfs: f64,
}

/// Convert the I/Q samples `x` at `sr_in` to real with `p` (E-6). `integer`: the output goes
/// to a 16-bit format, so a kept level above full scale is lowered to
/// [`PCM16_FULL_SCALE`]. Errors: bad settings, out of memory, cancelled.
pub fn convert(
    x: &[Complex32],
    sr_in: f64,
    p: &RealSaveParams,
    integer: bool,
    progress: Progress<'_>,
) -> Result<RealOutput, OpError> {
    check(p).map_err(OpError::Invalid)?;
    if !(sr_in.is_finite() && sr_in > 0.0) {
        return Err(OpError::Invalid(
            "Save as real: no valid input sample rate".into(),
        ));
    }
    let mut y =
        iq_to_real_shifted(x, sr_in, p.sample_rate, p.shift_hz, progress).map_err(|e| match e {
            ResampleError::Cancelled => OpError::Cancelled,
            e => OpError::Invalid(format!("Save as real: {e}")),
        })?;
    let peak = y.iter().fold(0.0f64, |m, &v| m.max(f64::from(v.abs())));
    let target = match p.scale {
        RealScale::Peak(db) => Some(10f64.powf(db / 20.0).min(PCM16_FULL_SCALE)),
        RealScale::Keep if integer && peak > PCM16_FULL_SCALE => Some(PCM16_FULL_SCALE),
        RealScale::Keep => None,
    };
    let gain = match target {
        Some(t) if peak > 0.0 => t / peak,
        _ => 1.0,
    };
    if gain != 1.0 {
        let g = gain as f32;
        for v in &mut y {
            *v *= g;
        }
    }
    let peak_out = y.iter().fold(0.0f64, |m, &v| m.max(f64::from(v.abs())));
    Ok(RealOutput {
        samples: y,
        sample_rate: p.sample_rate,
        gain_db: 20.0 * gain.log10(),
        peak_dbfs: 20.0 * peak_out.log10(),
    })
}

/// Operation record of a conversion of a document made by `from` (sample rate `sr_in`).
pub fn record(p: &RealSaveParams, out: &RealOutput, sr_in: f64, from: &OpRecord) -> OpRecord {
    let (scale, peak) = match p.scale {
        RealScale::Peak(db) => ("peak", Some(db)),
        RealScale::Keep => ("keep", None),
    };
    OpRecord::new(
        SAVE_REAL_OP,
        json!({
            "shift_hz": p.shift_hz,
            "sr_in": sr_in,
            "sr_out": out.sample_rate,
            "scale": scale,
            "peak_dbfs": peak,
            "gain_db": out.gain_db,
            "from": from,
        }),
    )
}

/// Metadata of the real file made from a document with metadata `meta` (E-6): the
/// conversion as the operation (the original one under `"from"`), not I/Q, the carrier moved
/// by the shift, the RF of 0 Hz moved the other way (an RF component stays at its RF), the
/// OFDM grid offset dropped, the level band reset; Br, n-Ary and the demodulation hints are
/// kept (the time base is unchanged).
pub fn real_meta(meta: &DocMeta, p: &RealSaveParams, out: &RealOutput, sr_in: f64) -> DocMeta {
    let mut params: SignalParams = meta.params;
    if let Some(c) = &mut params.carrier {
        c.value += p.shift_hz;
    }
    params.rf_centre = params.rf_centre.map(|c| c - p.shift_hz);
    params.ofdm = params.ofdm.map(|o| sa_core::OfdmInfo {
        offset_hz: None,
        ..o
    });
    params.hz_scale = false;
    DocMeta {
        writer: meta.writer.clone(),
        op: record(p, out, sr_in, &meta.op),
        params,
        hints: meta.hints.clone(),
        iq: false,
        level_band: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sa_core::ParamSource;

    fn ctone(n: usize, f: f64, sr: f64, a: f32) -> Vec<Complex32> {
        (0..n)
            .map(|k| {
                let ph = std::f64::consts::TAU * (k as f64 * f / sr).fract();
                Complex32::new(a * ph.cos() as f32, a * ph.sin() as f32)
            })
            .collect()
    }

    /// Amplitude of the component at `f` of the real `y` (single-bin DFT over the middle).
    fn amp(y: &[f32], sr: f64, f: f64) -> f64 {
        let n = y.len();
        let (a, b) = (n / 8, n - n / 8);
        let (mut re, mut im) = (0.0, 0.0);
        for (k, &v) in y.iter().enumerate().take(b).skip(a) {
            let ph = std::f64::consts::TAU * (k as f64 * f / sr).fract();
            re += f64::from(v) * ph.cos();
            im -= f64::from(v) * ph.sin();
        }
        2.0 * (re * re + im * im).sqrt() / (b - a) as f64
    }

    fn peak_hz(y: &[f32], sr: f64) -> f64 {
        let s: Samples = y.to_vec().into();
        let ps = spectrum::welch(
            &s,
            (0, s.len()),
            sr,
            &WelchParams::default(),
            &sa_dsp::no_progress,
        )
        .unwrap();
        ps.occupied_bandwidth(None).unwrap().peak_hz
    }

    /// Test 1: +300 Hz complex tone, shift 1500 → one real peak at 1800 Hz, image (1200 Hz)
    /// ≥ 50 dB down.
    #[test]
    fn tone_lands_at_shift_plus_offset() {
        let sr = 8000.0;
        let x = ctone(16000, 300.0, sr, 0.5);
        let p = RealSaveParams {
            shift_hz: 1500.0,
            sample_rate: sr,
            scale: RealScale::Keep,
        };
        let o = convert(&x, sr, &p, false, &sa_dsp::no_progress).unwrap();
        assert!((peak_hz(&o.samples, sr) - 1800.0).abs() < 2.0);
        let (a, img) = (amp(&o.samples, sr, 1800.0), amp(&o.samples, sr, 1200.0));
        assert!((a - 0.5).abs() < 0.005, "{a}");
        assert!(20.0 * (img / a).log10() < -50.0, "image {img}");
        assert_eq!(o.gain_db, 0.0);
    }

    /// Test 2: 9600 → 8000 keeps the tone frequency and amplitude (0.1 dB).
    #[test]
    fn resampling_keeps_frequency_and_amplitude() {
        let x = ctone(19200, -250.0, 9600.0, 0.3);
        let p = RealSaveParams {
            shift_hz: 1800.0,
            sample_rate: 8000.0,
            scale: RealScale::Keep,
        };
        let o = convert(&x, 9600.0, &p, false, &sa_dsp::no_progress).unwrap();
        assert_eq!(o.sample_rate, 8000.0);
        assert!((o.samples.len() as f64 - 16000.0).abs() <= 2.0);
        assert!((peak_hz(&o.samples, 8000.0) - 1550.0).abs() < 1.0);
        let a = amp(&o.samples, 8000.0, 1550.0);
        assert!((20.0 * (a / 0.3).log10()).abs() < 0.1, "{a}");
    }

    /// Test 3: the peak normalization hits its target; a kept level above full scale is
    /// lowered for 16-bit output (and only then).
    #[test]
    fn scaling_and_pcm16_full_scale() {
        let x = ctone(8000, 100.0, 8000.0, 0.2);
        let mut p = RealSaveParams {
            shift_hz: 2000.0,
            sample_rate: 8000.0,
            scale: RealScale::Peak(-1.0),
        };
        let o = convert(&x, 8000.0, &p, true, &sa_dsp::no_progress).unwrap();
        assert!((o.peak_dbfs + 1.0).abs() < 0.01, "{}", o.peak_dbfs);
        let loud = ctone(8000, 100.0, 8000.0, 1.5);
        p.scale = RealScale::Keep;
        let o = convert(&loud, 8000.0, &p, true, &sa_dsp::no_progress).unwrap();
        let peak = o.samples.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!(f64::from(peak) <= PCM16_FULL_SCALE + 1e-7, "{peak}");
        assert!(o.gain_db < -3.0);
        let o = convert(&loud, 8000.0, &p, false, &sa_dsp::no_progress).unwrap();
        assert_eq!(o.gain_db, 0.0);
        assert!(o.peak_dbfs > 3.0);
        // 0 dBFS asked: still not above the 16-bit full scale.
        p.scale = RealScale::Peak(0.0);
        let o = convert(&x, 8000.0, &p, true, &sa_dsp::no_progress).unwrap();
        let peak = o.samples.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!(f64::from(peak) <= PCM16_FULL_SCALE + 1e-7);
    }

    /// Test 5: the alias warning fires when the band crosses 0 Hz or the output Nyquist, and
    /// not when it fits.
    #[test]
    fn alias_warnings() {
        let band = Some((-600.0, 600.0));
        let p = |shift, sr| RealSaveParams {
            shift_hz: shift,
            sample_rate: sr,
            scale: RealScale::Keep,
        };
        assert!(warnings(band, &p(1800.0, 8000.0)).is_empty());
        let w = warnings(band, &p(400.0, 8000.0));
        assert_eq!(w.len(), 1);
        assert!(w[0].contains("0 Hz"), "{w:?}");
        let w = warnings(band, &p(3600.0, 8000.0));
        assert_eq!(w.len(), 1);
        assert!(w[0].contains("Nyquist") && w[0].contains("8400"), "{w:?}");
        let w = warnings(Some((-3000.0, 3000.0)), &p(2000.0, 8000.0));
        assert_eq!(w.len(), 2);
        assert!(warnings(None, &p(0.0, 8000.0)).is_empty());
    }

    #[test]
    fn defaults_follow_the_source_carrier_or_quarter_rate() {
        // ISD output of an audio-band record: carrier 1800 Hz in the source.
        let isd = OpRecord::new(
            "isd_correct",
            json!({"isd": {"carrier": 1800.0, "br": 1200.0}}),
        );
        assert_eq!(source_centre(&isd), Some(1800.0));
        // Reopened from its file (metadata under "meta"), and through a Copy.
        let meta = DocMeta {
            writer: "w".into(),
            op: isd.clone(),
            params: SignalParams::default(),
            hints: Default::default(),
            iq: true,
            level_band: None,
        };
        let open = OpRecord::new("open_file", json!({"meta": meta}));
        assert_eq!(source_centre(&open), Some(1800.0));
        let copy = OpRecord::new("copy", json!({}));
        let shift = OpRecord::new("shift", json!({"hz": 10.0}));
        assert_eq!(source_centre_of_chain([&copy, &open]), Some(1800.0));
        assert_eq!(source_centre_of_chain([&shift, &isd]), None);
        let d = defaults_for_band(Some((-810.0, 810.0)), 9600.0, Some(1800.0));
        assert_eq!(d.origin, ShiftOrigin::SourceCarrier);
        assert_eq!(d.params.shift_hz, 1800.0);
        assert_eq!(d.params.sample_rate, 9600.0);
        assert!(warnings(d.band, &d.params).is_empty());
        // An ISD run on I/Q (carrier 300 Hz in the complex band): no source carrier, either
        // from the record or because the band would fold over 0 Hz.
        let iq_isd = OpRecord::new(
            "isd_correct",
            json!({"input": "iq", "isd": {"carrier": 300.0}}),
        );
        assert_eq!(source_centre(&iq_isd), None);
        let d = defaults_for_band(Some((-628.0, 628.0)), 9600.0, Some(300.0));
        assert_eq!(d.origin, ShiftOrigin::QuarterRate);
        assert!(warnings(d.band, &d.params).is_empty());
        // A rate just off a common / whole one (measured Br) is snapped; others are kept.
        let d = defaults_for_band(Some((-810.0, 810.0)), 9600.00168, Some(1800.0));
        assert_eq!(d.params.sample_rate, 9600.0);
        assert_eq!(snap_rate(8061.58), 8061.58);
        assert_eq!(snap_rate(7999.6), 8000.0);
        assert_eq!(snap_rate(7000.003), 7000.0);
        assert_eq!(snap_rate(7000.3), 7000.3);
        assert_eq!(snap_rate(7003.0), 7003.0);
        // A slow document is raised to a common rate that holds the band.
        let d = defaults_for_band(Some((-200.0, 200.0)), 2400.0, Some(1800.0));
        assert_eq!(d.params.sample_rate, 8000.0);
        // Unknown carrier: band centre at Fs/4.
        let d = defaults_for_band(Some((-3000.0, -2000.0)), 9600.0, None);
        assert_eq!(d.origin, ShiftOrigin::QuarterRate);
        assert_eq!(d.params.shift_hz, 4900.0);
        assert!(warnings(d.band, &d.params).is_empty());
        // A band wider than Fs/2: a faster common rate.
        let d = defaults_for_band(Some((-3000.0, 3000.0)), 8000.0, None);
        assert_eq!(d.params.sample_rate, 12000.0);
        assert!(warnings(d.band, &d.params).is_empty());
        // Measured band of a real signal.
        let x = ctone(20000, 500.0, 8000.0, 0.5);
        let b = occupied_band(&x, 8000.0).unwrap();
        assert!(
            (b.0 - 500.0).abs() < 10.0 && (b.1 - 500.0).abs() < 10.0,
            "{b:?}"
        );
    }

    #[test]
    fn metadata_says_real_and_moves_the_carrier() {
        let mut params = SignalParams::default();
        params.set_carrier(Some(1.5), ParamSource::Derived);
        params.set_baud_rate(Some(1200.0), ParamSource::Derived);
        params.rf_centre = Some(14e6);
        let meta = DocMeta {
            writer: "w".into(),
            op: OpRecord::new("isd_correct", json!({"isd": {"carrier": 1800.0}})),
            params,
            hints: sa_core::DemodHints {
                clock_off: true,
                rrc_off: true,
                constellation: Some("psk".into()),
            },
            iq: true,
            level_band: Some((-4800.0, 4800.0)),
        };
        let p = RealSaveParams {
            shift_hz: 1800.0,
            sample_rate: 8000.0,
            scale: RealScale::default(),
        };
        let out = RealOutput {
            samples: vec![],
            sample_rate: 8000.0,
            gain_db: -3.0,
            peak_dbfs: -1.0,
        };
        let m = real_meta(&meta, &p, &out, 9600.0);
        assert!(!m.is_iq());
        assert_eq!(m.op.name, SAVE_REAL_OP);
        assert_eq!(m.op.params["from"]["name"], "isd_correct");
        assert_eq!(m.op.params["sr_out"], 8000.0);
        assert_eq!(m.params.carrier.unwrap().value, 1801.5);
        assert_eq!(m.params.baud_rate.unwrap().value, 1200.0);
        assert_eq!(m.params.rf_centre, Some(14e6 - 1800.0));
        assert_eq!(m.level_band, None);
        assert!(m.hints.clock_off);
        assert!(check(&p).is_ok());
        assert!(
            check(&RealSaveParams {
                sample_rate: 0.0,
                ..p
            })
            .is_err()
        );
    }
}
