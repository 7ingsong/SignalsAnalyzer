//! Shared signal parameters (G-5).

use serde::{Deserialize, Serialize};

/// Where a parameter value came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ParamSource {
    /// Measured by an analysis function (e.g. Measurement of Freq, envelope detector + ACF).
    Measured,
    /// Determined automatically by ADP (B-2 for Br; OFDM ADP in M6).
    Adp,
    /// Entered by the user.
    Manual,
    /// Taken from the session's last measurement (SA's global Br / Sc) when a module opened;
    /// replaced by a newer session value.
    Session,
    /// Intrinsic to the signal by construction (e.g. the ISD corrector's output: complex at
    /// baseband, carrier = the residual offset, Br = the re-timing clock). Never replaced by
    /// the session's Br / Sc.
    Derived,
}

impl ParamSource {
    /// `true` for a value the session's Br / Sc must not override ([`ParamSource::Derived`]).
    pub fn is_intrinsic(self) -> bool {
        self == ParamSource::Derived
    }

    /// Short badge text for the UI.
    pub fn label(self) -> &'static str {
        match self {
            ParamSource::Measured => "measured",
            ParamSource::Adp => "ADP",
            ParamSource::Manual => "manual",
            ParamSource::Session => "session",
            ParamSource::Derived => "derived",
        }
    }
}

/// A parameter value with its provenance.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Param {
    /// Value (Hz or Bd).
    pub value: f64,
    /// Provenance.
    pub source: ParamSource,
}

impl Param {
    /// Construct a parameter.
    pub fn new(value: f64, source: ParamSource) -> Self {
        Param { value, source }
    }
}

/// Parameters of a signal shared between modules (PhasePlane, demodulators, OFDM).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct SignalParams {
    /// Symbol rate Br in Bd.
    pub baud_rate: Option<Param>,
    /// Carrier frequency in Hz.
    pub carrier: Option<Param>,
    /// Modulation order (2 for BPSK/FSK-2, 4 for QPSK, ...).
    pub n_ary: Option<u32>,
    /// Spacing between adjacent FSK/MFSK tones ("Shift") in Hz (AOF, Count freqs).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shift: Option<Param>,
    /// The sample values are frequencies in Hz (output of the phase detector T-12, and signals
    /// derived from it by value-preserving operations such as LPF or Copy). The WF histogram
    /// shows such a scale in Hz (green) and Count freqs reports Δf (W-8, D-22).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub hz_scale: bool,
    /// The time axis is a lag (the output of the ACF, and signals derived from it): its
    /// WaveForm is the ACF window (lag mode, U-30).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub lag: bool,
    /// OFDM structure found by the OFDM module (Find CT / ADP, M6). The symbol rate Br and the
    /// subcarrier spacing Shift are in [`SignalParams::baud_rate`] / [`SignalParams::shift`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ofdm: Option<OfdmInfo>,
    /// RF frequency of 0 Hz of the frequency axis (SigMF `captures[0] core:frequency`, F-11),
    /// Hz: an RF component at `rf_centre + f` is at `f` in this signal. Kept by operations
    /// that keep the frequency axis (Copy, filters, Resample…), moved by the shifts, dropped
    /// by those that mirror or scale it (inversions, Correction of BR, detectors).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rf_centre: Option<f64>,
}

/// OFDM structure of a signal (M6): useful length LU and guard interval LG in samples, valid at
/// the sample rate `sr` (a document with another rate — e.g. after Resample — must not use
/// them as they are), plus the ADP readouts.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OfdmInfo {
    /// Useful symbol length LU, samples at `sr`.
    pub lu: u32,
    /// Guard interval (cyclic prefix) LG, samples at `sr`.
    pub lg: u32,
    /// Sample rate at which `lu` / `lg` were found.
    pub sr: f64,
    /// Number of channels (ADP), if known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub channels: Option<u32>,
    /// Frequency offset of the channel grid from the FFT bins, Hz (ADP), if known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub offset_hz: Option<f64>,
}

impl OfdmInfo {
    /// `lu` / `lg` apply to a signal at `sr` (same rate to 1e-9 relative).
    pub fn valid_at(&self, sr: f64) -> bool {
        (self.sr - sr).abs() <= 1e-9 * sr.abs().max(1.0)
    }
}

impl SignalParams {
    /// Set (or clear with `None`) the symbol rate; non-finite or non-positive values clear it.
    pub fn set_baud_rate(&mut self, value: Option<f64>, source: ParamSource) {
        self.baud_rate = value
            .filter(|v| v.is_finite() && *v > 0.0)
            .map(|v| Param::new(v, source));
    }

    /// Set (or clear with `None`) the tone spacing; non-finite or non-positive values clear it.
    pub fn set_shift(&mut self, value: Option<f64>, source: ParamSource) {
        self.shift = value
            .filter(|v| v.is_finite() && *v > 0.0)
            .map(|v| Param::new(v, source));
    }

    /// Set (or clear with `None`) the carrier; non-finite values clear it.
    pub fn set_carrier(&mut self, value: Option<f64>, source: ParamSource) {
        self.carrier = value
            .filter(|v| v.is_finite())
            .map(|v| Param::new(v, source));
    }

    /// One-line summary, e.g. `"Br 1200 Bd (ADP), Fc 1800.25 Hz (manual)"`; empty if nothing
    /// is set.
    pub fn summary(&self) -> String {
        let mut parts = Vec::new();
        if let Some(b) = self.baud_rate {
            parts.push(format!("Br {} Bd ({})", trim(b.value), b.source.label()));
        }
        if let Some(c) = self.carrier {
            parts.push(format!("Fc {} Hz ({})", trim(c.value), c.source.label()));
        }
        if let Some(n) = self.n_ary {
            parts.push(format!("n-Ary {n}"));
        }
        if let Some(s) = self.shift {
            parts.push(format!("Shift {} Hz ({})", trim(s.value), s.source.label()));
        }
        if let Some(o) = self.ofdm {
            parts.push(format!("OFDM LU {} LG {}", o.lu, o.lg));
        }
        parts.join(", ")
    }
}

/// Up to 6 decimals without trailing zeros.
fn trim(v: f64) -> String {
    let s = format!("{v:.6}");
    s.trim_end_matches('0').trim_end_matches('.').to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serde_round_trip() {
        let p = SignalParams {
            baud_rate: Some(Param::new(1200.0, ParamSource::Measured)),
            carrier: Some(Param::new(1800.5, ParamSource::Manual)),
            n_ary: Some(4),
            shift: Some(Param::new(242.0, ParamSource::Measured)),
            hz_scale: true,
            lag: true,
            ofdm: Some(OfdmInfo {
                lu: 172,
                lg: 43,
                sr: 8061.58,
                channels: Some(51),
                offset_hz: Some(-2.5),
            }),
            rf_centre: Some(8428.19e6),
        };
        let json = serde_json::to_string(&p).unwrap();
        let back: SignalParams = serde_json::from_str(&json).unwrap();
        assert_eq!(p, back);
        assert_eq!(SignalParams::default().baud_rate, None);
        // Older metadata without the M5 fields still parses.
        let old: SignalParams =
            serde_json::from_str(r#"{"baud_rate":null,"carrier":null,"n_ary":null}"#).unwrap();
        assert_eq!(old, SignalParams::default());
        assert!(
            !serde_json::to_string(&SignalParams::default())
                .unwrap()
                .contains("hz_scale")
        );
        assert!(
            !serde_json::to_string(&SignalParams::default())
                .unwrap()
                .contains("lag")
        );
    }

    #[test]
    fn setters_and_summary() {
        let mut p = SignalParams::default();
        assert_eq!(p.summary(), "");
        p.set_baud_rate(Some(1200.5), ParamSource::Adp);
        p.set_carrier(Some(1800.0), ParamSource::Measured);
        assert_eq!(p.summary(), "Br 1200.5 Bd (ADP), Fc 1800 Hz (measured)");
        // Manual entry overrides whatever was there.
        p.set_baud_rate(Some(1200.0), ParamSource::Manual);
        assert_eq!(p.baud_rate, Some(Param::new(1200.0, ParamSource::Manual)));
        p.set_baud_rate(Some(-1.0), ParamSource::Manual);
        assert_eq!(p.baud_rate, None);
        p.set_carrier(Some(f64::NAN), ParamSource::Manual);
        assert_eq!(p.carrier, None);
        assert_eq!(ParamSource::Manual.label(), "manual");
        p.ofdm = Some(OfdmInfo {
            lu: 80,
            lg: 16,
            sr: 6400.0,
            channels: None,
            offset_hz: None,
        });
        assert!(p.summary().ends_with("OFDM LU 80 LG 16"), "{}", p.summary());
        assert!(p.ofdm.unwrap().valid_at(6400.0));
        assert!(!p.ofdm.unwrap().valid_at(8000.0));
    }
}
