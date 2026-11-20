//! Shared signal parameters (G-5).

use serde::{Deserialize, Serialize};

/// Where a parameter value came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ParamSource {
    /// Measured by an analysis function (e.g. Measurement of Freq, envelope detector + ACF).
    Measured,
    /// Determined by OFDM ADP.
    Adp,
    /// Entered by the user.
    Manual,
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
        };
        let json = serde_json::to_string(&p).unwrap();
        let back: SignalParams = serde_json::from_str(&json).unwrap();
        assert_eq!(p, back);
        assert_eq!(SignalParams::default().baud_rate, None);
    }
}
