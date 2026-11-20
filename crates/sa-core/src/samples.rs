//! Sample storage.

use std::path::PathBuf;
use std::sync::Arc;

use num_complex::Complex32;
use serde::{Deserialize, Serialize};

/// Whether a signal is real-valued or complex (I/Q).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SignalKind {
    /// Real-valued samples.
    Real,
    /// Complex I/Q samples.
    Complex,
}

/// Immutable, cheaply clonable sample buffer.
///
/// Values are normalized so that full scale of the source format maps to roughly `[-1, 1]`.
#[derive(Debug, Clone, PartialEq)]
pub enum Samples {
    /// Real-valued samples.
    Real(Arc<[f32]>),
    /// Complex I/Q samples (`re` = I, `im` = Q).
    Complex(Arc<[Complex32]>),
}

/// Peak and RMS of one component (real signal, or the I or Q part of a complex one).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ComponentStats {
    /// Maximum absolute value.
    pub peak: f32,
    /// Root mean square (accumulated in `f64`).
    pub rms: f32,
}

fn stats_of(iter: impl Iterator<Item = f32>) -> ComponentStats {
    let mut peak = 0.0f32;
    let mut sum_sq = 0.0f64;
    let mut n = 0usize;
    for v in iter {
        peak = peak.max(v.abs());
        sum_sq += f64::from(v) * f64::from(v);
        n += 1;
    }
    let rms = if n == 0 {
        0.0
    } else {
        (sum_sq / n as f64).sqrt() as f32
    };
    ComponentStats { peak, rms }
}

impl Samples {
    /// Number of samples (complex samples count as one).
    pub fn len(&self) -> usize {
        match self {
            Samples::Real(s) => s.len(),
            Samples::Complex(s) => s.len(),
        }
    }

    /// `true` if there are no samples.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Real or complex.
    pub fn kind(&self) -> SignalKind {
        match self {
            Samples::Real(_) => SignalKind::Real,
            Samples::Complex(_) => SignalKind::Complex,
        }
    }

    /// Real samples, if this is a real signal.
    pub fn as_real(&self) -> Option<&[f32]> {
        match self {
            Samples::Real(s) => Some(s),
            Samples::Complex(_) => None,
        }
    }

    /// Complex samples, if this is an I/Q signal.
    pub fn as_complex(&self) -> Option<&[Complex32]> {
        match self {
            Samples::Real(_) => None,
            Samples::Complex(s) => Some(s),
        }
    }

    /// Peak/RMS per component: one entry for a real signal, two (I, Q) for complex.
    pub fn component_stats(&self) -> Vec<ComponentStats> {
        match self {
            Samples::Real(s) => vec![stats_of(s.iter().copied())],
            Samples::Complex(s) => vec![
                stats_of(s.iter().map(|c| c.re)),
                stats_of(s.iter().map(|c| c.im)),
            ],
        }
    }
}

impl From<Vec<f32>> for Samples {
    fn from(v: Vec<f32>) -> Self {
        Samples::Real(v.into())
    }
}

impl From<Vec<Complex32>> for Samples {
    fn from(v: Vec<Complex32>) -> Self {
        Samples::Complex(v.into())
    }
}

/// Metadata of a signal.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SignalInfo {
    /// Sample rate in Hz (`f64`: fractional SRs matter for resampling and Br measurement).
    pub sample_rate: f64,
    /// Number of samples.
    pub len: usize,
    /// Real or complex.
    pub kind: SignalKind,
    /// Human-readable description of where the samples came from
    /// (e.g. `"rec.wav, channel L"` or `"Generated: BPSK 1200 Bd"`).
    pub source: String,
    /// Path of the original source file, if any (shown in the status bar, F-10).
    pub source_path: Option<PathBuf>,
    /// Short description of the source sample format (e.g. `"PCM 24-bit"`), if any.
    pub source_format: Option<String>,
}

impl SignalInfo {
    /// Duration in seconds.
    pub fn duration_secs(&self) -> f64 {
        if self.sample_rate > 0.0 {
            self.len as f64 / self.sample_rate
        } else {
            0.0
        }
    }
}

/// Samples together with their metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct Signal {
    /// Sample data.
    pub samples: Samples,
    /// Metadata; `info.len` and `info.kind` match `samples`.
    pub info: SignalInfo,
}

impl Signal {
    /// Build a signal, deriving `len` and `kind` from the samples.
    pub fn new(samples: Samples, sample_rate: f64, source: impl Into<String>) -> Self {
        let info = SignalInfo {
            sample_rate,
            len: samples.len(),
            kind: samples.kind(),
            source: source.into(),
            source_path: None,
            source_format: None,
        };
        Signal { samples, info }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_stats() {
        let s: Samples = vec![1.0f32, -1.0, 1.0, -1.0].into();
        assert_eq!(s.len(), 4);
        assert_eq!(s.kind(), SignalKind::Real);
        let st = s.component_stats();
        assert_eq!(st.len(), 1);
        assert_eq!(st[0].peak, 1.0);
        assert!((st[0].rms - 1.0).abs() < 1e-6);
    }

    #[test]
    fn complex_stats() {
        let s: Samples = vec![Complex32::new(0.5, -2.0), Complex32::new(-0.5, 0.0)].into();
        assert_eq!(s.kind(), SignalKind::Complex);
        assert!(s.as_real().is_none());
        let st = s.component_stats();
        assert_eq!(st.len(), 2);
        assert_eq!(st[0].peak, 0.5);
        assert_eq!(st[1].peak, 2.0);
        assert!((st[1].rms - 2.0f32.sqrt()).abs() < 1e-6);
    }

    #[test]
    fn empty_stats_are_zero() {
        let s: Samples = Vec::<f32>::new().into();
        assert!(s.is_empty());
        assert_eq!(s.component_stats()[0].rms, 0.0);
    }

    #[test]
    fn signal_info_duration() {
        let sig = Signal::new(vec![0.0f32; 8000].into(), 8000.0, "test");
        assert_eq!(sig.info.len, 8000);
        assert!((sig.info.duration_secs() - 1.0).abs() < 1e-12);
        let zero_sr = SignalInfo {
            sample_rate: 0.0,
            ..sig.info.clone()
        };
        assert_eq!(zero_sr.duration_secs(), 0.0);
    }
}
