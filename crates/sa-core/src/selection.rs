//! V/H-marker selection (G-4).

use serde::{Deserialize, Serialize};

/// Selection of the current window: V-markers select a time interval, H-markers a frequency band.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Selection {
    /// V-markers: half-open sample range `[start, end)`.
    pub time: Option<(usize, usize)>,
    /// H-markers: frequency band `(f_lo_hz, f_hi_hz)`.
    pub freq: Option<(f64, f64)>,
}

impl Selection {
    /// Set the V-markers; the order of the arguments does not matter.
    pub fn with_time(mut self, a: usize, b: usize) -> Self {
        self.time = Some((a.min(b), a.max(b)));
        self
    }

    /// Set the H-markers; the order of the arguments does not matter.
    pub fn with_freq(mut self, a: f64, b: f64) -> Self {
        self.freq = Some((a.min(b), a.max(b)));
        self
    }

    /// Number of samples between the V-markers (0 if the fields were set with `end < start`).
    pub fn time_len(&self) -> Option<usize> {
        self.time.map(|(s, e)| e.saturating_sub(s))
    }

    /// Bandwidth between the H-markers in Hz (info field C).
    pub fn bandwidth(&self) -> Option<f64> {
        self.freq.map(|(lo, hi)| hi - lo)
    }

    /// Time interval clamped to a signal of `len` samples; `None` if empty after clamping.
    pub fn time_clamped(&self, len: usize) -> Option<(usize, usize)> {
        let (s, e) = self.time?;
        let (s, e) = (s.min(len), e.min(len));
        (e > s).then_some((s, e))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_order() {
        let s = Selection::default()
            .with_time(100, 10)
            .with_freq(2000.0, 1000.0);
        assert_eq!(s.time, Some((10, 100)));
        assert_eq!(s.time_len(), Some(90));
        assert_eq!(s.bandwidth(), Some(1000.0));
    }

    #[test]
    fn reversed_fields_do_not_underflow() {
        let s = Selection {
            time: Some((100, 10)),
            freq: None,
        };
        assert_eq!(s.time_len(), Some(0));
        assert_eq!(s.time_clamped(1000), None);
    }

    #[test]
    fn clamping() {
        let s = Selection::default().with_time(10, 100);
        assert_eq!(s.time_clamped(50), Some((10, 50)));
        assert_eq!(s.time_clamped(5), None);
        assert_eq!(Selection::default().time_clamped(5), None);
    }
}
