//! Visible time/frequency range of a sonogram window with zoom history (S-5, S-7, S-8, T-1).
//!
//! Pure state, no UI: the sonogram widget translates input into these calls.

use sa_core::Selection;

/// A visible rectangle: time `[t0, t1]` (s) × frequency `[f_lo, f_hi]` (Hz).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Range {
    pub t0: f64,
    pub t1: f64,
    pub f_lo: f64,
    pub f_hi: f64,
}

/// Visible range, limits and zoom history of one sonogram.
#[derive(Debug, Clone)]
pub struct ViewState {
    pub r: Range,
    /// Signal duration (s).
    duration: f64,
    /// Full frequency range of the signal.
    full_f: (f64, f64),
    /// Smallest time span (s).
    min_span_t: f64,
    /// Smallest frequency span (Hz).
    min_span_f: f64,
    /// "Zoom back" stack.
    history: Vec<Range>,
}

/// Fraction of the view that may be scrolled past either end of the file (the area without
/// data is drawn dark blue, S-7).
const OVERSCROLL: f64 = 0.25;
/// Largest time span relative to the duration.
const MAX_SPAN: f64 = 1.5;
/// Maximum zoom-history depth.
const MAX_HISTORY: usize = 64;

impl ViewState {
    /// Full view of a signal of `duration` seconds at `sample_rate` with frequency range
    /// `full_f`.
    pub fn new(duration: f64, sample_rate: f64, full_f: (f64, f64)) -> Self {
        let sr = if sample_rate > 0.0 { sample_rate } else { 1.0 };
        let duration = duration.max(16.0 / sr);
        let r = Range {
            t0: 0.0,
            t1: duration,
            f_lo: full_f.0,
            f_hi: full_f.1,
        };
        ViewState {
            r,
            duration,
            full_f,
            min_span_t: 16.0 / sr,
            min_span_f: (full_f.1 - full_f.0) / 32768.0,
            history: Vec::new(),
        }
    }

    /// Full frequency range.
    pub fn full_freq(&self) -> (f64, f64) {
        self.full_f
    }

    /// Duration (s).
    pub fn duration(&self) -> f64 {
        self.duration
    }

    /// `true` if the frequency range differs from the full range (Fmin/Fmax highlight, S-5).
    pub fn freq_changed(&self) -> (bool, bool) {
        let eps = (self.full_f.1 - self.full_f.0) * 1e-9;
        (
            (self.r.f_lo - self.full_f.0).abs() > eps,
            (self.r.f_hi - self.full_f.1).abs() > eps,
        )
    }

    /// Time span (s).
    pub fn span_t(&self) -> f64 {
        self.r.t1 - self.r.t0
    }

    fn clamp(&mut self) {
        // Time: span limits, then position limits with overscroll.
        let span = self
            .span_t()
            .clamp(self.min_span_t, self.duration * MAX_SPAN);
        let lo = -OVERSCROLL * span.min(self.duration);
        let hi = self.duration + OVERSCROLL * span.min(self.duration);
        let mut t0 = self.r.t0;
        if span > hi - lo {
            t0 = (lo + hi) / 2.0 - span / 2.0;
        } else {
            t0 = t0.clamp(lo, hi - span);
        }
        self.r.t0 = t0;
        self.r.t1 = t0 + span;
        // Frequency: inside the full range, minimum span.
        let (flo, fhi) = self.full_f;
        let fspan = (self.r.f_hi - self.r.f_lo).clamp(self.min_span_f, fhi - flo);
        let f_lo = self.r.f_lo.clamp(flo, fhi - fspan);
        self.r.f_lo = f_lo;
        self.r.f_hi = f_lo + fspan;
    }

    /// Push the current range onto the zoom history.
    pub fn push_history(&mut self) {
        if self.history.last() != Some(&self.r) {
            self.history.push(self.r);
            if self.history.len() > MAX_HISTORY {
                self.history.remove(0);
            }
        }
    }

    /// `true` if "Zoom back" has something to go back to.
    pub fn can_go_back(&self) -> bool {
        !self.history.is_empty()
    }

    /// Pan the time axis by `dt` seconds.
    pub fn pan_time(&mut self, dt: f64) {
        if !dt.is_finite() {
            return;
        }
        self.r.t0 += dt;
        self.r.t1 += dt;
        self.clamp();
    }

    /// Set the left edge of the time range, keeping the span (scroll slider).
    pub fn set_t0(&mut self, t0: f64) {
        if !t0.is_finite() {
            return;
        }
        let span = self.span_t();
        self.r.t0 = t0;
        self.r.t1 = t0 + span;
        self.clamp();
    }

    /// Zoom time by `factor` (> 1 zooms in) keeping time `anchor` at the same screen position.
    pub fn zoom_time(&mut self, factor: f64, anchor: f64) {
        if !(factor.is_finite() && factor > 0.0 && anchor.is_finite()) {
            return;
        }
        let a = (anchor - self.r.t0) / self.span_t();
        let span = (self.span_t() / factor).clamp(self.min_span_t, self.duration * MAX_SPAN);
        self.r.t0 = anchor - a * span;
        self.r.t1 = self.r.t0 + span;
        self.clamp();
    }

    /// Zoom frequency by `factor` (> 1 zooms in) keeping `anchor` Hz in place.
    pub fn zoom_freq(&mut self, factor: f64, anchor: f64) {
        if !(factor.is_finite() && factor > 0.0 && anchor.is_finite()) {
            return;
        }
        let span = self.r.f_hi - self.r.f_lo;
        let a = (anchor - self.r.f_lo) / span;
        let new = (span / factor).clamp(self.min_span_f, self.full_f.1 - self.full_f.0);
        self.r.f_lo = anchor - a * new;
        self.r.f_hi = self.r.f_lo + new;
        self.clamp();
    }

    /// Set the visible range as it was saved (session restore, E-5): clamped like any other
    /// change, no zoom history.
    pub fn restore(&mut self, r: Range) {
        if [r.t0, r.t1, r.f_lo, r.f_hi].iter().all(|v| v.is_finite())
            && r.t1 > r.t0
            && r.f_hi > r.f_lo
        {
            self.r = r;
            self.clamp();
        }
    }

    /// Set Fmin/Fmax (S-5); clamped to the full range. Records history.
    pub fn set_freq(&mut self, lo: f64, hi: f64) {
        if !(lo.is_finite() && hi.is_finite()) {
            return;
        }
        self.push_history();
        let (flo, fhi) = self.full_f;
        let lo = lo.clamp(flo, fhi);
        let hi = hi.clamp(flo, fhi);
        let (lo, hi) = (lo.min(hi), lo.max(hi));
        self.r.f_lo = lo;
        self.r.f_hi = hi.max(lo + self.min_span_f);
        self.clamp();
    }

    /// "Zoom to H band" (T-1): frequency range to the H markers and, if V markers are set,
    /// time range to the V markers. Returns `false` if there are no markers.
    pub fn zoom_to_selection(&mut self, sel: &Selection, sample_rate: f64) -> bool {
        let mut new = self.r;
        let mut any = false;
        if let Some((lo, hi)) = sel.freq
            && hi > lo
        {
            new.f_lo = lo;
            new.f_hi = hi;
            any = true;
        }
        if let Some((s, e)) = sel.time
            && e > s
            && sample_rate > 0.0
        {
            new.t0 = s as f64 / sample_rate;
            new.t1 = e as f64 / sample_rate;
            any = true;
        }
        if any {
            self.push_history();
            self.r = new;
            self.clamp();
        }
        any
    }

    /// "Zoom back": restore the previous range.
    pub fn back(&mut self) {
        if let Some(r) = self.history.pop() {
            self.r = r;
            self.clamp();
        }
    }

    /// "Zoom reset": the whole file and the full band (recorded in the history).
    pub fn reset(&mut self) {
        self.push_history();
        self.r = Range {
            t0: 0.0,
            t1: self.duration,
            f_lo: self.full_f.0,
            f_hi: self.full_f.1,
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vs() -> ViewState {
        ViewState::new(10.0, 8000.0, (0.0, 4000.0))
    }

    #[test]
    fn starts_full_and_pans_with_overscroll() {
        let mut v = vs();
        assert_eq!(
            v.r,
            Range {
                t0: 0.0,
                t1: 10.0,
                f_lo: 0.0,
                f_hi: 4000.0
            }
        );
        assert_eq!(v.freq_changed(), (false, false));
        v.zoom_time(10.0, 5.0);
        assert!((v.span_t() - 1.0).abs() < 1e-12);
        assert!((v.r.t0 - 4.5).abs() < 1e-12);
        v.pan_time(100.0);
        // At most a quarter of the view past the end.
        assert!((v.r.t1 - 10.25).abs() < 1e-12, "{:?}", v.r);
        v.pan_time(-100.0);
        assert!((v.r.t0 + 0.25).abs() < 1e-12);
        v.set_t0(3.0);
        assert_eq!((v.r.t0, v.r.t1), (3.0, 4.0));
    }

    #[test]
    fn zoom_limits_and_anchor() {
        let mut v = vs();
        v.zoom_time(1e9, 2.0);
        assert!((v.span_t() - 16.0 / 8000.0).abs() < 1e-12);
        assert!(v.r.t0 <= 2.0 && v.r.t1 >= 2.0);
        v.zoom_time(1e-9, 2.0);
        assert!((v.span_t() - 15.0).abs() < 1e-9);
        // Centred when wider than the file.
        assert!((v.r.t0 + 2.5).abs() < 1e-9);
        let mut v = vs();
        v.zoom_freq(4.0, 1000.0);
        assert!((v.r.f_hi - v.r.f_lo - 1000.0).abs() < 1e-9);
        assert!((v.r.f_lo - 750.0).abs() < 1e-9);
        assert_eq!(v.freq_changed(), (true, true));
        v.zoom_freq(0.001, 1000.0);
        assert_eq!((v.r.f_lo, v.r.f_hi), (0.0, 4000.0));
        v.zoom_time(f64::NAN, 1.0);
        v.zoom_time(0.0, 1.0);
        assert_eq!(v.span_t(), 10.0);
    }

    #[test]
    fn fmin_fmax_cannot_exceed_full_range() {
        let mut v = vs();
        v.set_freq(-500.0, 9000.0);
        assert_eq!((v.r.f_lo, v.r.f_hi), (0.0, 4000.0));
        v.set_freq(3000.0, 1000.0);
        assert_eq!((v.r.f_lo, v.r.f_hi), (1000.0, 3000.0));
        assert_eq!(v.freq_changed(), (true, true));
        v.back();
        assert_eq!((v.r.f_lo, v.r.f_hi), (0.0, 4000.0));
    }

    #[test]
    fn zoom_to_h_band_back_and_reset() {
        let mut v = vs();
        assert!(!v.zoom_to_selection(&Selection::default(), 8000.0));
        assert!(!v.can_go_back());
        let sel = Selection::default().with_freq(1500.0, 2100.0);
        assert!(v.zoom_to_selection(&sel, 8000.0));
        assert_eq!((v.r.f_lo, v.r.f_hi), (1500.0, 2100.0));
        assert_eq!((v.r.t0, v.r.t1), (0.0, 10.0));
        let sel = sel.with_time(8000, 24000);
        assert!(v.zoom_to_selection(&sel, 8000.0));
        assert_eq!((v.r.t0, v.r.t1), (1.0, 3.0));
        v.back();
        assert_eq!((v.r.t0, v.r.t1), (0.0, 10.0));
        assert_eq!((v.r.f_lo, v.r.f_hi), (1500.0, 2100.0));
        v.reset();
        assert_eq!(
            v.r,
            Range {
                t0: 0.0,
                t1: 10.0,
                f_lo: 0.0,
                f_hi: 4000.0
            }
        );
        v.back();
        assert_eq!((v.r.f_lo, v.r.f_hi), (1500.0, 2100.0));
        v.back();
        v.back();
        assert!(!v.can_go_back());
    }

    #[test]
    fn complex_range_and_tiny_signal() {
        let mut v = ViewState::new(0.0, 1000.0, (-500.0, 500.0));
        assert!(v.duration() > 0.0);
        v.set_freq(-100.0, 100.0);
        assert_eq!((v.r.f_lo, v.r.f_hi), (-100.0, 100.0));
        assert_eq!(v.full_freq(), (-500.0, 500.0));
    }
}
