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
    /// Largest time span set by [`ViewState::set_time_scale`] (a signal shorter than the
    /// window at SA's scale); 0 = none.
    fit_span: f64,
}

/// Fraction of the view that may be scrolled past either end of the file (the area without
/// data is drawn black, S-7).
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
            fit_span: 0.0,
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

    /// Largest time span: 1.5 × the duration, or the span of SA's scale for a signal shorter
    /// than the window ([`ViewState::set_time_scale`]).
    fn max_span_t(&self) -> f64 {
        (self.duration * MAX_SPAN).max(self.fit_span)
    }

    fn clamp(&mut self) {
        // Time: span limits, then position limits with overscroll.
        let span = self.span_t().clamp(self.min_span_t, self.max_span_t());
        let lo = -OVERSCROLL * span.min(self.duration);
        let hi = self.duration + OVERSCROLL * span.min(self.duration);
        let mut t0 = self.r.t0;
        if span > self.duration * MAX_SPAN * (1.0 + 1e-9) {
            // Only SA's scale gets here (a short signal at 1 FFT column per pixel): the signal
            // from the left edge, the rest of the window without data (S-7).
            t0 = 0.0;
        } else if span > hi - lo {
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
        let span = (self.span_t() / factor).clamp(self.min_span_t, self.max_span_t());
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

    /// SA's time scale (S-1, S-2): the window shows `span` seconds from `t0` — the caller
    /// passes `span = width · hop / sr` for one FFT column per pixel, so a larger Shear fits
    /// more signal into the window and a smaller one makes it wider than the window (the
    /// scroll bar moves through it). A signal shorter than the window is shown from its
    /// start, the rest without data. No zoom history.
    pub fn set_time_scale(&mut self, t0: f64, span: f64) {
        if !(t0.is_finite() && span.is_finite() && span > 0.0) {
            return;
        }
        self.fit_span = span.max(self.duration * MAX_SPAN);
        self.r.t0 = t0;
        self.r.t1 = t0 + span;
        self.clamp();
    }

    /// Set the visible range as it was saved (session restore, E-5) or taken over (U-4):
    /// clamped like any other change, no zoom history. A span wider than 1.5 × the duration
    /// can only come from SA's time scale of a short signal ([`ViewState::set_time_scale`]):
    /// it is kept as such (the same seconds per pixel, U-19), not squeezed to 1.5 × the
    /// duration.
    pub fn restore(&mut self, r: Range) {
        if [r.t0, r.t1, r.f_lo, r.f_hi].iter().all(|v| v.is_finite())
            && r.t1 > r.t0
            && r.f_hi > r.f_lo
        {
            let span = r.t1 - r.t0;
            if span > self.duration * MAX_SPAN {
                self.fit_span = self.fit_span.max(span);
            }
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

/// What a derived window (an operation's result) takes over from its source window's view
/// (U-4).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Inherit {
    /// Visible time span (s).
    pub time: Option<(f64, f64)>,
    /// Visible band (Hz).
    pub freq: Option<(f64, f64)>,
}

/// Operations whose result keeps the frequencies of the source (a filter, a copy, a
/// resample…): the result may keep the source's frequency zoom. Shifts, inversions,
/// detectors, correlations and the X^N family change the frequency axis.
pub fn op_keeps_frequencies(op_name: &str) -> bool {
    matches!(
        op_name,
        "filter"
            | "remove_band"
            | "remove_rect"
            | "limiter"
            | "derivative"
            | "copy"
            | "resample"
            | "lowpass"
            | "rrc"
            | "highpass"
    )
}

/// Operations whose result keeps the signal levels (a copy, filters, band keep / remove,
/// shifts, resampling, Correction of BR, I/Q ↔ Real): a fixed Top of the source window still applies to the
/// result (U-19). Detectors, X^N, the derivative, the limiter… change the levels: their
/// windows open with the automatic level.
pub fn op_keeps_levels(op_name: &str) -> bool {
    matches!(
        op_name,
        "copy"
            | "filter"
            | "remove_band"
            | "remove_rect"
            | "lowpass"
            | "rrc"
            | "highpass"
            | "remove_dc"
            | "shift"
            | "shift_down"
            | "shift_down_inv"
            | "invert"
            | "resample"
            | "shift_resample"
            | "correct_br"
            | "iq_to_real"
    )
}

/// U-4: the view a derived window opens with. `src` = the source's visible range,
/// `src_duration` / `src_full_f` its duration and band; `duration` / `full_f` those of the
/// result; `tol` = how close the durations must be (s, about a sample); `keeps_freqs` from
/// [`op_keeps_frequencies`].
///
/// * Same duration (also a resampled result: the same seconds) → the same time span, also
///   when the source shows its whole record (the result then shows its whole record too,
///   not SA's first page);
/// * the source's frequency zoom only when the operation keeps the frequencies, the source
///   is zoomed in frequency and the band lies inside the result's band.
pub fn inherit_view(
    src: &Range,
    src_duration: f64,
    src_full_f: (f64, f64),
    duration: f64,
    full_f: (f64, f64),
    tol: f64,
    keeps_freqs: bool,
) -> Inherit {
    let finite = [src.t0, src.t1, src.f_lo, src.f_hi, src_duration, duration]
        .iter()
        .all(|v| v.is_finite());
    if !finite || src.t1 <= src.t0 || src.f_hi <= src.f_lo {
        return Inherit::default();
    }
    let time = ((duration - src_duration).abs() <= tol.max(0.0)).then_some((src.t0, src.t1));
    let eps = (src_full_f.1 - src_full_f.0).abs() * 1e-9;
    let zoomed_f = (src.f_lo - src_full_f.0).abs() > eps || (src.f_hi - src_full_f.1).abs() > eps;
    let inside = src.f_lo >= full_f.0 - eps && src.f_hi <= full_f.1 + eps;
    let freq = (keeps_freqs && zoomed_f && inside).then_some((src.f_lo, src.f_hi));
    Inherit { time, freq }
}

impl ViewState {
    /// Open with the view a derived window takes over ([`inherit_view`], U-4): clamped as
    /// any change, no zoom history. Returns `true` if the time span was set (it then wins
    /// over SA's time scale).
    pub fn apply_inherit(&mut self, inh: &Inherit) -> bool {
        let mut r = self.r;
        if let Some((t0, t1)) = inh.time {
            r.t0 = t0;
            r.t1 = t1;
        }
        if let Some((lo, hi)) = inh.freq {
            r.f_lo = lo;
            r.f_hi = hi;
        }
        if inh.time.is_some() || inh.freq.is_some() {
            self.restore(r);
        }
        inh.time.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// U-4: the same time span for a result of the same duration (also resampled), the
    /// frequency zoom only when the operation keeps the frequencies.
    #[test]
    fn derived_window_view() {
        let src = Range {
            t0: 2.0,
            t1: 3.0,
            f_lo: 1000.0,
            f_hi: 1500.0,
        };
        let full = (0.0, 4000.0);
        // A filter: same duration, same band.
        let i = inherit_view(&src, 10.0, full, 10.0, full, 1e-3, true);
        assert_eq!(i.time, Some((2.0, 3.0)));
        assert_eq!(i.freq, Some((1000.0, 1500.0)));
        // A resample to 16 kHz: the same seconds, the band still inside the new one.
        let i = inherit_view(&src, 10.0, full, 10.0 + 4e-5, (0.0, 8000.0), 1.25e-4, true);
        assert_eq!(i.time, Some((2.0, 3.0)));
        assert_eq!(i.freq, Some((1000.0, 1500.0)));
        // Resampled down below the zoomed band: no frequency zoom.
        let i = inherit_view(&src, 10.0, full, 10.0, (0.0, 1200.0), 1e-3, true);
        assert_eq!((i.time, i.freq), (Some((2.0, 3.0)), None));
        // A shift: time kept, the frequency zoom not.
        assert!(!op_keeps_frequencies("shift"));
        let i = inherit_view(&src, 10.0, full, 10.0, full, 1e-3, false);
        assert_eq!((i.time, i.freq), (Some((2.0, 3.0)), None));
        // A copy of the V fragment (another duration): no time span.
        let i = inherit_view(&src, 10.0, full, 1.0, full, 1e-3, true);
        assert_eq!((i.time, i.freq), (None, Some((1000.0, 1500.0))));
        // The source shows its whole record and band: the result shows its whole record
        // too (not SA's first page); no frequency zoom to take over.
        let whole = Range {
            t0: 0.0,
            t1: 10.0,
            f_lo: 0.0,
            f_hi: 4000.0,
        };
        assert_eq!(
            inherit_view(&whole, 10.0, full, 10.0, full, 1e-3, true),
            Inherit {
                time: Some((0.0, 10.0)),
                freq: None
            }
        );
        // Whole record of another duration: nothing.
        assert_eq!(
            inherit_view(&whole, 10.0, full, 4.0, full, 1e-3, true),
            Inherit::default()
        );
        // Nonsense in, nothing out.
        let bad = Range {
            t0: f64::NAN,
            ..src
        };
        assert_eq!(
            inherit_view(&bad, 10.0, full, 10.0, full, 1e-3, true),
            Inherit::default()
        );
        // Applied without history; the time span is reported.
        let mut v = ViewState::new(10.0, 8000.0, full);
        assert!(v.apply_inherit(&Inherit {
            time: Some((2.0, 3.0)),
            freq: Some((1000.0, 1500.0)),
        }));
        assert_eq!(v.r, src);
        assert!(!v.can_go_back());
        assert!(!v.apply_inherit(&Inherit::default()));
        assert!(op_keeps_frequencies("filter") && op_keeps_frequencies("resample"));
        // U-19: the levels.
        assert!(op_keeps_levels("copy") && op_keeps_levels("shift_resample"));
        assert!(
            op_keeps_levels("correct_br"),
            "Correction of BR: a resample"
        );
        assert!(!op_keeps_levels("envelope") && !op_keeps_levels("derivative"));
        assert!(!op_keeps_levels("limiter") && !op_keeps_levels("phase_detector"));
    }

    /// U-19: a restored or inherited span wider than 1.5 × the duration (SA's time scale of a
    /// short signal) is kept in a fresh view — the same seconds per pixel — not squeezed.
    #[test]
    fn wide_span_survives_restore_and_inherit() {
        let full = (0.0, 4000.0);
        // A 0.35 s burst shown at 0.016 s/px over 600 px: 9.6 s.
        let wide = Range {
            t0: 0.0,
            t1: 9.6,
            f_lo: 0.0,
            f_hi: 4000.0,
        };
        let mut v = ViewState::new(0.35, 8000.0, full);
        v.restore(wide);
        assert_eq!((v.r.t0, v.r.t1), (0.0, 9.6));
        // Inherited by a result of the same duration.
        let mut w = ViewState::new(0.35, 8000.0, full);
        let inh = inherit_view(&wide, 0.35, full, 0.35, full, 1e-3, true);
        assert!(w.apply_inherit(&inh));
        assert_eq!((w.r.t0, w.r.t1), (0.0, 9.6));
        // Still a limit: a wider zoom-out stops there; a normal span is clamped as before.
        w.zoom_time(0.5, 0.0);
        assert!(w.span_t() <= 9.6 + 1e-9, "{}", w.span_t());
        let mut n = ViewState::new(10.0, 8000.0, full);
        n.restore(Range {
            t0: 0.0,
            t1: 14.0,
            ..wide
        });
        // (≤ 1.5 × the duration: centred as before.)
        assert_eq!((n.r.t0, n.r.t1), (-1.5, 12.5));
        // A wide span scrolled off (t0 > 0) is shown from the start, as SA's scale does.
        let mut o = ViewState::new(0.35, 8000.0, full);
        o.restore(Range {
            t0: 0.2,
            t1: 9.8,
            ..wide
        });
        assert_eq!(o.r.t0, 0.0);
        assert!((o.r.t1 - 9.6).abs() < 1e-9, "{}", o.r.t1);
    }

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

    /// SA's scale: the span follows the hop (one FFT column per pixel), keeps the left edge,
    /// scrolls within the file; a signal shorter than the window starts at the left edge.
    #[test]
    fn time_scale_of_size_and_shear() {
        let mut v = vs(); // 10 s at 8 kHz
        // 1000 px, hop 1024 → 1000 · 1024 / 8000 = 128 s > 10 s: the whole signal from the
        // left edge, the rest of the window without data.
        v.set_time_scale(0.0, 1000.0 * 1024.0 / 8000.0);
        assert_eq!((v.r.t0, v.r.t1), (0.0, 128.0));
        // Panning cannot move it; zooming in works again.
        v.pan_time(5.0);
        assert_eq!(v.r.t0, 0.0);
        // hop 16 → 2 s: the signal is wider than the window, the scroll bar moves.
        v.set_time_scale(3.0, 1000.0 * 16.0 / 8000.0);
        assert_eq!((v.r.t0, v.r.t1), (3.0, 5.0));
        v.set_t0(8.5);
        assert_eq!((v.r.t0, v.r.t1), (8.5, 10.5));
        // Keeping the left edge is clamped like any pan (at most 1/4 window past the end).
        v.set_time_scale(9.9, 2.0);
        assert!((v.r.t1 - 10.5).abs() < 1e-12, "{:?}", v.r);
        // Cmd+wheel zoom keeps working.
        v.zoom_time(2.0, v.r.t0);
        assert!((v.span_t() - 1.0).abs() < 1e-12);
        v.set_time_scale(f64::NAN, 1.0);
        v.set_time_scale(0.0, 0.0);
        assert!((v.span_t() - 1.0).abs() < 1e-12);
    }
}
