//! Formatting for the sonogram info fields A–G (M-2), the cursor readout (M-3) and axis labels.

use crate::Selection;

/// Format a time in seconds as `MM:SS.mmm.uuu` (minutes, seconds, milliseconds, microseconds),
/// the SA info-field format. Rounded to the nearest microsecond; minutes grow past two digits
/// for long recordings; negative values get a leading `-`.
///
/// ```
/// assert_eq!(sa_core::format::format_mmss(61.234_567), "01:01.234.567");
/// ```
pub fn format_mmss(seconds: f64) -> String {
    if !seconds.is_finite() {
        return "--:--.---.---".into();
    }
    let us_total = (seconds.abs() * 1e6).round() as u64;
    // Sign after rounding: a tiny negative value that rounds to zero prints without "-".
    let neg = seconds < 0.0 && us_total > 0;
    let us = us_total % 1000;
    let ms = (us_total / 1000) % 1000;
    let s = (us_total / 1_000_000) % 60;
    let m = us_total / 60_000_000;
    format!(
        "{}{m:02}:{s:02}.{ms:03}.{us:03}",
        if neg { "-" } else { "" }
    )
}

/// Format a frequency with auto-selected units (Hz, kHz, MHz, GHz) and `decimals` digits after
/// the point *in Hz resolution terms*: the value keeps at least that absolute precision.
///
/// ```
/// use sa_core::format::format_freq;
/// assert_eq!(format_freq(1800.0, 2), "1.80000 kHz");
/// assert_eq!(format_freq(12.5, 1), "12.5 Hz");
/// ```
pub fn format_freq(hz: f64, decimals: usize) -> String {
    if !hz.is_finite() {
        return "-".into();
    }
    let a = hz.abs();
    let (scale, unit, extra) = if a >= 1e9 {
        (1e9, "GHz", 9)
    } else if a >= 1e6 {
        (1e6, "MHz", 6)
    } else if a >= 1e3 {
        (1e3, "kHz", 3)
    } else {
        (1.0, "Hz", 0)
    };
    format!("{:.*} {unit}", decimals + extra, hz / scale)
}

/// Format a frequency in Hz with fixed decimals (info fields A, B, C, E): `"1800.00 Hz"`.
pub fn format_hz(hz: f64, decimals: usize) -> String {
    if hz.is_finite() {
        format!("{hz:.decimals$} Hz")
    } else {
        "-".into()
    }
}

/// The seven SA info fields (M-2). `None` where the needed markers are not set.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct InfoFields {
    /// A: lower H-marker frequency.
    pub a: Option<String>,
    /// B: upper H-marker frequency.
    pub b: Option<String>,
    /// C: |B − A| (bandwidth).
    pub c: Option<String>,
    /// D: Δt between the V markers, `MM:SS.mmm.uuu`.
    pub d: Option<String>,
    /// E: "speed" 1/Δt in Hz.
    pub e: Option<String>,
    /// F: absolute time of the left V marker.
    pub f: Option<String>,
    /// G: absolute time of the right V marker.
    pub g: Option<String>,
}

impl InfoFields {
    /// Compute the fields from a selection of a signal sampled at `sample_rate`.
    pub fn from_selection(sel: &Selection, sample_rate: f64) -> InfoFields {
        let mut out = InfoFields::default();
        if let Some((lo, hi)) = sel.freq {
            out.a = Some(format_hz(lo, 2));
            out.b = Some(format_hz(hi, 2));
            out.c = Some(format_hz((hi - lo).abs(), 2));
        }
        if let Some((s, e)) = sel.time
            && sample_rate > 0.0
        {
            let t0 = s as f64 / sample_rate;
            let t1 = e as f64 / sample_rate;
            let dt = (t1 - t0).abs();
            out.d = Some(format_mmss(dt));
            out.e = Some(if dt > 0.0 {
                format_hz(1.0 / dt, 4)
            } else {
                "-".into()
            });
            out.f = Some(format_mmss(t0.min(t1)));
            out.g = Some(format_mmss(t0.max(t1)));
        }
        out
    }

    /// `(label, value)` pairs in display order A..G, with `"-"` for unset fields.
    pub fn rows(&self) -> [(&'static str, &str); 7] {
        fn v(o: &Option<String>) -> &str {
            o.as_deref().unwrap_or("-")
        }
        [
            ("A", v(&self.a)),
            ("B", v(&self.b)),
            ("C", v(&self.c)),
            ("D", v(&self.d)),
            ("E", v(&self.e)),
            ("F", v(&self.f)),
            ("G", v(&self.g)),
        ]
    }
}

/// "Nice" axis tick positions (steps of 1, 2 or 5 × 10^k) inside `[lo, hi]`, aiming for about
/// `target` ticks. Returns the ticks and the step.
pub fn nice_ticks(lo: f64, hi: f64, target: usize) -> (Vec<f64>, f64) {
    let (lo, hi) = (lo.min(hi), lo.max(hi));
    let span = hi - lo;
    if !(span.is_finite() && span > 0.0) || target == 0 {
        return (Vec::new(), 0.0);
    }
    let raw = span / target as f64;
    let mag = 10f64.powf(raw.log10().floor());
    let norm = raw / mag;
    let step = mag
        * if norm < 1.5 {
            1.0
        } else if norm < 3.5 {
            2.0
        } else if norm < 7.5 {
            5.0
        } else {
            10.0
        };
    let first = (lo / step).ceil() as i64;
    let last = (hi / step).floor() as i64;
    let ticks = (first..=last)
        .map(|i| {
            let v = i as f64 * step;
            if v.abs() < step * 1e-9 { 0.0 } else { v }
        })
        .collect();
    (ticks, step)
}

/// Time-axis ticks (seconds): like [`nice_ticks`], but steps of 5 s and more snap to
/// clock-friendly values (5, 10, 15, 20, 30 s, 1, 2, 5, 10, 15, 20, 30 min, 1 h, ...).
pub fn time_ticks(lo: f64, hi: f64, target: usize) -> (Vec<f64>, f64) {
    let (lo, hi) = (lo.min(hi), lo.max(hi));
    let span = hi - lo;
    if !(span.is_finite() && span > 0.0) || target == 0 {
        return (Vec::new(), 0.0);
    }
    let raw = span / target as f64;
    if raw < 4.0 {
        return nice_ticks(lo, hi, target);
    }
    const STEPS: [f64; 13] = [
        5.0, 10.0, 15.0, 20.0, 30.0, 60.0, 120.0, 300.0, 600.0, 900.0, 1200.0, 1800.0, 3600.0,
    ];
    let step = STEPS
        .iter()
        .copied()
        .find(|&s| s >= raw * 0.75)
        .unwrap_or_else(|| (raw / 3600.0).ceil() * 3600.0);
    let first = (lo / step).ceil() as i64;
    let last = (hi / step).floor() as i64;
    ((first..=last).map(|i| i as f64 * step).collect(), step)
}

/// Number of decimals needed to show values on a grid of `step` in units of `unit`: the
/// fewest that show the step itself (never fewer than its first significant digit, so a grid
/// finer than 1e-6 does not round to 0 decimals) and keep every grid value exact; at most 15.
fn decimals_for(step: f64, unit: f64) -> usize {
    let s = (step / unit).abs();
    if !(s.is_finite() && s > 0.0) {
        return 0;
    }
    // First decimal that shows the step at all (s = 2e-7 → 7).
    let first = (-s.log10() - 1e-6).ceil().max(0.0) as usize;
    (first..=15)
        .find(|&d| {
            let v = s * 10f64.powi(d as i32);
            v.round() >= 1.0 && (v - v.round()).abs() < 1e-6 * v.max(1.0)
        })
        .unwrap_or(first.min(15))
}

/// Frequency axis label for a tick at `hz` on a grid of `step` Hz; units chosen from the
/// visible span `span_hz` so all labels on an axis share the same unit.
pub fn freq_tick_label(hz: f64, step: f64, span_hz: f64) -> String {
    let m = span_hz.abs().max(hz.abs());
    let (unit, name) = if m >= 1e9 {
        (1e9, "GHz")
    } else if m >= 1e6 {
        (1e6, "MHz")
    } else if m >= 1e4 {
        (1e3, "kHz")
    } else {
        (1.0, "Hz")
    };
    format!("{:.*} {name}", decimals_for(step, unit), hz / unit)
}

/// Time axis label (seconds) for a tick at `t` on a grid of `step` seconds; `axis_max` is the
/// largest |tick| of the axis, so one axis has one notation: `"12.5 s"` when every tick is
/// below a minute, else m:ss for all of them (`"0:55"`, `"1:00"`, `"1:02.5"`).
pub fn time_tick_label(t: f64, step: f64, axis_max: f64) -> String {
    let d = decimals_for(step, 1.0);
    if t.abs().max(axis_max.abs()) < 60.0 {
        format!("{t:.d$} s")
    } else {
        // Round to the label precision first so 119.9999 → "2:00.0", never "1:60.0".
        let scale = 10f64.powi(d as i32);
        let a = (t.abs() * scale).round() / scale;
        let neg = t < 0.0 && a > 0.0;
        let m = (a / 60.0 + 1e-12).floor();
        let s = (a - m * 60.0).max(0.0);
        let width = if d > 0 { d + 3 } else { 2 };
        format!("{}{m:.0}:{s:0width$.d$}", if neg { "-" } else { "" })
    }
}

/// Value axis label (amplitude, correlation, milliseconds of lag…) for a tick at `v` on a grid
/// of `step`; `max_abs` is the largest |value| of the axis (its visible range), so every label of
/// an axis has the same form. Fixed notation with as many decimals as the step needs (`"0.25"`,
/// `"-1.5"`, `"0.10000002"`) while the axis stays below 1e7, the step is at least 1e-12 and
/// the fixed form is short (at most 9 characters, or not longer than the other form);
/// otherwise one power of ten for the whole axis (`"1.0e-9"`, `"-3e7"`). Never `"-0"`.
pub fn value_tick_label(v: f64, step: f64, max_abs: f64) -> String {
    if !v.is_finite() {
        return "-".into();
    }
    let step = if step.is_finite() { step.abs() } else { 0.0 };
    let max_abs = if max_abs.is_finite() {
        max_abs.abs()
    } else {
        0.0
    }
    .max(v.abs());
    let fixed = |x: f64| {
        let d = decimals_for(step, 1.0);
        format!("{x:.d$}")
    };
    // One exponent per axis, from its largest value (rounded to the grid, so the mantissa
    // never reads "10.0").
    let sci = |x: f64| {
        let mut e = max_abs.max(step).log10().floor();
        let mut d = decimals_for(step, 10f64.powf(e));
        let top = (max_abs / step).round() * step;
        if format!("{:.d$}", top / 10f64.powf(e)).starts_with("10") {
            e += 1.0;
            d = decimals_for(step, 10f64.powf(e));
        }
        format!("{:.d$}e{}", x / 10f64.powf(e), e as i32)
    };
    // The notation of the axis: fixed while it is short (at most 9 characters for the
    // largest value) or not longer than the power-of-ten form, e.g. a ±1e-9 axis reads
    // "1.0e-9", not "0.0000000010".
    let use_fixed = step == 0.0
        || (step >= 1e-12 && max_abs < 1e7 && {
            let f = fixed(max_abs).len();
            f <= 9 || f <= sci(max_abs).len()
        });
    let s = if use_fixed { fixed(v) } else { sci(v) };
    match s.strip_prefix('-') {
        Some(rest) if rest.chars().all(|c| matches!(c, '0' | '.')) => rest.to_string(),
        Some(rest)
            if rest
                .split('e')
                .next()
                .is_some_and(|m| m.chars().all(|c| matches!(c, '0' | '.'))) =>
        {
            rest.to_string()
        }
        _ => s,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mmss() {
        assert_eq!(format_mmss(0.0), "00:00.000.000");
        assert_eq!(format_mmss(0.000_001), "00:00.000.001");
        assert_eq!(format_mmss(1.5), "00:01.500.000");
        assert_eq!(format_mmss(59.999_999_6), "01:00.000.000"); // rounding carries
        assert_eq!(format_mmss(3725.25), "62:05.250.000");
        assert_eq!(format_mmss(-0.25), "-00:00.250.000");
        assert_eq!(format_mmss(f64::NAN), "--:--.---.---");
    }

    #[test]
    fn freq_formats() {
        assert_eq!(format_freq(999.0, 1), "999.0 Hz");
        assert_eq!(format_freq(-2500.0, 0), "-2.500 kHz");
        assert_eq!(format_freq(14_123_456.0, 0), "14.123456 MHz");
        assert_eq!(format_freq(2.4e9, 0), "2.400000000 GHz");
        assert_eq!(format_hz(1800.0, 2), "1800.00 Hz");
        assert_eq!(format_hz(f64::INFINITY, 2), "-");
    }

    #[test]
    fn info_fields_a_to_g() {
        let sr = 8000.0;
        let sel = Selection::default()
            .with_time(8000, 8000 + 2400)
            .with_freq(1500.0, 2100.0);
        let f = InfoFields::from_selection(&sel, sr);
        assert_eq!(f.a.as_deref(), Some("1500.00 Hz"));
        assert_eq!(f.b.as_deref(), Some("2100.00 Hz"));
        assert_eq!(f.c.as_deref(), Some("600.00 Hz"));
        assert_eq!(f.d.as_deref(), Some("00:00.300.000"));
        assert_eq!(f.e.as_deref(), Some("3.3333 Hz"));
        assert_eq!(f.f.as_deref(), Some("00:01.000.000"));
        assert_eq!(f.g.as_deref(), Some("00:01.300.000"));
        assert_eq!(f.rows()[4], ("E", "3.3333 Hz"));

        // One symbol of 1200 Bd at 9600 Hz → E = 1200 Hz.
        let sel = Selection::default().with_time(0, 8);
        let f = InfoFields::from_selection(&sel, 9600.0);
        assert_eq!(f.e.as_deref(), Some("1200.0000 Hz"));
        assert_eq!(f.a, None);
        assert_eq!(f.rows()[0], ("A", "-"));

        // Zero-length V selection: Δt 0, E undefined.
        let sel = Selection::default().with_time(5, 5);
        let f = InfoFields::from_selection(&sel, 1000.0);
        assert_eq!(f.d.as_deref(), Some("00:00.000.000"));
        assert_eq!(f.e.as_deref(), Some("-"));
        assert_eq!(
            InfoFields::from_selection(&Selection::default(), 1000.0),
            InfoFields::default()
        );
    }

    #[test]
    fn ticks() {
        let (t, step) = nice_ticks(0.0, 4000.0, 8);
        assert_eq!(step, 500.0);
        assert_eq!(t.first(), Some(&0.0));
        assert_eq!(t.last(), Some(&4000.0));
        let (t, step) = nice_ticks(0.13, 0.91, 4);
        assert_eq!(step, 0.2);
        assert_eq!(t.len(), 4);
        assert!((t[0] - 0.2).abs() < 1e-12);
        let (t, _) = nice_ticks(-1000.0, 1000.0, 4);
        assert!(t.contains(&0.0));
        assert!(nice_ticks(1.0, 1.0, 5).0.is_empty());
        assert!(nice_ticks(0.0, f64::NAN, 5).0.is_empty());
    }

    #[test]
    fn clock_friendly_time_ticks() {
        let (t, step) = time_ticks(0.0, 600.0, 12);
        assert_eq!(step, 60.0);
        assert_eq!(t.len(), 11);
        let (_, step) = time_ticks(0.0, 10.0, 20);
        assert_eq!(step, 0.5);
        let (_, step) = time_ticks(0.0, 100.0, 10);
        assert_eq!(step, 10.0);
        assert!(time_ticks(1.0, 1.0, 3).0.is_empty());
    }

    #[test]
    fn tick_labels() {
        assert_eq!(freq_tick_label(1500.0, 500.0, 4000.0), "1500 Hz");
        assert_eq!(freq_tick_label(12_500.0, 2500.0, 24_000.0), "12.5 kHz");
        assert_eq!(freq_tick_label(-200_000.0, 100_000.0, 1.2e6), "-0.2 MHz");
        assert_eq!(time_tick_label(2.5, 0.5, 4.0), "2.5 s");
        assert_eq!(time_tick_label(10.0, 5.0, 10.0), "10 s");
        assert_eq!(time_tick_label(62.5, 0.5, 62.5), "1:02.5");
        assert_eq!(time_tick_label(120.0, 30.0, 120.0), "2:00");
        // One notation per axis: an axis reaching a minute is m:ss throughout.
        assert_eq!(time_tick_label(55.0, 5.0, 65.0), "0:55");
        assert_eq!(time_tick_label(-5.0, 5.0, 60.0), "-0:05");
        assert_eq!(time_tick_label(55.0, 5.0, 55.0), "55 s");
    }

    /// Parse a tick label of this module back to its value (tests).
    fn parse_label(l: &str) -> f64 {
        if let Some((n, u)) = l.rsplit_once(' ') {
            let k = match u {
                "s" | "Hz" => 1.0,
                "ms" => 1e-3,
                "kHz" => 1e3,
                "MHz" => 1e6,
                "GHz" => 1e9,
                _ => panic!("unit {u}"),
            };
            return n.parse::<f64>().unwrap() * k;
        }
        if let Some((m, sec)) = l.split_once(':') {
            let neg = m.starts_with('-');
            let v = m.trim_start_matches('-').parse::<f64>().unwrap() * 60.0
                + sec.parse::<f64>().unwrap();
            return if neg { -v } else { v };
        }
        l.parse().unwrap()
    }

    /// Every label of the grid of `lo..hi` is distinct from its neighbours and parses back
    /// within half a step.
    fn check_grid(lo: f64, hi: f64, label: &dyn Fn(f64, f64) -> String) {
        let (t, step) = nice_ticks(lo, hi, 6);
        assert!(t.len() >= 2, "{lo} {hi}");
        let l: Vec<String> = t.iter().map(|&v| label(v, step)).collect();
        assert!(l.windows(2).all(|w| w[0] != w[1]), "{lo}..{hi}: {l:?}");
        for (v, s) in t.iter().zip(&l) {
            let back = parse_label(s);
            assert!(
                (back - v).abs() <= step / 2.0,
                "{lo}..{hi}: {s} vs {v} (step {step})"
            );
        }
    }

    /// Fine grids keep enough decimals (a 2 MHz / 10 MHz recording zoomed to 64 points per
    /// sample: steps of 1e-7 … 1e-9 s), and value axes use one form per axis.
    #[test]
    fn fine_grids_are_distinct_and_exact() {
        for (lo, hi) in [
            (0.050_000_1, 0.050_000_7),
            (1.000_000_001, 1.000_000_007),
            (12.000_000_01, 12.000_000_05),
        ] {
            check_grid(lo, hi, &|v, st| time_tick_label(v, st, hi));
        }
        check_grid(1_000_000.000_1, 1_000_000.000_7, &|v, st| {
            freq_tick_label(v, st, 1e6)
        });
        let max = |lo: f64, hi: f64| lo.abs().max(hi.abs());
        for (lo, hi) in [
            (0.1 - 1.1e-7, 0.1 + 1.1e-7),
            (0.999_98, 1.000_02),
            (-1e-9, 1e-9),
            (2e-13, 9e-13),
            (-3e7, 5e7),
            (0.25, 0.75),
            (-1.0, 1.0),
        ] {
            let m = max(lo, hi);
            check_grid(lo, hi, &|v, st| value_tick_label(v, st, m));
        }
        // One exponent per axis, never a "10.0" mantissa.
        let (t, st) = nice_ticks(2e-13, 9.99e-13, 6);
        let l: Vec<String> = t
            .iter()
            .map(|&v| value_tick_label(v, st, 9.99e-13))
            .collect();
        let exps: Vec<&str> = l.iter().map(|s| s.split('e').nth(1).unwrap()).collect();
        assert!(exps.windows(2).all(|w| w[0] == w[1]), "{l:?}");
        assert!(l.iter().all(|s| !s.starts_with("10")), "{l:?}");
    }

    #[test]
    fn value_tick_labels() {
        assert_eq!(value_tick_label(0.25, 0.05, 1.0), "0.25");
        assert_eq!(value_tick_label(-1.5, 0.5, 2.0), "-1.5");
        assert_eq!(value_tick_label(200.0, 100.0, 500.0), "200");
        assert_eq!(value_tick_label(-0.0, 0.1, 1.0), "0.0");
        assert_eq!(value_tick_label(-1e-12, 0.1, 1.0), "0.0");
        assert_eq!(value_tick_label(2.5e-6, 5e-7, 3e-6), "0.0000025");
        assert_eq!(value_tick_label(0.1, 2e-8, 0.1), "0.10000000");
        // A ±1e-9 axis: the short power-of-ten form (the fixed one would not fit the scale).
        let (t, st) = nice_ticks(-1e-9, 1e-9, 6);
        let l: Vec<String> = t.iter().map(|&v| value_tick_label(v, st, 1e-9)).collect();
        assert!(
            l.iter().all(|s| s.len() <= 9 && s.ends_with("e-9")),
            "{l:?}"
        );
        assert_eq!(value_tick_label(-1e-9, 5e-10, 1e-9), "-1.0e-9");
        assert_eq!(value_tick_label(2.5e-13, 5e-14, 9e-13), "2.5e-13");
        assert_eq!(value_tick_label(0.0, 5e-14, 9e-13), "0.0e-13");
        assert_eq!(value_tick_label(-3e7, 1e7, 5e7), "-3e7");
        assert_eq!(value_tick_label(f64::NAN, 1.0, 1.0), "-");
        // Every label of a grid differs from its neighbours.
        let (t, step) = nice_ticks(-0.0013, 0.0021, 6);
        let l: Vec<String> = t
            .iter()
            .map(|&v| value_tick_label(v, step, 0.0021))
            .collect();
        assert!(l.windows(2).all(|w| w[0] != w[1]), "{l:?}");
    }
}
