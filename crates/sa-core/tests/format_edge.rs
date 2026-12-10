//! M-2 info fields A–G, `MM:SS.mmm.uuu` times and axis labels: edge cases.
#![allow(clippy::inconsistent_digit_grouping)]

use sa_core::Selection;
use sa_core::format::{
    InfoFields, format_freq, format_hz, format_mmss, freq_tick_label, nice_ticks, time_tick_label,
    time_ticks,
};

#[test]
fn mmss_edge_cases() {
    assert_eq!(format_mmss(0.0), "00:00.000.000");
    assert_eq!(format_mmss(-0.0), "00:00.000.000");
    assert_eq!(format_mmss(0.000_000_4), "00:00.000.000");
    assert_eq!(format_mmss(0.000_000_5), "00:00.000.001");
    // Carries at every position.
    assert_eq!(format_mmss(0.000_999_6), "00:00.001.000");
    assert_eq!(format_mmss(0.999_999_6), "00:01.000.000");
    assert_eq!(format_mmss(59.999_999_6), "01:00.000.000");
    assert_eq!(format_mmss(3599.999_999_6), "60:00.000.000");
    // > 1 h: minutes keep growing.
    assert_eq!(format_mmss(3600.0), "60:00.000.000");
    assert_eq!(format_mmss(86_400.0 + 0.5), "1440:00.500.000");
    // Exact microseconds at long durations (f64 is precise enough for days of signal).
    assert_eq!(format_mmss(10.0 * 3600.0 + 1.000_001), "600:01.000.001");
    // Sample-exact: 1 sample at 48 kHz = 20.833 µs.
    assert_eq!(format_mmss(1.0 / 48_000.0), "00:00.000.021");
    // Non-finite and absurd values do not panic.
    assert_eq!(format_mmss(f64::INFINITY), "--:--.---.---");
    assert_eq!(format_mmss(f64::NEG_INFINITY), "--:--.---.---");
    let _ = format_mmss(1e300);
    let _ = format_mmss(-1e300);
}

#[test]
fn mmss_negative_values() {
    assert_eq!(format_mmss(-0.25), "-00:00.250.000");
    assert_eq!(format_mmss(-61.5), "-01:01.500.000");
    // A tiny negative value that rounds to zero must not print "-00:00.000.000".
    assert_eq!(format_mmss(-1e-9), "00:00.000.000");
}

#[test]
fn info_fields_edge_cases() {
    // Δt = 0 at a large position: E is "-", never "inf"/"NaN".
    let sel = Selection::default().with_time(1_000_000, 1_000_000);
    let f = InfoFields::from_selection(&sel, 48_000.0);
    assert_eq!(f.d.as_deref(), Some("00:00.000.000"));
    assert_eq!(f.e.as_deref(), Some("-"));
    assert_eq!(f.f, f.g);
    for (_, v) in f.rows() {
        assert!(!v.contains("inf") && !v.contains("NaN"), "{v}");
    }
    // One sample at 100 MHz: E = 100 MHz in Hz with 4 decimals.
    let sel = Selection::default().with_time(0, 1);
    let f = InfoFields::from_selection(&sel, 100e6);
    assert_eq!(f.d.as_deref(), Some("00:00.000.000"));
    assert_eq!(f.e.as_deref(), Some("100000000.0000 Hz"));
    // Fractional SR, Br = 1/Δt exact: 2400 Bd symbol at 9600.5 Hz SR → 4.000208 samples...
    // use an integer number of samples: 9600 Hz, 4 samples → 2400 Hz.
    let sel = Selection::default().with_time(100, 104);
    assert_eq!(
        InfoFields::from_selection(&sel, 9600.0).e.as_deref(),
        Some("2400.0000 Hz")
    );
    // Markers given in reverse order.
    let sel = Selection {
        time: Some((500, 100)),
        freq: Some((2000.0, 1000.0)),
    };
    let f = InfoFields::from_selection(&sel, 1000.0);
    assert_eq!(f.c.as_deref(), Some("1000.00 Hz"));
    assert_eq!(f.f.as_deref(), Some("00:00.100.000"));
    assert_eq!(f.g.as_deref(), Some("00:00.500.000"));
    assert_eq!(f.d.as_deref(), Some("00:00.400.000"));
    assert_eq!(f.e.as_deref(), Some("2.5000 Hz"));
    // Negative frequencies (complex signals) and zero-width H band.
    let sel = Selection::default().with_freq(-1500.0, -1500.0);
    let f = InfoFields::from_selection(&sel, 8000.0);
    assert_eq!(f.a.as_deref(), Some("-1500.00 Hz"));
    assert_eq!(f.c.as_deref(), Some("0.00 Hz"));
    // Invalid sample rate: no time fields, no panic.
    let sel = Selection::default().with_time(0, 100);
    for sr in [0.0, -1.0, f64::NAN] {
        let f = InfoFields::from_selection(&sel, sr);
        assert_eq!(f.d, None, "sr {sr}");
        assert_eq!(f.e, None);
    }
    // Non-finite H markers render as "-".
    let sel = Selection::default().with_freq(f64::NAN, 1.0);
    let f = InfoFields::from_selection(&sel, 8000.0);
    for (_, v) in f.rows() {
        assert!(!v.contains("NaN"), "{v}");
    }
}

#[test]
fn freq_formatting() {
    assert_eq!(format_freq(0.0, 2), "0.00 Hz");
    assert_eq!(format_freq(999.999, 2), "1000.00 Hz");
    assert_eq!(format_freq(1000.0, 0), "1.000 kHz");
    assert_eq!(format_freq(-1e6, 1), "-1.0000000 MHz");
    assert_eq!(format_freq(f64::NAN, 2), "-");
    assert_eq!(format_hz(1800.004, 2), "1800.00 Hz");
    // Resolution is kept in Hz terms across units.
    assert_eq!(format_freq(14_123_456.78, 2), "14.12345678 MHz");
}

#[test]
fn ticks_are_sane_over_many_ranges() {
    let mut s = 12345u64;
    let mut rnd = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    for _ in 0..2000 {
        let lo = (rnd() - 0.5) * 10f64.powf(rnd() * 16.0 - 4.0);
        let span = 10f64.powf(rnd() * 14.0 - 6.0);
        // Realistic precision: span ≥ 1e-9 of the position (zoom limits guarantee far more).
        if span < lo.abs() * 1e-9 {
            continue;
        }
        let hi = lo + span;
        let target = 2 + (rnd() * 15.0) as usize;
        let (t, step) = nice_ticks(lo, hi, target);
        if hi > lo {
            assert!(step > 0.0);
            assert!(
                t.len() <= 3 * target + 2,
                "{lo} {hi} {target}: {} ticks",
                t.len()
            );
            assert!(
                t.iter()
                    .all(|&v| v >= lo - step * 1e-9 && v <= hi + step * 1e-9)
            );
            assert!(
                t.windows(2).all(|w| w[1] > w[0]),
                "{lo} {hi} {target}: {t:?}"
            );
        }
        let (tt, st) = time_ticks(lo.abs(), lo.abs() + span, target);
        if span > 0.0 && lo.abs() + span > lo.abs() {
            assert!(st > 0.0);
            assert!(
                tt.len() <= 3 * target + 2,
                "time ticks {} for {target}",
                tt.len()
            );
        }
    }
}

#[test]
fn time_tick_labels_never_show_60_seconds() {
    // Labels at every tick of typical grids up to 2 h must never read "x:60" (carry bug).
    for step in [
        0.001, 0.01, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 30.0, 60.0,
    ] {
        let count = (7200.0 / step) as i64;
        for i in (0..=count).step_by(if step < 0.1 { 997 } else { 1 }) {
            let t = i as f64 * step;
            let l = time_tick_label(t, step, t);
            assert!(!l.contains(":60"), "t {t} step {step}: {l}");
        }
    }
}

/// Off-grid value just under a minute boundary (latent: ticks are normally on the grid).
#[test]
fn time_tick_label_carry_off_grid() {
    let l = time_tick_label(119.9999, 0.1, 120.0);
    assert!(!l.contains(":60"), "{l}");
}

#[test]
fn freq_tick_labels_consistent_units() {
    let (t, step) = nice_ticks(-4000.0, 4000.0, 8);
    let labels: Vec<String> = t
        .iter()
        .map(|&f| freq_tick_label(f, step, 8000.0))
        .collect();
    assert!(
        labels
            .iter()
            .all(|l| l.ends_with(" Hz") && !l.contains("kHz")),
        "{labels:?}"
    );
    let (t, step) = nice_ticks(0.0, 50e6, 10);
    let labels: Vec<String> = t.iter().map(|&f| freq_tick_label(f, step, 50e6)).collect();
    assert!(labels.iter().all(|l| l.ends_with(" MHz")), "{labels:?}");
    assert!(labels.iter().all(|l| !l.starts_with("-0 ")), "{labels:?}");
}
