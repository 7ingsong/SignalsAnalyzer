//! D-32: AOF (A-1…A-4) and Count freqs (D-20…D-22) on synthetic MFSK with noise and a slow
//! frequency drift — AOF's tone grid, Count freqs with markers taken from AOF's extreme tones
//! (snapped to the lines when a few Hz off), clear errors for markers far from any line, and
//! the adaptive AOF quality threshold on a wide-band signal whose blocks are near the symbol
//! length.

mod m5t_common;

use m5t_common::*;
use sa_analysis::fsk::aof;
use sa_analysis::fsk::histogram::{self, CountFreqsError};
use sa_core::{Selection, Signal};
use sa_dsp::no_progress;
use sa_gen::FreqPulse;

/// MFSK of `n` tones `f0 + k·d` (grid `(f0, d)`) at `br` with random symbols (both extreme tones first), a
/// linear drift of `drift` Hz over the record, in-band SNR `snr` dB.
fn mfsk(
    sr: f64,
    n: usize,
    (f0, d): (f64, f64),
    br: f64,
    secs: f64,
    drift: f64,
    snr: f64,
) -> Signal {
    let nsym = (secs * br) as usize + 2;
    let mut rng = sa_gen::Rng::new(1000 + n as u64);
    let dev: Vec<f64> = (0..nsym)
        .map(|i| {
            let k = match i {
                0 => 0,
                1 => n - 1,
                _ => (rng.next_u64() % n as u64) as usize,
            };
            k as f64 * d + drift * i as f64 / nsym as f64
        })
        .collect();
    let x = fm(sr, f0, br, &dev, FreqPulse::Rect, false);
    let span = (n as f64 - 1.0) * d;
    let x = awgn_inband(&x, sr, span + 2.0 * br, snr, 77 + n as u64);
    Signal::new(x, sr, "mfsk")
}

#[test]
fn aof_grid_and_count_freqs_from_aof_markers() {
    let sr = 8000.0;
    for (n, d, br) in [
        (4usize, 200.0, 100.0),
        (8, 125.0, 62.5),
        (16, 100.0, 50.0),
        (17, 90.0, 45.0),
    ] {
        let f0 = 600.0;
        let span = (n as f64 - 1.0) * d;
        let sig = mfsk(sr, n, (f0, d), br, 20.0, 3.0, 20.0);
        let band = (f0 - d, f0 + span + d);
        let sel = Selection::default().with_freq(band.0, band.1);
        let p = aof::default_params(sr, Some(br));
        assert!(p.auto_quality);
        let r = aof::aof(&sig, &sel, &p, &no_progress).unwrap();
        let t = &r.tones;
        println!(
            "N {n}: AOF {} tones, spacing {:?}, grid {:?}, {}",
            t.tones.len(),
            t.spacing,
            t.grid.as_ref().map(|g| g.n),
            r.quality.describe()
        );
        assert_eq!(t.grid.as_ref().map(|g| g.n), Some(n), "N {n}");
        let sp = t.spacing.unwrap();
        // A-3: spacing ±1 Hz (the drift moves every tone alike).
        assert!((sp - d).abs() < 1.0, "N {n}: spacing {sp}");
        let (lo, hi) = (t.tones[0], *t.tones.last().unwrap());
        assert!((lo - f0 - 1.5).abs() < 3.0, "N {n}: {lo}");
        // Count freqs on the phase detector's output with AOF's extreme tones as markers.
        let pdo = pd(&sig, band, Some(br));
        let x = real(&pdo);
        let c = histogram::count_freqs_values(x, lo, hi).unwrap();
        assert_eq!(c.grid.n, n, "N {n}: {:?}", c.grid);
        assert!((c.grid.step - d).abs() < 0.01 * d, "N {n}: {}", c.grid.step);
        // Markers a few Hz off the lines (8 % of a step) snap to them; the snapped values are
        // the lines, not the markers.
        let off = 0.08 * d;
        let s = histogram::count_freqs_values(x, lo - off, hi + off).unwrap();
        assert_eq!(s.grid.n, n, "N {n}: snapped {:?}", s.markers);
        assert!(
            (s.markers.0 - c.markers.0).abs() < 0.02 * d,
            "{:?}",
            s.markers
        );
        assert!(
            (s.markers.1 - c.markers.1).abs() < 0.02 * d,
            "{:?}",
            s.markers
        );
        assert!((s.markers.0 - (lo - off)).abs() > 0.5 * off);
        // Half a step outside the extreme line: no line nearby — a clear error.
        let e = histogram::count_freqs_values(x, lo - 0.5 * d, hi).unwrap_err();
        println!("N {n}: marker half a step off: {e}");
        match e {
            CountFreqsError::NotOnLine {
                marker: 1,
                value,
                nearest: Some(l),
            } => {
                assert_eq!(value, lo - 0.5 * d);
                assert!((l - c.markers.0).abs() < 0.05 * d, "{l}");
            }
            e => panic!("N {n}: {e:?}"),
        }
        assert!(e.to_string().contains("nearest line"));
    }
}

/// A weak extreme channel (rarely sent, below the significance floor) still takes the
/// marker when no significant line is near it.
#[test]
fn marker_snaps_to_a_weak_extreme_channel() {
    // Lines 1000…1700 Hz (step 100); the top channel 1800 Hz has few counts.
    let mut x: Vec<f32> = Vec::new();
    let mut rng = sa_gen::Rng::new(5);
    let mut push = |f: f64, count: usize, x: &mut Vec<f32>| {
        for _ in 0..count {
            let mut s = 0.0;
            for _ in 0..4 {
                s += (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64 - 0.5;
            }
            x.push((f + 1.5 * s) as f32);
        }
    };
    for k in 0..8 {
        push(1000.0 + 100.0 * f64::from(k), 4000, &mut x);
    }
    push(1800.0, 150, &mut x);
    let c = histogram::count_freqs_values(&x, 1002.0, 1795.0).unwrap();
    println!("weak top channel: N {} markers {:?}", c.grid.n, c.markers);
    assert_eq!(c.grid.n, 9);
    assert!((c.markers.1 - 1800.0).abs() < 2.0);
    // A marker between two strong lines (half a step) still fails.
    let e = histogram::count_freqs_values(&x, 1050.0, 1795.0).unwrap_err();
    assert!(
        matches!(e, CountFreqsError::NotOnLine { marker: 1, .. }),
        "{e:?}"
    );
}

/// D-32: wide-band 17-tone MFSK analysed with blocks of ≈ 0.8 symbol (no Br, default 2 ms
/// block) in a wide H band: few blocks reach q 0.8; the adaptive threshold relaxes and finds
/// the 17-line grid, a fixed 0.8 does not.
#[test]
fn adaptive_quality_recovers_wide_band_mfsk() {
    let sr = 48_000.0;
    let (n, d, br, f0) = (17usize, 1000.0, 400.0, 3000.0);
    // 3 dB in the band of the tones; the H band is wider (more noise per block).
    let sig = mfsk(sr, n, (f0, d), br, 4.0, 20.0, 3.0);
    let band = (1000.0, 22_000.0);
    let sel = Selection::default().with_freq(band.0, band.1);
    let auto_p = aof::default_params(sr, None);
    let r = aof::aof(&sig, &sel, &auto_p, &no_progress).unwrap();
    let fixed_p = aof::AofParams {
        auto_quality: false,
        ..auto_p
    };
    let rf = aof::analyse(r.points.clone(), r.band, r.range, sr, fixed_p);
    println!(
        "auto: {} tones, grid {:?}, {}; fixed 0.8: {} tones, grid {:?}, {}",
        r.tones.tones.len(),
        r.tones.grid.as_ref().map(|g| g.n),
        r.quality.describe(),
        rf.tones.tones.len(),
        rf.tones.grid.as_ref().map(|g| g.n),
        rf.quality.describe()
    );
    assert!(r.quality.relaxed(), "{:?}", r.quality);
    assert!(r.quality.good_fraction >= aof::AUTO_MIN_GOOD_FRACTION || r.quality.used == 0.5);
    assert!(rf.quality.requested_fraction < aof::AUTO_MIN_GOOD_FRACTION);
    assert_eq!(r.tones.grid.as_ref().map(|g| g.n), Some(n));
    assert!((r.tones.spacing.unwrap() - d).abs() < 1.0);
    assert!(rf.tones.tones.len() < n, "{:?}", rf.tones.tones);
}

/// Gaussian-ish clusters (sum of 4 uniforms) of `count` values at `f` with σ ≈ `w`.
fn cluster(x: &mut Vec<f32>, rng: &mut sa_gen::Rng, f: f64, count: usize, w: f64) {
    for _ in 0..count {
        let mut s = 0.0;
        for _ in 0..4 {
            s += (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64 - 0.5;
        }
        x.push((f + 1.73 * w * s) as f32);
    }
}

/// D-32 review: FSK-2 with a 2 % bump of the transitions next to one line. The bump is not a
/// line (one relative floor everywhere): markers 15 Hz off snap to the two lines and the
/// answer is "fewer than 4" (grid of 2), not a grid decided by the bump.
#[test]
fn transition_bump_is_not_a_channel() {
    let mut rng = sa_gen::Rng::new(9);
    let mut x = Vec::new();
    cluster(&mut x, &mut rng, 2100.0, 50_000, 6.0);
    cluster(&mut x, &mut rng, 2900.0, 50_000, 6.0);
    cluster(&mut x, &mut rng, 2850.0, 1_000, 5.0);
    let r = histogram::count_freqs_values(&x, 2115.0, 2915.0);
    println!("FSK-2 + 2 % bump: {r:?}");
    assert_eq!(r.unwrap_err(), CountFreqsError::TooFew(2));
    let r = histogram::count_freqs_values(&x, 2085.0, 2885.0);
    assert_eq!(r.unwrap_err(), CountFreqsError::TooFew(2));
    // DHFCS-like: unequal lines (≈ 4:3) and a bump of ≈ 2 % of them.
    let mut x = Vec::new();
    cluster(&mut x, &mut rng, 2100.0, 50_000, 6.0);
    cluster(&mut x, &mut rng, 2900.0, 37_000, 6.0);
    cluster(&mut x, &mut rng, 2160.0, 1_000, 5.0);
    let r = histogram::count_freqs_values(&x, 2101.0, 2915.0);
    println!("DHFCS-like: {r:?}");
    assert_eq!(r.unwrap_err(), CountFreqsError::TooFew(2));
}

/// Dwell runs of 24 samples on the channels `f0 + k·d`, k < `n`: a fraction `idle` of the
/// symbols on channel `idle_k` (an idle tone), the rest uniform; jitter 4 % of `d`.
fn idle_mfsk(n: usize, f0: f64, d: f64, idle_k: usize, idle: f64, seed: u64) -> Vec<f32> {
    let mut rng = sa_gen::Rng::new(seed);
    let mut u = || (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
    let mut x = Vec::new();
    for _ in 0..16_000 {
        let k = if u() < idle {
            idle_k
        } else {
            ((u() * n as f64) as usize).min(n - 1)
        };
        for _ in 0..24 {
            let j: f64 = (0..4).map(|_| u() - 0.5).sum();
            x.push((f0 + k as f64 * d + 1.73 * 0.04 * d * j) as f32);
        }
    }
    x
}

/// D-32 re-review: an idle tone holding 60–80 % of the time (a middle or an extreme channel)
/// must not push the other channels below the line floor (the floor follows the median line,
/// not the strongest one).
#[test]
fn idle_tone_keeps_the_grid() {
    for (n, idle_k, idle) in [
        (8, 3, 0.6),
        (8, 0, 0.6),
        (8, 7, 0.6),
        (16, 5, 0.8),
        (8, 0, 0.0),
    ] {
        let (f0, d) = (1000.0, 100.0);
        let x = idle_mfsk(n, f0, d, idle_k, idle, 17 + n as u64 + idle_k as u64);
        let hi = f0 + (n - 1) as f64 * d;
        let r = histogram::count_freqs_values(&x, f0 + 3.0, hi - 3.0);
        println!("{n} tones, idle {idle} on {idle_k}: {r:?}");
        let c = r.unwrap();
        assert_eq!(c.grid.n, n, "{n} tones, idle {idle} on {idle_k}");
        assert!((c.grid.step - d).abs() < 0.5, "{}", c.grid.step);
        assert_eq!(c.split_fsk2_shift, None);
    }
}

/// D-32 re-review: FSK-2 whose tones each show as two close lines (channels 0, 1, N−2, N−1
/// of a fine grid) gets the "looks like FSK-2 with split tones" warning with the shift.
#[test]
fn split_fsk2_is_flagged() {
    let mut rng = sa_gen::Rng::new(21);
    let mut x = Vec::new();
    // Lines 1600/1608 and 1900/1908: a grid of 38 with step 8, the pairs' centres 300 apart.
    for f in [1600.0, 1608.0, 1900.0, 1908.0] {
        for _ in 0..200 {
            cluster(&mut x, &mut rng, f, 100, 0.4);
        }
    }
    let c = histogram::count_freqs_values(&x, 1600.0, 1908.0).unwrap();
    println!(
        "split FSK-2: N {} step {} {:?}",
        c.grid.n, c.grid.step, c.grid.channels
    );
    assert_eq!(c.grid.channels, [0, 1, c.grid.n - 2, c.grid.n - 1]);
    let shift = c.split_fsk2_shift.expect("split FSK-2 warning");
    assert!((shift - 300.0).abs() < 1.0, "{shift}");
}

/// D-32 review: the adaptive quality does not invent tones — white noise gives no grid, a
/// single carrier in noise one tone and no grid.
#[test]
fn adaptive_quality_on_noise_and_a_carrier() {
    let sr = 8000.0;
    let sel = Selection::default().with_freq(500.0, 3500.0);
    let p = aof::default_params(sr, None);
    let noise = Signal::new(sa_gen::white_noise(80_000, 0.3, false, 4), sr, "noise");
    let r = aof::aof(&noise, &sel, &p, &no_progress).unwrap();
    println!(
        "noise: {}, {} tones {:?}, grid {:?}",
        r.quality.describe(),
        r.tones.tones.len(),
        r.tones.tones,
        r.tones.grid.as_ref().map(|g| g.n)
    );
    assert!(
        r.tones.grid.is_none() && r.tones.spacing.is_none(),
        "{:?}",
        r.tones
    );
    let tone = sa_gen::add_awgn(&sa_gen::tone(sr, 80_000, 1777.0, 0.5, 0.0), 10.0, 5);
    let r = aof::aof(&Signal::new(tone, sr, "c"), &sel, &p, &no_progress).unwrap();
    println!(
        "carrier: {}, tones {:?}",
        r.quality.describe(),
        r.tones.tones
    );
    assert_eq!(r.tones.tones.len(), 1, "{:?}", r.tones.tones);
    assert!((r.tones.tones[0] - 1777.0).abs() < 1.0);
    assert!(r.tones.grid.is_none());
}

/// D-32 (tester round): strong channels with weak lines between them are ambiguous between
/// N and 2N − 1 whichever the fit picks — the other one is always reported (a real 20-line
/// grid flipped to a confident 39 with the markers moved by 0.05 Hz).
#[test]
fn weak_midlines_report_both_grids() {
    for weak in [1_500usize, 2_500, 4_000] {
        let mut rng = sa_gen::Rng::new(31 + weak as u64);
        let mut x = Vec::new();
        for k in 0..10 {
            cluster(&mut x, &mut rng, 1000.0 + 100.0 * k as f64, 20_000, 4.0);
            if k < 9 {
                cluster(&mut x, &mut rng, 1050.0 + 100.0 * k as f64, weak, 4.0);
            }
        }
        let c = histogram::count_freqs_values(&x, 1000.0, 1900.0).unwrap();
        println!(
            "weak {weak}: N {} alternatives {:?} weak midlines {}",
            c.grid.n, c.alternatives, c.weak_midlines
        );
        match c.grid.n {
            10 => assert!(c.alternatives.contains(&19), "{:?}", c.alternatives),
            19 => assert!(c.alternatives.contains(&10), "{:?}", c.alternatives),
            n => panic!("grid {n}"),
        }
    }
}

/// D-32 re-review: 16 lines on a regular grid plus one weaker stray line ≈ 0.42 step off
/// (between two channels, as on a real 20-tone recording): the answer is the grid of 16 —
/// 31 at most an alternative — for every marker offset within ±0.1 bin (the fit significance
/// of 16 and 31 is nearly equal and flipped with a marker moved by 0.05 Hz).
#[test]
fn stray_line_keeps_the_grid_under_marker_jitter() {
    let mut rng = sa_gen::Rng::new(77);
    let mut x = Vec::new();
    for k in 0..16 {
        let count = 16_000 + 1_000 * ((k * 7) % 5);
        cluster(&mut x, &mut rng, 1000.0 + 100.0 * k as f64, count, 4.0);
    }
    cluster(&mut x, &mut rng, 1000.0 + 100.0 * 13.42, 6_000, 4.0);
    let bin = 1500.0 / histogram::COUNT_BINS as f64;
    let mut seen = Vec::new();
    for i in -5..=5 {
        let d = 0.02 * i as f64 * bin;
        let c = histogram::count_freqs_values(&x, 1000.0 + d, 2500.0 - d).unwrap();
        seen.push((c.grid.n, c.alternatives.clone()));
        assert_eq!(
            c.grid.n, 16,
            "offset {d}: {:?} alt {:?}",
            c.grid, c.alternatives
        );
    }
    println!("stray line, 11 marker offsets: {seen:?}");
}

/// D-32 re-review: a wide extreme line just outside the markers' ±5 % window (4 lines 170 Hz
/// apart, σ 14 Hz, the lower marker 20 Hz above its line) is found by the second, wider try
/// instead of "not on a line (nearest line …)".
#[test]
fn extreme_line_outside_the_window() {
    let mut rng = sa_gen::Rng::new(5);
    let mut x = Vec::new();
    for _ in 0..40 {
        for k in 0..4 {
            cluster(&mut x, &mut rng, 1100.0 + 170.0 * k as f64, 600, 14.0);
        }
    }
    for lo in [1100.0, 1110.0, 1120.4] {
        let c = histogram::count_freqs_values(&x, lo, 1610.0)
            .unwrap_or_else(|e| panic!("lo {lo}: {e}"));
        println!("lo {lo}: N {} markers {:?}", c.grid.n, c.markers);
        assert_eq!(c.grid.n, 4, "lo {lo}");
        assert!((c.markers.0 - 1100.0).abs() < 5.0, "{:?}", c.markers);
    }
    // A marker half-way between two lines is still not on a line (no wider snapping).
    let r = histogram::count_freqs_values(&x, 1185.0, 1610.0);
    assert!(matches!(r, Err(CountFreqsError::NotOnLine { .. })), "{r:?}");
}

/// MFSK discriminator values: `n` channels `f0 + k·d`, odd channels sent `odd_w` as often as
/// even ones (both extremes first), `sps` samples per symbol with a linear ramp of `ramp`
/// samples from the previous level, jitter `nz·d` (sum of 4 uniforms).
fn odd_weight_values(n: usize, f0: f64, d: f64, odd_w: f64, nsym: usize, seed: u64) -> Vec<f32> {
    let (sps, ramp, nz) = (40usize, 8usize, 0.04);
    let mut rng = sa_gen::Rng::new(seed);
    let mut u = || (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
    let w: Vec<f64> = (0..n)
        .map(|k| if k % 2 == 0 { 1.0 } else { odd_w })
        .collect();
    let total: f64 = w.iter().sum();
    let mut x = Vec::with_capacity(nsym * sps);
    let mut prev = f0;
    for i in 0..nsym {
        let k = if i == 0 {
            0
        } else if i == 1 {
            n - 1
        } else {
            let mut r = u() * total;
            let mut k = 0;
            while k + 1 < n && r >= w[k] {
                r -= w[k];
                k += 1;
            }
            k
        };
        let f = f0 + k as f64 * d;
        for j in 0..sps {
            let a = ((j + 1) as f64 / ramp as f64).min(1.0);
            let jit: f64 = (0..4).map(|_| u() - 0.5).sum();
            x.push((prev + (f - prev) * a + 1.73 * nz * d * jit) as f32);
        }
        prev = f;
    }
    x
}

/// D-32 re-review: a genuine 2M − 1 MFSK whose odd tones are sent less often (0.1–0.3× the
/// even ones), every odd tone present and on its channel, is 2M − 1 with M as the
/// alternative (at 0.1×, M with 2M − 1 as the alternative is also accepted) — weak odd lines
/// alone are not stray lines.
#[test]
fn rarely_sent_odd_tones_keep_the_full_grid() {
    for (n, d, f0, odd_w, nsym) in [
        (15usize, 50.0, 1000.0, 0.2, 6000usize),
        (15, 50.0, 1000.0, 0.1, 8000),
        (15, 50.0, 1000.0, 0.3, 6000),
        (9, 100.0, 1000.0, 0.2, 4000),
        (7, 120.0, 900.0, 0.2, 3000),
    ] {
        let x = odd_weight_values(
            n,
            f0,
            d,
            odd_w,
            nsym,
            (n * 10) as u64 + (odd_w * 100.0) as u64,
        );
        let c = histogram::count_freqs_values(&x, f0, f0 + (n - 1) as f64 * d)
            .unwrap_or_else(|e| panic!("N {n} odd {odd_w}: {e}"));
        println!(
            "N {n} odd {odd_w}: grid {} alternatives {:?}",
            c.grid.n, c.alternatives
        );
        let m = n.div_ceil(2);
        if odd_w >= 0.2 {
            assert_eq!(c.grid.n, n, "N {n} odd {odd_w}: {:?}", c.alternatives);
            assert!((c.grid.step - d).abs() < 0.01 * d, "{}", c.grid.step);
        } else {
            // At 0.1 the odd lines may fall below the line floor (weak lines between the
            // channels): M with the warning "N may be 2M − 1" is acceptable, never M alone.
            assert!(
                (c.grid.n == n && c.alternatives.contains(&m))
                    || (c.grid.n == m && c.alternatives.contains(&n)),
                "N {n} odd {odd_w}: grid {} {:?}",
                c.grid.n,
                c.alternatives
            );
        }
        if c.grid.n == n && odd_w <= 0.2 {
            assert!(c.alternatives.contains(&m), "{:?}", c.alternatives);
        }
    }
}
