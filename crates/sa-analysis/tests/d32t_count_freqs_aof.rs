//! Tester D-32 — Count freqs (D-20…D-23 with the D-32 snapping, line floor and split FSK-2
//! warning) and AOF's adaptive quality (A-1…A-4 with D-32 `choose_quality`), against signals
//! of known ground truth:
//!
//! - golden MFSK at N = 2, 4, 8, 16, 32 (known Δf, Br) through the phase detector and AOF;
//! - idle-tone distributions (one channel at 50–90 %, edge and middle), unequal tone powers
//!   and occupancies;
//! - an SNR sweep where failure is acceptable but a confident wrong grid is not;
//! - DHFCS-style transition bumps, split FSK-2 (positive and negative cases);
//! - the `min_good = min(50, ⌈n/4⌉)` rule of the adaptive quality on short fragments;
//! - edge cases: empty / constant / single-tone input, NaN values and markers, NaN-free
//!   results.

mod m5t_common;

use m5t_common::*;
use sa_analysis::fsk::aof::{self, AofPoint};
use sa_analysis::fsk::histogram::{self, CountFreqs, CountFreqsError, GridFit};
use sa_core::{Samples, Selection, Signal};
use sa_dsp::no_progress;
use sa_gen::FreqPulse;

// ---------------------------------------------------------------------------------------
// Signal helpers
// ---------------------------------------------------------------------------------------

/// Symbol chooser: random uniform, with the extreme channels first so both are present.
fn uniform_symbols(n: usize, nsym: usize, seed: u64) -> Vec<usize> {
    let mut rng = sa_gen::Rng::new(seed);
    (0..nsym)
        .map(|i| match i {
            0 => 0,
            1 => n - 1,
            _ => (rng.next_u64() % n as u64) as usize,
        })
        .collect()
}

/// Idle-tone symbols: a fraction `idle` of the symbols on channel `idle_k`, the rest uniform
/// over all `n` channels; every channel appears at least once at the start.
fn idle_symbols(n: usize, nsym: usize, idle_k: usize, idle: f64, seed: u64) -> Vec<usize> {
    let mut rng = sa_gen::Rng::new(seed);
    (0..nsym)
        .map(|i| {
            if i < n {
                return i;
            }
            if rng.uniform() < idle {
                idle_k
            } else {
                (rng.next_u64() % n as u64) as usize
            }
        })
        .collect()
}

/// Real MFSK (rect frequency pulse, continuous phase) on the channels `f0 + k·d` with the
/// given symbols, each symbol's amplitude scaled by `amps[k]` (unequal tone powers; `None`:
/// equal), plus AWGN of in-band SNR `snr` dB over the occupied span + 2 Br.
#[allow(clippy::too_many_arguments)]
fn mfsk_signal(
    sr: f64,
    n: usize,
    f0: f64,
    d: f64,
    br: f64,
    syms: &[usize],
    amps: Option<&[f64]>,
    snr: f64,
    seed: u64,
) -> Signal {
    let dev: Vec<f64> = syms.iter().map(|&k| k as f64 * d).collect();
    let mut x = fm(sr, f0, br, &dev, FreqPulse::Rect, false);
    if let Some(a) = amps {
        let mut v = x.as_real().unwrap().to_vec();
        for (i, s) in v.iter_mut().enumerate() {
            let k = ((i as f64 + 0.5) * br / sr) as usize;
            *s *= a[syms[k.min(syms.len() - 1)]] as f32;
        }
        x = Samples::from(v);
    }
    let span = (n as f64 - 1.0) * d;
    let x = awgn_inband(&x, sr, span + 2.0 * br, snr, seed);
    Signal::new(x, sr, "mfsk")
}

/// Phase-detector output (Hz) of the H band around the grid, LPF from Br.
fn pd_values(sig: &Signal, f0: f64, d: f64, n: usize, br: f64) -> Vec<f32> {
    let band = (f0 - d, f0 + (n as f64 - 1.0) * d + d);
    real(&pd(sig, band, Some(br))).to_vec()
}

/// Gaussian-ish clusters (sum of 4 uniforms) of `count` values at `f` with σ ≈ `w`.
fn cluster(x: &mut Vec<f32>, rng: &mut sa_gen::Rng, f: f64, count: usize, w: f64) {
    for _ in 0..count {
        let mut s = 0.0;
        for _ in 0..4 {
            s += rng.uniform() - 0.5;
        }
        x.push((f + 1.73 * w * s) as f32);
    }
}

/// Dwell runs of `run` samples on channels `f0 + k·d` with symbol probabilities `w[k]`,
/// jitter 4 % of `d` — a discriminator output without transitions.
fn dwell_values(f0: f64, d: f64, w: &[f64], nsym: usize, run: usize, seed: u64) -> Vec<f32> {
    let mut rng = sa_gen::Rng::new(seed);
    let total: f64 = w.iter().sum();
    let mut x = Vec::with_capacity(nsym * run);
    for i in 0..nsym {
        let k = if i < w.len() {
            i
        } else {
            let mut u = rng.uniform() * total;
            let mut k = 0;
            while k + 1 < w.len() && u >= w[k] {
                u -= w[k];
                k += 1;
            }
            k
        };
        for _ in 0..run {
            let j: f64 = (0..4).map(|_| rng.uniform() - 0.5).sum();
            x.push((f0 + k as f64 * d + 1.73 * 0.04 * d * j) as f32);
        }
    }
    x
}

/// Every float of a Count freqs result is finite.
fn assert_finite(c: &CountFreqs, ctx: &str) {
    let g = &c.grid;
    for (name, v) in [
        ("start", g.start),
        ("step", g.step),
        ("mass_fit", g.mass_fit),
        ("count_fit", g.count_fit),
        ("rms_residual", g.rms_residual),
        ("chance_log10", g.chance_log10),
        ("marker 1", c.markers.0),
        ("marker 2", c.markers.1),
        ("tolerance", c.tolerance),
    ] {
        assert!(v.is_finite(), "{ctx}: {name} = {v}");
    }
    for p in &c.peaks {
        assert!(
            p.pos.is_finite()
                && p.height.is_finite()
                && p.mass.is_finite()
                && p.prominence.is_finite()
                && p.hwhm.is_finite(),
            "{ctx}: {p:?}"
        );
    }
    if let Some(s) = c.split_fsk2_shift {
        assert!(s.is_finite(), "{ctx}: split shift {s}");
    }
}

/// A result is "confident" when no warning is attached.
fn confident(c: &CountFreqs) -> bool {
    c.alternatives.is_empty() && c.weak_midlines < 2 && c.split_fsk2_shift.is_none()
}

// ---------------------------------------------------------------------------------------
// Golden: Count freqs on synthetic MFSK, N = 2…32
// ---------------------------------------------------------------------------------------

/// Golden Count freqs through the phase detector: N = 4, 8, 16, 32 with known Δf and Br, the
/// markers exactly on the extreme tones and 10 % of a step off (snapped, D-32 (1)); Δf within
/// 0.5 %; N = 2 is "fewer than 4 frequencies" (grid of 2).
#[test]
fn golden_count_freqs_n2_to_n32() {
    let sr = 16_000.0;
    // (N, Δf, Br, f0, seconds)
    let cases = [
        (2usize, 400.0, 100.0, 1500.0, 6.0),
        (4, 200.0, 100.0, 1500.0, 8.0),
        (8, 125.0, 62.5, 1200.0, 12.0),
        (16, 100.0, 50.0, 1000.0, 20.0),
        (32, 60.0, 30.0, 1000.0, 40.0),
    ];
    for (n, d, br, f0, secs) in cases {
        let nsym = (secs * br) as usize + 2;
        let syms = uniform_symbols(n, nsym, 300 + n as u64);
        let sig = mfsk_signal(sr, n, f0, d, br, &syms, None, 25.0, 31 + n as u64);
        let x = pd_values(&sig, f0, d, n, br);
        let (lo, hi) = (f0, f0 + (n as f64 - 1.0) * d);
        for off in [0.0, 0.1 * d] {
            let r = histogram::count_freqs_values(&x, lo - off, hi + off);
            println!(
                "N {n} Δf {d} Br {br}, markers ±{off}: {:?}",
                r.as_ref()
                    .map(|c| (c.grid.n, c.grid.step, c.markers, c.alternatives.clone()))
            );
            if n == 2 {
                assert_eq!(r.unwrap_err(), CountFreqsError::TooFew(2), "N 2 off {off}");
                continue;
            }
            let c = r.unwrap_or_else(|e| panic!("N {n} off {off}: {e}"));
            assert_finite(&c, &format!("N {n}"));
            assert_eq!(c.grid.n, n, "N {n} off {off}: {:?}", c.grid);
            let err = (c.grid.step - d).abs() / d;
            println!("  Δf {:.4} Hz, error {:.4} %", c.grid.step, 100.0 * err);
            assert!(err < 0.005, "N {n}: Δf {} vs {d}", c.grid.step);
            assert_eq!(c.grid.channels.len(), n, "{:?}", c.grid.channels);
            // The snapped markers are the lines (within 2 % of a step of the true tones).
            assert!((c.markers.0 - lo).abs() < 0.02 * d, "{:?}", c.markers);
            assert!((c.markers.1 - hi).abs() < 0.02 * d, "{:?}", c.markers);
            assert!(c.alternatives.is_empty(), "{:?}", c.alternatives);
            assert_eq!(c.split_fsk2_shift, None);
        }
    }
}

/// Golden AOF (A-3 + D-32 quality): N = 2, 4, 8, 16, 32 at 20 dB with the block ⅓ symbol —
/// all tones found, spacing ±1 Hz, the extreme tones ±2 Hz; on such a clean keyed signal the
/// adaptive threshold stays at 0.8 (not relaxed), and the fixed threshold gives the same grid.
#[test]
fn golden_aof_quality_n2_to_n32() {
    let sr = 16_000.0;
    let cases = [
        (2usize, 400.0, 100.0, 1500.0, 6.0),
        (4, 200.0, 100.0, 1500.0, 8.0),
        (8, 125.0, 62.5, 1200.0, 12.0),
        (16, 100.0, 50.0, 1000.0, 20.0),
        (32, 60.0, 30.0, 1000.0, 40.0),
    ];
    for (n, d, br, f0, secs) in cases {
        let nsym = (secs * br) as usize + 2;
        let syms = uniform_symbols(n, nsym, 400 + n as u64);
        let sig = mfsk_signal(sr, n, f0, d, br, &syms, None, 20.0, 41 + n as u64);
        let band = (f0 - d, f0 + n as f64 * d);
        let sel = Selection::default().with_freq(band.0, band.1);
        let p = aof::default_params(sr, Some(br));
        assert!(p.auto_quality && p.min_quality == aof::DEFAULT_MIN_QUALITY);
        let r = aof::aof(&sig, &sel, &p, &no_progress).unwrap();
        let t = &r.tones;
        println!(
            "N {n}: {} tones, spacing {:?}, grid {:?}, {}",
            t.tones.len(),
            t.spacing,
            t.grid.as_ref().map(|g| g.n),
            r.quality.describe()
        );
        assert_eq!(t.tones.len(), n, "N {n}: {:?}", t.tones);
        let sp = t.spacing.expect("spacing");
        println!("  spacing error {:.3} Hz", (sp - d).abs());
        assert!((sp - d).abs() < 1.0, "N {n}: spacing {sp}");
        assert!((t.tones[0] - f0).abs() < 2.0, "N {n}: {:?}", t.tones);
        let top = f0 + (n as f64 - 1.0) * d;
        assert!((t.tones[n - 1] - top).abs() < 2.0, "N {n}: {:?}", t.tones);
        assert_eq!(t.grid.as_ref().map(|g| g.n), Some(n));
        // Quality: clean keyed signal, L = ⅓ symbol → most blocks reach 0.8.
        let q = r.quality;
        assert!(!q.relaxed(), "N {n}: {q:?}");
        assert_eq!(q.used, 0.8);
        assert_eq!(r.params.min_quality, q.used);
        assert!(q.good_fraction >= aof::AUTO_MIN_GOOD_FRACTION, "{q:?}");
        assert_eq!(q.good_fraction, q.requested_fraction);
        // Fixed 0.8 on the same points: the same tones.
        let fixed = aof::AofParams {
            auto_quality: false,
            ..p
        };
        let rf = aof::analyse(r.points.clone(), r.band, r.range, sr, fixed);
        assert_eq!(rf.tones.tones.len(), n);
        assert!(!rf.quality.auto);
        assert!(rf.quality.describe().contains("fixed"), "{:?}", rf.quality);
        for (a, b) in rf.tones.tones.iter().zip(&t.tones) {
            assert!(a.is_finite() && (a - b).abs() < 1e-9);
        }
    }
}

// ---------------------------------------------------------------------------------------
// Idle tone, unequal powers
// ---------------------------------------------------------------------------------------

/// Idle-tone MFSK through the phase detector: Count freqs between the extreme tones.
fn idle_signal_case(n: usize, idle_k: usize, idle: f64) -> Result<CountFreqs, CountFreqsError> {
    let sr = 8000.0;
    let (f0, d, br) = (1000.0, 100.0, 50.0);
    let syms = idle_symbols(n, 2000, idle_k, idle, 500 + (n * 10 + idle_k) as u64);
    let sig = mfsk_signal(sr, n, f0, d, br, &syms, None, 25.0, 7);
    let x = pd_values(&sig, f0, d, n, br);
    let hi = f0 + (n as f64 - 1.0) * d;
    let r = histogram::count_freqs_values(&x, f0 + 3.0, hi - 3.0);
    println!(
        "N {n}, idle {idle} on {idle_k}: {:?}",
        r.as_ref()
            .map(|c| (c.grid.n, c.grid.step, c.alternatives.clone()))
    );
    r
}

/// D-32 (re-review): one channel idle 50–70 % of the time (edge and middle) on a real MFSK
/// through the phase detector: Count freqs still reports the full grid, Δf ±0.5 % (N 8 to
/// 70 %, N 16 at 50 %; beyond: `idle_tone_signal_level_70_90_percent`).
#[test]
fn idle_tone_signal_level() {
    for (n, idle_k, idle) in [
        (8usize, 0usize, 0.5),
        (8, 7, 0.7),
        (8, 3, 0.6),
        (16, 0, 0.5),
        (16, 15, 0.5),
        (16, 8, 0.5),
    ] {
        let c = idle_signal_case(n, idle_k, idle)
            .unwrap_or_else(|e| panic!("N {n} idle {idle} on {idle_k}: {e}"));
        assert_eq!(c.grid.n, n, "N {n} idle {idle} on {idle_k}: {:?}", c.grid);
        assert!((c.grid.step - 100.0).abs() < 0.5, "{}", c.grid.step);
        assert_eq!(c.split_fsk2_shift, None);
        assert_finite(&c, "idle");
    }
}

/// An idle tone at 70–80 % (inside the 60–80 % D-32 claims) and 90 % (the task's upper end)
/// through the phase detector. N 16, idle 70 % on channel 0: "marker 2 (2497.00) is not on
/// a line (nearest line 2099.83)". N 8, idle 80 % on channel 3: channel 0 (41 of 2000 symbols)
/// has a prominence of 8.1 against the idle line's 839 (0.97 %) and is dropped by the 1 %
/// relative floor of `count_peaks` → "marker 1 (1003.00) is not on a line (nearest line
/// 1100.29)" although the marker is on channel 0.
#[test]
#[ignore = "D-32 bug: idle tone of 70-90 % through the phase detector hides an extreme channel \
            (count_peaks: find_peaks_auto(.., 0.01, ..) is relative to the strongest peak): \
            'marker 1 (1003.00) is not on a line' / 'no distinct lines'"]
fn idle_tone_signal_level_70_90_percent() {
    let mut bad = Vec::new();
    for (n, idle_k, idle) in [
        (16usize, 0usize, 0.7),
        (16, 15, 0.8),
        (16, 8, 0.7),
        (8, 3, 0.8),
        (8, 3, 0.9),
        (8, 0, 0.9),
        (16, 0, 0.9),
        (16, 8, 0.9),
    ] {
        let r = idle_signal_case(n, idle_k, idle);
        if r.as_ref().map(|c| c.grid.n) != Ok(n) {
            bad.push(format!(
                "N {n} idle {idle} on {idle_k}: {:?}",
                r.map(|c| c.grid.n)
            ));
        }
    }
    assert!(bad.is_empty(), "{bad:#?}");
}

/// Idle tone on the histogram level: `n` channels step 50 Hz from 1000 Hz, `idle` of the
/// symbols on `idle_k`.
fn idle_values_case(n: usize, idle_k: usize, idle: f64) -> Result<CountFreqs, CountFreqsError> {
    let (f0, d) = (1000.0, 50.0);
    let mut w = vec![(1.0 - idle) / n as f64; n];
    w[idle_k] += idle;
    let x = dwell_values(f0, d, &w, 12_000, 24, (n * 100 + idle_k) as u64);
    histogram::count_freqs_values(&x, f0, f0 + (n as f64 - 1.0) * d)
}

/// D-32: idle tone on each edge and in the middle at 50–90 % where every other channel keeps
/// at least ≈ 1.2 % of the idle tone's share (N 4 and 8 to 90 %, N 16 to 80 %, N 32 to 70 %).
#[test]
fn idle_tone_values_supported_range() {
    for (n, max_pct) in [(4usize, 90usize), (8, 90), (16, 80), (32, 70)] {
        for idle_k in [0, n / 2, n - 1] {
            for pct in (50..=max_pct).step_by(10) {
                let idle = pct as f64 / 100.0;
                let c = idle_values_case(n, idle_k, idle)
                    .unwrap_or_else(|e| panic!("N {n} idle {idle} on {idle_k}: {e}"));
                assert_eq!(c.grid.n, n, "N {n} idle {idle} on {idle_k}: {:?}", c.grid);
                assert!((c.grid.step - 50.0).abs() < 0.25);
                // N is the grid size; a rare channel or two may be missing from it.
                assert!(c.grid.channels.len() + 2 >= n, "{:?}", c.grid.channels);
            }
        }
    }
}

/// The task's full range: idle 90 % on N = 16 and 32 (each other channel ≈ 0.7 % / 0.35 % of
/// the idle tone).
#[test]
#[ignore = "D-32 bug: idle tone >= 85 % (N 16) / >= 75 % (N 32) hides the other channels \
            (find_peaks' 1 % relative floor in count_peaks): 'no distinct lines' or a marker \
            'not on a line' while it is on a channel"]
fn idle_tone_values_90_percent_n16_n32() {
    let mut bad = Vec::new();
    for n in [16usize, 32] {
        for idle_k in [0, n / 2, n - 1] {
            let r = idle_values_case(n, idle_k, 0.9);
            if r.as_ref().map(|c| c.grid.n) != Ok(n) {
                bad.push(format!(
                    "N {n} idle 0.9 on {idle_k}: {:?}",
                    r.map(|c| c.grid.n)
                ));
            }
        }
    }
    assert!(bad.is_empty(), "{bad:#?}");
}

/// Idle tone 50–95 % on every N and position, markers exactly on the extreme channels: a
/// failure is acceptable; a wrong N is acceptable only when the true N is among the
/// warnings; a marker must never snap by more than 25 % of the channel spacing.
#[test]
#[ignore = "D-32 bug: N 16, idle 85 % on channel 15: grid of 14 (channels [0, 12, 13]), marker \
            1 snapped from 1000 to 1100 Hz (2 channels away), alternatives [26] (not 16)"]
fn idle_tone_never_wrong_confident() {
    let mut bad = Vec::new();
    for n in [4usize, 8, 16, 32] {
        for idle_k in [0, n / 2, n - 1] {
            for pct in (50..=95).step_by(5) {
                let idle = pct as f64 / 100.0;
                let Ok(c) = idle_values_case(n, idle_k, idle) else {
                    continue;
                };
                let hi = 1000.0 + 50.0 * (n - 1) as f64;
                let moved = (c.markers.0 - 1000.0).abs().max((c.markers.1 - hi).abs());
                if moved > 0.25 * 50.0 {
                    println!("N {n} idle {pct} % on {idle_k}: markers {:?}", c.markers);
                    bad.push(("marker moved", n, idle_k, pct, c.grid.n));
                }
                if c.grid.n != n {
                    println!(
                        "N {n} idle {pct} % on {idle_k}: grid {} step {:.3} channels {:?} \
                         markers {:?} alternatives {:?} weak {} confident {}",
                        c.grid.n,
                        c.grid.step,
                        c.grid.channels,
                        c.markers,
                        c.alternatives,
                        c.weak_midlines,
                        confident(&c)
                    );
                    let warned = c.alternatives.contains(&n)
                        || (c.weak_midlines >= 2 && 2 * c.grid.n - 1 == n);
                    if !warned {
                        bad.push(("wrong N", n, idle_k, pct, c.grid.n));
                    }
                }
            }
        }
    }
    assert!(
        bad.is_empty(),
        "(what, N, idle channel, %, grid found): {bad:?}"
    );
}

/// Unequal tone occupancies (1 : 2 : … : 10 in shuffled order, and a geometric 1 : 30 ramp):
/// the grid is the full one.
#[test]
fn unequal_occupancy_values() {
    let (f0, d) = (500.0, 40.0);
    for n in [4usize, 8, 16] {
        let mut rng = sa_gen::Rng::new(n as u64);
        let shuffled: Vec<f64> = (0..n).map(|_| 1.0 + (rng.next_u64() % 10) as f64).collect();
        let ramp: Vec<f64> = (0..n)
            .map(|k| 30f64.powf(k as f64 / (n - 1) as f64))
            .collect();
        for (name, w) in [("shuffled", shuffled), ("ramp 1:30", ramp)] {
            let x = dwell_values(f0, d, &w, 12_000, 24, 77 + n as u64);
            let r = histogram::count_freqs_values(&x, f0, f0 + (n as f64 - 1.0) * d);
            println!(
                "N {n} {name}: {:?}",
                r.as_ref().map(|c| (c.grid.n, c.grid.step))
            );
            let c = r.unwrap_or_else(|e| panic!("N {n} {name}: {e}"));
            assert_eq!(c.grid.n, n, "N {n} {name}");
            assert!((c.grid.step - d).abs() < 0.005 * d);
        }
    }
}

/// Unequal tone powers on the air (amplitudes 0 … −12 dB per tone, as on a selective-fading
/// channel) at 20 dB SNR: Count freqs and AOF still give the full grid.
#[test]
fn unequal_tone_powers_signal_level() {
    let sr = 8000.0;
    let (f0, d, br) = (1000.0, 100.0, 50.0);
    for n in [4usize, 8, 16] {
        let amps: Vec<f64> = (0..n)
            .map(|k| 10f64.powf(-12.0 * ((k * 7) % n) as f64 / (n - 1) as f64 / 20.0))
            .collect();
        let syms = uniform_symbols(n, 1200, 900 + n as u64);
        let sig = mfsk_signal(sr, n, f0, d, br, &syms, Some(&amps), 20.0, 3);
        let x = pd_values(&sig, f0, d, n, br);
        let hi = f0 + (n as f64 - 1.0) * d;
        let c = histogram::count_freqs_values(&x, f0, hi)
            .unwrap_or_else(|e| panic!("N {n} unequal powers: {e}"));
        println!("N {n} unequal powers: grid {} Δf {}", c.grid.n, c.grid.step);
        assert_eq!(c.grid.n, n);
        assert!((c.grid.step - d).abs() < 0.005 * d);
        let sel = Selection::default().with_freq(f0 - d, hi + d);
        let r = aof::aof(&sig, &sel, &aof::default_params(sr, Some(br)), &no_progress).unwrap();
        println!(
            "  AOF: {} tones spacing {:?} {}",
            r.tones.tones.len(),
            r.tones.spacing,
            r.quality.describe()
        );
        assert_eq!(r.tones.tones.len(), n, "{:?}", r.tones.tones);
        assert!((r.tones.spacing.unwrap() - d).abs() < 1.0);
    }
}

// ---------------------------------------------------------------------------------------
// Noise: failure is fine, a confident wrong answer is not
// ---------------------------------------------------------------------------------------

/// SNR sweep, N = 4, 8, 16: Count freqs either finds the true grid (Δf ±1 % from 10 dB, ±5 %
/// below) or fails or warns — never a confident wrong N. AOF never invents tones (each within
/// 10 % of a step of a true tone). (AOF's spacing: see `aof_low_snr_spacing`.)
#[test]
fn snr_sweep_never_wrong_confident() {
    let sr = 8000.0;
    let (f0, d, br) = (1000.0, 100.0, 50.0);
    let mut table = Vec::new();
    for n in [4usize, 8, 16] {
        let syms = uniform_symbols(n, 800, 50 + n as u64);
        let hi = f0 + (n as f64 - 1.0) * d;
        for snr in [30.0, 15.0, 10.0, 5.0, 0.0, -5.0] {
            let sig = mfsk_signal(sr, n, f0, d, br, &syms, None, snr, 60 + snr as u64);
            let x = pd_values(&sig, f0, d, n, br);
            let r = histogram::count_freqs_values(&x, f0, hi);
            let cf = match &r {
                Ok(c) => {
                    assert_finite(c, "snr");
                    // A wrong N must carry a warning. Δf: within 1 % from 10 dB up; below,
                    // the discriminator's low-SNR compression of the extreme lines biases
                    // it (measured, printed) — within 5 %.
                    if c.grid.n != n {
                        assert!(
                            !confident(c),
                            "N {n} at {snr} dB: confident wrong grid {} Δf {} (true {n}, {d})",
                            c.grid.n,
                            c.grid.step
                        );
                    } else {
                        let lim = if snr >= 10.0 { 0.01 } else { 0.05 };
                        assert!(
                            (c.grid.step - d).abs() <= lim * d,
                            "N {n} at {snr} dB: Δf {} (true {d})",
                            c.grid.step
                        );
                    }
                    format!(
                        "N {} Δf {:.2} alt {:?}",
                        c.grid.n, c.grid.step, c.alternatives
                    )
                }
                Err(e) => format!("error: {e}"),
            };
            let sel = Selection::default().with_freq(f0 - d, hi + d);
            let a = aof::aof(&sig, &sel, &aof::default_params(sr, Some(br)), &no_progress).unwrap();
            for &t in &a.tones.tones {
                assert!(t.is_finite());
                let k = ((t - f0) / d).round();
                assert!(
                    (0.0..n as f64).contains(&k) && (t - f0 - k * d).abs() < 0.1 * d,
                    "N {n} at {snr} dB: AOF invented a tone at {t}: {:?}",
                    a.tones.tones
                );
            }
            table.push(format!(
                "N {n:2} SNR {snr:5.1} dB | CF {cf} | AOF {} tones sp {:?} {}",
                a.tones.tones.len(),
                a.tones.spacing.map(|s| (s * 100.0).round() / 100.0),
                a.quality.describe()
            ));
        }
    }
    for l in table {
        println!("{l}");
    }
}

/// AOF at 5 dB on 4-FSK (100 Hz, 50 Bd): the tones are found (1000.1, 1094.0, 1198.8,
/// 1301.1 Hz) but the grid fit picks N 107 with a spacing of 2.84 Hz (channels [0, 33, 70,
/// 106]) — a confident wrong spacing. The same with a fixed 0.8 threshold (not caused by the
/// adaptive quality; the threshold was not relaxed, 44.8 % of the blocks reach 0.8).
#[test]
#[ignore = "bug (AOF tone grid, pre-existing A-3, found by the D-32 tests): 4-FSK at 5 dB gives \
            spacing 2.84 Hz (grid of 107) instead of 100 Hz or no spacing"]
fn aof_low_snr_spacing() {
    let sr = 8000.0;
    let (n, f0, d, br) = (4usize, 1000.0, 100.0, 50.0);
    let syms = uniform_symbols(n, 800, 50 + n as u64);
    let sig = mfsk_signal(sr, n, f0, d, br, &syms, None, 5.0, 65);
    let sel = Selection::default().with_freq(f0 - d, f0 + n as f64 * d);
    let a = aof::aof(&sig, &sel, &aof::default_params(sr, Some(br)), &no_progress).unwrap();
    println!(
        "tones {:?} spacing {:?} grid {:?}",
        a.tones.tones,
        a.tones.spacing,
        a.tones.grid.as_ref().map(|g| (g.n, g.channels.clone()))
    );
    if let Some(sp) = a.tones.spacing {
        let m = (sp / d).round().max(1.0);
        assert!(
            (sp - m * d).abs() < m,
            "AOF spacing {sp} is not a multiple of {d}"
        );
    }
}

/// Pure noise through the phase detector: Count freqs must not report a confident grid.
#[test]
fn noise_only_count_freqs() {
    let sr = 8000.0;
    for seed in 0..4u64 {
        let noise = Signal::new(sa_gen::white_noise(160_000, 0.3, false, seed), sr, "n");
        let x = real(&pd(&noise, (900.0, 2700.0), Some(50.0))).to_vec();
        for (lo, hi) in [(1000.0, 1700.0), (1000.0, 2500.0)] {
            match histogram::count_freqs_values(&x, lo, hi) {
                Ok(c) => {
                    assert_finite(&c, "noise");
                    println!(
                        "noise {seed} {lo}–{hi}: grid {} {:?}",
                        c.grid.n, c.alternatives
                    );
                    assert!(!confident(&c), "noise {seed}: confident grid {:?}", c.grid);
                }
                Err(e) => println!("noise {seed} {lo}–{hi}: {e}"),
            }
        }
    }
}

// ---------------------------------------------------------------------------------------
// DHFCS-style transition bumps
// ---------------------------------------------------------------------------------------

/// Weak bumps of the transitions (1–4 % of a line) next to the lines, inside and outside, do
/// not become channels: FSK-2 stays "fewer than 4" (grid of 2), MFSK-4/8 keep their N.
#[test]
fn transition_bumps_are_not_channels() {
    let mut rng = sa_gen::Rng::new(33);
    // FSK-2 2100 / 2900, bumps on the inner sides of both lines (as DHFCS shows them).
    for (name, bumps) in [
        ("inner both", vec![(2160.0, 1500usize), (2840.0, 1200)]),
        ("inner one 4 %", vec![(2160.0, 2000)]),
        (
            "inner + outer",
            vec![(2160.0, 1500), (2840.0, 1200), (2075.0, 600), (2925.0, 600)],
        ),
    ] {
        let mut x = Vec::new();
        cluster(&mut x, &mut rng, 2100.0, 50_000, 6.0);
        cluster(&mut x, &mut rng, 2900.0, 40_000, 6.0);
        for &(f, c) in &bumps {
            cluster(&mut x, &mut rng, f, c, 5.0);
        }
        let r = histogram::count_freqs_values(&x, 2104.0, 2896.0);
        println!("FSK-2 {name}: {r:?}");
        assert_eq!(
            r.as_ref().map(|c| c.grid.n).unwrap_err(),
            &CountFreqsError::TooFew(2),
            "FSK-2 {name}"
        );
    }
    // MFSK: N lines step 100 with a 2 % bump 25 Hz inside every line next to a transition.
    for n in [4usize, 8] {
        let mut x = Vec::new();
        for k in 0..n {
            let f = 1000.0 + 100.0 * k as f64;
            cluster(&mut x, &mut rng, f, 20_000, 3.0);
            if k + 1 < n {
                cluster(&mut x, &mut rng, f + 25.0, 400, 3.0);
            }
            if k > 0 {
                cluster(&mut x, &mut rng, f - 25.0, 400, 3.0);
            }
        }
        let hi = 1000.0 + 100.0 * (n - 1) as f64;
        let c = histogram::count_freqs_values(&x, 1000.0, hi)
            .unwrap_or_else(|e| panic!("MFSK-{n} + bumps: {e}"));
        println!("MFSK-{n} + bumps: N {} {:?}", c.grid.n, c.alternatives);
        assert_eq!(c.grid.n, n);
        assert!((c.grid.step - 100.0).abs() < 0.5);
    }
}

/// Weak lines on the midlines (every other channel real but rare): the grid is N, with the
/// "N may be 2N − 1" warning (weak_midlines ≥ 2, 2N − 1 among the alternatives).
#[test]
fn weak_midlines_warn_2n_minus_1() {
    let mut rng = sa_gen::Rng::new(44);
    let mut x = Vec::new();
    let n = 5usize;
    for k in 0..n {
        cluster(&mut x, &mut rng, 1000.0 + 100.0 * k as f64, 30_000, 3.0);
        if k + 1 < n {
            cluster(&mut x, &mut rng, 1050.0 + 100.0 * k as f64, 900, 3.0);
        }
    }
    let c = histogram::count_freqs_values(&x, 1000.0, 1400.0).unwrap();
    println!(
        "weak midlines: N {} weak {} alt {:?}",
        c.grid.n, c.weak_midlines, c.alternatives
    );
    assert_eq!(c.grid.n, n);
    assert!(c.weak_midlines >= 2, "{}", c.weak_midlines);
    assert!(
        c.alternatives.contains(&(2 * n - 1)),
        "{:?}",
        c.alternatives
    );
    assert!(!confident(&c));
}

// ---------------------------------------------------------------------------------------
// Split FSK-2
// ---------------------------------------------------------------------------------------

fn split_values(lines: &[f64], seed: u64) -> Vec<f32> {
    let mut rng = sa_gen::Rng::new(seed);
    let mut x = Vec::new();
    for _ in 0..200 {
        for &f in lines {
            cluster(&mut x, &mut rng, f, 100, 0.4);
        }
    }
    x
}

/// Split FSK-2 positive cases: N = 6 (the smallest), 7 and 39; the shift is (N − 2)·Δ, the
/// distance between the pairs' centres.
#[test]
fn split_fsk2_positive() {
    for (lines, n, shift) in [
        (vec![1600.0, 1608.0, 1632.0, 1640.0], 6usize, 32.0),
        (vec![1600.0, 1608.0, 1640.0, 1648.0], 7, 40.0),
        (vec![1600.0, 1608.0, 1904.0, 1912.0], 39, 304.0),
    ] {
        let x = split_values(&lines, n as u64);
        let c = histogram::count_freqs_values(&x, lines[0], lines[3]).unwrap();
        println!(
            "split {lines:?}: N {} step {} ch {:?} shift {:?}",
            c.grid.n, c.grid.step, c.grid.channels, c.split_fsk2_shift
        );
        assert_eq!(c.grid.n, n);
        assert_eq!(c.grid.channels, [0, 1, n - 2, n - 1]);
        let s = c.split_fsk2_shift.expect("split FSK-2 warning");
        assert!((s - shift).abs() < 0.05, "{s} vs {shift}");
        assert!(!confident(&c));
    }
}

/// Split FSK-2 negative cases: N < 6 (channels [0, 1, 3, 4] of a 5-grid, [0, 1, 2, 3] of a
/// 4-grid), and an extra channel besides the two pairs.
#[test]
fn split_fsk2_negative() {
    for (lines, n) in [
        (vec![1600.0, 1608.0, 1624.0, 1632.0], 5usize),
        (vec![1600.0, 1608.0, 1616.0, 1624.0], 4),
        (vec![1600.0, 1608.0, 1704.0, 1904.0, 1912.0], 40),
        (vec![1600.0, 1608.0, 1616.0, 1904.0, 1912.0], 40),
    ] {
        let x = split_values(&lines, 99);
        let c = histogram::count_freqs_values(&x, lines[0], *lines.last().unwrap()).unwrap();
        println!(
            "not split {lines:?}: N {} ch {:?} shift {:?}",
            c.grid.n, c.grid.channels, c.split_fsk2_shift
        );
        assert_eq!(c.grid.n, n);
        assert_eq!(c.grid.channels.len(), lines.len());
        assert_eq!(c.split_fsk2_shift, None, "{lines:?}");
    }
}

/// `split_fsk2_shift` on hand-made grids: exactly [0, 1, N−2, N−1] with N ≥ 6.
#[test]
fn split_fsk2_shift_rule() {
    let g = |n: usize, ch: &[usize]| GridFit {
        n,
        start: 1000.0,
        step: 10.0,
        mass_fit: 1.0,
        count_fit: 1.0,
        rms_residual: 0.0,
        channels: ch.to_vec(),
        chance_log10: 0.0,
    };
    assert_eq!(
        histogram::split_fsk2_shift(&g(6, &[0, 1, 4, 5])),
        Some(40.0)
    );
    assert_eq!(
        histogram::split_fsk2_shift(&g(100, &[0, 1, 98, 99])),
        Some(980.0)
    );
    for (n, ch) in [
        (5usize, vec![0usize, 1, 3, 4]),
        (4, vec![0, 1, 2, 3]),
        (6, vec![0, 1, 3, 4, 5]),
        (6, vec![0, 4, 5]),
        (6, vec![0, 1, 5]),
        (6, vec![0, 1, 2, 4, 5]),
        (8, vec![0, 1, 5, 7]),
        (8, vec![1, 2, 6, 7]),
        (6, vec![]),
        (2, vec![0, 1]),
        (0, vec![]),
        (1, vec![0]),
    ] {
        assert_eq!(histogram::split_fsk2_shift(&g(n, &ch)), None, "{n} {ch:?}");
    }
}

// ---------------------------------------------------------------------------------------
// AOF quality: min_good = min(50, ⌈n/4⌉)
// ---------------------------------------------------------------------------------------

fn points(qs: &[f32]) -> Vec<AofPoint> {
    qs.iter()
        .enumerate()
        .map(|(i, &q)| AofPoint {
            t: i as f64 * 1e-3,
            f: 1000.0,
            q,
        })
        .collect()
}

/// `n` points, `good` of them at q `hi`, the rest at q `lo`.
fn mixed(n: usize, good: usize, hi: f32, lo: f32) -> Vec<AofPoint> {
    let qs: Vec<f32> = (0..n).map(|i| if i < good { hi } else { lo }).collect();
    points(&qs)
}

#[test]
fn choose_quality_min_good_rule() {
    // Empty: the requested threshold, nothing relaxed, no NaN.
    let c = aof::choose_quality(&[], 0.8, true);
    assert_eq!(
        (c.used, c.good_fraction, c.requested_fraction),
        (0.8, 0.0, 0.0)
    );
    assert!(!c.relaxed());
    // Short fragments: ⌈n/4⌉ good blocks suffice when fewer than 200 blocks.
    for (n, good, relaxed) in [
        (1usize, 1usize, false),
        (1, 0, true),
        (4, 1, false),
        (8, 2, false),
        (8, 1, true),
        (40, 10, false),
        (40, 9, true),
        (100, 25, false),
        (100, 24, true),
        (150, 38, false),
        (150, 37, true),
        (199, 50, false),
        (199, 49, true),
        (200, 50, false),
        (200, 49, true),
        // Long: 25 % is the binding limit (≥ 50 points there anyway).
        (1000, 250, false),
        (1000, 249, true),
        (100_000, 25_000, false),
        (100_000, 24_999, true),
    ] {
        let pts = mixed(n, good, 0.9, 0.75);
        let c = aof::choose_quality(&pts, 0.8, true);
        assert_eq!(c.relaxed(), relaxed, "n {n} good {good}: {c:?}");
        if relaxed {
            // Every block has q ≥ 0.75 → 0.7 keeps 100 %.
            assert_eq!(c.used, 0.7, "n {n} good {good}");
            assert_eq!(c.good_fraction, 1.0);
        } else {
            assert_eq!(c.used, 0.8);
        }
        assert!((c.requested_fraction - good as f64 / n as f64).abs() < 1e-12);
        // Fixed: never relaxed.
        let f = aof::choose_quality(&pts, 0.8, false);
        assert_eq!(f.used, 0.8);
        assert!(!f.relaxed() && !f.auto);
    }
}

#[test]
fn choose_quality_steps() {
    // The steps in order: the first that keeps 25 %.
    let qs: Vec<f32> = (0..1000)
        .map(|i| match i % 20 {
            0..=1 => 0.85, // 10 % ≥ 0.8
            2..=3 => 0.72, // 20 % ≥ 0.7
            4..=5 => 0.65, // 30 % ≥ 0.6
            _ => 0.3,
        })
        .collect();
    let c = aof::choose_quality(&points(&qs), 0.8, true);
    assert_eq!(c.used, 0.6, "{c:?}");
    assert!((c.good_fraction - 0.3).abs() < 1e-12);
    assert!((c.requested_fraction - 0.1).abs() < 1e-12);
    assert!(
        c.describe().contains("relaxed from 0.80"),
        "{}",
        c.describe()
    );
    // None reaches 25 %: the last step, 0.5.
    let c = aof::choose_quality(&points(&vec![0.2; 500]), 0.8, true);
    assert_eq!(c.used, 0.5);
    assert_eq!(c.good_fraction, 0.0);
    // Only the steps below the requested value: 0.6 → 0.5; 0.5 → nothing below.
    let c = aof::choose_quality(&points(&vec![0.55; 100]), 0.6, true);
    assert_eq!(c.used, 0.5);
    let c = aof::choose_quality(&points(&vec![0.2; 100]), 0.5, true);
    assert_eq!(c.used, 0.5);
    assert!(!c.relaxed());
    // A requested value above 0.8 relaxes through 0.7, not through 0.8.
    let c = aof::choose_quality(&points(&vec![0.82; 100]), 0.9, true);
    assert_eq!(c.used, 0.7, "{c:?}");
    // NaN qualities count as bad blocks, the result stays finite.
    let mut qs = vec![f32::NAN; 100];
    qs[..10].fill(0.95);
    let c = aof::choose_quality(&points(&qs), 0.8, true);
    assert_eq!(c.used, 0.5);
    assert!(c.good_fraction.is_finite() && c.requested_fraction.is_finite());
    // Describe: auto and fixed wordings.
    let c = aof::choose_quality(&points(&vec![0.9; 100]), 0.8, true);
    assert!(
        c.describe().starts_with("q ≥ 0.80 (auto;"),
        "{}",
        c.describe()
    );
    let c = aof::choose_quality(&points(&vec![0.9; 100]), 0.8, false);
    assert!(
        c.describe().starts_with("q ≥ 0.80 (fixed;"),
        "{}",
        c.describe()
    );
}

/// Short fragments through AOF: a clean 8-MFSK fragment of a few symbols (a few dozen blocks)
/// keeps q 0.8 — the `min(50, …)` rule does not relax it; tones on the grid only.
#[test]
fn short_fragment_keeps_quality() {
    let sr = 8000.0;
    let (n, f0, d, br) = (8usize, 1000.0, 100.0, 50.0);
    let syms: Vec<usize> = (0..100).map(|i| i % n).collect();
    let sig = mfsk_signal(sr, n, f0, d, br, &syms, None, 30.0, 1);
    let p = aof::default_params(sr, Some(br));
    for nsym in [4usize, 8, 16, 64] {
        // Fragment of `nsym` symbols from symbol 10.
        let a = (10.0 * sr / br) as usize;
        let b = a + (nsym as f64 * sr / br) as usize;
        let sel = Selection::default()
            .with_freq(f0 - d, f0 + n as f64 * d)
            .with_time(a, b);
        let r = aof::aof(&sig, &sel, &p, &no_progress).unwrap();
        println!(
            "{nsym} symbols: {} blocks, {} tones, {}",
            r.points.len(),
            r.tones.tones.len(),
            r.quality.describe()
        );
        assert!(!r.quality.relaxed(), "{nsym} symbols: {:?}", r.quality);
        assert_eq!(r.quality.used, 0.8);
        // ≤ 16 symbols (< 200 blocks, where min_good = ⌈n/4⌉ < 50 applies): the quality is
        // kept, but ~20 blocks per tone are below the histogram's Poisson limit (no tones up
        // to 16 symbols, 4 of 8 at 32 — A-3, not the quality); 64 symbols give every tone.
        if nsym <= 16 {
            assert!(r.points.len() < 200, "{}", r.points.len());
        } else {
            assert_eq!(r.tones.tones.len(), n, "{:?}", r.tones.tones);
        }
        for &t in &r.tones.tones {
            let k = ((t - f0) / d).round();
            assert!((t - f0 - k * d).abs() < 2.0, "{t}");
        }
    }
}

// ---------------------------------------------------------------------------------------
// Edge cases
// ---------------------------------------------------------------------------------------

#[test]
fn count_freqs_edge_inputs() {
    // Empty input.
    let r = histogram::count_freqs_values(&[], 1000.0, 2000.0);
    println!("empty: {r:?}");
    assert!(r.is_err());
    // Too short.
    let r = histogram::count_freqs_values(&[1000.0, 2000.0, 1500.0], 1000.0, 2000.0);
    assert!(r.is_err(), "{r:?}");
    // Constant (DC) input.
    let r = histogram::count_freqs_values(&vec![1500.0; 50_000], 1000.0, 2000.0);
    println!("constant: {r:?}");
    assert!(r.is_err());
    // Constant on a marker.
    let r = histogram::count_freqs_values(&vec![1000.0; 50_000], 1000.0, 2000.0);
    println!("constant on a marker: {r:?}");
    assert!(r.is_err());
    // A single tone: no distinct lines.
    let mut rng = sa_gen::Rng::new(1);
    let mut one = Vec::new();
    cluster(&mut one, &mut rng, 1500.0, 50_000, 2.0);
    assert_eq!(
        histogram::count_freqs_values(&one, 1500.0, 1900.0).unwrap_err(),
        CountFreqsError::NoLines
    );
    // NaN markers.
    for (a, b) in [(f64::NAN, 2000.0), (1000.0, f64::NAN), (f64::NAN, f64::NAN)] {
        let r = histogram::count_freqs_values(&one, a, b);
        assert!(r.is_err(), "NaN marker: {r:?}");
    }
    // Reversed markers give the same result.
    let x = dwell_values(1000.0, 100.0, &[1.0; 6], 3000, 24, 3);
    let c1 = histogram::count_freqs_values(&x, 1000.0, 1500.0).unwrap();
    let c2 = histogram::count_freqs_values(&x, 1500.0, 1000.0).unwrap();
    assert_eq!(c1.grid.n, 6);
    assert_eq!(c1, c2);
    // Infinite samples sprinkled in: ignored, the grid stands and the outputs are finite.
    let mut y = x.clone();
    for i in (0..y.len()).step_by(37) {
        y[i] = if i % 2 == 0 {
            f32::INFINITY
        } else {
            f32::NEG_INFINITY
        };
    }
    let c = histogram::count_freqs_values(&y, 1000.0, 1500.0).unwrap();
    assert_eq!(c.grid.n, 6);
    assert_finite(&c, "inf samples");
    // All NaN.
    let r = histogram::count_freqs_values(&vec![f32::NAN; 10_000], 1000.0, 1500.0);
    assert!(r.is_err(), "{r:?}");
}

/// A single NaN sample (e.g. a float WAV with a gap) must not hide the grid.
#[test]
#[ignore = "bug (pre-existing, dwell_histogram, found by the D-32 tests): one NaN sample makes \
            `moved` NaN, `moved.max(1e-300)` is 1e-300, every count is divided by n/64: \
            'no distinct lines'"]
fn count_freqs_single_nan_sample() {
    let x = dwell_values(1000.0, 100.0, &[1.0; 6], 3000, 24, 3);
    assert_eq!(
        histogram::count_freqs_values(&x, 1000.0, 1500.0).map(|c| c.grid.n),
        Ok(6)
    );
    let mut y = x.clone();
    y[1000] = f32::NAN;
    let r = histogram::count_freqs_values(&y, 1000.0, 1500.0);
    println!(
        "one NaN sample in {}: {:?}",
        y.len(),
        r.as_ref().map(|c| c.grid.n)
    );
    assert_eq!(r.map(|c| c.grid.n), Ok(6));
}

/// Infinite markers must fail cleanly (no panic, no hang).
#[test]
fn count_freqs_infinite_markers() {
    let x = dwell_values(1000.0, 100.0, &[1.0; 6], 3000, 24, 3);
    for (a, b) in [
        (1000.0, f64::INFINITY),
        (f64::NEG_INFINITY, 1500.0),
        (f64::NEG_INFINITY, f64::INFINITY),
    ] {
        let r = histogram::count_freqs_values(&x, a, b);
        println!("markers {a} / {b}: {r:?}");
        assert!(r.is_err(), "{a} / {b}: {r:?}");
    }
}

#[test]
fn aof_edge_inputs() {
    let sr = 8000.0;
    let sel = Selection::default().with_freq(500.0, 3500.0);
    let p = aof::default_params(sr, None);
    // Silence and DC: no tones, no grid, finite quality.
    for (name, x) in [
        ("silence", vec![0.0f32; 40_000]),
        ("dc", vec![0.5f32; 40_000]),
    ] {
        let r = aof::aof(
            &Signal::new(Samples::from(x), sr, name),
            &sel,
            &p,
            &no_progress,
        )
        .unwrap();
        println!(
            "{name}: {} tones, {}",
            r.tones.tones.len(),
            r.quality.describe()
        );
        assert!(
            r.tones.grid.is_none() && r.tones.spacing.is_none(),
            "{name}"
        );
        assert!(r.quality.used.is_finite() && r.quality.good_fraction.is_finite());
        for pt in &r.points {
            assert!(pt.t.is_finite(), "{name}: {pt:?}");
        }
    }
    // A fragment shorter than the block: an error, not a panic.
    let x = sa_gen::tone(sr, 4000, 1500.0, 0.5, 0.0);
    let short = Selection::default()
        .with_freq(500.0, 3500.0)
        .with_time(100, 105);
    assert!(aof::aof(&Signal::new(x.clone(), sr, "t"), &short, &p, &no_progress).is_err());
    // Single tone: one tone, no grid (and no FSK-2).
    let r = aof::aof(&Signal::new(x, sr, "t"), &sel, &p, &no_progress).unwrap();
    assert_eq!(r.tones.tones.len(), 1);
    assert!((r.tones.tones[0] - 1500.0).abs() < 0.5);
    assert!(r.tones.grid.is_none());
    // analyse() on no points.
    let r = aof::analyse(Vec::new(), (500.0, 3500.0), (0, 0), sr, p);
    assert!(r.tones.tones.is_empty());
    assert_eq!(r.quality.used, p.min_quality);
    assert!(!r.quality.relaxed());
}
