//! Tester U-26 — input filter of the FSK-2 / MFSK dem (analysis layer):
//! `demodulate_at` on a crop equals `demodulate` on the record (fractional symbol offsets,
//! offset 0, selections touching the record start / end, auto phase (phase-only and Track) and manual phase, FSK-2 and
//! MFSK-4); `filter_input` + `demodulate_at` equals the whole-record filter + `demodulate`;
//! range checks at the boundaries (LPF 1 Hz … 0.49·Fd, RRC 5 Hz … 0.6·Fd, Br ≥ SR/4096,
//! α 0.05 … 1, NaN / ∞ / invalid SR), degenerate inputs (empty, 1 sample, NaN samples, empty
//! or out-of-record selection), cancellation inside a long LPF pass.

mod m5t_common;

use m5t_common::*;
use sa_analysis::fsk::{
    self, FskDemodParams, FskDemodResult, InputFilter, demodulate, demodulate_at, filter_input,
};
use sa_analysis::ops::OpError;
use sa_core::{Samples, Selection, Signal};
use sa_dsp::no_progress;
use std::f64::consts::TAU;
use std::ops::ControlFlow;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

const SR: f64 = 8000.0;

/// Noisy FSK (`levels`, `baud`) through the phase detector without LPF: (record, lo, hi).
fn pd_record(levels: u32, baud: f64, shift: f64, len_s: f64, seed: u64) -> (Signal, f64, f64) {
    let p = fsk_p(levels, shift, baud, SR, 2000.0, len_s, seed);
    let x = sa_gen::add_awgn(&sa_gen::fsk(&p), 15.0, seed + 1);
    let tones: Vec<f64> = (0..levels).map(|s| sa_gen::fsk_tone(&p, s)).collect();
    let band = (tones[0] - shift, tones[levels as usize - 1] + shift);
    let d = pd_full(&Signal::new(x, SR, "fsk"), band, None, None, true);
    // Discriminator output in Hz: levels at the tones.
    (d.signal, tones[0], tones[levels as usize - 1])
}

fn crop(rec: &Signal, a: usize, b: usize) -> Signal {
    let v = rec.samples.as_real().unwrap();
    Signal::new(v[a..b].to_vec().into(), rec.info.sample_rate, "crop")
}

/// Largest differences between the record and the crop runs: (instants in samples, values
/// relative, timing phase in symbols, track φ in rad).
#[derive(Default, Debug, Clone, Copy)]
struct Dev {
    inst: f64,
    val: f64,
    phase: f64,
    track: f64,
}

impl Dev {
    fn max(self, o: Dev) -> Dev {
        Dev {
            inst: self.inst.max(o.inst),
            val: self.val.max(o.val),
            phase: self.phase.max(o.phase),
            track: self.track.max(o.track),
        }
    }
}

/// Everything the dem shows, compared between the record and the crop runs: the discrete
/// results (range, parameters, symbols, counts) must be identical, the continuous ones within
/// a sub-sample tolerance (the auto clock estimate is computed from the crop's own sample 0,
/// so float rounding differs slightly).
fn assert_same(a: &FskDemodResult, b: &FskDemodResult, what: &str) -> Dev {
    assert_eq!(b.range, a.range, "{what}: range");
    assert_eq!(b.params, a.params, "{what}: params");
    assert_eq!(b.symbols, a.symbols, "{what}: symbols");
    assert_eq!(b.instants.len(), a.instants.len(), "{what}: instants");
    let mut d = Dev::default();
    for (x, y) in a.instants.iter().zip(&b.instants) {
        d.inst = d.inst.max((x - y).abs());
    }
    assert_eq!(b.values.len(), a.values.len(), "{what}: values");
    for (x, y) in a.values.iter().zip(&b.values) {
        d.val = d.val.max(f64::from((x - y).abs() / (1.0 + x.abs())));
    }
    assert_eq!(b.lines, a.lines, "{what}: lines");
    assert_eq!(b.threshold, a.threshold, "{what}: threshold");
    let dph = (a.timing.phase - b.timing.phase).rem_euclid(1.0);
    d.phase = dph.min(1.0 - dph);
    assert!(
        (a.timing.br_tracked - b.timing.br_tracked).abs() < 1e-6 * a.timing.br_tracked.max(1.0),
        "{what}: tracked Br {} vs {}",
        a.timing.br_tracked,
        b.timing.br_tracked
    );
    assert_eq!(a.timing.track.len(), b.timing.track.len(), "{what}: track");
    for (x, y) in a.timing.track.iter().zip(&b.timing.track) {
        assert!(
            (x.0 - y.0).abs() < 1e-3,
            "{what}: track time {x:?} vs {y:?}"
        );
        let e = (x.1 - y.1).rem_euclid(TAU);
        d.track = d.track.max(e.min(TAU - e));
    }
    // Tolerances: 1e-2 sample on the instants (≈1e-4 symbol: the record run's clock estimate
    // at large sample indices rounds more), 1e-3 relative on the values, 1e-4 symbol on the
    // timing phase.
    assert!(
        d.inst < 1e-2,
        "{what}: instants differ by {} samples",
        d.inst
    );
    assert!(d.val < 1e-3, "{what}: values differ by {}", d.val);
    assert!(
        d.phase < 1e-4,
        "{what}: timing phase differs by {} symbol",
        d.phase
    );
    assert!(d.track < 1e-3, "{what}: track φ differs by {} rad", d.track);
    d
}

/// Item 1: `demodulate_at(crop, offset)` = `demodulate(record)` for many crops: offsets of a
/// fractional number of symbols, offset 0, the crop starting exactly at the V marker, crop
/// ends at the marker / beyond it / at the record end, selections touching the record start
/// and end; auto phase and manual phases 0, 0.37, 0.999; FSK-2 (75 Bd, 106.67 samples per
/// symbol) and MFSK-4 (100 Bd, 80 samples per symbol).
#[test]
fn demodulate_at_equals_the_record() {
    let mut n = 0;
    let (mut dev_auto, mut dev_manual) = (Dev::default(), Dev::default());
    for (levels, baud, shift) in [(2u32, 75.0, 200.0), (4, 100.0, 100.0)] {
        let (rec, lo, hi) = pd_record(levels, baud, shift, 10.0, u64::from(levels) * 7);
        let len = rec.info.len;
        assert_eq!(len, 80_000);
        // (selection, crop start, crop end)
        let mut cases: Vec<((usize, usize), usize, usize)> = Vec::new();
        for off in [0, 1, 37, 106, 17_333, 19_960, 19_999, 20_000] {
            for end in [60_000, 63_001, len] {
                cases.push(((20_000, 60_000), off, end));
            }
        }
        // Touching the record start (offset 0) and end (crop to the record end).
        cases.push(((0, 30_000), 0, 30_000));
        cases.push(((0, 30_000), 0, 35_123));
        for off in [50_000, 49_000, 47_777] {
            cases.push(((50_000, len), off, len));
        }
        // Selection beyond the record end (clamped by both).
        cases.push(((70_000, len + 5_000), 69_001, len));
        for &((s, e), a, b) in &cases {
            let sel = Selection::default().with_time(s, e);
            let c = crop(&rec, a, b);
            // Auto phase without and with Track (None), manual phases.
            for (phase, track) in [
                (None, false),
                (None, true),
                (Some(0.0), false),
                (Some(0.37), false),
                (Some(0.999), false),
            ] {
                let mut dp = FskDemodParams::new(baud, levels, lo, hi);
                dp.auto_phase = phase.is_none();
                dp.track = track;
                dp.phase = phase.unwrap_or(0.21);
                let r0 = demodulate(&rec, &sel, &dp, &no_progress).unwrap();
                let r1 = demodulate_at(&c, a, &sel, &dp, &no_progress).unwrap();
                let what =
                    format!("M{levels} sel {s}..{e} crop {a}..{b} phase {phase:?} track {track}");
                assert!(
                    r0.symbols.len() > 50,
                    "{what}: {} symbols",
                    r0.symbols.len()
                );
                let d = assert_same(&r0, &r1, &what);
                if phase.is_some() {
                    dev_manual = dev_manual.max(d);
                } else {
                    dev_auto = dev_auto.max(d);
                }
                n += 1;
            }
        }
    }
    eprintln!(
        "demodulate_at = demodulate in {n} cases; max deviation auto {dev_auto:?}, manual {dev_manual:?}"
    );
}

/// Item 1b: ▶F as the app runs it: `filter_input` (V fragment + margin) then `demodulate_at`
/// equals the whole record filtered and demodulated (same symbols and instants) for the LPF
/// and the RRC, with selections in the middle and touching either end, all timing modes (phase-only, Track, manual).
#[test]
fn filtered_crop_equals_whole_record_filter() {
    let (rec, lo, hi) = pd_record(2, 75.0, 200.0, 10.0, 21);
    let len = rec.info.len;
    let mut worst = 0.0f64;
    for f in [
        InputFilter::Lpf { cutoff: 75.0 },
        InputFilter::Lpf { cutoff: 1.0 },
        InputFilter::Rrc {
            br: 75.0,
            alpha: 0.5,
        },
        InputFilter::Rrc {
            br: 75.0,
            alpha: 0.05,
        },
    ] {
        let whole = filter_input(&rec, &Selection::default(), &f, &no_progress).unwrap();
        assert_eq!(whole.offset, 0);
        assert_eq!(whole.signal.info.len, len);
        for (s, e) in [
            (20_000, 60_000),
            (0, 25_000),
            (55_000, len),
            (33_333, 33_333 + 2_000),
        ] {
            let sel = Selection::default().with_time(s, e);
            let part = filter_input(&rec, &sel, &f, &no_progress).unwrap();
            let m = f.margin(SR);
            assert_eq!(part.offset, s.saturating_sub(m), "{f:?}");
            assert_eq!(
                part.offset + part.signal.info.len,
                (e + m).min(len),
                "{f:?}"
            );
            assert_eq!(part.signal.samples.len(), part.signal.info.len);
            for (auto, track) in [(true, false), (true, true), (false, false)] {
                let mut dp = FskDemodParams::new(75.0, 2, lo, hi);
                dp.auto_phase = auto;
                dp.track = track;
                dp.phase = 0.6;
                let r0 = demodulate(&whole.signal, &sel, &dp, &no_progress).unwrap();
                let r1 = demodulate_at(&part.signal, part.offset, &sel, &dp, &no_progress).unwrap();
                let what = format!("{f:?} sel {s}..{e} auto {auto} track {track}");
                assert_eq!(r1.range, r0.range, "{what}");
                assert_eq!(r1.symbols, r0.symbols, "{what}");
                let d = r0
                    .instants
                    .iter()
                    .zip(&r1.instants)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0, f64::max);
                assert!(d < 1e-3, "{what}: instants differ by {d} samples");
                worst = worst.max(d);
            }
        }
    }
    eprintln!("filtered crop vs whole-record filter: instants differ by ≤ {worst:.2e} samples");
}

fn lpf(c: f64) -> InputFilter {
    InputFilter::Lpf { cutoff: c }
}
fn rrc(br: f64, alpha: f64) -> InputFilter {
    InputFilter::Rrc { br, alpha }
}

/// Item 3: Range checks at the boundaries.
#[test]
fn boundaries_of_the_values() {
    let sr = SR;
    // LPF: 1 Hz … 0.49·Fd.
    assert!(lpf(1.0).check(sr).is_ok());
    assert!(lpf(0.999_999).check(sr).is_err());
    assert!(lpf(0.49 * sr).check(sr).is_ok());
    assert!(lpf(0.49 * sr + 1e-6).check(sr).is_err());
    assert!(lpf(0.49 * sr + 0.01).check(sr).is_err());
    assert!(lpf(sr / 2.0).check(sr).is_err());
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let e = lpf(bad).check(sr).unwrap_err();
        assert!(e.starts_with("LPF cut-off must be"), "{bad}: {e}");
    }
    // RRC Br: 5 Hz … 0.6·Fd (the dem's own Br limit).
    assert!(rrc(5.0, 0.5).check(sr).is_ok());
    assert!(rrc(4.999, 0.5).check(sr).is_err());
    assert!(rrc(sr / 2.0 + 1.0, 0.5).check(sr).is_ok());
    assert!(rrc(0.6 * sr, 0.5).check(sr).is_ok());
    assert!(rrc(0.6 * sr + 1e-6, 0.5).check(sr).is_err());
    for bad in [0.0, -75.0, f64::NAN, f64::INFINITY] {
        let e = rrc(bad, 0.5).check(sr).unwrap_err();
        assert!(e.starts_with("RRC Br must be"), "{bad}: {e}");
    }
    // α: 0.05 … 1 (0 and above 1 refused).
    assert!(rrc(75.0, 0.05).check(sr).is_ok());
    assert!(rrc(75.0, 1.0).check(sr).is_ok());
    for bad in [0.0, 0.049, 1.000_001, -0.5, f64::NAN] {
        let e = rrc(75.0, bad).check(sr).unwrap_err();
        assert!(e.contains("roll-off"), "α {bad}: {e}");
    }
    // Br ≥ SR/4096 (16 symbols in 65 537 taps): at 96 kHz the limit is 23.4375 Bd.
    let hi_sr = 96_000.0;
    assert!(rrc(hi_sr / 4096.0, 0.5).check(hi_sr).is_ok());
    let e = rrc(hi_sr / 4096.0 * 0.999, 0.5).check(hi_sr).unwrap_err();
    assert!(e.starts_with("Br too low for this sample rate"), "{e}");
    // Invalid sample rates.
    for bad_sr in [0.0, -8000.0, f64::NAN, f64::INFINITY] {
        assert!(lpf(100.0).check(bad_sr).is_err(), "sr {bad_sr}");
        assert!(rrc(75.0, 0.5).check(bad_sr).is_err(), "sr {bad_sr}");
    }
    // Extreme sample rates: 100 MHz accepts 1 Hz … 49 MHz; at 8 kHz the RRC floor is 5 Hz.
    assert!(lpf(1.0).check(100e6).is_ok());
    assert!(lpf(49e6).check(100e6).is_ok());
    assert!(lpf(49.1e6).check(100e6).is_err());
    assert!(rrc(50e6, 1.0).check(100e6).is_ok());
    assert!(rrc(60e6, 1.0).check(100e6).is_ok());
    assert!(rrc(60.1e6, 1.0).check(100e6).is_err());
}

fn noise_sig(n: usize, sr: f64, seed: u64) -> Signal {
    Signal::new(sa_gen::white_noise(n, 100.0, false, seed), sr, "n")
}

/// Item 3b: The filters actually run at the boundary values: output finite, same length as the
/// crop, DC kept (zero-phase, DC gain 1); LPF at 0.49·Fd is close to the input; LPF at 1 Hz
/// keeps only the mean; RRC at Fd/2 (2 samples per symbol) and at α 0.05 / 1.
#[test]
fn filters_run_at_the_boundaries() {
    let n = 40_000;
    let base = noise_sig(n, SR, 3);
    let v0 = base.samples.as_real().unwrap();
    // Input with a DC of +50.
    let x: Vec<f32> = v0.iter().map(|&v| v + 50.0).collect();
    let s = Signal::new(x.clone().into(), SR, "dc");
    let mean = |v: &[f32]| v.iter().map(|&x| f64::from(x)).sum::<f64>() / v.len() as f64;
    let rms_diff = |a: &[f32], b: &[f32]| {
        (a.iter()
            .zip(b)
            .map(|(x, y)| f64::from(x - y).powi(2))
            .sum::<f64>()
            / a.len() as f64)
            .sqrt()
    };
    for f in [
        lpf(1.0),
        lpf(0.49 * SR),
        rrc(5.0, 0.5),
        rrc(SR / 2.0, 0.5),
        rrc(75.0, 0.05),
        rrc(75.0, 1.0),
    ] {
        let y = filter_input(&s, &Selection::default(), &f, &no_progress).unwrap();
        let v = y.signal.samples.as_real().unwrap();
        assert_eq!(v.len(), n, "{f:?}");
        assert!(v.iter().all(|x| x.is_finite()), "{f:?}: finite");
        let m = mean(v);
        assert!((m - 50.0).abs() < 5.0, "{f:?}: DC {m}");
        match f {
            InputFilter::Lpf { cutoff: 1.0 } => {
                // Only the mean (and a 1 Hz wander) is left, away from the record edges (the
                // IIR's reflected padding pivots on the noisy end samples: a transient of
                // ~1/fc = 1 s at each end, W-3 behaviour).
                let mid = &v[12_000..28_000];
                let sd = rms_diff(mid, &vec![50.0; mid.len()]);
                let edge = rms_diff(&v[..4_000], &[50.0; 4_000]);
                eprintln!("LPF 1 Hz: residual {sd:.2} in the middle, {edge:.2} in the first 0.5 s");
                assert!(sd < 3.0, "LPF 1 Hz: residual {sd}");
            }
            InputFilter::Lpf { .. } => {
                // 0.49·Fd: the white noise passes almost unchanged (a 2nd-order zero-phase
                // Butterworth at 0.49·Fd removes little).
                let d = rms_diff(v, &x);
                assert!(d < 0.3 * 100.0, "LPF 0.49·Fd: changed by {d} RMS");
            }
            _ => {}
        }
    }
    // 100 MHz record, LPF at 1 Hz: the margin (10 s) is larger than the record: the whole
    // record is filtered (offset 0) and nothing panics.
    let big = noise_sig(200_000, 100e6, 5);
    let sel = Selection::default().with_time(50_000, 60_000);
    let y = filter_input(&big, &sel, &lpf(1.0), &no_progress).unwrap();
    assert_eq!(y.offset, 0);
    assert_eq!(y.signal.info.len, 200_000);
    assert_eq!(y.signal.info.sample_rate, 100e6);
}

/// Item 3c: Degenerate inputs: empty record, one / two samples, an empty or out-of-record V
/// fragment (= the whole record, as the dem does), NaN samples. No panic; what comes out is
/// consistent.
#[test]
fn degenerate_inputs() {
    for f in [lpf(100.0), rrc(75.0, 0.5)] {
        // Empty record.
        let e = Signal::new(Vec::<f32>::new().into(), SR, "e");
        let y = filter_input(&e, &Selection::default(), &f, &no_progress);
        match y {
            Ok(y) => {
                assert_eq!(y.offset, 0);
                assert_eq!(y.signal.samples.len(), 0, "{f:?}");
                assert_eq!(y.signal.info.len, 0);
            }
            Err(e) => assert!(matches!(e, OpError::Invalid(_)), "{f:?}: {e:?}"),
        }
        // One and two samples.
        for n in [1usize, 2, 3] {
            let s = Signal::new(vec![7.0f32; n].into(), SR, "s");
            let y = filter_input(&s, &Selection::default(), &f, &no_progress).unwrap();
            let v = y.signal.samples.as_real().unwrap();
            assert_eq!(v.len(), n, "{f:?} n {n}");
            assert!(v.iter().all(|x| x.is_finite()), "{f:?} n {n}");
            if matches!(f, InputFilter::Lpf { .. }) {
                // The IIR's padding keeps a constant exactly; the FIR RRC pads with zeros
                // (U-24), so a few samples are not a constant to it.
                for &x in v.iter() {
                    assert!((x - 7.0).abs() < 1e-3, "{f:?} n {n}: {x} (DC kept)");
                }
            }
        }
        // Empty V fragment and one beyond the record: the whole record, as `demodulate`.
        let s = noise_sig(20_000, SR, 9);
        for sel in [
            Selection::default().with_time(5_000, 5_000),
            Selection::default().with_time(30_000, 40_000),
        ] {
            let y = filter_input(&s, &sel, &f, &no_progress).unwrap();
            assert_eq!(y.offset, 0, "{f:?} {sel:?}");
            assert_eq!(y.signal.info.len, 20_000, "{f:?} {sel:?}");
        }
        // Selection touching the start and the end of the record.
        let m = f.margin(SR);
        let y = filter_input(
            &s,
            &Selection::default().with_time(0, 1_000),
            &f,
            &no_progress,
        )
        .unwrap();
        assert_eq!(y.offset, 0);
        assert_eq!(y.signal.info.len, (1_000 + m).min(20_000));
        let y = filter_input(
            &s,
            &Selection::default().with_time(19_000, 20_000),
            &f,
            &no_progress,
        )
        .unwrap();
        assert_eq!(y.offset, 19_000usize.saturating_sub(m));
        assert_eq!(y.offset + y.signal.info.len, 20_000);
    }
}

/// Item 3d: NaN samples in the dem input: the filter must not panic or hang. Reports how far the
/// NaNs spread (an IIR/FIR propagates them; this is documented, not a requirement).
#[test]
fn nan_samples_do_not_panic() {
    let s = noise_sig(40_000, SR, 11);
    let mut v = s.samples.as_real().unwrap().to_vec();
    v[20_000] = f32::NAN;
    let s = Signal::new(v.into(), SR, "nan");
    for f in [lpf(100.0), rrc(75.0, 0.5)] {
        let t0 = Instant::now();
        let y = filter_input(&s, &Selection::default(), &f, &no_progress).unwrap();
        assert!(t0.elapsed() < Duration::from_secs(10));
        let out = y.signal.samples.as_real().unwrap();
        let nan = out.iter().filter(|x| x.is_nan()).count();
        eprintln!(
            "{f:?}: one NaN input sample → {nan} NaN output samples of {}",
            out.len()
        );
        // The dem on it must not panic either.
        let dp = FskDemodParams::new(75.0, 2, -100.0, 100.0);
        let _ = demodulate_at(
            &y.signal,
            y.offset,
            &Selection::default(),
            &dp,
            &no_progress,
        );
    }
}

/// Item 4: Cancellation inside a long LPF pass (iir::run checks every 65 536 samples): a 16 M
/// sample record, cancelled from another thread 30 ms after the start, stops within a short
/// time (not at the end of the pass); a callback that stops at its first call stops after at
/// most one chunk. The progress values are in 0…1 and increasing.
#[test]
fn cancel_during_a_long_lpf() {
    let n = 16_000_000;
    let s = noise_sig(n, 1e6, 13);
    let f = lpf(10.0);
    // Reference: the uncancelled run's duration.
    let t0 = Instant::now();
    let calls = AtomicUsize::new(0);
    let last = std::sync::Mutex::new(-1.0f32);
    let mono = AtomicBool::new(true);
    let log = |p: f32| {
        calls.fetch_add(1, Ordering::Relaxed);
        let mut l = last.lock().unwrap();
        if !(0.0..=1.0).contains(&p) || p < *l {
            mono.store(false, Ordering::Relaxed);
        }
        *l = p;
        ControlFlow::Continue(())
    };
    let full = filter_input(&s, &Selection::default(), &f, &log).unwrap();
    let t_full = t0.elapsed();
    assert_eq!(full.signal.info.len, n);
    let c = calls.load(Ordering::Relaxed);
    assert!(c >= 2 * (n / 65_536), "{c} progress calls");
    assert!(mono.load(Ordering::Relaxed), "progress in 0…1, increasing");
    eprintln!("LPF of {n} samples: {t_full:?}, {c} progress calls");

    // Stop at the first call: at most one chunk was filtered.
    let first = AtomicUsize::new(0);
    let stop = |_: f32| {
        first.fetch_add(1, Ordering::Relaxed);
        ControlFlow::Break(())
    };
    let t0 = Instant::now();
    let r = filter_input(&s, &Selection::default(), &f, &stop);
    let t_stop = t0.elapsed();
    assert!(matches!(r, Err(OpError::Cancelled)), "{r:?}");
    assert_eq!(first.load(Ordering::Relaxed), 1);
    eprintln!("stopped at the first check after {t_stop:?}");

    // Cancelled from another thread after 30 ms.
    let flag = AtomicBool::new(false);
    let cancelled_at = std::sync::Mutex::new(None::<Instant>);
    let prog = |_: f32| {
        if flag.load(Ordering::Relaxed) {
            if cancelled_at.lock().unwrap().is_none() {
                *cancelled_at.lock().unwrap() = Some(Instant::now());
            }
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    };
    let (r, t_set) = std::thread::scope(|sc| {
        let h = sc.spawn(|| filter_input(&s, &Selection::default(), &f, &prog));
        std::thread::sleep(Duration::from_millis(30));
        let t_set = Instant::now();
        flag.store(true, Ordering::Relaxed);
        (h.join().unwrap(), t_set)
    });
    let lag = Instant::now() - t_set;
    assert!(matches!(r, Err(OpError::Cancelled)), "{r:?}");
    eprintln!("cancelled 30 ms in: returned {lag:?} after the flag (full run {t_full:?})");
    assert!(
        lag < Duration::from_millis(500).max(t_full / 4),
        "cancel took {lag:?} (full run {t_full:?})"
    );
}

/// The filtered crop keeps the record's sample rate and metadata, and the source signal is
/// not modified (▶F works on a copy of the fragment).
#[test]
fn source_unchanged_and_info_kept() {
    let s = noise_sig(30_000, SR, 17);
    let before = s.samples.clone();
    let sel = Selection::default().with_time(10_000, 20_000);
    for f in [lpf(200.0), rrc(100.0, 0.35)] {
        let y = filter_input(&s, &sel, &f, &no_progress).unwrap();
        assert_eq!(s.samples, before);
        assert_eq!(y.signal.info.sample_rate, SR);
        assert_eq!(y.signal.info.len, y.signal.samples.len());
        assert!(matches!(y.signal.samples, Samples::Real(_)));
    }
    // I/Q refused, nothing changes.
    let z = Signal::new(sa_gen::complex_tone(SR, 4000, 100.0, 1.0), SR, "z");
    let e = filter_input(&z, &sel, &lpf(100.0), &no_progress).unwrap_err();
    assert!(matches!(e, OpError::Invalid(_)));
    // Labels at extreme values.
    assert_eq!(lpf(1.0).label(), "LPF 1.00 Hz");
    assert_eq!(rrc(5.0, 0.05).label(), "RRC Br 5.00, α 0.05");
    let _ = fsk::input_filter::DEFAULT_ALPHA;
}
