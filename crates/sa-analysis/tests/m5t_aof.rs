//! Tester M5 — AOF (A-1…A-4): BUL DIPLO-like 8-tone, RTTY 170/45.45 and 850/50, Olivia-like
//! MFSK-32/1000 Hz; spacing ±1 Hz (A-3), tone count, suggested block (A-2), progress and
//! cancel (A-4), edge cases.

mod m5t_common;

use std::ops::ControlFlow;
use std::sync::Mutex;

use m5t_common::*;
use sa_analysis::fsk::aof;
use sa_analysis::ops::OpError;
use sa_core::{Selection, Signal};
use sa_dsp::no_progress;

struct AofCase {
    name: &'static str,
    m: u32,
    shift: f64,
    br: f64,
    fc: f64,
}

fn run(c: &AofCase, snr_inband: f64, secs: f64, seed: u64) -> (aof::AofResult, sa_gen::FskParams) {
    let sr = 8000.0;
    let p = fsk_p(c.m, c.shift, c.br, sr, c.fc, secs, seed);
    let lo = sa_gen::fsk_tone(&p, 0) - c.shift / 2.0 - 2.0 * c.br;
    let hi = sa_gen::fsk_tone(&p, c.m - 1) + c.shift / 2.0 + 2.0 * c.br;
    let x = awgn_inband(&sa_gen::fsk(&p), sr, hi - lo, snr_inband, seed + 1);
    let sig = Signal::new(x, sr, c.name);
    let n = sig.info.len;
    let sel = Selection::default()
        .with_freq(lo, hi)
        .with_time(n / 20, n - n / 20);
    let ap = aof::default_params(sr, Some(c.br));
    (aof::aof(&sig, &sel, &ap, &no_progress).unwrap(), p)
}

#[test]
fn aof_reference_signals_vs_snr() {
    let cases = [
        AofCase {
            name: "BUL DIPLO 8-tone",
            m: 8,
            shift: 242.0,
            br: 240.18,
            fc: 1700.0,
        },
        AofCase {
            name: "RTTY 170/45.45",
            m: 2,
            shift: 170.0,
            br: 45.45,
            fc: 1700.0,
        },
        AofCase {
            name: "RTTY 850/50",
            m: 2,
            shift: 850.0,
            br: 50.0,
            fc: 1700.0,
        },
        AofCase {
            name: "Olivia 32/1000",
            m: 32,
            shift: 31.25,
            br: 31.25,
            fc: 1500.0,
        },
    ];
    println!("AOF (default block ⅓ symbol, step L/4), in-band SNR:");
    println!(
        "  signal              SNR  tones  spacing Hz (err)   worst tone err Hz  min elem/T  L sugg (⅓T)"
    );
    for c in &cases {
        let secs = if c.m == 32 {
            40.0
        } else if c.br < 60.0 {
            20.0
        } else {
            6.0
        };
        for snr in [10.0, 15.0, 20.0, 30.0] {
            let (r, p) = run(c, snr, secs, 31);
            let t = &r.tones;
            let sp = t.spacing.unwrap_or(f64::NAN);
            let worst = if t.tones.len() == c.m as usize {
                t.tones
                    .iter()
                    .enumerate()
                    .map(|(k, f)| (f - sa_gen::fsk_tone(&p, k as u32)).abs())
                    .fold(0.0, f64::max)
            } else {
                f64::NAN
            };
            let me = r.min_element_s.map_or(f64::NAN, |m| m * c.br);
            println!(
                "  {:18} {snr:4}  {:5}  {sp:9.3} ({:+.3})   {worst:17.3}  {me:10.3}  {:?} ({:.0})",
                c.name,
                t.tones.len(),
                sp - c.shift,
                r.suggested_block,
                8000.0 / c.br / 3.0
            );
            if snr >= 15.0 {
                assert_eq!(t.tones.len(), c.m as usize, "{} {snr}", c.name);
                // A-3: spacing ±1 Hz.
                assert!((sp - c.shift).abs() <= 1.0, "{} {snr}: {sp}", c.name);
                // A-2: min element ≈ 1 symbol, block ≈ ⅓ of it.
                assert!((me - 1.0).abs() < 0.3, "{} {snr}: {me}", c.name);
                let sb = r.suggested_block.unwrap() as f64;
                let want = 8000.0 / c.br / 3.0;
                assert!(
                    (sb - want).abs() <= 0.15 * want + 2.0,
                    "{} {snr}: {sb}",
                    c.name
                );
            }
        }
    }
}

/// Suggested block from a too-long / too-short initial block.
#[test]
fn suggested_block_from_wrong_initial_block() {
    let sr = 8000.0;
    let br = 100.0;
    let p = fsk_p(4, 150.0, br, sr, 2000.0, 8.0, 5);
    let sig = Signal::new(sa_gen::add_awgn(&sa_gen::fsk(&p), 25.0, 2), sr, "f4");
    let sel = Selection::default().with_freq(1600.0, 2400.0);
    println!("MFSK-4 100 Bd (T = 80 samples): block L → suggested L");
    for l in [8usize, 16, 27, 40, 60] {
        let ap = aof::AofParams {
            block: l,
            step: (l / 4).max(1),
            ..aof::AofParams::default()
        };
        let r = aof::aof(&sig, &sel, &ap, &no_progress).unwrap();
        println!(
            "  L {l:3}: tones {}, spacing {:?}, min element {:?} s, suggested {:?}",
            r.tones.tones.len(),
            r.tones.spacing,
            r.min_element_s,
            r.suggested_block
        );
        if l <= 40 {
            let sb = r.suggested_block.unwrap() as f64;
            assert!((sb - 80.0 / 3.0).abs() <= 6.0, "L {l}: {sb}");
        }
    }
}

#[test]
fn aof_progress_and_cancel() {
    let sr = 48_000.0;
    let p = fsk_p(8, 400.0, 400.0, sr, 6000.0, 30.0, 1);
    let sig = Signal::new(sa_gen::fsk(&p), sr, "big");
    let sel = Selection::default().with_freq(4000.0, 8000.0);
    let ap = aof::AofParams {
        block: 40,
        step: 4,
        ..aof::AofParams::default()
    };
    let seen = Mutex::new(Vec::<f32>::new());
    let prog = |f: f32| {
        seen.lock().unwrap().push(f);
        ControlFlow::Continue(())
    };
    let t0 = std::time::Instant::now();
    let r = aof::aof(&sig, &sel, &ap, &prog).unwrap();
    let el = t0.elapsed().as_secs_f64();
    let v = seen.lock().unwrap().clone();
    println!(
        "30 s @ 48 kHz, L 40 S 4: {} points in {el:.2} s, {} progress reports, last {:?}",
        r.points.len(),
        v.len(),
        v.last()
    );
    assert!(v.len() >= 5);
    assert_eq!(*v.last().unwrap(), 1.0);
    assert!(v.iter().all(|f| (0.0..=1.0).contains(f)));
    // Cancel at 50 %.
    let calls = Mutex::new(0usize);
    let cancel = |f: f32| {
        *calls.lock().unwrap() += 1;
        if f >= 0.5 {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    };
    let t0 = std::time::Instant::now();
    let e = aof::aof(&sig, &sel, &ap, &cancel);
    let ec = t0.elapsed().as_secs_f64();
    println!("cancel at 50 %: {:?} after {ec:.2} s", e.as_ref().err());
    assert!(matches!(e, Err(OpError::Cancelled)), "{:?}", e.err());
    assert!(ec < el, "cancel {ec} vs full {el}");
}

#[test]
fn aof_edge_cases() {
    let sr = 8000.0;
    let sig = Signal::new(sa_gen::tone(sr, 4000, 1000.0, 0.5, 0.0), sr, "t");
    let ap = aof::AofParams::default();
    // No H markers.
    assert!(aof::aof(&sig, &Selection::default(), &ap, &no_progress).is_err());
    // Band outside the signal kind range / empty.
    let s = Selection::default().with_freq(5000.0, 6000.0);
    assert!(aof::aof(&sig, &s, &ap, &no_progress).is_err());
    // Fragment shorter than the block.
    let s = Selection::default()
        .with_freq(800.0, 1200.0)
        .with_time(100, 120);
    assert!(aof::aof(&sig, &s, &ap, &no_progress).is_err());
    // Selection touching the end, block 4 (minimum), step 1.
    let s = Selection::default()
        .with_freq(800.0, 1200.0)
        .with_time(3900, 4000);
    let r = aof::aof(
        &sig,
        &s,
        &aof::AofParams {
            block: 4,
            step: 1,
            ..ap
        },
        &no_progress,
    )
    .unwrap();
    println!(
        "tail fragment, L 4: {} points, tones {:?}",
        r.points.len(),
        r.tones.tones
    );
    assert_eq!(r.points.len(), 97);
    // Silence and DC: no panic, no tones claimed with quality.
    for (name, x) in [("silence", vec![0.0f32; 8000]), ("dc", vec![0.3f32; 8000])] {
        let sig = Signal::new(x.into(), sr, name);
        let s = Selection::default().with_freq(500.0, 1500.0);
        let r = aof::aof(&sig, &s, &ap, &no_progress);
        println!(
            "{name}: {:?}",
            r.as_ref().map(|r| (r.points.len(), r.tones.tones.len()))
        );
        if let Ok(r) = r {
            assert!(r.tones.tones.is_empty(), "{name}: {:?}", r.tones.tones);
        }
    }
    // Clean tone, 16-sample block: within 0.01 Hz.
    let s = Selection::default().with_freq(800.0, 1200.0);
    let r = aof::aof(
        &sig,
        &s,
        &aof::AofParams {
            block: 16,
            step: 4,
            ..ap
        },
        &no_progress,
    )
    .unwrap();
    let w = |a: f64, b: f64| {
        r.points
            .iter()
            .filter(|p| p.t >= a && p.t <= b)
            .map(|p| (p.f - 1000.0).abs())
            .fold(0.0, f64::max)
    };
    let (edge, mid) = (w(0.0, 0.1).max(w(0.4, 0.5)), w(0.1, 0.4));
    println!(
        "clean 1000 Hz tone (0.5 s), L 16: worst {mid:.2e} Hz in 0.1…0.4 s, {edge:.2e} Hz in the first/last 0.1 s"
    );
    // Module docs: "a clean tone reads within 0.01 Hz even for 16-sample blocks".
    assert!(mid < 0.01, "{mid}");
    // At the record ends the band filter has no data beyond the edge (transient); report
    // how far into the record the error exceeds 0.01 Hz.
    let bad: Vec<f64> = r
        .points
        .iter()
        .filter(|p| (p.f - 1000.0).abs() > 0.01)
        .map(|p| p.t)
        .collect();
    let head = bad
        .iter()
        .copied()
        .filter(|&t| t < 0.25)
        .fold(0.0, f64::max);
    let tail = bad
        .iter()
        .copied()
        .filter(|&t| t >= 0.25)
        .fold(0.5, f64::min);
    println!(
        "  edge zone with error > 0.01 Hz: first {:.1} ms, last {:.1} ms",
        head * 1e3,
        (0.5 - tail) * 1e3
    );
    assert!(
        head < 0.05 && 0.5 - tail < 0.05,
        "edge zone {head} / {tail}"
    );
    // I/Q, negative frequencies.
    let x = sa_gen::complex_tone(sr, 8000, -1234.5, 0.5);
    let sig = Signal::new(x, sr, "iq");
    let s = Selection::default().with_freq(-1500.0, -1000.0);
    let r = aof::aof(
        &sig,
        &s,
        &aof::AofParams {
            block: 32,
            step: 8,
            ..ap
        },
        &no_progress,
    )
    .unwrap();
    println!("I/Q tone −1234.5 Hz: tones {:?}", r.tones.tones);
    assert_eq!(r.tones.tones.len(), 1);
    assert!((r.tones.tones[0] + 1234.5).abs() < 0.01);
}
