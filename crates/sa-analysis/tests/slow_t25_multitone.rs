//! T-25 Multitone grid: the golden sweep — N 16 / 66 / 128, K 1 / 4 / 8 / random 6…9, at
//! 8000 / 11025 / 48000 Hz, Br 20…200, with a carrier offset, SNR 10…40 dB.

mod t25_common;

use sa_analysis::multitone::Verdict;
use sa_core::Selection;
use t25_common::*;

/// Br per (sample rate, N): the grid N·Br must fit below Nyquist.
fn br_for(sr: f64, n: usize) -> f64 {
    match (sr as u32, n) {
        (8000, 16) => 200.0,
        (8000, 66) => 47.0,
        (8000, 128) => 25.0,
        (11025, 16) => 120.0,
        (11025, 66) => 11025.0 / 234.0,
        (11025, 128) => 35.0,
        (48000, 16) => 200.0,
        (48000, 66) => 187.5,
        _ => 150.0,
    }
}

#[test]
fn golden_sweep() {
    let mut failures = Vec::new();
    let mut case = 0u64;
    for sr in [8000.0, 11025.0, 48000.0] {
        for n in [16usize, 66, 128] {
            for k in [(1usize, 1usize), (4, 4), (8, 8), (6, 9)] {
                case += 1;
                if std::env::var("T25_CASE").is_ok_and(|c| c != case.to_string()) {
                    continue;
                }
                let br = br_for(sr, n);
                // ≥ 250 symbols (Br to 1e-4), at least 2 s.
                let secs = (250.0 / br).max(2.0);
                let first = 200.0 + 0.37 * br;
                let mut p = grid(sr, n, first, br, k, secs);
                p.offset_hz = 3.3;
                p.seed = case;
                let snr = [20.0, 30.0, 40.0][(case % 3) as usize];
                let x = samples(&p, Some(snr));
                let t0 = std::time::Instant::now();
                let r = analyse(x, sr, Selection::default());
                // Grid offset error, fraction of the spacing (module docs: ≤ 0.5 %).
                let g = (p.tone_freq(0) / p.baud).rem_euclid(1.0);
                let d_off = (r.grid_offset_frac - g + 0.5).rem_euclid(1.0) - 0.5;
                eprintln!(
                    "case {case}: {:.2} s, Br {:.4}, offset error {:.4} %",
                    t0.elapsed().as_secs_f64(),
                    r.br,
                    100.0 * d_off
                );
                let tag = format!("sr {sr} N {n} K {k:?} Br {br} SNR {snr}");
                let res = std::panic::catch_unwind(|| {
                    check_grid(&p, &r, 1e-4);
                    check_k(&p, &r);
                    assert!(d_off.abs() < 0.006, "grid offset error {d_off}");
                    let acc = matrix_accuracy(&p, &r);
                    assert!(acc >= 0.99, "matrix accuracy {acc}");
                    if k.1 == 1 {
                        assert_eq!(r.verdict, Verdict::SingleTone);
                        assert!(!r.confident);
                    } else {
                        assert_eq!(r.verdict, Verdict::Grid);
                        assert!(r.confident, "confidence {}", r.confidence);
                    }
                });
                if res.is_err() {
                    failures.push(tag);
                }
            }
        }
    }
    assert!(failures.is_empty(), "failed: {failures:#?}");
}

/// 10 dB SNR (full band): T and Br stay within 2e-4, most cells right.
#[test]
fn low_snr_sweep() {
    let mut failures = Vec::new();
    for (i, (sr, n, k)) in [
        (8000.0, 16usize, (4usize, 4usize)),
        (11025.0, 66, (6, 9)),
        (48000.0, 66, (8, 8)),
    ]
    .into_iter()
    .enumerate()
    {
        let br = br_for(sr, n);
        let mut p = grid(sr, n, 300.0, br, k, (300.0 / br).max(3.0));
        p.seed = 100 + i as u64;
        let r = analyse(samples(&p, Some(10.0)), sr, Selection::default());
        let res = std::panic::catch_unwind(|| {
            check_grid(&p, &r, 2e-4);
            let acc = matrix_accuracy(&p, &r);
            assert!(acc >= 0.97, "matrix accuracy {acc}");
        });
        if res.is_err() {
            failures.push(format!("sr {sr} N {n} K {k:?}"));
        }
    }
    assert!(failures.is_empty(), "failed: {failures:#?}");
}
