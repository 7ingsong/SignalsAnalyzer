//! U-9 timing of the band-limited (Kaiser-windowed sinc) reconstruction, release only
//! (`scripts/test.sh slow`; moved from `u9t_sinc_golden.rs`, where the 3 ms budget applied
//! only in release builds and so ran nowhere). The fast file keeps a gross 50 ms bound, loose
//! because the shared CI runners run it in debug and are much slower than a desktop.
//!
//! A strongly zoomed plot redraws every frame: one call over 4000 px at the 4 px / sample
//! threshold (1000 samples, 4 points each → 4001 points) and the non-grid `sinc_fill` case
//! take < 3 ms each, the FSK trace case (view ± one span: 12001 points) < 9 ms.

use std::time::Instant;

use sa_dsp::sinc::{sinc_fill, sinc_fill_grid};

#[test]
fn u9_timing_4000_px_at_threshold() {
    if cfg!(debug_assertions) {
        println!("u9_timing_4000_px_at_threshold: run with --release for the timing");
        return;
    }
    let x: Vec<f32> = sa_gen::add_awgn(&sa_gen::tone(48_000.0, 200_000, 5000.0, 0.5, 0.0), 20.0, 3)
        .as_real()
        .unwrap()
        .to_vec();
    let mut out = vec![0.0f32; 4001];
    let mut big = vec![0.0f32; 3 * 4000 + 1];
    // Warm the kernel table.
    sinc_fill_grid(x.len(), |i| x[i], 1000, 4, &mut out);
    let reps = 50;
    let t0 = Instant::now();
    for r in 0..reps {
        sinc_fill_grid(x.len(), |i| x[i], 50_000 + r, 4, &mut out);
    }
    let one = t0.elapsed().as_secs_f64() / reps as f64;
    let t0 = Instant::now();
    for r in 0..reps {
        sinc_fill_grid(x.len(), |i| x[i], 50_000 + r, 4, &mut big);
    }
    let three = t0.elapsed().as_secs_f64() / reps as f64;
    let t0 = Instant::now();
    for r in 0..reps {
        sinc_fill(x.len(), |i| x[i], 70_000.3 + r as f64, 0.25, &mut out);
    }
    let fill = t0.elapsed().as_secs_f64() / reps as f64;
    println!(
        "sinc 4001 points: grid {:.3} ms, 12001 points {:.3} ms, fill {:.3} ms",
        one * 1e3,
        three * 1e3,
        fill * 1e3,
    );
    // U-9's 3 ms holds with a wide margin: about 0.15 ms (grid, fill) and 0.35 ms (12001
    // points) on the reference Mac (release), so even the shared CI runners (about 3× slower)
    // stay far below it and no looser `CI` limit is needed.
    let limit = 3e-3;
    assert!(one < limit, "4001 points took {:.3} ms", one * 1e3);
    assert!(
        fill < limit,
        "sinc_fill 4001 points took {:.3} ms",
        fill * 1e3
    );
    assert!(
        three < 3.0 * limit,
        "12001 points took {:.3} ms",
        three * 1e3
    );
}
