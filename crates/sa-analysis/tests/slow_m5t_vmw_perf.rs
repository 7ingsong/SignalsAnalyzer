//! Tester M5 — VMW V-5 timing, release only (`scripts/test.sh slow`; moved from `m5t_vmw.rs`,
//! where the 0.1 s budget applied only in release builds and so ran nowhere). The fast file
//! keeps a gross 0.5 s bound, loose because the shared CI runners run it in debug and are much
//! slower than a desktop.
//!
//! 10 min @ 48 kHz: one 1200 × 300 viewport raster takes < 0.1 s whatever the start, T and
//! step (the cost does not depend on the file length or on T).

use sa_analysis::fsk::vmw::{self, RasterParams};

#[test]
fn v5_viewport_raster_budget() {
    if cfg!(debug_assertions) {
        println!("v5_viewport_raster_budget: run with --release for the timing");
        return;
    }
    let n = 10 * 60 * 48_000usize;
    let mut r = sa_gen::Rng::new(2);
    let x: Vec<f32> = (0..n)
        .map(|_| (r.next_u64() >> 40) as f32 / 16_777_216.0)
        .collect();
    println!("10 min @ 48 kHz ({n} samples), viewport 1200 × 300 rows:");
    let mut worst = 0.0f64;
    for (start, t, k) in [
        (0.0, 0.001, 1u32),
        (0.0, 0.020, 1),
        (300.0, 0.108, 1),
        (0.0, 1.0, 1),
        (10.0, 0.02, 1000),
        (590.0, 0.5, 1),
    ] {
        let rp = RasterParams {
            start_s: start,
            period_s: t,
            step: k,
            rows: 300,
            width: 1200,
        };
        let _ = vmw::raster(&x, 48_000.0, &rp);
        // Best of 3 (the budget is the raster's cost, not a scheduler hiccup).
        let mut el = f64::INFINITY;
        for _ in 0..3 {
            let t0 = std::time::Instant::now();
            let img = vmw::raster(&x, 48_000.0, &rp);
            el = el.min(t0.elapsed().as_secs_f64());
            assert_eq!(img.len(), 1200 * 300);
        }
        println!(
            "  start {start:5} s T {:7.1} ms k {k:4}: {:.2} ms",
            t * 1e3,
            el * 1e3
        );
        worst = worst.max(el);
    }
    // V-5's 0.1 s holds with a wide margin: the worst viewport takes about 2–4 ms on the
    // reference Mac (release), so even the shared CI runners (about 3× slower) stay far below
    // it and no looser `CI` limit is needed.
    let limit = 0.1;
    assert!(worst < limit, "viewport raster {worst} s (limit {limit} s)");
}
