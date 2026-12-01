//! Tester M6 — O-1 runtime: Find CT on a 30 s record at 8 kHz within the 4–6 s target.
//!
//! Kept in its own test binary: cargo runs test binaries one after another, so no other test
//! of the suite competes for the cores (Find CT is parallel; inside `m6_ofdm_qa` it measured
//! 16–25 s under the load of the other tests vs < 1 s alone). The minimum of 3 runs is taken
//! so a transient load from outside the test process does not fail it either. Asserted in
//! release builds only (debug builds are not representative).

use std::time::Instant;

use sa_analysis::ofdm::{self, CtParams};
use sa_core::{Selection, Signal};
use sa_dsp::no_progress;
use sa_gen::{OfdmParams, add_awgn};

/// O-1 target: Find CT ≤ 6 s (min of 3 runs) on 30 s at 8 / 12 kHz, Br 5–400 Bd.
#[test]
fn find_ct_runtime_30s() {
    let mut worst = 0.0f64;
    for (name, p) in [
        ("WinDRM", OfdmParams::windrm(8000.0).with_duration(30.0)),
        ("MIL-39", OfdmParams::mil39(8000.0).with_duration(30.0)),
        ("DRM@12k", OfdmParams::drm(12000.0).with_duration(30.0)),
    ] {
        let s = Signal::new(add_awgn(&sa_gen::ofdm(&p), 10.0, 18), p.sample_rate, "o");
        let pr = ofdm::prepare(&s, &Selection::default(), &no_progress).unwrap();
        let cp = CtParams {
            min_br: 5.0,
            max_br: 400.0,
            ..Default::default()
        };
        let mut best = f64::INFINITY;
        let mut top_k = 0.0;
        for _ in 0..3 {
            let t = Instant::now();
            let r = ofdm::find_ct(&pr.z, pr.sr, &cp, &no_progress).unwrap();
            best = best.min(t.elapsed().as_secs_f64());
            top_k = r.candidates[0].k;
        }
        worst = worst.max(best);
        eprintln!("{name} 30 s Br 5–400: min of 3 = {best:.3} s, top K {top_k:.4}");
        assert!((top_k - p.k()).abs() < 0.02, "{name}: top K {top_k}");
    }
    if !cfg!(debug_assertions) {
        assert!(worst <= 6.0, "Find CT {worst:.2} s > 6 s (O-1)");
    }
}
