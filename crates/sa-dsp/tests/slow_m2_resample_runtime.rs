//! T-19: resampling 10 minutes at 1 Msps to 48 kHz, timed, release only (`scripts/test.sh
//! slow`; moved from `m2_resample.rs`, where it returned early in debug builds).

use rayon::prelude::*;
use sa_core::Samples;
use sa_dsp::measure::tone;
use sa_dsp::no_progress;
use sa_dsp::resample::{ResampleParams, resample};

#[test]
fn t19_runtime_10min_1msps_to_48k() {
    if cfg!(debug_assertions) {
        println!("t19_runtime_10min_1msps_to_48k: run with --release for the timing");
        return;
    }
    let sr_in = 1e6;
    let n = 600_000_000usize;
    let f = 12_345.678;
    let x: Vec<f32> = (0..n)
        .into_par_iter()
        .map(|i| (0.5 * (std::f64::consts::TAU * (i as f64 * f / sr_in).fract()).sin()) as f32)
        .collect();
    let mut x = x;
    let click = n - 1_000_003;
    x[click] = 1.0;
    let x: Samples = x.into();
    let t = std::time::Instant::now();
    let y = resample(
        &x,
        sr_in,
        48_000.0,
        &ResampleParams::default(),
        &no_progress,
    )
    .unwrap();
    let el = t.elapsed().as_secs_f64();
    let v = y.as_real().unwrap();
    // Tone at the end of the 10 min still at the right frequency.
    let tail: Samples = v[v.len() - 200_000..v.len() - 100_000].to_vec().into();
    let e = tone(&tail, 48_000.0, f - 2.0, f + 2.0).unwrap();
    println!(
        "10 min @ 1 MS/s → 48 kHz (real): {el:.2} s, {} → {} samples; tone at end {:.6} Hz \
         (rel err {:.1e}), amp {:.6}",
        n,
        v.len(),
        e.freq,
        ((e.freq - f) / f).abs(),
        e.amp
    );
    assert!(((e.freq - f) / f).abs() < 1e-9);
    // T-19's 10 s is for a desktop machine (about 5 s on the reference Mac); the shared CI
    // runners (`CI` set) are about 3× slower, so there the bound only catches a gross slowdown.
    let limit = if std::env::var_os("CI").is_some() {
        30.0
    } else {
        10.0
    };
    if el > limit {
        println!("FLAG: resampling 10 min @ 1 MS/s → 48 kHz took {el:.1} s (> {limit} s)");
    }
    assert!(el <= limit, "{el} s (limit {limit} s)");
}
