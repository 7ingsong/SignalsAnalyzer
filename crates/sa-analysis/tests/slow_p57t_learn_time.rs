//! Tester (P-59): learning a probe from a selection (`ProbeSymbols::learn`, the app's
//! `Training ▸ From selection…`) searches ±50 000 symbols of the result for repeats; on a
//! long result it stays under 100 ms (release; the shared CI runners: 300 ms). Cases: the
//! most symbols (256) of random data in the middle (no repeat: every position scored at
//! every rotation), the S4285 sync (80 symbols, repeated in every frame), and a whole
//! 256-symbol S4285 frame.

mod p57t_common;
use p57t_common::*;
use sa_analysis::phaseplane::probe::S4285_FRAME;
use sa_analysis::phaseplane::{EqTraining, ProbeSymbols};
use std::time::{Duration, Instant};

fn limit() -> Duration {
    if std::env::var_os("CI").is_some() {
        Duration::from_millis(300)
    } else {
        Duration::from_millis(100)
    }
}

/// The best of 3 runs of `learn` on `[a, b)` stored symbols.
fn time_learn(r: &sa_analysis::phaseplane::DemodResult, a: usize, b: usize) -> Duration {
    let sel = (r.sample_of(a, SR), r.sample_of(b, SR));
    (0..3)
        .map(|_| {
            let t = Instant::now();
            let l = ProbeSymbols::learn(r, sel, SR);
            let d = t.elapsed();
            assert!(l.is_ok(), "{l:?}");
            d
        })
        .min()
        .unwrap()
}

#[test]
fn learn_on_a_long_result_is_fast() {
    // 430 STANAG 4285 frames (110 080 symbols, 46 s), random data around the middle.
    let mut pts = s4285_points(430, 5);
    let mut r = rng(77);
    let mid = 215 * S4285_FRAME;
    for p in &mut pts[mid - 512..mid + 512] {
        *p = sa_gen::Constellation::Psk8.point((r() % 8) as u32);
    }
    let s = record(&pts, 25.0, false);
    let res = demod(&s, &psk8(EqTraining::None));
    let n = res.symbols.len();
    assert!(n > 100_000, "{n}");
    let cases = [
        ("256 random symbols", mid - 128, mid + 128),
        ("S4285 sync", 100 * S4285_FRAME - 1, 100 * S4285_FRAME + 79),
        ("S4285 frame", 300 * S4285_FRAME - 1, 301 * S4285_FRAME - 1),
    ];
    for (name, a, b) in cases {
        let d = time_learn(&res, a, b);
        eprintln!("learn {name} in a result of {n} symbols: {d:?}");
        assert!(d < limit(), "{name}: {d:?}");
    }
}
