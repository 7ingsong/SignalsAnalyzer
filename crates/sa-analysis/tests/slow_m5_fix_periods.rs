//! M5 fix round 2: the period search on a 20 M-bit stream in bounded memory, release only
//! (`scripts/test.sh slow`; moved from `m5_fix.rs`, where it returned early in debug builds).

use sa_analysis::fsk;

/// Round 2 #2: the period search on a 20 M-bit stream in bounded memory (block-wise ACF,
/// O(max)) and reasonable time (release only; the former full-length FFT needed 3.9 GB).
#[test]
fn find_periods_20m_bits() {
    if cfg!(debug_assertions) {
        return;
    }
    let n = 20_000_000usize;
    let mut r = 3u64;
    let mut bits: Vec<u8> = (0..n)
        .map(|_| {
            r = r
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((r >> 40) & 1) as u8
        })
        .collect();
    let sync = [1u8, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1];
    let mut k = 0;
    while k + 48 <= n {
        bits[k..k + 16].copy_from_slice(&sync);
        k += 48;
    }
    let t0 = std::time::Instant::now();
    let p = fsk::bitview::find_periods(&bits, fsk::bitview::MAX_PERIOD, 6);
    let el = t0.elapsed().as_secs_f64();
    println!(
        "20 M bits: {:?} in {el:.2} s",
        p.iter().map(|c| c.period).collect::<Vec<_>>()
    );
    assert_eq!(p[0].period, 48);
    assert!(el < 30.0, "{el} s");
}
