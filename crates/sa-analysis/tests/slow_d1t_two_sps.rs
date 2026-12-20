//! Tester D-1 / D-2 (slow, release): the full golden matrix of `d1t_two_sps.rs` — CP-FSK-2
//! h 0.5 / h 1, GMSK B·T 0.5 / 0.3, MFSK-4 h 0.3, C4FM at 1.7, 1.8, 1.98, 1.99, 2.00001, 2.5,
//! 2.9 and 3.0 samples per symbol, 6000 symbols, 2 seeds, clean and Es/N0 30 dB, entered Br
//! exact and ±0.05 %, auto phase and the adopted phase — against the truth and the same record
//! resampled ×4 (criteria: `d1t_common::judge`). Prints one row per demodulation
//! (`--nocapture`).

mod d1t_common;

use d1t_common::*;
use sa_core::Selection;

#[test]
fn slow_d1t_golden_matrix_full() {
    let sr = 9600.0;
    let mut fails = Vec::new();
    let mut n = 0usize;
    let t0 = std::time::Instant::now();
    for kind in kinds() {
        for sps in [1.7, 1.8, 1.98, 1.99, 2.000_01, 2.5, 2.9, 3.0] {
            for seed in [101u64, 202] {
                for esn0 in [None, Some(30.0)] {
                    let c = make(kind, sr, sps, 6000, seed, esn0);
                    let len = c.sig.samples.len();
                    let m = (20.0 * sps) as usize;
                    let sel = Selection::default().with_time(m, len - m);
                    let tag = format!("slow seed {seed} Es/N0 {esn0:?}");
                    fails.extend(check_case(&c, &sel, &[0.0, 5e-4, -5e-4], &tag));
                    n += 1;
                }
            }
        }
    }
    eprintln!("{n} records in {:.1} s", t0.elapsed().as_secs_f64());
    assert!(
        fails.is_empty(),
        "{} failures:\n{}",
        fails.len(),
        fails.join("\n")
    );
}
