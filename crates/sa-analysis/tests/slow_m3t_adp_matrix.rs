//! Tester M3: the full ADP (B-2, B-5) robustness matrix, 5 in-band SNRs × 4 lengths × 3
//! seeds over every case of `m3t_adp_common::cases()`, release only (`scripts/test.sh slow`;
//! moved from `m3t_adp.rs`, where it ran only in release builds and so nowhere; the fast
//! file keeps the reduced 2 × 2 × 1 set). Asserts B-5 (Br within 0.01 % at SNR ≥ 10 dB and
//! ≥ 2000 symbols) and no confident (≥ 0.7) wrong answer.

mod m3t_adp_common;

use m3t_adp_common::robustness_matrix;

#[test]
fn b2_adp_robustness_matrix_full() {
    robustness_matrix(
        &[0.0, 3.0, 6.0, 10.0, 20.0],
        &[20.0, 50.0, 200.0, 2000.0],
        &[1, 2, 3],
    );
}
