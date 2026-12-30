//! P-11 sweep (release, slow suite): the cases of `p11t_iq_high_br.rs` over more seeds,
//! symbol rates 24000.256…34000 Bd at Fs = 48 kHz (I/Q) and carriers on either side of 0 Hz
//! (up to half the room the complex band leaves): every case locks, decodes every bit and
//! gives the MER of the same symbols at 96 kHz within 1 dB.

mod p11t_common;
use p11t_common::*;

#[test]
fn slow_iq_br_above_half_fd_sweep() {
    let mut bad = Vec::new();
    let mut n = 0;
    for m in [Mod::Bpsk, Mod::Qpsk, Mod::Oqpsk] {
        for br in [24_000.256, 27_000.0, 30_000.0, 34_000.0] {
            for seed in 1..=6u64 {
                let mut c = Case::new(m, br, 100 + seed);
                let room = 24_000.0 - 0.675 * br;
                let sign = if seed % 2 == 0 { 1.0 } else { -1.0 };
                c.fc = sign * 0.5 * room * (seed as f64 / 6.0);
                bad.extend(check(&c));
                n += 1;
            }
        }
    }
    println!("{n} cases, {} failures", bad.len());
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}
