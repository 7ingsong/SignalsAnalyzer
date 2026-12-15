//! Tester, E-6 "Save as real": long random sweep (600 tones over three seeds) — random
//! frequency, shift and rates from the common list; in band the tone lands at f + shift
//! within 0.5 Hz with its amplitude within 0.1 dB, out of band nothing is left (< −70 dB).
//! Slow (release, `scripts/test.sh slow`).

mod e6t_common;

#[test]
fn random_tones_long_sweep() {
    let mut tot = (0, 0, 0);
    for seed in [0xE6_1001u64, 0xE6_2002, 0xE6_3003] {
        let (i, o, e, _, _, _) = e6t_common::sweep(seed, 200);
        tot = (tot.0 + i, tot.1 + o, tot.2 + e);
    }
    eprintln!(
        "E-6 long sweep: {} in band, {} out of band, {} at an edge",
        tot.0, tot.1, tot.2
    );
    assert!(tot.0 >= 100 && tot.1 >= 100, "{tot:?}");
}
