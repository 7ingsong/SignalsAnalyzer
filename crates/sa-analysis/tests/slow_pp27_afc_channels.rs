//! GitHub #27, slow sweep: the AFC through 120 random 3-path channels (QPSK and 8-PSK, true
//! offsets 0 and 20 Hz, 25 dB) is within 1 Hz of the truth or abstains (keeps the entered
//! carrier); QPSK abstains on at most 10 % of the channels. The quick version is
//! `afc_through_random_channels_is_right_or_abstains` in `pp27_afc_channels.rs`.

mod pp27_common;
mod pp46t_common;

use pp27_common::check;
use rayon::prelude::*;
use sa_gen::Constellation as G;

#[test]
fn afc_through_120_random_channels_is_right_or_abstains() {
    let cases: Vec<(u64, G, u32, f64)> = (100..160u64)
        .flat_map(|seed| {
            [(G::Qpsk, 4), (G::Psk8, 8)]
                .into_iter()
                .map(move |(g, n)| (seed, g, n, if seed % 2 == 0 { 0.0 } else { 20.0 }))
        })
        .collect();
    let res: Vec<Result<Option<f64>, String>> = cases
        .par_iter()
        .map(|&(seed, g, n, df)| check(g, n, seed, df))
        .collect();
    let fails: Vec<&String> = res.iter().filter_map(|r| r.as_ref().err()).collect();
    let abstained = |g: G| {
        cases
            .iter()
            .zip(&res)
            .filter(|((_, c, _, _), r)| *c == g && matches!(r, Ok(None)))
            .count()
    };
    let (q, p8) = (abstained(G::Qpsk), abstained(G::Psk8));
    println!("{} cases, abstained: QPSK {q}, 8-PSK {p8}", res.len());
    assert!(fails.is_empty(), "{fails:#?}");
    assert!(q * 10 <= 60, "QPSK abstained {q} of 60");
}
