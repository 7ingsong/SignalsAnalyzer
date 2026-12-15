//! GitHub #27, slow sweep: the AFC through 120 random 3-path channels (QPSK and 8-PSK, true
//! offsets 0 and 20 Hz, 25 dB) is within 1 Hz of the truth or abstains (keeps the entered
//! carrier); QPSK abstains on at most 10 % of the channels. The quick version is
//! `afc_through_random_channels_is_right_or_abstains` in `pp27_afc_channels.rs`. QPSK with
//! carriers +40, −60 and +70 Hz off through 80 more channels: no more wrong estimates than
//! the comb pick alone.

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

/// QPSK through 80 random 3-path channels with carriers +40, −60 and +70 Hz off (1000 Bd,
/// 25 dB): a coarse estimate biased by multipath must not make the AFC take a comb member
/// Br/4 from the carrier. The first near-edge member confirmation (GitHub #27, QPSK at
/// 1200 Bd +240…+265 Hz) took one in 15 more records than the comb pick alone (+40 → −210 Hz,
/// −60 → +190 Hz, +70 → −180 Hz); the comb pick alone is wrong in 10 of the 240 records (the
/// same Br/4 steps), the bound here.
#[test]
fn afc_qpsk_off_carrier_through_random_channels() {
    let cases: Vec<(u64, f64)> = (200..280u64)
        .flat_map(|seed| [40.0, -60.0, 70.0].into_iter().map(move |df| (seed, df)))
        .collect();
    let res: Vec<Result<Option<f64>, String>> = cases
        .par_iter()
        .map(|&(seed, df)| check(G::Qpsk, 4, seed, df))
        .collect();
    let fails: Vec<&String> = res.iter().filter_map(|r| r.as_ref().err()).collect();
    let abstained = res.iter().filter(|r| matches!(r, Ok(None))).count();
    println!(
        "{} cases, wrong {}, abstained {abstained}",
        res.len(),
        fails.len()
    );
    for f in &fails {
        println!("{f}");
    }
    assert!(fails.len() <= 10, "{fails:#?}");
}
