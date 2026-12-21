//! Shared by `d30_periods.rs` (a few streams, fast suite) and
//! `slow_d30_period_calibration.rs` (100 streams per kind, release): bit streams without a
//! period but with correlated or oversampled bits, and the false-candidate count of the
//! default period search (D-30a).

use sa_analysis::fsk::bitview::{self, PeriodParams};

/// Kinds of period-free streams.
pub const KINDS: [&str; 11] = [
    "iid",
    "rep2",
    "rep3",
    "rep4",
    "rep8",
    "rep12",
    "markov0.2",
    "markov0.35",
    "bias0.9",
    "frac1.3",
    "frac5.5",
];

fn rng(seed: u64) -> impl FnMut() -> u64 {
    let mut r = seed;
    move || {
        r = r
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        r >> 33
    }
}

/// `n` bits of a kind: i.i.d., each random bit repeated 2× / 3× / 4× / 8× / 12×, a Markov chain flipping
/// with probability p, 90 % ones, random symbols sampled at 1.3 / 5.5 samples per symbol.
pub fn stream(kind: &str, n: usize, seed: u64) -> Vec<u8> {
    let mut r = rng(seed);
    let mut bits = Vec::with_capacity(n + 3);
    match kind {
        "iid" => bits.extend((0..n).map(|_| (r() & 1) as u8)),
        k if k.starts_with("rep") => {
            let k: usize = k[3..].parse().expect("kind");
            while bits.len() < n {
                let b = (r() & 1) as u8;
                bits.extend(std::iter::repeat_n(b, k));
            }
        }
        "bias0.9" => bits.extend((0..n).map(|_| u8::from(!r().is_multiple_of(10)))),
        k if k.starts_with("frac") => {
            let sps: f64 = k[4..].parse().expect("kind");
            let syms: Vec<u8> = (0..n).map(|_| (r() & 1) as u8).collect();
            bits.extend((0..n).map(|i| syms[(i as f64 / sps) as usize]));
        }
        k => {
            let p: f64 = k.trim_start_matches("markov").parse().expect("kind");
            let mut b = 0u8;
            for _ in 0..n {
                if (r() % 10_000) as f64 / 10_000.0 < p {
                    b ^= 1;
                }
                bits.push(b);
            }
        }
    }
    bits.truncate(n);
    bits
}

/// Streams of a kind (seeds `seed0…`, alternately 6000 and 40 000 bits) with a candidate
/// over the default range; the candidates found.
pub fn false_candidates(kind: &str, seed0: u64, streams: u64) -> Vec<(u64, usize, f64)> {
    let mut out = Vec::new();
    for seed in seed0..seed0 + streams {
        let n = if seed % 2 == 0 { 6000 } else { 40_000 };
        let bits = stream(kind, n, seed);
        let s = bitview::period_search(&bits, &PeriodParams::for_len(n, 8), &|_| {
            std::ops::ControlFlow::Continue(())
        })
        .unwrap();
        if let Some(c) = s.candidates.first() {
            out.push((seed, c.period, c.z));
        }
    }
    out
}
