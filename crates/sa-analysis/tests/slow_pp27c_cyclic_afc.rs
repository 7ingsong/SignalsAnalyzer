//! GitHub #27 follow-up (P-12 cyclic carrier check), slow sweep: the AFC's choice of the X^M
//! comb member over a grid of synthetic signals — BPSK, QPSK, 8-PSK and QAM-16, RRC roll-off
//! 0.2 / 0.35 / 0.5, Es/N0 6 / 10 / 20 dB, carrier offsets up to the modulation's search
//! range (±Br/4 for BPSK), a flat channel, a random 3-path channel and a deep 2-path tilt.
//! Every AFC estimate is classified as right (within 0.005·Br + 1 Hz of the truth), a wrong
//! comb member (k·Br/M off, k ≠ 0), otherwise wrong, or abstained (the entered carrier
//! kept). 1728 records; with the empirical near-edge gates the cyclic check replaces
//! where significant (before) and with the check (after):
//!
//! | | right | wrong member | otherwise wrong | abstained |
//! |---|---|---|---|---|
//! | BPSK (432) | 431 → 432 | 0 → 0 | 0 → 0 | 1 → 0 |
//! | QPSK (432) | 273 → 347 | 69 → 0 | 2 → 0 | 88 → 85 |
//! | 8-PSK (432) | 90 → 119 | 27 → 0 | 0 → 0 | 315 → 313 |
//! | QAM-16 (432) | 182 → 207 | 23 → 0 | 15 → 7 | 212 → 218 |
//! | all | 976 → 1105 | 119 → 0 | 17 → 7 | 616 → 616 |
//!
//! (8-PSK at Es/N0 6 dB has no X^8 line: the AFC abstains, as before.) The bars keep a small
//! margin over the measured counts.

use rayon::prelude::*;
use sa_analysis::phaseplane::{self, ConstellationKind, DemodParams, PllSpeed};
use sa_core::{Complex32, Samples, Selection, Signal};
use sa_gen::{Constellation as G, Pulse};

const BR: f64 = 1200.0;
const SPS: usize = 8;
const SYMBOLS: usize = 4000;

/// `(generator, kind, order, comb order M, search range in Br)`.
const MODS: [(G, ConstellationKind, u32, f64, f64); 4] = [
    (G::Bpsk, ConstellationKind::Psk, 2, 2.0, 0.25),
    (G::Qpsk, ConstellationKind::Psk, 4, 4.0, 0.225),
    (G::Psk8, ConstellationKind::Psk, 8, 8.0, 0.1125),
    (G::Qam16, ConstellationKind::Qam16, 16, 4.0, 0.225),
];
const ALPHAS: [f64; 3] = [0.2, 0.35, 0.5];
const SNRS: [f64; 3] = [6.0, 10.0, 20.0];
/// Offsets as fractions of the search range.
const OFFSETS: [f64; 8] = [-0.95, -0.7, -0.4, -0.1, 0.1, 0.4, 0.7, 0.95];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Outcome {
    Right,
    Member,
    Wrong,
    Abstain,
}

/// Deterministic uniform numbers (xorshift).
fn rng(seed: u64) -> impl FnMut() -> f64 {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Channel `kind` (0 flat, 1 random 3-path, 2 deep 2-path tilt), symbol-spaced taps.
fn channel(kind: usize, seed: u64) -> Vec<(usize, Complex32)> {
    let mut u = rng(seed ^ 0xc4a7);
    let tau = std::f64::consts::TAU;
    let c = |a: f64, p: f64| Complex32::from_polar(a as f32, p as f32);
    match kind {
        0 => vec![(0, c(1.0, 0.0))],
        1 => vec![
            (0, c(1.0, 0.0)),
            (1, c(0.2 + 0.4 * u(), tau * u())),
            (2, c(0.1 + 0.3 * u(), tau * u())),
        ],
        _ => vec![(0, c(1.0, 0.0)), (1, c(0.6 + 0.25 * u(), tau * u()))],
    }
}

/// One case: the AFC's offset (Hz) and its classification.
#[allow(clippy::too_many_arguments)]
fn case(m: usize, alpha: f64, snr: f64, frac: f64, ch: usize, seed: u64) -> (Option<f64>, Outcome) {
    let (g, kind, n, mf, search) = MODS[m];
    let sr = BR * SPS as f64;
    let fc = 1.5 * BR;
    let df = frac * search * BR;
    let p = sa_gen::ShapedParams {
        constellation: g,
        pulse: Pulse::rrc(alpha),
        sample_rate: sr,
        carrier: fc + df,
        baud: BR,
        len: SYMBOLS * SPS,
        amp: 0.3,
        complex: true,
        seed,
    };
    let Samples::Complex(v) = sa_gen::shaped(&p) else {
        unreachable!()
    };
    let mut y = vec![Complex32::new(0.0, 0.0); v.len()];
    for (d, gn) in channel(ch, seed) {
        let k = d * SPS;
        for i in k..y.len() {
            y[i] += gn * v[i - k];
        }
    }
    // Es/N0 → the full-band S/N of `add_awgn` (complex, SPS samples per symbol).
    let full = snr - 10.0 * (SPS as f64).log10();
    let s = sa_gen::add_awgn(&Samples::Complex(y.into()), full, seed ^ 0x5eed);
    let sig = Signal::new(s, sr, "pp27c");
    let dp = DemodParams {
        carrier: fc,
        br: BR,
        n_ary: n,
        kind,
        rrc: Some(alpha),
        pll: PllSpeed::Medium,
        max_symbols: 1,
        ..DemodParams::default()
    };
    let a = phaseplane::demodulate(&sig, &Selection::default(), &dp, &sa_dsp::no_progress)
        .ok()
        .and_then(|r| r.stats.afc_offset_hz);
    let tol = 0.005 * BR + 1.0;
    let o = match a {
        None => Outcome::Abstain,
        Some(x) if (x - df).abs() <= tol => Outcome::Right,
        Some(x) => {
            let step = BR / mf;
            let k = ((x - df) / step).round();
            if k != 0.0 && (x - df - k * step).abs() <= tol {
                Outcome::Member
            } else {
                Outcome::Wrong
            }
        }
    };
    (a, o)
}

/// A case: indices of the modulation, roll-off, Es/N0 and offset, the channel kind, the seed.
type Key = (usize, usize, usize, usize, usize, u64);

#[test]
fn cyclic_afc_comb_member_sweep() {
    let mut cases = Vec::new();
    for m in 0..MODS.len() {
        for a in 0..ALPHAS.len() {
            for s in 0..SNRS.len() {
                for (o, _) in OFFSETS.iter().enumerate() {
                    for ch in 0..3 {
                        for seed in 0..2u64 {
                            cases.push((m, a, s, o, ch, seed));
                        }
                    }
                }
            }
        }
    }
    let res: Vec<(Option<f64>, Outcome)> = cases
        .par_iter()
        .map(|&(m, a, s, o, ch, seed)| {
            let sd = 7919 * seed + 31 * (m * 1000 + a * 100 + s * 10 + o) as u64 + ch as u64 + 1;
            case(m, ALPHAS[a], SNRS[s], OFFSETS[o], ch, sd)
        })
        .collect();
    let count = |f: &dyn Fn(&Key) -> bool, o: Outcome| {
        cases
            .iter()
            .zip(&res)
            .filter(|(c, r)| f(c) && r.1 == o)
            .count()
    };
    println!("mod      alpha  right member wrong abstain");
    for (m, md) in MODS.iter().enumerate() {
        for (a, alpha) in ALPHAS.iter().enumerate() {
            let f = |c: &Key| c.0 == m && c.1 == a;
            println!(
                "{:8} {:5.2} {:6} {:6} {:5} {:7}",
                format!("{:?}", md.0),
                alpha,
                count(&f, Outcome::Right),
                count(&f, Outcome::Member),
                count(&f, Outcome::Wrong),
                count(&f, Outcome::Abstain)
            );
        }
    }
    for ch in 0..3 {
        let f = |c: &Key| c.4 == ch;
        println!(
            "channel {ch}: right {} member {} wrong {} abstain {}",
            count(&f, Outcome::Right),
            count(&f, Outcome::Member),
            count(&f, Outcome::Wrong),
            count(&f, Outcome::Abstain)
        );
    }
    for (s, snr) in SNRS.iter().enumerate() {
        let f = |c: &Key| c.2 == s;
        println!(
            "Es/N0 {snr} dB: right {} member {} wrong {} abstain {}",
            count(&f, Outcome::Right),
            count(&f, Outcome::Member),
            count(&f, Outcome::Wrong),
            count(&f, Outcome::Abstain)
        );
    }
    for (c, r) in cases.iter().zip(&res) {
        if r.1 == Outcome::Member || r.1 == Outcome::Wrong {
            let df = OFFSETS[c.3] * MODS[c.0].4 * BR;
            println!(
                "{:?} {:?} a={} snr={} df={df:.1} ch={} seed={}: {:?}",
                r.1, MODS[c.0].0, ALPHAS[c.1], SNRS[c.2], c.4, c.5, r.0
            );
        }
    }
    let all = |_: &Key| true;
    let member = count(&all, Outcome::Member);
    let right = count(&all, Outcome::Right);
    let wrong = count(&all, Outcome::Wrong);
    println!(
        "total {}: right {right}, wrong member {member}, otherwise wrong {wrong}",
        cases.len()
    );
    // Before (the empirical gates): 976 right, 119 wrong members, 17 otherwise wrong.
    assert!(member <= 3, "wrong comb members: {member}");
    assert!(right >= 1090, "right: {right}");
    assert!(wrong <= 10, "otherwise wrong: {wrong}");
}
