//! GitHub #27, slow sweep: the AFC through 120 random 3-path channels (QPSK and 8-PSK, true
//! offsets 0 and 20 Hz, 25 dB) is within 1 Hz of the truth or abstains (keeps the entered
//! carrier); QPSK abstains on at most 10 % of the channels. The quick version is
//! `afc_through_random_channels_is_right_or_abstains` in `pp27_afc_channels.rs`. QPSK with
//! carriers +40, −60 and +70 Hz off through 80 more channels: no more wrong estimates than
//! the comb pick alone. QPSK and QAM-16 at 1000 Bd through 80 fresh channels with small
//! offsets: no more wrong estimates than when the near-edge member confirmation was
//! accepted (reviewer's data, a waiver for 3 QPSK Br/4 aliases; the known-limit cases are
//! kept in an ignored test).

mod pp27_common;
mod pp46t_common;

use pp27_common::check;
use rayon::prelude::*;
use sa_analysis::phaseplane::{self, ConstellationKind, DemodParams, PllSpeed};
use sa_core::{Complex32, Samples, Selection, Signal};
use sa_gen::{Constellation as G, Pulse};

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

/// The random 3-path channel of `pp27_common::random_channel` (the same draws) with `f32`
/// gains, as the reviewer's probe built it.
fn channel_f32(seed: u64) -> [(usize, Complex32); 3] {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut uni = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 11) as f64 / (1u64 << 53) as f64
    };
    let tau = std::f64::consts::TAU;
    let (a1, p1, a2, p2) = (
        0.2 + 0.4 * uni(),
        tau * uni(),
        0.1 + 0.3 * uni(),
        tau * uni(),
    );
    [
        (0, Complex32::new(1.0, 0.0)),
        (1, Complex32::from_polar(a1 as f32, p1 as f32)),
        (2, Complex32::from_polar(a2 as f32, p2 as f32)),
    ]
}

/// AFC offset (Hz) of `g` at `br` Bd (8 samples per symbol, carrier 1.5·Br entered, the true
/// one `df` Hz off, 6000 symbols, RRC 0.35) through the random 3-path channel `ch_seed`
/// ([`channel_f32`], symbol-spaced) at 25 dB; Medium.
fn afc_through(
    g: G,
    kind: ConstellationKind,
    n: u32,
    br: f64,
    df: f64,
    ch_seed: u64,
) -> Option<f64> {
    let sps = 8usize;
    let (sr, fc, seed) = (br * sps as f64, 1.5 * br, ch_seed + 1000);
    let p = sa_gen::ShapedParams {
        constellation: g,
        pulse: Pulse::rrc(0.35),
        sample_rate: sr,
        carrier: fc + df,
        baud: br,
        len: 6000 * sps,
        amp: 0.3,
        complex: true,
        seed,
    };
    let Samples::Complex(v) = sa_gen::shaped(&p) else {
        unreachable!()
    };
    let mut y = vec![Complex32::new(0.0, 0.0); v.len()];
    for (d, gn) in channel_f32(ch_seed) {
        let k = d * sps;
        for i in k..y.len() {
            y[i] += gn * v[i - k];
        }
    }
    let s = sa_gen::add_awgn(&Samples::Complex(y.into()), 25.0, seed ^ 0x5eed);
    let sig = Signal::new(s, sr, "ch");
    let dp = DemodParams {
        carrier: fc,
        br,
        n_ary: n,
        kind,
        rrc: Some(0.35),
        pll: PllSpeed::Medium,
        ..DemodParams::default()
    };
    let r = phaseplane::demodulate(&sig, &Selection::default(), &dp, &sa_dsp::no_progress).ok()?;
    r.stats.afc_offset_hz
}

/// `true` if the AFC estimate is wrong (more than 0.002·Br + 1 Hz from `df`).
fn wrong(a: Option<f64>, df: f64, br: f64) -> bool {
    a.is_some_and(|m| (m - df).abs() > 0.002 * br + 1.0)
}

/// QPSK and QAM-16 at 1000 Bd through 80 fresh random channels (seeds 300…379), offsets
/// ±0.03, ±0.05, +0.09 and −0.10·Br, 25 dB. The bars are the counts when the near-edge member
/// confirmation (#27) was accepted: QPSK 25 wrong of 480 (the comb pick alone: 22, the three
/// more are [`afc_known_limit_multipath_br4_alias`]), QAM-16 13 of 480.
#[test]
fn afc_small_offsets_through_fresh_channels() {
    let mods = [
        (G::Qpsk, ConstellationKind::Psk, 4u32, 25usize),
        (G::Qam16, ConstellationKind::Qam16, 16, 13),
    ];
    let br = 1000.0;
    let fracs = [0.03, -0.03, 0.05, -0.05, 0.09, -0.10];
    let mut cases: Vec<(usize, u64, f64)> = Vec::new();
    for m in 0..mods.len() {
        for cs in 300..380u64 {
            for f in fracs {
                cases.push((m, cs, f * br));
            }
        }
    }
    let res: Vec<bool> = cases
        .par_iter()
        .map(|&(m, cs, df)| {
            let (g, k, n, _) = mods[m];
            wrong(afc_through(g, k, n, br, df, cs), df, br)
        })
        .collect();
    for (m, (g, _, _, bar)) in mods.iter().enumerate() {
        let w: Vec<(u64, f64)> = cases
            .iter()
            .zip(&res)
            .filter(|((mm, _, _), w)| *mm == m && **w)
            .map(|((_, cs, df), _)| (*cs, *df))
            .collect();
        println!("{g:?}: wrong {} of 480 {w:?}", w.len());
        assert!(w.len() <= *bar, "{g:?}: wrong {} > {bar}: {w:?}", w.len());
    }
}

/// Known limit (#27, accepted with a waiver): QPSK at 1000 Bd through channels 327 and 328
/// (seeds as in [`afc_small_offsets_through_fresh_channels`]) at −0.03·Br, and 328 at
/// −0.05·Br, give a +Br/4 alias (AFC +220 / +220 / +200 Hz): a deeply tilted channel biases
/// the decision-free coarse estimate towards the sideline, which then passes the empirical
/// near-edge gates ([`AFC_CONFIRM_EDGE`], [`AFC_CONFIRM_AMP`] in the PhasePlane module). Do not
/// tune those gates to these records; the planned replacement is a cyclic-spectrum (cycle
/// frequency Br) band-edge carrier estimate. Ignored: it fails today by design.
///
/// [`AFC_CONFIRM_EDGE`]: sa_analysis::phaseplane::AFC_CONFIRM_EDGE
/// [`AFC_CONFIRM_AMP`]: sa_analysis::phaseplane::AFC_CONFIRM_AMP
#[test]
#[ignore = "known limit: multipath Br/4 alias of the near-edge member confirmation"]
fn afc_known_limit_multipath_br4_alias() {
    let br = 1000.0;
    let mut fails = Vec::new();
    for (cs, frac) in [(327u64, -0.03), (328, -0.03), (328, -0.05)] {
        let df = frac * br;
        let a = afc_through(G::Qpsk, ConstellationKind::Psk, 4, br, df, cs);
        println!("channel {cs}, true {df}: AFC {a:?}");
        if wrong(a, df, br) {
            fails.push(format!("channel {cs}, true {df}: AFC {a:?}"));
        }
    }
    assert!(fails.is_empty(), "{fails:#?}");
}
