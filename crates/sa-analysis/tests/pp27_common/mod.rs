//! GitHub #27 helpers: random dispersive channels and the AFC check through them. Needs
//! `mod pp46t_common;` in the test crate.

#![allow(dead_code)]

use crate::pp46t_common::*;
use sa_analysis::phaseplane::ConstellationKind;
use sa_core::{Complex32, Samples, Signal};
use sa_gen::{Constellation as G, Pulse};

/// A seeded random 3-path symbol-spaced channel: main path 1, echoes 0.2…0.6 and 0.1…0.4
/// with random phases (xorshift, deterministic).
pub fn random_channel(seed: u64) -> Channel {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut uni = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 11) as f64 / (1u64 << 53) as f64
    };
    let tau = std::f64::consts::TAU;
    vec![
        (0, cpx(1.0, 0.0)),
        (1, cpx(0.2 + 0.4 * uni(), tau * uni())),
        (2, cpx(0.1 + 0.3 * uni(), tau * uni())),
    ]
}

/// I/Q record of `g` through `ch` at 25 dB with the carrier `FC_IQ + df`.
pub fn burst(g: G, ch: &Channel, df: f64, seed: u64) -> Signal {
    let r = record(g, Pulse::rrc(0.35), true, 6000, ch, Some(25.0), seed);
    let Samples::Complex(x) = &r.sig.samples else {
        unreachable!()
    };
    let v: Vec<Complex32> = x
        .iter()
        .enumerate()
        .map(|(i, z)| {
            z * Complex32::from_polar(1.0, (std::f64::consts::TAU * df * i as f64 / SR) as f32)
        })
        .collect();
    Signal::new(Samples::Complex(v.into()), SR, "ch")
}

/// The AFC on `g` (`n`-Ary) through channel `seed` with a true offset `df`: `Ok` if within
/// 1 Hz of it, or no estimate (the entered carrier kept); `Err` with the description
/// otherwise.
pub fn check(g: G, n: u32, seed: u64, df: f64) -> Result<Option<f64>, String> {
    let ch = random_channel(seed);
    let s = burst(g, &ch, df, seed);
    let p = params(ConstellationKind::Psk, n, FC_IQ, Some(0.35));
    let r = demod(&s, &p);
    let a = r.stats.afc_offset_hz;
    match a {
        Some(m) if (m - df).abs() > 1.0 => Err(format!(
            "{g:?} channel {seed} {:?}, true {df}: AFC {m:.2}",
            ch.iter()
                .map(|(_, c)| (c.norm(), c.arg()))
                .collect::<Vec<_>>()
        )),
        _ => Ok(a),
    }
}
