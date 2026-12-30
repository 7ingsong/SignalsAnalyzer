//! Tester helpers for the equalizer's probe training (P-35 stage 2, P-57…P-60): framed
//! modems with a known (STANAG 4285) or unpublished probe, RRC 0.35 at 2400 Bd on an
//! 1800 Hz carrier, 8 kHz real, through `[1, 0.5∠1.2, 0.3∠−2.5]`, with bursts, gaps and
//! impulses assembled on the samples.

#![allow(dead_code)]

use sa_analysis::phaseplane::probe::{S4285_FRAME, s4285_known};
use sa_analysis::phaseplane::{
    self, ConstellationKind, DemodParams, DemodResult, EqParams, EqTraining, PllSpeed,
};
use sa_core::{Samples, Selection, Signal};

pub const SR: f64 = 8000.0;
pub const BR: f64 = 2400.0;
pub const FC: f64 = 1800.0;
/// Samples per symbol.
pub const SPS: f64 = SR / BR;

pub type C = sa_dsp::fir::C64;

/// xorshift (deterministic).
pub fn rng(seed: u64) -> impl FnMut() -> u64 {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    }
}

/// STANAG 4285 frames (sync, random 8-PSK data, the three probes), sa-gen points.
pub fn s4285_points(frames: usize, seed: u64) -> Vec<(f64, f64)> {
    let known = s4285_known();
    let mut r = rng(seed);
    let mut out = Vec::with_capacity(frames * S4285_FRAME);
    for _ in 0..frames {
        let mut f: Vec<u32> = (0..S4285_FRAME).map(|_| (r() % 8) as u32).collect();
        for &(k, v) in &known {
            f[k] = u32::from(v);
        }
        out.extend(f.iter().map(|&i| sa_gen::Constellation::Psk8.point(i)));
    }
    out
}

/// A modem of `frames` frames: `data` random symbols of `c` then a fixed random probe of
/// `probe` symbols of `pc` (the receiver does not know it). `(points, probe points)`.
pub fn framed(
    c: sa_gen::Constellation,
    pc: sa_gen::Constellation,
    data: usize,
    probe: usize,
    frames: usize,
    seed: u64,
) -> (Points, Points) {
    let mut r = rng(seed);
    let p: Vec<(f64, f64)> = (0..probe)
        .map(|_| pc.point((r() % u64::from(pc.order())) as u32))
        .collect();
    let mut out = Vec::new();
    for _ in 0..frames {
        out.extend((0..data).map(|_| c.point((r() % u64::from(c.order())) as u32)));
        out.extend(p.iter().copied());
    }
    (out, p)
}

/// Sent points (sa-gen scale).
pub type Points = Vec<(f64, f64)>;

/// The multipath channel `[1, 0.5∠1.2, 0.3∠−2.5]` (symbol-spaced).
pub fn channel() -> Vec<(f64, (f64, f64))> {
    vec![
        (0.0, (1.0, 0.0)),
        (1.0, (0.5 * 1.2f64.cos(), 0.5 * 1.2f64.sin())),
        (2.0, (0.3 * (-2.5f64).cos(), 0.3 * (-2.5f64).sin())),
    ]
}

/// Clean real samples of `points` (exactly `points.len()·SPS` samples, the points not
/// repeated), through the channel when `multipath`.
pub fn clean(points: &[(f64, f64)], multipath: bool) -> Vec<f32> {
    let p = sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Psk8,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: FC,
        baud: BR,
        len: (points.len() as f64 * SPS).round() as usize,
        amp: 0.3,
        complex: false,
        seed: 3,
    };
    let x = sa_gen::shaped_with(
        &p,
        &sa_gen::ShapedExtra {
            symbols: Some(points.to_vec()),
            channel: if multipath { channel() } else { Vec::new() },
            ..sa_gen::ShapedExtra::default()
        },
    );
    let Samples::Real(v) = x else { unreachable!() };
    v.to_vec()
}

/// Mean power of the non-zero samples.
pub fn power(v: &[f32]) -> f64 {
    let (mut s, mut n) = (0.0f64, 0usize);
    for &x in v {
        if x != 0.0 {
            s += f64::from(x) * f64::from(x);
            n += 1;
        }
    }
    s / n.max(1) as f64
}

/// Add white Gaussian noise at `snr` dB under the full-band power `p` (gaps of zeros get
/// the same noise: a burst record).
pub fn add_noise(v: &mut [f32], p: f64, snr: f64, seed: u64) {
    let sd = (p / 10f64.powf(snr / 10.0)).sqrt();
    let mut r = rng(seed);
    let mut u = move || ((r() >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
    for x in v.iter_mut() {
        let g = (-2.0 * u().ln()).sqrt() * (std::f64::consts::TAU * u()).cos();
        *x += (g * sd) as f32;
    }
}

/// A signal of `points` through the channel at `snr` dB.
pub fn record(points: &[(f64, f64)], snr: f64, multipath: bool) -> Signal {
    let mut v = clean(points, multipath);
    let p = power(&v);
    add_noise(&mut v, p, snr, 7);
    Signal::new(Samples::Real(v.into()), SR, "p57t")
}

/// PhasePlane parameters with the equalizer (11 taps) and `training`.
pub fn params(kind: ConstellationKind, n_ary: u32, training: EqTraining) -> DemodParams {
    DemodParams {
        carrier: FC,
        br: BR,
        n_ary,
        kind,
        pll: PllSpeed::Medium,
        eq: EqParams {
            enabled: true,
            taps: 11,
            training,
            ..EqParams::default()
        },
        ..DemodParams::default()
    }
}

pub fn psk8(training: EqTraining) -> DemodParams {
    params(ConstellationKind::Psk, 8, training)
}

pub fn demod(s: &Signal, p: &DemodParams) -> DemodResult {
    phaseplane::demodulate(s, &Selection::default(), p, &sa_dsp::no_progress).unwrap()
}

/// Decision-directed MER of the stored symbols `[a, b)`, dB.
pub fn mer(r: &DemodResult, a: usize, b: usize) -> f64 {
    let (mut e, mut p) = (0.0f64, 0.0f64);
    for s in &r.symbols[a..b.min(r.symbols.len())] {
        let d = r.constellation.point(u32::from(s.index));
        e += f64::from((s.z - d).norm_sqr());
        p += f64::from(d.norm_sqr());
    }
    10.0 * (p / e).log10()
}

/// Decision-directed MER per block of `b` stored symbols, dB.
pub fn block_mer(r: &DemodResult, b: usize) -> Vec<f64> {
    (0..r.symbols.len() / b)
        .map(|i| mer(r, i * b, (i + 1) * b))
        .collect()
}

pub fn mean(m: &[f64]) -> f64 {
    m.iter().sum::<f64>() / m.len() as f64
}

/// The sent symbol (fractional) at which stored symbol `k` lies in the record.
pub fn sent_at(r: &DemodResult, k: usize) -> f64 {
    r.sample_of(k, SR) as f64 / SPS
}

/// The stored symbol where the soft correlation of the result with the probe `p` (sent
/// points, unit-power scale of the constellation `scale`) peaks within `[a, b)`.
pub fn peak(r: &DemodResult, p: &[(f64, f64)], scale: f64, a: usize, b: usize) -> usize {
    let z: Vec<C> = r
        .symbols
        .iter()
        .map(|s| C::new(f64::from(s.z.re), f64::from(s.z.im)))
        .collect();
    let corr = |k: usize| {
        p.iter()
            .enumerate()
            .map(|(i, &(x, y))| z[k + i] * C::new(x, -y) * scale)
            .sum::<C>()
            .norm()
    };
    (a..b.min(z.len() - p.len()))
        .max_by(|&x, &y| corr(x).total_cmp(&corr(y)))
        .unwrap()
}
