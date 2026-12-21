//! Shared helpers of the P-12 PLL follow-up tests (`p12t_pll_followups.rs`,
//! `slow_p12t_residual_carrier.rs`): a synthetic record (complex I/Q, 8 kHz, RRC 0.35 at
//! 2400 Bd, carrier 1800 Hz) with an optional residual carrier and steady tone, the
//! demodulation and the carrier deviation measures.

#![allow(dead_code)]

use crate::ht_common::{Mod, demod, params};
use sa_analysis::phaseplane::{DemodResult, PllSpeed};
use sa_core::{Complex32, Samples, Signal};
use sa_gen::{Constellation, Pulse, ShapedExtra, ShapedParams};
use std::f64::consts::TAU;

pub const SR: f64 = 8000.0;
pub const BR: f64 = 2400.0;
pub const FC: f64 = 1800.0;

/// A synthetic record (complex I/Q, 8 kHz, RRC 0.35 at 2400 Bd, carrier `FC`).
pub struct Rec {
    pub m: Mod,
    /// Offset QPSK (Q delayed by half a symbol; `m` must be QPSK).
    pub oqpsk: bool,
    /// Es/N0 of the signal at 0 dB gain, dB (the noise is constant over the record).
    pub esn0: f64,
    pub secs: f64,
    pub seed: u64,
    /// Fraction of the signal's power in an unmodulated residual carrier (it moves with it).
    pub resid: f64,
    /// A steady tone `(from s, Hz from FC, dB over the noise in the symbol band)`.
    pub tone: Option<(f64, f64, f64)>,
}

impl Rec {
    pub fn new(m: Mod, esn0: f64, secs: f64, seed: u64) -> Rec {
        Rec {
            m,
            oqpsk: false,
            esn0,
            secs,
            seed,
            resid: 0.0,
            tone: None,
        }
    }

    /// The record with the signal's gain `gain_db(t)` (None: no signal) and carrier offset
    /// `df(t)` Hz (phase continuous), AWGN at `esn0` relative to the 0 dB signal.
    pub fn build(&self, gain_db: impl Fn(f64) -> Option<f64>, df: impl Fn(f64) -> f64) -> Signal {
        let len = (self.secs * SR) as usize;
        let cons = match self.m {
            Mod::Bpsk => Constellation::Bpsk,
            Mod::Qpsk | Mod::Pi4 => Constellation::Qpsk,
            Mod::Psk8 => Constellation::Psk8,
            Mod::Qam16 => Constellation::Qam16,
            Mod::Qam64 => Constellation::Qam64,
        };
        let p = ShapedParams {
            constellation: cons,
            pulse: Pulse::rrc(0.35),
            sample_rate: SR,
            carrier: FC,
            baud: BR,
            len,
            amp: 1.0,
            complex: true,
            seed: self.seed,
        };
        let symbols = (self.m == Mod::Pi4)
            .then(|| sa_gen::pi4_dqpsk_points(sa_gen::shaped_symbol_count(&p), self.seed).0);
        let Samples::Complex(x) = sa_gen::shaped_with(
            &p,
            &ShapedExtra {
                symbols,
                q_offset: self.oqpsk,
                ..ShapedExtra::default()
            },
        ) else {
            unreachable!()
        };
        let ps = x.iter().map(|v| f64::from(v.norm_sqr())).sum::<f64>() / len as f64;
        let (a_mod, a_car) = ((1.0 - self.resid).sqrt(), (self.resid * ps).sqrt());
        let esn0 = 10f64.powf(self.esn0 / 10.0);
        let mut ph = 0.0f64;
        let mut y = Vec::with_capacity(len);
        for (i, v) in x.iter().enumerate() {
            let t = i as f64 / SR;
            let mut s = Complex32::new(0.0, 0.0);
            if let Some(g) = gain_db(t) {
                let car = Complex32::from_polar(a_car as f32, (TAU * FC * t) as f32);
                let g = 10f64.powf(g / 20.0) as f32;
                s = (*v * a_mod as f32 + car) * g * Complex32::from_polar(1.0, ph as f32);
            }
            if let Some((from, off, db)) = self.tone
                && t >= from
            {
                let a = (ps / esn0 * 10f64.powf(db / 10.0)).sqrt();
                s += Complex32::from_polar(a as f32, (TAU * (FC + off) * t) as f32);
            }
            y.push(s);
            ph = (ph + TAU * df(t) / SR) % TAU;
        }
        let n0 = ps / esn0 * SR / BR;
        let Samples::Complex(n) = sa_gen::white_noise(len, n0.sqrt(), true, self.seed + 99) else {
            unreachable!()
        };
        for (a, b) in y.iter_mut().zip(n.iter()) {
            *a += *b;
        }
        Signal::new(Samples::Complex(y.into()), SR, "p12t")
    }
}

/// Symbol index of `t` seconds (one pass).
pub fn k(t: f64) -> usize {
    (t * BR) as usize
}

/// Largest distance of the tracked carrier from `FC + truth(t)` over `t0…t1` s of the pass
/// starting at symbol `base` (not past the start of the next pass).
pub fn dev(r: &DemodResult, base: usize, t0: f64, t1: f64, truth: impl Fn(f64) -> f64) -> f64 {
    let end = r
        .pass_starts
        .iter()
        .copied()
        .find(|&s| s > base)
        .unwrap_or(usize::MAX)
        .min(base + k(t1));
    r.track
        .iter()
        .filter(|p| p.symbol >= base + k(t0) && p.symbol < end)
        .map(|p| (p.carrier_hz - FC - truth((p.symbol - base) as f64 / BR)).abs())
        .fold(0.0, f64::max)
}

/// Smallest distance of the tracked carrier from `f` Hz over `t0…t1` s.
pub fn nearest(r: &DemodResult, t0: f64, t1: f64, f: f64) -> f64 {
    r.track
        .iter()
        .filter(|p| p.symbol >= k(t0) && p.symbol < k(t1))
        .map(|p| (p.carrier_hz - f).abs())
        .fold(f64::INFINITY, f64::min)
}

pub fn run(s: &Signal, m: Mod, pll: PllSpeed, eq: bool) -> DemodResult {
    let mut p = params(m, pll, FC, BR);
    p.eq.enabled = eq;
    demod(s, &p)
}

/// One residual-carrier run of [`residual_sweep`]: `(modulation, Es/N0 dB, residual carrier
/// power share, PLL speed, equalizer, seed)`.
pub type ResidualRun = (Mod, f64, f64, PllSpeed, bool, u64);

/// Initial carrier offset (Hz) of the residual-carrier sweep's records.
pub const RESID_DF0: f64 = 25.0;
/// Carrier step (Hz) at [`RESID_STEP_AT`] s of the residual-carrier sweep's records.
pub const RESID_STEP: f64 = 30.0;
/// Time (s) of the carrier step.
pub const RESID_STEP_AT: f64 = 5.0;

/// The residual-carrier sweep (P-12 follow-up): each run is a 10 s record of the PSK with
/// the residual carrier (it moves with the signal), `RESID_DF0` Hz off the entered carrier
/// from the start and `RESID_STEP` Hz more from `RESID_STEP_AT` s; the tracked carrier must
/// stay within the speed's limit (`limit`) over 1.5…5 s (after the acquisition) and 7…10 s
/// (after the step). Returns the failures and one line per run.
pub fn residual_sweep(
    runs: &[ResidualRun],
    limit: impl Fn(PllSpeed) -> f64,
) -> (Vec<String>, Vec<String>) {
    let mut fails = Vec::new();
    let mut lines = Vec::new();
    let truth = |t: f64| {
        if t >= RESID_STEP_AT {
            RESID_DF0 + RESID_STEP
        } else {
            RESID_DF0
        }
    };
    let mut cache: Option<((usize, u64, u64, u64), Signal)> = None;
    for &(m, esn0, resid, pll, eq, seed) in runs {
        let key = (m as usize, esn0.to_bits(), resid.to_bits(), seed);
        if cache.as_ref().is_none_or(|c| c.0 != key) {
            let mut rec = Rec::new(m, esn0, 10.0, seed);
            rec.resid = resid;
            cache = Some((key, rec.build(|_| Some(0.0), truth)));
        }
        let s = &cache.as_ref().expect("built").1;
        let r = run(s, m, pll, eq);
        let d1 = dev(&r, 0, 1.5, RESID_STEP_AT, truth);
        let d2 = dev(&r, 0, RESID_STEP_AT + 2.0, 10.0, truth);
        let tag = format!(
            "{} {esn0} dB residual {resid} {} eq {eq} seed {seed}",
            m.name(),
            pll.name()
        );
        let line = format!(
            "{tag}: before the step {d1:.2}, after {d2:.2}, AFC {:?}",
            r.stats.afc_offset_hz
        );
        if d1 > limit(pll) || d2 > limit(pll) {
            fails.push(line.clone());
        }
        lines.push(line);
    }
    (fails, lines)
}
