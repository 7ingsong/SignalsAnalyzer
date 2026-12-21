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
    /// The PSK's symbol indices (point `e^{j2πi/M}`; `None`: random), for the
    /// unbalanced-data cases.
    pub syms: Option<Vec<u32>>,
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
            syms: None,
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
        let symbols = if let Some(ix) = &self.syms {
            let m = f64::from(self.m.demod().0);
            Some(
                ix.iter()
                    .map(|&i| {
                        let a = TAU * f64::from(i) / m;
                        (a.cos(), a.sin())
                    })
                    .collect(),
            )
        } else {
            (self.m == Mod::Pi4)
                .then(|| sa_gen::pi4_dqpsk_points(sa_gen::shaped_symbol_count(&p), self.seed).0)
        };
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

/// Differential symbol error rate of `r` against the transmitted indices `truth` (M-PSK) over
/// the windows `wins` of transmitted symbol indices: the phase steps of the decisions against
/// those of the truth (immune to the PSK's phase ambiguity), the demodulator's symbol lag
/// found on its symbols 3000…6000.
pub fn diff_ser(r: &DemodResult, truth: &[u32], m: u32, wins: &[(usize, usize)]) -> Vec<f64> {
    let p0 = r.constellation.point(0);
    let off = f64::from(p0.im).atan2(f64::from(p0.re));
    let q: Vec<i64> = r
        .symbols
        .iter()
        .map(|s| {
            let p = r.constellation.point(u32::from(s.index));
            ((f64::from(p.im).atan2(f64::from(p.re)) - off) / (TAU / f64::from(m))).round() as i64
        })
        .collect();
    let mi = i64::from(m);
    let dd = |v: &[i64], k: usize| (v[k] - v[k - 1]).rem_euclid(mi);
    let t: Vec<i64> = truth.iter().map(|&x| i64::from(x)).collect();
    let mut best = (usize::MAX, 0i64);
    for l in -20i64..20 {
        let mut e = 0;
        for j in 3000..6000.min(q.len()) {
            let k = j as i64 + l;
            if k < 1 || k as usize >= t.len() || dd(&q, j) != dd(&t, k as usize) {
                e += 1;
            }
        }
        if e < best.0 {
            best = (e, l);
        }
    }
    let l = best.1;
    wins.iter()
        .map(|&(a, b)| {
            let (mut e, mut n) = (0, 0);
            for k in a..b.min(t.len()) {
                let j = k as i64 - l;
                if j < 1 || j as usize >= q.len() {
                    continue;
                }
                n += 1;
                if dd(&q, j as usize) != dd(&t, k) {
                    e += 1;
                }
            }
            f64::from(e) / f64::from(n.max(1))
        })
        .collect()
}

/// A PSK whose symbols have a mean of their own, without a carrier (P-12 follow-up review):
/// `(name, modulation, Es/N0 dB, symbol indices, carrier offset Hz)`. 6 s records:
/// - an unmodulated preamble (symbol 0 for 0.5 s), then random data, on the carrier and
///   20 Hz off;
/// - unbalanced data: symbol 0 with an extra probability of 0.25 / 0.4;
/// - stretches of 300 symbols, every other one half symbol 0.
pub type DataMeanCase = (String, Mod, f64, Vec<u32>, f64);

/// Symbols of the unmodulated preamble of [`data_mean_cases`].
pub const PREAMBLE: usize = (0.5 * BR) as usize;

/// The cases of [`DataMeanCase`] for 8-PSK at 16 dB and QPSK at 10 dB (`seed`: the data).
pub fn data_mean_cases(seed: u64) -> Vec<DataMeanCase> {
    let n = (6.0 * BR) as usize + 10;
    let mut rng = sa_gen::Rng::new(seed);
    let mut out = Vec::new();
    for (m, esn0) in [(Mod::Psk8, 16.0), (Mod::Qpsk, 10.0)] {
        let mm = u64::from(m.demod().0);
        let rand = |rng: &mut sa_gen::Rng| (rng.next_u64() % mm) as u32;
        let pre: Vec<u32> = (0..n)
            .map(|k| if k < PREAMBLE { 0 } else { rand(&mut rng) })
            .collect();
        for df in [0.0, 20.0] {
            out.push((
                format!("{} {esn0} dB preamble {df} Hz", m.name()),
                m,
                esn0,
                pre.clone(),
                df,
            ));
        }
        for p in [0.25, 0.4] {
            let syms: Vec<u32> = (0..n)
                .map(|_| if rng.uniform() < p { 0 } else { rand(&mut rng) })
                .collect();
            out.push((
                format!("{} {esn0} dB unbalanced {p}", m.name()),
                m,
                esn0,
                syms,
                0.0,
            ));
        }
        let syms: Vec<u32> = (0..n)
            .map(|k| {
                if (k / 300) % 2 == 1 && rng.uniform() < 0.5 {
                    0
                } else {
                    rand(&mut rng)
                }
            })
            .collect();
        out.push((
            format!("{} {esn0} dB stretches", m.name()),
            m,
            esn0,
            syms,
            0.0,
        ));
    }
    out
}

/// Runs the [`data_mean_cases`] picked by `pick` at `speeds`, with and without the equalizer:
/// none may treat the data's mean as a residual carrier: nothing is removed (then the
/// demodulation is that of main before the removal: all 160 runs of the slow set gave the
/// same SER, MER and lock), and the differential SER is at most 35 % over the first 300
/// symbols after the preamble (main: up to 31 % at Fast / Hard, a slip in the transition from
/// the preamble; 0.7…2.8 % at Medium / Slow), 2 % over the next 600, 1 % from symbol 3000 on,
/// the carrier locked, the MER at least 15.3 (8-PSK) / 9.5 dB (QPSK). Returns the failures
/// and one line per run.
pub fn data_mean_runs(
    seeds: &[u64],
    pick: impl Fn(&DataMeanCase) -> bool,
    speeds: &[PllSpeed],
) -> (Vec<String>, Vec<String>) {
    let wins = [
        (PREAMBLE + 10, PREAMBLE + 300),
        (PREAMBLE + 300, PREAMBLE + 900),
        (3000, 14000),
    ];
    let (mut fails, mut lines) = (Vec::new(), Vec::new());
    for &seed in seeds {
        for c in data_mean_cases(seed).iter().filter(|c| pick(c)) {
            let (name, m, esn0, syms, df) = c;
            let mut rec = Rec::new(*m, *esn0, 6.0, 7 + seed);
            rec.syms = Some(syms.clone());
            let s = rec.build(|_| Some(0.0), |_| *df);
            for &pll in speeds {
                for eq in [false, true] {
                    let r = run(&s, *m, pll, eq);
                    let e = diff_ser(&r, syms, m.demod().0, &wins);
                    let st = &r.stats;
                    let mer_min = if *m == Mod::Psk8 { 15.3 } else { 9.5 };
                    let line = format!(
                        "{name} seed {seed} {} eq {eq}: SER {:.4} {:.4} {:.4}, MER {:.1}, locked {}, removed {:?}",
                        pll.name(),
                        e[0],
                        e[1],
                        e[2],
                        st.mer_db,
                        st.carrier_locked,
                        st.residual_carrier_share
                    );
                    if e[0] > 0.35
                        || e[1] > 0.02
                        || e[2] > 0.01
                        || !st.carrier_locked
                        || st.mer_db < mer_min
                        || st.residual_carrier_share.is_some()
                    {
                        fails.push(line.clone());
                    }
                    lines.push(line);
                }
            }
        }
    }
    (fails, lines)
}
