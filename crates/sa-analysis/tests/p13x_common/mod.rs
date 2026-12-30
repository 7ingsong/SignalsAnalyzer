//! Shared helpers of the P-13 tester (`p13x_*.rs`, `slow_p13x_*.rs`): the tracked `BR`
//! (P-11, P-13) on records whose symbol rate really changes.
//!
//! - [`Spec::build`]: a PSK / QAM / OQPSK record synthesised symbol by symbol at its own
//!   strobe times (RRC 0.35, unit energy per symbol), so the symbol rate can step or drift
//!   mid record ([`RateLaw`]); the sent indices and the symbol times are kept.
//! - [`model_track`]: the tracked BR the requirement describes, computed from the true rate:
//!   the loop's integrator during the acquisition (16 design integral time constants), then
//!   a running mean of the strobe period with a time constant
//!   `clamp(CLOCK_TAU_GROWTH·n, τ₀, cap)` (`τ = n`: the plain mean until the cap). The
//!   loop's applied period correction is taken as the true one (its proportional path
//!   follows a rate change within `1/kp` symbols), so the model is the averaging alone.
//! - Step response (`frac_crossing`) and deviation measures on [`DemodResult::track`].
#![allow(dead_code)]

#[path = "../m4t_common/mod.rs"]
pub mod m4t;

use m4t::Modu;
use m4t::measure_ber;
use sa_analysis::phaseplane::{self, DemodParams, DemodResult, PllSpeed, TRACK_EVERY, TrackPoint};
use sa_core::{Complex32, Samples, Selection, Signal};

/// How the true symbol rate moves over the record (a factor on [`Spec::br`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RateLaw {
    Const,
    /// The rate is multiplied by `1 + rel` from `at` seconds on.
    Step {
        at: f64,
        rel: f64,
    },
    /// The rate grows by `per_s` (relative) per second: `1 + per_s·t`.
    Drift {
        per_s: f64,
    },
}

impl RateLaw {
    pub fn factor(self, t: f64) -> f64 {
        match self {
            RateLaw::Const => 1.0,
            RateLaw::Step { at, rel } => {
                if t >= at {
                    1.0 + rel
                } else {
                    1.0
                }
            }
            RateLaw::Drift { per_s } => 1.0 + per_s * t,
        }
    }
}

/// One test record.
#[derive(Clone, Copy, Debug)]
pub struct Spec {
    pub modu: Modu,
    /// OQPSK: the Q rail half a symbol after the I rail (with [`Modu::QPSK`]).
    pub oqpsk: bool,
    pub sr: f64,
    pub fc: f64,
    /// The true symbol rate at t = 0, Bd.
    pub br: f64,
    pub rate: RateLaw,
    /// Es/N0, dB (`None`: noiseless).
    pub esn0: Option<f64>,
    pub secs: f64,
    pub complex: bool,
    pub seed: u64,
}

impl Spec {
    /// A complex record at 8 kHz, 1800 Hz (as `ht_common`), constant rate.
    pub fn new(modu: Modu, br: f64, esn0: f64, secs: f64, seed: u64) -> Spec {
        Spec {
            modu,
            oqpsk: false,
            sr: 8000.0,
            fc: 1800.0,
            br,
            rate: RateLaw::Const,
            esn0: Some(esn0),
            secs,
            complex: true,
            seed,
        }
    }

    /// Full-band SNR (sa-gen definition) for the Es/N0 at the nominal rate.
    fn snr_for(&self, esn0: f64) -> f64 {
        let k = if self.complex { 1.0 } else { 2.0 };
        esn0 - 10.0 * (self.sr / (k * self.br)).log10()
    }

    /// The record, its sent constellation indices and the centre time (s) of every symbol.
    pub fn build(&self) -> Rec {
        let len = (self.secs * self.sr) as usize;
        // Symbol centres: the first at half a symbol, then the local period.
        let mut times = Vec::new();
        let mut t = 0.5 / self.br;
        while t < self.secs {
            times.push(t);
            t += 1.0 / (self.br * self.rate.factor(t));
        }
        let c = self.modu.constellation();
        let idx = m4t::random_indices(times.len(), c.order(), self.seed ^ 0x5eed);
        let pts = m4t::points_of(&c, &idx);
        // RRC table over ±HALF symbols.
        const HALF: f64 = 8.0;
        const RES: f64 = 256.0;
        let table: Vec<f64> = (0..=(2.0 * HALF * RES) as usize)
            .map(|i| sa_gen::rrc(i as f64 / RES - HALF, 0.35))
            .collect();
        let h = |u: f64| -> f64 {
            let x = (u + HALF) * RES;
            if !(0.0..(2.0 * HALF * RES)).contains(&x) {
                return 0.0;
            }
            let i = x as usize;
            let f = x - i as f64;
            table[i] * (1.0 - f) + table[i + 1] * f
        };
        let mut y = vec![Complex32::new(0.0, 0.0); len];
        let mut add = |tc: f64, period: f64, a: Complex32| {
            let i0 = ((tc - HALF * period) * self.sr).ceil().max(0.0) as usize;
            let i1 = (((tc + HALF * period) * self.sr).floor() as usize + 1).min(len);
            for (i, v) in y.iter_mut().enumerate().take(i1).skip(i0) {
                let u = (i as f64 / self.sr - tc) / period;
                *v += a * h(u) as f32;
            }
        };
        for (k, (&tk, &(re, im))) in times.iter().zip(&pts).enumerate() {
            let period = match times.get(k + 1) {
                Some(&n) => n - tk,
                None => 1.0 / (self.br * self.rate.factor(tk)),
            };
            if self.oqpsk {
                add(tk, period, Complex32::new(re as f32, 0.0));
                add(tk + 0.5 * period, period, Complex32::new(0.0, im as f32));
            } else {
                add(tk, period, Complex32::new(re as f32, im as f32));
            }
        }
        let w = std::f64::consts::TAU * self.fc / self.sr;
        let samples = if self.complex {
            let v: Vec<Complex32> = y
                .iter()
                .enumerate()
                .map(|(i, &v)| v * Complex32::from_polar(1.0, (w * i as f64) as f32))
                .collect();
            Samples::Complex(v.into())
        } else {
            let v: Vec<f32> = y
                .iter()
                .enumerate()
                .map(|(i, &v)| (v * Complex32::from_polar(1.0, (w * i as f64) as f32)).re)
                .collect();
            Samples::Real(v.into())
        };
        let samples = match self.esn0 {
            Some(e) => sa_gen::add_awgn(&samples, self.snr_for(e), self.seed + 1000),
            None => samples,
        };
        Rec {
            signal: Signal::new(samples, self.sr, "p13x"),
            idx,
            times,
        }
    }

    /// Demodulation parameters at `pll` from the entered `br` (RRC 0.35, the record's
    /// carrier, AFC on as the default).
    pub fn params(&self, pll: PllSpeed, br: f64) -> DemodParams {
        let mut p = self.modu.dp(self.fc, br);
        p.rrc = Some(0.35);
        p.pll = pll;
        p.trajectory_symbols = 0;
        if self.oqpsk {
            p.offset = phaseplane::OffsetMode::On;
        }
        p
    }
}

/// A built record.
pub struct Rec {
    pub signal: Signal,
    pub idx: Vec<u32>,
    /// Centre time of every sent symbol, s.
    pub times: Vec<f64>,
}

impl Rec {
    /// The true symbol rate around sent symbol `k`, Bd.
    pub fn rate_at(&self, k: usize) -> f64 {
        let k = k.min(self.times.len() - 2);
        1.0 / (self.times[k + 1] - self.times[k])
    }

    /// The sent symbol nearest to time `t`.
    pub fn symbol_at(&self, t: f64) -> usize {
        self.times.partition_point(|&x| x < t)
    }
}

pub fn demod(s: &Signal, p: &DemodParams) -> DemodResult {
    demod_sel(s, &Selection::default(), p)
}

pub fn demod_sel(s: &Signal, sel: &Selection, p: &DemodParams) -> DemodResult {
    phaseplane::demodulate(s, sel, p, &sa_dsp::no_progress).expect("demod")
}

/// The running track points (without the last, the final statistics).
pub fn running(r: &DemodResult) -> &[TrackPoint] {
    &r.track[..r.track.len().saturating_sub(1)]
}

/// The clock loop's design integral time constant `kp/ki` of `pll`, symbols.
pub fn tau0(pll: PllSpeed) -> f64 {
    let (kp, ki) = phaseplane::loop_gains(pll.clock_bn());
    kp / ki
}

/// The clock's acquisition (16 design integral time constants), symbols.
pub fn acq(pll: PllSpeed) -> f64 {
    phaseplane::CLOCK_ACQ_TAUS * tau0(pll)
}

/// The tracked BR P-13 describes at every symbol `0..n` after a restart at symbol 0, for
/// the entered `entered` Br and the true rate `truth(k)`: `entered / (1 + i)` with `i` the
/// relative period correction `entered/truth − 1` during the acquisition, then its running
/// mean with the time constant `clamp(0.5·(k − acq), τ₀, cap)`.
pub fn model_track(
    pll: PllSpeed,
    entered: f64,
    truth: impl Fn(usize) -> f64,
    n: usize,
) -> Vec<f64> {
    let a = acq(pll);
    let t0 = tau0(pll);
    let cap = pll.clock_track_tau();
    let mut m: Option<f64> = None;
    (0..n)
        .map(|k| {
            let v = entered / truth(k) - 1.0;
            let age = k as f64 - a;
            if age >= 0.0 {
                let tau = (phaseplane::CLOCK_TAU_GROWTH * age).clamp(t0, cap);
                let mm = m.get_or_insert(v);
                *mm += (v - *mm) / tau;
            }
            entered / (1.0 + m.unwrap_or(v))
        })
        .collect()
}

/// The first point from symbol `from` on where `(br − b0)/(b1 − b0)` reaches `frac`
/// (values: `(symbol, br)`), `None` if never.
pub fn frac_crossing(
    pts: impl IntoIterator<Item = (usize, f64)>,
    from: usize,
    b0: f64,
    b1: f64,
    frac: f64,
) -> Option<usize> {
    pts.into_iter()
        .filter(|&(k, _)| k >= from)
        .find(|&(_, b)| (b - b0) / (b1 - b0) >= frac)
        .map(|(k, _)| k)
}

/// The track points as `(symbol, br)`.
pub fn track_pts(r: &DemodResult) -> Vec<(usize, f64)> {
    running(r).iter().map(|t| (t.symbol, t.br)).collect()
}

/// Largest `|br − want(symbol)|` over the track points in `from..to`.
pub fn dev_in(r: &DemodResult, from: usize, to: usize, want: impl Fn(usize) -> f64) -> f64 {
    running(r)
        .iter()
        .filter(|t| (from..to).contains(&t.symbol))
        .map(|t| (t.br - want(t.symbol)).abs())
        .fold(0.0, f64::max)
}

/// Peak-to-peak of the tracked BR over the track points in `from..to`.
pub fn p2p_in(r: &DemodResult, from: usize, to: usize) -> f64 {
    let v: Vec<f64> = running(r)
        .iter()
        .filter(|t| (from..to).contains(&t.symbol))
        .map(|t| t.br)
        .collect();
    let lo = v.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if v.is_empty() { 0.0 } else { hi - lo }
}

/// Measured [`STEP_FRAC`] point of the step must come within this factor of the model's
/// (plus the loop's own settling, a few design integral time constants, and the track grid).
pub const LAG_FACTOR: f64 = 1.15;

/// Share of a rate step whose crossing [`check_step`] times: half (with the plain mean of
/// P-13 at `2·n₀` for a step `n₀` symbols after the acquisition; 90 % would take `10·n₀`,
/// longer than the records).
pub const STEP_FRAC: f64 = 0.5;

/// Checks one demodulation of a record whose rate steps by `rel` at `step_t` s: the [`STEP_FRAC`] point of the shown BR against the
/// model ([`LAG_FACTOR`]), the final value, and the bits through the step (no strobe
/// lost or doubled, no clock slip, at most `max_cycle_slips` carrier slips, BER at most
/// `ber_max`). Returns failure texts.
pub fn check_step(
    tag: &str,
    rec: &Rec,
    r: &DemodResult,
    pll: PllSpeed,
    (step_t, rel): (f64, f64),
    ber_max: f64,
    max_cycle_slips: usize,
) -> Vec<String> {
    let mut fails = Vec::new();
    let ks = rec.symbol_at(step_t);
    let b0 = rec.rate_at(0);
    let b1 = b0 * (1.0 + rel);
    let n = r.symbols.len();
    let model = model_track(pll, r.params.br, |k| rec.rate_at(k), n);
    let m90 = frac_crossing(model.iter().copied().enumerate(), ks, b0, b1, STEP_FRAC);
    let got = track_pts(r);
    let g90 = frac_crossing(got.iter().copied(), ks, b0, b1, STEP_FRAC);
    let fin = r.tracked_final().br;
    // Bits from symbol 2000 to the end (through the step), per block of 1000: a clock slip
    // at the step shows as a change of the alignment.
    let ber = measure_ber(r, &rec.idx, 2000, 1000);
    println!(
        "{tag:28} 50 % after {:>7?} symbols (model {:>7?}), final {fin:.4} (want {b1:.4}), MER \
         {:.2}, BER {:.2e}, slips {} / clock {}, symbols {n} of {}",
        g90.map(|g| g - ks),
        m90.map(|m| m - ks),
        r.stats.mer_db,
        ber.ber(),
        ber.slips,
        ber.clock_slips,
        rec.times.len()
    );
    match (g90, m90) {
        (Some(g), Some(m)) => {
            let slack = 4.0 * tau0(pll) + 2.0 * TRACK_EVERY as f64;
            let limit = ks as f64 + LAG_FACTOR * (m - ks) as f64 + slack;
            if g as f64 > limit {
                fails.push(format!(
                    "{tag}: 50 % after {} symbols, limit {:.0}",
                    g - ks,
                    limit - ks as f64
                ));
            }
            // Not shown much earlier than the window allows either (the doc's lag is real).
            if ((g - ks) as f64) < 0.5 * (m - ks) as f64 {
                fails.push(format!(
                    "{tag}: 50 % after only {} symbols (model {})",
                    g - ks,
                    m - ks
                ));
            }
        }
        (None, Some(_)) => fails.push(format!("{tag}: the shown BR never reached 50 %")),
        (_, None) => fails.push(format!("{tag}: record too short for the model's 50 %")),
    }
    let mlast = *model.last().unwrap();
    if (fin - mlast).abs() > 0.15 * (b1 - b0).abs() + 0.01 {
        fails.push(format!("{tag}: final {fin:.4}, model {mlast:.4}"));
    }
    // A strobe slipped (lost or doubled) leaves the count of the demodulated symbols off the
    // sent ones (the first and last symbol may fall either way).
    let lost = rec.times.len() as i64 - n as i64;
    if lost.abs() > 2 {
        fails.push(format!(
            "{tag}: {lost} symbols lost ({n} of {})",
            rec.times.len()
        ));
    }
    if !r.stats.clock_locked
        || ber.clock_slips > 0
        || ber.slips - ber.clock_slips > max_cycle_slips
        || ber.ber() > ber_max
    {
        fails.push(format!(
            "{tag}: clock locked {}, BER {:.2e}, slips {} / {}",
            r.stats.clock_locked,
            ber.ber(),
            ber.slips,
            ber.clock_slips
        ));
    }
    fails
}
