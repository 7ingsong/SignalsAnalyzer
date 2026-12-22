//! Shared cases of the tester's pass on the P-12 gap follow-ups (`SymbolSync::gap_ended` /
//! `gap_afc`): bursts of a drifting M-PSK around a gap of noise (or a signal 15 dB down) at
//! 2400 and 1200 Bd, a gap near the end of the record, continuously faded records that must
//! not restart, QAM-16 after a gap. `p12t4_gaps.rs` runs reduced sets, `slow_p12t4_gaps.rs`
//! the full matrix (fresh seeds 201…). Records: complex I/Q, 8 kHz, RRC 0.35, carrier
//! 1800 Hz, AWGN constant over the record at the given Es/N0 of the full-level signal.

#![allow(dead_code)]

use crate::ht_common::{Mod, demod, limit, params};
use sa_analysis::phaseplane::{DemodResult, PllSpeed};
use sa_core::{Complex32, Samples, Signal};
use sa_gen::{Constellation, Pulse, ShapedParams};
use std::f64::consts::TAU;

pub const SR: f64 = 8000.0;
pub const FC: f64 = 1800.0;

/// A record at any symbol rate (complex I/Q, [`SR`], RRC 0.35, carrier [`FC`]).
#[derive(Clone, Copy, Debug)]
pub struct G {
    pub m: Mod,
    pub br: f64,
    pub esn0: f64,
    pub secs: f64,
    pub seed: u64,
}

impl G {
    /// The record with the signal's gain `gain_db(t)` (None: no signal) and carrier offset
    /// `df(t)` Hz from [`FC`] (phase continuous), AWGN at `esn0` relative to the 0 dB signal.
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
            baud: self.br,
            len,
            amp: 1.0,
            complex: true,
            seed: self.seed,
        };
        let Samples::Complex(x) = sa_gen::shaped(&p) else {
            unreachable!()
        };
        let ps = x.iter().map(|v| f64::from(v.norm_sqr())).sum::<f64>() / len as f64;
        let mut ph = 0.0f64;
        let mut y = Vec::with_capacity(len);
        for (i, v) in x.iter().enumerate() {
            let t = i as f64 / SR;
            let s = match gain_db(t) {
                Some(g) => *v * 10f64.powf(g / 20.0) as f32 * Complex32::from_polar(1.0, ph as f32),
                None => Complex32::new(0.0, 0.0),
            };
            y.push(s);
            ph = (ph + TAU * df(t) / SR) % TAU;
        }
        let n0 = ps / 10f64.powf(self.esn0 / 10.0) * SR / self.br;
        let Samples::Complex(n) = sa_gen::white_noise(len, n0.sqrt(), true, self.seed + 1000)
        else {
            unreachable!()
        };
        for (a, b) in y.iter_mut().zip(n.iter()) {
            *a += *b;
        }
        Signal::new(Samples::Complex(y.into()), SR, "p12t4")
    }
}

pub fn run(s: &Signal, m: Mod, br: f64, pll: PllSpeed, eq: bool, afc: bool) -> DemodResult {
    let mut p = params(m, pll, FC, br);
    p.eq.enabled = eq;
    p.afc = afc;
    demod(s, &p)
}

/// Largest distance of the tracked carrier from `FC + df(t)` over `t0…t1` s (first pass).
pub fn dev(r: &DemodResult, br: f64, t0: f64, t1: f64, df: impl Fn(f64) -> f64) -> f64 {
    let end = r
        .pass_starts
        .iter()
        .copied()
        .find(|&s| s > 0)
        .unwrap_or(usize::MAX);
    r.track
        .iter()
        .filter(|p| p.symbol < end)
        .filter(|p| {
            let t = p.symbol as f64 / br;
            t >= t0 && t < t1
        })
        .map(|p| (p.carrier_hz - FC - df(p.symbol as f64 / br)).abs())
        .fold(0.0, f64::max)
}

/// Gap level: no signal, or the signal this many dB down (a gap 10…20 dB under the bursts
/// the fade guard does not take as the level).
#[derive(Clone, Copy, Debug)]
pub enum Gap {
    Noise,
    Down(f64),
}

/// One gap run: `(modulation, Es/N0 dB, Br, gap s, gap level, drift Hz/s, PLL, equalizer,
/// seed)`.
pub type GapRun = (Mod, f64, f64, f64, Gap, f64, PllSpeed, bool, u64);

/// Start of the gap, s (burst 1 is 0…[`GAP_AT`]).
pub const GAP_AT: f64 = 4.0;
/// Length of burst 2, s.
pub const BURST2: f64 = 5.0;
/// Burst 2 is measured from this long after its start, s (P-12's "from 1.2…1.5 s after each
/// burst's start").
pub const SETTLE: f64 = 1.5;

/// The record of a gap run: burst 1 over 0…[`GAP_AT`] s, the gap, burst 2 for [`BURST2`] s;
/// the carrier 10 Hz off at 0 drifting `rate` Hz/s throughout (also through the gap).
pub fn gap_signal(
    m: Mod,
    esn0: f64,
    br: f64,
    gap: f64,
    level: Gap,
    rate: f64,
    seed: u64,
) -> Signal {
    let end = GAP_AT + gap + BURST2;
    let g = G {
        m,
        br,
        esn0,
        secs: end,
        seed,
    };
    g.build(
        move |t| {
            if (GAP_AT..GAP_AT + gap).contains(&t) {
                match level {
                    Gap::Noise => None,
                    Gap::Down(db) => Some(-db),
                }
            } else {
                Some(0.0)
            }
        },
        move |t| 10.0 + rate * t,
    )
}

/// Runs a gap case: burst 2's deviation from [`SETTLE`] after its start to the end, burst 1's
/// over 1.5 s…[`GAP_AT`] (printed only: the first acquisition is not the gap's), the final
/// carrier's error and the run's line. Fails (`true`) when burst 2 is over the speed's limit.
pub fn gap_run(s: &Signal, run_: &GapRun) -> (bool, f64, String) {
    let &(m, esn0, br, gap, level, rate, pll, eq, seed) = run_;
    let df = move |t: f64| 10.0 + rate * t;
    let end = GAP_AT + gap + BURST2;
    let r = run(s, m, br, pll, eq, true);
    let d1 = dev(&r, br, 1.5, GAP_AT, df);
    let d2 = dev(&r, br, GAP_AT + gap + SETTLE, end, df);
    let fin = r.stats.final_carrier_hz - FC - df(end);
    let line = format!(
        "{} {esn0} dB {br} Bd gap {gap} s {level:?} {rate:+} Hz/s {} eq {eq} seed {seed}: \
         burst 1 {d1:.2}, burst 2 {d2:.2} Hz (limit {}), final {fin:+.2}, AFC {:?}, MER {:.2}, \
         locked {}",
        m.name(),
        pll.name(),
        limit(pll),
        r.stats.afc_offset_hz,
        r.stats.mer_db,
        r.stats.carrier_locked
    );
    (d2 > limit(pll), d2, line)
}

/// Runs `runs` on up to 4 threads, building each distinct record once. Returns the failures
/// and all lines (sorted), and the largest burst-2 deviation per PLL limit (3 / 6 Hz).
pub fn gap_sweep(runs: &[GapRun]) -> (Vec<String>, Vec<String>, (f64, f64)) {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};
    let next = AtomicUsize::new(0);
    let out = Mutex::new(Vec::new());
    std::thread::scope(|sc| {
        for _ in 0..4 {
            sc.spawn(|| {
                loop {
                    let j = next.fetch_add(1, Ordering::Relaxed);
                    let Some(r) = runs.get(j) else {
                        break;
                    };
                    let &(m, esn0, br, gap, level, rate, _, _, seed) = r;
                    let s = gap_signal(m, esn0, br, gap, level, rate, seed);
                    let (fail, d2, line) = gap_run(&s, r);
                    out.lock().unwrap().push((fail, d2, limit(r.6), line));
                }
            });
        }
    });
    let mut v = out.into_inner().unwrap();
    v.sort_by(|a, b| a.3.cmp(&b.3));
    let mut worst = (0.0f64, 0.0f64);
    for (_, d2, lim, _) in &v {
        if *lim <= 3.0 {
            worst.0 = worst.0.max(*d2);
        } else {
            worst.1 = worst.1.max(*d2);
        }
    }
    let fails = v.iter().filter(|x| x.0).map(|x| x.3.clone()).collect();
    let lines = v.into_iter().map(|x| x.3).collect();
    (fails, lines, worst)
}

/// A gap close to the end of the record: burst 0…6 s, a `gap` s gap, then a tail burst of
/// `tail` s that ends the record (shorter than the AFC's 2048-symbol block: no gap check runs
/// on it), carrier steady `off` Hz off. Returns the final carrier's error, the tracked
/// carrier's deviation over 2…6 s and the line.
#[allow(clippy::too_many_arguments)]
pub fn tail_run(
    m: Mod,
    esn0: f64,
    br: f64,
    gap: f64,
    tail: f64,
    off: f64,
    pll: PllSpeed,
    eq: bool,
    seed: u64,
) -> (f64, f64, String) {
    let end = 6.0 + gap + tail;
    let g = G {
        m,
        br,
        esn0,
        secs: end,
        seed,
    };
    let s = g.build(
        move |t| (!(6.0..6.0 + gap).contains(&t)).then_some(0.0),
        move |_| off,
    );
    let r = run(&s, m, br, pll, eq, true);
    let fin = r.stats.final_carrier_hz - FC - off;
    let d = dev(&r, br, 2.0, 6.0, move |_| off);
    let line = format!(
        "{} {br} Bd gap {gap} s tail {tail} s off {off:+} {} eq {eq} seed {seed}: final {fin:+.2}, \
         before the gap {d:.2}, AFC {:?}, locked {}",
        m.name(),
        pll.name(),
        r.stats.afc_offset_hz,
        r.stats.carrier_locked
    );
    (fin, d, line)
}

/// QSB gain `−depth·((1 − cos 2πt/period)/2)³` dB (as `slow_p12t3_fading.rs`).
pub fn qsb_gain(depth: f64, period: f64) -> impl Fn(f64) -> Option<f64> {
    move |t| Some(-depth * (0.5 * (1.0 - (TAU * t / period).cos())).powi(3))
}

/// FNV-1a over the symbols, the track and the stats (as `p12t2_common::fingerprint`).
pub fn fingerprint(r: &DemodResult) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut eat = |b: &[u8]| {
        for &x in b {
            h ^= u64::from(x);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    };
    for s in &r.symbols {
        eat(&s.z.re.to_bits().to_le_bytes());
        eat(&s.z.im.to_bits().to_le_bytes());
        eat(&[s.index]);
    }
    for t in &r.track {
        eat(&t.symbol.to_le_bytes());
        eat(&t.carrier_hz.to_bits().to_le_bytes());
    }
    let st = &r.stats;
    eat(&st.final_carrier_hz.to_bits().to_le_bytes());
    eat(&st.mer_db.to_bits().to_le_bytes());
    eat(&[u8::from(st.carrier_locked)]);
    eat(&st.afc_offset_hz.unwrap_or(f64::NAN).to_bits().to_le_bytes());
    h
}
