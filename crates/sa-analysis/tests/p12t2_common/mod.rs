//! Shared helpers of the tester's second round on the P-12 residual-carrier follow-ups
//! (`p12t2_tester.rs`, `slow_p12t2_residual_sweeps.rs`): drifting tones added to a
//! `p12t_common::Rec` record, preamble symbol lists, the displayed carrier share, a streaming
//! run with a manual loop reset mid-record, the drift / preamble / dominated case runners and
//! the fingerprints of runs on records without a residual carrier (compared with main's).

#![allow(dead_code)]

use crate::ht_common::{Mod, limit};
use crate::p12t_common::{BR, FC, Rec, SR, dev, run};
use sa_analysis::phaseplane::{DemodParams, DemodResult, FrontEnd, PllSpeed, SymbolSync};
use sa_core::{Complex32, Samples, Signal};
use std::f64::consts::TAU;

/// `s` (a `Rec` record built at `esn0`) with a tone at `FC + f(t)` Hz added over `from…to` s,
/// `db` over the noise in the symbol band (the signal's power from the record's total:
/// `P = ps·(1 + SR/(BR·Es/N0))`). Phase continuous.
pub fn add_tone(
    s: &Signal,
    esn0: f64,
    db: f64,
    (from, to): (f64, f64),
    f: impl Fn(f64) -> f64,
) -> Signal {
    let Samples::Complex(x) = &s.samples else {
        unreachable!()
    };
    let total = x.iter().map(|v| f64::from(v.norm_sqr())).sum::<f64>() / x.len() as f64;
    let e = 10f64.powf(esn0 / 10.0);
    let ps = total / (1.0 + SR / (BR * e));
    let a = (ps / e * 10f64.powf(db / 10.0)).sqrt() as f32;
    let mut ph = 0.0f64;
    let y: Vec<Complex32> = x
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let t = i as f64 / SR;
            let out = if (from..to).contains(&t) {
                *v + Complex32::from_polar(a, ph as f32)
            } else {
                *v
            };
            ph = (ph + TAU * (FC + f(t)) / SR) % TAU;
            out
        })
        .collect();
    Signal::new(Samples::Complex(y.into()), SR, "p12t2 tone")
}

/// `n` M-PSK symbol indices: symbol 0 for the first `pre`, then random (`seed`).
pub fn preamble_syms(m: Mod, pre: usize, n: usize, seed: u64) -> Vec<u32> {
    let mut rng = sa_gen::Rng::new(seed);
    let order = u64::from(m.demod().0);
    (0..n)
        .map(|k| {
            if k < pre {
                0
            } else {
                (rng.next_u64() % order) as u32
            }
        })
        .collect()
}

/// Symbols in a record of `secs` s (with a margin for the generator).
pub fn n_syms(secs: f64) -> usize {
    (secs * BR) as usize + 10
}

/// The share of the stored (displayed) symbols' power in their mean over `from..to`.
pub fn shown_share(r: &[sa_analysis::phaseplane::Symbol], from: usize, to: usize) -> f64 {
    let s = &r[from.min(r.len())..to.min(r.len())];
    let n = s.len().max(1) as f64;
    let (mut re, mut im, mut p) = (0.0, 0.0, 0.0);
    for v in s {
        re += f64::from(v.z.re);
        im += f64::from(v.z.im);
        p += f64::from(v.z.norm_sqr());
    }
    (re * re + im * im) / (n * n) / (p / n).max(1e-30)
}

/// One line about a run.
pub fn line(tag: &str, r: &DemodResult, d: f64) -> String {
    format!(
        "{tag}: dev {d:.2}, removed {:?}, MER {:.2}, locked {}, AFC {:?}, final {:.2}",
        r.stats.residual_carrier_share,
        r.stats.mer_db,
        r.stats.carrier_locked,
        r.stats.afc_offset_hz,
        r.stats.final_carrier_hz
    )
}

/// The library's front end and synchronizer over the whole record as `demodulate` runs
/// them (one pass, AFC wide source attached), with [`SymbolSync::reset_loops`] called once the
/// synchronizer has counted `reset_at` symbols (the PhasePlane's loops restarted by hand in the
/// middle of the record; `None`: never). Returns the synchronizer after the flush and the
/// symbol count at the reset.
pub fn stream_with_reset(
    s: &Signal,
    p: &DemodParams,
    reset_at: Option<usize>,
) -> (SymbolSync, Option<usize>) {
    let sr = s.info.sample_rate;
    let range = (0, s.samples.len());
    let fe = FrontEnd::for_input(sr, p.carrier, p.br, p.rrc, false);
    let mut sync = SymbolSync::new(p, fe.out_rate(), p.carrier);
    if p.afc {
        sync.set_wide_source(&s.samples, range, sr, false);
    }
    let total = fe.out_len(range);
    sync.set_stats_from(0);
    sync.start_pass();
    let chunk = 2048;
    let mut at = None;
    let mut j = 0;
    while j < total {
        let j1 = (j + chunk).min(total);
        let x = fe
            .block(&s.samples, range, (j, j1), &sa_dsp::no_progress)
            .expect("block");
        sync.push(&x);
        if at.is_none() && reset_at.is_some_and(|n| sync.count >= n) {
            at = Some(sync.symbols.len());
            sync.reset_loops();
        }
        j = j1;
    }
    sync.flush();
    (sync, at)
}

/// One drifting residual-carrier run: `(modulation, Es/N0, carrier share, Hz/s, PLL, eq,
/// seed)`; 10 s from 10 Hz off.
pub type DriftCase = (Mod, f64, f64, f64, PllSpeed, bool, u64);

/// The record of a [`DriftCase`]: modulation, Es/N0, carrier share, rate (bits), seed.
type DriftKey = (usize, u64, u64, u64, u64);

/// Runs the drifting residual-carrier cases: a run fails when the tracked carrier is more
/// than the speed's limit off after 1.5 s, or a QPSK / 8-PSK does not report the removal, or
/// a BPSK does (a BPSK keeps its carrier). Returns `(failures, lines)`.
pub fn drift_cases(cases: &[DriftCase]) -> (Vec<String>, Vec<String>) {
    let (mut fails, mut lines) = (Vec::new(), Vec::new());
    let mut cache: Option<(DriftKey, Signal)> = None;
    for &(m, esn0, resid, rate, pll, eq, seed) in cases {
        let df = move |t: f64| 10.0 + rate * t;
        let key = (
            m as usize,
            esn0.to_bits(),
            resid.to_bits(),
            rate.to_bits(),
            seed,
        );
        if cache.as_ref().is_none_or(|c| c.0 != key) {
            let mut rec = Rec::new(m, esn0, 10.0, seed);
            rec.resid = resid;
            cache = Some((key, rec.build(|_| Some(0.0), df)));
        }
        let s = &cache.as_ref().expect("built").1;
        let r = run(s, m, pll, eq);
        let d = dev(&r, 0, 1.5, 10.0, df);
        let tag = format!(
            "{} {esn0} dB {resid} {rate:+} Hz/s {} eq {eq} seed {seed}",
            m.name(),
            pll.name()
        );
        let l = line(&tag, &r, d);
        let removed = r.stats.residual_carrier_share.is_some();
        let want_removed = m != Mod::Bpsk;
        if d > limit(pll) || removed != want_removed {
            fails.push(l.clone());
        }
        lines.push(l);
    }
    (fails, lines)
}

/// One preamble case: `(modulation, Es/N0, preamble symbols, carrier share of the data,
/// Hz off, PLL, eq, seed)`; 8 s.
pub type PreambleCase = (Mod, f64, usize, f64, f64, PllSpeed, bool, u64);

/// An unmodulated preamble (symbol 0 for `pre` symbols), then random data with `resid` of the
/// power in a residual carrier (the carrier is there during the preamble too), `off` Hz off the
/// entered carrier, 8 s.
pub fn preamble_record(m: Mod, esn0: f64, pre: usize, resid: f64, off: f64, seed: u64) -> Signal {
    let mut rec = Rec::new(m, esn0, 8.0, seed);
    rec.resid = resid;
    rec.syms = Some(preamble_syms(m, pre, n_syms(8.0), seed));
    rec.build(|_| Some(0.0), move |_| off)
}

/// Runs the preamble cases whose data carry a residual carrier of at most 15 %, each against
/// the same record without the preamble (random data from the start, the same noise): a run
/// fails when
/// - the record without the preamble has the carrier removed (share within 0.04 of the data's)
///   and the one with it does not, or its share is more than 0.04 off;
/// - the tracked carrier is more than the speed's limit off over 3…8 s while the record without
///   the preamble is within it.
///
/// So what fails is what the preamble costs (the carrier-dominated latch it sets); limits of
/// the record itself (e.g. no removal with the equalizer at a low S/N) are not counted.
/// Returns `(failures, lines)`.
pub fn preamble_cases(cases: &[PreambleCase]) -> (Vec<String>, Vec<String>) {
    let (mut fails, mut lines) = (Vec::new(), Vec::new());
    for &(m, esn0, pre, resid, off, pll, eq, seed) in cases {
        let s = preamble_record(m, esn0, pre, resid, off, seed);
        let s0 = preamble_record(m, esn0, 0, resid, off, seed);
        let (r, r0) = (run(&s, m, pll, eq), run(&s0, m, pll, eq));
        let d = dev(&r, 0, 3.0, 8.0, move |_| off);
        let d0 = dev(&r0, 0, 3.0, 8.0, move |_| off);
        let tag = format!(
            "{} {esn0} dB preamble {pre} + {resid} {off} Hz {} eq {eq} seed {seed}",
            m.name(),
            pll.name()
        );
        let good = |x: Option<f64>| x.is_some_and(|x| (x - resid).abs() <= 0.04);
        let (sh, sh0) = (
            r.stats.residual_carrier_share,
            r0.stats.residual_carrier_share,
        );
        let l = format!(
            "{} (without the preamble: dev {d0:.2}, removed {sh0:?})",
            line(&tag, &r, d)
        );
        let lost = good(sh0) && !good(sh);
        let worse = d > limit(pll) && d0 <= limit(pll);
        if lost || worse || (sh.is_some() && !good(sh)) {
            fails.push(l.clone());
        }
        lines.push(l);
    }
    (fails, lines)
}

/// One carrier-dominated case after a preamble: `(modulation, Es/N0, preamble symbols,
/// carrier share, Hz off, PLL, eq, seed)`.
pub type DominatedAfterPreamble = (Mod, f64, usize, f64, f64, PllSpeed, bool, u64);

/// Carrier-dominated PSKs after an unmodulated preamble: the release of the
/// carrier-dominated state after the preamble must not clean them. A run fails when it reports
/// a removal that the same record without the preamble (random data from the start) does not
/// (the developer's sweep shows main cleaning some 50 % carriers at a low S/N, which read
/// under the 40 % of the carrier-dominated test: those are not new). Returns `(failures,
/// lines)`.
pub fn dominated_after_preamble(cases: &[DominatedAfterPreamble]) -> (Vec<String>, Vec<String>) {
    let (mut fails, mut lines) = (Vec::new(), Vec::new());
    // The record without the preamble does not depend on the preamble's length: demodulated
    // once per case.
    let mut without_runs = std::collections::HashMap::new();
    for &(m, esn0, pre, resid, off, pll, eq, seed) in cases {
        let with = preamble_record(m, esn0, pre, resid, off, seed);
        let a = run(&with, m, pll, eq).stats.residual_carrier_share;
        let key = (
            m.name(),
            esn0.to_bits(),
            resid.to_bits(),
            off.to_bits(),
            pll.name(),
            eq,
            seed,
        );
        let b = *without_runs.entry(key).or_insert_with(|| {
            let without = preamble_record(m, esn0, 0, resid, off, seed);
            run(&without, m, pll, eq).stats.residual_carrier_share
        });
        let l = format!(
            "{} {esn0} dB preamble {pre} + {resid} {off} Hz {} eq {eq} seed {seed}: removed {a:?} \
             (without the preamble {b:?})",
            m.name(),
            pll.name()
        );
        if a.is_some() && b.is_none() {
            fails.push(l.clone());
        }
        lines.push(l);
    }
    (fails, lines)
}

/// FNV-1a over the stored symbols (soft value bits and decision), the statistics' carrier,
/// MER, lock and AFC, and the track: a fingerprint of a whole run.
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

/// A record without a residual carrier for the golden comparison with main.
pub struct Golden {
    pub name: &'static str,
    pub m: Mod,
    pub pll: PllSpeed,
    pub eq: bool,
    pub build: fn() -> Signal,
}

fn g_8psk_25hz() -> Signal {
    Rec::new(Mod::Psk8, 14.0, 6.0, 81).build(|_| Some(0.0), |_| 25.0)
}

fn g_qpsk_drift() -> Signal {
    Rec::new(Mod::Qpsk, 10.0, 8.0, 82).build(|_| Some(0.0), |t| 10.0 + 2.0 * t)
}

fn g_8psk_drift5() -> Signal {
    Rec::new(Mod::Psk8, 14.0, 8.0, 83).build(|_| Some(0.0), |t| 10.0 + 5.0 * t)
}

fn g_8psk_cw() -> Signal {
    // A steady CW 100 Hz off, 15 dB over the noise in the band (P-12's interferer case).
    let mut rec = Rec::new(Mod::Psk8, 14.0, 6.0, 84);
    rec.tone = Some((0.0, 100.0, 15.0));
    rec.build(|_| Some(0.0), |_| 20.0)
}

fn g_8psk_weak_cw() -> Signal {
    // A weak 8-PSK with a strong CW 60 Hz off: the AFC's tone paths run.
    let mut rec = Rec::new(Mod::Psk8, 8.0, 6.0, 85);
    rec.tone = Some((0.0, 60.0, 20.0));
    rec.build(|_| Some(0.0), |_| 15.0)
}

fn g_8psk_drifting_cw() -> Signal {
    // A CW drifting 4 Hz/s from 40 Hz off (the piecewise tone removal could follow it).
    let s = Rec::new(Mod::Psk8, 12.0, 6.0, 86).build(|_| Some(0.0), |_| 0.0);
    add_tone(&s, 12.0, 15.0, (0.0, 6.0), |t| 40.0 + 4.0 * t)
}

fn g_bpsk() -> Signal {
    Rec::new(Mod::Bpsk, 10.0, 6.0, 87).build(|_| Some(0.0), |_| 30.0)
}

fn g_qam16() -> Signal {
    Rec::new(Mod::Qam16, 20.0, 5.0, 88).build(|_| Some(0.0), |_| 5.0)
}

fn g_bursts() -> Signal {
    Rec::new(Mod::Psk8, 12.0, 12.0, 89).build(
        |t| ((1.0..5.0).contains(&t) || t >= 8.0).then_some(0.0),
        |t| if t < 6.0 { 0.0 } else { 60.0 },
    )
}

fn g_preamble() -> Signal {
    // An unmodulated preamble without any residual carrier in the data.
    let mut rec = Rec::new(Mod::Psk8, 14.0, 6.0, 90);
    rec.syms = Some(preamble_syms(Mod::Psk8, 1200, n_syms(6.0), 90));
    rec.build(|_| Some(0.0), |_| 25.0)
}

/// The golden records (none has a residual carrier).
pub fn goldens() -> Vec<Golden> {
    let g = |name, m, pll, eq, build| Golden {
        name,
        m,
        pll,
        eq,
        build,
    };
    use PllSpeed::*;
    vec![
        g(
            "8-PSK 25 Hz",
            Mod::Psk8,
            Medium,
            false,
            g_8psk_25hz as fn() -> Signal,
        ),
        g("8-PSK 25 Hz", Mod::Psk8, Hard, true, g_8psk_25hz),
        g("QPSK drift 2", Mod::Qpsk, Hard, false, g_qpsk_drift),
        g("QPSK drift 2", Mod::Qpsk, Fast, true, g_qpsk_drift),
        g("8-PSK drift 5", Mod::Psk8, Hard, false, g_8psk_drift5),
        g("8-PSK drift 5", Mod::Psk8, Hard, true, g_8psk_drift5),
        g("8-PSK CW 100", Mod::Psk8, Medium, false, g_8psk_cw),
        g("8-PSK CW 100", Mod::Psk8, Hard, true, g_8psk_cw),
        g("8-PSK weak CW 60", Mod::Psk8, Fast, false, g_8psk_weak_cw),
        g("8-PSK weak CW 60", Mod::Psk8, Hard, true, g_8psk_weak_cw),
        g(
            "8-PSK drifting CW",
            Mod::Psk8,
            Medium,
            false,
            g_8psk_drifting_cw,
        ),
        g(
            "8-PSK drifting CW",
            Mod::Psk8,
            Hard,
            true,
            g_8psk_drifting_cw,
        ),
        g("BPSK 30 Hz", Mod::Bpsk, Medium, false, g_bpsk),
        g("BPSK 30 Hz", Mod::Bpsk, Hard, true, g_bpsk),
        g("QAM-16", Mod::Qam16, Medium, true, g_qam16),
        g("8-PSK bursts", Mod::Psk8, Fast, false, g_bursts),
        g("8-PSK bursts", Mod::Psk8, Hard, true, g_bursts),
        g("8-PSK preamble", Mod::Psk8, Medium, false, g_preamble),
        g("8-PSK preamble", Mod::Psk8, Hard, true, g_preamble),
    ]
}

/// The fingerprint and a short summary of a golden run.
pub fn golden_run(g: &Golden) -> (u64, String) {
    let s = (g.build)();
    let r = run(&s, g.m, g.pll, g.eq);
    (
        fingerprint(&r),
        format!(
            "{} {} eq {}: final {:.4}, MER {:.3}, AFC {:?}, locked {}, removed {:?}",
            g.name,
            g.pll.name(),
            g.eq,
            r.stats.final_carrier_hz,
            r.stats.mer_db,
            r.stats.afc_offset_hz,
            r.stats.carrier_locked,
            r.stats.residual_carrier_share
        ),
    )
}
