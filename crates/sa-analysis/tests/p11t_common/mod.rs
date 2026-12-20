//! Shared cases of the P-11 tests of PhasePlane on I/Q records with Br above Fd/2
//! (`p11t_iq_high_br.rs`, `slow_p11t_iq_high_br.rs`): a complex BPSK / QPSK / OQPSK (RRC)
//! at Fs = 48 kHz is demodulated and compared with the same symbols generated at 96 kHz
//! (where Br < Fd/2): both lock, the MERs agree within ~1 dB, the bits match the source and
//! the times / Br / carrier are in the record's units.
#![allow(dead_code)]

#[path = "../m4t_common/mod.rs"]
pub mod m4t_common;

pub use m4t_common::*;
use sa_analysis::phaseplane::{DemodResult, OffsetMode};
use sa_core::Signal;

/// One modulation of the P-11 cases.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Mod {
    Bpsk,
    Qpsk,
    Oqpsk,
}

impl Mod {
    pub fn name(self) -> &'static str {
        match self {
            Mod::Bpsk => "BPSK",
            Mod::Qpsk => "QPSK",
            Mod::Oqpsk => "OQPSK",
        }
    }

    fn modu(self) -> Modu {
        match self {
            Mod::Bpsk => Modu::BPSK,
            _ => Modu::QPSK,
        }
    }
}

/// A P-11 case: modulation, Br, carrier offset (Hz), Es/N0 (dB), seed.
#[derive(Debug, Clone, Copy)]
pub struct Case {
    pub m: Mod,
    pub br: f64,
    pub fc: f64,
    pub esn0: f64,
    pub alpha: f64,
    pub nsym: usize,
    pub seed: u64,
}

impl Case {
    pub fn new(m: Mod, br: f64, seed: u64) -> Case {
        Case {
            m,
            br,
            fc: 700.0,
            esn0: 20.0,
            alpha: 0.35,
            nsym: 12_000,
            seed,
        }
    }

    /// The complex signal at `sr` and the sent indices (the same symbols at every rate).
    pub fn build(&self, sr: f64) -> (Signal, Vec<u32>) {
        let mut sp = Spec::new(self.m.modu(), Some(self.esn0), self.seed);
        sp.sr = sr;
        sp.fc = self.fc;
        sp.br = self.br;
        sp.alpha = Some(self.alpha);
        sp.nsym = self.nsym;
        sp.complex = true;
        sp.extra.q_offset = self.m == Mod::Oqpsk;
        sp.build()
    }

    /// Demodulator parameters (carrier entered 0.3 % of Br off, AFC on, matched RRC).
    pub fn dp(&self) -> sa_analysis::phaseplane::DemodParams {
        let mut dp = self.m.modu().dp(self.fc + 0.003 * self.br, self.br);
        dp.rrc = Some(self.alpha);
        dp.offset = if self.m == Mod::Oqpsk {
            OffsetMode::On
        } else {
            OffsetMode::Off
        };
        dp
    }
}

/// Outcome of one rate of a case.
#[derive(Debug, Clone)]
pub struct Outcome {
    pub sr: f64,
    pub mer: f64,
    pub locked: bool,
    pub bit_errors: usize,
    pub bits: usize,
    pub final_br: f64,
    pub final_carrier: f64,
    pub samples_per_symbol: f64,
    pub sync_sps: f64,
}

/// OQPSK rail errors (each rail with its own shift and inversion, I/Q swap allowed: the 8
/// ambiguity states of OQPSK). Returns (errors, bits).
pub fn oqpsk_rail_errors(r: &DemodResult, src: &[u32], skip: usize) -> (usize, usize) {
    let c = &r.constellation;
    let d = &r.indices()[skip..];
    let rail = |pts: &mut dyn Iterator<Item = sa_core::Complex32>, q: bool| -> Vec<bool> {
        pts.map(|z| if q { z.im < 0.0 } else { z.re < 0.0 })
            .collect()
    };
    let di = rail(&mut d.iter().map(|&i| c.point(i)), false);
    let dq = rail(&mut d.iter().map(|&i| c.point(i)), true);
    let si = rail(&mut src.iter().map(|&i| c.point(i)), false);
    let sq = rail(&mut src.iter().map(|&i| c.point(i)), true);
    let best = |g: &[bool], w: &[bool]| -> usize {
        let mut b = usize::MAX;
        for shift in skip as i64 - 8..skip as i64 + 12 {
            for inv in [false, true] {
                let e = g
                    .iter()
                    .enumerate()
                    .filter(|&(i, &v)| {
                        let j = i as i64 + shift;
                        j >= 0 && (j as usize) < w.len() && v != (w[j as usize] ^ inv)
                    })
                    .count();
                b = b.min(e);
            }
        }
        b
    };
    let straight = best(&di, &si) + best(&dq, &sq);
    let swapped = best(&di, &sq) + best(&dq, &si);
    (straight.min(swapped), 2 * d.len())
}

/// Demodulate case `c` generated at `sr`.
pub fn run(c: &Case, sr: f64) -> Outcome {
    let (s, src) = c.build(sr);
    let r = demod(&s, &c.dp());
    // OQPSK's carrier loop may sit near a false-lock point (≈ 10 Hz off at 30 kBd) for up to
    // ~1200 symbols before it pulls in, at 48 kHz as at the 96 kHz reference (seen with both;
    // the acquisition is a property of the loops, not of the upsampling): count its bits from
    // symbol 2000.
    let skip = if c.m == Mod::Oqpsk { 2000 } else { 1000 };
    let (bit_errors, bits) = if c.m == Mod::Oqpsk {
        oqpsk_rail_errors(&r, &src, skip)
    } else {
        let b = measure_ber(&r, &src, skip, 1000);
        (b.errors, b.bits)
    };
    Outcome {
        sr,
        mer: r.stats.mer_db,
        locked: r.stats.carrier_locked && r.stats.clock_locked,
        bit_errors,
        bits,
        final_br: r.stats.final_br,
        final_carrier: r.stats.final_carrier_hz,
        samples_per_symbol: r.samples_per_symbol(sr),
        sync_sps: r.sps,
    }
}

/// Run case `c` at 48 kHz and at the 96 kHz reference; the failures (empty: pass).
pub fn check(c: &Case) -> Vec<String> {
    let lo = run(c, 48_000.0);
    let hi = run(c, 96_000.0);
    let tag = format!(
        "{} Br {} Es/N0 {} seed {}",
        c.m.name(),
        c.br,
        c.esn0,
        c.seed
    );
    println!(
        "{tag}: 48k MER {:.2} lock {} errors {}/{} Br {:.3} Fc {:.2} sps {:.2} (sync {:.2}) | \
         96k MER {:.2} lock {} errors {}/{}",
        lo.mer,
        lo.locked,
        lo.bit_errors,
        lo.bits,
        lo.final_br,
        lo.final_carrier,
        lo.samples_per_symbol,
        lo.sync_sps,
        hi.mer,
        hi.locked,
        hi.bit_errors,
        hi.bits
    );
    let mut bad = Vec::new();
    for o in [&lo, &hi] {
        if !o.locked {
            bad.push(format!("{tag} at {}: not locked", o.sr));
        }
        if o.bits < 10_000 || o.bit_errors > 0 {
            bad.push(format!(
                "{tag} at {}: {} bit errors in {}",
                o.sr, o.bit_errors, o.bits
            ));
        }
        if (o.final_br / c.br - 1.0).abs() > 1e-4 {
            bad.push(format!("{tag} at {}: final Br {}", o.sr, o.final_br));
        }
        if (o.final_carrier - c.fc).abs() > 1e-3 * c.br {
            bad.push(format!(
                "{tag} at {}: final carrier {}",
                o.sr, o.final_carrier
            ));
        }
        let want = o.sr / c.br;
        if (o.samples_per_symbol / want - 1.0).abs() > 1e-3 {
            bad.push(format!(
                "{tag} at {}: {} record samples per symbol, want {want}",
                o.sr, o.samples_per_symbol
            ));
        }
    }
    if !(lo.mer - hi.mer).abs().le(&1.0) {
        bad.push(format!(
            "{tag}: MER {:.2} dB at 48 kHz vs {:.2} dB at 96 kHz",
            lo.mer, hi.mer
        ));
    }
    if !(lo.mer - c.esn0).abs().le(&1.5) {
        bad.push(format!("{tag}: MER {:.2} dB at Es/N0 {}", lo.mer, c.esn0));
    }
    bad
}
