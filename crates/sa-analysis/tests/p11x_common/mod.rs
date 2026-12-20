//! Shared cases of the tester's P-11 / P-14 suites on I/Q records with Br above Fd/2
//! (`p11x_iq_high_br.rs`, `slow_p11x_iq_high_br.rs`): golden comparisons of the upsampled
//! front-end (fewer than 2 samples per symbol) against the same symbols generated at twice
//! the rate (2 samples per symbol or more, the path of before), for the modulations,
//! carriers, equalizer and the ISD corrector the developer's `p11t_*` suites do not cover.
#![allow(dead_code)]

#[path = "../m4t_common/mod.rs"]
pub mod m4t_common;

pub use m4t_common::*;
use sa_analysis::isd::{IsdParams, IsdSession};
use sa_analysis::phaseplane::{DemodParams, DemodResult, OffsetMode};
use sa_core::{Selection, Signal};
use sa_dsp::no_progress;

/// The record rate of the cases (Hz); the reference is generated at twice this rate.
pub const SR: f64 = 48_000.0;

/// A golden case: modulation, Br, true carrier (Hz), RRC roll-off, Es/N0 (dB), symbols, seed,
/// multipath channel (`(delay in symbols, (re, im))`, empty: none) and the equalizer.
#[derive(Debug, Clone)]
pub struct Case {
    pub m: Modu,
    pub br: f64,
    pub fc: f64,
    pub alpha: f64,
    pub esn0: f64,
    pub nsym: usize,
    pub seed: u64,
    pub channel: Vec<(f64, (f64, f64))>,
    pub eq: bool,
    pub complex: bool,
}

impl Case {
    pub fn new(m: Modu, br: f64, seed: u64) -> Case {
        Case {
            m,
            br,
            fc: 600.0,
            alpha: 0.35,
            esn0: 25.0,
            nsym: 10_000,
            seed,
            channel: Vec::new(),
            eq: false,
            complex: true,
        }
    }

    pub fn tag(&self) -> String {
        format!(
            "{} Br {} Fc {} α {} Es/N0 {} seed {}{}{}",
            self.m.name(),
            self.br,
            self.fc,
            self.alpha,
            self.esn0,
            self.seed,
            if self.channel.is_empty() {
                ""
            } else {
                " multipath"
            },
            if self.eq { " EQ" } else { "" }
        )
    }

    /// The signal at `sr` and the sent indices (the same symbols at every rate).
    pub fn build(&self, sr: f64) -> (Signal, Vec<u32>) {
        let mut sp = Spec::new(self.m, Some(self.esn0), self.seed);
        sp.sr = sr;
        sp.fc = self.fc;
        sp.br = self.br;
        sp.alpha = Some(self.alpha);
        sp.nsym = self.nsym;
        sp.complex = self.complex;
        sp.extra.channel = self.channel.clone();
        sp.build()
    }

    /// Demodulator parameters: carrier entered 0.2 % of Br off, AFC on, matched RRC.
    pub fn dp(&self) -> DemodParams {
        let mut dp = self.m.dp(self.fc + 0.002 * self.br, self.br);
        dp.rrc = Some(self.alpha);
        dp.offset = OffsetMode::Off;
        dp.eq.enabled = self.eq;
        dp
    }
}

/// Outcome of one rate.
#[derive(Debug, Clone)]
pub struct Outcome {
    pub sr: f64,
    pub mer: f64,
    pub locked: bool,
    pub ber: Ber,
    pub final_br: f64,
    pub final_carrier: f64,
    pub spsym: f64,
    pub sync_sps: f64,
    pub result: DemodResult,
}

pub fn run_at(c: &Case, sr: f64, skip: usize) -> Outcome {
    let (s, src) = c.build(sr);
    let r = demod(&s, &c.dp());
    let ber = measure_ber(&r, &src, skip, 1000);
    Outcome {
        sr,
        mer: r.stats.mer_db,
        locked: r.stats.carrier_locked && r.stats.clock_locked,
        ber,
        final_br: r.stats.final_br,
        final_carrier: r.stats.final_carrier_hz,
        spsym: r.samples_per_symbol(sr),
        sync_sps: r.sps,
        result: r,
    }
}

/// Golden check of case `c`: at 48 kHz (upsampled front-end) and at the 96 kHz reference
/// both lock, decode with at most `max_ber` bit error ratio (0: every bit), the MERs agree
/// within `mer_tol` dB, the MER is within 2 dB of Es/N0 (without a channel), Br within
/// 1e-4 relative, carrier within 1e-3·Br and the record samples per symbol are `sr / Br`.
/// Returns the failures (empty: pass) and the two MERs.
pub fn golden(c: &Case, max_ber: f64, mer_tol: f64) -> (Vec<String>, f64, f64) {
    let skip = if c.eq || !c.channel.is_empty() {
        3000
    } else {
        1000
    };
    let lo = run_at(c, SR, skip);
    let hi = run_at(c, 2.0 * SR, skip);
    let tag = c.tag();
    println!(
        "{tag}: 48k MER {:.2} lock {} BER {}/{} slips {} Br {:.3} Fc {:.2} sps {:.3} (sync {:.2}) \
         | 96k MER {:.2} lock {} BER {}/{} slips {}",
        lo.mer,
        lo.locked,
        lo.ber.errors,
        lo.ber.bits,
        lo.ber.slips,
        lo.final_br,
        lo.final_carrier,
        lo.spsym,
        lo.sync_sps,
        hi.mer,
        hi.locked,
        hi.ber.errors,
        hi.ber.bits,
        hi.ber.slips,
    );
    let mut bad = Vec::new();
    for o in [&lo, &hi] {
        if !o.locked {
            bad.push(format!("{tag} at {}: not locked", o.sr));
        }
        let min_bits = (c.nsym.saturating_sub(skip + 1000)) * c.m.bits() as usize / 2;
        if o.ber.bits < min_bits || o.ber.ber() > max_ber || o.ber.slips > 0 {
            bad.push(format!(
                "{tag} at {}: {} bit errors in {} ({} slips)",
                o.sr, o.ber.errors, o.ber.bits, o.ber.slips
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
        if (o.spsym / (o.sr / c.br) - 1.0).abs() > 1e-3 {
            bad.push(format!(
                "{tag} at {}: {} record samples per symbol, want {}",
                o.sr,
                o.spsym,
                o.sr / c.br
            ));
        }
    }
    // The 48 kHz run is the upsampled path: L·Fd/D samples per symbol at the loops, ≥ 4.
    let l = sa_analysis::phaseplane::upsampling(SR, c.br, !c.complex);
    if c.complex && SR / c.br < 2.0 && (l < 2 || lo.sync_sps < 4.0 - 1e-9) {
        bad.push(format!(
            "{tag}: upsampling {l}, {} samples per symbol at the loops",
            lo.sync_sps
        ));
    }
    if !(lo.mer - hi.mer).abs().le(&mer_tol) {
        bad.push(format!(
            "{tag}: MER {:.2} dB at 48 kHz vs {:.2} dB at 96 kHz",
            lo.mer, hi.mer
        ));
    }
    if c.channel.is_empty() && !(lo.mer - c.esn0).abs().le(&2.0) {
        bad.push(format!("{tag}: MER {:.2} dB at Es/N0 {}", lo.mer, c.esn0));
    }
    (bad, lo.mer, hi.mer)
}

/// Outcome of the ISD corrector's Auto on one rate.
#[derive(Debug, Clone, Copy)]
pub struct IsdOutcome {
    pub before: f64,
    pub after: f64,
    pub doc_sr: f64,
    pub doc_mer: f64,
    pub doc_locked: bool,
}

/// The ISD corrector (AM + improved, Auto up to `steps` Steps) on case `c` at `sr`, then the
/// corrected document demodulated as the PhasePlane's Corr-ON does.
pub fn isd_at(c: &Case, sr: f64, steps: usize) -> IsdOutcome {
    let (s, _) = c.build(sr);
    let p = IsdParams {
        carrier: c.fc + 0.002 * c.br,
        br: c.br,
        am: true,
        xn: false,
        improved: true,
        kind: c.m.kind,
        n_ary: c.m.n,
        rrc: Some(c.alpha),
        training: 6000,
        blocks: 20,
        ..IsdParams::default()
    };
    let mut ses = IsdSession::new(&s, &Selection::default(), &p, &no_progress).unwrap();
    let before = ses.mer_before();
    ses.auto(steps, &no_progress).unwrap();
    let after = ses.best_mer();
    let doc = ses.corrected_signal(&no_progress).unwrap();
    let r = ses
        .demodulate_corrected(&c.dp(), &no_progress, &mut |_| {})
        .unwrap();
    IsdOutcome {
        before,
        after,
        doc_sr: doc.info.sample_rate,
        doc_mer: r.stats.mer_db,
        doc_locked: r.stats.carrier_locked,
    }
}

/// A two-path channel (a 1-symbol echo of −8 dB) that the ISD corrector / equalizer fix.
pub fn echo() -> Vec<(f64, (f64, f64))> {
    let g = 10f64.powf(-8.0 / 20.0);
    vec![
        (0.0, (1.0, 0.0)),
        (1.0, (g * 0.7f64.cos(), g * 0.7f64.sin())),
    ]
}

/// The room the complex band leaves on either side of a centred signal of roll-off `alpha`:
/// `Fd/2 − (1 + α)·Br/2` (Hz).
pub fn room(sr: f64, br: f64, alpha: f64) -> f64 {
    sr / 2.0 - (1.0 + alpha) * br / 2.0
}
