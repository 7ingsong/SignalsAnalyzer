//! GitHub #27 tester helpers: `sa gen` records with a known carrier and the checks of the
//! carrier range on a demodulation.

#![allow(dead_code)]

use sa_analysis::phaseplane::{self, ConstellationKind, DemodParams, DemodResult, PllSpeed};
use sa_core::{Samples, Selection, Signal};
use sa_gen::{GenKind, GenSpec, PulseKind};

/// Modulation of a golden record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mod {
    Bpsk,
    Qpsk,
    Psk8,
    Qam16,
}

impl Mod {
    pub const ALL: [Mod; 4] = [Mod::Bpsk, Mod::Qpsk, Mod::Psk8, Mod::Qam16];

    /// `(kind, n-Ary)` of the demodulator.
    pub fn demod(self) -> (ConstellationKind, u32) {
        match self {
            Mod::Bpsk => (ConstellationKind::Psk, 2),
            Mod::Qpsk => (ConstellationKind::Psk, 4),
            Mod::Psk8 => (ConstellationKind::Psk, 8),
            Mod::Qam16 => (ConstellationKind::Qam16, 16),
        }
    }

    /// `sa gen` kind and order.
    pub fn generator(self) -> (GenKind, Option<u32>) {
        match self {
            Mod::Bpsk => (GenKind::Psk, Some(2)),
            Mod::Qpsk => (GenKind::Psk, Some(4)),
            Mod::Psk8 => (GenKind::Psk, Some(8)),
            Mod::Qam16 => (GenKind::Qam, Some(16)),
        }
    }
}

/// Sample rate of a record at `br`: 8 samples per symbol, at least 8 kHz.
pub fn sr_for(br: f64) -> f64 {
    (8.0 * br).max(8000.0)
}

/// Entered carrier at `br`: a quarter of the sample rate.
pub fn fc_for(br: f64) -> f64 {
    sr_for(br) / 4.0
}

/// `sa gen psk|qam --order N --sr SR --baud BR --dur SYMS/BR --pulse rrc --alpha 0.35 --freq
/// FREQ --snr SNR --doppler D --seed SEED` (real).
pub fn record(
    m: Mod,
    br: f64,
    syms: usize,
    freq: f64,
    snr: Option<f64>,
    doppler: f64,
    seed: u64,
) -> Signal {
    let (kind, order) = m.generator();
    let mut s = GenSpec::new(kind);
    s.sr = sr_for(br);
    s.baud = br;
    s.dur = syms as f64 / br;
    s.pulse = PulseKind::Rrc;
    s.alpha = 0.35;
    s.order = order;
    s.freq = freq;
    s.snr = snr;
    s.doppler = doppler;
    s.seed = seed;
    s.amp = 0.5;
    let g = sa_gen::generate(&s, &sa_gen::no_progress).expect("gen");
    Signal::new(g.samples, g.sample_rate, "pp27t")
}

/// Real samples of a signal.
pub fn real(s: &Signal) -> Vec<f32> {
    match &s.samples {
        Samples::Real(x) => x.to_vec(),
        _ => panic!("real record expected"),
    }
}

/// Demodulator parameters for `m` at `br`, entered carrier `fc`.
pub fn params(m: Mod, br: f64, fc: f64, pll: PllSpeed, range: f64) -> DemodParams {
    let (kind, n_ary) = m.demod();
    DemodParams {
        carrier: fc,
        br,
        n_ary,
        kind,
        rrc: Some(0.35),
        pll,
        afc: true,
        carrier_range: range,
        ..DemodParams::default()
    }
}

pub fn demod(s: &Signal, sel: &Selection, p: &DemodParams) -> DemodResult {
    phaseplane::demodulate(s, sel, p, &sa_dsp::no_progress).expect("demod")
}

/// Largest distance of the tracked carrier from `fc` over the track points from `from` (index
/// of the stored symbol) on.
pub fn max_dev_from(r: &DemodResult, fc: f64, from: usize) -> f64 {
    r.track
        .iter()
        .filter(|t| t.symbol >= from)
        .map(|t| (t.carrier_hz - fc).abs())
        .fold(0.0, f64::max)
}

/// Mean tracked carrier over the stored symbols `[a, b)`.
pub fn mean_carrier(r: &DemodResult, a: usize, b: usize) -> f64 {
    let v: Vec<f64> = r
        .track
        .iter()
        .filter(|t| t.symbol >= a && t.symbol < b)
        .map(|t| t.carrier_hz)
        .collect();
    assert!(!v.is_empty(), "no track points in [{a}, {b})");
    v.iter().sum::<f64>() / v.len() as f64
}

/// Short description of a result.
pub fn line(r: &DemodResult) -> String {
    let st = &r.stats;
    format!(
        "AFC {:?}, final {:.2} Hz, MER {:.2} dB, lock {:.2}, locked {}",
        st.afc_offset_hz.map(|v| (v * 100.0).round() / 100.0),
        st.final_carrier_hz,
        st.mer_db,
        st.carrier_lock,
        st.carrier_locked
    )
}
