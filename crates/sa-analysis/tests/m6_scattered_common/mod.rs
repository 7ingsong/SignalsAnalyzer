//! Shared by `m6_scattered_lattice.rs` and `slow_m6_scattered_sweep.rs` (O-43): the
//! HF-modem-like OFDM without a preamble, an optional two-path fading channel applied per
//! cell, noise, and the channel analysis at the known grid.
#![allow(dead_code)]

use std::f64::consts::TAU;

use sa_analysis::ofdm::{self, ChannelAnalysis, ChannelParams};
use sa_core::{Selection, Signal};
use sa_dsp::fir::C64;
use sa_dsp::no_progress;
use sa_gen::{OfdmParams, add_awgn, ofdm_data, ofdm_with_data};

/// Two-path fading: the cell of channel frequency f at time t is multiplied by
/// `1 + echo·e^{j2π(doppler·t − f·delay)}`.
#[derive(Debug, Clone, Copy)]
pub struct Fading {
    pub echo: f64,
    pub delay_s: f64,
    pub doppler_hz: f64,
}

/// The HF-modem-like OFDM, `symbols` data symbols (no preamble), scattered pilots at
/// `boost` × the data amplitude.
pub fn hf(symbols: usize, seed: u64, boost: f64) -> OfdmParams {
    let mut p = OfdmParams::hf_modem_like(9600.0);
    p.burst = None;
    p.symbols = symbols;
    p.seed = seed;
    p.scattered_boost = boost;
    p.amp = 0.2;
    p
}

/// `p` through `fading` (per cell) and noise at `snr` dB (over the full band), analysed at
/// the generator's grid (LU 256, LG 64, LS 320, no offset).
pub fn analyse(p: &OfdmParams, snr: f64, seed: u64, fading: Option<Fading>) -> ChannelAnalysis {
    analyse_biased(p, snr, seed, fading, 0.0)
}

/// As [`analyse`], with `bias·(1 + 0j)` added to the data values of the scattered pilot
/// carriers in the symbol after each pilot symbol (those data symbols partly coherent, as
/// the pilot carriers of an HF record with strong leakage: the per-carrier test's other
/// phases ≥ 0.5).
pub fn analyse_biased(
    p: &OfdmParams,
    snr: f64,
    seed: u64,
    fading: Option<Fading>,
    bias: f64,
) -> ChannelAnalysis {
    let mut data = ofdm_data(p);
    if bias != 0.0 {
        let cycle = p.scattered_cycle.max(1);
        for (k, row) in data.iter_mut().enumerate() {
            for (i, &c) in p.scattered.iter().enumerate() {
                if k % cycle == (i + 1) % cycle {
                    row[c] += C64::new(bias, 0.0);
                }
            }
        }
    }
    if let Some(f) = fading {
        let br = p.br();
        for (k, row) in data.iter_mut().enumerate() {
            let t = k as f64 / br;
            for (c, v) in row.iter_mut().enumerate() {
                let fc = p.channel_freq(c);
                let g = C64::new(1.0, 0.0)
                    + C64::from_polar(f.echo, TAU * (f.doppler_hz * t - fc * f.delay_s));
                *v *= g;
            }
        }
    }
    let x = add_awgn(&ofdm_with_data(p, &data), snr, seed + 1000);
    let s = Signal::new(x, p.sample_rate, "ofdm");
    let pr = ofdm::prepare(&s, &Selection::default(), &no_progress).unwrap();
    let mut cp = ChannelParams::new(256, 64, 320.0, 64.0);
    cp.band = pr.band;
    ofdm::analyze_channels(&pr.z, pr.sr, pr.real, &cp, &no_progress).unwrap()
}
