//! Tester's O-43 helpers, shared by `m6x_scattered_*.rs` and `slow_m6x_scattered_*.rs`: an
//! OFDM whose scattered pilots sit on any lattice (carrier step, cycle, signed shift per
//! symbol, first bin, level), built cell by cell from the generator's data, with optional
//! gaps in the pilot span, spurious pilot-like carriers off the grid, CW tones, data that
//! repeats with the cycle (idle pattern), two-path fading, a residual frequency offset and
//! noise; analysed at the known grid. Also the true EVM of the equalised values against the
//! transmitted symbols.
#![allow(dead_code)]

use std::f64::consts::TAU;

use sa_analysis::ofdm::channels::PilotLattice;
use sa_analysis::ofdm::{self, ChannelAnalysis, ChannelParams};
use sa_core::{Samples, Selection, Signal};
use sa_dsp::fir::C64;
use sa_dsp::no_progress;
use sa_gen::{OfdmParams, add_awgn, ofdm_data, ofdm_with_data};

/// A scattered-pilot lattice of the generator: the pilot cells are
/// `(b, k)` with `(b − b0) ≡ 0 (mod step)` and `(b − b0 − shift·k) ≡ 0 (mod step·cycle)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Lat {
    pub step: i64,
    pub cycle: i64,
    pub shift: i64,
    /// A pilot bin of symbol 0.
    pub b0: i64,
}

impl Lat {
    pub fn is_pilot(&self, b: i64, k: usize) -> bool {
        (b - self.b0).rem_euclid(self.step) == 0
            && (b - self.b0 - self.shift * k as i64).rem_euclid(self.step * self.cycle) == 0
    }

    /// Is a pilot carrier (some phase of the cycle).
    pub fn on_grid(&self, b: i64) -> bool {
        (b - self.b0).rem_euclid(self.step) == 0
    }

    /// The phase (symbol residue mod cycle) of pilot carrier `b`.
    pub fn phase_of(&self, b: i64) -> Option<usize> {
        (0..self.cycle as usize).find(|&k| self.is_pilot(b, k))
    }

    /// The shift as the analysis reports it, in (−D/2, D/2].
    pub fn reported_shift(&self) -> i64 {
        let d = self.step * self.cycle;
        let mut s = self.shift.rem_euclid(d);
        if 2 * s > d {
            s -= d;
        }
        s
    }

    /// `l` describes the same set of pilot cells (step, spacing, shift equal; first bin a
    /// pilot of symbol 0).
    pub fn matches(&self, l: &PilotLattice) -> bool {
        l.carrier_step == self.step
            && l.spacing == self.step * self.cycle
            && l.shift == self.reported_shift()
            && self.is_pilot(l.first_bin, 0)
    }
}

/// Two-path fading: the cell of channel frequency f at time t is multiplied by
/// `1 + echo·e^{j2π(doppler·t − f·delay)}`.
#[derive(Debug, Clone, Copy)]
pub struct Fading {
    pub echo: f64,
    pub delay_s: f64,
    pub doppler_hz: f64,
}

/// A test record.
#[derive(Debug, Clone)]
pub struct Case {
    /// Layout (its `scattered` list is ignored).
    pub p: OfdmParams,
    pub lat: Option<Lat>,
    /// Pilot amplitude relative to the data.
    pub boost: f64,
    /// Bins inside the pilot span left without pilots (data only).
    pub gap: Vec<i64>,
    /// Pilots only on bins `lo..=hi` (None: every channel).
    pub span: Option<(i64, i64)>,
    /// Spurious pilot-like carriers: `(bin, phase)`, a pilot every `cycle` symbols.
    pub spurs: Vec<(i64, usize)>,
    /// CW tones `(frequency Hz, amplitude re. the data RMS of a channel)`.
    pub tones: Vec<(f64, f64)>,
    /// Channels whose data repeat every `idle_period` symbols (an idle pattern).
    pub idle: Vec<i64>,
    pub idle_period: usize,
    /// `None`: the idle pattern `(1, 1, −1, …)·e^{jπ/4}` (lag-1 products incoherent);
    /// `Some(seed)`: a random QPSK pattern per channel.
    pub idle_seed: Option<u64>,
    /// Added `bias·(1+0j)` to the data symbol after each pilot symbol of the pilot carriers
    /// (partly coherent data: the per-carrier test fails, the pooled search runs).
    pub bias: f64,
    pub fading: Option<Fading>,
    pub snr: f64,
    pub noise_seed: u64,
}

impl Case {
    /// QPSK, LU 256 / LG 64 at 9600 Hz (Shift 37.5 Hz, Br 30 Bd), `channels` from bin
    /// `first_bin`, `symbols` symbols, no fixed pilots, real output.
    pub fn new(channels: usize, first_bin: i64, symbols: usize, seed: u64) -> Case {
        let mut p = OfdmParams::hf_modem_like(9600.0);
        p.burst = None;
        p.pilots.clear();
        p.scattered.clear();
        p.channels = channels;
        p.first_bin = first_bin;
        p.symbols = symbols;
        p.seed = seed;
        p.amp = 0.2;
        Case {
            p,
            lat: None,
            boost: 1.0,
            gap: Vec::new(),
            span: None,
            spurs: Vec::new(),
            tones: Vec::new(),
            idle: Vec::new(),
            idle_period: 3,
            idle_seed: None,
            bias: 0.0,
            fading: None,
            snr: 25.0,
            noise_seed: seed + 1000,
        }
    }

    /// The HF-modem-like layout (73 channels on bins 9…81, fixed pilot on bin 81, the
    /// lattice odd bins / every 6 / +2 per symbol / cycle 3).
    pub fn hf(symbols: usize, seed: u64) -> Case {
        let mut c = Case::new(73, 9, symbols, seed);
        c.p.pilots = vec![72];
        c.lat = Some(Lat {
            step: 2,
            cycle: 3,
            shift: 2,
            b0: 9,
        });
        c.span = Some((9, 79));
        c
    }

    pub fn bin(&self, c: usize) -> i64 {
        self.p.first_bin + c as i64
    }

    /// Pilot cell of the transmitted record.
    pub fn is_pilot(&self, b: i64, k: usize) -> bool {
        let c = (b - self.p.first_bin) as usize;
        if self.p.pilots.contains(&c) || self.gap.contains(&b) {
            return false;
        }
        if self.span.is_some_and(|(lo, hi)| b < lo || b > hi) {
            return false;
        }
        self.lat.is_some_and(|l| l.is_pilot(b, k))
    }

    /// The pilot carriers of the transmitted record.
    pub fn pilot_carriers(&self) -> Vec<i64> {
        (0..self.p.channels)
            .map(|c| self.bin(c))
            .filter(|&b| (0..self.p.symbols.min(64)).any(|k| self.is_pilot(b, k)))
            .collect()
    }

    /// Transmitted values `[k][c]` (before the channel).
    pub fn data(&self) -> Vec<Vec<C64>> {
        let mut data = ofdm_data(&self.p);
        let cyc = self.lat.map_or(3, |l| l.cycle as usize);
        let pv = C64::new(self.boost, 0.0);
        // Idle pattern: `idle_period` values repeated; the fixed pattern (1, 1, −1, …)
        // keeps the lag-1 products incoherent, a random one need not.
        let idle_vals = |b: i64| -> Vec<C64> {
            (0..self.idle_period)
                .map(|i| match self.idle_seed {
                    None => {
                        let s = if i % 3 == 2 { -1.0 } else { 1.0 };
                        C64::from_polar(s, std::f64::consts::FRAC_PI_4)
                    }
                    Some(seed) => {
                        let mut r = sa_gen::Rng::new(seed ^ (b as u64) << 20 ^ i as u64);
                        let q = (r.next_u64() % 4) as f64;
                        C64::from_polar(1.0, std::f64::consts::FRAC_PI_4 * (2.0 * q + 1.0))
                    }
                })
                .collect()
        };
        for (k, row) in data.iter_mut().enumerate() {
            for (c, v) in row.iter_mut().enumerate() {
                let b = self.bin(c);
                if self.p.pilots.contains(&c) {
                    continue;
                }
                if self.idle.contains(&b) {
                    *v = idle_vals(b)[k % self.idle_period];
                }
                let spur = self.spurs.iter().any(|&(sb, ph)| sb == b && k % cyc == ph);
                if self.is_pilot(b, k) || spur {
                    *v = pv;
                } else if self.bias != 0.0 && k > 0 && self.is_pilot(b, k - 1) {
                    *v += C64::new(self.bias, 0.0);
                }
            }
        }
        data
    }

    /// The noisy record and the transmitted values (before the fading).
    pub fn record(&self) -> (Samples, Vec<Vec<C64>>) {
        let tx = self.data();
        let mut data = tx.clone();
        if let Some(f) = self.fading {
            let br = self.p.br();
            for (k, row) in data.iter_mut().enumerate() {
                let t = k as f64 / br;
                for (c, v) in row.iter_mut().enumerate() {
                    let fc = self.p.channel_freq(c);
                    *v *= C64::new(1.0, 0.0)
                        + C64::from_polar(f.echo, TAU * (f.doppler_hz * t - fc * f.delay_s));
                }
            }
        }
        let mut x = ofdm_with_data(&self.p, &data);
        if !self.tones.is_empty() {
            // Data RMS per channel in the output: amp / √channels (real: per the real part).
            let a = self.p.amp * (2.0 / self.p.channels as f64).sqrt();
            let sr = self.p.sample_rate;
            if let Samples::Real(v) = &mut x {
                let mut w = v.to_vec();
                for (n, s) in w.iter_mut().enumerate() {
                    for &(f, g) in &self.tones {
                        *s += (a * g * (TAU * f * n as f64 / sr).cos()) as f32;
                    }
                }
                x = Samples::Real(w.into());
            }
        }
        (add_awgn(&x, self.snr, self.noise_seed), tx)
    }

    /// Analysed at the generator's grid.
    pub fn analyse(&self) -> ChannelAnalysis {
        analyse_samples(&self.record().0, &self.p)
    }
}

/// Channel analysis of `x` at the grid of `p` (no offset correction).
pub fn analyse_samples(x: &Samples, p: &OfdmParams) -> ChannelAnalysis {
    let s = Signal::new(x.clone(), p.sample_rate, "ofdm");
    let pr = ofdm::prepare(&s, &Selection::default(), &no_progress).unwrap();
    let mut cp = ChannelParams::new(p.lu, p.lg, p.ls() as f64, p.lg as f64);
    cp.band = pr.band;
    ofdm::analyze_channels(&pr.z, pr.sr, pr.real, &cp, &no_progress).unwrap()
}

/// Detection check of `ch` against the case: the lattice matches and every transmitted pilot
/// carrier between the first and last reported is reported with its phase. `Err` names the
/// failure.
pub fn check_detected(case: &Case, ch: &ChannelAnalysis) -> Result<(), String> {
    let lat = case.lat.expect("a case with a lattice");
    let s = ch.scattered.as_ref().ok_or("no scattered pilots")?;
    if s.cycle as i64 != lat.cycle {
        return Err(format!("cycle {} ≠ {}: {s:?}", s.cycle, lat.cycle));
    }
    let l = s.lattice.ok_or_else(|| format!("no lattice: {s:?}"))?;
    if !lat.matches(&l) {
        return Err(format!("lattice {l:?} ≠ {lat:?}"));
    }
    let truth = case.pilot_carriers();
    let need = (truth.len() * 8).div_ceil(10);
    let hits = s
        .carriers
        .iter()
        .filter(|&&(b, ph)| truth.contains(&b) && lat.phase_of(b) == Some(ph))
        .count();
    if hits < need {
        return Err(format!(
            "{hits} of {} carriers right (need {need}): {s:?}",
            truth.len()
        ));
    }
    Ok(())
}

/// Error and reference sums of bin `b`'s equalised data values against the transmitted
/// `data` (column `c`), after one complex gain over the record: `(Σ|y − g·x|², Σ|g·x|²)`.
pub fn true_sums(
    ch: &ChannelAnalysis,
    data: &[Vec<C64>],
    b: i64,
    c: usize,
    pilot_channel: bool,
) -> Option<(f64, f64)> {
    let q = ch.equalised_channel_with(b, pilot_channel)?;
    let ks: Vec<usize> = (0..q.points.len().min(data.len()))
        .filter(|&k| q.used[k])
        .collect();
    let num: C64 = ks.iter().map(|&k| q.points[k] * data[k][c].conj()).sum();
    let den: f64 = ks.iter().map(|&k| data[k][c].norm_sqr()).sum();
    if den <= 0.0 {
        return None;
    }
    let g = num / den;
    let e: f64 = ks
        .iter()
        .map(|&k| (q.points[k] - g * data[k][c]).norm_sqr())
        .sum();
    Some((e, g.norm_sqr() * den))
}

/// Pooled true EVM (dB) over the data channels `bins` of `case` (the readout's channels).
pub fn true_evm_db(
    case: &Case,
    ch: &ChannelAnalysis,
    data: &[Vec<C64>],
    pilot_channel: bool,
) -> f64 {
    let (mut e, mut r) = (0.0, 0.0);
    for &b in &ch.channel_bins {
        if ch.pilots.iter().any(|p| p.bin == b) {
            continue;
        }
        let c = b - case.p.first_bin;
        if c < 0 || c as usize >= case.p.channels {
            continue;
        }
        if let Some((e1, r1)) = true_sums(ch, data, b, c as usize, pilot_channel) {
            e += e1;
            r += r1;
        }
    }
    10.0 * (e / r).log10()
}

/// As [`true_sums`], with the complex gain fitted per block of `block` symbols (a slip of the
/// equaliser's phase by a constellation symmetry costs one block only): the noise and
/// residual-fading part of the error.
pub fn true_sums_block(
    ch: &ChannelAnalysis,
    data: &[Vec<C64>],
    b: i64,
    c: usize,
    pilot_channel: bool,
    block: usize,
) -> Option<(f64, f64)> {
    let q = ch.equalised_channel_with(b, pilot_channel)?;
    let n = q.points.len().min(data.len());
    let (mut e, mut r) = (0.0, 0.0);
    for a in (0..n).step_by(block.max(1)) {
        let ks: Vec<usize> = (a..(a + block).min(n)).filter(|&k| q.used[k]).collect();
        let num: C64 = ks.iter().map(|&k| q.points[k] * data[k][c].conj()).sum();
        let den: f64 = ks.iter().map(|&k| data[k][c].norm_sqr()).sum();
        if den <= 0.0 {
            continue;
        }
        let g = num / den;
        e += ks
            .iter()
            .map(|&k| (q.points[k] - g * data[k][c]).norm_sqr())
            .sum::<f64>();
        r += g.norm_sqr() * den;
    }
    (r > 0.0).then_some((e, r))
}

/// Per data channel `(bin, readout EVM dB, true EVM dB (one gain), true EVM dB (block
/// gain))` of the equalised values.
pub fn channel_evms(
    case: &Case,
    ch: &ChannelAnalysis,
    data: &[Vec<C64>],
    pilot_channel: bool,
    block: usize,
) -> Vec<(i64, f64, f64, f64)> {
    let db = |(e, r): (f64, f64)| 10.0 * (e / r).log10();
    ch.channel_bins
        .iter()
        .copied()
        .filter(|b| !ch.pilots.iter().any(|p| p.bin == *b))
        .filter_map(|b| {
            let c = usize::try_from(b - case.p.first_bin).ok()?;
            if c >= case.p.channels {
                return None;
            }
            let q = ch.equalised_channel_with(b, pilot_channel)?;
            let ro = q.evm_db(None)?;
            let t1 = true_sums(ch, data, b, c, pilot_channel)?;
            let tb = true_sums_block(ch, data, b, c, pilot_channel, block)?;
            Some((b, ro, db(t1), db(tb)))
        })
        .collect()
}

/// Reported scattered carriers that are not transmitted pilot carriers at their phase (nor
/// one of the case's spurious carriers).
pub fn false_carriers(case: &Case, ch: &ChannelAnalysis) -> Vec<(i64, usize)> {
    let Some(s) = ch.scattered.as_ref() else {
        return Vec::new();
    };
    let truth = case.pilot_carriers();
    s.carriers
        .iter()
        .copied()
        .filter(|&(b, ph)| {
            let ok = truth.contains(&b) && case.lat.and_then(|l| l.phase_of(b)) == Some(ph);
            !ok && !case.spurs.contains(&(b, ph))
        })
        .collect()
}

/// A short noisy record like ANgazu's HF modem record (the HF layout, 285 symbols, 0 dB),
/// noise and data seed `700 + seed`: `None` when the pattern is not found, else the
/// transmitted pilot carriers inside the reported span that are not reported; `Err` with
/// any reported carrier that is not a transmitted pilot carrier at its phase.
pub fn short_noisy_dropped(seed: u64) -> Result<Option<Vec<i64>>, String> {
    let mut c = Case::hf(285, 700 + seed);
    c.snr = 0.0;
    let ch = c.analyse();
    let Some(s) = ch.scattered.as_ref() else {
        return Ok(None);
    };
    let f = false_carriers(&c, &ch);
    if !f.is_empty() {
        return Err(format!("seed {seed}: false carriers {f:?}"));
    }
    let lo = s.carriers.iter().map(|x| x.0).min().unwrap_or(0);
    let hi = s.carriers.iter().map(|x| x.0).max().unwrap_or(0);
    Ok(Some(
        c.pilot_carriers()
            .into_iter()
            .filter(|&b| b > lo && b < hi && !s.carriers.iter().any(|x| x.0 == b))
            .collect(),
    ))
}

/// The HF layout with data-only carriers `gap` in the pilot span (`symbols`, `snr` dB, data
/// bias `bias` after the pilots, seed `seed`): the reported carriers in the gap.
pub fn gap_marks(symbols: usize, snr: f64, bias: f64, gap: &[i64], seed: u64) -> Vec<(i64, usize)> {
    let mut c = Case::hf(symbols, seed);
    c.gap = gap.to_vec();
    c.snr = snr;
    c.bias = bias;
    c.analyse()
        .scattered
        .map(|s| {
            s.carriers
                .into_iter()
                .filter(|x| gap.contains(&x.0))
                .collect()
        })
        .unwrap_or_default()
}
