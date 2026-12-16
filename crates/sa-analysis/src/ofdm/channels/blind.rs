//! O-42 blind Auto: the frequency (and LS) correction of [`ChannelAnalysis::auto_correct`]
//! for signals without pilots or service symbols, from the data channels themselves.
//!
//! The data values raised to the power M of their constellation (M = 4 for QAM / QPSK, 2 for
//! BPSK, 8 for 8-PSK and π/4-DQPSK; amplitude-weighted, `|v|·(v/|v|)^M`) have a non-zero mean
//! (16-QAM about 0.32 of the mean weight, PSK 1): its phase turns by `M·(ω + β·b)` per symbol,
//! ω the residual frequency offset of the virtual shift (rad per symbol at bin 0) and β the
//! timing drift (an LS error ε turns bin b by `2π·b·ε/LU` per symbol). Steps:
//!
//! 1. a coarse common rotation from the lag-2 products of the M-th powers (unambiguous for
//!    `|Δ| < Br/(4M)`; ADP's offset is far better);
//! 2. blocks of symbols: per bin the sum of the derotated M-th powers, the block-to-block
//!    increments of their common phase accumulated (unwrapped);
//! 3. three times: per bin a reference over the whole record, per block the common phase of
//!    the residuals against it (the per-block track, unwrapped), and the slope over the bins
//!    from every bin's own residual rotation (lag products of the blocks, the lag growing from
//!    one block to half the record);
//! 4. lines over the block centres give ω and β ([`ChannelAnalysis::blind_correct`]); the
//!    track itself, smoothed by local lines over ±32 symbols, is the phase reference of the
//!    Equalised display without pilots (a wander common to the channels).
//!
//! The rotation puts the data's M-th power axis at the phase origin's symbol (O-41:
//! [`ChannelAnalysis::first_symbol`]) on its canonical angle (QAM / QPSK: `arg = π`, the grid
//! axis-aligned; BPSK / 8-PSK: 0), so the result does not depend on the analysed start.
//!
//! Accuracy (synthetic 16-QAM OFDM, 30 channels, 666 symbols, 35 dB SNR): the residual offset
//! to about 1e-3 Hz and the LS to about 1e-3 samples; the whole-record EVM of the absolute
//! constellations after the correction within about 1 dB of the pilot Auto (≤ −28 dB).

use std::f64::consts::{PI, TAU};

use sa_dsp::fir::C64;
use serde::Serialize;

use super::{ChannelAnalysis, ChannelMod, FormationModel, PilotSync, c64};

/// Largest LS step (samples per symbol) blind Auto applies. The pilot path allows
/// `MAX_LS_STEP`; without pilots the slope of the data channels' M-th power across bins is
/// also tilted by multipath on HF records, so only small timing drifts are corrected.
const BLIND_MAX_LS_STEP: f64 = 0.01;

/// Result of [`ChannelAnalysis::blind_correct`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BlindSync {
    /// The correction (as from the pilots: new virtual shift, LS, rotation).
    pub sync: PilotSync,
    /// Power M of the data constellation used.
    pub m: u32,
    /// Symbols per block of the fit.
    pub block: usize,
    /// Data channels used.
    pub channels: usize,
    /// Coherence of the M-th power after the correction: `|Σ_b R_b| / Σ|x|` over the bins
    /// (16-QAM about 0.3, PSK about 1 at a high SNR).
    pub coherence: f64,
}

/// Power M that removes the data modulation of class `m` (`None`: not known).
pub fn blind_power(m: ChannelMod) -> Option<u32> {
    match m {
        ChannelMod::Bpsk | ChannelMod::Dbpsk => Some(2),
        ChannelMod::Qpsk | ChannelMod::Dqpsk | ChannelMod::Qam => Some(4),
        ChannelMod::Psk8
        | ChannelMod::Pi4Dqpsk
        | ChannelMod::QpskOrPi4
        | ChannelMod::DqpskOrPi4 => Some(8),
        _ => None,
    }
}

/// Canonical angle of the mean M-th power: π for the 4-fold constellations (QPSK at ±45°, the
/// QAM grid axis-aligned), 0 otherwise.
pub(crate) fn blind_target(m: u32) -> f64 {
    if m == 4 { PI } else { 0.0 }
}

/// Per-block track of [`ChannelAnalysis::blind_blocks`] (M-domain).
struct BlindBlocks {
    m: u32,
    block: usize,
    bins: Vec<i64>,
    /// Mean bin (the slope's reference).
    bc: f64,
    /// Block centres, symbols.
    centres: Vec<f64>,
    /// Common phase at `bc` per block (unwrapped), rad.
    a: Vec<f64>,
    /// Slope over the bins per block, rad/bin.
    sl: Vec<f64>,
    /// Weight of every block (Σ of its residual magnitudes).
    weights: Vec<f64>,
    /// Standard error of the slope rate (M-domain), rad per bin and symbol.
    slope_sigma: f64,
    /// The M-th powers of the data channels.
    rows: Vec<Vec<C64>>,
}

/// Half-width of the smoothing of the blind track, symbols.
const TRACK_SMOOTH_SYMBOLS: usize = 32;

/// Every point of `y(x)` replaced by the weighted least-squares line through the points
/// within ±`half` of it, evaluated there.
fn local_line(x: &[f64], y: &[f64], w: &[f64], half: usize) -> Vec<f64> {
    let n = x.len();
    (0..n)
        .map(|j| {
            let (a, b) = (j.saturating_sub(half), (j + half + 1).min(n));
            let pts: Vec<(f64, f64, f64)> = (a..b)
                .map(|i| (x[i] - x[j], y[i], w[i].max(1e-300)))
                .collect();
            super::super::adp::line_fit_pub(&pts).map_or(y[j], |f| f.0)
        })
        .collect()
}

/// `(a, s)` at symbol `k`, linear between the block centres (extended linearly at the ends).
fn interp(centres: &[f64], a: &[f64], s: &[f64], k: f64) -> (f64, f64) {
    let n = centres.len();
    if n == 1 {
        return (a[0], s[0]);
    }
    let j = centres.partition_point(|&c| c <= k).clamp(1, n - 1);
    let t = (k - centres[j - 1]) / (centres[j] - centres[j - 1]);
    (
        a[j - 1] + t * (a[j] - a[j - 1]),
        s[j - 1] + t * (s[j] - s[j - 1]),
    )
}

/// Lowest excess of the block coherence of the M-th power over the 3rd power's (see
/// [`ChannelAnalysis::blind_excess`]), and at least `0.4/√(blocks)` (noise alone: a standard
/// deviation of about `0.1/√(blocks)` over the blocks of all data channels).
const BLIND_MIN_EXCESS: f64 = 0.03;

impl ChannelAnalysis {
    /// Data channels of the blind correction: the channels without the pilots and the DC
    /// carrier.
    pub(crate) fn blind_bins(&self) -> Vec<i64> {
        self.channel_bins
            .iter()
            .copied()
            .filter(|b| !self.pilots.iter().any(|p| p.bin == *b) && self.dc_carrier != Some(*b))
            .collect()
    }

    /// The value at (k, b) is a pilot or service value (not data).
    pub(crate) fn not_data(&self, k: usize, b: i64) -> bool {
        self.service.is_some_and(|(n, s)| n > 0 && k % n == s)
            || self.scattered.as_ref().is_some_and(|s| s.is_pilot(b, k))
    }

    /// Known rotation per symbol of bin `b` (grid rotation, model B's 2π·K·b), rad.
    pub(crate) fn known_turn(&self, b: i64) -> f64 {
        let k = self.k_now();
        let turn = if self.formation == FormationModel::B && k.is_finite() {
            TAU * k * b as f64
        } else {
            0.0
        };
        self.params.symbol_rotation.unwrap_or(0.0) + turn
    }

    /// Amplitude-weighted M-th powers `|v|·(v/|v|)^M` of bin `b` with the known rotations
    /// removed (0 at pilot / service values).
    fn blind_row(&self, b: i64, m: i32) -> Vec<C64> {
        let rate = f64::from(m) * self.known_turn(b);
        (0..self.nsym)
            .map(|k| {
                if self.not_data(k, b) {
                    return C64::new(0.0, 0.0);
                }
                let v = self.value(k, b).map(c64).unwrap_or_default();
                let a = v.norm();
                if a > 0.0 {
                    (v / a).powi(m) * a * C64::from_polar(1.0, -rate * k as f64)
                } else {
                    C64::new(0.0, 0.0)
                }
            })
            .collect()
    }

    /// Excess of the coherence of the data channels' M-th powers over blocks of 8 symbols
    /// (`Σ|Σ_block x| / Σ|x|`; an alternating sign, π/4-DQPSK at M = 4, cancels) over that of
    /// the 3rd power (zero mean for every PSK / square QAM: the level of noise and of the
    /// constellation's own spread), and the threshold it must reach (`max(`
    /// [`BLIND_MIN_EXCESS`]`, 0.4/√blocks)`). 16-QAM at a high SNR: about 0.1; noise: 0 ± 0.1/√blocks.
    pub fn blind_excess(&self, m: u32) -> (f64, f64) {
        let bins = self.blind_bins();
        let mut blocks = 0usize;
        let mut stat = |m: u32| -> f64 {
            let (mut s, mut w) = (0.0f64, 0.0f64);
            blocks = 0;
            for &b in &bins {
                let r = self.blind_row(b, m as i32);
                for c in r.chunks(8) {
                    s += c.iter().sum::<C64>().norm();
                    w += c.iter().map(|x| x.norm()).sum::<f64>();
                    blocks += 1;
                }
            }
            s / w.max(1e-300)
        };
        let e = stat(m) - stat(3);
        (e, BLIND_MIN_EXCESS.max(0.4 / (blocks.max(1) as f64).sqrt()))
    }

    /// Power M of the blind correction: from the dominant modulation, else the smallest
    /// M ∈ {2, 4, 8} whose [`ChannelAnalysis::blind_excess`] is at least 0.6 of the largest
    /// (QPSK is also coherent at M = 8, BPSK at 4 and 8). The excess is checked by
    /// [`ChannelAnalysis::blind_correct`].
    pub fn blind_m(&self) -> Option<u32> {
        if let Some(m) = self.dominant_modulation().and_then(blind_power) {
            return Some(m);
        }
        let ex: Vec<(u32, f64)> = [2u32, 4, 8]
            .iter()
            .map(|&m| (m, self.blind_excess(m).0))
            .collect();
        let best = ex.iter().map(|e| e.1).fold(f64::NEG_INFINITY, f64::max);
        if best.is_nan() || best <= 0.0 {
            return None;
        }
        ex.iter().find(|e| e.1 >= 0.6 * best).map(|e| e.0)
    }

    /// The common phase track of the data channels' M-th powers per block of symbols (see
    /// the module docs, steps 1…3, without the final lines). `None` with fewer than 32
    /// symbols, no data channel, no M, or an M-th power not above noise
    /// ([`ChannelAnalysis::blind_excess`]).
    fn blind_blocks(&self) -> Option<BlindBlocks> {
        if self.nsym < 32 {
            return None;
        }
        let bins = self.blind_bins();
        if bins.is_empty() {
            return None;
        }
        let m = self.blind_m()?;
        // The data's M-th power must stand above noise.
        let (excess, min_excess) = self.blind_excess(m);
        if excess.is_nan() || excess < min_excess {
            return None;
        }
        let rows: Vec<Vec<C64>> = bins.iter().map(|&b| self.blind_row(b, m as i32)).collect();
        let nk = self.nsym;
        // Bins about their mean (the common phase at the centre is the best-determined one).
        let bc = bins.iter().map(|&b| b as f64).sum::<f64>() / bins.len() as f64;
        let bx: Vec<f64> = bins.iter().map(|&b| b as f64 - bc).collect();
        let slope_ok = bins.len() >= 3 && bx.iter().any(|x| x.abs() > 0.5);
        // Blocks: about 240 values each (a 16-QAM block sum then stands well above its
        // self-noise), 4…32 symbols, at least 4 blocks; short blocks follow a wandering
        // phase (fading, a drifting offset) without aliasing the increments.
        let block = 240usize.div_ceil(bins.len()).clamp(4, 32).min(nk / 4);
        let nb = nk / block;
        let centres: Vec<f64> = (0..nb)
            .map(|j| (j * block) as f64 + (block as f64 - 1.0) / 2.0)
            .collect();
        // 1. Coarse common rotation (M·ω per symbol) from lag-2 products.
        let mut d = C64::new(0.0, 0.0);
        for r in &rows {
            for k in 2..nk {
                d += r[k] * r[k - 2].conj();
            }
        }
        let w0 = if d.norm() > 0.0 { d.arg() / 2.0 } else { 0.0 };
        // The track (M-domain): common phase a_j at the centre bin and slope s_j per block.
        let mut a: Vec<f64> = centres.iter().map(|c| w0 * c).collect();
        let mut sl = vec![0.0f64; nb];
        let track = |a: &[f64], sl: &[f64], k: usize, x: f64| -> f64 {
            let (p, q) = interp(&centres, a, sl, k as f64);
            p + q * x
        };
        let block_sums = |a: &[f64], sl: &[f64]| -> Vec<Vec<C64>> {
            rows.iter()
                .enumerate()
                .map(|(i, r)| {
                    (0..nb)
                        .map(|j| {
                            (j * block..(j + 1) * block)
                                .map(|k| r[k] * C64::from_polar(1.0, -track(a, sl, k, bx[i])))
                                .sum()
                        })
                        .collect()
                })
                .collect()
        };
        // 2. Block-to-block increments of the common phase (the slope over the bins of a
        // block is far below its noise: it is measured over the record, step 3), accumulated.
        {
            let s = block_sums(&a, &sl);
            let mut acc = 0.0f64;
            for j in 1..nb {
                let d: C64 = (0..bins.len()).map(|i| s[i][j] * s[i][j - 1].conj()).sum();
                if d.norm() > 0.0 {
                    acc += d.arg();
                }
                a[j] += acc;
            }
        }
        // 3. Three times: per-bin references over the record; per block the common phase of
        // the residuals against them (unwrapped); then every bin's own residual rotation (lag
        // products of the blocks, the lag growing from 1 block to half the record: a timing
        // drift up to MAX_LS_STEP does not alias, the last pass is precise) fitted over the
        // bins: the slope (timing drift).
        let mut weights = vec![1.0f64; nb];
        // Standard error of the slope (last pass), rad per bin and symbol.
        let mut slope_sigma = f64::INFINITY;
        let refs = |a: &[f64], sl: &[f64]| -> Vec<C64> {
            rows.iter()
                .enumerate()
                .map(|(i, r)| {
                    r.iter()
                        .enumerate()
                        .map(|(k, x)| x * C64::from_polar(1.0, -track(a, sl, k, bx[i])))
                        .sum()
                })
                .collect()
        };
        for lag in [1, (nb / 4).max(1), (nb / 2).max(1)] {
            let s = block_sums(&a, &sl);
            let rf = refs(&a, &sl);
            let z: Vec<Vec<C64>> = (0..bins.len())
                .map(|i| {
                    let r = rf[i] / rf[i].norm().max(1e-300);
                    s[i].iter().map(|v| v * r.conj()).collect()
                })
                .collect();
            let mut prev = 0.0f64;
            let mut da = vec![0.0f64; nb];
            for j in 0..nb {
                let c: C64 = (0..bins.len()).map(|i| z[i][j]).sum();
                weights[j] = (0..bins.len()).map(|i| z[i][j].norm()).sum();
                if c.norm() > 0.0 {
                    let d = prev + super::super::wrap(c.arg() - prev, TAU);
                    prev = d;
                    da[j] = d;
                }
                a[j] += da[j];
            }
            if slope_ok && nb > lag {
                let rates: Vec<(f64, f64, f64)> = (0..bins.len())
                    .filter_map(|i| {
                        let p: C64 = (lag..nb)
                            .map(|j| {
                                z[i][j]
                                    * z[i][j - lag].conj()
                                    * C64::from_polar(1.0, -(da[j] - da[j - lag]))
                            })
                            .sum();
                        (p.norm() > 0.0).then(|| (bx[i], p.arg() / (lag * block) as f64, p.norm()))
                    })
                    .collect();
                if let Some((_, db, sb)) = super::super::adp::line_fit_pub(&rates) {
                    for (v, c) in sl.iter_mut().zip(&centres) {
                        *v += db * c;
                    }
                    slope_sigma = sb;
                }
            }
        }
        if !slope_ok {
            sl.iter_mut().for_each(|x| *x = 0.0);
        }
        Some(BlindBlocks {
            m,
            block,
            bins,
            bc,
            centres,
            a,
            sl,
            weights,
            slope_sigma,
            rows,
        })
    }

    /// O-42 blind phase track (M-th power of the data channels) of bin `b` at symbol `k`,
    /// rad, the known rotations excluded: the common phase and slope over the bins per block
    /// interpolated linearly between the block centres (÷ M; a constant multiple of 2π/M
    /// is undetermined). The equaliser's input without pilots.
    pub(crate) fn blind_track(&self) -> Option<(u32, f64, Vec<f64>, Vec<f64>)> {
        let bb = self.blind_blocks()?;
        let mf = f64::from(bb.m);
        // Each block's values from a local line through ±TRACK_SMOOTH_SYMBOLS of blocks: the
        // block estimates' own noise (16-QAM: about 0.14 rad of the 4th power per block of
        // 240 values) would otherwise jitter faster than the equaliser's gain follows.
        let half = (TRACK_SMOOTH_SYMBOLS / bb.block).max(1);
        let a = local_line(&bb.centres, &bb.a, &bb.weights, half);
        let sl = local_line(&bb.centres, &bb.sl, &bb.weights, half);
        let (pa, ps): (Vec<f64>, Vec<f64>) = (0..self.nsym)
            .map(|k| {
                let (p, q) = interp(&bb.centres, &a, &sl, k as f64);
                (p / mf, q / mf)
            })
            .unzip();
        Some((bb.m, bb.bc, pa, ps))
    }

    /// O-42 blind Auto (see the module docs): the residual frequency offset and the LS error
    /// from the M-th power of the data channels, for signals without pilots or service
    /// symbols (with them, [`ChannelAnalysis::auto_correct`] is the reference; this works on
    /// the data channels whatever pilots there are). `None` with fewer than 32 symbols, no data
    /// channel, no M, or an M-th power not above noise ([`ChannelAnalysis::blind_excess`]).
    pub fn blind_correct(&self) -> Option<BlindSync> {
        let bb = self.blind_blocks()?;
        let m = bb.m;
        let mf = f64::from(m);
        let pa: Vec<(f64, f64, f64)> = (0..bb.a.len())
            .map(|j| (bb.centres[j], bb.a[j], bb.weights[j]))
            .collect();
        let ps: Vec<(f64, f64, f64)> = (0..bb.a.len())
            .map(|j| (bb.centres[j], bb.sl[j], bb.weights[j]))
            .collect();
        let (_, w_c, _) = super::super::adp::line_fit_pub(&pa)?;
        // The timing drift only when it stands out of its noise (3σ; frequency-selective
        // fading turns the bins apart): otherwise LS stays and the offset is the rotation of
        // the centre bin (no extrapolation to bin 0).
        let beta = super::super::adp::line_fit_pub(&ps).map_or(0.0, |f| f.1);
        let beta = if beta.abs() >= 3.0 * bb.slope_sigma {
            beta
        } else {
            0.0
        };
        // A slope beyond BLIND_MAX_LS_STEP is not trusted (HF multipath tilts the bins'
        // phases): LS unchanged and the offset is the centre bin's rotation.
        let lu = self.params.lu as f64;
        let eps = -(beta / mf) * lu / TAU;
        let mut warning = None;
        let beta = if eps.abs() <= BLIND_MAX_LS_STEP {
            beta
        } else {
            warning = Some(format!(
                "the data channels' phase slope implies an LS step of {eps:+.3} samples (above \
                 the blind bound {BLIND_MAX_LS_STEP}): LS unchanged"
            ));
            0.0
        };
        let bx: Vec<f64> = bb.bins.iter().map(|&b| b as f64 - bb.bc).collect();
        // References with the fitted lines removed: the coherence after the correction and
        // the axis at the phase origin.
        let rf: Vec<C64> = bb
            .rows
            .iter()
            .enumerate()
            .map(|(i, r)| {
                r.iter()
                    .enumerate()
                    .map(|(k, x)| x * C64::from_polar(1.0, -(w_c + beta * bx[i]) * k as f64))
                    .sum()
            })
            .collect();
        let total: f64 = bb.rows.iter().flatten().map(|x| x.norm()).sum();
        let coherence = rf.iter().map(|r| r.norm()).sum::<f64>() / total.max(1e-300);
        if coherence.is_nan() {
            return None;
        }
        // Rates of the values (÷ M) at bin 0.
        let w0 = (w_c - beta * bb.bc) / mf;
        let beta_v = beta / mf;
        let residual = w0 * self.sr / (TAU * self.params.ls);
        let ls = self.params.ls - beta_v * lu / TAU;
        // The M-th power axis at the phase origin's symbol (k = −first_symbol).
        let fs = self.first_symbol as f64;
        let phi0 = rf
            .iter()
            .enumerate()
            .map(|(i, r)| r * C64::from_polar(1.0, -(w_c + beta * bx[i]) * fs))
            .sum::<C64>()
            .arg();
        let ra = super::super::wrap(phi0 - blind_target(m), TAU) / mf;
        Some(BlindSync {
            sync: PilotSync {
                offset_hz: self.params.offset_hz + residual,
                residual_hz: residual,
                ls,
                rotation: super::super::wrap(self.params.rotation + ra, TAU),
                warning,
            },
            m,
            block: bb.block,
            channels: bb.bins.len(),
            coherence,
        })
    }

    /// O-42 blind sync of one data channel (Sync to pilot without pilots): the residual
    /// frequency from the rotation of its M-th power (M of its modulation, else
    /// [`ChannelAnalysis::blind_m`]), ambiguous beyond ±Br/(2M); LS unchanged. `None` for a
    /// bin without values, fewer than 16 symbols, or no coherent M-th power (< 0.1).
    pub fn blind_sync_channel(&self, b: i64) -> Option<BlindSync> {
        if self.nsym < 16 || self.value(0, b).is_none() {
            return None;
        }
        let m = self
            .modulation
            .iter()
            .find(|c| c.bin == b)
            .and_then(|c| blind_power(c.modulation))
            .or_else(|| self.blind_m())?;
        let mf = f64::from(m);
        let row = self.blind_row(b, m as i32);
        let wsum: f64 = row.iter().map(|x| x.norm()).sum();
        if wsum <= 0.0 {
            return None;
        }
        let n = row.len() as f64;
        // `coherence` normalises by the count: rescale to the weights.
        let unit: Vec<C64> = row.iter().map(|x| x * n / wsum).collect();
        let (c, omega, phase) = super::coherence(&unit);
        if c < 0.1 {
            return None;
        }
        let w = omega / mf;
        let residual = w * self.sr / (TAU * self.params.ls);
        let phi0 = phase - omega * self.first_symbol as f64;
        let ra = super::super::wrap(phi0 - blind_target(m), TAU) / mf;
        Some(BlindSync {
            sync: PilotSync {
                offset_hz: self.params.offset_hz + residual,
                residual_hz: residual,
                ls: self.params.ls,
                rotation: super::super::wrap(self.params.rotation + ra, TAU),
                warning: None,
            },
            m,
            block: 1,
            channels: 1,
            coherence: c,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::{ChannelParams, analyze_channels};
    use super::*;
    use crate::ofdm::test_util::analytic;
    use sa_core::Complex32;
    use sa_gen::{OfdmModulation, OfdmParams, add_awgn, ofdm};

    /// test2 geometry at SR = Fd with the exact timing, the virtual shift `err` Hz off the
    /// generator's carrier and LS `ls_err` samples off.
    fn run(m: OfdmModulation, err: f64, ls_err: f64) -> ChannelAnalysis {
        let mut p = OfdmParams::test2().with_duration(10.0);
        p.modulation = m;
        let z = analytic(&add_awgn(&ofdm(&p), 35.0, 4), p.sample_rate);
        let mut c = ChannelParams::new(p.lu, p.lg, p.ls() as f64 + ls_err, p.lg as f64);
        c.offset_hz = err;
        c.symbol_rotation = Some(0.0);
        analyze_channels(&z, p.sample_rate, true, &c, &sa_dsp::no_progress).unwrap()
    }

    /// Known residual offset and LS error: blind Auto measures them (16-QAM, M = 4; BPSK,
    /// M = 2).
    #[test]
    fn blind_correct_measures_a_known_offset_and_ls_error() {
        for (m, pm) in [(OfdmModulation::Qam16, 4), (OfdmModulation::Bpsk, 2)] {
            let a = run(m, -0.04, 0.0);
            let s = a.blind_correct().expect("blind");
            assert_eq!(s.m, pm);
            assert!(
                (s.sync.residual_hz - 0.04).abs() < 2e-3,
                "{m:?}: {}",
                s.sync.residual_hz
            );
            assert!((s.sync.ls - 96.0).abs() < 2e-3, "{m:?}: LS {}", s.sync.ls);
            assert!((s.sync.offset_hz).abs() < 2e-3);
        }
        // LS 0.004 samples long: over 666 symbols the windows slide 2.7 samples (inside the
        // CP, a timing drift turning the channels in proportion to their bin).
        let a = run(OfdmModulation::Qam16, 0.0, 0.004);
        let s = a.blind_correct().expect("blind");
        assert!((s.sync.ls - 96.0).abs() < 1e-3, "LS {}", s.sync.ls);
        assert!(s.sync.residual_hz.abs() < 2e-3, "{}", s.sync.residual_hz);
    }

    /// No data constellation with a coherent M-th power (noise only): no blind correction.
    #[test]
    fn blind_correct_refuses_noise() {
        let mut p = OfdmParams::test2().with_duration(10.0);
        p.modulation = OfdmModulation::Qam16;
        let x = ofdm(&p);
        let z = analytic(&add_awgn(&x, 35.0, 4), p.sample_rate);
        let c = ChannelParams::new(p.lu, p.lg, p.ls() as f64, p.lg as f64);
        let mut a = analyze_channels(&z, p.sample_rate, true, &c, &sa_dsp::no_progress).unwrap();
        // Replace the values by noise of the same power.
        let mut rng = sa_gen::Rng::new(3);
        for v in a.values.iter_mut() {
            let r = v.norm();
            *v = Complex32::new(
                (rng.gaussian() * f64::from(r)) as f32,
                (rng.gaussian() * f64::from(r)) as f32,
            );
        }
        assert!(a.blind_correct().is_none());
    }
}
