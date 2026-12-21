//! O-42 blind Auto: the frequency (and LS) correction of [`ChannelAnalysis::auto_correct`]
//! for signals without pilots or service symbols, from the data channels themselves.
//!
//! The data values raised to the power M of their constellation (M = 4 for QAM / QPSK, 2 for
//! BPSK, 8 for 8-PSK and π/4-DQPSK; amplitude-weighted, `|v|·(v/|v|)^M`) have a non-zero mean
//! (16-QAM about 0.32 of the mean weight, PSK 1): its phase turns by `M·(ω + β·b)` per symbol,
//! ω the residual frequency offset of the virtual shift (rad per symbol at bin 0) and β the
//! timing drift (an LS error ε turns bin b by `2π·b·ε/LU` per symbol). Steps:
//!
//! 1. the common rotation and its slope over the bins over the whole record at once, by
//!    maximum likelihood (every bin's power spectrum shifted by the slope and summed over the
//!    bins, searched over all rotations and slopes within twice the blind LS bound, refined on
//!    the exact power; no block-to-block unwrapping, so no 2π slip, and the slope does not
//!    alias, even for 64-QAM's weak 4th power);
//! 2. twice, in blocks of symbols: per bin a reference over the whole record, per block the
//!    common phase of the residuals against it (the per-block track, unwrapped about step 1);
//! 3. a line over the block centres gives ω (a phase wander common to the channels keeps the
//!    record's mean rotation), step 1 gives β ([`ChannelAnalysis::blind_correct`]); the track
//!    itself, smoothed by local lines over ±32 symbols, is the phase reference of the
//!    Equalised display without pilots (a wander common to the channels).
//!
//! In practice the residual offset must be within about ±Br/(18·M) for QPSK / 16-QAM and
//! ±Br/(28·M) for 64-QAM, less with a timing drift (66.7 Bd 16-QAM: about ±0.9 Hz): beyond
//! it the M-th power no longer adds up over the blocks of 8 symbols of the noise guard
//! ([`ChannelAnalysis::blind_excess`]) and blind Auto refuses (or accepts only some
//! records). At an exact alias the result is wrong without a refusal: at Δ = Br/M QPSK and
//! 16-QAM are accepted with a residual of about 0 (a lock Br/M off), and at Δ = Br/8 a QPSK
//! signal is classed π/4-DQPSK with M = 8. These ambiguities are fundamental; ADP's offset
//! normally rules them out (run Find CT / ADP first). For model B
//! the known turn 2π·K·b per symbol is computed from the LS in use and absorbs a timing
//! drift, so LS is not corrected blind there. With frequency-selective two-path propagation
//! and a differential Doppler f_d (echo ≥ about 0.35) the search can lock on a line f_d/M
//! off (an offset error of f_d/M); the pilot Auto does not.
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

use rustfft::FftPlanner;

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

/// Acceptance threshold of [`ChannelAnalysis::blind_sync_channel`] for `n` symbols.
fn blind_sync_threshold(n: usize) -> f64 {
    let n = n.max(1) as f64;
    0.1f64.max((1.3 * (n.ln() + 7.0) / n).sqrt())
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
    /// Common rotation at `bc` over the record (M-domain), rad per symbol.
    w_c: f64,
    /// Its slope over the bins (M-domain), rad per bin and symbol.
    beta: f64,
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

/// LS errors (samples per symbol) the slope search of [`blind_line`] covers: twice the
/// blind bound, so that a drift beyond the bound is seen as one (and refused).
const BLIND_SEARCH_LS: f64 = 2.0 * BLIND_MAX_LS_STEP;

/// Work budget of the coarse search of [`blind_line`] (bins × frequencies × slopes); beyond
/// it the coarse search uses a spread subset of the bins (the refinement uses all).
const BLIND_SEARCH_BUDGET: f64 = 3e7;

/// `Σ_i |Σ_k r_ik·e^{−i(ω + γ·x_i)·k}|²`: the power of the rows' M-th powers derotated by the
/// common rotation ω and the slope γ over the bins (`x` about the centre bin).
fn line_power(rows: &[Vec<C64>], x: &[f64], w: f64, g: f64) -> f64 {
    rows.iter()
        .zip(x)
        .map(|(r, xi)| {
            let step = C64::from_polar(1.0, -(w + g * xi));
            let mut ph = C64::new(1.0, 0.0);
            let mut s = C64::new(0.0, 0.0);
            for (k, v) in r.iter().enumerate() {
                s += v * ph;
                ph *= step;
                if k % 256 == 255 {
                    ph /= ph.norm();
                }
            }
            s.norm_sqr()
        })
        .sum()
}

/// One parabolic step of a maximum search of `f` around `x` with spacing `h`.
fn parabolic(f: impl Fn(f64) -> f64, x: f64, h: f64) -> f64 {
    let (f0, f1, f2) = (f(x - h), f(x), f(x + h));
    let den = f0 - 2.0 * f1 + f2;
    if den < 0.0 {
        x + (0.5 * (f0 - f2) / den * h).clamp(-h, h)
    } else if f0 > f1 && f0 >= f2 {
        x - h
    } else if f2 > f1 {
        x + h
    } else {
        x
    }
}

/// The common rotation ω (at the centre bin) and its slope γ over the bins of the M-th
/// power rows (M-domain, rad per symbol and rad per bin and symbol), by maximum likelihood
/// over the whole record: every bin's power spectrum, shifted by `γ·x_i` and summed over
/// the bins (each bin keeps its own constant phase), searched over all ω (an FFT; ambiguous
/// beyond |ω| = π, the offset ±Br/(2M)) and γ within ±[`BLIND_SEARCH_LS`] (`LU` samples per
/// symbol), then refined by parabolic steps on the exact power. Returns `(ω, γ, σ_γ)`, σ_γ
/// from the bins' Cramér–Rao bounds (`var ω_i = 6σ_i²/(A_i²·n³)`) through the weighted line
/// over the bins. `None` without values.
fn blind_line(
    rows: &[Vec<C64>],
    x: &[f64],
    m: u32,
    lu: f64,
    slope_ok: bool,
) -> Option<(f64, f64, f64)> {
    let n = rows.first()?.len();
    if n < 2 {
        return None;
    }
    let len = (2 * n).next_power_of_two();
    let maxx = x.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    // Slope grid: a step turns the outer bins by π/2 over the record.
    let (gn, gstep) = if slope_ok && maxx > 0.0 {
        let gmax = f64::from(m) * TAU * BLIND_SEARCH_LS / lu;
        let st = PI / (2.0 * maxx * n as f64);
        ((gmax / st).ceil() as i64, st)
    } else {
        (0, 0.0)
    };
    let per_bin = len as f64 * (2 * gn + 1) as f64;
    let take = ((BLIND_SEARCH_BUDGET / per_bin) as usize).clamp(rows.len().min(2), rows.len());
    let pick: Vec<usize> = if take >= rows.len() {
        (0..rows.len()).collect()
    } else {
        let mut v: Vec<usize> = (0..take)
            .map(|j| (j * (rows.len() - 1)) / (take - 1).max(1))
            .collect();
        v.dedup();
        v
    };
    let fft = FftPlanner::<f64>::new().plan_fft_forward(len);
    let spectra: Vec<Vec<f64>> = pick
        .iter()
        .map(|&i| {
            let mut buf: Vec<C64> = rows[i].clone();
            buf.resize(len, C64::new(0.0, 0.0));
            fft.process(&mut buf);
            buf.iter().map(|v| v.norm_sqr()).collect()
        })
        .collect();
    let (mut best, mut bw, mut bg) = (-1.0f64, 0.0f64, 0.0f64);
    let mut acc = vec![0.0f64; len];
    for gi in -gn..=gn {
        let g = gi as f64 * gstep;
        acc.iter_mut().for_each(|v| *v = 0.0);
        for (sp, &i) in spectra.iter().zip(&pick) {
            // X(ω + γ·x_i) sits at index f + γ·x_i·len/2π.
            let sh = (g * x[i] * len as f64 / TAU).round() as i64;
            let sh = sh.rem_euclid(len as i64) as usize;
            for (f, v) in acc.iter_mut().enumerate() {
                *v += sp[(f + sh) % len];
            }
        }
        for (f, &v) in acc.iter().enumerate() {
            if v > best {
                best = v;
                bw = super::super::wrap(TAU * f as f64 / len as f64, TAU);
                bg = g;
            }
        }
    }
    // Refinement on the exact power over all bins.
    let (mut hw, mut hg) = (TAU / len as f64, gstep);
    for _ in 0..10 {
        bw = parabolic(|w| line_power(rows, x, w, bg), bw, hw);
        if gn > 0 {
            bg = parabolic(|g| line_power(rows, x, bw, g), bg, hg);
        }
        hw *= 0.5;
        hg *= 0.5;
    }
    if gn == 0 {
        return Some((bw, 0.0, f64::INFINITY));
    }
    // σ_γ from every bin's frequency precision.
    let pts: Vec<(f64, f64)> = rows
        .iter()
        .zip(x)
        .filter_map(|(r, xi)| {
            let w = bw + bg * xi;
            let s: C64 = r
                .iter()
                .enumerate()
                .map(|(k, v)| v * C64::from_polar(1.0, -w * k as f64))
                .sum();
            let cnt = r.iter().filter(|v| v.norm() > 0.0).count() as f64;
            if cnt < 2.0 {
                return None;
            }
            let amp = s.norm() / cnt;
            let pw = r.iter().map(|v| v.norm_sqr()).sum::<f64>() / cnt;
            let var = 6.0 * (pw - amp * amp).max(1e-12 * pw) / (amp * amp * cnt.powi(3));
            (amp > 0.0 && var.is_finite()).then_some((*xi, 1.0 / var))
        })
        .collect();
    let sw: f64 = pts.iter().map(|p| p.1).sum();
    let mx = pts.iter().map(|p| p.0 * p.1).sum::<f64>() / sw.max(1e-300);
    let sxx: f64 = pts.iter().map(|p| p.1 * (p.0 - mx).powi(2)).sum();
    let sigma = if sxx > 0.0 {
        1.0 / sxx.sqrt()
    } else {
        f64::INFINITY
    };
    Some((bw, bg, sigma))
}

/// Lowest excess of the block coherence of the M-th power over the 3rd power's (see
/// [`ChannelAnalysis::blind_excess`]); the threshold is at least [`BLIND_EXCESS_SIGMAS`]`/√B`
/// for B blocks of 8 symbols over all data channels.
const BLIND_MIN_EXCESS: f64 = 0.03;

/// Noise alone gives an excess of 0 with a standard deviation of about `0.25/√B` (B blocks of
/// 8 symbols); `1.1/√B` is about 4.4σ, so the best of the three M ∈ {2, 4, 8}
/// ([`ChannelAnalysis::blind_m`]) still stays at a false-accept rate well below 10⁻³
/// (checked by a seed sweep over small layouts).
const BLIND_EXCESS_SIGMAS: f64 = 1.1;

/// Block coherences `Σ|Σ_block x| / Σ|x|` of the data channels' 2nd, 3rd, 4th and 8th powers
/// over blocks of 8 symbols, and the number of blocks (one pass over the values).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct BlindStats {
    coh: [f64; 4],
    blocks: usize,
}

impl BlindStats {
    fn index(m: u32) -> Option<usize> {
        [2, 3, 4, 8].iter().position(|&x| x == m)
    }
}

/// Blind phase track: (M, reference bin, common phase per symbol, slope per bin per symbol),
/// rad, ÷ M (see [`ChannelAnalysis::blind_track`]).
pub(crate) type BlindTrack = (u32, f64, Vec<f64>, Vec<f64>);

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
    /// removed (0 at pilot / service values). The known rotations count symbols from the
    /// phase origin (O-41: symbol k is `k + first_symbol` there), as in the values.
    fn blind_row(&self, b: i64, m: i32) -> Vec<C64> {
        let rate = f64::from(m) * self.known_turn(b);
        let fs = self.first_symbol as f64;
        (0..self.nsym)
            .map(|k| {
                if self.not_data(k, b) {
                    return C64::new(0.0, 0.0);
                }
                let v = self.value(k, b).map(c64).unwrap_or_default();
                let a = v.norm();
                if a > 0.0 {
                    (v / a).powi(m) * a * C64::from_polar(1.0, -rate * (k as f64 + fs))
                } else {
                    C64::new(0.0, 0.0)
                }
            })
            .collect()
    }

    /// [`BlindStats`] of the data channels (computed once per analysis).
    pub(crate) fn blind_stats(&self) -> BlindStats {
        *self.eq_cache.stats.get_or_init(|| {
            let mut s = [0.0f64; 4];
            let (mut w, mut blocks) = (0.0f64, 0usize);
            for b in self.blind_bins() {
                let rate = self.known_turn(b);
                let fs = self.first_symbol as f64;
                let mut acc = [C64::new(0.0, 0.0); 4];
                let flush = |acc: &mut [C64; 4], s: &mut [f64; 4]| {
                    for (x, a) in s.iter_mut().zip(acc.iter_mut()) {
                        *x += a.norm();
                        *a = C64::new(0.0, 0.0);
                    }
                };
                for k in 0..self.nsym {
                    let v = if self.not_data(k, b) {
                        C64::new(0.0, 0.0)
                    } else {
                        self.value(k, b).map(c64).unwrap_or_default()
                    };
                    let a = v.norm();
                    if a > 0.0 {
                        let u = v / a * C64::from_polar(1.0, -rate * (k as f64 + fs));
                        let (u2, u3) = (u * u, u * u * u);
                        let u4 = u2 * u2;
                        for (x, p) in acc.iter_mut().zip([u2, u3, u4, u4 * u4]) {
                            *x += p * a;
                        }
                        w += a;
                    }
                    if k % 8 == 7 || k + 1 == self.nsym {
                        flush(&mut acc, &mut s);
                        blocks += 1;
                    }
                }
            }
            BlindStats {
                coh: s.map(|x| x / w.max(1e-300)),
                blocks,
            }
        })
    }

    /// Excess of the coherence of the data channels' M-th powers over blocks of 8 symbols
    /// (`Σ|Σ_block x| / Σ|x|`; an alternating sign, π/4-DQPSK at M = 4, cancels) over that of
    /// the 3rd power (zero mean for every PSK / square QAM: the level of noise and of the
    /// constellation's own spread), and the threshold it must reach (`max(`
    /// [`BLIND_MIN_EXCESS`]`, 1.1/√blocks)`, [`BLIND_EXCESS_SIGMAS`]). 16-QAM at a high SNR:
    /// about 0.1; noise: 0 ± 0.25/√blocks. M ∈ {2, 4, 8} come from one shared pass
    /// ([`BlindStats`]); any other M is computed on its own.
    pub fn blind_excess(&self, m: u32) -> (f64, f64) {
        let st = self.blind_stats();
        let e = match BlindStats::index(m) {
            Some(i) => st.coh[i],
            None => {
                let (mut s, mut w) = (0.0f64, 0.0f64);
                for b in self.blind_bins() {
                    let r = self.blind_row(b, m as i32);
                    for c in r.chunks(8) {
                        s += c.iter().sum::<C64>().norm();
                        w += c.iter().map(|x| x.norm()).sum::<f64>();
                    }
                }
                s / w.max(1e-300)
            }
        } - st.coh[1];
        (
            e,
            BLIND_MIN_EXCESS.max(BLIND_EXCESS_SIGMAS / (st.blocks.max(1) as f64).sqrt()),
        )
    }

    /// Practical pull-in of the blind correction, Hz: about ±Br/(18·M) (M from
    /// [`ChannelAnalysis::blind_m`], 4 when unknown) — 0.42 Hz for a 30 Bd QPSK. A start
    /// within it of the reference gains nothing from a restart at the reference.
    pub fn blind_pull_in_hz(&self) -> f64 {
        let m = f64::from(self.blind_m().unwrap_or(4));
        self.sr / self.params.ls / (18.0 * m)
    }

    /// Power M of the blind correction: from the dominant modulation, else the smallest
    /// M ∈ {2, 4, 8} whose [`ChannelAnalysis::blind_excess`] is at least 0.6 of the largest
    /// (QPSK is also coherent at M = 8, BPSK at 4 and 8). The excess is checked by
    /// [`ChannelAnalysis::blind_correct`].
    pub fn blind_m(&self) -> Option<u32> {
        *self.eq_cache.blind_m.get_or_init(|| {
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
        })
    }

    /// The common phase track of the data channels' M-th powers per block of symbols (see
    /// the module docs, steps 1 and 2). `None` with fewer than 32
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
        // 1. The common rotation and its slope over the bins (M-domain), over the whole record
        // at once (no block-to-block unwrapping, so no slip of 2π).
        let (w_c, beta, slope_sigma) = blind_line(&rows, &bx, m, self.params.lu as f64, slope_ok)?;
        // The track (M-domain): common phase a_j at the centre bin and slope s_j per block.
        let mut a: Vec<f64> = centres.iter().map(|c| w_c * c).collect();
        let mut sl: Vec<f64> = centres.iter().map(|c| beta * c).collect();
        // The rows with the track removed (the track interpolated once per symbol).
        let derotated = |a: &[f64], sl: &[f64]| -> Vec<Vec<C64>> {
            let pq: Vec<(f64, f64)> = (0..nk).map(|k| interp(&centres, a, sl, k as f64)).collect();
            rows.iter()
                .enumerate()
                .map(|(i, r)| {
                    r.iter()
                        .zip(&pq)
                        .map(|(x, (p, q))| x * C64::from_polar(1.0, -(p + q * bx[i])))
                        .collect()
                })
                .collect()
        };
        let block_sums = |d: &[Vec<C64>]| -> Vec<Vec<C64>> {
            d.iter()
                .map(|r| {
                    (0..nb)
                        .map(|j| r[j * block..(j + 1) * block].iter().sum())
                        .collect()
                })
                .collect()
        };
        // 2. Twice: per-bin references over the record, then per block the common phase of
        // the residuals against them (unwrapped along the blocks): a wander common to the
        // channels (fading, a drifting offset) for the Equalised display.
        let mut weights = vec![1.0f64; nb];
        for _ in 0..2 {
            let d = derotated(&a, &sl);
            let s = block_sums(&d);
            let rf: Vec<C64> = d.iter().map(|r| r.iter().sum()).collect();
            let mut prev = 0.0f64;
            for j in 0..nb {
                let c: C64 = (0..bins.len())
                    .map(|i| s[i][j] * (rf[i] / rf[i].norm().max(1e-300)).conj())
                    .sum();
                weights[j] = (0..bins.len()).map(|i| s[i][j].norm()).sum();
                if c.norm() > 0.0 {
                    prev += super::super::wrap(c.arg() - prev, TAU);
                }
                a[j] += prev;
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
            w_c,
            beta,
            slope_sigma,
            rows,
        })
    }

    /// O-42 blind phase track (M-th power of the data channels) of bin `b` at symbol `k`,
    /// rad, the known rotations excluded: the common phase and slope over the bins per block
    /// interpolated linearly between the block centres (÷ M; a constant multiple of 2π/M
    /// is undetermined). The equaliser's input without pilots.
    pub(crate) fn blind_track(&self) -> Option<&BlindTrack> {
        self.blind_results().0.as_ref()
    }

    /// The blind track and the blind Auto result from one search (computed once per
    /// analysis, e.g. in the channels job through
    /// [`ChannelAnalysis::prepare_equalisation`]).
    pub(crate) fn blind_results(&self) -> &(Option<BlindTrack>, Option<BlindSync>) {
        self.eq_cache.blind.get_or_init(|| {
            self.eq_cache
                .track_runs
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            match self.blind_blocks() {
                Some(bb) => (
                    Some(self.blind_track_from(&bb)),
                    self.blind_correct_from(&bb),
                ),
                None => (None, None),
            }
        })
    }

    fn blind_track_from(&self, bb: &BlindBlocks) -> BlindTrack {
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
        (bb.m, bb.bc, pa, ps)
    }

    /// O-42 blind Auto (see the module docs): the residual frequency offset and the LS error
    /// from the M-th power of the data channels, for signals without pilots or service
    /// symbols (with them, [`ChannelAnalysis::auto_correct`] is the reference; this works on
    /// the data channels whatever pilots there are). `None` with fewer than 32 symbols, no data
    /// channel, no M, or an M-th power not above noise ([`ChannelAnalysis::blind_excess`]).
    /// Computed once per analysis (with the blind track; kept).
    pub fn blind_correct(&self) -> Option<BlindSync> {
        self.blind_results().1.clone()
    }

    fn blind_correct_from(&self, bb: &BlindBlocks) -> Option<BlindSync> {
        let m = bb.m;
        let mf = f64::from(m);
        // The common rotation: a line through the per-block common phases (unwrapped about
        // the whole-record estimate, so without slips): a phase wander common to the channels
        // (fading) leaves the record's mean rotation, where the whole-record maximum may sit
        // on a sideband of the wander.
        let pa: Vec<(f64, f64, f64)> = (0..bb.a.len())
            .map(|j| (bb.centres[j], bb.a[j], bb.weights[j]))
            .collect();
        let w_c = super::super::adp::line_fit_pub(&pa).map_or(bb.w_c, |f| f.1);
        // The timing drift only when it stands out of its noise (3σ; frequency-selective
        // fading turns the bins apart): otherwise LS stays and the offset is the rotation of
        // the centre bin (no extrapolation to bin 0).
        let beta = bb.beta;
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
    /// bin without values, fewer than 16 symbols, or no coherent M-th power: the peak
    /// coherence over all frequencies must exceed `max(0.1, √(1.3·(ln n + 7)/n))` for n
    /// symbols (noise: `P(c > t) ≈ n·exp(−t²·n/1.27)` over the n frequencies, so about 10⁻³).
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
        if c.is_nan() || c < blind_sync_threshold(row.len()) {
            return None;
        }
        let w = omega / mf;
        let residual = w * self.sr / (TAU * self.params.ls);
        // The row's known rotations are counted from the phase origin (blind_row), so its
        // phase at local symbol 0 is the M-th power axis at the origin plus ω·first_symbol.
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

    /// `a` from its symbol `from` on (analysed from there: first_symbol grows), with a known
    /// grid rotation `rot` per symbol (and model B's 2π·K·b when `model_b`) put into the
    /// values, counted from the phase origin as in a real signal.
    fn rotated(a: &ChannelAnalysis, from: usize, rot: f64, model_b: bool) -> ChannelAnalysis {
        let mut c = a.clone();
        let n = c.nbins;
        c.values = a.values[from * n..].to_vec();
        c.nsym = a.nsym - from;
        c.symbol_starts = a.symbol_starts[from..].to_vec();
        c.first_symbol = a.first_symbol + from as i64;
        c.params.symbol_rotation = Some(rot);
        if model_b {
            c.formation = FormationModel::B;
        }
        let kq = c.k_now();
        let fs = c.first_symbol as f64;
        for k in 0..c.nsym {
            for i in 0..n {
                let b = (c.bin_lo + i as i64) as f64;
                let turn = rot + if model_b { TAU * kq * b } else { 0.0 };
                let ph = (turn * (k as f64 + fs)).rem_euclid(TAU) as f32;
                c.values[k * n + i] *= Complex32::from_polar(1.0, ph);
            }
        }
        c
    }

    /// The rotation and offset of blind Auto (and of the blind sync of one channel) do not
    /// depend on the analysed start with a known grid rotation or model B's turn: they are
    /// counted from the phase origin, like the values (O-41).
    #[test]
    fn blind_rotation_with_known_turns_is_independent_of_the_start() {
        let a = run(OfdmModulation::Qam16, -0.03, 0.0);
        let plain = a.blind_correct().expect("blind");
        let d4 = |x: f64, y: f64| super::super::super::wrap(x - y, TAU / 4.0).abs();
        let b = a.channel_bins[a.channel_bins.len() / 2];
        let plain1 = a.blind_sync_channel(b).expect("sync");
        for (rot, model_b) in [(0.3, false), (0.0, true), (0.3, true)] {
            for from in [0usize, 37] {
                let c = rotated(&a, from, rot, model_b);
                let s = c.blind_correct().expect("blind");
                let what = format!("rot {rot}, model B {model_b}, from {from}");
                assert!(
                    (s.sync.residual_hz - plain.sync.residual_hz).abs() < 1.5e-3,
                    "{what}: {} vs {}",
                    s.sync.residual_hz,
                    plain.sync.residual_hz
                );
                assert!(
                    d4(s.sync.rotation, plain.sync.rotation) < 0.05,
                    "{what}: rotation {} vs {}",
                    s.sync.rotation,
                    plain.sync.rotation
                );
                let s1 = c.blind_sync_channel(b).expect("sync");
                assert!(
                    (s1.sync.residual_hz - plain1.sync.residual_hz).abs() < 5e-3,
                    "{what}: channel {} vs {}",
                    s1.sync.residual_hz,
                    plain1.sync.residual_hz
                );
                assert!(
                    d4(s1.sync.rotation, plain1.sync.rotation) < 0.1,
                    "{what}: channel rotation {} vs {}",
                    s1.sync.rotation,
                    plain1.sync.rotation
                );
            }
        }
    }

    /// `base` cut to `nb` channels × `ns` symbols of complex Gaussian noise (no pilots, no
    /// identified modulation).
    fn noise_layout(base: &ChannelAnalysis, nb: usize, ns: usize, seed: u64) -> ChannelAnalysis {
        let mut c = base.clone();
        c.channel_bins.truncate(nb);
        c.pilots.clear();
        c.modulation.clear();
        c.dc_carrier = None;
        c.service = None;
        c.scattered = None;
        c.track = None;
        c.nsym = ns;
        c.symbol_starts.truncate(ns);
        let mut rng = sa_gen::Rng::new(seed);
        c.values = (0..ns * c.nbins)
            .map(|_| Complex32::new(rng.gaussian() as f32, rng.gaussian() as f32))
            .collect();
        c
    }

    /// Noise on small layouts (few channels, few symbols): no blind correction; over a seed
    /// sweep the false accepts stay below 0.5 %.
    #[test]
    fn blind_correct_refuses_noise_on_small_layouts() {
        let base = run(OfdmModulation::Qam16, 0.0, 0.0);
        let layouts = [(3usize, 32usize), (8, 64), (4, 200), (10, 100)];
        for &(nb, ns) in &layouts {
            assert!(
                noise_layout(&base, nb, ns, 1).blind_correct().is_none(),
                "{nb}×{ns}"
            );
        }
        let (mut accepted, mut total) = (0usize, 0usize);
        for &(nb, ns) in &layouts {
            for seed in 0..150u64 {
                let c = noise_layout(&base, nb, ns, 1000 + seed);
                accepted += usize::from(c.blind_correct().is_some());
                total += 1;
            }
        }
        assert!(
            accepted * 200 <= total,
            "{accepted} of {total} noise layouts accepted"
        );
        // A single channel's blind sync refuses noise too.
        let c = noise_layout(&base, 4, 200, 77);
        let refused = (0..4)
            .filter(|&i| c.blind_sync_channel(c.channel_bins[i]).is_none())
            .count();
        assert!(refused >= 3, "{refused} of 4 noise channels refused");
    }
}
