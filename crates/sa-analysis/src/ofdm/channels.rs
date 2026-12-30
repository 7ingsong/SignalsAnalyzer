//! Channel analysis of OFDM (O-30…O-36).
//!
//! For a candidate (LU, LG, fractional LS, timing = start of the useful part of a symbol,
//! virtual frequency shift): the FFT window of symbol `k` starts `backoff` samples before its
//! useful part `uₖ = timing + k·LS` (inside the CP, so a timing error of up to `backoff` does not
//! mix neighbouring symbols), at the sample `sₖ = round(uₖ − backoff)`. The FFT of size LU of
//! `z[n]·e^{−j2π·offset·n/SR}` gives one complex value per bin; the linear phase of the window
//! position is removed (`× e^{+j2π·b·(uₖ − sₖ)/LU}`), so a noiseless signal at Fd returns the
//! transmitted values (up to a common gain) — absolute constellations stand still when the
//! virtual shift equals the frequency offset (O-33).
//!
//! * **Occupancy / channels** ([`occupancy`], O-30): mean power per bin over 200 symbols; a
//!   bin inside the H band is occupied when it exceeds its own measured noise (the CP
//!   difference below; at band edges floored at the filter's gain × the median noise) by
//!   [`OCC_SNR_MIN_DB`] and is at most 18 dB below the level — boosted pilots or a tilt in a
//!   tight H band do not hide the data channels; next to the occupied run, a bin ≥ 6 dB over
//!   its noise that continues the roll-off (≤ 6 dB below its neighbour) counts down to 26 dB
//!   below the level (filtered outer channels). A bin that copies a ≥ 3 dB stronger occupied
//!   bin up to 3 bins away (coherence ≥ 0.5) is leakage, not a channel. Without a noise
//!   estimate (CP < 3 samples) or when it finds nothing (a badly wrong virtual shift), the two
//!   clusters (Otsu) of the in-band levels are split when their means differ by ≥ 4.5 dB and
//!   the high cluster holds ≥ 10 % of the bins of an H band. When that split is clean (means
//!   ≥ [`OCC_CLEAN_GAP_DB`] apart, the channel cluster compact) its channels
//!   ([`OCC_CLEAN_SPREAD_DB`]) count even with a noise estimate (multipath echoes fill the CP difference with the
//!   previous symbol, which fails most channels of a clean HF record); the noise test then
//!   only adds bins. A short weak run apart from the block (a filter or preamble shelf) and
//!   a weak outer skirt bin of the block are dropped. The floor is the measured noise of the
//!   empty bins.
//! * **Constellations** (O-31, O-32): absolute values, or relative `vₖ·v*ₖ₋₁/|vₖ₋₁|`
//!   (differential, consecutive symbols), for every `Each`-th symbol starting at `Start+`;
//!   normalized by the channel RMS.
//! * **Pilots**: a channel whose (unit-magnitude) values are coherent up to a constant
//!   rotation per symbol: `max_ω |Σ e^{j(arg vₖ − ωk)}|/n ≥ 0.8` (ω by a zero-padded FFT, so a
//!   residual frequency offset does not hide pilots), or from symbol to symbol
//!   `|Σ uₖ·u*ₖ₋₁|/n ≥ 0.8` (a drifting offset). **Scattered pilots**
//!   ([`ScatteredPilots`]): the smallest cycle p ≤ 8 for which ≥ 2 carriers are coherent at
//!   one phase s (`k ≡ s mod p`, lag p ≥ 0.7, other phases < 0.5); their lattice (spacing,
//!   shift per symbol) and level, and when no carrier passes on its own a pooled lattice
//!   search (O-43, `scatter`). **Phase tracking**
//!   ([`PilotTrack`], O-36): with pilots, the common phase and the slope over the bins per
//!   symbol, and with dense pilots each carrier's phase from its neighbours; the modulation
//!   statistics are taken on the raw and the tracked values (the steadier view counts).
//!   **Service symbols**: the smallest N ≤ 16
//!   and offset s for which the symbols `k ≡ s (mod N)` are coherent on most data channels
//!   (Each = N, Start+ = s shows them as single points).
//! * **Sync to pilot** (O-33): the rotation ω of a pilot, less the grid rotation `2π·m·K`
//!   of a whole-bin shift (known, or the smallest residual), is a residual frequency offset
//!   `ω·SR/(2π·LS)`: adding it to the virtual shift stops the rotation; its phase is the
//!   reference rotation. **Auto** (O-36): with two or more pilots, the per-pilot rotations
//!   `ω_b = α + β·b` also give the LS error (`ε = −β·LU/2π` samples per symbol); with fewer
//!   pilots and service symbols, the same fit of the service-symbol rotation of every data
//!   channel ([`ChannelAnalysis::service_correct`]) — what the user does by hand in SA to stop
//!   the absolute constellations.
//! * **Noise per channel**: a second FFT window started `(LG − backoff)/2` samples earlier
//!   (still inside the CP) sees the same values up to a fixed rotation per bin; after a
//!   per-bin regression the difference is noise from `2·d` samples only, so
//!   `N = mean|v₁ − c·v₂|²·LU/(2d)` — independent of the modulation. At the H band edges the
//!   difference window also covers the filtered-out band, so N is floored at the filter's
//!   noise gain over the bin × the median N of the channels.
//! * **Modulation identification** (O-34, noise-aware, [`classify`]): channel SNR `ρ = S/N`;
//!   coherence of the M-th power (M = 2, 4, 8) of the absolute values with ω search (`A_M`)
//!   and of the relative values (`R_M`, constant rotation irrelevant) — unit values, so
//!   insensitive to fading — compared with what M-PSK gives at this SNR (`exp(−M²/(4ρ))`,
//!   relative `exp(−M²/(2ρ))`), never below 1.5 × the noise floor `√(ln(4n)/n)`; and the
//!   signal's fourth moment with the noise removed, `κ = (E|v|⁴ − 4SN − 2N²)/S²` (PSK 1,
//!   16-QAM 1.32, 64-QAM 1.38, Gaussian 2), computed after a gain normalisation: every symbol
//!   divided by the mean power of the data channels in it (flat fading, AGC) and, with fewer
//!   than 16 data channels, every channel by its own mean power over ±12 symbols.
//!   A class is named only when its test passes and its competitors are rejected (a
//!   competitor counts as rejected only when it would give a clearly measurable statistic at
//!   this SNR and does not); otherwise `Unknown`. Pilot if `A_1 ≥ 0.8`; `Unknown` below
//!   ρ = 2 (3 dB); BPSK (`A_2 ≥ 0.6·exp(−1/ρ)`, ω ≈ 0; DBPSK has the same points); QPSK
//!   (`A_4 ≥ 0.6·exp(−4/ρ)` at ω ≈ 0, BPSK rejected; DQPSK cannot be told apart by the
//!   points) or π/4-DQPSK (the 4th power alternates: ω ≈ π; or `R_4` with `arg ≈ π`) — this
//!   assumes the residual rotation is below Br/16 (after ADP / sync to pilot); 8-PSK (`A_8`,
//!   QPSK rejected); DBPSK (`R_2`, BPSK rejected); DQPSK (`R_4` at arg ≈ 0, QPSK and DBPSK
//!   rejected); QAM only when no PSK / DPSK test passes, all of them are rejected and
//!   `κ ± 2·se` lies within (1.16, 1.75). Without a noise estimate (CP of 1–2 samples) SNR and
//!   κ are NaN ("n/a") and QAM is never named. A channel within ≈ 1 bin of a band edge is
//!   mixed with its neighbours by the band filter: Unknown.
//! * **Rotation per symbol**: channels m bins off the modem's own grid rotate by 2π·m·K per
//!   symbol (ADP's fine-stage lattice). A QPSK rotating by π/4 per symbol is π/4-DQPSK to the
//!   eye, so the QPSK / π/4-DQPSK (and DQPSK / π/4-DQPSK) split is made only when that
//!   rotation is known ([`ChannelParams::symbol_rotation`], from ADP with an exact K:
//!   [`ChannelParams::from_adp`]) or 4K is an integer; otherwise the combined classes
//!   `QPSK / π/4-DQPSK` and `DQPSK / π/4-DQPSK` are reported.
//!   [`ChannelAnalysis::dominant_modulation`] pools the statistics of the channels of the
//!   most common class and the unidentified ones (pooled standard error of κ) and classifies
//!   them again. Tested at clean / 20 / 10 dB on WinDRM, MIL-39, CIS-12, TANDEM (QPSK) and
//!   DRM (16-QAM, κ ≈ 1.32; 10 s records at 10 dB by the pooled test), and on QPSK with slow
//!   sine / Rayleigh fading and a 2-path channel (never QAM).
//! * **Model A/B/C** (O-34, SA help item174/item241/item284, [`FormationModel`]): how the
//!   channels are formed — A: an IFFT per symbol with CP (a channel's phase restarts every
//!   symbol); B: continuous carriers through the CP (channel b turns by 2π·K·b per symbol);
//!   C: pilots by B, the other channels by A. Detected from the turn of the relative
//!   orientation from channel to channel ([`ChannelAnalysis::formation`]); undecidable when
//!   4K is an integer for 4-phase data, and one pilot alone cannot be classified (A or C).
//!   Constellations are shown in the detected model. The pilot structure (continuous pilots,
//!   service symbols — `PilotModel`) is reported separately.
//! * **Matrix** (O-36): channels × symbols of amplitude (dB re. the median channel RMS),
//!   absolute or relative phase.

use std::f64::consts::{PI, TAU};
use std::sync::Arc;

use rustfft::{Fft, FftPlanner};
use sa_core::Complex32;
use sa_dsp::fir::C64;
use sa_dsp::progress::Progress;
use serde::Serialize;

use super::c64;
use crate::OpError;

mod blind;
mod equalise;
mod scatter;

pub use blind::{BlindSync, blind_power};
pub use equalise::{EQ_BLIND_HALF, EQ_HALF, EqCache, EqReference, EqualisedChannel, EvmReport};
pub use scatter::{MAX_LATTICE_STEP, PilotChannel, PilotLattice, lattice_of};

/// An occupied bin is at most this far below the signal level (dB).
pub const OCC_BELOW_LEVEL_DB: f32 = 18.0;
/// Smallest gap (dB) between the means of the channel and empty-bin clusters of the in-band
/// levels for them to count as separate (see [`occupancy`]).
pub const OCC_MIN_GAP_DB: f32 = 4.5;
/// A bin is occupied when its mean power (200 symbols) exceeds the measured noise by this
/// much (dB). Noise-only bins read 1–1.5 dB above it (the CP-difference estimate of the
/// band-limited noise of a real record is ≈ 1.3 dB low; up to 2.5 dB next to SR/2) with a
/// scatter of ≈ 0.45 dB; a channel at 1.5 dB SNR reads ≈ 5 dB.
pub const OCC_SNR_MIN_DB: f32 = 4.0;
/// A level split is clean (its channel cluster counts even where the CP-based noise test
/// fails, see [`occupancy`]) when the cluster means differ by at least this much (dB)…
pub const OCC_CLEAN_GAP_DB: f32 = 9.0;
/// …and the channel cluster's robust spread is at most this much (dB); its channels are then
/// the bins within max([`OCC_CLEAN_BELOW_DB`], 4 × the spread) of its median.
pub const OCC_CLEAN_SPREAD_DB: f32 = 3.0;
/// See [`OCC_CLEAN_SPREAD_DB`].
pub const OCC_CLEAN_BELOW_DB: f32 = 6.0;
/// Bins between two runs of a clean split's block that still join them.
const OCC_CLEAN_RUN_GAP: usize = 3;
/// A short run apart from a clean split's block, every bin this far under the block's
/// median, is not channels (see [`occupancy_from`]).
const OCC_CLEAN_RUN_BELOW_DB: f32 = 3.0;
/// A short run apart from the main run of channels, every bin this far under the median of
/// the occupied bins, is not channels (any level split; see [`occupancy_from`]).
const OCC_ISOLATED_BELOW_DB: f32 = 10.0;
/// Step under its inner neighbour of a clean block's outer bin that marks the block's skirt.
const OCC_CLEAN_EDGE_STEP_DB: f32 = 3.0;
/// A bin whose CP noise test reads this far (dB) under what a channel at its level would read
/// has no CP structure of this signal: the clean split does not add it (see
/// [`occupancy_from`]).
const OCC_FOREIGN_DEFICIT_DB: f32 = 3.0;
/// The block's edge channels next to a neighbour band at about the channels' level read their
/// CP noise test ≥ this (dB; ≈ 4.2…4.8 at 0…+0.5 dB, at 10…20 dB SNR), the neighbour's bins
/// under it (≈ 1 ± 0.7 dB, its bin next to the block up to ≈ 3.3 from the block's leakage).
const OCC_EDGE_CP_DB: f32 = 3.5;
/// Walking out from the block, a bin no more than this (dB) under the previous one follows the
/// block's edge (a receiver filter's roll-off: ≈ 0.5…1 dB per bin; a neighbour's leakage
/// lifts the top channels) and is the block's, or a neighbour at its level, counted.
const OCC_EDGE_FOLLOW_DB: f32 = 1.5;
/// A band beside the block is left out only when its mean power lies this much (dB) or more
/// under the block's edge level (and it has no CP of this signal): a band at or above the
/// block's edge is never removed, so no channel of the block can be lost with it.
const OCC_FOREIGN_BELOW_EDGE_DB: f32 = 2.0;

/// Edge extension of the occupied run (see [`occupancy`]): SNR over the measured noise (dB),
/// largest drop from the occupied neighbour (dB), largest depth below the level (dB).
const EDGE_EXT_SNR_DB: f32 = 6.0;
const EDGE_EXT_STEP_DB: f32 = 6.0;
const EDGE_EXT_BELOW_DB: f32 = 26.0;

/// Largest LS correction (samples per symbol) Sync to pilot / Auto takes as plausible.
const MAX_LS_STEP: f64 = 0.05;

/// Smallest separation (rad) of the model-A and model-B predictions for the formation test.
const FORMATION_MIN_SEP: f64 = 0.15;

/// Smallest occupied span (bins) whose centre channel can be a DC null carrier.
const DC_SPAN_MIN: i64 = 32;

/// Coherence threshold of a pilot / service symbol.
pub const PILOT_COHERENCE: f64 = 0.8;
/// Largest period of service symbols searched.
const MAX_SERVICE_PERIOD: usize = 16;
/// Largest cycle of scattered pilots searched.
pub const MAX_SCATTER_CYCLE: usize = 8;
/// Coherence (lag = cycle) of a scattered pilot carrier's pilot symbols (at least; raised
/// with few pilot symbols and many tests, see `detect_scattered`).
pub const SCATTER_COHERENCE: f64 = 0.7;
/// Fewest pilot symbols per carrier for the scattered-pilot search.
pub const SCATTER_MIN_SYMBOLS: usize = 24;
/// Smallest difference (Hz) between the pilot track's and the values' fine offsets that
/// counts as a disagreement (below: numerical scatter of two precise estimates).
const DISAGREE_FLOOR_HZ: f64 = 0.01;
/// Half width (symbols) of the window of the pilot phase tracking fits.
const TRACK_HALF: usize = 4;
/// Mean coherence of the tracked pilot values of a block of the pilot frequency track below
/// which the block is left out.
pub const TRACK_BLOCK_COHERENCE: f64 = 0.7;

/// Signed bin of FFT index `i` of size `n` (`[−n/2, n/2)`, the upper half negative).
#[inline]
pub fn signed_bin(i: usize, n: usize) -> i64 {
    if i < n.div_ceil(2) {
        i as i64
    } else {
        i as i64 - n as i64
    }
}

/// FFT index of signed bin `b`.
#[inline]
pub fn bin_index(b: i64, n: usize) -> usize {
    b.rem_euclid(n as i64) as usize
}

/// Sampling of the FFT window: `lu` points spaced `step` samples (`step = LU_frac/LU`; 1 at
/// Fd). With `step ≠ 1` the window is read by band-limited interpolation so that the FFT bins
/// fall exactly on the channel grid `b·SR/LU_frac` (no leakage between channels at SR ≠ Fd).
#[derive(Debug, Clone, Copy)]
struct Grid {
    lu: usize,
    step: f64,
}

impl Grid {
    fn new(lu: usize, lu_frac: Option<f64>) -> Grid {
        let step = lu_frac
            .filter(|f| f.is_finite() && *f > 0.0 && (f - lu as f64).abs() > 1e-6)
            .map_or(1.0, |f| f / lu as f64);
        Grid { lu, step }
    }

    fn exact(&self) -> bool {
        self.step == 1.0
    }

    /// Window of the useful part starting at `u` (fractional): `(start, d)` with `d` the delay
    /// from the window start to `u` in FFT samples; `None` if it does not fit in `n` samples.
    fn window(&self, n: usize, u: f64, backoff: f64) -> Option<(f64, f64)> {
        if self.exact() {
            let s = (u - backoff).round();
            if s < 0.0 || s as usize + self.lu > n {
                return None;
            }
            Some((s, u - s))
        } else {
            let s = u - backoff;
            let end = s + self.lu as f64 * self.step;
            if s < 0.0 || end + 1.0 > n as f64 {
                return None;
            }
            Some((s, backoff / self.step))
        }
    }

    /// DFT (normalized by `1/lu`) of the window from `start` after the virtual shift, whose
    /// phase is 0 at sample `origin`.
    #[allow(clippy::too_many_arguments)]
    fn fft(
        &self,
        z: &[Complex32],
        start: f64,
        sr: f64,
        offset_hz: f64,
        origin: f64,
        fft: &Arc<dyn Fft<f64>>,
        buf: &mut Vec<C64>,
    ) {
        buf.clear();
        let w = -offset_hz / sr;
        let rot = |t: f64| {
            if offset_hz == 0.0 {
                C64::new(1.0, 0.0)
            } else {
                C64::from_polar(1.0, TAU * ((t - origin) * w).fract())
            }
        };
        if self.exact() {
            let s = start as usize;
            for (n, zv) in z.iter().enumerate().skip(s).take(self.lu) {
                buf.push(c64(*zv) * rot(n as f64));
            }
        } else {
            for m in 0..self.lu {
                let t = start + m as f64 * self.step;
                buf.push(super::interp(z, t) * rot(t));
            }
        }
        fft.process(buf);
        let inv = 1.0 / self.lu as f64;
        buf.iter_mut().for_each(|v| *v *= inv);
    }
}

/// Occupancy of the FFT bins (O-30, ADP channel count).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Occupancy {
    /// Mean power per bin, dB, signed order: index `i` ↔ bin `i − lu/2`. Bins within half a
    /// bin of an H band edge are corrected for the band filter's loss (≤ 10 dB).
    pub power_db: Vec<f32>,
    /// Bin of index 0 of `power_db`.
    pub bin0: i64,
    /// Occupied flag per entry of `power_db`.
    pub occupied: Vec<bool>,
    /// Number of occupied bins (channels).
    pub channels: usize,
    /// Lowest / highest occupied bin.
    pub first_bin: i64,
    /// See `first_bin`.
    pub last_bin: i64,
    /// Floor (mean of the empty-bin cluster, or the lowest bin) and signal level (95th
    /// percentile), dB.
    pub floor_db: f32,
    /// See `floor_db`.
    pub level_db: f32,
}

/// Mean power per bin over `nsym` symbols with useful parts at `timing + k·ls` (window one
/// sample into the CP) after the virtual shift `offset_hz`; `real`: only bins `0…LU/2`
/// are considered. `lu_frac` (SR ≠ Fd): the bins are placed on the exact channel grid.
/// `lg` (CP length at this SR, ≥ 3): the noise power of every bin is measured as in
/// [`analyze_channels`] (a second window `(LG − 1)/2` samples earlier) and a bin is occupied
/// when its mean power exceeds that noise by [`OCC_SNR_MIN_DB`]; otherwise (shorter CP) the
/// levels are split in two clusters (see [`Occupancy`]).
#[allow(clippy::too_many_arguments)]
pub fn occupancy(
    z: &[Complex32],
    sr: f64,
    lu: usize,
    lu_frac: Option<f64>,
    ls: f64,
    timing: f64,
    offset_hz: f64,
    nsym: usize,
    real: bool,
    band: Option<(f64, f64)>,
    lg: usize,
) -> Occupancy {
    let fft = FftPlanner::<f64>::new().plan_fft_forward(lu);
    let mut acc = vec![0.0f64; lu];
    let mut buf = Vec::with_capacity(lu);
    let mut buf2 = Vec::with_capacity(lu);
    let mut used = 0usize;
    let grid = Grid::new(lu, lu_frac);
    // Noise per bin: second window `dsh` samples earlier (inside the CP), per-bin regression.
    let dsh = ((lg as f64 - 1.0) * 0.5).floor();
    let mut nacc = vec![(C64::new(0.0, 0.0), 0.0f64, 0.0f64); lu];
    let (mut nused, mut dgrid) = (0usize, 0.0f64);
    // Cross products of FFT bins up to LEAK_SPAN apart (index i with i + d): a bin whose
    // values are a copy of a nearby stronger bin's is leakage (e.g. through the band filter at
    // the H band edge), not a channel.
    let mut adj = vec![[C64::new(0.0, 0.0); LEAK_SPAN]; lu];
    for k in 0..nsym.max(1) {
        let u = timing + k as f64 * ls;
        let Some((s, _)) = grid.window(z.len(), u, 1.0) else {
            continue;
        };
        grid.fft(z, s, sr, offset_hz, 0.0, &fft, &mut buf);
        for (a, v) in acc.iter_mut().zip(&buf) {
            *a += v.norm_sqr();
        }
        for (i, a) in adj.iter_mut().enumerate() {
            for (d, x) in a.iter_mut().enumerate() {
                *x += buf[i] * buf[(i + d + 1) % lu].conj();
            }
        }
        used += 1;
        if dsh >= 1.0
            && let Some((s2, _)) = grid.window(z.len(), u, 1.0 + dsh)
        {
            grid.fft(z, s2, sr, offset_hz, 0.0, &fft, &mut buf2);
            dgrid = (s - s2) / grid.step;
            nused += 1;
            for ((a, v1), v2) in nacc.iter_mut().zip(&buf).zip(&buf2) {
                a.0 += v1 * v2.conj();
                a.1 += v1.norm_sqr();
                a.2 += v2.norm_sqr();
            }
        }
    }
    let bin0 = -((lu / 2) as i64);
    let bin_hz = sr / lu_frac.unwrap_or(lu as f64);
    // Power gain of the band filter over every bin (1 away from the H band edges).
    let gains: Vec<f64> = (0..lu)
        .map(|i| {
            let f = (bin0 + i as i64) as f64 * bin_hz + offset_hz;
            band.map_or(1.0, |(lo, hi)| {
                let (lo, hi) = (lo.min(hi), lo.max(hi));
                if f >= lo - 0.5 * bin_hz && f <= hi + 0.5 * bin_hz {
                    edge_gain(f, lo, hi, bin_hz, sr)
                } else {
                    1.0
                }
            })
        })
        .collect();
    let power_db: Vec<f32> = (0..lu)
        .map(|i| {
            let b = bin0 + i as i64;
            let p = acc[bin_index(b, lu)] / used.max(1) as f64;
            // A bin at the H band edge lost part of its power to the band filter: divide by the
            // filter's power gain over the bin (the noise gain, ≤ the loss of a channel there,
            // so empty bins come back to the floor and never above it), ≤ EDGE_COMP_MAX_DB.
            let comp = (-10.0 * gains[i].max(1e-12).log10()).min(EDGE_COMP_MAX_DB);
            (10.0 * (p.max(1e-30)).log10() + comp) as f32
        })
        .collect();
    // Bins inside the H band (the analytic filter's stop band is not a noise floor).
    let inband: Vec<bool> = (0..lu)
        .map(|i| {
            let f = (bin0 + i as i64) as f64 * bin_hz + offset_hz;
            // Half a bin of margin: a channel partly cut by the H band edge still counts.
            band.is_none_or(|(lo, hi)| {
                f >= lo.min(hi) - 0.5 * bin_hz && f <= lo.max(hi) + 0.5 * bin_hz
            })
        })
        .collect();
    // Per-bin SNR of the mean power against the measured noise (raw, both before the edge
    // compensation); at the H band edges the noise is floored at the bin's filter gain × the
    // median noise of the in-band bins (the difference window also covers the band edge).
    let snr_db: Option<Vec<f32>> = (nused >= 8 && dgrid >= 0.5).then(|| {
        let noise: Vec<f64> = (0..lu)
            .map(|i| {
                let (c, p1, p2) = nacc[bin_index(bin0 + i as i64, lu)];
                if p2 <= 0.0 {
                    return f64::NAN;
                }
                (p1 - c.norm_sqr() / p2).max(0.0) / nused as f64 * lu as f64 / (2.0 * dgrid)
            })
            .collect();
        let mut inb: Vec<f64> = (0..lu)
            .filter(|&i| inband[i] && noise[i].is_finite())
            .map(|i| noise[i])
            .collect();
        inb.sort_by(f64::total_cmp);
        let med = inb.get(inb.len() / 2).copied().unwrap_or(f64::NAN);
        // A real record without H band still has the analytic filter's edges near 0 Hz and
        // SR/2: the same floor applies there.
        let gn: Vec<f64> = if band.is_none() && real {
            (0..lu)
                .map(|i| {
                    let f = (bin0 + i as i64) as f64 * bin_hz + offset_hz;
                    if f > -0.5 * bin_hz && f < 0.5 * sr + 0.5 * bin_hz {
                        // The analytic filter's band (see `sa_dsp::detect::analytic`).
                        let w = sr * sa_dsp::detect::DEFAULT_TRANSITION_FRACTION;
                        edge_gain(f, 0.75 * w, 0.5 * sr - 0.75 * w, bin_hz, sr)
                    } else {
                        1.0
                    }
                })
                .collect()
        } else {
            gains.clone()
        };
        (0..lu)
            .map(|i| {
                let p = acc[bin_index(bin0 + i as i64, lu)] / used.max(1) as f64;
                let n = noise[i].max(gn[i] * med);
                if n > 0.0 && p > 0.0 {
                    (10.0 * (p / n).log10()) as f32
                } else {
                    f32::NAN
                }
            })
            .collect()
    });
    // Coherence of signed bin b with b + d (d = 1…LEAK_SPAN).
    let coh = |i: usize, d: usize| -> f32 {
        let a = bin_index(bin0 + i as i64, lu);
        let b = (a + d) % lu;
        let den = (acc[a] * acc[b]).sqrt();
        if den > 0.0 {
            (adj[a][d - 1].norm() / den) as f32
        } else {
            0.0
        }
    };
    let mut o = occupancy_from(
        power_db,
        bin0,
        real,
        &inband,
        snr_db.as_deref(),
        band.is_some(),
    );
    // Leakage: an occupied bin ≥ 3 dB below an occupied bin up to LEAK_SPAN bins away whose
    // values it copies (coherence ≥ 0.5; independent channels give ≈ 1/√n). Not a bin at the
    // channels' level (within OCC_CLEAN_RUN_BELOW_DB under the occupied bins' median) copying
    // a bin farther out from the block's centre: a top channel of the block beside a much
    // stronger counted neighbour (+12 dB) also copies the neighbour's leakage, but is a
    // channel (a boosted pilot's leakage just outside the block is still leakage).
    let n = o.occupied.len();
    let occ: Vec<usize> = (0..n).filter(|&i| o.occupied[i]).collect();
    let occ_med = {
        let mut l: Vec<f32> = occ.iter().map(|&i| o.power_db[i]).collect();
        l.sort_by(f32::total_cmp);
        l.get(l.len() / 2).copied().unwrap_or(f32::INFINITY)
    };
    let ctr = occ.get(occ.len() / 2).copied().unwrap_or(0) as i64;
    let leak: Vec<bool> = (0..n)
        .map(|i| {
            let at_level = o.power_db[i] >= occ_med - OCC_CLEAN_RUN_BELOW_DB;
            o.occupied[i]
                && (1..=LEAK_SPAN).any(|d| {
                    let below = |j: usize, c: f32| {
                        let outward = (j as i64 - ctr).abs() > (i as i64 - ctr).abs();
                        o.occupied[j]
                            && c >= 0.5
                            && o.power_db[j] - o.power_db[i] >= 3.0
                            && !(at_level && outward)
                    };
                    (i >= d && below(i - d, coh(i - d, d)))
                        || (i + d < n && below(i + d, coh(i, d)))
                })
        })
        .collect();
    if leak.iter().any(|&l| l) {
        for (oc, l) in o.occupied.iter_mut().zip(&leak) {
            *oc &= !l;
        }
        let bins: Vec<i64> = (0..n)
            .filter(|&i| o.occupied[i])
            .map(|i| o.bin0 + i as i64)
            .collect();
        o.channels = bins.len();
        o.first_bin = bins.first().copied().unwrap_or(0);
        o.last_bin = bins.last().copied().unwrap_or(0);
    }
    o
}

/// A channel whose bin keeps less than this share of white noise through the band filter
/// (centre within ≈ 1 bin of the band edge) is mixed with its neighbours by the filter: no
/// modulation is named for it.
const CUT_GAIN: f64 = 0.97;

/// Bins up to this far apart are compared for leakage (see [`occupancy`]).
const LEAK_SPAN: usize = 3;

/// Largest compensation (dB) of the band filter's loss at an H band edge bin.
const EDGE_COMP_MAX_DB: f64 = 10.0;

/// Power gain of the analytic band filter of `(lo, hi)` (see `sa_dsp::detect::analytic`) for
/// white noise seen through a DFT bin of width `bin_hz` centred at `f`: the filter's power
/// response weighted by the bin's sinc² kernel (±8 bins). 1 inside the band away from its
/// edges (≈ 1 a few bins inside: the bin's leakage also collects the missing noise outside).
fn edge_gain(f: f64, lo: f64, hi: f64, bin_hz: f64, sr: f64) -> f64 {
    let w = sr * sa_dsp::detect::DEFAULT_TRANSITION_FRACTION;
    let span = 8.0 * bin_hz;
    if f - span >= lo && f + span <= hi {
        return 1.0;
    }
    let (mut num, mut den) = (0.0, 0.0);
    for k in -256..=256 {
        let x = k as f64 / 32.0;
        let s = if k == 0 {
            1.0
        } else {
            let a = std::f64::consts::PI * x;
            (a.sin() / a).powi(2)
        };
        let g = sa_dsp::spectral::band_gain(f + x * bin_hz, lo, hi, w);
        num += s * g * g;
        den += s;
    }
    num / den
}

/// Otsu threshold of `v` (sorted ascending): the split maximizing the between-class variance.
fn otsu(v: &[f32]) -> Option<f32> {
    if v.len() < 4 {
        return None;
    }
    let n = v.len() as f64;
    let total: f64 = v.iter().map(|&x| f64::from(x)).sum();
    let mut sum0 = 0.0;
    let mut best = (f64::MIN, None);
    for i in 0..v.len() - 1 {
        sum0 += f64::from(v[i]);
        let n0 = (i + 1) as f64;
        let n1 = n - n0;
        let (m0, m1) = (sum0 / n0, (total - sum0) / n1);
        let between = n0 * n1 * (m0 - m1).powi(2);
        if between > best.0 && v[i + 1] > v[i] {
            best = (between, Some((v[i] + v[i + 1]) / 2.0));
        }
    }
    best.1
}

/// Bands beside a clean block that hold no CP of this signal (O-30, O-31): `true` for every
/// bin of such a band. A band is out wholly or in wholly; only a band clearly under the
/// block's edge level is removed, so no channel of the block is ever lost with it (a band at
/// or above the channels' level, stronger or equal, is counted: the per-bin noise test cannot
/// place the block's edge there — it compares two FFT windows LG/2 apart, so its resolution is
/// ≈ LU/LG bins and a neighbour's power fails the block's top channels as well).
/// `cthr` / `med`: the clean split's threshold and the channel cluster's median level, `t`
/// the Otsu split (empty bins ≤ t), `v` the per-bin CP noise-test SNR.
///
/// - The block's core: the outermost bins within OCC_CLEAN_RUN_BELOW_DB of `med` that pass
///   the noise test; nothing inside it is removed (a channel in a partial multipath notch).
/// - On each side, walking out from the core over the bins above `cthr`: the bins that read
///   ≥ OCC_EDGE_CP_DB, then those no more than OCC_EDGE_FOLLOW_DB under the previous one
///   (the block's roll-off, its top channels lifted by a neighbour's leakage, or a neighbour
///   at or above its level) are kept; the last of them gives the block's edge level.
/// - Beyond them the bins above `cthr` form bands (apart when OCC_CLEAN_RUN_GAP or more bins
///   under `cthr` lie between: a band around the clean split's threshold is one band). A band
///   is left out when its mean power lies ≥ OCC_FOREIGN_BELOW_EDGE_DB under the edge level,
///   its median noise test fails (< OCC_SNR_MIN_DB) and reads OCC_FOREIGN_DEFICIT_DB under
///   what a channel at its level reads: the lower of the block's median noise-test SNR
///   (inter-symbol interference scales with the signal) and the band's median level over the
///   empty bins' noise. Under multipath the block itself fails the noise test and nothing is
///   removed.
fn foreign_bands(
    power_db: &[f32],
    v: &[f32],
    consider: &[usize],
    cthr: f32,
    med: f32,
    t: f32,
) -> Vec<bool> {
    let n = power_db.len();
    let mut foreign = vec![false; n];
    let median = |mut x: Vec<f32>| {
        x.sort_by(f32::total_cmp);
        x.get(x.len() / 2).copied()
    };
    let near = |i: usize| (power_db[i] - med).abs() <= OCC_CLEAN_RUN_BELOW_DB;
    let core_bins: Vec<usize> = consider
        .iter()
        .copied()
        .filter(|&i| v[i].is_finite() && v[i] >= OCC_SNR_MIN_DB && near(i))
        .collect();
    let core = median(
        consider
            .iter()
            .filter(|&&i| v[i].is_finite() && near(i))
            .map(|&i| v[i])
            .collect(),
    );
    let floor = median(
        consider
            .iter()
            .filter(|&&i| v[i].is_finite() && power_db[i] <= t)
            .map(|&i| power_db[i] - v[i])
            .collect(),
    );
    let (Some(c), Some(f), Some(&lo), Some(&hi)) =
        (core, floor, core_bins.first(), core_bins.last())
    else {
        return foreign;
    };
    let mut in_consider = vec![false; n];
    for &i in consider {
        in_consider[i] = true;
    }
    let above = |i: usize| in_consider[i] && power_db[i] > cthr;
    let cp_less = |band: &[usize]| {
        let vs: Vec<f32> = band
            .iter()
            .filter(|&&i| v[i].is_finite())
            .map(|&i| v[i])
            .collect();
        match (
            median(vs),
            median(band.iter().map(|&i| power_db[i]).collect()),
        ) {
            (Some(mv), Some(mp)) => {
                mv < OCC_SNR_MIN_DB && mv < c.min(mp - f) - OCC_FOREIGN_DEFICIT_DB
            }
            _ => false,
        }
    };
    let mean_db = |band: &[usize]| {
        10.0 * (band
            .iter()
            .map(|&i| 10f32.powf(0.1 * power_db[i]))
            .sum::<f32>()
            / band.len().max(1) as f32)
            .log10()
    };
    // The bins beside the core on each side, from the core outwards, with the core's last bin.
    let sides: [(usize, Vec<usize>); 2] =
        [(hi, (hi + 1..n).collect()), (lo, (0..lo).rev().collect())];
    for (inner, side) in sides {
        let mut edge_level = power_db[inner];
        let mut kept = 0;
        while kept < side.len() {
            let i = side[kept];
            let follows = (v[i].is_finite() && v[i] >= OCC_EDGE_CP_DB)
                || power_db[i] >= edge_level - OCC_EDGE_FOLLOW_DB;
            if !above(i) || !follows {
                break;
            }
            edge_level = power_db[i];
            kept += 1;
        }
        // Bands beyond the kept bins.
        let mut bands: Vec<Vec<usize>> = Vec::new();
        let mut gap = 0usize;
        for &i in &side[kept..] {
            if !above(i) {
                gap += 1;
                continue;
            }
            match bands.last_mut() {
                Some(b) if gap < OCC_CLEAN_RUN_GAP => b.push(i),
                _ => bands.push(vec![i]),
            }
            gap = 0;
        }
        for band in &bands {
            if mean_db(band) <= edge_level - OCC_FOREIGN_BELOW_EDGE_DB && cp_less(band) {
                for &i in band {
                    foreign[i] = true;
                }
            }
        }
    }
    foreign
}

/// Classify bins (see [`Occupancy`]). `snr_db`: per-bin mean power over the measured noise
/// (dB), when available; `banded`: an H band restricts the bins.
pub(crate) fn occupancy_from(
    power_db: Vec<f32>,
    bin0: i64,
    real: bool,
    inband: &[bool],
    snr_db: Option<&[f32]>,
    banded: bool,
) -> Occupancy {
    let consider: Vec<usize> = (0..power_db.len())
        .filter(|&i| (!real || bin0 + i as i64 >= 0) && inband.get(i).copied().unwrap_or(true))
        .collect();
    let mut sorted: Vec<f32> = consider.iter().map(|&i| power_db[i]).collect();
    sorted.sort_by(f32::total_cmp);
    let q = |f: f64| sorted[((sorted.len() - 1) as f64 * f).round() as usize];
    let level_db = if sorted.is_empty() { 0.0 } else { q(0.95) };
    // Two clusters (Otsu) of the in-band levels: channels and empty bins. They count as
    // separate only when their means differ by ≥ OCC_MIN_GAP_DB (otherwise every bin is a
    // channel, e.g. a tight H band or pilots boosted by 3 dB; at 200 symbols a bin level
    // scatters by ≈ 0.3 dB, so 4.5 dB still separates channels at a channel SNR of ≈ 3 dB);
    // the split is kept min(3 dB, gap/3) from both means and never
    // more than OCC_BELOW_LEVEL_DB below the signal level (clean records with a very low
    // floor would count side lobes / leakage).
    let split = otsu(&sorted);
    let means = split.map(|t| {
        let lo: Vec<f32> = sorted.iter().copied().filter(|&v| v <= t).collect();
        let hi: Vec<f32> = sorted.iter().copied().filter(|&v| v > t).collect();
        let m = |v: &[f32]| v.iter().sum::<f32>() / v.len().max(1) as f32;
        (m(&lo), m(&hi))
    });
    let hi_count = split.map_or(0, |t| sorted.iter().filter(|&&v| v > t).count());
    // In a tight H band (every in-band bin a channel) a split that leaves fewer than 10 % of
    // the bins in the high cluster separates boosted pilots from the data channels, not
    // channels from noise.
    let pilots_only = banded && hi_count * 10 < sorted.len();
    // A clean level split: the clusters' means ≥ OCC_CLEAN_GAP_DB apart and the channel
    // cluster compact (robust spread σ = 1.48·MAD ≤ OCC_CLEAN_SPREAD_DB). The block of
    // channels it finds — the bins within max(OCC_CLEAN_BELOW_DB, 4σ) of the cluster's median
    // (not the bins of a roll-off or a noise shelf next to the band, which the Otsu split may
    // put on either side) — is then counted whatever the CP-based noise test says: multipath
    // (echoes longer than the part of the CP the noise windows leave free) fills the CP
    // difference with inter-symbol interference, which fails most channels of a clean
    // multipath record (the synthetic HF-modem burst of the m6_hf_modem_like tests).
    let clean: Option<(f32, f32)> = match (split, means) {
        (Some(t), Some((m0, m1))) if m1 - m0 >= OCC_CLEAN_GAP_DB && !pilots_only => {
            let hi: Vec<f32> = sorted.iter().copied().filter(|&v| v > t).collect();
            let med = hi[hi.len() / 2];
            let mut dev: Vec<f32> = hi.iter().map(|v| (v - med).abs()).collect();
            dev.sort_by(f32::total_cmp);
            let sigma = 1.48 * dev[dev.len() / 2];
            (sigma <= OCC_CLEAN_SPREAD_DB)
                .then(|| (med - (4.0 * sigma).max(OCC_CLEAN_BELOW_DB), med))
        }
        _ => None,
    };
    let clean_thr = clean.map(|c| c.0);
    let (floor_db, thr) = match (split, means) {
        (Some(t), Some((m0, m1))) if m1 - m0 >= OCC_MIN_GAP_DB && !pilots_only => {
            let margin = ((m1 - m0) / 3.0).min(3.0);
            (
                m0,
                t.clamp(m0 + margin, m1 - margin)
                    .max(level_db - OCC_BELOW_LEVEL_DB),
            )
        }
        _ => (sorted.first().copied().unwrap_or(0.0), f32::NEG_INFINITY),
    };
    let mut occupied = vec![false; power_db.len()];
    // The measured noise is used when it finds channels at all (a badly wrong virtual shift
    // spreads every channel over its neighbours: the CP difference is then not noise and
    // nothing clears it; the level split still shows where the signal is).
    let snr_ok = snr_db.filter(|v| {
        consider.iter().any(|&i| {
            v[i].is_finite()
                && v[i] >= OCC_SNR_MIN_DB
                && power_db[i] > level_db - OCC_BELOW_LEVEL_DB
        })
    });
    // A band with no CP structure of this signal beside the block is not added by the clean
    // split (an adjacent weaker signal or a fading tail of another transmission, ANgazu's
    // HFDVL record: 13 bins 3…17 dB under the channels, their CP noise test at 0…1.8 dB while
    // the channels read 4.4…7.6 dB). The decision is per band, never per bin, so a neighbour
    // is wholly out or wholly in, without holes: the per-bin noise test has the resolution of
    // the CP (≈ LU/LG bins), so a strong neighbour's leakage fails the block's top channels
    // as well and the test alone cannot place the block's edge (see `foreign_bands`).
    let foreign: Vec<bool> = match (clean, snr_ok, split) {
        (Some((cthr, med)), Some(v), Some(t)) => {
            foreign_bands(&power_db, v, &consider, cthr, med, t)
        }
        _ => vec![false; power_db.len()],
    };
    for &i in &consider {
        let b = bin0 + i as i64;
        // Real records: 0 Hz and SR/2 only count at the signal level.
        let edge = real && (b == 0 || b == power_db.len() as i64 / 2);
        let above = match snr_ok {
            // Against the measured noise floor (not two signal levels): boosted pilots in a
            // tight H band do not hide the data channels. A clean level split still counts
            // every bin of its channel cluster (the noise test can only add bins then).
            // A band without this signal's CP is out wholly (a bin of it passing the noise
            // test by chance leaves no channel in it).
            Some(v) => {
                !foreign[i]
                    && ((v[i] >= OCC_SNR_MIN_DB && power_db[i] > level_db - OCC_BELOW_LEVEL_DB)
                        || clean_thr.is_some_and(|c| power_db[i] > c.max(thr)))
            }
            None => power_db[i] > thr,
        };
        occupied[i] = above && (!edge || power_db[i] > level_db - 6.0);
    }
    // A clean split's block is one run of channels: a short run apart from it (≥
    // OCC_CLEAN_RUN_GAP empty bins away, shorter than a quarter of the main run) whose bins all
    // stay OCC_CLEAN_RUN_BELOW_DB under the block's median is a shelf of the receiver's filter
    // or of a preamble, not channels (a sync or Doppler tone beside the block sits at the
    // channels' level or above and is kept).
    if let Some((_, med)) = clean {
        let mut runs: Vec<(usize, usize)> = Vec::new();
        for i in (0..occupied.len()).filter(|&i| occupied[i]) {
            match runs.last_mut() {
                Some(r) if i - r.1 <= OCC_CLEAN_RUN_GAP => r.1 = i,
                _ => runs.push((i, i)),
            }
        }
        if let Some(&main) = runs.iter().max_by_key(|r| r.1 - r.0) {
            let len = main.1 - main.0 + 1;
            for &(a, b) in &runs {
                let weak = (a..=b)
                    .filter(|&i| occupied[i])
                    .all(|i| power_db[i] < med - OCC_CLEAN_RUN_BELOW_DB);
                if (a, b) != main && (b - a + 1) * 4 < len && weak {
                    occupied[a..=b].iter_mut().for_each(|o| *o = false);
                }
            }
            // The block's outer bins: one OCC_CLEAN_EDGE_STEP_DB under its inner neighbour,
            // OCC_CLEAN_RUN_BELOW_DB + 1 under the median and failing the CP noise test is the
            // leakage / inter-symbol interference skirt of the block (a misaligned stretch of a
            // long record), not a channel (an edge channel in a multipath notch still passes
            // the noise test). A bin next to the H band's edge (its outer neighbour out of the
            // band) keeps its place: the band filter cut it.
            if len >= 8 {
                let nb = occupied.len();
                let free = |o: Option<usize>| {
                    o.is_some_and(|o| o < nb && inband.get(o).copied().unwrap_or(true))
                };
                let skirt = |i: usize, j: usize| {
                    power_db[j] - power_db[i] >= OCC_CLEAN_EDGE_STEP_DB
                        && power_db[i] < med - OCC_CLEAN_RUN_BELOW_DB - 1.0
                        && snr_ok.is_none_or(|v| !v[i].is_finite() || v[i] < OCC_SNR_MIN_DB)
                };
                if occupied[main.0 + 1] && free(main.0.checked_sub(1)) && skirt(main.0, main.0 + 1)
                {
                    occupied[main.0] = false;
                }
                if occupied[main.1 - 1] && free(Some(main.1 + 1)) && skirt(main.1, main.1 - 1) {
                    occupied[main.1] = false;
                }
            }
        }
    }
    // Any split: a short run apart from the main run (≥ OCC_CLEAN_RUN_GAP empty bins away,
    // shorter than a quarter of it) whose bins all stay OCC_ISOLATED_BELOW_DB under the
    // median of the occupied bins is noise that passed the noise test by chance or a spur,
    // not channels (a sync or Doppler tone beside the block is at the channels' level).
    {
        let mut lv: Vec<f32> = (0..occupied.len())
            .filter(|&i| occupied[i])
            .map(|i| power_db[i])
            .collect();
        lv.sort_by(f32::total_cmp);
        if let Some(&med) = lv.get(lv.len() / 2) {
            let mut runs: Vec<(usize, usize)> = Vec::new();
            for i in (0..occupied.len()).filter(|&i| occupied[i]) {
                match runs.last_mut() {
                    Some(r) if i - r.1 <= OCC_CLEAN_RUN_GAP => r.1 = i,
                    _ => runs.push((i, i)),
                }
            }
            if let Some(&main) = runs.iter().max_by_key(|r| r.1 - r.0) {
                let len = main.1 - main.0 + 1;
                for &(a, b) in &runs {
                    let weak = (a..=b)
                        .filter(|&i| occupied[i])
                        .all(|i| power_db[i] < med - OCC_ISOLATED_BELOW_DB);
                    if (a, b) != main && (b - a + 1) * 4 < len && weak {
                        occupied[a..=b].iter_mut().for_each(|o| *o = false);
                    }
                }
            }
            // The same outside the strong block (bins within OCC_ISOLATED_BELOW_DB of the
            // median) when the run is only a few bins away and so merged into the main run
            // above: a weak run of touching bins with ≥ 2 empty bins between it and the next
            // occupied bin towards the block (a filtered edge channel touches the block),
            // peeled from the block outwards.
            let strong: Vec<usize> = (0..occupied.len())
                .filter(|&i| occupied[i] && power_db[i] >= med - OCC_ISOLATED_BELOW_DB)
                .collect();
            if let (Some(&lo), Some(&hi)) = (strong.first(), strong.last()) {
                let span = hi - lo + 1;
                let weak = |i: usize| power_db[i] < med - OCC_ISOLATED_BELOW_DB;
                // Below the block: `inner` is the nearest occupied bin towards it.
                let mut inner = lo;
                let mut i = lo;
                while i > 0 {
                    i -= 1;
                    if !occupied[i] {
                        continue;
                    }
                    let mut a = i;
                    while a > 0 && occupied[a - 1] {
                        a -= 1;
                    }
                    if inner - i >= 3 && (i - a + 1) * 4 < span && (a..=i).all(weak) {
                        occupied[a..=i].iter_mut().for_each(|o| *o = false);
                    } else {
                        inner = a;
                    }
                    i = a;
                }
                // Above the block.
                let mut inner = hi;
                let mut i = hi + 1;
                while i < occupied.len() {
                    if !occupied[i] {
                        i += 1;
                        continue;
                    }
                    let mut b = i;
                    while b + 1 < occupied.len() && occupied[b + 1] {
                        b += 1;
                    }
                    if i - inner >= 3 && (b - i + 1) * 4 < span && (i..=b).all(weak) {
                        occupied[i..=b].iter_mut().for_each(|o| *o = false);
                    } else {
                        inner = b;
                    }
                    i = b + 1;
                }
            }
        }
    }
    // Roll-off at the band edges: a bin next to the occupied run that is clearly above its
    // measured noise (≥ EDGE_EXT_SNR_DB; noise-only bins read 1–1.5 ± 0.45 dB) and at most EDGE_EXT_STEP_DB below its occupied
    // neighbour is a channel even beyond OCC_BELOW_LEVEL_DB (down to EDGE_EXT_BELOW_DB below
    // the level): the transmitter's or the receiver's filter tilts the outer channels (OFDM-59
    // at 11000 Hz: the top channel 19.8 dB under the level but 8.6 dB over its noise). Leakage
    // copies are removed below.
    if let Some(v) = snr_ok {
        let ok = |i: usize, j: usize| {
            let b = bin0 + i as i64;
            inband.get(i).copied().unwrap_or(true)
                // Real records: not 0 Hz nor SR/2 (the `edge` rule above).
                && (!real || (b > 0 && b != power_db.len() as i64 / 2))
                && v[i].is_finite()
                && v[i] >= EDGE_EXT_SNR_DB
                && power_db[i] > level_db - EDGE_EXT_BELOW_DB
                && power_db[j] - power_db[i] <= EDGE_EXT_STEP_DB
        };
        if let (Some(first), Some(last)) = (
            occupied.iter().position(|&o| o),
            occupied.iter().rposition(|&o| o),
        ) {
            let mut i = first;
            while i > 0 && !occupied[i - 1] && ok(i - 1, i) {
                occupied[i - 1] = true;
                i -= 1;
            }
            let mut i = last;
            while i + 1 < occupied.len() && !occupied[i + 1] && ok(i + 1, i) {
                occupied[i + 1] = true;
                i += 1;
            }
        }
    }
    // Floor: the measured noise of the empty bins (inside the channels the CP difference also
    // holds inter-symbol interference under multipath, which raises the floor towards the
    // channels); with fewer than 3 empty bins, of all bins.
    let floor_db = match snr_ok {
        Some(v) => {
            let noise = |empty: bool| {
                let mut f: Vec<f32> = consider
                    .iter()
                    .filter(|&&i| v[i].is_finite() && (!empty || !occupied[i]))
                    .map(|&i| power_db[i] - v[i])
                    .collect();
                f.sort_by(f32::total_cmp);
                (f.len(), f.get(f.len() / 2).copied())
            };
            match noise(true) {
                (n, Some(m)) if n >= 3 => m,
                _ => noise(false).1.unwrap_or(floor_db),
            }
        }
        None => floor_db,
    };
    let occ_bins: Vec<i64> = (0..power_db.len())
        .filter(|&i| occupied[i])
        .map(|i| bin0 + i as i64)
        .collect();
    Occupancy {
        channels: occ_bins.len(),
        first_bin: occ_bins.first().copied().unwrap_or(0),
        last_bin: occ_bins.last().copied().unwrap_or(0),
        power_db,
        bin0,
        occupied,
        floor_db,
        level_db,
    }
}

/// Parameters of [`analyze_channels`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, serde::Deserialize)]
pub struct ChannelParams {
    /// Useful length LU (FFT size), samples.
    pub lu: usize,
    /// Guard interval LG, samples.
    pub lg: usize,
    /// Symbol length LS (fractional), samples.
    pub ls: f64,
    /// Start of the useful part of a symbol, samples into the prepared signal (fractional).
    pub timing: f64,
    /// FFT window start before the useful part, samples (default LG/4).
    pub backoff: f64,
    /// Virtual frequency shift: the signal is multiplied by `e^{−j2π·offset·n/SR}`, Hz.
    pub offset_hz: f64,
    /// Rotation applied to all values (sync to pilot), rad.
    pub rotation: f64,
    /// Most symbols analysed.
    pub max_symbols: usize,
    /// Signed bin range analysed; default the occupied bins ± 2.
    pub bins: Option<(i64, i64)>,
    /// Fractional LU at this SR (ADP); when it differs from `lu` the FFT window is resampled so
    /// that the bins fall on the channel grid (SR ≠ Fd).
    #[serde(default)]
    pub lu_frac: Option<f64>,
    /// H band of the prepared signal, Hz: only bins inside it can be channels.
    #[serde(default)]
    pub band: Option<(f64, f64)>,
    /// Known rotation per symbol of the channel values, rad: `2π·m·K` when the modem's
    /// channels sit m bins off its own grid (ADP's fine-stage lattice with an exact K, see
    /// [`super::adp::OfdmAdpResult::symbol_rotation`]); it is removed before the phase tests.
    /// `None`: unknown — QPSK and π/4-DQPSK (and DQPSK / π/4-DQPSK) then cannot be told apart
    /// unless 4K is an integer, and a combined class is reported.
    #[serde(default)]
    pub symbol_rotation: Option<f64>,
    /// Phase origin, samples into the input (like `timing`): the virtual shift has phase 0
    /// there and the symbol-indexed phase models (model B's 2π·K·b per symbol, the pilot sync's
    /// rotation) count symbols from the symbol at it ([`ChannelAnalysis::first_symbol`]), so
    /// that analyses of the same grid from different starts give the same values on their
    /// common symbols (O-41). Default 0: the start of the input.
    #[serde(default)]
    pub phase_origin: f64,
    /// The analysis starts at the first symbol whose FFT window starts at or after this
    /// sample of the input (O-8 / O-41: the start of the search, or of the selection); the
    /// samples before it only feed the interpolation of a fractional grid. Default 0.
    #[serde(default)]
    pub first_sample: f64,
}

impl ChannelParams {
    /// Defaults for `(lu, lg)` with the timing of a triangle apex.
    pub fn new(lu: usize, lg: usize, ls: f64, timing: f64) -> Self {
        ChannelParams {
            lu,
            lg,
            ls,
            timing,
            backoff: (lg as f64 / 4.0).round(),
            offset_hz: 0.0,
            rotation: 0.0,
            max_symbols: 2000,
            bins: None,
            lu_frac: None,
            band: None,
            symbol_rotation: None,
            phase_origin: 0.0,
            first_sample: 0.0,
        }
    }

    /// Parameters from an ADP result: lengths, timing, virtual shift, fractional LU and the
    /// known symbol rotation (`band`: the prepared signal's H band).
    pub fn from_adp(a: &super::adp::OfdmAdpResult, band: Option<(f64, f64)>) -> Self {
        let mut p = ChannelParams::new(a.lu, a.lg, a.ls, a.timing);
        p.offset_hz = a.offset_hz;
        p.lu_frac = Some(a.lu_frac);
        p.band = band;
        p.symbol_rotation = a.symbol_rotation;
        p
    }
}

/// A detected pilot channel.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Pilot {
    /// Signed bin.
    pub bin: i64,
    /// Coherence (0…1).
    pub coherence: f64,
    /// Rotation per symbol, rad.
    pub omega: f64,
    /// Phase at symbol 0, rad.
    pub phase: f64,
    /// Level relative to the median data channel, dB.
    pub boost_db: f64,
}

/// Scattered pilots (O-34): carriers that carry a constant value in every `cycle`-th symbol
/// only (data in the others), each with its own phase in the cycle — e.g. three interleaved
/// sets of carriers taking turns, cycle 3.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ScatteredPilots {
    /// Cycle p of the pilot symbols, symbols.
    pub cycle: usize,
    /// `(bin, s)`: the carrier's pilot symbols are `k ≡ s (mod cycle)`, `k` counted from the
    /// first analysed symbol.
    pub carriers: Vec<(i64, usize)>,
    /// Median coherence of the carriers' pilot symbols at lag `cycle`.
    pub coherence: f64,
    /// The pilots' lattice (O-43: spacing, shift per symbol), when the carriers fit one.
    #[serde(default)]
    pub lattice: Option<PilotLattice>,
    /// Level of the pilot values over the data values of the same carriers, dB.
    #[serde(default)]
    pub boost_db: f64,
    /// Found by the pooled lattice search (O-43; the per-carrier test found none).
    #[serde(default)]
    pub pooled: bool,
}

impl ScatteredPilots {
    /// Number of carriers in each phase `0…cycle−1` of the cycle (the sets A, B, C…).
    pub fn set_sizes(&self) -> Vec<usize> {
        let mut n = vec![0; self.cycle.max(1)];
        for &(_, s) in &self.carriers {
            if let Some(x) = n.get_mut(s) {
                *x += 1;
            }
        }
        n
    }

    /// Symbol `k` of carrier `b` is a pilot symbol.
    pub fn is_pilot(&self, b: i64, k: usize) -> bool {
        self.carriers
            .iter()
            .any(|&(cb, s)| cb == b && k % self.cycle.max(1) == s)
    }
}

/// Phase tracking by the pilots (O-36): per symbol, the common phase `α_k` and the phase
/// slope over the bins `β_k` (timing drift) fitted to all pilots, and with dense pilots (a
/// pilot carrier within 2 bins on both sides) a per-carrier residual from the neighbouring
/// pilot carriers (frequency-selective fading). See [`ChannelAnalysis::tracked_value`].
#[derive(Debug, Clone, PartialEq)]
pub struct PilotTrack {
    /// Common phase per symbol, rad (unwrapped).
    pub alpha: Vec<f64>,
    /// Phase slope per bin and symbol, rad/bin, about `b_ref`.
    pub beta: Vec<f64>,
    /// Reference bin of `beta`.
    pub b_ref: f64,
    /// Per-carrier residual phase `(bin, per symbol)`, rad; empty without dense pilots.
    pub residual: Vec<(i64, Vec<f64>)>,
    /// Known grid rotation per symbol removed before the tracking
    /// ([`ChannelParams::symbol_rotation`], 0 when unknown), rad: not in `alpha`, but in
    /// [`Self::phase`].
    pub rotation: f64,
}

impl PilotTrack {
    /// Phase correction of bin `b` at symbol `k` (the known grid rotation included), rad.
    pub fn phase(&self, k: usize, b: i64) -> f64 {
        let (Some(a), Some(s)) = (self.alpha.get(k), self.beta.get(k)) else {
            return 0.0;
        };
        let r = self
            .residual
            .iter()
            .find(|(rb, _)| *rb == b)
            .and_then(|(_, v)| v.get(k).copied())
            .unwrap_or(0.0);
        a + s * (b as f64 - self.b_ref) + r + self.rotation * k as f64
    }

    /// Mean residual frequency offset over symbols `a..b` at the symbol rate `br`, Hz: the
    /// least-squares slope of the phase of bin 0 (a timing drift turns bin b in proportion to
    /// b, a frequency offset all bins alike), the known grid rotation left out.
    pub fn frequency(&self, a: usize, b: usize, br: f64) -> Option<f64> {
        let b = b.min(self.alpha.len()).min(self.beta.len());
        if b < a + 2 {
            return None;
        }
        let pts: Vec<(f64, f64, f64)> = (a..b)
            .map(|k| (k as f64, self.alpha[k] - self.beta[k] * self.b_ref, 1.0))
            .collect();
        let (_, slope, _) = super::adp::line_fit_pub(&pts)?;
        Some(slope * br / TAU)
    }
}

/// Residual frequency offset measured by the pilot phase tracking over the record (O-36),
/// relative to the virtual shift of the analysis (add it to get the absolute offset).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PilotFrequencyTrack {
    /// Mean over all symbols, Hz.
    pub mean_hz: f64,
    /// The grid rotation 2π·m·K per symbol was known and is left out; otherwise all values
    /// hold an unknown constant m·K·Br.
    pub rotation_known: bool,
    /// Symbols per block.
    pub block: usize,
    /// `(first symbol, mean offset of the block, Hz)`.
    pub blocks: Vec<(usize, f64)>,
    /// Smallest / largest block value, Hz.
    pub min_hz: f64,
    /// See `min_hz`.
    pub max_hz: f64,
    /// First / last block value, Hz.
    pub first_hz: f64,
    /// See `first_hz`.
    pub last_hz: f64,
}

/// Identified modulation of a channel (O-34).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum ChannelMod {
    /// Constant (pilot).
    Pilot,
    /// A residual carrier at the centre of the channels, well below them (e.g. the DC null
    /// carrier of DAB, where only the transmitter's carrier leakage remains): not a pilot.
    Carrier,
    /// BPSK.
    Bpsk,
    /// QPSK (or DQPSK).
    Qpsk,
    /// 8-PSK.
    Psk8,
    /// QAM (amplitude and phase).
    Qam,
    /// Differential BPSK.
    Dbpsk,
    /// Differential QPSK.
    Dqpsk,
    /// π/4-DQPSK.
    Pi4Dqpsk,
    /// QPSK (or DQPSK) or π/4-DQPSK: the 4-point structure is certain, but the rotation per
    /// symbol of the channels (carrier off the analysis grid) is unknown, so a QPSK rotating
    /// by π/4 per symbol cannot be told from π/4-DQPSK.
    QpskOrPi4,
    /// DQPSK or π/4-DQPSK (relative values only), the rotation per symbol unknown.
    DqpskOrPi4,
    /// Not identified.
    Unknown,
}

impl ChannelMod {
    /// Display name.
    pub fn label(self) -> &'static str {
        match self {
            ChannelMod::Pilot => "Pilot",
            ChannelMod::Carrier => "DC carrier",
            ChannelMod::Bpsk => "BPSK",
            ChannelMod::Qpsk => "QPSK/DQPSK",
            ChannelMod::Psk8 => "8-PSK",
            ChannelMod::Qam => "QAM",
            ChannelMod::Dbpsk => "DBPSK",
            ChannelMod::Dqpsk => "DQPSK",
            ChannelMod::Pi4Dqpsk => "π/4-DQPSK",
            ChannelMod::QpskOrPi4 => "QPSK / π/4-DQPSK",
            ChannelMod::DqpskOrPi4 => "DQPSK / π/4-DQPSK",
            ChannelMod::Unknown => "?",
        }
    }

    /// A hint for the user, for the combined classes.
    pub fn hint(self) -> Option<&'static str> {
        matches!(self, ChannelMod::QpskOrPi4 | ChannelMod::DqpskOrPi4).then_some(
            "Rotation per symbol unknown: widen the H band, use a longer fragment, or assume K",
        )
    }

    /// Points of the relative constellation that identify it (for tests / UI hints).
    pub fn relative_points(self) -> Option<u32> {
        match self {
            ChannelMod::Bpsk | ChannelMod::Dbpsk => Some(2),
            ChannelMod::Qpsk
            | ChannelMod::Dqpsk
            | ChannelMod::Pi4Dqpsk
            | ChannelMod::QpskOrPi4
            | ChannelMod::DqpskOrPi4 => Some(4),
            ChannelMod::Psk8 => Some(8),
            _ => None,
        }
    }
}

/// Modulation statistics of one channel.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct ChannelId {
    /// Signed bin.
    pub bin: i64,
    /// Identified modulation.
    pub modulation: ChannelMod,
    /// Amplitude dispersion `σ|v| / mean|v|`.
    pub dispersion: f64,
    /// Coherence of the absolute values' M-th power, M = 1, 2, 4, 8.
    pub abs_coh: [f64; 4],
    /// Rotation per symbol ω (rad) at which `abs_coh` was found.
    pub abs_omega: [f64; 4],
    /// Coherence of the relative values' M-th power, M = 1, 2, 4, 8.
    pub rel_coh: [f64; 4],
    /// `arg mean(dₖ⁴)` of the relative values, rad (≈ π for π/4-DQPSK, ≈ 0 for DQPSK).
    pub rel4_phase: f64,
    /// Mean power, dB re. the median channel.
    pub level_db: f64,
    /// Signal-to-noise ratio of the channel values, dB (noise from [`ChannelAnalysis::noise_power`];
    /// NaN if not measurable, e.g. a CP of 1–2 samples: shown as "n/a").
    pub snr_db: f64,
    /// Normalized fourth moment of the signal `E|s|⁴/(E|s|²)²` with the noise removed
    /// (`E|v|⁴ = E|s|⁴ + 4·S·N + 2·N²`) after the gain normalisation (fading, AGC; see the
    /// module docs): 1 for PSK, 1.32 for 16-QAM, 1.38 for 64-QAM, 2 for Gaussian data; NaN if
    /// not measurable.
    pub kurtosis: f64,
    /// Standard error of `kurtosis`.
    pub kurtosis_se: f64,
    /// Values (symbols) the statistics are based on.
    pub values: usize,
    /// The phase statistics are those of the values with the pilot phase tracking removed
    /// ([`ChannelAnalysis::tracked_value`], O-36), not of the raw values.
    pub tracked: bool,
}

/// SA's formation model of an OFDM signal (O-34; SA help item174/item241/item284): how the
/// channels are formed, which decides how they must be observed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum FormationModel {
    /// Model A: every symbol is an IFFT with a cyclic prefix; a channel's phase restarts each
    /// symbol (no rotation from symbol to symbol with the right parameters).
    A,
    /// Model B: continuous carriers running through the CP; channel b rotates by 2π·b·K per
    /// symbol (observed in model A, the relative constellation turns from channel to channel).
    B,
    /// Model C (mixed): pilots formed by model B, the other channels by model A.
    C,
    /// Channels by model A with a single pilot: A or C (the model of one pilot cannot be told
    /// from the data — its rotation depends on its bin in the modem's own frame).
    AOrC,
    /// Not decidable from the data (e.g. 4K an integer for 4-phase data: both models predict
    /// the same rotations), or too few coherent channels.
    Undetermined,
}

impl FormationModel {
    /// Description.
    pub fn describe(self) -> &'static str {
        match self {
            FormationModel::A => "A (IFFT per symbol with CP)",
            FormationModel::B => "B (continuous carriers)",
            FormationModel::C => "C (pilots by model B, channels by model A)",
            FormationModel::AOrC => "A or C (channels by model A; one pilot, its model unknown)",
            FormationModel::Undetermined => "A/B (not decidable from the data)",
        }
    }
}

/// Pilot structure (O-34): continuous pilot channels and service symbols.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum PilotModel {
    /// No pilots.
    A,
    /// Continuous pilot channels.
    B,
    /// Time-multiplexed pilots / service symbols.
    C,
}

impl PilotModel {
    /// Description.
    pub fn describe(self) -> &'static str {
        match self {
            PilotModel::A => "no pilots (CP timing, differential channels)",
            PilotModel::B => "continuous pilot channels",
            PilotModel::C => "service symbols / time-multiplexed pilots",
        }
    }
}

/// What Sync to pilot of a selected bin syncs to (O-33 / O-42, see
/// [`ChannelAnalysis::sync_source`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SyncSource {
    /// The bin itself, a channel identified as a pilot or a carrier, or the DC carrier: on the
    /// channels' grid, so the alias nearest the reference is taken and a result beyond the
    /// bound is an alias.
    Pilot(i64),
    /// The bin itself, a bin outside the channels that is not identified as a pilot (a weak
    /// preamble tone, a neighbour transmission): it may lie anywhere, so its own rotation (the
    /// smallest residual) is taken, not guarded; synced only when it is coherent.
    Tone(i64),
    /// The selected bin is a data channel and there are fixed pilots: the nearest pilot (the
    /// rotation of random data says nothing about the offset).
    NearestPilot {
        /// Bin of the pilot synced to.
        pilot: i64,
    },
    /// A data channel without pilots: blind, from its M-th power (O-42).
    Blind,
}

/// Smallest peak coherence of a bin that is not an identified pilot for Sync to pilot
/// ([`ChannelAnalysis::sync_to_pilot_near`]) over `n` symbols: `max(0.1, √(1.3·(ln n + 7)/n))`,
/// the blind sync's chance bound (random data or noise: `P(c > t) ≈ n·exp(−t²·n/1.27)` over the
/// n frequencies, about 10⁻³; 0.19 at 479 symbols, while a pilot is ≈ 1).
pub fn pilot_sync_threshold(n: usize) -> f64 {
    let n = n.max(1) as f64;
    0.1f64.max((1.3 * (n.ln() + 7.0) / n).sqrt())
}

/// Alias bound of a frequency correction around a reference offset (O-33 / O-36 / O-42):
/// three times the reference's uncertainty `unc_hz` (ADP's, k = 2; 0 when unknown), at least
/// 5 % of the bin spacing (±1.875 Hz at 37.5 Hz). The pilots' rotation is known only modulo
/// `SR/LS`, the two pilot models differ by `Br·frac(K·b)`, the M-th power modulo `Br/M`: a
/// correction that would leave the shift farther than this from the reference is an alias.
pub fn alias_bound(unc_hz: f64, spacing_hz: f64) -> f64 {
    let u = if unc_hz.is_finite() { unc_hz } else { 0.0 };
    (3.0 * u).max(0.05 * spacing_hz.abs())
}

/// Residual correction from a pilot (O-33) or all pilots (O-36).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PilotSync {
    /// New virtual shift (current + residual), Hz.
    pub offset_hz: f64,
    /// Residual frequency, Hz.
    pub residual_hz: f64,
    /// New LS (O-36 with ≥ 2 pilots; otherwise unchanged).
    pub ls: f64,
    /// Rotation that puts the pilot at phase 0, rad.
    pub rotation: f64,
    /// The correction rests on a choice the data do not settle (pilot model, or a residual
    /// equal to the grid rotation of a whole-bin shift): what was assumed and the alternative.
    #[serde(default)]
    pub warning: Option<String>,
}

/// Result of [`analyze_channels`].
///
/// The O-42 blind and equalisation queries ([`ChannelAnalysis::blind_m`],
/// [`ChannelAnalysis::blind_correct`], [`ChannelAnalysis::equalised_channel`],
/// [`ChannelAnalysis::channel_evm`], [`ChannelAnalysis::prepare_equalisation`]…) keep what
/// they compute in the analysis. Do not change its fields after such a query (the kept
/// results would no longer match): clone it and change the clone, which starts with nothing
/// kept.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ChannelAnalysis {
    /// Parameters used.
    pub params: ChannelParams,
    /// Sample rate, Hz.
    pub sr: f64,
    /// The prepared signal came from a real record.
    #[serde(default)]
    pub real: bool,
    /// Bin spacing `SR/LU`, Hz.
    pub shift: f64,
    /// Symbols analysed.
    pub nsym: usize,
    /// First (signed) bin stored.
    pub bin_lo: i64,
    /// Bins stored.
    pub nbins: usize,
    /// Values `[symbol][bin − bin_lo]`, row-major.
    #[serde(skip)]
    pub values: Vec<Complex32>,
    /// Noise power per stored bin (same scale as `|value|²`; NaN if not measurable): from the
    /// difference of two FFT windows inside the CP (see [`analyze_channels`]).
    #[serde(skip)]
    pub noise_power: Vec<f64>,
    /// Occupancy of all bins.
    pub occupancy: Occupancy,
    /// Occupied (channel) bins.
    pub channel_bins: Vec<i64>,
    /// Pilot channels.
    pub pilots: Vec<Pilot>,
    /// Scattered pilots, if found.
    #[serde(default)]
    pub scattered: Option<ScatteredPilots>,
    /// Phase tracking by the pilots (O-36), when there are pilots.
    #[serde(skip)]
    pub track: Option<PilotTrack>,
    /// Residual DC carrier at the centre of the channels (not a pilot), if any.
    #[serde(default)]
    pub dc_carrier: Option<i64>,
    /// Service symbols `(every N, start s)`, if found.
    pub service: Option<(usize, usize)>,
    /// Modulation of each channel of `channel_bins`.
    pub modulation: Vec<ChannelId>,
    /// Pilot structure (continuous pilots, service symbols).
    pub model: PilotModel,
    /// SA's formation model (A / B / C), see [`ChannelAnalysis::formation`].
    pub formation: FormationModel,
    /// Start of the useful part of every analysed symbol.
    pub symbol_starts: Vec<f64>,
    /// Index of analysed symbol 0 counted from the symbol at [`ChannelParams::phase_origin`]
    /// (negative when the analysis starts before it; 0 by default).
    pub first_symbol: i64,
    /// O-42 results computed when first needed and kept with the analysis (blind track,
    /// references, running gains); empty in a clone.
    #[serde(skip)]
    pub(crate) eq_cache: EqCache,
}

/// O-30…O-36: per-symbol FFT of the channels (see the module docs). `real`: the prepared
/// signal came from a real record.
pub fn analyze_channels(
    z: &[Complex32],
    sr: f64,
    real: bool,
    p: &ChannelParams,
    progress: Progress<'_>,
) -> Result<ChannelAnalysis, OpError> {
    if p.lu < 4 || p.ls.is_nan() || p.ls <= p.lu as f64 || sr.is_nan() || sr <= 0.0 {
        return Err(OpError::Invalid("need LU ≥ 4 and LS > LU".into()));
    }
    let lu = p.lu;
    let fft = FftPlanner::<f64>::new().plan_fft_forward(lu);
    let grid = Grid::new(lu, p.lu_frac);
    // The first symbol whose FFT window starts at or after `first_sample` (the samples
    // before it only feed the interpolation of a fractional grid).
    let from = if p.first_sample.is_finite() {
        p.first_sample.max(0.0)
    } else {
        0.0
    };
    let first = (p.timing - p.backoff - from).div_euclid(p.ls);
    let mut t0 = p.timing - first * p.ls;
    while t0 - p.backoff < from
        || grid
            .window(z.len(), t0, p.backoff)
            .is_some_and(|(s, _)| s < from - 1e-9)
    {
        t0 += p.ls;
    }
    let mut starts = Vec::new();
    for k in 0..p.max_symbols.max(1) {
        let u = t0 + k as f64 * p.ls;
        if grid.window(z.len(), u, p.backoff).is_none() {
            break;
        }
        starts.push(u);
    }
    if starts.len() < 2 {
        return Err(OpError::Invalid(
            "fewer than 2 symbols in the fragment".into(),
        ));
    }
    let nsym = starts.len();
    // (+1e-9: a remainder an ulp below 0 at a fractional LS is still this symbol.)
    let first_symbol = ((t0 - p.backoff - p.phase_origin) / p.ls + 1e-9).floor() as i64;
    // The channels are found on the symbols from the one at the phase origin (O-41: an
    // analysis that starts earlier, e.g. with a noise lead-in, keeps the channel set).
    let skip = usize::try_from(-first_symbol)
        .ok()
        .filter(|&s| s + 2 <= nsym)
        .unwrap_or(0);
    let occupancy = occupancy(
        z,
        sr,
        lu,
        p.lu_frac,
        p.ls,
        starts[skip],
        p.offset_hz,
        (nsym - skip).min(200),
        real,
        p.band,
        p.lg,
    );
    let (lo, hi) = p.bins.unwrap_or_else(|| {
        let lo = (occupancy.first_bin - 2).max(-((lu / 2) as i64));
        let hi = (occupancy.last_bin + 2).min(lu.div_ceil(2) as i64 - 1);
        (lo, hi)
    });
    let (lo, hi) = (lo.min(hi), lo.max(hi));
    let nbins = (hi - lo + 1) as usize;
    let rot = C64::from_polar(1.0, -p.rotation);
    let mut values = vec![Complex32::new(0.0, 0.0); nsym * nbins];
    let mut buf = Vec::with_capacity(lu);
    let mut buf2 = Vec::with_capacity(lu);
    // Noise per bin (modulation-independent): a second FFT window starting `dsh` samples
    // earlier, still inside the CP, sees the same channel values up to a fixed rotation per
    // bin; their difference after a per-bin regression is noise from 2·dsh samples only.
    let dsh = ((p.lg as f64 - p.backoff) * 0.5).floor();
    let backoff2 = p.backoff + dsh;
    let mut nacc = vec![(C64::new(0.0, 0.0), 0.0f64, 0.0f64); nbins];
    let mut nused = 0usize;
    let mut dgrid = 0.0;
    for (k, &u) in starts.iter().enumerate() {
        let (s, d) = grid.window(z.len(), u, p.backoff).expect("checked");
        grid.fft(z, s, sr, p.offset_hz, p.phase_origin, &fft, &mut buf);
        let second = (dsh >= 1.0)
            .then(|| grid.window(z.len(), u, backoff2))
            .flatten();
        if let Some((s2, _)) = second {
            grid.fft(z, s2, sr, p.offset_hz, p.phase_origin, &fft, &mut buf2);
            dgrid = (s - s2) / grid.step;
            nused += 1;
        }
        for j in 0..nbins {
            let b = lo + j as i64;
            let raw = buf[bin_index(b, lu)];
            if second.is_some() {
                let v2 = buf2[bin_index(b, lu)];
                let a = &mut nacc[j];
                a.0 += raw * v2.conj();
                a.1 += raw.norm_sqr();
                a.2 += v2.norm_sqr();
            }
            let v = raw * C64::from_polar(1.0, TAU * b as f64 * d / lu as f64) * rot;
            values[k * nbins + j] = Complex32::new(v.re as f32, v.im as f32);
        }
        if k % 256 == 255 && progress(0.6 * k as f32 / nsym as f32).is_break() {
            return Err(OpError::Cancelled);
        }
    }
    let noise_power: Vec<f64> = nacc
        .iter()
        .map(|&(c, p1, p2)| {
            if nused < 8 || dgrid < 0.5 || p2 <= 0.0 {
                return f64::NAN;
            }
            let res = (p1 - c.norm_sqr() / p2).max(0.0) / nused as f64;
            res * lu as f64 / (2.0 * dgrid)
        })
        .collect();
    let channel_bins: Vec<i64> = (0..occupancy.power_db.len())
        .filter(|&i| occupancy.occupied[i])
        .map(|i| occupancy.bin0 + i as i64)
        .filter(|b| (lo..=hi).contains(b))
        .collect();
    // Channels at the H band edges: the difference window collects noise from beyond the
    // band, where the filter removed it, so N reads low there; floor it at the filter's noise
    // gain over the bin times the median N of the channels.
    let mut noise_power = noise_power;
    if let Some((blo, bhi)) = p.band {
        let mut ns: Vec<f64> = channel_bins
            .iter()
            .map(|&b| noise_power[(b - lo) as usize])
            .filter(|v| v.is_finite())
            .collect();
        ns.sort_by(f64::total_cmp);
        if let Some(&med) = ns.get(ns.len() / 2) {
            let bin_hz = sr / p.lu_frac.unwrap_or(lu as f64);
            let (blo, bhi) = (blo.min(bhi), blo.max(bhi));
            for (j, nv) in noise_power.iter_mut().enumerate() {
                let f = (lo + j as i64) as f64 * bin_hz + p.offset_hz;
                if nv.is_finite() && f >= blo - 0.5 * bin_hz && f <= bhi + 0.5 * bin_hz {
                    *nv = nv.max(edge_gain(f, blo, bhi, bin_hz, sr) * med);
                }
            }
        }
    }
    let mut a = ChannelAnalysis {
        params: *p,
        sr,
        real,
        shift: sr / p.lu_frac.unwrap_or(lu as f64),
        nsym,
        bin_lo: lo,
        nbins,
        values,
        noise_power,
        occupancy,
        channel_bins,
        pilots: Vec::new(),
        scattered: None,
        track: None,
        dc_carrier: None,
        service: None,
        modulation: Vec::new(),
        model: PilotModel::A,
        formation: FormationModel::Undetermined,
        first_symbol,
        symbol_starts: starts,
        eq_cache: EqCache::default(),
    };
    if progress(0.7).is_break() {
        return Err(OpError::Cancelled);
    }
    a.detect_pilots();
    if progress(0.8).is_break() {
        return Err(OpError::Cancelled);
    }
    a.detect_service();
    a.detect_scattered();
    a.track = a.pilot_track();
    a.identify();
    a.model = if a.service.is_some() || a.scattered.is_some() {
        PilotModel::C
    } else if !a.pilots.is_empty() {
        PilotModel::B
    } else {
        PilotModel::A
    };
    a.formation = a.formation();
    let _ = progress(1.0);
    Ok(a)
}

/// `max_ω |Σ wₖ e^{−jωk}| / n` of `w` (zero-padded FFT, parabolic refinement); returns
/// `(coherence, ω, phase)`.
pub(crate) fn coherence(w: &[C64]) -> (f64, f64, f64) {
    let n = w.len();
    if n == 0 {
        return (0.0, 0.0, 0.0);
    }
    let len = (4 * n).next_power_of_two().max(16);
    let mut buf: Vec<C64> = w.to_vec();
    buf.resize(len, C64::new(0.0, 0.0));
    FftPlanner::<f64>::new()
        .plan_fft_forward(len)
        .process(&mut buf);
    let (im, _) = buf.iter().enumerate().fold((0, -1.0), |b, (i, v)| {
        let m = v.norm();
        if m > b.1 { (i, m) } else { b }
    });
    let m = |i: usize| buf[i % len].norm();
    let (y0, y1, y2) = (m(im + len - 1), m(im), m(im + 1));
    let den = y0 - 2.0 * y1 + y2;
    let frac = if den.abs() > 1e-300 {
        (0.5 * (y0 - y2) / den).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    let omega = super::wrap(TAU * (im as f64 + frac) / len as f64, TAU);
    // Exact value at the refined ω.
    let s: C64 = w
        .iter()
        .enumerate()
        .map(|(k, v)| v * C64::from_polar(1.0, -omega * k as f64))
        .sum();
    (s.norm() / n as f64, omega, s.arg())
}

/// Coherence of `w` (unit values) at lag `lag`: `|Σ wₖ·w*ₖ₋ₗ| / n` and the rotation per
/// symbol `arg(Σ)/lag` (in `(−π/lag, π/lag]`).
pub(crate) fn lag_coherence(w: &[C64], lag: usize) -> (f64, f64) {
    if lag == 0 || w.len() <= lag {
        return (0.0, 0.0);
    }
    let s: C64 = (lag..w.len()).map(|k| w[k] * w[k - lag].conj()).sum();
    (s.norm() / (w.len() - lag) as f64, s.arg() / lag as f64)
}

/// Scattered pilot carriers `(bin, phase, coherence)` of cycle `p` form a pilot structure:
/// the phases that hold carriers hold similar numbers (max ≤ 2·min) and the carriers sit on
/// a regular grid (≥ 70 % of the gaps between neighbouring carriers equal the commonest gap).
fn scatter_structure(found: &[(i64, usize, f64)], p: usize) -> bool {
    let mut sets = vec![0usize; p];
    for f in found {
        sets[f.1 % p] += 1;
    }
    let used: Vec<usize> = sets.into_iter().filter(|&n| n > 0).collect();
    let lo = used.iter().copied().min().unwrap_or(0);
    let hi = used.iter().copied().max().unwrap_or(0);
    if lo == 0 || hi > 2 * lo {
        return false;
    }
    let mut bins: Vec<i64> = found.iter().map(|f| f.0).collect();
    bins.sort_unstable();
    let gaps: Vec<i64> = bins.windows(2).map(|w| w[1] - w[0]).collect();
    if gaps.is_empty() {
        return false;
    }
    let common = gaps
        .iter()
        .map(|&g| gaps.iter().filter(|&&x| x == g).count())
        .max()
        .unwrap_or(0);
    common * 10 >= gaps.len() * 7
}

/// O-36: the rotation per symbol, rad in (−π, π], from the scattered pilots' value `w_s`
/// (known modulo 2π/p, p odd) and the data's 4th-power value `w_4` (`arg(Σ x_k⁴·x̄_{k−1}⁴)/4`,
/// known modulo π/2) by the Chinese remainder theorem. Two hypotheses on the data: QPSK, BPSK,
/// DQPSK (the rotation ≡ `w_4`) and π/4-DQPSK (its 4th power turns by π every symbol: ≡
/// `w_4 − π/4`). Modulo π/2 the p candidates `w_s + 2πj/p` lie π/(2p) apart and the two
/// hypotheses π/4 apart, so the (candidate, hypothesis) pairs are π/(4p) apart: the nearest
/// pair is taken when it is within a third of that (5° for p = 3) and the runner-up at least
/// twice as far; else `None` (an ambiguous or noisy combination: the rotation stays unknown).
fn crt_rotation(w_s: f64, p: usize, w_4: f64) -> Option<f64> {
    if p == 0 || p.is_multiple_of(2) {
        return None;
    }
    let mut d: Vec<(f64, f64)> = Vec::with_capacity(2 * p);
    for j in 0..p {
        let c = super::wrap(w_s + TAU * j as f64 / p as f64, TAU);
        for h in [w_4, w_4 - PI / 4.0] {
            d.push((super::wrap(c - h, PI / 2.0).abs(), c));
        }
    }
    d.sort_by(|a, b| a.0.total_cmp(&b.0));
    let tol = PI / (4.0 * p as f64) / 3.0;
    (d[0].0 <= tol && d[1].0 >= 2.0 * d[0].0).then_some(d[0].1)
}

fn unit_pow(v: C64, m: i32) -> C64 {
    let a = v.norm();
    if a > 0.0 {
        (v / a).powi(m)
    } else {
        C64::new(0.0, 0.0)
    }
}

impl ChannelAnalysis {
    /// Value of symbol `k`, bin `b`.
    pub fn value(&self, k: usize, b: i64) -> Option<Complex32> {
        if k >= self.nsym || b < self.bin_lo || b >= self.bin_lo + self.nbins as i64 {
            return None;
        }
        Some(self.values[k * self.nbins + (b - self.bin_lo) as usize])
    }

    /// All values of bin `b` (f64).
    pub fn channel(&self, b: i64) -> Vec<C64> {
        (0..self.nsym)
            .filter_map(|k| self.value(k, b).map(c64))
            .collect()
    }

    fn is_service(&self, k: usize) -> bool {
        self.service.is_some_and(|(n, s)| k % n == s)
    }

    /// Constellation of bin `b` (O-31, O-32): every `each`-th symbol from `start_plus`
    /// (`each` ≥ 1), absolute or relative to the previous symbol, normalized by the channel
    /// RMS; symbols `range` (`None` → all).
    pub fn constellation(
        &self,
        b: i64,
        relative: bool,
        each: usize,
        start_plus: usize,
        range: Option<(usize, usize)>,
    ) -> Vec<Complex32> {
        let mut v = self.channel(b);
        if v.is_empty() {
            return Vec::new();
        }
        // Observed in the signal's own model (SA's Mode): a model-B carrier (every channel of
        // a model-B signal, the pilots of a model-C one) turns by 2π·K·b per symbol; removed,
        // the relative constellation keeps its orientation from channel to channel.
        let is_pilot = self.pilots.iter().any(|p| p.bin == b);
        if self.formation == FormationModel::B || (self.formation == FormationModel::C && is_pilot)
        {
            let luf = self.params.lu_frac.unwrap_or(self.params.lu as f64);
            let k = (self.params.ls - luf) / luf;
            if k.is_finite() {
                for (kk, x) in v.iter_mut().enumerate() {
                    let kk = kk as f64 + self.first_symbol as f64;
                    *x *= C64::from_polar(1.0, -TAU * k * b as f64 * kk);
                }
            }
        }
        let rms = (v.iter().map(|x| x.norm_sqr()).sum::<f64>() / v.len() as f64).sqrt();
        let rms = if rms > 0.0 { rms } else { 1.0 };
        let each = each.max(1);
        let (a, e) = range.unwrap_or((0, v.len()));
        (a.min(v.len())..e.min(v.len()))
            .filter(|k| k % each == start_plus % each)
            .filter_map(|k| {
                let x = if relative {
                    if k == 0 {
                        return None;
                    }
                    let p = v[k - 1];
                    let pn = p.norm();
                    if pn <= 0.0 {
                        return None;
                    }
                    v[k] * p.conj() / pn / rms
                } else {
                    v[k] / rms
                };
                Some(Complex32::new(x.re as f32, x.im as f32))
            })
            .collect()
    }

    /// Spectrum (dB, normalized to the strongest bin) of symbol `k` over the stored bins.
    pub fn symbol_db(&self, k: usize) -> Vec<f32> {
        let row = &self.values[k.min(self.nsym - 1) * self.nbins..][..self.nbins];
        let p: Vec<f64> = row.iter().map(|v| f64::from(v.norm_sqr())).collect();
        let m = p.iter().copied().fold(1e-300, f64::max);
        p.iter()
            .map(|&x| (10.0 * (x / m).max(1e-12).log10()) as f32)
            .collect()
    }

    fn detect_pilots(&mut self) {
        let levels: Vec<(i64, f64)> = self
            .channel_bins
            .iter()
            .map(|&b| {
                let v = self.channel(b);
                (
                    b,
                    v.iter().map(|x| x.norm()).sum::<f64>() / v.len().max(1) as f64,
                )
            })
            .collect();
        let mut sorted: Vec<f64> = levels.iter().map(|l| l.1).collect();
        sorted.sort_by(f64::total_cmp);
        let median = sorted
            .get(sorted.len() / 2)
            .copied()
            .unwrap_or(1.0)
            .max(1e-300);
        if self.nsym < 8 {
            return;
        }
        for &(b, lvl) in &levels {
            let w: Vec<C64> = self
                .channel(b)
                .into_iter()
                .map(|v| unit_pow(v, 1))
                .collect();
            let (mut c, mut omega, mut phase) = coherence(&w);
            // A pilot under a drifting frequency offset (ionospheric Doppler, a wandering
            // receiver) is not coherent with one rotation over the whole record, but from
            // symbol to symbol it is (lag 1; data channels give ≈ 0).
            let (c1, w1) = lag_coherence(&w, 1);
            if c1 > c {
                c = c1;
                omega = w1;
                phase = w
                    .iter()
                    .enumerate()
                    .map(|(k, v)| v * C64::from_polar(1.0, -w1 * k as f64))
                    .sum::<C64>()
                    .arg();
            }
            if c >= PILOT_COHERENCE && self.is_dc_carrier(b, lvl / median) {
                self.dc_carrier = Some(b);
            } else if c >= PILOT_COHERENCE {
                self.pilots.push(Pilot {
                    bin: b,
                    coherence: c,
                    omega,
                    phase,
                    boost_db: 20.0 * (lvl / median).log10(),
                });
            }
        }
    }

    /// A coherent channel at the centre of a wide occupied span (≥ DC_SPAN_MIN bins, ±1
    /// bin) and at least 6 dB under the median channel (`rel`: amplitude ratio) is the
    /// residual of a DC null carrier, not a pilot (pilots are boosted or at the data level).
    fn is_dc_carrier(&self, b: i64, rel: f64) -> bool {
        let (lo, hi) = (self.occupancy.first_bin, self.occupancy.last_bin);
        hi - lo + 1 >= DC_SPAN_MIN
            && (2 * b - (lo + hi)).abs() <= 2
            && 20.0 * rel.max(1e-300).log10() <= -6.0
    }

    fn detect_service(&mut self) {
        let data: Vec<i64> = self
            .channel_bins
            .iter()
            .copied()
            .filter(|b| !self.pilots.iter().any(|p| p.bin == *b))
            .collect();
        if data.is_empty() {
            return;
        }
        // Up to 16 channels spread over the band, and each one's neighbour: service symbols
        // are on every channel, so both sets must hold them (a scattered-pilot lattice whose
        // pilot carriers fall on the stride puts every probe in one phase of its cycle, but
        // never a carrier and its neighbour: O-43).
        let step = data.len().div_ceil(16).max(1);
        let unit = |b: i64| -> Vec<C64> {
            self.channel(b)
                .into_iter()
                .map(|v| unit_pow(v, 1))
                .collect()
        };
        let probe: Vec<Vec<C64>> = data.iter().step_by(step).map(|&b| unit(b)).collect();
        let next: Vec<Vec<C64>> = (0..data.len())
            .step_by(step)
            .map(|i| unit(data[(i + 1).min(data.len() - 1)]))
            .collect();
        let median = |set: &[Vec<C64>], n: usize, s: usize| -> f64 {
            let mut cs: Vec<f64> = set
                .iter()
                .map(|w| {
                    let sub: Vec<C64> = w.iter().skip(s).step_by(n).copied().collect();
                    coherence(&sub).0
                })
                .collect();
            cs.sort_by(f64::total_cmp);
            cs[cs.len() / 2]
        };
        for n in 2..=MAX_SERVICE_PERIOD {
            if self.nsym / n < 8 {
                break;
            }
            for s in 0..n {
                if median(&probe, n, s) >= PILOT_COHERENCE
                    && (data.len() < 2 || median(&next, n, s) >= PILOT_COHERENCE)
                {
                    self.service = Some((n, s));
                    return;
                }
            }
        }
    }

    /// Scattered pilots (O-34): for a cycle p = 2…[`MAX_SCATTER_CYCLE`] (the smallest that
    /// fits), the carriers whose symbols `k ≡ s (mod p)` for one phase s are coherent from one
    /// pilot symbol to the next (lag p, insensitive to a drifting offset) while the other
    /// phases are not (< 0.5: data). The coherence threshold is the larger of
    /// [`SCATTER_COHERENCE`] and the level that the n − 1 lag products of random phases exceed
    /// by chance in fewer than 1 of 20 searches over all carriers and phases
    /// (`√(ln(20·T)/(n − 1))`, T tests). The carriers found must form a structure: at least
    /// max(3, 10 % of the channels), every phase of the cycle that holds carriers within a
    /// factor 2 of the others' counts, and a regular bin spacing (≥ 70 % of the gaps equal to
    /// the commonest gap). Not searched when service symbols were found (all channels
    /// coherent in the same symbols) or with fewer than [`SCATTER_MIN_SYMBOLS`] pilot symbols
    /// per carrier (short selections give chance hits). O-43: the carriers found are described
    /// by their lattice ([`lattice_of`]) and the lattice's carriers between the first and the
    /// last found whose most coherent phase is the lattice's are added; when no cycle passes, the pooled lattice search
    /// (`search_lattice`) runs, and lattice carriers coherent in every phase join the fixed
    /// pilots.
    fn detect_scattered(&mut self) {
        if self.service.is_some() {
            return;
        }
        let mut skip: Vec<i64> = self.pilots.iter().map(|p| p.bin).collect();
        skip.extend(self.dc_carrier);
        let cand: Vec<(i64, Vec<C64>)> = self
            .channel_bins
            .iter()
            .filter(|b| !skip.contains(b))
            .map(|&b| {
                (
                    b,
                    self.channel(b)
                        .into_iter()
                        .map(|v| unit_pow(v, 1))
                        .collect(),
                )
            })
            .collect();
        let need = 3usize.max(self.channel_bins.len().div_ceil(10));
        if cand.len() < need {
            return;
        }
        // O-43: bins between the first and the last channel that the occupancy test left out
        // (a weak pilot carrier of a noisy record): marked as lattice carriers inside the
        // pilots' span when they pass the floor test, never used to find the lattice. Only
        // the bins here; their values are read once a bin is in the span on the lattice.
        let holes: Vec<i64> = match (self.channel_bins.first(), self.channel_bins.last()) {
            (Some(&lo), Some(&hi)) => (lo..=hi)
                .filter(|b| !self.channel_bins.contains(b) && !skip.contains(b))
                .collect(),
            _ => Vec::new(),
        };
        for p in 2..=MAX_SCATTER_CYCLE {
            let n = self.nsym / p;
            if n < SCATTER_MIN_SYMBOLS {
                break;
            }
            let tests = (cand.len() * p) as f64;
            let thr = SCATTER_COHERENCE.max(((20.0 * tests).ln() / (n - 1) as f64).sqrt());
            let mut found: Vec<(i64, usize, f64)> = Vec::new();
            for (b, w) in &cand {
                let mut cs: Vec<(f64, usize)> = (0..p)
                    .map(|s| {
                        let sub: Vec<C64> = w.iter().skip(s).step_by(p).copied().collect();
                        (lag_coherence(&sub, 1).0, s)
                    })
                    .collect();
                cs.sort_by(|x, y| y.0.total_cmp(&x.0));
                if cs[0].0 >= thr && cs[1].0 < 0.5 {
                    found.push((*b, cs[0].1, cs[0].0));
                }
            }
            if found.len() < need || !scatter_structure(&found, p) {
                continue;
            }
            let mut c: Vec<f64> = found.iter().map(|f| f.2).collect();
            c.sort_by(f64::total_cmp);
            let mut carriers: Vec<(i64, usize)> = found.iter().map(|f| (f.0, f.1)).collect();
            let lattice = lattice_of(&carriers, p);
            if let Some(l) = lattice {
                // O-43: the lattice's carriers between the first and the last found that
                // missed the per-carrier test (a noisy or faded carrier) are pilots too, when
                // the lattice phase is their most coherent one by more than the noise.
                let lo = carriers.iter().map(|c| c.0).min().unwrap_or(0);
                let hi = carriers.iter().map(|c| c.0).max().unwrap_or(0);
                // The lattice carriers of the span `(bin, contrast, eligible)` for the
                // bridging of weak carriers (`scatter::bridge_weak`).
                let mut info: Vec<(i64, f64, bool)> = Vec::new();
                let mut mk: Vec<bool> = Vec::new();
                let mut phs: Vec<usize> = Vec::new();
                // Lattice bins of the span that the occupancy test left out of the channels
                // (a weak pilot carrier of a noisy record) are tried as well.
                let hole_vals: Vec<(i64, Vec<C64>)> = holes
                    .iter()
                    .filter(|&&b| b > lo && b < hi && l.phase_of(b, p).is_some())
                    .map(|&b| {
                        (
                            b,
                            self.channel(b)
                                .into_iter()
                                .map(|v| unit_pow(v, 1))
                                .collect(),
                        )
                    })
                    .collect();
                let mut span: Vec<&(i64, Vec<C64>)> = cand.iter().chain(&hole_vals).collect();
                span.sort_by_key(|c| c.0);
                for (b, w) in span {
                    if *b < lo || *b > hi {
                        continue;
                    }
                    let Some(ph) = l.phase_of(*b, p) else {
                        continue;
                    };
                    if carriers.iter().any(|c| c.0 == *b) {
                        info.push((*b, 1.0, true));
                        mk.push(true);
                        phs.push(ph);
                        continue;
                    }
                    // Only when the lattice phase is the carrier's most coherent one.
                    let cs: Vec<f64> = (0..p)
                        .map(|s| {
                            let sub: Vec<C64> = w.iter().skip(s).step_by(p).copied().collect();
                            lag_coherence(&sub, 1).0
                        })
                        .collect();
                    // ... and stands out of the other phases beyond the noise (max(3σ₀, 0.2),
                    // `scatter::mark_floor`): a data carrier in a gap of the pilots is not
                    // marked.
                    let others = (cs.iter().sum::<f64>() - cs[ph]) / (p - 1) as f64;
                    let top = (0..p).all(|t| t == ph || cs[t] < cs[ph]);
                    let x = cs[ph] - others;
                    let eligible = top
                        && cs[ph] >= scatter::BRIDGE_MIN_COHERENCE
                        && self.channel_bins.contains(b);
                    info.push((*b, x, eligible));
                    mk.push(top && x > scatter::mark_floor(self.nsym / p));
                    phs.push(ph);
                }
                // ... or more than 3σ₀ between two marked lattice neighbours.
                scatter::bridge_weak(
                    &info,
                    l.carrier_step,
                    scatter::noise_allowance(self.nsym / p),
                    &mut mk,
                );
                for ((&(b, _, _), &m), &ph) in info.iter().zip(&mk).zip(&phs) {
                    if m && !carriers.iter().any(|c| c.0 == b) {
                        carriers.push((b, ph));
                    }
                }
                carriers.sort_unstable();
            }
            let mut sp = ScatteredPilots {
                cycle: p,
                lattice,
                carriers,
                coherence: c[c.len() / 2],
                boost_db: 0.0,
                pooled: false,
            };
            sp.boost_db = self.scatter_boost_db(&sp);
            self.scattered = Some(sp);
            return;
        }
        // O-43: no carrier passed on its own; the pooled lattice search.
        if let Some((sp, fixed)) = self.search_lattice(&cand, &holes, need) {
            self.pilots.extend(fixed);
            self.pilots.sort_by_key(|p| p.bin);
            self.scattered = Some(sp);
        }
    }

    /// Rotation per symbol of the channel values with scattered pilots alone and the grid
    /// rotation unknown (O-36), rad in (−π, π]: the scattered pilots' increments over their
    /// cycle p give it modulo 2π/p, the data's 4th power from symbol to symbol modulo π/2
    /// (QPSK-like) or π/2 off by π/4 (π/4-DQPSK); [`crt_rotation`] combines them. `None`
    /// without scattered pilots, with an even p, when the data's 4th power is not coherent
    /// (< 0.3) or the combination is ambiguous.
    fn scattered_rotation(&self) -> Option<f64> {
        let s = self.scattered.as_ref()?;
        let p = s.cycle.max(1);
        if p % 2 == 0 {
            return None;
        }
        let nk = self.nsym;
        let mut sp = C64::new(0.0, 0.0);
        for &(b, ph) in &s.carriers {
            let ks: Vec<usize> = (ph..nk).step_by(p).collect();
            for w in ks.windows(2) {
                if let (Some(a), Some(c)) = (self.value(w[1], b), self.value(w[0], b)) {
                    sp += c64(a) * c64(c).conj();
                }
            }
        }
        if sp.norm() <= 0.0 {
            return None;
        }
        let w_s = sp.arg() / p as f64;
        // The data's 4th power from symbol to symbol (both symbols data).
        let mut s4 = C64::new(0.0, 0.0);
        let mut n4 = 0usize;
        for &b in &self.channel_bins {
            for k in 1..nk {
                if s.is_pilot(b, k) || s.is_pilot(b, k - 1) {
                    continue;
                }
                if let (Some(a), Some(c)) = (self.value(k, b), self.value(k - 1, b)) {
                    s4 += unit_pow(c64(a), 4) * unit_pow(c64(c), 4).conj();
                    n4 += 1;
                }
            }
        }
        if n4 == 0 || s4.norm() / (n4 as f64) < 0.3 {
            return None;
        }
        crt_rotation(w_s, p, s4.arg() / 4.0)
    }

    /// Pilot symbols of every pilot carrier: `(bin, symbols)` — the continuous pilots in every
    /// symbol, the scattered ones in their own.
    fn pilot_symbols(&self) -> Vec<(i64, Vec<usize>)> {
        let mut out: Vec<(i64, Vec<usize>)> = self
            .pilots
            .iter()
            .map(|p| (p.bin, (0..self.nsym).collect()))
            .collect();
        if let Some(s) = &self.scattered {
            let p = s.cycle.max(1);
            for &(b, ph) in &s.carriers {
                out.push((b, (ph..self.nsym).step_by(p).collect()));
            }
        }
        out
    }

    /// O-36 phase tracking by the pilots ([`PilotTrack`]): (1) the phase increments of every
    /// pilot carrier between its pilot symbols give per symbol a rotation `a_k + c_k·(b − b̄)`
    /// (weighted least squares over the increments within ±[`TRACK_HALF`] symbols; `c = 0`
    /// with the pilots on one bin), integrated to `α_k`, `β_k`; (2) twice, the residual phase
    /// of every pilot value against its carrier's mean (anchored: no random walk) refits
    /// `α_k`, `β_k`; (3) with dense pilots, the residual of every pilot carrier (smoothed over
    /// ±2 pilot symbols, interpolated between them) and, for a carrier without pilots, the
    /// mean of the pilot carriers within 2 bins on both sides. `None` without pilots or with
    /// fewer than 8 symbols.
    fn pilot_track(&self) -> Option<PilotTrack> {
        let ps = self.pilot_symbols();
        let nk = self.nsym;
        if ps.is_empty() || nk < 8 {
            return None;
        }
        let bins: Vec<i64> = ps.iter().map(|p| p.0).collect();
        let b_ref = bins.iter().sum::<i64>() as f64 / bins.len() as f64;
        // The known grid rotation (channels m bins off the modem's grid: 2π·m·K per symbol)
        // and the continuous pilots' mean rotation are removed first, so that the increments
        // of the scattered pilots over their cycle (and of the pilots at a rotation near π)
        // stay unambiguous; the continuous pilots' rotation is added back to α at the end.
        let rotation = self.params.symbol_rotation.unwrap_or(0.0);
        let w_cont = {
            let s: C64 = self
                .pilots
                .iter()
                .flat_map(|p| {
                    (1..nk).filter_map(move |k| {
                        let (Some(a), Some(b)) = (self.value(k, p.bin), self.value(k - 1, p.bin))
                        else {
                            return None;
                        };
                        Some(c64(a) * c64(b).conj())
                    })
                })
                .sum();
            if s.norm() > 0.0 {
                super::wrap(s.arg() - rotation, TAU)
            } else if self.params.symbol_rotation.is_none() {
                self.scattered_rotation().unwrap_or(0.0)
            } else {
                0.0
            }
        };
        let w0 = rotation + w_cont;
        let value = |k: usize, b: i64| {
            self.value(k, b)
                .map(|v| c64(v) * C64::from_polar(1.0, -w0 * k as f64))
        };
        let spread = bins.iter().any(|&b| b != bins[0]);
        // Weighted fit of y = a + c·(b − b_ref) over rows (b, y, w); c = 0 without spread.
        let fit = |rows: &[(f64, f64, f64)]| -> Option<(f64, f64)> {
            let sw: f64 = rows.iter().map(|r| r.2).sum();
            if sw <= 0.0 {
                return None;
            }
            let mx = rows.iter().map(|r| r.2 * r.0).sum::<f64>() / sw;
            let my = rows.iter().map(|r| r.2 * r.1).sum::<f64>() / sw;
            let sxx: f64 = rows.iter().map(|r| r.2 * (r.0 - mx).powi(2)).sum();
            let c = if spread && sxx > 1e-9 * sw {
                rows.iter()
                    .map(|r| r.2 * (r.0 - mx) * (r.1 - my))
                    .sum::<f64>()
                    / sxx
            } else {
                0.0
            };
            Some((my - c * mx, c))
        };
        // (1) Increments, attributed to every step they span.
        let mut steps: Vec<Vec<(f64, f64, f64)>> = vec![Vec::new(); nk];
        for (b, ks) in &ps {
            let x = *b as f64 - b_ref;
            for w in ks.windows(2) {
                let (k1, k2) = (w[0], w[1]);
                let (Some(v1), Some(v2)) = (value(k1, *b), value(k2, *b)) else {
                    continue;
                };
                let d = v2 * v1.conj();
                if d.norm() <= 0.0 {
                    continue;
                }
                let r = d.arg() / (k2 - k1) as f64;
                for s in steps.iter_mut().take(k2 + 1).skip(k1 + 1) {
                    s.push((x, r, d.norm()));
                }
            }
        }
        let mut alpha = vec![0.0f64; nk];
        let mut beta = vec![0.0f64; nk];
        let (mut a_acc, mut c_acc) = (0.0, 0.0);
        for k in 1..nk {
            let lo = k.saturating_sub(TRACK_HALF).max(1);
            let hi = (k + TRACK_HALF + 1).min(nk);
            let rows: Vec<(f64, f64, f64)> = steps[lo..hi].iter().flatten().copied().collect();
            if let Some((a, c)) = fit(&rows) {
                a_acc += a;
                c_acc += c;
            }
            alpha[k] = a_acc;
            beta[k] = c_acc;
        }
        // (2) Anchored refits.
        let corr =
            |alpha: &[f64], beta: &[f64], k: usize, b: i64| alpha[k] + beta[k] * (b as f64 - b_ref);
        for _ in 0..2 {
            let mut res: Vec<Vec<(f64, f64, f64)>> = vec![Vec::new(); nk];
            for (b, ks) in &ps {
                let vals: Vec<(usize, C64)> = ks
                    .iter()
                    .filter_map(|&k| {
                        value(k, *b)
                            .map(|v| (k, v * C64::from_polar(1.0, -corr(&alpha, &beta, k, *b))))
                    })
                    .collect();
                let m: C64 = vals.iter().map(|v| v.1).sum();
                if m.norm() <= 0.0 {
                    continue;
                }
                for (k, v) in vals {
                    if v.norm() > 0.0 {
                        res[k].push((*b as f64 - b_ref, (v * m.conj()).arg(), v.norm_sqr()));
                    }
                }
            }
            let mut da = vec![0.0f64; nk];
            let mut dc = vec![0.0f64; nk];
            for k in 0..nk {
                let lo = k.saturating_sub(TRACK_HALF);
                let hi = (k + TRACK_HALF + 1).min(nk);
                let rows: Vec<(f64, f64, f64)> = res[lo..hi].iter().flatten().copied().collect();
                if let Some((a, c)) = fit(&rows) {
                    da[k] = a;
                    dc[k] = c;
                }
            }
            for k in 0..nk {
                alpha[k] += da[k];
                beta[k] += dc[k];
            }
        }
        // (3) Per-carrier residuals with dense pilots.
        let mut own: Vec<(i64, Vec<f64>)> = Vec::new();
        for (b, ks) in &ps {
            if ks.len() < 8 {
                continue;
            }
            let vals: Vec<C64> = ks
                .iter()
                .map(|&k| {
                    value(k, *b).map_or(C64::new(0.0, 0.0), |v| {
                        v * C64::from_polar(1.0, -corr(&alpha, &beta, k, *b))
                    })
                })
                .collect();
            let m: C64 = vals.iter().sum();
            if m.norm() <= 0.0 {
                continue;
            }
            let mu = m / m.norm();
            // Smoothed over ±2 pilot symbols, unwrapped.
            let n = vals.len();
            let mut ph = Vec::with_capacity(n);
            let mut prev = 0.0f64;
            for i in 0..n {
                let s: C64 = vals[i.saturating_sub(2)..(i + 3).min(n)]
                    .iter()
                    .sum::<C64>()
                    * mu.conj();
                let a = if s.norm() > 0.0 { s.arg() } else { prev };
                let a = prev + super::wrap(a - prev, TAU);
                ph.push(a);
                prev = a;
            }
            // Linear interpolation between the pilot symbols.
            let mut full = vec![0.0f64; nk];
            for (k, f) in full.iter_mut().enumerate() {
                let j = ks.partition_point(|&x| x <= k);
                *f = if j == 0 {
                    ph[0]
                } else if j >= n {
                    ph[n - 1]
                } else {
                    let (k1, k2) = (ks[j - 1] as f64, ks[j] as f64);
                    let t = (k as f64 - k1) / (k2 - k1);
                    ph[j - 1] + t * (ph[j] - ph[j - 1])
                };
            }
            own.push((*b, full));
        }
        let mut residual: Vec<(i64, Vec<f64>)> = Vec::new();
        for &b in &self.channel_bins {
            if let Some(o) = own.iter().find(|o| o.0 == b) {
                residual.push(o.clone());
                continue;
            }
            let near = |dir: i64| (1..=2).find_map(|d| own.iter().find(|o| o.0 == b + dir * d));
            if let (Some(l), Some(h)) = (near(-1), near(1)) {
                let v: Vec<f64> =
                    l.1.iter()
                        .zip(&h.1)
                        .map(|(x, y)| (C64::from_polar(1.0, *x) + C64::from_polar(1.0, *y)).arg())
                        .collect();
                residual.push((b, v));
            }
        }
        for (k, a) in alpha.iter_mut().enumerate() {
            *a += w_cont * k as f64;
        }
        Some(PilotTrack {
            alpha,
            beta,
            b_ref,
            residual,
            rotation,
        })
    }

    /// O-36 frequency track of the pilots: the residual offset (bin 0's rotation, so a timing
    /// drift does not count) over the whole record and in blocks of about one second (Br
    /// symbols, at least 8) — a drifting offset (ionospheric Doppler) shows as a spread of
    /// the blocks. A block whose pilots are missing or not coherent after the tracking (a
    /// preamble, a deep fade: fewer than 80 % of its pilot values at half their carrier's
    /// median magnitude or more, or a mean coherence of the pilot carriers below
    /// [`TRACK_BLOCK_COHERENCE`]) is left out. `None` without pilot tracking. Without the
    /// grid rotation ([`ChannelParams::symbol_rotation`], from ADP) the values hold an
    /// unknown constant m·K·Br (`rotation_known` false): only the changes over the record are
    /// meaningful, and only with fixed pilots (`None` with scattered pilots alone: their
    /// increments over a cycle alias when that rotation nears π/cycle).
    pub fn pilot_frequency_track(&self) -> Option<PilotFrequencyTrack> {
        if self.params.symbol_rotation.is_none() && self.pilots.is_empty() {
            return None;
        }
        let t = self.track.as_ref()?;
        let br = self.sr / self.params.ls;
        let n = t.alpha.len();
        let mean_hz = t.frequency(0, n, br)?;
        let block = (br.round() as usize).max(8);
        let ps = self.pilot_symbols();
        // Median magnitude of every pilot carrier over the record.
        let med: Vec<f64> = ps
            .iter()
            .map(|(b, ks)| {
                let mut m: Vec<f64> = ks
                    .iter()
                    .filter_map(|&k| self.value(k, *b).map(|v| f64::from(v.norm())))
                    .collect();
                m.sort_by(f64::total_cmp);
                m.get(m.len() / 2).copied().unwrap_or(0.0)
            })
            .collect();
        let coherent = |a: usize, e: usize| {
            let (mut sum, mut cnt, mut present, mut all) = (0.0f64, 0usize, 0usize, 0usize);
            for ((b, ks), &md) in ps.iter().zip(&med) {
                let v: Vec<C64> = ks
                    .iter()
                    .filter(|&&k| k >= a && k < e)
                    .filter_map(|&k| self.tracked_value(k, *b).map(c64))
                    .collect();
                all += v.len();
                present += v.iter().filter(|x| x.norm() >= 0.5 * md).count();
                let mag: f64 = v.iter().map(|x| x.norm()).sum();
                if v.len() >= 2 && mag > 0.0 {
                    sum += v.iter().sum::<C64>().norm() / mag;
                    cnt += 1;
                }
            }
            cnt > 0 && sum / cnt as f64 >= TRACK_BLOCK_COHERENCE && present * 10 >= all * 8
        };
        let blocks: Vec<(usize, f64)> = (0..n)
            .step_by(block)
            .filter(|&a| a + block / 2 <= n && coherent(a, (a + block).min(n)))
            .filter_map(|a| t.frequency(a, (a + block).min(n), br).map(|f| (a, f)))
            .collect();
        let (min_hz, max_hz) = blocks
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), b| {
                (lo.min(b.1), hi.max(b.1))
            });
        let first_hz = blocks.first().map_or(mean_hz, |b| b.1);
        let last_hz = blocks.last().map_or(mean_hz, |b| b.1);
        Some(PilotFrequencyTrack {
            mean_hz,
            rotation_known: self.params.symbol_rotation.is_some(),
            block,
            min_hz: if min_hz.is_finite() { min_hz } else { mean_hz },
            max_hz: if max_hz.is_finite() { max_hz } else { mean_hz },
            first_hz,
            last_hz,
            blocks,
        })
    }

    /// Value of symbol `k`, bin `b` with the pilot phase tracking removed (O-36; the raw value
    /// without pilots).
    pub fn tracked_value(&self, k: usize, b: i64) -> Option<Complex32> {
        let v = self.value(k, b)?;
        Some(match &self.track {
            Some(t) => {
                let x = c64(v) * C64::from_polar(1.0, -t.phase(k, b));
                Complex32::new(x.re as f32, x.im as f32)
            }
            None => v,
        })
    }

    /// What is known of the rotation per symbol of the channel values: `(full, fourth)` —
    /// `full` when [`ChannelParams::symbol_rotation`] is given (removed before the tests);
    /// `fourth` also when 4K is an integer (K = 1/4, 1/2, 3/4: the lattice rotation 2π·m·K
    /// is then a multiple of π/2 for every m, invisible in the 4th power).
    fn rotation_known(&self) -> (bool, bool) {
        let p = &self.params;
        if p.symbol_rotation.is_some() {
            return (true, true);
        }
        let lu = p.lu_frac.unwrap_or(p.lu as f64);
        let k4 = 4.0 * (p.ls - lu) / lu;
        // Worst case over |m| ≤ LU/2: 4·m·ΔK below 1/8 of a turn.
        let fourth = (k4 - k4.round()).abs() * 0.5 * lu < 0.125;
        (false, fourth)
    }

    /// Channel `b` lies within about a bin of a band edge: the band filter's noise gain over
    /// its bin is below [`CUT_GAIN`] (H band, or the analytic filter's edges of a real record).
    fn cut_by_band_edge(&self, b: i64) -> bool {
        let f = b as f64 * self.shift + self.params.offset_hz;
        let band = self.params.band.or_else(|| {
            self.real.then(|| {
                let w = self.sr * sa_dsp::detect::DEFAULT_TRANSITION_FRACTION;
                (0.75 * w, 0.5 * self.sr - 0.75 * w)
            })
        });
        band.is_some_and(|(lo, hi)| {
            edge_gain(f, lo.min(hi), lo.max(hi), self.shift, self.sr) < CUT_GAIN
        })
    }

    fn identify(&mut self) {
        let (rot_full, rot4) = self.rotation_known();
        let levels: Vec<f64> = self
            .channel_bins
            .iter()
            .map(|&b| {
                let v = self.channel(b);
                v.iter().map(|x| x.norm_sqr()).sum::<f64>() / v.len().max(1) as f64
            })
            .collect();
        let mut sorted = levels.clone();
        sorted.sort_by(f64::total_cmp);
        let median = sorted
            .get(sorted.len() / 2)
            .copied()
            .unwrap_or(1.0)
            .max(1e-300);
        // Gain normalisation for the amplitude statistics (fading, AGC): every symbol by the
        // mean power of the data channels in it (exact for a flat gain), and with few data
        // channels (< 16, the per-symbol mean of QAM powers would be noisy) every channel by
        // its own mean power over ±12 symbols as well. The phase tests use unit values and
        // need none.
        let data_bins: Vec<i64> = self
            .channel_bins
            .iter()
            .copied()
            .filter(|b| !self.pilots.iter().any(|p| p.bin == *b))
            .collect();
        let nk = self.nsym;
        let mut gain = vec![0.0f64; nk];
        for &b in &data_bins {
            for (g, v) in gain.iter_mut().zip(self.channel(b)) {
                *g += v.norm_sqr();
            }
        }
        let gmean = gain.iter().sum::<f64>() / nk.max(1) as f64;
        for g in gain.iter_mut() {
            *g = if gmean > 0.0 && *g > 0.0 {
                *g / gmean
            } else {
                1.0
            };
        }
        let few = data_bins.len() < 16;
        const HALF_WINDOW: usize = 12;
        let mut out = Vec::with_capacity(self.channel_bins.len());
        for (i, &b) in self.channel_bins.iter().enumerate() {
            let all = self.channel(b);
            // Gain G_k of every symbol of this channel.
            let g: Vec<f64> = if few {
                let p: Vec<f64> = all
                    .iter()
                    .zip(&gain)
                    .map(|(v, g)| v.norm_sqr() / g)
                    .collect();
                let pm = p.iter().sum::<f64>() / p.len().max(1) as f64;
                let mut pre = vec![0.0f64; p.len() + 1];
                for (k, x) in p.iter().enumerate() {
                    pre[k + 1] = pre[k] + x;
                }
                (0..p.len())
                    .map(|k| {
                        let (lo, hi) = (
                            k.saturating_sub(HALF_WINDOW),
                            (k + HALF_WINDOW + 1).min(p.len()),
                        );
                        let w = (pre[hi] - pre[lo]) / (hi - lo) as f64;
                        if pm > 0.0 && w > 0.0 {
                            gain[k] * w / pm
                        } else {
                            gain[k]
                        }
                    })
                    .collect()
            } else {
                gain.clone()
            };
            // Symbols of the data: not service symbols, not the carrier's scattered pilots.
            let pilot_sym = |k: usize| {
                self.is_service(k) || self.scattered.as_ref().is_some_and(|s| s.is_pilot(b, k))
            };
            let keep: Vec<usize> = (0..all.len()).filter(|k| !pilot_sym(*k)).collect();
            let v: Vec<C64> = keep.iter().map(|&k| all[k]).collect();
            let mags: Vec<f64> = v.iter().map(|x| x.norm()).collect();
            let mean = mags.iter().sum::<f64>() / mags.len().max(1) as f64;
            let var =
                mags.iter().map(|m| (m - mean).powi(2)).sum::<f64>() / mags.len().max(1) as f64;
            let dispersion = if mean > 0.0 { var.sqrt() / mean } else { 0.0 };
            let ms = [1, 2, 4, 8];
            // Phase statistics of the values `vals` (all symbols of the channel).
            let phase_stats = |vals: &[C64]| {
                let mut abs_coh = [0.0; 4];
                let mut abs_omega = [0.0; 4];
                let mut rel_coh = [0.0; 4];
                let mut rel4_phase: f64 = 0.0;
                let v: Vec<C64> = keep.iter().map(|&k| vals[k]).collect();
                // Relative values of consecutive symbols (both data symbols).
                let rel: Vec<C64> = (1..vals.len())
                    .filter(|&k| !pilot_sym(k) && !pilot_sym(k - 1))
                    .map(|k| vals[k] * vals[k - 1].conj())
                    .collect();
                for (j, &m) in ms.iter().enumerate() {
                    let w: Vec<C64> = v.iter().map(|x| unit_pow(*x, m)).collect();
                    let (c, om, _) = coherence(&w);
                    abs_coh[j] = c;
                    abs_omega[j] = om;
                    let r: C64 = rel.iter().map(|x| unit_pow(*x, m)).sum();
                    rel_coh[j] = r.norm() / rel.len().max(1) as f64;
                    if m == 4 {
                        rel4_phase = r.arg();
                    }
                }
                (abs_coh, abs_omega, rel_coh, rel4_phase)
            };
            let (mut abs_coh, mut abs_omega, mut rel_coh, mut rel4_phase) = phase_stats(&all);
            let mut tracked = false;
            // With pilots, the values with the pilot phase tracking removed (O-36): a
            // drifting offset, a timing drift and fading turn the constellation of a coherent
            // modulation over a long record; the steadier of the two views is judged (the
            // tracking does not suit every pilot model, e.g. continuous carriers of model B).
            if self.track.is_some() {
                let tv: Vec<C64> = (0..self.nsym)
                    .filter_map(|k| self.tracked_value(k, b).map(c64))
                    .collect();
                let t = phase_stats(&tv);
                let best = |c: &[f64; 4]| c[1].max(c[2]).max(c[3]);
                if best(&t.0) > best(&abs_coh) {
                    (abs_coh, abs_omega, rel_coh, rel4_phase) = t;
                    tracked = true;
                }
            }
            // Noise-aware statistics of the gain-normalised powers x_k = |v_k|²/G_k with the
            // noise N/G_k: S, the signal's fourth moment and its standard error.
            let noise = self
                .noise_power
                .get((b - self.bin_lo) as usize)
                .copied()
                .unwrap_or(f64::NAN);
            let n = keep.len().max(1) as f64;
            let xs: Vec<f64> = keep.iter().map(|&k| all[k].norm_sqr() / g[k]).collect();
            let m2 = xs.iter().sum::<f64>() / n;
            let m4 = xs.iter().map(|x| x * x).sum::<f64>() / n;
            let n1 = keep.iter().map(|&k| noise / g[k]).sum::<f64>() / n;
            let n2 = keep.iter().map(|&k| (noise / g[k]).powi(2)).sum::<f64>() / n;
            let sig = m2 - n1;
            // Not measurable (no noise estimate): SNR and κ are NaN ("n/a").
            let (snr, kurtosis, kurtosis_se) = if noise.is_finite() && noise >= 0.0 && sig > 0.0 {
                let k = (m4 - 4.0 * sig * n1 - 2.0 * n2) / (sig * sig);
                let v4 = xs.iter().map(|x| (x * x - m4).powi(2)).sum::<f64>() / n;
                (sig / n1, k, (v4 / n).sqrt() / (sig * sig))
            } else if noise.is_finite() {
                (0.0, f64::NAN, f64::NAN)
            } else {
                (f64::NAN, f64::NAN, f64::NAN)
            };
            // Known rotation per symbol (carrier off the grid): remove it from the M-th power
            // rotations (the tracked values are already without it).
            if let Some(r) = self.params.symbol_rotation.filter(|_| !tracked) {
                for (w, m) in abs_omega.iter_mut().zip([1.0, 2.0, 4.0, 8.0]) {
                    *w = super::wrap(*w - m * r, TAU);
                }
                rel4_phase = super::wrap(rel4_phase - 4.0 * r, TAU);
            }
            let pilot = self.pilots.iter().any(|p| p.bin == b);
            let modulation = classify(
                pilot,
                &abs_coh,
                &abs_omega,
                &rel_coh,
                rel4_phase,
                (rot_full, rot4),
                snr,
                kurtosis,
                kurtosis_se,
                mags.len(),
            );
            // A channel cut by the band edge (H band, or the analytic filter of a real record
            // near 0 Hz / SR/2) is mixed with its neighbours by the filter: its points do not
            // show its modulation (amplitude rings, lost phase structure) — Unknown.
            let modulation = if self.dc_carrier == Some(b) {
                ChannelMod::Carrier
            } else if modulation != ChannelMod::Pilot && self.cut_by_band_edge(b) {
                ChannelMod::Unknown
            } else {
                modulation
            };
            out.push(ChannelId {
                bin: b,
                modulation,
                dispersion,
                abs_coh,
                abs_omega,
                rel_coh,
                rel4_phase,
                level_db: 10.0 * (levels[i] / median).log10(),
                snr_db: 10.0 * snr.log10(),
                kurtosis,
                kurtosis_se,
                values: keep.len(),
                tracked,
            });
        }
        self.modulation = out;
    }

    /// Modulation of the data channels: the statistics pooled over the channels of the most
    /// common identified class and the unidentified ones (coherences averaged, κ averaged
    /// with the pooled standard error `√Σse²/n`, median SNR) and classified again — more
    /// power than any single channel (e.g. a 10 s DRM at 10 dB). Falls back to the most
    /// common per-channel class when the pooled test is undecided.
    pub fn dominant_modulation(&self) -> Option<ChannelMod> {
        let data: Vec<&ChannelId> = self
            .modulation
            .iter()
            .filter(|c| !matches!(c.modulation, ChannelMod::Pilot | ChannelMod::Carrier))
            .collect();
        let mut counts: Vec<(ChannelMod, usize)> = Vec::new();
        for m in data.iter().map(|c| c.modulation) {
            match counts.iter_mut().find(|c| c.0 == m) {
                Some(c) => c.1 += 1,
                None => counts.push((m, 1)),
            }
        }
        let majority = counts.iter().max_by_key(|c| c.1).map(|c| c.0);
        let known = counts
            .iter()
            .filter(|c| c.0 != ChannelMod::Unknown)
            .max_by_key(|c| c.1)
            .map(|c| c.0);
        let pool: Vec<&&ChannelId> = data
            .iter()
            .filter(|c| {
                known.is_none_or(|k| c.modulation == k || c.modulation == ChannelMod::Unknown)
            })
            .collect();
        if pool.is_empty() {
            return majority;
        }
        let k = pool.len() as f64;
        let mut abs_coh = [0.0; 4];
        let mut rel_coh = [0.0; 4];
        let mut abs_omega = [0.0; 4];
        for c in &pool {
            for j in 0..4 {
                abs_coh[j] += c.abs_coh[j] / k;
                rel_coh[j] += c.rel_coh[j] / k;
            }
        }
        for (j, w) in abs_omega.iter_mut().enumerate() {
            *w = pool
                .iter()
                .map(|c| C64::from_polar(1.0, c.abs_omega[j]))
                .sum::<C64>()
                .arg();
        }
        let rel4 = pool
            .iter()
            .map(|c| C64::from_polar(1.0, c.rel4_phase))
            .sum::<C64>()
            .arg();
        let mut snrs: Vec<f64> = pool
            .iter()
            .map(|c| 10f64.powf(c.snr_db / 10.0))
            .filter(|v| !v.is_nan())
            .collect();
        snrs.sort_by(f64::total_cmp);
        let snr = snrs.get(snrs.len() / 2).copied().unwrap_or(f64::NAN);
        let ks: Vec<(f64, f64)> = pool
            .iter()
            .filter(|c| c.kurtosis.is_finite() && c.kurtosis_se.is_finite())
            .map(|c| (c.kurtosis, c.kurtosis_se))
            .collect();
        let (kurt, se) = if ks.is_empty() {
            (f64::NAN, f64::NAN)
        } else {
            let n = ks.len() as f64;
            (
                ks.iter().map(|x| x.0).sum::<f64>() / n,
                ks.iter().map(|x| x.1 * x.1).sum::<f64>().sqrt() / n,
            )
        };
        let values = pool.iter().map(|c| c.values).min().unwrap_or(0);
        let rot = self.rotation_known();
        match classify(
            false, &abs_coh, &abs_omega, &rel_coh, rel4, rot, snr, kurt, se, values,
        ) {
            ChannelMod::Unknown => majority,
            m => Some(m),
        }
    }

    /// SA's formation model from the data. Data channels: `z_b = mean (u_k·u*_{k−1})⁴` of the
    /// unit relative values (service symbols left out; the 4th power removes BPSK / QPSK /
    /// π/4-DQPSK steps and keeps a QAM's mean). Model A predicts the same orientation in
    /// every channel, model B a turn of `s_B = 4·2π·K` per bin. From neighbouring channels
    /// (1 bin apart) the turn per bin `ŝ = arg Σ z_{b+1}·z*_b` and its standard error: the
    /// model whose prediction is within |s_B|/3 wins when the other is at least 2|s_B|/3 away
    /// and the standard error is below |s_B|/6 (resultant ≥ 0.7, ≥ 5 pairs); with
    /// |wrap(s_B)| < 0.15 rad (K = 1/4, 1/2… for 4-phase data) the two cannot be told apart.
    /// Pilots: a model-B carrier rotates by 2π·K·b' per symbol with b' its bin in the modem's
    /// own frame, which an unknown frequency shift hides: one pilot cannot be classified; two
    /// differ by `2π·K·(b₂ − b₁)` (B) or 0 (A). Channels A with B pilots: model C; with one
    /// pilot: A or C.
    pub fn formation(&self) -> FormationModel {
        let luf = self.params.lu_frac.unwrap_or(self.params.lu as f64);
        let k = (self.params.ls - luf) / luf;
        if !(k.is_finite() && k > 0.0) || self.nsym < 16 {
            return FormationModel::Undetermined;
        }
        let mut pilot_bins: Vec<i64> = self.pilots.iter().map(|p| p.bin).collect();
        pilot_bins.extend(self.dc_carrier);
        let svc = |kk: usize| self.is_service(kk);
        let rel4 = |b: i64| -> Option<C64> {
            let v = self.channel(b);
            let mut acc = C64::new(0.0, 0.0);
            let mut n = 0usize;
            for kk in 1..v.len() {
                if svc(kk) || svc(kk - 1) {
                    continue;
                }
                let (a, p) = (v[kk], v[kk - 1]);
                if a.norm() <= 0.0 || p.norm() <= 0.0 {
                    continue;
                }
                acc += unit_pow(a * p.conj(), 4);
                n += 1;
            }
            (n >= 8).then(|| acc / n as f64)
        };
        let data: Vec<(i64, C64)> = self
            .channel_bins
            .iter()
            .filter(|b| !pilot_bins.contains(b))
            .filter_map(|&b| rel4(b).map(|z| (b, z)))
            .collect();
        let s_b = super::wrap(4.0 * TAU * k, TAU);
        let ds: Vec<C64> = data
            .windows(2)
            .filter(|w| w[1].0 - w[0].0 == 1)
            .map(|w| w[1].1 * w[0].1.conj())
            .filter(|d| d.norm() > 0.0)
            .collect();
        let data_model = if s_b.abs() < FORMATION_MIN_SEP || ds.len() < 5 {
            None
        } else {
            let sum: C64 = ds.iter().sum();
            let wsum: f64 = ds.iter().map(|d| d.norm()).sum();
            let r = sum.norm() / wsum;
            let s_hat = sum.arg();
            // Circular standard error of the mean direction (unit-weighted approximation).
            let se = ((2.0 * (1.0 - r)).max(0.0)).sqrt() / (ds.len() as f64).sqrt();
            let (da, db) = (
                super::wrap(s_hat, TAU).abs(),
                super::wrap(s_hat - s_b, TAU).abs(),
            );
            let sep = s_b.abs();
            if r < 0.7 || se > sep / 6.0 {
                None
            } else if da <= sep / 3.0 && db >= 2.0 * sep / 3.0 {
                Some(FormationModel::A)
            } else if db <= sep / 3.0 && da >= 2.0 * sep / 3.0 {
                Some(FormationModel::B)
            } else {
                None
            }
        };
        // Pilot pairs: equal rotation (A) or 2π·K·(b₂ − b₁) apart (B); every decisive pair
        // votes, mixed votes decide nothing.
        let (mut votes_a, mut votes_b) = (0usize, 0usize);
        for (i, p1) in self.pilots.iter().enumerate() {
            for p2 in &self.pilots[i + 1..] {
                let pred = super::wrap(TAU * k * (p2.bin - p1.bin) as f64, TAU);
                if pred.abs() < FORMATION_MIN_SEP {
                    continue;
                }
                let d = p2.omega - p1.omega;
                let (da, db) = (super::wrap(d, TAU).abs(), super::wrap(d - pred, TAU).abs());
                if da <= pred.abs() / 3.0 && db >= 2.0 * pred.abs() / 3.0 {
                    votes_a += 1;
                } else if db <= pred.abs() / 3.0 && da >= 2.0 * pred.abs() / 3.0 {
                    votes_b += 1;
                }
            }
        }
        let pilot_b = match (votes_a, votes_b) {
            (0, 0) => None,
            (_, 0) => Some(false),
            (0, _) => Some(true),
            _ => return FormationModel::Undetermined,
        };
        match (data_model, pilot_b) {
            (Some(FormationModel::A), Some(true)) => FormationModel::C,
            (Some(FormationModel::A), Some(false)) => FormationModel::A,
            // Pilots whose model the data do not show (one pilot, or every pair skipped).
            (Some(FormationModel::A), None) if !self.pilots.is_empty() => FormationModel::AOrC,
            (Some(m), _) => m,
            (None, _) => FormationModel::Undetermined,
        }
    }

    /// K = LG/LU at this SR (from the fractional LS and LU).
    fn k_now(&self) -> f64 {
        let luf = self.params.lu_frac.unwrap_or(self.params.lu as f64);
        (self.params.ls - luf) / luf
    }

    /// Fit of channel rotations per symbol `pts` = (bin, ω, weight), each already free of the
    /// known rotations: wrapped relative to their weighted circular mean (no split at ±π),
    /// then `ω_b = α + β·b` by weighted least squares. Returns (α wrapped to ±π, β, resultant
    /// of the residuals).
    fn fit_rotations(pts: &[(f64, f64, f64)]) -> (f64, f64, f64) {
        let mean = pts
            .iter()
            .map(|p| C64::from_polar(p.2, p.1))
            .sum::<C64>()
            .arg();
        let y: Vec<(f64, f64, f64)> = pts
            .iter()
            .map(|p| (p.0, mean + super::wrap(p.1 - mean, TAU), p.2))
            .collect();
        let sw: f64 = y.iter().map(|p| p.2).sum::<f64>().max(1e-300);
        let mx = y.iter().map(|p| p.2 * p.0).sum::<f64>() / sw;
        let my = y.iter().map(|p| p.2 * p.1).sum::<f64>() / sw;
        let sxx: f64 = y.iter().map(|p| p.2 * (p.0 - mx).powi(2)).sum();
        let beta = if sxx > 0.0 && y.len() >= 2 {
            y.iter().map(|p| p.2 * (p.0 - mx) * (p.1 - my)).sum::<f64>() / sxx
        } else {
            0.0
        };
        let alpha = my - beta * mx;
        let res = y
            .iter()
            .map(|p| C64::from_polar(p.2, p.1 - alpha - beta * p.0))
            .sum::<C64>()
            .norm()
            / sw;
        (super::wrap(alpha, TAU), beta, res)
    }

    /// Correction from pilots `(bin, ω, coherence)`. Known rotations are removed from every
    /// pilot before the fit: the grid rotation [`ChannelParams::symbol_rotation`] (a whole-bin
    /// shift turns every channel by 2π·m·K per symbol; unknown: m = 0 — no guessed bin shift)
    /// and, for a model-B pilot, its own turn 2π·K·b. The pilot model is the formation's (A:
    /// no turn; B / C: the turn); when the formation does not tell (A or C, undecided), both are
    /// fitted and the one with the smaller residual taken, with a warning naming the other
    /// (WinDRM: the three pilots at −π/2 per symbol are 2π·K·b for K 1/4; MIL-39: the pilot's
    /// −0.880 rad is 2π·(17/64)·7). With ≥ 2 pilots the slope gives the LS error.
    ///
    /// The pilots' rotation gives the offset only modulo the symbol rate `SR/LS` (one turn per
    /// symbol), and the two pilot models differ by `Br·frac(K·b)` (7.5 Hz for the HF modem at
    /// K = 1/4, bin 81). With a `reference` offset (ADP's, O-33 / O-36), every hypothesis's
    /// residual is moved by whole turns to the alias nearest the reference, and among the
    /// fitting hypotheses the one nearest the reference wins: a shift left on an alias (a
    /// model-B lock 7.5 Hz off, a Sync on a data channel 10 Hz off) comes back to the
    /// reference's branch. Without a reference: the smallest residual (the current shift is
    /// taken as right).
    fn pilot_correction(
        &self,
        pilots: &[(i64, f64, f64)],
        phase: f64,
        reference: Option<f64>,
    ) -> PilotSync {
        let k = self.k_now();
        let r0 = self.params.symbol_rotation.unwrap_or(0.0);
        let hyps: &[bool] = match self.formation {
            FormationModel::A => &[false],
            FormationModel::B | FormationModel::C => &[true],
            FormationModel::AOrC | FormationModel::Undetermined => &[false, true],
        };
        let fits: Vec<(bool, (f64, f64, f64))> = hyps
            .iter()
            .map(|&b_model| {
                let pts: Vec<(f64, f64, f64)> = pilots
                    .iter()
                    .map(|&(b, w, c)| {
                        let turn = if b_model && k.is_finite() {
                            TAU * k * b as f64
                        } else {
                            0.0
                        };
                        (b as f64, super::wrap(w - r0 - turn, TAU), c)
                    })
                    .collect();
                (b_model, Self::fit_rotations(&pts))
            })
            .collect();
        // A hypothesis fits when the pilots agree with it (resultant ≥ 0.9) and the LS error it
        // implies is plausible (≤ MAX_LS_STEP: ADP's LS is far better; the wrong pilot model
        // turns the pilots linearly in b, which the slope would absorb as an LS error of up to
        // LG samples). Fitting ones first, then the smaller residual.
        let lu = self.params.lu as f64;
        let fits_ok =
            |f: &(bool, (f64, f64, f64))| f.1.2 >= 0.9 && (f.1.1 * lu / TAU).abs() <= MAX_LS_STEP;
        let to_hz = |a: f64| a * self.sr / (TAU * self.params.ls);
        // Residual of a hypothesis, Hz: the alias nearest the reference (whole turns per
        // symbol, `SR/LS` each), else the wrapped one.
        let turn_hz = self.sr / self.params.ls;
        let residual_of = |alpha: f64| -> f64 {
            let r = to_hz(alpha);
            match reference {
                Some(t) if t.is_finite() && turn_hz.is_finite() && turn_hz > 0.0 => {
                    r + turn_hz * ((t - (self.params.offset_hz + r)) / turn_hz).round()
                }
                _ => r,
            }
        };
        let distance = |f: &(bool, (f64, f64, f64))| match reference {
            Some(t) if t.is_finite() => (self.params.offset_hz + residual_of(f.1.0) - t).abs(),
            _ => f.1.0.abs(),
        };
        let pick = fits
            .iter()
            .max_by(|a, b| {
                let key = |f: &(bool, (f64, f64, f64))| (fits_ok(f), -distance(f));
                let (ka, kb) = (key(a), key(b));
                ka.0.cmp(&kb.0).then(ka.1.total_cmp(&kb.1))
            })
            .copied()
            .unwrap_or((false, (0.0, 0.0, 0.0)));
        let (b_model, (alpha, beta, _)) = pick;
        let residual = residual_of(alpha);
        let mut warning = None;
        // The other pilot model is named only when it fits the pilots as well.
        if let Some(other) = fits.iter().find(|f| f.0 != b_model)
            && fits_ok(other)
            && super::wrap(other.1.0 - alpha, TAU).abs() > 0.05
        {
            warning = Some(format!(
                "pilots taken as model {} (residual {:+.4} Hz); as model {} it would be {:+.4} Hz",
                if b_model { "B" } else { "A" },
                residual,
                if b_model { "A" } else { "B" },
                residual_of(other.1.0)
            ));
        }
        // With a reference the branch is the reference's: no relabelling question.
        if reference.is_none()
            && self.params.symbol_rotation.is_none()
            && k.is_finite()
            && k > 1e-3
            && alpha.abs() > 0.15
        {
            // The residual equals the grid rotation of a shift by m whole bins: a relabelling
            // of the bins, or a real offset — the data do not tell (no guessed m).
            let m_max = (1.0 / k).ceil().min(256.0) as i64;
            if let Some(m) = (-m_max..=m_max)
                .filter(|&m| m != 0)
                .find(|&m| super::wrap(alpha - TAU * m as f64 * k, TAU).abs() < 0.1)
            {
                warning = Some(format!(
                    "the residual {residual:+.4} Hz is the turn of a shift by {m} whole bin(s) \
                     (2π·{m}·K per symbol): a relabelling of the bins or a real offset — with an \
                     exact K (ADP) the grid rotation is known"
                ));
            }
        }
        // An implausible LS step is not applied.
        let eps = -beta * lu / TAU;
        let ls = if eps.abs() <= MAX_LS_STEP {
            self.params.ls + eps
        } else {
            warning.get_or_insert_with(|| {
                format!("the pilots do not fit one model (LS step {eps:+.3} samples): LS unchanged")
            });
            self.params.ls
        };
        PilotSync {
            offset_hz: self.params.offset_hz + residual,
            residual_hz: residual,
            ls,
            // The reference pilot's phase at the symbol of the phase origin (O-41).
            rotation: super::wrap(
                self.params.rotation + phase
                    - pilots.first().map_or(0.0, |p| p.1) * self.first_symbol as f64,
                TAU,
            ),
            warning,
        }
    }

    /// O-33 sync to the pilot in bin `b` (any channel; meaningful for a pilot): the residual
    /// frequency of its rotation per symbol (see [`ChannelAnalysis::pilot_correction`]);
    /// [`ChannelAnalysis::sync_to_pilot_near`] without a reference.
    pub fn sync_to_pilot(&self, b: i64) -> Option<PilotSync> {
        self.sync_to_pilot_near(b, None)
    }

    /// The bin is identified as a pilot, a carrier or the DC carrier (it syncs to itself).
    pub fn is_pilot_like(&self, b: i64) -> bool {
        self.pilots.iter().any(|p| p.bin == b)
            || self.dc_carrier == Some(b)
            || self.modulation.iter().any(|c| {
                c.bin == b && matches!(c.modulation, ChannelMod::Pilot | ChannelMod::Carrier)
            })
    }

    /// What Sync to pilot of the selected bin `b` syncs to (O-33 / O-42).
    pub fn sync_source(&self, b: i64) -> SyncSource {
        let data = self.channel_bins.binary_search(&b).is_ok() && !self.is_pilot_like(b);
        if !data {
            return if self.channel_bins.binary_search(&b).is_ok() || self.is_pilot_like(b) {
                SyncSource::Pilot(b)
            } else {
                SyncSource::Tone(b)
            };
        }
        // A data channel: its rotation is the data's, not the offset's (a scattered pilot
        // carrier is coherent only every p-th symbol: its peak lies Br/p off).
        match self
            .pilots
            .iter()
            .min_by_key(|p| ((p.bin - b).abs(), p.bin))
        {
            Some(p) => SyncSource::NearestPilot { pilot: p.bin },
            None => SyncSource::Blind,
        }
    }

    /// [`ChannelAnalysis::sync_to_pilot`] with the alias nearest `reference` (Hz, e.g. ADP's
    /// offset; see [`ChannelAnalysis::pilot_correction`]). A bin that is not identified as a
    /// pilot, a carrier or the DC carrier ([`ChannelAnalysis::is_pilot_like`]) must be coherent
    /// as one: `None` when its peak coherence over all frequencies is below
    /// [`pilot_sync_threshold`] (random data or noise: a meaningless rotation, no change).
    pub fn sync_to_pilot_near(&self, b: i64, reference: Option<f64>) -> Option<PilotSync> {
        let w: Vec<C64> = self
            .channel(b)
            .into_iter()
            .map(|v| unit_pow(v, 1))
            .collect();
        if w.len() < 4 {
            return None;
        }
        let (c, omega, phase) = coherence(&w);
        if !self.is_pilot_like(b) && (c.is_nan() || c < pilot_sync_threshold(w.len())) {
            return None;
        }
        let mut s = self.pilot_correction(&[(b, omega, c)], phase, reference);
        s.ls = self.params.ls;
        Some(s)
    }

    /// O-33 Sync to a tone that is not part of the channels ([`SyncSource::Tone`]: a preamble
    /// tone, a neighbour transmission): the residual frequency that stops its rotation — no
    /// reference, no pilot model; of its aliases (modulo SR/LS) within ±spacing/2 the one whose
    /// predicted leakage into the usable neighbour bins fits (or the plain residual with an
    /// "uncertain" warning when they do not tell). A continuous tone in
    /// bin b turns by 2π·K·b per symbol relative to the FFT frame of symbol-long hops
    /// (`LS = LU·(1 + K)`), which is removed (the known grid rotation of the channels is not
    /// the tone's). `None` when the bin is not coherent ([`pilot_sync_threshold`]) or has
    /// fewer than 4 values. LS unchanged.
    pub fn sync_to_tone(&self, b: i64) -> Option<PilotSync> {
        let w: Vec<C64> = self
            .channel(b)
            .into_iter()
            .map(|v| unit_pow(v, 1))
            .collect();
        if w.len() < 4 {
            return None;
        }
        let (c, omega, phase) = coherence(&w);
        if c.is_nan() || c < pilot_sync_threshold(w.len()) {
            return None;
        }
        let k = self.k_now();
        let turn = if k.is_finite() {
            TAU * k * b as f64
        } else {
            0.0
        };
        let alpha = super::wrap(omega - turn, TAU);
        let mut residual = alpha * self.sr / (TAU * self.params.ls);
        // The rotation gives the residual modulo Br = SR/LS, but a tone strongest in bin b lies
        // within ±spacing/2 = ±SR/(2·LU) of its centre, wider than ±Br/2 with a CP: of the
        // aliases in (−spacing/2, spacing/2] take the one that fits the tone's leakage into
        // the neighbour bins (it turns at the same rate per symbol in every bin — the tone's
        // frequency times LS; data there average out).
        let br = self.sr / self.params.ls;
        let half = 0.5 * self.shift.abs();
        let cands: Vec<f64> = (-2..=2)
            .map(|j| residual + j as f64 * br)
            .filter(|r| *r > -half && *r <= half)
            .collect();
        let mut warning = None;
        if cands.len() > 1 {
            // Leakage into bin b + d (|mean of its values turned back at the tone's rate|) and
            // its noise: the median of the same mean at rates 4…20 DFT bins of the symbol
            // sequence away (data or noise give a random mean of that size; a pilot there, a
            // fixed rate, adds nothing at most of them — unlike its rms).
            let mean_c = |v: &[C64], w: f64| {
                v.iter()
                    .enumerate()
                    .map(|(i, x)| x * C64::from_polar(1.0, -w * i as f64))
                    .sum::<C64>()
                    / v.len() as f64
            };
            let mean_at = |v: &[C64], w: f64| mean_c(v, w).norm();
            // A neighbour that is a pilot or carrier is not used: its own line may turn at
            // the tone's rate (a pilot one bin away, near ±Br/2) and swamp the leakage; nor
            // one outside the stored bins. Returns (complex leakage, noise floor).
            let leak = |d: i64| -> Option<(C64, f64)> {
                if self.is_pilot_like(b + d) {
                    return None;
                }
                let v = self.channel(b + d);
                if v.len() < 4 {
                    return None;
                }
                let n = v.len() as f64;
                let mut floor: Vec<f64> = (4..=20)
                    .flat_map(|m| [m as f64, -(m as f64)])
                    .map(|m| mean_at(&v, omega + TAU * m / n))
                    .collect();
                floor.sort_by(f64::total_cmp);
                Some((mean_c(&v, omega), floor[floor.len() / 2]))
            };
            let hi_c = cands.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let lo_c = cands.iter().copied().fold(f64::INFINITY, f64::min);
            let other = if (residual - hi_c).abs() < 1e-9 {
                lo_c
            } else {
                hi_c
            };
            let spacing = self.shift.abs();
            let uncertain = |why: String| {
                format!(
                    "the tone's side of bin {b} is uncertain ({why}): took a residual of \
                     {residual:+.2} Hz, it may be {other:+.2} Hz"
                )
            };
            // Each usable neighbour's leakage relative to the tone's value in bin b against
            // the rectangular window's for either alias: a tone x bins from the centre leaks
            // x / (x − d) of its value into bin b + d (times the window-position phase
            // e^{j2π·d·(backoff + 1/2)/LU}) — opposite signs for the two aliases. The alias
            // with the smaller misfit (in units of the neighbours' noise floors), when the two
            // misfits differ by at least 2σ.
            let tone = mean_c(&self.channel(b), omega);
            let lu = self.params.lu_frac.unwrap_or(self.params.lu as f64);
            let used: Vec<(f64, C64, f64)> = [-1i64, 1]
                .into_iter()
                .filter_map(|d| leak(d).map(|(l, sd)| (d as f64, l, sd.max(1e-300))))
                .collect();
            let misfit = |r: f64| {
                let x = r / spacing;
                used.iter()
                    .map(|&(d, l, sd)| {
                        let ph = C64::from_polar(1.0, TAU * d * (self.params.backoff + 0.5) / lu);
                        ((l - tone * ph * (x / (x - d))).norm() / sd).powi(2)
                    })
                    .sum::<f64>()
                    .sqrt()
            };
            let pick = if used.is_empty() {
                Err(format!(
                    "bins {} and {} are pilots or not stored",
                    b - 1,
                    b + 1
                ))
            } else {
                let (m_hi, m_lo) = (misfit(hi_c), misfit(lo_c));
                if (m_hi - m_lo).abs() < 2.0 {
                    Err(match used.as_slice() {
                        [(d, ..)] => format!(
                            "its leakage into bin {} does not tell within the noise; bin {} is \
                             a pilot or not stored",
                            b + *d as i64,
                            b - *d as i64
                        ),
                        _ => format!(
                            "its leakage into bins {} and {} does not tell within the noise",
                            b - 1,
                            b + 1
                        ),
                    })
                } else if m_hi < m_lo {
                    Ok(hi_c)
                } else {
                    Ok(lo_c)
                }
            };
            residual = match pick {
                Ok(r) => r,
                // The side is not settled: the plain residual (|r| ≤ Br/2), with a note
                // naming the other alias.
                Err(why) => {
                    warning = Some(uncertain(why));
                    residual
                }
            };
        }
        Some(PilotSync {
            offset_hz: self.params.offset_hz + residual,
            residual_hz: residual,
            ls: self.params.ls,
            rotation: super::wrap(
                self.params.rotation + phase - omega * self.first_symbol as f64,
                TAU,
            ),
            warning,
        })
    }

    /// Peak coherence (0…1) of bin `b`'s unit values over all frequencies (`None` for a bin
    /// with fewer than 4 values): ≈ 1 for a pilot, ≈ √(ln n / n) for data or noise.
    pub fn bin_coherence(&self, b: i64) -> Option<f64> {
        let w: Vec<C64> = self
            .channel(b)
            .into_iter()
            .map(|v| unit_pow(v, 1))
            .collect();
        (w.len() >= 4).then(|| coherence(&w).0)
    }

    /// O-36 automatic frequency (and, with ≥ 2 pilots, LS) correction from all pilots; with
    /// fewer than 2 pilots and service symbols, from the service symbols of every data channel
    /// ([`ChannelAnalysis::service_correct`]). [`ChannelAnalysis::auto_correct_near`] without a
    /// reference.
    pub fn auto_correct(&self) -> Option<PilotSync> {
        self.auto_correct_near(None)
    }

    /// [`ChannelAnalysis::auto_correct`] with the alias (and pilot model) nearest `reference`
    /// (Hz, e.g. ADP's offset): the pilots' rotation is known only modulo `SR/LS`, the
    /// service symbols' modulo `SR/(N·LS)`.
    pub fn auto_correct_near(&self, reference: Option<f64>) -> Option<PilotSync> {
        if self.pilots.len() < 2
            && let Some(s) = self.service_correct_near(reference)
        {
            return Some(s);
        }
        match self.pilots.len() {
            0 => None,
            1 => self.sync_to_pilot_near(self.pilots[0].bin, reference),
            _ => {
                let pts: Vec<(i64, f64, f64)> = self
                    .pilots
                    .iter()
                    .map(|p| (p.bin, p.omega, p.coherence))
                    .collect();
                Some(self.pilot_correction(&pts, self.pilots[0].phase, reference))
            }
        }
    }

    /// [`ChannelAnalysis::service_correct_near`] without a reference.
    pub fn service_correct(&self) -> Option<PilotSync> {
        self.service_correct_near(None)
    }

    /// O-36 from the service symbols (SA: "synchronize the point on an absolute plane,
    /// through signal shift by frequency", help item241): the values of a channel at the
    /// service symbols `k ≡ s (mod N)` repeat, so their rotation over N symbols is `N·ω_b`.
    /// The known rotations are removed per channel (N times the grid rotation if known; for a
    /// model-B signal N·2π·K·b), the values unwrapped across the bins and fitted as
    /// `N·ω_b = a + c·b` (weights coherence², channels with coherence ≥ 0.5); only then is the
    /// intercept folded once: α = wrap(a)/N (aliased beyond ±Br/(2N)), β = c/N the LS error
    /// (an SR error rotates the channels in proportion to their bin: "an exact setup of the
    /// signal shift at the channel change is necessary, it compensates the sampling frequency
    /// error"). Pilots and the DC carrier are left out. `None` without service symbols or with
    /// fewer than 3 coherent channels. With a `reference` offset the folded residual is moved
    /// by whole `SR/(N·LS)` aliases to the one nearest it.
    pub fn service_correct_near(&self, reference: Option<f64>) -> Option<PilotSync> {
        let (n, s0) = self.service?;
        if n < 2 {
            return None;
        }
        let mut skip: Vec<i64> = self.pilots.iter().map(|p| p.bin).collect();
        skip.extend(self.dc_carrier);
        let nf = n as f64;
        let k = self.k_now();
        let r0 = self.params.symbol_rotation.unwrap_or(0.0);
        let mut pts: Vec<(f64, f64, f64)> = Vec::new();
        for &b in &self.channel_bins {
            if skip.contains(&b) {
                continue;
            }
            let w: Vec<C64> = self
                .channel(b)
                .into_iter()
                .enumerate()
                .filter(|(kk, _)| kk % n == s0)
                .map(|(_, v)| unit_pow(v, 1))
                .collect();
            if w.len() < 6 {
                continue;
            }
            let (coh, omega_n, _) = coherence(&w);
            if coh < 0.5 {
                continue;
            }
            let turn = if self.formation == FormationModel::B && k.is_finite() {
                TAU * k * b as f64
            } else {
                0.0
            };
            pts.push((
                b as f64,
                super::wrap(omega_n - nf * (r0 + turn), TAU),
                coh * coh,
            ));
        }
        if pts.len() < 3 {
            return None;
        }
        // Raw N·ω unwrapped across the bins (the LS slope per bin is small), fitted, folded once.
        for i in 1..pts.len() {
            let d = super::wrap(pts[i].1 - pts[i - 1].1, TAU);
            pts[i].1 = pts[i - 1].1 + d;
        }
        let sw: f64 = pts.iter().map(|p| p.2).sum();
        let mx = pts.iter().map(|p| p.2 * p.0).sum::<f64>() / sw;
        let my = pts.iter().map(|p| p.2 * p.1).sum::<f64>() / sw;
        let sxx: f64 = pts.iter().map(|p| p.2 * (p.0 - mx).powi(2)).sum();
        let c = if sxx > 0.0 {
            pts.iter()
                .map(|p| p.2 * (p.0 - mx) * (p.1 - my))
                .sum::<f64>()
                / sxx
        } else {
            0.0
        };
        let alpha = super::wrap(my - c * mx, TAU) / nf;
        let beta = c / nf;
        let mut residual = alpha * self.sr / (TAU * self.params.ls);
        let alias = self.sr / (nf * self.params.ls);
        if let Some(t) = reference.filter(|t| t.is_finite())
            && alias.is_finite()
            && alias > 0.0
        {
            residual += alias * ((t - (self.params.offset_hz + residual)) / alias).round();
        }
        Some(PilotSync {
            offset_hz: self.params.offset_hz + residual,
            residual_hz: residual,
            ls: self.params.ls - beta * self.params.lu as f64 / TAU,
            rotation: self.params.rotation,
            warning: None,
        })
    }

    /// O-36 matrix channels × symbols: rows = stored bins (`bin_lo` up), columns = symbols.
    /// Amplitude in dB re. the median RMS of the channels (boosted pilots stand out as
    /// steady bright rows), phases in rad.
    pub fn matrix(&self, kind: MatrixKind) -> Vec<f32> {
        let mut rmss: Vec<f64> = self
            .channel_bins
            .iter()
            .map(|&b| {
                let v = self.channel(b);
                (v.iter().map(|x| x.norm_sqr()).sum::<f64>() / v.len().max(1) as f64).sqrt()
            })
            .collect();
        rmss.sort_by(f64::total_cmp);
        let rms = rmss.get(rmss.len() / 2).copied().unwrap_or(1.0).max(1e-300);
        let mut out = vec![0.0f32; self.nbins * self.nsym];
        for j in 0..self.nbins {
            let b = self.bin_lo + j as i64;
            let v = self.channel(b);
            for (k, x) in v.iter().enumerate() {
                out[j * self.nsym + k] = match kind {
                    MatrixKind::Amplitude => (20.0 * (x.norm() / rms).max(1e-6).log10()) as f32,
                    MatrixKind::Phase => x.arg() as f32,
                    MatrixKind::RelPhase => {
                        if k == 0 {
                            0.0
                        } else {
                            (x * v[k - 1].conj()).arg() as f32
                        }
                    }
                };
            }
        }
        out
    }
}

/// Residual frequency offset from the channel values (ADP fine stage).
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct FineOffset {
    /// Residual offset to add to the virtual shift of the analysis, Hz.
    pub residual_hz: f64,
    /// Expanded uncertainty (k = 2) of the residual, Hz.
    pub uncertainty_hz: f64,
    /// Power M used (1 = pilots).
    pub m: u32,
    /// From the pilot channels.
    pub pilots: bool,
}

impl ChannelAnalysis {
    /// Blind fine frequency estimate (O-10/O-11): the residual offset Δ of the virtual shift
    /// rotates every channel by `ω = 2π·Δ·LS/SR` per symbol. With pilots, their values
    /// (M = 1); otherwise the data channels raised to the power M ∈ {2, 4, 8} that is most
    /// coherent between symbols two apart (lag 2 removes the alternating π/4 rotation of
    /// π/4-DQPSK; QAM uses M = 4): `ω₀ = arg Σ u⁽ᴹ⁾ₖ·u⁽ᴹ⁾*ₖ₋₂ / 2M`, then a channel phase
    /// reference `C_b` (for even and odd symbols separately) and a weighted line fit of the unwrapped common phase `arg Σ_b u⁽ᴹ⁾ₖ·C*_b`
    /// over all symbols (2 passes); the uncertainty (k = 2) comes from the line through the
    /// mean phases of 8 blocks of symbols. Unambiguous for `|Δ| < Br/(4M)` (the CP estimate is well
    /// inside). `None` if no M is coherent (≥ 0.15).
    ///
    /// With a pilot track (O-36) its offset is checked against this estimate from the
    /// values (the fixed pilots, or the data channels' M-th power): when the two agree within
    /// their combined uncertainty modulo the values' ambiguity Br/(2M), the more precise one
    /// is used (the track with its uncertainty at least their difference, and with that M:
    /// scattered pilots alone resolve the rotation only modulo 2π/cycle);
    /// otherwise (see [`Self::fine_offset_with_alt`] for the disagreement), or without a
    /// values' estimate and without fixed pilots, the values' estimate is used (a track misled by aliased scattered increments or a misread timing
    /// drift must not give a confident wrong value).
    pub fn fine_offset(&self) -> Option<FineOffset> {
        self.fine_offset_with_alt().map(|f| f.0)
    }

    /// [`Self::fine_offset`] and, when the fixed pilots' estimate and the pilot track
    /// disagree, the track as the alternative (ADP keeps the one the CP value supports). Both
    /// then carry an uncertainty of at least their difference plus the smaller of their own
    /// uncertainties.
    pub fn fine_offset_with_alt(&self) -> Option<(FineOffset, Option<FineOffset>)> {
        if self.nsym < 8 {
            return None;
        }
        let own = self.fine_offset_values();
        let Some(mut f) = self.pilot_track_offset() else {
            return own.map(|o| (o, None));
        };
        let Some(mut o) = own else {
            return (!self.pilots.is_empty()).then_some((f, None));
        };
        let br = self.sr / self.params.ls;
        let step = br / (2.0 * f64::from(o.m.max(1)));
        let d = super::wrap(f.residual_hz - o.residual_hz, step);
        let u = f.uncertainty_hz.hypot(o.uncertainty_hz);
        if !d.is_finite() {
            return Some((o, None));
        }
        // A disagreement: beyond the combined uncertainty (both are k = 2 values, so is
        // their root sum of squares) and beyond DISAGREE_FLOOR_HZ.
        if d.abs() > u.max(DISAGREE_FLOOR_HZ) {
            // Scattered pilots alone (the values' estimate is the data's M-th power): the
            // track is the one that may alias; the values' estimate stands.
            if !(o.pilots && !self.pilots.is_empty()) {
                return Some((o, None));
            }
            // The fixed pilots and the track: one of the two is wrong (a drifting offset
            // the fixed pilots' line fit misreads, a faded or band-edge pilot, a misled
            // track): both are kept, each covering the other.
            let w = d.abs() + f.uncertainty_hz.min(o.uncertainty_hz);
            o.uncertainty_hz = o.uncertainty_hz.max(w);
            f.uncertainty_hz = f.uncertainty_hz.max(w);
            return Some((o, Some(f)));
        }
        // Agreeing: the more precise of the two (the track under a drifting offset, the
        // values' line fit under a steady one); a pilot estimate's uncertainty is widened to
        // cover the other as in a disagreement (|d| + the smaller uncertainty: no jump at
        // the threshold; an M-th power estimate stands: the track may alias then).
        let w = d.abs() + f.uncertainty_hz.min(o.uncertainty_hz);
        if o.uncertainty_hz <= f.uncertainty_hz {
            if o.pilots && !self.pilots.is_empty() {
                o.uncertainty_hz = o.uncertainty_hz.max(w);
            }
            return Some((o, None));
        }
        f.uncertainty_hz = f.uncertainty_hz.max(w);
        f.m = o.m;
        f.pilots = o.pilots || !self.pilots.is_empty();
        Some((f, None))
    }

    /// [`Self::fine_offset`] from the pilot (M = 1) or data channels' values.
    fn fine_offset_values(&self) -> Option<FineOffset> {
        let pilot_bins: Vec<i64> = self.pilots.iter().map(|p| p.bin).collect();
        let (bins, cands): (Vec<i64>, Vec<i32>) = if pilot_bins.is_empty() {
            (self.channel_bins.clone(), vec![2, 4, 8])
        } else {
            (pilot_bins, vec![1])
        };
        if bins.is_empty() {
            return None;
        }
        // The fixed pilots turn with a timing drift (an error of ADP's LS) in proportion to
        // their bin: that part, measured by the pilot track's slope over the bins, is removed
        // so that their estimate is the rotation of bin 0, as the track's.
        let (drift, drift_sigma) = if cands == [1] {
            self.timing_drift().unwrap_or((0.0, 0.0))
        } else {
            (0.0, 0.0)
        };
        // The pilots' mean bin (the correction's lever arm).
        let b_pilot = bins.iter().map(|&b| b as f64).sum::<f64>() / bins.len().max(1) as f64;
        let rows: Vec<Vec<C64>> = bins
            .iter()
            .map(|&b| {
                let mut r = self.channel(b);
                if drift != 0.0 {
                    for (k, v) in r.iter_mut().enumerate() {
                        *v *= C64::from_polar(1.0, -drift * b as f64 * k as f64);
                    }
                }
                r
            })
            .collect();
        let nk = self.nsym;
        let pow = |m: i32| -> Vec<Vec<C64>> {
            rows.iter()
                .map(|r| r.iter().map(|v| unit_pow(*v, m)).collect())
                .collect()
        };
        // M by lag-2 coherence.
        let mut best: Option<(i32, f64, Vec<Vec<C64>>, C64)> = None;
        for m in cands {
            let u = pow(m);
            let mut d = C64::new(0.0, 0.0);
            let mut cnt = 0.0f64;
            for r in &u {
                for k in 2..nk {
                    d += r[k] * r[k - 2].conj();
                    cnt += 1.0;
                }
            }
            let c = d.norm() / cnt.max(1.0);
            if best.as_ref().is_none_or(|b| c > b.1) {
                best = Some((m, c, u, d));
            }
        }
        let (m, c, u, d) = best?;
        if c < 0.15 {
            return None;
        }
        let mf = f64::from(m);
        let mut w_m = d.arg() / 2.0; // M·ω per symbol
        let mut sigma = f64::NAN;
        for _ in 0..2 {
            // Channel references with the current rotation removed, separately for even and
            // odd symbols (π/4-DQPSK alternates the sign of u⁴).
            let refs: Vec<[C64; 2]> = u
                .iter()
                .map(|r| {
                    let mut c = [C64::new(0.0, 0.0); 2];
                    for (k, v) in r.iter().enumerate() {
                        c[k % 2] += v * C64::from_polar(1.0, -w_m * k as f64);
                    }
                    c
                })
                .collect();
            let mut pts = Vec::with_capacity(nk);
            let mut prev = 0.0f64;
            for k in 0..nk {
                let s: C64 = u
                    .iter()
                    .zip(&refs)
                    .map(|(r, c)| r[k] * c[k % 2].conj())
                    .sum::<C64>()
                    * C64::from_polar(1.0, -w_m * k as f64);
                if s.norm() <= 0.0 {
                    continue;
                }
                let ph = prev + super::wrap(s.arg() - prev, std::f64::consts::TAU);
                prev = ph;
                pts.push((k as f64, ph, s.norm_sqr()));
            }
            let (_, slope, _) = super::adp::line_fit_pub(&pts)?;
            w_m += slope;
            // Uncertainty from 8 blocks of symbols: the mean residual phase of every block
            // (about its own centre) fitted by a line; the residual spread of those 8 points
            // includes the correlated phase noise that the per-symbol residuals miss.
            let g = 8usize;
            let per = pts.len() / g;
            if per >= 2 {
                let blocks: Vec<(f64, f64, f64)> = (0..g)
                    .map(|i| {
                        let b = &pts[i * per..(i + 1) * per];
                        let sw: f64 = b.iter().map(|p| p.2).sum();
                        let t = b.iter().map(|p| p.0 * p.2).sum::<f64>() / sw;
                        let ph = b.iter().map(|p| (p.1 - slope * p.0) * p.2).sum::<f64>() / sw;
                        (t, ph + slope * t, 1.0)
                    })
                    .collect();
                if let Some((_, _, sb)) = super::adp::line_fit_pub(&blocks) {
                    sigma = sb;
                }
            }
        }
        let k = self.sr / (std::f64::consts::TAU * self.params.ls) / mf;
        // The drift correction's own uncertainty (k = 2) at the pilots' bin.
        let u_drift = 2.0 * drift_sigma * b_pilot.abs() * k;
        Some(FineOffset {
            residual_hz: w_m * k,
            // 95 % (Student t, 6 degrees of freedom of the 8-block fit).
            uncertainty_hz: (2.45 * sigma * k).hypot(u_drift),
            m: m as u32,
            pilots: m == 1,
        })
    }
}

impl ChannelAnalysis {
    /// Timing drift of the channel values `(rate, σ)`, rad per bin and symbol (LS off by ε
    /// turns bin b by 2π·b·ε/LU per symbol; the LS correction it implies is
    /// `rate·LU/2π` samples per symbol): every pilot carrier's own rotation per symbol after
    /// the track's common phase α_k (what is left is the drift's part, ∝ the bin; no
    /// aliasing; the scattered pilots alone when there are at least 4), over its pilot
    /// symbols where the pilot is present (≥ half its median magnitude: not the preamble),
    /// fitted over the bins (weighted least squares). σ of the slope: from the residuals of
    /// the fit, at least what the carriers' own phase noise (from their coherence) gives,
    /// so that a fit through a few carriers is not taken as exact. `None` without a track,
    /// with fewer than 4 pilot carriers of ≥ 8 products, or beyond [`MAX_LS_STEP`] (not a
    /// timing drift).
    pub fn timing_drift(&self) -> Option<(f64, f64)> {
        let t = self.track.as_ref()?;
        // The scattered pilots when there are any (the fixed pilots' estimate is then
        // corrected by carriers independent of it), else all pilots.
        let mut ps = self.pilot_symbols();
        let fixed: Vec<i64> = self.pilots.iter().map(|p| p.bin).collect();
        if ps.iter().filter(|p| !fixed.contains(&p.0)).count() >= 4 {
            ps.retain(|p| !fixed.contains(&p.0));
        }
        let first = ps.first()?.0;
        if t.alpha.len() < 16 || ps.iter().all(|p| p.0 == first) {
            return None;
        }
        let rows: Vec<(f64, f64, f64, f64)> = ps
            .iter()
            .filter_map(|(b, ks)| {
                let u = |k: usize| {
                    let a = t.alpha.get(k).copied().unwrap_or(0.0);
                    self.value(k, *b).map(|v| c64(v) * C64::from_polar(1.0, -a))
                };
                let mut mags: Vec<f64> =
                    ks.iter().filter_map(|&k| u(k).map(|x| x.norm())).collect();
                mags.sort_by(f64::total_cmp);
                let med = mags.get(mags.len() / 2).copied().unwrap_or(0.0);
                let (mut s, mut lag, mut cnt, mut mag) =
                    (C64::new(0.0, 0.0), 0.0f64, 0.0f64, 0.0f64);
                for w in ks.windows(2) {
                    if let (Some(a), Some(c)) = (u(w[1]), u(w[0]))
                        && a.norm() >= 0.5 * med
                        && c.norm() >= 0.5 * med
                    {
                        s += a * c.conj();
                        mag += a.norm() * c.norm();
                        lag += (w[1] - w[0]) as f64;
                        cnt += 1.0;
                    }
                }
                // The rate's own variance: the products' phase spread (from their mean
                // coherence ρ, σ² ≈ −2·ln ρ) over the count, per symbol of lag.
                let rho = (s.norm() / mag.max(1e-300)).clamp(1e-6, 1.0);
                let var = (-2.0 * rho.ln()).max(1e-6) / cnt / (lag / cnt).powi(2);
                (cnt >= 8.0 && s.norm() > 0.0).then(|| (*b as f64, s.arg() / (lag / cnt), cnt, var))
            })
            .collect();
        if rows.len() < 4 {
            return None;
        }
        let sw: f64 = rows.iter().map(|r| r.2).sum();
        let mx = rows.iter().map(|r| r.2 * r.0).sum::<f64>() / sw;
        let my = rows.iter().map(|r| r.2 * r.1).sum::<f64>() / sw;
        let sxx: f64 = rows.iter().map(|r| r.2 * (r.0 - mx).powi(2)).sum();
        if sxx <= 0.0 {
            return None;
        }
        let s = rows
            .iter()
            .map(|r| r.2 * (r.0 - mx) * (r.1 - my))
            .sum::<f64>()
            / sxx;
        let rss: f64 = rows
            .iter()
            .map(|r| r.2 * (r.1 - my - s * (r.0 - mx)).powi(2))
            .sum();
        let sigma = (rss / sw * rows.len() as f64
            / (rows.len() - 2).max(1) as f64
            / (sxx / sw * rows.len() as f64))
            .sqrt();
        // The slope's standard error from the rows' own noise alone.
        let iw: f64 = rows.iter().map(|r| 1.0 / r.3).sum();
        let mxv = rows.iter().map(|r| r.0 / r.3).sum::<f64>() / iw;
        let sxv: f64 = rows.iter().map(|r| (r.0 - mxv).powi(2) / r.3).sum();
        let sigma = if sxv > 0.0 {
            sigma.max(sxv.recip().sqrt())
        } else {
            sigma
        };
        ((s * self.params.lu as f64 / TAU).abs() <= MAX_LS_STEP).then_some((s, sigma))
    }

    /// Fine offset from the pilot phase tracking (O-11, O-36), with fixed or scattered pilots:
    /// the least-squares slope of the phase of bin 0 (`α_k − β_k·b̄`) over all symbols — the
    /// mean offset over the record, a timing drift (rotation ∝ bin) left out, unaffected by a
    /// drifting offset (the pilots are followed symbol by symbol). Uncertainty (k = 2): the
    /// slope's standard error for the white part of the phase jitter (from second differences,
    /// × 3 for the ±[`TRACK_HALF`]-symbol smoothing of the track), at least 1e-4 Hz.
    fn pilot_track_offset(&self) -> Option<FineOffset> {
        if self.pilots.is_empty() && self.scattered.is_none() {
            return None;
        }
        let t = self.track.as_ref()?;
        let n = t.alpha.len().min(t.beta.len());
        if n < 16 {
            return None;
        }
        let br = self.sr / self.params.ls;
        let ph: Vec<f64> = (0..n).map(|k| t.alpha[k] - t.beta[k] * t.b_ref).collect();
        let pts: Vec<(f64, f64, f64)> = ph
            .iter()
            .enumerate()
            .map(|(k, &p)| (k as f64, p, 1.0))
            .collect();
        let (_, slope, _) = super::adp::line_fit_pub(&pts)?;
        // A slope over the bins beyond a plausible timing drift (≤ MAX_LS_STEP samples per
        // symbol) is not a timing drift: pilots turning with their bin (model B, 2π·K·b per
        // symbol) — left to the blind estimate and its lattice.
        let bpts: Vec<(f64, f64, f64)> = (0..n).map(|k| (k as f64, t.beta[k], 1.0)).collect();
        let (_, bslope, _) = super::adp::line_fit_pub(&bpts)?;
        if (bslope * self.params.lu as f64 / TAU).abs() > MAX_LS_STEP {
            return None;
        }
        let d2: Vec<f64> = (2..n)
            .map(|k| ph[k] - 2.0 * ph[k - 1] + ph[k - 2])
            .collect();
        let s_phi = 3.0 * (d2.iter().map(|d| d * d).sum::<f64>() / d2.len() as f64 / 6.0).sqrt();
        let km = (n - 1) as f64 / 2.0;
        let sxx: f64 = (0..n).map(|k| (k as f64 - km).powi(2)).sum();
        // The correlated part of the jitter (fading, the smoothing): as the values' estimate,
        // the line through the mean phases of 8 blocks of symbols (95 %, Student t, 6 degrees
        // of freedom).
        let g = 8usize;
        let per = n / g;
        let blocks: Vec<(f64, f64, f64)> = (0..g)
            .map(|i| {
                let r = i * per..(i + 1) * per;
                let m = per.max(1) as f64;
                (
                    r.clone().map(|k| k as f64).sum::<f64>() / m,
                    r.map(|k| ph[k]).sum::<f64>() / m,
                    1.0,
                )
            })
            .collect();
        let s_block = if per >= 2 {
            super::adp::line_fit_pub(&blocks).map_or(0.0, |b| 2.45 * b.2)
        } else {
            0.0
        };
        let unc = (2.0 * s_phi / sxx.sqrt()).max(s_block).max(1e-4 * TAU / br) * br / TAU;
        Some(FineOffset {
            // As the values' own estimate: the whole rotation per symbol, a known grid
            // rotation included.
            residual_hz: (slope + t.rotation) * br / TAU,
            uncertainty_hz: unc,
            m: 1,
            pilots: true,
        })
    }
}

/// Lowest channel SNR (linear) at which a modulation is named (below: `Unknown`).
const MIN_ID_SNR: f64 = 2.0;
/// Fourth moment separating constant-modulus (PSK, 1) from ring constellations (16-QAM 1.32,
/// 64-QAM 1.38); above `QAM_KURT_MAX` the amplitude looks Gaussian (2), not like QAM.
const QAM_KURT_MIN: f64 = 1.16;
/// See [`QAM_KURT_MIN`].
const QAM_KURT_MAX: f64 = 1.75;

/// Modulation of one channel (O-34) from its statistics (see the module docs). A class is
/// named only when its own test passes **and** its competitors are rejected; a competitor
/// counts as rejected only if it would show a clearly measurable statistic at this SNR and
/// does not — otherwise the answer is `Unknown`.
///
/// * Expected coherence of M-PSK at channel SNR ρ (Gaussian phase noise of variance `1/(2ρ)`
///   per value, twice that for relative values): `e_M = exp(−M²/(4ρ))`, relative
///   `exp(−M²/(2ρ))`; with the SNR not measurable (`NaN`, too short a CP) ρ = ∞.
/// * Pass: coherence ≥ `max(f·e_M, floor)` (f = 0.6 absolute, 0.5 relative); `floor` = 1.5 ×
///   the noise floor `√(ln(4n)/n)` of the coherence with the ω search. Reject: `0.5·e_M ≥
///   floor` and coherence < `0.5·e_M`.
/// * The ω of the M-th power separates QPSK (ω ≈ 0 after ADP) from π/4-DQPSK (the 4th power
///   alternates: ω ≈ π) at the SNR where A_4 itself is detectable.
/// * QAM: no PSK / DPSK test passes, BPSK / QPSK / DBPSK / DQPSK are rejected, and the
///   noise-corrected fourth moment shows rings (`kurtosis` ± 2 se within ([`QAM_KURT_MIN`],
///   [`QAM_KURT_MAX`])). Without a noise estimate κ is not used: `Unknown`.
#[allow(clippy::too_many_arguments)]
fn classify(
    pilot: bool,
    abs_coh: &[f64; 4],
    abs_omega: &[f64; 4],
    rel_coh: &[f64; 4],
    rel4_phase: f64,
    (rot_full, rot4): (bool, bool),
    snr: f64,
    kurtosis: f64,
    kurtosis_se: f64,
    n: usize,
) -> ChannelMod {
    use std::f64::consts::FRAC_PI_2;
    if pilot || abs_coh[0] >= PILOT_COHERENCE {
        return ChannelMod::Pilot;
    }
    if snr < MIN_ID_SNR {
        return ChannelMod::Unknown;
    }
    // Coherence of pure noise with the ω search: ≈ √(ln(4n)/n) at its maximum.
    let n = n.max(2) as f64;
    let floor = 1.5 * ((4.0 * n).ln() / n).sqrt();
    let rho = if snr.is_finite() && snr > 0.0 {
        snr
    } else {
        f64::INFINITY
    };
    let ea = |m: f64| (-(m * m) / (4.0 * rho)).exp();
    let er = |m: f64| (-(m * m) / (2.0 * rho)).exp();
    let pass = |c: f64, e: f64, f: f64| c >= (f * e).max(floor);
    let rej = |c: f64, e: f64| 0.5 * e >= floor && c < 0.5 * e;
    let near0 = |w: f64| w.abs() < FRAC_PI_2;
    let (a2, a4, a8) = (abs_coh[1], abs_coh[2], abs_coh[3]);
    let (r2, r4) = (rel_coh[1], rel_coh[2]);
    let a2_rej = rej(a2, ea(2.0));
    let a4_rej = rej(a4, ea(4.0));
    let r2_rej = rej(r2, er(2.0));
    let r4_rej = rej(r4, er(4.0));
    if pass(a2, ea(2.0), 0.6) {
        // BPSK (DBPSK has the same points); an alternating square (ω ≈ π) is not BPSK — only
        // decidable with the rotation per symbol known.
        return if !rot_full || near0(abs_omega[1]) {
            ChannelMod::Bpsk
        } else {
            ChannelMod::Unknown
        };
    }
    if pass(a4, ea(4.0), 0.6) {
        if !a2_rej {
            return ChannelMod::Unknown;
        }
        // ω ≈ 0: QPSK; ω ≈ π (the 4th power alternates): π/4-DQPSK — only with the rotation
        // per symbol known (else a QPSK rotating by π/4 per symbol looks the same).
        return match (rot4, near0(abs_omega[2])) {
            (false, _) => ChannelMod::QpskOrPi4,
            (true, true) => ChannelMod::Qpsk,
            (true, false) => ChannelMod::Pi4Dqpsk,
        };
    }
    if pass(r4, er(4.0), 0.5) && rel4_phase.abs() > FRAC_PI_2 && a2_rej {
        return if rot4 {
            ChannelMod::Pi4Dqpsk
        } else {
            ChannelMod::DqpskOrPi4
        };
    }
    // 8-PSK: QPSK and π/4-DQPSK (8 absolute positions too, but a coherent relative 4th
    // power) rejected, and the absolute / relative 4th powers — ≈ 0 for 8-PSK — not
    // significant (a channel degraded beyond its SNR, e.g. cut at the band edge, can push a
    // π/4-DQPSK below the rejection level without making it 8-PSK).
    if pass(a8, ea(8.0), 0.6)
        && (!rot_full || near0(abs_omega[3]))
        && a4_rej
        && a2_rej
        && r4_rej
        && a4 < floor
        && r4 < floor
    {
        return ChannelMod::Psk8;
    }
    if pass(r2, er(2.0), 0.6) && a2_rej {
        return ChannelMod::Dbpsk;
    }
    if pass(r4, er(4.0), 0.5) && (!rot4 || near0(rel4_phase)) && a4_rej && r2_rej {
        return if rot4 {
            ChannelMod::Dqpsk
        } else {
            ChannelMod::DqpskOrPi4
        };
    }
    // Amplitude rings, every PSK / DPSK hypothesis rejected.
    let rings = kurtosis.is_finite() && {
        let se = if kurtosis_se.is_finite() {
            kurtosis_se
        } else {
            0.0
        };
        kurtosis - 2.0 * se > QAM_KURT_MIN && kurtosis + 2.0 * se < QAM_KURT_MAX
    };
    if rings && a2_rej && a4_rej && r2_rej && r4_rej {
        ChannelMod::Qam
    } else {
        ChannelMod::Unknown
    }
}

/// Quantity of the channels × symbols matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum MatrixKind {
    /// Amplitude, dB re. the channel RMS.
    Amplitude,
    /// Absolute phase, rad.
    Phase,
    /// Phase difference to the previous symbol, rad.
    RelPhase,
}

/// Full FFT spectrum (dB, LU bins in signed order: index `i` ↔ bin `i − LU/2`) of symbol `k`
/// of the analysis `a` (O-30), recomputed from the prepared signal.
pub fn symbol_spectrum(z: &[Complex32], a: &ChannelAnalysis, k: usize) -> Vec<f32> {
    symbol_spectrum_at(z, a, k, a.params.offset_hz, 0.0)
}

/// Smallest distance (fraction of the bin spacing) between a symbol's own grid and the
/// channel grid for which [`symbol_spectrum_shown`] shows the symbol on its own grid. At
/// 0.2 bin a tone leaks ≈ −14 dB into the neighbouring bin; the display keeps the channel grid
/// below that.
pub const OWN_GRID_MIN_BINS: f64 = 0.2;
/// Least CP coherence of a [`symbol_grid`] pick (raised for short guard intervals, see
/// [`own_grid_threshold`]).
pub const OWN_GRID_COHERENCE: f64 = 0.5;

/// The frequency grid a symbol's own cyclic prefix gives (O-30): see [`symbol_grid`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct SymbolGrid {
    /// Virtual shift that puts the symbol's tones on the FFT bins, Hz: the one nearest the
    /// analysis shift, so the bin numbers stay (a section lies in `−0.47 < delta/spacing ≤
    /// 0.53`; a single symbol of a section near the cut keeps the section's side, so it may lie
    /// slightly beyond, by about the 0.1-bin agreement; see [`OWN_GRID_WRAP`]).
    pub offset_hz: f64,
    /// Its distance from the analysis shift, Hz (`offset_hz − params.offset_hz`).
    pub delta_hz: f64,
    /// Normalized CP correlation of the symbols used (0…1).
    pub coherence: f64,
    /// Start of the symbol's own useful part relative to the analysis timing `u_k`, samples
    /// (the end of its best CP window; within ±LS/2).
    pub timing_shift: f64,
}

/// Grid of symbol `k`: the fractional frequency offset (modulo the spacing `SR/LU_frac`) of
/// the CP correlation `Σ z[n]·z*[n + LU_frac]` (read with the band-limited interpolator) over
/// the symbol's own guard interval. Every signal whose tones lie on one LU grid repeats after
/// LU up to the phase `2π·offset·LU_frac/SR` inside the CP, whatever the modulation.
///
/// The CP position is searched within ±LS/2 of the analysis CP `[u − LG, u)` (a section of the
/// record may also be timed differently), at one shift for symbol k and a neighbour: the
/// maximum of `max(|Σₖ(m) + Σₖ₋₁(m)|, |Σₖ(m) + Σₖ₊₁(m)|)` over the moving sums of LG products,
/// summed coherently (a single symbol's peak jitters by several samples at a short LG and a
/// few dB SNR, and chance peaks of noise or of the modulation do not add up in phase; at the
/// boundary of a section only one neighbour shares the CP). At that shift:
/// * symbol k is not at the edge of the search (`|shift| < LS/2 − LG/2`), the pair beats the
///   analysis CP window by [`own_grid_beat`], and symbol k is
///   coherent (`|Σ|/√(Σ|x|²·Σ|y|²)`) at least [`OWN_GRID_COHERENCE`];
/// * at least one neighbour is coherent at the same shift (at least
///   [`own_grid_neighbour_threshold`]) with the same offset (within 0.1 bin): unrelated chance
///   peaks of noise or multipath ISI do not agree, while at the boundary of a section one
///   neighbour still does;
/// * the sum over symbol k and its agreeing neighbours reaches [`own_grid_threshold`].
///
/// The thresholds count the independent samples of a CP window, [`own_grid_samples`]: a
/// narrowband signal (few channels for the FFT size) has far fewer than LG, and its chance CP
/// correlations at other shifts reach 0.7…0.9.
///
/// `None` otherwise. Accuracy: the CP estimator's ≈ `SR/(2π·LU)/√(2·N·ρ²/(1 − ρ²))` with
/// N = 2…3·LG (≈ 0.6 Hz at LU 256, LG 64, SR 9600 and ρ = 0.5), far below the
/// [`OWN_GRID_MIN_BINS`] decision. With a short guard interval (LG ≤ LU/16) at a low SNR a
/// genuine section can still be missed on some symbols (shown on the channel grid).
pub fn symbol_grid(z: &[Complex32], a: &ChannelAnalysis, k: usize) -> Option<SymbolGrid> {
    type Acc = (C64, f64, f64);
    let p = &a.params;
    if a.nsym == 0 || p.lg == 0 {
        return None;
    }
    let lu_frac = p
        .lu_frac
        .filter(|f| f.is_finite() && *f > 0.0)
        .unwrap_or(p.lu as f64);
    let step = lu_frac / p.lu as f64;
    let lg = p.lg;
    // Candidate CP starts: LS (in steps) centred on the analysis CP start.
    let span = (p.ls / step).round().max(1.0) as usize;
    let mid = span / 2;
    let half = mid as f64 * step;
    let offset_of = |c: C64| -c.arg() * a.sr / (TAU * lu_frac);
    let coh = |s: &Acc| s.0.norm() / (s.1 * s.2).sqrt();
    let k = k.min(a.nsym - 1);
    // The moving sums (Σ, Σ|x|², Σ|y|²) of LG products of symbol j at every candidate shift.
    let sums = |j: usize| -> Vec<Acc> {
        let t0 = a.symbol_starts[j] - lg as f64 * step - half;
        let prod: Vec<Acc> = (0..span + lg)
            .map(|m| {
                let t = t0 + m as f64 * step;
                let x = super::interp(z, t);
                let y = super::interp(z, t + lu_frac);
                (x * y.conj(), x.norm_sqr(), y.norm_sqr())
            })
            .collect();
        let mut acc = prod[..lg]
            .iter()
            .fold((C64::new(0.0, 0.0), 0.0, 0.0), |s, v| {
                (s.0 + v.0, s.1 + v.1, s.2 + v.2)
            });
        let mut out = Vec::with_capacity(span + 1);
        out.push(acc);
        for m in 1..=span {
            let (o, i) = (prod[m - 1], prod[m + lg - 1]);
            acc = (acc.0 - o.0 + i.0, acc.1 - o.1 + i.1, acc.2 - o.2 + i.2);
            out.push(acc);
        }
        out
    };
    let own = sums(k);
    let neighbours: Vec<Vec<Acc>> = [k.checked_sub(1), (k + 1 < a.nsym).then_some(k + 1)]
        .into_iter()
        .flatten()
        .map(sums)
        .collect();
    // Symbol k with either neighbour, summed coherently (the CP of one section has one
    // phase; chance peaks of noise or of the modulation do not add up), the better pair: at
    // the boundary of a section only one neighbour shares the CP.
    let score = |m: usize| {
        neighbours
            .iter()
            .map(|n| (own[m].0 + n[m].0).norm())
            .fold(own[m].0.norm(), f64::max)
    };
    let m = (0..=span).max_by(|&x, &y| score(x).total_cmp(&score(y)))?;
    let dm = m.abs_diff(mid) as f64;
    let at = own[m];
    if dm >= mid as f64 - lg as f64 / 2.0
        || score(m) < own_grid_beat(dm / lg as f64) * score(mid)
        || coh(&at).is_nan()
        || coh(&at) < OWN_GRID_COHERENCE
    {
        return None;
    }
    let tol_f = 0.1 * a.shift;
    let n_eff = own_grid_samples(a);
    let thr_n = own_grid_neighbour_threshold(n_eff, span);
    let (mut c, mut p1, mut p2) = at;
    let mut count = 1;
    for n in &neighbours {
        let s = n[m];
        if coh(&s) >= thr_n && super::wrap(offset_of(s.0) - offset_of(at.0), a.shift).abs() <= tol_f
        {
            count += 1;
            c += s.0;
            p1 += s.1;
            p2 += s.2;
        }
    }
    let coherence = coh(&(c, p1, p2));
    if count < 2 || coherence.is_nan() || coherence < own_grid_threshold(n_eff, span, count) {
        return None;
    }
    let r = (offset_of(c) - p.offset_hz).rem_euclid(a.shift);
    let wrap_at = |r: f64| {
        if r > OWN_GRID_WRAP * a.shift {
            r - a.shift
        } else {
            r
        }
    };
    let delta_hz = if (r / a.shift - OWN_GRID_WRAP).abs() < OWN_GRID_SECTION_MARGIN {
        // Near the cut: the section's wrap, not the symbol's (whose estimate may fall on
        // either side). The CP sums of the symbols around k at the same shift that agree with
        // it (coherent at least `thr_n`, offset within 0.1 bin of symbol k and its agreeing
        // neighbours), outwards up to OWN_GRID_SECTION symbols, ending at the first
        // OWN_GRID_SECTION_GAP misses in a row: about the same set for every symbol of the
        // section, its noise √N times smaller.
        let mut sc = at.0;
        let ref_off = offset_of(c);
        let at_m = |j: usize| -> Acc {
            let t0 = a.symbol_starts[j] - lg as f64 * step - half + m as f64 * step;
            (0..lg).fold((C64::new(0.0, 0.0), 0.0, 0.0), |s, i| {
                let t = t0 + i as f64 * step;
                let x = super::interp(z, t);
                let y = super::interp(z, t + lu_frac);
                (s.0 + x * y.conj(), s.1 + x.norm_sqr(), s.2 + y.norm_sqr())
            })
        };
        for dir in [-1i64, 1] {
            let mut misses = 0;
            for d in 1..=OWN_GRID_SECTION as i64 {
                let j = k as i64 + dir * d;
                if j < 0 || j >= a.nsym as i64 || misses >= OWN_GRID_SECTION_GAP {
                    break;
                }
                // Symbol k's neighbours: their moving sums at shift m are already there.
                let v = match (d, dir) {
                    (1, -1) => neighbours[0][m],
                    (1, _) => neighbours[neighbours.len() - 1][m],
                    _ => at_m(j as usize),
                };
                if coh(&v) >= thr_n && super::wrap(offset_of(v.0) - ref_off, a.shift).abs() <= tol_f
                {
                    misses = 0;
                    sc += v.0;
                } else {
                    misses += 1;
                }
            }
        }
        let sec = wrap_at((offset_of(sc) - p.offset_hz).rem_euclid(a.shift));
        // The symbol's own delta on the section's side of the cut.
        if (r - a.shift - sec).abs() < (r - sec).abs() {
            r - a.shift
        } else {
            r
        }
    } else {
        wrap_at(r)
    };
    Some(SymbolGrid {
        offset_hz: p.offset_hz + delta_hz,
        delta_hz,
        coherence,
        timing_shift: (m as f64 - mid as f64) * step,
    })
}

/// Where [`SymbolGrid::delta_hz`] wraps, as a fraction of the spacing: a section's delta lies
/// in `(−0.47, 0.53]` of the spacing (a single symbol of a section near the cut keeps the
/// section's side, so it may lie slightly beyond, by about the 0.1-bin agreement). A section about half a bin off is about as near to the
/// grid above as below; with the cut at exactly ±0.5 the estimate's jitter flipped the sign
/// (and the bin numbering, by one bin) from symbol to symbol of such a section. Off the
/// middle (the estimate jitters by ≈ 0.01 bin; the record of GitHub #34 sits at −0.44 bin),
/// one choice holds for the whole section.
///
/// Near the cut (within [`OWN_GRID_SECTION_MARGIN`] of it) the side is the section's: taken
/// from the CP sum of up to [`OWN_GRID_SECTION`] agreeing symbols on each side of the symbol
/// at its shift, so the noisy estimate of one symbol of a section sitting near the cut (e.g.
/// −0.45 bin) does not wrap it to +0.55 and move its bars by one bin column. The rule depends
/// only on the record and the symbol, not on the stepping history.
pub const OWN_GRID_WRAP: f64 = 0.53;

/// Distance from [`OWN_GRID_WRAP`] (fraction of the spacing) within which [`symbol_grid`] takes
/// the wrap from the section; farther off it is the symbol's own (as before).
pub const OWN_GRID_SECTION_MARGIN: f64 = 0.2;

/// Most symbols on each side of a symbol that decide the section's wrap in [`symbol_grid`].
pub const OWN_GRID_SECTION: usize = 32;

/// Misses in a row (symbols not agreeing with the section) that end the section on one side
/// in [`symbol_grid`]'s wrap decision.
pub const OWN_GRID_SECTION_GAP: usize = 2;

/// Share of the FFT band ([`ChannelAnalysis::channel_bins`]' extent over LU) from which a CP
/// window of LG samples counts as LG independent samples in [`symbol_grid`].
pub const OWN_GRID_FULL_BAND: f64 = 0.25;

/// Independent samples of a CP window for the thresholds of [`symbol_grid`]:
/// `LG · min(1, occupied / OWN_GRID_FULL_BAND)`, the occupied share of the FFT band from the
/// extent of the channel bins (the analysed bins without channels), at least 1. A signal of
/// bandwidth B has only ≈ LG·B/SR independent samples in LG; the noise of the whole band adds
/// more, so a quarter of the band already counts in full (no chance switch of the data symbols
/// was seen there, while 2…17 % of the band switched up to half the records at LG 16…64).
pub fn own_grid_samples(a: &ChannelAnalysis) -> usize {
    let p = &a.params;
    let extent = match (a.channel_bins.iter().min(), a.channel_bins.iter().max()) {
        (Some(lo), Some(hi)) => (hi - lo + 1).max(1) as f64,
        _ => a.nbins.max(1) as f64,
    };
    let share = (extent / p.lu.max(1) as f64 / OWN_GRID_FULL_BAND).min(1.0);
    ((p.lg as f64 * share).round() as usize).max(1)
}

/// Coherence a neighbour needs at the shift chosen by [`symbol_grid`]:
/// `√((7 + ln(span/LG))/LG)`, at least [`OWN_GRID_COHERENCE`]. Noise exceeds coherence x in
/// one window of LG samples with the probability `exp(−LG·x²)`; the shift is chosen on the
/// pair over about `span/LG` independent windows, so the bound keeps the chance of a noise
/// neighbour passing below 10⁻³ there (≈ 1.06 at LG 8 — no own grid —, 0.78 at LG 16, 0.54 at
/// LG 32 and LS 288, 0.5 from LG 40).
pub fn own_grid_neighbour_threshold(lg: usize, span: usize) -> f64 {
    let lg = lg.max(1) as f64;
    let n = (span as f64 / lg).max(1.0);
    OWN_GRID_COHERENCE.max(((7.0 + n.ln()) / lg).sqrt())
}

/// How much more correlated (coherent sum of symbol k and its better neighbour) a CP window
/// away from the analysis timing must be than the analysis CP window for [`symbol_grid`] to
/// take it, once the windows no longer overlap: see [`own_grid_beat`]. A real record's data
/// part with multipath has chance peaks up to ≈ 1.7 times its own (weak) CP correlation, a
/// section on another timing 3 or more.
pub const OWN_GRID_BEAT: f64 = 2.0;

/// The factor of [`OWN_GRID_BEAT`] for a CP window `shift = d·LG` samples from the analysis CP
/// window. While the windows overlap, a genuine CP at the shift still correlates over the
/// `LG − |shift|` common samples of the analysis window, so it beats that one only by
/// `r = 1/(1 − d)`: the factor asks for 30 % of that excess, `1 + 0.3·(r − 1)`, at most
/// [`OWN_GRID_BEAT`]; 1 (no test) within LG/8, where the peak of a symbol's own CP jitters.
pub fn own_grid_beat(d: f64) -> f64 {
    let d = d.abs();
    if d <= 0.125 {
        1.0
    } else if d >= 1.0 {
        OWN_GRID_BEAT
    } else {
        OWN_GRID_BEAT.min(1.0 + 0.3 * (1.0 / (1.0 - d) - 1.0))
    }
}

/// Least coherence of the CP sums of symbol k and its agreeing neighbours in [`symbol_grid`]
/// (≈ 2 dB SNR): the data part of a real record with multipath reaches ≈ 0.55 at chance
/// shifts, a section on another grid 0.6 at 3 dB and 0.85 or more at 10 dB.
pub const OWN_GRID_SUM_COHERENCE: f64 = 0.6;

/// Coherence the CP sums of `count` symbols at the chosen shift need in [`symbol_grid`]:
/// [`OWN_GRID_SUM_COHERENCE`], raised for a short guard interval to
/// `√(ln(span/LG)/(count·LG))` + 0.25 — the shift is the maximum over about `span/LG`
/// independent windows, which raises the coherence of noise by about that much.
pub fn own_grid_threshold(lg: usize, span: usize, count: usize) -> f64 {
    let lg = lg.max(1) as f64;
    let n = (span as f64 / lg).max(2.0);
    OWN_GRID_SUM_COHERENCE.max((n.ln() / (lg * count.max(1) as f64)).sqrt() + 0.25)
}

/// The spectrum of symbol `k` as the Channels tab shows it (O-30).
#[derive(Debug, Clone, PartialEq)]
pub struct ShownSpectrum {
    /// dB per bin, as [`symbol_spectrum`].
    pub db: Vec<f32>,
    /// The symbol's own grid when it is shown on it (it lies ≥ [`OWN_GRID_MIN_BINS`] off the
    /// channel grid); `None`: shown on the channel grid (the analysis shift).
    pub own_grid: Option<SymbolGrid>,
}

/// [`symbol_spectrum`] of symbol `k`, or the spectrum on the symbol's own grid
/// ([`symbol_grid`]) when that lies at least [`OWN_GRID_MIN_BINS`] of a bin off the channel
/// grid. A section of the record whose tones sit between the channels (e.g. an HF modem's
/// odd-tone end section on another frequency grid than its data symbols) is otherwise smeared
/// over every bin by the rectangular window's leakage; on its own grid it shows its tones, as
/// SA's spectrum of the symbol does. Such a section may also be timed differently (in the
/// record of GitHub #34 its CP lies about 46 samples before the data symbols' timing): its FFT
/// window then starts `backoff` before its own useful part ([`SymbolGrid::timing_shift`]), so
/// that it does not take in the next symbol. The symbols on the channel grid are unchanged.
pub fn symbol_spectrum_shown(z: &[Complex32], a: &ChannelAnalysis, k: usize) -> ShownSpectrum {
    let own = symbol_grid(z, a, k).filter(|g| g.delta_hz.abs() >= OWN_GRID_MIN_BINS * a.shift);
    let (offset, du) = own.map_or((a.params.offset_hz, 0.0), |g| (g.offset_hz, g.timing_shift));
    ShownSpectrum {
        db: symbol_spectrum_at(z, a, k, offset, du),
        own_grid: own,
    }
}

/// [`symbol_spectrum`] with the virtual shift `offset_hz` instead of the analysis shift and
/// the useful part moved by `du` samples.
fn symbol_spectrum_at(
    z: &[Complex32],
    a: &ChannelAnalysis,
    k: usize,
    offset_hz: f64,
    du: f64,
) -> Vec<f32> {
    let p = &a.params;
    let lu = p.lu;
    let u = a.symbol_starts[k.min(a.nsym - 1)];
    let grid = Grid::new(lu, p.lu_frac);
    // The moved window may leave the fragment at its ends: then the analysis window.
    let Some((s, _)) = grid
        .window(z.len(), u + du, p.backoff)
        .or_else(|| grid.window(z.len(), u, p.backoff))
    else {
        return vec![-120.0; lu];
    };
    let fft = FftPlanner::<f64>::new().plan_fft_forward(lu);
    let mut buf = Vec::with_capacity(lu);
    grid.fft(z, s, a.sr, offset_hz, a.params.phase_origin, &fft, &mut buf);
    let bin0 = -((lu / 2) as i64);
    (0..lu)
        .map(|i| {
            let v = buf[bin_index(bin0 + i as i64, lu)];
            (10.0 * v.norm_sqr().max(1e-30).log10()) as f32
        })
        .collect()
}

/// Number of clusters of a constellation (points on the unit circle by angle): the smallest
/// M in {1, 2, 4, 8} whose M-th power is coherent (≥ 0.7); 0 if none. Used to check e.g. that
/// the relative constellation of π/4-DQPSK has 4 points.
pub fn angle_clusters(pts: &[Complex32]) -> u32 {
    for m in [1, 2, 4, 8] {
        let s: C64 = pts.iter().map(|v| unit_pow(c64(*v), m)).sum();
        if s.norm() / pts.len().max(1) as f64 >= 0.7 {
            return m as u32;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ofdm::test_util::analytic;
    use sa_gen::{OfdmModulation, OfdmParams, add_awgn, ofdm};

    fn run(p: &OfdmParams, snr: Option<f64>, offset: f64) -> ChannelAnalysis {
        let mut x = ofdm(p);
        if let Some(s) = snr {
            x = add_awgn(&x, s, 9);
        }
        let z = analytic(&x, p.sample_rate);
        let mut c = ChannelParams::new(p.lu, p.lg, p.ls() as f64, p.lg as f64);
        c.offset_hz = offset;
        // The generator's carrier is on the grid (the offset is the generator's): no rotation.
        c.symbol_rotation = Some(0.0);
        analyze_channels(&z, p.sample_rate, true, &c, &sa_dsp::no_progress).unwrap()
    }

    #[test]
    fn test2_pi4_dqpsk_relative_has_4_points() {
        let p = OfdmParams::test2().with_duration(5.0);
        let a = run(&p, Some(25.0), 0.0);
        assert_eq!(a.channel_bins.len(), 30);
        assert_eq!(a.channel_bins[0], 5);
        assert!(a.pilots.is_empty());
        assert_eq!(a.model, PilotModel::A);
        assert_eq!(a.dominant_modulation(), Some(ChannelMod::Pi4Dqpsk));
        let rel = a.constellation(12, true, 1, 0, None);
        assert_eq!(angle_clusters(&rel), 4);
        let abs = a.constellation(12, false, 1, 0, None);
        assert_eq!(angle_clusters(&abs), 8);
        // Relative points at odd multiples of π/4.
        let m: C64 = rel.iter().map(|v| unit_pow(c64(*v), 4)).sum::<C64>() / rel.len() as f64;
        assert!(
            (m.arg().abs() - std::f64::consts::PI).abs() < 0.2,
            "{}",
            m.arg()
        );
    }

    #[test]
    fn edge_gain_of_the_band_filter() {
        let (sr, bin) = (8000.0, 200.0);
        // Deep inside: 1; centred on the edge: about half the power (a little more: the
        // transition band lies outside the band); 0.4 bin outside: less.
        assert_eq!(edge_gain(2000.0, 200.0, 8000.0, bin, sr), 1.0);
        let near = edge_gain(1500.0, 200.0, 3000.0, bin, sr);
        assert!(near > 0.99 && near < 1.0, "{near}");
        let at = edge_gain(3000.0, 200.0, 3000.0, bin, sr);
        assert!((0.5..0.62).contains(&at), "{at}");
        let out = edge_gain(3080.0, 200.0, 3000.0, bin, sr);
        assert!(out < at && out > 0.05, "{out}");
        // Symmetric at the lower edge.
        let lo = edge_gain(200.0, 200.0, 3000.0, bin, sr);
        assert!((lo - at).abs() < 1e-9, "{lo} {at}");
    }

    #[test]
    fn noise_aware_modulation_at_10_db_and_unknown_when_undecidable() {
        // Per-channel noise estimate close to the truth, and the right class at 10 dB.
        let p = OfdmParams::test2().with_duration(10.0);
        let a = run(&p, Some(10.0), 0.0);
        assert_eq!(a.dominant_modulation(), Some(ChannelMod::Pi4Dqpsk));
        let snr: Vec<f64> = a.modulation.iter().map(|m| m.snr_db).collect();
        assert!(snr.iter().all(|s| (8.0..20.0).contains(s)), "{snr:?}");
        let mut q = OfdmParams::drm(12000.0).with_duration(20.0);
        q.seed = 3;
        let a = run(&q, Some(10.0), 0.0);
        let k: Vec<(f64, f64, f64)> = a
            .modulation
            .iter()
            .take(6)
            .map(|m| (m.snr_db, m.kurtosis, m.kurtosis_se))
            .collect();
        assert_eq!(a.dominant_modulation(), Some(ChannelMod::Qam), "{k:?}");
        // Far below the decision SNR: not a confident class.
        let a = run(&p, Some(-6.0), 0.0);
        let d = a.dominant_modulation();
        assert!(
            d.is_none_or(|m| m == ChannelMod::Unknown || m == ChannelMod::Pi4Dqpsk),
            "{d:?}"
        );
    }

    #[test]
    fn classify_rules() {
        // Rotation per symbol known (removed).
        const K: (bool, bool) = (true, true);
        let z = [0.0; 4];
        let pi = std::f64::consts::PI;
        let coh = |a4: f64| [0.0, 0.0, a4, a4];
        // QPSK at 12 dB: κ ≈ 1, A_4 ≈ 0.77 at ω ≈ 0.
        let m = classify(
            false,
            &coh(0.77),
            &z,
            &[0.0, 0.0, 0.6, 0.6],
            0.0,
            K,
            16.0,
            1.0,
            0.03,
            3000,
        );
        assert_eq!(m, ChannelMod::Qpsk);
        // π/4-DQPSK at 5.5 dB: A_4 ≈ 0.3 found at ω ≈ π (alternating), R_4 below its floor.
        let w = [0.0, 0.0, pi, 0.0];
        let m = classify(
            false,
            &coh(0.3),
            &w,
            &[0.0, 0.0, 0.05, 0.0],
            pi,
            K,
            3.5,
            1.0,
            0.05,
            1300,
        );
        assert_eq!(m, ChannelMod::Pi4Dqpsk);
        // 16-QAM at 11 dB: κ ≈ 1.32 ± 0.07, all PSK hypotheses rejected.
        let r = [0.0, 0.02, 0.04, 0.0];
        let m = classify(false, &coh(0.17), &z, &r, 0.0, K, 13.0, 1.32, 0.07, 750);
        assert_eq!(m, ChannelMod::Qam);
        // Same κ, but A_4 cannot reject QPSK (too low an SNR for e_4 to be measurable).
        let m = classify(false, &coh(0.05), &z, &r, 0.0, K, 2.5, 1.32, 0.02, 300);
        assert_eq!(m, ChannelMod::Unknown);
        // Gaussian data: κ ≈ 2 → not QAM, not PSK.
        let m = classify(false, &coh(0.02), &z, &z, 0.0, K, 30.0, 2.0, 0.02, 3000);
        assert_eq!(m, ChannelMod::Unknown);
        // 8-PSK only when QPSK is rejected.
        let a = [0.0, 0.01, 0.02, 0.7];
        let m = classify(false, &a, &z, &z, 0.0, K, 30.0, 1.0, 0.01, 3000);
        assert_eq!(m, ChannelMod::Psk8);
        // No noise estimate (CP of 1 sample): dispersed points without a PSK structure are
        // Unknown, never QAM.
        let m = classify(
            false,
            &coh(0.1),
            &z,
            &z,
            0.0,
            K,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            3000,
        );
        assert_eq!(m, ChannelMod::Unknown);
        // Below 3 dB channel SNR → Unknown even with some coherence.
        let m = classify(false, &coh(0.5), &z, &z, 0.0, K, 1.5, 1.0, 0.1, 3000);
        assert_eq!(m, ChannelMod::Unknown);
        // Pilot regardless of SNR.
        let m = classify(false, &[0.9; 4], &z, &z, 0.0, K, 1.0, 1.0, 0.0, 3000);
        assert_eq!(m, ChannelMod::Pilot);
        // Rotation per symbol unknown (carrier off the grid, 4K not an integer): the 4-point
        // structure gives the combined classes, never one of the two.
        let u = (false, false);
        let w = [0.0, 0.0, pi, 0.0];
        let m = classify(false, &coh(0.8), &w, &z, 0.0, u, 20.0, 1.0, 0.02, 3000);
        assert_eq!(m, ChannelMod::QpskOrPi4);
        let m = classify(false, &coh(0.8), &z, &z, 0.0, u, 20.0, 1.0, 0.02, 3000);
        assert_eq!(m, ChannelMod::QpskOrPi4);
        let r4 = [0.0, 0.0, 0.7, 0.0];
        let m = classify(false, &coh(0.02), &z, &r4, pi, u, 20.0, 1.0, 0.02, 3000);
        assert_eq!(m, ChannelMod::DqpskOrPi4);
        let m = classify(false, &coh(0.02), &z, &r4, 0.0, u, 20.0, 1.0, 0.02, 3000);
        assert_eq!(m, ChannelMod::DqpskOrPi4);
        // 4K an integer (e.g. K = 1/4): decidable without the rotation.
        let m = classify(
            false,
            &coh(0.8),
            &w,
            &z,
            0.0,
            (false, true),
            20.0,
            1.0,
            0.02,
            3000,
        );
        assert_eq!(m, ChannelMod::Pi4Dqpsk);
    }

    #[test]
    fn drm_pilots_service_symbols_and_qam() {
        let p = OfdmParams::drm(12000.0).with_duration(8.0);
        let a = run(&p, Some(30.0), 0.0);
        assert_eq!(a.channel_bins.len(), 101);
        let bins: Vec<i64> = a.pilots.iter().map(|p| p.bin).collect();
        assert_eq!(bins, vec![22 + 17, 22 + 50, 22 + 83]);
        assert!(a.pilots.iter().all(|p| (p.boost_db - 3.0).abs() < 1.5));
        assert_eq!(a.service, Some((15, 0)));
        assert_eq!(a.model, PilotModel::C);
        assert_eq!(a.dominant_modulation(), Some(ChannelMod::Qam));
        // Each = 15, Start+ = 0: the service symbols are single points.
        let pts = a.constellation(30, false, 15, 0, None);
        assert_eq!(angle_clusters(&pts), 1);
    }

    #[test]
    fn virtual_shift_and_sync_to_pilot() {
        let mut p = OfdmParams::windrm(37.495728 * 215.0).with_duration(6.0);
        p.offset_hz = 3.0;
        // Without the shift the pilot rotates; sync to it recovers the offset.
        let a = run(&p, None, 0.0);
        let pb = 7 + 8;
        let s = a.sync_to_pilot(pb).unwrap();
        assert!((s.offset_hz - 3.0).abs() < 0.02, "{s:?}");
        let b = run(&p, None, s.offset_hz);
        let pts = b.constellation(pb, false, 1, 0, None);
        assert_eq!(angle_clusters(&pts), 1);
        // QPSK data channels: 4 absolute points after the correction.
        let q = b.constellation(7 + 3, false, 1, 0, None);
        assert_eq!(angle_clusters(&q), 4);
        assert_eq!(b.dominant_modulation(), Some(ChannelMod::Qpsk));
        assert_eq!(b.model, PilotModel::B);
        // O-36 with 3 pilots.
        let c = a.auto_correct().unwrap();
        assert!(
            (c.offset_hz - 3.0).abs() < 0.02 && (c.ls - 215.0).abs() < 0.01,
            "{c:?}"
        );
    }

    /// O-41: the same grid analysed from two starts (`first_sample` = `f` as the app does it,
    /// and the whole input) with the phase origin at `f` gives the same values, the same
    /// model-B constellation on the common symbols, and a pilot sync from either holds in both.
    #[test]
    fn phase_origin_is_independent_of_the_start() {
        let mut p = OfdmParams::windrm(37.495728 * 215.0).with_duration(6.0);
        p.offset_hz = 3.0;
        let x = ofdm(&p);
        let sr = p.sample_rate;
        let z = analytic(&x, sr);
        let f = 40 * 215 + 37;
        let from = |c: &ChannelParams, start: usize| {
            let mut q = *c;
            q.first_sample = start as f64;
            analyze_channels(&z, sr, true, &q, &sa_dsp::no_progress).unwrap()
        };
        let mut c = ChannelParams::new(p.lu, p.lg, p.ls() as f64, p.lg as f64);
        c.symbol_rotation = Some(0.0);
        // The virtual shift of the signal (≠ 0): the pilots stand still, model B is seen.
        c.offset_hz = 3.0;
        c.phase_origin = f as f64;
        let a = from(&c, f);
        let b = from(&c, 0);
        assert_eq!(a.first_symbol, 0);
        let d = ((a.symbol_starts[0] - b.symbol_starts[0]) / c.ls).round() as usize;
        assert!(d >= 39, "{d}");
        assert_eq!(b.first_symbol, -(d as i64));
        let n = a.nsym.min(b.nsym - d);
        let same = |a: &ChannelAnalysis, b: &ChannelAnalysis, bin: i64| {
            for k in 0..n {
                let (va, vb) = (a.value(k, bin).unwrap(), b.value(k + d, bin).unwrap());
                assert!(
                    (va - vb).norm() <= 1e-3 * va.norm().max(1e-6),
                    "bin {bin} symbol {k}: {va} vs {vb}"
                );
            }
        };
        for &bin in &a.channel_bins {
            same(&a, &b, bin);
        }
        // Model B: the 2π·K·b per symbol is removed from the same symbol index in both.
        // (Set here: the formation test may leave a slice undetermined.)
        let (mut a, mut b) = (a, b);
        a.formation = FormationModel::B;
        b.formation = FormationModel::B;
        let bin = 7 + 3;
        let ca = a.constellation(bin, false, 1, 0, Some((0, n)));
        let cb = b.constellation(bin, false, 1, 0, Some((d, d + n)));
        for (k, (u, v)) in ca.iter().zip(&cb).enumerate() {
            let r = (c64(*u) * c64(*v).conj()).arg();
            assert!(r.abs() < 1e-3, "symbol {k}: {r}");
        }
        // From a wrong shift, sync to the pilot from the later start; the pilot then stands
        // still in both, at the rotation found.
        let pb = 7 + 8;
        let mut c1 = c;
        c1.offset_hz = 3.4;
        let a1 = from(&c1, f);
        let s = a1.sync_to_pilot(pb).unwrap();
        assert!((s.offset_hz - 3.0).abs() < 0.02, "{s:?}");
        let mut c2 = c;
        c2.offset_hz = s.offset_hz;
        c2.rotation = s.rotation;
        for an in [from(&c2, f), from(&c2, 0)] {
            let v = an.channel(pb);
            let m: C64 = v.iter().map(|x| x / x.norm()).sum::<C64>() / v.len() as f64;
            assert!(
                m.norm() > 0.95 && m.arg().abs() < 0.15,
                "pilot {m} (first {})",
                an.first_symbol
            );
        }
        let (a2, b2) = (from(&c2, f), from(&c2, 0));
        for &bin in &a2.channel_bins {
            same(&a2, &b2, bin);
        }
    }

    #[test]
    fn bpsk_and_dbpsk_ids_and_matrix() {
        let mut p = OfdmParams::cis12(7200.0).with_duration(3.0);
        p.modulation = OfdmModulation::Bpsk;
        let a = run(&p, Some(30.0), 0.0);
        assert_eq!(a.dominant_modulation(), Some(ChannelMod::Bpsk));
        let m = a.matrix(MatrixKind::Amplitude);
        assert_eq!(m.len(), a.nbins * a.nsym);
        // Data channels around 0 dB, the empty margin bins far below.
        let row = |b: i64| {
            let j = (b - a.bin_lo) as usize;
            m[j * a.nsym..(j + 1) * a.nsym].iter().sum::<f32>() / a.nsym as f32
        };
        assert!(
            row(6).abs() < 1.0 && row(a.bin_lo) < -20.0,
            "{} {}",
            row(6),
            row(a.bin_lo)
        );
        let sp = a.symbol_db(3);
        assert_eq!(sp.len(), a.nbins);
        assert!(sp.iter().copied().fold(f32::MIN, f32::max) == 0.0);
        assert_eq!(signed_bin(7, 8), -1);
        assert_eq!(bin_index(-1, 8), 7);
    }

    /// Corpus item241 OFDM-59: the top channel of a rolled-off edge (20 dB under the level,
    /// 8.6 dB over its noise) counts; the noise bin beyond does not.
    #[test]
    fn rolled_off_edge_channel_counts() {
        let n = 80;
        let mut p = vec![-55.0f32; n];
        let mut snr = vec![-0.5f32; n];
        for b in 8..=60 {
            p[b] = -22.0;
            snr[b] = 25.0;
        }
        for (b, (lv, sn)) in [
            (61, (-31.2, 16.0)),
            (62, (-32.9, 14.5)),
            (63, (-34.8, 14.4)),
            (64, (-37.1, 12.5)),
            (65, (-39.5, 10.7)),
            (66, (-42.2, 8.6)),
        ] {
            p[b] = lv;
            snr[b] = sn;
        }
        let inband = vec![true; n];
        let o = occupancy_from(p.clone(), 0, true, &inband, Some(&snr), false);
        assert_eq!((o.first_bin, o.last_bin, o.channels), (8, 66, 59), "{o:?}");
        // A cliff (> 6 dB below the neighbour) or a weak bin (< 6 dB over its noise) does not.
        let mut p2 = p.clone();
        p2[66] = -46.0;
        let o = occupancy_from(p2, 0, true, &inband, Some(&snr), false);
        assert_eq!(o.last_bin, 65);
        let mut s2 = snr.clone();
        s2[66] = 5.0;
        let o = occupancy_from(p, 0, true, &inband, Some(&s2), false);
        assert_eq!(o.last_bin, 65);
    }

    /// O-30, a clean level split under multipath: the block of channels counts although the
    /// CP noise test fails (ISI in the CP); a weak shelf apart from the block does not; an
    /// outer skirt bin (4 dB under its neighbour, failing the noise test) does not, but an
    /// edge channel in a multipath notch that passes the noise test does.
    #[test]
    fn clean_split_block_shelf_and_skirt() {
        let n = 120;
        let mut p = vec![-60.0f32; n];
        let mut snr = vec![0.5f32; n];
        for b in 9..=81 {
            p[b] = -41.0 + 0.3 * ((b % 5) as f32 - 2.0);
            snr[b] = 2.5; // ISI: most channels fail the CP test
        }
        // A shelf of a filter or a preamble beyond a gap.
        p[89..=94].fill(-46.0);
        // The skirt below the block.
        p[8] = -45.8;
        snr[8] = 1.5;
        let inband = vec![true; n];
        let o = occupancy_from(p.clone(), 0, true, &inband, Some(&snr), false);
        assert_eq!((o.first_bin, o.last_bin, o.channels), (9, 81, 73), "{o:?}");
        assert!(o.floor_db < -55.0, "{o:?}");
        // The outer bin passes the noise test: an edge channel in a notch, kept.
        snr[8] = 5.6;
        let o = occupancy_from(p, 0, true, &inband, Some(&snr), false);
        assert_eq!((o.first_bin, o.last_bin, o.channels), (8, 81, 74), "{o:?}");
    }

    /// O-30/O-31 (ANgazu's HFDVL record): an adjacent band without the block's CP structure
    /// (another transmission, fading by 12 dB over the record; ≈ 2 dB under the channels over
    /// the 200 symbols of the count) does not extend the block of 73 channels although it is
    /// within the clean split's 6 dB of the channels (without the CP rule: 86, bins 9…94).
    #[test]
    fn adjacent_band_without_cp_does_not_extend_the_block() {
        use rustfft::FftPlanner;
        let mut p = OfdmParams::hf_modem_like(9600.0).with_duration(12.0);
        p.burst = None;
        let sa_core::Samples::Real(x) = ofdm(&p) else {
            unreachable!()
        };
        let n = x.len();
        let px = x.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / n as f64;
        // Band noise over bins 82…94 (the 13 bins above the block), flat.
        let sa_core::Samples::Real(w) = sa_gen::white_noise(n, 1.0, false, 77) else {
            unreachable!()
        };
        let mut spec: Vec<C64> = w.iter().map(|v| C64::new(f64::from(*v), 0.0)).collect();
        let mut planner = FftPlanner::<f64>::new();
        planner.plan_fft_forward(n).process(&mut spec);
        let shift = p.shift();
        let (lo, hi) = (81.5 * shift, 94.5 * shift);
        for (i, v) in spec.iter_mut().enumerate() {
            let f = i.min(n - i) as f64 * p.sample_rate / n as f64;
            if !(lo..=hi).contains(&f) {
                *v = C64::new(0.0, 0.0);
            }
        }
        planner.plan_fft_inverse(n).process(&mut spec);
        let band: Vec<f64> = spec.iter().map(|v| v.re).collect();
        let pb = band.iter().map(|v| v * v).sum::<f64>() / n as f64;
        // Per bin: the channels' power / 73 vs the band's / 13; +1 dB at the start, −11 at the
        // end.
        let g0 = (px / 73.0 / (pb / 13.0)).sqrt();
        let mixed: Vec<f32> = x
            .iter()
            .zip(&band)
            .enumerate()
            .map(|(i, (a, b))| {
                let rel_db = 1.0 - 12.0 * i as f64 / n as f64;
                (f64::from(*a) + b * g0 * 10f64.powf(rel_db / 20.0)) as f32
            })
            .collect();
        let y = add_awgn(&sa_core::Samples::Real(mixed.into()), 20.0, 3);
        let z = analytic(&y, p.sample_rate);
        let c = ChannelParams::new(p.lu, p.lg, p.ls() as f64, p.lg as f64);
        let a = analyze_channels(&z, p.sample_rate, true, &c, &sa_dsp::no_progress).unwrap();
        let bins = &a.channel_bins;
        assert_eq!(
            (bins.len(), bins.first(), bins.last()),
            (73, Some(&9), Some(&81)),
            "{bins:?}"
        );
        // The band at the clean split's level: without the CP test it would count.
        let lv = |b: i64| a.occupancy.power_db[(b - a.occupancy.bin0) as usize];
        assert!(
            lv(83) > lv(40) - 6.0,
            "band {} vs channel {}",
            lv(83),
            lv(40)
        );
    }

    /// O-30 (the HFDVL record's levels): bins beside a clean block that fail the CP noise test
    /// far under the block's SNR (0…1.8 dB against 4.4…7.6) are another signal, not channels;
    /// an edge channel failing the test by a little, an interior bin in a partial notch and the
    /// multipath case (the whole block failing the test) keep their channels.
    #[test]
    fn clean_split_skips_bins_without_cp_structure() {
        let n = 128;
        let mut p = vec![-61.0f32; n];
        let mut snr = vec![0.0f32; n];
        for b in 9..=81 {
            p[b] = -40.5 + 0.8 * ((b % 3) as f32 - 1.0);
            snr[b] = 6.0 + 0.8 * ((b % 4) as f32 - 1.5);
        }
        for b in 82..=94 {
            p[b] = -46.5 + 0.25 * (b - 82) as f32;
            snr[b] = 0.1 * (b - 82) as f32;
        }
        let inband = vec![true; n];
        let o = occupancy_from(p.clone(), 0, true, &inband, Some(&snr), false);
        assert_eq!((o.first_bin, o.last_bin, o.channels), (9, 81, 73), "{o:?}");
        // An edge channel of the block 2 dB down that fails the noise test (a filtered edge
        // channel) is kept: it follows the block's edge level.
        let (mut p2, mut s2) = (p.clone(), snr.clone());
        p2[82..=94].fill(-61.0);
        s2[82..=94].fill(0.0);
        p2[82] = -42.5;
        s2[82] = 2.5;
        let o = occupancy_from(p2.clone(), 0, true, &inband, Some(&s2), false);
        assert_eq!((o.first_bin, o.last_bin, o.channels), (9, 82, 74), "{o:?}");
        // A band at the channels' level beyond it is counted with them (only a band clearly
        // under the block's edge is removed).
        s2[82] = 3.8;
        p2[83..=94].fill(-40.7);
        s2[83..=94].fill(1.0);
        let o = occupancy_from(p2, 0, true, &inband, Some(&s2), false);
        assert_eq!((o.first_bin, o.last_bin, o.channels), (9, 94, 86), "{o:?}");
        // A bin inside the block in a partial notch (4 dB down, failing the test) is kept.
        let (mut p3, mut s3) = (p.clone(), snr.clone());
        p3[82..=94].fill(-61.0);
        s3[82..=94].fill(0.0);
        p3[40] = -44.5;
        s3[40] = 1.0;
        let o = occupancy_from(p3, 0, true, &inband, Some(&s3), false);
        assert_eq!((o.first_bin, o.last_bin, o.channels), (9, 81, 73), "{o:?}");
        // Multipath: the block fails the test too; the bins at the block's level are kept.
        snr[9..=81].fill(2.5);
        p[82..=94].fill(-43.0);
        snr[82..=94].fill(1.0);
        let o = occupancy_from(p, 0, true, &inband, Some(&snr), false);
        assert_eq!((o.first_bin, o.last_bin, o.channels), (9, 94, 86), "{o:?}");
    }

    /// O-30 / O-31: no channel of the block is lost to a band beside it: a strong band (+12 dB)
    /// whose leakage fails the noise test of the block's 6 top channels is counted with the
    /// block, on either side; so is a band at the channels' level after a rolled-off edge
    /// (the outer 4 channels 3 dB down, failing the noise test); a band 6 dB under the block
    /// around the clean split's threshold (its bins above and under it) is out wholly, also
    /// after the rolled-off edge.
    #[test]
    fn neighbour_bands_never_take_a_block_channel() {
        // 256 bins: SR/2 (counted only at the signal level) far from the bins in use.
        let n = 256;
        let inband = vec![true; n];
        let base = || {
            let mut p = vec![-61.0f32; n];
            let mut snr = vec![0.0f32; n];
            for b in 9..=81 {
                p[b] = -40.0 + 0.3 * ((b % 3) as f32 - 1.0);
                snr[b] = 15.0;
            }
            (p, snr)
        };
        let span = |p: Vec<f32>, s: Vec<f32>| {
            let o = occupancy_from(p, 0, true, &inband, Some(&s), false);
            assert!(
                (9..=81).all(|b| o.occupied[b]),
                "a block channel lost: {o:?}"
            );
            (o.first_bin, o.last_bin, o.channels)
        };
        // +12 dB above; the block's top channels 76…81 read the noise test down to −3 dB.
        let (mut p, mut s) = base();
        for (k, b) in (76..=81).enumerate() {
            s[b] = 2.0 - k as f32;
            p[b] += [0.2, 0.3, 0.5, 0.9, 1.0, 3.5][k];
        }
        for b in 82..=94 {
            p[b] = -28.0 + 0.4 * ((b % 2) as f32);
            s[b] = 1.0;
        }
        assert_eq!(span(p, s), (9, 94, 86));
        // The same below the block (bins 2…8, the top channels 9…14).
        let (mut p, mut s) = base();
        for (k, b) in (9..=14).rev().enumerate() {
            s[b] = 2.0 - k as f32;
            p[b] += [0.2, 0.3, 0.5, 0.9, 1.0, 3.5][k];
        }
        for b in 2..=8 {
            p[b] = -28.0 + 0.4 * ((b % 2) as f32);
            s[b] = 1.0;
        }
        assert_eq!(span(p, s), (2, 81, 80));
        // The outer 4 channels rolled off by 0.75…3 dB, failing the noise test.
        let rolled = || {
            let (mut p, mut s) = base();
            for (k, b) in (78..=81).enumerate() {
                p[b] = -40.0 - 0.75 * (k + 1) as f32;
                s[b] = 3.0;
            }
            (p, s)
        };
        // A band at the channels' level beyond it: counted.
        let (mut p, mut s) = rolled();
        for b in 82..=94 {
            p[b] = -40.0 + 0.4 * ((b % 2) as f32);
            s[b] = 1.0;
        }
        assert_eq!(span(p, s), (9, 94, 86));
        // A band 6 dB under the block around the clean split's threshold (−46), bins above and
        // under it with gaps of 1…2 bins: out wholly, flat or rolled-off edge.
        for mut ps in [base(), rolled()] {
            for (k, b) in (82..=94).enumerate() {
                ps.0[b] = if k % 3 == 1 { -46.5 } else { -45.6 };
                ps.1[b] = 1.5;
            }
            assert_eq!(span(ps.0, ps.1), (9, 81, 73));
        }
    }

    /// O-36: the rotation from the scattered pilots (mod 2π/3) and the data's 4th power
    /// (mod π/2) under both data hypotheses; an ambiguous or noisy pair gives `None`.
    #[test]
    fn crt_rotation_hypotheses() {
        let p = 3;
        let near =
            |a: Option<f64>, r: f64| a.is_some_and(|a| crate::ofdm::wrap(a - r, TAU).abs() < 1e-9);
        for k in -12..=12 {
            let r = crate::ofdm::wrap(0.27 * k as f64, TAU);
            let w_s = crate::ofdm::wrap(r, TAU / 3.0);
            // QPSK-like data: x⁴ turns by 4r.
            let qpsk = crate::ofdm::wrap(4.0 * r, TAU) / 4.0;
            assert!(near(crt_rotation(w_s, p, qpsk), r), "r {r}: QPSK");
            // π/4-DQPSK: x⁴ turns by 4r + π.
            let dq = crate::ofdm::wrap(4.0 * r + PI, TAU) / 4.0;
            assert!(near(crt_rotation(w_s, p, dq), r), "r {r}: π/4-DQPSK");
            // A small error (3°) in either still resolves it.
            let e = 3f64.to_radians();
            let got = crt_rotation(w_s + e / 3.0, p, dq - e);
            assert!(
                got.is_some_and(|a| crate::ofdm::wrap(a - r, TAU).abs() < 0.1),
                "r {r}: {got:?}"
            );
        }
        // Halfway between two pairs (7.5° off for p = 3): ambiguous.
        assert_eq!(crt_rotation(0.0, 3, 7.5f64.to_radians()), None);
        // Even cycles do not combine with the 4th power.
        assert_eq!(crt_rotation(0.0, 4, 0.0), None);
    }

    /// O-11/O-36: the timing drift of a symbol length off by ε samples is measured from the
    /// scattered pilots (2π·ε/LU rad per bin and symbol) with a σ that covers the error; with
    /// fewer than 4 pilot carriers there is none.
    #[test]
    fn timing_drift_and_its_sigma() {
        let mut p = OfdmParams::hf_modem_like(9600.0).with_duration(15.0);
        p.burst = None;
        p.echoes = vec![(1.5e-3, 0.3, 0.3)];
        let x = add_awgn(&ofdm(&p), 20.0, 5);
        let z = analytic(&x, p.sample_rate);
        for eps in [0.0, 0.004, -0.006] {
            let c = ChannelParams::new(p.lu, p.lg, p.ls() as f64 + eps, p.lg as f64);
            let a = analyze_channels(&z, p.sample_rate, true, &c, &sa_dsp::no_progress).unwrap();
            let (s, sigma) = a.timing_drift().expect("drift");
            let want = TAU * eps / p.lu as f64;
            assert!(sigma > 0.0 && sigma < 2e-5, "ε {eps}: σ {sigma}");
            assert!(
                (s.abs() - want.abs()).abs() <= 2.0 * sigma.max(1e-6),
                "ε {eps}: rate {s:e}, want ±{want:e}, σ {sigma:e}"
            );
        }
        // One fixed pilot only: no drift.
        p.scattered.clear();
        let x = add_awgn(&ofdm(&p), 20.0, 5);
        let z = analytic(&x, p.sample_rate);
        let c = ChannelParams::new(p.lu, p.lg, p.ls() as f64, p.lg as f64);
        let a = analyze_channels(&z, p.sample_rate, true, &c, &sa_dsp::no_progress).unwrap();
        assert_eq!(a.timing_drift(), None);
    }

    /// O-30: a weak bin two empty bins below the block (a noise peak or a preamble sidelobe
    /// that passed the noise test, 15 dB under the channels) is not a channel; a weak edge
    /// channel touching the block (a filter tilt) is.
    #[test]
    fn weak_bin_beside_the_block_is_not_a_channel() {
        let n = 120;
        let mut p = vec![-60.0f32; n];
        let mut snr = vec![0.5f32; n];
        for b in 9..=81 {
            p[b] = -30.0 + 0.3 * ((b % 5) as f32 - 2.0);
            snr[b] = 20.0;
        }
        p[6] = -45.0;
        snr[6] = 8.0;
        let inband = vec![true; n];
        let o = occupancy_from(p.clone(), 0, true, &inband, Some(&snr), false);
        assert_eq!((o.first_bin, o.last_bin, o.channels), (9, 81, 73), "{o:?}");
        // Touching the block: kept.
        p[6] = -60.0;
        snr[6] = 0.5;
        p[8] = -45.0;
        snr[8] = 8.0;
        let o = occupancy_from(p, 0, true, &inband, Some(&snr), false);
        assert_eq!((o.first_bin, o.last_bin, o.channels), (8, 81, 74), "{o:?}");
    }

    /// O-34: scattered pilot carriers form a structure (similar sets, a regular grid); a few
    /// chance hits on random bins and phases do not.
    #[test]
    fn scatter_structure_needs_sets_and_a_grid() {
        let grid: Vec<(i64, usize, f64)> =
            (0..36).map(|i| (9 + 2 * i, i as usize % 3, 0.9)).collect();
        assert!(scatter_structure(&grid, 3));
        let chance = [(12, 7, 0.8), (31, 2, 0.8), (40, 7, 0.8), (77, 5, 0.8)];
        assert!(!scatter_structure(&chance, 8));
        // One phase holding most carriers.
        let lopsided: Vec<(i64, usize, f64)> = (0..12)
            .map(|i| (9 + 2 * i, usize::from(i == 0), 0.9))
            .collect();
        assert!(!scatter_structure(&lopsided, 3));
    }

    /// A whole-bin shift turns every channel by 2π·m·K per symbol. With the grid rotation
    /// known (ADP with an exact K) Auto removes it; unknown, no bin shift m is guessed: the
    /// residual stays Br·K with a warning that it may be a relabelling of the bins.
    #[test]
    fn auto_and_the_grid_rotation_of_a_bin_shift() {
        let mut p = OfdmParams::windrm(8061.58152).with_duration(8.0);
        p.sample_rate = p.fd;
        // One whole bin up: the analysis grid is unchanged, every channel turns by 2π·K.
        p.offset_hz = p.shift();
        let x = add_awgn(&ofdm(&p), 25.0, 4);
        let z = analytic(&x, p.sample_rate);
        let mut c = ChannelParams::new(p.lu, p.lg, p.ls() as f64, p.lg as f64);
        let a = analyze_channels(&z, p.sample_rate, true, &c, &sa_dsp::no_progress).unwrap();
        assert_eq!(a.pilots.len(), 3, "{:?}", a.pilots);
        // The pilots turn by π/2 per symbol (K = 1/4, one bin).
        let w = a.pilots[0].omega;
        assert!(
            a.pilots
                .iter()
                .all(|q| (q.omega - w).abs() < 0.05 && (w.abs() - TAU / 4.0).abs() < 0.05)
        );
        let br = p.sample_rate / p.ls() as f64;
        let s = a.auto_correct().unwrap();
        assert!((s.residual_hz.abs() - br / 4.0).abs() < 0.05, "{s:?}");
        assert!(
            s.warning
                .as_deref()
                .is_some_and(|t| t.contains("whole bin")),
            "{s:?}"
        );
        // Known grid rotation: removed.
        c.symbol_rotation = Some(w.signum() * TAU / 4.0);
        let a = analyze_channels(&z, p.sample_rate, true, &c, &sa_dsp::no_progress).unwrap();
        let s = a.auto_correct().unwrap();
        assert!(s.residual_hz.abs() < 0.05 && s.warning.is_none(), "{s:?}");
        let s = a.sync_to_pilot(a.pilots[0].bin).unwrap();
        assert!(s.residual_hz.abs() < 0.05, "{s:?}");
    }

    /// Continuous (model-B) pilots: each turns by 2π·K·b per symbol at its own bin (WinDRM's
    /// three pilots all at −π/2, MIL-39's at −0.88 rad): Auto removes that turn and finds the
    /// small real residual (and says when it assumed model-B pilots).
    #[test]
    fn auto_with_model_b_pilots() {
        let mut p = OfdmParams::mil39(8000.0).with_duration(10.0);
        p.sample_rate = p.fd;
        p.modulation = OfdmModulation::Qpsk;
        p.pilots = vec![3, 20, 31];
        p.pilot_boost = 2f64.sqrt();
        p.offset_hz = 0.03;
        let x = add_awgn(&ofdm(&p), 25.0, 7);
        let z = analytic(&x, p.sample_rate);
        let c = ChannelParams::new(p.lu, p.lg, p.ls() as f64, p.lg as f64);
        let mut a = analyze_channels(&z, p.sample_rate, true, &c, &sa_dsp::no_progress).unwrap();
        assert_eq!(a.pilots.len(), 3);
        // Make the pilots model B: add 2π·K·b per symbol to their measured rotation (what a
        // continuous carrier at that bin shows).
        let k = p.lg as f64 / p.lu as f64;
        for q in a.pilots.iter_mut() {
            q.omega = crate::ofdm::wrap(q.omega + TAU * k * q.bin as f64, TAU);
        }
        a.formation = FormationModel::AOrC;
        // Three pilots: model A would need an LS error of LG samples — not plausible.
        let s = a.auto_correct().unwrap();
        assert!(
            (s.residual_hz - 0.03).abs() < 0.01 && s.warning.is_none(),
            "{s:?}"
        );
        // One pilot fits both models: the smaller residual, and a warning naming the other.
        let s = a.sync_to_pilot(a.pilots[1].bin).unwrap();
        assert!((s.residual_hz - 0.03).abs() < 0.01, "{s:?}");
        assert!(
            s.warning.as_deref().is_some_and(|t| t.contains("model B")),
            "{s:?}"
        );
        a.formation = FormationModel::C;
        let s = a.auto_correct().unwrap();
        assert!(
            (s.residual_hz - 0.03).abs() < 0.01 && s.warning.is_none(),
            "{s:?}"
        );
        assert!((s.ls - p.ls() as f64).abs() < 0.01, "{s:?}");
    }

    /// O-36 from the service symbols (no pilots): a residual offset of 0.04 Hz and an LS error
    /// of +0.003 sample are found from the repeating service symbols of every channel.
    #[test]
    fn auto_from_service_symbols() {
        let mut p = OfdmParams::mil39(8000.0).with_duration(20.0);
        p.sample_rate = p.fd;
        p.modulation = OfdmModulation::Qam16;
        p.sync_every = 7;
        p.offset_hz = 0.04;
        let x = add_awgn(&ofdm(&p), 20.0, 5);
        let z = analytic(&x, p.sample_rate);
        for rot in [Some(0.0), None] {
            let mut c = ChannelParams::new(p.lu, p.lg, p.ls() as f64 + 0.003, p.lg as f64);
            c.symbol_rotation = rot;
            let a = analyze_channels(&z, p.sample_rate, true, &c, &sa_dsp::no_progress).unwrap();
            assert!(a.pilots.is_empty());
            assert_eq!(a.service.map(|s| s.0), Some(7));
            let s = a.auto_correct().unwrap();
            assert!((s.offset_hz - 0.04).abs() < 0.005, "{rot:?}: {s:?}");
            assert!((s.ls - p.ls() as f64).abs() < 0.001, "{rot:?}: {s:?}");
        }
    }

    /// The edge extension adds nothing on noise: OFDM of 20 symbols at 10 dB gets no bin right
    /// next to its channels.
    #[test]
    fn edge_extension_on_short_noisy_records() {
        let mut p = OfdmParams::mil39(8000.0);
        p.sample_rate = p.fd;
        p.symbols = 20;
        let a = run(&p, Some(10.0), 0.0);
        let (lo, hi) = (p.first_bin, p.first_bin + p.channels as i64 - 1);
        assert!(
            !a.channel_bins.contains(&(lo - 1)) && !a.channel_bins.contains(&(hi + 1)),
            "{:?}",
            a.channel_bins
        );
    }

    /// DAB-like: a weak coherent carrier at the centre of a wide span is the DC null carrier's
    /// residue, not a pilot; a boosted centre pilot stays a pilot.
    #[test]
    fn weak_centre_carrier_is_not_a_pilot() {
        for (boost, dc) in [(0.25, true), (2f64.sqrt(), false)] {
            let mut p = OfdmParams::mil39(8000.0).with_duration(6.0);
            p.sample_rate = p.fd;
            p.pilots = vec![19];
            p.pilot_boost = boost;
            let a = run(&p, Some(30.0), 0.0);
            let mid = (a.occupancy.first_bin + a.occupancy.last_bin) / 2;
            assert_eq!(mid, p.first_bin + 19);
            if dc {
                assert_eq!(a.dc_carrier, Some(mid), "{:?}", a.pilots);
                assert!(a.pilots.is_empty());
                let m = a.modulation.iter().find(|m| m.bin == mid).unwrap();
                assert_eq!(m.modulation, ChannelMod::Carrier);
            } else {
                assert_eq!(a.dc_carrier, None);
                assert_eq!(a.pilots.len(), 1);
            }
        }
    }

    /// Model A (sa-gen forms every channel by IFFT per symbol): detected with K = 17/64;
    /// undecidable with K = 1/4 (both models predict the same 4th-power turns).
    #[test]
    fn formation_model_a_and_undecidable() {
        let mut p = OfdmParams::mil39(8000.0).with_duration(8.0);
        p.sample_rate = p.fd;
        p.modulation = OfdmModulation::Qpsk;
        let a = run(&p, Some(25.0), 0.0);
        assert_eq!(a.formation, FormationModel::A);
        let mut q = OfdmParams::windrm(8061.58152).with_duration(8.0);
        q.sample_rate = q.fd;
        q.pilots.clear();
        let b = run(&q, Some(25.0), 0.0);
        assert_eq!(b.formation, FormationModel::Undetermined);
    }

    /// Data symbols on the grid `off_data` followed by odd-bin-only symbols on another grid
    /// `off_tail` and starting `early` samples before the data symbols' timing (an HF modem's
    /// end section, GitHub #34: 0.44 bin and 46 samples in the record), at Fd = `fd`, SR 9600
    /// Hz; with the channel parameters of the data part (ADP's).
    fn two_grid_burst(
        fd: f64,
        off_data: f64,
        off_tail: f64,
        early: usize,
        snr: f64,
    ) -> (Vec<Complex32>, ChannelParams) {
        let mut d = OfdmParams::hf_modem_like(9600.0);
        d.fd = fd;
        d.burst = None;
        d.symbols = 60;
        d.offset_hz = off_data;
        d.amp = 0.2;
        let mut t = d.clone();
        t.symbols = 30;
        t.offset_hz = off_tail;
        t.seed = 77;
        t.burst = OfdmParams::hf_modem_like(9600.0).burst;
        let b = t.burst.as_mut().unwrap();
        (b.tone_symbols, b.bpsk_symbols, b.even_symbols) = (0, 0, 0);
        (b.odd_symbols, b.tail_odd_symbols) = (30, 0);
        let real = |s: sa_core::Samples| match s {
            sa_core::Samples::Real(v) => v.to_vec(),
            sa_core::Samples::Complex(_) => unreachable!(),
        };
        let mut x = real(ofdm(&d));
        x.truncate(x.len() - early);
        x.extend(real(ofdm(&t)));
        let x = add_awgn(&sa_core::Samples::Real(x.into()), snr, 3);
        let z = analytic(&x, 9600.0);
        let step = 9600.0 / fd;
        let mut c = ChannelParams::new(256, 64, 320.0 * step, 64.0 * step);
        c.offset_hz = off_data;
        c.lu_frac = Some(256.0 * step);
        (z, c)
    }

    /// GitHub #34 re-review: a plain OFDM record (LU 256, LG `lg`, 60 QPSK channels, 70
    /// symbols) followed by 30 BPSK symbols 16.5 Hz off its grid that start `early` samples
    /// early, SR 9600 Hz. At LG 16…32 and a few dB the CP peak of one symbol jitters by several
    /// samples; the shift is searched on a symbol and a neighbour together, so the section is
    /// still shown on its own grid, and no data symbol switches. A CP only LG/4 early still
    /// overlaps the analysis window by 3/4 and beats it by only 4/3.
    #[test]
    fn short_guard_interval_section_on_its_own_grid() {
        for (lg, snr, seed, early) in [
            (32, 6.0, 11, 40),
            (32, 10.0, 12, 40),
            (64, 6.0, 13, 40),
            (64, 6.0, 14, 16),
            (64, 10.0, 15, 16),
        ] {
            let mut d = OfdmParams::test2();
            (d.fd, d.sample_rate) = (9600.0, 9600.0);
            (d.lu, d.lg, d.channels, d.first_bin) = (256, lg, 60, 10);
            d.modulation = OfdmModulation::Qpsk;
            (d.symbols, d.seed, d.amp) = (70, seed, 0.2);
            let mut t = d.clone();
            t.modulation = OfdmModulation::Bpsk;
            (t.symbols, t.seed, t.offset_hz) = (30, seed + 100, 16.5);
            let real = |s: sa_core::Samples| match s {
                sa_core::Samples::Real(v) => v.to_vec(),
                sa_core::Samples::Complex(_) => unreachable!(),
            };
            let mut x = real(ofdm(&d));
            x.truncate(x.len() - early);
            x.extend(real(ofdm(&t)));
            let x = add_awgn(&sa_core::Samples::Real(x.into()), snr, seed);
            let z = analytic(&x, 9600.0);
            let c = ChannelParams::new(256, lg, (256 + lg) as f64, lg as f64);
            let a = analyze_channels(&z, 9600.0, true, &c, &sa_dsp::no_progress).unwrap();
            let own = |k: usize| symbol_spectrum_shown(&z, &a, k).own_grid;
            let data: Vec<usize> = (0..69).filter(|&k| own(k).is_some()).collect();
            assert!(data.is_empty(), "LG {lg}, {snr} dB, {early}: data {data:?}");
            let tail: Vec<usize> = (70..a.nsym).collect();
            let missed: Vec<usize> = tail.iter().copied().filter(|&k| own(k).is_none()).collect();
            assert!(
                missed.len() * 10 <= tail.len(),
                "LG {lg}, {snr} dB, {early}: missed {missed:?} of {}",
                tail.len()
            );
            let g = own(85).unwrap_or_else(|| panic!("LG {lg}, {snr} dB, {early}: 85"));
            assert!((g.delta_hz - 16.5).abs() < 1.5, "LG {lg}, {snr} dB: {g:?}");
            assert!(
                (g.timing_shift + early as f64).abs() <= 8.0,
                "LG {lg}, {snr} dB: {g:?}"
            );
        }
    }

    /// Odd-bin over even-bin power of bins 9…81 of a spectrum (signed order), dB.
    fn odd_even_db(db: &[f32]) -> f64 {
        let p = |odd: bool| -> f64 {
            (9..=81)
                .filter(|b| (b % 2 == 1) == odd)
                .map(|b| 10f64.powf(f64::from(db[b + 128]) / 10.0))
                .sum()
        };
        10.0 * (p(true) / p(false)).log10()
    }

    /// GitHub #34 (O-30): the end section of an HF modem burst (odd tones only) sits on another
    /// frequency grid than its data symbols (≈ 16.4 Hz = 0.44 bin off in the record) and is
    /// timed ≈ 46 samples earlier. On the channel grid the rectangular window smears its tones
    /// over every bin; the shown spectrum puts such a symbol on its own grid and timing (its
    /// CP) so that its tones stand out, as in SA, and leaves the data symbols on the channel
    /// grid.
    #[test]
    fn symbol_on_another_grid_is_shown_on_its_own_grid() {
        for fd in [9600.0, 9601.5] {
            let (z, c) = two_grid_burst(fd, 17.25, 0.89, 51, 25.0);
            let a = analyze_channels(&z, 9600.0, true, &c, &sa_dsp::no_progress).unwrap();
            assert!(a.nsym >= 89, "{fd}: {}", a.nsym);
            // A data symbol: on the channel grid, unchanged.
            let k = 30;
            let shown = symbol_spectrum_shown(&z, &a, k);
            assert_eq!(shown.own_grid, None, "{fd}");
            assert_eq!(shown.db, symbol_spectrum(&z, &a, k));
            let g = symbol_grid(&z, &a, k).expect("data symbols have a CP");
            assert!(g.delta_hz.abs() < 1.0, "{fd}: {g:?}");
            assert!(g.timing_shift.abs() <= 2.0, "{fd}: {g:?}");
            // Tail symbols: smeared on the channel grid (the failure of #34)…
            for k in [60, 63, 75, a.nsym - 1] {
                let on_channels = odd_even_db(&symbol_spectrum(&z, &a, k));
                assert!(on_channels < 6.0, "{fd} {k}: {on_channels:.1} dB");
                // … clean odd tones on their own grid.
                let shown = symbol_spectrum_shown(&z, &a, k);
                let g = shown.own_grid.unwrap_or_else(|| panic!("{fd} {k}"));
                assert!((g.offset_hz - 0.89).abs() < 0.5, "{fd} {k}: {g:?}");
                assert!((g.delta_hz - (0.89 - 17.25)).abs() < 0.5, "{fd} {k}: {g:?}");
                assert!(g.coherence > 0.8, "{fd} {k}: {g:?}");
                assert!((g.timing_shift + 51.0).abs() <= 8.0, "{fd} {k}: {g:?}");
                let own = odd_even_db(&shown.db);
                assert!(own > 20.0, "{fd} {k}: {own:.1} dB");
            }
        }
    }

    /// GitHub #34 review: with a short guard interval (LG = LU/32) the best of ≈ 33 CP
    /// windows of 8 samples is often a chance peak of the noise; no data symbol of a plain
    /// OFDM record may switch to an "own grid" (at 0 and 10 dB SNR, and with LG = LU/16 at
    /// 3 dB).
    #[test]
    fn short_guard_interval_never_switches_data_symbols() {
        for (lg, snr, seed) in [(8, 0.0, 1), (8, 10.0, 2), (16, 3.0, 3), (8, 0.0, 4)] {
            let mut p = OfdmParams::test2();
            (p.lu, p.lg, p.channels, p.first_bin) = (256, lg, 60, 30);
            p.modulation = OfdmModulation::Qpsk;
            p.offset_hz = 7.0;
            p.seed = seed;
            p.symbols = 60;
            let a = run(&p, Some(snr), 7.0);
            let x = add_awgn(&ofdm(&p), snr, 9);
            let z = analytic(&x, p.sample_rate);
            let switched: Vec<usize> = (0..a.nsym)
                .filter(|&k| symbol_spectrum_shown(&z, &a, k).own_grid.is_some())
                .collect();
            assert!(switched.is_empty(), "LG {lg}, {snr} dB: {switched:?}");
        }
    }

    /// A small grid difference (below [`OWN_GRID_MIN_BINS`]) keeps the channel grid, and noise
    /// has no grid.
    #[test]
    fn symbol_grid_threshold_and_noise() {
        let (z, c) = two_grid_burst(9600.0, 17.25, 17.25 + 3.0, 0, 25.0);
        let a = analyze_channels(&z, 9600.0, true, &c, &sa_dsp::no_progress).unwrap();
        let g = symbol_grid(&z, &a, 75).unwrap();
        assert!((g.delta_hz - 3.0).abs() < 0.5, "{g:?}");
        assert_eq!(symbol_spectrum_shown(&z, &a, 75).own_grid, None);
        // White noise only.
        let zn = analytic(&sa_gen::white_noise(20_000, 0.1, false, 5), 9600.0);
        let an = analyze_channels(&zn, 9600.0, true, &c, &sa_dsp::no_progress).unwrap();
        for k in [5, 20, 40] {
            assert_eq!(symbol_grid(&zn, &an, k), None, "{k}");
            assert_eq!(symbol_spectrum_shown(&zn, &an, k).own_grid, None, "{k}");
        }
        // The beat factor: none within LG/8, 30 % of the excess of a genuine CP while the windows
        // overlap, OWN_GRID_BEAT beyond.
        assert_eq!(own_grid_beat(0.1), 1.0);
        assert!((own_grid_beat(-0.25) - (1.0 + 0.1)).abs() < 1e-12);
        assert!((own_grid_beat(0.5) - 1.3).abs() < 1e-12);
        assert!((own_grid_beat(0.75) - 1.9).abs() < 1e-12);
        assert_eq!(own_grid_beat(0.8), OWN_GRID_BEAT);
        assert_eq!(own_grid_beat(1.5), OWN_GRID_BEAT);
        // The thresholds of the CP sums.
        assert!((own_grid_neighbour_threshold(16, 272) - 0.78).abs() < 0.01);
        assert_eq!(own_grid_neighbour_threshold(64, 320), OWN_GRID_COHERENCE);
        assert_eq!(own_grid_threshold(64, 320, 2), OWN_GRID_SUM_COHERENCE);
        // Independent samples of a CP window: LG for a quarter of the band and more (73
        // channels of 256), fewer for a narrowband signal (6 of 256 bins: 64·6/64).
        assert_eq!(own_grid_samples(&a), 64);
        let mut narrow = a.clone();
        narrow.channel_bins = (20..26).collect();
        assert_eq!(own_grid_samples(&narrow), 6);
        // One wrap for a section half a bin off: (−0.47, 0.53] of the spacing.
        let g = symbol_grid(&z, &a, 75).unwrap();
        assert!(g.delta_hz > -0.47 * a.shift && g.delta_hz <= 0.53 * a.shift);
    }

    /// #34 follow-up: an end section sitting near the wrap cut (−0.47 bin) at a few dB SNR.
    /// Single symbols' estimates fall on both sides of the cut (the old per-symbol rule
    /// wrapped some of them to the other side, moving their bars by one bin column); the wrap
    /// is the section's, so every symbol of it gets the same side, the one of the section's
    /// true delta, while its own delta keeps its estimate.
    #[test]
    fn noisy_section_near_the_cut_wraps_as_one() {
        let shift = 9600.0 / 256.0;
        for (bins, snr) in [(-0.455, 6.0), (-0.465, 10.0), (-0.475, 10.0), (-0.48, 6.0)] {
            let (z, c) = two_grid_burst(9600.0, 17.25, 17.25 + bins * shift, 51, snr);
            let a = analyze_channels(&z, 9600.0, true, &c, &sa_dsp::no_progress).unwrap();
            let g: Vec<(usize, SymbolGrid)> = (62..a.nsym)
                .filter_map(|k| symbol_grid(&z, &a, k).map(|g| (k, g)))
                .collect();
            assert!(g.len() >= 20, "{bins} {snr}: {}", g.len());
            // The symbol's own side of the cut (the rule before): mixed in this section.
            let old_neg = g
                .iter()
                .filter(|(_, g)| g.delta_hz.rem_euclid(shift) > OWN_GRID_WRAP * shift)
                .count();
            assert!(old_neg > 0 && old_neg < g.len(), "{bins} {snr}: {old_neg}");
            // The section's side: one for all, the true delta's.
            let want = if bins > -(1.0 - OWN_GRID_WRAP) {
                bins
            } else {
                bins + 1.0
            };
            for (k, x) in &g {
                let d = x.delta_hz / shift;
                assert!(
                    (d - want).abs() < 0.05,
                    "{bins} {snr} {k}: {d:.3} vs {want}"
                );
                assert!(
                    (x.offset_hz - a.params.offset_hz - x.delta_hz).abs() < 1e-9,
                    "{x:?}"
                );
            }
        }
    }
}
