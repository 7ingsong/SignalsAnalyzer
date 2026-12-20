//! O-43 scattered-pilot lattice and the pilot channel estimate.
//!
//! **Lattice** ([`PilotLattice`]): scattered pilots of HF and broadcast modems sit on a
//! diagonal lattice of the (bin, symbol) plane — in symbol k the pilot bins are
//! `b₀ + d·k + D·m` (D the spacing of the pilots within one symbol, d the shift per symbol,
//! the cycle p = D / gcd(D, d)). Every `g = D/p`-th carrier is a pilot carrier, its pilot
//! symbols `k ≡ s (mod p)`, and the phase s steps by a fixed σ (coprime to p) from one pilot
//! carrier to the next. [`lattice_of`] describes a carrier set found per carrier in these
//! terms (when it fits one).
//!
//! **Pooled lattice search** ([`ChannelAnalysis::search_lattice`]): when no carrier passes the
//! per-carrier test of [`ChannelAnalysis::detect_scattered`] (a noisy record: the pilots'
//! coherence under 0.7; or data symbols of the pilot carriers partly coherent, ≥ 0.5, as on
//! an HF record with strong inter-carrier leakage), every lattice (cycle p = 2…8, carrier step
//! g = 1…16, residue of the first pilot carrier, σ, phase of the first carrier) is scored over
//! its carriers by the coherence contrast `x_b = C_b(s_b) − mean_{s≠s_b} C_b(s)` (C the lag-p
//! coherence of the carrier's symbols of phase s), less a noise allowance of 3σ₀ per carrier
//! (σ₀ the standard deviation of the coherence of n − 1 random phase products), so that a
//! lattice with non-pilot carriers in it loses. Only the lattice's carriers whose contrast
//! exceeds max(3σ₀, 0.2) are marked (a data carrier in a gap of the pilots is not), and a
//! single carrier between two marked lattice neighbours whose lattice phase is its most
//! coherent one (≥ 0.35) by more than 3σ₀ ([`bridge_weak`]: a faded pilot carrier of a short
//! noisy record); lattice bins of the span that the occupancy test left out of the channels
//! are marked when they pass the max(3σ₀, 0.2) test (never bridged, never used to find or
//! accept the lattice). Such holes pass on that floor test alone, so their false-mark rate
//! grows with the number of empty lattice bins in the span (none in 1920 empty gap bins of
//! the HF layout at 285 / 600 symbols, 0 / 15 dB). A marked carrier must have its most
//! coherent phase at the lattice's, and a lattice carrier coherent in every phase (≥ 0.35)
//! and from symbol to symbol (≥ 0.5) is not marked (a continuous pilot too noisy for the
//! fixed-pilot test below). The
//! best lattice is accepted when it marks at least max(4, 10 % of the channels) carriers and,
//! over its span, the mean pilot coherence is ≥ 0.35, ≥ 70 % of them have their highest coherence
//! at the lattice's phase, the mean contrast is ≥ 0.15 and both the mean pilot coherence over
//! the chance level and the mean contrast stand out by z ≥ max(5, √(2·ln(20·H))) standard
//! errors (H lattices tried). Lattice carriers at both ends without contrast (beyond the
//! pilots' span) are left out; a lattice carrier coherent in every phase of the cycle (each
//! ≥ 0.7: pilot values in every symbol) and from symbol to symbol (≥ 0.5) is a continuous
//! pilot, reported as a fixed pilot.
//!
//! **Pilot channel estimate** ([`ChannelAnalysis::pilot_channel`]): on the pilot-tracked
//! values (O-36: the common phase and timing drift per symbol removed), every pilot carrier's
//! pilot values are averaged over ±h symbols (h chosen from {0, p, 2p, 3p, 5p, 8p} by the
//! smallest leave-one-out prediction error of the pilot values; 0: linear interpolation) and
//! interpolated linearly to every symbol; the carriers' unknown pilot values (and the mean
//! channel ratio of neighbouring carriers) are removed by chaining the least-squares complex
//! ratio of each pilot carrier's track to the previous one's, and the tracks are interpolated
//! linearly over the bins. A carrier's constant factor that this leaves is fitted by the
//! equaliser's gain (O-42); what the estimate adds is the channel's change per carrier between
//! the pilots in time and frequency.

use std::f64::consts::PI;

use sa_dsp::fir::C64;
use serde::Serialize;

use super::{
    ChannelAnalysis, MAX_SCATTER_CYCLE, Pilot, SCATTER_MIN_SYMBOLS, ScatteredPilots, c64,
    coherence, lag_coherence, unit_pow,
};

/// Largest carrier step (bins between pilot carriers) of the pooled lattice search.
pub const MAX_LATTICE_STEP: usize = 16;
/// Smallest mean coherence contrast of an accepted pooled lattice.
const LATTICE_MIN_CONTRAST: f64 = 0.15;
/// Fewest carriers of a pooled lattice.
const LATTICE_MIN_CARRIERS: usize = 4;
/// Smallest mean coherence of a pooled lattice's pilot symbols.
const LATTICE_MIN_COHERENCE: f64 = 0.35;
/// Smallest share of a pooled lattice's carriers whose most coherent phase is the lattice's.
const LATTICE_MIN_AGREE: f64 = 0.7;
/// Coherence (lag p, in every phase of the cycle) of a lattice carrier that is a continuous
/// pilot.
const LATTICE_FIXED_COHERENCE: f64 = 0.7;
/// Coherence from symbol to symbol (lag 1) of a lattice carrier that is a continuous pilot
/// (data periodic in the cycle is coherent at lag p in every phase, not from symbol to
/// symbol).
const LATTICE_FIXED_LAG1: f64 = 0.5;

/// The scattered pilots' lattice (O-43): in symbol k the pilot bins are
/// `first_bin + shift·k + spacing·m` (taken modulo `spacing`, within the pilot carriers).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct PilotLattice {
    /// Bins between neighbouring pilot carriers (`spacing / cycle`).
    pub carrier_step: i64,
    /// Bins between the pilots of one symbol (D).
    pub spacing: i64,
    /// Shift of the pilots from one symbol to the next, bins, in (−D/2, D/2].
    pub shift: i64,
    /// Lowest pilot bin of analysed symbol 0.
    pub first_bin: i64,
}

impl PilotLattice {
    /// Phase in the cycle `p` of the pilot symbols of bin `b` (`k ≡ phase (mod p)`, counted
    /// from analysed symbol 0); `None` when `b` is not a pilot carrier of the lattice.
    pub fn phase_of(&self, b: i64, p: usize) -> Option<usize> {
        if self.spacing <= 0 || (b - self.first_bin).rem_euclid(self.carrier_step.max(1)) != 0 {
            return None;
        }
        (0..p).find(|&k| (b - self.first_bin - self.shift * k as i64).rem_euclid(self.spacing) == 0)
    }
}

/// Smallest coherence contrast (lattice phase over the mean of the other phases) of a carrier
/// marked as a pilot carrier with `n` pilot symbols: 3σ₀ (σ₀ the standard deviation of the
/// coherence of n − 1 random phase products), at least [`MARK_MIN_CONTRAST`] (data carriers
/// of real and generated records scatter more than σ₀: up to about 0.18 over 600 symbols).
pub(super) fn mark_floor(n: usize) -> f64 {
    noise_allowance(n).max(MARK_MIN_CONTRAST)
}

/// 3σ₀ of [`mark_floor`]: the noise allowance per carrier of the lattice score.
pub(super) fn noise_allowance(n: usize) -> f64 {
    3.0 * ((4.0 - PI) / (4.0 * (n.max(2) - 1) as f64)).sqrt()
}

/// Absolute floor of [`mark_floor`].
const MARK_MIN_CONTRAST: f64 = 0.2;

/// Longest run of weak lattice carriers that [`bridge_weak`] marks between two marked ones.
const BRIDGE_MAX_RUN: usize = 1;

/// Smallest lag-p coherence of the lattice phase of a carrier marked by [`bridge_weak`] (a
/// data carrier's is about √(π/(4(n−1))) ± √((4−π)/(4(n−1))): 0.09 ± 0.05 at n = 95).
pub(super) const BRIDGE_MIN_COHERENCE: f64 = LATTICE_MIN_COHERENCE;

/// O-43 bridging of weak in-span pilot carriers on short noisy records. `members`: the
/// lattice carriers `(bin, contrast, eligible)` in bin order — eligible: a channel (not a
/// bin the occupancy test left out) whose lattice phase is its most coherent one, with a
/// coherence ≥ [`BRIDGE_MIN_COHERENCE`]; `step` the lattice's carrier step, `marked` (same
/// order) the carriers that passed the marking floor ([`mark_floor`]). A run of at most
/// [`BRIDGE_MAX_RUN`] consecutive unmarked eligible carriers whose contrast exceeds the
/// noise allowance 3σ₀ (`tau`) is marked when the lattice carriers next to the run on both
/// sides (`step` bins away) are marked: a pilot carrier with a contrast between 3σ₀ and 0.2
/// inside a run of pilots is kept (the real HF modem record: contrast 0.19 and 0.15, 3σ₀ =
/// 0.14), a data carrier in a gap of the pilots (its neighbours unmarked, or the gap wider
/// than the run) is not. Only the marks of the floor bound a run (no chaining).
pub(super) fn bridge_weak(members: &[(i64, f64, bool)], step: i64, tau: f64, marked: &mut [bool]) {
    let base = marked.to_vec();
    let n = members.len();
    let mut i = 0;
    while i < n {
        if base[i] {
            i += 1;
            continue;
        }
        let mut j = i;
        while j < n && !base[j] {
            j += 1;
        }
        // Run i..j of unmarked carriers, bounded by marked i − 1 and j.
        let run = j - i;
        let bounded = i > 0
            && j < n
            && members[i].0 - members[i - 1].0 == step
            && members[j].0 - members[j - 1].0 == step
            && members[i..j].windows(2).all(|w| w[1].0 - w[0].0 == step);
        if bounded
            && run <= BRIDGE_MAX_RUN
            && members[i..j].iter().all(|&(_, x, top)| top && x > tau)
        {
            marked[i..j].iter_mut().for_each(|m| *m = true);
        }
        i = j;
    }
}

/// A lattice carrier of a pooled lattice's span (or a hole in it) in [`bridge_weak`]'s
/// marking.
struct SpanCarrier {
    bin: i64,
    /// Coherence of the lattice phase over the mean of the other phases.
    contrast: f64,
    /// The lattice phase is the most coherent one.
    top: bool,
    phase: usize,
    /// Coherence of the lattice phase.
    coherence: f64,
    /// Index in the candidates; `None` for a bin the occupancy test left out of the channels.
    idx: Option<usize>,
    /// Every phase ≥ [`LATTICE_MIN_COHERENCE`] and lag-1 coherence ≥ [`LATTICE_FIXED_LAG1`].
    fixed_like: bool,
}

/// Inverse of `a` modulo `p` (`None` when not coprime).
fn inv_mod(a: i64, p: i64) -> Option<i64> {
    (1..p).find(|x| (a * x).rem_euclid(p) == 1)
}

fn gcd(a: i64, b: i64) -> i64 {
    let (mut a, mut b) = (a.abs(), b.abs());
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// The lattice of pilot carriers `(bin, phase)` of cycle `p` with carrier step `g`, phase
/// step `sigma` (coprime to p) and phase `s_lo` of the lowest carrier `b_lo`.
fn lattice(g: i64, p: i64, sigma: i64, b_lo: i64, s_lo: i64) -> Option<PilotLattice> {
    let si = inv_mod(sigma.rem_euclid(p), p)?;
    let spacing = g * p;
    // Pilot at (b, k) ⇔ (b − b_lo)/g ≡ σ⁻¹·(k − s_lo) (mod p).
    let mut shift = (g * si).rem_euclid(spacing);
    if 2 * shift > spacing {
        shift -= spacing;
    }
    let first_bin = b_lo + g * (si * -s_lo).rem_euclid(p);
    Some(PilotLattice {
        carrier_step: g,
        spacing,
        shift,
        first_bin,
    })
}

/// The lattice of scattered pilot carriers `(bin, phase)` of cycle `p`, when ≥ 70 % of them
/// fit one (a common carrier step and a phase step coprime to p); `None` otherwise (e.g. all
/// carriers in one phase: a comb of pilot symbols, no shift).
pub fn lattice_of(carriers: &[(i64, usize)], p: usize) -> Option<PilotLattice> {
    if carriers.len() < 2 || p < 2 {
        return None;
    }
    let p = p as i64;
    let mut c: Vec<(i64, i64)> = carriers.iter().map(|&(b, s)| (b, s as i64)).collect();
    c.sort_unstable();
    // The carrier step: the commonest gap between neighbouring carriers (an off-grid
    // carrier does not spoil it), the grid: the commonest residue modulo the step.
    let gaps: Vec<i64> = c
        .windows(2)
        .map(|w| w[1].0 - w[0].0)
        .filter(|&g| g > 0)
        .collect();
    let g = *gaps
        .iter()
        .max_by_key(|&&g| (gaps.iter().filter(|&&x| x == g).count(), -g))?;
    let res = (0..g)
        .max_by_key(|&r| c.iter().filter(|x| x.0.rem_euclid(g) == r).count())
        .unwrap_or(0);
    let on: Vec<(i64, i64)> = c
        .iter()
        .copied()
        .filter(|x| x.0.rem_euclid(g) == res)
        .collect();
    let b_lo = on.first()?.0;
    // The phase step σ: the commonest step between carriers one lattice step apart.
    let mut votes = vec![0usize; p as usize];
    for w in on.windows(2) {
        if w[1].0 - w[0].0 == g {
            votes[(w[1].1 - w[0].1).rem_euclid(p) as usize] += 1;
        }
    }
    let sigma = (1..p)
        .filter(|&s| gcd(s, p) == 1)
        .max_by_key(|&s| votes[s as usize])?;
    // The phase of the lowest carrier that most carriers agree with.
    let (s_lo, fit) = (0..p)
        .map(|s0| {
            let n = on
                .iter()
                .filter(|&&(b, s)| (s0 + sigma * ((b - b_lo) / g)).rem_euclid(p) == s)
                .count();
            (s0, n)
        })
        .max_by_key(|x| x.1)?;
    if fit * 10 < c.len() * 7 {
        return None;
    }
    lattice(g, p, sigma, b_lo, s_lo)
}

impl ScatteredPilots {
    /// The pattern in words (O-43), e.g. "every 6 bins, shift +2 bins per symbol, cycle 3
    /// symbols, 36 carriers (bins 9…79), pilots +0.0 dB re. the data".
    pub fn describe(&self) -> String {
        let lo = self.carriers.iter().map(|c| c.0).min().unwrap_or(0);
        let hi = self.carriers.iter().map(|c| c.0).max().unwrap_or(0);
        let mut s = match &self.lattice {
            Some(l) => format!(
                "every {} bins, shift {:+} bins per symbol, cycle {} symbols (pilot carriers \
                 every {} bins; symbol 0 from bin {})",
                l.spacing, l.shift, self.cycle, l.carrier_step, l.first_bin
            ),
            None => format!("cycle {} symbols", self.cycle),
        };
        s.push_str(&format!(
            ", {} carriers (bins {lo}…{hi}), pilots {:+.1} dB re. the data",
            self.carriers.len(),
            self.boost_db
        ));
        if self.pooled {
            s.push_str(", found by the pooled lattice search");
        }
        s
    }
}

/// Pilot channel estimate of the scattered (and fixed) pilots (O-43), see the module docs.
#[derive(Debug, Clone, PartialEq)]
pub struct PilotChannel {
    /// First stored bin (as the analysis).
    pub bin_lo: i64,
    /// Bins stored.
    pub nbins: usize,
    /// Estimate `[symbol][bin − bin_lo]` of the channel values themselves
    /// ([`ChannelAnalysis::value`], up to a constant factor per bin).
    pub h: Vec<C64>,
    /// Half width of the time averaging of the pilot values, symbols.
    pub half: usize,
    /// Leave-one-out prediction error of the pilot values at `half`, dB.
    pub loo_db: f64,
}

impl PilotChannel {
    /// Estimate at symbol `k`, bin `b`.
    pub fn at(&self, k: usize, b: i64) -> Option<C64> {
        let j = usize::try_from(b - self.bin_lo).ok()?;
        if j >= self.nbins {
            return None;
        }
        self.h.get(k * self.nbins + j).copied()
    }
}

/// Mean of `y[i]` over the pilots `i` with `|k_i − k_j| ≤ half` (`skip`: without `j`), from
/// prefix sums; `None` when empty.
fn window_mean(ks: &[usize], pre: &[C64], j: usize, half: usize, skip: bool) -> Option<C64> {
    let kj = ks[j];
    let a = ks.partition_point(|&k| k + half < kj);
    let b = ks.partition_point(|&k| k <= kj + half);
    let mut s = pre[b] - pre[a];
    let mut n = (b - a) as f64;
    if skip {
        s -= pre[j + 1] - pre[j];
        n -= 1.0;
    }
    (n > 0.0).then(|| s / n)
}

impl ChannelAnalysis {
    /// O-43 pooled lattice search over the candidate carriers `cand` (unit values, see the
    /// module docs); `need`: fewest carriers. Returns the scattered pilots and the lattice
    /// carriers that are continuous pilots. `holes`: bins between the channels that the
    /// occupancy test left out; marked inside the pilots' span by the same tests as `cand`
    /// (not used to find or accept the lattice).
    pub(super) fn search_lattice(
        &self,
        cand: &[(i64, Vec<C64>)],
        holes: &[i64],
        need: usize,
    ) -> Option<(ScatteredPilots, Vec<Pilot>)> {
        if cand.len() < need.max(2) {
            return None;
        }
        let gmax = (cand.len() / need.max(1)).clamp(1, MAX_LATTICE_STEP) as i64;
        for p in 2..=MAX_SCATTER_CYCLE {
            let n = self.nsym / p;
            if n < SCATTER_MIN_SYMBOLS {
                break;
            }
            // Lag-p coherence of every carrier's symbols of each phase.
            let cs: Vec<Vec<f64>> = cand
                .iter()
                .map(|(_, w)| {
                    (0..p)
                        .map(|s| {
                            let sub: Vec<C64> = w.iter().skip(s).step_by(p).copied().collect();
                            lag_coherence(&sub, 1).0
                        })
                        .collect()
                })
                .collect();
            let m = (n - 1) as f64;
            let mu0 = (PI / (4.0 * m)).sqrt();
            let sd0 = ((4.0 - PI) / (4.0 * m)).sqrt();
            let tau = noise_allowance(n);
            let pi = p as i64;
            let mut hyps = 0usize;
            // (score, g, r, sigma, s0)
            let mut best: Option<(f64, i64, i64, i64, i64)> = None;
            for g in 1..=gmax {
                for r in 0..g {
                    for sigma in (1..pi).filter(|&s| gcd(s, pi) == 1) {
                        for s0 in 0..pi {
                            hyps += 1;
                            let mut score = 0.0;
                            for (i, (b, _)) in cand.iter().enumerate() {
                                if (b - r).rem_euclid(g) != 0 {
                                    continue;
                                }
                                let s =
                                    (s0 + sigma * (b - r).div_euclid(g)).rem_euclid(pi) as usize;
                                let others =
                                    (cs[i].iter().sum::<f64>() - cs[i][s]) / (p - 1) as f64;
                                score += cs[i][s] - others - tau;
                            }
                            if best.is_none_or(|x| score > x.0) {
                                best = Some((score, g, r, sigma, s0));
                            }
                        }
                    }
                }
            }
            let Some((score, g, r, sigma, s0)) = best else {
                continue;
            };
            if score <= 0.0 {
                continue;
            }
            let members: Vec<(usize, usize)> = cand
                .iter()
                .enumerate()
                .filter(|(_, (b, _))| (b - r).rem_euclid(g) == 0)
                .map(|(i, (b, _))| {
                    (
                        i,
                        (s0 + sigma * (b - r).div_euclid(g)).rem_euclid(pi) as usize,
                    )
                })
                .collect();
            // Lattice carriers beyond the pilots' span (noise or another signal in the
            // channel set) carry no contrast: trimmed from both ends.
            let xs = |&(i, s): &(usize, usize)| {
                cs[i][s] - (cs[i].iter().sum::<f64>() - cs[i][s]) / (p - 1) as f64
            };
            let ta = members
                .iter()
                .position(|m| xs(m) > tau)
                .unwrap_or(members.len());
            let tb = members
                .iter()
                .rposition(|m| xs(m) > tau)
                .map_or(ta, |x| x + 1)
                .max(ta);
            let all = &members;
            // The acceptance statistics over the span; marked as pilots inside it only the
            // carriers that stand out (a data carrier in a gap of the pilots is not marked).
            let members = &all[ta..tb];
            let floor = mark_floor(n);
            // The lattice carriers of the span and the holes in it, in bin order.
            let lag_p = |w: &[C64]| -> Vec<f64> {
                (0..p)
                    .map(|t| {
                        let sub: Vec<C64> = w.iter().skip(t).step_by(p).copied().collect();
                        lag_coherence(&sub, 1).0
                    })
                    .collect()
            };
            let span_carrier = |bin: i64, c: &[f64], w: &[C64], s: usize, idx: Option<usize>| {
                SpanCarrier {
                    bin,
                    contrast: c[s] - (c.iter().sum::<f64>() - c[s]) / (p - 1) as f64,
                    top: (0..p).all(|t| t == s || c[t] < c[s]),
                    phase: s,
                    coherence: c[s],
                    idx,
                    // Coherent in every phase and from symbol to symbol: a continuous pilot
                    // (one too noisy for the fixed-pilot test below), not a scattered one.
                    fixed_like: c.iter().all(|&v| v >= LATTICE_MIN_COHERENCE)
                        && lag_coherence(w, 1).0 >= LATTICE_FIXED_LAG1,
                }
            };
            let mut span: Vec<SpanCarrier> = members
                .iter()
                .map(|&(i, s)| span_carrier(cand[i].0, &cs[i], &cand[i].1, s, Some(i)))
                .collect();
            if let (Some(&(ia, _)), Some(&(ib, _))) = (members.first(), members.last()) {
                for &b in holes {
                    if b <= cand[ia].0 || b >= cand[ib].0 || (b - r).rem_euclid(g) != 0 {
                        continue;
                    }
                    let w: Vec<C64> = self
                        .channel(b)
                        .into_iter()
                        .map(|v| unit_pow(v, 1))
                        .collect();
                    let s = (s0 + sigma * (b - r).div_euclid(g)).rem_euclid(pi) as usize;
                    span.push(span_carrier(b, &lag_p(&w), &w, s, None));
                }
                span.sort_by_key(|m| m.bin);
            }
            let mut mk: Vec<bool> = span
                .iter()
                .map(|m| m.top && !m.fixed_like && m.contrast > floor)
                .collect();
            // Bridged only channels whose lattice phase is coherent enough for a pilot.
            let info: Vec<(i64, f64, bool)> = span
                .iter()
                .map(|m| {
                    let eligible = m.top
                        && !m.fixed_like
                        && m.idx.is_some()
                        && m.coherence >= BRIDGE_MIN_COHERENCE;
                    (m.bin, m.contrast, eligible)
                })
                .collect();
            bridge_weak(&info, g, tau, &mut mk);
            let marked: Vec<usize> = span
                .iter()
                .zip(&mk)
                .filter_map(|(m, k)| if *k { m.idx } else { None })
                .collect();
            let marked_holes: Vec<(i64, usize, f64)> = span
                .iter()
                .zip(&mk)
                .filter(|(m, k)| **k && m.idx.is_none())
                .map(|(m, _)| (m.bin, m.phase, m.coherence))
                .collect();
            let nm = members.len();
            if marked.len() < need.max(LATTICE_MIN_CARRIERS) {
                continue;
            }
            let agree = members
                .iter()
                .filter(|&&(i, s)| (0..p).all(|t| t == s || cs[i][t] < cs[i][s]))
                .count();
            let mean_c = members.iter().map(|&(i, s)| cs[i][s]).sum::<f64>() / nm as f64;
            let mean_x = members.iter().map(xs).sum::<f64>() / nm as f64;
            let z_need = 5f64.max((2.0 * (20.0 * hyps as f64).ln()).sqrt());
            let se = sd0 / (nm as f64).sqrt();
            let se_x = se * (1.0 + 1.0 / (p - 1) as f64).sqrt();
            if (agree as f64) < LATTICE_MIN_AGREE * nm as f64
                || mean_x < LATTICE_MIN_CONTRAST
                || mean_c < LATTICE_MIN_COHERENCE
                || (mean_c - mu0) / se < z_need
                || mean_x / se_x < z_need
            {
                continue;
            }
            // Continuous pilots among the lattice carriers.
            let median_lvl = {
                let mut l: Vec<f64> = self
                    .channel_bins
                    .iter()
                    .map(|&b| self.mean_level(b))
                    .collect();
                l.sort_by(f64::total_cmp);
                l.get(l.len() / 2).copied().unwrap_or(1.0).max(1e-300)
            };
            let mut fixed = Vec::new();
            let mut carriers = Vec::new();
            let mut coh = Vec::new();
            for &(i, s) in all.iter() {
                let (b, w) = &cand[i];
                let (c1, w1) = lag_coherence(w, 1);
                if c1 >= LATTICE_FIXED_LAG1 && cs[i].iter().all(|&c| c >= LATTICE_FIXED_COHERENCE) {
                    let phase = w
                        .iter()
                        .enumerate()
                        .map(|(k, v)| v * C64::from_polar(1.0, -w1 * k as f64))
                        .sum::<C64>()
                        .arg();
                    let (c, _, _) = coherence(w);
                    fixed.push(Pilot {
                        bin: *b,
                        coherence: c.max(c1),
                        omega: w1,
                        phase,
                        boost_db: 20.0 * (self.mean_level(*b) / median_lvl).log10(),
                    });
                    continue;
                }
                if !marked.contains(&i) {
                    continue;
                }
                carriers.push((*b, s));
                coh.push(cs[i][s]);
            }
            for &(b, s, c) in &marked_holes {
                carriers.push((b, s));
                coh.push(c);
            }
            carriers.sort_unstable();
            if carriers.len() < need {
                continue;
            }
            coh.sort_by(f64::total_cmp);
            let mut sp = ScatteredPilots {
                cycle: p,
                lattice: lattice_of(&carriers, p),
                coherence: coh[coh.len() / 2],
                carriers,
                boost_db: 0.0,
                pooled: true,
            };
            sp.boost_db = self.scatter_boost_db(&sp);
            return Some((sp, fixed));
        }
        None
    }

    /// Mean |value| of bin `b`.
    fn mean_level(&self, b: i64) -> f64 {
        let v = self.channel(b);
        v.iter().map(|x| x.norm()).sum::<f64>() / v.len().max(1) as f64
    }

    /// Level of the pilot values over the data values of the same carriers, dB.
    pub(super) fn scatter_boost_db(&self, s: &ScatteredPilots) -> f64 {
        let (mut pp, mut np, mut pd, mut nd) = (0.0, 0usize, 0.0, 0usize);
        for &(b, _) in &s.carriers {
            for k in 0..self.nsym {
                let Some(v) = self.value(k, b) else {
                    continue;
                };
                let e = c64(v).norm_sqr();
                if s.is_pilot(b, k) {
                    pp += e;
                    np += 1;
                } else {
                    pd += e;
                    nd += 1;
                }
            }
        }
        if np == 0 || nd == 0 || pd <= 0.0 {
            return 0.0;
        }
        10.0 * ((pp / np as f64) / (pd / nd as f64)).max(1e-30).log10()
    }

    /// O-43 channel estimate from the scattered (and fixed) pilots on the pilot-tracked
    /// values (see the module docs), computed once per analysis; `None` without scattered
    /// pilots or a pilot track.
    pub fn pilot_channel(&self) -> Option<&PilotChannel> {
        self.eq_cache
            .pilot_channel
            .get_or_init(|| self.compute_pilot_channel())
            .as_ref()
    }

    fn compute_pilot_channel(&self) -> Option<PilotChannel> {
        let s = self.scattered.as_ref()?;
        let t = self.track.as_ref()?;
        let p = s.cycle.max(1);
        let nk = self.nsym;
        // The track's common phase and slope averaged over ±p symbols (a whole cycle on
        // each side: the per-symbol fits jump with the set of pilots in the symbol), without
        // the per-carrier residual: a smooth phase reference that the estimate refines.
        let smooth = |x: &[f64]| -> Vec<f64> {
            (0..nk)
                .map(|k| {
                    let (a, b) = (k.saturating_sub(p), (k + p + 1).min(x.len()));
                    if a >= b {
                        return x.get(k).copied().unwrap_or(0.0);
                    }
                    x[a..b].iter().sum::<f64>() / (b - a) as f64
                })
                .collect()
        };
        let (alpha, beta) = (smooth(&t.alpha), smooth(&t.beta));
        let base = |k: usize, b: i64| -> f64 {
            alpha[k] + beta[k] * (b as f64 - t.b_ref) + t.rotation * k as f64
        };
        // Pilot carriers: (bin, symbols, values).
        let mut car: Vec<(i64, Vec<usize>, Vec<C64>)> = Vec::new();
        let mut add = |b: i64, ks: Vec<usize>| {
            let mut kk = Vec::with_capacity(ks.len());
            let mut ys = Vec::with_capacity(ks.len());
            for k in ks {
                if let Some(v) = self.value(k, b) {
                    kk.push(k);
                    ys.push(c64(v) * C64::from_polar(1.0, -base(k, b)));
                }
            }
            if kk.len() >= 2 {
                car.push((b, kk, ys));
            }
        };
        for &(b, ph) in &s.carriers {
            add(b, (ph..nk).step_by(p).collect());
        }
        for pl in &self.pilots {
            add(pl.bin, (0..nk).collect());
        }
        if car.len() < 2 {
            return None;
        }
        car.sort_by_key(|c| c.0);
        let pre: Vec<Vec<C64>> = car
            .iter()
            .map(|(_, _, ys)| {
                let mut v = vec![C64::new(0.0, 0.0)];
                for y in ys {
                    let l = *v.last().expect("non-empty");
                    v.push(l + y);
                }
                v
            })
            .collect();
        // Leave-one-out choice of the averaging half width.
        // The same pilot values for every half width: the interior ones whose window of the
        // smallest width (±p symbols, so every wider one too) holds another pilot.
        let mut best = (f64::INFINITY, 0usize);
        for half in [0, p, 2 * p, 3 * p, 5 * p, 8 * p] {
            let (mut e, mut r) = (0.0, 0.0);
            for (c, (_, ks, ys)) in car.iter().enumerate() {
                for j in 1..ys.len().saturating_sub(1) {
                    if window_mean(ks, &pre[c], j, p, true).is_none() {
                        continue;
                    }
                    let pred = if half == 0 {
                        // Linear interpolation of the neighbours.
                        let (k0, k1, k) = (ks[j - 1] as f64, ks[j + 1] as f64, ks[j] as f64);
                        let w = (k - k0) / (k1 - k0);
                        ys[j - 1] * (1.0 - w) + ys[j + 1] * w
                    } else {
                        match window_mean(ks, &pre[c], j, half, true) {
                            Some(m) => m,
                            None => continue,
                        }
                    };
                    e += (ys[j] - pred).norm_sqr();
                    r += ys[j].norm_sqr();
                }
            }
            if r > 0.0 && e / r < best.0 {
                best = (e / r, half);
            }
        }
        let (loo, half) = best;
        if !loo.is_finite() {
            return None;
        }
        // Every pilot carrier's track over all symbols.
        let tracks: Vec<Vec<C64>> = car
            .iter()
            .enumerate()
            .map(|(c, (_, ks, ys))| {
                let sm: Vec<C64> = (0..ys.len())
                    .map(|j| {
                        if half == 0 {
                            ys[j]
                        } else {
                            window_mean(ks, &pre[c], j, half, false).unwrap_or(ys[j])
                        }
                    })
                    .collect();
                let mut t = Vec::with_capacity(nk);
                let mut j = 0usize;
                for k in 0..nk {
                    while j + 1 < ks.len() && ks[j + 1] <= k {
                        j += 1;
                    }
                    let v = if k <= ks[0] {
                        sm[0]
                    } else if j + 1 >= ks.len() {
                        sm[ks.len() - 1]
                    } else {
                        let w = (k - ks[j]) as f64 / (ks[j + 1] - ks[j]) as f64;
                        sm[j] * (1.0 - w) + sm[j + 1] * w
                    };
                    t.push(v);
                }
                t
            })
            .collect();
        // Chain the carriers: each track divided by its least-squares ratio to the previous.
        let mut aligned: Vec<Vec<C64>> = Vec::with_capacity(tracks.len());
        for t in &tracks {
            let a = match aligned.last() {
                None => t.clone(),
                Some(prev) => {
                    let num: C64 = t.iter().zip(prev).map(|(x, y)| x * y.conj()).sum();
                    let den: f64 = prev.iter().map(|y| y.norm_sqr()).sum();
                    let c = if den > 0.0 && num.norm() > 0.0 {
                        num / den
                    } else {
                        C64::new(1.0, 0.0)
                    };
                    t.iter().map(|x| x / c).collect()
                }
            };
            aligned.push(a);
        }
        let bins: Vec<i64> = car.iter().map(|c| c.0).collect();
        let nb = self.nbins;
        let mut h = vec![C64::new(0.0, 0.0); nk * nb];
        for j in 0..nb {
            let b = self.bin_lo + j as i64;
            let i = bins.partition_point(|&x| x <= b);
            // (lower carrier, upper carrier, weight of the upper)
            let (lo, hi, w) = if i == 0 {
                (0, 0, 0.0)
            } else if i >= bins.len() || bins[i - 1] == b {
                (i - 1, i - 1, 0.0)
            } else {
                let w = (b - bins[i - 1]) as f64 / (bins[i] - bins[i - 1]) as f64;
                (i - 1, i, w)
            };
            for k in 0..nk {
                h[k * nb + j] = (aligned[lo][k] * (1.0 - w) + aligned[hi][k] * w)
                    * C64::from_polar(1.0, base(k, b));
            }
        }
        Some(PilotChannel {
            bin_lo: self.bin_lo,
            nbins: nb,
            h,
            half,
            loo_db: 10.0 * loo.max(1e-30).log10(),
        })
    }
}

/// Values of a carrier equalised by the pilot channel estimate `h` (O-43): `zf` divides by it
/// with its magnitude floored at 0.3 of the carrier's RMS estimate (a deep fade of the
/// estimate does not blow up the noise); otherwise only its phase is removed.
pub(super) fn pilot_equalise(v: &[C64], h: &[C64], zf: bool) -> Vec<C64> {
    let rms = (h.iter().map(|x| x.norm_sqr()).sum::<f64>() / h.len().max(1) as f64).sqrt();
    v.iter()
        .zip(h)
        .map(|(x, g)| {
            let a = g.norm();
            if a <= 0.0 || rms <= 0.0 {
                return *x;
            }
            let u = g / a;
            if zf {
                x / (u * a.max(0.3 * rms)) * rms
            } else {
                x * u.conj()
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lattice_of_hf_pattern() {
        // Odd bins 9…79, phase stepping by 1 every 2 bins (HF modem: three sets, cycle 3).
        let carriers: Vec<(i64, usize)> = (0..36).map(|i| (9 + 2 * i, (i as usize) % 3)).collect();
        let l = lattice_of(&carriers, 3).unwrap();
        assert_eq!(l.carrier_step, 2);
        assert_eq!(l.spacing, 6);
        assert_eq!(l.shift, 2);
        assert_eq!(l.first_bin, 9);
        // Phase stepping down: the pilots move down by 2 bins per symbol.
        let carriers: Vec<(i64, usize)> = (0..36)
            .map(|i| (9 + 2 * i, (3 - (i as usize) % 3) % 3))
            .collect();
        let l = lattice_of(&carriers, 3).unwrap();
        assert_eq!(l.shift, -2);
        // DVB-T-like: every 3rd carrier, cycle 4, shift 3.
        let carriers: Vec<(i64, usize)> = (0..20).map(|i| (3 * i, (i as usize) % 4)).collect();
        let l = lattice_of(&carriers, 4).unwrap();
        assert_eq!(
            (l.carrier_step, l.spacing, l.shift, l.first_bin),
            (3, 12, 3, 0)
        );
        // One off-grid carrier (bin 40) among the odd bins: the lattice stays.
        let mut carriers: Vec<(i64, usize)> =
            (0..36).map(|i| (9 + 2 * i, (i as usize) % 3)).collect();
        carriers.push((40, 0));
        let l = lattice_of(&carriers, 3).unwrap();
        assert_eq!(
            (l.carrier_step, l.spacing, l.shift, l.first_bin),
            (2, 6, 2, 9)
        );
        // All carriers in one phase: no lattice.
        let carriers: Vec<(i64, usize)> = (0..10).map(|i| (2 * i, 1)).collect();
        assert!(lattice_of(&carriers, 3).is_none());
    }

    #[test]
    fn lattice_pilot_positions_match_the_carrier_phases() {
        let carriers: Vec<(i64, usize)> =
            (0..36).map(|i| (9 + 2 * i, (i as usize + 1) % 3)).collect();
        let l = lattice_of(&carriers, 3).unwrap();
        for k in 0..9usize {
            for &(b, s) in &carriers {
                let on = (b - l.first_bin - l.shift * k as i64).rem_euclid(l.spacing) == 0;
                assert_eq!(on, k % 3 == s, "bin {b} symbol {k}");
            }
        }
        for &(b, s) in &carriers {
            assert_eq!(l.phase_of(b, 3), Some(s), "bin {b}");
            assert_eq!(l.phase_of(b + 1, 3), None, "bin {}", b + 1);
        }
    }

    #[test]
    fn bridge_weak_marks_single_weak_carrier_between_marked_ones() {
        // Bins 8, 10, …, 22; 14 weak (0.15 > τ = 0.14), 18 below τ.
        let x = [0.3, 0.3, 0.3, 0.15, 0.3, 0.1, 0.3, 0.3];
        let m: Vec<(i64, f64, bool)> = (0..8).map(|i| (8 + 2 * i as i64, x[i], true)).collect();
        let mut mk: Vec<bool> = x.iter().map(|&v| v > 0.2).collect();
        bridge_weak(&m, 2, 0.14, &mut mk);
        assert_eq!(mk, [true, true, true, true, true, false, true, true]);
        // Not eligible (not most coherent at the lattice phase, or a hole): not marked.
        let mut m2 = m.clone();
        m2[3].2 = false;
        let mut mk: Vec<bool> = x.iter().map(|&v| v > 0.2).collect();
        bridge_weak(&m2, 2, 0.14, &mut mk);
        assert!(!mk[3]);
    }

    #[test]
    fn bridge_weak_leaves_gaps_and_ends() {
        let tau = 0.14;
        let floor = 0.2;
        // A run of two weak carriers (a gap) and a weak carrier at the end: not marked.
        let x = [0.15, 0.3, 0.15, 0.15, 0.3, 0.15];
        let m: Vec<(i64, f64, bool)> = (0..6).map(|i| (10 + 2 * i as i64, x[i], true)).collect();
        let mut mk: Vec<bool> = x.iter().map(|&v| v > floor).collect();
        bridge_weak(&m, 2, tau, &mut mk);
        assert_eq!(mk, [false, true, false, false, true, false]);
        // A missing lattice carrier next to the weak one (bin 14 not in the set): not bounded.
        let m: Vec<(i64, f64, bool)> = vec![(10, 0.3, true), (12, 0.15, true), (16, 0.3, true)];
        let mut mk = vec![true, false, true];
        bridge_weak(&m, 2, tau, &mut mk);
        assert_eq!(mk, [true, false, true]);
    }
}
