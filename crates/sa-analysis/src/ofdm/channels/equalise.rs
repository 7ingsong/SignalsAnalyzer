//! O-42 equalised constellations and EVM.
//!
//! The absolute values of a channel divided by a running complex gain `g_k`:
//!
//! 1. the input: with a pilot track (O-36) the tracked values (the pilots' common phase and
//!    timing drift removed, interpolated over the bins); otherwise the values with the known
//!    rotations (grid rotation, model B's 2π·K·b) and the blind phase track of the data
//!    channels (their M-th power per block of symbols, common phase and slope over the bins,
//!    see [`super::blind`]) removed — a phase wander common to the channels (fading, a
//!    drifting offset) is followed with all channels' data, not one channel's;
//! 2. a blind start: the phase of the mean M-th power over ±[`EQ_BLIND_HALF`] symbols
//!    (unwrapped along the record) rotated to the reference's canonical axis (QAM / QPSK: the
//!    grid axis-aligned), the amplitude the running RMS;
//! 3. three decision-directed passes: the nearest point `d_k` of the reference constellation
//!    of `y_k = v_k/g_k`, then `g_k ← Σ c_jk·v_j·d*_j / Σ |d_j|²` over ±[`EQ_HALF`] symbols,
//!    symbol k itself left out (the EVM is not flattered by its own value). `c_jk` turns
//!    symbol j's term into symbol k's orientation: the multiple of 2π/M nearest to
//!    `arg(g_k/g_j)` (the true gain turns far less than π/M within the window, so a larger
//!    difference is a slip of the blind start, harmless for an M-fold constellation); two
//!    orientations are never mixed in one average. (A purely relative update
//!    `g_k ← g_k·Σ y_j·d*_j/Σ|d_j|²` does the same but keeps the start's own error faster
//!    than the window: about 4 dB worse on a fading channel.)
//!
//! Everything shared by the channels (the blind track, the QAM order, the fallback
//! reference) and every channel's running gain are computed once per analysis and kept in
//! it ([`EqCache`]): stepping First / Last only sums the EVM of the kept points.
//!
//! The reference constellation is the channel's identified modulation (the dominant one for an
//! unidentified channel); a QAM is taken as 16- or 64-QAM, whichever leaves the smaller
//! error relative to its point spacing over the QAM channels. Pilot and service values (fixed
//! pilots excepted, which are equalised on their own single point) are left out of the gain
//! and the EVM.
//!
//! EVM `= Σ|y_k − d_k|² / Σ|d_k|²` (dB) against the decisions, over the data values of the
//! range: "static" with one gain per channel over the range (the plain absolute constellation
//! with its best fixed rotation and scale: what a residual rotation or fading costs),
//! "equalised" with the running gain.

use std::collections::HashMap;
use std::f64::consts::{FRAC_1_SQRT_2, PI, TAU};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use sa_core::Complex32;
use sa_dsp::fir::C64;
use serde::Serialize;

use super::blind::{BlindStats, BlindSync, BlindTrack};
use super::{ChannelAnalysis, ChannelMod, FormationModel, c64};

/// Results of one analysis computed when first needed and kept with it (O-42): the blind
/// statistics, M and track, the QAM order, the fallback reference and every channel's
/// running gain. A clone starts empty (its values may be changed); two caches always compare
/// equal (they hold nothing the values do not determine).
#[derive(Default)]
pub struct EqCache {
    pub(crate) stats: OnceLock<BlindStats>,
    pub(crate) blind_m: OnceLock<Option<u32>>,
    pub(crate) blind: OnceLock<(Option<BlindTrack>, Option<BlindSync>)>,
    qam: OnceLock<EqReference>,
    fallback: OnceLock<Option<EqReference>>,
    pub(crate) pilot_channel: OnceLock<Option<super::scatter::PilotChannel>>,
    channels: Mutex<HashMap<i64, Option<Arc<EqualisedChannel>>>>,
    pub(crate) track_runs: AtomicUsize,
    gain_runs: AtomicUsize,
}

impl Clone for EqCache {
    fn clone(&self) -> Self {
        EqCache::default()
    }
}

impl PartialEq for EqCache {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl std::fmt::Debug for EqCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EqCache").finish_non_exhaustive()
    }
}

/// Half-width of the decision-directed gain window, symbols (the gain follows fading slower
/// than about Br/(2·EQ_HALF); its noise adds about 1/(2·EQ_HALF) of the noise power).
pub const EQ_HALF: usize = 10;
/// Half-width of the blind (M-th power) start of the gain, symbols.
pub const EQ_BLIND_HALF: usize = 32;

/// Reference constellation of the equalised display (unit mean power).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum EqReference {
    /// One point at 1 (a pilot).
    Pilot,
    /// ±1.
    Bpsk,
    /// (±1 ± j)/√2.
    Qpsk,
    /// 8-PSK, points at multiples of π/4.
    Psk8,
    /// Square 16-QAM.
    Qam16,
    /// Square 64-QAM.
    Qam64,
}

impl EqReference {
    /// Display name.
    pub fn label(self) -> &'static str {
        match self {
            EqReference::Pilot => "pilot",
            EqReference::Bpsk => "BPSK",
            EqReference::Qpsk => "QPSK",
            EqReference::Psk8 => "8-PSK",
            EqReference::Qam16 => "16-QAM",
            EqReference::Qam64 => "64-QAM",
        }
    }

    /// Power that removes the modulation.
    fn power(self) -> i32 {
        match self {
            EqReference::Pilot => 1,
            EqReference::Bpsk => 2,
            EqReference::Qpsk | EqReference::Qam16 | EqReference::Qam64 => 4,
            EqReference::Psk8 => 8,
        }
    }

    /// Canonical angle of the mean M-th power.
    fn target(self) -> f64 {
        super::blind::blind_target(self.power() as u32)
    }

    /// Smallest distance between two points.
    fn spacing(self) -> f64 {
        match self {
            EqReference::Pilot => 2.0,
            EqReference::Bpsk => 2.0,
            EqReference::Qpsk => 2.0 * FRAC_1_SQRT_2,
            EqReference::Psk8 => 2.0 * (PI / 8.0).sin(),
            EqReference::Qam16 => 2.0 / 10f64.sqrt(),
            EqReference::Qam64 => 2.0 / 42f64.sqrt(),
        }
    }

    /// Nearest point of `y`.
    pub fn decide(self, y: C64) -> C64 {
        let qam = |x: f64, l: f64, s: f64| -> f64 {
            // Odd levels ±1, ±3, … ±(l − 1) at scale s.
            let q = 2.0 * ((x * s + l) / 2.0).floor() - l + 1.0;
            q.clamp(1.0 - l, l - 1.0) / s
        };
        match self {
            EqReference::Pilot => C64::new(1.0, 0.0),
            EqReference::Bpsk => C64::new(if y.re >= 0.0 { 1.0 } else { -1.0 }, 0.0),
            EqReference::Qpsk => {
                C64::new(
                    if y.re >= 0.0 { 1.0 } else { -1.0 },
                    if y.im >= 0.0 { 1.0 } else { -1.0 },
                ) * FRAC_1_SQRT_2
            }
            EqReference::Psk8 => {
                let a = (y.arg() / (PI / 4.0)).round() * (PI / 4.0);
                C64::from_polar(1.0, a)
            }
            EqReference::Qam16 => {
                let s = 10f64.sqrt();
                C64::new(qam(y.re, 4.0, s), qam(y.im, 4.0, s))
            }
            EqReference::Qam64 => {
                let s = 42f64.sqrt();
                C64::new(qam(y.re, 8.0, s), qam(y.im, 8.0, s))
            }
        }
    }
}

/// One channel equalised: all analysed symbols.
#[derive(Debug, Clone, PartialEq)]
pub struct EqualisedChannel {
    /// Signed bin.
    pub bin: i64,
    /// Reference constellation.
    pub reference: EqReference,
    /// `v_k / g_k` of every symbol.
    pub points: Vec<C64>,
    /// Nearest reference point of every symbol.
    pub decided: Vec<C64>,
    /// The symbol is a data value of this channel (in the gain and the EVM).
    pub used: Vec<bool>,
}

impl EqualisedChannel {
    /// EVM over symbols `range` (`None`: all), dB; `None` without data values.
    pub fn evm_db(&self, range: Option<(usize, usize)>) -> Option<f64> {
        let (e, r) = self.evm_sums(range);
        (r > 0.0).then(|| 10.0 * (e / r).max(1e-30).log10())
    }

    /// `(Σ|y − d|², Σ|d|²)` over the data values of `range`.
    pub fn evm_sums(&self, range: Option<(usize, usize)>) -> (f64, f64) {
        let n = self.points.len();
        let (a, b) = range.unwrap_or((0, n));
        let (mut e, mut r) = (0.0, 0.0);
        for k in a.min(n)..b.min(n) {
            if self.used[k] {
                e += (self.points[k] - self.decided[k]).norm_sqr();
                r += self.decided[k].norm_sqr();
            }
        }
        (e, r)
    }
}

/// EVM over the data channels of [`ChannelAnalysis::evm_report`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct EvmReport {
    /// With one gain per channel over the range (the plain absolute constellations), dB.
    pub static_db: f64,
    /// With the running gain (the Equalised display), dB.
    pub equalised_db: f64,
    /// Channels measured.
    pub channels: usize,
    /// Reference of the dominant modulation.
    pub reference: EqReference,
}

/// Running window sums `Σ_{j∈[k−h, k+h]} x_j` (clipped) of every k from prefix sums.
fn window_sums(x: &[C64], half: usize) -> Vec<C64> {
    let n = x.len();
    let mut pre = Vec::with_capacity(n + 1);
    pre.push(C64::new(0.0, 0.0));
    for v in x {
        let l = *pre.last().expect("non-empty");
        pre.push(l + v);
    }
    (0..n)
        .map(|k| pre[(k + half + 1).min(n)] - pre[k.saturating_sub(half)])
        .collect()
}

/// The running (`half` = Some) or fixed (`None`) gain of `v` for `reference` over the `used`
/// values; see the module docs.
fn gains(v: &[C64], used: &[bool], reference: EqReference, half: Option<usize>) -> Vec<C64> {
    let n = v.len();
    let m = reference.power();
    let mf = f64::from(m);
    let zero = C64::new(0.0, 0.0);
    let pw: Vec<C64> = v
        .iter()
        .zip(used)
        .map(|(x, &u)| {
            let a = x.norm();
            if u && a > 0.0 {
                (x / a).powi(m) * a
            } else {
                zero
            }
        })
        .collect();
    let en: Vec<C64> = v
        .iter()
        .zip(used)
        .map(|(x, &u)| {
            C64::new(
                if u { x.norm_sqr() } else { 0.0 },
                if u { 1.0 } else { 0.0 },
            )
        })
        .collect();
    let (sp, se) = match half {
        Some(h) => {
            let h0 = h.max(EQ_BLIND_HALF);
            (window_sums(&pw, h0), window_sums(&en, h0))
        }
        None => (
            vec![pw.iter().sum::<C64>(); n],
            vec![en.iter().sum::<C64>(); n],
        ),
    };
    // Blind start: unwrapped M-th power phase, running RMS.
    let mut g = vec![C64::new(1.0, 0.0); n];
    let mut prev: Option<f64> = None;
    for k in 0..n {
        let ph = if sp[k].norm() > 0.0 {
            let a = sp[k].arg();
            let u = match prev {
                Some(p) => p + super::super::wrap(a - p, TAU),
                None => a,
            };
            prev = Some(u);
            u
        } else {
            prev.unwrap_or(0.0)
        };
        let rms = if se[k].im > 0.0 {
            (se[k].re / se[k].im).sqrt()
        } else {
            1.0
        };
        g[k] = C64::from_polar(rms.max(1e-300), (ph - reference.target()) / mf);
    }
    dd_passes(v, used, reference, half, &mut g);
    g
}

/// Three decision-directed passes on the gains `g` (see the module docs): over ±`half`
/// symbols (symbol k left out) every term brought to symbol k's orientation, the nearest
/// multiple of 2π/M of `arg(g_k/g_j)` (from the slips counted along the record: O(n));
/// `None`: one gain over all values.
fn dd_passes(v: &[C64], used: &[bool], reference: EqReference, half: Option<usize>, g: &mut [C64]) {
    let n = v.len();
    let zero = C64::new(0.0, 0.0);
    let step = TAU / f64::from(reference.power());
    for _ in 0..3 {
        let mut num = vec![zero; n];
        let mut den = vec![0.0f64; n];
        for k in 0..n {
            if used[k] && g[k].norm() > 0.0 {
                let d = reference.decide(v[k] / g[k]);
                num[k] = v[k] * d.conj();
                den[k] = d.norm_sqr();
            }
        }
        match half {
            Some(h) => {
                // Slips counted along the record (s_k − s_j is the multiple of 2π/M nearest
                // to arg(g_k/g_j) while the true gain turns less than π/M between them):
                // every term in one slip-free frame, O(n) window sums, back to k's frame.
                let mut slip = 0.0f64;
                let rot: Vec<C64> = (0..n)
                    .map(|k| {
                        if k > 0 && g[k].norm() > 0.0 && g[k - 1].norm() > 0.0 {
                            slip += ((g[k] / g[k - 1]).arg() / step).round();
                        }
                        C64::from_polar(1.0, slip * step)
                    })
                    .collect();
                let numc: Vec<C64> = num.iter().zip(&rot).map(|(x, r)| x * r.conj()).collect();
                let denc: Vec<C64> = den.iter().map(|&d| C64::new(d, 0.0)).collect();
                let (sn, sd) = (window_sums(&numc, h), window_sums(&denc, h));
                for k in 0..n {
                    let d = sd[k].re - den[k];
                    let x = (sn[k] - numc[k]) * rot[k];
                    if d > 0.0 && x.norm() > 0.0 {
                        g[k] = x / d;
                    }
                }
            }
            None => {
                let (sn, sd): (C64, f64) = (num.iter().sum(), den.iter().sum());
                if sd > 0.0 && sn.norm() > 0.0 {
                    g.iter_mut().for_each(|x| *x = sn / sd);
                }
            }
        }
    }
}

/// `Σ|y − d|² / Σ|d|²` of `y = v/g` over the `used` values (∞ without any).
fn decision_error(v: &[C64], used: &[bool], reference: EqReference, g: &[C64]) -> f64 {
    let (mut e, mut r) = (0.0f64, 0.0f64);
    for k in 0..v.len() {
        if used[k] && g[k].norm() > 0.0 {
            let y = v[k] / g[k];
            let d = reference.decide(y);
            e += (y - d).norm_sqr();
            r += d.norm_sqr();
        }
    }
    if r > 0.0 { e / r } else { f64::INFINITY }
}

/// `r` leaves a smaller decision error over all its data values than `q`.
fn smaller_error(r: &EqualisedChannel, q: &EqualisedChannel) -> bool {
    let ((e1, r1), (e2, r2)) = (q.evm_sums(None), r.evm_sums(None));
    r2 > 0.0 && (r1 <= 0.0 || e2 / r2 < e1 / r1)
}

/// `r` leaves a smaller decision error over its data values at even symbols than `q`.
fn smaller_error_even(r: &EqualisedChannel, q: &EqualisedChannel) -> bool {
    let even = |c: &EqualisedChannel| {
        let (mut e, mut d) = (0.0, 0.0);
        for k in (0..c.points.len()).step_by(2) {
            if c.used[k] {
                e += (c.points[k] - c.decided[k]).norm_sqr();
                d += c.decided[k].norm_sqr();
            }
        }
        (e, d)
    };
    let ((e1, r1), (e2, r2)) = (even(q), even(r));
    r2 > 0.0 && (r1 <= 0.0 || e2 / r2 < e1 / r1)
}

/// Equalise `v` with the gains of `half` (see [`gains`]).
fn equalise(
    bin: i64,
    v: &[C64],
    used: Vec<bool>,
    reference: EqReference,
    half: Option<usize>,
) -> EqualisedChannel {
    let mut g = gains(v, &used, reference, half);
    if let Some(h) = half {
        // The other start: the one gain over the record, then the same running passes. A
        // channel's own M-th power over ±EQ_BLIND_HALF symbols is noisy for a dense QAM
        // (64-QAM: a few degrees, enough for decisions to lock a stretch off the grid);
        // without fading the fixed start is exact. The start leaving the smaller decision
        // error is kept.
        let mut f = gains(v, &used, reference, None);
        dd_passes(v, &used, reference, Some(h), &mut f);
        if decision_error(v, &used, reference, &f) < decision_error(v, &used, reference, &g) {
            g = f;
        }
    }
    let points: Vec<C64> = v
        .iter()
        .zip(&g)
        .map(|(x, g)| {
            if g.norm() > 0.0 {
                x / g
            } else {
                C64::new(0.0, 0.0)
            }
        })
        .collect();
    let decided = points.iter().map(|y| reference.decide(*y)).collect();
    EqualisedChannel {
        bin,
        reference,
        points,
        decided,
        used,
    }
}

/// Values the equaliser starts from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EqInput {
    /// As the plain absolute constellation (model B's turn removed): the static EVM.
    Plain,
    /// The known rotations removed (grid rotation, model B's turn).
    Raw,
    /// The pilot-tracked values, or without pilots the raw ones with the blind track removed.
    Tracked,
}

impl ChannelAnalysis {
    /// The dominant modulation (an unidentified majority is none).
    fn eq_dominant(&self) -> Option<ChannelMod> {
        self.dominant_modulation()
            .filter(|m| *m != ChannelMod::Unknown)
    }

    /// The blind phase track of the equaliser input (without a pilot track only).
    fn eq_blind(&self) -> Option<&BlindTrack> {
        if self.track.is_none() {
            self.blind_track()
        } else {
            None
        }
    }

    /// Values of bin `b` as the equaliser sees them (see the module docs) and which of them
    /// are data (`pilot`: a fixed pilot, all its values used). `plain`: the values of the
    /// absolute constellation ([`ChannelAnalysis::constellation`]: model B's turn removed,
    /// no tracking) for the static EVM (no blind track needed).
    fn eq_input(&self, b: i64, pilot: bool, mode: EqInput) -> (Vec<C64>, Vec<bool>) {
        let fs = self.first_symbol as f64;
        let v: Vec<C64> = if mode == EqInput::Plain {
            let luf = self.params.lu_frac.unwrap_or(self.params.lu as f64);
            let k = (self.params.ls - luf) / luf;
            let b_turn = self.formation == FormationModel::B
                || (self.formation == FormationModel::C && pilot);
            let turn = if b_turn && k.is_finite() {
                TAU * k * b as f64
            } else {
                0.0
            };
            (0..self.nsym)
                .map(|k| {
                    self.value(k, b).map(c64).unwrap_or_default()
                        * C64::from_polar(1.0, -turn * (k as f64 + fs))
                })
                .collect()
        } else if self.track.is_some() && mode == EqInput::Tracked {
            (0..self.nsym)
                .map(|k| self.tracked_value(k, b).map(c64).unwrap_or_default())
                .collect()
        } else {
            let turn = self.known_turn(b);
            let blind = if mode == EqInput::Tracked {
                self.eq_blind()
            } else {
                None
            };
            (0..self.nsym)
                .map(|k| {
                    let ph = blind.map_or(0.0, |(_, bc, pa, ps)| pa[k] + ps[k] * (b as f64 - bc));
                    self.value(k, b).map(c64).unwrap_or_default()
                        * C64::from_polar(1.0, -turn * (k as f64 + fs) - ph)
                })
                .collect()
        };
        let used = (0..self.nsym)
            .map(|k| v[k].norm() > 0.0 && (pilot || !self.not_data(k, b)))
            .collect();
        (v, used)
    }

    /// Reference constellation of bin `b` for the Equalised display and the EVM; `None` for
    /// an unidentified channel of a record without a dominant modulation nor a blind M, or
    /// a DC carrier.
    pub fn eq_reference(&self, b: i64) -> Option<EqReference> {
        if self.pilots.iter().any(|p| p.bin == b) {
            return Some(EqReference::Pilot);
        }
        let own = self
            .modulation
            .iter()
            .find(|c| c.bin == b)
            .map(|c| c.modulation);
        let m = match (own, self.eq_dominant()) {
            (Some(ChannelMod::Unknown) | None, Some(d)) => d,
            (Some(ChannelMod::Unknown) | None, None) => {
                // From the blind M (2: BPSK; 4: QPSK, 16- or 64-QAM by fit; 8: 8-PSK).
                return *self.eq_cache.fallback.get_or_init(|| match self.blind_m() {
                    Some(2) => Some(EqReference::Bpsk),
                    Some(4) => Some(self.square_reference(true)),
                    Some(8) => Some(EqReference::Psk8),
                    _ => None,
                });
            }
            (Some(m), _) => m,
        };
        Some(match m {
            ChannelMod::Pilot => EqReference::Pilot,
            ChannelMod::Bpsk | ChannelMod::Dbpsk => EqReference::Bpsk,
            ChannelMod::Qpsk | ChannelMod::Dqpsk => EqReference::Qpsk,
            ChannelMod::Psk8
            | ChannelMod::Pi4Dqpsk
            | ChannelMod::QpskOrPi4
            | ChannelMod::DqpskOrPi4 => EqReference::Psk8,
            ChannelMod::Qam => self.qam_reference(),
            ChannelMod::Carrier | ChannelMod::Unknown => return None,
        })
    }

    /// QAM order of the record: 16- or 64-QAM, whichever leaves the smaller decision error
    /// relative to its point spacing after equalisation, over (at most 16 of) the QAM
    /// channels and their first 1000 symbols (computed once per analysis).
    pub fn qam_reference(&self) -> EqReference {
        *self
            .eq_cache
            .qam
            .get_or_init(|| self.square_reference(false))
    }

    /// 16- or 64-QAM (see [`ChannelAnalysis::qam_reference`]); with `qpsk` (an unidentified
    /// 4-fold constellation, over all data channels) QPSK first when its decision error is
    /// below 5 % of its spacing² (QPSK is a subset of 16-QAM, which would also fit it).
    fn square_reference(&self, qpsk: bool) -> EqReference {
        let dominant = self.eq_dominant();
        let bins: Vec<i64> = self
            .blind_bins()
            .into_iter()
            .filter(|&b| {
                let own = self
                    .modulation
                    .iter()
                    .find(|c| c.bin == b)
                    .map(|c| c.modulation);
                qpsk || own == Some(ChannelMod::Qam)
                    || (matches!(own, Some(ChannelMod::Unknown) | None)
                        && dominant == Some(ChannelMod::Qam))
            })
            .take(16)
            .collect();
        let inputs: Vec<(i64, Vec<C64>, Vec<bool>)> = bins
            .iter()
            .map(|&b| {
                let (mut v, mut used) = self.eq_input(b, false, EqInput::Tracked);
                v.truncate(1000);
                used.truncate(1000);
                (b, v, used)
            })
            .collect();
        let score = |r: EqReference| -> f64 {
            let (mut e, mut n) = (0.0f64, 0.0f64);
            for (b, v, used) in &inputs {
                let q = equalise(*b, v, used.clone(), r, Some(EQ_HALF));
                for k in 0..q.points.len() {
                    if q.used[k] {
                        e += (q.points[k] - q.decided[k]).norm_sqr();
                        n += 1.0;
                    }
                }
            }
            e / n.max(1.0) / r.spacing().powi(2)
        };
        if qpsk && !inputs.is_empty() && score(EqReference::Qpsk) < 0.05 {
            return EqReference::Qpsk;
        }
        if inputs.is_empty() || score(EqReference::Qam16) <= score(EqReference::Qam64) {
            EqReference::Qam16
        } else {
            EqReference::Qam64
        }
    }

    fn equalised_with(
        &self,
        b: i64,
        reference: EqReference,
        half: Option<usize>,
        range: Option<(usize, usize)>,
        use_pilot_channel: bool,
    ) -> EqualisedChannel {
        let pilot = reference == EqReference::Pilot;
        if half.is_none() {
            let (v, mut used) = self.eq_input(b, pilot, EqInput::Plain);
            if let Some((a, e)) = range {
                // One gain over the range only.
                for (k, u) in used.iter_mut().enumerate() {
                    *u &= k >= a && k < e;
                }
            }
            return equalise(b, &v, used, reference, None);
        }
        let (v, used) = self.eq_input(b, pilot, EqInput::Tracked);
        let mut q = equalise(b, &v, used.clone(), reference, half);
        if !pilot
            && use_pilot_channel
            && let Some(pc) = self.pilot_channel()
        {
            // O-43: also the tracked values equalised by the scattered pilots' channel
            // estimate (divided by it, its magnitude floored, or only its phase removed),
            // then the same running gain: the one leaving the smallest decision error over
            // the even symbols (the choice is not made on all the values the EVM reports;
            // each gain leaves its own symbol out).
            let h: Vec<C64> = (0..self.nsym)
                .map(|k| pc.at(k, b).unwrap_or_default())
                .collect();
            let raw: Vec<C64> = (0..self.nsym)
                .map(|k| self.value(k, b).map(c64).unwrap_or_default())
                .collect();
            for zf in [true, false] {
                let w = super::scatter::pilot_equalise(&raw, &h, zf);
                let r = equalise(b, &w, used.clone(), reference, half);
                if smaller_error_even(&r, &q) {
                    q = r;
                }
            }
        }
        if self.track.is_some() || self.eq_blind().is_none() {
            return q;
        }
        // Without pilots also the values without the blind track (its own noise, a dense
        // QAM's weak M-th power, may exceed what it follows on a channel without fading):
        // the one leaving the smaller decision error.
        let (v, used) = self.eq_input(b, pilot, EqInput::Raw);
        let r = equalise(b, &v, used, reference, half);
        if smaller_error(&r, &q) { r } else { q }
    }

    /// O-42 bin `b` equalised with the running gain (see the module docs); `None` for a bin
    /// without values or without a reference constellation. Computed once per analysis and
    /// bin.
    pub fn equalised_channel(&self, b: i64) -> Option<Arc<EqualisedChannel>> {
        self.value(0, b)?;
        // A panic elsewhere while holding the lock leaves consistent entries (inserted
        // whole): recover the map from a poisoned lock.
        let map = || {
            self.eq_cache
                .channels
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        };
        if let Some(q) = map().get(&b) {
            return q.clone();
        }
        // Computed outside the lock (it may need the shared parts first).
        let q = self.eq_reference(b).map(|r| {
            self.eq_cache.gain_runs.fetch_add(1, Ordering::Relaxed);
            Arc::new(self.equalised_with(b, r, Some(EQ_HALF), None, true))
        });
        map().insert(b, q.clone());
        q
    }

    /// Diagnostics of the kept equalisation (O-42): how many times the blind search (the
    /// track and the blind Auto result together) and a channel's running gain were computed
    /// for this analysis.
    #[doc(hidden)]
    pub fn eq_cache_runs(&self) -> (usize, usize) {
        (
            self.eq_cache.track_runs.load(Ordering::Relaxed),
            self.eq_cache.gain_runs.load(Ordering::Relaxed),
        )
    }

    /// Computes what every channel's equalisation shares (the blind track and the blind
    /// Auto result without a pilot track, the fallback reference / QAM order), e.g. in the
    /// background job right after the analysis, so that neither the first display nor the
    /// Auto (blind) button does.
    pub fn prepare_equalisation(&self) {
        if self.track.is_none() {
            let _ = self.blind_results();
        }
        for b in self.blind_bins() {
            if self.eq_reference(b).is_some() {
                break;
            }
        }
    }

    /// Bin `b` equalised with (`pilot_channel`) or without the scattered pilots' channel
    /// estimate among the inputs (O-43; for comparisons, not kept).
    #[doc(hidden)]
    pub fn equalised_channel_with(&self, b: i64, pilot_channel: bool) -> Option<EqualisedChannel> {
        self.value(0, b)?;
        let r = self.eq_reference(b)?;
        Some(self.equalised_with(b, r, Some(EQ_HALF), None, pilot_channel))
    }

    /// O-42 Equalised value of every analysed symbol of bin `b`, indexed by symbol (the
    /// scattered pilots' values included: see [`super::ScatteredPilots::is_pilot`]); without
    /// a reference constellation the plain absolute values.
    pub fn equalised_symbols(&self, b: i64) -> Vec<Complex32> {
        match self.equalised_channel(b) {
            Some(q) => q
                .points
                .iter()
                .map(|p| Complex32::new(p.re as f32, p.im as f32))
                .collect(),
            None => self.constellation(b, false, 1, 0, None),
        }
    }

    /// O-42 Equalised constellation of bin `b` (every `each`-th symbol from `start_plus`,
    /// symbols `range`, as [`ChannelAnalysis::constellation`]), the scattered pilots' values
    /// left out (O-43: data only); without a reference constellation the plain absolute
    /// constellation.
    pub fn equalised_constellation(
        &self,
        b: i64,
        each: usize,
        start_plus: usize,
        range: Option<(usize, usize)>,
    ) -> Vec<Complex32> {
        let Some(q) = self.equalised_channel(b) else {
            return self.constellation(b, false, each, start_plus, range);
        };
        let each = each.max(1);
        let n = q.points.len();
        let (a, e) = range.unwrap_or((0, n));
        // The scattered pilots' values are not data (O-43): left out.
        let pilot = |k: usize| self.scattered.as_ref().is_some_and(|s| s.is_pilot(b, k));
        (a.min(n)..e.min(n))
            .filter(|&k| k % each == start_plus % each && !pilot(k))
            .map(|k| Complex32::new(q.points[k].re as f32, q.points[k].im as f32))
            .collect()
    }

    /// EVM of bin `b` over symbols `range` (`None`: all), dB: with the running gain
    /// (`equalised`, from the kept [`ChannelAnalysis::equalised_channel`]) or one gain over
    /// the range (the plain absolute constellation's best fixed rotation and scale; no blind
    /// track). `None` without data values or reference.
    pub fn channel_evm(
        &self,
        b: i64,
        equalised: bool,
        range: Option<(usize, usize)>,
    ) -> Option<f64> {
        self.value(0, b)?;
        if equalised {
            return self.equalised_channel(b)?.evm_db(range);
        }
        let r = self.eq_reference(b)?;
        self.equalised_with(b, r, None, range, true).evm_db(range)
    }

    /// O-42 EVM of the data channels (pilots and the DC carrier left out) over symbols
    /// `range`, pooled (`Σ` errors / `Σ` reference powers): static and equalised. `None`
    /// without a data channel with a reference constellation.
    pub fn evm_report(&self, range: Option<(usize, usize)>) -> Option<EvmReport> {
        self.evm_report_with(range, true)
    }

    /// [`ChannelAnalysis::evm_report`] with (`pilot_channel`) or without the scattered
    /// pilots' channel estimate among the equaliser's inputs (O-43; for comparisons, not
    /// kept).
    #[doc(hidden)]
    pub fn evm_report_with(
        &self,
        range: Option<(usize, usize)>,
        pilot_channel: bool,
    ) -> Option<EvmReport> {
        let (mut es, mut rs, mut ee, mut re) = (0.0, 0.0, 0.0, 0.0);
        let mut channels = 0;
        let mut counts: Vec<(EqReference, usize)> = Vec::new();
        for b in self.blind_bins() {
            let Some(r) = self.eq_reference(b) else {
                continue;
            };
            let (e1, r1) = self.equalised_with(b, r, None, range, true).evm_sums(range);
            let (e2, r2) = self
                .equalised_with(b, r, Some(EQ_HALF), None, pilot_channel)
                .evm_sums(range);
            if r1 > 0.0 && r2 > 0.0 {
                es += e1;
                rs += r1;
                ee += e2;
                re += r2;
                channels += 1;
                match counts.iter_mut().find(|c| c.0 == r) {
                    Some(c) => c.1 += 1,
                    None => counts.push((r, 1)),
                }
            }
        }
        let reference = counts.iter().max_by_key(|c| c.1)?.0;
        (channels > 0).then(|| EvmReport {
            static_db: 10.0 * (es / rs).max(1e-30).log10(),
            equalised_db: 10.0 * (ee / re).max(1e-30).log10(),
            channels,
            reference,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qam_decisions_are_the_nearest_grid_points() {
        let s = 10f64.sqrt();
        let d = EqReference::Qam16.decide(C64::new(0.2, -1.4));
        assert!((d - C64::new(1.0 / s, -3.0 / s)).norm() < 1e-12, "{d}");
        let d = EqReference::Qam16.decide(C64::new(-0.01, 0.6));
        assert!((d - C64::new(-1.0 / s, 1.0 / s)).norm() < 1e-12, "{d}");
        let s = 42f64.sqrt();
        let d = EqReference::Qam64.decide(C64::new(5.2 / s, -9.0 / s));
        assert!((d - C64::new(5.0 / s, -7.0 / s)).norm() < 1e-12, "{d}");
        let d = EqReference::Psk8.decide(C64::from_polar(1.0, 0.7));
        assert!((d.arg() - PI / 4.0).abs() < 1e-12);
    }

    /// A 16-QAM sequence through a slowly fading, rotating gain: the running gain removes
    /// it (EVM near the noise), the fixed gain does not.
    #[test]
    fn running_gain_follows_fading() {
        let mut rng = sa_gen::Rng::new(5);
        let n = 600;
        let s = 10f64.sqrt();
        let v: Vec<C64> = (0..n)
            .map(|k| {
                let r = rng.next_u64();
                let lv = |x: u64| (2.0 * (x % 4) as f64 - 3.0) / s;
                let x = C64::new(lv(r), lv(r >> 8));
                let t = k as f64 / n as f64;
                let g = C64::from_polar(1.0 + 0.5 * (TAU * 1.5 * t).sin(), 0.8 * TAU * t);
                x * g
            })
            .collect();
        let used = vec![true; n];
        let q = equalise(0, &v, used.clone(), EqReference::Qam16, Some(EQ_HALF));
        let evm = q.evm_db(None).unwrap();
        // Noise-free: what is left is the curvature of the gain over ±EQ_HALF symbols.
        assert!(evm < -35.0, "running {evm}");
        let q = equalise(0, &v, used, EqReference::Qam16, None);
        let fixed = q.evm_db(None).unwrap();
        assert!(fixed > evm + 20.0, "fixed {fixed}, running {evm}");
    }

    /// A π/2 slip of the starting gains (harmless for a 4-fold constellation) does not mix
    /// two orientations in the decision-directed average: every symbol stays on the grid.
    #[test]
    fn a_slip_of_the_start_does_not_mix_quadrants() {
        let mut rng = sa_gen::Rng::new(9);
        let n = 400;
        let s = 10f64.sqrt();
        let g0 = C64::from_polar(1.3, 0.4);
        let v: Vec<C64> = (0..n)
            .map(|_| {
                let r = rng.next_u64();
                let lv = |x: u64| (2.0 * (x % 4) as f64 - 3.0) / s;
                C64::new(lv(r), lv(r >> 8)) * g0
            })
            .collect();
        let used = vec![true; n];
        // The start: the true gain, a quarter turn off from symbol 200 on.
        let mut g: Vec<C64> = (0..n)
            .map(|k| if k < 200 { g0 } else { g0 * C64::new(0.0, 1.0) })
            .collect();
        dd_passes(&v, &used, EqReference::Qam16, Some(EQ_HALF), &mut g);
        let worst = (0..n)
            .map(|k| {
                let y = v[k] / g[k];
                (y - EqReference::Qam16.decide(y)).norm()
            })
            .fold(0.0f64, f64::max);
        assert!(worst < 1e-6, "worst error {worst}");
    }
}
