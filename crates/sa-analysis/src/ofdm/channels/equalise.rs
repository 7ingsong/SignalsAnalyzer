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
//!    of `y_k = v_k/g_k`, then `g_k ← g_k · Σ y_j·d*_j / Σ |d_j|²` over ±[`EQ_HALF`] symbols,
//!    symbol k itself left out (the EVM is not flattered by its own value); relative to each
//!    symbol's own gain, so a π/2 slip of the blind start (harmless for a 4-fold
//!    constellation) does not mix two orientations in one average.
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

use std::f64::consts::{FRAC_1_SQRT_2, PI, TAU};

use sa_core::Complex32;
use sa_dsp::fir::C64;
use serde::Serialize;

use super::{ChannelAnalysis, ChannelMod, FormationModel, c64};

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
    // Decision-directed passes.
    for _ in 0..3 {
        let mut num = vec![zero; n];
        let mut den = vec![zero; n];
        for k in 0..n {
            if used[k] && g[k].norm() > 0.0 {
                let d = reference.decide(v[k] / g[k]);
                num[k] = v[k] * d.conj();
                den[k] = C64::new(d.norm_sqr(), 0.0);
            }
        }
        match half {
            Some(h) => {
                let (sn, sd) = (window_sums(&num, h), window_sums(&den, h));
                for k in 0..n {
                    let d = sd[k].re - den[k].re;
                    if d > 0.0 {
                        g[k] = (sn[k] - num[k]) / d;
                    }
                }
            }
            None => {
                let (sn, sd): (C64, f64) = (num.iter().sum(), den.iter().map(|d| d.re).sum());
                if sd > 0.0 {
                    g.iter_mut().for_each(|x| *x = sn / sd);
                }
            }
        }
    }
    g
}

/// Equalise `v` with the gains of `half` (see [`gains`]).
fn equalise(
    bin: i64,
    v: &[C64],
    used: Vec<bool>,
    reference: EqReference,
    half: Option<usize>,
) -> EqualisedChannel {
    let g = gains(v, &used, reference, half);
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

/// What every channel of one equalisation shares: the dominant modulation, the QAM order
/// (found when first needed) and, without a pilot track, the blind phase track.
struct EqCtx {
    dominant: Option<ChannelMod>,
    qam: Option<EqReference>,
    /// Reference of the unidentified channels without a dominant modulation: from the blind
    /// M (2: BPSK; 4: QPSK, 16- or 64-QAM by fit; 8: 8-PSK); found when first needed.
    fallback: Option<Option<EqReference>>,
    /// (M, reference bin, common phase per symbol, slope per bin per symbol), rad.
    blind: Option<(u32, f64, Vec<f64>, Vec<f64>)>,
}

impl ChannelAnalysis {
    fn eq_ctx(&self) -> EqCtx {
        EqCtx {
            // (An unidentified majority is no dominant modulation.)
            dominant: self
                .dominant_modulation()
                .filter(|m| *m != ChannelMod::Unknown),
            qam: None,
            fallback: None,
            blind: if self.track.is_none() {
                self.blind_track()
            } else {
                None
            },
        }
    }

    /// Values of bin `b` as the equaliser sees them (see the module docs) and which of them
    /// are data (`pilot`: a fixed pilot, all its values used). `plain`: the values of the
    /// absolute constellation ([`ChannelAnalysis::constellation`]: model B's turn removed,
    /// no tracking) for the static EVM.
    fn eq_input(&self, ctx: &EqCtx, b: i64, pilot: bool, plain: bool) -> (Vec<C64>, Vec<bool>) {
        let v: Vec<C64> = if plain {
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
                    let kk = k as f64 + self.first_symbol as f64;
                    self.value(k, b).map(c64).unwrap_or_default() * C64::from_polar(1.0, -turn * kk)
                })
                .collect()
        } else if self.track.is_some() {
            (0..self.nsym)
                .map(|k| self.tracked_value(k, b).map(c64).unwrap_or_default())
                .collect()
        } else {
            let turn = self.known_turn(b);
            (0..self.nsym)
                .map(|k| {
                    let blind = ctx
                        .blind
                        .as_ref()
                        .map_or(0.0, |(_, bc, pa, ps)| pa[k] + ps[k] * (b as f64 - bc));
                    self.value(k, b).map(c64).unwrap_or_default()
                        * C64::from_polar(1.0, -turn * k as f64 - blind)
                })
                .collect()
        };
        let used = (0..self.nsym)
            .map(|k| v[k].norm() > 0.0 && (pilot || !self.not_data(k, b)))
            .collect();
        (v, used)
    }

    /// Reference constellation of bin `b`; `None` for an unidentified channel of a record
    /// without a dominant modulation, or a DC carrier.
    fn eq_reference_with(&self, b: i64, ctx: &mut EqCtx) -> Option<EqReference> {
        if self.pilots.iter().any(|p| p.bin == b) {
            return Some(EqReference::Pilot);
        }
        let own = self
            .modulation
            .iter()
            .find(|c| c.bin == b)
            .map(|c| c.modulation);
        let m = match (own, ctx.dominant) {
            (Some(ChannelMod::Unknown) | None, Some(d)) => d,
            (Some(ChannelMod::Unknown) | None, None) => {
                if ctx.fallback.is_none() {
                    let f = match self.blind_m() {
                        Some(2) => Some(EqReference::Bpsk),
                        Some(4) => Some(self.square_reference_with(ctx, true)),
                        Some(8) => Some(EqReference::Psk8),
                        _ => None,
                    };
                    ctx.fallback = Some(f);
                }
                return ctx.fallback.flatten();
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
            ChannelMod::Qam => match ctx.qam {
                Some(q) => q,
                None => {
                    let q = self.square_reference_with(ctx, false);
                    ctx.qam = Some(q);
                    q
                }
            },
            ChannelMod::Carrier | ChannelMod::Unknown => return None,
        })
    }

    /// Reference constellation of bin `b` for the Equalised display and the EVM.
    pub fn eq_reference(&self, b: i64) -> Option<EqReference> {
        self.eq_reference_with(b, &mut self.eq_ctx())
    }

    /// QAM order of the record: 16- or 64-QAM, whichever leaves the smaller decision error
    /// relative to its point spacing after equalisation, over (at most 16 of) the QAM
    /// channels and their first 1000 symbols.
    pub fn qam_reference(&self) -> EqReference {
        self.square_reference_with(&self.eq_ctx(), false)
    }

    /// 16- or 64-QAM (see [`ChannelAnalysis::qam_reference`]); with `qpsk` (an unidentified
    /// 4-fold constellation, over all data channels) QPSK first when its decision error is
    /// below 5 % of its spacing² (QPSK is a subset of 16-QAM, which would also fit it).
    fn square_reference_with(&self, ctx: &EqCtx, qpsk: bool) -> EqReference {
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
                        && ctx.dominant == Some(ChannelMod::Qam))
            })
            .take(16)
            .collect();
        let inputs: Vec<(i64, Vec<C64>, Vec<bool>)> = bins
            .iter()
            .map(|&b| {
                let (mut v, mut used) = self.eq_input(ctx, b, false, false);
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
        ctx: &EqCtx,
        b: i64,
        reference: EqReference,
        half: Option<usize>,
        range: Option<(usize, usize)>,
    ) -> EqualisedChannel {
        let pilot = reference == EqReference::Pilot;
        let (v, mut used) = self.eq_input(ctx, b, pilot, half.is_none());
        if half.is_none()
            && let Some((a, e)) = range
        {
            // One gain over the range only.
            for (k, u) in used.iter_mut().enumerate() {
                *u &= k >= a && k < e;
            }
        }
        equalise(b, &v, used, reference, half)
    }

    /// O-42 bin `b` equalised with the running gain (see the module docs); `None` for a bin
    /// without values or without a reference constellation.
    pub fn equalised_channel(&self, b: i64) -> Option<EqualisedChannel> {
        self.value(0, b)?;
        let mut ctx = self.eq_ctx();
        let r = self.eq_reference_with(b, &mut ctx)?;
        Some(self.equalised_with(&ctx, b, r, Some(EQ_HALF), None))
    }

    /// O-42 Equalised constellation of bin `b` (every `each`-th symbol from `start_plus`,
    /// symbols `range`, as [`ChannelAnalysis::constellation`]); without a reference
    /// constellation the plain absolute constellation.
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
        (a.min(n)..e.min(n))
            .filter(|k| k % each == start_plus % each)
            .map(|k| Complex32::new(q.points[k].re as f32, q.points[k].im as f32))
            .collect()
    }

    /// EVM of bin `b` over symbols `range` (`None`: all), dB: with the running gain
    /// (`equalised`) or one gain over the range (the plain absolute constellation's best
    /// fixed rotation and scale). `None` without data values or reference.
    pub fn channel_evm(
        &self,
        b: i64,
        equalised: bool,
        range: Option<(usize, usize)>,
    ) -> Option<f64> {
        self.value(0, b)?;
        let mut ctx = self.eq_ctx();
        let r = self.eq_reference_with(b, &mut ctx)?;
        let half = equalised.then_some(EQ_HALF);
        self.equalised_with(&ctx, b, r, half, range).evm_db(range)
    }

    /// O-42 EVM of the data channels (pilots and the DC carrier left out) over symbols
    /// `range`, pooled (`Σ` errors / `Σ` reference powers): static and equalised. `None`
    /// without a data channel with a reference constellation.
    pub fn evm_report(&self, range: Option<(usize, usize)>) -> Option<EvmReport> {
        let mut ctx = self.eq_ctx();
        let (mut es, mut rs, mut ee, mut re) = (0.0, 0.0, 0.0, 0.0);
        let mut channels = 0;
        let mut counts: Vec<(EqReference, usize)> = Vec::new();
        for b in self.blind_bins() {
            let Some(r) = self.eq_reference_with(b, &mut ctx) else {
                continue;
            };
            let (e1, r1) = self.equalised_with(&ctx, b, r, None, range).evm_sums(range);
            let (e2, r2) = self
                .equalised_with(&ctx, b, r, Some(EQ_HALF), None)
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
}
