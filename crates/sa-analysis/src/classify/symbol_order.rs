//! K-4: the order of a serial-tone signal's data, measured on its symbols.
//!
//! The X² / X⁴ line of a serial-tone modem with periodic symbols (a sync and probes repeated
//! every frame, [`super::rules::periodic_symbols`]) only says that the data have a higher
//! order than the line's. The order itself is measured here: the record is demodulated at the
//! measured Br and carrier through the blind equalizer of PhasePlane (CMA → decision-directed
//! LMS, [`crate::phaseplane::equalizer`]; P-46) with an 8-PSK decision grid (BPSK, QPSK and
//! 8-PSK points all lie on it), the positions of the frame that repeat (folded at the frame
//! comb's period) are dropped, and on the rest the normalised moments
//! `r_M = |E[s^M]| / E[|s|^M]` of the unit symbols `s/|s|` are taken for `M` = 2, 4, 8: an
//! M-PSK makes `s^M` constant (`r_M` → 1, less under noise), every lower power of it averages out (`r_{M/2}` → 0). The
//! order is the smallest `M` whose moment stands out ([`ORDER_MIN`]); the reading is *clear*
//! when that moment is large ([`ORDER_CLEAR`]) and every lower one small beside it
//! ([`ORDER_LOWER_MAX`]). A 16-PSK or a QAM gives no clear order (inconclusive).
//!
//! The same run also correlates the output with the built-in STANAG 4285 probe
//! ([`EqTraining::S4285`], P-57): hits on most frames name the waveform.
//!
//! Cost: at most [`MAX_WINDOWS`] windows of [`ORDER_SKIP`] + [`ORDER_SYMBOLS`] symbols are
//! demodulated (2.1 s each at 2400 Bd; about 40 ms each in a release build).

use sa_core::{Complex32, Selection, Signal};
use sa_dsp::progress::Progress;
use serde::Serialize;

use crate::ops::OpError;
use crate::phaseplane::{
    self, ConstellationKind, DemodParams, EqParams, EqTraining, OffsetMode, PllSpeed,
};

/// Symbols at the start left to the equalizer and the loops to converge.
pub const ORDER_SKIP: usize = 1024;
/// Symbols measured after [`ORDER_SKIP`].
pub const ORDER_SYMBOLS: usize = 4096;
/// Symbols per block of the moment estimate (the carrier loop's slips and a residual offset
/// do not decorrelate a block).
pub const ORDER_BLOCK: usize = 128;
/// Fewest frames for the fold (else no position is dropped).
pub const FOLD_MIN_FRAMES: usize = 6;
/// A frame position whose symbols repeat from frame to frame with this coherence or more is
/// periodic (sync / probe) and dropped: `|Σ s_f·s*_{f−1}| / Σ|s_f·s_{f−1}|` over the frames;
/// random data reads about `1/√frames` (0.25 with 16 frames; above 0.6 with probability
/// `e^{−0.36·frames}`).
pub const COHERENT_MIN: f64 = 0.6;
/// The order is the smallest `M` with `r_M` at least this.
pub const ORDER_MIN: f64 = 0.2;
/// A clear order: `r_M` at least this…
pub const ORDER_CLEAR: f64 = 0.3;
/// …and every lower order's moment at most this share of it.
pub const ORDER_LOWER_MAX: f64 = 0.4;
/// Symbols below this share of the median magnitude (gaps between transmissions, deep fades)
/// are left out.
pub const GATE: f32 = 0.25;
/// The STANAG 4285 probe names the waveform when found on at least this share of the frames
/// demodulated (256 symbols each).
pub const S4285_HIT_SHARE: f64 = 0.5;
/// Orders whose moments are measured.
pub const ORDERS: [u32; 3] = [2, 4, 8];

/// One normalised moment ([`SymbolOrder::moments`]).
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Moment {
    /// Power M.
    pub m: u32,
    /// `|E[s^M]| / E[|s|^M]`, 0…1.
    pub r: f64,
}

/// The moments of a set of symbols and the order they give ([`order_of`]).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct OrderReading {
    /// Symbols the moments were taken on (periodic positions and gaps left out).
    pub symbols: usize,
    /// Frame period of the fold, symbols (`None`: no fold).
    pub frame_symbols: Option<usize>,
    /// Frame positions dropped as periodic.
    pub periodic_positions: usize,
    /// `r_M` for M = 2, 4, 8.
    pub moments: Vec<Moment>,
    /// The smallest order whose moment stands out ([`ORDER_MIN`]).
    pub order: Option<u32>,
    /// That order is clear ([`ORDER_CLEAR`], [`ORDER_LOWER_MAX`]).
    pub clear: bool,
}

impl OrderReading {
    /// `r_M` of order `m` (0 when not measured).
    pub fn r(&self, m: u32) -> f64 {
        self.moments.iter().find(|x| x.m == m).map_or(0.0, |x| x.r)
    }

    /// The order when clear.
    pub fn clear_order(&self) -> Option<u32> {
        self.order.filter(|_| self.clear)
    }
}

/// What the symbol measurement found ([`super::Tools::symbols`]).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SymbolOrder {
    /// The moments and the order of the window used (the clearest, [`measure`]).
    pub reading: OrderReading,
    /// Br used, Bd.
    pub br: f64,
    /// Carrier used, Hz.
    pub carrier: f64,
    /// Demodulator MER (dB) on the 8-PSK grid, window used.
    pub mer_db: f64,
    /// Final carrier of the demodulator, Hz, window used.
    pub final_carrier_hz: f64,
    /// The window used, s from the start of the fragment.
    pub window_s: (f64, f64),
    /// Windows demodulated.
    pub windows: usize,
    /// STANAG 4285 probe hits and the frames demodulated, all windows.
    pub s4285_hits: (usize, usize),
    /// The STANAG 4285 probe was found on most frames ([`S4285_HIT_SHARE`]).
    pub s4285: bool,
}

/// Most windows [`measure`] demodulates.
pub const MAX_WINDOWS: usize = 8;

/// Demodulate up to [`MAX_WINDOWS`] windows of [`ORDER_SKIP`] + [`ORDER_SYMBOLS`] symbols spread
/// over `frag` at `br` / `carrier` through the blind equalizer and measure the order of the
/// data on each (module docs); the window whose strongest moment is the largest is reported
/// (an HF record's quality changes with the fading: off-air STANAG 4285 reads 3–13 dB MER in
/// windows a few seconds apart). `frame_symbols`: the frame comb's period in symbols, for the
/// fold.
pub fn measure(
    frag: &Signal,
    br: f64,
    carrier: f64,
    frame_symbols: Option<f64>,
    progress: Progress<'_>,
) -> Result<SymbolOrder, OpError> {
    let sr = frag.info.sample_rate;
    if !(br.is_finite() && br > 0.0 && carrier.is_finite()) {
        return Err(OpError::Invalid("no Br / carrier to demodulate at".into()));
    }
    let want = ORDER_SKIP + ORDER_SYMBOLS;
    let n = (((want as f64 + 32.0) / br * sr).ceil() as usize).min(frag.info.len);
    let params = DemodParams {
        carrier,
        br,
        n_ary: 8,
        kind: ConstellationKind::Psk,
        rrc: Some(0.35),
        pll: PllSpeed::Medium,
        clock_recovery: true,
        offset: OffsetMode::Off,
        afc: true,
        max_symbols: want,
        trajectory_symbols: 0,
        eq: EqParams {
            enabled: true,
            training: EqTraining::S4285,
            ..EqParams::default()
        },
        ..DemodParams::default()
    };
    params.check(frag).map_err(OpError::Invalid)?;
    let frame = frame_symbols
        .filter(|p| p.is_finite() && *p >= 2.0 && *p < 1e6)
        .map(|p| p.round() as usize);
    let len = frag.info.len;
    let k = (len / n.max(1)).clamp(1, MAX_WINDOWS);
    let starts: Vec<usize> = (0..k)
        .map(|i| if k > 1 { i * (len - n) / (k - 1) } else { 0 })
        .collect();
    let mut best: Option<(f64, SymbolOrder)> = None;
    let (mut hits, mut frames) = (0usize, 0usize);
    for (i, &a) in starts.iter().enumerate() {
        let p0 = i as f32 / k as f32;
        let p1 = (i + 1) as f32 / k as f32;
        let sub = move |x: f32| progress(p0 + (p1 - p0) * x);
        let sel = Selection::default().with_time(a, a + n);
        let r = phaseplane::demodulate(frag, &sel, &params, &sub)?;
        let z: Vec<Complex32> = r.symbols.iter().skip(ORDER_SKIP).map(|s| s.z).collect();
        let reading = order_of(&z, frame);
        frames += r.symbols.len() / 256;
        hits +=
            r.eq.as_ref()
                .and_then(|e| e.probe.as_ref())
                .map_or(0, |p| p.hits);
        let strength = reading.moments.iter().map(|m| m.r).fold(0.0, f64::max);
        if best.as_ref().is_none_or(|b| strength > b.0) {
            best = Some((
                strength,
                SymbolOrder {
                    reading,
                    br,
                    carrier,
                    mer_db: r.stats.mer_db,
                    final_carrier_hz: r.stats.final_carrier_hz,
                    window_s: (a as f64 / sr, (a + n) as f64 / sr),
                    windows: k,
                    s4285_hits: (0, 0),
                    s4285: false,
                },
            ));
        }
    }
    let mut out = best
        .map(|b| b.1)
        .ok_or(OpError::Invalid("no window".into()))?;
    out.s4285_hits = (hits, frames);
    out.s4285 = frames >= 2 && hits as f64 >= S4285_HIT_SHARE * frames as f64;
    Ok(out)
}

/// The fold of [`order_of`] searches the frame period within this share of the nominal one
/// (at least ±2 symbols): the frame comb's spacing is measured to a fraction of a hertz.
pub const FOLD_SEARCH: f64 = 0.01;

/// The moments and the order of the symbols `z` (module docs): symbols under [`GATE`] × the
/// median magnitude left out, the frame positions that repeat dropped when `frame` (symbols,
/// searched ±[`FOLD_SEARCH`]) is given and at least [`FOLD_MIN_FRAMES`] frames are there.
pub fn order_of(z: &[Complex32], frame: Option<usize>) -> OrderReading {
    let mut mags: Vec<f32> = z
        .iter()
        .map(|v| v.norm())
        .filter(|m| m.is_finite())
        .collect();
    mags.sort_by(f32::total_cmp);
    let med = mags.get(mags.len() / 2).copied().unwrap_or(0.0);
    let on = |v: &Complex32| v.re.is_finite() && v.im.is_finite() && v.norm() >= GATE * med;
    // Fold: per frame position, the coherence of the symbol with the same position of the
    // previous frame (a slow carrier drift does not decorrelate neighbours).
    let periodic_of = |p: usize| -> Vec<bool> {
        (0..p)
            .map(|k| {
                let (mut num, mut den) = (Complex32::new(0.0, 0.0), 0.0f32);
                let mut i = k + p;
                while i < z.len() {
                    let (a, b) = (z[i], z[i - p]);
                    if on(&a) && on(&b) {
                        let d = a * b.conj();
                        num += d;
                        den += d.norm();
                    }
                    i += p;
                }
                den > 0.0 && f64::from(num.norm() / den) >= COHERENT_MIN
            })
            .collect()
    };
    let mut fold: Option<(usize, Vec<bool>)> = None;
    if let Some(p0) = frame {
        let w = ((FOLD_SEARCH * p0 as f64).round() as usize).max(2);
        for p in p0.saturating_sub(w).max(2)..=p0 + w {
            if z.len() / p < FOLD_MIN_FRAMES {
                continue;
            }
            let v = periodic_of(p);
            let c = v.iter().filter(|&&x| x).count();
            let better = fold.as_ref().is_none_or(|(q, f)| {
                let cf = f.iter().filter(|&&x| x).count();
                c > cf || (c == cf && p.abs_diff(p0) < q.abs_diff(p0))
            });
            if c > 0 && better {
                fold = Some((p, v));
            }
        }
    }
    let frame = fold.as_ref().map(|f| f.0);
    let periodic = fold.map_or_else(Vec::new, |f| f.1);
    let data: Vec<Complex32> = z
        .iter()
        .enumerate()
        .filter(|(i, v)| on(v) && frame.is_none_or(|p| !periodic[i % p]))
        .map(|(_, v)| *v)
        .collect();
    let moments: Vec<Moment> = ORDERS
        .iter()
        .map(|&m| Moment {
            m,
            r: moment(&data, m),
        })
        .collect();
    let r = |m: u32| moments.iter().find(|x| x.m == m).map_or(0.0, |x| x.r);
    let order = ORDERS.iter().copied().find(|&m| r(m) >= ORDER_MIN);
    let clear = order.is_some_and(|m| {
        r(m) >= ORDER_CLEAR
            && ORDERS
                .iter()
                .filter(|&&l| l < m)
                .all(|&l| r(l) <= ORDER_LOWER_MAX * r(m))
    });
    OrderReading {
        symbols: data.len(),
        frame_symbols: frame,
        periodic_positions: periodic.iter().filter(|&&p| p).count(),
        moments,
        order,
        clear,
    }
}

/// `|E[u^M]|` of the unit symbols `u = s/|s|` (the moment `|E[s^M]| / E[|s|^M]` with every
/// symbol weighted alike: the 8th power of a Gaussian noise's magnitude is so heavy-tailed
/// that a few noise symbols would dominate the amplitude-weighted one) over blocks of
/// [`ORDER_BLOCK`] symbols, without the noise bias of the block sums:
/// `√(Σ_b max(0, |Σ u^M|² − B_b) / Σ_b B_b²)` (the squared block sum's expectation is the
/// squared mean plus `B_b`, the block's length).
fn moment(z: &[Complex32], m: u32) -> f64 {
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for b in z.chunks(ORDER_BLOCK) {
        if b.len() < ORDER_BLOCK / 2 {
            continue;
        }
        let mut s = sa_dsp::fir::C64::new(0.0, 0.0);
        let mut k = 0.0f64;
        for v in b {
            let v = sa_dsp::fir::C64::new(f64::from(v.re), f64::from(v.im));
            let a = v.norm();
            if a > 0.0 && a.is_finite() {
                s += (v / a).powu(m);
                k += 1.0;
            }
        }
        num += (s.norm_sqr() - k).max(0.0);
        den += k * k;
    }
    if den > 0.0 {
        (num / den).sqrt().min(1.0)
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// M-PSK symbols with a Gaussian noise of `sigma` per component and an optional periodic
    /// part: the first `sync` of every `frame` symbols repeat (BPSK) from frame to frame.
    fn symbols(
        m: u32,
        n: usize,
        sigma: f64,
        frame: usize,
        sync: usize,
        seed: u64,
    ) -> Vec<Complex32> {
        let mut s = seed.max(1);
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        let sync_syms: Vec<f64> = (0..sync)
            .map(|_| {
                if next() < 0.5 {
                    0.0
                } else {
                    std::f64::consts::PI
                }
            })
            .collect();
        let mut gauss = || {
            let (u, v) = (next().max(1e-12), next());
            (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
        };
        (0..n)
            .map(|i| {
                let k = i % frame;
                let ph = if k < sync {
                    sync_syms[k]
                } else {
                    let d = (gauss().abs() * 1e6) as u64 % u64::from(m);
                    std::f64::consts::TAU * d as f64 / f64::from(m) + std::f64::consts::PI / 8.0
                };
                // A slow carrier rotation the loop left (0.001 rad per symbol).
                let ph = ph + 0.001 * i as f64;
                Complex32::new(
                    (ph.cos() + sigma * gauss()) as f32,
                    (ph.sin() + sigma * gauss()) as f32,
                )
            })
            .collect()
    }

    #[test]
    fn order_of_clean_and_noisy_psk() {
        for (m, sigma) in [(2, 0.1), (4, 0.1), (8, 0.1), (2, 0.3), (4, 0.25), (8, 0.15)] {
            let z = symbols(m, 6144, sigma, 256, 0, 7 + u64::from(m));
            let r = order_of(&z, None);
            assert_eq!(r.clear_order(), Some(m), "M {m} σ {sigma}: {r:?}");
        }
    }

    #[test]
    fn periodic_sync_is_folded_out() {
        // QPSK data with an 80-symbol BPSK sync per 256: without the fold the sync's
        // r₂ ≈ 0.3 would make the order 2; with it the order is 4.
        let z = symbols(4, 6144, 0.1, 256, 80, 3);
        let r = order_of(&z, Some(256));
        assert_eq!(r.periodic_positions, 80, "{r:?}");
        assert_eq!(r.clear_order(), Some(4), "{r:?}");
        let r = order_of(&z, None);
        assert_ne!(r.clear_order(), Some(4), "no fold: {r:?}");
        // 8-PSK data, same sync.
        let z = symbols(8, 6144, 0.1, 256, 80, 4);
        let r = order_of(&z, Some(256));
        assert_eq!(r.clear_order(), Some(8), "{r:?}");
    }

    #[test]
    fn sixteen_psk_and_noise_have_no_clear_order() {
        let z = symbols(16, 6144, 0.05, 256, 0, 5);
        let r = order_of(&z, None);
        assert_eq!(r.clear_order(), None, "16-PSK: {r:?}");
        let z = symbols(2, 6144, 30.0, 256, 0, 6);
        let r = order_of(&z, None);
        assert_eq!(r.order, None, "noise: {r:?}");
        assert_eq!(order_of(&[], Some(256)).order, None);
    }
}
