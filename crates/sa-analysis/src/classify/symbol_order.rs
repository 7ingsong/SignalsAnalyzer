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
//! M-PSK makes `s^M` constant (`r_M` → 1, less under noise), every lower power of it averages
//! out (`r_{M/2}` → 0). The order is the smallest `M` whose moment stands out
//! ([`ORDER_MIN`]); the reading is *clear* when that moment is above what any QAM / APSK gives
//! ([`order_clear`]), every lower one is small beside it ([`ORDER_LOWER_MAX`]) and the symbols
//! keep a constant modulus ([`RADIAL_KURTOSIS_MIN`]). A QAM is not phase-only: its unit symbols still
//! have moments (noiseless 16-QAM r₄ 0.36, 32-QAM 0.14, 64-QAM 0.20, 16-APSK r₄ = r₈ 0.25),
//! below the clear bounds, and its rings spread `|s|` far beyond what the noise does — such
//! data read "QAM-like" ([`OrderReading::qam_like`]) and give no PSK order. A 16-PSK gives no
//! clear order either (inconclusive).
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
/// A clear order M = 2 or 4: `r_M` at least this, above the QAM / APSK ceiling (noiseless
/// 16-QAM r₄ 0.36; a QPSK reads 0.98 clean, 0.81 at 10 dB)…
pub const ORDER_CLEAR_LOW: f64 = 0.5;
/// …M = 8: `r₈` at least this (16-APSK 0.25, 16-QAM 0.08; an 8-PSK reads 0.46 at 15 dB,
/// off-air STANAG 4285 0.41–0.85)…
pub const ORDER_CLEAR_8: f64 = 0.35;
/// …and every lower order's moment at most this share of it.
pub const ORDER_LOWER_MAX: f64 = 0.4;
/// The symbols keep a constant modulus unless the kurtosis of `|s|` about its local mean
/// (over ±[`RADIAL_SPAN`] symbols, which a fading moves; [`OrderReading::radial_kurtosis`]) is
/// below this: a PSK's modulus is spread by the noise alone, a Gaussian-like spread (3, its
/// estimate on 4000 symbols ±0.1); the rings of a QAM / APSK make it two- or many-valued
/// (noiseless 16-QAM 2.0, 16-APSK 2.4; the noise pulls them towards 3). A tangential-against-
/// radial spread test does not tell 16-QAM from a noisy QPSK: both spreads are 0.11.
pub const RADIAL_KURTOSIS_MIN: f64 = 2.5;
/// Half span of the local mean of `|s|` for [`RADIAL_KURTOSIS_MIN`], symbols.
pub const RADIAL_SPAN: usize = 32;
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
    /// That order is clear ([`order_clear`], [`ORDER_LOWER_MAX`], [`RADIAL_KURTOSIS_MIN`]).
    pub clear: bool,
    /// Kurtosis of the symbols' modulus about its local mean ([`RADIAL_KURTOSIS_MIN`]).
    pub radial_kurtosis: f64,
    /// The modulus is not constant (rings): a QAM / APSK, no PSK order.
    pub qam_like: bool,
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
    /// Start of the window used, s from the start of the fragment.
    pub window_start_s: f64,
    /// End of the window used, s.
    pub window_end_s: f64,
    /// Windows demodulated.
    pub windows: usize,
    /// STANAG 4285 probe hits, all windows.
    pub s4285_hits: usize,
    /// Frames (256 symbols) demodulated, all windows.
    pub s4285_frames: usize,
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
                    window_start_s: a as f64 / sr,
                    window_end_s: (a + n) as f64 / sr,
                    windows: k,
                    s4285_hits: 0,
                    s4285_frames: 0,
                    s4285: false,
                },
            ));
        }
    }
    let mut out = best
        .map(|b| b.1)
        .ok_or(OpError::Invalid("no window".into()))?;
    out.s4285_hits = hits;
    out.s4285_frames = frames;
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
    let radial_kurtosis = radial_kurtosis(&data);
    let qam_like = radial_kurtosis < RADIAL_KURTOSIS_MIN;
    let clear = !qam_like
        && order.is_some_and(|m| {
            r(m) >= order_clear(m)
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
        radial_kurtosis,
        qam_like,
    }
}

/// The smallest `r_M` of a clear order M ([`ORDER_CLEAR_LOW`], [`ORDER_CLEAR_8`]).
pub fn order_clear(m: u32) -> f64 {
    if m >= 8 {
        ORDER_CLEAR_8
    } else {
        ORDER_CLEAR_LOW
    }
}

/// [`OrderReading::radial_kurtosis`]: the kurtosis `E[x⁴]/E[x²]²` of `x = |s|/ā − 1`, `ā` the
/// mean `|s|` over ±[`RADIAL_SPAN`] symbols (a fading moves it). 3 without symbols or spread.
fn radial_kurtosis(z: &[Complex32]) -> f64 {
    let n = z.len();
    let a: Vec<f64> = z.iter().map(|v| f64::from(v.norm())).collect();
    let mut pre = Vec::with_capacity(n + 1);
    pre.push(0.0f64);
    for &v in &a {
        pre.push(pre[pre.len() - 1] + v);
    }
    let (mut m2, mut m4, mut k) = (0.0f64, 0.0f64, 0usize);
    for (i, &ai) in a.iter().enumerate() {
        let (lo, hi) = (i.saturating_sub(RADIAL_SPAN), (i + RADIAL_SPAN + 1).min(n));
        let mean = (pre[hi] - pre[lo]) / (hi - lo) as f64;
        if mean <= 0.0 || !ai.is_finite() {
            continue;
        }
        let x = ai / mean - 1.0;
        m2 += x * x;
        m4 += x.powi(4);
        k += 1;
    }
    if k == 0 || m2 <= 0.0 {
        return 3.0;
    }
    let (m2, m4) = (m2 / k as f64, m4 / k as f64);
    m4 / (m2 * m2)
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
        let pts: Vec<(f64, f64)> = (0..m)
            .map(|d| {
                let ph = std::f64::consts::TAU * f64::from(d) / f64::from(m)
                    + std::f64::consts::PI / 8.0;
                (ph.cos(), ph.sin())
            })
            .collect();
        framed(&pts, n, sigma, frame, sync, seed)
    }

    /// Data drawn from the points `pts` (scaled to unit mean power) with a Gaussian noise of
    /// `sigma` per component and a periodic part: the first `sync` of every `frame` symbols
    /// repeat (BPSK) from frame to frame; a slow carrier rotation (0.001 rad per symbol).
    fn framed(
        pts: &[(f64, f64)],
        n: usize,
        sigma: f64,
        frame: usize,
        sync: usize,
        seed: u64,
    ) -> Vec<Complex32> {
        let p = (pts.iter().map(|(x, y)| x * x + y * y).sum::<f64>() / pts.len() as f64).sqrt();
        let mut s = seed.max(1);
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        let sync_syms: Vec<(f64, f64)> = (0..sync)
            .map(|_| {
                if next() < 0.5 {
                    (1.0, 0.0)
                } else {
                    (-1.0, 0.0)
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
                let (x, y) = if k < sync {
                    sync_syms[k]
                } else {
                    let d = (gauss().abs() * 1e6) as usize % pts.len();
                    (pts[d].0 / p, pts[d].1 / p)
                };
                let (c, sn) = ((0.001 * i as f64).cos(), (0.001 * i as f64).sin());
                Complex32::new(
                    (x * c - y * sn + sigma * gauss()) as f32,
                    (x * sn + y * c + sigma * gauss()) as f32,
                )
            })
            .collect()
    }

    /// Square QAM of `side`² points, cross 32-QAM, 16-APSK (4 + 12, ring ratio 2.57).
    fn qam(side: i32) -> Vec<(f64, f64)> {
        let mut v = Vec::new();
        for i in 0..side {
            for q in 0..side {
                v.push((f64::from(2 * i - side + 1), f64::from(2 * q - side + 1)));
            }
        }
        v
    }

    fn qam32() -> Vec<(f64, f64)> {
        qam(6)
            .into_iter()
            .filter(|(x, y)| !(x.abs() == 5.0 && y.abs() == 5.0))
            .collect()
    }

    fn apsk16() -> Vec<(f64, f64)> {
        let mut v: Vec<(f64, f64)> = (0..4)
            .map(|k| {
                let a = std::f64::consts::FRAC_PI_4 + std::f64::consts::FRAC_PI_2 * f64::from(k);
                (a.cos(), a.sin())
            })
            .collect();
        v.extend((0..12).map(|k| {
            let a = std::f64::consts::PI / 12.0 + std::f64::consts::PI / 6.0 * f64::from(k);
            (2.57 * a.cos(), 2.57 * a.sin())
        }));
        v
    }

    /// The reviewer's case: QAM / APSK data under a BPSK sync never gives a clear PSK order
    /// (16-QAM's unit symbols have r₄ 0.36), and its rings read QAM-like.
    #[test]
    fn qam_and_apsk_under_a_sync_have_no_clear_psk_order() {
        for (what, pts) in [
            ("16-QAM", qam(4)),
            ("32-QAM", qam32()),
            ("64-QAM", qam(8)),
            ("16-APSK", apsk16()),
        ] {
            for sigma in [0.0, 0.03, 0.1] {
                let z = framed(&pts, 6144, sigma, 256, 80, 9);
                let r = order_of(&z, Some(256));
                assert_eq!(r.clear_order(), None, "{what} σ {sigma}: {r:?}");
                assert!(r.qam_like, "{what} σ {sigma}: {r:?}");
            }
        }
        // PSK through the same noise keeps a constant modulus.
        for m in [4, 8] {
            for sigma in [0.03, 0.1, 0.2] {
                let r = order_of(&symbols(m, 6144, sigma, 256, 80, 10), Some(256));
                assert!(!r.qam_like, "PSK-{m} σ {sigma}: {r:?}");
            }
        }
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
