//! Find CT — the correlation ("magic") triangle of OFDM with a cyclic prefix (O-1…O-6).
//!
//! # The triangle
//! In every OFDM symbol the CP (`LG` samples) repeats the last `LG` samples of the useful part,
//! `LU` samples later. The CP correlation product `p[n] = z[n]·z*[n+LU]` therefore has a
//! non-zero mean `P·e^{jφ}` inside the CP and zero mean elsewhere. Folding `p` modulo `LS`
//! over `K` symbols (`F[θ] = Σₖ p[start + k·LS + θ]`) gives a rectangle of width `LG`; its
//! circular sliding sum over a window of `LG` samples,
//! `S[θ] = Σ_{i=θ−LG}^{θ−1} F[i]`, is the **triangle**: as a function of the FFT-window start
//! `θ` it rises from `θ₀` (start of the CP) to its apex at `θ₀ + LG` (start of the useful part)
//! and falls back over the next `LG` samples. The rising (left) side is where the FFT
//! window starts inside the CP: the "good" side of SA's yellow LU marker (O-4).
//!
//! **Am** (triangle confidence, always in `[0, 1]`, [`am_score`]): every symbol of the fold is
//! weighted by the inverse of its power. For the window of LG samples (sums `S_in` of the CP
//! products, `E_in` of the powers `(|z[n]|² + |z[n+LU]|²)/2`, `G_in` of `|z[n]|·|z[n+LU]|`)
//! and the rest of the symbol (`S_out`, `E_out`):
//! * `a = |S_in|/E_in` and `b = |S_out|/E_out` (≤ 1 by Cauchy–Schwarz), with their noise floor
//!   removed: `a ← √max(0, a² − c/N_in)` with `c = clamp(K/4, 1, 9)` (9 for the usual 40
//!   symbols), `b ← √max(0, b² − 4/N_out)` (`N` = samples summed: only significant coherence
//!   counts — Find CT maximizes over thousands of windows);
//! * base `= max(0, a − b)·(1 − b)`: 1 for a noiseless CP, ≈ `SNR/(1+SNR)` with noise, 0 for a
//!   tone or DC (`a ≈ b`), penalized when the correlation does not fall to the base outside
//!   the window (continuous-phase FSK). A single strong stationary carrier (≥ 10 % of the
//!   power, e.g. a CW tone in the band) is removed before the search
//!   ([`sa_dsp::detect::remove_carriers`]), since it would raise `b` for a real OFDM signal;
//!   several strong lines (integer-index FSK / MFSK tones) are left alone;
//! * magnitude consistency `m = G_in/E_in` (`a ≤ m ≤ 1`): a CP is an exact copy, so its
//!   coherence is lost only to noise, which also makes the magnitudes differ; with
//!   `c = clamp((m − a)/(½·(1 − a)), 0, 1)` the score is `base·(a + (1 − a)·c)` — a repeated
//!   phase with a different amplitude (half-sine keyed tones of a pseudo-OFDM, `m ≈ a`) is
//!   scaled down by up to `a`.
//!
//! LG < 2 is not searched. The phase-independent `|S|` makes the triangle independent of the
//! CP phase (polarity); the triangle map shows `Re(S·e^{−jφ})`, which is positive at the apex
//! (only positive triangles are drawn), and [`CtCandidate::positive`] tells whether the raw
//! (non-derotated) real triangle — what SA shows on a real record — would be positive.
//!
//! # 2-D search (O-1, O-2)
//! The search over (LS, LU) is pruned by LU first:
//! 1. `|ACF|` of the analytic signal (FFT, all samples of the selection) has its peak at the
//!    lag LU (the CP correlation summed over all symbols): the 24 strongest local maxima, and
//!    every other one within 25 % of the strongest (up to 64; a dense pilot comb puts many
//!    peaks above the CP's), in the
//!    LU range allowed by the Br range and `K ∈ [min_k, max_k]` are taken, the 24 strongest
//!    with their neighbours ±1 (the true LU is fractional when SR ≠ Fd); also the 12
//!    strongest of the ACF of the second half of the fragment (a strong preamble at the
//!    start can fill the list of the whole fragment).
//! 2. For every LU candidate, every integer LS in its range is evaluated exactly (fold +
//!    sliding sum, `O(K·LS)` per pair, rayon over LS) when the total cost stays within
//!    [`EXHAUSTIVE_BUDGET`] multiply-adds; otherwise (very long symbols, e.g. LS of tens of
//!    thousands of samples over a wide range) LS candidates come from the lines of the
//!    periodogram of `p` in `[MinBr, MaxBr]` (the CP rectangle repeats at Br), each
//!    evaluated exactly in a window around it.
//! 3. Local maxima of Am over LS for each LU, then non-maximum suppression of near
//!    duplicates (|ΔLS| ≤ 1 and |ΔLU| ≤ 1), sorted by Am.
//! 4. Refinement of the leading candidates (rayon, cancellable): the fractional LS within
//!    ±0.5 sample (`ls_frac`); the neighbouring LU ± 1 replaces LU when its Am is > 2 %
//!    better (the ACF peak of a fractional LU can sit on the wrong integer); Am is then
//!    scaled by the coherence of the CP rows across symbols, by a shape check at the golden
//!    lags 0.382·LU and 0.618·LU (a CP correlates only at LU, a periodic signal also there),
//!    by a decay penalty (coherence at the golden lags vs outside the CP at LU) and by the
//!    uniqueness of the CP window within the symbol (a static tone comb whose period divides
//!    LS shows the same window again).
//!
//! Complexity: ACF `O(N log N)`; evaluation `≈ 2 · K · Σ_LS LS` complex additions per LU
//! candidate (24…64 candidates) for the exhaustive case — e.g. Br 10…250 Bd at 8 kHz (LS
//! 32…800) with K = 40: ≈ 0.4 G additions, ≈ 0.1–0.3 s on Apple M-series (target O-1: 4–6 s).
//!
//! # Stepping and stability (O-5)
//! [`triangle_map`] evaluates the triangle for any start sample, symbol count and
//! (fractional) LS. [`stability`] checks the SA criterion: the apex must not move when the
//! start steps by whole symbols or when the number of symbols changes.

use rayon::prelude::*;
use sa_core::{Complex32, Samples};
use sa_dsp::fir::C64;
use sa_dsp::progress::{Progress, stage};
use serde::Serialize;

use super::{MAX_LS, Tracker, cp, wrap};
use crate::OpError;

/// Most multiply-adds of the exhaustive (LS, LU) evaluation before the periodogram pruning
/// is used.
pub const EXHAUSTIVE_BUDGET: f64 = 2.0e9;
/// Most symbols folded coherently at an integer LS by the coarse (LS, LU) search: at SR ≠ Fd
/// the integer LS drifts by up to ½ sample per symbol, so a longer fold smears the triangle
/// (a real 44.64 Bd modem at 6000 Hz, LS 134.398, LG 27: with 600 symbols the true pair fell
/// out of the candidate list). More symbols are scored as the mean Am of blocks of this many
/// symbols, and the refinement reaches the full count at the fractional LS step by step.
pub const COARSE_BLOCK_SYMBOLS: usize = super::DEFAULT_SYMBOLS;
/// LU candidates taken from the ACF.
const ACF_PEAKS: usize = 24;
/// Most ACF peaks taken (see `find_ct`).
const MAX_ACF_PEAKS: usize = 64;
/// Longest ACF input (samples).
const ACF_MAX_SAMPLES: usize = 1 << 22;

/// Parameters of [`find_ct`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, serde::Deserialize)]
pub struct CtParams {
    /// Lowest OFDM symbol rate, Bd (→ longest LS).
    pub min_br: f64,
    /// Highest OFDM symbol rate, Bd (→ shortest LS).
    pub max_br: f64,
    /// LS range in samples; overrides `min_br`/`max_br` when set (O-2).
    pub ls_range: Option<(usize, usize)>,
    /// Number of symbols summed (default 40, O-2).
    pub symbols: usize,
    /// First sample of the summed symbols (index into the prepared signal).
    pub start: usize,
    /// Smallest K = LG/LU considered.
    pub min_k: f64,
    /// Largest K considered.
    pub max_k: f64,
    /// Most candidates returned.
    pub max_results: usize,
}

impl Default for CtParams {
    fn default() -> Self {
        CtParams {
            min_br: 10.0,
            max_br: 250.0,
            ls_range: None,
            symbols: super::DEFAULT_SYMBOLS,
            start: 0,
            min_k: 1.0 / 64.0,
            max_k: 1.0,
            max_results: 20,
        }
    }
}

impl CtParams {
    /// `(LS_min, LS_max)` in samples at `sr`.
    pub fn ls_bounds(&self, sr: f64) -> Result<(usize, usize), String> {
        let (a, b) = match self.ls_range {
            Some((a, b)) => (a.min(b), a.max(b)),
            None => {
                if !(self.min_br > 0.0 && self.max_br > self.min_br) {
                    return Err("MinBr must be positive and below MaxBr".into());
                }
                (
                    (sr / self.max_br).floor() as usize,
                    (sr / self.min_br).ceil() as usize,
                )
            }
        };
        let a = a.max(6);
        let b = b.min(MAX_LS);
        if a >= b {
            return Err(format!(
                "empty LS range {a}…{b} samples (LS up to {MAX_LS} samples)"
            ));
        }
        Ok((a, b))
    }

    /// Fewer than the recommended 40 symbols (the field is shown in red, O-2).
    pub fn few_symbols(&self) -> bool {
        self.symbols < super::DEFAULT_SYMBOLS
    }
}

/// A Find CT candidate (one row of the results table, O-3).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, serde::Deserialize)]
pub struct CtCandidate {
    /// Triangle confidence Am (0…1, see the module docs).
    pub am: f64,
    /// Sample rate of the analysis, Hz.
    pub sr: f64,
    /// Useful length LU, samples.
    pub lu: usize,
    /// Guard interval LG, samples.
    pub lg: usize,
    /// Symbol length LS, samples.
    pub ls: usize,
    /// `Br = SR/LS`, Bd.
    pub br: f64,
    /// `Shift = SR/LU`, Hz.
    pub shift: f64,
    /// `K = LG/LU`.
    pub k: f64,
    /// Apex: start of the useful part, samples from the search start (mod LS).
    pub apex: f64,
    /// Phase of the CP correlation at the apex, rad.
    pub phase: f64,
    /// The raw real triangle (SA's polarity) is positive.
    pub positive: bool,
    /// Symbols summed.
    pub symbols: usize,
    /// LS (fractional) at which the final Am was evaluated, samples.
    #[serde(default)]
    pub ls_frac: f64,
}

/// Result of [`find_ct`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CtResult {
    /// Candidates, best Am first.
    pub candidates: Vec<CtCandidate>,
    /// Sample rate, Hz.
    pub sr: f64,
    /// LS range searched, samples.
    pub ls_range: (usize, usize),
    /// ACF peaks used as LU candidates `(lag, |ACF|)`.
    pub lu_peaks: Vec<(usize, f64)>,
    /// All (LS, LU) pairs were evaluated (otherwise LS came from the periodogram lines).
    pub exhaustive: bool,
    /// Number of (LS, LU) pairs evaluated.
    pub evaluated: usize,
    /// Warnings (few symbols, short fragment).
    pub warnings: Vec<String>,
}

/// Result of one exact evaluation.
#[derive(Debug, Clone, Copy)]
struct Eval {
    am: f64,
    apex: usize,
    s: C64,
}

/// Triangle of a fold profile and its confidence.
#[derive(Debug, Clone)]
pub(crate) struct TriScore {
    /// Circular sliding sums `S[j] = Σ f[j−w .. j−1]` (FFT start `j`).
    pub s: Vec<C64>,
    /// Bin of the best confidence.
    pub apex: usize,
    /// Confidence Am of the apex (see [`am_score`]).
    pub am: f64,
}

/// Am of a window position (see the module docs). `s`, `e`, `g`: sums over the window of
/// the CP products, of the powers `(|z[n]|² + |z[n+LU]|²)/2` and of `|z[n]|·|z[n+LU]|`;
/// `*_out`: the same over the rest of the symbol; `n`: the numbers of samples summed in and
/// out of the window and the number of symbols K.
///
/// * `a = S_in/E_in` (`|a| ≤ 1`), `b = S_out/E_out`, with their noise floor removed
///   (`c/N` for `a` with `c = clamp(K/4, 1, 9)`, `4/N` for `b` — only significant coherence
///   counts): base score `max(0, |a| − |b|)·(1 − |b|)`.
/// * Magnitude consistency `m = G_in/E_in` (`|a| ≤ m ≤ 1`): a CP is an exact copy, so its
///   coherence is lost only to noise, which also makes the magnitudes differ
///   (`m − |a| ≈ ½…¾·(1 − |a|)` for Gaussian noise); a structure that repeats the phase but
///   not the amplitude (e.g. the half-sine keyed tones of a pseudo-OFDM, `m ≈ |a|`) is
///   scaled down by up to `|a|`.
pub fn am_score(w: (C64, f64, f64), out: (C64, f64), n: (f64, f64, f64)) -> f64 {
    let (s_in, e_in, g_in) = w;
    let (s_out, e_out) = out;
    if e_in.is_nan() || e_in <= 0.0 {
        return 0.0;
    }
    // Remove the noise floor of the coherences: a sum of `N` independent products has
    // `E|a|² ≈ 1/N`. The window coherence counts above 3σ (Find CT takes the maximum over
    // thousands of windows: short windows on noise would otherwise reach high values), the
    // outside coherence above 2σ (its random part must not rank candidates on short
    // fragments).
    let debias = |c: f64, n: f64, m: f64| (c * c - m / n.max(1.0)).max(0.0).sqrt();
    // 3σ for the usual 40 symbols, less for very few symbols (the window then holds few
    // samples and the margin would hide the CP itself).
    let c_a = (n.2 / 4.0).clamp(1.0, 9.0);
    let a = debias((s_in.norm() / e_in).min(1.0), n.0, c_a);
    let b = if e_out > 0.0 {
        debias((s_out.norm() / e_out).min(1.0), n.1, 4.0)
    } else {
        0.0
    };
    let base = (a - b).max(0.0) * (1.0 - b);
    let m = (g_in / e_in).clamp(a, 1.0);
    let deficit = 1.0 - a;
    let consistency = if deficit < 1e-3 {
        1.0
    } else {
        ((m - a) / (0.5 * deficit)).clamp(0.0, 1.0)
    };
    (base * (a + deficit * consistency)).clamp(0.0, 1.0)
}

/// Triangle of a fold profile `f` with the power and magnitude folds `fp`, `fg` (same bins):
/// circular sliding sums of width `w` bins, the bin of the largest Am (the bin *after* the
/// window, i.e. the FFT start).
pub(crate) fn triangle_score(f: &[C64], fp: &[f64], fg: &[f64], w: usize, k: usize) -> TriScore {
    let nb = f.len();
    let w = w.clamp(1, nb);
    let n = ((w * k) as f64, ((nb - w) * k) as f64, k as f64);
    let tot: C64 = f.iter().sum();
    let etot: f64 = fp.iter().sum();
    let mut s = vec![C64::new(0.0, 0.0); nb];
    let mut acc: C64 = (nb - w..nb).map(|i| f[i]).sum();
    let mut eacc: f64 = (nb - w..nb).map(|i| fp[i]).sum();
    let mut gacc: f64 = (nb - w..nb).map(|i| fg[i]).sum();
    let mut best = (0usize, -1.0f64, -1.0f64);
    for (j, o) in s.iter_mut().enumerate() {
        *o = acc;
        let am = am_score((acc, eacc, gacc), (tot - acc, etot - eacc), n);
        let m = acc.norm_sqr();
        // Largest Am; ties (e.g. all zero) by |S|.
        if am > best.1 || (am == best.1 && m > best.2) {
            best = (j, am, m);
        }
        let k = (j + nb - w) % nb;
        acc += f[j] - f[k];
        eacc += fp[j] - fp[k];
        gacc += fg[j] - fg[k];
    }
    TriScore {
        s,
        apex: best.0,
        am: best.1.max(0.0),
    }
}

/// Exact evaluation of integer (LS, LU) on `k` symbols from `start`, using the precomputed
/// products `pl[j] = p[start + j]`, powers `pw[j]` and magnitude products `pg[j]`. Every
/// symbol is weighted by the inverse of its power (a burst or a transient in one symbol
/// cannot dominate the sum).
fn eval_pair(pl: &[C64], pw: &[f64], pg: &[f64], ls: usize, lu: usize, len: usize) -> Eval {
    let block = COARSE_BLOCK_SYMBOLS * ls;
    // Blocks of COARSE_BLOCK_SYMBOLS symbols (the last one takes the remainder, if it is
    // shorter than half a block): Am is their length-weighted mean, apex and window sum are
    // those of the first block (relative to the start).
    let nb = if len > block {
        (len as f64 / block as f64).round().max(1.0) as usize
    } else {
        1
    };
    if nb == 1 {
        return eval_block(pl, pw, pg, ls, lu, len);
    }
    let mut first = None;
    let (mut acc, mut wsum) = (0.0f64, 0.0f64);
    for b in 0..nb {
        let a = b * block;
        let e = if b + 1 == nb { len } else { a + block };
        let ev = eval_block(&pl[a..e], &pw[a..e], &pg[a..e], ls, lu, e - a);
        let w = (e - a) as f64;
        acc += ev.am * w;
        wsum += w;
        first.get_or_insert(ev);
    }
    let f = first.expect("at least one block");
    Eval {
        am: if wsum > 0.0 { acc / wsum } else { 0.0 },
        ..f
    }
}

/// [`eval_pair`] on one coherent block of `len` samples.
fn eval_block(pl: &[C64], pw: &[f64], pg: &[f64], ls: usize, lu: usize, len: usize) -> Eval {
    let lg = ls - lu;
    let mut f = vec![C64::new(0.0, 0.0); ls];
    let mut fp = vec![0.0f64; ls];
    let mut fg = vec![0.0f64; ls];
    let k = len.div_ceil(ls);
    for s in 0..k {
        let r = s * ls..((s + 1) * ls).min(len);
        let wt = r.len() as f64;
        let e: f64 = pw[r.clone()].iter().sum();
        if e.is_nan() || e <= 0.0 {
            continue;
        }
        let wt = wt / e;
        for (o, v) in f.iter_mut().zip(&pl[r.clone()]) {
            *o += v * wt;
        }
        for (o, v) in fp.iter_mut().zip(&pw[r.clone()]) {
            *o += v * wt;
        }
        for (o, v) in fg.iter_mut().zip(&pg[r]) {
            *o += v * wt;
        }
    }
    let t = triangle_score(&f, &fp, &fg, lg, len / ls);
    Eval {
        am: t.am,
        apex: t.apex,
        s: t.s[t.apex],
    }
}

/// Local maxima of `v[lo..=hi]` (strictly greater than the right neighbour, ≥ the left one),
/// largest first.
fn local_maxima(v: &[f32], lo: usize, hi: usize) -> Vec<(usize, f64)> {
    let mut out = Vec::new();
    for i in lo.max(1)..=hi.min(v.len().saturating_sub(2)) {
        if v[i] >= v[i - 1] && v[i] > v[i + 1] {
            out.push((i, f64::from(v[i])));
        }
    }
    out.sort_by(|a, b| b.1.total_cmp(&a.1));
    out
}

/// Largest number of windows of `symbols` symbols searched by [`find_ct`] when the first one
/// holds no reliable triangle.
const MAX_WINDOWS: usize = 4;
/// Am by which a later window's triangle must beat the first window's best.
const WINDOW_MARGIN: f64 = 0.15;

/// O-1 Find CT on the analytic signal `z` at `sr` (see the module docs). The `symbols`
/// symbols are summed from `start`; when they hold no reliable triangle (best Am below
/// [`super::adp::RELIABLE_AM`] — a preamble of tones, a noise symbol or a silent start) and
/// the fragment has room for more windows, the following ones (up to [`MAX_WINDOWS`], a
/// quarter of the fragment apart) are searched too and their reliable candidates merged,
/// their apexes referred to `start` (what SA's user does with the start point of the
/// "review": CIS-112, help item222).
pub fn find_ct(
    z: &[Complex32],
    sr: f64,
    p: &CtParams,
    progress: Progress<'_>,
) -> Result<CtResult, OpError> {
    let (ls_min, _) = p.ls_bounds(sr).map_err(OpError::Invalid)?;
    if p.symbols < 2 {
        return Err(OpError::Invalid("sum at least 2 symbols".into()));
    }
    // Strong stationary carriers (CW tones in the band) are coherent at every lag: removed on
    // a copy before the search so that they do not mask the CP (once for all windows).
    // Only a single strong line is taken for a CW tone: several strong lines are the tones of
    // an integer-index FSK / MFSK, whose removal would leave an artificial structure.
    // Detected from the search start: a lead-in tone before it is not subtracted from the
    // OFDM (the search never reads before the start).
    let mut zc = z.to_vec();
    let from = p.start.min(zc.len());
    let carriers = sa_dsp::detect::remove_carriers(&mut zc[from..], sr, (-sr / 2.0, sr / 2.0), 2);
    let (z, carriers): (&[Complex32], Vec<f64>) = if carriers.len() == 1 {
        (&zc, carriers)
    } else {
        (z, Vec::new())
    };
    let start = p.start.min(z.len());
    let avail = z.len() - start;
    // Windows a quarter of the fragment apart, at least `symbols` symbols at the shortest LS
    // (each window's search shrinks its LS range to what still fits).
    let win = (avail / MAX_WINDOWS).max(p.symbols.max(2) * ls_min.max(1));
    let windows = (avail / win.max(1)).clamp(1, MAX_WINDOWS);
    // The first window reports on [0, 0.75] when more may follow (they share the rest).
    let first_share = if windows > 1 { 0.75 } else { 1.0 };
    // The ACF of the first window from the search start (a preamble before it stays out).
    let mut r = find_ct_at(
        z,
        &carriers,
        sr,
        p,
        start,
        &stage(progress, 0.0, first_share),
    )?;
    let best = r.candidates.first().map_or(0.0, |c| c.am);
    if windows < 2 || best >= super::adp::RELIABLE_AM {
        if progress(1.0).is_break() {
            return Err(OpError::Cancelled);
        }
        return Ok(r);
    }
    let mut from = 0usize;
    let mut top = best;
    for j in 1..windows {
        let mut q = *p;
        q.start = start + j * win;
        let step = (1.0 - first_share) / (windows - 1) as f32;
        let f0 = first_share + (j - 1) as f32 * step;
        // The window's own ACF (a preamble at the start would dominate the fragment's).
        let rj = match find_ct_at(
            z,
            &carriers,
            sr,
            &q,
            q.start,
            &stage(progress, f0, f0 + step),
        ) {
            Ok(rj) => rj,
            Err(OpError::Cancelled) => return Err(OpError::Cancelled),
            // A window too short for the LS range: nothing to add.
            Err(_) => continue,
        };
        r.evaluated += rj.evaluated;
        // Only reliable triangles of a later window that summed all `symbols` symbols and beat
        // the first window's best by WINDOW_MARGIN are taken (the maximum over windows of
        // noise-level triangles, or of a few symbols whose Am is not calibrated, would rank
        // noise above a weak genuine triangle of the first window: q15x25, item134; a lucky
        // window must not make a weak signal look reliable).
        let usable = |c: &CtCandidate| {
            c.am >= super::adp::RELIABLE_AM.max(best + WINDOW_MARGIN) && c.symbols >= p.symbols
        };
        for &pk in &rj.lu_peaks {
            if !r.lu_peaks.iter().any(|q| q.0 == pk.0) {
                r.lu_peaks.push(pk);
            }
        }
        r.ls_range = (
            r.ls_range.0.min(rj.ls_range.0),
            r.ls_range.1.max(rj.ls_range.1),
        );
        if let Some(c) = rj.candidates.iter().find(|c| usable(c))
            && c.am > top
        {
            top = c.am;
            from = q.start;
        }
        for mut c in rj.candidates.into_iter().filter(usable) {
            // Apex referred to `start` (the window started j·win samples later).
            c.apex = ((q.start - start) as f64 + c.apex).rem_euclid(c.ls_frac.max(1.0));
            // Near duplicates (|ΔLU| ≤ 1, |ΔLS| ≤ 1) are one candidate.
            match r
                .candidates
                .iter_mut()
                .find(|d| d.lu.abs_diff(c.lu) <= 1 && d.ls.abs_diff(c.ls) <= 1)
            {
                Some(d) if d.am >= c.am => {}
                Some(d) => *d = c,
                None => r.candidates.push(c),
            }
        }
    }
    r.candidates.sort_by(|a, b| b.am.total_cmp(&a.am));
    r.candidates.truncate(p.max_results.max(1));
    if from > start {
        r.warnings.push(format!(
            "no reliable triangle in the first {} symbols (Am {best:.2}, a preamble?): the best \
             one is {} samples later (Am {top:.2})",
            p.symbols,
            from - start
        ));
    }
    Ok(r)
}

/// [`find_ct`] on the symbols from `p.start` only, on `z` with the stationary carrier
/// (`carriers`) already removed; the LU candidates from the ACF of `z[acf_from..]`.
fn find_ct_at(
    z: &[Complex32],
    carriers: &[f64],
    sr: f64,
    p: &CtParams,
    acf_from: usize,
    progress: Progress<'_>,
) -> Result<CtResult, OpError> {
    let (ls_min, ls_max) = p.ls_bounds(sr).map_err(OpError::Invalid)?;
    let (min_k, max_k) = (p.min_k.max(1e-3), p.max_k.max(p.min_k.max(1e-3)));
    let n = z.len();
    let lu_lo = ((ls_min as f64 / (1.0 + max_k)).floor() as usize).max(2);
    let lu_hi = ((ls_max as f64 / (1.0 + min_k)).ceil() as usize).min(ls_max - 1);
    let start = p.start.min(n);
    let avail = n - start;
    let mut warnings = Vec::new();
    // Symbols that fit for the longest LS.
    let k_fit = avail.saturating_sub(lu_hi + 1) / ls_max;
    let mut ls_max = ls_max;
    if k_fit < 2 {
        // Shrink the LS range to what at least 2 symbols allow: 2·LS + LU + 1 ≤ avail with
        // LU < LS (each pair is checked exactly below).
        let lim = avail.saturating_sub(1) / 2;
        if lim <= ls_min {
            return Err(OpError::Invalid(format!(
                "the fragment ({avail} samples) is too short for LS ≥ {ls_min} samples"
            )));
        }
        warnings.push(format!(
            "the fragment is too short for LS up to {ls_max}; searched up to {lim}"
        ));
        ls_max = lim;
    }
    let lu_hi = lu_hi.min(ls_max - 1);
    if p.few_symbols() {
        warnings.push(format!(
            "{} symbols: at least {} are recommended",
            p.symbols,
            super::DEFAULT_SYMBOLS
        ));
    }
    // 1. LU candidates from the ACF.
    let acf_from = acf_from.min(n);
    let acf_len = (n - acf_from).min(ACF_MAX_SAMPLES);
    let acf = sa_dsp::correlate::acf(
        &Samples::Complex(z[acf_from..acf_from + acf_len].to_vec().into()),
        lu_hi + 1,
        false,
        &stage(progress, 0.0, 0.15),
    )?;
    // The strongest local maxima, and every other one within 25 % of the strongest (up to
    // MAX_ACF_PEAKS): a regular structure (pilot comb) can put many peaks above the CP's.
    let all_peaks = local_maxima(&acf, lu_lo, lu_hi);
    let top = all_peaks.first().map_or(0.0, |p| p.1);
    let peaks: Vec<(usize, f64)> = all_peaks
        .iter()
        .enumerate()
        .filter(|(i, p)| *i < ACF_PEAKS || p.1 >= 0.25 * top)
        .map(|(_, p)| *p)
        .take(MAX_ACF_PEAKS)
        .collect();
    // The ACF_PEAKS strongest with their neighbours ±1; the extra ones alone (the refinement
    // of the leading candidates tries LU ± 1 again).
    let mut lus: Vec<usize> = peaks
        .iter()
        .enumerate()
        .flat_map(|(i, &(l, _))| {
            if i < ACF_PEAKS {
                vec![l.saturating_sub(1), l, l + 1]
            } else {
                vec![l]
            }
        })
        .filter(|&l| l >= lu_lo && l <= lu_hi)
        .collect();
    // The strongest peaks of the second half of the fragment too (with ±1): a strong
    // preamble (tones, coherent at every lag) at the start can fill the list of the whole
    // fragment and keep the true LU out.
    if acf_len >= 8 * (lu_hi + 1) {
        let half = sa_dsp::correlate::acf(
            &Samples::Complex(
                z[acf_from + acf_len / 2..acf_from + acf_len]
                    .to_vec()
                    .into(),
            ),
            lu_hi + 1,
            false,
            &sa_dsp::no_progress,
        )?;
        for (l, _) in local_maxima(&half, lu_lo, lu_hi)
            .into_iter()
            .take(ACF_PEAKS / 2)
        {
            lus.extend(
                [l.saturating_sub(1), l, l + 1]
                    .into_iter()
                    .filter(|&x| x >= lu_lo && x <= lu_hi),
            );
        }
    }
    lus.sort_unstable();
    lus.dedup();
    let ls_of = |lu: usize| -> (usize, usize) {
        // LG ≥ 2.
        let a = ls_min
            .max(((lu as f64) * (1.0 + min_k)).ceil() as usize)
            .max(lu + 2);
        let b = ls_max.min(((lu as f64) * (1.0 + max_k)).floor() as usize);
        (a, b)
    };
    let k_for = |ls: usize, lu: usize| p.symbols.min(avail.saturating_sub(lu + 1) / ls);
    // Samples folded: `symbols` symbols, or all that are available (a partial last symbol
    // still contributes its CP).
    let len_for = |ls: usize, lu: usize| (p.symbols * ls).min(avail.saturating_sub(lu + 1));
    let cost: f64 = lus
        .iter()
        .map(|&lu| {
            let (a, b) = ls_of(lu);
            (a..=b.max(a))
                .map(|ls| (k_for(ls, lu) * ls) as f64)
                .sum::<f64>()
        })
        .sum::<f64>()
        * 2.0;
    let exhaustive = cost <= EXHAUSTIVE_BUDGET;
    let tracker = Tracker::new(progress, lus.len(), 0.15, 1.0);
    let mut found: Vec<(usize, usize, Eval, usize)> = Vec::new();
    let mut all: std::collections::HashMap<(usize, usize), (Eval, usize)> =
        std::collections::HashMap::new();
    let mut evaluated = 0usize;
    for &lu in &lus {
        let (a, b) = ls_of(lu);
        if a > b {
            tracker.add(1)?;
            continue;
        }
        let ls_list: Vec<usize> = if exhaustive {
            (a..=b).collect()
        } else {
            periodogram_ls(z, lu, sr, (a, b), &tracker)?
        };
        let need = ls_list.iter().map(|&ls| len_for(ls, lu)).max().unwrap_or(0);
        let pl: Vec<C64> = (0..need)
            .into_par_iter()
            .map(|j| cp(z, start + j, lu))
            .collect();
        let pw: Vec<f64> = (0..need)
            .into_par_iter()
            .map(|j| {
                let n = start + j;
                (f64::from(z[n].norm_sqr()) + f64::from(z[n + lu].norm_sqr())) / 2.0
            })
            .collect();
        let pg: Vec<f64> = (0..need)
            .into_par_iter()
            .map(|j| {
                let n = start + j;
                f64::from(z[n].norm()) * f64::from(z[n + lu].norm())
            })
            .collect();
        tracker.check()?;
        let evals: Vec<(usize, Option<(Eval, usize)>)> = ls_list
            .par_iter()
            .map(|&ls| {
                let k = k_for(ls, lu);
                if k < 2 || tracker.check().is_err() {
                    return (ls, None);
                }
                (
                    ls,
                    Some((eval_pair(&pl, &pw, &pg, ls, lu, len_for(ls, lu)), k)),
                )
            })
            .collect();
        tracker.check()?;
        evaluated += evals.len();
        for (ls, e) in &evals {
            if let Some(e) = e {
                all.insert((lu, *ls), *e);
            }
        }
        // Local maxima over LS (with the edges of the list).
        let ams: Vec<f64> = evals
            .iter()
            .map(|(_, e)| e.map_or(0.0, |(e, _)| e.am))
            .collect();
        for i in 0..evals.len() {
            let (ls, Some((e, k))) = evals[i] else {
                continue;
            };
            let contiguous = |j: usize| evals[j].0.abs_diff(ls) == 1;
            let left = i == 0 || !contiguous(i - 1) || ams[i] >= ams[i - 1];
            let right = i + 1 == evals.len() || !contiguous(i + 1) || ams[i] > ams[i + 1];
            if left && right {
                found.push((lu, ls, e, k));
            }
        }
        tracker.add(1)?;
    }
    found.sort_by(|a, b| b.2.am.total_cmp(&a.2.am));
    // Non-maximum suppression of near duplicates (|ΔLU| ≤ 1, |ΔLS| ≤ 1). Within such a
    // cluster the representative maximizes LG·Am²: a window shorter than the CP fits as well
    // (equal Am) but collects less of it, a longer one loses Am ∝ LG_true/LG.
    let mut kept: Vec<(usize, usize, Eval, usize)> = Vec::new();
    let weight = |f: &(usize, usize, Eval, usize)| (f.1 - f.0) as f64 * f.2.am * f.2.am;
    for f in found {
        if let Some(g) = kept
            .iter_mut()
            .find(|g| g.0.abs_diff(f.0) <= 1 && g.1.abs_diff(f.1) <= 1)
        {
            if weight(&f) > weight(g) {
                *g = f;
            }
            continue;
        }
        if kept.len() < p.max_results.max(1) {
            kept.push(f);
        }
    }
    // LG of each representative from the width of its CP: the half-maximum width of the
    // folded coherence `Re(F·e^{−jφ})/P` (independent of a ±1 error of LS, which only moves
    // the CPs of later symbols, and of the soft edges of a band-limited CP); the pair with
    // that LG replaces the representative when it was evaluated and fits nearly as well.
    for g in kept.iter_mut() {
        let (lu, ls, e, k) = *g;
        let Some(w) = cp_width(z, lu, ls, start, k.min(COARSE_BLOCK_SYMBOLS), e.apex) else {
            continue;
        };
        let lg_w = w.round() as usize;
        if lg_w < 2 || lg_w == ls - lu || lg_w.abs_diff(ls - lu) > 2 {
            continue;
        }
        if let Some(&(e2, k2)) = all.get(&(lu, lu + lg_w))
            && e2.am >= 0.9 * e.am
        {
            *g = (lu, lu + lg_w, e2, k2);
        }
    }
    // Final Am of the representatives: with the fractional LS (at SR ≠ Fd the integer LS
    // smears the fold) and the single-carrier shape check.
    let mut candidates: Vec<CtCandidate> = kept
        .par_iter()
        .map(|&(lu, ls, e, k)| {
            let mut c = candidate(sr, lu, ls, e, k);
            if tracker.check().is_ok() {
                refine_candidate(z, start, &mut c);
            }
            c
        })
        .collect();
    tracker.check()?;
    if progress(1.0).is_break() {
        return Err(OpError::Cancelled);
    }
    candidates.sort_by(|a, b| b.am.total_cmp(&a.am));
    // The refinement can move two candidates onto the same (LU, LG, LS): keep the first.
    let mut seen = std::collections::HashSet::new();
    candidates.retain(|c| seen.insert((c.lu, c.lg, c.ls)));
    if !carriers.is_empty() {
        let f: Vec<String> = carriers.iter().map(|f| format!("{f:.1} Hz")).collect();
        warnings.push(format!(
            "stationary carriers removed before the search: {}",
            f.join(", ")
        ));
    }
    Ok(CtResult {
        candidates,
        sr,
        ls_range: (ls_min, ls_max),
        lu_peaks: peaks,
        exhaustive,
        evaluated,
        warnings,
    })
}

/// Half-maximum width (samples, interpolated) of the folded CP coherence of `(lu, ls)` around
/// the window that ends at `apex`.
fn cp_width(
    z: &[Complex32],
    lu: usize,
    ls: usize,
    start: usize,
    k: usize,
    apex: usize,
) -> Option<f64> {
    let fo = fold(z, lu, ls as f64, start, k, 1);
    let lg = ls - lu;
    let s: C64 = (0..lg).map(|i| fo.f[(apex + ls - lg + i) % ls]).sum();
    if s.norm() <= 0.0 {
        return None;
    }
    let rot = s.conj() / s.norm();
    let c = |i: isize| -> f64 {
        let b = i.rem_euclid(ls as isize) as usize;
        if fo.fp[b] > 0.0 {
            (fo.f[b] * rot).re / fo.fp[b]
        } else {
            0.0
        }
    };
    let mid = apex as isize - (lg / 2) as isize;
    let cmax = (mid - lg as isize / 2..=mid + lg as isize / 2)
        .map(c)
        .fold(f64::MIN, f64::max);
    if cmax <= 0.0 {
        return None;
    }
    let half = cmax / 2.0;
    // Walk out from the middle to the half-maximum crossings.
    let reach = ls as isize / 2;
    let mut r = mid;
    while r - mid < reach && c(r + 1) >= half {
        r += 1;
    }
    let mut l = mid;
    while mid - l < reach && c(l - 1) >= half {
        l -= 1;
    }
    let frac = |inside: f64, outside: f64| {
        if inside > outside {
            ((inside - half) / (inside - outside)).clamp(0.0, 1.0)
        } else {
            0.5
        }
    };
    let right = r as f64 + frac(c(r), c(r + 1));
    let left = l as f64 - frac(c(l), c(l - 1));
    Some(right - left)
}

/// Final Am of a candidate:
///
/// * **Fractional LS**: Am of the fold with `LS` from a golden-section search over
///   `[LS − ½, LS + ½]` (at SR ≠ Fd the integer LS drifts by its fraction every symbol, which
///   smears the triangle); `ls_frac` reports it.
/// * **Coherence across symbols** ([`row_coherence`]): Am is scaled by the unbiased coherence
///   of the symbols' window sums relative to the plain one.
/// * **Single-carrier shape check**: the same Am at the lags `0.382·LU` and `0.618·LU`
///   (window `LS − lag`; the smaller of the two counts). A CP repeats the samples exactly LU
///   later only; a signal whose samples are correlated over the whole symbol (rectangular
///   single-carrier symbols, continuous-phase FSK) shows a triangle at any lag within the
///   symbol. Lags incommensurate with LU keep an OFDM whose channels share a divisor (only
///   even bins: periodic with LU/2) from being penalized. `Am ← Am·max(0, 1 − Am_x/Am)`.
/// * **Coherence decaying with the lag**: with `b` the coherence outside the CP window at LU and
///   `g` the whole-symbol coherence at those lags (the smaller), `Am ← Am·(1 − max(0, g − b)/(1 − b))`:
///   a single carrier or FSK is more coherent at the short lags than outside the window at LU;
///   a tone or carrier is equally coherent at every lag and is not penalized.
/// * **Unique CP window** ([`unique_window`]): `Am ← Am·(1 − a₂/a)`.
pub(crate) fn refine_candidate(z: &[Complex32], start: usize, c: &mut CtCandidate) {
    let am_k = |ls: f64, k: usize| triangle_map(z, c.lu, c.lg, ls, start, k).map_or(0.0, |t| t.am);
    // Fractional LS over [LS − ½, LS + ½] with at most COARSE_BLOCK_SYMBOLS symbols, then (for
    // more symbols) with twice the symbols at a time in a window that shrinks with them: the
    // peak of Am over LS is ≈ LG/K wide, too narrow for one search over a whole sample.
    let k0 = c.symbols.min(COARSE_BLOCK_SYMBOLS);
    // First stage: mean Am of the blocks of k0 symbols (as the coarse search), so that a
    // block of preamble or of silence at the start does not decide the LS.
    let nb = (c.symbols / k0).max(1);
    let am_blocks = |x: f64| {
        (0..nb)
            .map(|b| {
                let s0 = start + (b as f64 * k0 as f64 * x).round() as usize;
                triangle_map(z, c.lu, c.lg, x, s0, k0).map_or(0.0, |t| t.am)
            })
            .sum::<f64>()
            / nb as f64
    };
    let (mut ls_f, mut am_f) = if nb > 1 {
        golden_max(c.ls as f64 - 0.5, c.ls as f64 + 0.5, am_blocks)
    } else {
        golden_max(c.ls as f64 - 0.5, c.ls as f64 + 0.5, |x| am_k(x, k0))
    };
    if c.symbols > k0 {
        // Every stage's LS is judged with the full count of symbols and the best is kept (a
        // later, narrower stage can miss the peak when an earlier estimate was off).
        let mut stages = vec![ls_f];
        let mut k = k0;
        while k < c.symbols {
            let h = (c.lg as f64 / (2.0 * k as f64)).clamp(1e-3, 0.5);
            k = (2 * k).min(c.symbols);
            ls_f = golden_max(ls_f - h, ls_f + h, |x| am_k(x, k)).0;
            stages.push(ls_f);
        }
        (ls_f, am_f) = stages.into_iter().map(|x| (x, am_k(x, c.symbols))).fold(
            (ls_f, f64::NEG_INFINITY),
            |b, v| if v.1 > b.1 { v } else { b },
        );
    }
    // The integer LS when it is as good (with the full count of symbols).
    let base = if c.symbols > k0 {
        am_k(c.ls as f64, c.symbols)
    } else {
        c.am
    };
    let (ls_f, am_f) = if am_f > base {
        (ls_f, am_f)
    } else {
        (c.ls as f64, base)
    };
    c.ls_frac = ls_f;
    // LU ± 1 at the same LS (the true LU is fractional at SR ≠ Fd and the neighbour
    // suppression may have kept the wrong integer): switch if clearly better (> 2 %).
    let mut am_f = am_f;
    for d in [-1i64, 1] {
        let lu2 = c.lu as i64 + d;
        if lu2 < 2 {
            continue;
        }
        let lu2 = lu2 as usize;
        let lg2 = (ls_f - lu2 as f64).round();
        if lg2 < 2.0 {
            continue;
        }
        let lg2 = lg2 as usize;
        let a2 = triangle_map(z, lu2, lg2, ls_f, start, c.symbols).map_or(0.0, |t| t.am);
        if a2 > am_f * 1.02 {
            am_f = a2;
            c.lu = lu2;
            c.lg = lg2;
            c.ls = lu2 + lg2;
            c.shift = c.sr / lu2 as f64;
            c.br = c.sr / c.ls as f64;
            c.k = lg2 as f64 / lu2 as f64;
        }
    }
    // Coherence across symbols: the window sum of each symbol must have the same phase in
    // every symbol (a CP); samples that are correlated only within a symbol (rectangular
    // single-carrier pulses) give window sums of random phase whose total is not coherent
    // even when the samples of one symbol are.
    let am_f = match (
        triangle_map(z, c.lu, c.lg, ls_f, start, c.symbols),
        row_coherence(z, c.lu, c.lg, ls_f, start, c.symbols),
    ) {
        (Some(t), Some((a_fold, a_rows))) if a_fold > 0.0 => {
            let _ = t;
            am_f * (a_rows / a_fold).clamp(0.0, 1.0)
        }
        _ => am_f,
    };
    // Shape check at two lags incommensurate with LU (0.382·LU, 0.618·LU): an OFDM whose
    // channels share a common divisor (e.g. only even bins) is periodic with LU/d and would be
    // coherent at LU/2, but not at these lags; a single-carrier signal is coherent at both.
    let am_half = [0.382, 0.618]
        .iter()
        .map(|f| {
            let lu2 = (c.lu as f64 * f).round() as usize;
            if lu2 < 2 {
                return 0.0;
            }
            let lg2 = (ls_f - lu2 as f64).round() as usize;
            triangle_map(z, lu2, lg2, ls_f, start, c.symbols).map_or(0.0, |t| t.am)
        })
        .fold(f64::INFINITY, f64::min);
    let am_half = if am_half.is_finite() { am_half } else { 0.0 };
    // Coherence decaying with the lag (single carrier, FSK): the whole-symbol coherence at the
    // incommensurate lags exceeds the coherence outside the CP window at LU. A stationary
    // component (tone, carrier) is equally coherent at every lag and is not penalized.
    let b_out = outside_coherence(z, c.lu, c.lg, ls_f, start, c.symbols).unwrap_or(0.0);
    let a_g = [0.382, 0.618]
        .iter()
        .map(|f| {
            let lag = (c.lu as f64 * f).round() as usize;
            if lag < 1 {
                return 0.0;
            }
            // As many symbols as fit at the fractional LS (`fold` does not check).
            let k = fit_symbols(z.len(), lag, ls_f, start, c.symbols);
            if k == 0 {
                return 0.0;
            }
            let fo = fold(z, lag, ls_f, start, k, 1);
            let e: f64 = fo.fp.iter().sum();
            if e > 0.0 {
                fo.f.iter().sum::<C64>().norm() / e
            } else {
                0.0
            }
        })
        .fold(f64::INFINITY, f64::min);
    let decay = if a_g.is_finite() && b_out < 1.0 {
        (1.0 - (a_g - b_out).max(0.0) / (1.0 - b_out)).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let unique = unique_window(z, c.lu, c.lg, ls_f, start, c.symbols).unwrap_or(1.0);
    c.am = if am_f > 0.0 {
        am_f * (1.0 - am_half / am_f).clamp(0.0, 1.0) * decay * unique
    } else {
        0.0
    };
}

/// Golden-section search for the maximum of `f` on `[a, b]` (14 steps): `(x, f(x))`.
fn golden_max(mut a: f64, mut b: f64, f: impl Fn(f64) -> f64) -> (f64, f64) {
    let g = (5f64.sqrt() - 1.0) / 2.0;
    let (mut x1, mut x2) = (b - g * (b - a), a + g * (b - a));
    let (mut f1, mut f2) = (f(x1), f(x2));
    for _ in 0..14 {
        if f1 > f2 {
            b = x2;
            x2 = x1;
            f2 = f1;
            x1 = b - g * (b - a);
            f1 = f(x1);
        } else {
            a = x1;
            x1 = x2;
            f1 = f2;
            x2 = a + g * (b - a);
            f2 = f(x2);
        }
    }
    if f1 > f2 { (x1, f1) } else { (x2, f2) }
}

/// Uniqueness of the CP window within the symbol: `1 − a₂/a` (clamped to `[0, 1]`) with `a`
/// the coherence `|S − S̄|/E` of the window at the apex and `a₂` the largest one of the
/// windows that do not overlap it (`S̄` = the mean window sum outside the CP window: a
/// stationary component such as pilots or a carrier adds the same to every window and is
/// removed; `a₂` without its noise floor `2·ln(nb)/N`, N = samples summed). A CP repeats only once per symbol; a static
/// multi-tone comb whose period divides LS repeats the same pattern elsewhere in the symbol.
fn unique_window(
    z: &[Complex32],
    lu: usize,
    lg: usize,
    ls: f64,
    start: usize,
    symbols: usize,
) -> Option<f64> {
    let k = fit_symbols(z.len(), lu, ls, start, symbols);
    if k < 1 {
        return None;
    }
    let fo = fold(z, lu, ls, start, k, 1);
    let nb = fo.f.len();
    let w = lg.clamp(1, nb);
    if nb < 3 * w {
        return None;
    }
    let t = triangle_score(&fo.f, &fo.fp, &fo.fg, w, k);
    // Mean window sum outside the CP window (the CP itself must not count).
    let mean = (fo.f.iter().sum::<C64>() - t.s[t.apex]) * (w as f64 / (nb - w) as f64);
    // Window energies, aligned with `t.s` (window = bins j−w … j−1).
    let mut e = vec![0.0f64; nb];
    let mut acc: f64 = (nb - w..nb).map(|i| fo.fp[i]).sum();
    for (j, o) in e.iter_mut().enumerate() {
        *o = acc;
        acc += fo.fp[j] - fo.fp[(j + nb - w) % nb];
    }
    let r = |j: usize| {
        if e[j] > 0.0 {
            (t.s[j] - mean).norm() / e[j]
        } else {
            0.0
        }
    };
    let a = r(t.apex);
    if a <= 0.0 {
        return None;
    }
    let a2 = (0..nb)
        .filter(|&j| {
            let d = (j + nb - t.apex) % nb;
            d.min(nb - d) >= w
        })
        .map(r)
        .fold(0.0f64, f64::max);
    let floor = 2.0 * (nb as f64).ln() / (w * k) as f64;
    let a2 = (a2 * a2 - floor).max(0.0).sqrt();
    Some((1.0 - a2 / a).clamp(0.0, 1.0))
}

/// Coherence of the CP products outside the window at the apex of `(lu, lg, ls)`.
fn outside_coherence(
    z: &[Complex32],
    lu: usize,
    lg: usize,
    ls: f64,
    start: usize,
    symbols: usize,
) -> Option<f64> {
    let k = fit_symbols(z.len(), lu, ls, start, symbols);
    if k < 1 {
        return None;
    }
    let fo = fold(z, lu, ls, start, k, 1);
    let t = triangle_score(&fo.f, &fo.fp, &fo.fg, lg, k);
    let nb = fo.f.len();
    let w = lg.min(nb);
    let (mut s_in, mut e_in) = (C64::new(0.0, 0.0), 0.0);
    for i in 0..w {
        let j = (t.apex + nb - w + i) % nb;
        s_in += fo.f[j];
        e_in += fo.fp[j];
    }
    let s_out = fo.f.iter().sum::<C64>() - s_in;
    let e_out = fo.fp.iter().sum::<f64>() - e_in;
    (e_out > 0.0).then(|| (s_out.norm() / e_out).min(1.0))
}

/// Coherence of the CP window at the apex of `(lu, lg, ls)`: `(a_fold, a_rows)` with
/// `a_fold = |Σ_r s_r| / Σ_r e_r` (window sums `s_r`, energies `e_r` of symbol `r`) and the
/// `a_rows = √max(0, |Σ s_r|² − c·Σ|s_r|²) / √((Σ e_r)² − Σ e_r²)` (`c = min(4, K/4)`: the
/// random-phase part removed with a 2σ margin, since Find CT keeps the best of many
/// candidates), which is ≈ 0 when the symbols' window sums have random phases.
fn row_coherence(
    z: &[Complex32],
    lu: usize,
    lg: usize,
    ls: f64,
    start: usize,
    symbols: usize,
) -> Option<(f64, f64)> {
    let t = triangle_map(z, lu, lg, ls, start, symbols)?;
    let k = t.symbols;
    if k < 2 {
        return None;
    }
    let (mut st, mut s2, mut et, mut e2) = (C64::new(0.0, 0.0), 0.0, 0.0, 0.0);
    for r in 0..k {
        let end = (start as f64 + r as f64 * ls + t.apex).round() as isize;
        let a = end - lg as isize;
        if a < 0 || end as usize + lu >= z.len() {
            continue;
        }
        let (mut s, mut e) = (C64::new(0.0, 0.0), 0.0);
        for n in a as usize..end as usize {
            s += cp(z, n, lu);
            e += (f64::from(z[n].norm_sqr()) + f64::from(z[n + lu].norm_sqr())) / 2.0;
        }
        st += s;
        s2 += s.norm_sqr();
        et += e;
        e2 += e * e;
    }
    let den = et * et - e2;
    if et <= 0.0 || den <= 0.0 {
        return None;
    }
    // Significance: Find CT keeps the best of many candidates, so the random-phase part is
    // removed with a margin of 2σ (c = 4; fewer for very few symbols).
    let c = (k as f64 / 4.0).min(4.0);
    Some((
        st.norm() / et,
        ((st.norm_sqr() - c * s2).max(0.0) / den).sqrt().min(1.0),
    ))
}

fn candidate(sr: f64, lu: usize, ls: usize, e: Eval, k: usize) -> CtCandidate {
    let lg = ls - lu;
    CtCandidate {
        ls_frac: ls as f64,
        am: e.am,
        sr,
        lu,
        lg,
        ls,
        br: sr / ls as f64,
        shift: sr / lu as f64,
        k: lg as f64 / lu as f64,
        apex: e.apex as f64,
        phase: e.s.arg(),
        positive: e.s.re > 0.0,
        symbols: k,
    }
}

/// LS candidates of one LU from the lines of the periodogram of `p` in the LS range `(a, b)`
/// (pruned search for long symbols).
fn periodogram_ls(
    z: &[Complex32],
    lu: usize,
    sr: f64,
    (a, b): (usize, usize),
    tracker: &Tracker<'_>,
) -> Result<Vec<usize>, OpError> {
    use rustfft::FftPlanner;
    let n = z.len() - lu - 1;
    // Block sums of D samples: a low-pass + decimation that keeps the lines up to sr/(2D).
    let d = (a / 8).max(1);
    let m = n / d;
    let len = (m * 4).next_power_of_two().max(64);
    let mut buf: Vec<C64> = (0..m)
        .into_par_iter()
        .map(|j| (j * d..(j + 1) * d).map(|i| cp(z, i, lu)).sum())
        .collect();
    tracker.check()?;
    let mean: C64 = buf.iter().sum::<C64>() / m.max(1) as f64;
    buf.iter_mut().for_each(|v| *v -= mean);
    buf.resize(len, C64::new(0.0, 0.0));
    FftPlanner::<f64>::new()
        .plan_fft_forward(len)
        .process(&mut buf);
    let rate = sr / d as f64;
    let bin_hz = rate / len as f64;
    let (f_lo, f_hi) = (sr / b as f64, sr / a as f64);
    let k_lo = ((f_lo / bin_hz).floor() as usize).max(1);
    let k_hi = ((f_hi / bin_hz).ceil() as usize).min(len / 2 - 1);
    let mag: Vec<f32> = buf.iter().map(|v| v.norm() as f32).collect();
    let mut out = Vec::new();
    for (k, _) in local_maxima(&mag, k_lo, k_hi).into_iter().take(4) {
        let f = k as f64 * bin_hz;
        let ls = sr / f;
        let half = ((ls * bin_hz / f).ceil() as usize).max(3);
        for c in [ls, ls * 2.0, ls / 2.0] {
            let c = c.round() as usize;
            for v in c.saturating_sub(half)..=c + half {
                if v >= a && v <= b {
                    out.push(v);
                }
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    Ok(out)
}

/// Triangle map for one candidate (O-4).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TriangleMap {
    /// `Re(S[θ]·e^{−jφ})` normalized like Am, for the FFT start `θ = 0..len` samples from
    /// `start` (one value per sample; only the positive part is drawn).
    pub values: Vec<f32>,
    /// Symbol length used (fractional allowed), samples.
    pub ls: f64,
    /// Useful length, samples.
    pub lu: usize,
    /// Window of the sliding sum (LG), samples.
    pub lg: usize,
    /// Apex position (start of the useful part), samples from `start`, sub-sample.
    pub apex: f64,
    /// Triangle amplitude Am.
    pub am: f64,
    /// CP correlation phase φ at the apex, rad.
    pub phase: f64,
    /// SA's raw real triangle would be positive.
    pub positive: bool,
    /// Symbols summed.
    pub symbols: usize,
    /// First sample used.
    pub start: usize,
}

/// Folded profile of `p` with a fractional period `ls`.
#[derive(Debug, Clone)]
pub(crate) struct Fold {
    /// CP products.
    pub f: Vec<C64>,
    /// Powers `(|z[n]|² + |z[n+LU]|²)/2`.
    pub fp: Vec<f64>,
    /// Magnitude products `|z[n]|·|z[n+LU]|`.
    pub fg: Vec<f64>,
}

/// Fold of `p` with a fractional period `ls` (nearest bin of the exact position) over
/// `symbols` symbols from `start`: `ceil(ls·sub)` bins of `1/sub` sample; every symbol is
/// weighted by the inverse of its power (as in Find CT).
pub(crate) fn fold(
    z: &[Complex32],
    lu: usize,
    ls: f64,
    start: usize,
    symbols: usize,
    sub: usize,
) -> Fold {
    let nb = ((ls * sub as f64).ceil() as usize).max(1);
    let mut f = vec![C64::new(0.0, 0.0); nb];
    let mut fp = vec![0.0f64; nb];
    let mut fg = vec![0.0f64; nb];
    let len = ((symbols as f64) * ls).floor() as usize;
    let integer = (ls - ls.round()).abs() < 1e-12 && sub == 1;
    let lsi = ls.round() as usize;
    let pw = |n: usize| (f64::from(z[n].norm_sqr()) + f64::from(z[n + lu].norm_sqr())) / 2.0;
    // Power of every symbol.
    let mut esym = vec![0.0f64; symbols.max(1)];
    for j in 0..len {
        let k = ((j as f64 / ls).floor() as usize).min(esym.len() - 1);
        esym[k] += pw(start + j);
    }
    let wts: Vec<f64> = esym
        .iter()
        .map(|&e| if e > 0.0 { ls / e } else { 0.0 })
        .collect();
    for j in 0..len {
        let n = start + j;
        let k = ((j as f64 / ls).floor() as usize).min(wts.len() - 1);
        let wt = wts[k];
        let b = if integer {
            j % lsi
        } else {
            let th = (j as f64).rem_euclid(ls);
            ((th * sub as f64).floor() as usize).min(nb - 1)
        };
        f[b] += cp(z, n, lu) * wt;
        fp[b] += pw(n) * wt;
        fg[b] += f64::from(z[n].norm()) * f64::from(z[n + lu].norm()) * wt;
    }
    Fold { f, fp, fg }
}

/// Symbols of length `ls` that fit after `start` (with the LU lag).
pub(crate) fn fit_symbols(n: usize, lu: usize, ls: f64, start: usize, want: usize) -> usize {
    let avail = n.saturating_sub(start + lu + 1) as f64;
    want.min((avail / ls).floor() as usize)
}

/// Triangle map of `(lu, lg)` with symbol length `ls` (fractional allowed) over `symbols`
/// symbols from `start` (fewer if the signal ends; `None` if not even one fits).
pub fn triangle_map(
    z: &[Complex32],
    lu: usize,
    lg: usize,
    ls: f64,
    start: usize,
    symbols: usize,
) -> Option<TriangleMap> {
    if lu == 0 || lg == 0 || ls.is_nan() || ls <= lu as f64 {
        return None;
    }
    let k = fit_symbols(z.len(), lu, ls, start, symbols);
    if k < 1 {
        return None;
    }
    let fo = fold(z, lu, ls, start, k, 1);
    let t = triangle_score(&fo.f, &fo.fp, &fo.fg, lg, k);
    let (s, apex) = (t.s, t.apex);
    // Display scale: the mean window energy.
    let norm = fo.fp.iter().sum::<f64>() * lg as f64 / ls;
    let sa = s[apex];
    let rot = if sa.norm() > 0.0 {
        sa.conj() / sa.norm()
    } else {
        C64::new(1.0, 0.0)
    };
    let values: Vec<f32> = s
        .iter()
        .map(|v| ((v * rot).re / norm.max(1e-300)) as f32)
        .collect();
    // Sub-sample apex: parabola through the neighbours of |S|.
    let nb = s.len();
    let m = |i: usize| s[i % nb].norm();
    let (y0, y1, y2) = (m(apex + nb - 1), m(apex), m(apex + 1));
    let den = y0 - 2.0 * y1 + y2;
    let frac = if den.abs() > 1e-300 {
        (0.5 * (y0 - y2) / den).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    Some(TriangleMap {
        values,
        ls,
        lu,
        lg,
        apex: (apex as f64 + frac).rem_euclid(ls),
        am: t.am,
        phase: sa.arg(),
        positive: sa.re > 0.0,
        symbols: k,
        start,
    })
}

/// O-5 stability of a triangle: the apex positions when stepping by whole symbols and when
/// changing the number of symbols.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Stability {
    /// `(test, apex position relative to its start, samples)`.
    pub apexes: Vec<(String, f64)>,
    /// Largest circular distance of an apex from the first one, samples.
    pub spread: f64,
    /// `1 − spread/LG` clamped to `[0, 1]`.
    pub score: f64,
    /// The triangle is stable (spread ≤ max(1, LG/10) samples).
    pub stable: bool,
    /// Symbol length the triangles were folded with, samples.
    pub ls: f64,
}

/// O-5: stability of the triangle of `(lu, lg, ls)` at `start` with `symbols` symbols.
/// Tests: steps of +1, +2, +3 symbols, and `symbols/2`, `2·symbols` symbols. `ls` must be the
/// exact (fractional) symbol length: at SR ≠ Fd the integer LS of Find CT drifts by its
/// fraction every symbol and moves the apex of the longer tests (a real 44.64 Bd modem at
/// 6000 Hz, LS 134.398: spread 9.3 samples at LS 134, 0.23 at the exact LS). Use
/// [`super::adp::candidate_stability`] for a Find CT candidate.
pub fn stability(
    z: &[Complex32],
    lu: usize,
    lg: usize,
    ls: f64,
    start: usize,
    symbols: usize,
) -> Option<Stability> {
    let base = triangle_map(z, lu, lg, ls, start, symbols)?;
    let mut apexes = vec![("start".to_string(), base.apex)];
    for j in 1..=3usize {
        let s = start as f64 + j as f64 * ls;
        let si = s.round() as usize;
        if let Some(t) = triangle_map(z, lu, lg, ls, si, symbols) {
            // Relative to the exact (fractional) step.
            apexes.push((
                format!("+{j} symbol{}", if j > 1 { "s" } else { "" }),
                (t.apex + (si as f64 - s)).rem_euclid(ls),
            ));
        }
    }
    for k in [(symbols / 2).max(2), symbols * 2] {
        if k == symbols {
            continue;
        }
        if let Some(t) = triangle_map(z, lu, lg, ls, start, k)
            && t.symbols == k
        {
            apexes.push((format!("{k} symbols"), t.apex));
        }
    }
    let spread = apexes
        .iter()
        .map(|(_, a)| wrap(a - base.apex, ls).abs())
        .fold(0.0f64, f64::max);
    Some(Stability {
        score: (1.0 - spread / lg.max(1) as f64).clamp(0.0, 1.0),
        stable: spread <= (lg as f64 / 10.0).max(1.0),
        apexes,
        spread,
        ls,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ofdm::test_util::{analytic, complex};
    use sa_gen::{OfdmParams, ofdm};

    fn top(z: &[Complex32], sr: f64, p: &CtParams) -> CtResult {
        find_ct(z, sr, p, &sa_dsp::no_progress).unwrap()
    }

    #[test]
    fn test2_like_at_fd() {
        let p = OfdmParams::test2().with_duration(6.0);
        let z = analytic(&ofdm(&p), 6400.0);
        let r = top(&z, 6400.0, &CtParams::default());
        let c = r.candidates[0];
        assert_eq!((c.lu, c.lg, c.ls), (80, 16, 96), "{:?}", &r.candidates[..3]);
        assert!(c.am > 0.9, "Am {}", c.am);
        assert!(r.exhaustive);
        // Apex at the start of a useful part: LG after the CP start (symbols start at 0).
        assert!(wrap(c.apex - 16.0, 96.0).abs() <= 1.0, "apex {}", c.apex);
        // The second candidate is much weaker.
        assert!(r.candidates.len() > 1 && r.candidates[1].am < 0.6 * c.am);
    }

    #[test]
    fn cis12_complex_with_noise() {
        let mut p = OfdmParams::cis12(7200.0).with_duration(5.0);
        p.complex = true;
        let x = sa_gen::add_awgn(&ofdm(&p), 10.0, 3);
        let z = complex(&x);
        let r = top(&z, 7200.0, &CtParams::default());
        let c = r.candidates[0];
        assert_eq!((c.lu, c.lg), (36, 24), "{:?}", &r.candidates[..3]);
        assert!((c.k - 2.0 / 3.0).abs() < 1e-12);
    }

    #[test]
    fn triangle_map_shape_and_stability() {
        let p = OfdmParams::test2().with_duration(3.0);
        let z = analytic(&ofdm(&p), 6400.0);
        let t = triangle_map(&z, 80, 16, 96.0, 0, 40).unwrap();
        assert_eq!(t.values.len(), 96);
        assert!(wrap(t.apex - 16.0, 96.0).abs() < 0.6, "{}", t.apex);
        // Rising left side, falling right side, ~0 away from the triangle.
        let a = t.apex.round() as usize;
        assert!(t.values[a] > 0.9);
        assert!(t.values[a - 8] > 0.35 && t.values[a - 8] < 0.65);
        assert!(t.values[(a + 8) % 96] > 0.35 && t.values[(a + 8) % 96] < 0.65);
        assert!(t.values[(a + 48) % 96].abs() < 0.15);
        // Stepping by one symbol does not move the triangle.
        let s = stability(&z, 80, 16, 96.0, 7, 40).unwrap();
        assert!(s.stable && s.spread <= 1.0, "{s:?}");
        // A wrong LS is unstable.
        let w = stability(&z, 80, 16, 97.0, 7, 40).unwrap();
        assert!(!w.stable, "{w:?}");
        // Stepping by counts moves the apex by the step.
        let t2 = triangle_map(&z, 80, 16, 96.0, 5, 40).unwrap();
        assert!(wrap(t2.apex - (t.apex - 5.0), 96.0).abs() < 0.6);
    }

    /// Review N: a peak at the last lag of the range is found (the ACF is computed one lag
    /// further). Am properties: in [0, 1], 0 for a tone (correlated everywhere), penalized for
    /// a magnitude mismatch.
    #[test]
    fn local_maxima_edge_and_am_score() {
        let v = [0.0f32, 1.0, 2.0, 3.0, 2.0];
        assert_eq!(local_maxima(&v, 1, 3)[0].0, 3);
        let c = |x: f64| C64::new(x, 0.0);
        let n = (1000.0, 4000.0, 40.0);
        // Perfect CP: a = 1, b = 0.
        assert!((am_score((c(10.0), 10.0, 10.0), (c(0.0), 40.0), n) - 1.0).abs() < 1e-2);
        // Tone: equally correlated inside and outside.
        assert_eq!(am_score((c(10.0), 10.0, 10.0), (c(40.0), 40.0), n), 0.0);
        // Same coherence 0.6, noise-like (m ≫ a) vs magnitude-limited (m = a).
        let noisy = am_score((c(6.0), 10.0, 8.7), (c(0.0), 40.0), n);
        let pseudo = am_score((c(6.0), 10.0, 6.0), (c(0.0), 40.0), n);
        assert!(noisy > 0.55 && pseudo < 0.4, "{noisy} {pseudo}");
        assert!(am_score((c(30.0), 10.0, 30.0), (c(0.0), 40.0), n) <= 1.0);
    }

    #[test]
    fn errors_and_params() {
        let z = vec![Complex32::new(0.0, 0.0); 30];
        assert!(find_ct(&z, 8000.0, &CtParams::default(), &sa_dsp::no_progress).is_err());
        // Silence: no triangle.
        let z = vec![Complex32::new(0.0, 0.0); 4000];
        let r = find_ct(&z, 8000.0, &CtParams::default(), &sa_dsp::no_progress).unwrap();
        assert!(r.candidates.iter().all(|c| c.am == 0.0));
        let p = CtParams {
            ls_range: Some((300, 200)),
            ..Default::default()
        };
        assert_eq!(p.ls_bounds(8000.0).unwrap(), (200, 300));
        let p = CtParams {
            ls_range: Some((100, 100_000)),
            ..Default::default()
        };
        assert_eq!(p.ls_bounds(8000.0).unwrap().1, MAX_LS);
        let p = CtParams {
            symbols: 20,
            ..Default::default()
        };
        assert!(p.few_symbols());
        assert!(
            CtParams {
                min_br: 100.0,
                max_br: 50.0,
                ..Default::default()
            }
            .ls_bounds(8000.0)
            .is_err()
        );
    }

    #[test]
    fn cancel_stops() {
        let p = OfdmParams::test2().with_duration(3.0);
        let z = analytic(&ofdm(&p), 6400.0);
        let r = find_ct(&z, 6400.0, &CtParams::default(), &|f| {
            if f > 0.3 {
                std::ops::ControlFlow::Break(())
            } else {
                std::ops::ControlFlow::Continue(())
            }
        });
        assert!(matches!(r, Err(OpError::Cancelled)));
    }
}
