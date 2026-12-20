//! ADP / Get Br for OFDM (O-10, O-11).
//!
//! Given a Find CT candidate (LU, LG, and LS ≈ LU + LG):
//! 1. **Recheck CT**: the triangle of the candidate and its neighbours (LU ± 1, LS ± 2) on
//!    `symbols` symbols; the best one is used (`recheck_moved` tells if it differs). Its Am is
//!    Find CT's measure (`am`; the plain triangle Am is `am_triangle`). With the stability
//!    of the triangle at the exact LS it gives [`OfdmReliability`]: Reliable (Am ≥
//!    [`RELIABLE_AM`], stable), Weak (Am ≥ [`WEAK_AM`], or unstable with Am ≥ RELIABLE_AM),
//!    None — with a first warning for the last two.
//! 2. **Exact Br** (2–3 iterations): the record is cut into blocks of `block` symbols (20–30,
//!    at least [`MIN_BLOCK`]). In every block the CP products are folded with the current
//!    fractional LS at 1/8-sample resolution, and the apex of the triangle is the middle of
//!    its maximum (the window position that contains the whole CP; an ML-type edge estimator,
//!    far more precise than the centroid of the rectangle). The apex positions are unwrapped
//!    from block to block and fitted by a weighted line against the index of the block's first
//!    symbol; the slope is the error of LS in samples per symbol: `LS += slope`.
//!    Blocks without a CP triangle (contrast or Am far under the record's blocks: a preamble,
//!    steady tones without a CP, noise after a burst; see [`significant_blocks`]) are left
//!    out of the fit, and their samples are zeroed for the rest of ADP (CP phase fit,
//!    channels, fine offset), with a warning.
//!    `Br = SR / LS`; its 1σ uncertainty is the fit's (from the residuals), or a
//!    delete-a-group jackknife of the slope over 8 contiguous groups of blocks when that is
//!    1.5× larger (the timing wander and differently timed sections of an HF record; the
//!    1.25 factor for correlated apex errors is then not applied). Accuracy (golden tests,
//!    20 s, §14 presets at SR = Fd and SR ≠ Fd): ≤ 1e-5 relative (0.001 %) from clean to 10 dB
//!    SNR, typically 1e-7…1e-6.
//! 3. **Fractional LU and frequency offset** from the cross-spectrum of every CP with its copy
//!    `lag` samples later (Tukey-tapered CP windows, all symbols up to 5000):
//!    `arg G(f) = −θ − 2π·f·(lag − LU_frac)/SR` with `θ = 2π·δ/Shift` for channels at
//!    `(b + δ/Shift)·Shift`. A weighted line fit over the occupied channels (from a first
//!    pass; for a real record the channels within 3 bins of 0 Hz / SR/2 are left out) gives
//!    the residual lag and θ; the fit is repeated with the copy read at the new fractional lag
//!    (band-limited interpolation) until the residual is < 1e-4 sample, so the short CP window
//!    introduces no bias. The edges of the CP get little weight: next to the symbol
//!    boundaries the analytic signal of a real record is not an exact copy (the side lobes of
//!    the rectangular symbols extend to negative frequencies).
//!    The integer LU of the candidate may be one sample off: the iteration starts at LU and
//!    LU ∓ 1 and keeps the converged fit with the smallest residual; if none converges, LU is
//!    not known better than ±1 sample and the offset uncertainty says so (no silent integer).
//!    Channels near the H band edges are left out of the fit (the band filter cuts their side
//!    lobes with a long impulse response; at SR ≠ Fd they biased LU by up to −0.01 sample):
//!    the widest margin of 6, 3, 2, 1.5 bins that keeps ≥ 4 bins and ≥ half of the occupied
//!    band; the difference to the fit over all channels is kept as a systematic part of the LU
//!    uncertainty, which enters the offset uncertainty as `b_c·Shift·ε/LU`.
//! 4. **Snapping**: δ is the position of the channels relative to the grid `b·Shift`, so an
//!    error ε of LU moves it by `b·Shift·ε/LU`. At Fd both LU and LS are integers, so `LU/LS`
//!    is a fraction; `LU_frac` is snapped to a fraction (`k_frac` reports K; `None` = not
//!    snapped, `lu_frac` is then the measured value) only when it is unambiguous: within
//!    ±4σ of the measured ratio (σ from 8…32 groups of symbols with a floor of 3e-4 sample)
//!    there must be no other plausible fraction — with an H band, in the hull of the ±4σ
//!    windows of the fit without the edge channels and of the fit over all occupied channels
//!    (each fit's own window and everything between them):
//!    (1) an integer LU when LS is an integer, unique among the Magic K and the fractions
//!    with a denominator
//!    ≤ [`SNAP_MAX_DEN`]
//!    (an integer LS alone does not mean SR = Fd: any SR = n·Br gives one with a fractional
//!    LU); else (2) a fraction that is a Magic K or has a denominator ≤ [`SNAP_MAX_DEN`], with
//!    the window narrower than `1/(4q²)` and no other fraction with a denominator
//!    ≤ `max(2q, 2·LS)` in it. Each snap must also pass the F-test at 99.9 % (the
//!    CP phase with the lag fixed there not significantly worse than the free fit). θ is then
//!    measured at that lag. After an integer snap with the neighbouring integers ≥ 6σ away LU
//!    is exact (no LU term in the offset uncertainty); after a ratio snap LU
//!    inherits the error of LS. `δ = −θ·Shift/(2π)` wrapped to `(−Shift/2, Shift/2]`. Shifting the
//!    signal by `−δ` (virtually, or as a new document with the Shift operation) puts the
//!    channels on the FFT bins and makes the triangle positive.
//!    Accuracy of the CP value (tests, 20 s, 10 dB): its error is dominated by the LU noise
//!    `b_c·Shift·σ_LU/LU` when LU is not snapped (MIL-39 at 8000 Hz ≈ 0.09 Hz, TANDEM at
//!    7500 Hz ≈ 0.07 Hz, 1σ); the reported uncertainty covers ≈ 95–98 % of the runs.
//!    The final offset is usually the fine value (below): seed sweeps of the §14 presets +
//!    TANDEM (816 runs, 10/20 dB, real/I/Q, SR = Fd and ≠ Fd, H band) ≤ 0.006 Hz when the
//!    fine stage resolves; CP fallbacks ≤ 0.16 Hz at 10 dB.
//! 5. **Fine offset** (blind): with the CP offset as the virtual shift, the channel values of
//!    every symbol ([`super::channels::ChannelAnalysis::fine_offset`]): the residual Δ rotates
//!    all channels by `2π·Δ·LS/SR` per symbol; pilots (M = 1) or the data channels raised to
//!    the M-th power (M ∈ {2, 4, 8}, the most coherent between symbols two apart; QAM → 4)
//!    give it modulo `Br/(2M)` by a weighted line fit over all symbols, with a k = 2
//!    uncertainty from 8 blocks. Channels m bins off the modem's own grid also rotate by
//!    2π·m·K per symbol, so the measurement is `r = (δ + m·K·Br) mod Br/(2M)`: the candidates
//!    `δ_c = r − m·K·Br + j·Br/(2M)` form a lattice (K exact only when snapped, with
//!    |m| ≤ den/2; otherwise the measured K, |m| ≤ LU/2 — the modem's DC may be anywhere —
//!    with each candidate spread by `2|m|·Br·σ_K`). Candidates within 1.5 CP uncertainties
//!    (plus their spread) of the CP value are compatible; the answer is the hull of all
//!    compatible candidates (centre; half-width added to the fine uncertainty) when it is
//!    narrower than the CP uncertainty (`offset_method` `"… (lattice m = …)"`); otherwise the
//!    CP value and its uncertainty stay (`"CP"`; e.g. TANDEM, K = 59/256, lattice spacing
//!    Br/256 ≈ 0.1 Hz, or any unsnapped K at 10 dB). Both values are reported. All
//!    uncertainties are at least 1e-5·Shift.
//!    **Assumed K** ([`OfdmAdpParams::assumed_k`], e.g. a Magic K picked by the user): unless
//!    it disagrees with the measured LU/LS by more than 4σ (then refused with a warning), the
//!    lattice uses it as exact with the CP value at LU = LS/(1 + K); the method string says
//!    "assuming K = n/d", `rotation_assumed` marks the rotation, and the unconditional CP value
//!    stays in `offset_coarse_hz` ± `offset_coarse_unc_hz`. Every competitor fraction (a Magic
//!    K or LU/LS with a denominator ≤ 2·LS) whose LU lies within the same ±4σ is resolved too
//!    (up to [`MAX_K_COMPETITORS`], Magic K first); their answers inside the unconditional CP
//!    window widen the uncertainty to cover them, a disagreeing rotation is dropped, and a
//!    warning says the data cannot distinguish them at this SNR. The assumed value is used
//!    only when its uncertainty is below the CP one; otherwise the CP value stays the
//!    headline, no rotation is given and `assumed_no_gain` says "assuming K = a/b adds no
//!    precision at this SNR" (or "… not used: no unique lattice answer" when the lattice
//!    resolved nothing under it).
//! 6. **Channels**: per-symbol FFTs of size LU on the exact channel grid (the window is
//!    resampled to `LU_frac` when SR ≠ Fd) after the virtual shift, mean power per bin; only
//!    bins inside the H band (± half a bin; a bin cut by the band edge is corrected for the
//!    filter's loss, ≤ 10 dB) count; occupied = above the two-cluster (Otsu) split of the
//!    in-band levels and at most 18 dB below the level ([`super::channels::occupancy`]).

use sa_core::Complex32;
use sa_dsp::fir::C64;
use sa_dsp::progress::Progress;
use serde::Serialize;

use super::ct::{self, CtCandidate, fit_symbols, fold, triangle_map};
use super::{c64, interp, wrap};
use crate::OpError;

/// Channels within this many bins of the H band edges are left out of the CP phase fit (the
/// first margin that leaves enough channels).
const EDGE_BINS_TRY: [f64; 4] = [6.0, 3.0, 2.0, 1.5];

/// Smallest Am (as Find CT) of a reliable OFDM structure: non-OFDM inputs reach ≈ 0.45 at
/// most (single-carrier PSK at 20 dB), OFDM at 10 dB ≥ 0.52 in the tests.
pub const RELIABLE_AM: f64 = 0.5;
/// Below this Am (as Find CT) there is no OFDM structure at all.
pub const WEAK_AM: f64 = 0.35;

/// Trust in the OFDM structure found by ADP (Am as Find CT, stability of the triangle at the
/// exact LS).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, serde::Deserialize)]
pub enum OfdmReliability {
    /// Am ≥ [`RELIABLE_AM`] and a stable triangle.
    Reliable,
    /// [`WEAK_AM`] ≤ Am < [`RELIABLE_AM`] (stable), or Am ≥ [`RELIABLE_AM`] with an unstable
    /// triangle: OFDM at low SNR or a non-OFDM signal — K and the channels are uncertain.
    Weak,
    /// Am < [`WEAK_AM`], or an unstable triangle with Am < [`RELIABLE_AM`]: no cyclic-prefix
    /// correlation — K, Br and the channels mean nothing.
    None,
}

impl OfdmReliability {
    /// Classify Am and the stability.
    pub fn from_am(am: f64, stable: Option<bool>) -> Self {
        let unstable = stable == Some(false);
        if am.is_nan() || am < WEAK_AM || (unstable && am < RELIABLE_AM) {
            OfdmReliability::None
        } else if am < RELIABLE_AM || unstable {
            OfdmReliability::Weak
        } else {
            OfdmReliability::Reliable
        }
    }

    /// The user message (`None` for a reliable structure).
    pub fn message(self, am: f64) -> Option<String> {
        match self {
            OfdmReliability::Reliable => None,
            OfdmReliability::Weak => Some(format!(
                "Weak OFDM structure (Am {am:.2}): the CP correlation is marginal. It may be OFDM \
                 at low SNR or a non-OFDM signal; check the triangle stability and use a longer \
                 V fragment. K and channel results are uncertain."
            )),
            OfdmReliability::None => Some(format!(
                "No OFDM structure found (Am {am:.2}): no cyclic-prefix correlation. K, Br and \
                 channel results are not meaningful."
            )),
        }
    }
}

/// Exact (fractional) LS of a Find CT candidate `(lu, lg, ls)`: the LS of the ADP Br
/// refinement ([`ofdm_adp`] with the default parameters and the H band `band`), `ls` the
/// starting value (Find CT's `ls_frac`). `Ok(None)` when ADP fails or its recheck moved LS by
/// 3 samples or more; `Err` only when cancelled.
#[allow(clippy::too_many_arguments)]
pub fn exact_ls(
    z: &[Complex32],
    sr: f64,
    real: bool,
    band: Option<(f64, f64)>,
    lu: usize,
    lg: usize,
    ls: f64,
    progress: Progress<'_>,
) -> Result<Option<f64>, OpError> {
    let mut p = OfdmAdpParams::new(lu, lg);
    p.ls = Some(ls);
    p.band = band;
    match ofdm_adp(z, sr, real, &p, progress) {
        Ok(r) => Ok(Some(r.ls).filter(|x| x.is_finite() && (x - ls).abs() < 3.0)),
        Err(OpError::Cancelled) => Err(OpError::Cancelled),
        Err(_) => Ok(None),
    }
}

/// O-5 stability of a Find CT candidate the way the CLI and the OFDM window both report it:
/// at the exact LS of [`exact_ls`] (seeded with `ls`, Find CT's `ls_frac`), at `start` with
/// `symbols` symbols; `ls` itself when ADP gives none. The flag tells whether the LS is
/// ADP's.
#[allow(clippy::too_many_arguments)]
pub fn candidate_stability(
    z: &[Complex32],
    sr: f64,
    real: bool,
    band: Option<(f64, f64)>,
    lu: usize,
    lg: usize,
    ls: f64,
    start: usize,
    symbols: usize,
) -> Option<(ct::Stability, bool)> {
    let exact = exact_ls(z, sr, real, band, lu, lg, ls, &sa_dsp::no_progress)
        .ok()
        .flatten();
    ct::stability(z, lu, lg, exact.unwrap_or(ls), start, symbols).map(|s| (s, exact.is_some()))
}

/// Smallest block of the Br refinement, symbols.
pub const MIN_BLOCK: usize = 6;
/// Fold resolution of the Br refinement, bins per sample.
const SUB: usize = 8;

/// Parameters of [`ofdm_adp`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, serde::Deserialize)]
pub struct OfdmAdpParams {
    /// Useful length LU, samples.
    pub lu: usize,
    /// Guard interval LG, samples.
    pub lg: usize,
    /// Symbol length LS (fractional allowed); default `LU + LG`.
    pub ls: Option<f64>,
    /// Symbols per block of the Br refinement (default 25, at least [`MIN_BLOCK`]).
    pub block: usize,
    /// Refinement iterations (default 3).
    pub iterations: usize,
    /// Symbols of the CT recheck (default 40).
    pub symbols: usize,
    /// First sample used.
    pub start: usize,
    /// H band of the analytic signal of a real record (for the second offset pass).
    pub band: Option<(f64, f64)>,
    /// K = LG/LU assumed exact (`(num, den)`, e.g. a Magic K picked in the Calculator K /
    /// List of K, O-23): the fine stage's lattice then uses it like a proven K. Refused (with a
    /// warning) when it disagrees with the measured LU/LS by more than 4σ.
    #[serde(default)]
    pub assumed_k: Option<(u64, u64)>,
}

impl OfdmAdpParams {
    /// Defaults for a candidate `(lu, lg)`.
    pub fn new(lu: usize, lg: usize) -> Self {
        OfdmAdpParams {
            lu,
            lg,
            ls: None,
            block: 25,
            iterations: 3,
            symbols: super::DEFAULT_SYMBOLS,
            start: 0,
            band: None,
            assumed_k: None,
        }
    }
}

/// Result of [`ofdm_adp`] (O-11 readouts).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct OfdmAdpResult {
    /// Sample rate, Hz.
    pub sr: f64,
    /// OFDM symbol rate `Br = SR/LS`, Bd.
    pub br: f64,
    /// 1-σ uncertainty of `br`, Bd.
    pub br_uncertainty: f64,
    /// Symbol length, samples (fractional).
    pub ls: f64,
    /// Useful length (integer, as used by the FFT).
    pub lu: usize,
    /// Guard interval (integer).
    pub lg: usize,
    /// Useful length, fractional (exact at this SR).
    pub lu_frac: f64,
    /// `lu_frac` is an integer (at Fd, or snapped within its uncertainty).
    pub lu_integer: bool,
    /// `K = LG/LU` as the simplest fraction found within the uncertainty of `LU/LS`, to which
    /// `lu_frac` was snapped (`None`: not snapped).
    pub k_frac: Option<(u64, u64)>,
    /// `k_frac` is proven: the snapped LU/LS is the only fraction with a denominator ≤ 2·LS
    /// within the measurement window (then K is exact). `false`: the nearest fraction only
    /// (shown as "≈ a/b"), e.g. an integer LU at SR = n·Br for a non-Magic K.
    #[serde(default)]
    pub k_frac_proven: bool,
    /// Rotation per symbol of the channel values after the virtual shift by `offset_hz`,
    /// rad: `2π·m·K` of the fine-stage lattice (the modem's channels m bins off its own grid),
    /// known only when the lattice point was resolved with an exact (proven) K. `None`:
    /// unknown — the QPSK / π/4-DQPSK split of the channel analysis is then undecided. Pass it
    /// on with [`super::channels::ChannelParams::from_adp`].
    #[serde(default)]
    pub symbol_rotation: Option<f64>,
    /// `Shift = SR/LU` (fractional LU), Hz.
    pub shift: f64,
    /// `K = (LS − LU)/LU` (fractional values).
    pub k: f64,
    /// Frequency offset of the channels from the FFT grid, Hz, in `(−Shift/2, Shift/2]`: the
    /// refined value (fine stage) when available, else the CP value.
    pub offset_hz: f64,
    /// Expanded uncertainty (k = 2) of `offset_hz`, Hz.
    pub offset_unc_hz: f64,
    /// How `offset_hz` was obtained: `"CP"`, `"pilots"` or `"M-th power, M = …"`.
    pub offset_method: String,
    /// Offset from the CP phase alone (coarse), Hz.
    pub offset_coarse_hz: f64,
    /// Expanded uncertainty (k = 2) of `offset_coarse_hz`, Hz.
    pub offset_coarse_unc_hz: f64,
    /// Number of channels.
    pub channels: usize,
    /// FFT bins (signed) of the lowest / highest occupied channel.
    pub first_bin: i64,
    /// See `first_bin`.
    pub last_bin: i64,
    /// Frequencies of the lowest / highest channel (with the offset), Hz.
    pub band_hz: (f64, f64),
    /// Am of the recheck — the same measure as Find CT's (the triangle Am with the
    /// refinement checks: coherence across symbols, shape, decay, unique CP window).
    pub am: f64,
    /// Plain triangle Am of the recheck (without those checks).
    #[serde(default)]
    pub am_triangle: f64,
    /// The triangle with the exact LS is stable (O-5); `None` if not testable.
    #[serde(default)]
    pub stable: Option<bool>,
    /// The OFDM structure is reliable (`reliability == Reliable`).
    #[serde(default)]
    pub reliable: bool,
    /// How much the OFDM structure can be trusted (see [`OfdmReliability`]); a warning says
    /// so unless reliable.
    pub reliability: OfdmReliability,
    /// The K assumed for the fine stage (from [`OfdmAdpParams::assumed_k`], reduced), `None`
    /// if none was given or it was refused.
    #[serde(default)]
    pub assumed_k: Option<(u64, u64)>,
    /// `symbol_rotation` rests on the assumed K, not on a measured one.
    #[serde(default)]
    pub rotation_assumed: bool,
    /// An accepted assumed K did not give the offset: the message, either "assuming K = a/b
    /// adds no precision at this SNR (competitors …)" (its uncertainty, with the competitors'
    /// spread, was not below the CP one) or "assumed K = a/b not used: no unique lattice
    /// answer" (the fine stage resolved nothing under it). The offset is then the CP value,
    /// `assumed_k` is `None` and no rotation is given.
    #[serde(default)]
    pub assumed_no_gain: Option<String>,
    /// Start of the useful part of the first whole symbol, samples into the prepared signal.
    pub timing: f64,
    /// CP correlation phase before the frequency correction, rad.
    pub phase: f64,
    /// The raw (SA) triangle was positive before the correction.
    pub positive_before: bool,
    /// Br after each iteration.
    pub iterations: Vec<f64>,
    /// Blocks of the last iteration.
    pub blocks: usize,
    /// Symbols per block used.
    pub block_symbols: usize,
    /// Symbols in the analysed fragment.
    pub symbols: usize,
    /// The CT recheck.
    pub recheck: CtCandidate,
    /// The recheck found a better (LU, LS) than requested.
    pub recheck_moved: bool,
    /// First sample (into the prepared signal) of the symbols of the CT recheck, Am and the
    /// stability test: the start, or a later window when the first symbols hold no triangle
    /// or a clearly weaker one (a preamble of a whole burst, a fading stretch, see
    /// [`recheck_start`]).
    #[serde(default)]
    pub recheck_start: usize,
    /// Warnings.
    pub warnings: Vec<String>,
}

/// Windows tried by [`recheck_start`].
const RECHECK_WINDOWS: usize = 8;
/// Am by which a later recheck window must beat the first one.
const RECHECK_MARGIN: f64 = 0.15;

/// Start of the `symbols` symbols of the CT recheck (O-10): the best of [`RECHECK_WINDOWS`]
/// windows spread over the fragment (plain Am of the candidate `(lu, lg, ls)`) when it is
/// reliable (≥ [`RELIABLE_AM`]) and beats the window at `start` by [`RECHECK_MARGIN`] (as
/// Find CT's later windows); otherwise `start`. A whole burst starts with a preamble (a
/// tone, single-carrier or partial symbols) or silence, whose CP correlation says nothing
/// about the OFDM part, and a fading stretch at the start of a selection gives a weak, barely
/// reliable triangle that a later stretch of the same signal beats.
fn recheck_start(
    z: &[Complex32],
    lu: usize,
    lg: usize,
    ls: f64,
    start: usize,
    symbols: usize,
) -> usize {
    let am = |s: usize| triangle_map(z, lu, lg, ls, s, symbols).map_or(0.0, |t| t.am);
    let first = am(start);
    let span = (symbols as f64 * ls).ceil() as usize + lu;
    let avail = z.len().saturating_sub(start);
    if avail < 2 * span {
        return start;
    }
    let step = (avail - span) / (RECHECK_WINDOWS - 1);
    let (best, a) = (1..RECHECK_WINDOWS)
        .map(|j| start + j * step)
        .map(|s| (s, am(s)))
        .fold((start, first), |b, x| if x.1 > b.1 { x } else { b });
    if a >= RELIABLE_AM && a >= first + RECHECK_MARGIN {
        best
    } else {
        start
    }
}

/// Apex of one block: fold `k` symbols of period `ls` starting at `from` (fractional),
/// 1/[`SUB`]-sample bins; the middle of the maximum plateau of `|S|`. Returns
/// `(absolute apex, |S| normalized, contrast)` (see below).
fn block_apex(
    z: &[Complex32],
    lu: usize,
    lg: usize,
    ls: f64,
    from: f64,
    k: usize,
) -> Option<(f64, f64, f64)> {
    if from < 0.0 {
        return None;
    }
    let s0 = from.floor() as usize;
    if fit_symbols(z.len(), lu, ls, s0, k) < k {
        return None;
    }
    let fo = fold(z, lu, ls, s0, k, SUB);
    let f = fo.f;
    let pw = fo.fp.iter().sum::<f64>() / (k as f64 * ls).floor().max(1.0);
    let nb = f.len();
    let w = lg * SUB;
    // Circular sliding sum of width w.
    let mut acc: C64 = (nb - w.min(nb)..nb).map(|i| f[i]).sum();
    let mut mags = Vec::with_capacity(nb);
    for j in 0..nb {
        mags.push(acc.norm());
        acc += f[j] - f[(j + nb - w.min(nb)) % nb];
    }
    let (jm, m) = mags
        .iter()
        .enumerate()
        .fold((0, -1.0), |b, (i, &v)| if v > b.1 { (i, v) } else { b });
    if m <= 0.0 {
        return None;
    }
    // Plateau around the maximum.
    let tol = m * (1.0 - 1e-9);
    let (mut lo, mut hi) = (0isize, 0isize);
    while lo > -(nb as isize) / 2
        && mags[(jm as isize + lo - 1).rem_euclid(nb as isize) as usize] >= tol
    {
        lo -= 1;
    }
    while hi < nb as isize / 2
        && mags[(jm as isize + hi + 1).rem_euclid(nb as isize) as usize] >= tol
    {
        hi += 1;
    }
    let mid = jm as f64 + (lo + hi) as f64 / 2.0;
    let norm = (k * lg) as f64 * pw;
    // Contrast of the triangle: 1 − median / maximum of the sliding sums at the window
    // positions that do not overlap the apex window (≥ LG from the apex: a CP-OFDM block
    // ≈ 1 whatever LG/LS; a block without a CP structure — steady tones, a tone comb, a
    // carrier — whose correlation at the lag LU is the same at every window position ≈ 0).
    // With fewer than LG/4 such positions (LS − 2·LG < LG/4, a CP almost half the symbol)
    // there is no reference: 1.
    let w = w.min(nb);
    let mut off: Vec<f64> = (w..=nb.saturating_sub(w))
        .map(|d| mags[(jm + d) % nb])
        .collect();
    let contrast = if off.len() * 4 < w || off.is_empty() {
        1.0
    } else {
        off.sort_by(f64::total_cmp);
        1.0 - off[off.len() / 2] / m
    };
    Some((
        s0 as f64 + mid / SUB as f64,
        if norm > 0.0 { m / norm } else { 0.0 },
        contrast,
    ))
}

/// CP correlation at the fractional lag `tau` over the CP samples of `symbols` symbols with
/// useful parts at `timing + k·ls` (inner samples of the CP only, away from its edges).
fn cp_at_lag(z: &[Complex32], lg: usize, ls: f64, timing: f64, symbols: usize, tau: f64) -> C64 {
    let mut acc = C64::new(0.0, 0.0);
    let edge = (lg / 8).min(2);
    for k in 0..symbols {
        let u = timing + k as f64 * ls;
        let a = (u - lg as f64).ceil() as isize + edge as isize;
        let b = u.floor() as isize - edge as isize;
        if a < 0 {
            continue;
        }
        if (b as f64 + tau + 17.0) as usize >= z.len() {
            break;
        }
        for n in a..b {
            acc += c64(z[n as usize]) * interp(z, n as f64 + tau).conj();
        }
    }
    acc
}

/// Tukey taper of the CP windows: the analytic signal of a real record deviates from an exact
/// CP copy mostly next to the symbol boundaries (the negative-frequency side lobes of the
/// rectangular symbols, decaying ∝ 1/distance), so the edges of the CP get little weight.
fn cp_window(i: usize, len: usize) -> f64 {
    // Tukey taper, α = 0.7 (cosine edges over 35 % of the window at each side).
    let x = (i as f64 + 0.5) / len as f64;
    let e = 0.35;
    let t = if x < e {
        x / e
    } else if x > 1.0 - e {
        (1.0 - x) / e
    } else {
        1.0
    };
    (std::f64::consts::FRAC_PI_2 * t).sin().powi(2)
}

/// Cross-spectrum of the CP and its copy `lag` samples later (inner `LG − 2·edge` samples of
/// every CP, zero-padded FFT, summed over `symbols` symbols; a fractional lag reads the copy
/// by band-limited interpolation): `arg G(f) = −θ − 2π·f·(lag − LU_frac)/SR` with
/// `θ = 2π·δ/Shift`. Bins inside `band` (normalized frequency, cycles/sample) with at least
/// 10 % of the largest |G| there are fitted by a weighted line. Returns
/// a [`PhaseFit`].
#[allow(clippy::too_many_arguments)]
fn cp_phase_fit(
    z: &[Complex32],
    lag: f64,
    lg: usize,
    ls: f64,
    timing: f64,
    symbols: usize,
    band: Option<(f64, f64)>,
) -> Option<PhaseFit> {
    use rustfft::FftPlanner;
    let edge = if lg >= 12 { 2 } else { usize::from(lg >= 6) };
    let len = lg.checked_sub(2 * edge).filter(|&l| l >= 2)?;
    let nfft = (4 * len).next_power_of_two().max(32);
    let fft = FftPlanner::<f64>::new().plan_fft_forward(nfft);
    let mut g = vec![C64::new(0.0, 0.0); nfft];
    let (mut a, mut b) = (
        vec![C64::new(0.0, 0.0); nfft],
        vec![C64::new(0.0, 0.0); nfft],
    );
    let int_lag = (lag - lag.round()).abs() < 1e-9;
    let lag_i = lag.round() as usize;
    let mut used = 0;
    for k in 0..symbols {
        let u = (timing + k as f64 * ls).round() as isize;
        let s0 = u - lg as isize + edge as isize;
        if s0 < 0 {
            continue;
        }
        let s0 = s0 as usize;
        if s0 + lag_i + len + 40 >= z.len() {
            break;
        }
        a.iter_mut().for_each(|v| *v = C64::new(0.0, 0.0));
        b.iter_mut().for_each(|v| *v = C64::new(0.0, 0.0));
        for i in 0..len {
            let w = cp_window(i, len);
            a[i] = c64(z[s0 + i]) * w;
            b[i] = if int_lag {
                c64(z[s0 + lag_i + i])
            } else {
                interp(z, (s0 + i) as f64 + lag)
            } * w;
        }
        fft.process(&mut a);
        fft.process(&mut b);
        for ((gv, av), bv) in g.iter_mut().zip(&a).zip(&b) {
            *gv += av * bv.conj();
        }
        used += 1;
    }
    if used == 0 {
        return None;
    }
    let inside = |f: f64| band.is_none_or(|(lo, hi)| f >= lo && f <= hi);
    let nf = |i: usize| super::channels::signed_bin(i, nfft) as f64 / nfft as f64;
    let max = (0..nfft)
        .filter(|&i| inside(nf(i)))
        .map(|i| g[i].norm())
        .fold(0.0, f64::max);
    if max <= 0.0 {
        return None;
    }
    // Points (normalized frequency, phase, weight) in signed-frequency order, unwrapped from
    // the strongest bin outwards.
    let mut pts: Vec<(f64, f64, f64)> = (0..nfft)
        .map(|i| (nf(i), g[i].arg(), g[i].norm()))
        .filter(|p| inside(p.0) && p.2 >= 0.1 * max)
        .collect();
    pts.sort_by(|x, y| x.0.total_cmp(&y.0));
    let im = pts
        .iter()
        .enumerate()
        .max_by(|x, y| x.1.2.total_cmp(&y.1.2))
        .map(|x| x.0)?;
    for i in im + 1..pts.len() {
        pts[i].1 = pts[i - 1].1 + wrap(pts[i].1 - pts[i - 1].1, std::f64::consts::TAU);
    }
    for i in (0..im).rev() {
        pts[i].1 = pts[i + 1].1 + wrap(pts[i].1 - pts[i + 1].1, std::f64::consts::TAU);
    }
    let weighted: Vec<(f64, f64, f64)> = pts.iter().map(|p| (p.0, p.1, p.2 * p.2)).collect();
    let (icpt, slope) = if weighted.len() >= 2 {
        let (i, s, _) = line_fit(&weighted)?;
        (i, s)
    } else {
        (weighted[0].1, 0.0)
    };
    // slope = −2π·ε (per unit normalized frequency).
    let eps = -slope / std::f64::consts::TAU;
    if eps.abs() > 1.0 {
        return None;
    }
    // Weighted residuals of the line and of a constant (slope 0) fit.
    let sw: f64 = weighted.iter().map(|p| p.2).sum();
    let mean = weighted.iter().map(|p| p.2 * p.1).sum::<f64>() / sw;
    let rss_free = weighted
        .iter()
        .map(|p| p.2 * (p.1 - icpt - slope * p.0).powi(2))
        .sum::<f64>()
        / sw;
    let rss_const = weighted
        .iter()
        .map(|p| p.2 * (p.1 - mean).powi(2))
        .sum::<f64>()
        / sw;
    Some(PhaseFit {
        eps,
        phase: wrap(icpt, std::f64::consts::TAU),
        rss_free,
        rss_const,
        n: weighted.len(),
        pad: nfft as f64 / len as f64,
    })
}

/// First and last occupied bin of `occ`. For a complex record whose channels wrap around
/// ±SR/2 (occupied bins at both ends of the spectrum with the largest empty gap inside), the
/// span continues past `LU/2` (`last ≥ LU/2` stands for `last − LU`), so its centre is the
/// centre of the channels.
fn occupied_span(occ: &super::channels::Occupancy, real: bool) -> (i64, i64) {
    let n = occ.power_db.len() as i64;
    let bins: Vec<i64> = (0..occ.occupied.len())
        .filter(|&i| occ.occupied[i])
        .map(|i| occ.bin0 + i as i64)
        .collect();
    let (Some(&first), Some(&last)) = (bins.first(), bins.last()) else {
        return (occ.first_bin, occ.last_bin);
    };
    if real || bins.len() < 2 {
        return (first, last);
    }
    // Largest gap between consecutive occupied bins vs the wrap-around gap.
    let (gap, at) = bins
        .windows(2)
        .enumerate()
        .map(|(i, w)| (w[1] - w[0], i))
        .max()
        .unwrap_or((0, 0));
    if gap > first + n - last {
        (bins[at + 1], bins[at] + n)
    } else {
        (first, last)
    }
}

/// The fine offset lattice: a candidate is compatible with a CP value when it lies within
/// this many CP uncertainties (≈ 95 %, k ≈ 2.3σ with the t quantile and the 1.15
/// calibration) of it, i.e. ≈ 3.5σ: the true candidate is missed with probability ≤ 5e-4.
/// Two compatible lattice points (closer than 3 uncertainties apart) widen the answer to
/// both or fall back to CP.
const LATTICE_WINDOW: f64 = 1.5;

/// Resolve the fine-stage lattice (see step 5 of the module docs): the M-th power residual
/// `f` (relative to the analysis shift `offset_ref`) with K = `k_` (spread `s_k`, k = 1 per
/// unit m), |m| ≤ `m_max`, against the CP hypotheses `(value, U)`. Returns the residual with
/// its uncertainty (fine + half the hull), the smallest |m| and the rotation per symbol
/// (when every compatible candidate agrees and K is exact).
#[allow(clippy::too_many_arguments)]
fn resolve_lattice(
    f: super::channels::FineOffset,
    k_: f64,
    s_k: f64,
    m_max: i64,
    cp_hyps: &[(f64, f64)],
    offset_ref: f64,
    shift: f64,
    br_: f64,
) -> Option<(super::channels::FineOffset, i64, Option<f64>)> {
    let step = br_ / (2.0 * f64::from(f.m));
    // (candidate relative to the analysis shift, m, spread k = 2)
    let mut cands: Vec<(f64, i64, f64)> = Vec::new();
    for m in -m_max..=m_max {
        let c = wrap(f.residual_hz - m as f64 * k_ * br_, step);
        let spread = 2.0 * (m as f64).abs() * br_ * s_k;
        for c in [c - step, c, c + step] {
            cands.push((c, m, spread));
        }
    }
    // Candidates compatible with the CP value of any hypothesis (value d relative to
    // the analysis shift, uncertainty u): within LATTICE_WINDOW·u of d (including
    // their spread). The answer is the hull of all compatible candidates (its centre,
    // half its width added to the uncertainty); it is used only when every hypothesis
    // has a compatible candidate and the hull is narrower than the CP uncertainty —
    // two distinct compatible lattice points fall back to CP.
    let (mut lo, mut hi, mut m_best) = (f64::INFINITY, f64::NEG_INFINITY, None::<i64>);
    let mut u_min = f64::INFINITY;
    // Rotation per symbol 2π·m·K of the channel values (mod 2π) of every compatible
    // candidate: known only with an exact K and when they all agree.
    let mut rots: Vec<f64> = Vec::new();
    for &(o, u) in cp_hyps {
        let d = wrap(o - offset_ref, shift);
        u_min = u_min.min(u);
        let mut any = false;
        for &(c, m, sp) in &cands {
            if (c - d).abs() <= LATTICE_WINDOW * u + sp {
                any = true;
                lo = lo.min(c - sp);
                hi = hi.max(c + sp);
                if m_best.is_none_or(|b| m.abs() < b.abs()) {
                    m_best = Some(m);
                }
                rots.push((m as f64 * k_).rem_euclid(1.0));
            }
        }
        if !any {
            return None;
        }
    }
    let half = 0.5 * (hi - lo);
    if half.is_nan() || half >= u_min {
        return None;
    }
    let mut g = f;
    g.residual_hz = 0.5 * (lo + hi);
    g.uncertainty_hz = f.uncertainty_hz + half;
    let r0 = rots.first().copied();
    let rot = r0
        .filter(|r0| {
            s_k == 0.0
                && rots.iter().all(|r| {
                    let d = (r - r0).rem_euclid(1.0);
                    d.min(1.0 - d) < 1e-6
                })
        })
        .map(|r| super::wrap(std::f64::consts::TAU * r, std::f64::consts::TAU));
    Some((g, m_best?, rot))
}

/// Most competitor K resolved for an assumed K (the nearest to the measured LU first).
const MAX_K_COMPETITORS: usize = 48;

/// Number of groups of consecutive symbols for the spread-based uncertainties of the CP fit:
/// 8…32, ≥ 40 symbols per group when the record allows.
fn cp_groups(symbols: usize) -> usize {
    (symbols / 40).clamp(8, 32)
}

/// 97.5 % quantile of Student's t with `dof` degrees of freedom (two-sided 95 %).
fn t975(dof: usize) -> f64 {
    const T: [f64; 10] = [12.71, 4.30, 3.18, 2.78, 2.57, 2.45, 2.36, 2.31, 2.26, 2.23];
    match dof {
        0 => f64::INFINITY,
        1..=10 => T[dof - 1],
        11..=15 => 2.16,
        16..=20 => 2.10,
        21..=30 => 2.06,
        _ => 2.03,
    }
}

/// Result of [`cp_phase_fit`].
#[derive(Debug, Clone, Copy)]
struct PhaseFit {
    /// `lag − LU_frac`.
    eps: f64,
    /// `−θ` (phase at frequency 0).
    phase: f64,
    /// Weighted mean square residual of the line fit.
    rss_free: f64,
    /// Same for a constant (slope 0, i.e. the lag taken as exact).
    rss_const: f64,
    /// Points fitted.
    n: usize,
    /// Zero-padding factor of the FFT (neighbouring points are correlated: about `n/pad`
    /// independent ones).
    pad: f64,
}

/// Fractional LU and CP phase: the cross-spectrum fit repeated with the copy read at the
/// current estimate of LU (band-limited interpolation) until the residual lag is below
/// 1e-4 sample, so the short CP window introduces no bias. Returns `(LU_frac, −θ, σ)` with
/// `σ` the standard error of `LU_frac` from 8 groups of symbols.
fn lu_and_phase(
    z: &[Complex32],
    lu: usize,
    lg: usize,
    ls: f64,
    timing: f64,
    symbols: usize,
    band: Option<(f64, f64)>,
) -> Option<(f64, f64, f64)> {
    // The integer LU of the candidate can be one sample off the true (fractional) LU: start
    // at LU, then LU ∓ 1, and keep the converged fit with the smallest residual.
    let converge = |start: f64| -> Option<(f64, f64, f64)> {
        let mut lag = start;
        let mut phase = 0.0;
        let mut rss = f64::INFINITY;
        let mut done = false;
        for it in 0..8 {
            let f = cp_phase_fit(z, lag, lg, ls, timing, symbols, band)?;
            phase = f.phase;
            rss = f.rss_free;
            let next = lag - f.eps;
            if (next - lu as f64).abs() > 2.0 {
                return None;
            }
            let small = f.eps.abs() < 1e-4;
            lag = next;
            if small && it > 0 {
                done = true;
                break;
            }
        }
        done.then_some((lag, phase, rss))
    };
    let (lag, phase) = [lu as f64, lu as f64 - 1.0, lu as f64 + 1.0]
        .iter()
        .filter_map(|&s0| converge(s0))
        .min_by(|a, b| a.2.total_cmp(&b.2))
        .map(|(l, p, _)| (l, p))?;
    // Standard error from 8…32 groups of consecutive symbols (≥ 40 symbols each when
    // possible: 8 groups give a σ that is itself uncertain by ±25 %).
    let groups = cp_groups(symbols);
    let per = symbols / groups;
    let mut sigma = f64::NAN;
    if per >= 4 {
        let e: Vec<f64> = (0..groups)
            .filter_map(|g| {
                let t = timing + (g * per) as f64 * ls;
                cp_phase_fit(z, lag, lg, ls, t, per, band).map(|r| r.eps)
            })
            .collect();
        if e.len() >= 3 {
            let m = e.iter().sum::<f64>() / e.len() as f64;
            let v = e.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (e.len() - 1) as f64;
            sigma = (v / e.len() as f64).sqrt();
        }
    }
    Some((lag, phase, sigma))
}

/// CP phase at the lag `lag` over the band (the slope is not fitted): `arg Σ G(f)`.
fn phase_at_lag(
    z: &[Complex32],
    lag: f64,
    lg: usize,
    ls: f64,
    timing: f64,
    symbols: usize,
    band: Option<(f64, f64)>,
) -> Option<f64> {
    // A fit with the slope forced to 0: the weighted mean of the unwrapped phases equals the
    // phase of the band-limited CP correlation.
    let edge = if lg >= 12 { 2 } else { usize::from(lg >= 6) };
    let len = lg.checked_sub(2 * edge).filter(|&l| l >= 2)?;
    let nfft = (4 * len).next_power_of_two().max(32);
    let fft = rustfft::FftPlanner::<f64>::new().plan_fft_forward(nfft);
    let mut g = vec![C64::new(0.0, 0.0); nfft];
    let (mut a, mut b) = (
        vec![C64::new(0.0, 0.0); nfft],
        vec![C64::new(0.0, 0.0); nfft],
    );
    let int_lag = (lag - lag.round()).abs() < 1e-9;
    let lag_i = lag.round() as usize;
    for k in 0..symbols {
        let u = (timing + k as f64 * ls).round() as isize;
        let s0 = u - lg as isize + edge as isize;
        if s0 < 0 {
            continue;
        }
        let s0 = s0 as usize;
        if s0 + lag_i + len + 40 >= z.len() {
            break;
        }
        a.iter_mut().for_each(|v| *v = C64::new(0.0, 0.0));
        b.iter_mut().for_each(|v| *v = C64::new(0.0, 0.0));
        for i in 0..len {
            let w = cp_window(i, len);
            a[i] = c64(z[s0 + i]) * w;
            b[i] = if int_lag {
                c64(z[s0 + lag_i + i])
            } else {
                interp(z, (s0 + i) as f64 + lag)
            } * w;
        }
        fft.process(&mut a);
        fft.process(&mut b);
        for ((gv, av), bv) in g.iter_mut().zip(&a).zip(&b) {
            *gv += av * bv.conj();
        }
    }
    let nf = |i: usize| super::channels::signed_bin(i, nfft) as f64 / nfft as f64;
    let sum: C64 = (0..nfft)
        .filter(|&i| band.is_none_or(|(lo, hi)| nf(i) >= lo && nf(i) <= hi))
        .map(|i| g[i])
        .sum();
    (sum.norm() > 0.0).then(|| sum.arg())
}

/// Largest denominator of a "simple" LU/LS fraction that may be snapped to (besides the Magic
/// K table).
pub const SNAP_MAX_DEN: u64 = 64;

/// Reduced fractions `p/q` with `q ≤ max_q` in `[lo, hi]`.
fn fractions_in(lo: f64, hi: f64, max_q: u64) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    for q in 1..=max_q {
        let p0 = (lo * q as f64).ceil().max(1.0) as u64;
        let p1 = (hi * q as f64).floor() as u64;
        for p in p0..=p1 {
            if p < q && super::reduce(p, q) == (p, q) {
                out.push((p, q));
            }
        }
    }
    out
}

/// LU/LS fraction to snap `lu_frac/ls` to, if any. At Fd both lengths are integers, so the
/// ratio is a fraction — but at SR ≠ Fd a measured ratio can lie near many fractions, and a
/// wrong snap biases the offset by `b·Shift·ε/LU`. A candidate is accepted only when
///
/// * it is a Magic K (`LU/LS = den/(num + den)`) or has a denominator ≤ [`SNAP_MAX_DEN`];
/// * the LU window `window` (the ±4σ hull of the fits) is narrower than `1/(4q²)` and
///   contains no other
///   fraction with a denominator ≤ `max(2q, 2·LS)` (unique among every LU/LS a formation rate
///   up to 2·SR could have, Magic K included);
/// * the CP phase fit at the snapped lag with the slope fixed at 0 is not significantly worse
///   than the free line fit at the measured lag ([`lag_fits`], F-test at 99.9 %).
#[allow(clippy::too_many_arguments)]
fn snap_ratio(
    z: &[Complex32],
    lu_frac: f64,
    window: (f64, f64),
    lg: usize,
    ls: f64,
    timing: f64,
    symbols: usize,
    band: Option<(f64, f64)>,
) -> Option<(u64, u64)> {
    if !(window.0.is_finite() && window.1.is_finite() && window.1 > window.0) {
        return None;
    }
    let (lo, hi) = (window.0 / ls, window.1 / ls);
    let w = 0.5 * (hi - lo);
    let mut cands: Vec<(u64, u64)> = super::kcalc::MAGIC_K
        .iter()
        .map(|m| super::reduce(u64::from(m.den), u64::from(m.num + m.den)))
        .filter(|&(p, q)| {
            let f = p as f64 / q as f64;
            f >= lo && f <= hi
        })
        .collect();
    if let Some(f) = simplest_fraction(lo, hi, SNAP_MAX_DEN) {
        cands.push(f);
    }
    cands.sort_by_key(|f| f.1);
    cands.dedup();
    for (p, q) in cands {
        if 2.0 * w >= 1.0 / (4.0 * (q * q) as f64) {
            continue;
        }
        // Unambiguous: no other fraction with a denominator up to 2·LS (every LU/LS possible
        // at a formation rate up to 2·SR, Magic K included) in the window.
        if fractions_in(lo, hi, (2 * q).max((2.0 * ls).ceil() as u64)) != vec![(p, q)] {
            continue;
        }
        let lag = ls * p as f64 / q as f64;
        if (lu_frac - lag).abs() <= 4.0 * LU_SYS_FLOOR
            || lag_fits(z, lu_frac, lag, lg, ls, timing, symbols, band)
        {
            return Some((p, q));
        }
    }
    None
}

/// Systematic floor of the LU measurement (k = 1), samples: clean records showed LU biased by
/// 1e-4…3e-4 sample (CIS-12 / MIL-39 at SR = Fd and ≠ Fd) while the spread of the groups was
/// ≈ 2e-5. Enters every LU window and uncertainty; a snap within 4× of it needs no F-test
/// (the F-test of a noiseless fit would reject the true lag for this bias).
const LU_SYS_FLOOR: f64 = 3e-4;

/// Systematic floor of the CP offset (k = 1), fraction of Shift: a clean CIS-12 at Fd with
/// an exact LU gave a CP value 2e-5·Shift off while the spread of the groups was ≈ 2e-6·Shift.
const CP_SYS_FLOOR: f64 = 3e-5;

/// `n/ls` (reduced) is the only plausible LU/LS within `±w/ls` of `lu/ls`: no Magic K (any
/// denominator) and no other fraction with a denominator ≤ [`SNAP_MAX_DEN`] — the fractions a
/// ratio snap could pick — lies in the window. An integer LS alone does not mean SR = Fd:
/// e.g. TANDEM (LU 256 / LG 59, a Magic K) at Fd 7875 Hz recorded at 8000 Hz has LS = 320
/// and LU = 260.06, with 256/315 next to 260/320 = 13/16. (Every fraction with a denominator
/// ≤ 2·LS would make an integer LU at Fd ambiguous at 10 dB: MIL-39, LS 162, has alternatives
/// 0.012 sample from 128 while 4σ ≈ 0.03.)
fn ratio_unique(lu: f64, w: f64, ls: f64, n: f64) -> bool {
    if !(ls >= 1.0 && n >= 1.0 && n < ls && w.is_finite()) {
        return false;
    }
    let r = lu / ls;
    let (lo, hi) = (r - w / ls, r + w / ls);
    let me = super::reduce(n as u64, ls as u64);
    let magic = super::kcalc::MAGIC_K.iter().any(|m| {
        let f = super::reduce(u64::from(m.den), u64::from(m.num + m.den));
        let v = f.0 as f64 / f.1 as f64;
        f != me && v >= lo && v <= hi
    });
    !magic && fractions_in(lo, hi, SNAP_MAX_DEN).iter().all(|&f| f == me)
}

/// `n/ls` (reduced) is the only fraction with a denominator ≤ `2·ls` (every LU/LS a formation
/// rate up to 2·SR could have, Magic K included) within `±w/ls` of `lu/ls`: the test for an
/// integer snap to count as proven.
fn ratio_unique_wide(lu: f64, w: f64, ls: f64, n: f64) -> bool {
    if !(ls >= 1.0 && n >= 1.0 && n < ls && w.is_finite()) {
        return false;
    }
    let r = lu / ls;
    let me = super::reduce(n as u64, ls as u64);
    fractions_in(r - w / ls, r + w / ls, (2.0 * ls).ceil() as u64) == vec![me]
}

/// The CP phase fit with the lag fixed at `lag` (slope 0) is not significantly worse than the
/// free line fit at the measured `lu_frac` (F-test at 99.9 %, 1 and `n/pad − 2` degrees of
/// freedom, `n/pad` the number of independent spectrum points).
#[allow(clippy::too_many_arguments)]
fn lag_fits(
    z: &[Complex32],
    lu_frac: f64,
    lag: f64,
    lg: usize,
    ls: f64,
    timing: f64,
    symbols: usize,
    band: Option<(f64, f64)>,
) -> bool {
    let (Some(free), Some(fixed)) = (
        cp_phase_fit(z, lu_frac, lg, ls, timing, symbols, band),
        cp_phase_fit(z, lag, lg, ls, timing, symbols, band),
    ) else {
        return false;
    };
    // Independent points ≈ n/pad (the zero-padded spectrum is oversampled).
    let dof = (free.n as f64 / free.pad - 2.0).max(1.0);
    let f_stat = (fixed.rss_const - free.rss_free) / (free.rss_free / dof).max(1e-300);
    f_stat <= f_crit_999(dof)
}

/// 99.9 % critical value of the F distribution with (1, `d`) degrees of freedom (≈ the
/// square of the 3.3σ two-sided t quantile). The F statistic uses the residuals of one fit
/// over correlated spectrum points and is less reliable than the σ from groups of symbols
/// (calibrated: RMS of (LU − true)/σ = 1.06 over 96 runs at Fd, 10 dB); at 95 % / 99 % it
/// refused true integer LUs 2.6σ off.
fn f_crit_999(d: f64) -> f64 {
    const T: [(f64, f64); 12] = [
        (1.0, 405_284.0),
        (2.0, 998.5),
        (3.0, 167.0),
        (4.0, 74.14),
        (5.0, 47.18),
        (6.0, 35.51),
        (8.0, 25.41),
        (10.0, 21.04),
        (15.0, 16.59),
        (20.0, 14.82),
        (30.0, 13.29),
        (60.0, 11.97),
    ];
    if d > 60.0 {
        // Linear in 1/d between 60 and ∞.
        return 10.83 + (11.97 - 10.83) * 60.0 / d;
    }
    let i = T.iter().position(|t| t.0 > d).unwrap_or(T.len() - 1).max(1);
    let (a, b) = (T[i - 1], T[i]);
    let u = ((d - a.0) / (b.0 - a.0)).clamp(0.0, 1.0);
    a.1 + (b.1 - a.1) * u
}

/// Simplest fraction `p/q` (smallest `q`, Stern–Brocot) in `[lo, hi]` ⊂ (0, 1) with
/// `q ≤ max_q`.
pub(crate) fn simplest_fraction(lo: f64, hi: f64, max_q: u64) -> Option<(u64, u64)> {
    if !(lo > 0.0 && hi < 1.0 && lo <= hi) {
        return None;
    }
    let (mut a, mut b, mut c, mut d) = (0u64, 1u64, 1u64, 1u64); // a/b < x < c/d
    loop {
        let (p, q) = (a + c, b + d);
        if q > max_q {
            return None;
        }
        let m = p as f64 / q as f64;
        if m < lo {
            a = p;
            b = q;
        } else if m > hi {
            c = p;
            d = q;
        } else {
            return Some((p, q));
        }
    }
}

/// Smallest triangle contrast of a block taken into the Br fit, and its margin under the
/// median contrast of the record's blocks (see [`significant_blocks`]).
const BLOCK_MIN_CONTRAST: f64 = 0.5;
/// See [`BLOCK_MIN_CONTRAST`].
const BLOCK_CONTRAST_MARGIN: f64 = 0.2;
/// The block jackknife's σ of the slope replaces the fit's σ only above this ratio to it.
const JACKKNIFE_RATIO: f64 = 1.5;
/// A block whose Am is under this share of the median Am of the blocks is left out.
const BLOCK_MIN_AM_SHARE: f64 = 0.25;

/// Blocks of the Br fit with a CP triangle (O-10): `(Am, contrast)` per block. A block is
/// left out when its triangle contrast (1 − median / maximum of the sliding CP sums away from
/// the apex window, see [`block_apex`]) is under
/// max([`BLOCK_MIN_CONTRAST`], median − [`BLOCK_CONTRAST_MARGIN`]) — steady tones without a
/// CP (a tone comb, a carrier) correlate the same at every window position and give ≈ 0,
/// noise ≈ 0.5…0.65, CP-OFDM blocks of a record ≈ 0.8…0.95 — or its Am is under
/// [`BLOCK_MIN_AM_SHARE`] of the median Am (noise after the end of a burst). Such a block's
/// apex is anywhere (ANgazu's HFDVL segments: a preamble block 108 samples and a noise
/// block 77…145 samples off the line). All blocks are kept when fewer than 3 would remain.
fn significant_blocks(blocks: &[(f64, f64)]) -> Vec<bool> {
    let median = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v.get(v.len() / 2).copied().unwrap_or(0.0)
    };
    let am = median(blocks.iter().map(|b| b.0).collect());
    let con = median(blocks.iter().map(|b| b.1).collect());
    let thr = BLOCK_MIN_CONTRAST.max(con - BLOCK_CONTRAST_MARGIN);
    let keep: Vec<bool> = blocks
        .iter()
        .map(|&(a, c)| c >= thr && a >= BLOCK_MIN_AM_SHARE * am)
        .collect();
    if keep.iter().filter(|&&k| k).count() < 3 {
        vec![true; blocks.len()]
    } else {
        keep
    }
}

/// Delete-a-group jackknife σ of the slope of a weighted line fit over `pts` (x ascending),
/// in min(8, n/2) contiguous groups: a slow wander of the residuals (timing wander of an HF
/// record) moves the slope more than independent residuals would, and the fit's σ misses it.
/// NaN with fewer than 3 groups.
fn jackknife_slope_sigma(pts: &[(f64, f64, f64)]) -> f64 {
    let g = (pts.len() / 2).min(8);
    if g < 3 {
        return f64::NAN;
    }
    let slopes: Vec<f64> = (0..g)
        .filter_map(|j| {
            let (a, b) = (j * pts.len() / g, (j + 1) * pts.len() / g);
            let rest: Vec<(f64, f64, f64)> = pts[..a].iter().chain(&pts[b..]).copied().collect();
            line_fit(&rest).map(|f| f.1)
        })
        .collect();
    if slopes.len() < 3 {
        return f64::NAN;
    }
    let n = slopes.len() as f64;
    let m = slopes.iter().sum::<f64>() / n;
    ((n - 1.0) / n * slopes.iter().map(|s| (s - m).powi(2)).sum::<f64>()).sqrt()
}

/// `z` with the sample spans `spans` (fractional bounds, clamped) set to 0.
fn mask_spans(z: &[Complex32], spans: &[(f64, f64)]) -> Vec<Complex32> {
    let mut out = z.to_vec();
    for &(a, b) in spans {
        let a = a.floor().max(0.0) as usize;
        let b = (b.ceil().max(0.0) as usize).min(out.len());
        if a < b {
            out[a..b].fill(Complex32::new(0.0, 0.0));
        }
    }
    out
}

/// [`line_fit`] for the other OFDM modules.
pub(crate) fn line_fit_pub(pts: &[(f64, f64, f64)]) -> Option<(f64, f64, f64)> {
    line_fit(pts)
}

/// Weighted least-squares line `y = a + b·x`; returns `(a, b, σ_b)`.
fn line_fit(pts: &[(f64, f64, f64)]) -> Option<(f64, f64, f64)> {
    let sw: f64 = pts.iter().map(|p| p.2).sum();
    if pts.len() < 2 || sw <= 0.0 {
        return None;
    }
    let mx = pts.iter().map(|p| p.2 * p.0).sum::<f64>() / sw;
    let my = pts.iter().map(|p| p.2 * p.1).sum::<f64>() / sw;
    let sxx: f64 = pts.iter().map(|p| p.2 * (p.0 - mx).powi(2)).sum();
    if sxx <= 0.0 {
        return None;
    }
    let sxy: f64 = pts.iter().map(|p| p.2 * (p.0 - mx) * (p.1 - my)).sum();
    let b = sxy / sxx;
    let a = my - b * mx;
    let res: f64 = pts
        .iter()
        .map(|p| p.2 * (p.1 - a - b * p.0).powi(2))
        .sum::<f64>()
        / sw;
    let dof = (pts.len() as f64 - 2.0).max(1.0);
    let sb = (res * pts.len() as f64 / dof / sxx * sw / pts.len() as f64).sqrt();
    Some((a, b, sb))
}

/// O-10 ADP for OFDM on the analytic signal `z` at `sr` (see the module docs). `real`: the
/// signal came from a real record (channels on positive bins).
pub fn ofdm_adp(
    z: &[Complex32],
    sr: f64,
    real: bool,
    p: &OfdmAdpParams,
    progress: Progress<'_>,
) -> Result<OfdmAdpResult, OpError> {
    if p.lu < 2 || p.lg < 1 {
        return Err(OpError::Invalid("LU ≥ 2 and LG ≥ 1 are required".into()));
    }
    let mut warnings = Vec::new();
    let ls0 = p.ls.unwrap_or((p.lu + p.lg) as f64);
    let start = p.start.min(z.len());
    // 1. Recheck CT (neighbours of the candidate) on the symbols from `rs`: `start`, unless
    // they hold no reliable triangle of the candidate (a preamble of tones / single-carrier
    // symbols, or silence, at the start of a whole burst) and a later window does.
    let rs = recheck_start(z, p.lu, p.lg, ls0, start, p.symbols);
    let mut best: Option<(usize, f64, ct::TriangleMap)> = None;
    for dlu in [0isize, -1, 1] {
        for dls in [0isize, -1, 1, -2, 2] {
            let lu = p.lu as isize + dlu;
            let ls = ls0 + dls as f64;
            if lu < 2 || ls <= lu as f64 + 1.0 {
                continue;
            }
            let lu = lu as usize;
            let lg = (ls - lu as f64).round() as usize;
            if let Some(t) = triangle_map(z, lu, lg, ls, rs, p.symbols)
                && best.as_ref().is_none_or(|b| t.am > b.2.am * 1.02)
            {
                best = Some((lu, ls, t));
            }
        }
    }
    let Some((lu, ls_r, mut tri)) = best else {
        return Err(OpError::Invalid(
            "the fragment is too short for this LS".into(),
        ));
    };
    // Apex referred to `start`.
    tri.apex = ((rs - start) as f64 + tri.apex).rem_euclid(ls_r.max(1.0));
    let recheck_moved = lu != p.lu || (ls_r - ls0).abs() > 1e-9;
    if recheck_moved {
        warnings.push(format!(
            "recheck: LU {lu}, LS {} fits better than LU {}, LS {}",
            ls_r, p.lu, ls0
        ));
    }
    let lg = (ls_r - lu as f64).round().max(1.0) as usize;
    let mut recheck = CtCandidate {
        am: tri.am,
        sr,
        lu,
        lg,
        ls: ls_r.round() as usize,
        br: sr / ls_r,
        shift: sr / lu as f64,
        k: lg as f64 / lu as f64,
        apex: tri.apex,
        phase: tri.phase,
        positive: tri.positive,
        symbols: tri.symbols,
        ls_frac: ls_r,
    };
    // Am as Find CT reports it (the plain triangle Am is kept as `am_triangle`).
    let am_triangle = tri.am;
    {
        let mut rc = recheck;
        ct::refine_candidate(z, rs, &mut rc);
        recheck.am = rc.am;
    }
    if progress(0.1).is_break() {
        return Err(OpError::Cancelled);
    }
    // 2. Exact Br.
    let mut ls = ls_r;
    let total = fit_symbols(z.len(), lu, ls, start, usize::MAX);
    let mut block = p.block.max(MIN_BLOCK);
    if total / block < 3 {
        block = (total / 3).max(MIN_BLOCK);
    }
    let mut apex0 = start as f64 + tri.apex;
    let mut iterations = Vec::new();
    let mut sigma_ls = f64::NAN;
    // σ_LS is the jackknife's (it covers correlated apex errors: no extra factor below).
    let mut ls_jackknife = false;
    let mut nblocks = 0;
    // Sample spans of the blocks left out of the fit (no CP triangle), of the last iteration.
    let mut excluded: Vec<(f64, f64)> = Vec::new();
    let its = p.iterations.clamp(1, 6);
    if total / block >= 3 {
        for it in 0..its {
            let nb = fit_symbols(z.len(), lu, ls, start, usize::MAX) / block;
            // (block index, window start, apex − prediction, Am, contrast)
            let mut raw = Vec::with_capacity(nb);
            for b in 0..nb {
                let f = 0.1 + 0.6 * (it as f32 + b as f32 / nb.max(1) as f32) / its as f32;
                if progress(f).is_break() {
                    return Err(OpError::Cancelled);
                }
                // Block centred on the predicted apex (far from the fold's wrap point).
                let pred = apex0 + (b * block) as f64 * ls;
                let from = pred - ls / 2.0;
                let from = if from < start as f64 { from + ls } else { from };
                let Some((a, am, con)) = block_apex(z, lu, lg, ls, from, block) else {
                    continue;
                };
                raw.push((b, from, wrap(a - pred, ls), am, con));
            }
            let keep = significant_blocks(&raw.iter().map(|r| (r.3, r.4)).collect::<Vec<_>>());
            let mut pts = Vec::with_capacity(raw.len());
            let mut prev: Option<f64> = None;
            excluded.clear();
            for (r, k) in raw.iter().zip(&keep) {
                if !k {
                    excluded.push((r.1, r.1 + block as f64 * ls));
                    continue;
                }
                let d = match prev {
                    Some(q) => q + wrap(r.2 - q, ls),
                    None => r.2,
                };
                prev = Some(d);
                pts.push(((r.0 * block) as f64, d, r.3 * r.3));
            }
            if let Some((a, slope, sb)) = line_fit(&pts) {
                ls += slope;
                apex0 += a;
                // The residuals of an HF record wander (multipath timing, fading) and are not
                // independent: a block jackknife of the slope replaces the fit's σ when it is
                // clearly larger (its own scatter with 8 groups is ≈ ±30 %).
                let jk = jackknife_slope_sigma(&pts);
                ls_jackknife = jk > JACKKNIFE_RATIO * sb;
                sigma_ls = if ls_jackknife { jk } else { sb };
                nblocks = pts.len();
            }
            iterations.push(sr / ls);
            let f = 0.1 + 0.6 * (it + 1) as f32 / its as f32;
            if progress(f).is_break() {
                return Err(OpError::Cancelled);
            }
        }
        if !excluded.is_empty() {
            warnings.push(format!(
                "{} of {} blocks hold no CP triangle (a preamble, steady tones, noise) and were \
                 left out of Br and the CP fit",
                excluded.len(),
                excluded.len() + nblocks
            ));
        }
    } else {
        warnings.push(format!(
            "only {total} symbols: Br is not refined (at least {} needed)",
            3 * MIN_BLOCK
        ));
    }
    let ls_factor = if ls_jackknife { 1.0 } else { 1.25 };
    let apex0 = start as f64 + (apex0 - start as f64).rem_euclid(ls);
    // First whole symbol: its CP must start inside the fragment.
    let timing = if apex0 - (lg as f64) < start as f64 {
        apex0 + ls
    } else {
        apex0
    };
    let nsym = fit_symbols(z.len(), lu, ls, timing.floor() as usize, usize::MAX);
    // The blocks without a CP triangle are left out of the rest of ADP (the CP phase fit, the
    // channels, the fine offset): their samples are zeroed in a work copy.
    let masked: Vec<Complex32>;
    let z: &[Complex32] = if excluded.is_empty() {
        z
    } else {
        masked = mask_spans(z, &excluded);
        &masked
    };
    // 3–4. Fractional LU and offset from the CP cross-spectrum: a first pass over all bins,
    // then the fit restricted to the occupied channels (noise-only bins and the band edges
    // near 0 Hz / SR/2 of a real record do not take part), iterated at the fractional lag.
    // δ is the position of the channels relative to the grid b·Shift, so an error ε of LU
    // moves it by b·Shift·ε/LU: when LU_frac is an integer within its uncertainty (the record
    // is at Fd, or at a rate where LU happens to be an integer) it is snapped to it and the
    // phase taken at the integer lag.
    let use_sym = nsym.min(5000);
    // If the CP phase fit does not converge, LU is not known better than ±1 sample: the
    // offset then gets the corresponding (large) uncertainty instead of a silent integer LU.
    let first = lu_and_phase(z, lu, lg, ls, timing, use_sym, None);
    let mut lu_unknown = first.is_none();
    let (lu0, ph0, _) = first.unwrap_or_else(|| {
        (
            lu as f64,
            cp_at_lag(z, lg, ls, timing, use_sym, lu as f64).arg(),
            f64::NAN,
        )
    });
    let off0 = wrap(-ph0 / std::f64::consts::TAU * (sr / lu0), sr / lu0);
    let occ0 = super::channels::occupancy(
        z,
        sr,
        lu,
        Some(lu0),
        ls,
        timing,
        off0,
        nsym.min(200),
        real,
        p.band,
        lg,
    );
    let (span_first, span_last) = occupied_span(&occ0, real);
    let band = (occ0.channels > 0).then(|| {
        let bw = 1.0 / lu0;
        let (mut lo, mut hi) = (
            span_first as f64 * bw - 0.5 * bw + off0 / sr,
            span_last as f64 * bw + 0.5 * bw + off0 / sr,
        );
        if !real && (lo < -0.5 + bw || hi > 0.5 - bw) {
            // Complex record whose channels reach ±SR/2 (they wrap around): the channels at
            // the edge are aliased (their fractional-lag copy does not follow the phase model)
            // and left out if enough remain.
            let (l2, h2) = (lo.max(-0.5 + bw), hi.min(0.5 - bw));
            if h2 - l2 >= 4.0 * bw {
                (lo, hi) = (l2, h2);
            }
        }
        if real {
            // Channels within 3 bins of 0 Hz / SR/2 are distorted by the analytic filter and
            // the record's own band edge: left out if enough channels remain.
            let (l2, h2) = (lo.max(3.0 * bw), hi.min(0.5 - 3.0 * bw));
            if h2 - l2 >= 4.0 * bw {
                (lo, hi) = (l2, h2);
            }
        }
        (lo, hi)
    });
    // Channels near the H band edges: the band filter cuts their spectra (the side lobes of
    // the rectangular symbols) with a long impulse response, so their CP is not an exact copy
    // and they bias the slope (LU) of the fit. Channels within EDGE_BINS_TRY bins of the H band
    // edges are left out when enough remain; the difference to the fit over all occupied
    // channels is kept as a systematic uncertainty of LU.
    let inner = band.and_then(|(lo, hi)| {
        let (hlo, hhi) = p.band?;
        let bw = 1.0 / lu0;
        // The widest margin that keeps ≥ 4 bins and ≥ half of the occupied band (few
        // channels, e.g. 12 in a tight H band: at least the channels cut by the edge go).
        EDGE_BINS_TRY.iter().find_map(|&e| {
            let (l2, h2) = (
                lo.max(hlo.min(hhi) / sr + e * bw),
                hi.min(hlo.max(hhi) / sr - e * bw),
            );
            (h2 - l2 >= (4.0 * bw).max(0.5 * (hi - lo)) && (l2 > lo || h2 < hi)).then_some((l2, h2))
        })
    });
    let all = lu_and_phase(z, lu, lg, ls, timing, use_sym, band);
    lu_unknown = lu_unknown && all.is_none();
    let (lu_all, ph_all, sigma_all) = all.unwrap_or((lu0, ph0, f64::NAN));
    let inner_fit = inner.and_then(|b| lu_and_phase(z, lu, lg, ls, timing, use_sym, Some(b)));
    let (mut lu_frac, mut phase, sigma, lu_sys) = match inner_fit {
        Some((l, ph, sg)) => (l, ph, sg, (l - lu_all).abs()),
        None => (lu_all, ph_all, sigma_all, 0.0),
    };
    // The LU fits the snap windows are built from (LU, σ with the floor): with the H band edge
    // channels left out, the inner fit and the fit over all occupied channels (each may carry
    // a bias the other does not: the inner one from fewer channels, the other from the edge
    // channels — CIS-12 with a cut top channel 6.9σ, test2 at Fd 7.1σ off the true integer);
    // without, the one fit.
    let stat = |s: f64| if s.is_finite() { s } else { 0.0 }.hypot(LU_SYS_FLOOR);
    let mut fits: Vec<(f64, f64)> = Vec::new();
    if let Some((l, _, sg)) = inner_fit {
        fits.push((l, stat(sg)));
    }
    if all.is_some() || fits.is_empty() {
        fits.push((lu_all, stat(sigma_all)));
    }
    // Plausible LU: the hull of the fits' ±kσ windows (each fit's own window, and everything
    // between them). It replaces one window ±k·hypot(σ, lu_sys) around the inner fit, which
    // scaled the measured difference by the coverage factor and refused a correct unique K on
    // a real HF modem (±0.096 sample reached the next fraction 0.0999 sample away); without an
    // H band it is that window (lu_sys = 0).
    let hull = |k: f64| {
        fits.iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), f| {
                (a.min(f.0 - k * f.1), b.max(f.0 + k * f.1))
            })
    };
    let band = inner.or(band);
    let lu_measured = lu_frac;
    // Snap: (1) LU to an integer within 4σ when LS is an integer too (takes precedence: at Fd
    // LU is an integer), else
    // (2) LU/LS to an unambiguous fraction (see `snap_ratio`) — and then to an integer if
    // that LU is within 4σ of one. Each snap must pass the F-test of `lag_fits`.
    let mut k_frac = None;
    // An integer LU only exists when LS is an integer too (the record is at Fd or an integer
    // multiple of it): LS within 3σ of an integer (σ of the Br refinement, at least 1e-6·LS).
    let ls_integer = (ls - ls.round()).abs()
        <= (3.0 * if sigma_ls.is_finite() { sigma_ls } else { 0.0 }).max(1e-6 * ls);
    // An integer LS does not imply SR = Fd (any SR = n·Br gives one, with a fractional LU):
    // the integer LU must also be the only LU/LS fraction (denominator ≤ 2·LS, Magic K
    // included) within ±4σ of the measured ratio (`ratio_unique`).
    let sig_all = if sigma.is_finite() { sigma } else { 0.0 }
        .hypot(lu_sys)
        .hypot(LU_SYS_FLOOR);
    let (h_lo, h_hi) = hull(4.0);
    let (h_c, h_w) = (0.5 * (h_lo + h_hi), 0.5 * (h_hi - h_lo));
    let int_near = |x: f64| {
        let n = x.round();
        (ls_integer
            && sigma.is_finite()
            && sigma > 0.0
            && n >= 2.0
            && n >= h_lo
            && n <= h_hi
            && ratio_unique(h_c, h_w, ls.round(), n)
            && ((lu_measured - n).abs() <= 4.0 * LU_SYS_FLOOR
                || lag_fits(z, lu_frac, n, lg, ls, timing, use_sym, band)))
        .then_some(n)
    };
    // LU error left after a snap (k = 1), `None` when there was no snap. An integer snap is
    // certain when the neighbouring integers are ≥ 6 combined σ (statistical and lu_sys) away
    // from the measured LU: then LU is exact. A ratio snap ties LU to LS: its error is
    // LU/LS·σ_LS (× `ls_factor`, see `ls_term` below).
    let mut snap_eps: Option<f64> = None;
    let (h6_lo, h6_hi) = hull(6.0);
    let int_certain = |n: f64| n - 1.0 < h6_lo && n + 1.0 > h6_hi;
    // An integer snap is proven (K exact, LU exact) only when n/LS is also the only fraction
    // with a denominator ≤ 2·LS in the ±4σ window (`ratio_unique_wide`): `ratio_unique` keeps
    // an integer LU at Fd usable at 10 dB, but SR = n·Br with a non-Magic K (e.g. 33/128 at
    // 200·Br: LU 159.006) also gives an integer LS and an integer-looking LU. Unproven, the
    // integer is used as LU with its distance to the measurement as the LU error.
    let mut k_proven = false;
    let int_proven = |n: f64| int_certain(n) && ratio_unique_wide(h_c, h_w, ls.round(), n);
    if let Some(n) = int_near(lu_frac) {
        if let Some(ph) = phase_at_lag(z, n, lg, ls, timing, use_sym, band) {
            if int_proven(n) {
                snap_eps = Some(0.0);
                k_proven = true;
            } else {
                snap_eps = Some((n - lu_measured).abs().hypot(sig_all));
            }
            lu_frac = n;
            phase = ph;
            let lsr = ls.round();
            if (ls - lsr).abs() < 1e-3 && lsr > n {
                k_frac = Some(super::reduce(lsr as u64 - n as u64, n as u64));
            }
        }
    } else if let Some((p_, q)) =
        snap_ratio(z, lu_frac, (h_lo, h_hi), lg, ls, timing, use_sym, band)
    {
        let cand = ls * p_ as f64 / q as f64;
        let int = int_near(cand);
        let cand = int.unwrap_or(cand);
        if let Some(ph) = phase_at_lag(z, cand, lg, ls, timing, use_sym, band) {
            // `snap_ratio` already required uniqueness among denominators ≤ max(2q, 2·LS).
            k_proven = true;
            snap_eps = if int.is_some_and(int_certain) {
                Some(0.0)
            } else if sigma_ls.is_finite() {
                Some(ls_factor * sigma_ls * cand / ls)
            } else {
                None
            };
            lu_frac = cand;
            phase = ph;
            k_frac = Some(super::reduce(q - p_, p_));
        }
    }
    let lu_integer = (lu_frac - lu_frac.round()).abs() < 1e-9;
    // The integer LU of the FFT and of the report follows the CP fit when that settled on
    // another integer than the recheck (article415: the triangle preferred LU 59 by a hair,
    // the CP fit gives exactly 60.0000; LU and LG must not contradict LU_frac).
    // Only when the fit is sharp (σ < 0.25 sample) or LU was snapped.
    let (lu, lg) = if !lu_unknown
        && (snap_eps.is_some() || (sigma.is_finite() && sigma < 0.25))
        && lu_frac.is_finite()
        && lu_frac.round() >= 2.0
        && (lu_frac.round() - lu as f64).abs() >= 1.0
    {
        let nlu = lu_frac.round() as usize;
        let nlg = (ls - lu_frac).round().max(1.0) as usize;
        warnings.push(format!(
            "the CP fit gives LU {lu_frac:.4}: LU {nlu}, LG {nlg} (the triangle preferred LU {lu})"
        ));
        (nlu, nlg)
    } else {
        (lu, lg)
    };
    if progress(0.9).is_break() {
        return Err(OpError::Cancelled);
    }
    let shift = sr / lu_frac;
    // Uncertainty of the CP offset (≈ 95 %): spread of the CP phase over 8…32 groups of
    // symbols, combined with the effect of the LU uncertainty, × the Student t quantile.
    // An error of LU moves δ by b·Shift·ε/LU (b = the centre bin of the channels). After a
    // certain integer snap or a ratio snap ε is `snap_eps`; otherwise the larger of σ and the
    // distance an uncertain snap moved LU, combined with lu_sys (the fit over all channels
    // differs from the one without the H band edge channels by lu_sys: a systematic part).
    let b_c = 0.5 * (span_first + span_last) as f64;
    // (offset, uncertainty) of the CP value at the lag `lag` with an LU error `eps`.
    let cp_value = |lag: f64, eps: f64| -> Option<(f64, f64)> {
        let sh = sr / lag;
        let off = wrap(
            -phase_at_lag(z, lag, lg, ls, timing, use_sym, band)? / std::f64::consts::TAU * sh,
            sh,
        );
        let groups = cp_groups(use_sym);
        let per = use_sym / groups;
        let ph: Vec<f64> = (0..groups)
            .filter(|_| per >= 4)
            .filter_map(|g| {
                let t = timing + (g * per) as f64 * ls;
                phase_at_lag(z, lag, lg, ls, t, per, band)
            })
            .collect();
        if ph.len() < 3 {
            return Some((off, f64::NAN));
        }
        let m = ph
            .iter()
            .map(|p| C64::from_polar(1.0, *p))
            .sum::<C64>()
            .arg();
        let v = ph
            .iter()
            .map(|p| wrap(p - m, std::f64::consts::TAU).powi(2))
            .sum::<f64>()
            / (ph.len() - 1) as f64;
        let s_phase = (v / ph.len() as f64).sqrt() * sh / std::f64::consts::TAU;
        let s_lu = b_c.abs() * sh * eps / lag;
        // k = the 97.5 % Student t quantile of the groups' degrees of freedom (≈ 2). The
        // spread of the groups underestimates the error of the whole-record value by ≈ 1.14
        // (RMS of error/σ over 2 × 40 seeds, test2-like Gaussian / QAM-64 data at SR = Fd
        // 20 dB and SR ≠ Fd 10 dB): a factor 1.15 is applied.
        let s_sys = CP_SYS_FLOOR * sh;
        Some((
            off,
            1.15 * t975(ph.len() - 1) * s_phase.hypot(s_lu).hypot(s_sys),
        ))
    };
    let eps_meas = if lu_unknown {
        1.0
    } else if let Some(e) = snap_eps {
        e
    } else {
        if sigma.is_finite() { sigma } else { 0.0 }
            .max((lu_frac - lu_measured).abs())
            .hypot(lu_sys)
            .hypot(LU_SYS_FLOOR)
    };
    // Without a snap while LS is an integer, the integer LU may still be the true one (the
    // snap tests refused it): the distance to it counts as well in the reported uncertainty,
    // and the fine stage below has to agree under both hypotheses.
    let int_alt = (ls_integer && snap_eps.is_none() && !lu_unknown && !lu_integer)
        .then(|| lu_frac.round())
        .filter(|n| *n >= 2.0 && sigma.is_finite() && *n >= h6_lo && *n <= h6_hi);
    let int_dist = if ls_integer && snap_eps.is_none() && !lu_unknown {
        (lu_frac - lu_frac.round()).abs()
    } else {
        0.0
    };
    let (offset_coarse_hz, offset_coarse_unc_hz) = {
        let off = wrap(-phase / std::f64::consts::TAU * shift, shift);
        let eps = if int_dist > 0.0 {
            eps_meas.max(int_dist.hypot(lu_sys))
        } else {
            eps_meas
        };
        (off, cp_value(lu_frac, eps).map_or(f64::NAN, |v| v.1))
    };
    // Assumed K (O-11 / O-23, e.g. a Magic K picked by the user): LU = LS/(1 + K) exactly under
    // the assumption; refused when the measured LU disagrees by more than 4σ.
    let assumed: Option<((u64, u64), f64, f64)> = p.assumed_k.and_then(|(n, d)| {
        if n == 0 || d == 0 {
            warnings.push(format!(
                "assumed K = {n}/{d} ignored: not a positive fraction"
            ));
            return None;
        }
        let (n, d) = super::reduce(n, d);
        let ka = n as f64 / d as f64;
        let lag = ls / (1.0 + ka);
        if (lag - lu_measured).abs() <= 4.0 * sig_all {
            Some(((n, d), ka, lag))
        } else {
            warnings.push(format!(
                "assumed K = {n}/{d} refused: it implies LU {lag:.4}, measured {lu_measured:.4} \
                 (more than 4σ = {:.4} apart)",
                4.0 * sig_all
            ));
            None
        }
    });
    // CP hypotheses for the fine stage: the measured LU (without the integer alternative), and
    // the integer LU (exact under that hypothesis) when it is plausible; with an assumed K the
    // CP value at LU = LS/(1 + K) alone.
    let cp_hyps: Vec<(f64, f64)> = if let Some((_, _, lag)) = assumed {
        let eps = if sigma_ls.is_finite() {
            ls_factor * sigma_ls * lag / ls
        } else {
            0.0
        };
        cp_value(lag, eps).into_iter().collect()
    } else if int_dist > 0.0 {
        let mut h = vec![(
            offset_coarse_hz,
            cp_value(lu_frac, eps_meas).map_or(f64::NAN, |v| v.1),
        )];
        if let Some(v) = int_alt.and_then(|n| cp_value(n, lu_sys)) {
            h.push(v);
        }
        h
    } else {
        vec![(offset_coarse_hz, offset_coarse_unc_hz)]
    };
    // 4b. Fine offset from the channel values (blind, M-th power or pilots).
    let mut cpar = super::channels::ChannelParams::new(lu, lg, ls, timing);
    cpar.offset_hz = offset_coarse_hz;
    cpar.lu_frac = Some(assumed.map_or(lu_frac, |a| a.2));
    cpar.band = p.band;
    cpar.max_symbols = nsym.min(3000);
    // The rotation is known modulo Br/(2M): take the representative nearest to 0.
    let near0 = |mut f: super::channels::FineOffset| {
        let step = sr / ls / (2.0 * f64::from(f.m));
        f.residual_hz = wrap(f.residual_hz, step);
        f
    };
    let fine_pair = super::channels::analyze_channels(z, sr, real, &cpar, &sa_dsp::no_progress)
        .ok()
        .and_then(|a| a.fine_offset_with_alt())
        .map(|(f, alt)| (near0(f), alt.map(near0)));
    // K of the lattice (below): exact only when snapped (the snaps require an unambiguous
    // fraction); else the measured K, whose error spreads the candidate of m by 2|m|·Br·σ_K
    // (k = 2). No Magic K or simple fraction is assumed without a snap.
    let lattice_k: Option<(f64, f64, i64)> = {
        let k_meas = (ls - lu_measured) / lu_measured;
        let s_k_meas = sig_all / lu_measured * (1.0 + k_meas);
        match (assumed, k_frac) {
            // Assumed K: exact under the assumption.
            (Some(((_, d), ka, _)), _) => {
                Some((ka, 0.0, (d as i64 / 2).clamp(1, (lu as i64 / 2).max(1))))
            }
            // Unproven snap: the snapped K, spread by its distance to the measured K.
            (None, Some((n, d))) if !k_proven => {
                let k_s = n as f64 / d as f64;
                Some((
                    k_s,
                    s_k_meas.max((k_s - k_meas).abs()),
                    (lu as i64 / 2).max(1),
                ))
            }
            (None, Some((n, d))) => Some((
                n as f64 / d as f64,
                0.0,
                // m and m ± d give the same candidate (m·K·Br then differs by n·Br, a
                // multiple of the step): |m| ≤ d/2 covers all.
                (d as i64 / 2).clamp(1, (lu as i64 / 2).max(1)),
            )),
            (None, None) if sigma.is_finite() => Some((
                k_meas,
                s_k_meas,
                // The modem's own DC may be anywhere: m modulo LU (m and m ± LU give the
                // same candidate, LU·K·Br = LG·Br being a multiple of the step).
                (lu as i64 / 2).max(1),
            )),
            (None, None) => None,
        }
    };
    // The fixed pilots and the pilot track disagree (one of them is wrong): the one with a
    // lattice candidate inside the CP value's window when exactly one has, else the fixed
    // pilots; both cover each other's value already (see
    // `ChannelAnalysis::fine_offset_with_alt`). The window is the lattice's own
    // (LATTICE_WINDOW·U, U at k = 2, see `resolve_lattice`): with U alone a track 2…3σ from
    // the CP value lost to a fixed pilot far outside, which the lattice then refused, and the
    // CP value stood with an uncertainty that missed the truth (120 bursts with a fading
    // pilot turning 0.15 / 0.3 Hz, 18 dB: CP answers more than 2σ off 6 of 14 → 2 of 10;
    // the CP value itself is 2σ-off in 7 of 120 either way).
    let mut fine_disagree: Option<String> = None;
    let fine_raw = fine_pair.map(|(o, alt)| {
        let Some(t) = alt else {
            return o;
        };
        let br_ = sr / ls;
        let near_cp = |f: &super::channels::FineOffset| {
            let Some((k_, s_k, m_max)) = lattice_k else {
                return false;
            };
            let step = br_ / (2.0 * f64::from(f.m));
            let Some(&(c0, u0)) = cp_hyps.first() else {
                return false;
            };
            let d = wrap(c0 - offset_coarse_hz, shift);
            (-m_max..=m_max).any(|m| {
                let c = wrap(f.residual_hz - m as f64 * k_ * br_, step);
                let spread = 2.0 * (m as f64).abs() * br_ * s_k;
                [c - step, c, c + step]
                    .iter()
                    .any(|c| (c - d).abs() <= LATTICE_WINDOW * u0 + spread)
            })
        };
        let use_track = near_cp(&t) && !near_cp(&o);
        let diff = wrap(t.residual_hz - o.residual_hz, br_ / 2.0).abs();
        fine_disagree = Some(format!(
            "the fixed pilot and the pilot track differ by {diff:.3} Hz (drifting offset or a \
             faded pilot); the {} is used, its uncertainty covers both",
            if use_track {
                "pilot track (it agrees with the CP value)"
            } else {
                "fixed pilot"
            }
        ));
        if use_track { t } else { o }
    });
    let mut fine = fine_raw
        // A rotation per symbol also comes from where the modem's channels were placed:
        // channels m bins off the modem's own grid rotate by 2π·m·K per symbol (an arbitrary
        // receiver LO puts the grid anywhere), so the M-th power measures
        // r = (δ + m·K·Br) mod step. The candidates δ_c = r − m·K·Br + j·step (integers m, j;
        // K exact when snapped, else measured with its uncertainty growing with |m|) form a
        // lattice; the candidates compatible with the CP value give the answer when they
        // agree (see LATTICE_WINDOW).
        .and_then(|f| {
            if !f.residual_hz.is_finite() || cp_hyps.iter().any(|h| !h.1.is_finite()) {
                return None;
            }
            let br_ = sr / ls;
            let (k_, s_k, m_max) = lattice_k?;
            resolve_lattice(f, k_, s_k, m_max, &cp_hyps, offset_coarse_hz, shift, br_)
        });
    // The disagreement matters only when the fine value is used (else the CP value stands).
    if let (Some(w), Some(_)) = (fine_disagree, fine.as_ref()) {
        warnings.push(w);
    }
    // An assumed K the data cannot tell from others: every competitor fraction (a Magic K or
    // LU/LS with a denominator ≤ 2·LS) whose implied LU lies within ±4σ of the measured one is
    // resolved too; when their answers (offset or rotation) differ, the uncertainty covers the
    // spread and the rotation is unknown — the user still gets the assumed K's estimate.
    // Names of the competitors resolved (for the warnings below).
    let mut competitors: Option<String> = None;
    if let (Some(((an, ad), _, alag)), Some(fr), Some((g, _, rot))) =
        (assumed, fine_raw, fine.as_mut())
    {
        let r0 = lu_measured / ls;
        let w = 4.0 * sig_all / ls;
        let mut ratios = fractions_in(r0 - w, r0 + w, (2.0 * ls).ceil() as u64);
        for m in super::kcalc::MAGIC_K {
            let f = super::reduce(u64::from(m.den), u64::from(m.num + m.den));
            let v = f.0 as f64 / f.1 as f64;
            if v >= r0 - w && v <= r0 + w && !ratios.contains(&f) {
                ratios.push(f);
            }
        }
        let a_k = (an, ad);
        // Closest competitors first (at most MAX_K_COMPETITORS resolved).
        let mut comps: Vec<(u64, u64)> = ratios
            .into_iter()
            .filter(|&(p_, q)| p_ > 0 && p_ < q)
            .map(|(p_, q)| super::reduce(q - p_, p_))
            .filter(|&k| k != a_k)
            .collect();
        // Magic K first (named in the warning), then the nearest to the measured LU.
        let is_magic = |k: &(u64, u64)| {
            super::kcalc::MAGIC_K
                .iter()
                .any(|m| super::reduce(u64::from(m.num), u64::from(m.den)) == *k)
        };
        comps.sort_by(|x, y| {
            let d = |k: &(u64, u64)| (ls / (1.0 + k.0 as f64 / k.1 as f64) - lu_measured).abs();
            is_magic(y).cmp(&is_magic(x)).then(d(x).total_cmp(&d(y)))
        });
        comps.dedup();
        if !comps.is_empty() {
            let main = offset_coarse_hz + g.residual_hz;
            let u_main = cp_hyps.first().map_or(f64::NAN, |h| h.1);
            let eps = if sigma_ls.is_finite() {
                ls_factor * sigma_ls * alag / ls
            } else {
                0.0
            };
            let mut spread = 0.0f64;
            let mut rot_agree = rot.is_some();
            for &(cn, cd) in comps.iter().take(MAX_K_COMPETITORS) {
                let ck = cn as f64 / cd as f64;
                let Some(h) = cp_value(ls / (1.0 + ck), eps) else {
                    continue;
                };
                let h = (h.0, if h.1.is_finite() { h.1 } else { u_main });
                let m_max = (cd as i64 / 2).clamp(1, (lu as i64 / 2).max(1));
                if let Some((gc, _, rc)) =
                    resolve_lattice(fr, ck, 0.0, m_max, &[h], offset_coarse_hz, shift, sr / ls)
                {
                    let ans = offset_coarse_hz + gc.residual_hz;
                    // Only answers the unconditional CP value allows (any K) count.
                    if wrap(ans - offset_coarse_hz, shift).abs()
                        > LATTICE_WINDOW * offset_coarse_unc_hz + gc.uncertainty_hz
                    {
                        continue;
                    }
                    let d = wrap(ans - main, shift).abs();
                    spread = spread.max(d + gc.uncertainty_hz);
                    let same_rot = match (*rot, rc) {
                        (Some(a), Some(b)) => wrap(a - b, std::f64::consts::TAU).abs() < 1e-6,
                        _ => false,
                    };
                    rot_agree &= same_rot;
                }
            }
            let names: Vec<String> = comps
                .iter()
                .take(3)
                .map(|(a, b)| format!("{a}/{b}"))
                .collect();
            let more = comps.len().saturating_sub(3);
            competitors = Some(format!(
                "{}{}",
                names.join(", "),
                if more > 0 {
                    format!(" and {more} more")
                } else {
                    String::new()
                }
            ));
            if spread > g.uncertainty_hz {
                g.uncertainty_hz = spread;
            }
            if !rot_agree {
                *rot = None;
            }
        }
    }
    // An error of LS rotates bin b by 2π·b·ε/LU per symbol, which the fine stage reads as an
    // offset of ≈ b·Shift·ε/LS (b = the centre bin of the channels). σ_LS of the block fit is
    // ≈ 1.2× too small in the seed sweeps (correlated apex errors): a factor 1.25 is applied
    // (`ls_factor`; 1 when σ_LS is the jackknife's, which covers them).
    let ls_term = if sigma_ls.is_finite() {
        ls_factor * b_c.abs() * shift * sigma_ls / ls
    } else {
        0.0
    };
    // An assumed K is used only when it tightens the offset: when its uncertainty (with the
    // competitors' spread) is not below the unconditional CP one, the CP value stays the
    // headline and the rotation is dropped (e.g. large-denominator K at 10–20 dB); likewise
    // when the lattice gave no unique answer under it.
    let mut assumed_no_gain = None;
    if let Some((k_a, _, _)) = assumed {
        let u_assumed = fine.map(|(g, _, _)| g.uncertainty_hz.hypot(2.0 * ls_term));
        if let Some(msg) =
            assumed_k_unused(k_a, u_assumed, offset_coarse_unc_hz, competitors.as_deref())
        {
            warnings.push(msg.clone());
            assumed_no_gain = Some(msg);
            fine = None;
        } else if let Some(c) = &competitors {
            warnings.push(format!(
                "the data cannot distinguish K = {}/{} from {c} at this SNR",
                k_a.0, k_a.1
            ));
        }
    }
    let symbol_rotation = fine.and_then(|f| f.2);
    let (offset_hz, offset_unc_hz, offset_method) = match fine.map(|f| (f.0, f.1)) {
        Some((f, m)) => (
            wrap(offset_coarse_hz + f.residual_hz, shift),
            (f.uncertainty_hz).hypot(2.0 * ls_term),
            {
                let assume = assumed.map_or(String::new(), |((n, d), _, _)| {
                    format!(", assuming K = {n}/{d}")
                });
                if f.pilots {
                    format!("pilots (lattice m = {m}{assume})")
                } else {
                    format!("M-th power, M = {} (lattice m = {m}{assume})", f.m)
                }
            },
        ),
        None => (offset_coarse_hz, offset_coarse_unc_hz, "CP".to_string()),
    };
    // Numerical floor (a clean record would report exactly 0): 1e-5·Shift.
    // NaN (unknown) stays NaN.
    let floor = |u: f64| if u < 1e-5 * shift { 1e-5 * shift } else { u };
    let offset_unc_hz = floor(offset_unc_hz);
    let offset_coarse_unc_hz = floor(offset_coarse_unc_hz);
    if progress(0.95).is_break() {
        return Err(OpError::Cancelled);
    }
    // 5. Channels.
    let occ = super::channels::occupancy(
        z,
        sr,
        lu,
        Some(lu_frac),
        ls,
        timing,
        offset_hz,
        nsym.min(200),
        real,
        p.band,
        lg,
    );
    let br = sr / ls;
    let br_unc = if sigma_ls.is_finite() {
        br * sigma_ls / ls
    } else {
        f64::NAN
    };
    // Reliability of the OFDM structure: Am (as Find CT) and the stability of the triangle at
    // the exact LS.
    let stable = ct::stability(z, lu, lg, ls, rs, p.symbols).map(|s| s.stable);
    let reliability = OfdmReliability::from_am(recheck.am, stable);
    let reliable = reliability == OfdmReliability::Reliable;
    if let Some(msg) = reliability.message(recheck.am) {
        warnings.insert(0, msg);
    }
    let _ = progress(1.0);
    // Channel b sits at b·Shift (fractional LU) + offset.
    let fbin = |b: i64| b as f64 * shift + offset_hz;
    let fine_used = offset_method != "CP";
    Ok(OfdmAdpResult {
        sr,
        br,
        br_uncertainty: br_unc,
        ls,
        lu,
        lg,
        lu_frac,
        lu_integer,
        k_frac,
        k_frac_proven: k_frac.is_some() && k_proven,
        symbol_rotation,
        shift,
        k: (ls - lu_frac) / lu_frac,
        offset_hz,
        offset_unc_hz,
        offset_method,
        offset_coarse_hz,
        offset_coarse_unc_hz,
        channels: occ.channels,
        first_bin: occ.first_bin,
        last_bin: occ.last_bin,
        band_hz: (fbin(occ.first_bin), fbin(occ.last_bin)),
        am: recheck.am,
        am_triangle,
        stable,
        reliable,
        reliability,
        // In force only when the fine stage used it (not with the CP fallback).
        assumed_k: assumed.filter(|_| fine_used).map(|a| a.0),
        rotation_assumed: assumed.is_some() && symbol_rotation.is_some(),
        assumed_no_gain,
        timing,
        phase,
        positive_before: tri.positive,
        iterations,
        blocks: nblocks,
        block_symbols: block,
        symbols: nsym,
        recheck,
        recheck_moved,
        recheck_start: rs,
        warnings,
    })
}

/// Why an accepted assumed K `k` does not give the headline offset, `None` when it does.
/// `u_assumed` is the uncertainty of the fine stage under the assumption (`None`: the lattice
/// gave no unique answer), `u_cp` the unconditional CP one, `competitors` the fractions the
/// data cannot tell from `k`.
fn assumed_k_unused(
    (n, d): (u64, u64),
    u_assumed: Option<f64>,
    u_cp: f64,
    competitors: Option<&str>,
) -> Option<String> {
    let Some(u) = u_assumed else {
        return Some(format!(
            "assumed K = {n}/{d} not used: no unique lattice answer; the offset is the CP value"
        ));
    };
    // A NaN U_CP (unknown) leaves nothing to compare against: the comparison is false and the
    // assumed value is kept, the only finite uncertainty there is.
    if u >= u_cp {
        return Some(format!(
            "assuming K = {n}/{d} adds no precision at this SNR ({}±{u:.4} Hz vs CP ±{u_cp:.4} \
             Hz); the offset is the CP value",
            competitors.map_or(String::new(), |c| format!("competitors {c}; ")),
        ));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ofdm::test_util::{analytic, complex};

    #[test]
    fn assumed_k_unused_reasons() {
        // Tighter than CP: used.
        assert_eq!(assumed_k_unused((17, 64), Some(0.01), 0.05, None), None);
        // No gain, with and without competitors.
        let m = assumed_k_unused((17, 64), Some(0.05), 0.05, None).unwrap();
        assert!(
            m.starts_with("assuming K = 17/64 adds no precision at this SNR (±0.0500 Hz"),
            "{m}"
        );
        let m = assumed_k_unused((17, 64), Some(0.1), 0.05, Some("55/207")).unwrap();
        assert!(m.contains("(competitors 55/207; ±0.1000 Hz"), "{m}");
        assert!(m.ends_with("the offset is the CP value"), "{m}");
        // The lattice gave no unique answer: said so, not silently dropped.
        assert_eq!(
            assumed_k_unused((59, 256), None, 0.05, None).as_deref(),
            Some(
                "assumed K = 59/256 not used: no unique lattice answer; the offset is the CP \
                 value"
            )
        );
        assert!(assumed_k_unused((59, 256), None, f64::NAN, None).is_some());
        // Unknown U_CP: nothing to compare against, the assumed value is kept.
        assert_eq!(assumed_k_unused((17, 64), Some(0.01), f64::NAN, None), None);
    }
    use sa_gen::{OfdmParams, add_awgn, ofdm};

    fn run(z: &[Complex32], sr: f64, lu: usize, lg: usize, ls: Option<f64>) -> OfdmAdpResult {
        let mut p = OfdmAdpParams::new(lu, lg);
        p.ls = ls;
        ofdm_adp(z, sr, true, &p, &sa_dsp::no_progress).unwrap()
    }

    #[test]
    fn test2_at_fd_exact() {
        let mut p = OfdmParams::test2().with_duration(20.0);
        p.offset_hz = 7.3;
        let z = analytic(&ofdm(&p), 6400.0);
        let r = run(&z, 6400.0, 80, 16, None);
        let rel = (r.br - p.br()).abs() / p.br();
        assert!(rel < 1e-5 * 0.1, "Br {} vs {} ({rel:e})", r.br, p.br());
        // The analytic filter of a real record (rectangular symbols have side lobes at
        // negative frequencies) biases the fractional LU by ≈ 0.01 sample.
        assert!((r.lu_frac - 80.0).abs() < 0.03, "LU {}", r.lu_frac);
        // Real record: the negative-frequency side lobes of the rectangular symbols make the
        // analytic signal deviate slightly from an exact CP copy (≈ 0.12 % of Shift here);
        // complex records are exact (`complex_at_fd_exact_lu`).
        assert!(
            (r.offset_hz - 7.3).abs() < 2e-3 * p.shift(),
            "offset {}",
            r.offset_hz
        );
        assert_eq!(r.channels, 30);
        assert_eq!((r.first_bin, r.last_bin), (5, 34));
        assert!(!r.recheck_moved);
        assert!(r.am > 0.9);
        // Timing: useful parts start at 16 + k·96.
        assert!(
            wrap(r.timing - 16.0, 96.0).abs() < 1.0,
            "timing {}",
            r.timing
        );
    }

    /// WinDRM-like recorded at 8000 Hz (SR ≠ Fd): Br from the integer candidate LS 213.
    #[test]
    fn windrm_at_8000() {
        let p = OfdmParams::windrm(8000.0).with_duration(20.0);
        let z = analytic(&ofdm(&p), 8000.0);
        let r = run(&z, 8000.0, 171, 42, Some(213.0));
        let rel = (r.br - p.br()).abs() / p.br();
        assert!(rel < 1e-5, "Br {} vs {} ({rel:e})", r.br, p.br());
        let lu_true = 172.0 * 8000.0 / p.fd;
        assert!(
            (r.lu_frac - lu_true).abs() < 0.05,
            "LU {} vs {lu_true}",
            r.lu_frac
        );
        assert!(
            (r.shift - p.shift()).abs() / p.shift() < 3e-4,
            "Shift {}",
            r.shift
        );
        assert!((r.k - 0.25).abs() < 2e-3, "K {}", r.k);
    }

    /// Complex record at Fd: the fractional LU and the offset are exact.
    #[test]
    fn complex_at_fd_exact_lu() {
        let mut p = OfdmParams::test2().with_duration(10.0);
        p.complex = true;
        p.offset_hz = -12.0;
        let z = complex(&ofdm(&p));
        let r = ofdm_adp(
            &z,
            6400.0,
            false,
            &OfdmAdpParams::new(80, 16),
            &sa_dsp::no_progress,
        )
        .unwrap();
        assert!((r.lu_frac - 80.0).abs() < 1e-3, "LU {}", r.lu_frac);
        assert!((r.offset_hz + 12.0).abs() < 1e-4 * 80.0, "{}", r.offset_hz);
        assert!((r.br - p.br()).abs() / p.br() < 1e-7);
        assert!((r.k - 0.2).abs() < 1e-4);
    }

    #[test]
    fn cis12_with_noise_20db() {
        let mut p = OfdmParams::cis12(7200.0).with_duration(20.0);
        p.complex = true;
        p.offset_hz = -31.0;
        let z = complex(&add_awgn(&ofdm(&p), 20.0, 5));
        let mut q = OfdmAdpParams::new(36, 24);
        q.ls = Some(60.0);
        let r = ofdm_adp(&z, 7200.0, false, &q, &sa_dsp::no_progress).unwrap();
        let rel = (r.br - 120.0).abs() / 120.0;
        assert!(rel < 1e-4, "Br {} ({rel:e})", r.br);
        assert!((r.offset_hz + 31.0).abs() < 1e-3 * 200.0, "{}", r.offset_hz);
        assert_eq!(r.channels, 12);
        assert!(r.br_uncertainty.is_finite() && r.br_uncertainty < 0.01);
    }

    #[test]
    fn occupied_span_wraps_for_complex_only() {
        // 40 bins (-20..19): channels 9..19 and -20 (bin 20 aliased to -20).
        let n = 40usize;
        let mut occupied = vec![false; n];
        for b in (9..=19).chain([-20]) {
            occupied[(b + 20) as usize] = true;
        }
        let occ = super::super::channels::Occupancy {
            power_db: vec![0.0; n],
            bin0: -20,
            occupied: occupied.clone(),
            channels: 12,
            first_bin: -20,
            last_bin: 19,
            floor_db: -30.0,
            level_db: 0.0,
        };
        assert_eq!(occupied_span(&occ, false), (9, 20));
        assert_eq!(occupied_span(&occ, true), (-20, 19));
        // No wrap: the plain extremes.
        let mut o2 = occ.clone();
        o2.occupied = vec![false; n];
        for b in -5..=6 {
            o2.occupied[(b + 20) as usize] = true;
        }
        assert_eq!(occupied_span(&o2, false), (-5, 6));
    }

    #[test]
    fn t_and_f_quantiles() {
        assert!((t975(7) - 2.36).abs() < 1e-9);
        assert!((t975(31) - 2.03).abs() < 1e-9);
        assert!(t975(0).is_infinite());
        assert!(t975(3) > t975(8) && t975(8) > t975(25));
        assert!((f_crit_999(60.0) - 11.97).abs() < 1e-9);
        let big = f_crit_999(1e9);
        assert!((big - 10.83).abs() < 1e-6, "{big}");
        assert!(f_crit_999(100.0) < 11.97 && f_crit_999(100.0) > 10.83);
        let mid = f_crit_999(12.5);
        assert!(mid < 21.04 && mid > 16.59, "{mid}");
        assert_eq!(cp_groups(100), 8);
        assert_eq!(cp_groups(800), 20);
        assert_eq!(cp_groups(5000), 32);
    }

    #[test]
    fn line_fit_basics() {
        let pts: Vec<_> = (0..10)
            .map(|i| (i as f64, 2.0 + 0.5 * i as f64, 1.0))
            .collect();
        let (a, b, s) = line_fit(&pts).unwrap();
        assert!((a - 2.0).abs() < 1e-12 && (b - 0.5).abs() < 1e-12 && s < 1e-9);
        assert!(line_fit(&pts[..1]).is_none());
    }
}
