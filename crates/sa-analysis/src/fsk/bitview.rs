//! Bit stream viewer (D-30): raster of bits with a variable row width, period search and sync
//! word search, for bits from PhasePlane, FSK-2 / MFSK or a file.
//!
//! * [`parse_bits`]: 0/1 text (other characters ignored), HEX with `x` separators (`A5x3C`;
//!   `0x` prefixes are dropped, a lone nibble gives 4 bits), or binary bytes (MSB first).
//! * [`transform`]: invert (`b → 1 − b`) and differential decoding (`b_k ⊕ b_{k−1}`).
//! * [`period_search`] (D-30a, Find period): FFT autocorrelation of the ±1 sequence above
//!   its local background, pooled over the first multiples of each period and normalised by
//!   the number of overlapping bits (a z-score against chance); candidates with % of best
//!   and % agreement, multiples marked. The best ones are suggested row widths — a frame of
//!   `P` bits makes the raster vertical at width `P`. [`find_periods`] is the short form.
//! * [`order_index`], [`hex_row`], [`text_row`], [`hex_bytes_at`] (D-30c/d): Order (bit
//!   reversal inside a code group) and the Hex / Text views and read-out.
//! * [`search`]: every position where the pattern matches with at most `max_errors`
//!   differences (Hamming distance), also inverted when asked.

use serde::{Deserialize, Serialize};

/// Input format of a bit file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BitFileFormat {
    /// `0`/`1` characters.
    Text,
    /// HEX bytes separated by `x`.
    Hex,
    /// Raw bytes, MSB first.
    Bytes,
}

/// Guess the format of a bit file: text if only 0/1/whitespace, HEX if only hex digits, `x`
/// and whitespace, otherwise bytes.
pub fn guess_format(data: &[u8]) -> BitFileFormat {
    let ws = |c: &u8| c.is_ascii_whitespace();
    if data.iter().all(|c| *c == b'0' || *c == b'1' || ws(c)) {
        BitFileFormat::Text
    } else if data
        .iter()
        .all(|c| c.is_ascii_hexdigit() || *c == b'x' || *c == b'X' || ws(c))
    {
        BitFileFormat::Hex
    } else {
        BitFileFormat::Bytes
    }
}

/// Bits (0/1 per byte) of a file in the given format.
pub fn parse_bits(data: &[u8], fmt: BitFileFormat) -> Vec<u8> {
    let bytes_to_bits = |b: &[u8]| -> Vec<u8> {
        b.iter()
            .flat_map(|&v| (0..8).rev().map(move |k| (v >> k) & 1))
            .collect()
    };
    match fmt {
        BitFileFormat::Text => data
            .iter()
            .filter(|c| **c == b'0' || **c == b'1')
            .map(|c| c - b'0')
            .collect(),
        BitFileFormat::Bytes => bytes_to_bits(data),
        BitFileFormat::Hex => {
            // Words are separated by white space / commas; inside a word bytes are separated
            // by `x` (SA's format, `A5x3C`). A `0x` / `0X` prefix of a byte is dropped; a lone
            // nibble gives 4 bits.
            let text = String::from_utf8_lossy(data);
            let mut out = Vec::new();
            for word in text.split([' ', '\n', '\r', '\t', ',', ';']) {
                let mut w = word.trim();
                while let Some(r) = w.strip_prefix("0x").or_else(|| w.strip_prefix("0X")) {
                    w = r;
                }
                for part in w.split(['x', 'X']) {
                    let digits: Vec<u8> = part
                        .chars()
                        .filter_map(|c| c.to_digit(16).map(|d| d as u8))
                        .collect();
                    for pair in digits.chunks(2) {
                        let nb = if pair.len() == 2 { 8 } else { 4 };
                        let v = if pair.len() == 2 {
                            (pair[0] << 4) | pair[1]
                        } else {
                            pair[0]
                        };
                        out.extend((0..nb).rev().map(|k| (v >> k) & 1));
                    }
                }
            }
            out
        }
    }
}

/// Parse a sync pattern: `0x7E` / `h:7E` / `#7E` → HEX nibbles, otherwise 0/1 characters.
pub fn parse_pattern(s: &str) -> Result<Vec<u8>, String> {
    let t = s.trim();
    let hex = t
        .strip_prefix("0x")
        .or_else(|| t.strip_prefix("0X"))
        .or_else(|| t.strip_prefix("h:"))
        .or_else(|| t.strip_prefix('#'));
    let bits: Vec<u8> = match hex {
        Some(h) => {
            let mut v = Vec::new();
            for c in h.chars().filter(|c| !c.is_whitespace()) {
                let d = c
                    .to_digit(16)
                    .ok_or_else(|| format!("bad hex digit '{c}' in the pattern"))?;
                v.extend((0..4).rev().map(|k| ((d >> k) & 1) as u8));
            }
            v
        }
        None => {
            let mut v = Vec::new();
            for c in t.chars().filter(|c| !c.is_whitespace()) {
                match c {
                    '0' => v.push(0),
                    '1' => v.push(1),
                    _ => return Err(format!("bad character '{c}' in the pattern (0/1 or 0x…)")),
                }
            }
            v
        }
    };
    if bits.is_empty() {
        return Err("the pattern is empty".into());
    }
    Ok(bits)
}

/// Invert and/or differentially decode a bit stream.
pub fn transform(bits: &[u8], invert: bool, differential: bool) -> Vec<u8> {
    let inv: Vec<u8> = bits.iter().map(|&b| (b & 1) ^ u8::from(invert)).collect();
    if differential {
        let mut out = Vec::with_capacity(inv.len());
        let mut prev = 0u8;
        for &b in &inv {
            out.push(b ^ prev);
            prev = b;
        }
        out
    } else {
        inv
    }
}

/// A suggested row width.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PeriodCandidate {
    /// Width (lag) in bits.
    pub period: usize,
    /// Normalized correlation at that lag above the local background (1 = every row equals
    /// the next one, 0 = no relation); see [`PeriodCandidate::weak`].
    pub score: f64,
    /// Significance of the period: pooled excess correlation of its first [`POOL_LAGS`]
    /// multiples against the chance level, in units of the lag noise measured on the stream
    /// ([`period_search`]; the candidates are ranked by it).
    #[serde(default)]
    pub z: f64,
    /// `z` in % of the best candidate's ("% of best" of the Find period list).
    #[serde(default)]
    pub relative: f64,
    /// Fraction of the bits equal to the bit one period later, % ("agreement"; 50 % for
    /// random bits, 100 % for a stream that repeats exactly).
    #[serde(default)]
    pub agreement: f64,
    /// The period is a multiple of this shorter candidate of comparable significance (its
    /// fundamental): the rows line up at both widths, the fundamental is the one to use.
    #[serde(default)]
    pub multiple_of: Option<usize>,
}

/// A suggested row width whose score (normalized correlation) is below this is *weak*: the
/// rows repeat only a little (a short sync word in long frames, or noise that just passed
/// the significance test) — check it in the raster before trusting it.
pub const WEAK_PERIOD_SCORE: f64 = 0.3;

impl PeriodCandidate {
    /// Score below [`WEAK_PERIOD_SCORE`].
    pub fn weak(&self) -> bool {
        self.score < WEAK_PERIOD_SCORE
    }
}

/// Significance (z, in units of the lag noise measured on the stream) a period must reach
/// to be listed ([`period_search`]). Over the default range (100 streams of 6000 / 40 000
/// bits per kind, `slow_d30_period_calibration`) random, Markov, biased and
/// 1.3-samples-per-symbol bits and bits repeated 2× / 12× gave no false candidate, repeated
/// 3× / 4× in 2 / 1, repeated 8× in 7, 5.5 samples per symbol in 6 streams (feed decided
/// bits, not samples). A 32-bit sync word in 30 frames of 1000 bits
/// reaches ≈ 13–15; in 12 frames of 3000 bits it is at the limit (z ≈ 2–5 depending on the
/// payload, found in a minority of streams); the start / stop bits of 800 asynchronous
/// ITA-2 characters reach ≈ 25–100.
pub const PERIOD_Z: f64 = 5.0;
/// Largest period the search accepts (bits).
pub const MAX_PERIOD: usize = 16_384;
/// Largest period of the default range ([`default_max_period`]).
pub const DEFAULT_MAX_PERIOD: usize = 4096;
/// The significance of a period `P` pools the lags `P, 2P, …, POOL_LAGS·P`.
pub const POOL_LAGS: usize = 16;
/// Default Level of the Find period list, % of the best candidate's significance.
pub const DEFAULT_LEVEL: f64 = 20.0;
/// Half-width (lags) of the local background around each pooled lag.
const BACKGROUND_HALF: usize = 8;
/// A shorter candidate dividing a stronger one with less than this fraction of its
/// significance only echoes it (its pool contains the longer period's lags) and is dropped;
/// a longer one with at least this fraction of a dividing candidate's significance is marked
/// as its multiple.
const ECHO_RATIO: f64 = 0.8;
/// A divisor of a longer candidate must reach this significance on its own lags (those
/// that are not multiples of the longer one), else it only pools the longer one's lags.
const RESIDUAL_Z: f64 = 3.0;
/// Row correlation of a period that repeats exactly enough to need no calibration.
const STRONG_ROW_SCORE: f64 = 0.5;

/// Default largest period for a stream of `len` bits: at least 8 rows, at most
/// [`DEFAULT_MAX_PERIOD`] (a longer search only adds noisy long lags; enter a larger Max for
/// longer frames).
pub fn default_max_period(len: usize) -> usize {
    (len / 8).clamp(2, DEFAULT_MAX_PERIOD)
}

/// Parameters of [`period_search`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PeriodParams {
    /// Shortest period (≥ 2).
    pub min: usize,
    /// Longest period (clamped to half the stream and [`MAX_PERIOD`]).
    pub max: usize,
    /// Only candidates with at least this % of the best one's significance are listed.
    pub level: f64,
    /// At most this many candidates.
    pub n: usize,
}

impl PeriodParams {
    /// Default range of a stream of `len` bits ([`default_max_period`]), [`DEFAULT_LEVEL`].
    pub fn for_len(len: usize, n: usize) -> PeriodParams {
        PeriodParams {
            min: 2,
            max: default_max_period(len),
            level: DEFAULT_LEVEL,
            n,
        }
    }
}

/// Result of [`period_search`]: the score of every period of the range (the Find period
/// plot) and the candidates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PeriodSearch {
    /// Range actually searched.
    pub min: usize,
    pub max: usize,
    /// Significance of each period `min..=max` (index `p − min`).
    pub z: Vec<f64>,
    /// Agreement (%) of each period `min..=max`.
    pub agreement: Vec<f64>,
    /// Score of the best candidate ([`PERIOD_Z`] if there is none): 100 % of the plot.
    pub z_best: f64,
    /// Significance limit ([`PERIOD_Z`]; the plot's grey line).
    #[serde(default)]
    pub z_limit: f64,
    /// Candidates, best first (a fundamental before its multiples).
    pub candidates: Vec<PeriodCandidate>,
}

impl PeriodSearch {
    /// Score of period `p` in % of the best candidate (0 outside the range).
    pub fn relative(&self, p: usize) -> f64 {
        if p < self.min || p > self.max {
            return 0.0;
        }
        100.0 * self.z[p - self.min] / self.z_best
    }
}

/// Suggested row widths (module docs), best first, at most `n`, periods `2..=max` (level 0:
/// every significant candidate).
pub fn find_periods(bits: &[u8], max: usize, n: usize) -> Vec<PeriodCandidate> {
    find_periods_with(bits, max, n, &|_| std::ops::ControlFlow::Continue(())).unwrap_or_default()
}

/// [`find_periods`] with progress / cancellation (`None` when cancelled).
pub fn find_periods_with(
    bits: &[u8],
    max: usize,
    n: usize,
    progress: sa_dsp::Progress<'_>,
) -> Option<Vec<PeriodCandidate>> {
    let p = PeriodParams {
        min: 2,
        max,
        level: 0.0,
        n,
    };
    period_search(bits, &p, progress).map(|s| s.candidates)
}

/// Autocorrelation `R(L) = Σ c_i·c_{i+L}`, `L = 0…lmax`, of the ±1 stream with the mean
/// removed, block-wise by overlap-save: blocks of `B = lmax` bits are correlated with
/// themselves extended by `lmax` bits through FFTs of `next_pow2(2B + lmax)` points, and
/// the partial sums added. Memory `O(lmax)` whatever the stream length (a 20 M-bit stream
/// needs a few tens of MB instead of gigabytes).
fn block_acf(
    bits: &[u8],
    mean: f64,
    lmax: usize,
    progress: sa_dsp::Progress<'_>,
) -> Option<Vec<f64>> {
    use rustfft::num_complex::Complex;
    let len = bits.len();
    let c = |i: usize| -> f64 { (if bits[i] & 1 == 1 { 1.0 } else { -1.0 }) - mean };
    let blk = lmax.max(64);
    let m = (2 * blk + lmax).next_power_of_two();
    let mut planner = rustfft::FftPlanner::new();
    let fwd = planner.plan_fft_forward(m);
    let inv = planner.plan_fft_inverse(m);
    let mut r = vec![0.0f64; lmax + 1];
    let mut xb = vec![Complex::new(0.0, 0.0); m];
    let mut yb = vec![Complex::new(0.0, 0.0); m];
    let nblocks = len.div_ceil(blk);
    for (bi, k0) in (0..len).step_by(blk).enumerate() {
        let k1 = (k0 + blk).min(len);
        let y1 = (k1 + lmax).min(len);
        for (j, v) in xb.iter_mut().enumerate() {
            *v = Complex::new(if k0 + j < k1 { c(k0 + j) } else { 0.0 }, 0.0);
        }
        for (j, v) in yb.iter_mut().enumerate() {
            *v = Complex::new(if k0 + j < y1 { c(k0 + j) } else { 0.0 }, 0.0);
        }
        fwd.process(&mut xb);
        fwd.process(&mut yb);
        for (x, y) in xb.iter_mut().zip(&yb) {
            *x = x.conj() * y;
        }
        inv.process(&mut xb);
        for (l, rv) in r.iter_mut().enumerate() {
            *rv += xb[l].re / m as f64;
        }
        if progress(0.9 * (bi + 1) as f32 / nblocks as f32).is_break() {
            return None;
        }
    }
    Some(r)
}

/// Period search of the Find period list (D-30a): significance of every period
/// `min..=max`, candidates ranked by it.
///
/// The autocorrelation `R(L) = Σ c_i·c_{i+L}` of the ±1 sequence (mean removed) is computed
/// block-wise by FFT ([`block_acf`]: `O(N log max)` time, `O(max)` memory) for the lags up
/// to [`POOL_LAGS`]·`max`. For a period `P`:
///
/// * each lag `kP`, `k = 1…`[`POOL_LAGS`], counts with its *excess* `e = R(kP) − B`, `B`
///   the mean (without the extremes) of `R` over the `±8` neighbouring lags (`±P/2` for `P < 16`, never reaching
///   the neighbouring multiples): the correlation every lag shares (idle runs of marks,
///   biased bits) and the half-period echoes of asynchronous characters cancel;
/// * the significance `z(P) = Σ_k e_k / (σ²·√Σ_k (N − kP)·f)` is ≈ N(0, 1) for random bits
///   (`f` corrects for the noise of the background). Normalising by the number of overlapping
///   pairs keeps long lags, which have few pairs, from beating short true periods (the
///   former search over 16 384 periods pooled all multiples and returned noisy 1600-bit lags
///   on a 6000-bit async Baudot stream); pooling only the first multiples keeps a period
///   coherent where the bit clock drifts or idle gaps break the phase;
/// * the agreement (fraction of `b_i = b_{i+P}`) and the single-lag score are reported;
/// * the noise of `e` is measured on the data ([`lag_noise_factors`]: the robust spread of
///   the excess over the lags, per class of lags, never below that of independent bits)
///   and divides `z`:
///   oversampled (each bit repeated, 1.3 samples per symbol) or correlated (Markov) bits
///   widen it, which the i.i.d. normalisation alone does not see.
///
/// Candidates are local maxima of `z` with `z ≥` [`PERIOD_Z`] (or, for a period with a
/// row correlation ≥ 0.5 over ≥ 256 pairs, with the i.i.d. `z ≥` [`PERIOD_Z`]). A divisor of a stronger
/// candidate with less than 80 % of its `z` only pools that candidate's lags and is dropped,
/// as is a period whose first lag alone has less than 1/8 of its `z` (an echo of another
/// period's multiples);
/// a multiple of a candidate with comparable `z` is kept and marked
/// ([`PeriodCandidate::multiple_of`]) and listed right after its fundamental, which is the
/// suggested width (async ITA-2 at 7.5 bits per character: 15 first, then 30, 45 …).
/// Accuracy: the true period of a stream with ≥ 8 rows and a per-pair correlation ≥ 0.1 is
/// found exactly (integer bits).
pub fn period_search(
    bits: &[u8],
    params: &PeriodParams,
    progress: sa_dsp::Progress<'_>,
) -> Option<PeriodSearch> {
    let len = bits.len();
    let min = params.min.max(2);
    let max = params.max.min(len / 2).min(MAX_PERIOD);
    let empty = |min: usize, max: usize| PeriodSearch {
        min,
        max: max.max(min),
        z: vec![0.0; max.max(min) - min + 1],
        agreement: vec![50.0; max.max(min) - min + 1],
        z_best: PERIOD_Z,
        z_limit: PERIOD_Z,
        candidates: Vec::new(),
    };
    if max < min || max < 2 {
        return Some(empty(min, min));
    }
    let ones = bits.iter().filter(|&&b| b & 1 == 1).count() as f64;
    let mean = (2.0 * ones - len as f64) / len as f64;
    let var = 1.0 - mean * mean;
    if var < 1e-12 {
        return Some(empty(min, max));
    }
    let lmax = (POOL_LAGS * max + BACKGROUND_HALF).min(len - 1);
    let r = block_acf(bits, mean, lmax, progress)?;
    let noise_by_class = lag_noise_factors(&r, len, var);
    // Sums of c = x − mean over the first / last p bits, p ≤ max, and in total (agreement
    // from the raw correlation; O(max) memory).
    let c = |b: u8| (if b & 1 == 1 { 1.0 } else { -1.0 }) - mean;
    let total: f64 = bits.iter().map(|&b| c(b)).sum();
    let mut head = vec![0.0f64; max + 1];
    let mut tail = vec![0.0f64; max + 1];
    for p in 1..=max {
        head[p] = head[p - 1] + c(bits[p - 1]);
        tail[p] = tail[p - 1] + c(bits[len - p]);
    }
    let np = max - min + 1;
    let mut z = vec![0.0f64; np];
    let mut single = vec![0.0f64; np];
    // Significance of the first lag alone.
    let mut z1 = vec![0.0f64; np];
    let mut agreement = vec![50.0f64; np];
    let mut nb: Vec<f64> = Vec::with_capacity(2 * BACKGROUND_HALF);
    let mut noise_of = vec![1.0f64; np];
    for p in min..=max {
        // Up to half a period: the neighbouring multiples are never reached, the half-period
        // lags at most at the window ends (an alternating 1010… stays at 2, not 4).
        let w = BACKGROUND_HALF.min(p / 2);
        let m = 2 * w;
        // Variance of the background of m values relative to one value.
        let vmed = background_variance(m);
        // Noise of the lags kP: the widest of the classes of lags that P belongs to.
        let noise = (1..=NOISE_CLASSES)
            .filter(|&g| p.is_multiple_of(g))
            .map(|g| noise_by_class[g])
            .fold(1.0f64, f64::max);
        noise_of[p - min] = noise;
        let (mut s, mut pairs) = (0.0, 0.0);
        for k in 1..=POOL_LAGS {
            let l = k * p;
            if l + w > lmax {
                break;
            }
            nb.clear();
            nb.extend_from_slice(&r[l - w..l]);
            nb.extend_from_slice(&r[l + 1..=l + w]);
            let base = background(&mut nb);
            let e = r[l] - base;
            s += e;
            pairs += (len - l) as f64;
            if k == 1 {
                single[p - min] = (e / (var * (len - l) as f64)).min(1.0);
                z1[p - min] = e / (var * noise * ((len - l) as f64 * (1.0 + vmed)).sqrt());
            }
        }
        if pairs > 0.0 {
            z[p - min] = s / (var * noise * pairs.sqrt() * (1.0 + vmed).sqrt());
        }
        let n = (len - p) as f64;
        // Σ_{i<N−p} c_i + Σ_{i≥p} c_i.
        let edge = (total - tail[p]) + (total - head[p]);
        let raw = r[p.min(lmax)] + mean * edge + mean * mean * n;
        agreement[p - min] = (100.0 * (n + raw) / (2.0 * n)).clamp(0.0, 100.0);
    }
    let zi = |p: usize| -> f64 {
        if p < min || p > max {
            f64::NEG_INFINITY
        } else {
            z[p - min]
        }
    };
    // A stream that repeats exactly at a short period (1010…: every lag structured) inflates
    // the lag noise estimate itself: a period with a strong row correlation (≥
    // STRONG_ROW_SCORE over ≥ 256 pairs) needs only the i.i.d. significance.
    let significant = |p: usize| {
        z[p - min] >= PERIOD_Z
            || (z[p - min] * noise_of[p - min] >= PERIOD_Z
                && single[p - min] >= STRONG_ROW_SCORE
                && len - p >= 256)
    };
    let mut cand: Vec<usize> = (min..=max)
        .filter(|&p| significant(p) && zi(p) >= zi(p - 1) && zi(p) >= zi(p + 1))
        .collect();
    // Echoes: a divisor of a stronger candidate with less than 80 % of its significance
    // (it pools that candidate's lags), and a period whose own first lag carries less than
    // 1/(2·√POOL_LAGS) of its significance (its pool hits the multiples of another period:
    // 10 pools 30, 60 … of 15-bit async characters; a true period, even a drifting one,
    // correlates best at its first lag). A divisor whose own lags — those that are not
    // multiples of a longer candidate it divides — are not significant is an echo too,
    // however strong its pool (2 pools 8, 16, 24 … of one fixed bit in 8).
    let all = cand.clone();
    let first_lag_min = 1.0 / (2.0 * (POOL_LAGS as f64).sqrt());
    let residual = |q: usize, p: usize| -> f64 {
        let w = BACKGROUND_HALF.min(q / 2);
        let vb = background_variance(2 * w);
        let mut nb: Vec<f64> = Vec::with_capacity(2 * w);
        let (mut s, mut pairs) = (0.0, 0.0);
        for k in 1..=POOL_LAGS {
            let l = k * q;
            if l + w > lmax {
                break;
            }
            if l.is_multiple_of(p) {
                continue;
            }
            nb.clear();
            nb.extend_from_slice(&r[l - w..l]);
            nb.extend_from_slice(&r[l + 1..=l + w]);
            s += r[l] - background(&mut nb);
            pairs += (len - l) as f64;
        }
        if pairs > 0.0 {
            s / (var * noise_of[q - min] * pairs.sqrt() * (1.0 + vb).sqrt())
        } else {
            0.0
        }
    };
    cand.retain(|&q| {
        z1[q - min] >= first_lag_min * zi(q)
            && !all.iter().any(|&p| {
                p > q
                    && p.is_multiple_of(q)
                    && (zi(q) < ECHO_RATIO * zi(p) || residual(q, p) < RESIDUAL_Z)
            })
    });
    let z_best = cand
        .iter()
        .map(|&p| zi(p))
        .fold(f64::NEG_INFINITY, f64::max)
        .max(PERIOD_Z);
    // Fundamental of a multiple: the strongest dividing candidate of comparable significance,
    // or the shortest candidate dividing that one with comparable significance (48 rather
    // than 96 when both pool the same 48-bit frames).
    let root = |p: usize| -> Option<usize> {
        let divides = |q: usize, of: usize| {
            q < of
                && of.is_multiple_of(q)
                && zi(q) >= ECHO_RATIO * zi(of)
                && residual(q, of) >= RESIDUAL_Z
        };
        let best = cand
            .iter()
            .copied()
            .filter(|&q| divides(q, p))
            .max_by(|&a, &b| zi(a).total_cmp(&zi(b)))?;
        cand.iter()
            .copied()
            .find(|&q| divides(q, best))
            .or(Some(best))
    };
    let level = params.level.clamp(0.0, 100.0) / 100.0;
    let mut out: Vec<PeriodCandidate> = cand
        .iter()
        .filter(|&&p| zi(p) >= level * z_best)
        .map(|&p| PeriodCandidate {
            period: p,
            score: single[p - min],
            z: zi(p),
            relative: 100.0 * zi(p) / z_best,
            agreement: agreement[p - min],
            multiple_of: root(p),
        })
        .collect();
    // A multiple right after its fundamental: ranked by the fundamental's significance.
    let key = |c: &PeriodCandidate| c.multiple_of.map_or(zi(c.period), zi);
    out.sort_by(|a, b| {
        key(b)
            .total_cmp(&key(a))
            .then(a.multiple_of.is_some().cmp(&b.multiple_of.is_some()))
            .then(zi(b.period).total_cmp(&zi(a.period)))
    });
    out.truncate(params.n);
    let _ = progress(1.0);
    Some(PeriodSearch {
        min,
        max,
        z,
        agreement,
        z_best,
        z_limit: PERIOD_Z,
        candidates: out,
    })
}

/// Lag classes of the noise estimate: the lags that are multiples of `g = 1…16`.
const NOISE_CLASSES: usize = 16;

/// Noise of the excess correlation measured on the data, relative to independent bits, per
/// class of lags (index `g = 1…`[`NOISE_CLASSES`]: the lags that are multiples of `g`):
/// `u(l) = e(l)/√(N − l)` (`e` = `R(l)` minus the trimmed mean of its ±8 neighbours, as in
/// [`period_search`]), its spread 1.4826·MAD around the class median over the i.i.d. value
/// `σ²·√(1 + π/32)`, never below 1. Oversampled (each bit repeated, a fractional number of
/// samples per symbol) and correlated (Markov) bits widen the noise, which this catches;
/// with each bit repeated m times the lags that are multiples of m are the noisiest, hence
/// the classes (a period P uses the widest class it belongs to). A real period moves the
/// median of its lags but not their spread, and touches only a minority of the other lags.
/// 1 for classes of fewer than 16 lags.
fn lag_noise_factors(r: &[f64], len: usize, var: f64) -> [f64; NOISE_CLASSES + 1] {
    let w = BACKGROUND_HALF;
    let lmax = r.len() - 1;
    let mut out = [1.0f64; NOISE_CLASSES + 1];
    if lmax < 2 * w + 16 {
        return out;
    }
    let mut nb: Vec<f64> = Vec::with_capacity(2 * w);
    let lags: Vec<(usize, f64)> = (w + 1..=lmax - w)
        .map(|l| {
            nb.clear();
            nb.extend_from_slice(&r[l - w..l]);
            nb.extend_from_slice(&r[l + 1..=l + w]);
            (l, (r[l] - background(&mut nb)) / ((len - l) as f64).sqrt())
        })
        .collect();
    let iid = var * (1.0 + background_variance(2 * w)).sqrt();
    for (g, o) in out.iter_mut().enumerate().skip(1) {
        let mut u: Vec<f64> = lags
            .iter()
            .filter(|(l, _)| l.is_multiple_of(g))
            .map(|x| x.1)
            .collect();
        if u.len() < 16 {
            continue;
        }
        let med = median(&mut u);
        let mut dev: Vec<f64> = u.iter().map(|x| (x - med).abs()).collect();
        *o = (1.4826 * median(&mut dev) / iid).max(1.0);
    }
    out
}

/// Background of a lag: the mean of its neighbours without the largest and the smallest
/// (one peak or half-period echo each side is left out; a linear combination, so its noise
/// stays Gaussian where the neighbours are correlated, e.g. with each bit repeated, unlike a
/// median, whose excess has a spike at 0 there).
fn background(v: &mut [f64]) -> f64 {
    let n = v.len();
    if n == 0 {
        return 0.0;
    }
    let sum: f64 = v.iter().sum();
    if n < 4 {
        return sum / n as f64;
    }
    let (lo, hi) = v
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &x| {
            (a.min(x), b.max(x))
        });
    (sum - lo - hi) / (n - 2) as f64
}

/// Variance of [`background`] of `m` independent values relative to one value.
fn background_variance(m: usize) -> f64 {
    match m {
        0 => 0.0,
        1..=3 => 1.0 / m as f64,
        // The trimmed mean of m Gaussian values: ≈ 1.1 / (m − 2).
        _ => 1.1 / (m - 2) as f64,
    }
}

/// Median of a small slice (reordered).
fn median(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_unstable_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

/// A sync word match.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Match {
    /// Bit position of the first pattern bit.
    pub pos: usize,
    /// Number of differing bits.
    pub errors: usize,
    /// The match is of the inverted pattern.
    pub inverted: bool,
}

/// Find `pattern` in `bits` with at most `max_errors` differences (and its inverse if
/// `inverted`); overlapping matches are all reported.
pub fn search(bits: &[u8], pattern: &[u8], max_errors: usize, inverted: bool) -> Vec<Match> {
    let m = pattern.len();
    if m == 0 || bits.len() < m {
        return Vec::new();
    }
    let mut out = Vec::new();
    for pos in 0..=bits.len() - m {
        let e = bits[pos..pos + m]
            .iter()
            .zip(pattern)
            .filter(|(a, b)| (*a & 1) != (*b & 1))
            .count();
        if e <= max_errors {
            out.push(Match {
                pos,
                errors: e,
                inverted: false,
            });
        } else if inverted && m - e <= max_errors {
            out.push(Match {
                pos,
                errors: m - e,
                inverted: true,
            });
        }
    }
    out
}

/// Column of a row's bits shown at display column `col` (D-30c, Order): with `reverse` the
/// bits are reversed inside each group of `group` bits counted from the row start (the last,
/// shorter group of a row inside itself); otherwise `col`.
pub fn order_index(col: usize, width: usize, group: usize, reverse: bool) -> usize {
    if !reverse || group < 2 || col >= width {
        return col;
    }
    let g0 = col / group * group;
    let glen = group.min(width - g0);
    g0 + glen - 1 - (col - g0)
}

/// Value of a group of bits, first bit = MSB (or LSB with `reverse`, Order).
pub fn group_value(bits: &[u8], reverse: bool) -> u32 {
    let it = bits.iter().map(|b| u32::from(b & 1));
    if reverse {
        it.rev().fold(0, |v, b| (v << 1) | b)
    } else {
        it.fold(0, |v, b| (v << 1) | b)
    }
}

/// Code groups of the Hex / Text views and the read-out (bits per character).
pub const CODE_GROUPS: [usize; 3] = [5, 7, 8];

/// A row in HEX (D-30d): groups of `group` bits from the row start (the last may be
/// shorter), each as hex digits (`⌈group/4⌉` of them), separated by spaces.
pub fn hex_row(row: &[u8], group: usize, reverse: bool) -> String {
    let group = group.max(1);
    let digits = group.div_ceil(4);
    row.chunks(group)
        .map(|g| format!("{:0digits$X}", group_value(g, reverse)))
        .collect::<Vec<_>>()
        .join(" ")
}

/// ITA-2 letters (LTRS case) by code value, first transmitted bit = LSB (`·` blank, `¶`
/// line feed, `←` carriage return, `↑` FIGS, `↓` LTRS).
pub const ITA2_LTRS: [char; 32] = [
    '·', 'E', '¶', 'A', ' ', 'S', 'I', 'U', '←', 'D', 'R', 'J', 'N', 'F', 'C', 'K', 'T', 'Z', 'L',
    'W', 'H', 'Y', 'P', 'Q', 'O', 'B', 'G', '↑', 'M', 'X', 'V', '↓',
];

/// A character of a code group: 5 bits → ITA-2 letters ([`ITA2_LTRS`]; ITA-2 sends the LSB
/// first, so use Order = reverse), 7 / 8 bits → printable ASCII, otherwise `·`.
pub fn group_char(value: u32, group: usize) -> char {
    match group {
        5 => ITA2_LTRS[(value & 31) as usize],
        _ => match char::from_u32(value) {
            Some(c) if (0x20..0x7f).contains(&value) => c,
            _ => '·',
        },
    }
}

/// A row as text (D-30d): one character per code group ([`group_char`]); a last, shorter
/// group is left out.
pub fn text_row(row: &[u8], group: usize, reverse: bool) -> String {
    let group = group.max(1);
    row.chunks_exact(group)
        .map(|g| group_char(group_value(g, reverse), group))
        .collect()
}

/// The next `count` bytes from bit `pos` in hex (`"4E 64 B0 B0"`, the read-out under the
/// pointer, D-30b); fewer at the end of the stream.
pub fn hex_bytes_at(bits: &[u8], pos: usize, count: usize, reverse: bool) -> String {
    let end = (pos + 8 * count).min(bits.len());
    if pos >= end {
        return String::new();
    }
    bits[pos..end]
        .as_chunks::<8>()
        .0
        .iter()
        .map(|g| format!("{:02X}", group_value(g, reverse)))
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// D-30: a width with a score below 0.3 is weak.
    #[test]
    fn weak_widths() {
        let c = |score| PeriodCandidate {
            period: 45,
            score,
            z: 10.0,
            relative: 100.0,
            agreement: 60.0,
            multiple_of: None,
        };
        assert!(c(0.2).weak());
        assert!(!c(WEAK_PERIOD_SCORE).weak());
        assert!(!c(0.9).weak());
    }

    #[test]
    fn parse_and_transform() {
        assert_eq!(guess_format(b"0101 10\n"), BitFileFormat::Text);
        assert_eq!(guess_format(b"A5x3C"), BitFileFormat::Hex);
        assert_eq!(guess_format(&[0xff, 0x00, 0x13]), BitFileFormat::Bytes);
        assert_eq!(parse_bits(b"01 1", BitFileFormat::Text), vec![0, 1, 1]);
        assert_eq!(parse_bits(b"A5x3C", BitFileFormat::Hex).len(), 16);
        assert_eq!(&parse_bits(b"A5", BitFileFormat::Hex)[..4], &[1, 0, 1, 0]);
        assert_eq!(
            parse_bits(&[0x80], BitFileFormat::Bytes),
            vec![1, 0, 0, 0, 0, 0, 0, 0]
        );
        assert_eq!(parse_pattern("0x7E").unwrap(), vec![0, 1, 1, 1, 1, 1, 1, 0]);
        assert_eq!(parse_pattern("1 0 1").unwrap(), vec![1, 0, 1]);
        assert!(parse_pattern("12").is_err());
        assert!(parse_pattern("").is_err());
        assert_eq!(transform(&[0, 1, 1], true, false), vec![1, 0, 0]);
        assert_eq!(transform(&[1, 1, 0, 0], false, true), vec![1, 0, 1, 0]);
    }

    #[test]
    fn frames_period_and_sync_word() {
        // Frames of 120 bits: 24-bit sync word then pseudo-random payload.
        let sync = parse_pattern("0x5575F5").unwrap();
        let mut bits = Vec::new();
        let mut r = 99u64;
        for _ in 0..60 {
            bits.extend_from_slice(&sync);
            for _ in 0..96 {
                r = r.wrapping_mul(6364136223846793005).wrapping_add(1);
                bits.push(((r >> 40) & 1) as u8);
            }
        }
        let p = find_periods(&bits, 500, 3);
        assert_eq!(p[0].period, 120, "{p:?}");
        // Random bits: no period.
        let mut r2 = 5u64;
        let noise: Vec<u8> = (0..4000)
            .map(|_| {
                r2 = r2.wrapping_mul(6364136223846793005).wrapping_add(7);
                ((r2 >> 41) & 1) as u8
            })
            .collect();
        assert!(find_periods(&noise, 1000, 3).is_empty());
        // One bit error in frame 7; an inverted copy is found too.
        bits[7 * 120 + 3] ^= 1;
        let m = search(&bits, &sync, 2, false);
        assert_eq!(m.iter().filter(|m| m.pos % 120 == 0).count(), 60);
        assert!(m.iter().any(|m| m.pos == 840 && m.errors == 1));
        let inv = transform(&bits, true, false);
        let mi = search(&inv, &sync, 2, true);
        assert!(mi.iter().filter(|m| m.inverted).count() >= 60);
    }

    /// The block-wise ACF equals the full-length FFT ACF (the former algorithm) on 1 M bits.
    #[test]
    fn block_acf_equals_full_fft() {
        use rustfft::num_complex::Complex;
        let mut r = 3u64;
        let n = 1 << 20;
        let mut bits: Vec<u8> = (0..n)
            .map(|_| {
                r = r
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((r >> 40) & 1) as u8
            })
            .collect();
        let sync = [1u8, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1];
        let mut k = 0;
        while k + 48 <= n {
            bits[k..k + 16].copy_from_slice(&sync);
            k += 48;
        }
        let ones = bits.iter().filter(|&&b| b == 1).count() as f64;
        let mean = (2.0 * ones - n as f64) / n as f64;
        let lmax = 3000;
        let ra = block_acf(&bits, mean, lmax, &|_| std::ops::ControlFlow::Continue(())).unwrap();
        let m = 2 * n;
        let mut buf: Vec<Complex<f64>> = bits
            .iter()
            .map(|&b| Complex::new((if b == 1 { 1.0 } else { -1.0 }) - mean, 0.0))
            .chain(std::iter::repeat(Complex::new(0.0, 0.0)))
            .take(m)
            .collect();
        let mut pl = rustfft::FftPlanner::new();
        pl.plan_fft_forward(m).process(&mut buf);
        for v in buf.iter_mut() {
            *v = Complex::new(v.norm_sqr(), 0.0);
        }
        pl.plan_fft_inverse(m).process(&mut buf);
        for l in 0..=lmax {
            let full = buf[l].re / m as f64;
            assert!(
                (ra[l] - full).abs() < 1e-6 * n as f64,
                "lag {l}: {} vs {full}",
                ra[l]
            );
        }
        let p = find_periods(&bits, MAX_PERIOD, 3);
        assert_eq!(p[0].period, 48, "{p:?}");
    }

    fn rng(seed: u64) -> impl FnMut() -> u64 {
        let mut r = seed;
        move || {
            r = r
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            r >> 33
        }
    }

    /// Asynchronous ITA-2 (start bit 0, 5 data bits, 1.5 stop bits 1) sampled once per bit:
    /// 7.5 bits per character, so the stream repeats its start / stop columns every 15 bits.
    /// `burst`: after this many characters on average an idle run of marks (1) of up to
    /// 200 half-bits restarts the character phase. `drift`: relative bit clock error.
    fn async_ita2(chars: usize, burst: Option<u64>, drift: f64, seed: u64) -> Vec<u8> {
        let mut r = rng(seed);
        let mut half = Vec::new();
        let mut left = burst.map_or(u64::MAX, |b| 1 + r() % (2 * b));
        for _ in 0..chars {
            if left == 0 {
                half.extend(std::iter::repeat_n(1u8, 1 + (r() % 200) as usize));
                left = burst.map_or(u64::MAX, |b| 1 + r() % (2 * b));
            }
            left -= 1;
            half.extend([0, 0]);
            for _ in 0..5 {
                let b = (r() & 1) as u8;
                half.extend([b, b]);
            }
            half.extend([1, 1, 1]);
        }
        let step = 2.0 * (1.0 + drift);
        let mut out = Vec::new();
        let mut t = 0.7;
        while (t as usize) < half.len() {
            out.push(half[t as usize]);
            t += step;
        }
        out
    }

    fn periods(bits: &[u8]) -> PeriodSearch {
        period_search(bits, &PeriodParams::for_len(bits.len(), 8), &|_| {
            std::ops::ControlFlow::Continue(())
        })
        .unwrap()
    }

    /// D-30a: the default range of a 6000-bit async ITA-2 stream finds 15 (two characters of
    /// 7.5 bits), its multiples marked, not long noisy lags — continuous text, bursts
    /// between idle marks, and a drifting bit clock.
    #[test]
    fn async_ita2_period_15() {
        for (name, bits) in [
            ("continuous", async_ita2(800, None, 0.0, 1)),
            ("bursts + idle", async_ita2(800, Some(40), 0.0, 2)),
            ("drift 0.2 %", async_ita2(800, Some(40), 0.002, 3)),
        ] {
            let s = periods(&bits);
            let c = &s.candidates;
            assert_eq!(c[0].period, 15, "{name}: {c:?}");
            assert!(
                c[0].multiple_of.is_none() && c[0].agreement > 60.0,
                "{name}: {c:?}"
            );
            assert!((s.relative(15) - c[0].relative).abs() < 1e-9);
            for x in &c[1..] {
                assert!(x.period <= 150, "{name}: long lag {x:?}");
                if x.period % 15 == 0 {
                    assert_eq!(x.multiple_of, Some(15), "{name}: {x:?}");
                }
            }
            assert!(c.iter().any(|x| x.period == 30), "{name}: {c:?}");
            assert_eq!(s.max, bits.len() / 8);
        }
    }

    /// D-30a: random bits give no candidate over the default range (several streams).
    #[test]
    fn random_bits_no_period() {
        let mut found = Vec::new();
        for seed in 0..12 {
            let mut r = rng(100 + seed);
            let n = if seed % 2 == 0 { 6000 } else { 40_000 };
            let bits: Vec<u8> = (0..n).map(|_| (r() & 1) as u8).collect();
            let s = periods(&bits);
            found.extend(s.candidates.iter().map(|c| (seed, c.period, c.z)));
            assert!(s.z_best >= PERIOD_Z);
        }
        assert!(found.len() <= 1, "{found:?}");
    }

    /// D-30a: one fixed bit every 3rd / 4th / 7th / 8th (the rest random) is found first,
    /// not a divisor (8, not 2 with 8 as its multiple): the lag noise is estimated per lag,
    /// so a short period's lags do not inflate it.
    #[test]
    fn fixed_bit_every_k() {
        for every in [3usize, 4, 7, 8] {
            for seed in 0..3 {
                let mut r = rng(50 + seed);
                let bits: Vec<u8> = (0..20_000)
                    .map(|i| if i % every == 0 { 1 } else { (r() & 1) as u8 })
                    .collect();
                let c = periods(&bits).candidates;
                assert_eq!(c.first().map(|c| c.period), Some(every), "{every}: {c:?}");
            }
        }
    }

    /// D-30a: a sync word in frames: the frame length first, divisors dropped, the level
    /// filters.
    #[test]
    fn framed_sync_period_and_level() {
        let sync = parse_pattern("0x5575F5FF").unwrap();
        let mut r = rng(7);
        let mut bits = Vec::new();
        for _ in 0..30 {
            bits.extend_from_slice(&sync);
            bits.extend((0..968).map(|_| (r() & 1) as u8));
        }
        let s = period_search(
            &bits,
            &PeriodParams {
                min: 2,
                max: 4096,
                level: 0.0,
                n: 10,
            },
            &|_| std::ops::ControlFlow::Continue(()),
        )
        .unwrap();
        let c = &s.candidates;
        assert_eq!(c[0].period, 1000, "{c:?}");
        assert!(
            c[0].weak(),
            "a 32-bit sync in 1000 bits repeats only a little"
        );
        assert!(!c.iter().any(|x| x.period == 500), "{c:?}");
        assert!(
            c.iter().all(|x| x.period % 1000 == 0 || x.z < c[0].z * 0.5),
            "{c:?}"
        );
        let hi = period_search(
            &bits,
            &PeriodParams {
                min: 2,
                max: 4096,
                level: 90.0,
                n: 10,
            },
            &|_| std::ops::ControlFlow::Continue(()),
        )
        .unwrap();
        assert!(hi.candidates.iter().all(|x| x.relative >= 90.0));
        assert_eq!(hi.candidates[0].period, 1000);
        // Min above the frame: not found; the range is reported.
        let lo = period_search(
            &bits,
            &PeriodParams {
                min: 1001,
                max: 1999,
                level: 0.0,
                n: 10,
            },
            &|_| std::ops::ControlFlow::Continue(()),
        )
        .unwrap();
        assert!(lo.candidates.is_empty(), "{:?}", lo.candidates);
        assert_eq!((lo.min, lo.max, lo.z.len()), (1001, 1999, 999));
    }

    /// D-30a: agreement is the fraction of equal bits one period apart.
    #[test]
    fn agreement_is_fraction_of_equal_bits() {
        let mut r = rng(3);
        let bits: Vec<u8> = (0..3000).map(|_| u8::from(r().is_multiple_of(4))).collect();
        let s = period_search(
            &bits,
            &PeriodParams {
                min: 2,
                max: 50,
                level: 0.0,
                n: 4,
            },
            &|_| std::ops::ControlFlow::Continue(()),
        )
        .unwrap();
        for p in [2usize, 17, 50] {
            let eq = (0..bits.len() - p)
                .filter(|&i| bits[i] == bits[i + p])
                .count();
            let want = 100.0 * eq as f64 / (bits.len() - p) as f64;
            assert!((s.agreement[p - 2] - want).abs() < 1e-6, "{p}");
        }
        assert_eq!(default_max_period(100), 12);
        assert_eq!(default_max_period(1_000_000), DEFAULT_MAX_PERIOD);
        assert_eq!(default_max_period(3), 2);
    }

    /// D-30c/d: Order, HEX, text, read-out bytes.
    #[test]
    fn order_hex_text() {
        // Reverse within groups of 5 in a 12-bit row: 0..5 → 4..0, 5..10 → 9..5, 10..12 → 11, 10.
        let m: Vec<usize> = (0..12).map(|c| order_index(c, 12, 5, true)).collect();
        assert_eq!(m, vec![4, 3, 2, 1, 0, 9, 8, 7, 6, 5, 11, 10]);
        assert_eq!(order_index(7, 12, 5, false), 7);
        assert_eq!(group_value(&[1, 0, 0], false), 4);
        assert_eq!(group_value(&[1, 0, 0], true), 1);
        let row = parse_pattern("0x4E64B0").unwrap();
        assert_eq!(hex_row(&row, 8, false), "4E 64 B0");
        assert_eq!(hex_row(&row[..20], 8, false), "4E 64 0B");
        assert_eq!(hex_row(&row[..8], 8, true), "72");
        assert_eq!(hex_row(&row[..10], 5, false), "09 19");
        assert_eq!(hex_bytes_at(&row, 0, 4, false), "4E 64 B0");
        assert_eq!(hex_bytes_at(&row, 4, 4, false), "E6 4B");
        assert_eq!(hex_bytes_at(&row, 30, 4, false), "");
        // ASCII "Hi" and ITA-2 "RY" (LSB first: R = 01010, Y = 10101 as sent).
        let hi = parse_pattern("0x4869").unwrap();
        assert_eq!(text_row(&hi, 8, false), "Hi");
        assert_eq!(text_row(&[0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1], 5, true), "RY");
        assert_eq!(group_char(0x7f, 8), '·');
        assert_eq!(group_char(b'A' as u32, 7), 'A');
    }
}
