//! Bit stream viewer (D-30): raster of bits with a variable row width, period search and sync
//! word search, for bits from PhasePlane, FSK-2 / MFSK or a file.
//!
//! * [`parse_bits`]: 0/1 text (other characters ignored), HEX with `x` separators (`A5x3C`;
//!   `0x` prefixes are dropped, a lone nibble gives 4 bits), or binary bytes (MSB first).
//! * [`transform`]: invert (`b → 1 − b`) and differential decoding (`b_k ⊕ b_{k−1}`).
//! * [`find_periods`]: FFT autocorrelation of the ±1 sequence pooled over the multiples of
//!   each candidate period, ranked by significance ([`find_periods_with`]); the best ones are
//!   suggested row widths — a frame of `P` bits makes the raster vertical at width `P`.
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
    /// Normalized autocorrelation at that lag.
    pub score: f64,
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

/// Suggested row widths (module docs), best first, at most `n`.
pub fn find_periods(bits: &[u8], max: usize, n: usize) -> Vec<PeriodCandidate> {
    find_periods_with(bits, max, n, &|_| std::ops::ControlFlow::Continue(())).unwrap_or_default()
}

/// Significance (z) a period must reach (k/√N rule; see [`find_periods_with`]). With up to
/// 16 384 candidate periods, random bits exceed 4.5 with a probability of ≈ 5 % per stream at
/// most at one candidate, while a 32-bit sync word in 12 frames of 3000 bits reaches ≈ 4.7.
pub const PERIOD_Z: f64 = 4.5;
/// Shortest lag pooled into a period's score (bits).
pub const MIN_POOLED_LAG: usize = 96;
/// Default largest period searched by the bit viewer.
pub const MAX_PERIOD: usize = 16_384;
/// The multiples `kP` of a candidate period are pooled up to `POOL_LAGS·max` bits.
pub const POOL_LAGS: usize = 16;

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

/// [`find_periods`] with progress / cancellation (`None` when cancelled).
///
/// The autocorrelation `R(L) = Σ c_i·c_{i+L}` of the ±1 sequence (mean removed) is computed
/// for the lags up to [`POOL_LAGS`]·`max` block-wise by FFT ([`block_acf`]: `O(N log max)`
/// time, `O(max)` memory). A frame of `P` bits repeats its sync
/// word at every multiple of `P`, so the score of `P` pools the lags `P, 2P, 3P, …`:
/// `S(P) = Σ_k R(kP) / (σ²·Σ_k (N − kP))` (a normalized correlation) and its significance
/// `z(P) = Σ_k R(kP) / (σ²·√Σ_k (N − kP))` (≈ N(0, 1) for random bits), over the multiples
/// [`MIN_POOLED_LAG`] `≤ kP ≤` [`POOL_LAGS`]·`max`. Candidates are local maxima of `z` with `z ≥` [`PERIOD_Z`],
/// ranked by the lower confidence bound `S − 2/√pairs` (multiples of a shorter candidate with
/// ≥ 80 % of its `S` dropped): the frame period has the highest per-pair correlation even for
/// long frames whose single-lag correlation is drowned in noise (a 32-bit sync in 3000-bit
/// frames), while a divisor pools empty lags.
pub fn find_periods_with(
    bits: &[u8],
    max: usize,
    n: usize,
    progress: sa_dsp::Progress<'_>,
) -> Option<Vec<PeriodCandidate>> {
    let len = bits.len();
    let max = max.min(len / 2);
    if max < 2 {
        return Some(Vec::new());
    }
    let ones = bits.iter().filter(|&&b| b & 1 == 1).count() as f64;
    let mean = (2.0 * ones - len as f64) / len as f64;
    let var = 1.0 - mean * mean;
    if var < 1e-12 {
        return Some(Vec::new());
    }
    // Lags pooled: up to POOL_LAGS·max (and the stream).
    let lmax = (POOL_LAGS * max).min(len - 1);
    let r = block_acf(bits, mean, lmax, progress)?;
    let mut z = vec![0.0f64; max + 2];
    let mut score = vec![0.0f64; max + 2];
    // Lower confidence bound of S (S − 2σ, σ = 1/√pairs): ranks reliable candidates first.
    let mut lcb = vec![0.0f64; max + 2];
    for p in 2..=max + 1 {
        let (mut sr, mut pairs) = (0.0, 0.0);
        // Lags below MIN_POOLED_LAG are left out: they are dominated by the internal structure
        // of a sync word (e.g. 0101… gives every short even lag a high correlation).
        let mut l = p * MIN_POOLED_LAG.div_ceil(p);
        while l <= lmax {
            sr += r[l];
            pairs += (len - l) as f64;
            l += p;
        }
        if pairs > 0.0 {
            score[p] = sr / (var * pairs);
            z[p] = sr / (var * pairs.sqrt());
            lcb[p] = score[p] - 2.0 / pairs.sqrt();
        }
    }
    let mut cand: Vec<(PeriodCandidate, f64)> = (2..=max)
        .filter(|&p| z[p] >= PERIOD_Z && z[p] >= z[p - 1] && z[p] >= z[p + 1])
        .map(|p| {
            (
                PeriodCandidate {
                    period: p,
                    score: score[p],
                },
                lcb[p],
            )
        })
        .collect();
    // Rank the significant candidates by their per-pair correlation S (lower bound): the frame
    // period has the highest S (a divisor pools empty lags, S halves; a sync word with
    // internal structure makes short divisors significant but weakly correlated). Multiples
    // have the same S up to noise: a multiple of a shorter candidate with ≥ 80 % of its S is
    // dropped.
    let all = cand.clone();
    cand.retain(|(c, lc)| {
        !all.iter().any(|(o, lo)| {
            o.period < c.period
                && c.period % o.period == 0
                && (o.score >= 0.8 * c.score || lo >= lc)
        })
    });
    cand.sort_by(|a, b| b.1.total_cmp(&a.1));
    cand.truncate(n);
    let _ = progress(1.0);
    Some(cand.into_iter().map(|c| c.0).collect())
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

#[cfg(test)]
mod tests {
    use super::*;

    /// D-30: a width with a score below 0.3 is weak.
    #[test]
    fn weak_widths() {
        let c = |score| PeriodCandidate { period: 45, score };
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
}
