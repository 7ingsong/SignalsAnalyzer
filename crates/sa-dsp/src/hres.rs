//! HRes ("HighResolution", SA 6.1.2.0): the wavelet-based sonogram mode that strongly lowers
//! the overall noise level and brings out spectral lines — SA: "a relative increase of
//! resolution … indispensable when looking for clock lines and studying harmonics", also for
//! speech and FSK/MFSK; resource-heavy, off by default.
//!
//! # Algorithm (per STFT column, along frequency)
//! The column's power in dB, `L[k]`, is decomposed with the **undecimated (à trous) B3-spline
//! wavelet transform** into details `d_1 … d_J` and a smooth approximation `a_J` (scale
//! `2^J` bins): `L = a_J + Σ d_j`. In dB the periodogram's noise is additive with a constant
//! spread, so one noise scale fits the whole column: `σ = MAD(d_1)/0.6745/ν_1` (`ν_j`: the
//! transform's noise factors for white noise). The *significant positive structure*
//! `r[k] = Σ_j d_j[k]·[d_j[k] > κ·σ·ν_j]` (κ = [`HRES_KAPPA`]) is the excess of lines and
//! tones over the local background. Each bin is then attenuated by
//! `A[k] = G·clamp(1 − r[k]/F, 0, 1)` dB (G = [`HRES_ATTEN_DB`], F = [`HRES_FULL_DB`]):
//!
//! * bins whose excess is ≥ F dB keep their level **exactly** (line levels and frequencies are
//!   untouched, so measurements, ALC and the automatic level still work);
//! * the noise floor, broadband energy (smooth across frequency, i.e. in `a_J`) and the
//!   leakage skirts of lines drop by up to G dB — the floor darkens, broadband blocks are
//!   dimmed to a texture and lines look thinner, as in SA's comparison shots (item158).
//!
//! Each column is processed on its own (no state across columns), so the result does not
//! depend on the tile, the band or the zoom level it is computed for, and it is deterministic.
//! Cost: `J` 5-tap convolutions and one median selection per column — about the cost of the
//! FFT itself (see the `hres` benchmark test in `sa-analysis`).
//!
//! Prototype comparison (fix "hres" report): a reassigned spectrogram / synchrosqueezing was
//! rejected — it concentrates stable lines but keeps the floor and turns noise into bright
//! speckle; plain wavelet shrinkage in the power domain wiped weak harmonics and blackened the
//! floor completely. This dB-domain significance mask matched SA's look best.

/// Wavelet levels (largest scale `2^J` bins); fewer for short columns.
pub const HRES_LEVELS: usize = 5;
/// Significance threshold of a detail coefficient, in noise standard deviations.
pub const HRES_KAPPA: f32 = 2.5;
/// Attenuation of insignificant bins (noise floor, broadband, leakage), dB.
pub const HRES_ATTEN_DB: f32 = 30.0;
/// Significant excess above which a bin keeps its full level, dB.
pub const HRES_FULL_DB: f32 = 3.0;
/// Measured drop of the median of a white-noise sonogram under HRes (21.0–21.4 dB for SizeFFT
/// 256…8192; its 99.5th percentile is unchanged). The automatic display level adds it back to
/// the median, so HRes keeps the plain view's Top (colours) and only darkens the floor.
pub const HRES_MEDIAN_DROP_DB: f32 = 21.0;
/// Smallest noise scale (dB): a noiseless column (synthetic tones) has MAD 0.
const MIN_SIGMA_DB: f32 = 0.05;

/// Noise factors `ν_j` of the B3-spline à trous transform for white Gaussian noise (the
/// standard deviation of `d_j` for unit noise; Starck & Murtagh).
const NOISE_FACTORS: [f32; 6] = [0.889, 0.200, 0.086, 0.041, 0.020, 0.010];

/// B3-spline smoothing kernel.
const B3: [f32; 5] = [1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0];

/// Reusable buffers for [`hres_column`] (one per worker thread).
#[derive(Debug, Default, Clone)]
pub struct HresScratch {
    c: Vec<f32>,
    s: Vec<f32>,
    r: Vec<f32>,
    d1: Vec<f32>,
}

/// Levels used for a column of `n` bins: the largest scale must fit the column
/// (`4·2^(J−1) < n`); 0 for columns shorter than 8 bins (left unchanged).
pub fn hres_levels(n: usize) -> usize {
    let mut j = 0;
    while j < HRES_LEVELS && 4 * (1usize << j) < n {
        j += 1;
    }
    if n < 8 { 0 } else { j }
}

/// Apply HRes to one column of dB values in place (see the module docs). Values at or below
/// `floor_db` (digital silence) are left as they are; results never go below `floor_db`.
pub fn hres_column(col: &mut [f32], floor_db: f32, scratch: &mut HresScratch) {
    let n = col.len();
    let levels = hres_levels(n);
    if levels == 0 {
        return;
    }
    let HresScratch { c, s, r, d1 } = scratch;
    c.clear();
    c.extend_from_slice(col);
    s.resize(n, 0.0);
    r.clear();
    r.resize(n, 0.0);
    // Details of each level, reconstructed on the fly; σ needs d_1 first.
    d1.resize(n, 0.0);
    let mut sigma = 0.0f32;
    for j in 0..levels {
        let step = 1usize << j;
        smooth(c, s, step);
        if j == 0 {
            for ((d, &a), &b) in d1.iter_mut().zip(c.iter()).zip(s.iter()) {
                *d = a - b;
            }
            sigma = (mad(d1, r) / 0.6745 / NOISE_FACTORS[0]).max(MIN_SIGMA_DB);
            r.fill(0.0);
        }
        let t = HRES_KAPPA * sigma * NOISE_FACTORS[j.min(NOISE_FACTORS.len() - 1)];
        for ((rk, &a), &b) in r.iter_mut().zip(c.iter()).zip(s.iter()) {
            let d = a - b;
            if d > t {
                *rk += d;
            }
        }
        std::mem::swap(c, s);
    }
    for (v, &rk) in col.iter_mut().zip(r.iter()) {
        if *v <= floor_db {
            continue;
        }
        let att = HRES_ATTEN_DB * (1.0 - rk / HRES_FULL_DB).clamp(0.0, 1.0);
        *v = (*v - att).max(floor_db);
    }
}

/// `out = c * h_step` (B3 kernel with holes of `step`, mirror boundary).
fn smooth(c: &[f32], out: &mut [f32], step: usize) {
    let n = c.len();
    let reach = 2 * step;
    let mirror = |i: isize| -> f32 {
        // Mirror without repeating the edge sample (period 2n − 2).
        let p = 2 * (n as isize - 1);
        let mut i = i.rem_euclid(p.max(1));
        if i >= n as isize {
            i = p - i;
        }
        c[i as usize]
    };
    let edge = |k: usize| -> f32 {
        let k = k as isize;
        let st = step as isize;
        B3.iter()
            .enumerate()
            .map(|(m, &h)| h * mirror(k + (m as isize - 2) * st))
            .sum()
    };
    if n <= 2 * reach {
        for (k, o) in out.iter_mut().enumerate() {
            *o = edge(k);
        }
        return;
    }
    for (k, o) in out.iter_mut().enumerate().take(reach) {
        *o = edge(k);
    }
    for k in reach..n - reach {
        out[k] = B3[0] * c[k - reach]
            + B3[1] * c[k - step]
            + B3[2] * c[k]
            + B3[3] * c[k + step]
            + B3[4] * c[k + reach];
    }
    for (k, o) in out.iter_mut().enumerate().skip(n - reach) {
        *o = edge(k);
    }
}

/// Median absolute value of `d` (uses `tmp` as scratch).
fn mad(d: &[f32], tmp: &mut Vec<f32>) -> f32 {
    tmp.clear();
    tmp.extend(d.iter().map(|v| v.abs()));
    let mid = tmp.len() / 2;
    let (_, m, _) = tmp.select_nth_unstable_by(mid, f32::total_cmp);
    *m
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo-random dB noise column of a periodogram (exponential power).
    fn noise_col(n: usize, seed: u64, level_db: f32) -> Vec<f32> {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let u = ((x >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
                level_db + (10.0 * (-u.ln()).log10()) as f32
            })
            .collect()
    }

    #[test]
    fn levels_fit_the_column() {
        assert_eq!(hres_levels(4), 0);
        assert_eq!(hres_levels(9), 2);
        assert_eq!(hres_levels(513), HRES_LEVELS);
    }

    /// A line keeps its level; the floor around it drops by ≈ G dB.
    #[test]
    fn line_kept_floor_attenuated() {
        let mut col = noise_col(1024, 3, -80.0);
        for (k, v) in [(499, -60.0), (500, -50.0), (501, -60.0)] {
            col[k] = v;
        }
        let before = col.clone();
        hres_column(&mut col, -300.0, &mut HresScratch::default());
        assert_eq!(col[500], before[500], "line level kept exactly");
        let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
        let drop = mean(&before[100..400]) - mean(&col[100..400]);
        assert!(drop > 0.4 * HRES_ATTEN_DB, "floor dropped by {drop} dB");
    }

    /// Silence stays silence; the result never goes below the floor; deterministic.
    #[test]
    fn silence_and_determinism() {
        let mut z = vec![-300.0f32; 64];
        hres_column(&mut z, -300.0, &mut HresScratch::default());
        assert!(z.iter().all(|&v| v == -300.0));
        let a0 = noise_col(777, 9, -40.0);
        let (mut a, mut b) = (a0.clone(), a0);
        let mut s = HresScratch::default();
        hres_column(&mut a, -300.0, &mut s);
        hres_column(&mut b, -300.0, &mut HresScratch::default());
        assert_eq!(a, b);
        assert!(a.iter().all(|&v| v >= -300.0));
    }
}
