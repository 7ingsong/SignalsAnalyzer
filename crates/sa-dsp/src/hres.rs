//! HRes ("HighResolution", SA 6.1.2.0): the wavelet-based sonogram mode that strongly lowers
//! the overall noise level and brings out spectral lines — SA: "a relative increase of
//! resolution … indispensable when looking for clock lines and studying harmonics", also for
//! speech and FSK/MFSK; resource-heavy, off by default.
//!
//! # Algorithm (per displayed column, along frequency)
//! The column's power in dB, `L[k]`, is decomposed with the **undecimated (à trous) B3-spline
//! wavelet transform** into details `d_1 … d_J` (J = [`HRES_LEVELS`], largest scale 32 bins)
//! and a smooth approximation (the background). In dB the periodogram's noise is additive
//! with a constant spread. Each level's threshold uses its **own measured** noise scale
//! `σ_j = MAD(d_j)/0.6745`, the MAD taken over the bins above the floor only (digital silence
//! does not make it 0). Measured per level because neighbouring periodogram bins are
//! correlated through the window's main lobe: white-noise factors would underestimate the
//! coarser levels' noise and keep noise (the review's 42 % of kept noise bins). Lines are
//! sparse, so the MAD stays a noise estimate. The significant positive structure is
//!
//! * fine: `r_f[k] = Σ_{j ≤ 3} d_j[k]·[d_j[k] > κ_j·σ_j]` (κ_1 = [`HRES_KAPPA_FINE`],
//!   κ_j = [`HRES_KAPPA`] for scales ≥ 2) — lines and tones (a Kaiser-8 main lobe is ≈ 6 bins);
//! * coarse scales (16, 32 bins) add their significant detail only where `r_f > 0`: a line's
//!   full excess counts, but the plateau next to a steep floor step (a filter edge), which the
//!   coarse scales alone see as "structure", does not (the ridge left along such an edge
//!   shrank from ≈ 38 to ≈ 11 bins in the prototype);
//! * `r = max(r(L), r_ctx·σ/σ_ctx)`: `r_ctx` the same analysis of `L_ctx`, the power mean of
//!   the column's STFT columns and of 4 STFT columns on each side spaced by a window length
//!   (`⌈N/hop⌉` hops: independent noise) — the time context — at the threshold
//!   [`HRES_KAPPA_CTX`] in its own measured noise units, rescaled to the column's units. A weak
//!   *stationary* line (a clock line) is consistent over time and stands out of the averaged
//!   noise; transients (MFSK symbols, speech) keep their own column's resolution. The context
//!   is recomputed from the samples (no state across tiles).
//!
//! Each bin is attenuated by `A[k] = G·clamp(1 − r[k]/F, 0, 1)²` dB (G = [`HRES_ATTEN_DB`],
//! F = [`HRES_FULL_DB`]): bins with an excess ≥ F keep their level **exactly**; the noise
//! floor, broadband energy and the leakage skirts of lines drop by up to G — the floor darkens,
//! broadband blocks are dimmed to a texture, lines look thinner, as in SA's comparison shots
//! (help item158).
//!
//! HRes is applied to the **displayed** column — after the time and frequency max-pooling of
//! the zoomed-out LOD levels (`sa_dsp::stft::Stft::compute_region_ext`) — so it works at every
//! zoom: applied before a max-pooling, the pooling would pick the surviving noise peaks and
//! undo it. The look therefore follows the displayed resolution. The per-column drop of the
//! median is returned with the tile, and the automatic display level adds it back (it depends
//! on the window and the pooling: 14–27 dB).
//!
//! **Measured** (sa-analysis `hres_sonogram` tests, Kaiser 8): white noise — the floor median
//! drops ≈ 29 dB at every zoom (pool 1…16, bin pool 4, 8×8), ≈ 13 % of the noise bins keep
//! their level (the time context's false keeps). A weak line ≈ 5 dB over the floor's mean:
//! contrast 4.6 → 21.4 dB, its bin's median −2.5 dB and mean power −1.3 dB (in the columns
//! where the context does not confirm it, it is dimmed too). A clear line keeps its level
//! exactly. **Trade-off:** κ_ctx sets weak-line keep vs noise keep — 2.0: noise 5 %, the weak
//! line lost in most columns; 1.5: noise 13 %, the line kept in most; a longer context (8 per
//! side) helps little for twice the cost. **Limitations:** on a weak line the brightest bin
//! can move by one bin (its neighbours are attenuated differently); a steep floor step (a
//! filter edge) keeps a ridge of ≈ 12 bins at full level on its high side (coarse scales see
//! the step as structure; gating by the fine scales shrank it from ≈ 38 bins). Cost: the
//! context's 8 extra FFTs per column dominate at pool 1 (≈ 15–20× the plain STFT there; the
//! extra is 8 FFTs per *output* column, small for zoomed-out views).
//!
//! Prototype comparison: a reassigned spectrogram / synchrosqueezing was rejected — it
//! concentrates stable lines but keeps the floor and turns noise into bright speckle; plain
//! wavelet shrinkage in the power domain wiped weak harmonics and blackened the floor.

/// Wavelet levels (largest scale `2^J` bins); fewer for short columns.
pub const HRES_LEVELS: usize = 5;
/// Levels whose significant detail always counts (finer structure: lines, tones).
pub const HRES_FINE_LEVELS: usize = 3;
/// Significance threshold of the column's finest detail, in noise standard deviations.
pub const HRES_KAPPA_FINE: f32 = 2.5;
/// Significance threshold of the column's details at scales ≥ 2.
pub const HRES_KAPPA: f32 = 2.5;
/// Significance threshold of the time context's details (all scales), in the context's own
/// noise standard deviations.
pub const HRES_KAPPA_CTX: f32 = 1.5;
/// Attenuation of insignificant bins (noise floor, broadband, leakage), dB.
pub const HRES_ATTEN_DB: f32 = 30.0;
/// Significant excess above which a bin keeps its full level, dB.
pub const HRES_FULL_DB: f32 = 3.0;
/// Smallest noise scale (dB): a noiseless column (synthetic tones) has MAD 0.
const MIN_SIGMA_DB: f32 = 0.05;

/// B3-spline smoothing kernel.
const B3: [f32; 5] = [1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0];

/// Reusable buffers for [`hres_column`] (one per worker thread).
#[derive(Debug, Default, Clone)]
pub struct HresScratch {
    c: Vec<f32>,
    s: Vec<f32>,
    fine: Vec<f32>,
    coarse: Vec<f32>,
    r: Vec<f32>,
    tmp: Vec<f32>,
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

/// Apply HRes to one column of dB values in place (see the module docs). `context`: the
/// time-context column (same length, dB), if any. Values at or below `floor_db` (digital
/// silence) are left as they are; results never go below `floor_db`.
pub fn hres_column(
    col: &mut [f32],
    context: Option<&[f32]>,
    floor_db: f32,
    scratch: &mut HresScratch,
) {
    let n = col.len();
    if hres_levels(n) == 0 {
        return;
    }
    let sigma_own = significance(col, floor_db, HRES_KAPPA_FINE, HRES_KAPPA, scratch);
    let mut r = std::mem::take(&mut scratch.r);
    if let Some(ctx) = context.filter(|c| c.len() == n) {
        // The context's significant excess at a higher threshold in its own noise units (its
        // averaged noise has a smaller spread σ_ctx), rescaled to the column's units — so its
        // ordinary ripple neither clears the threshold nor reaches F.
        let sigma_ctx = significance(ctx, floor_db, HRES_KAPPA_CTX, HRES_KAPPA_CTX, scratch);
        let k = sigma_own / sigma_ctx.max(1e-6);
        for (a, &b) in r.iter_mut().zip(scratch.r.iter()) {
            *a = a.max(b * k);
        }
    }
    for (v, &rk) in col.iter_mut().zip(r.iter()) {
        if *v <= floor_db {
            continue;
        }
        let x = (1.0 - rk / HRES_FULL_DB).clamp(0.0, 1.0);
        *v = (*v - HRES_ATTEN_DB * x * x).max(floor_db);
    }
    scratch.r = r;
}

/// The significant positive structure `r` of the dB column `l` into `scratch.r`; returns the
/// noise scale σ (dB).
fn significance(
    l: &[f32],
    floor_db: f32,
    kappa_fine: f32,
    kappa_coarse: f32,
    scratch: &mut HresScratch,
) -> f32 {
    let n = l.len();
    let levels = hres_levels(n);
    let HresScratch {
        c,
        s,
        fine,
        coarse,
        r,
        tmp,
    } = scratch;
    c.clear();
    c.extend_from_slice(l);
    s.resize(n, 0.0);
    fine.clear();
    fine.resize(n, 0.0);
    coarse.clear();
    coarse.resize(n, 0.0);
    let mut sigma = MIN_SIGMA_DB;
    for j in 0..levels {
        let step = 1usize << j;
        smooth(c, s, step);
        // Noise scale of this level, measured (MAD of the details of the bins above the
        // floor): neighbouring periodogram bins are correlated through the window's main
        // lobe, so the white-noise factors would underestimate the coarser levels' noise.
        tmp.clear();
        tmp.extend(
            c.iter()
                .zip(s.iter())
                .zip(l)
                .filter(|(_, v)| **v > floor_db)
                .map(|((a, b), _)| (a - b).abs()),
        );
        let sigma_j = if tmp.len() >= 8 {
            let mid = tmp.len() / 2;
            (*tmp.select_nth_unstable_by(mid, f32::total_cmp).1 / 0.6745).max(MIN_SIGMA_DB)
        } else {
            MIN_SIGMA_DB
        };
        if j == 0 {
            sigma = sigma_j;
        }
        let kappa = if j == 0 { kappa_fine } else { kappa_coarse };
        let t = kappa * sigma_j;
        let acc = if j < HRES_FINE_LEVELS {
            &mut *fine
        } else {
            &mut *coarse
        };
        for ((o, &a), &b) in acc.iter_mut().zip(c.iter()).zip(s.iter()) {
            let d = a - b;
            if d > t {
                *o += d;
            }
        }
        std::mem::swap(c, s);
    }
    r.clear();
    r.extend(
        fine.iter()
            .zip(coarse.iter())
            .map(|(&f, &g)| if f > 0.0 { f + g } else { 0.0 }),
    );
    sigma
}

/// Median of the values above `floor_db` (`floor_db` if there are none), using `tmp`.
pub fn median_above(v: &[f32], floor_db: f32, tmp: &mut Vec<f32>) -> f32 {
    tmp.clear();
    tmp.extend(v.iter().copied().filter(|&x| x > floor_db));
    if tmp.is_empty() {
        return floor_db;
    }
    let mid = tmp.len() / 2;
    *tmp.select_nth_unstable_by(mid, f32::total_cmp).1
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
        hres_column(&mut col, None, -300.0, &mut HresScratch::default());
        assert_eq!(col[500], before[500], "line level kept exactly");
        let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
        let drop = mean(&before[100..400]) - mean(&col[100..400]);
        assert!(drop > 0.3 * HRES_ATTEN_DB, "floor dropped by {drop} dB");
    }

    /// Digital silence in part of the column (a filtered or zero-padded band) does not break
    /// the noise scale: the noisy part is still processed.
    #[test]
    fn partial_silence_keeps_the_noise_scale() {
        let mut col = noise_col(1024, 5, -80.0);
        for v in &mut col[600..] {
            *v = -300.0;
        }
        let before = col.clone();
        hres_column(&mut col, None, -300.0, &mut HresScratch::default());
        let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
        assert!(mean(&before[100..500]) - mean(&col[100..500]) > 5.0);
        assert!(col[600..].iter().all(|&v| v == -300.0));
    }

    /// Silence stays silence; the result never goes below the floor; deterministic.
    #[test]
    fn silence_and_determinism() {
        let mut z = vec![-300.0f32; 64];
        hres_column(&mut z, None, -300.0, &mut HresScratch::default());
        assert!(z.iter().all(|&v| v == -300.0));
        let a0 = noise_col(777, 9, -40.0);
        let (mut a, mut b) = (a0.clone(), a0);
        let mut s = HresScratch::default();
        hres_column(&mut a, None, -300.0, &mut s);
        hres_column(&mut b, None, -300.0, &mut HresScratch::default());
        assert_eq!(a, b);
        assert!(a.iter().all(|&v| v >= -300.0));
    }
}
