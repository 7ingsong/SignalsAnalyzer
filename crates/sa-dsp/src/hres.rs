//! HRes ("HighResolution", SA 6.1.2.0) — SA's method (SA 6.2.6.7, GitHub issue #4).
//!
//! HRes is a **sharpening (unsharp-mask) filter along the frequency axis** of every displayed
//! column. It adds no real frequency resolution: traces get narrower and the floor darker
//! and flatter, with small artefacts where two signals share a column. Each column is
//! rescaled to its own strongest signal, so relative levels are distorted — levels must not
//! be measured with HRes on.
//!
//! * Kernel length in pixels, for a plot of height `H` showing `B` bins
//!   ([`hres_kernel_px`]): `L = (round(H/B) + 1)·18`, limited to `H/2 − 1`, made odd.
//! * Kernel: −1 at every tap and `L` at the centre (sum = 1). Zero-phase convolution along
//!   the column, zero outside it ([`hres_column`]):
//!   `y[k] = L·x[k] − Σ x[k+j]`, `0 < |j| ≤ (L−1)/2`.
//! * Rescaling: `y` is multiplied by `(max(x) + 1) / max(y)`, so the strongest signal of the
//!   column keeps its level (+1); values ≤ 0 go to the bottom of the scale (0).
//!
//! **The display** ([`hres_view_column`]) does not cut the column at the plot edges: real SA
//! 6.2.6.7 (a frequency-zoomed HRes view of a test file) shows the floor uniformly dark right
//! up to the edges, while zero padding at the view's edges would brighten the edge rows. So
//! the kernel runs over the real neighbouring bins beyond the view (the whole spectrum
//! column), with the edge value repeated only at the true spectrum ends, and the rescale uses
//! the **visible** maxima — strong signals outside the view do not darken it. [`hres_column`]
//! is the literal zero-padded formula on a whole column.
//!
//! SA applies it to the colour indices, after its gamma table and the interpolation to
//! pixels. Here it acts on SA's level in dB ([`crate::level::sa_level`], 0 = silence) of the
//! displayed (frequency max-pooled) column, with `L` converted from pixels to the column's
//! bins with the current pixels per bin ([`hres_kernel_bins`]); the picture is recomputed
//! when HRes, the plot height or the frequency zoom change. Cost: O(bins) per column (prefix
//! sums), independent of `L`.

/// Pixels per step of the kernel length (`L = (round(H/B) + 1)·18`).
pub const HRES_STEP_PX: usize = 18;

/// SA's kernel length in pixels for a plot `height_px` high showing `bins` bins:
/// `(round(H/B) + 1)·18`, limited to `H/2 − 1`, made odd (decremented when even), ≥ 1.
pub fn hres_kernel_px(height_px: f64, bins: f64) -> usize {
    if !(height_px.is_finite() && bins.is_finite() && height_px > 0.0 && bins > 0.0) {
        return 1;
    }
    let ppb = (height_px / bins).round().min(1e6) as usize;
    let cap = ((height_px / 2.0).floor() as usize).saturating_sub(1);
    let l = ((ppb + 1) * HRES_STEP_PX).min(cap).max(1);
    if l.is_multiple_of(2) { l - 1 } else { l }
}

/// The kernel length `l_px` (pixels) in bins of a column drawn with `px_per_bin` pixels per
/// bin: `round(l_px / px_per_bin)`, made odd, ≥ 1.
pub fn hres_kernel_bins(l_px: usize, px_per_bin: f64) -> usize {
    if !(px_per_bin.is_finite() && px_per_bin > 0.0) {
        return 1;
    }
    let l = (l_px as f64 / px_per_bin).round().clamp(1.0, 1e7) as usize;
    if l.is_multiple_of(2) { l + 1 } else { l }
}

/// Apply HRes with an odd kernel of `len` taps to one column of SA levels (dB ≥ 0) in place;
/// `scratch` holds the prefix sums. Columns of ≤ 1 value and `len ≤ 1` are left unchanged.
pub fn hres_column(x: &mut [f32], len: usize, scratch: &mut Vec<f64>) {
    let n = x.len();
    if n <= 1 || len <= 1 {
        return;
    }
    let half = (len - 1) / 2;
    let l = (2 * half + 1) as f64;
    // Prefix sums: s[i] = Σ x[0..i].
    scratch.clear();
    scratch.reserve(n + 1);
    scratch.push(0.0);
    let mut acc = 0.0f64;
    let mut max_x = f32::NEG_INFINITY;
    for &v in x.iter() {
        acc += f64::from(v);
        scratch.push(acc);
        max_x = max_x.max(v);
    }
    // y[k] = L·x[k] − (Σ_{|j| ≤ half} x[k+j] − x[k]) = (L + 1)·x[k] − window sum.
    let mut max_y = f64::NEG_INFINITY;
    for (k, v) in x.iter_mut().enumerate() {
        let a = k.saturating_sub(half);
        let b = (k + half + 1).min(n);
        let y = (l + 1.0) * f64::from(*v) - (scratch[b] - scratch[a]);
        max_y = max_y.max(y);
        *v = y as f32;
    }
    let scale = if max_y > 0.0 {
        (f64::from(max_x) + 1.0) / max_y
    } else {
        0.0
    };
    for v in x.iter_mut() {
        *v = ((f64::from(*v) * scale) as f32).max(0.0);
    }
}

/// HRes for the display: the kernel of `len` taps runs over the whole column `x` (SA levels,
/// dB ≥ 0) with the edge values repeated beyond its ends (the true spectrum ends), and the
/// result is rescaled by `(max(x[vis]) + 1) / max(y[vis])` — the visible maxima — then
/// clipped at 0. Every value of `x` is replaced (outside `vis` too, consistently scaled).
/// Columns of ≤ 1 value, `len ≤ 1` or an empty `vis` are left unchanged.
pub fn hres_view_column(
    x: &mut [f32],
    len: usize,
    vis: std::ops::Range<usize>,
    scratch: &mut Vec<f64>,
) {
    let n = x.len();
    let vis = vis.start.min(n)..vis.end.min(n);
    if n <= 1 || len <= 1 || vis.is_empty() {
        return;
    }
    let half = (len - 1) / 2;
    let l = (2 * half + 1) as f64;
    scratch.clear();
    scratch.reserve(n + 1);
    scratch.push(0.0);
    let mut acc = 0.0f64;
    for &v in x.iter() {
        acc += f64::from(v);
        scratch.push(acc);
    }
    let max_x = x[vis.clone()]
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let (first, last) = (f64::from(x[0]), f64::from(x[n - 1]));
    let mut y = Vec::with_capacity(n);
    for (k, &v) in x.iter().enumerate() {
        let a = k as isize - half as isize;
        let b = k + half + 1;
        let below = (-a).max(0) as f64;
        let above = b.saturating_sub(n) as f64;
        let (a, b) = (a.max(0) as usize, b.min(n));
        let sum = scratch[b] - scratch[a] + below * first + above * last;
        y.push((l + 1.0) * f64::from(v) - sum);
    }
    let max_y = y[vis].iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let scale = if max_y > 0.0 {
        (f64::from(max_x) + 1.0) / max_y
    } else {
        0.0
    };
    for (v, yk) in x.iter_mut().zip(y) {
        *v = ((yk * scale) as f32).max(0.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernel_length_in_pixels() {
        // 900 px showing 513 bins: round(1.75) = 2 → 54 → odd 53.
        assert_eq!(hres_kernel_px(900.0, 513.0), 53);
        // Zoomed out (many bins per pixel): round → 0 → 18 → 17.
        assert_eq!(hres_kernel_px(900.0, 8193.0), 17);
        // Zoomed in: 10 px per bin → 198 → 197.
        assert_eq!(hres_kernel_px(1000.0, 100.0), 197);
        // Limited to H/2 − 1 (made odd): 100 px, 10 px per bin → 198 → cap 49.
        assert_eq!(hres_kernel_px(100.0, 10.0), 49);
        assert_eq!(hres_kernel_px(102.0, 10.0), 49); // cap 50 → 49
        assert_eq!(hres_kernel_px(0.0, 10.0), 1);
        assert_eq!(hres_kernel_px(3.0, 10.0), 1);
        assert!(hres_kernel_px(1234.0, 77.0) % 2 == 1);
    }

    #[test]
    fn kernel_length_in_bins() {
        assert_eq!(hres_kernel_bins(53, 1.0), 53);
        assert_eq!(hres_kernel_bins(53, 2.0), 27); // 26.5 → 27 (odd)
        assert_eq!(hres_kernel_bins(17, 0.5), 35); // 34 → 35
        assert_eq!(hres_kernel_bins(197, 10.0), 21); // 19.7 → 20 → 21
        assert_eq!(hres_kernel_bins(1, 100.0), 1);
        assert_eq!(hres_kernel_bins(17, 0.0), 1);
    }

    /// The defining formula on a small column, against a direct evaluation.
    #[test]
    fn unsharp_mask_formula_and_rescale() {
        let x0 = [0.0f32, 10.0, 20.0, 50.0, 20.0, 10.0, 0.0, 5.0];
        let len = 3;
        let mut direct = [0.0f64; 8];
        for k in 0..8 {
            let mut s = 3.0 * f64::from(x0[k]);
            for j in [-1i32, 1] {
                let i = k as i32 + j;
                if (0..8).contains(&i) {
                    s -= f64::from(x0[i as usize]);
                }
            }
            direct[k] = s;
        }
        let max_y = direct.iter().copied().fold(f64::MIN, f64::max);
        let scale = (50.0 + 1.0) / max_y;
        let mut x = x0;
        hres_column(&mut x, len, &mut Vec::new());
        for k in 0..8 {
            let want = (direct[k] * scale).max(0.0) as f32;
            assert!((x[k] - want).abs() < 1e-4, "k {k}: {} vs {want}", x[k]);
        }
        // The strongest signal keeps its level + 1; the shoulders are pushed down.
        assert!((x[3] - 51.0).abs() < 1e-4);
        assert!(x[2] < x0[2] && x[0] == 0.0 && x[6] == 0.0);
    }

    /// A line over a flat floor: the line keeps its level (+1), the floor goes to 0, the
    /// trace gets narrower; kernel sum = 1, so a flat column far from the edges is unchanged
    /// before rescaling.
    #[test]
    fn line_over_flat_floor() {
        let mut x = vec![20.0f32; 200];
        for (k, v) in [(99, 40.0), (100, 60.0), (101, 40.0)] {
            x[k] = v;
        }
        hres_column(&mut x, 17, &mut Vec::new());
        assert!((x[100] - 61.0).abs() < 1e-3, "{}", x[100]);
        assert!(x[99] < 0.7 * 61.0, "shoulder {}", x[99]);
        // Floor away from the line and the edges: the kernel sums to 1, so y = floor = 20
        // before the rescale 61 / max(y).
        let y_peak = 18.0 * 60.0 - (2.0 * 40.0 + 14.0 * 20.0 + 60.0);
        let want = 20.0 * 61.0 / y_peak;
        assert!((x[50] - want as f32).abs() < 1e-3, "{} vs {want}", x[50]);
        assert!(x.iter().all(|&v| v >= 0.0));
    }

    #[test]
    fn degenerate_columns() {
        let mut x = vec![0.0f32; 10];
        hres_column(&mut x, 5, &mut Vec::new());
        assert!(x.iter().all(|&v| v == 0.0), "silence stays silence");
        let mut one = vec![7.0f32];
        hres_column(&mut one, 5, &mut Vec::new());
        assert_eq!(one, [7.0]);
        let mut x = vec![1.0f32, 2.0, 3.0];
        hres_column(&mut x, 1, &mut Vec::new());
        assert_eq!(x, [1.0, 2.0, 3.0]);
        // Kernel longer than the column: still finite and non-negative.
        let mut x = vec![1.0f32, 9.0, 1.0];
        hres_column(&mut x, 101, &mut Vec::new());
        assert!(x.iter().all(|v| v.is_finite() && *v >= 0.0));
        assert!((x[1] - 10.0).abs() < 1e-4);
    }

    /// The display variant: no edge brightening at the view's edges (real neighbours), none
    /// at the spectrum ends (repeated edge), and the visible maximum sets the scale.
    #[test]
    fn view_column_uses_neighbours_and_visible_maximum() {
        // Flat floor 20 dB, a strong tone outside the view (bin 10), a weaker one inside (100).
        let mut x = vec![20.0f32; 300];
        x[10] = 80.0;
        x[100] = 50.0;
        let vis = 60..160;
        let mut v = x.clone();
        hres_view_column(&mut v, 21, vis.clone(), &mut Vec::new());
        // The visible line keeps its level + 1 (the stronger tone outside does not dim it).
        assert!((v[100] - 51.0).abs() < 1e-3, "{}", v[100]);
        // The floor inside the view is flat up to its edges (no brightening at 60 / 159).
        let floor = v[130];
        for k in [60, 61, 62, 157, 158, 159] {
            assert!((v[k] - floor).abs() < 1e-3, "bin {k}: {} vs {floor}", v[k]);
        }
        // Flat column, whole view: the true ends do not brighten either.
        let mut f = vec![20.0f32; 50];
        f[25] = 40.0;
        hres_view_column(&mut f, 11, 0..50, &mut Vec::new());
        assert!((f[0] - f[10]).abs() < 1e-3 && (f[49] - f[40]).abs() < 1e-3);
        assert!((f[25] - 41.0).abs() < 1e-3);
        // Against a direct evaluation with repeated edges.
        let x0 = [3.0f32, 9.0, 1.0, 4.0, 7.0, 2.0];
        let mut d = [0.0f64; 6];
        for k in 0..6 {
            let mut s = 5.0 * f64::from(x0[k]);
            for j in -2i32..=2 {
                if j != 0 {
                    s -= f64::from(x0[(k as i32 + j).clamp(0, 5) as usize]);
                }
            }
            d[k] = s;
        }
        let my = d[1..4].iter().copied().fold(f64::MIN, f64::max);
        let sc = (9.0 + 1.0) / my;
        let mut g = x0;
        hres_view_column(&mut g, 5, 1..4, &mut Vec::new());
        for k in 0..6 {
            assert!((g[k] - (d[k] * sc).max(0.0) as f32).abs() < 1e-4, "k {k}");
        }
        let mut u = x0;
        hres_view_column(&mut u, 5, 3..3, &mut Vec::new());
        assert_eq!(u, x0);
    }
}
