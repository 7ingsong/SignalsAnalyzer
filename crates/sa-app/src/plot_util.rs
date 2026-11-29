//! Helpers for the egui_plot windows (WaveForm, Spectrum, ACF): min/max decimation of long
//! series to the screen resolution, and small formatting utilities.

/// Block size of the first pyramid level.
const BASE: usize = 64;
/// Ratio between pyramid levels.
const FAN: usize = 8;

/// Min/max pyramid of a series: level `k` holds the min and max of blocks of `64·8ᵏ` samples.
/// [`Pyramid::range`] answers "min and max of samples `[a, b)`" in `O(levels·8)` block reads
/// (plus at most 64 raw samples at each end), so a waveform of 10⁹ samples can be drawn per
/// pixel column at any zoom without scanning it. Memory ≈ 1/8 of the `f32` series.
#[derive(Debug, Clone, Default)]
pub struct Pyramid {
    levels: Vec<Level>,
}

#[derive(Debug, Clone)]
struct Level {
    block: usize,
    min: Vec<f32>,
    max: Vec<f32>,
}

impl Pyramid {
    /// Build from `len` values `get(i)` (NaN/inf ignored).
    pub fn build(len: usize, get: impl Fn(usize) -> f32) -> Pyramid {
        let mut levels = Vec::new();
        let nb = len.div_ceil(BASE);
        if nb == 0 {
            return Pyramid { levels };
        }
        let (mut min, mut max) = (Vec::with_capacity(nb), Vec::with_capacity(nb));
        for b in 0..nb {
            let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
            for i in b * BASE..((b + 1) * BASE).min(len) {
                let v = get(i);
                if v.is_finite() {
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
            }
            min.push(lo);
            max.push(hi);
        }
        levels.push(Level {
            block: BASE,
            min,
            max,
        });
        while levels.last().is_some_and(|l| l.min.len() > FAN) {
            let prev = levels.last().expect("non-empty");
            let n = prev.min.len().div_ceil(FAN);
            let mut min = Vec::with_capacity(n);
            let mut max = Vec::with_capacity(n);
            for b in 0..n {
                let r = b * FAN..((b + 1) * FAN).min(prev.min.len());
                min.push(
                    prev.min[r.clone()]
                        .iter()
                        .copied()
                        .fold(f32::INFINITY, f32::min),
                );
                max.push(
                    prev.max[r]
                        .iter()
                        .copied()
                        .fold(f32::NEG_INFINITY, f32::max),
                );
            }
            levels.push(Level {
                block: prev.block * FAN,
                min,
                max,
            });
        }
        Pyramid { levels }
    }

    /// Min and max of samples `[a, b)`; `raw(i)` reads one sample. `None` for an empty range
    /// or only non-finite values.
    pub fn range(&self, a: usize, b: usize, raw: &dyn Fn(usize) -> f32) -> Option<(f32, f32)> {
        let (lo, hi) = self.rec(self.levels.len(), a, b, raw);
        (lo <= hi).then_some((lo, hi))
    }

    fn rec(&self, k: usize, a: usize, b: usize, raw: &dyn Fn(usize) -> f32) -> (f32, f32) {
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        if a >= b {
            return (lo, hi);
        }
        if k == 0 {
            for i in a..b {
                let v = raw(i);
                if v.is_finite() {
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
            }
            return (lo, hi);
        }
        let l = &self.levels[k - 1];
        let fa = a.div_ceil(l.block);
        let fb = b / l.block;
        if fa >= fb {
            return self.rec(k - 1, a, b, raw);
        }
        for j in fa..fb.min(l.min.len()) {
            lo = lo.min(l.min[j]);
            hi = hi.max(l.max[j]);
        }
        let (l1, h1) = self.rec(k - 1, a, fa * l.block, raw);
        let (l2, h2) = self.rec(k - 1, fb * l.block, b, raw);
        (lo.min(l1).min(l2), hi.max(h1).max(h2))
    }
}

/// Samples read per column by the preview of [`decimate`] without a pyramid.
pub const PREVIEW_READS: usize = 4;

/// Polyline of a series (sample `i` at `x = x0 + i·dx`) for the visible x range with about
/// `px` columns: the raw samples when at most `2·px` are visible, otherwise a min/max zig-zag
/// per column (every overload spike stays visible). `y_map` is applied to the values.
///
/// Without a pyramid (still being built) the columns are a **strided preview**: at most
/// [`PREVIEW_READS`] evenly spaced samples per column, so a frame never scans the whole
/// series (spikes between the read samples may be missed until the pyramid is ready).
#[allow(clippy::too_many_arguments)]
pub fn decimate(
    len: usize,
    x0: f64,
    dx: f64,
    (xmin, xmax): (f64, f64),
    px: usize,
    raw: &dyn Fn(usize) -> f32,
    pyr: Option<&Pyramid>,
    y_map: &dyn Fn(f64) -> f64,
) -> Vec<[f64; 2]> {
    if len == 0 || dx.is_nan() || dx <= 0.0 || xmax.is_nan() || xmin.is_nan() || xmax <= xmin {
        return Vec::new();
    }
    let i0 = (((xmin - x0) / dx).floor().max(0.0) as usize).min(len - 1);
    let i1 = ((((xmax - x0) / dx).ceil() + 1.0).max(0.0) as usize).clamp(i0 + 1, len);
    let count = i1 - i0;
    let px = px.max(16);
    if count <= 2 * px {
        return (i0..i1)
            .map(|i| [x0 + i as f64 * dx, y_map(f64::from(raw(i)))])
            .collect();
    }
    let mut out = Vec::with_capacity(2 * px);
    for c in 0..px {
        let a = i0 + c * count / px;
        let b = (i0 + (c + 1) * count / px).max(a + 1);
        let mm = match pyr {
            Some(p) => p.range(a, b, raw),
            None => {
                let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
                let step = (b - a).div_ceil(PREVIEW_READS).max(1);
                for i in (a..b).step_by(step) {
                    let v = raw(i);
                    if v.is_finite() {
                        lo = lo.min(v);
                        hi = hi.max(v);
                    }
                }
                (lo <= hi).then_some((lo, hi))
            }
        };
        if let Some((lo, hi)) = mm {
            let x = x0 + (a + b) as f64 * 0.5 * dx;
            let (lo, hi) = (y_map(f64::from(lo)), y_map(f64::from(hi)));
            if c % 2 == 0 {
                out.push([x, lo]);
                out.push([x, hi]);
            } else {
                out.push([x, hi]);
                out.push([x, lo]);
            }
        }
    }
    out
}

/// Max-pooled polyline of a spectrum (bin `k` at `f0 + k·df`) for the visible range: peaks
/// (lines) stay visible when there are more bins than pixels.
pub fn max_pool(
    db: &[f32],
    f0: f64,
    df: f64,
    (xmin, xmax): (f64, f64),
    px: usize,
    y_map: &dyn Fn(f64) -> f64,
) -> Vec<[f64; 2]> {
    let len = db.len();
    if len == 0 || df.is_nan() || df <= 0.0 || xmax.is_nan() || xmin.is_nan() || xmax <= xmin {
        return Vec::new();
    }
    let i0 = (((xmin - f0) / df).floor().max(0.0) as usize).min(len - 1);
    let i1 = ((((xmax - f0) / df).ceil() + 1.0).max(0.0) as usize).clamp(i0 + 1, len);
    let count = i1 - i0;
    let px = px.max(16);
    if count <= 2 * px {
        return (i0..i1)
            .map(|k| [f0 + k as f64 * df, y_map(f64::from(db[k]))])
            .collect();
    }
    (0..px)
        .map(|c| {
            let a = i0 + c * count / px;
            let b = (i0 + (c + 1) * count / px).max(a + 1);
            let (k, v) =
                db[a..b]
                    .iter()
                    .enumerate()
                    .fold((a, f32::NEG_INFINITY), |acc, (j, &v)| {
                        if v > acc.1 { (a + j, v) } else { acc }
                    });
            [f0 + k as f64 * df, y_map(f64::from(v))]
        })
        .collect()
}

/// Up to `dec` decimals without trailing zeros.
pub fn trim_num(v: f64, dec: usize) -> String {
    let s = format!("{v:.dec$}");
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pyramid_matches_direct_min_max() {
        let v: Vec<f32> = (0..100_003)
            .map(|i| (i as f32 * 0.37).sin() * (i % 977) as f32)
            .collect();
        let p = Pyramid::build(v.len(), |i| v[i]);
        let raw = |i: usize| v[i];
        for &(a, b) in &[
            (0, 100_003),
            (5, 6),
            (63, 129),
            (1000, 77_777),
            (99_000, 100_003),
            (64, 4160),
        ] {
            let want = v[a..b]
                .iter()
                .fold((f32::INFINITY, f32::NEG_INFINITY), |m, &x| {
                    (m.0.min(x), m.1.max(x))
                });
            assert_eq!(p.range(a, b, &raw), Some(want), "{a}..{b}");
        }
        assert_eq!(p.range(10, 10, &raw), None);
        assert!(Pyramid::build(0, |_| 0.0).range(0, 0, &|_| 0.0).is_none());
    }

    #[test]
    fn decimation_keeps_spikes() {
        let mut v = vec![0.0f32; 1_000_000];
        v[543_210] = 1.0;
        let p = Pyramid::build(v.len(), |i| v[i]);
        let pts = decimate(
            v.len(),
            0.0,
            1.0,
            (0.0, 1e6),
            500,
            &|i| v[i],
            Some(&p),
            &|y| y,
        );
        assert!(pts.len() <= 1000);
        assert!(pts.iter().any(|p| p[1] == 1.0));
        // Zoomed in: raw samples.
        let pts = decimate(
            v.len(),
            0.0,
            1.0,
            (100.0, 200.0),
            500,
            &|i| v[i],
            None,
            &|y| y,
        );
        assert_eq!(pts.len(), 101); // samples 100..=200
        let s = max_pool(&[0.0, 5.0, 1.0, 2.0], 0.0, 1.0, (0.0, 3.0), 16, &|y| y);
        assert_eq!(s.len(), 4);
        assert_eq!(trim_num(1.500, 3), "1.5");
    }
}
