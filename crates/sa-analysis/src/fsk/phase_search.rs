//! SA-style automatic phase (D-2): the best sampling instant at the **entered** Br, without
//! estimating or tracking the symbol rate.
//!
//! As SA's `A` (described by its author): the Br in the box is taken as correct and only the
//! sampling instant is searched, by two one-dimensional Brent searches that maximise the same
//! figure of merit — the mean absolute soft value at the sampling instants (the widest eye
//! opening):
//! 1. the **coarse offset** of the instants in samples, `τ ∈ [0, sps)` — bracketed by a scan
//!    of [`COARSE_MIN_POINTS`]…[`COARSE_MAX_POINTS`] offsets over one symbol, then a Brent
//!    search to a tenth of the scan step, on up to [`COARSE_INSTANTS`] instants;
//! 2. the **fine phase** — a Brent search within half a scan step of the coarse result, to
//!    1e-4 symbol, on up to [`FINE_INSTANTS`] instants spread evenly over the fragment.
//!
//! The instant is then the centre of the eye's top around that maximum: the midpoint of the
//! offsets on either side where the merit has fallen [`PLATEAU`] (a quarter) of the scan's
//! contrast below it. On a well-oversampled keying (rectangular FSK at tens of samples per
//! symbol) the level holds over much of the symbol: the merit is flat there, or rippled by the
//! ringing of the phase detector's band filter, and its maximum alone may sit anywhere on that
//! top (0.12 symbol off the centre on FSK-2 at 80 samples per symbol; a ripple peak 0.06
//! symbol off on unfiltered MFSK-8 at 40). On a peaked eye (few samples per symbol, GMSK)
//! the midpoint is the maximum.
//!
//! One phase holds for the whole fragment. Consequence (as in SA): a wrong Br is visible —
//! the instants drift through the symbols along the fragment, so the level lines in the level
//! display slope and cross, and stepping the Br straightens them. The [`Timing`] reports the
//! eye contrast of the scan, `(max − min) / max` of the merit over the offsets, taken over the
//! instants next to a transition (a neighbouring symbol's value differs by
//! [`TRANSITION_STEP`] of the value spread; long runs of one symbol, such as an idle mark,
//! would only dilute it): ≈ 0.3…0.9 for keyed data at the right Br, near 0 when a wrong Br
//! smears the eye over the fragment; below [`EYE_CONTRAST_MIN`] the timing is reported as
//! not locked ("check Br (or few transitions in the fragment)").
//!
//! The value of an instant (module constants): from 12 samples per symbol it is read over an
//! eighth of a symbol about the instant — the soft values of a short moving average
//! ([`AVERAGE_PER_SPS`], at most [`AVERAGE_MAX`] samples) at points one sample apart
//! ([`WINDOW_PER_SPS`]), averaged — and with cubic interpolation every instant is moved by its
//! own fraction of a sample ([`DITHER_STEP`]). Without them wideband noise drove the search:
//! the few instants of a high-sps fragment let pure noise read as an eye (locked), and on the
//! unfiltered discriminator output the merit rippled with a one-sample period (interpolation
//! lowers the noise between samples) and the transitions of rectangular keying, a sample or
//! two wide, drowned in the noise — the instants landed up to half a symbol off.
//!
//! The soft value of a sample is given by the caller; the demodulator uses [`Soft`]: the
//! distance from the decision centre (the FSK-2 decision line, the midpoint of the outer MFSK
//! levels), a value beyond the outer level lines counting as on them; with the double
//! half-wave detector in the raw domain (about its centre, to the outer folded line). Values at fractional instants: cubic interpolation
//! at 3 samples per symbol and more, band-limited (windowed-sinc) below, as the decisions.
//!
//! Accuracy target: the sampling instant within 1 % of a symbol of the eye's centre on clean
//! keyed data at the right Br (tests: 0.5 %), at any samples per symbol the demodulator
//! accepts (≥ 1.67).

use rayon::prelude::*;
use sa_dsp::progress::{Cancelled, Progress};

use super::demod::{SINC_BELOW_SPS, Timing, cubic_at};

/// Fewest offsets of the coarse scan over one symbol.
pub const COARSE_MIN_POINTS: usize = 16;
/// Most offsets of the coarse scan over one symbol (≥ 64 samples per symbol: steps of more
/// than one sample; the Brent searches refine them).
pub const COARSE_MAX_POINTS: usize = 64;
/// Most instants of the coarse stage (evenly spread over the fragment).
pub const COARSE_INSTANTS: usize = 5_000;
/// Most instants of the fine stage (evenly spread over the fragment).
pub const FINE_INSTANTS: usize = 50_000;
/// Eye contrast (module docs) below which the phase-only timing is reported as not locked.
pub const EYE_CONTRAST_MIN: f64 = 0.1;
/// Depth (fraction of the scan's max − min) below the maximum at which the edges of the
/// eye's top are taken; the instant is their midpoint (module docs).
pub const PLATEAU: f64 = 0.25;
/// Step between neighbouring symbols' raw values (fraction of the 0.5…99.5 % value spread)
/// that counts as a transition for the eye contrast.
pub const TRANSITION_STEP: f64 = 0.3;
/// Fewest transitions for the eye contrast at the transitions (fewer: over all instants).
pub const MIN_TRANSITIONS: usize = 32;
/// Points per instant per sample of a symbol: at high sps the value of an instant is read over
/// an eighth of a symbol (points one sample apart), not at one sample: the few instants of a
/// high-sps fragment then read many samples, and the noise of the merit's estimate does not
/// pass for an eye (white noise at 960 samples per symbol: contrast 0.27 from one sample per
/// instant, 0.05 so). Symmetric about the instant: the eye's centre stays.
pub const WINDOW_PER_SPS: f64 = 0.125;
/// Moving average of the values before the soft value, per sample of a symbol (at most
/// [`AVERAGE_MAX`] samples): on the unfiltered discriminator output with wideband noise (and
/// clicks) a transition of rectangular keying is a sample or two wide and drowns in the noise;
/// averaged over an eighth of a symbol it is a dip the search sees. Longer averages would
/// leave too few independent soft values per instant for the statistics above.
pub const AVERAGE_PER_SPS: f64 = 1.0 / 8.0;
/// Longest moving average (samples) of [`AVERAGE_PER_SPS`].
pub const AVERAGE_MAX: usize = 5;
/// Most soft values (instants × points) per merit evaluation of the coarse stage.
pub const COARSE_POINTS_BUDGET: usize = 50_000;
/// Most soft values (instants × points) per merit evaluation of the fine stage.
pub const FINE_POINTS_BUDGET: usize = 200_000;
/// Per-instant fractional dither (golden ratio: instant k is moved by frac(k·φ) − ½ sample)
/// with cubic interpolation. Interpolation lowers the variance of wideband noise between
/// samples, so at an integer sps (every instant at the same fraction of a sample) the merit
/// ripples with a one-sample period — noise on the unfiltered discriminator output pulled
/// the instants a third of a symbol off. Spread over all fractions, the ripple averages out;
/// the merit is blurred by one sample (symmetric: the centre stays).
pub const DITHER_STEP: f64 = 0.618_033_988_749_894_9;
/// Instants per partial sum of the merit (fixed chunks: the sum is the same on every run).
const CHUNK: usize = 1024;

/// The soft value of a sample for the phase search: its distance from the decision centre
/// (the FSK-2 decision line, or the midpoint of the outer MFSK levels), at most the distance
/// of the outer level line on that side — a value beyond the outer levels (their overshoot,
/// discriminator clicks) counts as on them, not more. Not the margin to the nearest MFSK
/// boundary: that depends on the level lines matching the levels, and the default markers
/// (quantiles of the input) are often wide — MFSK-4 in noise with the markers 20 % wide put the
/// true levels near the boundaries, and the instants half a symbol off.
#[derive(Debug, Clone, Copy)]
pub struct Soft {
    centre: f64,
    below: f64,
    above: f64,
}

impl Soft {
    /// Soft values about `centre` with the outer level lines `lo` < `hi` (`centre` between
    /// them; otherwise the side's cap is 0).
    pub fn new(centre: f64, lo: f64, hi: f64) -> Soft {
        let (lo, hi) = (lo.min(hi), lo.max(hi));
        Soft {
            centre,
            below: (centre - lo).max(0.0),
            above: (hi - centre).max(0.0),
        }
    }

    /// The soft value of `v` (0 for NaN).
    pub fn of(&self, v: f64) -> f64 {
        if !v.is_finite() {
            return 0.0;
        }
        if v >= self.centre {
            (v - self.centre).min(self.above)
        } else {
            (self.centre - v).min(self.below)
        }
    }
}

/// Maximum of `f` on `[a, b]` by Brent's method (golden section with parabolic steps),
/// to an absolute tolerance `tol` on the abscissa. Returns `(x, f(x))`; the best value seen
/// (also an end point evaluated by the caller is not considered).
pub fn brent_max(mut f: impl FnMut(f64) -> f64, a: f64, b: f64, tol: f64) -> (f64, f64) {
    const CGOLD: f64 = 0.381_966_011_250_105_1;
    const MAX_IT: usize = 100;
    let (mut a, mut b) = (a.min(b), a.max(b));
    let mut x = a + CGOLD * (b - a);
    let (mut w, mut v) = (x, x);
    // Minimise −f.
    let mut fx = -f(x);
    let (mut fw, mut fv) = (fx, fx);
    let (mut d, mut e) = (0.0f64, 0.0f64);
    let tol = tol.max(1e-12);
    for _ in 0..MAX_IT {
        let xm = 0.5 * (a + b);
        let tol1 = tol + 1e-10 * x.abs();
        let tol2 = 2.0 * tol1;
        if (x - xm).abs() <= tol2 - 0.5 * (b - a) {
            break;
        }
        let mut golden = true;
        if e.abs() > tol1 {
            // Parabola through x, w, v.
            let r = (x - w) * (fx - fv);
            let q0 = (x - v) * (fx - fw);
            let mut p = (x - v) * q0 - (x - w) * r;
            let mut q = 2.0 * (q0 - r);
            if q > 0.0 {
                p = -p;
            }
            q = q.abs();
            let etemp = e;
            if p.abs() < (0.5 * q * etemp).abs() && p > q * (a - x) && p < q * (b - x) {
                e = d;
                d = p / q;
                let u = x + d;
                if u - a < tol2 || b - u < tol2 {
                    d = tol1.copysign(xm - x);
                }
                golden = false;
            }
        }
        if golden {
            e = if x >= xm { a - x } else { b - x };
            d = CGOLD * e;
        }
        let u = if d.abs() >= tol1 {
            x + d
        } else {
            x + tol1.copysign(d)
        };
        let fu = -f(u);
        if fu <= fx {
            if u >= x {
                a = x;
            } else {
                b = x;
            }
            (v, fv) = (w, fw);
            (w, fw) = (x, fx);
            (x, fx) = (u, fu);
        } else {
            if u < x {
                a = u;
            } else {
                b = u;
            }
            if fu <= fw || w == x {
                (v, fv) = (w, fw);
                (w, fw) = (u, fu);
            } else if fu <= fv || v == x || v == w {
                (v, fv) = (u, fu);
            }
        }
    }
    (x, -fx)
}

/// Up to `max` symbol indices spread evenly over `0..n`.
fn spread(n: usize, max: usize) -> Vec<usize> {
    if n <= max {
        return (0..n).collect();
    }
    (0..max)
        .map(|j| ((j as f64 + 0.5) * n as f64 / max as f64) as usize)
        .collect()
}

/// SA-style automatic phase (module docs) on `x[a..b]` at the symbol rate `br` (taken as
/// correct): the boundary phase that maximises the mean `|soft(value)|` at the decision
/// instants (boundary + ½ symbol). The [`Timing`] holds one phase for the fragment
/// (`br_tracked` = `br`, `line_db` NaN, `eye_contrast` set, locked when the eye contrast is
/// at least [`EYE_CONTRAST_MIN`]). Progress and cancellation between the stages.
pub fn phase_timing(
    x: &[f32],
    (a, b): (usize, usize),
    sr: f64,
    br: f64,
    soft: impl Fn(f32) -> f64 + Sync,
    progress: Progress<'_>,
) -> Result<Timing, Cancelled> {
    let sps = sr / br;
    let len = x.len();
    let low = sps < SINC_BELOW_SPS;
    let at = |t: f64| -> f32 {
        if low {
            sa_dsp::sinc::sinc_at(len, |i| x[i], t)
        } else {
            cubic_at(x, t)
        }
    };
    // Symbols k = 0 … n − 1 with instants a + τ + (k + 1.5)·sps inside [a, b − 1] for every
    // τ the search visits (the scan's [0, sps), the brackets' overshoot and the plateau's edge
    // walk: about −1.1 … 2.05 symbols); an instant outside the selection (a fragment of a few
    // symbols) is skipped, not clamped.
    let (lo_t, hi_t) = (a as f64, b.saturating_sub(1) as f64);
    let span = hi_t - lo_t;
    let n = ((span / sps - 2.6).floor().max(1.0)) as usize;
    let inst = |tau: f64, k: usize| a as f64 + tau + (k as f64 + 1.5) * sps;
    let inside = |t: f64| t >= lo_t && t <= hi_t;
    // The value of instant k over `m` points one sample apart about it (shifted by the
    // instant's dither with cubic interpolation): the mean soft value of the moving average
    // of `w` of them (module docs); None when fewer than `w` are inside the selection.
    let w_avg = ((sps * AVERAGE_PER_SPS).round() as usize).clamp(1, AVERAGE_MAX);
    let value = |tau: f64, k: usize, m: usize| -> Option<f64> {
        let d = if low {
            0.0
        } else {
            (k as f64 * DITHER_STEP).fract() - 0.5
        };
        let w = w_avg.min(m);
        let t0 = inst(tau, k) + d - 0.5 * (m as f64 - 1.0);
        let mut ring = [0.0f64; AVERAGE_MAX];
        let (mut run, mut s, mut c) = (0usize, 0.0f64, 0usize);
        for j in 0..m {
            let t = t0 + j as f64;
            let v = if inside(t) { at(t) } else { f32::NAN };
            if !v.is_finite() {
                // A gap (outside the selection, NaN) restarts the average.
                run = 0;
                continue;
            }
            ring[run % w] = f64::from(v);
            run += 1;
            if run >= w {
                let mean = ring[..w].iter().sum::<f64>() / w as f64;
                s += soft(mean as f32).abs();
                c += 1;
            }
        }
        (c > 0).then_some(s / c as f64)
    };
    let coarse_ks = spread(n, COARSE_INSTANTS);
    let fine_ks = spread(n, FINE_INSTANTS);
    let points = |ks: &[usize], budget: usize| -> usize {
        ((sps * WINDOW_PER_SPS).round() as usize)
            .min(budget / ks.len().max(1))
            .max(1)
    };
    let (m_coarse, m_fine) = (
        points(&coarse_ks, COARSE_POINTS_BUDGET),
        points(&fine_ks, FINE_POINTS_BUDGET),
    );
    let merit = |tau: f64, ks: &[usize], m: usize| -> f64 {
        let parts: Vec<(f64, usize)> = ks
            .par_chunks(CHUNK)
            .map(|c| {
                c.iter()
                    .fold((0.0, 0), |(s, n), &k| match value(tau, k, m) {
                        Some(v) => (s + v, n + 1),
                        None => (s, n),
                    })
            })
            .collect();
        let (s, m) = parts
            .iter()
            .fold((0.0, 0), |(s, m), &(ps, pm)| (s + ps, m + pm));
        if m == 0 { 0.0 } else { s / m as f64 }
    };
    // Stage 1: coarse offset (samples), scan + Brent. The scan keeps the soft value of every
    // instant (NaN outside the selection) for the eye contrast at the transitions below.
    let g = (sps.ceil() as usize).clamp(COARSE_MIN_POINTS, COARSE_MAX_POINTS);
    let step = sps / g as f64;
    let scan_vals: Vec<Vec<f64>> = (0..g)
        .map(|i| {
            coarse_ks
                .par_iter()
                .map(|&k| value(i as f64 * step, k, m_coarse).unwrap_or(f64::NAN))
                .collect()
        })
        .collect();
    let mean_of = |v: &[f64], keep: &dyn Fn(usize) -> bool| -> f64 {
        let (s, m) = v
            .iter()
            .enumerate()
            .filter(|&(j, x)| x.is_finite() && keep(j))
            .fold((0.0, 0usize), |(s, m), (_, x)| (s + x, m + 1));
        if m == 0 { 0.0 } else { s / m as f64 }
    };
    let scan: Vec<f64> = scan_vals.iter().map(|v| mean_of(v, &|_| true)).collect();
    if progress(0.3).is_break() {
        return Err(Cancelled);
    }
    let (mut ibest, mut fmax, mut fmin) = (0usize, f64::NEG_INFINITY, f64::INFINITY);
    for (i, &f) in scan.iter().enumerate() {
        if f > fmax {
            (ibest, fmax) = (i, f);
        }
        fmin = fmin.min(f);
    }
    // (max − min) / max of the scan's means over the instants kept.
    let contrast_of = |keep: &dyn Fn(usize) -> bool| -> f64 {
        let f: Vec<f64> = scan_vals.iter().map(|v| mean_of(v, keep)).collect();
        let hi = f.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let lo = f.iter().copied().fold(f64::INFINITY, f64::min);
        if hi > 0.0 && hi.is_finite() {
            ((hi - lo) / hi).clamp(0.0, 1.0)
        } else {
            0.0
        }
    };
    // The eye contrast at the transitions: the instants with a transition near them — the
    // samples from a symbol before to a symbol after the scanned instants span more than
    // TRANSITION_STEP of the value spread (0.5…99.5 %: a mostly idle record has few values of
    // the other symbol). Chosen from the record, not from the values at one offset (that
    // would favour the offset it was chosen at: on noise, a contrast out of nothing). A long
    // run of one symbol (an idle mark) has the same value at every offset and would only
    // dilute the contrast; on noise every instant counts; with too few transitions, all.
    let hi_i = b.saturating_sub(1).min(len.saturating_sub(1));
    let mut vals: Vec<f64> = coarse_ks
        .iter()
        .map(|&k| inst(0.0, k).round() as usize)
        .filter(|&i| i >= a && i <= hi_i)
        .map(|i| f64::from(x[i]))
        .filter(|v| v.is_finite())
        .collect();
    vals.sort_by(f64::total_cmp);
    let spread_v = if vals.len() >= 2 {
        let q = |p: f64| vals[((vals.len() - 1) as f64 * p).round() as usize];
        q(0.995) - q(0.005)
    } else {
        0.0
    };
    let stride = ((sps / 16.0).floor() as usize).max(1);
    let moved: Vec<bool> = coarse_ks
        .par_iter()
        .map(|&k| {
            if spread_v <= 0.0 {
                return false;
            }
            let i0 = (inst(-sps, k).floor().max(a as f64) as usize).min(hi_i);
            let i1 = (inst(2.0 * sps, k).ceil().max(a as f64) as usize).min(hi_i);
            let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
            for &v in x[i0..=i1].iter().step_by(stride) {
                if v.is_finite() {
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
            }
            f64::from(hi - lo) > TRANSITION_STEP * spread_v
        })
        .collect();
    let n_moved = moved.iter().filter(|&&m| m).count();
    let contrast = if n_moved >= MIN_TRANSITIONS.max(coarse_ks.len() / 50) {
        contrast_of(&|j| moved[j])
    } else {
        contrast_of(&|_| true)
    };
    let t0 = ibest as f64 * step;
    let (tc, _) = brent_max(
        |t| merit(t, &coarse_ks, m_coarse),
        t0 - step,
        t0 + step,
        0.1 * step,
    );
    if progress(0.6).is_break() {
        return Err(Cancelled);
    }
    // Stage 2: fine phase on all (or many) instants.
    let (tf, _) = brent_max(
        |t| merit(t, &fine_ks, m_fine),
        tc - 0.5 * step,
        tc + 0.5 * step,
        1e-4 * sps,
    );
    // The centre of the eye's top: where the merit falls PLATEAU of the scan's contrast
    // below the maximum on either side (a well-oversampled keying holds its level over much
    // of the symbol, and the maximum alone may sit anywhere on that flat or rippled top).
    let fc = merit(tf, &coarse_ks, m_coarse);
    let thr = fc - PLATEAU * (fc - fmin).max(0.0);
    let edge = |dir: f64| -> f64 {
        // Up to a symbol from the maximum: on a rippled top the maximum may sit near one end
        // of it.
        let mut inside = tf;
        let mut k = 1.0;
        while k * step < sps {
            let t = tf + dir * k * step;
            if merit(t, &coarse_ks, m_coarse) < thr {
                let mut out = t;
                for _ in 0..12 {
                    let m = 0.5 * (inside + out);
                    if merit(m, &coarse_ks, m_coarse) < thr {
                        out = m;
                    } else {
                        inside = m;
                    }
                }
                return 0.5 * (inside + out);
            }
            inside = t;
            k += 1.0;
        }
        inside
    };
    let tf = 0.5 * (edge(-1.0) + edge(1.0));
    if progress(1.0).is_break() {
        return Err(Cancelled);
    }
    // Boundaries at a + τ + k·sps = (k' + phase)·sps from the record start.
    let phase = ((a as f64 + tf) / sps).rem_euclid(1.0);
    Ok(Timing {
        phase,
        track: vec![(a as f64, -std::f64::consts::TAU * phase, 0)],
        br_tracked: br,
        line_db: f64::NAN,
        locked: contrast >= EYE_CONTRAST_MIN,
        segments: 1,
        mirror_ambiguous: false,
        eye_contrast: Some(contrast),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn brent_finds_the_maximum() {
        let (x, f) = brent_max(|t| -(t - 0.3).powi(2) + 2.0, -1.0, 1.0, 1e-8);
        assert!((x - 0.3).abs() < 1e-6, "{x}");
        assert!((f - 2.0).abs() < 1e-9);
        // A cosine bump (as the eye's merit near its centre).
        let (x, _) = brent_max(
            |t| (std::f64::consts::TAU * (t - 0.71)).cos(),
            0.4,
            1.0,
            1e-7,
        );
        assert!((x - 0.71).abs() < 1e-5, "{x}");
        // Maximum at an end of the interval: the search goes there.
        let (x, _) = brent_max(|t| t, 0.0, 1.0, 1e-6);
        assert!(x > 1.0 - 1e-4, "{x}");
    }

    use crate::fsk::demod::{FskDemodParams, FskDemodResult, TimingMode, demodulate};
    use sa_core::{Selection, Signal};

    /// GMSK (B·T 0.5, ±Br/4) at `sps` samples per symbol and 48 kHz after the phase detector,
    /// starting `s0` samples into the generated record (symbol k of the generator is centred
    /// at `(k + ½)·sps − s0`), and the true symbols (the sign at the symbol centres of the
    /// same signal's detector output at 8× the rate).
    fn gmsk_pd(sps: f64, n_sym: usize, s0: usize) -> (Signal, f64, Vec<u32>) {
        let sr = 48_000.0;
        let br = sr / sps;
        let len = (n_sym as f64 * sps) as usize + s0;
        let gen_pd = |rate: f64, n: usize| -> Vec<f32> {
            let x = sa_gen::msk(&sa_gen::MskParams {
                sample_rate: rate,
                carrier: 0.0,
                baud: br,
                len: n,
                amp: 0.5,
                bt: Some(0.5),
                complex: true,
                seed: 21,
            });
            let b = 0.49 * rate;
            sa_dsp::discriminator::phase_detector(
                &x,
                rate,
                Some((-b, b)),
                None,
                true,
                &sa_dsp::no_progress,
            )
            .unwrap()
        };
        let z = gen_pd(sr, len);
        let hi = gen_pd(8.0 * sr, 8 * len);
        let truth = (0..n_sym)
            .map(|k| u32::from(cubic_at(&hi, (k as f64 + 0.5) * 8.0 * sps) > 0.0))
            .collect();
        (Signal::new(z[s0..].to_vec().into(), sr, "pd"), br, truth)
    }

    /// Fraction of the true symbols decided right at their centre (±¼ symbol), the record
    /// starting `s0` samples into the generator's.
    fn match_rate(r: &FskDemodResult, br: f64, s0: usize, truth: &[u32]) -> f64 {
        let ok = r
            .instants
            .iter()
            .zip(&r.symbols)
            .filter(|&(&t, &s)| {
                let u = (t + s0 as f64) * br / r.sr;
                let k = u.floor();
                (u - k - 0.5).abs() < 0.25 && truth.get(k as usize) == Some(&s)
            })
            .count();
        let n_sym = ((r.range.1 - r.range.0) as f64 * br / r.sr) as usize;
        ok as f64 / n_sym as f64
    }

    /// Circular distance of two phases (symbols).
    fn dphase(a: f64, b: f64) -> f64 {
        let d = (a - b).rem_euclid(1.0);
        d.min(1.0 - d)
    }

    /// D-2 (SA's `A`): the phase-only search puts the instants on the eye's centre at a known
    /// offset (the record starts `s0` samples into the symbol grid: boundary phase
    /// `−s0/sps mod 1`), at 2…20 samples per symbol, within 1 % of a symbol; the timing is
    /// the entered Br itself, locked by the eye contrast, and the symbols are right.
    #[test]
    fn phase_only_finds_the_eye_centre_at_a_known_offset() {
        for (sps, s0) in [(2.000_1, 3), (2.6, 1), (4.0, 3), (8.37, 5), (20.0, 13)] {
            let n_sym = 3000;
            let (s, br, truth) = gmsk_pd(sps, n_sym, s0);
            let len = s.samples.len();
            let sel = Selection::default().with_time(7, len - 7);
            let dp = FskDemodParams::new(br, 2, -br / 4.0, br / 4.0);
            assert_eq!(dp.timing_mode(), TimingMode::Phase);
            let r = demodulate(&s, &sel, &dp, &sa_dsp::no_progress).unwrap();
            let want = (-(s0 as f64) / sps).rem_euclid(1.0);
            let t = &r.timing;
            assert!(
                dphase(t.phase, want) < 0.01,
                "sps {sps}: phase {} want {want}",
                t.phase
            );
            assert_eq!(t.br_tracked, br);
            assert_eq!(t.track.len(), 1);
            let c = t.eye_contrast.unwrap();
            assert!(t.locked && c > 0.3, "sps {sps}: contrast {c}");
            let m = match_rate(&r, br, s0, &truth);
            assert!(m > 0.999, "sps {sps}: {m}");
        }
    }

    /// D-2: with the phase only (no tracking) a wrong Br is not corrected: the instants run
    /// at the entered rate and drift through the symbols, the best phase centring the drift
    /// on the fragment — the middle is on the symbol centres, the ends 0.4 symbol off,
    /// i.e. the level lines slope and cross; the eye contrast drops. Track on the same
    /// signal and Br follows the true rate and decides everything right.
    /// A mostly idle FSK-2 record (a mark held for 15 of every 16 characters, as an idle
    /// teleprinter line): the right Br is locked (the contrast taken at the transitions, not
    /// diluted by the runs), a Br 1.5 % off is not, and the instant is on the eye centre.
    #[test]
    fn idle_runs_do_not_hide_the_eye_at_the_right_br() {
        let (sps, n_sym, off) = (20.0f64, 6000usize, 7.3f64);
        let mut seed = 5u32;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        // 8-symbol characters; one in 16 random, the others idle mark.
        let syms: Vec<f32> = (0..n_sym)
            .map(|k| {
                if (k / 8) % 16 == 3 && rnd() & 1 == 0 {
                    -1.0
                } else {
                    1.0
                }
            })
            .collect();
        // Raised-cosine transitions over half a symbol; symbol k spans off + k·sps.
        let len = (n_sym as f64 * sps + 2.0 * off) as usize;
        let x: Vec<f32> = (0..len)
            .map(|i| {
                let u = (i as f64 - off) / sps;
                let k = u.floor().clamp(0.0, (n_sym - 1) as f64) as usize;
                let f = u - u.floor();
                let cur = syms[k];
                if f < 0.25 && k > 0 {
                    let prev = f64::from(syms[k - 1]);
                    let w = 0.5 - 0.5 * (std::f64::consts::PI * f / 0.25).cos();
                    (prev + (f64::from(cur) - prev) * w) as f32
                } else {
                    cur
                }
            })
            .collect();
        let transitions = syms.windows(2).filter(|w| w[0] != w[1]).count();
        assert!(
            transitions > 64 && transitions < n_sym / 20,
            "{transitions}"
        );
        let sr = 1000.0;
        let br = sr / sps;
        let soft = |v: f32| f64::from(v.abs().min(1.0));
        let r = phase_timing(&x, (0, len), sr, br, soft, &sa_dsp::no_progress).unwrap();
        let c = r.eye_contrast.unwrap();
        assert!(r.locked && c > 0.2, "right Br: contrast {c}");
        // The transition fills the first quarter of the symbol: the eye's top is the rest, its
        // centre 0.625 symbol after the boundary, the reported boundary 0.125 after the true one.
        let ph_true = (off / sps + 0.125).rem_euclid(1.0);
        let d = (r.phase - ph_true + 0.5).rem_euclid(1.0) - 0.5;
        assert!(d.abs() < 0.02, "phase {} vs {ph_true}", r.phase);
        let w = phase_timing(&x, (0, len), sr, br * 1.015, soft, &sa_dsp::no_progress).unwrap();
        let cw = w.eye_contrast.unwrap();
        assert!(cw < 0.5 * c, "wrong Br: contrast {cw} vs {c}");
    }

    /// Instants never leave the selection, even on a fragment of a few symbols.
    #[test]
    fn instants_stay_inside_the_selection() {
        let x: Vec<f32> = (0..400)
            .map(|i| if (i / 20) % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        let (a, b) = (100usize, 190usize);
        let seen = std::sync::Mutex::new(Vec::new());
        let soft = |v: f32| {
            seen.lock().unwrap().push(v);
            f64::from(v.abs())
        };
        // Beyond the cubic footprint of instants in [a, b − 1] (a − 1 … b + 1) the record is
        // 5.0: an instant outside the selection would read it.
        let mut y = x.clone();
        for (i, v) in y.iter_mut().enumerate() {
            if i + 1 < a || i > b + 1 {
                *v = 5.0;
            }
        }
        let r = phase_timing(&y, (a, b), 1000.0, 50.0, soft, &sa_dsp::no_progress).unwrap();
        assert!(r.eye_contrast.is_some());
        let seen = seen.into_inner().unwrap();
        assert!(!seen.is_empty());
        assert!(
            seen.iter().all(|&v| v.abs() < 2.0),
            "a value outside the selection"
        );
    }

    #[test]
    fn wrong_br_drifts_with_the_phase_only_and_track_corrects_it() {
        let (sps, s0, n_sym) = (8.0, 2, 4000);
        let (s, br, truth) = gmsk_pd(sps, n_sym, s0);
        let sel = Selection::default().with_time(0, s.samples.len());
        // 0.8 symbol of drift over the fragment (a whole symbol would average the eye out
        // at every phase).
        let entered = br * (1.0 + 0.8 / n_sym as f64);
        let mut dp = FskDemodParams::new(entered, 2, -br / 4.0, br / 4.0);
        let r = demodulate(&s, &sel, &dp, &sa_dsp::no_progress).unwrap();
        assert_eq!(r.timing.br_tracked, entered, "the Br is not estimated");
        // Timing error of each instant (symbols, against the true centres).
        let err = |t: f64| {
            let u = (t + s0 as f64) * br / r.sr;
            u - u.floor() - 0.5
        };
        let n = r.instants.len();
        let mid = &r.instants[n / 2 - n / 40..n / 2 + n / 40];
        assert!(
            mid.iter().all(|&t| err(t).abs() < 0.1),
            "the middle is on the centres"
        );
        // The error runs from about +0.4 to −0.4 symbol (entered Br too high: the instants
        // come early).
        let (e0, e1) = (err(r.instants[2]), err(r.instants[n - 3]));
        assert!(e0 > 0.3 && e1 < -0.3, "slope: {e0} … {e1}");
        let wrong_c = r.timing.eye_contrast.unwrap();
        let m_phase = match_rate(&r, br, s0, &truth);
        assert!(m_phase < 0.95, "the ends are wrong: {m_phase}");
        // At the right Br the contrast is clearly higher.
        let right = demodulate(
            &s,
            &sel,
            &FskDemodParams::new(br, 2, -br / 4.0, br / 4.0),
            &sa_dsp::no_progress,
        )
        .unwrap();
        let right_c = right.timing.eye_contrast.unwrap();
        assert!(right_c > 2.0 * wrong_c, "{right_c} vs {wrong_c}");
        // Track: the rate is found.
        dp.track = true;
        assert_eq!(dp.timing_mode(), TimingMode::Track);
        let t = demodulate(&s, &sel, &dp, &sa_dsp::no_progress).unwrap();
        assert!(
            (t.timing.br_tracked - br).abs() < 1e-4 * br,
            "tracked {} (true {br})",
            t.timing.br_tracked
        );
        assert!(t.timing.eye_contrast.is_none());
        let m = match_rate(&t, br, s0, &truth);
        assert!(m > 0.999, "track: {m}");
    }

    /// The phase-only result does not use the tracking: with the right Br it is the same
    /// whatever the tracking would find (Br, segments), one phase over the fragment at the
    /// entered Br, and agrees with the tracking's phase within 2 % of a symbol; without
    /// `auto_phase` the phase is the manual one, `track` or not.
    #[test]
    fn phase_only_result_is_independent_of_tracking() {
        let (s, br, _) = gmsk_pd(6.3, 2500, 4);
        let sel = Selection::default().with_time(100, s.samples.len() - 100);
        let dp = FskDemodParams::new(br, 2, -br / 4.0, br / 4.0);
        let a = demodulate(&s, &sel, &dp, &sa_dsp::no_progress).unwrap();
        let b = demodulate(&s, &sel, &dp, &sa_dsp::no_progress).unwrap();
        assert_eq!(a.symbols, b.symbols, "deterministic");
        assert_eq!(a.instants, b.instants);
        assert_eq!(a.timing.phase, b.timing.phase);
        assert!(a.timing.line_db.is_nan());
        assert_eq!(a.timing.segments, 1);
        let mut tp = dp.clone();
        tp.track = true;
        let t = demodulate(&s, &sel, &tp, &sa_dsp::no_progress).unwrap();
        assert!(t.timing.line_db.is_finite());
        let tph = t.timing.phase_at(sel.time.unwrap().0 as f64);
        let tph = (-tph / std::f64::consts::TAU).rem_euclid(1.0);
        assert!(
            dphase(a.timing.phase, tph) < 0.02,
            "{} vs {tph}",
            a.timing.phase
        );
        tp.auto_phase = false;
        assert_eq!(tp.timing_mode(), TimingMode::Manual);
        let mut man = dp.clone();
        man.auto_phase = false;
        assert_eq!(man.timing_mode(), TimingMode::Manual);
    }

    /// The search stops when cancelled (inside the demodulator's timing stage).
    #[test]
    fn phase_search_cancels() {
        let (s, br, _) = gmsk_pd(4.0, 500, 0);
        let x = s.samples.as_real().unwrap();
        let stop = |_: f32| std::ops::ControlFlow::Break(());
        let r = phase_timing(x, (0, x.len()), 48_000.0, br, f64::from, &stop);
        assert!(r.is_err());
    }

    /// The soft value: the distance from the centre, capped at the outer line on each side.
    #[test]
    fn soft_value_caps_at_the_outer_lines() {
        let m = Soft::new(0.0, -3.0, 3.0);
        assert_eq!(m.of(-3.0), 3.0);
        assert_eq!(m.of(-5.0), 3.0, "beyond the outer line: as on it");
        assert_eq!(m.of(1.2), 1.2);
        assert_eq!(m.of(f64::NAN), 0.0);
        // FSK-2 with a dragged decision line: the caps are the distances to the lines.
        let f = Soft::new(0.5, -1.0, 1.0);
        assert_eq!(f.of(2.0), 0.5);
        assert_eq!(f.of(-2.0), 1.5);
        assert_eq!(f.of(0.0), 0.5);
    }

    /// MFSK-8 (rectangular CP-FSK, 40 samples per symbol) after the phase detector without an
    /// LPF: the band filter's ringing overshoots near every boundary; the instants are still
    /// the symbol centres and the symbols right.
    #[test]
    fn ringing_of_rectangular_keying_does_not_pull_the_instants() {
        use crate::ops::{OpKind, Operation};
        use sa_core::SignalParams;
        let sr = 48_000.0;
        let p = sa_gen::FskParams {
            sample_rate: sr,
            carrier: 6000.0,
            shift: 600.0,
            levels: 8,
            baud: 1200.0,
            len: 48_000,
            amp: 0.5,
            complex: false,
            seed: 21,
        };
        let tones: Vec<f64> = (0..8).map(|s| sa_gen::fsk_tone(&p, s)).collect();
        let sig = Signal::new(sa_gen::fsk(&p), sr, "m");
        let sel = Selection::default().with_freq(tones[0] - 600.0, tones[7] + 600.0);
        let d = Operation::new(OpKind::PhaseDetector)
            .apply(&sig, &sel, &SignalParams::default(), &sa_dsp::no_progress)
            .unwrap();
        let src = sa_gen::fsk_symbols(&p);
        for (lo, hi) in [(tones[0], tones[7]), (tones[0] - 70.0, tones[7] + 70.0)] {
            let dp = FskDemodParams::new(1200.0, 8, lo, hi);
            let r =
                demodulate(&d.signal, &Selection::default(), &dp, &sa_dsp::no_progress).unwrap();
            assert!(
                dphase(r.timing.phase, 0.0) < 0.02,
                "phase {}",
                r.timing.phase
            );
            let (mut e, mut n) = (0, 0);
            for (&t, &s) in r.instants.iter().zip(&r.symbols) {
                let k = (t / 40.0 - 0.5).round() as usize;
                if k >= 2 && k + 2 < src.len() {
                    n += 1;
                    e += usize::from(src[k] != s);
                }
            }
            assert!(e * 1000 <= n, "{e}/{n} errors");
        }
    }

    /// MFSK-4 at 3 dB SNR after the phase detector and the dem's LPF, with the markers on the
    /// 2 % / 98 % quantiles of the unfiltered (noisy) input — 20 % wider than the outer tones,
    /// the window's default: the instants are the symbol centres (the soft value does not rely
    /// on the inner level lines matching the levels).
    #[test]
    fn wide_markers_on_noisy_mfsk_keep_the_instants() {
        use crate::ops::{OpKind, Operation};
        use sa_core::SignalParams;
        let sr = 48_000.0;
        let p = sa_gen::FskParams {
            sample_rate: sr,
            carrier: 6000.0,
            shift: 600.0,
            levels: 4,
            baud: 600.0,
            len: 48_000,
            amp: 0.5,
            complex: false,
            seed: 11,
        };
        let x = sa_gen::add_awgn(&sa_gen::fsk(&p), 3.0, 111);
        let tones: Vec<f64> = (0..4).map(|s| sa_gen::fsk_tone(&p, s)).collect();
        let sig = Signal::new(x, sr, "m");
        let sel = Selection::default().with_freq(tones[0] - 600.0, tones[3] + 600.0);
        let d = Operation::new(OpKind::PhaseDetector)
            .apply(&sig, &sel, &SignalParams::default(), &sa_dsp::no_progress)
            .unwrap();
        let f = crate::fsk::filter_input(
            &d.signal,
            &Selection::default(),
            &crate::fsk::InputFilter::Lpf { cutoff: 600.0 },
            &sa_dsp::no_progress,
        )
        .unwrap();
        let mut v = d.signal.samples.as_real().unwrap().to_vec();
        v.sort_by(f32::total_cmp);
        let (lo, hi) = (f64::from(v[v.len() / 50]), f64::from(v[v.len() * 49 / 50]));
        assert!(tones[0] - lo > 200.0 && hi - tones[3] > 200.0, "{lo} {hi}");
        let src = sa_gen::fsk_symbols(&p);
        let dp = FskDemodParams::new(600.0, 4, lo, hi);
        let r = crate::fsk::demodulate_at(
            &f.signal,
            f.offset,
            &Selection::default(),
            &dp,
            &sa_dsp::no_progress,
        )
        .unwrap();
        assert!(
            dphase(r.timing.phase, 0.0) < 0.02,
            "phase {}",
            r.timing.phase
        );
        let (mut e, mut n) = (0, 0);
        for (&t, &s) in r.instants.iter().zip(&r.symbols) {
            let k = (t / 80.0 - 0.5).round() as usize;
            if k >= 2 && k + 2 < src.len() {
                n += 1;
                e += usize::from(src[k] != s);
            }
        }
        assert!(e * 50 <= n, "{e}/{n} errors");
    }

    #[test]
    fn spread_is_even_and_bounded() {
        assert_eq!(spread(5, 10), vec![0, 1, 2, 3, 4]);
        let s = spread(1000, 10);
        assert_eq!(s.len(), 10);
        assert_eq!(s[0], 50);
        assert_eq!(s[9], 950);
    }
}
