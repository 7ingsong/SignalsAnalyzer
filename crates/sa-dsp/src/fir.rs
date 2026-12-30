//! FIR filter design and zero-phase FFT overlap-save filtering.
//!
//! **Design** (coefficients in `f64`):
//! * [`lowpass`], [`bandpass`], [`bandstop`]: Kaiser-windowed sinc. The length and β follow
//!   from the transition width and the stopband attenuation (Kaiser's formulas); the default
//!   attenuation is [`DEFAULT_ATTEN_DB`] (90 dB, i.e. passband ripple ≈ ±0.0003 dB).
//! * [`complex_bandpass`]: a low-pass of half the bandwidth shifted to the band centre
//!   (complex taps, for asymmetric bands of I/Q signals).
//! * [`from_mask`]: frequency sampling of an arbitrary zero-phase gain mask on a fine grid,
//!   truncated and Kaiser-windowed (used for the "rectangular" filters with smooth edges).
//!
//! **Filtering** ([`Fir`]): overlap-save with an FFT of `≥ 4 ×` the filter length, in `f64`.
//! Output is **zero-phase**: the `(N − 1)/2` samples of group delay of the (odd-length) filter
//! are compensated, so output sample `n` is aligned with input sample `n` and the output has
//! the input's length. Samples outside the signal are treated as zero (filter transients of
//! about `N/2` samples at both ends). Blocks are independent and run in parallel on rayon.

use std::sync::Arc;

use rayon::prelude::*;
use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};
use sa_core::Complex32;

use crate::progress::{Cancelled, Progress, Tracker};
use crate::window::bessel_i0;

/// Complex `f64`.
pub type C64 = Complex<f64>;

/// Default stopband attenuation of the designed filters (dB).
pub const DEFAULT_ATTEN_DB: f64 = 90.0;
/// Longest filter the designers produce (taps); narrower transitions are widened to fit.
pub const MAX_TAPS: usize = 65_537;

/// Kaiser β for a stopband attenuation of `atten_db` (Kaiser 1974).
pub fn kaiser_beta(atten_db: f64) -> f64 {
    let a = atten_db;
    if a > 50.0 {
        0.1102 * (a - 8.7)
    } else if a >= 21.0 {
        0.5842 * (a - 21.0).powf(0.4) + 0.07886 * (a - 21.0)
    } else {
        0.0
    }
}

/// Odd Kaiser filter length for `atten_db` and a transition width of `transition` (fraction of
/// the sample rate), clamped to `3..=MAX_TAPS`.
pub fn kaiser_len(atten_db: f64, transition: f64) -> usize {
    let tw = transition.abs().max(1e-12);
    let n = ((atten_db - 7.95).max(0.0) / (14.36 * tw)).ceil();
    let n = if n.is_finite() {
        (n as usize + 1).min(MAX_TAPS)
    } else {
        MAX_TAPS
    };
    let n = n.max(3);
    if n % 2 == 0 { n - 1 } else { n }
}

/// Smallest transition width (fraction of SR) that fits in [`MAX_TAPS`] at `atten_db`.
pub fn min_transition(atten_db: f64) -> f64 {
    (atten_db - 7.95).max(0.0) / (14.36 * (MAX_TAPS - 1) as f64)
}

/// Symmetric Kaiser window of length `n` (`w[0] = w[n−1]`).
pub fn kaiser_window(n: usize, beta: f64) -> Vec<f64> {
    if n <= 1 {
        return vec![1.0; n];
    }
    let i0b = bessel_i0(beta);
    (0..n)
        .map(|i| {
            let r = 2.0 * i as f64 / (n - 1) as f64 - 1.0;
            bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / i0b
        })
        .collect()
}

/// `sin(πx) / (πx)`.
pub fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-12 {
        1.0
    } else {
        let px = std::f64::consts::PI * x;
        px.sin() / px
    }
}

/// Root-raised-cosine impulse response at `t` symbol periods, roll-off `alpha` (clamped to
/// `(0, 1]`); `∫ p² dt = T` (unit energy per symbol), and RRC ⊛ RRC is a raised cosine
/// without ISI. Same definition as `sa_gen::rrc`.
pub fn rrc(t: f64, alpha: f64) -> f64 {
    use std::f64::consts::PI;
    let a = alpha.clamp(1e-6, 1.0);
    if t.abs() < 1e-12 {
        return 1.0 - a + 4.0 * a / PI;
    }
    let q = 4.0 * a * t;
    if (q.abs() - 1.0).abs() < 1e-9 {
        let x = PI / (4.0 * a);
        return a / 2f64.sqrt() * ((1.0 + 2.0 / PI) * x.sin() + (1.0 - 2.0 / PI) * x.cos());
    }
    ((PI * t * (1.0 - a)).sin() + q * (PI * t * (1.0 + a)).cos()) / (PI * t * (1.0 - q * q))
}

/// RRC matched-filter taps for `sps` samples per symbol (may be fractional), roll-off
/// `alpha`, `span` symbols long (odd number of taps, centred), normalized to unit sum (DC
/// gain 1, so a constant symbol stream keeps its amplitude).
pub fn rrc_taps(sps: f64, alpha: f64, span: usize) -> Vec<f64> {
    let half = ((span as f64 * sps / 2.0).round() as usize).max(1);
    let h: Vec<f64> = (0..=2 * half)
        .map(|i| rrc((i as f64 - half as f64) / sps, alpha))
        .collect();
    let s: f64 = h.iter().sum();
    h.iter().map(|v| v / s).collect()
}

/// Span (symbols) of the WF RRC filter ([`rrc_filter`]) unless that exceeds [`MAX_TAPS`].
pub const RRC_SPAN: usize = 16;

/// Span (symbols) of the WF RRC filter for roll-off `alpha`: [`RRC_SPAN`], longer for a small
/// α (its slowly decaying tails): `max(16, ⌈4/α⌉)` — α 0.1 → 40 symbols. Trade-off: a longer
/// filter is slower and its transients at the ends of the record are longer.
pub fn rrc_span(alpha: f64) -> usize {
    RRC_SPAN.max((4.0 / alpha.clamp(0.05, 1.0)).ceil() as usize)
}

/// `true` if the WF RRC filter fits for `sps` samples per symbol: at least [`RRC_SPAN`]
/// symbols within [`MAX_TAPS`] taps (else the symbol rate is too low for the sample rate:
/// decimate first). 65 537 taps: up to 4096 samples per symbol.
pub fn rrc_fits(sps: f64) -> bool {
    // In f64: a huge `sps` (a tiny Br) must give `false`, not an integer overflow.
    sps.is_finite() && 2.0 * (RRC_SPAN as f64 * sps / 2.0).round() + 1.0 <= MAX_TAPS as f64
}

/// Number of taps (odd, 3…[`MAX_TAPS`]) of [`rrc_filter_taps`] for `sps` samples per symbol
/// and roll-off `alpha`: `2·round(span·sps/2) + 1` with [`rrc_span`] symbols, capped.
pub fn rrc_filter_len(sps: f64, alpha: f64) -> usize {
    // Clamped in f64 (an infinite / huge `sps` must not reach an integer multiply).
    let half = (rrc_span(alpha) as f64 * sps.max(1e-9) / 2.0)
        .round()
        .clamp(1.0, ((MAX_TAPS - 1) / 2) as f64) as usize;
    2 * half + 1
}

/// Taps of the WF RRC filter ([`rrc_filter`]) for `sps` samples per symbol: as [`rrc_taps`]
/// over [`rrc_span`] symbols (the extra length of a small α capped at [`MAX_TAPS`] taps; the
/// operation refuses rates where even [`RRC_SPAN`] symbols do not fit, [`rrc_fits`]),
/// normalized to unit sum.
pub fn rrc_filter_taps(sps: f64, alpha: f64) -> Vec<f64> {
    let sps = sps.max(1e-9);
    let half = rrc_filter_len(sps, alpha) / 2;
    let h: Vec<f64> = (0..=2 * half)
        .map(|i| rrc((i as f64 - half as f64) / sps, alpha))
        .collect();
    let s: f64 = h.iter().sum();
    h.iter().map(|v| v / s).collect()
}

/// U-24 RRC filter of the WaveForm window (GitHub issues #17, #18): the root-raised-cosine
/// matched filter for the symbol rate `br` (Bd, `sps = sr / br` samples per symbol, may be
/// fractional) with roll-off `alpha` (clamped to 0.05…1), applied **zero-phase** (the group
/// delay of the odd, symmetric filter is compensated: no time shift, the output has the
/// input's length) with DC gain 1 (a constant keeps its level, so a phase-detector output keeps
/// its Hz scale). Real or I/Q input (I and Q filtered alike, a baseband matched filter).
/// Its −3 dB point is at `br/2`, the stop band starts at `(1 + α)·br/2`. Cancellable through
/// `progress`.
pub fn rrc_filter(
    x: &sa_core::Samples,
    sr: f64,
    br: f64,
    alpha: f64,
    progress: Progress<'_>,
) -> Result<sa_core::Samples, Cancelled> {
    let sps = (sr / br).max(1.0);
    let fir = Fir::from_real(&rrc_filter_taps(sps, alpha.clamp(0.05, 1.0)));
    Ok(match x {
        sa_core::Samples::Real(v) => fir.filter_real(v, progress)?.into(),
        sa_core::Samples::Complex(v) => fir.filter_complex(v, progress)?.into(),
    })
}

/// Kaiser-windowed sinc low-pass. `cutoff` is the −6 dB frequency and `transition` the full
/// transition width, both as fractions of the sample rate. Unity DC gain.
pub fn lowpass(cutoff: f64, transition: f64, atten_db: f64) -> Vec<f64> {
    let n = kaiser_len(atten_db, transition);
    lowpass_n(cutoff, n, kaiser_beta(atten_db))
}

fn lowpass_n(cutoff: f64, n: usize, beta: f64) -> Vec<f64> {
    let d = (n / 2) as f64;
    let w = kaiser_window(n, beta);
    (0..n)
        .map(|i| 2.0 * cutoff * sinc(2.0 * cutoff * (i as f64 - d)) * w[i])
        .collect()
}

/// Kaiser-windowed band-pass `[lo, hi]` (fractions of SR, `0 ≤ lo < hi ≤ 0.5`), real taps.
pub fn bandpass(lo: f64, hi: f64, transition: f64, atten_db: f64) -> Vec<f64> {
    let n = kaiser_len(atten_db, transition);
    let beta = kaiser_beta(atten_db);
    let a = lowpass_n(hi, n, beta);
    let b = lowpass_n(lo, n, beta);
    a.iter().zip(&b).map(|(x, y)| x - y).collect()
}

/// Kaiser-windowed band-stop `[lo, hi]` (complement of [`bandpass`]).
pub fn bandstop(lo: f64, hi: f64, transition: f64, atten_db: f64) -> Vec<f64> {
    let mut h: Vec<f64> = bandpass(lo, hi, transition, atten_db)
        .iter()
        .map(|v| -v)
        .collect();
    let d = h.len() / 2;
    h[d] += 1.0;
    h
}

/// Complex band-pass `[lo, hi]` (fractions of SR in `[−0.5, 0.5]`) for I/Q signals: a
/// low-pass of half the bandwidth shifted to the band centre.
pub fn complex_bandpass(lo: f64, hi: f64, transition: f64, atten_db: f64) -> Vec<C64> {
    let (lo, hi) = (lo.min(hi), lo.max(hi));
    let h = lowpass((hi - lo) / 2.0, transition, atten_db);
    let fc = (lo + hi) / 2.0;
    let d = (h.len() / 2) as f64;
    h.iter()
        .enumerate()
        .map(|(i, &v)| C64::from_polar(v, std::f64::consts::TAU * fc * (i as f64 - d)))
        .collect()
}

/// Frequency-sampling design: `n` taps (odd) approximating the zero-phase gain `mask(f)`,
/// `f` in fractions of SR on `[−0.5, 0.5)`. The mask is sampled on a grid of `≥ 8n` points,
/// transformed, truncated to `n` taps around zero and multiplied by a Kaiser window (β).
/// The windowing smooths the mask over about `±2·√(1+(β/π)²)/n` (fraction of SR); keep mask
/// features (transition widths) wider than that.
pub fn from_mask(mask: impl Fn(f64) -> f64, n: usize, beta: f64) -> Vec<C64> {
    let n = if n.is_multiple_of(2) { n + 1 } else { n.max(1) };
    let g = (8 * n).next_power_of_two().max(64);
    let mut buf: Vec<C64> = (0..g)
        .map(|k| {
            let f = if k < g / 2 {
                k as f64 / g as f64
            } else {
                (k as f64 - g as f64) / g as f64
            };
            C64::new(mask(f), 0.0)
        })
        .collect();
    FftPlanner::<f64>::new()
        .plan_fft_inverse(g)
        .process(&mut buf);
    let w = kaiser_window(n, beta);
    let d = n / 2;
    (0..n)
        .map(|i| {
            let k = (i as isize - d as isize).rem_euclid(g as isize) as usize;
            buf[k] * (w[i] / g as f64)
        })
        .collect()
}

/// Block consumer of [`Fir::process`]: `(first absolute index, filtered values, output slice)`.
pub type Store<'a, T> = dyn Fn(usize, &[C64], &mut [T]) + Sync + 'a;

/// Input of [`Fir::process`].
#[derive(Debug, Clone, Copy)]
pub enum Input<'a> {
    /// Real samples.
    Real(&'a [f32]),
    /// Complex samples.
    Complex(&'a [Complex32]),
}

impl Input<'_> {
    /// Number of samples.
    pub fn len(&self) -> usize {
        match self {
            Input::Real(x) => x.len(),
            Input::Complex(x) => x.len(),
        }
    }

    /// `true` if empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Fill `buf` with samples `start..start + buf.len()` (zeros outside the signal).
    fn load(&self, start: isize, buf: &mut [C64]) {
        let len = self.len() as isize;
        for (i, b) in buf.iter_mut().enumerate() {
            let k = start + i as isize;
            *b = if k < 0 || k >= len {
                C64::new(0.0, 0.0)
            } else {
                match self {
                    Input::Real(x) => C64::new(f64::from(x[k as usize]), 0.0),
                    Input::Complex(x) => {
                        let v = x[k as usize];
                        C64::new(f64::from(v.re), f64::from(v.im))
                    }
                }
            };
        }
    }
}

/// A zero-phase FIR filter applied by FFT overlap-save.
pub struct Fir {
    taps: Vec<C64>,
    real: bool,
    m: usize,
    spec: Vec<C64>,
    fwd: Arc<dyn Fft<f64>>,
    inv: Arc<dyn Fft<f64>>,
}

impl std::fmt::Debug for Fir {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Fir")
            .field("taps", &self.taps.len())
            .field("real", &self.real)
            .field("fft", &self.m)
            .finish()
    }
}

impl Fir {
    /// Filter from complex taps. Taps whose imaginary parts are all negligible
    /// (`≤ 1e-12 ×` the largest tap) are treated as real.
    ///
    /// # Panics
    /// If `taps` is empty or of even length (zero-phase needs an integer delay).
    pub fn new(mut taps: Vec<C64>) -> Fir {
        assert!(taps.len() % 2 == 1, "FIR length must be odd");
        let peak = taps.iter().map(|t| t.norm()).fold(0.0, f64::max);
        let real = taps.iter().all(|t| t.im.abs() <= 1e-12 * peak);
        if real {
            taps.iter_mut().for_each(|t| t.im = 0.0);
        }
        let n = taps.len();
        let m = (4 * n).next_power_of_two().max(1024);
        let mut planner = FftPlanner::<f64>::new();
        let fwd = planner.plan_fft_forward(m);
        let inv = planner.plan_fft_inverse(m);
        let mut spec = vec![C64::new(0.0, 0.0); m];
        for (s, t) in spec.iter_mut().zip(&taps) {
            *s = *t / m as f64;
        }
        fwd.process(&mut spec);
        Fir {
            taps,
            real,
            m,
            spec,
            fwd,
            inv,
        }
    }

    /// Filter from real taps.
    pub fn from_real(taps: &[f64]) -> Fir {
        Fir::new(taps.iter().map(|&t| C64::new(t, 0.0)).collect())
    }

    /// Number of taps.
    pub fn len(&self) -> usize {
        self.taps.len()
    }

    /// Never empty.
    pub fn is_empty(&self) -> bool {
        self.taps.is_empty()
    }

    /// `true` for real taps.
    pub fn is_real(&self) -> bool {
        self.real
    }

    /// Group delay `(N − 1)/2` that the zero-phase output compensates.
    pub fn delay(&self) -> usize {
        self.taps.len() / 2
    }

    /// The taps.
    pub fn taps(&self) -> &[C64] {
        &self.taps
    }

    /// Zero-phase frequency response at `f` (fraction of SR).
    pub fn response(&self, f: f64) -> C64 {
        let d = self.delay() as f64;
        self.taps
            .iter()
            .enumerate()
            .map(|(i, &h)| h * C64::from_polar(1.0, -std::f64::consts::TAU * f * (i as f64 - d)))
            .sum()
    }

    /// Filter output samples `out_start .. out_start + out.len()` of `input`.
    ///
    /// For every block of filtered values, `store(n0, y, dst)` is called with the absolute
    /// index `n0` of the first value, the filtered values `y` (`f64`) and the matching part
    /// of `out`. Blocks run in parallel; `progress` gets the fraction of `out` done.
    pub fn process<T: Send>(
        &self,
        input: Input<'_>,
        out: &mut [T],
        out_start: usize,
        store: &Store<'_, T>,
        progress: Progress<'_>,
    ) -> Result<(), Cancelled> {
        let n = self.taps.len();
        let l = self.m - n + 1;
        let d = self.delay() as isize;
        let tracker = Tracker::new(progress, out.len());
        let scratch_len = self
            .fwd
            .get_inplace_scratch_len()
            .max(self.inv.get_inplace_scratch_len());
        out.par_chunks_mut(l).enumerate().try_for_each_init(
            || {
                (
                    vec![C64::new(0.0, 0.0); self.m],
                    vec![C64::new(0.0, 0.0); scratch_len],
                )
            },
            |(buf, scratch), (c, dst)| {
                tracker.check()?;
                let o = out_start + c * l;
                input.load(o as isize - d, buf);
                self.fwd.process_with_scratch(buf, scratch);
                for (b, s) in buf.iter_mut().zip(&self.spec) {
                    *b *= s;
                }
                self.inv.process_with_scratch(buf, scratch);
                store(o, &buf[n - 1..n - 1 + dst.len()], dst);
                tracker.add(dst.len())
            },
        )
    }

    /// Filter a real signal with real taps (zero-phase, same length).
    ///
    /// # Panics
    /// If the taps are complex (use [`Fir::filter_real_to_complex`]).
    pub fn filter_real(&self, x: &[f32], progress: Progress<'_>) -> Result<Vec<f32>, Cancelled> {
        assert!(self.real, "complex taps need a complex output");
        let mut out = vec![0.0f32; x.len()];
        self.process(
            Input::Real(x),
            &mut out,
            0,
            &|_, y, dst| {
                for (o, v) in dst.iter_mut().zip(y) {
                    *o = v.re as f32;
                }
            },
            progress,
        )?;
        Ok(out)
    }

    /// Filter a real signal with (possibly complex) taps into a complex signal.
    pub fn filter_real_to_complex(
        &self,
        x: &[f32],
        progress: Progress<'_>,
    ) -> Result<Vec<Complex32>, Cancelled> {
        self.filter_any(Input::Real(x), progress)
    }

    /// Filter a complex signal (zero-phase, same length).
    pub fn filter_complex(
        &self,
        x: &[Complex32],
        progress: Progress<'_>,
    ) -> Result<Vec<Complex32>, Cancelled> {
        self.filter_any(Input::Complex(x), progress)
    }

    fn filter_any(
        &self,
        input: Input<'_>,
        progress: Progress<'_>,
    ) -> Result<Vec<Complex32>, Cancelled> {
        let mut out = vec![Complex32::new(0.0, 0.0); input.len()];
        self.process(
            input,
            &mut out,
            0,
            &|_, y, dst| {
                for (o, v) in dst.iter_mut().zip(y) {
                    *o = Complex32::new(v.re as f32, v.im as f32);
                }
            },
            progress,
        )?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::progress::no_progress;
    use std::ops::ControlFlow;

    /// U-26: the length helper is the taps' length (odd, capped at MAX_TAPS, at least 3).
    #[test]
    fn rrc_filter_len_matches_the_taps() {
        for (sps, a) in [
            (20.0, 0.5),
            (10.3, 0.1),
            (1.0, 1.0),
            (4096.0, 0.5),
            (1e9, 0.05),
        ] {
            let n = rrc_filter_len(sps, a);
            assert_eq!(n % 2, 1);
            assert!((3..=MAX_TAPS).contains(&n));
            assert_eq!(n, rrc_filter_taps(sps, a).len(), "sps {sps}, α {a}");
        }
        assert_eq!(rrc_filter_len(20.0, 0.5), 2 * 160 + 1);
        assert_eq!(rrc_filter_len(f64::INFINITY, 0.5), MAX_TAPS);
    }

    /// U-24 golden test: an RRC-shaped BPSK (α 0.5, 20 samples per symbol) in white noise
    /// through the WF RRC filter: the SNR improves by > 10 dB, nothing is shifted in time
    /// (an impulse stays on its sample, the filtered clean signal correlates best with the
    /// input at lag 0), DC gain 1; I/Q alike.
    #[test]
    fn rrc_filter_is_a_zero_phase_matched_filter() {
        use sa_core::Samples;
        let (sr, br, alpha) = (8000.0, 400.0, 0.5);
        let n = 40_000;
        let clean = sa_gen::shaped(&sa_gen::ShapedParams {
            constellation: sa_gen::Constellation::Bpsk,
            pulse: sa_gen::Pulse::Rrc { alpha, span: 16 },
            sample_rate: sr,
            carrier: 0.0,
            baud: br,
            len: n,
            amp: 1.0,
            complex: false,
            seed: 7,
        });
        let noise = sa_gen::white_noise(n, 0.5, false, 11);
        let run = |x: &Samples| rrc_filter(x, sr, br, alpha, &no_progress).unwrap();
        let pw = |x: &[f32]| x.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / x.len() as f64;
        let (c, z) = (clean.as_real().unwrap(), noise.as_real().unwrap());
        let (yc, yz) = (run(&clean), run(&noise));
        let (yc, yz) = (yc.as_real().unwrap(), yz.as_real().unwrap());
        let gain = 10.0 * ((pw(yc) / pw(yz)) / (pw(c) / pw(z))).log10();
        assert!(gain > 10.0, "SNR gain {gain:.2} dB");
        // No time shift: the best lag of the filtered vs the input is 0.
        let xc = |lag: isize| -> f64 {
            (1000..n - 1000)
                .map(|i| f64::from(c[i]) * f64::from(yc[(i as isize + lag) as usize]))
                .sum()
        };
        let best = (-5..=5).max_by(|a, b| xc(*a).total_cmp(&xc(*b))).unwrap();
        assert_eq!(best, 0);
        // An impulse stays on its sample, the response is symmetric.
        let mut imp = vec![0.0f32; 4001];
        imp[2000] = 1.0;
        let y = run(&Samples::from(imp));
        let y = y.as_real().unwrap();
        let k = (0..y.len()).max_by(|a, b| y[*a].total_cmp(&y[*b])).unwrap();
        assert_eq!(k, 2000);
        for d in 1..60 {
            assert!((y[2000 - d] - y[2000 + d]).abs() < 1e-6, "{d}");
        }
        // DC gain 1 (away from the ends).
        let y = run(&Samples::from(vec![3.0f32; 4000]));
        assert!((y.as_real().unwrap()[2000] - 3.0).abs() < 1e-5);
        // I/Q: I and Q filtered alike.
        let iq: Vec<Complex32> = c.iter().map(|v| Complex32::new(*v, -*v)).collect();
        let y = run(&Samples::from(iq));
        let Samples::Complex(y) = y else {
            panic!("complex out")
        };
        for i in [1000, 5000, 20_000] {
            assert!((y[i].re - yc[i]).abs() < 1e-5 && (y[i].im + yc[i]).abs() < 1e-5);
        }
        // Huge sps: the filter is shortened to MAX_TAPS.
        assert!(rrc_filter_taps(48_000.0, 0.5).len() <= MAX_TAPS);
        assert_eq!(rrc_filter_taps(20.0, 0.5).len(), 2 * 160 + 1);
        // A small α: 4/α symbols (α 0.1 → 40), still capped.
        assert_eq!(rrc_span(0.1), 40);
        assert_eq!(rrc_span(0.5), 16);
        assert_eq!(rrc_filter_taps(20.0, 0.1).len(), 2 * 400 + 1);
        assert_eq!(rrc_filter_taps(4096.0, 0.05).len(), MAX_TAPS);
        // 16 symbols fit up to 4096 samples per symbol.
        assert!(rrc_fits(4096.0));
        assert!(!rrc_fits(4096.1));
        assert!(!rrc_fits(f64::INFINITY));
        assert!(!rrc_fits(1e300) && !rrc_fits(f64::NAN));
        assert_eq!(rrc_filter_taps(1e300, 0.5).len(), MAX_TAPS);
        assert_eq!(rrc_filter_taps(f64::INFINITY, 0.5).len(), MAX_TAPS);
    }

    #[test]
    fn rrc_taps_are_a_nyquist_pair() {
        // RRC ⊛ RRC sampled at the symbol instants: zero ISI (raised cosine), within the
        // truncation error of a 16-symbol span.
        let sps = 8.0;
        let h = rrc_taps(sps, 0.35, 16);
        assert_eq!(h.len() % 2, 1);
        assert!((h.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        let n = h.len();
        let g: Vec<f64> = (0..2 * n - 1)
            .map(|k| {
                (0..n)
                    .filter(|&i| k >= i && k - i < n)
                    .map(|i| h[i] * h[k - i])
                    .sum()
            })
            .collect();
        let c = n - 1;
        for m in 1..6 {
            let isi = g[c + m * 8] / g[c];
            assert!(isi.abs() < 2e-3, "{m}: {isi}");
        }
        assert!((rrc(0.0, 0.35) - (1.0 - 0.35 + 1.4 / std::f64::consts::PI)).abs() < 1e-12);
    }

    fn db(x: f64) -> f64 {
        20.0 * x.max(1e-30).log10()
    }

    #[test]
    fn kaiser_formulas() {
        assert!((kaiser_beta(90.0) - 8.959_26).abs() < 1e-4);
        assert_eq!(kaiser_beta(10.0), 0.0);
        let n = kaiser_len(80.0, 0.01);
        assert_eq!(n % 2, 1);
        assert!((500..=505).contains(&n), "{n}");
        assert_eq!(kaiser_len(80.0, 1e-9), MAX_TAPS);
        let w = kaiser_window(9, 5.0);
        assert!((w[4] - 1.0).abs() < 1e-15);
        assert!((w[0] - w[8]).abs() < 1e-15);
    }

    #[test]
    fn lowpass_meets_spec() {
        // fc = 0.1, transition 0.02 → passband ≤ 0.09, stopband ≥ 0.11.
        let h = Fir::from_real(&lowpass(0.1, 0.02, 90.0));
        assert!(h.is_real());
        for i in 0..=90 {
            let f = i as f64 * 0.001;
            let g = db(h.response(f).norm());
            assert!(g.abs() < 0.001, "passband {f}: {g}");
        }
        for i in 110..=500 {
            let f = i as f64 * 0.001;
            let g = db(h.response(f).norm());
            assert!(g < -88.0, "stopband {f}: {g}");
        }
        assert!((db(h.response(0.1).norm()) + 6.02).abs() < 0.1);
    }

    #[test]
    fn bandpass_bandstop_complement() {
        let bp = Fir::from_real(&bandpass(0.1, 0.2, 0.01, 85.0));
        let bs = Fir::from_real(&bandstop(0.1, 0.2, 0.01, 85.0));
        for f in [0.0, 0.05, 0.15, 0.25, 0.4] {
            let s = bp.response(f) + bs.response(f);
            assert!((s.re - 1.0).abs() < 1e-12 && s.im.abs() < 1e-12);
        }
        assert!(db(bp.response(0.15).norm()).abs() < 0.001);
        assert!(db(bp.response(0.05).norm()) < -83.0);
        assert!(db(bs.response(0.15).norm()) < -83.0);
    }

    #[test]
    fn complex_bandpass_is_one_sided() {
        let h = Fir::new(complex_bandpass(0.1, 0.2, 0.01, 85.0));
        assert!(!h.is_real());
        assert!(db(h.response(0.15).norm()).abs() < 0.001);
        assert!(db(h.response(-0.15).norm()) < -83.0);
    }

    #[test]
    fn mask_design_follows_mask() {
        // Keep [0.1, 0.2] one-sided (complex), raised-cosine edges in the middle of a 0.02
        // transition (as `spectral` designs them), length for a quarter of the transition.
        let mask = |f: f64| {
            let d = if f < 0.1 {
                0.1 - f
            } else if f > 0.2 {
                f - 0.2
            } else {
                0.0
            };
            if d <= 0.005 {
                1.0
            } else if d >= 0.015 {
                0.0
            } else {
                0.5 * (1.0 + (std::f64::consts::PI * (d - 0.005) / 0.01).cos())
            }
        };
        let n = kaiser_len(90.0, 0.005);
        let h = Fir::new(from_mask(mask, n, kaiser_beta(90.0)));
        assert!(!h.is_real());
        for i in 0..=200 {
            let f = 0.1 + 0.0005 * i as f64;
            let g = db(h.response(f).norm());
            assert!(g.abs() < 0.001, "{f}: {g}");
        }
        for i in 0..=100 {
            for f in [0.22 + 0.001 * i as f64, 0.08 - 0.001 * i as f64, -0.15] {
                let g = db(h.response(f).norm());
                assert!(g < -88.0, "{f}: {g}");
            }
        }
    }

    #[test]
    fn overlap_save_matches_direct_convolution_and_is_zero_phase() {
        let taps = lowpass(0.2, 0.05, 60.0);
        let h = Fir::from_real(&taps);
        let x: Vec<f32> = (0..5000)
            .map(|i| ((i * 7919) % 101) as f32 / 50.0 - 1.0)
            .collect();
        let y = h.filter_real(&x, &no_progress).unwrap();
        let d = h.delay() as isize;
        for n in [0usize, 1, 17, 999, 1000, 2500, 4999] {
            let mut acc = 0.0f64;
            for (k, &t) in taps.iter().enumerate() {
                let i = n as isize + d - k as isize;
                if i >= 0 && (i as usize) < x.len() {
                    acc += t * f64::from(x[i as usize]);
                }
            }
            assert!(
                (acc - f64::from(y[n])).abs() < 1e-5,
                "n {n}: {acc} vs {}",
                y[n]
            );
        }
        // Complex path gives the same.
        let xc: Vec<Complex32> = x.iter().map(|&v| Complex32::new(v, -v)).collect();
        let yc = h.filter_complex(&xc, &no_progress).unwrap();
        for n in [0, 1234, 4999] {
            assert!((yc[n].re - y[n]).abs() < 1e-5 && (yc[n].im + y[n]).abs() < 1e-5);
        }
    }

    #[test]
    fn cancellation() {
        let h = Fir::from_real(&lowpass(0.1, 0.001, 80.0));
        let x = vec![0.5f32; 2_000_000];
        let stop = |f: f32| {
            if f > 0.1 {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        };
        assert_eq!(h.filter_real(&x, &stop), Err(Cancelled));
    }
}
