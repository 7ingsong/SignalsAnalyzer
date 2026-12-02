//! Spectral signal-preparation operations: band filters (T-3 Filter, T-4 Remove band,
//! T-5 Remove rectangle), frequency shift (T-20), translation of a band down to the low range
//! without/with inversion (T-15/T-16) and spectrum inversion (T-17).
//!
//! # "Rectangular" filters
//! SA's Filter is "high order, rectangular". Here every band operation is a zero-phase FIR
//! applied by FFT overlap-save ([`crate::fir`]), designed by frequency sampling of a gain mask
//! that is 1 inside the H band and falls to 0 with a smooth **raised-cosine** edge placed in
//! the middle of a guard zone of width `transition` *outside* the band (see [`band_gain`]).
//! The FIR length follows Kaiser's formula for a quarter of the transition and
//! [`BandSpec::atten_db`] (default 90 dB), capped at [`crate::fir::MAX_TAPS`]. Result:
//! T-3 passes the whole marked band flat (ripple < 0.001 dB up to the markers) and attenuates
//! everything farther than `transition` from the band by ≥ `atten_db`; T-4 removes the whole
//! marked band (T-4 = identity − T-3 exactly).
//!
//! Trade-off: the transition sets both steepness and ringing. The impulse response spans
//! `≈ 23/transition` seconds at 90 dB, but thanks to the smooth (raised-cosine) edge its tails
//! decay fast, so a pulse or a keyed carrier next to the band edge rings only weakly. The
//! default transition, `sr/1024` (one bin of the default SizeFFT), makes the edges look sharp
//! on the default sonogram; a wider transition gives shorter ringing and a shorter filter.
//!
//! # Real and complex signals
//! Complex (I/Q) signals have frequencies in `[−sr/2, sr/2)`; bands are used as given (an
//! asymmetric band gives complex taps). Real signals have `[0, sr/2]`; band edges are applied
//! symmetrically to the negative frequencies (real taps).
//!
//! Shifting and translating a **real** signal goes through the analytic signal (one-sided
//! complex band filter = FFT-domain Hilbert transformer) and takes the real part at the end.
//! Spectral components that would land below 0 Hz or above sr/2 are **removed** instead of
//! folding back as mirror images (their edges are smoothed over ≈ `6·sr/N`). For **complex**
//! signals a shift is an exact multiplication by `e^{j2πΔf·n/sr}` (phase from the sample index
//! in `f64`); components shifted past ±sr/2 wrap around (alias) to the other end.

use std::f64::consts::{PI, TAU};

use rayon::prelude::*;
use sa_core::{Complex32, Samples};
use serde::{Deserialize, Serialize};

use crate::fir::{self, C64, DEFAULT_ATTEN_DB, Fir, Input};
use crate::progress::{Cancelled, Progress, Tracker};

/// Default transition width as a fraction of the sample rate (`sr/1024`).
pub const DEFAULT_TRANSITION_FRACTION: f64 = 1.0 / 1024.0;
/// Default guard of T-15/T-16 as a fraction of the bandwidth.
pub const DEFAULT_GUARD_FRACTION: f64 = 0.05;

/// Edge and stopband specification of the band operations.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BandSpec {
    /// Width of the raised-cosine edge in Hz; `None` → `sr/1024`. Widened if needed so that
    /// the filter fits in [`fir::MAX_TAPS`].
    pub transition_hz: Option<f64>,
    /// Stopband attenuation in dB (≥ 20).
    pub atten_db: f64,
}

impl Default for BandSpec {
    fn default() -> Self {
        BandSpec {
            transition_hz: None,
            atten_db: DEFAULT_ATTEN_DB,
        }
    }
}

impl BandSpec {
    /// Effective transition width in Hz at sample rate `sr`.
    pub fn transition(&self, sr: f64) -> f64 {
        let min = 4.0 * fir::min_transition(self.atten()) * sr;
        self.transition_hz
            .filter(|t| t.is_finite() && *t > 0.0)
            .unwrap_or(sr * DEFAULT_TRANSITION_FRACTION)
            .max(min)
    }

    fn atten(&self) -> f64 {
        if self.atten_db.is_finite() {
            self.atten_db.clamp(20.0, 200.0)
        } else {
            DEFAULT_ATTEN_DB
        }
    }

    /// Number of taps used at sample rate `sr`.
    pub fn taps(&self, sr: f64) -> usize {
        fir::kaiser_len(self.atten(), self.transition(sr) / 4.0 / sr)
    }

    /// Design a filter for the gain `mask(f_hz)`, `f` in `[−sr/2, sr/2)`.
    pub(crate) fn design(&self, sr: f64, mask: impl Fn(f64) -> f64) -> Fir {
        let n = self.taps(sr);
        Fir::new(fir::from_mask(
            |f| mask(f * sr),
            n,
            fir::kaiser_beta(self.atten()),
        ))
    }
}

/// Gain of the "keep band" mask at `f`: 1 inside `[lo, hi]` and up to `w/4` outside it,
/// raised-cosine from 1 to 0 between `w/4` and `3w/4` outside, 0 beyond. After the FIR
/// design's smoothing (±`w/4`) the response is flat inside the band and ≥ `atten_db` down
/// farther than `w` from it.
pub fn band_gain(f: f64, lo: f64, hi: f64, w: f64) -> f64 {
    let d = if f < lo {
        lo - f
    } else if f > hi {
        f - hi
    } else {
        return 1.0;
    };
    if w <= 0.0 || d >= 0.75 * w {
        0.0
    } else if d <= 0.25 * w {
        1.0
    } else {
        0.5 * (1.0 + (2.0 * PI * (d - 0.25 * w) / w).cos())
    }
}

/// [`band_gain`] on the frequency circle of a complex signal (`+sr/2 ≡ −sr/2`): a band that
/// touches one end of `[−sr/2, sr/2)` continues smoothly at the other end, so it stays flat
/// up to ±sr/2.
pub fn band_gain_circular(f: f64, lo: f64, hi: f64, w: f64, sr: f64) -> f64 {
    band_gain(f, lo, hi, w)
        .max(band_gain(f + sr, lo, hi, w))
        .max(band_gain(f - sr, lo, hi, w))
}

/// Smallest H band (Hz) that the in-band inversion of [`invert`] can resolve at `sr`: four
/// times the narrowest transition that fits in [`fir::MAX_TAPS`] at `spec.atten_db`.
pub fn min_invert_band(sr: f64, spec: &BandSpec) -> f64 {
    4.0 * BandSpec {
        transition_hz: Some(f64::MIN_POSITIVE),
        ..*spec
    }
    .transition(sr)
}

/// Check the real-signal band precondition.
fn assert_real_band(lo: f64, hi: f64, sr: f64) {
    assert!(
        lo >= 0.0 && hi <= sr / 2.0 + 1e-9,
        "a band of a real signal must lie in [0, sr/2], got {lo}..{hi} Hz"
    );
}

/// Phasor `e^{j2π·hz·n/sr}` with the phase taken from the sample index in `f64`
/// (`2π·frac(n·hz/sr)`: no accumulated drift).
#[inline]
pub fn phasor(n: usize, hz: f64, sr: f64) -> C64 {
    C64::from_polar(1.0, TAU * (n as f64 * hz / sr).fract())
}

pub(crate) fn to_c32(v: C64) -> Complex32 {
    Complex32::new(v.re as f32, v.im as f32)
}

pub(crate) fn c64(v: Complex32) -> C64 {
    C64::new(f64::from(v.re), f64::from(v.im))
}

/// T-3 (`keep = true`, Filter: keep only the H band) and T-4 (`keep = false`, Remove band).
/// `lo..hi` in Hz: in `[0, sr/2]` for real signals, `[−sr/2, sr/2]` for complex ones (a
/// complex band may touch ±sr/2; the mask wraps around the frequency circle).
///
/// # Panics
/// If a real signal's band is outside `[0, sr/2]` (`sa_analysis::Operation::check` rejects
/// such bands with a message first).
pub fn filter_band(
    x: &Samples,
    sr: f64,
    (lo, hi): (f64, f64),
    keep: bool,
    spec: &BandSpec,
    progress: Progress<'_>,
) -> Result<Samples, Cancelled> {
    let (lo, hi) = (lo.min(hi), lo.max(hi));
    let w = spec.transition(sr);
    let gain = |g: f64| if keep { g } else { 1.0 - g };
    Ok(match x {
        Samples::Real(v) => {
            assert_real_band(lo, hi, sr);
            let h = spec.design(sr, |f| gain(band_gain(f.abs(), lo, hi, w)));
            h.filter_real(v, progress)?.into()
        }
        Samples::Complex(v) => {
            let h = spec.design(sr, |f| gain(band_gain_circular(f, lo, hi, w, sr)));
            h.filter_complex(v, progress)?.into()
        }
    })
}

/// Gain at 0 Hz of the real-signal filter of [`filter_band`] (`keep`: Filter, else Remove
/// band) for the band `lo..hi` — whether the operation keeps a signal's DC (its mean). The
/// mask is flat to `w/4` outside the band, so a band starting slightly above 0 Hz (within a
/// fraction of the transition width) still passes DC.
pub fn real_dc_gain(sr: f64, (lo, hi): (f64, f64), keep: bool, spec: &BandSpec) -> f64 {
    let (lo, hi) = (lo.min(hi), lo.max(hi));
    let w = spec.transition(sr);
    let gain = |g: f64| if keep { g } else { 1.0 - g };
    spec.design(sr, |f| gain(band_gain(f.abs(), lo, hi, w)))
        .response(0.0)
        .re
}

/// T-5 Remove rectangle: remove the band `lo..hi` only inside the samples `[start, end)`,
/// with raised-cosine crossfades of `fade` samples outside the range. The rest of the signal
/// is unchanged bit-for-bit. Bands as in [`filter_band`] (same panics).
pub fn remove_rect(
    x: &Samples,
    sr: f64,
    (start, end): (usize, usize),
    (lo, hi): (f64, f64),
    fade: usize,
    spec: &BandSpec,
    progress: Progress<'_>,
) -> Result<Samples, Cancelled> {
    let (lo, hi) = (lo.min(hi), lo.max(hi));
    let len = x.len();
    let (start, end) = (start.min(len), end.min(len));
    let (start, end) = (start.min(end), start.max(end));
    let a = start.saturating_sub(fade);
    let b = (end + fade).min(len);
    let w = spec.transition(sr);
    let weight = |n: usize| -> f64 {
        let d = if n < start {
            start - n
        } else if n >= end {
            n + 1 - end
        } else {
            return 1.0;
        };
        if d > fade {
            0.0
        } else {
            0.5 * (1.0 + (PI * d as f64 / (fade + 1) as f64).cos())
        }
    };
    Ok(match x {
        Samples::Real(v) => {
            assert_real_band(lo, hi, sr);
            let h = spec.design(sr, |f| band_gain(f.abs(), lo, hi, w));
            let mut out = v.to_vec();
            h.process(
                Input::Real(v),
                &mut out[a..b],
                a,
                &|n0, y, dst: &mut [f32]| {
                    for (j, (o, z)) in dst.iter_mut().zip(y).enumerate() {
                        *o = (f64::from(*o) - weight(n0 + j) * z.re) as f32;
                    }
                },
                progress,
            )?;
            out.into()
        }
        Samples::Complex(v) => {
            let h = spec.design(sr, |f| band_gain_circular(f, lo, hi, w, sr));
            let mut out = v.to_vec();
            h.process(
                Input::Complex(v),
                &mut out[a..b],
                a,
                &|n0, y, dst: &mut [Complex32]| {
                    for (j, (o, z)) in dst.iter_mut().zip(y).enumerate() {
                        *o = to_c32(c64(*o) - z * weight(n0 + j));
                    }
                },
                progress,
            )?;
            out.into()
        }
    })
}

/// The general band mapping behind T-15/T-16/T-17/T-20: select the band `mask` (gain as a
/// function of Hz), optionally mirror it (`conj`: f → −f), shift by `shift_hz`, and add the
/// rest of the signal (outside the mask) back when `keep_rest`.
///
/// Output frequency of an input component at `f`: `(conj ? −f : f) + shift_hz`.
#[allow(clippy::too_many_arguments)]
fn spectral_map(
    x: &Samples,
    sr: f64,
    mask: &(dyn Fn(f64) -> f64 + Sync),
    all_pass: bool,
    conj: bool,
    shift_hz: f64,
    keep_rest: bool,
    spec: &BandSpec,
    progress: Progress<'_>,
) -> Result<Samples, Cancelled> {
    let map = |z: C64, n: usize| -> C64 {
        let z = if conj { z.conj() } else { z };
        if shift_hz == 0.0 {
            z
        } else {
            z * phasor(n, shift_hz, sr)
        }
    };
    match x {
        Samples::Real(v) => {
            // Analytic band filter: 2·mask on positive frequencies whose image stays inside
            // (0, sr/2), 0 elsewhere.
            let half = sr / 2.0;
            let h = spec.design(sr, |f| {
                let fo = if conj { -f } else { f } + shift_hz;
                if f > 0.0 && fo > 0.0 && fo < half {
                    2.0 * mask(f)
                } else {
                    0.0
                }
            });
            let mut out = vec![0.0f32; v.len()];
            h.process(
                Input::Real(v),
                &mut out,
                0,
                &|n0, y, dst: &mut [f32]| {
                    for (j, (o, z)) in dst.iter_mut().zip(y).enumerate() {
                        let n = n0 + j;
                        let mut r = map(*z, n).re;
                        if keep_rest {
                            r += f64::from(v[n]) - z.re;
                        }
                        *o = r as f32;
                    }
                },
                progress,
            )?;
            Ok(out.into())
        }
        Samples::Complex(v) => {
            let mut out = vec![Complex32::new(0.0, 0.0); v.len()];
            if all_pass {
                pointwise(&mut out, progress, |n| map(c64(v[n]), n))?;
                return Ok(out.into());
            }
            let h = spec.design(sr, mask);
            h.process(
                Input::Complex(v),
                &mut out,
                0,
                &|n0, y, dst: &mut [Complex32]| {
                    for (j, (o, z)) in dst.iter_mut().zip(y).enumerate() {
                        let n = n0 + j;
                        let mut r = map(*z, n);
                        if keep_rest {
                            r += c64(v[n]) - z;
                        }
                        *o = to_c32(r);
                    }
                },
                progress,
            )?;
            Ok(out.into())
        }
    }
}

/// Fill `out[n] = f(n)` in parallel with progress.
fn pointwise(
    out: &mut [Complex32],
    progress: Progress<'_>,
    f: impl Fn(usize) -> C64 + Sync,
) -> Result<(), Cancelled> {
    const CHUNK: usize = 1 << 16;
    let t = Tracker::new(progress, out.len());
    out.par_chunks_mut(CHUNK)
        .enumerate()
        .try_for_each(|(c, dst)| {
            t.check()?;
            for (j, o) in dst.iter_mut().enumerate() {
                *o = to_c32(f(c * CHUNK + j));
            }
            t.add(dst.len())
        })
}

/// T-20 Shift spectrum by `hz` (fractional, may be negative).
///
/// Complex: exact `x·e^{j2π·hz·n/sr}` (no filtering). Real: via the analytic signal; content
/// that would cross 0 Hz or sr/2 is removed (see the module docs).
pub fn shift(
    x: &Samples,
    sr: f64,
    hz: f64,
    spec: &BandSpec,
    progress: Progress<'_>,
) -> Result<Samples, Cancelled> {
    spectral_map(x, sr, &|_| 1.0, true, false, hz, false, spec, progress)
}

/// Shift (Hz) that T-15 (`inverted = false`) / T-16 (`inverted = true`) applies to the band
/// `lo..hi` with `guard`: output frequency is `f + shift` (direct) or `shift − f` (inverted).
pub fn translate_shift(lo: f64, hi: f64, guard: f64, inverted: bool) -> f64 {
    if inverted { hi + guard } else { guard - lo }
}

/// Default guard of T-15/T-16 for the band `lo..hi`: 5 % of the bandwidth.
pub fn default_guard(lo: f64, hi: f64) -> f64 {
    (hi - lo).abs() * DEFAULT_GUARD_FRACTION
}

/// T-15 (`inverted = false`): move the H band `lo..hi` down so that its lower edge lands at
/// `guard` Hz (no inversion: `f → f − lo + guard`). T-16 (`inverted = true`): mirror it so
/// that its upper edge lands at `guard` (`f → hi + guard − f`). Everything outside the band is
/// removed. Real input gives real output (classical SSB down-conversion); complex gives
/// complex. Bands as in [`filter_band`] (same panics).
pub fn translate_down(
    x: &Samples,
    sr: f64,
    (lo, hi): (f64, f64),
    guard: f64,
    inverted: bool,
    spec: &BandSpec,
    progress: Progress<'_>,
) -> Result<Samples, Cancelled> {
    let (lo, hi) = (lo.min(hi), lo.max(hi));
    let w = spec.transition(sr);
    let s = translate_shift(lo, hi, guard, inverted);
    let complex = matches!(x, Samples::Complex(_));
    if !complex {
        assert_real_band(lo, hi, sr);
    }
    spectral_map(
        x,
        sr,
        &|f| {
            if complex {
                band_gain_circular(f, lo, hi, w, sr)
            } else {
                band_gain(f, lo, hi, w)
            }
        },
        false,
        inverted,
        s,
        false,
        spec,
        progress,
    )
}

/// T-17 Spectrum inversion. With a band (H markers): mirror the content of `lo..hi` inside the
/// band (`f → lo + hi − f`), keep the rest. Without: whole-spectrum fast path — real signals
/// are multiplied by `(−1)^n` (`f → sr/2 − f`), complex signals conjugated (`f → −f`).
///
/// In-band: the mirrored part is the band with raised-cosine edges *inside* it, of width
/// `w = min(transition, B/4)`, and the FIR is designed for that `w` (so narrow bands get a
/// longer filter). Content farther than `w` from the band edges is mirrored exactly. Bands
/// narrower than [`min_invert_band`] cannot be resolved within [`fir::MAX_TAPS`]: the edges
/// are then smeared over the whole band (`sa_analysis::Operation::check` rejects them).
pub fn invert(
    x: &Samples,
    sr: f64,
    band: Option<(f64, f64)>,
    spec: &BandSpec,
    progress: Progress<'_>,
) -> Result<Samples, Cancelled> {
    let Some((lo, hi)) = band else {
        return Ok(match x {
            Samples::Real(v) => v
                .par_iter()
                .enumerate()
                .map(|(n, &s)| if n % 2 == 0 { s } else { -s })
                .collect::<Vec<f32>>()
                .into(),
            Samples::Complex(v) => v
                .par_iter()
                .map(|c| c.conj())
                .collect::<Vec<Complex32>>()
                .into(),
        });
    };
    let (lo, hi) = (lo.min(hi), lo.max(hi));
    // Inside the band only (the mirrored edge transitions would overlap the band edges
    // otherwise): the mask is the band with raised-cosine edges *inside*.
    if matches!(x, Samples::Real(_)) {
        assert_real_band(lo, hi, sr);
    }
    let w = spec.transition(sr).min((hi - lo) / 4.0);
    let local = BandSpec {
        transition_hz: Some(w),
        ..*spec
    };
    let mask = move |f: f64| {
        if f < lo || f > hi {
            0.0
        } else {
            band_gain(f, lo + w, hi - w, w)
        }
    };
    spectral_map(x, sr, &mask, false, true, lo + hi, true, &local, progress)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// DC gain of Filter / Remove band: 1 when the kept band starts at (or within the flat
    /// part of the mask just above) 0 Hz, 0 when 0 Hz is well outside it.
    #[test]
    fn real_dc_gain_of_bands() {
        let spec = BandSpec::default();
        let sr = 8000.0;
        let w = spec.transition(sr);
        let g = |lo: f64, keep: bool| real_dc_gain(sr, (lo, 400.0), keep, &spec);
        assert!((g(0.0, true) - 1.0).abs() < 1e-3, "{}", g(0.0, true));
        assert!(
            (g(0.05 * w, true) - 1.0).abs() < 1e-3,
            "{}",
            g(0.05 * w, true)
        );
        assert!(g(2.0 * w, true).abs() < 1e-3, "{}", g(2.0 * w, true));
        // Remove band: the complement.
        assert!((g(2.0 * w, false) - 1.0).abs() < 1e-3);
        assert!(g(0.0, false).abs() < 1e-3);
    }
    use crate::progress::no_progress;

    #[test]
    fn band_gain_shape() {
        assert_eq!(band_gain(150.0, 100.0, 200.0, 10.0), 1.0);
        assert_eq!(band_gain(200.0, 100.0, 200.0, 10.0), 1.0);
        assert_eq!(band_gain(202.5, 100.0, 200.0, 10.0), 1.0);
        assert!((band_gain(205.0, 100.0, 200.0, 10.0) - 0.5).abs() < 1e-12);
        assert!((band_gain(95.0, 100.0, 200.0, 10.0) - 0.5).abs() < 1e-12);
        assert_eq!(band_gain(207.5, 100.0, 200.0, 10.0), 0.0);
        assert_eq!(band_gain(50.0, 100.0, 200.0, 10.0), 0.0);
    }

    #[test]
    fn circular_gain_wraps_at_half_sr() {
        // Band 3000..4000 at 8 kHz continues at −4000.
        assert_eq!(
            band_gain_circular(-3999.0, 3000.0, 4000.0, 10.0, 8000.0),
            1.0
        );
        assert!((band_gain_circular(-3995.0, 3000.0, 4000.0, 10.0, 8000.0) - 0.5).abs() < 1e-12);
        assert_eq!(band_gain_circular(0.0, 3000.0, 4000.0, 10.0, 8000.0), 0.0);
        let m = min_invert_band(8000.0, &BandSpec::default());
        assert!(m > 4.0 && m < 20.0, "{m}");
    }

    #[test]
    #[should_panic(expected = "real signal")]
    fn negative_real_band_is_rejected() {
        let x: Samples = vec![0.0f32; 16].into();
        let _ = filter_band(
            &x,
            8000.0,
            (-100.0, 100.0),
            true,
            &BandSpec::default(),
            &no_progress,
        );
    }

    #[test]
    fn spec_defaults() {
        let s = BandSpec::default();
        assert_eq!(s.transition(8000.0), 8000.0 / 1024.0);
        assert_eq!(s.taps(8000.0) % 2, 1);
        // Tiny transitions are widened to fit MAX_TAPS.
        let s = BandSpec {
            transition_hz: Some(1e-6),
            ..Default::default()
        };
        assert!(s.taps(8000.0) <= fir::MAX_TAPS);
    }

    #[test]
    fn phasor_from_index() {
        let p = phasor(3, 1000.0, 8000.0);
        assert!((p - C64::from_polar(1.0, TAU * 3.0 / 8.0)).norm() < 1e-12);
    }

    #[test]
    fn invert_whole_real_and_complex() {
        let x: Samples = vec![1.0f32, 2.0, 3.0, 4.0].into();
        let y = invert(&x, 8.0, None, &BandSpec::default(), &no_progress).unwrap();
        assert_eq!(y.as_real().unwrap(), &[1.0, -2.0, 3.0, -4.0]);
        let x: Samples = vec![Complex32::new(1.0, 2.0)].into();
        let y = invert(&x, 8.0, None, &BandSpec::default(), &no_progress).unwrap();
        assert_eq!(y.as_complex().unwrap(), &[Complex32::new(1.0, -2.0)]);
    }
}
