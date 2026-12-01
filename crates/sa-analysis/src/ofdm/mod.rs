//! OFDM analysis (M6, REQUIREMENTS §10: O-1…O-36).
//!
//! Terms (SA): **LU** useful symbol length (samples; the IFFT size at the formation rate Fd),
//! **LG** guard interval / cyclic prefix (CP), **LS = LU + LG**, **K = LG/LU**,
//! **Shift = Fd/LU** (subcarrier spacing), **Br = Fd/LS** (OFDM symbol rate). At the analysis
//! rate SR ≠ Fd the lengths are fractional; the analysis then works with the nearest
//! integers (Find CT) or fractional values (ADP), and the K calculator gives the Fd at which
//! they become exact integers (resample, then repeat).
//!
//! All functions work on the **analytic signal** of the V × H selection ([`prepare`]): for a
//! real record the one-sided band filter of [`sa_dsp::detect::analytic`]; the CP correlation
//! `p[n] = z[n]·z*[n+LU]` is then complex, its magnitude is independent of the position of the
//! channels relative to the FFT grid (the "polarity" of SA's real-valued triangle) and its
//! phase gives the fractional frequency offset.
//!
//! * [`ct`]: Find CT — the 2-D (LS, LU) search for the correlation ("magic") triangle, the
//!   ranked results list, the triangle map, stepping and stability (O-1…O-6).
//! * [`adp`]: ADP for OFDM — exact Br, fractional LU, frequency offset, channel count (O-10,
//!   O-11).
//! * [`kcalc`]: Calculator K — List of K, the Magic K reference table, the Shift/Br/K
//!   calculator, Fd = LS·Br (O-20…O-23).
//! * [`channels`]: channel analysis — per-symbol FFT, channel spectrum, constellations
//!   absolute / relative with Each / Start+, virtual shift, sync to pilot, pilot detection,
//!   modulation identification, model A/B/C, channels × symbols matrix (O-30…O-36).
//! * [`pseudo`]: pseudo-OFDM without CP (MT-63-like): spacing, Br, channel count (O-35).

pub mod adp;
pub mod channels;
pub mod ct;
pub mod kcalc;
pub mod pseudo;

use sa_core::{Complex32, Samples, Selection, Signal};
use sa_dsp::fir::C64;
use sa_dsp::progress::Progress;

use crate::OpError;

pub use adp::{OfdmAdpParams, OfdmAdpResult, OfdmReliability, ofdm_adp};
pub use channels::{ChannelAnalysis, ChannelParams, analyze_channels};
pub use ct::{CtCandidate, CtParams, CtResult, TriangleMap, find_ct, triangle_map};
pub use kcalc::{KEntry, KList, KListParams, MAGIC_K, MagicK, k_list};
pub use pseudo::{PseudoOfdmResult, pseudo_ofdm};

/// Longest OFDM symbol LS supported by Find CT, samples (O-2).
pub const MAX_LS: usize = 32000;
/// Default number of symbols summed by Find CT (O-2); fewer is flagged.
pub const DEFAULT_SYMBOLS: usize = 40;

/// The analytic signal of a V × H selection.
#[derive(Debug, Clone)]
pub struct Prepared {
    /// Analytic (complex) samples of the V fragment.
    pub z: Vec<Complex32>,
    /// Sample rate, Hz.
    pub sr: f64,
    /// Index of `z[0]` in the document.
    pub start: usize,
    /// H band used (Hz), if any.
    pub band: Option<(f64, f64)>,
    /// The document is real-valued (channel bins are then positive frequencies).
    pub real: bool,
}

/// Analytic signal of the V × H selection of `sig` (whole record / band if unset).
pub fn prepare(sig: &Signal, sel: &Selection, progress: Progress<'_>) -> Result<Prepared, OpError> {
    let sr = sig.info.sample_rate;
    if !(sr.is_finite() && sr > 0.0) {
        return Err(OpError::Invalid(
            "the signal has no valid sample rate".into(),
        ));
    }
    let (a, b) = crate::measure::selection_range(sig, sel);
    let band = crate::measure::selection_band(sig, sel).map_err(OpError::Invalid)?;
    let x: Samples = match &sig.samples {
        Samples::Real(v) => v[a..b].to_vec().into(),
        Samples::Complex(v) => v[a..b].to_vec().into(),
    };
    let z = sa_dsp::detect::analytic(&x, sr, band, None, progress)?;
    Ok(Prepared {
        z,
        sr,
        start: a,
        band,
        real: matches!(sig.samples, Samples::Real(_)),
    })
}

#[inline]
pub(crate) fn c64(v: Complex32) -> C64 {
    C64::new(f64::from(v.re), f64::from(v.im))
}

/// CP correlation product `z[n]·z*[n+lu]`.
#[inline]
pub(crate) fn cp(z: &[Complex32], n: usize, lu: usize) -> C64 {
    c64(z[n]) * c64(z[n + lu]).conj()
}

/// Counts finished work units from many threads and forwards the (monotonic) fraction to a
/// progress callback; remembers a cancellation request for all threads.
pub(crate) struct Tracker<'a> {
    p: Progress<'a>,
    a: f32,
    b: f32,
    total: usize,
    done: std::sync::atomic::AtomicUsize,
    stop: std::sync::atomic::AtomicBool,
    last: std::sync::Mutex<f32>,
}

impl<'a> Tracker<'a> {
    /// Tracker of `total` units reported on `[a, b]` of the whole operation.
    pub(crate) fn new(p: Progress<'a>, total: usize, a: f32, b: f32) -> Self {
        Tracker {
            p,
            a,
            b,
            total: total.max(1),
            done: Default::default(),
            stop: Default::default(),
            last: std::sync::Mutex::new(f32::NEG_INFINITY),
        }
    }

    /// `Err(Cancelled)` once cancellation was requested.
    pub(crate) fn check(&self) -> Result<(), sa_dsp::Cancelled> {
        if self.stop.load(std::sync::atomic::Ordering::Relaxed) {
            Err(sa_dsp::Cancelled)
        } else {
            Ok(())
        }
    }

    /// Record `n` finished units.
    pub(crate) fn add(&self, n: usize) -> Result<(), sa_dsp::Cancelled> {
        use std::sync::atomic::Ordering;
        self.check()?;
        let d = self.done.fetch_add(n, Ordering::Relaxed) + n;
        let f = (d.min(self.total) as f32 / self.total as f32).clamp(0.0, 1.0);
        let mut last = self.last.lock().unwrap_or_else(|e| e.into_inner());
        if f <= *last {
            return self.check();
        }
        *last = f;
        if (self.p)(self.a + (self.b - self.a) * f).is_break() {
            self.stop.store(true, Ordering::Relaxed);
            return Err(sa_dsp::Cancelled);
        }
        Ok(())
    }
}

/// Half length of the interpolation kernel of [`interp`].
const INTERP_HALF: isize = 32;

/// Phases per sample of the interpolation table.
const INTERP_PHASES: usize = 256;

/// Kaiser-windowed sinc (β = 8, 64 taps) tabulated at `INTERP_PHASES + 1` fractional
/// positions: row `k` holds the taps for `fr = k/INTERP_PHASES`, tap `j` multiplies
/// `z[floor(t) − INTERP_HALF + 1 + j]`.
fn interp_table() -> &'static [Vec<f64>] {
    static TABLE: std::sync::OnceLock<Vec<Vec<f64>>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let beta = 8.0;
        let i0b = sa_dsp::bessel_i0(beta);
        let taps = (2 * INTERP_HALF) as usize;
        (0..=INTERP_PHASES)
            .map(|k| {
                let fr = k as f64 / INTERP_PHASES as f64;
                (0..taps)
                    .map(|j| {
                        let x = (j as isize - INTERP_HALF + 1) as f64 - fr;
                        let r = x / (INTERP_HALF as f64 + 0.5);
                        if r.abs() >= 1.0 {
                            0.0
                        } else {
                            sa_dsp::bessel_i0(beta * (1.0 - r * r).sqrt()) / i0b
                                * sa_dsp::fir::sinc(x)
                        }
                    })
                    .collect()
            })
            .collect()
    })
}

/// Band-limited value of `z` at the fractional position `t` (Kaiser-windowed sinc, 64 taps,
/// β = 8; zero outside the signal), from a polyphase table with 256 phases per sample and
/// linear interpolation between phases (error below the kernel's own ≈ −70 dB for content
/// within ±0.45·sr).
pub(crate) fn interp(z: &[Complex32], t: f64) -> C64 {
    let i0 = t.floor() as isize;
    let pos = (t - i0 as f64) * INTERP_PHASES as f64;
    let k = (pos.floor() as usize).min(INTERP_PHASES - 1);
    let u = pos - k as f64;
    let table = interp_table();
    let (r0, r1) = (&table[k], &table[k + 1]);
    let n = z.len() as isize;
    let first = i0 - INTERP_HALF + 1;
    let mut acc = C64::new(0.0, 0.0);
    for (j, (w0, w1)) in r0.iter().zip(r1).enumerate() {
        let i = first + j as isize;
        if i < 0 || i >= n {
            continue;
        }
        acc += c64(z[i as usize]) * (w0 + (w1 - w0) * u);
    }
    acc
}

/// Wrap `x` into `(−p/2, p/2]`.
#[inline]
pub(crate) fn wrap(x: f64, p: f64) -> f64 {
    let r = x.rem_euclid(p);
    if r > p / 2.0 { r - p } else { r }
}

/// Reduced fraction `num/den`.
pub fn reduce(num: u64, den: u64) -> (u64, u64) {
    fn gcd(a: u64, b: u64) -> u64 {
        if b == 0 { a } else { gcd(b, a % b) }
    }
    let g = gcd(num, den).max(1);
    (num / g, den / g)
}

#[cfg(test)]
pub(crate) mod test_util {
    use sa_core::{Complex32, Samples};

    /// Complex samples of a generated signal (real → analytic is done by the caller).
    pub fn complex(s: &Samples) -> Vec<Complex32> {
        match s {
            Samples::Complex(v) => v.to_vec(),
            Samples::Real(_) => panic!("complex expected"),
        }
    }

    /// Analytic signal of a generated signal.
    pub fn analytic(s: &Samples, sr: f64) -> Vec<Complex32> {
        sa_dsp::detect::analytic(s, sr, None, None, &sa_dsp::no_progress).unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tabulated interpolator matches the direct evaluation of the kernel.
    #[test]
    fn interp_table_matches_direct() {
        let z: Vec<Complex32> = (0..400)
            .map(|i| {
                let ph = 0.37 * i as f32;
                Complex32::new(ph.cos(), ph.sin())
            })
            .collect();
        for t in [100.0, 100.25, 150.123_456, 200.999] {
            let got = interp(&z, t);
            let want = C64::from_polar(1.0, 0.37 * t);
            assert!((got - want).norm() < 2e-3, "{t}: {got} vs {want}");
        }
    }

    #[test]
    fn helpers() {
        assert_eq!(reduce(43, 172), (1, 4));
        assert_eq!(reduce(34, 128), (17, 64));
        assert_eq!(reduce(0, 5), (0, 1));
        assert!((wrap(7.0, 10.0) + 3.0).abs() < 1e-12);
        assert!((wrap(-6.0, 10.0) - 4.0).abs() < 1e-12);
        let s = Signal::new(
            sa_gen::ofdm(&sa_gen::OfdmParams::test2().with_duration(1.0)),
            6400.0,
            "t",
        );
        let p = prepare(
            &s,
            &Selection::default().with_time(100, 3300),
            &sa_dsp::no_progress,
        )
        .unwrap();
        assert_eq!((p.start, p.z.len(), p.real), (100, 3200, true));
    }
}
