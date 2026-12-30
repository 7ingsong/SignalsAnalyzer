//! SA's sonogram level scale (SA 6.2.6.7, GitHub issue #4).
//!
//! SA computes every column as the FFT of a block of `N` samples **on the 16-bit integer
//! scale**, windowed, without normalization by the window, and shows each bin at
//!
//! ```text
//! v = 20·log10(|X| / N + 1)   [dB]
//! ```
//!
//! So 0 dB is digital silence and the 16-bit full scale is ≈ 96 dB; anything below one
//! 16-bit step per bin is compressed towards 0 dB. A full-scale tone on a bin centre reads
//! `20·log10(32768·Σw/(2N) + 1)`: ≈ 75 dB with Kaiser 8 in SA (77.1 dB with our Kaiser
//! β = 8), 84.3 dB with a rectangular window.
//!
//! The STFT engine ([`crate::stft`]) keeps its precise dBFS output (`L`, 0 dBFS = full-scale
//! tone, used by measurements and the cursor readout); the display converts it with
//! [`sa_level`]: since `L = 20·log10(|X_f|/ref)` with `|X_f|` the FFT of the float samples
//! and `ref` the window's tone gain (`Σw/2` real, `Σw` complex),
//! `|X| / N = 32768·|X_f| / N = k·10^(L/20)` with `k = 32768·ref/N` ([`sa_level_k`]).
//! Accuracy: exact up to `f32` rounding (≤ 0.001 dB above 1 dB); the DC and Nyquist bins of
//! a real signal carry our −6.02 dB mirror correction, SA's do not.
//!
//! ALC (SA): `|X|/N` of each column is first scaled so that the column maximum is 2900, i.e.
//! `v = 20·log10(2900·|X|/|X|max + 1)`; [`sa_level_alc`] returns it relative to the peak
//! (`v − 20·log10(2901)`, so the peak reads 0 dB).
//!
//! **PSD scale** (S-10, GitHub #45): the power spectral density in dB/Hz,
//! `PSD = |X_f|²/(fs·Σw²)`, one-sided for real signals (×2 except DC and Nyquist), two-sided
//! for I/Q. It is the same STFT: `PSD_dB = L + c` with the per-parameter constant
//! [`psd_offset_db`] `c = 10·log10(g·ref²/(fs·Σw²))` (`g` = 2 real, 1 complex), plus
//! [`psd_edge_db`] (+3.01 dB) on the DC and Nyquist bins of a real signal, which carry the
//! STFT's −6.02 dB mirror correction but are not doubled (the displays' pictures use the
//! constant alone; the cursor readout adds this correction). White noise of variance σ² reads
//! `10·log10(2σ²/fs)` (real) or `10·log10(σ²/fs)` (I/Q, `σ²` the complex variance) whatever
//! SizeFFT and WinF (exact in expectation; the f32 STFT keeps it within 0.01 dB); a tone's
//! level moves by `−10·log10(ENBW·fs/N)` with them, as a density should. With ALC the
//! display is dB below the column peak (the dBFS ALC: no SA "+1" compression).

use sa_core::SignalKind;

use crate::stft::{FLOOR_DB, StftParams};
use crate::window::Window;

/// 16-bit full scale: float samples are multiplied by this (SA works on 16-bit integers).
pub const FULL_SCALE_16: f64 = 32768.0;
/// SA's ALC: the column maximum of `|X|/N` is scaled to this value.
pub const ALC_PEAK: f64 = 2900.0;

/// The factor `k` of [`sa_level`] for an STFT of `params` on a signal of `kind`:
/// `|X|/N` (16-bit scale) of a bin at `L` dBFS is `k·10^(L/20)`.
pub fn sa_level_k(params: &StftParams, kind: SignalKind) -> f64 {
    let n = params.fft_size.max(1);
    let w = Window::new_symmetric(params.window, n);
    let tone_gain = match kind {
        SignalKind::Real => w.sum() / 2.0,
        SignalKind::Complex => w.sum(),
    };
    FULL_SCALE_16 * tone_gain / n as f64
}

/// The PSD constant of the module docs: `PSD_dB = L + psd_offset_db` (dB/Hz) for a bin at `L`
/// dBFS of an STFT with `params` on a `kind` signal sampled at `sample_rate` Hz (not the DC
/// or Nyquist bin of a real signal: add [`psd_edge_db`] there). Avg (Welch) averages powers,
/// so it does not change the constant.
pub fn psd_offset_db(params: &StftParams, kind: SignalKind, sample_rate: f64) -> f64 {
    let n = params.fft_size.max(1);
    let w = Window::new_symmetric(params.window, n);
    let (tone_gain, g) = match kind {
        SignalKind::Real => (w.sum() / 2.0, 2.0),
        SignalKind::Complex => (w.sum(), 1.0),
    };
    let sum_sq: f64 = w.coeffs.iter().map(|c| c * c).sum();
    let fs = if sample_rate > 0.0 { sample_rate } else { 1.0 };
    10.0 * (g * tone_gain * tone_gain / (fs * sum_sq.max(f64::MIN_POSITIVE))).log10()
}

/// Extra PSD correction (dB) of bin `k`: `10·log10(2)` on the DC and Nyquist bins of a real
/// signal (their −6.02 dB amplitude correction against the missing ×2 of a one-sided density),
/// 0 elsewhere and for I/Q.
pub fn psd_edge_db(params: &StftParams, kind: SignalKind, k: usize) -> f32 {
    if kind == SignalKind::Real && (k == 0 || k == params.fft_size / 2) {
        3.010_3
    } else {
        0.0
    }
}

/// PSD (dB/Hz) of a bin at `db` dBFS with the constant `offset` ([`psd_offset_db`]);
/// digital silence ([`FLOOR_DB`]) stays [`FLOOR_DB`].
#[inline]
pub fn psd_level(db: f32, offset: f32) -> f32 {
    if db.is_nan() || db <= FLOOR_DB {
        FLOOR_DB
    } else {
        db + offset
    }
}

/// SA level (dB, 0 = silence) of a bin at `db` dBFS: `20·log10(k·10^(db/20) + 1)`.
/// Digital silence ([`FLOOR_DB`]) and NaN read 0.
#[inline]
pub fn sa_level(db: f32, k: f32) -> f32 {
    if db.is_nan() || db <= FLOOR_DB {
        return 0.0;
    }
    let a = f64::from(k) * 10f64.powf(f64::from(db) / 20.0);
    (20.0 * (a + 1.0).log10()) as f32
}

/// Inverse of [`sa_level`]: the dBFS level that reads `v` (levels ≤ 0 → [`FLOOR_DB`]).
#[inline]
pub fn dbfs_from_sa_level(v: f32, k: f32) -> f32 {
    if v.is_nan() || v <= 0.0 || k <= 0.0 {
        return FLOOR_DB;
    }
    let a = (10f64.powf(f64::from(v) / 20.0) - 1.0) / f64::from(k);
    if a > 0.0 {
        ((20.0 * a.log10()) as f32).max(FLOOR_DB)
    } else {
        FLOOR_DB
    }
}

/// SA's ALC level of a bin at `db` dBFS in a column whose peak is `peak_db` dBFS, relative to
/// the peak: `20·log10(2900·10^((db − peak)/20) + 1) − 20·log10(2901)` (0 at the peak,
/// ≈ −69.2 dB for silence).
#[inline]
pub fn sa_level_alc(db: f32, peak_db: f32) -> f32 {
    let rel = if db.is_nan() || db <= FLOOR_DB {
        0.0
    } else {
        10f64.powf((f64::from(db) - f64::from(peak_db)) / 20.0)
    };
    (20.0 * (ALC_PEAK * rel + 1.0).log10() - 20.0 * (ALC_PEAK + 1.0).log10()) as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::window::WindowKind;

    fn params(window: WindowKind) -> StftParams {
        StftParams {
            avg: 1,
            fft_size: 1024,
            hop: 1024,
            window,
        }
    }

    /// SA's reference values: a full-scale tone reads ≈ 75 dB with Kaiser 8 (77.1 dB with our
    /// Kaiser β = 8, coherent gain 0.437) and 84.3 dB with no window; 0 dB is silence; the
    /// full 16-bit amplitude of a bin (`|X|/N = 32768`) reads ≈ 90.3 dB.
    #[test]
    fn sa_formula_reference_levels() {
        let k8 = sa_level_k(&params(WindowKind::Kaiser { beta: 8.0 }), SignalKind::Real) as f32;
        let full = sa_level(0.0, k8);
        assert!((74.0..78.0).contains(&full), "Kaiser 8 full scale {full}");
        let kr = sa_level_k(&params(WindowKind::Rectangular), SignalKind::Real) as f32;
        assert!((kr - 16384.0).abs() < 1e-3);
        let full = sa_level(0.0, kr);
        assert!((full - 84.29).abs() < 0.01, "rect full scale {full}");
        assert_eq!(sa_level(FLOOR_DB, kr), 0.0);
        assert_eq!(sa_level(f32::NAN, kr), 0.0);
        // |X|/N = 32768 → 20·log10(32769) ≈ 90.31 dB (the 16-bit range itself is ≈ 96 dB).
        let db = (20.0 * (32768.0f64 / 16384.0).log10()) as f32;
        assert!((sa_level(db, kr) - 90.31).abs() < 0.01);
        // One 16-bit step per bin (|X|/N = 1) reads 20·log10(2) ≈ 6.02 dB; far below → ≈ 0.
        let one = (-20.0 * 16384.0f64.log10()) as f32;
        assert!((sa_level(one, kr) - 6.0206).abs() < 1e-3);
        assert!(sa_level(one - 60.0, kr) < 0.01);
        // Strong levels: 1 dB in dBFS is 1 dB in SA dB.
        assert!((sa_level(-20.0, kr) - (sa_level(-10.0, kr) - 10.0)).abs() < 0.01);
    }

    #[test]
    fn inverse_round_trips() {
        let k = 6000.0f32;
        for db in [-120.0f32, -90.0, -60.0, -20.0, 0.0, 6.0] {
            let v = sa_level(db, k);
            let back = dbfs_from_sa_level(v, k);
            // f32 rounding of v near 0 dB limits the precision of very weak levels.
            let tol = if v > 1.0 { 0.01 } else { 1.0 };
            assert!((back - db).abs() < tol, "{db} → {v} → {back}");
        }
        assert_eq!(dbfs_from_sa_level(0.0, k), FLOOR_DB);
        assert_eq!(dbfs_from_sa_level(-3.0, k), FLOOR_DB);
    }

    #[test]
    fn alc_is_relative_to_the_peak() {
        assert!(sa_level_alc(-30.0, -30.0).abs() < 1e-4);
        let silence = sa_level_alc(FLOOR_DB, -30.0);
        assert!((silence + 69.25).abs() < 0.01, "{silence}");
        // 20 dB below the peak: ≈ −20 dB (2900 is far above the +1).
        assert!((sa_level_alc(-50.0, -30.0) + 20.0).abs() < 0.05);
    }
}
