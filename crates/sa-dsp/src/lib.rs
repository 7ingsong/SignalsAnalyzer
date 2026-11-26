//! `sa-dsp` — pure signal-processing math for Signals Analyzer, with no UI dependencies.
//!
//! * [`window`]: window functions (WinF) with coherent gain and ENBW.
//! * [`stft`]: the sonogram STFT engine (SizeFFT, Shear, WinF, per-column peak for ALC).
//! * [`fir`]: FIR design (Kaiser windowed sinc, frequency sampling) and zero-phase FFT
//!   overlap-save filtering.
//! * [`spectral`]: band filters (T-3, T-4, T-5), frequency shift (T-20), band translation
//!   down without/with inversion (T-15, T-16), spectrum inversion (T-17).
//! * [`resample`]: fractional-ratio resampler (T-19) and I/Q → REAL (T-14, F-5).
//! * [`pointwise`]: limiter (T-13), derivative (T-21), fragment copy (T-18).
//! * [`measure`]: precise tone frequency/amplitude estimation.
//! * [`progress`]: progress callbacks and cancellation for long operations (G-6).
//!
//! Planned (M3): envelope and frequency detectors, FFT-based ACF/CCF, RRC filters.
//!
//! This crate must never depend on UI crates; every algorithm is callable from `sa-cli`.

pub mod fir;
pub mod measure;
pub mod pointwise;
pub mod progress;
pub mod resample;
pub mod spectral;
pub mod stft;
pub mod window;

pub use progress::{Progress, no_progress};
pub use stft::{
    Cancelled, FLOOR_DB, MAX_FFT_SIZE, MIN_FFT_SIZE, Spectrogram, Stft, StftError, StftParams,
};
pub use window::{Window, WindowKind, bessel_i0};
