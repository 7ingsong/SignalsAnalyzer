//! `sa-dsp` — pure signal-processing math for Signals Analyzer, with no UI dependencies.
//!
//! * [`window`]: window functions (WinF) with coherent gain and ENBW.
//! * [`stft`]: the sonogram STFT engine (SizeFFT, Shear, WinF, per-column peak for ALC).
//!
//! Planned (M2–M3): FIR/IIR and RRC filters, fractional-rate polyphase/Farrow resampler
//! (accuracy better than 0.01 Hz), envelope and frequency detectors, FFT-based ACF/CCF.
//!
//! This crate must never depend on UI crates; every algorithm is callable from `sa-cli`.

pub mod stft;
pub mod window;

pub use stft::{
    Cancelled, FLOOR_DB, MAX_FFT_SIZE, MIN_FFT_SIZE, Spectrogram, Stft, StftError, StftParams,
};
pub use window::{Window, WindowKind, bessel_i0};
