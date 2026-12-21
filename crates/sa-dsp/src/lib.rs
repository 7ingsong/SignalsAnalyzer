//! `sa-dsp` — pure signal-processing math for Signals Analyzer, with no UI dependencies.
//!
//! * [`window`]: window functions (WinF) with coherent gain and ENBW.
//! * [`stft`]: the sonogram STFT engine (SizeFFT, Shear, WinF, per-column peak for ALC).
//! * [`level`]: SA's sonogram level scale `20·log10(|X|/N + 1)` (0 dB = silence) and ALC.
//! * [`hres`]: HRes (SA 6.1.2.0), SA's unsharp-mask sharpening along frequency.
//! * [`fir`]: FIR design (Kaiser windowed sinc, frequency sampling) and zero-phase FFT
//!   overlap-save filtering.
//! * [`spectral`]: band filters (T-3, T-4, T-5), frequency shift (T-20), band translation
//!   down without/with inversion (T-15, T-16), spectrum inversion (T-17).
//! * [`resample`]: fractional-ratio resampler (T-19) and I/Q → REAL (T-14, F-5).
//! * [`pointwise`]: limiter (T-13), derivative (T-21), fragment copy (T-18).
//! * [`dc`]: U-1 Remove DC offset (exact mean by a compensated `f64` sum, I and Q apart).
//! * [`measure`]: precise tone frequency/amplitude estimation; C-3 Measurement of Freq with
//!   SNR and uncertainty ([`measure::line`]); quick frequency of a short fragment (W-5).
//! * [`detect`]: analytic signal, T-6 quadrature amplitude detector (envelope), T-7 modified
//!   amplitude detector for the MFSK clock.
//! * [`discriminator`]: T-12 frequency / phase detector (instantaneous frequency in Hz).
//! * [`spectrum`]: averaged (Welch / max-hold) power spectrum with a peak list (SP-1, SP-2).
//! * [`correlate`]: FFT-based ACF (T-10) and normalized CCF (T-22).
//! * [`iir`]: soft zero-phase low-pass "cycles" (W-3) and the DC-block high-pass (W-4).
//! * [`interp`]: cubic Farrow interpolator for symbol-timing recovery (P-13).
//! * [`sinc`]: Kaiser-windowed sinc (Whittaker–Shannon) reconstruction between samples for
//!   zoomed time plots (U-9, display only).
//! * [`involution`]: `z^N` with amplitude normalization for the Harmonics module (H-1).
//! * [`fir::rrc_taps`]: root-raised-cosine matched filter (P-14); [`fir::rrc_filter`]: the
//!   zero-phase RRC filter of the WF window (U-24).
//! * [`peak`]: peak snapping and parabolic sub-sample refinement of ACF / CCF peaks (U-23).
//! * [`progress`]: progress callbacks and cancellation for long operations (G-6).
//!
//! This crate must never depend on UI crates; every algorithm is callable from `sa-cli`.

pub mod correlate;
pub mod dc;
pub mod detect;
pub mod discriminator;
pub mod fir;
pub mod hres;
pub mod iir;
pub mod interp;
pub mod involution;
pub mod level;
pub mod measure;
pub mod peak;
pub mod pointwise;
pub mod progress;
pub mod resample;
pub mod sinc;
pub mod spectral;
pub mod spectrum;
pub mod stft;
pub mod window;

pub use progress::{Progress, no_progress};
pub use stft::{
    AVG_CHOICES, Cancelled, FLOOR_DB, MAX_AVG, MAX_FFT_SIZE, MIN_FFT_SIZE, Spectrogram, Stft,
    StftError, StftParams,
};
pub use window::{Window, WindowKind, bessel_i0};
