//! `sa-dsp` — pure signal-processing math for Signals Analyzer, with no UI dependencies.
//!
//! Planned contents (milestones M1–M3): FFT wrappers (rustfft/realfft), window functions
//! (Kaiser, Hann, Hamming, Blackman(-Harris), Flat-top, rectangular), FIR/IIR and RRC filters,
//! fractional-rate polyphase/Farrow resampler (accuracy better than 0.01 Hz), envelope and
//! frequency detectors, FFT-based ACF/CCF.
//!
//! This crate must never depend on UI crates; every algorithm is callable from `sa-cli`.
