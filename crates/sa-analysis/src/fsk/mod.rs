//! FSK / MFSK analysis (M5).
//!
//! * The phase detector (T-12) is an operation of the registry
//!   ([`crate::ops::OpKind::PhaseDetector`], DSP in [`sa_dsp::discriminator`]): its output is a
//!   real document in Hz (`SignalParams::hz_scale`), low-passed (Gaussian, −6 dB at 1.5·Br, at Br for n-Ary 2) when
//!   Br is known (W-3, [`AUTO_LPF_BR_FACTOR`]).
//! * [`aof`]: approximation by one frequency, histogram mode, tones and spacing (A-1…A-4).
//! * [`input_filter`]: the dem's input filter (LPF / RRC, `▶F` / `↺`, U-26).
//! * [`histogram`]: level histograms and Count freqs (W-8, D-20…D-23).
//! * [`demod`]: FSK-2 and universal MFSK demodulators with auto phase sync, levels display,
//!   bit mapping and the inversion check (D-1…D-4, D-10…D-14).
//! * [`phase_search`]: SA's `A`, the best sampling instant at the entered Br (D-2).
//! * [`shape`]: h / B·T of GMSK, MSK, GFSK (D-31).
//! * [`vmw`]: VMW raster and period alignment (V-1…V-5).
//! * [`bitview`]: bit stream viewer analysis — period and sync word search (D-30).
//! * [`async_decode`]: asynchronous character decoder, ITA-2 / ASCII (D-33).

pub mod aof;
pub mod async_decode;
pub mod bitview;
pub mod demod;
pub mod histogram;
pub mod input_filter;
pub mod phase_search;
pub mod shape;
pub mod vmw;

pub use aof::{AofParams, AofResult, aof};
pub use demod::{
    BitMapping, DemodInput, FskDemodParams, FskDemodResult, MIRROR_AMBIGUOUS_MSG, TimingMode,
    demodulate, demodulate_at,
};
pub use histogram::{CountFreqs, CountFreqsError, Histogram, count_freqs, count_freqs_values};
pub use input_filter::{FilteredInput, InputFilter, filter_input};
pub use shape::{FskShape, fsk_shape};

/// Default LPF cut-off after the phase detector for a known Br (W-3), MFSK: 1.5·Br, Gaussian
/// ([`sa_dsp::discriminator::gaussian_lowpass`], −6 dB at 1.5·Br, no overshoot). SA uses
/// "≈ 0.6·Br"; measured here, 0.6·Br (Butterworth) leaves inter-symbol interference of ≈ ¾ of
/// a level step on MFSK-16 after a 15-level jump, and even a Gaussian at 1.0·Br biases the
/// extreme histogram lines of MFSK-16 by 0.8 % of the step (Count freqs Δf). At 1.5·Br the
/// residual of a jump half a symbol later is < 1e-4 while the noise bandwidth stays small.
/// The cut-off is a parameter (`fc=`, `lpf=off`) and the WF LPF can be applied on top.
pub const AUTO_LPF_BR_FACTOR: f64 = 1.5;

/// Default LPF cut-off factor for FSK-2 (document n-Ary 2). Measured with the
/// integrate-and-dump decisions (FSK-2 h = 1, 250 Bd, H band tones ± Br, BER 1e-2): loss vs
/// non-coherent theory 2.57 dB at 1.5·Br, 2.52 dB at 1.0·Br, 2.54 dB at 0.6·Br — the LPF
/// barely matters; the H band does (tones ± Br/2: 0.81 dB). 1.0·Br is used.
pub const AUTO_LPF_BR_FACTOR_FSK2: f64 = 1.0;

/// Auto-LPF factor for a document's n-Ary (2 → [`AUTO_LPF_BR_FACTOR_FSK2`], otherwise
/// [`AUTO_LPF_BR_FACTOR`]).
pub fn auto_lpf_factor(n_ary: Option<u32>) -> f64 {
    if n_ary == Some(2) {
        AUTO_LPF_BR_FACTOR_FSK2
    } else {
        AUTO_LPF_BR_FACTOR
    }
}

/// Recommended H band for the phase detector of FSK with extreme tones `lo`…`hi` at `br`:
/// the tones ± Br/2 (lowest implementation loss measured; a wider band lets in more noise).
pub fn suggested_band(lo: f64, hi: f64, br: f64) -> (f64, f64) {
    (lo.min(hi) - 0.5 * br, lo.max(hi) + 0.5 * br)
}

/// The phase-detector low-pass `(cut-off Hz, cycles)` recorded in an operation record (for
/// the D-31 model), if the record is a phase detector with LPF.
pub fn recorded_lpf(op: &sa_core::OpRecord) -> Option<(f64, u32)> {
    let p = if op.name == "phase_detector" {
        &op.params
    } else {
        op.params
            .get("meta")?
            .get("op")
            .filter(|o| o["name"] == "phase_detector")?
            .get("params")?
    };
    let fc = p.get("lpf_hz")?.as_f64()?;
    let cycles = p.get("passes").and_then(|v| v.as_u64()).unwrap_or(1) as u32;
    Some((fc, cycles))
}
