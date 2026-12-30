//! Input filter of the FSK-2 / MFSK demodulator (U-26, SA 6.2.1.4, spec §5.4): the `RRC`
//! check box + cut-off combo + α of the dem's top bar, run by `▶F` on the dem's input (the
//! phase-detector output it was opened with); `↺` returns to the unfiltered input.
//!
//! * **LPF** (RRC unchecked): the WF's zero-phase Butterworth low-pass (W-3,
//!   [`sa_dsp::iir::lowpass_cycles_with`], one pass) with the combo value as cut-off,
//!   1 Hz … 0.49·Fd (the IIR's limit, [`sa_dsp::iir::MAX_FC_RATIO`]; SA: "to Fd/2").
//! * **RRC** (checked): the WF's zero-phase root-raised-cosine matched filter (U-24,
//!   [`sa_dsp::fir::rrc_filter`]) with the combo value as Br (5 Hz … 0.6·Fd, the dem's own
//!   Br limit [`super::demod::MAX_BR_RATIO`]; SA: Fd/2; a Br for which
//!   16 symbols do not fit in 65 537 taps is refused, [`sa_dsp::fir::rrc_fits`]) and roll-off
//!   α 0.05 … 1 (default 0.5).
//!
//! Both are zero-phase with DC gain 1: no time shift (the decision instants, the manual phase
//! and the V fragment keep their meaning) and the Hz scale of a phase-detector output is
//! kept. Only the dem's V fragment plus a margin (the RRC's half length, or 10 time constants
//! of the LPF) is filtered and kept ([`FilteredInput`]: the crop and its offset in the record;
//! the dem runs on it with [`super::demodulate_at`]), so a long record costs neither a
//! whole-record filter nor a full-length copy; inside the fragment the result equals the
//! filter of the whole record (the edge transients of the crop are beyond the margin's decay:
//! < 1e-6 relative for the LPF, exactly equal for the FIR RRC).

use sa_core::{Samples, Selection, Signal};
use sa_dsp::progress::Progress;
use serde::{Deserialize, Serialize};

use crate::ops::OpError;

/// Lowest Br of the RRC input filter (SA: "The RRC cutoff is 5 Hz…Fd/2").
pub const RRC_MIN_BR: f64 = 5.0;
/// Lowest LPF cut-off of the input filter (SA 6.2.5.3: "from 1 to Fd/2").
pub const LPF_MIN_HZ: f64 = 1.0;
/// Default RRC roll-off α (SA 6.2.1.4).
pub const DEFAULT_ALPHA: f64 = 0.5;
/// Margin of the LPF crop in time constants `1/fc` (the 2nd-order Butterworth's envelope
/// decays as `e^{−4.4·fc·t}`: 10/fc → e^{−44}).
const LPF_MARGIN_PERIODS: f64 = 10.0;

/// The filtered dem input: the filtered V fragment plus margin (`signal`, the record's sample
/// rate and metadata) starting at sample `offset` of the record.
#[derive(Debug, Clone)]
pub struct FilteredInput {
    /// The filtered crop.
    pub signal: Signal,
    /// Index of the crop's first sample in the record.
    pub offset: usize,
}

/// The input filter of the dem.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum InputFilter {
    /// Zero-phase Butterworth low-pass at `cutoff` Hz (RRC unchecked).
    Lpf {
        /// Cut-off, Hz.
        cutoff: f64,
    },
    /// Zero-phase RRC matched filter for `br` with roll-off `alpha` (RRC checked).
    Rrc {
        /// Symbol rate, Bd.
        br: f64,
        /// Roll-off 0.05…1.
        alpha: f64,
    },
}

impl InputFilter {
    /// The filter of the dem's group: `rrc` = the check box, `value` = the combo (cut-off or
    /// Br), `alpha` = the RRC roll-off.
    pub fn from_controls(rrc: bool, value: f64, alpha: f64) -> InputFilter {
        if rrc {
            InputFilter::Rrc { br: value, alpha }
        } else {
            InputFilter::Lpf { cutoff: value }
        }
    }

    /// Check the filter for sample rate `sr`; the error is the user-facing message.
    pub fn check(&self, sr: f64) -> Result<(), String> {
        if !(sr.is_finite() && sr > 0.0) {
            return Err("the signal has no valid sample rate".into());
        }
        match *self {
            InputFilter::Lpf { cutoff } => {
                let hi = lpf_max(sr);
                if !(cutoff.is_finite() && (LPF_MIN_HZ..=hi).contains(&cutoff)) {
                    return Err(format!(
                        "LPF cut-off must be {LPF_MIN_HZ} Hz … 0.49·Fd ({hi:.2} Hz)"
                    ));
                }
            }
            InputFilter::Rrc { br, alpha } => {
                let hi = rrc_max_br(sr);
                if !(br.is_finite() && (RRC_MIN_BR..=hi).contains(&br)) {
                    return Err(format!(
                        "RRC Br must be {RRC_MIN_BR} Hz … 0.6·Fd ({hi:.2} Hz)"
                    ));
                }
                crate::ops::rrc_rate_ok(sr, br)?;
                if !(alpha.is_finite() && (0.05..=1.0).contains(&alpha)) {
                    return Err("the RRC roll-off α must be 0.05…1".into());
                }
            }
        }
        Ok(())
    }

    /// Text of the dem's panel, e.g. `RRC Br 75.00, α 0.50` / `LPF 1200.00 Hz`.
    pub fn label(&self) -> String {
        match *self {
            InputFilter::Lpf { cutoff } => format!("LPF {cutoff:.2} Hz"),
            InputFilter::Rrc { br, alpha } => format!("RRC Br {br:.2}, α {alpha:.2}"),
        }
    }

    /// Samples on each side of the fragment filtered along with it (see the module doc).
    pub fn margin(&self, sr: f64) -> usize {
        match *self {
            InputFilter::Lpf { cutoff } => {
                (LPF_MARGIN_PERIODS * sr / cutoff.max(LPF_MIN_HZ)).ceil() as usize
            }
            InputFilter::Rrc { br, alpha } => {
                sa_dsp::fir::rrc_filter_len(sr / br.max(RRC_MIN_BR), alpha) / 2 + 1
            }
        }
    }
}

/// Highest LPF cut-off of the input filter at sample rate `sr`: 0.49·sr, where the IIR clamps
/// ([`sa_dsp::iir::MAX_FC_RATIO`]), so the label is the cut-off actually used.
pub fn lpf_max(sr: f64) -> f64 {
    sa_dsp::iir::MAX_FC_RATIO * sr
}

/// Highest Br of the RRC input filter at sample rate `sr`: the dem's own limit, 0.6·sr
/// ([`super::demod::MAX_BR_RATIO`]), so a dem Br just above Fd/2 (≈ 2 samples per symbol)
/// can have its matched filter.
pub fn rrc_max_br(sr: f64) -> f64 {
    super::demod::MAX_BR_RATIO * sr
}

/// Filter the dem's input `signal` (a real discriminator output) with `f` over the V fragment
/// of `sel` (the whole record without one) plus [`InputFilter::margin`]; returns that
/// filtered crop and its offset (no full-length copy). Cancellable through `progress`.
pub fn filter_input(
    signal: &Signal,
    sel: &Selection,
    f: &InputFilter,
    progress: Progress<'_>,
) -> Result<FilteredInput, OpError> {
    let sr = signal.info.sample_rate;
    f.check(sr).map_err(OpError::Invalid)?;
    let x: &[f32] = match &signal.samples {
        Samples::Real(v) => v,
        Samples::Complex(_) => {
            return Err(OpError::Invalid(
                "the input filter needs a real signal (the phase detector output)".into(),
            ));
        }
    };
    let len = x.len();
    let (a, b) = sel.time_clamped(len).unwrap_or((0, len));
    let m = f.margin(sr);
    let (ca, cb) = (a.saturating_sub(m), b.saturating_add(m).min(len));
    let crop = Samples::Real(std::sync::Arc::from(&x[ca..cb]));
    let y = match *f {
        InputFilter::Lpf { cutoff } => {
            sa_dsp::iir::lowpass_cycles_with(&crop, sr, cutoff, 1, progress)?
        }
        InputFilter::Rrc { br, alpha } => sa_dsp::fir::rrc_filter(&crop, sr, br, alpha, progress)?,
    };
    let mut info = signal.info.clone();
    info.len = cb - ca;
    Ok(FilteredInput {
        signal: Signal { samples: y, info },
        offset: ca,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noisy_fsk(sr: f64, br: f64, n: usize, seed: u64) -> Signal {
        // Levels ±100 Hz with white noise of 60 Hz RMS (a noisy discriminator output).
        let mut rng = seed;
        let mut next = || {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (rng >> 33) as f64 / (1u64 << 31) as f64
        };
        let sps = sr / br;
        let mut sym = 1.0;
        let noise = sa_gen::white_noise(n, 60.0, false, seed);
        let Samples::Real(w) = noise else { panic!() };
        let v: Vec<f32> = (0..n)
            .map(|i| {
                if (i as f64 % sps) < 1.0 {
                    sym = if next() < 0.5 { -100.0 } else { 100.0 };
                }
                sym as f32 + w[i]
            })
            .collect();
        Signal::new(v.into(), sr, "t")
    }

    #[test]
    fn check_ranges_and_messages() {
        let sr = 8000.0;
        assert!(InputFilter::Lpf { cutoff: 1.0 }.check(sr).is_ok());
        assert!(InputFilter::Lpf { cutoff: 0.5 }.check(sr).is_err());
        assert!(InputFilter::Lpf { cutoff: 4000.0 }.check(sr).is_err());
        // The IIR clamps at 0.49·SR: 3920 Hz at 8 kHz is the top, 3990 is refused (it would be
        // labelled 3990 but filter at 3920).
        assert!(InputFilter::Lpf { cutoff: 3920.0 }.check(sr).is_ok());
        let e = InputFilter::Lpf { cutoff: 3990.0 }.check(sr).unwrap_err();
        assert_eq!(e, "LPF cut-off must be 1 Hz … 0.49·Fd (3920.00 Hz)");
        assert!(
            InputFilter::Rrc {
                br: 75.0,
                alpha: 0.5
            }
            .check(sr)
            .is_ok()
        );
        assert!(
            InputFilter::Rrc {
                br: 4000.0,
                alpha: 0.5
            }
            .check(sr)
            .is_ok()
        );
        assert!(
            InputFilter::Rrc {
                br: 4.0,
                alpha: 0.5
            }
            .check(sr)
            .is_err()
        );
        assert!(
            InputFilter::Rrc {
                br: 75.0,
                alpha: 0.01
            }
            .check(sr)
            .is_err()
        );
        // Below the RRC limit (SR/4096): refused with the WF's message.
        let e = InputFilter::Rrc {
            br: 10.0,
            alpha: 0.5,
        }
        .check(96_000.0)
        .unwrap_err();
        assert!(e.starts_with("Br too low for this sample rate"), "{e}");
        assert!(InputFilter::Lpf { cutoff: 100.0 }.check(f64::NAN).is_err());
    }

    #[test]
    fn labels() {
        assert_eq!(
            InputFilter::Rrc {
                br: 75.0,
                alpha: 0.5
            }
            .label(),
            "RRC Br 75.00, α 0.50"
        );
        assert_eq!(
            InputFilter::Lpf { cutoff: 1200.0 }.label(),
            "LPF 1200.00 Hz"
        );
        assert_eq!(
            InputFilter::from_controls(false, 300.0, 0.5),
            InputFilter::Lpf { cutoff: 300.0 }
        );
        assert_eq!(
            InputFilter::from_controls(true, 300.0, 0.35),
            InputFilter::Rrc {
                br: 300.0,
                alpha: 0.35
            }
        );
    }

    /// The fragment's filtered samples equal the whole-record filter (the crop's margin); only
    /// the crop (fragment + margin) is kept, with its offset.
    #[test]
    fn crop_equals_whole_record_filter() {
        let sr = 8000.0;
        let s = noisy_fsk(sr, 100.0, 40_000, 3);
        let sel = Selection::default().with_time(15_000, 25_000);
        for f in [
            InputFilter::Lpf { cutoff: 100.0 },
            InputFilter::Rrc {
                br: 100.0,
                alpha: 0.5,
            },
            InputFilter::Rrc {
                br: 100.0,
                alpha: 0.1,
            },
        ] {
            let part = filter_input(&s, &sel, &f, &sa_dsp::no_progress).unwrap();
            let whole = filter_input(&s, &Selection::default(), &f, &sa_dsp::no_progress).unwrap();
            assert_eq!(whole.offset, 0);
            let (Samples::Real(p), Samples::Real(w)) =
                (&part.signal.samples, &whole.signal.samples)
            else {
                panic!()
            };
            assert_eq!(w.len(), 40_000);
            let (off, m) = (part.offset, f.margin(sr));
            assert_eq!(off, 15_000 - m);
            assert_eq!(p.len(), (25_000 + m).min(40_000) - off);
            assert_eq!(part.signal.info.len, p.len());
            assert_eq!(part.signal.info.sample_rate, sr);
            let err = (15_000..25_000)
                .map(|i| (p[i - off] - w[i]).abs())
                .fold(0.0f32, f32::max);
            assert!(err < 1e-3, "{f:?}: {err}");
        }
    }

    /// Both filters lower the noise around the levels (zero phase: the levels stay at ±100
    /// in the middle of the symbols).
    #[test]
    fn filters_lower_the_noise_and_keep_the_levels() {
        let sr = 8000.0;
        let br = 100.0;
        let s = noisy_fsk(sr, br, 40_000, 5);
        let spread = |sig: &Signal| {
            let Samples::Real(v) = &sig.samples else {
                panic!()
            };
            let sps = (sr / br) as usize;
            // Symbol centres (the generator switches at multiples of sps).
            let d: Vec<f64> = (2..(v.len() / sps - 2))
                .map(|k| {
                    let c = f64::from(v[k * sps + sps / 2]);
                    c.abs() - 100.0
                })
                .collect();
            let m = d.iter().sum::<f64>() / d.len() as f64;
            (d.iter().map(|e| e * e).sum::<f64>() / d.len() as f64).sqrt() + m.abs()
        };
        let raw = spread(&s);
        for f in [
            InputFilter::Lpf { cutoff: br },
            InputFilter::Rrc { br, alpha: 0.5 },
        ] {
            let y = filter_input(&s, &Selection::default(), &f, &sa_dsp::no_progress).unwrap();
            let sp = spread(&y.signal);
            assert!(sp < 0.6 * raw, "{f:?}: spread {sp:.1} vs raw {raw:.1}");
        }
    }

    #[test]
    fn complex_refused_and_cancellation() {
        let z = Signal::new(sa_gen::complex_tone(8000.0, 4000, 100.0, 1.0), 8000.0, "z");
        let f = InputFilter::Lpf { cutoff: 100.0 };
        assert!(matches!(
            filter_input(&z, &Selection::default(), &f, &sa_dsp::no_progress),
            Err(OpError::Invalid(_))
        ));
        let s = noisy_fsk(8000.0, 100.0, 40_000, 1);
        let stop = |_: f32| std::ops::ControlFlow::Break(());
        for f in [
            f,
            InputFilter::Rrc {
                br: 100.0,
                alpha: 0.5,
            },
        ] {
            assert!(matches!(
                filter_input(&s, &Selection::default(), &f, &stop),
                Err(OpError::Cancelled)
            ));
        }
        // An invalid filter is refused before any work.
        assert!(matches!(
            filter_input(
                &s,
                &Selection::default(),
                &InputFilter::Rrc {
                    br: 1.0,
                    alpha: 0.5
                },
                &sa_dsp::no_progress
            ),
            Err(OpError::Invalid(_))
        ));
    }
}
