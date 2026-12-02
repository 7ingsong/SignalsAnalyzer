//! The File ▸ Demo… signals of the application (20 s at 8000 Hz, fixed seeds), here so that a
//! saved session (E-5) can replay a demo document from the command line too.

use sa_core::Samples;

use crate::{Constellation, FskParams, Pulse, ShapedParams};

/// Demo signals of File ▸ Demo….
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DemoKind {
    /// QPSK 1200 Bd at 1800 Hz, RRC 0.35, 25 dB SNR.
    Qpsk,
    /// FSK-2 100 Bd, 1500 / 2350 Hz.
    Fsk2,
    /// Two tones in noise.
    Tones,
}

/// Sample rate of the demo signals, Hz.
pub const DEMO_SR: f64 = 8000.0;

impl DemoKind {
    /// All demos.
    pub const ALL: [DemoKind; 3] = [DemoKind::Qpsk, DemoKind::Fsk2, DemoKind::Tones];

    /// Menu label (also the `kind` of the document's `demo` operation record).
    pub fn label(self) -> &'static str {
        match self {
            DemoKind::Qpsk => "QPSK 1200 Bd, 1800 Hz",
            DemoKind::Fsk2 => "FSK-2 100 Bd, 1500/2350 Hz",
            DemoKind::Tones => "Tones 1000 + 2500 Hz in noise",
        }
    }

    /// The demo with this [`DemoKind::label`].
    pub fn from_label(label: &str) -> Option<DemoKind> {
        DemoKind::ALL.into_iter().find(|k| k.label() == label)
    }

    /// The samples (deterministic: fixed seeds), at [`DEMO_SR`].
    pub fn samples(self) -> Samples {
        let sr = DEMO_SR;
        let len = (sr * 20.0) as usize;
        match self {
            DemoKind::Qpsk => {
                let p = ShapedParams {
                    constellation: Constellation::Qpsk,
                    pulse: Pulse::rrc(0.35),
                    sample_rate: sr,
                    carrier: 1800.0,
                    baud: 1200.0,
                    len,
                    amp: 0.3,
                    complex: false,
                    seed: 1,
                };
                crate::add_awgn(&crate::shaped(&p), 25.0, 2)
            }
            DemoKind::Fsk2 => {
                let p = FskParams {
                    sample_rate: sr,
                    carrier: 1925.0,
                    shift: 850.0,
                    levels: 2,
                    baud: 100.0,
                    len,
                    amp: 0.3,
                    complex: false,
                    seed: 3,
                };
                crate::add_awgn(&crate::fsk(&p), 25.0, 4)
            }
            DemoKind::Tones => crate::add_awgn(
                &crate::multitone(sr, len, &[(1000.0, 0.2, 0.0), (2500.0, 0.1, 0.0)]),
                20.0,
                5,
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn labels_round_trip_and_samples_are_deterministic() {
        for k in DemoKind::ALL {
            assert_eq!(DemoKind::from_label(k.label()), Some(k));
        }
        assert_eq!(DemoKind::from_label("nope"), None);
        let a = DemoKind::Tones.samples();
        assert_eq!(a.len(), 160_000);
        assert_eq!(a, DemoKind::Tones.samples());
    }
}
