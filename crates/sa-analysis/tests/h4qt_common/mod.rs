//! Shared helpers of the H-4 QAM-hint tester files (`h4qt_qam_hint.rs`, the fast goldens, and
//! `slow_qam_hint_h4qt.rs`, its seed sweep and runtime): multipath profiles, the shaped
//! signal spec, the summary and the consistency checks of an `AutoHarmonics`.

#![allow(dead_code)]

use sa_analysis::involution::{self, AutoHarmonics, Confidence, QAM_K4_MAX, QAM_K4_MIN};
use sa_core::{Samples, Selection, Signal};
use sa_dsp::no_progress;
use sa_gen::{Constellation, Pulse, ShapedExtra, ShapedParams};

pub type Channel = Vec<(f64, (f64, f64))>;

/// Multipath profiles (delay in symbols, complex gain).
pub fn channels() -> Vec<(&'static str, Channel)> {
    let a = 0.7f64;
    vec![
        // The sa-gen `--multipath` test channel [1, 0.4·e^{j0.7}, −0.2].
        (
            "gen",
            vec![
                (0.0, (1.0, 0.0)),
                (1.0, (0.4 * a.cos(), 0.4 * a.sin())),
                (2.0, (-0.2, 0.0)),
            ],
        ),
        // Fractional delays.
        (
            "frac",
            vec![(0.0, (1.0, 0.0)), (0.7, (0.4, 0.2)), (1.6, (-0.2, 0.1))],
        ),
        // A strong half-symbol echo.
        ("echo05", vec![(0.0, (1.0, 0.0)), (0.5, (0.0, 0.6))]),
        // A strong one-symbol echo.
        ("echo1", vec![(0.0, (1.0, 0.0)), (1.0, (-0.5, 0.4))]),
        // Four paths, HF-like spread over 3 symbols.
        (
            "hf4",
            vec![
                (0.0, (0.8, 0.1)),
                (0.8, (0.3, -0.4)),
                (1.9, (-0.25, 0.15)),
                (3.0, (0.1, 0.1)),
            ],
        ),
    ]
}

#[derive(Debug, Clone)]
pub struct Spec {
    pub c: Constellation,
    pub rect: bool,
    pub sr: f64,
    pub fc: f64,
    pub br: f64,
    pub dur: f64,
    pub complex: bool,
    pub snr: Option<f64>,
    pub channel: Channel,
    pub seed: u64,
}

impl Spec {
    pub fn new(c: Constellation, sr: f64, fc: f64, br: f64) -> Spec {
        Spec {
            c,
            rect: false,
            sr,
            fc,
            br,
            dur: 4.0,
            complex: false,
            snr: Some(20.0),
            channel: Vec::new(),
            seed: 7,
        }
    }

    pub fn samples(&self) -> Samples {
        let p = ShapedParams {
            constellation: self.c,
            pulse: if self.rect {
                Pulse::Rect
            } else {
                Pulse::rrc(0.35)
            },
            sample_rate: self.sr,
            carrier: self.fc,
            baud: self.br,
            len: (self.sr * self.dur) as usize,
            amp: 0.3,
            complex: self.complex,
            seed: self.seed,
        };
        let x = sa_gen::shaped_with(
            &p,
            &ShapedExtra {
                channel: self.channel.clone(),
                ..ShapedExtra::default()
            },
        );
        match self.snr {
            Some(snr) => sa_gen::add_awgn(&x, snr, self.seed.wrapping_add(77)),
            None => x,
        }
    }

    pub fn signal(&self) -> Signal {
        Signal::new(self.samples(), self.sr, "h4qt")
    }

    pub fn band(&self) -> (f64, f64) {
        if self.complex {
            (self.fc - 0.9 * self.br, self.fc + 0.9 * self.br)
        } else {
            (
                (self.fc - 0.9 * self.br).max(20.0),
                (self.fc + 0.9 * self.br).min(self.sr / 2.0 - 20.0),
            )
        }
    }

    pub fn run(&self, br: Option<f64>) -> AutoHarmonics {
        let (a, b) = self.band();
        let sel = Selection::default().with_freq(a, b);
        involution::auto_with(&self.signal(), &sel, br, &no_progress)
            .unwrap_or_else(|e| panic!("{self:?}: {e:?}"))
    }

    pub fn name(&self) -> String {
        format!(
            "{:?} {} {} Hz {} Bd Fc {} {} s {:?} dB{}{}",
            self.c,
            if self.rect { "rect" } else { "rrc" },
            self.sr,
            self.br,
            self.fc,
            self.dur,
            self.snr,
            if self.channel.is_empty() {
                ""
            } else {
                " multipath"
            },
            if self.complex { " I/Q" } else { "" }
        )
    }
}

/// A signal made exactly as `sa gen` makes it.
pub fn make(args: &[&str]) -> Signal {
    let spec = sa_gen::GenSpec::parse_args(args).unwrap_or_else(|e| panic!("{args:?}: {e}"));
    let g = sa_gen::generate(&spec, &sa_gen::no_progress).unwrap();
    Signal::new(g.samples, g.sample_rate, "gen")
}

pub fn summary(a: &AutoHarmonics) -> String {
    format!(
        "n_ary {:?} order {:?} carrier {:?} conf {:?} qam_line {} hint {} off_centre {} ev {:?}; \
         {}",
        a.n_ary,
        a.order,
        a.carrier,
        a.confidence,
        a.qam_line,
        a.qam_hint,
        a.qam_off_centre,
        a.qam_evidence,
        a.reasons().join(" | ")
    )
}

/// The invariants that tie the fields together, on every result.
pub fn check_consistency(a: &AutoHarmonics, what: &str) {
    // The hint is exactly: the line suggests it and the evidence confirms it.
    assert_eq!(
        a.qam_hint,
        a.qam_line && a.qam_evidence.is_some_and(|e| e.is_qam()),
        "{what}"
    );
    // Evidence is measured only when the line suggests QAM.
    if !a.qam_line {
        assert!(
            a.qam_evidence.is_none(),
            "evidence without a QAM line: {what}"
        );
    }
    // The line suggests QAM only at N = 4 or N = 12, or (H-4 rule 6) coincident weak lines
    // of two or more multiples of 4, reported at the most precise of them.
    if a.qam_line {
        match &a.agreement {
            Some(g) => {
                assert!(g.qam && g.fitting.len() >= 2, "{what}");
                assert!(a.order.is_some_and(|n| n % 4 == 0), "{what}");
            }
            None => assert!(matches!(a.order, Some(4 | 12)), "{what}"),
        }
        assert_eq!(a.n_ary, Some(4), "{what}");
    }
    if let Some(e) = a.qam_evidence {
        assert_eq!(
            e.is_qam(),
            (QAM_K4_MIN..=QAM_K4_MAX).contains(&e.k4) && e.llr > 0.0,
            "{what}"
        );
        assert!(e.br >= involution::MIN_BR, "{what}");
        // The ISD needs 4·21 + 64 = 148 input symbols; the equalized constellation it
        // measures is shorter by the taps' reach (127 symbols from a 150-symbol fragment).
        assert!(e.symbols >= 100, "evidence from too few symbols: {what}");
        assert!(
            e.symbols <= involution::QAM_EVIDENCE_SYMBOLS + 64,
            "evidence from more symbols than QAM_EVIDENCE_SYMBOLS: {what}"
        );
        if let Some(c) = a.carrier {
            assert!(
                (e.carrier - c).abs() < 1e-9,
                "equalized at another carrier: {what}"
            );
        }
    }
    // The note follows the hint; the X^12 note only at order 12; coincident lines name their
    // orders.
    match (&a.agreement, a.qam_hint, a.order) {
        (Some(g), true, _) => assert_eq!(
            a.qam_note(),
            format!(" ({} lines agree: probably QAM-16/32/64)", g.label())
        ),
        (Some(g), false, _) => assert!(
            a.qam_note()
                .starts_with(&format!(" ({} lines agree", g.label())),
            "{what}"
        ),
        (None, true, Some(12)) => {
            assert_eq!(a.qam_note(), " (first line at X^12: probably QAM)")
        }
        (None, true, _) => assert_eq!(a.qam_note(), " (weak line: probably QAM)"),
        _ => assert_eq!(a.qam_note(), "", "{what}"),
    }
    // X^12 without QAM evidence is at most Low.
    if a.order == Some(12) && !a.qam_hint {
        assert!(a.confidence <= Some(Confidence::Low), "{what}");
    }
    // The reasons say what the evidence was, when there was a QAM line.
    if a.qam_line {
        let r = a.reasons().join(" | ");
        match a.qam_evidence {
            Some(e) if e.is_qam() => assert!(r.contains("QAM-like"), "{what}"),
            Some(_) => assert!(
                r.contains("not QAM") || r.contains("not QAM-like"),
                "{what}"
            ),
            // No Br candidate centres the band on the carrier (a sideline taken as the
            // carrier): not checked.
            None if a.qam_off_centre => {
                assert!(r.contains("not centred on its carrier"), "{what}")
            }
            None => assert!(r.contains("could not be equalized"), "{what}"),
        }
    }
    if a.qam_off_centre {
        assert!(
            a.qam_line && a.qam_evidence.is_none() && !a.qam_hint,
            "{what}"
        );
    }
    serde_json::to_string(a).unwrap_or_else(|e| panic!("{what}: JSON {e}"));
}

pub fn run_band(sig: &Signal, band: Option<(f64, f64)>, br: Option<f64>) -> AutoHarmonics {
    let sel = match band {
        Some((a, b)) => Selection::default().with_freq(a, b),
        None => Selection::default(),
    };
    involution::auto_with(sig, &sel, br, &no_progress).unwrap()
}
