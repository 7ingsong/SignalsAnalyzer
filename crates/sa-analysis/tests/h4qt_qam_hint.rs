//! H-4 tester (QAM-hint part): the "probably QAM" note of the automatic n-Ary suggestion
//! (`involution::auto_with`, Tools ▸ X^N: suggest n-Ary) needs the equalized constellation
//! (`qam_evidence`: blind ISD corrector in AM mode, `E|y|⁴` ≥ `QAM_K4_MIN` and a QAM grid
//! fitting better than QPSK), not only a weak X⁴ line or a first line at X^12 (`qam_line`).
//!
//! All signals are synthetic (`sa_gen`). Covered:
//!
//! * golden: QAM-16 / QAM-64 at 20 dB keep the note (several rates, Br given or not); QPSK
//!   through several multipath profiles, at a low SNR and in short fragments gets none;
//!   8-PSK (order 8: no QAM line) and PSK-12 (first line at X^12, constant modulus: no note,
//!   Low); a wrong Br given (Br/2, 2·Br) does not flip the result;
//! * edge: a fragment around the equalizer's length limit, noise only, a pure tone, NaN
//!   samples, 96000 Hz, I/Q input;
//! * cancellation in the evidence passes and monotone progress;
//! * runtime of the suggestion with the evidence on 20 s at 48 kHz (printed).

use std::ops::ControlFlow;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use rayon::prelude::*;
use sa_analysis::involution::{self, AutoHarmonics, Confidence, QAM_K4_MAX, QAM_K4_MIN};
use sa_analysis::ops::OpError;
use sa_core::{Samples, Selection, Signal};
use sa_dsp::no_progress;
use sa_gen::{Constellation, Pulse, ShapedExtra, ShapedParams};

// ---------------------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------------------

type Channel = Vec<(f64, (f64, f64))>;

/// Multipath profiles (delay in symbols, complex gain).
fn channels() -> Vec<(&'static str, Channel)> {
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
struct Spec {
    c: Constellation,
    rect: bool,
    sr: f64,
    fc: f64,
    br: f64,
    dur: f64,
    complex: bool,
    snr: Option<f64>,
    channel: Channel,
    seed: u64,
}

impl Spec {
    fn new(c: Constellation, sr: f64, fc: f64, br: f64) -> Spec {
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

    fn samples(&self) -> Samples {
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

    fn signal(&self) -> Signal {
        Signal::new(self.samples(), self.sr, "h4qt")
    }

    fn band(&self) -> (f64, f64) {
        if self.complex {
            (self.fc - 0.9 * self.br, self.fc + 0.9 * self.br)
        } else {
            (
                (self.fc - 0.9 * self.br).max(20.0),
                (self.fc + 0.9 * self.br).min(self.sr / 2.0 - 20.0),
            )
        }
    }

    fn run(&self, br: Option<f64>) -> AutoHarmonics {
        let (a, b) = self.band();
        let sel = Selection::default().with_freq(a, b);
        involution::auto_with(&self.signal(), &sel, br, &no_progress)
            .unwrap_or_else(|e| panic!("{self:?}: {e:?}"))
    }

    fn name(&self) -> String {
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
fn make(args: &[&str]) -> Signal {
    let spec = sa_gen::GenSpec::parse_args(args).unwrap_or_else(|e| panic!("{args:?}: {e}"));
    let g = sa_gen::generate(&spec, &sa_gen::no_progress).unwrap();
    Signal::new(g.samples, g.sample_rate, "gen")
}

fn summary(a: &AutoHarmonics) -> String {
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
fn check_consistency(a: &AutoHarmonics, what: &str) {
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

// ---------------------------------------------------------------------------------------
// Golden
// ---------------------------------------------------------------------------------------

/// Clean-channel QAM-16 and QAM-64 at 20 dB, RRC 0.35, 4 s, at several rates, the Br given
/// and not: n-Ary 4 at the carrier (±0.5 Hz) with "probably QAM"; the evidence was measured
/// at the true Br (±1 Bd) with `E|y|⁴` ≥ 1.25 and a positive llr.
#[test]
fn golden_qam16_qam64_at_20db_get_the_note() {
    let mut cases = Vec::new();
    for c in [Constellation::Qam16, Constellation::Qam64] {
        for (sr, br, fc) in [
            (8000.0, 1200.0, 1817.7),
            (11025.0, 1200.0, 1733.0),
            (9600.0, 1800.0, 2333.0),
            (22050.0, 2400.0, 3011.3),
            (48000.0, 1800.0, 5511.1),
        ] {
            let mut s = Spec::new(c, sr, fc, br);
            s.seed = 100 + cases.len() as u64;
            cases.push(s);
        }
    }
    let out: Vec<_> = cases
        .par_iter()
        .flat_map(|s| {
            [None, Some(s.br)]
                .into_par_iter()
                .map(move |br| (s.clone(), br, s.run(br)))
        })
        .collect();
    let mut bad = Vec::new();
    for (s, br, a) in &out {
        let what = format!("{} Br given {:?}: {}", s.name(), br, summary(a));
        eprintln!("{what}");
        check_consistency(a, &what);
        let ok = a.n_ary == Some(4)
            && a.carrier.is_some_and(|c| (c - s.fc).abs() < 0.5)
            && a.qam_hint
            && a.qam_evidence.is_some_and(|e| (e.br - s.br).abs() < 1.0);
        if !ok {
            bad.push(what);
        }
    }
    assert!(bad.is_empty(), "QAM without the note:\n{}", bad.join("\n"));
}

/// QAM-64 has the thinnest llr margin (+0.02 at 20 dB, 11025 Hz / 1200 Bd). Seeds 1…6 at
/// 14 / 17 / 20 / 25 dB, clean, 4 s, no Br: whenever the line suggests QAM (qam_line) the
/// note is kept (the slow sweep's claim: from 12 dB no QAM loses the note). The llr range
/// is printed.
#[test]
fn qam64_llr_margin_across_seeds_and_snr() {
    let mut cases = Vec::new();
    for snr in [14.0, 17.0, 20.0, 25.0] {
        for seed in 1..=6u64 {
            let mut s = Spec::new(Constellation::Qam64, 11025.0, 1733.0, 1200.0);
            s.snr = Some(snr);
            s.seed = 4000 + seed;
            cases.push(s);
        }
    }
    let out: Vec<_> = cases.par_iter().map(|s| (s.clone(), s.run(None))).collect();
    let mut bad = Vec::new();
    let mut llr = (f64::INFINITY, f64::NEG_INFINITY);
    for (s, a) in &out {
        let what = format!("{} seed {}: {}", s.name(), s.seed, summary(a));
        eprintln!("{what}");
        check_consistency(a, &what);
        if let Some(e) = a.qam_evidence {
            llr = (llr.0.min(e.llr), llr.1.max(e.llr));
        }
        if a.qam_line && !a.qam_hint {
            bad.push(what);
        }
    }
    eprintln!("QAM-64 llr range {:+.4} … {:+.4}", llr.0, llr.1);
    assert!(bad.is_empty(), "QAM-64 lost the note:\n{}", bad.join("\n"));
}

/// QPSK (RRC and rect) at 20 dB, 4 s, through five multipath profiles, the Br given and not:
/// never "probably QAM" (the sweep's claim: from 12 dB or 4 s a QPSK is never hinted QAM).
/// A wrong suggestion (n-Ary 8 or a wrong carrier) is printed and must not be High.
///
/// Was the bug of `bug_qpsk_echo_rect_22050_wrong_carrier_hinted_qam` (fixed).
#[test]
fn qpsk_through_multipath_profiles_gets_no_note() {
    let chs = channels();
    let mut cases = Vec::new();
    for (ci, (_, ch)) in chs.iter().enumerate() {
        for (sr, br, fc) in [
            (8000.0, 1200.0, 1817.7),
            (11025.0, 1200.0, 1733.0),
            (22050.0, 2400.0, 3011.3),
            (48000.0, 1800.0, 5511.1),
        ] {
            for rect in [false, true] {
                let mut s = Spec::new(Constellation::Qpsk, sr, fc, br);
                s.channel = ch.clone();
                s.rect = rect;
                s.seed = 300 + cases.len() as u64;
                cases.push((ci, s));
            }
        }
    }
    let out: Vec<_> = cases
        .par_iter()
        .flat_map(|(ci, s)| {
            [None, Some(s.br)]
                .into_par_iter()
                .map(move |br| (*ci, s.clone(), br, s.run(br)))
        })
        .collect();
    let mut bad = Vec::new();
    let (mut lines, mut n4) = (0, 0);
    for (ci, s, br, a) in &out {
        let what = format!("{} {} Br {:?}: {}", chs[*ci].0, s.name(), br, summary(a));
        eprintln!("{what}");
        check_consistency(a, &what);
        lines += usize::from(a.qam_line);
        n4 += usize::from(a.n_ary == Some(4));
        if a.qam_hint {
            bad.push(what.clone());
        }
        // A wrong n-Ary (or carrier) is outside the QAM-hint fix (H-4 rule 5 allows it at
        // medium); it must never be High.
        let right = a.n_ary == Some(4) && a.carrier.is_some_and(|c| (c - s.fc).abs() < 1.0);
        if a.n_ary.is_some() && !right {
            eprintln!("  WRONG suggestion (not the QAM hint): {what}");
            assert_ne!(a.confidence, Some(Confidence::High), "{what}");
        }
    }
    eprintln!(
        "QPSK multipath: {} runs, n-Ary 4 in {n4}, QAM line (old rule) in {lines}",
        out.len()
    );
    // The test is only meaningful when the old rule fires on some of them.
    assert!(
        lines > 0,
        "no QPSK had a weak X^4 line: the test does not test the fix"
    );
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// QPSK at a low SNR (6 / 8 / 10 dB), clean and through the gen channel, 4 s: no note.
#[test]
fn qpsk_at_low_snr_gets_no_note() {
    let chs = channels();
    let mut cases = Vec::new();
    for snr in [6.0, 8.0, 10.0] {
        for ch in [None, Some(0usize)] {
            for (sr, br, fc) in [(11025.0, 1200.0, 1733.0), (16000.0, 2400.0, 2011.0)] {
                let mut s = Spec::new(Constellation::Qpsk, sr, fc, br);
                s.snr = Some(snr);
                if let Some(c) = ch {
                    s.channel = chs[c].1.clone();
                }
                s.seed = 500 + cases.len() as u64;
                cases.push(s);
            }
        }
    }
    let out: Vec<_> = cases
        .par_iter()
        .flat_map(|s| {
            [None, Some(s.br)]
                .into_par_iter()
                .map(move |br| (s.clone(), br, s.run(br)))
        })
        .collect();
    let mut bad = Vec::new();
    for (s, br, a) in &out {
        let what = format!("{} Br {:?}: {}", s.name(), br, summary(a));
        eprintln!("{what}");
        check_consistency(a, &what);
        if a.qam_hint {
            bad.push(what);
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// QPSK in short fragments (0.15 … 0.5 s at 1200 Bd: 180 … 600 symbols), 20 dB, clean and
/// multipath: no note.
#[test]
fn qpsk_short_fragments_get_no_note() {
    let chs = channels();
    let mut cases = Vec::new();
    for dur in [0.15, 0.2, 0.3, 0.5] {
        for ch in [None, Some(0usize), Some(1)] {
            let mut s = Spec::new(Constellation::Qpsk, 11025.0, 1733.0, 1200.0);
            s.dur = dur;
            if let Some(c) = ch {
                s.channel = chs[c].1.clone();
            }
            s.seed = 700 + cases.len() as u64;
            cases.push(s);
        }
    }
    let out: Vec<_> = cases
        .par_iter()
        .flat_map(|s| {
            [None, Some(s.br)]
                .into_par_iter()
                .map(move |br| (s.clone(), br, s.run(br)))
        })
        .collect();
    let mut bad = Vec::new();
    for (s, br, a) in &out {
        let what = format!("{} Br {:?}: {}", s.name(), br, summary(a));
        eprintln!("{what}");
        check_consistency(a, &what);
        if a.qam_hint {
            bad.push(what);
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// 8-PSK (clean and multipath, 20 dB): the suggestion is n-Ary 8 (order 8), never with the
/// QAM line or note. PSK-12 (first line at X^12): no note, Low, k4 below the threshold.
#[test]
fn psk8_and_psk12_get_no_note() {
    let chs = channels();
    for (ch, name) in [(None, "clean"), (Some(0usize), "gen"), (Some(1), "frac")] {
        let mut s = Spec::new(Constellation::Psk8, 11025.0, 1800.0, 1200.0);
        if let Some(c) = ch {
            s.channel = chs[c].1.clone();
        }
        for br in [None, Some(1200.0)] {
            let a = s.run(br);
            let what = format!("8-PSK {name} Br {br:?}: {}", summary(&a));
            eprintln!("{what}");
            check_consistency(&a, &what);
            assert!(!a.qam_hint && !a.qam_line, "{what}");
            assert!(a.n_ary.is_none_or(|n| n == 8), "{what}");
            if ch.is_none() {
                assert_eq!(a.n_ary, Some(8), "{what}");
            }
        }
    }
    for (sr, fc, mp) in [
        ("8000", "1817", false),
        ("11025", "1733", false),
        ("11025", "1733", true),
        ("22050", "2911", false),
    ] {
        let mut args = vec![
            "psk", "--order", "12", "--pulse", "rrc", "--sr", sr, "--freq", fc, "--baud", "1200",
            "--dur", "4", "--amp", "0.3", "--snr", "20",
        ];
        if mp {
            args.push("--multipath");
        }
        let sig = make(&args);
        let f: f64 = fc.parse().unwrap();
        for br in [None, Some(1200.0)] {
            let sel = Selection::default().with_freq(f - 1100.0, f + 1100.0);
            let a = involution::auto_with(&sig, &sel, br, &no_progress).unwrap();
            let what = format!("PSK-12 {sr} Hz mp {mp} Br {br:?}: {}", summary(&a));
            eprintln!("{what}");
            check_consistency(&a, &what);
            assert!(!a.qam_hint, "{what}");
            if a.order == Some(12) {
                assert_eq!(a.confidence, Some(Confidence::Low), "{what}");
                if let Some(e) = a.qam_evidence {
                    assert!(e.k4 < QAM_K4_MIN, "{what}");
                }
            }
        }
    }
}

/// A wrong Br given (Br/2, 2·Br, and Br·1.5): the QPSK through multipath keeps no note, and a
/// QAM-16 / QAM-64 that gets n-Ary 4 keeps it (the evidence also tries the envelope's clock
/// lines, the lowest k4 wins).
#[test]
fn wrong_br_given_does_not_flip_the_note() {
    let chs = channels();
    let mut cases = Vec::new();
    for c in [
        Constellation::Qpsk,
        Constellation::Qam16,
        Constellation::Qam64,
    ] {
        for (sr, br, fc) in [(11025.0, 1200.0, 1733.0), (9600.0, 1800.0, 2333.0)] {
            let mut s = Spec::new(c, sr, fc, br);
            if c == Constellation::Qpsk {
                s.channel = chs[0].1.clone();
            }
            s.seed = 900 + cases.len() as u64;
            cases.push(s);
        }
    }
    let out: Vec<_> = cases
        .par_iter()
        .flat_map(|s| {
            [0.5, 2.0, 1.5]
                .into_par_iter()
                .map(move |k| (s.clone(), k, s.run(Some(k * s.br))))
        })
        .collect();
    let mut bad = Vec::new();
    for (s, k, a) in &out {
        let what = format!("{} Br given {}·Br: {}", s.name(), k, summary(a));
        eprintln!("{what}");
        check_consistency(a, &what);
        let qam = s.c != Constellation::Qpsk;
        if !qam && a.qam_hint {
            bad.push(format!("QPSK got the note: {what}"));
        }
        if qam && a.n_ary == Some(4) && a.qam_line && !a.qam_hint {
            bad.push(format!("QAM lost the note: {what}"));
        }
        if qam && a.n_ary.is_none() {
            eprintln!("  (no suggestion with the wrong Br)");
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

// ---------------------------------------------------------------------------------------
// Edge cases
// ---------------------------------------------------------------------------------------

/// Fragments around the equalizer's length limit (4·taps + 64 = 148 symbols): QAM-16 at
/// 20 dB, 1200 Bd, a time selection inside a longer record.
///
/// * `qam_evidence` directly at the true carrier / Br, 100 … 400 symbols: an error below the
///   limit (no evidence, never a panic), a result from 148 input symbols on (the measured
///   constellation is shorter by the taps' reach).
/// * `auto_with` on 100 … 1500 symbols: below ≈ 400 symbols no order has a line (no QAM
///   line, no evidence, no note); where the line suggests QAM and the evidence fails, the
///   reason says "could not be equalized"; from 800 symbols the evidence is measured.
#[test]
fn fragment_around_the_equalizer_length_limit() {
    let mut s = Spec::new(Constellation::Qam16, 11025.0, 1733.0, 1200.0);
    s.dur = 2.0;
    let sig = s.signal();
    let (fa, fb) = s.band();
    let spb = s.sr / s.br;
    let start = (0.3 * s.sr) as usize;
    let sel_n = |n: usize| {
        Selection::default()
            .with_time(start, start + (n as f64 * spb).round() as usize)
            .with_freq(fa, fb)
    };
    // The equalizer's own limit.
    let mut first_ok = None;
    for n in [
        100usize, 130, 140, 145, 148, 150, 155, 160, 170, 180, 200, 250, 300, 400,
    ] {
        let r = involution::qam_evidence(&sig, &sel_n(n), s.fc, s.br, &no_progress);
        eprintln!("qam_evidence on {n} symbols: {r:?}");
        match r {
            Ok(e) => {
                assert!(n >= 148 && e.symbols >= 100, "{n}: {e:?}");
                assert!(e.k4.is_finite() && e.llr.is_finite(), "{n}: {e:?}");
                first_ok.get_or_insert(n);
            }
            Err(OpError::Invalid(m)) => {
                assert!(m.contains("too short"), "{n}: {m}");
                assert!(
                    first_ok.is_none(),
                    "{n}: fails after a shorter fragment passed"
                );
            }
            Err(e) => panic!("{n}: {e:?}"),
        }
    }
    eprintln!("first fragment equalized: {first_ok:?} symbols");
    assert!(
        first_ok.is_some_and(|n| (145..=200).contains(&n)),
        "{first_ok:?}"
    );
    // The suggestion.
    let syms = [100usize, 145, 160, 200, 300, 400, 500, 600, 800, 1000, 1500];
    let out: Vec<_> = syms
        .par_iter()
        .flat_map(|&n| {
            let sig = &sig;
            let sel = sel_n(n);
            [None, Some(1200.0)].into_par_iter().map(move |br| {
                (
                    n,
                    br,
                    involution::auto_with(sig, &sel, br, &no_progress).unwrap(),
                )
            })
        })
        .collect();
    let mut bad = Vec::new();
    for (n, br, a) in &out {
        let what = format!("{n} symbols Br {br:?}: {}", summary(a));
        eprintln!("{what}");
        check_consistency(a, &what);
        if *n < 148 && (a.qam_evidence.is_some() || a.qam_hint) {
            bad.push(format!("evidence / note below the limit: {what}"));
        }
        if *n >= 800 && !(a.qam_line && a.qam_evidence.is_some() && a.qam_hint) {
            bad.push(format!(
                "QAM-16 without evidence / note from 800 symbols: {what}"
            ));
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// Noise only (real and I/Q), a pure tone, silence, DC: no n-Ary, no QAM line, no evidence.
#[test]
fn noise_tone_silence_get_no_note() {
    let sr = 11025.0;
    let n = (sr * 3.0) as usize;
    let zero = Samples::Real(vec![0.0f32; n].into());
    let noise = sa_gen::white_noise(n, 0.1, false, 5);
    let noise_iq = sa_gen::white_noise(n, 0.1, true, 6);
    let tone: Vec<f32> = (0..n)
        .map(|i| 0.3 * (2.0 * std::f64::consts::PI * 1733.3 * i as f64 / sr).cos() as f32)
        .collect();
    let tone = sa_gen::add_awgn(&Samples::Real(tone.into()), 30.0, 9);
    let dc = Samples::Real(vec![0.25f32; n].into());
    for (name, x) in [
        ("noise", noise),
        ("noise I/Q", noise_iq),
        ("tone", tone),
        ("silence", zero),
        ("dc", dc),
    ] {
        let sig = Signal::new(x, sr, name);
        for br in [None, Some(1200.0)] {
            for band in [None, Some((600.0, 2900.0))] {
                let sel = match band {
                    Some((a, b)) => Selection::default().with_freq(a, b),
                    None => Selection::default(),
                };
                let a = match involution::auto_with(&sig, &sel, br, &no_progress) {
                    Ok(a) => a,
                    Err(e) => {
                        eprintln!("{name} Br {br:?} band {band:?}: Err {e:?}");
                        assert!(!matches!(e, OpError::Cancelled), "{name}");
                        continue;
                    }
                };
                let what = format!("{name} Br {br:?} band {band:?}: {}", summary(&a));
                eprintln!("{what}");
                check_consistency(&a, &what);
                assert!(
                    !a.qam_hint && !a.qam_line && a.qam_evidence.is_none(),
                    "{what}"
                );
            }
        }
    }
}

/// NaN samples (a few scattered, a run of 1000) and one +inf in a QAM-16 record: no panic,
/// no hang, and (non-finite samples count as 0) the same suggestion as the clean record:
/// n-Ary 4 at 1733 Hz (±0.5) with the QAM note and finite evidence.
#[test]
fn nan_samples_do_not_panic_or_fake_the_note() {
    let s = Spec::new(Constellation::Qam16, 11025.0, 1733.0, 1200.0);
    let base: Vec<f32> = match s.samples() {
        Samples::Real(x) => x.to_vec(),
        Samples::Complex(_) => unreachable!(),
    };
    let mut scattered = base.clone();
    for i in (0..scattered.len()).step_by(4999) {
        scattered[i] = f32::NAN;
    }
    let mut run = base.clone();
    for v in &mut run[20_000..21_000] {
        *v = f32::NAN;
    }
    let mut inf = base;
    inf[1234] = f32::INFINITY;
    for (name, x) in [("scattered", scattered), ("run", run), ("inf", inf)] {
        let sig = Signal::new(Samples::Real(x.into()), s.sr, name);
        let (fa, fb) = s.band();
        let sel = Selection::default().with_freq(fa, fb);
        let t = Instant::now();
        let r = involution::auto_with(&sig, &sel, Some(1200.0), &no_progress);
        let dt = t.elapsed().as_secs_f64();
        let a = r.unwrap_or_else(|e| panic!("NaN {name}: {e:?}"));
        let what = format!("NaN {name} ({dt:.1} s): {}", summary(&a));
        eprintln!("{what}");
        check_consistency(&a, &what);
        // Since c8a2db1 non-finite samples count as 0: the suggestion is the clean one.
        assert_eq!(a.n_ary, Some(4), "{what}");
        assert!(
            a.carrier.is_some_and(|c| (c - 1733.0).abs() < 0.5),
            "{what}"
        );
        assert!(a.qam_hint, "{what}");
        let e = a.qam_evidence.unwrap();
        assert!(e.k4.is_finite() && e.llr.is_finite(), "{what}");
        // A hang bound, not a speed test: alone 0.5 s per case (debug); a loaded machine running
        // the whole binary in parallel took 139–195 s.
        assert!(dt < 300.0, "NaN {name}: {dt} s");
    }
}

/// 96000 Hz: QAM-16 (note) and QPSK through multipath (no note), 2400 Bd, 20 dB, 3 s.
#[test]
fn very_high_sample_rate_96000() {
    let chs = channels();
    let mut q = Spec::new(Constellation::Qam16, 96000.0, 12011.0, 2400.0);
    q.dur = 3.0;
    let mut p = Spec::new(Constellation::Qpsk, 96000.0, 12011.0, 2400.0);
    p.dur = 3.0;
    p.channel = chs[0].1.clone();
    for (s, want) in [(q, true), (p, false)] {
        for br in [None, Some(2400.0)] {
            let a = s.run(br);
            let what = format!("{} Br {br:?}: {}", s.name(), summary(&a));
            eprintln!("{what}");
            check_consistency(&a, &what);
            assert_eq!(a.qam_hint, want, "{what}");
            if want {
                assert_eq!(a.n_ary, Some(4), "{what}");
                assert!(
                    a.carrier.is_some_and(|c| (c - 12011.0).abs() < 0.5),
                    "{what}"
                );
            }
        }
    }
}

/// I/Q input: QAM-16 (note) and QPSK through multipath (no note), carriers +1733 and −2011
/// Hz at 11025 Hz, 20 dB.
#[test]
fn iq_input() {
    let chs = channels();
    for fc in [1733.0, -2011.0] {
        let mut q = Spec::new(Constellation::Qam16, 11025.0, fc, 1200.0);
        q.complex = true;
        let mut p = Spec::new(Constellation::Qpsk, 11025.0, fc, 1200.0);
        p.complex = true;
        p.channel = chs[0].1.clone();
        for (s, want) in [(q, true), (p, false)] {
            for br in [None, Some(1200.0)] {
                let a = s.run(br);
                let what = format!("{} Br {br:?}: {}", s.name(), summary(&a));
                eprintln!("{what}");
                check_consistency(&a, &what);
                assert_eq!(a.qam_hint, want, "{what}");
                if want {
                    assert_eq!(a.n_ary, Some(4), "{what}");
                    assert!(a.carrier.is_some_and(|c| (c - fc).abs() < 0.5), "{what}");
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------
// Progress and cancellation
// ---------------------------------------------------------------------------------------

/// A QAM-16 whose suggestion runs the evidence passes: progress is monotone in [0, 1], ends
/// at 1, and reports inside the evidence share (> 0.85). A Break at several points of the
/// evidence share returns `Cancelled`.
#[test]
fn cancellation_and_progress_in_the_evidence_passes() {
    let mut s = Spec::new(Constellation::Qam16, 11025.0, 1733.0, 1200.0);
    s.dur = 3.0;
    let sig = s.signal();
    let (fa, fb) = s.band();
    let sel = Selection::default().with_freq(fa, fb);
    let seen = Mutex::new(Vec::<f32>::new());
    let rec = |x: f32| {
        seen.lock().unwrap().push(x);
        ControlFlow::Continue(())
    };
    let full = involution::auto_with(&sig, &sel, None, &rec).unwrap();
    let seen = seen.into_inner().unwrap();
    let what = summary(&full);
    eprintln!("{} progress calls; {what}", seen.len());
    assert!(full.qam_hint, "{what}");
    for w in seen.windows(2) {
        assert!(w[1] >= w[0], "progress goes back: {} → {}", w[0], w[1]);
    }
    assert!(seen.iter().all(|x| (0.0..=1.0).contains(x)), "{seen:?}");
    assert_eq!(seen.last().copied(), Some(1.0));
    let ev: Vec<f32> = seen
        .iter()
        .copied()
        .filter(|&x| x > 0.85 && x < 1.0)
        .collect();
    eprintln!(
        "{} calls in the evidence share: {:?}",
        ev.len(),
        &ev[..ev.len().min(20)]
    );
    assert!(ev.len() >= 3, "no progress during the evidence passes");
    // Stop at the first call at or above each threshold of the evidence share.
    for th in [0.86f32, 0.9, 0.95, 0.99] {
        let hit = AtomicUsize::new(0);
        let stop = |x: f32| {
            if x >= th && x < 1.0 {
                hit.fetch_add(1, Ordering::SeqCst);
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        };
        let r = involution::auto_with(&sig, &sel, None, &stop);
        let h = hit.load(Ordering::SeqCst);
        eprintln!(
            "stop at ≥ {th}: hit {h}, {:?}",
            r.as_ref().map(|a| a.qam_hint)
        );
        if h > 0 {
            assert!(
                matches!(r, Err(OpError::Cancelled)),
                "Break at {th} not honoured: {r:?}"
            );
        }
    }
    // A Break only at the very last call (1.0): cancelled too.
    let last = |x: f32| {
        if x >= 1.0 {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    };
    assert!(matches!(
        involution::auto_with(&sig, &sel, None, &last),
        Err(OpError::Cancelled)
    ));
    // qam_evidence itself honours a Break.
    let c = full.carrier.unwrap();
    let r = involution::qam_evidence(&sig, &sel, c, 1200.0, &|_| ControlFlow::Break(()));
    assert!(matches!(r, Err(OpError::Cancelled)), "{r:?}");
}

/// `qam_evidence` directly: the true Br gives the most compact constellation for QPSK
/// through multipath (k4 lower than at Br/2 or 2·Br), and QAM-16 is QAM-like at the true Br.
/// Golden numbers are printed.
#[test]
fn qam_evidence_direct() {
    let chs = channels();
    let mut p = Spec::new(Constellation::Qpsk, 11025.0, 1733.0, 1200.0);
    p.channel = chs[0].1.clone();
    let q = Spec::new(Constellation::Qam16, 11025.0, 1733.0, 1200.0);
    let q64 = Spec::new(Constellation::Qam64, 11025.0, 1733.0, 1200.0);
    let mut psk8 = Spec::new(Constellation::Psk8, 11025.0, 1733.0, 1200.0);
    psk8.channel = chs[0].1.clone();
    let ev = |s: &Spec, br: f64| {
        let (fa, fb) = s.band();
        let sel = Selection::default().with_freq(fa, fb);
        involution::qam_evidence(&s.signal(), &sel, s.fc, br, &no_progress)
            .unwrap_or_else(|e| panic!("{}: {e:?}", s.name()))
    };
    let ep = ev(&p, 1200.0);
    let eq = ev(&q, 1200.0);
    let e64 = ev(&q64, 1200.0);
    let e8 = ev(&psk8, 1200.0);
    eprintln!("QPSK mp {ep:?}\nQAM-16 {eq:?}\nQAM-64 {e64:?}\n8-PSK mp {e8:?}");
    assert!(!ep.is_qam() && ep.k4 < QAM_K4_MIN, "{ep:?}");
    assert!(eq.is_qam(), "{eq:?}");
    assert!(e64.is_qam(), "{e64:?}");
    assert!(
        e8.k4 < QAM_K4_MIN && !e8.is_qam(),
        "8-PSK is constant modulus: {e8:?}"
    );
    // Noise-free targets (doc): QAM-16 1.32, QAM-64 1.38; at 20 dB within ±0.1.
    assert!((eq.k4 - 1.32).abs() < 0.1, "{eq:?}");
    assert!((e64.k4 - 1.38).abs() < 0.1, "{e64:?}");
    for k in [0.5, 2.0] {
        let e = ev(&p, k * 1200.0);
        eprintln!("QPSK mp at {k}·Br: {e:?}");
        assert!(
            e.k4 >= ep.k4,
            "a wrong Br gave a more compact constellation: {e:?}"
        );
    }
}

// ---------------------------------------------------------------------------------------
// Runtime
// ---------------------------------------------------------------------------------------

/// The suggestion with the evidence passes on 20 s at 48 kHz (QAM-16, 2400 Bd, and QPSK
/// through multipath): measured and printed. The bounds are loose (other runs may share the
/// machine): the whole suggestion under 20 s, its evidence passes under 2 s.
#[test]
fn runtime_20s_at_48k() {
    let chs = channels();
    let mut q = Spec::new(Constellation::Qam16, 48000.0, 5511.1, 2400.0);
    q.dur = 20.0;
    let mut p = Spec::new(Constellation::Qpsk, 48000.0, 5511.1, 2400.0);
    p.dur = 20.0;
    p.channel = chs[0].1.clone();
    for s in [q, p] {
        let sig = s.signal();
        let (fa, fb) = s.band();
        let sel = Selection::default().with_freq(fa, fb);
        for br in [None, Some(2400.0)] {
            let t = Instant::now();
            // Time when the orders end (progress 0.85) and the evidence passes start.
            let orders_end = Mutex::new(None::<f64>);
            let p = |x: f32| {
                if x > 0.85 {
                    orders_end
                        .lock()
                        .unwrap()
                        .get_or_insert(t.elapsed().as_secs_f64());
                }
                ControlFlow::Continue(())
            };
            let a = involution::auto_with(&sig, &sel, br, &p).unwrap();
            let total = t.elapsed().as_secs_f64();
            let oe = orders_end.into_inner().unwrap().unwrap_or(total);
            // The evidence passes alone (per Br candidate).
            let t = Instant::now();
            let e = a
                .carrier
                .map(|c| involution::qam_evidence(&sig, &sel, c, 2400.0, &no_progress));
            let one = t.elapsed().as_secs_f64();
            eprintln!(
                "RUNTIME {} Br {br:?}: auto {total:.2} s (orders {oe:.2} s, evidence {:.2} s), \
                 one evidence pass {one:.2} s; {}; evidence ok {:?}",
                s.name(),
                total - oe,
                summary(&a),
                e.map(|e| e.is_ok())
            );
            check_consistency(&a, &s.name());
            // The whole suggestion (the orders dominate: ≈ 4.5 s alone, debug and release
            // alike; up to 30 s while the other tests of this file load every core) and the
            // evidence passes added by the QAM-hint fix (≈ 0.1–0.25 s). The total bound only
            // catches a hang (a loaded CI runner took 94 s for a 7 s local run); the evidence
            // bound is the one of the fix.
            assert!(total < 300.0, "{} took {total:.1} s", s.name());
            assert!(
                total - oe < 2.0,
                "{}: evidence took {:.1} s",
                s.name(),
                total - oe
            );
        }
    }
}

// ---------------------------------------------------------------------------------------
// Bug repro
// ---------------------------------------------------------------------------------------

/// BUG repro: rect QPSK at 22050 Hz, 2400 Bd, Fc 3011.3 Hz, 20 dB, 4 s, through a strong
/// one-symbol echo `[1, (−0.5 + 0.4j) at 1 symbol]`, H band Fc ± 0.9·Br, no Br given: the
/// suggestion is n-Ary 4 at a wrong carrier 1811.3 Hz (Fc − Br/2, Medium) and the evidence,
/// equalized at that carrier with Br 3300 (an envelope line), gives k4 1.27, llr +0.026: the
/// QPSK got "(weak line: probably QAM)". Fixed: a carrier the band's clock feature is not
/// centred on is not checked for QAM (`qam_off_centre`); the wrong carrier itself remains an
/// H-4 limit (USER_GUIDE).
#[test]
fn bug_qpsk_echo_rect_22050_wrong_carrier_hinted_qam() {
    let chs = channels();
    let mut s = Spec::new(Constellation::Qpsk, 22050.0, 3011.3, 2400.0);
    s.rect = true;
    s.channel = chs[3].1.clone();
    // Other seeds of the same signal (printed: how often it happens).
    let others: Vec<_> = (1..=12u64)
        .into_par_iter()
        .map(|k| {
            let mut t = s.clone();
            t.seed = 5000 + k;
            (k, t.run(None))
        })
        .collect();
    let mut hinted = 0;
    for (k, a) in &others {
        hinted += usize::from(a.qam_hint);
        eprintln!(
            "seed {}: n_ary {:?} carrier {:?} conf {:?} hint {} ev {:?}",
            5000 + k,
            a.n_ary,
            a.carrier,
            a.confidence,
            a.qam_hint,
            a.qam_evidence
        );
    }
    eprintln!("other seeds hinted QAM: {hinted} of {}", others.len());
    s.seed = 329;
    let a = s.run(None);
    let what = format!("{}: {}", s.name(), summary(&a));
    eprintln!("{what}");
    check_consistency(&a, &what);
    assert!(!a.qam_hint, "QPSK hinted QAM: {what}");
}

// ---------------------------------------------------------------------------------------
// Re-test of c8a2db1: Br candidates must centre the band on the carrier (qam_off_centre)
// ---------------------------------------------------------------------------------------

/// Bands around a true carrier: symmetric, shifted ±0.3·Br, asymmetric, wide, none.
fn bands(fc: f64, br: f64, sr: f64) -> Vec<(&'static str, Option<(f64, f64)>)> {
    let clip = |a: f64, b: f64| Some((a.max(20.0), b.min(sr / 2.0 - 20.0)));
    vec![
        ("sym", clip(fc - 0.9 * br, fc + 0.9 * br)),
        ("up0.3", clip(fc - 0.6 * br, fc + 1.2 * br)),
        ("down0.3", clip(fc - 1.2 * br, fc + 0.6 * br)),
        ("asym-lo", clip(fc - 0.55 * br, fc + 0.9 * br)),
        ("asym-hi", clip(fc - 0.9 * br, fc + 0.55 * br)),
        ("wide-up", clip(fc - 0.7 * br, fc + 2.0 * br)),
        ("wide", clip(100.0, sr / 2.0 - 100.0)),
        ("none", None),
    ]
}

fn run_band(sig: &Signal, band: Option<(f64, f64)>, br: Option<f64>) -> AutoHarmonics {
    let sel = match band {
        Some((a, b)) => Selection::default().with_freq(a, b),
        None => Selection::default(),
    };
    involution::auto_with(sig, &sel, br, &no_progress).unwrap()
}

/// A band selected asymmetrically (or wide, or none) around a true QAM carrier, clean, 20 dB:
/// RRC QAM-16 / QAM-64 at 11025 / 1200, 9600 / 1800, 22050 / 2400, and rect QAM-16 at 8000 /
/// 2400 (aliased: no clock feature, the centroid rule decides). Wherever the suggestion is
/// n-Ary 4 at the right carrier (±1 Hz) with a QAM line, the note is kept (not
/// `qam_off_centre`). Cases with another result are printed.
#[test]
fn asymmetric_band_around_true_qam_carrier_keeps_the_note() {
    let mut cases = Vec::new();
    for c in [Constellation::Qam16, Constellation::Qam64] {
        for (sr, br, fc) in [
            (11025.0, 1200.0, 1733.0),
            (9600.0, 1800.0, 2333.0),
            (22050.0, 2400.0, 3011.3),
        ] {
            let mut s = Spec::new(c, sr, fc, br);
            s.seed = 6000 + cases.len() as u64;
            cases.push(s);
        }
    }
    let mut r = Spec::new(Constellation::Qam16, 8000.0, 1911.0, 2400.0);
    r.rect = true;
    r.seed = 6100;
    cases.push(r);
    let mut r = Spec::new(Constellation::Qam16, 11025.0, 1733.0, 1200.0);
    r.rect = true;
    r.seed = 6101;
    cases.push(r);
    let jobs: Vec<_> = cases
        .iter()
        .flat_map(|s| {
            bands(s.fc, s.br, s.sr)
                .into_iter()
                .flat_map(move |b| [None, Some(s.br)].map(move |br| (s.clone(), b, br)))
        })
        .collect();
    let sigs: Vec<Signal> = cases.par_iter().map(|s| s.signal()).collect();
    let out: Vec<_> = jobs
        .par_iter()
        .map(|(s, (name, band), br)| {
            let i = cases.iter().position(|c| c.seed == s.seed).unwrap();
            (s, *name, *br, run_band(&sigs[i], *band, *br))
        })
        .collect();
    let mut bad = Vec::new();
    let (mut right, mut kept) = (0, 0);
    for (s, name, br, a) in &out {
        let what = format!("{} band {name} Br {br:?}: {}", s.name(), summary(a));
        check_consistency(a, &what);
        let ok = a.n_ary == Some(4) && a.carrier.is_some_and(|c| (c - s.fc).abs() < 1.0);
        if ok && a.qam_line {
            right += 1;
            if a.qam_hint {
                kept += 1;
            } else {
                bad.push(what.clone());
            }
        } else {
            eprintln!("other: {what}");
        }
    }
    eprintln!(
        "asymmetric bands: {} runs, right carrier with a QAM line {right}, note kept {kept}",
        out.len()
    );
    assert!(
        right * 2 >= out.len(),
        "too few right suggestions to test the rule"
    );
    assert!(bad.is_empty(), "QAM lost the note:\n{}", bad.join("\n"));
}

/// QAM-16 / QAM-64 (RRC, 20 / 25 dB) through four multipath profiles, symmetric and
/// off-centre band selections (shifted ±0.3·Br): wherever the carrier is right (±1 Hz) with
/// a QAM line, the note is kept (the new centring rule measured up to 0.245·Br for QAM
/// through multipath, tolerance 0.35).
#[test]
fn qam_through_multipath_off_centre_band_keeps_the_note() {
    let chs = channels();
    let mut cases = Vec::new();
    for c in [Constellation::Qam16, Constellation::Qam64] {
        for ch in [0usize, 1, 2, 4] {
            for (sr, br, fc) in [(11025.0, 1200.0, 1733.0), (22050.0, 2400.0, 3011.3)] {
                for snr in [20.0, 25.0] {
                    let mut s = Spec::new(c, sr, fc, br);
                    s.channel = chs[ch].1.clone();
                    s.snr = Some(snr);
                    s.seed = 7000 + cases.len() as u64;
                    cases.push((ch, s));
                }
            }
        }
    }
    let out: Vec<_> = cases
        .par_iter()
        .flat_map(|(ch, s)| {
            let sig = s.signal();
            let bs: Vec<_> = bands(s.fc, s.br, s.sr).into_iter().take(3).collect();
            bs.into_iter()
                .map(|(name, b)| (*ch, s.clone(), name, run_band(&sig, b, None)))
                .collect::<Vec<_>>()
        })
        .collect();
    let mut bad = Vec::new();
    let (mut right, mut kept, mut off) = (0, 0, 0);
    for (ch, s, name, a) in &out {
        let what = format!("{} {} band {name}: {}", chs[*ch].0, s.name(), summary(a));
        check_consistency(a, &what);
        off += usize::from(a.qam_off_centre);
        let ok = a.n_ary == Some(4) && a.carrier.is_some_and(|c| (c - s.fc).abs() < 1.0);
        if ok && a.qam_line {
            right += 1;
            if a.qam_hint {
                kept += 1;
            } else {
                bad.push(what.clone());
            }
        } else {
            eprintln!("other: {what}");
        }
        if ok && a.qam_off_centre {
            bad.push(format!("off-centre at the right carrier: {what}"));
        }
    }
    eprintln!(
        "QAM multipath: {} runs, right carrier with a QAM line {right}, note kept {kept}, \
         qam_off_centre {off}",
        out.len()
    );
    assert!(right > 0, "no QAM through multipath got a right suggestion");
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// The fixed bug over 12 more seeds: rect QPSK, 22050 Hz, 2400 Bd, one-symbol echo, no Br:
/// never the QAM note; a suggestion at the wrong carrier Fc − Br/2 (the documented H-4
/// limit) is `qam_off_centre` with the "not centred on its carrier" reason, never High.
#[test]
fn qpsk_echo_wrong_carrier_is_off_centre_across_seeds() {
    let chs = channels();
    let mut s = Spec::new(Constellation::Qpsk, 22050.0, 3011.3, 2400.0);
    s.rect = true;
    s.channel = chs[3].1.clone();
    let out: Vec<_> = (1..=12u64)
        .into_par_iter()
        .flat_map(|k| {
            let mut t = s.clone();
            t.seed = 5000 + k;
            let sig = t.signal();
            let (a, b) = t.band();
            [None, Some((a, b)), Some((a + 300.0, b + 300.0))]
                .into_iter()
                .map(|band| (k, band, run_band(&sig, band, None)))
                .collect::<Vec<_>>()
        })
        .collect();
    let mut off = 0;
    for (k, band, a) in &out {
        let what = format!("seed {k} band {band:?}: {}", summary(a));
        eprintln!("{what}");
        check_consistency(a, &what);
        assert!(!a.qam_hint, "{what}");
        let wrong = a.carrier.is_some_and(|c| (c - s.fc).abs() > 0.25 * s.br);
        if wrong {
            assert_ne!(a.confidence, Some(Confidence::High), "{what}");
            if a.qam_line {
                assert!(a.qam_off_centre, "wrong carrier checked for QAM: {what}");
                off += 1;
            }
        }
    }
    eprintln!("wrong carrier and off-centre: {off} of {}", out.len());
}

/// I/Q record with NaN samples (re or im NaN, and a run): the clean suggestion.
#[test]
fn iq_nan_samples_give_the_clean_suggestion() {
    let mut s = Spec::new(Constellation::Qam16, 11025.0, -1733.0, 1200.0);
    s.complex = true;
    let mut x: Vec<sa_core::Complex32> = match s.samples() {
        Samples::Complex(x) => x.to_vec(),
        Samples::Real(_) => unreachable!(),
    };
    x[10].re = f32::NAN;
    x[777].im = f32::NEG_INFINITY;
    for v in &mut x[30_000..30_500] {
        *v = sa_core::Complex32::new(f32::NAN, f32::NAN);
    }
    let sig = Signal::new(Samples::Complex(x.into()), s.sr, "iq-nan");
    let a = run_band(&sig, Some(s.band()), None);
    let what = summary(&a);
    eprintln!("{what}");
    check_consistency(&a, &what);
    assert_eq!(a.n_ary, Some(4), "{what}");
    assert!(
        a.carrier.is_some_and(|c| (c + 1733.0).abs() < 0.5),
        "{what}"
    );
    assert!(a.qam_hint, "{what}");
    // An all-NaN record: no suggestion, no panic.
    let all = Signal::new(
        Samples::Real(vec![f32::NAN; 22050].into()),
        11025.0,
        "all-nan",
    );
    let a = involution::auto_with(&all, &Selection::default(), None, &no_progress);
    eprintln!("all NaN: {:?}", a.as_ref().map(summary));
    if let Ok(a) = a {
        assert!(a.n_ary.is_none() && !a.qam_hint);
    }
}
