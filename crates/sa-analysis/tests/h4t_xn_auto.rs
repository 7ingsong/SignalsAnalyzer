//! H-4 tester: the automatic n-Ary / carrier suggestion of the X^N search
//! (`involution::auto_with`, Tools ▸ X^N: suggest n-Ary).
//!
//! All signals are generated here (`sa_gen`: shaped PSK / QAM, AWGN, multipath channels);
//! no recordings. Covered:
//!
//! * golden: BPSK / QPSK / PSK-8 at 8000 … 48000 Hz, several Br, non-round carriers, rect and
//!   RRC, clean, with and without the Br given: the right n-Ary, the carrier within 0.1 Hz;
//! * the core invariant (H-4 rule 5): a wrong suggestion is never `High` — a seeded random
//!   sweep over sample rate, Br, Fc, pulse, order, SNR and random multipath channels, with
//!   right / wrong rates;
//! * the original bug: the X² clock line at Br is never an n-Ary;
//! * residual-carrier BPSK / QPSK, I/Q at 0 Hz with and without a DC offset;
//! * MSK / OQPSK (no PSK n-Ary), noise only, a pure tone, very short records (no NaN);
//! * cancellation (`Cancelled`, also late in the X^{2N} look-ups) and monotone progress;
//! * QAM-16 / QAM-64 (n-Ary 4 with the QAM hint, or none);
//! * the documented limits (USER_GUIDE "Known limits of the suggestion"): medium or none,
//!   never high.

use std::ops::ControlFlow;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use rayon::prelude::*;
use sa_analysis::involution::{self, AutoHarmonics, Confidence, RejectReason};
use sa_analysis::ops::OpError;
use sa_core::{Samples, Selection, Signal};
use sa_dsp::no_progress;
use sa_gen::{Constellation, Pulse, ShapedExtra, ShapedParams};

// ---------------------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------------------

/// A signal made exactly as `sa gen` makes it.
fn make(args: &[&str]) -> Signal {
    let spec = sa_gen::GenSpec::parse_args(args).unwrap_or_else(|e| panic!("{args:?}: {e}"));
    let g = sa_gen::generate(&spec, &sa_gen::no_progress).unwrap();
    Signal::new(g.samples, g.sample_rate, "gen")
}

fn summary(a: &AutoHarmonics) -> String {
    format!(
        "n_ary {:?} order {:?} carrier {:?} confidence {:?} qam {}; {}",
        a.n_ary,
        a.order,
        a.carrier,
        a.confidence,
        a.qam_hint,
        a.reasons().join(" | ")
    )
}

/// One shaped linear modulation.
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
    channel: Vec<(f64, (f64, f64))>,
    seed: u64,
}

impl Spec {
    fn new(c: Constellation, rect: bool, sr: f64, fc: f64, br: f64) -> Spec {
        Spec {
            c,
            rect,
            sr,
            fc,
            br,
            dur: 3.0,
            complex: false,
            snr: None,
            channel: Vec::new(),
            seed: 1,
        }
    }

    fn signal(&self) -> Signal {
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
        let x = match self.snr {
            Some(snr) => sa_gen::add_awgn(&x, snr, self.seed.wrapping_add(77)),
            None => x,
        };
        Signal::new(x, self.sr, "h4t")
    }

    /// The H band Fc ± 0.9·Br (clipped to the record's band).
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

    /// The n-Ary a right suggestion gives (QAM: 4).
    fn want(&self) -> u32 {
        match self.c.order() {
            m @ (2 | 4 | 8) => m,
            _ => 4,
        }
    }
}

fn run(s: &Signal, band: Option<(f64, f64)>, br: Option<f64>) -> AutoHarmonics {
    let sel = match band {
        Some((a, b)) => Selection::default().with_freq(a, b),
        None => Selection::default(),
    };
    involution::auto_with(s, &sel, br, &no_progress).unwrap()
}

/// `Some(true)` right n-Ary and carrier within `tol`, `Some(false)` wrong, `None` silent.
fn verdict(a: &AutoHarmonics, want: u32, fc: f64, tol: f64) -> Option<bool> {
    a.n_ary
        .map(|n| n == want && a.carrier.is_some_and(|c| (c - fc).abs() < tol))
}

/// Every float of the result is finite (no NaN / inf leaks out).
fn assert_finite(a: &AutoHarmonics, what: &str) {
    if let Some(c) = a.carrier {
        assert!(c.is_finite(), "{what}: carrier {c}");
    }
    for o in &a.orders {
        if let Some(l) = o.line {
            assert!(
                l.freq_n.is_finite()
                    && l.carrier.is_finite()
                    && l.snr_db.is_finite()
                    && l.share.is_finite()
                    && l.uncertainty.is_finite(),
                "{what}: X^{} line {l:?}",
                o.n
            );
        }
        for c in &o.candidates {
            assert!(
                c.freq_n.is_finite() && c.carrier.is_finite() && c.prominence_db.is_finite(),
                "{what}: X^{} candidate {c:?}",
                o.n
            );
        }
    }
    for r in &a.rejected {
        assert!(
            r.freq_n.is_finite() && r.carrier.is_finite(),
            "{what}: {r:?}"
        );
    }
    for t in &a.tones {
        assert!(t.freq.is_finite() && t.share.is_finite(), "{what}: {t:?}");
    }
    // The JSON of the CLI serializes the whole result: it must not fail on a non-finite value.
    serde_json::to_string(a).unwrap_or_else(|e| panic!("{what}: JSON {e}"));
}

/// SplitMix64: a seeded generator for the random sweep (deterministic across runs).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn range(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.unit()
    }

    fn pick<T: Copy>(&mut self, v: &[T]) -> T {
        v[(self.next() % v.len() as u64) as usize]
    }
}

// ---------------------------------------------------------------------------------------
// Golden
// ---------------------------------------------------------------------------------------

/// Clean BPSK / QPSK / PSK-8 (rect and RRC) at 8000, 11025, 22050, 44100 and 48000 Hz,
/// Br 600 … 2400 Bd, carriers off every grid (not multiples of Br/N), the H band Fc ± 0.9·Br,
/// with and without the Br given: the right n-Ary, the carrier within 0.1 Hz (Measurement
/// of Freq target), not Low.
#[test]
fn golden_clean_psk_across_sample_rates() {
    let mut cases = Vec::new();
    for (sr, br, fc) in [
        (8000.0, 600.0, 1517.3),
        (8000.0, 1200.0, 1873.7),
        (11025.0, 1050.0, 1633.1),
        (11025.0, 2400.0, 1771.9),
        (22050.0, 1800.0, 2137.7),
        (44100.0, 2400.0, 3011.3),
        (48000.0, 1200.0, 1911.7),
        (48000.0, 4800.0, 6123.9),
    ] {
        for c in [
            Constellation::Bpsk,
            Constellation::Qpsk,
            Constellation::Psk8,
        ] {
            for rect in [true, false] {
                let mut s = Spec::new(c, rect, sr, fc, br);
                s.seed = (sr as u64) ^ (br as u64) << 3 ^ u64::from(c.order());
                s.dur = 2.5;
                cases.push(s);
            }
        }
    }
    let out: Vec<(String, bool, f64)> = cases
        .par_iter()
        .flat_map_iter(|s| {
            let sig = s.signal();
            [None, Some(s.br)]
                .into_iter()
                .map(|br| {
                    let a = run(&sig, Some(s.band()), br);
                    let err = a.carrier.map_or(f64::INFINITY, |c| (c - s.fc).abs());
                    let ok = a.n_ary == Some(s.want())
                        && err < 0.1
                        && a.confidence.is_some_and(|c| c >= Confidence::Medium);
                    let what = format!(
                        "M {} {} sr {} Br {} Fc {} given {}: {}",
                        s.c.order(),
                        if s.rect { "rect" } else { "rrc" },
                        s.sr,
                        s.br,
                        s.fc,
                        br.is_some(),
                        summary(&a)
                    );
                    (what, ok, err)
                })
                .collect::<Vec<_>>()
        })
        .collect();
    let mut worst: f64 = 0.0;
    let mut bad = Vec::new();
    for (w, ok, err) in &out {
        if *ok {
            worst = worst.max(*err);
        } else {
            bad.push(w.clone());
        }
    }
    eprintln!(
        "golden: {} of {} right, worst carrier error {worst:.4} Hz",
        out.len() - bad.len(),
        out.len()
    );
    assert!(bad.is_empty(), "not right: {bad:#?}");
}

/// Golden with noise: QPSK and PSK-8 at 15 dB and 10 dB (full-band SNR) at 11025 and 48000 Hz:
/// right, the carrier within 0.5 Hz; never a wrong High.
#[test]
fn golden_noisy_psk() {
    let mut cases = Vec::new();
    for (sr, br, fc) in [(11025.0, 1200.0, 1717.3), (48000.0, 2400.0, 5533.1)] {
        for c in [
            Constellation::Bpsk,
            Constellation::Qpsk,
            Constellation::Psk8,
        ] {
            for snr in [15.0, 10.0] {
                let mut s = Spec::new(c, false, sr, fc, br);
                s.snr = Some(snr);
                s.dur = 4.0;
                s.seed = 40 + u64::from(c.order()) + snr as u64;
                cases.push(s);
            }
        }
    }
    let out: Vec<_> = cases
        .par_iter()
        .map(|s| {
            let a = run(&s.signal(), Some(s.band()), None);
            (
                format!(
                    "M {} sr {} snr {:?}: {}",
                    s.c.order(),
                    s.sr,
                    s.snr,
                    summary(&a)
                ),
                verdict(&a, s.want(), s.fc, 0.5),
                a.confidence,
            )
        })
        .collect();
    for (w, v, c) in &out {
        eprintln!("{w}");
        assert!(
            !(*v == Some(false) && *c == Some(Confidence::High)),
            "wrong High: {w}"
        );
        assert_eq!(*v, Some(true), "{w}");
    }
}

// ---------------------------------------------------------------------------------------
// The core invariant: never a wrong High
// ---------------------------------------------------------------------------------------

/// A random multipath channel: 2–3 paths, delays up to 2 symbols (fractional), gains up to
/// 0.6 with a random phase; the direct path 1.
fn random_channel(rng: &mut Rng) -> Vec<(f64, (f64, f64))> {
    let mut ch = vec![(0.0, (1.0, 0.0))];
    let paths = 1 + (rng.next() % 2) as usize;
    for _ in 0..paths {
        let d = rng.range(0.3, 2.0);
        let g = rng.range(0.1, 0.6);
        let ph = rng.range(0.0, std::f64::consts::TAU);
        ch.push((d, (g * ph.cos(), g * ph.sin())));
    }
    ch
}

/// Seeded random sweep: sample rate (8000 … 48000), Br (300 … 2400), Fc anywhere in the
/// record's band (not on a grid), rect / RRC, BPSK / QPSK / PSK-8 / QAM-16, SNR 12 … 30 dB or
/// clean, no / the generator's / a random multipath channel, the H band Fc ± 0.9·Br or the
/// whole record, the Br given or not. A wrong suggestion is never High; the rates of right
/// and wrong answers are reported and bounded.
#[test]
fn random_sweep_never_wrong_high() {
    const CASES: u64 = 100;
    let cases: Vec<(Spec, bool, bool, &'static str)> = (0..CASES)
        .map(|i| {
            let mut rng = Rng(0xA11CE ^ i.wrapping_mul(0x1234_5678_9ABC));
            let sr: f64 = rng.pick(&[8000.0, 9600.0, 11025.0, 16000.0, 22050.0, 44100.0, 48000.0]);
            let br: f64 = rng.pick(&[300.0, 600.0, 1050.0, 1200.0, 1500.0, 1800.0, 2400.0]);
            let br = if br > 0.3 * sr { 600.0 } else { br };
            let c = rng.pick(&[
                Constellation::Bpsk,
                Constellation::Qpsk,
                Constellation::Psk8,
                Constellation::Qam16,
            ]);
            let rect = rng.next().is_multiple_of(2);
            let lo = 0.9 * br + 100.0;
            let hi = (sr / 2.0 - 0.9 * br - 100.0).min(lo + 6000.0);
            let fc = (rng.range(lo, hi) * 10.0).round() / 10.0;
            let mut s = Spec::new(c, rect, sr, fc, br);
            s.dur = 2.5;
            s.seed = 1000 + i;
            s.snr = match rng.next() % 4 {
                0 => None,
                _ => Some(rng.range(12.0, 30.0)),
            };
            let mp = match rng.next() % 3 {
                0 => "none",
                1 => {
                    s.channel = vec![
                        (0.0, (1.0, 0.0)),
                        (1.0, (0.4 * 0.7f64.cos(), 0.4 * 0.7f64.sin())),
                        (2.0, (-0.2, 0.0)),
                    ];
                    "gen"
                }
                _ => {
                    s.channel = random_channel(&mut rng);
                    "random"
                }
            };
            let given = rng.next().is_multiple_of(2);
            let full_band = rng.next().is_multiple_of(5);
            (s, given, full_band, mp)
        })
        .collect();
    let out: Vec<(String, Option<bool>, Option<Confidence>)> = cases
        .par_iter()
        .map(|(s, given, full_band, mp)| {
            let a = run(
                &s.signal(),
                (!full_band).then(|| s.band()),
                given.then_some(s.br),
            );
            assert_finite(&a, "sweep");
            let what = format!(
                "M {} {} sr {} Br {} Fc {} snr {:?} mp {mp} {:?} given {given} full {full_band} \
                 seed {}: {}",
                s.c.order(),
                if s.rect { "rect" } else { "rrc" },
                s.sr,
                s.br,
                s.fc,
                s.snr.map(|x| (x * 10.0).round() / 10.0),
                s.channel,
                s.seed,
                summary(&a)
            );
            (what, verdict(&a, s.want(), s.fc, 3.0), a.confidence)
        })
        .collect();
    let right = out.iter().filter(|o| o.1 == Some(true)).count();
    let wrong = out.iter().filter(|o| o.1 == Some(false)).count();
    let silent = out.len() - right - wrong;
    let high = out.iter().filter(|o| o.2 == Some(Confidence::High)).count();
    let right_high = out
        .iter()
        .filter(|o| o.1 == Some(true) && o.2 == Some(Confidence::High))
        .count();
    for (w, v, _) in &out {
        if *v != Some(true) {
            eprintln!("{w}");
        }
    }
    eprintln!(
        "random sweep: {} cases, {right} right, {wrong} wrong, {silent} silent; {high} High \
         ({right_high} right)",
        out.len()
    );
    let wrong_high: Vec<&String> = out
        .iter()
        .filter(|o| o.1 == Some(false) && o.2 == Some(Confidence::High))
        .map(|o| &o.0)
        .collect();
    assert!(wrong_high.is_empty(), "wrong and High: {wrong_high:#?}");
    let n = out.len() as f64;
    assert!(right as f64 >= 0.6 * n, "{right} of {n} right");
    assert!(wrong as f64 <= 0.12 * n, "{wrong} of {n} wrong");
    // High must mean something: a good part of the right answers is High.
    assert!(
        right_high as f64 >= 0.2 * right as f64,
        "{right_high} of {right} right High"
    );
}

// ---------------------------------------------------------------------------------------
// The original H-4 bug
// ---------------------------------------------------------------------------------------

/// The X² clock line at Br (and at 2·Br) is never an n-Ary: PSK-8, QPSK and QAM-16 (rect and
/// RRC) at several Br / sample rates, carriers on and off the Br/N grid, the Br given or not.
/// "n-Ary 2" never appears, and where X² had a line at Br it is rejected as a clock line.
#[test]
fn x2_clock_line_at_br_never_becomes_an_n_ary() {
    let mut cases = Vec::new();
    for (sr, br) in [(11025.0, 2400.0), (8000.0, 1200.0), (22050.0, 1800.0)] {
        for c in [
            Constellation::Qpsk,
            Constellation::Psk8,
            Constellation::Qam16,
        ] {
            for rect in [true, false] {
                for fc in [1800.0, 1733.3] {
                    let mut s = Spec::new(c, rect, sr, fc, br);
                    s.snr = Some(20.0);
                    s.seed = 7 + u64::from(c.order());
                    cases.push(s);
                }
            }
        }
    }
    let out: Vec<_> = cases
        .par_iter()
        .flat_map_iter(|s| {
            let sig = s.signal();
            [None, Some(s.br)]
                .into_iter()
                .map(|br| {
                    let a = run(&sig, Some((300.0, 3300.0)), br);
                    (s.clone(), br, a)
                })
                .collect::<Vec<_>>()
        })
        .collect();
    let mut clock_rejected = 0;
    for (s, br, a) in &out {
        let what = format!(
            "M {} {} sr {} Br {} Fc {} given {}: {}",
            s.c.order(),
            if s.rect { "rect" } else { "rrc" },
            s.sr,
            s.br,
            s.fc,
            br.is_some(),
            summary(a)
        );
        eprintln!("{what}");
        assert_ne!(a.n_ary, Some(2), "{what}");
        // No suggestion is a carrier at Br/2 from X² (the clock line at Br).
        assert!(
            !(a.order == Some(2) && a.carrier.is_some_and(|c| (c - s.br / 2.0).abs() < 1.0)),
            "{what}"
        );
        assert_ne!(
            verdict(a, s.want(), s.fc, 3.0).zip(a.confidence),
            Some((false, Confidence::High)),
            "{what}"
        );
        if a.rejected
            .iter()
            .any(|r| r.n == 2 && matches!(r.reason, RejectReason::ClockLine { k: 1, .. }))
        {
            clock_rejected += 1;
        }
    }
    // The clock line at Br is found and rejected in a good part of these records (rect
    // pulses mostly; with RRC 0.35 the X² line at Br is weak or the order is not reached).
    eprintln!(
        "X² clock line at Br rejected in {clock_rejected} of {}",
        out.len()
    );
    assert!(
        clock_rejected * 4 >= out.len(),
        "{clock_rejected} of {}",
        out.len()
    );
}

// ---------------------------------------------------------------------------------------
// Residual carrier, I/Q at 0 Hz
// ---------------------------------------------------------------------------------------

/// BPSK / QPSK with a residual carrier (a tone at Fc, 0.1 … 0.3 of the PSK amplitude): the
/// tone is seen in the plain spectrum, the n-Ary and the carrier are those of the PSK (or no
/// suggestion), never wrong; n-Ary 1 / a tone carrier elsewhere is never given.
#[test]
fn residual_carrier_bpsk_qpsk() {
    let mut cases = Vec::new();
    for (kind, m) in [("2", 2u32), ("4", 4)] {
        for pulse in ["rect", "rrc"] {
            for amp in ["0.03", "0.09"] {
                cases.push((kind, m, pulse, amp));
            }
        }
    }
    cases.par_iter().for_each(|&(kind, m, pulse, amp)| {
        let tone = format!("1717.3:{amp}");
        let s = make(&[
            "psk",
            "--order",
            kind,
            "--pulse",
            pulse,
            "--sr",
            "11025",
            "--freq",
            "1717.3",
            "--baud",
            "1200",
            "--dur",
            "4",
            "--amp",
            "0.3",
            "--snr",
            "25",
            "--add-tone",
            &tone,
        ]);
        for br in [None, Some(1200.0)] {
            let a = run(&s, Some((600.0, 2800.0)), br);
            let what = format!("PSK-{m} {pulse} residual {amp} Br {br:?}: {}", summary(&a));
            eprintln!("{what}");
            assert_finite(&a, &what);
            // 0.09 of 0.3 is ≈ 25 dB over the PSK's spectral density at Fc; 0.03 is near
            // TONE_SNR_DB and need not be found.
            if amp == "0.09" {
                assert!(
                    a.tones.iter().any(|t| (t.freq - 1717.3).abs() < 0.5),
                    "the residual carrier is a tone of the plain spectrum: {what}"
                );
            }
            assert_eq!(verdict(&a, m, 1717.3, 0.1), Some(true), "{what}");
        }
    });
}

/// I/Q records with the carrier at 0 Hz (BPSK / QPSK / PSK-8, RRC): the right n-Ary at 0 Hz
/// (within 0.1 Hz), on the H band ±1100 Hz and on the whole record, the Br given or not. With
/// a DC offset (a tone at 0 Hz, 0.15 of the PSK amplitude) the DC is found as a tone of the
/// plain spectrum and removed; the suggestion is still the right one.
#[test]
fn iq_at_zero_hz_with_and_without_dc_offset() {
    let mut cases = Vec::new();
    for (kind, m) in [("2", 2u32), ("4", 4), ("8", 8)] {
        for dc in [None, Some("0:0.045")] {
            cases.push((kind, m, dc));
        }
    }
    cases.par_iter().for_each(|&(kind, m, dc)| {
        let mut args = vec![
            "psk",
            "--order",
            kind,
            "--pulse",
            "rrc",
            "--complex",
            "--sr",
            "9600",
            "--freq",
            "0",
            "--baud",
            "1200",
            "--dur",
            "4",
            "--amp",
            "0.3",
            "--snr",
            "25",
            "--seed",
            "3",
        ];
        if let Some(d) = dc {
            args.extend(["--add-tone", d]);
        }
        let s = make(&args);
        for (band, br) in [
            (Some((-1100.0, 1100.0)), None),
            (None, None),
            (Some((-1100.0, 1100.0)), Some(1200.0)),
        ] {
            let a = run(&s, band, br);
            let what = format!(
                "I/Q PSK-{m} at 0 Hz dc {dc:?} band {band:?} Br {br:?}: {}",
                summary(&a)
            );
            eprintln!("{what}");
            assert_finite(&a, &what);
            assert_eq!(verdict(&a, m, 0.0, 0.1), Some(true), "{what}");
            if dc.is_some() {
                assert!(
                    a.tones.iter().any(|t| t.removed && t.freq.abs() < 0.1),
                    "the DC offset is a removed tone: {what}"
                );
            }
        }
    });
}

// ---------------------------------------------------------------------------------------
// Not PSK
// ---------------------------------------------------------------------------------------

/// `sa gen msk` / `sa gen psk --order 4 --oqpsk`.
fn msk_or_oqpsk(kind: &str, pulse: &str, sr: f64, br: f64, fc: f64, seed: u32) -> Signal {
    let (r, b, f, sd) = (
        format!("{sr}"),
        format!("{br}"),
        format!("{fc}"),
        seed.to_string(),
    );
    let mut a = if kind == "msk" {
        vec!["msk"]
    } else {
        vec!["psk", "--order", "4", "--oqpsk", "--pulse", pulse]
    };
    a.extend([
        "--sr", &r, "--freq", &f, "--baud", &b, "--dur", "4", "--snr", "25", "--seed", &sd,
    ]);
    make(&a)
}

/// MSK and OQPSK with the H band on the signal (Fc ± Br): no BPSK / PSK-8 from their X² line
/// pair 2·Fc ± Br/2 (MSK) / 2·Fc ± Br (OQPSK). MSK is MSK-like (no n-Ary, the carrier at the
/// pair's centre within 0.1 Hz); OQPSK is MSK-like or, with rect pulses, n-Ary 4 at its
/// carrier (z⁴ of rect OQPSK has the carrier line); never High when wrong.
#[test]
fn msk_and_oqpsk_get_no_psk_n_ary() {
    let mut runs = Vec::new();
    for (sr, br, fc) in [
        (11025.0, 1200.0, 1733.3),
        (22050.0, 2400.0, 4011.0),
        (48000.0, 2400.0, 6011.0),
    ] {
        for (kind, pulse) in [("msk", "-"), ("oqpsk", "rect"), ("oqpsk", "rrc")] {
            runs.push((kind, pulse, sr, br, fc, 2u32));
        }
    }
    let out: Vec<_> = runs
        .par_iter()
        .flat_map_iter(|&(kind, pulse, sr, br, fc, seed)| {
            let s = msk_or_oqpsk(kind, pulse, sr, br, fc, seed);
            [None, Some(br)]
                .into_iter()
                .map(|b| {
                    let a = run(&s, Some((fc - br, fc + br)), b);
                    let what = format!(
                        "{kind} {pulse} sr {sr} Br {br} Fc {fc} seed {seed} given {}: {} msk {:?}",
                        b.is_some(),
                        summary(&a),
                        a.msk_like.map(|p| p.carrier)
                    );
                    (kind, fc, what, a)
                })
                .collect::<Vec<_>>()
        })
        .collect();
    for (kind, fc, what, a) in &out {
        eprintln!("{what}");
        assert_finite(a, what);
        assert!(!matches!(a.n_ary, Some(2 | 3 | 6 | 8)), "{what}");
        if *kind == "msk" {
            assert_eq!(a.n_ary, None, "{what}");
            let p = a.msk_like.expect("MSK-like");
            assert!((p.carrier - fc).abs() < 0.1, "{what}");
        } else if a.n_ary.is_some() {
            assert_eq!(verdict(a, 4, *fc, 0.1), Some(true), "{what}");
        } else {
            let p = a.msk_like.expect("OQPSK: n-Ary 4 or MSK-like");
            assert!((p.carrier - fc).abs() < 0.1, "{what}");
        }
    }
}

/// H-4 finding: rect OQPSK at 48000 Hz on the whole record (no H band) is suggested as BPSK:
/// 2400 Bd, Fc 6011 Hz, seed 1 gives "n-Ary 2 @ 4811.0 Hz, medium" (one line of the OQPSK
/// pair, X² 9622 Hz = 2·Fc − Br, taken alone); 1200 Bd, Fc 5011.7 Hz, seed 1 gives "n-Ary 2 @
/// 12000 Hz, low" (X² line 24000 Hz = sr/2 = 20·Br, outside the signal's band). Expected:
/// MSK-like or n-Ary 4 at Fc, or nothing; never a BPSK.
#[test]
#[ignore = "H-4 bug: rect OQPSK on the full band at 48 kHz is suggested as BPSK (n-Ary 2 @ 4811 / 12000 Hz)"]
fn oqpsk_full_band_is_not_bpsk() {
    for (br, fc) in [(2400.0, 6011.0), (1200.0, 5011.7)] {
        let s = msk_or_oqpsk("oqpsk", "rect", 48000.0, br, fc, 1);
        let a = run(&s, None, None);
        let what = format!("rect OQPSK 48000 Hz {br} Bd Fc {fc}: {}", summary(&a));
        eprintln!("{what}");
        assert!(!matches!(a.n_ary, Some(2 | 8)), "{what}");
        assert_ne!(verdict(&a, 4, fc, 0.1), Some(false), "{what}");
    }
}

/// H-4 finding: two clock lines are taken for an MSK line pair. Clean rect 8-PSK at 44100 Hz,
/// 2400 Bd, Fc 3011.3 Hz (3 s, shaped generator seed 59212, no noise) with the H band Fc ± 0.9·Br, the Br
/// given or not: `msk_like` = the X² lines 2400 Hz (1·Br) and 9600 Hz (4·Br), "carrier"
/// 3000.0 Hz, spacing 7200 Hz = 3·Br (an MSK pair is spaced Br, and with the Br given the
/// spacing contradicts it); no n-Ary, no reason. With noise (seeds 1–3, 25 dB) the same
/// signal gives n-Ary 8 at 3011.3 Hz. Expected: no MSK-like pair from clock lines k·Br; n-Ary
/// 8 at 3011.3 Hz (or none with a reason).
#[test]
#[ignore = "H-4 bug: X² clock lines Br and 4·Br of a rect 8-PSK taken as an MSK pair (carrier 3000 Hz)"]
fn clock_lines_are_not_an_msk_pair() {
    let mut s = Spec::new(Constellation::Psk8, true, 44100.0, 3011.3, 2400.0);
    s.seed = 44100 ^ (2400 << 3) ^ 8;
    let sig = s.signal();
    for br in [None, Some(2400.0)] {
        let a = run(&sig, Some(s.band()), br);
        let what = format!("Br {br:?}: {} msk {:?}", summary(&a), a.msk_like);
        eprintln!("{what}");
        if let Some(p) = a.msk_like {
            let k = |f: f64| f / 2400.0 - (f / 2400.0).round();
            assert!(
                !(k(p.lines.0).abs() < 1e-3 && k(p.lines.1).abs() < 1e-3),
                "MSK pair of clock lines: {what}"
            );
        }
        assert_ne!(verdict(&a, 8, 3011.3, 0.1), Some(false), "{what}");
        assert!(a.n_ary.is_some() || !a.reasons().is_empty(), "{what}");
    }
}

/// White noise (real and I/Q, several sample rates): no n-Ary, with and without a Br; a pure
/// tone with noise (15 and 40 dB, real and I/Q, full record and H band): no n-Ary and the
/// tone listed.
#[test]
fn noise_only_and_pure_tone() {
    let mut noises = Vec::new();
    for sr in ["8000", "11025", "48000"] {
        for complex in [false, true] {
            for seed in ["1", "2"] {
                noises.push((sr, complex, seed));
            }
        }
    }
    noises.par_iter().for_each(|&(sr, complex, seed)| {
        {
            {
                let mut args = vec!["noise", "--sr", sr, "--dur", "2", "--seed", seed];
                if complex {
                    args.push("--complex");
                }
                let s = make(&args);
                let a = run(&s, None, None);
                let what = format!(
                    "noise sr {sr} complex {complex} seed {seed}: {}",
                    summary(&a)
                );
                eprintln!("{what}");
                assert_finite(&a, &what);
                assert_eq!(a.n_ary, None, "{what}");
                assert!(
                    a.reasons().first().is_some_and(|r| r.starts_with("No ")),
                    "{what}"
                );
                // With a Br given (ADP may report a Br on noise) still nothing.
                let b = run(&s, Some((300.0, 3300.0)), Some(1200.0));
                assert_eq!(b.n_ary, None, "noise with Br: {}", summary(&b));
            }
        }
    });
    let mut tones = Vec::new();
    for (sr, f) in [("22050", "2345.6"), ("8000", "1234.5")] {
        for complex in [false, true] {
            // A noiseless tone is `pure_tone_without_noise` (ignored, H-4 bug).
            for snr in ["15", "40"] {
                tones.push((sr, f, complex, snr));
            }
        }
    }
    tones.par_iter().for_each(|&(sr, f, complex, snr)| {
        let mut args = vec!["tone", "--sr", sr, "--freq", f, "--dur", "2"];
        if complex {
            args.push("--complex");
        }
        args.extend(["--snr", snr]);
        let s = make(&args);
        let fz: f64 = f.parse().unwrap();
        for (band, br) in [
            (None, None),
            (None, Some(1200.0)),
            (Some((300.0, 3300.0)), None),
        ] {
            let a = run(&s, band, br);
            let what = format!(
                "tone {f} sr {sr} complex {complex} snr {snr} band {band:?} Br {br:?}: {}",
                summary(&a)
            );
            eprintln!("{what}");
            assert_finite(&a, &what);
            assert_eq!(a.n_ary, None, "{what}");
            assert_eq!(a.confidence, None, "{what}");
            assert!(a.tones.iter().any(|t| (t.freq - fz).abs() < 0.5), "{what}");
        }
    });
}

/// H-4 finding: a noiseless pure tone gets a PSK suggestion from what is left after the tone
/// is subtracted. Real tone, 3 s, no noise, the whole record unless noted:
/// 2345.6 Hz at 22050 Hz → "n-Ary 3 @ 4183.1 Hz, medium" (with Br 1200: "n-Ary 8 @ 2345.57,
/// medium"); 1597 Hz at 11025 Hz → "n-Ary 4 @ 1383.4, low" (H band 300–3300: "n-Ary 4 @
/// 1372.0, medium"); 1234.5 Hz at 8000 Hz → "n-Ary 4 @ 1131.6, low"; I/Q 2345.6 Hz at 22050
/// Hz, H band 300–3300 → "n-Ary 8 @ 2983.1, medium"; I/Q 2345.6 Hz at 22050 Hz, 2 s, whole
/// record → "n-Ary 3 @ 2345.58, medium" (the tone itself, rule 2 not applied). With any
/// noise (15 or 40 dB): none.
/// Expected: no n-Ary (a tone is no PSK), as for a noisy tone.
#[test]
#[ignore = "H-4 bug: a noiseless pure tone is suggested as PSK-3/4/8 (e.g. n-Ary 3 @ 4183 Hz medium)"]
fn pure_tone_without_noise() {
    for (sr, f, complex, band, br, dur) in [
        ("22050", "2345.6", false, None, None, "3"),
        ("22050", "2345.6", false, None, Some(1200.0), "3"),
        ("11025", "1597", false, None, None, "3"),
        ("11025", "1597", false, Some((300.0, 3300.0)), None, "3"),
        ("8000", "1234.5", false, None, None, "3"),
        ("22050", "2345.6", true, Some((300.0, 3300.0)), None, "3"),
        ("22050", "2345.6", true, None, None, "2"),
    ] {
        let mut args = vec!["tone", "--sr", sr, "--freq", f, "--dur", dur];
        if complex {
            args.push("--complex");
        }
        let a = run(&make(&args), band, br);
        let what = format!(
            "tone {f} sr {sr} {dur} s complex {complex} band {band:?} Br {br:?}: {}",
            summary(&a)
        );
        eprintln!("{what}");
        assert_eq!(a.n_ary, None, "{what}");
    }
}

// ---------------------------------------------------------------------------------------
// Edge cases
// ---------------------------------------------------------------------------------------

/// Very short records (1 … 2048 samples), a zero-length and a one-sample V selection, an
/// all-zero record, silence with a Br given, a selection at the very end: an `Ok` without
/// NaN or an `Invalid` error, never a panic.
#[test]
fn very_short_records_and_degenerate_selections() {
    let base = make(&[
        "psk", "--order", "4", "--sr", "8000", "--freq", "1717", "--baud", "1200", "--dur", "1",
        "--snr", "20",
    ]);
    let all: Vec<f32> = match &base.samples {
        Samples::Real(x) => x.to_vec(),
        Samples::Complex(_) => unreachable!(),
    };
    let check =
        |s: &Signal, sel: &Selection, br: Option<f64>, what: &str| match involution::auto_with(
            s,
            sel,
            br,
            &no_progress,
        ) {
            Ok(a) => {
                eprintln!("{what}: {}", summary(&a));
                assert_finite(&a, what);
            }
            Err(OpError::Invalid(m)) => eprintln!("{what}: Invalid({m})"),
            Err(e) => panic!("{what}: {e:?}"),
        };
    for n in [1usize, 2, 7, 16, 64, 255, 256, 1000, 2048] {
        let s = Signal::new(Samples::Real(all[..n].to_vec().into()), 8000.0, "short");
        for br in [None, Some(1200.0)] {
            check(
                &s,
                &Selection::default(),
                br,
                &format!("{n} samples Br {br:?}"),
            );
            check(
                &s,
                &Selection::default().with_freq(500.0, 3000.0),
                br,
                &format!("{n} samples band Br {br:?}"),
            );
        }
        // I/Q of the same length.
        let iq: Vec<sa_core::Complex32> = all[..n]
            .iter()
            .map(|&x| sa_core::Complex32::new(x, -x))
            .collect();
        let s = Signal::new(Samples::Complex(iq.into()), 8000.0, "short-iq");
        check(&s, &Selection::default(), None, &format!("{n} I/Q samples"));
    }
    let len = all.len();
    for (a, b) in [
        (0usize, 0usize),
        (100, 100),
        (100, 101),
        (len - 1, len),
        (len - 300, len),
    ] {
        check(
            &base,
            &Selection::default().with_time(a, b),
            None,
            &format!("V selection {a}..{b}"),
        );
    }
    // Silence and DC only.
    for (name, v) in [("silence", 0.0f32), ("dc", 0.25)] {
        let s = Signal::new(Samples::Real(vec![v; 16000].into()), 8000.0, name);
        for br in [None, Some(1200.0)] {
            let r = involution::auto_with(&s, &Selection::default(), br, &no_progress);
            match r {
                Ok(a) => {
                    eprintln!("{name} Br {br:?}: {}", summary(&a));
                    assert_finite(&a, name);
                    assert_eq!(a.n_ary, None, "{name}: {}", summary(&a));
                }
                Err(OpError::Invalid(m)) => eprintln!("{name}: Invalid({m})"),
                Err(e) => panic!("{name}: {e:?}"),
            }
        }
    }
    // A non-finite or absurd Br is ignored (as no Br), not a panic.
    for br in [f64::NAN, f64::INFINITY, -1200.0, 0.0, 0.5] {
        let a = involution::auto_with(
            &base,
            &Selection::default().with_freq(500.0, 3000.0),
            Some(br),
            &no_progress,
        )
        .unwrap();
        let b = run(&base, Some((500.0, 3000.0)), None);
        assert_eq!(a.n_ary, b.n_ary, "Br {br}");
        assert_eq!(a.carrier, b.carrier, "Br {br}");
        assert_finite(&a, "absurd Br");
    }
}

/// Cancellation: a progress callback that stops after k calls returns `Cancelled` for every
/// k up to the last call, including the late X^{2N} look-ups; the reported progress is
/// monotone and within 0…1.
#[test]
fn cancellation_and_monotone_progress() {
    let mut s = Spec::new(Constellation::Psk8, true, 11025.0, 1800.0, 2400.0);
    s.snr = Some(20.0);
    s.dur = 2.0;
    let sig = s.signal();
    let sel = Selection::default().with_freq(300.0, 3300.0);
    // A full run: record the progress.
    let seen = Mutex::new(Vec::<f32>::new());
    let rec = |x: f32| {
        seen.lock().unwrap().push(x);
        ControlFlow::Continue(())
    };
    let full = involution::auto_with(&sig, &sel, None, &rec).unwrap();
    let seen = seen.into_inner().unwrap();
    eprintln!(
        "{} progress calls, first {:?} last {:?}; {}",
        seen.len(),
        seen.first(),
        seen.last(),
        summary(&full)
    );
    assert!(seen.len() >= 8, "{seen:?}");
    for w in seen.windows(2) {
        assert!(w[1] >= w[0], "progress goes back: {} → {}", w[0], w[1]);
    }
    assert!(seen.iter().all(|x| (0.0..=1.0).contains(x)), "{seen:?}");
    assert_eq!(seen.last().copied(), Some(1.0));
    // The PSK-8 confirmation needs X^16: the run reaches past the X^8 stage.
    assert_eq!(full.n_ary, Some(8), "{}", summary(&full));
    let total = seen.len();
    // Stop at several points, the last ones included (X^{2N} look-ups, after the orders).
    let mut ks: Vec<usize> = vec![1, 2, 3, total / 4, total / 2, 3 * total / 4];
    ks.extend((total.saturating_sub(4))..total);
    ks.sort_unstable();
    ks.dedup();
    for k in ks.into_iter().filter(|&k| k >= 1) {
        let calls = AtomicUsize::new(0);
        let stop = |_: f32| {
            if calls.fetch_add(1, Ordering::SeqCst) + 1 >= k {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        };
        let r = involution::auto_with(&sig, &sel, None, &stop);
        let n = calls.load(Ordering::SeqCst);
        match r {
            Err(OpError::Cancelled) => {}
            // The last few calls are the closing ticks of the last X^{2N} look-up (its line
            // analysis does not poll) and the final 1.0: the finished result may be returned.
            Ok(a) if k + 4 >= total => {
                eprintln!("k = {k} of {total} (closing ticks): Ok");
                assert_eq!(a.n_ary, full.n_ary);
                assert_eq!(a.carrier, full.carrier);
            }
            other => panic!(
                "stop at call {k} of {total}: {:?} after {n} calls",
                other.map(|a| summary(&a))
            ),
        }
        // It stops promptly: a cancelled X^{2N} look-up is returned after the order's rules,
        // so a few calls may follow the Break, not a whole order.
        eprintln!("stop at call {k} of {total}: {n} calls");
        assert!(n <= k + 12, "stop at call {k}: {n} calls");
    }
    // Cancelled with the Br given as well.
    let stop_now = |_: f32| ControlFlow::Break(());
    assert!(matches!(
        involution::auto_with(&sig, &sel, Some(2400.0), &stop_now),
        Err(OpError::Cancelled)
    ));
}

// ---------------------------------------------------------------------------------------
// QAM
// ---------------------------------------------------------------------------------------

/// QAM-16 and QAM-64 (RRC, clean and through multipath): n-Ary 4 with the QAM hint at the
/// right carrier, or no suggestion; never a PSK-8 / BPSK, never wrong High.
#[test]
fn qam16_and_qam64_as_documented() {
    let mut cases = Vec::new();
    for c in [Constellation::Qam16, Constellation::Qam64] {
        for (sr, br, fc) in [
            (8000.0, 1200.0, 1817.7),
            (11025.0, 1500.0, 1733.3),
            (48000.0, 2400.0, 5511.1),
        ] {
            for mp in [false, true] {
                let mut s = Spec::new(c, false, sr, fc, br);
                s.snr = Some(30.0);
                s.dur = 4.0;
                s.seed = 300 + u64::from(c.order());
                if mp {
                    s.channel = vec![(0.0, (1.0, 0.0)), (0.7, (0.4, 0.2)), (1.6, (-0.2, 0.1))];
                }
                cases.push(s);
            }
        }
    }
    let out: Vec<_> = cases
        .par_iter()
        .map(|s| {
            let a = run(&s.signal(), Some(s.band()), Some(s.br));
            (s.clone(), a)
        })
        .collect();
    let mut right = 0;
    for (s, a) in &out {
        let what = format!(
            "QAM-{} sr {} Br {} Fc {} mp {}: {}",
            s.c.order(),
            s.sr,
            s.br,
            s.fc,
            !s.channel.is_empty(),
            summary(a)
        );
        eprintln!("{what}");
        assert_finite(a, &what);
        let v = verdict(a, 4, s.fc, 0.5);
        assert_ne!(v, Some(false), "{what}");
        if v == Some(true) {
            right += 1;
            assert!(a.qam_hint, "QAM is hinted: {what}");
        }
    }
    assert!(right * 2 >= out.len(), "{right} of {} right", out.len());
}

// ---------------------------------------------------------------------------------------
// The documented limits
// ---------------------------------------------------------------------------------------

/// USER_GUIDE "Known limits of the suggestion", and the reviewer's extra case: each gives
/// Medium (or Low) or no suggestion, never High. Observed here (4 s, 20 dB): 24000 Hz 1800 Bd
/// 1875 Hz "6 @ 2200, medium" and 9600 Hz 1133 Hz multipath, Br given "4 @ 1950, medium" (as
/// documented); 2400 Bd at 1500 / 2100 Hz none (as documented); rect QPSK 8000 Hz 1800 Bd
/// 1550 Hz multipath on 300–3300 Hz "8 @ 1550, medium" (the guide says none; none only on the
/// whole record); the reviewer's case 8 @ 1390 medium here (its "6 @ 1603" was not
/// reproduced with `sa gen` settings).
#[test]
fn documented_limits_are_medium_or_none_never_high() {
    // (description, args, band, Br given, expected n-Ary)
    struct L {
        what: &'static str,
        args: Vec<&'static str>,
        band: (f64, f64),
        br: Option<f64>,
        want: u32,
        fc: f64,
    }
    let psk8 = |sr, fc, br, mp: bool| {
        let mut v = vec![
            "psk", "--order", "8", "--pulse", "rect", "--sr", sr, "--freq", fc, "--baud", br,
            "--dur", "4", "--amp", "0.3", "--snr", "20",
        ];
        if mp {
            v.push("--multipath");
        }
        v
    };
    let mut limits = vec![
        L {
            what: "8-PSK 24000 Hz 1800 Bd 1875 Hz (weak aliasing)",
            args: psk8("24000", "1875", "1800", false),
            band: (300.0, 3300.0),
            br: None,
            want: 8,
            fc: 1875.0,
        },
        L {
            what: "8-PSK 9600 Hz 1800 Bd 1133 Hz multipath",
            args: psk8("9600", "1133", "1800", true),
            band: (50.0, 2753.0),
            br: Some(1800.0),
            want: 8,
            fc: 1133.0,
        },
        L {
            what: "rect QPSK 8000 Hz 1800 Bd 1550 Hz multipath",
            args: vec![
                "psk",
                "--order",
                "4",
                "--pulse",
                "rect",
                "--sr",
                "8000",
                "--freq",
                "1550",
                "--baud",
                "1800",
                "--dur",
                "4",
                "--amp",
                "0.3",
                "--snr",
                "20",
                "--multipath",
            ],
            band: (300.0, 3300.0),
            br: None,
            want: 4,
            fc: 1550.0,
        },
        L {
            what: "8-PSK 2400 Bd 11025 Hz 1500 Hz (300-3300)",
            args: psk8("11025", "1500", "2400", false),
            band: (300.0, 3300.0),
            br: None,
            want: 8,
            fc: 1500.0,
        },
        L {
            what: "8-PSK 2400 Bd 11025 Hz 2100 Hz (300-3300)",
            args: psk8("11025", "2100", "2400", false),
            band: (300.0, 3300.0),
            br: None,
            want: 8,
            fc: 2100.0,
        },
        L {
            what: "QPSK multipath (weak line: probably QAM)",
            args: vec![
                "psk",
                "--order",
                "4",
                "--pulse",
                "rrc",
                "--sr",
                "11025",
                "--freq",
                "1733",
                "--baud",
                "1200",
                "--dur",
                "4",
                "--amp",
                "0.3",
                "--snr",
                "20",
                "--multipath",
            ],
            band: (300.0, 3300.0),
            br: Some(1200.0),
            want: 4,
            fc: 1733.0,
        },
    ];
    // The reviewer's case: rect PSK-8, 11025 Hz, 1500 Bd, Fc 1390, clean, Br given
    // ("6 @ 1603 Medium" at review time).
    limits.push(L {
        what: "reviewer: rect 8-PSK 11025 Hz 1500 Bd 1390 Hz clean, Br given",
        args: vec![
            "psk", "--order", "8", "--pulse", "rect", "--sr", "11025", "--freq", "1390", "--baud",
            "1500", "--dur", "4", "--amp", "0.3",
        ],
        band: (300.0, 3300.0),
        br: Some(1500.0),
        want: 8,
        fc: 1390.0,
    });
    limits.par_iter().for_each(|l| {
        let s = make(&l.args);
        let mut brs = vec![l.br];
        if l.br.is_some() {
            brs.push(None);
        }
        for br in brs {
            let a = run(&s, Some(l.band), br);
            let v = verdict(&a, l.want, l.fc, 3.0);
            let what = format!("{} (Br {br:?}): right {v:?}; {}", l.what, summary(&a));
            eprintln!("{what}");
            assert_finite(&a, &what);
            if v != Some(true) {
                assert_ne!(a.confidence, Some(Confidence::High), "{what}");
            }
        }
    });
    // The reviewer's case through the shaped generator: of 32 seeds / durations, 3 s seed 13
    // on the H band 300–3300 Hz with the Br given is "4 @ 1051.67, medium" (all others 8 @
    // 1390). Wrong, so never High.
    let mut s = Spec::new(Constellation::Psk8, true, 11025.0, 1390.0, 1500.0);
    s.seed = 13;
    let a = run(&s.signal(), Some((300.0, 3300.0)), Some(1500.0));
    let v = verdict(&a, 8, 1390.0, 3.0);
    let what = format!(
        "shaped rect 8-PSK 11025/1500/1390 seed 13: right {v:?}; {}",
        summary(&a)
    );
    eprintln!("{what}");
    if v != Some(true) {
        assert_ne!(a.confidence, Some(Confidence::High), "{what}");
    }
}
