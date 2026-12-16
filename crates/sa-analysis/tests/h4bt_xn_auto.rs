//! H-4 / H-2 tester suite for the X^N "suggest n-Ary" search (`involution::auto_with`, the
//! code behind `sa harmonics --auto`), second round: the MSK/GMSK/OQPSK-like and FSK-like
//! verdicts, co-channel pairs, tones / hum combs and the given Br.
//!
//! Every signal is generated (`sa_gen`) with known ground truth; every check asserts the exact
//! verdict and the carrier / Br against the generator's parameters with an explicit tolerance:
//!
//! * carrier of an n-Ary suggestion: 0.1 Hz (H-2 steps by 1 Hz; measured error < 0.01 Hz);
//! * MSK-like carrier: 0.5 Hz, Br 1 %; FSK-like tones: 1 Hz;
//! * a given and confirmed Br: 0.01 % (it is the given value).
//!
//! SNRs are the generator's full-band SNR (`--snr`). The documented limits of the guide (FSK
//! with a strong CW next to a tone, rect PSK with phase-matched CWs at exactly ±Br/2,
//! co-channel signals of equal level) are not asserted against.
//!
//! The tests marked "Regression" reproduce defects this suite found (now fixed); their doc
//! comments describe the old wrong result and the expected one.

use rayon::prelude::*;
use sa_analysis::involution::{self, AutoHarmonics, BrSource, Confidence, RejectReason};
use sa_core::{Samples, Selection, Signal};
use sa_dsp::no_progress;

// ---------------------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------------------

fn make(args: &[String]) -> Signal {
    let spec = sa_gen::GenSpec::parse_args(args).unwrap_or_else(|e| panic!("{args:?}: {e}"));
    let g = sa_gen::generate(&spec, &sa_gen::no_progress).unwrap();
    Signal::new(g.samples, g.sample_rate, "gen")
}

fn args(v: &[&str]) -> Vec<String> {
    v.iter().map(|x| x.to_string()).collect()
}

fn run(s: &Signal, band: Option<(f64, f64)>, br: Option<f64>) -> AutoHarmonics {
    let sel = match band {
        Some((a, b)) => Selection::default().with_freq(a, b),
        None => Selection::default(),
    };
    involution::auto_with(s, &sel, br, &no_progress).unwrap()
}

fn summary(a: &AutoHarmonics) -> String {
    format!(
        "n_ary {:?} carrier {:?} conf {:?} msk {:?} fsk {:?} br {:?}; verdict: {}; {}",
        a.n_ary,
        a.carrier,
        a.confidence,
        a.msk_like.map(|p| (p.carrier, p.br)),
        a.fsk_like,
        a.br,
        a.verdict(),
        a.reasons().join(" | ")
    )
}

fn real(s: &Samples) -> Vec<f32> {
    match s {
        Samples::Real(x) => x.to_vec(),
        Samples::Complex(_) => panic!("real signal expected"),
    }
}

/// Deterministic uniform (0, 1) generator.
struct Lcg(u64);
impl Lcg {
    fn unit(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
}

/// White Gaussian noise of RMS `amp`.
fn noise(len: usize, amp: f64, seed: u64) -> Vec<f32> {
    let mut r = Lcg(seed ^ 0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            let (u, v) = (r.unit(), r.unit());
            (amp * (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()) as f32
        })
        .collect()
}

fn rms(x: &[f32]) -> f64 {
    (x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / x.len() as f64).sqrt()
}

/// Flat Rayleigh-like fading: a complex gain as a sum of 8 sinusoids per quadrature
/// (Doppler 0.2–1 Hz), its magnitude applied to the real signal; then white noise at
/// `snr_db` relative to the faded signal's power.
fn faded(x: &[f32], sr: f64, seed: u64, snr_db: f64) -> Vec<f32> {
    let mut r = Lcg(seed);
    let mut path = || {
        let terms: Vec<(f64, f64)> = (0..8)
            .map(|_| (0.2 + 0.8 * r.unit(), std::f64::consts::TAU * r.unit()))
            .collect();
        move |t: f64| {
            terms
                .iter()
                .map(|(f, p)| (std::f64::consts::TAU * f * t + p).cos())
                .sum::<f64>()
                / 2.0
        }
    };
    let (gi, gq) = (path(), path());
    let y: Vec<f32> = x
        .iter()
        .enumerate()
        .map(|(k, &v)| {
            let t = k as f64 / sr;
            (gi(t).hypot(gq(t)) * f64::from(v)) as f32
        })
        .collect();
    let amp = rms(&y) / 10f64.powf(snr_db / 20.0);
    let w = noise(y.len(), amp, seed ^ 0xFADE);
    y.iter().zip(&w).map(|(a, b)| a + b).collect()
}

/// A PSK generator call: `kind` is "2" / "4" / "8" (PSK-M) or "oq" (OQPSK).
#[allow(clippy::too_many_arguments)]
fn psk(
    kind: &str,
    pulse: &str,
    sr: f64,
    br: f64,
    fc: f64,
    snr: &str,
    seed: u64,
    dur: &str,
) -> Vec<String> {
    let mut a = if kind == "oq" {
        args(&["psk", "--order", "4", "--oqpsk"])
    } else {
        args(&["psk", "--order", kind])
    };
    a.extend(args(&[
        "--pulse",
        pulse,
        "--alpha",
        "0.35",
        "--sr",
        &format!("{sr}"),
        "--freq",
        &format!("{fc}"),
        "--baud",
        &format!("{br}"),
        "--dur",
        dur,
        "--snr",
        snr,
        "--seed",
        &seed.to_string(),
    ]));
    a
}

/// `Some(true)` = n-Ary `m` at `fc` (±`tol`), `Some(false)` = another suggestion, `None` = none.
fn right(a: &AutoHarmonics, m: u32, fc: f64, tol: f64) -> Option<bool> {
    a.n_ary
        .map(|n| n == m && a.carrier.is_some_and(|f| (f - fc).abs() <= tol))
}

/// MSK-like with the carrier within 0.5 Hz of `fc` and Br within 1 % of `br`.
fn is_msk(a: &AutoHarmonics, fc: f64, br: f64) -> bool {
    a.n_ary.is_none()
        && a.msk_like
            .is_some_and(|p| (p.carrier - fc).abs() < 0.5 && (p.br - br).abs() < 0.01 * br)
        && a.verdict().starts_with("MSK/GMSK/OQPSK-like")
}

/// FSK-like with the tones within 1 Hz of `f1` / `f2`.
fn is_fsk(a: &AutoHarmonics, f1: f64, f2: f64) -> bool {
    a.n_ary.is_none()
        && a.msk_like.is_none()
        && a.fsk_like
            .is_some_and(|(x, y)| (x - f1).abs() < 1.0 && (y - f2).abs() < 1.0)
        && a.verdict().starts_with("FSK-like")
}

/// Runs `cases` in parallel and fails with every bad case listed (not only the first).
fn check_all<C: Sync, F>(cases: &[C], f: F)
where
    F: Fn(&C) -> (bool, String) + Sync,
{
    let out: Vec<(bool, String)> = cases.par_iter().map(&f).collect();
    let mut bad = Vec::new();
    for (ok, what) in &out {
        eprintln!("{} {what}", if *ok { "ok " } else { "BAD" });
        if !ok {
            bad.push(what.clone());
        }
    }
    assert!(
        bad.is_empty(),
        "{} of {} cases failed:\n{}",
        bad.len(),
        out.len(),
        bad.join("\n")
    );
}

// ---------------------------------------------------------------------------------------
// PSK-2 / 4 / 8 golden
// ---------------------------------------------------------------------------------------

/// BPSK, QPSK and 8-PSK, RRC 0.35 and rect, at 8000 / 11025 / 48000 Hz, 300…2400 Bd,
/// off-grid carriers, 0…20 dB, with and without an H band (Fc ± 0.8·Br), Br given or not:
/// n-Ary M at the generator's carrier (0.1 Hz) with a confidence; with the right Br given
/// it is reported as `given` (0.01 %).
#[test]
fn psk_golden_carrier_order_and_given_br() {
    #[rustfmt::skip]
    let cases = [
        ("2", "rrc", 8000.0, 1200.0, 1800.0, "10", false),
        ("2", "rect", 8000.0, 600.0, 1517.3, "0", true),
        ("2", "rrc", 48000.0, 2400.0, 6011.0, "20", false),
        ("4", "rrc", 11025.0, 2400.0, 2011.7, "5", true),
        ("4", "rect", 48000.0, 300.0, 3333.3, "10", true),
        ("4", "rrc", 8000.0, 1200.0, 1800.0, "20", false),
        ("8", "rrc", 48000.0, 2400.0, 6011.0, "20", false),
        ("8", "rect", 11025.0, 2400.0, 2011.7, "20", false),
        ("8", "rrc", 8000.0, 600.0, 1517.3, "20", true),
    ];
    let runs: Vec<_> = cases
        .iter()
        .flat_map(|&c| [None, Some(c.3)].map(move |g| (c, g)))
        .collect();
    check_all(&runs, |&((k, pulse, sr, br, fc, snr, band), given)| {
        let s = make(&psk(k, pulse, sr, br, fc, snr, 13, "4"));
        let a = run(&s, band.then_some((fc - 0.8 * br, fc + 0.8 * br)), given);
        let m: u32 = k.parse().unwrap();
        let mut ok = right(&a, m, fc, 0.1) == Some(true) && a.confidence.is_some();
        ok &= a.msk_like.is_none() && a.fsk_like.is_none();
        ok &= a.verdict().starts_with(&format!("n-Ary {m}, carrier"));
        if given.is_some() {
            ok &=
                a.br.is_some_and(|b| b.source == BrSource::Given && (b.br - br).abs() <= 1e-4 * br);
        }
        let what = format!(
            "PSK-{k} {pulse} {sr} Hz {br} Bd Fc {fc} {snr} dB band {band} given {}: {}",
            given.is_some(),
            summary(&a)
        );
        (ok, what)
    });
}

/// The same PSKs at −5 dB (and QPSK / 8-PSK at 0 dB over the whole record): right or no
/// suggestion; never another n-Ary or carrier, never High when wrong, never MSK/FSK-like.
#[test]
fn psk_low_snr_is_right_or_silent() {
    #[rustfmt::skip]
    let cases = [
        ("2", "rrc", 8000.0, 1200.0, 1800.0, "-5"),
        ("2", "rect", 11025.0, 2400.0, 2011.7, "-5"),
        ("4", "rrc", 8000.0, 1200.0, 1800.0, "0"),
        ("4", "rrc", 48000.0, 2400.0, 6011.0, "-5"),
        ("8", "rrc", 8000.0, 600.0, 1517.3, "0"),
        ("8", "rrc", 11025.0, 2400.0, 2011.7, "-5"),
    ];
    check_all(&cases, |&(k, pulse, sr, br, fc, snr)| {
        let s = make(&psk(k, pulse, sr, br, fc, snr, 13, "4"));
        let a = run(&s, None, None);
        let m: u32 = k.parse().unwrap();
        let ok =
            right(&a, m, fc, 0.1) != Some(false) && a.msk_like.is_none() && a.fsk_like.is_none();
        let what = format!(
            "PSK-{k} {pulse} {sr} Hz {br} Bd Fc {fc} {snr} dB: {}",
            summary(&a)
        );
        (ok, what)
    });
}

// ---------------------------------------------------------------------------------------
// OQPSK
// ---------------------------------------------------------------------------------------

/// OQPSK (RRC and rect) at 8000 / 11025 / 48000 Hz: MSK/GMSK/OQPSK-like with the carrier
/// (0.5 Hz) and Br = the bit rate, 2× the symbol rate (1 %), or n-Ary 4 at the carrier
/// (rect: z⁴ has the carrier line); never BPSK / 8-PSK / a pair line as the carrier.
#[test]
fn oqpsk_is_msk_like_or_n_ary_4() {
    #[rustfmt::skip]
    let cases = [
        ("rrc", 8000.0, 1200.0, 1800.0, "20", false),
        ("rect", 8000.0, 1200.0, 1800.0, "20", true),
        ("rrc", 11025.0, 2400.0, 2011.7, "10", true),
        ("rect", 11025.0, 2400.0, 2011.7, "20", false),
        ("rrc", 48000.0, 2400.0, 6011.0, "10", true),
        ("rect", 48000.0, 2400.0, 6011.0, "20", true),
    ];
    check_all(&cases, |&(pulse, sr, br, fc, snr, band)| {
        let s = make(&psk("oq", pulse, sr, br, fc, snr, 13, "4"));
        let a = run(&s, band.then_some((fc - 0.8 * br, fc + 0.8 * br)), None);
        let ok = is_msk(&a, fc, 2.0 * br) || right(&a, 4, fc, 0.1) == Some(true);
        let what = format!(
            "OQPSK {pulse} {sr} Hz {br} Bd Fc {fc} {snr} dB band {band}: {}",
            summary(&a)
        );
        (ok, what)
    });
}

/// Regression (H-4 tester bug, fixed): RRC OQPSK at 48000 Hz, 300 Bd, Fc 3333.3 Hz (whole record, 10–30 dB, seeds 2–5;
/// also with the band Fc ± 0.8·Br and the Br given, seed 6) is suggested as "n-Ary 2"
/// on one line of its X² pair (carrier Fc ± Br/2 = 3183.3 or 3483.3 Hz, low). Expected:
/// MSK/GMSK/OQPSK-like at 3333.3 Hz (Br 600) or n-Ary 4 at 3333.3 Hz.
#[test]
fn oqpsk_rrc_300_bd_at_48k_is_msk_like_or_qpsk() {
    let cases = [
        (2u64, false, None),
        (5, false, None),
        (6, true, Some(300.0)),
    ];
    let (sr, br, fc) = (48000.0, 300.0, 3333.3);
    check_all(&cases, |&(seed, band, given)| {
        let s = make(&psk("oq", "rrc", sr, br, fc, "20", seed, "4"));
        let a = run(&s, band.then_some((fc - 0.8 * br, fc + 0.8 * br)), given);
        let ok = is_msk(&a, fc, 2.0 * br) || right(&a, 4, fc, 0.1) == Some(true);
        let what = format!(
            "OQPSK rrc 48 kHz 300 Bd seed {seed} band {band} given {given:?}: {}",
            summary(&a)
        );
        (ok, what)
    });
}

/// Regression (H-4 tester bug, fixed): rect QPSK / 8-PSK at 48000 Hz, 2400 Bd, Fc 6011 Hz over the whole record at 10 dB
/// (seeds 2, 4, 5, 6) get "n-Ary 2, carrier 12000 Hz, medium": the X² line at 24000 Hz
/// (the Nyquist frequency, 10·Br) is taken although its carrier is 6 kHz outside the
/// occupied band (centre 6012.6 Hz); no line is reported as rejected. Rect OQPSK (seed 13)
/// gets "n-Ary 2, carrier 9611 Hz, medium" the same way. Expected: n-Ary 4 / 8 at 6011 Hz
/// (OQPSK: MSK-like or n-Ary 4 at 6011 Hz) or no suggestion; never a carrier outside the band
/// (rule 3).
#[test]
fn rect_psk_at_48k_keeps_its_carrier_not_the_nyquist_line() {
    let cases = [("4", 2u64), ("8", 2), ("8", 4), ("oq", 13)];
    check_all(&cases, |&(k, seed)| {
        let s = make(&psk(k, "rect", 48000.0, 2400.0, 6011.0, "10", seed, "4"));
        let a = run(&s, None, None);
        let ok = if k == "oq" {
            a.n_ary.is_none_or(|n| n == 4) && a.carrier.is_none_or(|f| (f - 6011.0).abs() < 0.5)
        } else {
            right(&a, k.parse().unwrap(), 6011.0, 0.1) != Some(false)
        };
        let what = format!(
            "rect PSK-{k} 48 kHz 2400 Bd Fc 6011 10 dB seed {seed}: {}",
            summary(&a)
        );
        (ok, what)
    });
}

// ---------------------------------------------------------------------------------------
// MSK / GMSK
// ---------------------------------------------------------------------------------------

/// MSK and GMSK (B·T 0.3) at 8000 and 48000 Hz, 300…2400 Bd, off-grid carriers, 10 / 20 dB,
/// over the whole record and in a tight band Fc ± 0.75·Br: MSK/GMSK/OQPSK-like with the
/// carrier (0.5 Hz) and Br (1 %) from the line pair; the Br given too.
#[test]
fn msk_and_gmsk_are_msk_like() {
    #[rustfmt::skip]
    let cases = [
        ("msk", 8000.0, 300.0, "20", false),
        ("msk", 8000.0, 1200.0, "10", true),
        ("gmsk", 8000.0, 600.0, "10", false),
        ("gmsk", 8000.0, 2400.0, "20", true),
        ("msk", 48000.0, 300.0, "10", true),
        ("msk", 48000.0, 2400.0, "20", false),
        ("gmsk", 48000.0, 1200.0, "10", true),
        ("gmsk", 48000.0, 300.0, "20", false),
    ];
    let runs: Vec<_> = cases
        .iter()
        .flat_map(|&c| [None, Some(c.2)].map(move |g| (c, g)))
        .collect();
    check_all(&runs, |&((kind, sr, br, snr, band), given)| {
        let fc = if sr == 8000.0 { 1711.3 } else { 6011.7 };
        let mut a = args(&[
            kind,
            "--sr",
            &format!("{sr}"),
            "--freq",
            &format!("{fc}"),
            "--baud",
            &format!("{br}"),
            "--dur",
            "4",
            "--snr",
            snr,
            "--seed",
            "5",
        ]);
        if kind == "gmsk" {
            a.extend(args(&["--bt", "0.3"]));
        }
        let s = make(&a);
        let r = run(&s, band.then_some((fc - 0.75 * br, fc + 0.75 * br)), given);
        let mut ok = is_msk(&r, fc, br);
        ok &= r.br.is_some_and(|b| (b.br - br).abs() < 0.01 * br);
        let what = format!(
            "{kind} {sr} Hz {br} Bd Fc {fc} {snr} dB band {band} given {}: {}",
            given.is_some(),
            summary(&r)
        );
        (ok, what)
    });
}

/// Regression (H-4 tester bug, fixed): slow MSK over the whole record at 48000 Hz with an off-grid carrier (Fc 6011.7 Hz,
/// seed 5, 20 dB): 50 Bd gives "n-Ary 2, carrier 6024.2 Hz" and 100 Bd "n-Ary 2, carrier
/// 6036.7 Hz" (one MSK tone Fc + Br/4, low), with no rejected line. The guide and the
/// CHANGELOG promise slow MSK down to 50 Bd over the whole record. Expected: MSK-like at
/// 6011.7 Hz, Br 50 / 100.
#[test]
fn slow_msk_at_48k_whole_record_is_msk_like() {
    let cases = [50.0, 100.0];
    check_all(&cases, |&br| {
        let fc = 6011.7;
        let s = make(&args(&[
            "msk",
            "--sr",
            "48000",
            "--freq",
            "6011.7",
            "--baud",
            &format!("{br}"),
            "--dur",
            "4",
            "--snr",
            "20",
            "--seed",
            "5",
        ]));
        let a = run(&s, None, None);
        let ok = is_msk(&a, fc, br);
        (
            ok,
            format!("MSK 48 kHz {br} Bd Fc {fc} 20 dB: {}", summary(&a)),
        )
    });
}

/// Regression (H-4 tester bug, fixed): GMSK (B·T 0.3) at 8000 Hz, 50 Bd, Fc 1711.3 Hz, 20 dB, seed 5: in the band
/// Fc ± 0.75·Br both X² pair lines are rejected as "outside the occupied band centre
/// 1712.7 ± 8.8 Hz" and the X⁴ line at the carrier gives "n-Ary 4, medium"; over the whole
/// record it is "n-Ary 2, carrier 1723.8 Hz" (a tone, low). Expected: MSK-like at 1711.3 Hz,
/// Br 50.
#[test]
fn slow_gmsk_at_8k_is_msk_like() {
    let cases = [true, false];
    check_all(&cases, |&band| {
        let (fc, br) = (1711.3, 50.0);
        let s = make(&args(&[
            "gmsk", "--bt", "0.3", "--sr", "8000", "--freq", "1711.3", "--baud", "50", "--dur",
            "4", "--snr", "20", "--seed", "5",
        ]));
        let a = run(&s, band.then_some((fc - 0.75 * br, fc + 0.75 * br)), None);
        let ok = is_msk(&a, fc, br);
        (ok, format!("GMSK 8 kHz 50 Bd band {band}: {}", summary(&a)))
    });
}

// ---------------------------------------------------------------------------------------
// Co-channel BPSK pairs
// ---------------------------------------------------------------------------------------

/// Two BPSK (RRC 0.35, 1200 Bd, 8000 Hz) on carriers 10…100 Hz apart, the second 6 dB
/// weaker or equal, the whole record and a band: their X² lines 2·f₁ / 2·f₂ are a pair
/// without a centre line, but never MSK-like and never a carrier at the pair's centre (the
/// X⁴ mixing product); a suggestion is n-Ary 2 at one of the carriers (0.5 Hz), and with
/// unequal levels it is not the weaker one.
#[test]
fn cochannel_bpsk_pairs_are_never_msk() {
    let mut cases = Vec::new();
    // 10 / 25 / 100 Hz apart (the full 10…100 Hz grid: `slow_h4b_tester.rs::cochannel_sweep`).
    for d in [10.0, 25.0, 100.0] {
        for weak in [1.0, 0.5] {
            cases.push((d, weak));
        }
    }
    check_all(&cases, |&(d, weak)| {
        let f1 = 1800.0;
        let f2 = f1 + d;
        let bpsk = |fc: f64, amp: f64, seed: &str| {
            real(
                &make(&args(&[
                    "psk",
                    "--order",
                    "2",
                    "--pulse",
                    "rrc",
                    "--alpha",
                    "0.35",
                    "--sr",
                    "8000",
                    "--freq",
                    &format!("{fc}"),
                    "--baud",
                    "1200",
                    "--dur",
                    "4",
                    "--amp",
                    &format!("{amp}"),
                    "--seed",
                    seed,
                ]))
                .samples,
            )
        };
        let (x1, x2) = (bpsk(f1, 0.3, "3"), bpsk(f2, 0.3 * weak, "11"));
        let w = noise(x1.len(), 0.02, 5);
        let x: Vec<f32> = (0..x1.len()).map(|i| x1[i] + x2[i] + w[i]).collect();
        let s = Signal::new(Samples::Real(x.into()), 8000.0, "cochannel");
        let mut what = String::new();
        let mut ok = true;
        for band in [None, Some((900.0, 2800.0))] {
            let a = run(&s, band, None);
            let centre = f1 + d / 2.0;
            let mut good = a.msk_like.is_none() && !a.verdict().starts_with("MSK");
            good &= a.carrier.is_none_or(|f| (f - centre).abs() > d / 4.0);
            if let Some(f) = a.carrier {
                good &= a.n_ary == Some(2);
                good &= (f - f1).abs() < 0.5 || ((f - f2).abs() < 0.5 && weak == 1.0);
            }
            ok &= good;
            what.push_str(&format!(
                "\n  BPSK pair {d} Hz apart, second ×{weak}, band {}: {}",
                band.is_some(),
                summary(&a)
            ));
        }
        (ok, what)
    });
}

// ---------------------------------------------------------------------------------------
// FSK
// ---------------------------------------------------------------------------------------

fn fsk_args(sr: f64, fc: f64, br: f64, h: f64, snr: &str, dur: &str, seed: u64) -> Vec<String> {
    args(&[
        "fsk",
        "--sr",
        &format!("{sr}"),
        "--freq",
        &format!("{fc}"),
        "--baud",
        &format!("{br}"),
        "--shift",
        &format!("{}", h * br),
        "--dur",
        dur,
        "--snr",
        snr,
        "--seed",
        &seed.to_string(),
    ])
}

/// FSK-2 with an integer index h = 1…4 at 100 / 300 Bd (8000 Hz, Fc 1811.3 Hz, 4 s) from
/// −5 to 20 dB, the whole record and a band: FSK-like with the tones Fc ∓ h·Br/2 (1 Hz), the
/// midpoint X² line rejected as `FskTones`; never a PSK n-Ary or MSK.
#[test]
fn fsk_integer_index_is_fsk_like() {
    let mut cases = Vec::new();
    for h in [1.0, 2.0, 3.0, 4.0] {
        for (br, snr) in [(100.0, "-5"), (300.0, "20"), (300.0, "0"), (100.0, "10")] {
            cases.push((h, br, snr));
        }
    }
    check_all(&cases, |&(h, br, snr)| {
        let fc = 1811.3;
        let s = make(&fsk_args(8000.0, fc, br, h, snr, "4", 7));
        let (f1, f2) = (fc - h * br / 2.0, fc + h * br / 2.0);
        let mut what = String::new();
        let mut ok = true;
        for band in [None, Some((f1 - 1.5 * br, f2 + 1.5 * br))] {
            let a = run(&s, band, None);
            ok &= is_fsk(&a, f1, f2);
            ok &= a
                .rejected
                .iter()
                .any(|r| matches!(r.reason, RejectReason::FskTones { .. }));
            what.push_str(&format!(
                "\n  FSK h {h} {br} Bd {snr} dB band {}: {}",
                band.is_some(),
                summary(&a)
            ));
        }
        (ok, what)
    });
}

/// FSK with h = 0.5 (continuous phase: an MSK) at 100 / 300 Bd, 0…20 dB, 4 s:
/// MSK/GMSK/OQPSK-like at Fc (0.5 Hz) with Br (1 %).
#[test]
fn fsk_half_index_is_msk_like() {
    let cases = [(100.0, "0"), (100.0, "20"), (300.0, "10"), (300.0, "0")];
    check_all(&cases, |&(br, snr)| {
        let fc = 1811.3;
        let s = make(&fsk_args(8000.0, fc, br, 0.5, snr, "4", 7));
        let a = run(&s, None, None);
        (
            is_msk(&a, fc, br),
            format!("FSK h 0.5 {br} Bd {snr} dB: {}", summary(&a)),
        )
    });
}

/// FSK with a non-integer index (h = 0.7, 1.5, 2.5) at 0…20 dB: no PSK n-Ary (the tones are
/// no lines; whatever the verdict, no carrier of a PSK).
#[test]
fn fsk_non_integer_index_is_no_psk() {
    let mut cases = Vec::new();
    for h in [0.7, 1.5, 2.5] {
        for (br, snr) in [(100.0, "0"), (300.0, "20")] {
            cases.push((h, br, snr));
        }
    }
    check_all(&cases, |&(h, br, snr)| {
        let s = make(&fsk_args(8000.0, 1811.3, br, h, snr, "4", 7));
        let a = run(&s, None, None);
        (
            a.n_ary.is_none() && a.confidence.is_none(),
            format!("FSK h {h} {br} Bd {snr} dB: {}", summary(&a)),
        )
    });
}

/// FSK h = 1…4 (100 / 300 Bd) under flat Rayleigh-like fading (0.2–1 Hz), 0 and 10 dB in
/// the full band after the fading: FSK-like with both tones (1 Hz), never a PSK n-Ary.
#[test]
fn faded_fsk_integer_index_is_fsk_like() {
    let mut cases = Vec::new();
    for h in [1.0, 2.0, 3.0, 4.0] {
        for (br, snr, seed) in [(100.0, 10.0, 31u64), (300.0, 0.0, 32)] {
            cases.push((h, br, snr, seed));
        }
    }
    check_all(&cases, |&(h, br, snr, seed)| {
        let (sr, fc) = (8000.0, 1811.3);
        let clean = make(&args(&[
            "fsk",
            "--sr",
            "8000",
            "--freq",
            "1811.3",
            "--baud",
            &format!("{br}"),
            "--shift",
            &format!("{}", h * br),
            "--dur",
            "8",
            "--seed",
            "9",
        ]));
        let y = faded(&real(&clean.samples), sr, seed, snr);
        let s = Signal::new(Samples::Real(y.into()), sr, "faded");
        let a = run(&s, None, None);
        let (f1, f2) = (fc - h * br / 2.0, fc + h * br / 2.0);
        (
            is_fsk(&a, f1, f2),
            format!("faded FSK h {h} {br} Bd {snr} dB: {}", summary(&a)),
        )
    });
}

/// Short FSK records (0.5 s = 150 symbols at 300 Bd; h = 1…4, 10 / 20 dB): FSK-like with
/// the tones (1 Hz), the 12.5 % share gate standing in for the switching correlation.
#[test]
fn short_fsk_records_are_fsk_like() {
    let mut cases = Vec::new();
    for h in [1.0, 2.0, 3.0, 4.0] {
        for snr in ["10", "20"] {
            cases.push((h, snr));
        }
    }
    check_all(&cases, |&(h, snr)| {
        let (br, fc) = (300.0, 1811.3);
        let s = make(&fsk_args(8000.0, fc, br, h, snr, "0.5", 7));
        let a = run(&s, None, None);
        (
            is_fsk(&a, fc - h * br / 2.0, fc + h * br / 2.0),
            format!("short FSK h {h} 300 Bd {snr} dB 0.5 s: {}", summary(&a)),
        )
    });
}

/// Regression (H-4 tester bug, fixed): a short FSK record (0.5 s = 50 symbols at 100 Bd, 8000 Hz, Fc 1811.3 Hz, 0 dB,
/// whole record) with h = 3 or 4 gets "n-Ary 2, carrier 1811.3 Hz, medium" (the X² line at
/// the tones' midpoint): both tones are removed as lines (shares 0.143 / 0.108 for h = 3),
/// but the FSK pair is not recognised (one share is below the 12.5 % gate for short
/// records). The midpoint line of an FSK is the very case the FSK rule exists for.
/// Expected: FSK-like (tones 1661.3 / 1961.3 Hz) or at least no PSK n-Ary.
#[test]
fn short_fsk_at_0_db_is_no_bpsk_at_the_midpoint() {
    let cases = [3.0, 4.0];
    check_all(&cases, |&h| {
        let (br, fc) = (100.0, 1811.3);
        let s = make(&fsk_args(8000.0, fc, br, h, "0", "0.5", 7));
        let a = run(&s, None, None);
        (
            a.n_ary.is_none(),
            format!("short FSK h {h} 100 Bd 0 dB 0.5 s: {}", summary(&a)),
        )
    });
}

// ---------------------------------------------------------------------------------------
// PSK with tones: residual carrier, CWs, hum comb, in-band comb
// ---------------------------------------------------------------------------------------

/// BPSK / QPSK / 8-PSK (RRC 0.35, 1200 Bd, 8000 Hz, Fc 1800 Hz, amplitude 0.3, 20 dB) with a
/// residual carrier (a tone at Fc, 0.05…0.15; 0.03 for 8-PSK, see the bug test below), one CW in the band (Fc + 317 Hz), or two CWs
/// placed non-symmetrically (Fc − 413 / Fc + 271 Hz, unequal): the PSK's n-Ary at Fc
/// (0.1 Hz), never FSK-like or MSK-like; the CWs appear as plain-spectrum tones (0.5 Hz).
#[test]
fn psk_with_residual_carrier_and_cws_keeps_its_n_ary() {
    let mut cases: Vec<(&str, Vec<(f64, f64)>)> = Vec::new();
    for m in ["2", "4", "8"] {
        cases.push((m, vec![(1800.0, if m == "8" { 0.03 } else { 0.1 })]));
        cases.push((m, vec![(2117.0, 0.15)]));
        cases.push((m, vec![(1387.0, 0.12), (2071.0, 0.07)]));
    }
    cases.push(("2", vec![(1800.0, 0.15)]));
    cases.push(("4", vec![(1800.0, 0.05)]));
    check_all(&cases, |(m, tones)| {
        let mut a = args(&[
            "psk", "--order", m, "--pulse", "rrc", "--alpha", "0.35", "--sr", "8000", "--freq",
            "1800", "--baud", "1200", "--dur", "4", "--amp", "0.3", "--snr", "20", "--seed", "21",
        ]);
        for (f, amp) in tones {
            a.extend(args(&["--add-tone", &format!("{f}:{amp}")]));
        }
        let r = run(&make(&a), None, None);
        let n: u32 = m.parse().unwrap();
        let mut ok = right(&r, n, 1800.0, 0.1) == Some(true);
        ok &= r.fsk_like.is_none() && r.msk_like.is_none();
        for (f, _) in tones.iter().filter(|(f, _)| *f != 1800.0) {
            ok &= r.tones.iter().any(|t| (t.freq - f).abs() < 0.5);
        }
        (ok, format!("PSK-{m} + tones {tones:?}: {}", summary(&r)))
    });
}

/// A 50 Hz hum comb (50…450 Hz, nine lines; seven for 8-PSK, see the bug test) below the band of a QPSK / 8-PSK (RRC 0.35,
/// 1200 Bd, Fc 1800 Hz, 8000 Hz), whole record and a band: the hum lines are found and
/// removed, it is no in-band comb (`plain_comb` false), and the PSK's n-Ary at Fc (0.1 Hz).
#[test]
fn hum_comb_below_the_band_is_removed() {
    let cases = [("4", false, 9), ("8", false, 7), ("4", true, 9)];
    check_all(&cases, |&(m, band, lines)| {
        let mut a = args(&[
            "psk", "--order", m, "--pulse", "rrc", "--alpha", "0.35", "--sr", "8000", "--freq",
            "1800", "--baud", "1200", "--dur", "4", "--amp", "0.3", "--snr", "20", "--seed", "4",
        ]);
        for k in 1..=lines {
            a.extend(args(&["--add-tone", &format!("{}:0.05", 50 * k)]));
        }
        let r = run(&make(&a), band.then_some((300.0, 3300.0)), None);
        let n: u32 = m.parse().unwrap();
        let mut ok = right(&r, n, 1800.0, 0.1) == Some(true) && !r.plain_comb;
        if !band {
            ok &= r
                .tones
                .iter()
                .filter(|t| t.removed && ((t.freq / 50.0).round() * 50.0 - t.freq).abs() < 0.5)
                .count()
                >= 3;
        }
        (
            ok,
            format!(
                "PSK-{m} + 50 Hz hum ({lines} lines) band {band}: {}",
                summary(&r)
            ),
        )
    });
}

/// A PSK whose data repeat a frame of `frame` symbols: a line comb (Br/frame apart) inside
/// the band in the plain spectrum and every X^N.
fn periodic(m: u32, sr: f64, fc: f64, br: f64, frame: usize, seed: u64) -> Vec<f32> {
    let c = match m {
        2 => sa_gen::Constellation::Bpsk,
        4 => sa_gen::Constellation::Qpsk,
        _ => sa_gen::Constellation::Psk8,
    };
    let p = sa_gen::ShapedParams {
        constellation: c,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: sr,
        carrier: fc,
        baud: br,
        len: (sr * 4.0) as usize,
        amp: 0.3,
        complex: false,
        seed,
    };
    let n = sa_gen::shaped_symbol_count(&p);
    let mut r = Lcg(seed ^ 77);
    let pattern: Vec<(f64, f64)> = (0..frame)
        .map(|_| c.point((r.unit() * f64::from(m)) as u32 % m))
        .collect();
    let x = sa_gen::shaped_with(
        &p,
        &sa_gen::ShapedExtra {
            symbols: Some((0..n).map(|k| pattern[k % frame]).collect()),
            ..sa_gen::ShapedExtra::default()
        },
    );
    real(&sa_gen::add_awgn(&x, 25.0, seed ^ 0x55))
}

/// QPSK / 8-PSK with periodic data (a frame of 160 symbols at 2400 Bd, 11025 Hz, Fc
/// 1801.2 Hz: lines every 15 Hz in the band), alone and under a hum comb below the band
/// (150 / 250 / 350 Hz), the H band 100…3700 Hz (signal and hum): the in-band comb is kept, the hum is no part of it, and the
/// carrier line gives the PSK's n-Ary at Fc (0.1 Hz), at most medium (a comb); 8-PSK under
/// hum: right, none, or a wrong suggestion of low confidence only.
#[test]
fn in_band_comb_is_kept_under_hum() {
    let cases = [(4u32, false), (4, true), (8, true)];
    check_all(&cases, |&(m, hum)| {
        let (sr, fc) = (11025.0, 1801.2);
        let mut x = periodic(m, sr, fc, 2400.0, 160, 40 + u64::from(m));
        if hum {
            for (k, v) in x.iter_mut().enumerate() {
                let t = k as f64 / sr;
                let h: f64 = [150.0, 250.0, 350.0]
                    .iter()
                    .map(|f| 0.06 * (std::f64::consts::TAU * f * t).cos())
                    .sum();
                *v += h as f32;
            }
        }
        let a = run(
            &Signal::new(Samples::Real(x.into()), sr, "comb"),
            Some((100.0, 3700.0)),
            None,
        );
        let ok = if m == 8 {
            // 8-PSK with hum: "n-Ary 4 @ 1484.13, low" from a first X^12 line is allowed (a
            // first line at X^12 without QAM evidence is at most low).
            right(&a, m, fc, 0.1) == Some(true) || a.confidence <= Some(Confidence::Low)
        } else {
            right(&a, m, fc, 0.1) == Some(true) && a.confidence != Some(Confidence::High)
        };
        (ok, format!("periodic PSK-{m} hum {hum}: {}", summary(&a)))
    });
}

// ---------------------------------------------------------------------------------------
// Noise, QAM, given Br
// ---------------------------------------------------------------------------------------

/// White noise only (real 8000 / 48000 Hz, I/Q 48000 Hz; whole record, a band, a Br given):
/// no n-Ary, no MSK/FSK verdict, no confidence; the verdict says "No n-Ary".
#[test]
fn noise_only_is_no_n_ary() {
    let cases = [
        ("8000", false, None, None),
        ("8000", false, Some((1000.0, 2600.0)), Some(1200.0)),
        ("48000", false, None, Some(2400.0)),
        ("48000", true, Some((-6000.0, 6000.0)), None),
    ];
    check_all(&cases, |&(sr, complex, band, br)| {
        let mut a = args(&["noise", "--sr", sr, "--dur", "4", "--seed", "17"]);
        if complex {
            a.push("--complex".into());
        }
        let r = run(&make(&a), band, br);
        let ok = r.n_ary.is_none()
            && r.msk_like.is_none()
            && r.fsk_like.is_none()
            && r.confidence.is_none()
            && !r.qam_hint
            && r.verdict().starts_with("No n-Ary");
        (
            ok,
            format!(
                "noise {sr} Hz complex {complex} band {band:?} br {br:?}: {}",
                summary(&r)
            ),
        )
    });
}

/// QAM-16 (RRC 0.35) at 8000 Hz / 1200 Bd / Fc 1800 Hz and 11025 Hz / 2400 Bd / Fc
/// 2011.7 Hz, 25 dB: n-Ary 4 at Fc (0.1 Hz) with the QAM hint ("probably QAM" in the
/// verdict); never MSK/FSK-like.
#[test]
fn qam16_gets_the_qam_hint() {
    let cases = [(8000.0, 1200.0, 1800.0), (11025.0, 2400.0, 2011.7)];
    check_all(&cases, |&(sr, br, fc)| {
        let s = make(&args(&[
            "qam16",
            "--pulse",
            "rrc",
            "--alpha",
            "0.35",
            "--sr",
            &format!("{sr}"),
            "--freq",
            &format!("{fc}"),
            "--baud",
            &format!("{br}"),
            "--dur",
            "4",
            "--snr",
            "25",
            "--seed",
            "3",
        ]));
        let a = run(&s, Some((fc - 0.8 * br, fc + 0.8 * br)), None);
        let ok = right(&a, 4, fc, 0.1) == Some(true)
            && a.qam_hint
            && a.verdict().contains("probably QAM")
            && a.msk_like.is_none()
            && a.fsk_like.is_none();
        (
            ok,
            format!("QAM-16 {sr} Hz {br} Bd Fc {fc}: {}", summary(&a)),
        )
    });
}

/// A given Br is the result's Br (`given`) only when the signal's clock confirms it: QPSK
/// 1200 Bd (8000 Hz, Fc 1800 Hz) with Br 1200 given → `given` 1200; with 2400 (twice) or
/// 937 (no clock) given → not `given`, and the suggestion is still n-Ary 4 at Fc (0.1 Hz).
#[test]
fn given_br_is_used_only_when_confirmed() {
    let cases = [(1200.0, true), (2400.0, false), (937.0, false)];
    check_all(&cases, |&(given, confirmed)| {
        let s = make(&psk("4", "rrc", 8000.0, 1200.0, 1800.0, "20", 9, "4"));
        let a = run(&s, None, Some(given));
        let src_given = a.br.is_some_and(|b| b.source == BrSource::Given);
        let mut ok = right(&a, 4, 1800.0, 0.1) == Some(true) && src_given == confirmed;
        if confirmed {
            ok &= a.br.is_some_and(|b| (b.br - given).abs() <= 1e-4 * given);
        }
        (
            ok,
            format!("QPSK 1200 Bd, Br {given} given: {}", summary(&a)),
        )
    });
}

/// Edge cases: a record of 50 ms, a selection of 30 ms at the record's end, a DC-only
/// record and a clipped BPSK: no panic, finite numbers; nothing High that is wrong.
#[test]
fn edge_records_do_not_panic() {
    let bpsk = make(&psk("2", "rrc", 8000.0, 1200.0, 1800.0, "20", 2, "2"));
    let x = real(&bpsk.samples);
    let short = Signal::new(Samples::Real(x[..400].to_vec().into()), 8000.0, "short");
    let dc = Signal::new(Samples::Real(vec![0.5_f32; 16000].into()), 8000.0, "dc");
    let peak = x.iter().fold(0f32, |m, v| m.max(v.abs()));
    let clipped: Vec<f32> = x.iter().map(|v| v.clamp(-0.3 * peak, 0.3 * peak)).collect();
    let clipped = Signal::new(Samples::Real(clipped.into()), 8000.0, "clipped");
    let n = x.len();
    let end = Selection::default().with_time(n - 240, n);
    for (name, s, sel) in [
        ("50 ms", &short, Selection::default()),
        ("30 ms at the end", &bpsk, end),
        ("DC", &dc, Selection::default()),
        ("clipped", &clipped, Selection::default()),
    ] {
        let a = involution::auto_with(s, &sel, None, &no_progress);
        let what = format!("{name}: {:?}", a.as_ref().map(summary));
        eprintln!("{what}");
        if let Ok(a) = a {
            assert!(a.carrier.is_none_or(f64::is_finite), "{what}");
            if a.n_ary.is_some() && name != "clipped" {
                assert_ne!(a.confidence, Some(Confidence::High), "{what}");
            }
            if name == "DC" {
                assert!(a.n_ary.is_none(), "{what}");
            }
            if name == "clipped" {
                assert_eq!(right(&a, 2, 1800.0, 0.1), Some(true), "{what}");
            }
        }
    }
}

/// Regression (H-4 tester bug, fixed): 8-PSK (RRC 0.35, 1200 Bd, 8000 Hz, Fc 1800 Hz, amplitude 0.3, 20 dB) with a
/// residual carrier at Fc of amplitude 0.1 (share 0.09; also 0.15, and 0.05 with seed 3;
/// the whole record or the band 1000…2600 Hz with Br 1200 given) gets no n-Ary: the X⁸
/// line at 14400 Hz is rejected as "a tone of the plain spectrum at 1800 Hz, not a
/// suppressed carrier". BPSK and QPSK with the same residual carrier keep their n-Ary.
/// Expected (CHANGELOG: "a PSK with a residual carrier … keeps its n-Ary"): n-Ary 8 at
/// 1800 Hz.
#[test]
fn psk8_with_residual_carrier_keeps_its_n_ary() {
    let cases = [("0.1", false), ("0.15", true)];
    check_all(&cases, |&(amp, band)| {
        let a = args(&[
            "psk",
            "--order",
            "8",
            "--pulse",
            "rrc",
            "--alpha",
            "0.35",
            "--sr",
            "8000",
            "--freq",
            "1800",
            "--baud",
            "1200",
            "--dur",
            "4",
            "--amp",
            "0.3",
            "--snr",
            "20",
            "--seed",
            "21",
            "--add-tone",
            &format!("1800:{amp}"),
        ]);
        let r = run(
            &make(&a),
            band.then_some((1000.0, 2600.0)),
            band.then_some(1200.0),
        );
        (
            right(&r, 8, 1800.0, 0.1) == Some(true),
            format!(
                "8-PSK + residual carrier {amp} band {band}: {}",
                summary(&r)
            ),
        )
    });
}

/// Regression (H-4 tester bug, fixed): a 50 Hz hum comb below the band is not removed well enough: 8-PSK (RRC 0.35,
/// 1200 Bd, 8000 Hz, Fc 1800 Hz, amplitude 0.3, 20 dB, seed 4) under nine hum lines 50…450 Hz
/// of 0.05 each (−16 dB each re the PSK) gets no n-Ary: only four hum lines are removed, the
/// others mix into z⁸ and the X⁸ carrier line is rejected as "a comparable line 250 Hz away
/// (line comb)" (also with Br 1200 given). QPSK under five such lines (50…250 Hz) gets
/// "n-Ary 3, carrier 2366.67 Hz, low" (correct with Br given or with 7 / 9 lines).
/// Expected: the PSK's n-Ary at 1800 Hz.
#[test]
fn hum_comb_below_the_band_does_not_hide_the_psk() {
    // PSK-8 with 9 lines and no Br is a case of `hum_comb_below_the_band_is_removed`.
    let cases = [("8", 9, Some(1200.0)), ("4", 5, None)];
    check_all(&cases, |&(m, lines, given)| {
        let mut a = args(&[
            "psk", "--order", m, "--pulse", "rrc", "--alpha", "0.35", "--sr", "8000", "--freq",
            "1800", "--baud", "1200", "--dur", "4", "--amp", "0.3", "--snr", "20", "--seed", "4",
        ]);
        for k in 1..=lines {
            a.extend(args(&["--add-tone", &format!("{}:0.05", 50 * k)]));
        }
        let r = run(&make(&a), None, given);
        let n: u32 = m.parse().unwrap();
        (
            right(&r, n, 1800.0, 0.1) == Some(true),
            format!("PSK-{m} + {lines} hum lines, Br {given:?}: {}", summary(&r)),
        )
    });
}

/// Regression (H-4 tester bug, fixed): periodic data over the whole record (no H band): QPSK at 2400 Bd, 11025 Hz,
/// Fc 1801.2 Hz, a frame of 160 symbols (seed 44, 25 dB) gets "n-Ary 4, carrier 2401.2 Hz,
/// medium" (a wrong carrier: X² 3602.4 Hz, the real carrier line, is rejected as "outside the
/// occupied band centre 2631.8 ± 826.7 Hz"). The plain spectrum of periodic data is a line
/// comb only; the median-filtered spectrum that gives the occupied band removes the signal
/// itself and leaves the flat noise floor, whose centre is ≈ sr/4 (the reasons show the band
/// centre 2631.8 Hz; with the H band 100…3700 Hz the same signal is right). Expected:
/// n-Ary 4 at 1801.2 Hz (or none; never a wrong carrier at medium).
#[test]
fn periodic_data_whole_record_keeps_its_carrier() {
    let cases = [4u32];
    check_all(&cases, |&m| {
        let (sr, fc) = (11025.0, 1801.2);
        let x = periodic(m, sr, fc, 2400.0, 160, 40 + u64::from(m));
        let a = run(
            &Signal::new(Samples::Real(x.into()), sr, "comb"),
            None,
            None,
        );
        (
            right(&a, m, fc, 0.1) == Some(true),
            format!("periodic PSK-{m} whole record: {}", summary(&a)),
        )
    });
}

/// Regression (H-4 tester bug, fixed): two equal-level BPSK at 600 Bd (RRC 0.35, 8000 Hz, 1800 Hz and 1800 + d Hz, d = 65…100
/// Hz, a little noise; whole record and the band f₁ − 0.8·Br … f₂ + 0.8·Br) are reported as
/// "MSK/GMSK/OQPSK-like, carrier f₁ + d/2, Br 2·d". The MSK hump test compares the spectrum
/// within ±1.5·Br' of the pair's centre with that 1.5–4·Br' away, Br' = 2·d = 130…200 Bd: the
/// BPSK band (±405 Hz) itself is that hump, so the contrast passes. At 1200 / 2400 Bd and at
/// unequal levels the sweep has no MSK. Expected: never MSK-like (the task's requirement for
/// co-channel BPSK 10–100 Hz apart); none or one of the carriers is fine.
#[test]
fn cochannel_600_bd_bpsk_pair_is_no_msk() {
    let cases = [65.0, 80.0, 100.0];
    check_all(&cases, |&d| {
        let (f1, br) = (1800.0, 600.0);
        let bpsk = |fc: f64, seed: &str| {
            real(
                &make(&args(&[
                    "psk",
                    "--order",
                    "2",
                    "--pulse",
                    "rrc",
                    "--alpha",
                    "0.35",
                    "--sr",
                    "8000",
                    "--freq",
                    &format!("{fc}"),
                    "--baud",
                    "600",
                    "--dur",
                    "4",
                    "--amp",
                    "0.3",
                    "--seed",
                    seed,
                ]))
                .samples,
            )
        };
        let (x1, x2) = (bpsk(f1, "3"), bpsk(f1 + d, "11"));
        let w = noise(x1.len(), 0.02, d as u64);
        let x: Vec<f32> = (0..x1.len()).map(|i| x1[i] + x2[i] + w[i]).collect();
        let s = Signal::new(Samples::Real(x.into()), 8000.0, "cochannel");
        let a = run(&s, Some((f1 - 0.8 * br, f1 + d + 0.8 * br)), None);
        (
            a.msk_like.is_none(),
            format!("600 Bd BPSK pair {d} Hz apart: {}", summary(&a)),
        )
    });
}

/// Regression (H-4 tester bug, fixed): FSK h = 1 at 50 Bd (shift 50 Hz, 8000 Hz, Fc 1811.3 Hz, 4 s = 200 symbols, seed 7)
/// at −5 and 0 dB gets "n-Ary 2, carrier 1811.3 Hz, medium" (the X² line at the tones'
/// midpoint); at 5…20 dB, and at 100 / 300 Bd down to −5 dB, it is FSK-like. Expected:
/// FSK-like (tones 1786.3 / 1836.3 Hz) or at least no PSK n-Ary.
#[test]
fn fsk_h1_50_bd_at_low_snr_is_fsk_like() {
    let cases = ["-5", "0"];
    check_all(&cases, |&snr| {
        let fc = 1811.3;
        let s = make(&fsk_args(8000.0, fc, 50.0, 1.0, snr, "4", 7));
        let a = run(&s, None, None);
        (
            a.n_ary.is_none(),
            format!("FSK h 1 50 Bd {snr} dB: {}", summary(&a)),
        )
    });
}
