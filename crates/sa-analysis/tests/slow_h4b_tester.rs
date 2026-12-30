//! Slow H-4 / H-2 tester sweeps of the X^N "suggest n-Ary" search (`involution::auto_with`,
//! `sa harmonics --auto`): PSK-2/4/8 and OQPSK (RRC / rect), MSK / GMSK, co-channel BPSK
//! pairs, FSK (clean, faded, short) and noise, about 1500 generated signals. Release only
//! (`scripts/test.sh slow`).
//!
//! Hard assertions are the requirement's invariants (a wrong suggestion is never High; a PSK
//! is never MSK/FSK-like; a co-channel pair is never MSK; an integer-index FSK of 4 s is never
//! a PSK n-Ary; noise never gets a confident n-Ary). Rates of the right verdict are asserted
//! against floors set a little below what was measured on this branch, and every sweep
//! prints its counts and its wrong cases.

use rayon::prelude::*;
use sa_analysis::involution::{self, AutoHarmonics, Confidence};
use sa_core::{Samples, Selection, Signal};
use sa_dsp::no_progress;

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
        "n_ary {:?} carrier {:?} conf {:?} msk {:?} fsk {:?}; {}",
        a.n_ary,
        a.carrier,
        a.confidence,
        a.msk_like.map(|p| (p.carrier, p.br)),
        a.fsk_like,
        a.verdict()
    )
}

fn real(s: &Samples) -> Vec<f32> {
    match s {
        Samples::Real(x) => x.to_vec(),
        Samples::Complex(_) => panic!("real signal expected"),
    }
}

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

fn noise(len: usize, amp: f64, seed: u64) -> Vec<f32> {
    let mut r = Lcg(seed ^ 0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            let (u, v) = (r.unit(), r.unit());
            (amp * (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()) as f32
        })
        .collect()
}

/// Flat Rayleigh-like fading (8 sinusoids per quadrature, 0.2–1 Hz) and white noise at
/// `snr_db` re the faded power.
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
        .map(|(k, &v)| (gi(k as f64 / sr).hypot(gq(k as f64 / sr)) * f64::from(v)) as f32)
        .collect();
    let p = y.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / y.len() as f64;
    let w = noise(
        y.len(),
        (p / 10f64.powf(snr_db / 10.0)).sqrt(),
        seed ^ 0xFADE,
    );
    y.iter().zip(&w).map(|(a, b)| a + b).collect()
}

/// `Some(true)` = n-Ary `m` at `fc` (±0.1 Hz), `Some(false)` = another suggestion.
fn right(a: &AutoHarmonics, m: u32, fc: f64) -> Option<bool> {
    a.n_ary
        .map(|n| n == m && a.carrier.is_some_and(|f| (f - fc).abs() <= 0.1))
}

fn is_msk(a: &AutoHarmonics, fc: f64, br: f64) -> bool {
    a.n_ary.is_none()
        && a.msk_like
            .is_some_and(|p| (p.carrier - fc).abs() < 0.5 && (p.br - br).abs() < 0.01 * br)
}

fn is_fsk(a: &AutoHarmonics, f1: f64, f2: f64) -> bool {
    a.n_ary.is_none()
        && a.fsk_like
            .is_some_and(|(x, y)| (x - f1).abs() < 1.0 && (y - f2).abs() < 1.0)
}

/// One swept case's outcome.
struct Outcome {
    what: String,
    /// The right verdict.
    good: bool,
    /// Breaks a hard invariant.
    violation: bool,
    /// A wrong suggestion (n-Ary / carrier), not a silent miss.
    wrong: bool,
}

/// Prints the counts and the wrong cases; fails on any violation or a good rate below
/// `floor`.
fn report(name: &str, out: &[Outcome], floor: f64) {
    let n = out.len();
    let good = out.iter().filter(|o| o.good).count();
    let wrong = out.iter().filter(|o| o.wrong).count();
    let bad: Vec<&str> = out
        .iter()
        .filter(|o| o.violation)
        .map(|o| o.what.as_str())
        .collect();
    eprintln!(
        "{name}: {n} cases, right {good} ({:.1} %), wrong {wrong}, violations {}",
        100.0 * good as f64 / n as f64,
        bad.len()
    );
    for o in out.iter().filter(|o| o.wrong || o.violation) {
        eprintln!("  wrong: {}", o.what);
    }
    assert!(bad.is_empty(), "{name}: violations:\n{}", bad.join("\n"));
    assert!(
        good as f64 >= floor * n as f64,
        "{name}: right {good} of {n} below {:.0} %",
        100.0 * floor
    );
}

const PSK_CONFIGS: [(f64, f64, f64); 5] = [
    (8000.0, 1200.0, 1800.0),
    (8000.0, 600.0, 1517.3),
    (11025.0, 2400.0, 2011.7),
    (48000.0, 2400.0, 6011.0),
    (48000.0, 300.0, 3333.3),
];
const SNRS: [&str; 5] = ["-5", "0", "5", "10", "20"];

fn psk_args(
    kind: &str,
    pulse: &str,
    sr: f64,
    br: f64,
    fc: f64,
    snr: &str,
    seed: u64,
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
        "4",
        "--snr",
        snr,
        "--seed",
        &seed.to_string(),
    ]));
    a
}

/// PSK-2 / 4 / 8, RRC and rect, five sample rate / Br / carrier sets, −5…20 dB, whole record
/// or Fc ± 0.8·Br, Br given or not (600 runs): never a wrong High, never MSK/FSK-like; at
/// 10 / 20 dB with the Br given right in at least 95 %, over all at least 70 %.
#[test]
fn psk_sweep() {
    let mut cases = Vec::new();
    for m in ["2", "4", "8"] {
        for pulse in ["rrc", "rect"] {
            for (sr, br, fc) in PSK_CONFIGS {
                for snr in SNRS {
                    for band in [false, true] {
                        for given in [false, true] {
                            cases.push((m, pulse, sr, br, fc, snr, band, given));
                        }
                    }
                }
            }
        }
    }
    let out: Vec<(bool, Outcome)> = cases
        .par_iter()
        .map(|&(m, pulse, sr, br, fc, snr, band, given)| {
            let seed = 100 + (fc as u64 % 97) + snr.len() as u64;
            let s = make(&psk_args(m, pulse, sr, br, fc, snr, seed));
            let a = run(
                &s,
                band.then_some((fc - 0.8 * br, fc + 0.8 * br)),
                given.then_some(br),
            );
            let r = right(&a, m.parse().unwrap(), fc);
            let violation = (r == Some(false) && a.confidence == Some(Confidence::High))
                || a.msk_like.is_some()
                || a.fsk_like.is_some();
            let strong = given && (snr == "10" || snr == "20");
            let what = format!(
                "PSK-{m} {pulse} {sr} Hz {br} Bd Fc {fc} {snr} dB band {band} given {given}: {}",
                summary(&a)
            );
            (
                strong,
                Outcome {
                    what,
                    good: r == Some(true),
                    violation,
                    wrong: r == Some(false),
                },
            )
        })
        .collect();
    let (strong, rest): (Vec<_>, Vec<_>) = out.into_iter().partition(|(s, _)| *s);
    let strong: Vec<Outcome> = strong.into_iter().map(|(_, o)| o).collect();
    let mut all: Vec<Outcome> = rest.into_iter().map(|(_, o)| o).collect();
    report("PSK 10/20 dB, Br given", &strong, 0.95);
    all.extend(strong);
    report("PSK all", &all, 0.70);
}

/// OQPSK, RRC and rect, the same sets, −5…20 dB, whole record or a band (100 runs): never a
/// wrong High; MSK/GMSK/OQPSK-like (Br = 2·symbol rate) or n-Ary 4 at Fc in at least 60 %.
#[test]
fn oqpsk_sweep() {
    let mut cases = Vec::new();
    for pulse in ["rrc", "rect"] {
        for (sr, br, fc) in PSK_CONFIGS {
            for snr in SNRS {
                for band in [false, true] {
                    cases.push((pulse, sr, br, fc, snr, band));
                }
            }
        }
    }
    let out: Vec<Outcome> = cases
        .par_iter()
        .map(|&(pulse, sr, br, fc, snr, band)| {
            let s = make(&psk_args("oq", pulse, sr, br, fc, snr, 13));
            let a = run(&s, band.then_some((fc - 0.8 * br, fc + 0.8 * br)), None);
            let good = is_msk(&a, fc, 2.0 * br) || right(&a, 4, fc) == Some(true);
            let wrong = !good && (a.n_ary.is_some() || a.msk_like.is_some());
            Outcome {
                what: format!(
                    "OQPSK {pulse} {sr} Hz {br} Bd Fc {fc} {snr} dB band {band}: {}",
                    summary(&a)
                ),
                good,
                violation: wrong && a.confidence == Some(Confidence::High),
                wrong,
            }
        })
        .collect();
    report("OQPSK", &out, 0.60);
}

/// MSK, GMSK B·T 0.3 and 0.5 at 50…2400 Bd, 8000 / 48000 Hz, 0 / 10 / 20 dB, the whole
/// record or Fc ± 0.75·Br (216 runs): never a High n-Ary; MSK-like (carrier 0.5 Hz, Br 1 %)
/// in at least 75 % (10 / 20 dB) and 60 % (0 dB).
#[test]
fn msk_sweep() {
    let mut cases = Vec::new();
    for kind in ["msk", "gmsk0.3", "gmsk0.5"] {
        for sr in [8000.0, 48000.0] {
            for br in [50.0, 100.0, 300.0, 600.0, 1200.0, 2400.0] {
                for snr in ["0", "10", "20"] {
                    for band in [false, true] {
                        cases.push((kind, sr, br, snr, band));
                    }
                }
            }
        }
    }
    let out: Vec<(bool, Outcome)> = cases
        .par_iter()
        .map(|&(kind, sr, br, snr, band)| {
            let fc = if sr == 8000.0 { 1711.3 } else { 6011.7 };
            let mut a = args(&[
                &kind[..kind.find('0').unwrap_or(kind.len())],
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
            if let Some(bt) = kind.strip_prefix("gmsk") {
                a.extend(args(&["--bt", bt]));
            }
            let s = make(&a);
            let r = run(&s, band.then_some((fc - 0.75 * br, fc + 0.75 * br)), None);
            let good = is_msk(&r, fc, br);
            let wrong = r.n_ary.is_some() || (r.msk_like.is_some() && !good);
            (
                snr == "0",
                Outcome {
                    what: format!(
                        "{kind} {sr} Hz {br} Bd {snr} dB band {band}: {}",
                        summary(&r)
                    ),
                    good,
                    violation: r.n_ary.is_some() && r.confidence == Some(Confidence::High),
                    wrong,
                },
            )
        })
        .collect();
    let (low, hi): (Vec<_>, Vec<_>) = out.into_iter().partition(|(l, _)| *l);
    report(
        "MSK/GMSK 10/20 dB",
        &hi.into_iter().map(|(_, o)| o).collect::<Vec<_>>(),
        0.75,
    );
    report(
        "MSK/GMSK 0 dB",
        &low.into_iter().map(|(_, o)| o).collect::<Vec<_>>(),
        0.60,
    );
}

/// Two BPSK (RRC 0.35) at 600 / 1200 / 2400 Bd on carriers 10…100 Hz apart (step 5 Hz), the
/// second equal, 0.7× or 0.5×, the whole record and a band (342 runs): never MSK-like, never a
/// carrier at the pair's centre; with unequal levels a suggestion is n-Ary 2 at the stronger
/// carrier (0.5 Hz). Equal levels are a documented limit for the suggestion itself (none, or
/// one of the carriers; n-Ary 4 / 6 at medium was seen), so only "no MSK, no centre" holds
/// there. No rate floor (none is a valid answer).
#[test]
fn cochannel_sweep() {
    let mut cases = Vec::new();
    for br in [600.0, 1200.0, 2400.0] {
        for d in (2..=20).map(|k| 5.0 * f64::from(k)) {
            for weak in [1.0, 0.7, 0.5] {
                cases.push((br, d, weak));
            }
        }
    }
    let out: Vec<Outcome> = cases
        .par_iter()
        .flat_map_iter(|&(br, d, weak)| {
            let (f1, sr) = (1800.0, 8000.0);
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
                        &format!("{br}"),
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
            let w = noise(x1.len(), 0.02, d as u64);
            let x: Vec<f32> = (0..x1.len()).map(|i| x1[i] + x2[i] + w[i]).collect();
            let s = Signal::new(Samples::Real(x.into()), sr, "cochannel");
            [None, Some((f1 - 0.8 * br, f2 + 0.8 * br))]
                .into_iter()
                .map(|band| {
                    let a = run(&s, band, None);
                    let centre = f1 + d / 2.0;
                    let mut ok = a.msk_like.is_none();
                    ok &= a.carrier.is_none_or(|f| (f - centre).abs() > d / 4.0);
                    // Equal levels: a documented limit (none, or any carrier but the
                    // centre); unequal: n-Ary 2 at the stronger carrier or none.
                    if let Some(f) = a.carrier.filter(|_| weak < 1.0) {
                        ok &= a.n_ary == Some(2) && (f - f1).abs() < 0.5;
                    }
                    Outcome {
                        what: format!(
                            "BPSK pair {br} Bd {d} Hz apart ×{weak} band {}: {}",
                            band.is_some(),
                            summary(&a)
                        ),
                        good: ok,
                        violation: !ok,
                        wrong: !ok,
                    }
                })
                .collect::<Vec<_>>()
        })
        .collect();
    report("co-channel BPSK", &out, 0.0);
}

/// FSK-2 with h = 1…4 at 50 / 100 / 300 Bd, −5…20 dB (4 s, 8000 Hz, Fc 1811.3 Hz), clean and
/// under flat Rayleigh-like fading (120 + 120 runs): never a PSK n-Ary, never MSK-like;
/// FSK-like with both tones (1 Hz) in at least 95 % (clean) and 80 % (faded).
#[test]
fn fsk_sweep() {
    let mut cases = Vec::new();
    for h in [1.0, 2.0, 3.0, 4.0] {
        for br in [50.0, 100.0, 300.0] {
            for snr in [-5.0, 0.0, 5.0, 10.0, 20.0] {
                for fade in [false, true] {
                    cases.push((h, br, snr, fade));
                }
            }
        }
    }
    let out: Vec<(bool, Outcome)> = cases
        .par_iter()
        .map(|&(h, br, snr, fade)| {
            let (sr, fc) = (8000.0, 1811.3);
            let mut a = args(&[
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
                "4",
                "--seed",
                "7",
            ]);
            if !fade {
                a.extend(args(&["--snr", &format!("{snr}")]));
            }
            let mut s = make(&a);
            if fade {
                let y = faded(&real(&s.samples), sr, 50 + br as u64 + h as u64, snr);
                s = Signal::new(Samples::Real(y.into()), sr, "faded");
            }
            let r = run(&s, None, None);
            let good = is_fsk(&r, fc - h * br / 2.0, fc + h * br / 2.0);
            (
                fade,
                Outcome {
                    what: format!("FSK h {h} {br} Bd {snr} dB faded {fade}: {}", summary(&r)),
                    good,
                    violation: r.n_ary.is_some() || r.msk_like.is_some(),
                    wrong: r.n_ary.is_some() || r.msk_like.is_some(),
                },
            )
        })
        .collect();
    let (f, c): (Vec<_>, Vec<_>) = out.into_iter().partition(|(f, _)| *f);
    report(
        "FSK clean",
        &c.into_iter().map(|(_, o)| o).collect::<Vec<_>>(),
        0.95,
    );
    report(
        "FSK faded",
        &f.into_iter().map(|(_, o)| o).collect::<Vec<_>>(),
        0.80,
    );
}

/// Short FSK records (0.5 s and 1 s, h = 1…4, 100 / 300 Bd, 0 / 10 / 20 dB; 96 runs): never
/// a High n-Ary; FSK-like in at least 60 %. (Wrong medium n-Ary at 0.5 s / 100 Bd / 0 dB is
/// a reported bug: counted and printed, not a violation here.)
#[test]
fn short_fsk_sweep() {
    let mut cases = Vec::new();
    for h in [1.0, 2.0, 3.0, 4.0] {
        for br in [100.0, 300.0] {
            for snr in ["0", "10", "20"] {
                for dur in ["0.5", "1"] {
                    cases.push((h, br, snr, dur));
                }
            }
        }
    }
    let out: Vec<Outcome> = cases
        .par_iter()
        .map(|&(h, br, snr, dur)| {
            let fc = 1811.3;
            let s = make(&args(&[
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
                dur,
                "--snr",
                snr,
                "--seed",
                "7",
            ]));
            let r = run(&s, None, None);
            Outcome {
                what: format!("short FSK h {h} {br} Bd {snr} dB {dur} s: {}", summary(&r)),
                good: is_fsk(&r, fc - h * br / 2.0, fc + h * br / 2.0),
                violation: r.n_ary.is_some() && r.confidence == Some(Confidence::High),
                wrong: r.n_ary.is_some(),
            }
        })
        .collect();
    report("short FSK", &out, 0.60);
}

/// White noise (real 8000 / 11025 / 48000 Hz, I/Q 48000 Hz; 10 seeds each, whole record and
/// with a Br given; 80 runs): never an n-Ary above low confidence, never MSK/FSK-like; no
/// n-Ary at all in at least 95 %.
#[test]
fn noise_sweep() {
    let mut cases = Vec::new();
    for (sr, complex) in [
        ("8000", false),
        ("11025", false),
        ("48000", false),
        ("48000", true),
    ] {
        for seed in 1..=10u64 {
            for br in [None, Some(1200.0)] {
                cases.push((sr, complex, seed, br));
            }
        }
    }
    let out: Vec<Outcome> = cases
        .par_iter()
        .map(|&(sr, complex, seed, br)| {
            let mut a = args(&[
                "noise",
                "--sr",
                sr,
                "--dur",
                "2",
                "--seed",
                &seed.to_string(),
            ]);
            if complex {
                a.push("--complex".into());
            }
            let r = run(&make(&a), None, br);
            Outcome {
                what: format!(
                    "noise {sr} Hz I/Q {complex} seed {seed} br {br:?}: {}",
                    summary(&r)
                ),
                good: r.n_ary.is_none() && r.msk_like.is_none() && r.fsk_like.is_none(),
                violation: r.confidence > Some(Confidence::Low)
                    || r.msk_like.is_some()
                    || r.fsk_like.is_some(),
                wrong: r.n_ary.is_some(),
            }
        })
        .collect();
    report("noise", &out, 0.95);
}
