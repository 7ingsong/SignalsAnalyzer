//! K-1 / K-4 sweep of the auto-classifier over generated signals of every class (several
//! rates, shifts, pulse shapes and SNRs) with the automatic selection. Prints the confusion
//! matrix and checks the K-4 targets: top-1 accuracy, and wrong answers never confident
//! (above the K-4 guess cap, 0.45). Slow (100+ signals): run with `scripts/test.sh slow`.

mod k_common;

use k_common::*;
use sa_analysis::classify::{GUESS_CAP, SignalClass};
use sa_core::Signal;

struct Case {
    name: String,
    truth: SignalClass,
    signal: Box<dyn Fn() -> Signal + Sync>,
}

fn g(name: String, truth: SignalClass, args: Vec<String>) -> Case {
    Case {
        name,
        truth,
        signal: Box::new(move || {
            let a: Vec<&str> = args.iter().map(String::as_str).collect();
            make(&a)
        }),
    }
}

fn args(s: &str) -> Vec<String> {
    s.split_whitespace().map(String::from).collect()
}

fn cases() -> Vec<Case> {
    use SignalClass::*;
    let mut v = Vec::new();
    let snrs = [10.0, 15.0, 20.0];
    for &snr in &snrs {
        // PSK-2/4/8 with RRC and rect pulses, several rates.
        for order in [2, 4, 8] {
            for (sr, baud) in [(8000, 600), (8000, 1200), (11025, 2400)] {
                for pulse in ["rrc", "rect"] {
                    v.push(g(
                        format!("psk{order} {baud} {pulse} {snr}dB"),
                        Psk,
                        args(&format!(
                            "psk --order {order} --sr {sr} --dur 8 --freq 1800 --baud {baud} --pulse {pulse} --snr {snr}"
                        )),
                    ));
                }
            }
        }
        for order in [16, 64] {
            v.push(g(
                format!("qam{order} {snr}dB"),
                Qam,
                args(&format!(
                    "qam --order {order} --sr 8000 --dur 8 --freq 1800 --baud 1200 --pulse rrc --snr {}",
                    snr + 10.0
                )),
            ));
        }
        for baud in [300, 1200] {
            v.push(g(
                format!("msk {baud} {snr}dB"),
                Msk,
                args(&format!(
                    "msk --sr 11025 --dur 8 --freq 1800 --baud {baud} --snr {snr}"
                )),
            ));
            v.push(g(
                format!("gmsk {baud} {snr}dB"),
                Msk,
                args(&format!(
                    "gmsk --sr 11025 --dur 8 --freq 1800 --baud {baud} --bt 0.3 --snr {snr}"
                )),
            ));
        }
        for (baud, shift) in [(50, 170), (75, 170), (100, 850), (300, 850), (1200, 1000)] {
            v.push(g(
                format!("fsk2 {baud}/{shift} {snr}dB"),
                Fsk2,
                args(&format!(
                    "fsk --levels 2 --sr 11025 --dur 8 --freq 1800 --baud {baud} --shift {shift} --snr {snr}"
                )),
            ));
        }
        for (levels, baud, shift) in [(4, 75.0, 500.0), (8, 125.0, 250.0), (16, 31.25, 62.5)] {
            v.push(g(
                format!("mfsk{levels} {baud}/{shift} {snr}dB"),
                Mfsk,
                args(&format!(
                    "fsk --levels {levels} --sr 11025 --dur 8 --freq 1800 --baud {baud} --shift {shift} --snr {snr}"
                )),
            ));
        }
        for preset in ["drm", "test2"] {
            v.push(g(
                format!("ofdm {preset} {snr}dB"),
                Ofdm,
                args(&format!(
                    "ofdm --preset {preset} --sr 12000 --dur 8 --snr {snr}"
                )),
            ));
        }
        v.push(g(
            format!("pseudo {snr}dB"),
            Multitone,
            args(&format!(
                "pseudo-ofdm --sr 8000 --dur 8 --freq 1000 --shift 31.25 --baud 15.625 --tones 32 --snr {}",
                snr + 5.0
            )),
        ));
        v.push(g(
            format!("tone {snr}dB"),
            Cw,
            args(&format!("tone --sr 8000 --dur 8 --freq 1000 --snr {snr}")),
        ));
        let seed = snr as u64;
        v.push(Case {
            name: format!("am {snr}dB"),
            truth: Analog,
            signal: Box::new(move || {
                noisy(
                    &real(am(8000.0, 8.0, 1500.0, seed), 8000.0),
                    snr + 5.0,
                    seed + 1,
                )
            }),
        });
        v.push(Case {
            name: format!("voice {snr}dB"),
            truth: Analog,
            signal: Box::new(move || {
                noisy(
                    &real(voice_like(8000.0, 8.0, seed + 2), 8000.0),
                    snr + 5.0,
                    seed + 3,
                )
            }),
        });
        v.push(Case {
            name: format!("lfm {snr}dB"),
            truth: Pulsed,
            signal: Box::new(move || {
                noisy(
                    &real(lfm(11025.0, 8.0, 500.0, 4500.0, 0.04, 0.5), 11025.0),
                    snr,
                    seed + 4,
                )
            }),
        });
        v.push(Case {
            name: format!("pulses {snr}dB"),
            truth: Pulsed,
            signal: Box::new(move || {
                noisy(
                    &real(pulses(11025.0, 8.0, 2000.0, 150.0, 0.0005, 0.5), 11025.0),
                    snr,
                    seed + 5,
                )
            }),
        });
        v.push(Case {
            name: format!("bandnoise {snr}dB"),
            truth: NoiseLike,
            signal: Box::new(move || {
                noisy(
                    &real(
                        band_noise(8000.0, 8.0, 400.0, 3000.0, 0.3, seed + 6),
                        8000.0,
                    ),
                    snr,
                    seed + 7,
                )
            }),
        });
    }
    for seed in 0..4 {
        v.push(g(
            format!("noise {seed}"),
            Noise,
            args(&format!("noise --sr 8000 --dur 8 --seed {seed}")),
        ));
    }
    v
}

#[test]
fn classifier_sweep_confusion_matrix() {
    use rayon::prelude::*;
    let cases = cases();
    assert!(cases.len() >= 100, "{} cases", cases.len());
    let res: Vec<(String, SignalClass, SignalClass, f64, String)> = cases
        .par_iter()
        .map(|c| {
            let r = auto(&(c.signal)());
            let (cls, conf) = (r.class, r.confidence);
            (c.name.clone(), c.truth, cls, conf, summary(&r))
        })
        .collect();
    let classes: Vec<SignalClass> = SignalClass::ALL.to_vec();
    println!("\nconfusion matrix (rows = truth, columns = answer):");
    print!("{:>12}", "");
    for c in &classes {
        print!(" {:>6}", c.key().chars().take(6).collect::<String>());
    }
    println!();
    for t in &classes {
        let row: Vec<usize> = classes
            .iter()
            .map(|a| res.iter().filter(|r| r.1 == *t && r.2 == *a).count())
            .collect();
        if row.iter().sum::<usize>() == 0 {
            continue;
        }
        print!("{:>12}", t.key());
        for n in row {
            print!(" {n:>6}");
        }
        println!();
    }
    let right = res.iter().filter(|r| r.1 == r.2).count();
    let wrong_conf: Vec<_> = res
        .iter()
        .filter(|r| r.1 != r.2 && r.2 != SignalClass::Unknown && r.3 > GUESS_CAP)
        .collect();
    println!(
        "top-1 {right}/{} ({:.0} %), wrong with confidence > {GUESS_CAP}: {}",
        res.len(),
        100.0 * right as f64 / res.len() as f64,
        wrong_conf.len()
    );
    for r in res.iter().filter(|r| r.1 != r.2) {
        println!("  MISS {:24} → {}", r.0, r.4);
    }
    assert!(
        right as f64 >= 0.85 * res.len() as f64,
        "top-1 {right}/{}",
        res.len()
    );
    assert!(
        wrong_conf.is_empty(),
        "confident wrong answers: {:?}",
        wrong_conf.iter().map(|r| &r.0).collect::<Vec<_>>()
    );
}

/// K-4 review: rect-pulse BPSK / QPSK / OQPSK at 10–20 dB (several rates, two seeds) are
/// never a confident FSK-2 / MFSK — their carrier dwell gives AOF a dominant tone at the
/// carrier. Any answer other than PSK (or MSK/GMSK for OQPSK, whose constant-envelope rect
/// form is close to MSK) stays at or below the guess cap.
#[test]
fn rect_psk_is_never_a_confident_fsk() {
    use rayon::prelude::*;
    let rates = [
        (11025, 1800, 300),
        (11025, 1800, 600),
        (8000, 1800, 1200),
        (48000, 9000, 2400),
        (48000, 9000, 4800),
    ];
    let kinds = [
        ("bpsk", "bpsk"),
        ("qpsk", "qpsk"),
        ("oqpsk", "qpsk --oqpsk"),
    ];
    let mut v = Vec::new();
    for ((sr, fc, baud), snr, seed, (kind, cmd)) in rates.iter().flat_map(|&r| {
        [10, 15, 20].into_iter().flat_map(move |snr| {
            [1, 2]
                .into_iter()
                .flat_map(move |seed| kinds.map(|k| (r, snr, seed, k)))
        })
    }) {
        let gen_args = format!("{cmd} --sr {sr} --dur 4 --freq {fc} --baud {baud}");
        v.push((
            format!("{kind} {sr}/{baud} {snr}dB s{seed}"),
            kind == "oqpsk",
            format!("{gen_args} --snr {snr} --seed {seed}"),
        ));
    }
    let bad: Vec<String> = v
        .par_iter()
        .filter_map(|(name, oq, spec)| {
            let a: Vec<&str> = spec.split_whitespace().collect();
            let r = auto(&make(&a));
            println!("{name:28} → {:?} {:.2}", r.class, r.confidence);
            let fine = matches!(r.class, SignalClass::Psk | SignalClass::Unknown)
                || (*oq && r.class == SignalClass::Msk)
                || r.confidence <= GUESS_CAP + 1e-9;
            (!fine).then(|| format!("{name}: {}", summary(&r)))
        })
        .collect();
    assert!(
        bad.is_empty(),
        "confident non-PSK answers for rect PSK:\n{}",
        bad.join("\n")
    );
}
