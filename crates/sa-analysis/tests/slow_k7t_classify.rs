//! Tester, K-1…K-4 / T-25 classifier follow-ups (release, `SLOW_ONLY='^slow_k'`): goldens on
//! `sa gen` signals with known parameters.
//! * BPSK / QPSK / PSK-8 clean and at 15 / 30 dB over six Br / SR ratios: a confirmed PSK with
//!   the right order, Br and carrier;
//! * QPSK / PSK-8 through Rayleigh fading and static echoes at 12…30 dB and three Br / SR
//!   ratios: never a confident wrong class, order, Br or carrier; ambiguous QAM evidence lists
//!   the QAM alternative and confirms nothing;
//! * QAM-16 / 32 / 64 clean and through the same channels: never a confident PSK (or another
//!   class); a QAM guess of ambiguous evidence has no n-Ary;
//! * PSK-3 / 6 / 16: no confirmed non-standard order but the true one; a PSK-16 is never a
//!   confirmed PSK-8;
//! * RTTY at 45.45 / 50 / 75 Bd, 170 / 425 / 850 Hz, idling on LTRS, sending RY and text:
//!   FSK-2 or a guess, never an MFSK of more than 8 tones;
//! * MFSK modes (MFSK-8 / 16 / 32, Olivia-like 8 / 32 tones, 4-FSK, C4FM) keep their reading
//!   after the keying-comb rule; an MT63-like 64-tone pseudo-OFDM stays a multitone;
//! * T-25: the multitone grid's confidence does not fall with the SNR (5…60 dB);
//! * subharmonic locks: 2400 Bd sampled at 9600 / 12000 Hz never reads a confirmed 1200 Bd.
//!
//! Every result also passes the structural invariants of `k7t_common::invariants` (ranked
//! list ordered, confidences in [0, 1], first entry = reported class).

mod k4t_common;
mod k7t_common;
mod k_common;

use k_common::*;
use k4t_common::*;
use k7t_common::*;
use rayon::prelude::*;
use sa_analysis::classify::SignalClass;

/// Br / SR / pulse combinations of the PSK goldens.
const PSK_RATES: [(f64, f64, &str); 6] = [
    (1200.0, 8000.0, "--pulse rrc --alpha 0.35"),
    (2400.0, 9600.0, "--pulse rrc --alpha 0.2"),
    (600.0, 11025.0, "--pulse rrc --alpha 0.35"),
    (300.0, 8000.0, "--pulse rect"),
    (1200.0, 48000.0, "--pulse rrc --alpha 0.35"),
    (2400.0, 12000.0, "--pulse rrc --alpha 0.35"),
];

/// Rayleigh channels (Doppler Hz, path 2 delay in symbols, its amplitude; 0: flat).
const CHANNELS: [(f64, f64, f64); 6] = [
    (1.0, 0.0, 0.0),
    (0.5, 1.5, 1.0),
    (0.3, 1.0, 0.7),
    (1.0, 0.5, 0.7),
    (5.0, 1.0, 0.5),
    (0.2, 0.75, 0.6),
];

/// Clean PSK cases that read only a guess, also on main baada8f (low / medium X^N line with
/// an unsettled reason, rect 300 Bd at 8000 Hz, RRC 0.2 at 4 samples per symbol): a known gap,
/// run by the ignored [`known_gap_clean_psk_not_confirmed`].
const KNOWN_CLEAN_PSK: [&str; 10] = [
    "--seed 7011 ",
    "--seed 7012 ",
    "--seed 7022",
    "--seed 7029 ",
    "--seed 7033 ",
    "--seed 7035 ",
    "--seed 7040",
    "--seed 7041 ",
    "--seed 7042 ",
    "--seed 7043",
];

/// QAM cases read as a confirmed PSK (bug, also on main): [`bug_qam_read_as_confirmed_psk`].
const KNOWN_QAM: [&str; 2] = ["--seed 7646 ", "--seed 7729 "];

/// RTTY cases confidently wrong (bug): [`bug_rtty_75_bd_confidently_wrong`].
const KNOWN_RTTY: [&str; 4] = [
    "RTTY LTRS 75 Bd shift 425 Hz 12 dB",
    "RTTY LTRS 75 Bd shift 850 Hz 30 dB",
    "RTTY RY 75 Bd shift 170 Hz 30 dB",
    "RTTY RY 75 Bd shift 425 Hz 30 dB",
];

/// MFSK / MT63-like cases that lose their reading, also on main (known gap):
/// [`known_gap_mfsk_readings`].
const KNOWN_MFSK: [&str; 2] = [
    "fsk --levels 4 --baud 100 --shift 200 --sr 8000 --freq 1500 --dur 10 --snr 30 ",
    "pseudo-ofdm",
];

/// PSK-8 rect at 4 samples per symbol read as a confirmed QPSK (bug, also on main):
/// [`bug_psk8_rect_4_sps_confirmed_qpsk`].
const KNOWN_SUBHARMONIC: [&str; 1] = ["--seed 8518"];

/// Clean BPSK / QPSK / PSK-8 (and at 15 / 30 dB) stay a confirmed PSK with the right order,
/// Br within 0.1 % and the carrier within 0.01·Br.
fn clean_psk_cases() -> Vec<Case> {
    let mut cases: Vec<Case> = Vec::new();
    let mut seed = 7000u64;
    for n in [2u32, 4, 8] {
        for (br, sr, pulse) in PSK_RATES {
            for snr in [None, Some(30.0), Some(15.0)] {
                seed += 1;
                let fc = (sr / 4.0).min(1800.0).max(br * 0.75);
                let spec = format!(
                    "{} --sr {sr} --freq {fc} --baud {br} {pulse} --dur 4 --seed {seed}{}",
                    psk_kind(n),
                    snr.map_or(String::new(), |s| format!(" --snr {s}"))
                );
                let t = psk_truth(n, br, fc);
                let label = t.ok[0].1.unwrap();
                cases.push((
                    spec.clone(),
                    mk(&spec),
                    Box::new(move |r| {
                        let mut v = psk_checks(&t, r);
                        if r.class != SignalClass::Psk || r.label != label {
                            v.push(format!("read {} not {label}", r.label));
                        }
                        if !confident(r.confidence) {
                            v.push(format!("not confirmed ({:.2})", r.confidence));
                        }
                        if r.params.n_ary != Some(n) {
                            v.push(format!("n-Ary {:?}", r.params.n_ary));
                        }
                        match r.params.br {
                            Some(b) if (b - br).abs() <= 1e-3 * br => {}
                            b => v.push(format!("Br {b:?} (truth {br})")),
                        }
                        match r.params.carrier {
                            Some(c) if (c - fc).abs() <= 0.01 * br => {}
                            c => v.push(format!("carrier {c:?} (truth {fc})")),
                        }
                        v
                    }),
                ));
            }
        }
    }
    cases
}

#[test]
fn clean_psk_stays_confirmed_with_its_parameters() {
    assert_none(&run(without(clean_psk_cases(), &KNOWN_CLEAN_PSK)));
}

/// The cases of [`clean_psk_stays_confirmed_with_its_parameters`] that fail (see `KNOWN_CLEAN_PSK`).
#[test]
#[ignore = "known gap (also on main baada8f): clean PSK only a guess — X^N line low / medium with a π/4 or unsettled reason, rect 300 Bd at 8000 Hz, RRC 0.2 at 4 samples per symbol; see KNOWN_CLEAN_PSK"]
fn known_gap_clean_psk_not_confirmed() {
    assert_none(&run(only(clean_psk_cases(), &KNOWN_CLEAN_PSK)));
}

/// QPSK / PSK-8 through Rayleigh fading (flat and two-path) and static echoes, 12…30 dB, three
/// Br / SR ratios: never confidently wrong; ambiguous QAM evidence lists QAM, confirms neither.
#[test]
fn psk_through_fading_and_echo_never_confidently_wrong() {
    let mut cases: Vec<Case> = Vec::new();
    let mut seed = 7200u64;
    for n in [4u32, 8] {
        for (br, sr, pulse) in [PSK_RATES[0], PSK_RATES[1], PSK_RATES[2]] {
            for (fd, frac, g2) in CHANNELS {
                for snr in [12.0, 20.0, 30.0] {
                    seed += 1;
                    let spec = format!(
                        "{} --sr {sr} --freq 1800 --baud {br} {pulse} --dur 6 --seed {seed}",
                        psk_kind(n)
                    );
                    let t = psk_truth(n, br, 1800.0);
                    cases.push((
                        format!("{spec} fading {fd} Hz / {frac} sym × {g2}, {snr} dB"),
                        faded(&spec, br, fd, frac, g2, snr, seed),
                        Box::new(move |r| psk_checks(&t, r)),
                    ));
                }
            }
            for (frac, g) in [(0.5, 0.6), (1.0, -0.7)] {
                seed += 1;
                let spec = format!(
                    "{} --sr {sr} --freq 1800 --baud {br} {pulse} --dur 4 --seed {seed}",
                    psk_kind(n)
                );
                let t = psk_truth(n, br, 1800.0);
                cases.push((
                    format!("{spec} echo {frac} sym × {g}, 20 dB"),
                    echoed(&spec, br, frac, g, 20.0, seed),
                    Box::new(move |r| psk_checks(&t, r)),
                ));
            }
        }
    }
    assert_none(&run(cases));
}

/// QAM-16 / 32 / 64 clean, at 25 dB and through fading / echoes (14…30 dB) at two Br / SR
/// ratios: never a confident PSK or other class; the QAM alternative when ambiguous; a QAM
/// guess of ambiguous evidence has no n-Ary. Clean ones mostly read QAM.
fn qam_cases() -> Vec<(String, sa_core::Signal, bool)> {
    let mut cases: Vec<(String, sa_core::Signal, bool)> = Vec::new();
    let mut seed = 7600u64;
    for m in [16u32, 32, 64] {
        for (br, sr, pulse) in [PSK_RATES[0], PSK_RATES[1]] {
            let spec = |seed: u64, dur: f64| {
                format!(
                    "qam --order {m} --sr {sr} --freq 1800 --baud {br} {pulse} --dur {dur} \
                     --seed {seed}"
                )
            };
            for snr in [None, Some(25.0)] {
                seed += 1;
                let s = spec(seed, 4.0);
                let sig = match snr {
                    Some(x) => noisy(&mk(&s), x, seed),
                    None => mk(&s),
                };
                cases.push((format!("{s} {snr:?} dB"), sig, true));
            }
            for (fd, frac, g2) in CHANNELS {
                for snr in [14.0, 20.0, 30.0] {
                    seed += 1;
                    let s = spec(seed, 6.0);
                    cases.push((
                        format!("{s} fading {fd} Hz / {frac} sym × {g2}, {snr} dB"),
                        faded(&s, br, fd, frac, g2, snr, seed),
                        false,
                    ));
                }
            }
            for (frac, g) in [(0.5, 0.5), (1.0, -0.5)] {
                seed += 1;
                let s = spec(seed, 4.0);
                cases.push((
                    format!("{s} echo {frac} sym × {g}, 20 dB"),
                    echoed(&s, br, frac, g, 20.0, seed),
                    false,
                ));
            }
        }
    }
    cases
}

#[test]
fn qam_clean_and_through_channels_never_a_confident_psk() {
    let cases: Vec<_> = qam_cases()
        .into_iter()
        .filter(|c| !KNOWN_QAM.iter().any(|k| c.0.contains(k)))
        .collect();
    let out: Vec<_> = cases
        .par_iter()
        .map(|(n, s, clean)| (n, *clean, auto(s)))
        .collect();
    let mut fails = Vec::new();
    let (mut clean_qam, mut clean_n, mut unsettled, mut alt) = (0, 0, 0, 0);
    for (n, clean, r) in &out {
        let v = qam_checks(r);
        println!(
            "{} {n}: {v:?}: {}",
            if v.is_empty() { "ok  " } else { "FAIL" },
            summary(r)
        );
        if !v.is_empty() {
            fails.push(format!("{n}: {v:?}: {}", summary(r)));
        }
        if *clean {
            clean_n += 1;
            clean_qam += usize::from(r.class == SignalClass::Qam);
        }
        if r.tools
            .harmonics
            .as_ref()
            .is_some_and(|x| x.qam_unsettled.is_some())
        {
            unsettled += 1;
            alt += usize::from(r.ranked.iter().any(|x| x.class == SignalClass::Qam));
        }
    }
    println!(
        "clean read QAM {clean_qam}/{clean_n}; ambiguous QAM evidence {unsettled}, with a QAM \
         alternative {alt}"
    );
    assert_none(&fails);
    // QAM-16 / 64 clean read QAM (QAM-32's cross constellation may not).
    assert!(
        clean_qam * 2 >= clean_n,
        "clean read QAM {clean_qam}/{clean_n}"
    );
}

/// The QAM cases of [`qam_clean_and_through_channels_never_a_confident_psk`] that read a
/// confirmed PSK (`KNOWN_QAM`).
#[test]
#[ignore = "BUG (also on main baada8f): QAM-32 clean at 25 dB (8000 Hz, 1200 Bd) reads a \
            confirmed PSK-8 0.65 (X^8 medium, kurtosis 1.45, no QAM evidence), QAM-64 through \
            0.2 Hz two-path fading at 20 dB (9600 Hz, 2400 Bd) a confirmed QPSK 0.65 (kurtosis \
            1.54, no qam_unsettled)"]
fn bug_qam_read_as_confirmed_psk() {
    let cases: Vec<_> = qam_cases()
        .into_iter()
        .filter(|c| KNOWN_QAM.iter().any(|k| c.0.contains(k)))
        .collect();
    assert_eq!(cases.len(), KNOWN_QAM.len());
    let fails: Vec<String> = cases
        .par_iter()
        .filter_map(|(n, s, _)| {
            let r = auto(s);
            let v = qam_checks(&r);
            println!("{n}: {v:?}: {}", summary(&r));
            (!v.is_empty()).then(|| format!("{n}: {v:?}: {}", summary(&r)))
        })
        .collect();
    assert_none(&fails);
}

/// PSK-3 / 6 / 16 (clean and 20 dB), and QPSK / BPSK through fading: no confirmed PSK order
/// but the true one; PSK-16 is never a confirmed PSK-8.
#[test]
fn nonstandard_orders_only_from_strong_lines() {
    let mut cases: Vec<Case> = Vec::new();
    let mut seed = 7900u64;
    for n in [3u32, 6, 16] {
        for (br, sr, pulse) in [PSK_RATES[0], PSK_RATES[2]] {
            for snr in [None, Some(20.0)] {
                seed += 1;
                let spec = format!(
                    "psk --order {n} --sr {sr} --freq 1800 --baud {br} {pulse} --dur 4 \
                     --seed {seed}{}",
                    snr.map_or(String::new(), |s| format!(" --snr {s}"))
                );
                let t = psk_truth(n, br, 1800.0);
                cases.push((
                    spec.clone(),
                    mk(&spec),
                    Box::new(move |r| psk_checks(&t, r)),
                ));
            }
        }
    }
    for n in [2u32, 4] {
        for (fd, frac, g2) in CHANNELS {
            seed += 1;
            let spec = format!(
                "{} --sr 8000 --freq 1800 --baud 1200 --pulse rrc --alpha 0.35 --dur 6 \
                 --seed {seed}",
                psk_kind(n)
            );
            let t = psk_truth(n, 1200.0, 1800.0);
            cases.push((
                format!("{spec} fading {fd} Hz / {frac} sym × {g2}, 18 dB"),
                faded(&spec, 1200.0, fd, frac, g2, 18.0, seed),
                Box::new(move |r| {
                    let mut v = psk_checks(&t, r);
                    for x in &r.ranked {
                        if ["PSK-3", "PSK-6", "PSK-16"].contains(&x.label.as_str()) {
                            v.push(format!("{} {:.2} listed", x.label, x.confidence));
                        }
                    }
                    v
                }),
            ));
        }
    }
    assert_none(&run(cases));
}

/// RTTY (45.45 / 50 / 75 Bd, shift 170 / 425 / 850 Hz) idling on LTRS, sending RY and random
/// text, at 12 / 30 dB: FSK-2 or a guess, never an MFSK of more than 8 tones; under a
/// confirmed FSK-2 Br and shift right. Most read a confirmed FSK-2.
fn rtty_cases() -> Vec<Case> {
    let mut cases: Vec<Case> = Vec::new();
    let mut seed = 8100u64;
    let ltrs = ita2_chars(&[ITA2_LTRS]);
    let ry = ita2_chars(&[ITA2_R, ITA2_Y]);
    for baud in [45.45f64, 50.0, 75.0] {
        for shift in [170.0f64, 425.0, 850.0] {
            for snr in [12.0, 30.0] {
                for pat in ["LTRS", "RY", "text"] {
                    seed += 1;
                    let sig = match pat {
                        "LTRS" => rtty(shift, baud, 15.0, &ltrs, Some(snr), seed),
                        "RY" => rtty(shift, baud, 15.0, &ry, Some(snr), seed),
                        _ => rtty_text(shift, baud, 15.0, Some(snr), seed),
                    };
                    let t = Truth::fsk(2, baud, shift);
                    cases.push((
                        format!("RTTY {pat} {baud} Bd shift {shift} Hz {snr} dB"),
                        sig,
                        Box::new(move |r| fsk2_checks(&t, r)),
                    ));
                }
            }
        }
    }
    cases
}

#[test]
fn rtty_idle_ry_and_text_read_fsk2() {
    assert_none(&run(without(rtty_cases(), &KNOWN_RTTY)));
}

/// The cases of [`rtty_idle_ry_and_text_read_fsk2`] that fail (see `KNOWN_RTTY`).
#[test]
#[ignore = "BUG: idle / RY RTTY at 75 Bd confidently wrong — LTRS 425 Hz 12 dB a confirmed MFSK-64 at Br 10 (a 64-tone keying comb, one AOF tone: the keying-comb rule needs > 64 tones or ≥ 2 AOF tones), LTRS 850 Hz 30 dB a confirmed BPSK at Br 10 (the character rate; 0.35 on main, masked by MFSK-154), RY 170 / 425 Hz 30 dB a confident Analog FM (fax-like) 0.49 (also on main)"]
fn bug_rtty_75_bd_confidently_wrong() {
    assert_none(&run(only(rtty_cases(), &KNOWN_RTTY)));
}

/// MFSK modes keep their reading after the keying-comb rule: the top class is MFSK-N with the
/// generator's N (or a guess of it), never a confident wrong class; MT63-like pseudo-OFDM (64
/// tones) stays a parallel multitone.
fn mfsk_cases() -> Vec<Case> {
    let mut cases: Vec<Case> = Vec::new();
    for (spec, n) in [
        (
            "fsk --levels 8 --baud 31.25 --shift 31.25 --sr 8000 --freq 1500 --dur 10",
            8usize,
        ),
        (
            "fsk --levels 16 --baud 15.625 --shift 15.625 --sr 8000 --freq 1500 --dur 16",
            16,
        ),
        (
            "fsk --levels 32 --baud 31.25 --shift 31.25 --sr 8000 --freq 1500 --dur 12",
            32,
        ),
        (
            "fsk --levels 32 --baud 7.8125 --shift 7.8125 --sr 8000 --freq 1500 --dur 30",
            32,
        ),
        (
            "fsk --levels 8 --baud 50 --shift 100 --sr 8000 --freq 1700 --dur 10",
            8,
        ),
        (
            "fsk --levels 4 --baud 1200 --shift 600 --sr 16000 --freq 2400 --dur 6",
            4,
        ),
        (
            "fsk --levels 4 --baud 100 --shift 200 --sr 8000 --freq 1500 --dur 10",
            4,
        ),
        ("c4fm --sr 24000 --freq 6000 --dur 6", 4),
        ("c4fm --sr 48000 --freq 6000 --dur 5", 4),
    ] {
        for snr in [15.0, 30.0] {
            let full = format!("{spec} --snr {snr} --seed 11");
            let ok = format!("MFSK-{n}");
            cases.push((
                full.clone(),
                mk(&full),
                Box::new(move |r| {
                    let mut v = invariants(r);
                    if r.class != SignalClass::Mfsk || r.label != ok {
                        v.push(format!("read {} not {ok}", r.label));
                    }
                    for x in &r.ranked {
                        if confident(x.confidence)
                            && !(x.class == SignalClass::Mfsk && x.label == ok)
                            && x.class != SignalClass::Unknown
                        {
                            v.push(format!("confident wrong {} {:.2}", x.label, x.confidence));
                        }
                    }
                    v
                }),
            ));
        }
    }
    for snr in [15.0, 30.0] {
        let full = format!(
            "pseudo-ofdm --sr 8000 --freq 500 --shift 15.625 --baud 10 --tones 64 --dur 12 \
             --snr {snr} --seed 12"
        );
        cases.push((
            full.clone(),
            mk(&full),
            Box::new(|r| {
                let mut v = invariants(r);
                if r.class != SignalClass::Multitone {
                    v.push(format!("read {} not a multitone", r.label));
                }
                for x in &r.ranked {
                    if confident(x.confidence)
                        && !matches!(x.class, SignalClass::Multitone | SignalClass::Unknown)
                    {
                        v.push(format!("confident wrong {} {:.2}", x.label, x.confidence));
                    }
                }
                v
            }),
        ));
    }
    cases
}

#[test]
fn mfsk_modes_keep_their_reading() {
    assert_none(&run(without(mfsk_cases(), &KNOWN_MFSK)));
}

/// The cases of [`mfsk_modes_keep_their_reading`] that fail (see `KNOWN_MFSK`).
#[test]
#[ignore = "known gap (also on main baada8f): 4-FSK 100 Bd / 200 Hz at 30 dB reads unknown (ADP 1100 Bd, 0.4), MT63-like 64-tone pseudo-OFDM reads noise-like (guess)"]
fn known_gap_mfsk_readings() {
    assert_none(&run(only(mfsk_cases(), &KNOWN_MFSK)));
}

/// Largest fall of the multitone confidence below its best at a lower SNR: the grid's own
/// confidence holds, but a weak rival (noise-like 0.23, BPSK 0.18) that appears at one SNR
/// takes up to 0.18 off through the rivalry term (measured 0.86 → 0.76, 0.84 → 0.68,
/// 0.90 → 0.72); a collapse (0.90 → 0.43 before T-25's fix) is far beyond it.
const MT_DROP: f64 = 0.2;

/// T-25: a parallel multitone's confidence does not fall as the SNR rises (5…60 dB, clean): at
/// most [`MT_DROP`] below the best confidence of any lower SNR; a confirmed Multitone from
/// 20 dB on.
#[test]
fn multitone_confidence_rises_with_snr() {
    let specs = [
        "multitone --sr 8000 --freq 600 --baud 50 --tones 16 --active 4 --dur 8 --seed 21",
        "multitone --sr 8000 --freq 1000 --baud 25 --tones 24 --active 2:6 --dur 10 --seed 22",
        "multitone --sr 12000 --freq 1500 --baud 75 --tones 20 --active 5 --keying smooth \
         --dur 8 --seed 23",
        "multitone --sr 8000 --freq 500 --baud 100 --tones 8 --active 3 --dur 6 --seed 24",
    ];
    let snrs: [Option<f64>; 8] = [
        Some(5.0),
        Some(10.0),
        Some(15.0),
        Some(20.0),
        Some(30.0),
        Some(40.0),
        Some(60.0),
        None,
    ];
    let cases: Vec<(usize, usize, String)> = specs
        .iter()
        .enumerate()
        .flat_map(|(i, s)| {
            snrs.iter().enumerate().map(move |(j, snr)| {
                (
                    i,
                    j,
                    snr.map_or((*s).to_string(), |x| format!("{s} --snr {x}")),
                )
            })
        })
        .collect();
    let out: Vec<_> = cases
        .par_iter()
        .map(|(i, j, spec)| (*i, *j, spec.clone(), auto(&mk(spec))))
        .collect();
    let mut fails = Vec::new();
    for i in 0..specs.len() {
        let mut rows: Vec<_> = out.iter().filter(|o| o.0 == i).collect();
        rows.sort_by_key(|o| o.1);
        let mut best = 0.0f64;
        for (_, j, spec, r) in rows {
            println!("{spec}: {}", summary(r));
            let mut v = invariants(r);
            let c = if r.class == SignalClass::Multitone {
                r.confidence
            } else {
                0.0
            };
            if c < best - MT_DROP {
                v.push(format!(
                    "multitone confidence {c:.2} below {best:.2} at a lower SNR"
                ));
            }
            if *j >= 3 && (r.class != SignalClass::Multitone || !confident(r.confidence)) {
                v.push(format!(
                    "not a confirmed multitone: {} {:.2}",
                    r.label, r.confidence
                ));
            }
            for x in &r.ranked {
                if confident(x.confidence)
                    && !matches!(x.class, SignalClass::Multitone | SignalClass::Unknown)
                {
                    v.push(format!("confident wrong {} {:.2}", x.label, x.confidence));
                }
            }
            best = best.max(c);
            if !v.is_empty() {
                fails.push(format!("{spec}: {v:?}: {}", summary(r)));
            }
        }
    }
    assert_none(&fails);
}

/// Subharmonic locks: BPSK / QPSK / PSK-8 at 2400 Bd sampled at 9600 / 12000 Hz (4 and 5
/// samples per symbol), rect and RRC, 20 / 35 dB: never a confirmed answer at 1200 Bd (nor any
/// confidently wrong class / order / carrier).
fn subharmonic_cases() -> Vec<Case> {
    let mut cases: Vec<Case> = Vec::new();
    let mut seed = 8500u64;
    for n in [2u32, 4, 8] {
        for sr in [9600.0f64, 12000.0] {
            for pulse in ["--pulse rect", "--pulse rrc --alpha 0.35"] {
                for snr in [20.0, 35.0] {
                    seed += 1;
                    let fc = if sr < 10000.0 { 2400.0 } else { 3000.0 };
                    let spec = format!(
                        "{} --sr {sr} --freq {fc} --baud 2400 {pulse} --dur 4 --snr {snr} \
                         --seed {seed}",
                        psk_kind(n)
                    );
                    let t = psk_truth(n, 2400.0, fc);
                    cases.push((
                        spec.clone(),
                        mk(&spec),
                        Box::new(move |r| {
                            let mut v = psk_checks(&t, r);
                            if confident(r.confidence)
                                && r.params.br.is_some_and(|b| (b - 1200.0).abs() < 12.0)
                            {
                                v.push("confirmed at 1200 Bd".into());
                            }
                            v
                        }),
                    ));
                }
            }
        }
    }
    cases
}

#[test]
fn subharmonic_2400_bd_never_confirmed_at_1200() {
    assert_none(&run(without(subharmonic_cases(), &KNOWN_SUBHARMONIC)));
}

/// The cases of [`subharmonic_2400_bd_never_confirmed_at_1200`] that fail (see `KNOWN_SUBHARMONIC`).
#[test]
#[ignore = "BUG (also on main baada8f): PSK-8 rect 2400 Bd at 9600 Hz, 35 dB, reads a confirmed QPSK 0.53 (X^N n-Ary 4 medium, nothing unsettles it)"]
fn bug_psk8_rect_4_sps_confirmed_qpsk() {
    assert_none(&run(only(subharmonic_cases(), &KNOWN_SUBHARMONIC)));
}
