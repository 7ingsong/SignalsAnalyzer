//! K-4 follow-up (classifier channel robustness): goldens for the confident-wrong answers fixed
//! after the K-4 merge — an FSK idling on its mark (no CW / AM), rect QPSK / PSK-8 at 4–5
//! samples per symbol (no MSK from the clock lines), a rect BPSK whose ADP Br is half of X^N's
//! (no confirmation at ×½), an ITA-2 whose X³ line sits on its mark tone (no PSK-3), one tone
//! of an FSK-2 at 0 dB (no CW), the shift of an h = 1 FSK-2 at 0–3 dB (X^N's exact tone
//! lines).

mod k4t_common;
mod k5t_common;
mod k_common;

use k_common::*;
use k4t_common::{Truth, assert_k4, biased_bits, make_args, psk_args, two_tone};
use sa_analysis::classify::{ClassifyResult, GUESS_CAP, SignalClass};

fn no_confident(r: &ClassifyResult, classes: &[SignalClass], what: &str) {
    for x in r.ranked.iter().filter(|x| classes.contains(&x.class)) {
        assert!(
            x.confidence <= GUESS_CAP + 1e-9,
            "{what}: {} {:.2}: {}",
            x.label,
            x.confidence,
            summary(r)
        );
    }
}

fn args(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| s.to_string()).collect()
}

/// ITA-2 bursts of `chars` characters (1.5 stop bits) between mark idles of `idle` ± 50 %
/// bits, `total` bits in all: a teleprinter idling on mark most of the time.
fn idle_frames(chars: usize, idle: f64, total: f64, seed: u64) -> Vec<(bool, f64)> {
    let mut r = sa_gen::Rng::new(seed);
    let mut v = Vec::new();
    let mut n = 0.0;
    while n < total {
        let i = idle * (0.5 + r.uniform());
        v.push((true, i));
        n += i;
        for _ in 0..chars {
            v.push((false, 1.0));
            for _ in 0..5 {
                v.push((r.uniform() < 0.5, 1.0));
            }
            v.push((true, 1.5));
            n += 7.5;
        }
    }
    v
}

/// An FSK case: name, Br, shift, sample rate, centre, keyed elements, seed.
type FskCase = (String, f64, f64, f64, f64, Vec<(bool, f64)>, u64);

/// Item 1: an FSK idling on its mark (85 % of the time) whose automatic band holds only the
/// mark tone reads as a carrier with mirror-symmetric sidebands; its envelope drops to the
/// floor whenever the space tone is sent, so it is no confirmed AM (nor CW). A carrier with
/// AM speech stays confirmed AM.
#[test]
fn fsk_idling_on_mark_is_no_confident_am_or_cw() {
    let cases: Vec<FskCase> = vec![
        (
            "idle 75 Bd shift 375".into(),
            75.0,
            375.0,
            8000.0,
            1800.0,
            idle_frames(2, 32.0, 600.0, 7053),
            7053,
        ),
        (
            "idle 300 Bd shift 900".into(),
            300.0,
            900.0,
            8000.0,
            1800.0,
            idle_frames(2, 32.0, 2400.0, 7109),
            7109,
        ),
        (
            "biased 0.85, 50 Bd shift 850".into(),
            50.0,
            850.0,
            8000.0,
            1800.0,
            biased_bits(400, 0.85, 5147),
            5147,
        ),
    ];
    for (what, br, shift, sr, fc, el, seed) in cases {
        let v = two_tone(sr, fc, shift, br, &el, 0.5);
        let r = auto(&noisy(&real(v, sr), 10.0, seed));
        println!("{what}: {}", summary(&r));
        no_confident(&r, &[SignalClass::Analog, SignalClass::Cw], &what);
        if let Some(x) = r.ranked.iter().find(|x| x.label == "Analog (AM)") {
            assert!(
                x.evidence.iter().any(|e| e.contains("drops to the floor")),
                "{what}: {:?}",
                x.evidence
            );
        }
    }
    for seed in [11u64, 12] {
        let r = auto(&noisy(
            &real(am(8000.0, 6.0, 1500.0, seed), 8000.0),
            25.0,
            seed,
        ));
        assert_eq!(r.label, "Analog (AM)", "seed {seed}: {}", summary(&r));
        assert!(r.confidence > GUESS_CAP, "seed {seed}: {}", summary(&r));
    }
}

/// Item 1 (X² line between the tones): an FSK-2 with h = 10 idling on mark, whose X² line lies
/// halfway between its two AOF tones, is no confident BPSK; the FSK-2 leads.
#[test]
fn fsk2_line_between_its_tones_is_no_confident_bpsk() {
    let (br, shift, sr, fc, seed) = (100.0, 1000.0, 8000.0, 2500.0, 5348u64);
    let v = two_tone(sr, fc, shift, br, &biased_bits(800, 0.85, seed), 0.5);
    let r = auto(&noisy(&real(v, sr), 25.0, seed));
    println!("{}", summary(&r));
    no_confident(&r, &[SignalClass::Psk, SignalClass::Qam], "h 10");
    assert_eq!(r.class, SignalClass::Fsk2, "{}", summary(&r));
    assert_k4(&Truth::fsk(2, br, shift), &r, "h 10");
}

/// The FSK-pair rule must not take a rect PSK's carrier dwell for an FSK-2: the K-4 property
/// sweep's case #48 (rect BPSK 1800 Bd at 24000 Hz, carrier 6214 Hz, tilt and echo, 22.5 dB)
/// has AOF tones at the carrier (95 % of the blocks) and 2100 Hz below it whose one-point runs
/// last 0.6 of a symbol (the 8-sample block); it stays a confident BPSK.
#[test]
fn rect_bpsk_carrier_dwell_is_no_fsk_pair() {
    let mut rng = sa_gen::Rng::new(0x4b34_0400);
    let c = (0..=48)
        .map(|i| k5t_common::random_case(&mut rng, i, false))
        .last()
        .unwrap();
    assert!(c.name.starts_with("#48 Bpsk 24000 6214 1800"), "{}", c.name);
    let r = auto(&k5t_common::signal(&c));
    println!("{}: {}", c.name, summary(&r));
    assert_eq!(r.label, "BPSK", "{}", summary(&r));
    assert!(r.confidence > GUESS_CAP, "{}", summary(&r));
}

/// Item 2: rect QPSK / PSK-8 at 2400 Bd sampled at 9600 / 12000 Hz with the carrier at 1800 Hz:
/// the clock lines 1·Br and 2·Br of z² are an MSK's X² pair 2·Fc ± Br/2, but AOF is good in
/// only 52–64 % of the blocks (the phase steps): no confident MSK. An MSK at the same rate,
/// carrier and sample rates stays a confident MSK.
#[test]
fn rect_psk_at_four_samples_per_symbol_is_no_confident_msk() {
    for (n, sr, snr, seed) in [
        (4u32, 9600.0, 12.0, 1u64),
        (4, 9600.0, 25.0, 2),
        (4, 12000.0, 12.0, 1),
        (8, 9600.0, 12.0, 1),
        (8, 9600.0, 25.0, 2),
        (8, 12000.0, 12.0, 2),
    ] {
        let r = auto(&make_args(&psk_args(
            n, sr, 1800.0, 2400.0, false, snr, seed,
        )));
        let what = format!("rect PSK-{n} sr {sr} {snr} dB");
        println!("{what}: {}", summary(&r));
        assert_k4(&Truth::psk(n, 2400.0, 1800.0), &r, &what);
        if let Some(x) = r.ranked.iter().find(|x| x.class == SignalClass::Msk) {
            assert!(
                x.evidence
                    .iter()
                    .any(|e| e.contains("clock lines of a rect PSK")),
                "{what}: {:?}",
                x.evidence
            );
        }
    }
    for (sr, snr) in [(9600.0, 12.0), (12000.0, 12.0), (9600.0, 25.0)] {
        let a = args(&[
            "msk",
            "--sr",
            &sr.to_string(),
            "--freq",
            "1800",
            "--baud",
            "2400",
            "--dur",
            "4",
            "--snr",
            &snr.to_string(),
            "--seed",
            "1",
        ]);
        let r = auto(&make_args(&a));
        assert_eq!(
            r.class,
            SignalClass::Msk,
            "MSK sr {sr} {snr}: {}",
            summary(&r)
        );
        assert!(
            r.confidence > GUESS_CAP,
            "MSK sr {sr} {snr}: {}",
            summary(&r)
        );
    }
}

/// Item 3: rect BPSK at 2400 Bd sampled at 9600 Hz: ADP locks at 1200 Bd, half of X^N's Br from
/// its ±Br sidelines. Half of X^N's Br confirms nothing: no confident answer with Br 1200.
#[test]
fn adp_at_half_the_xn_br_confirms_no_psk() {
    for (snr, seed) in [(12.0, 1u64), (25.0, 1), (25.0, 2)] {
        let r = auto(&make_args(&psk_args(
            2, 9600.0, 1800.0, 2400.0, false, snr, seed,
        )));
        let what = format!("rect BPSK 9600 Hz {snr} dB seed {seed}");
        println!("{what}: {}", summary(&r));
        assert_k4(&Truth::psk(2, 2400.0, 1800.0), &r, &what);
        if r.tools
            .adp
            .as_ref()
            .and_then(|a| a.br)
            .is_some_and(|b| (b - 1200.0).abs() < 12.0)
            && let Some(x) = r.ranked.iter().find(|x| x.label == "BPSK")
        {
            assert!(x.confidence <= GUESS_CAP + 1e-9, "{what}: {}", summary(&r));
            assert!(
                x.evidence.iter().any(|e| e.contains("subharmonic")),
                "{what}: {:?}",
                x.evidence
            );
        }
    }
}

/// Item 5: ITA-2 at 75 Bd, shift 425 Hz, 11025 Hz, 2 stop bits, no noise: X³'s line sits on the
/// mark tone (h 5.67) and ADP's clock agrees; the two AOF tones are both symbols, so the line
/// is the FSK's, not a PSK-3 carrier.
#[test]
fn ita2_line_on_its_mark_tone_is_no_confident_psk3() {
    let frames = k4t_common::ita2_frames(93, 2.0, 105);
    let r = auto(&real(
        two_tone(11025.0, 2000.0, 425.0, 75.0, &frames, 0.5),
        11025.0,
    ));
    println!("{}", summary(&r));
    no_confident(&r, &[SignalClass::Psk, SignalClass::Qam], "ITA-2");
    assert_k4(&Truth::fsk(2, 75.0, 425.0), &r, "ITA-2");
    assert_eq!(r.class, SignalClass::Fsk2, "{}", summary(&r));
}

/// Item 6: an FSK-2 at 1200 Bd with h = 1 at 0 dB (9600 Hz): the automatic band isolates one
/// tone line, which holds nearly all the power above the floor, but the tone is there half of
/// the time (corrected kurtosis 1.25): no confident CW. A steady carrier at 0 dB stays CW.
#[test]
fn one_tone_of_an_fsk2_at_0_db_is_no_confident_cw() {
    for seed in [701u64, 802] {
        let a = args(&[
            "fsk", "--levels", "2", "--sr", "9600", "--freq", "1500", "--baud", "1200", "--shift",
            "1200", "--dur", "6", "--snr", "0", "--seed",
        ]);
        let mut a = a;
        a.push(seed.to_string());
        let r = auto(&make_args(&a));
        println!("seed {seed}: {}", summary(&r));
        no_confident(&r, &[SignalClass::Cw], "FSK-2 0 dB");
        // The keyed tone stays above the CW bound also on its normalised kurtosis (the QSB
        // relief of CW_KC_MAX must not let it through).
        assert!(
            r.features.kurtosis_normalised > sa_analysis::classify::rules::CW_KC_MAX,
            "seed {seed}: normalised kurtosis {}",
            r.features.kurtosis_normalised
        );
    }
    for sr in ["8000", "9600"] {
        let r = auto(&make(&[
            "tone", "--sr", sr, "--dur", "5", "--freq", "900", "--snr", "-3", "--seed", "3",
        ]));
        assert_eq!(r.class, SignalClass::Cw, "sr {sr}: {}", summary(&r));
        assert!(r.confidence > GUESS_CAP, "sr {sr}: {}", summary(&r));
    }
}

/// Item 7: an FSK-2 with h = 1 at 0–3 dB: AOF's tones are pulled towards the centre (the shift
/// 6 % low); X^N's plain-spectrum tone lines are exact and give the tones and the shift.
#[test]
fn h1_fsk2_shift_at_low_snr_comes_from_the_tone_lines() {
    for (br, snr, seed) in [(300.0, 3.0, 707u64), (300.0, 3.0, 808), (125.0, 0.0, 709)] {
        let a = args(&[
            "fsk",
            "--levels",
            "2",
            "--sr",
            "8000",
            "--freq",
            "1500",
            "--baud",
            &br.to_string(),
            "--shift",
            &br.to_string(),
            "--dur",
            "6",
            "--snr",
            &snr.to_string(),
            "--seed",
            &seed.to_string(),
        ]);
        let r = auto(&make_args(&a));
        let what = format!("FSK-2 h 1 {br} Bd {snr} dB seed {seed}");
        println!("{what}: {}", summary(&r));
        assert_k4(&Truth::fsk(2, br, br), &r, &what);
        let shift = r
            .params
            .shift_hz
            .unwrap_or_else(|| panic!("{what}: no shift"));
        assert!(
            (shift - br).abs() <= 0.01 * br,
            "{what}: shift {shift:.2}: {}",
            summary(&r)
        );
    }
}
