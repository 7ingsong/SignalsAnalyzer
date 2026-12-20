//! K-4 fixes after 0.14.0 (GitHub #10 follow-up), on synthetic signals with known parameters:
//!
//! * a STANAG 4285-like serial-tone modem (an 80-symbol BPSK-like sync in each 256-symbol
//!   frame of 8-PSK, RRC 0.35 at 2400 Bd, 8000 Hz) has an X² line from its periodic symbols
//!   only: PSK-8 (the framing), never a confident BPSK; a BPSK whose frames repeat a BPSK
//!   probe stays a BPSK;
//! * an FM facsimile (120 lines per minute) is an analog FM, confirmed from its frequency
//!   track repeating with the image lines; FSK data never reads so;
//! * a lightly modulated AM is no confident CW; a carrier under QSB is a confirmed CW.

mod k_common;
#[path = "p57t_common/mod.rs"]
mod p57t_common;

use k_common::*;
use rayon::prelude::*;
use sa_analysis::classify::{ClassifyResult, GUESS_CAP, SignalClass};

fn no_confident(r: &ClassifyResult, class: SignalClass, what: &str) {
    for x in r.ranked.iter().filter(|x| x.class == class) {
        assert!(
            x.confidence <= GUESS_CAP + 1e-9,
            "{what}: confident {}: {}",
            x.label,
            summary(r)
        );
    }
}

/// STANAG 4285 framing, clean and through the multipath `[1, 0.5∠1.2, 0.3∠−2.5]`: PSK-8 with
/// the Br and the carrier; the BPSK reading of the sync's X² line is gone.
#[test]
fn stanag_4285_like_frames_are_psk8() {
    let rs: Vec<(bool, ClassifyResult)> = [false, true]
        .par_iter()
        .map(|&mp| {
            let s = p57t_common::record(&p57t_common::s4285_points(120, 5), 20.0, mp);
            (mp, auto(&s))
        })
        .collect();
    for (mp, r) in rs {
        let what = format!("S4285-like, multipath {mp}");
        println!("{what}: {}", summary(&r));
        assert_eq!(r.label, "PSK-8", "{what}: {}", summary(&r));
        assert_eq!(r.params.n_ary, Some(8), "{what}");
        let br = r.params.br.expect("a Br");
        assert!((br - 2400.0).abs() <= 24.0, "{what}: Br {br}");
        let fc = r.params.carrier.expect("a carrier");
        assert!((fc - 1800.0).abs() <= 0.03 * 2400.0, "{what}: carrier {fc}");
        assert!(
            r.ranked.iter().all(|x| x.label != "BPSK"),
            "{what}: {}",
            summary(&r)
        );
    }
}

/// BPSK data with a repeated BPSK probe in each frame: every symbol is BPSK, `z²` is constant
/// and its line holds most of the power — no frame-comb reading, still a BPSK.
#[test]
fn bpsk_with_a_periodic_bpsk_probe_stays_bpsk() {
    use sa_gen::Constellation;
    let (pts, _) = p57t_common::framed(Constellation::Bpsk, Constellation::Bpsk, 176, 80, 120, 9);
    let r = auto(&p57t_common::record(&pts, 20.0, false));
    println!("{}", summary(&r));
    assert_eq!(r.label, "BPSK", "{}", summary(&r));
    assert!(r.confidence > GUESS_CAP, "{}", summary(&r));
}

/// An FM facsimile at 120 lines per minute (black 1500 / white 2300 Hz): a confirmed analog FM
/// with the two extreme frequencies; FSK-2 / MFSK data (with their keying clocks) never reads
/// as one.
#[test]
fn fm_fax_is_analog_fm_and_fsk_is_not() {
    let rs: Vec<ClassifyResult> = [1u64, 2]
        .par_iter()
        .map(|&seed| {
            auto(&noisy(
                &real(fax_fm(11025.0, 20.0, 1900.0, seed), 11025.0),
                25.0,
                seed,
            ))
        })
        .collect();
    for r in rs {
        println!("fax: {}", summary(&r));
        assert_eq!(r.label, "Analog FM (fax-like)", "{}", summary(&r));
        assert!(r.confidence > GUESS_CAP, "{}", summary(&r));
        let t = &r.params.tones;
        assert!(
            t.len() == 2 && (t[0] - 1500.0).abs() < 30.0 && (t[1] - 2300.0).abs() < 30.0,
            "{t:?}"
        );
    }
    let fsk: Vec<(String, ClassifyResult)> = [
        "fsk --sr 8000 --freq 1500 --baud 50 --shift 450 --dur 10 --snr 20 --seed 3",
        "fsk --sr 8000 --freq 1500 --baud 300 --shift 600 --dur 10 --snr 20 --seed 3",
        "fsk --sr 8000 --freq 1500 --baud 1200 --shift 1200 --dur 10 --snr 20 --seed 3",
        "fsk --sr 8000 --freq 1500 --baud 100 --shift 200 --levels 4 --dur 10 --snr 20 --seed 3",
        "fsk --sr 11025 --freq 1900 --baud 100 --shift 800 --dur 10 --snr 6 --seed 4",
    ]
    .par_iter()
    .map(|a| {
        let v: Vec<&str> = a.split_whitespace().collect();
        (a.to_string(), auto(&make(&v)))
    })
    .collect();
    for (a, r) in fsk {
        println!("{a}: {}", summary(&r));
        assert!(
            r.ranked.iter().all(|x| x.label != "Analog FM (fax-like)"),
            "{a}: {}",
            summary(&r)
        );
    }
}

/// AM of voice-like audio with an RMS index of 0.03–0.1 (its 99 % band is the carrier alone):
/// never a confident CW; from 0.05 an AM reading leads.
#[test]
fn lightly_modulated_am_is_no_confident_cw() {
    let rs: Vec<(f64, ClassifyResult)> = [0.03, 0.05, 0.1]
        .par_iter()
        .map(|&m| {
            (
                m,
                auto(&noisy(
                    &real(am_index(8000.0, 10.0, 1500.0, m, 4), 8000.0),
                    30.0,
                    4,
                )),
            )
        })
        .collect();
    for (m, r) in rs {
        println!("AM {m}: {}", summary(&r));
        no_confident(&r, SignalClass::Cw, &format!("AM index {m}"));
        if m >= 0.05 {
            assert_eq!(r.label, "Analog (AM)", "AM index {m}: {}", summary(&r));
        }
    }
}

/// A carrier under QSB (0.2–1 Hz, 50–90 % deep) and in noise down to 0 dB: a confirmed CW.
#[test]
fn carrier_under_qsb_is_a_confirmed_cw() {
    let rs: Vec<(String, ClassifyResult)> = [
        (0.2, 0.5, 20.0),
        (0.5, 0.8, 20.0),
        (1.0, 0.9, 20.0),
        (0.3, 0.7, 10.0),
        (0.3, 0.7, 0.0),
    ]
    .par_iter()
    .map(|&(rate, depth, snr)| {
        let s = real(qsb_carrier(8000.0, 10.0, 1500.0, rate, depth), 8000.0);
        (
            format!("QSB {rate} Hz {depth} at {snr} dB"),
            auto(&noisy(&s, snr, 5)),
        )
    })
    .collect();
    for (what, r) in rs {
        println!("{what}: {}", summary(&r));
        assert_eq!(r.class, SignalClass::Cw, "{what}: {}", summary(&r));
        assert!(r.confidence > GUESS_CAP, "{what}: {}", summary(&r));
        assert!((r.params.carrier.unwrap() - 1500.0).abs() < 1.0, "{what}");
    }
}
