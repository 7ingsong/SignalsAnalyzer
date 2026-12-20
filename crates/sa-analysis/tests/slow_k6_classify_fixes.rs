//! K-4 fixes after 0.14.0 (GitHub #10 follow-up), on synthetic signals with known parameters:
//!
//! * a serial-tone modem whose frames repeat a BPSK sync (an X² line from its periodic symbols
//!   only) is read by the order measured on its equalized symbols: a STANAG 4285-like record
//!   (80-symbol sync in each 256-symbol frame of 8-PSK, RRC 0.35 at 2400 Bd, 8000 Hz) is a
//!   PSK-8 with the STANAG 4285 probe found, the same framing with QPSK data a QPSK (never a
//!   PSK-8), another frame length with 8-PSK data a PSK-8; a BPSK whose frames repeat a BPSK
//!   probe stays a BPSK;
//! * an FM facsimile (120 lines per minute) is an analog FM, confirmed from its frequency
//!   track repeating with the image lines; FSK data, an ITA-2 idling on a repeated character
//!   and voice (SSB or FM) never read so;
//! * a lightly modulated AM is no confident CW; a carrier under QSB is a confirmed CW.

mod k_common;
#[path = "p57t_common/mod.rs"]
mod p57t_common;

use k_common::*;
use rayon::prelude::*;
use sa_analysis::classify::{ClassifyResult, GUESS_CAP, SignalClass};
use sa_core::Signal;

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
        let ev = &r.ranked[0].evidence;
        assert!(
            ev.iter().any(|e| e.contains("the data are PSK-8")),
            "{what}: {}",
            summary(&r)
        );
        assert!(
            ev.iter().any(|e| e.contains("STANAG 4285 probe found")),
            "{what}: {}",
            summary(&r)
        );
    }
}

/// The reviewer's case: QPSK data with an 80-symbol BPSK sync in each 256-symbol frame (the
/// STANAG 4285 frame length at 2400 Bd) — the order is measured on the symbols, so it is a
/// QPSK, never a PSK-8 (clean at 20 and 10 dB; through multipath at least no PSK-8); 8-PSK
/// data under a 40-symbol sync in 200-symbol frames (no STANAG framing) is a PSK-8.
#[test]
fn the_order_under_a_periodic_sync_is_measured_on_the_symbols() {
    use sa_gen::Constellation;
    let cases: Vec<(&str, Constellation, usize, f64, bool)> = vec![
        (
            "QPSK + BPSK sync, 20 dB",
            Constellation::Qpsk,
            176,
            20.0,
            false,
        ),
        (
            "QPSK + BPSK sync, 10 dB",
            Constellation::Qpsk,
            176,
            10.0,
            false,
        ),
        (
            "QPSK + BPSK sync, multipath",
            Constellation::Qpsk,
            176,
            20.0,
            true,
        ),
        (
            "8-PSK + BPSK sync, 200-symbol frames",
            Constellation::Psk8,
            160,
            20.0,
            false,
        ),
    ];
    let rs: Vec<(&str, Constellation, bool, ClassifyResult)> = cases
        .par_iter()
        .map(|&(what, c, data, snr, mp)| {
            let sync = if data == 160 { 40 } else { 80 };
            let (pts, _) = p57t_common::framed(c, Constellation::Bpsk, data, sync, 120, 21);
            (what, c, mp, auto(&p57t_common::record(&pts, snr, mp)))
        })
        .collect();
    for (what, c, mp, r) in rs {
        println!("{what}: {}", summary(&r));
        if c == Constellation::Qpsk {
            assert_ne!(r.label, "PSK-8", "{what}: {}", summary(&r));
            assert_ne!(r.params.n_ary, Some(8), "{what}");
            no_confident_label(&r, "PSK-8", what);
            if !mp {
                assert_eq!(r.label, "QPSK", "{what}: {}", summary(&r));
                assert_eq!(r.params.n_ary, Some(4), "{what}");
            }
        } else {
            assert_eq!(r.label, "PSK-8", "{what}: {}", summary(&r));
            assert_eq!(r.params.n_ary, Some(8), "{what}");
        }
    }
}

/// The reviewer's re-review case: QAM / APSK data under an 80-symbol BPSK sync in 256-symbol
/// frames (2400 Bd, 20–25 dB) — its unit symbols still have moments (16-QAM r₄ 0.36) and its
/// modulus has rings: never a confirmed PSK, no n-Ary of a PSK.
#[test]
fn qam_and_apsk_under_a_periodic_sync_are_no_confirmed_psk() {
    use sa_gen::Constellation;
    let apsk = |r: &mut dyn FnMut() -> u64| -> (f64, f64) {
        let k = r() % 16;
        let (rad, a) = if k < 4 {
            (
                1.0 / 2.57,
                std::f64::consts::FRAC_PI_4 + std::f64::consts::FRAC_PI_2 * k as f64,
            )
        } else {
            (
                1.0,
                std::f64::consts::PI / 12.0 + std::f64::consts::PI / 6.0 * (k - 4) as f64,
            )
        };
        (rad * a.cos(), rad * a.sin())
    };
    let mut cases: Vec<(String, p57t_common::Points, f64)> = Vec::new();
    for (name, c) in [
        ("16-QAM", Constellation::Qam16),
        ("32-QAM", Constellation::Qam32),
        ("64-QAM", Constellation::Qam64),
    ] {
        for snr in [25.0, 20.0] {
            let (pts, _) = p57t_common::framed(c, Constellation::Bpsk, 176, 80, 120, 31);
            cases.push((format!("{name} + BPSK sync, {snr} dB"), pts, snr));
        }
    }
    {
        let (sync_pts, _) =
            p57t_common::framed(Constellation::Bpsk, Constellation::Bpsk, 0, 80, 1, 32);
        let mut r = p57t_common::rng(33);
        let mut pts = Vec::new();
        for _ in 0..120 {
            pts.extend((0..176).map(|_| apsk(&mut r)));
            pts.extend(sync_pts.iter().copied());
        }
        cases.push(("16-APSK + BPSK sync, 25 dB".into(), pts, 25.0));
    }
    let rs: Vec<(String, ClassifyResult)> = cases
        .into_par_iter()
        .map(|(w, pts, snr)| (w, auto(&p57t_common::record(&pts, snr, false))))
        .collect();
    for (what, r) in rs {
        println!("{what}: {}", summary(&r));
        no_confident(&r, SignalClass::Psk, &what);
        assert!(
            !matches!(r.params.n_ary, Some(4 | 8)) || r.class != SignalClass::Psk,
            "{what}: {}",
            summary(&r)
        );
    }
}

fn no_confident_label(r: &ClassifyResult, label: &str, what: &str) {
    for x in r.ranked.iter().filter(|x| x.label == label) {
        assert!(
            x.confidence <= GUESS_CAP + 1e-9,
            "{what}: confident {label}: {}",
            summary(r)
        );
    }
}

/// The reviewer's idle-RTTY cases: an ITA-2 at 50 Bd (1.5 stop bits) idling on a repeated
/// character repeats its frequency track every character (0.15 s) — no image line, so no
/// analog FM (it read a confirmed one with ×0.3 on its FSK-2), and no frame-comb PSK reading
/// of its X² comb; voice, SSB or narrow-band FM, is no facsimile either.
#[test]
fn idle_rtty_and_voice_are_no_analog_fm() {
    const ALT: [u8; 5] = [1, 0, 1, 0, 1];
    const RY: [u8; 5] = [0, 1, 0, 1, 0];
    const LTRS: [u8; 5] = [1; 5];
    let mut cases: Vec<(String, Signal)> = [
        (ALT, 170.0, 20.0),
        (ALT, 170.0, 8.0),
        (ALT, 450.0, 3.0),
        (RY, 850.0, 8.0),
        (RY, 450.0, 8.0),
        (LTRS, 450.0, 6.0),
        (LTRS, 450.0, 20.0),
    ]
    .iter()
    .enumerate()
    .map(|(i, &(bits, shift, snr))| {
        (
            format!("ITA-2 idle {bits:?} shift {shift} at {snr} dB"),
            noisy(
                &real(ita2_idle(8000.0, 15.0, 1500.0, shift, 50.0, bits), 8000.0),
                snr,
                30 + i as u64,
            ),
        )
    })
    .collect();
    cases.push((
        "SSB voice".into(),
        noisy(&real(voice_like(8000.0, 15.0, 7), 8000.0), 25.0, 7),
    ));
    for seed in [8u64, 9] {
        cases.push((
            format!("FM voice seed {seed}"),
            noisy(
                &real(fm_voice(8000.0, 15.0, 1500.0, 600.0, seed), 8000.0),
                20.0,
                seed,
            ),
        ));
    }
    let rs: Vec<(String, ClassifyResult)> =
        cases.into_par_iter().map(|(w, s)| (w, auto(&s))).collect();
    for (what, r) in rs {
        println!("{what}: {}", summary(&r));
        assert_ne!(r.label, "Analog FM (fax-like)", "{what}: {}", summary(&r));
        no_confident_label(&r, "Analog FM (fax-like)", &what);
        assert!(
            r.ranked.iter().all(|x| !x.label.contains("n-Ary")),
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
