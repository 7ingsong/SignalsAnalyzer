//! Tester, fix7 (H-1…H-3, odd X^N powers): the automatic X^N search (`involution::auto`,
//! AUTO_ORDERS = 2, 3, 4, 6, 8, 12, 16) on signals made exactly as `sa gen` makes them
//! (`GenSpec` + `generate`), with noise (full-band SNR 15 dB) and carrier offsets, real and
//! I/Q (also negative carriers):
//!
//! * PSK-3 → order 3, PSK-8 → order 8 (never 3), BPSK / QPSK unchanged;
//! * FSK / MSK / GMSK / white noise are never reported as N = 3;
//! * the carrier read from the chosen line is within 0.1 Hz (Measurement of Freq target).

use rayon::prelude::*;
use sa_analysis::involution;
use sa_core::{Selection, Signal};
use sa_dsp::no_progress;

fn make(args: &[&str]) -> Signal {
    let spec = sa_gen::GenSpec::parse_args(args).unwrap_or_else(|e| panic!("{args:?}: {e}"));
    let g = sa_gen::generate(&spec, &sa_gen::no_progress).unwrap();
    Signal::new(g.samples, g.sample_rate, "gen")
}

fn auto(s: &Signal, band: Option<(f64, f64)>) -> involution::AutoHarmonics {
    let sel = match band {
        Some((a, b)) => Selection::default().with_freq(a, b),
        None => Selection::default(),
    };
    involution::auto(s, &sel, &no_progress).unwrap()
}

fn summary(a: &involution::AutoHarmonics) -> String {
    a.orders
        .iter()
        .map(|o| {
            format!(
                "N={} line={:?}",
                o.n,
                o.line.map(|l| (l.freq_n, l.carrier, l.snr_db, l.clear))
            )
        })
        .collect::<Vec<_>>()
        .join("; ")
}

/// PSK-M at `fc` (sr 8 kHz real or 48 kHz I/Q), RRC 0.35, 600 Bd, 6 s, SNR 15 dB.
fn psk(m: u32, fc: f64, complex: bool, seed: u32) -> Signal {
    let (o, f, s) = (m.to_string(), format!("{fc}"), seed.to_string());
    let mut a = vec![
        "psk", "--order", &o, "--pulse", "rrc", "--alpha", "0.35", "--freq", &f, "--baud", "600",
        "--dur", "6", "--amp", "0.3", "--snr", "15", "--seed", &s,
    ];
    if complex {
        a.extend(["--complex", "--sr", "48000"]);
    } else {
        a.extend(["--sr", "8000"]);
    }
    make(&a)
}

/// PSK-3 and PSK-8 (and 2, 4 as controls) at 15 dB, real and I/Q, carriers off the bin
/// grid, positive and negative: the smallest N with a line is the order, the carrier is
/// within 0.1 Hz. 8-PSK must not be reported as 3 (z³ of 8-PSK has no line).
#[test]
fn psk3_psk8_auto_with_noise_and_offset() {
    let cases: &[(u32, f64, bool)] = &[
        (3, 1800.37, false),
        (3, 1234.567, false),
        (3, 437.29, true),
        (3, -5123.41, true),
        (8, 1800.37, false),
        (8, 1234.567, false),
        (8, 437.29, true),
        (8, -5123.41, true),
        (2, 1517.3, false),
        (4, -2211.7, true),
    ];
    let fails: Vec<String> = cases
        .par_iter()
        .enumerate()
        .flat_map_iter(|(i, &(m, fc, complex))| {
            let mut fails = Vec::new();
            let s = psk(m, fc, complex, 100 + i as u32);
            for band in [Some((fc - 500.0, fc + 500.0)), None] {
                let a = auto(&s, band);
                let what = format!("PSK-{m} fc {fc} complex {complex} band {band:?}");
                let ok_order = a.order == Some(m) && a.n_ary == Some(m);
                let err = a.carrier.map(|c| (c - fc).abs());
                eprintln!(
                    "{what}: order {:?} n_ary {:?} carrier {:?} (err {:?})",
                    a.order, a.n_ary, a.carrier, err
                );
                if !ok_order || err.is_none_or(|e| e > 0.1) {
                    fails.push(format!(
                        "{what}: order {:?} carrier {:?}; {}",
                        a.order,
                        a.carrier,
                        summary(&a)
                    ));
                }
                assert!(m == 3 || a.order != Some(3), "{what}: reported as N = 3");
            }
            fails
        })
        .collect();
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// A frequency offset of the selection (carrier 120 Hz off the band centre, i.e. a band
/// picked by eye) still finds PSK-3 at N = 3 with the right carrier.
#[test]
fn psk3_band_off_centre() {
    let fc = 1650.25;
    let s = psk(3, fc, false, 7);
    let a = auto(&s, Some((fc - 380.0, fc + 620.0)));
    assert_eq!(a.order, Some(3), "{}", summary(&a));
    assert!((a.carrier.unwrap() - fc).abs() < 0.1, "{:?}", a.carrier);
}

/// FSK, MSK, GMSK and noise: N = 3 must never be chosen (the MSK pair check runs only at
/// even N; an odd order must not turn a CPFSK tone pair into a "PSK-3"). FSK with
/// h = 2/3 is excluded: z³ of it really has lines (h·3 = 2, integer), see
/// `fsk_h_two_thirds_at_x3` below.
#[test]
fn fsk_msk_not_detected_as_three() {
    let cases: Vec<(&str, Vec<&str>)> = vec![
        (
            "FSK-2 h=3",
            vec![
                "fsk", "--sr", "8000", "--freq", "1800", "--levels", "2", "--shift", "300",
                "--baud", "100", "--dur", "6", "--snr", "15",
            ],
        ),
        (
            "FSK-2 h=0.7",
            vec![
                "fsk", "--sr", "8000", "--freq", "1800", "--levels", "2", "--shift", "350",
                "--baud", "500", "--dur", "6", "--snr", "15",
            ],
        ),
        (
            "FSK-4 h=1.25",
            vec![
                "fsk", "--sr", "8000", "--freq", "1800", "--levels", "4", "--shift", "250",
                "--baud", "200", "--dur", "6", "--snr", "15",
            ],
        ),
        (
            "MSK real",
            vec![
                "msk", "--sr", "8000", "--freq", "1800", "--baud", "600", "--dur", "6", "--snr",
                "15",
            ],
        ),
        (
            "MSK I/Q -fc",
            vec![
                "msk",
                "--complex",
                "--sr",
                "48000",
                "--freq",
                "-3300",
                "--baud",
                "1200",
                "--dur",
                "3",
                "--snr",
                "15",
            ],
        ),
        (
            "GMSK",
            vec![
                "gmsk", "--sr", "8000", "--freq", "1500", "--baud", "500", "--bt", "0.3", "--dur",
                "6", "--snr", "15",
            ],
        ),
        (
            "noise",
            vec!["noise", "--sr", "8000", "--dur", "6", "--amp", "0.3"],
        ),
    ];
    let fails: Vec<String> = cases
        .par_iter()
        .flat_map_iter(|(name, args)| {
            let mut fails = Vec::new();
            let s = make(args);
            for band in [None, Some((1000.0, 2600.0))] {
                let band = if name.contains("I/Q") {
                    band.map(|_| (-4500.0, -2100.0))
                } else {
                    band
                };
                let a = auto(&s, band);
                eprintln!(
                    "{name} band {band:?}: order {:?} n_ary {:?} msk {:?}",
                    a.order,
                    a.n_ary,
                    a.msk_like.map(|p| p.carrier)
                );
                if a.order == Some(3) || a.n_ary == Some(3) {
                    fails.push(format!("{name} band {band:?}: N = 3; {}", summary(&a)));
                }
            }
            fails
        })
        .collect();
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// Informational: CPFSK with h = 2/3 has a true line at z³ (3·h = 2). Reported here so the
/// behaviour is visible; the test only requires that, if N = 3 is chosen, the "carrier" is
/// one of the tones' centre-related lines and not garbage (finite, inside the band).
#[test]
fn fsk_h_two_thirds_at_x3() {
    let s = make(&[
        "fsk", "--sr", "8000", "--freq", "1800", "--levels", "2", "--shift", "200", "--baud",
        "300", "--dur", "6", "--snr", "15",
    ]);
    let a = auto(&s, Some((1300.0, 2300.0)));
    eprintln!(
        "FSK h=2/3: order {:?} carrier {:?}; {}",
        a.order,
        a.carrier,
        summary(&a)
    );
    if let Some(c) = a.carrier {
        assert!(c.is_finite() && (1300.0..2300.0).contains(&c), "{c}");
    }
}

/// PSK-6: no line at 2, 3, 4, 8; the first is at 12 (a multiple of 6), which the search
/// maps to "n-Ary 4, probably QAM". PhasePlane now offers n-Ary 6, so 6-PSK should not be
/// reported as QAM / n-Ary 4.
#[test]
fn psk6_is_not_reported_as_qam4() {
    let fc = 1800.37;
    let s = psk(6, fc, false, 3);
    let a = auto(&s, Some((fc - 500.0, fc + 500.0)));
    eprintln!(
        "PSK-6: order {:?} n_ary {:?} qam {} carrier {:?}; {}",
        a.order,
        a.n_ary,
        a.qam_hint,
        a.carrier,
        summary(&a)
    );
    assert!(
        a.n_ary != Some(4) && !a.qam_hint,
        "PSK-6 reported as n-Ary {:?}{}",
        a.n_ary,
        a.qam_note()
    );
}

/// MSK on I/Q with a selected H band (the usual workflow: H markers around the signal) must
/// stay "MSK-like" (line pair) as without a band, and not become BPSK (n-Ary 2) from one
/// line of the X² pair. Real MSK with a band passes; I/Q at a negative carrier is checked
/// with several band widths.
#[test]
fn msk_iq_with_band_is_not_bpsk() {
    let s = make(&[
        "msk",
        "--complex",
        "--sr",
        "48000",
        "--freq",
        "-3300",
        "--baud",
        "1200",
        "--dur",
        "3",
        "--snr",
        "15",
    ]);
    let mut fails = Vec::new();
    for half in [800.0, 1200.0, 2000.0] {
        let a = auto(&s, Some((-3300.0 - half, -3300.0 + half)));
        eprintln!(
            "MSK I/Q band ±{half}: order {:?} msk {:?}; {}",
            a.order,
            a.msk_like.map(|p| p.carrier),
            summary(&a)
        );
        if a.n_ary.is_some() || a.msk_like.is_none() {
            fails.push(format!(
                "±{half}: n_ary {:?} msk {:?}",
                a.n_ary,
                a.msk_like.map(|p| p.carrier)
            ));
        }
    }
    // Same signal shifted to a positive carrier, real-valued counterpart for comparison.
    let r = make(&[
        "msk", "--sr", "8000", "--freq", "1800", "--baud", "1200", "--dur", "3", "--snr", "15",
    ]);
    let a = auto(&r, Some((600.0, 3000.0)));
    eprintln!(
        "MSK real 1200 Bd band ±1200: order {:?} msk {:?}",
        a.order,
        a.msk_like.map(|p| p.carrier)
    );
    if a.n_ary.is_some() || a.msk_like.is_none() {
        fails.push(format!("real ±1200: n_ary {:?}", a.n_ary));
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// dc_artefact must not reject a real carrier at (almost) 0 Hz of an I/Q record (e.g. after
/// Shift & resample or a receiver tuned to the carrier), also when the H band is picked
/// asymmetrically around it.
#[test]
fn iq_carrier_near_zero_is_not_an_artefact() {
    // The whole record and two asymmetric bands, one on each side of 0 Hz (the symmetric
    // ±500 Hz band was dropped: it lies between the whole record and the asymmetric bands).
    let mut fails: Vec<String> = [(2u32, 0.2), (3, 0.0), (3, -0.4), (4, 0.3), (8, 0.1)]
        .par_iter()
        .flat_map_iter(|&(m, fc)| {
            let mut fails = Vec::new();
            let s = psk(m, fc, true, 40 + m);
            for band in [None, Some((-350.0, 900.0)), Some((-1000.0, 420.0))] {
                let a = auto(&s, band);
                eprintln!(
                    "I/Q PSK-{m} fc {fc} band {band:?}: order {:?} carrier {:?}",
                    a.order, a.carrier
                );
                if a.order != Some(m) || a.carrier.is_none_or(|c| (c - fc).abs() > 0.1) {
                    fails.push(format!(
                        "PSK-{m} fc {fc} band {band:?}: order {:?} carrier {:?}; {}",
                        a.order,
                        a.carrier,
                        summary(&a)
                    ));
                }
            }
            fails
        })
        .collect();
    // Through an echo channel (`--multipath`, tilted spectrum: its centroid moves ~Br/4),
    // rect and RRC pulses, carrier exactly 0 Hz (review repro: BPSK rect ±900 became
    // "X^12 QAM @ 100 Hz").
    // (QPSK RRC through this channel has no clear X^4 line on main either — the comb pick
    // of harmonics(), not the DC rule — so it is not part of this check.)
    let echo: Vec<String> = [
        ("bpsk", 2u32, "rect"),
        ("bpsk", 2, "rrc"),
        ("qpsk", 4, "rect"),
    ]
    .par_iter()
    .flat_map_iter(|&(kind, m, pulse)| {
        let mut fails = Vec::new();
        {
            let s = make(&[
                kind,
                "--freq",
                "0",
                "--complex",
                "--baud",
                "1200",
                "--pulse",
                pulse,
                "--snr",
                "20",
                "--dur",
                "3",
                "--multipath",
            ]);
            for half in [900.0, 1200.0] {
                let a = auto(&s, Some((-half, half)));
                eprintln!(
                    "I/Q {kind} {pulse} multipath ±{half}: order {:?} carrier {:?}",
                    a.order, a.carrier
                );
                if a.order != Some(m) || a.carrier.is_none_or(|c| c.abs() > 0.1) {
                    fails.push(format!(
                        "{kind} {pulse} multipath ±{half}: order {:?} carrier {:?}; {}",
                        a.order,
                        a.carrier,
                        summary(&a)
                    ));
                }
            }
        }
        fails
    })
    .collect();
    fails.extend(echo);
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}
