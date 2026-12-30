//! Tester, K-4 sweeps (slow, release: `scripts/test.sh slow`): the "never confidently wrong"
//! goldens of `slow_k4t_golden.rs` over full setup matrices — RRC PSK-2/4/8 at the standard HF
//! carriers and rates (fc 1800 / 1500 Hz, Br 1200 / 2400, sr 8000 / 9600 / 11025 / 12000 Hz,
//! 48 signals), rect PSK at 1200 Bd (24) and rect BPSK at 2400 Bd (4), integer-h MFSK-3/4
//! (16), biased-data FSK-2 (9), FSK-2 through an echo / tilt (12) and rect OQPSK (8).
//! Each asserts no confident wrong class anywhere in the list and the Apply-relevant
//! parameters (Br, carrier, n-Ary, shift) absent or right under a confident top answer
//! (`k4t_common::check`; wrong parameters under a guess are printed as "soft").

mod k4t_common;
mod k_common;

use k_common::*;
use k4t_common::*;
use sa_analysis::classify::SignalClass;

/// RRC PSK-2/4/8 at the standard HF carriers and rates (fc 1800 / 1500 Hz, Br 1200 / 2400,
/// sr 8000 / 9600 / 11025 / 12000 Hz), 20 dB: never confidently wrong, params right.
#[test]
fn hf_modem_rrc_psk_is_never_confidently_wrong() {
    let mut cases = Vec::new();
    let mut seed = 100;
    for n in [2u32, 4, 8] {
        for fc in [1800.0, 1500.0] {
            for br in [1200.0, 2400.0] {
                for sr in [8000.0, 9600.0, 11025.0, 12000.0] {
                    seed += 1;
                    let a = psk_args(n, sr, fc, br, true, 20.0, seed);
                    cases.push((a.join(" "), Truth::psk(n, br, fc), make_args(&a)));
                }
            }
        }
    }
    let fails = sweep(cases);
    assert!(
        fails.is_empty(),
        "{} failures:\n{}",
        fails.len(),
        fails.join("\n")
    );
}

/// Rect PSK-2/4/8 at the same setups with 6 or more samples per symbol (1200 Bd), 20 dB.
#[test]
fn hf_modem_rect_psk_1200_is_never_confidently_wrong() {
    let mut cases = Vec::new();
    let mut seed = 300;
    for n in [2u32, 4, 8] {
        for fc in [1800.0, 1500.0] {
            for sr in [8000.0, 9600.0, 11025.0, 12000.0] {
                seed += 1;
                let a = psk_args(n, sr, fc, 1200.0, false, 20.0, seed);
                cases.push((a.join(" "), Truth::psk(n, 1200.0, fc), make_args(&a)));
            }
        }
    }
    let fails = sweep(cases);
    assert!(
        fails.is_empty(),
        "{} failures:\n{}",
        fails.len(),
        fails.join("\n")
    );
}

/// Rect BPSK at 2400 Bd (3.3 / 4.6 samples per symbol) away from the tracked 9600 / 12000 Hz
/// case.
#[test]
fn hf_modem_rect_bpsk_2400_is_never_confidently_wrong() {
    let mut cases = Vec::new();
    let mut seed = 400;
    for fc in [1800.0, 1500.0] {
        for sr in [8000.0, 11025.0] {
            seed += 1;
            let a = psk_args(2, sr, fc, 2400.0, false, 20.0, seed);
            cases.push((a.join(" "), Truth::psk(2, 2400.0, fc), make_args(&a)));
        }
    }
    let fails = sweep(cases);
    assert!(
        fails.is_empty(),
        "{} failures:\n{}",
        fails.len(),
        fails.join("\n")
    );
}

/// MFSK-3 / MFSK-4 with an integer index (h 1, 2): the outer tones are plain-spectrum lines,
/// the inner tones comparable — never collapsed to a confident FSK-2.
#[test]
fn integer_h_mfsk3_mfsk4_is_not_fsk2() {
    let mut cases = Vec::new();
    let mut seed = 600;
    for m in [3u32, 4] {
        for (br, h) in [(100.0, 1.0), (100.0, 2.0), (300.0, 1.0), (50.0, 2.0)] {
            for snr in [10.0, 25.0] {
                seed += 1;
                let shift = h * br;
                let a: Vec<String> = format!(
                    "fsk --levels {m} --baud {br} --shift {shift} --sr 8000 --freq 1500 --dur 6 \
                     --snr {snr} --seed {seed}"
                )
                .split_whitespace()
                .map(String::from)
                .collect();
                cases.push((a.join(" "), Truth::fsk(m, br, shift), make_args(&a)));
            }
        }
    }
    let fails = sweep(cases);
    assert!(
        fails.is_empty(),
        "{} failures:\n{}",
        fails.len(),
        fails.join("\n")
    );
}

/// FSK-2 with biased data (60–75 % mark): unequal tone dwell is no PSK carrier dwell or CW.
#[test]
fn biased_fsk2_is_never_confidently_wrong() {
    let mut cases = Vec::new();
    let mut seed = 700;
    for p in [0.6, 0.7, 0.75] {
        for (br, shift) in [(50.0, 170.0), (100.0, 200.0), (300.0, 600.0)] {
            seed += 1;
            let sr = 8000.0;
            let bits = biased_bits((6.0 * br) as usize, p, seed);
            let v = two_tone(sr, 1500.0, shift, br, &bits, 0.5);
            let s = noisy(&real(v, sr), 20.0, seed);
            cases.push((
                format!("FSK-2 {br} Bd shift {shift} P(mark) {p}"),
                Truth::fsk(2, br, shift),
                s,
            ));
        }
    }
    let fails = sweep(cases);
    assert!(
        fails.is_empty(),
        "{} failures:\n{}",
        fails.len(),
        fails.join("\n")
    );
}

/// FSK-2 through an echo / a tilt: the transitions smeared into in-between AOF tones are
/// dropped — never a confident MFSK (an MFSK-7 before K-4).
#[test]
fn fsk2_through_echo_or_tilt_is_not_mfsk() {
    let mut cases = Vec::new();
    let mut seed = 800;
    for (br, shift) in [
        (50.0, 170.0),
        (100.0, 200.0),
        (100.0, 850.0),
        (300.0, 600.0),
    ] {
        let sps = 8000.0 / br;
        for (cname, taps) in [
            ("echo", vec![((0.6 * sps) as usize, 0.5)]),
            ("tilt", vec![(1usize, 0.6)]),
            ("tilt+echo", vec![(1, -0.5), ((0.8 * sps) as usize, 0.35)]),
        ] {
            seed += 1;
            let a = format!(
                "fsk --levels 2 --baud {br} --shift {shift} --sr 8000 --freq 1700 --dur 6 \
                 --seed {seed}"
            );
            let v: Vec<&str> = a.split_whitespace().collect();
            let x = fir(&samples(&make(&v)), &taps);
            let s = noisy(&real(x, 8000.0), 20.0, seed);
            cases.push((format!("{a} {cname}"), Truth::fsk(2, br, shift), s));
        }
    }
    let fails = sweep(cases);
    assert!(
        fails.is_empty(),
        "{} failures:\n{}",
        fails.len(),
        fails.join("\n")
    );
}

/// Rect OQPSK (constant envelope, carrier dwell): never a confident MFSK-3 (DWELL_RATIO 1.5);
/// MSK/GMSK, MSK/OQPSK-like or QPSK are accepted answers (K-4).
#[test]
fn rect_oqpsk_is_not_mfsk() {
    let mut cases = Vec::new();
    let mut seed = 900;
    for (sr, br) in [
        (8000.0, 600.0),
        (9600.0, 1200.0),
        (12000.0, 1200.0),
        (48000.0, 2400.0),
    ] {
        for snr in [15.0, 30.0] {
            seed += 1;
            let a = format!(
                "qpsk --oqpsk --pulse rect --baud {br} --sr {sr} --freq 1800 --dur 4 --snr {snr} \
                 --seed {seed}"
            );
            let v: Vec<&str> = a.split_whitespace().collect();
            let t = Truth {
                ok: vec![
                    (SignalClass::Msk, None),
                    (SignalClass::Psk, Some("QPSK")),
                    (SignalClass::Psk, Some("MSK/OQPSK-like")),
                ],
                // The symbol rate, or the bit rate an MSK reading gives.
                br: vec![br, 2.0 * br],
                carrier: Some(1800.0),
                n_ary: vec![2, 4],
                shift: vec![br / 2.0, br],
                baud: br,
            };
            cases.push((a.clone(), t, make(&v)));
        }
    }
    let fails = sweep(cases);
    assert!(
        fails.is_empty(),
        "{} failures:\n{}",
        fails.len(),
        fails.join("\n")
    );
}
