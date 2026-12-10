//! H-4: robust automatic n-Ary / carrier suggestion of the X^N search (`involution::auto`):
//! clock lines at k·Br, tones of the plain spectrum and carriers outside the occupied band are
//! not taken for the carrier line; nothing qualifying gives no n-Ary and the reasons.
//!
//! Signals are made exactly as `sa gen` makes them (`GenSpec::parse_args` + `generate`), at
//! 11025 Hz with the H band 300–3300 Hz, as in the reproduced report:
//! `sa gen psk8 --sr 11025 --freq 1800 --baud 2400 --dur 10 --snr 20` was reported as
//! "n-Ary 2, carrier 1200 Hz" (the X² clock line at Br).

use sa_analysis::involution::{self, AutoHarmonics, Confidence, RejectReason};
use sa_core::{Selection, Signal};
use sa_dsp::no_progress;

fn make(args: &[&str]) -> Signal {
    let spec = sa_gen::GenSpec::parse_args(args).unwrap_or_else(|e| panic!("{args:?}: {e}"));
    let g = sa_gen::generate(&spec, &sa_gen::no_progress).unwrap();
    Signal::new(g.samples, g.sample_rate, "gen")
}

fn auto(s: &Signal, br: Option<f64>) -> AutoHarmonics {
    let sel = Selection::default().with_freq(300.0, 3300.0);
    involution::auto_with(s, &sel, br, &no_progress).unwrap()
}

fn summary(a: &AutoHarmonics) -> String {
    format!(
        "n_ary {:?} carrier {:?} confidence {:?}; {}",
        a.n_ary,
        a.carrier,
        a.confidence,
        a.reasons().join(" | ")
    )
}

/// `sa gen <kind> --sr 11025 --freq 1800 --baud <br> --dur <dur> --snr <snr> [extra]`.
fn psk_sig(kind: &[&str], br: f64, dur: f64, snr: f64, extra: &[&str]) -> Signal {
    let (b, d, s) = (br.to_string(), dur.to_string(), snr.to_string());
    let mut a: Vec<&str> = kind.to_vec();
    a.extend([
        "--sr", "11025", "--freq", "1800", "--baud", &b, "--dur", &d, "--snr", &s,
    ]);
    a.extend(extra);
    make(&a)
}

/// Asserts n-Ary `m` and a carrier within 0.1 Hz of 1800 Hz (Measurement of Freq target).
fn expect(a: &AutoHarmonics, m: u32, what: &str) {
    assert_eq!(a.n_ary, Some(m), "{what}: {}", summary(a));
    let c = a.carrier.unwrap();
    assert!((c - 1800.0).abs() < 0.1, "{what}: {}", summary(a));
    assert!(a.confidence.is_some(), "{what}: {}", summary(a));
}

/// The reproduced report: PSK-2/4/8 (rect pulses) at 2400 Bd on 1800 Hz, 11025 Hz, 20 dB.
/// PSK-8 has no carrier line at X² / X⁴; its X² clock line at Br (= 2400 Hz, "carrier 1200")
/// and the clock lines folded at the sample rate are rejected, X⁸ gives the carrier.
#[test]
fn psk_2400_bd_at_1800_hz() {
    for (kind, m) in [
        (vec!["psk", "--order", "2"], 2),
        (vec!["psk", "--order", "4"], 4),
        (vec!["psk8"], 8),
    ] {
        let s = psk_sig(&kind, 2400.0, 10.0, 20.0, &[]);
        let a = auto(&s, None);
        eprintln!("PSK-{m}: {}", summary(&a));
        expect(&a, m, &format!("PSK-{m}"));
        // BPSK's X² line 3600 Hz = 1.5·Br is no clock multiple: high. QPSK's X⁴ line
        // 7200 Hz = 3·Br holds most of the power of z⁴ (no clock line): high. The PSK-8 line
        // X⁸ 14400 Hz = 6·Br is at a clock multiple: kept (the envelope has no line there,
        // X¹⁶ confirms the carrier, the carrier is at the clock centre) but medium.
        let want = if m == 8 {
            Confidence::Medium
        } else {
            Confidence::High
        };
        assert_eq!(a.confidence, Some(want), "{}", summary(&a));
        if m == 8 {
            assert!(
                a.rejected.iter().any(|r| r.n == 2
                    && (r.freq_n - 2400.0).abs() < 1.0
                    && matches!(r.reason, RejectReason::ClockLine { k: 1, .. })),
                "the X² clock line at Br must be rejected as one: {}",
                summary(&a)
            );
        }
        // With the Br known (ADP) the result is the same.
        let k = auto(&s, Some(2400.0));
        expect(&k, m, &format!("PSK-{m} with Br"));
    }
}

/// PSK-8 with a CW tone at 1597 Hz (0.6 of the PSK amplitude): the tone was the carrier
/// ("carrier 1597"). It is found in the plain spectrum and subtracted; X⁸ gives 1800 Hz.
#[test]
fn psk8_with_a_cw_tone() {
    let s = psk_sig(&["psk8"], 2400.0, 10.0, 20.0, &["--add-tone", "1597:0.3"]);
    let a = auto(&s, None);
    eprintln!("PSK-8 + tone: {}", summary(&a));
    expect(&a, 8, "PSK-8 + tone");
    assert!(
        a.tones
            .iter()
            .any(|t| t.removed && (t.freq - 1597.0).abs() < 0.05),
        "{:?}",
        a.tones
    );
    assert!(
        a.reasons().iter().any(|r| r.contains("1597.000")),
        "{}",
        summary(&a)
    );
}

/// BPSK with a pilot tone in the band (1000 Hz and 2900 Hz), and QPSK 1200 Bd with a tone:
/// the tones are subtracted, the order and the carrier are those of the PSK.
#[test]
fn bpsk_and_qpsk_with_a_pilot() {
    for pilot in ["1000:0.3", "2900:0.2"] {
        let s = psk_sig(
            &["psk", "--order", "2"],
            2400.0,
            6.0,
            20.0,
            &["--add-tone", pilot],
        );
        let a = auto(&s, None);
        eprintln!("BPSK + pilot {pilot}: {}", summary(&a));
        expect(&a, 2, &format!("BPSK + pilot {pilot}"));
        assert!(a.tones.iter().any(|t| t.removed), "{:?}", a.tones);
    }
    let s = psk_sig(
        &["psk", "--order", "4"],
        1200.0,
        6.0,
        20.0,
        &["--add-tone", "1500:0.3"],
    );
    let a = auto(&s, None);
    eprintln!("QPSK 1200 Bd + tone: {}", summary(&a));
    expect(&a, 4, "QPSK 1200 Bd + tone");
}

/// QPSK 1200 Bd at 1800 Hz (rect and RRC): the X² lines at Br and 2·Br (carriers 600 and
/// 1200 Hz) are clock lines; the X⁴ line 7200 Hz = 6·Br is the carrier line (at the band
/// centre). A real 1200 Bd QPSK was reported as "n-Ary 2, carrier 1199 Hz".
#[test]
fn qpsk_1200_bd() {
    for pulse in ["rect", "rrc"] {
        let s = psk_sig(
            &["psk", "--order", "4", "--pulse", pulse],
            1200.0,
            6.0,
            20.0,
            &[],
        );
        let a = auto(&s, None);
        eprintln!("QPSK 1200 Bd {pulse}: {}", summary(&a));
        expect(&a, 4, &format!("QPSK 1200 Bd {pulse}"));
        let k = auto(&s, Some(1200.0));
        expect(&k, 4, &format!("QPSK 1200 Bd {pulse} with Br"));
    }
}

/// Low SNR (10 dB): PSK-2/4/8 at 2400 Bd still give the right order and carrier.
#[test]
fn low_snr_10_db() {
    for (kind, m) in [
        (vec!["psk", "--order", "2"], 2),
        (vec!["psk", "--order", "4"], 4),
        (vec!["psk8"], 8),
    ] {
        let s = psk_sig(&kind, 2400.0, 10.0, 10.0, &["--seed", "7"]);
        let a = auto(&s, None);
        eprintln!("PSK-{m} 10 dB: {}", summary(&a));
        expect(&a, m, &format!("PSK-{m} 10 dB"));
    }
}

/// Rule 5: a CW tone alone (no modulation) is not a PSK: no n-Ary, and the reasons say why
/// (before: "n-Ary 2" at the tone).
#[test]
fn a_tone_alone_gives_no_n_ary_and_a_reason() {
    let s = make(&[
        "tone", "--sr", "11025", "--freq", "1597", "--dur", "6", "--snr", "20",
    ]);
    let a = auto(&s, None);
    eprintln!("tone: {}", summary(&a));
    assert_eq!(a.n_ary, None, "{}", summary(&a));
    assert_eq!(a.confidence, None);
    let r = a.reasons();
    assert!(r.first().is_some_and(|l| l.starts_with("No ")), "{r:?}");
    assert!(
        a.tones
            .iter()
            .any(|t| t.removed && (t.freq - 1597.0).abs() < 0.05),
        "{:?}",
        a.tones
    );
}

/// Fc sweep (the rules must not be fitted to 1800 Hz): rect / RRC PSK-2/4/8 at 1500–2100 Hz,
/// with and without the generator's multipath channel, the Br given or not, at 11025 Hz
/// (2400 Bd), 8000 Hz (1200 Bd) and 48000 Hz (2400 Bd). Every suggestion is the right n-Ary
/// with the carrier within 3 Hz, or there is none; a wrong one is never High, and most are
/// right. (Carriers at multiples of Br/N put the carrier lines at clock multiples.)
#[test]
fn fc_sweep_is_right_or_silent_never_wrong_high() {
    use rayon::prelude::*;
    let mut cases = Vec::new();
    for (sr, br) in [(11025u32, 2400u32), (8000, 1200), (48000, 2400)] {
        for pulse in ["rect", "rrc"] {
            for m in [2u32, 4, 8] {
                for fc in (1500u32..=2100).step_by(150) {
                    for mp in [false, true] {
                        cases.push((sr, br, pulse, m, fc, mp));
                    }
                }
            }
        }
    }
    let out: Vec<(String, Option<bool>, Option<Confidence>)> = cases
        .par_iter()
        .map(|&(sr, br, pulse, m, fc, mp)| {
            let v = [
                "psk".to_string(),
                "--order".into(),
                m.to_string(),
                "--pulse".into(),
                pulse.into(),
                "--sr".into(),
                sr.to_string(),
                "--freq".into(),
                fc.to_string(),
                "--baud".into(),
                br.to_string(),
                "--dur".into(),
                "4".into(),
                "--amp".into(),
                "0.3".into(),
                "--snr".into(),
                "20".into(),
                "--seed".into(),
                (fc + m).to_string(),
            ];
            let mut args: Vec<&str> = v.iter().map(String::as_str).collect();
            if mp {
                args.push("--multipath");
            }
            let s = make(&args);
            // The Br is given for every other carrier.
            let given = (fc / 150) % 2 == 0;
            let a = auto(&s, given.then_some(f64::from(br)));
            let right = a
                .n_ary
                .map(|n| n == m && a.carrier.is_some_and(|c| (c - f64::from(fc)).abs() < 3.0));
            let what = format!(
                "sr {sr} Br {br} {pulse} PSK-{m} Fc {fc} multipath {mp} Br given {given}: {}",
                summary(&a)
            );
            (what, right, a.confidence)
        })
        .collect();
    let wrong_high: Vec<&String> = out
        .iter()
        .filter(|(_, r, c)| *r == Some(false) && *c == Some(Confidence::High))
        .map(|(w, _, _)| w)
        .collect();
    assert!(wrong_high.is_empty(), "wrong and High: {wrong_high:#?}");
    let right = out.iter().filter(|(_, r, _)| *r == Some(true)).count();
    let wrong = out.iter().filter(|(_, r, _)| *r == Some(false)).count();
    for (w, r, _) in &out {
        if *r != Some(true) {
            eprintln!("{w}");
        }
    }
    eprintln!("{} cases: {right} right, {wrong} wrong", out.len());
    assert!(
        right * 10 >= out.len() * 7,
        "{right} of {} right",
        out.len()
    );
    assert!(wrong * 10 <= out.len(), "{wrong} of {} wrong", out.len());
}

/// Periodic data (a test pattern repeated every 80 symbols, as MIL-STD-188-110 sends): the
/// plain spectrum and every X^N become line combs spaced Br/80 = 15 Hz. No comb line is
/// taken for a carrier line (rule 4): the suggestion is the QPSK's or none (with the
/// generator's RRC pulses the X⁴ carrier line sits in the comb too), never n-Ary 2.
#[test]
fn periodic_data_comb_is_not_a_carrier() {
    use sa_gen::{Constellation, Pulse, ShapedExtra, ShapedParams};
    let p = ShapedParams {
        constellation: Constellation::Qpsk,
        pulse: Pulse::rrc(0.35),
        sample_rate: 11025.0,
        carrier: 1750.0,
        baud: 1200.0,
        len: 11025 * 6,
        amp: 0.3,
        complex: false,
        seed: 5,
    };
    let n = sa_gen::shaped_symbol_count(&p);
    // 80 QPSK symbols from a fixed LCG, repeated.
    let mut state = 777u32;
    let pattern: Vec<(f64, f64)> = (0..80)
        .map(|_| {
            state = state.wrapping_mul(1_103_515_245).wrapping_add(12345);
            Constellation::Qpsk.point((state >> 16) % 4)
        })
        .collect();
    let symbols: Vec<(f64, f64)> = (0..n).map(|i| pattern[i % 80]).collect();
    let x = sa_gen::shaped_with(
        &p,
        &ShapedExtra {
            symbols: Some(symbols),
            ..ShapedExtra::default()
        },
    );
    let s = Signal::new(sa_gen::add_awgn(&x, 20.0, 9), 11025.0, "periodic");
    for br in [None, Some(1200.0)] {
        let a = auto(&s, br);
        eprintln!("periodic QPSK, Br {br:?}: {}", summary(&a));
        assert!(
            a.n_ary.is_none()
                || (a.n_ary == Some(4) && a.carrier.is_some_and(|c| (c - 1750.0).abs() < 0.1)),
            "{}",
            summary(&a)
        );
        // The comb lines of X² are rejected as such, at multiples of 15 Hz apart.
        let combs: Vec<f64> = a
            .rejected
            .iter()
            .filter_map(|r| match r.reason {
                RejectReason::LineComb { spacing } if r.n == 2 => Some(spacing),
                _ => None,
            })
            .collect();
        assert!(!combs.is_empty(), "{}", summary(&a));
        assert!(
            combs
                .iter()
                .all(|d| (d / 15.0 - (d / 15.0).round()).abs() < 0.01),
            "{combs:?}"
        );
    }
}
