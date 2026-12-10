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
        assert_eq!(a.confidence, Some(Confidence::High), "{}", summary(&a));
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
