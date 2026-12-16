//! Tester, K-1 / K-4 / K-5: one synthetic golden case per class with known ground truth,
//! at parameters the earlier golden files do not use (other rates, carriers, seeds). Each
//! asserts the class (and label), the confidence band (confirmed > GUESS_CAP, or a guess
//! ≤ GUESS_CAP where K-4 says the class has no confirmation), and the carrier / Br accuracy:
//! Br within 0.01 % (OFDM symbol rate 0.001 %), a PSK / QAM carrier within 0.002·Br, a CW
//! carrier within 0.1 Hz, FSK tones / spacing within 1 Hz (AOF ±1 Hz).
//!
//! The new K-4 cases: a clean RRC π/4-DQPSK (confirmed from firm steep hump edges, carrier
//! Br/8 from X⁴'s line), C4FM at 48 kHz (a confirmed MFSK-4) and at 24 kHz (an MFSK-4 guess).

mod k_common;

use k_common::*;
use sa_analysis::classify::{ClassifyResult, GUESS_CAP, SignalClass};

fn cls(spec: &str) -> ClassifyResult {
    let a: Vec<&str> = spec.split_whitespace().collect();
    auto(&make(&a))
}

fn rel(v: Option<f64>, want: f64) -> f64 {
    v.map_or(f64::INFINITY, |v| (v - want).abs() / want.abs())
}

fn abs(v: Option<f64>, want: f64) -> f64 {
    v.map_or(f64::INFINITY, |v| (v - want).abs())
}

/// Confidence band of a golden answer.
#[derive(Clone, Copy, Debug)]
enum Band {
    /// Confirmed: above the guess cap.
    Confirmed,
    /// A guess: at or below the guess cap (and at least the "unknown" floor).
    Guess,
    /// Any (the class has no confirmation by design, e.g. noise-like).
    Any,
}

fn check_band(r: &ClassifyResult, b: Band, what: &str) {
    match b {
        Band::Confirmed => assert!(r.confidence > GUESS_CAP, "{what}: {}", summary(r)),
        Band::Guess => assert!(
            r.confidence <= GUESS_CAP + 1e-9 && r.confidence >= 0.3 - 1e-9,
            "{what}: {}",
            summary(r)
        ),
        Band::Any => assert!((0.0..=1.0).contains(&r.confidence), "{what}"),
    }
    // K-4: the list is sorted, nothing after the top shows more.
    for w in r.ranked.windows(2) {
        assert!(
            w[0].confidence + 1e-12 >= w[1].confidence,
            "{what}: unsorted {}",
            summary(r)
        );
    }
}

/// Linear modulations: class, label, n-Ary, Br within 0.01 %, carrier within 0.002·Br.
#[test]
fn golden_linear() {
    use SignalClass::*;
    let mut accuracy = Vec::new();
    // (spec, class, label, n-Ary, Br, carrier)
    let cases: [(&str, SignalClass, &str, u32, f64, f64); 5] = [
        (
            "bpsk --pulse rrc --alpha 0.35 --sr 11025 --dur 6 --freq 2311 --baud 900 --snr 12 --seed 41",
            Psk,
            "BPSK",
            2,
            900.0,
            2311.0,
        ),
        (
            "qpsk --pulse rrc --alpha 0.25 --sr 16000 --dur 6 --freq 3907 --baud 2400 --snr 15 --seed 42",
            Psk,
            "QPSK",
            4,
            2400.0,
            3907.0,
        ),
        (
            "psk8 --pulse rrc --alpha 0.35 --sr 22050 --dur 6 --freq 5113 --baud 1800 --snr 25 --seed 43",
            Psk,
            "PSK-8",
            8,
            1800.0,
            5113.0,
        ),
        (
            "qam16 --pulse rrc --alpha 0.35 --sr 12000 --dur 6 --freq 2700 --baud 1500 --snr 25 --seed 44",
            Qam,
            "",
            4,
            1500.0,
            2700.0,
        ),
        // K-4: π/4-DQPSK, RRC, clean: the hump's firm steep edges Br/8 from X⁴'s line confirm
        // it; carrier Br/8 from the line.
        (
            "pi4-dqpsk --pulse rrc --alpha 0.35 --sr 24000 --dur 6 --freq 5250 --baud 2400 --snr 25 --seed 45",
            Psk,
            "π/4-DQPSK",
            4,
            2400.0,
            5250.0,
        ),
    ];
    let mut fails = Vec::new();
    for (spec, class, label, n, br, fc) in cases {
        let r = cls(spec);
        println!("{spec}: {}", summary(&r));
        let eb = rel(r.params.br, br);
        let ec = abs(r.params.carrier, fc) / br;
        accuracy.push(format!(
            "{label:>10}: Br err {:.5} %, Fc err {:.5}·Br ({:.3} Hz), conf {:.2}",
            100.0 * eb,
            ec,
            ec * br,
            r.confidence
        ));
        let mut bad = Vec::new();
        if r.class != class {
            bad.push("class");
        }
        if !label.is_empty() && r.label != label {
            bad.push("label");
        }
        if r.params.n_ary != Some(n) {
            bad.push("n-Ary");
        }
        if eb > 1e-4 {
            bad.push("Br");
        }
        if ec > 0.002 {
            bad.push("carrier");
        }
        // The π/4-DQPSK confidence band has its own test (see
        // `pi4_dqpsk_clean_rrc_is_confirmed`).
        if r.confidence <= GUESS_CAP && label != "π/4-DQPSK" {
            bad.push("confidence");
        }
        if !bad.is_empty() {
            fails.push(format!("{spec}: {bad:?}: {}", summary(&r)));
        }
    }
    println!("{}", accuracy.join("\n"));
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// K-4: a clean RRC π/4-DQPSK whose hump has firm steep edges Br/8 from X⁴'s line and a
/// corrected kurtosis below 1.3 is *confirmed* as PSK (`Pi4::Linear`), so its confidence
/// must be above GUESS_CAP (the GUI otherwise warns "A guess" and asks before Apply).
///
/// BUG (K-4 / K-5): every clean case reads 0.42. The π/4 support is 0.65 (X⁴'s line is
/// "low", raised to 0.65), and AOF always resolves the phase-step frequencies of a
/// π/4-DQPSK as an MFSK-4 / FSK-2 guess with support 0.45, an unrelated rival (κ ½):
/// 0.65 · (1 − ½ · 0.45 / 0.65) = 0.425. So the confirmed state is never visible.
#[test]
fn pi4_dqpsk_clean_rrc_is_confirmed() {
    let mut fails = Vec::new();
    for spec in [
        "pi4-dqpsk --pulse rrc --alpha 0.35 --sr 24000 --dur 6 --freq 5250 --baud 2400 --snr 25 --seed 45",
        "pi4-dqpsk --pulse rrc --alpha 0.35 --sr 8000 --dur 6 --freq 1800 --baud 1200 --snr 20 --seed 1",
        "pi4-dqpsk --pulse rrc --alpha 0.5 --sr 22050 --dur 6 --freq 5000 --baud 2400 --snr 30 --seed 3",
    ] {
        let r = cls(spec);
        println!("{spec}: {}", summary(&r));
        assert_eq!(r.label, "π/4-DQPSK", "{spec}: {}", summary(&r));
        let h = r.tools.harmonics.as_ref().and_then(|x| x.hump_carrier);
        assert!(
            h.is_some_and(|h| h.firm && h.method == sa_analysis::classify::hump::HumpMethod::Edges),
            "{spec}: {h:?}"
        );
        assert!(r.features.kurtosis_corrected < 1.3, "{spec}");
        if r.confidence <= GUESS_CAP {
            fails.push(format!(
                "{spec}: confirmed π/4-DQPSK at {:.2}",
                r.confidence
            ));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// The π/4-DQPSK confirmation shows in the tools: X⁴'s hump carrier from firm steep edges
/// (`Pi4::Linear`), no QAM listed, and the evidence names the line pair.
#[test]
fn golden_pi4_dqpsk_evidence() {
    let spec = "pi4-dqpsk --pulse rrc --alpha 0.35 --sr 24000 --dur 6 --freq 5250 --baud 2400 \
                --snr 25 --seed 45";
    let r = cls(spec);
    let x = r.tools.harmonics.as_ref().expect("X^N ran");
    let h = x.hump_carrier.expect("hump carrier measured");
    assert_eq!(
        h.method,
        sa_analysis::classify::hump::HumpMethod::Edges,
        "{h:?}"
    );
    assert!(h.firm, "{h:?}");
    assert!(
        (h.carrier - 5250.0).abs() <= 0.035 * 2400.0,
        "hump carrier {h:?}"
    );
    // X⁴'s line is Br/8 (300 Hz) off the carrier.
    let line = x.carrier.expect("X^N carrier");
    assert!(
        ((line - 5250.0).abs() - 300.0).abs() <= 0.01 * 2400.0,
        "line {line}"
    );
    assert!(r.ranked.iter().all(|c| c.class != SignalClass::Qam));
    assert!(
        r.ranked[0]
            .evidence
            .iter()
            .any(|e| e.contains("π/4") && e.contains("4·Fc ± Br/2")),
        "{:?}",
        r.ranked[0].evidence
    );
}

/// C4FM: 48 kHz is a confirmed MFSK-4 (tones at ±Br/8 and ±3·Br/8: ±600 / ±1800 Hz);
/// 24 kHz (5 samples per symbol, AOF cannot resolve the tones) an MFSK-4 guess with the
/// tones from X⁴'s line, carrier within 0.002·Br. Nothing else confident.
#[test]
fn golden_c4fm() {
    use SignalClass::*;
    let r = cls("c4fm --sr 48000 --dur 5 --freq 7300 --snr 20 --seed 12");
    println!("48k: {}", summary(&r));
    expect_class(&r, Mfsk, "C4FM 48 kHz");
    assert_eq!(r.label, "MFSK-4", "{}", summary(&r));
    check_band(&r, Band::Confirmed, "C4FM 48 kHz");
    assert!(rel(r.params.br, 4800.0) <= 1e-4, "{}", summary(&r));
    // Tone spacing: see `c4fm_48k_tone_spacing` (AOF reads the filtered deviation short).
    assert!(rel(r.params.spacing_hz, 1200.0) <= 0.10, "{}", summary(&r));
    let r = cls("c4fm --sr 24000 --dur 6 --freq 6100 --snr 20 --seed 13");
    println!("24k: {}", summary(&r));
    assert_eq!(r.label, "MFSK-4", "{}", summary(&r));
    check_band(&r, Band::Guess, "C4FM 24 kHz");
    for c in r.ranked.iter().filter(|c| c.class != Mfsk) {
        assert!(c.confidence <= GUESS_CAP + 1e-9, "{}", summary(&r));
    }
    assert_eq!(r.params.tone_count, Some(4), "{}", summary(&r));
    assert!(
        abs(r.params.carrier, 6100.0) <= 0.002 * 4800.0,
        "{}",
        summary(&r)
    );
    let mut t = r.params.tones.clone();
    t.sort_by(f64::total_cmp);
    let want = [4300.0, 5500.0, 6700.0, 7900.0];
    assert_eq!(t.len(), 4, "{t:?}");
    for (a, b) in t.iter().zip(want) {
        assert!((a - b).abs() <= 0.002 * 4800.0, "tones {t:?}");
    }
}

/// C4FM at 48 kHz: the confirmed MFSK-4's tone spacing (Apply writes it as the document's
/// shift, G-5) must be the C4FM's 1200 Hz (tones ±600 / ±1800 Hz from the carrier); AOF's
/// ±1 Hz target.
///
/// BUG (accuracy): AOF's tones are 5646.5 / 6747.0 / 7811.4 / 8963.3 Hz (want 5500 / 6700 /
/// 7900 / 9100): spacing 1100.8 Hz (−8.3 %), shift 3316.8 Hz (want 3600), no carrier. The
/// 24 kHz guess takes the tones from X⁴'s line and is exact; the 48 kHz answer, though
/// confirmed (0.82), is not, and X⁴'s line (7899.986 Hz, Br/8 above 7300 Hz) is not used.
#[test]
fn c4fm_48k_tone_spacing() {
    let r = cls("c4fm --sr 48000 --dur 5 --freq 7300 --snr 20 --seed 12");
    println!("48k: {}", summary(&r));
    assert_eq!(r.label, "MFSK-4", "{}", summary(&r));
    assert!(
        abs(r.params.spacing_hz, 1200.0) <= 1.0,
        "spacing {:?} (want 1200 ± 1 Hz): {}",
        r.params.spacing_hz,
        summary(&r)
    );
}

/// FSK-2, MFSK-8, MSK and OQPSK.
#[test]
fn golden_fm_family() {
    use SignalClass::*;
    let r = cls(
        "fsk --levels 2 --sr 11025 --dur 8 --freq 2125 --baud 150 --shift 425 --snr 15 --seed 21",
    );
    println!("FSK-2: {}", summary(&r));
    expect_class(&r, Fsk2, "FSK-2");
    check_band(&r, Band::Confirmed, "FSK-2");
    assert!(rel(r.params.br, 150.0) <= 1e-4, "{}", summary(&r));
    assert!(abs(r.params.shift_hz, 425.0) <= 1.0, "{}", summary(&r));
    let mut t = r.params.tones.clone();
    t.sort_by(f64::total_cmp);
    assert!(
        t.len() == 2 && (t[0] - 1912.5).abs() <= 1.0 && (t[1] - 2337.5).abs() <= 1.0,
        "{t:?}"
    );

    let r = cls(
        "fsk --levels 8 --sr 8000 --dur 10 --freq 1700 --baud 50 --shift 100 --snr 20 --seed 22",
    );
    println!("MFSK-8: {}", summary(&r));
    expect_class(&r, Mfsk, "MFSK-8");
    assert_eq!(r.label, "MFSK-8", "{}", summary(&r));
    check_band(&r, Band::Confirmed, "MFSK-8");
    assert!(abs(r.params.spacing_hz, 100.0) <= 1.0, "{}", summary(&r));
    assert!(rel(r.params.br, 50.0) <= 1e-4, "{}", summary(&r));

    let r = cls("msk --sr 16000 --dur 6 --freq 3100 --baud 1000 --snr 18 --seed 23");
    println!("MSK: {}", summary(&r));
    expect_class(&r, Msk, "MSK");
    check_band(&r, Band::Confirmed, "MSK");
    assert!(rel(r.params.br, 1000.0) <= 1e-4, "{}", summary(&r));
    assert!(abs(r.params.carrier, 3100.0) <= 1.0, "{}", summary(&r));

    // OQPSK (RRC): "MSK/OQPSK-like" or "MSK/GMSK" are accepted answers; no confident
    // other class.
    let r = cls(
        "qpsk --oqpsk --pulse rrc --alpha 0.35 --sr 16000 --dur 6 --freq 3500 --baud 1600 --snr 20 --seed 24",
    );
    println!("OQPSK: {}", summary(&r));
    assert!(
        matches!(r.class, Msk | Psk | Unknown),
        "OQPSK: {}",
        summary(&r)
    );
    for c in r.ranked.iter().filter(|c| c.class != Msk) {
        assert!(
            c.confidence <= GUESS_CAP + 1e-9 || c.label.contains("OQPSK"),
            "OQPSK: {}",
            summary(&r)
        );
    }
}

/// CW (0.1 Hz), noise, AM, OFDM (symbol rate 0.001 %), multitone, pulsed, noise-like.
#[test]
fn golden_other_classes() {
    use SignalClass::*;
    let r = cls("tone --sr 22050 --dur 4 --freq 3456.7 --snr 15 --seed 31");
    println!("CW: {}", summary(&r));
    expect_class(&r, Cw, "CW");
    check_band(&r, Band::Confirmed, "CW");
    assert!(abs(r.params.carrier, 3456.7) <= 0.1, "{}", summary(&r));

    let r = cls("noise --sr 11025 --dur 5 --seed 32");
    println!("noise: {}", summary(&r));
    expect_class(&r, Noise, "noise");

    let a = noisy(&real(am(11025.0, 8.0, 2500.0, 33), 11025.0), 25.0, 34);
    let r = auto(&a);
    println!("AM: {}", summary(&r));
    expect_class(&r, Analog, "AM");
    assert!(abs(r.params.carrier, 2500.0) <= 2.0, "{}", summary(&r));

    let r = cls("ofdm --preset test2 --sr 8000 --dur 10 --snr 25 --seed 35");
    println!("OFDM: {}", summary(&r));
    expect_class(&r, Ofdm, "OFDM");
    check_band(&r, Band::Confirmed, "OFDM");
    let o = r.params.ofdm.expect("OFDM parameters");
    let e = (o.symbol_rate - 200.0 / 3.0).abs() / (200.0 / 3.0);
    println!("OFDM test2: symbol rate error {:.6} %", 100.0 * e);
    assert!((o.spacing_hz - 80.0).abs() <= 0.01, "{}", summary(&r));
    assert!(
        e <= 1e-5,
        "OFDM Br error {:.6} %: {}",
        100.0 * e,
        summary(&r)
    );

    let r = cls(
        "pseudo-ofdm --sr 8000 --dur 10 --freq 800 --shift 50 --baud 25 --tones 24 --snr 25 --seed 4",
    );
    println!("multitone: {}", summary(&r));
    expect_class(&r, Multitone, "pseudo-OFDM");

    let s = noisy(
        &real(pulses(8000.0, 8.0, 1500.0, 250.0, 0.001, 0.5), 8000.0),
        12.0,
        37,
    );
    let r = auto(&s);
    println!("pulses: {}", summary(&r));
    expect_class(&r, Pulsed, "pulses");
    assert!(abs(r.params.prf_hz, 250.0) <= 0.5, "{}", summary(&r));

    let s = noisy(
        &real(band_noise(11025.0, 8.0, 800.0, 3800.0, 0.3, 38), 11025.0),
        20.0,
        39,
    );
    let r = auto(&s);
    println!("noise-like: {}", summary(&r));
    expect_class(&r, NoiseLike, "band noise");
    // K-4: noise-like is never confirmed.
    check_band(&r, Band::Any, "band noise");
    assert!(r.confidence <= 0.55, "{}", summary(&r));
}

/// K-4: "below 0.3 the answer is unknown … so no class listed after it shows more" — and
/// a class at the top shows at least as much as "unknown" after it (the list is ranked).
///
/// BUG (K-4 ranking): a pulse train (8000 Hz, 1500 Hz, PRF 250 Hz, 0.6 ms pulses, 12 dB)
/// reads "Parallel multitone (0.30)" with "Unknown (0.35)" listed second: when the top
/// class reaches 0.3 but its support is low, "unknown" gets 0.5·(1 − support) = 0.35 and is
/// inserted after the top regardless (rules.rs, the `unknown_leads` branch). The report
/// then shows the second line above the first.
#[test]
fn ranked_list_is_ordered_with_a_weak_top() {
    let s = noisy(
        &real(pulses(8000.0, 8.0, 1500.0, 250.0, 0.0006, 0.5), 8000.0),
        12.0,
        37,
    );
    let r = auto(&s);
    println!("{}", r.report());
    assert_eq!(r.confidence, r.ranked[0].confidence);
    for w in r.ranked.windows(2) {
        assert!(
            w[0].confidence >= w[1].confidence,
            "{} ({:.2}) listed above {} ({:.2}): {}",
            w[0].label,
            w[0].confidence,
            w[1].label,
            w[1].confidence,
            summary(&r)
        );
    }
}
