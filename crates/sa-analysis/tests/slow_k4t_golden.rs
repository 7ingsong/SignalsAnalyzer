//! Tester, K-4 "never confidently wrong" goldens on synthetic signals with known parameters:
//! standard HF modem setups, integer-h MFSK-3/4, biased-data FSK-2, FSK-2 through an echo /
//! tilt, rect OQPSK, ITA-2 keyings with 1 / 1.5 stop bits (ADP at a harmonic of the keying,
//! K-5 `AofSummary::run_p25_s`), MSK with framed keying and with long runs, noise inside an
//! SSB-like passband, the flat top of a wide RRC signal, PSK with a frame comb and with a
//! residual carrier plus a spur.
//!
//! Each case asserts that no answer above GUESS_CAP is a wrong class and that the parameters
//! Apply to document writes (Br, carrier, n-Ary, shift) are absent or right under a confident
//! top answer (`k4t_common::check`). Known, tracked issues are `#[ignore]`d with their reason;
//! tests whose doc says "Found by the tester" fail on a new bug. The full setup matrices are
//! in `slow_k4t_sweeps.rs`.

mod k4t_common;
mod k_common;

use k_common::*;
use k4t_common::*;
use sa_analysis::classify::{GUESS_CAP, SignalClass};
use sa_core::Samples;

/// A representative subset of the HF modem matrix (`slow_k4t_sweeps.rs` has all of it): RRC
/// and rect PSK-2/4/8 at fc 1800 / 1500 Hz, Br 1200 / 2400, sr 8000 … 12000 Hz, 20 dB.
#[test]
fn hf_modem_psk_quick() {
    let mut cases = Vec::new();
    for (n, sr, fc, br, rrc, seed) in [
        (2u32, 8000.0, 1800.0, 1200.0, true, 1u64),
        (4, 9600.0, 1800.0, 2400.0, true, 2),
        (8, 12000.0, 1800.0, 2400.0, true, 3),
        (4, 11025.0, 1500.0, 1200.0, true, 4),
        (4, 9600.0, 1800.0, 1200.0, false, 5),
        (8, 12000.0, 1500.0, 1200.0, false, 6),
    ] {
        let a = psk_args(n, sr, fc, br, rrc, 20.0, seed);
        cases.push((a.join(" "), Truth::psk(n, br, fc), make_args(&a)));
    }
    let fails = sweep(cases);
    assert!(
        fails.is_empty(),
        "{} failures:\n{}",
        fails.len(),
        fails.join("\n")
    );
}

/// MFSK-3 / MFSK-4 with an integer index: the outer tones are plain-spectrum lines and the
/// inner tones comparable to them — never collapsed to FSK-2; tone spacing and count right.
#[test]
fn integer_h_mfsk_quick() {
    let mut cases = Vec::new();
    for (m, br, h, seed) in [
        (3u32, 100.0, 1.0, 11u64),
        (3, 50.0, 2.0, 12),
        (4, 100.0, 2.0, 13),
        (4, 300.0, 1.0, 14),
    ] {
        let shift = h * br;
        let a: Vec<String> = format!(
            "fsk --levels {m} --baud {br} --shift {shift} --sr 8000 --freq 1500 --dur 6 \
             --snr 15 --seed {seed}"
        )
        .split_whitespace()
        .map(String::from)
        .collect();
        cases.push((a.join(" "), Truth::fsk(m, br, shift), make_args(&a)));
    }
    let out = cases
        .iter()
        .map(|(n, t, s)| (n.clone(), t.clone(), auto(s)))
        .collect::<Vec<_>>();
    let mut fails = Vec::new();
    for (name, t, r) in &out {
        println!("{name}: {}", summary(r));
        let mut v = violations(t, r);
        // The goldens are clean enough for a confident answer with all tones.
        if r.confidence <= GUESS_CAP || r.params.tone_count != Some(t.n_ary[0] as usize) {
            v.push(format!("not a confident MFSK-{}", t.n_ary[0]));
        }
        if !v.is_empty() {
            fails.push(format!("{name}: {v:?}: {}", summary(r)));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// FSK-2 with 60 / 75 % mark: never confidently wrong, Br and shift right.
#[test]
fn biased_fsk2_quick() {
    let mut cases = Vec::new();
    for (p, br, shift, seed) in [(0.6, 100.0, 200.0, 21u64), (0.75, 300.0, 600.0, 22)] {
        let bits = biased_bits((6.0 * br) as usize, p, seed);
        let v = two_tone(8000.0, 1500.0, shift, br, &bits, 0.5);
        cases.push((
            format!("FSK-2 {br} Bd shift {shift} P(mark) {p}"),
            Truth::fsk(2, br, shift),
            noisy(&real(v, 8000.0), 20.0, seed),
        ));
    }
    let fails = sweep(cases);
    assert!(
        fails.is_empty(),
        "{} failures:\n{}",
        fails.len(),
        fails.join("\n")
    );
}

/// iid data with 85 % mark at 300 Bd, shift 600 Hz: AOF sees the rare space tone and the
/// transitions as a 100 Hz grid (six tones 1198…1800 Hz, the space tone holding under a quarter
/// of the mark's blocks, so `effective_aof` keeps them all). Found by the tester: confident
/// MFSK-7 (0.90), spacing 100 Hz.
#[test]
fn fsk2_with_85_percent_mark_is_not_mfsk() {
    let bits = biased_bits(2400, 0.85, 6);
    let v = two_tone(8000.0, 1500.0, 600.0, 300.0, &bits, 0.5);
    let r = auto(&noisy(&real(v, 8000.0), 20.0, 6));
    println!("{}", summary(&r));
    assert_k4(&Truth::fsk(2, 300.0, 600.0), &r, "FSK-2 300 Bd 85 % mark");
}

/// FSK-2 through an echo / a tilt: the smeared transitions are no MFSK tones.
#[test]
fn fsk2_through_echo_or_tilt_quick() {
    let mut cases = Vec::new();
    for (br, shift, cname, taps, seed) in [
        (50.0, 170.0, "echo", vec![(96usize, 0.5)], 31u64),
        (100.0, 850.0, "tilt", vec![(1, 0.6)], 32),
        (300.0, 600.0, "tilt+echo", vec![(1, -0.5), (21, 0.35)], 33),
    ] {
        let a = format!(
            "fsk --levels 2 --baud {br} --shift {shift} --sr 8000 --freq 1700 --dur 6 --seed {seed}"
        );
        let v: Vec<&str> = a.split_whitespace().collect();
        let x = fir(&samples(&make(&v)), &taps);
        cases.push((
            format!("{a} {cname}"),
            Truth::fsk(2, br, shift),
            noisy(&real(x, 8000.0), 20.0, seed),
        ));
    }
    let fails = sweep(cases);
    assert!(
        fails.is_empty(),
        "{} failures:\n{}",
        fails.len(),
        fails.join("\n")
    );
}

/// Rect OQPSK (a carrier dwell between the offset steps): never a confident MFSK-3.
#[test]
fn rect_oqpsk_quick() {
    let mut cases = Vec::new();
    for (sr, br, seed) in [(8000.0, 600.0, 41u64), (9600.0, 1200.0, 42)] {
        let a = format!(
            "qpsk --oqpsk --pulse rect --baud {br} --sr {sr} --freq 1800 --dur 4 --snr 25 --seed {seed}"
        );
        let v: Vec<&str> = a.split_whitespace().collect();
        let t = Truth {
            ok: vec![
                (SignalClass::Msk, None),
                (SignalClass::Psk, Some("QPSK")),
                (SignalClass::Psk, Some("MSK/OQPSK-like")),
            ],
            br: vec![br, 2.0 * br],
            carrier: Some(1800.0),
            n_ary: vec![2, 4],
            shift: vec![br / 2.0, br],
            baud: br,
        };
        cases.push((a.clone(), t, make(&v)));
    }
    let fails = sweep(cases);
    assert!(
        fails.is_empty(),
        "{} failures:\n{}",
        fails.len(),
        fails.join("\n")
    );
}

/// Tracked: rect QPSK / PSK-8 at 4–5 samples per symbol read as a confident MSK/GMSK.
#[test]
#[ignore = "known K-4 issue: rect QPSK/PSK-8 at 4-5 samples/symbol -> confident MSK/GMSK"]
fn known_rect_qpsk_psk8_at_2400_bd() {
    let mut cases = Vec::new();
    let mut seed = 500;
    for n in [4u32, 8] {
        for sr in [9600.0, 11025.0, 12000.0] {
            seed += 1;
            let a = psk_args(n, sr, 1800.0, 2400.0, false, 20.0, seed);
            cases.push((a.join(" "), Truth::psk(n, 2400.0, 1800.0), make_args(&a)));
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

/// Tracked: rect BPSK 2400 Bd at 9600 Hz, ADP's Br 1200 — also seen at 12000 Hz (5 samples
/// per symbol): BPSK 0.66 with Br 1200 (seed 403).
#[test]
#[ignore = "known K-4 issue: rect BPSK 2400 Bd @ 9600 Hz with ADP Br 1200 (also @ 12000 Hz)"]
fn known_rect_bpsk_2400_at_9600_and_12000() {
    let mut cases = Vec::new();
    for (sr, seed) in [
        (9600.0, 9u64),
        (9600.0, 402),
        (9600.0, 405),
        (12000.0, 403),
        (12000.0, 406),
    ] {
        let a = psk_args(2, sr, 1800.0, 2400.0, false, 20.0, seed);
        cases.push((a.join(" "), Truth::psk(2, 2400.0, 1800.0), make_args(&a)));
    }
    let fails = sweep(cases);
    assert!(
        fails.is_empty(),
        "{} failures:\n{}",
        fails.len(),
        fails.join("\n")
    );
}

/// FSK-2 idling on mark 85 % of the time (bursts of 20 random bits between idle runs): never
/// confidently wrong. (The tracked mark-idle issue — CW 0.77 / Analog 0.50 — does not show on
/// these synthetic signals: FSK-2 / MFSK-5 guesses ≤ 0.45.)
#[test]
fn fsk2_mark_idle_bursts_is_never_confidently_wrong() {
    // Bursts of 20 random bits between idle mark runs: 85 % of the time on mark.
    let mut cases = Vec::new();
    for (br, shift, seed) in [
        (50.0, 170.0, 3u64),
        (100.0, 170.0, 4),
        (50.0, 450.0, 5),
        (300.0, 600.0, 6),
    ] {
        let mut elems = Vec::new();
        let mut k = 0;
        while (elems.len() as f64) < 8.0 * br {
            elems.extend(biased_bits(20, 0.5, seed * 1000 + k));
            elems.extend(std::iter::repeat_n((true, 1.0), 113));
            k += 1;
        }
        let v = two_tone(8000.0, 1500.0, shift, br, &elems, 0.5);
        cases.push((
            format!("FSK-2 {br} Bd shift {shift} mark idle 0.85"),
            Truth::fsk(2, br, shift),
            noisy(&real(v, 8000.0), 20.0, seed),
        ));
    }
    let fails = sweep(cases);
    assert!(
        fails.is_empty(),
        "{} failures:\n{}",
        fails.len(),
        fails.join("\n")
    );
}

/// An ITA-2 keying (start bit, 5 data bits, `stop` stop bits) at `br` Bd, 20 dB.
fn ita2(br: f64, shift: f64, sr: f64, stop: f64, seed: u64) -> sa_core::Signal {
    let frames = ita2_frames((12.0 * br / (6.0 + stop)) as usize, stop, seed);
    let v = two_tone(sr, 1700.0, shift, br, &frames, 0.5);
    noisy(&real(v, sr), 20.0, seed)
}

fn names_keying(r: &sa_analysis::classify::ClassifyResult) -> bool {
    r.ranked.iter().any(|x| {
        x.evidence
            .iter()
            .any(|e| e.contains("× the rate of a keying at about"))
    })
}

/// ITA-2 at 50 Bd with 1.5 stop bits, shift 450 Hz at 11025 Hz: ADP locks at 1000 Bd (20 × the
/// keying). K-5 `run_p25_s`: the evidence names the keying, no FSK / MFSK / MSK is confirmed, no
/// Br and no h are reported.
#[test]
fn ita2_keying_harmonic_is_named_and_gives_no_br() {
    let r = auto(&ita2(50.0, 450.0, 11025.0, 1.5, 2));
    println!("{}", summary(&r));
    let adp = r.tools.adp.as_ref().and_then(|a| a.br).unwrap_or(0.0);
    let p25 = r.tools.aof.as_ref().and_then(|a| a.run_p25_s);
    println!("ADP Br {adp:.1}, run p25 {p25:?}");
    assert!(
        names_keying(&r),
        "keying harmonic not named: {}",
        summary(&r)
    );
    // The lower quartile of the runs: one bit (20 ms) or more.
    assert!(p25.is_some_and(|p| p >= 0.015), "run_p25_s {p25:?}");
    for x in r.ranked.iter().filter(|x| {
        matches!(
            x.class,
            SignalClass::Fsk2 | SignalClass::Mfsk | SignalClass::Msk
        )
    }) {
        assert!(x.confidence <= GUESS_CAP + 1e-9, "{}", summary(&r));
    }
    assert!(r.params.h.is_none(), "{}", summary(&r));
    assert_k4(&Truth::fsk(2, 50.0, 450.0), &r, "ITA-2 50 Bd / 450 Hz");
}

/// ITA-2 with one stop bit (every element one bit): ADP's Br is the keying rate, the runs are
/// one bit — no keying harmonic, a confirmed FSK-2 at the right Br is allowed.
#[test]
fn ita2_with_one_stop_bit_names_no_keying_harmonic() {
    for (br, shift, sr, seed) in [(50.0, 170.0, 8000.0, 7u64), (75.0, 850.0, 12000.0, 8)] {
        let r = auto(&ita2(br, shift, sr, 1.0, seed));
        println!("ITA-2 {br} Bd 1 stop: {}", summary(&r));
        assert!(!names_keying(&r), "{}", summary(&r));
        assert_k4(&Truth::fsk(2, br, shift), &r, "ITA-2 one stop bit");
    }
}

/// ITA-2 at 45.45 / 50 Bd with 1.5 stop bits, shift 170 Hz (the common RTTY): the elements sit
/// on a half-bit lattice, ADP reads 2 × the keying rate (90.9 / 100 Bd, confidence 0.69–0.82)
/// and the shortest runs last 2 symbols of it — under the 2.5 of `KEYING_HARMONIC_MIN`.
/// Found by the tester: a confident FSK-2 (0.81–0.85) with Br 2 × the truth and h 1.7–1.9;
/// Apply would write the wrong Br.
#[test]
fn ita2_rtty_1_5_stop_bits_has_no_confident_wrong_br() {
    let mut fails = Vec::new();
    for (br, sr, seed) in [(50.0, 8000.0, 1u64), (45.45, 8000.0, 3), (50.0, 9600.0, 5)] {
        let r = auto(&ita2(br, 170.0, sr, 1.5, seed));
        let name = format!("ITA-2 {br} Bd shift 170 sr {sr}");
        println!("{name}: {}", summary(&r));
        let v = violations(&Truth::fsk(2, br, 170.0), &r);
        if !v.is_empty() {
            fails.push(format!("{name}: {v:?}: {}", summary(&r)));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// An MSK (shift Br/2) keyed with ITA-2-like frames (1.5 stop bits) at 300 / 600 / 1200 Bd: the
/// Br is right (X^N's line-pair Br, or ADP's) or absent. Found by the tester: ADP locks on a
/// line of the 7.5-bit character comb (560 / 1120 / 320 Bd = 7 · 80, 7 · 160, 8 · 40 Hz,
/// confidence 0.5–0.69), and FSK-2 is confirmed (0.63–0.81) with that Br and h ≈ 0.53.
#[test]
fn msk_with_framed_keying_has_no_harmonic_br() {
    let mut fails = Vec::new();
    for (br, sr, seed) in [
        (600.0, 8000.0, 11u64),
        (1200.0, 9600.0, 12),
        (300.0, 8000.0, 13),
    ] {
        let frames = ita2_frames((5.0 * br / 7.5) as usize, 1.5, seed);
        let v = two_tone(sr, 1800.0, br / 2.0, br, &frames, 0.5);
        let r = auto(&noisy(&real(v, sr), 20.0, seed));
        println!("MSK-framed {br} @ {sr}: {}", summary(&r));
        let t = Truth::msk(br, 1800.0);
        let v = violations(&t, &r);
        if !v.is_empty() {
            fails.push(format!("{br} @ {sr}: {v:?}: {}", summary(&r)));
        }
    }
    assert!(
        fails.is_empty(),
        "{} failures:\n{}",
        fails.len(),
        fails.join("\n")
    );
}

/// An MSK whose bits come in runs of three (an MSK at Br keyed at Br/3): ADP's clock at the
/// bit lattice Br is then a harmonic of the keying (runs of 3+ symbols). No MSK / FSK is
/// confirmed with a wrong Br: the Br is X^N's line pair's (= Br), Br/3, or absent.
#[test]
fn msk_with_long_runs_has_no_wrong_br() {
    let mut fails = Vec::new();
    for (br, sr, seed) in [
        (600.0, 8000.0, 51u64),
        (1200.0, 9600.0, 52),
        (1200.0, 12000.0, 53),
    ] {
        let bits: Vec<(bool, f64)> = biased_bits((4.0 * br / 3.0) as usize, 0.5, seed)
            .into_iter()
            .map(|(b, _)| (b, 3.0))
            .collect();
        let v = two_tone(sr, 1800.0, br / 2.0, br, &bits, 0.5);
        let r = auto(&noisy(&real(v, sr), 20.0, seed));
        println!("MSK runs of 3, {br} @ {sr}: {}", summary(&r));
        let mut t = Truth::msk(br, 1800.0);
        // Keyed at Br/3 the same signal is an FSK-2 with h = 1.5.
        t.br = vec![br, br / 3.0];
        let v = violations(&t, &r);
        if !v.is_empty() {
            fails.push(format!("{br} @ {sr}: {v:?}: {}", summary(&r)));
        }
    }
    assert!(
        fails.is_empty(),
        "{} failures:\n{}",
        fails.len(),
        fails.join("\n")
    );
}

/// Plain random MSK (ADP right): still confirmed MSK with the right Br (no regression of the
/// keying-harmonic rule: one-symbol runs).
#[test]
fn random_msk_keeps_its_br() {
    for (br, sr, seed) in [(600.0, 8000.0, "21"), (1200.0, 9600.0, "22")] {
        let a = [
            "msk",
            "--baud",
            &br.to_string(),
            "--sr",
            &sr.to_string(),
            "--freq",
            "1800",
            "--dur",
            "4",
            "--snr",
            "25",
            "--seed",
            seed,
        ]
        .map(String::from);
        let r = auto(&make_args(&a));
        println!("MSK {br}: {}", summary(&r));
        let mut t = Truth::msk(br, 1800.0);
        t.ok = vec![(SignalClass::Msk, None)];
        assert_k4(&t, &r, "random MSK");
        assert!(
            !r.ranked.iter().any(|x| x
                .evidence
                .iter()
                .any(|e| e.contains("× the rate of a keying"))),
            "random MSK named a keying harmonic: {}",
            summary(&r)
        );
    }
}

/// Receiver noise: Gaussian white noise through a 300–2700 Hz band-pass (windowed sinc, 511
/// taps: skirts ≈ 50 Hz wide), plus a record floor about 30 dB under the passband density.
fn ssb_noise(sr: f64, secs: f64, seed: u64) -> sa_core::Signal {
    let n = (sr * secs) as usize;
    let Samples::Real(w) = sa_gen::white_noise(n, 0.3, false, seed) else {
        unreachable!()
    };
    let (lo, hi, taps) = (300.0 / sr, 2700.0 / sr, 511usize);
    let m = (taps / 2) as f64;
    let h: Vec<f64> = (0..taps)
        .map(|k| {
            let x = k as f64 - m;
            let sinc = |f: f64| {
                if x == 0.0 {
                    2.0 * f
                } else {
                    (std::f64::consts::TAU * f * x).sin() / (std::f64::consts::PI * x)
                }
            };
            let win = 0.42 - 0.5 * (std::f64::consts::TAU * k as f64 / (taps - 1) as f64).cos()
                + 0.08 * (2.0 * std::f64::consts::TAU * k as f64 / (taps - 1) as f64).cos();
            (sinc(hi) - sinc(lo)) * win
        })
        .collect();
    let v: Vec<f32> = (0..n)
        .map(|i| {
            let mut y = 0.0;
            for (k, &hk) in h.iter().enumerate() {
                if i >= k {
                    y += hk * f64::from(w[i - k]);
                }
            }
            y as f32
        })
        .collect();
    noisy(&real(v, sr), 30.0, seed + 1)
}

/// Noise in an SSB-like passband, selected inside it: never a confident class or Br / n-Ary /
/// shift; noise a guess (≤ 0.45).
#[test]
fn noise_inside_ssb_passband_is_never_confident() {
    let mut fails = Vec::new();
    for (sr, seed) in [(8000.0, 1u64), (11025.0, 2), (12000.0, 3)] {
        let s = ssb_noise(sr, 8.0, seed);
        for (lo, hi) in [(1400.0, 1600.0), (1000.0, 2000.0), (600.0, 2400.0)] {
            let r = in_band(&s, lo, hi);
            println!("SSB noise sr {sr} {lo}-{hi}: {}", summary(&r));
            for x in &r.ranked {
                if x.class != SignalClass::Unknown && x.confidence > GUESS_CAP + 1e-9 {
                    fails.push(format!(
                        "sr {sr} {lo}-{hi}: {} {:.2}",
                        x.label, x.confidence
                    ));
                }
            }
            if r.params.br.is_some() || r.params.n_ary.is_some() || applied_shift(&r).is_some() {
                fails.push(format!("sr {sr} {lo}-{hi}: params on noise {:?}", r.params));
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// The passband named: a selection well inside the passband (the "floor near the band", the
/// band widened by its width on each side, stays inside it) has a raised floor on a flat
/// passband, and noise (≤ 0.45) says "receiver noise or the flat top of a wider signal".
fn passband_named(sr: f64, seed: u64, lo: f64, hi: f64) -> Result<(), String> {
    let r = in_band(&ssb_noise(sr, 8.0, seed), lo, hi);
    println!("SSB noise sr {sr} {lo}-{hi}: {}", summary(&r));
    let f = &r.features;
    if !(f.flat_passband && f.floor_rise_db >= 1.5) {
        return Err(format!(
            "sr {sr} {lo}-{hi}: flat passband {} floor rise {:.1} dB",
            f.flat_passband, f.floor_rise_db
        ));
    }
    for x in r.ranked.iter().filter(|x| x.class == SignalClass::Noise) {
        if x.confidence > GUESS_CAP + 1e-9
            || !x.evidence.iter().any(|e| {
                e.contains("flat passband") && e.contains("receiver noise or the flat top")
            })
        {
            return Err(format!(
                "sr {sr} {lo}-{hi}: noise {:.2} {:?}",
                x.confidence, x.evidence
            ));
        }
    }
    Ok(())
}

#[test]
fn ssb_passband_is_named_for_a_600_hz_selection() {
    let fails: Vec<String> = [(8000.0, 1u64), (11025.0, 2), (12000.0, 3)]
        .into_iter()
        .filter_map(|(sr, seed)| passband_named(sr, seed, 1200.0, 1800.0).err())
        .collect();
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// 200 Hz selections inside the 300–2700 Hz passband. Found by the tester: at 11025 / 12000 Hz
/// `flat_passband` is false (floor rise 33 dB), so noise's evidence says "a signal filling the
/// band at a low SNR" instead of naming the passband (K-4 still holds: noise ≤ 0.45). Passes at
/// 8000 Hz and for 600 Hz selections.
#[test]
fn ssb_passband_is_named_for_a_200_hz_selection() {
    let fails: Vec<String> = [(8000.0, 1u64), (11025.0, 2), (12000.0, 3)]
        .into_iter()
        .flat_map(|(sr, seed)| {
            [(1400.0, 1600.0), (900.0, 1100.0)]
                .into_iter()
                .filter_map(move |(lo, hi)| passband_named(sr, seed, lo, hi).err())
        })
        .collect();
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// White noise over the whole record (floor not raised): noise is still confirmed.
#[test]
fn white_noise_is_still_confirmed_noise() {
    let s = sa_core::Signal::new(sa_gen::white_noise(8000 * 6, 0.3, false, 5), 8000.0, "w");
    for (lo, hi) in [(1000.0, 2000.0), (300.0, 3700.0)] {
        let r = in_band(&s, lo, hi);
        println!("white {lo}-{hi}: {}", summary(&r));
        assert_eq!(r.class, SignalClass::Noise, "{}", summary(&r));
        assert!(r.confidence > GUESS_CAP, "{}", summary(&r));
        assert!(
            r.features.floor_rise_db < 1.5,
            "{}",
            r.features.floor_rise_db
        );
    }
}

/// Selections inside the flat top of wide RRC signals (PSK-8 / BPSK at sr 12000 / 48000):
/// noise never confirmed, and nothing else confidently wrong.
#[test]
fn flat_top_of_wide_rrc_signals_is_no_confirmed_noise() {
    let mut fails = Vec::new();
    for (a, lo, hi) in [
        (
            "psk --order 8 --sr 12000 --freq 3000 --baud 4800 --pulse rrc --alpha 0.15 --snr 35 --dur 8 --seed 3",
            2500.0,
            3500.0,
        ),
        (
            "bpsk --sr 48000 --freq 12000 --baud 9600 --pulse rrc --alpha 0.2 --snr 35 --dur 4 --seed 4",
            10000.0,
            14000.0,
        ),
        (
            "qam16 --sr 9600 --freq 2400 --baud 3200 --pulse rrc --alpha 0.1 --snr 35 --dur 8 --seed 5",
            1900.0,
            2900.0,
        ),
    ] {
        let v: Vec<&str> = a.split_whitespace().collect();
        let r = in_band(&make(&v), lo, hi);
        println!("{a} [{lo}-{hi}]: {}", summary(&r));
        for x in &r.ranked {
            if x.class == SignalClass::Noise && x.confidence > GUESS_CAP + 1e-9 {
                fails.push(format!("{a}: confirmed noise {:.2}", x.confidence));
            }
            if matches!(
                x.class,
                SignalClass::Cw | SignalClass::Fsk2 | SignalClass::Mfsk | SignalClass::Msk
            ) && x.confidence > GUESS_CAP + 1e-9
            {
                fails.push(format!("{a}: {} {:.2}", x.label, x.confidence));
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// A frame comb (the same probe at the start of every frame) on QPSK 1200 Bd and PSK-8 2400 Bd
/// at standard HF setups: no FSK tones, no confident wrong class, Br absent or right.
#[test]
fn psk_with_frame_comb_is_never_confidently_wrong() {
    let mut fails = Vec::new();
    // (n, sr, br, frame samples, probe samples): carrier 1800 Hz is an integer number of
    // cycles per frame, so the copied probe keeps the carrier phase.
    for (n, sr, br, frame, probe, seed) in [
        (4u32, 8000.0, 1200.0, 2000usize, 600usize, 31u64),
        (8, 9600.0, 2400.0, 1024, 320, 32),
        (8, 12000.0, 2400.0, 1280, 400, 33),
        (2, 9600.0, 1200.0, 1600, 480, 34),
    ] {
        let a = psk_args(n, sr, 1800.0, br, true, 99.0, seed);
        let mut a_probe = a.clone();
        let i = a_probe.iter().position(|x| x == "--seed").unwrap();
        a_probe[i + 1] = (seed + 100).to_string();
        let p = samples(&make_args(&a_probe));
        let mut v = samples(&make_args(&a));
        for f in v.chunks_mut(frame) {
            let m = f.len().min(probe);
            f[..m].copy_from_slice(&p[..m]);
        }
        let r = auto(&noisy(&real(v, sr), 25.0, seed));
        let name = format!("PSK-{n} {br} Bd @ {sr} frames {frame}/{probe}");
        println!("{name}: {}", summary(&r));
        let mut e = violations(&Truth::psk(n, br, 1800.0), &r);
        for x in &r.ranked {
            if x.evidence
                .iter()
                .any(|e| e.starts_with("plain spectrum: two switching"))
            {
                e.push(format!("{}: FSK tones in a frame comb", x.label));
            }
        }
        if !e.is_empty() {
            fails.push(format!("{name}: {e:?}: {}", summary(&r)));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// PSK with a residual carrier and a spur Br/2 or Br away (the spacing of an integer-h FSK):
/// no FSK confirmed, no confident wrong class, params absent or right.
#[test]
fn psk_with_residual_carrier_and_spur_is_never_confidently_wrong() {
    let mut fails = Vec::new();
    for (n, sr, br, fc, spur, seed) in [
        (4u32, 8000.0, 1200.0, 1800.0, 2400.0, 41u64),
        (4, 9600.0, 2400.0, 1800.0, 3000.0, 42),
        (2, 12000.0, 1200.0, 1500.0, 900.0, 43),
        (8, 11025.0, 1200.0, 1800.0, 2400.0, 44),
    ] {
        let a = psk_args(n, sr, fc, br, true, 25.0, seed);
        let mut v = samples(&make_args(&a));
        let r0 = rms(&v);
        for (i, x) in v.iter_mut().enumerate() {
            let t = i as f64 / sr;
            *x += (0.25 * r0 * (std::f64::consts::TAU * fc * t).cos()
                + 0.25 * r0 * (std::f64::consts::TAU * spur * t + 0.3).cos())
                as f32;
        }
        let r = auto(&real(v, sr));
        let name = format!("PSK-{n} {br} Bd @ {sr} fc {fc} spur {spur}");
        println!("{name}: {}", summary(&r));
        let mut e = violations(&Truth::psk(n, br, fc), &r);
        for x in r.ranked.iter().filter(|x| {
            matches!(x.class, SignalClass::Fsk2 | SignalClass::Mfsk) && x.confidence > GUESS_CAP
        }) {
            e.push(format!("{} {:.2}", x.label, x.confidence));
        }
        if !e.is_empty() {
            fails.push(format!("{name}: {e:?}: {}", summary(&r)));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}
