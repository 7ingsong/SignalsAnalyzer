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

/// One case of the Fc sweeps: `sa gen` as the CLI makes it (6 s… here 4 s, 20 dB), the H band
/// `band`, the Br given or not. Returns a description, whether the suggestion is right
/// (`None`: no suggestion) and its confidence.
struct Case {
    sr: u32,
    br: u32,
    pulse: &'static str,
    /// 2, 4, 8 (PSK) or 16 (QAM-16).
    m: u32,
    fc: u32,
    multipath: bool,
    given: bool,
    band: (f64, f64),
}

fn run_case(c: &Case) -> (String, Option<bool>, Option<Confidence>) {
    let (what, right, a) = run_auto(c);
    (what, right, a.confidence)
}

/// [`run_case`] with the whole result.
fn run_auto(c: &Case) -> (String, Option<bool>, AutoHarmonics) {
    run_seeded(c, c.fc + c.m + c.br, 4.0)
}

/// [`run_auto`] with the generator's seed and duration (s) given.
fn run_seeded(c: &Case, seed: u32, dur: f64) -> (String, Option<bool>, AutoHarmonics) {
    let (kind, order) = if c.m == 16 {
        ("qam", "16".to_string())
    } else {
        ("psk", c.m.to_string())
    };
    let v = [
        kind.to_string(),
        "--order".into(),
        order,
        "--pulse".into(),
        c.pulse.into(),
        "--sr".into(),
        c.sr.to_string(),
        "--freq".into(),
        c.fc.to_string(),
        "--baud".into(),
        c.br.to_string(),
        "--dur".into(),
        dur.to_string(),
        "--amp".into(),
        "0.3".into(),
        "--snr".into(),
        "20".into(),
        "--seed".into(),
        seed.to_string(),
    ];
    let mut args: Vec<&str> = v.iter().map(String::as_str).collect();
    if c.multipath {
        args.push("--multipath");
    }
    let s = make(&args);
    let sel = Selection::default().with_freq(c.band.0, c.band.1);
    let a =
        involution::auto_with(&s, &sel, c.given.then_some(f64::from(c.br)), &no_progress).unwrap();
    let want = if c.m == 16 { 4 } else { c.m };
    let right = a
        .n_ary
        .map(|n| n == want && a.carrier.is_some_and(|f| (f - f64::from(c.fc)).abs() < 3.0));
    let what = format!(
        "sr {} Br {} {} M {} Fc {} multipath {} Br given {} band {:?}: {}",
        c.sr,
        c.br,
        c.pulse,
        c.m,
        c.fc,
        c.multipath,
        c.given,
        c.band,
        summary(&a)
    );
    (what, right, a)
}

/// Runs the cases in parallel; asserts no wrong High, at least `min_right` (fraction) right,
/// at most 10 % wrong.
fn check_sweep(cases: &[Case], min_right: f64) {
    use rayon::prelude::*;
    let out: Vec<_> = cases.par_iter().map(run_case).collect();
    let wrong_high: Vec<&String> = out
        .iter()
        .filter(|(_, r, c)| *r == Some(false) && *c == Some(Confidence::High))
        .map(|(w, _, _)| w)
        .collect();
    let right = out.iter().filter(|(_, r, _)| *r == Some(true)).count();
    let wrong = out.iter().filter(|(_, r, _)| *r == Some(false)).count();
    for (w, r, _) in &out {
        if *r != Some(true) {
            eprintln!("{w}");
        }
    }
    eprintln!("{} cases: {right} right, {wrong} wrong", out.len());
    assert!(wrong_high.is_empty(), "wrong and High: {wrong_high:#?}");
    assert!(
        right as f64 >= min_right * out.len() as f64,
        "{right} of {} right",
        out.len()
    );
    assert!(wrong * 10 <= out.len(), "{wrong} of {} wrong", out.len());
}

/// Fc sweep (the rules must not be fitted to 1800 Hz): rect / RRC PSK-2/4/8 at 1500–2100 Hz
/// in steps of 150 Hz, with and without the generator's multipath channel, the Br given or
/// not, at 11025 Hz (2400 Bd), 8000 Hz (1200 Bd) and 48000 Hz (2400 Bd), H band 300–3300 Hz.
/// Every suggestion is the right n-Ary with the carrier within 3 Hz, or there is none; a
/// wrong one is never High, and most are right. Many of these carriers are multiples of
/// Br/N (their carrier lines lie at clock multiples) and 8000 Hz is a multiple of 400 Hz
/// (every line of PSK-8 at a multiple of 150 Hz lies at a folded clock multiple).
#[test]
fn fc_sweep_is_right_or_silent_never_wrong_high() {
    let mut cases = Vec::new();
    for (sr, br) in [(11025u32, 2400u32), (8000, 1200), (48000, 2400)] {
        for pulse in ["rect", "rrc"] {
            for m in [2u32, 4, 8] {
                for fc in (1500u32..=2100).step_by(150) {
                    for multipath in [false, true] {
                        cases.push(Case {
                            sr,
                            br,
                            pulse,
                            m,
                            fc,
                            multipath,
                            // The Br is given for every other carrier.
                            given: (fc / 150) % 2 == 0,
                            band: (300.0, 3300.0),
                        });
                    }
                }
            }
        }
    }
    check_sweep(&cases, 0.7);
}

/// Clean RRC PSK-8 at 8000 Hz, 1200 Bd (review of H-4): the X⁸ line of a carrier at a
/// multiple of 150 Hz lies at a multiple of Br folded at the sample rate (1600 Hz: X⁸
/// 12800 Hz = 8000 + 4·Br). RRC pulses do not alias, the envelope has no folded clock line:
/// the line is the carrier's (it was rejected and X¹⁶ took a sideline, 1675 Hz). The noise
/// peaks of the envelope at the folded positions must not count as aliasing either (seeds
/// of the review that gave none: 1600 Hz seed 3, 2050 Hz seed 3, 1750 Hz seed 4, 1450 Hz
/// seed 1458; 6 s).
#[test]
fn rrc_psk8_at_8000_hz_folded_multiples_are_carriers() {
    let case = |fc| Case {
        sr: 8000,
        br: 1200,
        pulse: "rrc",
        m: 8,
        fc,
        multipath: false,
        given: false,
        band: (300.0, 3300.0),
    };
    let mut runs: Vec<(u32, Option<u32>)> = [1300u32, 1600, 1750, 1900, 2050]
        .into_iter()
        .map(|fc| (fc, None))
        .collect();
    runs.extend([
        (1600, Some(3)),
        (2050, Some(3)),
        (1750, Some(4)),
        (1450, Some(1458)),
    ]);
    for (fc, seed) in runs {
        let c = case(fc);
        let (what, right, _) = match seed {
            Some(s) => run_seeded(&c, s, 6.0),
            None => run_auto(&c),
        };
        eprintln!("seed {seed:?}: {what}");
        assert_eq!(right, Some(true), "seed {seed:?}: {what}");
    }
}

/// RRC QPSK at 1200 Bd through multipath (review of H-4): at 1800 Hz the X⁴ line 7200 Hz =
/// 6·Br is a clock multiple and the multipath comb is flat (X⁸ 14400 Hz = 12·Br no
/// independent confirmation), but `|z|²` of RRC pulses is band-limited to (1 + α)·Br: no
/// clock line reaches 6·Br, the centred line is kept, medium. 1650 / 1950 Hz (X⁴ at 5.5 /
/// 6.5·Br) are no clock multiples. The rect pulse at 1800 Hz must not say "first line at
/// X^12: probably QAM" when X⁴ had the carrier and lost it to the clock rule.
#[test]
fn commensurate_qpsk_through_multipath_is_kept_medium() {
    for (pulse, fc, given) in [
        ("rrc", 1800u32, false),
        ("rrc", 1800, true),
        ("rrc", 1650, false),
        ("rrc", 1950, true),
        ("rect", 1800, false),
    ] {
        let c = Case {
            sr: 11025,
            br: 1200,
            pulse,
            m: 4,
            fc,
            multipath: true,
            given,
            band: (300.0, 3300.0),
        };
        let (what, right, a) = run_auto(&c);
        eprintln!("{what}; {}", a.qam_note());
        if pulse == "rrc" {
            assert_eq!(right, Some(true), "{what}");
            assert!(a.confidence <= Some(Confidence::Medium), "{what}");
        } else {
            assert_ne!(right, Some(false), "{what}");
            assert!(!(a.order == Some(12) && a.qam_hint), "{what}");
        }
    }
}

/// Rule 1 never keeps the clock line at Br itself, except that a line holding
/// [`involution::CARRIER_SHARE`] of z^N's power is not tested as a clock line at all: BPSK with
/// Fc = Br/2 (I/Q, 600 Hz, 1200 Bd) has its X² carrier line at Br.
#[test]
fn bpsk_at_half_br_escapes_the_clock_rule_by_its_share() {
    let s = make(&[
        "psk",
        "--order",
        "2",
        "--pulse",
        "rrc",
        "--complex",
        "--sr",
        "9600",
        "--freq",
        "600",
        "--baud",
        "1200",
        "--dur",
        "4",
        "--amp",
        "0.3",
        "--snr",
        "20",
    ]);
    let sel = Selection::default().with_freq(-400.0, 1600.0);
    for br in [None, Some(1200.0)] {
        let a = involution::auto_with(&s, &sel, br, &no_progress).unwrap();
        let what = format!("Br {br:?}: {}", summary(&a));
        eprintln!("{what}");
        assert_eq!(a.n_ary, Some(2), "{what}");
        assert!((a.carrier.unwrap() - 600.0).abs() < 0.1, "{what}");
        let line = a.chosen().and_then(|o| o.line).unwrap();
        assert!(line.share >= involution::CARRIER_SHARE, "{what}");
        assert!(
            !a.rejected
                .iter()
                .any(|r| matches!(r.reason, RejectReason::ClockLine { .. })),
            "{what}"
        );
    }
}

/// Off-grid Fc sweep (review of H-4): sample rates 9600 / 22050 Hz, Br 600 / 1800 Bd,
/// carriers 1133 / 1717 / 2333 Hz (not multiples of anything), rect / RRC PSK-4, PSK-8 and
/// QAM-16, with and without multipath, the H band Fc ± 0.9·Br, the Br given with multipath.
#[test]
fn off_grid_sweep_is_right_or_silent_never_wrong_high() {
    let mut cases = Vec::new();
    for sr in [9600u32, 22050] {
        for br in [600u32, 1800] {
            for pulse in ["rect", "rrc"] {
                for m in [4u32, 8, 16] {
                    for fc in [1133u32, 1717, 2333] {
                        for multipath in [false, true] {
                            let (f, b) = (f64::from(fc), f64::from(br));
                            cases.push(Case {
                                sr,
                                br,
                                pulse,
                                m,
                                fc,
                                multipath,
                                given: multipath,
                                band: (
                                    (f - 0.9 * b).max(50.0),
                                    (f + 0.9 * b).min(f64::from(sr) / 2.0 - 50.0),
                                ),
                            });
                        }
                    }
                }
            }
        }
    }
    check_sweep(&cases, 0.7);
    // Review of H-4 (2b02260): rect QPSK at 1875 Hz, 1200 Bd through multipath with Br
    // given was "4 @ 1575, High": the sideline 4·Fc − Br led by 2.1 dB. The same channel
    // draw at three sample rates: never wrong and High.
    for sr in [8000u32, 16000, 24000] {
        let c = Case {
            sr,
            br: 1200,
            pulse: "rect",
            m: 4,
            fc: 1875,
            multipath: true,
            given: true,
            band: (795.0, 2955.0),
        };
        let (what, right, a) = run_seeded(&c, 1875 * 5 + 1200 * 3 + 11, 6.0);
        eprintln!("{what}");
        assert!(
            !(right == Some(false) && a.confidence == Some(Confidence::High)),
            "wrong and High: {what}"
        );
    }
}

/// Review of H-4, finding 1: rect PSK-8 and QAM-16 at 1133 Hz, 1800 Bd, 22050 Hz through
/// multipath. The X² clock line at Br (1800 Hz, "carrier 900") sits near the clock centre and
/// X⁴ has the clock line 2·Br = 3600 Hz at "the same carrier": that confirmation is circular
/// and the envelope |z|² has the line at Br. Never n-Ary 2; the right answer or none.
#[test]
fn x2_clock_line_at_br_is_never_an_n_ary() {
    for (m, want) in [(8u32, 8u32), (16, 4)] {
        for given in [false, true] {
            let c = Case {
                sr: 22050,
                br: 1800,
                pulse: "rect",
                m,
                fc: 1133,
                multipath: true,
                given,
                band: (50.0, 2753.0),
            };
            let (what, right, conf) = run_case(&c);
            eprintln!("{what}");
            assert_ne!(right, Some(false), "{what}");
            if right == Some(true) {
                assert!(conf.is_some(), "{what} (n-Ary {want})");
            }
        }
    }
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

/// Each side of DOMINANT_DB (off-grid: RRC QPSK at 1717 Hz, 600 Bd, 9600 Hz, Br given, H
/// band 1177–2257 Hz, the carrier at the clock centre in both). Without multipath the X⁴
/// carrier line leads the next line by ≈ 8 dB: right and high. Through multipath the X⁴ comb
/// is flat (the strongest line leads by ≈ 1.3 dB, a ±Br neighbour within 2 dB): not high,
/// even where the line is the right one.
#[test]
fn flat_comb_is_never_high_a_dominant_line_is() {
    let case = |multipath| Case {
        sr: 9600,
        br: 600,
        pulse: "rrc",
        m: 4,
        fc: 1717,
        multipath,
        given: true,
        band: (1177.0, 2257.0),
    };
    let (what, right, conf) = run_case(&case(false));
    eprintln!("{what}");
    assert_eq!(right, Some(true), "{what}");
    assert_eq!(conf, Some(Confidence::High), "{what}");
    let (what, _, conf) = run_case(&case(true));
    eprintln!("{what}");
    assert_ne!(conf, Some(Confidence::High), "{what}");
}
