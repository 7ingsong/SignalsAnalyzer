//! GitHub #27 (PLL behaviour is erratic: it should stay near the known carrier): the AFC
//! through dispersive channels and after a noise lead-in, the carrier range (the bound of the
//! AFC and the PLL around the entered carrier), the leak of an unlocked loop, and PLL Hard.

mod pp46t_common;

use pp46t_common::*;
use sa_analysis::phaseplane::{ConstellationKind, DemodParams, DemodResult, PllSpeed};
use sa_core::{Complex32, Samples, Signal};
use sa_gen::{Constellation as G, Pulse};

mod pp27_common;

use pp27_common::*;

/// The AFC through a few random 3-path channels (QPSK and 8-PSK, true offsets 0 and 20 Hz):
/// within 1 Hz of the truth, or no confident estimate (the entered carrier kept). QPSK is
/// always measured; 8-PSK's X^8 line does not dominate its multipath self-noise through
/// these channels and the AFC abstains (before #27 a third of them took a line or the
/// spectrum's tilted centroid 80–90 Hz off; [1, 0.5∠1.2, 0.3∠−2.5] gave QPSK −78.2 Hz). The
/// sweep over 120 channels is in `slow_pp27_afc_channels.rs`.
#[test]
fn afc_through_random_channels_is_right_or_abstains() {
    let mut fails = Vec::new();
    let mut abstained = [0, 0];
    for seed in 1..=6u64 {
        for (k, (g, n)) in [(G::Qpsk, 4), (G::Psk8, 8)].into_iter().enumerate() {
            for df in [0.0, 20.0] {
                match check(g, n, seed, df) {
                    Ok(None) => abstained[k] += 1,
                    Ok(Some(_)) => {}
                    Err(e) => fails.push(e),
                }
            }
        }
    }
    println!(
        "abstained: QPSK {} of 12, 8-PSK {} of 12",
        abstained[0], abstained[1]
    );
    assert!(fails.is_empty(), "{}", fails.join("\n"));
    assert_eq!(abstained[0], 0, "QPSK is measured through every channel");
}

/// A noise lead-in (500 and 2000 symbols, 25 dB under the burst) before a QPSK burst through
/// a 3-path channel, equalizer off: the AFC measures the burst, not the lead-in with a few
/// burst symbols at its end (before: −97.9 / −74.6 Hz through [1, 0.5∠1.2, 0.3∠−2.5],
/// +54.3 Hz through [1, 0.55∠−2.0, 0.25∠0.8] with 500 symbols).
#[test]
fn afc_after_a_noise_lead_in_measures_the_burst() {
    let chans = [
        vec![(0, cpx(1.0, 0.0)), (1, cpx(0.5, 1.2)), (2, cpx(0.3, -2.5))],
        vec![
            (0, cpx(1.0, 0.0)),
            (1, cpx(0.55, -2.0)),
            (2, cpx(0.25, 0.8)),
        ],
    ];
    let mut fails = Vec::new();
    for (k, ch) in chans.iter().enumerate() {
        for lead in [500usize, 2000] {
            let r = record(G::Qpsk, Pulse::rrc(0.35), true, 8000, ch, None, 12);
            let Samples::Complex(xb) = &r.sig.samples else {
                unreachable!()
            };
            let p0 = xb.iter().map(|v| f64::from(v.norm_sqr())).sum::<f64>() / xb.len() as f64;
            let mut v = vec![Complex32::new(0.0, 0.0); lead * SPS];
            v.extend_from_slice(xb);
            let Samples::Complex(nz) =
                sa_gen::white_noise(v.len(), (p0 * 10f64.powf(-2.5)).sqrt(), true, 99)
            else {
                unreachable!()
            };
            for (x, n) in v.iter_mut().zip(nz.iter()) {
                *x += *n;
            }
            let s = Signal::new(Samples::Complex(v.into()), SR, "lead-in");
            let d = demod(&s, &params(ConstellationKind::Psk, 4, FC_IQ, Some(0.35)));
            let a = d.stats.afc_offset_hz;
            println!("channel {k}, lead {lead}: AFC {a:?}");
            if !a.is_some_and(|a| a.abs() < 1.0) {
                fails.push(format!("channel {k}, lead {lead}: AFC {a:?}"));
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

fn qpsk_offset(df: f64, symbols: usize) -> Signal {
    let r = record(
        G::Qpsk,
        Pulse::rrc(0.35),
        true,
        symbols,
        &Vec::new(),
        Some(20.0),
        7,
    );
    let Samples::Complex(x) = &r.sig.samples else {
        unreachable!()
    };
    let v: Vec<Complex32> = x
        .iter()
        .enumerate()
        .map(|(i, z)| {
            z * Complex32::from_polar(1.0, (std::f64::consts::TAU * df * i as f64 / SR) as f32)
        })
        .collect();
    Signal::new(Samples::Complex(v.into()), SR, "off")
}

fn max_dev(r: &DemodResult, fc: f64) -> f64 {
    r.track
        .iter()
        .map(|t| (t.carrier_hz - fc).abs())
        .fold(0.0, f64::max)
}

/// The carrier range: with the default (0 = auto, 0.9·Br/4 = 225 Hz for QPSK at 1000 Bd) an 80 Hz error
/// is measured by the AFC and tracked; with a range of 30 Hz the AFC's 80 Hz is not taken
/// and the PLL never leaves ±30 Hz of the entered carrier.
#[test]
fn carrier_range_bounds_the_afc_and_the_pll() {
    let s = qpsk_offset(80.0, 6000);
    let mut p = params(ConstellationKind::Psk, 4, FC_IQ, Some(0.35));
    p.pll = PllSpeed::Fast;
    assert!((p.carrier_range_hz() - 0.225 * BR).abs() < 1e-9);
    let r = demod(&s, &p);
    let a = r.stats.afc_offset_hz.expect("measured");
    assert!((a - 80.0).abs() < 1.0, "{a}");
    assert!((r.stats.final_carrier_hz - FC_IQ - 80.0).abs() < 1.0);
    assert!(r.stats.carrier_locked);
    p.carrier_range = 30.0;
    let r = demod(&s, &p);
    assert_eq!(r.stats.afc_offset_hz, None, "beyond the range: not taken");
    let dev = max_dev(&r, FC_IQ);
    assert!(dev <= 30.0 + 1e-6, "{dev}");
    assert!(!r.stats.carrier_locked);
    // An invalid range is an error.
    p.carrier_range = -1.0;
    assert!(p.check(&s).is_err());
}

/// An unlocked loop does not random-walk away from the entered carrier. On pure noise (no
/// signal, AFC on, 20 000 symbols) the tracked carrier stays within the carrier range (the
/// loop never locked, so it is not pulled back: that would fight an acquisition). After a
/// QPSK burst it locked on (4000 symbols, 20 dB), a long stretch of noise (16 000 symbols)
/// leaks it back towards the AFC's carrier: Medium and Fast end within 20 Hz.
#[test]
fn unlocked_loop_stays_near_the_entered_carrier() {
    let Samples::Complex(nz) = sa_gen::white_noise(20_000 * SPS, 0.1, true, 5) else {
        unreachable!()
    };
    let noise = Signal::new(Samples::Complex(nz.clone()), SR, "noise");
    let b = qpsk_offset(0.0, 4000);
    let Samples::Complex(xb) = &b.samples else {
        unreachable!()
    };
    let mut v: Vec<Complex32> = xb.to_vec();
    v.extend_from_slice(&nz[..16_000 * SPS]);
    let gap = Signal::new(Samples::Complex(v.into()), SR, "burst then noise");
    for pll in [PllSpeed::Medium, PllSpeed::Fast, PllSpeed::Hard] {
        let mut p = params(ConstellationKind::Psk, 4, FC_IQ, Some(0.35));
        p.pll = pll;
        for (what, s) in [("noise", &noise), ("burst + noise", &gap)] {
            let r = demod(s, &p);
            let dev = max_dev(&r, FC_IQ);
            let fin = (r.stats.final_carrier_hz - FC_IQ).abs();
            println!(
                "{} {what}: AFC {:?}, max dev {dev:.1} Hz, final {fin:.1} Hz",
                pll.name(),
                r.stats.afc_offset_hz
            );
            assert!(dev <= p.carrier_range_hz() + 1e-6, "{}: {dev}", pll.name());
            if what != "noise" && pll != PllSpeed::Hard {
                assert!(fin < 20.0, "{} {what}: {fin}", pll.name());
            }
        }
    }
}

/// PLL Hard (SA's widest loop) follows a fast frequency change that Fast loses: QPSK, 1000
/// Bd, 25 dB, the carrier swinging ±40 Hz at 3 Hz (a peak rate of 754 Hz/s). A type-2
/// loop's phase error to a frequency rate ḟ is `2π·ḟ/(Br²·k_i)`: Fast (k_i 0.0054) ≈ 0.88 rad,
/// beyond QPSK's decision boundary (π/4), so it slips; Hard (k_i 0.074) ≈ 0.06 rad.
///
/// A linear ramp cannot show it within one record: the matched filter stays at the entered
/// carrier, so the total drift must stay within a fraction of Br, while the rate at which
/// Fast slips (≈ 7e-4·Br² Hz/s, 690 Hz/s at 1000 Bd, 2 Hz/s at 50 Bd) moves the carrier by
/// about 2·Br over the ≈ 3000 symbols a measurement needs.
#[test]
fn hard_tracks_a_fast_frequency_swing_that_fast_loses() {
    let r = record(
        G::Qpsk,
        Pulse::rrc(0.35),
        true,
        8000,
        &Vec::new(),
        Some(25.0),
        21,
    );
    let Samples::Complex(x) = &r.sig.samples else {
        unreachable!()
    };
    let (a, fm) = (40.0, 3.0);
    let tau = std::f64::consts::TAU;
    // φ(t) = 2π∫ a·sin(2π·fm·t) dt = −(a/fm)·cos(2π·fm·t) (+ a/fm: starts at 0 Hz, 0 rad).
    let v: Vec<Complex32> = x
        .iter()
        .enumerate()
        .map(|(i, z)| {
            let t = i as f64 / SR;
            let ph = a / fm * (1.0 - (tau * fm * t).cos());
            z * Complex32::from_polar(1.0, ph as f32)
        })
        .collect();
    let s = Signal::new(Samples::Complex(v.into()), SR, "swing");
    let run = |pll: PllSpeed| {
        let mut p = params(ConstellationKind::Psk, 4, FC_IQ, Some(0.35));
        p.pll = pll;
        let d = demod(&s, &p);
        let m = mer_last_half(&d);
        println!(
            "{}: MER (2nd half) {m:.1} dB, locked {}, AFC {:?}",
            pll.name(),
            d.stats.carrier_locked,
            d.stats.afc_offset_hz
        );
        (m, d.stats.carrier_locked)
    };
    let (hard, hard_locked) = run(PllSpeed::Hard);
    let (fast, _) = run(PllSpeed::Fast);
    assert!(hard_locked && hard > 15.0, "Hard MER {hard:.1}");
    assert!(fast < hard - 6.0, "Fast {fast:.1} vs Hard {hard:.1}");
}

/// Decision-directed MER of the second half of the stored symbols.
fn mer_last_half(r: &DemodResult) -> f64 {
    let n = r.symbols.len();
    let (mut e, mut p) = (0.0f64, 0.0f64);
    for s in &r.symbols[n / 2..] {
        let d = r.constellation.point(r.constellation.decide(s.z));
        e += f64::from((s.z - d).norm_sqr());
        p += f64::from(d.norm_sqr());
    }
    10.0 * (p / e).log10()
}

/// On a clean, steady signal Hard passes more noise into the phase than Medium: a lower MER
/// (QPSK 1000 Bd, 15 dB, no drift).
#[test]
fn hard_has_more_phase_jitter_than_medium() {
    let r = record(
        G::Qpsk,
        Pulse::rrc(0.35),
        true,
        8000,
        &Vec::new(),
        Some(15.0),
        3,
    );
    let mer = |pll: PllSpeed| {
        let mut p = params(ConstellationKind::Psk, 4, FC_IQ, Some(0.35));
        p.pll = pll;
        let d = demod(&r.sig, &p);
        assert!(d.stats.carrier_locked, "{}", pll.name());
        mer_last_half(&d)
    };
    let (m, h) = (mer(PllSpeed::Medium), mer(PllSpeed::Hard));
    println!("Medium {m:.2} dB, Hard {h:.2} dB");
    assert!(h < m - 0.5, "Medium {m:.2}, Hard {h:.2}");
}

/// `Hard` parses (CLI `--pll hard`, screenshot `pll=hard`), has SA's ratio to Fast and
/// round-trips through serde (sessions); parameters without `carrier_range` (older sessions)
/// load with 0 (auto).
#[test]
fn hard_and_the_carrier_range_round_trip() {
    assert_eq!(PllSpeed::parse("hard"), Some(PllSpeed::Hard));
    assert_eq!(PllSpeed::parse("Quick"), Some(PllSpeed::Fast));
    assert_eq!(PllSpeed::Hard.name(), "Hard");
    assert!((PllSpeed::Hard.carrier_bn() / PllSpeed::Fast.carrier_bn() - 4.0).abs() < 1e-12);
    assert_eq!(PllSpeed::ALL.len(), 4);
    let p = DemodParams {
        pll: PllSpeed::Hard,
        carrier_range: 25.0,
        ..DemodParams::default()
    };
    let j = serde_json::to_value(p).unwrap();
    assert_eq!(j["pll"], "hard");
    let back: DemodParams = serde_json::from_value(j.clone()).unwrap();
    assert_eq!(back, p);
    let mut old = j;
    old.as_object_mut().unwrap().remove("carrier_range");
    let back: DemodParams = serde_json::from_value(old).unwrap();
    assert_eq!(back.carrier_range, 0.0);
    assert_eq!(
        back.carrier_range_hz(),
        sa_analysis::phaseplane::auto_carrier_range(back.kind, back.n_ary) * back.br
    );
}
