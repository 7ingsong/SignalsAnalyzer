//! GitHub #27 on a synthetic STANAG-4285-like signal: 8-PSK, 2400 Bd (3.33 samples per
//! symbol), carrier 1800 Hz, 8 kHz real, frames of 256 symbols with a fixed 80-symbol preamble
//! and three fixed 16-symbol probes (the repeated known symbols put lines spaced Br/256 into
//! X^8, the comb that made the AFC take +184 Hz on a real recording), through an HF two-path
//! channel (echo 1 ms, slowly fading and rotating) at 25 dB. The PLL must stay near the
//! entered carrier with every speed, with and without the adaptive equalizer.
//!
//! Before #27 the AFC took a frame line (+5.9 Hz) and Fast ran 102 Hz away (47.6 Hz with the
//! equalizer). Now the AFC abstains; during Fast's acquisition window (full pull-in width,
//! 16 384 symbols) its carrier wanders up to 165 Hz without the equalizer (within the carrier
//! range), then it is held within 6 Hz; Hard (100 Hz) within 9 Hz after the acquisition, 80 Hz
//! before (it reached 546 Hz before its loop was capped). With an entered carrier range the
//! carrier stays within about half the range (plus the loop's jitter) from the first symbol.

use sa_analysis::phaseplane::{
    self, ConstellationKind, DemodParams, DemodResult, PLL_ACQ_WINDOW, PLL_CAP_BLEND, PllSpeed,
};
use sa_core::{Complex32, Samples, Selection, Signal};
use sa_gen::{Constellation as G, Pulse};

const SR: f64 = 8000.0;
const BR: f64 = 2400.0;
const FC: f64 = 1800.0;
const SECONDS: f64 = 12.0;

/// xorshift (deterministic).
fn rng(seed: u64) -> impl FnMut() -> u64 {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    }
}

/// Frame-structured 8-PSK points: per 256 symbols a fixed 80-symbol preamble, then four
/// blocks of 32 random data symbols separated by three fixed 16-symbol probes.
fn frame_symbols(n: usize) -> Vec<(f64, f64)> {
    let mut known = rng(4285);
    let pre: Vec<u32> = (0..80).map(|_| (known() % 8) as u32).collect();
    let probe: Vec<u32> = (0..16).map(|_| (known() % 8) as u32).collect();
    let mut data = rng(77);
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        out.extend(pre.iter().map(|&i| G::Psk8.point(i)));
        for b in 0..4 {
            out.extend((0..32).map(|_| G::Psk8.point((data() % 8) as u32)));
            if b < 3 {
                out.extend(probe.iter().map(|&i| G::Psk8.point(i)));
            }
        }
    }
    out.truncate(n);
    out
}

/// The record: direct path plus a 1 ms echo whose gain fades (0.25…0.55) and rotates (0.2 Hz
/// Doppler), then the real part (a real 8 kHz recording), 25 dB.
fn stanag_like() -> Signal {
    let len = (SECONDS * SR) as usize;
    let p = sa_gen::ShapedParams {
        constellation: G::Psk8,
        pulse: Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: FC,
        baud: BR,
        len,
        amp: 0.3,
        complex: true,
        seed: 1,
    };
    let symbols = Some(frame_symbols(sa_gen::shaped_symbol_count(&p)));
    let path = |d: f64| {
        let e = sa_gen::ShapedExtra {
            symbols: symbols.clone(),
            channel: vec![(d, (1.0, 0.0))],
            ..Default::default()
        };
        let Samples::Complex(x) = sa_gen::shaped_with(&p, &e) else {
            unreachable!()
        };
        x
    };
    let (direct, echo) = (path(0.0), path(0.001 * BR));
    let tau = std::f64::consts::TAU;
    let y: Vec<f32> = direct
        .iter()
        .zip(echo.iter())
        .enumerate()
        .map(|(i, (a, b))| {
            let t = i as f64 / SR;
            let g = (0.4 + 0.15 * (tau * 0.07 * t).sin()) as f32;
            let g = Complex32::from_polar(g, (tau * 0.2 * t + 1.0) as f32);
            (a + g * b).re
        })
        .collect();
    let y = sa_gen::add_awgn(&Samples::Real(y.into()), 25.0, 9);
    Signal::new(y, SR, "stanag-like")
}

fn demod(s: &Signal, pll: PllSpeed, eq: bool) -> DemodResult {
    demod_in(s, pll, eq, 0.0)
}

/// [`demod`] with a carrier range (`range` Hz; 0 = auto).
fn demod_in(s: &Signal, pll: PllSpeed, eq: bool, range: f64) -> DemodResult {
    let mut p = DemodParams {
        carrier: FC,
        br: BR,
        n_ary: 8,
        kind: ConstellationKind::Psk,
        rrc: Some(0.35),
        pll,
        carrier_range: range,
        ..DemodParams::default()
    };
    p.eq.enabled = eq;
    phaseplane::demodulate(s, &Selection::default(), &p, &sa_dsp::no_progress).expect("demod")
}

fn max_dev(r: &DemodResult, skip: usize) -> f64 {
    r.track
        .iter()
        .filter(|t| t.symbol >= skip)
        .map(|t| (t.carrier_hz - FC).abs())
        .fold(0.0, f64::max)
}

/// Allowed largest carrier deviation after the acquisition: the loop's frequency jitter grows
/// with its bandwidth (at 2400 Bd Fast is a 50 Hz loop, Hard 100 Hz). Hard's bound is far
/// inside the first 8-PSK false-lock point Br/8 = 300 Hz.
fn allowed_dev(pll: PllSpeed) -> f64 {
    match pll {
        PllSpeed::Slow | PllSpeed::Medium => 5.0,
        PllSpeed::Fast => 15.0,
        PllSpeed::Hard => 25.0,
    }
}

/// Every speed, with and without the equalizer: the AFC measures the carrier within 3 Hz or
/// abstains, the tracked carrier stays within [`allowed_dev`], and with the equalizer every
/// speed gives clean clusters (MER ≥ 10 dB; Hard 10.9 dB).
#[test]
fn stanag_like_carrier_stays_near_the_entered_one() {
    let s = stanag_like();
    let mut fails = Vec::new();
    for pll in PllSpeed::ALL {
        for eq in [false, true] {
            let r = demod(&s, pll, eq);
            let st = &r.stats;
            // After the acquisition window of Fast / Hard (and its blend to the Hz cap);
            // during it the carrier only stays within the carrier range.
            let dev = max_dev(&r, PLL_ACQ_WINDOW + PLL_CAP_BLEND);
            let dev_all = max_dev(&r, 0);
            let tag = format!("{} eq {eq}", pll.name());
            println!(
                "{tag}: AFC {:?}, final {:.2}, max dev {dev:.2} Hz (all {dev_all:.2}), MER {:.2} \
                 dB, locked {}",
                st.afc_offset_hz, st.final_carrier_hz, st.mer_db, st.carrier_locked
            );
            if dev_all > 0.1125 * BR * 1.002 {
                fails.push(format!("{tag}: beyond the carrier range ({dev_all:.2} Hz)"));
            }
            if st.afc_offset_hz.is_some_and(|a| a.abs() > 3.0) {
                fails.push(format!("{tag}: AFC {:?}", st.afc_offset_hz));
            }
            if dev > allowed_dev(pll) {
                fails.push(format!("{tag}: carrier dev {dev:.2} Hz"));
            }
            if eq && st.mer_db < 10.0 {
                fails.push(format!("{tag}: MER {:.2} dB", st.mer_db));
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// An entered carrier range (the carrier is known): Fast and Hard skip the wide acquisition
/// and run their capped loops from the first symbol; unlocked (AFC on) they leak back towards
/// the entered carrier without waiting for a lock once they are more than half the range off,
/// so the carrier stays within the range over the whole record, not only after the
/// acquisition window. Bounds (whole record): `(speed, equalizer, range, bound)`. Measured:
/// with the equalizer Fast 3.2 Hz, Hard 20.5 Hz (auto range: 10.5 / 20.5 Hz); without it
/// (never locked) the walk is free within half the range: Fast 11.0 / 22.3 Hz at 20 / 60 Hz,
/// Hard 31.1 Hz at 60 Hz (auto range: 165 / 80 Hz; with the leak from the first symbol at any
/// distance 7.4 / 28.3 Hz at 60 Hz, but that stopped a pull-in inside the range, see
/// `pp27_pull_in.rs`). Known limit: Hard (100 Hz loop) without the equalizer at range 20 Hz
/// walks onto the range edge (20.0 Hz, held by the clamp only), so it has no row here.
#[test]
fn stanag_like_with_an_entered_range_is_tight_from_the_start() {
    let s = stanag_like();
    let mut fails = Vec::new();
    for (pll, eq, range, bound) in [
        (PllSpeed::Fast, false, 20.0, 12.0),
        (PllSpeed::Fast, false, 60.0, 25.0),
        (PllSpeed::Fast, true, 60.0, 10.0),
        (PllSpeed::Hard, false, 60.0, 35.0),
        (PllSpeed::Hard, true, 60.0, 30.0),
    ] {
        {
            let r = demod_in(&s, pll, eq, range);
            let st = &r.stats;
            let dev_all = max_dev(&r, 0);
            let tag = format!("{} eq {eq} range {range}", pll.name());
            println!(
                "{tag}: AFC {:?}, final {:.2}, max dev {dev_all:.2} Hz, MER {:.2} dB, locked {}",
                st.afc_offset_hz, st.final_carrier_hz, st.mer_db, st.carrier_locked
            );
            if dev_all > bound {
                fails.push(format!("{tag}: carrier dev {dev_all:.2} Hz"));
            }
            if eq && st.mer_db < 10.0 {
                fails.push(format!("{tag}: MER {:.2} dB", st.mer_db));
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}
