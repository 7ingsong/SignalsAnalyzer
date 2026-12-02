//! OFDM fixes from the SA article corpus validation (sa_articles/RESULTS.md):
//! * SA's formation model B (continuous carriers through the CP, help item174/item241/item284)
//!   is detected, and its constellations are shown in model B;
//! * Find CT on a short fragment that starts with a tone preamble (CIS-112, item222) finds the
//!   triangle in the later windows of the fragment.

use std::f64::consts::{PI, TAU};

use sa_analysis::ofdm::channels::{ChannelParams, FormationModel, analyze_channels};
use sa_analysis::ofdm::{self, CtParams};
use sa_core::{Selection, Signal};
use sa_dsp::no_progress;
use sa_gen::Rng;

const SR: f64 = 8000.0;
/// MIL-39-like lengths at Fd = SR: LU 128, LG 34 (K = 17/64).
const LU: usize = 128;
const LG: usize = 34;
const FIRST: usize = 10;
const CHANNELS: usize = 39;

/// QPSK OFDM, `symbols` symbols. `continuous`: model B (every carrier's phase runs on through
/// the CP and the symbol boundaries), else model A (each symbol an IFFT with CP).
fn ofdm_signal(symbols: usize, continuous: bool, seed: u64) -> Vec<f64> {
    let ls = LU + LG;
    let mut rng = Rng::new(seed);
    let mut x = vec![0.0f64; symbols * ls];
    for k in 0..symbols {
        let d: Vec<f64> = (0..CHANNELS)
            .map(|_| (2.0 * (rng.next_u64() % 4) as f64 + 1.0) * PI / 4.0)
            .collect();
        for n in 0..ls {
            let i = k * ls + n;
            let mut v = 0.0;
            for (c, ph) in d.iter().enumerate() {
                let f = (FIRST + c) as f64 / LU as f64;
                // Model A: phase reference at the start of the useful part of each symbol.
                let t = if continuous {
                    i as f64
                } else {
                    n as f64 - LG as f64
                };
                v += (TAU * f * t + ph).cos();
            }
            x[i] = 0.05 * v;
        }
    }
    x
}

fn with_noise(x: &[f64], snr_db: f64, seed: u64) -> Vec<f32> {
    let p = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let rms = (p / 10f64.powf(snr_db / 10.0)).sqrt();
    let mut r = Rng::new(seed);
    x.iter().map(|v| (v + rms * r.gaussian()) as f32).collect()
}

fn formation(continuous: bool) -> FormationModel {
    let x = with_noise(&ofdm_signal(400, continuous, 3), 25.0, 4);
    let s = Signal::new(x.into(), SR, "t");
    let pr = ofdm::prepare(&s, &Selection::default(), &no_progress).unwrap();
    let c = ChannelParams::new(LU, LG, (LU + LG) as f64, LG as f64);
    let a = analyze_channels(&pr.z, SR, true, &c, &no_progress).unwrap();
    assert_eq!(a.channel_bins.len(), CHANNELS);
    a.formation
}

#[test]
fn formation_model_a_and_b() {
    assert_eq!(formation(false), FormationModel::A);
    assert_eq!(formation(true), FormationModel::B);
}

/// Model B: in model B the relative constellations of all channels have the same
/// orientation (observed in model A they turn by 2π·K per channel).
#[test]
fn model_b_relative_constellations_keep_their_orientation() {
    let x = with_noise(&ofdm_signal(400, true, 5), 25.0, 6);
    let s = Signal::new(x.into(), SR, "t");
    let pr = ofdm::prepare(&s, &Selection::default(), &no_progress).unwrap();
    let c = ChannelParams::new(LU, LG, (LU + LG) as f64, LG as f64);
    let a = analyze_channels(&pr.z, SR, true, &c, &no_progress).unwrap();
    assert_eq!(a.formation, FormationModel::B);
    // 4th-power orientation of the relative constellation per channel.
    let orient = |b: i64| {
        let pts = a.constellation(b, true, 1, 0, None);
        let m: sa_core::Complex32 = pts
            .iter()
            .map(|p| {
                let u = p / p.norm().max(1e-12);
                u * u * u * u
            })
            .sum();
        f64::from(m.arg())
    };
    let o0 = orient(20);
    for b in [15, 25, 30, 40] {
        let d = (orient(b) - o0 + PI).rem_euclid(TAU) - PI;
        assert!(d.abs() < 0.3, "bin {b}: {d}");
    }
}

/// CIS-112 (item222): the fragment starts with a strong two-tone preamble; 20 symbols from
/// its start hold no triangle, the later windows of the fragment do.
#[test]
fn find_ct_skips_a_tone_preamble_at_the_start() {
    let pre = (1.2 * SR) as usize;
    let body = ofdm_signal(140, false, 7);
    let mut x = vec![0.0f64; pre];
    for (i, v) in x.iter_mut().enumerate() {
        let t = i as f64 / SR;
        *v = 0.6 * ((TAU * 900.0 * t).sin() + (TAU * 1900.0 * t).sin());
    }
    x.extend(body);
    let s = Signal::new(with_noise(&x, 15.0, 8).into(), SR, "t");
    let pr = ofdm::prepare(&s, &Selection::default(), &no_progress).unwrap();
    let p = CtParams {
        symbols: 20,
        ..CtParams::default()
    };
    let r = ofdm::find_ct(&pr.z, SR, &p, &no_progress).unwrap();
    let c = r.candidates[0];
    assert_eq!((c.lu, c.lg), (LU, LG), "{:?}", &r.candidates[..3]);
    assert!(
        r.warnings
            .iter()
            .any(|w| w.contains("no reliable triangle")),
        "{:?}",
        r.warnings
    );
    // From inside the OFDM the first window is reliable: no extra windows, no warning.
    let q = CtParams {
        start: pre + 500,
        ..p
    };
    let r = ofdm::find_ct(&pr.z, SR, &q, &no_progress).unwrap();
    assert_eq!((r.candidates[0].lu, r.candidates[0].lg), (LU, LG));
    assert!(
        !r.warnings
            .iter()
            .any(|w| w.contains("no reliable triangle"))
    );
}
