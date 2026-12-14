//! Shared helpers of `m6t2_rotation_review.rs` and `slow_m6t2_rotation_sweep.rs` (see there).
#![allow(dead_code)]

use sa_analysis::ofdm::channels::ChannelMod;
use sa_analysis::ofdm::{self, ChannelAnalysis, CtParams, OfdmAdpParams, Prepared};
use sa_core::{Samples, Selection, Signal};
use sa_dsp::no_progress;
use sa_gen::{OfdmModulation, OfdmParams, add_awgn};

pub const SHIFT: f64 = 37.5;
pub const DISAGREE: &str = "the fixed pilot and the pilot track differ by";

pub fn burst(secs: f64, offset: f64, seed: u64) -> OfdmParams {
    let mut p = OfdmParams::hf_modem_like(9600.0).with_duration(secs);
    p.echoes = vec![(1.5e-3, 0.35, 0.35)];
    p.offset_hz = offset;
    p.seed = seed;
    p.amp = 0.2;
    p
}

pub fn prep_samples(x: Samples, sr: f64) -> Prepared {
    let s = Signal::new(x, sr, "burst");
    ofdm::prepare(&s, &Selection::default(), &no_progress).unwrap()
}

pub struct Run {
    pub adp: ofdm::OfdmAdpResult,
    pub ch: ChannelAnalysis,
}

/// Find CT → ADP → Channels, as the app / `sa ofdm channels` without --lu/--lg.
pub fn run(pr: &Prepared) -> Run {
    let r = ofdm::find_ct(&pr.z, pr.sr, &CtParams::default(), &no_progress).unwrap();
    let ct = r.candidates[0];
    let mut p = OfdmAdpParams::new(ct.lu, ct.lg);
    p.ls = Some(ct.ls_frac);
    p.band = pr.band;
    let adp = ofdm::ofdm_adp(&pr.z, pr.sr, pr.real, &p, &no_progress).unwrap();
    let cp = ofdm::ChannelParams::from_adp(&adp, pr.band);
    let ch = ofdm::analyze_channels(&pr.z, pr.sr, pr.real, &cp, &no_progress).unwrap();
    Run { adp, ch }
}

pub fn wrap(x: f64, p: f64) -> f64 {
    (x + p / 2.0).rem_euclid(p) - p / 2.0
}

/// Runs every case, collecting the failures; panics with all of them at the end.
pub fn all_cases<T>(cases: impl IntoIterator<Item = T>, f: impl Fn(&T)) {
    let mut fails = Vec::new();
    for c in cases {
        if let Err(e) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(&c))) {
            let msg = e
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_default();
            fails.push(msg);
        }
    }
    assert!(
        fails.is_empty(),
        "{} failing case(s):\n{}",
        fails.len(),
        fails.join("\n")
    );
}

/// Scattered pilots only, wander ±`w` Hz (period 10 s), `modulation` data: the dominant
/// modulation is `want`, the offset (modulo the channel spacing) within its uncertainty.
pub fn scattered_only_case(
    off: f64,
    w: f64,
    modulation: OfdmModulation,
    want: ChannelMod,
    seed: u64,
    snr: f64,
) {
    let mut p = burst(20.0, off, seed);
    p.pilots.clear();
    p.modulation = modulation;
    p.wander = (w, 10.0);
    let x = add_awgn(&sa_gen::ofdm(&p), snr, seed + 900);
    let r = run(&prep_samples(x, 9600.0));
    let tag = format!("offset {off}, wander ±{w}, {modulation:?}, seed {seed}, {snr} dB");
    assert_eq!(
        r.ch.dominant_modulation(),
        Some(want),
        "{tag}: {:?}",
        r.ch.modulation
            .iter()
            .take(4)
            .map(|m| (m.bin, m.modulation, m.tracked))
            .collect::<Vec<_>>()
    );
    let e = wrap(r.adp.offset_hz - off, SHIFT);
    eprintln!(
        "{tag}: offset {:+.4} ± {:.4} ({}), err {e:+.4}",
        r.adp.offset_hz, r.adp.offset_unc_hz, r.adp.offset_method
    );
    assert!(
        e.abs() <= r.adp.offset_unc_hz.max(0.01) && e.abs() < 0.1,
        "{tag}: offset {:+.4} ± {:.4} ({}), err {e:+.4}",
        r.adp.offset_hz,
        r.adp.offset_unc_hz,
        r.adp.offset_method
    );
}

/// `p` with its fixed pilot multiplied by `g(t)` (B + g·(A − B), A the burst, B the same
/// burst without the pilot, the data at the same scale).
pub fn faded_pilot(p: &OfdmParams, g: impl Fn(f64) -> f64) -> Samples {
    let a = sa_gen::ofdm(p);
    let mut q = p.clone();
    q.pilot_boost = 0.0;
    q.amp = p.amp * (72.0f64 / 73.0).sqrt();
    let b = sa_gen::ofdm(&q);
    let (Samples::Real(a), Samples::Real(b)) = (a, b) else {
        panic!("real expected")
    };
    let sr = p.sample_rate;
    a.iter()
        .zip(b.iter())
        .enumerate()
        .map(|(i, (&a, &b))| b + (g(i as f64 / sr) as f32) * (a - b))
        .collect::<Vec<f32>>()
        .into()
}

/// A fading fixed pilot (−16 dB at the bottom, period 6 s) turning by `rot` Hz on its own:
/// the disagreement warning (when the fine stage is used), the offset within its
/// uncertainty of the truth and of the pilot's value, and the true offset kept.
pub fn fading_pilot_case(off: f64, rot: f64, seed: u64, snr: f64) {
    let mut p = burst(20.0, off, seed);
    p.pilot_rotation = std::f64::consts::TAU * rot / 30.0;
    let x = faded_pilot(&p, |t| {
        0.16 + 0.84 * 0.5 * (1.0 + (std::f64::consts::TAU * t / 6.0).cos())
    });
    let r = run(&prep_samples(add_awgn(&x, snr, seed + 700), 9600.0));
    let a = &r.adp;
    let m = ((off - a.offset_hz) / SHIFT).round();
    let truth = off - m * SHIFT;
    let tag = format!("fading pilot {off} rot {rot} seed {seed} {snr} dB");
    eprintln!(
        "{tag}: {:+.4} ± {:.4} ({}), warnings {:?}",
        a.offset_hz, a.offset_unc_hz, a.offset_method, a.warnings
    );
    if a.offset_method == "CP" {
        assert!(
            (a.offset_hz - truth).abs() <= a.offset_unc_hz,
            "{tag}: CP {:+.4} ± {:.4} vs {truth}",
            a.offset_hz,
            a.offset_unc_hz
        );
        return;
    }
    assert!(
        a.warnings.iter().any(|w| w.contains(DISAGREE)),
        "{tag}: no warning {:?}",
        a.warnings
    );
    // The truth strictly; the pilot's own (true) value within 0.01 Hz (the disagreement
    // floor): the widening |d| + min(u_o, u_f) covers the pilot's *estimate*, whose own error
    // under the fade is a few mHz (measured misses of truth + rot: up to 0.007 Hz).
    for (want, slack) in [(truth, 0.0), (truth + rot, 0.01)] {
        assert!(
            (a.offset_hz - want).abs() <= a.offset_unc_hz + slack,
            "{tag}: {:+.4} ± {:.4} does not cover {want} ({})",
            a.offset_hz,
            a.offset_unc_hz,
            a.offset_method
        );
    }
    assert!(
        (a.offset_hz - truth).abs() < 0.05,
        "{tag}: kept the pilot, {:+.4} ({})",
        a.offset_hz,
        a.offset_method
    );
}

/// A steady burst (fixed + scattered pilots, no drift): no disagreement warning; the
/// offset within its uncertainty and 0.05 Hz.
pub fn steady_case(off: f64, seed: u64, snr: f64) {
    let p = burst(16.0, off, seed);
    let x = add_awgn(&sa_gen::ofdm(&p), snr, seed + 800);
    let r = run(&prep_samples(x, 9600.0));
    let a = &r.adp;
    let tag = format!("steady {off} seed {seed} {snr} dB");
    let e = wrap(a.offset_hz - off, SHIFT);
    eprintln!(
        "{tag}: {:+.4} ± {:.4} ({}), err {e:+.4}, Br err {:.2e}",
        a.offset_hz,
        a.offset_unc_hz,
        a.offset_method,
        (a.br - 30.0) / 30.0
    );
    assert!(
        !a.warnings.iter().any(|w| w.contains(DISAGREE)),
        "{tag}: unwarranted {:?}",
        a.warnings
    );
    assert!(
        e.abs() <= a.offset_unc_hz.max(0.01) && e.abs() < 0.05,
        "{tag}: {:+.4} ± {:.4} ({}), err {e:+.4}",
        a.offset_hz,
        a.offset_unc_hz,
        a.offset_method
    );
}
