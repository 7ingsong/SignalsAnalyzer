//! Shared helpers of the B-2 ADP tester suites (`b2t_adp_tester.rs`, `slow_b2_adp.rs`):
//! generators with known ground truth and checks of the result's invariants.
#![allow(dead_code)]

use sa_analysis::measure::{AdpParams, AdpResult, BrCandidate, LineKind, adp};
use sa_core::{Complex32, Samples, Selection, Signal};
use sa_dsp::no_progress;

/// Confidence the requirement allows a wrong answer at most (B-2 goal (c)).
pub const WRONG_MAX_CONF: f64 = 0.45;
/// Confidence a clean answer must reach (B-2 goal (c)).
pub const CLEAN_MIN_CONF: f64 = 0.8;
/// Br accuracy target (REQUIREMENTS §14: Br ≤ 0.01 %).
pub const BR_REL_TOL: f64 = 1e-4;

pub fn run_with(x: Samples, sr: f64, band: Option<(f64, f64)>, params: &AdpParams) -> AdpResult {
    let sel = match band {
        Some((lo, hi)) => Selection::default().with_freq(lo, hi),
        None => Selection::default(),
    };
    adp(&Signal::new(x, sr, "x"), &sel, params, &no_progress).unwrap()
}

pub fn run(x: Samples, sr: f64, band: Option<(f64, f64)>) -> AdpResult {
    run_with(x, sr, band, &AdpParams::default())
}

pub fn show(r: &AdpResult) -> String {
    format!(
        "best {:?} conf {:.2} periodicity {:?} activity {:?}\n{}",
        r.best.map(|b| b.br),
        r.confidence,
        r.periodicity.map(|p| (p.br, p.kind)),
        r.activity
            .as_ref()
            .map(|a| (a.duty, a.median_on_s, a.runs, a.contrast_db)),
        r.candidates
            .iter()
            .map(|c| format!(
                "  {:.4} score {:.1} prom {:.1} snr {:?} {:?}{} {:?}",
                c.br,
                c.score_db,
                c.prominence_db,
                c.snr_db.map(|s| (s * 10.0).round() / 10.0),
                c.detector,
                if c.both { "+" } else { "" },
                c.kind
            ))
            .collect::<Vec<_>>()
            .join("\n")
    )
}

pub fn rel_err(a: f64, b: f64) -> f64 {
    ((a - b) / b).abs()
}

pub fn near(a: f64, b: f64, rel: f64) -> bool {
    rel_err(a, b) < rel
}

/// Structural invariants of every result: clocks first and sorted by score, the best is the
/// first clock, `best` and `periodicity` are exclusive, the confidence is 0 without a best,
/// a best is always a clock, all numbers finite.
pub fn check_invariants(r: &AdpResult) {
    let clocks: Vec<&BrCandidate> = r
        .candidates
        .iter()
        .take_while(|c| c.kind == LineKind::Clock)
        .collect();
    assert!(
        r.candidates[clocks.len()..]
            .iter()
            .all(|c| c.kind != LineKind::Clock),
        "clocks first: {}",
        show(r)
    );
    for w in clocks.windows(2) {
        assert!(w[0].score_db >= w[1].score_db, "sorted: {}", show(r));
    }
    let others = &r.candidates[clocks.len()..];
    for w in others.windows(2) {
        assert!(
            w[0].score_db >= w[1].score_db,
            "flagged lines sorted: {}",
            show(r)
        );
    }
    assert!(r.candidates.len() <= 8, "at most 8 candidates: {}", show(r));
    assert!(
        (0.0..=1.0).contains(&r.confidence),
        "confidence range: {}",
        show(r)
    );
    match r.best {
        Some(b) => {
            assert_eq!(b.kind, LineKind::Clock, "{}", show(r));
            assert_eq!(Some(&b), r.candidates.first(), "{}", show(r));
            assert!(r.periodicity.is_none(), "{}", show(r));
        }
        None => assert_eq!(r.confidence, 0.0, "no best, no confidence: {}", show(r)),
    }
    for c in r.candidates.iter().chain(r.periodicity.iter()) {
        assert!(c.br.is_finite() && c.br > 0.0, "{}", show(r));
        assert!(c.score_db.is_finite(), "{}", show(r));
        assert!(c.prominence_db.is_finite(), "{}", show(r));
        assert!(c.snr_db.is_none_or(f64::is_finite), "{}", show(r));
        assert!(
            c.uncertainty.is_none_or(|u| u.is_finite() && u >= 0.0),
            "{}",
            show(r)
        );
    }
    if let Some(a) = &r.activity {
        assert!(a.duty > 0.0 && a.duty < 1.0, "{}", show(r));
        assert!(a.median_on_s > 0.0 && a.runs >= 1, "{}", show(r));
    }
}

/// B-2 (c): a result that is not the truth must carry at most [`WRONG_MAX_CONF`]. `truth`
/// accepts the true Br only (relative `tol`).
pub fn wrong_is_unconfident(r: &AdpResult, br: f64, tol: f64) -> bool {
    match r.best {
        Some(b) if !near(b.br, br, tol) => r.confidence <= WRONG_MAX_CONF,
        _ => true,
    }
}

/// Modulations of the golden sweeps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mod {
    Bpsk,
    Qpsk,
    Psk8,
    Msk,
    /// FSK-2 with modulation index 0.7 (shift 0.7·Br: no tone lines).
    Fsk,
}

impl Mod {
    pub const ALL: [Mod; 5] = [Mod::Bpsk, Mod::Qpsk, Mod::Psk8, Mod::Msk, Mod::Fsk];

    /// Occupied bandwidth (Hz) at `br` (RRC α = 0.35 for PSK).
    pub fn obw(self, br: f64) -> f64 {
        match self {
            Mod::Bpsk | Mod::Qpsk | Mod::Psk8 => 1.35 * br,
            Mod::Msk => 1.5 * br,
            Mod::Fsk => 0.7 * br + 2.0 * br,
        }
    }
}

/// `m` at `br`, carrier `fc`, `secs` long; real or complex.
pub fn gen_mod(m: Mod, sr: f64, fc: f64, br: f64, secs: f64, complex: bool, seed: u64) -> Samples {
    let len = (secs * sr) as usize;
    let shaped = |c| {
        sa_gen::shaped(&sa_gen::ShapedParams {
            constellation: c,
            pulse: sa_gen::Pulse::rrc(0.35),
            sample_rate: sr,
            carrier: fc,
            baud: br,
            len,
            amp: 0.3,
            complex,
            seed,
        })
    };
    match m {
        Mod::Bpsk => shaped(sa_gen::Constellation::Bpsk),
        Mod::Qpsk => shaped(sa_gen::Constellation::Qpsk),
        Mod::Psk8 => shaped(sa_gen::Constellation::Psk8),
        Mod::Msk => sa_gen::msk(&sa_gen::MskParams {
            sample_rate: sr,
            carrier: fc,
            baud: br,
            len,
            amp: 0.3,
            bt: None,
            complex,
            seed,
        }),
        Mod::Fsk => fsk(sr, fc, 0.7 * br, br, secs, complex, seed),
    }
}

pub fn fsk(sr: f64, fc: f64, shift: f64, br: f64, secs: f64, complex: bool, seed: u64) -> Samples {
    sa_gen::fsk(&sa_gen::FskParams {
        sample_rate: sr,
        carrier: fc,
        shift,
        levels: 2,
        baud: br,
        len: (secs * sr) as usize,
        amp: 0.3,
        complex,
        seed,
    })
}

/// White Gaussian noise so that the SNR in `bw` Hz is `snr_db` (the generator's SNR is over
/// the whole band: `sr/2` real, `sr` complex).
pub fn awgn_in_band(x: &Samples, sr: f64, bw: f64, snr_db: f64, seed: u64) -> Samples {
    let full = if matches!(x, Samples::Complex(_)) {
        sr
    } else {
        sr / 2.0
    };
    sa_gen::add_awgn(x, snr_db - 10.0 * (full / bw).log10(), seed)
}

/// `x` multiplied by an on/off gate: on for `on_s` every `period_s`, `ramp_s` ramps.
pub fn gate(x: &Samples, sr: f64, period_s: f64, on_s: f64, ramp_s: f64) -> Samples {
    let w = |i: usize| {
        let t = (i as f64 / sr) % period_s;
        if t >= on_s {
            0.0
        } else if ramp_s <= 0.0 {
            1.0
        } else {
            (t / ramp_s).min((on_s - t) / ramp_s).min(1.0)
        }
    };
    match x {
        Samples::Real(v) => v
            .iter()
            .enumerate()
            .map(|(i, &s)| (f64::from(s) * w(i)) as f32)
            .collect::<Vec<f32>>()
            .into(),
        Samples::Complex(v) => v
            .iter()
            .enumerate()
            .map(|(i, &s)| s * w(i) as f32)
            .collect::<Vec<Complex32>>()
            .into(),
    }
}

/// `x` (real) plus `y` (real).
pub fn add(x: &Samples, y: &Samples) -> Samples {
    let a = x.as_real().unwrap();
    let b = y.as_real().unwrap();
    a.iter()
        .zip(b)
        .map(|(p, q)| p + q)
        .collect::<Vec<f32>>()
        .into()
}

/// `x` (real) multiplied by `1 + Σ dᵢ·cos(2π·kᵢ·f·t)` (AM hum at `f` and harmonics).
pub fn hum_am(x: &Samples, sr: f64, f: f64, depths: &[(f64, f64)]) -> Samples {
    let v = x.as_real().unwrap();
    v.iter()
        .enumerate()
        .map(|(i, &s)| {
            let t = i as f64 / sr;
            let m: f64 = depths
                .iter()
                .map(|&(k, d)| d * (std::f64::consts::TAU * k * f * t).cos())
                .sum();
            (f64::from(s) * (1.0 + m)) as f32
        })
        .collect::<Vec<f32>>()
        .into()
}

/// On-off keying of a tone at `br` Bd, random bits (rectangular, `ramp_s` ramps).
pub fn ook(sr: f64, fc: f64, br: f64, secs: f64, seed: u64) -> Samples {
    let n = (secs * sr) as usize;
    let nsym = (secs * br).ceil() as usize + 1;
    let mut st = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let bits: Vec<bool> = (0..nsym)
        .map(|_| {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            st & 1 == 1
        })
        .collect();
    (0..n)
        .map(|i| {
            let t = i as f64 / sr;
            let k = (t * br) as usize;
            if bits[k] {
                (0.3 * (std::f64::consts::TAU * fc * t).cos()) as f32
            } else {
                0.0
            }
        })
        .collect::<Vec<f32>>()
        .into()
}

/// Band-limited noise: white noise through a band-pass `lo…hi` (FIR, real).
pub fn bandlimited_noise(sr: f64, n: usize, lo: f64, hi: f64, seed: u64) -> Samples {
    let w = sa_gen::white_noise(n, 0.3, false, seed);
    let c = 0.5 * (lo + hi);
    let half = 0.5 * (hi - lo);
    let taps = sa_dsp::fir::lowpass(half / sr, 0.2 * half / sr, 60.0);
    // Shift the low-pass to `c`: h(t)·2cos(2πct).
    let bp: Vec<f64> = taps
        .iter()
        .enumerate()
        .map(|(i, &h)| {
            let k = i as f64 - (taps.len() - 1) as f64 / 2.0;
            2.0 * h * (std::f64::consts::TAU * c / sr * k).cos()
        })
        .collect();
    let y = sa_dsp::fir::Fir::from_real(&bp)
        .filter_real(w.as_real().unwrap(), &no_progress)
        .unwrap();
    Samples::from(y)
}
