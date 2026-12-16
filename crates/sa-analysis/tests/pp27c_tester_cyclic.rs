//! Tester, P-12 (GitHub #27 follow-up): the AFC's cyclic-spectrum carrier check.
//!
//! Golden tests of the estimate itself ([`cyclic::cyclic_carrier`]: accuracy and sign for
//! asymmetric offsets over roll-off 0.2 / 0.35 / 0.5 and Es/N0 6…20 dB, invariances) and its
//! edge cases (short block, silence, DC, a tone, noise, clipping, no excess band, offset QPSK,
//! bad parameters, NaN), then the AFC through `phaseplane::demodulate` on near-edge offsets
//! with every front-end (I/Q and real, RRC on and off, a decimating 48 kHz input), a lead-in
//! before the burst and a selection that starts after another signal (the absolute alignment
//! of the wide block), rectangular pulses, a band without excess band (the fallback), offset
//! QPSK, PSK-16 (the `CYCLIC_MAX_ORDER` guard), and degenerate inputs (short, silent, tone,
//! noise). The wide sweep of the same front-ends is `slow_pp27c_tester_frontends.rs`.

use sa_analysis::phaseplane::{
    self, CYCLIC_MIN_Z, ConstellationKind, DemodParams, OffsetMode, PllSpeed, cyclic,
};
use sa_core::{Complex32, Samples, Selection, Signal};
use sa_gen::{Constellation as G, Pulse};

const BR: f64 = 1200.0;
const SPS: usize = 8;
const SR: f64 = BR * SPS as f64;
/// Entered carrier of the AFC tests.
const FC: f64 = 1.5 * BR;

// ---------------------------------------------------------------------------------------
// Signal helpers
// ---------------------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn sig_gen(
    g: G,
    pulse: Pulse,
    sr: f64,
    carrier: f64,
    nsym: usize,
    complex: bool,
    seed: u64,
    q_offset: bool,
) -> Samples {
    let p = sa_gen::ShapedParams {
        constellation: g,
        pulse,
        sample_rate: sr,
        carrier,
        baud: BR,
        len: (nsym as f64 * sr / BR) as usize,
        amp: 0.3,
        complex,
        seed,
    };
    if q_offset {
        sa_gen::shaped_with(
            &p,
            &sa_gen::ShapedExtra {
                q_offset: true,
                ..Default::default()
            },
        )
    } else {
        sa_gen::shaped(&p)
    }
}

/// White noise for Es/N0 `esn0` dB relative to the power of `x` (samples per symbol `sps`;
/// a real record's noise fills half the band of a complex one).
fn noise_for(x: &Samples, n: usize, esn0: f64, sps: f64, seed: u64) -> Samples {
    let complex = matches!(x, Samples::Complex(_));
    let bw = if complex { sps } else { sps / 2.0 };
    let pn = sa_gen::power(x) * bw / 10f64.powf(esn0 / 10.0);
    sa_gen::white_noise(n, pn.sqrt(), complex, seed)
}

fn with_noise(x: &Samples, esn0: f64, sps: f64, seed: u64) -> Samples {
    let n = noise_for(x, x.len(), esn0, sps, seed);
    mix(x, &n)
}

fn mix(a: &Samples, b: &Samples) -> Samples {
    match (a, b) {
        (Samples::Real(a), Samples::Real(b)) => a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| x + y)
            .collect::<Vec<f32>>()
            .into(),
        (Samples::Complex(a), Samples::Complex(b)) => a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| x + y)
            .collect::<Vec<Complex32>>()
            .into(),
        _ => panic!("mixed kinds"),
    }
}

fn scale(a: &Samples, k: f32) -> Samples {
    match a {
        Samples::Real(a) => a.iter().map(|x| x * k).collect::<Vec<f32>>().into(),
        Samples::Complex(a) => a.iter().map(|x| x * k).collect::<Vec<Complex32>>().into(),
    }
}

fn concat(parts: &[&Samples]) -> Samples {
    match parts[0] {
        Samples::Real(_) => parts
            .iter()
            .flat_map(|p| match p {
                Samples::Real(v) => v.to_vec(),
                Samples::Complex(_) => panic!("mixed kinds"),
            })
            .collect::<Vec<f32>>()
            .into(),
        Samples::Complex(_) => parts
            .iter()
            .flat_map(|p| match p {
                Samples::Complex(v) => v.to_vec(),
                Samples::Real(_) => panic!("mixed kinds"),
            })
            .collect::<Vec<Complex32>>()
            .into(),
    }
}

fn cplx(x: &Samples) -> Vec<Complex32> {
    match x {
        Samples::Complex(v) => v.to_vec(),
        Samples::Real(v) => v.iter().map(|&r| Complex32::new(r, 0.0)).collect(),
    }
}

/// 2048 symbols of `g` at `df` Hz from 0 (complex baseband, 8 samples per symbol), Es/N0
/// `snr` dB.
fn block(g: G, pulse: Pulse, df: f64, snr: f64, seed: u64) -> Vec<Complex32> {
    let x = sig_gen(g, pulse, SR, df, 2048, true, seed, false);
    cplx(&with_noise(&x, snr, SPS as f64, seed ^ 0x5eed))
}

fn est(w: &[Complex32], alpha: f64) -> Option<cyclic::CyclicCarrier> {
    cyclic::cyclic_carrier(w, SR, BR, alpha, 0.5 * BR)
}

// ---------------------------------------------------------------------------------------
// The estimate (cyclic_carrier)
// ---------------------------------------------------------------------------------------

/// P-12 accuracy: flat channel within 0.02·Br (rms ≈ 0.004·Br), significance over 40 at Es/N0
/// 6 dB, the sign right for every asymmetric offset — BPSK / QPSK / 8-PSK / QAM-16, roll-off
/// 0.2 / 0.35 / 0.5, Es/N0 6 / 10 / 14 / 20 dB.
#[test]
fn estimate_accuracy_and_sign_for_asymmetric_offsets() {
    let offsets = [0.173, -0.231, 0.061, -0.017, 0.29, -0.4];
    let mut fails = Vec::new();
    let (mut worst, mut sq, mut n, mut zmin6) = (0.0f64, 0.0f64, 0usize, f64::INFINITY);
    for (gi, g) in [G::Bpsk, G::Qpsk, G::Psk8, G::Qam16]
        .into_iter()
        .enumerate()
    {
        for (ai, a) in [0.2, 0.35, 0.5].into_iter().enumerate() {
            for (si, snr) in [6.0, 10.0, 14.0, 20.0].into_iter().enumerate() {
                for (fi, frac) in offsets.into_iter().enumerate() {
                    let seed = 1000 + (gi * 1000 + ai * 100 + si * 10 + fi) as u64;
                    let df = frac * BR;
                    let w = block(g, Pulse::rrc(a), df, snr, seed);
                    let Some(c) = est(&w, a) else {
                        fails.push(format!("{g:?} α {a} {snr} dB {df:+.1}: None"));
                        continue;
                    };
                    let e = c.offset_hz - df;
                    worst = worst.max(e.abs());
                    sq += e * e;
                    n += 1;
                    if snr == 6.0 {
                        zmin6 = zmin6.min(c.z);
                    }
                    if e.abs() > 0.02 * BR
                        || c.offset_hz.signum() != df.signum()
                        || c.z < CYCLIC_MIN_Z
                    {
                        fails.push(format!("{g:?} α {a} {snr} dB {df:+.1}: {c:?}"));
                    }
                }
            }
        }
    }
    let rms = (sq / n.max(1) as f64).sqrt();
    println!(
        "{n} blocks: worst {worst:.2} Hz ({:.4}·Br), rms {rms:.2} Hz ({:.4}·Br), z at 6 dB ≥ {zmin6:.1}",
        worst / BR,
        rms / BR
    );
    assert!(fails.is_empty(), "{fails:#?}");
    assert!(rms <= 0.006 * BR, "rms {rms}");
    assert!(zmin6 > 40.0, "z at 6 dB {zmin6}");
}

/// The estimate does not depend on the carrier phase, the level or the timing, and mirrors
/// with the spectrum (the conjugate block reads the negated offset).
#[test]
fn estimate_invariances() {
    for (i, (g, a, df)) in [
        (G::Qpsk, 0.35, 211.0),
        (G::Bpsk, 0.2, -87.0),
        (G::Qam16, 0.5, 143.0),
    ]
    .into_iter()
    .enumerate()
    {
        let w = block(g, Pulse::rrc(a), df, 12.0, 70 + i as u64);
        let c0 = est(&w, a).unwrap();
        assert!((c0.offset_hz - df).abs() <= 0.02 * BR, "{g:?}: {c0:?}");
        // Phase and level: exactly the same coherence.
        let rot = Complex32::from_polar(1.0, 1.1);
        for k in [1e-3f32, 1e3] {
            let v: Vec<Complex32> = w.iter().map(|x| x * rot * k).collect();
            let c = est(&v, a).unwrap();
            assert!(
                (c.offset_hz - c0.offset_hz).abs() < 0.05 && (c.z - c0.z).abs() < 0.01 * c0.z,
                "{g:?} ×{k}: {c:?} vs {c0:?}"
            );
        }
        // Timing: drop 3 samples (3/8 symbol) or half a symbol.
        for d in [3usize, SPS / 2] {
            let c = est(&w[d..], a).unwrap();
            assert!(
                (c.offset_hz - c0.offset_hz).abs() <= 0.005 * BR,
                "{g:?} shifted {d}: {c:?} vs {c0:?}"
            );
        }
        // Mirror: the conjugate block is the signal at −df.
        let v: Vec<Complex32> = w.iter().map(|x| x.conj()).collect();
        let c = est(&v, a).unwrap();
        assert!(
            (c.offset_hz + c0.offset_hz).abs() <= 0.005 * BR,
            "{g:?} conjugate: {c:?} vs {c0:?}"
        );
    }
}

/// Edge cases of the estimate: the shortest block (four segments: 1024 samples at 8 samples
/// per symbol), silence, invalid parameters, a NaN sample, and the search limit.
#[test]
fn estimate_block_length_parameters_and_limit() {
    let w = block(G::Qpsk, Pulse::rrc(0.35), 150.0, 20.0, 3);
    // Segment 32 symbols × 8 = 256 samples; four of them.
    assert!(est(&w[..1023], 0.35).is_none());
    assert!(est(&w[..1024], 0.35).is_some());
    assert!(est(&[], 0.35).is_none());
    let silent = vec![Complex32::new(0.0, 0.0); 2048 * SPS];
    assert!(est(&silent, 0.35).is_none());
    // Invalid parameters.
    for (sr, br, a) in [
        (SR, 0.0, 0.35),
        (SR, SR, 0.35),
        (SR, 2.0 * SR, 0.35),
        (0.0, BR, 0.35),
        (f64::NAN, BR, 0.35),
        (SR, f64::NAN, 0.35),
        (SR, BR, 0.0),
        (SR, BR, -0.2),
        (SR, BR, f64::NAN),
    ] {
        assert!(
            cyclic::cyclic_carrier(&w, sr, br, a, 600.0).is_none(),
            "sr {sr} br {br} α {a}"
        );
    }
    // A NaN or infinite sample: no panic, no non-finite estimate.
    for bad in [f32::NAN, f32::INFINITY] {
        let mut v = w.clone();
        v[5000] = Complex32::new(bad, 0.0);
        if let Some(c) = est(&v, 0.35) {
            assert!(c.offset_hz.is_finite(), "{bad}: {c:?}");
        }
    }
    // The result stays inside ±lim (150 Hz true, lim 100 Hz: clamped or elsewhere inside);
    // lim 0: exactly 0.
    let c = cyclic::cyclic_carrier(&w, SR, BR, 0.35, 100.0).unwrap();
    assert!(c.offset_hz.abs() <= 100.0, "{c:?}");
    let c = cyclic::cyclic_carrier(&w, SR, BR, 0.35, 0.0).unwrap();
    assert_eq!(c.offset_hz, 0.0);
    // A non-integer number of samples per symbol (9600 / 1000 Bd) and a short 256-symbol
    // block still find the carrier.
    let x = sa_gen::shaped(&sa_gen::ShapedParams {
        constellation: G::Qpsk,
        pulse: Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: -170.0,
        baud: 1000.0,
        len: 2048 * 96 / 10,
        amp: 0.3,
        complex: true,
        seed: 4,
    });
    let v = cplx(&with_noise(&x, 15.0, 9.6, 5));
    let c = cyclic::cyclic_carrier(&v, SR, 1000.0, 0.35, 500.0).unwrap();
    assert!(
        (c.offset_hz + 170.0).abs() <= 20.0 && c.z >= CYCLIC_MIN_Z,
        "{c:?}"
    );
    let c = est(&w[..256 * SPS], 0.35).unwrap();
    assert!(
        (c.offset_hz - 150.0).abs() <= 0.02 * BR,
        "256 symbols: {c:?}"
    );
}

/// No cyclic feature at Br — the AFC must fall back (z < 8): pure noise (complex, real,
/// 9.6 samples per symbol), DC, a pure tone, a tone in noise, a band without excess band
/// (brick-wall limited to ±Br/2) and offset QPSK (I and Q half a symbol apart cancel the
/// feature).
#[test]
fn no_feature_means_not_significant() {
    let mut zs: Vec<(String, f64)> = Vec::new();
    for seed in 0..40u64 {
        let v = cplx(&sa_gen::white_noise(2048 * SPS, 1.0, true, 900 + seed));
        zs.push((format!("complex noise {seed}"), est(&v, 0.35).unwrap().z));
        let v = cplx(&sa_gen::white_noise(2048 * SPS, 1.0, false, 950 + seed));
        zs.push((format!("real noise {seed}"), est(&v, 0.2).unwrap().z));
        let v = cplx(&sa_gen::white_noise(2048 * 96 / 10, 1.0, true, 990 + seed));
        let c = cyclic::cyclic_carrier(&v, SR, 1000.0, 0.5, 500.0).unwrap();
        zs.push((format!("noise 1000 Bd {seed}"), c.z));
    }
    let dc = vec![Complex32::new(0.3, -0.1); 2048 * SPS];
    if let Some(c) = est(&dc, 0.35) {
        zs.push(("DC".into(), c.z));
    }
    let tone = cplx(&sa_gen::complex_tone(SR, 2048 * SPS, 123.0, 0.3));
    if let Some(c) = est(&tone, 0.35) {
        zs.push(("tone".into(), c.z));
    }
    let tn = cplx(&with_noise(
        &sa_gen::complex_tone(SR, 2048 * SPS, -260.0, 0.3),
        20.0,
        SPS as f64,
        8,
    ));
    zs.push(("tone in noise".into(), est(&tn, 0.35).unwrap().z));
    // No excess band: the shaped QPSK cut to |f − df| < Br/2 by a brick wall over the block.
    for (i, df) in [0.0, 180.0, -233.0].into_iter().enumerate() {
        let x = sig_gen(
            G::Qpsk,
            Pulse::rrc(0.35),
            SR,
            df,
            2048,
            true,
            30 + i as u64,
            false,
        );
        let x = brick_wall(&cplx(&x), df, 0.5 * BR);
        let v = cplx(&with_noise(&x.into(), 15.0, SPS as f64, 40 + i as u64));
        zs.push((format!("brick wall {df}"), est(&v, 0.35).unwrap().z));
    }
    // Offset QPSK.
    for (i, (a, df)) in [(0.35, 0.0), (0.2, 200.0), (0.5, -150.0)]
        .into_iter()
        .enumerate()
    {
        let x = sig_gen(
            G::Qpsk,
            Pulse::rrc(a),
            SR,
            df,
            2048,
            true,
            50 + i as u64,
            true,
        );
        let v = cplx(&with_noise(&x, 15.0, SPS as f64, 60 + i as u64));
        zs.push((format!("OQPSK α {a} {df}"), est(&v, a).unwrap().z));
    }
    let bad: Vec<_> = zs
        .iter()
        .filter(|(_, z)| z.is_nan() || *z >= CYCLIC_MIN_Z)
        .collect();
    let zmax = zs.iter().map(|z| z.1).fold(f64::NEG_INFINITY, f64::max);
    println!("{} blocks without a feature: z max {zmax:.2}", zs.len());
    assert!(bad.is_empty(), "{bad:#?}");
}

/// Clipping keeps the band edges: an envelope limiter on the I/Q block (|x| limited to a
/// third of its peak, the phase kept) leaves the estimate within 0.02·Br, and a real passband
/// record hard-clipped at a third of its peak still gives the right AFC member near the
/// edge.
#[test]
fn clipped_signal_keeps_the_estimate() {
    for (i, (g, a, df)) in [(G::Qpsk, 0.35, 222.0), (G::Bpsk, 0.5, -175.0)]
        .into_iter()
        .enumerate()
    {
        let w = block(g, Pulse::rrc(a), df, 20.0, 80 + i as u64);
        let lim = w.iter().map(|v| v.norm()).fold(0.0f32, f32::max) / 3.0;
        let v: Vec<Complex32> = w
            .iter()
            .map(|v| {
                if v.norm() > lim {
                    v * (lim / v.norm())
                } else {
                    *v
                }
            })
            .collect();
        let c = est(&v, a).unwrap();
        assert!(
            (c.offset_hz - df).abs() <= 0.02 * BR && c.z >= CYCLIC_MIN_Z,
            "{g:?} limited: {c:?}"
        );
    }
    let mut fails = Vec::new();
    for (i, df) in [247.0, -232.0].into_iter().enumerate() {
        let x = sig_gen(
            G::Qpsk,
            Pulse::rrc(0.35),
            SR,
            FC + df,
            4000,
            false,
            85 + i as u64,
            false,
        );
        let x = with_noise(&x, 20.0, SPS as f64, 87 + i as u64);
        let Samples::Real(v) = &x else { unreachable!() };
        let lim = v.iter().fold(0.0f32, |m, x| m.max(x.abs())) / 3.0;
        let v: Vec<f32> = v.iter().map(|x| x.clamp(-lim, lim)).collect();
        let s = Signal::new(v.into(), SR, "clipped");
        let a = Afc::psk(4, Some(0.35)).run(&s, &Selection::default());
        println!("clipped real QPSK {df:+}: AFC {a:?}");
        if classify(a, df, 4.0) != Outcome::Right {
            fails.push(format!("clipped real QPSK {df:+}: AFC {a:?}"));
        }
    }
    assert!(fails.is_empty(), "{fails:#?}");
}

/// `x` cut to |f − centre| < half by zeroing FFT bins (over the whole block).
fn brick_wall(x: &[Complex32], centre: f64, half: f64) -> Vec<Complex32> {
    use rustfft::FftPlanner;
    use rustfft::num_complex::Complex;
    let n = x.len();
    let mut v: Vec<Complex<f64>> = x
        .iter()
        .map(|c| Complex::new(f64::from(c.re), f64::from(c.im)))
        .collect();
    let mut pl = FftPlanner::<f64>::new();
    pl.plan_fft_forward(n).process(&mut v);
    for (k, c) in v.iter_mut().enumerate() {
        let f = if k <= n / 2 {
            k as f64
        } else {
            k as f64 - n as f64
        } * SR
            / n as f64;
        if (f - centre).abs() >= half {
            *c = Complex::new(0.0, 0.0);
        }
    }
    pl.plan_fft_inverse(n).process(&mut v);
    v.iter()
        .map(|c| Complex32::new((c.re / n as f64) as f32, (c.im / n as f64) as f32))
        .collect()
}

// ---------------------------------------------------------------------------------------
// The AFC (demodulate)
// ---------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Outcome {
    Right,
    /// k·Br/M off, k ≠ 0.
    Member,
    Wrong,
    Abstain,
}

fn tol() -> f64 {
    0.005 * BR + 1.0
}

fn classify(a: Option<f64>, df: f64, m: f64) -> Outcome {
    let Some(a) = a else {
        return Outcome::Abstain;
    };
    let e = a - df;
    if e.abs() <= tol() {
        return Outcome::Right;
    }
    let step = BR / m;
    let k = (e / step).round();
    if k != 0.0 && (e - k * step).abs() <= tol() {
        Outcome::Member
    } else {
        Outcome::Wrong
    }
}

struct Afc {
    n: u32,
    kind: ConstellationKind,
    rrc: Option<f64>,
    offset: OffsetMode,
}

impl Afc {
    fn psk(n: u32, rrc: Option<f64>) -> Afc {
        Afc {
            n,
            kind: ConstellationKind::Psk,
            rrc,
            offset: OffsetMode::Off,
        }
    }

    fn run(&self, sig: &Signal, sel: &Selection) -> Option<f64> {
        let dp = DemodParams {
            carrier: FC,
            br: BR,
            n_ary: self.n,
            kind: self.kind,
            rrc: self.rrc,
            pll: PllSpeed::Medium,
            offset: self.offset,
            max_symbols: 1,
            ..DemodParams::default()
        };
        phaseplane::demodulate(sig, sel, &dp, &sa_dsp::no_progress)
            .unwrap()
            .stats
            .afc_offset_hz
    }
}

/// A front-end variant: I/Q or real, sample rate, RRC on (the pulse's roll-off) or off.
#[derive(Clone, Copy, Debug)]
struct Fe {
    complex: bool,
    sr: f64,
    rrc_on: bool,
}

const FES: [Fe; 5] = [
    Fe {
        complex: true,
        sr: SR,
        rrc_on: true,
    },
    Fe {
        complex: false,
        sr: SR,
        rrc_on: true,
    },
    Fe {
        complex: true,
        sr: SR,
        rrc_on: false,
    },
    Fe {
        complex: false,
        sr: SR,
        rrc_on: false,
    },
    // 40 samples per symbol: the front-end decimates by 5.
    Fe {
        complex: false,
        sr: 48_000.0,
        rrc_on: true,
    },
];

/// 4000 symbols of `g` (RRC `alpha`) at `FC + df` through `fe`, Es/N0 `snr` dB.
fn record(fe: Fe, g: G, alpha: f64, df: f64, snr: f64, seed: u64) -> Signal {
    let x = sig_gen(
        g,
        Pulse::rrc(alpha),
        fe.sr,
        FC + df,
        4000,
        fe.complex,
        seed,
        false,
    );
    Signal::new(
        with_noise(&x, snr, fe.sr / BR, seed ^ 0x5eed),
        fe.sr,
        "pp27c-t",
    )
}

/// P-12 acceptance through the AFC: near-edge asymmetric offsets (QPSK ±0.17…0.22·Br, BPSK up
/// to 0.24·Br, 8-PSK up to 0.107·Br), roll-off 0.2 / 0.35 / 0.5, with every front-end: I/Q and
/// real, RRC on and off, 48 kHz (decimating). No wrong comb member anywhere; every record
/// right.
#[test]
fn afc_near_edge_every_front_end() {
    let mut fails = Vec::new();
    let mut count = 0;
    for (vi, fe) in FES.into_iter().enumerate() {
        for (ai, a) in [0.2, 0.35, 0.5].into_iter().enumerate() {
            let mut cases: Vec<(G, u32, f64, f64, f64)> = [262.0, -247.0, 213.0, -199.0]
                .into_iter()
                .map(|df| (G::Qpsk, 4, 4.0, df, 12.0))
                .collect();
            if fe.rrc_on {
                cases.extend([
                    (G::Bpsk, 2, 2.0, 287.0, 10.0),
                    (G::Bpsk, 2, 2.0, -263.0, 10.0),
                    (G::Psk8, 8, 8.0, 128.0, 16.0),
                    (G::Psk8, 8, 8.0, -117.0, 16.0),
                ]);
            }
            for (ci, (g, n, m, df, snr)) in cases.into_iter().enumerate() {
                let seed = 5000 + (vi * 100 + ai * 10 + ci) as u64;
                let s = record(fe, g, a, df, snr, seed);
                let rrc = fe.rrc_on.then_some(a);
                let r = Afc::psk(n, rrc).run(&s, &Selection::default());
                let o = classify(r, df, m);
                count += 1;
                println!("{fe:?} {g:?} α {a} {df:+} Hz {snr} dB: AFC {r:?} {o:?}");
                if o != Outcome::Right {
                    fails.push(format!("{fe:?} {g:?} α {a} {df:+}: AFC {r:?} ({o:?})"));
                }
            }
        }
    }
    println!("{count} records");
    assert!(fails.is_empty(), "{} of {count}: {fails:#?}", fails.len());
}

/// The wide block of the check is aligned with the AFC's block: (a) the burst after a lead-in
/// of a weak decoy (the same QPSK 14 dB down at the opposite offset, 3000 symbols: the AFC
/// skips it) and (b) a selection that starts after a strong decoy. Read from the start of the
/// pass or of the record, the check would see the decoy (its carrier −256.5 Hz) and reject or
/// misplace the true member. I/Q at 9.6 kHz and real at 48 kHz (decimation 5).
#[test]
fn wide_block_follows_lead_in_and_selection() {
    let mut fails = Vec::new();
    for (i, (complex, sr)) in [(true, SR), (false, 48_000.0)].into_iter().enumerate() {
        let seed = 7000 + 10 * i as u64;
        let sps = sr / BR;
        let tgt = sig_gen(
            G::Qpsk,
            Pulse::rrc(0.2),
            sr,
            FC + 256.5,
            4000,
            complex,
            seed,
            false,
        );
        let decoy = sig_gen(
            G::Qpsk,
            Pulse::rrc(0.2),
            sr,
            FC - 256.5,
            3000,
            complex,
            seed + 1,
            false,
        );
        // (a) lead-in: the decoy 14 dB down; noise for Es/N0 22 dB of the burst.
        let x = concat(&[&scale(&decoy, 0.2), &tgt]);
        let n = noise_for(&tgt, x.len(), 22.0, sps, seed + 2);
        let s = Signal::new(mix(&x, &n), sr, "lead-in");
        let a = Afc::psk(4, Some(0.2)).run(&s, &Selection::default());
        println!("lead-in complex {complex} sr {sr}: AFC {a:?}");
        if classify(a, 256.5, 4.0) != Outcome::Right {
            fails.push(format!("lead-in complex {complex} sr {sr}: AFC {a:?}"));
        }
        // (b) a selection after a strong decoy (same level).
        let x = concat(&[&decoy, &tgt]);
        let n = noise_for(&tgt, x.len(), 22.0, sps, seed + 3);
        let s = Signal::new(mix(&x, &n), sr, "selection");
        let start = decoy.len();
        let sel = Selection::default().with_time(start, x.len());
        let a = Afc::psk(4, Some(0.2)).run(&s, &sel);
        println!("selection complex {complex} sr {sr}: AFC {a:?}");
        if classify(a, 256.5, 4.0) != Outcome::Right {
            fails.push(format!("selection complex {complex} sr {sr}: AFC {a:?}"));
        }
        // Control: the decoy alone is measured where it is (the scenario is not degenerate).
        let s = Signal::new(with_noise(&decoy, 22.0, sps, seed + 4), sr, "decoy");
        let a = Afc::psk(4, Some(0.2)).run(&s, &Selection::default());
        if classify(a, -256.5, 4.0) != Outcome::Right {
            fails.push(format!("decoy alone complex {complex} sr {sr}: AFC {a:?}"));
        }
    }
    assert!(fails.is_empty(), "{fails:#?}");
}

/// Rectangular chips with RRC off (the kernel assumes roll-off 0.35): near-edge offsets are
/// still right, I/Q and real.
#[test]
fn rectangular_pulses_with_rrc_off() {
    let mut fails = Vec::new();
    for (i, (complex, df)) in [
        (true, 250.0),
        (true, -238.0),
        (false, 241.0),
        (false, -255.0),
    ]
    .into_iter()
    .enumerate()
    {
        let x = sig_gen(
            G::Qpsk,
            Pulse::Rect,
            SR,
            FC + df,
            4000,
            complex,
            90 + i as u64,
            false,
        );
        let s = Signal::new(with_noise(&x, 12.0, SPS as f64, 95 + i as u64), SR, "rect");
        let a = Afc::psk(4, None).run(&s, &Selection::default());
        println!("rect complex {complex} {df:+}: AFC {a:?}");
        if classify(a, df, 4.0) != Outcome::Right {
            fails.push(format!("rect complex {complex} {df:+}: AFC {a:?}"));
        }
    }
    assert!(fails.is_empty(), "{fails:#?}");
}

/// No excess band (a brick-wall band): the check is not significant, and the AFC's fallback
/// (coarse estimate and prior) still measures a moderate offset right and never takes a
/// wrong member near the edge.
#[test]
fn no_excess_band_falls_back() {
    let mut fails = Vec::new();
    for (i, (df, near_edge)) in [(60.0, false), (-85.0, false), (250.0, true), (-240.0, true)]
        .into_iter()
        .enumerate()
    {
        let x = sig_gen(
            G::Qpsk,
            Pulse::rrc(0.35),
            SR,
            FC + df,
            4000,
            true,
            110 + i as u64,
            false,
        );
        let x: Samples = brick_wall(&cplx(&x), FC + df, 0.5 * BR).into();
        let s = Signal::new(
            with_noise(&x, 15.0, SPS as f64, 120 + i as u64),
            SR,
            "brick",
        );
        let a = Afc::psk(4, Some(0.35)).run(&s, &Selection::default());
        let o = classify(a, df, 4.0);
        println!("brick wall {df:+}: AFC {a:?} {o:?}");
        if (!near_edge && o != Outcome::Right) || o == Outcome::Member {
            fails.push(format!("brick wall {df:+}: AFC {a:?} ({o:?})"));
        }
    }
    assert!(fails.is_empty(), "{fails:#?}");
}

/// Offset QPSK (no feature at Br, so the fallback path): with Offset On the AFC measures
/// moderate offsets right.
#[test]
fn offset_qpsk_moderate_offsets_fall_back() {
    let mut fails = Vec::new();
    for (i, df) in [40.0, -75.0, 130.0, -160.0].into_iter().enumerate() {
        let x = sig_gen(
            G::Qpsk,
            Pulse::rrc(0.35),
            SR,
            FC + df,
            4000,
            true,
            130 + i as u64,
            true,
        );
        let s = Signal::new(
            with_noise(&x, 15.0, SPS as f64, 140 + i as u64),
            SR,
            "oqpsk",
        );
        let a = oqpsk_afc().run(&s, &Selection::default());
        let o = classify(a, df, 4.0);
        println!("OQPSK {df:+}: AFC {a:?} {o:?}");
        if o != Outcome::Right {
            fails.push(format!("OQPSK {df:+}: AFC {a:?} ({o:?})"));
        }
    }
    assert!(fails.is_empty(), "{fails:#?}");
}

fn oqpsk_afc() -> Afc {
    Afc {
        offset: OffsetMode::On,
        ..Afc::psk(4, Some(0.35))
    }
}

/// BUG (P-12 regression on offset QPSK): OQPSK has no cyclic feature at Br, so the AFC takes
/// the fallback comb pick (coarse estimate + prior) — which no longer has the near-edge gates
/// the check replaced. Near the edge of the ±0.225·Br search it now takes the sideline Br/4
/// off. These records were all right before the change (fa8fb0d): over a sweep of 360
/// near-edge OQPSK records (α 0.2 / 0.35 / 0.5, Es/N0 10 / 15 / 20 dB, ±0.17…0.223·Br) the
/// wrong members went 0 → 31. P-12 says "otherwise the comb pick works as before".
#[test]
fn offset_qpsk_near_edge_no_wrong_member() {
    let mut fails = Vec::new();
    // (α, Es/N0, offset, seed) — `add_awgn` noise as in the sweep that found them.
    for (a, snr, df, seed) in [
        (0.2, 15.0, -268.0, 1510u64),
        (0.35, 15.0, -268.0, 1510),
        (0.5, 15.0, -268.0, 1510),
        (0.35, 15.0, -255.0, 1510),
        (0.35, 20.0, 262.0, 2013),
        (0.5, 15.0, 246.0, 1510),
    ] {
        let p = sa_gen::ShapedParams {
            constellation: G::Qpsk,
            pulse: Pulse::rrc(a),
            sample_rate: SR,
            carrier: FC + df,
            baud: BR,
            len: 4000 * SPS,
            amp: 0.3,
            complex: true,
            seed,
        };
        let x = sa_gen::shaped_with(
            &p,
            &sa_gen::ShapedExtra {
                q_offset: true,
                ..Default::default()
            },
        );
        let x = sa_gen::add_awgn(&x, snr - 10.0 * (SPS as f64).log10(), seed ^ 0x5eed);
        let s = Signal::new(x, SR, "oqpsk");
        let afc = Afc {
            rrc: Some(a),
            ..oqpsk_afc()
        };
        let r = afc.run(&s, &Selection::default());
        let o = classify(r, df, 4.0);
        println!("OQPSK α {a} {snr} dB {df:+}: AFC {r:?} {o:?}");
        if !matches!(o, Outcome::Right | Outcome::Abstain) {
            fails.push(format!("OQPSK α {a} {snr} dB {df:+}: AFC {r:?} ({o:?})"));
        }
    }
    assert!(fails.is_empty(), "{fails:#?}");
}

/// QAM-16 (M = 4 comb, the check used, no clear-winner shortcut): near-edge asymmetric
/// offsets at 14 dB, I/Q and real, are right or abstain — never a wrong member.
#[test]
fn qam16_near_edge_no_wrong_member() {
    let mut fails = Vec::new();
    for (i, (complex, df)) in [
        (true, 251.0),
        (true, -226.0),
        (false, 237.0),
        (false, -262.0),
    ]
    .into_iter()
    .enumerate()
    {
        let fe = Fe {
            complex,
            sr: SR,
            rrc_on: true,
        };
        let s = record(fe, G::Qam16, 0.35, df, 14.0, 150 + i as u64);
        let afc = Afc {
            kind: ConstellationKind::Qam16,
            ..Afc::psk(16, Some(0.35))
        };
        let a = afc.run(&s, &Selection::default());
        let o = classify(a, df, 4.0);
        println!("QAM-16 complex {complex} {df:+}: AFC {a:?} {o:?}");
        if !matches!(o, Outcome::Right | Outcome::Abstain) {
            fails.push(format!(
                "QAM-16 complex {complex} {df:+}: AFC {a:?} ({o:?})"
            ));
        }
    }
    assert!(fails.is_empty(), "{fails:#?}");
}

/// The PSK-16 guard (`CYCLIC_MAX_ORDER` = 8): at roll-off 0.5 through deep 2-path tilts —
/// where the cyclic estimate's bias exceeds PSK-16's half comb step Br/32 — and near the
/// edge of its ±0.1·Br search, the AFC is right or abstains, never a member Br/16 off.
#[test]
fn psk16_guard_at_roll_off_half() {
    let mut fails = Vec::new();
    for (i, (df, echo)) in [
        (110.0, None),
        (-104.0, None),
        (45.0, Some((0.8f32, 1.0f32))),
        (-70.0, Some((0.8, -2.2))),
        (95.0, Some((0.7, 2.6))),
    ]
    .into_iter()
    .enumerate()
    {
        let s = psk16(0.5, df, echo, 25.0, 300 + i as u64);
        let a = Afc::psk(16, Some(0.5)).run(&s, &Selection::default());
        let o = classify(a, df, 16.0);
        println!("PSK-16 α 0.5 {df:+} echo {echo:?}: AFC {a:?} {o:?}");
        if !matches!(o, Outcome::Right | Outcome::Abstain) {
            fails.push(format!("PSK-16 {df:+} echo {echo:?}: AFC {a:?} ({o:?})"));
        }
    }
    assert!(fails.is_empty(), "{fails:#?}");
}

/// 4000 symbols of PSK-16 (sa-gen has none: explicit points), RRC `alpha`, carrier FC + df,
/// an optional echo one symbol late, I/Q.
fn psk16(alpha: f64, df: f64, echo: Option<(f32, f32)>, snr: f64, seed: u64) -> Signal {
    let p = sa_gen::ShapedParams {
        constellation: G::Qpsk,
        pulse: Pulse::rrc(alpha),
        sample_rate: SR,
        carrier: FC + df,
        baud: BR,
        len: 4000 * SPS,
        amp: 0.3,
        complex: true,
        seed,
    };
    let mut rng = sa_gen::Rng::new(seed);
    let pts: Vec<(f64, f64)> = (0..sa_gen::shaped_symbol_count(&p))
        .map(|_| {
            let th = std::f64::consts::TAU * (rng.next_u64() % 16) as f64 / 16.0;
            (th.cos(), th.sin())
        })
        .collect();
    let channel = match echo {
        Some((g, ph)) => vec![
            (0.0, (1.0, 0.0)),
            (1.0, (f64::from(g * ph.cos()), f64::from(g * ph.sin()))),
        ],
        None => Vec::new(),
    };
    let x = sa_gen::shaped_with(
        &p,
        &sa_gen::ShapedExtra {
            symbols: Some(pts),
            channel,
            ..Default::default()
        },
    );
    Signal::new(with_noise(&x, snr, SPS as f64, seed ^ 0x5eed), SR, "psk16")
}

/// Degenerate inputs through the AFC: no panic; silence gives no AFC offset; a short record
/// (below the check's four segments, and below the AFC's 2048-symbol block), a pure tone and
/// pure noise give no offset beyond the QPSK search (±0.225·Br).
#[test]
fn afc_degenerate_inputs() {
    let search = 0.225 * BR + 1.0;
    let silent = Signal::new(
        Samples::Complex(vec![Complex32::new(0.0, 0.0); 3000 * SPS].into()),
        SR,
        "silence",
    );
    assert_eq!(
        Afc::psk(4, Some(0.35)).run(&silent, &Selection::default()),
        None
    );
    assert_eq!(Afc::psk(4, None).run(&silent, &Selection::default()), None);
    let mut sigs: Vec<(String, Signal)> = Vec::new();
    for nsym in [100usize, 300, 700, 1500] {
        let x = sig_gen(
            G::Qpsk,
            Pulse::rrc(0.35),
            SR,
            FC + 240.0,
            nsym,
            true,
            400,
            false,
        );
        sigs.push((
            format!("{nsym} symbols"),
            Signal::new(with_noise(&x, 15.0, SPS as f64, 401), SR, "short"),
        ));
    }
    let tone = sa_gen::tone(SR, 3000 * SPS, FC + 100.0, 0.3, 0.0);
    sigs.push(("tone".into(), Signal::new(tone.clone(), SR, "tone")));
    sigs.push((
        "tone in noise".into(),
        Signal::new(with_noise(&tone, 20.0, SPS as f64, 402), SR, "tone"),
    ));
    sigs.push((
        "noise".into(),
        Signal::new(sa_gen::white_noise(3000 * SPS, 0.1, true, 403), SR, "noise"),
    ));
    sigs.push((
        "real noise".into(),
        Signal::new(
            sa_gen::white_noise(3000 * SPS, 0.1, false, 404),
            SR,
            "noise",
        ),
    ));
    let mut fails = Vec::new();
    for (name, s) in &sigs {
        for rrc in [Some(0.35), None] {
            let a = Afc::psk(4, rrc).run(s, &Selection::default());
            println!("{name} RRC {rrc:?}: AFC {a:?}");
            if a.is_some_and(|x| !x.is_finite() || x.abs() > search) {
                fails.push(format!("{name} RRC {rrc:?}: AFC {a:?}"));
            }
        }
    }
    assert!(fails.is_empty(), "{fails:#?}");
}
