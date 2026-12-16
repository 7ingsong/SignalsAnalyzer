//! Tester, P-12 (GitHub #27 follow-up), slow sweep: the AFC's choice of the X^M comb member
//! with the cyclic carrier check through every front-end — I/Q and real at 9.6 kHz with RRC on
//! and off, real at 48 kHz (decimating front-end) and I/Q after a 1500-symbol noise lead-in
//! (the wide block at the burst's onset) — for BPSK, QPSK, 8-PSK and QAM-16, roll-off
//! 0.2 / 0.35 / 0.5, Es/N0 8 / 16 dB, six asymmetric offsets up to the search range (±Br/4
//! BPSK, ±0.225·Br QPSK / QAM, ±0.1125·Br 8-PSK). 864 records, flat channel. Before the check
//! (fa8fb0d, near-edge gates) and with it:
//!
//! | | right | wrong member | otherwise wrong | abstained |
//! |---|---|---|---|---|
//! | all (864) | 692 → 715 | 18 → 0 | 7 → 5 | 147 → 144 |
//!
//! The wrong members were QPSK / QAM-16 at −251.1 / +237.6 Hz (the sideline ∓Br/4, every
//! RRC-on front-end, 7 of them after the lead-in); the otherwise-wrong records are QAM-16 at
//! 8 dB after the lead-in (the burst only ≈ 1 dB over the noise per sample: no onset found,
//! the X^4 block half noise), the same before. P-12: no wrong comb member, and right at least
//! as often as before; the bars keep a small margin.
//!
//! `fallback_near_edge_no_worse_than_before_the_check`: 540 near-edge records without a
//! cyclic feature (offset QPSK, a brick-wall band) fail no more often than before the check.

use rayon::prelude::*;
use sa_analysis::phaseplane::{self, ConstellationKind, DemodParams, PllSpeed};
use sa_core::{Complex32, Samples, Selection, Signal};
use sa_gen::{Constellation as G, Pulse};

const BR: f64 = 1200.0;
const FC: f64 = 1.5 * BR;
const SYMBOLS: usize = 4000;

/// `(generator, kind, order, comb order M, search range in Br)`.
const MODS: [(G, ConstellationKind, u32, f64, f64); 4] = [
    (G::Bpsk, ConstellationKind::Psk, 2, 2.0, 0.25),
    (G::Qpsk, ConstellationKind::Psk, 4, 4.0, 0.225),
    (G::Psk8, ConstellationKind::Psk, 8, 8.0, 0.1125),
    (G::Qam16, ConstellationKind::Qam16, 16, 4.0, 0.225),
];
const ALPHAS: [f64; 3] = [0.2, 0.35, 0.5];
const SNRS: [f64; 2] = [8.0, 16.0];
/// Offsets as fractions of the search range (asymmetric).
const OFFSETS: [f64; 6] = [-0.93, -0.62, -0.27, 0.18, 0.55, 0.88];

/// `(name, complex, sample rate, RRC on, lead-in symbols)`.
const FES: [(&str, bool, f64, bool, usize); 6] = [
    ("I/Q RRC", true, 9600.0, true, 0),
    ("real RRC", false, 9600.0, true, 0),
    ("I/Q no RRC", true, 9600.0, false, 0),
    ("real no RRC", false, 9600.0, false, 0),
    ("real 48k RRC", false, 48_000.0, true, 0),
    ("I/Q lead-in RRC", true, 9600.0, true, 1500),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Outcome {
    Right,
    Member,
    Wrong,
    Abstain,
}

fn add(a: &Samples, b: &Samples) -> Samples {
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
        _ => unreachable!(),
    }
}

fn case(fe: usize, m: usize, alpha: f64, snr: f64, frac: f64, seed: u64) -> (Option<f64>, Outcome) {
    let (_, complex, sr, rrc_on, lead) = FES[fe];
    let (g, kind, n, mf, search) = MODS[m];
    let df = frac * search * BR;
    let sps = sr / BR;
    let x = sa_gen::shaped(&sa_gen::ShapedParams {
        constellation: g,
        pulse: Pulse::rrc(alpha),
        sample_rate: sr,
        carrier: FC + df,
        baud: BR,
        len: (SYMBOLS as f64 * sps) as usize,
        amp: 0.3,
        complex,
        seed,
    });
    let x = if lead > 0 {
        let z = (lead as f64 * sps) as usize;
        match &x {
            Samples::Real(v) => {
                let mut y = vec![0.0f32; z];
                y.extend_from_slice(v);
                Samples::from(y)
            }
            Samples::Complex(v) => {
                let mut y = vec![Complex32::new(0.0, 0.0); z];
                y.extend_from_slice(v);
                Samples::from(y)
            }
        }
    } else {
        x
    };
    // Noise for Es/N0 `snr` of the burst (over the lead-in too).
    let bw = if complex { sps } else { sps / 2.0 };
    let ps = sa_gen::power(&x) * x.len() as f64 / (SYMBOLS as f64 * sps);
    let pn = ps * bw / 10f64.powf(snr / 10.0);
    let noise = sa_gen::white_noise(x.len(), pn.sqrt(), complex, seed ^ 0x5eed);
    let sig = Signal::new(add(&x, &noise), sr, "slow-pp27c-t");
    let dp = DemodParams {
        carrier: FC,
        br: BR,
        n_ary: n,
        kind,
        rrc: rrc_on.then_some(alpha),
        pll: PllSpeed::Medium,
        max_symbols: 1,
        ..DemodParams::default()
    };
    let a = phaseplane::demodulate(&sig, &Selection::default(), &dp, &sa_dsp::no_progress)
        .unwrap()
        .stats
        .afc_offset_hz;
    let tol = 0.005 * BR + 1.0;
    let o = match a {
        None => Outcome::Abstain,
        Some(v) if (v - df).abs() <= tol => Outcome::Right,
        Some(v) => {
            let step = BR / mf;
            let k = ((v - df) / step).round();
            if k != 0.0 && (v - df - k * step).abs() <= tol {
                Outcome::Member
            } else {
                Outcome::Wrong
            }
        }
    };
    (a, o)
}

#[test]
fn afc_comb_member_through_every_front_end() {
    let mut jobs = Vec::new();
    for fe in 0..FES.len() {
        for m in 0..MODS.len() {
            for (ai, &a) in ALPHAS.iter().enumerate() {
                for (si, &snr) in SNRS.iter().enumerate() {
                    for (oi, &frac) in OFFSETS.iter().enumerate() {
                        let seed =
                            90_000 + (fe * 10_000 + m * 1000 + ai * 100 + si * 10 + oi) as u64;
                        jobs.push((fe, m, a, snr, frac, seed));
                    }
                }
            }
        }
    }
    let res: Vec<_> = jobs
        .par_iter()
        .map(|&(fe, m, a, snr, frac, seed)| {
            ((fe, m, a, snr, frac), case(fe, m, a, snr, frac, seed))
        })
        .collect();
    // counts[fe][m] = [right, member, wrong, abstain]
    let mut counts = [[[0usize; 4]; 4]; 6];
    for &((fe, m, a, snr, frac), (af, o)) in &res {
        let i = match o {
            Outcome::Right => 0,
            Outcome::Member => 1,
            Outcome::Wrong => 2,
            Outcome::Abstain => 3,
        };
        counts[fe][m][i] += 1;
        if matches!(o, Outcome::Member | Outcome::Wrong) {
            let df = frac * MODS[m].4 * BR;
            println!(
                "{o:?}: {} {:?} α {a} {snr} dB {df:+.1} Hz: AFC {af:?}",
                FES[fe].0, MODS[m].0
            );
        }
    }
    println!("| front-end | mod | right | member | wrong | abstain |");
    let mut tot = [0usize; 4];
    for (fe, row) in counts.iter().enumerate() {
        for (m, c) in row.iter().enumerate() {
            println!(
                "| {} | {:?} | {} | {} | {} | {} |",
                FES[fe].0, MODS[m].0, c[0], c[1], c[2], c[3]
            );
            for k in 0..4 {
                tot[k] += c[k];
            }
        }
    }
    println!("total {} records: {tot:?}", res.len());
    assert_eq!(tot[1], 0, "wrong comb members");
    assert!(
        tot[2] <= 7,
        "otherwise wrong: {} (before the check: 7)",
        tot[2]
    );
    assert!(
        tot[0] >= 705,
        "right: {} (measured 715; before the check 692)",
        tot[0]
    );
}

/// QPSK `df` Hz from `FC` (I/Q, 9.6 kHz, RRC `alpha`, 4000 symbols), offset QPSK or cut to
/// |f − carrier| < Br/2 by a brick wall (no excess band), `add_awgn` at Es/N0 `snr`: the AFC's
/// offset (Offset On for OQPSK).
fn fallback_case(oqpsk: bool, df: f64, seed: u64, alpha: f64, snr: f64) -> Option<f64> {
    let sr = 9600.0;
    let p = sa_gen::ShapedParams {
        constellation: G::Qpsk,
        pulse: Pulse::rrc(alpha),
        sample_rate: sr,
        carrier: FC + df,
        baud: BR,
        len: SYMBOLS * 8,
        amp: 0.3,
        complex: true,
        seed,
    };
    let x = if oqpsk {
        sa_gen::shaped_with(
            &p,
            &sa_gen::ShapedExtra {
                q_offset: true,
                ..Default::default()
            },
        )
    } else {
        let Samples::Complex(v) = sa_gen::shaped(&p) else {
            unreachable!()
        };
        brick_wall(&v, sr, FC + df, 0.5 * BR).into()
    };
    let x = sa_gen::add_awgn(&x, snr - 10.0 * 8f64.log10(), seed ^ 0x5eed);
    let dp = DemodParams {
        carrier: FC,
        br: BR,
        n_ary: 4,
        rrc: Some(alpha),
        pll: PllSpeed::Medium,
        offset: if oqpsk {
            phaseplane::OffsetMode::On
        } else {
            phaseplane::OffsetMode::Off
        },
        max_symbols: 1,
        ..DemodParams::default()
    };
    phaseplane::demodulate(
        &Signal::new(x, sr, "fallback"),
        &Selection::default(),
        &dp,
        &sa_dsp::no_progress,
    )
    .unwrap()
    .stats
    .afc_offset_hz
}

/// `x` cut to |f − centre| < half by zeroing FFT bins (over the whole record).
fn brick_wall(x: &[Complex32], sr: f64, centre: f64, half: f64) -> Vec<Complex32> {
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
        } * sr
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

/// P-12: without a cyclic feature (offset QPSK; a band without excess band) the comb pick
/// works as before the check. Near-edge sweeps (±0.17…0.223·Br): 360 OQPSK records (roll-off
/// 0.2 / 0.35 / 0.5, Es/N0 10 / 15 / 20 dB, 4 seeds) and 180 brick-wall QPSK records
/// (Es/N0 10 / 20 dB, 3 seeds). Bar: no more failures (wrong member or otherwise wrong) than
/// fa8fb0d (before the check), record for record measured equal after dca7396: OQPSK 0
/// (with 5762987, before the gates were restored on the fallback path: 31 wrong members),
/// brick wall 6 wrong members (Es/N0 20 dB, roll-off 0.2 / 0.35).
#[test]
fn fallback_near_edge_no_worse_than_before_the_check() {
    const DFS: [f64; 10] = [
        -268.0, -255.0, -241.0, -226.0, -212.0, 207.0, 219.0, 233.0, 246.0, 262.0,
    ];
    let mut jobs = Vec::new();
    for alpha in ALPHAS {
        for snr in [10.0, 15.0, 20.0] {
            for df in DFS {
                for seed in 10..14u64 {
                    jobs.push((true, df, seed + (snr as u64) * 100, alpha, snr));
                }
            }
        }
        for snr in [10.0, 20.0] {
            for df in DFS {
                for seed in 20..23u64 {
                    jobs.push((false, df, seed + (snr as u64) * 100, alpha, snr));
                }
            }
        }
    }
    let res: Vec<_> = jobs
        .par_iter()
        .map(|&(oq, df, seed, alpha, snr)| {
            let a = fallback_case(oq, df, seed, alpha, snr);
            let fail = !a.is_none_or(|v| (v - df).abs() <= 0.005 * BR + 1.0);
            if fail {
                println!("fail: OQPSK {oq} α {alpha} {snr} dB {df:+} seed {seed}: AFC {a:?}");
            }
            (oq, fail, a.is_none())
        })
        .collect();
    let count = |oq: bool| res.iter().filter(|r| r.0 == oq && r.1).count();
    let total = |oq: bool| res.iter().filter(|r| r.0 == oq).count();
    let abst = res.iter().filter(|r| r.2).count();
    let (fo, fb) = (count(true), count(false));
    println!(
        "OQPSK {fo} of {} failed, brick wall {fb} of {} failed, {abst} abstained",
        total(true),
        total(false)
    );
    assert_eq!(total(true), 360);
    assert_eq!(total(false), 180);
    assert!(fo == 0, "OQPSK failures {fo} (fa8fb0d: 0)");
    assert!(fb <= 6, "brick-wall failures {fb} (fa8fb0d: 6)");
}
