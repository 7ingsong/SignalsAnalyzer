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
