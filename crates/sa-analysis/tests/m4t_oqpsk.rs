//! M4 tester: OQPSK auto-detection (P-22) on OQPSK, QPSK, MSK and GMSK inputs, its
//! confidence at low SNR (the user must see that the result may be wrong), OQPSK BER, and the
//! §13.7 GMSK-vs-OQPSK distinction (GMSK "round", OQPSK "square" phase plane).

mod m4t_common;
use m4t_common::*;
use sa_analysis::phaseplane::{DemodResult, OffsetMode};
use sa_core::Signal;

fn auto(s: &Signal, fc: f64, br: f64) -> DemodResult {
    let mut dp = Modu::QPSK.dp(fc, br);
    dp.offset = OffsetMode::Auto;
    demod(s, &dp)
}

/// OQPSK has 8 ambiguity states (4 rotations × I/Q pairing): a ±90° lock swaps the roles of
/// I and Q, so the demodulator pairs `∓Q_k` with `±I_{k+1}` (perfect constellation, but
/// symbol-wise and Gray-label-wise "wrong"). Compare the two rails (signs of the decided I
/// and Q) with the source rails, each with its own shift and inversion, allowing the swap.
/// Returns (errors, bits).
fn oqpsk_rail_errors(r: &DemodResult, src: &[u32], skip: usize) -> (usize, usize) {
    let c = &r.constellation;
    let d = &r.indices()[skip..];
    let rail = |pts: &mut dyn Iterator<Item = sa_core::Complex32>, q: bool| -> Vec<bool> {
        pts.map(|z| if q { z.im < 0.0 } else { z.re < 0.0 })
            .collect()
    };
    let di = rail(&mut d.iter().map(|&i| c.point(i)), false);
    let dq = rail(&mut d.iter().map(|&i| c.point(i)), true);
    let si = rail(&mut src.iter().map(|&i| c.point(i)), false);
    let sq = rail(&mut src.iter().map(|&i| c.point(i)), true);
    let best = |g: &[bool], w: &[bool]| -> usize {
        let mut b = usize::MAX;
        for shift in skip as i64 - 8..skip as i64 + 12 {
            for inv in [false, true] {
                let e = g
                    .iter()
                    .enumerate()
                    .filter(|&(i, &v)| {
                        let j = i as i64 + shift;
                        j >= 0 && (j as usize) < w.len() && v != (w[j as usize] ^ inv)
                    })
                    .count();
                b = b.min(e);
            }
        }
        b
    };
    let straight = best(&di, &si) + best(&dq, &sq);
    let swapped = best(&di, &sq) + best(&dq, &si);
    (straight.min(swapped), 2 * d.len())
}

fn msk(bt: Option<f64>, rb: f64, snr: f64, seed: u64) -> Signal {
    let x = sa_gen::msk(&sa_gen::MskParams {
        sample_rate: 8000.0,
        carrier: 1800.0,
        baud: rb,
        len: 80_000,
        amp: 0.3,
        bt,
        complex: false,
        seed,
    });
    Signal::new(sa_gen::add_awgn(&x, snr, seed + 7), 8000.0, "msk")
}

#[test]
fn oqpsk_vs_qpsk_decision_and_confidence() {
    println!("input  Es/N0  offset  confidence  MER normal  MER offset");
    let mut bad = Vec::new();
    for esn0 in [6.0, 8.0, 10.0, 15.0, 20.0, 30.0] {
        for (oq, seed) in [(true, 51u64), (false, 52), (true, 53), (false, 54)] {
            let mut sp = Spec::new(Modu::QPSK, Some(esn0), seed);
            sp.nsym = 8000;
            sp.extra.q_offset = oq;
            let (s, src) = sp.build();
            let r = auto(&s, sp.fc + 6.0, sp.br);
            let d = r.offset_detection.unwrap();
            println!(
                "{:6} {esn0:5.1} {:6} {:10.2} {:10.2} {:10.2}",
                if oq { "OQPSK" } else { "QPSK" },
                d.offset,
                d.confidence,
                d.mer_normal_db,
                d.mer_offset_db
            );
            let tag = format!(
                "{} Es/N0 {esn0} seed {seed}",
                if oq { "OQPSK" } else { "QPSK" }
            );
            if d.offset != oq && d.confidence >= 0.5 {
                bad.push(format!(
                    "{tag}: wrong decision with confidence {:.2}",
                    d.confidence
                ));
            }
            if esn0 >= 10.0 && d.offset != oq {
                bad.push(format!("{tag}: {d:?}"));
            }
            if esn0 >= 15.0 && d.confidence < 0.9 {
                bad.push(format!("{tag}: low confidence {d:?}"));
            }
            if esn0 >= 10.0 {
                let (e, n) = if oq {
                    oqpsk_rail_errors(&r, &src, 1000)
                } else {
                    let b = measure_ber(&r, &src, 1000, 500);
                    (b.errors, b.bits)
                };
                let ber = e as f64 / n.max(1) as f64;
                if ber > 2.0 * ber_theory(Modu::QPSK, esn0).max(1e-4) {
                    bad.push(format!(
                        "{tag}: BER {ber:.2e} vs theory {:.2e}",
                        ber_theory(Modu::QPSK, esn0)
                    ));
                }
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// MSK and GMSK are OQPSK-like (half-sine / Gaussian-shaped I and Q, offset by Tb): with the
/// demodulator at Br = Rb/2 the detection should say "offset". Recorded for Br = Rb as well.
#[test]
fn msk_and_gmsk_are_detected_as_offset() {
    println!("input       Br      offset  confidence  MER normal  MER offset  locked");
    let mut bad = Vec::new();
    for (bt, name) in [
        (None, "MSK"),
        (Some(0.5), "GMSK 0.5"),
        (Some(0.3), "GMSK 0.3"),
        (Some(0.25), "GMSK 0.25"),
    ] {
        let rb = 1200.0;
        let s = msk(bt, rb, 20.0, 55);
        for br in [rb / 2.0, rb] {
            let r = auto(&s, 1800.0, br);
            let d = r.offset_detection.unwrap();
            println!(
                "{name:10} {br:6.0} {:6} {:10.2} {:10.2} {:10.2}  {}",
                d.offset,
                d.confidence,
                d.mer_normal_db,
                d.mer_offset_db,
                r.stats.carrier_locked && r.stats.clock_locked
            );
            if br == rb / 2.0 && bt.is_none_or(|b| b >= 0.3) && !d.offset {
                bad.push(format!("{name} at Br {br}: {d:?}"));
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// §13.7: in the phase plane GMSK is "round" (constant envelope along the trajectory) and
/// OQPSK with RRC is "square" (the envelope varies).
#[test]
fn gmsk_round_vs_oqpsk_square_trajectory() {
    let env_spread = |r: &DemodResult| {
        let t = &r.trajectory[8000..r.trajectory.len().min(80_000)];
        let m: Vec<f64> = t.iter().map(|z| f64::from(z.norm())).collect();
        let mean = m.iter().sum::<f64>() / m.len() as f64;
        let var = m.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / m.len() as f64;
        var.sqrt() / mean
    };
    let s = msk(Some(0.3), 1200.0, 30.0, 56);
    let mut dp = Modu::QPSK.dp(1800.0, 600.0);
    dp.offset = OffsetMode::On;
    dp.rrc = None;
    let g = env_spread(&demod(&s, &dp));
    let mut sp = Spec::new(Modu::QPSK, Some(30.0), 57);
    sp.br = 600.0;
    sp.nsym = 6000;
    sp.extra.q_offset = true;
    let (o, _) = sp.build();
    let q = env_spread(&demod(&o, &dp));
    println!("trajectory envelope spread σ/μ: GMSK 0.3 {g:.3}, OQPSK RRC 0.35 {q:.3}");
    assert!(g < 0.1, "GMSK not round: {g}");
    assert!(q > 2.0 * g, "OQPSK {q} vs GMSK {g}");
}
