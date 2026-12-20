//! P-13 tester, full sets of `p13x_rate_changes.rs` (release): the tracked `BR` on records
//! whose symbol rate really changes. Shared code and the lag model in `p13x_common`.
//!
//! - A ±0.02 % rate step at t = 20 s of a 60 s 8-PSK record (2400 Bd) at every speed, with
//!   and without the equalizer, at Es/N0 12 and 20 dB: the shown BR reaches 90 % of the
//!   step within [`p13x_common::LAG_FACTOR`] × the documented lag (the model's), ends at the
//!   model's value, and the bits go on through the step without a slip.
//! - The same step at 300 Bd (real record at 8 kHz, step at 20 s of 120 s).
//! - Slow without the equalizer (its narrowed integral gain) against Slow with it on rate
//!   steps of 0.01…0.1 % at 10 / 20 / 40 s: no strobe lost, MER within 0.5 dB.
//! - A rate drift of ±1e-5 per second over 60 s at 2400 Bd and 30 s at 9600 Bd: the shown
//!   BR within 0.05 Bd (2400) / 0.1 Bd (9600) of the model and within `1e-5 · cap + 0.05`
//!   (0.1) Bd of the true rate from the acquisition + 2 s on.

mod p13x_common;

use p13x_common::m4t::{Modu, ber_theory, measure_ber};
use p13x_common::*;
use sa_analysis::phaseplane::PllSpeed;

/// ±0.02 % at 20 s, 8-PSK 2400 Bd, 60 s, Es/N0 12 / 20 dB, every speed, eq off / on. BER at
/// most 3 × the theory + 1e-4 (12 dB: 8-PSK ≈ 1e-2).
#[test]
fn rate_step_matrix() {
    let mut fails = Vec::new();
    for (i, (esn0, rel)) in [(20.0, 2e-4), (20.0, -2e-4), (12.0, 2e-4), (12.0, -2e-4)]
        .into_iter()
        .enumerate()
    {
        let spec = Spec {
            rate: RateLaw::Step { at: 20.0, rel },
            ..Spec::new(Modu::PSK8, 2400.0, esn0, 60.0, 100 + i as u64)
        };
        let rec = spec.build();
        let ber_max = 3.0 * ber_theory(Modu::PSK8, esn0) + 1e-4;
        for pll in PllSpeed::ALL {
            for eq in [false, true] {
                let mut p = spec.params(pll, 2400.0);
                p.eq.enabled = eq;
                let r = demod(&rec.signal, &p);
                let tag = format!("{esn0} dB {:+.2} % {} eq {eq}", rel * 100.0, pll.name());
                // At 12 dB the carrier loops of Fast / Hard slip a few times (as in 0.14.0:
                // these speeds are unchanged bit for bit); the clock must not.
                let cycle = if esn0 < 15.0 && matches!(pll, PllSpeed::Fast | PllSpeed::Hard) {
                    8
                } else {
                    0
                };
                fails.extend(check_step(&tag, &rec, &r, pll, (20.0, rel), ber_max, cycle));
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// +0.05 % at 20 s of a 120 s real QPSK record at 300 Bd (8 kHz, Es/N0 16 dB) at Medium,
/// Fast and Hard (Slow's acquisition, 12 000 symbols, is 40 s).
#[test]
fn rate_step_at_300_bd() {
    let rel = 5e-4;
    let spec = Spec {
        fc: 1000.0,
        complex: false,
        rate: RateLaw::Step { at: 20.0, rel },
        ..Spec::new(Modu::QPSK, 300.0, 16.0, 120.0, 120)
    };
    let rec = spec.build();
    let mut fails = Vec::new();
    for pll in [PllSpeed::Medium, PllSpeed::Fast, PllSpeed::Hard] {
        let r = demod(&rec.signal, &spec.params(pll, 300.0));
        let tag = format!("300 Bd +0.05 % {}", pll.name());
        fails.extend(check_step(&tag, &rec, &r, pll, (20.0, rel), 1e-3, 0));
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// ±1e-5 / s drift: 2400 Bd QPSK 60 s and 9600 Bd QPSK 30 s (I/Q at 48 kHz), Es/N0 20 dB,
/// every speed.
#[test]
fn drift_matrix() {
    let mut fails = Vec::new();
    let cases = [
        (2400.0, 8000.0, 1800.0, 60.0, 0.05),
        (9600.0, 48_000.0, 6000.0, 30.0, 0.1),
    ];
    for (i, (br, sr, fc, secs, tol)) in cases.into_iter().enumerate() {
        for (j, d) in [1e-5, -1e-5].into_iter().enumerate() {
            let spec = Spec {
                sr,
                fc,
                rate: RateLaw::Drift { per_s: d },
                ..Spec::new(Modu::QPSK, br, 20.0, secs, 130 + 2 * i as u64 + j as u64)
            };
            let rec = spec.build();
            for pll in PllSpeed::ALL {
                let r = demod(&rec.signal, &spec.params(pll, br));
                let n = r.symbols.len();
                let model = model_track(pll, br, |k| rec.rate_at(k), n);
                let from = acq(pll) as usize + (2.0 * br) as usize;
                let to_model = dev_in(&r, from, n, |k| model[k.min(n - 1)]);
                let to_truth = dev_in(&r, from, n, |k| rec.rate_at(k));
                let bound = d.abs() * pll.clock_track_tau() + tol;
                let ber = measure_ber(&r, &rec.idx, 2000, 1000);
                let tag = format!("{br} Bd {d:+e}/s {}", pll.name());
                println!(
                    "{tag}: |shown - model| {to_model:.4}, |shown - truth| {to_truth:.4} (bound \
                     {bound:.3}), BER {:.2e}, slips {}",
                    ber.ber(),
                    ber.slips
                );
                if to_model > tol || to_truth > bound || ber.slips > 0 {
                    fails.push(format!(
                        "{tag}: model {to_model:.4}, truth {to_truth:.4} > {bound:.3}, slips {}",
                        ber.slips
                    ));
                }
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// Slow without the equalizer (P-13 narrows its clock integral gain after the acquisition)
/// against Slow with it (the design gain, as 0.14.0) on 8-PSK (Es/N0 20 dB, 60 s) whose
/// rate steps by 0.01, 0.02, 0.03, 0.05 or 0.1 % at 10, 20 or 40 s: no strobe lost (the
/// count of demodulated symbols within 2 of the sent; at 0.1 %, where the design loop
/// itself loses 8…10, no more than the equalizer's run) and MER at most 0.5 dB under the
/// equalizer's run.
#[test]
fn slow_without_eq_rate_step_sweep() {
    let mut fails = Vec::new();
    println!("step at   rel     MER eq / no eq   symbols lost eq / no eq");
    for (i, at) in [10.0, 20.0, 40.0].into_iter().enumerate() {
        for (j, rel) in [1e-4, 2e-4, 3e-4, 5e-4, 1e-3].into_iter().enumerate() {
            let spec = Spec {
                rate: RateLaw::Step { at, rel },
                ..Spec::new(
                    Modu::PSK8,
                    2400.0,
                    20.0,
                    60.0,
                    200 + 10 * i as u64 + j as u64,
                )
            };
            let rec = spec.build();
            let mut out = Vec::new();
            for eq in [true, false] {
                let mut p = spec.params(PllSpeed::Slow, 2400.0);
                p.eq.enabled = eq;
                let r = demod(&rec.signal, &p);
                let lost = rec.times.len() as i64 - r.symbols.len() as i64;
                out.push((r.stats.mer_db, lost, r.tracked_final().br));
            }
            let ((m1, l1, b1), (m0, l0, b0)) = (out[0], out[1]);
            println!(
                "{at:4} s {:+.2} %   {m1:5.2} / {m0:5.2}   {l1:3} / {l0:3}   BR {b1:.3} / {b0:.3} \
                 (truth {:.3})",
                rel * 100.0,
                2400.0 * (1.0 + rel)
            );
            // A 0.1 % step is beyond Slow's design loop (with the equalizer, as 0.14.0
            // without it: 8 strobes lost at 20 s): no more lost than there.
            if l0.abs() > l1.abs().max(2) || m0 < m1 - 0.5 {
                fails.push(format!(
                    "step {rel:e} at {at} s: no eq MER {m0:.2} (eq {m1:.2}), lost {l0} (eq {l1})"
                ));
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// Slow without the equalizer against Slow with it on a 1e-5 / s drift over 120 s (8-PSK,
/// Es/N0 20 dB, ±): no strobe lost, MER at most 0.5 dB under the equalizer's run, shown BR
/// within `1e-5 · 65 536 + 0.05` Bd of the truth from 7 s on.
#[test]
fn slow_without_eq_follows_a_long_drift() {
    let mut fails = Vec::new();
    for (j, d) in [1e-5, -1e-5].into_iter().enumerate() {
        let spec = Spec {
            rate: RateLaw::Drift { per_s: d },
            ..Spec::new(Modu::PSK8, 2400.0, 20.0, 120.0, 240 + j as u64)
        };
        let rec = spec.build();
        let mut out = Vec::new();
        for eq in [true, false] {
            let mut p = spec.params(PllSpeed::Slow, 2400.0);
            p.eq.enabled = eq;
            let r = demod(&rec.signal, &p);
            let lost = rec.times.len() as i64 - r.symbols.len() as i64;
            let n = r.symbols.len();
            let dev = dev_in(&r, (7.0 * 2400.0) as usize, n, |k| rec.rate_at(k));
            println!(
                "{d:+e}/s eq {eq}: MER {:.2}, lost {lost}, |shown - truth| {dev:.3}",
                r.stats.mer_db
            );
            out.push((r.stats.mer_db, lost, dev));
        }
        let ((m1, _, _), (m0, l0, d0)) = (out[0], out[1]);
        if l0.abs() > 2 || m0 < m1 - 0.5 || d0 > 1e-5 * 65536.0 + 0.05 {
            fails.push(format!(
                "{d:+e}/s: no eq MER {m0:.2} (eq {m1:.2}), lost {l0}, BR dev {d0:.3}"
            ));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}
