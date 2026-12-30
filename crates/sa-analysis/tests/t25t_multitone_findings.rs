//! T-25 tester findings: requirement checks that FAIL on the reviewed branch (head 29d30f2).
//! Kept apart from `t25t_multitone_tester.rs` (which passes) so the lead can route them to
//! the developer; each test names the requirement text it checks.

mod t25_common;

use std::f64::consts::TAU;

use sa_analysis::multitone::Verdict;
use sa_core::{Samples, Selection};
use t25_common::*;

/// OFDM without a CP: `n` carriers on the 1/T grid, each keyed in phase (M-PSK) every
/// symbol, all on in every symbol.
fn ofdm_no_cp(sr: f64, br: f64, n: usize, first: f64, secs: f64, m: u64) -> Samples {
    let len = (sr * secs) as usize;
    let t = sr / br;
    let mut rng = sa_gen::Rng::new(9);
    let syms = (len as f64 / t).ceil() as usize + 1;
    let ph: Vec<Vec<f64>> = (0..syms)
        .map(|_| {
            (0..n)
                .map(|_| TAU / m as f64 * (rng.next_u64() % m) as f64)
                .collect()
        })
        .collect();
    let y: Vec<f32> = (0..len)
        .map(|i| {
            let k = (i as f64 / t) as usize;
            let v: f64 = (0..n)
                .map(|c| (TAU * (first + c as f64 * br) * i as f64 / sr + ph[k][c]).cos())
                .sum();
            (0.05 * v) as f32
        })
        .collect();
    sa_gen::add_awgn(&Samples::from(y), 25.0, 4)
}

/// T-25: "a verdict: …, all tones on (CP-OFDM / MT-63-like), …". Phase-keyed carriers on
/// every grid position (QPSK, no CP), CP-OFDM and the MT-63-like pseudo-OFDM should be
/// AllTonesOn. Observed: NoGrid ("noise-like", wrong Br 186.7 / 426.6 / 435.5) or, with
/// BPSK and an H band, SteadyTones at Br/2 with N doubled.
#[test]
fn all_tones_on_for_phase_keyed_carriers() {
    let mut got = Vec::new();
    let r = analyse(
        ofdm_no_cp(8000.0, 50.0, 16, 1000.0, 5.0, 4),
        8000.0,
        Selection::default(),
    );
    got.push(("QPSK no CP, auto band", r.verdict, r.br));
    let r = analyse(
        ofdm_no_cp(8000.0, 50.0, 16, 1000.0, 5.0, 2),
        8000.0,
        Selection::default().with_freq(950.0, 1800.0),
    );
    got.push(("BPSK no CP, H band", r.verdict, r.br));
    let p = sa_gen::OfdmParams::test2().with_duration(4.0);
    let r = analyse(
        sa_gen::add_awgn(&sa_gen::ofdm(&p), 25.0, 6),
        p.sample_rate,
        Selection::default(),
    );
    got.push(("CP-OFDM test2", r.verdict, r.br));
    let p = sa_gen::PseudoOfdmParams::mt63_like(5.0);
    let r = analyse(sa_gen::pseudo_ofdm(&p), 8000.0, Selection::default());
    got.push(("MT-63-like", r.verdict, r.br));
    let bad: Vec<_> = got
        .iter()
        .filter(|(_, v, _)| *v != Verdict::AllTonesOn)
        .collect();
    assert!(bad.is_empty(), "expected AllTonesOn, got {bad:?}");
}

/// T-25: "steady tones" is a verdict. A contiguous comb of steady tones on the 50 Hz grid
/// (also `sa gen multitone --active N:N`, every tone on all the time) is reported as
/// "No tone grid (noise-like) … check the band" instead (contrast < 8 dB: no off cells).
/// A sparse set of steady tones and a single tone do give SteadyTones.
#[test]
fn contiguous_steady_comb_is_steady_tones() {
    let tones: Vec<(f64, f64, f64)> = (0..6)
        .map(|c| (800.0 + 50.0 * c as f64, 0.1, c as f64))
        .collect();
    let x = sa_gen::multitone(8000.0, 40000, &tones);
    let r1 = analyse(sa_gen::add_awgn(&x, 30.0, 3), 8000.0, Selection::default());
    let p = grid(8000.0, 10, 1000.0, 50.0, (10, 10), 4.0);
    let r2 = analyse(samples(&p, Some(25.0)), 8000.0, Selection::default());
    assert!(
        r1.verdict == Verdict::SteadyTones && r2.verdict == Verdict::SteadyTones,
        "comb: {} (contrast {:.1} dB); K = N grid: {} (contrast {:.1} dB)",
        r1.verdict_text(),
        r1.contrast_db,
        r2.verdict_text(),
        r2.contrast_db
    );
}

/// T-25 "(no H: the occupied band)" at a high sample rate: a clean 16-tone grid at 400 /
/// 500 Bd in a 1 MHz I/Q record (20 dB full-band SNR) gets an automatic band ~6× wider than
/// the grid (e.g. 104.7…151.4 kHz for tones at 125.0…131.0 kHz), the boundary gain drops to
/// ≈ 1.8–2.0 and the grid is only "weak" (confidence 0.43–0.56) although Br and the matrix are
/// exact. The same grid with an H band, or at 100 / 250 kHz, is confident (1.00, boundary
/// gain ≈ 6).
#[test]
fn one_megahertz_auto_band_grid_is_confident() {
    let mut out = Vec::new();
    for (br, first) in [(400.0, 125_000.3), (500.0, 125_000.3), (400.0, 5_000.3)] {
        let mut p = grid(1.0e6, 16, first, br, (4, 4), 300.0 / br);
        p.complex = true;
        p.seed = 63;
        let q = sa_analysis::multitone::MultitoneParams {
            t_min_s: 0.001,
            ..Default::default()
        };
        let r = analyse_with(
            samples(&p, Some(20.0)),
            p.sample_rate,
            Selection::default(),
            &q,
        );
        check_grid(&p, &r, 1e-4);
        out.push((
            br,
            first,
            r.confident,
            r.confidence,
            r.boundary_gain,
            r.band,
        ));
    }
    assert!(
        out.iter().all(|o| o.2),
        "(Br, first tone, confident, confidence, boundary gain, auto band): {out:?}"
    );
}
