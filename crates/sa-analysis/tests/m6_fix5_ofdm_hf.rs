//! Real-HF-like OFDM (the user's f.wav: 6000 Hz, 20 channels on every other bin, LU 107.52 /
//! LG 26.88, Br 44.6435 Bd, a pilot on the lowest channel, π/4-DQPSK) with two-path fading,
//! 12 dB, a preamble of tones before the OFDM and noise after it, analysed with the H band
//! 250…2550 Hz:
//! * Find CT ranks the true LU first with 40 and with 600 symbols (the integer-LS fold of 600
//!   symbols drifted by ≈ 240 samples and lost the triangle), also with 0.3 s or all 1.5 s
//!   of the preamble in the 600 symbols;
//! * the stability of the triangle is judged at the exact LS (stable), not at Find CT's
//!   integer LS (where it drifts);
//! * ADP gives the same K (snapped 1/4), LU and offset with and without the H band (the
//!   user's record lost its K snap with the H band: a systematic LU term was scaled by the 4σ
//!   coverage factor; checked on the record itself, see the report of fix5).

use std::f64::consts::{PI, TAU};

use sa_analysis::ofdm::{self, CtParams, OfdmAdpParams};
use sa_core::{Selection, Signal};
use sa_dsp::no_progress;
use sa_gen::Rng;

const SR: f64 = 6000.0;
const BR: f64 = 44.6435;
/// At the modem's rate Fd = 160·Br: LU 128, LG 32 (K = 1/4).
const LU_D: f64 = 128.0;
const LG_D: f64 = 32.0;
/// Frequency offset of the whole signal, Hz.
const OFFSET: f64 = -0.5;
/// Preamble (tones) and tail (noise only), seconds.
const PRE: f64 = 1.5;
const TAIL: f64 = 0.6;
/// OFDM symbols.
const SYMBOLS: usize = 640;

fn fd() -> f64 {
    (LU_D + LG_D) * BR
}

/// Exact LU / LS at SR.
fn lu_ls() -> (f64, f64) {
    let r = SR / fd();
    (LU_D * r, (LU_D + LG_D) * r)
}

/// The signal (real, at SR) and the first sample of the OFDM.
fn signal(seed: u64, snr_db: f64) -> (Signal, usize) {
    let shift = fd() / LU_D;
    let bins: Vec<f64> = (0..20).map(|c| 6.0 + 2.0 * c as f64).collect();
    let mut rng = Rng::new(seed);
    // π/4-DQPSK states; channel 0 is a pilot (boost √2).
    let mut state = vec![0.0f64; bins.len()];
    let t_sym = (LU_D + LG_D) / fd();
    let t_cp = LG_D / fd();
    let pre = (PRE * SR) as usize;
    let n_ofdm = (SYMBOLS as f64 * t_sym * SR).floor() as usize;
    let n = pre + n_ofdm + (TAIL * SR) as usize;
    let mut x = vec![0.0f64; n];
    // Preamble: two tones (as the modem's tuning tones), 20 ms ramps.
    for (i, v) in x.iter_mut().enumerate().take(pre) {
        let t = i as f64 / SR;
        let ramp = (t / 0.02).min((PRE - t) / 0.02).clamp(0.0, 1.0);
        *v = 0.5 * ramp * ((TAU * 800.0 * t).sin() + (TAU * 1650.0 * t).sin());
    }
    // OFDM, synthesised in continuous time (exact at SR ≠ Fd), with two-path fading: a second
    // path 1.2 ms later whose relative phase turns at 0.25 Hz (selective, slowly moving
    // notches), and a slow common amplitude fade.
    let (tau, nu, a2) = (1.2e-3, 0.25, 0.6);
    for k in 0..SYMBOLS {
        let vals: Vec<(f64, f64)> = bins
            .iter()
            .enumerate()
            .map(|(c, _)| {
                if c == 0 {
                    (2f64.sqrt(), 0.0)
                } else {
                    let step = (2.0 * (rng.next_u64() % 4) as f64 + 1.0) * PI / 4.0;
                    state[c] += step;
                    (1.0, state[c])
                }
            })
            .collect();
        let t0 = k as f64 * t_sym;
        let i0 = (t0 * SR).ceil() as usize;
        let i1 = (((k + 1) as f64 * t_sym) * SR).ceil() as usize;
        for i in i0..i1.min(n_ofdm) {
            let t = i as f64 / SR;
            let tu = t - t0 - t_cp;
            let fade = 1.0 + 0.3 * (TAU * 0.07 * t).sin();
            let mut v = 0.0;
            for (b, (a, ph)) in bins.iter().zip(&vals) {
                let f = b * shift + OFFSET;
                let h_ph = TAU * (nu * t) - TAU * f * tau;
                let (hr, hi) = (1.0 + a2 * h_ph.cos(), a2 * h_ph.sin());
                let arg = TAU * f * tu + ph;
                let (s, c) = arg.sin_cos();
                v += a * (hr * c - hi * s);
            }
            x[pre + i] = 0.08 * fade * v;
        }
    }
    // Noise at `snr_db` relative to the OFDM part, over the whole record.
    let p_ofdm = x[pre..pre + n_ofdm].iter().map(|v| v * v).sum::<f64>() / n_ofdm as f64;
    let rms = (p_ofdm / 10f64.powf(snr_db / 10.0)).sqrt();
    let mut nr = Rng::new(seed + 1000);
    let y: Vec<f32> = x.iter().map(|v| (v + rms * nr.gaussian()) as f32).collect();
    (Signal::new(y.into(), SR, "hf"), pre)
}

/// The analysed fragment: from `before` samples ahead of the OFDM (preamble, as a
/// hand-placed V marker) to the end (the tail included), H band 250…2550 Hz.
fn prepared_from(seed: u64, before: usize, band: bool) -> ofdm::Prepared {
    let (s, pre) = signal(seed, 12.0);
    let mut sel = Selection::default().with_time(pre - before, s.info.len);
    if band {
        sel = sel.with_freq(250.0, 2550.0);
    }
    ofdm::prepare(&s, &sel, &no_progress).unwrap()
}

/// As the user's V marker: about two symbols before the OFDM.
fn prepared(seed: u64, band: bool) -> ofdm::Prepared {
    prepared_from(seed, 300, band)
}

fn true_pair(lu: usize, lg: usize) -> bool {
    let (lu_t, ls_t) = lu_ls();
    (lu as f64 - lu_t).abs() < 1.0 && (lg as f64 - (ls_t - lu_t)).abs() < 1.5
}

/// Find CT from `start` with `symbols` symbols: the true pair is first, clearly ahead of the
/// best other one, with its fractional LS.
fn assert_ranked_first(pr: &ofdm::Prepared, start: usize, symbols: usize, tag: &str) {
    let p = CtParams {
        symbols,
        start,
        ..CtParams::default()
    };
    let r = ofdm::find_ct(&pr.z, pr.sr, &p, &no_progress).unwrap();
    let c = r.candidates[0];
    let top: Vec<_> = r
        .candidates
        .iter()
        .take(4)
        .map(|c| (c.lu, c.lg, c.am))
        .collect();
    assert!(true_pair(c.lu, c.lg), "{tag}: {top:?}");
    // The other integer neighbour of the fractional LU may follow; any other pair is far
    // behind.
    let other = r
        .candidates
        .iter()
        .find(|d| !true_pair(d.lu, d.lg))
        .map_or(0.0, |d| d.am);
    assert!(c.am > 1.8 * other, "{tag}: {top:?}");
    let (_, ls_t) = lu_ls();
    let tol = if symbols > 100 { 0.02 } else { 0.1 };
    assert!(
        (c.ls_frac - ls_t).abs() < tol,
        "{tag}: LS {} vs {ls_t}",
        c.ls_frac
    );
}

#[test]
fn find_ct_ranks_the_true_lu_first_with_40_and_600_symbols() {
    for seed in [1, 2] {
        // V marker two symbols ahead of the OFDM; 600 symbols reach the tail.
        let pr = prepared(seed, true);
        for symbols in [40, 600] {
            assert_ranked_first(&pr, 0, symbols, &format!("seed {seed}, {symbols} symbols"));
        }
        // V marker 0.3 s into the preamble (13 symbols of tones): 600 symbols from the
        // marker, 40 from inside the OFDM (Find CT's start).
        let pr = prepared_from(seed, 1800, true);
        assert_ranked_first(&pr, 0, 600, &format!("seed {seed}, preamble, 600 symbols"));
        assert_ranked_first(
            &pr,
            2100,
            40,
            &format!("seed {seed}, preamble, 40 from 2100"),
        );
        // The whole record, 1.5 s of preamble included (≈ 11 % of 600 symbols): the ACF of
        // the second half supplies the LU, the block-averaged first refinement stage the LS.
        let pr = prepared_from(seed, (PRE * SR) as usize, true);
        assert_ranked_first(
            &pr,
            0,
            600,
            &format!("seed {seed}, whole record, 600 symbols"),
        );
    }
}

#[test]
fn stability_is_judged_at_the_exact_ls() {
    let pr = prepared(3, true);
    let r = ofdm::find_ct(&pr.z, pr.sr, &CtParams::default(), &no_progress).unwrap();
    // From inside the OFDM (the fragment starts ≈ 2 symbols ahead of it).
    let c = r.candidates[0];
    assert!(true_pair(c.lu, c.lg), "{c:?}");
    let (s, from_adp) = ofdm::adp::candidate_stability(
        &pr.z, pr.sr, pr.real, pr.band, c.lu, c.lg, c.ls_frac, 3000, 40,
    )
    .unwrap();
    assert!(from_adp);
    let (_, ls_t) = lu_ls();
    assert!((s.ls - ls_t).abs() < 0.01, "{s:?}");
    assert!(s.stable, "{s:?}");
    // At the integer LS the triangle of 80 symbols drifts by ≈ 32 samples.
    let si = ofdm::ct::stability(&pr.z, c.lu, c.lg, c.ls as f64, 3000, 40).unwrap();
    assert!(!si.stable && si.spread > 3.0 * s.spread.max(1.0), "{si:?}");
}

/// Offset the CP estimator should report: the power-weighted Doppler centroid of the
/// two-path channel, `OFFSET + a²·ν/(1 + a²)` (a = 0.6, ν = 0.25 Hz), not the bare carrier.
fn effective_offset() -> f64 {
    let (a, nu) = (0.6f64, 0.25);
    OFFSET + a * a * nu / (1.0 + a * a)
}

/// The H band of the V × H selection must not cost the K snap. Seeds whose fit without the
/// H band edge channels differs from the fit over all channels by more than ≈ σ: 45bfa12
/// (one window `4·hypot(σ, lu_sys)` around the inner fit) refused the unique K = 1/4 here
/// (offset ±0.8…1.1 Hz instead of ±0.1 Hz).
#[test]
fn adp_agrees_with_and_without_the_h_band() {
    for seed in [2, 5, 7, 9] {
        let r: Vec<_> = [false, true]
            .into_iter()
            .map(|band| {
                let pr = prepared(seed, band);
                let (_, ls_t) = lu_ls();
                let mut p = OfdmAdpParams::new(107, 27);
                p.ls = Some(ls_t);
                p.band = pr.band;
                ofdm::ofdm_adp(&pr.z, pr.sr, pr.real, &p, &no_progress).unwrap()
            })
            .collect();
        let (lu_t, _) = lu_ls();
        for (a, band) in r.iter().zip([false, true]) {
            let tag = format!("seed {seed} band {band}");
            assert_eq!(a.k_frac, Some((1, 4)), "{tag}: {a:?}");
            assert!((a.lu_frac - lu_t).abs() < 0.01, "{tag}: {}", a.lu_frac);
            // U (k = 2) covers the error.
            let e = (a.offset_hz - effective_offset()).abs();
            assert!(
                e <= a.offset_unc_hz && a.offset_unc_hz < 0.2,
                "{tag}: {:+.4} ± {:.4} ({}), want {:+.4}",
                a.offset_hz,
                a.offset_unc_hz,
                a.offset_method,
                effective_offset()
            );
        }
        assert!(
            (r[0].offset_hz - r[1].offset_hz).abs() < r[0].offset_unc_hz.min(r[1].offset_unc_hz),
            "seed {seed}: {:+.4} vs {:+.4}",
            r[0].offset_hz,
            r[1].offset_hz
        );
    }
}
