//! O-10/O-11: ADP on records with blocks that hold no CP triangle and on a wandering HF
//! channel (ANgazu's HFDVL segments: a preamble, a tone-comb end section and noise after
//! the burst biased Br; the timing and Doppler wander of the HF channel was not in the
//! stated uncertainties).

use sa_analysis::ofdm::{self, OfdmAdpParams, OfdmAdpResult};
use sa_core::{Samples, Selection, Signal};
use sa_dsp::no_progress;
use sa_gen::{OfdmParams, add_awgn};

const SR: f64 = 9600.0;

fn base(secs: f64, seed: u64) -> OfdmParams {
    let mut p = OfdmParams::hf_modem_like(SR).with_duration(secs);
    p.burst = None;
    p.seed = seed;
    p.amp = 0.2;
    p
}

fn real(s: Samples) -> Vec<f32> {
    match s {
        Samples::Real(v) => v.to_vec(),
        Samples::Complex(_) => unreachable!(),
    }
}

fn adp(x: Vec<f32>, snr: f64, seed: u64) -> OfdmAdpResult {
    let x = add_awgn(&Samples::Real(x.into()), snr, seed);
    let s = Signal::new(x, SR, "t");
    let pr = ofdm::prepare(&s, &Selection::default(), &no_progress).unwrap();
    let mut p = OfdmAdpParams::new(256, 64);
    p.ls = Some(320.0);
    p.band = pr.band;
    ofdm::ofdm_adp(&pr.z, pr.sr, pr.real, &p, &no_progress).unwrap()
}

/// A comb of steady tones without a CP (every other bin, 9…81, phase-continuous), `secs`
/// seconds at RMS `rms`.
fn comb(secs: f64, rms: f64) -> Vec<f32> {
    let n = (secs * SR) as usize;
    let bins: Vec<f64> = (9..=81).step_by(2).map(f64::from).collect();
    let a = rms * (2.0 / bins.len() as f64).sqrt();
    (0..n)
        .map(|i| {
            let t = i as f64 / SR;
            bins.iter()
                .enumerate()
                .map(|(j, b)| {
                    a * (std::f64::consts::TAU * b * 37.5 * t + 0.7 * (j * j) as f64).cos()
                })
                .sum::<f64>() as f32
        })
        .collect()
}

fn rms(x: &[f32]) -> f64 {
    (x.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / x.len() as f64).sqrt()
}

/// A tail of steady tones without a CP (its CP correlation is the same at every window
/// position, so its blocks' apex is anywhere) gives the same Br as the record without it,
/// and the tail is left out with a warning.
#[test]
fn cp_less_tone_comb_tail_does_not_move_br() {
    let x = real(sa_gen::ofdm(&base(18.0, 3)));
    let r0 = adp(x.clone(), 20.0, 5);
    let mut y = x.clone();
    y.extend(comb(6.0, 2.0 * rms(&x)));
    let r1 = adp(y, 20.0, 5);
    eprintln!(
        "without the tail {:.6} ± {:.2e}, with {:.6} ± {:.2e}; {:?}",
        r0.br, r0.br_uncertainty, r1.br, r1.br_uncertainty, r1.warnings
    );
    assert!((r0.br - 30.0).abs() < 3e-4, "{}", r0.br);
    assert!((r1.br - r0.br).abs() < 1e-4, "{} vs {}", r1.br, r0.br);
    assert!(
        r1.warnings
            .iter()
            .any(|w| w.contains("hold no CP triangle")),
        "{:?}",
        r1.warnings
    );
    assert!(
        (r1.offset_hz - r0.offset_hz).abs() < 0.05,
        "{} vs {}",
        r1.offset_hz,
        r0.offset_hz
    );
}

/// `x` delayed by `d(t) = amp·sin(2π·t/period)` samples, plus `step` samples over its last
/// third (cubic interpolation): the timing wander of an HF path, a section timed differently.
fn wander(x: &[f32], amp: f64, period: f64, step: f64) -> Vec<f32> {
    let at = |i: isize| x[i.clamp(0, x.len() as isize - 1) as usize] as f64;
    let n = x.len();
    (0..x.len())
        .map(|i| {
            let t = i as f64
                - amp * (std::f64::consts::TAU * i as f64 / SR / period).sin()
                - if 3 * i > 2 * n { step } else { 0.0 };
            let k = t.floor() as isize;
            let f = t - k as f64;
            let (p0, p1, p2, p3) = (at(k - 1), at(k), at(k + 1), at(k + 2));
            (p1 + 0.5
                * f
                * (p2 - p0
                    + f * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3 + f * (3.0 * (p1 - p2) + p3 - p0))))
                as f32
        })
        .collect()
}

/// A wandering HF channel (timing wander of ±3 samples over 9…14 s, Doppler wander of
/// ±0.3 Hz over 7…17 s; on seeds 5…8 the last third also 4 samples late): the stated Br
/// uncertainty (1σ) covers the error at 2σ, the offset uncertainty (k = 2) the error, on every
/// seed. (The fit's σ alone left the steps' errors at 2.0…3.0σ.)
#[test]
fn uncertainty_covers_hf_wander() {
    for seed in 1..=8u64 {
        let (dop_p, tim_p) =
            [(7.0, 9.0), (11.0, 10.0), (13.0, 14.0), (17.0, 11.0)][(seed % 4) as usize];
        let mut p = base(24.0, seed);
        p.wander = (0.3, dop_p);
        p.offset_hz = 4.0;
        let x = wander(
            &real(sa_gen::ofdm(&p)),
            3.0,
            tim_p,
            if seed > 4 { 4.0 } else { 0.0 },
        );
        let r = adp(x, 15.0, seed + 10);
        // The mean offset over the record: 4 Hz + the mean of the wander.
        let n = 24.0 * SR;
        let mean_w = (0..n as usize)
            .map(|i| (std::f64::consts::TAU * i as f64 / SR / dop_p).sin())
            .sum::<f64>()
            * 0.3
            / n;
        let want = 4.0 + mean_w;
        let off = r.offset_hz - want;
        let off = off - 37.5 * (off / 37.5).round();
        eprintln!(
            "seed {seed}: Br {:.6} ± {:.2e} ({:.2}σ), offset {:+.4} ± {:.4} (want {want:.4})",
            r.br,
            r.br_uncertainty,
            (r.br - 30.0) / r.br_uncertainty,
            r.offset_hz,
            r.offset_unc_hz
        );
        assert!(
            (r.br - 30.0).abs() <= 2.0 * r.br_uncertainty,
            "seed {seed}: Br {} ± {:e}",
            r.br,
            r.br_uncertainty
        );
        assert!(
            off.abs() <= r.offset_unc_hz,
            "seed {seed}: {off} vs ± {}",
            r.offset_unc_hz
        );
    }
}

/// ADP of `p` (LU / LG known) after noise at `snr` dB: (result, blocks left out, blocks).
fn adp_of(p: &OfdmParams, snr: f64, seed: u64) -> (OfdmAdpResult, usize, usize) {
    let x = add_awgn(&sa_gen::ofdm(p), snr, seed);
    let s = Signal::new(x, p.sample_rate, "t");
    let pr = ofdm::prepare(&s, &Selection::default(), &no_progress).unwrap();
    // Lengths at the record's rate (SR ≠ Fd: LU / LG rounded, LS fractional).
    let sc = p.sample_rate / p.fd;
    let mut a = OfdmAdpParams::new(
        (p.lu as f64 * sc).round() as usize,
        (p.lg as f64 * sc).round() as usize,
    );
    a.ls = Some(p.ls() as f64 * sc);
    a.band = pr.band;
    let r = ofdm::ofdm_adp(&pr.z, pr.sr, pr.real, &a, &no_progress).unwrap();
    let (out, all) = r
        .warnings
        .iter()
        .find(|w| w.contains("hold no CP triangle"))
        .and_then(|w| {
            let mut it = w.split_whitespace();
            let n: usize = it.next()?.parse().ok()?;
            let m: usize = it.nth(1)?.parse().ok()?;
            Some((n, m))
        })
        .unwrap_or((0, 0));
    (r, out, all)
}

/// A CP almost as long as the useful part (K = 7/8, 8/9: the triangle's plateau covers most
/// of the symbol) is not taken for a block without a CP triangle: no block is left out, at
/// 30 and 10 dB, at SR 8000 Hz ≠ Fd 7200 Hz and at Fd, and Br / the offset are as accurate as
/// the goldens require.
#[test]
fn long_cp_blocks_are_kept() {
    let mut k89 = OfdmParams::cis12(8000.0).with_duration(20.0);
    k89.lg = 32;
    let mut k78 = OfdmParams::cis12(8000.0).with_duration(20.0);
    (k78.lu, k78.lg) = (64, 56);
    let mut k89_fd = k89.clone();
    k89_fd.sample_rate = k89.fd;
    for (tag, p) in [("K 8/9", &k89), ("K 8/9 at Fd", &k89_fd), ("K 7/8", &k78)] {
        for snr in [30.0, 10.0] {
            let (r, out, all) = adp_of(p, snr, 7);
            eprintln!(
                "{tag} {snr} dB: Br {:.7} ± {:.2e} (want {:.7}), offset {:+.5} ± {:.5}, \
                 left out {out}/{all}",
                r.br,
                r.br_uncertainty,
                p.br(),
                r.offset_hz,
                r.offset_unc_hz
            );
            assert_eq!(out, 0, "{tag} {snr} dB: {:?}", r.warnings);
            assert!(
                (r.br / p.br() - 1.0).abs() < 1e-5,
                "{tag} {snr} dB: {}",
                r.br
            );
            assert!(
                r.offset_hz.abs() <= r.offset_unc_hz.max(0.01),
                "{tag} {snr} dB"
            );
        }
    }
}

/// At 0 dB SNR few blocks of a continuous OFDM record are taken for blocks without a CP
/// triangle (at most 10 %).
#[test]
fn few_blocks_left_out_at_0_db() {
    for seed in 1..=3u64 {
        let p = base(24.0, seed);
        let (r, out, all) = adp_of(&p, 0.0, seed + 20);
        eprintln!(
            "seed {seed}: Br {:.6} ± {:.2e}, left out {out}/{all}",
            r.br, r.br_uncertainty
        );
        assert!(out * 10 <= all.max(1), "seed {seed}: {:?}", r.warnings);
        assert!(
            (r.br - 30.0).abs() <= 3.0 * r.br_uncertainty.max(1e-5),
            "seed {seed}: {}",
            r.br
        );
    }
}
