//! M6 fix round 2: LU/LS snapping must not pick wrong fractions (TANDEM K 59/256 and a
//! non-simple K at SR ≠ Fd, 20 / 10 dB, several seeds), and the channel count / band with H
//! markers at 10 dB (MIL-39, WinDRM, TANDEM).
//! Fix round 3: channels cut by the H band edge, channels wrapping around ±SR/2 of a complex
//! record, the fine offset lattice.

use sa_analysis::ofdm::{self, CtParams, OfdmAdpParams, Prepared};
use sa_core::{Selection, Signal};
use sa_dsp::no_progress;
use sa_gen::{OfdmModulation, OfdmParams, add_awgn};

fn wrap(x: f64, p: f64) -> f64 {
    let r = x.rem_euclid(p);
    if r > p / 2.0 { r - p } else { r }
}

fn tandem(fd: f64, sr: f64) -> OfdmParams {
    let mut p = OfdmParams::test2();
    p.fd = fd;
    p.lu = 256;
    p.lg = 59;
    p.channels = 40;
    p.first_bin = 20;
    p.modulation = OfdmModulation::Qpsk;
    p.sample_rate = sr;
    p.offset_hz = 5.3;
    p.with_duration(20.0)
}

/// Find CT → ADP on the record; returns the ADP result and the truth's ratio LU/LS.
fn run(p: &OfdmParams, snr: f64, seed: u64, band: Option<(f64, f64)>) -> ofdm::OfdmAdpResult {
    let x = add_awgn(&sa_gen::ofdm(p), snr, seed);
    let s = Signal::new(x, p.sample_rate, "t");
    let mut sel = Selection::default();
    if let Some((a, b)) = band {
        sel = sel.with_freq(a, b);
    }
    let pr: Prepared = ofdm::prepare(&s, &sel, &no_progress).unwrap();
    let r = ofdm::find_ct(&pr.z, pr.sr, &CtParams::default(), &no_progress).unwrap();
    let ls_exp = p.ls() as f64 * p.sample_rate / p.fd;
    let c = r
        .candidates
        .iter()
        .take(5)
        .find(|c| (c.ls as f64 - ls_exp).abs() <= 1.01)
        .copied()
        .unwrap_or(r.candidates[0]);
    let mut ap = OfdmAdpParams::new(c.lu, c.lg);
    ap.ls = Some(c.ls as f64);
    ap.band = pr.band;
    ofdm::ofdm_adp(&pr.z, pr.sr, pr.real, &ap, &no_progress).unwrap()
}

/// Review round 2, #1: TANDEM (LU/LS = 256/315, a Magic K but with a large denominator) at
/// SR ≠ Fd must not be snapped to a wrong simple fraction; a snap, if any, is the true one.
/// Offset error ≤ 0.1 Hz at 20 dB; at 10 dB within the reported k = 2 uncertainty and
/// ≤ 0.15 Hz. Without a snap the offset is the CP value (the fine lattice of K = 59/256 is
/// spaced Br/256 ≈ 0.1 Hz, finer than the CP uncertainty), limited by the LU noise:
/// `b_c·Shift·σ_LU/LU` ≈ 39.5 · 28.1 Hz · 0.013 / 284 ≈ 0.05 Hz (1σ) at 10 dB.
#[test]
fn tandem_sr_not_fd_no_wrong_snap() {
    let mut worst = (0.0f64, 0.0f64);
    for (fd, sr) in [(7200.0, 8000.0), (8000.0, 7500.0)] {
        for snr in [20.0, 10.0] {
            for seed in [1u64, 2, 3] {
                let p = tandem(fd, sr);
                let a = run(&p, snr, seed, None);
                let err = wrap(a.offset_hz - p.offset_hz, p.shift()).abs();
                eprintln!(
                    "TANDEM Fd {fd} SR {sr} {snr} dB seed {seed}: k_frac {:?} LU {:.4} (true \
                     {:.4}) offset err {err:.4} Hz, channels {}",
                    a.k_frac,
                    a.lu_frac,
                    256.0 * sr / fd,
                    a.channels
                );
                if let Some(k) = a.k_frac {
                    assert_eq!(k, (59, 256), "wrong snap");
                }
                assert_eq!(a.channels, 40);
                if snr < 15.0 {
                    assert!(
                        err <= a.offset_unc_hz,
                        "10 dB seed {seed}: err {err} > unc {}",
                        a.offset_unc_hz
                    );
                }
                let i = usize::from(snr < 15.0);
                if i == 0 {
                    worst.0 = worst.0.max(err);
                } else {
                    worst.1 = worst.1.max(err);
                }
            }
        }
    }
    eprintln!(
        "TANDEM worst offset error: 20 dB {:.4} Hz, 10 dB {:.4} Hz",
        worst.0, worst.1
    );
    assert!(worst.0 <= 0.1, "20 dB: {}", worst.0);
    assert!(worst.1 <= 0.15, "10 dB: {}", worst.1);
}

/// A K that is neither magic nor a simple fraction (LU 200 / LG 37, LU/LS = 200/237) at
/// SR ≠ Fd: never snapped to another fraction.
#[test]
fn non_simple_k_is_not_snapped_wrongly() {
    for snr in [20.0, 10.0] {
        for seed in [4u64, 5] {
            let mut p = OfdmParams::test2();
            p.fd = 8000.0;
            p.lu = 200;
            p.lg = 37;
            p.channels = 50;
            p.first_bin = 15;
            p.modulation = OfdmModulation::Qpsk;
            p.sample_rate = 7000.0;
            p.offset_hz = -3.1;
            let p = p.with_duration(20.0);
            let a = run(&p, snr, seed, None);
            let err = wrap(a.offset_hz - p.offset_hz, p.shift()).abs();
            eprintln!(
                "K 37/200 {snr} dB seed {seed}: k_frac {:?} LU {:.4} (true {:.4}) offset err \
                 {err:.4} Hz",
                a.k_frac,
                a.lu_frac,
                200.0 * 7000.0 / 8000.0
            );
            assert!(a.k_frac.is_none_or(|k| k == (37, 200)), "{:?}", a.k_frac);
            assert!(err <= 0.1, "{err}");
        }
    }
}

/// Review round 2, #2: with H markers around the signal at 10 dB, the empty in-band bins and
/// the analytic filter's stop band are not channels; the channel band lies inside the H band.
#[test]
fn channel_count_with_h_band_at_10db() {
    let cases: Vec<(&str, OfdmParams, (f64, f64))> = vec![
        (
            "MIL-39",
            OfdmParams::mil39(8000.0).with_duration(20.0),
            (200.0, 3000.0),
        ),
        (
            "WinDRM",
            OfdmParams::windrm(8000.0).with_duration(20.0),
            (200.0, 2900.0),
        ),
        ("TANDEM", tandem(8000.0, 7500.0), (400.0, 2400.0)),
    ];
    for (name, p, band) in cases {
        let a = run(&p, 10.0, 11, Some(band));
        eprintln!(
            "{name} H {band:?} 10 dB: channels {} bins {}..{} band {:.1}..{:.1} Hz offset {:+.4}",
            a.channels, a.first_bin, a.last_bin, a.band_hz.0, a.band_hz.1, a.offset_hz
        );
        assert_eq!(a.channels, p.channels, "{name}");
        assert!(a.band_hz.0 >= band.0 && a.band_hz.1 <= band.1, "{name}");
        let lo = p.channel_freq(0) + p.offset_hz;
        let hi = p.channel_freq(p.channels - 1) + p.offset_hz;
        assert!(
            (a.band_hz.0 - lo).abs() < 1.0 && (a.band_hz.1 - hi).abs() < 1.0,
            "{name}"
        );
        let err = wrap(a.offset_hz - p.offset_hz, p.shift()).abs();
        assert!(err <= 0.1, "{name}: offset err {err}");
    }
}

/// The k = 2 uncertainty of the refined offset covers the true error in ≥ 90 % of a seed
/// sweep (real records, 10 dB; CIS-12 and MIL-39 at 8000 Hz, test2 at Fd).
#[test]
fn fine_offset_uncertainty_coverage() {
    let mut covered = 0;
    let mut total = 0;
    type Mk = (&'static str, fn() -> OfdmParams);
    let mks: [Mk; 3] = [
        ("CIS-12", || {
            let mut p = OfdmParams::cis12(8000.0).with_duration(20.0);
            p.offset_hz = 22.0018;
            p
        }),
        ("MIL-39", || {
            let mut p = OfdmParams::mil39(8000.0).with_duration(20.0);
            p.offset_hz = -4.1;
            p
        }),
        ("test2", || {
            let mut p = OfdmParams::test2().with_duration(20.0);
            p.offset_hz = -9.5;
            p
        }),
    ];
    for (name, mk) in mks {
        for seed in 0..10u64 {
            let mut p = mk();
            p.seed = 300 + seed;
            let a = run(&p, 10.0, 900 + seed, None);
            let err = wrap(a.offset_hz - p.offset_hz, p.shift()).abs();
            total += 1;
            if err <= a.offset_unc_hz {
                covered += 1;
            }
            eprintln!(
                "{name} seed {seed}: err {err:.4} Hz, ± {:.4} (k = 2, {}), LU {:.4} integer {} \
                 | Br err/unc {:.2}",
                a.offset_unc_hz,
                a.offset_method,
                a.lu_frac,
                a.lu_integer,
                (a.br - p.br()) / a.br_uncertainty
            );
        }
    }
    eprintln!("coverage {covered}/{total}");
    assert!(
        covered as f64 >= 0.9 * total as f64,
        "coverage {covered}/{total}"
    );
}

/// Review round 3, #1: real records at SR ≠ Fd with an off-grid modem carrier (n = 3 bins +
/// δ, so the fine stage is rejected and the CP value is used) and the H band ±2.5 bins around
/// the channels: the coarse offset error is within its reported k = 2 uncertainty and
/// ≤ 0.1 Hz at 20 dB.
#[test]
fn coarse_offset_off_grid_carrier_sr_not_fd() {
    let mut tandem = OfdmParams::test2();
    tandem.fd = 7200.0;
    tandem.lu = 256;
    tandem.lg = 59;
    tandem.channels = 40;
    tandem.first_bin = 20;
    tandem.modulation = OfdmModulation::Qpsk;
    let presets = [
        ("WinDRM", OfdmParams::windrm(8000.0)),
        ("MIL-39", OfdmParams::mil39(8000.0)),
        ("TANDEM", tandem),
        ("CIS-12", OfdmParams::cis12(8000.0)),
    ];
    let mut fails = Vec::new();
    let mut n_ok = 0;
    let mut n = 0;
    for (name, base) in presets {
        for snr in [None, Some(20.0)] {
            for seed in [1u64, 2, 3] {
                let mut p = base.clone();
                p.sample_rate = 8000.0;
                p.seed = seed;
                p.offset_hz = 3.0 * p.shift() + 0.37 * p.shift();
                let p = p.with_duration(20.0);
                let mut x = sa_gen::ofdm(&p);
                if let Some(s) = snr {
                    x = add_awgn(&x, s, 50 + seed);
                }
                let s = Signal::new(x, 8000.0, "t");
                let lo = p.channel_freq(0) + p.offset_hz - 2.5 * p.shift();
                let hi = p.channel_freq(p.channels - 1) + p.offset_hz + 2.5 * p.shift();
                let pr = ofdm::prepare(&s, &Selection::default().with_freq(lo, hi), &no_progress)
                    .unwrap();
                let r = ofdm::find_ct(&pr.z, pr.sr, &CtParams::default(), &no_progress).unwrap();
                let c = r.candidates[0];
                let mut ap = OfdmAdpParams::new(c.lu, c.lg);
                ap.ls = Some(c.ls as f64);
                ap.band = pr.band;
                let a = ofdm::ofdm_adp(&pr.z, pr.sr, pr.real, &ap, &no_progress).unwrap();
                let err = wrap(a.offset_hz - p.offset_hz, p.shift());
                eprintln!(
                    "{name} {snr:?} seed {seed}: err {err:+.4} ± {:.4} ({}), LU {:.5} (true {:.5})",
                    a.offset_unc_hz,
                    a.offset_method,
                    a.lu_frac,
                    p.lu as f64 * 8000.0 / p.fd
                );
                n += 1;
                if err.abs() <= a.offset_unc_hz {
                    n_ok += 1;
                }
                if snr.is_some() && err.abs() > 0.1 {
                    fails.push(format!("{name} seed {seed}: err {err:.4} > 0.1"));
                }
            }
        }
    }
    eprintln!("covered {n_ok}/{n}");
    assert!(n_ok as f64 >= 0.9 * n as f64, "covered {n_ok}/{n}");
    assert!(fails.is_empty(), "{fails:?}");
}

/// Review round 3, #2: TANDEM-like (LU/LS 256/315) at 8000 Hz with an off-grid carrier
/// (n = 5) at 10 dB must not snap to a simpler fraction lying in the same window (e.g. 13/16).
#[test]
fn tandem_n5_10db_no_ambiguous_snap() {
    for seed in [1u64, 2, 3, 4] {
        let mut p = tandem(7200.0, 8000.0);
        p.seed = seed;
        p.offset_hz = 5.0 * p.shift() + 0.37 * p.shift();
        let a = run(&p, 10.0, 70 + seed, None);
        let err = wrap(a.offset_hz - p.offset_hz, p.shift());
        eprintln!(
            "TANDEM n=5 10 dB seed {seed}: k_frac {:?} LU {:.4} err {err:+.4} ± {:.4} ({})",
            a.k_frac, a.lu_frac, a.offset_unc_hz, a.offset_method
        );
        assert!(a.k_frac.is_none_or(|k| k == (59, 256)), "{:?}", a.k_frac);
        assert!(err.abs() <= a.offset_unc_hz.max(0.1), "{err}");
    }
}

fn add(a: &sa_core::Samples, b: &sa_core::Samples) -> sa_core::Samples {
    match (a, b) {
        (sa_core::Samples::Real(x), sa_core::Samples::Real(y)) => x
            .iter()
            .zip(y.iter())
            .map(|(p, q)| p + q)
            .collect::<Vec<f32>>()
            .into(),
        _ => panic!("real expected"),
    }
}

fn top3(x: sa_core::Samples, sr: f64) -> Vec<(usize, usize, f64)> {
    let s = Signal::new(x, sr, "t");
    let pr = ofdm::prepare(&s, &Selection::default(), &no_progress).unwrap();
    let r = ofdm::find_ct(&pr.z, pr.sr, &CtParams::default(), &no_progress).unwrap();
    r.candidates
        .iter()
        .take(3)
        .map(|c| (c.lu, c.lg, c.am))
        .collect()
}

/// Review round 3, #4: a strong CW tone in the band does not hide the triangle (it is
/// removed before the search), and an OFDM with only even bins (periodic with LU/2) is not
/// penalized by the single-carrier shape check.
#[test]
fn tone_in_band_and_even_bins() {
    let p = OfdmParams::test2().with_duration(10.0);
    let x = add_awgn(&sa_gen::ofdm(&p), 20.0, 3);
    let clean = top3(x.clone(), 6400.0)[0];
    for amp in [0.35, 0.7] {
        let t = sa_gen::tone(6400.0, x.len(), 1530.0, amp, 0.0);
        let r = top3(add(&x, &t), 6400.0);
        eprintln!("tone amp {amp}: {r:?} (clean {clean:?})");
        assert_eq!((r[0].0, r[0].1), (80, 16));
        assert!(r[0].2 > 0.8 * clean.2, "{r:?}");
    }
    let mut q = OfdmParams::test2();
    q.lu = 40;
    q.lg = 56;
    q.channels = 15;
    q.first_bin = 3;
    let r = top3(
        add_awgn(&sa_gen::ofdm(&q.with_duration(10.0)), 20.0, 4),
        6400.0,
    );
    eprintln!("even bins: {r:?}");
    assert_eq!((r[0].0, r[0].1), (80, 16));
    assert!(r[0].2 > 0.6, "{r:?}");
}

/// Find CT stops in the final candidate refinement too.
#[test]
fn find_ct_cancels_in_refinement() {
    let p = OfdmParams::windrm(8000.0).with_duration(20.0);
    let x = add_awgn(&sa_gen::ofdm(&p), 20.0, 5);
    let s = Signal::new(x, 8000.0, "t");
    let pr = ofdm::prepare(&s, &Selection::default(), &no_progress).unwrap();
    // Stop at the very last report (after all LU candidates).
    let r = ofdm::find_ct(&pr.z, pr.sr, &CtParams::default(), &|f| {
        if f >= 1.0 {
            std::ops::ControlFlow::Break(())
        } else {
            std::ops::ControlFlow::Continue(())
        }
    });
    assert!(
        matches!(r, Err(sa_analysis::OpError::Cancelled)),
        "{:?}",
        r.err()
    );
}

/// Fix round 3 (tester B): CIS-12 (channels 800…3000 Hz) with H band 200–3000 Hz and an
/// offset of +71…+80 Hz: the top channel, up to 0.4 bin outside the band, is mostly cut by
/// the band filter (−10…−13 dB) but still counts (edge-bin loss correction); the offset comes
/// from the fine stage. (At +88 Hz, 0.44 bin outside, 10 dB, seed 3 counted 11 channels.)
#[test]
fn cis12_channel_cut_by_h_band_edge() {
    for (off, snr, seed) in [(78.53, 20.0, 1u64), (71.3, 10.0, 8), (80.0, 10.0, 3)] {
        let mut p = OfdmParams::cis12(8000.0).with_duration(20.0);
        p.sample_rate = p.fd;
        p.seed = 300 + seed;
        p.offset_hz = off;
        let r = run(&p, snr, 900 + seed, Some((200.0, 3000.0)));
        assert_eq!(r.channels, 12, "off {off}: {} channels", r.channels);
        let e = wrap(r.offset_hz - off, p.shift()).abs();
        assert!(
            e <= 0.1 && e <= r.offset_unc_hz.max(0.01),
            "off {off}: err {e} ({r:?})"
        );
    }
}

/// Fix round 3: a complex record whose channels wrap around ±SR/2 (CIS-12 moved 5 bins up at
/// 8000 Hz: the top channel at 4026 Hz appears at −3974 Hz). The aliased channel is left out
/// of the CP fit and the channels' centre is taken across the wrap.
#[test]
fn complex_channels_wrapping_around_nyquist() {
    let mut p = OfdmParams::cis12(8000.0).with_duration(20.0);
    p.sample_rate = 8000.0;
    p.complex = true;
    let want = 0.13 * p.shift() + 0.7;
    p.offset_hz = want + 5.0 * p.shift();
    let r = run(&p, 10.0, 5, None);
    let e = wrap(r.offset_hz - want, p.shift()).abs();
    assert!(
        e <= 0.1,
        "err {e} ({} ± {}, {})",
        r.offset_hz,
        r.offset_unc_hz,
        r.offset_method
    );
    let ec = wrap(r.offset_coarse_hz - want, p.shift()).abs();
    assert!(
        ec <= r.offset_coarse_unc_hz,
        "coarse err {ec} > {}",
        r.offset_coarse_unc_hz
    );
}

// ---------------------------------------------------------------------------------------------
// Fix round 4: no confident wrong answers (snaps, K and lattice points only when unambiguous).
// ---------------------------------------------------------------------------------------------

/// ADP with the true (rounded) lengths on an H band ±2.5 bins around the channels; the carrier
/// (the modem's DC) `n` bins off the grid plus `frac`·Shift. Returns (error, result).
fn adp_off_grid(
    base: &OfdmParams,
    sr: f64,
    n: i64,
    frac: f64,
    snr: Option<f64>,
    seed: u64,
) -> (f64, ofdm::OfdmAdpResult) {
    let mut p = base.clone().with_duration(20.0);
    p.sample_rate = sr;
    let sh = p.shift();
    p.offset_hz = n as f64 * sh + frac * sh;
    p.seed = seed;
    let lo = p.channel_freq(0) + p.offset_hz;
    let hi = p.channel_freq(p.channels - 1) + p.offset_hz;
    let mut x = sa_gen::ofdm(&p);
    if let Some(s) = snr {
        x = add_awgn(&x, s, seed + 10);
    }
    let s = Signal::new(x, sr, "t");
    let sel = Selection::default().with_freq(
        (lo - 2.5 * sh).max(10.0),
        (hi + 2.5 * sh).min(sr / 2.0 - 10.0),
    );
    let pr = ofdm::prepare(&s, &sel, &no_progress).unwrap();
    let r = sr / p.fd;
    let (lu_t, ls_t) = (p.lu as f64 * r, p.ls() as f64 * r);
    let mut q = OfdmAdpParams::new(lu_t.round() as usize, (ls_t - lu_t).round() as usize);
    q.ls = Some(ls_t.round());
    q.band = pr.band;
    let a = ofdm::ofdm_adp(&pr.z, pr.sr, pr.real, &q, &no_progress).unwrap();
    (wrap(a.offset_hz - p.offset_hz, a.shift), a)
}

/// Review round 4, #1: TANDEM-like (LU 256, LG 59, Fd 7875 Hz) recorded at 8000 Hz: LS = 320
/// is an integer but LU = 260.063 is not. LU must not be snapped to 260 (K 3/13 would then be
/// taken as exact); the offset error stays within the reported uncertainty.
#[test]
fn integer_ls_with_fractional_lu_is_not_snapped() {
    let mut p = OfdmParams::mil39(8000.0);
    p.fd = 7875.0;
    p.lu = 256;
    p.lg = 59;
    p.channels = 40;
    p.first_bin = 12;
    p.modulation = OfdmModulation::Qpsk;
    for n in [0i64, 1, 3, 5] {
        for seed in 1..=4u64 {
            let (e, a) = adp_off_grid(&p, 8000.0, n, 0.37, Some(10.0), seed);
            assert!(
                a.k_frac.is_none_or(|k| k == (59, 256)),
                "n {n} seed {seed}: snapped to K {:?} (LU {})",
                a.k_frac,
                a.lu_frac
            );
            assert!(
                e.abs() <= a.offset_unc_hz,
                "n {n} seed {seed}: err {e:+.4} > unc {:.4} ({})",
                a.offset_unc_hz,
                a.offset_method
            );
        }
    }
}

/// Review round 4, #2: true K 21/79 (LU 158, LG 42, Fd 8000) at 7700 Hz, carrier 5 bins off
/// the grid: the nearby Magic K 17/64 must not be assumed exact.
#[test]
fn unsnapped_k_is_not_replaced_by_a_magic_k() {
    let mut p = OfdmParams::mil39(8000.0);
    p.fd = 8000.0;
    p.lu = 158;
    p.lg = 42;
    p.channels = 39;
    p.first_bin = 10;
    for snr in [None, Some(20.0)] {
        for seed in [1u64, 2] {
            let (e, a) = adp_off_grid(&p, 7700.0, 5, 0.37, snr, seed);
            assert!(a.k_frac.is_none_or(|k| k == (21, 79)), "K {:?}", a.k_frac);
            assert!(
                e.abs() <= a.offset_unc_hz,
                "{snr:?} seed {seed}: err {e:+.4} > unc {:.4} ({})",
                a.offset_unc_hz,
                a.offset_method
            );
        }
    }
}

/// Review round 4, #3/#4: the fine uncertainty covers carriers far off the grid (CIS-12 n = 3
/// clean, MIL-39 n = 8 at 20 dB), and a clean record at Fd reports at least 1e-5·Shift.
#[test]
fn fine_uncertainty_off_grid_and_floor() {
    for (p, sr, n, snr) in [
        (OfdmParams::cis12(8000.0), 8000.0, 3i64, None),
        (OfdmParams::mil39(8000.0), 8000.0, 8, Some(20.0)),
    ] {
        for (seed, frac) in [(1u64, 0.37), (2, -0.22)] {
            let (e, a) = adp_off_grid(&p, sr, n, frac, snr, seed);
            assert!(
                e.abs() <= a.offset_unc_hz,
                "n {n} seed {seed}: err {e:+.4} > unc {:.4} ({})",
                a.offset_unc_hz,
                a.offset_method
            );
        }
    }
    let p = OfdmParams::cis12(7200.0);
    let (e, a) = adp_off_grid(&p, 7200.0, 0, 0.37, None, 1);
    assert!(a.offset_unc_hz >= 1e-5 * a.shift, "unc {}", a.offset_unc_hz);
    assert!(a.offset_coarse_unc_hz >= 1e-5 * a.shift);
    assert!(
        e.abs() <= a.offset_unc_hz,
        "err {e} unc {}",
        a.offset_unc_hz
    );
}

/// Review round 5: a non-Magic K recorded at SR = n·Br (an integer LS with an integer-looking
/// LU, e.g. after resampling with a wrong List-of-K row): (a) K 33/128 at 200·Br (LU 159.006),
/// (b) K 61/256 at 343·Br (LU 276.997). An integer snap may be used but is not proven: K is
/// never reported as proven unless true, and the offset stays within its uncertainty.
#[test]
fn integer_snap_at_n_br_is_not_proven() {
    for (lu, lg, nbr) in [(128usize, 33usize, 200.0), (256, 61, 343.0)] {
        let mut p = OfdmParams::mil39(8000.0);
        p.fd = 8000.0;
        p.lu = lu;
        p.lg = lg;
        p.channels = 36;
        p.first_bin = 10;
        p.modulation = OfdmModulation::Qpsk;
        let sr = nbr * p.fd / (lu + lg) as f64;
        let true_k = ofdm::reduce(lg as u64, lu as u64);
        for n in [0i64, 3] {
            for snr in [None, Some(20.0)] {
                for (seed, frac) in [(1u64, 0.37), (2, -0.22)] {
                    let (e, a) = adp_off_grid(&p, sr, n, frac, snr, seed);
                    let tag = format!("K {lg}/{lu} n {n} {snr:?} seed {seed}");
                    assert!(
                        !a.k_frac_proven || a.k_frac == Some(true_k),
                        "{tag}: K {:?} reported as proven (LU {})",
                        a.k_frac,
                        a.lu_frac
                    );
                    assert!(
                        e.abs() <= a.offset_unc_hz,
                        "{tag}: err {e:+.4} > unc {:.4} ({}, K {:?})",
                        a.offset_unc_hz,
                        a.offset_method,
                        a.k_frac
                    );
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Fix round 7: modulation identification under fading / AGC, and pooled statistics.
// ---------------------------------------------------------------------------------------------

/// Gain envelope of a real record: none, a slow sine (1 + 0.5·sin 2π·0.3t), or Rayleigh
/// (|Σ of 8 paths|/√8, Doppler 0.5 Hz).
fn envelope(kind: &str, n: usize, sr: f64, seed: u64) -> Vec<f64> {
    let t = |i: usize| i as f64 / sr;
    match kind {
        "sine" => (0..n)
            .map(|i| 1.0 + 0.5 * (std::f64::consts::TAU * 0.3 * t(i)).sin())
            .collect(),
        "rayleigh" => {
            let mut rng = sa_gen::Rng::new(seed);
            let mut u = || (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
            let paths: Vec<(f64, f64)> = (0..8)
                .map(|_| {
                    let a = u() * std::f64::consts::TAU;
                    (0.5 * a.cos(), u() * std::f64::consts::TAU)
                })
                .collect();
            (0..n)
                .map(|i| {
                    let s: sa_dsp::fir::C64 = paths
                        .iter()
                        .map(|&(f, ph)| {
                            sa_dsp::fir::C64::from_polar(1.0, std::f64::consts::TAU * f * t(i) + ph)
                        })
                        .sum();
                    s.norm() / 8f64.sqrt()
                })
                .collect()
        }
        _ => vec![1.0; n],
    }
}

/// Channels of a real record through ADP with the true lengths (H band ±2.5 bins); `channel`
/// modifies the clean samples (fading, multipath) before the noise.
fn channels_of(
    p: &OfdmParams,
    channel: &dyn Fn(&[f32]) -> Vec<f32>,
    snr: Option<f64>,
    seed: u64,
) -> ofdm::ChannelAnalysis {
    channels_in_band(p, channel, snr, seed, 2.5).1
}

/// As [`channels_of`] with an H band `margin` bins around the channels; also the ADP result.
fn channels_in_band(
    p: &OfdmParams,
    channel: &dyn Fn(&[f32]) -> Vec<f32>,
    snr: Option<f64>,
    seed: u64,
    margin: f64,
) -> (ofdm::OfdmAdpResult, ofdm::ChannelAnalysis) {
    let sr = p.sample_rate;
    let sa_core::Samples::Real(x) = sa_gen::ofdm(p) else {
        panic!("real record expected")
    };
    let mut s: sa_core::Samples = channel(&x).into();
    if let Some(d) = snr {
        s = add_awgn(&s, d, seed + 3);
    }
    let sig = Signal::new(s, sr, "t");
    let sh = p.shift();
    let lo = p.channel_freq(0) + p.offset_hz;
    let hi = p.channel_freq(p.channels - 1) + p.offset_hz;
    let sel = Selection::default().with_freq(
        (lo - margin * sh).max(10.0),
        (hi + margin * sh).min(sr / 2.0 - 10.0),
    );
    let pr = ofdm::prepare(&sig, &sel, &no_progress).unwrap();
    let r = sr / p.fd;
    let (lu_t, ls_t) = (p.lu as f64 * r, p.ls() as f64 * r);
    let mut q = OfdmAdpParams::new(lu_t.round() as usize, (ls_t - lu_t).round() as usize);
    q.ls = Some(ls_t.round());
    q.band = pr.band;
    let a = ofdm::ofdm_adp(&pr.z, pr.sr, pr.real, &q, &no_progress).unwrap();
    let cp = ofdm::ChannelParams::from_adp(&a, pr.band);
    let ch = ofdm::analyze_channels(&pr.z, pr.sr, pr.real, &cp, &no_progress).unwrap();
    (a, ch)
}

fn fading_presets() -> Vec<(&'static str, OfdmParams)> {
    let mut wd = OfdmParams::windrm(8000.0).with_duration(20.0);
    wd.offset_hz = 7.0;
    let mut td = OfdmParams::mil39(8000.0);
    td.fd = 7875.0;
    td.lu = 256;
    td.lg = 59;
    td.channels = 40;
    td.first_bin = 12;
    td.modulation = OfdmModulation::Qpsk;
    let mut td = td.with_duration(20.0);
    td.offset_hz = 5.0;
    vec![("WinDRM", wd), ("TANDEM-like", td)]
}

/// Review round 7, #1: slow fading / AGC (sine 0.5 @ 0.3 Hz, Rayleigh 0.5 Hz) must not turn
/// QPSK into QAM: dominant QPSK, no channel labelled QAM, at clean / 20 / 10 dB.
#[test]
fn fading_qpsk_is_never_qam() {
    use sa_analysis::ofdm::channels::ChannelMod;
    for (name, p) in fading_presets() {
        for env in ["sine", "rayleigh"] {
            for snr in [None, Some(20.0), Some(10.0)] {
                let sr = p.sample_rate;
                let fade = |x: &[f32]| -> Vec<f32> {
                    let e = envelope(env, x.len(), sr, 1);
                    x.iter()
                        .zip(&e)
                        .map(|(v, g)| (*v as f64 * g) as f32)
                        .collect()
                };
                let ch = channels_of(&p, &fade, snr, 1);
                let qam = ch
                    .modulation
                    .iter()
                    .filter(|m| m.modulation == ChannelMod::Qam)
                    .count();
                let dm = ch.dominant_modulation();
                let mut ks: Vec<f64> = ch.modulation.iter().map(|m| m.kurtosis).collect();
                ks.retain(|k| k.is_finite());
                ks.sort_by(f64::total_cmp);
                eprintln!(
                    "{name} {env} {snr:?}: dominant {dm:?}, κ median {:.3}",
                    ks.get(ks.len() / 2).copied().unwrap_or(f64::NAN)
                );
                // TANDEM-like at SR ≠ Fd: K not proven, the rotation per symbol unknown → the
                // combined class; WinDRM (K = 1/4) is decided.
                assert!(
                    matches!(dm, Some(ChannelMod::Qpsk | ChannelMod::QpskOrPi4)),
                    "{name} {env} {snr:?}: {dm:?}"
                );
                assert_eq!(qam, 0, "{name} {env} {snr:?}: {qam} channels QAM");
            }
        }
    }
}

/// Review round 7, #1: frequency-selective fading (a second path 0.6× at a delay inside the
/// CP, its phase turning at 0.3 Hz): PSK or Unknown, never QAM.
#[test]
fn two_path_channel_is_psk_or_unknown() {
    use sa_analysis::ofdm::channels::ChannelMod;
    for (name, p) in fading_presets() {
        let delay = p.lg as f64 * p.sample_rate / p.fd / 3.0;
        for snr in [None, Some(20.0), Some(10.0)] {
            let sr = p.sample_rate;
            let two = |x: &[f32]| -> Vec<f32> {
                let d = delay.round() as usize;
                (0..x.len())
                    .map(|i| {
                        let g = 0.6 * (std::f64::consts::TAU * 0.3 * i as f64 / sr).cos();
                        let echo = if i >= d { x[i - d] as f64 } else { 0.0 };
                        (x[i] as f64 + g * echo) as f32
                    })
                    .collect()
            };
            let ch = channels_of(&p, &two, snr, 2);
            let dm = ch.dominant_modulation();
            eprintln!("{name} 2-path {snr:?}: dominant {dm:?}");
            assert!(
                matches!(
                    dm,
                    Some(
                        ChannelMod::Qpsk
                            | ChannelMod::Dqpsk
                            | ChannelMod::QpskOrPi4
                            | ChannelMod::DqpskOrPi4
                            | ChannelMod::Unknown
                    )
                ),
                "{name} 2-path {snr:?}: {dm:?}"
            );
            assert!(
                ch.modulation
                    .iter()
                    .all(|m| m.modulation != ChannelMod::Qam),
                "{name} 2-path {snr:?}: a channel labelled QAM"
            );
        }
    }
}

/// Review round 7, #3: a 10 s DRM (16-QAM) at 10 dB: single channels are often undecided,
/// the pooled statistics give QAM.
#[test]
fn drm_10s_10db_pooled_qam() {
    use sa_analysis::ofdm::channels::ChannelMod;
    for seed in [1u64, 2] {
        let mut d = OfdmParams::drm(12000.0).with_duration(10.0);
        d.seed = seed;
        d.offset_hz = 3.0;
        let ch = channels_of(&d, &|x: &[f32]| x.to_vec(), Some(10.0), seed);
        assert_eq!(
            ch.dominant_modulation(),
            Some(ChannelMod::Qam),
            "seed {seed}"
        );
    }
}

// ---------------------------------------------------------------------------------------------
// Fix round 8: carriers off the analysis grid, boosted pilots in a tight H band, non-OFDM.
// ---------------------------------------------------------------------------------------------

/// Review round 8, #1: the modem's carrier n = 0…7 bins off the analysis grid (+0.2 bin):
/// every channel then rotates by 2π·n·K per symbol. The class must be the true one or a
/// combined / Unknown class — never the other of QPSK and π/4-DQPSK. test2 at Fd (K proven,
/// ADP's lattice resolves m) is decided: π/4-DQPSK for every n.
#[test]
fn off_grid_carrier_never_flips_qpsk_and_pi4() {
    use sa_analysis::ofdm::channels::ChannelMod as M;
    let mut tandem = OfdmParams::mil39(8000.0);
    tandem.fd = 7875.0;
    tandem.lu = 256;
    tandem.lg = 59;
    tandem.channels = 40;
    tandem.first_bin = 12;
    tandem.modulation = OfdmModulation::Qpsk;
    let mil39 = OfdmParams::mil39(8000.0); // DQPSK
    let test2 = OfdmParams::test2(); // π/4-DQPSK at Fd
    let id = |x: &[f32]| x.to_vec();
    let qpsk_ok = [M::Qpsk, M::QpskOrPi4, M::Unknown];
    let dqpsk_ok = [M::Qpsk, M::Dqpsk, M::QpskOrPi4, M::DqpskOrPi4, M::Unknown];
    for n in 0..8i64 {
        for (name, base, ok) in [
            ("TANDEM-like QPSK", &tandem, &qpsk_ok[..]),
            ("MIL-39 DQPSK", &mil39, &dqpsk_ok[..]),
            ("test2 π/4-DQPSK", &test2, &[M::Pi4Dqpsk, M::Unknown][..]),
        ] {
            let mut p = base.clone().with_duration(20.0);
            p.offset_hz = (n as f64 + 0.2) * p.shift();
            let (a, ch) = channels_in_band(&p, &id, Some(20.0), 1, 2.5);
            let dm = ch.dominant_modulation();
            let bad: Vec<_> = ch
                .modulation
                .iter()
                .filter(|m| m.modulation != M::Pilot && !ok.contains(&m.modulation))
                .map(|m| {
                    (
                        m.bin,
                        m.modulation,
                        m.snr_db,
                        m.abs_coh,
                        m.rel_coh,
                        m.abs_omega,
                    )
                })
                .collect();
            if !bad.is_empty() {
                eprintln!("  wrong: {bad:?} (bins {:?})", ch.channel_bins);
            }
            let wrong = bad.len();
            eprintln!(
                "{name} n={n}: dominant {dm:?}, rotation {:?} ({}), {wrong} channels wrong",
                a.symbol_rotation, a.offset_method
            );
            assert!(dm.is_some_and(|d| ok.contains(&d)), "{name} n={n}: {dm:?}");
            if name.starts_with("test2") {
                // Decided (K proven, m resolved): π/4-DQPSK, not Unknown.
                assert_eq!(dm, Some(M::Pi4Dqpsk), "{name} n={n}");
            }
            assert_eq!(
                wrong, 0,
                "{name} n={n}: {wrong} channels with a wrong class"
            );
        }
    }
}

/// Review round 8, #2: boosted pilots in a tight H band (0.5 bin) or a normal one (2.5 bins),
/// clean and 10 dB: WinDRM with its 3 pilots at +5 / +7 dB and MIL-39 with one pilot tone at
/// +7 dB — every channel counted (occupancy against the measured noise, not two signal levels).
#[test]
fn boosted_pilots_channel_count() {
    let id = |x: &[f32]| x.to_vec();
    let mut cases = Vec::new();
    for boost in [5.0f64, 7.0] {
        let mut w = OfdmParams::windrm(8000.0).with_duration(20.0);
        w.offset_hz = 7.0;
        w.pilot_boost = 10f64.powf(boost / 20.0);
        cases.push((format!("WinDRM pilots +{boost} dB"), w));
    }
    let mut m = OfdmParams::mil39(8000.0).with_duration(20.0);
    m.offset_hz = 7.0;
    m.pilots = vec![0];
    m.pilot_boost = 10f64.powf(7.0 / 20.0);
    cases.push(("MIL-39 one pilot +7 dB".into(), m));
    for (name, p) in &cases {
        for margin in [0.5, 2.5] {
            for snr in [None, Some(10.0)] {
                let (a, ch) = channels_in_band(p, &id, snr, 1, margin);
                eprintln!(
                    "{name} margin {margin} {snr:?}: ADP {} / Channels {} (want {})",
                    a.channels,
                    ch.channel_bins.len(),
                    p.channels
                );
                assert_eq!(
                    a.channels, p.channels,
                    "{name} margin {margin} {snr:?}: ADP"
                );
                assert_eq!(
                    ch.channel_bins.len(),
                    p.channels,
                    "{name} margin {margin} {snr:?}: Channels"
                );
            }
        }
    }
}

/// Addendum round 8: no OFDM in the record (noise, a single-carrier BPSK): ADP marks its
/// result unreliable with a warning, its Am is Find CT's measure, and Find CT lists every
/// (LU, LG, LS) once. A real OFDM is reliable.
#[test]
fn non_ofdm_adp_is_marked_unreliable() {
    let sr = 8000.0;
    let n = 160_000;
    let noise = add_awgn(&sa_core::Samples::Real(vec![0.0f32; n].into()), 0.0, 3);
    let psk = add_awgn(
        &sa_gen::psk(&sa_gen::PskParams {
            modulation: sa_gen::Psk::Bpsk,
            sample_rate: sr,
            carrier: 1800.0,
            baud: 600.0,
            len: n,
            amp: 0.5,
            complex: false,
            seed: 7,
        }),
        20.0,
        4,
    );
    for (name, x) in [("noise", noise), ("BPSK 600 Bd", psk)] {
        let s = Signal::new(x, sr, "n");
        let pr = ofdm::prepare(&s, &Selection::default(), &no_progress).unwrap();
        let r = ofdm::find_ct(&pr.z, pr.sr, &CtParams::default(), &no_progress).unwrap();
        // Find CT may honestly find nothing in noise: ADP is then asked for LU 128 / LG 32.
        let (lu, lg, ls, am) = r
            .candidates
            .first()
            .map_or((128, 32, 160, f64::NAN), |c| (c.lu, c.lg, c.ls, c.am));
        let mut ap = OfdmAdpParams::new(lu, lg);
        ap.ls = Some(ls as f64);
        ap.band = pr.band;
        let a = ofdm::ofdm_adp(&pr.z, pr.sr, pr.real, &ap, &no_progress).unwrap();
        eprintln!(
            "{name}: Find CT Am {am:.3}, ADP Am {:.3} (triangle {:.3}), stable {:?}, reliable {}",
            a.am, a.am_triangle, a.stable, a.reliable
        );
        assert!(!a.reliable, "{name}");
        assert!(
            a.warnings[0].starts_with("No OFDM structure found")
                || a.warnings[0].starts_with("Weak OFDM structure"),
            "{:?}",
            a.warnings
        );
        if !a.recheck_moved && am.is_finite() {
            assert!(
                (a.am - am).abs() < 0.05,
                "{name}: ADP Am {} vs Find CT {am}",
                a.am
            );
        }
        let mut seen = std::collections::HashSet::new();
        assert!(r.candidates.iter().all(|c| seen.insert((c.lu, c.lg, c.ls))));
    }
    let p = OfdmParams::cis12(7200.0).with_duration(20.0);
    let (a, _) = channels_in_band(&p, &|x: &[f32]| x.to_vec(), Some(10.0), 1, 2.5);
    assert!(a.reliable, "CIS-12: Am {} stable {:?}", a.am, a.stable);
}
