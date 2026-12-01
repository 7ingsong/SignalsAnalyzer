//! M6.1: assumed K for the ADP fine stage (O-11 / O-23), two-level reliability message,
//! combined-class hint support.

use sa_analysis::ofdm::{self, CtParams, OfdmAdpParams, OfdmReliability};
use sa_core::{Selection, Signal};
use sa_dsp::no_progress;
use sa_gen::{OfdmModulation, OfdmParams, add_awgn};

fn wrap(x: f64, p: f64) -> f64 {
    let r = x.rem_euclid(p);
    if r > p / 2.0 { r - p } else { r }
}

fn tandem(fd: f64) -> OfdmParams {
    let mut p = OfdmParams::mil39(8000.0);
    p.fd = fd;
    p.lu = 256;
    p.lg = 59;
    p.channels = 40;
    p.first_bin = 12;
    p.modulation = OfdmModulation::Qpsk;
    p
}

/// ADP with the true (rounded) lengths on the whole band; returns (error, result).
fn adp(
    p: &OfdmParams,
    snr: f64,
    seed: u64,
    assume: Option<(u64, u64)>,
) -> (f64, ofdm::OfdmAdpResult) {
    let x = add_awgn(&sa_gen::ofdm(p), snr, seed + 10);
    let s = Signal::new(x, p.sample_rate, "t");
    let pr = ofdm::prepare(&s, &Selection::default(), &no_progress).unwrap();
    let r = p.sample_rate / p.fd;
    let (lu_t, ls_t) = (p.lu as f64 * r, p.ls() as f64 * r);
    let mut q = OfdmAdpParams::new(lu_t.round() as usize, (ls_t - lu_t).round() as usize);
    q.ls = Some(ls_t.round());
    q.band = pr.band;
    q.assumed_k = assume;
    let a = ofdm::ofdm_adp(&pr.z, pr.sr, pr.real, &q, &no_progress).unwrap();
    (wrap(a.offset_hz - p.offset_hz, p.shift()), a)
}

/// MIL-39 (K 17/64) and TANDEM (K 59/256) at Fd, 10 / 20 dB, carrier 3 bins off the grid,
/// with the K assumed. Either the fine stage resolves and tightens the offset (error ≤
/// 0.005 Hz, honest U below the CP one, method says "assuming K"; a rotation, when one is
/// resolved, is marked as assumed), or — when the competitors' spread leaves it no more
/// precise than CP — the CP value stays the headline, with no rotation and the "adds no
/// precision" note. The CP value is always reported.
#[test]
fn assumed_k_resolves_the_fine_stage() {
    for (name, base, k) in [
        ("MIL-39", OfdmParams::mil39(8000.0), (17u64, 64u64)),
        ("TANDEM", tandem(8000.0), (59, 256)),
    ] {
        for snr in [20.0, 10.0] {
            for seed in [1u64, 2] {
                let mut p = base.clone().with_duration(20.0);
                p.sample_rate = p.fd;
                p.seed = seed;
                p.offset_hz = (3.0 + 0.27 * seed as f64) * p.shift();
                let (e, a) = adp(&p, snr, seed, Some(k));
                eprintln!(
                    "{name} {snr} dB s{seed}: err {e:+.5} U {:.5} ({}) rot {:?} assumed {} | CP {:+.4} ± {:.4} | {:?}",
                    a.offset_unc_hz,
                    a.offset_method,
                    a.symbol_rotation,
                    a.rotation_assumed,
                    wrap(a.offset_coarse_hz - p.offset_hz, p.shift()),
                    a.offset_coarse_unc_hz,
                    a.assumed_no_gain
                );
                assert!(a.offset_coarse_unc_hz.is_finite());
                assert!(
                    e.abs() <= a.offset_unc_hz.max(0.002),
                    "{name}: err {e} U {}",
                    a.offset_unc_hz
                );
                if let Some(msg) = &a.assumed_no_gain {
                    assert_cp_fallback(&a, k, msg);
                } else {
                    assert_eq!(a.assumed_k, Some(k), "{name}");
                    assert!(
                        a.offset_method
                            .contains(&format!("assuming K = {}/{}", k.0, k.1)),
                        "{}",
                        a.offset_method
                    );
                    assert!(e.abs() <= 0.005, "{name} {snr} dB s{seed}: err {e}");
                    assert!(a.offset_unc_hz < a.offset_coarse_unc_hz, "{name}: no gain");
                    // The rotation may stay unknown even with K exact: m and m + 8 give the
                    // same lattice point for M = 4 and K = 17/64 but rotations π/4 apart.
                    assert_eq!(a.rotation_assumed, a.symbol_rotation.is_some());
                }
            }
        }
    }
}

/// The CP fallback of an assumed K that adds no precision.
fn assert_cp_fallback(a: &ofdm::OfdmAdpResult, k: (u64, u64), msg: &str) {
    assert!(
        msg.starts_with(&format!(
            "assuming K = {}/{} adds no precision at this SNR",
            k.0, k.1
        )),
        "{msg}"
    );
    assert!(a.warnings.iter().any(|w| w == msg), "{:?}", a.warnings);
    assert_eq!(a.assumed_k, None);
    assert_eq!(a.offset_method, "CP");
    assert_eq!(a.offset_hz, a.offset_coarse_hz);
    assert_eq!(a.offset_unc_hz, a.offset_coarse_unc_hz);
    assert_eq!(a.symbol_rotation, None);
    assert!(!a.rotation_assumed);
}

/// Round 3, branch 1: MIL-39 at 40 dB with the correct K = 17/64 and no competitor within
/// ±4σ: the assumed value tightens the offset and is the headline.
#[test]
fn assumed_k_used_when_it_tightens() {
    let mut p = OfdmParams::mil39(8000.0).with_duration(20.0);
    p.sample_rate = p.fd;
    p.seed = 1;
    p.offset_hz = 3.27 * p.shift();
    let (e, a) = adp(&p, 40.0, 1, Some((17, 64)));
    eprintln!(
        "err {e:+.5} U {:.5} ({}) CP ± {:.4} {:?}",
        a.offset_unc_hz, a.offset_method, a.offset_coarse_unc_hz, a.warnings
    );
    assert!(
        !a.warnings.iter().any(|w| w.contains("cannot distinguish")),
        "competitors: {:?}",
        a.warnings
    );
    assert_eq!(a.assumed_no_gain, None);
    assert_eq!(a.assumed_k, Some((17, 64)));
    assert!(
        a.offset_method.contains("assuming K = 17/64"),
        "{}",
        a.offset_method
    );
    assert!(a.offset_unc_hz < a.offset_coarse_unc_hz);
    assert!(
        e.abs() <= a.offset_unc_hz.max(0.002),
        "err {e} U {}",
        a.offset_unc_hz
    );
}

/// Round 3, branch 2: MIL-39 at 10 dB with the correct K = 17/64 assumed, carrier 3 bins
/// off the grid: competitors (e.g. 55/207, 47/177) lie within ±4σ and the spread of their
/// answers leaves the assumed value no more precise than CP, so the CP value stays the
/// headline with no rotation and the "adds no precision (competitors …)" note.
#[test]
fn assumed_k_without_gain_falls_back_to_cp() {
    for seed in [1u64, 2] {
        let mut p = OfdmParams::mil39(8000.0).with_duration(20.0);
        p.sample_rate = p.fd;
        p.seed = seed;
        p.offset_hz = (3.0 + 0.27 * seed as f64) * p.shift();
        let (e, a) = adp(&p, 10.0, seed, Some((17, 64)));
        eprintln!(
            "s{seed}: err {e:+.5} U {:.5} ({}) {:?}",
            a.offset_unc_hz, a.offset_method, a.warnings
        );
        let msg = a.assumed_no_gain.clone().expect("no CP fallback");
        assert!(msg.contains("(competitors "), "{msg}");
        assert!(
            !a.warnings.iter().any(|w| w.contains("cannot distinguish")),
            "{:?}",
            a.warnings
        );
        assert_cp_fallback(&a, (17, 64), &msg);
        assert!(e.abs() <= a.offset_unc_hz, "err {e} U {}", a.offset_unc_hz);
    }
}

/// A wrong assumed K (3/13 for TANDEM recorded at 8000 Hz: LU 260.06, LS 320) is refused
/// with a warning; the result is then the unassumed one.
#[test]
fn wrong_assumed_k_is_refused() {
    let mut p = tandem(7875.0).with_duration(20.0);
    p.sample_rate = 8000.0;
    p.offset_hz = 0.37 * p.shift();
    for snr in [20.0, 10.0] {
        let (e, a) = adp(&p, snr, 1, Some((3, 13)));
        eprintln!(
            "TANDEM@8000 {snr} dB K 3/13: err {e:+.4} U {:.4} ({}) warnings {:?}",
            a.offset_unc_hz, a.offset_method, a.warnings
        );
        assert_eq!(a.assumed_k, None);
        assert!(!a.offset_method.contains("assuming"));
        assert!(
            a.warnings
                .iter()
                .any(|w| w.contains("assumed K = 3/13 refused")),
            "{:?}",
            a.warnings
        );
        assert!(e.abs() <= a.offset_unc_hz, "err {e} U {}", a.offset_unc_hz);
        let (_, b) = adp(&p, snr, 1, None);
        assert_eq!(a.offset_hz, b.offset_hz);
        assert_eq!(a.offset_method, b.offset_method);
    }
}

/// Without an assumed K the result is unchanged (no assumption marked).
#[test]
fn no_assumption_unchanged() {
    let mut p = OfdmParams::mil39(8000.0).with_duration(20.0);
    p.sample_rate = p.fd;
    p.offset_hz = 3.27 * p.shift();
    let (_, a) = adp(&p, 20.0, 1, None);
    assert_eq!(a.assumed_k, None);
    assert!(!a.rotation_assumed);
    assert!(!a.offset_method.contains("assuming"));
    assert_eq!(a.reliability, OfdmReliability::Reliable);
}

/// Two-level reliability from Am and stability.
#[test]
fn reliability_levels() {
    use OfdmReliability as R;
    assert_eq!(R::from_am(0.8, Some(true)), R::Reliable);
    assert_eq!(R::from_am(0.8, None), R::Reliable);
    assert_eq!(R::from_am(0.42, Some(true)), R::Weak);
    assert_eq!(R::from_am(0.6, Some(false)), R::Weak);
    assert_eq!(R::from_am(0.42, Some(false)), R::None);
    assert_eq!(R::from_am(0.24, Some(true)), R::None);
    assert_eq!(R::from_am(f64::NAN, None), R::None);
    assert!(R::Reliable.message(0.8).is_none());
    assert!(
        R::Weak
            .message(0.42)
            .unwrap()
            .starts_with("Weak OFDM structure (Am 0.42)")
    );
    assert!(
        R::None
            .message(0.24)
            .unwrap()
            .starts_with("No OFDM structure found (Am 0.24)")
    );
    // Noise: no OFDM structure; Find CT's top candidate on a single-carrier BPSK at 20 dB:
    // weak at best.
    let x = add_awgn(
        &sa_core::Samples::Real(vec![0.0f32; 160_000].into()),
        0.0,
        3,
    );
    let s = Signal::new(x, 8000.0, "n");
    let pr = ofdm::prepare(&s, &Selection::default(), &no_progress).unwrap();
    let mut q = OfdmAdpParams::new(128, 32);
    q.band = pr.band;
    let a = ofdm::ofdm_adp(&pr.z, pr.sr, pr.real, &q, &no_progress).unwrap();
    assert_eq!(a.reliability, R::None, "Am {}", a.am);
    assert!(a.warnings[0].starts_with("No OFDM structure found"));
    let _ = ofdm::find_ct(&pr.z, pr.sr, &CtParams::default(), &no_progress);
}

/// Coverage of the offset uncertainty under a correct assumed K: MIL-39 and TANDEM at Fd,
/// 10 / 20 dB, carrier n ∈ {0, 3, 8} bins off the grid, `seeds` seeds. Returns
/// (runs, covered, worst err/U).
fn coverage_sweep(seeds: u64) -> (usize, usize, f64) {
    let (mut n_runs, mut cov, mut worst) = (0usize, 0usize, 0.0f64);
    for (name, base, k) in [
        ("MIL-39", OfdmParams::mil39(8000.0), (17u64, 64u64)),
        ("TANDEM", tandem(8000.0), (59, 256)),
    ] {
        for snr in [20.0, 10.0] {
            for n in [0i64, 3, 8] {
                for seed in 1..=seeds {
                    let mut p = base.clone().with_duration(20.0);
                    p.sample_rate = p.fd;
                    p.seed = seed;
                    p.offset_hz = (n as f64 + 0.2 + 0.07 * seed as f64) * p.shift();
                    let (e, a) = adp(&p, snr, seed, Some(k));
                    let r = e.abs() / a.offset_unc_hz;
                    n_runs += 1;
                    if r <= 1.0 {
                        cov += 1;
                    }
                    worst = worst.max(r);
                    eprintln!(
                        "{name} {snr} dB n={n} s{seed}: err {e:+.5} U {:.5} ratio {r:.2} | {} | {}",
                        a.offset_unc_hz,
                        a.offset_method,
                        a.warnings.join("; ")
                    );
                }
            }
        }
    }
    eprintln!("coverage {cov}/{n_runs}, worst err/U {worst:.2}");
    (n_runs, cov, worst)
}

/// Short sweep (2 seeds): every run covered by its U.
#[test]
fn assumed_k_coverage_short() {
    let (n, cov, _) = coverage_sweep(2);
    assert_eq!(cov, n, "coverage {cov}/{n}");
}

/// Full sweep (8 seeds): coverage ≥ 95 %.
#[test]
#[ignore]
fn assumed_k_coverage_full() {
    let (n, cov, _) = coverage_sweep(8);
    assert!(cov * 100 >= n * 95, "coverage {cov}/{n}");
}

/// Review M6.1 #1: a wrong assumed K close to the true one (TANDEM 59/256 assumed 3/13, MIL-39
/// 17/64 assumed 21/79) at 10 dB passes the 4σ check, but the competitors are resolved too:
/// the result is refused, or its uncertainty covers the error (≤ 2U) with the warning that
/// the data cannot tell the K apart, and no rotation is claimed.
#[test]
fn wrong_close_k_at_10_db_is_not_confident() {
    for (name, base, wrong) in [
        ("TANDEM", tandem(7875.0), (3u64, 13u64)),
        ("MIL-39", OfdmParams::mil39(8000.0), (21, 79)),
    ] {
        for n in [0i64, 3, 8] {
            for seed in [1u64, 2] {
                let mut p = base.clone().with_duration(20.0);
                p.sample_rate = p.fd;
                p.seed = seed;
                p.offset_hz = (n as f64 + 0.2) * p.shift();
                let (e, a) = adp(&p, 10.0, seed, Some(wrong));
                eprintln!(
                    "{name} n={n} s{seed}: err {e:+.4} U {:.4} assumed {:?} ({}) {:?}",
                    a.offset_unc_hz, a.assumed_k, a.offset_method, a.warnings
                );
                if a.assumed_k.is_some() && a.offset_method != "CP" {
                    assert!(
                        e.abs() <= 2.0 * a.offset_unc_hz,
                        "{name} n={n}: err {e} U {}",
                        a.offset_unc_hz
                    );
                    assert!(
                        a.warnings
                            .iter()
                            .any(|w| w.contains("the data cannot distinguish")),
                        "{:?}",
                        a.warnings
                    );
                    assert_eq!(a.symbol_rotation, None, "{name} n={n}: rotation claimed");
                }
            }
        }
    }
}
