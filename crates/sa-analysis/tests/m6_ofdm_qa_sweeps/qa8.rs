//! Tester M6.1 — assumed K (`OfdmAdpParams::assumed_k`):
//! * golden: the correct Magic K on the 5 presets at SR = Fd and a common SR, clean / 20 /
//!   10 dB — accepted, fine-stage error small and inside U;
//! * wrong K, far (1/4 on MIL-39, 17/64 on TANDEM, 59/256 on MIL-39, 1/9 on WinDRM, …) and
//!   near (a fraction within ≈ 0.1–0.4 sample of the true LU): refused, or if accepted the
//!   error must stay inside 2·U and 0.1 Hz — never a confident wrong offset;
//! * without assumed K the result is unchanged by the option (same as `assumed_k: None`).
//!
//! Results are printed (`--nocapture`).

#![allow(clippy::neg_cmp_op_on_partial_ord, clippy::type_complexity)]

use sa_analysis::ofdm::{self, CtParams, OfdmAdpParams};
use sa_core::{Selection, Signal};
use sa_dsp::no_progress;
use sa_gen::{OfdmModulation, OfdmParams, add_awgn};

fn wrap(x: f64, p: f64) -> f64 {
    let r = x.rem_euclid(p);
    if r > p / 2.0 { r - p } else { r }
}

fn tandem(sr: f64) -> OfdmParams {
    let mut p = OfdmParams::test2();
    p.fd = 8000.0;
    p.lu = 256;
    p.lg = 59;
    p.channels = 40;
    p.first_bin = 20;
    p.modulation = OfdmModulation::Qpsk;
    p.sample_rate = sr;
    p
}

/// (name, preset, common SR, true K, wrong far K, wrong near K)
fn presets() -> Vec<(
    &'static str,
    fn(f64) -> OfdmParams,
    f64,
    (u64, u64),
    Vec<(u64, u64)>,
    Vec<(u64, u64)>,
)> {
    vec![
        (
            "WinDRM",
            OfdmParams::windrm,
            8000.0,
            (1, 4),
            vec![(1, 9), (17, 64)],
            vec![(43, 171)],
        ),
        (
            "MIL-39",
            OfdmParams::mil39,
            8000.0,
            (17, 64),
            vec![(1, 4), (59, 256)],
            vec![(4, 15)],
        ),
        (
            "CIS-12",
            OfdmParams::cis12,
            8000.0,
            (2, 3),
            vec![(1, 4), (7, 8)],
            vec![(41, 61)],
        ),
        (
            "DRM",
            OfdmParams::drm,
            11025.0,
            (1, 9),
            vec![(1, 4), (1, 8)],
            vec![(21, 190)],
        ),
        (
            "TANDEM",
            tandem,
            7500.0,
            (59, 256),
            vec![(17, 64), (1, 4)],
            vec![(3, 13)],
        ),
    ]
}

struct Rec {
    /// The assumption was taken (used for the headline, or "no gain" → CP headline).
    accepted: bool,
    /// The headline rests on the assumption (`assumed_k` is set).
    used: bool,
    /// `assumed_no_gain` is set (CP headline kept).
    no_gain: bool,
    /// Uncertainty of the unconditional CP value.
    u_cp: f64,
    symbol_rotation: bool,
    err: f64,
    unc: f64,
    method: String,
    rotation_assumed: bool,
    warn: String,
}

/// Prepare + Find CT (the candidate of the truth's family). Find CT does not depend on the
/// assumed K, so one run serves every K variant of a signal.
fn ct(s: &Signal, p: &OfdmParams) -> (ofdm::Prepared, ofdm::CtCandidate) {
    let pr = ofdm::prepare(s, &Selection::default(), &no_progress).unwrap();
    let ls_t = p.ls() as f64 * s.info.sample_rate / p.fd;
    let r = ofdm::find_ct(&pr.z, pr.sr, &CtParams::default(), &no_progress).unwrap();
    let c = *r
        .candidates
        .iter()
        .take(3)
        .find(|c| (c.ls as f64 - ls_t).abs() <= 1.5)
        .unwrap_or(&r.candidates[0]);
    (pr, c)
}

/// Find CT (family of the truth) → ADP with `k`; error vs the truth.
fn run(s: &Signal, p: &OfdmParams, k: Option<(u64, u64)>) -> (Rec, ofdm::OfdmAdpResult) {
    let (pr, c) = ct(s, p);
    adp(&pr, c, p, k)
}

/// ADP with `k` on a prepared signal and its Find CT candidate; error vs the truth.
fn adp(
    pr: &ofdm::Prepared,
    c: ofdm::CtCandidate,
    p: &OfdmParams,
    k: Option<(u64, u64)>,
) -> (Rec, ofdm::OfdmAdpResult) {
    let mut ap = OfdmAdpParams::new(c.lu, c.lg);
    ap.ls = Some(c.ls as f64);
    ap.band = pr.band;
    ap.assumed_k = k;
    let a = ofdm::ofdm_adp(&pr.z, pr.sr, pr.real, &ap, &no_progress).unwrap();
    let e = wrap(a.offset_hz - p.offset_hz, p.shift()).abs();
    (
        Rec {
            accepted: a.assumed_k.is_some() || a.assumed_no_gain.is_some(),
            used: a.assumed_k.is_some(),
            no_gain: a.assumed_no_gain.is_some(),
            u_cp: a.offset_coarse_unc_hz,
            symbol_rotation: a.symbol_rotation.is_some(),
            err: e,
            unc: a.offset_unc_hz,
            method: a.offset_method.clone(),
            rotation_assumed: a.rotation_assumed,
            warn: a
                .warnings
                .iter()
                .find(|w| w.contains("assumed K"))
                .cloned()
                .unwrap_or_default(),
        },
        a,
    )
}

/// Decision A: a headline resting on the assumption (fine stage) must be within 0.1 Hz and
/// max(2·U, 0.002 Hz); a CP headline (assumption unused / no gain) within 2·U.
fn honest(r: &Rec) -> bool {
    if r.used {
        r.err <= 0.1 && r.err <= (2.0 * r.unc).max(0.002)
    } else {
        r.err <= 2.0 * r.unc
    }
}

/// M6.1 round 3 contract checks for an accepted assumption; returns violations.
fn contract(tag: &str, r: &Rec) -> Vec<String> {
    let mut v = Vec::new();
    if r.used && !(r.unc <= r.u_cp * (1.0 + 1e-9)) {
        v.push(format!(
            "{tag}: assumption used but headline U {:.5} > U_CP {:.5}",
            r.unc, r.u_cp
        ));
    }
    if r.no_gain && (r.method != "CP" || r.symbol_rotation || r.used) {
        v.push(format!(
            "{tag}: no-gain case must keep the CP headline without rotation (method {}, rotation {}, used {})",
            r.method, r.symbol_rotation, r.used
        ));
    }
    if r.used && r.no_gain {
        v.push(format!("{tag}: both assumed_k and assumed_no_gain set"));
    }
    v
}

#[test]
fn assumed_k_correct_wrong_and_absent() {
    let mut fails = Vec::new();
    let (mut n_ok, mut n_cov, mut n_wrong, mut n_refused, mut n_acc_wrong) = (0, 0, 0, 0, 0);
    let (mut n_used, mut n_nogain) = (0usize, 0usize);
    for (name, mk, other, k_true, far, near) in presets() {
        let fd = mk(8000.0).fd;
        for sr in [fd, other] {
            for snr in [None, Some(20.0), Some(10.0)] {
                for seed in 0..2u64 {
                    let mut p = mk(sr).with_duration(20.0);
                    p.seed = 60 + seed;
                    p.offset_hz = (0.31 - 0.23 * seed as f64) * p.shift();
                    let mut x = sa_gen::ofdm(&p);
                    if let Some(v) = snr {
                        x = add_awgn(&x, v, 160 + seed);
                    }
                    let s = Signal::new(x, sr, name);
                    let tag = format!(
                        "{name} SR {sr:.0}{} {} s{seed}",
                        if (sr - fd).abs() < 1e-6 { "(=Fd)" } else { "" },
                        snr.map_or("clean".into(), |v| format!("{v} dB"))
                    );
                    // Without and with assumed K = None: identical (the second run repeats
                    // the whole Find CT → ADP path; the K variants below share one Find CT).
                    let (pr, c) = ct(&s, &p);
                    let (r0, a0) = adp(&pr, c, &p, None);
                    let (_, a0b) = run(&s, &p, None);
                    if a0.offset_hz != a0b.offset_hz || a0.offset_method != a0b.offset_method {
                        fails.push(format!("{tag}: ADP not deterministic"));
                    }
                    // Correct K.
                    let (rt, _) = adp(&pr, c, &p, Some(k_true));
                    n_ok += 1;
                    n_cov += usize::from(rt.err <= rt.unc);
                    eprintln!(
                        "{tag} | none: err {:.4} U {:.4} ({}) | true K {}/{}: {} err {:.4} U {:.4} ({}) rot {}",
                        r0.err,
                        r0.unc,
                        r0.method,
                        k_true.0,
                        k_true.1,
                        if rt.used {
                            "used"
                        } else if rt.no_gain {
                            "no-gain (CP)"
                        } else {
                            "REFUSED"
                        },
                        rt.err,
                        rt.unc,
                        rt.method,
                        rt.rotation_assumed
                    );
                    if !rt.accepted {
                        fails.push(format!("{tag}: correct K {k_true:?} refused: {}", rt.warn));
                    }
                    n_used += usize::from(rt.used);
                    n_nogain += usize::from(rt.no_gain);
                    fails.extend(contract(&format!("{tag} correct K"), &rt));
                    if !honest(&rt) {
                        fails.push(format!(
                            "{tag}: correct K: err {:.4} vs U {:.4} ({})",
                            rt.err, rt.unc, rt.method
                        ));
                    }
                    // Wrong K (far and near).
                    for (kind, ks) in [("far", &far), ("near", &near)] {
                        for &k in ks.iter() {
                            let (rw, _) = adp(&pr, c, &p, Some(k));
                            n_wrong += 1;
                            if !rw.accepted {
                                n_refused += 1;
                            } else {
                                n_acc_wrong += 1;
                                fails.extend(contract(&format!("{tag} wrong {kind} K {k:?}"), &rw));
                                // A wrong K must never claim a U narrower than its error.
                                if rw.used && rw.err > rw.unc {
                                    fails.push(format!(
                                        "{tag}: wrong {kind} K {k:?} used with U {:.4} < err {:.4}",
                                        rw.unc, rw.err
                                    ));
                                }
                                eprintln!(
                                    "  {tag}: WRONG {kind} K {}/{} ACCEPTED: err {:.4} U {:.4} ({}) {}",
                                    k.0,
                                    k.1,
                                    rw.err,
                                    rw.unc,
                                    rw.method,
                                    if honest(&rw) {
                                        "inside U"
                                    } else {
                                        "CONFIDENT WRONG"
                                    }
                                );
                                if !honest(&rw) {
                                    fails.push(format!(
                                        "{tag}: wrong {kind} K {k:?} accepted with err {:.4} Hz, U {:.4} ({})",
                                        rw.err, rw.unc, rw.method
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    eprintln!(
        "SUMMARY correct K: {n_ok} runs (used {n_used}, no-gain {n_nogain}), U covers {n_cov}; wrong K: {n_wrong} runs, refused \
         {n_refused}, accepted {n_acc_wrong}"
    );
    assert!(fails.is_empty(), "\n{}", fails.join("\n"));
}
