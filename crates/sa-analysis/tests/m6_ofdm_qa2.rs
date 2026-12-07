//! Tester M6, round 2 — after fix round 1:
//! * seed sweep of the real-record frequency offset at 10 dB on the worst cases (O-11, target
//!   0.1 Hz): distribution and failure rate;
//! * LU snapping in ADP (`k_frac` / `lu_integer`): signals whose LU/LS is not a simple fraction
//!   (or is close to, but not equal to, one) must not be snapped to a wrong fraction; Br stays
//!   ≤ 0.001 %;
//! * non-OFDM inputs against the new Am normalization (tone, FSK, MFSK-16, DC, noise,
//!   pseudo-OFDM, single-carrier PSK/QAM, AM voice-like, static comb) vs real OFDM at 10 dB.
//!
//! Numbers are printed (`--nocapture`).

#![allow(clippy::neg_cmp_op_on_partial_ord, clippy::type_complexity)]

use std::f64::consts::{PI, TAU};

use sa_analysis::ofdm::{self, CtParams, OfdmAdpParams, Prepared};
use sa_core::{Samples, Selection, Signal};
use sa_dsp::no_progress;
use sa_gen::{OfdmModulation, OfdmParams, Rng, add_awgn};

fn signal(p: &OfdmParams, snr: Option<f64>, seed: u64) -> Signal {
    let mut x = sa_gen::ofdm(p);
    if let Some(s) = snr {
        x = add_awgn(&x, s, seed);
    }
    Signal::new(x, p.sample_rate, "ofdm")
}

fn prep(s: &Signal) -> Prepared {
    ofdm::prepare(s, &Selection::default(), &no_progress).unwrap()
}

fn find(pr: &Prepared) -> ofdm::CtResult {
    ofdm::find_ct(&pr.z, pr.sr, &CtParams::default(), &no_progress).unwrap()
}

fn adp(pr: &Prepared, lu: usize, lg: usize, ls: f64) -> ofdm::OfdmAdpResult {
    let mut p = OfdmAdpParams::new(lu, lg);
    p.ls = Some(ls);
    p.band = pr.band;
    ofdm::ofdm_adp(&pr.z, pr.sr, pr.real, &p, &no_progress).unwrap()
}

fn wrap(x: f64, p: f64) -> f64 {
    let r = x.rem_euclid(p);
    if r > p / 2.0 { r - p } else { r }
}

fn stats(v: &mut [f64]) -> (f64, f64, f64, f64, f64) {
    v.sort_by(f64::total_cmp);
    let n = v.len() as f64;
    let mean = v.iter().sum::<f64>() / n;
    let rms = (v.iter().map(|x| x * x).sum::<f64>() / n).sqrt();
    let q = |f: f64| v[((v.len() - 1) as f64 * f).round() as usize];
    (mean, rms, q(0.5), q(0.95), v[v.len() - 1])
}

// ---------------------------------------------------------------------------------------------
// (2) Seed sweep: real-record offset at 10 dB
// ---------------------------------------------------------------------------------------------

/// Lead decision A (round 3): a fine-stage offset must be within 0.1 Hz and max(2·U, 0.002 Hz)
/// of the truth; a CP-fallback offset within 2·U (U = `offset_unc_hz`, k = 2). Returns whether
/// U covers the error (a coverage statistic).
fn judge(tag: &str, a: &ofdm::OfdmAdpResult, e: f64, fails: &mut Vec<String>) -> bool {
    let u = a.offset_unc_hz;
    if a.offset_method != "CP" {
        if !(e <= 0.1) || !(e <= (2.0 * u).max(0.002)) {
            fails.push(format!(
                "{tag}: confident wrong fine value: err {e:.4} Hz, U {u:.4} ({})",
                a.offset_method
            ));
        }
    } else if !(e <= 2.0 * u) {
        fails.push(format!("{tag}: CP-fallback err {e:.4} Hz > 2·U ({u:.4})"));
    }
    e <= u
}

/// Find CT (top candidate) → ADP on `seeds` seeds (data and noise); judged by [`judge`];
/// returns (runs, covered).
fn sweep(
    name: &str,
    mk: &dyn Fn() -> OfdmParams,
    seeds: u64,
    fails: &mut Vec<String>,
) -> (usize, usize) {
    let mut covered = 0usize;
    let mut errs = Vec::new();
    let mut br_errs = Vec::new();
    let mut wrong_ct = 0;
    let mut wrong_ch = 0;
    for seed in 0..seeds {
        let mut p = mk();
        p.seed = 1000 + seed;
        let t_off = wrap(p.offset_hz, p.shift());
        let s = signal(&p, Some(10.0), 5000 + seed);
        let pr = prep(&s);
        let r = find(&pr);
        let ls_exp = p.ls() as f64 * p.sample_rate / p.fd;
        let lu_exp = p.lu as f64 * p.sample_rate / p.fd;
        let c = r.candidates[0];
        if (c.ls as f64 - ls_exp).abs() > 1.01 || (c.lu as f64 - lu_exp).abs() > 1.01 {
            wrong_ct += 1;
            continue;
        }
        let a = adp(&pr, c.lu, c.lg, c.ls as f64);
        let e = wrap(a.offset_hz - t_off, p.shift()).abs();
        let cov = judge(&format!("{name} seed {seed}"), &a, e, fails);
        covered += usize::from(cov);
        if !(e <= 0.1) || !cov {
            eprintln!(
                "  {name} seed {seed}: offset err {e:.4} Hz (U {:.4}, {}), LU frac {:.5} (true \
                 {:.5}), k_frac {:?}, lu_integer {}, Am {:.3}",
                a.offset_unc_hz,
                a.offset_method,
                a.lu_frac,
                p.lu as f64 * p.sample_rate / p.fd,
                a.k_frac,
                a.lu_integer,
                a.am
            );
        }
        errs.push(e);
        br_errs.push((a.br - p.br()).abs() / p.br());
        if a.channels != p.channels {
            wrong_ch += 1;
        }
    }
    let over = errs.iter().filter(|&&e| !(e <= 0.1)).count();
    let n = errs.len();
    let (mean, rms, med, p95, max) = stats(&mut errs);
    let (_, _, _, bp95, bmax) = stats(&mut br_errs);
    eprintln!(
        "{name}: {n} runs | offset err mean {mean:.4} rms {rms:.4} median {med:.4} p95 {p95:.4} \
         max {max:.4} Hz | > 0.1 Hz: {over}/{n} ({:.0} %) | Br rel p95 {bp95:.1e} max {bmax:.1e} \
         | wrong CT {wrong_ct}, wrong channels {wrong_ch}",
        100.0 * over as f64 / n.max(1) as f64
    );
    eprintln!("  {name}: U covers {covered}/{n}");
    if bmax > 1e-5 {
        fails.push(format!("{name}: Br rel error up to {bmax:.1e}"));
    }
    if wrong_ct > 0 || wrong_ch > 0 {
        fails.push(format!(
            "{name}: wrong Find CT top in {wrong_ct}, wrong channel count in {wrong_ch} runs"
        ));
    }
    (n, covered)
}

fn offset_seed_sweep(seeds: u64, min_cov: f64) {
    let mut fails = Vec::new();
    let cases: Vec<(&str, Box<dyn Fn() -> OfdmParams>)> = vec![
        (
            "CIS-12 @8000 off 22.0018",
            Box::new(|| {
                let mut p = OfdmParams::cis12(8000.0).with_duration(20.0);
                p.offset_hz = 22.0018;
                p
            }),
        ),
        (
            "CIS-12 @7200(=Fd) off 22.0018",
            Box::new(|| {
                let mut p = OfdmParams::cis12(7200.0).with_duration(20.0);
                p.offset_hz = 22.0018;
                p
            }),
        ),
        (
            "test2 @6400(=Fd) off -9.5",
            Box::new(|| {
                let mut p = OfdmParams::test2().with_duration(20.0);
                p.offset_hz = -9.5;
                p
            }),
        ),
        (
            "test2 @8000 off -9.5",
            Box::new(|| {
                let mut p = OfdmParams::test2().with_duration(20.0);
                p.sample_rate = 8000.0;
                p.offset_hz = -9.5;
                p
            }),
        ),
        (
            "MIL-39 @8000 off -4.1",
            Box::new(|| {
                let mut p = OfdmParams::mil39(8000.0).with_duration(20.0);
                p.offset_hz = -4.1;
                p
            }),
        ),
        (
            "MIL-39 @Fd off -4.1",
            Box::new(|| {
                let mut p = OfdmParams::mil39(8000.0).with_duration(20.0);
                p.sample_rate = p.fd;
                p.offset_hz = -4.1;
                p
            }),
        ),
        (
            "WinDRM @8000 off 7.3",
            Box::new(|| {
                let mut p = OfdmParams::windrm(8000.0).with_duration(20.0);
                p.offset_hz = 7.3;
                p
            }),
        ),
        (
            "CIS-12 @8000 off 22.0018 I/Q (reference)",
            Box::new(|| {
                let mut p = OfdmParams::cis12(8000.0).with_duration(20.0);
                p.offset_hz = 22.0018;
                p.complex = true;
                p
            }),
        ),
        (
            "CIS-12 @8000 off 22.0018, 10 s",
            Box::new(|| {
                let mut p = OfdmParams::cis12(8000.0).with_duration(10.0);
                p.offset_hz = 22.0018;
                p
            }),
        ),
    ];
    let (mut n, mut cov) = (0, 0);
    for (name, mk) in &cases {
        let (a, b) = sweep(name, mk.as_ref(), seeds, &mut fails);
        n += a;
        cov += b;
    }
    let pct = 100.0 * cov as f64 / n.max(1) as f64;
    eprintln!("offset seed sweep: U covers {cov}/{n} ({pct:.1} %)");
    if pct < min_cov {
        fails.push(format!("coverage {pct:.1} % < {min_cov} %"));
    }
    assert!(fails.is_empty(), "\n{}", fails.join("\n"));
}

/// Short version (default suite): 3 seeds per case.
#[test]
fn offset_seed_sweep_real_10db_short() {
    offset_seed_sweep(3, 85.0);
}

/// Full: 24 seeds per case (216 runs).
#[test]
#[ignore = "long sweep: run with cargo test --release -- --ignored before milestone commit"]
fn offset_seed_sweep_real_10db_full() {
    offset_seed_sweep(24, 93.0);
}

// ---------------------------------------------------------------------------------------------
// (3) LU snapping
// ---------------------------------------------------------------------------------------------

/// A custom OFDM (QPSK) with the given lengths at `fd`, output at `sr`.
fn custom(fd: f64, lu: usize, lg: usize, channels: usize, first_bin: i64, sr: f64) -> OfdmParams {
    let mut p = OfdmParams::test2();
    p.fd = fd;
    p.lu = lu;
    p.lg = lg;
    p.channels = channels;
    p.first_bin = first_bin;
    p.modulation = OfdmModulation::Qpsk;
    p.sample_rate = sr;
    p
}

/// Signals whose LU/LS is not a simple fraction, or is within 0.1 % of a simpler one: ADP must
/// keep Br ≤ 0.001 %, report the true LU (fractional at SR ≠ Fd) within 0.05 % and never
/// snap to a wrong K; the offset stays within 0.1 Hz.
#[test]
fn lu_snapping_non_simple_fractions() {
    let mut fails = Vec::new();
    // (name, fd, lu, lg, channels, first_bin, sr, duration)
    let cases = [
        // 256/323 irreducible (denominator 323).
        ("256/323 @Fd", 8123.45, 256, 67, 40, 20, 8123.45, 20.0),
        ("256/323 @8000", 8123.45, 256, 67, 40, 20, 8000.0, 20.0),
        // 997/1208: prime LU.
        ("997/1208 @Fd", 12000.0, 997, 211, 150, 100, 12000.0, 25.0),
        (
            "997/1208 @11025",
            12000.0,
            997,
            211,
            150,
            100,
            11025.0,
            25.0,
        ),
        // 1601/2000 = 0.8005, 0.06 % from 4/5.
        ("1601/2000 @Fd", 16000.0, 1601, 399, 200, 100, 16000.0, 25.0),
        (
            "1601/2000 @15000",
            16000.0,
            1601,
            399,
            200,
            100,
            15000.0,
            25.0,
        ),
        // 401/500 = 0.802, 0.25 % from 4/5.
        ("401/500 @Fd", 8000.0, 401, 99, 60, 30, 8000.0, 20.0),
        // 129/162 (43/54) next to MIL-39's 128/162 (64/81).
        (
            "129/162 @8000",
            43.298284 * 162.0,
            129,
            33,
            39,
            10,
            8000.0,
            20.0,
        ),
        // 250/313 at a non-round Fd.
        ("250/313 @8000", 7777.7, 250, 63, 45, 12, 8000.0, 20.0),
        // 171/214 — one sample off WinDRM (172/215).
        (
            "171/214 @8000",
            37.495728 * 214.0,
            171,
            43,
            51,
            7,
            8000.0,
            20.0,
        ),
    ];
    for (name, fd, lu, lg, ch, fb, sr, dur) in cases {
        for snr in [None, Some(20.0), Some(10.0)] {
            let mut p = custom(fd, lu, lg, ch, fb, sr).with_duration(dur);
            p.offset_hz = 3.7;
            let s = signal(&p, snr, 77);
            let pr = prep(&s);
            let lu_true = lu as f64 * sr / fd;
            let ls_true = (lu + lg) as f64 * sr / fd;
            // Find CT top candidate near the truth, else the nearest integer lengths.
            let r = ofdm::find_ct(
                &pr.z,
                pr.sr,
                &CtParams {
                    min_br: 5.0,
                    ..Default::default()
                },
                &no_progress,
            )
            .unwrap();
            let c = r
                .candidates
                .iter()
                .take(5)
                .find(|c| {
                    (c.ls as f64 - ls_true).abs() <= 1.5 && (c.lu as f64 - lu_true).abs() <= 1.5
                })
                .copied();
            let (clu, clg, cls) = match c {
                Some(c) => (c.lu, c.lg, c.ls as f64),
                None => {
                    fails.push(format!(
                        "{name} {snr:?}: Find CT missed (top {:?})",
                        r.candidates.first().map(|c| (c.lu, c.lg, c.ls))
                    ));
                    let l = lu_true.round() as usize;
                    (l, ls_true.round() as usize - l, ls_true.round())
                }
            };
            let a = adp(&pr, clu, clg, cls);
            let br_rel = (a.br - p.br()).abs() / p.br();
            let lu_rel = (a.lu_frac - lu_true).abs() / lu_true;
            let off_err = wrap(a.offset_hz - wrap(3.7, p.shift()), p.shift()).abs();
            let true_k = ofdm::reduce(lg as u64, lu as u64);
            eprintln!(
                "{name} {:>6}: Br rel {br_rel:.1e} | LU frac {:.4} (true {lu_true:.4}, rel {lu_rel:.1e}) \
                 lu_integer {} k_frac {:?} (true {true_k:?}) | offset err {off_err:.4} Hz | ch {}",
                snr.map_or("clean".into(), |v| format!("{v} dB")),
                a.lu_frac,
                a.lu_integer,
                a.k_frac,
                a.channels
            );
            let tag = format!("{name} {snr:?}");
            if !(br_rel <= 1e-5) {
                fails.push(format!("{tag}: Br rel {br_rel:.1e}"));
            }
            if !(lu_rel <= 5e-4) {
                fails.push(format!("{tag}: LU frac {} vs {lu_true:.4}", a.lu_frac));
            }
            if let Some(k) = a.k_frac
                && k != true_k
            {
                fails.push(format!("{tag}: snapped to wrong K {k:?} (true {true_k:?})"));
            }
            let at_fd = (sr - fd).abs() < 1e-9 * fd;
            if a.lu_integer && !at_fd && (lu_true - lu_true.round()).abs() > 0.01 {
                fails.push(format!("{tag}: lu_integer set but true LU {lu_true:.4}"));
            }
            judge(&tag, &a, off_err, &mut fails);
            if a.channels != ch {
                fails.push(format!("{tag}: channels {} (want {ch})", a.channels));
            }
        }
    }
    assert!(fails.is_empty(), "\n{}", fails.join("\n"));
}

/// Snapping when it should: every §14 preset at SR ≠ Fd reports k_frac = the true K, LU frac
/// = LU·SR/Fd; at Fd lu_integer.
#[test]
fn lu_snapping_presets() {
    let mut fails = Vec::new();
    let presets: Vec<(&str, OfdmParams)> = vec![
        ("WinDRM", OfdmParams::windrm(8000.0)),
        ("MIL-39", OfdmParams::mil39(8000.0)),
        ("CIS-12", OfdmParams::cis12(8000.0)),
        ("DRM", OfdmParams::drm(11025.0)),
        ("test2", {
            let mut p = OfdmParams::test2();
            p.sample_rate = 8000.0;
            p
        }),
    ];
    for (name, base) in presets {
        for at_fd in [false, true] {
            for snr in [Some(20.0), Some(10.0)] {
                let mut p = base.clone().with_duration(20.0);
                if at_fd {
                    p.sample_rate = p.fd;
                }
                let pr = prep(&signal(&p, snr, 9));
                let c = find(&pr).candidates[0];
                let a = adp(&pr, c.lu, c.lg, c.ls as f64);
                let lu_true = p.lu as f64 * p.sample_rate / p.fd;
                let true_k = ofdm::reduce(p.lg as u64, p.lu as u64);
                eprintln!(
                    "{name} {} {snr:?}: k_frac {:?} (true {true_k:?}) lu_integer {} LU {:.4} (true {lu_true:.4})",
                    if at_fd { "@Fd" } else { "≠Fd" },
                    a.k_frac,
                    a.lu_integer,
                    a.lu_frac
                );
                if let Some(k) = a.k_frac
                    && k != true_k
                {
                    fails.push(format!("{name} {at_fd} {snr:?}: wrong K {k:?}"));
                }
                if at_fd && !a.lu_integer {
                    fails.push(format!("{name} @Fd {snr:?}: LU {} not integer", a.lu_frac));
                }
                if (a.lu_frac - lu_true).abs() / lu_true > 5e-4 {
                    fails.push(format!(
                        "{name} {at_fd} {snr:?}: LU {} vs {lu_true}",
                        a.lu_frac
                    ));
                }
            }
        }
    }
    assert!(fails.is_empty(), "\n{}", fails.join("\n"));
}

// ---------------------------------------------------------------------------------------------
// (4) Non-OFDM false triangles vs real OFDM at 10 dB
// ---------------------------------------------------------------------------------------------

fn real(v: Vec<f64>) -> Samples {
    Samples::Real(v.into_iter().map(|x| x as f32).collect::<Vec<f32>>().into())
}

/// AM voice-like: carrier 1500 Hz, 90 % modulation by a glottal-pulse train (pitch 110–140 Hz,
/// harmonics shaped by two formants) under a 4 Hz syllabic envelope with pauses.
fn am_voice(sr: f64, n: usize, seed: u64) -> Samples {
    let mut rng = Rng::new(seed);
    let mut out = Vec::with_capacity(n);
    let mut ph = 0.0f64;
    let mut env_target = 1.0;
    let mut env = 0.0;
    let mut pitch = 120.0;
    for i in 0..n {
        let t = i as f64 / sr;
        if i % (sr as usize / 4) == 0 {
            env_target = if rng.next_u64().is_multiple_of(4) {
                0.0
            } else {
                1.0
            };
            pitch = 110.0 + (rng.next_u64() % 30) as f64;
        }
        env += (env_target - env) * 0.002;
        ph += TAU * pitch / sr;
        let mut m = 0.0;
        for h in 1..=12 {
            let f = h as f64 * pitch;
            let g = (-((f - 500.0) / 200.0).powi(2)).exp()
                + 0.6 * (-((f - 1500.0) / 300.0).powi(2)).exp();
            m += g * (h as f64 * ph).sin();
        }
        out.push(0.3 * (1.0 + 0.9 * env * m / 2.0) * (TAU * 1500.0 * t).sin());
    }
    real(out)
}

#[test]
fn non_ofdm_vs_ofdm_am() {
    let sr = 8000.0;
    let n = 20 * 8000;
    let fsk = |levels: u32, baud: f64, shift: f64, seed: u64| {
        sa_gen::fsk(&sa_gen::FskParams {
            sample_rate: sr,
            carrier: 1500.0,
            shift,
            levels,
            baud,
            len: n,
            amp: 0.5,
            complex: false,
            seed,
        })
    };
    let shaped = |c: sa_gen::Constellation, pulse: sa_gen::Pulse, baud: f64, seed: u64| {
        sa_gen::shaped(&sa_gen::ShapedParams {
            constellation: c,
            pulse,
            sample_rate: sr,
            carrier: 1800.0,
            baud,
            len: n,
            amp: 0.4,
            complex: false,
            seed,
        })
    };
    let rrc = sa_gen::Pulse::Rrc {
        alpha: 0.35,
        span: 12,
    };
    let mut cases: Vec<(String, Samples)> = Vec::new();
    for seed in [1u64, 2] {
        cases.push((
            format!("noise s{seed}"),
            sa_gen::white_noise(n, 0.3, false, seed),
        ));
        cases.push((
            format!("tone+noise 20 dB s{seed}"),
            add_awgn(&sa_gen::tone(sr, n, 1000.0, 0.5, 0.0), 20.0, seed),
        ));
        cases.push((
            format!("FSK-2 50 Bd s{seed}"),
            add_awgn(&fsk(2, 50.0, 200.0, seed), 20.0, seed),
        ));
        cases.push((
            format!("FSK-2 100 Bd 850 s{seed}"),
            add_awgn(&fsk(2, 100.0, 850.0, seed), 20.0, seed),
        ));
        cases.push((
            format!("MFSK-16 15.6 Bd s{seed}"),
            add_awgn(&fsk(16, 15.625, 15.625, seed), 20.0, seed),
        ));
        cases.push((
            format!("MFSK-8 125 Bd s{seed}"),
            add_awgn(&fsk(8, 125.0, 125.0, seed), 20.0, seed),
        ));
        cases.push((
            format!("BPSK rect 100 Bd s{seed}"),
            add_awgn(
                &shaped(
                    sa_gen::Constellation::Bpsk,
                    sa_gen::Pulse::Rect,
                    100.0,
                    seed,
                ),
                20.0,
                seed,
            ),
        ));
        cases.push((
            format!("QPSK RRC 1200 Bd s{seed}"),
            add_awgn(
                &shaped(sa_gen::Constellation::Qpsk, rrc, 1200.0, seed),
                20.0,
                seed,
            ),
        ));
        cases.push((
            format!("8PSK RRC 2400 Bd s{seed}"),
            add_awgn(
                &shaped(sa_gen::Constellation::Psk8, rrc, 2400.0, seed),
                20.0,
                seed,
            ),
        ));
        cases.push((
            format!("QAM16 RRC 2400 Bd s{seed}"),
            add_awgn(
                &shaped(sa_gen::Constellation::Qam16, rrc, 2400.0, seed),
                20.0,
                seed,
            ),
        ));
        cases.push((
            format!("AM voice s{seed}"),
            add_awgn(&am_voice(sr, n, seed), 25.0, seed),
        ));
        let mut g = sa_gen::PseudoOfdmParams::mt63_like(20.0);
        g.seed = seed;
        cases.push((
            format!("pseudo MT-63 s{seed}"),
            add_awgn(&sa_gen::pseudo_ofdm(&g), 20.0, seed),
        ));
        let g2 = sa_gen::PseudoOfdmParams {
            tones: 16,
            spacing: 100.0,
            baud: 40.0,
            first_freq: 500.0,
            seed,
            ..sa_gen::PseudoOfdmParams::mt63_like(20.0)
        };
        cases.push((
            format!("pseudo 16x100 s{seed}"),
            add_awgn(&sa_gen::pseudo_ofdm(&g2), 20.0, seed),
        ));
    }
    let comb: Vec<(f64, f64, f64)> = (0..8)
        .map(|k| (600.0 + 200.0 * k as f64, 0.1, k as f64))
        .collect();
    cases.push((
        "static 8-tone comb + noise".into(),
        add_awgn(&sa_gen::multitone(sr, n, &comb), 20.0, 3),
    ));
    cases.push(("DC 0.5".into(), Samples::Real(vec![0.5f32; n].into())));
    cases.push((
        "DC + noise".into(),
        add_awgn(&Samples::Real(vec![0.5f32; n].into()), 20.0, 4),
    ));
    cases.push((
        "square wave 50 Hz".into(),
        real(
            (0..n)
                .map(|i| if (i / 80) % 2 == 0 { 0.4 } else { -0.4 })
                .collect(),
        ),
    ));
    cases.push((
        "chirp 300→3000 Hz / 2 s".into(),
        real(
            (0..n)
                .map(|i| {
                    let t = (i % 16000) as f64 / sr;
                    0.4 * (TAU * (300.0 * t + 0.5 * 1350.0 * t * t)).sin()
                })
                .collect(),
        ),
    ));
    let mut worst_non = (String::new(), 0.0f64, 0usize, 0usize);
    for (name, x) in &cases {
        let s = Signal::new(x.clone(), sr, name);
        let pr = prep(&s);
        match ofdm::find_ct(&pr.z, pr.sr, &CtParams::default(), &no_progress) {
            Err(e) => eprintln!("{name:<28}: error {e}"),
            Ok(r) => {
                let top = r.candidates.first();
                eprintln!(
                    "{name:<28}: {:>2} candidates, top {:?}",
                    r.candidates.len(),
                    top.map(|c| (c.lu, c.lg, (c.am * 1000.0).round() / 1000.0))
                );
                if let Some(c) = top
                    && c.am > worst_non.1
                {
                    worst_non = (name.clone(), c.am, c.lu, c.lg);
                }
            }
        }
    }
    // Real OFDM at 10 dB: the right triangle is first, its Am well above non-OFDM.
    let mut min_ofdm = (String::new(), f64::INFINITY);
    let mut fails = Vec::new();
    let presets: Vec<(&str, OfdmParams)> = vec![
        ("WinDRM@8000", OfdmParams::windrm(8000.0)),
        ("MIL-39@8000", OfdmParams::mil39(8000.0)),
        ("CIS-12@8000", OfdmParams::cis12(8000.0)),
        ("CIS-12@Fd", OfdmParams::cis12(7200.0)),
        ("DRM@11025", OfdmParams::drm(11025.0)),
        ("test2@8000", {
            let mut p = OfdmParams::test2();
            p.sample_rate = 8000.0;
            p
        }),
        ("test2@Fd", OfdmParams::test2()),
    ];
    for (name, base) in presets {
        for seed in [1u64, 2, 3] {
            let mut p = base.clone().with_duration(20.0);
            p.seed = seed;
            let pr = prep(&signal(&p, Some(10.0), 40 + seed));
            let r = find(&pr);
            let c = r.candidates[0];
            let ls_exp = p.ls() as f64 * p.sample_rate / p.fd;
            let ok = (c.ls as f64 - ls_exp).abs() <= 1.01;
            let second = r.candidates.get(1).map_or(0.0, |c| c.am);
            eprintln!(
                "{name} s{seed} 10 dB: top LU {} LG {} LS {} Am {:.3} (2nd {second:.3}) {}",
                c.lu,
                c.lg,
                c.ls,
                c.am,
                if ok { "ok" } else { "WRONG" }
            );
            if !ok {
                fails.push(format!("{name} s{seed}: top candidate wrong {c:?}"));
            }
            if c.am < min_ofdm.1 {
                min_ofdm = (format!("{name} s{seed}"), c.am);
            }
        }
    }
    eprintln!(
        "worst non-OFDM: {} Am {:.3} (LU {} LG {}); weakest OFDM @10 dB: {} Am {:.3}; ratio {:.2}",
        worst_non.0,
        worst_non.1,
        worst_non.2,
        worst_non.3,
        min_ofdm.0,
        min_ofdm.1,
        min_ofdm.1 / worst_non.1.max(1e-9)
    );
    if worst_non.1 > 0.5 {
        fails.push(format!(
            "non-OFDM {} Am {:.3} > 0.5",
            worst_non.0, worst_non.1
        ));
    }
    if !(min_ofdm.1 >= 1.5 * worst_non.1) {
        fails.push(format!(
            "weakest OFDM Am {:.3} ({}) not ≥ 1.5 × worst non-OFDM {:.3} ({})",
            min_ofdm.1, min_ofdm.0, worst_non.1, worst_non.0
        ));
    }
    let _ = PI;
    assert!(fails.is_empty(), "\n{}", fails.join("\n"));
}
