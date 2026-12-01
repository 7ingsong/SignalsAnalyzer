//! Tester M6, round 3 — the fine-offset stage of ADP (O-10/O-11/O-33):
//! * seed sweeps on all §14 presets (+ TANDEM) at 10 and 20 dB, real and I/Q, SR = Fd and
//!   SR ≠ Fd, plus H band 200–3000 Hz: max error vs 0.1 Hz and coverage of the truth by the
//!   k = 2 uncertainty `offset_unc_hz`;
//! * spurious-rotation guard: a record physically shifted by m·Shift (m = 1, 2, 5) plus a small
//!   residual must report the residual, not a value off by the m·K rotation;
//! * channels without an identifiable modulation (Gaussian / random-phase / QAM-64 data): the
//!   fine stage must not give a confident wrong value;
//! * Am margins of non-OFDM inputs at 10 and 20 dB vs real OFDM at 10 dB.
//!
//! Numbers are printed (`--nocapture`).

#![allow(clippy::neg_cmp_op_on_partial_ord, clippy::type_complexity)]

use std::f64::consts::TAU;

use sa_analysis::ofdm::{self, CtParams, OfdmAdpParams, Prepared};
use sa_analysis::{OpKind, Operation};
use sa_core::{Complex32, Samples, Selection, Signal, SignalParams};
use sa_dsp::fir::C64;
use sa_dsp::no_progress;
use sa_gen::{OfdmModulation, OfdmParams, Rng, add_awgn};

fn wrap(x: f64, p: f64) -> f64 {
    let r = x.rem_euclid(p);
    if r > p / 2.0 { r - p } else { r }
}

fn uniform(rng: &mut Rng) -> f64 {
    (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64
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

/// Find CT top candidate (the family of the truth, else the top) → ADP on the selection.
fn run_adp(s: &Signal, sel: &Selection, p_true: &OfdmParams) -> Option<ofdm::OfdmAdpResult> {
    let pr: Prepared = ofdm::prepare(s, sel, &no_progress).ok()?;
    let r = ofdm::find_ct(&pr.z, pr.sr, &CtParams::default(), &no_progress).ok()?;
    let ls_exp = p_true.ls() as f64 * s.info.sample_rate / p_true.fd;
    let c = *r
        .candidates
        .iter()
        .take(3)
        .find(|c| (c.ls as f64 - ls_exp).abs() <= 1.5)
        .or(r.candidates.first())?;
    let mut ap = OfdmAdpParams::new(c.lu, c.lg);
    ap.ls = Some(c.ls as f64);
    ap.band = pr.band;
    ofdm::ofdm_adp(&pr.z, pr.sr, pr.real, &ap, &no_progress).ok()
}

/// Lead decision A (round 3): a fine-stage value must be within 0.1 Hz and within
/// max(2·U, 0.002 Hz) of the truth (never a confident wrong fine value); a CP-fallback value
/// (fine lattice not resolvable — the algorithm must not assume m = 0) must be within 2·U;
/// U ≥ error is only a coverage statistic (≥ 93 % over a full sweep). Returns "covered".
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

/// Coverage statistic over a set of runs.
#[derive(Default, Debug)]
struct Cov {
    n: usize,
    covered: usize,
    fine: usize,
    fine_max: f64,
    cp: usize,
    cp_max: f64,
    cp_over_01: usize,
}

impl Cov {
    fn add(&mut self, a: &ofdm::OfdmAdpResult, e: f64, covered: bool) {
        self.n += 1;
        self.covered += usize::from(covered);
        if a.offset_method == "CP" {
            self.cp += 1;
            self.cp_max = self.cp_max.max(e);
            self.cp_over_01 += usize::from(e > 0.1);
        } else {
            self.fine += 1;
            self.fine_max = self.fine_max.max(e);
        }
    }

    fn pct(&self) -> f64 {
        100.0 * self.covered as f64 / self.n.max(1) as f64
    }

    fn report(&self, what: &str) -> String {
        format!(
            "{what}: {} runs, U covers {}/{} ({:.1} %) | fine {} (max err {:.4} Hz) | CP fallback \
             {} (max err {:.4} Hz, {} over 0.1 Hz)",
            self.n,
            self.covered,
            self.n,
            self.pct(),
            self.fine,
            self.fine_max,
            self.cp,
            self.cp_max,
            self.cp_over_01
        )
    }
}

#[derive(Default)]
struct Cell {
    errs: Vec<f64>,
    covered: usize,
    methods: Vec<String>,
    br_max: f64,
    failed: usize,
    wrong_ch: usize,
}

/// One sweep cell: `seeds` seeds, offsets spread over (−0.45, 0.45)·Shift.
fn cell(
    tag: &str,
    p0: &OfdmParams,
    snr: f64,
    band: Option<(f64, f64)>,
    seeds: u64,
    cov: &mut Cov,
    fails: &mut Vec<String>,
) -> Cell {
    let mut c = Cell::default();
    let mut rng = Rng::new(0xF1E0 ^ (p0.lu as u64) ^ ((snr as u64) << 8));
    for seed in 0..seeds {
        let mut p = p0.clone();
        p.seed = 300 + seed;
        p.offset_hz = (uniform(&mut rng) - 0.5) * 0.9 * p.shift();
        let x = add_awgn(&sa_gen::ofdm(&p), snr, 900 + seed);
        let s = Signal::new(x, p.sample_rate, "o");
        let sel = match band {
            Some((a, b)) => Selection::default().with_freq(a, b),
            None => Selection::default(),
        };
        let Some(a) = run_adp(&s, &sel, &p) else {
            c.failed += 1;
            continue;
        };
        let e = wrap(a.offset_hz - p.offset_hz, p.shift()).abs();
        c.errs.push(e);
        let covered = judge(&format!("{tag} seed {seed}"), &a, e, fails);
        cov.add(&a, e, covered);
        c.covered += usize::from(covered);
        if !covered || e > 0.1 {
            eprintln!(
                "  {tag} seed {seed}: true off {:+.4} got {:+.4} err {e:.4} (U {:.4}, {}) coarse \
                 {:+.4} (U {:.4}) | LU {} LS {:.3} lu_frac {:.4} k_frac {:?} | ch {}",
                p.offset_hz,
                a.offset_hz,
                a.offset_unc_hz,
                a.offset_method,
                a.offset_coarse_hz,
                a.offset_coarse_unc_hz,
                a.lu,
                a.ls,
                a.lu_frac,
                a.k_frac,
                a.channels
            );
        }
        if !c.methods.contains(&a.offset_method) {
            c.methods.push(a.offset_method.clone());
        }
        c.br_max = c.br_max.max((a.br - p.br()).abs() / p.br());
        if a.channels != p.channels {
            c.wrong_ch += 1;
        }
    }
    c
}

fn presets() -> Vec<(&'static str, OfdmParams, f64)> {
    vec![
        ("WinDRM", OfdmParams::windrm(8000.0), 8000.0),
        ("MIL-39", OfdmParams::mil39(8000.0), 8000.0),
        ("CIS-12", OfdmParams::cis12(8000.0), 8000.0),
        ("DRM", OfdmParams::drm(11025.0), 11025.0),
        ("test2", OfdmParams::test2(), 8000.0),
        ("TANDEM", tandem(8000.0), 7500.0),
    ]
}

/// (2) Seed sweep of the fine offset: `seeds` per cell; `full` = all cells (6 presets × =Fd/≠Fd ×
/// real/I/Q × 20/10 dB + H band 200–3000 Hz), else a short subset.
fn fine_offset_sweep(seeds: u64, full: bool, min_cov: f64) {
    let mut fails = Vec::new();
    let mut cov = Cov::default();
    let mut rows = Vec::new();
    for (name, base, other) in &presets() {
        for at_fd in [true, false] {
            for complex in [false, true] {
                for snr in [20.0, 10.0] {
                    // Short: one real =Fd 10 dB cell and one ≠Fd cell (I/Q 20 dB / real 10 dB).
                    if !full
                        && !((at_fd && !complex && snr == 10.0)
                            || (!at_fd && complex && snr == 20.0)
                            || (!at_fd && !complex && snr == 10.0))
                    {
                        continue;
                    }
                    let mut p = base.clone().with_duration(20.0);
                    p.sample_rate = if at_fd { p.fd } else { *other };
                    if complex {
                        p.complex = true;
                        // Two-sided around DC.
                        p.first_bin -= (p.first_bin + p.channels as i64 / 2).max(0);
                    }
                    let tag = format!(
                        "{name:<6} {:<4} {:<4} {snr:>2} dB",
                        if at_fd { "=Fd" } else { "≠Fd" },
                        if complex { "I/Q" } else { "real" }
                    );
                    let c = cell(&tag, &p, snr, None, seeds, &mut cov, &mut fails);
                    rows.push((tag, c));
                }
            }
        }
    }
    // H band 200–3000 Hz (real records; presets inside it).
    for (name, base, other) in &presets() {
        if *name == "DRM" {
            continue;
        }
        for at_fd in [true, false] {
            for snr in [20.0, 10.0] {
                if !full && !(at_fd != (snr == 20.0)) {
                    continue;
                }
                let mut p = base.clone().with_duration(20.0);
                p.sample_rate = if at_fd { p.fd } else { *other };
                let tag = format!(
                    "{name:<6} {:<4} H200-3000 {snr:>2} dB",
                    if at_fd { "=Fd" } else { "≠Fd" }
                );
                let c = cell(
                    &tag,
                    &p,
                    snr,
                    Some((200.0, 3000.0)),
                    seeds,
                    &mut cov,
                    &mut fails,
                );
                rows.push((tag, c));
            }
        }
    }
    for (tag, c) in &mut rows {
        let n = c.errs.len();
        c.errs.sort_by(f64::total_cmp);
        let max = c.errs.last().copied().unwrap_or(f64::NAN);
        let med = c.errs.get(n / 2).copied().unwrap_or(f64::NAN);
        eprintln!(
            "{tag}: n {n} med {med:.4} max {max:.4} Hz | U covers {}/{n} | Br max {:.1e} | \
             methods {:?} | failed {} wrong ch {}",
            c.covered, c.br_max, c.methods, c.failed, c.wrong_ch
        );
        if c.failed > 0 {
            fails.push(format!("{tag}: {} ADP failures", c.failed));
        }
        if c.br_max > 1e-5 {
            fails.push(format!("{tag}: Br rel {:.1e}", c.br_max));
        }
        if c.wrong_ch > 0 {
            fails.push(format!("{tag}: wrong channel count in {} runs", c.wrong_ch));
        }
    }
    let rep = cov.report("fine-offset sweep");
    eprintln!("{rep}");
    if cov.pct() < min_cov {
        fails.push(format!("coverage below {min_cov} %: {rep}"));
    }
    assert!(fails.is_empty(), "\n{}", fails.join("\n"));
}

/// Short version (default suite): 2 seeds on a subset of cells.
#[test]
fn fine_offset_seed_sweep_short() {
    fine_offset_sweep(2, false, 85.0);
}

/// Full sweep: 12 seeds × 68 cells (816 runs).
#[test]
#[ignore = "long sweep: run with cargo test --release -- --ignored before milestone commit"]
fn fine_offset_seed_sweep_full() {
    fine_offset_sweep(12, true, 93.0);
}

// ---------------------------------------------------------------------------------------------
// (3) Spurious-rotation guard
// ---------------------------------------------------------------------------------------------

/// A record moved by m·Shift + r: the reported offset must be wrap(o₀ + r), not off by the
/// spurious m·K·Br (mod Br/2M) rotation. Real records are shifted physically with the Shift
/// operation (T-20); I/Q through the generator's offset (same absolute-time rotation).
/// Judged by [`judge`]; coverage ≥ `min_cov` %.
fn spurious_guard(full: bool, min_cov: f64) {
    let mut fails = Vec::new();
    let mut cov = Cov::default();
    for (name, base, other) in &presets() {
        for at_fd in [true, false] {
            let ms: &[i32] = if full { &[1, 2, 5, -1, -2] } else { &[2, -1] };
            for &m in ms {
                let conds: &[(bool, f64)] = if full {
                    &[(false, 20.0), (false, 10.0), (true, 10.0)]
                } else if at_fd {
                    &[(false, 10.0)]
                } else {
                    &[(true, 10.0)]
                };
                for &(complex, snr) in conds {
                    let rs: &[f64] = if full { &[0.7, -1.9] } else { &[0.7] };
                    for &r in rs {
                        let mut p = base.clone().with_duration(20.0);
                        p.sample_rate = if at_fd { p.fd } else { *other };
                        p.complex = complex;
                        let o0 = 0.13 * p.shift();
                        let mv = f64::from(m) * p.shift() + r;
                        // Keep a real record's band inside (0, SR/2).
                        let lo = p.channel_freq(0) + o0 + mv;
                        let hi = p.channel_freq(p.channels - 1) + o0 + mv;
                        if !complex && (lo < 60.0 || hi > p.sample_rate / 2.0 - 60.0) {
                            continue;
                        }
                        p.offset_hz = o0;
                        let s = if complex {
                            p.offset_hz = o0 + mv;
                            Signal::new(add_awgn(&sa_gen::ofdm(&p), snr, 5), p.sample_rate, "o")
                        } else {
                            let s0 = Signal::new(
                                add_awgn(&sa_gen::ofdm(&p), snr, 5),
                                p.sample_rate,
                                "o",
                            );
                            let mut op = Operation::new(OpKind::Shift);
                            op.params.hz = Some(mv);
                            op.apply(
                                &s0,
                                &Selection::default(),
                                &SignalParams::default(),
                                &no_progress,
                            )
                            .unwrap()
                            .signal
                        };
                        let tag = format!(
                            "{name} {} m {m:+} r {r:+} {} {snr} dB",
                            if at_fd { "=Fd" } else { "≠Fd" },
                            if complex { "I/Q" } else { "real" }
                        );
                        let Some(a) = run_adp(&s, &Selection::default(), &p) else {
                            fails.push(format!("{tag}: ADP failed"));
                            continue;
                        };
                        let want = wrap(o0 + r, p.shift());
                        let e = wrap(a.offset_hz - want, p.shift()).abs();
                        let covered = judge(&tag, &a, e, &mut fails);
                        cov.add(&a, e, covered);
                        if !covered || e > 0.1 {
                            eprintln!(
                                "{tag}: offset {:+.4} want {want:+.4} err {e:.4} (coarse {:+.4}, \
                                 {}, U {:.4}), m·K·Br {:.3}",
                                a.offset_hz,
                                a.offset_coarse_hz,
                                a.offset_method,
                                a.offset_unc_hz,
                                f64::from(m) * p.k() * p.br()
                            );
                        }
                    }
                }
            }
        }
    }
    let rep = cov.report("spurious-rotation guard");
    eprintln!("{rep}");
    if cov.pct() < min_cov {
        fails.push(format!("coverage below {min_cov} %: {rep}"));
    }
    assert!(fails.is_empty(), "\n{}", fails.join("\n"));
}

#[test]
fn spurious_rotation_guard_short() {
    spurious_guard(false, 85.0);
}

#[test]
#[ignore = "long sweep: run with cargo test --release -- --ignored before milestone commit"]
fn spurious_rotation_guard_full() {
    spurious_guard(true, 93.0);
}

// ---------------------------------------------------------------------------------------------
// (4) Channels without an identifiable modulation
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
enum Data {
    Gaussian,
    RandomPhase,
    Qam64,
    /// Random phase but every 4th channel a constant pilot.
    RandomPhasePilots,
}

/// Minimal continuous-time OFDM like `sa_gen::ofdm`, with arbitrary channel data.
#[allow(clippy::too_many_arguments)]
fn custom_ofdm(
    fd: f64,
    lu: usize,
    lg: usize,
    channels: usize,
    first_bin: i64,
    sr: f64,
    symbols: usize,
    offset: f64,
    data: Data,
    complex: bool,
    seed: u64,
) -> Samples {
    let mut rng = Rng::new(seed);
    let ls = (lu + lg) as f64;
    let n = (symbols as f64 * ls * sr / fd).floor() as usize;
    let ratio = fd / sr;
    let gauss = |rng: &mut Rng| {
        let u1 = uniform(rng).max(1e-300);
        let u2 = uniform(rng);
        (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos()
    };
    let x: Vec<Vec<C64>> = (0..symbols)
        .map(|_| {
            (0..channels)
                .map(|c| match data {
                    Data::Gaussian => C64::new(gauss(&mut rng), gauss(&mut rng)) / 2f64.sqrt(),
                    Data::RandomPhase => C64::from_polar(1.0, TAU * uniform(&mut rng)),
                    Data::RandomPhasePilots if c % 4 == 0 => C64::new(1.4, 0.0),
                    Data::RandomPhasePilots => C64::from_polar(1.0, TAU * uniform(&mut rng)),
                    Data::Qam64 => {
                        let lv = |v: u64| (2.0 * (v % 8) as f64 - 7.0) / 42f64.sqrt();
                        C64::new(lv(rng.next_u64()), lv(rng.next_u64()))
                    }
                })
                .collect()
        })
        .collect();
    let scale = 0.25 / (channels as f64 / if complex { 1.0 } else { 2.0 }).sqrt();
    let out: Vec<C64> = (0..n)
        .map(|i| {
            let u = i as f64 * ratio;
            let k = ((u / ls).floor() as usize).min(symbols - 1);
            let mpos = u - k as f64 * ls - lg as f64;
            let mut s = C64::new(0.0, 0.0);
            for (c, v) in x[k].iter().enumerate() {
                let b = (first_bin + c as i64) as f64;
                s += v * C64::from_polar(1.0, TAU * (b * mpos / lu as f64).fract());
            }
            s * scale * C64::from_polar(1.0, TAU * (i as f64 * offset / sr).fract())
        })
        .collect();
    if complex {
        out.iter()
            .map(|v| Complex32::new(v.re as f32, v.im as f32))
            .collect::<Vec<_>>()
            .into()
    } else {
        out.iter().map(|v| v.re as f32).collect::<Vec<f32>>().into()
    }
}

/// The fine stage must not give a confident wrong value (lead decision B): judged by [`judge`]
/// (fine ≤ 0.1 Hz and ≤ 2·U; CP fallback ≤ 2·U), coverage ≥ `min_cov` %.
fn unidentifiable(seeds: u64, full: bool, min_cov: f64) {
    let mut fails = Vec::new();
    let mut cov = Cov::default();
    // (name, fd, lu, lg, channels, first_bin, sr)
    let geoms = [
        (
            "test2-like",
            6400.0,
            80usize,
            16usize,
            30usize,
            5i64,
            6400.0,
        ),
        ("test2-like ≠Fd", 6400.0, 80, 16, 30, 5, 8000.0),
        ("CIS-12-like", 7200.0, 36, 24, 12, 4, 8000.0),
        ("WinDRM-like", 37.495728 * 215.0, 172, 43, 51, 7, 8000.0),
    ];
    for (gname, fd, lu, lg, ch, fb, sr) in geoms {
        for data in [
            Data::Gaussian,
            Data::RandomPhase,
            Data::Qam64,
            Data::RandomPhasePilots,
        ] {
            let conds: &[(bool, f64)] = if full {
                &[(false, 20.0), (false, 10.0), (true, 10.0)]
            } else {
                &[(false, 10.0), (true, 10.0)]
            };
            for &(complex, snr) in conds {
                for seed in 0..seeds {
                    let shift = fd / lu as f64;
                    let off = (0.31 - 0.17 * seed as f64) * shift;
                    let symbols = (20.0 * fd / (lu + lg) as f64) as usize;
                    let x = custom_ofdm(
                        fd,
                        lu,
                        lg,
                        ch,
                        fb,
                        sr,
                        symbols,
                        off,
                        data,
                        complex,
                        50 + seed,
                    );
                    let s = Signal::new(add_awgn(&x, snr, 70 + seed), sr, "u");
                    let mut p = OfdmParams::test2();
                    p.fd = fd;
                    p.lu = lu;
                    p.lg = lg;
                    let tag = format!(
                        "{gname} {data:?} {} {snr} dB s{seed}",
                        if complex { "I/Q" } else { "real" }
                    );
                    let Some(a) = run_adp(&s, &Selection::default(), &p) else {
                        fails.push(format!("{tag}: ADP failed"));
                        continue;
                    };
                    let e = wrap(a.offset_hz - off, shift).abs();
                    let covered = judge(&tag, &a, e, &mut fails);
                    cov.add(&a, e, covered);
                    if !covered || e > 0.1 {
                        eprintln!(
                            "{tag}: err {e:.4} (U {:.4}, {}) coarse err {:.4} (U {:.4}) | ADP LU {} \
                             LG {} LS {:.2} (true {lu}/{lg} at Fd) Am {:.3}",
                            a.offset_unc_hz,
                            a.offset_method,
                            wrap(a.offset_coarse_hz - off, shift).abs(),
                            a.offset_coarse_unc_hz,
                            a.lu,
                            a.lg,
                            a.ls,
                            a.am
                        );
                    }
                }
            }
        }
    }
    let rep = cov.report("unidentifiable modulation");
    eprintln!("{rep}");
    if cov.pct() < min_cov {
        fails.push(format!("coverage below {min_cov} %: {rep}"));
    }
    assert!(fails.is_empty(), "\n{}", fails.join("\n"));
}

#[test]
fn unidentifiable_modulation_short() {
    unidentifiable(1, false, 85.0);
}

#[test]
#[ignore = "long sweep: run with cargo test --release -- --ignored before milestone commit"]
fn unidentifiable_modulation_full() {
    unidentifiable(4, true, 93.0);
}

// ---------------------------------------------------------------------------------------------
// (5) Am margins at 10 and 20 dB
// ---------------------------------------------------------------------------------------------

fn top_am(x: &Samples, sr: f64) -> (usize, usize, f64) {
    let s = Signal::new(x.clone(), sr, "x");
    let pr = ofdm::prepare(&s, &Selection::default(), &no_progress).unwrap();
    ofdm::find_ct(&pr.z, pr.sr, &CtParams::default(), &no_progress)
        .ok()
        .and_then(|r| r.candidates.first().map(|c| (c.lu, c.lg, c.am)))
        .unwrap_or((0, 0, 0.0))
}

fn am_margins(seeds: &[u64]) {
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
    let mut fails = Vec::new();
    let mut summary = Vec::new();
    for snr in [20.0, 10.0] {
        let mut worst = (String::new(), 0.0f64);
        for &seed in seeds {
            let mut g = sa_gen::PseudoOfdmParams::mt63_like(20.0);
            g.seed = seed;
            let cases: Vec<(&str, Samples)> = vec![
                ("noise", sa_gen::white_noise(n, 0.3, false, seed)),
                ("tone", sa_gen::tone(sr, n, 1000.0, 0.5, 0.0)),
                ("FSK-2 50", fsk(2, 50.0, 200.0, seed)),
                ("FSK-2 100/850", fsk(2, 100.0, 850.0, seed)),
                ("MFSK-16", fsk(16, 15.625, 15.625, seed)),
                ("MFSK-8", fsk(8, 125.0, 125.0, seed)),
                (
                    "BPSK rect 100",
                    shaped(
                        sa_gen::Constellation::Bpsk,
                        sa_gen::Pulse::Rect,
                        100.0,
                        seed,
                    ),
                ),
                (
                    "BPSK rect 50",
                    shaped(sa_gen::Constellation::Bpsk, sa_gen::Pulse::Rect, 50.0, seed),
                ),
                (
                    "QPSK rect 200",
                    shaped(
                        sa_gen::Constellation::Qpsk,
                        sa_gen::Pulse::Rect,
                        200.0,
                        seed,
                    ),
                ),
                (
                    "QPSK RRC 1200",
                    shaped(sa_gen::Constellation::Qpsk, rrc, 1200.0, seed),
                ),
                (
                    "QAM16 RRC 2400",
                    shaped(sa_gen::Constellation::Qam16, rrc, 2400.0, seed),
                ),
                ("pseudo MT-63", sa_gen::pseudo_ofdm(&g)),
            ];
            for (name, x) in cases {
                let (lu, lg, am) = top_am(&add_awgn(&x, snr, 100 + seed), sr);
                if am > worst.1 {
                    worst = (format!("{name} s{seed} (LU {lu} LG {lg})"), am);
                }
            }
        }
        let mut weakest = (String::new(), f64::INFINITY);
        for (name, base) in [
            ("WinDRM@8000", OfdmParams::windrm(8000.0)),
            ("MIL-39@8000", OfdmParams::mil39(8000.0)),
            ("CIS-12@8000", OfdmParams::cis12(8000.0)),
            ("DRM@11025", OfdmParams::drm(11025.0)),
            ("test2@Fd", OfdmParams::test2()),
            ("TANDEM@7500", tandem(7500.0)),
        ] {
            for &seed in seeds {
                let mut p = base.clone().with_duration(20.0);
                p.seed = seed;
                let (_, _, am) =
                    top_am(&add_awgn(&sa_gen::ofdm(&p), 10.0, 40 + seed), p.sample_rate);
                if am < weakest.1 {
                    weakest = (format!("{name} s{seed}"), am);
                }
            }
        }
        let ratio = weakest.1 / worst.1.max(1e-9);
        summary.push(format!(
            "non-OFDM @{snr} dB worst {} Am {:.3}; OFDM @10 dB weakest {} Am {:.3}; ratio {ratio:.2}",
            worst.0, worst.1, weakest.0, weakest.1
        ));
        if worst.1 > 0.5 || ratio < 1.5 {
            fails.push(summary.last().unwrap().clone());
        }
    }
    for s in &summary {
        eprintln!("{s}");
    }
    assert!(fails.is_empty(), "\n{}", fails.join("\n"));
}

/// Short: seed 2 (it holds the worst non-OFDM case of round 2/3, BPSK rect 100 Bd).
#[test]
fn am_margins_short() {
    am_margins(&[2]);
}

#[test]
#[ignore = "long sweep: run with cargo test --release -- --ignored before milestone commit"]
fn am_margins_full() {
    am_margins(&[1, 2, 3]);
}

/// Find CT at SR ≠ Fd gives LU within ±1 sample of the fractional truth; ADP must refine it
/// (not keep the integer) — seen in the sweep: TANDEM @7500 got LU 239 (true 240.0) → offset
/// 5.09 Hz off with k = 2 uncertainty 0.063 Hz; CIS-12 @8000 LU 39 (true 40.0) → 46 Hz off.
#[test]
fn adp_refines_off_by_one_lu() {
    let mut fails = Vec::new();
    let cases: Vec<(&str, OfdmParams, &[(usize, usize, f64)])> = vec![
        (
            "TANDEM@7500",
            tandem(7500.0),
            &[
                (239, 56, 295.0),
                (240, 55, 295.0),
                (241, 54, 295.0),
                (240, 56, 296.0),
            ],
        ),
        (
            "CIS-12@8000",
            OfdmParams::cis12(8000.0),
            &[(39, 28, 67.0), (40, 27, 67.0), (41, 26, 67.0)],
        ),
        (
            "WinDRM@8000",
            OfdmParams::windrm(8000.0),
            &[(170, 43, 213.0), (171, 42, 213.0), (172, 41, 213.0)],
        ),
    ];
    for (name, base, inputs) in cases {
        for snr in [20.0, 10.0] {
            let mut p = base.clone().with_duration(20.0);
            p.offset_hz = 0.21 * p.shift();
            let s = Signal::new(add_awgn(&sa_gen::ofdm(&p), snr, 3), p.sample_rate, "o");
            let pr = ofdm::prepare(&s, &Selection::default(), &no_progress).unwrap();
            let lu_true = p.lu as f64 * p.sample_rate / p.fd;
            for &(lu, lg, ls) in inputs {
                let mut ap = OfdmAdpParams::new(lu, lg);
                ap.ls = Some(ls);
                ap.band = pr.band;
                let a = ofdm::ofdm_adp(&pr.z, pr.sr, pr.real, &ap, &no_progress).unwrap();
                let e = wrap(a.offset_hz - p.offset_hz, p.shift()).abs();
                eprintln!(
                    "{name} {snr} dB input {lu}/{lg}/{ls}: lu_frac {:.4} (true {lu_true:.4}) offset err \
                     {e:.4} (unc {:.4}, {}) Br rel {:.1e}",
                    a.lu_frac,
                    a.offset_unc_hz,
                    a.offset_method,
                    (a.br - p.br()).abs() / p.br()
                );
                if (a.lu_frac - lu_true).abs() > 0.05 || !(e <= 0.1) {
                    fails.push(format!(
                        "{name} {snr} dB input LU {lu}: lu_frac {:.4} (true {lu_true:.4}), offset err {e:.4} Hz (unc {:.4})",
                        a.lu_frac, a.offset_unc_hz
                    ));
                }
            }
        }
    }
    assert!(fails.is_empty(), "\n{}", fails.join("\n"));
}

/// A strong regular pilot comb (every 4th channel a boosted pilot, data random-phase) must not
/// hide the CP triangle: Find CT top = the true LU/LG.
#[test]
fn pilot_comb_find_ct() {
    let mut fails = Vec::new();
    for (sr, complex) in [(6400.0, false), (8000.0, false), (6400.0, true)] {
        for seed in 0..3u64 {
            let x = custom_ofdm(
                6400.0,
                80,
                16,
                30,
                5,
                sr,
                1333,
                7.0,
                Data::RandomPhasePilots,
                complex,
                50 + seed,
            );
            let s = Signal::new(add_awgn(&x, 20.0, 70 + seed), sr, "u");
            let pr = ofdm::prepare(&s, &Selection::default(), &no_progress).unwrap();
            let r = ofdm::find_ct(&pr.z, pr.sr, &CtParams::default(), &no_progress).unwrap();
            let ls_exp = 96.0 * sr / 6400.0;
            let top: Vec<_> = r
                .candidates
                .iter()
                .take(3)
                .map(|c| (c.lu, c.lg, (c.am * 1000.0).round() / 1000.0))
                .collect();
            let hit = r
                .candidates
                .iter()
                .position(|c| (c.ls as f64 - ls_exp).abs() <= 1.01);
            eprintln!(
                "pilot comb SR {sr} {} s{seed}: top3 {top:?}, true at {hit:?}, LU peaks {:?}",
                if complex { "I/Q" } else { "real" },
                r.lu_peaks.iter().map(|p| p.0).collect::<Vec<_>>()
            );
            if hit != Some(0) {
                fails.push(format!(
                    "SR {sr} complex {complex} s{seed}: true triangle at {hit:?}, top {top:?}"
                ));
            }
        }
    }
    assert!(fails.is_empty(), "\n{}", fails.join("\n"));
}

/// Exact repros of the two large sweep outliers (seed 11 of TANDEM ≠Fd real 10 dB, seed 5 of
/// CIS-12 ≠Fd H 200–3000 10 dB): ADP returned an integer LU one sample off and an offset
/// 5.09 / 46.4 Hz off with a small k = 2 uncertainty.
#[test]
fn sweep_outlier_repros() {
    let mut fails = Vec::new();
    for (name, base, off, band) in [
        ("TANDEM@7500 seed 11", tandem(7500.0), -1.7923, None),
        (
            "CIS-12@8000 H200-3000 seed 5",
            OfdmParams::cis12(8000.0),
            38.2630,
            Some((200.0, 3000.0)),
        ),
    ] {
        let mut p = base.with_duration(20.0);
        let seed = if name.contains("seed 11") { 11 } else { 5 };
        p.seed = 300 + seed;
        p.offset_hz = off;
        let s = Signal::new(
            add_awgn(&sa_gen::ofdm(&p), 10.0, 900 + seed),
            p.sample_rate,
            "o",
        );
        let sel = band.map_or(Selection::default(), |(a, b)| {
            Selection::default().with_freq(a, b)
        });
        let pr = ofdm::prepare(&s, &sel, &no_progress).unwrap();
        let r = ofdm::find_ct(&pr.z, pr.sr, &CtParams::default(), &no_progress).unwrap();
        let top: Vec<_> = r
            .candidates
            .iter()
            .take(3)
            .map(|c| (c.lu, c.lg, c.ls))
            .collect();
        let a = run_adp(&s, &sel, &p).unwrap();
        let e = wrap(a.offset_hz - off, p.shift()).abs();
        eprintln!(
            "{name}: Find CT top3 {top:?}; ADP LU {} lu_frac {:.4} (true {:.4}) offset {:+.4} (true {off:+.4}, err {e:.4}, unc {:.4}, {})",
            a.lu,
            a.lu_frac,
            p.lu as f64 * p.sample_rate / p.fd,
            a.offset_hz,
            a.offset_unc_hz,
            a.offset_method
        );
        if !(e <= 0.1) {
            fails.push(format!(
                "{name}: offset err {e:.4} Hz (unc {:.4})",
                a.offset_unc_hz
            ));
        }
    }
    assert!(fails.is_empty(), "\n{}", fails.join("\n"));
}
