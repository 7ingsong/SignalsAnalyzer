//! T-25 / K-6 tester suite: golden grids with known T / spacing / offset / N / K at 8000,
//! 11025 and 48000 Hz (real and I/Q), I/Q-vs-real equivalence, the verdicts (SingleTone,
//! AllTonesOn, SteadyTones, NoGrid, Silence), selections (mid-symbol start, file end, empty,
//! minimum length), an H band narrower than the grid, sample-rate edges (8 kHz … 100 MHz),
//! cancellation and progress, determinism, result invariants, the CSV tables and the
//! classifier hook (K-6) end to end. The wider SNR sweep is in `slow_t25t_multitone_tester.rs`.

mod t25_common;

use std::f64::consts::TAU;
use std::ops::ControlFlow;
use std::sync::Mutex;

use sa_analysis::OpError;
use sa_analysis::multitone::{
    self, CONFIDENT, MultitoneParams, MultitoneResult, Verdict, matrix_table, multitone,
    tone_histogram_table,
};
use sa_core::{Complex32, Samples, Selection, Signal};
use sa_gen::{MultitoneGridParams, ToneKeying};
use t25_common::*;

/// Every structural invariant a result must satisfy (any verdict).
fn invariants(r: &MultitoneResult) {
    let nc = r.columns();
    assert_eq!(r.levels_db.len(), r.symbols * nc, "levels size");
    assert_eq!(r.on.len(), r.symbols * nc, "on size");
    assert_eq!(r.tone_counts.len(), nc, "tone_counts size");
    assert!(
        (0.0..=1.0).contains(&r.confidence),
        "confidence {}",
        r.confidence
    );
    assert_eq!(
        r.confident,
        r.verdict == Verdict::Grid && r.confidence >= CONFIDENT,
        "confident flag vs verdict/confidence: {:?} {}",
        r.verdict,
        r.confidence
    );
    assert!(r.range.0 <= r.range.1);
    if r.symbols == 0 {
        return;
    }
    assert_eq!(r.tones_per_symbol.len(), r.symbols);
    for k in 0..r.symbols {
        let row = r.on[k * nc..(k + 1) * nc].iter().filter(|&&b| b).count();
        assert_eq!(row, r.tones_per_symbol[k], "tones_per_symbol[{k}]");
    }
    for c in 0..nc {
        let col = (0..r.symbols).filter(|&k| r.on[k * nc + c]).count();
        assert_eq!(col, r.tone_counts[c], "tone_counts[{c}]");
    }
    assert_eq!(
        r.histogram.iter().sum::<usize>(),
        r.symbols,
        "histogram total"
    );
    for (k, &n) in r.histogram.iter().enumerate() {
        let want = r.tones_per_symbol.iter().filter(|&&t| t == k).count();
        assert_eq!(n, want, "histogram[{k}]");
    }
    assert!(r.k_min <= r.k_median && r.k_median <= r.k_max, "k order");
    assert!(r.k_mean >= r.k_min as f64 - 1e-9 && r.k_mean <= r.k_max as f64 + 1e-9);
    assert_eq!(
        r.positions,
        r.tone_counts.iter().filter(|&&c| c > 0).count(),
        "N = positions ever on"
    );
    assert!(r.positions <= nc);
    if nc > 0 {
        // Columns are the grid from the lowest to the highest active position.
        assert!(
            r.tone_counts[0] > 0 && r.tone_counts[nc - 1] > 0,
            "edge columns used"
        );
        let (lo, hi) = r.active_band.expect("active band");
        assert!((lo - r.tone_freqs[0]).abs() < 1e-9 && (hi - r.tone_freqs[nc - 1]).abs() < 1e-9);
        for w in r.tone_freqs.windows(2) {
            assert!(
                ((w[1] - w[0]) / r.spacing_hz - 1.0).abs() < 1e-6,
                "columns spaced {} vs {}",
                w[1] - w[0],
                r.spacing_hz
            );
        }
        // Columns sit on the grid offset + j·spacing.
        let d = ((r.tone_freqs[0] - r.grid_offset_hz) / r.spacing_hz).rem_euclid(1.0);
        assert!(d.min(1.0 - d) < 1e-6, "column 0 off the grid by {d}");
    }
    if r.br > 0.0 {
        assert!((r.br * r.symbol_len_s - 1.0).abs() < 1e-9);
        assert!((r.spacing_hz / r.br - 1.0).abs() < 1e-9, "spacing = 1/T");
        assert!((0.0..1.0).contains(&r.grid_offset_frac));
        assert!((r.grid_offset_hz - r.grid_offset_frac * r.spacing_hz).abs() < 1e-6);
        // Matrix rows lie inside the selection.
        assert!(
            r.first_symbol_sample >= r.range.0 as f64 - 0.5,
            "first symbol {} before {}",
            r.first_symbol_sample,
            r.range.0
        );
        assert!(
            r.symbol_start(r.symbols) <= r.range.1 as f64 + 0.5,
            "last symbol ends {} after {}",
            r.symbol_start(r.symbols),
            r.range.1
        );
        assert!(r.symbols <= DEFAULT_MAX_SYMBOLS_CAP);
    }
}

const DEFAULT_MAX_SYMBOLS_CAP: usize = multitone::DEFAULT_MAX_SYMBOLS;

/// Grid offset error, fraction of the spacing (the offset is the tone frequency mod spacing).
fn offset_err(p: &MultitoneGridParams, r: &MultitoneResult) -> f64 {
    let g = (p.tone_freq(0) / p.baud).rem_euclid(1.0);
    ((r.grid_offset_frac - g + 0.5).rem_euclid(1.0) - 0.5).abs()
}

fn report(tag: &str, p: &MultitoneGridParams, r: &MultitoneResult) {
    eprintln!(
        "{tag}: verdict {:?} conf {:.2} Br {:.6} (true {:.6}, rel err {:.2e}) offset err {:.3} % \
         N {} K {}/{}/{} symbols {} matrix acc {:.4}",
        r.verdict,
        r.confidence,
        r.br,
        p.baud,
        (r.br / p.baud - 1.0).abs(),
        100.0 * offset_err(p, r),
        r.positions,
        r.k_min,
        r.k_median,
        r.k_max,
        r.symbols,
        matrix_accuracy(p, r)
    );
}

/// The golden check: T, Br, spacing to `tol`, the offset to 0.5 % of the spacing (plus the
/// spacing error carried over the distance from 0 Hz), N, K, matrix accuracy ≥ 0.99.
fn golden(tag: &str, p: &MultitoneGridParams, snr: f64, tol: f64) -> MultitoneResult {
    let r = analyse(samples(p, Some(snr)), p.sample_rate, Selection::default());
    report(tag, p, &r);
    invariants(&r);
    assert_eq!(r.verdict, Verdict::Grid, "{tag}: {r:?}");
    assert!(r.confident, "{tag}: {r:?}");
    check_grid(p, &r, tol);
    check_k(p, &r);
    let carry = (r.spacing_hz / p.baud - 1.0).abs() * p.tone_freq(0).abs() / p.baud;
    let oe = offset_err(p, &r);
    assert!(
        oe <= 0.005 + carry,
        "{tag}: offset error {oe} (carry {carry})"
    );
    let acc = matrix_accuracy(p, &r);
    assert!(acc >= 0.99, "{tag}: matrix accuracy {acc}");
    r
}

// ---------------------------------------------------------------------------------------
// Golden grids (T-25: Br within 1e-4 relative on ≥ 200 clean symbols at 20 dB).
// ---------------------------------------------------------------------------------------

#[test]
fn golden_8000_real_non_integer_t() {
    // T = 8000 / 41.3 = 193.70 samples, 24 positions 512.7 … 1462.6 Hz, K 3…5, 270 symbols.
    let p = grid(8000.0, 24, 512.7, 41.3, (3, 5), 6.6);
    golden("8000 real", &p, 20.0, 1e-4);
}

#[test]
fn golden_8000_iq_negative_band() {
    let mut p = grid(8000.0, 30, -1400.0, 55.55, (2, 6), 4.6);
    p.complex = true;
    p.seed = 23;
    golden("8000 I/Q", &p, 20.0, 1e-4);
}

#[test]
fn golden_11025_real_with_offset_constant_k() {
    let mut p = grid(11025.0, 40, 700.0, 37.9, (5, 5), 7.0);
    p.offset_hz = 3.1;
    p.seed = 31;
    let r = golden("11025 real", &p, 20.0, 1e-4);
    assert_eq!(r.k_constant, Some(5));
}

#[test]
fn golden_11025_iq() {
    let mut p = grid(11025.0, 20, 300.0, 66.6, (4, 7), 4.0);
    p.complex = true;
    p.seed = 37;
    golden("11025 I/Q", &p, 20.0, 1e-4);
}

#[test]
fn golden_48000_real_integer_t_with_offset() {
    // T = 512 samples exactly.
    let mut p = grid(48000.0, 32, 1500.0, 93.75, (7, 10), 2.8);
    p.offset_hz = -11.4;
    p.seed = 41;
    golden("48000 real", &p, 20.0, 1e-4);
}

#[test]
fn golden_48000_iq_wide() {
    let mut p = grid(48000.0, 50, -2000.0, 101.3, (6, 9), 2.4);
    p.complex = true;
    p.seed = 43;
    golden("48000 I/Q", &p, 20.0, 1e-4);
}

/// I/Q and real versions of the same grid give the same T, N, K and matrix.
#[test]
fn iq_and_real_agree() {
    let mut p = grid(11025.0, 24, 800.0, 47.3, (3, 6), 5.5);
    p.seed = 51;
    let rr = analyse(samples(&p, Some(25.0)), p.sample_rate, Selection::default());
    p.complex = true;
    let ri = analyse(samples(&p, Some(25.0)), p.sample_rate, Selection::default());
    report("real", &p, &rr);
    report("I/Q", &p, &ri);
    invariants(&rr);
    invariants(&ri);
    assert!(rr.confident && ri.confident);
    assert!(
        (rr.br / ri.br - 1.0).abs() < 1e-4,
        "Br {} vs {}",
        rr.br,
        ri.br
    );
    assert_eq!(rr.positions, ri.positions);
    assert_eq!(rr.k_constant, ri.k_constant);
    assert_eq!(rr.k_median, ri.k_median);
    assert!((rr.tone_freqs[0] - ri.tone_freqs[0]).abs() < 0.02 * p.baud);
    assert!(
        (rr.first_symbol_sample - ri.first_symbol_sample).abs() < 0.05 * p.sample_rate / p.baud
    );
    assert!(matrix_accuracy(&p, &rr) >= 0.99 && matrix_accuracy(&p, &ri) >= 0.99);
}

// ---------------------------------------------------------------------------------------
// Verdicts.
// ---------------------------------------------------------------------------------------

#[test]
fn k1_is_single_tone_at_several_rates() {
    for (sr, cplx, first, br) in [(11025.0, false, 900.0, 45.0), (48000.0, true, -600.0, 80.0)] {
        let mut p = grid(sr, 12, first, br, (1, 1), 4.0);
        p.complex = cplx;
        let r = analyse(samples(&p, Some(25.0)), sr, Selection::default());
        invariants(&r);
        assert_eq!(r.verdict, Verdict::SingleTone, "{sr} {cplx}: {r:?}");
        assert!(!r.confident);
        assert!((r.br / br - 1.0).abs() < 1e-3, "Br {}", r.br);
        assert_eq!(r.k_median, 1);
    }
}

/// K = N with the generator: every tone on in every symbol, continuous phase — no keying at
/// all, so steady tones (or all-tones-on), never a confident grid.
#[test]
fn k_equals_n_is_never_a_confident_grid() {
    let p = grid(8000.0, 10, 1000.0, 50.0, (10, 10), 4.0);
    let r = analyse(samples(&p, Some(25.0)), 8000.0, Selection::default());
    invariants(&r);
    assert!(!r.confident, "{r:?}");
    // The label itself (NoGrid today, expected SteadyTones) is in t25t_multitone_findings.rs.
    assert_ne!(r.verdict, Verdict::Grid, "{r:?}");
}

/// OFDM without a CP: every grid position on in every symbol, keyed in phase (QPSK) at the
/// symbol boundaries: never a confident grid (the AllTonesOn label the requirement expects
/// is checked in t25t_multitone_findings.rs).
#[test]
fn phase_keyed_tones_on_every_position_are_not_a_grid() {
    let (sr, br, n, first) = (8000.0, 50.0, 16usize, 1000.0);
    let len = (sr * 5.0) as usize;
    let t = sr / br;
    let mut rng = sa_gen::Rng::new(9);
    let syms = (len as f64 / t).ceil() as usize + 1;
    let ph: Vec<Vec<f64>> = (0..syms)
        .map(|_| {
            (0..n)
                .map(|_| TAU / 4.0 * (rng.next_u64() % 4) as f64)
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
    let r = analyse(
        sa_gen::add_awgn(&Samples::from(y), 25.0, 4),
        sr,
        Selection::default(),
    );
    invariants(&r);
    eprintln!(
        "phase-keyed all-on: {:?} Br {} {:?}",
        r.verdict, r.br, r.warnings
    );
    assert!(!r.confident, "{r:?}");
    assert_ne!(r.verdict, Verdict::Grid, "{}", r.verdict_text());
}

/// Steady tones: a sparse set (gaps between them) is SteadyTones; a contiguous comb on a
/// 50 Hz grid is never a grid (its label: t25t_multitone_findings.rs).
#[test]
fn steady_tones_are_not_a_grid() {
    let tones: Vec<(f64, f64, f64)> = [800.0, 1000.0, 1350.0]
        .iter()
        .enumerate()
        .map(|(c, f)| (*f, 0.1, c as f64))
        .collect();
    let x = sa_gen::multitone(8000.0, 40000, &tones);
    let r = analyse(sa_gen::add_awgn(&x, 30.0, 3), 8000.0, Selection::default());
    invariants(&r);
    assert_eq!(r.verdict, Verdict::SteadyTones, "{}", r.verdict_text());
    assert!(!r.confident);
    let tones: Vec<(f64, f64, f64)> = (0..6)
        .map(|c| (800.0 + 50.0 * c as f64, 0.1, c as f64))
        .collect();
    let x = sa_gen::multitone(8000.0, 40000, &tones);
    let r = analyse(sa_gen::add_awgn(&x, 30.0, 3), 8000.0, Selection::default());
    invariants(&r);
    assert!(!r.confident, "{r:?}");
    assert_ne!(r.verdict, Verdict::Grid, "{}", r.verdict_text());
}

#[test]
fn noise_real_and_iq_is_no_grid() {
    for cplx in [false, true] {
        let x = sa_gen::white_noise(60000, 0.3, cplx, 19);
        let r = analyse(x, 8000.0, Selection::default());
        invariants(&r);
        assert!(!r.confident, "{cplx}: {r:?}");
        assert_eq!(r.verdict, Verdict::NoGrid, "{cplx}: {}", r.verdict_text());
    }
}

#[test]
fn silence_real_iq_and_with_h_band() {
    for x in [
        Samples::from(vec![0.0f32; 16000]),
        Samples::from(vec![Complex32::new(0.0, 0.0); 16000]),
    ] {
        for sel in [
            Selection::default(),
            Selection::default().with_freq(500.0, 1500.0),
        ] {
            let r = analyse(x.clone(), 8000.0, sel);
            invariants(&r);
            assert_eq!(r.verdict, Verdict::Silence);
            assert_eq!((r.symbols, r.positions, r.br), (0, 0, 0.0));
            assert!(r.verdict_text().contains("Silence"));
        }
    }
    // Silence inside a V selection of a record that has a grid elsewhere.
    let p = grid(8000.0, 12, 1000.0, 50.0, (3, 3), 2.0);
    let Samples::Real(g) = samples(&p, None) else {
        unreachable!()
    };
    let mut v = vec![0.0f32; 16000];
    v.extend_from_slice(&g);
    let r = analyse(
        Samples::from(v),
        8000.0,
        Selection::default().with_time(0, 16000),
    );
    assert_eq!(r.verdict, Verdict::Silence, "{r:?}");
}

/// A DC level only (real and I/Q): no panic, never a confident grid.
#[test]
fn dc_only_is_not_a_grid() {
    for x in [
        Samples::from(vec![0.5f32; 16000]),
        Samples::from(vec![Complex32::new(0.3, -0.2); 16000]),
    ] {
        let r = analyse(x, 8000.0, Selection::default());
        invariants(&r);
        assert!(!r.confident, "{r:?}");
        assert_ne!(r.verdict, Verdict::Grid, "{r:?}");
    }
}

/// A hard-clipped grid (peaks 4× full scale): intermodulation stays on the grid; T is
/// still found.
#[test]
fn clipped_grid_still_gives_t() {
    let mut p = grid(11025.0, 24, 600.0, 50.0, (4, 6), 5.0);
    p.amp = 1.0;
    let Samples::Real(x) = samples(&p, Some(30.0)) else {
        unreachable!()
    };
    let clipped: Vec<f32> = x.iter().map(|v| v.clamp(-0.5, 0.5)).collect();
    let n_clip = x.iter().filter(|v| v.abs() > 0.5).count();
    assert!(n_clip > x.len() / 50, "only {n_clip} clipped");
    let r = analyse(Samples::from(clipped), p.sample_rate, Selection::default());
    report("clipped", &p, &r);
    invariants(&r);
    assert_eq!(r.verdict, Verdict::Grid, "{r:?}");
    assert!((r.br / p.baud - 1.0).abs() < 1e-3, "Br {}", r.br);
}

// ---------------------------------------------------------------------------------------
// Selections and parameters.
// ---------------------------------------------------------------------------------------

/// V selection starting 0.37 of a symbol into a symbol and ending mid-symbol: row 0 starts at
/// the next symbol boundary (on the truth grid), the rows stay inside the selection.
#[test]
fn selection_starting_mid_symbol() {
    let p = grid(8000.0, 20, 700.0, 40.0, (4, 6), 8.0);
    let t = p.sample_rate / p.baud;
    let a = (10.37 * t) as usize;
    let b = (260.61 * t) as usize;
    let r = analyse(
        samples(&p, Some(20.0)),
        p.sample_rate,
        Selection::default().with_time(a, b),
    );
    report("mid-symbol", &p, &r);
    invariants(&r);
    assert!(r.confident, "{r:?}");
    assert_eq!(r.range, (a, b));
    check_grid(&p, &r, 2e-4);
    // matrix_accuracy asserts the start on the truth grid.
    assert!(matrix_accuracy(&p, &r) >= 0.99);
    assert!(r.first_symbol_sample >= a as f64 - 0.5);
    assert!(
        r.first_symbol_sample < a as f64 + 1.05 * t,
        "{}",
        r.first_symbol_sample
    );
}

/// A selection touching the end of the file, and one running past it (clamped).
#[test]
fn selection_at_and_past_the_file_end() {
    let p = grid(8000.0, 16, 900.0, 50.0, (4, 4), 6.0);
    let x = samples(&p, Some(25.0));
    let n = p.len;
    let r = analyse(
        x.clone(),
        8000.0,
        Selection::default().with_time(n - 24000, n),
    );
    invariants(&r);
    assert!(r.confident, "{r:?}");
    assert_eq!(r.range, (n - 24000, n));
    let r = analyse(
        x,
        8000.0,
        Selection::default().with_time(n - 24000, n + 5000),
    );
    invariants(&r);
    assert_eq!(r.range.1, n, "range not clamped: {:?}", r.range);
    assert!(r.confident, "{r:?}");
}

/// Empty / too-short selections are errors, never panics; exactly the minimum works.
#[test]
fn empty_and_minimum_length_selections() {
    let p = grid(8000.0, 8, 1000.0, 100.0, (3, 3), 2.0);
    let s = Signal::new(samples(&p, Some(30.0)), 8000.0, "t");
    let run = |sel: Selection, q: &MultitoneParams| multitone(&s, &sel, q, &sa_dsp::no_progress);
    let d = MultitoneParams::default();
    // An empty V selection, or one wholly past the end, means "no V markers": the whole
    // record (the shared `measure::selection_range` convention; the CLI rejects an empty
    // --t itself).
    for sel in [
        Selection::default().with_time(5000, 5000),
        Selection::default().with_time(20000, 30000),
    ] {
        let r = run(sel, &d).unwrap();
        invariants(&r);
        assert_eq!(r.range, (0, 16000), "{sel:?}");
    }
    // Min length: ceil(8 · 2 ms · 8000) = 128 samples.
    let e = run(Selection::default().with_time(1000, 1127), &d).unwrap_err();
    assert!(
        matches!(e, OpError::Invalid(ref m) if m.contains("too short")),
        "{e:?}"
    );
    match run(Selection::default().with_time(1000, 1128), &d) {
        Ok(r) => {
            invariants(&r);
            assert!(!r.confident, "{r:?}");
        }
        Err(OpError::Invalid(m)) => assert!(m.contains("too short"), "{m}"),
        Err(e) => panic!("{e:?}"),
    }
    // A tiny T min: the 64-sample floor.
    let q = MultitoneParams {
        t_min_s: 1e-4,
        t_max_s: 2e-3,
        ..d
    };
    assert!(run(Selection::default().with_time(0, 63), &q).is_err());
    match run(Selection::default().with_time(0, 64), &q) {
        Ok(r) => invariants(&r),
        Err(OpError::Invalid(m)) => assert!(m.contains("too short"), "{m}"),
        Err(e) => panic!("{e:?}"),
    }
}

/// Bad parameters and sample rates are errors, not panics.
#[test]
fn bad_parameters_are_errors() {
    let p = grid(8000.0, 8, 1000.0, 100.0, (3, 3), 1.0);
    let x = samples(&p, None);
    let s = Signal::new(x.clone(), 8000.0, "t");
    for q in [
        MultitoneParams {
            t_min_s: 0.0,
            ..MultitoneParams::default()
        },
        MultitoneParams {
            t_min_s: -1.0,
            ..MultitoneParams::default()
        },
        MultitoneParams {
            t_min_s: 0.01,
            t_max_s: 0.01,
            ..MultitoneParams::default()
        },
        MultitoneParams {
            t_min_s: f64::NAN,
            ..MultitoneParams::default()
        },
        MultitoneParams {
            t_max_s: f64::INFINITY,
            ..MultitoneParams::default()
        },
    ] {
        let e = multitone(&s, &Selection::default(), &q, &sa_dsp::no_progress);
        assert!(matches!(e, Err(OpError::Invalid(_))), "{q:?}: {e:?}");
    }
    for sr in [0.0, -8000.0, f64::NAN] {
        let s = Signal::new(x.clone(), sr, "t");
        let e = multitone(
            &s,
            &Selection::default(),
            &MultitoneParams::default(),
            &sa_dsp::no_progress,
        );
        assert!(matches!(e, Err(OpError::Invalid(_))), "sr {sr}: {e:?}");
    }
}

/// The H band narrower than the grid: only the positions inside it are reported, T is still
/// found from the tones inside.
#[test]
fn h_band_narrower_than_the_grid() {
    // 30 positions 500 … 1950 Hz at 50 Bd; H 900…1300 Hz holds 9 of them.
    let p = grid(8000.0, 30, 500.0, 50.0, (8, 12), 8.0);
    let sel = Selection::default().with_freq(900.0, 1300.0);
    let r = analyse(samples(&p, Some(25.0)), 8000.0, sel);
    report("narrow H", &p, &r);
    invariants(&r);
    assert!(!r.band_auto && r.band == (900.0, 1300.0));
    assert!((r.br / p.baud - 1.0).abs() < 2e-4, "Br {}", r.br);
    assert_eq!(r.verdict, Verdict::Grid, "{r:?}");
    for f in &r.tone_freqs {
        assert!(
            *f >= 900.0 - 0.5 * p.baud && *f <= 1300.0 + 0.5 * p.baud,
            "column {f} outside the H band"
        );
    }
    assert!(r.positions <= 9 && r.positions >= 7, "N {}", r.positions);
}

/// An H band with no signal in it (a grid elsewhere): never a confident grid.
#[test]
fn h_band_without_the_signal() {
    let p = grid(8000.0, 16, 500.0, 50.0, (4, 6), 5.0);
    let sel = Selection::default().with_freq(2500.0, 3500.0);
    let r = analyse(samples(&p, Some(20.0)), 8000.0, sel);
    invariants(&r);
    assert!(!r.confident, "{r:?}");
}

/// An H band reaching past Nyquist: no panic.
#[test]
fn h_band_past_nyquist() {
    let p = grid(8000.0, 16, 2800.0, 50.0, (4, 6), 4.0);
    let sel = Selection::default().with_freq(2700.0, 6000.0);
    let s = Signal::new(samples(&p, Some(20.0)), 8000.0, "t");
    match multitone(&s, &sel, &MultitoneParams::default(), &sa_dsp::no_progress) {
        Ok(r) => {
            invariants(&r);
            eprintln!(
                "H past Nyquist: band {:?} {:?} Br {}",
                r.band, r.verdict, r.br
            );
        }
        Err(e) => assert!(matches!(e, OpError::Invalid(_)), "{e:?}"),
    }
}

/// A Br range that excludes the true Br far away: no confident grid at a wrong T.
#[test]
fn br_range_far_from_the_truth_is_not_confident() {
    let p = grid(11025.0, 30, 500.0, 40.0, (5, 8), 6.0);
    let x = samples(&p, Some(20.0));
    for (lo, hi) in [(150.0, 400.0), (5.0, 15.0)] {
        let q = MultitoneParams::default().with_br(lo, hi);
        let r = analyse_with(x.clone(), p.sample_rate, Selection::default(), &q);
        invariants(&r);
        eprintln!(
            "Br range {lo}…{hi}: {:?} conf {:.2} Br {:.3} warnings {:?}",
            r.verdict, r.confidence, r.br, r.warnings
        );
        assert!(
            r.br >= lo * (1.0 - 1e-9) && r.br <= hi * (1.0 + 1e-9),
            "Br {} outside {lo}…{hi}",
            r.br
        );
        assert!(!r.confident, "{lo}…{hi}: confident at Br {}", r.br);
    }
}

/// `max_symbols` caps the matrix rows.
#[test]
fn max_symbols_caps_the_matrix() {
    let p = grid(8000.0, 16, 900.0, 50.0, (4, 4), 6.0);
    let q = MultitoneParams {
        max_symbols: 40,
        ..MultitoneParams::default()
    };
    let r = analyse_with(samples(&p, Some(25.0)), 8000.0, Selection::default(), &q);
    invariants(&r);
    assert!(r.symbols <= 40 && r.symbols >= 8, "symbols {}", r.symbols);
    assert!((r.br / p.baud - 1.0).abs() < 2e-4, "Br {}", r.br);
}

// ---------------------------------------------------------------------------------------
// Sample-rate edges.
// ---------------------------------------------------------------------------------------

/// 22050 Hz real and 96 kHz I/Q.
#[test]
fn other_audio_rates() {
    let mut p = grid(22050.0, 20, 2100.0, 75.0, (3, 5), 3.5);
    p.seed = 61;
    golden("22050 real", &p, 20.0, 1e-4);
    let mut p = grid(96000.0, 20, 12000.0, 120.0, (3, 5), 2.2);
    p.complex = true;
    p.seed = 62;
    golden("96000 I/Q", &p, 20.0, 1e-4);
}

/// 1 MHz I/Q: a 16-tone grid at 400 Bd in a narrow part of the band, with the H band (the
/// automatic band at this rate: t25t_multitone_findings.rs).
#[test]
fn one_megahertz_iq_with_h_band() {
    let mut p = grid(1.0e6, 16, 125_000.3, 400.0, (4, 4), 0.75);
    p.complex = true;
    p.seed = 63;
    let sel = Selection::default().with_freq(124_000.0, 132_000.0);
    let r = analyse(samples(&p, Some(20.0)), p.sample_rate, sel);
    report("1 MHz I/Q H", &p, &r);
    invariants(&r);
    assert!(r.confident, "{r:?}");
    check_grid(&p, &r, 1e-4);
    check_k(&p, &r);
    assert!(offset_err(&p, &r) <= 0.005);
    assert!(matrix_accuracy(&p, &r) >= 0.99);
}

/// 250 kHz I/Q, automatic band.
#[test]
fn quarter_megahertz_iq() {
    let mut p = grid(250e3, 16, 20_000.3, 400.0, (4, 4), 0.75);
    p.complex = true;
    p.seed = 63;
    golden("250 kHz I/Q", &p, 20.0, 1e-4);
}

/// 100 MHz I/Q: a 16-tone grid at 100 kBd (T = 1000 samples), T searched 5…50 µs.
#[test]
fn hundred_megahertz_iq() {
    let mut p = grid(100.0e6, 16, 7.3e6, 100_000.0, (4, 6), 0.0026);
    p.complex = true;
    p.seed = 64;
    let q = MultitoneParams {
        t_min_s: 5e-6,
        t_max_s: 5e-5,
        ..MultitoneParams::default()
    };
    let r = analyse_with(
        samples(&p, Some(20.0)),
        p.sample_rate,
        Selection::default(),
        &q,
    );
    report("100 MHz I/Q", &p, &r);
    invariants(&r);
    assert!(r.confident, "{r:?}");
    check_grid(&p, &r, 1e-4);
    check_k(&p, &r);
    assert!(matrix_accuracy(&p, &r) >= 0.99);
}

// ---------------------------------------------------------------------------------------
// Job behaviour.
// ---------------------------------------------------------------------------------------

/// Progress is monotonic within [0, 1]; a cancel late in the job (fine fit) is honoured.
#[test]
fn progress_and_late_cancel() {
    let p = MultitoneGridParams::example(3.0);
    let s = Signal::new(sa_gen::multitone_grid(&p), p.sample_rate, "t");
    let seen = Mutex::new(Vec::<f32>::new());
    let r = multitone(
        &s,
        &Selection::default(),
        &MultitoneParams::default(),
        &|f| {
            seen.lock().unwrap().push(f);
            ControlFlow::Continue(())
        },
    )
    .unwrap();
    assert!(r.confident);
    let v = seen.into_inner().unwrap();
    assert!(!v.is_empty());
    assert!(v.iter().all(|f| (0.0..=1.0).contains(f)), "{v:?}");
    let max = v.iter().copied().fold(0.0f32, f32::max);
    assert!(max >= 0.9, "progress reached only {max}");
    for cut in [0.05f32, 0.5, 0.56, 0.8, 0.95] {
        let e = multitone(
            &s,
            &Selection::default(),
            &MultitoneParams::default(),
            &|f| {
                if f >= cut {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            },
        );
        assert_eq!(e.unwrap_err(), OpError::Cancelled, "cancel at {cut}");
    }
}

/// The same input gives the same result (parallel stages are deterministic).
#[test]
fn deterministic() {
    let mut p = grid(11025.0, 30, 600.0, 47.5, (4, 7), 4.0);
    p.seed = 71;
    let x = samples(&p, Some(18.0));
    let a = analyse(x.clone(), p.sample_rate, Selection::default());
    let b = analyse(x, p.sample_rate, Selection::default());
    assert_eq!(a, b);
}

// ---------------------------------------------------------------------------------------
// CSV tables.
// ---------------------------------------------------------------------------------------

#[test]
fn csv_tables_content() {
    let p = grid(8000.0, 12, 1013.3, 52.1, (3, 4), 3.0);
    let r = analyse(samples(&p, Some(25.0)), 8000.0, Selection::default());
    assert!(r.confident, "{r:?}");
    let nc = r.columns();
    // On/off matrix.
    let csv = matrix_table(&r, 8000.0, false).to_csv();
    let lines: Vec<&str> = csv.lines().collect();
    assert_eq!(lines.len(), r.symbols + 1, "rows");
    let head: Vec<&str> = lines[0].split(',').collect();
    assert_eq!(head[0], "symbol");
    assert_eq!(head[1], "time_s");
    assert_eq!(head.len(), nc + 2);
    for (c, h) in head[2..].iter().enumerate() {
        assert_eq!(*h, format!("{:.3}", r.tone_freqs[c]));
        let frac = h.split('.').nth(1).unwrap_or("");
        assert_eq!(frac.len(), 3, "header {h} not 0.001 Hz");
    }
    for (k, line) in lines[1..].iter().enumerate() {
        let cells: Vec<&str> = line.split(',').collect();
        assert_eq!(cells.len(), nc + 2, "row {k}");
        assert_eq!(cells[0], k.to_string());
        let t: f64 = cells[1].parse().unwrap();
        assert!(
            (t - r.symbol_start(k) / 8000.0).abs() < 1e-6,
            "time row {k}"
        );
        for c in 0..nc {
            assert_eq!(cells[2 + c], if r.on[k * nc + c] { "1" } else { "0" });
        }
    }
    // Levels.
    let csv = matrix_table(&r, 8000.0, true).to_csv();
    for (k, line) in csv.lines().skip(1).enumerate() {
        for (c, v) in line.split(',').skip(2).enumerate() {
            let x: f64 = v.parse().unwrap_or_else(|_| panic!("level '{v}'"));
            assert!((x - f64::from(r.levels_db[k * nc + c])).abs() < 0.01);
        }
    }
    // The on cells sit near 0 dB (re the median on level), the off cells well below.
    // Tone histogram.
    let csv = tone_histogram_table(&r).to_csv();
    let lines: Vec<&str> = csv.lines().collect();
    assert_eq!(lines[0], "freq_hz,count,fraction");
    assert_eq!(lines.len(), nc + 1);
    let mut total = 0;
    for (c, line) in lines[1..].iter().enumerate() {
        let v: Vec<&str> = line.split(',').collect();
        let f: f64 = v[0].parse().unwrap();
        let n: usize = v[1].parse().unwrap();
        let fr: f64 = v[2].parse().unwrap();
        assert!((f - r.tone_freqs[c]).abs() < 1e-3);
        assert_eq!(n, r.tone_counts[c]);
        assert!((fr - n as f64 / r.symbols as f64).abs() < 1e-6);
        total += n;
    }
    assert_eq!(total, r.on.iter().filter(|&&b| b).count());
}

/// An empty result (silence) gives header-only tables.
#[test]
fn csv_tables_of_silence() {
    let r = analyse(
        Samples::from(vec![0.0f32; 8000]),
        8000.0,
        Selection::default(),
    );
    let csv = matrix_table(&r, 8000.0, false).to_csv();
    assert_eq!(csv.lines().count(), 1, "{csv}");
    assert_eq!(csv.lines().next().unwrap(), "symbol,time_s");
    let csv = tone_histogram_table(&r).to_csv();
    assert_eq!(csv.lines().count(), 1, "{csv}");
}

// ---------------------------------------------------------------------------------------
// K-6: the classifier hook end to end.
// ---------------------------------------------------------------------------------------

#[test]
fn classifier_confirms_a_confident_grid() {
    use sa_analysis::classify::{ClassifyParams, SignalClass, classify};
    let mut p = grid(11025.0, 40, 600.0, 11025.0 / 234.0, (6, 9), 8.0);
    p.seed = 81;
    let s = Signal::new(samples(&p, Some(25.0)), p.sample_rate, "t");
    let r = classify(
        &s,
        &Selection::default(),
        &ClassifyParams::default(),
        &sa_dsp::no_progress,
    )
    .unwrap();
    let m = r.tools.multitone.as_ref();
    eprintln!(
        "classify grid: {:?} {:.2} br_source {:?} br {:?} tones {:?} mt {:?} skipped {:?}",
        r.class,
        r.confidence,
        r.params.br_source,
        r.params.br,
        r.params.tone_count,
        m,
        r.tools.skipped
    );
    let m = m.expect("multitone tool ran");
    assert!(m.confident, "{m:?}");
    assert_eq!(r.class, SignalClass::Multitone, "{:?}", r.ranked);
    assert_eq!(r.params.br_source.as_deref(), Some("Multitone grid"));
    let br = r.params.br.unwrap();
    assert!((br / p.baud - 1.0).abs() < 1e-3, "Br {br}");
    assert_eq!(r.params.tone_count, Some(m.positions));
    let sp = r.params.spacing_hz.unwrap();
    assert!((sp / p.baud - 1.0).abs() < 1e-3);
    let top = &r.ranked[0];
    assert!(top.confidence <= 0.9 + 1e-9, "{top:?}");
    assert!(top.evidence.iter().any(|e| e.contains("Multitone grid: N")));
}

/// MFSK (one tone per symbol) and CP-OFDM must not get a confident grid in the classifier.
#[test]
fn classifier_has_no_confident_grid_for_mfsk_and_cp_ofdm() {
    use sa_analysis::classify::{ClassifyParams, classify};
    let mfsk = sa_gen::fsk(&sa_gen::FskParams {
        sample_rate: 8000.0,
        carrier: 1500.0,
        shift: 62.5,
        levels: 16,
        baud: 62.5,
        len: 48000,
        amp: 0.5,
        complex: false,
        seed: 3,
    });
    let p = sa_gen::OfdmParams::test2().with_duration(4.0);
    for (tag, x, sr) in [
        ("mfsk16", sa_gen::add_awgn(&mfsk, 25.0, 4), 8000.0),
        (
            "cp-ofdm",
            sa_gen::add_awgn(&sa_gen::ofdm(&p), 25.0, 6),
            p.sample_rate,
        ),
    ] {
        let s = Signal::new(x, sr, tag);
        let r = classify(
            &s,
            &Selection::default(),
            &ClassifyParams::default(),
            &sa_dsp::no_progress,
        )
        .unwrap();
        eprintln!("classify {tag}: {:?} mt {:?}", r.class, r.tools.multitone);
        if let Some(m) = &r.tools.multitone {
            assert!(!m.confident, "{tag}: {m:?}");
        }
        assert_ne!(
            r.params.br_source.as_deref(),
            Some("Multitone grid"),
            "{tag}"
        );
    }
}

/// Smoothed keying at the golden settings meets the same targets.
#[test]
fn golden_smoothed_keying() {
    let mut p = grid(8000.0, 24, 640.0, 43.7, (3, 6), 6.0);
    p.keying = ToneKeying::Smooth;
    p.seed = 91;
    golden("smooth", &p, 20.0, 1e-4);
}
