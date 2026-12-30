//! Shared helpers of the T-25 multitone grid tests.
#![allow(dead_code)]

use sa_analysis::multitone::{MultitoneParams, MultitoneResult, multitone};
use sa_core::{Samples, Selection, Signal};
use sa_gen::{MultitoneGridParams, ToneKeying};

/// A grid of `tones` positions from `first` Hz at `br` Bd, `active` on per symbol.
pub fn grid(
    sr: f64,
    tones: usize,
    first: f64,
    br: f64,
    active: (usize, usize),
    secs: f64,
) -> MultitoneGridParams {
    MultitoneGridParams {
        sample_rate: sr,
        tones,
        first_freq: first,
        baud: br,
        active,
        keying: ToneKeying::Rect,
        offset_hz: 0.0,
        len: (secs * sr) as usize,
        amp: 0.25,
        complex: false,
        seed: 11,
    }
}

/// The samples of `p` with noise at `snr` dB (None: clean).
pub fn samples(p: &MultitoneGridParams, snr: Option<f64>) -> Samples {
    let x = sa_gen::multitone_grid(p);
    match snr {
        Some(s) => sa_gen::add_awgn(&x, s, 77),
        None => x,
    }
}

/// Analyse `x` with the defaults (whole record, auto band).
pub fn analyse(x: Samples, sr: f64, sel: Selection) -> MultitoneResult {
    analyse_with(x, sr, sel, &MultitoneParams::default())
}

pub fn analyse_with(x: Samples, sr: f64, sel: Selection, p: &MultitoneParams) -> MultitoneResult {
    multitone(&Signal::new(x, sr, "t25"), &sel, p, &sa_dsp::no_progress)
        .unwrap_or_else(|e| panic!("multitone failed: {e}"))
}

/// Fraction of the result's cells (inside the generated grid) whose on/off matches the truth.
pub fn matrix_accuracy(p: &MultitoneGridParams, r: &MultitoneResult) -> f64 {
    let truth = sa_gen::multitone_grid_pattern(p);
    let t = p.sample_rate / p.baud;
    let k0 = (r.first_symbol_sample / t).round() as i64;
    assert!(
        (r.first_symbol_sample - k0 as f64 * t).abs() < 0.05 * t,
        "symbol start {} not on the truth grid (T {t})",
        r.first_symbol_sample
    );
    let nc = r.columns();
    let (mut ok, mut n) = (0usize, 0usize);
    for row in 0..r.symbols {
        let k = k0 + row as i64;
        if k < 0 || k as usize >= truth.len() {
            continue;
        }
        for c in 0..nc {
            let pos = ((r.tone_freqs[c] - p.first_freq - p.offset_hz) / p.baud).round() as i64;
            let want = (0..p.tones as i64).contains(&pos) && truth[k as usize][pos as usize];
            n += 1;
            if r.on[row * nc + c] == want {
                ok += 1;
            }
        }
    }
    // Grid positions never on are outside the columns; they are correct by construction.
    ok as f64 / n.max(1) as f64
}

/// Check T, Br, spacing, the band and N against the generator.
pub fn check_grid(p: &MultitoneGridParams, r: &MultitoneResult, tol: f64) {
    let ctx = format!(
        "{p:?}\npositions {} active {:?} band {:?} counts {:?} freqs {:?}…",
        r.positions,
        r.active_band,
        r.band,
        r.tone_counts,
        &r.tone_freqs[..r.tone_freqs.len().min(4)]
    );
    assert!(
        (r.br / p.baud - 1.0).abs() < tol,
        "Br {} vs {}\n{ctx}",
        r.br,
        p.baud
    );
    assert!(
        (r.symbol_len_s * p.baud - 1.0).abs() < tol,
        "T {}\n{ctx}",
        r.symbol_len_s
    );
    assert!((r.spacing_hz / p.baud - 1.0).abs() < tol, "spacing\n{ctx}");
    // N: the positions the pattern ever keys (with K = 1 some may never be used).
    // Only the symbols of the matrix count.
    let truth = sa_gen::multitone_grid_pattern(p);
    let k0 = (r.first_symbol_sample * p.baud / p.sample_rate)
        .round()
        .max(0.0) as usize;
    let rows = &truth[k0.min(truth.len())..(k0 + r.symbols).min(truth.len())];
    let used: Vec<usize> = (0..p.tones)
        .filter(|&c| rows.iter().any(|s| s[c]))
        .collect();
    assert_eq!(r.positions, used.len(), "N\n{ctx}");
    let (lo, hi) = r.active_band.expect("tones");
    let (wlo, whi) = (p.tone_freq(used[0]), p.tone_freq(used[used.len() - 1]));
    assert!(
        (lo - wlo).abs() < 0.02 * p.baud && (hi - whi).abs() < 0.02 * p.baud,
        "band {lo}…{hi} vs {wlo}…{whi}\n{ctx}"
    );
    // Grid offset: the tones sit at offset + j·spacing.
    let g = (p.tone_freq(0) / p.baud).rem_euclid(1.0);
    let d = (r.grid_offset_frac - g + 0.5).rem_euclid(1.0) - 0.5;
    assert!(
        d.abs() < 0.02,
        "grid offset {} vs {g}\n{ctx}",
        r.grid_offset_frac
    );
}

/// Check the tones-per-symbol statistics against the generated K range.
pub fn check_k(p: &MultitoneGridParams, r: &MultitoneResult) {
    let (a, b) = p.active_range();
    assert!(
        r.k_min >= a.saturating_sub(1) && r.k_max <= b + 1,
        "K {}…{} vs {a}…{b}",
        r.k_min,
        r.k_max
    );
    assert!((a..=b).contains(&r.k_median), "median {}", r.k_median);
    if a == b {
        assert_eq!(r.k_constant, Some(a), "{r:?}");
    } else {
        assert_eq!(r.k_constant, None);
    }
}
