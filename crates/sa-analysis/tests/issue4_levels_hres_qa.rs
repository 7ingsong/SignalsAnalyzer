//! QA of GitHub issue #4 (SA 6.2.6.7 sonogram method), analysis part.
//!
//! * Automatic levels of the colour control (`levels::auto_levels`, `stats_sa`): the spec's rule
//!   `Top = p99.5 + 5 dB`, kept between median + 35 dB and median + range − 6 dB, range
//!   30–120 dB with the floor 6 dB above Bottom; percentile definitions; 1.5 dB hysteresis;
//!   digital silence ignored (end to end through the tile model); the empty-band rule; the
//!   0.5 dB histogram; golden comparison of the app pipeline (tiles → visible values → SA
//!   levels) with an exact sort of every STFT bin.
//! * HRes on tiles (`sonogram::hres_tile`) against a reference built from the spec (SA level →
//!   direct unsharp mask over the visible bins → back), including aprons, bins outside the
//!   visible range and peaks; the background worker (`hres_view::HresWorker`) delivers exactly
//!   that tile and does not compute while the view moves; `quantize_len`.
//! * `preview::compute`: levels on SA's scale (strongest line vs the closed form, floor / top by
//!   the same rule, silence).

use std::sync::Arc;
use std::time::{Duration, Instant};

use sa_analysis::hres_view::{HresRequest, HresWorker, quantize_len};
use sa_analysis::levels::{
    self, AUTO_RANGE_DB, FLOOR_MARGIN_DB, HEADROOM_DB, HISTOGRAM_BIN_DB, HYSTERESIS_DB, LevelStats,
    MIN_ABOVE_FLOOR_DB, auto_levels, histogram, sa_values, stats_sa, with_hysteresis,
};
use sa_analysis::preview::{PreviewParams, compute as preview_compute};
use sa_analysis::sonogram::{SonogramModel, Tile, TileKey, hres_tile};
use sa_core::{Samples, SignalKind};
use sa_dsp::FLOOR_DB;
use sa_dsp::level::{dbfs_from_sa_level, sa_level, sa_level_k};
use sa_dsp::stft::{Stft, StftParams};
use sa_dsp::window::WindowKind;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn uni(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn add(a: Samples, b: Samples) -> Samples {
    match (a, b) {
        (Samples::Real(a), Samples::Real(b)) => {
            Samples::Real(a.iter().zip(b.iter()).map(|(p, q)| p + q).collect())
        }
        (Samples::Complex(a), Samples::Complex(b)) => {
            Samples::Complex(a.iter().zip(b.iter()).map(|(p, q)| p + q).collect())
        }
        _ => unreachable!(),
    }
}

fn concat(a: Samples, b: Samples) -> Samples {
    match (a, b) {
        (Samples::Real(a), Samples::Real(b)) => {
            Samples::Real(a.iter().chain(b.iter()).copied().collect())
        }
        _ => unreachable!(),
    }
}

/// Spec rule, written out independently of the implementation.
fn spec_rule(median: f32, p995: f32) -> (f32, f32) {
    let (rmin, rmax) = (30.0f32, 120.0f32);
    let top = (p995 + 5.0).max(median + 35.0).min(median + rmax - 6.0);
    let range = (top - median + 6.0).clamp(rmin, rmax);
    (top, range)
}

/// Exact median / p99.5 with the implementation's index convention `round(q·(n−1))`.
fn exact_stats(mut v: Vec<f32>) -> (f32, f32) {
    v.sort_by(f32::total_cmp);
    let n = v.len();
    let at = |q: f64| v[((q * (n - 1) as f64).round() as usize).min(n - 1)];
    (at(0.5), at(0.995))
}

#[test]
fn constants_are_the_spec_values() {
    assert_eq!(HEADROOM_DB, 5.0);
    assert_eq!(MIN_ABOVE_FLOOR_DB, 35.0);
    assert_eq!(FLOOR_MARGIN_DB, 6.0);
    assert_eq!(HYSTERESIS_DB, 1.5);
    assert_eq!(AUTO_RANGE_DB, (30.0, 120.0));
    assert_eq!(HISTOGRAM_BIN_DB, 0.5);
    assert_eq!(levels::HIGH_PERCENTILE, 0.995);
}

/// `auto_levels` over random statistics equals the spec's rule; the floor sits 6 dB above
/// Bottom unless the range is at a limit; Top is never below median + 35 dB.
#[test]
fn auto_levels_follow_the_spec_rule() {
    let mut rng = Rng(42);
    for _ in 0..20000 {
        let median = (100.0 * rng.uni()) as f32;
        let high = median + (200.0 * rng.uni()) as f32;
        let st = LevelStats {
            median_db: median,
            high_db: high,
            max_db: high + 1.0,
            samples: 1000,
        };
        let (top, range) = auto_levels(&st);
        let (wt, wr) = spec_rule(median, high);
        assert!(
            (top - wt).abs() < 1e-4 && (range - wr).abs() < 1e-4,
            "{st:?}"
        );
        assert!(top >= median + 35.0 - 1e-4);
        assert!((30.0..=120.0).contains(&range));
        if range > 30.0 && range < 120.0 {
            assert!(((top - range) - (median - 6.0)).abs() < 1e-3, "{st:?}");
        }
    }
    // Hand-checked cases: noise only (Top = median + 35, range 41), signals 50 dB above the
    // floor (Top = p99.5 + 5), a huge carrier (Top = median + 114, range 120).
    let st = |m: f32, h: f32| LevelStats {
        median_db: m,
        high_db: h,
        max_db: h,
        samples: 1,
    };
    assert_eq!(auto_levels(&st(20.0, 22.0)), (55.0, 41.0));
    assert_eq!(auto_levels(&st(20.0, 70.0)), (75.0, 61.0));
    assert_eq!(auto_levels(&st(2.0, 200.0)), (116.0, 120.0));
}

/// Median and 99.5th percentile of `stats_sa` on known data.
#[test]
fn percentiles_on_known_data() {
    let mut v: Vec<f32> = (0..1000).map(|i| i as f32 * 0.1).collect();
    let mut rng = Rng(3);
    for i in (1..v.len()).rev() {
        v.swap(i, (rng.next() % (i as u64 + 1)) as usize);
    }
    let st = stats_sa(v).unwrap();
    // round(0.5·999) = 500 → 50.0; round(0.995·999) = 994 → 99.4.
    assert!((st.median_db - 50.0).abs() < 1e-4, "{st:?}");
    assert!((st.high_db - 99.4).abs() < 1e-4, "{st:?}");
    assert!((st.max_db - 99.9).abs() < 1e-4);
}

#[test]
fn hysteresis_is_1_5_db_both_ways() {
    assert_eq!(with_hysteresis(Some(50.0), 51.49), 50.0);
    assert_eq!(with_hysteresis(Some(50.0), 48.51), 50.0);
    assert_eq!(with_hysteresis(Some(50.0), 51.5), 51.5);
    assert_eq!(with_hysteresis(Some(50.0), 48.5), 48.5);
    assert_eq!(with_hysteresis(None, 12.0), 12.0);
}

/// The empty-band rule: median on SA's floor (≤ 3 dB) with p99.5 more than 30 dB above takes
/// the median of the occupied values; at exactly 30 dB, or with the floor above 3 dB, not.
#[test]
fn empty_band_rule_boundaries() {
    let mk = |floor: f32, sig: f32, occupied: f32| {
        let mut v = vec![floor; 700];
        v.extend(std::iter::repeat_n(occupied, 290));
        v.extend(std::iter::repeat_n(sig, 10));
        v
    };
    // Empty: floor 1 dB, signals at 60 dB, occupied band at 25 dB → median 25.
    let st = stats_sa(mk(1.0, 60.0, 25.0)).unwrap();
    assert_eq!(st.median_db, 25.0, "{st:?}");
    // p99.5 exactly 30 dB above the floor: not empty.
    let st = stats_sa(mk(1.0, 31.0, 25.0)).unwrap();
    assert_eq!(st.median_db, 1.0, "{st:?}");
    // Floor at 3.5 dB (> 3): a quiet view, not empty.
    let st = stats_sa(mk(3.5, 60.0, 25.0)).unwrap();
    assert_eq!(st.median_db, 3.5, "{st:?}");
}

/// Histogram: 0.5 dB bins aligned to multiples of 0.5, every finite value counted once in the
/// bin `floor((v − lo)/0.5)`.
#[test]
fn histogram_counts_every_value_in_its_bin() {
    let mut rng = Rng(9);
    let v: Vec<f32> = (0..50_000).map(|_| (96.0 * rng.uni()) as f32).collect();
    let h = histogram(&v, HISTOGRAM_BIN_DB).unwrap();
    assert_eq!(h.bin_db, 0.5);
    assert_eq!(h.lo_db % 0.5, 0.0);
    assert_eq!(h.counts.iter().map(|&c| c as usize).sum::<usize>(), v.len());
    let mut want = vec![0u32; h.counts.len()];
    for &x in &v {
        want[((x - h.lo_db) / 0.5).floor() as usize] += 1;
    }
    assert_eq!(h.counts, want);
}

fn settled(m: &SonogramModel, t1: f64, f1: f64, h: f32) -> Vec<Arc<Tile>> {
    let start = Instant::now();
    loop {
        let v = m.tiles_for_view_2d(0.0, t1, 1000.0, 0.0, f1, h);
        if v.missing == 0 {
            return v.tiles;
        }
        assert!(
            start.elapsed() < Duration::from_secs(30),
            "tiles not computed"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
}

const SR: f64 = 8000.0;

fn sono_params() -> StftParams {
    StftParams {
        fft_size: 1024,
        hop: 1024,
        window: WindowKind::Kaiser { beta: 8.0 },
    }
}

/// A tone at 1000 Hz (−20 dBFS) and one at 2500 Hz (−50 dBFS) in white noise (RMS 0.001).
fn tone_noise(n: usize, seed: u64) -> Samples {
    add(
        sa_gen::multitone(SR, n, &[(1000.0, 0.1, 0.0), (2500.0, 0.00316, 0.0)]),
        sa_gen::white_noise(n, 0.001, false, seed),
    )
}

/// Golden: the app's pipeline (visible tiles → `sa_values` → `stats_sa` → `auto_levels`)
/// against an exact sort of every STFT bin on SA's scale and the spec rule.
#[test]
fn auto_levels_golden_against_exact_stft() {
    let n = (8.0 * SR) as usize;
    let x = tone_noise(n, 5);
    let p = sono_params();
    let k = sa_level_k(&p, SignalKind::Real) as f32;
    let spec = Stft::new(p, SignalKind::Real).unwrap().compute_all(&x, 1);
    let all: Vec<f32> = spec.data.iter().map(|&d| sa_level(d, k)).collect();
    let (med, p995) = exact_stats(all);
    let (wt, wr) = spec_rule(med, p995);

    let m = SonogramModel::new(x, SR, p).unwrap();
    let tiles = settled(&m, 8.0, SR / 2.0, 513.0);
    let vals = levels::visible_values(&tiles, 0.0, 8.0, 0.0, SR / 2.0).unwrap();
    let st = stats_sa(sa_values(vals, k)).unwrap();
    let (top, range) = auto_levels(&st);
    println!(
        "exact: median {med:.2} p99.5 {p995:.2} → Top {wt:.2} range {wr:.2}; app: median {:.2} p99.5 {:.2} → Top {top:.2} range {range:.2}",
        st.median_db, st.high_db
    );
    assert!(
        (st.median_db - med).abs() < 0.3,
        "median {} vs {med}",
        st.median_db
    );
    assert!((top - wt).abs() < 0.5, "Top {top} vs {wt}");
    assert!((range - wr).abs() < 0.5, "range {range} vs {wr}");
}

/// Digital silence (leading zeros over most of the record) does not move the automatic levels:
/// same Top / range within 0.5 dB as the record without the zeros.
#[test]
fn digital_silence_does_not_move_auto_levels() {
    let n = (4.0 * SR) as usize;
    let with_zeros = concat(Samples::Real(vec![0.0f32; 3 * n].into()), tone_noise(n, 11));
    let plain = tone_noise(n, 11);
    let p = sono_params();
    let k = sa_level_k(&p, SignalKind::Real) as f32;
    let lv = |x: Samples, dur: f64| {
        let m = SonogramModel::new(x, SR, p).unwrap();
        let tiles = settled(&m, dur, SR / 2.0, 513.0);
        let vals = levels::visible_values(&tiles, 0.0, dur, 0.0, SR / 2.0).unwrap();
        auto_levels(&stats_sa(sa_values(vals, k)).unwrap())
    };
    let a = lv(with_zeros, 16.0);
    let b = lv(plain, 4.0);
    println!("with 75 % silence: {a:?}; without: {b:?}");
    assert!(
        (a.0 - b.0).abs() < 0.5 && (a.1 - b.1).abs() < 0.5,
        "{a:?} vs {b:?}"
    );
    // Entirely silent: finite, the floor at 0 dB.
    let m = SonogramModel::new(Samples::Real(vec![0.0f32; n].into()), SR, p).unwrap();
    let tiles = settled(&m, 4.0, SR / 2.0, 513.0);
    let vals = levels::visible_values(&tiles, 0.0, 4.0, 0.0, SR / 2.0).unwrap();
    let st = stats_sa(sa_values(vals, k)).unwrap();
    assert_eq!(st.median_db, 0.0);
    assert_eq!(auto_levels(&st), (35.0, 41.0));
}

// ---------------------------------------------------------------------------------------------
// HRes on tiles
// ---------------------------------------------------------------------------------------------

fn direct_hres(x: &[f32], len: usize) -> Vec<f32> {
    let n = x.len();
    if n <= 1 || len <= 1 {
        return x.to_vec();
    }
    let half = (len - 1) / 2;
    let y: Vec<f64> = (0..n)
        .map(|k| {
            let mut s = (2 * half + 1) as f64 * f64::from(x[k]);
            for j in 1..=half {
                if k >= j {
                    s -= f64::from(x[k - j]);
                }
                if k + j < n {
                    s -= f64::from(x[k + j]);
                }
            }
            s
        })
        .collect();
    let mx = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let my = y.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let s = if my > 0.0 {
        (f64::from(mx) + 1.0) / my
    } else {
        0.0
    };
    y.iter().map(|&v| ((v * s) as f32).max(0.0)).collect()
}

fn random_tile(rng: &mut Rng, cols: usize, bins: usize, apron: usize) -> Tile {
    let mut col = || -> Vec<f32> {
        let floor = -110.0 + 30.0 * rng.uni() as f32;
        (0..bins)
            .map(|_| match rng.next() % 25 {
                0 => -20.0 - 40.0 * rng.uni() as f32,
                1 => FLOOR_DB,
                _ => floor + 6.0 * rng.uni() as f32,
            })
            .collect()
    };
    let data: Vec<f32> = (0..cols).flat_map(|_| col()).collect();
    let apron_data: Vec<f32> = (0..2 * apron).flat_map(|_| col()).collect();
    let peaks = data
        .chunks(bins)
        .map(|c| c.iter().copied().fold(FLOOR_DB, f32::max))
        .collect();
    let apron_peaks = apron_data
        .chunks(bins)
        .map(|c| c.iter().copied().fold(FLOOR_DB, f32::max))
        .collect();
    Tile {
        key: TileKey {
            generation: 3,
            level: 1,
            blevel: 0,
            index: 7,
            band: 0,
            variant: 0,
        },
        first_col: 0,
        pool: 1,
        cols,
        bins,
        bin_pool: 1,
        bin0: 0,
        t_start: 0.0,
        t_end: cols as f64,
        col_dt: 1.0,
        f0: 0.0,
        df: 1.0,
        data,
        peaks,
        apron,
        apron_data,
        apron_peaks,
    }
}

/// Check one column of an HRes tile against the spec reference; returns the reference peak.
fn check_column(
    plain: &[f32],
    got: &[f32],
    vis: std::ops::Range<usize>,
    len: usize,
    k: f32,
    ctx: &str,
) {
    let sa: Vec<f32> = plain[vis.clone()].iter().map(|&d| sa_level(d, k)).collect();
    let want = direct_hres(&sa, len);
    for (i, b) in vis.clone().enumerate() {
        let g = sa_level(got[b], k);
        assert!(
            (g - want[i]).abs() < 0.01,
            "{ctx}: bin {b}: SA {g} vs reference {}",
            want[i]
        );
        if want[i] <= 0.0 {
            assert_eq!(got[b], FLOOR_DB, "{ctx}: bin {b} ≤ 0 must be silence");
        }
    }
    for b in (0..plain.len()).filter(|b| !vis.contains(b)) {
        assert_eq!(
            got[b], plain[b],
            "{ctx}: bin {b} outside the visible range changed"
        );
    }
}

// The reference zero-pads at the edges of the *visible* range (the first implementation).
// Real SA shows no edge brightening under frequency zoom; HRes is being changed to use the
// real neighbouring bins beyond the visible range (padding only at the true spectrum ends),
// rescaled to the visible maximum. Update `check_column` to that rule, then remove the ignore.
#[test]
#[ignore = "UPDATE: HRes changes to real neighbour bins beyond the visible range (no edge brightening)"]
fn hres_tile_matches_the_spec_reference() {
    let mut rng = Rng(0xabc);
    let k = sa_level_k(&sono_params(), SignalKind::Real) as f32;
    for case in 0..40 {
        let bins = 16 + (rng.next() % 600) as usize;
        let cols = 1 + (rng.next() % 12) as usize;
        let apron = (rng.next() % 3) as usize;
        let t = random_tile(&mut rng, cols, bins, apron);
        let a = (rng.next() % (bins as u64 / 2)) as usize;
        let b = a + 1 + (rng.next() % (bins - a) as u64) as usize;
        let len = 1 + 2 * (rng.next() % 60) as usize;
        let h = hres_tile(&t, len, a..b, k, 5);
        let ctx = format!("case {case} bins {bins} vis {a}..{b} len {len}");
        assert_eq!(
            h.key,
            TileKey {
                variant: 5,
                ..t.key
            }
        );
        assert_eq!((h.cols, h.bins, h.apron), (t.cols, t.bins, t.apron));
        for c in 0..cols {
            let (p, g) = (
                &t.data[c * bins..(c + 1) * bins],
                &h.data[c * bins..(c + 1) * bins],
            );
            check_column(p, g, a..b, len, k, &ctx);
            let vis_max = g[a..b].iter().copied().fold(FLOOR_DB, f32::max);
            assert_eq!(h.peaks[c], vis_max, "{ctx}: peak of column {c}");
        }
        for c in 0..2 * apron {
            let (p, g) = (
                &t.apron_data[c * bins..(c + 1) * bins],
                &h.apron_data[c * bins..(c + 1) * bins],
            );
            check_column(p, g, a..b, len, k, &format!("{ctx} apron {c}"));
        }
        assert_eq!(h.apron_peaks.len(), 2 * apron);
    }
    // A visible range past the tile is clipped; an empty one leaves the tile unchanged.
    let t = random_tile(&mut rng, 3, 50, 0);
    let h = hres_tile(&t, 9, 40..500, k, 1);
    check_column(&t.data[..50], &h.data[..50], 40..50, 9, k, "clipped");
    let h = hres_tile(&t, 9, 60..80, k, 1);
    assert_eq!(h.data, t.data);
}

/// The strongest line of each column keeps its level + 1 dB (SA scale), the floor goes down —
/// on a real model tile with the app's kernel for 900 px showing 513 bins.
#[test]
fn hres_on_a_model_tile_keeps_the_line_level() {
    let n = (4.0 * SR) as usize;
    let p = sono_params();
    let k = sa_level_k(&p, SignalKind::Real) as f32;
    let m = SonogramModel::new(tone_noise(n, 2), SR, p).unwrap();
    let tiles = settled(&m, 4.0, SR / 2.0, 900.0);
    let t = tiles
        .iter()
        .find(|t| t.bin_pool == 1 && t.cols > 2)
        .unwrap();
    let lpx = sa_dsp::hres::hres_kernel_px(900.0, 513.0);
    let len = sa_dsp::hres::hres_kernel_bins(lpx, 900.0 / 513.0);
    let h = hres_tile(t, len, 0..t.bins, k, 1);
    let line = (1000.0 / t.df).round() as usize;
    let mut floor_before = 0.0;
    let mut floor_after = 0.0;
    for c in 0..t.cols {
        let pc = &t.data[c * t.bins..(c + 1) * t.bins];
        let hc = &h.data[c * t.bins..(c + 1) * t.bins];
        let before = sa_level(pc[line], k);
        let after = sa_level(hc[line], k);
        assert!(
            (after - (before + 1.0)).abs() < 0.02,
            "col {c}: {before} → {after}"
        );
        floor_before += sa_level(pc[300], k);
        floor_after += sa_level(hc[300], k);
    }
    println!(
        "L = {lpx} px → {len} bins; floor at 2343 Hz {:.2} → {:.2} dB",
        floor_before / t.cols as f32,
        floor_after / t.cols as f32
    );
    assert!(floor_after < floor_before - 10.0);
}

#[test]
fn hres_worker_delivers_the_reference_tile() {
    let mut rng = Rng(99);
    let k = 16384.0f32;
    let t = Arc::new(random_tile(&mut rng, 8, 300, 2));
    let w = HresWorker::new();
    let req = HresRequest {
        tile: t.clone(),
        len: 21,
        bins: 10..250,
        k,
    };
    // While the view moves (request = false) nothing is computed: the plain tile is shown.
    let (out, missing) = w.view(std::slice::from_ref(&req), false);
    assert_eq!(missing, 1);
    assert!(Arc::ptr_eq(&out[0], &t));
    std::thread::sleep(Duration::from_millis(100));
    assert_eq!(w.view(std::slice::from_ref(&req), false).1, 1);
    // Requested: computed in the background, equal to hres_tile (apart from the variant).
    let start = Instant::now();
    let got = loop {
        let (out, missing) = w.view(std::slice::from_ref(&req), true);
        if missing == 0 {
            break out[0].clone();
        }
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "HRes tile never delivered"
        );
        std::thread::sleep(Duration::from_millis(2));
    };
    let want = hres_tile(&t, 21, 10..250, k, got.key.variant);
    assert_ne!(got.key.variant, 0);
    assert_eq!(*got, want);
    // Another kernel length: a different tile; until it is ready the last HRes tile is shown.
    let req2 = HresRequest {
        len: 31,
        ..req.clone()
    };
    let (out, missing) = w.view(std::slice::from_ref(&req2), false);
    assert_eq!(missing, 1);
    assert!(Arc::ptr_eq(&out[0], &got));
    // Clear: back to the plain tile.
    w.clear();
    let (out, _) = w.view(std::slice::from_ref(&req2), false);
    assert!(Arc::ptr_eq(&out[0], &t));
}

#[test]
fn quantize_len_is_odd_monotonic_and_close() {
    let mut prev = 0;
    for len in 1..5000usize {
        let q = quantize_len(len);
        assert_eq!(q % 2, 1, "{len} → {q}");
        assert!(q >= prev, "not monotonic at {len}: {prev} → {q}");
        prev = q;
        if len > 7 {
            // A ≈ 15 % ladder (±7.5 %), then made odd (+1).
            let d = (q as f64 - len as f64).abs();
            assert!(d <= 0.075 * len as f64 + 1.0, "{len} → {q}");
        } else {
            assert!(q == len || q == len + 1);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Preview levels
// ---------------------------------------------------------------------------------------------

fn chunks(x: &Samples, per: usize) -> Vec<Samples> {
    match x {
        Samples::Real(v) => v
            .chunks(per)
            .map(|c| Samples::Real(c.to_vec().into()))
            .collect(),
        Samples::Complex(v) => v
            .chunks(per)
            .map(|c| Samples::Complex(c.to_vec().into()))
            .collect(),
    }
}

/// The preview's strongest line reads SA's level of a Hann-windowed tone on a bin centre
/// (`20·log10(32768·A·Σw/(2N) + 1)`, Σw/N = 0.5), and its Top / range / floor follow the same
/// rule on the same SA values.
#[test]
fn preview_levels_on_sa_scale() {
    let n = 64 * 4096;
    let amp = 0.5;
    let x = add(
        sa_gen::tone(SR, n, 1000.0, amp, 0.0),
        sa_gen::white_noise(n, 0.0005, false, 4),
    );
    let ch = chunks(&x, 4096);
    let p = PreviewParams::default();
    let pv = preview_compute(&ch, n as u64, true, SR, &p, &|| false).unwrap();
    let (f, db) = pv.strongest().unwrap();
    let want = 20.0 * (32768.0 * amp * 0.5 / 2.0 + 1.0f64).log10();
    println!(
        "preview strongest {f} Hz {db:.3} dB (closed form {want:.3}); floor {:.2} top {:.2} range {:.2}",
        pv.floor_db, pv.top_db, pv.range_db
    );
    assert!((f - 1000.0).abs() < 1e-6);
    assert!((f64::from(db) - want).abs() < 0.05, "{db} vs {want}");
    let vals: Vec<f32> = pv.sono.iter().copied().filter(|v| v.is_finite()).collect();
    let st = stats_sa(sa_values(vals, pv.level_k)).unwrap();
    assert_eq!((pv.top_db, pv.range_db), auto_levels(&st));
    assert_eq!(pv.floor_db, st.median_db);
    // A fixed Image keeps its range and the Image-box rule.
    let p50 = PreviewParams {
        image_db: Some(50.0),
        ..p
    };
    let pv50 = preview_compute(&ch, n as u64, true, SR, &p50, &|| false).unwrap();
    assert_eq!(pv50.range_db, 50.0);
    assert_eq!(pv50.top_db, levels::auto_top_db(&st, 50.0));

    // Silence: floor 0 dB, finite levels.
    let z = Samples::Real(vec![0.0f32; 16 * 4096].into());
    let pv = preview_compute(&chunks(&z, 4096), 65536, true, SR, &p, &|| false).unwrap();
    assert_eq!(pv.floor_db, 0.0);
    assert!(pv.top_db.is_finite() && pv.range_db >= 30.0);
    // Inverse of the strongest level gives back the dBFS of the tone (−6.02 dB for A = 0.5).
    let back = dbfs_from_sa_level(db, pv.level_k);
    assert!((back - (-6.02)).abs() < 0.05, "{back}");
}
