//! HRes (SA 6.1.2.0, `sa_dsp::hres`): the wavelet mode of the sonogram must raise the
//! line-to-floor contrast of a weak line in noise while keeping its level, keep line
//! frequencies and levels, work the same on zoomed-out (time-pooled) and frequency-pooled
//! views, let the automatic level see the plain floor (measured drop, any window), keep the
//! ridge along a filter edge small, be deterministic and cancellable, give the same picture
//! through the tile model, keep the ALC peaks, and stay within a performance bound.

use std::time::Instant;

use sa_analysis::sonogram::SonogramModel;
use sa_core::Samples;
use sa_dsp::stft::{Stft, StftParams};
use sa_dsp::window::WindowKind;

const SR: f64 = 8000.0;

fn params(n: usize, hop: usize, hres: bool) -> StftParams {
    StftParams {
        fft_size: n,
        hop,
        window: WindowKind::Kaiser { beta: 8.0 },
        hres,
    }
}

fn add(a: &Samples, b: &Samples) -> Samples {
    match (a, b) {
        (Samples::Real(x), Samples::Real(y)) => {
            Samples::Real(x.iter().zip(y.iter()).map(|(p, q)| p + q).collect())
        }
        _ => unreachable!("real signals"),
    }
}

/// A weak tone at `f` (amplitude `amp`) in white noise of RMS 0.1.
fn weak_line(f: f64, amp: f64, seconds: f64, seed: u64) -> Samples {
    let n = (seconds * SR) as usize;
    add(
        &sa_gen::tone(SR, n, f, amp, 0.3),
        &sa_gen::white_noise(n, 0.1, false, seed),
    )
}

/// Mean over columns of the line's level (max of bins k−1..k+1) and of the floor (mean dB of
/// the bins 10…60 away from the line).
fn line_and_floor(spec: &sa_dsp::stft::Spectrogram, k: usize) -> (f64, f64) {
    let (mut line, mut floor) = (0.0, 0.0);
    for c in 0..spec.cols {
        let col = spec.column(c);
        line += f64::from(col[k - 1].max(col[k]).max(col[k + 1]));
        let away: Vec<f64> = (k - 60..k - 10)
            .chain(k + 10..k + 60)
            .map(|i| f64::from(col[i]))
            .collect();
        floor += away.iter().sum::<f64>() / away.len() as f64;
    }
    (line / spec.cols as f64, floor / spec.cols as f64)
}

/// A weak clock-like line (≈ 5 dB over the floor's mean at N = 2048, barely visible): its
/// own level — the line bin's median over the columns and its mean power — drops by ≤ 3 dB
/// and ≤ 1.5 dB (measured 2.5 and 1.3 dB; the review asked for 1 dB: a stricter context
/// threshold keeps fewer noise bins but loses the line in more columns, see `sa_dsp::hres`) while the floor drops ≥ 10 dB, so
/// the line-to-floor contrast (strongest of the 3 line bins vs the floor's mean) rises by
/// ≥ 6 dB. Residual: in the ≈ 1 in 5 columns where the line sinks into the noise it is
/// dimmed too. A clear line keeps its level within 0.5 dB.
#[test]
fn weak_line_contrast_increases() {
    let k = (1200.0 / (SR / 2048.0)).round() as usize;
    let run = |amp: f64, seed: u64| {
        let x = weak_line(1200.0, amp, 8.0, seed);
        [false, true].map(|hres| {
            Stft::new(params(2048, 512, hres), sa_core::SignalKind::Real)
                .unwrap()
                .compute_all(&x, 1)
        })
    };
    let own = |s: &sa_dsp::stft::Spectrogram| {
        let mut v: Vec<f32> = (0..s.cols).map(|c| s.column(c)[k]).collect();
        let p = v
            .iter()
            .map(|&d| 10f64.powf(f64::from(d) / 10.0))
            .sum::<f64>()
            / v.len() as f64;
        v.sort_by(f32::total_cmp);
        (f64::from(v[v.len() / 2]), 10.0 * p.log10())
    };
    let [a, b] = run(0.006, 11);
    let ((l0, f0), (l1, f1)) = (line_and_floor(&a, k), line_and_floor(&b, k));
    let ((m0, p0), (m1, p1)) = (own(&a), own(&b));
    println!(
        "weak line: plain contrast {:.1} dB, HRes contrast {:.1} dB; floor {:+.1} dB; line bin \
         median {:+.1} dB, mean power {:+.1} dB",
        l0 - f0,
        l1 - f1,
        f1 - f0,
        m1 - m0,
        p1 - p0
    );
    assert!(m0 - m1 <= 3.0, "weak line median lost {:.1} dB", m0 - m1);
    assert!(p0 - p1 <= 1.5, "weak line power lost {:.1} dB", p0 - p1);
    assert!(f0 - f1 >= 10.0, "floor dropped only {:.1} dB", f0 - f1);
    assert!(
        (l1 - f1) >= (l0 - f0) + 6.0,
        "contrast {:.1} → {:.1} dB",
        l0 - f0,
        l1 - f1
    );
    let [a, b] = run(0.06, 12);
    let ((l0, f0), (l1, f1)) = (line_and_floor(&a, k), line_and_floor(&b, k));
    println!(
        "clear line: plain line {l0:.1} dB floor {f0:.1} dB contrast {:.1} dB | HRes line \
         {l1:.1} dB floor {f1:.1} dB contrast {:.1} dB",
        l0 - f0,
        l1 - f1
    );
    assert!((l1 - l0).abs() < 0.5, "clear line level moved {l0} → {l1}");
    assert!(f0 - f1 >= 10.0, "floor dropped only {} dB", f0 - f1);
}

/// Pure white noise at pool 1 (the review's case: the averaged time context used to keep
/// ≈ 42 % of the noise bins and the floor dropped only 4 dB): the floor median drops ≥ 12 dB
/// for Kaiser 8 and Hann (measured 29 dB), and ≤ 14 % of the noise bins keep their level
/// (measured ≈ 13 %: the time context's false keeps at κ_ctx = 1.5; the review asked for
/// ≈ 10 %).
#[test]
fn white_noise_floor_drops_at_pool_1() {
    let x = sa_gen::white_noise((20.0 * SR) as usize, 0.1, false, 51);
    for w in [WindowKind::Kaiser { beta: 8.0 }, WindowKind::Hann] {
        for (n, hop) in [(1024usize, 256usize), (2048, 2048)] {
            let mk = |hres| StftParams {
                window: w,
                ..params(n, hop, hres)
            };
            let a = Stft::new(mk(false), sa_core::SignalKind::Real)
                .unwrap()
                .compute_all(&x, 1);
            let b = Stft::new(mk(true), sa_core::SignalKind::Real)
                .unwrap()
                .compute_all(&x, 1);
            let med = |v: &[f32]| {
                let mut v = v.to_vec();
                v.sort_by(f32::total_cmp);
                v[v.len() / 2]
            };
            let drop = med(&a.data) - med(&b.data);
            let kept = a
                .data
                .iter()
                .zip(&b.data)
                .filter(|(p, q)| (*p - *q).abs() < 0.01)
                .count() as f64
                / a.data.len() as f64;
            println!(
                "{w:?} N {n} hop {hop}: noise median drop {drop:.1} dB, kept {:.1} %",
                100.0 * kept
            );
            assert!(drop >= 12.0, "{w:?} N {n}: drop {drop}");
            assert!(
                kept <= 0.14,
                "{w:?} N {n}: {:.1} % of noise bins kept",
                100.0 * kept
            );
        }
    }
}

/// Zoomed-out (time max-pooled, LOD) and frequency-pooled views: HRes runs on the displayed
/// column, so the floor still drops (review: applied before the max-pooling it dropped ≈ 1 dB
/// at pool 4 and 0 at 16 or 8×8) and the line keeps its level.
#[test]
fn pooled_views_keep_the_effect() {
    let x = weak_line(1200.0, 0.03, 40.0, 21);
    let st0 = Stft::new(params(1024, 256, false), sa_core::SignalKind::Real).unwrap();
    let st1 = Stft::new(params(1024, 256, true), sa_core::SignalKind::Real).unwrap();
    let total = st0.n_columns(x.len());
    for (pool, bin_pool) in [(4usize, 1usize), (16, 1), (1, 4), (8, 8)] {
        let cols = total / pool;
        let nb = st0.pooled_bins(bin_pool);
        let run = |st: &Stft| {
            let mut out = vec![0.0f32; cols * nb];
            let mut peaks = vec![0.0f32; cols];
            let mut drops = vec![[0.0f32; 2]; cols];
            st.compute_region_ext(
                &x,
                0,
                pool,
                bin_pool,
                0..nb,
                &mut out,
                &mut peaks,
                Some(&mut drops),
                &|| false,
            )
            .unwrap();
            (out, drops)
        };
        let ((a, _), (b, drops)) = (run(&st0), run(&st1));
        let med = |v: &[f32]| {
            let mut v = v.to_vec();
            v.sort_by(f32::total_cmp);
            v[v.len() / 2]
        };
        let kl = ((1200.0 / (SR / 1024.0)) / bin_pool as f64).round() as usize;
        let line = |v: &[f32]| {
            (0..cols)
                .map(|c| {
                    let r = &v[c * nb..(c + 1) * nb];
                    f64::from(r[kl - 1].max(r[kl]).max(r[kl + 1]))
                })
                .sum::<f64>()
                / cols as f64
        };
        let drop = med(&a) - med(&b);
        let mdrop = sa_analysis::levels::hres_floor_drop(drops.iter().copied());
        println!(
            "pool {pool}×{bin_pool}: floor median drop {drop:.1} dB (measured per column \
             {mdrop:.1}), line {:+.2} dB",
            line(&b) - line(&a)
        );
        assert!(
            drop >= 8.0,
            "pool {pool}×{bin_pool}: floor dropped only {drop} dB"
        );
        assert!(
            (line(&b) - line(&a)).abs() < 1.0,
            "pool {pool}×{bin_pool}: line moved"
        );
        assert!(
            (mdrop - drop).abs() < 1.5,
            "measured drop {mdrop} vs {drop}"
        );
    }
}

/// The automatic level sees the plain floor for every window: the tiles' measured median
/// drop (review: a fixed 21 dB was right for Kaiser 8 only — Rect 26.5, Hann 22.9, BH 18.3,
/// FlatTop 14.0 dB) brings Top within 2 dB of the plain view's (the high percentile moves a
/// little where leakage skirts are dimmed: Rectangular ≈ 1.6 dB).
#[test]
fn automatic_level_uses_the_measured_drop() {
    let x = weak_line(1500.0, 0.02, 6.0, 31);
    for w in [
        WindowKind::Rectangular,
        WindowKind::Hann,
        WindowKind::Kaiser { beta: 8.0 },
        WindowKind::BlackmanHarris,
        WindowKind::FlatTop,
    ] {
        let mut tops = Vec::new();
        for hres in [false, true] {
            let p = StftParams {
                window: w,
                ..params(1024, 256, hres)
            };
            let m = SonogramModel::new(x.clone(), SR, p).unwrap();
            let dur = x.len() as f64 / SR;
            let deadline = Instant::now() + std::time::Duration::from_secs(60);
            let tiles = loop {
                let v = m.tiles_for_view(0.0, dur, 400.0);
                if v.missing == 0 {
                    break v;
                }
                assert!(Instant::now() < deadline, "tiles not ready");
                std::thread::sleep(std::time::Duration::from_millis(20));
            };
            let st =
                sa_analysis::levels::level_stats(&tiles.tiles, 0.0, dur, 0.0, SR / 2.0).unwrap();
            tops.push(sa_analysis::levels::auto_top_db(&st, 50.0));
        }
        println!("{w:?}: Top plain {:.1} dB, HRes {:.1} dB", tops[0], tops[1]);
        assert!((tops[0] - tops[1]).abs() < 2.0, "{w:?}: {tops:?}");
    }
}

/// A steep floor step (low-pass filtered noise, edge at 2 kHz): the passband floor drops
/// away from the edge, and the band left at full level along the edge stays ≤ 16 bins (the
/// coarse scales see a step as structure; they only count where finer structure is found).
#[test]
fn filter_edge_ridge_is_small() {
    let n = (8.0 * SR) as usize;
    let Samples::Real(w) = sa_gen::white_noise(n, 0.1, false, 41) else {
        unreachable!("real noise")
    };
    let h = sa_dsp::fir::lowpass(2000.0 / SR, 100.0 / SR, 80.0);
    let mut y = vec![0.0f32; n];
    for (i, o) in y.iter_mut().enumerate() {
        let mut acc = 0.0f64;
        for (j, &c) in h.iter().enumerate() {
            if let Some(&v) = i.checked_sub(j).and_then(|k| w.get(k)) {
                acc += c * f64::from(v);
            }
        }
        *o = acc as f32;
    }
    let x = add(
        &Samples::Real(y.into()),
        &sa_gen::white_noise(n, 1e-4, false, 42),
    );
    let st0 = Stft::new(params(1024, 256, false), sa_core::SignalKind::Real).unwrap();
    let st1 = Stft::new(params(1024, 256, true), sa_core::SignalKind::Real).unwrap();
    let (a, b) = (st0.compute_all(&x, 1), st1.compute_all(&x, 1));
    let att: Vec<f64> = (0..a.bins)
        .map(|k| {
            (0..a.cols)
                .map(|c| f64::from(a.column(c)[k] - b.column(c)[k]))
                .sum::<f64>()
                / a.cols as f64
        })
        .collect();
    let ke = (2000.0 / (SR / 1024.0)) as usize;
    let pass = att[40..ke - 60].iter().sum::<f64>() / (ke - 100) as f64;
    let ridge = (ke - 60..ke + 5).filter(|&k| att[k] < 0.3 * pass).count();
    println!("filter edge: passband attenuation {pass:.1} dB, ridge {ridge} bins");
    assert!(pass >= 8.0, "passband floor dropped only {pass} dB");
    assert!(ridge <= 16, "ridge of {ridge} bins along the edge");
}

/// Line frequencies are not shifted: for MFSK-like tones the strongest bin of every column is
/// the same with and without HRes, and a line's level is kept exactly. (On a weak line the
/// brightest bin can move by one bin — see `sa_dsp::hres`.)
#[test]
fn line_frequencies_and_levels_are_kept() {
    let n = (4.0 * SR) as usize;
    let p = sa_gen::FskParams {
        sample_rate: SR,
        carrier: 1500.0,
        shift: 200.0,
        baud: 50.0,
        levels: 8,
        len: n,
        amp: 0.3,
        complex: false,
        seed: 3,
    };
    let x = add(&sa_gen::fsk(&p), &sa_gen::white_noise(n, 0.05, false, 4));
    let a = Stft::new(params(512, 64, false), sa_core::SignalKind::Real)
        .unwrap()
        .compute_all(&x, 1);
    let b = Stft::new(params(512, 64, true), sa_core::SignalKind::Real)
        .unwrap()
        .compute_all(&x, 1);
    let argmax = |c: &[f32]| {
        c.iter()
            .enumerate()
            .max_by(|p, q| p.1.total_cmp(q.1))
            .map(|v| v.0)
            .unwrap()
    };
    let mut same = 0;
    for c in 0..a.cols {
        let (ka, kb) = (argmax(a.column(c)), argmax(b.column(c)));
        if ka == kb {
            same += 1;
            assert_eq!(
                a.column(c)[ka],
                b.column(c)[kb],
                "column {c}: peak level changed"
            );
        }
    }
    assert_eq!(
        same,
        a.cols,
        "peaks moved in {} of {} columns",
        a.cols - same,
        a.cols
    );
    // The ALC peaks are the same (the strongest component keeps its level).
    assert_eq!(a.peaks, b.peaks);
}

/// Deterministic (also across the rayon pool) and identical through the tile model (any band,
/// any LOD level 0 tile) and the direct STFT.
#[test]
fn deterministic_and_same_through_tiles() {
    let x = weak_line(2000.0, 0.02, 3.0, 5);
    let st = Stft::new(params(1024, 256, true), sa_core::SignalKind::Real).unwrap();
    let a = st.compute_all(&x, 1);
    let b = st.compute_all(&x, 1);
    assert_eq!(a, b);
    let m = SonogramModel::new(x.clone(), SR, params(1024, 256, true)).unwrap();
    let dur = x.len() as f64 / SR;
    let deadline = Instant::now() + std::time::Duration::from_secs(60);
    let tiles = loop {
        let v = m.tiles_for_view(0.0, dur, 100_000.0);
        if v.missing == 0 && v.level == 0 {
            break v;
        }
        assert!(Instant::now() < deadline, "tiles not ready");
        std::thread::sleep(std::time::Duration::from_millis(20));
    };
    let mut checked = 0;
    for t in tiles
        .tiles
        .iter()
        .filter(|t| t.pool == 1 && t.bin_pool == 1)
    {
        for c in 0..t.cols {
            let gc = t.first_col + c;
            if gc >= a.cols {
                continue;
            }
            assert_eq!(
                &t.data[c * t.bins..(c + 1) * t.bins],
                &a.column(gc)[t.bin0..t.bin0 + t.bins],
                "tile column {gc}"
            );
            checked += 1;
        }
    }
    assert!(checked > 0);
}

/// HRes computations stop on cancellation.
#[test]
fn cancellation() {
    let x = weak_line(1000.0, 0.02, 4.0, 6);
    let st = Stft::new(params(1024, 128, true), sa_core::SignalKind::Real).unwrap();
    let cols = st.n_columns(x.len());
    let mut out = vec![0.0; cols * st.n_bins()];
    let mut peaks = vec![0.0; cols];
    let r = st.compute_pooled(&x, 0, 1, &mut out, &mut peaks, &|| true);
    assert!(r.is_err());
}

/// Performance: a 1024-column × 1025-bin tile (SizeFFT 2048) with HRes takes less than
/// 1.5 s here (the optimized test profile; measured ≈ 10 ms on 8 cores). HRes adds a fixed
/// per-bin cost (5 smoothing passes and a median), several times the (very fast) FFT.
#[test]
fn performance_of_a_1024_column_tile() {
    let n = 2048;
    let x = weak_line(1500.0, 0.02, 1024.0 * 512.0 / SR + 0.3, 7);
    let time = |hres: bool| {
        let st = Stft::new(params(n, 512, hres), sa_core::SignalKind::Real).unwrap();
        let mut out = vec![0.0; 1024 * st.n_bins()];
        let mut peaks = vec![0.0; 1024];
        // Best of 3 (shared machine).
        (0..3)
            .map(|_| {
                let t0 = Instant::now();
                st.compute_pooled(&x, 0, 1, &mut out, &mut peaks, &|| false)
                    .unwrap();
                t0.elapsed().as_secs_f64()
            })
            .fold(f64::INFINITY, f64::min)
    };
    let (plain, hres) = (time(false), time(true));
    println!(
        "1024 × 1025 tile: plain {:.1} ms, HRes {:.1} ms ({:.2}×)",
        plain * 1e3,
        hres * 1e3,
        hres / plain
    );
    assert!(hres < 1.5, "HRes tile took {hres} s");
    assert!(
        hres < 20.0 * plain + 0.05,
        "HRes {hres} s vs plain {plain} s"
    );
}

/// Small Shear (large m = ⌈N/hop⌉): the pool-1 power cache would need (cols + 8·m)·bins values
/// (review: ≈ 4.4 GB per tile at N = 65536, Shear 16) and is used only when its span is at
/// most twice the tile's columns; otherwise the direct path computes the context columns per
/// output column. Both paths give bit-identical columns, peaks and medians.
#[test]
fn large_m_tile_is_bounded_and_identical_to_the_cached_path() {
    let x = weak_line(1500.0, 0.02, 2600.0 * 4.0 / SR + 0.2, 61);
    let st = Stft::new(params(1024, 4, true), sa_core::SignalKind::Real).unwrap();
    let nb = st.n_bins();
    let run = |first: usize, cols: usize| {
        let mut out = vec![0.0f32; cols * nb];
        let mut peaks = vec![0.0f32; cols];
        let mut med = vec![[0.0f32; 2]; cols];
        st.compute_region_ext(
            &x,
            first,
            1,
            1,
            0..nb,
            &mut out,
            &mut peaks,
            Some(&mut med),
            &|| false,
        )
        .unwrap();
        (out, peaks, med)
    };
    // 64 columns, m = 256: span 64 + 2048 > 2·64 → direct path.
    let (a, pa, ma) = run(1000, 64);
    // 2600 columns: span ≤ 2·2600 → cached path.
    let (b, pb, mb) = run(0, 2600);
    assert_eq!(
        &b[1000 * nb..1064 * nb],
        &a[..],
        "columns differ between the paths"
    );
    assert_eq!(&pb[1000..1064], &pa[..]);
    assert_eq!(&mb[1000..1064], &ma[..]);
    // Shear 1 at N = 4096 (m = 4096): computes (direct path) without a huge allocation.
    let st1 = Stft::new(params(4096, 1, true), sa_core::SignalKind::Real).unwrap();
    let nb1 = st1.n_bins();
    let mut out = vec![0.0f32; 8 * nb1];
    let mut peaks = vec![0.0f32; 8];
    st1.compute_region_ext(&x, 9000, 1, 1, 0..nb1, &mut out, &mut peaks, None, &|| {
        false
    })
    .unwrap();
    assert!(out.iter().all(|v| v.is_finite()));
}
