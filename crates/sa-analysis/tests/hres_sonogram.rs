//! HRes (SA 6.1.2.0, `sa_dsp::hres`): the wavelet mode of the sonogram must raise the
//! line-to-floor contrast of a weak line in noise, keep line frequencies and levels, be
//! deterministic and cancellable, give the same picture through the tile model, keep the ALC
//! peaks, and stay within a performance bound on a 1024-column tile.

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

/// A weak clock-like line (≈ 5 dB over the floor's mean at N = 2048, barely visible) gains
/// ≥ 6 dB of line-to-floor contrast (measured 4.6 → 12.0 dB); being only partly significant
/// per column it loses some level itself (measured 9.8 dB, bound 12 dB). A clear line (+20 dB) keeps its level within
/// 0.5 dB while the floor drops ≥ 12 dB.
#[test]
fn weak_line_contrast_increases() {
    let x = weak_line(1200.0, 0.006, 8.0, 11);
    let k = (1200.0 / (SR / 2048.0)).round() as usize;
    let mut res = Vec::new();
    for hres in [false, true] {
        let st = Stft::new(params(2048, 512, hres), sa_core::SignalKind::Real).unwrap();
        res.push(line_and_floor(&st.compute_all(&x, 1), k));
    }
    let ((l0, f0), (l1, f1)) = (res[0], res[1]);
    println!(
        "weak line: plain line {l0:.1} dB floor {f0:.1} dB contrast {:.1} dB | HRes line {l1:.1} \
         dB floor {f1:.1} dB contrast {:.1} dB",
        l0 - f0,
        l1 - f1
    );
    assert!(l1 - l0 > -12.0, "weak line lost {} dB", l0 - l1);
    assert!(
        (l1 - f1) >= (l0 - f0) + 6.0,
        "contrast {:.1} → {:.1} dB",
        l0 - f0,
        l1 - f1
    );
    // A clear line.
    let x = weak_line(1200.0, 0.06, 8.0, 12);
    let mut res = Vec::new();
    for hres in [false, true] {
        let st = Stft::new(params(2048, 512, hres), sa_core::SignalKind::Real).unwrap();
        res.push(line_and_floor(&st.compute_all(&x, 1), k));
    }
    let ((l0, f0), (l1, f1)) = (res[0], res[1]);
    println!(
        "clear line: plain line {l0:.1} dB floor {f0:.1} dB contrast {:.1} dB | HRes line \
         {l1:.1} dB floor {f1:.1} dB contrast {:.1} dB",
        l0 - f0,
        l1 - f1
    );
    assert!((l1 - l0).abs() < 0.5, "clear line level moved {l0} → {l1}");
    assert!(f0 - f1 >= 12.0, "floor dropped only {} dB", f0 - f1);
}

/// Line frequencies are not shifted: for MFSK-like tones the strongest bin of every column is
/// the same with and without HRes, and a line's level is kept exactly.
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

/// The median of a white-noise sonogram drops by `HRES_MEDIAN_DROP_DB` (± 1 dB) for every
/// SizeFFT and its high percentile is unchanged: the automatic level relies on both.
#[test]
fn noise_median_drop_matches_the_level_correction() {
    for (n, seed) in [(256usize, 1u64), (2048, 3), (8192, 4)] {
        let x = sa_gen::white_noise((4.0 * SR) as usize, 0.1, false, seed);
        let mut st = Vec::new();
        for hres in [false, true] {
            let s = Stft::new(params(n, n / 4, hres), sa_core::SignalKind::Real)
                .unwrap()
                .compute_all(&x, 1);
            st.push(sa_analysis::levels::level_stats_values(&s.data).unwrap());
        }
        let drop = st[0].median_db - st[1].median_db;
        println!("N {n}: median drop {drop:.1} dB");
        assert!(
            (drop - sa_dsp::hres::HRES_MEDIAN_DROP_DB).abs() < 1.0,
            "N {n}: {drop}"
        );
        assert!((st[0].high_db - st[1].high_db).abs() < 0.5);
    }
}
