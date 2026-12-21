//! HRes (SA 6.1.2.0, SA's method: `sa_dsp::hres`, `sa_analysis::sonogram::hres_tile`): an
//! unsharp mask along frequency on SA's levels of the displayed column. On a tile of the
//! model it must keep the strongest line of every column at its level (+1 dB in SA's scale),
//! narrow the trace, push the noise floor down, keep the tile geometry, give the HRes tile a
//! key of its own, and stay cheap.

use std::sync::Arc;
use std::time::{Duration, Instant};

use sa_analysis::sonogram::{SonogramModel, Tile, hres_tile};
use sa_core::{Samples, SignalKind};
use sa_dsp::level::{sa_level, sa_level_k};
use sa_dsp::stft::StftParams;
use sa_dsp::window::WindowKind;

const SR: f64 = 8000.0;

fn params() -> StftParams {
    StftParams {
        avg: 1,
        fft_size: 1024,
        hop: 1024,
        window: WindowKind::Kaiser { beta: 8.0 },
    }
}

/// A tone at 1000 Hz (amplitude 0.3) in white noise of RMS 0.01, 4 s.
fn signal() -> Samples {
    let n = (4.0 * SR) as usize;
    match (
        sa_gen::tone(SR, n, 1000.0, 0.3, 0.3),
        sa_gen::white_noise(n, 0.01, false, 7),
    ) {
        (Samples::Real(a), Samples::Real(b)) => {
            Samples::Real(a.iter().zip(b.iter()).map(|(p, q)| p + q).collect())
        }
        _ => unreachable!("real signals"),
    }
}

fn settled_tiles(m: &SonogramModel) -> Vec<Arc<Tile>> {
    let start = Instant::now();
    loop {
        let v = m.tiles_for_view_2d(0.0, 4.0, 1000.0, 0.0, SR / 2.0, 513.0);
        if v.missing == 0 {
            return v.tiles;
        }
        assert!(
            start.elapsed() < Duration::from_secs(20),
            "tiles not computed"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// Drop (dB) from the line's bin to the bins `d` away on both sides (mean): a narrower trace
/// drops faster.
fn shoulder_drop(col: &[f32], k: usize, d: usize) -> f32 {
    col[k] - (col[k - d] + col[k + d]) / 2.0
}

#[test]
fn hres_tile_sharpens_lines_and_darkens_the_floor() {
    let x = signal();
    let m = SonogramModel::new(x, SR, params()).unwrap();
    let tiles = settled_tiles(&m);
    let k = sa_level_k(&params(), SignalKind::Real) as f32;
    let t = tiles
        .iter()
        .find(|t| t.bin_pool == 1 && t.cols > 4)
        .expect("a full-resolution tile");
    // 513 bins on 513 px: L = (1 + 1)·18 = 36 → 35 px = 35 bins.
    let len =
        sa_dsp::hres::hres_kernel_bins(sa_dsp::hres::hres_kernel_px(513.0, 513.0), 513.0 / 513.0);
    assert_eq!(len, 35);
    let h = hres_tile(t, len, 0..t.bins, k, 1);
    assert_eq!(h.key.variant, 1);
    assert_eq!(h.key.index, t.key.index);
    assert_eq!(
        (h.cols, h.bins, h.t_start, h.df),
        (t.cols, t.bins, t.t_start, t.df)
    );
    let line_bin = (1000.0 / t.df).round() as usize;
    let (mut floor_plain, mut floor_hres, mut n) = (0.0f64, 0.0f64, 0usize);
    for c in 1..t.cols - 1 {
        let plain: Vec<f32> = t.data[c * t.bins..(c + 1) * t.bins]
            .iter()
            .map(|&v| sa_level(v, k))
            .collect();
        let hres: Vec<f32> = h.data[c * h.bins..(c + 1) * h.bins]
            .iter()
            .map(|&v| sa_level(v, k))
            .collect();
        // The line is the column's strongest signal and keeps its level + 1 dB.
        let pk = plain[line_bin];
        assert!((hres[line_bin] - (pk + 1.0)).abs() < 0.05, "col {c}");
        for d in [2, 3] {
            let (a, b) = (
                shoulder_drop(&hres, line_bin, d),
                shoulder_drop(&plain, line_bin, d),
            );
            assert!(
                a > b + 3.0,
                "col {c}, ±{d} bins: HRes drop {a:.1} dB, plain {b:.1} dB"
            );
        }
        // ALC peaks follow the new column maximum.
        assert!((sa_level(h.peaks[c], k) - (pk + 1.0)).abs() < 0.05);
        for b in (50..200).chain(300..450) {
            floor_plain += f64::from(plain[b]);
            floor_hres += f64::from(hres[b]);
            n += 1;
        }
    }
    let (fp, fh) = (floor_plain / n as f64, floor_hres / n as f64);
    println!("floor: plain {fp:.1} dB, HRes {fh:.1} dB (SA levels)");
    assert!(fh < fp - 10.0, "floor plain {fp:.1}, HRes {fh:.1}");
}

/// Cost: one full-resolution 512 × 2049 tile with HRes in well under 0.5 s.
#[test]
fn hres_tile_is_cheap() {
    let bins = 2049;
    let cols = 512;
    let data: Vec<f32> = (0..cols * bins)
        .map(|i| -90.0 + ((i * 7919) % 23) as f32)
        .collect();
    let t = Tile {
        key: sa_analysis::sonogram::TileKey {
            generation: 0,
            level: 0,
            blevel: 0,
            index: 0,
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
        t_end: 1.0,
        col_dt: 1.0 / cols as f64,
        f0: 0.0,
        df: 1.0,
        data,
        peaks: vec![-67.0; cols],
        apron: 0,
        apron_data: Vec::new(),
        apron_peaks: Vec::new(),
    };
    let start = Instant::now();
    let h = hres_tile(&t, 35, 0..bins, 6000.0, 7);
    let dt = start.elapsed().as_secs_f64();
    println!("512 × 2049 HRes tile: {:.1} ms", dt * 1e3);
    assert!(dt < 0.5, "{dt} s");
    assert!(h.data.iter().all(|v| v.is_finite()));
}

/// The rescale uses the visible maximum (a stronger signal outside the view does not dim
/// it); the kernel runs over the real neighbours beyond the view, so the floor at the view's
/// edges is the same as inside (SA 6.2.6.7 shows no edge brightening).
#[test]
fn hres_tile_uses_the_visible_column() {
    let (cols, bins) = (2, 64);
    let k = 16384.0f32;
    let data: Vec<f32> = (0..cols * bins)
        .map(|i| match i % bins {
            10 => -10.0, // strong, outside the view
            40 => -40.0, // the visible maximum
            _ => -90.0,
        })
        .collect();
    let t = Tile {
        key: sa_analysis::sonogram::TileKey {
            generation: 0,
            level: 0,
            blevel: 0,
            index: 0,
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
        t_end: 1.0,
        col_dt: 0.5,
        f0: 0.0,
        df: 1.0,
        data: data.clone(),
        peaks: vec![-10.0; cols],
        apron: 1,
        apron_data: data[..2 * bins].to_vec(),
        apron_peaks: vec![-10.0; 2],
    };
    let h = hres_tile(&t, 9, 30..64, k, 3);
    for c in 0..cols {
        let col = &h.data[c * bins..(c + 1) * bins];
        let vis_max = sa_level(-40.0, k);
        // Floor flat up to the view's lower edge (bin 30) and the column end.
        let fl = sa_level(col[50], k);
        for b in [30, 31, 63] {
            assert!((sa_level(col[b], k) - fl).abs() < 1e-3, "bin {b}");
        }
        assert!((sa_level(col[40], k) - (vis_max + 1.0)).abs() < 0.01);
        assert!((sa_level(h.peaks[c], k) - (vis_max + 1.0)).abs() < 0.01);
    }
    // The apron columns get the same processing.
    assert_eq!(h.apron_data.len(), 2 * bins);
    assert!((sa_level(h.apron_data[40], k) - (sa_level(-40.0, k) + 1.0)).abs() < 0.01);
}
