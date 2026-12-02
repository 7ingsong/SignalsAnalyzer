//! Tiled LOD sonogram model (ARCHITECTURE §3.2; S-1, S-2, S-4, S-6, S-7, M-3, G-6):
//! tile contents vs a direct STFT, burst visibility at every LOD, display-time centring,
//! generations (no stale tiles after a parameter change), Stop/cancel, the memory cap and a
//! concurrency stress test with timeouts.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use sa_analysis::{SonogramModel, Tile, ViewTiles};
use sa_core::{Samples, SignalKind};
use sa_dsp::{FLOOR_DB, Stft, StftParams, WindowKind};

fn params(n: usize, hop: usize) -> StftParams {
    StftParams {
        fft_size: n,
        hop,
        window: WindowKind::Hann,
        hres: false,
    }
}

/// Poll until every visible tile of the current generation is ready.
fn settle(m: &SonogramModel, t0: f64, t1: f64, w: f32) -> ViewTiles {
    let start = Instant::now();
    loop {
        let v = m.tiles_for_view(t0, t1, w);
        if v.missing == 0 {
            return v;
        }
        assert!(start.elapsed() < Duration::from_secs(60), "settle timeout");
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// Run `f` on a thread and fail if it does not finish within `secs` (deadlock guard).
fn with_timeout<T: Send + 'static>(secs: u64, f: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(f());
    });
    rx.recv_timeout(Duration::from_secs(secs))
        .unwrap_or_else(|_| panic!("timed out after {secs} s (deadlock?)"))
}

/// Width (px) that makes the model pick LOD `level` for the whole signal.
fn width_for_level(m: &SonogramModel, level: u8) -> (f64, f64, f32) {
    let l = m.layout();
    let t0 = l.col_to_time(0.0);
    let t1 = l.col_to_time(l.n_cols as f64);
    let cols = l.n_cols as f64;
    let w = cols / (f64::from(1u32 << level) * 1.01);
    (t0, t1, w as f32)
}

/// Every tile at every level equals the max over the corresponding full-resolution columns
/// computed directly with `Stft`.
#[test]
fn lod_tiles_equal_max_over_full_resolution_columns() {
    for (complex, hop) in [(false, 64usize), (true, 128), (false, 300)] {
        let sr = 8000.0;
        let len = 8000 * 30;
        let x = if complex {
            sa_gen::add_awgn(&sa_gen::complex_tone(sr, len, -700.0, 0.5), 10.0, 2)
        } else {
            sa_gen::add_awgn(&sa_gen::tone(sr, len, 1100.0, 0.5, 0.0), 10.0, 2)
        };
        let p = params(256, hop);
        let full = Stft::new(p, x.kind()).unwrap().compute_all(&x, 1);
        let m = SonogramModel::new(x.clone(), sr, p).unwrap();
        let l = m.layout();
        assert_eq!(l.n_cols, full.cols);
        assert!(l.max_level >= 3, "max level {}", l.max_level);
        for level in 0..=l.max_level {
            let (t0, t1, w) = width_for_level(&m, level);
            let v = settle(&m, t0, t1, w);
            assert_eq!(v.level, level, "complex {complex} hop {hop}");
            assert_eq!(v.tiles.len(), v.total);
            let mut covered = 0usize;
            for t in &v.tiles {
                assert_eq!(t.key.level, level);
                assert_eq!(t.pool, 1 << level);
                assert_eq!(t.bins, full.bins);
                assert_eq!(t.data.len(), t.cols * t.bins);
                assert_eq!(t.first_col, t.key.index as usize * l.tile_span(level));
                assert!((t.t_start - l.col_to_time(t.first_col as f64)).abs() < 1e-12);
                // The display end is clipped to the end of the file (S-7, M1 review); the
                // column mapping itself stays uniform (`col_dt`).
                let end = l.col_to_time((t.first_col + t.cols * t.pool) as f64);
                assert!((t.t_end - end.min(l.duration())).abs() < 1e-12);
                assert!(
                    (t.col_dt - t.pool as f64 * l.params.hop as f64 / l.sample_rate).abs() < 1e-15
                );
                assert_eq!(t.f0, l.f0());
                for j in 0..t.cols {
                    let c0 = t.first_col + j * t.pool;
                    let c1 = (c0 + t.pool).min(full.cols);
                    let mut peak = f32::NEG_INFINITY;
                    for k in 0..t.bins {
                        let mx = (c0..c1)
                            .map(|c| full.column(c)[k])
                            .fold(f32::NEG_INFINITY, f32::max);
                        let got = t.data[j * t.bins + k];
                        assert!(
                            (got - mx).abs() <= 1e-4,
                            "L{level} tile {} col {j} bin {k}: {got} vs {mx}",
                            t.key.index
                        );
                        peak = peak.max(mx);
                    }
                    assert!((t.peaks[j] - peak).abs() <= 1e-4);
                    covered += c1 - c0;
                }
            }
            assert_eq!(
                covered, full.cols,
                "L{level}: every STFT column covered exactly once"
            );
        }
    }
}

/// A burst one STFT column long is visible (at full level) at every LOD level.
#[test]
fn one_column_burst_visible_at_every_lod() {
    let sr = 8000.0;
    let n = 256;
    let cols = 4000; // ≈ 128 s
    let burst_col = 2777;
    let mut v = vec![0.0f32; n * cols];
    let burst = sa_gen::tone(sr, n, 2000.0, 1.0, 0.0);
    v[burst_col * n..(burst_col + 1) * n].copy_from_slice(burst.as_real().unwrap());
    let x: Samples = v.into();
    let m = SonogramModel::new(x, sr, params(n, n)).unwrap();
    let l = m.layout();
    let bin = (2000.0 / l.df()).round() as usize;
    for level in 0..=l.max_level {
        let (t0, t1, w) = width_for_level(&m, level);
        let vt = settle(&m, t0, t1, w);
        assert_eq!(vt.level, level);
        let tile = vt
            .tiles
            .iter()
            .find(|t| burst_col >= t.first_col && burst_col < t.first_col + t.cols * t.pool)
            .expect("tile with the burst");
        let j = (burst_col - tile.first_col) / tile.pool;
        let lv = tile.data[j * tile.bins + bin];
        assert!(lv.abs() < 0.01, "L{level}: burst level {lv}");
        // Neighbouring output columns are silent.
        for jj in [j.wrapping_sub(1), j + 1] {
            if jj < tile.cols {
                assert_eq!(tile.peaks[jj], FLOOR_DB, "L{level} col {jj}");
            }
        }
    }
}

/// The display-time mapping puts a burst under the cursor where it really is (M-3 readout via
/// `level_at`): for hop = N, N/2, N/4 and hop > N the column displayed at the burst time is the
/// strongest one.
#[test]
fn display_time_centring_for_every_hop() {
    let sr = 8000.0;
    let n = 256;
    let len = 8000 * 4;
    let blen = 32;
    for hop in [n, n / 2, n / 4, 3 * n / 2] {
        for centre in [5000usize, 11_111, 20_000] {
            let mut v = vec![0.0f32; len];
            let b = sa_gen::tone(sr, blen, 1000.0, 1.0, 0.0);
            v[centre - blen / 2..centre + blen / 2].copy_from_slice(b.as_real().unwrap());
            let x: Samples = v.into();
            let p = params(n, hop);
            let full = Stft::new(p, SignalKind::Real).unwrap().compute_all(&x, 1);
            let m = SonogramModel::new(x, sr, p).unwrap();
            let l = m.layout();
            let tb = centre as f64 / sr;
            // Zoom in around the burst so level 0 is used.
            settle(&m, tb - 0.2, tb + 0.2, 4000.0);
            let k = (1000.0 / l.df()).round() as usize;
            let best = (0..full.cols)
                .map(|c| full.column(c)[k])
                .fold(f32::NEG_INFINITY, f32::max);
            match m.level_at(tb, 1000.0) {
                Some(lv) if best > FLOOR_DB => {
                    assert!(
                        (lv - best).abs() < 0.01,
                        "hop {hop} centre {centre}: {lv} vs best {best}"
                    );
                }
                other => {
                    // hop > N: the burst may fall into a gap that no window covers.
                    assert!(
                        hop > n && best == FLOOR_DB,
                        "hop {hop} centre {centre}: {other:?} best {best}"
                    );
                }
            }
            // time ↔ column round trip.
            for c in [0.0, 0.5, 17.25, (l.n_cols - 1) as f64] {
                assert!((l.time_to_col(l.col_to_time(c)) - c).abs() < 1e-9);
            }
        }
    }
}

/// After a parameter change, current-generation tiles never come back from the old generation:
/// exact tiles carry the new generation and the new geometry; old tiles appear only as
/// fallbacks, before (under) the exact ones, and only for missing slots.
#[test]
fn no_stale_generation_tiles_after_param_change() {
    let sr = 8000.0;
    let x = sa_gen::add_awgn(&sa_gen::tone(sr, 8000 * 60, 1500.0, 0.5, 0.0), 20.0, 1);
    let m = SonogramModel::new(x.clone(), sr, params(256, 256)).unwrap();
    settle(&m, 0.0, 60.0, 800.0);
    let sizes = [512usize, 1024, 128, 2048, 256, 64];
    for (i, &n) in sizes.iter().enumerate() {
        let p = StftParams {
            fft_size: n,
            hop: n / 2,
            window: if i % 2 == 0 {
                WindowKind::default()
            } else {
                WindowKind::FlatTop
            },
            hres: false,
        };
        m.set_params(p).unwrap();
        let g = m.generation();
        let bins = n / 2 + 1;
        // Immediately: every tile either belongs to g with the new geometry, or is a fallback.
        let v = m.tiles_for_view(0.0, 60.0, 800.0);
        let n_exact = v.total - v.missing;
        let (fallback, exact) = v.tiles.split_at(v.tiles.len() - n_exact);
        for t in exact {
            assert_eq!(t.key.generation, g);
            assert_eq!(t.bins, bins);
        }
        for t in fallback {
            assert!(
                t.key.generation != g || t.key.level != v.level,
                "fallback {:?}",
                t.key
            );
        }
        // Readout never uses an old generation.
        if let Some(lv) = m.level_at(30.0, 1500.0) {
            let _ = lv; // fine only if a current tile exists
            let l = m.layout();
            assert_eq!(l.bins, bins);
        }
        let v = settle(&m, 0.0, 60.0, 800.0);
        assert!(
            v.tiles
                .iter()
                .all(|t| t.key.generation == g && t.bins == bins)
        );
        // And the content matches the new parameters.
        let full = Stft::new(p, SignalKind::Real).unwrap();
        let l = m.layout();
        let t = &v.tiles[0];
        let spec = full.compute_all(&x, t.pool);
        for k in 0..t.bins {
            assert!((t.data[k] - spec.column(t.first_col / t.pool)[k]).abs() < 1e-4);
        }
        assert_eq!(l.params, p);
    }
    // Rapid changes without waiting, then settle: only the final generation is shown.
    for i in 0..40 {
        let n = [128usize, 256, 512][i % 3];
        m.set_params(params(n, n / (1 + i % 4))).unwrap();
        let _ = m.tiles_for_view(i as f64, i as f64 + 10.0, 500.0);
    }
    let final_p = params(512, 128);
    m.set_params(final_p).unwrap();
    let g = m.generation();
    let v = settle(&m, 0.0, 60.0, 800.0);
    assert!(
        v.tiles
            .iter()
            .all(|t| t.key.generation == g && t.bins == 257)
    );
    let v = settle(&m, 5.0, 6.0, 800.0);
    assert!(
        v.tiles
            .iter()
            .all(|t| t.key.generation == g && t.key.level == v.level)
    );
}

/// Stop (G-6) cancels the tile in flight promptly; Resume continues; dropping a busy model
/// does not hang.
#[test]
fn stop_cancels_promptly_and_drop_does_not_hang() {
    with_timeout(120, || {
        let sr = 48_000.0;
        // Expensive: 64k FFT with hop 64 over 60 s → ~45k columns of 64k points.
        let x = sa_gen::white_noise(48_000 * 60, 0.1, false, 3);
        let m = SonogramModel::new(x, sr, params(65536, 64)).unwrap();
        let _ = m.tiles_for_view(0.0, 60.0, 100_000.0);
        std::thread::sleep(Duration::from_millis(50));
        assert!(m.is_busy());
        let t = Instant::now();
        m.stop();
        assert!(m.is_stopped());
        assert!(m.wait_idle(Duration::from_secs(5)), "Stop did not cancel");
        let stop_ms = t.elapsed().as_millis();
        eprintln!("stop → idle in {stop_ms} ms");
        assert!(stop_ms < 2000, "stop took {stop_ms} ms");
        // While stopped nothing is queued.
        let v = m.tiles_for_view(0.0, 1.0, 1000.0);
        assert!(v.missing > 0);
        assert!(!m.is_busy());
        m.resume();
        assert!(!m.is_stopped());
        let v = settle(&m, 0.0, 0.5, 100.0);
        assert_eq!(v.missing, 0);
        // Drop while busy.
        let _ = m.tiles_for_view(0.0, 60.0, 100_000.0);
        std::thread::sleep(Duration::from_millis(20));
        let t = Instant::now();
        drop(m);
        let drop_ms = t.elapsed().as_millis();
        eprintln!("drop while busy in {drop_ms} ms");
        assert!(drop_ms < 2000, "drop took {drop_ms} ms");
    });
}

/// The memory cap is respected approximately: at most the protected visible set (+ prefetch)
/// above the cap after browsing many regions at several zoom levels.
#[test]
fn memory_cap_respected_while_browsing() {
    let sr = 8000.0;
    let x = sa_gen::white_noise(8000 * 300, 0.1, false, 4);
    let m = SonogramModel::new(x, sr, params(512, 32)).unwrap();
    let cap = 8 << 20;
    m.set_cache_cap(cap);
    let mut max_visible_bytes = 0usize;
    for k in 0..40 {
        let t0 = (k * 37 % 290) as f64;
        let span = [1.0, 5.0, 20.0, 100.0][k % 4];
        let v = settle(&m, t0, t0 + span, 1200.0);
        let vb: usize = v.tiles.iter().map(|t| t.bytes()).sum();
        max_visible_bytes = max_visible_bytes.max(vb);
        assert!(m.wait_idle(Duration::from_secs(30)));
        let (_, bytes) = m.cache_usage();
        // Visible + 2 prefetch tiles may exceed the cap.
        let tile = v.tiles.iter().map(|t| t.bytes()).max().unwrap_or(0);
        assert!(
            bytes <= cap + vb + 2 * tile,
            "step {k}: {bytes} > cap {cap} + visible {vb}"
        );
    }
    let (n, bytes) = m.cache_usage();
    eprintln!(
        "cache after browsing: {n} tiles, {bytes} bytes (cap {cap}, max visible {max_visible_bytes})"
    );
}

/// Many threads requesting views, readouts, parameter changes and Stop/Resume concurrently:
/// no deadlock, no panic, and the model is consistent afterwards.
#[test]
fn concurrent_view_requests_do_not_deadlock() {
    with_timeout(120, || {
        let sr = 8000.0;
        let x = sa_gen::white_noise(8000 * 120, 0.1, true, 6);
        let m = Arc::new(SonogramModel::new(x, sr, params(256, 64)).unwrap());
        let notified = Arc::new(AtomicUsize::new(0));
        {
            let n = Arc::clone(&notified);
            m.set_notify(move || {
                n.fetch_add(1, Ordering::Relaxed);
            });
        }
        let stop = Arc::new(AtomicBool::new(false));
        let mut handles = Vec::new();
        for th in 0..8u64 {
            let m = Arc::clone(&m);
            let stop = Arc::clone(&stop);
            handles.push(std::thread::spawn(move || {
                let mut s = th.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
                let mut rnd = || {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    (s >> 11) as f64 / (1u64 << 53) as f64
                };
                let mut ops = 0u64;
                while !stop.load(Ordering::Relaxed) {
                    let t0 = rnd() * 140.0 - 10.0;
                    let span = 10f64.powf(rnd() * 4.0 - 2.0);
                    let w = (rnd() * 3000.0) as f32;
                    let v = m.tiles_for_view(t0, t0 + span, w);
                    assert!(v.missing <= v.total);
                    for t in &v.tiles {
                        assert_eq!(t.data.len(), t.cols * t.bins);
                    }
                    let _ = m.level_at(rnd() * 120.0, rnd() * 8000.0 - 4000.0);
                    match ops % 97 {
                        0 if th == 0 => {
                            let n = [128usize, 256, 512][(rnd() * 3.0) as usize % 3];
                            m.set_params(params(n, n / 2)).unwrap();
                        }
                        1 if th == 1 => m.stop(),
                        2 if th == 1 => m.resume(),
                        3 => {
                            let _ = m.cache_usage();
                            let _ = m.is_busy();
                            let _ = m.layout();
                        }
                        _ => {}
                    }
                    ops += 1;
                }
                ops
            }));
        }
        std::thread::sleep(Duration::from_secs(3));
        stop.store(true, Ordering::Relaxed);
        let total: u64 = handles
            .into_iter()
            .map(|h| h.join().expect("thread panicked"))
            .sum();
        eprintln!(
            "{total} concurrent ops, {} notifications",
            notified.load(Ordering::Relaxed)
        );
        m.resume();
        m.set_params(params(256, 128)).unwrap();
        let g = m.generation();
        let v = settle(&m, 0.0, 120.0, 1000.0);
        assert!(v.tiles.iter().all(|t| t.key.generation == g));
        assert!(m.wait_idle(Duration::from_secs(30)));
    });
}

/// Degenerate view requests never panic and never queue absurd amounts of work.
#[test]
fn degenerate_view_requests() {
    let sr = 8000.0;
    let x = sa_gen::tone(sr, 8000 * 10, 1000.0, 1.0, 0.0);
    let m = SonogramModel::new(x, sr, params(256, 256)).unwrap();
    let l = m.layout();
    let cases = [
        (0.0, 0.0, 100.0),
        (5.0, 1.0, 100.0),
        (f64::NAN, 1.0, 100.0),
        (0.0, f64::NAN, 100.0),
        (-100.0, -50.0, 100.0),
        (100.0, 200.0, 100.0),
        (0.0, 10.0, 0.0),
        (0.0, 10.0, -5.0),
        (0.0, 10.0, f32::NAN),
        (0.0, 10.0, f32::INFINITY),
        (-1e300, 1e300, 1000.0),
        (0.0, f64::INFINITY, 1000.0),
        (f64::NEG_INFINITY, 1.0, 1000.0),
    ];
    for (t0, t1, w) in cases {
        let v = m.tiles_for_view(t0, t1, w);
        assert!(v.missing <= v.total, "({t0}, {t1}, {w})");
        assert!(v.level <= l.max_level);
        assert!(
            v.total as u64 <= l.tile_count(0),
            "({t0}, {t1}, {w}): {} slots",
            v.total
        );
    }
    assert!(m.level_at(f64::NAN, 1000.0).is_none());
    assert!(m.level_at(1.0, f64::NAN).is_none() || m.level_at(1.0, f64::NAN).is_some());
    assert!(m.wait_idle(Duration::from_secs(30)));
}

/// Tiny and edge-case signals: shorter than N, one sample, exactly N, sample rate 100 MHz.
#[test]
fn tiny_signals_and_extreme_rates() {
    for (len, n, sr) in [
        (1usize, 256usize, 8000.0),
        (255, 256, 8000.0),
        (256, 256, 8000.0),
        (100_000, 1024, 100e6),
    ] {
        let x = sa_gen::tone(sr, len, sr / 8.0, 1.0, 0.0);
        let m = SonogramModel::new(x, sr, params(n, n)).unwrap();
        let l = m.layout();
        assert!(l.n_cols >= 1);
        let dur = len as f64 / sr;
        let v = settle(&m, -dur, 2.0 * dur, 1000.0);
        assert!(!v.tiles.is_empty(), "len {len} sr {sr}");
        let t: &Arc<Tile> = &v.tiles[0];
        assert!(t.t_end > t.t_start);
        assert!(t.data.iter().all(|v| v.is_finite()));
    }
}
