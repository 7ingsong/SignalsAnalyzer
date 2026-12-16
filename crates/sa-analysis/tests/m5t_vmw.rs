//! Tester M5 — VMW (V-1…V-5): period from a slant line (V-4, programmatic), by angle (V-2),
//! automatic alignment on frame structures with PakNet / TETRAPOL-like periods (108, 27,
//! 20 ms), stroboscopic step, large-file raster cost per viewport (V-5), edge cases.

use sa_analysis::fsk::vmw::{self, RasterParams};

const SR: f64 = 48_000.0;
const BR: f64 = 8000.0;

/// Discriminator-like NRZ (±1, 6 samples per bit) of frames of `period`
/// seconds starting with a fixed 48-bit sync word, the rest random.
fn frames(period: f64, secs: f64, seed: u64) -> Vec<f32> {
    frames_sync(period, secs, seed, 48)
}

fn frames_sync(period: f64, secs: f64, seed: u64, sync_bits: usize) -> Vec<f32> {
    let mut r = sa_gen::Rng::new(seed);
    let mut rs = sa_gen::Rng::new(12345);
    let sync: Vec<f32> = (0..sync_bits)
        .map(|_| if rs.next_u64() & 1 == 1 { 1.0 } else { -1.0 })
        .collect();
    let n = (secs * SR) as usize;
    // Integer sample arithmetic (the periods are whole samples at 48 kHz): exactly periodic.
    let fl = (period * SR).round() as usize;
    let spb = (SR / BR) as usize;
    let mut x = vec![0.0f32; n];
    let mut cur = 0.0f32;
    for (i, v) in x.iter_mut().enumerate() {
        let bit = (i % fl) / spb;
        if bit < sync.len() {
            cur = sync[bit];
        } else if (i % fl).is_multiple_of(spb) {
            cur = if r.next_u64() & 1 == 1 { 1.0 } else { -1.0 };
        }
        *v = cur;
    }
    x
}

/// Where the template `[c0, c0 + len)` of row 0 is found in row `r` (shift in px).
fn row_shift(img: &[f32], w: usize, r: usize) -> isize {
    row_shift_t(img, w, r, w / 2 - 10, 60)
}

fn row_shift_t(img: &[f32], w: usize, r: usize, c0: usize, len: usize) -> isize {
    let mut best = (f64::NEG_INFINITY, 0isize);
    for s in -(w as isize / 4)..=(w as isize / 4) {
        let mut acc = 0.0;
        for c in c0..c0 + len {
            let c2 = c as isize + s;
            if c2 < 0 || c2 >= w as isize {
                continue;
            }
            let (a, b) = (img[c], img[r * w + c2 as usize]);
            if a.is_finite() && b.is_finite() {
                acc += f64::from(a * b);
            }
        }
        if acc > best.0 {
            best = (acc, s);
        }
    }
    best.1
}

#[test]
fn slant_drag_and_angle_give_the_period() {
    let w = 800usize;
    let row_px = 3.0;
    println!("V-4 slant line drawn over the raster (programmatic drag, whole pixels):");
    println!("  period   T start    rows  k   drag dx,dy px   period from slant   rel. error");
    for (p, eps, k) in [
        (0.108, 0.01, 1u32),
        (0.108, -0.003, 1),
        (0.027, 0.02, 1),
        (0.020, 0.005, 1),
        (0.020, 0.0005, 10),
        (0.027, -0.001, 4),
    ] {
        let x = frames(p, 60.0, 3);
        let t = p * (1.0 + eps);
        let rows = 60usize;
        // Start so that the sync word of the second frame is in the middle of row 0.
        let start = p - 0.5 * t + 10.0 / w as f64 * t;
        let rp = RasterParams {
            start_s: start,
            period_s: t,
            step: k,
            rows,
            width: w,
        };
        let img = vmw::raster(&x, SR, &rp);
        // The "user" drags a line along the sync feature from row 0 to the last row where
        // it is still on screen (feature shift ≤ ¼ width).
        let mut last = 1;
        let mut dx = 0isize;
        for r in 1..rows {
            let s = row_shift(&img, w, r);
            // Stop where the feature leaves the search range or the match jumps (lost).
            let pred = if r > 1 {
                dx as f64 * r as f64 / (r - 1) as f64
            } else {
                s as f64
            };
            if s.unsigned_abs() >= w / 4 - 2 || (s as f64 - pred).abs() > 4.0 {
                break;
            }
            last = r;
            dx = s;
        }
        let dy = last as f64 * row_px;
        let pm = vmw::period_from_slant(t, dx as f64, dy, row_px, w as f64, k);
        let rel = (pm - p) / p;
        println!(
            "  {:5.1} ms {:+.4}   {last:3}  {k:2}   {:+4},{dy:5.0}       {:.6} ms        {rel:+.2e}",
            p * 1e3,
            eps,
            dx,
            pm * 1e3
        );
        // Whole-pixel drag: ≤ 2 px error over the line (both ends quantized).
        let bound = (2.0 / (last as f64)) * t / (w as f64 * f64::from(k)) / p + 1e-6;
        assert!(
            rel.abs() <= bound.max(2e-5),
            "P {p} eps {eps}: {rel} (bound {bound})"
        );
        // After the correction, rows are vertical: the sync feature does not move.
        let img2 = vmw::raster(&x, SR, &RasterParams { period_s: pm, ..rp });
        let drift = row_shift(&img2, w, last);
        assert!(drift.abs() <= 2, "after correction: {drift} px");
    }
    // By angle: a 45° slant at T = 0.1 s, 4 px rows, 400 px.
    let pa = vmw::period_from_angle(0.1, 45.0, 4.0, 400.0, 1);
    assert!((pa - 0.101).abs() < 1e-12);
    let pa = vmw::period_from_angle(0.1, -30.0, 4.0, 400.0, 2);
    assert!((pa - 0.1 * (1.0 - 30f64.to_radians().tan() * 4.0 / 800.0)).abs() < 1e-12);
}

#[test]
fn automatic_alignment_accuracy() {
    println!("measure_period (automatic alignment) on frame structures:");
    let mut fails: Vec<String> = Vec::new();
    println!("  period    start error   rows  k   measured − P (rel)   corr");
    for (p, eps, rows, k, sync_frac) in [
        (0.108, 0.01, 100usize, 1u32, 0.5),
        (0.108, -0.02, 100, 1, 0.5),
        (0.027, 0.005, 200, 1, 0.5),
        (0.027, 0.01, 50, 4, 0.5),
        (0.020, 0.003, 300, 1, 0.5),
        (0.020, -0.0002, 100, 20, 0.5),
        // Realistic frames: a 48-bit sync word (6 ms) in 108 / 27 / 20 ms.
        (0.108, 0.01, 100, 1, 0.0),
        (0.027, 0.005, 200, 1, 0.0),
        (0.020, 0.003, 300, 1, 0.0),
    ] {
        let sync_bits = if sync_frac > 0.0 {
            (sync_frac * p * BR) as usize
        } else {
            48
        };
        let x = frames_sync(p, 70.0, 9, sync_bits);
        let t = p * (1.0 + eps);
        let f = vmw::measure_period(&x, SR, 0.0123, t, rows, k);
        match f {
            Some(f) => {
                let rel = (f.period_s - p) / p;
                println!(
                    "  {:5.1} ms sync {sync_bits:4} bits  {eps:+.4}  {:4} {k:2}   {rel:+.2e}            {:.3}",
                    p * 1e3,
                    f.rows,
                    f.correlation
                );
                assert!(rel.abs() < 1e-5, "{p} {eps}: {rel}");
            }
            None => {
                println!(
                    "  {:5.1} ms sync {sync_bits:4} bits  {eps:+.4}: NO FIT",
                    p * 1e3
                );
                fails.push(format!(
                    "{} ms, sync {sync_bits} bits, start {eps:+}: no fit",
                    p * 1e3
                ));
            }
        }
    }
    // Random data without frame structure: no fit.
    let mut r = sa_gen::Rng::new(1);
    let noise: Vec<f32> = (0..(10.0 * SR) as usize)
        .map(|_| if r.next_u64() & 1 == 1 { 1.0 } else { -1.0 })
        .collect();
    let f = vmw::measure_period(&noise, SR, 0.0, 0.02, 100, 1);
    println!("random bits: {f:?}");
    assert!(f.is_none());
    assert!(fails.is_empty(), "automatic alignment: {fails:#?}");
}

#[test]
fn stroboscopic_step_rows() {
    let x: Vec<f32> = (0..48_000).map(|i| i as f32).collect();
    let rp = RasterParams {
        start_s: 0.1,
        period_s: 0.01,
        step: 7,
        rows: 5,
        width: 10,
    };
    let img = vmw::raster(&x, SR, &rp);
    for r in 0..5 {
        // First pixel of row r covers samples around (0.1 + r·7·0.01)·sr.
        let want = (0.1 + r as f64 * 0.07) * SR;
        let got = f64::from(img[r * 10]);
        assert!((got - want).abs() < 48.0, "row {r}: {got} vs {want}");
    }
    // Rows beyond the end are NaN; a start before 0 too; zero width does not panic.
    let rp = RasterParams {
        start_s: 0.9,
        period_s: 0.05,
        step: 1,
        rows: 4,
        width: 20,
    };
    let img = vmw::raster(&x, SR, &rp);
    assert!(img[0].is_finite());
    assert!(img[3 * 20 + 19].is_nan());
    let img = vmw::raster(
        &x,
        SR,
        &RasterParams {
            start_s: -1.0,
            ..rp
        },
    );
    assert!(img.iter().all(|v| v.is_nan()));
    let img = vmw::raster(&x, SR, &RasterParams { width: 0, ..rp });
    assert_eq!(img.len(), 4);
    assert!(vmw::measure_period(&x, SR, 2.0, 0.01, 10, 1).is_none());
    assert!(vmw::measure_period(&[], SR, 0.0, 0.01, 10, 1).is_none());
}

/// V-5: 10 min @ 48 kHz; the cost of a viewport raster does not depend on the file length
/// or on T. Gross bound here (0.5 s: about 3 ms on a desktop in debug, but the shared CI
/// runners, Windows debug in particular, are much slower); the V-5 0.1 s budget is
/// `slow_m5t_vmw_perf.rs`.
#[test]
fn large_file_viewport_cost() {
    let n = 10 * 60 * 48_000usize;
    let mut r = sa_gen::Rng::new(2);
    let x: Vec<f32> = (0..n)
        .map(|_| (r.next_u64() >> 40) as f32 / 16_777_216.0)
        .collect();
    println!("10 min @ 48 kHz ({n} samples), viewport 1200 × 300 rows:");
    let mut worst = 0.0f64;
    for (start, t, k) in [
        (0.0, 0.001, 1u32),
        (0.0, 0.020, 1),
        (300.0, 0.108, 1),
        (0.0, 1.0, 1),
        (10.0, 0.02, 1000),
        (590.0, 0.5, 1),
    ] {
        let rp = RasterParams {
            start_s: start,
            period_s: t,
            step: k,
            rows: 300,
            width: 1200,
        };
        let _ = vmw::raster(&x, 48_000.0, &rp);
        let t0 = std::time::Instant::now();
        let img = vmw::raster(&x, 48_000.0, &rp);
        let el = t0.elapsed().as_secs_f64();
        let finite = img.iter().filter(|v| v.is_finite()).count();
        println!(
            "  start {start:5} s T {:7.1} ms k {k:4}: {:.1} ms ({finite} finite px)",
            t * 1e3,
            el * 1e3
        );
        worst = worst.max(el);
    }
    assert!(worst < 0.5, "viewport raster {worst} s");
}

/// Sensitivity of the automatic alignment to the start error and to the share of the frame
/// that repeats (diagnostic table).
#[test]
fn automatic_alignment_sensitivity() {
    println!("measure_period: rows used / rel. error, 100 rows, k 1, start 0.0123 s");
    for (p, sync_frac) in [
        (0.108, 1.0),
        (0.108, 0.5),
        (0.108, 0.2),
        (0.027, 0.5),
        (0.020, 0.5),
    ] {
        let sync_bits = (sync_frac * p * BR) as usize;
        let x = frames_sync(p, 30.0, 9, sync_bits);
        // Normalized correlation of row 0 with rows 1, 2, 10 at the true period.
        let len = (p * SR).round() as usize;
        let a0 = (0.0123 * SR) as usize;
        let corr = |r: usize| {
            let a = &x[a0..a0 + len];
            let b = &x[a0 + r * len..a0 + r * len + len];
            let ma = a.iter().map(|&v| f64::from(v)).sum::<f64>() / len as f64;
            let mb = b.iter().map(|&v| f64::from(v)).sum::<f64>() / len as f64;
            let (mut xy, mut xx, mut yy) = (0.0, 0.0, 0.0);
            for (u, v) in a.iter().zip(b) {
                let (u, v) = (f64::from(*u) - ma, f64::from(*v) - mb);
                xy += u * v;
                xx += u * u;
                yy += v * v;
            }
            xy / (xx * yy).sqrt()
        };
        println!(
            "    row correlation at P: r1 {:.3} r2 {:.3} r10 {:.3}",
            corr(1),
            corr(2),
            corr(10)
        );
        let mut row = format!("  {:5.1} ms sync {:3.0} %:", p * 1e3, sync_frac * 100.0);
        for eps in [0.0, 1e-4, 1e-3, 3e-3, 1e-2] {
            let f = vmw::measure_period(&x, SR, 0.0123, p * (1.0 + eps), 100, 1);
            row.push_str(&match f {
                Some(f) => format!("  {eps:.0e}: {} rows {:+.1e}", f.rows, (f.period_s - p) / p),
                None => format!("  {eps:.0e}: none"),
            });
        }
        println!("{row}");
    }
}
