//! QA of GitHub issue #4 (SA 6.2.6.7 sonogram method), DSP part.
//!
//! * SA's level `v = 20·log10(|X|/N + 1)` on the 16-bit scale (`sa_dsp::level`): the chain
//!   STFT (dBFS) → `sa_level(·, sa_level_k)` against an independent f64 DFT of the 16-bit
//!   scaled samples, for real and complex signals and every window SA offers that the clone
//!   has (None, Hamming, Kaiser 4/6/8; Triangular does not exist in `WindowKind`), full-scale
//!   tones on a bin centre against the closed form `20·log10(32768·Σw/(2N) + 1)` (real) /
//!   `20·log10(32768·Σw/N + 1)` (complex), silence = 0 dB, float input above 1.0.
//! * SA's HRes (`sa_dsp::hres`): `hres_column` against a direct O(n·L) evaluation of
//!   `y[k] = L·x[k] − Σ_{0<|j|≤(L−1)/2} x[k+j]` (zero outside), rescaled by
//!   `(max x + 1)/max y`, values ≤ 0 → 0, on random columns, at the column edges and for
//!   degenerate lengths; `hres_kernel_px` against the spec's formula over a grid of H, B.

use sa_core::{Samples, SignalKind};
use sa_dsp::hres::{hres_column, hres_kernel_bins, hres_kernel_px};
use sa_dsp::level::{FULL_SCALE_16, dbfs_from_sa_level, sa_level, sa_level_alc, sa_level_k};
use sa_dsp::stft::{FLOOR_DB, Stft, StftParams};
use sa_dsp::window::{Window, WindowKind, bessel_i0};

// ---------------------------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------------------------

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
    fn gauss(&mut self) -> f64 {
        let u = self.uni().max(1e-300);
        let v = self.uni();
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
    }
}

/// The windows of SA's WinF that the clone has (Triangular is missing, see the report).
fn sa_windows() -> Vec<(&'static str, WindowKind)> {
    vec![
        ("None", WindowKind::Rectangular),
        ("Hamming", WindowKind::Hamming),
        ("Kaiser4", WindowKind::Kaiser { beta: 4.0 }),
        ("Kaiser6", WindowKind::Kaiser { beta: 6.0 }),
        ("Kaiser8", WindowKind::Kaiser { beta: 8.0 }),
    ]
}

/// SA's symmetric window (positions i/(N−1)) — the spec's definition, for the deviation.
fn sa_symmetric_sum(name: &str, n: usize) -> f64 {
    let m = (n - 1) as f64;
    (0..n)
        .map(|i| {
            let x = i as f64 / m;
            match name {
                "None" => 1.0,
                "Hamming" => 0.54 - 0.46 * (2.0 * std::f64::consts::PI * x).cos(),
                "Triangular" => 1.0 - (2.0 * x - 1.0).abs(),
                k => {
                    let beta: f64 = k.trim_start_matches("Kaiser").parse().unwrap();
                    let r = 2.0 * x - 1.0;
                    bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / bessel_i0(beta)
                }
            }
        })
        .sum()
}

fn params(n: usize, window: WindowKind) -> StftParams {
    StftParams {
        fft_size: n,
        hop: n,
        window,
    }
}

/// First column of the STFT on SA's scale.
fn sa_column(x: &Samples, p: StftParams) -> Vec<f32> {
    let stft = Stft::new(p, x.kind()).unwrap();
    let spec = stft.compute_all(x, 1);
    let k = sa_level_k(&p, x.kind()) as f32;
    spec.column(0).iter().map(|&db| sa_level(db, k)).collect()
}

/// Independent reference: `20·log10(|X|/N + 1)` of the 16-bit-scaled, windowed block by a
/// direct f64 DFT (the window coefficients are the clone's, so only the level chain is tested).
/// Complex: bins in the STFT's fftshifted order.
fn direct_sa_column(x: &Samples, n: usize, window: WindowKind) -> Vec<f64> {
    let w: Vec<f64> = Window::new_symmetric(window, n)
        .coeffs_f32()
        .iter()
        .map(|&c| f64::from(c))
        .collect();
    let (re, im): (Vec<f64>, Vec<f64>) = match x {
        Samples::Real(v) => (
            (0..n)
                .map(|i| FULL_SCALE_16 * f64::from(*v.get(i).unwrap_or(&0.0)))
                .collect(),
            vec![0.0; n],
        ),
        Samples::Complex(v) => (0..n)
            .map(|i| {
                let c = v.get(i).copied().unwrap_or_default();
                (
                    FULL_SCALE_16 * f64::from(c.re),
                    FULL_SCALE_16 * f64::from(c.im),
                )
            })
            .unzip(),
    };
    let dft = |k: usize| -> f64 {
        let (mut a, mut b) = (0.0f64, 0.0f64);
        for i in 0..n {
            let ph = -2.0 * std::f64::consts::PI * ((k * i) % n) as f64 / n as f64;
            let (s, c) = ph.sin_cos();
            let (xr, xi) = (re[i] * w[i], im[i] * w[i]);
            a += xr * c - xi * s;
            b += xr * s + xi * c;
        }
        (a * a + b * b).sqrt()
    };
    let lvl = |m: f64| 20.0 * (m / n as f64 + 1.0).log10();
    match x {
        Samples::Real(_) => (0..=n / 2).map(|k| lvl(dft(k))).collect(),
        Samples::Complex(_) => (0..n).map(|k| lvl(dft((k + n / 2) % n))).collect(),
    }
}

// ---------------------------------------------------------------------------------------------
// SA level scale
// ---------------------------------------------------------------------------------------------

/// Full-scale tones on a bin centre: the STFT → SA-level chain reads the closed form within
/// 0.01 dB for real and complex signals and every window; also reported against SA's
/// symmetric window definition.
#[test]
fn full_scale_tone_matches_the_closed_form() {
    let sr = 8000.0;
    for n in [64usize, 1024, 4096] {
        let bin = n / 8;
        let f = bin as f64 * sr / n as f64;
        for (name, w) in sa_windows() {
            let win = Window::new_symmetric(w, n);
            for kind in [SignalKind::Real, SignalKind::Complex] {
                let (x, half) = match kind {
                    SignalKind::Real => (
                        sa_gen::tone(sr, n, f, 1.0, std::f64::consts::FRAC_PI_2),
                        2.0,
                    ),
                    SignalKind::Complex => (sa_gen::complex_tone(sr, n, f, 1.0), 1.0),
                };
                let col = sa_column(&x, params(n, w));
                let idx = match kind {
                    SignalKind::Real => bin,
                    SignalKind::Complex => bin + n / 2,
                };
                let got = f64::from(col[idx]);
                let want = 20.0 * (FULL_SCALE_16 * win.sum() / (half * n as f64) + 1.0).log10();
                let sa_sym = 20.0
                    * (FULL_SCALE_16 * sa_symmetric_sum(name, n) / (half * n as f64) + 1.0).log10();
                println!(
                    "N {n:5} {name:8} {kind:?}: clone {got:8.4} dB, closed form {want:8.4}, SA symmetric window {sa_sym:8.4} (Δ {:+.4})",
                    got - sa_sym
                );
                assert!(
                    (got - want).abs() < 0.01,
                    "N {n} {name} {kind:?}: {got} vs {want}"
                );
                // The periodic window of the clone vs SA's symmetric one: < 0.15 dB at N = 64,
                // < 0.01 dB from N = 1024.
                let tol = if n < 1024 { 0.15 } else { 0.01 };
                assert!(
                    (got - sa_sym).abs() < tol,
                    "N {n} {name} {kind:?}: {got} vs SA {sa_sym}"
                );
            }
        }
    }
    // The spec's anchor values: None ≈ 84.3 dB, Kaiser 8 ≈ 75 dB in SA (77.1 with our β = 8).
    let none = sa_column(
        &sa_gen::tone(8000.0, 1024, 1000.0, 1.0, std::f64::consts::FRAC_PI_2),
        params(1024, WindowKind::Rectangular),
    )[128];
    assert!((none - 84.29).abs() < 0.01, "None full scale {none}");
    let k8 = sa_column(
        &sa_gen::tone(8000.0, 1024, 1000.0, 1.0, std::f64::consts::FRAC_PI_2),
        params(1024, WindowKind::Kaiser { beta: 8.0 }),
    )[128];
    assert!((74.0..78.0).contains(&k8), "Kaiser 8 full scale {k8}");
}

/// Every bin of noise + tone columns (levels from ≈ 0 to ≈ 100 dB), real and complex, every
/// window, odd-ish sizes: the chain equals the direct DFT within 0.01 dB (DC / Nyquist of real
/// signals excluded: the clone's documented −6.02 dB mirror correction).
#[test]
fn every_bin_matches_a_direct_dft() {
    let mut rng = Rng(0x5eed_1234_abcd);
    let mut worst = 0.0f64;
    for n in [64usize, 256] {
        for (name, w) in sa_windows() {
            for complex in [false, true] {
                for rms in [1e-6f64, 3e-5, 1e-3, 0.1, 1.0, 3.0] {
                    let x = if complex {
                        let v: Vec<sa_core::Complex32> = (0..n)
                            .map(|i| {
                                let t = 2.0 * std::f64::consts::PI * 13.3 * i as f64 / n as f64;
                                sa_core::Complex32::new(
                                    (rms * (rng.gauss() + 2.0 * t.cos())) as f32,
                                    (rms * (rng.gauss() + 2.0 * t.sin())) as f32,
                                )
                            })
                            .collect();
                        Samples::Complex(v.into())
                    } else {
                        let v: Vec<f32> = (0..n)
                            .map(|i| {
                                let t = 2.0 * std::f64::consts::PI * 21.7 * i as f64 / n as f64;
                                (rms * (rng.gauss() + 3.0 * t.sin())) as f32
                            })
                            .collect();
                        Samples::Real(v.into())
                    };
                    let got = sa_column(&x, params(n, w));
                    let want = direct_sa_column(&x, n, w);
                    assert_eq!(got.len(), want.len());
                    for (k, (&g, &r)) in got.iter().zip(&want).enumerate() {
                        if !complex && (k == 0 || k == n / 2) {
                            continue;
                        }
                        let d = (f64::from(g) - r).abs();
                        worst = worst.max(d);
                        assert!(
                            d < 0.01,
                            "N {n} {name} complex {complex} rms {rms} bin {k}: {g} vs {r}"
                        );
                    }
                }
            }
        }
    }
    println!("largest |chain − direct DFT| = {worst:.5} dB");
}

/// The DC bin of a real signal: SA reads `20·log10(32768·A·Σw/N + 1)`; the clone carries its
/// −6.02 dB mirror correction (documented deviation, `sa_dsp::level` module docs).
#[test]
fn dc_bin_of_a_real_signal_is_6_db_below_sa() {
    let n = 1024;
    let a = 0.25f32;
    let x = Samples::Real(vec![a; n].into());
    let col = sa_column(&x, params(n, WindowKind::Rectangular));
    let sa = 20.0 * (FULL_SCALE_16 * f64::from(a) + 1.0).log10();
    let d = sa - f64::from(col[0]);
    println!(
        "DC A = {a}: clone {:.3} dB, SA {sa:.3} dB, Δ {d:.3} dB",
        col[0]
    );
    assert!((d - 6.02).abs() < 0.01, "{d}");
}

/// Digital silence reads exactly 0 dB on every bin (real and complex, every window); signals far
/// below one 16-bit step compress to ≈ 0 dB.
#[test]
fn silence_is_zero_db() {
    for (_, w) in sa_windows() {
        for x in [
            Samples::Real(vec![0.0f32; 512].into()),
            Samples::Complex(vec![sa_core::Complex32::default(); 512].into()),
        ] {
            let col = sa_column(&x, params(512, w));
            assert!(col.iter().all(|&v| v == 0.0), "{w:?}: {:?}", &col[..4]);
        }
        let tiny = sa_gen::tone(8000.0, 512, 1000.0, 1e-9, 0.3);
        let col = sa_column(&tiny, params(512, w));
        assert!(col.iter().all(|&v| (0.0..0.01).contains(&v)), "{w:?}");
    }
    assert_eq!(sa_level(FLOOR_DB, 16384.0), 0.0);
    assert_eq!(sa_level(f32::NEG_INFINITY, 16384.0), 0.0);
}

/// Float input above full scale is not clipped: amplitude 4 reads 12.04 dB above amplitude 1
/// (None: 96.33 dB), also through the inverse.
#[test]
fn float_input_above_full_scale() {
    let n = 1024;
    let f = 128.0 * 8000.0 / n as f64;
    for amp in [1.0f64, 2.0, 4.0, 100.0] {
        let x = sa_gen::tone(8000.0, n, f, amp, std::f64::consts::FRAC_PI_2);
        let col = sa_column(&x, params(n, WindowKind::Rectangular));
        let want = 20.0 * (16384.0 * amp + 1.0).log10();
        assert!(
            (f64::from(col[128]) - want).abs() < 0.01,
            "amp {amp}: {} vs {want}",
            col[128]
        );
        let k = sa_level_k(&params(n, WindowKind::Rectangular), SignalKind::Real) as f32;
        let back = dbfs_from_sa_level(col[128], k);
        assert!(
            (f64::from(back) - 20.0 * amp.log10()).abs() < 0.01,
            "amp {amp}: inverse {back}"
        );
    }
}

/// `sa_level` is monotonic, ≥ 0, and inverted by `dbfs_from_sa_level` (property over a
/// dense grid of levels and k values of real windows).
#[test]
fn level_monotonic_and_invertible() {
    for (_, w) in sa_windows() {
        for kind in [SignalKind::Real, SignalKind::Complex] {
            for n in [64usize, 1024, 16384] {
                let k = sa_level_k(&params(n, w), kind) as f32;
                let mut prev = -1.0f32;
                let mut db = -200.0f32;
                while db <= 40.0 {
                    let v = sa_level(db, k);
                    assert!(v >= 0.0 && v >= prev, "{w:?} {db}: {v} < {prev}");
                    prev = v;
                    if v > 1.0 {
                        let back = dbfs_from_sa_level(v, k);
                        assert!((back - db).abs() < 0.01, "{w:?} {db} → {v} → {back}");
                    }
                    db += 0.37;
                }
            }
        }
    }
}

/// SA's ALC level: `20·log10(2900·|X|/|X|max + 1)` relative to the peak.
#[test]
fn alc_level_formula() {
    let mut rng = Rng(77);
    for _ in 0..1000 {
        let peak = -100.0 + 120.0 * rng.uni() as f32;
        let db = peak - 150.0 * rng.uni() as f32;
        let r = 10f64.powf(f64::from(db - peak) / 20.0);
        let want = 20.0 * (2900.0 * r + 1.0).log10() - 20.0 * 2901f64.log10();
        let got = f64::from(sa_level_alc(db, peak));
        assert!((got - want).abs() < 1e-3, "{db} {peak}: {got} vs {want}");
        assert!(got <= 1e-4);
    }
    assert!((f64::from(sa_level_alc(FLOOR_DB, -3.0)) + 20.0 * 2901f64.log10()).abs() < 1e-3);
}

// ---------------------------------------------------------------------------------------------
// HRes
// ---------------------------------------------------------------------------------------------

/// The spec's HRes, evaluated directly.
fn direct_hres(x: &[f32], len: usize) -> Vec<f32> {
    let n = x.len();
    if n <= 1 || len <= 1 {
        return x.to_vec();
    }
    let half = (len - 1) / 2;
    let l = (2 * half + 1) as f64;
    let y: Vec<f64> = (0..n)
        .map(|k| {
            let mut s = l * f64::from(x[k]);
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
    let max_x = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let max_y = y.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let scale = if max_y > 0.0 {
        (f64::from(max_x) + 1.0) / max_y
    } else {
        0.0
    };
    y.iter().map(|&v| ((v * scale) as f32).max(0.0)).collect()
}

/// Random columns (SA levels 0…100 dB, lines over a floor, silence runs), random lengths and
/// odd kernels up to longer than the column: the prefix-sum implementation equals the direct
/// formula (relative 1e-4 of the column maximum).
#[test]
fn hres_column_matches_direct_evaluation() {
    let mut rng = Rng(0xfeed);
    let mut scratch = Vec::new();
    let mut worst = 0.0f32;
    for case in 0..2000 {
        let n = 1 + (rng.next() % 600) as usize;
        let len = 1 + 2 * (rng.next() % 200) as usize;
        let floor = 40.0 * rng.uni() as f32;
        let x: Vec<f32> = (0..n)
            .map(|_| match rng.next() % 20 {
                0 => 30.0 + 70.0 * rng.uni() as f32,
                1 => 0.0,
                _ => (floor + 3.0 * rng.gauss() as f32).max(0.0),
            })
            .collect();
        let want = direct_hres(&x, len);
        let mut got = x.clone();
        hres_column(&mut got, len, &mut scratch);
        let max = x.iter().copied().fold(0.0f32, f32::max) + 1.0;
        for k in 0..n {
            let d = (got[k] - want[k]).abs();
            worst = worst.max(d / max);
            assert!(
                d <= 1e-4 * max,
                "case {case} n {n} len {len} k {k}: {} vs {}",
                got[k],
                want[k]
            );
        }
        // The strongest output is max(x) + 1 (the strongest signal keeps its level + 1) unless
        // the column is silent or untouched; nothing negative.
        assert!(got.iter().all(|&v| v >= 0.0 && v.is_finite()));
        if n > 1 && len > 1 && x.iter().any(|&v| v > 0.0) {
            let gmax = got.iter().copied().fold(0.0f32, f32::max);
            assert!(
                (gmax - max).abs() < 1e-3 * max,
                "case {case}: max {gmax} vs {max}"
            );
        }
    }
    println!("largest relative |prefix-sum − direct| = {worst:e}");
}

/// Edge behaviour of `hres_column` itself: zero outside the slice it is given. The display
/// must give it the real neighbouring bins, so this applies only at the true spectrum ends
/// (real SA shows no brightening at the edges of a frequency zoom). Zero outside the column, so a flat column brightens towards its ends
/// (fewer neighbours are subtracted) — the spec's convolution, as in SA. An even kernel
/// length behaves like the next lower odd one.
#[test]
fn hres_edges_and_even_lengths() {
    let mut scratch = Vec::new();
    // Flat floor 20 dB, a line of 60 dB in the middle, L = 17.
    let mut x = vec![20.0f32; 101];
    x[50] = 60.0;
    let want = direct_hres(&x, 17);
    let mut got = x.clone();
    hres_column(&mut got, 17, &mut scratch);
    assert_eq!(got.len(), want.len());
    for k in 0..x.len() {
        assert!((got[k] - want[k]).abs() < 1e-4, "{k}");
    }
    // At the edge: y = 17·20 − 8·20 = 180 before the rescale; interior floor: 20.
    let y_peak = 17.0 * 60.0 - 16.0 * 20.0;
    let s = 61.0 / y_peak;
    assert!((got[0] - 180.0 * s).abs() < 1e-3, "edge {}", got[0]);
    assert!((got[30] - 20.0 * s).abs() < 1e-3, "interior {}", got[30]);
    assert!((got[50] - 61.0).abs() < 1e-3);
    println!(
        "edge glow: floor 20 dB → edge {:.2} dB, interior {:.2} dB, line {:.2} dB",
        got[0], got[30], got[50]
    );
    // Even length 18 = odd length 17.
    let mut even = x.clone();
    hres_column(&mut even, 18, &mut scratch);
    assert_eq!(even, got);
    // Constant column: unchanged before rescale, every value → max + 1 times the ratio; the
    // kernel longer than the column keeps it finite.
    let mut c = vec![10.0f32; 5];
    hres_column(&mut c, 3, &mut scratch);
    assert_eq!(c, direct_hres(&[10.0; 5], 3));
    let mut c = vec![10.0f32; 5];
    hres_column(&mut c, 1001, &mut scratch);
    // y = 1001·10 − 4·10 for every bin: all → 11.
    assert!(c.iter().all(|&v| (v - 11.0).abs() < 1e-4), "{c:?}");
    // Two values: L = 3.
    let mut c = vec![0.0f32, 50.0];
    hres_column(&mut c, 3, &mut scratch);
    assert_eq!(c, vec![0.0, 51.0]);
}

/// `hres_kernel_px` = `(round(H/B) + 1)·18`, limited to `H/2 − 1`, made odd, over a grid of
/// plot heights and bin counts; `hres_kernel_bins` converts with the pixels per bin.
#[test]
fn hres_kernel_formula_grid() {
    for h in [10.0f64, 37.0, 100.0, 333.0, 512.0, 900.0, 1080.0, 2160.0] {
        for b in [
            1.0f64, 3.0, 17.0, 64.0, 100.5, 257.0, 513.0, 1025.0, 8193.0, 65537.0,
        ] {
            let mut l = ((h / b).round() as usize + 1) * 18;
            let cap = ((h / 2.0).floor() as usize).saturating_sub(1);
            l = l.min(cap).max(1);
            if l % 2 == 0 {
                l -= 1;
            }
            let l = l.max(1);
            assert_eq!(hres_kernel_px(h, b), l, "H {h} B {b}");
            assert_eq!(hres_kernel_px(h, b) % 2, 1);
        }
    }
    for (lpx, ppb) in [(53usize, 1.0f64), (53, 0.25), (17, 3.0), (197, 7.3)] {
        let lb = hres_kernel_bins(lpx, ppb);
        assert_eq!(lb % 2, 1);
        // round, then +1 when even: within 1.5 of the exact ratio.
        assert!(
            (lb as f64 - lpx as f64 / ppb).abs() <= 1.5,
            "{lpx} {ppb}: {lb}"
        );
    }
    assert_eq!(hres_kernel_px(f64::NAN, 10.0), 1);
    assert_eq!(hres_kernel_bins(17, f64::INFINITY), 1);
}
