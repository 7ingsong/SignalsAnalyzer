//! Golden accuracy tests of the sonogram STFT (S-1 SizeFFT, S-2 Shear, S-4 WinF, S-6 peaks)
//! with `sa-gen` signals of known parameters.
//!
//! Level convention (crate docs): a full-scale real sine (amp 1) or complex exponential
//! (|x| = 1) exactly on a bin centre reads 0 dBFS; between bins the window's scalloping loss
//! applies.
#![allow(clippy::needless_range_loop)]

use std::f64::consts::PI;

use sa_core::{Complex32, Samples, SignalKind};
use sa_dsp::{FLOOR_DB, Stft, StftParams, Window, WindowKind};

const ALL: [WindowKind; 8] = WindowKind::ALL;

fn params(n: usize, hop: usize, window: WindowKind) -> StftParams {
    StftParams {
        avg: 1,
        fft_size: n,
        hop,
        window,
    }
}

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap()
}

/// Deterministic uniform numbers in [0, 1).
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Magnitude response of the window at `delta` bins relative to DC gain, in dB (≤ 0).
fn scallop_db(w: &Window, delta: f64) -> f64 {
    let n = w.len() as f64;
    let (mut re, mut im) = (0.0, 0.0);
    for (i, &v) in w.coeffs.iter().enumerate() {
        let ph = -2.0 * PI * delta * i as f64 / n;
        re += v * ph.cos();
        im += v * ph.sin();
    }
    20.0 * ((re * re + im * im).sqrt() / w.sum()).log10()
}

/// Real tones at random (non-bin-centred) frequencies: peak bin is the nearest bin and its
/// level equals the window's scalloping response at that offset (±0.02 dB); flat-top reads
/// 0 dBFS ±0.05 dB anywhere.
#[test]
fn real_tone_level_at_arbitrary_frequency() {
    let sr = 48_000.0;
    let n = 1024;
    let mut rng = Lcg(42);
    let mut worst = vec![0.0f64; ALL.len()];
    for (wi, window) in ALL.into_iter().enumerate() {
        let stft = Stft::new(params(n, n, window), SignalKind::Real).unwrap();
        for _ in 0..25 {
            // Keep away from DC/Nyquist so the negative-frequency image does not interfere.
            let f = sr * (0.05 + 0.4 * rng.next());
            let amp = 0.5;
            let x = sa_gen::tone(sr, n * 3, f, amp, rng.next() * 6.0);
            let s = stft.compute_all(&x, 1);
            let col = s.column(1);
            let b = argmax(col);
            let exact = stft.params().freq_to_bin(SignalKind::Real, sr, f);
            assert!(
                (b as f64 - exact).abs() <= 0.5 + 1e-9,
                "{window:?} f {f}: bin {b} vs {exact}"
            );
            let expect = 20.0 * amp.log10() + scallop_db(stft.window(), b as f64 - exact);
            let err = f64::from(col[b]) - expect;
            worst[wi] = worst[wi].max(err.abs());
            let tol = if window == WindowKind::Rectangular {
                0.1
            } else {
                0.02
            };
            assert!(
                err.abs() < tol,
                "{window:?} f {f}: {} dB vs {expect}",
                col[b]
            );
            if window == WindowKind::FlatTop {
                assert!(
                    (f64::from(col[b]) - 20.0 * amp.log10()).abs() < 0.05,
                    "flat-top {f}: {}",
                    col[b]
                );
            }
            // peaks[] = column maximum.
            assert_eq!(s.peaks[1], col[b]);
        }
    }
    for (w, e) in ALL.iter().zip(&worst) {
        eprintln!(
            "real tone level error vs theory, {:<16} {e:.4} dB",
            w.name()
        );
    }
}

/// Complex tones at random positive and negative frequencies land in the right fftshifted bin
/// with the same level rules.
#[test]
fn complex_tone_level_and_negative_frequencies() {
    let sr = 1_000_000.0;
    let n = 2048;
    let mut rng = Lcg(7);
    for window in ALL {
        let stft = Stft::new(params(n, n, window), SignalKind::Complex).unwrap();
        assert_eq!(stft.n_bins(), n);
        for _ in 0..20 {
            let f = sr * (rng.next() - 0.5) * 0.98;
            let x = sa_gen::complex_tone(sr, n * 3, f, 0.25);
            let s = stft.compute_all(&x, 1);
            let col = s.column(1);
            let b = argmax(col);
            let exact = stft.params().freq_to_bin(SignalKind::Complex, sr, f);
            assert!(
                (b as f64 - exact).abs() <= 0.5 + 1e-9,
                "{window:?} f {f}: bin {b} vs {exact}"
            );
            let bf = stft.params().bin_freq(SignalKind::Complex, sr, b);
            assert!((bf - f).abs() <= sr / n as f64 / 2.0 + 1e-6);
            assert_eq!(f < -sr / n as f64, bf < 0.0, "sign of f {f} vs bin {bf}");
            let expect = 20.0 * 0.25f64.log10() + scallop_db(stft.window(), b as f64 - exact);
            assert!(
                (f64::from(col[b]) - expect).abs() < 0.02,
                "{window:?} f {f}: {} vs {expect}",
                col[b]
            );
            // The mirror frequency is far down (no image for a complex exponential).
            let mirror = (n - b) % n;
            // (Threshold above the far side-lobe leakage of the worst non-rectangular window.)
            if (mirror as i64 - b as i64).abs() > 8 && window != WindowKind::Rectangular {
                assert!(
                    col[mirror] < col[b] - 60.0,
                    "{window:?} image at {mirror}: {}",
                    col[mirror]
                );
            }
        }
    }
}

/// Independent check of the normalization and the fftshift: a direct f64 DFT of the same
/// windowed block.
#[test]
fn matches_direct_dft() {
    let n = 64;
    let mut rng = Lcg(3);
    for window in [WindowKind::Hann, WindowKind::default(), WindowKind::FlatTop] {
        let w = Window::new_symmetric(window, n);
        // Real.
        let x: Vec<f32> = (0..n * 2).map(|_| (rng.next() - 0.5) as f32).collect();
        let stft = Stft::new(params(n, 32, window), SignalKind::Real).unwrap();
        let s = stft.compute_all(&Samples::from(x.clone()), 1);
        for c in 0..s.cols {
            for k in 0..=n / 2 {
                let (mut re, mut im) = (0.0, 0.0);
                for i in 0..n {
                    let v = x.get(c * 32 + i).copied().unwrap_or(0.0) as f64 * w.coeffs[i];
                    let ph = -2.0 * PI * (k * i) as f64 / n as f64;
                    re += v * ph.cos();
                    im += v * ph.sin();
                }
                let mut db = 10.0 * (re * re + im * im).log10() - 20.0 * (w.sum() / 2.0).log10();
                if k == 0 || k == n / 2 {
                    db -= 20.0 * 2f64.log10(); // DC/Nyquist correction (no mirror image)
                }
                let got = f64::from(s.column(c)[k]);
                if db > -100.0 {
                    assert!(
                        (got - db).abs() < 1e-3,
                        "{window:?} real c{c} k{k}: {got} vs {db}"
                    );
                }
            }
        }
        // Complex: bin k ↔ frequency (k − N/2)·sr/N.
        let z: Vec<Complex32> = (0..n * 2)
            .map(|_| Complex32::new((rng.next() - 0.5) as f32, (rng.next() - 0.5) as f32))
            .collect();
        let stft = Stft::new(params(n, n, window), SignalKind::Complex).unwrap();
        let s = stft.compute_all(&Samples::from(z.clone()), 1);
        for c in 0..s.cols {
            for k in 0..n {
                let m = k as f64 - (n / 2) as f64;
                let (mut re, mut im) = (0.0, 0.0);
                for i in 0..n {
                    let v = z[c * n + i];
                    let ph = -2.0 * PI * m * i as f64 / n as f64;
                    let (cr, ci) = (ph.cos(), ph.sin());
                    let (a, b) = (f64::from(v.re) * w.coeffs[i], f64::from(v.im) * w.coeffs[i]);
                    re += a * cr - b * ci;
                    im += a * ci + b * cr;
                }
                let db = 10.0 * (re * re + im * im).log10() - 20.0 * w.sum().log10();
                let got = f64::from(s.column(c)[k]);
                if db > -100.0 {
                    assert!(
                        (got - db).abs() < 1e-3,
                        "{window:?} cplx c{c} k{k}: {got} vs {db}"
                    );
                }
            }
        }
    }
}

/// DC and Nyquist bins of a real signal. A constant `A` and `A·(−1)^n` both give |X| = A·Σw,
/// twice the half-amplitude reference of a sine; the STFT corrects these two bins by −6.02 dB
/// so they read 20·log10(A) (convention changed in the M1 review). With the DC halved, the
/// main-lobe leakage into bin 1 of wide windows can tie with bin 0, so the peak is checked
/// to be at bin 0 or 1.
#[test]
fn dc_and_nyquist_bins() {
    let n = 256;
    for window in ALL {
        let stft = Stft::new(params(n, n, window), SignalKind::Real).unwrap();
        let dc: Samples = vec![0.5f32; n * 2].into();
        let s = stft.compute_all(&dc, 1);
        assert!(argmax(s.column(0)) <= 1, "{window:?}");
        // DC / Nyquist of a real signal carry no mirror image and are corrected by −6.02 dB,
        // so an amplitude A reads 20·log10(A) (lead decision, M1 review).
        let expect = 20.0 * 0.5f64.log10();
        assert!(
            (f64::from(s.column(0)[0]) - expect).abs() < 0.01,
            "{window:?} DC {}",
            s.column(0)[0]
        );
        let nyq: Samples = (0..n * 2)
            .map(|i| if i % 2 == 0 { 0.5f32 } else { -0.5 })
            .collect::<Vec<f32>>()
            .into();
        let s = stft.compute_all(&nyq, 1);
        assert!(argmax(s.column(0)) >= n / 2 - 1, "{window:?}");
        assert!(
            (f64::from(s.column(0)[n / 2]) - expect).abs() < 0.01,
            "{window:?} Nyquist {}",
            s.column(0)[n / 2]
        );
        // Complex DC (|x| = 0.5) lands in the centre bin at −6.02 dB.
        let cdc: Samples = vec![Complex32::new(0.5, 0.0); n * 2].into();
        let stft_c = Stft::new(params(n, n, window), SignalKind::Complex).unwrap();
        let s = stft_c.compute_all(&cdc, 1);
        assert_eq!(argmax(s.column(0)), n / 2);
        assert!((f64::from(s.column(0)[n / 2]) - 20.0 * 0.5f64.log10()).abs() < 0.01);
        // Complex −sr/2 lands in bin 0.
        let cn: Samples = (0..n * 2)
            .map(|i| Complex32::new(if i % 2 == 0 { 0.5 } else { -0.5 }, 0.0))
            .collect::<Vec<_>>()
            .into();
        let s = stft_c.compute_all(&cn, 1);
        assert_eq!(argmax(s.column(0)), 0);
    }
}

fn mean_level_db(s: &sa_dsp::Spectrogram, skip_edges: usize) -> f64 {
    let mut acc = 0.0f64;
    let mut cnt = 0usize;
    for c in 0..s.cols {
        for &v in &s.column(c)[skip_edges..s.bins - skip_edges] {
            acc += 10f64.powf(f64::from(v) / 10.0);
            cnt += 1;
        }
    }
    10.0 * (acc / cnt as f64).log10()
}

/// AWGN of known power: mean bin power = 4σ²·ENBW/N (real) or σ²·ENBW/N (complex).
#[test]
fn noise_floor_matches_theory_all_windows() {
    let n = 512;
    for complex in [false, true] {
        let sigma = 0.05;
        let x = sa_gen::white_noise(n * 400, sigma, complex, 11);
        let kind = if complex {
            SignalKind::Complex
        } else {
            SignalKind::Real
        };
        for window in ALL {
            let stft = Stft::new(params(n, n, window), kind).unwrap();
            let s = stft.compute_all(&x, 1);
            let got = mean_level_db(&s, if complex { 0 } else { 1 });
            let k = if complex { 1.0 } else { 4.0 };
            let expect = 10.0 * (k * sigma * sigma * stft.window().enbw_bins / n as f64).log10();
            assert!(
                (got - expect).abs() < 0.2,
                "{kind:?} {window:?}: {got:.3} vs {expect:.3}"
            );
        }
    }
    // add_awgn at a given SNR around a known tone: floor follows the SNR definition
    // (noise power over the full band).
    let sr = 8000.0;
    let x = sa_gen::tone(sr, n * 400, 1234.5, 1.0, 0.0); // power 0.5
    for snr in [0.0, 20.0, 40.0] {
        let y = sa_gen::add_awgn(&x, snr, 5);
        let stft = Stft::new(params(n, n, WindowKind::Hann), SignalKind::Real).unwrap();
        let s = stft.compute_all(&y, 1);
        // Average only bins far from the tone.
        let tone_bin = (1234.5 / sr * n as f64) as usize;
        let mut acc = 0.0;
        let mut cnt = 0;
        for c in 0..s.cols {
            for (k, &v) in s.column(c).iter().enumerate() {
                if k > 0 && k < s.bins - 1 && (k as i64 - tone_bin as i64).abs() > 10 {
                    acc += 10f64.powf(f64::from(v) / 10.0);
                    cnt += 1;
                }
            }
        }
        let got = 10.0 * (acc / cnt as f64).log10();
        let noise_p = 0.5 / 10f64.powf(snr / 10.0);
        let expect = 10.0 * (4.0 * noise_p * 1.5 / n as f64).log10();
        assert!(
            (got - expect).abs() < 0.2,
            "SNR {snr}: floor {got:.3} vs {expect:.3}"
        );
    }
}

/// The same real signal seen as real and as complex (Q = 0): every component is split into ±f
/// halves, so both tone and noise read exactly 6.02 dB lower in the complex view; an analytic
/// signal (complex exponential) of amplitude A reads like a real sine of amplitude A.
#[test]
fn real_and_complex_views_are_consistent() {
    let sr = 8000.0;
    let n = 1024;
    let x = sa_gen::add_awgn(&sa_gen::tone(sr, n * 100, 1500.0, 0.7, 0.3), 30.0, 9);
    let xr = x.as_real().unwrap().to_vec();
    let xc: Samples = xr
        .iter()
        .map(|&v| Complex32::new(v, 0.0))
        .collect::<Vec<_>>()
        .into();
    let p = params(n, n, WindowKind::default());
    let sr_ = Stft::new(p, SignalKind::Real).unwrap().compute_all(&x, 1);
    let sc = Stft::new(p, SignalKind::Complex)
        .unwrap()
        .compute_all(&xc, 1);
    let tb = (1500.0 / sr * n as f64) as usize;
    for c in 0..sr_.cols {
        for k in 1..n / 2 {
            let a = f64::from(sr_.column(c)[k]);
            let pos = f64::from(sc.column(c)[n / 2 + k]);
            let neg = f64::from(sc.column(c)[n / 2 - k]);
            // f32 FFT rounding grows ~90 dB below the tone; allow 0.05 dB there.
            let tol = if a > -80.0 { 0.01 } else { 0.05 };
            assert!((a - 6.0206 - pos).abs() < tol, "c{c} k{k}: {a} vs +{pos}");
            assert!(
                (pos - neg).abs() < tol,
                "c{c} k{k}: Hermitian {pos} vs {neg}"
            );
        }
    }
    assert!((f64::from(sr_.column(3)[tb]) - 20.0 * 0.7f64.log10()).abs() < 0.05);
    // Analytic version of the same tone.
    let a = sa_gen::complex_tone(sr, n * 4, 1500.0, 0.7);
    let sa = Stft::new(p, SignalKind::Complex)
        .unwrap()
        .compute_all(&a, 1);
    assert!((f64::from(sa.column(1)[n / 2 + tb]) - 20.0 * 0.7f64.log10()).abs() < 0.01);
}

/// Two tones 60 dB apart, 12 bins apart, are resolved with the default Kaiser β = 8 (the weak
/// one is a distinct local maximum at its true level), but not with the rectangular window.
#[test]
fn two_tones_60_db_apart_resolved_with_kaiser8() {
    let sr = 8000.0;
    let n = 1024;
    let df = sr / n as f64;
    let (b1, b2) = (200usize, 212usize);
    // Off-bin strong tone (worst case for leakage), weak tone on its bin.
    let x = sa_gen::multitone(
        sr,
        n * 4,
        &[
            (b1 as f64 * df + 0.37 * df, 1.0, 0.0),
            (b2 as f64 * df, 1e-3, 1.0),
        ],
    );
    let stft = Stft::new(params(n, n, WindowKind::default()), SignalKind::Real).unwrap();
    let s = stft.compute_all(&x, 1);
    let col = s.column(2);
    assert!(
        (f64::from(col[b2]) + 60.0).abs() < 0.5,
        "weak tone {} dB",
        col[b2]
    );
    let valley = col[b1 + 3..b2]
        .iter()
        .copied()
        .fold(f32::INFINITY, f32::min);
    eprintln!(
        "Kaiser 8: weak tone {} dB, valley {valley} dB, 6 bins out {} dB",
        col[b2],
        col[b1 + 6]
    );
    assert!(
        col[b2] - valley > 6.0,
        "weak tone {} vs valley {valley}",
        col[b2]
    );
    assert!(col[b2] > col[b2 - 1] && col[b2] > col[b2 + 1]);
    // Far away the strong tone's leakage is below −100 dB (side lobes ≈ −58 dB, decaying).
    assert!(col[b1 + 60] < -90.0, "far leakage {}", col[b1 + 60]);
    // Rectangular window: the weak tone drowns in the strong tone's leakage.
    let stft = Stft::new(params(n, n, WindowKind::Rectangular), SignalKind::Real).unwrap();
    let s = stft.compute_all(&x, 1);
    let col = s.column(2);
    assert!(
        col[b2 - 1] > -45.0,
        "rect leakage expected, got {}",
        col[b2 - 1]
    );
}

/// Column count, time position and centring for hop = N, N/2, N/4 and hop > N: a short burst
/// at a known sample shows up in the column whose window centre is nearest to it.
#[test]
fn burst_lands_in_right_column_for_each_hop() {
    let sr = 8000.0;
    let n = 256;
    let len = 20_000;
    let blen = 32;
    for hop in [n, n / 2, n / 4, 1, 3 * n / 2, 2 * n] {
        let p = params(n, hop, WindowKind::Hann);
        let stft = Stft::new(p, SignalKind::Real).unwrap();
        for centre in [3000usize, 7777, 12_345] {
            let mut v = vec![0.0f32; len];
            let burst = sa_gen::tone(sr, blen, 1000.0, 1.0, 0.0);
            let start = centre - blen / 2;
            v[start..start + blen].copy_from_slice(burst.as_real().unwrap());
            let x: Samples = v.into();
            let s = stft.compute_all(&x, 1);
            assert_eq!(s.cols, p.n_columns(len));
            let c = argmax(&s.peaks);
            if s.peaks[c] == FLOOR_DB {
                // Only possible when hop > N leaves gaps between windows.
                assert!(hop > n, "hop {hop}: burst at {centre} invisible");
                let in_gap = (0..s.cols).all(|c| {
                    let a = p.column_start(c);
                    a + n <= start || a >= start + blen
                });
                assert!(
                    in_gap,
                    "hop {hop}: burst at {centre} invisible but inside a window"
                );
                continue;
            }
            let wc = p.column_start(c) as f64 + n as f64 / 2.0;
            assert!(
                (wc - centre as f64).abs() <= hop.min(n) as f64 / 2.0 + blen as f64 / 2.0,
                "hop {hop}: burst at {centre} in column {c} (window centre {wc})"
            );
            // Every column whose window overlaps the burst sees it; no other column does.
            for k in 0..s.cols {
                let a = p.column_start(k);
                let overlap = a < start + blen && a + n > start;
                if !overlap {
                    assert_eq!(s.peaks[k], FLOOR_DB, "hop {hop} col {k} should be silent");
                }
            }
        }
    }
}

#[test]
fn column_counts_and_partial_columns() {
    let n = 256;
    for len in [1usize, 2, 255, 256, 257, 1000, 4097] {
        for hop in [1usize, 64, 256, 300, 1000] {
            let p = params(n, hop, WindowKind::Hann);
            let x = sa_gen::white_noise(len, 0.1, false, len as u64);
            let s = Stft::new(p, SignalKind::Real).unwrap().compute_all(&x, 1);
            // Brute-force: columns start inside the signal; the last full-coverage column is
            // the first whose window reaches the end.
            let mut expect = 0;
            loop {
                let a = expect * hop;
                if a >= len {
                    break;
                }
                expect += 1;
                if a + n >= len {
                    break;
                }
            }
            assert_eq!(s.cols, expect, "len {len} hop {hop}");
            assert_eq!(s.cols, p.n_columns(len));
            assert_eq!(s.data.len(), s.cols * s.bins);
            assert!(s.data.iter().all(|v| v.is_finite()));
            // Pooled count.
            for pool in [1usize, 2, 3, 7, 1000] {
                let sp = Stft::new(p, SignalKind::Real)
                    .unwrap()
                    .compute_all(&x, pool);
                assert_eq!(sp.cols, expect.div_ceil(pool));
            }
        }
    }
}

#[test]
fn signal_shorter_than_fft() {
    let sr = 8000.0;
    for (len, n) in [(1usize, 16usize), (10, 16), (100, 4096), (5000, 65536)] {
        // Real.
        let x = sa_gen::tone(sr, len, 1000.0, 1.0, 0.5);
        let stft = Stft::new(params(n, n, WindowKind::Rectangular), SignalKind::Real).unwrap();
        let s = stft.compute_all(&x, 1);
        assert_eq!(s.cols, 1);
        assert!(s.data.iter().all(|v| v.is_finite()));
        // Complex: zero-padded rectangular → level 20·log10(len/N) at the tone.
        let z = sa_gen::complex_tone(sr, len, sr / n as f64 * 3.0, 1.0);
        let stft = Stft::new(params(n, n, WindowKind::Rectangular), SignalKind::Complex).unwrap();
        let s = stft.compute_all(&z, 1);
        assert_eq!(s.cols, 1);
        let b = n / 2 + 3;
        let expect = 20.0 * (len as f64 / n as f64).log10();
        if len >= 10 {
            assert_eq!(argmax(s.column(0)), b, "len {len} N {n}");
        }
        assert!(
            (f64::from(s.column(0)[b]) - expect).abs() < 0.05,
            "len {len} N {n}: {} vs {expect}",
            s.column(0)[b]
        );
    }
}

#[test]
fn extreme_sizes_and_rates() {
    // Smallest and largest SizeFFT.
    for n in [16usize, 65536] {
        let sr = 100e6;
        let f = sr / n as f64 * (n as f64 / 8.0).floor();
        let x = sa_gen::tone(sr, n * 2, f, 1.0, 0.0);
        let stft = Stft::new(params(n, n, WindowKind::default()), SignalKind::Real).unwrap();
        let s = stft.compute_all(&x, 1);
        let b = argmax(s.column(0));
        assert!((stft.params().bin_freq(SignalKind::Real, sr, b) - f).abs() < 1e-3);
        assert!(s.column(0)[b].abs() < 0.01, "N {n}: {}", s.column(0)[b]);
    }
    // Invalid sizes are rejected without panicking.
    for n in [0usize, 1, 8, 15, 17, 1000, 1023, 1025, 131_072, usize::MAX] {
        assert!(
            Stft::new(params(n, 1, WindowKind::Hann), SignalKind::Real).is_err(),
            "N {n}"
        );
        assert!(Stft::new(params(n, 1, WindowKind::Hann), SignalKind::Complex).is_err());
    }
    assert!(Stft::new(params(1024, 0, WindowKind::Hann), SignalKind::Real).is_err());
    // Huge hop: one column per hop start inside the signal.
    let p = params(256, usize::MAX / 4, WindowKind::Hann);
    assert_eq!(p.n_columns(10_000), 1);
}

/// Clipped, DC-only and non-finite input: no panic, no NaN in the output.
#[test]
fn pathological_inputs() {
    let n = 256;
    let stft = Stft::new(params(n, n / 2, WindowKind::default()), SignalKind::Real).unwrap();
    // Hard-clipped tone.
    let x: Vec<f32> = sa_gen::tone(8000.0, n * 8, 700.0, 4.0, 0.0)
        .as_real()
        .unwrap()
        .iter()
        .map(|v| v.clamp(-1.0, 1.0))
        .collect();
    let s = stft.compute_all(&x.into(), 1);
    assert!(s.data.iter().all(|v| v.is_finite()));
    // Signal with NaN and ±Inf samples.
    let mut v = vec![0.1f32; n * 4];
    v[10] = f32::NAN;
    v[300] = f32::INFINITY;
    v[700] = f32::NEG_INFINITY;
    let s = stft.compute_all(&v.into(), 1);
    assert!(s.data.iter().all(|v| !v.is_nan()), "NaN in spectrogram");
    assert!(s.peaks.iter().all(|v| !v.is_nan()), "NaN in peaks");
}

#[test]
#[should_panic]
fn kind_mismatch_panics_loudly() {
    // Documented: feeding complex samples to a real engine is a programming error.
    let stft = Stft::new(params(256, 256, WindowKind::Hann), SignalKind::Real).unwrap();
    let z = sa_gen::complex_tone(8000.0, 512, 100.0, 1.0);
    let _ = stft.compute_all(&z, 1);
}

#[test]
fn cancellation_stops_early() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let n = 1024;
    let x = sa_gen::white_noise(n * 2000, 0.1, false, 1);
    let stft = Stft::new(params(n, n, WindowKind::Hann), SignalKind::Real).unwrap();
    let cols = stft.n_columns(x.len());
    let mut out = vec![0.0; cols * stft.n_bins()];
    let mut peaks = vec![0.0; cols];
    let polls = AtomicUsize::new(0);
    let r = stft.compute_pooled(&x, 0, 1, &mut out, &mut peaks, &|| {
        polls.fetch_add(1, Ordering::Relaxed) > 50
    });
    assert_eq!(r, Err(sa_dsp::Cancelled));
    // Stopped well before polling every column.
    assert!(
        polls.load(Ordering::Relaxed) < cols,
        "{} polls",
        polls.load(Ordering::Relaxed)
    );
}
