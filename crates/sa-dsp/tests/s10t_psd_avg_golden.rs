//! Tester's golden / edge-case tests of S-10 (GitHub #45): the sonogram's PSD scale (dB/Hz)
//! and Welch averaging (Avg 1 | 2 | 4 | 8) in the STFT.
//!
//! * PSD floor: white noise of variance σ² reads `10·log10(σ²/fs)` (I/Q) /
//!   `10·log10(2σ²/fs)` (real) within 0.5 dB for SizeFFT 256…8192, **every** WinF, real and
//!   I/Q, fs 8 kHz / 48 kHz / 2 MHz, Avg 1 and 8 (requirement: 256…4096 and any window);
//! * a tone at a known amplitude: the PSD peak is `power / (ENBW·fs/N)` for every window,
//!   real and I/Q, every Avg (the dBFS level does not depend on Avg);
//! * Avg: the floor's mean stays, its speckle (σ of the dB values) falls with K (≈ 5.6 → 2.3
//!   dB at K = 4); a weak tone's margin over floor + 2σ grows with K;
//! * Avg and short bursts: attenuated by at most ≈ 10·log10(K) + a few dB, never gone — in the
//!   middle, in the first and in the last samples, Shear N/8 … N;
//! * tiny records (0, 1, < N/2, < N, N/2 + 1 samples), silence, DC, I/Q with Avg; tiles
//!   (`compute_region` from a later column, max-pooling) equal the whole computation;
//!   cancellation with Avg 8.

use sa_core::{Samples, SignalKind};
use sa_dsp::level::{psd_edge_db, psd_level, psd_offset_db};
use sa_dsp::{FLOOR_DB, Stft, StftParams, Window, WindowKind};

fn params(n: usize, hop: usize, window: WindowKind, avg: usize) -> StftParams {
    StftParams {
        fft_size: n,
        hop,
        window,
        avg,
    }
}

/// The inner bins (no DC / Nyquist of a real signal).
fn inner(kind: SignalKind, bins: usize) -> std::ops::Range<usize> {
    match kind {
        SignalKind::Real => 1..bins - 1,
        SignalKind::Complex => 0..bins,
    }
}

/// Mean (linear power) of the inner bins of all columns, in dB (dBFS).
fn mean_db(s: &sa_dsp::Spectrogram, kind: SignalKind) -> f64 {
    let r = inner(kind, s.bins);
    let mut acc = 0.0f64;
    let mut n = 0usize;
    for c in 0..s.cols {
        for &v in &s.column(c)[r.clone()] {
            acc += 10f64.powf(f64::from(v) / 10.0);
            n += 1;
        }
    }
    10.0 * (acc / n as f64).log10()
}

fn enbw_bins(w: WindowKind, n: usize) -> f64 {
    let win = Window::new_symmetric(w, n);
    let sum_sq: f64 = win.coeffs.iter().map(|c| c * c).sum();
    n as f64 * sum_sq / (win.sum() * win.sum())
}

/// PSD floor: every window, SizeFFT 256…8192, real and I/Q, three sample rates, Avg 1 and 8.
#[test]
fn psd_floor_is_absolute_for_every_window_size_kind_and_rate() {
    let sigma = 0.03f64;
    let len = 1 << 17;
    let mut worst: f64 = 0.0;
    let mut report = Vec::new();
    for complex in [false, true] {
        let x = sa_gen::white_noise(len, sigma, complex, 11 + complex as u64);
        let kind = x.kind();
        for n in [256usize, 512, 1024, 2048, 4096, 8192] {
            for w in WindowKind::ALL {
                // Avg 8 on a subset (it costs 8 FFTs per column).
                let avgs: &[usize] = if n == 1024 || n == 8192 {
                    &[1, 8]
                } else {
                    &[1]
                };
                for &avg in avgs {
                    let p = params(n, n, w, avg);
                    let s = Stft::new(p, kind).unwrap().compute_all(&x, 1);
                    let db = mean_db(&s, kind);
                    for sr in [8000.0, 48_000.0, 2.0e6] {
                        let got = db + psd_offset_db(&p, kind, sr);
                        let want = match kind {
                            SignalKind::Real => 10.0 * (2.0 * sigma * sigma / sr).log10(),
                            SignalKind::Complex => 10.0 * (sigma * sigma / sr).log10(),
                        };
                        let err = got - want;
                        worst = worst.max(err.abs());
                        if err.abs() >= 0.5 {
                            report.push(format!(
                                "{kind:?} N {n} {} Avg {avg} fs {sr}: {got:.3} vs {want:.3} dB/Hz",
                                w.name()
                            ));
                        }
                    }
                }
            }
        }
    }
    println!("PSD floor: worst error {worst:.3} dB");
    assert!(report.is_empty(), "{}", report.join("\n"));
}

/// Tone at a known amplitude on a bin centre: the PSD peak is its power over the window's
/// noise bandwidth ENBW·fs/N (Hz), real and I/Q, every window, every Avg.
#[test]
fn tone_psd_peak_is_power_over_enbw_for_every_window() {
    let mut bad = Vec::new();
    let mut worst: f64 = 0.0;
    for (n, sr) in [(1024usize, 48_000.0), (4096, 2.0e6), (256, 8000.0)] {
        let k_off = n / 8 + 3;
        for complex in [false, true] {
            let amp = 0.2f64;
            let (x, kind, bin, power) = if complex {
                // Complex bin k is (k − N/2)·sr/N.
                let f = k_off as f64 * sr / n as f64;
                (
                    sa_gen::complex_tone(sr, n * 10, f, amp),
                    SignalKind::Complex,
                    n / 2 + k_off,
                    amp * amp,
                )
            } else {
                let f = k_off as f64 * sr / n as f64;
                (
                    sa_gen::tone(sr, n * 10, f, amp, 0.3),
                    SignalKind::Real,
                    k_off,
                    amp * amp / 2.0,
                )
            };
            for w in WindowKind::ALL {
                let want = 10.0 * (power / (enbw_bins(w, n) * sr / n as f64)).log10();
                for avg in [1usize, 2, 4, 8] {
                    let p = params(n, n / 2, w, avg);
                    let s = Stft::new(p, kind).unwrap().compute_all(&x, 1);
                    let off = psd_offset_db(&p, kind, sr) as f32;
                    // A column well inside the record.
                    let c = s.cols / 2;
                    let col = s.column(c);
                    let got = f64::from(psd_level(col[bin], off));
                    // The peak is on the tone's bin.
                    let pk = col
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .unwrap()
                        .0;
                    let err = got - want;
                    worst = worst.max(err.abs());
                    if err.abs() > 0.02 || pk != bin {
                        bad.push(format!(
                            "{kind:?} N {n} fs {sr} {} Avg {avg}: {got:.3} vs {want:.3} dB/Hz \
                             (peak bin {pk}, want {bin})",
                            w.name()
                        ));
                    }
                }
            }
        }
    }
    println!("tone PSD: worst error {worst:.4} dB");
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn std_dev(v: &[f64]) -> f64 {
    let m = v.iter().sum::<f64>() / v.len() as f64;
    (v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / v.len() as f64).sqrt()
}

/// Avg: the noise floor keeps its mean, its speckle falls by about √K, and a weak steady tone
/// stands out more and more (margin over the floor's median + 2σ).
#[test]
fn avg_lowers_the_speckle_and_lifts_a_weak_tone() {
    let sr = 8000.0;
    let n = 1024;
    let len = 8000 * 30;
    let k_tone = 200usize; // 1562.5 Hz, on a bin centre
    let f = k_tone as f64 * sr / n as f64;
    // Weak tone: −22 dB under the full-band noise power (as REPORT.md's weak scene).
    let sigma = 0.1f64;
    let amp = (2.0 * sigma * sigma * 10f64.powf(-22.0 / 10.0)).sqrt();
    let tone = sa_gen::tone(sr, len, f, amp, 0.0);
    let noise = sa_gen::white_noise(len, sigma, false, 21);
    let x: Samples = match (tone, noise) {
        (Samples::Real(a), Samples::Real(b)) => a
            .iter()
            .zip(b.iter())
            .map(|(a, b)| a + b)
            .collect::<Vec<f32>>()
            .into(),
        _ => unreachable!(),
    };
    let mut rows = Vec::new();
    for avg in [1usize, 2, 4, 8] {
        let p = params(n, n / 4, WindowKind::default(), avg);
        let s = Stft::new(p, SignalKind::Real).unwrap().compute_all(&x, 1);
        let off = psd_offset_db(&p, SignalKind::Real, sr) as f32;
        // Floor: bins 300..500 (2.3…3.9 kHz), columns away from the record's ends.
        let cols = 8..s.cols - 8;
        let mut floor: Vec<f64> = Vec::new();
        let mut lin = 0.0f64;
        for c in cols.clone() {
            for &v in &s.column(c)[300..500] {
                let d = f64::from(psd_level(v, off));
                floor.push(d);
                lin += 10f64.powf(d / 10.0);
            }
        }
        let floor_mean = 10.0 * (lin / floor.len() as f64).log10();
        let sd = std_dev(&floor);
        let med = median(&mut floor);
        let mut tone_px: Vec<f64> = cols
            .clone()
            .map(|c| f64::from(psd_level(s.column(c)[k_tone], off)))
            .collect();
        let tone_med = median(&mut tone_px);
        let margin = tone_med - (med + 2.0 * sd);
        rows.push((avg, floor_mean, sd, margin));
        println!(
            "Avg {avg}: floor mean {floor_mean:.2} dB/Hz, σ {sd:.2} dB, tone margin {margin:+.2} dB"
        );
    }
    let want_floor = 10.0 * (2.0 * sigma * sigma / sr).log10();
    for &(avg, mean, _, _) in &rows {
        assert!(
            (mean - want_floor).abs() < 0.3,
            "Avg {avg}: floor mean {mean:.2} vs {want_floor:.2}"
        );
    }
    // The speckle falls monotonically; Avg 1 ≈ 5.6 dB, Avg 4 ≈ 2.3 dB, Avg 8 ≈ 1.6 dB.
    for w in rows.windows(2) {
        assert!(w[1].2 < w[0].2, "σ not falling: {rows:?}");
        assert!(w[1].3 > w[0].3, "tone margin not rising: {rows:?}");
    }
    assert!((5.0..6.2).contains(&rows[0].2), "Avg 1 σ {}", rows[0].2);
    assert!((1.9..2.8).contains(&rows[2].2), "Avg 4 σ {}", rows[2].2);
    assert!((1.2..2.0).contains(&rows[3].2), "Avg 8 σ {}", rows[3].2);
    // The weak tone is under floor + 2σ at Avg 1 and above it at Avg 8.
    assert!(rows[0].3 < 0.0 && rows[3].3 > 0.0, "{rows:?}");
}

/// A tone burst of `blen` samples starting at `at` in digital silence (len samples).
fn burst(sr: f64, len: usize, at: usize, blen: usize, f: f64, complex: bool) -> Samples {
    let t = if complex {
        sa_gen::complex_tone(sr, len, f, 0.5)
    } else {
        sa_gen::tone(sr, len, f, 0.5, 0.0)
    };
    let on = |i: usize| i >= at && i < at + blen;
    match t {
        Samples::Real(v) => v
            .iter()
            .enumerate()
            .map(|(i, &s)| if on(i) { s } else { 0.0 })
            .collect::<Vec<f32>>()
            .into(),
        Samples::Complex(v) => Samples::Complex(
            v.iter()
                .enumerate()
                .map(|(i, &s)| if on(i) { s } else { Default::default() })
                .collect::<Vec<_>>()
                .into(),
        ),
    }
}

/// Peak (over all columns) of `bin`.
fn peak_of(s: &sa_dsp::Spectrogram, bin: usize) -> f32 {
    (0..s.cols)
        .map(|c| s.column(c)[bin])
        .fold(f32::NEG_INFINITY, f32::max)
}

/// Short bursts with Avg: attenuated (the burst is in a few of the K blocks) by at most about
/// 10·log10(K) + 4 dB against the plain STFT of the same burst in the middle of a record, never
/// gone — also when the burst is in the first or the last samples, Shear N/8 … N, real and
/// I/Q.
#[test]
fn short_bursts_are_attenuated_but_never_vanish_even_at_the_edges() {
    let sr = 8000.0;
    let n = 512;
    let len = 8 * n + 77;
    let k = 64usize;
    let f = k as f64 * sr / n as f64;
    let mut bad = Vec::new();
    for complex in [false, true] {
        let bin = if complex { n / 2 + k } else { k };
        let kind = if complex {
            SignalKind::Complex
        } else {
            SignalKind::Real
        };
        for blen in [n / 8, n / 4, n / 2] {
            // Reference: the plain STFT with Shear N/8 of the burst in the middle.
            let mid = burst(sr, len, len / 2, blen, f, complex);
            let reference = peak_of(
                &Stft::new(params(n, n / 8, WindowKind::Hann, 1), kind)
                    .unwrap()
                    .compute_all(&mid, 1),
                bin,
            );
            for (place, at) in [("start", 0usize), ("middle", len / 2), ("end", len - blen)] {
                let x = burst(sr, len, at, blen, f, complex);
                for hop in [n / 8, n / 4, n / 2, n] {
                    for avg in [2usize, 4, 8] {
                        let s = Stft::new(params(n, hop, WindowKind::Hann, avg), kind)
                            .unwrap()
                            .compute_all(&x, 1);
                        let got = peak_of(&s, bin);
                        let loss = reference - got;
                        // Hop N may miss the plain column's best position: 6 dB more.
                        let allowed = 10.0 * (avg as f32).log10()
                            + 4.0
                            + if hop >= n / 2 { 6.0 } else { 0.0 };
                        if !(got > -60.0 && loss <= allowed && loss > -1.0) {
                            bad.push(format!(
                                "{kind:?} burst {blen} at {place}, Shear {hop}, Avg {avg}: \
                                 peak {got:.1} dBFS vs plain {reference:.1} (loss {loss:.1} dB, \
                                 allowed {allowed:.1})"
                            ));
                        }
                    }
                }
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// A burst in the very first / last N/8 samples: with Avg it is never weaker than with the
/// plain STFT minus 10·log10(K) + 4 dB (the zero-padded edge blocks count, so no sample is
/// lost at the ends of the record).
#[test]
fn edge_bursts_compared_with_the_plain_column() {
    let sr = 8000.0;
    let n = 1024;
    let k = 100usize;
    let f = k as f64 * sr / n as f64;
    let mut bad = Vec::new();
    for len in [3 * n, 5 * n + 333] {
        for (place, at) in [("first", 0usize), ("last", len - n / 8)] {
            let x = burst(sr, len, at, n / 8, f, false);
            for hop in [n / 8, n / 2, n] {
                let plain = peak_of(
                    &Stft::new(params(n, hop, WindowKind::Hann, 1), SignalKind::Real)
                        .unwrap()
                        .compute_all(&x, 1),
                    k,
                );
                for avg in [2usize, 4, 8] {
                    let got = peak_of(
                        &Stft::new(params(n, hop, WindowKind::Hann, avg), SignalKind::Real)
                            .unwrap()
                            .compute_all(&x, 1),
                        k,
                    );
                    println!(
                        "len {len} {place} N/8, Shear {hop}, Avg {avg}: {got:.1} vs plain {plain:.1}"
                    );
                    if got <= -60.0 || got < plain - 10.0 * (avg as f32).log10() - 4.0 {
                        bad.push(format!(
                            "len {len} burst in the {place} N/8, Shear {hop}, Avg {avg}: \
                             {got:.1} dBFS vs plain {plain:.1}"
                        ));
                    }
                }
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// Tiny records with every Avg: as many columns as the plain STFT, finite values, the tone on
/// its bin; an empty record gives nothing; a single sample does not panic.
#[test]
fn tiny_records_with_avg() {
    let sr = 8000.0;
    let n = 1024;
    for complex in [false, true] {
        let kind = if complex {
            SignalKind::Complex
        } else {
            SignalKind::Real
        };
        for len in [
            0usize,
            1,
            2,
            100,
            n / 2 - 1,
            n / 2,
            n / 2 + 1,
            n - 1,
            n,
            n + 1,
        ] {
            let x = if complex {
                sa_gen::complex_tone(sr, len, 1000.0, 0.5)
            } else {
                sa_gen::tone(sr, len, 1000.0, 0.5, 0.0)
            };
            let plain = Stft::new(params(n, n / 4, WindowKind::Hann, 1), kind)
                .unwrap()
                .compute_all(&x, 1);
            for avg in [1usize, 2, 4, 8] {
                let p = params(n, n / 4, WindowKind::Hann, avg);
                let st = Stft::new(p, kind).unwrap();
                assert_eq!(st.n_columns(len), plain.cols, "len {len} Avg {avg}");
                let s = st.compute_all(&x, 1);
                assert_eq!(s.cols, plain.cols);
                assert!(
                    s.data.iter().all(|v| v.is_finite() && *v >= FLOOR_DB),
                    "{kind:?} len {len} Avg {avg}: non-finite values"
                );
                if len >= 100 {
                    let bin = p.freq_to_bin(kind, sr, 1000.0).round() as usize;
                    let pk = s
                        .column(0)
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .unwrap()
                        .0;
                    assert!(
                        pk.abs_diff(bin) <= 2,
                        "{kind:?} len {len} Avg {avg}: peak bin {pk} vs {bin}"
                    );
                    // Never lower than the plain column minus 10·log10(K) + 4 dB.
                    let a = s.column(0)[bin];
                    let b = plain.column(0)[bin];
                    assert!(
                        a > b - 10.0 * (avg as f32).log10() - 4.0,
                        "{kind:?} len {len} Avg {avg}: {a} vs plain {b}"
                    );
                }
            }
        }
    }
}

/// Silence stays digital silence; a DC offset of amplitude A reads 20·log10(A) dBFS on bin 0
/// with Avg too (the mirror correction after the averaging), and its PSD with the edge
/// correction is A²(Σw)²/(fs·Σw²).
#[test]
fn silence_and_dc_with_avg() {
    let n = 256;
    let sr = 1000.0;
    let silent: Samples = vec![0.0f32; n * 6].into();
    let silent_iq = Samples::Complex(vec![Default::default(); n * 6].into());
    for avg in [2usize, 4, 8] {
        for x in [&silent, &silent_iq] {
            let s = Stft::new(params(n, n / 2, WindowKind::Hann, avg), x.kind())
                .unwrap()
                .compute_all(x, 1);
            assert!(s.data.iter().all(|&v| v == FLOOR_DB), "Avg {avg}");
            assert!(s.peaks.iter().all(|&v| v == FLOOR_DB), "Avg {avg}");
        }
        let a = 0.25f64;
        let dc: Samples = vec![a as f32; n * 8].into();
        for w in WindowKind::ALL {
            let p = params(n, n / 2, w, avg);
            let s = Stft::new(p, SignalKind::Real).unwrap().compute_all(&dc, 1);
            let c = s.cols / 2;
            let v = s.column(c)[0];
            assert!(
                (f64::from(v) - 20.0 * a.log10()).abs() < 0.01,
                "{} Avg {avg}: DC {v} dBFS",
                w.name()
            );
            let win = Window::new_symmetric(w, n);
            let sum_sq: f64 = win.coeffs.iter().map(|c| c * c).sum();
            let want = 10.0 * (a * a * win.sum() * win.sum() / (sr * sum_sq)).log10();
            let got = psd_level(v, psd_offset_db(&p, SignalKind::Real, sr) as f32)
                + psd_edge_db(&p, SignalKind::Real, 0);
            assert!(
                (f64::from(got) - want).abs() < 0.01,
                "{} Avg {avg}: DC PSD {got} vs {want}",
                w.name()
            );
        }
    }
}

/// A full-scale real tone at Nyquist (alternating ±A): bin N/2 reads 20·log10(A) with Avg.
#[test]
fn nyquist_tone_with_avg() {
    let n = 128;
    let a = 0.5f32;
    let x: Samples = (0..n * 8)
        .map(|i| if i % 2 == 0 { a } else { -a })
        .collect::<Vec<f32>>()
        .into();
    for avg in [1usize, 2, 4, 8] {
        let s = Stft::new(params(n, n / 2, WindowKind::Hann, avg), SignalKind::Real)
            .unwrap()
            .compute_all(&x, 1);
        let v = s.column(s.cols / 2)[n / 2];
        assert!(
            (v - 20.0 * a.log10()).abs() < 0.01,
            "Avg {avg}: Nyquist {v} dBFS"
        );
    }
}

/// Tiles: a region from a later column (as the tile worker computes it) equals the same
/// columns of the whole computation, bit for bit, with Avg (the blocks read samples before the
/// tile's first column); max-pooling equals the maximum of the plain columns.
#[test]
fn regions_and_pooling_match_the_whole_computation_with_avg() {
    let x = sa_gen::add_awgn(&sa_gen::tone(8000.0, 40_000, 1234.0, 0.3, 0.0), 0.0, 5);
    let xi = sa_gen::add_awgn(&sa_gen::complex_tone(8000.0, 40_000, -900.0, 0.3), 0.0, 6);
    for x in [&x, &xi] {
        for avg in [2usize, 4, 8] {
            let st = Stft::new(params(512, 96, WindowKind::Hann, avg), x.kind()).unwrap();
            let all = st.compute_all(x, 1);
            let bins = st.n_bins();
            for first in [0usize, 1, 7, 100, all.cols - 3] {
                let n_out = 5usize;
                let mut out = vec![0.0f32; n_out * bins];
                let mut peaks = vec![0.0f32; n_out];
                st.compute_pooled(x, first, 1, &mut out, &mut peaks, &|| false)
                    .unwrap();
                for j in 0..n_out {
                    let c = first + j;
                    if c < all.cols {
                        assert_eq!(
                            &out[j * bins..(j + 1) * bins],
                            all.column(c),
                            "Avg {avg} column {c}"
                        );
                        assert_eq!(peaks[j], all.peaks[c]);
                    } else {
                        assert!(out[j * bins..(j + 1) * bins].iter().all(|&v| v == FLOOR_DB));
                    }
                }
            }
            // Pooling by 4.
            let pooled = st.compute_all(x, 4);
            for j in 0..pooled.cols {
                for b in 0..bins {
                    let want = (j * 4..(j * 4 + 4).min(all.cols))
                        .map(|c| all.column(c)[b])
                        .fold(f32::NEG_INFINITY, f32::max);
                    assert_eq!(pooled.column(j)[b], want, "Avg {avg} pooled {j} bin {b}");
                }
            }
            // A band region (frequency pooling) is a slice of the full pooled bins.
            let bp = 4usize;
            let pb = st.pooled_bins(bp);
            let range = pb / 4..pb / 2;
            let mut out = vec![0.0f32; 3 * range.len()];
            let mut peaks = vec![0.0f32; 3];
            st.compute_region(x, 10, 1, bp, range.clone(), &mut out, &mut peaks, &|| false)
                .unwrap();
            for j in 0..3 {
                for (i, pbin) in range.clone().enumerate() {
                    let want = (pbin * bp..((pbin + 1) * bp).min(bins))
                        .map(|b| all.column(10 + j)[b])
                        .fold(f32::NEG_INFINITY, f32::max);
                    assert_eq!(out[j * range.len() + i], want);
                }
                assert_eq!(peaks[j], all.peaks[10 + j]);
            }
        }
    }
}

/// Cancellation with Avg 8 (K FFTs per column): a cancelled job returns `Cancelled`, also when
/// it is cancelled while pooling many columns.
#[test]
fn cancellation_with_avg() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let x = sa_gen::white_noise(200_000, 0.1, false, 1);
    let st = Stft::new(params(1024, 16, WindowKind::Hann, 8), SignalKind::Real).unwrap();
    let bins = st.n_bins();
    let mut out = vec![0.0f32; bins];
    let mut peaks = vec![0.0f32; 1];
    // Cancelled from the start.
    assert!(
        st.compute_pooled(&x, 0, 1, &mut out, &mut peaks, &|| true)
            .is_err()
    );
    // Cancelled during one heavily pooled column (the check runs every 64/K columns).
    let calls = AtomicUsize::new(0);
    let cancel = || calls.fetch_add(1, Ordering::Relaxed) >= 2;
    let r = st.compute_pooled(&x, 0, 4096, &mut out, &mut peaks, &cancel);
    assert!(r.is_err(), "not cancelled inside a pooled column");
    assert!(calls.load(Ordering::Relaxed) <= 4);
}

/// Deterministic random sweep (property style): a steady bin-centred tone reads the same dBFS
/// level with every Avg (within 0.02 dB) for random SizeFFT, Shear, window, bin and kind.
#[test]
fn steady_tone_level_is_independent_of_avg_random_sweep() {
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let sr = 48_000.0;
    for _ in 0..40 {
        let n = 1usize << (6 + next() % 7); // 64 … 4096
        let hop = (n >> (next() % 4)).max(1);
        let w = WindowKind::ALL[(next() % 8) as usize];
        let complex = next() % 2 == 0;
        let k = 2 + (next() as usize % (n / 2 - 4));
        let f = k as f64 * sr / n as f64;
        let (x, bin, kind) = if complex {
            (
                sa_gen::complex_tone(sr, n * 9, f, 0.3),
                n / 2 + k,
                SignalKind::Complex,
            )
        } else {
            (sa_gen::tone(sr, n * 9, f, 0.3, 0.1), k, SignalKind::Real)
        };
        let lvl = |avg| {
            let s = Stft::new(params(n, hop, w, avg), kind)
                .unwrap()
                .compute_all(&x, 1);
            // The column at the record's centre (all K blocks inside the record).
            let c = (n * 9 / 2) / hop;
            s.column(c.min(s.cols - 1))[bin]
        };
        let base = lvl(1);
        assert!(
            (f64::from(base) - 20.0 * 0.3f64.log10()).abs() < 0.03,
            "N {n} {} {kind:?} bin {k}: {base}",
            w.name()
        );
        for avg in [2usize, 4, 8] {
            let v = lvl(avg);
            assert!(
                (v - base).abs() < 0.02,
                "N {n} Shear {hop} {} {kind:?} bin {k} Avg {avg}: {v} vs {base}",
                w.name()
            );
        }
    }
}
