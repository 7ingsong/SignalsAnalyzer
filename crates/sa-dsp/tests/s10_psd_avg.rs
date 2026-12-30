//! S-10 (GitHub #45): the PSD scale (dB/Hz) and Welch averaging (Avg) of the sonogram STFT.
//!
//! * White noise of known variance reads `σ²/fs` (I/Q) / `2σ²/fs` (real, one-sided) within
//!   0.5 dB for SizeFFT 256 / 1024 / 4096 and Kaiser / Hann / rectangular windows, with and
//!   without Avg: the floor does not move with SizeFFT or WinF.
//! * A bin-centred tone: the dBFS level (and so SA's level) is the same for every Avg; on the
//!   PSD scale it reads its power over the window's noise bandwidth in Hz.

use sa_core::{Samples, SignalKind};
use sa_dsp::level::{psd_edge_db, psd_level, psd_offset_db};
use sa_dsp::{Stft, StftParams, WindowKind};

fn params(n: usize, window: WindowKind, avg: usize) -> StftParams {
    StftParams {
        fft_size: n,
        hop: n,
        window,
        avg,
    }
}

const WINDOWS: [WindowKind; 3] = [
    WindowKind::Kaiser { beta: 8.0 },
    WindowKind::Hann,
    WindowKind::Rectangular,
];

/// Mean PSD (dB/Hz, mean in linear power) over the inner bins of all columns.
fn mean_psd(x: &Samples, p: StftParams, sr: f64) -> f64 {
    let kind = x.kind();
    let stft = Stft::new(p, kind).unwrap();
    let s = stft.compute_all(x, 1);
    let off = psd_offset_db(&p, kind, sr) as f32;
    let (lo, hi) = match kind {
        SignalKind::Real => (1, s.bins - 1),
        SignalKind::Complex => (0, s.bins),
    };
    let mut acc = 0.0f64;
    let mut n = 0usize;
    for c in 0..s.cols {
        for &v in &s.column(c)[lo..hi] {
            acc += 10f64.powf(f64::from(psd_level(v, off)) / 10.0);
            n += 1;
        }
    }
    10.0 * (acc / n as f64).log10()
}

#[test]
fn white_noise_floor_is_sigma2_over_fs_for_every_size_and_window() {
    let sr = 8000.0;
    let sigma = 0.05;
    let real = sa_gen::white_noise(1 << 18, sigma, false, 3);
    let iq = sa_gen::white_noise(1 << 18, sigma, true, 4);
    let want_real = 10.0 * (2.0 * sigma * sigma / sr).log10();
    let want_iq = 10.0 * (sigma * sigma / sr).log10();
    for n in [256usize, 1024, 4096] {
        for w in WINDOWS {
            for avg in [1usize, 4] {
                let got = mean_psd(&real, params(n, w, avg), sr);
                assert!(
                    (got - want_real).abs() < 0.5,
                    "real N {n} {w:?} Avg {avg}: {got:.2} vs {want_real:.2} dB/Hz"
                );
                let got = mean_psd(&iq, params(n, w, avg), sr);
                assert!(
                    (got - want_iq).abs() < 0.5,
                    "I/Q N {n} {w:?} Avg {avg}: {got:.2} vs {want_iq:.2} dB/Hz"
                );
            }
        }
    }
}

#[test]
fn the_offset_follows_the_sample_rate_and_not_the_level() {
    let p = params(1024, WindowKind::Hann, 1);
    let a = psd_offset_db(&p, SignalKind::Real, 8000.0);
    let b = psd_offset_db(&p, SignalKind::Real, 80000.0);
    assert!((a - b - 10.0).abs() < 1e-9);
    // Avg does not change it.
    assert_eq!(
        a,
        psd_offset_db(&params(1024, WindowKind::Hann, 8), SignalKind::Real, 8000.0)
    );
    // The DC / Nyquist correction only on a real signal's edge bins.
    assert!((psd_edge_db(&p, SignalKind::Real, 0) - 3.0103).abs() < 1e-4);
    assert!((psd_edge_db(&p, SignalKind::Real, 512) - 3.0103).abs() < 1e-4);
    assert_eq!(psd_edge_db(&p, SignalKind::Real, 1), 0.0);
    assert_eq!(psd_edge_db(&p, SignalKind::Complex, 0), 0.0);
    // Silence stays silence.
    assert_eq!(psd_level(sa_dsp::FLOOR_DB, a as f32), sa_dsp::FLOOR_DB);
}

#[test]
fn dc_reads_its_one_sided_density() {
    // A DC of amplitude A: |X_0| = A·Σw, one-sided PSD (not doubled) = A²(Σw)²/(fs·Σw²).
    let sr = 1000.0;
    let n = 256;
    let a = 0.5f64;
    let x: Samples = vec![a as f32; n * 4].into();
    for w in WINDOWS {
        let p = params(n, w, 1);
        let s = Stft::new(p, SignalKind::Real).unwrap().compute_all(&x, 1);
        let win = sa_dsp::Window::new_symmetric(w, n);
        let sum_sq: f64 = win.coeffs.iter().map(|c| c * c).sum();
        let want = 10.0 * (a * a * win.sum() * win.sum() / (sr * sum_sq)).log10();
        let off = psd_offset_db(&p, SignalKind::Real, sr) as f32;
        let got = psd_level(s.column(1)[0], off) + psd_edge_db(&p, SignalKind::Real, 0);
        assert!(
            (f64::from(got) - want).abs() < 0.01,
            "{w:?}: {got} vs {want}"
        );
    }
}

#[test]
fn tone_levels_across_scales_and_avg() {
    let sr = 8000.0;
    for n in [256usize, 1024, 4096] {
        for w in WINDOWS {
            let k = n / 8;
            let f = k as f64 * sr / n as f64;
            let amp = 0.25f64;
            let x = sa_gen::tone(sr, n * 12, f, amp, 0.4);
            let plain = Stft::new(params(n, w, 1), SignalKind::Real)
                .unwrap()
                .compute_all(&x, 1);
            let lvl = plain.column(5)[k];
            // dBFS (and hence SA's scale): 20·log10(A).
            assert!((f64::from(lvl) - 20.0 * amp.log10()).abs() < 0.01, "{w:?}");
            for avg in [2usize, 4, 8] {
                let s = Stft::new(params(n, w, avg), SignalKind::Real)
                    .unwrap()
                    .compute_all(&x, 1);
                assert!(
                    (s.column(5)[k] - lvl).abs() < 0.01,
                    "N {n} {w:?} Avg {avg}: {} vs {lvl}",
                    s.column(5)[k]
                );
            }
            // PSD: the tone's power A²/2 over the noise bandwidth ENBW·fs/N (Hz).
            let p = params(n, w, 1);
            let win = sa_dsp::Window::new_symmetric(w, n);
            let sum_sq: f64 = win.coeffs.iter().map(|c| c * c).sum();
            let enbw = n as f64 * sum_sq / (win.sum() * win.sum());
            let want = 10.0 * (amp * amp / 2.0 / (enbw * sr / n as f64)).log10();
            let got = psd_level(lvl, psd_offset_db(&p, SignalKind::Real, sr) as f32);
            assert!(
                (f64::from(got) - want).abs() < 0.01,
                "N {n} {w:?}: {got} vs {want}"
            );
        }
    }
}
