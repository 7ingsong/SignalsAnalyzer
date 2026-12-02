//! Tester M3: averaged spectrum (SP-1, SP-2) calibration and peak list.

use sa_core::{Complex32, Samples};
use sa_dsp::spectrum::{Averaging, PowerSpectrum, WelchParams, welch};
use sa_dsp::{WindowKind, no_progress};

fn wp(fft: usize, zp: usize, window: WindowKind, avg: Averaging) -> WelchParams {
    WelchParams {
        fft_size: fft,
        zero_pad: zp,
        window,
        overlap: 0.5,
        averaging: avg,
    }
}

const WINDOWS: [WindowKind; 7] = [
    WindowKind::Rectangular,
    WindowKind::Hann,
    WindowKind::Hamming,
    WindowKind::Blackman,
    WindowKind::BlackmanHarris,
    WindowKind::FlatTop,
    WindowKind::Kaiser { beta: 8.0 },
];

fn spec(x: &Samples, sr: f64, p: &WelchParams) -> PowerSpectrum {
    welch(x, (0, x.len()), sr, p, &no_progress).unwrap()
}

#[test]
fn sp1_tone_level_every_window_real_and_complex() {
    let sr = 8192.0;
    let fft = 4096;
    // Bin centre: k·sr/fft = 1000 Hz for k = 500.
    let f = 500.0 * sr / fft as f64;
    for w in WINDOWS {
        let x = sa_gen::tone(sr, 65_536, f, 0.5, 0.2);
        let s = spec(&x, sr, &wp(fft, 1, w, Averaging::Mean));
        let l = f64::from(s.level_at(f).unwrap());
        let want = 20.0 * 0.5f64.log10();
        println!("{w:?} real tone 0.5: {l:.4} dB (want {want:.4})");
        assert!((l - want).abs() < 0.02, "{w:?}: {l}");
        let c = sa_gen::complex_tone(sr, 65_536, -f, 0.5);
        let s = spec(&c, sr, &wp(fft, 1, w, Averaging::Mean));
        let l = f64::from(s.level_at(-f).unwrap());
        assert!((l - want).abs() < 0.02, "{w:?} complex: {l}");
    }
}

#[test]
fn sp1_noise_density_real_and_complex() {
    let sr = 8000.0;
    let rms = 0.1;
    for complex in [false, true] {
        for w in [
            WindowKind::Hann,
            WindowKind::BlackmanHarris,
            WindowKind::FlatTop,
        ] {
            let x = sa_gen::white_noise(400_000, rms, complex, 3);
            let s = spec(&x, sr, &wp(2048, 1, w, Averaging::Mean));
            // Mean level in linear power over the inner bins.
            let n = s.db.len();
            let mean_lin: f64 = s.db[n / 8..n - n / 8]
                .iter()
                .map(|&d| 10f64.powf(f64::from(d) / 10.0))
                .sum::<f64>()
                / (n - n / 4) as f64;
            let dens = s.density_db(10.0 * mean_lin.log10());
            let want = if complex {
                10.0 * (rms * rms / sr).log10()
            } else {
                10.0 * (rms * rms / (sr / 2.0)).log10()
            };
            println!("noise complex={complex} {w:?}: density {dens:.3} dB/Hz (want {want:.3})");
            assert!(
                (dens - want).abs() < 0.2,
                "{complex} {w:?}: {dens} vs {want}"
            );
        }
    }
}

#[test]
fn sp1_dc_and_nyquist_convention() {
    let sr = 8000.0;
    // DC offset c reads 20·log10 c; a Nyquist tone (±a alternating) reads 20·log10 a — the same
    // convention as the STFT (−6.02 dB correction on bins 0 and N/2).
    let dc: Samples = vec![0.25f32; 32_768].into();
    let s = spec(
        &dc,
        sr,
        &wp(4096, 1, WindowKind::BlackmanHarris, Averaging::Mean),
    );
    let dc_db = s.db[0];
    println!("DC 0.25: {dc_db:.4} dB");
    assert!((f64::from(s.db[0]) - 20.0 * 0.25f64.log10()).abs() < 0.02);
    let ny: Samples = (0..32_768)
        .map(|i| if i % 2 == 0 { 0.25f32 } else { -0.25 })
        .collect::<Vec<f32>>()
        .into();
    let s = spec(
        &ny,
        sr,
        &wp(4096, 1, WindowKind::BlackmanHarris, Averaging::Mean),
    );
    let last = *s.db.last().unwrap();
    println!(
        "Nyquist 0.25: {last:.4} dB at {} Hz",
        s.freq(s.db.len() - 1)
    );
    assert_eq!(s.freq(s.db.len() - 1), 4000.0);
    assert!((f64::from(last) - 20.0 * 0.25f64.log10()).abs() < 0.02);
    // STFT says the same for DC.
    let st = sa_dsp::stft::StftParams {
        fft_size: 4096,
        hop: 4096,
        window: WindowKind::BlackmanHarris,
        hres: false,
    };
    let sg = sa_dsp::stft::Stft::new(st, sa_core::SignalKind::Real)
        .unwrap()
        .compute_all(&dc, 1);
    println!("STFT DC 0.25: {:.4} dB", sg.data[sg.bins]);
    assert!((sg.data[sg.bins] - dc_db).abs() < 0.05);
}

#[test]
fn sp1_zero_pad_interpolates_off_bin_tone() {
    let sr = 8192.0;
    let fft = 4096;
    let f = 500.5 * sr / fft as f64; // half way between bins
    let x = sa_gen::tone(sr, 65_536, f, 0.5, 0.0);
    let want = 20.0 * 0.5f64.log10();
    let mut prev_err = f64::INFINITY;
    for zp in [1, 2, 4, 8, 16] {
        let s = spec(&x, sr, &wp(fft, zp, WindowKind::Hann, Averaging::Mean));
        let p = s.peaks(1, None, None)[0];
        let le = p.level_db - want;
        let fe = (p.freq - f) / (sr / fft as f64);
        println!(
            "Hann zero-pad ×{zp}: peak {:.4} Hz (err {fe:+.4} bin), level err {le:+.3} dB",
            p.freq
        );
        assert!(le.abs() <= prev_err + 0.01, "zp {zp}: level error grew");
        prev_err = le.abs();
        if zp >= 8 {
            assert!(le.abs() < 0.05, "zp {zp}: {le}");
            assert!(fe.abs() < 0.01, "zp {zp}: {fe}");
        }
    }
}

#[test]
fn sp2_max_hold_is_at_least_mean() {
    let sr = 8000.0;
    for complex in [false, true] {
        let x = sa_gen::add_awgn(
            &if complex {
                sa_gen::complex_tone(sr, 100_000, 700.0, 0.2)
            } else {
                sa_gen::tone(sr, 100_000, 700.0, 0.2, 0.0)
            },
            0.0,
            4,
        );
        let m = spec(&x, sr, &wp(1024, 2, WindowKind::Hann, Averaging::Mean));
        let h = spec(&x, sr, &wp(1024, 2, WindowKind::Hann, Averaging::MaxHold));
        assert_eq!(m.db.len(), h.db.len());
        let bad =
            m.db.iter()
                .zip(&h.db)
                .filter(|(a, b)| **b < **a - 1e-4)
                .count();
        let mean_gap: f64 =
            m.db.iter()
                .zip(&h.db)
                .map(|(a, b)| f64::from(b - a))
                .sum::<f64>()
                / m.db.len() as f64;
        println!(
            "complex={complex}: max-hold − mean = {mean_gap:.2} dB on average; violations {bad}"
        );
        assert_eq!(bad, 0);
        assert!(mean_gap > 3.0);
    }
}

#[test]
fn sp2_edge_cases() {
    let sr = 8000.0;
    let x = sa_gen::tone(sr, 100, 1000.0, 0.5, 0.0);
    // Shorter than the segment: one segment of its own length.
    let s = spec(&x, sr, &WelchParams::default());
    assert_eq!(s.segments, 1);
    assert_eq!(s.seg_len, 100);
    assert!(s.db.iter().all(|v| v.is_finite()));
    // Silence: finite floor, no NaN.
    let z: Samples = vec![0.0f32; 10_000].into();
    let s = spec(&z, sr, &WelchParams::default());
    assert!(s.db.iter().all(|v| v.is_finite()));
    // Empty / 1-sample selection and bad params are errors, not panics.
    assert!(welch(&x, (5, 5), sr, &WelchParams::default(), &no_progress).is_err());
    assert!(welch(&x, (5, 6), sr, &WelchParams::default(), &no_progress).is_err());
    assert!(
        welch(
            &x,
            (0, 100),
            sr,
            &wp(1000, 1, WindowKind::Hann, Averaging::Mean),
            &no_progress
        )
        .is_err()
    );
    assert!(welch(&x, (0, 100), 0.0, &WelchParams::default(), &no_progress).is_err());
    // Selection past the end is clamped.
    let s = welch(&x, (50, 10_000), sr, &WelchParams::default(), &no_progress).unwrap();
    assert_eq!(s.seg_len, 50);
    let c: Samples = vec![Complex32::new(0.0, 0.0); 64].into();
    assert!(
        spec(&c, sr, &WelchParams::default())
            .db
            .iter()
            .all(|v| v.is_finite())
    );
}

/// A narrow line 15 dB above its local floor, next to a broad noise hump that is 30 dB higher
/// than that floor. A useful peak list (SP-2 "auto peak search") must rank the line in the
/// top 3 — the hump's noise ripples are not spectral peaks.
#[test]
fn sp2_narrow_line_beats_noise_hump_ripples() {
    let sr = 8000.0;
    let n = 400_000;
    // Broad hump: white noise band-limited to 1000–2000 Hz, plus a low white floor.
    let wn = sa_gen::white_noise(n, 1.0, false, 11);
    let hump = sa_dsp::spectral::filter_band(
        &wn,
        sr,
        (1000.0, 2000.0),
        true,
        &sa_dsp::spectral::BandSpec::default(),
        &no_progress,
    )
    .unwrap();
    let floor = sa_gen::white_noise(n, 1.0, false, 12);
    let hv = hump.as_real().unwrap();
    let fv = floor.as_real().unwrap();
    // Hump density 30 dB over the floor: floor rms scaled so that floor density = hump − 30 dB.
    // Hump: power 1·(1000/4000); floor: power g² over 4000 Hz → g² = 0.25·10^-3.
    let g = (0.25e-3f64).sqrt() as f32;
    let fft = 4096;
    let df = sr / fft as f64;
    // Line 15 dB above the floor's level per bin: floor level per bin (real) = g²·ENBW/(sr/2)·2…
    // simply measure it.
    let base: Vec<f32> = hv.iter().zip(fv).map(|(h, f)| h + g * f).collect();
    let base_s: Samples = base.clone().into();
    let p = wp(fft, 1, WindowKind::BlackmanHarris, Averaging::Mean);
    let s0 = spec(&base_s, sr, &p);
    let fl = 3000.0;
    let floor_db = f64::from(s0.level_at(fl).unwrap());
    let hump_db = f64::from(s0.level_at(1500.0).unwrap());
    let amp = 10f64.powf((floor_db + 15.0) / 20.0);
    let line = sa_gen::tone(sr, n, fl, amp, 0.0);
    let x: Samples = base
        .iter()
        .zip(line.as_real().unwrap())
        .map(|(a, b)| a + b)
        .collect::<Vec<f32>>()
        .into();
    let s = spec(&x, sr, &p);
    let peaks = s.peaks(10, None, None);
    let rank = peaks.iter().position(|q| (q.freq - fl).abs() < 2.0 * df);
    println!(
        "floor {floor_db:.1} dB, hump {hump_db:.1} dB, line {:.1} dB; rank of the line: {rank:?}; top 5 {:?}",
        s.level_at(fl).unwrap(),
        peaks
            .iter()
            .take(5)
            .map(|q| (q.freq.round(), (q.level_db * 10.0).round() / 10.0))
            .collect::<Vec<_>>()
    );
    assert!(
        matches!(rank, Some(r) if r < 3),
        "the 15 dB line ranks {rank:?} (peaks are ranked by absolute level, so every ripple of \
         the hump comes first)"
    );
}
