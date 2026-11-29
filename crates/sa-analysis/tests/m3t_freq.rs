//! Tester M3: C-3 Measurement of Freq — accuracy vs SNR and length against the Cramér-Rao
//! bound, coverage of the reported uncertainty, band edges, negative I/Q frequencies, two
//! tones, noise only, and the zoom path of long records.

use sa_analysis::measure;
use sa_core::{Samples, Selection, Signal};
use sa_dsp::no_progress;

fn crb_hz(sr: f64, n: usize, rho: f64) -> f64 {
    let n = n as f64;
    sr * (6.0 / (4.0 * std::f64::consts::PI.powi(2) * rho * n * (n * n - 1.0))).sqrt()
}

/// 50 seeds per (SNR, length): RMS error vs CRB and the coverage of `uncertainty_hz`.
#[test]
fn c3_accuracy_vs_crb_and_uncertainty_coverage() {
    let sr = 8000.0;
    let f0 = 1234.5678;
    let seeds = if cfg!(debug_assertions) { 20 } else { 50 };
    let mut worst_cov = 1.0f64;
    let mut fails = Vec::new();
    for &n in &[4000usize, 40_000] {
        for &snr in &[10.0, 0.0, -10.0, -20.0] {
            let amp = 0.5;
            // Real tone: power amp²/2; full-band noise variance σ².
            let sigma2 = amp * amp / 2.0 / 10f64.powf(snr / 10.0);
            let rho = amp * amp / (2.0 * sigma2);
            let crb = crb_hz(sr, n, rho);
            let (mut se, mut covered, mut covered2) = (0.0, 0, 0);
            let mut max_ratio = 0.0f64;
            for seed in 0..seeds {
                let x = sa_gen::tone(sr, n, f0, amp, 0.3 * seed as f64);
                let x = sa_gen::add_awgn(&x, snr, 1000 + seed);
                let s = Signal::new(x, sr, "t");
                let m = measure::measure_freq(
                    &s,
                    &Selection::default().with_freq(1000.0, 1500.0),
                    &no_progress,
                )
                .unwrap();
                let e = m.line.freq - f0;
                se += e * e;
                if e.abs() <= m.line.uncertainty_hz {
                    covered += 1;
                }
                if e.abs() <= 2.0 * m.line.uncertainty_hz {
                    covered2 += 1;
                }
                max_ratio = max_ratio.max(e.abs() / crb);
            }
            let rms = (se / seeds as f64).sqrt();
            let cov = covered as f64 / seeds as f64;
            worst_cov = worst_cov.min(cov);
            println!(
                "N {n} SNR {snr:>5} dB: RMS err {rms:.3e} Hz, CRB {crb:.3e} Hz (×{:.2}), \
                 |e| ≤ u in {:.0} %, ≤ 2u in {:.0} %, max |e|/CRB {max_ratio:.1}",
                rms / crb,
                100.0 * cov,
                100.0 * covered2 as f64 / seeds as f64
            );
            if rms > 2.0 * crb || cov < 0.9 {
                fails.push(format!(
                    "N {n} SNR {snr}: RMS {rms:.3e} = {:.2}×CRB, coverage {cov:.2}",
                    rms / crb
                ));
            }
        }
    }
    println!("worst coverage {worst_cov:.2}");
    assert!(
        fails.is_empty(),
        "uncertainty_hz (documented 2×CRB) does not cover the error ~95 % of the time:\n{}",
        fails.join("\n")
    );
}

#[test]
fn c3_tones_near_dc_and_nyquist_real() {
    let sr = 8000.0;
    let mut fails = Vec::new();
    // (freq, duration s, band); a real tone ≥ ~6 cycles from 0 Hz / sr/2 must be measured to
    // 0.01 Hz (target 0.1 Hz).
    for (f, dur, band) in [
        (0.7, 20.0, (0.0, 20.0)),
        (3.0, 2.0, (0.0, 20.0)),
        (5.0, 2.0, (0.0, 20.0)),
        (3999.2, 20.0, (3980.0, 4000.0)),
        (3995.0, 2.0, (3980.0, 4000.0)),
        (3997.0, 2.0, (3980.0, 4000.0)),
    ] {
        let n = (dur * sr) as usize;
        let s = Signal::new(sa_gen::tone(sr, n, f, 0.3, 1.1), sr, "t");
        let m = measure::measure_freq(
            &s,
            &Selection::default().with_freq(band.0, band.1),
            &no_progress,
        )
        .unwrap();
        println!(
            "real {f} Hz ({dur} s): {:.6} Hz, amp {:.5}, ±{:.1e}",
            m.line.freq, m.line.amp, m.line.uncertainty_hz
        );
        if (m.line.freq - f).abs() >= 0.01 || (m.line.amp - 0.3).abs() >= 0.01 {
            fails.push(format!("{f} Hz {dur} s: {:?}", m.line));
        }
    }
    // Ill-conditioned: 1.4 cycles of 0.7 Hz in 2 s (inside the window main lobe of its own
    // mirror). An exact answer is not expected, but the reported uncertainty must cover the
    // error (no confident wrong answer).
    let s = Signal::new(sa_gen::tone(sr, 16_000, 0.7, 0.3, 1.1), sr, "t");
    let m = measure::measure_freq(&s, &Selection::default().with_freq(0.0, 20.0), &no_progress)
        .unwrap();
    println!("real 0.7 Hz (2 s, 1.4 cycles): {:?}", m.line);
    if (m.line.freq - 0.7).abs() > 3.0 * m.line.uncertainty_hz {
        fails.push(format!(
            "0.7 Hz 2 s: {:.4} Hz ± {:.1e} (amp {:.3}) — confident wrong",
            m.line.freq, m.line.uncertainty_hz, m.line.amp
        ));
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

#[test]
fn c3_negative_frequencies_iq() {
    let sr = 8000.0;
    for f in [-1234.567, -3990.5, -0.8, 3990.5] {
        let x = sa_gen::add_awgn(&sa_gen::complex_tone(sr, 16_000, f, 0.4), 10.0, 3);
        let s = Signal::new(x, sr, "iq");
        let band = (f - 10.0, f + 10.0);
        let m = measure::measure_freq(
            &s,
            &Selection::default().with_freq(band.0.max(-4000.0), band.1.min(4000.0)),
            &no_progress,
        )
        .unwrap();
        println!(
            "IQ {f} Hz: {:.6} Hz ±{:.1e}, SNR {:.1} dB",
            m.line.freq, m.line.uncertainty_hz, m.line.snr_db
        );
        assert!((m.line.freq - f).abs() < 0.01, "{f}: {:?}", m.line);
        // Without H band: whole −sr/2…sr/2.
        let m = measure::measure_freq(&s, &Selection::default(), &no_progress).unwrap();
        assert!(
            (m.line.freq - f).abs() < 0.01,
            "{f} (no band): {:?}",
            m.line
        );
    }
}

#[test]
fn c3_two_tones_reports_the_stronger() {
    let sr = 8000.0;
    for (sep, a1, a2) in [(50.0, 0.3, 0.5), (5.0, 0.5, 0.3), (2.0, 0.3, 0.5)] {
        let f1 = 1500.0;
        let f2 = f1 + sep;
        let x = sa_gen::multitone(sr, 40_000, &[(f1, a1, 0.0), (f2, a2, 0.4)]);
        let x = sa_gen::add_awgn(&x, 20.0, 1);
        let s = Signal::new(x, sr, "2t");
        let m = measure::measure_freq(
            &s,
            &Selection::default().with_freq(1400.0, 1600.0),
            &no_progress,
        )
        .unwrap();
        let want = if a1 > a2 { f1 } else { f2 };
        println!(
            "two tones {sep} Hz apart: {:.6} Hz (want {want})",
            m.line.freq
        );
        assert!((m.line.freq - want).abs() < 0.01, "sep {sep}: {:?}", m.line);
    }
}

#[test]
fn c3_noise_only_band_has_low_snr() {
    let sr = 8000.0;
    for (seed, complex) in [(1u64, false), (2, true)] {
        let s = Signal::new(sa_gen::white_noise(80_000, 0.1, complex, seed), sr, "n");
        let m = measure::measure_freq(
            &s,
            &Selection::default().with_freq(1000.0, 1500.0),
            &no_progress,
        )
        .unwrap();
        println!(
            "noise only (complex {complex}): line {:.3} Hz SNR {:.1} dB ±{:.3} Hz",
            m.line.freq, m.line.snr_db, m.line.uncertainty_hz
        );
        // The largest of ~20000 noise bins over their median: ≈ 10·log10(ln 20000) ≈ 10 dB.
        assert!(m.line.snr_db < 13.0, "{:?}", m.line);
    }
    // A real line at in-bin SNR ≈ 20 dB stands out from noise-only.
    let x = sa_gen::add_awgn(&sa_gen::tone(sr, 80_000, 1234.0, 0.01, 0.0), -16.0, 5);
    let s = Signal::new(x, sr, "weak");
    let m = measure::measure_freq(
        &s,
        &Selection::default().with_freq(1000.0, 1500.0),
        &no_progress,
    )
    .unwrap();
    println!(
        "weak tone: {:.4} Hz SNR {:.1} dB",
        m.line.freq, m.line.snr_db
    );
    assert!(
        (m.line.freq - 1234.0).abs() < 0.05 && m.line.snr_db > 15.0,
        "{:?}",
        m.line
    );
}

#[test]
fn c3_zoom_path_long_records() {
    if cfg!(debug_assertions) {
        println!("skipped in debug (run with --release)");
        return;
    }
    // 10 min @ 48 kHz real, tone at −20 dB full-band SNR.
    let sr = 48_000.0;
    let n = 600 * 48_000;
    let f = 1234.5678;
    let x = sa_gen::add_awgn(&sa_gen::tone(sr, n, f, 0.3, 0.0), -20.0, 9);
    let s = Signal::new(x, sr, "long");
    let t = std::time::Instant::now();
    let m = measure::measure_freq(
        &s,
        &Selection::default().with_freq(1200.0, 1300.0),
        &no_progress,
    )
    .unwrap();
    println!(
        "10 min @ 48 kHz: {:.7} Hz (err {:+.2e}) ±{:.1e}, SNR {:.1} dB, decimation {}, used {} samples / {:.1} s, {:.2} s",
        m.line.freq,
        m.line.freq - f,
        m.line.uncertainty_hz,
        m.line.snr_db,
        m.line.decimation,
        m.line.samples_used,
        m.line.duration_s,
        t.elapsed().as_secs_f64()
    );
    assert!(m.line.decimation > 1);
    assert!((m.line.freq - f).abs() < 1e-3, "{:?}", m.line);
    assert!(
        (m.line.freq - f).abs() < 4.0 * m.line.uncertainty_hz,
        "{:?}",
        m.line
    );
    assert!(
        m.line.duration_s > 500.0,
        "zoom should keep the whole duration: {:?}",
        m.line
    );
    drop(s);
    // 20 s @ 1 MS/s I/Q, tone at −123.456 kHz.
    let sr = 1e6;
    let n = 20_000_000;
    let f = -123_456.789;
    let x = sa_gen::add_awgn(&sa_gen::complex_tone(sr, n, f, 0.3), -10.0, 10);
    let s = Signal::new(x, sr, "iq");
    let t = std::time::Instant::now();
    let m = measure::measure_freq(
        &s,
        &Selection::default().with_freq(-124_000.0, -123_000.0),
        &no_progress,
    )
    .unwrap();
    println!(
        "20 s @ 1 MS/s IQ: {:.6} Hz (err {:+.2e}) ±{:.1e}, SNR {:.1} dB, decimation {}, {:.1} s used, {:.2} s",
        m.line.freq,
        m.line.freq - f,
        m.line.uncertainty_hz,
        m.line.snr_db,
        m.line.decimation,
        m.line.duration_s,
        t.elapsed().as_secs_f64()
    );
    assert!(m.line.decimation > 1);
    assert!((m.line.freq - f).abs() < 1e-3, "{:?}", m.line);
    // Edge: band touching the selection start/end and a 16-sample fragment.
    let short = Signal::new(Samples::Real(vec![0.1f32; 15].into()), 8000.0, "s");
    assert!(measure::measure_freq(&short, &Selection::default(), &no_progress).is_err());
}

#[test]
fn c3_silence_and_dc_do_not_panic() {
    let sr = 8000.0;
    for x in [
        Samples::Real(vec![0.0f32; 8000].into()),
        Samples::Real(vec![0.25f32; 8000].into()),
    ] {
        let s = Signal::new(x, sr, "z");
        let r = measure::measure_freq(&s, &Selection::default(), &no_progress);
        if let Ok(m) = r {
            println!("silence/DC: {:?}", m.line);
            assert!(m.line.freq.is_finite());
            assert!(!m.line.snr_db.is_nan(), "{:?}", m.line);
            assert!(!m.line.uncertainty_hz.is_nan(), "{:?}", m.line);
        }
    }
}
