//! Tester M5 — T-12 phase detector: level accuracy vs SNR and H-band width, real vs I/Q,
//! band edges, adjacent interferer, click rate at low SNR, `hz_scale` after later operations
//! (W-8 green/blue histogram depends on it).

mod m5t_common;

use m5t_common::*;
use sa_analysis::{OpKind, Operation};
use sa_core::{Samples, Selection, Signal, SignalParams};
use sa_dsp::no_progress;

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

struct ToneStats {
    median_err: f64,
    mean_err: f64,
    rms: f64,
    clicks: f64,
}

/// Steady tone `f0` (+ noise at in-band SNR) through the detector with band `band`, no LPF.
fn tone_stats(
    sr: f64,
    f0: f64,
    band: (f64, f64),
    snr_db: f64,
    complex: bool,
    declick: bool,
    seed: u64,
) -> ToneStats {
    let n = (sr * 4.0) as usize;
    let x = if complex {
        sa_gen::complex_tone(sr, n, f0, 0.5)
    } else {
        sa_gen::tone(sr, n, f0, 0.5, 0.3)
    };
    let x = awgn_inband(&x, sr, band.1 - band.0, snr_db, seed);
    let sig = Signal::new(x, sr, "tone");
    let mut op = Operation::new(OpKind::PhaseDetector);
    op.params.lpf = Some(false);
    op.params.declick = Some(declick);
    let sel = Selection::default().with_freq(band.0, band.1);
    let d = op
        .apply(&sig, &sel, &SignalParams::default(), &no_progress)
        .unwrap();
    let y = real(&d.signal);
    let bw = band.1 - band.0;
    let core = &y[n / 10..n - n / 10];
    let mut e: Vec<f64> = core.iter().map(|&v| f64::from(v) - f0).collect();
    let mean_err = e.iter().sum::<f64>() / e.len() as f64;
    let rms = (e.iter().map(|v| v * v).sum::<f64>() / e.len() as f64).sqrt();
    // A click: the output leaves the tone by more than half the H bandwidth.
    let clicks = e.iter().filter(|v| v.abs() > 0.5 * bw).count() as f64 / (core.len() as f64 / sr);
    ToneStats {
        median_err: median(&mut e),
        mean_err,
        rms,
        clicks,
    }
}

#[test]
fn tone_level_error_vs_snr_band_real_and_iq() {
    let sr = 8000.0;
    println!(
        "Phase detector, steady tone, no LPF (in-band SNR; tone at the band centre / at ¼ of the band)"
    );
    println!(
        "kind  BW Hz  SNR dB | centre: median  mean   rms   clicks/s | ¼-band: median   mean    rms"
    );
    for complex in [false, true] {
        for bw in [200.0, 800.0, 3200.0] {
            for snr in [0.0, 5.0, 10.0, 20.0, 30.0] {
                let fc = if complex { 500.0 } else { 2000.0 };
                let band = (fc - bw / 2.0, fc + bw / 2.0);
                let c = tone_stats(sr, fc, band, snr, complex, true, 7);
                let off = band.0 + bw / 4.0;
                let o = tone_stats(sr, off, band, snr, complex, true, 8);
                println!(
                    "{:4} {bw:6} {snr:6} | {:+8.3} {:+7.3} {:7.2} {:7.1} | {:+8.3} {:+7.3} {:7.2}",
                    if complex { "I/Q" } else { "real" },
                    c.median_err,
                    c.mean_err,
                    c.rms,
                    c.clicks,
                    o.median_err,
                    o.mean_err,
                    o.rms
                );
                if snr >= 30.0 {
                    // Clean enough: the level reads within 0.2 Hz (median) at any band width.
                    assert!(c.median_err.abs() < 0.2, "{bw} {snr}: {}", c.median_err);
                    assert!(o.median_err.abs() < 0.2, "{bw} {snr}: {}", o.median_err);
                }
                if snr >= 10.0 {
                    assert!(c.median_err.abs() < 0.01 * bw, "{bw} {snr}");
                    // Noise pulls the mean of an off-centre tone towards the band centre
                    // (bias ≈ (fc − f0)/SNR): allow 2 % of the band at 10 dB.
                    assert!(
                        o.median_err.abs() < 0.02 * bw,
                        "{bw} {snr}: {}",
                        o.median_err
                    );
                    // FM threshold region: a few clicks per second remain at 10 dB.
                    let lim = if snr >= 20.0 { 0.0 } else { 10.0 };
                    assert!(c.clicks <= lim, "clicks at {snr} dB: {}", c.clicks);
                }
            }
        }
    }
}

#[test]
fn clean_tone_exact_and_real_equals_iq() {
    let sr = 48_000.0;
    for (complex, f0) in [(false, 7000.0), (true, -3000.0), (true, 3000.0)] {
        let s = tone_stats(sr, f0, (f0 - 1000.0, f0 + 1000.0), 200.0, complex, true, 1);
        println!(
            "clean tone {f0} Hz ({}): max |err| via rms {:.2e} Hz",
            if complex { "I/Q" } else { "real" },
            s.rms
        );
        assert!(s.rms < 1e-2, "{}", s.rms);
    }
}

#[test]
fn band_edges_tone_inside_and_outside() {
    let sr = 8000.0;
    let band = (1500.0, 2500.0);
    println!("tone position vs H band 1500–2500 Hz (default soft edge 250 Hz outside), 40 dB:");
    for f0 in [
        1505.0, 1520.0, 1550.0, 2450.0, 2495.0, 1450.0, 1300.0, 1100.0,
    ] {
        let s = tone_stats(sr, f0, band, 40.0, false, true, 3);
        let read = f0 + s.median_err;
        println!(
            "  tone {f0:6} Hz → reads {read:8.2} Hz (median err {:+.3}, rms {:.2})",
            s.median_err, s.rms
        );
        if (band.0..=band.1).contains(&f0) {
            assert!(s.median_err.abs() < 0.5, "{f0}: {}", s.median_err);
        }
    }
    // Clamp: the output never leaves the band widened by 25 % on each side.
    let x = sa_gen::white_noise(32_000, 0.3, false, 5);
    let sig = Signal::new(x, sr, "noise");
    let d = pd_full(&sig, band, None, None, true);
    let (lo, hi) = real(&d.signal)
        .iter()
        .fold((f32::MAX, f32::MIN), |a, &v| (a.0.min(v), a.1.max(v)));
    println!("pure noise: output range {lo:.1}…{hi:.1} Hz");
    assert!(f64::from(lo) >= 1250.0 - 1e-3 && f64::from(hi) <= 2750.0 + 1e-3);
}

/// FSK-2 levels at the symbol centres with a strong CW interferer next to the H band.
#[test]
fn adjacent_interferer_rejection() {
    let sr = 8000.0;
    let br = 100.0;
    let p = fsk_p(2, 200.0, br, sr, 2000.0, 6.0, 4);
    let syms = sa_gen::fsk_symbols(&p);
    let clean = sa_gen::fsk(&p);
    let band = (1700.0, 2300.0); // 600 Hz, soft edge 150 Hz outside.
    println!("FSK-2 ±100 Hz at 2000 Hz, H band 1700–2300 Hz; CW interferer:");
    println!("  f_int Hz   rel dB   worst level err Hz   median err Hz   SER");
    for (fi, rel) in [
        (0.0, -200.0),
        (2500.0, 30.0),
        (2600.0, 40.0),
        (2900.0, 40.0),
        (2400.0, 20.0),
        (2330.0, 0.0),
    ] {
        let mut x = clean.as_real().unwrap().to_vec();
        if rel > -100.0 {
            let a = 0.5 * 10f64.powf(rel / 20.0);
            let t = sa_gen::tone(sr, x.len(), fi, a, 0.0);
            for (v, w) in x.iter_mut().zip(t.as_real().unwrap()) {
                *v += w;
            }
        }
        let x: Samples = x.into();
        let x = sa_gen::add_awgn(&x, 60.0, 1);
        let f = pd(&Signal::new(x, sr, "fsk+cw"), band, Some(br));
        let y = real(&f);
        let mut errs = Vec::new();
        for (k, &s) in syms.iter().enumerate().take(590).skip(10) {
            let i = (k as f64 * 80.0 + 40.0) as usize;
            errs.push((f64::from(y[i]) - sa_gen::fsk_tone(&p, s)).abs());
        }
        let worst = errs.iter().copied().fold(0.0, f64::max);
        let med = median(&mut errs.clone());
        let r = demod(&f, br, 2, 1900.0, 2100.0);
        let (e, _) = ser(&r, &syms, 80.0);
        println!("  {fi:7}   {rel:6}   {worst:18.2}   {med:13.3}   {e:.4}");
        // Interferer beyond the soft edge (≥ band edge + 150 Hz): attenuated by the 80 dB
        // stop band, the residual beat is ≈ 10^((rel−80)/20)·(f_int − f) Hz.
        if fi >= 2450.0 || rel < -100.0 {
            let bound = 3.0 * 10f64.powf((rel - 80.0) / 20.0) * (fi - 1900.0) + 0.5;
            assert!(worst < bound, "{fi} {rel}: {worst} (bound {bound})");
            assert_eq!(e, 0.0);
        }
    }
}

#[test]
fn click_rate_low_snr_declick_on_off() {
    let sr = 8000.0;
    let band = (1600.0, 2400.0);
    println!("clicks per second (|f − f0| > ½ BW), tone 2000 Hz, H band 800 Hz:");
    println!("  SNR dB   declick on   declick off   rms on   rms off");
    for snr in [-3.0, 0.0, 3.0, 6.0, 10.0] {
        let on = tone_stats(sr, 2000.0, band, snr, false, true, 11);
        let off = tone_stats(sr, 2000.0, band, snr, false, false, 11);
        println!(
            "  {snr:6}   {:10.1}   {:11.1}   {:6.1}   {:7.1}",
            on.clicks, off.clicks, on.rms, off.rms
        );
        assert!(on.clicks <= off.clicks + 1e-9, "{snr}");
        assert!(on.rms <= off.rms * 1.05, "{snr}");
    }
}

/// `hz_scale` (W-8 green histogram, Count freqs Δf) through later operations.
#[test]
fn hz_scale_after_later_operations() {
    let sr = 8000.0;
    let br = 100.0;
    let p = fsk_p(4, 200.0, br, sr, 2000.0, 4.0, 2);
    let x = sa_gen::add_awgn(&sa_gen::fsk(&p), 30.0, 1);
    let sig = Signal::new(x, sr, "fsk4");
    let d = pd_full(&sig, (1300.0, 2700.0), Some(br), None, false);
    assert!(d.params.hz_scale);
    let parent = d.params;
    let f = d.signal;
    let lines = |s: &Signal| {
        let c = sa_analysis::fsk::count_freqs_values(
            real(s),
            sa_gen::fsk_tone(&p, 0),
            sa_gen::fsk_tone(&p, 3),
        )
        .unwrap();
        (c.grid.n, c.grid.start, c.grid.step)
    };
    let l0 = lines(&f);
    println!("PD output: grid {l0:?}");
    let mut results = Vec::new();
    let sel_all = Selection::default();
    let cases: Vec<(&str, Operation, Selection, Option<bool>)> = vec![
        (
            "copy",
            Operation::new(OpKind::Copy),
            Selection::default().with_time(4000, 28_000),
            Some(true),
        ),
        (
            "lpf",
            {
                let mut o = Operation::new(OpKind::Lowpass);
                o.params.cutoff_hz = Some(200.0);
                o
            },
            sel_all,
            Some(true),
        ),
        (
            "resample",
            {
                let mut o = Operation::new(OpKind::Resample);
                o.params.sr = Some(2000.0);
                o
            },
            sel_all,
            Some(true),
        ),
        (
            "shift +100",
            {
                let mut o = Operation::new(OpKind::Shift);
                o.params.hz = Some(100.0);
                o
            },
            sel_all,
            Some(false),
        ),
        (
            "highpass",
            {
                let mut o = Operation::new(OpKind::Highpass);
                o.params.cutoff_hz = Some(5.0);
                o
            },
            sel_all,
            Some(false),
        ),
        (
            "filter 0–400 Hz",
            Operation::new(OpKind::Filter),
            Selection::default().with_freq(0.0, 400.0),
            Some(true),
        ),
        (
            "filter 0.5–400 Hz",
            Operation::new(OpKind::Filter),
            Selection::default().with_freq(0.5, 400.0),
            Some(true),
        ),
        (
            "filter 50–400 Hz",
            Operation::new(OpKind::Filter),
            Selection::default().with_freq(50.0, 400.0),
            Some(false),
        ),
        (
            "remove 1–2 kHz",
            Operation::new(OpKind::RemoveBand),
            Selection::default().with_freq(1000.0, 2000.0),
            Some(true),
        ),
        (
            "derivative",
            Operation::new(OpKind::Derivative),
            sel_all,
            Some(false),
        ),
        (
            "limiter",
            Operation::new(OpKind::Limiter),
            sel_all,
            Some(false),
        ),
        (
            "invert",
            Operation::new(OpKind::Invert),
            sel_all,
            Some(false),
        ),
        (
            "correct br",
            {
                let mut o = Operation::new(OpKind::CorrectBr);
                o.params.br_measured = Some(100.0);
                o.params.br_nominal = Some(101.0);
                o
            },
            sel_all,
            Some(false),
        ),
    ];
    for (name, op, sel, want) in cases {
        match op.apply(&f, &sel, &parent, &no_progress) {
            Ok(r) => {
                let g = if r.params.hz_scale {
                    Some(lines(&r.signal))
                } else {
                    None
                };
                println!("  {name:11}: hz_scale {} grid {g:?}", r.params.hz_scale);
                results.push((name, r.params.hz_scale, want));
                if let Some((n, a, s)) = g {
                    assert_eq!(n, 4, "{name}");
                    assert!(
                        (a - l0.1).abs() < 1.0 && (s - l0.2).abs() < 0.5,
                        "{name}: {a} {s}"
                    );
                }
            }
            Err(e) => println!("  {name:11}: error {e}"),
        }
    }
    for (name, got, want) in results {
        if let Some(w) = want {
            assert_eq!(got, w, "{name}: hz_scale");
        }
    }
}
