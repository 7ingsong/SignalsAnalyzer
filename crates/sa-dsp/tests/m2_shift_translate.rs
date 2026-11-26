//! M2 tester: T-20 Shift, T-15/T-16 translation down, T-17 inversion.

use std::f64::consts::TAU;

use sa_core::{Complex32, Samples};
use sa_dsp::measure::tone;
use sa_dsp::no_progress;
use sa_dsp::spectral::{BandSpec, filter_band, invert, shift, translate_down};
use sa_gen::{Constellation, Pulse, ShapedParams};

fn db(x: f64) -> f64 {
    20.0 * x.max(1e-30).log10()
}

fn mid(x: &Samples) -> Samples {
    let n = x.len();
    match x {
        Samples::Real(v) => v[n / 4..3 * n / 4].to_vec().into(),
        Samples::Complex(v) => v[n / 4..3 * n / 4].to_vec().into(),
    }
}

fn est(x: &Samples, sr: f64, f: f64, span: f64) -> (f64, f64) {
    let t = tone(&mid(x), sr, f - span, f + span).unwrap();
    (t.freq, t.amp)
}

// ------------------------------------------------------------------------------ T-20

#[test]
fn t20_fractional_shifts_real_and_complex() {
    let sr = 8000.0;
    let s = BandSpec::default();
    let n = 160_000;
    let mut worst = 0.0f64;
    for &df in &[123.456, -0.01, 0.01, -987.654_321, 1e-3] {
        // complex
        let x = sa_gen::complex_tone(sr, n, 1000.25, 0.5);
        let y = shift(&x, sr, df, &s, &no_progress).unwrap();
        let (f0, _) = est(&x, sr, 1000.25, 1.0);
        let (f1, a1) = est(&y, sr, 1000.25 + df, 1.0);
        let ec = (f1 - f0 - df).abs();
        // real
        let x = sa_gen::tone(sr, n, 2000.125, 0.5, 0.7);
        let y = shift(&x, sr, df, &s, &no_progress).unwrap();
        let (g0, _) = est(&x, sr, 2000.125, 1.0);
        let (g1, b1) = est(&y, sr, 2000.125 + df, 1.0);
        let er = (g1 - g0 - df).abs();
        println!(
            "Δf {df:+}: complex err {ec:.2e} Hz amp {:.5} dB; real err {er:.2e} Hz amp {:.5} dB",
            db(a1 / 0.5),
            db(b1 / 0.5)
        );
        worst = worst.max(ec).max(er);
        assert!(ec < 1e-6 && er < 1e-6, "Δf {df}: {ec} {er}");
        assert!(db(a1 / 0.5).abs() < 0.001 && db(b1 / 0.5).abs() < 0.001);
    }
    println!("worst shift frequency error {worst:.2e} Hz (target < 1e-6)");
}

#[test]
fn t20_complex_shift_is_exact_phase_rotation() {
    // y[n] = x[n]·e^{j2πΔf n/sr} with the phase from the index (phase-continuous, no drift).
    let sr = 48_000.0;
    let df = 123.456;
    let x = sa_gen::add_awgn(&sa_gen::complex_tone(sr, 300_000, -5000.0, 0.4), 20.0, 3);
    let y = shift(&x, sr, df, &BandSpec::default(), &no_progress).unwrap();
    let (xv, yv) = (x.as_complex().unwrap(), y.as_complex().unwrap());
    let mut err = 0.0f64;
    for n in 0..xv.len() {
        let ph = TAU * (n as f64 * df / sr).fract();
        let e = Complex32::new(ph.cos() as f32, ph.sin() as f32) * xv[n] - yv[n];
        err = err.max(f64::from(e.norm()));
    }
    println!("complex shift vs exact rotation: max err {err:.2e}");
    assert!(err < 1e-6, "{err}");
}

#[test]
fn t20_long_signal_no_drift() {
    // 10 min at 48 kHz, complex: the phase at the very end matches the exact rotation, and the
    // tone measured at the end has the same frequency as at the start.
    let sr = 48_000.0;
    let n = 10 * 60 * 48_000;
    let df = -0.01;
    let x = sa_gen::complex_tone(sr, n, 3333.3, 0.5);
    let y = shift(&x, sr, df, &BandSpec::default(), &no_progress).unwrap();
    let (xv, yv) = (x.as_complex().unwrap(), y.as_complex().unwrap());
    let mut err = 0.0f64;
    for k in (0..n).step_by(9973).chain(n - 1000..n) {
        let ph = TAU * (k as f64 * df / sr).fract();
        let e = Complex32::new(ph.cos() as f32, ph.sin() as f32) * xv[k] - yv[k];
        err = err.max(f64::from(e.norm()));
    }
    let seg = 200_000;
    let a: Samples = yv[..seg].to_vec().into();
    let b: Samples = yv[n - seg..].to_vec().into();
    let fa = tone(&a, sr, 3333.0, 3334.0).unwrap().freq;
    let fb = tone(&b, sr, 3333.0, 3334.0).unwrap().freq;
    println!(
        "10 min complex shift: max phase-rotation err {err:.2e}; f start {fa:.9} end {fb:.9} \
         (expected {:.9})",
        3333.3 + df
    );
    assert!(err < 1e-6);
    assert!((fa - (3333.3 + df)).abs() < 1e-6 && (fb - (3333.3 + df)).abs() < 1e-6);

    // Real, 10 min at 8 kHz (FIR path).
    let sr = 8000.0;
    let n = 10 * 60 * 8000;
    let x = sa_gen::tone(sr, n, 1500.0, 0.5, 0.0);
    let t = std::time::Instant::now();
    let y = shift(&x, sr, 123.456, &BandSpec::default(), &no_progress).unwrap();
    let el = t.elapsed();
    let yv = y.as_real().unwrap();
    let seg = 100_000;
    let a: Samples = yv[seg..2 * seg].to_vec().into();
    let b: Samples = yv[n - 2 * seg..n - seg].to_vec().into();
    let ta = tone(&a, sr, 1600.0, 1650.0).unwrap();
    let tb = tone(&b, sr, 1600.0, 1650.0).unwrap();
    // Phase continuity: compare the end segment with the ideal shifted tone sin(2π(f+Δf)n/sr)
    // (sa_gen::tone is a sine).
    let f = 1500.0 + 123.456;
    let mut pe = 0.0f64;
    for (k, &v) in yv.iter().enumerate().take(n - seg).skip(n - 2 * seg) {
        let ideal = 0.5 * (TAU * (k as f64 * f / sr).fract()).sin();
        pe = pe.max((f64::from(v) - ideal).abs());
    }
    println!(
        "10 min real shift ({:.2} s): f start {:.9} end {:.9}, amp {:.6}/{:.6}, max dev from \
         ideal tone at end {:.2e}",
        el.as_secs_f64(),
        ta.freq,
        tb.freq,
        ta.amp,
        tb.amp,
        pe
    );
    assert!((ta.freq - f).abs() < 1e-6 && (tb.freq - f).abs() < 1e-6);
    assert!(pe < 1e-4, "{pe}");
}

#[test]
fn t20_documented_edge_behaviour() {
    let sr = 8000.0;
    let s = BandSpec::default();
    let n = 80_000;
    // Real: content that would cross 0 Hz or sr/2 is removed (no fold-back image).
    let x = sa_gen::multitone(
        sr,
        n,
        &[(300.0, 0.3, 0.0), (2000.0, 0.3, 0.0), (3800.0, 0.3, 0.0)],
    );
    let up = shift(&x, sr, 500.0, &s, &no_progress).unwrap();
    let (_, a) = est(&up, sr, 2500.0, 2.0);
    let (_, a3) = est(&up, sr, 3700.0, 2.0); // 3800 + 500 = 4300 would fold to 3700
    let (_, a1) = est(&up, sr, 800.0, 2.0);
    println!(
        "real +500: kept 2500 {:.4} dB, 800 {:.4} dB, fold image at 3700 {:.1} dB",
        db(a / 0.3),
        db(a1 / 0.3),
        db(a3 / 0.3)
    );
    assert!(db(a / 0.3).abs() < 0.001 && db(a1 / 0.3).abs() < 0.001);
    assert!(db(a3 / 0.3) < -80.0);
    let down = shift(&x, sr, -500.0, &s, &no_progress).unwrap();
    let (_, img) = est(&down, sr, 200.0, 2.0);
    assert!(db(img / 0.3) < -80.0);
    // Complex: wraps around ±sr/2 (documented aliasing).
    let x = sa_gen::complex_tone(sr, n, 3900.0, 0.4);
    let y = shift(&x, sr, 200.0, &s, &no_progress).unwrap();
    let (f, a) = est(&y, sr, -3900.0, 2.0);
    assert!(
        (f + 3900.0).abs() < 1e-6 && db(a / 0.4).abs() < 0.001,
        "{f} {a}"
    );
    // Zero shift is the identity.
    let x = sa_gen::white_noise(10_000, 0.3, true, 2);
    let y = shift(&x, sr, 0.0, &s, &no_progress).unwrap();
    assert_eq!(x, y);
    // Empty signal.
    let e: Samples = Vec::<f32>::new().into();
    assert!(shift(&e, sr, 10.0, &s, &no_progress).unwrap().is_empty());
}

// ------------------------------------------------------------------------- T-15/T-16

#[test]
fn t15_t16_tone_landing() {
    let sr = 8000.0;
    let s = BandSpec::default();
    let (lo, hi, guard) = (1500.0, 2100.0, 37.5);
    for f in [1500.0, 1510.0, 1777.77, 2090.0, 2100.0] {
        let x = sa_gen::multitone(
            sr,
            80_000,
            &[(f, 0.3, 0.4), (3200.0, 0.3, 0.0), (900.0, 0.3, 0.0)],
        );
        let y = translate_down(&x, sr, (lo, hi), guard, false, &s, &no_progress).unwrap();
        let fd = f - lo + guard;
        let (g, a) = est(&y, sr, fd, 2.0);
        let yi = translate_down(&x, sr, (lo, hi), guard, true, &s, &no_progress).unwrap();
        let fi = hi + guard - f;
        let (gi, ai) = est(&yi, sr, fi, 2.0);
        // Out-of-band tones (900 and 3200 Hz) must not appear anywhere: check at their
        // direct/inverted images.
        let (_, o1) = est(&y, sr, 3200.0 - lo + guard, 2.0);
        let (_, o2) = est(&yi, sr, (hi + guard - 900.0).abs(), 2.0);
        println!(
            "f {f}: direct → {g:.9} (exp {fd}) {:.5} dB; inverted → {gi:.9} (exp {fi}) {:.5} \
             dB; out-of-band {:.1}/{:.1} dB",
            db(a / 0.3),
            db(ai / 0.3),
            db(o1 / 0.3),
            db(o2 / 0.3)
        );
        assert!((g - fd).abs() < 1e-6 && (gi - fi).abs() < 1e-6);
        assert!(db(a / 0.3).abs() < 0.01 && db(ai / 0.3).abs() < 0.01);
        assert!(db(o1 / 0.3) < -80.0 && db(o2 / 0.3) < -80.0);
    }
}

/// Coherent RRC matched-filter demodulation at the exact symbol centres
/// `t_k = (k + ½)/Br`: returns the complex symbol estimates `r_k / amp`.
fn demod(
    x: &Samples,
    sr: f64,
    fc: f64,
    baud: f64,
    alpha: f64,
    amp: f64,
    k_range: (usize, usize),
) -> Vec<(f64, f64)> {
    // Complex baseband: real → 2·x·e^{−jωt}; complex → x·e^{−jωt}.
    let bb: Vec<(f64, f64)> = match x {
        Samples::Real(v) => v
            .iter()
            .enumerate()
            .map(|(n, &s)| {
                let ph = -TAU * (n as f64 * fc / sr).fract();
                (2.0 * f64::from(s) * ph.cos(), 2.0 * f64::from(s) * ph.sin())
            })
            .collect(),
        Samples::Complex(v) => v
            .iter()
            .enumerate()
            .map(|(n, s)| {
                let ph = -TAU * (n as f64 * fc / sr).fract();
                let (c, sn) = (ph.cos(), ph.sin());
                (
                    f64::from(s.re) * c - f64::from(s.im) * sn,
                    f64::from(s.re) * sn + f64::from(s.im) * c,
                )
            })
            .collect(),
    };
    let span = 8.0;
    (k_range.0..k_range.1)
        .map(|k| {
            let tc = (k as f64 + 0.5) / baud;
            let n0 = ((tc - span / baud) * sr).ceil().max(0.0) as usize;
            let n1 = (((tc + span / baud) * sr).floor() as usize).min(bb.len() - 1);
            let (mut re, mut im) = (0.0, 0.0);
            for (n, &(a, b)) in bb.iter().enumerate().take(n1 + 1).skip(n0) {
                let w = sa_gen::rrc(n as f64 * baud / sr - k as f64 - 0.5, alpha) * baud / sr;
                re += w * a;
                im += w * b;
            }
            (re / amp, im / amp)
        })
        .collect()
}

/// Reference symbols of `shaped` with the same seed (re-generated with an impulse-free trick:
/// demodulate the clean complex baseband signal and round to the nearest constellation point).
fn evm(est: &[(f64, f64)], c: Constellation, conj: bool) -> f64 {
    let pts: Vec<(f64, f64)> = (0..c.order()).map(|s| c.point(s)).collect();
    let (mut e, mut p) = (0.0, 0.0);
    for &(re, im) in est {
        let (re, im) = if conj { (re, -im) } else { (re, im) };
        let best = pts
            .iter()
            .min_by(|a, b| {
                let da = (a.0 - re).powi(2) + (a.1 - im).powi(2);
                let db = (b.0 - re).powi(2) + (b.1 - im).powi(2);
                da.total_cmp(&db)
            })
            .unwrap();
        e += (best.0 - re).powi(2) + (best.1 - im).powi(2);
        p += best.0.powi(2) + best.1.powi(2);
    }
    (e / p).sqrt()
}

#[test]
fn t15_t16_qpsk_constellation_after_translation() {
    let sr = 8000.0;
    let (baud, alpha, fc, amp) = (600.0, 0.35, 1800.0, 0.4);
    let c = Constellation::Qpsk;
    let n = 120_000;
    let x = sa_gen::shaped(&ShapedParams {
        constellation: c,
        pulse: Pulse::rrc(alpha),
        sample_rate: sr,
        carrier: fc,
        baud,
        len: n,
        amp,
        complex: false,
        seed: 21,
    });
    let nsym = (n as f64 * baud / sr) as usize;
    let k = (40, nsym - 40);
    let s = BandSpec::default();
    // Reference: the original signal.
    let r0 = demod(&x, sr, fc, baud, alpha, amp, k);
    let e0 = evm(&r0, c, false);
    // Band with margin around (1 + α)·Br = 810 Hz; a large guard keeps the 2·fc mixing image
    // of the test demodulator out of the matched filter's band.
    let (lo, hi, guard) = (1380.0, 2220.0, 600.0);
    let y = translate_down(&x, sr, (lo, hi), guard, false, &s, &no_progress).unwrap();
    let r1 = demod(&y, sr, fc - lo + guard, baud, alpha, amp, k);
    let e1 = evm(&r1, c, false);
    let yi = translate_down(&x, sr, (lo, hi), guard, true, &s, &no_progress).unwrap();
    let r2 = demod(&yi, sr, hi + guard - fc, baud, alpha, amp, k);
    let e2 = evm(&r2, c, true);
    // Symbols match one-to-one: direct = original, inverted = conjugate of original.
    let mut same = 0usize;
    let mut conj = 0usize;
    for i in 0..r0.len() {
        let near = |a: (f64, f64), b: (f64, f64)| (a.0 - b.0).hypot(a.1 - b.1) < 0.2;
        same += usize::from(near(r0[i], r1[i]));
        conj += usize::from(near((r0[i].0, -r0[i].1), r2[i]));
    }
    println!(
        "QPSK RRC0.35 Br600 @1800: EVM original {:.3} %, direct {:.3} % (fc' {}), inverted (conj) \
         {:.3} % (fc' {}); symbol matches {same}/{} direct, {conj}/{} inverted",
        100.0 * e0,
        100.0 * e1,
        fc - lo + guard,
        100.0 * e2,
        hi + guard - fc,
        r0.len(),
        r0.len()
    );
    assert!(e0 < 0.01, "reference demod EVM {e0}");
    assert!(e1 < 0.01, "direct EVM {e1}");
    assert!(e2 < 0.01, "inverted EVM {e2}");
    assert_eq!(same, r0.len());
    assert_eq!(conj, r0.len());
    // Inverted output is really conjugated: interpreting it without conjugation fails for QPSK
    // with symbol-by-symbol comparison.
    let unconj = (0..r0.len())
        .filter(|&i| (r0[i].0 - r2[i].0).hypot(r0[i].1 - r2[i].1) < 0.2)
        .count();
    assert!(unconj < r0.len() * 3 / 4, "{unconj}");
}

#[test]
fn t15_complex_qpsk_translation() {
    let sr = 8000.0;
    let (baud, alpha, fc, amp) = (600.0, 0.35, -1500.0, 0.4);
    let c = Constellation::Qpsk;
    let n = 80_000;
    let x = sa_gen::shaped(&ShapedParams {
        constellation: c,
        pulse: Pulse::rrc(alpha),
        sample_rate: sr,
        carrier: fc,
        baud,
        len: n,
        amp,
        complex: true,
        seed: 5,
    });
    let nsym = (n as f64 * baud / sr) as usize;
    let k = (40, nsym - 40);
    let (lo, hi, guard) = (-1920.0, -1080.0, 50.0);
    let s = BandSpec::default();
    let y = translate_down(&x, sr, (lo, hi), guard, false, &s, &no_progress).unwrap();
    let e1 = evm(
        &demod(&y, sr, fc - lo + guard, baud, alpha, amp, k),
        c,
        false,
    );
    let yi = translate_down(&x, sr, (lo, hi), guard, true, &s, &no_progress).unwrap();
    let e2 = evm(
        &demod(&yi, sr, hi + guard - fc, baud, alpha, amp, k),
        c,
        true,
    );
    println!(
        "complex QPSK: EVM direct {:.3} %, inverted {:.3} %",
        100.0 * e1,
        100.0 * e2
    );
    assert!(e1 < 0.01 && e2 < 0.01);
}

// ------------------------------------------------------------------------------ T-17

#[test]
fn t17_inversion_mapping_and_double_inversion() {
    let sr = 8000.0;
    let s = BandSpec::default();
    let (lo, hi) = (1500.0, 2100.0);
    let n = 80_000;
    let tones = [
        (1550.0, 0.2, 0.1),
        (1800.0, 0.2, 0.2),
        (2050.0, 0.2, 0.3),
        (3000.0, 0.2, 0.4),
        (700.0, 0.2, 0.5),
    ];
    let x = sa_gen::multitone(sr, n, &tones);
    let y = invert(&x, sr, Some((lo, hi)), &s, &no_progress).unwrap();
    for &(f, a, _) in &tones {
        let fo = if (lo..=hi).contains(&f) {
            lo + hi - f
        } else {
            f
        };
        let (g, b) = est(&y, sr, fo, 2.0);
        println!(
            "in-band inversion: {f} → {g:.9} (exp {fo}), {:.5} dB",
            db(b / a)
        );
        assert!((g - fo).abs() < 1e-6 && db(b / a).abs() < 0.01);
    }
    // 1550 → 2050 and 2050 → 1550 overlap with the originals, so check 1800 stays, and the
    // non-mirrored ones are gone: 1650 must be empty (no tone mapped there).
    let (_, e) = est(&y, sr, 1650.0, 2.0);
    assert!(db(e / 0.2) < -80.0);
    // Double inversion ≈ identity (in the band interior and outside).
    let z = invert(&y, sr, Some((lo, hi)), &s, &no_progress).unwrap();
    let (xv, zv) = (x.as_real().unwrap(), z.as_real().unwrap());
    let err = xv[n / 4..3 * n / 4]
        .iter()
        .zip(&zv[n / 4..3 * n / 4])
        .map(|(a, b)| f64::from((a - b).abs()))
        .fold(0.0, f64::max);
    println!(
        "double in-band inversion max err {err:.2e} ({:.1} dB re 0.2)",
        db(err / 0.2)
    );
    assert!(db(err / 0.2) < -80.0);
    // Whole spectrum: exact identity twice (real and complex).
    let w1 = invert(&x, sr, None, &s, &no_progress).unwrap();
    let (g, _) = est(&w1, sr, 4000.0 - 1800.0, 2.0);
    assert!((g - 2200.0).abs() < 1e-6);
    assert_eq!(invert(&w1, sr, None, &s, &no_progress).unwrap(), x);
    let xc = sa_gen::white_noise(30_000, 0.3, true, 9);
    let w1 = invert(&xc, sr, None, &s, &no_progress).unwrap();
    assert_eq!(invert(&w1, sr, None, &s, &no_progress).unwrap(), xc);
    // Complex in-band, asymmetric band across 0 Hz.
    let xc = sa_gen::complex_tone(sr, n, -300.0, 0.3);
    let y = invert(&xc, sr, Some((-500.0, 900.0)), &s, &no_progress).unwrap();
    let (g, b) = est(&y, sr, 700.0, 2.0);
    assert!(
        (g - 700.0).abs() < 1e-6 && db(b / 0.3).abs() < 0.01,
        "{g} {b}"
    );
    let z = invert(&y, sr, Some((-500.0, 900.0)), &s, &no_progress).unwrap();
    let (g, b) = est(&z, sr, -300.0, 2.0);
    assert!((g + 300.0).abs() < 1e-6 && db(b / 0.3).abs() < 0.01);
}

#[test]
fn t17_in_band_inversion_leaves_outside_untouched_on_noise() {
    // Out-of-band content passes unchanged; check via a band filter outside the band.
    let sr = 8000.0;
    let s = BandSpec::default();
    let x = sa_gen::white_noise(120_000, 0.3, false, 13);
    let y = invert(&x, sr, Some((1500.0, 2100.0)), &s, &no_progress).unwrap();
    let w = s.transition(sr);
    let fa = filter_band(&x, sr, (2100.0 + 2.0 * w, 3900.0), true, &s, &no_progress).unwrap();
    let fb = filter_band(&y, sr, (2100.0 + 2.0 * w, 3900.0), true, &s, &no_progress).unwrap();
    let (a, b) = (fa.as_real().unwrap(), fb.as_real().unwrap());
    let err = a[30_000..90_000]
        .iter()
        .zip(&b[30_000..90_000])
        .map(|(p, q)| f64::from((p - q).abs()))
        .fold(0.0, f64::max);
    println!(
        "outside-band difference after in-band inversion: {:.1} dB re rms",
        db(err / 0.3)
    );
    assert!(db(err / 0.3) < -80.0);
}
