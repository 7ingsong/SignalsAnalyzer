//! M2 tester: T-3 Filter / T-4 Remove band / T-5 Remove rectangle.
//!
//! The band filters are measured through their impulse response: `filter_band` applied to a
//! unit impulse in the middle of a long zero signal returns the zero-phase taps centred on the
//! impulse, whose DTFT is the exact frequency response. This sweeps the response densely
//! (≈ 0.03 Hz grid) over 0..sr/2 (real) or −sr/2..sr/2 (complex), and at the exact marker
//! frequencies.

use rustfft::FftPlanner;
use rustfft::num_complex::Complex;
use sa_core::{Complex32, Samples};
use sa_dsp::measure::tone;
use sa_dsp::no_progress;
use sa_dsp::spectral::{BandSpec, filter_band, remove_rect};

type C64 = Complex<f64>;

fn db(x: f64) -> f64 {
    20.0 * x.max(1e-30).log10()
}

/// Impulse response of `filter_band` (centred at index `len/2`), as complex f64.
fn impulse_response(
    sr: f64,
    band: (f64, f64),
    keep: bool,
    spec: &BandSpec,
    complex: bool,
    len: usize,
) -> Vec<C64> {
    let c = len / 2;
    let x: Samples = if complex {
        let mut v = vec![Complex32::new(0.0, 0.0); len];
        v[c] = Complex32::new(1.0, 0.0);
        v.into()
    } else {
        let mut v = vec![0.0f32; len];
        v[c] = 1.0;
        v.into()
    };
    let y = filter_band(&x, sr, band, keep, spec, &no_progress).unwrap();
    assert_eq!(y.len(), len);
    match &y {
        Samples::Real(v) => v.iter().map(|&s| C64::new(f64::from(s), 0.0)).collect(),
        Samples::Complex(v) => v
            .iter()
            .map(|s| C64::new(f64::from(s.re), f64::from(s.im)))
            .collect(),
    }
}

/// Dense frequency response: `(freq_hz, H)` on a grid of `grid` points over `[−sr/2, sr/2)`.
fn response_grid(h: &[C64], sr: f64, grid: usize) -> Vec<(f64, C64)> {
    let c = h.len() / 2;
    let mut buf = vec![C64::new(0.0, 0.0); grid];
    for (n, &v) in h.iter().enumerate() {
        let k = (n as isize - c as isize).rem_euclid(grid as isize) as usize;
        buf[k] += v;
    }
    FftPlanner::<f64>::new()
        .plan_fft_forward(grid)
        .process(&mut buf);
    (0..grid)
        .map(|k| {
            let f = if k < grid / 2 {
                k as f64 * sr / grid as f64
            } else {
                (k as f64 - grid as f64) * sr / grid as f64
            };
            (f, buf[k])
        })
        .collect()
}

/// Exact response at `f` Hz.
fn response_at(h: &[C64], sr: f64, f: f64) -> C64 {
    let c = h.len() / 2;
    h.iter()
        .enumerate()
        .map(|(n, &v)| {
            v * C64::from_polar(1.0, -std::f64::consts::TAU * f * (n as f64 - c as f64) / sr)
        })
        .sum()
}

/// Distance (Hz) of `f` from the band (0 inside).
fn dist(f: f64, lo: f64, hi: f64) -> f64 {
    if f < lo {
        lo - f
    } else if f > hi {
        f - hi
    } else {
        0.0
    }
}

struct Sweep {
    /// Max |gain dB| inside [lo, hi] (grid + exact edges).
    pass_db: f64,
    /// Max gain dB farther than `w` from the band.
    stop_db: f64,
    /// Transition width used.
    w: f64,
    taps_nonzero: usize,
}

fn sweep(sr: f64, band: (f64, f64), complex: bool, spec: &BandSpec, len: usize) -> Sweep {
    let h = impulse_response(sr, band, true, spec, complex, len);
    let (lo, hi) = band;
    let w = spec.transition(sr);
    let grid = (4 * len).next_power_of_two();
    let mut pass_db = 0.0f64;
    let mut stop_db = f64::NEG_INFINITY;
    for (f, v) in response_grid(&h, sr, grid) {
        // Real signals: the band is applied to |f|.
        let fe = if complex { f } else { f.abs() };
        let g = db(v.norm());
        if fe >= lo && fe <= hi {
            pass_db = pass_db.max(g.abs());
        } else if dist(fe, lo, hi) >= w {
            stop_db = stop_db.max(g);
        }
    }
    for f in [lo, hi, lo + 1e-3, hi - 1e-3] {
        let v = response_at(&h, sr, if complex { f } else { f.abs() });
        pass_db = pass_db.max(db(v.norm()).abs());
    }
    let peak = h.iter().map(|v| v.norm()).fold(0.0, f64::max);
    let taps_nonzero = h.iter().filter(|v| v.norm() > 1e-9 * peak).count();
    Sweep {
        pass_db,
        stop_db,
        w,
        taps_nonzero,
    }
}

fn check(name: &str, s: &Sweep) {
    println!(
        "{name}: passband max |dev| {:.6} dB, stopband (≥ w = {:.3} Hz away) max {:.1} dB, \
         {} nonzero taps",
        s.pass_db, s.w, s.stop_db, s.taps_nonzero
    );
    assert!(
        s.pass_db < 0.01,
        "{name}: passband deviation {} dB",
        s.pass_db
    );
    assert!(s.stop_db < -80.0, "{name}: stopband {} dB", s.stop_db);
}

#[test]
fn t3_response_real_default_band() {
    let s = sweep(
        8000.0,
        (1500.0, 2100.0),
        false,
        &BandSpec::default(),
        1 << 16,
    );
    check("real 8k 1500-2100", &s);
}

#[test]
fn t3_response_real_narrow_10hz_band() {
    let s = sweep(
        8000.0,
        (1000.0, 1010.0),
        false,
        &BandSpec::default(),
        1 << 16,
    );
    check("real 8k 1000-1010", &s);
    // A 10 Hz wide band at 48 kHz (default transition 46.9 Hz is wider than the band).
    let s = sweep(
        48_000.0,
        (12_000.0, 12_010.0),
        false,
        &BandSpec::default(),
        1 << 16,
    );
    check("real 48k 12000-12010", &s);
}

#[test]
fn t3_response_band_touching_zero_and_nyquist() {
    let s = sweep(8000.0, (0.0, 500.0), false, &BandSpec::default(), 1 << 16);
    check("real 8k 0-500", &s);
    let s = sweep(
        8000.0,
        (3500.0, 4000.0),
        false,
        &BandSpec::default(),
        1 << 16,
    );
    check("real 8k 3500-4000", &s);
}

#[test]
fn t3_response_complex_asymmetric_band() {
    let s = sweep(
        8000.0,
        (-1000.0, 300.0),
        true,
        &BandSpec::default(),
        1 << 16,
    );
    check("complex 8k -1000..300", &s);
    let s = sweep(
        8000.0,
        (-3100.0, -3000.0),
        true,
        &BandSpec::default(),
        1 << 16,
    );
    check("complex 8k -3100..-3000", &s);
}

#[test]
fn t3_response_complex_band_touching_half_sr() {
    // An I/Q band touching +sr/2: on the circle +sr/2 ≡ −sr/2, so the region just above −sr/2
    // is adjacent to the band. Sensible behaviour: flat up to the markers, stop ≥ w away on
    // the circle.
    let sr = 8000.0;
    let spec = BandSpec::default();
    let h = impulse_response(sr, (3000.0, 4000.0), true, &spec, true, 1 << 16);
    let w = spec.transition(sr);
    let mut pass = 0.0f64;
    let mut stop = f64::NEG_INFINITY;
    let mut worst = Vec::new();
    for (f, v) in response_grid(&h, sr, 1 << 18) {
        let g = db(v.norm());
        // circular distance from the band [3000, 4000]
        let d = if f >= 3000.0 {
            0.0
        } else {
            (3000.0 - f).min(f + 4000.0)
        };
        if d == 0.0 {
            if g.abs() > 0.01 {
                worst.push((f, g));
            }
            pass = pass.max(g.abs());
        } else if d >= w {
            stop = stop.max(g);
        }
    }
    println!("complex 8k 3000..4000 (touching +sr/2): passband {pass:.6} dB, stop {stop:.1} dB");
    if let (Some(a), Some(b)) = (worst.first(), worst.last()) {
        println!(
            "  passband deviation > 0.01 dB from {:.3} Hz ({:.3} dB) to {:.3} Hz ({:.3} dB), {} grid points",
            a.0,
            a.1,
            b.0,
            b.1,
            worst.len()
        );
    }
    assert!(pass < 0.01, "passband up to +sr/2: {pass} dB");
    assert!(stop < -80.0, "stopband: {stop} dB");
}

#[test]
fn t3_t4_are_complementary() {
    let sr = 8000.0;
    let spec = BandSpec::default();
    for complex in [false, true] {
        let band = if complex {
            (-1200.0, 700.0)
        } else {
            (1500.0, 2100.0)
        };
        let len = 1 << 16;
        let hf = impulse_response(sr, band, true, &spec, complex, len);
        let hr = impulse_response(sr, band, false, &spec, complex, len);
        let mut err = 0.0f64;
        for n in 0..len {
            let d = if n == len / 2 { 1.0 } else { 0.0 };
            err = err.max((hf[n] + hr[n] - C64::new(d, 0.0)).norm());
        }
        println!("complex={complex}: max |h_filter + h_remove − δ| = {err:.3e}");
        assert!(err < 1e-6, "{err}");
        // On noise: filter(x) + remove(x) == x.
        let x = sa_gen::white_noise(100_000, 0.3, complex, 7);
        let a = filter_band(&x, sr, band, true, &spec, &no_progress).unwrap();
        let b = filter_band(&x, sr, band, false, &spec, &no_progress).unwrap();
        let e = match (&x, &a, &b) {
            (Samples::Real(x), Samples::Real(a), Samples::Real(b)) => x
                .iter()
                .zip(a.iter())
                .zip(b.iter())
                .map(|((x, a), b)| f64::from((a + b - x).abs()))
                .fold(0.0, f64::max),
            (Samples::Complex(x), Samples::Complex(a), Samples::Complex(b)) => x
                .iter()
                .zip(a.iter())
                .zip(b.iter())
                .map(|((x, a), b)| f64::from((a + b - x).norm()))
                .fold(0.0, f64::max),
            _ => panic!("kind changed"),
        };
        println!("complex={complex}: max |filter + remove − x| on noise (rms 0.3) = {e:.3e}");
        assert!(e < 1e-5, "{e}");
    }
}

#[test]
fn t3_real_response_is_zero_phase_and_symmetric() {
    let sr = 8000.0;
    let h = impulse_response(
        sr,
        (1500.0, 2100.0),
        true,
        &BandSpec::default(),
        false,
        1 << 16,
    );
    let c = h.len() / 2;
    let mut asym = 0.0f64;
    for k in 1..c {
        asym = asym.max((h[c + k] - h[c - k]).norm());
    }
    println!("real filter taps asymmetry: {asym:.3e}");
    assert!(asym < 1e-7, "{asym}");
    // Response real and equal at ±f.
    for f in [1500.0, 1800.0, 2100.0, 1490.0] {
        let p = response_at(&h, sr, f);
        let m = response_at(&h, sr, -f);
        assert!((p - m).norm() < 1e-9 && p.im.abs() < 1e-7, "{f}: {p} {m}");
    }
}

#[test]
fn t3_tone_sweep_through_the_filter() {
    // Real tones on the markers, inside, and ≥ w outside, measured on the output.
    let sr = 8000.0;
    let spec = BandSpec::default();
    let w = spec.transition(sr);
    let (lo, hi) = (1500.0, 2100.0);
    let n = 120_000;
    let mut worst_pass = 0.0f64;
    let mut worst_stop = f64::NEG_INFINITY;
    for f in [
        lo,
        lo + 0.5,
        1777.7,
        hi - 0.5,
        hi,
        lo - w,
        lo - 2.0 * w,
        hi + w,
        hi + 3.0 * w,
        100.0,
        3900.0,
    ] {
        let x = sa_gen::tone(sr, n, f, 0.5, 0.3);
        let y = filter_band(&x, sr, (lo, hi), true, &spec, &no_progress).unwrap();
        let mid: Samples = y.as_real().unwrap()[n / 4..3 * n / 4].to_vec().into();
        let a = db(tone(&mid, sr, f - 0.2, f + 0.2).unwrap().amp / 0.5);
        if (lo..=hi).contains(&f) {
            worst_pass = worst_pass.max(a.abs());
        } else {
            worst_stop = worst_stop.max(a);
        }
    }
    println!("tone sweep: passband {worst_pass:.6} dB, stopband {worst_stop:.1} dB");
    assert!(worst_pass < 0.01);
    assert!(worst_stop < -80.0);
}

#[test]
fn t3_edge_transient_length() {
    let sr = 8000.0;
    let spec = BandSpec::default();
    let taps = spec.taps(sr);
    let n = 80_000;
    let x = sa_gen::tone(sr, n, 1800.0, 0.5, 0.0);
    let y = filter_band(&x, sr, (1500.0, 2100.0), true, &spec, &no_progress).unwrap();
    let (xv, yv) = (x.as_real().unwrap(), y.as_real().unwrap());
    let err: Vec<f64> = xv
        .iter()
        .zip(yv)
        .map(|(a, b)| f64::from((a - b).abs()) / 0.5)
        .collect();
    // Effective transient: last sample from the start where the error exceeds −60 dB.
    let lim = 1e-3;
    let head = err[..n / 2]
        .iter()
        .rposition(|&e| e > lim)
        .map_or(0, |i| i + 1);
    let tail = err[n / 2..]
        .iter()
        .position(|&e| e > lim)
        .map_or(0, |i| n / 2 - i);
    println!(
        "taps {taps} (half {} = {:.3} s); transient > −60 dB: head {head} samples ({:.3} s), \
         tail {tail} samples",
        taps / 2,
        (taps / 2) as f64 / sr,
        head as f64 / sr
    );
    // Beyond half the filter length from the edges the output equals the input tone.
    let core = err[taps / 2..n - taps / 2]
        .iter()
        .copied()
        .fold(0.0, f64::max);
    println!("max error beyond N/2 from edges: {:.2} dB", db(core));
    assert!(core < 2e-4, "{core}");
    assert!(head <= taps / 2 + 1 && tail <= taps / 2 + 1);
}

#[test]
fn t3_short_and_empty_signals() {
    let sr = 8000.0;
    let spec = BandSpec::default();
    for len in [0usize, 1, 2, 100, 1001] {
        let x = sa_gen::tone(sr, len, 1800.0, 0.5, 0.0);
        let y = filter_band(&x, sr, (1500.0, 2100.0), true, &spec, &no_progress).unwrap();
        assert_eq!(y.len(), len);
        assert!(y.as_real().unwrap().iter().all(|v| v.is_finite()));
        let xc = sa_gen::complex_tone(sr, len, 1800.0, 0.5);
        let y = filter_band(&xc, sr, (1500.0, 2100.0), false, &spec, &no_progress).unwrap();
        assert_eq!(y.len(), len);
        let y = remove_rect(&xc, sr, (0, len), (1500.0, 2100.0), 3, &spec, &no_progress).unwrap();
        assert_eq!(y.len(), len);
    }
    // DC-only and silence.
    let x: Samples = vec![0.25f32; 50_000].into();
    let y = filter_band(&x, sr, (0.0, 100.0), true, &spec, &no_progress).unwrap();
    let mid = &y.as_real().unwrap()[20_000..30_000];
    assert!(mid.iter().all(|v| (v - 0.25).abs() < 1e-4));
    let y = filter_band(&x, sr, (1000.0, 2000.0), true, &spec, &no_progress).unwrap();
    let mid = &y.as_real().unwrap()[20_000..30_000];
    assert!(mid.iter().all(|v| v.abs() < 1e-5));
    let z: Samples = vec![0.0f32; 10_000].into();
    let y = filter_band(&z, sr, (1000.0, 2000.0), true, &spec, &no_progress).unwrap();
    assert!(y.as_real().unwrap().iter().all(|&v| v == 0.0));
}

// ---------------------------------------------------------------- T-5 Remove rectangle

/// Energy of the band `band` of `x` over samples `[a, b)` (via a high-order band filter of the
/// whole signal).
fn band_energy(x: &Samples, sr: f64, band: (f64, f64), a: usize, b: usize) -> f64 {
    let y = filter_band(x, sr, band, true, &BandSpec::default(), &no_progress).unwrap();
    match &y {
        Samples::Real(v) => v[a..b].iter().map(|s| f64::from(*s).powi(2)).sum(),
        Samples::Complex(v) => v[a..b].iter().map(|s| f64::from(s.norm_sqr())).sum(),
    }
}

#[test]
fn t5_remove_rect_energy_drop_and_bit_exact_outside() {
    let sr = 8000.0;
    let spec = BandSpec::default();
    let band = (1500.0, 2100.0);
    let n = 200_000;
    let taps = spec.taps(sr);
    for complex in [false, true] {
        let x = sa_gen::add_awgn(
            &if complex {
                sa_gen::complex_tone(sr, n, 1800.0, 0.3)
            } else {
                sa_gen::tone(sr, n, 1800.0, 0.3, 0.0)
            },
            10.0,
            11,
        );
        let (a, b, fade) = (60_000usize, 140_000usize, 40usize);
        let y = remove_rect(&x, sr, (a, b), band, fade, &spec, &no_progress).unwrap();
        // Bit-exact outside [a − fade, b + fade).
        match (&x, &y) {
            (Samples::Real(xv), Samples::Real(yv)) => {
                assert_eq!(&xv[..a - fade], &yv[..a - fade]);
                assert_eq!(&xv[b + fade..], &yv[b + fade..]);
            }
            (Samples::Complex(xv), Samples::Complex(yv)) => {
                assert_eq!(&xv[..a - fade], &yv[..a - fade]);
                assert_eq!(&xv[b + fade..], &yv[b + fade..]);
            }
            _ => panic!("kind changed"),
        }
        // Inside V×H: band energy ≥ 60 dB down (measured away from the time edges by the
        // measuring filter's half length).
        // The measuring band is shrunk by one transition width so that its own skirts lie
        // inside the removed band.
        let m = taps / 2 + 1;
        let w = spec.transition(sr);
        let inner = (band.0 + w, band.1 - w);
        let e0 = band_energy(&x, sr, inner, a + m, b - m);
        let e1 = band_energy(&y, sr, inner, a + m, b - m);
        let drop = 10.0 * (e1 / e0).log10();
        // Outside H inside V: energy unchanged.
        let o0 = band_energy(&x, sr, (2500.0, 3500.0), a + m, b - m);
        let o1 = band_energy(&y, sr, (2500.0, 3500.0), a + m, b - m);
        let keep = 10.0 * (o1 / o0).log10();
        println!(
            "complex={complex}: in-rectangle band energy {drop:.1} dB, out-of-band {keep:.5} dB"
        );
        assert!(drop < -60.0, "{drop}");
        assert!(keep.abs() < 0.01, "{keep}");
    }
}

#[test]
fn t5_remove_rect_touching_signal_edges() {
    let sr = 8000.0;
    let spec = BandSpec::default();
    let n = 50_000;
    let x = sa_gen::multitone(sr, n, &[(1800.0, 0.3, 0.0), (3000.0, 0.3, 0.0)]);
    // From the very start, and up to the very end, fade larger than the remaining room.
    let y = remove_rect(
        &x,
        sr,
        (0, 20_000),
        (1500.0, 2100.0),
        400,
        &spec,
        &no_progress,
    )
    .unwrap();
    assert_eq!(
        &x.as_real().unwrap()[20_400..],
        &y.as_real().unwrap()[20_400..]
    );
    let y = remove_rect(
        &x,
        sr,
        (30_000, n),
        (1500.0, 2100.0),
        400,
        &spec,
        &no_progress,
    )
    .unwrap();
    assert_eq!(
        &x.as_real().unwrap()[..29_600],
        &y.as_real().unwrap()[..29_600]
    );
    // End beyond the signal and reversed order are clamped/normalized.
    let y2 = remove_rect(
        &x,
        sr,
        (n + 1000, 30_000),
        (2100.0, 1500.0),
        400,
        &spec,
        &no_progress,
    )
    .unwrap();
    assert_eq!(y.as_real().unwrap(), y2.as_real().unwrap());
    // Zero-length range → identity.
    let y = remove_rect(
        &x,
        sr,
        (25_000, 25_000),
        (1500.0, 2100.0),
        0,
        &spec,
        &no_progress,
    )
    .unwrap();
    assert_eq!(x.as_real().unwrap(), y.as_real().unwrap());
}
