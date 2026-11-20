//! Golden accuracy tests for `sa-gen` (the synthetic ground truth used by every later golden
//! test, §14): tone frequency/amplitude, AWGN SNR, PSK symbol timing with fractional baud,
//! determinism by seed.

use std::f64::consts::{PI, TAU};

use sa_core::{Complex32, Samples};
use sa_gen::{Psk, PskParams, add_awgn, complex_tone, multitone, power, psk, tone, white_noise};

// ---------------------------------------------------------------------------------------------
// Independent frequency estimator: Hann-windowed DTFT evaluated at arbitrary frequencies, coarse
// scan + iterated three-point parabolic interpolation on |X(f)| (no FFT).

struct Dtft {
    x: Vec<(f64, f64)>,
    sr: f64,
}

impl Dtft {
    fn new(s: &Samples, sr: f64) -> Dtft {
        let n = s.len();
        let w = |i: usize| 0.5 - 0.5 * (TAU * i as f64 / n as f64).cos();
        let x = match s {
            Samples::Real(v) => v
                .iter()
                .enumerate()
                .map(|(i, &a)| (f64::from(a) * w(i), 0.0))
                .collect(),
            Samples::Complex(v) => v
                .iter()
                .enumerate()
                .map(|(i, c)| (f64::from(c.re) * w(i), f64::from(c.im) * w(i)))
                .collect(),
        };
        Dtft { x, sr }
    }

    /// |X(f)| using a phasor recurrence (renormalized every 1024 steps).
    fn mag(&self, f: f64) -> f64 {
        let dw = -TAU * f / self.sr;
        let (ds, dc) = dw.sin_cos();
        let (mut pr, mut pi) = (1.0f64, 0.0f64);
        let (mut re, mut im) = (0.0, 0.0);
        for (n, &(a, b)) in self.x.iter().enumerate() {
            re += a * pr - b * pi;
            im += a * pi + b * pr;
            let npr = pr * dc - pi * ds;
            pi = pr * ds + pi * dc;
            pr = npr;
            if n % 1024 == 1023 {
                let (s, c) = (dw * (n + 1) as f64).sin_cos();
                pr = c;
                pi = s;
            }
        }
        (re * re + im * im).sqrt()
    }

    fn bin(&self) -> f64 {
        self.sr / self.x.len() as f64
    }

    /// Peak frequency in `[lo, hi]`.
    fn peak(&self, lo: f64, hi: f64) -> f64 {
        let step = self.bin() / 2.0;
        let mut best = (f64::MIN, lo);
        let mut f = lo;
        while f <= hi {
            let m = self.mag(f);
            if m > best.0 {
                best = (m, f);
            }
            f += step;
        }
        let mut f0 = best.1;
        let mut d = step;
        for _ in 0..6 {
            let (a, b, c) = (self.mag(f0 - d), self.mag(f0), self.mag(f0 + d));
            let den = a - 2.0 * b + c;
            if den < 0.0 {
                let p = 0.5 * (a - c) / den;
                f0 += p.clamp(-1.0, 1.0) * d;
            }
            d /= 4.0;
        }
        f0
    }
}

/// Coherent gain of the Hann window: Σw = N/2. A real sine of amplitude A gives |X| = A·N/4.
fn amp_from_peak(m: f64, n: usize, complex: bool) -> f64 {
    if complex {
        m / (n as f64 / 2.0)
    } else {
        m / (n as f64 / 4.0)
    }
}

#[test]
fn tone_fractional_frequency_within_0_01_hz() {
    // Target: 0.01 Hz for fractional frequencies (Measurement of Freq needs 0.1 Hz).
    let sr = 8000.0;
    let n = 80_000; // 10 s → bin 0.1 Hz
    let mut worst: f64 = 0.0;
    for &(f, amp, ph) in &[
        (1234.567, 0.5, 0.0),
        (10.013, 0.9, 1.0),
        (3876.0019, 0.25, -2.0),
        (2000.005, 1.0, 0.3),
    ] {
        let s = tone(sr, n, f, amp, ph);
        assert_eq!(s.len(), n);
        let v = s.as_real().unwrap();
        assert!(
            (f64::from(v[0]) - amp * f64::sin(ph)).abs() < 1e-6,
            "initial phase"
        );
        let d = Dtft::new(&s, sr);
        let est = d.peak(f - 2.0, f + 2.0);
        let err = (est - f).abs();
        worst = worst.max(err);
        assert!(err < 0.01, "tone {f}: estimated {est}, error {err} Hz");
        let a = amp_from_peak(d.mag(est), n, false);
        assert!(
            (a - amp).abs() / amp < 1e-3,
            "tone {f}: amplitude {a} vs {amp}"
        );
    }
    println!("tone frequency worst error: {worst:.3e} Hz (target 0.01 Hz)");
    // Negative control: the estimator resolves a 0.02 Hz offset (it is not just echoing the
    // search centre).
    let s = tone(sr, n, 1234.587, 0.5, 0.0);
    let est = Dtft::new(&s, sr).peak(1234.567 - 2.0, 1234.567 + 2.0);
    assert!((est - 1234.587).abs() < 0.001, "control: {est}");
}

#[test]
fn tone_frequency_in_noise() {
    // 1234.567 Hz at 10 dB and 0 dB SNR (full-band), 10 s @ 8 kHz.
    let sr = 8000.0;
    let n = 80_000;
    let f = 1234.567;
    let clean = tone(sr, n, f, 0.5, 0.0);
    for snr in [10.0, 0.0] {
        let s = add_awgn(&clean, snr, 99);
        let est = Dtft::new(&s, sr).peak(f - 2.0, f + 2.0);
        let err = (est - f).abs();
        println!("tone in noise SNR {snr} dB: error {err:.3e} Hz");
        assert!(err < 0.01, "SNR {snr}: estimated {est}");
    }
}

#[test]
fn complex_tone_fractional_frequencies() {
    let sr = 8000.0;
    let n = 80_000;
    for f in [-1234.567, 1234.567, -3999.1, 0.037] {
        let s = complex_tone(sr, n, f, 0.7);
        let d = Dtft::new(&s, sr);
        let est = d.peak(f - 2.0, f + 2.0);
        assert!((est - f).abs() < 0.01, "complex tone {f}: {est}");
        // No image: the mirrored frequency is ≥ 60 dB down.
        if f.abs() > 10.0 {
            let img = d.mag(-f);
            assert!(img < d.mag(est) * 1e-3, "complex tone {f} has an image");
        }
        let a = amp_from_peak(d.mag(est), n, true);
        assert!((a - 0.7).abs() < 1e-3, "{a}");
        // Constant envelope.
        for c in s.as_complex().unwrap().iter().step_by(997) {
            assert!((c.norm() - 0.7).abs() < 1e-5);
        }
    }
    // High sample rate: 1 MS/s, 1 s → bin 1 Hz.
    let sr = 1.0e6;
    let f = 123_456.78;
    let s = complex_tone(sr, 1_000_000, f, 1.0);
    let est = Dtft::new(&s, sr).peak(f - 3.0, f + 3.0);
    println!("1 MS/s complex tone: error {:.3e} Hz", (est - f).abs());
    assert!((est - f).abs() < 0.01, "{est}");
}

#[test]
fn multitone_frequencies_and_amplitudes() {
    let sr = 8000.0;
    let n = 40_000;
    let tones = [(500.25, 0.2, 0.0), (1500.75, 0.6, 1.0), (2777.7, 0.1, 2.0)];
    let s = multitone(sr, n, &tones);
    let d = Dtft::new(&s, sr);
    for &(f, a, _) in &tones {
        let est = d.peak(f - 3.0, f + 3.0);
        assert!((est - f).abs() < 0.01, "{f}: {est}");
        let am = amp_from_peak(d.mag(est), n, false);
        assert!((am - a).abs() / a < 2e-3, "{f}: amp {am} vs {a}");
    }
    let expected_power: f64 = tones.iter().map(|t| t.1 * t.1 / 2.0).sum();
    assert!((power(&s) - expected_power).abs() / expected_power < 1e-3);
}

// ---------------------------------------------------------------------------------------------
// AWGN.

fn diff(a: &Samples, b: &Samples) -> Samples {
    match (a, b) {
        (Samples::Real(a), Samples::Real(b)) => a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| y - x)
            .collect::<Vec<f32>>()
            .into(),
        (Samples::Complex(a), Samples::Complex(b)) => a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| y - x)
            .collect::<Vec<Complex32>>()
            .into(),
        _ => panic!("kind mismatch"),
    }
}

#[test]
fn awgn_snr_within_0_2_db() {
    let sr = 48_000.0;
    let n = 200_000;
    let signals: Vec<(&str, Samples)> = vec![
        ("real tone", tone(sr, n, 1234.5, 0.3, 0.0)),
        ("complex tone", complex_tone(sr, n, -7000.25, 0.3)),
        (
            "real bpsk",
            psk(&PskParams {
                modulation: Psk::Bpsk,
                sample_rate: sr,
                carrier: 6000.0,
                baud: 2400.5,
                len: n,
                amp: 0.8,
                complex: false,
                seed: 4,
            }),
        ),
        (
            "complex qpsk",
            psk(&PskParams {
                modulation: Psk::Qpsk,
                sample_rate: sr,
                carrier: -3000.0,
                baud: 1200.0,
                len: n,
                amp: 0.05,
                complex: true,
                seed: 4,
            }),
        ),
    ];
    let mut worst: f64 = 0.0;
    for (name, clean) in &signals {
        for snr in [-10.0, 0.0, 10.0, 30.0] {
            for seed in [1u64, 2, 3] {
                let noisy = add_awgn(clean, snr, seed);
                assert_eq!(noisy.kind(), clean.kind(), "{name}");
                assert_eq!(noisy.len(), clean.len());
                let noise = diff(clean, &noisy);
                let measured = 10.0 * (power(clean) / power(&noise)).log10();
                let err = (measured - snr).abs();
                worst = worst.max(err);
                assert!(
                    err < 0.2,
                    "{name} SNR {snr} seed {seed}: measured {measured:.3} dB"
                );
                // Noise statistics: zero mean, white (lag-1 autocorrelation ≈ 0), and for complex
                // signals balanced and uncorrelated I/Q.
                let (mean, r1, iq) = noise_stats(&noise);
                assert!(mean.abs() < 0.01, "{name}: noise mean {mean}");
                assert!(r1.abs() < 0.02, "{name}: lag-1 correlation {r1}");
                if let Some((bal, corr)) = iq {
                    assert!((bal - 1.0).abs() < 0.03, "{name}: I/Q power ratio {bal}");
                    assert!(corr.abs() < 0.02, "{name}: I/Q correlation {corr}");
                }
            }
        }
    }
    println!("AWGN worst SNR error: {worst:.4} dB (target 0.2 dB)");
}

/// (normalized mean, lag-1 autocorrelation coefficient, Some((P_I/P_Q, corr(I,Q))) for complex)
fn noise_stats(s: &Samples) -> (f64, f64, Option<(f64, f64)>) {
    match s {
        Samples::Real(v) => {
            let x: Vec<f64> = v.iter().map(|&a| f64::from(a)).collect();
            let p = x.iter().map(|a| a * a).sum::<f64>();
            let mean = x.iter().sum::<f64>() / x.len() as f64 / (p / x.len() as f64).sqrt();
            let r1 = x.windows(2).map(|w| w[0] * w[1]).sum::<f64>() / p;
            (mean, r1, None)
        }
        Samples::Complex(v) => {
            let re: Vec<f64> = v.iter().map(|c| f64::from(c.re)).collect();
            let im: Vec<f64> = v.iter().map(|c| f64::from(c.im)).collect();
            let pr = re.iter().map(|a| a * a).sum::<f64>();
            let pi = im.iter().map(|a| a * a).sum::<f64>();
            let mean = re.iter().sum::<f64>() / re.len() as f64 / (pr / re.len() as f64).sqrt();
            let r1 = re.windows(2).map(|w| w[0] * w[1]).sum::<f64>() / pr;
            let corr = re.iter().zip(&im).map(|(a, b)| a * b).sum::<f64>() / (pr * pi).sqrt();
            (mean, r1, Some((pr / pi, corr)))
        }
    }
}

#[test]
fn awgn_degenerate_inputs() {
    // Empty and silent signals: no NaN, no panic.
    let e: Samples = Vec::<f32>::new().into();
    assert!(add_awgn(&e, 10.0, 1).is_empty());
    let z: Samples = vec![0.0f32; 100].into();
    let out = add_awgn(&z, 10.0, 1);
    assert!(out.as_real().unwrap().iter().all(|v| v.is_finite()));
    let zc: Samples = vec![Complex32::new(0.0, 0.0); 100].into();
    let out = add_awgn(&zc, -10.0, 1);
    assert!(
        out.as_complex()
            .unwrap()
            .iter()
            .all(|v| v.re.is_finite() && v.im.is_finite())
    );
    assert!(white_noise(0, 1.0, true, 1).is_empty());
}

// ---------------------------------------------------------------------------------------------
// PSK symbol timing.

/// Reference symbol index of sample `i` for SR = `sr_num/sr_den`, Br = `br_num/br_den`, in exact
/// integer arithmetic: floor(i · Br / SR).
fn ref_symbol(i: u64, br_num: u64, br_den: u64, sr: u64) -> u64 {
    (u128::from(i) * u128::from(br_num) / (u128::from(br_den) * u128::from(sr))) as u64
}

/// Recover per-sample phase (rad, in [0, 2π)) of a complex PSK signal after removing the carrier.
fn baseband_phase(s: &Samples, sr: f64, carrier: f64) -> Vec<f64> {
    s.as_complex()
        .unwrap()
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let th = -TAU * carrier * i as f64 / sr;
            let (sn, cs) = th.sin_cos();
            let re = f64::from(c.re) * cs - f64::from(c.im) * sn;
            let im = f64::from(c.re) * sn + f64::from(c.im) * cs;
            im.atan2(re).rem_euclid(TAU)
        })
        .collect()
}

fn nearest_point(ph: f64, m: Psk) -> (u32, f64) {
    let (order, offset) = match m {
        Psk::Bpsk => (2u32, 0.0),
        Psk::Qpsk => (4, PI / 4.0),
    };
    let step = TAU / f64::from(order);
    let k = ((ph - offset) / step).round().rem_euclid(f64::from(order)) as u32;
    let ideal = offset + step * f64::from(k);
    let mut e = (ph - ideal).rem_euclid(TAU);
    if e > PI {
        e -= TAU;
    }
    (k, e.abs())
}

/// Check that the sample-level symbol sequence matches exact rational timing over the whole
/// signal. Returns (symbols, transitions).
fn check_timing(p: &PskParams, br: (u64, u64), sr_int: u64) -> (u64, u64) {
    let s = psk(p);
    assert_eq!(s.len(), p.len);
    let ph = baseband_phase(&s, p.sample_rate, p.carrier);
    let mut syms: Vec<Option<u32>> = Vec::new();
    let mut max_err: f64 = 0.0;
    for (i, &x) in ph.iter().enumerate() {
        let (k, err) = nearest_point(x, p.modulation);
        max_err = max_err.max(err);
        let si = ref_symbol(i as u64, br.0, br.1, sr_int) as usize;
        if si == syms.len() {
            syms.push(Some(k));
        } else {
            assert_eq!(si + 1, syms.len(), "symbol index jumped at sample {i}");
            assert_eq!(
                syms[si],
                Some(k),
                "sample {i} (t = {:.9} s) changed phase inside reference symbol {si}: \
                 symbol timing drifted",
                i as f64 / p.sample_rate
            );
        }
    }
    assert!(
        max_err < 1e-3,
        "phase error {max_err} rad off the constellation"
    );
    let n_sym = syms.len() as u64;
    let transitions = syms.windows(2).filter(|w| w[0] != w[1]).count() as u64;
    // Every symbol value must occur with roughly equal frequency.
    let order = p.modulation.order() as usize;
    let mut counts = vec![0u64; order];
    for s in syms.iter().flatten() {
        counts[*s as usize] += 1;
    }
    for &c in &counts {
        let expect = n_sym as f64 / order as f64;
        assert!(
            (c as f64 - expect).abs() < 5.0 * expect.sqrt() + 2.0,
            "symbol histogram {counts:?}"
        );
    }
    (n_sym, transitions)
}

#[test]
fn psk_fractional_baud_no_drift_long_duration() {
    // Br = 2400.5 Bd at 48 kHz, 100 s (4.8 M samples, 240 050 symbols).
    for (m, complex_carrier) in [
        (Psk::Bpsk, 0.0),
        (Psk::Qpsk, 3456.789),
        (Psk::Bpsk, -11_000.5),
    ] {
        let p = PskParams {
            modulation: m,
            sample_rate: 48_000.0,
            carrier: complex_carrier,
            baud: 2400.5,
            len: 4_800_000,
            amp: 1.0,
            complex: true,
            seed: 2024,
        };
        let (n_sym, tr) = check_timing(&p, (4801, 2), 48_000);
        assert_eq!(n_sym, 240_050, "symbol count over 100 s");
        let p_change = tr as f64 / (n_sym - 1) as f64;
        let expect = 1.0 - 1.0 / f64::from(m.order());
        println!("{m:?} fc={complex_carrier}: {n_sym} symbols, transition rate {p_change:.4}");
        assert!(
            (p_change - expect).abs() < 0.01,
            "{m:?}: transition rate {p_change}"
        );
    }
}

#[test]
fn psk_odd_rational_rates() {
    // Br/SR with large co-prime terms: Br = 1234.567 Bd (1234567/1000) at 44.1 kHz, 30 s; and
    // Br = 9600.1 at 96 kHz — still exact sample-level timing.
    let cases = [
        (44_100u64, 1_234_567u64, 1000u64, 1_323_000usize),
        (96_000, 96_001, 10, 960_000),
        (8_000, 3_999, 1, 80_000), // nearly 2 samples per symbol
    ];
    for (sr, num, den, len) in cases {
        let p = PskParams {
            modulation: Psk::Qpsk,
            sample_rate: sr as f64,
            carrier: 0.0,
            baud: num as f64 / den as f64,
            len,
            amp: 0.5,
            complex: true,
            seed: 7,
        };
        let (n_sym, _) = check_timing(&p, (num, den), sr);
        assert_eq!(n_sym, ref_symbol(len as u64 - 1, num, den, sr) + 1);
    }
}

#[test]
fn psk_real_equals_complex_real_part() {
    // Same seed → same symbols; real output is exactly Re of the complex output.
    for m in [Psk::Bpsk, Psk::Qpsk] {
        let mut p = PskParams {
            modulation: m,
            sample_rate: 8000.0,
            carrier: 1800.25,
            baud: 1200.5,
            len: 50_000,
            amp: 0.9,
            complex: true,
            seed: 31,
        };
        let c = psk(&p);
        p.complex = false;
        let r = psk(&p);
        let c = c.as_complex().unwrap();
        let r = r.as_real().unwrap();
        assert!(c.iter().zip(r).all(|(a, b)| a.re == *b), "{m:?}");
    }
}

#[test]
fn psk_bpsk_spectral_lines() {
    // BPSK² has a clean line at 2·fc; check it for a fractional carrier.
    let sr = 8000.0;
    let fc = 1800.37;
    let p = PskParams {
        modulation: Psk::Bpsk,
        sample_rate: sr,
        carrier: fc,
        baud: 300.0,
        len: 80_000,
        amp: 1.0,
        complex: true,
        seed: 3,
    };
    let s = psk(&p);
    let sq: Samples = s
        .as_complex()
        .unwrap()
        .iter()
        .map(|c| c * c)
        .collect::<Vec<_>>()
        .into();
    let est = Dtft::new(&sq, sr).peak(2.0 * fc - 3.0, 2.0 * fc + 3.0);
    assert!(
        (est - 2.0 * fc).abs() < 0.01,
        "BPSK² line at {est}, want {}",
        2.0 * fc
    );
}

// ---------------------------------------------------------------------------------------------
// Determinism.

#[test]
fn generators_are_deterministic_by_seed() {
    let p = |seed| PskParams {
        modulation: Psk::Qpsk,
        sample_rate: 8000.0,
        carrier: 1000.0,
        baud: 333.3,
        len: 10_000,
        amp: 1.0,
        complex: true,
        seed,
    };
    assert_eq!(psk(&p(1)), psk(&p(1)));
    assert_ne!(psk(&p(1)), psk(&p(2)));
    let t = tone(8000.0, 1000, 440.0, 0.5, 0.0);
    assert_eq!(add_awgn(&t, 3.0, 5), add_awgn(&t, 3.0, 5));
    assert_ne!(add_awgn(&t, 3.0, 5), add_awgn(&t, 3.0, 6));
    for complex in [false, true] {
        assert_eq!(
            white_noise(5000, 1.0, complex, 9),
            white_noise(5000, 1.0, complex, 9)
        );
    }
    // Pinned values: the generator output must stay bit-identical across platforms and
    // refactorings (golden files depend on it). First samples of white_noise(seed = 42).
    let w = white_noise(4, 1.0, false, 42);
    // Recorded on macOS/aarch64 at M0. Box–Muller uses the platform libm (ln/sin/cos), which
    // may differ by an ULP between platforms, so compare with a tight relative tolerance
    // (f32 output: ~1 ULP of f32 is the best possible) instead of bit equality.
    let pinned = [0xbe9b454cu32, 0x3e93b142, 0x3fac0206, 0xbf301f24].map(f32::from_bits);
    for (got, want) in w.as_real().unwrap().iter().zip(pinned) {
        let rel = (f64::from(*got) - f64::from(want)).abs() / f64::from(want).abs();
        assert!(
            rel <= 1e-6,
            "noise sample {got} vs pinned {want} (rel {rel:e})"
        );
    }
    // Prefix property: a longer run starts with the same samples.
    let long = white_noise(1000, 1.0, false, 42);
    assert_eq!(&long.as_real().unwrap()[..4], w.as_real().unwrap());
    let long = psk(&PskParams {
        len: 20_000,
        ..p(1)
    });
    assert_eq!(
        &long.as_complex().unwrap()[..10_000],
        psk(&p(1)).as_complex().unwrap()
    );
}
