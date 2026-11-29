//! Tester M3: ACF (T-10) and CCF (T-22).

use rustfft::FftPlanner;
use rustfft::num_complex::Complex;
use sa_core::{Complex32, Samples};
use sa_dsp::correlate::{acf, ccf};
use sa_dsp::no_progress;

fn argmax(v: &[f32], from: usize, to: usize) -> usize {
    (from..to.min(v.len()))
        .max_by(|&a, &b| v[a].total_cmp(&v[b]))
        .unwrap()
}

#[test]
fn t10_acf_of_periodic_bursts_peaks_at_period() {
    let sr = 8000.0;
    for (period, complex) in [(1237usize, false), (2000, false), (911, true)] {
        let n = period * 40;
        let burst = 300;
        let tone = if complex {
            sa_gen::complex_tone(sr, n, 1100.0, 0.5)
        } else {
            sa_gen::tone(sr, n, 1100.0, 0.5, 0.0)
        };
        let x: Samples = match &tone {
            Samples::Real(v) => v
                .iter()
                .enumerate()
                .map(|(i, &s)| if i % period < burst { s } else { 0.0 })
                .collect::<Vec<f32>>()
                .into(),
            Samples::Complex(v) => v
                .iter()
                .enumerate()
                .map(|(i, &s)| {
                    if i % period < burst {
                        s
                    } else {
                        Complex32::new(0.0, 0.0)
                    }
                })
                .collect::<Vec<Complex32>>()
                .into(),
        };
        let x = sa_gen::add_awgn(&x, 0.0, 5);
        let r = acf(&x, 3 * period, true, &no_progress).unwrap();
        assert_eq!(r.len(), 3 * period + 1);
        assert!((r[0] - 1.0).abs() < 1e-5);
        // The envelope of the ACF peaks at the period: search between burst and 1.5·period.
        // For a real tone the ACF oscillates at 1100 Hz; the period is an integer number of
        // samples so the ACF maximum near the period is at the period exactly (tone phase
        // repeats only if period·1100/sr is integer; take |r| in a window).
        let k = argmax(
            &r.iter().map(|v| v.abs()).collect::<Vec<_>>(),
            burst + 10,
            period * 3 / 2,
        );
        println!(
            "period {period} complex={complex}: ACF max at lag {k} (|r| = {:.3})",
            r[k].abs()
        );
        // Real: the oscillating ACF peaks at the nearest tone cycle to the period.
        let tol = if complex {
            1
        } else {
            (sr / 1100.0 / 2.0).ceil() as usize
        };
        assert!(k.abs_diff(period) <= tol, "period {period}: {k}");
        assert!(r.iter().all(|v| v.is_finite()));
    }
}

/// OFDM-like signal: LU = 80, LG = 16 at 6400 S/s (subcarrier spacing 80 Hz), K = 40 used
/// carriers with random QPSK; the cyclic prefix gives an ACF peak at lag LU.
fn ofdm(nsym: usize, lu: usize, lg: usize, k: usize, seed: u64) -> Vec<Complex32> {
    let mut rng = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    let mut next = || {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (rng >> 33) as u32
    };
    let ifft = FftPlanner::<f64>::new().plan_fft_inverse(lu);
    let mut out = Vec::with_capacity(nsym * (lu + lg));
    for _ in 0..nsym {
        let mut buf = vec![Complex::new(0.0f64, 0.0); lu];
        for c in 0..k {
            let bin = (c + lu - k / 2) % lu; // centred around DC, skipping none
            let s = next() % 4;
            let ph = std::f64::consts::FRAC_PI_4 + std::f64::consts::FRAC_PI_2 * f64::from(s);
            buf[bin] = Complex::new(ph.cos(), ph.sin());
        }
        ifft.process(&mut buf);
        let scale = 0.3 / (k as f64).sqrt();
        let sym: Vec<Complex32> = buf
            .iter()
            .map(|c| Complex32::new((c.re * scale) as f32, (c.im * scale) as f32))
            .collect();
        out.extend_from_slice(&sym[lu - lg..]);
        out.extend_from_slice(&sym);
    }
    out
}

#[test]
fn t10_acf_of_ofdm_cyclic_prefix_peaks_at_lu() {
    let (lu, lg) = (80usize, 16usize);
    for snr in [20.0, 5.0, 0.0] {
        let z: Samples = ofdm(2000, lu, lg, 40, 3).into();
        let z = sa_gen::add_awgn(&z, snr, 9);
        let r = acf(&z, 400, true, &no_progress).unwrap();
        let k = argmax(&r, 10, 400);
        println!(
            "OFDM LU {lu} LG {lg} SNR {snr} dB (I/Q): ACF peak at lag {k}, |r| = {:.3} (theory {:.3})",
            r[k],
            lg as f64 / (lu + lg) as f64 / (1.0 + 10f64.powf(-snr / 10.0))
        );
        assert_eq!(k, lu, "SNR {snr}");
        // Real version: carrier at 1600 Hz (upconverted real part).
        let zr = z.as_complex().unwrap();
        let xr: Samples = zr
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let ph = std::f64::consts::TAU * 1600.0 * i as f64 / 6400.0;
                (f64::from(c.re) * ph.cos() - f64::from(c.im) * ph.sin()) as f32
            })
            .collect::<Vec<f32>>()
            .into();
        let r = acf(&xr, 400, true, &no_progress).unwrap();
        // Real: ACF oscillates at the carrier (4 samples per cycle); LU = 80 is a multiple of 4.
        let k = argmax(&r, 10, 400);
        println!("  real at 1600 Hz: ACF peak at lag {k} ({:.3})", r[k]);
        assert_eq!(k, lu, "real SNR {snr}");
    }
}

#[test]
fn t22_ccf_finds_every_copy_sample_exact_with_noise_and_edges() {
    let sr = 8000.0;
    let n = 50_000;
    let m = 600;
    for complex in [false, true] {
        let base = sa_gen::white_noise(n, 0.05, complex, 1);
        let frag = sa_gen::white_noise(m, 0.3, complex, 2);
        // Copies at the very start, inside (twice, one attenuated), and at the very end.
        let pos = [0usize, 7_777, 20_001, n - m];
        let gains = [1.0f32, 1.0, 0.4, 1.0];
        let x: Samples = match (&base, &frag) {
            (Samples::Real(b), Samples::Real(f)) => {
                let mut v = b.to_vec();
                for (&p, &g) in pos.iter().zip(&gains) {
                    for j in 0..m {
                        v[p + j] += g * f[j];
                    }
                }
                v.into()
            }
            (Samples::Complex(b), Samples::Complex(f)) => {
                let mut v = b.to_vec();
                for (&p, &g) in pos.iter().zip(&gains) {
                    for j in 0..m {
                        v[p + j] += f[j] * g;
                    }
                }
                v.into()
            }
            _ => unreachable!(),
        };
        let _ = sr;
        // Fragment = the copy at 7777.
        let c = ccf(&x, (7_777, 7_777 + m), &no_progress).unwrap();
        assert_eq!(c.len(), n - m + 1);
        assert!(c.iter().all(|v| v.is_finite() && v.abs() <= 1.0 + 1e-5));
        for &p in &pos {
            let lo = p.saturating_sub(50);
            let k = argmax(&c, lo, p + 51);
            println!(
                "complex={complex}: copy at {p}: CCF max at {k} = {:.3}",
                c[k]
            );
            assert_eq!(k, p, "complex={complex}");
            assert!(c[k] > 0.8, "complex={complex} {p}: {}", c[k]);
        }
        // Elsewhere: low.
        let max_else = c
            .iter()
            .enumerate()
            .filter(|(i, _)| pos.iter().all(|&p| i.abs_diff(p) > 5))
            .map(|(_, v)| v.abs())
            .fold(0.0f32, f32::max);
        println!("complex={complex}: max |CCF| away from copies {max_else:.3}");
        assert!(max_else < 0.3);
    }
}

#[test]
fn t22_t10_silence_gives_no_nan() {
    let sr = 8000.0;
    // Tone, then silence, then the tone again; the fragment is inside the first tone.
    let t = sa_gen::tone(sr, 30_000, 1000.0, 0.5, 0.0);
    let v: Vec<f32> = t
        .as_real()
        .unwrap()
        .iter()
        .enumerate()
        .map(|(i, &s)| {
            if (10_000..20_000).contains(&i) {
                0.0
            } else {
                s
            }
        })
        .collect();
    let x: Samples = v.into();
    let c = ccf(&x, (1_000, 1_800), &no_progress).unwrap();
    assert!(c.iter().all(|v| v.is_finite()), "NaN/inf in CCF");
    assert!(
        c[12_000..19_000]
            .iter()
            .all(|v| *v == 0.0 || v.abs() < 1e-3)
    );
    // All-zero record and all-zero fragment.
    let z: Samples = vec![0.0f32; 5000].into();
    assert!(
        ccf(&z, (100, 200), &no_progress)
            .unwrap()
            .iter()
            .all(|v| *v == 0.0)
    );
    assert!(
        acf(&z, 100, true, &no_progress)
            .unwrap()
            .iter()
            .all(|v| *v == 0.0)
    );
    // DC-only with mean removal → zero signal → zeros, no NaN.
    let dc: Samples = vec![0.3f32; 5000].into();
    assert!(
        acf(&dc, 100, true, &no_progress)
            .unwrap()
            .iter()
            .all(|v| v.is_finite())
    );
    // Empty, fragment longer than the record, 1-sample record.
    let e: Samples = Vec::<f32>::new().into();
    assert!(acf(&e, 10, true, &no_progress).unwrap().is_empty());
    assert!(ccf(&e, (0, 0), &no_progress).unwrap().is_empty());
    let one: Samples = vec![0.5f32].into();
    assert_eq!(acf(&one, 10, false, &no_progress).unwrap().len(), 1);
    assert_eq!(ccf(&one, (0, 1), &no_progress).unwrap().len(), 1);
    // Near-silent tail: tiny values (1e-30) must not blow up the normalization.
    let mut w = sa_gen::tone(sr, 4000, 500.0, 0.5, 0.0)
        .as_real()
        .unwrap()
        .to_vec();
    for s in &mut w[2000..] {
        *s = 1e-30;
    }
    let w: Samples = w.into();
    let c = ccf(&w, (0, 400), &no_progress).unwrap();
    assert!(
        c.iter().all(|v| v.is_finite() && v.abs() <= 1.0 + 1e-5),
        "near-silence"
    );
}

/// Real broadband bursts (the same noise burst repeated, e.g. a repeated preamble): the real
/// ACF peaks at the period within ±1 sample.
#[test]
fn t10_acf_of_repeated_broadband_burst_real() {
    for period in [1237usize, 3001] {
        let burst = sa_gen::white_noise(400, 0.3, false, 4);
        let b = burst.as_real().unwrap();
        let n = period * 30;
        let x: Samples = (0..n)
            .map(|i| if i % period < 400 { b[i % period] } else { 0.0 })
            .collect::<Vec<f32>>()
            .into();
        let x = sa_gen::add_awgn(&x, 0.0, 8);
        let r = acf(&x, 2 * period, true, &no_progress).unwrap();
        let k = argmax(&r, 450, period * 3 / 2);
        println!(
            "broadband burst period {period}: ACF max at {k} ({:.3})",
            r[k]
        );
        assert!(k.abs_diff(period) <= 1, "{period}: {k}");
    }
}
