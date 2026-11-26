//! M2 tester: GEN-1 generators added in M2 (`sa_gen::shaped` RRC/Gaussian, PSK-8, QAM-16,
//! MSK/GMSK, CP-FSK/MFSK), checked against their defining properties.

use std::f64::consts::{PI, TAU};

use rustfft::FftPlanner;
use rustfft::num_complex::Complex;
use sa_core::{Complex32, Samples};
use sa_dsp::measure::tone;
use sa_gen::{Constellation, FskParams, MskParams, Pulse, ShapedParams};

type C64 = Complex<f64>;

fn shaped(c: Constellation, pulse: Pulse, sr: f64, baud: f64, len: usize, seed: u64) -> Samples {
    sa_gen::shaped(&ShapedParams {
        constellation: c,
        pulse,
        sample_rate: sr,
        carrier: 0.0,
        baud,
        len,
        amp: 0.5,
        complex: true,
        seed,
    })
}

/// Matched RRC filter output at symbol centres (k + ½)/Br, divided by amp.
fn mf(z: &[Complex32], sr: f64, baud: f64, alpha: f64, half: f64, k: usize) -> C64 {
    let tc = (k as f64 + 0.5) / baud;
    let n0 = ((tc - half / baud) * sr).ceil().max(0.0) as usize;
    let n1 = (((tc + half / baud) * sr).floor() as usize).min(z.len() - 1);
    let mut acc = C64::new(0.0, 0.0);
    for (n, s) in z.iter().enumerate().take(n1 + 1).skip(n0) {
        let w = sa_gen::rrc(n as f64 * baud / sr - k as f64 - 0.5, alpha) * baud / sr;
        acc += C64::new(f64::from(s.re), f64::from(s.im)) * w;
    }
    acc / 0.5
}

fn nearest(c: Constellation, z: C64) -> C64 {
    (0..c.order())
        .map(|s| {
            let (a, b) = c.point(s);
            C64::new(a, b)
        })
        .min_by(|a, b| (a - z).norm().total_cmp(&(b - z).norm()))
        .unwrap()
}

/// Welch PSD of a complex signal: (freq, power) sorted by frequency, `nfft` bins.
fn psd(z: &[Complex32], sr: f64, nfft: usize) -> Vec<(f64, f64)> {
    let fft = FftPlanner::<f64>::new().plan_fft_forward(nfft);
    let w: Vec<f64> = (0..nfft)
        .map(|i| 0.5 - 0.5 * (TAU * i as f64 / nfft as f64).cos())
        .collect();
    let mut acc = vec![0.0f64; nfft];
    let mut cnt = 0;
    let mut s = 0;
    while s + nfft <= z.len() {
        let mut b: Vec<C64> = (0..nfft)
            .map(|i| C64::new(f64::from(z[s + i].re), f64::from(z[s + i].im)) * w[i])
            .collect();
        fft.process(&mut b);
        for (a, v) in acc.iter_mut().zip(&b) {
            *a += v.norm_sqr();
        }
        cnt += 1;
        s += nfft / 2;
    }
    let mut out: Vec<(f64, f64)> = (0..nfft)
        .map(|k| {
            let f = if k < nfft / 2 {
                k as f64
            } else {
                k as f64 - nfft as f64
            } * sr
                / nfft as f64;
            (f, acc[k] / cnt as f64)
        })
        .collect();
    out.sort_by(|a, b| a.0.total_cmp(&b.0));
    out
}

/// Two-sided bandwidth containing `frac` of the power (centred at 0).
fn power_bw(p: &[(f64, f64)], frac: f64) -> f64 {
    let total: f64 = p.iter().map(|x| x.1).sum();
    let mut by_dist: Vec<(f64, f64)> = p.iter().map(|&(f, v)| (f.abs(), v)).collect();
    by_dist.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut acc = 0.0;
    for (d, v) in by_dist {
        acc += v;
        if acc >= frac * total {
            return 2.0 * d;
        }
    }
    f64::INFINITY
}

#[test]
fn rrc_zero_isi_at_symbol_centres() {
    let sr = 8000.0;
    let baud = 600.0; // 13.33 samples per symbol (fractional)
    // Default span (16 symbols) for α ≥ 0.35; α = 0.2 decays slowly and needs 32 symbols for
    // the truncation ISI to stay below 1 % (default span is reported for information).
    for (alpha, span, limit) in [
        (0.2, 16usize, f64::INFINITY),
        (0.2, 32, 0.01),
        (0.35, 16, 0.01),
        (1.0, 16, 0.01),
    ] {
        for c in [
            Constellation::Bpsk,
            Constellation::Qpsk,
            Constellation::Psk8,
            Constellation::Qam16,
        ] {
            let x = shaped(c, Pulse::Rrc { alpha, span }, sr, baud, 60_000, 7);
            let z = x.as_complex().unwrap();
            let nsym = (60_000.0 * baud / sr) as usize;
            let (mut e, mut p) = (0.0, 0.0);
            for k in 40..nsym - 40 {
                let r = mf(z, sr, baud, alpha, span as f64 / 2.0, k);
                let q = nearest(c, r);
                e += (r - q).norm_sqr();
                p += q.norm_sqr();
            }
            let evm = (e / p).sqrt();
            println!(
                "RRC α={alpha} span {span} {c:?}: matched-filter EVM at symbol centres {:.3} %",
                100.0 * evm
            );
            assert!(evm < limit, "α={alpha} span {span} {c:?}: {evm}");
        }
    }
}

#[test]
fn rrc_occupied_bandwidth() {
    let sr = 8000.0;
    let baud = 600.0;
    for alpha in [0.2, 0.35, 0.5, 1.0] {
        let x = shaped(Constellation::Qpsk, Pulse::rrc(alpha), sr, baud, 400_000, 3);
        let p = psd(x.as_complex().unwrap(), sr, 4096);
        let edge = (1.0 + alpha) * baud / 2.0;
        let total: f64 = p.iter().map(|x| x.1).sum();
        let inside: f64 = p
            .iter()
            .filter(|x| x.0.abs() <= edge + 10.0)
            .map(|x| x.1)
            .sum();
        let bw99 = power_bw(&p, 0.99);
        // −3 dB points at ±Br/2 (raised cosine is 0.5 in power at Br/2).
        let level = |f: f64| {
            p.iter()
                .min_by(|a, b| (a.0 - f).abs().total_cmp(&(b.0 - f).abs()))
                .unwrap()
                .1
        };
        let ref_lvl = level(0.0);
        let at_half = 10.0 * (level(baud / 2.0) / ref_lvl).log10();
        let out_db = 10.0 * ((total - inside) / total).log10();
        println!(
            "RRC α={alpha}: power outside ±(1+α)Br/2 {out_db:.1} dB, 99% BW {bw99:.1} Hz \
             ((1+α)Br = {:.1}), PSD at Br/2 {at_half:.2} dB",
            (1.0 + alpha) * baud
        );
        assert!(out_db < -30.0, "{alpha}: {out_db}");
        assert!(
            bw99 <= (1.0 + alpha) * baud * 1.02 && bw99 > baud * 0.9,
            "{alpha}: {bw99}"
        );
        assert!((at_half + 3.01).abs() < 0.5, "{alpha}: {at_half}");
    }
}

#[test]
fn qam16_points_and_average_power() {
    let sr = 9600.0;
    let baud = 1200.0; // 8 samples per symbol
    let x = shaped(Constellation::Qam16, Pulse::Rect, sr, baud, 800_000, 5);
    let z = x.as_complex().unwrap();
    let mut pts: Vec<(i64, i64)> = z
        .iter()
        .step_by(8)
        .map(|c| {
            (
                (f64::from(c.re) * 1e5).round() as i64,
                (f64::from(c.im) * 1e5).round() as i64,
            )
        })
        .collect();
    pts.sort_unstable();
    pts.dedup();
    assert_eq!(pts.len(), 16, "{pts:?}");
    let pw = z.iter().map(|c| f64::from(c.norm_sqr())).sum::<f64>() / z.len() as f64;
    let exp = 0.25 * 10.0 / 18.0;
    println!("QAM-16 rect: 16 distinct points, mean power {pw:.5} (expected {exp:.5})");
    assert!((pw / exp - 1.0).abs() < 0.02);
    let peak = z.iter().map(|c| c.norm()).fold(0.0f32, f32::max);
    assert!((f64::from(peak) - 0.5).abs() < 1e-6);
    // Rect pulse: every sample of a symbol is the same point.
    for k in 0..1000 {
        let s = &z[8 * k..8 * k + 8];
        assert!(s.iter().all(|v| *v == s[0]));
    }
    // 8-PSK: 8 phases k·π/4, constant envelope.
    let x = shaped(Constellation::Psk8, Pulse::Rect, sr, baud, 80_000, 6);
    let mut ph: Vec<i64> = x
        .as_complex()
        .unwrap()
        .iter()
        .step_by(8)
        .map(|c| {
            assert!((c.norm() - 0.5).abs() < 1e-6);
            ((f64::from(c.arg()) / (PI / 4.0)).round() as i64).rem_euclid(8)
        })
        .collect();
    ph.sort_unstable();
    ph.dedup();
    assert_eq!(ph.len(), 8);
}

fn msk(bt: Option<f64>, sr: f64, baud: f64, len: usize) -> Samples {
    sa_gen::msk(&MskParams {
        sample_rate: sr,
        carrier: 0.0,
        baud,
        len,
        amp: 0.5,
        bt,
        complex: true,
        seed: 9,
    })
}

#[test]
fn msk_phase_steps_and_main_lobe() {
    let (sr, baud) = (9600.0, 1200.0);
    let x = msk(None, sr, baud, 400_000);
    let z = x.as_complex().unwrap();
    // Phase change over each bit (8 samples) is exactly ±π/2; linear within the bit.
    let mut worst = 0.0f64;
    for k in 0..5000 {
        let a = C64::new(f64::from(z[8 * k].re), f64::from(z[8 * k].im));
        let b = C64::new(f64::from(z[8 * k + 8].re), f64::from(z[8 * k + 8].im));
        let d = (b / a).arg();
        worst = worst.max((d.abs() - PI / 2.0).abs());
        for j in 0..8 {
            let p = C64::new(f64::from(z[8 * k + j].re), f64::from(z[8 * k + j].im));
            let q = C64::new(
                f64::from(z[8 * k + j + 1].re),
                f64::from(z[8 * k + j + 1].im),
            );
            let step = (q / p).arg();
            worst = worst.max((step - d / 8.0).abs());
        }
        assert!((z[8 * k].norm() - 0.5).abs() < 1e-6);
    }
    println!("MSK: max |phase-step error| {worst:.2e} rad");
    assert!(worst < 1e-5);
    // Main lobe: first PSD nulls at ±0.75·Br → null-to-null width 1.5·Br.
    let p = psd(z, sr, 8192);
    let null = |sign: f64| {
        p.iter()
            .filter(|x| x.0 * sign > 0.5 * baud && x.0 * sign < 1.0 * baud)
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap()
            .0
    };
    let width = null(1.0) - null(-1.0);
    let bw99_msk = power_bw(&p, 0.99);
    let g = msk(Some(0.3), sr, baud, 400_000);
    let pg = psd(g.as_complex().unwrap(), sr, 8192);
    let bw99_g = power_bw(&pg, 0.99);
    // GMSK is constant-envelope too.
    assert!(
        g.as_complex()
            .unwrap()
            .iter()
            .all(|c| (c.norm() - 0.5).abs() < 1e-6)
    );
    println!(
        "MSK main lobe {:.1} Hz (1.5·Br = {}), 99% BW MSK {bw99_msk:.1} Hz ({:.3}·Br), GMSK \
         BT0.3 {bw99_g:.1} Hz ({:.3}·Br)",
        width,
        1.5 * baud,
        bw99_msk / baud,
        bw99_g / baud
    );
    assert!((width / (1.5 * baud) - 1.0).abs() < 0.02, "{width}");
    // Textbook 99% bandwidths: MSK ≈ 1.18·Br, GMSK BT 0.3 ≈ 0.92·Br.
    assert!((bw99_msk / baud - 1.18).abs() < 0.06, "{bw99_msk}");
    assert!((bw99_g / baud - 0.92).abs() < 0.06, "{bw99_g}");
    assert!(bw99_g < bw99_msk);
}

#[test]
fn mfsk_tones_and_continuous_phase() {
    let sr = 8000.0;
    for (levels, shift, baud, complex) in [
        (2u32, 200.0, 50.0, false),
        (2, 170.0, 50.0, true),
        (4, 200.0, 50.0, true),
        (8, 62.5, 15.625, true),
        (16, 31.25, 31.25, true),
    ] {
        let p = FskParams {
            sample_rate: sr,
            carrier: 1500.0,
            shift,
            levels,
            baud,
            len: 400_000,
            amp: 0.5,
            complex,
            seed: 4,
        };
        let x = sa_gen::fsk(&p);
        let tones: Vec<f64> = (0..levels).map(|s| sa_gen::fsk_tone(&p, s)).collect();
        // Integer h = shift/Br → discrete spectral lines exactly at the tones.
        let h = shift / baud;
        let mut line_err = f64::NAN;
        if (h - h.round()).abs() < 1e-12 {
            line_err = 0.0;
            for &f in &tones {
                let t = tone(&x, sr, f - shift / 4.0, f + shift / 4.0).unwrap();
                line_err = line_err.max((t.freq - f).abs());
            }
            assert!(line_err < 1e-3, "{line_err}");
        }
        if let Samples::Complex(z) = &x {
            // Mid-symbol instantaneous frequency equals one of the tones; all tones are used.
            let sps = sr / baud;
            let nsym = (z.len() as f64 / sps) as usize - 1;
            let mut used = vec![false; levels as usize];
            let mut ferr = 0.0f64;
            for k in 0..nsym {
                let n = ((k as f64 + 0.5) * sps) as usize;
                let d = f64::from((z[n + 1] * z[n].conj()).arg()) * sr / TAU;
                let (i, e) = tones
                    .iter()
                    .enumerate()
                    .map(|(i, &f)| (i, (f - d).abs()))
                    .min_by(|a, b| a.1.total_cmp(&b.1))
                    .unwrap();
                used[i] = true;
                ferr = ferr.max(e);
            }
            // Continuous phase: every per-sample phase step lies within the tone range.
            let (fmin, fmax) = (tones[0], tones[levels as usize - 1]);
            let mut jump = 0.0f64;
            for w in z.windows(2) {
                let d = f64::from((w[1] * w[0].conj()).arg()) * sr / TAU;
                jump = jump.max((fmin - d).max(d - fmax).max(0.0));
            }
            println!(
                "MFSK-{levels} shift {shift} Br {baud}: line err {line_err:.2e} Hz, mid-symbol \
                 freq err {ferr:.2e} Hz, all tones used {}, excursion outside tone range \
                 {jump:.3} Hz",
                used.iter().all(|&u| u)
            );
            assert!(ferr < 0.01, "{ferr}");
            assert!(used.iter().all(|&u| u));
            assert!(jump < 0.5, "{jump}");
        } else {
            println!("FSK-{levels} real shift {shift} Br {baud}: line err {line_err:.2e} Hz");
        }
    }
}

#[test]
fn awgn_snr_is_as_requested() {
    for (complex, snr) in [(false, 10.0), (true, 0.0), (true, -10.0), (false, 30.0)] {
        let x = if complex {
            sa_gen::complex_tone(8000.0, 400_000, 1000.0, 0.3)
        } else {
            sa_gen::tone(8000.0, 400_000, 1000.0, 0.3, 0.0)
        };
        let y = sa_gen::add_awgn(&x, snr, 77);
        let ps = sa_gen::power(&x);
        let pn = match (&x, &y) {
            (Samples::Real(a), Samples::Real(b)) => {
                a.iter()
                    .zip(b.iter())
                    .map(|(a, b)| f64::from(b - a).powi(2))
                    .sum::<f64>()
                    / a.len() as f64
            }
            (Samples::Complex(a), Samples::Complex(b)) => {
                a.iter()
                    .zip(b.iter())
                    .map(|(a, b)| f64::from((b - a).norm_sqr()))
                    .sum::<f64>()
                    / a.len() as f64
            }
            _ => unreachable!(),
        };
        let got = 10.0 * (ps / pn).log10();
        println!("AWGN complex={complex} requested {snr} dB → measured {got:.3} dB");
        assert!((got - snr).abs() < 0.1);
    }
}
