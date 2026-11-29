//! Tester M3: W-3 LPF with cycles and W-4 HPF / DC-block.

use sa_core::Samples;
use sa_dsp::iir::{highpass, lowpass_cycles, lowpass_gain};

fn amp_of(y: &[f32], sr: f64, f: f64) -> f64 {
    // Least-squares amplitude of a sine at f over the central half (edge-free).
    let n = y.len();
    let (a, b) = (n / 4, 3 * n / 4);
    let (mut c, mut s) = (0.0, 0.0);
    for (i, &v) in y.iter().enumerate().take(b).skip(a) {
        let ph = std::f64::consts::TAU * f * i as f64 / sr;
        c += f64::from(v) * ph.cos();
        s += f64::from(v) * ph.sin();
    }
    2.0 * c.hypot(s) / (b - a) as f64
}

#[test]
fn w3_lpf_minus_6db_per_cycle_at_cutoff() {
    let sr = 8000.0;
    let fc = 500.0;
    for cycles in [1u32, 2, 3, 5] {
        for (f, label) in [(fc, "fc"), (2.0 * fc, "2fc"), (0.5 * fc, "fc/2")] {
            let x = sa_gen::tone(sr, 40_000, f, 0.5, 0.0);
            let y = lowpass_cycles(&x, sr, fc, cycles);
            let g = amp_of(y.as_real().unwrap(), sr, f) / 0.5;
            let want = lowpass_gain(f, fc, cycles);
            // Digital (bilinear, pre-warped) response: 1/(1 + (tan πf/sr / tan πfc/sr)⁴)ᵏ.
            let r = (std::f64::consts::PI * f / sr).tan() / (std::f64::consts::PI * fc / sr).tan();
            let warped = (1.0 / (1.0 + r.powi(4))).powi(cycles as i32);
            let gdb = 20.0 * g.log10();
            println!(
                "LPF {fc} Hz ×{cycles} at {label}: {gdb:.3} dB (digital model {:.3} dB, \
                 lowpass_gain {:.3} dB)",
                20.0 * warped.log10(),
                20.0 * want.log10()
            );
            assert!(
                (gdb - 20.0 * warped.log10()).abs() < 0.1,
                "×{cycles} {label}: {gdb}"
            );
            if f == fc {
                assert!((gdb + 6.0206 * f64::from(cycles)).abs() < 0.1);
            }
        }
    }
}

#[test]
fn w3_lpf_is_zero_phase() {
    let sr = 8000.0;
    // A Gaussian pulse centred at 4000: the output peak stays at 4000 (no delay).
    let x: Samples = (0..8000)
        .map(|i| {
            let t = (i as f64 - 4000.0) / 40.0;
            (-(t * t)).exp() as f32
        })
        .collect::<Vec<f32>>()
        .into();
    for cycles in [1, 4] {
        let y = lowpass_cycles(&x, sr, 100.0, cycles);
        let v = y.as_real().unwrap();
        let k = (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap();
        // Symmetry around the centre.
        let asym = (1..1000)
            .map(|d| (v[4000 + d] - v[4000 - d]).abs())
            .fold(0.0f32, f32::max);
        println!("LPF zero-phase ×{cycles}: peak at {k}, max asymmetry {asym:.2e}");
        assert_eq!(k, 4000);
        assert!(asym < 1e-4);
    }
    // DC and a slope pass without edge transients.
    let ramp: Samples = (0..4000)
        .map(|i| 0.2 + i as f32 * 1e-4)
        .collect::<Vec<f32>>()
        .into();
    let y = lowpass_cycles(&ramp, sr, 50.0, 3);
    let err = y
        .as_real()
        .unwrap()
        .iter()
        .zip(ramp.as_real().unwrap())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("ramp through LPF ×3: max deviation {err:.2e}");
    assert!(err < 1e-3, "{err}");
}

#[test]
fn w4_hpf_cutoff_dc_removal_and_droop() {
    let sr = 8000.0;
    // −3 dB at the cut-off.
    for fc in [30.0, 300.0] {
        let x = sa_gen::tone(sr, 80_000, fc, 0.5, 0.0);
        let y = highpass(&x, sr, fc);
        let g = 20.0 * (amp_of(y.as_real().unwrap(), sr, fc) / 0.5).log10();
        println!("HPF {fc} Hz at fc: {g:.3} dB");
        assert!((g + 3.0103).abs() < 0.05, "{fc}: {g}");
    }
    // DC removal: 0.4 DC + tone at 1 kHz → mean ≈ 0 after the settling, the tone unchanged.
    let t = sa_gen::tone(sr, 40_000, 1000.0, 0.3, 0.0);
    let x: Samples = t
        .as_real()
        .unwrap()
        .iter()
        .map(|s| s + 0.4)
        .collect::<Vec<f32>>()
        .into();
    let y = highpass(&x, sr, 8.0);
    let v = y.as_real().unwrap();
    let mean: f64 = v[20_000..].iter().map(|&s| f64::from(s)).sum::<f64>() / 20_000.0;
    let a = amp_of(v, sr, 1000.0);
    println!("DC-block 8 Hz: residual mean {mean:.2e}, tone amp {a:.4}");
    assert!(mean.abs() < 1e-3);
    assert!((a - 0.3).abs() < 1e-3);
    // AC-coupling droop (APCO-25 DC-block demo): a long +1 run decays as exp(−2π·fc·t).
    let fc = 8.0;
    let mut p = vec![0.0f32; 16_000];
    for s in &mut p[4000..12_000] {
        *s = 1.0;
    }
    let y = highpass(&p.into(), sr, fc);
    let v = y.as_real().unwrap();
    for ms in [10.0, 50.0, 200.0] {
        let k = 4000 + (ms * sr / 1000.0) as usize;
        let want = (-std::f64::consts::TAU * fc * ms / 1000.0).exp();
        println!("droop after {ms} ms: {:.4} (exp model {want:.4})", v[k]);
        assert!(
            (f64::from(v[k]) - want).abs() < 0.01 * want.max(0.05),
            "{ms} ms"
        );
    }
    // At the falling edge the output undershoots by the drooped amount (tail of opposite sign).
    assert!(v[12_000] < -0.5, "{}", v[12_000]);
    // Default "DC preserved" means no HPF op; the op default cut-off is 1 Hz (checked elsewhere).
}

#[test]
fn w3_w4_stability_at_1_hz_and_near_nyquist() {
    for sr in [8000.0, 48_000.0, 1e6] {
        let x = sa_gen::add_awgn(&sa_gen::tone(sr, 200_000, sr / 10.0, 0.3, 0.0), 10.0, 1);
        let x: Samples = x
            .as_real()
            .unwrap()
            .iter()
            .map(|s| s + 0.5)
            .collect::<Vec<f32>>()
            .into();
        for fc in [1.0, 0.49 * sr, 0.5 * sr, 0.6 * sr, 0.0, -5.0, f64::NAN] {
            for cycles in [1, 8, 64] {
                let y = lowpass_cycles(&x, sr, fc, cycles);
                assert_eq!(y.len(), x.len());
                assert!(
                    y.as_real()
                        .unwrap()
                        .iter()
                        .all(|v| v.is_finite() && v.abs() < 10.0),
                    "LPF sr {sr} fc {fc} ×{cycles}"
                );
            }
            let y = highpass(&x, sr, fc);
            assert!(
                y.as_real()
                    .unwrap()
                    .iter()
                    .all(|v| v.is_finite() && v.abs() < 10.0),
                "HPF sr {sr} fc {fc}"
            );
        }
        // A low LPF (≥ 20 time constants inside the record) keeps the DC (0.5).
        let fcl = 20.0 * sr / 200_000.0 * 2.0;
        let y = lowpass_cycles(&x, sr, fcl.max(1.0), 2);
        let v = y.as_real().unwrap();
        let mid = v[v.len() / 2];
        println!("sr {sr}: LPF {:.1} Hz ×2 mid value {mid:.4}", fcl.max(1.0));
        assert!((mid - 0.5).abs() < 0.02, "sr {sr}: {mid}");
    }
    // Complex input, empty and 1-sample.
    let c = sa_gen::complex_tone(8000.0, 4000, 100.0, 0.5);
    let y = lowpass_cycles(&c, 8000.0, 1000.0, 2);
    assert_eq!(y.len(), 4000);
    let e: Samples = Vec::<f32>::new().into();
    assert!(lowpass_cycles(&e, 8000.0, 100.0, 1).is_empty());
    assert!(highpass(&e, 8000.0, 100.0).is_empty());
    let one: Samples = vec![0.3f32].into();
    assert_eq!(
        lowpass_cycles(&one, 8000.0, 100.0, 3).as_real().unwrap(),
        &[0.3]
    );
}
