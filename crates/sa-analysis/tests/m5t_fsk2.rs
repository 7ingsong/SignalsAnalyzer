//! Tester M5 — FSK-2 demodulator (D-1…D-4, D-14): BER vs Eb/N0 against the non-coherent
//! FSK theory, Br error, long idle runs, bursts with gaps, RTTY / CIS-40.5-like signals,
//! invert / differential / inversion check on known streams, manual phase.

mod m5t_common;

use m5t_common::*;
use sa_analysis::fsk::{self, BitMapping, FskDemodParams, demod};
use sa_core::{Samples, Selection, Signal};
use sa_dsp::no_progress;
use sa_gen::FreqPulse;

fn bits(n: usize, seed: u64) -> Vec<u32> {
    let mut r = sa_gen::Rng::new(seed);
    (0..n).map(|_| (r.next_u64() & 1) as u32).collect()
}

fn fsk2_signal(src: &[u32], sr: f64, fc: f64, br: f64, shift: f64) -> Samples {
    let dev: Vec<f64> = src
        .iter()
        .map(|&s| if s == 1 { shift / 2.0 } else { -shift / 2.0 })
        .collect();
    fm(sr, fc, br, &dev, FreqPulse::Rect, false)
}

/// BER of the discriminator + FSK-2 decision vs Eb/N0; theory for non-coherent orthogonal
/// FSK (h = 1): Pb = ½·exp(−Eb/2N0).
#[test]
fn fsk2_ber_vs_ebn0_vs_theory() {
    let sr = 8000.0;
    let br = 250.0;
    let fc = 1800.0;
    let src = bits(40_000, 3);
    let sps = sr / br;
    println!("FSK-2 {br} Bd, sr {sr}: BER vs Eb/N0 (non-coherent orthogonal theory ½e^(−Eb/2N0))");
    let mut losses = Vec::new();
    for (h, band_k, lpf_k) in [
        (1.0, 1.0, 1.5),
        (1.0, 1.0, 1.0),
        (1.0, 1.0, 0.6),
        (1.0, 0.5, 1.0),
        (1.0, 2.0, 1.5),
        (2.0, 1.0, 1.5),
        (0.7, 1.0, 1.5),
    ] {
        let shift = h * br;
        let clean = fsk2_signal(&src, sr, fc, br, shift);
        let band = (
            fc - shift / 2.0 - band_k * br,
            fc + shift / 2.0 + band_k * br,
        );
        let mut curve = Vec::new();
        let mut theory = Vec::new();
        println!(
            "  h {h}, H band ±(shift/2 + {band_k}·Br) = {:.0} Hz, LPF {lpf_k}·Br:",
            band.1 - band.0
        );
        println!("    Eb/N0 dB    BER        theory");
        for ebn0 in [4.0, 6.0, 8.0, 10.0, 12.0, 14.0] {
            let x = awgn_esn0(&clean, sr, br, ebn0, 11);
            let f = pd_full(
                &Signal::new(x, sr, "f2"),
                band,
                Some(br),
                Some(lpf_k * br),
                false,
            )
            .signal;
            let r = demod(&f, br, 2, fc - shift / 2.0, fc + shift / 2.0);
            let (e, n) = ser(&r, &src, sps);
            let th = 0.5 * (-0.5 * db(ebn0)).exp();
            println!(
                "    {ebn0:8}    {e:.2e}   {th:.2e}  ({n} bits, line {:.1} dB)",
                r.timing.line_db
            );
            curve.push((ebn0, e));
            theory.push((ebn0, th));
        }
        let fine: Vec<(f64, f64)> = (0..=200)
            .map(|i| {
                let x = 2.0 + 0.1 * f64::from(i);
                (x, 0.5 * (-0.5 * db(x)).exp())
            })
            .collect();
        for target in [1e-2, 1e-3] {
            let m = crossing(&curve, target);
            let t = crossing(&fine, target);
            println!(
                "    BER {target:.0e}: Eb/N0 {:.2} dB measured vs {:.2} dB theory → loss {:.2} dB",
                m.unwrap_or(f64::NAN),
                t.unwrap(),
                m.unwrap_or(f64::NAN) - t.unwrap()
            );
            if h == 1.0 && band_k == 1.0 && lpf_k == 1.5 {
                losses.push((target, m.unwrap_or(f64::INFINITY) - t.unwrap()));
            }
        }
    }
    // Default settings (auto LPF 1.5·Br, H band = tones ± Br): a limiter-discriminator
    // should be within 3 dB of the non-coherent optimum.
    for (target, loss) in losses {
        assert!(
            loss < 3.0,
            "implementation loss {loss:.2} dB at BER {target:.0e}"
        );
    }
}

/// Decision instants vs the true symbol centres (continuous FSK-2, exact Br).
#[test]
fn fsk2_decision_instants_at_symbol_centres() {
    let sr = 8000.0;
    println!("decision instant − true symbol centre (symbols):");
    for (br, ebn0) in [
        (100.0, 60.0),
        (100.0, 20.0),
        (250.0, 60.0),
        (250.0, 12.0),
        (45.45, 60.0),
    ] {
        let src = bits(3000, 8);
        let clean = fsk2_signal(&src, sr, 1800.0, br, br);
        let x = awgn_esn0(&clean, sr, br, ebn0, 5);
        let f = pd(
            &Signal::new(x, sr, "t"),
            (1800.0 - 1.5 * br, 1800.0 + 1.5 * br),
            Some(br),
        );
        let r = demod(&f, br, 2, 1800.0 - br / 2.0, 1800.0 + br / 2.0);
        let sps = sr / br;
        let d: Vec<f64> = r
            .instants
            .iter()
            .map(|&t| {
                let u = t / sps;
                u - u.floor() - 0.5
            })
            .collect();
        let mean = d.iter().sum::<f64>() / d.len() as f64;
        let max = d.iter().map(|v| v.abs()).fold(0.0, f64::max);
        let (e, _) = ser(&r, &src, sps);
        println!(
            "  Br {br:6} Eb/N0 {ebn0:4}: mean {mean:+.4}, max |·| {max:.4}, SER {e:.2e}, phase {:.4}",
            r.timing.phase
        );
        if ebn0 >= 60.0 {
            assert!(
                mean.abs() < 0.02 && max < 0.05,
                "Br {br}: mean {mean} max {max}"
            );
        }
    }
}

#[test]
fn fsk2_br_error_up_to_500_ppm() {
    let sr = 8000.0;
    let br = 300.0;
    let src = bits(6000, 5);
    let clean = fsk2_signal(&src, sr, 1800.0, br, 300.0);
    let x = awgn_esn0(&clean, sr, br, 15.0, 2);
    let sig = Signal::new(x, sr, "f2");
    let f = pd(&sig, (1350.0, 2250.0), Some(br));
    println!("FSK-2 300 Bd, Es/N0 15 dB, 6000 symbols (20 s); Br entered with an error:");
    println!("  ppm     SER       br_tracked − Br (Bd)   locked");
    for ppm in [
        -500.0, -200.0, -100.0, 0.0, 100.0, 200.0, 500.0, 1000.0, 3000.0,
    ] {
        let b = br * (1.0 + ppm * 1e-6);
        let r = demod_track(&f, b, 2, 1650.0, 1950.0);
        let (e, _) = ser(&r, &src, sr / br);
        println!(
            "  {ppm:5}   {e:.5}   {:+.5}               {}",
            r.timing.br_tracked - br,
            r.timing.locked
        );
        if ppm.abs() <= 500.0 {
            assert!(e < 2e-3, "{ppm} ppm: SER {e}");
            assert!(
                (r.timing.br_tracked - br).abs() < 0.003,
                "{ppm}: {}",
                r.timing.br_tracked
            );
        }
    }
}

#[test]
fn fsk2_long_idle_runs() {
    let sr = 8000.0;
    let br = 100.0;
    for (name, idle_val, idle_len, mid) in [
        ("idle 0 × 500 then data", 0u32, 500usize, false),
        ("idle 1 × 1500 then data", 1, 1500, false),
        ("data, idle 1 × 800 mid, data", 1, 800, true),
    ] {
        let mut src = Vec::new();
        if mid {
            src.extend(bits(600, 1));
            src.extend(std::iter::repeat_n(idle_val, idle_len));
            src.extend(bits(600, 2));
        } else {
            src.extend(std::iter::repeat_n(idle_val, idle_len));
            src.extend(bits(1200, 3));
        }
        let clean = fsk2_signal(&src, sr, 1500.0, br, 200.0);
        let x = awgn_esn0(&clean, sr, br, 20.0, 4);
        let f = pd(&Signal::new(x, sr, "idle"), (1300.0, 1700.0), Some(br));
        let r = demod(&f, br, 2, 1400.0, 1600.0);
        let (e, n, off) = ser_off(&r, &src, sr / br, &|_| false);
        // Errors in the data part only.
        let data = |k: usize| {
            if mid {
                (600..600 + idle_len).contains(&k)
            } else {
                k < idle_len
            }
        };
        let (ed, nd, _) = ser_off(&r, &src, sr / br, &data);
        println!(
            "{name}: SER all {e:.5} ({n}), data only {ed:.5} ({nd}), offset {off}, line {:.1} dB, locked {}",
            r.timing.line_db, r.timing.locked
        );
        assert_eq!(off, 0, "{name}");
        assert!(e < 1e-3, "{name}: {e}");
    }
}

/// Packets with silence between them, each packet with its own clock phase (the gaps are
/// not a whole number of symbols).
#[test]
fn fsk2_bursts_with_gaps_reacquire() {
    let sr = 8000.0;
    let br = 200.0;
    let sps = sr / br;
    let gap_s = [0.0, 1.013, 0.517, 2.371];
    let mut x: Vec<f32> = Vec::new();
    let mut packets = Vec::new(); // (start sample, symbols)
    for (i, &g) in gap_s.iter().enumerate() {
        x.extend(std::iter::repeat_n(0.0f32, (g * sr) as usize));
        let src = bits(400, 10 + i as u64);
        let s = fsk2_signal(&src, sr, 1800.0, br, 200.0);
        packets.push((x.len(), src));
        x.extend_from_slice(s.as_real().unwrap());
    }
    x.extend(std::iter::repeat_n(0.0f32, (0.5 * sr) as usize));
    // Noise relative to the packet power.
    let pwr = 0.125f64;
    let es_n0 = 20.0;
    let n0 = pwr / br / db(es_n0);
    let rms = (n0 * sr / 2.0).sqrt();
    let noise = sa_gen::white_noise(x.len(), rms, false, 9);
    let y: Vec<f32> = x
        .iter()
        .zip(noise.as_real().unwrap())
        .map(|(a, b)| a + b)
        .collect();
    let sig = Signal::new(y.into(), sr, "bursts");
    let f = pd(&sig, (1500.0, 2100.0), Some(br));
    // Whole record demodulated at once (Track: each packet has its own clock phase).
    let r = demod_track(&f, br, 2, 1700.0, 1900.0);
    println!("4 packets × 400 symbols, gaps {gap_s:?} s, Es/N0 20 dB (whole record at once):");
    let mut worst = 0.0f64;
    let mut worst_t = 0.0f64;
    for (i, (start, src)) in packets.iter().enumerate() {
        let (mut e, mut n) = (0usize, 0usize);
        for (&t, &s) in r.instants.iter().zip(&r.symbols) {
            let rel = t - *start as f64;
            let k = (rel / sps - 0.5).round();
            if k < 3.0 || k as usize + 3 >= src.len() {
                continue;
            }
            // Instant must be near the centre of symbol k.
            n += 1;
            if src[k as usize] != s {
                e += 1;
            }
        }
        let rate = e as f64 / n.max(1) as f64;
        // Timing error inside the packet: distance of the instants from the symbol centres.
        let mut terr = Vec::new();
        for &t in &r.instants {
            let rel = (t - *start as f64) / sps;
            if rel > 3.0 && rel < src.len() as f64 - 3.0 {
                terr.push((rel - rel.floor() - 0.5).abs());
            }
        }
        let tmax = terr.iter().copied().fold(0.0, f64::max);
        let tmean = terr.iter().sum::<f64>() / terr.len().max(1) as f64;
        println!(
            "  packet {i}: SER {rate:.4} ({n} symbols), timing error mean {tmean:.3} max {tmax:.3} symbol"
        );
        worst = worst.max(rate);
        worst_t = worst_t.max(tmax);
    }
    // Per packet with V markers (the SA way): every packet decodes.
    for (i, (start, src)) in packets.iter().enumerate() {
        let sel = Selection::default().with_time(*start, start + (src.len() as f64 * sps) as usize);
        let dp = FskDemodParams::new(br, 2, 1700.0, 1900.0);
        let rr = fsk::demodulate(&f, &sel, &dp, &no_progress).unwrap();
        let mut e = 0;
        let mut n = 0;
        for (&t, &s) in rr.instants.iter().zip(&rr.symbols) {
            let k = ((t - *start as f64) / sps - 0.5).round();
            if k < 2.0 || k as usize + 2 >= src.len() {
                continue;
            }
            n += 1;
            e += usize::from(src[k as usize] != s);
        }
        let tm = rr
            .instants
            .iter()
            .map(|&t| {
                let u = (t - *start as f64) / sps;
                (u - u.floor() - 0.5).abs()
            })
            .fold(0.0, f64::max);
        println!(
            "  packet {i} with V markers: SER {:.4} ({n}), timing error max {tm:.3} symbol",
            e as f64 / n as f64
        );
        assert!(e as f64 / (n as f64) < 2e-3, "packet {i}");
    }
    assert!(
        worst < 0.01,
        "whole-record decoding across gaps: worst packet SER {worst}"
    );
    // The noise-only gaps must not disturb the timing of the packets (continuous signal at
    // the same Es/N0: |error| < 0.01 symbol).
    assert!(worst_t < 0.1, "timing error near gaps: {worst_t} symbol");
}

#[test]
fn rtty_and_cis405_like() {
    let sr = 8000.0;
    println!("BER (theory non-coherent at 8 / 12 dB: 9.2e-3 / 1.8e-4 for h ≥ 1)");
    for (name, br, shift, fc) in [
        ("RTTY 45.45/170", 45.45, 170.0, 1700.0),
        ("RTTY 50/850", 50.0, 850.0, 1700.0),
        ("CIS-40.5-like 40.5/250", 40.5, 250.0, 1500.0),
    ] {
        let src = bits(1500, 21);
        let clean = fsk2_signal(&src, sr, fc, br, shift);
        // H band: tones ± Br/2 (tight) and ± 2·Br (loose).
        for k in [0.5, 2.0] {
            let band = (fc - shift / 2.0 - k * br, fc + shift / 2.0 + k * br);
            for ebn0 in [8.0, 12.0, 16.0] {
                let x = awgn_esn0(&clean, sr, br, ebn0, 3);
                let f = pd(&Signal::new(x, sr, name), band, Some(br));
                let r = demod(&f, br, 2, fc - shift / 2.0, fc + shift / 2.0);
                let (e, n) = ser(&r, &src, sr / br);
                println!(
                    "{name}: H band {:.0} Hz, Eb/N0 {ebn0} dB → BER {e:.4} ({n} bits), br_tracked {:.4}",
                    band.1 - band.0,
                    r.timing.br_tracked
                );
                // Large h (3.7…17): the discriminator needs the in-band SNR above the FM
                // threshold, far from the non-coherent optimum of two tone filters.
                if ebn0 >= 16.0 && k <= 0.5 {
                    assert!(e < 5e-3, "{name}: {e}");
                }
            }
        }
    }
}

/// D-14: invert / differential / inversion check on known streams.
#[test]
fn invert_differential_and_inversion_check() {
    let sr = 8000.0;
    let br = 100.0;
    // Message: 300 idle marks (1), then data differentially encoded (NRZ-M: a 1 toggles).
    let data = bits(1500, 31);
    let mut tx = vec![1u32; 300];
    let mut st = 1u32;
    for &d in &data {
        st ^= d;
        tx.push(st);
    }
    // Inverted spectrum: the transmitter's mark (1) is the LOW tone.
    let air: Vec<u32> = tx.iter().map(|&b| 1 - b).collect();
    let clean = fsk2_signal(&air, sr, 1500.0, br, 200.0);
    let x = awgn_esn0(&clean, sr, br, 18.0, 1);
    let f = pd(&Signal::new(x, sr, "nrzm"), (1300.0, 1700.0), Some(br));
    let r = demod(&f, br, 2, 1400.0, 1600.0);
    let k0 = (r.instants[0] / (sr / br) - 0.5).round() as usize;
    let (_, raw) = demod::map_symbols(&r.symbols, 2, &BitMapping::default());
    let st_raw = demod::run_stats(&raw);
    println!("raw: {}", st_raw.summary());
    assert!(
        st_raw.summary().contains("Invert"),
        "the check must hint at Invert: {}",
        st_raw.summary()
    );
    let inv = BitMapping {
        invert: true,
        ..BitMapping::default()
    };
    let (_, b_inv) = demod::map_symbols(&r.symbols, 2, &inv);
    let st_inv = demod::run_stats(&b_inv);
    println!("inverted: {}", st_inv.summary());
    assert!(st_inv.max_run1 >= 280);
    for (i, &b) in b_inv.iter().enumerate().take(1700) {
        assert_eq!(u32::from(b), tx[k0 + i], "inverted bit {i}");
    }
    // Invert + differential recovers the data (first symbol dropped).
    let both = BitMapping {
        invert: true,
        differential: true,
        ..BitMapping::default()
    };
    let (_, b_d) = demod::map_symbols(&r.symbols, 2, &both);
    let mut err = 0;
    let mut n = 0;
    for (i, &b) in b_d.iter().enumerate() {
        let k = k0 + i + 1;
        if k < 300 || k - 300 >= data.len() {
            continue;
        }
        n += 1;
        err += usize::from(u32::from(b) != data[k - 300]);
    }
    println!("invert + differential: {err} errors of {n} data bits");
    assert_eq!(err, 0);
    // Differential is invariant to inversion (NRZ-M property).
    let d_only = BitMapping {
        differential: true,
        ..BitMapping::default()
    };
    assert_eq!(demod::map_symbols(&r.symbols, 2, &d_only).1, b_d);
}

/// D-2 manual phase: the right phase decodes, the wrong one (½ symbol off) does not.
#[test]
fn manual_phase_and_threshold() {
    let sr = 8000.0;
    let br = 100.0;
    let src = bits(800, 41);
    let clean = fsk2_signal(&src, sr, 1500.0, br, 200.0);
    let f = pd(
        &Signal::new(sa_gen::add_awgn(&clean, 40.0, 1), sr, "m"),
        (1300.0, 1700.0),
        Some(br),
    );
    let mut dp = FskDemodParams::new(br, 2, 1400.0, 1600.0);
    dp.auto_phase = false;
    println!("manual phase (boundary at k + phase): SER");
    for ph in [0.0, 0.1, 0.25, 0.4, 0.5] {
        dp.phase = ph;
        let r = fsk::demodulate(&f, &Selection::default(), &dp, &no_progress).unwrap();
        let (e, _) = ser(&r, &src, sr / br);
        println!("  phase {ph}: SER {e:.4}");
        if ph <= 0.25 {
            assert!(e < 1e-3, "{ph}: {e}");
        }
    }
    // Threshold moved to a level: decisions follow it.
    dp.phase = 0.0;
    dp.threshold = Some(1650.0);
    let r = fsk::demodulate(&f, &Selection::default(), &dp, &no_progress).unwrap();
    assert!(
        r.symbols.iter().all(|&s| s == 0),
        "threshold above the high tone → all 0"
    );
    // Fragment shorter than 4 symbols → error, not panic.
    let sel = Selection::default().with_time(0, 200);
    assert!(
        fsk::demodulate(
            &f,
            &sel,
            &FskDemodParams::new(br, 2, 1400.0, 1600.0),
            &no_progress
        )
        .is_err()
    );
}
