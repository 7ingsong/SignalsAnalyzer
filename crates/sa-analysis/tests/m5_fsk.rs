//! M5 golden tests: phase detector (T-12), AOF (A-1…A-3), Count freqs (D-22), FSK-2 / MFSK
//! demodulators (D-1…D-14), C4FM dibits, D-31 h / B·T, performance.

use sa_analysis::fsk::{
    self, BitMapping, FskDemodParams, aof,
    demod::{self, APCO25_MAP},
    histogram,
};
use sa_analysis::{OpKind, Operation};
use sa_core::{Selection, Signal, SignalParams};
use sa_dsp::no_progress;
use sa_gen::{FmParams, FreqPulse, FskParams};

fn phase_detect(sig: &Signal, band: (f64, f64), br: Option<f64>) -> Signal {
    let mut parent = SignalParams::default();
    parent.set_baud_rate(br, sa_core::ParamSource::Manual);
    let op = Operation::new(OpKind::PhaseDetector);
    let sel = Selection::default().with_freq(band.0, band.1);
    let d = op.apply(sig, &sel, &parent, &no_progress).unwrap();
    assert!(d.params.hz_scale);
    d.signal
}

fn real(s: &Signal) -> &[f32] {
    s.samples.as_real().unwrap()
}

fn fsk_p(levels: u32, shift: f64, baud: f64, sr: f64, fc: f64, secs: f64, seed: u64) -> FskParams {
    FskParams {
        sample_rate: sr,
        carrier: fc,
        shift,
        levels,
        baud,
        len: (secs * sr) as usize,
        amp: 0.5,
        complex: false,
        seed,
    }
}

/// Symbol error rate of a demodulation against the source symbols (aligned by the instants).
fn ser(r: &fsk::FskDemodResult, src: &[u32], sps: f64) -> (f64, usize) {
    let mut err = 0;
    let mut n = 0;
    for (&t, &s) in r.instants.iter().zip(&r.symbols) {
        let k = (t / sps - 0.5).round() as usize;
        if k < 2 || k + 2 >= src.len() {
            continue;
        }
        n += 1;
        if src[k] != s {
            err += 1;
        }
    }
    (err as f64 / n.max(1) as f64, n)
}

#[test]
fn phase_detector_reads_tone_levels_exactly() {
    let sr = 8000.0;
    let p = fsk_p(4, 200.0, 100.0, sr, 1500.0, 4.0, 3);
    let sig = Signal::new(sa_gen::fsk(&p), sr, "fsk4");
    let f = phase_detect(&sig, (200.0, 3800.0), None);
    let x = real(&f);
    let syms = sa_gen::fsk_symbols(&p);
    // Level of each tone: median over its symbols of the value at the symbol centre.
    let mut per: Vec<Vec<f64>> = vec![Vec::new(); 4];
    let mut worst_one = 0.0f64;
    for k in 10..390 {
        let i = k * 80 + 40;
        let want = sa_gen::fsk_tone(&p, syms[k]);
        per[syms[k] as usize].push(f64::from(x[i]));
        worst_one = worst_one.max((f64::from(x[i]) - want).abs());
    }
    let mut worst = 0.0f64;
    for (s, v) in per.iter_mut().enumerate() {
        v.sort_by(f64::total_cmp);
        worst = worst.max((v[v.len() / 2] - sa_gen::fsk_tone(&p, s as u32)).abs());
    }
    println!("CP-FSK-4 level error: {worst:.4} Hz (median), {worst_one:.2} Hz (single symbol)");
    assert!(worst < 0.5, "{worst}");
    assert!(worst_one < 10.0, "{worst_one}");
}

#[test]
fn phase_detector_c4fm_levels() {
    let sr = 48_000.0;
    let (s, dibits) = sa_gen::c4fm(sr, 12_000.0, 48_000 * 2, 0.5, 9);
    let sig = Signal::new(s, sr, "c4fm");
    let f = phase_detect(&sig, (5_000.0, 19_000.0), None);
    let x = real(&f);
    let mut worst = 0.0f64;
    for (k, &d) in dibits.iter().enumerate().take(9000).skip(20) {
        let i = k * 10 + 5;
        let v = f64::from(x[i]);
        let want = 12_000.0 + sa_gen::c4fm_deviation(d);
        worst = worst.max((v - want).abs());
    }
    println!("C4FM level error at the symbol centres: {worst:.2} Hz");
    assert!(worst < 25.0, "{worst}");
}

#[test]
fn aof_bul_diplo_8_tones() {
    let sr = 8000.0;
    let br = 240.18;
    let p = fsk_p(8, 242.0, br, sr, 1700.0, 6.0, 11);
    let s = sa_gen::add_awgn(&sa_gen::fsk(&p), 20.0, 5);
    let sig = Signal::new(s, sr, "bul");
    let lo = 1700.0 - 4.5 * 242.0;
    let hi = 1700.0 + 4.5 * 242.0;
    let sel = Selection::default()
        .with_freq(lo, hi)
        .with_time(4000, 44_000);
    let ap = aof::default_params(sr, Some(br));
    let r = aof::aof(&sig, &sel, &ap, &no_progress).unwrap();
    let t = &r.tones;
    println!(
        "AOF: {} tones {:?}, spacing {:?}, min element {:?} s, suggested L {:?}",
        t.tones.len(),
        t.tones,
        t.spacing,
        r.min_element_s,
        r.suggested_block
    );
    assert_eq!(t.tones.len(), 8);
    assert!((t.spacing.unwrap() - 242.0).abs() < 1.0);
    for (k, f) in t.tones.iter().enumerate() {
        assert!((f - sa_gen::fsk_tone(&p, k as u32)).abs() < 3.0, "{k}: {f}");
    }
    let me = r.min_element_s.unwrap();
    assert!((me - 1.0 / br).abs() < 0.25 / br, "{me}");
    let sb = r.suggested_block.unwrap() as f64;
    assert!((sb - sr / br / 3.0).abs() <= 3.0, "{sb}");
}

/// JT65A-like: 66-tone grid, 2.69 Hz spacing, 2.69 Bd, about 30 % of the tones used plus
/// the extreme channels.
#[test]
fn count_freqs_jt65_like_grid_66() {
    let sr = 2000.0;
    let br = 2.6917;
    let d = 2.6917;
    let mut used: Vec<u32> = vec![0, 65];
    let mut r = sa_gen::Rng::new(4);
    for k in 1..65 {
        if r.next_u64() % 10 < 3 {
            used.push(k);
        }
    }
    let nsym = 300;
    let syms: Vec<u32> = (0..nsym)
        .map(|i| {
            used[if i < 2 {
                i * (used.len() - 1)
            } else {
                (r.next_u64() % used.len() as u64) as usize
            }]
        })
        .collect();
    let fc0 = 500.0;
    let dev: Vec<f64> = syms.iter().map(|&s| f64::from(s) * d).collect();
    let len = (nsym as f64 / br * sr) as usize;
    let s = sa_gen::fm_symbols(
        &FmParams {
            sample_rate: sr,
            carrier: fc0,
            baud: br,
            len,
            amp: 0.5,
            pulse: FreqPulse::Rect,
            complex: false,
        },
        &dev,
    );
    let s = sa_gen::add_awgn(&s, 15.0, 2);
    let sig = Signal::new(s, sr, "jt65");
    // WF LPF at 4·Br (W-3): Br itself would smear the long JT65 symbols over neighbouring
    // channels (the tones are 2.69 Hz apart, the jumps tens of Hz).
    let mut op = Operation::new(OpKind::PhaseDetector);
    op.params.cutoff_hz = Some(4.0 * br);
    let sel = Selection::default().with_freq(fc0 - 10.0, fc0 + 65.0 * d + 10.0);
    let f = op
        .apply(&sig, &sel, &SignalParams::default(), &no_progress)
        .unwrap()
        .signal;
    let c = histogram::count_freqs_values(real(&f), fc0 + 0.3, fc0 + 65.0 * d - 0.2).unwrap();
    println!(
        "JT65-like: grid {}, Δf {:.4} Hz, {} channels present ({} used), rms {:.3} steps",
        c.grid.n,
        c.grid.step,
        c.grid.channels.len(),
        used.len(),
        c.grid.rms_residual
    );
    assert_eq!(c.grid.n, 66);
    assert!((c.grid.step - d).abs() < 0.02, "{}", c.grid.step);
}

#[test]
fn count_freqs_mfsk_8_16_32_from_phase_detector() {
    let sr = 8000.0;
    for (m, shift, br) in [(8u32, 100.0, 100.0), (16, 50.0, 50.0), (32, 25.0, 31.25)] {
        let p = fsk_p(m, shift, br, sr, 2000.0, 8.0, u64::from(m));
        let s = sa_gen::add_awgn(&sa_gen::fsk(&p), 20.0, 3);
        let sig = Signal::new(s, sr, "mfsk");
        let (a, b) = (sa_gen::fsk_tone(&p, 0), sa_gen::fsk_tone(&p, m - 1));
        let f = phase_detect(&sig, (a - 4.0 * br, b + 4.0 * br), Some(br));
        let c = histogram::count_freqs_values(real(&f), a, b).unwrap();
        println!("MFSK-{m}: grid {}, Δf {:.3}", c.grid.n, c.grid.step);
        assert_eq!(c.grid.n, m as usize);
        assert!((c.grid.step - shift).abs() < 0.5);
    }
}

fn demod_run(f: &Signal, br: f64, m: u32, lo: f64, hi: f64) -> fsk::FskDemodResult {
    let dp = FskDemodParams::new(br, m, lo, hi);
    fsk::demodulate(f, &Selection::default(), &dp, &no_progress).unwrap()
}

#[test]
fn fsk2_ser_vs_snr_and_long_initial_run() {
    let sr = 8000.0;
    let br = 300.0;
    let sps = sr / br;
    // 120 symbols of idle (0) then random bits.
    let mut src: Vec<u32> = vec![0; 120];
    let mut r = sa_gen::Rng::new(77);
    src.extend((0..3000).map(|_| (r.next_u64() & 1) as u32));
    let dev: Vec<f64> = src
        .iter()
        .map(|&s| if s == 1 { 150.0 } else { -150.0 })
        .collect();
    let len = ((src.len() - 4) as f64 * sps) as usize;
    let clean = sa_gen::fm_symbols(
        &FmParams {
            sample_rate: sr,
            carrier: 1800.0,
            baud: br,
            len,
            amp: 0.5,
            pulse: FreqPulse::Rect,
            complex: false,
        },
        &dev,
    );
    println!("FSK-2 300 Bd, shift 300 Hz:  SNR dB   SER");
    for snr in [0.0, 5.0, 10.0, 20.0] {
        let s = sa_gen::add_awgn(&clean, snr, 1);
        let f = phase_detect(&Signal::new(s, sr, "f2"), (1400.0, 2200.0), Some(br));
        let res = demod_run(&f, br, 2, 1650.0, 1950.0);
        let (e, n) = ser(&res, &src, sps);
        println!(
            "                              {snr:>5}   {e:.5} ({n} symbols, clock line {:.1} dB)",
            res.timing.line_db
        );
        if snr >= 10.0 {
            assert_eq!(e, 0.0, "snr {snr}");
        } else {
            assert!(e < 0.02, "snr {snr}: {e}");
        }
        assert!(res.timing.locked);
    }
    // Br 100 ppm off: the tracking keeps the timing (no errors at 20 dB).
    let s = sa_gen::add_awgn(&clean, 20.0, 1);
    let f = phase_detect(&Signal::new(s, sr, "f2"), (1400.0, 2200.0), Some(br));
    let res = demod_run(&f, br * 1.0001, 2, 1650.0, 1950.0);
    let (e, _) = ser(&res, &src, sps);
    assert!(e < 1e-3, "{e}");
    assert!(
        (res.timing.br_tracked - br).abs() < 0.01,
        "{}",
        res.timing.br_tracked
    );
}

#[test]
fn mfsk_4_8_16_32_symbols_equal_source() {
    let sr = 8000.0;
    println!("SER of the discriminator + MFSK demodulator (SNR over the full 4 kHz band):");
    for (m, shift, br) in [
        (4u32, 200.0, 200.0),
        (8, 100.0, 100.0),
        (16, 60.0, 50.0),
        (32, 30.0, 31.25),
    ] {
        let mut last = 1.0;
        for snr in [10.0, 15.0, 20.0] {
            let p = fsk_p(m, shift, br, sr, 2000.0, 6.0, u64::from(m) + 100);
            let s = sa_gen::add_awgn(&sa_gen::fsk(&p), snr, 9);
            let sig = Signal::new(s, sr, "mfsk");
            let (a, b) = (sa_gen::fsk_tone(&p, 0), sa_gen::fsk_tone(&p, m - 1));
            // H band with room for the keying sidelobes (≈ 4·Br beyond the outer tones).
            let f = phase_detect(&sig, (a - 4.0 * br, b + 4.0 * br), Some(br));
            let res = demod_run(&f, br, m, a, b);
            let (e, n) = ser(&res, &sa_gen::fsk_symbols(&p), sr / br);
            println!("MFSK-{m} {br} Bd at {snr} dB: SER {e:.5} over {n} symbols");
            // The discriminator's noise grows with the band (M·shift) while the level step
            // stays one shift: dense MFSK needs more SNR (MFSK-16/32 at 10 dB: 10–20 %).
            if snr >= 20.0 {
                assert_eq!(e, 0.0, "MFSK-{m}");
            } else if m <= 8 {
                assert!(e < 0.01, "MFSK-{m} at {snr} dB: {e}");
            } else {
                assert!(e < 0.3, "MFSK-{m} at {snr} dB: {e}");
            }
            assert!(e <= last);
            last = e;
        }
    }
}

#[test]
fn c4fm_dibits_through_phase_detector_and_mfsk4() {
    let sr = 48_000.0;
    let fc = 12_000.0;
    let (s, dibits) = sa_gen::c4fm(sr, fc, 48_000 * 2, 0.5, 21);
    let s = sa_gen::add_awgn(&s, 25.0, 4);
    let sig = Signal::new(s, sr, "c4fm");
    for br_known in [None, Some(4800.0)] {
        let f = phase_detect(&sig, (5_000.0, 19_000.0), br_known);
        let res = demod_run(&f, 4800.0, 4, fc - 1800.0, fc + 1800.0);
        let map = BitMapping {
            custom: Some(demod::parse_map(APCO25_MAP, 4).unwrap()),
            ..BitMapping::default()
        };
        let (_, bits) = demod::map_symbols(&res.symbols, 4, &map);
        // Align: the first instant's symbol index.
        let k0 = (res.instants[0] / 10.0 - 0.5).round() as usize;
        let mut err = 0;
        let n = res.symbols.len().min(dibits.len() - k0) - 2;
        for i in 1..n {
            let d = dibits[k0 + i];
            if bits[2 * i] != (d >> 1) & 1 || bits[2 * i + 1] != d & 1 {
                err += 1;
            }
        }
        println!(
            "C4FM (LPF {:?}): {err} dibit errors of {n}",
            br_known.map(|b| fsk::AUTO_LPF_BR_FACTOR * b)
        );
        assert_eq!(err, 0);
        // FSK-2 at the sync instant shows the 4 levels (D-3).
        let mut dp = FskDemodParams::new(4800.0, 2, fc - 1800.0, fc + 1800.0);
        dp.threshold = Some(fc);
        let r2 = fsk::demodulate(&f, &Selection::default(), &dp, &no_progress).unwrap();
        let pk = histogram::find_peaks(&r2.sync_hist, (fc - 2500.0, fc + 2500.0), 1.5, 0.05);
        assert_eq!(pk.len(), 4, "{pk:?}");
    }
}

#[test]
fn d31_h_and_bt() {
    let sr = 8000.0;
    let br = 500.0;
    let fc = 2000.0;
    let band = (fc - 900.0, fc + 900.0);
    // FSK h = 0.5 / 0.6 / 1.0 (rectangular).
    for h in [0.5, 0.6, 1.0] {
        let p = fsk_p(2, h * br, br, sr, fc, 4.0, 5);
        let s = sa_gen::add_awgn(&sa_gen::fsk(&p), 30.0, 2);
        let f = phase_detect(&Signal::new(s, sr, "fsk"), band, None);
        let x = real(&f);
        let r = fsk::fsk_shape(x, (0, x.len()), sr, br, None).unwrap();
        println!(
            "FSK h {h}: {} (h {:.4}, BT fit {:.2})",
            r.label, r.h, r.bt_fit
        );
        assert!((r.h - h).abs() < 0.02, "{h}: {}", r.h);
        assert!(r.bt.is_none(), "{h}: {r:?}");
    }
    // GMSK BT 0.3 / 0.25, with and without the auto LPF of the phase detector.
    for bt in [0.3, 0.25] {
        for br_known in [None, Some(br)] {
            let s = sa_gen::msk(&sa_gen::MskParams {
                sample_rate: sr,
                carrier: fc,
                baud: br,
                len: 32_000,
                amp: 0.5,
                bt: Some(bt),
                complex: false,
                seed: 8,
            });
            let s = sa_gen::add_awgn(&s, 30.0, 3);
            let f = phase_detect(&Signal::new(s, sr, "gmsk"), band, br_known);
            let x = real(&f);
            let lpf = br_known.map(|b| (fsk::AUTO_LPF_BR_FACTOR * b, 1));
            let r = fsk::fsk_shape(x, (0, x.len()), sr, br, lpf).unwrap();
            println!("GMSK BT {bt} (LPF {lpf:?}): {}", r.label);
            assert!((r.h - 0.5).abs() < 0.02, "{}", r.h);
            assert!((r.bt.unwrap() - bt).abs() < 0.05, "{bt}: {r:?}");
        }
    }
    // GFSK h 0.65, BT 0.5.
    let mut rng = sa_gen::Rng::new(3);
    let dev: Vec<f64> = (0..2200)
        .map(|_| {
            if rng.next_u64() & 1 == 1 {
                0.325 * br
            } else {
                -0.325 * br
            }
        })
        .collect();
    let s = sa_gen::fm_symbols(
        &FmParams {
            sample_rate: sr,
            carrier: fc,
            baud: br,
            len: 32_000,
            amp: 0.5,
            pulse: FreqPulse::Gaussian { bt: 0.5 },
            complex: false,
        },
        &dev,
    );
    let f = phase_detect(
        &Signal::new(sa_gen::add_awgn(&s, 30.0, 1), sr, "gfsk"),
        band,
        None,
    );
    let x = real(&f);
    let r = fsk::fsk_shape(x, (0, x.len()), sr, br, None).unwrap();
    println!("GFSK: {}", r.label);
    assert!((r.h - 0.65).abs() < 0.02);
    assert!((r.bt.unwrap() - 0.5).abs() < 0.08);
    assert!(r.label.starts_with("GFSK"));
}

#[test]
fn perf_phase_detector_and_mfsk_demod_48k() {
    if cfg!(debug_assertions) {
        return;
    }
    let sr = 48_000.0;
    let secs = 60.0;
    let p = fsk_p(8, 400.0, 400.0, sr, 6000.0, secs, 1);
    let s = sa_gen::add_awgn(&sa_gen::fsk(&p), 20.0, 1);
    let sig = Signal::new(s, sr, "perf");
    let t0 = std::time::Instant::now();
    let f = phase_detect(&sig, (4000.0, 8000.0), Some(400.0));
    let t1 = t0.elapsed().as_secs_f64();
    let res = demod_run(&f, 400.0, 8, 4600.0, 7400.0);
    let t2 = t0.elapsed().as_secs_f64();
    println!(
        "60 s @ 48 kHz: phase detector {t1:.3} s, + MFSK-8 demod {:.3} s → {:.0}× real time ({} symbols)",
        t2 - t1,
        secs / t2,
        res.symbols.len()
    );
    assert!(secs / t2 >= 10.0);
}
