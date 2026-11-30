//! Tester M5 — universal MFSK demodulator (D-10…D-14): SER vs Es/N0 for MFSK-4…64, level
//! lines (equal spacing, extremes extended, individual lines), Gray vs natural, code map /
//! HEX round trip, C4FM dibits under the APCO-25 preset, under the D-14 example map entered
//! as custom, inverted spectrum, double half-wave detector (D-4).

mod m5t_common;

use m5t_common::*;
use sa_analysis::fsk::{self, BitMapping, FskDemodParams, bitview, demod};
use sa_analysis::phaseplane::BitFormat;
use sa_core::{Selection, Signal};
use sa_dsp::no_progress;
use sa_gen::FreqPulse;

fn rand_syms(n: usize, m: u32, seed: u64) -> Vec<u32> {
    let mut r = sa_gen::Rng::new(seed);
    (0..n)
        .map(|_| (r.next_u64() % u64::from(m)) as u32)
        .collect()
}

/// MFSK-M, h = 1 (spacing = Br), through the phase detector (H band = tones ± Br, auto LPF).
#[test]
fn mfsk_ser_vs_esn0() {
    let sr = 8000.0;
    println!("MFSK SER vs Es/N0 (spacing = Br, H band tones ± Br, LPF 1.5·Br); union bound of");
    println!("non-coherent orthogonal MFSK (M−1)/2·e^(−Es/2N0) for reference:");
    println!(
        "   M     Br   Es/N0:   10        15        20        25        30   | theory SER 1e-2 | measured"
    );
    let mut fails = Vec::new();
    for (m, br) in [
        (4u32, 200.0),
        (8, 150.0),
        (16, 100.0),
        (32, 62.5),
        (64, 31.25),
    ] {
        let nsym = 12_000usize.min((400.0 * br) as usize);
        let src = rand_syms(nsym, m, u64::from(m));
        let fc = 2000.0;
        let dev: Vec<f64> = src
            .iter()
            .map(|&s| (f64::from(s) - f64::from(m - 1) / 2.0) * br)
            .collect();
        let clean = fm(sr, fc, br, &dev, FreqPulse::Rect, false);
        let lo = fc - f64::from(m - 1) / 2.0 * br;
        let hi = fc + f64::from(m - 1) / 2.0 * br;
        let band = (lo - br, hi + br);
        let mut row = format!("  {m:3} {br:6}        ");
        let mut curve = Vec::new();
        let mut last = 1.0;
        for esn0 in [10.0, 15.0, 20.0, 25.0, 30.0] {
            let x = awgn_esn0(&clean, sr, br, esn0, 7);
            let f = pd(&Signal::new(x, sr, "mfsk"), band, Some(br));
            let r = demod(&f, br, m, lo, hi);
            let (e, _) = ser(&r, &src, sr / br);
            row.push_str(&format!("{e:.2e}  "));
            curve.push((esn0, e));
            if e > last + 0.002 {
                fails.push(format!("MFSK-{m}: SER not monotone at {esn0} dB"));
            }
            last = e;
            if esn0 >= 30.0 && e > 1e-3 {
                fails.push(format!("MFSK-{m}: SER {e} at 30 dB"));
            }
        }
        // Union bound = 1e-2 at Es/N0 = 2·ln(50(M−1)).
        let th = 10.0 * (2.0 * (50.0 * (f64::from(m) - 1.0)).ln()).log10();
        let me = crossing(&curve, 1e-2).unwrap_or(f64::NAN);
        println!("{row}| {th:.1} dB | {me:.1} dB (loss {:.1} dB)", me - th);
    }
    assert!(fails.is_empty(), "{fails:#?}");
}

/// D-10 / D-11: equally spaced lines between the markers; values beyond the markers belong
/// to the extreme levels; individual lines fix unequal levels.
#[test]
fn level_lines_equal_spacing_extremes_and_individual() {
    let p = FskDemodParams::new(100.0, 8, 1000.0, 1700.0);
    let l = p.lines();
    assert_eq!(l.len(), 8);
    for (k, v) in l.iter().enumerate() {
        assert!((v - (1000.0 + 100.0 * k as f64)).abs() < 1e-9);
    }
    // Markers swapped give the same lines.
    assert_eq!(FskDemodParams::new(100.0, 8, 1700.0, 1000.0).lines(), l);
    let sr = 8000.0;
    let br = 100.0;
    let src = rand_syms(1200, 4, 3);
    // Unequal levels (C4FM-like with a compressed outer level): −900, −300, +300, +550.
    let lv = [-900.0, -300.0, 300.0, 550.0];
    let dev: Vec<f64> = src.iter().map(|&s| lv[s as usize]).collect();
    let x = fm(sr, 2000.0, br, &dev, FreqPulse::Rect, false);
    let f = pd(
        &Signal::new(sa_gen::add_awgn(&x, 30.0, 1), sr, "lv"),
        (800.0, 3000.0),
        Some(br),
    );
    // Markers on the extremes, equal lines (1100, 1583, 2067, 2550): the level at 2300 sits
    // 0.48 step from line 2 — flagged ambiguous (> 0.35 step).
    let r = demod(&f, br, 4, 1100.0, 2550.0);
    let (e_eq, _) = ser(&r, &src, sr / br);
    // Individual lines on the real levels: no errors.
    let mut dp = FskDemodParams::new(br, 4, 1100.0, 2550.0);
    dp.level_lines = Some(lv.iter().map(|d| 2000.0 + d).collect());
    let r2 = fsk::demodulate(&f, &Selection::default(), &dp, &no_progress).unwrap();
    let (e_ind, _) = ser(&r2, &src, sr / br);
    println!(
        "unequal levels: equal lines SER {e_eq:.4} (ambiguous {:.3}), individual lines SER {e_ind:.4} (ambiguous {:.3})",
        r.ambiguous, r2.ambiguous
    );
    println!(
        "  equal lines: {:?}",
        r.level_stats
            .iter()
            .map(|s| (s.line, s.mean, s.count))
            .collect::<Vec<_>>()
    );
    println!(
        "  individual:  {:?}",
        r2.level_stats
            .iter()
            .map(|s| (s.line, s.mean, s.count))
            .collect::<Vec<_>>()
    );
    assert_eq!(e_ind, 0.0);
    assert!(r2.ambiguous < r.ambiguous);
    for s in &r2.level_stats {
        assert!((s.mean - s.line).abs() < 15.0, "{s:?}");
    }
    // D-11: markers placed 30 % of a step inside the extreme tones — the extremes still
    // capture the outer tones.
    let src8 = rand_syms(1500, 8, 9);
    let dev8: Vec<f64> = src8.iter().map(|&s| (f64::from(s) - 3.5) * 100.0).collect();
    let x8 = fm(sr, 2000.0, br, &dev8, FreqPulse::Rect, false);
    let f8 = pd(
        &Signal::new(sa_gen::add_awgn(&x8, 30.0, 2), sr, "8"),
        (1550.0, 2450.0),
        Some(br),
    );
    let r8 = demod(&f8, br, 8, 1650.0 + 30.0, 2350.0 - 30.0);
    let (e8, _) = ser(&r8, &src8, sr / br);
    println!("MFSK-8, markers 30 Hz inside the extreme tones: SER {e8:.4}");
    // Inner lines move by up to 0.3·(1 − 2/7) step → still decided correctly at 30 dB.
    assert_eq!(e8, 0.0);
}

#[test]
fn gray_natural_code_map_and_hex_round_trip() {
    let sr = 8000.0;
    let br = 100.0;
    for m in [4u32, 8, 16, 32, 64] {
        let src = rand_syms(800, m, u64::from(m) + 5);
        let shift = (2400.0 / f64::from(m - 1)).min(100.0);
        let dev: Vec<f64> = src
            .iter()
            .map(|&s| (f64::from(s) - f64::from(m - 1) / 2.0) * shift)
            .collect();
        let x = fm(sr, 2000.0, br, &dev, FreqPulse::Rect, false);
        let lo = 2000.0 - f64::from(m - 1) / 2.0 * shift;
        let hi = 2000.0 + f64::from(m - 1) / 2.0 * shift;
        let f = pd(
            &Signal::new(sa_gen::add_awgn(&x, 50.0, 3), sr, "g"),
            (lo - 300.0, hi + 300.0),
            Some(br),
        );
        let r = demod(&f, br, m, lo, hi);
        let k0 = (r.instants[0] / (sr / br) - 0.5).round() as usize;
        let ref_syms = &src[k0..k0 + r.symbols.len()];
        let (e, _) = ser(&r, &src, sr / br);
        assert_eq!(e, 0.0, "MFSK-{m}");
        let nb = demod::bits_per_symbol(m) as usize;
        for gray in [false, true] {
            let map = BitMapping {
                gray,
                ..BitMapping::default()
            };
            let (codes, bits) = demod::map_symbols(&r.symbols, m, &map);
            assert_eq!(codes, r.symbols);
            assert_eq!(bits.len(), nb * codes.len());
            // Independent reference: natural / Gray of the source symbols, MSB first.
            for (i, &s) in ref_syms.iter().enumerate() {
                let v = if gray { s ^ (s >> 1) } else { s };
                for b in 0..nb {
                    assert_eq!(
                        u32::from(bits[i * nb + b]),
                        (v >> (nb - 1 - b)) & 1,
                        "M {m} gray {gray} sym {i}"
                    );
                }
            }
            // HEX output parses back to the same bits (byte padding at the end only).
            let hex = demod::format_bits(&bits, &codes, m, BitFormat::Hex);
            let back = bitview::parse_bits(&hex, bitview::guess_format(&hex));
            assert!(
                back.len() >= bits.len() && back.len() < bits.len() + 8,
                "M {m}"
            );
            assert_eq!(&back[..bits.len()], &bits[..], "M {m} hex");
            assert!(hex.contains(&b'x'));
        }
        // Code map: one character per symbol, decodes back to the symbol index.
        let cm = demod::format_bits(&[], &r.symbols, m, BitFormat::Symbols);
        assert_eq!(cm.len(), r.symbols.len());
        let table: &[u8] = if m <= 32 {
            b"0123456789ABCDEFGHIJKLMNOPQRSTUV"
        } else {
            b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz+/"
        };
        let dec: Vec<u32> = cm
            .iter()
            .map(|c| table.iter().position(|t| t == c).unwrap() as u32)
            .collect();
        assert_eq!(dec, r.symbols, "M {m} code map");
        println!(
            "MFSK-{m}: natural/Gray bits, HEX and code map round trip OK ({} symbols)",
            r.symbols.len()
        );
    }
    // Large alphabets (> 64): HEX symbol codes with `x` separators.
    assert_eq!(
        demod::format_bits(&[], &[255, 0, 66], 256, BitFormat::Symbols),
        b"FFx00x42"
    );
}

fn dibit_errors(bits: &[u8], dibits: &[u8], k0: usize) -> (usize, usize) {
    let n = (bits.len() / 2).min(dibits.len() - k0) - 1;
    let mut err = 0;
    for i in 1..n {
        let d = dibits[k0 + i];
        if bits[2 * i] != (d >> 1) & 1 || bits[2 * i + 1] != d & 1 {
            err += 1;
        }
    }
    (err, n - 1)
}

/// C4FM (APCO-25, raised-cosine α 0.2): dibits under the APCO preset, under the D-14
/// example map typed as custom, inverted spectrum, double half-wave detector.
#[test]
fn c4fm_maps_inversion_and_rectify() {
    let sr = 48_000.0;
    let fc = 12_000.0;
    let (s, dibits) = sa_gen::c4fm(sr, fc, 48_000 * 2, 0.5, 33);
    let sig = Signal::new(awgn_esn0(&s, sr, 4800.0, 30.0, 4), sr, "c4fm");
    let f = pd(&sig, (8_000.0, 16_000.0), Some(4800.0));
    let r = demod(&f, 4800.0, 4, fc - 1800.0, fc + 1800.0);
    let sps = sr / 4800.0;
    let k0 = (r.instants[0] / sps - 0.5).round() as usize;
    let apco = BitMapping {
        custom: Some(demod::parse_map(demod::APCO25_MAP, 4).unwrap()),
        ..BitMapping::default()
    };
    let (_, b_apco) = demod::map_symbols(&r.symbols, 4, &apco);
    let (e_apco, n) = dibit_errors(&b_apco, &dibits, k0);
    println!(
        "C4FM 30 dB, APCO-25 preset ({}): {e_apco} dibit errors of {n}",
        demod::APCO25_MAP
    );
    // D-14 example map from the requirements, typed as a custom map.
    let req = BitMapping {
        custom: Some(demod::parse_map("0→10, 1→00, 2→01, 3→11", 4).unwrap()),
        ..BitMapping::default()
    };
    let (_, b_req) = demod::map_symbols(&r.symbols, 4, &req);
    let (e_req, _) = dibit_errors(&b_req, &dibits, k0);
    // Which source dibit does each level carry?
    let mut conf = [[0usize; 4]; 4];
    for (i, &s) in r.symbols.iter().enumerate().skip(1) {
        if k0 + i < dibits.len() {
            conf[s as usize][dibits[k0 + i] as usize] += 1;
        }
    }
    println!(
        "  D-14 example map 0→10,1→00,2→01,3→11 as custom: {e_req} dibit errors of {n} ({:.1} %)",
        100.0 * e_req as f64 / n as f64
    );
    println!("  level (lowest freq first) → source dibits 00/01/10/11: {conf:?}");
    assert_eq!(e_apco, 0);
    // Inverted spectrum (e.g. LSB receiver): APCO map fails, Invert restores it.
    let dev: Vec<f64> = dibits.iter().map(|&d| -sa_gen::c4fm_deviation(d)).collect();
    let si = sa_gen::fm_symbols(
        &sa_gen::FmParams {
            sample_rate: sr,
            carrier: fc,
            baud: 4800.0,
            len: 96_000,
            amp: 0.5,
            pulse: FreqPulse::RaisedCosine { alpha: 0.2 },
            complex: false,
        },
        &dev,
    );
    let fi = pd(
        &Signal::new(awgn_esn0(&si, sr, 4800.0, 30.0, 5), sr, "inv"),
        (8_000.0, 16_000.0),
        Some(4800.0),
    );
    let ri = demod(&fi, 4800.0, 4, fc - 1800.0, fc + 1800.0);
    let k0i = (ri.instants[0] / sps - 0.5).round() as usize;
    let (_, b1) = demod::map_symbols(&ri.symbols, 4, &apco);
    let (e1, n1) = dibit_errors(&b1, &dibits, k0i);
    let apco_inv = BitMapping {
        invert: true,
        ..apco.clone()
    };
    let (_, b2) = demod::map_symbols(&ri.symbols, 4, &apco_inv);
    let (e2, _) = dibit_errors(&b2, &dibits, k0i);
    println!("inverted spectrum: APCO map {e1}/{n1} dibit errors, APCO + Invert {e2}/{n1}");
    assert!(e1 > n1 / 2);
    assert_eq!(e2, 0);
    // D-4 double half-wave: |x − centre| folds ±600 / ±1800 into two levels 600 / 1800.
    let mut dp = FskDemodParams::new(4800.0, 2, 600.0, 1800.0);
    dp.rectify = true;
    // Rectification centre fixed at the carrier (raw domain); markers (and the default
    // decision line, 1200) on the folded levels. (Reviewer M5 #1: the centre is no longer
    // taken from the threshold, which lives in the folded domain.)
    dp.rect_centre = Some(fc);
    let rr = fsk::demodulate(&f, &Selection::default(), &dp, &no_progress).unwrap();
    let mut e = 0;
    let mut nn = 0;
    for (i, &s) in rr.symbols.iter().enumerate().skip(1) {
        let k = (rr.instants[i] / sps - 0.5).round() as usize;
        if k >= dibits.len() {
            break;
        }
        let outer = sa_gen::c4fm_deviation(dibits[k]).abs() > 1000.0;
        nn += 1;
        e += usize::from((s == 1) != outer);
    }
    println!("double half-wave (threshold {fc}, folded markers 600/1800): {e} errors of {nn}");
    assert_eq!(e, 0);
}

/// C4FM SER vs Es/N0 (4 levels, APCO map) — reference numbers.
#[test]
fn c4fm_ser_vs_esn0() {
    let sr = 48_000.0;
    let fc = 12_000.0;
    let (s, dibits) = sa_gen::c4fm(sr, fc, 48_000 * 5, 0.5, 34);
    println!("C4FM 4800 Bd (RC α 0.2), H band 8–16 kHz, LPF 1.5·Br: Es/N0 → SER");
    let mut last = 1.0;
    for esn0 in [10.0, 14.0, 18.0, 22.0, 26.0] {
        let sig = Signal::new(awgn_esn0(&s, sr, 4800.0, esn0, 6), sr, "c");
        let f = pd(&sig, (8_000.0, 16_000.0), Some(4800.0));
        let r = demod(&f, 4800.0, 4, fc - 1800.0, fc + 1800.0);
        let src: Vec<u32> = dibits
            .iter()
            .map(|&d| match sa_gen::c4fm_deviation(d) as i32 {
                -1800 => 0,
                -600 => 1,
                600 => 2,
                _ => 3,
            })
            .collect();
        let (e, n) = ser(&r, &src, sr / 4800.0);
        println!("  {esn0:4} dB: SER {e:.2e} ({n} symbols)");
        assert!(e <= last + 1e-3);
        last = e;
    }
    assert!(last < 1e-3, "SER {last} at 26 dB");
}
