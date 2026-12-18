//! D-2 / D-3 tester suite for the point-sample level display and the manual phase / Br
//! workflow (forum report: OQPSK 24 kBd at 4 samples per symbol through the phase detector).
//!
//! * Golden low-sps signals (3…5 samples per symbol, non-integer ratios): MSK, GMSK, CP-FSK-2,
//!   MFSK-4 and C4FM (raw 4 levels and folded by the double half-wave detector) show flat
//!   bands with dark gaps between adjacent levels in every column.
//! * A Br error of a few ppm with manual phase, scrolled deep into a long fragment: the lines
//!   open up to the right of the display's left edge (the re-anchoring pivot), the left edge
//!   stays clean, and stepping the Br back straightens them again.
//! * The whole window driven headlessly: auto-phase check box off, BR ▼ / ▲ spinners, a Br
//!   step whose job was still pending when the check box was unticked, a session restoring a
//!   manual phase / Br (never re-anchored), the input filter's crop (record-index instants).
//! * Oversampled FSK (50 Bd at 8 kHz) visible at auto fit and at 1 bpp; zoomed-in dashes at
//!   the left / right edges, past the end, odd sizes, NaN / out-of-range values.

use super::*;
use eframe::egui::accesskit;
use std::time::{Duration, Instant};

// ------------------------------------------------------------------ helpers

/// Phase-detector output of `x` (I/Q or real) on `band`.
fn pd(x: &sa_core::Samples, sr: f64, band: (f64, f64)) -> Signal {
    let z =
        sa_dsp::discriminator::phase_detector(x, sr, Some(band), None, true, &sa_dsp::no_progress)
            .unwrap();
    Signal::new(z.into(), sr, "pd")
}

fn lit(img: &ColorImage, x: usize, y: usize) -> bool {
    img.pixels[y * img.size[0] + x] != Color32::BLACK
}

/// Row of value `v` in an image of `h` rows over `(vlo, vhi)` (as `level_image` maps it).
fn row_of(v: f64, (vlo, vhi): (f64, f64), h: usize) -> usize {
    (((vhi - v) / (vhi - vlo)) * h as f64)
        .floor()
        .clamp(0.0, h as f64 - 1.0) as usize
}

/// Columns `xs` with a lit pixel in the value band `lo..hi`.
fn cols_lit_in(
    img: &ColorImage,
    xs: std::ops::Range<usize>,
    (lo, hi): (f64, f64),
    view: (f64, f64),
) -> usize {
    let h = img.size[1];
    let (y0, y1) = (row_of(hi, view, h), row_of(lo, view, h));
    xs.filter(|&x| (y0..=y1).any(|y| lit(img, x, y))).count()
}

/// Gaps between adjacent `levels` (ascending): the middle ±`frac` of the spacing.
fn gaps(levels: &[f64], frac: f64) -> Vec<(f64, f64)> {
    levels
        .windows(2)
        .map(|w| {
            let (m, d) = (0.5 * (w[0] + w[1]), w[1] - w[0]);
            (m - frac * d, m + frac * d)
        })
        .collect()
}

/// Bands around `levels`: ±`frac` of the smallest spacing.
fn bands(levels: &[f64], frac: f64) -> Vec<(f64, f64)> {
    let d = levels
        .windows(2)
        .map(|w| w[1] - w[0])
        .fold(f64::INFINITY, f64::min);
    levels
        .iter()
        .map(|&l| (l - frac * d, l + frac * d))
        .collect()
}

/// Instant of `r` nearest to sample `t`.
fn nearest(r: &FskDemodResult, t: f64) -> f64 {
    r.instants
        .iter()
        .copied()
        .min_by(|a, b| (a - t).abs().total_cmp(&(b - t).abs()))
        .unwrap()
}

// ------------------------------------------------------------------ golden low-sps signals

struct Case {
    name: &'static str,
    sig: Signal,
    br: f64,
    /// Demodulator levels and markers.
    levels: u32,
    lo: f64,
    hi: f64,
    /// Double half-wave detector centred here.
    rect: Option<f64>,
    /// Nominal levels at the instants (folded when `rect`): the gaps between them are dark.
    nominal: Vec<f64>,
}

fn cases() -> Vec<Case> {
    let mut v = Vec::new();
    // MSK at 3.3 samples per symbol (±Br/4).
    {
        let (sr, br) = (8000.0, 2424.24);
        let x = sa_gen::msk(&sa_gen::MskParams {
            sample_rate: sr,
            carrier: 0.0,
            baud: br,
            len: 60_000,
            amp: 0.5,
            bt: None,
            complex: true,
            seed: 3,
        });
        let d = br / 4.0;
        v.push(Case {
            name: "MSK 3.30 sps",
            sig: pd(&x, sr, (-br, br)),
            br,
            levels: 2,
            lo: -d,
            hi: d,
            rect: None,
            nominal: vec![-d, d],
        });
    }
    // GMSK BT 0.3 at 5.07 samples per symbol.
    {
        let (sr, br) = (12_000.0, 2366.0);
        let x = sa_gen::msk(&sa_gen::MskParams {
            sample_rate: sr,
            carrier: 0.0,
            baud: br,
            len: 80_000,
            amp: 0.5,
            bt: Some(0.3),
            complex: true,
            seed: 4,
        });
        let d = br / 4.0;
        v.push(Case {
            name: "GMSK 5.07 sps",
            sig: pd(&x, sr, (-br, br)),
            br,
            levels: 2,
            lo: -d,
            hi: d,
            rect: None,
            nominal: vec![-d, d],
        });
    }
    // CP-FSK-2 (h = 1) at 3.675 samples per symbol.
    {
        let (sr, br, shift) = (11_025.0, 3000.0, 3000.0);
        let p = sa_gen::FskParams {
            sample_rate: sr,
            carrier: 0.0,
            shift,
            levels: 2,
            baud: br,
            len: 60_000,
            amp: 0.5,
            complex: true,
            seed: 5,
        };
        let x = sa_gen::fsk(&p);
        let t: Vec<f64> = (0..2).map(|s| sa_gen::fsk_tone(&p, s)).collect();
        v.push(Case {
            name: "FSK-2 3.675 sps",
            sig: pd(&x, sr, (t[0] - shift, t[1] + shift)),
            br,
            levels: 2,
            lo: t[0],
            hi: t[1],
            rect: None,
            nominal: t,
        });
    }
    // MFSK-4 (h = 1) at 4.32 samples per symbol.
    {
        let (sr, br, shift) = (16_000.0, 3700.0, 3700.0);
        let p = sa_gen::FskParams {
            sample_rate: sr,
            carrier: 0.0,
            shift,
            levels: 4,
            baud: br,
            len: 80_000,
            amp: 0.5,
            complex: true,
            seed: 6,
        };
        let x = sa_gen::fsk(&p);
        let t: Vec<f64> = (0..4).map(|s| sa_gen::fsk_tone(&p, s)).collect();
        v.push(Case {
            name: "MFSK-4 4.32 sps",
            sig: pd(&x, sr, (t[0] - 0.5 * shift, t[3] + 0.5 * shift)),
            br,
            levels: 4,
            lo: t[0],
            hi: t[3],
            rect: None,
            nominal: t,
        });
    }
    // C4FM (4800 Bd, ±600 / ±1800 Hz) at 20 kHz: 4.1667 samples per symbol; raw and folded.
    {
        let (sr, fc) = (20_000.0, 5000.0);
        let (x, _) = sa_gen::c4fm(sr, fc, 80_000, 0.5, 7);
        let s = pd(&x, sr, (fc - 3000.0, fc + 3000.0));
        v.push(Case {
            name: "C4FM 4.17 sps",
            sig: s.clone(),
            br: 4800.0,
            levels: 4,
            lo: fc - 1800.0,
            hi: fc + 1800.0,
            rect: None,
            nominal: vec![fc - 1800.0, fc - 600.0, fc + 600.0, fc + 1800.0],
        });
        v.push(Case {
            name: "C4FM 4.17 sps, double half-wave",
            sig: s,
            br: 4800.0,
            levels: 2,
            lo: 600.0,
            hi: 1800.0,
            rect: Some(fc),
            nominal: vec![600.0, 1800.0],
        });
    }
    v
}

fn params_of(c: &Case) -> FskDemodParams {
    let mut dp = FskDemodParams::new(c.br, c.levels, c.lo, c.hi);
    if let Some(fc) = c.rect {
        dp.rectify = true;
        dp.rect_centre = Some(fc);
    }
    dp
}

/// D-3 golden: at 3.3…5.1 samples per symbol (non-integer) every gap between adjacent levels
/// is dark in (nearly) every column and every level's band is lit, at auto fit (all symbols
/// across 600 columns) — with auto phase and with the adopted manual phase; with a little
/// noise (Es/N0 well above the decision limit) the gaps stay almost dark.
#[test]
fn golden_low_sps_flat_bands_dark_gaps() {
    let size = [600usize, 240usize];
    for c in cases() {
        let span = c.nominal[c.nominal.len() - 1] - c.nominal[0];
        let view = (
            c.nominal[0] - 0.4 * span,
            c.nominal[c.nominal.len() - 1] + 0.4 * span,
        );
        let sel = Selection::default().with_time(2_000, c.sig.info.len - 2_000);
        let mut dp = params_of(&c);
        let auto = fsk::demodulate(&c.sig, &sel, &dp, &sa_dsp::no_progress).unwrap();
        dp.auto_phase = false;
        dp.phase = auto.timing.phase.rem_euclid(1.0);
        let man = fsk::demodulate(&c.sig, &sel, &dp, &sa_dsp::no_progress).unwrap();
        for (what, r) in [("auto", &auto), ("manual", &man)] {
            let n = r.values.len();
            let spp = n as f64 / size[0] as f64;
            let img = level_image(r, 0, spp, size, view, 0.0);
            let xs = 0..size[0] - 2;
            let nc = xs.len();
            let g: Vec<usize> = gaps(&c.nominal, 0.15)
                .into_iter()
                .map(|g| cols_lit_in(&img, xs.clone(), g, view))
                .collect();
            let b: Vec<usize> = bands(&c.nominal, 0.2)
                .into_iter()
                .map(|b| cols_lit_in(&img, xs.clone(), b, view))
                .collect();
            println!(
                "{} [{what}]: sps {:.4}, {n} symbols, line {:.1} dB, gap columns lit {g:?}, band columns lit {b:?} of {nc}",
                c.name,
                c.sig.info.sample_rate / c.br,
                r.timing.line_db
            );
            for (i, &k) in g.iter().enumerate() {
                assert!(
                    k * 100 <= nc,
                    "{} [{what}]: gap {i} lit in {k}/{nc} columns",
                    c.name
                );
            }
            for (i, &k) in b.iter().enumerate() {
                assert!(
                    k * 100 >= 95 * nc,
                    "{} [{what}]: band {i} lit only in {k}/{nc} columns",
                    c.name
                );
            }
        }
    }
}

/// D-3 with noise: GMSK at 4 sps and 20 dB SNR (in the PD band) — the gap stays mostly dark
/// (a few dots), the bands are lit; the old ±0.3-symbol cloud had no gap at all here.
#[test]
fn low_sps_with_noise_keeps_a_gap() {
    let (sr, br) = (9600.0, 2400.12);
    let x = sa_gen::msk(&sa_gen::MskParams {
        sample_rate: sr,
        carrier: 0.0,
        baud: br,
        len: 80_000,
        amp: 0.5,
        bt: Some(0.3),
        complex: true,
        seed: 21,
    });
    let x = sa_gen::add_awgn(&x, 20.0, 99);
    let s = pd(&x, sr, (-2400.0, 2400.0));
    let sel = Selection::default().with_time(4_000, 76_000);
    let dp = FskDemodParams::new(br, 2, -600.0, 600.0);
    let r = fsk::demodulate(&s, &sel, &dp, &sa_dsp::no_progress).unwrap();
    let size = [600usize, 240usize];
    let view = (-900.0, 900.0);
    let img = level_image(&r, 0, r.values.len() as f64 / 600.0, size, view, 0.0);
    let g = cols_lit_in(&img, 0..598, (-120.0, 120.0), view);
    let hi = cols_lit_in(&img, 0..598, (420.0, 700.0), view);
    let lo = cols_lit_in(&img, 0..598, (-700.0, -420.0), view);
    println!("GMSK 4 sps, 20 dB: gap columns lit {g}, bands {hi} / {lo} of 598");
    assert!(g * 10 < 598, "gap lit in {g} columns");
    assert!(hi > 590 && lo > 590);
}

// ------------------------------------------------------------------ ppm Br error, deep scroll

/// GMSK BT 0.3 at 2400.12 Bd / 9600 Hz (I/Q) after the phase detector, `len` samples.
fn gmsk_pd(len: usize, seed: u64) -> (Signal, f64) {
    let (sr, br) = (9600.0, 2400.12);
    let x = sa_gen::msk(&sa_gen::MskParams {
        sample_rate: sr,
        carrier: 0.0,
        baud: br,
        len,
        amp: 0.5,
        bt: Some(0.3),
        complex: true,
        seed,
    });
    (pd(&x, sr, (-2400.0, 2400.0)), br)
}

fn window(s: &Signal, sel: Selection, br: f64) -> FskWin {
    let mut w = FskWin::new(
        41,
        DocId(1),
        "t",
        s.clone(),
        sel,
        &SignalParams::default(),
        &Shared::default(),
        2,
        None,
    );
    w.params = FskDemodParams::new(br, 2, -600.0, 600.0);
    w
}

/// D-2 workflow at a few ppm: a 300 000-symbol GMSK record, auto phase found, A off, scrolled
/// to symbol 100 000. The Br entered 5 ppm high (0.012 Bd: three spinner steps) re-anchors at
/// the left edge: the first columns stay open, the far right fills (0.75 symbol of slip over
/// the 150 000 symbols shown). Without the re-anchoring the left edge itself would be off by
/// 0.5 symbol. Stepping back restores the phase exactly and the display is straight.
#[test]
fn ppm_br_error_deep_in_a_long_fragment() {
    let t0 = Instant::now();
    let (s, br) = gmsk_pd(1_200_000, 31);
    let sr = s.info.sample_rate;
    let sel = Selection::default().with_time(2_000, 1_198_000);
    let mut w = window(&s, sel, br);
    let r = fsk::demodulate(&s, &sel, &w.params, &sa_dsp::no_progress).unwrap();
    assert!(r.timing.locked);
    w.set_result(r);
    let before = w.params.clone();
    w.params.auto_phase = false;
    w.follow_phase_edits(&before);
    let m0 = fsk::demodulate(&s, &sel, &w.params, &sa_dsp::no_progress).unwrap();
    w.set_result(m0.clone());
    w.pos = 100_000;
    let size = [600usize, 200usize];
    let view = (-900.0, 900.0);
    let spp = 250.0;
    let gap = (-150.0, 150.0);
    let img = level_image(&m0, w.pos, spp, size, view, 0.0);
    let g0 = cols_lit_in(&img, 0..600, gap, view);
    assert_eq!(g0, 0, "right Br, manual phase: straight");
    let phase0 = w.params.phase;
    let edge = m0.instants[w.pos];
    // Three steps up: +0.01, +0.001, +0.001 (each re-anchored at the left edge).
    for d in [0.01, 0.001, 0.001] {
        let before = w.params.clone();
        w.params.br = ((w.params.br + d) * 1e5).round() / 1e5;
        w.follow_phase_edits(&before);
    }
    let br_off = w.params.br;
    assert!(((br_off - br) / br * 1e6 - 5.0).abs() < 0.1, "{br_off}");
    let m1 = fsk::demodulate(&s, &sel, &w.params, &sa_dsp::no_progress).unwrap();
    let d = nearest(&m1, edge) - edge;
    assert!(d.abs() < 1e-3, "left edge kept: {d} samples");
    let img = level_image(&m1, w.pos, spp, size, view, 0.0);
    let left = cols_lit_in(&img, 0..60, gap, view);
    let right = cols_lit_in(&img, 450..600, gap, view);
    println!("5 ppm high: gap columns lit, left 60: {left}, right 150: {right}");
    assert_eq!(left, 0, "the left edge stays open");
    assert!(right > 75, "the Br error shows on the right: {right}/150");
    // The same Br without the re-anchoring (phase kept): the left edge is 0.5 symbol off.
    let mut stale = w.params.clone();
    stale.phase = phase0;
    let ms = fsk::demodulate(&s, &sel, &stale, &sa_dsp::no_progress).unwrap();
    let off = (nearest(&ms, edge) - edge).abs() / (sr / br);
    assert!(off > 0.3, "without re-anchoring: {off} symbol at the edge");
    // Three steps back.
    for d in [0.001, 0.001, 0.01] {
        let before = w.params.clone();
        w.params.br = ((w.params.br - d) * 1e5).round() / 1e5;
        w.follow_phase_edits(&before);
    }
    assert_eq!(w.params.br, br);
    assert!(
        (w.params.phase - phase0).abs() < 1e-9,
        "{} vs {phase0}",
        w.params.phase
    );
    let m2 = fsk::demodulate(&s, &sel, &w.params, &sa_dsp::no_progress).unwrap();
    let img = level_image(&m2, w.pos, spp, size, view, 0.0);
    assert_eq!(cols_lit_in(&img, 0..600, gap, view), 0, "straight again");
    println!("ppm test: {:.1} s", t0.elapsed().as_secs_f64());
}

/// [`demod::rephase_for_br`] over an hour at 96 kHz (pivot 3.456e8 samples): stepping
/// 1e-5 Bd forth and back returns the phase to < 1e-9 symbol; phase 0 with a tiny negative
/// shift stays in the slider's range and demodulates to the same grid as phase 0.
#[test]
fn rephase_long_record_and_wraparound() {
    let (sr, br, pivot) = (96_000.0, 24_000.255, 3600.0 * 96_000.0 + 0.37);
    let mut p = 0.123_456;
    for _ in 0..50 {
        p = demod::rephase_for_br(p, br, br + 1e-5, sr, pivot);
        p = demod::rephase_for_br(p, br + 1e-5, br, sr, pivot);
    }
    assert!((p - 0.123_456).abs() < 1e-9, "{p}");
    let q = demod::rephase_for_br(0.0, 2400.0, 2400.0 - 1e-13, 9600.0, 1.0);
    assert!((0.0..=1.0).contains(&q), "{q}");
    // A phase of 1.0 (the wrap of a tiny negative value) is the grid of phase 0.
    let (s, br) = gmsk_pd(20_000, 3);
    let sel = Selection::default().with_time(1_000, 19_000);
    let mut dp = FskDemodParams::new(br, 2, -600.0, 600.0);
    dp.auto_phase = false;
    dp.phase = 0.0;
    let a = fsk::demodulate(&s, &sel, &dp, &sa_dsp::no_progress).unwrap();
    dp.phase = q;
    let b = fsk::demodulate(&s, &sel, &dp, &sa_dsp::no_progress).unwrap();
    assert!(
        (a.instants[0] - b.instants[0]).abs() < 1e-6,
        "phase {q}: first instant {} vs {}",
        b.instants[0],
        a.instants[0]
    );
}

// ------------------------------------------------------------------ oversampled / edges

/// 50 Bd FSK-2 at 8 kHz (160 samples per symbol): at auto fit (a symbol spans several
/// columns) and at 1 bpp the two bands are drawn bright (every lit pixel at least the full
/// green of the scale) at the window's default brightness, and nothing between them.
#[test]
fn oversampled_fsk_is_visible_at_auto_fit_and_1bpp() {
    let (sr, br) = (8000.0, 50.0);
    let p = sa_gen::FskParams {
        sample_rate: sr,
        carrier: 1500.0,
        shift: 400.0,
        levels: 2,
        baud: br,
        len: (sr * 4.0) as usize,
        amp: 0.5,
        complex: false,
        seed: 8,
    };
    let s = pd(&sa_gen::fsk(&p), sr, (1000.0, 2000.0));
    let w = window(&s, Selection::default(), br);
    let boost = (1.0 - w.bright / 0.9) as f32;
    let mut dp = FskDemodParams::new(br, 2, 1300.0, 1700.0);
    dp.auto_phase = true;
    let r = fsk::demodulate(&s, &Selection::default(), &dp, &sa_dsp::no_progress).unwrap();
    let n = r.values.len();
    assert!((190..=201).contains(&n), "{n} symbols");
    let view = (1100.0, 1900.0);
    for spp in [n as f64 / 600.0, 1.0] {
        let img = level_image(&r, 0, spp, [600, 200], view, boost);
        let shown = ((n as f64 / spp).floor() as usize).min(600);
        let hi = cols_lit_in(&img, 0..shown, (1650.0, 1750.0), view);
        let lo = cols_lit_in(&img, 0..shown, (1250.0, 1350.0), view);
        let mid = cols_lit_in(&img, 0..600, (1400.0, 1600.0), view);
        println!("spp {spp:.3}: {shown} columns, bands {hi} + {lo}, gap {mid}");
        assert_eq!(mid, 0);
        assert!(hi + lo >= shown, "every column lit: {hi} + {lo} of {shown}");
        assert!(hi > shown / 4 && lo > shown / 4);
        for c in &img.pixels {
            if *c != Color32::BLACK {
                assert!(c.g() >= 170, "dim pixel {c:?}");
            }
        }
    }
}

/// Zoomed-in dashes at the edges: odd widths and fractional columns per symbol leave no
/// hole and draw at most two symbols in a column; the first column shows symbol `pos`; past
/// the last symbol the image is black; `pos` beyond the end, a 1 × 1 image, NaN and
/// out-of-range values do not panic.
#[test]
fn zoomed_dashes_at_the_edges() {
    let (s, br) = gmsk_pd(20_000, 5);
    let dp = FskDemodParams::new(br, 2, -600.0, 600.0);
    let r = fsk::demodulate(&s, &Selection::default(), &dp, &sa_dsp::no_progress).unwrap();
    let n = r.values.len();
    let view = (-900.0, 900.0);
    let h = 180;
    for (w, spp, pos) in [(101usize, 0.37, 17usize), (257, 0.1, 1234), (33, 0.73, 0)] {
        let img = level_image(&r, pos, spp, [w, h], view, 0.0);
        for x in 0..w {
            let k = (0..h).filter(|&y| lit(&img, x, y)).count();
            assert!((1..=2).contains(&k), "w {w} spp {spp}: column {x} has {k}");
        }
        let y0 = row_of(f64::from(r.values[pos]), view, h);
        assert!(lit(&img, 0, y0), "column 0 shows symbol {pos}");
        // The last column shows the symbol under it.
        let kx = pos + ((w - 1) as f64 * spp).floor() as usize;
        let yl = row_of(f64::from(r.values[kx]), view, h);
        assert!(lit(&img, w - 1, yl), "last column shows symbol {kx}");
    }
    // Near the end: 3 symbols at 10 columns each, then black.
    let img = level_image(&r, n - 3, 0.1, [100, h], view, 0.0);
    for x in 0..100 {
        let k = (0..h).filter(|&y| lit(&img, x, y)).count();
        assert_eq!(k, usize::from(x < 30), "column {x}");
    }
    // Past the end / degenerate sizes.
    let img = level_image(&r, n + 5, 0.1, [50, 20], view, 0.0);
    assert!(img.pixels.iter().all(|&c| c == Color32::BLACK));
    let img = level_image(&r, 0, 1e-9, [1, 1], view, 0.0);
    assert_eq!(img.size, [1, 1]);
    let img = level_image(&r, 0, 1e9, [7, 3], view, 0.0);
    assert_eq!(img.pixels.len(), 21);
    // NaN / out-of-range values are skipped.
    let mut rr = r.clone();
    rr.values[0] = f32::NAN;
    rr.values[1] = 1e9;
    rr.values[2] = -1e9;
    let img = level_image(&rr, 0, 0.1, [30, h], view, 0.0);
    for x in 0..30 {
        assert_eq!((0..h).filter(|&y| lit(&img, x, y)).count(), 0, "column {x}");
    }
}

// ------------------------------------------------------------------ the whole window

const WIN: Rect = Rect {
    min: Pos2::new(10.0, 10.0),
    max: Pos2::new(910.0, 570.0),
};

struct Rig {
    ctx: egui::Context,
    time: f64,
    upd: Option<accesskit::TreeUpdate>,
}

impl Rig {
    fn new() -> Rig {
        Rig {
            ctx: egui::Context::default(),
            time: 0.0,
            upd: None,
        }
    }

    fn frame(&mut self, w: &mut FskWin, events: Vec<egui::Event>) {
        self.time += 0.05;
        self.ctx.enable_accesskit();
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1600.0, 1000.0))),
            time: Some(self.time),
            events,
            focused: true,
            ..Default::default()
        };
        let (sp, sel) = (SignalParams::default(), Selection::default());
        let mut out = self.ctx.run_ui(input, |ui| {
            let mut c = ui.new_child(
                egui::UiBuilder::new()
                    .max_rect(WIN)
                    .layout(egui::Layout::top_down(egui::Align::Min)),
            );
            w.ui(&mut c, &sp, &sel);
        });
        self.upd = out.platform_output.accesskit_update.take();
        out.drop_without_applying_deltas();
    }

    fn settle(&mut self, w: &mut FskWin) {
        let t0 = Instant::now();
        loop {
            self.frame(w, Vec::new());
            if w.is_settled() {
                self.frame(w, Vec::new());
                if w.is_settled() {
                    return;
                }
            }
            assert!(t0.elapsed() < Duration::from_secs(60), "did not settle");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// Rects of the nodes with `role` and `label` (`None`: any label).
    fn find(&self, role: accesskit::Role, label: Option<&str>) -> Vec<Rect> {
        let Some(upd) = &self.upd else {
            return Vec::new();
        };
        let mut v: Vec<Rect> = upd
            .nodes
            .iter()
            .filter_map(|(_, n)| {
                if n.role() == role && (label.is_none() || n.label().or(n.value()) == label) {
                    let b = n.bounds()?;
                    Some(Rect::from_min_max(
                        Pos2::new(b.x0 as f32, b.y0 as f32),
                        Pos2::new(b.x1 as f32, b.y1 as f32),
                    ))
                } else {
                    None
                }
            })
            .collect();
        v.sort_by(|a, b| a.left().total_cmp(&b.left()));
        v
    }

    fn click(&mut self, w: &mut FskWin, p: Pos2) {
        let b = |pressed| egui::Event::PointerButton {
            pos: p,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::NONE,
        };
        self.frame(w, vec![egui::Event::PointerMoved(p)]);
        self.frame(w, vec![b(true)]);
        self.frame(w, vec![b(false)]);
    }

    /// The auto-phase check box: the one just left of the `A` button.
    fn auto_box(&self) -> Pos2 {
        let a = self.find(accesskit::Role::Button, Some("A"));
        assert_eq!(a.len(), 1, "one A button");
        let a = a[0];
        self.find(accesskit::Role::CheckBox, None)
            .into_iter()
            .filter(|r| r.right() <= a.left() + 1.0 && (r.center().y - a.center().y).abs() < 8.0)
            .max_by(|p, q| p.left().total_cmp(&q.left()))
            .expect("auto-phase check box")
            .center()
    }

    /// The BR spinner `▲` (`up`) or `▼` of step index `i` (10, 1, 0.1, 0.01, … in order).
    fn spin(&self, up: bool, i: usize) -> Pos2 {
        let v = self.find(accesskit::Role::Button, Some(if up { "▲" } else { "▼" }));
        // The spinner column: the seven buttons on one row (other ▲ / ▼ widgets elsewhere).
        let row: Vec<Rect> = v
            .iter()
            .copied()
            .filter(|r| {
                v.iter()
                    .filter(|q| (q.center().y - r.center().y).abs() < 1.0)
                    .count()
                    == 7
            })
            .collect();
        assert_eq!(row.len(), 7, "spinner buttons: {v:?}");
        row[i].center()
    }
}

/// Manual X scale (4 bpp: a page is ~3 400 symbols, so the first symbol shown may be deep
/// into the fragment; at auto fit it is always 0) scrolled to symbol `pos`; it stays there.
fn scroll(rig: &mut Rig, w: &mut FskWin, pos: usize) {
    w.bpp_auto = false;
    w.bpp = 4;
    w.pos = pos;
    rig.frame(w, Vec::new());
    rig.frame(w, Vec::new());
    assert_eq!(w.pos, pos, "scrolled");
}

/// D-1 / D-2 in the window, as the user does it: auto phase found; the check box unticked
/// (the auto phase adopted, nothing jumps); BR ▼ 0.1 with A off (the grid stays at the first
/// symbol shown, scrolled deep); BR ▲ 0.1 back (the phase returns, the display is straight).
#[test]
fn ui_untick_then_spin_br_down_and_back() {
    let (s, br) = gmsk_pd(80_000, 11);
    let sel = Selection::default().with_time(4_000, 76_000);
    let mut w = window(&s, sel, br);
    let mut rig = Rig::new();
    rig.settle(&mut w);
    let r = w.result.clone().expect("result");
    assert!(r.params.auto_phase && r.timing.locked);
    let ph = r.timing.phase.rem_euclid(1.0);
    scroll(&mut rig, &mut w, 9_000);
    let edge = r.instants[w.pos];
    rig.click(&mut w, rig.auto_box());
    assert!(!w.params.auto_phase, "check box unticked");
    assert!(
        (w.params.phase - ph).abs() < 1e-12,
        "{} vs {ph}",
        w.params.phase
    );
    rig.settle(&mut w);
    let m = w.result.clone().unwrap();
    assert!(!m.params.auto_phase);
    assert!(
        (nearest(&m, edge) - edge).abs() < 0.05,
        "no jump at the edge"
    );
    // ▼ 0.1 (index 2: 10, 1, 0.1, …).
    let p_down = rig.spin(false, 2);
    rig.click(&mut w, p_down);
    assert!((w.params.br - (br - 0.1)).abs() < 1e-9, "{}", w.params.br);
    assert_eq!(w.pos, 9_000, "still scrolled");
    let edge = m.instants[w.pos];
    rig.settle(&mut w);
    let m1 = w.result.clone().unwrap();
    assert_eq!(m1.params.br, w.params.br);
    let d = nearest(&m1, edge) - edge;
    assert!(d.abs() < 1e-3, "left edge kept: {d} samples");
    // ▲ 0.1 back.
    let p_up = rig.spin(true, 2);
    rig.click(&mut w, p_up);
    assert_eq!(w.params.br, br);
    assert!(
        (w.params.phase - ph).abs() < 1e-9,
        "{} vs {ph}",
        w.params.phase
    );
    rig.settle(&mut w);
    let m2 = w.result.clone().unwrap();
    let view = (-900.0, 900.0);
    let img = level_image(
        &m2,
        0,
        m2.values.len() as f64 / 600.0,
        [600, 200],
        view,
        0.0,
    );
    assert_eq!(cols_lit_in(&img, 0..598, (-150.0, 150.0), view), 0);
}

/// A Br step with auto phase whose job is still pending (its result not in yet) when the
/// check box is unticked: the old result's auto phase is carried to the new Br at the left
/// edge — the manual run's grid lies on the old instant there.
#[test]
fn ui_br_step_pending_then_untick() {
    let (s, br) = gmsk_pd(80_000, 12);
    let sel = Selection::default().with_time(4_000, 76_000);
    let mut w = window(&s, sel, br);
    let mut rig = Rig::new();
    rig.settle(&mut w);
    let r = w.result.clone().unwrap();
    scroll(&mut rig, &mut w, 12_000);
    let edge = r.instants[w.pos];
    rig.click(&mut w, rig.spin(false, 2));
    assert!((w.params.br - (br - 0.1)).abs() < 1e-9);
    // Hold the Br step's job back (as if still running): the result is the old Br's.
    if let Some(h) = w.job.take() {
        h.cancel();
    }
    assert_eq!(w.result.as_ref().unwrap().params.br, br, "old result");
    rig.click(&mut w, rig.auto_box());
    assert!(!w.params.auto_phase);
    let want = demod::rephase_for_br(
        r.timing.phase.rem_euclid(1.0),
        br,
        br - 0.1,
        s.info.sample_rate,
        edge,
    );
    assert!(
        (w.params.phase - want).abs() < 1e-12,
        "{} vs {want}",
        w.params.phase
    );
    rig.settle(&mut w);
    let m = w.result.clone().unwrap();
    assert!(!m.params.auto_phase && (m.params.br - (br - 0.1)).abs() < 1e-9);
    let d = nearest(&m, edge) - edge;
    // The auto run's instants follow its fine timing (not an exact grid): ≤ 0.1 sample
    // (0.025 symbol); without the carry-over the edge would be 0.5 symbol (2 samples) off.
    assert!(d.abs() < 0.1, "grid kept at the edge: {d} samples");
}

/// A session restoring a manual phase and Br (onto a window that has an auto result of
/// another Br) keeps them exactly: no adoption, no re-anchoring, also over later frames.
#[test]
fn session_restore_keeps_manual_phase_and_br() {
    let (s, br) = gmsk_pd(80_000, 13);
    let sel = Selection::default().with_time(4_000, 76_000);
    let mut w = window(&s, sel, br);
    let mut rig = Rig::new();
    rig.settle(&mut w);
    let mut st = w.session_state();
    st.params.auto_phase = false;
    st.params.phase = 0.37;
    st.params.br = br - 0.3;
    st.pos = 7_000;
    w.restore_session(&st);
    rig.settle(&mut w);
    for _ in 0..5 {
        rig.frame(&mut w, Vec::new());
    }
    assert_eq!(w.params.phase, 0.37);
    assert_eq!(w.params.br, br - 0.3);
    assert!(!w.params.auto_phase);
    let r = w.result.clone().unwrap();
    assert_eq!(r.params.phase, 0.37);
    assert_eq!(r.params.br, br - 0.3);
    // A fresh window restoring the same session.
    let mut w2 = window(&s, sel, br);
    w2.restore_session(&st);
    rig.settle(&mut w2);
    assert_eq!(w2.params.phase, 0.37);
    assert_eq!(w2.result.as_ref().unwrap().params.phase, 0.37);
}

/// The input filter's crop (the dem works on a crop starting at record sample `sig_off`;
/// the instants stay record indices): a Br step with manual phase keeps the grid at the
/// display's left edge, and on a derived document (a copy starting at a non-symbol-aligned
/// sample) the adopted phase and the Br step pivot on the copy's own samples.
#[test]
fn crop_and_copy_keep_the_pivot() {
    let (s, br) = gmsk_pd(80_000, 14);
    let sel = Selection::default().with_time(10_000, 70_000);
    let mut w = window(&s, sel, br);
    let mut rig = Rig::new();
    rig.settle(&mut w);
    w.start_filter(InputFilter::Lpf { cutoff: 1800.0 });
    rig.settle(&mut w);
    assert!(w.sig_off > 0, "a crop: offset {}", w.sig_off);
    let r = w.result.clone().unwrap();
    assert!(r.params.auto_phase);
    assert!(
        r.instants[0] >= 10_000.0,
        "record indices: {}",
        r.instants[0]
    );
    w.pos = 8_000;
    let edge = r.instants[w.pos];
    let before = w.params.clone();
    w.params.auto_phase = false;
    w.follow_phase_edits(&before);
    let dem = |w: &FskWin| {
        fsk::demodulate_at(&w.signal, w.sig_off, &sel, &w.params, &sa_dsp::no_progress).unwrap()
    };
    let m0 = dem(&w);
    let d = nearest(&m0, edge) - edge;
    assert!(d.abs() < 0.05, "crop: adopted phase, no jump: {d} samples");
    w.set_result(m0.clone());
    let edge = m0.instants[w.pos];
    let before = w.params.clone();
    w.params.br = br - 0.1;
    w.follow_phase_edits(&before);
    let m = dem(&w);
    let d = nearest(&m, edge) - edge;
    println!("crop offset {}: edge moved {d} samples", w.sig_off);
    assert!(d.abs() < 1e-3, "crop: grid at the edge kept: {d} samples");
    // A copy from sample 12 345 (not on the symbol grid).
    let sa_core::Samples::Real(x) = &s.samples else {
        panic!("real")
    };
    let c = Signal::new(x[12_345..].to_vec().into(), s.info.sample_rate, "copy");
    let csel = Selection::default().with_time(1_000, 60_000);
    let mut w = window(&c, csel, br);
    let r = fsk::demodulate(&c, &csel, &w.params, &sa_dsp::no_progress).unwrap();
    w.set_result(r.clone());
    w.pos = 5_000;
    let edge = r.instants[w.pos];
    let before = w.params.clone();
    w.params.auto_phase = false;
    w.follow_phase_edits(&before);
    let m0 = fsk::demodulate(&c, &csel, &w.params, &sa_dsp::no_progress).unwrap();
    let d = nearest(&m0, edge) - edge;
    assert!(d.abs() < 0.05, "copy: adopted phase, no jump: {d} samples");
    w.set_result(m0.clone());
    let edge = m0.instants[w.pos];
    let before = w.params.clone();
    w.params.br = br + 0.1;
    w.follow_phase_edits(&before);
    let m = fsk::demodulate(&c, &csel, &w.params, &sa_dsp::no_progress).unwrap();
    let d = nearest(&m, edge) - edge;
    assert!(d.abs() < 1e-3, "copy: grid at the edge kept: {d} samples");
}
