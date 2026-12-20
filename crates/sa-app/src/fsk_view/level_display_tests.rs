//! D-3 level display at low samples per symbol: the display shows the value at the
//! (fractional) decision instant of every symbol, so an OQPSK / MSK-like phase-detector output
//! at 4 samples per symbol gives flat bands of thin stripes (the ISI patterns at the instant)
//! instead of a cloud with a periodic eye pattern (samples within ±0.3 symbol, rounded to the
//! sample grid while the instants slide through it), and a Br error with manual phase shows
//! as levels that open and close along time, which the right Br straightens (forum report on
//! a 24 kBd HF record compared with SA 6.2.6.7).

use super::*;
use sa_analysis::ops::{OpKind, OpParams, Operation};

/// Rows of `img` lit in column `x`.
fn lit_in(img: &ColorImage, x: usize, rows: std::ops::Range<usize>) -> usize {
    let w = img.size[0];
    rows.filter(|&y| img.pixels[y * w + x] != Color32::BLACK)
        .count()
}

/// Write `img` as a PNG (for a visual comparison with SA).
fn save_png(img: &ColorImage, path: &std::path::Path) {
    let f = std::fs::File::create(path).unwrap();
    let mut e = png::Encoder::new(
        std::io::BufWriter::new(f),
        img.size[0] as u32,
        img.size[1] as u32,
    );
    e.set_color(png::ColorType::Rgba);
    e.set_depth(png::BitDepth::Eight);
    let mut wr = e.write_header().unwrap();
    let data: Vec<u8> = img.pixels.iter().flat_map(|c| c.to_array()).collect();
    wr.write_image_data(&data).unwrap();
}

/// The forum record (24 kBd, probably OQPSK, I/Q at 48 kHz; set `SA_TEST_HFT_OQPSK` to its
/// path, run with `--ignored`) through the user's chain: Copy 463.579…479.724 s, Resample to
/// 96 000 Hz, Filter −13 847.02…15 405.4 Hz, Phase detector −14 905.93…16 464.31 Hz, FSK-2
/// dem at Br 24 000.255 on 0.58…14.387 s (4 samples per symbol). The level display has two
/// bands with a dark gap between them in every column (no periodic eye pattern); with
/// `SA_TEST_HFT_PNG=<dir>` the display is saved as `levels_auto.png` (auto phase) and
/// `levels_manual_br{…}.png` (manual phase, Br as entered and off by 0.1 Bd).
#[test]
#[ignore = "needs the HF OQPSK record: SA_TEST_HFT_OQPSK=<path>"]
fn hft_oqpsk_record_level_display() {
    let Ok(path) = std::env::var("SA_TEST_HFT_OQPSK") else {
        eprintln!("SA_TEST_HFT_OQPSK not set: skipped");
        return;
    };
    let wav = sa_io::WavFile::open(&path).unwrap();
    let sr0 = 48_000.0;
    let (t0, t1) = (463.579f64, 479.724f64);
    let a = (t0 * sr0).round() as u64;
    let n = ((t1 - t0) * sr0).round() as u64;
    let x = wav
        .read_range(sa_io::ChannelSelection::Iq { i: 0, q: 1 }, a, n)
        .unwrap();
    let s = Signal::new(x, sr0, "rec");
    let none = SignalParams::default();
    let run = |op: Operation, s: &Signal, sel: &Selection| {
        op.apply(s, sel, &none, &sa_dsp::no_progress)
            .unwrap()
            .signal
    };
    let s = run(
        Operation {
            kind: OpKind::Resample,
            params: OpParams {
                sr: Some(96_000.0),
                ..OpParams::default()
            },
        },
        &s,
        &Selection::default(),
    );
    let s = run(
        Operation::new(OpKind::Filter),
        &s,
        &Selection::default().with_freq(-13_847.02, 15_405.4),
    );
    let s = run(
        Operation::new(OpKind::PhaseDetector),
        &s,
        &Selection::default().with_freq(-14_905.93, 16_464.31),
    );
    let sr = s.info.sample_rate;
    let sel = Selection::default().with_time((0.58 * sr) as usize, (14.387 * sr) as usize);
    let (vlo, vhi) = quantiles(&s, &sel);
    let span = vhi - vlo;
    let (vlo, vhi) = (vlo - 0.25 * span, vhi + 0.25 * span);
    let out = std::env::var("SA_TEST_HFT_PNG")
        .ok()
        .map(std::path::PathBuf::from);
    let size = [1350usize, 300usize];
    // `phase`: None = auto phase, else the manual phase.
    let check = |br: f64, phase: Option<f64>, name: &str| -> (f64, f64, f64) {
        let mut dp = FskDemodParams::new(br, 2, -4000.0, 4800.0);
        dp.auto_phase = phase.is_none();
        dp.phase = phase.unwrap_or(0.0);
        let auto = dp.auto_phase;
        let r = fsk::demodulate(&s, &sel, &dp, &sa_dsp::no_progress).unwrap();
        let spp = r.instants.len() as f64 / size[0] as f64;
        let img = level_image(&r, 0, spp, size, (vlo, vhi));
        if let Some(d) = &out {
            save_png(&img, &d.join(format!("{name}.png")));
        }
        // Gap between the bands: ±12 % of the level spacing around the threshold.
        let thr = r.threshold.unwrap();
        let row = |v: f64| ((vhi - v) / (vhi - vlo) * size[1] as f64) as usize;
        let half = 0.12 * (4800.0 + 4000.0);
        let gap = row(thr + half)..row(thr - half);
        let per_col: Vec<usize> = (0..size[0] - 10)
            .map(|x| lit_in(&img, x, gap.clone()))
            .collect();
        let mean = per_col.iter().sum::<usize>() as f64 / per_col.len() as f64;
        let worst = per_col.iter().copied().max().unwrap_or(0) as f64;
        let rows = (gap.end - gap.start) as f64;
        eprintln!(
            "{name}: Br {br}, auto {auto}, tracked {:.4}, line {:.1} dB, sps {:.6}, gap rows {rows}: mean lit {mean:.2}, worst column {worst}",
            r.timing.br_tracked,
            r.timing.line_db,
            sr / br
        );
        (mean / rows, worst / rows, r.timing.phase)
    };
    let (m, w, ph) = check(24_000.255, None, "levels_auto");
    assert!(
        m < 0.05 && w < 0.25,
        "auto phase: gap lit {m:.3} (worst {w:.3})"
    );
    // A off (the auto phase adopted), Br as entered: straight.
    let (m, w, _) = check(24_000.255, Some(ph), "levels_manual_br24000.25500");
    assert!(
        m < 0.05 && w < 0.25,
        "manual phase: gap lit {m:.3} (worst {w:.3})"
    );
    // ▼ on the 0.1 digit (re-anchored at the fragment start, as the spinner does at the display's left edge): the
    // instants slide by 1.4 symbol over the fragment, through the transitions: the gap fills.
    let pivot = sel.time.unwrap().0 as f64;
    let ph_off = demod::rephase_for_br(ph, 24_000.255, 24_000.155, sr, pivot);
    let (m_off, _, _) = check(24_000.155, Some(ph_off), "levels_manual_br24000.15500");
    assert!(m_off > 0.2, "a Br error shows: gap lit {m_off:.3}");
    // ▲ back: straight again.
    let ph_back = demod::rephase_for_br(ph_off, 24_000.155, 24_000.255, sr, pivot);
    let (m, w, _) = check(24_000.255, Some(ph_back), "levels_manual_back");
    assert!(
        m < 0.05 && w < 0.25,
        "Br back: gap lit {m:.3} (worst {w:.3})"
    );
}

/// The forum record (as [`hft_oqpsk_record_level_display`], `SA_TEST_HFT_OQPSK`) on the I/Q
/// path without resampling: Copy, Filter, Phase detector at 48 kHz, so the true Br
/// 24 000.256 is just above Fd/2 (2 samples per symbol). The dem accepts it (the limit was
/// Fd/2: "above half the sample rate", no bits); auto phase with Track from any Br entered
/// 23 990…24 010 tracks it (the timing on the upsampled fragment, not the clock line's mirror at
/// 23 999.744), and the level display has its dark gap, with auto phase and with the
/// adopted phase.
#[test]
#[ignore = "needs the HF OQPSK record: SA_TEST_HFT_OQPSK=<path>"]
fn hft_oqpsk_record_at_48k_two_samples_per_symbol() {
    let Ok(path) = std::env::var("SA_TEST_HFT_OQPSK") else {
        eprintln!("SA_TEST_HFT_OQPSK not set: skipped");
        return;
    };
    let wav = sa_io::WavFile::open(&path).unwrap();
    let sr0 = 48_000.0;
    let (t0, t1) = (463.579f64, 479.724f64);
    let a = (t0 * sr0).round() as u64;
    let n = ((t1 - t0) * sr0).round() as u64;
    let x = wav
        .read_range(sa_io::ChannelSelection::Iq { i: 0, q: 1 }, a, n)
        .unwrap();
    let s = Signal::new(x, sr0, "rec");
    let none = SignalParams::default();
    let run = |op: Operation, s: &Signal, sel: &Selection| {
        op.apply(s, sel, &none, &sa_dsp::no_progress)
            .unwrap()
            .signal
    };
    let s = run(
        Operation::new(OpKind::Filter),
        &s,
        &Selection::default().with_freq(-13_847.02, 15_405.4),
    );
    let s = run(
        Operation::new(OpKind::PhaseDetector),
        &s,
        &Selection::default().with_freq(-14_905.93, 16_464.31),
    );
    let sr = s.info.sample_rate;
    assert_eq!(sr, 48_000.0);
    let sel = Selection::default().with_time((0.58 * sr) as usize, (14.387 * sr) as usize);
    let (vlo, vhi) = quantiles(&s, &sel);
    let span = vhi - vlo;
    let (vlo, vhi) = (vlo - 0.25 * span, vhi + 0.25 * span);
    let size = [1350usize, 300usize];
    let check = |br: f64, phase: Option<f64>| -> (f64, f64, f64) {
        let mut dp = FskDemodParams::new(br, 2, -4000.0, 4800.0);
        dp.auto_phase = phase.is_none();
        // Track: the Br entered is off by up to 10 Bd.
        dp.track = phase.is_none();
        dp.phase = phase.unwrap_or(0.0);
        let r = fsk::demodulate(&s, &sel, &dp, &sa_dsp::no_progress).unwrap();
        let spp = r.instants.len() as f64 / size[0] as f64;
        let img = level_image(&r, 0, spp, size, (vlo, vhi));
        let thr = r.threshold.unwrap();
        let row = |v: f64| ((vhi - v) / (vhi - vlo) * size[1] as f64) as usize;
        let half = 0.12 * (4800.0 + 4000.0);
        let gap = row(thr + half)..row(thr - half);
        let per_col: Vec<usize> = (0..size[0] - 10)
            .map(|x| lit_in(&img, x, gap.clone()))
            .collect();
        let rows = (gap.end - gap.start) as f64;
        let mean = per_col.iter().sum::<usize>() as f64 / per_col.len() as f64 / rows;
        eprintln!(
            "48 kHz: Br {br}, auto {}, tracked {:.4}, line {:.1} dB, locked {}, {} symbols, gap lit {mean:.3}",
            dp.auto_phase,
            r.timing.br_tracked,
            r.timing.line_db,
            r.timing.locked,
            r.symbols.len()
        );
        (mean, r.timing.br_tracked, r.timing.phase)
    };
    let mut ph = 0.0;
    for br in [
        23_990.0, 23_999.0, 24_000.0, 24_000.256, 24_001.0, 24_005.0, 24_010.0,
    ] {
        let (m, trk, p) = check(br, None);
        assert!((trk - 24_000.256).abs() < 0.01, "Br {br}: tracked {trk}");
        assert!(m < 0.05, "Br {br}: gap lit {m:.3}");
        if br == 24_000.256 {
            ph = p;
        }
    }
    let (m, _, _) = check(24_000.256, Some(ph));
    assert!(m < 0.05, "manual phase: gap lit {m:.3}");
}

/// GMSK (B·T 0.3, ±600 Hz) at 2400.12 Bd and 9600 Hz (3.9998 samples per symbol: the
/// instants slide through the sample grid) after the phase detector. At the instant its
/// levels are ±600, ±430 and ±260 Hz (the ISI patterns): three stripes per band.
fn low_sps_pd() -> (Signal, f64) {
    let (sr, br) = (9600.0, 2400.12);
    let x = sa_gen::msk(&sa_gen::MskParams {
        sample_rate: sr,
        carrier: 0.0,
        baud: br,
        len: 80_000,
        amp: 0.5,
        bt: Some(0.3),
        complex: true,
        seed: 11,
    });
    let z = sa_dsp::discriminator::phase_detector(
        &x,
        sr,
        Some((-2400.0, 2400.0)),
        None,
        true,
        &sa_dsp::no_progress,
    )
    .unwrap();
    (Signal::new(z.into(), sr, "pd"), br)
}

/// Runs of lit rows (stripes) in `rows`, over all columns but the last 10.
fn stripes(img: &ColorImage, rows: std::ops::Range<usize>) -> usize {
    let w = img.size[0];
    let mut runs = 0;
    let mut prev = false;
    for y in rows {
        let lit = (0..w - 10)
            .filter(|&x| img.pixels[y * w + x] != Color32::BLACK)
            .count();
        let on = lit > (w - 10) / 2;
        if on && !prev {
            runs += 1;
        }
        prev = on;
    }
    runs
}

/// D-3 at 4 samples per symbol: two flat bands of three thin stripes each with a dark gap in
/// every column (the old ±0.3-symbol accumulation rounded to the sample grid filled the gap
/// periodically, an eye pattern along time); with manual phase a Br error fills the gap where
/// the instants slide into the transitions.
#[test]
fn low_sps_level_display_is_flat_stripes() {
    let (s, br) = low_sps_pd();
    let sel = Selection::default().with_time(4_000, 76_000);
    let mut dp = FskDemodParams::new(br, 2, -600.0, 600.0);
    let size = [600usize, 240usize];
    // 7.5 Hz per row; the stripes are 170 Hz apart.
    let (vlo, vhi) = (-900.0, 900.0);
    let row = |v: f64| ((vhi - v) / (vhi - vlo) * size[1] as f64) as usize;
    let gap = row(150.0)..row(-150.0);
    let render = |dp: &FskDemodParams| {
        let r = fsk::demodulate(&s, &sel, dp, &sa_dsp::no_progress).unwrap();
        let spp = r.instants.len() as f64 / size[0] as f64;
        (level_image(&r, 0, spp, size, (vlo, vhi)), r)
    };
    let (img, auto) = render(&dp);
    for x in 0..size[0] - 10 {
        assert_eq!(
            lit_in(&img, x, gap.clone()),
            0,
            "column {x}: the gap is dark"
        );
    }
    assert_eq!(
        stripes(&img, row(700.0)..row(150.0)),
        3,
        "upper band: 3 stripes"
    );
    assert_eq!(
        stripes(&img, row(-150.0)..row(-700.0)),
        3,
        "lower band: 3 stripes"
    );
    // A off with the adopted phase: the same.
    dp.auto_phase = false;
    dp.phase = auto.timing.phase;
    let (img, _) = render(&dp);
    let dark = (0..size[0] - 10)
        .filter(|&x| lit_in(&img, x, gap.clone()) == 0)
        .count();
    assert_eq!(dark, size[0] - 10, "manual phase, right Br");
    // 0.1 Bd off (0.75 symbol of slip over the fragment): the gap fills in many columns.
    dp.phase = demod::rephase_for_br(dp.phase, br, br - 0.1, s.info.sample_rate, 4_000.0);
    dp.br = br - 0.1;
    let (img, _) = render(&dp);
    let filled = (0..size[0] - 10)
        .filter(|&x| lit_in(&img, x, gap.clone()) > 0)
        .count();
    assert!(filled > size[0] / 3, "a Br error shows: {filled} columns");
    // The first columns (instants still near the symbol centres) stay open.
    assert!((0..20).all(|x| lit_in(&img, x, gap.clone()) == 0));
}

/// Zoomed in (10 columns per symbol) a symbol's point sample is a dash over its columns.
#[test]
fn zoomed_in_symbol_is_a_dash() {
    let (s, br) = low_sps_pd();
    let dp = FskDemodParams::new(br, 2, -600.0, 600.0);
    let r = fsk::demodulate(&s, &Selection::default(), &dp, &sa_dsp::no_progress).unwrap();
    let img = level_image(&r, 0, 0.1, [100, 90], (-900.0, 900.0));
    for k in 0..10 {
        let lit: Vec<usize> = (k * 10..k * 10 + 10)
            .map(|x| lit_in(&img, x, 0..90))
            .collect();
        assert!(lit.iter().all(|&l| l == 1), "symbol {k}: {lit:?}");
        // The same row across the dash.
        let y = |x: usize| (0..90).find(|&y| img.pixels[y * 100 + x] != Color32::BLACK);
        assert!((k * 10..k * 10 + 10).all(|x| y(x) == y(k * 10)));
    }
}

/// D-1 / D-2 in the window: switching auto phase off with the check box adopts the automatic
/// phase (as `A`); a Br step with manual phase keeps the symbol grid at the V fragment's
/// start ([`demod::rephase_for_br`]); with auto phase a Br step leaves the phase alone.
#[test]
fn phase_follows_auto_off_and_br_steps() {
    let (s, br) = low_sps_pd();
    let sel = Selection::default().with_time(4_000, 76_000);
    let mut w = FskWin::new(
        1,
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
    let r = fsk::demodulate(&s, &sel, &w.params, &sa_dsp::no_progress).unwrap();
    let ph = r.timing.phase;
    assert!(ph > 1e-3, "a non-trivial phase: {ph}");
    w.set_result(r);
    // Auto phase with a Br step: nothing to re-anchor.
    let before = w.params.clone();
    w.params.br += 0.1;
    w.follow_phase_edits(&before);
    assert_eq!(w.params.phase, before.phase);
    w.params.br = br;
    // Check box off.
    let before = w.params.clone();
    w.params.auto_phase = false;
    w.follow_phase_edits(&before);
    assert_eq!(w.params.phase, ph);
    let i0 = fsk::demodulate(&s, &sel, &w.params, &sa_dsp::no_progress)
        .unwrap()
        .instants[0];
    // ▼ 0.1: the first instant stays.
    let before = w.params.clone();
    w.params.br = br - 0.1;
    w.follow_phase_edits(&before);
    let i1 = fsk::demodulate(&s, &sel, &w.params, &sa_dsp::no_progress)
        .unwrap()
        .instants[0];
    assert!((i1 - i0).abs() < 1e-3, "{i0} vs {i1}");
    // A manual phase edit in the same frame as the check box (the `A` button) wins.
    let mut w2 = FskWin::new(
        2,
        DocId(1),
        "t",
        s.clone(),
        sel,
        &SignalParams::default(),
        &Shared::default(),
        2,
        None,
    );
    w2.params = FskDemodParams::new(br, 2, -600.0, 600.0);
    w2.set_result(fsk::demodulate(&s, &sel, &w2.params, &sa_dsp::no_progress).unwrap());
    let before = w2.params.clone();
    w2.params.auto_phase = false;
    w2.params.phase = 0.25;
    w2.follow_phase_edits(&before);
    assert_eq!(w2.params.phase, 0.25);
}

/// FSK window on [`low_sps_pd`] with the auto-phase result of Br `br` on 4000…76000.
fn win_with_auto_result(s: &Signal, br: f64) -> (FskWin, FskDemodResult) {
    let sel = Selection::default().with_time(4_000, 76_000);
    let mut w = FskWin::new(
        3,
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
    let r = fsk::demodulate(s, &sel, &w.params, &sa_dsp::no_progress).unwrap();
    w.set_result(r.clone());
    (w, r)
}

/// Instant of `r` nearest to sample `t`.
fn nearest(r: &FskDemodResult, t: f64) -> f64 {
    r.instants
        .iter()
        .copied()
        .min_by(|a, b| (a - t).abs().total_cmp(&(b - t).abs()))
        .unwrap()
}

/// The auto phase adopted (check box off or `A`) after the Br was stepped while the result's
/// job ran: the phase is carried over to the Br now entered, so the symbol grid stays at the
/// display's left edge (the result's instant there) instead of jumping.
#[test]
fn adopted_phase_follows_a_br_stepped_meanwhile() {
    let (s, br) = low_sps_pd();
    let (mut w, r) = win_with_auto_result(&s, br);
    w.pos = 9_000;
    let edge = r.instants[w.pos];
    // Br ▼ 0.1 with auto phase (the result is still the old one), then the check box off.
    w.params.br = br - 0.1;
    let before = w.params.clone();
    w.params.auto_phase = false;
    w.follow_phase_edits(&before);
    let want = demod::rephase_for_br(r.timing.phase, br, br - 0.1, s.info.sample_rate, edge);
    assert!((w.params.phase - want).abs() < 1e-12);
    // The same as `A` would adopt.
    assert_eq!(w.adopted_phase(&r), w.params.phase);
    let m = fsk::demodulate(&s, &w.sel, &w.params, &sa_dsp::no_progress).unwrap();
    let d = nearest(&m, edge) - edge;
    assert!(d.abs() < 0.02, "grid at the left edge kept: {d} samples");
    // Taking the stale phase as it is would have shifted it there by pos·0.1/Br symbol.
    let mut stale = w.params.clone();
    stale.phase = r.timing.phase;
    let m = fsk::demodulate(&s, &w.sel, &stale, &sa_dsp::no_progress).unwrap();
    assert!((nearest(&m, edge) - edge).abs() > 0.1);
    // Same Br: the identity.
    let (w, r) = win_with_auto_result(&s, br);
    assert_eq!(w.adopted_phase(&r), r.timing.phase.rem_euclid(1.0));
}

/// A Br step with manual phase, scrolled deep into the fragment: the level lines turn about
/// the display's left edge (the first symbol shown), not the fragment start.
#[test]
fn br_step_pivots_at_the_display_left_edge() {
    let (s, br) = low_sps_pd();
    let (mut w, _) = win_with_auto_result(&s, br);
    let before = w.params.clone();
    w.params.auto_phase = false;
    w.follow_phase_edits(&before);
    let m0 = fsk::demodulate(&s, &w.sel, &w.params, &sa_dsp::no_progress).unwrap();
    w.set_result(m0.clone());
    w.pos = 15_000;
    let edge = m0.instants[w.pos];
    let before = w.params.clone();
    w.params.br = br - 0.1;
    w.follow_phase_edits(&before);
    let m1 = fsk::demodulate(&s, &w.sel, &w.params, &sa_dsp::no_progress).unwrap();
    let d = nearest(&m1, edge) - edge;
    assert!(d.abs() < 1e-3, "left edge kept: {d} samples");
    // The fragment start moved (0.1/2400 × 15 000 symbols ≈ 0.6 symbol ≈ 2.5 samples).
    let d0 = nearest(&m1, m0.instants[0]) - m0.instants[0];
    assert!(d0.abs() > 0.5, "the fragment start moves: {d0}");
}
