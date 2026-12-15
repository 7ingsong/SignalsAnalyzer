//! Tester's tests of O-30 / GitHub #34: a symbol of a section on another frequency grid (and
//! timing) is shown on its own grid (`symbol_grid`, `symbol_spectrum_shown`); data symbols
//! never switch. Edge parameters the developer's tests do not cover: LU 64…1024, LG = LU/4 and
//! LU/32, a tail exactly half a bin off, a negative tail offset, a tail later than the
//! analysis timing, I/Q records, records of 2 symbols, silence, symbols beyond the analysis.

mod m6t_o30_common;

use m6t_o30_common::{TwoSections, shown_all, switched};
use sa_analysis::ofdm::channels::{
    OWN_GRID_MIN_BINS, symbol_grid, symbol_spectrum, symbol_spectrum_shown,
};
use sa_analysis::ofdm::{self, ChannelAnalysis, Prepared};
use sa_core::{Samples, Selection, Signal};
use sa_dsp::no_progress;

/// Mean level (dB re the median of the channel block) of the bins 3…8 bins below and above
/// the channel block `[first, first + n)` of a spectrum (signed order, LU bins): the leakage
/// skirt a symbol off the FFT grid spreads outside its band.
fn skirt_db(db: &[f32], lu: usize, first: i64, n: usize) -> f64 {
    let at = |b: i64| f64::from(db[(b + (lu / 2) as i64) as usize]);
    let mut inband: Vec<f64> = (first..first + n as i64).map(at).collect();
    inband.sort_by(f64::total_cmp);
    let med = inband[inband.len() / 2];
    let out: Vec<f64> = (3..=8)
        .flat_map(|d| [first - d, first + n as i64 - 1 + d])
        .filter(|b| (-(lu as i64) / 2..(lu as i64) / 2).contains(b))
        .map(|b| 10f64.powf(at(b) / 10.0))
        .collect();
    10.0 * (out.iter().sum::<f64>() / out.len() as f64).log10() - med
}

/// The tail (from the boundary) on its own grid: every symbol at a high SNR, with the given
/// delta and timing; the data symbols on the channel grid. Returns the analysis.
fn check_sections(
    t: &TwoSections,
    min_tail_share: f64,
    what: &str,
) -> (Prepared, ChannelAnalysis, Vec<usize>) {
    let (pr, a) = t.run();
    let shown = shown_all(&pr, &a);
    let sw = switched(&shown);
    let b = t.boundary();
    let data: Vec<usize> = sw.iter().copied().filter(|&k| k < b).collect();
    assert!(data.is_empty(), "{what}: data symbols switched {data:?}");
    let tail: Vec<usize> = (b..a.nsym).collect();
    let hit = sw.iter().filter(|&&k| k >= b).count();
    eprintln!(
        "{what}: nsym {} boundary {b} own-grid {hit}/{} first {:?}",
        a.nsym,
        tail.len(),
        sw.first()
    );
    assert!(
        hit as f64 >= min_tail_share * tail.len() as f64,
        "{what}: only {hit} of {} tail symbols on their own grid: {sw:?}",
        tail.len()
    );
    (pr, a, sw)
}

/// The switch happens exactly at the section boundary at 20 dB: symbols 0…39 on the channel
/// grid, every tail symbol (40…) on its own grid with delta ≈ 16.5 Hz and timing ≈ −40, the
/// first and the last symbol of the record included; the data symbols' shown spectrum is the
/// channel-grid one bit for bit.
#[test]
fn switch_exactly_at_the_boundary() {
    for seed in [1, 2, 3] {
        let t = TwoSections {
            seed,
            ..TwoSections::new()
        };
        let (pr, a) = t.run();
        let shown = shown_all(&pr, &a);
        let sw = switched(&shown);
        assert_eq!(
            sw,
            (t.boundary()..a.nsym).collect::<Vec<_>>(),
            "seed {seed}"
        );
        for k in [0, 1, t.boundary() - 1] {
            assert_eq!(
                shown[k].db,
                symbol_spectrum(&pr.z, &a, k),
                "seed {seed} {k}"
            );
        }
        for k in [t.boundary(), a.nsym - 1] {
            let g = shown[k].own_grid.unwrap();
            assert!((g.delta_hz - 16.5).abs() < 1.0, "seed {seed} {k}: {g:?}");
            assert!((g.offset_hz - 16.5).abs() < 1.0, "seed {seed} {k}: {g:?}");
            assert!(
                (g.timing_shift + 40.0).abs() <= 6.0,
                "seed {seed} {k}: {g:?}"
            );
        }
    }
    // Clean record: the leakage skirt outside the band drops on the own grid.
    let t = TwoSections {
        snr: None,
        ..TwoSections::new()
    };
    let (pr, a) = t.run();
    for k in [t.boundary(), t.boundary() + 7, a.nsym - 1] {
        let shown = symbol_spectrum_shown(&pr.z, &a, k);
        assert!(shown.own_grid.is_some(), "clean {k}");
        let on = skirt_db(&symbol_spectrum(&pr.z, &a, k), 256, 10, 60);
        let own = skirt_db(&shown.db, 256, 10, 60);
        eprintln!("clean {k}: skirt {on:.1} -> {own:.1} dB");
        assert!(own < on - 10.0, "clean {k}: skirt {on:.1} -> {own:.1} dB");
    }
}

/// LU 64 / 128 / 512 / 1024 with LG = LU/4 and LU/32 (LG 2…32): no panic, no data symbol
/// switches; with LG = LU/4 the tail is found at 20 dB. LG = LU/32 below 16 can never switch
/// (the neighbour threshold exceeds 1).
#[test]
fn lu_and_lg_edges() {
    for lu in [64usize, 128, 512, 1024] {
        for div in [4usize, 32] {
            let lg = lu / div;
            let t = TwoSections {
                lu,
                lg,
                channels: lu * 3 / 8,
                first_bin: (lu / 16) as i64,
                data_symbols: 30,
                tail_symbols: 15,
                off_tail: 0.44 * 9600.0 / lu as f64,
                tail_shift: -((lg / 2).max(1) as i64),
                ..TwoSections::new()
            };
            let what = format!("LU {lu} LG {lg}");
            // The tail is LG/2 early: the beat test (1.3 at LG/2) misses a few genuine
            // symbols even on a clean record (measured ratios 1.17…1.36 at LU 128 / LG 32);
            // LG 16 (LU 64): the neighbour threshold is 0.73, a few symbols stay.
            let need = match (div, lg) {
                (4, 64..) => 0.9,
                (4, 32..) => 0.8,
                (4, _) => 0.75,
                _ => 0.0,
            };
            let (pr, a, sw) = check_sections(&t, need, &what);
            if lg < 16 {
                assert!(sw.is_empty(), "{what}: {sw:?}");
            }
            for &k in &sw {
                let g = symbol_spectrum_shown(&pr.z, &a, k).own_grid.unwrap();
                assert!(
                    (g.delta_hz - t.off_tail).abs() < 0.1 * a.shift,
                    "{what} {k}: {g:?}"
                );
            }
        }
    }
}

/// A tail exactly half a bin off (and 0.47 bin, just inside): |delta| ≈ shift/2, and one
/// sign for the whole section (both grids are about equally near; a sign that flips from
/// symbol to symbol moves the shown spectrum by one bin and the label's frequency by a whole
/// spacing, 37.5 Hz, while stepping through the section).
#[test]
fn tail_half_a_bin_off() {
    let mut bad = Vec::new();
    for frac in [0.5, 0.47] {
        let t = TwoSections {
            off_tail: frac * 37.5,
            ..TwoSections::new()
        };
        let what = format!("{frac} bin");
        let (pr, a, sw) = check_sections(&t, 0.9, &what);
        let deltas: Vec<f64> = sw
            .iter()
            .map(|&k| {
                symbol_spectrum_shown(&pr.z, &a, k)
                    .own_grid
                    .unwrap()
                    .delta_hz
            })
            .collect();
        eprintln!("{what} deltas: {deltas:.2?}");
        for d in &deltas {
            assert!((d.abs() - frac * 37.5).abs() < 1.0, "{what}: {deltas:?}");
        }
        let pos = deltas.iter().filter(|d| **d > 0.0).count();
        if pos != 0 && pos != deltas.len() {
            bad.push(format!(
                "{what}: the sign (bin numbering) flips between symbols: {deltas:.2?}"
            ));
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// A tail with a negative offset (−12 Hz = −0.32 bin), and one just over the 0.2-bin
/// threshold below the channel grid (−8 Hz = −0.213 bin).
#[test]
fn tail_with_negative_offset() {
    for off in [-12.0, -8.0] {
        let t = TwoSections {
            off_data: 5.0,
            off_tail: 5.0 + off,
            ..TwoSections::new()
        };
        let what = format!("tail {off} Hz");
        let (pr, a, sw) = check_sections(&t, 0.9, &what);
        for &k in &sw {
            let g = symbol_spectrum_shown(&pr.z, &a, k).own_grid.unwrap();
            assert!((g.delta_hz - off).abs() < 1.0, "{what} {k}: {g:?}");
            assert!((g.offset_hz - (5.0 + off)).abs() < 1.0, "{what} {k}: {g:?}");
        }
    }
}

/// Below the threshold (0.15 bin) the tail stays on the channel grid even though its CP gives
/// another grid; no switch between 0.15 and the threshold.
#[test]
fn tail_below_the_threshold_stays() {
    let t = TwoSections {
        off_tail: 0.15 * 37.5,
        ..TwoSections::new()
    };
    let (pr, a) = t.run();
    assert!(switched(&shown_all(&pr, &a)).is_empty());
    let g = symbol_grid(&pr.z, &a, t.boundary() + 5).expect("the tail has a CP");
    assert!((g.delta_hz - 0.15 * 37.5).abs() < 1.0, "{g:?}");
    assert!(g.delta_hz.abs() < OWN_GRID_MIN_BINS * a.shift);
}

/// A tail later than the analysis timing (a gap of silence of 24 / 40 / 100 samples first):
/// a positive timing shift.
#[test]
fn tail_later_than_the_analysis_timing() {
    for gap in [24i64, 40, 100] {
        let t = TwoSections {
            tail_shift: gap,
            ..TwoSections::new()
        };
        let what = format!("gap {gap}");
        let (pr, a, sw) = check_sections(&t, 0.9, &what);
        for &k in &sw {
            let g = symbol_spectrum_shown(&pr.z, &a, k).own_grid.unwrap();
            assert!((g.delta_hz - 16.5).abs() < 1.0, "{what} {k}: {g:?}");
            assert!(
                (g.timing_shift - gap as f64).abs() <= 6.0,
                "{what} {k}: {g:?}"
            );
        }
    }
}

/// I/Q record, channels on negative and positive bins, the tail −0.3 bin off.
#[test]
fn complex_record() {
    let t = TwoSections {
        complex: true,
        first_bin: -40,
        channels: 80,
        off_tail: -0.3 * 37.5,
        ..TwoSections::new()
    };
    let (pr, a, sw) = check_sections(&t, 0.9, "I/Q");
    assert!(!pr.real);
    for &k in &sw {
        let g = symbol_spectrum_shown(&pr.z, &a, k).own_grid.unwrap();
        assert!((g.delta_hz + 0.3 * 37.5).abs() < 1.0, "{k}: {g:?}");
    }
}

/// Records of 2 symbols (the fewest an analysis gives): data only, one data + one tail
/// symbol; and a request beyond the last symbol. No panic; a lone symbol of a section has no
/// neighbour of its section, so nothing switches.
#[test]
fn very_short_records() {
    for (d, tl) in [(2, 0), (1, 1), (2, 1), (1, 2)] {
        let t = TwoSections {
            data_symbols: d,
            tail_symbols: tl,
            ..TwoSections::new()
        };
        let pr = ofdm::prepare(&t.signal(), &Selection::default(), &no_progress).unwrap();
        let Ok(a) =
            ofdm::analyze_channels(&pr.z, pr.sr, pr.real, &t.channel_params(), &no_progress)
        else {
            eprintln!("{d}+{tl}: no analysis (fewer than 2 symbols)");
            continue;
        };
        let shown = shown_all(&pr, &a);
        let sw = switched(&shown);
        eprintln!("{d}+{tl}: nsym {} switched {sw:?}", a.nsym);
        if tl <= 1 {
            assert!(sw.is_empty(), "{d}+{tl}: {sw:?}");
        }
        assert!(
            sw.iter().all(|&k| k >= d),
            "{d}+{tl}: a data symbol switched: {sw:?}"
        );
        for s in &shown {
            assert_eq!(s.db.len(), 256);
            assert!(s.db.iter().all(|v| v.is_finite()), "{d}+{tl}");
        }
        // Beyond the analysis: clamped to the last symbol.
        let last = symbol_spectrum_shown(&pr.z, &a, a.nsym - 1);
        assert_eq!(symbol_spectrum_shown(&pr.z, &a, a.nsym + 7), last);
        assert_eq!(
            symbol_grid(&pr.z, &a, usize::MAX),
            symbol_grid(&pr.z, &a, a.nsym - 1)
        );
    }
}

/// Silence and a DC-only record: no grid, no NaN.
#[test]
fn silence_and_dc() {
    for (name, v) in [("silence", 0.0f32), ("dc", 0.3)] {
        let x = Samples::Real(vec![v; 20_000].into());
        let s = Signal::new(x, 9600.0, name);
        let pr = ofdm::prepare(&s, &Selection::default(), &no_progress).unwrap();
        let c = TwoSections::new().channel_params();
        let Ok(a) = ofdm::analyze_channels(&pr.z, pr.sr, pr.real, &c, &no_progress) else {
            eprintln!("{name}: no analysis");
            continue;
        };
        for k in [0, a.nsym / 2, a.nsym - 1] {
            assert_eq!(
                symbol_spectrum_shown(&pr.z, &a, k).own_grid,
                None,
                "{name} {k}"
            );
            let g = symbol_grid(&pr.z, &a, k);
            assert!(
                g.is_none_or(|g| g.coherence.is_finite() && g.delta_hz.is_finite()),
                "{name} {k}: {g:?}"
            );
        }
    }
}

/// The data section on the analysis grid with the analysis offset set to the tail's grid
/// (the user analysed the end section): now the data symbols are the ones on another grid,
/// and they switch, the tail does not (the logic is symmetric).
#[test]
fn analysis_on_the_tail_grid() {
    let t = TwoSections::new();
    let mut c = t.channel_params();
    c.offset_hz = t.off_tail;
    c.timing = t.lg as f64 + (t.data_symbols * (t.lu + t.lg)) as f64 - 40.0;
    let (pr, a) = t.run_with(&c);
    let sw = switched(&shown_all(&pr, &a));
    eprintln!("analysis on the tail grid: nsym {} switched {sw:?}", a.nsym);
    // Symbols before the tail's first one (its timing is in the record's data part).
    let first_tail = a
        .symbol_starts
        .iter()
        .position(|&u| u >= c.timing - 1.0)
        .unwrap();
    let tail_sw: Vec<usize> = sw.iter().copied().filter(|&k| k >= first_tail).collect();
    assert!(tail_sw.is_empty(), "tail symbols switched {tail_sw:?}");
    let data = (0..first_tail.saturating_sub(1))
        .filter(|k| sw.contains(k))
        .count();
    assert!(
        data * 10 >= (first_tail - 1) * 9,
        "data symbols on their own grid: {data} of {}",
        first_tail - 1
    );
}

/// Two data-only records of the property sweep (`slow_m6t_o30_grid_property.rs`, cases 98
/// and 149) whose data symbols are shown on an "own grid": few channels for the FFT size
/// (22 of 128, 7 of 64 bins) and LG 16. A narrowband signal has far fewer independent samples
/// in a CP window than LG, so chance CP correlations reach 0.66…0.86 at other shifts.
#[test]
fn narrowband_data_symbols_never_switch_repro() {
    let cases = [
        TwoSections {
            lu: 128,
            lg: 16,
            channels: 22,
            first_bin: 4,
            modulation: sa_gen::OfdmModulation::Dqpsk,
            data_symbols: 47,
            tail_symbols: 0,
            off_data: -17.190283841768338,
            snr: Some(12.410342749874427),
            seed: 198,
            echoes: vec![
                (
                    0.0008333333333333334,
                    0.44602699840768745,
                    -0.33537189186461097,
                ),
                (
                    0.0008333333333333334,
                    0.13975311122854647,
                    -0.2731810021323015,
                ),
            ],
            ..TwoSections::new()
        },
        TwoSections {
            lu: 64,
            lg: 16,
            channels: 7,
            first_bin: 2,
            modulation: sa_gen::OfdmModulation::Qpsk,
            data_symbols: 37,
            tail_symbols: 0,
            off_data: 54.524219314414715,
            snr: Some(6.99133046968014),
            seed: 249,
            ..TwoSections::new()
        },
    ];
    let analysis = [
        (17.286233894355142, -14.325223684232952),
        (15.650955345053516, 58.88154134277813),
    ];
    let mut bad = Vec::new();
    for (t, (timing, offset)) in cases.iter().zip(analysis) {
        let mut c = t.channel_params();
        (c.timing, c.offset_hz) = (timing, offset);
        let (pr, a) = t.run_with(&c);
        let shown = shown_all(&pr, &a);
        for k in switched(&shown) {
            bad.push(format!(
                "LU {} LG {} {} channels: symbol {k} {:?}",
                t.lu, t.lg, t.channels, shown[k].own_grid
            ));
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// Narrowband data-only records with the exact analysis parameters: 6 / 12 channels of LU 256,
/// LG 16 / 32 / 64, 5 / 15 dB, 3 seeds. No data symbol may switch.
#[test]
fn narrowband_data_only_records() {
    let mut bad = Vec::new();
    for channels in [6usize, 12] {
        for lg in [16usize, 32, 64] {
            for snr in [5.0, 15.0] {
                for seed in 0..3 {
                    let t = TwoSections {
                        lg,
                        channels,
                        first_bin: 20,
                        data_symbols: 40,
                        tail_symbols: 0,
                        off_data: 3.0,
                        snr: Some(snr),
                        seed: 900 + seed,
                        ..TwoSections::new()
                    };
                    let (pr, a) = t.run();
                    let shown = shown_all(&pr, &a);
                    let sw = switched(&shown);
                    if !sw.is_empty() {
                        bad.push(format!(
                            "{channels} ch LG {lg} {snr} dB seed {}: {sw:?} {:?}",
                            900 + seed,
                            shown[sw[0]].own_grid
                        ));
                    }
                }
            }
        }
    }
    eprintln!(
        "{} of 36 narrowband records switch:\n{}",
        bad.len(),
        bad.join("\n")
    );
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// The HF-modem-like data symbols (73 channels, LU 256 / LG 64 at Fd 9600) recorded at 48 kHz
/// and analysed there (LU 1280, LG 320, as Find CT gives it), 10 / 20 dB, with and without a
/// 1.5 ms echo: the CP window holds 320 samples but only ≈ 18 independent ones. No data symbol
/// may switch.
#[test]
fn high_sample_rate_record_data_only() {
    let mut bad = Vec::new();
    for (snr, echo, seed) in [
        (20.0, false, 1),
        (10.0, false, 2),
        (10.0, true, 3),
        (20.0, true, 4),
    ] {
        let mut p = sa_gen::OfdmParams::hf_modem_like(48000.0);
        p.burst = None;
        (p.symbols, p.seed, p.amp, p.offset_hz) = (50, seed, 0.2, 7.0);
        if echo {
            p.echoes = vec![(1.5e-3, 0.35, 0.35)];
        }
        let x = sa_gen::add_awgn(&sa_gen::ofdm(&p), snr, seed);
        let s = Signal::new(x, 48000.0, "hf48k");
        let pr = ofdm::prepare(&s, &Selection::default(), &no_progress).unwrap();
        let mut c = ofdm::ChannelParams::new(1280, 320, 1600.0, 320.0);
        c.offset_hz = 7.0;
        let a = ofdm::analyze_channels(&pr.z, pr.sr, pr.real, &c, &no_progress).unwrap();
        let shown = shown_all(&pr, &a);
        let sw = switched(&shown);
        eprintln!(
            "48 kHz {snr} dB echo {echo}: nsym {} switched {sw:?}",
            a.nsym
        );
        if !sw.is_empty() {
            bad.push(format!(
                "{snr} dB echo {echo}: {sw:?} {:?}",
                shown[sw[0]].own_grid
            ));
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}
