//! M5 fix round: regression tests for the reviewer / tester findings — D-4 centre frozen in
//! the raw domain, dominant tones in Count freqs and AOF, 1 % Br error, lock semantics,
//! phase detector on a V fragment, shift propagation, binary-only D-31, FSK-2 auto LPF.

use sa_analysis::fsk::{self, FskDemodParams, aof, histogram};
use sa_analysis::{OpKind, Operation};
use sa_core::{Param, ParamSource, Selection, Signal, SignalParams};
use sa_dsp::no_progress;
use sa_gen::{FmParams, FreqPulse};

fn pd(sig: &Signal, band: (f64, f64), parent: &SignalParams) -> Signal {
    let op = Operation::new(OpKind::PhaseDetector);
    let sel = Selection::default().with_freq(band.0, band.1);
    op.apply(sig, &sel, parent, &no_progress).unwrap().signal
}

fn with_br(br: f64) -> SignalParams {
    let mut p = SignalParams::default();
    p.set_baud_rate(Some(br), ParamSource::Manual);
    p
}

/// #1: switching the double half-wave detector on freezes its centre at the middle of the
/// raw markers; markers / threshold then live in the folded domain and moving them never
/// moves the centre. C4FM inner / outer levels decode without errors.
#[test]
fn rectify_centre_is_frozen() {
    let sr = 48_000.0;
    let fc = 12_000.0;
    let (s, dibits) = sa_gen::c4fm(sr, fc, 96_000, 0.5, 21);
    let s = sa_gen::add_awgn(&s, 25.0, 4);
    let f = pd(
        &Signal::new(s, sr, "c4fm"),
        (5_000.0, 19_000.0),
        &with_br(4800.0),
    );
    let mut p = FskDemodParams::new(4800.0, 2, fc - 1800.0, fc + 1800.0);
    p.set_rectify(true);
    assert_eq!(p.rect_centre, Some(fc));
    assert_eq!((p.lo, p.hi), (0.0, 1800.0));
    // The user drags the folded markers onto the inner / outer levels and the decision line.
    p.lo = 600.0;
    p.threshold = Some(1150.0);
    assert_eq!(p.rect_centre(), fc, "dragging must not move the centre");
    let r = fsk::demodulate(&f, &Selection::default(), &p, &no_progress).unwrap();
    let sps = sr / 4800.0;
    let mut e = 0;
    let mut n = 0;
    for (&t, &s) in r.instants.iter().zip(&r.symbols) {
        let k = (t / sps - 0.5).round() as usize;
        if k < 2 || k + 2 >= dibits.len() {
            continue;
        }
        let outer = sa_gen::c4fm_deviation(dibits[k]).abs() > 1000.0;
        n += 1;
        e += usize::from((s == 1) != outer);
    }
    println!("double half-wave, centre {fc}: {e} errors of {n}");
    assert_eq!(e, 0);
    // Switching off restores raw markers around the centre.
    p.set_rectify(false);
    assert_eq!((p.lo, p.hi), (fc - 1800.0, fc + 1800.0));
}

/// Values clustered at `lines` with per-line weights (dominance), as runs of 20 samples.
fn weighted_runs(lines: &[f64], weights: &[usize], w: f64, seed: u64) -> Vec<f32> {
    let mut r = sa_gen::Rng::new(seed);
    let total: usize = weights.iter().sum();
    let mut out = Vec::new();
    for i in 0..total * 60 {
        let mut pick = (r.next_u64() % total as u64) as usize;
        let mut k = 0;
        while pick >= weights[k] {
            pick -= weights[k];
            k += 1;
        }
        if i < lines.len() {
            k = i;
        }
        for _ in 0..20 {
            let mut s = 0.0;
            for _ in 0..12 {
                s += (r.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
            }
            out.push((lines[k] + (s - 6.0) * w) as f32);
        }
    }
    out
}

/// #2: one tone 5× stronger (at an extreme / in the middle) must not hide the others.
#[test]
fn dominant_tone_count_freqs_and_aof() {
    let lines: Vec<f64> = (0..8).map(|k| 1000.0 + 100.0 * f64::from(k)).collect();
    for (name, dom) in [("extreme", 0usize), ("middle", 4)] {
        let mut wts = vec![1usize; 8];
        wts[dom] = 5;
        let x = weighted_runs(&lines, &wts, 2.0, 3);
        let c = histogram::count_freqs_values(&x, 1000.0, 1700.0).unwrap();
        println!(
            "Count freqs, tone {dom} ×5 ({name}): N {}, Δf {:.3}",
            c.grid.n, c.grid.step
        );
        assert_eq!(c.grid.n, 8);
        assert!((c.grid.step - 100.0).abs() < 0.1);
    }
    // AOF on an 8-tone MFSK where one tone is sent 5× more often.
    let sr = 8000.0;
    let br = 100.0;
    for (name, dom) in [("extreme", 7u32), ("middle", 3)] {
        let mut r = sa_gen::Rng::new(9);
        let syms: Vec<u32> = (0..1200)
            .map(|_| {
                let v = r.next_u64() % 12;
                if v < 8 { v as u32 } else { dom }
            })
            .collect();
        let dev: Vec<f64> = syms.iter().map(|&s| (f64::from(s) - 3.5) * 150.0).collect();
        let x = sa_gen::fm_symbols(
            &FmParams {
                sample_rate: sr,
                carrier: 2000.0,
                baud: br,
                len: 1190 * 80,
                amp: 0.5,
                pulse: FreqPulse::Rect,
                complex: false,
            },
            &dev,
        );
        let sig = Signal::new(sa_gen::add_awgn(&x, 25.0, 2), sr, "dom");
        let sel = Selection::default().with_freq(1300.0, 2700.0);
        let a = aof::aof(&sig, &sel, &aof::default_params(sr, Some(br)), &no_progress).unwrap();
        println!(
            "AOF, tone {dom} ×5 ({name}): {} tones, spacing {:?}",
            a.tones.tones.len(),
            a.tones.spacing
        );
        assert_eq!(a.tones.tones.len(), 8);
        assert!((a.tones.spacing.unwrap() - 150.0).abs() < 1.0);
    }
}

fn fsk2(src: &[u32], sr: f64, br: f64, shift: f64) -> sa_core::Samples {
    let dev: Vec<f64> = src
        .iter()
        .map(|&s| if s == 1 { shift / 2.0 } else { -shift / 2.0 })
        .collect();
    sa_gen::fm_symbols(
        &FmParams {
            sample_rate: sr,
            carrier: 1800.0,
            baud: br,
            len: ((src.len() - 2) as f64 / br * sr) as usize,
            amp: 0.5,
            pulse: FreqPulse::Rect,
            complex: false,
        },
        &dev,
    )
}

/// #4: a Br entered 1 % off is found by the coarse search (±2 %): decoding is clean and the
/// clock line counts as locked; noise alone is not locked.
#[test]
fn br_error_one_percent_and_lock() {
    let sr = 8000.0;
    let br = 300.0;
    let mut r = sa_gen::Rng::new(5);
    let src: Vec<u32> = (0..4000).map(|_| (r.next_u64() & 1) as u32).collect();
    let x = sa_gen::add_awgn(&fsk2(&src, sr, br, 300.0), 15.0, 2);
    let f = pd(
        &Signal::new(x, sr, "f2"),
        (1500.0, 2100.0),
        &SignalParams::default(),
    );
    for err in [-0.01, 0.005, 0.01, 0.015] {
        let b = br * (1.0 + err);
        let dp = FskDemodParams::new(b, 2, 1650.0, 1950.0);
        let res = fsk::demodulate(&f, &Selection::default(), &dp, &no_progress).unwrap();
        let sps = sr / br;
        let mut e = 0;
        let mut n = 0;
        let mut best = usize::MAX;
        for off in -2i64..=2 {
            e = 0;
            n = 0;
            for (&t, &s) in res.instants.iter().zip(&res.symbols) {
                let k = (t / sps - 0.5).round() as i64 + off;
                if k < 2 || k as usize + 2 >= src.len() {
                    continue;
                }
                n += 1;
                e += usize::from(src[k as usize] != s);
            }
            best = best.min(e);
        }
        println!(
            "Br {:+.1} %: {best} errors of {n}, br_tracked {:.4}, line {:.1} dB, locked {}",
            err * 100.0,
            res.timing.br_tracked,
            res.timing.line_db,
            res.timing.locked
        );
        let _ = e;
        assert!((best as f64) / (n as f64) < 1e-3);
        assert!((res.timing.br_tracked - br).abs() < 0.02 * 0.01 * br);
        assert!(res.timing.locked);
    }
    // Noise only: no clock line.
    let noise = sa_gen::white_noise(80_000, 0.3, false, 1);
    let fnz = pd(
        &Signal::new(noise, sr, "n"),
        (1500.0, 2100.0),
        &SignalParams::default(),
    );
    let dp = FskDemodParams::new(br, 2, 1650.0, 1950.0);
    let res = fsk::demodulate(&fnz, &Selection::default(), &dp, &no_progress).unwrap();
    println!(
        "noise: line {:.1} dB, locked {}",
        res.timing.line_db, res.timing.locked
    );
    assert!(!res.timing.locked);
}

/// #11: the phase detector on a V fragment equals the whole-record output there (margins
/// of the filters' reach are taken from the record), also at the fragment edges.
#[test]
fn phase_detector_fragment_has_no_edge_transients() {
    let sr = 8000.0;
    let p = sa_gen::FskParams {
        sample_rate: sr,
        carrier: 1500.0,
        shift: 200.0,
        levels: 4,
        baud: 100.0,
        len: 40_000,
        amp: 0.5,
        complex: false,
        seed: 2,
    };
    let sig = Signal::new(sa_gen::fsk(&p), sr, "f");
    let parent = with_br(100.0);
    let whole = pd(&sig, (1000.0, 2000.0), &parent);
    let op = Operation::new(OpKind::PhaseDetector);
    let sel = Selection::default()
        .with_freq(1000.0, 2000.0)
        .with_time(10_000, 20_000);
    let frag = op.apply(&sig, &sel, &parent, &no_progress).unwrap().signal;
    let (w, fr) = (
        whole.samples.as_real().unwrap(),
        frag.samples.as_real().unwrap(),
    );
    assert_eq!(fr.len(), 10_000);
    let worst = fr
        .iter()
        .zip(&w[10_000..20_000])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("fragment vs whole record: max difference {worst:.4} Hz");
    assert!(worst < 0.05, "{worst}");
}

/// #12: the tone spacing follows Correct Br (frequency scaling) and is cleared by ACF.
#[test]
fn shift_propagation() {
    let sr = 8000.0;
    let sig = Signal::new(sa_gen::tone(sr, 8000, 1000.0, 0.5, 0.0), sr, "t");
    let mut parent = with_br(1000.0);
    parent.shift = Some(Param::new(200.0, ParamSource::Measured));
    let mut op = Operation::new(OpKind::CorrectBr);
    op.params.br_measured = Some(1000.0);
    op.params.br_nominal = Some(1200.0);
    let d = op
        .apply(&sig, &Selection::default(), &parent, &no_progress)
        .unwrap();
    assert!((d.params.shift.unwrap().value - 240.0).abs() < 1e-9);
    let d = Operation::new(OpKind::Acf)
        .apply(&sig, &Selection::default(), &parent, &no_progress)
        .unwrap();
    assert!(d.params.shift.is_none());
    let d = Operation::new(OpKind::Copy)
        .apply(
            &sig,
            &Selection::default().with_time(0, 100),
            &parent,
            &no_progress,
        )
        .unwrap();
    assert_eq!(d.params.shift, parent.shift);
}

/// #8: D-31 on a 4-level signal: an explicit "binary only" error, not a wrong label.
#[test]
fn shape_binary_only() {
    let sr = 8000.0;
    let p = sa_gen::FskParams {
        sample_rate: sr,
        carrier: 2000.0,
        shift: 300.0,
        levels: 4,
        baud: 250.0,
        len: 40_000,
        amp: 0.5,
        complex: false,
        seed: 3,
    };
    let f = pd(
        &Signal::new(sa_gen::add_awgn(&sa_gen::fsk(&p), 30.0, 1), sr, "m4"),
        (1300.0, 2700.0),
        &SignalParams::default(),
    );
    let x = f.samples.as_real().unwrap();
    let e = fsk::fsk_shape(x, (0, x.len()), sr, 250.0, None).unwrap_err();
    println!("{e}");
    assert!(e.contains("binary"));
}

/// #9: the auto LPF follows the n-Ary of the document: Br for FSK-2, 1.5·Br otherwise.
#[test]
fn auto_lpf_depends_on_levels() {
    let sr = 8000.0;
    let sig = Signal::new(sa_gen::tone(sr, 8000, 1000.0, 0.5, 0.0), sr, "t");
    let sel = Selection::default().with_freq(800.0, 1200.0);
    for (n, want) in [(Some(2u32), 100.0), (Some(4), 150.0), (None, 150.0)] {
        let mut parent = with_br(100.0);
        parent.n_ary = n;
        let d = Operation::new(OpKind::PhaseDetector)
            .apply(&sig, &sel, &parent, &no_progress)
            .unwrap();
        assert_eq!(d.record.params["lpf_hz"].as_f64(), Some(want), "{n:?}");
    }
}

/// Round 2 #2: the period search on a 20 M-bit stream in bounded memory (block-wise ACF,
/// O(max)) and reasonable time (release only; the former full-length FFT needed 3.9 GB).
#[test]
fn find_periods_20m_bits() {
    if cfg!(debug_assertions) {
        return;
    }
    let n = 20_000_000usize;
    let mut r = 3u64;
    let mut bits: Vec<u8> = (0..n)
        .map(|_| {
            r = r
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((r >> 40) & 1) as u8
        })
        .collect();
    let sync = [1u8, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1];
    let mut k = 0;
    while k + 48 <= n {
        bits[k..k + 16].copy_from_slice(&sync);
        k += 48;
    }
    let t0 = std::time::Instant::now();
    let p = fsk::bitview::find_periods(&bits, fsk::bitview::MAX_PERIOD, 6);
    let el = t0.elapsed().as_secs_f64();
    println!(
        "20 M bits: {:?} in {el:.2} s",
        p.iter().map(|c| c.period).collect::<Vec<_>>()
    );
    assert_eq!(p[0].period, 48);
    assert!(el < 30.0, "{el} s");
}

/// Round 2 #4: every other channel real but weak (3 / 6 / 12 / 25 % of the strong ones):
/// either the full grid is found, or the half grid comes with 2N−1 as an alternative
/// (never a silent N/2).
#[test]
fn weak_lines_between_channels_are_flagged() {
    let n = 15usize;
    let lines: Vec<f64> = (0..n).map(|k| 1000.0 + 50.0 * k as f64).collect();
    for rel in [0.03, 0.06, 0.12, 0.25] {
        // Strong even channels (weight 100), weak odd ones.
        let wts: Vec<usize> = (0..n)
            .map(|k| {
                if k % 2 == 0 {
                    100
                } else {
                    ((100.0 * rel) as usize).max(1)
                }
            })
            .collect();
        let x = weighted_runs(&lines, &wts, 1.5, 7);
        let c = histogram::count_freqs_values(&x, lines[0], lines[n - 1]).unwrap();
        println!(
            "odd channels at {:2.0} %: N {}, alternatives {:?}, weak midlines {}",
            rel * 100.0,
            c.grid.n,
            c.alternatives,
            c.weak_midlines
        );
        assert!(
            c.grid.n == n || (c.grid.n == 8 && c.alternatives.contains(&n)),
            "silent N/2 at {rel}: {c:?}"
        );
    }
}

/// Round 2 #1: MFSK keeps point-sampled decisions by default (integrate 0): no error floor
/// on dense MFSK; FSK-2 integrates (0.5).
#[test]
fn mfsk_64_128_no_error_floor() {
    assert_eq!(FskDemodParams::new(100.0, 2, 0.0, 1.0).integrate, 0.5);
    assert_eq!(FskDemodParams::new(100.0, 4, 0.0, 1.0).integrate, 0.0);
    let sr = 8000.0;
    for (m, shift, br, esn0) in [(64u32, 30.0, 25.0, 32.0), (128, 15.0, 12.5, 32.0)] {
        let p = sa_gen::FskParams {
            sample_rate: sr,
            carrier: 2000.0,
            shift,
            levels: m,
            baud: br,
            len: (sr * 1500.0 / br) as usize,
            amp: 0.5,
            complex: false,
            seed: u64::from(m),
        };
        let x = sa_gen::fsk(&p);
        let snr = esn0 - 10.0 * (sr / 2.0 / br).log10();
        let x = sa_gen::add_awgn(&x, snr, 3);
        let (a, b) = (sa_gen::fsk_tone(&p, 0), sa_gen::fsk_tone(&p, m - 1));
        let f = pd(
            &Signal::new(x, sr, "m"),
            (a - 4.0 * br, b + 4.0 * br),
            &with_br(br),
        );
        let src = sa_gen::fsk_symbols(&p);
        let sps = sr / br;
        let ser_of = |integ: f64| {
            let mut dp = FskDemodParams::new(br, m, a, b);
            dp.integrate = integ;
            let r = fsk::demodulate(&f, &Selection::default(), &dp, &no_progress).unwrap();
            let (mut e, mut n) = (0, 0);
            for (&t, &s) in r.instants.iter().zip(&r.symbols) {
                let k = (t / sps - 0.5).round() as usize;
                if k < 2 || k + 2 >= src.len() {
                    continue;
                }
                n += 1;
                e += usize::from(src[k] != s);
            }
            e as f64 / n as f64
        };
        let (s0, s5) = (ser_of(0.0), ser_of(0.5));
        println!(
            "MFSK-{m} at Es/N0 {esn0} dB: SER {s0:.4} (point, default) vs {s5:.4} (integrate 0.5)"
        );
        assert!(s0 <= s5, "MFSK-{m}: point {s0} vs integrated {s5}");
        if m == 128 {
            assert!(s5 > 2.0 * s0, "the integration floor shows on MFSK-128");
        }
        // The default for MFSK is the point sample.
        assert_eq!(FskDemodParams::new(br, m, a, b).integrate, 0.0);
        assert!(s0 <= 0.015, "MFSK-{m}: {s0}");
    }
}

/// Round 2 #1: the level display shows point samples (true C4FM levels ±600 / ±1800 Hz)
/// whatever the decision window.
#[test]
fn c4fm_level_display_shows_true_levels() {
    let sr = 48_000.0;
    let fc = 12_000.0;
    let (s, _) = sa_gen::c4fm(sr, fc, 96_000, 0.5, 21);
    let f = pd(
        &Signal::new(sa_gen::add_awgn(&s, 30.0, 4), sr, "c4fm"),
        (5_000.0, 19_000.0),
        &with_br(4800.0),
    );
    for integ in [0.0, 0.5] {
        let mut dp = FskDemodParams::new(4800.0, 4, fc - 1800.0, fc + 1800.0);
        dp.integrate = integ;
        let r = fsk::demodulate(&f, &Selection::default(), &dp, &no_progress).unwrap();
        for l in &r.level_stats {
            println!("integrate {integ}: line {} mean {:.1}", l.line, l.mean);
            // The Gaussian LPF (1.5·Br) takes ≈ 50 Hz off the raised-cosine peaks; the
            // integrated decision values were ≈ 130 Hz inside (±1670 Hz).
            assert!((l.mean - l.line).abs() < 70.0, "{l:?}");
        }
    }
}
