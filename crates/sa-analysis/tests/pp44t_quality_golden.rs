//! Tester, GitHub #25 stage 2 (P-44): the PhasePlane quality curve (`sa_analysis::pp_quality`)
//! against ground truth.
//!
//! * Golden: BPSK / QPSK / 8PSK / QAM-16 records with a noisy stretch in the middle, a
//!   silent stretch, a carrier jump, I/Q input: the bad part reads at least 8 dB worse and
//!   `best_run` (the app's `Best`) is the longest clean part within one block.
//! * Edges: a record shorter than one block, the 32-symbol minimum, NaN / ∞ stretches (also
//!   a whole NaN record), DC only, selection subranges (mid-file, touching the end, past the
//!   end, empty), several SR / BR ratios, determinism, progress and cancellation.
//! * Invariants of `block_bounds` and `best_run` over random inputs (a seeded generator; the
//!   crate has no proptest).

use std::ops::ControlFlow;
use std::sync::Mutex;

use sa_analysis::OpError;
use sa_analysis::phaseplane::{ConstellationKind, DemodParams, M2M4_FLOOR_DB, PllSpeed};
use sa_analysis::pp_quality::{
    self, MAX_BLOCKS, MAX_DB, MAX_DIP_BLOCKS, MIN_BLOCK_SYMBOLS, QualityBlock, QualityCurve,
    QualityParams,
};
use sa_core::{Complex32, Samples, Selection, Signal};

const SR: f64 = 8000.0;
const BR: f64 = 1000.0;
const FC: f64 = 1800.0;

fn shaped(c: sa_gen::Constellation, len: usize, fc: f64, complex: bool, seed: u64) -> Samples {
    sa_gen::shaped(&sa_gen::ShapedParams {
        constellation: c,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: fc,
        baud: BR,
        len,
        amp: 0.3,
        complex,
        seed,
    })
}

/// `x` with the noise of `snr_db` (full band) in the sample ranges given, else `base_db`.
fn splice_noise(x: &Samples, base_db: f64, parts: &[(usize, usize, f64)], seed: u64) -> Samples {
    let base = sa_gen::add_awgn(x, base_db, seed);
    let mut out = base.clone();
    for (i, &(a, b, db)) in parts.iter().enumerate() {
        let noisy = sa_gen::add_awgn(x, db, seed + 1000 + i as u64);
        match (&mut out, &noisy) {
            (Samples::Real(o), Samples::Real(n)) => {
                let mut v = o.to_vec();
                v[a..b].copy_from_slice(&n[a..b]);
                *o = v.into();
            }
            (Samples::Complex(o), Samples::Complex(n)) => {
                let mut v = o.to_vec();
                v[a..b].copy_from_slice(&n[a..b]);
                *o = v.into();
            }
            _ => unreachable!(),
        }
    }
    out
}

fn qparams(kind: ConstellationKind, n_ary: u32, fc: f64) -> QualityParams {
    QualityParams {
        demod: DemodParams {
            carrier: fc,
            br: BR,
            n_ary,
            kind,
            pll: PllSpeed::Fast,
            ..DemodParams::default()
        },
        block_symbols: 0,
    }
}

fn run(s: &Signal, sel: &Selection, p: &QualityParams) -> QualityCurve {
    pp_quality::compute(s, sel, p, &sa_dsp::no_progress).expect("quality curve")
}

/// Blocks entirely inside `[a, b)`.
fn inside(c: &QualityCurve, a: usize, b: usize) -> Vec<QualityBlock> {
    c.blocks
        .iter()
        .filter(|q| q.start >= a && q.end <= b)
        .copied()
        .collect()
}

fn mean(v: &[QualityBlock]) -> f64 {
    assert!(!v.is_empty());
    v.iter().map(|b| b.db).sum::<f64>() / v.len() as f64
}

/// Structural invariants every curve must satisfy.
fn check_shape(c: &QualityCurve, what: &str) {
    assert!(!c.blocks.is_empty(), "{what}");
    assert_eq!(c.blocks[0].start, c.range.0, "{what}");
    assert_eq!(c.blocks.last().unwrap().end, c.range.1, "{what}");
    assert!(
        c.blocks.windows(2).all(|w| w[0].end == w[1].start),
        "{what}: gaps"
    );
    assert!(c.blocks.len() <= MAX_BLOCKS, "{what}");
    assert!(c.block_symbols >= MIN_BLOCK_SYMBOLS, "{what}");
    for b in &c.blocks {
        assert!(b.end > b.start, "{what}: {b:?}");
        assert!(
            b.db.is_finite() && b.db >= M2M4_FLOOR_DB && b.db <= MAX_DB,
            "{what}: {b:?}"
        );
        if b.floor {
            assert_eq!(b.db, M2M4_FLOOR_DB, "{what}: {b:?}");
        }
    }
    assert!(c.baseline_db.is_finite(), "{what}");
}

/// The best run's samples and the size of one block (the longest block: "within one block").
fn best_span(c: &QualityCurve) -> ((usize, usize), usize) {
    let (i0, i1) = c.best_run(3.0).expect("a good segment");
    let sp = c.span(i0, i1).unwrap();
    let blk = c.blocks.iter().map(|b| b.end - b.start).max().unwrap();
    (sp, blk)
}

/// P-44 golden over the PSK / QAM constellations: clean [0, 55 %), noisy [55 %, 80 %), clean
/// [80 %, 100 %). The noisy stretch reads ≥ 8 dB worse; `Best` is [0, 55 %) within one block
/// (the longest clean run).
#[test]
fn noisy_stretch_in_the_middle_psk_and_qam() {
    let len = 160_000; // 20 000 symbols
    let (na, nb) = (len * 55 / 100, len * 80 / 100);
    // (generator, kind, n-ary, clean SNR, noisy SNR) — full-band SNR, in-band is +4.7 dB.
    let cases = [
        (
            sa_gen::Constellation::Bpsk,
            ConstellationKind::Psk,
            2,
            25.0,
            3.0,
        ),
        (
            sa_gen::Constellation::Qpsk,
            ConstellationKind::Psk,
            4,
            25.0,
            5.0,
        ),
        (
            sa_gen::Constellation::Psk8,
            ConstellationKind::Psk,
            8,
            30.0,
            10.0,
        ),
        (
            sa_gen::Constellation::Qam16,
            ConstellationKind::Qam16,
            4,
            32.0,
            12.0,
        ),
    ];
    let mut fails = Vec::new();
    for (i, &(g, kind, n_ary, clean_db, noisy_db)) in cases.iter().enumerate() {
        let what = format!("{g:?}");
        let x = shaped(g, len, FC, false, 50 + i as u64);
        let s = Signal::new(
            splice_noise(&x, clean_db, &[(na, nb, noisy_db)], 60 + i as u64),
            SR,
            "t",
        );
        // The carrier entered 3 Hz off (as typed from a sonogram).
        let c = run(&s, &Selection::default(), &qparams(kind, n_ary, FC + 3.0));
        check_shape(&c, &what);
        let clean: Vec<_> = inside(&c, 0, na)
            .into_iter()
            .chain(inside(&c, nb, len))
            .collect();
        let noisy = inside(&c, na, nb);
        let (mc, mn) = (mean(&clean), mean(&noisy));
        let worst_clean = clean.iter().map(|b| b.db).fold(f64::INFINITY, f64::min);
        let best_noisy = noisy.iter().map(|b| b.db).fold(f64::NEG_INFINITY, f64::max);
        eprintln!(
            "{what}: {} blocks of {} sym; clean mean {mc:.1} dB (worst {worst_clean:.1}), \
             noisy mean {mn:.1} dB (best {best_noisy:.1}), baseline {:.1}",
            c.blocks.len(),
            c.block_symbols,
            c.baseline_db
        );
        assert!(mc >= mn + 8.0, "{what}: clean {mc:.1} vs noisy {mn:.1}");
        assert!(
            worst_clean > best_noisy,
            "{what}: worst clean {worst_clean:.1} vs best noisy {best_noisy:.1}"
        );
        let locked = clean.iter().filter(|b| b.carrier_locked).count();
        assert!(
            locked * 10 >= clean.len() * 9,
            "{what}: {locked}/{} clean blocks locked",
            clean.len()
        );
        let ((a, b), blk) = best_span(&c);
        eprintln!(
            "{what}: best {a}..{b} vs 0..{na} (block {blk}; errors {} / {} samples)",
            a,
            b.abs_diff(na)
        );
        // Within one block of the boundary, or of the end of the last block that is clean
        // throughout (the boundary may fall inside a block).
        let last_clean_end = c
            .blocks
            .iter()
            .filter(|q| q.end <= na)
            .map(|q| q.end)
            .max()
            .unwrap();
        if !(a <= blk && (b.abs_diff(na) <= blk || b.abs_diff(last_clean_end) <= blk)) {
            let sm = c.smoothed();
            let k = c.block_at(na).unwrap();
            let around: Vec<String> = (k.saturating_sub(6)..(k + 2).min(c.blocks.len()))
                .map(|i| {
                    format!(
                        "#{i} {}..{} {:.1} (sm {:.1})",
                        c.blocks[i].start, c.blocks[i].end, c.blocks[i].db, sm[i]
                    )
                })
                .collect();
            fails.push(format!(
                "{what}: best {a}..{b} vs 0..{na} (block {blk}), max sm {:.1}: {around:?}",
                sm.iter().copied().fold(f64::MIN, f64::max)
            ));
        }
    }
    assert!(fails.is_empty(), "{fails:#?}");
}

/// Silence in [30 %, 45 %): the blocks inside it are at the floor (grey, no constellation);
/// `Best` is the longer clean part after it, within one block.
#[test]
fn silent_stretch() {
    let len = 120_000;
    let (sa, sb) = (len * 30 / 100, len * 45 / 100);
    let x = shaped(sa_gen::Constellation::Qpsk, len, FC, false, 3);
    let mut v = sa_gen::add_awgn(&x, 25.0, 4).as_real().unwrap().to_vec();
    for z in &mut v[sa..sb] {
        *z = 0.0;
    }
    let s = Signal::new(v.into(), SR, "t");
    let c = run(
        &s,
        &Selection::default(),
        &qparams(ConstellationKind::Psk, 4, FC),
    );
    check_shape(&c, "silence");
    let quiet = inside(&c, sa, sb);
    assert!(!quiet.is_empty());
    assert!(
        quiet.iter().all(|b| b.floor && !b.carrier_locked),
        "{quiet:?}"
    );
    let after = inside(&c, sb, len);
    let good = after.iter().filter(|b| b.db > 15.0).count();
    eprintln!(
        "silence: {} quiet blocks at the floor; {good}/{} blocks after it above 15 dB; \
         first after: {:?}",
        quiet.len(),
        after.len(),
        after.first()
    );
    let ((a, b), blk) = best_span(&c);
    assert!(
        a.abs_diff(sb) <= blk && b == len,
        "best {a}..{b} vs {sb}..{len} (block {blk})"
    );
}

/// A carrier jump in the middle. 150 Hz with AFC off: the second half (wrong carrier for the
/// PLL) reads ≥ 8 dB worse and `Best` is the first half. 60 Hz (inside the AFC range of
/// ±10 % of BR) with AFC on (the default): every block's own demodulation re-acquires the
/// carrier, so the blocks away from the jump read well on both sides.
#[test]
fn carrier_jump_in_the_middle() {
    let len = 128_000;
    let half = len / 2;
    let a = shaped(sa_gen::Constellation::Bpsk, len, FC, false, 8);
    let jump = |df: f64| {
        let b = shaped(sa_gen::Constellation::Bpsk, len, FC + df, false, 9);
        let (a, b) = (a.as_real().unwrap(), b.as_real().unwrap());
        let v: Vec<f32> = (0..len)
            .map(|i| if i < half { a[i] } else { b[i] })
            .collect();
        Signal::new(
            sa_gen::add_awgn(&Samples::Real(v.into()), 25.0, 10),
            SR,
            "t",
        )
    };
    let s = jump(150.0);
    let mut p = qparams(ConstellationKind::Psk, 2, FC);
    p.demod.afc = false;
    let c = run(&s, &Selection::default(), &p);
    check_shape(&c, "jump, AFC off");
    let (m1, m2) = (mean(&inside(&c, 0, half)), mean(&inside(&c, half, len)));
    eprintln!("jump, AFC off: first half {m1:.1} dB, second half {m2:.1} dB");
    assert!(m1 >= m2 + 8.0, "{m1} {m2}");
    let ((sa, sb), blk) = best_span(&c);
    assert!(
        sa <= blk && sb.abs_diff(half) <= blk,
        "best {sa}..{sb} (block {blk})"
    );

    // 60 Hz: inside the AFC's search range (±10 % of BR).
    let s = jump(60.0);
    p.demod.afc = true;
    let c = run(&s, &Selection::default(), &p);
    check_shape(&c, "jump, AFC on");
    let lead = (pp_quality::LEAD_SYMBOLS as f64 * SR / BR) as usize;
    let far1 = inside(&c, 0, half - lead);
    let far2 = inside(&c, half + lead, len);
    let (m1, m2) = (mean(&far1), mean(&far2));
    eprintln!(
        "jump, AFC on: first half {m1:.1} dB, second half (lead-in past the jump) {m2:.1} dB"
    );
    assert!(m1 > 15.0, "{m1}");
    assert!(
        far2.iter().filter(|b| b.carrier_locked).count() * 10 >= far2.len() * 9,
        "AFC re-acquires after the jump: {far2:?}"
    );
}

/// I/Q (complex) BPSK and QPSK with the second half noisy: the same golden as on real records.
#[test]
fn iq_records_noisy_second_half() {
    let len = 96_000;
    let half = len / 2;
    for (i, (g, n)) in [
        (sa_gen::Constellation::Bpsk, 2),
        (sa_gen::Constellation::Qpsk, 4),
    ]
    .into_iter()
    .enumerate()
    {
        let x = shaped(g, len, -700.0, true, 20 + i as u64);
        let s = Signal::new(
            splice_noise(&x, 25.0, &[(half, len, 2.0)], 30 + i as u64),
            SR,
            "iq",
        );
        let c = run(
            &s,
            &Selection::default(),
            &qparams(ConstellationKind::Psk, n, -700.0),
        );
        check_shape(&c, "iq");
        let (m1, m2) = (mean(&inside(&c, 0, half)), mean(&inside(&c, half, len)));
        eprintln!("iq {g:?}: clean {m1:.1} dB, noisy {m2:.1} dB");
        assert!(m1 >= m2 + 8.0, "{g:?}: {m1} {m2}");
        let ((a, b), blk) = best_span(&c);
        assert!(a <= blk && b.abs_diff(half) <= blk, "{g:?}: {a}..{b}");
    }
}

/// Records shorter than one block: one block over the whole range, still a sensible value;
/// 32 symbols is the minimum (31 is refused); an empty record and a zero-length selection
/// are refused or analysed without panics.
#[test]
fn short_records_and_minimum_length() {
    let x = shaped(sa_gen::Constellation::Bpsk, 1600, FC, false, 1); // 200 symbols
    let s = Signal::new(sa_gen::add_awgn(&x, 25.0, 2), SR, "t");
    let p = qparams(ConstellationKind::Psk, 2, FC);
    let c = run(&s, &Selection::default(), &p);
    check_shape(&c, "200 symbols");
    assert_eq!(c.blocks.len(), 1);
    assert_eq!((c.blocks[0].start, c.blocks[0].end), (0, 1600));
    eprintln!("200 symbols: {:?}", c.blocks[0]);
    assert!(c.blocks[0].db > 10.0, "{:?}", c.blocks[0]);
    assert_eq!(c.best_run(3.0), Some((0, 0)));

    // Exactly 32 symbols: accepted; 31: refused.
    let ok = pp_quality::compute(
        &s,
        &Selection::default().with_time(400, 400 + 32 * 8),
        &p,
        &sa_dsp::no_progress,
    );
    match &ok {
        Ok(c) => check_shape(c, "32 symbols"),
        Err(e) => panic!("32 symbols refused: {e:?}"),
    }
    let short = pp_quality::compute(
        &s,
        &Selection::default().with_time(400, 400 + 31 * 8),
        &p,
        &sa_dsp::no_progress,
    );
    assert!(matches!(short, Err(OpError::Invalid(_))), "{short:?}");

    // An empty record.
    let empty = Signal::new(Samples::Real(Vec::<f32>::new().into()), SR, "e");
    let r = pp_quality::compute(&empty, &Selection::default(), &p, &sa_dsp::no_progress);
    assert!(matches!(r, Err(OpError::Invalid(_))), "{r:?}");

    // A zero-length selection (start == end) is no V range: the whole record.
    let c = run(&s, &Selection::default().with_time(800, 800), &p);
    assert_eq!(c.range, (0, 1600));
}

/// Non-finite samples count as 0: a NaN stretch longer than a block reads the floor (no
/// constellation) and the clean parts are unaffected; NaN at the very start / end; ±∞; a
/// record of NaN only has no good segment.
#[test]
fn nan_and_inf_stretches() {
    let len = 80_000;
    let x = shaped(sa_gen::Constellation::Bpsk, len, FC, false, 70);
    let mut v = sa_gen::add_awgn(&x, 25.0, 71).as_real().unwrap().to_vec();
    let (na, nb) = (30_000, 42_000); // 1500 symbols, several blocks
    for z in &mut v[na..nb] {
        *z = f32::NAN;
    }
    for z in &mut v[..40] {
        *z = f32::INFINITY;
    }
    for z in &mut v[len - 40..] {
        *z = f32::NEG_INFINITY;
    }
    let s = Signal::new(v.into(), SR, "t");
    let c = run(
        &s,
        &Selection::default(),
        &qparams(ConstellationKind::Psk, 2, FC),
    );
    check_shape(&c, "nan");
    let dead = inside(&c, na, nb);
    assert!(!dead.is_empty());
    assert!(dead.iter().all(|b| b.floor), "{dead:?}");
    let before = inside(&c, 2_000, na);
    let after = inside(&c, nb + 4_096 + 2_000, len - 2_000);
    eprintln!(
        "nan: before {:.1} dB, after {:.1} dB, dead {}",
        mean(&before),
        mean(&after),
        dead.len()
    );
    assert!(before.iter().all(|b| b.db > 15.0), "{before:?}");
    assert!(after.iter().all(|b| b.db > 15.0), "{after:?}");
    // First and last block: still finite values (checked by check_shape) and good.
    assert!(c.blocks[0].db > 10.0, "{:?}", c.blocks[0]);
    assert!(c.blocks.last().unwrap().db > 10.0, "{:?}", c.blocks.last());

    // I/Q with NaN in one component only.
    let xc = shaped(sa_gen::Constellation::Qpsk, len, 300.0, true, 72);
    let mut vc = sa_gen::add_awgn(&xc, 25.0, 73)
        .as_complex()
        .unwrap()
        .to_vec();
    for z in &mut vc[na..nb] {
        z.im = f32::NAN;
    }
    let sc = Signal::new(vc.into(), SR, "iq");
    let c = run(
        &sc,
        &Selection::default(),
        &qparams(ConstellationKind::Psk, 4, 300.0),
    );
    check_shape(&c, "iq nan");
    assert!(inside(&c, 2_000, na).iter().all(|b| b.db > 15.0));

    // NaN only.
    let all_nan = Signal::new(vec![f32::NAN; 40_000].into(), SR, "n");
    let c = run(
        &all_nan,
        &Selection::default(),
        &qparams(ConstellationKind::Psk, 2, FC),
    );
    check_shape(&c, "all nan");
    assert!(c.blocks.iter().all(|b| b.floor), "{:?}", c.blocks);
    assert_eq!(c.best_run(3.0), None);
    let all_nan_iq = Signal::new(
        vec![Complex32::new(f32::NAN, f32::NAN); 40_000].into(),
        SR,
        "n",
    );
    let c = run(
        &all_nan_iq,
        &Selection::default(),
        &qparams(ConstellationKind::Psk, 4, 0.0),
    );
    assert!(c.blocks.iter().all(|b| b.floor));
}

/// DC only and pure silence: every block at the floor, no good segment.
#[test]
fn dc_and_silence_have_no_constellation() {
    for (what, v) in [
        ("dc", vec![0.25f32; 40_000]),
        ("zero", vec![0.0f32; 40_000]),
    ] {
        let s = Signal::new(v.into(), SR, what);
        let c = run(
            &s,
            &Selection::default(),
            &qparams(ConstellationKind::Psk, 2, FC),
        );
        check_shape(&c, what);
        assert!(
            c.blocks.iter().all(|b| b.floor && !b.carrier_locked),
            "{what}: {:?}",
            c.blocks
        );
        assert_eq!(c.best_run(3.0), None, "{what}");
    }
}

/// Selection subranges: mid-file (absolute samples), touching the end, partly past the end
/// (clamped), a subrange of the noisy part alone (no clean blocks there), and the curve on
/// a subrange agreeing with the whole-record curve on the clean part.
#[test]
fn selection_subranges() {
    let len = 96_000;
    let half = len / 2;
    let x = shaped(sa_gen::Constellation::Bpsk, len, FC, false, 90);
    let s = Signal::new(splice_noise(&x, 25.0, &[(half, len, 3.0)], 91), SR, "t");
    let p = qparams(ConstellationKind::Psk, 2, FC);

    let c = run(&s, &Selection::default().with_time(12_345, 60_001), &p);
    check_shape(&c, "mid");
    assert_eq!(c.range, (12_345, 60_001));
    assert_eq!(c.block_at(12_344), None);
    assert_eq!(c.block_at(12_345), Some(0));
    let ((a, b), blk) = best_span(&c);
    assert!(
        a.abs_diff(12_345) <= blk && b.abs_diff(half) <= blk,
        "{a}..{b}"
    );

    let c = run(&s, &Selection::default().with_time(70_000, len), &p);
    check_shape(&c, "end");
    assert_eq!(c.range, (70_000, len));
    assert!(c.blocks.iter().all(|b| b.db < 15.0), "{:?}", c.blocks);

    let c = run(&s, &Selection::default().with_time(80_000, 10 * len), &p);
    assert_eq!(c.range, (80_000, len));

    // The clean half on its own: every block clean, the best run is all of it.
    let c = run(&s, &Selection::default().with_time(0, half), &p);
    check_shape(&c, "clean half");
    assert!(c.blocks.iter().all(|b| b.db > 15.0), "{:?}", c.blocks);
    let ((a, b), _) = best_span(&c);
    assert_eq!((a, b), (0, half));

    // A frequency band in the selection does not change the V range.
    let c = run(
        &s,
        &Selection::default()
            .with_time(0, half)
            .with_freq(1000.0, 2600.0),
        &p,
    );
    assert_eq!(c.range, (0, half));
}

/// Several SR / BR ratios (integer and fractional samples per symbol): a clean record reads
/// well in every block; the block length in samples matches `block_symbols × SR / BR`.
#[test]
fn sample_rate_ratios() {
    let cases = [
        (8000.0, 2400.0, 1900.0),
        (11025.0, 1200.0, 2400.0),
        (48000.0, 2400.0, 7000.0),
        (96000.0, 9600.0, 20000.0),
    ];
    for (i, &(sr, br, fc)) in cases.iter().enumerate() {
        let len = (12_000.0 * sr / br) as usize; // 12 000 symbols
        let x = sa_gen::shaped(&sa_gen::ShapedParams {
            constellation: sa_gen::Constellation::Qpsk,
            pulse: sa_gen::Pulse::rrc(0.35),
            sample_rate: sr,
            carrier: fc,
            baud: br,
            len,
            amp: 0.3,
            complex: false,
            seed: 40 + i as u64,
        });
        // In-band SNR about 25 dB.
        let full = 25.0 - 10.0 * (sr / (2.0 * br * 1.35)).log10();
        let s = Signal::new(sa_gen::add_awgn(&x, full, 41 + i as u64), sr, "t");
        let mut p = qparams(ConstellationKind::Psk, 4, fc);
        p.demod.br = br;
        let c = pp_quality::compute(&s, &Selection::default(), &p, &sa_dsp::no_progress)
            .unwrap_or_else(|e| panic!("{sr}/{br}: {e:?}"));
        check_shape(&c, "ratio");
        let sps = sr / br;
        let min_len = (c.block_symbols as f64 * sps).floor() as usize;
        assert!(
            c.blocks.iter().all(|b| b.end - b.start >= min_len),
            "{sr}/{br}: blocks shorter than {} symbols",
            c.block_symbols
        );
        let low = c.blocks.iter().filter(|b| b.db < 15.0).count();
        eprintln!(
            "{sr}/{br}: {} blocks of {} sym, mean {:.1} dB, {low} below 15 dB",
            c.blocks.len(),
            c.block_symbols,
            mean(&c.blocks)
        );
        assert_eq!(low, 0, "{sr}/{br}: {:?}", c.blocks);
        assert!(c.blocks.iter().all(|b| b.carrier_locked), "{sr}/{br}");
    }
}

/// The blocks run in parallel: two runs give the same curve; progress rises to 1; a cancel
/// at the first report or midway gives `Cancelled`.
#[test]
fn determinism_progress_and_cancellation() {
    let len = 64_000;
    let x = shaped(sa_gen::Constellation::Bpsk, len, FC, false, 5);
    let s = Signal::new(splice_noise(&x, 25.0, &[(20_000, 30_000, 5.0)], 6), SR, "t");
    let p = qparams(ConstellationKind::Psk, 2, FC);
    let c1 = run(&s, &Selection::default(), &p);
    let c2 = run(&s, &Selection::default(), &p);
    assert_eq!(c1, c2);

    let seen = Mutex::new(Vec::new());
    let rec = |f: f32| {
        seen.lock().unwrap().push(f);
        ControlFlow::Continue(())
    };
    let c3 = pp_quality::compute(&s, &Selection::default(), &p, &rec).unwrap();
    assert_eq!(c3, c1);
    let v = seen.into_inner().unwrap();
    assert!(v.windows(2).all(|w| w[1] >= w[0]), "{v:?}");
    assert_eq!(*v.last().unwrap(), 1.0);
    assert!(v.iter().all(|f| (0.0..=1.0).contains(f)));

    let at_once = |_: f32| ControlFlow::Break(());
    assert!(matches!(
        pp_quality::compute(&s, &Selection::default(), &p, &at_once),
        Err(OpError::Cancelled)
    ));
    let midway = |f: f32| {
        if f >= 0.5 {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    };
    assert!(matches!(
        pp_quality::compute(&s, &Selection::default(), &p, &midway),
        Err(OpError::Cancelled)
    ));
}

/// Invalid parameters are refused (no panic): BR 0 / negative / NaN, BR above the Nyquist
/// rate, a NaN carrier.
#[test]
fn invalid_parameters() {
    let x = shaped(sa_gen::Constellation::Bpsk, 16_000, FC, false, 1);
    let s = Signal::new(x, SR, "t");
    for (what, f) in [
        (
            "br 0",
            (|p: &mut DemodParams| p.br = 0.0) as fn(&mut DemodParams),
        ),
        ("br <0", |p| p.br = -1000.0),
        ("br nan", |p| p.br = f64::NAN),
        ("br > sr", |p| p.br = 20_000.0),
        ("fc nan", |p| p.carrier = f64::NAN),
    ] {
        let mut p = qparams(ConstellationKind::Psk, 2, FC);
        f(&mut p.demod);
        let r = pp_quality::compute(&s, &Selection::default(), &p, &sa_dsp::no_progress);
        assert!(r.is_err(), "{what}: {:?}", r.map(|c| c.blocks.len()));
    }
}

/// Seeded SplitMix64.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn range(&mut self, lo: u64, hi: u64) -> u64 {
        lo + self.next() % (hi - lo + 1)
    }
    fn f(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// `block_bounds` invariants over random ranges / rates / block lengths: contiguous,
/// covering the range, at most `MAX_BLOCKS`, at least one, every block at least the reported
/// block length (when the range holds that many symbols).
#[test]
fn block_bounds_invariants() {
    let mut r = Rng(0x5eed);
    for _ in 0..3000 {
        let start = r.range(0, 1_000_000) as usize;
        let len = r.range(1, 50_000_000) as usize;
        let sr = [8000.0, 11025.0, 48000.0, 96000.0, 1.0e6][r.range(0, 4) as usize];
        let br = sr / (2.0 + r.f() * 200.0);
        let bs = if r.range(0, 1) == 0 {
            0
        } else {
            r.range(1, 20_000) as usize
        };
        let (got_bs, b) = pp_quality::block_bounds((start, start + len), sr, br, bs);
        let ctx = format!("start {start} len {len} sr {sr} br {br} bs {bs}");
        assert!(!b.is_empty() && b.len() <= MAX_BLOCKS, "{ctx}: {}", b.len());
        assert!(got_bs >= MIN_BLOCK_SYMBOLS && got_bs >= bs, "{ctx}");
        assert_eq!(b[0].0, start, "{ctx}");
        assert_eq!(b.last().unwrap().1, start + len, "{ctx}");
        assert!(b.windows(2).all(|w| w[0].1 == w[1].0), "{ctx}");
        assert!(b.iter().all(|(s, e)| e > s), "{ctx}");
        let symbols = len as f64 * br / sr;
        if symbols >= got_bs as f64 {
            let min = (got_bs as f64 * sr / br).floor() as usize;
            assert!(
                b.iter().all(|(s, e)| e - s + 1 >= min),
                "{ctx}: a block shorter than {got_bs} symbols"
            );
        } else {
            assert_eq!(b.len(), 1, "{ctx}");
        }
    }
}

/// `best_run` invariants over random curves (the rules of `QualityCurve::best_run`, P-44
/// fix: a robust level and bridged dips): the level is at most the highest smoothed value
/// less the drop; every block of the run is above the floor and within another drop of the
/// level (smoothed, or its own metric at the ends); the run holds a good block, cannot be
/// extended by a good block, is one of `good_runs` (which cover every good block, disjoint
/// and not adjacent) and the longest of them, and every bridged chain of good blocks (gaps of
/// at most `MAX_DIP_BLOCKS` weak blocks) lies inside one run, so none is longer.
#[test]
fn best_run_invariants() {
    let mut r = Rng(42);
    for _ in 0..2000 {
        let n = r.range(0, 60) as usize;
        let mut start = 0;
        let blocks: Vec<QualityBlock> = (0..n)
            .map(|_| {
                let w = r.range(5, 50) as usize;
                let floor = r.range(0, 5) == 0;
                let db = if floor {
                    M2M4_FLOOR_DB
                } else {
                    -10.0 + r.f() * 50.0
                };
                let b = QualityBlock {
                    start,
                    end: start + w,
                    db,
                    floor,
                    carrier_locked: true,
                    clock_locked: true,
                };
                start += w;
                b
            })
            .collect();
        let c = QualityCurve {
            params: qparams(ConstellationKind::Psk, 2, FC),
            blocks,
            range: (0, start),
            sample_rate: SR,
            block_symbols: MIN_BLOCK_SYMBOLS,
            baseline_db: 0.0,
        };
        let drop = r.f() * 6.0;
        let sm = c.smoothed();
        assert_eq!(sm.len(), n);
        let best = sm
            .iter()
            .copied()
            .filter(|&d| d > M2M4_FLOOR_DB)
            .reduce(f64::max);
        let level = c.good_level(drop);
        assert_eq!(level.is_some(), best.is_some(), "{sm:?}");
        let t = level.unwrap_or(0.0);
        if let Some(best) = best {
            assert!(t <= best - drop + 1e-9, "{sm:?} {t}");
        }
        let good = |i: usize| sm[i] > M2M4_FLOOR_DB && sm[i] >= t;
        let raw = |i: usize| {
            let v = if c.blocks[i].floor {
                M2M4_FLOOR_DB
            } else {
                c.blocks[i].db
            };
            v > M2M4_FLOOR_DB && v >= t - drop
        };
        let weak = |i: usize| sm[i] > M2M4_FLOOR_DB && sm[i] >= t - drop;
        let close = |i: usize| weak(i) || raw(i);
        let span = |(a, b): (usize, usize)| c.blocks[b].end - c.blocks[a].start;
        let runs = c.good_runs(drop);
        // The runs: disjoint, not adjacent, every block close, a good block in each, the
        // blocks next to them not good, every good block inside one.
        for w in runs.windows(2) {
            assert!(w[1].0 > w[0].1 + 1, "{runs:?}");
        }
        for &(a, b) in &runs {
            assert!(a <= b && b < n);
            assert!((a..=b).all(close), "{sm:?} {a} {b}");
            assert!((a..=b).any(good), "{sm:?} {a} {b}");
            assert!(a == 0 || !good(a - 1), "{sm:?} {a} {b}");
            assert!(b + 1 == n || !good(b + 1), "{sm:?} {a} {b}");
        }
        for i in (0..n).filter(|&i| good(i)) {
            assert!(
                runs.iter().any(|&(a, b)| (a..=b).contains(&i)),
                "{sm:?} {i}"
            );
        }
        // Bridged chains of good blocks (gaps of at most MAX_DIP_BLOCKS weak blocks), found
        // independently: each lies inside one run.
        let mut i = 0;
        while i < n {
            if !good(i) {
                i += 1;
                continue;
            }
            let mut j = i;
            let mut k = i + 1;
            while k < n && k - j <= MAX_DIP_BLOCKS + 1 && weak(k) {
                if good(k) {
                    j = k;
                }
                k += 1;
            }
            assert!(
                runs.iter().any(|&(a, b)| a <= i && j <= b),
                "{sm:?} chain {i}..{j} not in {runs:?}"
            );
            i = j + 1;
        }
        match c.best_run(drop) {
            None => assert!(best.is_none() && runs.is_empty(), "{sm:?}"),
            Some((a, b)) => {
                assert!(runs.contains(&(a, b)), "{runs:?} {a} {b}");
                assert!(a == 0 || !good(a - 1));
                assert!(b + 1 == n || !good(b + 1));
                // No longer run (the earliest on a tie).
                let len = span((a, b));
                for &r in &runs {
                    assert!(span(r) <= len, "{runs:?} {a} {b}");
                    if span(r) == len {
                        assert!(r.0 >= a, "{runs:?} {a} {b}");
                    }
                }
            }
        }
        // block_at agrees with the spans.
        for (k, b) in c.blocks.iter().enumerate() {
            assert_eq!(c.block_at(b.start), Some(k));
            assert_eq!(c.block_at(b.end - 1), Some(k));
        }
        assert_eq!(c.block_at(start), None);
    }
}

type Case = (sa_gen::Constellation, ConstellationKind, u32, f64, f64);

/// P-44 acceptance over many records: a record whose second half has added noise; `Best`
/// must be the clean half within one block (BPSK 25 / 3 dB as in the requirement row; QPSK).
#[test]
fn best_is_the_clean_half_over_seeds() {
    halves_sweep(&[
        (
            sa_gen::Constellation::Bpsk,
            ConstellationKind::Psk,
            2,
            25.0,
            3.0,
        ),
        (
            sa_gen::Constellation::Qpsk,
            ConstellationKind::Psk,
            4,
            30.0,
            8.0,
        ),
    ]);
}

/// The same at a higher clean SNR and for 8PSK / QAM-16: the clean half must still be found
/// (a constellation that is plainly good everywhere in the clean half). The 256-symbol blocks
/// of the clean half spread 5…10 dB; a 3 dB window around the best block split the clean
/// half (fixed: the level is the median of the best part, short dips are bridged).
#[test]
fn best_is_the_clean_half_over_seeds_high_snr() {
    halves_sweep(&[
        (
            sa_gen::Constellation::Bpsk,
            ConstellationKind::Psk,
            2,
            35.0,
            10.0,
        ),
        (
            sa_gen::Constellation::Psk8,
            ConstellationKind::Psk,
            8,
            30.0,
            10.0,
        ),
        (
            sa_gen::Constellation::Qam16,
            ConstellationKind::Qam16,
            4,
            32.0,
            12.0,
        ),
    ]);
}

fn halves_sweep(cases: &[Case]) {
    let len = 160_000;
    let half = len / 2;
    let mut fails = Vec::new();
    for &(g, kind, n_ary, clean_db, noisy_db) in cases {
        let mut bad = 0;
        let mut worst = 0usize;
        let seeds = 12u64;
        for seed in 0..seeds {
            let x = shaped(g, len, FC, false, 500 + seed);
            let s = Signal::new(
                splice_noise(&x, clean_db, &[(half, len, noisy_db)], 600 + 7 * seed),
                SR,
                "t",
            );
            let c = run(&s, &Selection::default(), &qparams(kind, n_ary, FC + 2.0));
            let ((a, b), blk) = best_span(&c);
            let err = a.max(b.abs_diff(half));
            if err > blk {
                bad += 1;
                worst = worst.max(err);
                let sm = c.smoothed();
                let clean = inside(&c, 0, half);
                let lo = clean.iter().map(|b| b.db).fold(f64::INFINITY, f64::min);
                let hi = clean.iter().map(|b| b.db).fold(f64::NEG_INFINITY, f64::max);
                fails.push(format!(
                    "{g:?} {clean_db}/{noisy_db} dB seed {seed}: best {a}..{b} vs 0..{half} \
                     (block {blk}); clean blocks {lo:.1}…{hi:.1} dB, max smoothed {:.1}",
                    sm.iter().copied().fold(f64::MIN, f64::max)
                ));
            }
        }
        eprintln!(
            "{g:?} {clean_db}/{noisy_db} dB: {bad}/{seeds} records off by more than a block \
             (worst {worst} samples)"
        );
    }
    assert!(fails.is_empty(), "{fails:#?}");
}

/// The curve with PLL Medium / Slow (the window's PLL setting is used for every block): on a
/// clean record (Es/N0 ≈ 30 dB) every block must read well and `Best` must cover nearly all
/// of it, as with PLL Fast. With a fixed 512-symbol lead-in the slower loops had not settled
/// when a block's statistics start (blocks read 5…25 dB, some unlocked; fixed: a longer
/// lead-in for the slower speeds with a gear shift from Fast).
#[test]
fn clean_record_reads_well_with_every_pll_speed() {
    let len = 160_000;
    let x = shaped(sa_gen::Constellation::Bpsk, len, FC, false, 505);
    let s = Signal::new(sa_gen::add_awgn(&x, 25.0, 9), SR, "t");
    let mut fails = Vec::new();
    for pll in [PllSpeed::Fast, PllSpeed::Medium, PllSpeed::Slow] {
        let mut p = qparams(ConstellationKind::Psk, 2, FC);
        p.demod.pll = pll;
        let c = run(&s, &Selection::default(), &p);
        check_shape(&c, "pll");
        let low = c.blocks.iter().filter(|b| b.db < 20.0).count();
        let unlocked = c.blocks.iter().filter(|b| !b.carrier_locked).count();
        let best = c.best_run(3.0).and_then(|(a, b)| c.span(a, b));
        let cover = best.map_or(0.0, |(a, b)| (b - a) as f64 / len as f64);
        let min = c.blocks.iter().map(|b| b.db).fold(f64::INFINITY, f64::min);
        eprintln!(
            "PLL {pll:?}: {low}/{} blocks below 20 dB (min {min:.1}), {unlocked} unlocked, \
             Best covers {:.0} %",
            c.blocks.len(),
            100.0 * cover
        );
        if low > 0 || unlocked > 0 || cover < 0.9 {
            fails.push(format!(
                "PLL {pll:?}: {low}/{} blocks below 20 dB (min {min:.1}), {unlocked} unlocked, \
                 Best {best:?} covers {:.0} %",
                c.blocks.len(),
                100.0 * cover
            ));
        }
    }
    assert!(fails.is_empty(), "{fails:#?}");
}

/// Follow-up sweep (P-44 fix): `Best` over seeds on BPSK / 8PSK / QAM-16 with PLL Fast,
/// Medium and Slow, a noisy stretch at [55 %, 80 %): Best must be [0, 55 %) within one block
/// (also measured to the block-aligned boundary).
#[test]
fn best_sweep_noisy_stretch_every_pll() {
    best_sweep(false);
}

/// The same with a silent stretch at [30 %, 45 %): Best must be [45 %, 100 %) within one
/// block. The first 2…7 blocks after the gap read low (down to the floor with PLL Slow) when
/// their lead-in lay in the silence — the loops shifted gear to the slow speed before the
/// signal was there — so Best started up to 1.8 s late (fixed: the lead-in starts after the
/// silence and the gear shift lasts a whole lead-in).
#[test]
fn best_sweep_silent_stretch_every_pll() {
    best_sweep(true);
}

fn best_sweep(silent_layout: bool) {
    let len = 160_000;
    let t0 = std::time::Instant::now();
    let cases = [
        (
            sa_gen::Constellation::Bpsk,
            ConstellationKind::Psk,
            2,
            25.0,
            3.0,
        ),
        (
            sa_gen::Constellation::Psk8,
            ConstellationKind::Psk,
            8,
            30.0,
            10.0,
        ),
        (
            sa_gen::Constellation::Qam16,
            ConstellationKind::Qam16,
            4,
            32.0,
            12.0,
        ),
    ];
    let mut fails = Vec::new();
    let mut runs = 0;
    for (ci, &(g, kind, n_ary, clean_db, noisy_db)) in cases.iter().enumerate() {
        for pll in [PllSpeed::Fast, PllSpeed::Medium, PllSpeed::Slow] {
            for seed in 0..3u64 {
                for silent in [silent_layout] {
                    let sd = 900 + 10 * ci as u64 + seed;
                    let x = shaped(g, len, FC, false, sd);
                    let (s, want) = if silent {
                        let (a, b) = (len * 30 / 100, len * 45 / 100);
                        let mut v = sa_gen::add_awgn(&x, clean_db, sd + 1)
                            .as_real()
                            .unwrap()
                            .to_vec();
                        for z in &mut v[a..b] {
                            *z = 0.0;
                        }
                        (Signal::new(v.into(), SR, "s"), (b, len))
                    } else {
                        let (a, b) = (len * 55 / 100, len * 80 / 100);
                        let y = splice_noise(&x, clean_db, &[(a, b, noisy_db)], sd + 2);
                        (Signal::new(y, SR, "n"), (0, a))
                    };
                    let mut p = qparams(kind, n_ary, FC + 2.0);
                    p.demod.pll = pll;
                    let c = run(&s, &Selection::default(), &p);
                    runs += 1;
                    let blk = c.blocks.iter().map(|b| b.end - b.start).max().unwrap();
                    // Block-aligned ideal ends: the clean blocks only.
                    let ia = c
                        .blocks
                        .iter()
                        .filter(|q| q.start >= want.0)
                        .map(|q| q.start)
                        .min()
                        .unwrap();
                    let ib = c
                        .blocks
                        .iter()
                        .filter(|q| q.end <= want.1)
                        .map(|q| q.end)
                        .max()
                        .unwrap();
                    let near = |v: usize, exact: usize, aligned: usize| {
                        v.abs_diff(exact) <= blk || v.abs_diff(aligned) <= blk
                    };
                    let what = format!(
                        "{g:?} {pll:?} seed {seed} {}",
                        if silent { "silence" } else { "noise" }
                    );
                    match c.best_run(3.0).and_then(|(a, b)| c.span(a, b)) {
                        Some((a, b)) if near(a, want.0, ia) && near(b, want.1, ib) => {}
                        other => {
                            let clean = inside(&c, want.0, want.1);
                            let lo = clean.iter().map(|b| b.db).fold(f64::INFINITY, f64::min);
                            let low: Vec<String> = c
                                .blocks
                                .iter()
                                .enumerate()
                                .filter(|(_, q)| {
                                    q.start >= want.0 && q.end <= want.1 && q.db < lo + 3.0
                                })
                                .map(|(i, q)| format!("#{i} {:.1}", q.db))
                                .collect();
                            fails.push(format!(
                                "{what}: best {other:?} vs {want:?} (block {blk}); clean min {lo:.1} dB, \
                                 level {:?}, weakest clean blocks {low:?}",
                                c.good_level(3.0)
                            ));
                        }
                    }
                }
            }
        }
    }
    eprintln!(
        "best sweep: {runs} curves in {:.1} s, {} off by more than a block",
        t0.elapsed().as_secs_f64(),
        fails.len()
    );
    assert!(fails.is_empty(), "{fails:#?}");
}
