//! P-35 stage 2, P-57…P-60: probe-aided training of the equalizer on sa-gen signals with a
//! known probe structure through a known multipath channel.

use std::f64::consts::TAU;

use super::probe::*;
use super::*;

const SR: f64 = 8000.0;
const BR: f64 = 2400.0;
const FC: f64 = 1800.0;

/// xorshift (deterministic).
fn rng(seed: u64) -> impl FnMut() -> u64 {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    }
}

/// STANAG 4285 frames (sync, scrambled random data, the three probes), phase indices.
fn s4285_frames(n: usize, seed: u64) -> Vec<u32> {
    let known = s4285_known();
    let mut data = rng(seed);
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let mut f: Vec<u32> = (0..S4285_FRAME).map(|_| (data() % 8) as u32).collect();
        for &(k, v) in &known {
            f[k] = u32::from(v);
        }
        out.extend(f);
    }
    out.truncate(n);
    out
}

/// The multipath channel `[1, 0.5∠1.2, 0.3∠−2.5]` (symbol-spaced).
fn channel() -> Vec<(f64, (f64, f64))> {
    vec![
        (0.0, (1.0, 0.0)),
        (1.0, (0.5 * 1.2f64.cos(), 0.5 * 1.2f64.sin())),
        (2.0, (0.3 * (-2.5f64).cos(), 0.3 * (-2.5f64).sin())),
    ]
}

/// A real 8 kHz record of `points` (RRC 0.35, 2400 Bd at 1800 Hz) through the channel,
/// rotated by `rot` rad, at `snr` dB.
fn record(points: &[(f64, f64)], rot: f64, snr: f64, multipath: bool) -> Signal {
    let p = sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Psk8,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: FC,
        baud: BR,
        len: (points.len() as f64 * SR / BR) as usize,
        amp: 0.3,
        complex: false,
        seed: 3,
    };
    let n = sa_gen::shaped_symbol_count(&p);
    let (c, s) = (rot.cos(), rot.sin());
    let syms: Vec<(f64, f64)> = (0..n)
        .map(|k| {
            let (x, y) = points[k % points.len()];
            (x * c - y * s, x * s + y * c)
        })
        .collect();
    let x = sa_gen::shaped_with(
        &p,
        &sa_gen::ShapedExtra {
            symbols: Some(syms),
            channel: if multipath { channel() } else { Vec::new() },
            ..sa_gen::ShapedExtra::default()
        },
    );
    Signal::new(sa_gen::add_awgn(&x, snr, 7), SR, "probe")
}

fn psk8(idx: &[u32]) -> Vec<(f64, f64)> {
    idx.iter()
        .map(|&i| sa_gen::Constellation::Psk8.point(i))
        .collect()
}

fn params(training: EqTraining) -> DemodParams {
    DemodParams {
        carrier: FC,
        br: BR,
        n_ary: 8,
        kind: ConstellationKind::Psk,
        pll: PllSpeed::Medium,
        eq: EqParams {
            enabled: true,
            taps: 11,
            training,
            ..EqParams::default()
        },
        ..DemodParams::default()
    }
}

fn demod(s: &Signal, p: &DemodParams) -> DemodResult {
    demodulate(s, &Selection::default(), p, &sa_dsp::no_progress).unwrap()
}

/// Decision-directed MER of the stored symbols per block of `b`, dB.
fn block_mer(r: &DemodResult, b: usize) -> Vec<f64> {
    r.symbols
        .chunks(b)
        .filter(|c| c.len() == b)
        .map(|c| {
            let (mut e, mut a) = (0.0f64, 0.0f64);
            for s in c {
                let p = r.constellation.point(u32::from(s.index));
                e += f64::from((s.z - p).norm_sqr());
                a += f64::from(p.norm_sqr());
            }
            10.0 * (a / e).log10()
        })
        .collect()
}

/// First block (of 256) from which the block MER stays within 1 dB of `target`.
fn settled(m: &[f64], target: f64) -> usize {
    let mut k = m.len();
    while k > 0 && m[k - 1] >= target - 1.0 {
        k -= 1;
    }
    k
}

/// A QAM-32 modem: frames of 256 random data symbols and a repeated 112-symbol BPSK probe
/// (±(3 + 3j)/√34, a sequence the receiver does not know); `(points, probe signs)`.
fn qam32_frames(frames: usize, seed: u64) -> (Vec<(f64, f64)>, Vec<f64>) {
    let mut r = rng(seed);
    let signs: Vec<f64> = (0..112)
        .map(|_| if r().is_multiple_of(2) { 1.0 } else { -1.0 })
        .collect();
    let a = 3.0 / 34f64.sqrt();
    let mut out = Vec::new();
    for _ in 0..frames {
        out.extend((0..256).map(|_| sa_gen::Constellation::Qam32.point((r() % 32) as u32)));
        out.extend(signs.iter().map(|&s| (s * a, s * a)));
    }
    (out, signs)
}

fn qam32_params(training: EqTraining) -> DemodParams {
    DemodParams {
        kind: ConstellationKind::Qam32,
        ..params(training)
    }
}

/// Mean of the block MERs `m[a..b]`, dB.
fn mean(m: &[f64], a: usize, b: usize) -> f64 {
    m[a..b].iter().sum::<f64>() / (b - a) as f64
}

/// P-57 / P-58 acceptance: a STANAG-4285-like 8-PSK (60 frames) through
/// `[1, 0.5∠1.2, 0.3∠−2.5]` at 15, 20 and 25 dB. The probe is found in every whole frame and
/// trained on; the equalizer settles within 4…8 blocks of 256 symbols (blind: 16…27; CMA →
/// LMS after 2000…3000 symbols), is more than 1.5 dB better than blind over symbols
/// 1024…4096 (measured 2.0…5.3 dB) and not worse at the end.
#[test]
fn s4285_probe_training_beats_blind() {
    let idx = s4285_frames(60 * 256, 11);
    for snr in [15.0, 20.0, 25.0] {
        let s = record(&psk8(&idx), 0.0, snr, true);
        let blind = demod(&s, &params(EqTraining::None));
        let tr = demod(&s, &params(EqTraining::S4285));
        let (eb, et) = (blind.eq.as_ref().unwrap(), tr.eq.as_ref().unwrap());
        assert!(eb.probe.is_none());
        let pr = et.probe.as_ref().unwrap();
        let (mb, mt) = (block_mer(&blind, 256), block_mer(&tr, 256));
        let fin = mean(&mt, mt.len() - 10, mt.len());
        let (sb, st) = (settled(&mb, fin), settled(&mt, fin));
        let (early_b, early_t) = (mean(&mb, 4, 16), mean(&mt, 4, 16));
        eprintln!(
            "S4285 {snr} dB: blind MER {:.2} dB (LMS from {:?}, settled at block {sb}, \
             symbols 1024…4096 {early_b:.2} dB) | probe {:.2} dB (LMS from {:?}, settled at \
             block {st}, 1024…4096 {early_t:.2} dB), {} hits, MER on the probe {:.2} dB",
            eb.mer_after_db, eb.lms_from, et.mer_after_db, et.lms_from, pr.hits, pr.mer_db
        );
        // 59 whole frames (the record starts one symbol into frame 0): all but the last
        // (cut by the end of the record) found, every one trained on, none conjugate.
        assert!(pr.hits >= 56 && pr.trained == pr.hits, "{snr}: {pr:?}");
        assert!(pr.hit_list.iter().all(|h| !h.conj && h.rho > 0.8));
        // Frames apart, at one rotation once trained (the carrier loop may still slip
        // during the first frame, before the equalizer).
        let w = pr.hit_list.windows(2);
        assert!(
            w.clone().all(|h| h[1].symbol - h[0].symbol == S4285_FRAME),
            "{pr:?}"
        );
        let rot = pr.hit_list[1].rotation_deg;
        assert!(
            pr.hit_list[1..].iter().all(|h| h.rotation_deg == rot),
            "{pr:?}"
        );
        assert!(pr.hit_list[0].symbol < S4285_FRAME + 8);
        assert!(early_t > early_b + 1.5, "{snr}: {early_t} vs {early_b}");
        assert!(st <= 8 && sb >= 12, "{snr}: settled {st} vs {sb}");
        assert!(et.lms_from.unwrap() < 1000 && eb.lms_from.unwrap() > 2000);
        assert!(et.mer_after_db > eb.mer_after_db - 0.2, "{snr}");
        // The MER on the probe agrees with the run's.
        assert!((pr.mer_db - et.mer_after_db).abs() < 1.0, "{snr}: {pr:?}");
        assert_eq!(et.resets, 0);
    }
}

/// P-58: the probe is found at every 45° rotation of the signal, and the reported rotation
/// is the decisions' (the carrier loop's lock state): the decided known symbols are the
/// probe's turned by it.
#[test]
fn probe_found_at_every_rotation() {
    let idx = s4285_frames(24 * 256, 21);
    let known = s4285_known();
    for k in 0..8 {
        let s = record(&psk8(&idx), TAU * f64::from(k) / 8.0, 20.0, true);
        let r = demod(&s, &params(EqTraining::S4285));
        let e = r.eq.as_ref().unwrap();
        let pr = e.probe.as_ref().unwrap();
        assert!(pr.hits >= 21 && pr.trained == pr.hits, "{k}: {pr:?}");
        // The PLL may still slip during the first two frames (a hit then trains at the
        // rotation of that moment, or only the chunks of one rotation); from the third on,
        // every hit has one rotation and all 128 symbols agree.
        let rot = pr.hit_list[pr.hit_list.len() / 2].rotation_deg;
        assert!(
            pr.hit_list[2..]
                .iter()
                .all(|h| h.rotation_deg == rot && h.trained_symbols == 128),
            "{k}: {pr:?}"
        );
        // Tester (review minor): the first two hits, during the PLL's pull-in, still train
        // on at least half the probe (the chunks of one rotation), never on a sliver.
        assert!(
            pr.hit_list[..2]
                .iter()
                .all(|h| h.trained && h.trained_symbols >= 64),
            "{k}: {:?}",
            &pr.hit_list[..2]
        );
        let turn = (rot / 45.0).round() as u32;
        let h = pr.hit_list[pr.hit_list.len() / 2].symbol;
        let agree = known
            .iter()
            .filter(|&&(i, v)| u32::from(r.symbols[h + i].index) == (u32::from(v) + turn) % 8)
            .count();
        assert!(agree >= 125, "{k}: {agree} of 128 at {rot}°");
        assert!(e.mer_after_db > 15.5, "{k}: {}", e.mer_after_db);
    }
}

/// A record with its spectrum inverted (the conjugate symbols) is found by the conjugate
/// sequence and trained as well.
#[test]
fn inverted_spectrum_is_found() {
    let idx = s4285_frames(24 * 256, 31);
    let pts: Vec<(f64, f64)> = psk8(&idx).iter().map(|&(x, y)| (x, -y)).collect();
    let s = record(&pts, 0.0, 20.0, true);
    let r = demod(&s, &params(EqTraining::S4285));
    let pr = r.eq.as_ref().unwrap().probe.clone().unwrap();
    assert!(
        pr.hits >= 21 && pr.hit_list.iter().all(|h| h.conj),
        "{pr:?}"
    );
    assert!(r.eq.as_ref().unwrap().mer_after_db > 15.5);
}

/// P-60: no probe in the record (random 8-PSK through the channel, and clean): no hit, a
/// warning, and the result is exactly the blind one.
#[test]
fn no_probe_falls_back_to_blind() {
    let mut r = rng(99);
    let idx: Vec<u32> = (0..40 * 256).map(|_| (r() % 8) as u32).collect();
    for mp in [true, false] {
        let s = record(&psk8(&idx), 0.0, 20.0, mp);
        let blind = demod(&s, &params(EqTraining::None));
        let tr = demod(&s, &params(EqTraining::S4285));
        let pr = tr.eq.as_ref().unwrap().probe.clone().unwrap();
        assert_eq!((pr.hits, pr.trained), (0, 0), "{pr:?}");
        assert!(!pr.found() && pr.mer_db.is_nan());
        assert!(
            tr.warnings
                .iter()
                .any(|w| w == "Probe STANAG 4285 not found: blind equalizer (CMA → LMS)"),
            "{:?}",
            tr.warnings
        );
        assert!(blind.warnings.iter().all(|w| !w.contains("Probe")));
        assert_eq!(blind.symbols, tr.symbols);
        assert_eq!(
            blind.eq.as_ref().unwrap().taps,
            tr.eq.as_ref().unwrap().taps
        );
    }
}

/// The STANAG 4285 training needs PSK-8: with QPSK it is off with a warning and the
/// equalizer runs blind.
#[test]
fn s4285_needs_psk8() {
    let idx = s4285_frames(8 * 256, 3);
    let s = record(&psk8(&idx), 0.0, 25.0, false);
    let p = DemodParams {
        n_ary: 4,
        ..params(EqTraining::S4285)
    };
    let r = demod(&s, &p);
    assert!(r.eq.as_ref().unwrap().probe.is_none());
    assert!(
        r.warnings.iter().any(|w| w.starts_with("Training off:")),
        "{:?}",
        r.warnings
    );
}

/// P-59: a QAM-32 modem with an unpublished 112-symbol BPSK probe through the channel at
/// 25 dB. The probe is learned from one occurrence of a blind result (the app's From
/// selection…) and the run trained on it is found in the frames, switches to LMS at the
/// first frame and gains over blind until blind converges (≈ 6500 symbols).
#[test]
fn learned_probe_from_a_selection() {
    let (pts, signs) = qam32_frames(40, 5);
    let s = record(&pts, 0.0, 25.0, true);
    let blind = demod(&s, &qam32_params(EqTraining::None));
    // An occurrence in the converged last third: the peak of the soft correlation.
    let n = blind.symbols.len();
    let z: Vec<C64> = blind
        .symbols
        .iter()
        .map(|s| C64::new(f64::from(s.z.re), f64::from(s.z.im)))
        .collect();
    let k0 = (2 * n / 3..n - 112)
        .max_by(|&a, &b| {
            let c = |k: usize| (0..112).map(|i| z[k + i] * signs[i]).sum::<C64>().norm();
            c(a).total_cmp(&c(b))
        })
        .unwrap();
    let sr = s.info.sample_rate;
    let sel = (blind.sample_of(k0 + 2, sr), blind.sample_of(k0 + 110, sr));
    let l = ProbeSymbols::learn(&blind, sel, sr).unwrap();
    assert!((106..=110).contains(&l.probe.known()), "{l:?}");
    assert!(!l.noisy && l.mer_db > 17.0, "{l:?}");
    // The learned symbols are the probe up to the decisions' rotation (a decision error or
    // two at this MER).
    let first = l.first - k0;
    let ps = l.probe.symbols();
    let i0 = (0..ps.len()).find(|&i| ps.get(i).is_some()).unwrap();
    let p0 = ps.get(i0).unwrap();
    let wrong = (0..ps.len())
        .filter(|&i| {
            let Some(v) = ps.get(i) else { return false };
            let v = v * p0.conj();
            let want = signs[first + i] * signs[first + i0] * f64::from(p0.norm_sqr());
            (f64::from(v.re) - want).abs() > 1e-3 || v.im.abs() > 1e-3
        })
        .count();
    assert!(wrong <= 2, "{wrong} wrong");
    let tr = demod(&s, &qam32_params(EqTraining::Probe(l.probe)));
    let (eb, et) = (blind.eq.as_ref().unwrap(), tr.eq.as_ref().unwrap());
    let pr = et.probe.as_ref().unwrap();
    let (mb, mt) = (block_mer(&blind, 256), block_mer(&tr, 256));
    eprintln!(
        "QAM-32 learned: blind {:.2} dB (LMS from {:?}), symbols 1024…6144 {:.2} dB | probe \
         {:.2} dB (LMS from {:?}), 1024…6144 {:.2} dB, {} hits, MER on the probe {:.2} dB",
        eb.mer_after_db,
        eb.lms_from,
        mean(&mb, 4, 24),
        et.mer_after_db,
        et.lms_from,
        mean(&mt, 4, 24),
        pr.hits,
        pr.mer_db
    );
    assert!(pr.hits >= 38 && pr.trained == pr.hits, "{pr:?}");
    assert!(et.lms_from.unwrap() < 1000, "{:?}", et.lms_from);
    assert!(mean(&mt, 4, 24) > mean(&mb, 4, 24) + 2.0);
    assert!(et.mer_after_db > eb.mer_after_db - 0.3);
    // A selection with 40 data symbols before the probe: the data do not repeat and are
    // dropped (unknown), the probe part is kept and trains as well.
    let sel = (blind.sample_of(k0 - 38, sr), blind.sample_of(k0 + 110, sr));
    let l = ProbeSymbols::learn(&blind, sel, sr).unwrap();
    assert!(l.repeats >= 8 && l.dropped >= 36, "{l:?}");
    assert!((104..=110).contains(&l.probe.known()), "{l:?}");
    let tr = demod(&s, &qam32_params(EqTraining::Probe(l.probe)));
    let pr = tr.eq.as_ref().unwrap().probe.clone().unwrap();
    assert!(pr.hits >= 38 && pr.trained == pr.hits, "{pr:?}");
    assert!(mean(&block_mer(&tr, 256), 4, 24) > mean(&mb, 4, 24) + 2.0);
}

/// `learn` refuses an empty or too long selection.
#[test]
fn learn_limits() {
    let idx = s4285_frames(8 * 256, 3);
    let s = record(&psk8(&idx), 0.0, 25.0, false);
    let r = demod(&s, &params(EqTraining::None));
    let sr = s.info.sample_rate;
    assert!(ProbeSymbols::learn(&r, (0, 0), sr).is_err());
    let e = ProbeSymbols::learn(&r, (0, s.info.len), sr).unwrap_err();
    assert!(e.contains("at most 256"), "{e}");
    let e = ProbeSymbols::learn(&r, (r.sample_of(100, sr), r.sample_of(110, sr)), sr).unwrap_err();
    assert!(e.contains("at least 32"), "{e}");
}

// ---- Tester: the probe search and training fed directly (P-58 edges) ----

/// A unit point of an `m`-PSK at a random phase index.
fn unit(r: &mut impl FnMut() -> u64, m: u64) -> C64 {
    C64::from_polar(1.0, TAU * (r() % m) as f64 / m as f64)
}

/// A learned probe of the points `pts` (all known).
fn learned(pts: &[C64]) -> EqTraining {
    let syms: Vec<Option<Complex32>> = pts
        .iter()
        .map(|v| Some(Complex32::new(v.re as f32, v.im as f32)))
        .collect();
    EqTraining::Probe(ProbeSymbols::new(&syms).unwrap().intern())
}

/// The trainer's report on the derotated outputs `z` (derotation 1, the equalizer's delay
/// line empty), output `n` trainable when `ok(n)`.
fn trainer_report(
    t: EqTraining,
    c: &Constellation,
    z: &[C64],
    ok: &dyn Fn(usize) -> bool,
) -> ProbeReport {
    let p = t.probe(c).unwrap();
    let mut eq = Equalizer::new(3, 0.02, c);
    let mut tr = ProbeTrainer::new(p, c, 0.02);
    for (n, &v) in z.iter().enumerate() {
        tr.push(&mut eq, v, C64::new(1.0, 0.0), ok(n), n);
    }
    tr.report()
}

/// One STANAG 4285 span (224 symbols): random 8-PSK data with the 128 known symbols.
fn s4285_span(r: &mut impl FnMut() -> u64) -> Vec<C64> {
    let mut f: Vec<C64> = (0..S4285_SPAN).map(|_| unit(r, 8)).collect();
    for (k, v) in s4285_known() {
        f[k] = C64::from_polar(1.0, TAU * f64::from(v) / 8.0);
    }
    f
}

/// P-57 / P-58: an output that may not be trained on (an outlier or a fade in the
/// equalizer's delay line, its warm-up) inside the probe's span: that occurrence is neither
/// found nor trained on; the same output just before or after the span changes nothing.
#[test]
fn untrainable_output_inside_the_probe_is_skipped() {
    let c = Constellation::new(ConstellationKind::Psk, 8);
    let mut r = rng(41);
    let mut z: Vec<C64> = (0..300).map(|_| unit(&mut r, 8)).collect();
    z.extend(s4285_span(&mut r));
    z.extend((0..300).map(|_| unit(&mut r, 8)));
    let at = 300;
    for (bad, want) in [
        (None, 1),
        (Some(at - 1), 1),
        (Some(at + S4285_SPAN), 1),
        (Some(at), 0),
        (Some(at + 50), 0),
        (Some(at + 150), 0),
        (Some(at + S4285_SPAN - 1), 0),
    ] {
        let rep = trainer_report(EqTraining::S4285, &c, &z, &|n| Some(n) != bad);
        assert_eq!(rep.hits, want, "outlier at {bad:?}: {rep:?}");
        assert_eq!(rep.trained, want, "outlier at {bad:?}: {rep:?}");
        if want == 1 {
            assert_eq!(rep.hit_list[0].symbol, at, "{rep:?}");
            assert_eq!(rep.hit_list[0].trained_symbols, 128, "{rep:?}");
        }
    }
}

/// P-58 at the edges of the run: a probe cut by the start (its last 124 symbols) or by the
/// end (its first 150) is never a hit (no partial-window correlation, no side peak of the
/// repeated sync); the whole one between them is found once, at its first symbol.
#[test]
fn probe_cut_by_the_run_edges_is_no_hit() {
    let c = Constellation::new(ConstellationKind::Psk, 8);
    let mut r = rng(43);
    let head = s4285_span(&mut r);
    let mut z: Vec<C64> = head[100..].to_vec();
    z.extend((0..400).map(|_| unit(&mut r, 8)));
    let at = z.len();
    z.extend(s4285_span(&mut r));
    z.extend((0..300).map(|_| unit(&mut r, 8)));
    z.extend(s4285_span(&mut r)[..150].iter().copied());
    let rep = trainer_report(EqTraining::S4285, &c, &z, &|_| true);
    assert_eq!(rep.hits, 1, "{rep:?}");
    assert_eq!(rep.hit_list[0].symbol, at, "{rep:?}");
    // Only the cut ones: nothing.
    let mut z = head[100..].to_vec();
    z.extend((0..400).map(|_| unit(&mut r, 8)));
    z.extend(s4285_span(&mut r)[..150].iter().copied());
    assert_eq!(trainer_report(EqTraining::S4285, &c, &z, &|_| true).hits, 0);
}

/// P-58: hits are at least half a span apart, so a learned probe sent back to back (a
/// periodic preamble) is found at every repetition, each trained on in full.
#[test]
fn back_to_back_probes_are_all_found() {
    let c = Constellation::new(ConstellationKind::Psk, 8);
    let mut r = rng(47);
    let pts: Vec<C64> = (0..64).map(|_| unit(&mut r, 8)).collect();
    let mut z: Vec<C64> = (0..200).map(|_| unit(&mut r, 8)).collect();
    for _ in 0..6 {
        z.extend(pts.iter().copied());
    }
    z.extend((0..200).map(|_| unit(&mut r, 8)));
    let rep = trainer_report(learned(&pts), &c, &z, &|_| true);
    let at: Vec<usize> = rep.hit_list.iter().map(|h| h.symbol).collect();
    assert_eq!(
        at,
        (0..6).map(|i| 200 + 64 * i).collect::<Vec<_>>(),
        "{rep:?}"
    );
    assert!(
        rep.hit_list
            .iter()
            .all(|h| h.trained && h.trained_symbols == 64 && h.rotation_deg == 0.0),
        "{rep:?}"
    );
}

/// P-58 with QPSK and BPSK learned probes: the rotation is resolved to the constellation's
/// symmetry (90°, resp. 180°) and the whole probe is trained at it.
#[test]
fn qpsk_and_bpsk_probe_rotations() {
    for (m, n, turns) in [(4u64, 48usize, [1u32, 2, 3]), (2, 64, [1, 1, 1])] {
        let c = Constellation::new(ConstellationKind::Psk, m as u32);
        let mut r = rng(53 + m);
        let pts: Vec<C64> = (0..n).map(|_| unit(&mut r, m)).collect();
        for t in turns {
            let q = TAU * f64::from(t) / m as f64;
            let mut z: Vec<C64> = (0..300).map(|_| unit(&mut r, m)).collect();
            z.extend(pts.iter().map(|v| v * C64::from_polar(1.0, q)));
            z.extend((0..300).map(|_| unit(&mut r, m)));
            let rep = trainer_report(learned(&pts), &c, &z, &|_| true);
            assert_eq!(rep.hits, 1, "{m}-PSK at {t}: {rep:?}");
            let h = rep.hit_list[0];
            assert_eq!(h.symbol, 300, "{rep:?}");
            assert!((h.rotation_deg - q.to_degrees()).abs() < 1e-9, "{rep:?}");
            assert_eq!(h.trained_symbols, n, "{rep:?}");
        }
    }
}

/// P-58: a learned BPSK probe on random BPSK data (10⁶ positions, 64-, 128- and 224-symbol
/// probes): no hit. The threshold is the real-data (χ²_k) one: with the circular Gamma(k)
/// bound a 128-symbol probe sat at the 0.5 floor and gave a false hit at ρ = 0.5 in 5·10⁶
/// BPSK positions; now 0.64 (64 symbols 0.85, 224 0.52).
#[test]
fn bpsk_probe_on_random_bpsk_data_gives_no_hit() {
    let c = Constellation::new(ConstellationKind::Psk, 2);
    let mut r = rng(59);
    let data: Vec<C64> = (0..1_000_000).map(|_| unit(&mut r, 2)).collect();
    for n in [64usize, 128, 224] {
        let pts: Vec<C64> = (0..n).map(|_| unit(&mut r, 2)).collect();
        let t = learned(&pts);
        let rep = trainer_report(t, &c, &data, &|_| true);
        assert!(rep.threshold > PROBE_THRESHOLD, "{n}: {}", rep.threshold);
        eprintln!(
            "BPSK probe of {n} on 10⁶ BPSK symbols: threshold {:.3}, {} hits, ρ {:?}",
            rep.threshold,
            rep.hits,
            rep.hit_list.iter().map(|h| h.rho).collect::<Vec<_>>()
        );
        assert_eq!(rep.hits, 0, "{n}: {rep:?}");
    }
}

/// P-59: a selection of a whole STANAG 4285 frame (224 symbols: the span, or 256: the
/// frame), about half of it data, is found again by its sync and probes; the data are
/// dropped, the 128 known symbols kept, and the learned probe is found in the other frames.
#[test]
fn learn_a_whole_s4285_frame() {
    let idx = s4285_frames(48 * 256, 7);
    let s = record(&psk8(&idx), 0.0, 22.0, true);
    let r = demod(&s, &params(EqTraining::S4285));
    let pr = r.eq.as_ref().unwrap().probe.clone().unwrap();
    let h = pr.hit_list[pr.hit_list.len() - 8].symbol;
    let sr = s.info.sample_rate;
    for len in [224, 256] {
        let sel = (r.sample_of(h, sr), r.sample_of(h + len, sr));
        let l = ProbeSymbols::learn(&r, sel, sr).unwrap();
        assert!(l.repeats >= 40, "{len}: {l:?}");
        assert!((124..=132).contains(&l.probe.known()), "{len}: {l:?}");
        assert_eq!(l.dropped, len - l.probe.known(), "{len}: {l:?}");
        let tr = demod(&s, &params(EqTraining::Probe(l.probe)));
        let p = tr.eq.as_ref().unwrap().probe.clone().unwrap();
        assert!(p.hits >= 44 && p.trained == p.hits, "{len}: {p:?}");
    }
}
