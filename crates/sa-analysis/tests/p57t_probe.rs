//! Tester: the equalizer's training on a known probe (P-35 stage 2, P-57…P-60) end to end on
//! sa-gen records — bursts with gaps, an impulse inside a probe, NonStop / continuous
//! passes, probes cut by the record's edges, learned QPSK and BPSK probes, learning from a
//! selection without repeats and at the edges, two learned probes in one process, and the
//! built-in STANAG 4285 probe against the same symbols given as a probe file.

mod p57t_common;
use p57t_common::*;
use sa_analysis::phaseplane::probe::{S4285_FRAME, S4285_SPAN, s4285_known};
use sa_analysis::phaseplane::{
    ConstellationKind, DemodParams, DemodResult, EqTraining, ProbeReport, ProbeSymbols,
};
use sa_core::{Complex32, Samples, Signal};

fn report(r: &DemodResult) -> ProbeReport {
    r.eq.as_ref().unwrap().probe.clone().unwrap()
}

/// Offset of stored symbol `k` from the nearest frame start of a burst whose sent symbol
/// 0 is `t0` (in sent symbols, −128…128).
fn frame_offset(r: &DemodResult, k: usize, t0: f64) -> f64 {
    let x = (sent_at(r, k) - t0).rem_euclid(S4285_FRAME as f64);
    if x > 128.0 { x - 256.0 } else { x }
}

/// P-57 / P-46 / P-60: three STANAG 4285 bursts of 12 frames through the channel at 20 dB,
/// separated by noise only — a gap of 1500 symbols (a fade: the taps are held) and one of
/// 12 000 (longer than the 8192-symbol fade limit). In every burst the probe is found
/// again in at least 10 of its 12 frames, every hit lies on a frame start of its burst and
/// is trained on, nothing is found in the gaps, and each burst ends equalized.
#[test]
fn bursts_with_gaps_find_the_probe_again() {
    const FRAMES: usize = 12;
    let gaps = [1500usize, 12_000];
    let mut v: Vec<f32> = Vec::new();
    let mut starts = Vec::new();
    for (i, seed) in [101u64, 102, 103].into_iter().enumerate() {
        starts.push(v.len() as f64 / SPS);
        v.extend(clean(&s4285_points(FRAMES, seed), true));
        if let Some(&g) = gaps.get(i) {
            v.extend(std::iter::repeat_n(0.0f32, (g as f64 * SPS) as usize));
        }
    }
    let p = power(&v);
    add_noise(&mut v, p, 20.0, 9);
    let s = Signal::new(Samples::Real(v.into()), SR, "bursts");
    let r = demod(&s, &psk8(EqTraining::S4285));
    let pr = report(&r);
    let e = r.eq.as_ref().unwrap();
    let mut total = 0;
    for (b, &t0) in starts.iter().enumerate() {
        let t1 = t0 + (FRAMES * S4285_FRAME) as f64;
        let hits: Vec<_> = pr
            .hit_list
            .iter()
            .filter(|h| (t0 - 8.0..t1).contains(&sent_at(&r, h.symbol)))
            .collect();
        // The last 1024 symbols of the burst (stored symbols).
        let k1 = (0..r.symbols.len())
            .rfind(|&k| sent_at(&r, k) < t1)
            .unwrap();
        let m = mer(&r, k1 - 1024, k1);
        eprintln!(
            "burst {b}: {} hits, first at sent {:.1} (frame offset {:.1}), MER at its end \
             {m:.2} dB",
            hits.len(),
            hits.first()
                .map_or(f64::NAN, |h| sent_at(&r, h.symbol) - t0),
            hits.first()
                .map_or(f64::NAN, |h| frame_offset(&r, h.symbol, t0))
        );
        assert!(hits.len() >= FRAMES - 2, "burst {b}: {hits:?}");
        assert!(
            hits.iter()
                .all(|h| frame_offset(&r, h.symbol, t0).abs() < 8.0 && h.trained),
            "burst {b}: {hits:?}"
        );
        // Found again within the burst's first two frames.
        assert!(
            sent_at(&r, hits[0].symbol) - t0 < 2.0 * S4285_FRAME as f64 + 8.0,
            "burst {b}: {hits:?}"
        );
        assert!(m > 15.0, "burst {b}: MER {m}");
        total += hits.len();
    }
    assert_eq!(pr.hits, total, "hits in a gap: {pr:?}");
    assert_eq!(pr.trained, pr.hits, "{pr:?}");
    assert!(r.symbols.iter().all(|x| x.z.is_finite()));
    eprintln!("resets {}, mode {:?}", e.resets, e.mode);
}

/// P-57 / P-46: an impulse (3 samples at 30, the signal's amplitude 0.3: ≈ 40 dB) inside
/// the sync of frame 12: that occurrence is neither found nor trained on (the outlier
/// guard), the other frames are, the taps are not reset and the run ends equalized; the
/// same impulse in the data after frame 16's probes costs no frame.
#[test]
fn impulse_inside_a_probe_is_not_trained() {
    let pts = s4285_points(24, 61);
    let mut v = clean(&pts, true);
    let p = power(&v);
    for sym in [12 * S4285_FRAME + 60, 16 * S4285_FRAME + 232] {
        let at = ((sym as f64 + 0.5) * SPS) as usize;
        for x in &mut v[at..at + 3] {
            *x = 30.0;
        }
    }
    add_noise(&mut v, p, 20.0, 9);
    let s = Signal::new(Samples::Real(v.into()), SR, "impulse");
    let r = demod(&s, &psk8(EqTraining::S4285));
    let pr = report(&r);
    let e = r.eq.as_ref().unwrap();
    let frame_of = |k: usize| ((sent_at(&r, k) + 8.0) / S4285_FRAME as f64).floor() as usize;
    let frames: Vec<usize> = pr.hit_list.iter().map(|h| frame_of(h.symbol)).collect();
    eprintln!(
        "impulse: frames found {frames:?}, resets {}, MER {:.2} dB",
        e.resets, e.mer_after_db
    );
    assert!(!frames.contains(&12), "{pr:?}");
    for f in [11, 13, 15, 16, 17] {
        assert!(frames.contains(&f), "frame {f}: {frames:?}");
    }
    assert!(pr.hits >= 20 && pr.trained == pr.hits, "{pr:?}");
    assert!(
        pr.hit_list
            .iter()
            .all(|h| frame_offset(&r, h.symbol, 0.0).abs() < 8.0)
    );
    assert_eq!(e.resets, 0);
    let bm: Vec<String> = block_mer(&r, 64)[11 * 4..19 * 4]
        .iter()
        .map(|m| format!("{m:.1}"))
        .collect();
    eprintln!("MER per 64 symbols over frames 11…18: {bm:?}");
    // Past the second impulse (the clamped outputs of the impulses themselves count in the
    // run's MER).
    let n = r.symbols.len();
    let m = mer(&r, n - 1024, n);
    assert!(m > 15.5, "{m}");
    assert!(r.symbols.iter().all(|x| x.z.is_finite()));
    // The frames after the impulses are equalized again.
    for f in [13usize, 17] {
        let m = mer(&r, f * S4285_FRAME, (f + 1) * S4285_FRAME);
        assert!(m > 14.0, "frame {f}: {m}");
    }
}

/// P-57 / P-60 with passes: the figures are the last pass's (hits only there). NonStop
/// (AutoReset) restarts the equalizer and its acquisition at every pass, so its last pass
/// trains as a single run does; continuous passes keep the converged taps.
#[test]
fn nonstop_and_continuous_passes() {
    let s = record(&s4285_points(12, 71), 20.0, true);
    let one = demod(&s, &psk8(EqTraining::S4285));
    let p1 = report(&one);
    for non_stop in [true, false] {
        let p = DemodParams {
            passes: 3,
            non_stop,
            ..psk8(EqTraining::S4285)
        };
        let r = demod(&s, &p);
        let pr = report(&r);
        assert_eq!(r.pass_starts.len(), 3);
        let last = r.pass_starts[2];
        let tail = r.symbols.len() - last;
        let m_last = mer(&r, last + tail / 2, r.symbols.len());
        let m_one = mer(&one, one.symbols.len() - tail / 2, one.symbols.len());
        eprintln!(
            "non_stop {non_stop}: last pass from {last}, {} hits ({} single run), first at \
             {:?}; MER of the last pass's second half {m_last:.2} dB (single {m_one:.2})",
            pr.hits,
            p1.hits,
            pr.hit_list.first().map(|h| h.symbol - last)
        );
        assert!(pr.hit_list.iter().all(|h| h.symbol >= last), "{pr:?}");
        assert_eq!(pr.trained, pr.hits);
        assert!(pr.hits <= 12 && pr.hits + 1 >= p1.hits, "{pr:?} vs {p1:?}");
        assert!(
            pr.hit_list
                .iter()
                .all(|h| (h.symbol - last + 8) % S4285_FRAME < 16),
            "{pr:?}"
        );
        assert!((m_last - m_one).abs() < 1.0, "{m_last} vs {m_one}");
        if non_stop {
            assert_eq!(pr.hits, p1.hits, "{pr:?} vs {p1:?}");
        }
    }
}

/// P-58: a record that starts 100 symbols into a frame and ends 150 symbols into the
/// 25th: the cut probes at both ends are not hits; the 23 whole frames are found (21 or
/// more), each on its frame start, all trained.
#[test]
fn probes_cut_by_the_record_edges() {
    let all = s4285_points(25, 81);
    let pts = &all[100..24 * S4285_FRAME + 150];
    let s = record(pts, 20.0, true);
    let r = demod(&s, &psk8(EqTraining::S4285));
    let pr = report(&r);
    let t0 = -100.0;
    eprintln!(
        "cut edges: {} hits, first at sent {:.1}, last at {:.1} of {}",
        pr.hits,
        sent_at(&r, pr.hit_list[0].symbol),
        sent_at(&r, pr.hit_list.last().unwrap().symbol),
        pts.len()
    );
    assert!((21..=23).contains(&pr.hits), "{pr:?}");
    assert_eq!(pr.trained, pr.hits);
    for h in &pr.hit_list {
        assert!(frame_offset(&r, h.symbol, t0).abs() < 8.0, "{pr:?}");
        // A whole span of the probe in the record.
        let t = sent_at(&r, h.symbol);
        assert!(
            t > 100.0 && t + (S4285_SPAN as f64) < pts.len() as f64 + 8.0,
            "{h:?}"
        );
    }
}

/// Learn from one occurrence of the blind result (stored symbols `k0 + 2 … k0 + 2 + len`)
/// and demodulate with it: `(blind, trained, learned)`.
fn learn_and_train(
    s: &Signal,
    p: &DemodParams,
    probe: &[(f64, f64)],
    len: usize,
) -> (
    DemodResult,
    DemodResult,
    sa_analysis::phaseplane::probe::Learned,
) {
    let blind = demod(s, p);
    let n = blind.symbols.len();
    let k0 = peak(&blind, probe, 1.0, 2 * n / 3, n - probe.len());
    let sel = (
        blind.sample_of(k0 + 2, SR),
        blind.sample_of(k0 + 2 + len, SR),
    );
    let l = ProbeSymbols::learn(&blind, sel, SR).unwrap();
    let tr = demod(
        s,
        &DemodParams {
            eq: sa_analysis::phaseplane::EqParams {
                training: EqTraining::Probe(l.probe),
                ..p.eq
            },
            ..*p
        },
    );
    (blind, tr, l)
}

/// P-59 with QPSK and BPSK modems (frames of 192 random symbols and an unpublished
/// 64-symbol probe of the same constellation, 40 frames) through the channel at 20 dB: the
/// probe learned from 60 symbols of one blind occurrence keeps them all (they repeat), is
/// found in 37 or more frames and trained on, LMS starts before symbol 1000 and earlier
/// than blind, the MER over symbols 1024…4096 is better than blind's and the final one is
/// not lower by more than 0.3 dB.
#[test]
fn learned_qpsk_and_bpsk_probes() {
    for (c, n_ary) in [
        (sa_gen::Constellation::Qpsk, 4u32),
        (sa_gen::Constellation::Bpsk, 2),
    ] {
        let (pts, probe) = framed(c, c, 192, 64, 40, 90 + u64::from(n_ary));
        let s = record(&pts, 20.0, true);
        let p = params(ConstellationKind::Psk, n_ary, EqTraining::None);
        let (blind, tr, l) = learn_and_train(&s, &p, &probe, 60);
        let (eb, et) = (blind.eq.as_ref().unwrap(), tr.eq.as_ref().unwrap());
        let pr = report(&tr);
        let (mb, mt) = (mer(&blind, 1024, 4096), mer(&tr, 1024, 4096));
        eprintln!(
            "{n_ary}-PSK learned: {} known (MER {:.2} dB, {} repeats, {} dropped); blind \
             {:.2} dB (LMS from {:?}, 1024…4096 {mb:.2}) | trained {:.2} dB (LMS from {:?}, \
             1024…4096 {mt:.2}), {} hits ({} trained), rotations {:?}",
            l.probe.known(),
            l.mer_db,
            l.repeats,
            l.dropped,
            eb.mer_after_db,
            eb.lms_from,
            et.mer_after_db,
            et.lms_from,
            pr.hits,
            pr.trained,
            pr.hit_list
                .iter()
                .map(|h| h.rotation_deg as i64)
                .collect::<std::collections::BTreeSet<_>>()
        );
        assert!(!l.noisy && l.repeats >= 20, "{l:?}");
        assert!(l.probe.known() >= 58, "{l:?}");
        assert!(pr.hits >= 37 && pr.trained == pr.hits, "{pr:?}");
        // Blind LMS starts early here (313); with the real-data threshold of a 60-symbol
        // BPSK probe (ρ > 0.88) the first hit may come only after it: never later.
        let lt = et.lms_from.unwrap();
        assert!(lt < 1000 && eb.lms_from.is_none_or(|b| lt <= b), "{lt}");
        assert!(mt > mb, "{mt} vs {mb}");
        assert!(et.mer_after_db > eb.mer_after_db - 0.3);
        // Every hit lies on a frame (256 symbols apart from the first).
        let h0 = pr.hit_list[0].symbol;
        assert!(
            pr.hit_list.iter().all(|h| (h.symbol - h0 + 4) % 256 < 8),
            "{pr:?}"
        );
    }
}

/// P-59: a selection of random data (no repeats in the result): learn keeps all its
/// symbols (`repeats` 0, none dropped: nothing to vote with), and the run trained on it
/// finds it at most once — at its own place — and ends as good as blind.
#[test]
fn learn_from_a_selection_without_repeats() {
    let mut r = rng(5);
    let pts: Vec<(f64, f64)> = (0..12_000)
        .map(|_| sa_gen::Constellation::Psk8.point((r() % 8) as u32))
        .collect();
    let s = record(&pts, 25.0, false);
    let blind = demod(&s, &psk8(EqTraining::None));
    let sel = (blind.sample_of(6000, SR), blind.sample_of(6100, SR));
    let l = ProbeSymbols::learn(&blind, sel, SR).unwrap();
    eprintln!("no repeats: {l:?}");
    assert_eq!(
        (l.repeats, l.dropped, l.probe.known()),
        (0, 0, 100),
        "{l:?}"
    );
    assert_eq!(l.first, 6000);
    assert!(!l.noisy && l.mer_db > 20.0, "{l:?}");
    let tr = demod(&s, &psk8(EqTraining::Probe(l.probe)));
    let pr = report(&tr);
    eprintln!("trained on it: {pr:?}");
    assert!(pr.hits <= 1, "{pr:?}");
    if let Some(h) = pr.hit_list.first() {
        assert!(h.symbol.abs_diff(6000) <= 2, "{h:?}");
    }
    let (eb, et) = (blind.eq.as_ref().unwrap(), tr.eq.as_ref().unwrap());
    assert!(
        (et.mer_after_db - eb.mer_after_db).abs() < 0.5,
        "{} vs {}",
        et.mer_after_db,
        eb.mer_after_db
    );
}

/// P-59: selections at the edges — reversed, past the end, at the record's start and end,
/// exactly 256 and 257 symbols, a multi-pass result (only the last pass), n-Ary 1 —
/// learn either gives a probe within the result or says why; never a panic.
#[test]
fn learn_selection_edges() {
    let s = record(&s4285_points(9, 13), 25.0, false);
    let r = demod(&s, &psk8(EqTraining::None));
    let n = r.symbols.len();
    let len = s.info.len;
    let (a, b) = (r.sample_of(1000, SR), r.sample_of(1100, SR));
    let e = ProbeSymbols::learn(&r, (b, a), SR).unwrap_err();
    assert!(e.contains("no demodulated symbol"), "{e}");
    let e = ProbeSymbols::learn(&r, (len + 10, len + 1000), SR).unwrap_err();
    assert!(e.contains("no demodulated symbol"), "{e}");
    // The first 40 symbols of the record.
    let l = ProbeSymbols::learn(&r, (0, r.sample_of(40, SR)), SR).unwrap();
    assert_eq!(l.first, 0);
    assert!(l.probe.symbols().len() <= 41, "{l:?}");
    // To the record's end.
    let l = ProbeSymbols::learn(&r, (r.sample_of(n - 60, SR), len), SR).unwrap();
    assert!(l.first + l.probe.symbols().len() <= n, "{l:?} of {n}");
    // 256 symbols (the most) and 257 (a whole frame's learning: `learn_s4285_selection_sweep`).
    let l = ProbeSymbols::learn(&r, (r.sample_of(1024, SR), r.sample_of(1280, SR)), SR).unwrap();
    assert_eq!((l.first, l.probe.symbols().len()), (1024, 256), "{l:?}");
    let e =
        ProbeSymbols::learn(&r, (r.sample_of(1024, SR), r.sample_of(1281, SR)), SR).unwrap_err();
    assert!(e.contains("at most 256"), "{e}");
    // Continuous passes: only the last one's symbols are taken.
    let r2 = demod(
        &s,
        &DemodParams {
            passes: 2,
            ..psk8(EqTraining::None)
        },
    );
    let l = ProbeSymbols::learn(&r2, (r.sample_of(1000, SR), r.sample_of(1080, SR)), SR).unwrap();
    assert!(l.first >= r2.pass_starts[1], "{l:?} {:?}", r2.pass_starts);
    // n-Ary 1 makes no decisions.
    let r1 = demod(
        &s,
        &DemodParams {
            n_ary: 1,
            ..psk8(EqTraining::None)
        },
    );
    let e = ProbeSymbols::learn(&r1, (a, b), SR).unwrap_err();
    assert!(e.contains("n-Ary 1"), "{e}");
}

/// A probe of the S4285 known symbols in `[from, to)` of the span (unknown elsewhere),
/// starting at `from`.
fn s4285_part(from: usize, to: usize) -> ProbeSymbols {
    let mut v: Vec<Option<Complex32>> = vec![None; to - from];
    for (k, x) in s4285_known() {
        if (from..to).contains(&k) {
            v[k - from] = Some(Complex32::from_polar(
                1.0,
                (std::f64::consts::TAU * f64::from(x) / 8.0) as f32,
            ));
        }
    }
    ProbeSymbols::new(&v).unwrap()
}

/// P-57 / P-59: two learned probes in one process (two documents) — the sync alone and the
/// three 16-symbol probes with the data between them unknown. Their handles differ, a JSON
/// session with both maps each back to its own symbols, and runs with A, B and A again do
/// not affect each other (A twice: the same result). A hit is the probe's first symbol: B's
/// hits lie 112 symbols after A's (the first 16-symbol probe at 112 of the frame).
#[test]
fn two_learned_probes_in_one_process() {
    let a = s4285_part(0, 80).intern();
    let b = s4285_part(112, S4285_SPAN).intern();
    assert_ne!(a, b);
    assert_eq!((a.known(), b.known()), (80, 48));
    let ts = vec![EqTraining::Probe(a), EqTraining::Probe(b)];
    let j = serde_json::to_string(&ts).unwrap();
    let back: Vec<EqTraining> = serde_json::from_str(&j).unwrap();
    assert_eq!(back, ts);
    let s = record(&s4285_points(15, 17), 20.0, true);
    let ra = demod(&s, &psk8(EqTraining::Probe(a)));
    let rb = demod(&s, &psk8(EqTraining::Probe(b)));
    let ra2 = demod(&s, &psk8(EqTraining::Probe(a)));
    assert_eq!(ra.symbols, ra2.symbols);
    assert_eq!(report(&ra), report(&ra2));
    let (pa, pb) = (report(&ra), report(&rb));
    eprintln!(
        "two probes: A {} hits (threshold {:.3}), B {} hits (threshold {:.3})",
        pa.hits, pa.threshold, pb.hits, pb.threshold
    );
    assert!(pa.hits >= 12 && pb.hits >= 12, "{pa:?} {pb:?}");
    assert_eq!((pa.known, pb.known), (80, 48));
    for h in &pa.hit_list {
        assert!(frame_offset(&ra, h.symbol, 0.0).abs() < 8.0, "{pa:?}");
    }
    for h in &pb.hit_list {
        assert!(frame_offset(&rb, h.symbol, 112.0).abs() < 8.0, "{pb:?}");
    }
}

/// P-57 / P-59: the built-in STANAG 4285 probe and the same 128 known symbols over the
/// 224-symbol span given as a probe (a file) find the same occurrences at the same places
/// and train to the same MER (the built-in one also tries the conjugate sequence).
#[test]
fn s4285_as_a_probe_file_matches_the_built_in() {
    let s = record(&s4285_points(24, 23), 20.0, true);
    let file = s4285_part(0, S4285_SPAN);
    let j = serde_json::to_string(&file).unwrap();
    let (file, scaled) = serde_json::from_str::<ProbeSymbols>(&j)
        .unwrap()
        .normalized();
    assert!(scaled.is_none());
    let rf = demod(&s, &psk8(EqTraining::Probe(file.intern())));
    let rs = demod(&s, &psk8(EqTraining::S4285));
    let (pf, ps) = (report(&rf), report(&rs));
    eprintln!(
        "file: {} hits, MER {:.3} | built-in: {} hits, MER {:.3}",
        pf.hits, pf.mer_db, ps.hits, ps.mer_db
    );
    assert_eq!(pf.known, 128);
    assert!((pf.threshold - ps.threshold).abs() < 1e-12);
    let at = |p: &ProbeReport| p.hit_list.iter().map(|h| h.symbol).collect::<Vec<_>>();
    assert_eq!(at(&pf), at(&ps));
    assert_eq!(pf.trained, ps.trained);
    assert!((pf.mer_db - ps.mer_db).abs() < 0.05);
    assert!(
        (rf.eq.as_ref().unwrap().mer_after_db - rs.eq.as_ref().unwrap().mer_after_db).abs() < 0.05
    );
}

/// A selection's learned probe against the frame structure: `(want, kept known, kept data)`
/// — the known symbols the selection holds, and the learned probe's known symbols that are
/// the modem's known ones, resp. its data. `known(p)` tells a frame position `p` known.
fn learn_score(
    l: &sa_analysis::phaseplane::probe::Learned,
    a: usize,
    len: usize,
    f0: usize,
    frame: usize,
    known: &dyn Fn(usize) -> bool,
) -> (usize, usize, usize) {
    let want = (a..a + len).filter(|&k| known((k - f0) % frame)).count();
    let ps = l.probe.symbols();
    let (mut kk, mut kd) = (0, 0);
    for i in 0..ps.len() {
        if ps.get(i).is_some() {
            if known((l.first + i - f0) % frame) {
                kk += 1;
            } else {
                kd += 1;
            }
        }
    }
    (want, kk, kd)
}

/// P-59 regression (per-chunk repeats, 627fa8d): selections of a blind STANAG 4285 result
/// at the sync, mid-sync, in the data and inside the 16-symbol probes, 80…256 symbols.
/// Where the selection's chunks repeat, the learned probe keeps the known symbols it holds
/// (at most 8 lost to decision errors, at most 1 data symbol kept) and trains in 21 or more
/// of the 23 frames; selections of mostly interleaved 16-symbol probes and data (no ≈32
/// symbol chunk repeats) may instead be not repeated at all (`repeats` 0: the yellow
/// note / CLI warning), never a half-right probe. Starts 31…50 symbols into the sync (the
/// sync matching itself 31 symbols earlier; a bug in 627fa8d) are included.
#[test]
fn learn_s4285_selection_sweep() {
    use sa_analysis::phaseplane::probe::s4285_is_probe;
    let known = |p: usize| p < 80 || (p < S4285_SPAN && s4285_is_probe(p - 80));
    let s = record(&s4285_points(24, 13), 20.0, true);
    let r = demod(&s, &psk8(EqTraining::None));
    let f0 = report(&demod(&s, &psk8(EqTraining::S4285))).hit_list[10].symbol;
    let cases: &[(usize, &[usize], bool)] = &[
        (0, &[80, 128, 224, 256], true),
        (10, &[80, 224], true),
        (20, &[128], true),
        (31, &[224], true),
        (40, &[128, 224], true),
        (50, &[80, 128], true),
        (60, &[224], true),
        (70, &[224], true),
        (96, &[200, 256], true),
        (116, &[176, 224], true),
        (140, &[160, 256], true),
        (168, &[112, 224], true),
        (190, &[112, 256], true),
        (214, &[80, 160], true),
        (240, &[80, 256], true),
        (60, &[80], false),
        (96, &[80, 128], false),
        (116, &[80, 112], false),
        (140, &[80], false),
    ];
    for &(off, lens, must) in cases {
        for &len in lens {
            let a = f0 + off;
            let l = ProbeSymbols::learn(&r, (r.sample_of(a, SR), r.sample_of(a + len, SR)), SR)
                .unwrap();
            let (want, kk, kd) = learn_score(&l, a, len, f0, S4285_FRAME, &known);
            let tr = demod(&s, &psk8(EqTraining::Probe(l.probe)));
            let pr = report(&tr);
            let what = format!(
                "off {off} len {len}: want {want}, kept {kk} known + {kd} data, {} repeats, \
                 {} hits",
                l.repeats, pr.hits
            );
            let good = l.repeats >= 10
                && kd <= 1
                && kk + 8 >= want
                && pr.hits >= 21
                && pr.trained == pr.hits;
            if must {
                assert!(good, "{what}");
            } else {
                assert!(good || (l.repeats == 0 && kk + kd == len), "{what}");
            }
        }
    }
}

/// P-59 regression (627fa8d): selections of a blind QAM-32 result (frames of 256 data
/// symbols and a 112-symbol ±(3 + 3j)/√34 probe, 40 frames, the P-57 channel at 25 dB) at
/// the probe's start, before it (40 data symbols), inside it and across its end: the probe
/// part is kept (at most 3 lost, no data kept), found in 38 or more frames, LMS before
/// symbol 1000 (blind ≈ 8600); a selection of data only is not repeated (`repeats` 0).
#[test]
fn learn_qam32_selection_sweep() {
    let (pts, _) = framed(
        sa_gen::Constellation::Qam32,
        sa_gen::Constellation::Bpsk,
        256,
        112,
        40,
        5,
    );
    let a = 3.0 / 34f64.sqrt();
    let pts: Vec<(f64, f64)> = pts
        .iter()
        .enumerate()
        .map(|(i, &(x, y))| {
            if i % 368 >= 256 {
                (x.signum() * a, x.signum() * a)
            } else {
                (x, y)
            }
        })
        .collect();
    let s = record(&pts, 25.0, true);
    let p = params(ConstellationKind::Qam32, 8, EqTraining::None);
    let r = demod(&s, &p);
    let probe = pts[256..368].to_vec();
    let f0 = peak(&r, &probe, 1.0, 29 * 368 + 236, 29 * 368 + 276) - 256;
    let known = |q: usize| q >= 256;
    for (off, len, good) in [
        (256usize, 40usize, true),
        (256, 112, true),
        (256, 256, true),
        (216, 80, true),
        (216, 256, true),
        (296, 112, true),
        (330, 160, true),
        (100, 256, true),
        (100, 112, false),
        (0, 80, false),
    ] {
        let a0 = f0 + off;
        let l =
            ProbeSymbols::learn(&r, (r.sample_of(a0, SR), r.sample_of(a0 + len, SR)), SR).unwrap();
        let (want, kk, kd) = learn_score(&l, a0, len, f0, 368, &known);
        let what = format!(
            "off {off} len {len}: want {want}, kept {kk} known + {kd} data, {} repeats",
            l.repeats
        );
        if !good {
            assert_eq!(l.repeats, 0, "{what}");
            continue;
        }
        assert!(l.repeats >= 20 && kd == 0 && kk + 3 >= want, "{what}");
        let tr = demod(
            &s,
            &DemodParams {
                eq: sa_analysis::phaseplane::EqParams {
                    training: EqTraining::Probe(l.probe),
                    ..p.eq
                },
                ..p
            },
        );
        let pr = report(&tr);
        let lms = tr.eq.as_ref().unwrap().lms_from;
        assert!(
            pr.hits >= 38 && pr.trained == pr.hits && lms.is_some_and(|k| k < 1000),
            "{what}: {} hits, LMS from {lms:?}",
            pr.hits
        );
    }
}
