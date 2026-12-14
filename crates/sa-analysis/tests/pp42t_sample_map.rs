//! Tester, GitHub #25 stage 2 (P-41 / P-42 / P-43): the mapping of stored symbols to record
//! samples (`DemodResult::sample_of` / `segment_of` / `samples_per_symbol`) against ground
//! truth.
//!
//! Ground truth: a BPSK record with explicit symbols whose symbols `K..K+RUN` are all `+1`
//! (with `-1` just before and after, so the run of equal decisions starts and ends exactly
//! there). The demodulator's run of equal hard decisions marks where those symbols are; the
//! mapped samples must be `K·sps` and `(K+RUN)·sps` within one symbol, for several SR / BR
//! ratios (integer and non-integer samples per symbol), RRC shaping, real and I/Q input and
//! a selection that starts in the middle of the file.

use sa_analysis::phaseplane::{self, DemodParams, DemodResult, PllSpeed};
use sa_core::{Selection, Signal};

const RUN: usize = 160;

struct Rec {
    sig: Signal,
    sps: f64,
    /// Record sample where the marker run starts / ends.
    run_start: f64,
    run_end: f64,
}

/// BPSK at `fc` (I/Q: offset from DC), RRC 0.35, `secs` seconds, marker run at symbol
/// `k_run`, AWGN at 25 dB (full band).
fn record(sr: f64, br: f64, fc: f64, secs: f64, k_run: usize, complex: bool, seed: u64) -> Rec {
    let len = (secs * sr) as usize;
    let p = sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Bpsk,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: sr,
        carrier: fc,
        baud: br,
        len,
        amp: 0.3,
        complex,
        seed,
    };
    let n = sa_gen::shaped_symbol_count(&p);
    let mut rng = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let mut syms: Vec<(f64, f64)> = (0..n)
        .map(|_| {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            if (rng >> 33) & 1 == 0 {
                (1.0, 0.0)
            } else {
                (-1.0, 0.0)
            }
        })
        .collect();
    syms[k_run - 1] = (-1.0, 0.0);
    for s in &mut syms[k_run..k_run + RUN] {
        *s = (1.0, 0.0);
    }
    syms[k_run + RUN] = (-1.0, 0.0);
    let x = sa_gen::shaped_with(
        &p,
        &sa_gen::ShapedExtra {
            symbols: Some(syms),
            ..sa_gen::ShapedExtra::default()
        },
    );
    let x = sa_gen::add_awgn(&x, 25.0, seed + 100);
    let sps = sr / br;
    Rec {
        sig: Signal::new(x, sr, "t"),
        sps,
        run_start: k_run as f64 * sps,
        run_end: (k_run + RUN) as f64 * sps,
    }
}

/// The longest run of equal hard decisions `[a, b)` (stored symbol indices).
fn longest_equal_run(r: &DemodResult) -> (usize, usize) {
    let s = &r.symbols;
    let (mut best, mut i) = ((0, 0), 0);
    while i < s.len() {
        let mut j = i + 1;
        while j < s.len() && s[j].index == s[i].index {
            j += 1;
        }
        if j - i > best.1 - best.0 {
            best = (i, j);
        }
        i = j;
    }
    best
}

fn params(fc: f64, br: f64) -> DemodParams {
    DemodParams {
        carrier: fc,
        br,
        n_ary: 2,
        pll: PllSpeed::Fast,
        ..DemodParams::default()
    }
}

/// One case: selection `[s0, s1)` of the record; the marker run must map onto its record
/// samples within one symbol; `segment_of` of the run gives the same; the range ends map to
/// the selection ends.
fn check(name: &str, rec: &Rec, fc: f64, br: f64, s0: usize, s1: usize) {
    let sr = rec.sig.info.sample_rate;
    let sel = Selection::default().with_time(s0, s1);
    let r = phaseplane::demodulate(&rec.sig, &sel, &params(fc, br), &sa_dsp::no_progress)
        .unwrap_or_else(|e| panic!("{name}: {e:?}"));
    assert_eq!(r.range, (s0, s1), "{name}");
    assert!(!r.truncated, "{name}");
    assert!(r.stats.carrier_locked, "{name}: {:?}", r.stats);
    let n = r.symbols.len();
    let sps = r.samples_per_symbol(sr);
    assert!(
        (sps / rec.sps - 1.0).abs() < 2e-3,
        "{name}: samples_per_symbol {sps} vs {}",
        rec.sps
    );
    assert_eq!(r.sample_of(0, sr), s0, "{name}");
    assert_eq!(r.sample_of(n, sr), s1, "{name}");
    let (ka, kb) = longest_equal_run(&r);
    assert!(
        (kb - ka).abs_diff(RUN) <= 2,
        "{name}: equal run {ka}..{kb} ({} symbols)",
        kb - ka
    );
    let (a, b) = (r.sample_of(ka, sr), r.sample_of(kb, sr));
    let ea = a as f64 - rec.run_start;
    let eb = b as f64 - rec.run_end;
    eprintln!(
        "{name}: sps {:.3}, run start err {:+.2} sym, end err {:+.2} sym",
        rec.sps,
        ea / rec.sps,
        eb / rec.sps
    );
    assert!(
        ea.abs() <= rec.sps && eb.abs() <= rec.sps,
        "{name}: run {a}..{b} vs {:.0}..{:.0} (sps {:.2})",
        rec.run_start,
        rec.run_end,
        rec.sps
    );
    let (sa, sb) = r.segment_of((ka, kb), sr);
    assert_eq!((sa, sb), (a, b), "{name}");
    // Monotone over the whole result.
    let mut last = 0;
    for k in (0..=n).step_by(37).chain([n]) {
        let s = r.sample_of(k, sr);
        assert!(s >= last && (s0..=s1).contains(&s), "{name}: k {k} -> {s}");
        last = s;
    }
}

/// P-42 golden: integer and non-integer samples per symbol, real input, selection starting
/// mid-file (not on a symbol boundary).
#[test]
fn marker_run_maps_to_its_record_samples_real() {
    // (sr, br, fc)
    let cases = [
        (8000.0, 1000.0, 1800.0),
        (9600.0, 1200.0, 2000.0),
        (11025.0, 1200.0, 2500.0),
        (48000.0, 2400.0, 6000.0),
        (44100.0, 4800.0, 9000.0),
        (8000.0, 2400.0, 2000.0), // 3.33 samples per symbol
    ];
    for (i, &(sr, br, fc)) in cases.iter().enumerate() {
        let secs = 4000.0 / br; // 4000 symbols
        let rec = record(sr, br, fc, secs, 2500, false, 7 + i as u64);
        let len = rec.sig.samples.len();
        // Selection from symbol ~600.3 to the end; the run lies inside it.
        let s0 = (600.3 * rec.sps) as usize;
        check(&format!("{sr}/{br} real"), &rec, fc, br, s0, len);
        // The whole file too.
        check(&format!("{sr}/{br} real whole"), &rec, fc, br, 0, len);
    }
}

/// The same on I/Q records.
#[test]
fn marker_run_maps_to_its_record_samples_iq() {
    for (i, &(sr, br, fc)) in [(8000.0, 1000.0, 300.0), (48000.0, 2400.0, -1500.0)]
        .iter()
        .enumerate()
    {
        let secs = 4000.0 / br;
        let rec = record(sr, br, fc, secs, 1800, true, 31 + i as u64);
        let len = rec.sig.samples.len();
        let s0 = (333.7 * rec.sps) as usize;
        let s1 = len - (101.1 * rec.sps) as usize;
        check(&format!("{sr}/{br} iq"), &rec, fc, br, s0, s1);
    }
}

/// The entered BR is 0.05 % off: a whole pass gives the record's own symbol period (the
/// demodulated range over the symbols of the pass), so the marker run still maps within a
/// symbol; a truncated result (fewer stored symbols) uses the clock loop's final Br.
#[test]
fn entered_br_slightly_off_and_truncated_results() {
    let (sr, br, fc) = (8000.0, 1000.0, 1800.0);
    let rec = record(sr, br, fc, 6.0, 4000, false, 77);
    let len = rec.sig.samples.len();
    let p = params(fc, br * 1.0005);
    let r =
        phaseplane::demodulate(&rec.sig, &Selection::default(), &p, &sa_dsp::no_progress).unwrap();
    let (ka, kb) = longest_equal_run(&r);
    let sps = r.samples_per_symbol(sr);
    eprintln!(
        "BR off: sps {sps:.4} (true 8), final_br {:.3}, symbols {}",
        r.stats.final_br,
        r.symbols.len()
    );
    assert!((sps - 8.0).abs() < 8.0 * 5e-4, "{sps}");
    let (a, b) = (r.sample_of(ka, sr), r.sample_of(kb, sr));
    assert!(
        (a as f64 - rec.run_start).abs() <= 8.0 && (b as f64 - rec.run_end).abs() <= 8.0,
        "{a} {b} vs {} {}",
        rec.run_start,
        rec.run_end
    );
    // Truncated after 4500 symbols (the run inside): the clock loop's Br.
    let pt = DemodParams {
        max_symbols: 4500,
        ..p
    };
    let rt =
        phaseplane::demodulate(&rec.sig, &Selection::default(), &pt, &sa_dsp::no_progress).unwrap();
    assert!(rt.truncated);
    let spt = rt.samples_per_symbol(sr);
    assert!((spt - 8.0).abs() < 8.0 * 5e-4, "{spt}");
    let (ka, kb) = longest_equal_run(&rt);
    let (a, b) = (rt.sample_of(ka, sr), rt.sample_of(kb, sr));
    assert!(
        (a as f64 - rec.run_start).abs() <= 8.0 && (b as f64 - rec.run_end).abs() <= 8.0,
        "truncated: {a} {b} vs {} {}",
        rec.run_start,
        rec.run_end
    );
    assert_eq!(
        rt.sample_of(rt.symbols.len() + 10_000, sr),
        len.min(rt.range.1)
    );
}

/// Edge cases of the mapping: an empty span, a reversed span, a span past the end, and
/// a non-finite / zero sample rate do not panic and stay inside the range.
#[test]
fn mapping_edge_cases() {
    let (sr, br, fc) = (8000.0, 1000.0, 1800.0);
    let rec = record(sr, br, fc, 3.0, 1000, false, 5);
    let sel = Selection::default().with_time(1234, 20_000);
    let r = phaseplane::demodulate(&rec.sig, &sel, &params(fc, br), &sa_dsp::no_progress).unwrap();
    let n = r.symbols.len();
    let (s, e) = r.segment_of((100, 100), sr);
    assert_eq!(s, e);
    assert!((1234..=20_000).contains(&s));
    // Reversed: treated as empty at its start.
    let (s, e) = r.segment_of((200, 100), sr);
    assert!(s <= e && (1234..=20_000).contains(&s) && (1234..=20_000).contains(&e));
    // Past the end: clamped to the range.
    let (s, e) = r.segment_of((n - 10, n + 500), sr);
    assert!(s >= 1234 && e <= 20_000 && e > s, "{s} {e}");
    for bad in [0.0, f64::NAN, f64::INFINITY, -8000.0] {
        let v = r.sample_of(n / 2, bad);
        assert!((1234..=20_000).contains(&v), "sr {bad}: {v}");
        let (s, e) = r.segment_of((0, n), bad);
        assert!(s <= e && s >= 1234 && e <= 20_000, "sr {bad}: {s} {e}");
    }
}
