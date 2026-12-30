//! Shared drivers of the second D-1 / D-2 tester suite at ≈ 2 samples per symbol
//! (`d1tx_edges.rs` reduced, `slow_d1tx_edges.rs` full): Br exactly Fd/2 and just above it
//! (Fd/2 · 1.001), MFSK-8, short fragments (a few hundred symbols) and the entered Br off by
//! ±0.5 % — each against the truth and the same record resampled ×4 (`d1t_common::judge`).
//! Uses `d1t_common` (declared by the including test crate).
#![allow(dead_code)]

use crate::d1t_common::*;
use sa_core::Selection;

/// Br exactly Fd/2 (2 samples per symbol: the mirror Fd − Br is the Br itself) and just above
/// it (Fd/2 · 1.001: 1.998 samples per symbol, the mirror 0.2 % below the true Br).
pub const HALF_SPS: [f64; 2] = [2.0, 2.0 / 1.001];

/// Entered Br errors of the ±0.5 % checks.
pub const ERRS_HALF_PCT: [f64; 3] = [0.0, 5e-3, -5e-3];

/// The whole record without its first and last `m_sym` symbols.
pub fn inner(c: &Case, m_sym: f64) -> Selection {
    let n = c.sig.samples.len();
    let m = (m_sym * c.sr / c.br) as usize;
    Selection::default().with_time(m, n - m)
}

/// Every kind at Br = Fd/2 and Fd/2 · 1.001 with each entered error of `errs` (and the adopted
/// phase at the true Br), for each seed / noise. Returns the failures.
pub fn half_rate(
    sr: f64,
    kinds: &[Kind],
    seeds: &[u64],
    esn0s: &[Option<f64>],
    n_sym: usize,
    errs: &[f64],
    tag: &str,
) -> Vec<String> {
    let mut fails = Vec::new();
    for &kind in kinds {
        for &sps in &HALF_SPS {
            for &seed in seeds {
                for &esn0 in esn0s {
                    let c = make(kind, sr, sps, n_sym, seed, esn0);
                    let t = format!("{tag} Fd/2 seed {seed} Es/N0 {esn0:?}");
                    fails.extend(check_case_mirror_ok(&c, &inner(&c, 20.0), errs, &t).0);
                }
            }
        }
    }
    fails
}

/// MFSK-8 (rectangular keying, tone spacing `h`·Br) at each samples-per-symbol point of `sps`.
#[allow(clippy::too_many_arguments)]
pub fn mfsk8(
    sr: f64,
    h: f64,
    sps: &[f64],
    seeds: &[u64],
    esn0s: &[Option<f64>],
    n_sym: usize,
    errs: &[f64],
    tag: &str,
) -> Vec<String> {
    let mut fails = Vec::new();
    for &s in sps {
        for &seed in seeds {
            for &esn0 in esn0s {
                let c = make(Kind::Mfsk8 { h }, sr, s, n_sym, seed, esn0);
                let t = format!("{tag} seed {seed} Es/N0 {esn0:?}");
                fails.extend(check_case(&c, &inner(&c, 20.0), errs, &t));
            }
        }
    }
    fails
}

/// Short fragments: `n_sym` symbols in all (the selection drops 10 at each end), each kind at
/// each samples-per-symbol point, judged by [`judge_short`].
pub fn short(
    sr: f64,
    kinds: &[Kind],
    sps: &[f64],
    seeds: &[u64],
    n_sym: usize,
    errs: &[f64],
    tag: &str,
) -> Vec<String> {
    let mut fails = Vec::new();
    for &kind in kinds {
        for &s in sps {
            for &seed in seeds {
                let c = make(kind, sr, s, n_sym, seed, None);
                let sel = inner(&c, 10.0);
                let u = upsampled(&c);
                for &e in errs {
                    let br = c.br * (1.0 + e);
                    let o = oracle_at(&u, &sel, br);
                    let r = c.demod(&sel, &c.params(br));
                    let id = format!(
                        "{tag} short {n_sym} seed {seed} {} sps {s:.5} err {e:+.4}",
                        kind.name()
                    );
                    judge_short(&id, &c, &r, &o, &mut fails);
                }
            }
        }
    }
    fails
}

/// Drift (symbols) of a relative Br error `rel` over `n` symbols.
pub fn drift(rel: f64, n: usize) -> f64 {
    rel.abs() * n as f64
}

/// Criteria of a short fragment (a few hundred symbols: the 0.01 % Br target of a long
/// fragment means a few hundredths of a symbol there, below what one fragment resolves — the
/// ×4 record itself is up to 0.1 … 0.5 % off): the tracked Br drifts at most 0.35 symbol over
/// the fragment against the truth (or no more than twice the ×4 record does); reported locked
/// only on such a Br; no more slips than the ×4 record; decisions no worse than the ×4
/// record's by 1 % (5 % for multi-level kinds below 2 samples per symbol).
pub fn judge_short(
    id: &str,
    c: &Case,
    r: &sa_analysis::fsk::FskDemodResult,
    o: &Oracle,
    fails: &mut Vec<String>,
) {
    let sc = score(c, r);
    let rel = br_rel_err(c, r);
    let n = sc.expected.max(1);
    let d = drift(rel, n);
    let d_ok = d <= 0.35f64.max(2.0 * drift(o.br_rel, n));
    eprintln!(
        "{id}: tracked {:.4} (true {:.4}, rel {rel:+.2e}, drift {d:.2} sym), locked {}, mirror \
         ambiguous {}, match {:.4} ({}/{}), slips {} | x4: rel {:+.2e}, locked {}, match {:.4}, \
         slips {}",
        r.timing.br_tracked,
        c.br,
        r.timing.locked,
        r.timing.mirror_ambiguous,
        sc.rate(),
        sc.ok,
        sc.expected,
        sc.slips,
        o.br_rel,
        o.locked,
        o.score.rate(),
        o.score.slips
    );
    if !d_ok {
        fails.push(format!(
            "{id}: tracked {} (true {}), drift {d:.2} symbol over {n} (x4 record {:.2}), locked {}",
            r.timing.br_tracked,
            c.br,
            drift(o.br_rel, n),
            r.timing.locked
        ));
    }
    if sc.slips > o.score.slips {
        fails.push(format!(
            "{id}: {} slips (x4 record {})",
            sc.slips, o.score.slips
        ));
    }
    let tol = if c.kind.levels() > 2 && c.sr / c.br < 2.0 {
        0.05
    } else {
        0.01
    };
    if sc.rate() < (o.score.rate() - tol).min(0.999) {
        fails.push(format!(
            "{id}: match {:.4} < x4 record {:.4} − {tol}",
            sc.rate(),
            o.score.rate()
        ));
    }
}

/// [`check_case`], except that a documented mirror follow is accepted: near 2 samples per
/// symbol with aliased keying, a result reported mirror-ambiguous and not locked that tracks
/// the mirror Fd − Br (within 0.01 %) while the entered Br is nearer the mirror than the truth
/// (CHANGELOG: "the timing follows the entered Br (of the line found and its mirror, the one
/// nearer to it)"). Returns the failures and the number of such mirror follows.
pub fn check_case_mirror_ok(
    c: &Case,
    sel: &Selection,
    errs: &[f64],
    tag: &str,
) -> (Vec<String>, usize) {
    let mut fails = Vec::new();
    let mut follows = 0;
    let mirror = c.sr - c.br;
    let u = upsampled(c);
    for &e in errs {
        let br = c.br * (1.0 + e);
        let r = c.demod(sel, &c.params(br));
        let t = &r.timing;
        if t.mirror_ambiguous
            && !t.locked
            && (br - mirror).abs() < (br - c.br).abs()
            && ((t.br_tracked - mirror) / mirror).abs() <= 1e-4
        {
            let sc = score(c, &r);
            eprintln!(
                "{tag} {} sps {:.5} err {e:+.4}: followed the mirror {:.4} (documented; the truth \
                 {:.4}), mirror ambiguous, match {:.4}, slips {}",
                c.kind.name(),
                c.sr / c.br,
                t.br_tracked,
                c.br,
                sc.rate(),
                sc.slips
            );
            follows += 1;
            continue;
        }
        // Where the ×4 record itself slips and decides < 99 % (C4FM's weak clock line: the auto
        // phase on the eye's crossing in both paths) it is no reference: logged, not judged.
        let o = oracle_at(&u, sel, br);
        if o.score.slips > 0 && o.score.rate() < 0.99 {
            let sc = score(c, &r);
            eprintln!(
                "{tag} {} sps {:.5} err {e:+.4}: SKIPPED, the x4 record fails too (match {:.4}, \
                 {} slips; the dem {:.4}, {} slips, locked {})",
                c.kind.name(),
                c.sr / c.br,
                o.score.rate(),
                o.score.slips,
                sc.rate(),
                sc.slips,
                t.locked
            );
            continue;
        }
        fails.extend(check_case(c, sel, &[e], tag));
    }
    (fails, follows)
}

/// Panics with the failures listed.
pub fn assert_none(fails: &[String]) {
    assert!(
        fails.is_empty(),
        "{} failures:\n{}",
        fails.len(),
        fails.join("\n")
    );
}
