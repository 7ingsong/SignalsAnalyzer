//! Tester D-1 / D-2 / U-26: the FSK / MFSK dem at ≈ 2 samples per symbol (Br up to 0.6·Fd; an
//! I/Q record whose Br is about half its sample rate, through the phase detector at the same
//! rate). Below 3 samples per symbol the auto phase sync runs on an upsampled copy.
//!
//! Reference ("oracle") for every check: the same phase-detector output resampled ×4 and
//! demodulated at the true Br — what the signal itself allows (a rectangular MFSK-4 or a C4FM
//! I/Q signal at < 2 samples per symbol is aliased already, and C4FM's α 0.2 clock line is
//! weak at any rate below 8 samples per symbol).
//!
//! * Golden matrix (reduced here: one seed, clean, 3000 symbols, entered Br exact / ±0.05 %;
//!   the full matrix — more seeds, Es/N0 30 dB, 6000 symbols — is in `slow_d1t_two_sps.rs`):
//!   CP-FSK-2 h 0.5 (MSK) and h 1, GMSK B·T 0.5 and 0.3, MFSK-4 (h 0.3), C4FM at 1.7, 1.8, 1.99,
//!   2.00001, 2.5, 2.9 and 3.0 samples per symbol: tracked Br within 0.01 % of the truth (not
//!   its mirror Fd − Br), locked where the ×4 record is, ≥ 99.9 % of the symbols right (no worse
//!   than the ×4 record by 0.1 %), no slips; the adopted phase (A off) at the true Br the same.
//! * Entered Br off by ±1 % below 3 samples per symbol, for the kinds whose 4-samples-per-symbol
//!   record tracks it.
//! * Br limit 0.6·Fd: exactly 0.6·Fd demodulates, +ε is refused with the exact message (several
//!   sample rates, 8 kHz … 100 MHz).
//! * Selections touching the record start / end and beyond it (margin clamping of the
//!   upsampled timing), very short fragments, empty selection, DC.
//! * Bursts separated by gaps at 2 samples per symbol (segments).
//! * The RRC input filter at a Br near 0.6·Fd, α 0.35 and 1.0.
//! * Cancellation inside the timing at 1.7 samples per symbol.
//! * FSK shape at and above Fd/2: the "resample up first" message.

mod d1t_common;

use d1t_common::*;
use sa_analysis::OpError;
use sa_analysis::fsk::{self, FskDemodParams, InputFilter};
use sa_core::{Selection, Signal};
use sa_dsp::no_progress;

const SR: f64 = 9600.0;

/// The whole record without its first and last 20 symbols.
fn inner_sel(c: &Case) -> Selection {
    let n = c.sig.samples.len();
    let m = (20.0 * c.sr / c.br) as usize;
    Selection::default().with_time(m, n - m)
}

#[test]
fn golden_matrix_reduced() {
    let mut fails = Vec::new();
    for kind in kinds() {
        for (i, &sps) in SPS.iter().enumerate() {
            let c = make(kind, SR, sps, 3000, 11 + i as u64, None);
            fails.extend(check_case(&c, &inner_sel(&c), &[0.0, 5e-4, -5e-4], "fast"));
        }
    }
    assert!(
        fails.is_empty(),
        "{} failures:\n{}",
        fails.len(),
        fails.join("\n")
    );
}

/// The forum case over 10 s (240 000 symbols: the long-fragment path, candidates compared on
/// windows, the winner timed over all of it), Br entered 24 000, the mirror 23 999.744 and the
/// truth 24 000.256. GMSK B·T 0.3 (band-limited: the samples determine the waveform, the eye
/// and the clock lines tell the mirror apart, 5 symbols of drift) locks on the true rate every
/// time. FSK-2 h 1 (rectangular keying, aliased at 48 kHz: its copy has a clock line at the
/// mirror as strong as the true one; the ×4 record tracks 24 000.150 with a slip) must not
/// lock on a wrong rate: not locked, mirror ambiguous.
#[test]
fn long_fragments_lock_on_the_true_rate_or_report_the_mirror() {
    let entered = [24_000.0, 23_999.744, 24_000.256];
    let mut fails = long_case(
        Kind::Gmsk { bt: 0.3 },
        48_000.0,
        24_000.256,
        10.0,
        &entered,
        91,
        true,
    );
    fails.extend(long_case(
        Kind::Fsk2 { h: 1.0 },
        48_000.0,
        24_000.256,
        10.0,
        &entered,
        91,
        false,
    ));
    // 1.99 samples per symbol over 20 s (the mirror drifts 965 symbols away), the true Br and
    // the mirror entered exactly: GMSK locks on the true rate; rectangular FSK-2 h 1 and C4FM
    // never lock on a wrong rate (the ×4 record locks FSK-2 on the entered mirror with 965
    // slips and puts C4FM at 4785.86, 765 slips: aliased keying fits both rates alike).
    let br = SR / 1.99;
    fails.extend(long_case(
        Kind::Gmsk { bt: 0.3 },
        SR,
        br,
        20.0,
        &[br, SR - br],
        92,
        true,
    ));
    for kind in [Kind::Fsk2 { h: 1.0 }, Kind::C4fm] {
        fails.extend(long_case(kind, SR, br, 20.0, &[br, SR - br], 92, false));
    }
    fails.extend(real_fsk_through_the_phase_detector());
    assert!(
        fails.is_empty(),
        "{} failures:\n{}",
        fails.len(),
        fails.join("\n")
    );
}

/// A real FSK-2 record as `sa gen fsk --levels 2 --shift Br` writes it (9600 Hz, carrier
/// 1000 Hz, 1.99 samples per symbol, 20 s: the lower tone at −1412 Hz folds to +1412 Hz, so
/// the keying is not the symmetric FM of the cases above), through the phase detector over
/// ±4700 Hz: resolvable — with the true Br 4824.1206 or the mirror 4775.8794 entered it tracks
/// 4824.12, locked, not mirror-ambiguous. Returns the failures.
fn real_fsk_through_the_phase_detector() -> Vec<String> {
    let br = SR / 1.99;
    let x = sa_gen::fsk(&sa_gen::FskParams {
        sample_rate: SR,
        carrier: 1000.0,
        shift: br,
        levels: 2,
        baud: br,
        len: (20.0 * SR) as usize,
        amp: 0.5,
        complex: false,
        seed: 1,
    });
    let y = sa_dsp::discriminator::phase_detector(
        &x,
        SR,
        Some((-4700.0, 4700.0)),
        None,
        true,
        &no_progress,
    )
    .unwrap();
    let sig = Signal::new(y.into(), SR, "pd");
    let n = sig.samples.len();
    let m = (20.0 * 1.99) as usize;
    let sel = Selection::default().with_time(m, n - m);
    let mut fails = Vec::new();
    for e in [4824.1206, 4775.8794] {
        let mut p = FskDemodParams::new(e, 2, -br / 2.0, br / 2.0);
        p.track = true;
        let r = fsk::demodulate(&sig, &sel, &p, &no_progress).unwrap();
        eprintln!(
            "real FSK-2 1.99 sps 20 s, Br {e}: tracked {:.4}, line {:.1} dB, locked {}, mirror \
             ambiguous {}",
            r.timing.br_tracked, r.timing.line_db, r.timing.locked, r.timing.mirror_ambiguous
        );
        if (r.timing.br_tracked - br).abs() > 0.01 || !r.timing.locked || r.timing.mirror_ambiguous
        {
            fails.push(format!(
                "real FSK-2 Br {e}: tracked {}, locked {}, mirror ambiguous {}",
                r.timing.br_tracked, r.timing.locked, r.timing.mirror_ambiguous
            ));
        }
    }
    fails
}

/// Aliased rectangular FSK-2 h 1 at the forum rate (48 kHz, 24 000.256 Bd) over about 5 s: the
/// mirror 23 999.744 is about 2.6 resolution cells away, inside the reach of the search for
/// the followed line. With the true Br or the mirror entered the result is mirror-ambiguous and
/// follows the line on the entered side (within 0.01 Bd), never the other one.
#[test]
fn ambiguous_result_stays_on_the_entered_side() {
    let (sr, br) = (48_000.0, 24_000.256);
    let mirror = sr - br;
    let c = make(
        Kind::Fsk2 { h: 1.0 },
        sr,
        sr / br,
        (5.0 * br) as usize,
        93,
        Some(30.0),
    );
    let sel = inner_sel(&c);
    let mut fails = Vec::new();
    for (e, want) in [(br, br), (mirror, mirror)] {
        let r = c.demod(&sel, &c.params(e));
        let sc = score(&c, &r);
        eprintln!(
            "5 s rect FSK-2 h1, Br {e}: tracked {:.4}, locked {}, mirror ambiguous {}, match \
             {:.5}, slips {}",
            r.timing.br_tracked,
            r.timing.locked,
            r.timing.mirror_ambiguous,
            sc.rate(),
            sc.slips
        );
        if !r.timing.mirror_ambiguous || r.timing.locked {
            fails.push(format!(
                "Br {e}: locked {}, mirror ambiguous {}",
                r.timing.locked, r.timing.mirror_ambiguous
            ));
        }
        if (r.timing.br_tracked - want).abs() > 0.01 {
            fails.push(format!(
                "Br {e}: tracked {} (want {want})",
                r.timing.br_tracked
            ));
        }
        if want == br && sc.slips > 0 {
            fails.push(format!("Br {e}: {} slips on the true rate", sc.slips));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// The forum case, synthetic: an I/Q record at 48 kHz, 24 000.256 Bd (1.99998 samples per
/// symbol, just above Fd/2), GMSK B·T 0.3 and FSK-2 h 1 through the phase detector; any Br
/// entered from 23 990 to 24 010 tracks 24 000.256 within 0.01 % (the mirror is 23 999.744),
/// locked, ≥ 99.9 % right, no slips; the adopted phase the same.
#[test]
fn forum_case_24000_256_at_48k() {
    let mut fails = Vec::new();
    let sr = 48_000.0;
    let sps = sr / 24_000.256;
    for kind in [Kind::Gmsk { bt: 0.3 }, Kind::Fsk2 { h: 1.0 }] {
        let c = make(kind, sr, sps, 8000, 77, Some(30.0));
        let errs: Vec<f64> = [23_990.0, 23_999.0, 24_000.0, 24_000.256, 24_001.0, 24_010.0]
            .iter()
            .map(|b| b / c.br - 1.0)
            .collect();
        let mut errs = errs;
        // The adopted phase is taken from the e == 0 run.
        errs[3] = 0.0;
        fails.extend(check_case(&c, &inner_sel(&c), &errs, "forum"));
    }
    assert!(
        fails.is_empty(),
        "{} failures:\n{}",
        fails.len(),
        fails.join("\n")
    );
}

/// D-1 "demodulated without resampling": below 2 samples per symbol the multi-level kinds
/// (MFSK-4 h 0.3, C4FM) are decided no worse than on the same record resampled ×4 ("resample up
/// first") by 0.1 % — the timing is right in both; only the point samples differ.
#[test]
fn multilevel_decisions_below_two_sps() {
    let mut fails = Vec::new();
    for kind in [Kind::Mfsk4 { h: 0.3 }, Kind::C4fm] {
        for (i, &sps) in SPS[..3].iter().enumerate() {
            let c = make(kind, SR, sps, 3000, 11 + i as u64, None);
            let sel = inner_sel(&c);
            let o = oracle(&c, &sel);
            let r = c.demod(&sel, &c.params(c.br));
            let id = format!("multilevel {} sps {sps}", kind.name());
            judge_tol(&id, &c, &r, &o, true, 0.001, &mut fails);
        }
    }
    assert!(
        fails.is_empty(),
        "{} failures:\n{}",
        fails.len(),
        fails.join("\n")
    );
}

/// D-2 auto phase with the entered Br off by ±1 % (inside the ±2 % coarse search) below 3
/// samples per symbol: for each kind and error whose 4-samples-per-symbol record (same seed)
/// tracks the true Br, every low-rate record must too.
#[test]
fn br_off_by_one_percent_below_three_sps() {
    let mut fails = Vec::new();
    for kind in [
        Kind::Fsk2 { h: 0.5 },
        Kind::Fsk2 { h: 1.0 },
        Kind::Gmsk { bt: 0.5 },
        Kind::Mfsk4 { h: 0.3 },
    ] {
        for e in [1e-2, -1e-2] {
            let r4 = make(kind, SR, 4.0, 3000, 11, None);
            if !check_case(&r4, &inner_sel(&r4), &[e], "ref4").is_empty() {
                eprintln!(
                    "{} err {e}: the 4-sps record does not track it either: skipped",
                    kind.name()
                );
                continue;
            }
            for &sps in &SPS[..6] {
                let c = make(kind, SR, sps, 3000, 11, None);
                fails.extend(check_case(&c, &inner_sel(&c), &[e], "1%"));
            }
        }
    }
    assert!(
        fails.is_empty(),
        "{} failures:\n{}",
        fails.len(),
        fails.join("\n")
    );
}

/// Noise at 2 samples per symbol and below: Es/N0 20 dB FSK-2 h 1, 25 dB C4FM; entered Br
/// +0.05 %.
#[test]
fn noisy_two_sps() {
    let mut fails = Vec::new();
    for (kind, esn0) in [(Kind::Fsk2 { h: 1.0 }, 20.0), (Kind::C4fm, 25.0)] {
        for sps in [1.8, 2.000_01] {
            let c = make(kind, SR, sps, 3000, 3, Some(esn0));
            let sel = inner_sel(&c);
            let o = oracle_at(&upsampled(&c), &sel, c.br * 1.0005);
            let r = c.demod(&sel, &c.params(c.br * 1.0005));
            let id = format!("noisy {} Es/N0 {esn0} sps {sps}", kind.name());
            judge(&id, &c, &r, &o, true, &mut fails);
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// D-1: Br exactly 0.6·Fd is accepted (and demodulated), 0.6·Fd + ε refused with
/// "Br … Bd is above 0.6 × the sample rate: resample up first", at 8 kHz … 100 MHz.
#[test]
fn br_limit_exact_and_epsilon() {
    for sr in [8000.0, 9600.0, 48_000.0, 1e6, 100e6] {
        let lim = 0.6 * sr;
        // Accepted by the check.
        assert!(
            FskDemodParams::new(lim, 2, -1.0, 1.0).check(sr).is_ok(),
            "sr {sr}: 0.6·Fd refused"
        );
        let eps = lim * 1e-9;
        let br = lim + eps;
        let e = FskDemodParams::new(br, 2, -1.0, 1.0).check(sr).unwrap_err();
        assert_eq!(
            e,
            format!("Br {br} Bd is above 0.6 × the sample rate: resample up first"),
            "sr {sr}"
        );
    }
    // Through `demodulate`: a record at exactly 0.6·Fd (1.6667 samples per symbol) is decided;
    // + ε is an OpError::Invalid with the message, before any work.
    let c = make(Kind::Fsk2 { h: 1.0 }, SR, 1.0 / 0.6, 2000, 4, None);
    assert_eq!(c.br, 0.6 * SR);
    let sel = inner_sel(&c);
    let r = c.demod(&sel, &c.params(0.6 * SR));
    let sc = score(&c, &r);
    eprintln!(
        "Br = 0.6·Fd: tracked {:.4}, locked {}, match {:.5} ({}/{}), slips {}",
        r.timing.br_tracked,
        r.timing.locked,
        sc.rate(),
        sc.ok,
        sc.expected,
        sc.slips
    );
    assert!(sc.expected > 1900);
    assert!(r.instants.len().abs_diff(sc.expected) < 50);
    let p = c.params(0.6 * SR + 0.01);
    match fsk::demodulate(&c.sig, &sel, &p, &no_progress) {
        Err(OpError::Invalid(m)) => assert_eq!(
            m,
            "Br 5760.01 Bd is above 0.6 × the sample rate: resample up first"
        ),
        other => panic!(
            "expected the Br refusal, got {:?}",
            other.map(|r| r.symbols.len())
        ),
    }
}

/// Auto and adopted phase at exactly 0.6·Fd (the last accepted Br), entered exact and
/// −0.05 % (+0.05 % would be refused).
#[test]
fn br_at_the_limit_is_decided() {
    let c = make(Kind::Fsk2 { h: 1.0 }, SR, 1.0 / 0.6, 3000, 8, None);
    let fails = check_case(&c, &inner_sel(&c), &[0.0, -5e-4], "limit");
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// Selections touching the record start and end (the upsampled timing's margin is clamped),
/// running past the end (clamped), and the whole record, at 1.8, 2.00001 and 2.9 samples per
/// symbol; entered Br +0.05 %.
#[test]
fn selection_at_record_edges() {
    let mut fails = Vec::new();
    for sps in [1.8, 2.000_01, 2.9] {
        let c = make(Kind::Gmsk { bt: 0.5 }, SR, sps, 3000, 21, None);
        let n = c.sig.samples.len();
        let u = upsampled(&c);
        for (a, b) in [
            (0, n),
            (0, n / 3),
            (2 * n / 3, n),
            (n / 2, n + 10_000),
            (1, n - 1),
        ] {
            let sel = Selection::default().with_time(a, b);
            let o = oracle_at(&u, &sel, c.br * 1.0005);
            let r = c.demod(&sel, &c.params(c.br * 1.0005));
            assert_eq!(r.range, (a, b.min(n)));
            assert!(
                r.instants
                    .iter()
                    .all(|&t| t >= r.range.0 as f64 && t < r.range.1 as f64),
                "instants outside the range"
            );
            let id = format!("edges sps {sps} [{a}, {b})");
            judge(&id, &c, &r, &o, true, &mut fails);
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// Very short fragments and degenerate selections at 2 samples per symbol: no panic, no hang;
/// either a result or an error.
#[test]
fn short_and_degenerate_fragments() {
    let c = make(Kind::Fsk2 { h: 1.0 }, SR, 2.000_01, 500, 5, None);
    let n = c.sig.samples.len();
    for (a, b) in [
        (0, 1),
        (0, 2),
        (0, 5),
        (100, 120),
        (100, 228),
        (n - 3, n),
        (n - 1, n),
        (n, n + 5),
        (10, 10),
    ] {
        let sel = Selection::default().with_time(a, b);
        for auto in [true, false] {
            let mut p = c.params(c.br);
            p.auto_phase = auto;
            match fsk::demodulate(&c.sig, &sel, &p, &no_progress) {
                Ok(r) => eprintln!(
                    "[{a}, {b}) auto {auto}: {} symbols, range {:?}",
                    r.symbols.len(),
                    r.range
                ),
                Err(e) => eprintln!("[{a}, {b}) auto {auto}: {e}"),
            }
        }
    }
    // A record of a handful of samples.
    let tiny = Signal::new(vec![1.0f32, -1.0, 1.0, -1.0, 1.0].into(), SR, "tiny");
    let p = FskDemodParams::new(0.55 * SR, 2, -1.0, 1.0);
    let _ = fsk::demodulate(&tiny, &Selection::default(), &p, &no_progress);
    // Silence (DC only) at 2 samples per symbol: no panic; not locked.
    let dc = Signal::new(vec![0.25f32; 20_000].into(), SR, "dc");
    let p = FskDemodParams::new(0.5 * SR, 2, -1.0, 1.0);
    if let Ok(r) = fsk::demodulate(&dc, &Selection::default(), &p, &no_progress) {
        eprintln!(
            "DC: locked {}, line {:.1} dB",
            r.timing.locked, r.timing.line_db
        );
        assert!(!r.timing.locked, "DC reported locked");
    }
}

/// Bursts separated by noise-only gaps (300 symbols) at 1.8, 2.00001 and 2.5 samples per
/// symbol, each burst with its own symbol phase (whole-sample starts: at 2.00001 the phases
/// differ by 0 or ½ symbol), Es/N0 30 dB, entered Br exact and +0.05 %: ≥ 99.9 % right inside
/// the bursts (no worse than the ×4 record), no slips, locked where the ×4 record is. (C4FM is
/// left out: its per-block line is weak, so the whole record is timed as one segment by design
/// — module docs of `fsk::demod` — and a burst with another phase is decided off-centre in
/// both paths.)
#[test]
fn bursts_with_gaps_two_sps() {
    let mut fails = Vec::new();
    for kind in [
        Kind::Fsk2 { h: 1.0 },
        Kind::Gmsk { bt: 0.5 },
        Kind::Mfsk4 { h: 0.3 },
    ] {
        for sps in [1.8, 2.000_01, 2.5] {
            let c = make_bursts(kind, SR, sps, 3, 600, 300, 9, 30.0);
            let sel = Selection::default();
            let u = upsampled(&c);
            for e in [0.0, 5e-4] {
                let o = oracle_at(&u, &sel, c.br * (1.0 + e));
                let r = c.demod(&sel, &c.params(c.br * (1.0 + e)));
                let id = format!("bursts {} sps {sps} err {e:+}", kind.name());
                judge(&id, &c, &r, &o, true, &mut fails);
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// U-26: the input filter with a Br near 0.6·Fd (1.7 samples per symbol, exactly 0.6·Fd,
/// 2.00001), RRC α 0.35 and 1.0 and the LPF at its top 0.49·Fd, on a V fragment (crop),
/// Es/N0 30 dB: no crash, the filtered record still decides — no worse than the same filter on
/// the ×4 record by 1 %, locked where that is.
#[test]
fn rrc_input_filter_near_the_limit() {
    let mut fails = Vec::new();
    for sps in [1.7, 1.0 / 0.6, 2.000_01] {
        let c = make(Kind::Fsk2 { h: 1.0 }, SR, sps, 3000, 31, Some(30.0));
        let sel = inner_sel(&c);
        let u = upsampled(&c);
        let filters = [
            InputFilter::Rrc {
                br: c.br,
                alpha: 0.35,
            },
            InputFilter::Rrc {
                br: c.br,
                alpha: 1.0,
            },
            InputFilter::Rrc {
                br: 0.6 * SR,
                alpha: 1.0,
            },
            InputFilter::Lpf { cutoff: 0.49 * SR },
        ];
        for f in filters {
            f.check(SR).unwrap();
            let y = fsk::filter_input(&c.sig, &sel, &f, &no_progress).unwrap();
            let p = c.params(c.br);
            let r = fsk::demodulate_at(&y.signal, y.offset, &sel, &p, &no_progress).unwrap();
            // Oracle: the same filter on the ×4 record.
            let yu = fsk::filter_input(&u.sig, &sel_x4(&sel), &f, &no_progress).unwrap();
            let ru =
                fsk::demodulate_at(&yu.signal, yu.offset, &sel_x4(&sel), &p, &no_progress).unwrap();
            let o = Oracle {
                score: score(&u, &ru),
                locked: ru.timing.locked,
                line_db: ru.timing.line_db,
                br_rel: br_rel_err(&u, &ru),
            };
            let mut f2 = Vec::new();
            let id = format!("filter {} sps {sps:.4}", f.label());
            let sc = judge(&id, &c, &r, &o, true, &mut f2);
            // Looser than the golden criterion: the filter's own loss is not the dem's.
            if sc.rate() < o.score.rate() - 0.01 || (o.locked && !r.timing.locked) {
                fails.push(format!("{id}: {f2:?}"));
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// Cancellation inside the timing at 1.7 samples per symbol (×3 upsampling): `demodulate`
/// returns Cancelled; `symbol_timing_with` returns Err(Cancelled) on a cancel at its first
/// progress call; progress stays inside [0, 1] and never decreases within the timing stage.
#[test]
fn cancel_inside_two_sps_timing() {
    use std::ops::ControlFlow;
    use std::sync::Mutex;
    let c = make(Kind::C4fm, SR, 1.7, 4000, 2, None);
    let sel = inner_sel(&c);
    let p = c.params(c.br);
    let seen = Mutex::new(Vec::new());
    let rec = |f: f32| {
        seen.lock().unwrap().push(f);
        ControlFlow::Continue(())
    };
    fsk::demodulate(&c.sig, &sel, &p, &rec).unwrap();
    let v = seen.into_inner().unwrap();
    assert!(v.iter().all(|f| (0.0..=1.0).contains(f)), "{v:?}");
    let timing: Vec<f32> = v.iter().copied().filter(|&f| f > 0.1 && f < 0.5).collect();
    assert!(!timing.is_empty(), "no progress in the timing stage: {v:?}");
    assert!(timing.windows(2).all(|w| w[1] >= w[0]), "{timing:?}");
    for cut in [0.1001f32, 0.3, 0.49] {
        let stop = |f: f32| {
            if f >= cut && f < 0.5 {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        };
        let r = fsk::demodulate(&c.sig, &sel, &p, &stop);
        // A cut later than the last timing report may let the run finish: that is fine only if
        // no report fell between `cut` and 0.5.
        let reachable = timing.iter().any(|&f| f >= cut);
        if reachable {
            assert!(
                matches!(r, Err(OpError::Cancelled)),
                "cut {cut}: {:?}",
                r.map(|r| r.symbols.len())
            );
        }
    }
    let x = c.sig.samples.as_real().unwrap();
    let br = c.br;
    let r =
        fsk::demod::symbol_timing_with(x, sel.time.unwrap(), SR, br, &|_| ControlFlow::Break(()));
    assert!(
        r.is_err(),
        "a cancel at the first progress call is not honoured"
    );
}

/// FSK shape (h / B·T) at and above Fd/2: "resample up first (I/Q → Real)"; just below Fd/2
/// (2.00001 samples per symbol) and at 2.5 it runs.
#[test]
fn shape_message_at_two_sps() {
    let c = make(Kind::Gmsk { bt: 0.5 }, SR, 1.99, 1000, 1, None);
    let x = c.sig.samples.as_real().unwrap();
    let e = fsk::fsk_shape(x, (0, x.len()), SR, c.br, None).unwrap_err();
    assert_eq!(
        e,
        format!(
            "Br {} Bd is above half the sample rate: resample up first (I/Q → Real)",
            c.br
        )
    );
    let e = fsk::fsk_shape(x, (0, x.len()), SR, SR / 2.0, None).unwrap_err();
    assert_eq!(
        e,
        "Br 4800 Bd is above half the sample rate: resample up first (I/Q → Real)"
    );
    for sps in [2.000_01, 2.5] {
        let c = make(Kind::Gmsk { bt: 0.5 }, SR, sps, 1000, 1, None);
        let x = c.sig.samples.as_real().unwrap();
        let r = fsk::fsk_shape(x, (0, x.len()), SR, c.br, None);
        eprintln!(
            "shape at {sps} sps: {}",
            r.as_ref().map_or_else(|e| e.clone(), |s| s.label.clone())
        );
        assert!(r.is_ok(), "{r:?}");
    }
}
