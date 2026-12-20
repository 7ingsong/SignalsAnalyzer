//! Tester D-1 / D-2 (second suite, reduced set; the full set is `slow_d1tx_edges.rs`): the
//! FSK / MFSK dem at Br exactly Fd/2 and just above it (Fd/2 · 1.001), MFSK-8 at 1.7 … 2.5
//! samples per symbol, short fragments (300 symbols), the entered Br off by ±0.5 %, the same
//! record labelled 8 kHz and 100 MHz, the limit 0.6·Fd · 1.001 refused at every sample rate,
//! and an I/Q signal given straight to the dem above Fd/2 (refused, no panic). Criteria: those
//! of `d1t_common::judge` (truth and the record resampled ×4 at the same entered Br).

mod d1t_common;
mod d1tx_common;

use d1t_common::*;
use d1tx_common::*;
use sa_analysis::OpError;
use sa_analysis::fsk::{self, FskDemodParams};
use sa_core::{Complex32, Selection, Signal};
use sa_dsp::no_progress;

const SR: f64 = 9600.0;

/// Every kind of the matrix at Br = Fd/2 and Fd/2 · 1.001, entered Br exact and ±0.5 %, one
/// seed, clean, 2000 symbols (auto phase and the adopted phase).
#[test]
fn half_rate_and_just_above_reduced() {
    let f = half_rate(SR, &kinds(), &[31], &[None], 2000, &ERRS_HALF_PCT, "fast");
    assert_none(&f);
}

/// MFSK-8 h 0.1 (rectangular keying; tones ±0.35·Br) at 1.7, 2.0 and 2.5 samples per symbol,
/// entered Br exact and +0.5 %.
#[test]
fn mfsk8_below_three_sps_reduced() {
    let f = mfsk8(
        SR,
        0.1,
        &[1.7, 2.0, 2.5],
        &[41],
        &[None],
        2000,
        &[0.0, 5e-3],
        "fast",
    );
    assert_none(&f);
}

/// 300-symbol records (280 symbols selected) of CP-FSK-2 h 0.5 / h 1, GMSK B·T 0.5 and MFSK-4
/// h 0.3 at 1.8, 2.0 and 2.5 samples per symbol, entered Br exact and ±0.5 %
/// (`d1tx_common::judge_short`: drift ≤ 0.35 symbol, slips and decisions no worse than the
/// ×4 record).
#[test]
fn short_fragments_two_sps() {
    let f = short(
        SR,
        &[
            Kind::Fsk2 { h: 0.5 },
            Kind::Fsk2 { h: 1.0 },
            Kind::Gmsk { bt: 0.5 },
            Kind::Mfsk4 { h: 0.3 },
        ],
        &[1.8, 2.0, 2.5],
        &[51],
        300,
        &ERRS_HALF_PCT,
        "fast",
    );
    assert_none(&f);
}

/// Found by the seed sweep of `slow_d1tx_edges.rs`: a 300-symbol CP-FSK-2 h 1 record at 1.8
/// samples per symbol (seed 54), Br entered +0.5 %: the same record resampled ×4 tracks the
/// true Br (+5.8e-4, no slip, all symbols right); the dem must do no worse.
#[test]
fn short_fragment_fsk2_1p8_sps_br_high() {
    let f = short(
        SR,
        &[Kind::Fsk2 { h: 1.0 }],
        &[1.8],
        &[54],
        300,
        &[5e-3],
        "seed54",
    );
    assert_none(&f);
}

/// Found by `slow_d1tx_edges.rs`: C4FM at Fd/2 · 1.001 (1.998 samples per symbol, seed 302,
/// 4000 symbols, Es/N0 30 dB), Br entered +1.5 % (inside the ±2 % search): the same record
/// resampled ×4 tracks the true Br (−7e-6), locked, 99.8 % right, no slip; the dem must do no
/// worse (criteria of `d1t_common::judge`).
#[test]
fn c4fm_just_above_half_br_high_noisy() {
    let c = make(Kind::C4fm, SR, 2.0 / 1.001, 4000, 302, Some(30.0));
    let (f, _) = check_case_mirror_ok(&c, &inner(&c, 20.0), &[1.5e-2], "c4fm302");
    assert_none(&f);
}

/// The timing is scale-free: the same samples labelled 8 kHz and 100 MHz (GMSK B·T 0.5 at
/// Fd/2 · 1.001) give the same relative Br error, the same instants and the same symbols.
#[test]
fn same_record_at_8k_and_100m() {
    let mut out = Vec::new();
    let mut fails = Vec::new();
    for sr in [8000.0, 100e6] {
        let c = make(
            Kind::Gmsk { bt: 0.5 },
            sr,
            2.0 / 1.001,
            2000,
            61,
            Some(30.0),
        );
        let sel = inner(&c, 20.0);
        fails.extend(check_case(&c, &sel, &[0.0, 5e-3], &format!("sr {sr}")));
        let r = c.demod(&sel, &c.params(c.br * 1.005));
        out.push((br_rel_err(&c, &r), r.instants.clone(), r.symbols.clone()));
    }
    assert_none(&fails);
    let (a, b) = (&out[0], &out[1]);
    assert!(
        (a.0 - b.0).abs() < 1e-7,
        "relative Br error differs: {} vs {}",
        a.0,
        b.0
    );
    assert_eq!(a.1.len(), b.1.len(), "instant counts differ");
    let dmax =
        a.1.iter()
            .zip(&b.1)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max);
    assert!(dmax < 1e-3, "instants differ by up to {dmax} samples");
    assert_eq!(a.2, b.2, "symbols differ");
}

/// D-1 limit: Fd/2 and Fd/2 · 1.001 pass the check, 0.6·Fd · 1.001 is refused with the
/// message, at 8 kHz … 100 MHz; through `demodulate` the refusal comes before any work.
#[test]
fn limit_relative_steps() {
    for sr in [8000.0, 11_025.0, 48_000.0, 96_000.0, 2.4e6, 100e6] {
        for br in [0.5 * sr, 0.5005 * sr, 0.6 * sr] {
            assert!(
                FskDemodParams::new(br, 2, -1.0, 1.0).check(sr).is_ok(),
                "sr {sr}: Br {br} refused"
            );
        }
        let br = 0.6 * sr * 1.001;
        let e = FskDemodParams::new(br, 4, -1.0, 1.0).check(sr).unwrap_err();
        assert_eq!(
            e,
            format!("Br {br} Bd is above 0.6 × the sample rate: resample up first")
        );
    }
    // A long record (10 M samples): refused at once, not after the timing.
    let sig = Signal::new(vec![0.0f32; 10_000_000].into(), SR, "zeros");
    let t0 = std::time::Instant::now();
    let p = FskDemodParams::new(0.7 * SR, 2, -1.0, 1.0);
    match fsk::demodulate(&sig, &Selection::default(), &p, &no_progress) {
        Err(OpError::Invalid(m)) => assert!(m.contains("above 0.6 × the sample rate"), "{m}"),
        other => panic!("expected the refusal, got {:?}", other.map(|r| r.range)),
    }
    assert!(
        t0.elapsed().as_secs_f64() < 1.0,
        "refusal took {:?}",
        t0.elapsed()
    );
}

/// An I/Q signal given straight to the dem with a Br above Fd/2 is refused with the I/Q
/// message (a Br above 0.6·Fd: the Br message), no panic.
#[test]
fn iq_input_refused_above_half() {
    let x: Vec<Complex32> = (0..20_000)
        .map(|i| Complex32::from_polar(0.5, i as f32 * 0.7))
        .collect();
    let sig = Signal::new(x.into(), SR, "iq");
    let p = FskDemodParams::new(0.55 * SR, 2, -1000.0, 1000.0);
    match fsk::demodulate(&sig, &Selection::default(), &p, &no_progress) {
        Err(OpError::Invalid(m)) => assert_eq!(m, fsk::demod::IQ_INPUT_MSG),
        other => panic!("expected the I/Q refusal, got {:?}", other.map(|r| r.range)),
    }
    let p = FskDemodParams::new(0.61 * SR, 2, -1000.0, 1000.0);
    match fsk::demodulate(&sig, &Selection::default(), &p, &no_progress) {
        Err(OpError::Invalid(m)) => {
            assert!(
                m.contains("above 0.6 × the sample rate") || m == fsk::demod::IQ_INPUT_MSG,
                "{m}"
            )
        }
        other => panic!("expected a refusal, got {:?}", other.map(|r| r.range)),
    }
}
