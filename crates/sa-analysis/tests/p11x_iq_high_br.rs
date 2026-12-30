//! Tester, P-11 / P-14: PhasePlane on I/Q records with Br above Fd/2 (the upsampled
//! front-end below 2 samples per symbol), beyond the developer's `p11t_*` cases:
//! the limits at their exact boundaries; 8-PSK and QAM-16; carriers near the edge of the
//! complex band; the equalizer and the ISD corrector Auto; two passes / NonStop and a Run
//! segment (the V fragment ↔ symbols ↔ record samples mapping at L = 3 and 4); the quality
//! curve's blocks; the RRC op's response; extreme sample rates; edge cases (empty / short
//! fragments, silence, cancellation). More seeds, rates and carriers:
//! `slow_p11x_iq_high_br.rs`.

mod p11x_common;
use p11x_common::*;
use sa_analysis::isd::{IsdParams, IsdSession};
use sa_analysis::ops::{self, OpError, OpKind, Operation};
use sa_analysis::phaseplane::{self, MAX_BR_IQ, UPSAMPLE_BELOW_SPS, UPSAMPLED_MIN_SPS};
use sa_analysis::pp_quality::{self, QualityParams};
use sa_core::{Complex32, Samples, Selection, Signal};
use sa_dsp::no_progress;
use std::ops::ControlFlow;

fn iq_zeros(n: usize, sr: f64) -> Signal {
    Signal::new(
        Samples::Complex(vec![Complex32::new(0.0, 0.0); n].into()),
        sr,
        "iq0",
    )
}

fn real_zeros(n: usize, sr: f64) -> Signal {
    Signal::new(Samples::Real(vec![0.0; n].into()), sr, "real0")
}

/// The limits at their boundaries: I/Q up to exactly 0.8·Fd (the next representable Br above
/// refused), real up to exactly Fd/2 (just above refused), at several sample rates; the
/// upsampling factor at the boundaries (exactly 2 samples per symbol: none; 1.99: 3; 1.5: 3;
/// 1.25: 4) and the loops' samples per symbol ≥ 4 whenever it upsamples.
#[test]
fn limits_at_the_exact_boundaries() {
    for sr in [8_000.0, 48_000.0, 192_000.0, 2.4e6, 1e8] {
        let iq = iq_zeros(64, sr);
        let real = real_zeros(64, sr);
        let mut dp = Modu::QPSK.dp(0.0, sr / 2.0);
        assert!(dp.check(&iq).is_ok(), "{sr}: I/Q at Fd/2");
        assert!(dp.check(&real).is_ok(), "{sr}: real at Fd/2");
        dp.br = f64::from_bits((sr / 2.0).to_bits() + 1);
        assert!(dp.check(&iq).is_ok(), "{sr}: I/Q just above Fd/2");
        let e = dp.check(&real).unwrap_err();
        assert!(e.contains("real record") && e.contains("I/Q"), "{sr}: {e}");
        dp.br = 2.0 * sr / 3.0;
        assert!(dp.check(&iq).is_ok(), "{sr}: I/Q at 2·Fd/3");
        assert!(dp.check(&real).is_err(), "{sr}: real at 2·Fd/3");
        dp.br = MAX_BR_IQ * sr;
        assert!(dp.check(&iq).is_ok(), "{sr}: I/Q at 0.8·Fd");
        dp.br = f64::from_bits((MAX_BR_IQ * sr).to_bits() + 1);
        let e = dp.check(&iq).unwrap_err();
        assert!(e.contains("limit for an I/Q record"), "{sr}: {e}");
        dp.br = sr;
        assert!(dp.check(&iq).is_err(), "{sr}: I/Q at Fd");
    }
    let sr = 48_000.0;
    let up = |br: f64| phaseplane::upsampling(sr, br, false);
    assert_eq!(
        up(24_000.0),
        1,
        "exactly 2 samples per symbol: the path of before"
    );
    assert_eq!(up(sr / 1.99), 3);
    assert_eq!(up(32_000.0), 3);
    assert_eq!(up(38_400.0), 4);
    assert_eq!(phaseplane::upsampling(sr, 38_400.0, true), 1, "real: never");
    for k in 0..=200 {
        let br = sr / 2.0 + k as f64 * (MAX_BR_IQ * sr - sr / 2.0) / 200.0;
        let l = up(br);
        let sps = sr / br;
        if sps >= UPSAMPLE_BELOW_SPS {
            assert_eq!(l, 1, "Br {br}");
        } else {
            assert!(
                l as f64 * sps >= UPSAMPLED_MIN_SPS - 1e-9
                    && (l - 1) as f64 * sps < UPSAMPLED_MIN_SPS,
                "Br {br}: L {l} (the smallest with L·sps ≥ 4)"
            );
        }
        let fe = phaseplane::FrontEnd::for_input(sr, 0.0, br, Some(0.2), false);
        assert_eq!(fe.upsampling(), l, "Br {br}");
        assert!(fe.sps() >= 2.0 - 1e-9, "Br {br}: {} at the loops", fe.sps());
        if l > 1 {
            assert!(fe.sps() >= 4.0 - 1e-9, "Br {br}: {} at the loops", fe.sps());
        }
        assert_eq!(fe.out_len((0, 4801)), (4801 * l).div_ceil(fe.decimation()));
    }
}

/// The same limits through the ISD corrector and the quality curve: real records above Fd/2
/// refused with the reason, I/Q accepted up to 0.8·Fd, refused above.
#[test]
fn isd_and_quality_curve_limits() {
    let sr = 48_000.0;
    let (iq, _) = Case::new(Modu::QPSK, 30_000.0, 2).build(sr);
    let mut c = Case::new(Modu::QPSK, 12_000.0, 2);
    c.complex = false;
    c.fc = 12_000.0;
    let (real, _) = c.build(sr);
    let isd = |br: f64| IsdParams {
        carrier: 600.0,
        br,
        training: 2000,
        ..IsdParams::default()
    };
    let sel = Selection::default();
    assert!(IsdSession::new(&iq, &sel, &isd(30_000.0), &no_progress).is_ok());
    assert!(IsdSession::new(&iq, &sel, &isd(38_400.0), &no_progress).is_ok());
    match IsdSession::new(&iq, &sel, &isd(38_401.0), &no_progress) {
        Err(OpError::Invalid(e)) => assert!(e.contains("38400"), "{e}"),
        other => panic!("I/Q 38401 Bd: {:?}", other.err()),
    }
    match IsdSession::new(&real, &sel, &isd(24_001.0), &no_progress) {
        Err(OpError::Invalid(e)) => assert!(e.contains("real record"), "{e}"),
        other => panic!("real 24001 Bd: {:?}", other.err()),
    }
    let q = |br: f64| QualityParams {
        demod: Modu::QPSK.dp(600.0, br),
        block_symbols: 512,
    };
    assert!(pp_quality::compute(&iq, &sel, &q(30_000.0), &no_progress).is_ok());
    assert!(pp_quality::compute(&iq, &sel, &q(38_401.0), &no_progress).is_err());
    assert!(pp_quality::compute(&real, &sel, &q(24_001.0), &no_progress).is_err());
}

/// Demodulation at the boundaries: exactly Fd/2 (2 samples per symbol, no upsampling), just
/// above (1.99, L = 3), 2·Fd/3 (L = 3) and 0.8·Fd (L = 4, α 0.2 so that the band fits): QPSK
/// locks, decodes every bit and matches the 96 kHz reference within 1 dB.
#[test]
fn qpsk_at_the_boundary_rates() {
    let mut bad = Vec::new();
    for (br, alpha) in [
        (24_000.0, 0.35),
        (SR / 1.99, 0.35),
        (32_000.0, 0.35),
        (38_400.0, 0.2),
    ] {
        let mut c = Case::new(Modu::QPSK, br, 21);
        c.alpha = alpha;
        c.nsym = 8000;
        bad.extend(golden(&c, 0.0, 1.0).0);
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// 8-PSK and QAM-16 below 2 samples per symbol (Br 30 000 Bd at 48 kHz, L = 3): lock, every
/// bit, MER within 1 dB of the 96 kHz reference.
#[test]
fn psk8_and_qam16_below_two_samples_per_symbol() {
    let mut bad = Vec::new();
    for m in [Modu::PSK8, Modu::QAM16] {
        let mut c = Case::new(m, 30_000.0, 31);
        c.esn0 = if m == Modu::QAM16 { 27.0 } else { 24.0 };
        bad.extend(golden(&c, 0.0, 1.0).0);
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// Carriers near the edge of the complex band: QPSK at 30 000 Bd (α 0.35, occupied band
/// 40 500 Hz) at ±(room − 250 Hz) = ±3500 Hz, its band edge 250 Hz inside ±Fd/2.
#[test]
fn carriers_near_the_band_edge() {
    let mut bad = Vec::new();
    for sign in [1.0, -1.0] {
        let mut c = Case::new(Modu::QPSK, 30_000.0, 41);
        c.fc = sign * (room(SR, c.br, c.alpha) - 250.0);
        bad.extend(golden(&c, 0.0, 1.0).0);
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// The equalizer below 2 samples per symbol: QPSK at 30 000 Bd through a 1-symbol echo of
/// −8 dB with the equalizer on locks, decodes every bit after convergence and gives the MER
/// of the 96 kHz reference within 1 dB; and the equalizer lifts the MER over its own
/// "before" value.
#[test]
fn equalizer_below_two_samples_per_symbol() {
    let mut c = Case::new(Modu::QPSK, 30_000.0, 51);
    c.channel = echo();
    c.eq = true;
    c.nsym = 12_000;
    let (bad, lo, _) = golden(&c, 0.0, 1.0);
    assert!(bad.is_empty(), "{}", bad.join("\n"));
    let o = run_at(&c, SR, 3000);
    let eq = o.result.eq.expect("an equalizer report");
    println!("{eq:?}");
    let mut off = c.clone();
    off.eq = false;
    let plain = run_at(&off, SR, 3000);
    println!("without the equalizer: MER {:.2}, with: {lo:.2}", plain.mer);
    assert!(lo > plain.mer + 3.0, "eq {lo:.2} vs off {:.2}", plain.mer);
}

/// The ISD corrector Auto below 2 samples per symbol: QPSK at 30 000 Bd through the echo: the
/// MER rises by at least 3 dB, ends within 1.5 dB of the same run at 96 kHz, the corrected
/// document runs at 8 samples per measured symbol (≈ 240 kHz, in the record's Br) and
/// demodulates locked with a MER near the corrector's.
#[test]
fn isd_corrector_auto_below_two_samples_per_symbol() {
    let mut c = Case::new(Modu::QPSK, 30_000.0, 61);
    c.channel = echo();
    c.nsym = 10_000;
    let lo = isd_at(&c, SR, 8);
    let hi = isd_at(&c, 2.0 * SR, 8);
    println!("48k {lo:?}\n96k {hi:?}");
    assert!(lo.after > lo.before + 3.0, "48k: {lo:?}");
    assert!(
        (lo.after - hi.after).abs() <= 1.5,
        "48k {lo:?} vs 96k {hi:?}"
    );
    assert!((lo.doc_sr / (8.0 * c.br) - 1.0).abs() < 1e-3, "{lo:?}");
    assert!(
        lo.doc_locked && (lo.doc_mer - lo.after).abs() <= 2.0,
        "{lo:?}"
    );
}

/// Two passes: Continuous and NonStop (loops reset per pass) below 2 samples per symbol at
/// L = 3 and L = 4: two passes of about Br·T symbols each, both mapped onto the demodulated
/// range (pass 2 starts at its first sample, `samples_per_symbol` = Fd/Br), and every bit of
/// pass 2 decoded.
#[test]
fn two_passes_and_nonstop() {
    let mut bad = Vec::new();
    for (br, alpha) in [(30_000.0, 0.35), (38_400.0, 0.2)] {
        let mut c = Case::new(Modu::QPSK, br, 71);
        c.alpha = alpha;
        c.nsym = 6000;
        let (s, src) = c.build(SR);
        for non_stop in [false, true] {
            let mut dp = c.dp();
            dp.passes = 2;
            dp.non_stop = non_stop;
            let r = demod(&s, &dp);
            let tag = format!("Br {br} NonStop {non_stop}");
            let n = r.symbols.len();
            let p1 = r.pass_starts.get(1).copied().unwrap_or(0);
            println!(
                "{tag}: {n} symbols, pass starts {:?}, sps {:.4}, MER {:.2}",
                r.pass_starts,
                r.samples_per_symbol(SR),
                r.stats.mer_db
            );
            if r.pass_starts.len() != 2 || p1.abs_diff(n - p1) > 2 {
                bad.push(format!("{tag}: passes {:?} of {n}", r.pass_starts));
                continue;
            }
            let want = (r.range.1 - r.range.0) as f64 * br / SR;
            if (p1 as f64 / want - 1.0).abs() > 2e-3 {
                bad.push(format!("{tag}: {p1} symbols per pass, want ≈ {want:.0}"));
            }
            if (r.samples_per_symbol(SR) / (SR / br) - 1.0).abs() > 2e-3 {
                bad.push(format!(
                    "{tag}: {} samples per symbol",
                    r.samples_per_symbol(SR)
                ));
            }
            if r.sample_of(p1, SR) != r.range.0 || r.sample_of(0, SR) != r.range.0 {
                bad.push(format!("{tag}: pass 2 starts at {}", r.sample_of(p1, SR)));
            }
            if r.sample_of(n, SR).abs_diff(r.range.1) > 2 {
                bad.push(format!(
                    "{tag}: end at {} of {:?}",
                    r.sample_of(n, SR),
                    r.range
                ));
            }
            let mut r2 = r.clone();
            r2.symbols = r.symbols[p1..].to_vec();
            let b = measure_ber(&r2, &src, 500, 500);
            if b.bits < 4000 || b.errors > 0 {
                bad.push(format!("{tag}: pass 2 {} errors in {}", b.errors, b.bits));
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// A Run segment / V fragment below 2 samples per symbol at L = 3 and 4: the demodulated
/// range is the fragment, the number of symbols is its length·Br/Fd, and the symbols are the
/// source symbols of that stretch — the alignment against the source moves by `a·Br/Fd`
/// symbols from the whole record's (±1), i.e. sample ↔ symbol ↔ time are in the record's
/// units. `sample_of` / `segment_of` map the stored symbols back into the fragment.
#[test]
fn run_segment_maps_to_the_record() {
    let mut bad = Vec::new();
    for (br, alpha) in [(SR / 1.99, 0.35), (30_000.0, 0.35), (38_400.0, 0.2)] {
        let mut c = Case::new(Modu::QPSK, br, 81);
        c.alpha = alpha;
        c.nsym = 14_000;
        let (s, src) = c.build(SR);
        let tag = format!("Br {br:.1} (L {})", phaseplane::upsampling(SR, br, false));
        let full = demod(&s, &c.dp());
        let bf = measure_ber(&full, &src, 500, 500);
        let (a, b) = (7_001usize, s.info.len - 2_001);
        let r = phaseplane::demodulate(
            &s,
            &Selection::default().with_time(a, b),
            &c.dp(),
            &no_progress,
        )
        .unwrap();
        let shift = a as f64 * br / SR;
        let bs = measure_ber_at(
            &r,
            &src,
            300,
            300,
            (bf.offset as f64 + shift).round() as i64,
        );
        let n = r.symbols.len();
        println!(
            "{tag}: range {:?}, {n} symbols, full offset {} → segment {} (want +{shift:.1}), \
             errors {}/{}",
            r.range, bf.offset, bs.offset, bs.errors, bs.bits
        );
        if r.range != (a, b) {
            bad.push(format!("{tag}: range {:?}", r.range));
        }
        let want = (b - a) as f64 * br / SR;
        if (n as f64 - want).abs() > 3.0 {
            bad.push(format!("{tag}: {n} symbols, want ≈ {want:.1}"));
        }
        if (bs.offset as f64 - bf.offset as f64 - shift).abs() > 1.5 {
            bad.push(format!(
                "{tag}: segment aligned at {} vs whole {} + {shift:.1}",
                bs.offset, bf.offset
            ));
        }
        if bs.errors > 0 || bs.bits < 2 * (n - 1000) || bf.errors > 0 {
            bad.push(format!("{tag}: errors {} / {}", bs.errors, bf.errors));
        }
        for k in [0, 1, 100, n / 2, n - 1, n] {
            let want = a as f64 + k as f64 * SR / br;
            let got = r.sample_of(k, SR) as f64;
            if (got - want.min(b as f64)).abs() > 1.0 + 1e-3 * k as f64 {
                bad.push(format!("{tag}: sample_of({k}) {got}, want {want:.1}"));
            }
        }
        let (s0, s1) = r.segment_of((100, 600), SR);
        let want = (500.0 * SR / br).round() as usize;
        if s1 - s0 != want && (s1 - s0).abs_diff(want) > 1 {
            bad.push(format!(
                "{tag}: segment_of 500 symbols = {} samples",
                s1 - s0
            ));
        }
        if r.segment_of((0, n), SR) != (a, b) && r.segment_of((0, n), SR).1.abs_diff(b) > 2 {
            bad.push(format!(
                "{tag}: segment_of all {:?}",
                r.segment_of((0, n), SR)
            ));
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// The quality curve below 2 samples per symbol: the blocks are in record samples (exactly
/// half the 96 kHz reference's bounds), cover the range without gaps, and every block's S/N
/// agrees with the reference's within 1.5 dB (mean within 0.5 dB) and with Es/N0 within 2 dB.
#[test]
fn quality_curve_blocks_in_record_units() {
    let mut c = Case::new(Modu::QPSK, 30_000.0, 91);
    c.nsym = 8000;
    let curve = |sr: f64| {
        let (s, _) = c.build(sr);
        let mut dp = c.dp();
        dp.pll = phaseplane::PllSpeed::Fast;
        pp_quality::compute(
            &s,
            &Selection::default(),
            &QualityParams {
                demod: dp,
                block_symbols: 1000,
            },
            &no_progress,
        )
        .unwrap()
    };
    let lo = curve(SR);
    let hi = curve(2.0 * SR);
    let db = |q: &pp_quality::QualityCurve| q.blocks.iter().map(|b| b.db).collect::<Vec<_>>();
    println!("48k {:.2?}\n96k {:.2?}", db(&lo), db(&hi));
    assert_eq!(lo.blocks.len(), hi.blocks.len());
    assert!(lo.blocks.len() >= 6, "{} blocks", lo.blocks.len());
    assert_eq!(lo.blocks[0].start, lo.range.0);
    assert_eq!(lo.blocks.last().unwrap().end, lo.range.1);
    let mut sum = 0.0;
    for (i, (a, b)) in lo.blocks.iter().zip(&hi.blocks).enumerate() {
        if i > 0 {
            assert_eq!(a.start, lo.blocks[i - 1].end, "block {i}: gap");
        }
        assert!(
            (2 * a.start).abs_diff(b.start) <= 2 && (2 * a.end).abs_diff(b.end) <= 2,
            "block {i}: {:?} vs {:?}",
            (a.start, a.end),
            (b.start, b.end)
        );
        assert!(
            a.carrier_locked && a.clock_locked && !a.floor,
            "block {i}: {a:?}"
        );
        assert!(
            (a.db - b.db).abs() <= 1.5,
            "block {i}: {} vs {}",
            a.db,
            b.db
        );
        assert!((a.db - c.esn0).abs() <= 2.0, "block {i}: {}", a.db);
        sum += a.db - b.db;
    }
    assert!(
        (sum / lo.blocks.len() as f64).abs() <= 0.5,
        "mean difference"
    );
}

/// P-14, the RRC filter op on an I/Q record at Br 30 000 Bd (α 0.35, 1.6 samples per
/// symbol): its response (the op applied to a unit impulse, DTFT of the output) is flat
/// within 0.5 dB up to (1 − α)·Br/2 = 9750 Hz, −3 dB ± 0.5 dB at Br/2 (the RRC's |H|² is
/// 1/2 there), and at least 30 dB down from (1 + α)·Br/2 + 500 Hz to Fd/2; it is the same at
/// ±f (real taps). Exactly at (1 + α)·Br = Fd no fold warning; just above, the warning.
#[test]
fn rrc_op_response_below_two_samples_per_symbol() {
    let sr = SR;
    let br = 30_000.0;
    let n = 8192;
    let mut x = vec![Complex32::new(0.0, 0.0); n];
    x[n / 2] = Complex32::new(1.0, 0.0);
    let sig = Signal::new(Samples::Complex(x.into()), sr, "impulse");
    let mut op = Operation::new(OpKind::Rrc);
    op.params.br = Some(br);
    op.params.rrc = Some(0.35);
    let d = op
        .apply(
            &sig,
            &Selection::default(),
            &sa_core::SignalParams::default(),
            &no_progress,
        )
        .unwrap();
    assert_eq!(d.signal.info.sample_rate, sr);
    let Samples::Complex(y) = &d.signal.samples else {
        panic!("I/Q in, I/Q out")
    };
    let h = |f: f64| {
        let w = -std::f64::consts::TAU * f / sr;
        let (mut re, mut im) = (0.0, 0.0);
        for (k, v) in y.iter().enumerate() {
            let (s, c) = (w * k as f64).sin_cos();
            re += f64::from(v.re) * c - f64::from(v.im) * s;
            im += f64::from(v.re) * s + f64::from(v.im) * c;
        }
        10.0 * (re * re + im * im).log10()
    };
    let h0 = h(0.0);
    let mut worst_pass = 0.0f64;
    let mut worst_stop = f64::NEG_INFINITY;
    for k in 0..=200 {
        let f = 9_750.0 * k as f64 / 200.0;
        for g in [f, -f] {
            worst_pass = worst_pass.max((h(g) - h0).abs());
        }
        let f = 20_750.0 + (24_000.0 - 20_750.0) * k as f64 / 200.0;
        for g in [f, -f] {
            worst_stop = worst_stop.max(h(g) - h0);
        }
    }
    let edge = [h(15_000.0) - h0, h(-15_000.0) - h0];
    println!("pass ±{worst_pass:.3} dB, Br/2 {edge:.2?} dB, stop max {worst_stop:.1} dB");
    assert!(worst_pass <= 0.5, "pass band ±{worst_pass} dB");
    assert!(
        edge.iter().all(|e| (e + 3.01).abs() <= 0.5),
        "at ±Br/2: {edge:?}"
    );
    assert!(worst_stop <= -30.0, "stop band {worst_stop} dB");
    // The fold warning at its boundary.
    assert!(
        ops::rrc_fold_warning(48_000.0, 38_400.0, 0.25).is_none(),
        "band = Fd"
    );
    let w = ops::rrc_fold_warning(48_000.0, 38_400.0, 0.26).expect("band > Fd");
    assert!(w.contains("folds") && w.contains("0.25"), "{w}");
    assert!(
        ops::rrc_fold_warning(48_000.0, 24_000.0, 1.0).is_none(),
        "band = Fd"
    );
}

/// Extreme sample rates on the upsampled path: 8 kHz I/Q at 6000 Bd (L = 3) and 100 MHz I/Q
/// at 70 MBd (L = 3, 1.43 samples per symbol), QPSK: lock, every bit, Br and carrier in the
/// record's units.
#[test]
fn extreme_sample_rates() {
    let mut bad = Vec::new();
    for (sr, br, fc) in [(8_000.0, 6_000.0, 150.0), (1e8, 7e7, 1.5e6)] {
        let mut c = Case::new(Modu::QPSK, br, 101);
        c.fc = fc;
        c.nsym = 6000;
        let o = run_at(&c, sr, 1000);
        let tag = format!("{sr} Hz, Br {br}");
        println!(
            "{tag}: MER {:.2} lock {} errors {}/{} Br {} Fc {}",
            o.mer, o.locked, o.ber.errors, o.ber.bits, o.final_br, o.final_carrier
        );
        if !o.locked || o.ber.errors > 0 || o.ber.bits < 8000 {
            bad.push(format!("{tag}: {o:?}", o = (o.locked, o.ber)));
        }
        if (o.final_br / br - 1.0).abs() > 1e-4 || (o.final_carrier - fc).abs() > 1e-3 * br {
            bad.push(format!("{tag}: Br {} Fc {}", o.final_br, o.final_carrier));
        }
        if (o.mer - c.esn0).abs() > 2.0 {
            bad.push(format!("{tag}: MER {}", o.mer));
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// Edge cases on the upsampled path (I/Q, Br 30 000 Bd at 48 kHz): an empty V fragment, a
/// fragment of a few samples, a fragment touching the end of the record, a record of 3
/// samples, digital silence (no lock, no panic, the MER at the floor) and a cancelled run
/// (single pass, two passes, ISD corrector, quality curve) — errors or empty results, never
/// a panic or a hang.
#[test]
fn edge_cases_upsampled_path() {
    let mut c = Case::new(Modu::QPSK, 30_000.0, 111);
    c.nsym = 4000;
    let (s, src) = c.build(SR);
    let len = s.info.len;
    let dp = c.dp();
    // An empty V fragment is the whole record (as everywhere).
    let r = phaseplane::demodulate(
        &s,
        &Selection::default().with_time(1000, 1000),
        &dp,
        &no_progress,
    )
    .unwrap();
    assert_eq!(r.range, (0, len));
    for (a, b) in [(1000, 1003), (0, 1), (len - 1, len)] {
        let r =
            phaseplane::demodulate(&s, &Selection::default().with_time(a, b), &dp, &no_progress);
        if let Ok(r) = &r {
            assert!(
                r.symbols.len() <= 3,
                "{a}..{b}: {} symbols",
                r.symbols.len()
            );
            assert!(r.sample_of(r.symbols.len(), SR) <= len);
        }
    }
    // The end of the record.
    let a = len - 3000;
    let r = phaseplane::demodulate(
        &s,
        &Selection::default().with_time(a, len),
        &dp,
        &no_progress,
    )
    .unwrap();
    assert_eq!(r.range, (a, len));
    let n = r.symbols.len();
    assert!(
        (n as f64 - 3000.0 * c.br / SR).abs() <= 3.0,
        "{n} symbols at the end"
    );
    assert!(r.sample_of(n, SR) <= len && r.sample_of(n, SR) + 2 >= len);
    let b = measure_ber_at(&r, &src, 200, 200, (a as f64 * c.br / SR).round() as i64);
    assert_eq!(b.errors, 0, "{b:?}");
    // Tiny record and silence.
    let _ = phaseplane::demodulate(&iq_zeros(3, SR), &Selection::default(), &dp, &no_progress);
    let r = demod(&iq_zeros(48_000, SR), &dp);
    assert!(!r.stats.carrier_locked, "silence locked");
    assert!(r.stats.mer_floor || !r.stats.mer_db.is_finite() || r.stats.mer_db < 5.0);
    // Cancellation at once and part-way.
    let stop_now = |_: f32| ControlFlow::Break(());
    let calls = std::sync::atomic::AtomicUsize::new(0);
    let stop_later = |_: f32| {
        if calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 2 {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    };
    let mut dp2 = dp;
    dp2.passes = 2;
    for p in [&dp, &dp2] {
        let e = phaseplane::demodulate(&s, &Selection::default(), p, &stop_now).unwrap_err();
        assert!(matches!(e, OpError::Cancelled), "{e:?}");
    }
    let mut long = c.clone();
    long.nsym = 60_000;
    let (ls, _) = long.build(SR);
    calls.store(0, std::sync::atomic::Ordering::Relaxed);
    let e = phaseplane::demodulate(&ls, &Selection::default(), &dp2, &stop_later).unwrap_err();
    assert!(matches!(e, OpError::Cancelled), "{e:?}");
    let ip = IsdParams {
        carrier: c.fc,
        br: c.br,
        training: 2000,
        ..IsdParams::default()
    };
    assert!(matches!(
        IsdSession::new(&s, &Selection::default(), &ip, &stop_now),
        Err(OpError::Cancelled)
    ));
    let q = QualityParams {
        demod: dp,
        block_symbols: 256,
    };
    assert!(matches!(
        pp_quality::compute(&s, &Selection::default(), &q, &stop_now),
        Err(OpError::Cancelled)
    ));
}

/// The real-record path is unchanged below its limit: a real record never upsamples, and a
/// real QPSK at 3 samples per symbol (Br 16 000 Bd at 48 kHz, carrier 12 kHz: the band
/// 1200…22 800 Hz) still locks and decodes every bit.
#[test]
fn real_record_near_its_limit() {
    let mut c = Case::new(Modu::QPSK, 16_000.0, 121);
    c.complex = false;
    c.fc = 12_000.0;
    c.nsym = 6000;
    let o = run_at(&c, SR, 1000);
    println!(
        "real: MER {:.2} lock {} {:?} sync sps {}",
        o.mer, o.locked, o.ber, o.sync_sps
    );
    assert!(o.locked && o.ber.errors == 0 && o.ber.bits >= 8000);
    let fe = phaseplane::FrontEnd::for_input(SR, 12_000.0, 24_000.0, Some(0.35), true);
    assert_eq!(fe.upsampling(), 1);
}
