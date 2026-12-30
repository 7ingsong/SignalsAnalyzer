//! P-11: PhasePlane on I/Q records with Br above Fd/2 (up to 0.8·Fd). Complex BPSK, QPSK
//! and OQPSK (RRC 0.35, Es/N0 20 dB) at Fs = 48 kHz with Br = 24000.256 and 30000 Bd lock
//! (clock and carrier), decode every bit and give the MER of the same symbols generated at
//! 96 kHz within 1 dB; Br, carrier and times stay in the record's units. A real record with
//! Br above Fd/2 is still refused. More seeds: `slow_p11t_iq_high_br.rs`.

mod p11t_common;
use p11t_common::*;
use sa_analysis::phaseplane::{self, MAX_BR_IQ};
use sa_core::{Selection, Signal};

fn cases() -> Vec<Case> {
    let mut v = Vec::new();
    for m in [Mod::Bpsk, Mod::Qpsk, Mod::Oqpsk] {
        for br in [24_000.256, 30_000.0] {
            v.push(Case::new(m, br, 7));
        }
    }
    v
}

#[test]
fn iq_br_above_half_fd_locks_like_96k() {
    let bad: Vec<String> = cases().iter().flat_map(check).collect();
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// The upsampling factor: none for a real input or 2+ samples per symbol, else at least 4
/// samples per symbol at the synchronizer.
#[test]
fn upsampling_factor() {
    assert_eq!(phaseplane::upsampling(48_000.0, 24_000.0, false), 1);
    assert_eq!(phaseplane::upsampling(48_000.0, 24_000.256, false), 3);
    assert_eq!(phaseplane::upsampling(48_000.0, 30_000.0, false), 3);
    assert_eq!(phaseplane::upsampling(48_000.0, 38_400.0, false), 4);
    assert_eq!(phaseplane::upsampling(48_000.0, 30_000.0, true), 1);
    assert_eq!(phaseplane::upsampling(48_000.0, 1_200.0, false), 1);
    let mut c = Case::new(Mod::Qpsk, 30_000.0, 3);
    c.nsym = 2000;
    let (s, _) = c.build(48_000.0);
    let r =
        phaseplane::demodulate(&s, &Selection::default(), &c.dp(), &sa_dsp::no_progress).unwrap();
    assert!((r.sps - 4.8).abs() < 1e-9, "sync sps {}", r.sps);
}

/// The limits: Br up to 0.8·Fd on I/Q (above: refused, the message names the limit and
/// I/Q), Br above Fd/2 on a real record refused (the message says I/Q does not help).
#[test]
fn limits_and_messages() {
    let sr = 48_000.0;
    let iq = Signal::new(
        sa_core::Samples::Complex(vec![sa_core::Complex32::new(0.0, 0.0); 48_000].into()),
        sr,
        "iq",
    );
    let real = Signal::new(sa_core::Samples::Real(vec![0.0; 48_000].into()), sr, "real");
    let mut dp = Case::new(Mod::Qpsk, 30_000.0, 1).dp();
    assert!(dp.check(&iq).is_ok());
    dp.br = MAX_BR_IQ * sr;
    assert!(dp.check(&iq).is_ok());
    dp.br = MAX_BR_IQ * sr + 1.0;
    let e = dp.check(&iq).unwrap_err();
    assert!(e.contains("38400") && e.contains("I/Q"), "{e}");
    dp.br = 24_000.0;
    assert!(dp.check(&real).is_ok());
    dp.br = 24_000.256;
    let e = dp.check(&real).unwrap_err();
    assert!(
        e.contains("above half the sample rate") && e.contains("real") && e.contains("I/Q"),
        "{e}"
    );
    let e = phaseplane::demodulate(&real, &Selection::default(), &dp, &sa_dsp::no_progress)
        .unwrap_err();
    assert!(e.to_string().contains("above half the sample rate"), "{e}");
    // A matched filter wider than the I/Q band warns (aliased band edges), no error.
    dp.br = 38_000.0;
    dp.rrc = Some(0.35);
    assert!(dp.check(&iq).is_ok());
    assert!(
        dp.warnings(&iq).iter().any(|w| w.contains("occupied band")),
        "{:?}",
        dp.warnings(&iq)
    );
    dp.br = 30_000.0;
    assert!(!dp.warnings(&iq).iter().any(|w| w.contains("occupied band")));
}

/// RRC off (the wide low-pass, cut to the I/Q band on the upsampled copy): QPSK at 30 000 Bd
/// still locks, decodes every bit and gives the MER of the 96 kHz reference within 1 dB.
#[test]
fn rrc_off_iq_br_above_half_fd() {
    let c = Case::new(Mod::Qpsk, 30_000.0, 9);
    let mut mers = Vec::new();
    for sr in [48_000.0, 96_000.0] {
        let (s, src) = c.build(sr);
        let mut dp = c.dp();
        dp.rrc = None;
        let r = demod(&s, &dp);
        let b = measure_ber(&r, &src, 1000, 1000);
        println!(
            "{sr}: MER {:.2} errors {}/{}",
            r.stats.mer_db, b.errors, b.bits
        );
        assert!(r.stats.carrier_locked && r.stats.clock_locked, "{sr}");
        assert!(b.bits >= 10_000 && b.errors == 0, "{sr}: {b:?}");
        mers.push(r.stats.mer_db);
    }
    assert!((mers[0] - mers[1]).abs() <= 1.0, "{mers:?}");
}

/// P-14: the RRC filter op takes Br up to 0.8·Fd on an I/Q record (Fd/2 on a real one) and
/// runs there.
#[test]
fn rrc_op_iq_br_above_half_fd() {
    use sa_analysis::ops::{OpKind, Operation};
    let sr = 48_000.0;
    let (iq, _) = Case::new(Mod::Qpsk, 30_000.0, 4).build(sr);
    let real = Signal::new(sa_core::Samples::Real(vec![0.1; 48_000].into()), sr, "real");
    let none = Selection::default();
    let op = |br: f64| {
        let mut o = Operation::new(OpKind::Rrc);
        o.params.br = Some(br);
        o.params.rrc = Some(0.35);
        o
    };
    assert!(op(30_000.0).check(&iq, &none).is_ok());
    assert!(op(38_400.0).check(&iq, &none).is_ok());
    let e = op(38_401.0).check(&iq, &none).unwrap_err();
    assert!(e.contains("38400") && e.contains("I/Q"), "{e}");
    assert!(op(24_000.0).check(&real, &none).is_ok());
    let e = op(24_001.0).check(&real, &none).unwrap_err();
    assert!(e.contains("24000") && e.contains("real"), "{e}");
    let d = op(30_000.0)
        .apply(
            &iq,
            &none,
            &sa_core::SignalParams::default(),
            &sa_dsp::no_progress,
        )
        .unwrap();
    assert_eq!(d.record.params["br"], 30_000.0);
    assert_eq!(d.signal.info.len, iq.info.len);
}
