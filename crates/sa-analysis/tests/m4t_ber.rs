//! M4 tester: BER and MER of the PhasePlane demodulator (P-10, P-14, P-20, P-21) against the
//! theoretical coherent Gray-coded curves, for BPSK / QPSK / PSK-8 / QAM-16 with matched RRC
//! α = 0.2 / 0.35 / 1.0, over an Es/N0 sweep. Requirement: implementation loss at BER 1e-3
//! within ~1 dB; MER ≈ Es/N0 (P-20) where the decisions are reliable.
//!
//! Run with `--nocapture` to see the tables.

mod m4t_common;
use m4t_common::*;

/// Es/N0 sweep around the theoretical BER 1e-3 point plus high-SNR points for MER.
fn sweep(m: Modu) -> Vec<f64> {
    let e3 = esn0_for(m, 1e-3).round();
    let mut v: Vec<f64> = (-3..=3).map(|d| e3 + f64::from(d)).collect();
    for hi in [20.0, 25.0] {
        if hi > e3 + 3.0 {
            v.push(hi);
        }
    }
    v
}

struct Row {
    esn0: f64,
    ber: f64,
    theory: f64,
    mer: f64,
    locked: bool,
    slips: usize,
}

fn curve(m: Modu, alpha: f64, nsym: usize, seed: u64) -> Vec<Row> {
    let mut rows = Vec::new();
    for e in sweep(m) {
        let mut sp = Spec::new(m, Some(e), seed);
        sp.alpha = Some(alpha);
        sp.nsym = nsym;
        let (s, src) = sp.build();
        let mut dp = m.dp(sp.fc, sp.br);
        dp.rrc = Some(alpha);
        let r = demod(&s, &dp);
        let b = measure_ber(&r, &src, 1000, 1000);
        rows.push(Row {
            esn0: e,
            ber: b.ber(),
            theory: ber_theory(m, e),
            mer: r.stats.mer_db,
            locked: r.stats.carrier_locked && r.stats.clock_locked,
            slips: b.slips,
        });
    }
    rows
}

fn print(m: Modu, alpha: f64, rows: &[Row]) {
    println!("\n{} α={alpha}", m.name());
    println!("Es/N0  BER        theory     MER    lock slips");
    for r in rows {
        println!(
            "{:5.1}  {:9.3e}  {:9.3e}  {:5.2}  {:4} {}",
            r.esn0, r.ber, r.theory, r.mer, r.locked, r.slips
        );
    }
}

fn check(m: Modu, alpha: f64, nsym: usize, seed: u64) -> (f64, f64) {
    let rows = curve(m, alpha, nsym, seed);
    print(m, alpha, &rows);
    let meas: Vec<(f64, f64)> = rows.iter().map(|r| (r.esn0, r.ber)).collect();
    let want = esn0_for(m, 1e-3);
    let got = crossing(&meas, 1e-3).unwrap_or(f64::INFINITY);
    let loss = got - want;
    println!("BER 1e-3 at {got:.2} dB, theory {want:.2} dB: loss {loss:.2} dB");
    // MER ≈ Es/N0 where decisions are reliable (Es/N0 ≥ 1e-3 point + 3 dB).
    let mut worst_mer = 0.0f64;
    for r in rows.iter().filter(|r| r.esn0 >= want + 3.0) {
        worst_mer = worst_mer.max((r.mer - r.esn0).abs());
        assert!(r.locked, "{} α={alpha} {}: not locked", m.name(), r.esn0);
        assert_eq!(r.slips, 0, "{} α={alpha} {}: slips", m.name(), r.esn0);
    }
    (loss, worst_mer)
}

fn run_all(alpha: f64) {
    let mut summary = Vec::new();
    for (m, nsym) in [
        (Modu::BPSK, 120_000),
        (Modu::QPSK, 60_000),
        (Modu::PSK8, 40_000),
        (Modu::QAM16, 30_000),
    ] {
        let (loss, mer) = check(m, alpha, nsym, 11);
        summary.push((m, loss, mer));
    }
    println!("\nα={alpha} summary: modulation, loss at 1e-3 (dB), max |MER − Es/N0| (dB)");
    for (m, l, e) in &summary {
        println!("  {:7} {l:5.2} {e:5.2}", m.name());
    }
    for (m, l, e) in summary {
        assert!(
            l <= 1.0,
            "{} α={alpha}: implementation loss {l:.2} dB > 1 dB",
            m.name()
        );
        assert!(
            l >= -0.5,
            "{} α={alpha}: better than theory by {l:.2} dB?",
            m.name()
        );
        assert!(e <= 1.0, "{} α={alpha}: |MER − Es/N0| {e:.2} dB", m.name());
    }
}

#[test]
fn ber_vs_theory_rrc_035() {
    run_all(0.35);
}

#[test]
fn ber_vs_theory_rrc_020() {
    run_all(0.2);
}

#[test]
fn ber_vs_theory_rrc_100() {
    run_all(1.0);
}

/// Complex (I/Q) input at a negative carrier: same BER as real input.
#[test]
fn ber_iq_input_qpsk_and_qam16() {
    for m in [Modu::QPSK, Modu::QAM16] {
        let e = esn0_for(m, 1e-3);
        let mut sp = Spec::new(m, Some(e.round()), 21);
        sp.complex = true;
        sp.fc = -1500.0;
        sp.nsym = 60_000;
        let (s, src) = sp.build();
        let r = demod(&s, &m.dp(sp.fc, sp.br));
        let b = measure_ber(&r, &src, 1000, 1000);
        let th = ber_theory(m, e.round());
        println!(
            "{} I/Q Es/N0 {:.0}: BER {:.3e} theory {:.3e} MER {:.2}",
            m.name(),
            e.round(),
            b.ber(),
            th,
            r.stats.mer_db
        );
        // Within 1 dB means the BER is below the theory at Es/N0 − 1 dB.
        assert!(b.ber() <= ber_theory(m, e.round() - 1.0), "{b:?}");
        assert_eq!(b.slips, 0);
    }
}
