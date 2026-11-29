//! M4 tester: the PhasePlane lock indicators (P-20) must not report lock on noise only, on a
//! wrong n-Ary, or with Br off by 5 %; when they do report lock the bits must be right.

mod m4t_common;
use m4t_common::*;
use sa_analysis::phaseplane::{ConstellationKind, PllSpeed};
use sa_core::Signal;

fn noise(complex: bool, seed: u64) -> Signal {
    Signal::new(
        sa_gen::white_noise(80_000, 0.1, complex, seed),
        8000.0,
        "noise",
    )
}

#[test]
fn noise_only_never_locks() {
    let mut rows = Vec::new();
    for complex in [false, true] {
        for m in [
            Modu::BPSK,
            Modu::QPSK,
            Modu::PSK8,
            Modu::PSK16,
            Modu::QAM16,
            Modu::QAM64,
        ] {
            for pll in PllSpeed::ALL {
                for seed in [1u64, 2, 3] {
                    let s = noise(complex, seed);
                    let mut dp = m.dp(if complex { 300.0 } else { 1800.0 }, 1200.0);
                    dp.pll = pll;
                    let r = demod(&s, &dp);
                    let st = r.stats;
                    rows.push((complex, m, pll, seed, st));
                }
            }
        }
    }
    let mut bad = Vec::new();
    let (mut max_lock, mut max_mer, mut max_clk) = (f64::MIN, f64::MIN, f64::MIN);
    for (complex, m, pll, seed, st) in &rows {
        max_lock = max_lock.max(st.carrier_lock);
        max_mer = max_mer.max(st.mer_db);
        max_clk = max_clk.max(st.clock_lock_db);
        if st.carrier_locked || st.clock_locked || st.mer_db >= 10.0 {
            bad.push(format!(
                "{} {} {pll:?} seed {seed}: carrier {} ({:.2}) clock {} ({:.2} dB) MER {:.2}",
                if *complex { "I/Q" } else { "real" },
                m.name(),
                st.carrier_locked,
                st.carrier_lock,
                st.clock_locked,
                st.clock_lock_db,
                st.mer_db
            ));
        }
    }
    println!(
        "noise only, {} runs: max carrier metric {max_lock:.3}, max clock metric {max_clk:.2} dB, max MER {max_mer:.2} dB",
        rows.len()
    );
    assert!(
        bad.is_empty(),
        "{} false locks:\n{}",
        bad.len(),
        bad.join("\n")
    );
}

/// Wrong n-Ary: the signal is not a subset of the assumed constellation.
#[test]
fn wrong_n_ary_does_not_lock() {
    let cases = [
        (Modu::QPSK, Modu::BPSK),
        (Modu::PSK8, Modu::QPSK),
        (Modu::PSK8, Modu::BPSK),
        (Modu::PSK16, Modu::PSK8),
        (Modu::QAM16, Modu::BPSK),
        (Modu::QAM16, Modu::QPSK),
        (Modu::QAM64, Modu::QPSK),
        // Not included: PSK-8 as QAM-16 — the 8 PSK points are within 4° of QAM-16's 8 edge
        // points (radius 1 at ±18.4°, ±71.6°…), so a lock with MER ≈ 19 dB is geometry.
    ];
    let mut bad = Vec::new();
    for (sent, assumed) in cases {
        let mut sp = Spec::new(sent, Some(25.0), 41);
        sp.nsym = 8000;
        let (s, _) = sp.build();
        let r = demod(&s, &assumed.dp(sp.fc, sp.br));
        let st = r.stats;
        println!(
            "sent {:7} assumed {:7}: carrier {} ({:.2}) clock {} MER {:.2}",
            sent.name(),
            assumed.name(),
            st.carrier_locked,
            st.carrier_lock,
            st.clock_locked,
            st.mer_db
        );
        if st.carrier_locked {
            bad.push(format!("{} as {}: {st:?}", sent.name(), assumed.name()));
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// The signal is a subset of the assumed constellation: lock is correct here and the
/// decisions must map back to the source.
#[test]
fn subset_constellation_locks_correctly() {
    for (sent, assumed) in [
        (Modu::QPSK, Modu::PSK8),
        (Modu::BPSK, Modu::QPSK),
        (Modu::BPSK, Modu::PSK8),
    ] {
        let mut sp = Spec::new(sent, Some(20.0), 42);
        sp.nsym = 6000;
        let (s, _) = sp.build();
        let r = demod(&s, &assumed.dp(sp.fc, sp.br));
        println!(
            "sent {:7} assumed {:7}: carrier {} MER {:.2}",
            sent.name(),
            assumed.name(),
            r.stats.carrier_locked,
            r.stats.mer_db
        );
        assert!(r.stats.carrier_locked, "{:?}", r.stats);
        // All decisions on `n_sent` points of the assumed constellation.
        let mut used: Vec<u8> = r.symbols[1000..].iter().map(|s| s.index).collect();
        used.sort_unstable();
        used.dedup();
        assert_eq!(used.len(), sent.n as usize, "{used:?}");
    }
}

/// Br off by ±5 % (and ±2 %): must either not report lock, or really be locked.
#[test]
fn br_off_by_5_percent() {
    let mut bad = Vec::new();
    for m in [Modu::BPSK, Modu::QPSK, Modu::PSK8, Modu::QAM16] {
        let mut sp = Spec::new(m, Some(esn0_for(m, 1e-3) + 7.0), 43);
        sp.nsym = 8000;
        let (s, src) = sp.build();
        for pct in [-5.0, -2.0, 2.0, 5.0] {
            let br = sp.br * (1.0 + pct / 100.0);
            let r = demod(&s, &m.dp(sp.fc, br));
            let st = r.stats;
            let b = measure_ber(&r, &src, 2000, 500);
            let locked = st.carrier_locked && st.clock_locked;
            println!(
                "{:7} Br {pct:+}%: carrier {} ({:.2}) clock {} ({:.2} dB) MER {:.2} BER {:.2e} final Br {:.2}",
                m.name(),
                st.carrier_locked,
                st.carrier_lock,
                st.clock_locked,
                st.clock_lock_db,
                st.mer_db,
                b.ber(),
                st.final_br
            );
            if locked && (b.ber().is_nan() || b.ber() >= 0.02) {
                bad.push(format!(
                    "{} Br {pct:+}%: locked but BER {:.3}",
                    m.name(),
                    b.ber()
                ));
            }
            // With a wrong clock the carrier may truly be locked (e.g. BPSK: the ISI stays on
            // the real axis); then the carrier estimate must be right.
            if st.carrier_locked && (st.final_carrier_hz - sp.fc).abs() > 2.0 {
                bad.push(format!(
                    "{} Br {pct:+}%: carrier locked at {:+.1} Hz from the true carrier",
                    m.name(),
                    st.final_carrier_hz - sp.fc
                ));
            }
            if pct.abs() >= 5.0 && locked {
                bad.push(format!("{} Br {pct:+}%: reports full lock", m.name()));
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// QAM-32 (cross) on noise only.
#[test]
fn qam32_on_noise_does_not_lock() {
    let s = noise(false, 9);
    let mut dp = Modu::QAM16.dp(1800.0, 1200.0);
    dp.kind = ConstellationKind::Qam32;
    let r = demod(&s, &dp);
    assert!(
        !r.stats.carrier_locked && r.stats.mer_db < 10.0,
        "{:?}",
        r.stats
    );
}
