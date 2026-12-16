//! M4 tester: a 10-minute record without clock or cycle slips, release only (`scripts/test.sh
//! slow`; moved from `m4t_acquisition.rs`, where it returned early in debug builds).

mod m4t_common;
use m4t_common::*;

/// 10 minutes of QPSK at 1200 Bd (720 000 symbols) with Br error 30 ppm and Fc error 3 Hz:
/// no clock or cycle slips. Release only (heavy).
#[test]
fn ten_minute_record_has_no_slips() {
    if cfg!(debug_assertions) {
        return;
    }
    for (m, e) in [(Modu::QPSK, 13.0), (Modu::PSK8, 18.0)] {
        let mut sp = Spec::new(m, Some(e), 39);
        sp.nsym = 720_000;
        let ((s, src), tg) = timed(|| sp.build());
        let mut dp = m.dp(sp.fc + 3.0, sp.br * (1.0 + 30e-6));
        dp.trajectory_symbols = 0;
        let (r, td) = timed(|| demod(&s, &dp));
        let b = measure_ber(&r, &src, 2000, 2000);
        println!(
            "{} 10 min ({} symbols, gen {tg:.1} s, demod {td:.2} s): MER {:.2} BER {:.2e} \
             (theory {:.2e}) slips {} clock slips {} final Br err {:+.2} ppm",
            m.name(),
            r.stats.symbols,
            r.stats.mer_db,
            b.ber(),
            ber_theory(m, e),
            b.slips,
            b.clock_slips,
            (r.stats.final_br / sp.br - 1.0) * 1e6
        );
        assert!(r.stats.symbols >= 719_990, "{}", r.stats.symbols);
        assert_eq!(b.clock_slips, 0, "{b:?}");
        assert_eq!(b.slips, 0, "{b:?}");
        assert!(b.ber() < 3.0 * ber_theory(m, e).max(1e-6), "{b:?}");
    }
}
