//! M4 tester: performance (release only; prints the numbers). Demodulator throughput on
//! 1e6 RRC-shaped symbols, ISD Auto on 20 000 training symbols, Harmonics on a 60 s record.

mod m4t_common;
use m4t_common::*;
use sa_analysis::involution::{self, HarmonicsParams};
use sa_analysis::isd::{IsdParams, IsdSession};
use sa_core::Selection;
use sa_dsp::no_progress;

#[test]
fn demod_throughput_1e6_symbols() {
    if cfg!(debug_assertions) {
        return;
    }
    println!("config                                   symbols   demod s   symbols/s   MER");
    for (name, m, sr, br, complex) in [
        (
            "QPSK real 8 kHz / 1200 Bd (6.7 sps)",
            Modu::QPSK,
            8000.0,
            1200.0,
            false,
        ),
        (
            "PSK-8 real 48 kHz / 2400 Bd (20 sps)",
            Modu::PSK8,
            48_000.0,
            2400.0,
            false,
        ),
        (
            "QAM-16 I/Q 96 kHz / 9600 Bd (10 sps)",
            Modu::QAM16,
            96_000.0,
            9600.0,
            true,
        ),
        (
            "QPSK I/Q 1 MHz / 10 kBd (100 sps)",
            Modu::QPSK,
            1.0e6,
            10_000.0,
            true,
        ),
    ] {
        let mut sp = Spec::new(m, Some(25.0), 81);
        sp.sr = sr;
        sp.br = br;
        sp.fc = if complex { br * 0.3 } else { sr / 4.0 };
        sp.complex = complex;
        sp.nsym = 1_000_000;
        let (s, _) = sp.build();
        let mut dp = m.dp(sp.fc, br);
        dp.trajectory_symbols = 0;
        // Warm-up (rayon pool, FFT plans), then the measured run.
        let _ = demod(&s, &dp);
        let (r, t) = timed(|| demod(&s, &dp));
        let rate = r.stats.symbols as f64 / t;
        println!(
            "{name:40} {:8} {t:8.3} {rate:11.0} {:6.2}",
            r.stats.symbols, r.stats.mer_db
        );
        assert!(r.stats.carrier_locked, "{name}: {:?}", r.stats);
        assert!(rate > 2.0e5, "{name}: {rate:.0} symbols/s");
    }
}

#[test]
fn isd_auto_time_20k_training_symbols() {
    if cfg!(debug_assertions) {
        return;
    }
    for (m, taps) in [(Modu::PSK8, 21usize), (Modu::QAM16, 21), (Modu::PSK8, 41)] {
        let mut sp = Spec::new(m, None, 82);
        sp.nsym = 24_000;
        sp.extra.channel = vec![(0.0, (1.0, 0.0)), (1.0, (0.3, 0.3)), (2.0, (-0.15, 0.0))];
        let (s, _) = sp.build();
        let s = sa_core::Signal::new(sa_gen::add_awgn(&s.samples, 25.0, 83), sp.sr, "isd");
        let ip = IsdParams {
            carrier: sp.fc,
            br: sp.br,
            kind: m.kind,
            n_ary: m.n,
            taps,
            training: 20_000,
            ..IsdParams::default()
        };
        let (mut ses, t_new) =
            timed(|| IsdSession::new(&s, &Selection::default(), &ip, &no_progress).unwrap());
        let (_, t_auto) = timed(|| ses.auto(40, &no_progress).unwrap());
        let (_, t_out) = timed(|| ses.output(&no_progress).unwrap());
        let h = ses.history();
        println!(
            "ISD {} {taps} taps, 20k training: prepare {t_new:.2} s, Auto {t_auto:.2} s ({} Steps, {:.3} s/Step), output {t_out:.2} s, MER {:.2} → {:.2}",
            m.name(),
            h.len(),
            t_auto / h.len() as f64,
            ses.mer_before(),
            h.last().unwrap().mer_db
        );
        assert!(t_auto < 30.0, "Auto {t_auto} s");
    }
}

#[test]
fn harmonics_time_60_s_record() {
    if cfg!(debug_assertions) {
        return;
    }
    let mut sp = Spec::new(Modu::PSK8, Some(20.0), 84);
    sp.nsym = 72_000; // 60 s at 1200 Bd, 8 kHz
    let (s, _) = sp.build();
    let sel = Selection::default().with_freq(900.0, 2700.0);
    for n in [2u32, 4, 8] {
        let (r, t) = timed(|| {
            involution::harmonics(
                &s,
                &sel,
                &HarmonicsParams {
                    n,
                    ..HarmonicsParams::default()
                },
                &no_progress,
            )
            .unwrap()
        });
        println!(
            "Harmonics X^{n} on 60 s (480k samples): {t:.3} s, line {:?}",
            r.line.map(|l| (l.carrier, l.clear))
        );
        assert!(t < 10.0);
    }
    let (a, t) = timed(|| involution::auto(&s, &sel, &no_progress).unwrap());
    println!("Harmonics auto on 60 s: {t:.3} s → n-Ary {:?}", a.n_ary);
}
