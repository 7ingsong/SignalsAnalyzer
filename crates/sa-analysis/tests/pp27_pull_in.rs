//! GitHub #27 review: the leak of an unlocked carrier loop back towards the AFC's carrier must
//! not fight a pull-in. These records (1200 Bd, 9600 Hz, RRC 0.35, 20 s, as `sa gen … --sr
//! 9600 --baud 1200 --dur 20 --pulse rrc --seed 3`) are entered at 1800 Hz with the carrier
//! off by 8…20 Hz, and the AFC off or without a confident line (8-PSK through multipath): the
//! PLL pulls in and locks as before the leak existed.

use sa_analysis::phaseplane::{self, ConstellationKind, DemodParams, DemodResult, PllSpeed};
use sa_core::{Selection, Signal};
use sa_gen::{GenKind, GenSpec, PulseKind};

fn record(kind: GenKind, freq: f64, snr: f64, multipath: bool) -> Signal {
    let mut s = GenSpec::new(kind);
    s.sr = 9600.0;
    s.baud = 1200.0;
    s.dur = 20.0;
    s.pulse = PulseKind::Rrc;
    s.seed = 3;
    s.freq = freq;
    s.snr = Some(snr);
    s.multipath = multipath;
    let g = sa_gen::generate(&s, &sa_gen::no_progress).expect("gen");
    Signal::new(g.samples, g.sample_rate, "pull-in")
}

fn demod(s: &Signal, n: u32, pll: PllSpeed, afc: bool, eq: bool) -> DemodResult {
    let mut p = DemodParams {
        carrier: 1800.0,
        br: 1200.0,
        n_ary: n,
        kind: ConstellationKind::Psk,
        rrc: Some(0.35),
        pll,
        afc,
        ..DemodParams::default()
    };
    p.eq.enabled = eq;
    phaseplane::demodulate(s, &Selection::default(), &p, &sa_dsp::no_progress).expect("demod")
}

/// `(name, record, n-Ary, PLL, AFC, equalizer, true carrier, least MER)`. The MER bounds are
/// the results without the leak less 0.5 dB (QPSK +15 Hz at 5 dB: 11.2 dB; at 2 dB: 7.8 dB;
/// 8-PSK through [1, 0.4∠0.7, −0.2] at 18 dB: Medium +20 Hz 12.9 dB, Medium +8 Hz 21.0 dB,
/// Fast +20 Hz 20.9 dB);
/// with the leak they were 9.4 / 5.9 (not locked) / 18.8 / 18.8 dB, and Medium +20 Hz did
/// not lock (1801 Hz).
#[test]
fn unlocked_leak_does_not_fight_the_pull_in() {
    type Case = (&'static str, Signal, u32, PllSpeed, bool, bool, f64, f64);
    let cases: Vec<Case> = vec![
        (
            "QPSK +15 Hz, 5 dB, AFC off",
            record(GenKind::Qpsk, 1815.0, 5.0, false),
            4,
            PllSpeed::Medium,
            false,
            false,
            1815.0,
            10.7,
        ),
        (
            "QPSK +15 Hz, 2 dB, AFC off",
            record(GenKind::Qpsk, 1815.0, 2.0, false),
            4,
            PllSpeed::Medium,
            false,
            false,
            1815.0,
            7.3,
        ),
        (
            "8-PSK +20 Hz multipath, Medium, eq",
            record(GenKind::Psk8, 1820.0, 18.0, true),
            8,
            PllSpeed::Medium,
            true,
            true,
            1820.0,
            12.4,
        ),
        (
            "8-PSK +20 Hz multipath, Fast, eq",
            record(GenKind::Psk8, 1820.0, 18.0, true),
            8,
            PllSpeed::Fast,
            true,
            true,
            1820.0,
            20.4,
        ),
        (
            "8-PSK +8 Hz multipath, Medium, eq",
            record(GenKind::Psk8, 1808.0, 18.0, true),
            8,
            PllSpeed::Medium,
            true,
            true,
            1808.0,
            20.5,
        ),
    ];
    let mut fails = Vec::new();
    for (name, s, n, pll, afc, eq, fc, mer) in &cases {
        let r = demod(s, *n, *pll, *afc, *eq);
        let st = &r.stats;
        println!(
            "{name}: AFC {:?}, final {:.2}, MER {:.2} dB, locked {}",
            st.afc_offset_hz, st.final_carrier_hz, st.mer_db, st.carrier_locked
        );
        if !st.carrier_locked || (st.final_carrier_hz - fc).abs() > 1.0 || st.mer_db < *mer {
            fails.push(format!(
                "{name}: final {:.2}, MER {:.2}, locked {}",
                st.final_carrier_hz, st.mer_db, st.carrier_locked
            ));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// `sa gen psk --sr 19200 --dur DUR --amp 0.5 --seed 7 --snr SNR --freq F --baud 2400 --order
/// N --pulse rrc --alpha 0.35 [--multipath]`.
fn record_2400(order: u32, freq: f64, snr: f64, multipath: bool, dur: f64) -> Signal {
    let mut s = GenSpec::new(GenKind::Psk);
    s.sr = 19_200.0;
    s.baud = 2400.0;
    s.dur = dur;
    s.pulse = PulseKind::Rrc;
    s.alpha = 0.35;
    s.seed = 7;
    s.order = Some(order);
    s.freq = freq;
    s.snr = Some(snr);
    s.multipath = multipath;
    let g = sa_gen::generate(&s, &sa_gen::no_progress).expect("gen");
    Signal::new(g.samples, g.sample_rate, "pull-in 2400")
}

/// #27 review: the Hz cap of Fast (50 Hz) applies only once the carrier has locked, so at
/// 2400 Bd an acquisition keeps the uncapped loop's pull-in range. Fast, entered at 4000 Hz,
/// AFC off (QPSK) or without a confident line (8-PSK through multipath, equalizer on). The
/// MER bounds are the results before the cap less 0.5 dB (QPSK +160 Hz 15.0 dB, +200 Hz
/// 7.7 dB; 8-PSK +60 Hz 20.8 dB, +150 Hz 19.1 dB); with the cap always on QPSK +200 Hz and
/// 8-PSK +150 Hz did not lock (4000.0 / 3999.9 Hz) and +160 Hz / +60 Hz fell to 9.0 / 14.9 dB.
#[test]
fn hz_cap_keeps_the_pull_in_range_at_2400_bd() {
    let cases = [
        ("QPSK +160 Hz, 10 dB", 4, 4160.0, 10.0, false, 6.0, 14.5),
        ("QPSK +200 Hz, 10 dB", 4, 4200.0, 10.0, false, 6.0, 7.2),
        (
            "8-PSK +60 Hz multipath, eq",
            8,
            4060.0,
            18.0,
            true,
            8.0,
            20.3,
        ),
        (
            "8-PSK +150 Hz multipath, eq",
            8,
            4150.0,
            18.0,
            true,
            8.0,
            18.5,
        ),
    ];
    let mut fails = Vec::new();
    for (name, n, fc, snr, mp, dur, mer) in cases {
        let s = record_2400(n, fc, snr, mp, dur);
        let mut p = DemodParams {
            carrier: 4000.0,
            br: 2400.0,
            n_ary: n,
            kind: ConstellationKind::Psk,
            rrc: Some(0.35),
            pll: PllSpeed::Fast,
            afc: mp,
            ..DemodParams::default()
        };
        p.eq.enabled = mp;
        let r = phaseplane::demodulate(&s, &Selection::default(), &p, &sa_dsp::no_progress)
            .expect("demod");
        let st = &r.stats;
        println!(
            "{name}: AFC {:?}, final {:.2}, MER {:.2} dB, locked {}",
            st.afc_offset_hz, st.final_carrier_hz, st.mer_db, st.carrier_locked
        );
        if !st.carrier_locked || (st.final_carrier_hz - fc).abs() > 2.0 || st.mer_db < mer {
            fails.push(format!(
                "{name}: final {:.2}, MER {:.2}, locked {}",
                st.final_carrier_hz, st.mer_db, st.carrier_locked
            ));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}
