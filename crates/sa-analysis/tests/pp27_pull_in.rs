//! GitHub #27 review: the leak of an unlocked carrier loop back towards the AFC's carrier must
//! not fight a pull-in. These records (1200 Bd, 9600 Hz, RRC 0.35, 20 s, as `sa gen … --sr
//! 9600 --baud 1200 --dur 20 --pulse rrc --seed 3`) are entered at 1800 Hz with the carrier
//! off by 8…20 Hz, and the AFC off or without a confident line (8-PSK through multipath): the
//! PLL pulls in and locks as before the leak existed.

use sa_analysis::phaseplane::{self, ConstellationKind, DemodParams, DemodResult, PllSpeed};
use sa_core::{Samples, Selection, Signal};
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

/// 8 s of noise (19 200 symbols, longer than the acquisition window) before 10 s of QPSK at
/// 2400 Bd, 15 dB, 150 Hz off the entered 4000 Hz: `sa gen psk --order 4` clean, behind a
/// silent lead-in, white noise over the whole record.
fn noise_then_burst() -> Signal {
    let mut s = GenSpec::new(GenKind::Psk);
    s.sr = 19_200.0;
    s.baud = 2400.0;
    s.dur = 10.0;
    s.pulse = PulseKind::Rrc;
    s.alpha = 0.35;
    s.seed = 7;
    s.order = Some(4);
    s.freq = 4150.0;
    let g = sa_gen::generate(&s, &sa_gen::no_progress).expect("gen");
    let Samples::Real(x) = g.samples else {
        panic!("real record expected");
    };
    let p = x.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / x.len() as f64;
    let mut v = vec![0.0f32; 8 * 19_200];
    v.extend_from_slice(&x);
    let rms = (p / 10f64.powf(1.5)).sqrt();
    let Samples::Real(n) = sa_gen::white_noise(v.len(), rms, false, 11) else {
        panic!("real noise expected");
    };
    for (a, b) in v.iter_mut().zip(n.iter()) {
        *a += b;
    }
    Signal::new(Samples::Real(v.into()), 19_200.0, "noise then burst")
}

/// #27 round 3: a noise lead-in longer than [`phaseplane::PLL_ACQ_WINDOW`] ends Fast's
/// acquisition on the noise (back to the start carrier, Hz cap). The burst after it is a new
/// acquisition, with the equalizer (its restart) and without it (the same rise detection):
/// both lock on the burst as before the cap (main: 4149.1 Hz, MER 8.8 dB without the
/// equalizer; with the cap and no new acquisition 3999.7 Hz, not locked, −6.5 dB).
#[test]
fn burst_after_a_long_noise_lead_in_is_acquired() {
    let s = noise_then_burst();
    let mut fails = Vec::new();
    for eq in [false, true] {
        let mut p = DemodParams {
            carrier: 4000.0,
            br: 2400.0,
            n_ary: 4,
            kind: ConstellationKind::Psk,
            rrc: Some(0.35),
            pll: PllSpeed::Fast,
            ..DemodParams::default()
        };
        p.eq.enabled = eq;
        let r = phaseplane::demodulate(&s, &Selection::default(), &p, &sa_dsp::no_progress)
            .expect("demod");
        let st = &r.stats;
        println!(
            "eq {eq}: AFC {:?}, final {:.2}, MER {:.2} dB, locked {}",
            st.afc_offset_hz, st.final_carrier_hz, st.mer_db, st.carrier_locked
        );
        if !st.carrier_locked || (st.final_carrier_hz - 4150.0).abs() > 2.0 || st.mer_db < 8.0 {
            fails.push(format!(
                "eq {eq}: final {:.2}, MER {:.2}, locked {}",
                st.final_carrier_hz, st.mer_db, st.carrier_locked
            ));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// `sa gen psk --order 8 --sr 19200 --baud 2400 --dur 10 --pulse rrc --alpha 0.35 --snr 14
/// --multipath --freq F --seed SEED`, demodulated at 4000 Hz, Fast, equalizer on, AFC on
/// (it abstains through the multipath), with the carrier range `range` (0 = auto).
fn psk8_mp_fast(freq: f64, seed: u64, range: f64) -> DemodResult {
    let mut g = GenSpec::new(GenKind::Psk);
    g.sr = 19_200.0;
    g.baud = 2400.0;
    g.dur = 10.0;
    g.pulse = PulseKind::Rrc;
    g.alpha = 0.35;
    g.seed = seed;
    g.order = Some(8);
    g.freq = freq;
    g.snr = Some(14.0);
    g.multipath = true;
    let x = sa_gen::generate(&g, &sa_gen::no_progress).expect("gen");
    let s = Signal::new(x.samples, x.sample_rate, "8-PSK multipath");
    let mut p = DemodParams {
        carrier: 4000.0,
        br: 2400.0,
        n_ary: 8,
        kind: ConstellationKind::Psk,
        rrc: Some(0.35),
        pll: PllSpeed::Fast,
        carrier_range: range,
        ..DemodParams::default()
    };
    p.eq.enabled = true;
    phaseplane::demodulate(&s, &Selection::default(), &p, &sa_dsp::no_progress).expect("demod")
}

/// #27 round 4: with an entered carrier range the leak of an unlocked Fast loop acts before
/// the first lock, but only outside half the range: a pull-in inside it is free. 8-PSK
/// through multipath at 2400 Bd, the AFC abstaining, carrier +30 Hz: auto range 4029.9 Hz,
/// 17.65 dB; range 60 Hz with the leak towards the entered carrier from the start 4006 Hz,
/// not locked, 12.2 dB. +25 Hz (seed 14): within 0.5 dB of the auto range (it was 1.5…2 dB
/// under it).
#[test]
fn entered_range_does_not_stop_a_pull_in_inside_it() {
    let mut fails = Vec::new();
    let r = psk8_mp_fast(4030.0, 13, 60.0);
    let st = &r.stats;
    println!(
        "+30 Hz range 60: AFC {:?}, final {:.2}, MER {:.2} dB, locked {}",
        st.afc_offset_hz, st.final_carrier_hz, st.mer_db, st.carrier_locked
    );
    if !st.carrier_locked || (st.final_carrier_hz - 4030.0).abs() > 2.0 || st.mer_db < 17.0 {
        fails.push(format!(
            "+30 Hz range 60: final {:.2}, MER {:.2}, locked {}",
            st.final_carrier_hz, st.mer_db, st.carrier_locked
        ));
    }
    let auto = psk8_mp_fast(4025.0, 14, 0.0).stats;
    let ranged = psk8_mp_fast(4025.0, 14, 60.0).stats;
    println!(
        "+25 Hz: auto {:.2} Hz {:.2} dB, range 60 {:.2} Hz {:.2} dB",
        auto.final_carrier_hz, auto.mer_db, ranged.final_carrier_hz, ranged.mer_db
    );
    if ranged.mer_db < auto.mer_db - 0.5 || !ranged.carrier_locked {
        fails.push(format!(
            "+25 Hz range 60: MER {:.2} (auto {:.2}), locked {}",
            ranged.mer_db, auto.mer_db, ranged.carrier_locked
        ));
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}
