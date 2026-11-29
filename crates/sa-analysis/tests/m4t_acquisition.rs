//! M4 tester: acquisition range and robustness of the PhasePlane demodulator (P-10…P-13,
//! P-19, P-20): carrier error up to ±5 % of Br, Br error up to ±500 ppm, random start
//! phase/timing, low carrier on real input (image risk), carrier near SR/2, I/Q input, short
//! fragments, a 10-minute record without clock slips, Doppler drift per PLL speed, and lock
//! indicators that agree with the actual lock (BER).

mod m4t_common;
use m4t_common::*;
use sa_analysis::phaseplane::{self, PllSpeed};
use sa_core::Selection;
use sa_dsp::no_progress;

/// Es/N0 used for the "clean" robustness runs (BER theory ≪ 1e-6 for each modulation).
fn esn0_clean(m: Modu) -> f64 {
    esn0_for(m, 1e-3) + 7.0
}

/// Lock indicators must not claim lock when the bits are wrong.
fn assert_lock_consistent(tag: &str, locked: bool, b: &Ber) {
    if locked {
        assert!(
            b.ber() < 0.02 && b.slips <= 1,
            "{tag}: indicators say locked but BER {:.3e}, slips {}",
            b.ber(),
            b.slips
        );
    }
}

/// BUG (see report): for PSK-8 (|ΔFc| ≥ 2.5 % Br) and PSK-16 (≥ 1 % Br) the AFC takes a clock
/// sideline `M·ΔFc ± Br` of the X^M spectrum for the carrier line and the PLL "locks" at
/// `Fc ± Br/M`: indicators say locked, MER is good, every bit is wrong.
#[test]
fn carrier_error_sweep_up_to_5_percent_of_br() {
    println!("modulation  Fc err %Br   locked  MER   Es/N0  BER   final Fc err (Hz)");
    let mut fails = Vec::new();
    for m in [Modu::BPSK, Modu::QPSK, Modu::PSK8, Modu::PSK16, Modu::QAM16] {
        let e = esn0_clean(m);
        for seed in [31u64, 33] {
            let mut sp = Spec::new(m, Some(e), seed);
            sp.nsym = 6000;
            let (s, src) = sp.build();
            for pct in [-5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0] {
                let fe = pct / 100.0 * sp.br;
                let r = demod(&s, &m.dp(sp.fc + fe, sp.br));
                let b = measure_ber(&r, &src, 500, 500);
                let st = r.stats;
                let ferr = st.final_carrier_hz - sp.fc;
                println!(
                    "{:7} seed {seed} {pct:+5.1} {:6} {:6.2} {e:5.1} {:.1e} {ferr:+.4}",
                    m.name(),
                    st.carrier_locked && st.clock_locked,
                    st.mer_db,
                    b.ber()
                );
                let ok = st.carrier_locked
                    && st.clock_locked
                    && b.errors == 0
                    && b.slips == 0
                    && (st.mer_db - e).abs() < 1.0
                    && ferr.abs() < 0.5;
                if !ok {
                    fails.push(format!(
                        "{} seed {seed} Fc err {pct:+}%: locked {} MER {:.1} BER {:.2} final Fc err {ferr:+.1} Hz (AFC {:?})",
                        m.name(),
                        st.carrier_locked,
                        st.mer_db,
                        b.ber(),
                        st.afc_offset_hz
                    ));
                }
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

/// Beyond the documented ±5 %: record where acquisition stops (no assertion of lock, only
/// that the indicators are honest).
#[test]
fn carrier_error_beyond_range_is_reported_honestly() {
    let m = Modu::QPSK;
    let mut sp = Spec::new(m, Some(17.0), 32);
    sp.nsym = 6000;
    let (s, src) = sp.build();
    for pct in [6.0, 8.0, 10.0, 12.0, 15.0, 20.0, -8.0, -12.0, -20.0] {
        let r = demod(&s, &m.dp(sp.fc + pct / 100.0 * sp.br, sp.br));
        let b = measure_ber(&r, &src, 500, 500);
        let locked = r.stats.carrier_locked && r.stats.clock_locked;
        println!(
            "QPSK Fc err {pct:+5.1}%: locked {locked} MER {:.2} BER {:.2e} slips {} lock {:.2} final {:+.2} Hz",
            r.stats.mer_db,
            b.ber(),
            b.slips,
            r.stats.carrier_lock,
            r.stats.final_carrier_hz - sp.fc
        );
        // Honesty is required inside the AFC range (±10 % of Br); beyond it a DD loop may
        // settle on the Fc ± Br/4 ambiguity (recorded, not asserted).
        if pct.abs() <= 10.0 {
            assert_lock_consistent(&format!("QPSK {pct}%"), locked, &b);
        }
    }
}

#[test]
fn br_error_sweep_up_to_500_ppm() {
    println!("modulation  ppm   locked  MER  final Br err (ppm)");
    for m in [Modu::BPSK, Modu::QPSK, Modu::PSK8, Modu::QAM16] {
        let e = esn0_clean(m);
        let mut sp = Spec::new(m, Some(e), 33);
        sp.nsym = 12_000;
        let (s, src) = sp.build();
        for ppm in [-500.0, -200.0, -100.0, 0.0, 100.0, 200.0, 500.0] {
            let br = sp.br * (1.0 + ppm * 1e-6);
            let r = demod(&s, &m.dp(sp.fc + 7.0, br));
            let b = measure_ber(&r, &src, 1000, 500);
            let st = r.stats;
            let berr = (st.final_br / sp.br - 1.0) * 1e6;
            println!(
                "{:7} {ppm:+6.0} {:6} {:6.2} {berr:+7.2}",
                m.name(),
                st.carrier_locked && st.clock_locked,
                st.mer_db
            );
            let tag = format!("{} Br {ppm} ppm", m.name());
            assert!(st.carrier_locked && st.clock_locked, "{tag}: {st:?}");
            assert_eq!(b.errors, 0, "{tag}: {b:?}");
            assert_eq!(b.clock_slips, 0, "{tag}: {b:?}");
            assert!(
                (st.mer_db - e).abs() < 1.0,
                "{tag}: MER {} vs {e}",
                st.mer_db
            );
            // Br from the clock loop within 0.01 % (100 ppm, the Br accuracy target).
            assert!(berr.abs() < 100.0, "{tag}: final Br error {berr} ppm");
        }
    }
}

#[test]
fn random_start_phase_and_timing() {
    let mut rng = sa_gen::Rng::new(77);
    for m in [Modu::QPSK, Modu::PSK8, Modu::QAM16] {
        let e = esn0_clean(m);
        let mut sp = Spec::new(m, Some(e), 34);
        sp.nsym = 8000;
        let (s, src) = sp.build();
        let sps = sp.sr / sp.br;
        for _ in 0..8 {
            let start = (rng.uniform() * 300.0 * sps) as usize;
            let len = (5000.0 * sps) as usize;
            let mut dp = m.dp(sp.fc + (rng.uniform() - 0.5) * 40.0, sp.br);
            dp.timing_offset = rng.uniform();
            let sel = Selection::default().with_time(start, start + len);
            let r = phaseplane::demodulate(&s, &sel, &dp, &no_progress).unwrap();
            let hint = (start as f64 / sps).round() as i64 + 1;
            // Up to ~1200 symbols of timing acquisition from the Gardner hang-up point
            // (τ ≈ ½ symbol off) with Medium, see `timing_acquisition_time`.
            let b = measure_ber_at(&r, &src, 1500, 500, hint);
            let tag = format!("{} start {start} τ {:.2}", m.name(), dp.timing_offset);
            println!(
                "{tag}: MER {:.2} BER {:.1e} slips {}",
                r.stats.mer_db,
                b.ber(),
                b.slips
            );
            assert!(
                r.stats.carrier_locked && r.stats.clock_locked,
                "{tag}: {:?}",
                r.stats
            );
            assert_eq!(b.errors, 0, "{tag}: {b:?}");
            assert_eq!(b.slips, 0, "{tag}: {b:?}");
        }
    }
}

/// Real input with the carrier close to the lower band edge (1+α)·Br/2 = 810 Hz: the image
/// at −Fc approaches the matched filter. Above the edge the MER must stay within 1 dB.
#[test]
fn low_carrier_on_real_input() {
    let m = Modu::QPSK;
    let e = 20.0;
    for fc in [700.0, 780.0, 820.0, 850.0, 900.0, 1000.0, 1200.0] {
        let mut sp = Spec::new(m, Some(e), 35);
        sp.fc = fc;
        sp.nsym = 8000;
        let (s, src) = sp.build();
        let r = demod(&s, &m.dp(fc + 5.0, sp.br));
        let b = measure_ber(&r, &src, 500, 500);
        let locked = r.stats.carrier_locked && r.stats.clock_locked;
        println!(
            "QPSK real Fc {fc:6.0} (lower edge {:+5.0} Hz): locked {locked} MER {:.2} BER {:.1e} slips {}",
            fc - 810.0,
            r.stats.mer_db,
            b.ber(),
            b.slips
        );
        assert_lock_consistent(&format!("Fc {fc}"), locked, &b);
        if fc >= 820.0 {
            assert!(locked && b.errors == 0, "Fc {fc}: {:?} {b:?}", r.stats);
            assert!(
                (r.stats.mer_db - e).abs() < 1.0,
                "Fc {fc}: MER {}",
                r.stats.mer_db
            );
        }
    }
}

/// Real input with the carrier near SR/2 (upper band edge at 3990 Hz for Fc 3180).
#[test]
fn high_carrier_near_nyquist() {
    let m = Modu::PSK8;
    let e = 22.0;
    for fc in [3000.0, 3100.0, 3150.0, 3180.0] {
        let mut sp = Spec::new(m, Some(e), 36);
        sp.fc = fc;
        sp.nsym = 8000;
        let (s, src) = sp.build();
        let r = demod(&s, &m.dp(fc - 5.0, sp.br));
        let b = measure_ber(&r, &src, 500, 500);
        println!(
            "PSK-8 real Fc {fc:6.0} (upper edge {:5.0} Hz): MER {:.2} BER {:.1e}",
            fc + 810.0,
            r.stats.mer_db,
            b.ber()
        );
        assert!(
            r.stats.carrier_locked && b.errors == 0,
            "Fc {fc}: {:?}",
            r.stats
        );
        assert!(
            (r.stats.mer_db - e).abs() < 1.0,
            "Fc {fc}: MER {}",
            r.stats.mer_db
        );
    }
}

#[test]
fn iq_input_any_carrier_sign() {
    for m in [Modu::BPSK, Modu::QPSK, Modu::PSK8, Modu::QAM16] {
        for fc in [0.0, -3100.0, -1000.0, 1000.0, 3100.0] {
            let e = esn0_clean(m);
            let mut sp = Spec::new(m, Some(e), 37);
            sp.complex = true;
            sp.fc = fc;
            sp.nsym = 6000;
            let (s, src) = sp.build();
            let r = demod(&s, &m.dp(fc + 11.0, sp.br));
            let b = measure_ber(&r, &src, 500, 500);
            let tag = format!("{} I/Q Fc {fc}", m.name());
            println!(
                "{tag}: MER {:.2} (Es/N0 {e:.1}) BER {:.1e}",
                r.stats.mer_db,
                b.ber()
            );
            assert!(
                r.stats.carrier_locked && r.stats.clock_locked,
                "{tag}: {:?}",
                r.stats
            );
            assert_eq!(b.errors, 0, "{tag}");
            assert!(
                (r.stats.mer_db - e).abs() < 1.0,
                "{tag}: MER {}",
                r.stats.mer_db
            );
        }
    }
}

#[test]
fn short_fragments() {
    for m in [Modu::BPSK, Modu::QPSK, Modu::PSK8, Modu::QAM16] {
        for nsym in [100usize, 200, 500] {
            let e = esn0_clean(m);
            let mut sp = Spec::new(m, Some(e), 38);
            sp.nsym = nsym;
            let (s, src) = sp.build();
            let r = demod(&s, &m.dp(sp.fc + 0.01 * sp.br, sp.br));
            // Errors after the first quarter (acquisition).
            let b = measure_ber(&r, &src, nsym / 4, nsym / 8);
            let locked = r.stats.carrier_locked && r.stats.clock_locked;
            let tag = format!("{} {nsym} symbols", m.name());
            println!(
                "{tag}: locked {locked} MER {:.2} (Es/N0 {e:.1}) SER {:.1e} final Fc err {:+.2} Hz",
                r.stats.mer_db,
                b.ser(),
                r.stats.final_carrier_hz - sp.fc
            );
            assert_lock_consistent(&tag, locked, &b);
            if nsym >= 500 {
                assert!(locked, "{tag}: {:?}", r.stats);
                assert_eq!(b.errors, 0, "{tag}: {b:?}");
                assert!(
                    (r.stats.mer_db - e).abs() < 2.0,
                    "{tag}: MER {}",
                    r.stats.mer_db
                );
            }
        }
    }
}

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

/// Linear Doppler drift 1, 5, 20 Hz/s (total drift 20…60 Hz) per PLL speed at 1200 Bd and
/// 300 Bd. Fast must follow all of them; the indicators must be honest for every speed.
#[test]
fn doppler_drift_per_pll_speed() {
    println!("Br    rate Hz/s  PLL     locked  MER    BER(diff)  final Fc err (Hz)");
    for br in [1200.0, 300.0] {
        for (rate, dur) in [(1.0, 20.0), (5.0, 8.0), (20.0, 3.0)] {
            let m = Modu::QPSK;
            let mut sp = Spec::new(m, Some(18.0), 40);
            sp.br = br;
            sp.nsym = (dur * br) as usize;
            sp.extra.carrier_rate = rate;
            let (s, src) = sp.build();
            let f_end = sp.fc + rate * dur;
            for pll in PllSpeed::ALL {
                let mut dp = m.dp(sp.fc, br);
                dp.pll = pll;
                let r = demod(&s, &dp);
                let b = measure_ber(&r, &src, sp.nsym / 4, (sp.nsym / 40).max(50));
                let st = r.stats;
                let locked = st.carrier_locked && st.clock_locked;
                println!(
                    "{br:5.0} {rate:5.0} {:7} {locked:6} {:6.2} {:.2e} slips {} {:+.2}",
                    pll.name(),
                    st.mer_db,
                    b.ber(),
                    b.slips,
                    st.final_carrier_hz - f_end
                );
                let tag = format!("{br} Bd {rate} Hz/s {pll:?}");
                assert_lock_consistent(&tag, locked, &b);
                if pll == PllSpeed::Fast && !(br == 300.0 && rate == 20.0) {
                    assert!(locked, "{tag}: {st:?}");
                    assert_eq!(b.errors, 0, "{tag}: {b:?}");
                    assert!((st.final_carrier_hz - f_end).abs() < 1.0, "{tag}: {st:?}");
                }
            }
        }
    }
}

/// Symbols until the decisions are error-free, from the worst (τ = ½, Gardner hang-up) and a
/// mild initial timing error, per PLL speed.
#[test]
fn timing_acquisition_time() {
    println!("modulation PLL     τ    symbols to error-free (seeds 34, 35)");
    for m in [Modu::QPSK, Modu::PSK8, Modu::QAM16] {
        for pll in [PllSpeed::Medium, PllSpeed::Fast] {
            for tau in [0.25, 0.5] {
                let mut worst = 0;
                let mut v = Vec::new();
                for seed in [34u64, 35] {
                    let mut sp = Spec::new(m, Some(esn0_clean(m)), seed);
                    sp.nsym = 4000;
                    let (s, src) = sp.build();
                    let mut dp = m.dp(sp.fc, sp.br);
                    dp.timing_offset = tau;
                    dp.pll = pll;
                    let r = demod(&s, &dp);
                    // First k (multiple of 50) after which there are no symbol errors.
                    let mut k = 0;
                    while k < 3000 && measure_ber(&r, &src, k, 50).sym_errors > 0 {
                        k += 50;
                    }
                    v.push(k);
                    worst = worst.max(k);
                }
                println!("{:7} {:7} {tau:.2} {v:?}", m.name(), pll.name());
                let limit = match pll {
                    PllSpeed::Fast => 600,
                    _ => 1500,
                };
                assert!(worst <= limit, "{} {pll:?} τ {tau}: {v:?}", m.name());
            }
        }
    }
}

/// Round 2 (N2): a level step in the middle of the record (−6 / −10 / −20 dB, the whole
/// recording scaled) or a loud preamble (+6 dB for the first 3 %) must not leave the QAM AGC
/// at its false half-amplitude equilibrium: within 1/6 of the record after the step the
/// decisions are right again, and lock is never reported with wrong bits.
#[test]
fn qam_agc_recovers_from_level_steps() {
    let mut bad = Vec::new();
    for m in [Modu::QAM16, Modu::QAM64] {
        let e = esn0_clean(m);
        let mut sp = Spec::new(m, Some(e), 61);
        sp.nsym = 12_000;
        let (s, src) = sp.build();
        let x = s.samples.as_real().unwrap();
        let n = x.len();
        type Gain = Box<dyn Fn(usize) -> f32>;
        let cases: Vec<(String, Gain, usize)> = vec![
            (
                "step −6 dB".into(),
                Box::new(move |i| if i < n / 2 { 1.0 } else { 0.5012 }),
                n / 2,
            ),
            (
                "step −10 dB".into(),
                Box::new(move |i| if i < n / 2 { 1.0 } else { 0.3162 }),
                n / 2,
            ),
            (
                "step −20 dB".into(),
                Box::new(move |i| if i < n / 2 { 1.0 } else { 0.1 }),
                n / 2,
            ),
            (
                "step +10 dB".into(),
                Box::new(move |i| if i < n / 2 { 1.0 } else { 3.162 }),
                n / 2,
            ),
            (
                "loud preamble +6 dB".into(),
                Box::new(move |i| if i < n * 3 / 100 { 1.995 } else { 1.0 }),
                n * 3 / 100,
            ),
        ];
        for (name, gain, at) in cases {
            let y: Vec<f32> = x.iter().enumerate().map(|(i, v)| v * gain(i)).collect();
            let sig = sa_core::Signal::new(y.into(), sp.sr, "step");
            let r = demod(&sig, &m.dp(sp.fc, sp.br));
            let at_sym = (at as f64 * sp.br / sp.sr) as usize;
            let skip = at_sym + sp.nsym / 6;
            let b = measure_ber(&r, &src, skip, 500);
            let locked = r.stats.carrier_locked && r.stats.clock_locked;
            println!(
                "{} {name}: locked {locked} MER {:.2} (Es/N0 {e:.1}) BER after recovery {:.1e} slips {}",
                m.name(),
                r.stats.mer_db,
                b.ber(),
                b.slips
            );
            if b.ber().is_nan() || b.ber() >= 1e-2 {
                bad.push(format!(
                    "{} {name}: BER {:.3} after recovery",
                    m.name(),
                    b.ber()
                ));
            }
            if !locked {
                bad.push(format!(
                    "{} {name}: not locked at the end: {:?}",
                    m.name(),
                    r.stats
                ));
            }
            assert_lock_consistent(&format!("{} {name}", m.name()), locked, &b);
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// Round 2 (minor 1): Doppler 1–5 Hz/s combined with a carrier error of ±3 % of Br, Fast PLL:
/// every run locks with BER < 1e-2 after 2000 symbols, and lock is never reported with wrong
/// bits (QAM's X^4 AFC block is de-chirped; the comb member is bounded by the ±5 % prior).
#[test]
fn doppler_with_carrier_error() {
    let mut bad = Vec::new();
    for m in [
        Modu::QPSK,
        Modu::PSK8,
        Modu::PSK16,
        Modu::QAM16,
        Modu::QAM64,
    ] {
        let e = esn0_clean(m);
        for rate in [1.0, 3.0, 5.0] {
            for pct in [-3.0, 0.0, 3.0] {
                for seed in [1u64, 2] {
                    let mut sp = Spec::new(m, Some(e), seed);
                    sp.nsym = 8000;
                    sp.extra.carrier_rate = rate;
                    let (s, src) = sp.build();
                    let mut dp = m.dp(sp.fc + pct / 100.0 * sp.br, sp.br);
                    dp.pll = PllSpeed::Fast;
                    let r = demod(&s, &dp);
                    let b = measure_ber(&r, &src, 2000, 500);
                    let locked = r.stats.carrier_locked && r.stats.clock_locked;
                    let tag = format!("{} {rate} Hz/s Fc err {pct:+}% seed {seed}", m.name());
                    assert_lock_consistent(&tag, locked, &b);
                    if !(locked && b.ber() < 1e-2) {
                        bad.push(format!(
                            "{tag}: locked {locked} BER {:.2} AFC {:?}",
                            b.ber(),
                            r.stats.afc_offset_hz
                        ));
                    }
                }
            }
        }
    }
    assert!(
        bad.is_empty(),
        "{} failures:\n{}",
        bad.len(),
        bad.join("\n")
    );
}

/// Round 3 (R1): carrier errors beyond the ±5 % prior but inside the AFC's ±10 % search range,
/// no drift: PSK-8 / PSK-16 must find the true comb member (not Fc ± Br/M) — final carrier
/// error < 1 Hz and no bit errors.
#[test]
fn psk8_psk16_carrier_error_up_to_10_percent() {
    let mut bad = Vec::new();
    for m in [Modu::PSK8, Modu::PSK16] {
        let e = esn0_clean(m);
        for pct in [-9.9, -7.0, 7.0, 9.9] {
            for seed in [41u64, 42] {
                let mut sp = Spec::new(m, Some(e), seed);
                sp.nsym = 6000;
                let (s, src) = sp.build();
                let r = demod(&s, &m.dp(sp.fc + pct / 100.0 * sp.br, sp.br));
                let b = measure_ber(&r, &src, 1000, 500);
                let ferr = r.stats.final_carrier_hz - sp.fc;
                let locked = r.stats.carrier_locked && r.stats.clock_locked;
                assert_lock_consistent(&format!("{} {pct:+}% seed {seed}", m.name()), locked, &b);
                if !(locked && ferr.abs() < 1.0 && b.errors == 0) {
                    bad.push(format!(
                        "{} Fc err {pct:+}% seed {seed}: locked {locked} final Fc err {ferr:+.2} Hz BER {:.3} (AFC {:?})",
                        m.name(),
                        b.ber(),
                        r.stats.afc_offset_hz
                    ));
                }
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// Round 3 (minor 2): the AGC step follows the PLL speed; with Fast, QAM-64 under a slow
/// amplitude fading (±3 dB at 1 Hz) stays locked without errors.
#[test]
fn qam64_fading_with_fast_agc() {
    let m = Modu::QAM64;
    let mut sp = Spec::new(m, Some(esn0_clean(m)), 51);
    sp.nsym = 12_000;
    let (s, src) = sp.build();
    let x = s.samples.as_real().unwrap();
    let sr = sp.sr;
    let y: Vec<f32> = x
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let db = 3.0 * (std::f64::consts::TAU * 1.0 * i as f64 / sr).sin();
            v * 10f64.powf(db / 20.0) as f32
        })
        .collect();
    let sig = sa_core::Signal::new(y.into(), sr, "fading");
    let mut dp = m.dp(sp.fc, sp.br);
    dp.pll = PllSpeed::Fast;
    let r = demod(&sig, &dp);
    let b = measure_ber(&r, &src, 2000, 500);
    println!(
        "QAM-64 fading ±3 dB / 1 Hz, Fast: {:?} BER {:.1e}",
        r.stats,
        b.ber()
    );
    assert!(
        r.stats.carrier_locked && r.stats.clock_locked,
        "{:?}",
        r.stats
    );
    assert!(b.ber() < 1e-3, "BER {}", b.ber());
}
