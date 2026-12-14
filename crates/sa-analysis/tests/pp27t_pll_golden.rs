//! GitHub #27 (P-12) golden tests, tester: every PLL speed on BPSK / QPSK / 8-PSK / QAM-16
//! with a known carrier offset, the Hz caps of Fast / Hard around their boundary rates, and
//! the carrier range against offsets beyond it. The full rate sweep is in
//! `slow_pp27t_pll_matrix.rs`.

mod pp27t_common;

use pp27t_common::*;
use sa_analysis::phaseplane::{AFC_RANGE, PllSpeed};
use sa_core::Selection;

/// Every speed × modulation at 1200 Bd, 15 dB, the carrier 0.05·Br (60 Hz) off the entered
/// one, inside the AFC's search range and the carrier range: the AFC measures it within 1 Hz,
/// every speed locks, the final carrier is within 1 Hz + 0.2 % Br of the truth and the
/// tracked carrier never leaves the range.
#[test]
fn every_speed_and_modulation_locks_on_an_offset_the_afc_sees() {
    let br = 1200.0;
    let fc = fc_for(br);
    let mut fails = Vec::new();
    for m in Mod::ALL {
        for (sign, seed) in [(1.0, 31), (-1.0, 32)] {
            let truth = fc + sign * 0.5 * AFC_RANGE * br;
            let s = record(m, br, 6000, truth, Some(15.0), 0.0, seed);
            for pll in PllSpeed::ALL {
                let p = params(m, br, fc, pll, 0.0);
                let range = p.carrier_range_hz();
                let r = demod(&s, &Selection::default(), &p);
                let st = &r.stats;
                let n = r.symbols.len();
                let tail = mean_carrier(&r, n * 3 / 4, usize::MAX);
                let dev = max_dev_from(&r, fc, 0);
                let name = format!("{m:?} {pll:?} {:+.0} Hz", truth - fc);
                println!(
                    "{name}: {}, tail err {:+.3} Hz, final err {:+.3} Hz, max dev {dev:.1}",
                    line(&r),
                    tail - truth,
                    st.final_carrier_hz - truth
                );
                let afc_ok = st
                    .afc_offset_hz
                    .is_some_and(|a| (a - (truth - fc)).abs() <= 1.0);
                if !afc_ok
                    || !st.carrier_locked
                    || (st.final_carrier_hz - truth).abs() > 1.0 + 0.002 * br
                    || (tail - truth).abs() > 1.0
                    || dev > range + 0.5
                {
                    fails.push(format!("{name}: {}, max dev {dev:.1}", line(&r)));
                }
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// The Hz caps (Fast ≤ 50 Hz from 1250 Bd, Hard ≤ 100 Hz from 625 Bd) bend the loop width
/// without a step: in Hz it is continuous and non-decreasing in Br, and the speeds stay
/// ordered (each at least the narrower one) at every rate from 10 Bd to 100 kBd.
#[test]
fn hz_caps_are_continuous_in_br() {
    let hz = |s: PllSpeed, br: f64| s.carrier_bn_at(br) * br;
    let mut prev = PllSpeed::ALL.map(|s| hz(s, 10.0));
    let mut br = 10.0f64;
    while br <= 100_000.0 {
        let nb = br * 1.001;
        let cur = PllSpeed::ALL.map(|s| hz(s, nb));
        for (i, s) in PllSpeed::ALL.into_iter().enumerate() {
            // Non-decreasing, and no jump larger than the 0.1 % step of Br itself.
            assert!(
                cur[i] >= prev[i] - 1e-9 && cur[i] <= prev[i] * 1.0011 + 1e-9,
                "{s:?} at {nb:.1} Bd: {} → {} Hz",
                prev[i],
                cur[i]
            );
            assert!(
                s.acquisition_bn_at(nb) >= s.carrier_bn_at(nb) - 1e-15,
                "{s:?} {nb}"
            );
        }
        assert!(cur.windows(2).all(|w| w[1] >= w[0]), "{nb}: {cur:?}");
        prev = cur;
        br = nb;
    }
    // The boundary rates themselves.
    assert!((hz(PllSpeed::Fast, 1250.0) - 50.0).abs() < 1e-9);
    assert!((hz(PllSpeed::Hard, 625.0) - 100.0).abs() < 1e-9);
    // Non-finite or zero Br: the uncapped width, no panic.
    for br in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        for s in PllSpeed::ALL {
            assert_eq!(s.carrier_bn_at(br), s.carrier_bn(), "{s:?} {br}");
        }
    }
}

/// Behaviour across the cap boundaries is continuous too: Fast at 1150…1350 Bd and Hard at
/// 525…725 Bd (QPSK, 12 dB, AFC off, the carrier 2 % of Br off: a pull-in by the loop) all
/// lock on the truth, and the MER of neighbouring rates differs by less than 1 dB.
#[test]
fn speeds_behave_continuously_across_the_cap_boundary() {
    let mut fails = Vec::new();
    for (pll, rates) in [
        (PllSpeed::Fast, [1150.0, 1200.0, 1250.0, 1300.0, 1350.0]),
        (PllSpeed::Hard, [525.0, 575.0, 625.0, 675.0, 725.0]),
    ] {
        let mut mers = Vec::new();
        for br in rates {
            let fc = 2000.0;
            let truth = fc + 0.02 * br;
            let s = record(Mod::Qpsk, br, 8000, truth, Some(12.0), 0.0, 41);
            let mut p = params(Mod::Qpsk, br, fc, pll, 0.0);
            p.afc = false;
            let r = demod(&s, &Selection::default(), &p);
            let st = &r.stats;
            println!(
                "{pll:?} {br} Bd ({:.1} Hz loop): {}",
                pll.carrier_bn_at(br) * br,
                line(&r)
            );
            if !st.carrier_locked || (st.final_carrier_hz - truth).abs() > 1.0 + 0.002 * br {
                fails.push(format!("{pll:?} {br} Bd: {}", line(&r)));
            }
            mers.push((br, st.mer_db));
        }
        for w in mers.windows(2) {
            if (w[1].1 - w[0].1).abs() >= 1.0 {
                fails.push(format!(
                    "{pll:?}: MER {:.2} dB at {} Bd, {:.2} dB at {} Bd",
                    w[0].1, w[0].0, w[1].1, w[1].0
                ));
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// The true carrier 1.5 auto ranges off (QPSK / BPSK / QAM-16 at 1200 Bd, 20 dB): the AFC's
/// estimate, if any, lies within the range and the tracked carrier never leaves it (no run
/// past the range edge). Whether a lock is reported there is checked in
/// `pp27t_false_lock.rs`.
#[test]
fn offset_beyond_the_auto_range_stays_inside_it() {
    let br = 1200.0;
    let fc = fc_for(br);
    let mut fails = Vec::new();
    for m in [Mod::Bpsk, Mod::Qpsk, Mod::Qam16] {
        let range = params(m, br, fc, PllSpeed::Medium, 0.0).carrier_range_hz();
        for sign in [1.0, -1.0] {
            let truth = fc + sign * 1.5 * range;
            let s = record(m, br, 6000, truth, Some(20.0), 0.0, 51);
            for pll in PllSpeed::ALL {
                let p = params(m, br, fc, pll, 0.0);
                let r = demod(&s, &Selection::default(), &p);
                let st = &r.stats;
                let dev = max_dev_from(&r, fc, 0);
                let name = format!("{m:?} {pll:?} {:+.0} Hz (range {range:.0})", truth - fc);
                println!("{name}: {}, max dev {dev:.1}", line(&r));
                if dev > range + 0.5 || st.afc_offset_hz.is_some_and(|a| a.abs() > range) {
                    fails.push(format!("{name}: {}, max dev {dev:.1}", line(&r)));
                }
                // BPSK and QAM-16 never lock there (QPSK: see pp27t_false_lock.rs).
                if m != Mod::Qpsk && st.carrier_locked {
                    fails.push(format!("{name}: locked beyond the range: {}", line(&r)));
                }
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// Sessions (#27): `pll: "hard"` and `carrier_range` round-trip through JSON; an older
/// session without `carrier_range` loads with 0 (auto); a stored negative / huge range loads
/// but [`DemodParams::check`] refuses the negative one with a message, and every PLL name
/// parses back from its UI name.
#[test]
fn params_round_trip_and_old_sessions() {
    use sa_analysis::phaseplane::DemodParams;
    let mut p = params(Mod::Psk8, 2400.0, 1800.0, PllSpeed::Hard, 37.5);
    p.passes = 2;
    p.non_stop = true;
    let j = serde_json::to_string(&p).unwrap();
    assert!(
        j.contains("\"pll\":\"hard\"") && j.contains("\"carrier_range\":37.5"),
        "{j}"
    );
    let back: DemodParams = serde_json::from_str(&j).unwrap();
    assert_eq!(back, p);
    assert!(back.carrier_known() && back.carrier_range_hz() == 37.5);

    let mut v: serde_json::Value = serde_json::from_str(&j).unwrap();
    v.as_object_mut().unwrap().remove("carrier_range");
    let old: DemodParams = serde_json::from_value(v.clone()).unwrap();
    assert_eq!(old.carrier_range, 0.0);
    assert!(!old.carrier_known());
    assert!((old.carrier_range_hz() - 0.1125 * 2400.0).abs() < 1e-9);

    let sig = record(Mod::Psk8, 2400.0, 100, 4800.0, None, 0.0, 1);
    v["carrier_range"] = serde_json::json!(-3.0);
    let neg: DemodParams = serde_json::from_value(v).unwrap();
    let e = neg.check(&sig).unwrap_err();
    assert!(e.contains("carrier range"), "{e}");
    // Not finite or negative never counts as a known carrier (auto range instead).
    for r in [-3.0, f64::NAN, f64::INFINITY] {
        let q = DemodParams {
            carrier_range: r,
            ..p
        };
        assert!(!q.carrier_known(), "{r}");
        assert!((q.carrier_range_hz() - 270.0).abs() < 1e-9, "{r}");
        assert!(q.check(&sig).is_err(), "{r}");
    }
    for s in PllSpeed::ALL {
        assert_eq!(PllSpeed::parse(s.name()), Some(s));
    }
    assert_eq!(PllSpeed::parse(" Quick "), Some(PllSpeed::Fast));
    assert_eq!(PllSpeed::parse("hard!"), None);
}
