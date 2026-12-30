//! GitHub #27 (P-12, P-19, P-43) tester: the carrier loops on Doppler ramps, a carrier jump
//! larger than an entered carrier range, NonStop passes, V-marker segments (Run segment) and
//! a burst after a gap (equalizer restart / new acquisition).

mod pp27t_common;

use pp27t_common::*;
use sa_analysis::phaseplane::{self, PllSpeed};
use sa_core::{Samples, Selection, Signal};

const BR: f64 = 1200.0;

/// Concatenation of real records `parts`, plus white noise `noise_db` under the first part's
/// power over the whole result.
fn concat(parts: &[Vec<f32>], sr: f64, noise_db: Option<f64>) -> Signal {
    let p0 = parts[0].iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / parts[0].len() as f64;
    let mut v: Vec<f32> = parts.iter().flatten().copied().collect();
    if let Some(db) = noise_db {
        let rms = (p0 / 10f64.powf(db / 10.0)).sqrt();
        let Samples::Real(n) = sa_gen::white_noise(v.len(), rms, false, 77) else {
            unreachable!()
        };
        for (a, b) in v.iter_mut().zip(n.iter()) {
            *a += b;
        }
    }
    Signal::new(Samples::Real(v.into()), sr, "pp27t concat")
}

/// Tracked carrier against the true `f(t)` over the stored symbols `[a, b)` (largest error).
fn max_err(r: &phaseplane::DemodResult, a: usize, b: usize, f: impl Fn(f64) -> f64) -> f64 {
    r.track
        .iter()
        .filter(|t| t.symbol >= a && t.symbol < b)
        .map(|t| (t.carrier_hz - f(t.symbol as f64 / BR)).abs())
        .fold(0.0, f64::max)
}

/// A linear Doppler ramp of +4 / −4 Hz/s over 12 s (±48 Hz) on QPSK at 1200 Bd, 15 dB, the
/// record starting on the entered carrier: Medium, Fast and Hard follow it (tracked carrier
/// within 3 Hz of the truth after the first 2 s) and end locked on the end frequency. Slow
/// (a 2.4 Hz loop, "for precise measurements") cannot hold 4 Hz/s: it must then report no
/// lock rather than a wrong carrier.
#[test]
fn every_speed_follows_a_doppler_ramp() {
    let fc = fc_for(BR);
    let mut fails = Vec::new();
    for rate in [4.0, -4.0] {
        let s = record(Mod::Qpsk, BR, 14_400, fc, Some(15.0), rate, 61);
        for pll in PllSpeed::ALL {
            let p = params(Mod::Qpsk, BR, fc, pll, 0.0);
            let r = demod(&s, &Selection::default(), &p);
            let st = &r.stats;
            let e = max_err(&r, 2400, usize::MAX, |t| fc + rate * t);
            let end = fc + rate * 12.0;
            println!(
                "{rate:+} Hz/s {pll:?}: {}, max err {e:.2} Hz, end err {:+.2}",
                line(&r),
                st.final_carrier_hz - end
            );
            let wrong = (st.final_carrier_hz - end).abs() > 3.0;
            let must = pll != PllSpeed::Slow;
            if (must && (!st.carrier_locked || e > 3.0 || wrong)) || (st.carrier_locked && wrong) {
                fails.push(format!(
                    "{rate:+} Hz/s {pll:?}: {}, max err {e:.2}",
                    line(&r)
                ));
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// A steep ramp at 2400 Bd (QPSK, 30 Hz/s over 8 s: 240 Hz, within the auto range of 540 Hz):
/// Fast (capped at 50 Hz once locked) and Hard (100 Hz) follow it to the end.
#[test]
fn fast_and_hard_follow_a_steep_ramp_at_2400_bd() {
    let br = 2400.0;
    let fc = fc_for(br);
    let s = record(Mod::Qpsk, br, 19_200, fc, Some(15.0), 30.0, 62);
    let mut fails = Vec::new();
    for pll in [PllSpeed::Fast, PllSpeed::Hard] {
        let r = demod(
            &s,
            &Selection::default(),
            &params(Mod::Qpsk, br, fc, pll, 0.0),
        );
        let st = &r.stats;
        let e = r
            .track
            .iter()
            .filter(|t| t.symbol >= 2400)
            .map(|t| (t.carrier_hz - (fc + 30.0 * t.symbol as f64 / br)).abs())
            .fold(0.0, f64::max);
        println!("{pll:?}: {}, max err {e:.2} Hz", line(&r));
        if !st.carrier_locked || e > 5.0 || (st.final_carrier_hz - (fc + 240.0)).abs() > 5.0 {
            fails.push(format!("{pll:?}: {}, max err {e:.2}", line(&r)));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// An entered range of 30 Hz and a ramp that leaves it (+4 Hz/s over 12 s: 48 Hz): the
/// carrier follows while the truth is inside (1…5 s, ≤ 20 Hz off: within 3 Hz), never leaves
/// ±30 Hz, and at the end (18 Hz beyond the edge) reports no lock.
#[test]
fn entered_range_holds_against_a_ramp_that_leaves_it() {
    let fc = fc_for(BR);
    let s = record(Mod::Qpsk, BR, 14_400, fc, Some(15.0), 4.0, 61);
    let mut fails = Vec::new();
    for pll in PllSpeed::ALL {
        let r = demod(
            &s,
            &Selection::default(),
            &params(Mod::Qpsk, BR, fc, pll, 30.0),
        );
        let st = &r.stats;
        let dev = max_dev_from(&r, fc, 0);
        let e = max_err(&r, 1200, 6000, |t| fc + 4.0 * t);
        println!("{pll:?}: {}, max dev {dev:.2}, err 1…5 s {e:.2}", line(&r));
        if dev > 30.5 || st.carrier_locked || (pll != PllSpeed::Slow && e > 3.0) {
            fails.push(format!(
                "{pll:?}: {}, max dev {dev:.2}, err {e:.2}",
                line(&r)
            ));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// QPSK 1200 Bd, 6 s at the entered carrier then 6 s 60 Hz above it (a jump), 15 dB.
fn jump() -> Signal {
    let fc = fc_for(BR);
    let a = real(&record(Mod::Qpsk, BR, 7200, fc, None, 0.0, 63));
    let b = real(&record(Mod::Qpsk, BR, 7200, fc + 60.0, None, 0.0, 64));
    concat(&[a, b], sr_for(BR), Some(15.0))
}

/// A carrier jump of 60 Hz with an entered range of 30 Hz: locked on the first half, then
/// held within ±30 Hz (never at the truth beyond it) and not locked at the end.
#[test]
fn carrier_jump_larger_than_the_entered_range() {
    let fc = fc_for(BR);
    let s = jump();
    let mut fails = Vec::new();
    for pll in PllSpeed::ALL {
        let r = demod(
            &s,
            &Selection::default(),
            &params(Mod::Qpsk, BR, fc, pll, 30.0),
        );
        let st = &r.stats;
        let dev = max_dev_from(&r, fc, 0);
        let first = mean_carrier(&r, 3600, 7200);
        println!(
            "{pll:?}: {}, max dev {dev:.2}, first half {:+.2}",
            line(&r),
            first - fc
        );
        if dev > 30.5 || st.carrier_locked || (first - fc).abs() > 1.0 {
            fails.push(format!(
                "{pll:?}: {}, max dev {dev:.2}, first {first:.2}",
                line(&r)
            ));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// The same jump with the auto range (270 Hz): Fast and Hard follow it to the new carrier and
/// end locked there (the leak towards the AFC's carrier must not hold them back).
#[test]
fn carrier_jump_inside_the_auto_range_is_followed() {
    let fc = fc_for(BR);
    let s = jump();
    let mut fails = Vec::new();
    for pll in PllSpeed::ALL {
        let r = demod(
            &s,
            &Selection::default(),
            &params(Mod::Qpsk, BR, fc, pll, 0.0),
        );
        let st = &r.stats;
        println!("{pll:?}: {}", line(&r));
        let must = matches!(pll, PllSpeed::Fast | PllSpeed::Hard);
        if must && (!st.carrier_locked || (st.final_carrier_hz - (fc + 60.0)).abs() > 2.0) {
            fails.push(format!("{pll:?}: {}", line(&r)));
        }
        // Slow / Medium may not pull 60 Hz in; then they must not claim a lock elsewhere.
        if st.carrier_locked && (st.final_carrier_hz - (fc + 60.0)).abs() > 2.0 {
            fails.push(format!("{pll:?} locked off the truth: {}", line(&r)));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// NonStop (two passes) on the ±48 Hz ramp, without and with AutoReset: two passes, the
/// tracked carrier stays within the auto range over both, and Fast / Hard end locked on the
/// end frequency (the second pass starts 48 Hz below where the first ended).
#[test]
fn nonstop_passes_over_a_ramp() {
    let fc = fc_for(BR);
    let s = record(Mod::Qpsk, BR, 14_400, fc, Some(15.0), 4.0, 61);
    let mut fails = Vec::new();
    for auto_reset in [false, true] {
        for pll in PllSpeed::ALL {
            let mut p = params(Mod::Qpsk, BR, fc, pll, 0.0);
            p.passes = 2;
            p.non_stop = auto_reset;
            let range = p.carrier_range_hz();
            let r = demod(&s, &Selection::default(), &p);
            let st = &r.stats;
            let dev = max_dev_from(&r, fc, 0);
            let name = format!("AutoReset {auto_reset} {pll:?}");
            println!(
                "{name}: {}, passes {:?}, max dev {dev:.1}",
                line(&r),
                r.pass_starts
            );
            if r.pass_starts.len() != 2 || dev > range + 0.5 {
                fails.push(format!(
                    "{name}: passes {:?}, max dev {dev:.1}",
                    r.pass_starts
                ));
            }
            if matches!(pll, PllSpeed::Fast | PllSpeed::Hard)
                && (!st.carrier_locked || (st.final_carrier_hz - (fc + 48.0)).abs() > 3.0)
            {
                fails.push(format!("{name}: {}", line(&r)));
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// Run segment (P-43, V markers) on the second half of the jump record: the AFC measures the
/// +60 Hz there and every speed locks on it; the same segment with an entered range of 30 Hz
/// keeps the carrier within it and reports no lock; a segment touching the end of the record
/// works, and one shorter than 16 symbols is refused without a panic.
#[test]
fn run_segment_on_part_of_the_record() {
    let fc = fc_for(BR);
    let s = jump();
    let len = s.samples.len();
    let half = len / 2;
    let sel = Selection::default().with_time(half + 800, len);
    let mut fails = Vec::new();
    for pll in PllSpeed::ALL {
        let r = demod(&s, &sel, &params(Mod::Qpsk, BR, fc, pll, 0.0));
        let st = &r.stats;
        println!("segment auto {pll:?}: {}, range {:?}", line(&r), r.range);
        if r.range != (half + 800, len)
            || !st.carrier_locked
            || (st.final_carrier_hz - (fc + 60.0)).abs() > 1.0 + 0.002 * BR
            || !st.afc_offset_hz.is_some_and(|a| (a - 60.0).abs() <= 1.0)
        {
            fails.push(format!("segment auto {pll:?}: {}", line(&r)));
        }
        let r = demod(&s, &sel, &params(Mod::Qpsk, BR, fc, pll, 30.0));
        let st = &r.stats;
        let dev = max_dev_from(&r, fc, 0);
        println!("segment range 30 {pll:?}: {}, max dev {dev:.2}", line(&r));
        if dev > 30.5 || st.carrier_locked || st.afc_offset_hz.is_some_and(|a| a.abs() > 30.0) {
            fails.push(format!(
                "segment range 30 {pll:?}: {}, max dev {dev:.2}",
                line(&r)
            ));
        }
    }
    // Fewer than 16 symbols (8 samples per symbol): refused.
    let p = params(Mod::Qpsk, BR, fc, PllSpeed::Hard, 0.0);
    let short = Selection::default().with_time(len - 100, len);
    assert!(phaseplane::demodulate(&s, &short, &p, &sa_dsp::no_progress).is_err());
    // A short segment at the start (40 symbols): no panic, a bounded carrier.
    let r = demod(&s, &Selection::default().with_time(0, 320), &p);
    assert!(
        max_dev_from(&r, fc, 0) <= p.carrier_range_hz() + 0.5,
        "{}",
        line(&r)
    );
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// QPSK at 2400 Bd: 4 s at +20 Hz, a 1 s gap (noise 40 dB under the bursts), 4 s at +80 Hz.
fn burst_gap_burst() -> Signal {
    let br = 2400.0;
    let fc = fc_for(br);
    let sr = sr_for(br);
    let a = real(&record(Mod::Qpsk, br, 9600, fc + 20.0, None, 0.0, 65));
    let b = real(&record(Mod::Qpsk, br, 9600, fc + 80.0, None, 0.0, 66));
    let mut parts = vec![a, vec![0.0; sr as usize], b];
    // 20 dB SNR on the bursts, noise 40 dB under them in the gap.
    let s = concat(&parts, sr, Some(40.0));
    let Samples::Real(x) = &s.samples else {
        unreachable!()
    };
    parts = vec![x.to_vec()];
    let p0 = parts[0][..9600 * 8]
        .iter()
        .map(|v| f64::from(*v).powi(2))
        .sum::<f64>()
        / 76_800.0;
    let Samples::Real(n) = sa_gen::white_noise(parts[0].len(), (p0 / 100.0).sqrt(), false, 78)
    else {
        unreachable!()
    };
    let n0 = (sr as usize) * 4;
    let mut v = parts.remove(0);
    for (i, (a, b)) in v.iter_mut().zip(n.iter()).enumerate() {
        // Burst noise only on the bursts (the gap keeps its −40 dB floor).
        if !(n0..n0 + sr as usize).contains(&i) {
            *a += b;
        }
    }
    Signal::new(Samples::Real(v.into()), sr, "burst gap burst")
}

/// A burst after a gap at another carrier offset (+20 → +80 Hz, both inside the auto range
/// of 540 Hz): with the equalizer and without it (the burst rise starts a new acquisition),
/// Fast and Hard end locked on the second burst's carrier; with an entered range of 200 Hz too
/// (the jump of 60 Hz is inside half the range). Medium (a 24 Hz loop, no wide acquisition)
/// does not pull the 60 Hz in (it creeps from +20 to +32 Hz; the equalizer does not restart
/// after this gap, so the AFC is not measured again): it must then report no lock.
#[test]
fn burst_after_a_gap_at_another_offset() {
    let br = 2400.0;
    let fc = fc_for(br);
    let s = burst_gap_burst();
    let mut fails = Vec::new();
    for range in [0.0, 200.0] {
        for eq in [false, true] {
            for pll in [PllSpeed::Medium, PllSpeed::Fast, PllSpeed::Hard] {
                let mut p = params(Mod::Qpsk, br, fc, pll, range);
                p.eq.enabled = eq;
                let r = demod(&s, &Selection::default(), &p);
                let st = &r.stats;
                let dev = max_dev_from(&r, fc, 0);
                let name = format!("range {range} eq {eq} {pll:?}");
                println!("{name}: {}, max dev {dev:.1}", line(&r));
                let wrong = (st.final_carrier_hz - (fc + 80.0)).abs() > 2.0;
                let must = pll != PllSpeed::Medium;
                if (must && (!st.carrier_locked || wrong))
                    || (st.carrier_locked && wrong)
                    || dev > p.carrier_range_hz() + 0.5
                {
                    fails.push(format!("{name}: {}, max dev {dev:.1}", line(&r)));
                }
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}
