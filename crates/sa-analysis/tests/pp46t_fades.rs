//! Tester, P-46 fade guard (after 580000c): the equalizer holds its taps over fades and
//! still follows real changes. A QPSK I/Q record (1000 Bd, 8 kHz) through the min-phase
//! channel `[1, 0.55∠−2.0, 0.25∠0.8]`, its level shaped by a piecewise-linear profile in dB,
//! plus a constant noise floor (record-wide AWGN, `floor` dB under the full-level signal):
//! * abrupt fades of 100…3000 symbols, 25…40 dB deep, floor 25 and 40 dB;
//! * slow fades (ramps of 200…8000 symbols down to −30 dB and back);
//! * a lasting level drop of 10…15 dB (not a fade by the 20 dB threshold) with a channel
//!   change at the same time: the equalizer must keep adapting;
//! * a lasting drop of 10…25 dB on the same channel: the output must not stay degraded for
//!   long ("not frozen for ever").

mod pp46t_common;
use pp46t_common::*;
use sa_analysis::phaseplane::{ConstellationKind, DemodResult, EqMode};
use sa_core::{Complex32, Samples, Signal};
use sa_gen::{Constellation as G, Pulse};

fn minphase() -> Channel {
    vec![
        (0, cpx(1.0, 0.0)),
        (1, cpx(0.55, -2.0)),
        (2, cpx(0.25, 0.8)),
    ]
}

/// The channel after the change of [`level_drop_with_a_channel_change_keeps_adapting`].
fn other() -> Channel {
    vec![(0, cpx(1.0, 0.0)), (1, cpx(0.5, 1.2)), (2, cpx(0.3, -2.5))]
}

/// `n` symbols; level profile `(symbol, dB)` linear in dB between the points (constant
/// before the first and after the last); noise floor `floor` dB under the full level; from
/// symbol `switch_at` on, the channel is [`other`].
fn build(n: usize, prof: &[(usize, f64)], floor: f64, switch_at: Option<usize>) -> Signal {
    let a = record(G::Qpsk, Pulse::rrc(0.35), true, n, &minphase(), None, 31);
    let b = record(G::Qpsk, Pulse::rrc(0.35), true, n, &other(), None, 31);
    let (Samples::Complex(xa), Samples::Complex(xb)) = (&a.sig.samples, &b.sig.samples) else {
        unreachable!()
    };
    let p = xa.iter().map(|v| f64::from(v.norm_sqr())).sum::<f64>() / xa.len() as f64;
    let lvl = |k: f64| -> f64 {
        let mut db = prof[0].1;
        for w in prof.windows(2) {
            let ((k0, d0), (k1, d1)) = (w[0], w[1]);
            if k >= k0 as f64 && k <= k1 as f64 {
                db = d0 + (d1 - d0) * (k - k0 as f64) / ((k1 - k0).max(1) as f64);
            }
        }
        if k > prof.last().unwrap().0 as f64 {
            db = prof.last().unwrap().1;
        }
        10f64.powf(db / 20.0)
    };
    let Samples::Complex(nz) =
        sa_gen::white_noise(n * SPS, (p * 10f64.powf(-floor / 10.0)).sqrt(), true, 5)
    else {
        unreachable!()
    };
    let v: Vec<Complex32> = (0..n * SPS)
        .map(|i| {
            let k = i as f64 / SPS as f64;
            let x = if switch_at.is_some_and(|s| k >= s as f64) {
                xb[i]
            } else {
                xa[i]
            };
            x * lvl(k) as f32 + nz[i]
        })
        .collect();
    Signal::new(Samples::Complex(v.into()), SR, "fade")
}

fn eq_run(s: &Signal) -> DemodResult {
    demod(
        s,
        &with_eq(
            params(ConstellationKind::Psk, 4, FC_IQ, Some(0.35)),
            11,
            0.02,
        ),
    )
}

/// Over `[t0, t1]`: `(mode and ISI at t0, mode and ISI at t1, relative tap drift, symbols
/// after t1 until LMS with ISI ≤ −17 dB, resets)`.
fn over(
    r: &DemodResult,
    t0: usize,
    t1: usize,
) -> (EqMode, f64, EqMode, f64, f32, Option<usize>, usize) {
    let h = envelope(&minphase(), FC_IQ);
    let e = r.eq.as_ref().unwrap();
    let (s0, s1) = (e.at(t0).unwrap(), e.at(t1).unwrap());
    let drift = s1
        .taps
        .iter()
        .zip(&s0.taps)
        .map(|(x, y)| (x - y).norm_sqr())
        .sum::<f32>()
        / s0.taps.iter().map(|x| x.norm_sqr()).sum::<f32>();
    let back = e
        .snapshots
        .iter()
        .find(|s| s.symbol > t1 && s.mode == EqMode::Lms && residual_isi_db(&h, &s.taps) < -17.0)
        .map(|s| s.symbol - t1);
    (
        s0.mode,
        residual_isi_db(&h, &s0.taps),
        s1.mode,
        residual_isi_db(&h, &s1.taps),
        drift,
        back,
        e.resets,
    )
}

/// Decision-directed MER of the stored symbols `[a, b)`, dB.
fn mer(r: &DemodResult, a: usize, b: usize) -> f64 {
    let c = &r.constellation;
    let (mut e, mut p) = (0.0f64, 0.0f64);
    for s in &r.symbols[a..b] {
        let d = c.point(c.decide(s.z));
        e += f64::from((s.z - d).norm_sqr());
        p += f64::from(d.norm_sqr());
    }
    10.0 * (p / e).log10()
}

/// Abrupt fades: the taps of the first burst are held (drift < 1 %, LMS, ISI ≤ −17 dB at
/// the end of the fade), no reset, the burst after it is equalized within 128 symbols.
/// Measured: drift ≤ 0.001, back after 24…44 symbols.
#[test]
fn abrupt_fades_hold_the_taps() {
    let mut fails = Vec::new();
    for (len, depth, floor) in [
        (100usize, 25.0, 25.0),
        (300, 25.0, 25.0),
        (300, 30.0, 25.0),
        (1000, 30.0, 25.0),
        (1000, 40.0, 25.0),
        (3000, 40.0, 25.0),
        (3000, 25.0, 25.0),
        (300, 30.0, 40.0),
        (3000, 30.0, 40.0),
    ] {
        let s = build(
            12_000 + len,
            &[
                (0, 0.0),
                (6000, 0.0),
                (6000, -depth),
                (6000 + len, -depth),
                (6000 + len, 0.0),
            ],
            floor,
            None,
        );
        let r = eq_run(&s);
        let o = over(&r, 5950, 6000 + len);
        println!("fade {len} sym −{depth} dB, floor {floor}: {o:?}");
        let (m0, i0, m1, i1, drift, back, resets) = o;
        if !(m0 == EqMode::Lms
            && i0 < -18.0
            && m1 == EqMode::Lms
            && i1 < -17.0
            && drift < 0.01
            && back.is_some_and(|n| n <= 128)
            && resets == 0)
        {
            fails.push(format!("{len} sym −{depth} dB floor {floor}: {o:?}"));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// Slow fades: ramps of 1000…8000 symbols to −30 dB, 1000 symbols there, the same ramp
/// back: held (drift < 3 %, back within 128 symbols). A fast 200-symbol ramp drifts a
/// little (measured ISI −17.2 dB at the end, back after 280 symbols): within 500.
#[test]
fn slow_fades_hold_the_taps() {
    let mut fails = Vec::new();
    for (ramp, max_back, max_drift) in [
        (200usize, 500usize, 0.03f32),
        (1000, 128, 0.03),
        (3000, 128, 0.03),
        (8000, 128, 0.03),
    ] {
        let n = 6000 + 2 * ramp + 1000 + 6000;
        let s = build(
            n,
            &[
                (0, 0.0),
                (6000, 0.0),
                (6000 + ramp, -30.0),
                (7000 + ramp, -30.0),
                (7000 + 2 * ramp, 0.0),
            ],
            40.0,
            None,
        );
        let r = eq_run(&s);
        let o = over(&r, 5950, 7000 + 2 * ramp);
        println!("ramp {ramp}: {o:?}");
        let (_, _, _, _, drift, back, resets) = o;
        if !(drift < max_drift && back.is_some_and(|n| n <= max_back) && resets == 0) {
            fails.push(format!("ramp {ramp}: {o:?}"));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// A lasting level drop of 10…15 dB (not a fade) together with a channel change: the
/// equalizer keeps adapting and converges on the new channel about as fast as with no drop
/// (measured 5392 symbols without a drop, 5392…5520 with one).
#[test]
fn level_drop_with_a_channel_change_keeps_adapting() {
    let hb = envelope(&other(), FC_IQ);
    let conv = |drop: f64| -> Option<usize> {
        let s = build(
            20_000,
            &[(0, 0.0), (6000, 0.0), (6000, -drop)],
            45.0,
            Some(6000),
        );
        let r = eq_run(&s);
        r.eq.as_ref()
            .unwrap()
            .snapshots
            .iter()
            .find(|s| {
                s.symbol > 6000 && s.mode == EqMode::Lms && residual_isi_db(&hb, &s.taps) < -17.0
            })
            .map(|s| s.symbol - 6000)
    };
    let base = conv(0.0).expect("converges without a drop");
    for drop in [10.0, 12.0, 15.0] {
        let c = conv(drop);
        println!("drop {drop} dB: converged on the new channel after {c:?} (no drop: {base})");
        assert!(
            c.is_some_and(|n| n <= base + 1000),
            "drop {drop}: {c:?} vs {base}"
        );
    }
}

/// A lasting level drop on the same channel (the signal stays 25…40 dB over the floor): the
/// equalized output must not stay degraded. Asserted: the MER over symbols 7000…13 000
/// (1000…7000 after the drop) within 3 dB of the MER before it, for drops of 10…15 dB; for
/// drops of 20 and 25 dB (taken as a fade first) back within 3 dB by 8192 + 1000 symbols
/// after the drop ([`EQ_FADE_MAX`], not frozen for ever).
///
/// BUG (found by the tester after 580000c): a lasting drop of 15…17 dB, below the 20 dB
/// fade threshold, is still taken as a fade and freezes the input AGC for `EQ_FADE_MAX` =
/// 8192 symbols: measured MER 13.9 dB (15 dB drop) and 2.4 dB (17 dB drop) instead of
/// ≈ 20 dB from the drop until 6000 + 8192. The 4-strobe short-term power
/// (`EQ_FADE_SHORT`) of the noisy strobes dips under −20 dB, the guard enters a fade and
/// cannot leave it (needs −10 dB) until the re-anchor. At 20 and 25 dB the output is lost for
/// the 8192 symbols too (MER 1.6 / 0.5 dB) on a signal still 25…30 dB over the floor; that
/// part is what P-46 now specifies (not asserted) but is worth a shorter limit.
///
/// [`EQ_FADE_MAX`]: sa_analysis::phaseplane::equalizer::EQ_FADE_MAX
#[test]
fn lasting_level_drop_is_followed() {
    let mut fails = Vec::new();
    for drop in [10.0, 12.0, 15.0, 17.0, 20.0, 25.0] {
        let s = build(26_000, &[(0, 0.0), (6000, 0.0), (6000, -drop)], 50.0, None);
        let r = eq_run(&s);
        let before = mer(&r, 4000, 6000);
        let soon = mer(&r, 7000, 13_000);
        let late = mer(&r, 6000 + 8192 + 1000, 25_000);
        println!(
            "drop {drop} dB: MER before {before:.1}, 1000…7000 after {soon:.1}, after re-anchor {late:.1}"
        );
        if drop < 20.0 && soon < before - 3.0 {
            fails.push(format!(
                "drop {drop} dB: MER {before:.1} → {soon:.1} for thousands of symbols"
            ));
        }
        if late < before - 3.0 {
            fails.push(format!(
                "drop {drop} dB: MER {before:.1} → {late:.1} even after the re-anchor"
            ));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// Impulses (40 samples = 5 symbols of a constant `amp·(1 − j)`, the signal's amplitude is
/// ≈ 0.3) in the middle of the min-phase record at 30 dB, and one inside the warm-up (symbol
/// 20): no reset, and P-46's outlier guard holds the converged taps over the impulse (LMS,
/// residual ISI ≤ −17 dB on the first snapshot after it, back within 256 symbols); the run
/// ends converged. (The run's MER / lock statistics drop to the floor for impulses of 40 dB
/// and more with and without the equalizer — the impulse is inside the statistics region —
/// so they are not asserted here.)
///
/// BUG (found by the tester, already in 48cd928, not from the fade fix): an impulse ≈ 40 dB
/// over the signal (`amp` 30) throws the taps away: ISI −20 → −7 dB, back to CMA, still
/// −17 dB 2000 symbols later; the equalized output needs ≈ 2500 symbols to recover (block
/// MER 20 → 5, 5, 11, 13, 16 dB per 500 symbols). At 30 dB (`amp` 10) the taps are held
/// (back after 59 symbols); at 60 dB (`amp` 300) they move a little (ISI −14.5 dB just after,
/// back after 315 symbols). Suspected: the input AGC's power watchdog divides the gain by the
/// impulse's power, the strobes after it (the RRC tails of the impulse and then the signal
/// itself, 20…40 dB down) are within the guards' 20 dB limits relative to a running power
/// that the impulse already moved, and CMA / LMS adapt on them.
#[test]
fn impulses_hold_the_taps() {
    let h = envelope(&minphase(), FC_IQ);
    let mut fails = Vec::new();
    for (at, amp) in [
        (8000usize, 10.0f32),
        (8000, 30.0),
        (8000, 300.0),
        (20, 300.0),
    ] {
        let s = build(14_000, &[(0, 0.0)], 30.0, None);
        let Samples::Complex(v) = &s.samples else {
            unreachable!()
        };
        let mut v = v.to_vec();
        for x in &mut v[at * SPS..at * SPS + 40] {
            *x = Complex32::new(amp, -amp);
        }
        let s = Signal::new(Samples::Complex(v.into()), SR, "impulse");
        let r = eq_run(&s);
        let e = r.eq.as_ref().unwrap();
        let end_isi = residual_isi_db(&h, &e.taps);
        let mut msg = format!(
            "impulse {amp} at {at}: resets {}, final {:?} ISI {end_isi:.1}",
            e.resets, e.mode
        );
        let mut ok = e.resets == 0 && e.mode == EqMode::Lms && end_isi < -18.0;
        if at > 1000 {
            let next = e.snapshots.iter().find(|s| s.symbol > at + 5).unwrap();
            let (_, _, _, _, _, back, _) = over(&r, at - 50, at + 5);
            let isi = residual_isi_db(&h, &next.taps);
            msg.push_str(&format!(
                "; after it {:?} ISI {isi:.1}, back after {back:?}",
                next.mode
            ));
            ok &= next.mode == EqMode::Lms && isi < -17.0 && back.is_some_and(|n| n <= 256);
        }
        println!("{msg}");
        if !ok {
            fails.push(msg);
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// A lasting level step *up* of 6…20 dB (noise floor 45 dB under the higher level): the
/// equalized output must be back within 3 dB of its MER before the step within 300 symbols
/// (5 blocks of 100 in a row).
///
/// BUG (found by the tester, regression of 27cbcde): steps of 10…16 dB, just over the new
/// impulse threshold (`EQ_IMPULSE` = 10 dB), take 500…1400 symbols (measured: 10/11/12 dB
/// 500, 13 dB 800, 14 dB 1000, 16 dB 1400; 6…9 dB and 20 dB 100…300). At 580000c the 12 dB
/// step took ≈ 100 symbols. The taps are held fine (ISI −19…−20 dB throughout); the output
/// level is what is wrong. Suspected: the strobe power after such a step (varying by several
/// dB with the data and the ISI) straddles 10× the reference, so the "more than
/// `EQ_IMPULSE_MAX` = 32 in a row" count keeps restarting; the strobes over the threshold
/// do not reach the AGC and keep a held strobe in the line, until the reference creeps up
/// (`EQ_FADE_REF` = 1024 strobes).
#[test]
fn level_step_up_is_followed() {
    let mut fails = Vec::new();
    for up in [6.0, 9.0, 10.0, 12.0, 14.0, 16.0, 20.0] {
        let s = build(12_000, &[(0, -up), (6000, -up), (6000, 0.0)], 45.0, None);
        let r = eq_run(&s);
        let before = mer(&r, 5000, 6000);
        let back = (0..60)
            .map(|i| 6000 + i * 100)
            .find(|&k| (0..5).all(|j| mer(&r, k + j * 100, k + j * 100 + 100) >= before - 3.0))
            .map(|k| k - 6000);
        println!("step up {up} dB: MER before {before:.1}, back after {back:?} symbols");
        if !back.is_some_and(|n| n <= 300) {
            fails.push(format!("step up {up} dB: back after {back:?} symbols"));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// A V selection that starts 2000 symbols before the burst (noise only, 45 dB under it): the
/// equalizer must converge on the burst about as fast as with the selection at the burst
/// (measured LMS from symbol 313 there): asserted LMS within 1000 symbols of the burst
/// start; on a clean channel the equalized MER within 3 dB of the run without the equalizer
/// from 600 symbols into the burst on.
///
/// BUG (found by the tester, already in 48cd928; 27cbcde improves it): CMA adapts on the
/// noise of the lead-in (residual ISI −2 dB, centre tap 0.70 when the burst starts) and then
/// crawls: LMS only 4774 symbols into the burst (48cd928: 8072), MER ≈ 7 dB instead of ≈ 20
/// for ≈ 5000 symbols. On a clean channel the equalized MER climbs from 12 to 48 dB over
/// ≈ 2000 symbols, while without the equalizer it is there after 200.
#[test]
fn burst_after_a_noise_lead_in_converges() {
    let s = build(
        14_000,
        &[(0usize, -80.0), (2000, -80.0), (2000, 0.0)],
        45.0,
        None,
    );
    let r = eq_run(&s);
    let lms = r.eq.as_ref().unwrap().lms_from;
    // Clean channel, the same lead-in.
    let a = record(
        G::Qpsk,
        Pulse::rrc(0.35),
        true,
        14_000,
        &Vec::new(),
        None,
        31,
    );
    let Samples::Complex(xa) = &a.sig.samples else {
        unreachable!()
    };
    let pw = xa.iter().map(|v| f64::from(v.norm_sqr())).sum::<f64>() / xa.len() as f64;
    let Samples::Complex(nz) =
        sa_gen::white_noise(xa.len(), (pw * 10f64.powf(-4.5)).sqrt(), true, 5)
    else {
        unreachable!()
    };
    let v: Vec<Complex32> = (0..xa.len())
        .map(|i| if i < 2000 * SPS { nz[i] } else { xa[i] + nz[i] })
        .collect();
    let c = Signal::new(Samples::Complex(v.into()), SR, "lead-in");
    let on = eq_run(&c);
    let off = demod(&c, &params(ConstellationKind::Psk, 4, FC_IQ, Some(0.35)));
    let (m_on, m_off) = (mer(&on, 2600, 4000), mer(&off, 2600, 4000));
    println!(
        "multipath: LMS from {lms:?}; clean: MER 600…2000 into the burst {m_on:.1} (off {m_off:.1})"
    );
    let mut fails = Vec::new();
    if !lms.is_some_and(|n| n <= 3000) {
        fails.push(format!("multipath: LMS from {lms:?} (burst at 2000)"));
    }
    if m_on < m_off - 3.0 {
        fails.push(format!(
            "clean: MER {m_on:.1} vs {m_off:.1} without the equalizer"
        ));
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// A V selection that starts 2000 symbols of noise (45 dB down) before a burst, the entered
/// carrier off by ±12 or 30 Hz, AFC on (it measures the offset correctly: −30.09 / ∓12.09 Hz
/// without the equalizer). Asserted:
/// * clean channel: the equalized MER over symbols 1000…3000 into the burst within 3 dB of
///   the run without the equalizer;
/// * min-phase channel, ±12 Hz: LMS within 1500 symbols of the burst start (no lead-in:
///   682 symbols).
///
/// BUG (found by the tester, regression of a4686b7): on the restart after the lead-in
/// ("rise ≥ 10 dB while in CMA", `mod.rs`), `self.omega = 0.0` throws the AFC's (correct)
/// carrier offset away and the PLL has to pull the whole offset in. Clean channel, block MER
/// per 1000 symbols from the burst on: 30 Hz `−33 7 7 7 7 7` (27cbcde: `−35 29 42 48 49 49`,
/// equalizer off: `5 42 44 45 44 44`); ±12 Hz `−31 9 33 48` / `−33 9 48 48` (27cbcde:
/// `−35 29 42 48`). Min-phase channel: LMS 3282 / 4410 symbols into the burst at ±12 Hz, no
/// lock at all at 30 Hz.
#[test]
fn noise_lead_in_keeps_the_afc_carrier() {
    let mut fails = Vec::new();
    for df in [12.0, -12.0, 30.0] {
        let lead = 2000;
        let a = record(
            G::Qpsk,
            Pulse::rrc(0.35),
            true,
            lead + 12_000,
            &Vec::new(),
            None,
            31,
        );
        let Samples::Complex(xa) = &a.sig.samples else {
            unreachable!()
        };
        let pw = xa.iter().map(|v| f64::from(v.norm_sqr())).sum::<f64>() / xa.len() as f64;
        let Samples::Complex(nz) =
            sa_gen::white_noise(xa.len(), (pw * 10f64.powf(-4.5)).sqrt(), true, 5)
        else {
            unreachable!()
        };
        let v: Vec<Complex32> = (0..xa.len())
            .map(|i| if i < lead * SPS { nz[i] } else { xa[i] + nz[i] })
            .collect();
        let s = Signal::new(Samples::Complex(v.into()), SR, "lead-in");
        let p = params(ConstellationKind::Psk, 4, FC_IQ + df, Some(0.35));
        let off = demod(&s, &p);
        let on = demod(&s, &with_eq(p, 11, 0.02));
        let (m_on, m_off) = (
            mer(&on, lead + 1000, lead + 3000),
            mer(&off, lead + 1000, lead + 3000),
        );
        println!("clean, Δf {df}: MER 1000…3000 into the burst {m_on:.1} (off {m_off:.1})");
        if m_on < m_off - 3.0 {
            fails.push(format!(
                "clean Δf {df}: MER {m_on:.1} vs {m_off:.1} without the equalizer"
            ));
        }
        if df.abs() < 20.0 {
            let s = build(
                lead + 12_000,
                &[(0usize, -80.0), (lead, -80.0), (lead, 0.0)],
                45.0,
                None,
            );
            let r = demod(&s, &with_eq(p, 11, 0.02));
            let lms = r.eq.as_ref().unwrap().lms_from;
            println!("min-phase, Δf {df}: LMS from {lms:?} (burst at {lead})");
            if !lms.is_some_and(|n| n <= lead + 1500) || !r.stats.carrier_locked {
                fails.push(format!(
                    "min-phase Δf {df}: LMS from {lms:?}, locked {}",
                    r.stats.carrier_locked
                ));
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// A noise gap longer than `EQ_FADE_MAX` (9000 and 10 000 symbols, the record-wide floor
/// 25 dB down) between two bursts: after the re-anchor on the noise the equalizer adapts on
/// it (allowed), but when the burst returns ≥ 10 dB above it should start over as after a
/// noise lead-in and be back (LMS, ISI ≤ −17 dB) within 1000 symbols (a fresh start: ≈ 700).
///
/// BUG (found by the tester; already slow in 27cbcde, slightly slower since a4686b7): the
/// restart of a4686b7 does not fire after a long mid-record gap. Measured: the taps at the
/// end of the gap are in CMA with ISI −10 / −13 dB and need 3136 / 3304 symbols (27cbcde:
/// 2688 / 2280); the block MER per 100 symbols after the gap is 5…9 dB instead of ≈ 19.
#[test]
fn burst_after_a_long_noise_gap_reconverges() {
    let mut fails = Vec::new();
    for gap in [9000usize, 10_000] {
        let s = build(
            12_000 + gap,
            &[
                (0, 0.0),
                (6000, 0.0),
                (6000, -80.0),
                (6000 + gap, -80.0),
                (6000 + gap, 0.0),
            ],
            25.0,
            None,
        );
        let r = eq_run(&s);
        let o = over(&r, 5950, 6000 + gap);
        println!("noise gap {gap}: {o:?}");
        if !o.5.is_some_and(|n| n <= 1000) || o.6 != 0 {
            fails.push(format!(
                "noise gap {gap}: back after {:?} symbols, resets {}",
                o.5, o.6
            ));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}
