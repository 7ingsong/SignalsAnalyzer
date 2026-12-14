//! Tester, P-35 stage 1 / P-46 / P-47: edge cases of the PhasePlane adaptive equalizer —
//! Taps 3 / 63 and invalid counts, μ at and beyond its limits, very short selections and
//! selections touching the ends of the record, silence, a burst with a gap (digital zeros
//! and a noise floor), a carrier offset with multipath, π/4-DQPSK, the n-Ary 1 / OQPSK
//! warnings, NonStop and Continuous passes, the stored-symbol cap, cancellation, and a
//! record with a non-integer number of samples per symbol.

mod pp46t_common;
use std::ops::ControlFlow;

use pp46t_common::*;
use sa_analysis::OpError;
use sa_analysis::phaseplane::{
    self, ConstellationKind, DemodParams, DemodResult, EqMode, EqParams, OffsetMode,
    equalizer::{EQ_MAX_TAP_ENERGY, EQ_MU_DEFAULT},
};
use sa_core::{Complex32, Samples, Selection, Signal};
use sa_gen::{Constellation as G, Pulse};

fn minphase() -> Channel {
    vec![
        (0, cpx(1.0, 0.0)),
        (1, cpx(0.55, -2.0)),
        (2, cpx(0.25, 0.8)),
    ]
}

fn qpsk_p(fc: f64) -> DemodParams {
    params(ConstellationKind::Psk, 4, fc, Some(0.35))
}

fn try_demod(s: &Signal, sel: &Selection, p: &DemodParams) -> Result<DemodResult, OpError> {
    phaseplane::demodulate(s, sel, p, &sa_dsp::no_progress)
}

/// Every stored value finite; the report consistent with the result.
fn sane(r: &DemodResult) {
    assert!(
        r.symbols.iter().all(|s| s.z.is_finite()),
        "non-finite symbol"
    );
    assert!(
        r.trajectory.iter().all(|z| z.is_finite()),
        "non-finite trajectory"
    );
    assert_eq!(r.symbols.len(), r.stats.symbols.min(r.params.max_symbols));
    if let Some(e) = &r.eq {
        assert!(e.taps.iter().all(|w| w.is_finite()));
        let energy: f64 = e.taps.iter().map(|w| f64::from(w.norm_sqr())).sum();
        assert!(energy <= EQ_MAX_TAP_ENERGY, "{energy}");
        assert!(!e.snapshots.is_empty());
        assert!(e.snapshots.windows(2).all(|w| w[0].symbol < w[1].symbol));
        assert!(e.snapshots.iter().all(|s| s.taps.len() == e.taps.len()));
        assert_eq!(e.snapshots.last().unwrap().symbol, r.symbols.len());
        assert_eq!(e.snapshots.last().unwrap().taps, e.taps);
        assert!(e.at(0).is_some() && e.at(usize::MAX).is_some());
    }
}

// ---------------------------------------------------------------- Taps and μ limits

#[test]
fn invalid_taps_and_mu_are_refused_valid_limits_run() {
    let rec = record(
        G::Qpsk,
        Pulse::rrc(0.35),
        true,
        2000,
        &Vec::new(),
        Some(25.0),
        1,
    );
    let p = qpsk_p(FC_IQ);
    for taps in [0, 1, 2, 4, 10, 62, 64, 65, 1001, u32::MAX] {
        let r = try_demod(&rec.sig, &Selection::default(), &with_eq(p, taps, 0.02));
        assert!(
            matches!(r, Err(OpError::Invalid(ref m)) if m.contains("Taps")),
            "taps {taps}: {:?}",
            r.as_ref().map(|_| ())
        );
    }
    for mu in [
        0.0,
        -0.0,
        -1e-3,
        1.0 + 1e-12,
        2.0,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ] {
        let r = try_demod(&rec.sig, &Selection::default(), &with_eq(p, 11, mu));
        assert!(
            matches!(r, Err(OpError::Invalid(ref m)) if m.contains("μ")),
            "mu {mu}: {:?}",
            r.as_ref().map(|_| ())
        );
    }
    // A disabled equalizer with nonsense settings is not checked.
    let mut q = with_eq(p, 10, f64::NAN);
    q.eq.enabled = false;
    assert!(
        try_demod(&rec.sig, &Selection::default(), &q)
            .unwrap()
            .eq
            .is_none()
    );
    // The limits themselves run.
    for (taps, mu) in [(3, 1.0), (63, 1.0), (3, 1e-9), (63, f64::MIN_POSITIVE)] {
        let r = try_demod(&rec.sig, &Selection::default(), &with_eq(p, taps, mu))
            .unwrap_or_else(|e| panic!("taps {taps} μ {mu}: {e:?}"));
        sane(&r);
        assert_eq!(r.eq.as_ref().unwrap().taps.len(), taps as usize);
        assert_eq!(r.eq.as_ref().unwrap().params.mu, mu);
    }
}

/// 3 taps: a one-symbol echo is partly undone; 63 taps converge on a long record (≈ Taps/μ
/// symbols of settling) and keep the symbols in place.
#[test]
fn three_and_sixty_three_taps() {
    let ch = minphase();
    let rec = record(G::Qpsk, Pulse::rrc(0.35), true, 40_000, &ch, Some(25.0), 3);
    let p = qpsk_p(FC_IQ);
    let off = demod(&rec.sig, &p);
    let r3 = demod(&rec.sig, &with_eq(p, 3, 0.02));
    let r63 = demod(&rec.sig, &with_eq(p, 63, 0.02));
    let (e3, e63) = (r3.eq.as_ref().unwrap(), r63.eq.as_ref().unwrap());
    let h = envelope(&ch, FC_IQ);
    println!(
        "off {:.1}; 3 taps {:.1} ({:?}, ISI {:.1}); 63 taps {:.1} ({:?} from {:?}, ISI {:.1}, resets {})",
        off.stats.mer_db,
        r3.stats.mer_db,
        e3.mode,
        residual_isi_db(&h, &e3.taps),
        r63.stats.mer_db,
        e63.mode,
        e63.lms_from,
        residual_isi_db(&h, &e63.taps),
        e63.resets
    );
    sane(&r3);
    sane(&r63);
    assert!(e3.gain_db() > 3.0, "{}", e3.gain_db());
    assert!(r63.stats.carrier_locked);
    assert_eq!(e63.mode, EqMode::Lms);
    assert_eq!(e63.resets, 0);
    // 63 taps settle slowly (Taps/μ ≈ 3000 symbols) and carry more gradient noise than 11:
    // measured gain 12.7 dB (11 taps: ≈ 14 dB), residual ISI −24 dB.
    assert!(e63.gain_db() > 11.0, "{}", e63.gain_db());
    assert!(residual_isi_db(&h, &e63.taps) < -22.0);
    let (lag_off, _) = ser_second_half(&off, &rec.sent);
    let (lag63, ser63) = ser_second_half(&r63, &rec.sent);
    assert_eq!((lag63, ser63), (lag_off, 0.0));
    assert_eq!(r63.symbols.len(), off.symbols.len());
}

/// μ at the top (1.0) on a clean record: allowed; whatever it does (resets are counted), the
/// output stays finite and the symbols stay in place. μ almost 0: the taps never leave the
/// centre spike and the result equals the run without the equalizer.
#[test]
fn mu_at_its_limits() {
    let rec = record(
        G::Qpsk,
        Pulse::rrc(0.35),
        true,
        8000,
        &Vec::new(),
        Some(25.0),
        4,
    );
    let p = qpsk_p(FC_IQ);
    let off = demod(&rec.sig, &p);
    let hi = demod(&rec.sig, &with_eq(p, 11, 1.0));
    sane(&hi);
    let e = hi.eq.as_ref().unwrap();
    println!(
        "μ 1: MER {:.1} (off {:.1}) {:?} resets {}",
        hi.stats.mer_db, off.stats.mer_db, e.mode, e.resets
    );
    assert_eq!(e.resets > 0, e.last_reset.is_some());
    assert_eq!(hi.symbols.len(), off.symbols.len());
    let lo = demod(&rec.sig, &with_eq(p, 11, 1e-9));
    sane(&lo);
    let e = lo.eq.as_ref().unwrap();
    let d = e.taps.len() / 2;
    assert!(
        (e.taps[d] - Complex32::new(1.0, 0.0)).norm() < 1e-3,
        "{:?}",
        e.taps
    );
    assert!(
        (lo.stats.mer_db - off.stats.mer_db).abs() < 0.5,
        "{} vs {}",
        lo.stats.mer_db,
        off.stats.mer_db
    );
    assert!(e.gain_db().abs() < 0.1, "{}", e.gain_db());
    let (lag_off, _) = ser_second_half(&off, &rec.sent);
    assert_eq!(ser_second_half(&lo, &rec.sent), (lag_off, 0.0));
}

// ------------------------------------------------------- selections, silence, bursts

/// Selections of 16…100 symbols (fewer symbols than taps too), at the start and at the end
/// of the record: the same number of symbols as without the equalizer, all finite.
#[test]
fn very_short_selections_at_both_ends() {
    let rec = record(
        G::Qpsk,
        Pulse::rrc(0.35),
        false,
        4000,
        &minphase_real(),
        Some(25.0),
        5,
    );
    let n = rec.sig.samples.len();
    let p = qpsk_p(FC_REAL);
    for symbols in [16usize, 17, 20, 31, 40, 100] {
        let len = symbols * SPS;
        for sel in [
            Selection::default().with_time(0, len),
            Selection::default().with_time(n - len, n),
            Selection::default().with_time(n / 2, n / 2 + len),
        ] {
            let off = try_demod(&rec.sig, &sel, &p).unwrap();
            for taps in [3, 11, 63] {
                let r = try_demod(&rec.sig, &sel, &with_eq(p, taps, 0.02))
                    .unwrap_or_else(|e| panic!("{symbols} symbols, {taps} taps: {e:?}"));
                sane(&r);
                assert_eq!(
                    r.symbols.len(),
                    off.symbols.len(),
                    "{symbols} symbols {sel:?} taps {taps}"
                );
                assert_eq!(r.range, off.range);
            }
        }
    }
    // Below 16 symbols: refused the same way with and without the equalizer.
    let sel = Selection::default().with_time(0, 15 * SPS);
    assert!(try_demod(&rec.sig, &sel, &p).is_err());
    assert!(try_demod(&rec.sig, &sel, &with_eq(p, 11, 0.02)).is_err());
}

/// Real gains only for real records.
fn minphase_real() -> Channel {
    vec![
        (0, C::new(1.0, 0.0)),
        (1, C::new(0.5, 0.0)),
        (2, C::new(-0.2, 0.0)),
    ]
}

/// Silence (digital zeros, real and I/Q) and a DC-only record: no panic, finite output,
/// the taps stay at the centre spike, no reset.
#[test]
fn silence_and_dc() {
    let n = 16_000;
    let sigs = [
        (
            "zero",
            Signal::new(Samples::Real(vec![0.0f32; n].into()), SR, "zero"),
        ),
        (
            "zero iq",
            Signal::new(
                Samples::Complex(vec![Complex32::new(0.0, 0.0); n].into()),
                SR,
                "zero iq",
            ),
        ),
        (
            "dc",
            Signal::new(Samples::Real(vec![0.25f32; n].into()), SR, "dc"),
        ),
    ];
    for (name, s) in &sigs {
        let fc = if matches!(s.samples, Samples::Real(_)) {
            FC_REAL
        } else {
            FC_IQ
        };
        for (kind, na) in [(ConstellationKind::Psk, 4), (ConstellationKind::Qam16, 4)] {
            let r = demod(s, &with_eq(params(kind, na, fc, Some(0.35)), 11, 0.02));
            sane(&r);
            let e = r.eq.as_ref().unwrap();
            assert_eq!(e.resets, 0, "{}", name);
            if name.starts_with("zero") {
                let d = e.taps.len() / 2;
                assert_eq!(e.taps[d], Complex32::new(1.0, 0.0), "{}", name);
                assert_eq!(e.mode, EqMode::Cma, "{}", name);
            }
        }
    }
}

/// Two bursts through the min-phase channel (25 dB each) with a gap of `gap` symbols:
/// digital zeros (`floor_db` None) or a noise floor `floor_db` below the burst power.
/// Returns the record.
fn two_bursts(gap: usize, floor_db: Option<f64>) -> Signal {
    let ch = minphase();
    let a = record(G::Qpsk, Pulse::rrc(0.35), true, 6000, &ch, Some(25.0), 11);
    let b = record(G::Qpsk, Pulse::rrc(0.35), true, 6000, &ch, Some(25.0), 12);
    let (Samples::Complex(xa), Samples::Complex(xb)) = (&a.sig.samples, &b.sig.samples) else {
        unreachable!()
    };
    let p_sig = xa.iter().map(|v| f64::from(v.norm_sqr())).sum::<f64>() / xa.len() as f64;
    let mut v: Vec<Complex32> = xa.to_vec();
    let g0 = v.len();
    v.extend(std::iter::repeat_n(Complex32::new(0.0, 0.0), gap * SPS));
    if let Some(db) = floor_db {
        let Samples::Complex(nz) =
            sa_gen::white_noise(gap * SPS, (p_sig * 10f64.powf(db / 10.0)).sqrt(), true, 99)
        else {
            unreachable!()
        };
        for (x, n) in v[g0..].iter_mut().zip(nz.iter()) {
            *x += *n;
        }
    }
    v.extend_from_slice(xb);
    Signal::new(Samples::Complex(v.into()), SR, "bursts")
}

/// What happened to the taps over a gap: `(mode and ISI at the end of the first burst, mode
/// and ISI at the end of the gap, relative tap drift over the gap, symbols after the gap
/// until LMS with ISI ≤ −17 dB again, resets)`.
fn over_the_gap(
    gap: usize,
    floor_db: Option<f64>,
) -> (EqMode, f64, EqMode, f64, f32, Option<usize>, usize) {
    let h = envelope(&minphase(), FC_IQ);
    let s = two_bursts(gap, floor_db);
    let on = demod(&s, &with_eq(qpsk_p(FC_IQ), 11, 0.02));
    sane(&on);
    let e = on.eq.as_ref().unwrap();
    let s0 = e.at(5950).unwrap();
    let s1 = e.at(6000 + gap).unwrap();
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
        .find(|s| {
            s.symbol > 6000 + gap && s.mode == EqMode::Lms && residual_isi_db(&h, &s.taps) < -17.0
        })
        .map(|s| s.symbol - (6000 + gap));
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

/// A burst, a gap of digital zeros (3000 symbols), a burst: the silent strobes do not adapt,
/// the taps learnt on the first burst are kept and serve the second one at once.
#[test]
fn burst_with_a_silent_gap_keeps_the_taps() {
    let r = over_the_gap(3000, None);
    println!("zeros 3000: {r:?}");
    let (m0, i0, m1, i1, drift, back, resets) = r;
    assert_eq!((m0, m1), (EqMode::Lms, EqMode::Lms));
    assert!(i0 < -18.0 && i1 < -18.0);
    assert!(drift < 1e-3, "{drift}");
    assert!(back.is_some_and(|n| n <= 128), "{back:?}");
    assert_eq!(resets, 0);
}

/// P-46 "taps are held during impulses and fades": a burst, a fade to a noise floor 30…40 dB
/// down (100…3000 symbols), the burst again. The guard holds adaptation while the delay line
/// is 20 dB below the running input power, so the taps over the fade should stay those of the
/// first burst (LMS, residual ISI ≤ −17 dB), without a reset, and the second burst should be
/// equalized again within a few hundred symbols.
///
/// BUG (found by the tester): only fades shorter than about 100 symbols are held. The input
/// AGC's power watchdog (`agc_update`, `POWER_WATCH_SYMBOLS` = 32) re-normalizes the strobes
/// of the fade to unit power, the guard's running power follows them, and the equalizer
/// adapts on noise: it falls back to CMA, the taps drift and the second burst needs
/// 1700…3600 symbols to converge again. A 100-symbol fade 25 dB deep ends in a divergence
/// reset when the burst returns into the raised gain.
#[test]
fn burst_with_a_faded_gap_keeps_the_taps() {
    let mut fails = Vec::new();
    for (gap, floor) in [(100, -25.0), (300, -30.0), (1000, -30.0), (3000, -40.0)] {
        let r = over_the_gap(gap, Some(floor));
        println!("fade {gap} symbols at {floor} dB: {r:?}");
        let (m0, i0, m1, i1, drift, back, resets) = r;
        assert_eq!(m0, EqMode::Lms);
        assert!(i0 < -18.0);
        if !(m1 == EqMode::Lms
            && i1 < -17.0
            && drift < 0.02
            && resets == 0
            && back.is_some_and(|n| n <= 500))
        {
            fails.push(format!(
                "fade {gap} symbols at {floor} dB: end of fade {m1:?} ISI {i1:.1} dB, drift \
                 {drift:.3}, resets {resets}, back to LMS after {back:?} symbols"
            ));
        }
    }
    assert!(
        fails.is_empty(),
        "taps not held over the fade:\n{}",
        fails.join("\n")
    );
}

/// A carrier offset with multipath: the entered carrier 12 Hz off (AFC on), and 1.5 Hz off
/// with the AFC off (the PLL's frequency term tracks the slow rotation of the taps' input).
#[test]
fn carrier_offset_with_multipath() {
    let ch = minphase();
    let rec = record(G::Qpsk, Pulse::rrc(0.35), true, 16_000, &ch, Some(25.0), 14);
    for (df, afc) in [(12.0, true), (-12.0, true), (1.5, false), (-1.5, false)] {
        let mut p = qpsk_p(FC_IQ + df);
        p.afc = afc;
        let off = demod(&rec.sig, &p);
        let on = demod(&rec.sig, &with_eq(p, 11, 0.02));
        sane(&on);
        let e = on.eq.as_ref().unwrap();
        println!(
            "Δf {df} afc {afc}: off {:.1} on {:.1} lock {} carrier {:.2} {:?} resets {}",
            off.stats.mer_db,
            on.stats.mer_db,
            on.stats.carrier_locked,
            on.stats.final_carrier_hz,
            e.mode,
            e.resets
        );
        assert!(on.stats.carrier_locked, "Δf {df}");
        assert_eq!(e.mode, EqMode::Lms, "Δf {df}");
        assert!(on.stats.mer_db > off.stats.mer_db + 10.0, "Δf {df}");
        assert!((on.stats.final_carrier_hz - FC_IQ).abs() < 0.2, "Δf {df}");
        assert_eq!(ser_second_half(&on, &rec.sent).1, 0.0, "Δf {df}");
    }
}

/// π/4-DQPSK through the min-phase channel: decisions on its 8 points; the equalizer locks
/// and gains, a clean record loses less than 0.5 dB.
#[test]
fn pi4_dqpsk() {
    let n = 12_000;
    let (pts, _) = sa_gen::pi4_dqpsk_points(n + 64, 15);
    for (ch, snr) in [(Vec::new(), 25.0), (minphase(), 25.0)] {
        let p = sa_gen::ShapedParams {
            constellation: G::Qpsk,
            pulse: Pulse::rrc(0.35),
            sample_rate: SR,
            carrier: FC_IQ,
            baud: BR,
            len: n * SPS,
            amp: 0.3,
            complex: true,
            seed: 15,
        };
        let x = sa_gen::shaped_with(
            &p,
            &sa_gen::ShapedExtra {
                symbols: Some(pts.clone()),
                ..sa_gen::ShapedExtra::default()
            },
        );
        let s = Signal::new(
            sa_gen::add_awgn(&apply_channel(&x, &ch), snr, 16),
            SR,
            "pi4",
        );
        let dp = params(ConstellationKind::Pi4Dqpsk, 4, FC_IQ, Some(0.35));
        let off = demod(&s, &dp);
        let on = demod(&s, &with_eq(dp, 11, 0.02));
        sane(&on);
        let e = on.eq.as_ref().unwrap();
        let sent: Vec<C> = pts.iter().map(|&(a, b)| C::new(a, b)).collect();
        let (lag_off, _) = ser_second_half(&off, &sent);
        let (lag_on, ser_on) = ser_second_half(&on, &sent);
        println!(
            "π/4-DQPSK multipath {}: off {:.1} lock {} on {:.1} lock {} gain {:.1} {:?} lag {lag_off}/{lag_on} SER {ser_on}",
            !ch.is_empty(),
            off.stats.mer_db,
            off.stats.carrier_locked,
            on.stats.mer_db,
            on.stats.carrier_locked,
            e.gain_db(),
            e.mode
        );
        assert!(on.stats.carrier_locked);
        assert_eq!(e.mode, EqMode::Lms);
        assert_eq!(ser_on, 0.0);
        if ch.is_empty() {
            assert!(on.stats.mer_db > off.stats.mer_db - 0.5);
            assert_eq!(lag_on, lag_off);
        } else {
            assert!(e.gain_db() > 10.0, "{}", e.gain_db());
        }
    }
}

// ------------------------------------------------------------ availability warnings

#[test]
fn unavailable_modes_warn_and_run_without_it() {
    let rec = record(
        G::Qpsk,
        Pulse::rrc(0.35),
        true,
        3000,
        &Vec::new(),
        Some(25.0),
        17,
    );
    let base = with_eq(qpsk_p(FC_IQ), 11, 0.02);
    let off_warn = |r: &DemodResult| {
        r.warnings
            .iter()
            .filter(|w| w.starts_with("Equalizer off"))
            .count()
    };
    // n-Ary 1.
    let mut p = base;
    p.n_ary = 1;
    let r = demod(&rec.sig, &p);
    assert!(r.eq.is_none());
    assert_eq!(off_warn(&r), 1, "{:?}", r.warnings);
    assert!(p.eq_unavailable().is_some());
    // OQPSK.
    let mut p = base;
    p.offset = OffsetMode::On;
    let r = demod(&rec.sig, &p);
    assert!(r.eq.is_none());
    assert_eq!(off_warn(&r), 1, "{:?}", r.warnings);
    // Without the box no warning, whatever the mode.
    let mut p = base;
    p.n_ary = 1;
    p.eq.enabled = false;
    assert!(p.eq_unavailable().is_none());
    assert_eq!(off_warn(&demod(&rec.sig, &p)), 0);
    // Every other n-Ary / constellation runs it, without the warning.
    for (kind, na) in [
        (ConstellationKind::Psk, 2),
        (ConstellationKind::Psk, 3),
        (ConstellationKind::Psk, 8),
        (ConstellationKind::Psk, 16),
        (ConstellationKind::Qam16, 4),
        (ConstellationKind::Qam32, 4),
        (ConstellationKind::Qam64, 4),
        (ConstellationKind::Pi4Dqpsk, 4),
    ] {
        let mut p = base;
        p.kind = kind;
        p.n_ary = na;
        let r = demod(&rec.sig, &p);
        assert!(r.eq.is_some(), "{kind:?} {na}");
        assert_eq!(off_warn(&r), 0, "{kind:?} {na}");
        sane(&r);
    }
}

// --------------------------------------------------------------------------- passes

/// NonStop with 3 passes: every pass restarts the equalizer at the centre spike in CMA and
/// converges again to LMS; the passes start where they do without it. Continuous (no
/// NonStop) carries the converged taps into the next pass.
#[test]
fn nonstop_and_continuous_passes() {
    let ch = minphase();
    let rec = record(G::Qpsk, Pulse::rrc(0.35), true, 5000, &ch, Some(25.0), 18);
    let h = envelope(&ch, FC_IQ);
    for non_stop in [true, false] {
        let mut p = qpsk_p(FC_IQ);
        p.passes = 3;
        p.non_stop = non_stop;
        let off = demod(&rec.sig, &p);
        let on = demod(&rec.sig, &with_eq(p, 11, 0.02));
        sane(&on);
        let e = on.eq.as_ref().unwrap();
        assert_eq!(on.pass_starts, off.pass_starts, "non_stop {non_stop}");
        assert_eq!(on.symbols.len(), off.symbols.len());
        assert_eq!(on.pass_starts.len(), 3);
        for (i, &ps) in on.pass_starts.iter().enumerate().skip(1) {
            let end_prev = e.at(ps - 1).unwrap();
            assert_eq!(end_prev.mode, EqMode::Lms, "non_stop {non_stop} pass {i}");
            assert!(residual_isi_db(&h, &end_prev.taps) < -18.0);
            // The first snapshot at or after the pass start.
            let first = e.snapshots.iter().find(|s| s.symbol >= ps).unwrap();
            let isi = residual_isi_db(&h, &first.taps);
            println!(
                "non_stop {non_stop} pass {i} at {ps}: first snapshot {} {:?} ISI {isi:.1}",
                first.symbol, first.mode
            );
            if non_stop {
                assert!(isi > -12.0, "pass {i} restarts at the centre spike: {isi}");
                if first.symbol == ps {
                    let d = first.taps.len() / 2;
                    assert_eq!(first.taps[d], Complex32::new(1.0, 0.0));
                    assert_eq!(first.mode, EqMode::Cma);
                }
            } else {
                assert_eq!(first.mode, EqMode::Lms, "pass {i} keeps the taps");
                assert!(isi < -18.0, "pass {i} keeps the taps: {isi}");
            }
        }
        assert_eq!(e.mode, EqMode::Lms);
        assert!(on.stats.carrier_locked);
        // No decision error over the last 2000 symbols of the last pass (NonStop: the pass
        // has converged again by then).
        let n = on.symbols.len();
        let (_, share) = align(
            &on,
            &concat3(&rec.sent, on.pass_starts[1]),
            n - 2000,
            n - 16,
        );
        assert_eq!(share, 1.0, "non_stop {non_stop}");
    }
}

/// The sent symbols repeated per pass (pass length `n`).
fn concat3(sent: &[C], n: usize) -> Vec<C> {
    let one: Vec<C> = sent.iter().copied().take(n).collect();
    let mut v = one.clone();
    v.extend_from_slice(&one);
    v.extend_from_slice(&one);
    v
}

// ------------------------------------------------------- caps, cancellation, odd SR

/// With the stored-symbol cap below the record, the report covers the stored symbols.
#[test]
fn stored_symbol_cap() {
    let rec = record(
        G::Qpsk,
        Pulse::rrc(0.35),
        true,
        6000,
        &minphase(),
        Some(25.0),
        19,
    );
    let mut p = with_eq(qpsk_p(FC_IQ), 11, 0.02);
    p.max_symbols = 1000;
    p.trajectory_symbols = 300;
    let r = demod(&rec.sig, &p);
    assert!(r.truncated);
    assert_eq!(r.symbols.len(), 1000);
    assert_eq!(r.trajectory.len(), 300 * phaseplane::TRAJ_PTS);
    sane(&r);
    let e = r.eq.as_ref().unwrap();
    assert!(e.snapshots.iter().all(|s| s.symbol <= 1000));
    // The statistics still see the whole record: the equalizer converged.
    assert_eq!(e.mode, EqMode::Lms);
    assert!(r.stats.carrier_locked);
}

/// Cancelling mid-job returns `Cancelled` without a panic.
#[test]
fn cancellation_mid_job() {
    let rec = record(
        G::Qpsk,
        Pulse::rrc(0.35),
        true,
        40_000,
        &minphase(),
        Some(25.0),
        20,
    );
    let p = with_eq(qpsk_p(FC_IQ), 21, 0.02);
    let calls = std::sync::atomic::AtomicUsize::new(0);
    let prog = |f: f32| {
        calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if f > 0.3 {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    };
    let r = phaseplane::demodulate(&rec.sig, &Selection::default(), &p, &prog);
    assert!(matches!(r, Err(OpError::Cancelled)), "{:?}", r.map(|_| ()));
}

/// A record whose symbol does not span an integer number of samples (44.1 kHz, 2400 Bd,
/// 18.375 samples per symbol) through a symbol-spaced echo made by sa-gen's channel.
#[test]
fn non_integer_samples_per_symbol() {
    let sr = 44_100.0;
    let br = 2400.0;
    let x = sa_gen::shaped_with(
        &sa_gen::ShapedParams {
            constellation: G::Qam16,
            pulse: Pulse::rrc(0.25),
            sample_rate: sr,
            carrier: 9000.0,
            baud: br,
            len: (14_000.0 * sr / br) as usize,
            amp: 0.3,
            complex: false,
            seed: 22,
        },
        &sa_gen::ShapedExtra {
            channel: vec![(0.0, (1.0, 0.0)), (1.0, (-0.3, 0.35)), (2.0, (0.0, 0.15))],
            ..sa_gen::ShapedExtra::default()
        },
    );
    let s = Signal::new(sa_gen::add_awgn(&x, 30.0, 23), sr, "44k1");
    let p = DemodParams {
        carrier: 9000.0,
        br,
        kind: ConstellationKind::Qam16,
        rrc: Some(0.25),
        ..DemodParams::default()
    };
    let off = demod(&s, &p);
    let on = demod(
        &s,
        &DemodParams {
            eq: EqParams {
                enabled: true,
                ..EqParams::default()
            },
            ..p
        },
    );
    sane(&on);
    let e = on.eq.as_ref().unwrap();
    println!(
        "44.1 kHz QAM-16: off {:.1} lock {} → on {:.1} lock {} gain {:.1} {:?}",
        off.stats.mer_db,
        off.stats.carrier_locked,
        on.stats.mer_db,
        on.stats.carrier_locked,
        e.gain_db(),
        e.mode
    );
    assert!(on.stats.carrier_locked);
    assert_eq!(e.mode, EqMode::Lms);
    assert!(e.gain_db() > 8.0);
    assert_eq!(on.symbols.len(), off.symbols.len());
    let _ = EQ_MU_DEFAULT;
}
