//! P-35 stage 1, P-46…P-48: the adaptive equalizer inside the demodulator, on sa-gen signals
//! through a known multipath channel.

use super::*;

const SR: f64 = 8000.0;
const BR: f64 = 1000.0;
const FC: f64 = 1800.0;

/// The test channel `h = [1, 0.4·e^{jπ/3}, 0.2]` (symbol-spaced).
fn channel() -> Vec<(f64, (f64, f64))> {
    let a = std::f64::consts::FRAC_PI_3;
    vec![
        (0.0, (1.0, 0.0)),
        (1.0, (0.4 * a.cos(), 0.4 * a.sin())),
        (2.0, (0.2, 0.0)),
    ]
}

fn h() -> Vec<C64> {
    channel()
        .iter()
        .map(|&(_, (re, im))| C64::new(re, im))
        .collect()
}

/// Real record, RRC 0.35, 1000 Bd at 1800 Hz, 8 kHz, `snr` dB over the band.
fn signal(c: sa_gen::Constellation, multipath: bool, snr: f64, symbols: usize) -> Signal {
    let p = sa_gen::ShapedParams {
        constellation: c,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: FC,
        baud: BR,
        len: (symbols as f64 * SR / BR) as usize,
        amp: 0.3,
        complex: false,
        seed: 41,
    };
    let x = sa_gen::shaped_with(
        &p,
        &sa_gen::ShapedExtra {
            channel: if multipath { channel() } else { Vec::new() },
            ..sa_gen::ShapedExtra::default()
        },
    );
    Signal::new(sa_gen::add_awgn(&x, snr, 42), SR, "eq")
}

fn params(kind: ConstellationKind, n_ary: u32, eq: bool) -> DemodParams {
    DemodParams {
        carrier: FC,
        br: BR,
        n_ary,
        kind,
        pll: PllSpeed::Medium,
        eq: EqParams {
            enabled: eq,
            ..EqParams::default()
        },
        ..DemodParams::default()
    }
}

fn demod(s: &Signal, p: &DemodParams) -> DemodResult {
    demodulate(s, &Selection::default(), p, &sa_dsp::no_progress).unwrap()
}

fn c64(v: Complex32) -> C64 {
    C64::new(f64::from(v.re), f64::from(v.im))
}

/// Inter-symbol energy of `h ⊛ w` relative to its main tap, dB.
fn residual_isi_db(w: &[Complex32]) -> f64 {
    let h = h();
    let mut c = vec![C64::new(0.0, 0.0); w.len() + h.len() - 1];
    for (i, wi) in w.iter().enumerate() {
        for (j, hj) in h.iter().enumerate() {
            c[i + j] += c64(*wi) * hj;
        }
    }
    let p: Vec<f64> = c.iter().map(|v| v.norm_sqr()).collect();
    let main = p.iter().copied().fold(0.0, f64::max);
    let rest: f64 = p.iter().sum::<f64>() - main;
    10.0 * (rest / main).log10()
}

/// |cos| of the angle between the taps and the channel's zero-forcing inverse placed from
/// the centre tap on (`g_0 = 1`, `g_n = −(h_1·g_{n−1} + h_2·g_{n−2})`): 1 = the same up to
/// a complex gain.
fn inverse_match(w: &[Complex32]) -> f64 {
    let h = h();
    let d = w.len() / 2;
    let mut g = vec![C64::new(0.0, 0.0); w.len()];
    let mut inv: Vec<C64> = Vec::new();
    for n in 0..w.len() - d {
        let mut v = if n == 0 {
            C64::new(1.0, 0.0)
        } else {
            C64::new(0.0, 0.0)
        };
        for k in 1..h.len() {
            if n >= k {
                v -= h[k] * inv[n - k];
            }
        }
        inv.push(v);
        g[d + n] = v;
    }
    let dot: C64 = w.iter().zip(&g).map(|(a, b)| c64(*a) * b.conj()).sum();
    let nw: f64 = w.iter().map(|a| f64::from(a.norm_sqr())).sum();
    let ng: f64 = g.iter().map(|b| b.norm_sqr()).sum();
    dot.norm() / (nw * ng).sqrt()
}

/// P-46 acceptance: QPSK and QAM-16 through `h = [1, 0.4·e^{jπ/3}, 0.2]` at 25 dB: without
/// the equalizer the carrier does not lock (MER ≈ 7 dB, the ISI); with it the MER rises by
/// more than 10 dB, the carrier locks, the mode ends in LMS and the taps approximate the
/// channel's inverse (residual ISI of `h ⊛ w` ≤ −20 dB, ≥ 0.95 match with the truncated
/// zero-forcing inverse).
#[test]
fn multipath_qpsk_and_qam16_are_equalized() {
    for (c, kind) in [
        (sa_gen::Constellation::Qpsk, ConstellationKind::Psk),
        (sa_gen::Constellation::Qam16, ConstellationKind::Qam16),
    ] {
        let s = signal(c, true, 25.0, 12000);
        let off = demod(&s, &params(kind, 4, false));
        let on = demod(&s, &params(kind, 4, true));
        assert!(off.eq.is_none());
        assert!(
            !off.stats.carrier_locked && off.stats.mer_db < 10.0,
            "{c:?} {:?}",
            off.stats
        );
        let e = on.eq.as_ref().expect("equalizer report");
        assert!(on.stats.carrier_locked, "{c:?} {:?}", on.stats);
        assert!(
            on.stats.mer_db > off.stats.mer_db + 10.0,
            "{c:?}: {} vs {}",
            on.stats.mer_db,
            off.stats.mer_db
        );
        assert!(e.mer_before_db < 10.0, "{c:?} {}", e.mer_before_db);
        assert!(e.gain_db() > 10.0, "{c:?} gain {}", e.gain_db());
        assert!((e.mer_after_db - on.stats.mer_db).abs() < 1.0, "{c:?}");
        assert_eq!(e.mode, EqMode::Lms, "{c:?}");
        assert!(
            e.lms_from.is_some_and(|n| n < 6000),
            "{c:?} {:?}",
            e.lms_from
        );
        assert_eq!(e.resets, 0);
        let isi = residual_isi_db(&e.taps);
        assert!(isi < -20.0, "{c:?}: residual ISI {isi:.1} dB");
        let m = inverse_match(&e.taps);
        assert!(m > 0.95, "{c:?}: match {m:.3} {:?}", e.taps);
        // Without the channel's ISI the unequalized strobes would have read the same as the
        // equalized ones; their fit is the ISI-limited value.
        assert!((e.mer_before_db - off.stats.mer_db).abs() < 2.0, "{c:?}");
    }
}

/// P-46: on a clean signal the equalizer costs less than 0.5 dB of MER and its taps stay at
/// the centre spike (off-centre energy ≤ −20 dB).
#[test]
fn clean_signal_loses_nothing() {
    for (c, kind, n) in [
        (sa_gen::Constellation::Bpsk, ConstellationKind::Psk, 2),
        (sa_gen::Constellation::Qpsk, ConstellationKind::Psk, 4),
        (sa_gen::Constellation::Qam16, ConstellationKind::Qam16, 4),
    ] {
        let s = signal(c, false, 25.0, 8000);
        let off = demod(&s, &params(kind, n, false));
        let on = demod(&s, &params(kind, n, true));
        let e = on.eq.as_ref().unwrap();
        assert!(on.stats.carrier_locked, "{c:?}");
        assert!(
            on.stats.mer_db > off.stats.mer_db - 0.5,
            "{c:?}: {} vs {}",
            on.stats.mer_db,
            off.stats.mer_db
        );
        assert!(e.gain_db().abs() < 0.5, "{c:?} {}", e.gain_db());
        let d = e.taps.len() / 2;
        let side: f32 = e
            .taps
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != d)
            .map(|(_, w)| w.norm_sqr())
            .sum();
        let ratio = 10.0 * f64::from(side / e.taps[d].norm_sqr()).log10();
        assert!(ratio < -20.0, "{c:?}: {ratio:.1} dB {:?}", e.taps);
        assert_eq!(e.mode, EqMode::Lms);
    }
}

/// The equalizer's delay is compensated: the symbols keep their place in the record (the
/// same decisions as without it on a clean signal, the same count, one per strobe, also over
/// two passes), and the trajectory is the equalized one, aligned with the symbols.
#[test]
fn symbols_and_trajectory_stay_aligned() {
    let s = signal(sa_gen::Constellation::Qpsk, false, 25.0, 6000);
    for passes in [1, 2] {
        let mut p = params(ConstellationKind::Psk, 4, false);
        p.passes = passes;
        let off = demod(&s, &p);
        p.eq.enabled = true;
        let on = demod(&s, &p);
        assert_eq!(on.symbols.len(), off.symbols.len());
        assert_eq!(on.stats.symbols, off.stats.symbols);
        assert_eq!(on.pass_starts, off.pass_starts);
        assert!(!on.truncated);
        let same = off
            .symbols
            .iter()
            .zip(&on.symbols)
            .filter(|(a, b)| a.index == b.index)
            .count();
        assert!(
            same + 2 >= off.symbols.len(),
            "{same} of {}",
            off.symbols.len()
        );
        assert_eq!(on.trajectory.len(), off.trajectory.len());
        let n = 8 * 4000;
        let mse = off
            .trajectory
            .iter()
            .zip(&on.trajectory)
            .skip(8 * 1000)
            .take(n)
            .map(|(a, b)| (a - b).norm_sqr())
            .sum::<f32>()
            / n as f32;
        assert!(mse < 1e-3, "trajectory mse {mse}");
    }
}

/// Divergence guard (P-46): μ = 1 makes CMA unstable on the multipath QPSK: the taps are
/// reset to the centre spike again and again, every reset is counted, and the run still
/// ends with finite symbols and taps.
#[test]
fn divergence_is_reset_and_reported() {
    let s = signal(sa_gen::Constellation::Qpsk, true, 25.0, 6000);
    let mut p = params(ConstellationKind::Psk, 4, true);
    p.eq.mu = 1.0;
    let r = demod(&s, &p);
    let e = r.eq.as_ref().unwrap();
    assert!(e.resets > 0, "{e:?}");
    assert!(e.last_reset.is_some());
    assert_eq!(r.symbols.len(), r.stats.symbols);
    assert!(r.symbols.iter().all(|x| x.z.is_finite()));
    let energy: f32 = e.taps.iter().map(|w| w.norm_sqr()).sum();
    assert!(energy.is_finite() && f64::from(energy) <= equalizer::EQ_MAX_TAP_ENERGY);
    // μ out of range is refused.
    p.eq.mu = 1.5;
    assert!(demodulate(&s, &Selection::default(), &p, &sa_dsp::no_progress).is_err());
    p.eq.mu = 0.02;
    p.eq.taps = 10;
    assert!(demodulate(&s, &Selection::default(), &p, &sa_dsp::no_progress).is_err());
}

/// An impulse in the record (40 samples at 10⁶) does not throw the converged taps away (the
/// outlier guard holds them): no reset, and the equalizer ends converged.
#[test]
fn impulse_holds_the_taps() {
    let s = signal(sa_gen::Constellation::Qpsk, true, 25.0, 12000);
    let mut v = s.samples.as_real().unwrap().to_vec();
    for x in &mut v[48000..48040] {
        *x = 1e6;
    }
    let s = Signal::new(v.into(), SR, "spike");
    let r = demod(&s, &params(ConstellationKind::Psk, 4, true));
    let e = r.eq.as_ref().unwrap();
    assert_eq!(e.resets, 0);
    assert_eq!(e.mode, EqMode::Lms);
    assert!(residual_isi_db(&e.taps) < -20.0, "{:?}", e.taps);
}

/// Not available with n-Ary 1 or OQPSK: the demodulator runs without it and warns.
#[test]
fn unavailable_modes_warn() {
    let s = signal(sa_gen::Constellation::Qpsk, false, 25.0, 2000);
    let mut p = params(ConstellationKind::Psk, 1, true);
    let r = demod(&s, &p);
    assert!(r.eq.is_none());
    assert!(
        r.warnings.iter().any(|w| w.starts_with("Equalizer off")),
        "{:?}",
        r.warnings
    );
    p.n_ary = 4;
    p.offset = OffsetMode::On;
    let r = demod(&s, &p);
    assert!(r.eq.is_none());
    assert!(r.warnings.iter().any(|w| w.starts_with("Equalizer off")));
    // Auto on a plain QPSK resolves to Off: the equalizer runs.
    p.offset = OffsetMode::Auto;
    let r = demod(&s, &p);
    assert!(r.eq.is_some());
    assert!(!r.warnings.iter().any(|w| w.starts_with("Equalizer off")));
}

/// Offset Auto: one honest warning. With n-Ary 1 only the n-Ary reason (no false "OQPSK
/// detected"); on an OQPSK record the detection's reason.
#[test]
fn auto_offset_warns_once_and_truthfully() {
    let s = signal(sa_gen::Constellation::Qpsk, false, 25.0, 2000);
    let mut p = params(ConstellationKind::Psk, 1, true);
    p.offset = OffsetMode::Auto;
    let r = demod(&s, &p);
    let w: Vec<&String> = r
        .warnings
        .iter()
        .filter(|w| w.starts_with("Equalizer off"))
        .collect();
    assert_eq!(w.len(), 1, "{w:?}");
    assert!(!w[0].contains("OQPSK"), "{w:?}");
    let x = sa_gen::shaped_with(
        &sa_gen::ShapedParams {
            constellation: sa_gen::Constellation::Qpsk,
            pulse: sa_gen::Pulse::rrc(0.35),
            sample_rate: SR,
            carrier: FC,
            baud: BR,
            len: 64_000,
            amp: 0.3,
            complex: false,
            seed: 5,
        },
        &sa_gen::ShapedExtra {
            q_offset: true,
            ..sa_gen::ShapedExtra::default()
        },
    );
    let s = Signal::new(sa_gen::add_awgn(&x, 25.0, 6), SR, "oqpsk");
    let mut p = params(ConstellationKind::Psk, 4, true);
    p.offset = OffsetMode::Auto;
    let r = demod(&s, &p);
    assert_eq!(r.params.offset, OffsetMode::On);
    assert!(r.eq.is_none());
    let w: Vec<&String> = r
        .warnings
        .iter()
        .filter(|w| w.starts_with("Equalizer off"))
        .collect();
    assert_eq!(w.len(), 1, "{w:?}");
    assert!(w[0].contains("OQPSK detected"), "{w:?}");
}

/// An early stop (`stop_after`) still shifts the symbols out of the delay line: one stored
/// symbol per strobe.
#[test]
fn early_stop_flushes_the_delay_line() {
    let s = signal(sa_gen::Constellation::Qpsk, false, 25.0, 4000);
    let p = params(ConstellationKind::Psk, 4, true);
    let (sync, _) = run_sync_with(
        &s,
        (0, s.samples.len()),
        &p,
        &sa_dsp::no_progress,
        &mut SyncOptions {
            stop_after: Some(100),
            ..SyncOptions::default()
        },
    )
    .unwrap();
    assert!(sync.count >= 100 && sync.count < 4000);
    assert_eq!(sync.symbols.len(), sync.count);
}

/// The tracked values are tagged with the stored symbol they belong to: with the equalizer
/// `D` symbols earlier than the strobe count.
#[test]
fn track_points_follow_the_stored_symbols() {
    let s = signal(sa_gen::Constellation::Qpsk, false, 25.0, 4000);
    let off = demod(&s, &params(ConstellationKind::Psk, 4, false));
    let on = demod(&s, &params(ConstellationKind::Psk, 4, true));
    let d = (EqParams::default().taps / 2) as usize;
    assert_eq!(on.track.len(), off.track.len());
    let n = off.track.len() - 1;
    for (a, b) in off.track[..n].iter().zip(&on.track[..n]) {
        assert_eq!(b.symbol + d, a.symbol);
    }
    assert!(on.track.windows(2).all(|w| w[0].symbol <= w[1].symbol));
}

/// The tap snapshots follow the run: from the centre spike in CMA at symbol 0 to the final
/// taps at the end, in symbol order; `at` picks the last one at or before a symbol; NonStop
/// (AutoReset) starts the second pass from the centre spike again.
#[test]
fn snapshots_follow_the_run() {
    let s = signal(sa_gen::Constellation::Qpsk, true, 25.0, 6000);
    let mut p = params(ConstellationKind::Psk, 4, true);
    p.passes = 2;
    p.non_stop = true;
    let r = demod(&s, &p);
    let e = r.eq.as_ref().unwrap();
    let first = &e.snapshots[0];
    assert_eq!(first.symbol, 0);
    assert_eq!(first.mode, EqMode::Cma);
    assert_eq!(first.taps[first.taps.len() / 2], Complex32::new(1.0, 0.0));
    let last = e.snapshots.last().unwrap();
    assert_eq!(last.symbol, r.symbols.len());
    assert_eq!(last.taps, e.taps);
    assert!(e.snapshots.windows(2).all(|w| w[0].symbol < w[1].symbol));
    let at = e.at(1000).unwrap();
    assert!(at.symbol <= 1000 && at.symbol + equalizer::EQ_SNAPSHOT_EVERY > 1000);
    // The second pass restarts at the centre spike.
    let p2 = r.pass_starts[1];
    let before = e.at(p2 - 1).unwrap();
    assert_eq!(before.mode, EqMode::Lms);
    assert!(residual_isi_db(&before.taps) < -20.0);
    let restart = e.snapshots.iter().find(|s| s.symbol >= p2).unwrap();
    assert!(
        residual_isi_db(&restart.taps) > -15.0,
        "the second pass starts from the centre spike"
    );
}

/// The snapshots are thinned on long runs: never more than [`equalizer::EQ_MAX_SNAPSHOTS`]
/// (+ the final one), evenly spaced.
#[test]
fn snapshots_are_bounded() {
    let s = signal(sa_gen::Constellation::Bpsk, false, 25.0, 70_000);
    let mut p = params(ConstellationKind::Psk, 2, true);
    p.trajectory_symbols = 0;
    let r = demod(&s, &p);
    let e = r.eq.as_ref().unwrap();
    assert!(
        e.snapshots.len() <= equalizer::EQ_MAX_SNAPSHOTS + 1,
        "{}",
        e.snapshots.len()
    );
    assert!(e.snapshots.len() > equalizer::EQ_MAX_SNAPSHOTS / 2);
    let step = e.snapshots[1].symbol - e.snapshots[0].symbol;
    assert_eq!(step, 2 * equalizer::EQ_SNAPSHOT_EVERY);
}

/// Sessions before P-46 have no `eq` in the demodulator parameters: they load with the
/// equalizer off and the default Taps / μ.
/// P-46: after a long gap of noise (longer than EQ_FADE_MAX) the second burst comes 15 Hz
/// off through the multipath channel: the AFC measured again on it is taken (its X^M line is
/// far stronger than at the first burst's carrier), the carrier locks and the output is
/// equalized; the outputs do not spike when the burst comes back (before: |z| ≈ 100).
#[test]
fn carrier_jump_after_a_long_gap_is_measured_again() {
    let burst = |carrier: f64, seed: u64, symbols: usize| -> Vec<f32> {
        let p = sa_gen::ShapedParams {
            constellation: sa_gen::Constellation::Qpsk,
            pulse: sa_gen::Pulse::rrc(0.35),
            sample_rate: SR,
            carrier,
            baud: BR,
            len: (symbols as f64 * SR / BR) as usize,
            amp: 0.3,
            complex: false,
            seed,
        };
        let x = sa_gen::shaped_with(
            &p,
            &sa_gen::ShapedExtra {
                channel: channel(),
                ..sa_gen::ShapedExtra::default()
            },
        );
        let sa_core::Samples::Real(v) = x else {
            unreachable!()
        };
        v.to_vec()
    };
    let gap = 10_000;
    let mut v = burst(FC, 41, 6000);
    v.extend(std::iter::repeat_n(0.0f32, gap * 8));
    v.extend(burst(FC + 15.0, 43, 8000));
    let s = Signal::new(
        sa_gen::add_awgn(&sa_core::Samples::Real(v.into()), 30.0, 44),
        SR,
        "jump",
    );
    let r = demod(&s, &params(ConstellationKind::Psk, 4, true));
    let df = r.stats.afc_offset_hz.expect("measured");
    assert!((df - 15.0).abs() < 1.0, "{df}");
    let n = r.symbols.len();
    let (mut e, mut p) = (0.0f64, 0.0f64);
    for s in &r.symbols[n - 2000..] {
        let d = r.constellation.point(r.constellation.decide(s.z));
        e += f64::from((s.z - d).norm_sqr());
        p += f64::from(d.norm_sqr());
    }
    let mer = 10.0 * (p / e).log10();
    assert!(mer > 15.0, "{mer}");
    assert!((r.stats.final_carrier_hz - (FC + 15.0)).abs() < 1.0);
    // No output spike when the burst comes back (the first strobes still at the noise's
    // gain): the stored outputs stay within EQ_OUT_CLAMP of the constellation.
    let rmax = r
        .constellation
        .points()
        .iter()
        .map(|p| p.norm())
        .fold(0.0f32, f32::max);
    let t = 6000 + gap;
    let peak = r.symbols[t - 100..t + 400]
        .iter()
        .map(|s| s.z.norm())
        .fold(0.0f32, f32::max);
    assert!(peak <= equalizer::EQ_OUT_CLAMP * rmax * 1.001, "{peak}");
}

#[test]
fn old_params_load_with_the_equalizer_off() {
    let mut v = serde_json::to_value(DemodParams::default()).unwrap();
    v.as_object_mut().unwrap().remove("eq");
    let p: DemodParams = serde_json::from_value(v).unwrap();
    assert_eq!(p.eq, EqParams::default());
    assert!(!p.eq.enabled);
    let on = DemodParams {
        eq: EqParams {
            enabled: true,
            taps: 21,
            mu: 0.05,
            ..EqParams::default()
        },
        ..DemodParams::default()
    };
    let back: DemodParams = serde_json::from_str(&serde_json::to_string(&on).unwrap()).unwrap();
    assert_eq!(back, on);
}
