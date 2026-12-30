//! Tester, K-4: the confidence rules through the public `classify::rules::decide` on
//! hand-made feature vectors and tool summaries — the boundaries of the MSK h rule (h within
//! 0.1 of ½ with an MFSK / Square clock, 0.05 with an Envelope clock, ADP confidence ≥ 0.7),
//! and invariants of the confidence model on randomised inputs (never above the guess cap
//! without a confirmation, `s·(1 − κ·min(1, s_rival/s))` with κ ∈ {¼, ½}, "unknown" below 0.3,
//! noise-like never above 0.45).

use sa_analysis::classify::rules::decide;
use sa_analysis::classify::{
    AdpSummary, AofSummary, Features, GUESS_CAP, PseudoSummary, Ranked, SignalClass, Tools,
    UNKNOWN_BELOW, XnSummary,
};
use sa_analysis::measure::Detector;
use sa_gen::Rng;

/// A clean constant-envelope hump around 1800 Hz, 20 dB in-band SNR.
fn feats() -> Features {
    Features {
        duration_s: 10.0,
        sample_rate: 8000.0,
        iq: false,
        nonfinite: 0,
        band: (1000.0, 2600.0),
        floor_db: -80.0,
        snr_db: 20.0,
        floor_rise_db: 0.0,
        flat_passband: false,
        occupied: None,
        active_band: (1200.0, 2400.0),
        flatness: 0.3,
        lines: Vec::new(),
        strongest_line_share: 0.0,
        line_share: 0.0,
        residual_snr_db: 20.0,
        am_symmetry: 0.0,
        kurtosis: 1.0,
        kurtosis_corrected: 1.0,
        duty: 1.0,
        bursts: 0,
        median_burst_s: None,
        on_off_db: 0.0,
        level_std_db: 0.2,
        centroid_spread: 0.0,
        chirp_share: 0.0,
        chirp_rate_hz_s: None,
        dropout_share: 0.0,
        line_cluster_share: 0.0,
        cluster_residual_snr_db: 99.0,
        sideband_symmetry: 0.0,
        kurtosis_normalised: 1.0,
    }
}

fn adp(br: f64, confidence: f64, det: Detector) -> AdpSummary {
    AdpSummary {
        br: Some(br),
        confidence,
        detector: Some(det),
        both: false,
        periodicity: None,
        pulse_prf: None,
        burst_rate: None,
        bursty: false,
        duty: None,
        seconds: 10.0,
    }
}

fn aof(tones: &[f64]) -> AofSummary {
    AofSummary {
        tones: tones.to_vec(),
        counts: vec![100; tones.len()],
        spacing: None,
        grid_n: Some(tones.len()),
        quality: 0.5,
        good_fraction: 0.95,
        min_element_s: None,
        run_p25_s: None,
        tone_run_p90_s: Vec::new(),
        track_period: None,
        run_grid: None,
        block: 64,
        seconds: 10.0,
    }
}

/// Two AOF tones `h·br` apart around 1800 Hz with an ADP clock `br`.
fn two_tones(h: f64, br: f64, conf: f64, det: Detector) -> Tools {
    let shift = h * br;
    Tools {
        adp: Some(adp(br, conf, det)),
        aof: Some(aof(&[1800.0 - shift / 2.0, 1800.0 + shift / 2.0])),
        ..Tools::default()
    }
}

fn msk(r: &[Ranked]) -> Option<&Ranked> {
    r.iter().find(|x| x.class == SignalClass::Msk)
}

const EPS: f64 = 1e-9;

/// K-4: with an Envelope clock an MSK from the shift is confirmed only for h within 0.05 of
/// ½; between 0.05 and 0.1 it is a guess (≤ 0.45) and FSK-2 leads; beyond 0.1 no MSK at all.
#[test]
fn msk_h_with_envelope_clock() {
    let f = feats();
    let br = 600.0;
    for h in [0.5, 0.46, 0.54, 0.451, 0.549] {
        let (r, p) = decide(&f, &two_tones(h, br, 0.8, Detector::Envelope));
        assert_eq!(r[0].class, SignalClass::Msk, "h {h}: {r:?}");
        assert!(r[0].confidence > GUESS_CAP, "h {h}: {r:?}");
        assert!(p.br.is_some_and(|b| (b - br).abs() < 1e-6), "h {h}: {p:?}");
    }
    for h in [0.44, 0.56, 0.42, 0.58, 0.405, 0.595] {
        let (r, _) = decide(&f, &two_tones(h, br, 0.8, Detector::Envelope));
        let m = msk(&r).unwrap_or_else(|| panic!("h {h}: an MSK guess expected: {r:?}"));
        assert!(m.confidence <= GUESS_CAP + EPS, "h {h}: {m:?}");
        assert!(
            m.evidence
                .iter()
                .any(|e| e.contains("no specific confirmation")),
            "h {h}: {m:?}"
        );
        assert_eq!(r[0].class, SignalClass::Fsk2, "h {h}: {r:?}");
    }
    for h in [0.39, 0.61, 0.75, 1.0] {
        let (r, _) = decide(&f, &two_tones(h, br, 0.8, Detector::Envelope));
        assert!(msk(&r).is_none(), "h {h}: no MSK expected: {r:?}");
        assert_eq!(r[0].class, SignalClass::Fsk2, "h {h}: {r:?}");
    }
}

/// K-4: with an MFSK clock or a Square (X² line pair) clock the whole ±0.1 confirms.
#[test]
fn msk_h_with_mfsk_or_square_clock() {
    let f = feats();
    for det in [Detector::MfskClock, Detector::Square] {
        for h in [0.5, 0.41, 0.44, 0.56, 0.59] {
            let (r, _) = decide(&f, &two_tones(h, 1200.0, 0.8, det));
            assert_eq!(r[0].class, SignalClass::Msk, "{det:?} h {h}: {r:?}");
            assert!(r[0].confidence > GUESS_CAP, "{det:?} h {h}: {r:?}");
        }
        for h in [0.385, 0.615, 0.7] {
            let (r, _) = decide(&f, &two_tones(h, 1200.0, 0.8, det));
            assert!(msk(&r).is_none(), "{det:?} h {h}: {r:?}");
        }
    }
}

/// K-4: the shift is compared with a credible Br only (ADP confidence ≥ 0.7).
#[test]
fn msk_h_needs_a_confident_adp_clock() {
    let f = feats();
    for det in [Detector::Envelope, Detector::MfskClock] {
        let (r, _) = decide(&f, &two_tones(0.5, 600.0, 0.69, det));
        assert!(msk(&r).is_none(), "{det:?} conf 0.69: {r:?}");
        assert_eq!(r[0].class, SignalClass::Fsk2, "{det:?}: {r:?}");
        let (r, _) = decide(&f, &two_tones(0.5, 600.0, 0.7, det));
        assert_eq!(r[0].class, SignalClass::Msk, "{det:?} conf 0.7: {r:?}");
    }
}

/// ADP locked on 2·Br of an MSK (its envelope / frequency transitions): half the ADP rate is
/// not tried (lead's decision on the K-4 bug "FSK-2 h ¼ reported as MSK": it turns every
/// h = ¼ into ½; the review showed that X^N, given a confident Br, never reports a pair at
/// half of it, so a "pair at Br/2" route was unreachable). The answer is FSK-2 with no MSK
/// above the cap, with or without an X^N pair at Br (ADP at 2·Br does not agree with the
/// pair): a documented recall loss. The h tolerances at ADP's own Br are checked above.
#[test]
fn msk_h_against_half_the_adp_rate() {
    let f = feats();
    let br = 1200.0;
    let pair = XnSummary {
        n_ary: None,
        order: None,
        carrier: Some(1800.0),
        confidence: None,
        qam_hint: false,
        qam_unsettled: None,
        msk_like: Some((1800.0, br, 1800.0 + br / 2.0, 1800.0 + br)),
        fsk_like: None,
        plain_fsk: None,
        plain_comb: false,
        tone_only: false,
        br: Some(br),
        centre: None,
        centre_clock: false,
        line_db: None,
        sides_db: None,
        hump_carrier: None,
        pair_sinc_nulls: false,
        order_lines: Vec::new(),
        line_share: None,
        side_pair: None,
        clock_pair: None,
        verdict: String::new(),
        seconds: 8.0,
    };
    // ADP at 2·Br; shift = h·Br.
    for (det, h) in [
        (Detector::MfskClock, 0.5),
        (Detector::MfskClock, 0.58),
        (Detector::Envelope, 0.53),
        (Detector::Envelope, 0.57),
    ] {
        let mut t = Tools {
            adp: Some(adp(2.0 * br, 0.8, det)),
            aof: Some(aof(&[1800.0 - h * br / 2.0, 1800.0 + h * br / 2.0])),
            ..Tools::default()
        };
        let (r, _) = decide(&f, &t);
        assert_eq!(r[0].class, SignalClass::Fsk2, "{det:?} h {h}: {r:?}");
        if let Some(m) = msk(&r) {
            assert!(m.confidence <= GUESS_CAP + EPS, "{det:?} h {h}: {m:?}");
        }
        t.harmonics = Some(pair.clone());
        let (r, _) = decide(&f, &t);
        if let Some(m) = msk(&r) {
            assert!(
                m.confidence <= GUESS_CAP + EPS,
                "{det:?} h {h} + pair: {m:?}"
            );
        }
    }
}

/// Random feature vectors and tool summaries: the K-4 invariants of the confidence model.
#[test]
fn confidence_model_invariants_on_random_inputs() {
    let mut rng = Rng::new(0x4b34);
    let dets = [Detector::Envelope, Detector::MfskClock, Detector::Square];
    let n_cases = 4000;
    let mut tops = std::collections::HashMap::new();
    for case in 0..n_cases {
        let u = |r: &mut Rng| r.uniform();
        let mut f = feats();
        f.snr_db = -3.0 + 33.0 * u(&mut rng);
        f.kurtosis_corrected = 0.9 + 3.0 * u(&mut rng);
        f.kurtosis = f.kurtosis_corrected;
        f.flatness = u(&mut rng);
        f.duty = 0.05 + 0.95 * u(&mut rng);
        f.level_std_db = 8.0 * u(&mut rng);
        f.chirp_share = if u(&mut rng) < 0.2 { u(&mut rng) } else { 0.0 };
        f.strongest_line_share = if u(&mut rng) < 0.3 { u(&mut rng) } else { 0.0 };
        f.line_share = f.strongest_line_share;
        f.residual_snr_db = f.snr_db * u(&mut rng);
        f.am_symmetry = u(&mut rng);
        let br = 50.0 + 2400.0 * u(&mut rng);
        let mut t = Tools::default();
        if u(&mut rng) < 0.8 {
            let mut a = adp(br, u(&mut rng), dets[(u(&mut rng) * 3.0) as usize % 3]);
            if u(&mut rng) < 0.25 {
                a.br = None;
                a.detector = None;
            }
            if u(&mut rng) < 0.15 {
                a.pulse_prf = Some(10.0 + 500.0 * u(&mut rng));
                a.periodicity = Some((a.pulse_prf.unwrap(), "pulse train PRF"));
            }
            t.adp = Some(a);
        }
        if u(&mut rng) < 0.5 {
            let n = 2 + (u(&mut rng) * 7.0) as usize;
            let sp = 20.0 + 600.0 * u(&mut rng);
            let tones: Vec<f64> = (0..n).map(|i| 1000.0 + sp * i as f64).collect();
            let mut a = aof(&tones);
            a.good_fraction = u(&mut rng);
            a.spacing = Some(sp);
            t.aof = Some(a);
        }
        if u(&mut rng) < 0.5 {
            let n_ary = [None, Some(2), Some(4), Some(8)][(u(&mut rng) * 4.0) as usize % 4];
            t.harmonics = Some(XnSummary {
                n_ary,
                order: n_ary,
                carrier: Some(1800.0),
                confidence: [Some("high"), Some("medium"), Some("low"), None]
                    [(u(&mut rng) * 4.0) as usize % 4],
                qam_hint: u(&mut rng) < 0.2,
                qam_unsettled: None,
                msk_like: (u(&mut rng) < 0.2).then_some((1800.0, br, 1800.0, 3600.0)),
                fsk_like: (u(&mut rng) < 0.2).then_some((1700.0, 1900.0)),
                plain_fsk: None,
                plain_comb: false,
                tone_only: u(&mut rng) < 0.1,
                br: Some(br * [1.0, 2.0, 0.5, 1.3][(u(&mut rng) * 4.0) as usize % 4]),
                centre: None,
                centre_clock: false,
                line_db: None,
                sides_db: None,
                hump_carrier: None,
                pair_sinc_nulls: false,
                order_lines: Vec::new(),
                line_share: None,
                side_pair: None,
                clock_pair: None,
                verdict: String::new(),
                seconds: 8.0,
            });
        }
        if u(&mut rng) < 0.3 {
            t.pseudo = Some(PseudoSummary {
                spacing_hz: 30.0 + 200.0 * u(&mut rng),
                br: Some(br),
                tones: 2 + (u(&mut rng) * 40.0) as usize,
                tones_hz: (1000.0, 2500.0),
                contrast_db: 20.0 * u(&mut rng),
                plausible: u(&mut rng) < 0.6,
                seconds: 5.0,
            });
        }
        let (ranked, _) = decide(&f, &t);
        let ctx = || format!("case {case}: {f:?} / {t:?} → {ranked:?}");
        assert!(!ranked.is_empty(), "{}", ctx());
        *tops.entry(ranked[0].class).or_insert(0usize) += 1;
        // One entry per class, exactly one "unknown".
        for (i, a) in ranked.iter().enumerate() {
            assert!(
                ranked[i + 1..].iter().all(|b| b.class != a.class),
                "duplicate class: {}",
                ctx()
            );
        }
        for r in &ranked {
            assert!(
                (0.0..=1.0).contains(&r.confidence) && (0.0..=1.0).contains(&r.support),
                "{}",
                ctx()
            );
            if r.class == SignalClass::Unknown {
                continue;
            }
            // conf = s·(1 − κ·min(1, s_rival/s)) with κ ≤ ½: s/2 ≤ conf ≤ s (rounded to 0.001).
            assert!(r.confidence <= r.support + 1e-3, "{}", ctx());
            assert!(r.confidence >= 0.5 * r.support - 1e-3, "{}", ctx());
            if r.evidence
                .iter()
                .any(|e| e.contains("no specific confirmation"))
            {
                assert!(r.support <= GUESS_CAP + 1e-3, "{}", ctx());
            }
            if r.class == SignalClass::NoiseLike {
                assert!(r.support <= GUESS_CAP + 1e-3, "{}", ctx());
            }
        }
        // "Unknown" leads exactly when the best class is below 0.3.
        let best = ranked
            .iter()
            .filter(|r| r.class != SignalClass::Unknown)
            .map(|r| r.confidence)
            .fold(0.0, f64::max);
        if best < UNKNOWN_BELOW - 1e-3 {
            assert_eq!(ranked[0].class, SignalClass::Unknown, "{}", ctx());
        } else if best >= UNKNOWN_BELOW + 1e-3 {
            assert_ne!(ranked[0].class, SignalClass::Unknown, "{}", ctx());
            assert!(ranked[0].confidence >= UNKNOWN_BELOW, "{}", ctx());
        }
        // The classes other than "unknown" are ranked by confidence.
        let known: Vec<f64> = ranked
            .iter()
            .filter(|r| r.class != SignalClass::Unknown)
            .map(|r| r.confidence)
            .collect();
        assert!(known.windows(2).all(|w| w[0] >= w[1]), "{}", ctx());
    }
    println!("top classes over {n_cases} random inputs: {tops:?}");
    assert!(
        tops.len() >= 5,
        "the random inputs exercise several rules: {tops:?}"
    );
}

/// The rivalry: two classes of the same support cost each other half (unrelated) or a
/// quarter (related, FSK-2 / MSK) of the support.
#[test]
fn rivalry_factor_values() {
    let f = feats();
    // FSK-2 (confirmed by the clock) with an MSK from shift = Br/2 (related).
    let (r, _) = decide(&f, &two_tones(0.5, 600.0, 0.9, Detector::MfskClock));
    let m = msk(&r).unwrap();
    let k = r.iter().find(|x| x.class == SignalClass::Fsk2).unwrap();
    let expect = m.support * (1.0 - 0.25 * (k.support / m.support).min(1.0));
    assert!(
        (m.confidence - expect).abs() <= 2e-3,
        "MSK {m:?} vs FSK-2 {k:?}: expected {expect:.3}"
    );
}
