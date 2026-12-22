//! Unit tests of the K-4 rules on hand-made feature vectors and tool summaries.

use super::*;
use crate::classify::{AdpSummary, AofSummary, PseudoSummary, XnSummary};

/// A neutral feature vector: a clean constant-envelope hump around 1800 Hz, 20 dB.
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

fn adp(br: Option<f64>, confidence: f64) -> AdpSummary {
    AdpSummary {
        br,
        confidence,
        detector: br.map(|_| Detector::MfskClock),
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

fn xn(n_ary: Option<u32>, msk: bool) -> XnSummary {
    XnSummary {
        n_ary,
        order: n_ary,
        carrier: Some(1800.0),
        confidence: Some("high"),
        qam_hint: false,
        qam_unsettled: None,
        msk_like: msk.then_some((1800.0, 1200.0, 3000.0, 4200.0)),
        fsk_like: None,
        plain_fsk: None,
        plain_comb: false,
        tone_only: false,
        br: Some(1200.0),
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
    }
}

fn top(f: &Features, t: &Tools) -> Ranked {
    decide(f, t).0.remove(0)
}

/// K-4: two clean AOF tones without an ADP clock are a guess (≤ 0.45); with the clock they
/// are confirmed.
#[test]
fn fsk_without_clock_is_capped() {
    let f = feats();
    let mut t = Tools {
        adp: Some(adp(None, 0.0)),
        aof: Some(aof(&[1700.0, 1900.0])),
        ..Tools::default()
    };
    let r = top(&f, &t);
    assert_eq!(r.class, SignalClass::Fsk2, "{r:?}");
    assert!(r.confidence <= GUESS_CAP + 1e-9, "{r:?}");
    assert!(
        r.evidence
            .iter()
            .any(|e| e.contains("no specific confirmation")),
        "{r:?}"
    );
    t.adp = Some(adp(Some(75.0), 1.0));
    let r = top(&f, &t);
    assert_eq!(r.class, SignalClass::Fsk2, "{r:?}");
    assert!(r.confidence > 0.7, "{r:?}");
}

/// K-4: a plausible comb without a keying clock, an X^N MSK pair without ADP, an X^N PSK
/// line without ADP and an in-band SNR of 2 dB all stay at or below the cap; ADP's
/// agreeing clock lifts the PSK above it.
#[test]
fn unconfirmed_answers_stay_at_or_below_the_cap() {
    let mut gauss = feats();
    gauss.kurtosis_corrected = 2.0;
    gauss.kurtosis = 2.0;
    let comb = Tools {
        pseudo: Some(PseudoSummary {
            spacing_hz: 31.25,
            br: None,
            tones: 32,
            tones_hz: (1000.0, 1968.75),
            contrast_db: 12.0,
            plausible: true,
            seconds: 10.0,
        }),
        ..Tools::default()
    };
    let msk = Tools {
        harmonics: Some(xn(None, true)),
        ..Tools::default()
    };
    let psk = Tools {
        harmonics: Some(xn(Some(4), false)),
        ..Tools::default()
    };
    let mut quiet = feats();
    quiet.snr_db = 2.0;
    let plain = feats();
    for (what, f, t) in [
        ("comb", &gauss, &comb),
        ("msk pair", &plain, &msk),
        ("psk line", &plain, &psk),
        ("noise 2 dB", &quiet, &Tools::default()),
    ] {
        let (ranked, _) = decide(f, t);
        for r in &ranked {
            assert!(r.confidence <= GUESS_CAP + 1e-9, "{what}: {r:?}");
        }
    }
    let confirmed = Tools {
        adp: Some(adp(Some(1200.0), 1.0)),
        ..psk
    };
    let mut f = feats();
    f.kurtosis_corrected = 1.45;
    let r = top(&f, &confirmed);
    assert_eq!(r.class, SignalClass::Psk, "{r:?}");
    assert!(r.confidence > GUESS_CAP, "{r:?}");
}

/// The rival is the one that costs the most, κ·min(1, s_rival/s), and the confidence is
/// the support reduced by exactly that.
#[test]
fn rival_is_the_costliest() {
    // FSK-2 with a clock and an MSK from shift = Br/2 (related), plus an X^N PSK line
    // (unrelated to FSK-2).
    let t = Tools {
        adp: Some(adp(Some(400.0), 1.0)),
        aof: Some(aof(&[1700.0, 1900.0])),
        harmonics: Some(XnSummary {
            confidence: Some("low"),
            br: None,
            ..xn(Some(2), false)
        }),
        ..Tools::default()
    };
    let (ranked, _) = decide(&feats(), &t);
    let pen = |a: &Ranked, b: &Ranked| {
        let k = if related(a.class, b.class) {
            RIVAL_RELATED
        } else {
            RIVAL_UNRELATED
        };
        k * (b.support / a.support).min(1.0)
    };
    for a in ranked.iter().filter(|r| r.class != SignalClass::Unknown) {
        let worst = ranked
            .iter()
            .filter(|o| o.class != a.class && o.class != SignalClass::Unknown)
            .map(|o| pen(a, o))
            .fold(0.0, f64::max);
        assert!(
            (a.confidence - a.support * (1.0 - worst)).abs() < 2e-3,
            "{a:?} in {ranked:?}"
        );
    }
}

/// "Unknown" leads only below UNKNOWN_BELOW: a voice-like guess at 0.3–0.45 stays first.
#[test]
fn unknown_leads_only_below_threshold() {
    let mut f = feats();
    f.snr_db = 30.0;
    f.level_std_db = 5.0;
    f.flatness = 0.5;
    f.kurtosis = 4.0;
    f.kurtosis_corrected = 4.0;
    let (ranked, _) = decide(&f, &Tools::default());
    assert_eq!(ranked[0].class, SignalClass::Analog, "{ranked:?}");
    assert!(ranked[0].confidence >= UNKNOWN_BELOW, "{ranked:?}");
    assert_eq!(ranked[1].class, SignalClass::Unknown, "{ranked:?}");
}

/// Digital silence (NaN kurtosis) is not a constant envelope.
#[test]
fn nan_kurtosis_is_not_a_constant_envelope() {
    let mut f = feats();
    f.kurtosis = f64::NAN;
    f.kurtosis_corrected = f64::NAN;
    let t = Tools {
        adp: Some(adp(Some(75.0), 1.0)),
        aof: Some(aof(&[1700.0, 1900.0])),
        ..Tools::default()
    };
    let (ranked, _) = decide(&f, &t);
    let fsk = ranked
        .iter()
        .find(|r| r.class == SignalClass::Fsk2)
        .unwrap();
    let mut g = feats();
    g.kurtosis_corrected = 1.0;
    let (ranked1, _) = decide(&g, &t);
    let fsk1 = ranked1
        .iter()
        .find(|r| r.class == SignalClass::Fsk2)
        .unwrap();
    assert!(fsk.support < 0.5 * fsk1.support, "{fsk:?} vs {fsk1:?}");
}

/// K-4: an ADP lock on 3·Br of a slow FSK-2 (75 Bd, shift 133 Hz, ADP 225 Bd: h = 0.59) is
/// at most a guess of MSK; a shift of exactly Br/2 is a confirmed MSK. Half of ADP's Br is
/// never tried (it would make every h = ¼ an MSK): with ADP at 2·Br of a filtered MSK the
/// answer is FSK-2, and an X^N pair at Br does not "agree" with ADP at 2·Br either (K-4: a
/// documented recall loss).
#[test]
fn msk_from_shift_needs_h_close_to_half() {
    let f = feats();
    let mut a = adp(Some(225.0), 0.8);
    a.detector = Some(Detector::Envelope);
    let t = Tools {
        adp: Some(a),
        aof: Some(aof(&[1300.4, 1433.7])),
        ..Tools::default()
    };
    let (ranked, _) = decide(&f, &t);
    assert!(
        ranked.iter().any(|r| r.class == SignalClass::Msk),
        "{ranked:?}"
    );
    for r in ranked.iter().filter(|r| r.class == SignalClass::Msk) {
        assert!(r.confidence <= GUESS_CAP + 1e-9, "{r:?}");
    }
    let t = Tools {
        adp: Some(adp(Some(266.6), 0.8)),
        aof: Some(aof(&[1300.4, 1433.7])),
        ..Tools::default()
    };
    let r = top(&f, &t);
    assert_eq!(r.class, SignalClass::Msk, "{r:?}");
    assert!(r.confidence > GUESS_CAP, "{r:?}");
    // Half of ADP's Br without an X^N pair: no MSK above the cap (h = 0.28 is an FSK-2).
    let mut t = Tools {
        adp: Some(adp(Some(2400.2), 0.8)),
        aof: Some(aof(&[1476.6, 2147.7])),
        ..Tools::default()
    };
    let (ranked, _) = decide(&f, &t);
    assert_eq!(ranked[0].class, SignalClass::Fsk2, "{ranked:?}");
    for r in ranked.iter().filter(|r| r.class == SignalClass::Msk) {
        assert!(r.confidence <= GUESS_CAP + 1e-9, "{r:?}");
    }
    // With the X^N line pair at 1200 Bd: still no MSK above the cap.
    t.harmonics = Some(xn(None, true));
    let (ranked, _) = decide(&f, &t);
    for r in ranked.iter().filter(|r| r.class == SignalClass::Msk) {
        assert!(r.confidence <= GUESS_CAP + 1e-9, "{r:?}");
    }
}

fn occupied(lo: f64, hi: f64) -> Option<crate::classify::Occupied> {
    Some(crate::classify::Occupied {
        peak_hz: 0.5 * (lo + hi),
        x3_db: (lo, hi),
        x10_db: (lo, hi),
        p99: (lo, hi),
    })
}

/// Review blocker: X⁴ of an FSK-2 with h = ¼ (600 Bd, shift 150 Hz) has a line pair at Br/2
/// (300 Bd); a weak ADP Br at 600 Bd (confidence 0.24, i.e. 2× the pair's Br) must not
/// confirm an MSK.
#[test]
fn pair_at_half_br_with_weak_adp_is_no_msk() {
    let f = feats();
    let mut a = adp(Some(600.0), 0.24);
    a.detector = Some(Detector::Envelope);
    let t = Tools {
        adp: Some(a),
        aof: Some(aof(&[1725.0, 1875.0])),
        harmonics: Some(XnSummary {
            msk_like: Some((1800.0, 300.0, 1725.0, 1875.0)),
            br: Some(300.0),
            ..xn(None, true)
        }),
        ..Tools::default()
    };
    let (ranked, _) = decide(&f, &t);
    for r in ranked.iter().filter(|r| r.class == SignalClass::Msk) {
        assert!(r.confidence <= GUESS_CAP + 1e-9, "{r:?}");
    }
    // A confident ADP at 2·Br of the pair does not agree either.
    let t = Tools {
        adp: Some(adp(Some(600.0), 0.9)),
        ..t
    };
    let (ranked, _) = decide(&f, &t);
    for r in ranked.iter().filter(|r| r.class == SignalClass::Msk) {
        assert!(r.confidence <= GUESS_CAP + 1e-9, "{r:?}");
    }
}

/// Review: rect-pulse PSKs whose AOF tones include the carrier are no confirmed FSK — BPSK
/// 300 Bd (tones 1799.8 / 2402.8, h 2.01, X^N carrier 1800) and OQPSK 2400 Bd (MFSK-3 with
/// the middle tone at the span centre, X^N n-Ary 6 at a wrong carrier): the carrier tone
/// holds most of the AOF blocks. An FSK-2 whose tone sits on a spurious X^N carrier but
/// shares the blocks stays confirmed.
#[test]
fn rect_psk_carrier_tone_is_no_fsk() {
    let mut f = feats();
    f.kurtosis_corrected = 1.03;
    let t = Tools {
        adp: Some(adp(Some(300.0), 1.0)),
        aof: Some(AofSummary {
            counts: vec![9500, 500],
            ..aof(&[1799.8, 2402.8])
        }),
        harmonics: Some(XnSummary {
            confidence: Some("medium"),
            carrier: Some(1800.0),
            br: Some(600.0),
            ..xn(Some(2), false)
        }),
        ..Tools::default()
    };
    let (ranked, _) = decide(&f, &t);
    for r in ranked
        .iter()
        .filter(|r| matches!(r.class, SignalClass::Fsk2 | SignalClass::Msk))
    {
        assert!(r.confidence <= GUESS_CAP + 1e-9, "{r:?}");
    }
    // The same pair sharing the blocks (an FSK-2 with X^N's spurious carrier on one tone).
    let fair = Tools {
        aof: Some(AofSummary {
            counts: vec![5100, 4900],
            ..aof(&[1799.8, 2402.8])
        }),
        ..t
    };
    let (ranked, _) = decide(&f, &fair);
    let fsk2 = ranked.iter().find(|r| r.class == SignalClass::Fsk2);
    assert!(fsk2.is_some_and(|r| r.confidence > GUESS_CAP), "{ranked:?}");
    f.kurtosis_corrected = 0.98;
    let t = Tools {
        adp: Some(adp(Some(4800.0), 0.5)),
        aof: Some(AofSummary {
            spacing: Some(2271.6),
            good_fraction: 0.977,
            counts: vec![6815, 59609, 4653],
            ..aof(&[6788.8, 8999.0, 11355.3])
        }),
        harmonics: Some(XnSummary {
            confidence: Some("medium"),
            carrier: Some(10200.0),
            br: Some(4800.0),
            ..xn(Some(6), false)
        }),
        ..Tools::default()
    };
    let (ranked, _) = decide(&f, &t);
    for r in ranked.iter().filter(|r| r.class == SignalClass::Mfsk) {
        assert!(r.confidence <= GUESS_CAP + 1e-9, "{r:?}");
    }
    // Rect OQPSK 1200 Bd at 15 dB: five tones, the one on X^N's carrier holds 45 % of the
    // blocks (2.6× the next) but is off the span centre.
    f.kurtosis_corrected = 0.97;
    let t = Tools {
        adp: Some(AdpSummary {
            detector: Some(Detector::Envelope),
            ..adp(Some(800.0), 0.9)
        }),
        aof: Some(AofSummary {
            spacing: Some(195.9),
            counts: vec![1281, 792, 3326, 1209, 763],
            good_fraction: 0.94,
            ..aof(&[1397.7, 1600.0, 1800.8, 2191.8, 2372.2])
        }),
        harmonics: Some(XnSummary {
            confidence: Some("medium"),
            carrier: Some(1800.0),
            br: Some(1200.0),
            ..xn(Some(4), false)
        }),
        ..Tools::default()
    };
    let (ranked, _) = decide(&f, &t);
    for r in ranked.iter().filter(|r| r.class == SignalClass::Mfsk) {
        assert!(r.confidence <= GUESS_CAP + 1e-9, "{r:?}");
    }
    // Rect OQPSK 300 Bd without any X^N line: the centre tone holds 91 % of the AOF blocks.
    f.kurtosis_corrected = 1.0;
    let oq = Tools {
        adp: Some(adp(Some(600.0), 1.0)),
        aof: Some(AofSummary {
            spacing: Some(483.0),
            counts: vec![871, 17248, 828],
            good_fraction: 0.99,
            ..aof(&[1299.5, 1800.0, 2268.7])
        }),
        ..Tools::default()
    };
    let (ranked, _) = decide(&f, &oq);
    for r in ranked.iter().filter(|r| r.class == SignalClass::Mfsk) {
        assert!(r.confidence <= GUESS_CAP + 1e-9, "{r:?}");
    }
    // C4FM at 9 dB, three tones sharing the blocks (centre 38 %): a confirmed MFSK.
    let c4 = Tools {
        adp: Some(adp(Some(4800.0), 0.92)),
        aof: Some(AofSummary {
            spacing: Some(1029.7),
            counts: vec![12094, 12464, 8180],
            good_fraction: 1.0,
            ..aof(&[8484.4, 9489.7, 10547.9])
        }),
        ..Tools::default()
    };
    let r = top(&f, &c4);
    assert_eq!(r.class, SignalClass::Mfsk, "{r:?}");
    assert!(r.confidence > GUESS_CAP, "{r:?}");
}

/// Review: a rect OQPSK (X^N pair, ADP at Br, constant envelope) with an AOF tone at the
/// carrier holding 3.3× the blocks of its shoulders is no confirmed MSK; inside the OQPSK
/// kurtosis ramp MSK is a guess too; a clean MSK (tones at ±Br/4, k 1.0) is confirmed, and so
/// is a GMSK BT 0.25 whose three balanced AOF tones put the middle one at the carrier.
#[test]
fn msk_pair_needs_no_carrier_dwell_and_a_constant_envelope() {
    let pair = XnSummary {
        carrier: Some(9000.0),
        msk_like: Some((9000.0, 4800.0, 7800.0, 10200.0)),
        br: Some(4800.0),
        ..xn(None, true)
    };
    let mut a = adp(Some(4800.0), 1.0);
    a.detector = Some(Detector::Envelope);
    let mut f = feats();
    f.kurtosis_corrected = 1.03;
    let t = Tools {
        adp: Some(a),
        aof: Some(AofSummary {
            counts: vec![12530, 41963, 7680],
            ..aof(&[7676.8, 9044.6, 10505.3])
        }),
        harmonics: Some(pair.clone()),
        ..Tools::default()
    };
    let (ranked, _) = decide(&f, &t);
    for r in ranked.iter().filter(|r| r.class == SignalClass::Msk) {
        assert!(r.confidence <= GUESS_CAP + 1e-9, "{r:?}");
    }
    // GMSK BT 0.25, 2400 Bd at 15 dB: three balanced tones (middle 1.3× the next).
    let gmsk = Tools {
        adp: Some(AdpSummary {
            detector: Some(Detector::Square),
            ..adp(Some(2400.0), 1.0)
        }),
        aof: Some(AofSummary {
            counts: vec![1991, 2633, 1803],
            spacing: None,
            ..aof(&[3454.8, 4050.3, 4562.3])
        }),
        harmonics: Some(XnSummary {
            carrier: Some(4000.0),
            msk_like: Some((4000.0, 2400.0, 3400.0, 4600.0)),
            br: Some(2400.0),
            ..xn(None, true)
        }),
        ..Tools::default()
    };
    let mut g = feats();
    g.kurtosis_corrected = 1.0;
    let r = top(&g, &gmsk);
    assert_eq!(r.class, SignalClass::Msk, "{r:?}");
    assert!(r.confidence > GUESS_CAP, "{r:?}");
    // A clean MSK: tones at ±Br/4.
    let t = Tools {
        aof: Some(aof(&[7800.0, 10200.0])),
        ..t
    };
    let r = top(&f, &t);
    assert_eq!(r.class, SignalClass::Msk, "{r:?}");
    assert!(r.confidence > GUESS_CAP, "{r:?}");
    // In the ramp (k 1.12): a guess.
    f.kurtosis_corrected = 1.12;
    let t = Tools { aof: None, ..t };
    let (ranked, _) = decide(&f, &t);
    for r in ranked.iter().filter(|r| r.class == SignalClass::Msk) {
        assert!(r.confidence <= GUESS_CAP + 1e-9, "{r:?}");
    }
}

/// Review: an MFSK-4 / C4FM at a low SNR where AOF resolves only the inner pair (C4FM at
/// 9 kHz, 6 dB: tones 8509 / 9495, −3 dB width ≈ 3 × the shift) is no confirmed FSK-2 or MSK;
/// a true FSK-2 (width ≤ 1.5 × the shift) is.
#[test]
fn inner_pair_of_a_wider_signal_is_no_fsk2() {
    let mut f = feats();
    f.occupied = occupied(7500.0, 10510.0);
    let t = Tools {
        adp: Some(adp(Some(4800.0), 1.0)),
        aof: Some(aof(&[8509.0, 9495.0])),
        ..Tools::default()
    };
    let (ranked, _) = decide(&f, &t);
    for r in ranked
        .iter()
        .filter(|r| matches!(r.class, SignalClass::Fsk2 | SignalClass::Msk))
    {
        assert!(r.confidence <= GUESS_CAP + 1e-9, "{r:?}");
    }
    // MFSK-4 300 Bd, shift 90 seen as two tones 133 Hz apart with h 0.44: no MSK either.
    f.occupied = occupied(1680.0, 1910.0);
    let t = Tools {
        adp: Some(adp(Some(300.0), 1.0)),
        aof: Some(aof(&[1742.0, 1875.0])),
        ..Tools::default()
    };
    let (ranked, _) = decide(&f, &t);
    for r in ranked
        .iter()
        .filter(|r| matches!(r.class, SignalClass::Fsk2 | SignalClass::Msk))
    {
        assert!(r.confidence <= GUESS_CAP + 1e-9, "{r:?}");
    }
    // A true FSK-2, 75 Bd / 170 Hz: −3 dB width 1.3 × the shift.
    f.occupied = occupied(1690.0, 1911.0);
    let t = Tools {
        adp: Some(adp(Some(75.0), 1.0)),
        aof: Some(aof(&[1715.0, 1885.0])),
        ..Tools::default()
    };
    let r = top(&f, &t);
    assert_eq!(r.class, SignalClass::Fsk2, "{r:?}");
    assert!(r.confidence > GUESS_CAP, "{r:?}");
}

/// K-4: AOF tones on a regular grid next to an X^N PSK line (π/4-DQPSK: spacing 0.29·Br,
/// 68 % good blocks, kurtosis 1.09) are a guess; a clean FSK (C4FM: 100 % good blocks,
/// kurtosis 1.0) or a spacing of a multiple of Br/2 is confirmed.
#[test]
fn psk_shoulders_do_not_confirm_mfsk() {
    let grid = |tones: &[f64], good: f64, sp: f64| AofSummary {
        spacing: Some(sp),
        good_fraction: good,
        ..aof(tones)
    };
    let psk_line = Some(XnSummary {
        confidence: Some("low"),
        ..xn(Some(4), false)
    });
    let mut f = feats();
    f.kurtosis_corrected = 1.09;
    let t = Tools {
        adp: Some(adp(Some(1200.0), 1.0)),
        aof: Some(grid(&[1271.6, 1621.5, 1973.2, 2316.7], 0.68, 349.4)),
        harmonics: psk_line.clone(),
        ..Tools::default()
    };
    let (ranked, _) = decide(&f, &t);
    for r in ranked.iter().filter(|r| r.class == SignalClass::Mfsk) {
        assert!(r.confidence <= GUESS_CAP + 1e-9, "{r:?}");
    }
    // C4FM-like: clean.
    let mut g = feats();
    g.kurtosis_corrected = 1.0;
    let t = Tools {
        adp: Some(adp(Some(4800.0), 1.0)),
        aof: Some(grid(&[4360.9, 5492.9, 6551.4, 7667.8], 1.0, 1102.3)),
        harmonics: psk_line.clone(),
        ..Tools::default()
    };
    let r = top(&g, &t);
    assert_eq!(r.class, SignalClass::Mfsk, "{r:?}");
    assert!(r.confidence > GUESS_CAP, "{r:?}");
    // Spacing = Br (h = 1) next to a PSK line: tied to Br, confirmed.
    let t = Tools {
        adp: Some(adp(Some(100.0), 1.0)),
        aof: Some(grid(&[1300.0, 1400.0, 1500.0, 1600.0], 0.7, 100.0)),
        harmonics: psk_line,
        ..Tools::default()
    };
    let r = top(&g, &t);
    assert_eq!(r.class, SignalClass::Mfsk, "{r:?}");
    assert!(r.confidence > GUESS_CAP, "{r:?}");
}

/// The ranked list: "unknown" leads exactly when the best class is below UNKNOWN_BELOW, and
/// then with at least UNKNOWN_BELOW, so no class listed after it shows more (an X^N pair
/// without ADP over a range of envelopes and SNRs: weak answers around 0.3).
#[test]
fn leading_unknown_is_never_below_a_listed_class() {
    let mut led = 0;
    for snr in [3.0, 8.0, 15.0, 30.0] {
        for i in 0..=20 {
            let kc = 1.0 + 0.02 * f64::from(i);
            let mut f = feats();
            f.snr_db = snr;
            f.kurtosis = kc;
            f.kurtosis_corrected = kc;
            let t = Tools {
                adp: Some(adp(None, 0.0)),
                harmonics: Some(xn(None, true)),
                ..Tools::default()
            };
            let (ranked, _) = decide(&f, &t);
            let best = ranked
                .iter()
                .filter(|r| r.class != SignalClass::Unknown)
                .map(|r| r.confidence)
                .fold(0.0, f64::max);
            if ranked[0].class == SignalClass::Unknown {
                led += 1;
                assert!(ranked[0].confidence >= UNKNOWN_BELOW, "{ranked:?}");
                assert!(best < UNKNOWN_BELOW, "{ranked:?}");
                assert!(best <= ranked[0].confidence, "{ranked:?}");
            } else {
                assert!(ranked[0].confidence >= UNKNOWN_BELOW, "{ranked:?}");
            }
        }
    }
    assert!(led > 0, "no case led to 'unknown'");
}

/// K-4: pseudo-OFDM's Br (ADP's best candidate at any confidence) does not confirm a comb on
/// its own; the classifier's ADP must clock the same Br with confidence ≥ 0.5.
#[test]
fn comb_needs_a_confident_adp_clock() {
    let mut f = feats();
    f.kurtosis = 3.0;
    f.kurtosis_corrected = 3.0;
    let comb = |adp_sum: AdpSummary| Tools {
        adp: Some(adp_sum),
        pseudo: Some(PseudoSummary {
            spacing_hz: 165.0,
            br: Some(41.0),
            tones: 8,
            tones_hz: (1000.0, 2155.0),
            contrast_db: 15.0,
            plausible: true,
            seconds: 10.0,
        }),
        ..Tools::default()
    };
    let (ranked, _) = decide(&f, &comb(adp(None, 0.0)));
    let m = ranked
        .iter()
        .find(|r| r.class == SignalClass::Multitone)
        .unwrap();
    assert!(m.confidence <= GUESS_CAP + 1e-9, "{ranked:?}");
    let (ranked, _) = decide(&f, &comb(adp(Some(41.0), 0.9)));
    assert_eq!(ranked[0].class, SignalClass::Multitone, "{ranked:?}");
    assert!(ranked[0].confidence > GUESS_CAP, "{ranked:?}");
}

/// The ADP detector is an enum in the summary but keeps its UI name in the JSON.
#[test]
fn adp_detector_serialises_by_name() {
    let mut a = adp(Some(1200.0), 0.9);
    let v = serde_json::to_value(&a).unwrap();
    assert_eq!(v["detector"], "MFSK clock");
    a.detector = Some(Detector::Square);
    assert_eq!(
        serde_json::to_value(&a).unwrap()["detector"],
        "X² line pair"
    );
    a.detector = None;
    assert!(serde_json::to_value(&a).unwrap()["detector"].is_null());
}

/// Tester (kt2): an FSK-2 with h 0.74 (50 Bd, AOF tones 1481.5 / 1518.2 Hz) whose X⁴ shows
/// an MSK line pair at its Br is no confirmed MSK, and FSK-2 is not damped by the pair; a
/// pair with AOF's two tones Br/2 apart stays a confirmed MSK.
#[test]
fn msk_pair_needs_aof_h_near_half() {
    let pair = XnSummary {
        carrier: Some(1499.5),
        msk_like: Some((1499.5, 50.0, 1487.0, 1512.0)),
        br: Some(50.0),
        ..xn(None, true)
    };
    let t = Tools {
        adp: Some(adp(Some(50.0), 1.0)),
        aof: Some(AofSummary {
            counts: vec![1509, 1675],
            good_fraction: 1.0,
            ..aof(&[1481.5, 1518.2])
        }),
        harmonics: Some(pair.clone()),
        ..Tools::default()
    };
    let f = feats();
    let (ranked, _) = decide(&f, &t);
    for r in ranked.iter().filter(|r| r.class == SignalClass::Msk) {
        assert!(r.confidence <= GUESS_CAP + 1e-9, "{r:?}");
    }
    assert_eq!(ranked[0].class, SignalClass::Fsk2, "{ranked:?}");
    assert!(ranked[0].confidence > GUESS_CAP, "{ranked:?}");
    // An MSK: AOF's tones at ±Br/4.
    let t = Tools {
        aof: Some(AofSummary {
            counts: vec![1600, 1580],
            good_fraction: 1.0,
            ..aof(&[1487.0, 1512.0])
        }),
        ..t
    };
    let r = top(&f, &t);
    assert_eq!(r.class, SignalClass::Msk, "{r:?}");
    assert!(r.confidence > GUESS_CAP, "{r:?}");
}

/// Tester (kt2): an MFSK-3 with h = 2 (50 Bd, tones 1699.7 / 1800 / 1899.9 Hz sharing the
/// blocks) whose middle tone X³ reads as a "high" PSK-3 carrier, with ADP agreeing, is no
/// confirmed PSK and stays a confirmed MFSK-3; with the carrier tone dominating the blocks
/// (a rect PSK's dwell) the PSK is kept.
#[test]
fn mfsk_grid_on_the_xn_carrier_is_no_psk() {
    let line = XnSummary {
        carrier: Some(1800.0),
        br: None,
        ..xn(Some(3), false)
    };
    let grid = |counts: Vec<usize>| AofSummary {
        counts,
        spacing: Some(100.07),
        good_fraction: 0.977,
        ..aof(&[1699.7, 1800.0, 1899.9])
    };
    let t = Tools {
        adp: Some(adp(Some(50.0), 0.91)),
        aof: Some(grid(vec![881, 989, 1085])),
        harmonics: Some(line.clone()),
        ..Tools::default()
    };
    let f = feats();
    let (ranked, _) = decide(&f, &t);
    for r in ranked.iter().filter(|r| r.class == SignalClass::Psk) {
        assert!(r.confidence <= GUESS_CAP + 1e-9, "{r:?}");
    }
    assert_eq!(ranked[0].class, SignalClass::Mfsk, "{ranked:?}");
    assert!(ranked[0].confidence > GUESS_CAP, "{ranked:?}");
    // The carrier tone dominates: the dwell of a PSK, which stays confirmed.
    let t = Tools {
        aof: Some(grid(vec![300, 5000, 280])),
        ..t
    };
    let r = top(&f, &t);
    assert_eq!(r.class, SignalClass::Psk, "{r:?}");
    assert!(r.confidence > GUESS_CAP, "{r:?}");
}

/// Tester (kt2): a carrier with mirror-symmetric sidebands confirms AM only on a fragment of
/// at least AM_MIN_S (0.5 s); on 0.1 s it is a guess (the main lobe of a digital signal).
#[test]
fn am_needs_half_a_second() {
    let mut f = feats();
    f.snr_db = 10.0;
    f.residual_snr_db = 10.0;
    f.strongest_line_share = 0.39;
    f.am_symmetry = 0.8;
    let t = Tools::default();
    let r = top(&f, &t);
    assert_eq!(r.class, SignalClass::Analog, "{r:?}");
    assert!(r.confidence > GUESS_CAP, "{r:?}");
    f.duration_s = 0.1;
    let (ranked, _) = decide(&f, &t);
    for r in ranked.iter().filter(|r| r.class == SignalClass::Analog) {
        assert!(r.confidence <= GUESS_CAP + 1e-9, "{r:?}");
    }
}

/// Review: at a low SNR AOF under-measures an MSK's h (0.33 for MSK 300 Bd at −3 dB). With
/// the X² pair at 300 Bd and a confident ADP clock there the answer stays a confirmed MSK:
/// only a shift of more than 0.65 × the pair Br rules MSK out.
#[test]
fn msk_with_under_measured_aof_h_stays_confirmed() {
    let t = Tools {
        adp: Some(AdpSummary {
            detector: Some(Detector::Square),
            ..adp(Some(300.0), 1.0)
        }),
        aof: Some(AofSummary {
            counts: vec![820, 790],
            good_fraction: 0.6,
            ..aof(&[1450.5, 1549.5])
        }),
        harmonics: Some(XnSummary {
            carrier: Some(1500.0),
            msk_like: Some((1500.0, 300.0, 1425.0, 1575.0)),
            br: Some(300.0),
            ..xn(None, true)
        }),
        ..Tools::default()
    };
    let r = top(&feats(), &t);
    assert_eq!(r.class, SignalClass::Msk, "{r:?}");
    assert!(r.confidence > GUESS_CAP, "{r:?}");
}

/// An X^N n-Ary line with its centre and sidelines (Br 2400, centre 3000 Hz).
fn line_at(n: u32, carrier: f64, conf: &'static str, sides: (f64, f64)) -> XnSummary {
    XnSummary {
        carrier: Some(carrier),
        confidence: Some(conf),
        br: Some(2400.0),
        centre: Some(3000.0),
        centre_clock: true,
        line_db: Some(27.0),
        sides_db: Some(sides),
        ..xn(Some(n), false)
    }
}

/// K-4 (review before K-5): an X^N carrier at least 0.09·Br from the band centre that is a
/// tooth of an FM comb (sidelines within 4 dB of the line, a constant envelope) confirms no
/// PSK. The offset alone demotes nothing: on the centre, with a varying envelope (multipath
/// PSK), with weak sidelines, without X^N's own Br or with a broken centre (several Br off)
/// the PSK stays confirmed.
#[test]
fn off_centre_xn_line_confirms_no_psk() {
    let mut comb = feats();
    comb.kurtosis_corrected = 1.0;
    let mut multipath = feats();
    multipath.kurtosis_corrected = 1.4;
    let t = |fc: f64, sides: (f64, f64)| Tools {
        adp: Some(adp(Some(2400.0), 1.0)),
        harmonics: Some(line_at(2, fc, "high", sides)),
        ..Tools::default()
    };
    let confident = |f: &Features, t: &Tools, what: &str| {
        let r = top(f, t);
        assert_eq!(
            (r.class, r.label.as_str()),
            (SignalClass::Psk, "BPSK"),
            "{what}"
        );
        assert!(r.confidence > GUESS_CAP, "{what}: {r:?}");
    };
    let on = 3000.0 + 0.02 * 2400.0;
    let off = 3000.0 + 0.25 * 2400.0;
    confident(&comb, &t(on, (25.0, 25.0)), "on the centre");
    // Multipath 0.25·Br off the centre: settled only by a hump carrier on the line (a
    // centre estimate the channel moved); without one the carrier is not settled (≥ 0.19·Br).
    let hump_on = |fc: f64| Tools {
        harmonics: Some(XnSummary {
            hump_carrier: Some(crate::classify::hump::Hump {
                carrier: fc + 0.03 * 2400.0,
                method: crate::classify::hump::HumpMethod::Edges,
                firm: true,
            }),
            ..line_at(2, fc, "high", (25.0, 25.0))
        }),
        ..t(fc, (25.0, 25.0))
    };
    confident(&multipath, &hump_on(off), "multipath, hump on the line");
    let r = top(&multipath, &t(off, (25.0, 25.0)));
    assert!(
        r.confidence <= GUESS_CAP + 1e-9,
        "multipath, no hump: {r:?}"
    );
    assert!(
        r.evidence.iter().any(|e| e.contains("not settled")),
        "{r:?}"
    );
    let near = 3000.0 + 0.15 * 2400.0;
    confident(&multipath, &t(near, (25.0, 25.0)), "multipath, 0.15·Br off");
    confident(&comb, &t(off, (15.0, 12.0)), "weak sidelines");
    confident(
        &comb,
        &t(3000.0 + 2.0 * 2400.0, (25.0, 25.0)),
        "broken centre",
    );
    let no_br = Tools {
        harmonics: Some(XnSummary {
            br: None,
            ..line_at(2, off, "high", (25.0, 25.0))
        }),
        ..t(off, (25.0, 25.0))
    };
    confident(&comb, &no_br, "no X^N Br");
    // Br/4 off, a comb tooth (an MFSK-4 with h = ½): a guess.
    let (ranked, _) = decide(&comb, &t(off, (25.0, 25.0)));
    for r in ranked.iter().filter(|r| r.class == SignalClass::Psk) {
        assert!(r.confidence <= GUESS_CAP + 1e-9, "{r:?}");
        assert!(
            r.evidence
                .iter()
                .any(|e| e.contains("from the band centre")),
            "{r:?}"
        );
    }
}

/// π/4 rotation: an X⁴ line Br/8 off the centre with the sideline towards the centre as
/// strong as the line and the outer one ≥ 6 dB weaker is π/4-DQPSK (confirmed by ADP), with
/// the carrier Br/8 from the line (not the coarse centre); as a "weak line: probably QAM" it
/// is no QAM.
#[test]
fn pi4_line_pair_is_pi4_dqpsk_not_qam() {
    let mut f = feats();
    f.kurtosis_corrected = 1.2;
    // The centre estimate 40 Hz (0.017·Br) off the true carrier 3000 Hz.
    for (fc, sides, centre) in [
        (3300.0, (25.0, 15.0), 3040.0),
        (2700.0, (15.0, 26.0), 2960.0),
    ] {
        for qam_hint in [false, true] {
            let t = |hump: Option<f64>| Tools {
                adp: Some(adp(Some(2400.0), 1.0)),
                harmonics: Some(XnSummary {
                    qam_hint,
                    centre: Some(centre),
                    hump_carrier: hump.map(|c| crate::classify::hump::Hump {
                        carrier: c,
                        method: crate::classify::hump::HumpMethod::Edges,
                        firm: true,
                    }),
                    ..line_at(4, fc, "low", sides)
                }),
                ..Tools::default()
            };
            // The hump's edges at 3000 Hz (±10 Hz): π/4-DQPSK, carrier Br/8 from the line.
            for hump in [3000.0, 2990.0, 3010.0] {
                let (ranked, params) = decide(&f, &t(Some(hump)));
                let what = format!("fc {fc} qam {qam_hint} hump {hump}: {ranked:?}");
                assert_eq!(ranked[0].class, SignalClass::Psk, "{what}");
                assert_eq!(ranked[0].label, "π/4-DQPSK", "{what}");
                assert!(ranked[0].confidence > GUESS_CAP, "{what}");
                assert!(ranked.iter().all(|r| r.class != SignalClass::Qam), "{what}");
                assert_eq!(params.carrier, Some(3000.0), "{what}");
            }
            // No hump carrier, or the hump on the line (a QPSK whose band a channel tilted):
            // ambiguous — no π/4 label, the carrier stays on the line, a guess, no QAM.
            for hump in [None, Some(fc), Some(fc + 0.5 * (3000.0 - fc))] {
                let (ranked, params) = decide(&f, &t(hump));
                let what = format!("fc {fc} qam {qam_hint} hump {hump:?}: {ranked:?}");
                assert_eq!(ranked[0].class, SignalClass::Psk, "{what}");
                assert_eq!(ranked[0].label, "QPSK", "{what}");
                assert!(ranked[0].confidence <= GUESS_CAP + 1e-9, "{what}");
                assert!(ranked.iter().all(|r| r.class != SignalClass::Qam), "{what}");
                assert_eq!(params.carrier, Some(fc), "{what}");
            }
        }
    }
    // The sideline away from the centre is the strong one: no π/4 pair, but a sideline within
    // PI4_OPEN_DB of the line without a hump carrier is also a π/4-DQPSK's pair 300 Hz
    // further out — a QPSK guess. Weak sidelines: the offset alone demotes nothing (a QPSK
    // whose centre estimate multipath moved).
    let t = |sides: (f64, f64)| Tools {
        adp: Some(adp(Some(2400.0), 1.0)),
        harmonics: Some(line_at(4, 3300.0, "medium", sides)),
        ..Tools::default()
    };
    let r = top(&f, &t((15.0, 25.0)));
    assert_eq!(
        (r.class, r.label.as_str()),
        (SignalClass::Psk, "QPSK"),
        "{r:?}"
    );
    assert!(r.confidence <= GUESS_CAP + 1e-9, "{r:?}");
    assert!(r.evidence.iter().any(|e| e.contains("3600.0 Hz")), "{r:?}");
    let r = top(&f, &t((15.0, 19.0)));
    assert_eq!(
        (r.class, r.label.as_str()),
        (SignalClass::Psk, "QPSK"),
        "{r:?}"
    );
    assert!(r.confidence > GUESS_CAP, "{r:?}");
    // The π/4 pattern with a multipath envelope (corrected kurtosis 1.4): no π/4-DQPSK.
    let mut mp = feats();
    mp.kurtosis_corrected = 1.4;
    let t = Tools {
        adp: Some(adp(Some(2400.0), 1.0)),
        harmonics: Some(line_at(4, 3300.0, "medium", (25.0, 15.0))),
        ..Tools::default()
    };
    let r = top(&mp, &t);
    assert_eq!(
        (r.class, r.label.as_str()),
        (SignalClass::Psk, "QPSK"),
        "{r:?}"
    );
}

/// The hump at π/4-DQPSK's carrier from sinc nulls or from edges whose two levels disagree:
/// an echo on a rect QPSK can fake each of them, so it is a π/4-DQPSK guess (carrier Br/8
/// from the line, ≤ the cap, no QAM) naming both readings. Firm edges with a multipath-like
/// envelope (a QPSK through a channel notching a band edge) are a QPSK guess with the carrier
/// on the line, the π/4 reading in the evidence.
#[test]
fn pi4_from_an_unfirm_hump_is_a_guess() {
    use crate::classify::hump::{Hump, HumpMethod};
    let t = |method, firm| Tools {
        adp: Some(adp(Some(2400.0), 1.0)),
        harmonics: Some(XnSummary {
            qam_hint: true,
            qam_unsettled: None,
            hump_carrier: Some(Hump {
                carrier: 3005.0,
                method,
                firm,
            }),
            ..line_at(4, 3300.0, "medium", (25.0, 15.0))
        }),
        ..Tools::default()
    };
    let mut single = feats();
    single.kurtosis_corrected = 1.2;
    let mut multi = feats();
    multi.kurtosis_corrected = 1.43;
    for (f, method, firm, what) in [
        (&single, HumpMethod::Nulls, false, "nulls"),
        (&single, HumpMethod::Edges, false, "levels disagree"),
        (
            &multi,
            HumpMethod::Edges,
            false,
            "levels disagree, multipath envelope",
        ),
    ] {
        let (ranked, params) = decide(f, &t(method, firm));
        let w = format!("{what}: {ranked:?}");
        assert_eq!(ranked[0].label, "π/4-DQPSK", "{w}");
        assert!(ranked[0].confidence <= GUESS_CAP + 1e-9, "{w}");
        assert!(ranked.iter().all(|r| r.class != SignalClass::Qam), "{w}");
        assert_eq!(params.carrier, Some(3000.0), "{w}");
        assert!(
            ranked[0]
                .evidence
                .iter()
                .any(|e| e.contains("or a QPSK through an echo")),
            "{w}"
        );
    }
    // Firm edges with a multipath-like envelope: a QPSK guess, the carrier on the line.
    let (ranked, params) = decide(&multi, &t(HumpMethod::Edges, true));
    assert_eq!(ranked[0].label, "QPSK", "{ranked:?}");
    assert!(ranked[0].confidence <= GUESS_CAP + 1e-9, "{ranked:?}");
    assert!(
        ranked.iter().all(|r| r.class != SignalClass::Qam),
        "{ranked:?}"
    );
    assert_eq!(params.carrier, Some(3300.0), "{ranked:?}");
    assert!(
        ranked[0]
            .evidence
            .iter()
            .any(|e| e.contains("or of a π/4-DQPSK (carrier 3000.0 Hz")),
        "{ranked:?}"
    );
    // Firm edges and a single-path envelope: confirmed.
    let (ranked, _) = decide(&single, &t(HumpMethod::Edges, true));
    assert_eq!(ranked[0].label, "π/4-DQPSK", "{ranked:?}");
    assert!(ranked[0].confidence > GUESS_CAP, "{ranked:?}");
}

/// A comb of X⁴ lines Br apart (both sidelines as strong as the line) Br/8 off the centre with
/// a constant envelope is a 4-level CPFSK with h = ¼ (C4FM): the PSK is damped and capped,
/// MFSK-4 is the (capped) answer with the C4FM tones.
#[test]
fn pi4_comb_with_constant_envelope_is_an_mfsk4_guess() {
    let f = feats();
    // The centre estimate 40 Hz off: the tones come from the line, Br/8 from the carrier.
    let t = Tools {
        adp: Some(adp(Some(2400.0), 1.0)),
        harmonics: Some(XnSummary {
            centre: Some(3040.0),
            ..line_at(4, 3300.0, "medium", (26.0, 27.5))
        }),
        aof: Some(aof(&[3150.0])),
        ..Tools::default()
    };
    let (ranked, params) = decide(&f, &t);
    assert_eq!(ranked[0].class, SignalClass::Mfsk, "{ranked:?}");
    assert_eq!(ranked[0].label, "MFSK-4", "{ranked:?}");
    for r in &ranked {
        assert!(r.confidence <= GUESS_CAP + 1e-9, "{r:?}");
    }
    assert_eq!(params.tone_count, Some(4));
    assert_eq!(params.tones, vec![2100.0, 2700.0, 3300.0, 3900.0]);
    assert_eq!(params.spacing_hz, Some(600.0));
    assert_eq!(params.carrier, Some(3000.0));
    // A varying envelope: no MFSK-4 from the comb.
    let mut f2 = f.clone();
    f2.kurtosis_corrected = 1.3;
    let (ranked, _) = decide(&f2, &t);
    assert!(
        ranked.iter().all(|r| r.class != SignalClass::Mfsk),
        "{ranked:?}"
    );
}

/// Three AOF tones at least 0.9·Br apart sharing the blocks are an MFSK grid, not a PSK hump
/// with its shoulders, also when X^N's line is near (not on) the middle tone; a dominant
/// middle tone (a PSK's dwell) is still damped.
#[test]
fn wide_mfsk3_grid_is_not_damped_as_a_psk_hump() {
    let f = feats();
    let line = XnSummary {
        carrier: Some(1812.5),
        confidence: Some("medium"),
        br: None,
        ..xn(Some(8), false)
    };
    let grid = |counts: Vec<usize>| AofSummary {
        counts,
        spacing: Some(49.7),
        good_fraction: 1.0,
        ..aof(&[1750.5, 1800.1, 1849.9])
    };
    let t = Tools {
        adp: Some(adp(Some(50.0), 0.93)),
        aof: Some(grid(vec![900, 1000, 1100])),
        harmonics: Some(line),
        ..Tools::default()
    };
    let (ranked, _) = decide(&f, &t);
    assert_eq!(ranked[0].class, SignalClass::Mfsk, "{ranked:?}");
    assert!(ranked[0].confidence > GUESS_CAP, "{ranked:?}");
    assert!(
        !ranked[0]
            .evidence
            .iter()
            .any(|e| e.contains("two shoulders")),
        "{ranked:?}"
    );
    let t = Tools {
        aof: Some(grid(vec![300, 5000, 280])),
        ..t
    };
    let (ranked, _) = decide(&f, &t);
    let m = ranked
        .iter()
        .find(|r| r.class == SignalClass::Mfsk)
        .unwrap();
    assert!(
        m.evidence.iter().any(|e| e.contains("two shoulders")),
        "{m:?}"
    );
}

/// An MFSK-3 at 600 Bd (h = 1) on which ADP locked at 1200 Bd: the X³ "carrier" on its middle
/// tone with X^N's Br 600 is no confirmed PSK — the grid is measured against X^N's Br when
/// ADP is at twice it (the PSK confirmation accepts that ratio).
#[test]
fn mfsk_grid_against_xn_br_when_adp_is_at_twice_it() {
    let line = XnSummary {
        carrier: Some(9000.0),
        br: Some(600.0),
        ..xn(Some(3), false)
    };
    let t = Tools {
        adp: Some(adp(Some(1200.0), 1.0)),
        aof: Some(AofSummary {
            counts: vec![28102, 31087, 26252],
            spacing: Some(599.3),
            good_fraction: 1.0,
            ..aof(&[8401.1, 8999.8, 9599.7])
        }),
        harmonics: Some(line),
        ..Tools::default()
    };
    let (ranked, _) = decide(&feats(), &t);
    for r in ranked.iter().filter(|r| r.class == SignalClass::Psk) {
        assert!(r.confidence <= GUESS_CAP + 1e-9, "{r:?}");
    }
    assert_eq!(ranked[0].class, SignalClass::Mfsk, "{ranked:?}");
    assert!(ranked[0].confidence > GUESS_CAP, "{ranked:?}");
}

/// A confirmed π/4-DQPSK (firm steep hump edges Br/8 from the X⁴ line, kurtosis 1.2) explains
/// AOF's four "tones" at its phase-step excursions (±Br/8, ±3·Br/8): the MFSK guess is damped
/// and no longer holds the π/4-DQPSK at the cap (it read 0.42).
#[test]
fn confirmed_pi4_explains_the_aof_tones() {
    use crate::classify::hump::{Hump, HumpMethod};
    let mut f = feats();
    f.kurtosis_corrected = 1.2;
    let t = Tools {
        adp: Some(adp(Some(2400.0), 1.0)),
        harmonics: Some(XnSummary {
            hump_carrier: Some(Hump {
                carrier: 3000.0,
                method: HumpMethod::Edges,
                firm: true,
            }),
            ..line_at(4, 3300.0, "low", (25.0, 15.0))
        }),
        aof: Some(AofSummary {
            spacing: Some(600.0),
            good_fraction: 0.85,
            ..aof(&[2100.0, 2700.0, 3300.0, 3900.0])
        }),
        ..Tools::default()
    };
    let (ranked, params) = decide(&f, &t);
    assert_eq!(ranked[0].label, "π/4-DQPSK", "{ranked:?}");
    assert!(ranked[0].confidence > GUESS_CAP, "{ranked:?}");
    assert_eq!(params.carrier, Some(3000.0));
    let m = ranked.iter().find(|r| r.class == SignalClass::Mfsk);
    assert!(
        m.is_some_and(|m| m
            .evidence
            .iter()
            .any(|e| e.contains("phase steps") && e.contains("not FSK tones"))),
        "{ranked:?}"
    );
}

/// C4FM with AOF's four tones near the comb's grid (5–15 % of the spacing off, the spacing
/// 8 % short): the carrier and tones come from X⁴'s line; a tone off the grid keeps AOF's.
#[test]
fn c4fm_tones_from_the_line_when_aof_is_on_its_grid() {
    let f = feats();
    let t = |tones: &[f64]| Tools {
        adp: Some(adp(Some(2400.0), 1.0)),
        harmonics: Some(XnSummary {
            centre: Some(3040.0),
            ..line_at(4, 3300.0, "medium", (26.0, 27.5))
        }),
        aof: Some(AofSummary {
            spacing: Some(550.0),
            ..aof(tones)
        }),
        ..Tools::default()
    };
    let (ranked, params) = decide(&f, &t(&[2170.0, 2720.0, 3260.0, 3820.0]));
    assert_eq!(ranked[0].label, "MFSK-4", "{ranked:?}");
    assert_eq!(params.tones, vec![2100.0, 2700.0, 3300.0, 3900.0]);
    assert_eq!(params.spacing_hz, Some(600.0));
    assert_eq!(params.shift_hz, Some(1800.0));
    assert_eq!(params.carrier, Some(3000.0));
    // The lowest tone 300 Hz (0.125·Br) off its grid position: AOF's tones.
    let tones = [2400.0, 2720.0, 3260.0, 3820.0];
    let (ranked, params) = decide(&f, &t(&tones));
    if ranked[0].class == SignalClass::Mfsk {
        assert_eq!(params.tones, tones.to_vec(), "{ranked:?}");
    }
}

/// A QPSK line at 1850 Hz (Br 1200, 2·Fc and 4·Fc on no clock line) with ADP's clock, and the
/// extra X^N order lines `lines`.
fn qpsk_with(lines: Vec<crate::classify::XnLine>) -> Tools {
    Tools {
        adp: Some(adp(Some(1200.0), 1.0)),
        harmonics: Some(XnSummary {
            carrier: Some(1850.0),
            order_lines: lines,
            ..xn(Some(4), false)
        }),
        ..Tools::default()
    }
}

fn order_line(n: u32, carrier: f64) -> crate::classify::XnLine {
    crate::classify::XnLine {
        n,
        carrier,
        prominence_db: 20.0,
        clear: true,
    }
}

fn assert_psk_guess(f: &Features, t: &Tools, why: &str) {
    let (ranked, _) = decide(f, t);
    let psk: Vec<&Ranked> = ranked
        .iter()
        .filter(|r| matches!(r.class, SignalClass::Psk | SignalClass::Qam))
        .collect();
    assert!(!psk.is_empty(), "{ranked:?}");
    for r in psk {
        assert!(r.confidence <= GUESS_CAP + 1e-9, "{r:?}");
        assert!(r.evidence.iter().any(|e| e.contains(why)), "{why}: {r:?}");
    }
}

fn assert_psk_confirmed(f: &Features, t: &Tools, what: &str) {
    let r = top(f, t);
    assert_eq!(r.class, SignalClass::Psk, "{what}: {r:?}");
    assert!(r.confidence > GUESS_CAP, "{what}: {r:?}");
}

/// K-4: a QPSK / PSK-8 / QAM has no X² line through any linear channel (E[a²] = 0); a clear X²
/// line at 2·Fc or 2·Fc ± Br/2 (MSK's pair) leaves the n-Ary ≥ 4 unsettled. Elsewhere, or on a
/// clock line, it changes nothing.
#[test]
fn x2_line_withholds_the_qpsk_confirmation() {
    let f = feats();
    assert_psk_confirmed(&f, &qpsk_with(Vec::new()), "no X² line");
    assert_psk_guess(
        &f,
        &qpsk_with(vec![order_line(2, 1850.0)]),
        "X²: a clear line",
    );
    assert_psk_guess(
        &f,
        &qpsk_with(vec![order_line(2, 2150.0)]),
        "X²: a clear line",
    );
    assert_psk_confirmed(
        &f,
        &qpsk_with(vec![order_line(2, 1970.0)]),
        "X² line 0.1·Br off",
    );
    assert_psk_confirmed(
        &f,
        &qpsk_with(vec![crate::classify::XnLine {
            clear: false,
            ..order_line(2, 1850.0)
        }]),
        "X² line not clear",
    );
    // Fc 1500 Hz: the X² line at 1800 Hz (+Br/4) is the clock line 2 × 1800 = 3·Br — a
    // clock line of a rect pulse at 6 samples per symbol (7200 Hz), not at 8000 Hz.
    let mut t = qpsk_with(vec![order_line(2, 1800.0)]);
    t.harmonics.as_mut().unwrap().carrier = Some(1500.0);
    assert_psk_guess(&f, &t, "X²: a clear line");
    let mut few = feats();
    few.sample_rate = 7200.0;
    // At 6 samples per symbol only a rect pulse (the hump's sinc nulls) makes it a clock line.
    assert_psk_guess(&few, &t, "X²: a clear line");
    t.harmonics.as_mut().unwrap().hump_carrier = Some(crate::classify::hump::Hump {
        carrier: 1500.0,
        method: crate::classify::hump::HumpMethod::Nulls,
        firm: false,
    });
    assert_psk_confirmed(&few, &t, "X² on a clock line");
}

/// K-4: a PSK-8 has no X⁴ line (E[a⁴] = 0): a clear X⁴ line on the Br/8 comb of the carrier
/// is a QPSK / π/4-DQPSK whose X⁴ carrier line a channel notched.
#[test]
fn x4_line_withholds_the_psk8_confirmation() {
    let f = feats();
    let psk8 = |lines| {
        let mut t = qpsk_with(lines);
        let x = t.harmonics.as_mut().unwrap();
        x.n_ary = Some(8);
        x.order = Some(8);
        t
    };
    assert_psk_confirmed(&f, &psk8(Vec::new()), "no X⁴ line");
    assert_psk_guess(&f, &psk8(vec![order_line(4, 1850.0)]), "X⁴: a clear line");
    assert_psk_guess(&f, &psk8(vec![order_line(4, 2000.0)]), "X⁴: a clear line");
    assert_psk_confirmed(&f, &psk8(vec![order_line(4, 1910.0)]), "X⁴ off the comb");
    // The X⁸ line is a QPSK's: read as a QPSK guess.
    let (ranked, params) = decide(&f, &psk8(vec![order_line(4, 1850.0)]));
    assert_eq!(ranked[0].label, "QPSK", "{ranked:?}");
    assert!(ranked[0].confidence <= GUESS_CAP, "{ranked:?}");
    assert_eq!(params.n_ary, Some(4));
}

/// Aliasing: lines of z^N at k·Br, also folded at the sample rate, are clock lines.
#[test]
fn clock_lines_fold_at_the_sample_rate() {
    // Folded clock lines always count (Fc 1850 Hz, 8000 Hz, Br 1200).
    assert!(at_clock_line(8000.0 - 2400.0, 1200.0, 8000.0, 1850.0, true));
    assert!(!at_clock_line(8000.0, 1200.0, 8000.0, 1850.0, true));
    // Unfolded ones only with a rect pulse at few samples per symbol or a carrier at sr/4.
    assert!(!at_clock_line(3600.0, 1200.0, 8000.0, 1800.0, true));
    assert!(at_clock_line(3600.0, 1200.0, 7200.0, 1800.0, true));
    // Few samples per symbol without a rect pulse (RRC): no unfolded clock line.
    assert!(!at_clock_line(3600.0, 1200.0, 7000.0, 1500.0, false));
    assert!(at_clock_line(3600.0, 1200.0, 7000.0, 1500.0, true));
    assert!(!at_clock_line(7200.0, 2400.0, 9600.0, 1800.0, false));
    assert!(at_clock_line(-1200.0, 1200.0, 8000.0, 2000.0, true));
    assert!(!at_clock_line(3700.0, 1200.0, 7200.0, 1850.0, true));
}

/// Reviewer: at standard HF carriers (1800 Hz, Br 1200 / 2400) 2·Fc and 4·Fc are multiples
/// of Br; an MSK's X² line under a QPSK and a QPSK's X⁴ line under a PSK-8 still withhold the
/// confirmation.
#[test]
fn hf_carrier_on_a_clock_multiple_still_counts() {
    // Also an RRC signal at 2400 Bd sampled at 9600 Hz (4 samples per symbol, no sinc
    // nulls): STANAG 4285's X⁴ at 7200 Hz = 3·Br is no clock line.
    for (br, sr) in [(1200.0, 8000.0), (2400.0, 48000.0), (2400.0, 9600.0)] {
        let mut f = feats();
        f.sample_rate = sr;
        let t = |n: u32, lines: Vec<crate::classify::XnLine>| {
            let mut t = qpsk_with(lines);
            t.adp = Some(adp(Some(br), 1.0));
            let x = t.harmonics.as_mut().unwrap();
            x.carrier = Some(1800.0);
            x.br = Some(br);
            x.n_ary = Some(n);
            x.order = Some(n);
            t
        };
        assert_psk_confirmed(&f, &t(4, Vec::new()), "QPSK alone");
        assert_psk_guess(&f, &t(4, vec![order_line(2, 1800.0)]), "X²: a clear line");
        assert_psk_guess(
            &f,
            &t(4, vec![order_line(2, 1800.0 + 0.25 * br)]),
            "X²: a clear line",
        );
        assert_psk_guess(&f, &t(8, vec![order_line(4, 1800.0)]), "X⁴: a clear line");
    }
}

/// K-4: two plain-spectrum lines inside the band spaced a multiple of Br/2 are an FSK's tones
/// (integer index): X^N's line on them is no PSK carrier.
#[test]
fn fsk_tone_lines_withhold_the_psk_confirmation() {
    let f = feats();
    let with_pair = |pair: Option<(f64, f64)>| {
        let mut t = qpsk_with(Vec::new());
        t.harmonics.as_mut().unwrap().plain_fsk = pair;
        t
    };
    let x = |pair| with_pair(pair).harmonics.unwrap();
    assert_eq!(
        fsk_tone_lines(&f, &x(Some((2100.0, 1500.0))), &[], 1200.0),
        Some((1500.0, 2100.0, 1))
    );
    assert_eq!(
        fsk_tone_lines(&f, &x(Some((1500.0, 2100.0))), &[], 1000.0),
        None
    );
    assert_psk_guess(
        &f,
        &with_pair(Some((1500.0, 2100.0))),
        "plain spectrum: two",
    );
    // The tones are FSK evidence: the PSK support (0.85) is halved, not only capped.
    let (ranked, _) = decide(&f, &with_pair(Some((1500.0, 2100.0))));
    let psk = ranked.iter().find(|r| r.class == SignalClass::Psk).unwrap();
    assert!((psk.support - 0.425).abs() < 1e-9, "{psk:?}");
    // Plain-spectrum lines that X^N did not take for a switching FSK pair (a residual carrier
    // and a spur, a frame comb) are no FSK tones, whatever their spacing.
    let line = |freq: f64| crate::classify::features::SpecLine {
        freq,
        level_db: -40.0,
        prominence_db: 20.0,
        share: 0.2,
    };
    let mut lines = feats();
    lines.lines = vec![line(1850.0), line(2450.0)];
    lines.active_band = (1200.0, 2600.0);
    assert_psk_confirmed(&lines, &with_pair(None), "carrier and spur");
    // AOF dwelling on the spur too (it switches): two FSK tones; on one of them only: none.
    let with_aof = |tones: &[f64]| Tools {
        aof: Some(aof(tones)),
        ..with_pair(None)
    };
    assert_eq!(
        fsk_tone_lines(&lines, &x(None), &[1851.0, 2449.0], 1200.0),
        Some((1850.0, 2450.0, 1))
    );
    assert_eq!(fsk_tone_lines(&lines, &x(None), &[1851.0], 1200.0), None);
    assert_psk_guess(&lines, &with_aof(&[1851.0, 2449.0]), "plain spectrum: two");
    // Five lines in band are a line comb even without X^N's verdict.
    let mut five = lines.clone();
    five.lines = (0..5)
        .map(|k| line(1850.0 + 600.0 * f64::from(k) / 4.0))
        .collect();
    let five_tones: Vec<f64> = five.lines.iter().map(|l| l.freq).collect();
    assert_eq!(fsk_tone_lines(&five, &x(None), &five_tones, 1200.0), None);
    let mut comb = with_pair(None);
    comb.harmonics.as_mut().unwrap().plain_comb = true;
    lines.lines = (0..12)
        .map(|k| line(1500.0 + 9.375 * 64.0 * f64::from(k) / 8.0))
        .collect();
    assert_psk_confirmed(&lines, &comb, "frame comb");
}

/// K-4: the hump's channel-robust carrier (edges / sinc nulls) away from X^N's line names
/// another carrier; on the line it agrees.
#[test]
fn hump_carrier_off_the_line_withholds_the_confirmation() {
    let f = feats();
    let with_hump = |c: f64| {
        let mut t = qpsk_with(Vec::new());
        t.harmonics.as_mut().unwrap().hump_carrier = Some(crate::classify::hump::Hump {
            carrier: c,
            method: crate::classify::hump::HumpMethod::Edges,
            firm: true,
        });
        t
    };
    assert_psk_confirmed(&f, &with_hump(1860.0), "hump on the line");
    assert_psk_guess(&f, &with_hump(1850.0 + 0.1 * 1200.0), "the hump's");
}

/// K-4: noise is confirmed only while the floor near the band is the record's floor; a raised
/// floor is a signal filling the band at a low SNR.
#[test]
fn noise_needs_the_record_floor() {
    let mut f = feats();
    f.snr_db = 0.0;
    f.residual_snr_db = 0.0;
    let r = top(&f, &Tools::default());
    assert_eq!(r.class, SignalClass::Noise, "{r:?}");
    assert!(r.confidence > GUESS_CAP, "{r:?}");
    f.floor_rise_db = 3.0;
    let (ranked, _) = decide(&f, &Tools::default());
    for r in ranked.iter().filter(|r| r.class == SignalClass::Noise) {
        assert!(r.confidence <= GUESS_CAP + 1e-9, "{r:?}");
        assert!(
            r.evidence
                .iter()
                .any(|e| e.contains("above the record's floor")),
            "{r:?}"
        );
    }
}

/// AOF's weak in-between tones (the transitions of a two-tone FSK through a channel) are
/// dropped, leaving the pair; a balanced MFSK alphabet or an unbalanced pair is kept; X^N's
/// FSK tone pair on AOF's extreme tones drops the inner ones that hold fewer blocks.
#[test]
fn effective_aof_drops_transition_tones() {
    // ADP at 100 Bd: the outer tones dwell 11 ms (a symbol), the inner ones 2 ms (passes).
    let runs = |inner: f64| vec![Some(0.011), Some(inner), Some(inner), Some(0.011)];
    let with_runs = |counts: Vec<usize>, fsk_like: Option<(f64, f64)>, inner: f64| Tools {
        adp: Some(adp(Some(100.0), 1.0)),
        aof: Some(AofSummary {
            counts,
            tone_run_p90_s: runs(inner),
            ..aof(&[1000.0, 1150.0, 1300.0, 1450.0])
        }),
        harmonics: Some(XnSummary {
            fsk_like,
            ..xn(None, false)
        }),
        ..Tools::default()
    };
    let with =
        |counts: Vec<usize>, fsk_like: Option<(f64, f64)>| with_runs(counts, fsk_like, 0.002);
    let (a, note) = effective_aof(&with(vec![100, 10, 12, 90], None)).unwrap();
    assert_eq!(a.tones, vec![1000.0, 1450.0]);
    assert_eq!((a.spacing, a.grid_n), (Some(450.0), Some(2)));
    assert!(note.unwrap().contains("1150.0 / 1300.0"));
    // The same shares with inner runs a symbol long: rare MFSK symbols, kept (an MFSK-4 with
    // usage 0.4 / 0.1 / 0.1 / 0.4).
    let (a, note) = effective_aof(&with_runs(vec![100, 10, 12, 90], None, 0.011)).unwrap();
    assert_eq!((a.tones.len(), note), (4, None));
    // Without the runs nothing is dropped.
    let mut bare = with(vec![100, 10, 12, 90], None);
    bare.aof.as_mut().unwrap().tone_run_p90_s.clear();
    assert_eq!(effective_aof(&bare).unwrap().0.tones.len(), 4);
    // A two-tone reading that rests on the reduced set is confirmed only when every dropped
    // tone is a plain transition: runs ≤ 35 % of a symbol and < 10 % of all blocks.
    let mut f2 = feats();
    f2.kurtosis_corrected = 1.0;
    let fsk2 = |t: &Tools| {
        let (ranked, _) = decide(&f2, t);
        ranked
            .into_iter()
            .find(|r| r.class == SignalClass::Fsk2)
            .unwrap()
    };
    // Passes 0.2 symbol long, 5 % of the blocks each: confirmed.
    let fsk = fsk2(&with(vec![100, 10, 12, 90], None));
    assert!(fsk.confidence > GUESS_CAP, "{fsk:?}");
    assert!(
        !fsk.evidence.iter().any(|e| e.contains("reduced tone set")),
        "{fsk:?}"
    );
    // Between 0.35 and 0.5 symbol (0.4): dropped, but the reading stays a guess.
    let t = with_runs(vec![100, 10, 12, 90], None, 0.004);
    assert_eq!(effective_aof(&t).unwrap().0.tones.len(), 2);
    let fsk = fsk2(&t);
    assert!(fsk.confidence <= GUESS_CAP + 1e-9, "{fsk:?}");
    assert!(
        fsk.evidence.iter().any(|e| e.contains("reduced tone set")),
        "{fsk:?}"
    );
    // Short passes that hold 10 % of the blocks or more (X^N's pair on the extremes, inner
    // tones at 40 % of them: 15 % of all blocks): a guess too.
    let t = with(vec![100, 40, 40, 90], Some((1001.0, 1449.0)));
    assert_eq!(effective_aof(&t).unwrap().0.tones.len(), 2);
    let fsk = fsk2(&t);
    assert!(fsk.confidence <= GUESS_CAP + 1e-9, "{fsk:?}");
    // A random MFSK-4 alphabet: every tone comparable.
    let (a, note) = effective_aof(&with(vec![100, 60, 70, 90], None)).unwrap();
    assert_eq!(a.tones.len(), 4);
    assert!(note.is_none());
    // Two strong tones, one with more than twice the other's blocks: a carrier dwell.
    let (a, _) = effective_aof(&with(vec![100, 10, 40, 12], None)).unwrap();
    assert_eq!(a.tones.len(), 4);
    // X^N's plain-spectrum tones on the extremes, the inner tones fewer.
    let (a, note) = effective_aof(&with(vec![100, 30, 40, 90], Some((1001.0, 1449.0)))).unwrap();
    assert_eq!(a.tones, vec![1000.0, 1450.0]);
    assert!(note.unwrap().contains("plain-spectrum tones"));
    let (a, _) = effective_aof(&with(vec![100, 95, 60, 90], Some((1001.0, 1449.0)))).unwrap();
    assert_eq!(a.tones.len(), 4);
    // Inner tones need less than half the extremes' blocks (an MFSK-4 with h = 1, outer tones
    // as lines, inner ones at 60–70 %, stays an MFSK-4).
    let (a, _) = effective_aof(&with(vec![100, 70, 60, 90], Some((1001.0, 1449.0)))).unwrap();
    assert_eq!(a.tones.len(), 4);
    // An MFSK-3 with h = 1 (its outer tones lines of the plain spectrum, X^N's pair) whose
    // middle tone holds 60 % of the blocks stays an MFSK-3, confirmed with ADP's clock.
    let mfsk3 = Tools {
        adp: Some(adp(Some(150.0), 1.0)),
        aof: Some(AofSummary {
            counts: vec![100, 60, 90],
            spacing: Some(150.0),
            ..aof(&[1000.0, 1150.0, 1300.0])
        }),
        harmonics: Some(XnSummary {
            fsk_like: Some((1000.0, 1300.0)),
            ..xn(None, false)
        }),
        ..Tools::default()
    };
    let (a, note) = effective_aof(&mfsk3).unwrap();
    assert_eq!((a.tones.len(), note), (3, None));
    let mut f = feats();
    f.kurtosis_corrected = 1.0;
    let r = top(&f, &mfsk3);
    assert_eq!(r.class, SignalClass::Mfsk, "{r:?}");
}

/// A tone on the carrier with DWELL_RATIO × the blocks of every other is a rect PSK's dwell.
#[test]
fn dwell_tone_needs_the_ratio() {
    let a = |counts: Vec<usize>| AofSummary {
        counts,
        ..aof(&[1600.0, 1800.0, 2000.0])
    };
    assert!(dwell_tone(&a(vec![60, 100, 60]), 1800.0));
    assert!(!dwell_tone(&a(vec![80, 100, 80]), 1800.0));
    assert!(!dwell_tone(&a(vec![60, 100, 60]), 1900.0));
}

/// An MFSK with h ≥ 1 and an even alphabet leaves an X² line halfway between its middle
/// tones: X^N's carrier there confirms no PSK.
#[test]
fn mfsk_grid_midpoint_is_no_psk_carrier() {
    let f = feats();
    let t = Tools {
        adp: Some(adp(Some(1200.0), 1.0)),
        aof: Some(AofSummary {
            spacing: Some(1200.0),
            ..aof(&[600.0, 1800.0, 3000.0, 4200.0])
        }),
        harmonics: Some(XnSummary {
            carrier: Some(2400.0),
            ..xn(Some(2), false)
        }),
        ..Tools::default()
    };
    let (ranked, _) = decide(&f, &t);
    assert!(
        ranked.iter().any(|r| r.class == SignalClass::Psk),
        "{ranked:?}"
    );
    for r in ranked.iter().filter(|r| r.class == SignalClass::Psk) {
        assert!(r.confidence <= GUESS_CAP + 1e-9, "{r:?}");
    }
}

/// K-4: tone runs much longer than ADP's symbol (a quarter of them ≥ 2.5 symbols) mean ADP
/// locked on a harmonic of the keying rate (an ITA-2 at 50 Bd read at 300 Bd): no FSK
/// confirmation, the keying rate in the evidence.
#[test]
fn tone_runs_longer_than_adp_symbols_confirm_no_fsk() {
    let mut f = feats();
    f.kurtosis_corrected = 1.0;
    let t = |p25: f64| Tools {
        adp: Some(adp(Some(299.8), 1.0)),
        aof: Some(AofSummary {
            run_p25_s: Some(p25),
            ..aof(&[1276.8, 1726.8])
        }),
        ..Tools::default()
    };
    let r = top(&f, &t(0.0036));
    assert_eq!(r.class, SignalClass::Fsk2, "{r:?}");
    assert!(r.confidence > GUESS_CAP, "{r:?}");
    let r = top(&f, &t(0.0193));
    assert_eq!(r.class, SignalClass::Fsk2, "{r:?}");
    assert!(r.confidence <= GUESS_CAP + 1e-9, "{r:?}");
    assert!(
        r.evidence
            .iter()
            .any(|e| e.contains("about 6 × the rate of a keying at about 50.0 Bd")),
        "{r:?}"
    );
    // No Br and no h from the harmonic (Apply must not write 300 Bd / h 1.5).
    let (_, params) = decide(&f, &t(0.0193));
    assert_eq!((params.br, params.h, params.br_source), (None, None, None));
    assert_eq!(params.tones.len(), 2);
    let (_, params) = decide(&f, &t(0.0036));
    assert_eq!(params.br, Some(299.8));
    let (ratio, k, b) = keying_harmonic(&t(0.0193), 8000.0).unwrap();
    assert!((ratio - 5.786).abs() < 0.01 && k == 6 && (b - 49.97).abs() < 0.01);
    assert!(keying_harmonic(&t(0.008), 8000.0).is_none());
    // An MSK keeps the Br X^N measured from its line pair (not ADP's harmonic).
    let mut msk = t(0.0193);
    msk.harmonics = Some(XnSummary {
        msk_like: Some((1500.0, 150.0, 1462.5, 1537.5)),
        ..xn(None, false)
    });
    let p = parameters(SignalClass::Msk, "MSK/GMSK", &f, &msk);
    assert_eq!(p.br, Some(150.0), "{p:?}");
    assert_eq!(p.br_source.as_deref(), Some("X^N line pair"));
    assert_eq!(p.h, Some(0.5), "{p:?}");
}

/// K-4: a weak clock of the envelope detector alone (< 0.7, a frame comb's line of periodic
/// data can give it) confirms no PSK and gives no Br; seen by both detectors, or strong, it
/// does.
#[test]
fn weak_envelope_clock_confirms_no_psk() {
    let f = feats();
    let tc = |confidence: f64, both: bool, plain_comb: bool| Tools {
        adp: Some(AdpSummary {
            detector: Some(Detector::Envelope),
            both,
            ..adp(Some(1200.0), confidence)
        }),
        harmonics: Some(XnSummary {
            carrier: Some(1850.0),
            plain_comb,
            ..xn(Some(2), false)
        }),
        ..Tools::default()
    };
    let t = |c, both| tc(c, both, true);
    // Without periodic-data evidence (no line comb) the Br is kept; the PSK is still a guess.
    let (ranked, params) = decide(&f, &tc(0.67, false, false));
    assert!(ranked[0].confidence <= GUESS_CAP + 1e-9, "{ranked:?}");
    assert_eq!(params.br, Some(1200.0));
    // A comb of clear X² lines away from the carrier and its ±Br/2 sidelines is periodic
    // data too; the sidelines alone are not.
    let with_lines = |offsets: &[f64]| {
        let mut t = tc(0.67, false, false);
        let x = t.harmonics.as_mut().unwrap();
        x.order = Some(2);
        x.br = Some(1200.0);
        x.order_lines = offsets
            .iter()
            .map(|d| crate::classify::XnLine {
                n: 2,
                carrier: 1850.0 + d,
                prominence_db: 22.0,
                clear: true,
            })
            .collect();
        t
    };
    let (_, params) = decide(
        &f,
        &with_lines(&[0.0, 600.0, -600.0, 1200.0, -470.0, -200.0]),
    );
    assert_eq!(params.br, None);
    let (_, params) = decide(&f, &with_lines(&[0.0, 600.0, -600.0, 1.0]));
    assert_eq!(params.br, Some(1200.0));
    let (ranked, params) = decide(&f, &t(0.67, false));
    assert_eq!(ranked[0].class, SignalClass::Psk, "{ranked:?}");
    assert!(ranked[0].confidence <= GUESS_CAP + 1e-9, "{ranked:?}");
    assert!(
        ranked[0]
            .evidence
            .iter()
            .any(|e| e.contains("weak envelope line")),
        "{ranked:?}"
    );
    assert_eq!(params.br, None);
    for (c, both) in [(0.67, true), (0.8, false)] {
        let (ranked, params) = decide(&f, &t(c, both));
        assert!(ranked[0].confidence > GUESS_CAP, "{c} {both}: {ranked:?}");
        assert_eq!(params.br, Some(1200.0));
    }
}

/// Goldens: a multipath PSK whose centre estimate moved 0.19·Br or more keeps its
/// confirmation when its ±Br sidelines are well below the line (a comb tooth has a neighbour
/// within OFF_SIDE_DB); a QPSK line with a strong sideline is open to the π/4 reading only
/// with a flat envelope (corrected kurtosis below PI4_OPEN_KC).
#[test]
fn offset_and_pi4_readings_need_their_signature() {
    let mut mp = feats();
    mp.kurtosis_corrected = 1.45;
    let t = |n: u32, fc: f64, sides: (f64, f64)| Tools {
        adp: Some(adp(Some(2400.0), 1.0)),
        harmonics: Some(line_at(n, fc, "medium", sides)),
        ..Tools::default()
    };
    let off = 3000.0 + 0.22 * 2400.0;
    let r = top(&mp, &t(2, off, (21.0, 18.0)));
    assert!(r.confidence > GUESS_CAP, "weak sidelines: {r:?}");
    let r = top(&mp, &t(2, off, (25.0, 18.0)));
    assert!(r.confidence <= GUESS_CAP + 1e-9, "a comb tooth: {r:?}");
    // QPSK on the centre with a sideline 1 dB under the line.
    let r = top(&mp, &t(4, 3010.0, (26.0, 20.0)));
    assert!(r.confidence > GUESS_CAP, "QPSK envelope: {r:?}");
    let mut flat = feats();
    flat.kurtosis_corrected = 1.2;
    let r = top(&flat, &t(4, 3010.0, (26.0, 20.0)));
    assert!(r.confidence <= GUESS_CAP + 1e-9, "flat envelope: {r:?}");
}

/// K-4 tester round: (1) the half-bit lattice of an ITA-2 with 1.5 stop bits (runs of 2+
/// symbols of ADP's Br, measured with short AOF blocks) is a keying harmonic; (2) the passes
/// between the tones of a biased FSK-2 are no MFSK tones; (3) a weak one-detector clock that
/// no X^N line pair backs confirms no FSK.
#[test]
fn tester_round_keying_lattice_transitions_and_weak_clock() {
    // (1) ADP 100 Bd, a quarter of the runs ≥ 21.4 ms (2.14 symbols).
    let lattice = |block: usize| Tools {
        adp: Some(adp(Some(100.0), 0.82)),
        aof: Some(AofSummary {
            run_p25_s: Some(0.0214),
            block,
            ..aof(&[1615.0, 1785.0])
        }),
        ..Tools::default()
    };
    let (r, k, b) = keying_harmonic(&lattice(27), 8000.0).unwrap();
    assert!((r - 2.14).abs() < 0.01 && k == 2 && (b - 50.0).abs() < 0.01);
    // X^N's own Br at the keying rate: measured, no harmonic, and the Br reported is X^N's.
    let measured = Tools {
        harmonics: Some(XnSummary {
            br: Some(50.2),
            ..xn(None, false)
        }),
        ..lattice(27)
    };
    assert!(keying_harmonic(&measured, 8000.0).is_none());
    assert_eq!(xn_keying_br(&measured, 8000.0), Some(50.2));
    assert_eq!(xn_keying_br(&lattice(27), 8000.0), None);
    // Coarse blocks (0.8 symbol): one-symbol runs read long, the bound stays 2.5.
    assert!(keying_harmonic(&lattice(64), 8000.0).is_none());
    // Random data: one-symbol runs read 1.16 symbols.
    let random = Tools {
        aof: Some(AofSummary {
            run_p25_s: Some(0.0116),
            block: 27,
            ..aof(&[1615.0, 1785.0])
        }),
        ..lattice(27)
    };
    assert!(keying_harmonic(&random, 8000.0).is_none());

    // (2) 85 % mark at 300 Bd, shift 600: the in-between "tones" hold 7 % of the space tone's.
    let biased = Tools {
        adp: Some(adp(Some(300.0), 1.0)),
        aof: Some(AofSummary {
            counts: vec![3472, 253, 270, 247, 277, 24455],
            tone_run_p90_s: vec![
                Some(0.004),
                Some(0.0011),
                Some(0.0011),
                Some(0.0011),
                Some(0.0011),
                Some(0.009),
            ],
            ..aof(&[1198.0, 1317.0, 1400.0, 1498.0, 1599.0, 1800.0])
        }),
        ..Tools::default()
    };
    let (e, note) = effective_aof(&biased).unwrap();
    assert_eq!(e.tones, vec![1198.0, 1800.0]);
    assert!(note.unwrap().contains("two strongest tones"));
    // Inner tones with a quarter or more of the weaker extreme's blocks are kept.
    let mfsk = Tools {
        aof: Some(AofSummary {
            counts: vec![1000, 300, 280, 900],
            ..aof(&[1200.0, 1400.0, 1600.0, 1800.0])
        }),
        ..Tools::default()
    };
    assert_eq!(effective_aof(&mfsk).unwrap().0.tones.len(), 4);

    // (3) A weak MFSK-clock line (0.6, one detector) with a shift 0.533 × it (near, not at, an
    // MSK's ½) confirms no FSK-2; X^N's line pair at the same Br backs it; a strong clock or
    // both detectors confirm; a shift of 2 × the Br (an FSK-2 with h = 2) is no MSK comb.
    let mut f = feats();
    f.kurtosis_corrected = 1.0;
    let fsk = |conf: f64, both: bool, pair: Option<f64>| Tools {
        adp: Some(AdpSummary {
            both,
            ..adp(Some(300.0), conf)
        }),
        aof: Some(aof(&[1720.0, 1880.0])),
        harmonics: pair.map(|b| XnSummary {
            msk_like: Some((1800.0, b, 1720.0, 1880.0)),
            ..xn(None, false)
        }),
        ..Tools::default()
    };
    assert!(weak_tone_clock(&fsk(0.6, false, None)));
    assert!(!weak_tone_clock(&fsk(0.6, false, Some(300.0))));
    assert!(weak_tone_clock(&fsk(0.6, false, Some(320.0))));
    assert!(!weak_tone_clock(&fsk(0.6, true, None)));
    assert!(!weak_tone_clock(&fsk(0.8, false, None)));
    let r = top(&f, &fsk(0.6, false, None));
    assert_eq!(r.class, SignalClass::Fsk2, "{r:?}");
    assert!(r.confidence <= GUESS_CAP + 1e-9, "{r:?}");
    assert!(
        r.evidence
            .iter()
            .any(|e| e.contains("comb line of periodic")),
        "{r:?}"
    );
    let r = top(&f, &fsk(0.8, false, None));
    assert!(r.confidence > GUESS_CAP, "{r:?}");
    let wide = Tools {
        aof: Some(aof(&[1500.0, 2100.0])),
        ..fsk(0.6, false, None)
    };
    let r = top(&f, &wide);
    assert_eq!(r.class, SignalClass::Fsk2, "{r:?}");
    assert!(r.confidence > GUESS_CAP, "{r:?}");
}

/// K-6: a confident Multitone grid makes "Parallel multitone" a confirmed class with the grid's
/// N / Br / spacing; a weak or non-grid verdict adds nothing (K-4: no guess above 0.45).
#[test]
fn confident_multitone_grid_confirms_parallel_multitone() {
    use crate::classify::MultitoneSummary;
    use crate::multitone::Verdict;
    let mut f = feats();
    f.kurtosis = 2.0;
    f.kurtosis_corrected = 2.0;
    let grid = |verdict: Verdict, confident: bool| Tools {
        multitone: Some(MultitoneSummary {
            verdict,
            confident,
            confidence: if confident { 0.9 } else { 0.3 },
            br: 47.0,
            spacing_hz: 47.0,
            positions: 66,
            tones_hz: Some((420.0, 3475.0)),
            k_median: 7,
            k_constant: None,
            contrast_db: 30.0,
            seconds: 10.0,
        }),
        ..Tools::default()
    };
    let (ranked, p) = decide(&f, &grid(Verdict::Grid, true));
    assert_eq!(ranked[0].class, SignalClass::Multitone, "{ranked:?}");
    assert!(ranked[0].confidence > GUESS_CAP, "{ranked:?}");
    assert!(
        ranked[0]
            .evidence
            .iter()
            .any(|e| e.contains("Multitone grid: N 66"))
    );
    assert_eq!(
        (p.tone_count, p.br, p.spacing_hz),
        (Some(66), Some(47.0), Some(47.0))
    );
    for (v, c) in [(Verdict::Grid, false), (Verdict::SingleTone, false)] {
        let (ranked, _) = decide(&f, &grid(v, c));
        assert!(
            ranked
                .iter()
                .filter(|r| r.class == SignalClass::Multitone)
                .all(|r| r.confidence <= GUESS_CAP + 1e-9),
            "{ranked:?}"
        );
    }
}

/// A confident Multitone grid over an MFSK (one tone per symbol, or the previous symbol's echo
/// as the second tone: a nearly constant envelope) is no confirmed "Parallel multitone".
#[test]
fn multitone_grid_over_an_mfsk_is_not_confirmed() {
    use crate::classify::MultitoneSummary;
    use crate::multitone::Verdict;
    let tools = |k_median: usize| Tools {
        multitone: Some(MultitoneSummary {
            verdict: Verdict::Grid,
            confident: true,
            confidence: 1.0,
            br: 300.0,
            spacing_hz: 300.0,
            positions: 4,
            tones_hz: Some((1962.0, 2862.0)),
            k_median,
            k_constant: None,
            contrast_db: 27.0,
            seconds: 4.0,
        }),
        ..Tools::default()
    };
    let multitone = |kc: f64, k_median: usize| {
        let mut f = feats();
        f.kurtosis = kc;
        f.kurtosis_corrected = kc;
        let (ranked, _) = decide(&f, &tools(k_median));
        ranked
            .into_iter()
            .find(|r| r.class == SignalClass::Multitone)
            .unwrap()
    };
    // MFSK-4 through an echo (k 1.33, two tones per symbol), and an MFSK-8 (one tone).
    for (kc, k) in [(1.33, 2), (1.12, 2), (1.6, 1)] {
        let r = multitone(kc, k);
        assert!(r.confidence <= GUESS_CAP + 1e-9, "kc {kc} k {k}: {r:?}");
        assert!(
            r.evidence
                .iter()
                .any(|e| e.contains("grid is not confirmed")),
            "{r:?}"
        );
    }
    // Below the bound 1.40: an MFSK through a weaker echo (1.36).
    let r = multitone(1.36, 2);
    assert!(r.confidence <= GUESS_CAP + 1e-9, "kc 1.36: {r:?}");
    // Two tones per symbol in parallel stay confirmed: equal (k ≥ 1.5), or 3 dB apart (1.44,
    // read 1.42).
    for kc in [1.42, 1.5, 2.0] {
        let r = multitone(kc, 2);
        assert!(r.confidence > GUESS_CAP, "kc {kc}: {r:?}");
    }
}

/// An FSK-2 with h = 1 through an echo about a symbol long: AOF adds the two tones mixed as
/// inner "tones" (Br/3 from the outer ones), X^N keeps the integer-index line pair on the
/// outer tones. That is no confirmed MFSK-4; an MFSK-4 with h = 1 (inner tones on the Br/2
/// lattice) still is.
#[test]
fn echo_mixed_inner_tones_off_the_lattice_confirm_no_mfsk() {
    let tools = |tones: &[f64], spacing: f64| Tools {
        adp: Some(adp(Some(300.0), 1.0)),
        aof: Some(AofSummary {
            spacing: Some(spacing),
            ..aof(tones)
        }),
        harmonics: Some(XnSummary {
            fsk_like: Some((tones[0], tones[tones.len() - 1])),
            carrier: None,
            confidence: None,
            br: None,
            ..xn(None, false)
        }),
        ..Tools::default()
    };
    let mut f = feats();
    f.kurtosis = 1.0;
    f.kurtosis_corrected = 1.0;
    let mfsk = |t: &Tools| {
        let (ranked, _) = decide(&f, t);
        ranked
            .into_iter()
            .find(|r| r.class == SignalClass::Mfsk)
            .unwrap()
    };
    let echo = mfsk(&tools(&[4684.4, 4782.2, 4887.4, 4982.4], 99.6));
    assert!(echo.confidence <= GUESS_CAP + 1e-9, "{echo:?}");
    assert!(
        echo.evidence
            .iter()
            .any(|e| e.contains("off its Br/2 lattice")),
        "{echo:?}"
    );
    let real = mfsk(&tools(&[4684.0, 4984.0, 5284.0, 5584.0], 300.0));
    assert!(real.confidence > GUESS_CAP, "{real:?}");
    assert!(
        !real
            .evidence
            .iter()
            .any(|e| e.contains("off its Br/2 lattice")),
        "{real:?}"
    );
}

/// A feature vector with one strong line: 95 % of the power, nothing left above the floor.
fn carrier_feats() -> Features {
    let mut f = feats();
    f.strongest_line_share = 0.95;
    f.residual_snr_db = 1.0;
    f.kurtosis = 1.0;
    f.kurtosis_corrected = 1.0;
    f
}

fn cw(f: &Features, t: &Tools) -> Ranked {
    decide(f, t)
        .0
        .into_iter()
        .find(|r| r.class == SignalClass::Cw)
        .expect("a CW candidate")
}

/// K-4 follow-up: a CW is confirmed only with a steady envelope (one keyed tone of an FSK-2 at
/// 0 dB reads 1.25) and no second AOF tone with ≥ 10 % of the blocks (an FSK idling on its
/// mark); a second tone below that share changes nothing.
#[test]
fn cw_needs_a_steady_envelope_and_no_second_tone() {
    let f = carrier_feats();
    let r = cw(&f, &Tools::default());
    assert!(r.confidence > GUESS_CAP, "{r:?}");
    let mut keyed = carrier_feats();
    keyed.kurtosis_corrected = 1.25;
    // A keying raises the normalised kurtosis too (only a slow fading leaves it at 1).
    keyed.kurtosis_normalised = 1.25;
    let r = cw(&keyed, &Tools::default());
    assert!(r.confidence <= GUESS_CAP + 1e-9, "{r:?}");
    assert!(r.evidence.iter().any(|e| e.contains("not steady")), "{r:?}");
    let two = |counts: Vec<usize>| Tools {
        aof: Some(AofSummary {
            counts,
            ..aof(&[1800.0, 2650.0])
        }),
        ..Tools::default()
    };
    let r = cw(&f, &two(vec![850, 150]));
    assert!(r.confidence <= GUESS_CAP + 1e-9, "{r:?}");
    assert!(
        r.evidence.iter().any(|e| e.contains("second tone")),
        "{r:?}"
    );
    let r = cw(&f, &two(vec![950, 50]));
    assert!(r.confidence > GUESS_CAP, "{r:?}");
}

/// K-4 follow-up: AM is confirmed only when its envelope does not drop to the floor (the mark
/// tone of an FSK idling on mark, alone in the band, drops in 7–15 % of the blocks); with both
/// tones in the band AOF's two tones leave no analog candidate at all.
#[test]
fn am_needs_a_steady_level_and_no_tone_switch() {
    let mut f = feats();
    f.snr_db = 10.0;
    f.residual_snr_db = 10.0;
    f.strongest_line_share = 0.39;
    f.am_symmetry = 0.8;
    let am = |f: &Features, t: &Tools| {
        decide(f, t)
            .0
            .into_iter()
            .find(|r| r.class == SignalClass::Analog)
            .expect("an analog candidate")
    };
    assert!(am(&f, &Tools::default()).confidence > GUESS_CAP);
    let mut d = f.clone();
    d.dropout_share = 0.07;
    let r = am(&d, &Tools::default());
    assert!(r.confidence <= GUESS_CAP + 1e-9, "{r:?}");
    assert!(
        r.evidence.iter().any(|e| e.contains("drops to the floor")),
        "{r:?}"
    );
    let switch = Tools {
        aof: Some(AofSummary {
            counts: vec![850, 150],
            ..aof(&[1800.0, 2650.0])
        }),
        ..Tools::default()
    };
    let (ranked, _) = decide(&f, &switch);
    assert!(
        ranked.iter().all(|r| r.class != SignalClass::Analog),
        "{ranked:?}"
    );
}

/// K-4 follow-up: an X^N MSK pair on the clock lines 1·Br / 2·Br of z² at 4 samples per symbol
/// (2400 Bd at 9600 Hz, carrier 1800 Hz) is a rect PSK's when AOF is good in fewer than 80 %
/// of the blocks or the spectrum has a rect pulse's sinc nulls; an MSK (AOF good 95 %), or
/// the same AOF at 20 samples per symbol, stays confirmed.
#[test]
fn msk_pair_on_rect_clock_lines_is_no_msk() {
    let msk = |sr: f64, good: f64, nulls: bool| {
        let mut f = feats();
        f.sample_rate = sr;
        let t = Tools {
            adp: Some(adp(Some(2400.0), 1.0)),
            aof: Some(AofSummary {
                good_fraction: good,
                ..aof(&[1200.0, 2400.0])
            }),
            harmonics: Some(XnSummary {
                carrier: Some(1800.0),
                msk_like: Some((1800.0, 2400.0, 1200.0, 2400.0)),
                br: Some(2400.0),
                pair_sinc_nulls: nulls,
                ..xn(None, true)
            }),
            ..Tools::default()
        };
        decide(&f, &t)
            .0
            .into_iter()
            .find(|r| r.class == SignalClass::Msk)
            .expect("an MSK candidate")
    };
    let r = msk(9600.0, 0.95, false);
    assert!(r.confidence > GUESS_CAP, "MSK: {r:?}");
    for (good, nulls) in [(0.6, false), (0.95, true)] {
        let r = msk(9600.0, good, nulls);
        assert!(
            r.confidence <= GUESS_CAP + 1e-9,
            "good {good} nulls {nulls}: {r:?}"
        );
        assert!(r.evidence.iter().any(|e| e.contains("rect PSK")), "{r:?}");
    }
    let r = msk(48000.0, 0.6, false);
    assert!(r.confidence > GUESS_CAP, "20 samples per symbol: {r:?}");
}

/// K-4 follow-up: at a few samples per symbol of X^N's Br (≤ 6) ADP at half of it is a
/// subharmonic lock (rect BPSK 2400 Bd at 9600 Hz read at 1200 Bd): no PSK confirmation.
/// With more samples per symbol ×½ still confirms (X^N's sidelines at twice the Br: a QPSK at
/// 300 Bd through multipath read at 600 Bd by X^N, 300 Bd by ADP).
#[test]
fn adp_at_half_the_xn_br_leaves_the_br_unsettled() {
    let half = Tools {
        adp: Some(adp(Some(600.0), 1.0)),
        ..qpsk_with(Vec::new())
    };
    let mut few = feats();
    few.sample_rate = 4800.0;
    assert_psk_guess(&few, &half, "half of X^N's Br");
    assert_psk_confirmed(&feats(), &half, "ADP at ×½, 6.7 samples per symbol");
}

/// K-4 follow-up: two AOF tones ≥ 0.9 Br apart that each dwell for symbols, with X^N's carrier
/// on one of them (X³ on the mark of an ITA-2) or halfway between (X² of an FSK idling on
/// mark), are an FSK-2's line: no PSK confirmation, a confirmed FSK-2. Short-lived shoulder
/// "tones" (a rect PSK's phase-step transients) change nothing.
#[test]
fn fsk_pair_with_the_xn_carrier_on_a_tone_is_no_psk() {
    let mut f = feats();
    f.kurtosis_corrected = 1.0;
    let tools = |carrier: f64, runs: [f64; 2]| Tools {
        adp: Some(adp(Some(75.0), 1.0)),
        aof: Some(AofSummary {
            tone_run_p90_s: runs.iter().map(|&r| Some(r)).collect(),
            ..aof(&[1275.0, 1700.0])
        }),
        harmonics: Some(XnSummary {
            carrier: Some(carrier),
            br: Some(75.0),
            ..xn(Some(3), false)
        }),
        ..Tools::default()
    };
    for carrier in [1275.0, 1487.5, 1700.0] {
        let t = tools(carrier, [0.05, 0.04]);
        let (ranked, _) = decide(&f, &t);
        for r in ranked
            .iter()
            .filter(|r| matches!(r.class, SignalClass::Psk | SignalClass::Qam))
        {
            assert!(r.confidence <= GUESS_CAP + 1e-9, "carrier {carrier}: {r:?}");
        }
        assert_eq!(
            ranked[0].class,
            SignalClass::Fsk2,
            "carrier {carrier}: {ranked:?}"
        );
        assert!(
            ranked[0].confidence > GUESS_CAP,
            "carrier {carrier}: {ranked:?}"
        );
    }
    // Shoulder "tones" lasting a fraction of a symbol, or a carrier tone holding 95 % of the
    // blocks (a rect BPSK's dwell; its shoulder's one-point runs pass the run test where the
    // AOF block is clamped to 8 samples): the rule does not apply.
    let mut dwell = tools(1275.0, [0.05, 0.04]);
    if let Some(a) = dwell.aof.as_mut() {
        a.counts = vec![29256, 1592];
    }
    for t in [tools(1275.0, [0.002, 0.002]), dwell] {
        let (ranked, _) = decide(&f, &t);
        assert!(
            ranked
                .iter()
                .filter(|r| r.class == SignalClass::Psk)
                .all(|r| !r.evidence.iter().any(|e| e.contains("an FSK-2's line"))),
            "{ranked:?}"
        );
    }
}

/// The K-4 dwell bounds follow the classifier's AOF block (⅓ of a symbol) and step (¼ of
/// the block): a single point plus a fifth of a step reads 0.35 of a symbol, a block and two
/// steps ½.
#[test]
fn transition_run_bounds_follow_the_aof_block() {
    let p = crate::fsk::aof::default_params(48_000.0, Some(1000.0));
    assert_eq!((p.block, p.step), (16, 4));
    assert!((AOF_BLOCK_SYMBOLS - p.block as f64 / 48.0).abs() < 1e-12);
    assert!((AOF_STEP_SYMBOLS - p.step as f64 / 48.0).abs() < 1e-12);
    assert_eq!(TRANSITION_RUN_CONFIRM_SYMBOLS, 0.35);
    assert_eq!(TRANSITION_RUN_SYMBOLS, 0.5);
}

/// X^N's X² line of a STANAG 4285-like record (8000 Hz, 2400 Bd): 3.4 % of z²'s power, a
/// frame comb 9.375 Hz apart 2.4–4.2 dB under the line, its own clock sidelines at ±2400 Hz;
/// ADP locked on a frame-comb line (1387.5 Bd, Envelope 0.67), which X^N was given.
fn s4285_xn() -> XnSummary {
    use crate::classify::SidePair;
    XnSummary {
        carrier: Some(1817.72),
        confidence: Some("medium"),
        br: Some(1387.5),
        line_share: Some(0.034),
        side_pair: Some(SidePair {
            spacing: 9.375,
            lower_db: 27.5,
            upper_db: 29.3,
            line_db: 31.7,
        }),
        clock_pair: Some(SidePair {
            spacing: 2400.03,
            lower_db: 23.3,
            upper_db: 24.5,
            line_db: 31.7,
        }),
        ..xn(Some(2), false)
    }
}

fn weak_env_adp(br: f64) -> AdpSummary {
    let mut a = adp(Some(br), 0.67);
    a.detector = Some(Detector::Envelope);
    a
}

/// The order measured on the equalized symbols (`clear` or not), with the STANAG 4285 probe
/// found or not.
fn measured(order: u32, clear: bool, s4285: bool) -> crate::classify::symbol_order::SymbolOrder {
    use crate::classify::symbol_order::{Moment, OrderReading, SymbolOrder};
    let r = |m: u32| if m >= order { 0.6 } else { 0.03 };
    SymbolOrder {
        reading: OrderReading {
            symbols: 4200,
            frame_symbols: Some(256),
            periodic_positions: 128,
            moments: [2, 4, 8].iter().map(|&m| Moment { m, r: r(m) }).collect(),
            order: Some(order),
            clear,
            radial_kurtosis: 3.0,
            ring_split: 0.64,
            qam_like: false,
        },
        br: 2400.03,
        carrier: 1817.72,
        mer_db: 14.0,
        final_carrier_hz: 1817.7,
        s4285_hits: if s4285 { 20 } else { 0 },
        s4285_frames: 24,
        window_start_s: 12.0,
        window_end_s: 14.1,
        windows: 8,
        s4285,
    }
}

/// K-4: an X² line flanked by a frame comb, holding a small share of z²'s power, is the line
/// of periodic symbols: without a measurement of the symbols only the order's lower bound (a
/// guess, no n-Ary), with X^N's own clock sidelines as Br; the order measured clearly on the
/// equalized symbols names the PSK and confirms it, whatever the frame length — ADP's clock
/// on a line of the frame comb (1387.5 Bd = 148 × 9.375 Hz) does not contradict it, a clock
/// at another rate does.
#[test]
fn x2_line_of_periodic_symbols_is_no_bpsk() {
    let f = feats();
    let base = Tools {
        adp: Some(weak_env_adp(1387.5)),
        harmonics: Some(s4285_xn()),
        ..Tools::default()
    };
    let (ranked, p) = decide(&f, &base);
    assert_eq!(ranked[0].label, "PSK (n-Ary >= 4)", "{ranked:?}");
    assert!(ranked[0].confidence <= GUESS_CAP + 1e-9, "{ranked:?}");
    assert!(!ranked.iter().any(|r| r.label == "BPSK"), "{ranked:?}");
    assert_eq!(p.n_ary, None);
    assert!((p.br.unwrap() - 2400.03).abs() < 1e-6, "{p:?}");
    assert_eq!(p.br_source.as_deref(), Some("X^N clock sidelines"));
    assert_eq!(p.carrier, Some(1817.72));
    // A clear 8-PSK on the symbols, the STANAG 4285 probe found: confirmed PSK-8.
    let t = Tools {
        symbols: Some(measured(8, true, true)),
        ..base.clone()
    };
    let (ranked, p) = decide(&f, &t);
    assert_eq!(ranked[0].label, "PSK-8", "{ranked:?}");
    assert!(ranked[0].confidence > GUESS_CAP, "{ranked:?}");
    assert!(
        ranked[0]
            .evidence
            .iter()
            .any(|e| e.contains("STANAG 4285 probe found on 20 of 24 frames")),
        "{ranked:?}"
    );
    assert_eq!(p.n_ary, Some(8));
    assert_eq!(p.br_source.as_deref(), Some("X^N clock sidelines"));
    // The same frame comb with QPSK data: QPSK, never PSK-8.
    let t = Tools {
        symbols: Some(measured(4, true, false)),
        ..base.clone()
    };
    let (ranked, p) = decide(&f, &t);
    assert_eq!(ranked[0].label, "QPSK", "{ranked:?}");
    assert_eq!(p.n_ary, Some(4));
    assert!(!ranked.iter().any(|r| r.label == "PSK-8"), "{ranked:?}");
    // No clear order: a guess without n-Ary.
    let t = Tools {
        symbols: Some(measured(8, false, false)),
        ..base.clone()
    };
    let (ranked, p) = decide(&f, &t);
    assert_eq!(ranked[0].label, "PSK (n-Ary >= 4)", "{ranked:?}");
    assert!(ranked[0].confidence <= GUESS_CAP + 1e-9, "{ranked:?}");
    assert_eq!(p.n_ary, None);
    // A strong ADP clock at another rate: the Br is not settled, a guess.
    let t = Tools {
        adp: Some(adp(Some(2000.0), 1.0)),
        symbols: Some(measured(8, true, false)),
        ..base.clone()
    };
    let (ranked, _) = decide(&f, &t);
    assert_eq!(ranked[0].label, "PSK-8", "{ranked:?}");
    assert!(ranked[0].confidence <= GUESS_CAP + 1e-9, "{ranked:?}");
    // A strong ADP clock on a line of the frame comb (148 × 2400.03 / 256): no disagreement.
    let t = Tools {
        adp: Some(adp(Some(1387.495), 1.0)),
        symbols: Some(measured(8, true, false)),
        ..base.clone()
    };
    let (ranked, _) = decide(&f, &t);
    assert_eq!(ranked[0].label, "PSK-8", "{ranked:?}");
    assert!(ranked[0].confidence > GUESS_CAP, "{ranked:?}");
    // Rings in the modulus (16-QAM data under the sync, r₄ 0.36): QAM-like, a guess, no n-Ary.
    let mut q = measured(4, false, false);
    q.reading.qam_like = true;
    q.reading.radial_kurtosis = 2.1;
    let t = Tools {
        symbols: Some(q),
        ..base.clone()
    };
    let (ranked, p) = decide(&f, &t);
    assert_eq!(ranked[0].label, "PSK (n-Ary >= 4)", "{ranked:?}");
    assert!(ranked[0].confidence <= GUESS_CAP + 1e-9, "{ranked:?}");
    assert!(
        ranked[0].evidence.iter().any(|e| e.contains("QAM-like")),
        "{ranked:?}"
    );
    assert_eq!(p.n_ary, None);
    // ADP's clock agrees with the clock sidelines: confirmed, ADP's Br.
    let t = Tools {
        adp: Some(adp(Some(2400.0), 1.0)),
        harmonics: Some(XnSummary {
            br: Some(2400.0),
            ..s4285_xn()
        }),
        symbols: Some(measured(8, true, false)),
        ..Tools::default()
    };
    let (ranked, p) = decide(&f, &t);
    assert_eq!(ranked[0].label, "PSK-8", "{ranked:?}");
    assert!(ranked[0].confidence > GUESS_CAP, "{ranked:?}");
    assert_eq!(p.br_source.as_deref(), Some("ADP"));
    // The symbols measured the line's own order (BPSK data): no periodic reading.
    let t = Tools {
        symbols: Some(measured(2, true, false)),
        ..t
    };
    let (ranked, _) = decide(&f, &t);
    assert_eq!(ranked[0].label, "BPSK", "{ranked:?}");
}

/// K-4: the frame-comb reading needs all of its evidence — a BPSK's line (most of z²'s
/// power), sidelines at ±Br (the clock, not a comb) or far under the line, or short bursts
/// leave the BPSK as it was.
#[test]
fn periodic_symbols_need_a_weak_line_and_a_strong_fine_comb() {
    use crate::classify::SidePair;
    let f = feats();
    let base = Tools {
        adp: Some(adp(Some(2400.0), 1.0)),
        harmonics: Some(XnSummary {
            br: Some(2400.0),
            ..s4285_xn()
        }),
        ..Tools::default()
    };
    let with = |x: XnSummary| Tools {
        harmonics: Some(x),
        ..base.clone()
    };
    let x0 = base.harmonics.clone().unwrap();
    let cases = [
        // A BPSK's line holds most of z²'s power.
        with(XnSummary {
            line_share: Some(0.82),
            ..x0.clone()
        }),
        // The strongest pair is the clock (±Br).
        with(XnSummary {
            side_pair: Some(SidePair {
                spacing: 2400.0,
                lower_db: 35.0,
                upper_db: 35.0,
                line_db: 57.0,
            }),
            ..x0.clone()
        }),
        // A comb far under the line.
        with(XnSummary {
            side_pair: Some(SidePair {
                spacing: 9.375,
                lower_db: 15.0,
                upper_db: 16.0,
                line_db: 31.7,
            }),
            ..x0.clone()
        }),
    ];
    for t in cases {
        let (ranked, p) = decide(&f, &t);
        assert_eq!(ranked[0].label, "BPSK", "{ranked:?}");
        assert_eq!(p.n_ary, Some(2));
    }
    let mut bursts = feats();
    bursts.duty = 0.2;
    let (ranked, _) = decide(&bursts, &base);
    assert!(ranked.iter().all(|r| r.label != "PSK-8"), "{ranked:?}");
}

/// K-4: two AOF tones without a keying clock whose frequency track repeats every 0.5 s are an
/// analog FM facsimile (confirmed from an autocorrelation of 0.7), the FSK-2 damped; with a
/// keying clock, or a track that does not repeat, nothing changes.
#[test]
fn line_periodic_frequency_track_is_analog_fm() {
    let f = feats();
    let fax = |per: Option<(f64, f64)>, a: AdpSummary| Tools {
        adp: Some(a),
        aof: Some(AofSummary {
            counts: vec![800, 8500],
            good_fraction: 0.73,
            track_period: per.map(|(period_s, corr)| super::super::TrackPeriod {
                period_s,
                corr,
                half_corr: 0.1,
            }),
            ..aof(&[1309.0, 2148.0])
        }),
        ..Tools::default()
    };
    let (ranked, p) = decide(&f, &fax(Some((0.5, 0.86)), adp(None, 0.0)));
    assert_eq!(ranked[0].label, "Analog FM (fax-like)", "{ranked:?}");
    assert!(ranked[0].confidence > GUESS_CAP, "{ranked:?}");
    assert!(
        ranked[0]
            .evidence
            .iter()
            .any(|e| e.contains("120 lines per minute")),
        "{ranked:?}"
    );
    assert_eq!(p.tones, vec![1309.0, 2148.0]);
    assert_eq!(p.shift_hz, Some(839.0));
    assert_eq!(p.carrier, Some(1728.5));
    for r in ranked.iter().filter(|r| r.class == SignalClass::Fsk2) {
        assert!(r.confidence < 0.2, "{ranked:?}");
    }
    // A weaker repetition: a guess.
    let (ranked, _) = decide(&f, &fax(Some((0.5, 0.6)), adp(None, 0.0)));
    let a = ranked
        .iter()
        .find(|r| r.label == "Analog FM (fax-like)")
        .expect("an FM reading");
    assert!(a.confidence <= GUESS_CAP + 1e-9, "{ranked:?}");
    // A keying clock, or no repetition: no FM reading.
    for t in [
        fax(Some((0.5, 0.86)), adp(Some(50.0), 1.0)),
        fax(Some((0.44, 0.1)), adp(None, 0.0)),
        fax(None, adp(None, 0.0)),
        // A repetition shorter than an image line (an ITA-2's idle character), or no peak
        // above half its period.
        fax(Some((0.15, 0.9)), adp(None, 0.0)),
        {
            let mut t = fax(Some((0.5, 0.86)), adp(None, 0.0));
            if let Some(tp) = t.aof.as_mut().and_then(|a| a.track_period.as_mut()) {
                tp.half_corr = 0.8;
            }
            t
        },
    ] {
        let (ranked, _) = decide(&f, &t);
        assert!(
            ranked.iter().all(|r| r.label != "Analog FM (fax-like)"),
            "{ranked:?}"
        );
    }
}

/// K-4: a carrier under QSB (corrected kurtosis 1.5, its normalised kurtosis 1.0; the fading's
/// sidebands inside the line's cluster) is a confirmed CW; mirror-symmetric sidebands above
/// the floor (a lightly modulated AM) withhold the confirmation and give an AM reading.
#[test]
fn cw_under_qsb_is_confirmed_and_weak_sidebands_are_am() {
    let mut qsb = carrier_feats();
    qsb.strongest_line_share = 0.89;
    qsb.residual_snr_db = 24.0;
    qsb.line_cluster_share = 1.0;
    qsb.cluster_residual_snr_db = -9.0;
    qsb.kurtosis_corrected = 1.61;
    qsb.kurtosis_normalised = 0.99;
    let r = cw(&qsb, &Tools::default());
    assert!(r.confidence > GUESS_CAP, "{r:?}");
    let mut am = carrier_feats();
    am.sideband_symmetry = 0.81;
    let (ranked, _) = decide(&am, &Tools::default());
    for r in &ranked {
        assert!(r.confidence <= GUESS_CAP + 1e-9, "{ranked:?}");
    }
    assert!(
        ranked
            .iter()
            .any(|r| r.label == "Analog (AM)" && r.evidence.iter().any(|e| e.contains("lightly"))),
        "{ranked:?}"
    );
    let r = cw(&am, &Tools::default());
    assert!(
        r.evidence
            .iter()
            .any(|e| e.contains("mirror-symmetric sidebands")),
        "{r:?}"
    );
}

/// K-4: a leading "unknown" is never above the guess cap (it read 0.50 with no support at all).
#[test]
fn leading_unknown_is_at_most_the_guess_cap() {
    let (ranked, _) = decide(&feats(), &Tools::default());
    assert_eq!(ranked[0].class, SignalClass::Unknown, "{ranked:?}");
    assert!(ranked[0].confidence <= GUESS_CAP + 1e-9, "{ranked:?}");
    assert!(ranked[0].confidence >= UNKNOWN_BELOW, "{ranked:?}");
}

/// K-1: several strong X⁴ lines on the Br/8 comb of a PSK-8 reading, none of them clear (a
/// QPSK through a strong echo), withhold the confirmation; one such line, lines under
/// X4_COMB_DB or off the comb do not.
#[test]
fn unclear_x4_comb_withholds_the_psk8_confirmation() {
    let f = feats();
    let line = |carrier: f64, db: f64| crate::classify::XnLine {
        n: 4,
        carrier,
        prominence_db: db,
        clear: false,
    };
    let psk8 = |lines| {
        let mut t = qpsk_with(lines);
        let x = t.harmonics.as_mut().unwrap();
        x.n_ary = Some(8);
        x.order = Some(8);
        x.confidence = Some("medium");
        t
    };
    // Br 1200, carrier 1850: the comb is 1850 + k·150 Hz.
    assert_psk_guess(
        &f,
        &psk8(vec![line(2150.0, 17.7), line(1550.0, 16.3)]),
        "X⁴: 2 lines of 14 dB or more on the comb",
    );
    // Read as QPSK: the X⁴ lines rule a PSK-8 out.
    let (ranked, params) = decide(&f, &psk8(vec![line(2150.0, 17.7), line(1550.0, 16.3)]));
    assert_eq!(ranked[0].label, "QPSK", "{ranked:?}");
    assert_eq!(params.n_ary, Some(4));
    assert_psk_confirmed(&f, &psk8(vec![line(2150.0, 17.7)]), "one line");
    assert_eq!(top(&f, &psk8(vec![line(2150.0, 17.7)])).label, "PSK-8");
    assert_psk_confirmed(
        &f,
        &psk8(vec![line(2150.0, 13.5), line(1550.0, 13.0)]),
        "noise peaks",
    );
    assert_psk_confirmed(
        &f,
        &psk8(vec![line(2120.0, 17.7), line(1580.0, 16.3)]),
        "off the comb",
    );
    // One smeared line found twice (two candidates on the same comb position) counts once.
    assert_psk_confirmed(
        &f,
        &psk8(vec![line(2150.0, 17.7), line(2153.0, 16.3)]),
        "one comb position",
    );
}

/// K-4: a weak X⁴ line whose equalized symbols keep rings that are not the same in every
/// window (`QamEvidence::is_ambiguous`: a QAM or a QPSK through slow fading) leaves PSK or QAM
/// open: the QPSK is a guess.
#[test]
fn ambiguous_qam_evidence_withholds_the_psk_confirmation() {
    let f = feats();
    let mut t = qpsk_with(Vec::new());
    assert_psk_confirmed(&f, &t, "no QAM evidence");
    t.harmonics.as_mut().unwrap().qam_unsettled = Some(crate::involution::QamEvidence {
        carrier: 1850.0,
        br: 1200.0,
        symbols: 4000,
        k4: 1.64,
        llr: 0.003,
        k4_low: 1.33,
        k4_spread: 0.3,
    });
    assert_psk_guess(&f, &t, "PSK or QAM is not settled");
    // Both readings are listed: the QPSK guess first, a QAM guess just under it.
    let (ranked, params) = decide(&f, &t);
    assert_eq!(ranked[0].label, "QPSK", "{ranked:?}");
    let q = ranked
        .iter()
        .find(|r| r.class == SignalClass::Qam)
        .unwrap_or_else(|| panic!("no QAM alternative: {ranked:?}"));
    assert!(q.support < ranked[0].support, "{ranked:?}");
    assert!(q.confidence <= GUESS_CAP, "{ranked:?}");
    assert_eq!(params.n_ary, Some(4));
    // Applied as QAM: no order.
    assert_eq!(parameters(SignalClass::Qam, "QAM", &f, &t).n_ary, None);
}

/// K-1: a first line at a non-standard order (PSK-3 / PSK-6 / PSK-16) of medium confidence is
/// a guess, a PSK-16 reads as PSK-8 (with n-Ary 8); a high-confidence line keeps its order.
#[test]
fn non_standard_orders_need_a_high_confidence_line() {
    let f = feats();
    let order = |n: u32, conf: &'static str| {
        let mut t = qpsk_with(Vec::new());
        let x = t.harmonics.as_mut().unwrap();
        x.n_ary = Some(n);
        x.order = Some(n);
        x.confidence = Some(conf);
        t
    };
    for n in [3u32, 6, 16] {
        assert_psk_guess(&f, &order(n, "medium"), "a non-standard order");
        let r = top(&f, &order(n, "high"));
        assert_eq!(r.label, format!("PSK-{n}"), "{r:?}");
        assert!(r.confidence > GUESS_CAP, "{r:?}");
    }
    let (ranked, params) = decide(&f, &order(16, "medium"));
    assert_eq!(ranked[0].label, "PSK-8", "{ranked:?}");
    assert!(
        ranked[0]
            .evidence
            .iter()
            .any(|e| e.contains("read as the standard PSK-8")),
        "{ranked:?}"
    );
    assert_eq!(params.n_ary, Some(8));
    let r = top(&f, &order(3, "medium"));
    assert_eq!(r.label, "PSK-3", "{r:?}");
    for n in [2u32, 4, 8] {
        assert_psk_confirmed(&f, &order(n, "medium"), "standard order");
    }
}

/// K-1: a pseudo-OFDM comb with a constant envelope is an MFSK alphabet only up to
/// MFSK_COMB_MAX_TONES tones and when AOF's own tones are not a few far wider apart (an idle
/// RTTY's line spectrum at its character rate).
#[test]
fn keying_comb_is_no_mfsk_alphabet() {
    let f = feats();
    let comb = |tones: usize, spacing: f64| PseudoSummary {
        spacing_hz: spacing,
        br: Some(spacing),
        tones,
        tones_hz: (1000.0, 1000.0 + spacing * (tones - 1) as f64),
        contrast_db: 30.0,
        plausible: true,
        seconds: 10.0,
    };
    let mfsk = |t: &Tools| {
        decide(&f, t)
            .0
            .into_iter()
            .find(|r| r.class == SignalClass::Mfsk)
    };
    let t = Tools {
        adp: Some(adp(Some(31.25), 1.0)),
        pseudo: Some(comb(16, 31.25)),
        ..Tools::default()
    };
    assert_eq!(mfsk(&t).map(|r| r.label), Some("MFSK-16".to_string()));
    let long = Tools {
        adp: Some(adp(Some(6.667), 1.0)),
        pseudo: Some(comb(MFSK_COMB_MAX_TONES + 1, 6.667)),
        ..Tools::default()
    };
    assert!(mfsk(&long).is_none(), "{:?}", decide(&f, &long).0);
    // AOF resolved two tones 450 Hz apart; the comb's 40 lines are 6.67 Hz apart.
    let mut two = aof(&[1275.0, 1725.0]);
    two.spacing = Some(450.0);
    let rtty = Tools {
        adp: Some(adp(Some(6.667), 1.0)),
        aof: Some(two),
        pseudo: Some(comb(40, 6.667)),
        ..Tools::default()
    };
    let ranked = decide(&f, &rtty).0;
    assert!(
        ranked.iter().all(|r| !r.label.starts_with("MFSK-40")),
        "{ranked:?}"
    );
    // An idle LTRS at 75 Bd: AOF on its mark tone, a comb of exactly 64 lines at the
    // character rate (10 Hz).
    let ltrs = Tools {
        adp: Some(adp(Some(10.0), 1.0)),
        aof: Some(aof(&[1712.5])),
        pseudo: Some(comb(MFSK_COMB_MAX_TONES, 10.0)),
        ..Tools::default()
    };
    assert!(mfsk(&ltrs).is_none(), "{:?}", decide(&f, &ltrs).0);
    // A PSK reading at the comb's spacing is a periodic keying's rate, not a symbol clock.
    let mut psk = qpsk_with(Vec::new());
    let br = psk.harmonics.as_ref().unwrap().br.unwrap();
    assert_psk_confirmed(&f, &psk, "no comb");
    psk.pseudo = Some(comb(MFSK_COMB_MAX_TONES + 1, br));
    assert_psk_guess(&f, &psk, "the line spectrum of a periodic keying");
    psk.pseudo = Some(comb(MFSK_COMB_MAX_TONES + 1, 1.5 * br));
    assert_psk_confirmed(&f, &psk, "a comb at another spacing");
}

/// K-4: X^N's Br taken from ADP with X^N's own clock pair at twice it, stronger than the ±Br
/// sidelines, at few samples per symbol of the double rate: a subharmonic lock, no
/// confirmation. At many samples per symbol, or with the ±Br sidelines stronger, nothing.
#[test]
fn clock_pair_at_twice_the_br_withholds_the_confirmation() {
    let bpsk = |sr: f64, sides: (f64, f64)| {
        let mut f = feats();
        f.sample_rate = sr;
        let mut t = qpsk_with(Vec::new());
        let x = t.harmonics.as_mut().unwrap();
        x.n_ary = Some(2);
        x.order = Some(2);
        x.carrier = Some(1800.0);
        x.br = Some(1200.0);
        x.sides_db = Some(sides);
        x.clock_pair = Some(crate::classify::SidePair {
            spacing: 2400.0,
            lower_db: 31.7,
            upper_db: 32.5,
            line_db: 51.8,
        });
        (f, t)
    };
    let (f, t) = bpsk(12000.0, (28.2, 31.5));
    assert_psk_guess(&f, &t, "twice its Br");
    let (f, t) = bpsk(48000.0, (28.2, 31.5));
    assert_psk_confirmed(&f, &t, "many samples per symbol");
    let (f, t) = bpsk(12000.0, (33.0, 34.0));
    assert_psk_confirmed(&f, &t, "the ±Br sidelines stronger");
}

/// K-1: the chosen X^N line itself weak (under WEAK_LINE_DB) and not clear withholds the
/// confirmation; clear or stronger it does not.
#[test]
fn weak_unclear_chosen_line_is_no_confirmation() {
    let f = feats();
    let chosen = |db: f64, clear: bool| {
        qpsk_with(vec![crate::classify::XnLine {
            n: 4,
            carrier: 1850.0,
            prominence_db: db,
            clear,
        }])
    };
    assert_psk_guess(&f, &chosen(8.3, false), "not clear: a noise peak");
    assert_psk_confirmed(&f, &chosen(8.3, true), "clear");
    assert_psk_confirmed(&f, &chosen(14.0, false), "strong");
}

/// K-1: three symmetric AOF tones closer than 0.4·Br without any X^N line are a hump and its
/// shoulders when the envelope is not constant (a QPSK under fast flat fading read a confirmed
/// MFSK-3); with a constant envelope they stay an MFSK reading.
#[test]
fn shoulders_without_an_xn_line_need_a_constant_envelope_for_mfsk() {
    let mut f = feats();
    let mut a = aof(&[1470.0, 1800.0, 2130.0]);
    a.spacing = Some(330.0);
    let t = Tools {
        adp: Some(adp(Some(1200.0), 1.0)),
        aof: Some(a),
        harmonics: Some(xn(None, false)),
        ..Tools::default()
    };
    f.kurtosis_corrected = 1.2;
    let m = decide(&f, &t)
        .0
        .into_iter()
        .find(|r| r.class == SignalClass::Mfsk);
    assert!(
        m.as_ref().is_none_or(|m| m.confidence <= GUESS_CAP
            && m.evidence
                .iter()
                .any(|e| e.contains("a centre and two shoulders"))),
        "{m:?}"
    );
    f.kurtosis_corrected = 1.0;
    let m = decide(&f, &t)
        .0
        .into_iter()
        .find(|r| r.class == SignalClass::Mfsk);
    assert!(m.is_some_and(|m| {
        !m.evidence
            .iter()
            .any(|e| e.contains("a centre and two shoulders"))
    }),);
}

/// Symbols of the line check ([`line_symbols_at`]) with the moments `r2 / r4 / r8`, clear or
/// not, with rings or not.
fn line_check(
    r: [f64; 3],
    order: Option<u32>,
    clear: bool,
    qam_like: bool,
) -> crate::classify::symbol_order::SymbolOrder {
    use crate::classify::symbol_order::Moment;
    let mut s = measured(order.unwrap_or(4), clear, false);
    s.reading.frame_symbols = None;
    s.reading.periodic_positions = 0;
    s.reading.moments = [2u32, 4, 8]
        .iter()
        .zip(r)
        .map(|(&m, r)| Moment { m, r })
        .collect();
    s.reading.order = order;
    s.reading.qam_like = qam_like;
    s.reading.radial_kurtosis = if qam_like { 2.3 } else { 3.0 };
    s.br = 1200.0;
    s.carrier = 1800.0;
    s.final_carrier_hz = 1800.4;
    s
}

/// An X^N line of order `n` (medium, share `share`) at 1800 Hz with ADP's clock at 1200 Bd and
/// the symbols `so` of the line check.
fn checked_line(
    n: u32,
    share: f64,
    so: Option<crate::classify::symbol_order::SymbolOrder>,
) -> Tools {
    Tools {
        adp: Some(adp(Some(1200.0), 1.0)),
        harmonics: Some(XnSummary {
            confidence: Some("medium"),
            line_share: Some(share),
            ..xn(Some(n), false)
        }),
        line_order: so,
        ..Tools::default()
    }
}

/// K-4 / H-4: the line's order checked on its symbols. Which lines are checked: X⁸, a weak or
/// not-high X⁴ line; not a strong X⁴ line, a QAM hint, an MSK pair or BPSK.
#[test]
fn line_order_checked_on_the_symbols_which_lines() {
    let f = feats();
    let at = |t: &Tools| line_symbols_at(&f, t.harmonics.as_ref().unwrap(), t);
    assert_eq!(at(&checked_line(8, 0.05, None)), Some((1200.0, 1800.0)));
    assert_eq!(at(&checked_line(4, 0.01, None)), Some((1200.0, 1800.0)));
    // A medium X⁴ line with a full share is checked, a high one not.
    assert!(at(&checked_line(4, 0.3, None)).is_some());
    let mut high = checked_line(4, 0.3, None);
    high.harmonics.as_mut().unwrap().confidence = Some("high");
    assert_eq!(at(&high), None);
    // A weak high line is checked.
    high.harmonics.as_mut().unwrap().line_share = Some(0.05);
    assert!(at(&high).is_some());
    assert_eq!(at(&checked_line(2, 0.01, None)), None);
    let mut qam = checked_line(4, 0.01, None);
    qam.harmonics.as_mut().unwrap().qam_hint = true;
    assert_eq!(at(&qam), None);
    let mut msk = checked_line(4, 0.01, None);
    msk.harmonics.as_mut().unwrap().msk_like = Some((1800.0, 1200.0, 1500.0, 2100.0));
    assert_eq!(at(&msk), None);
    // No Br (no X^N Br, ADP weak): nothing to demodulate at.
    let mut nobr = checked_line(8, 0.05, None);
    nobr.harmonics.as_mut().unwrap().br = None;
    nobr.adp = Some(adp(Some(1200.0), 0.3));
    assert_eq!(at(&nobr), None);
}

/// K-4 / H-4: an X⁴ line whose symbols have the 8-fold symmetry and not the 4-fold one (a rect
/// PSK-8 at 4 samples per symbol: r₄ 0.05, r₈ 0.66) is a PSK-8 — confirmed with a constant
/// modulus, a guess without; never a confirmed QPSK.
#[test]
fn x4_line_with_8_fold_symbols_is_psk8() {
    let f = feats();
    let t = checked_line(
        4,
        0.009,
        Some(line_check([0.05, 0.05, 0.66], Some(8), false, true)),
    );
    let (ranked, p) = decide(&f, &t);
    assert_eq!(ranked[0].label, "PSK-8", "{ranked:?}");
    assert!(ranked[0].confidence <= GUESS_CAP + 1e-9, "{ranked:?}");
    assert!(!ranked.iter().any(|r| r.label == "QPSK"), "{ranked:?}");
    assert_eq!(p.n_ary, Some(8));
    let t = checked_line(
        4,
        0.009,
        Some(line_check([0.05, 0.05, 0.66], Some(8), true, false)),
    );
    let (ranked, p) = decide(&f, &t);
    assert_eq!(ranked[0].label, "PSK-8", "{ranked:?}");
    assert!(ranked[0].confidence > GUESS_CAP, "{ranked:?}");
    assert_eq!(p.n_ary, Some(8));
    // A QPSK's symbols (r₄ ≥ r₈): QPSK, confirmed by its clear order.
    let t = checked_line(
        4,
        0.05,
        Some(line_check([0.05, 0.9, 0.8], Some(4), true, false)),
    );
    let (ranked, p) = decide(&f, &t);
    assert_eq!(ranked[0].label, "QPSK", "{ranked:?}");
    assert!(ranked[0].confidence > GUESS_CAP, "{ranked:?}");
    assert_eq!(p.n_ary, Some(4));
    // The π/4 line pair is left alone (π/4-DQPSK symbols alternate between two QPSK grids).
    let mut pi4 = checked_line(
        4,
        0.009,
        Some(line_check([0.05, 0.05, 0.66], Some(8), true, false)),
    );
    if let Some(x) = pi4.harmonics.as_mut() {
        x.carrier = Some(1950.0);
        x.centre = Some(1800.0);
        x.line_db = Some(20.0);
        x.sides_db = Some((18.0, 8.0));
    }
    let (ranked, _) = decide(&f, &pi4);
    assert!(!ranked.iter().any(|r| r.label == "PSK-8"), "{ranked:?}");
}

/// K-4 / H-4: an X⁸ (or weak X⁴) line whose symbols have no symmetry of its order and a
/// modulus with rings (QAM-32 with an X⁸ line: r₈ 0.10) confirms no PSK and lists QAM, a
/// guess without n-Ary; a clear order of the line's own on its symbols confirms a medium or
/// low line, also against an AOF rival.
#[test]
fn line_without_its_symmetry_on_the_symbols_is_no_confirmed_psk() {
    let mut f = feats();
    f.kurtosis_corrected = 1.45;
    for (n, r) in [(8u32, [0.06, 0.13, 0.10]), (4, [0.04, 0.14, 0.08])] {
        let t = checked_line(n, 0.004, Some(line_check(r, None, false, true)));
        let (ranked, _) = decide(&f, &t);
        assert_eq!(ranked[0].class, SignalClass::Psk, "{ranked:?}");
        assert!(ranked[0].confidence <= GUESS_CAP + 1e-9, "{ranked:?}");
        let q = ranked
            .iter()
            .find(|r| r.class == SignalClass::Qam)
            .expect("a QAM alternative");
        assert!(q.confidence <= ranked[0].confidence, "{ranked:?}");
        assert!(
            ranked[0]
                .evidence
                .iter()
                .any(|e| e.contains(&format!("no {n}-fold symmetry"))),
            "{ranked:?}"
        );
        // Without rings (a constant modulus the demodulator could not follow): nothing said.
        let t = checked_line(n, 0.004, Some(line_check(r, None, false, false)));
        let (ranked, _) = decide(&f, &t);
        assert!(
            !ranked.iter().any(|r| r.class == SignalClass::Qam),
            "{ranked:?}"
        );
    }
    // A medium X⁸ line on X^N's band centre, clear PSK-8 symbols: confirmed as a strong line.
    let mut t = checked_line(
        8,
        0.05,
        Some(line_check([0.05, 0.05, 0.85], Some(8), true, false)),
    );
    t.harmonics.as_mut().unwrap().centre = Some(1810.0);
    let r = top(&f, &t);
    assert_eq!(r.label, "PSK-8", "{r:?}");
    assert!(r.confidence > GUESS_CAP, "{r:?}");
    assert!(r.support >= 0.85 - 1e-9, "{r:?}");
    // The order found only after the demodulator's AFC moved the carrier 0.14·Br (a rect QPSK
    // through an echo, X^N's line off the carrier): no confirmation, no boost.
    let mut moved = t.clone();
    if let Some(so) = moved.line_order.as_mut() {
        so.final_carrier_hz = 1966.7;
    }
    let r = top(&f, &moved);
    assert!(r.confidence <= GUESS_CAP + 1e-9, "{r:?}");
    assert!(
        r.evidence
            .iter()
            .any(|e| e.contains("AFC moved the carrier")),
        "{r:?}"
    );
    let mut moved8 = checked_line(
        4,
        0.009,
        Some(line_check([0.05, 0.05, 0.66], Some(8), true, false)),
    );
    if let Some(so) = moved8.line_order.as_mut() {
        so.final_carrier_hz = 2166.7;
    }
    let (ranked, _) = decide(&f, &moved8);
    assert!(!ranked.iter().any(|r| r.label == "PSK-8"), "{ranked:?}");
    assert!(ranked[0].confidence <= GUESS_CAP + 1e-9, "{ranked:?}");
    // Without the check the low line stays a guess.
    t.harmonics.as_mut().unwrap().confidence = Some("low");
    t.line_order = None;
    let r = top(&f, &t);
    assert!(r.confidence <= GUESS_CAP + 1e-9, "{r:?}");
}

/// K-4 / H-4: the clear order on the symbols raises the line to a strong one's support only
/// when the line and its Br are trustworthy (`line_boost_ok`): not from a low line (a rect
/// OQPSK at 1800 Bd whose low X⁴ line came with ADP's weak 2760 Bd: QPSK 0.73), not from a
/// line off X^N's band centre by more than 0.03·Br (a PSK-8 through two-path fading whose X⁸
/// line X^N took one comb tooth, −0.125·Br, off its carrier: PSK-8 0.85 at the wrong
/// carrier), not with a strong X² pair symmetric about the carrier off the `k·Br/4` grid (the
/// X² structure of an OQPSK whose Br X^N did not get). The reading stays a note; a low line
/// stays a guess.
#[test]
fn clear_line_symbols_raise_only_a_trusted_line() {
    let f = feats();
    let base = || {
        let mut t = checked_line(
            8,
            0.05,
            Some(line_check([0.05, 0.05, 0.85], Some(8), true, false)),
        );
        t.harmonics.as_mut().unwrap().centre = Some(1805.0);
        t
    };
    let support = |t: &Tools| {
        let r = top(&f, t);
        assert_eq!(r.label, "PSK-8", "{r:?}");
        r
    };
    assert!(support(&base()).support >= 0.85 - 1e-9);
    // A low line: no raise, a guess.
    let mut low = base();
    low.harmonics.as_mut().unwrap().confidence = Some("low");
    let r = support(&low);
    assert!(
        r.support < 0.85 - 1e-9 && r.confidence <= GUESS_CAP + 1e-9,
        "{r:?}"
    );
    assert!(
        r.evidence.iter().any(|e| e.contains("clearly PSK-8")),
        "{r:?}"
    );
    // The line 0.046·Br from X^N's centre, or no centre: no raise (medium line: 0.65).
    for centre in [Some(1800.0 + 0.046 * 1200.0), None] {
        let mut off = base();
        off.harmonics.as_mut().unwrap().centre = centre;
        let r = support(&off);
        assert!(r.support < 0.85 - 1e-9, "{centre:?}: {r:?}");
    }
    // A strong X² pair at ±0.326·Br (OQPSK's pair at ±Br/2 of its true Br): no raise. At
    // ±0.5·Br an OQPSK's pair at its own Br (no raise) unless a rect pulse is established
    // (its clock lines); at ±0.75·Br the Br explains it.
    let x2 = |off_br: f64| {
        let mut t = base();
        t.harmonics.as_mut().unwrap().order_lines = vec![
            crate::classify::XnLine {
                n: 2,
                carrier: 1800.0 - off_br * 1200.0,
                prominence_db: 34.8,
                clear: true,
            },
            crate::classify::XnLine {
                n: 2,
                carrier: 1800.0 + off_br * 1200.0,
                prominence_db: 34.5,
                clear: true,
            },
        ];
        t
    };
    assert!(support(&x2(0.326)).support < 0.85 - 1e-9);
    assert!(support(&x2(0.5)).support < 0.85 - 1e-9);
    let mut rect = x2(0.5);
    rect.harmonics.as_mut().unwrap().pair_sinc_nulls = true;
    assert!(support(&rect).support >= 0.85 - 1e-9);
    assert!(support(&x2(0.75)).support >= 0.85 - 1e-9);
}

/// K-1 / K-4: an X⁸ line whose X⁴ lines read as a notched QPSK, but whose symbols have the
/// clear 8-fold symmetry without the 4-fold one (real PSK-8 records: r 0.08 / 0.04 / 0.98)
/// stays a PSK-8 — a guess, the X⁴ lines and the symbols disagreeing — never a QPSK. A clear
/// order on the symbols other than the line's is not dropped: the order is not settled.
#[test]
fn clear_symbol_order_is_not_dropped() {
    let f = feats();
    let notched = |so| {
        let mut t = checked_line(8, 0.05, Some(so));
        let x = t.harmonics.as_mut().unwrap();
        x.centre = Some(1800.0);
        x.order_lines = vec![crate::classify::XnLine {
            n: 4,
            carrier: 1800.0,
            prominence_db: 25.0,
            clear: true,
        }];
        t
    };
    // Without the check: the notched-QPSK reading.
    let mut t = notched(line_check([0.08, 0.04, 0.98], Some(8), true, false));
    t.line_order = None;
    assert_eq!(top(&f, &t).label, "QPSK");
    let t = notched(line_check([0.08, 0.04, 0.98], Some(8), true, false));
    let (ranked, p) = decide(&f, &t);
    assert_eq!(ranked[0].label, "PSK-8", "{ranked:?}");
    assert!(ranked[0].confidence <= GUESS_CAP + 1e-9, "{ranked:?}");
    assert!(!ranked.iter().any(|r| r.label == "QPSK"), "{ranked:?}");
    assert_eq!(p.n_ary, Some(8));
    // The line 0.13·Br off X^N's band centre: a QPSK demodulated Br/8 off its carrier has the
    // 8-fold symmetry too — the notched-QPSK reading stands.
    let mut off = notched(line_check([0.06, 0.03, 0.64], Some(8), true, false));
    off.harmonics.as_mut().unwrap().centre = Some(1800.0 - 0.13 * 1200.0);
    let r = top(&f, &off);
    assert_eq!(r.label, "QPSK", "{r:?}");
    // Clear QPSK symbols on the notched reading: QPSK, the line note settles it.
    let t = notched(line_check([0.05, 0.9, 0.8], Some(4), true, false));
    let r = top(&f, &t);
    assert_eq!(r.label, "QPSK", "{r:?}");
    assert!(
        r.evidence.iter().any(|e| e.contains("clearly QPSK")),
        "{r:?}"
    );
    // Clear QPSK symbols on an X⁸ line without X⁴ lines: no confirmed PSK-8.
    let mut t = checked_line(
        8,
        0.05,
        Some(line_check([0.05, 0.9, 0.8], Some(4), true, false)),
    );
    t.harmonics.as_mut().unwrap().centre = Some(1800.0);
    let r = top(&f, &t);
    assert!(r.confidence <= GUESS_CAP + 1e-9, "{r:?}");
    assert!(
        r.evidence
            .iter()
            .any(|e| e.contains("clearly QPSK, not the PSK-8")),
        "{r:?}"
    );
}

/// K-4: where the 8-fold symmetry changes the order (an X⁴ line, an X⁸ line read as a notched
/// QPSK), a modulus that is not constant (a star 8-QAM / 8-APSK, or a PSK-8 through the
/// channel) makes it a PSK-8 guess with QAM listed next to it. On a plain X⁸ line it is the
/// line's own order and says nothing more (a rect PSK-8 at 20 samples per symbol: r₈ 0.96
/// with rings): the line's reading stands.
#[test]
fn eight_fold_symbols_with_rings_list_qam() {
    let f = feats();
    let rings = || line_check([0.05, 0.05, 0.66], None, false, true);
    let mut notched = checked_line(8, 0.009, Some(rings()));
    notched.harmonics.as_mut().unwrap().centre = Some(1800.0);
    notched.harmonics.as_mut().unwrap().order_lines = vec![crate::classify::XnLine {
        n: 4,
        carrier: 1800.0,
        prominence_db: 25.0,
        clear: true,
    }];
    for (what, t) in [
        ("X⁴", checked_line(4, 0.009, Some(rings()))),
        ("notched", notched),
    ] {
        let (ranked, _) = decide(&f, &t);
        assert_eq!(ranked[0].label, "PSK-8", "{what}: {ranked:?}");
        assert!(ranked[0].confidence <= GUESS_CAP + 1e-9, "{ranked:?}");
        let q = ranked
            .iter()
            .find(|r| r.class == SignalClass::Qam)
            .unwrap_or_else(|| panic!("{what}: a QAM alternative: {ranked:?}"));
        assert!(q.evidence.iter().any(|e| e.contains("8-APSK")), "{q:?}");
    }
    let mut plain = checked_line(8, 0.009, Some(rings()));
    plain.harmonics.as_mut().unwrap().centre = Some(1800.0);
    let (ranked, _) = decide(&f, &plain);
    assert_eq!(ranked[0].label, "PSK-8", "{ranked:?}");
    assert!(ranked[0].confidence > GUESS_CAP, "{ranked:?}");
    assert!(
        !ranked.iter().any(|r| r.class == SignalClass::Qam),
        "{ranked:?}"
    );
}

/// K-1 / K-4: a track that repeats with an image line's period but whose transitions lie on a
/// grid (an ITA-2 idling on RY at 75 Bd: runs of whole half bits) is no analog FM; the FSK
/// reading names the keyed runs. Below [`RUN_GRID_KEYED`] the FM reading stays.
#[test]
fn keyed_runs_are_no_analog_fm() {
    let f = feats();
    let ry = |coherence: f64| Tools {
        adp: Some(adp(Some(520.0), 0.4)),
        aof: Some(AofSummary {
            counts: vec![7992, 9249],
            good_fraction: 1.0,
            track_period: Some(super::super::TrackPeriod {
                period_s: 0.2,
                corr: 0.999,
                half_corr: -0.28,
            }),
            run_grid: Some(super::super::RunGrid {
                step_s: 1.0 / 150.0,
                coherence,
                intervals: 598,
            }),
            ..aof(&[1415.0, 1585.0])
        }),
        ..Tools::default()
    };
    let (ranked, _) = decide(&f, &ry(0.97));
    assert!(
        ranked.iter().all(|r| r.label != "Analog FM (fax-like)"),
        "{ranked:?}"
    );
    assert_eq!(ranked[0].class, SignalClass::Fsk2, "{ranked:?}");
    assert!(
        ranked[0]
            .evidence
            .iter()
            .any(|e| e.contains("periodic keying")),
        "{ranked:?}"
    );
    let (ranked, _) = decide(&f, &ry(0.4));
    assert_eq!(ranked[0].label, "Analog FM (fax-like)", "{ranked:?}");
}

/// A-3 / K-1: an MFSK's tones from X^N's regular comb of lines on AOF's tones (C4FM at 48 kHz
/// through fading: AOF 4361 / 5458 / 6515 / 7654 Hz, X⁴ lines 1200 Hz apart): the parameters
/// carry the exact lines and step; a comb off AOF's tones, irregular or too weak changes
/// nothing.
#[test]
fn mfsk_tones_snap_to_an_xn_comb_on_them() {
    let f = feats();
    let line = |n: u32, carrier: f64, db: f64| crate::classify::XnLine {
        n,
        carrier,
        prominence_db: db,
        clear: false,
    };
    let comb = |lines: Vec<crate::classify::XnLine>| Tools {
        adp: Some(adp(Some(4800.0), 1.0)),
        aof: Some(AofSummary {
            spacing: Some(1092.9),
            ..aof(&[4361.1, 5458.1, 6515.2, 7653.6])
        }),
        harmonics: Some(XnSummary {
            n_ary: None,
            order: None,
            carrier: None,
            confidence: None,
            br: None,
            order_lines: lines,
            ..xn(None, false)
        }),
        ..Tools::default()
    };
    let x4 = |db: f64| {
        [7800.03, 4200.04, 6600.03, 5400.04, 3000.04]
            .iter()
            .map(|&c| line(4, c, db))
            .collect::<Vec<_>>()
    };
    let t = comb(x4(21.0));
    let (ranked, p) = decide(&f, &t);
    assert_eq!(ranked[0].label, "MFSK-4", "{ranked:?}");
    assert!((p.spacing_hz.unwrap() - 1200.0).abs() < 0.1, "{p:?}");
    assert!(
        (p.tones[0] - 4200.04).abs() < 1e-6 && (p.tones[3] - 7800.03).abs() < 1e-6,
        "{p:?}"
    );
    assert!((p.shift_hz.unwrap() - 3600.0).abs() < 0.1, "{p:?}");
    assert!(
        ranked[0]
            .evidence
            .iter()
            .any(|e| e.contains("regular comb of lines")),
        "{ranked:?}"
    );
    // Too weak, irregular, or off AOF's tones: AOF's own tones.
    let irregular = vec![
        line(4, 4200.0, 21.0),
        line(4, 5400.0, 21.0),
        line(4, 6450.0, 21.0),
        line(4, 7800.0, 21.0),
    ];
    let off = vec![
        line(2, 3800.0, 21.0),
        line(2, 4900.0, 21.0),
        line(2, 6000.0, 21.0),
        line(2, 7100.0, 21.0),
    ];
    for lines in [x4(10.0), irregular, off] {
        let (_, p) = decide(&f, &comb(lines.clone()));
        assert_eq!(p.tones, vec![4361.1, 5458.1, 6515.2, 7653.6], "{lines:?}");
        assert_eq!(p.spacing_hz, Some(1092.9), "{lines:?}");
    }
}

/// K-4: ADP's clock that does not fit the keyed runs is no Br of an FSK (Apply would write
/// it): off the run grid's half steps (an RY at 75 Bd: ADP at 35.0 Bd against a grid of
/// 1/150 s), or — a weak clock — with a quarter of the tone runs under half its symbol (AOF's
/// blocks too long for the grid). A clock whose symbol is a whole number of grid steps (75 /
/// 150 Bd on 1/150 s, 50 Bd on a third of its bit) stays.
#[test]
fn clock_off_the_keyed_runs_is_no_fsk_br() {
    let f = feats();
    let fsk = |br: f64, conf: f64, grid: Option<f64>, p25: Option<f64>| Tools {
        adp: Some(adp(Some(br), conf)),
        aof: Some(AofSummary {
            counts: vec![9000, 9000],
            good_fraction: 1.0,
            run_p25_s: p25,
            run_grid: grid.map(|g| super::super::RunGrid {
                step_s: g,
                coherence: 0.98,
                intervals: 598,
            }),
            ..aof(&[1075.0, 1925.0])
        }),
        ..Tools::default()
    };
    for (what, t) in [
        ("grid", fsk(35.0, 0.5, Some(1.0 / 150.0), Some(0.0145))),
        ("runs", fsk(35.0, 0.5, None, Some(0.0119))),
    ] {
        let (ranked, p) = decide(&f, &t);
        assert_eq!(ranked[0].class, SignalClass::Fsk2, "{what}: {ranked:?}");
        assert!(
            ranked[0].confidence <= GUESS_CAP + 1e-9,
            "{what}: {ranked:?}"
        );
        assert_eq!(p.br, None, "{what}: {p:?}");
        assert!(
            ranked[0]
                .evidence
                .iter()
                .any(|e| e.contains("keying's repetition")),
            "{what}: {ranked:?}"
        );
    }
    for t in [
        fsk(75.0, 0.9, Some(1.0 / 150.0), Some(0.0145)),
        fsk(150.0, 0.9, Some(1.0 / 150.0), Some(0.0145)),
        fsk(75.0, 0.5, None, Some(0.0145)),
        // AOF's hop quantises the runs to a third of a bit (50 Bd at 24 kHz: 6.67 ms).
        fsk(50.0, 0.63, Some(1.0 / 150.0), Some(0.02)),
    ] {
        let (ranked, p) = decide(&f, &t);
        assert!(
            !ranked[0]
                .evidence
                .iter()
                .any(|e| e.contains("keying's repetition")),
            "{ranked:?}"
        );
        assert!(p.br.is_some(), "{p:?}");
    }
}

/// K-4: a strong X² pair symmetric about the carrier off the k·Br/4 grid (a rect OQPSK at
/// 1200 Bd whose pair is at ±600 Hz, with ADP's Br 1800: 0.333·Br) leaves the Br unsettled —
/// no confirmed QPSK at that Br. On the grid (±0.5·Br), or on z²'s clock lines (a carrier at
/// sr/4), it does not.
#[test]
fn x2_pair_off_the_br_grid_unsettles_the_br() {
    let f = feats();
    let t = |off_br: f64| {
        let mut t = checked_line(4, 0.26, None);
        let x = t.harmonics.as_mut().unwrap();
        x.order_lines = vec![
            crate::classify::XnLine {
                n: 2,
                carrier: 1800.0 - off_br * 1200.0,
                prominence_db: 32.7,
                clear: true,
            },
            crate::classify::XnLine {
                n: 2,
                carrier: 1800.0 + off_br * 1200.0,
                prominence_db: 32.5,
                clear: true,
            },
        ];
        t
    };
    let r = top(&f, &t(0.333));
    assert!(r.confidence <= GUESS_CAP + 1e-9, "{r:?}");
    assert!(
        r.evidence.iter().any(|e| e.contains("off the k·Br/4 grid")),
        "{r:?}"
    );
    let r = top(&f, &t(0.5));
    assert!(r.confidence > GUESS_CAP, "{r:?}");
    // A rect QPSK at the right Br with its carrier at sr/4 (8000 Hz, 1200 Bd, 2000 Hz): the
    // pair at ±0.667·Br lies on z²'s clock lines 2·Br and sr − 2·Br — no OQPSK, confirmed.
    let mut clock = t(0.667);
    let x = clock.harmonics.as_mut().unwrap();
    x.carrier = Some(2000.0);
    x.centre = Some(2000.0);
    x.order_lines[0].carrier = 1200.0;
    x.order_lines[0].prominence_db = 31.3;
    x.order_lines[1].carrier = 2800.0;
    x.order_lines[1].prominence_db = 25.8;
    let r = top(&f, &clock);
    assert!(r.confidence > GUESS_CAP, "{r:?}");
    assert!(
        !r.evidence.iter().any(|e| e.contains("off the k·Br/4 grid")),
        "{r:?}"
    );
}
