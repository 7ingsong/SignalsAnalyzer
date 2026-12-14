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
        msk_like: msk.then_some((1800.0, 1200.0, 3000.0, 4200.0)),
        fsk_like: None,
        tone_only: false,
        br: Some(1200.0),
        centre: None,
        centre_clock: false,
        line_db: None,
        sides_db: None,
        hump_carrier: None,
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
    confident(&multipath, &t(off, (25.0, 25.0)), "multipath");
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
    // The sideline away from the centre is the strong one: no π/4 pair; the offset alone
    // demotes nothing (a QPSK whose centre estimate multipath moved).
    let t = Tools {
        adp: Some(adp(Some(2400.0), 1.0)),
        harmonics: Some(line_at(4, 3300.0, "medium", (15.0, 25.0))),
        ..Tools::default()
    };
    let r = top(&f, &t);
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
