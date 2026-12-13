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
/// at most a guess of MSK; a shift of exactly Br/2 is a confirmed MSK, and so is h = 0.56
/// against ADP's frequency-transition (MFSK) clock at 2·Br (filtered MSK, 1200 Bd).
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
    for (br, tones) in [(266.6, [1300.4, 1433.7]), (2400.2, [1476.6, 2147.7])] {
        let t = Tools {
            adp: Some(adp(Some(br), 0.8)),
            aof: Some(aof(&tones)),
            ..Tools::default()
        };
        let r = top(&f, &t);
        assert_eq!(r.class, SignalClass::Msk, "{br}: {r:?}");
        assert!(r.confidence > GUESS_CAP, "{br}: {r:?}");
    }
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
