//! Tester's O-8 tests (Survey → Find CT → ADP) on `sa gen` OFDM after a long non-OFDM lead-in:
//! the slider is put on the first Survey position after the lead-in (in LS of MinBr, as the
//! user would), Find CT from there must give the generator's LU / LG and ADP from the same
//! start its Br (B-5: OFDM Br to 0.001 %). Plus the Survey layout / spectrum edge cases and
//! the invariant "Find CT from start S = Find CT on the fragment cut at S".

use sa_analysis::ofdm::{self, CtParams, OfdmAdpParams};
use sa_analysis::ofdm_survey::{
    DEFAULT_SURVEY_FFT, MAX_SURVEY_SAMPLES, SURVEY_FFT_SIZES, SurveyLayout, survey_spectrum,
};
use sa_core::{Complex32, Samples, Selection, Signal, SignalKind};
use sa_dsp::no_progress;

/// The non-OFDM lead-in before the OFDM.
#[derive(Debug, Clone, Copy)]
enum Lead {
    /// One strong CW tone (removed by Find CT as a stationary carrier over the whole fragment).
    Tone,
    /// Four tones (an MFSK-like preamble, not removed).
    Tones,
    /// White noise.
    Noise,
    /// FSK-2, 100 Bd, shift 500 Hz.
    Fsk,
}

fn lead_in(kind: Lead, sr: f64, n: usize, complex: bool) -> Samples {
    match kind {
        Lead::Tone => {
            if complex {
                sa_gen::complex_tone(sr, n, -0.11 * sr, 0.25)
            } else {
                sa_gen::tone(sr, n, 0.21 * sr, 0.35, 0.0)
            }
        }
        Lead::Tones => {
            let f = [0.09, 0.17, 0.26, 0.34];
            if complex {
                let mut v = vec![Complex32::new(0.0, 0.0); n];
                for (j, &fr) in f.iter().enumerate() {
                    let Samples::Complex(t) =
                        sa_gen::complex_tone(sr, n, (fr - 0.2) * sr, 0.13 + 0.01 * j as f64)
                    else {
                        unreachable!()
                    };
                    for (a, b) in v.iter_mut().zip(t.iter()) {
                        *a += *b;
                    }
                }
                v.into()
            } else {
                let tones: Vec<(f64, f64, f64)> = f
                    .iter()
                    .enumerate()
                    .map(|(j, &fr)| (fr * sr, 0.18, j as f64))
                    .collect();
                sa_gen::multitone(sr, n, &tones)
            }
        }
        Lead::Noise => sa_gen::white_noise(n, 0.25, complex, 77),
        Lead::Fsk => sa_gen::fsk(&sa_gen::FskParams {
            sample_rate: sr,
            carrier: if complex { 0.05 * sr } else { 0.25 * sr },
            shift: 500.0,
            levels: 2,
            baud: 100.0,
            len: n,
            amp: 0.35,
            complex,
            seed: 5,
        }),
    }
}

fn concat(a: Samples, b: Samples) -> Samples {
    match (a, b) {
        (Samples::Real(a), Samples::Real(b)) => a
            .iter()
            .chain(b.iter())
            .copied()
            .collect::<Vec<f32>>()
            .into(),
        (Samples::Complex(a), Samples::Complex(b)) => a
            .iter()
            .chain(b.iter())
            .copied()
            .collect::<Vec<Complex32>>()
            .into(),
        _ => panic!("kinds differ"),
    }
}

struct Case {
    name: &'static str,
    p: sa_gen::OfdmParams,
    lead: Lead,
    lead_secs: f64,
    ofdm_secs: f64,
    snr_db: Option<f64>,
    /// Br tolerance (relative).
    tol: f64,
}

struct Outcome {
    start: usize,
    lu_lg: (usize, usize),
    br_rel: f64,
}

/// Lead-in + OFDM; Survey layout of a search range around the generator's Br; the slider on
/// the first position at or after the lead-in; Find CT and ADP from there.
fn run(c: &Case) -> Outcome {
    let sr = c.p.sample_rate;
    let n_lead = (c.lead_secs * sr) as usize;
    let p = c.p.clone().with_duration(c.ofdm_secs);
    let mut x = concat(lead_in(c.lead, sr, n_lead, p.complex), sa_gen::ofdm(&p));
    if let Some(snr) = c.snr_db {
        x = sa_gen::add_awgn(&x, snr, 9);
    }
    let s = Signal::new(x, sr, c.name);
    let pr = ofdm::prepare(&s, &Selection::default(), &no_progress).unwrap();
    let mut ct = CtParams {
        min_br: 0.6 * p.br(),
        max_br: 1.7 * p.br(),
        ..CtParams::default()
    };
    let lay = SurveyLayout::new(&ct, sr, pr.z.len()).unwrap();
    // The first Current LS whose window starts at or after the end of the lead-in.
    let cur = n_lead.div_ceil(lay.unit);
    ct.start = lay.pos_of(cur);
    assert!(
        ct.start >= n_lead,
        "{}: start {} in the lead-in",
        c.name,
        ct.start
    );
    // The Survey window there is all OFDM.
    let (a, b) = lay.range(ct.start, pr.z.len());
    assert!(
        a >= n_lead && b - a == lay.window,
        "{}: window {a}..{b}",
        c.name
    );
    let r = ofdm::find_ct(&pr.z, pr.sr, &ct, &no_progress).unwrap();
    let cand = *r
        .candidates
        .first()
        .unwrap_or_else(|| panic!("{}: no candidate ({:?})", c.name, r.warnings));
    let mut q = OfdmAdpParams::new(cand.lu, cand.lg);
    q.ls = Some(cand.ls_frac);
    q.start = ct.start;
    q.symbols = ct.symbols;
    q.band = pr.band;
    let adp = ofdm::ofdm_adp(&pr.z, pr.sr, pr.real, &q, &no_progress).unwrap();
    assert!(
        adp.timing >= ct.start as f64,
        "{}: ADP timing {} before the start {}",
        c.name,
        adp.timing,
        ct.start
    );
    let br_rel = (adp.br - p.br()).abs() / p.br();
    eprintln!(
        "{:<28} start {:>7} (lead {:>7}) LU/LG {}/{} (exp {}/{}) Am {:.2} Br {:.6} vs {:.6} rel {:.2e} (unc {:.2e})",
        c.name,
        ct.start,
        n_lead,
        cand.lu,
        cand.lg,
        p.lu,
        p.lg,
        cand.am,
        adp.br,
        p.br(),
        br_rel,
        adp.br_uncertainty
    );
    Outcome {
        start: ct.start,
        lu_lg: (cand.lu, cand.lg),
        br_rel,
    }
}

fn check(c: &Case) {
    let o = run(c);
    assert_eq!(o.lu_lg, (c.p.lu, c.p.lg), "{}: LU/LG", c.name);
    assert!(
        o.br_rel <= c.tol,
        "{}: Br error {:.2e} > {:.0e} (start {})",
        c.name,
        o.br_rel,
        c.tol,
        o.start
    );
}

fn test2_complex() -> sa_gen::OfdmParams {
    let mut p = sa_gen::OfdmParams::test2();
    p.complex = true;
    p.first_bin = -15;
    p
}

/// test2 (real) after 15 s of each lead-in kind, clean: LU 80 / LG 16, Br 66.667 Bd to 1e-5.
/// (A single CW tone lead-in is `bug_single_tone_lead_in_*` below.)
#[test]
fn golden_test2_real_after_each_lead_in() {
    for (lead, name) in [
        (Lead::Tones, "test2 real / 4 tones"),
        (Lead::Noise, "test2 real / noise"),
        (Lead::Fsk, "test2 real / FSK"),
    ] {
        check(&Case {
            name,
            p: sa_gen::OfdmParams::test2(),
            lead,
            lead_secs: 15.0,
            ofdm_secs: 3.0,
            snr_db: None,
            tol: 1e-5,
        });
    }
}

/// test2 as I/Q (channels −15…14 around DC) after each lead-in kind.
#[test]
fn golden_test2_iq_after_each_lead_in() {
    for (lead, name) in [
        (Lead::Tones, "test2 I/Q / 4 tones"),
        (Lead::Noise, "test2 I/Q / noise"),
        (Lead::Fsk, "test2 I/Q / FSK"),
    ] {
        check(&Case {
            name,
            p: test2_complex(),
            lead,
            lead_secs: 15.0,
            ofdm_secs: 3.0,
            snr_db: None,
            tol: 1e-5,
        });
    }
}

/// Other structures (CIS-12-like K = 2/3, MIL-39-like at a fractional SR, DRM-like with pilots
/// and service symbols) after a lead-in, with noise (full-band SNR 15 dB): LU / LG exact, Br
/// to 0.01 % (B-5; measured 1.5e-5 for cis12, the same without the lead-in).
#[test]
fn golden_other_ofdm_after_lead_in_with_noise() {
    let mut mil = sa_gen::OfdmParams::mil39(43.298284 * 162.0);
    mil.complex = true;
    mil.first_bin = -19;
    for c in [
        Case {
            name: "cis12 real / FSK / 15 dB",
            p: sa_gen::OfdmParams::cis12(7200.0),
            lead: Lead::Fsk,
            lead_secs: 8.0,
            ofdm_secs: 2.0,
            snr_db: Some(15.0),
            tol: 1e-4,
        },
        Case {
            name: "mil39 I/Q / noise / 15 dB",
            p: mil,
            lead: Lead::Noise,
            lead_secs: 8.0,
            ofdm_secs: 4.0,
            snr_db: Some(15.0),
            tol: 1e-4,
        },
        Case {
            name: "drm real / 4 tones / 15 dB",
            p: sa_gen::OfdmParams::drm(12000.0),
            lead: Lead::Tones,
            lead_secs: 6.0,
            ofdm_secs: 4.0,
            snr_db: Some(15.0),
            tol: 1e-4,
        },
    ] {
        check(&c);
    }
}

/// test2 real after a 15 s FSK lead-in at full-band SNR 10 dB and 5 dB: Br to 0.01 % (B-5;
/// measured 2.5e-10 at 10 dB, 1.15e-5 at 5 dB — the same on the fragment cut at the start).
#[test]
fn golden_test2_after_fsk_at_low_snr() {
    for (snr, name) in [
        (10.0, "test2 real / FSK / 10 dB"),
        (5.0, "test2 real / FSK / 5 dB"),
    ] {
        check(&Case {
            name,
            p: sa_gen::OfdmParams::test2(),
            lead: Lead::Fsk,
            lead_secs: 15.0,
            ofdm_secs: 3.0,
            snr_db: Some(snr),
            tol: 1e-4,
        });
    }
}

/// Find CT from start S on a fragment without a stationary carrier gives the same candidates
/// as Find CT on the fragment cut at S (the ACF, the windows and the apex all refer to S).
#[test]
fn find_ct_from_start_equals_find_ct_on_the_cut_fragment() {
    let sr = 6400.0;
    let lead = 5 * 6400 + 37;
    let x = concat(
        lead_in(Lead::Noise, sr, lead, false),
        sa_gen::ofdm(&sa_gen::OfdmParams::test2().with_duration(3.0)),
    );
    let s = Signal::new(x, sr, "cut");
    let pr = ofdm::prepare(&s, &Selection::default(), &no_progress).unwrap();
    for start in [lead, lead + 500, lead + 96 * 7 + 13] {
        let p = CtParams {
            start,
            max_br: 120.0,
            min_br: 30.0,
            ..CtParams::default()
        };
        let a = ofdm::find_ct(&pr.z, sr, &p, &no_progress).unwrap();
        let b = ofdm::find_ct(
            &pr.z[start..],
            sr,
            &CtParams { start: 0, ..p },
            &no_progress,
        )
        .unwrap();
        let key = |r: &ofdm::CtResult| -> Vec<(usize, usize, usize)> {
            r.candidates
                .iter()
                .take(3)
                .map(|c| (c.lu, c.lg, c.ls))
                .collect()
        };
        assert_eq!(key(&a), key(&b), "start {start}");
        let (ca, cb) = (a.candidates[0], b.candidates[0]);
        assert_eq!((ca.lu, ca.lg), (80, 16));
        // Am differs in the 3rd decimal (measured 0.9362 vs 0.9348).
        assert!((ca.am - cb.am).abs() < 5e-3, "Am {} vs {}", ca.am, cb.am);
        assert!(
            (ca.apex - cb.apex).abs() < 1e-6,
            "apex {} vs {}",
            ca.apex,
            cb.apex
        );
    }
}

/// "LS in samples": the Survey unit is LS max, and Find CT from the slider finds test2.
#[test]
fn ls_in_samples_mode_layout_and_find_ct() {
    let sr = 6400.0;
    let lead = 10 * 6400;
    let x = concat(
        lead_in(Lead::Tones, sr, lead, false),
        sa_gen::ofdm(&sa_gen::OfdmParams::test2().with_duration(3.0)),
    );
    let s = Signal::new(x, sr, "ls");
    let pr = ofdm::prepare(&s, &Selection::default(), &no_progress).unwrap();
    let mut p = CtParams {
        // Reversed order: the bounds are sorted.
        ls_range: Some((200, 60)),
        ..CtParams::default()
    };
    let lay = SurveyLayout::new(&p, sr, pr.z.len()).unwrap();
    assert_eq!((lay.unit, lay.ls_min), (200, 60));
    assert_eq!(lay.window, p.symbols * 200);
    assert_eq!(lay.total, pr.z.len() / 200);
    p.start = lay.pos_of(lead.div_ceil(200));
    assert_eq!(p.start, 320 * 200);
    let r = ofdm::find_ct(&pr.z, sr, &p, &no_progress).unwrap();
    let c = r.candidates[0];
    assert_eq!((c.lu, c.lg, c.ls), (80, 16, 96), "{:?}", r.candidates);
}

/// H band set: the prepared signal is band-limited to the channels; Find CT from the Survey
/// start still finds test2 and ADP its Br. The Survey spectrum is that of the document.
#[test]
fn h_band_set_find_ct_and_adp_from_the_survey_start() {
    let sr = 6400.0;
    let lead = 10 * 6400;
    let x = concat(
        lead_in(Lead::Fsk, sr, lead, false),
        sa_gen::ofdm(&sa_gen::OfdmParams::test2().with_duration(3.0)),
    );
    let s = Signal::new(sa_gen::add_awgn(&x, 15.0, 3), sr, "band");
    let sel = Selection::default().with_freq(300.0, 2800.0);
    let pr = ofdm::prepare(&s, &sel, &no_progress).unwrap();
    assert_eq!(pr.band, Some((300.0, 2800.0)));
    let mut p = CtParams {
        min_br: 40.0,
        max_br: 120.0,
        ..CtParams::default()
    };
    let lay = SurveyLayout::new(&p, sr, pr.z.len()).unwrap();
    p.start = lay.pos_of(lead.div_ceil(lay.unit));
    let r = ofdm::find_ct(&pr.z, sr, &p, &no_progress).unwrap();
    let c = r.candidates[0];
    assert_eq!((c.lu, c.lg), (80, 16));
    let mut q = OfdmAdpParams::new(c.lu, c.lg);
    q.ls = Some(c.ls_frac);
    q.start = p.start;
    q.band = pr.band;
    let a = ofdm::ofdm_adp(&pr.z, sr, true, &q, &no_progress).unwrap();
    let rel = (a.br - sr / 96.0).abs() / (sr / 96.0);
    eprintln!("H band: Br {} rel {rel:.2e}", a.br);
    assert!(rel < 1e-5, "Br {} ({rel:e})", a.br);
    // The survey spectrum of the window: the OFDM band (400…2720 Hz) and the noise outside.
    let sp = survey_spectrum(&s, lay.range(p.start, pr.z.len()), 1024, &no_progress).unwrap();
    let at = |f: f64| f64::from(sp.db[sp.bin_of(f).round() as usize]);
    assert!(
        at(1500.0) - at(3100.0) > 6.0,
        "{} vs {}",
        at(1500.0),
        at(3100.0)
    );
}

/// A V selection: the prepared fragment starts at the selection; Survey positions are
/// fragment samples (pr.start is added for the document).
#[test]
fn survey_inside_a_v_selection() {
    let sr = 6400.0;
    let lead = 6 * 6400;
    let x = concat(
        lead_in(Lead::Tones, sr, lead, false),
        sa_gen::ofdm(&sa_gen::OfdmParams::test2().with_duration(3.0)),
    );
    let s = Signal::new(x, sr, "vsel");
    // Selection from 2 s to the end: 4 s of lead-in in the fragment.
    let sel = Selection::default().with_time(2 * 6400, s.info.len);
    let pr = ofdm::prepare(&s, &sel, &no_progress).unwrap();
    assert_eq!(pr.start, 2 * 6400);
    let mut p = CtParams {
        min_br: 40.0,
        max_br: 120.0,
        ..CtParams::default()
    };
    let lay = SurveyLayout::new(&p, sr, pr.z.len()).unwrap();
    p.start = lay.pos_of((lead - pr.start).div_ceil(lay.unit));
    let r = ofdm::find_ct(&pr.z, sr, &p, &no_progress).unwrap();
    assert_eq!((r.candidates[0].lu, r.candidates[0].lg), (80, 16));
    // The survey spectrum at the slider (document coordinates) has no preamble tone.
    let (a, b) = lay.range(p.start, pr.z.len());
    let sp = survey_spectrum(&s, (pr.start + a, pr.start + b), 1024, &no_progress).unwrap();
    let at = |f: f64| f64::from(sp.db[sp.bin_of(f).round() as usize]);
    // 0.17·6400 = 1088 Hz is a preamble tone; in the OFDM band it is at the band's level.
    assert!(
        at(1088.0) - at(1500.0) < 10.0,
        "{} vs {}",
        at(1088.0),
        at(1500.0)
    );
}

/// Layout edge cases: a fragment shorter than one window, exactly one window, one sample;
/// the last position; positions past the end; the capped window.
#[test]
fn survey_layout_edges() {
    let p = CtParams {
        min_br: 40.0,
        max_br: 120.0,
        symbols: 40,
        ..CtParams::default()
    };
    // LS_max = 160 at 6400 → window 6400.
    for len in [0usize, 1, 159, 160, 6399] {
        let l = SurveyLayout::new(&p, 6400.0, len).unwrap();
        assert_eq!(l.max_pos, 0, "len {len}");
        assert_eq!(l.total, len / 160);
        assert_eq!(l.pos_of(5), 0);
        assert_eq!(l.current(l.max_pos), 0);
        assert_eq!(l.range(0, len), (0, len), "shortened window, len {len}");
        assert_eq!(l.range(usize::MAX, len), (0, len));
    }
    let l = SurveyLayout::new(&p, 6400.0, 6400).unwrap();
    assert_eq!((l.max_pos, l.total), (0, 40));
    assert_eq!(l.range(0, 6400), (0, 6400));
    let l = SurveyLayout::new(&p, 6400.0, 6401).unwrap();
    assert_eq!(l.max_pos, 1);
    // The slider's last position is current(max_pos); its start is a multiple of the unit and
    // the whole window fits.
    for len in [6400 + 159, 6400 + 160, 6400 + 161, 100_003] {
        let l = SurveyLayout::new(&p, 6400.0, len).unwrap();
        let last = l.current(l.max_pos);
        let pos = l.pos_of(last);
        assert_eq!(pos % 160, 0);
        assert!(pos + l.window <= len, "len {len}: {pos}");
        assert!(
            pos + 160 + l.window > len,
            "len {len}: the next one would not fit"
        );
        assert_eq!(l.pos_of(last + 1), l.max_pos, "past the last LS: clamped");
        assert_eq!(l.pos_of(usize::MAX), l.max_pos, "no overflow");
    }
    // Symbols = 0 is treated as 1 (no empty window).
    let z = SurveyLayout::new(&CtParams { symbols: 0, ..p }, 6400.0, 10_000).unwrap();
    assert_eq!(z.window, 160);
    // Huge Symbols with a huge LS: capped at MAX_SURVEY_SAMPLES.
    let big = CtParams {
        symbols: 2000,
        min_br: 1.0,
        max_br: 100.0,
        ..p
    };
    let l = SurveyLayout::new(&big, 48_000.0, 10 * MAX_SURVEY_SAMPLES).unwrap();
    assert_eq!(l.window, MAX_SURVEY_SAMPLES);
    // An invalid search range is an error, not a panic.
    for bad in [
        CtParams { min_br: 0.0, ..p },
        CtParams { min_br: -5.0, ..p },
        CtParams {
            min_br: f64::NAN,
            ..p
        },
        CtParams { max_br: 40.0, ..p },
        CtParams {
            ls_range: Some((6, 6)),
            ..p
        },
    ] {
        assert!(SurveyLayout::new(&bad, 6400.0, 100_000).is_err(), "{bad:?}");
    }
    // SR 0 (no valid rate): no panic either way.
    let _ = SurveyLayout::new(&p, 0.0, 100_000);
}

/// Survey spectrum edge cases: windows shorter than the FFT, of 1 / 0 samples, at the end of
/// the record, every offered FFT size; real one-sided, I/Q two-sided with a negative tone.
#[test]
fn survey_spectrum_edges() {
    let sr = 8000.0;
    let s = Signal::new(sa_gen::tone(sr, 20_000, 1000.0, 0.5, 0.0), sr, "t");
    for f in SURVEY_FFT_SIZES {
        let sp = survey_spectrum(&s, (0, 20_000), f, &no_progress).unwrap();
        assert_eq!(sp.kind, SignalKind::Real);
        let k = argmax(&sp.db);
        assert!(
            (sp.freq(k) - 1000.0).abs() <= sp.df,
            "fft {f}: {}",
            sp.freq(k)
        );
    }
    assert!(SURVEY_FFT_SIZES.contains(&DEFAULT_SURVEY_FFT));
    // Shorter than the FFT: one segment of its own length.
    let sp = survey_spectrum(&s, (19_700, 20_000), 2048, &no_progress).unwrap();
    let k = argmax(&sp.db);
    assert!((sp.freq(k) - 1000.0).abs() <= 2.0 * sp.df, "{}", sp.freq(k));
    // The last samples of the record; past the end is clamped.
    assert!(survey_spectrum(&s, (19_998, 20_000), 2048, &no_progress).is_ok());
    assert!(survey_spectrum(&s, (19_990, 99_999), 2048, &no_progress).is_ok());
    // 1 sample / 0 samples / an empty record: an error, no panic.
    assert!(survey_spectrum(&s, (100, 101), 2048, &no_progress).is_err());
    assert!(survey_spectrum(&s, (100, 100), 2048, &no_progress).is_err());
    let empty = Signal::new(Samples::Real(Vec::<f32>::new().into()), sr, "e");
    assert!(survey_spectrum(&empty, (0, 0), 2048, &no_progress).is_err());
    // I/Q: a tone at −1500 Hz in a two-sided spectrum.
    let iq = Signal::new(sa_gen::complex_tone(sr, 20_000, -1500.0, 0.5), sr, "iq");
    let sp = survey_spectrum(&iq, (4000, 12_000), 1024, &no_progress).unwrap();
    assert_eq!(sp.kind, SignalKind::Complex);
    let k = argmax(&sp.db);
    assert!((sp.freq(k) + 1500.0).abs() <= sp.df, "{}", sp.freq(k));
    // Silence: finite levels, no NaN.
    let z = Signal::new(Samples::Real(vec![0.0f32; 4096].into()), sr, "z");
    let sp = survey_spectrum(&z, (0, 4096), 1024, &no_progress).unwrap();
    assert!(sp.db.iter().all(|v| !v.is_nan()));
    // Cancellation.
    assert!(matches!(
        survey_spectrum(&s, (0, 20_000), 256, &|_| std::ops::ControlFlow::Break(())),
        Err(sa_analysis::OpError::Cancelled)
    ));
}

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0
}

/// Find CT at the last Survey position and with the start past the end: a result or an
/// error, never a panic.
#[test]
fn find_ct_at_the_last_position_and_past_the_end() {
    let sr = 6400.0;
    let x = concat(
        lead_in(Lead::Noise, sr, 6400, false),
        sa_gen::ofdm(&sa_gen::OfdmParams::test2().with_duration(2.0)),
    );
    let s = Signal::new(x, sr, "end");
    let pr = ofdm::prepare(&s, &Selection::default(), &no_progress).unwrap();
    let n = pr.z.len();
    let mut p = CtParams {
        min_br: 40.0,
        max_br: 120.0,
        ..CtParams::default()
    };
    let lay = SurveyLayout::new(&p, sr, n).unwrap();
    p.start = lay.pos_of(lay.current(lay.max_pos));
    let r = ofdm::find_ct(&pr.z, sr, &p, &no_progress).unwrap();
    assert_eq!(
        (r.candidates[0].lu, r.candidates[0].lg),
        (80, 16),
        "the last window is OFDM"
    );
    for start in [lay.max_pos, n - 300, n - 1, n, n + 10] {
        let q = CtParams { start, ..p };
        let _ = ofdm::find_ct(&pr.z, sr, &q, &no_progress);
    }
}

/// BUG (O-8): a single CW tone as the lead-in before the Survey start. Find CT removes
/// "stationary carriers" found over the **whole** prepared fragment, also before `start`: the
/// lead-in's tone is subtracted from the OFDM after the start too (where it is absent, so a
/// tone of the same amplitude is added there). The triangle collapses (Am 0.94 → 0.23) and on
/// I/Q the wrong structure wins (LU/LG 81/15). Find CT on the fragment cut at the start finds
/// test2 with Am 0.94. Expected: the result from `start` does not depend on what lies before
/// it (carriers detected on `z[start..]`).
#[test]
fn bug_single_tone_lead_in_before_the_survey_start() {
    let sr = 6400.0;
    let n_lead = 15 * 6400;
    for complex in [false, true] {
        let p = if complex {
            test2_complex()
        } else {
            sa_gen::OfdmParams::test2()
        }
        .with_duration(3.0);
        let x = concat(lead_in(Lead::Tone, sr, n_lead, complex), sa_gen::ofdm(&p));
        let s = Signal::new(x, sr, "tone+t2");
        let pr = ofdm::prepare(&s, &Selection::default(), &no_progress).unwrap();
        let ct = CtParams {
            min_br: 40.0,
            max_br: 113.0,
            start: n_lead,
            ..CtParams::default()
        };
        let cut = ofdm::find_ct(
            &pr.z[n_lead..],
            sr,
            &CtParams { start: 0, ..ct },
            &no_progress,
        )
        .unwrap();
        let c = cut.candidates[0];
        assert_eq!((c.lu, c.lg), (80, 16));
        assert!(c.am > 0.9, "cut: Am {}", c.am);
        let full = ofdm::find_ct(&pr.z, sr, &ct, &no_progress).unwrap();
        let f = full.candidates[0];
        eprintln!(
            "complex {complex}: from the start {}/{} Am {:.3} ({:?}); cut {}/{} Am {:.3}",
            f.lu, f.lg, f.am, full.warnings, c.lu, c.lg, c.am
        );
        assert_eq!(
            (f.lu, f.lg),
            (80, 16),
            "complex {complex}: LU/LG from the start"
        );
        assert!(
            f.am > 0.9,
            "complex {complex}: Am {:.3} from the start vs {:.3} on the cut fragment ({:?})",
            f.am,
            c.am,
            full.warnings
        );
    }
}
