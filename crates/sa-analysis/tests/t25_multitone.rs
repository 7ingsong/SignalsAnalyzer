//! T-25 Multitone grid (GitHub #28 / #31): golden grids and edge cases on synthetic signals.
//! The wide sweep is in `slow_t25_multitone.rs`.

mod t25_common;

use sa_analysis::OpError;
use sa_analysis::multitone::{MultitoneParams, Verdict, multitone};
use sa_core::{Samples, Selection, Signal};
use sa_gen::ToneKeying;
use t25_common::*;

#[test]
fn golden_66_tones_6_to_9_at_11025() {
    let p = grid(11025.0, 66, 420.0, 11025.0 / 234.0, (6, 9), 6.0);
    let r = analyse(samples(&p, Some(20.0)), p.sample_rate, Selection::default());
    assert_eq!(r.verdict, Verdict::Grid);
    assert!(r.confident, "{r:?}");
    check_grid(&p, &r, 1e-4);
    check_k(&p, &r);
    let acc = matrix_accuracy(&p, &r);
    assert!(acc >= 0.99, "matrix accuracy {acc}");
    // #31: the tone histogram covers every position, its sum is the on cells.
    assert_eq!(r.tone_counts.len(), 66);
    let on = r.on.iter().filter(|&&b| b).count();
    assert_eq!(r.tone_counts.iter().sum::<usize>(), on);
    let hist_total: usize = r.histogram.iter().sum();
    assert_eq!(hist_total, r.symbols);
}

#[test]
fn golden_16_tones_k4_at_48000_with_offset() {
    let mut p = grid(48000.0, 16, 1003.7, 123.4, (4, 4), 3.0);
    p.offset_hz = 17.3;
    let r = analyse(samples(&p, Some(20.0)), p.sample_rate, Selection::default());
    assert!(r.confident, "{r:?}");
    check_grid(&p, &r, 1e-4);
    check_k(&p, &r);
    assert!(matrix_accuracy(&p, &r) >= 0.99);
}

#[test]
fn golden_128_tones_k8_at_8000() {
    let p = grid(8000.0, 128, 300.0, 20.5, (8, 8), 15.0);
    let r = analyse(samples(&p, Some(20.0)), p.sample_rate, Selection::default());
    assert!(r.confident, "{r:?}");
    check_grid(&p, &r, 1e-4);
    check_k(&p, &r);
    assert!(matrix_accuracy(&p, &r) >= 0.99);
}

#[test]
fn golden_16_tones_k8_with_the_h_band() {
    let p = grid(11025.0, 16, 600.0, 75.0, (8, 8), 4.0);
    let sel = Selection::default().with_freq(500.0, 1900.0);
    let r = analyse(samples(&p, Some(20.0)), p.sample_rate, sel);
    assert!(r.confident, "{r:?}");
    assert!(!r.band_auto && r.band == (500.0, 1900.0));
    check_grid(&p, &r, 1e-4);
    check_k(&p, &r);
}

#[test]
fn smoothed_keying_and_low_snr() {
    let mut p = grid(11025.0, 32, 800.0, 50.0, (6, 9), 5.0);
    p.keying = ToneKeying::Smooth;
    let r = analyse(samples(&p, Some(10.0)), p.sample_rate, Selection::default());
    assert_eq!(r.verdict, Verdict::Grid, "{r:?}");
    check_grid(&p, &r, 2e-4);
    assert!(matrix_accuracy(&p, &r) >= 0.97);
}

#[test]
fn iq_input_with_negative_frequencies() {
    let mut p = grid(16000.0, 24, -1500.0, 62.5, (3, 5), 4.0);
    p.complex = true;
    p.offset_hz = -7.25;
    let r = analyse(samples(&p, Some(20.0)), p.sample_rate, Selection::default());
    assert!(r.confident, "{r:?}");
    check_grid(&p, &r, 1e-4);
    check_k(&p, &r);
    assert!(matrix_accuracy(&p, &r) >= 0.99);
}

#[test]
fn v_selection_and_br_range() {
    let p = grid(8000.0, 20, 500.0, 40.0, (5, 5), 8.0);
    let x = samples(&p, Some(25.0));
    let sel = Selection::default().with_time(8000, 48000);
    let q = MultitoneParams::default().with_br(30.0, 60.0);
    let r = t25_common::analyse_with(x, p.sample_rate, sel, &q);
    assert!(r.confident, "{r:?}");
    assert_eq!(r.range, (8000, 48000));
    check_grid(&p, &r, 2e-4);
    assert!(r.first_symbol_sample >= 8000.0 && r.symbol_start(r.symbols) <= 48001.0);
    assert!(matrix_accuracy(&p, &r) >= 0.99);
}

/// A dense grid (13…15 of 16 on) scores higher at multiples of T (persistent tones on the
/// finer bins); the sub-grid rule must bring T back.
#[test]
fn t_multiple_ambiguity_dense_grid() {
    let p = grid(11025.0, 16, 420.0, 11025.0 / 234.0, (13, 15), 5.0);
    let r = analyse(samples(&p, Some(30.0)), p.sample_rate, Selection::default());
    assert!((r.br / p.baud - 1.0).abs() < 1e-3, "{r:?}");
}

/// Tones on every second position only: the T window has a sub-grid of every second bin;
/// the shortest T that explains it is T/2 with symbols repeated in pairs — and it says so.
#[test]
fn t_multiple_ambiguity_every_second_position() {
    // Symbols of 20 ms (50 Bd), 4 of 8 tones on, the tones 100 Hz apart.
    let q = grid(11025.0, 8, 420.0, 50.0, (4, 4), 6.0);
    let pat = sa_gen::multitone_grid_pattern(&q);
    let n = q.len;
    let mut y = vec![0.0f32; n];
    let mut rng = sa_gen::Rng::new(5);
    let ph: Vec<f64> = (0..8)
        .map(|_| std::f64::consts::TAU * rng.uniform())
        .collect();
    for (i, v) in y.iter_mut().enumerate() {
        let k = (i as f64 * 50.0 / 11025.0) as usize;
        for c in 0..8 {
            if pat[k][c] {
                let f = 420.0 + 100.0 * c as f64;
                *v += (0.1 * (std::f64::consts::TAU * f * i as f64 / 11025.0 + ph[c]).cos()) as f32;
            }
        }
    }
    let r = analyse(
        sa_gen::add_awgn(&Samples::from(y), 30.0, 3),
        11025.0,
        Selection::default(),
    );
    // Either T = 20 ms with every second position, or T/2 = 10 ms with a pair warning.
    let ok_t = (r.br / 50.0 - 1.0).abs() < 1e-3;
    let ok_half = (r.br / 100.0 - 1.0).abs() < 1e-3
        && r.warnings.iter().any(|w| w.contains("repeat in pairs"));
    assert!(ok_t || ok_half, "{r:?}");
}

#[test]
fn one_tone_per_symbol_is_mfsk() {
    let p = grid(8000.0, 8, 1000.0, 50.0, (1, 1), 4.0);
    let r = analyse(samples(&p, Some(25.0)), p.sample_rate, Selection::default());
    assert_eq!(r.verdict, Verdict::SingleTone, "{r:?}");
    assert!(!r.confident);
    assert!(r.verdict_text().contains("AOF"));
    assert!((r.br / 50.0 - 1.0).abs() < 1e-3);
    // A continuous-phase MFSK-8 with spacing = Br as well.
    let f = sa_gen::fsk(&sa_gen::FskParams {
        sample_rate: 8000.0,
        carrier: 1500.0,
        shift: 50.0,
        levels: 8,
        baud: 50.0,
        len: 32000,
        amp: 0.5,
        complex: false,
        seed: 3,
    });
    let r = analyse(sa_gen::add_awgn(&f, 25.0, 4), 8000.0, Selection::default());
    assert!(!r.confident, "{r:?}");
    assert!(
        matches!(r.verdict, Verdict::SingleTone | Verdict::SteadyTones),
        "{r:?}"
    );
}

#[test]
fn noise_is_no_grid() {
    let x = sa_gen::white_noise(80000, 0.3, false, 9);
    let r = analyse(x, 8000.0, Selection::default());
    assert!(!r.confident, "{r:?}");
    assert_ne!(r.verdict, Verdict::Grid, "{r:?}");
}

#[test]
fn steady_tone_is_not_a_grid() {
    let x = sa_gen::add_awgn(&sa_gen::tone(8000.0, 40000, 1234.5, 0.5, 0.0), 30.0, 2);
    let r = analyse(x, 8000.0, Selection::default());
    assert!(!r.confident, "{r:?}");
    assert!(
        matches!(r.verdict, Verdict::SteadyTones | Verdict::NoGrid),
        "{r:?}"
    );
}

#[test]
fn cp_ofdm_is_not_a_confident_grid() {
    let p = sa_gen::OfdmParams::test2().with_duration(4.0);
    let x = sa_gen::add_awgn(&sa_gen::ofdm(&p), 25.0, 6);
    let r = analyse(x, p.sample_rate, Selection::default());
    assert!(!r.confident, "{r:?}");
    let p = sa_gen::OfdmParams::windrm(8000.0).with_duration(4.0);
    let r = analyse(sa_gen::ofdm(&p), 8000.0, Selection::default());
    assert!(!r.confident, "{r:?}");
}

#[test]
fn mt63_like_pseudo_ofdm_is_not_a_confident_grid() {
    let p = sa_gen::PseudoOfdmParams::mt63_like(5.0);
    let r = analyse(sa_gen::pseudo_ofdm(&p), 8000.0, Selection::default());
    assert!(!r.confident, "{r:?}");
}

#[test]
fn silence_and_short_selections() {
    let r = analyse(
        Samples::from(vec![0.0f32; 20000]),
        8000.0,
        Selection::default(),
    );
    assert_eq!(r.verdict, Verdict::Silence);
    assert!(!r.confident && r.br == 0.0);
    // 10 ms: fewer than 8 symbols of the shortest T.
    let p = grid(8000.0, 8, 1000.0, 100.0, (3, 3), 0.01);
    let e = multitone(
        &Signal::new(samples(&p, None), 8000.0, "t"),
        &Selection::default(),
        &MultitoneParams::default(),
        &sa_dsp::no_progress,
    )
    .unwrap_err();
    assert!(
        matches!(e, OpError::Invalid(ref m) if m.contains("too short")),
        "{e:?}"
    );
    // 12 symbols of a 100 Bd grid: analysed, not confident (too few symbols).
    let p = grid(8000.0, 12, 1000.0, 100.0, (4, 4), 0.12);
    let r = analyse(samples(&p, Some(30.0)), 8000.0, Selection::default());
    assert!(!r.confident || r.symbols >= 8, "{r:?}");
}

/// Review of #28: one NaN made every score NaN (Br at the bottom of the range, the whole
/// band). Non-finite samples count as 0 and are reported.
#[test]
fn non_finite_samples_count_as_zero() {
    let p = grid(11025.0, 66, 420.0, 47.115, (6, 9), 6.0);
    let Samples::Real(x) = samples(&p, Some(20.0)) else {
        unreachable!()
    };
    let mut x = x.to_vec();
    x[30_000] = f32::NAN;
    x[40_000] = f32::INFINITY;
    x[50_000] = f32::NEG_INFINITY;
    let r = analyse(Samples::from(x), p.sample_rate, Selection::default());
    assert_eq!(r.verdict, Verdict::Grid, "{r:?}");
    assert!(r.confident, "{r:?}");
    assert!(
        r.band_auto && r.band.0 > 300.0 && r.band.1 < 3650.0,
        "band {:?}",
        r.band
    );
    check_grid(&p, &r, 1e-4);
    assert!(
        r.warnings
            .iter()
            .any(|w| w.contains("3 non-finite samples")),
        "{:?}",
        r.warnings
    );
    // I/Q with a NaN in one part only, and an all-NaN record (silence).
    let mut q = grid(16000.0, 24, -1500.0, 62.5, (3, 5), 4.0);
    q.complex = true;
    let Samples::Complex(z) = samples(&q, Some(20.0)) else {
        unreachable!()
    };
    let mut z = z.to_vec();
    z[12_345].im = f32::NAN;
    z[23_456].re = f32::INFINITY;
    let r = analyse(Samples::from(z), q.sample_rate, Selection::default());
    assert!(r.confident, "{r:?}");
    check_grid(&q, &r, 1e-4);
    let r = analyse(
        Samples::from(vec![f32::NAN; 20000]),
        8000.0,
        Selection::default(),
    );
    assert_eq!(r.verdict, Verdict::Silence);
    assert!(r.warnings.iter().any(|w| w.contains("non-finite")));
}

/// Review of #28: the fitted T stays within the range searched, and a fit at its edge is
/// reported with that range.
#[test]
fn t_stays_in_the_range_searched() {
    let in_range = |r: &sa_analysis::multitone::MultitoneResult, q: &MultitoneParams| {
        let t = r.symbol_len_s;
        assert!(
            t >= q.t_min_s * (1.0 - 1e-9) && t <= q.t_max_s * (1.0 + 1e-9),
            "T {t} outside {}…{}\n{r:?}",
            q.t_min_s,
            q.t_max_s
        );
    };
    // A 50 ms steady tone with T 3.2…4.8 ms.
    let x = sa_gen::tone(8000.0, 400, 1000.0, 0.5, 0.0);
    let q = MultitoneParams {
        t_min_s: 0.0032,
        t_max_s: 0.0048,
        ..MultitoneParams::default()
    };
    let r = analyse_with(x, 8000.0, Selection::default(), &q);
    in_range(&r, &q);
    // A 47.115 Bd grid searched at 48…60 Bd (it used to report Br 47.70): inside the range,
    // and no confident grid at a wrong T.
    let p = grid(11025.0, 66, 420.0, 47.115, (6, 9), 6.0);
    let x = samples(&p, Some(20.0));
    let q = MultitoneParams::default().with_br(48.0, 60.0);
    let r = analyse_with(x.clone(), p.sample_rate, Selection::default(), &q);
    in_range(&r, &q);
    assert!(!r.confident, "Br {} {:?}", r.br, r.verdict);
    // A narrow range just above the true Br: the warning names the range, not one length.
    let q = MultitoneParams::default().with_br(47.2, 47.6);
    let r = analyse_with(x, p.sample_rate, Selection::default(), &q);
    in_range(&r, &q);
    assert!(
        r.warnings
            .iter()
            .any(|w| w.contains("edge") && w.contains("21.008…21.186 ms")),
        "Br {} {:?} {:?}",
        r.br,
        r.verdict,
        r.warnings
    );
}

/// Tester round: single-carrier PSK is never a grid (RRC BPSK at 600 Bd used to be a weak
/// grid at 0.57, close to the confident threshold).
#[test]
fn single_carrier_psk_is_not_a_grid() {
    for (constellation, baud, sr) in [
        (sa_gen::Constellation::Bpsk, 600.0, 11025.0),
        (sa_gen::Constellation::Bpsk, 300.0, 8000.0),
        (sa_gen::Constellation::Qpsk, 1200.0, 8000.0),
    ] {
        let x = sa_gen::shaped(&sa_gen::ShapedParams {
            constellation,
            pulse: sa_gen::Pulse::rrc(0.35),
            sample_rate: sr,
            carrier: 1800.0,
            baud,
            len: (sr * 5.0) as usize,
            amp: 0.3,
            complex: false,
            seed: 5,
        });
        let r = analyse(sa_gen::add_awgn(&x, 20.0, 5), sr, Selection::default());
        assert!(
            !r.confident && r.verdict != Verdict::Grid && r.confidence < 0.3,
            "{constellation:?} {baud} Bd: {} ({:.2})",
            r.verdict_text(),
            r.confidence
        );
    }
}

/// Reviewer note: a DBPSK pseudo-OFDM with spacing = Br and a half-sine window is on/off
/// tones on the half-offset grid — a confident grid, flagged as a possible pseudo-OFDM;
/// a single steady carrier gets the X^N / PhasePlane hint.
#[test]
fn look_alike_hints() {
    let p = sa_gen::PseudoOfdmParams {
        sample_rate: 8000.0,
        tones: 32,
        spacing: 31.25,
        first_freq: 500.0,
        baud: 31.25,
        len: 8000,
        amp: 0.25,
        complex: false,
        seed: 1,
    };
    let r = analyse(
        sa_gen::add_awgn(&sa_gen::pseudo_ofdm(&p), 30.0, 3),
        8000.0,
        Selection::default(),
    );
    assert_eq!(r.verdict, Verdict::Grid, "{r:?}");
    assert!((r.grid_offset_frac - 0.5).abs() < 0.05);
    assert!(
        r.warnings
            .iter()
            .any(|w| w.contains("pseudo-OFDM with spacing = Br")),
        "{:?}",
        r.warnings
    );
    // A genuine grid half a bin off (boundary gain ≈ 10): no such remark.
    let g = grid(8000.0, 16, 1025.0, 50.0, (4, 4), 4.0);
    let r = analyse(samples(&g, Some(30.0)), 8000.0, Selection::default());
    assert!(r.confident && (r.grid_offset_frac - 0.5).abs() < 0.05);
    assert!(
        !r.warnings.iter().any(|w| w.contains("pseudo-OFDM")),
        "{:?}",
        r.warnings
    );
    // One steady carrier.
    let x = sa_gen::tone(8000.0, 32000, 1234.0, 0.5, 0.0);
    let r = analyse(sa_gen::add_awgn(&x, 30.0, 2), 8000.0, Selection::default());
    assert_eq!(r.verdict, Verdict::SteadyTones, "{}", r.verdict_text());
    assert!(
        r.warnings
            .iter()
            .any(|w| w.contains("single carrier: use X^N / PhasePlane")),
        "{:?}",
        r.warnings
    );
}
