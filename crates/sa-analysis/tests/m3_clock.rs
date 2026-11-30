//! M3 golden tests: clock detectors (T-6, T-7), Measurement of Freq (C-3) and ADP (B-2) on
//! synthetic signals with known Br (B-5: Br within 0.01 % at SNR ≥ 10 dB).

use sa_analysis::measure::{self, AdpParams};
use sa_analysis::{OpKind, Operation};
use sa_core::{Samples, Selection, Signal, SignalParams};
use sa_dsp::{measure as dm, no_progress};

const RATES: [f64; 4] = [1200.0, 2400.5, 75.0, 1234.567];

#[derive(Debug, Clone, Copy)]
enum Kind {
    Bpsk,
    Qpsk,
    Qam16,
    Mfsk4,
    Mfsk8,
    Gmsk,
}

/// Test signal with its H band: (signal, band).
fn make(kind: Kind, br: f64, snr: f64, seed: u64) -> (Signal, (f64, f64)) {
    // At least ~1500 symbols and 4 s.
    let dur = (1500.0 / br).max(4.0);
    let (sr, x, band) = match kind {
        Kind::Bpsk | Kind::Qpsk | Kind::Qam16 => {
            let sr = 8000.0;
            let fc = 1800.0;
            let n = (dur * sr) as usize;
            let c = match kind {
                Kind::Bpsk => sa_gen::Constellation::Bpsk,
                Kind::Qpsk => sa_gen::Constellation::Qpsk,
                _ => sa_gen::Constellation::Qam16,
            };
            let x = sa_gen::shaped(&sa_gen::ShapedParams {
                constellation: c,
                pulse: sa_gen::Pulse::rrc(0.35),
                sample_rate: sr,
                carrier: fc,
                baud: br,
                len: n,
                amp: 0.3,
                complex: false,
                seed,
            });
            let h = 0.75 * br;
            (sr, x, (fc - h, fc + h))
        }
        Kind::Mfsk4 | Kind::Mfsk8 => {
            let m = if matches!(kind, Kind::Mfsk4) { 4 } else { 8 };
            let shift = br;
            let bw = f64::from(m - 1) * shift + 2.0 * br;
            let sr = if bw < 3000.0 { 8000.0 } else { 48_000.0 };
            let fc = sr / 4.0;
            let n = (dur * sr) as usize;
            let x = sa_gen::fsk(&sa_gen::FskParams {
                sample_rate: sr,
                carrier: fc,
                shift,
                levels: m,
                baud: br,
                len: n,
                amp: 0.3,
                complex: false,
                seed,
            });
            (sr, x, (fc - bw / 2.0, fc + bw / 2.0))
        }
        Kind::Gmsk => {
            let sr = 8000.0;
            let fc = 2000.0;
            let n = (dur * sr) as usize;
            let x = sa_gen::msk(&sa_gen::MskParams {
                sample_rate: sr,
                carrier: fc,
                baud: br,
                len: n,
                amp: 0.3,
                bt: Some(0.3),
                complex: false,
                seed,
            });
            let h = 0.75 * br;
            (sr, x, (fc - h, fc + h))
        }
    };
    let x = sa_gen::add_awgn(&x, snr, seed + 100);
    (Signal::new(x, sr, format!("{kind:?} {br}")), band)
}

#[test]
fn b2_b5_adp_finds_br_within_0_01_percent() {
    let mut worst = 0.0f64;
    for kind in [
        Kind::Bpsk,
        Kind::Qpsk,
        Kind::Qam16,
        Kind::Mfsk4,
        Kind::Mfsk8,
        Kind::Gmsk,
    ] {
        for (i, &br) in RATES.iter().enumerate() {
            let (s, band) = make(kind, br, 10.0, 11 + i as u64);
            let sel = Selection::default().with_freq(band.0, band.1);
            let r = measure::adp(&s, &sel, &AdpParams::default(), &no_progress)
                .unwrap_or_else(|e| panic!("{kind:?} {br}: {e}"));
            let b = r.best.unwrap_or_else(|| panic!("{kind:?} {br}: no line"));
            let rel = (b.br - br).abs() / br;
            worst = worst.max(rel);
            println!(
                "{kind:?} {br}: ADP {:.6} Bd ({:+.2e}), {:?}{}, SNR {:.1} dB, conf {:.2}, ±{:.2e}",
                b.br,
                (b.br - br) / br,
                b.detector,
                if b.both { " (both)" } else { "" },
                b.snr_db.unwrap_or(f64::NAN),
                r.confidence,
                b.uncertainty.unwrap_or(f64::NAN)
            );
            assert!(rel < 1e-4, "{kind:?} {br}: {r:#?}");
            assert!(r.confidence > 0.3, "{kind:?} {br}: {r:#?}");
        }
    }
    println!("worst relative Br error: {worst:.2e}");
}

#[test]
fn t6_envelope_shows_psk_clock_line() {
    let (s, band) = make(Kind::Qpsk, 1234.567, 10.0, 3);
    let sel = Selection::default().with_freq(band.0, band.1);
    let d = Operation::new(OpKind::Envelope)
        .apply(&s, &sel, &SignalParams::default(), &no_progress)
        .unwrap();
    assert_eq!(d.signal.info.len, s.info.len);
    assert_eq!(d.signal.info.sample_rate, s.info.sample_rate);
    let m = dm::line(
        &d.signal.samples,
        (0, d.signal.info.len),
        8000.0,
        (1200.0, 1270.0),
        &no_progress,
    )
    .unwrap()
    .unwrap();
    assert!((m.freq - 1234.567).abs() < 1234.567e-4, "{m:?}");
    assert!(m.snr_db > 15.0, "{m:?}");
}

#[test]
fn t7_mfsk_clock_works_where_envelope_fails() {
    // Constant-envelope MFSK-8 and GMSK, whole band (no H markers), fractional Br.
    for (kind, br) in [(Kind::Mfsk8, 234.567), (Kind::Gmsk, 1234.567)] {
        let (s, band) = make(kind, br, 20.0, 5);
        let n = s.info.len;
        let sr = s.info.sample_rate;
        let sel = Selection::default().with_freq(band.0, band.1);
        let clk = Operation::new(OpKind::MfskClock)
            .apply(&s, &sel, &SignalParams::default(), &no_progress)
            .unwrap();
        let m = dm::line(
            &clk.signal.samples,
            (0, n),
            sr,
            (br * 0.97, br * 1.03),
            &no_progress,
        )
        .unwrap()
        .unwrap();
        assert!((m.freq - br).abs() < br * 1e-4, "{kind:?}: {m:?}");
        assert!(m.snr_db > 15.0, "{kind:?}: {m:?}");
        // Without the band filter the T-6 envelope of a constant-envelope signal is flat:
        // its line at Br is much weaker than the T-7 one.
        let env = sa_dsp::detect::envelope(&s.samples, sr, None, true, None, &no_progress).unwrap();
        let e: Samples = env.into();
        let me = dm::line(&e, (0, n), sr, (br * 0.97, br * 1.03), &no_progress)
            .unwrap()
            .unwrap();
        assert!(
            me.snr_db < m.snr_db - 10.0,
            "{kind:?}: env {me:?} vs clk {m:?}"
        );
    }
}

#[test]
fn c3_measurement_of_freq_accuracy() {
    // Clean tones: ≤ 0.01 Hz (SA 0.1 Hz) — in practice ~1e-6 Hz.
    for &(f, dur) in &[
        (1000.0, 1.0),
        (1234.5678, 2.0),
        (3999.0, 4.0),
        (12.345, 4.0),
    ] {
        let sr = 8000.0;
        let n = (dur * sr) as usize;
        let s = Signal::new(sa_gen::tone(sr, n, f, 0.25, 0.7), sr, "t");
        let sel = Selection::default().with_freq(f - 10.0, (f + 10.0).min(4000.0));
        let m = measure::measure_freq(&s, &sel, &no_progress).unwrap();
        assert!((m.line.freq - f).abs() < 1e-3, "{f}: {:?}", m.line);
        assert!(m.line.snr_db > 80.0, "{f}: {:?}", m.line);
        assert!(m.line.uncertainty_hz < 1e-3);
        assert!(m.line.status.is_ok(), "{f}: {:?}", m.line);
    }
    // Noisy tone: the error stays within a few uncertainties, SNR is sane.
    let sr = 8000.0;
    let x = sa_gen::add_awgn(&sa_gen::tone(sr, 80_000, 1500.123, 0.5, 0.0), 0.0, 1);
    let s = Signal::new(x, sr, "n");
    let m = measure::measure_freq(
        &s,
        &Selection::default().with_freq(1400.0, 1600.0),
        &no_progress,
    )
    .unwrap();
    assert!(
        (m.line.freq - 1500.123).abs() < 4.0 * m.line.uncertainty_hz,
        "{:?}",
        m.line
    );
    assert!((m.line.freq - 1500.123).abs() < 0.01);
    // SNR 0 dB over 4 kHz; analysis bin of 10 s ≈ 0.2 Hz → ≈ 40 dB.
    // (rect refinement window: analysis bin 0.1 Hz → ≈ 43 dB)
    assert!(m.line.snr_db > 38.0 && m.line.snr_db < 48.0, "{:?}", m.line);
}

#[test]
fn c3_status_ill_conditioned_and_no_clear_line() {
    let sr = 8000.0;
    // 3999 Hz for 0.5 s: half a cycle from sr/2, mirror unresolved.
    let s = Signal::new(sa_gen::tone(sr, 4000, 3999.0, 0.25, 0.7), sr, "t");
    let m = measure::measure_freq(
        &s,
        &Selection::default().with_freq(3980.0, 4000.0),
        &no_progress,
    )
    .unwrap();
    assert_eq!(m.line.status, sa_dsp::measure::LineStatus::IllConditioned);
    assert!(m.line.uncertainty_hz >= 2.0, "{:?}", m.line);
    // Noise only: no clear line, uncertainty at least a bin.
    let s = Signal::new(sa_gen::white_noise(16_000, 0.1, false, 3), sr, "n");
    let m = measure::measure_freq(
        &s,
        &Selection::default().with_freq(1000.0, 2000.0),
        &no_progress,
    )
    .unwrap();
    assert_eq!(m.line.status, sa_dsp::measure::LineStatus::NoClearLine);
    assert!(m.line.uncertainty_hz >= 0.5, "{:?}", m.line);
    // Silence.
    let s = Signal::new(Samples::from(vec![0.0f32; 4000]), sr, "z");
    let m = measure::measure_freq(&s, &Selection::default(), &no_progress).unwrap();
    assert_eq!(m.line.status, sa_dsp::measure::LineStatus::NoSignal);
}

#[test]
fn c4_correct_br_makes_clock_nominal() {
    let (s, band) = make(Kind::Bpsk, 2373.0, 30.0, 9);
    let sr = s.info.sample_rate;
    let mut op = Operation::new(OpKind::CorrectBr);
    assert!(op.check(&s, &Selection::default()).is_err());
    op.params.br_measured = Some(2373.0);
    op.params.br_nominal = Some(2400.0);
    let parent = SignalParams {
        baud_rate: Some(sa_core::Param::new(2373.0, sa_core::ParamSource::Measured)),
        carrier: Some(sa_core::Param::new(1800.0, sa_core::ParamSource::Manual)),
        n_ary: None,
        ..Default::default()
    };
    let d = op
        .apply(&s, &Selection::default(), &parent, &no_progress)
        .unwrap();
    assert_eq!(d.signal.info.sample_rate, sr, "the SR is unchanged");
    let ratio = 2400.0 / 2373.0;
    let n_want = (s.info.len as f64 / ratio) as usize;
    assert!(
        d.signal.info.len.abs_diff(n_want) <= 2,
        "{}",
        d.signal.info.len
    );
    assert_eq!(
        d.params.baud_rate.unwrap().value,
        2400.0,
        "exactly the nominal Br"
    );
    assert!((d.params.carrier.unwrap().value - 1800.0 * ratio).abs() < 1e-9);
    assert_eq!(d.record.params["ratio"], serde_json::json!(ratio));
    // Measure the clock of the corrected signal.
    let band2 = (band.0 * ratio, band.1 * ratio);
    let env =
        sa_dsp::detect::envelope(&d.signal.samples, sr, Some(band2), true, None, &no_progress)
            .unwrap();
    let e: Samples = env.into();
    let n = e.len();
    // Skip the resampler's edges.
    let m = dm::line(&e, (n / 20, n - n / 20), sr, (2380.0, 2420.0), &no_progress)
        .unwrap()
        .unwrap();
    assert!(((m.freq - 2400.0) / 2400.0).abs() < 1e-5, "{m:?}");
    // And a tone: frequency × ratio, to 1e-6 relative.
    let t = Signal::new(sa_gen::tone(sr, 40_000, 1000.0, 0.5, 0.0), sr, "t");
    let d = op
        .apply(
            &t,
            &Selection::default(),
            &SignalParams::default(),
            &no_progress,
        )
        .unwrap();
    let k = d.signal.info.len;
    let m = dm::line(
        &d.signal.samples,
        (k / 10, k - k / 10),
        sr,
        (900.0, 1100.0),
        &no_progress,
    )
    .unwrap()
    .unwrap();
    assert!(
        ((m.freq - 1000.0 * ratio) / (1000.0 * ratio)).abs() < 1e-6,
        "{m:?}"
    );
}
