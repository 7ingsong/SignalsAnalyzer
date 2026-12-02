//! Double half-wave detector (SA 6.2.1.2, D-4; op `double_half_wave`): on the phase
//! detector's output (the keying voltage) of FSK-2 / MSK the clock line at Br appears; the
//! detector refuses I/Q input.

use sa_analysis::{OpKind, Operation};
use sa_core::{Selection, Signal, SignalParams};
use sa_dsp::no_progress;

fn line_at(sig: &Signal, f: f64) -> (f64, f64) {
    let m = sa_dsp::measure::line(
        &sig.samples,
        (0, sig.info.len),
        sig.info.sample_rate,
        (f - 20.0, f + 20.0),
        &no_progress,
    )
    .unwrap()
    .expect("a line");
    (m.freq, m.snr_db)
}

/// Phase detector of `x` on `band`, then the double half-wave detector.
fn chain(x: sa_core::Samples, sr: f64, band: (f64, f64)) -> (Signal, Signal) {
    let s = Signal::new(x, sr, "x");
    let sel = Selection::default().with_freq(band.0, band.1);
    let pd = Operation::new(OpKind::PhaseDetector)
        .apply(&s, &sel, &SignalParams::default(), &no_progress)
        .unwrap();
    let d = Operation::new(OpKind::DoubleHalfWave)
        .apply(&pd.signal, &Selection::default(), &pd.params, &no_progress)
        .unwrap();
    assert!(d.label.starts_with("Double half-wave"), "{}", d.label);
    assert_eq!(d.record.name, "double_half_wave");
    assert!(!d.params.hz_scale, "the rectified signal is not in Hz");
    (pd.signal, d.signal)
}

#[test]
fn msk_and_fsk2_clock_line_at_br() {
    let sr = 8000.0;
    // MSK 1200 Bd at 1800 Hz.
    let msk = sa_gen::msk(&sa_gen::MskParams {
        sample_rate: sr,
        carrier: 1800.0,
        baud: 1200.0,
        len: 80_000,
        amp: 0.5,
        bt: None,
        complex: false,
        seed: 3,
    });
    let msk = sa_gen::add_awgn(&msk, 30.0, 4);
    // FSK-2 100 Bd, shift 400 Hz at 1500 Hz.
    let fsk = sa_gen::fsk(&sa_gen::FskParams {
        sample_rate: sr,
        carrier: 1500.0,
        shift: 400.0,
        levels: 2,
        baud: 100.0,
        len: 80_000,
        amp: 0.5,
        complex: false,
        seed: 5,
    });
    let fsk = sa_gen::add_awgn(&fsk, 25.0, 6);
    for (name, x, band, br) in [
        ("MSK", msk, (900.0, 2700.0), 1200.0),
        ("FSK-2", fsk, (1100.0, 1900.0), 100.0),
    ] {
        let (pd, d) = chain(x, sr, band);
        assert_eq!(d.info.len, pd.info.len);
        let (f, snr) = line_at(&d, br);
        assert!(
            (f - br).abs() < 0.5,
            "{name}: clock line at {f} Hz, want {br}"
        );
        assert!(snr > 20.0, "{name}: clock line SNR {snr:.1} dB");
    }
}

#[test]
fn iq_is_refused_and_cli_name_parses() {
    let iq = Signal::new(sa_gen::complex_tone(8000.0, 8000, 300.0, 0.5), 8000.0, "iq");
    let op = Operation::new(OpKind::DoubleHalfWave);
    let e = op.check(&iq, &Selection::default()).unwrap_err();
    assert!(e.contains("real signal"), "{e}");
    assert_eq!(
        OpKind::parse("double-half-wave"),
        Some(OpKind::DoubleHalfWave)
    );
    assert_eq!(OpKind::parse("dhw"), Some(OpKind::DoubleHalfWave));
}
