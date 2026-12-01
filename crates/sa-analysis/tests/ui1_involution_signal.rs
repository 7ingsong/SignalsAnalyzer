//! UI-1 / H-1: the signal of SA's Harmonics window `(q)` — the selection raised to the power
//! N relative to a carrier — and the mapping of a line measured in it back to the carrier.

use sa_analysis::involution::{self, carrier_of_line};
use sa_analysis::measure;
use sa_core::{Selection, Signal, SignalKind};
use sa_dsp::involution::Normalize;
use sa_dsp::no_progress;
use sa_gen::{Constellation, Pulse, ShapedParams};

const SR: f64 = 8000.0;
const FC: f64 = 1800.37;

fn qpsk() -> Signal {
    let p = ShapedParams {
        constellation: Constellation::Qpsk,
        pulse: Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: FC,
        baud: 1200.0,
        len: 80_000,
        amp: 0.3,
        complex: false,
        seed: 7,
    };
    Signal::new(sa_gen::add_awgn(&sa_gen::shaped(&p), 25.0, 8), SR, "q")
}

#[test]
fn line_of_the_carrier_maps_back() {
    let s = qpsk();
    let sel = Selection::default().with_freq(1000.0, 2600.0);
    // A carrier guess 12 Hz off: the X^4 line sits at 4·(FC − guess) ≈ +1.48 Hz·4.
    let guess = FC - 12.0;
    let q = involution::involution_signal(&s, &sel, 4, guess, Normalize::Magnitude, &no_progress)
        .unwrap();
    assert_eq!(q.signal.info.kind, SignalKind::Complex);
    assert_eq!(q.n, 4);
    assert!((q.signal.info.sample_rate - 1.25 * 4.0 * 1600.0).abs() < 1.0);
    // Measurement of Freq of the line in the (q) window: H markers around 4·12 = 48 Hz.
    let qsel = Selection::default().with_freq(20.0, 80.0);
    let m = measure::measure_freq(&q.signal, &qsel, &no_progress).unwrap();
    assert!((m.line.freq - 48.0).abs() < 0.05, "{}", m.line.freq);
    let fc = q.carrier_of(m.line.freq);
    assert!((fc - FC).abs() < 0.01, "{fc}");
}

/// A carrier far from the band centre: the rate grows so the lines do not wrap.
#[test]
fn off_centre_carrier_does_not_wrap() {
    let s = qpsk();
    let sel = Selection::default().with_freq(1000.0, 2600.0);
    let guess = 1500.0; // 300 Hz below the centre, |d| > B/8
    let q = involution::involution_signal(&s, &sel, 4, guess, Normalize::Magnitude, &no_progress)
        .unwrap();
    let want = 4.0 * (FC - guess);
    assert!(
        q.signal.info.sample_rate / 2.0 > want + 2400.0,
        "{}",
        q.signal.info.sample_rate
    );
    let qsel = Selection::default().with_freq(want - 30.0, want + 30.0);
    let m = measure::measure_freq(&q.signal, &qsel, &no_progress).unwrap();
    let fc = q.carrier_of(m.line.freq);
    assert!((fc - FC).abs() < 0.01, "{fc}");
}

#[test]
fn carrier_of_line_is_the_inverse_mapping() {
    assert_eq!(carrier_of_line(1745.0, 8, 2854.0), 1745.0 + 2854.0 / 8.0);
    assert_eq!(carrier_of_line(1000.0, 2, -100.0), 950.0);
    // N = 0 is treated as 1.
    assert_eq!(carrier_of_line(10.0, 0, 5.0), 15.0);
}

#[test]
fn rejects_bad_input_and_cancels() {
    let s = qpsk();
    let sel = Selection::default().with_freq(1000.0, 2600.0);
    assert!(
        involution::involution_signal(&s, &sel, 2, f64::NAN, Normalize::Magnitude, &no_progress)
            .is_err()
    );
    let short = Signal::new(vec![0.0f32; 100].into(), SR, "s");
    assert!(
        involution::involution_signal(
            &short,
            &Selection::default(),
            2,
            100.0,
            Normalize::Magnitude,
            &no_progress
        )
        .is_err()
    );
    let stop = |_: f32| std::ops::ControlFlow::Break(());
    assert!(matches!(
        involution::involution_signal(&s, &sel, 2, FC, Normalize::Magnitude, &stop),
        Err(sa_analysis::OpError::Cancelled)
    ));
}
