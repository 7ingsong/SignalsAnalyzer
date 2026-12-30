//! M3 tester, Measurement of Freq: the zoom path on long records, release only
//! (`scripts/test.sh slow`; moved from `m3t_freq.rs`, where it was skipped in debug builds).

use sa_analysis::measure;
use sa_core::{Samples, Selection, Signal};
use sa_dsp::no_progress;

#[test]
fn c3_zoom_path_long_records() {
    if cfg!(debug_assertions) {
        println!("skipped in debug (run with --release)");
        return;
    }
    // 10 min @ 48 kHz real, tone at −20 dB full-band SNR.
    let sr = 48_000.0;
    let n = 600 * 48_000;
    let f = 1234.5678;
    let x = sa_gen::add_awgn(&sa_gen::tone(sr, n, f, 0.3, 0.0), -20.0, 9);
    let s = Signal::new(x, sr, "long");
    let t = std::time::Instant::now();
    let m = measure::measure_freq(
        &s,
        &Selection::default().with_freq(1200.0, 1300.0),
        &no_progress,
    )
    .unwrap();
    println!(
        "10 min @ 48 kHz: {:.7} Hz (err {:+.2e}) ±{:.1e}, SNR {:.1} dB, decimation {}, used {} samples / {:.1} s, {:.2} s",
        m.line.freq,
        m.line.freq - f,
        m.line.uncertainty_hz,
        m.line.snr_db,
        m.line.decimation,
        m.line.samples_used,
        m.line.duration_s,
        t.elapsed().as_secs_f64()
    );
    assert!(m.line.decimation > 1);
    assert!((m.line.freq - f).abs() < 1e-3, "{:?}", m.line);
    assert!(
        (m.line.freq - f).abs() < 4.0 * m.line.uncertainty_hz,
        "{:?}",
        m.line
    );
    assert!(
        m.line.duration_s > 500.0,
        "zoom should keep the whole duration: {:?}",
        m.line
    );
    drop(s);
    // 20 s @ 1 MS/s I/Q, tone at −123.456 kHz.
    let sr = 1e6;
    let n = 20_000_000;
    let f = -123_456.789;
    let x = sa_gen::add_awgn(&sa_gen::complex_tone(sr, n, f, 0.3), -10.0, 10);
    let s = Signal::new(x, sr, "iq");
    let t = std::time::Instant::now();
    let m = measure::measure_freq(
        &s,
        &Selection::default().with_freq(-124_000.0, -123_000.0),
        &no_progress,
    )
    .unwrap();
    println!(
        "20 s @ 1 MS/s IQ: {:.6} Hz (err {:+.2e}) ±{:.1e}, SNR {:.1} dB, decimation {}, {:.1} s used, {:.2} s",
        m.line.freq,
        m.line.freq - f,
        m.line.uncertainty_hz,
        m.line.snr_db,
        m.line.decimation,
        m.line.duration_s,
        t.elapsed().as_secs_f64()
    );
    assert!(m.line.decimation > 1);
    assert!((m.line.freq - f).abs() < 1e-3, "{:?}", m.line);
    // Edge: band touching the selection start/end and a 16-sample fragment.
    let short = Signal::new(Samples::Real(vec![0.1f32; 15].into()), 8000.0, "s");
    assert!(measure::measure_freq(&short, &Selection::default(), &no_progress).is_err());
}
