//! Tester, T-24 "Shift & resample to H band" (`OpKind::ShiftResampleBand`,
//! `sa_dsp::resample::band_to_full`) and the resample level band (levels::level_band_chain).
//!
//! Ground truth: tones with known frequency / amplitude. The output frequency is measured
//! independently of the product's Measurement of Freq (phase slope of an f64 single-bin
//! correlation between the first and last third of the record) and also with
//! `measure::measure_freq`; targets: Measurement of Freq 0.1 Hz (we expect ≪ 0.01 Hz on
//! clean tones), amplitude in band ±1 %, SR exactly ⌈Δf⌉ (I/Q) / 2·⌈Δf⌉ (real).

use sa_analysis::{OpError, OpKind, Operation, measure};
use sa_core::{Complex32, Samples, Selection, Signal, SignalKind, SignalParams};
use sa_dsp::no_progress;
use std::f64::consts::TAU;

use sa_dsp::fir::C64;

fn real_tones(sr: f64, len: usize, tones: &[(f64, f64)]) -> Signal {
    let x: Vec<f32> = (0..len)
        .map(|i| {
            tones
                .iter()
                .map(|&(f, a)| a * (TAU * (f * i as f64 / sr).fract()).cos())
                .sum::<f64>() as f32
        })
        .collect();
    Signal::new(Samples::from(x), sr, "real")
}

fn iq_tones(sr: f64, len: usize, tones: &[(f64, f64)]) -> Signal {
    let x: Vec<Complex32> = (0..len)
        .map(|i| {
            let z: C64 = tones
                .iter()
                .map(|&(f, a)| C64::from_polar(a, TAU * (f * i as f64 / sr).fract()))
                .sum();
            Complex32::new(z.re as f32, z.im as f32)
        })
        .collect();
    Signal::new(Samples::from(x), sr, "iq")
}

fn at(x: &Samples, k: usize) -> C64 {
    match x {
        Samples::Real(v) => C64::new(f64::from(v[k]), 0.0),
        Samples::Complex(v) => C64::new(f64::from(v[k].re), f64::from(v[k].im)),
    }
}

/// Correlation of `x[a..b]` with `e^{j2πfk/sr}` (normalized by the length; ×2 for real).
fn corr(x: &Samples, sr: f64, f: f64, a: usize, b: usize) -> C64 {
    let mut acc = C64::new(0.0, 0.0);
    for k in a..b {
        acc += at(x, k) * C64::from_polar(1.0, -TAU * (f * k as f64 / sr).fract());
    }
    let s = if matches!(x, Samples::Real(_)) {
        2.0
    } else {
        1.0
    };
    acc * (s / (b - a) as f64)
}

/// Fine frequency and amplitude of the tone near `f` (phase slope between the first and
/// last third, ignoring 5 % at each end for the filter transients).
fn tone(x: &Samples, sr: f64, f: f64) -> (f64, f64) {
    let n = x.len();
    let e = n / 20;
    let w = (n - 2 * e) / 3;
    let (a1, a2) = (e, n - e - w);
    let c1 = corr(x, sr, f, a1, a1 + w);
    let c2 = corr(x, sr, f, a2, a2 + w);
    let dphi = (c2 * c1.conj()).arg();
    let dt = (a2 - a1) as f64 / sr;
    (f + dphi / (TAU * dt), 0.5 * (c1.norm() + c2.norm()))
}

fn rms(x: &Samples) -> f64 {
    let n = x.len();
    let (a, b) = (n / 20, n - n / 20);
    let e: f64 = (a..b).map(|k| at(x, k).norm_sqr()).sum();
    (e / (b - a) as f64).sqrt()
}

fn apply(sig: &Signal, band: (f64, f64)) -> Result<sa_analysis::Derived, OpError> {
    Operation::new(OpKind::ShiftResampleBand).apply(
        sig,
        &Selection::default().with_freq(band.0, band.1),
        &SignalParams::default(),
        &no_progress,
    )
}

/// Golden: real and I/Q tones in band, positive and negative bands, band straddling 0 Hz,
/// fractional band width; expected output frequency `f − f1` (real) or `f − f1 − SR/2` (I/Q).
#[test]
fn golden_tone_mapping() {
    struct Case {
        what: &'static str,
        sig: Signal,
        band: (f64, f64),
        f: f64,
        a: f64,
        sr_out: f64,
        f_out: f64,
    }
    let len_s = 4.0;
    let cases = vec![
        Case {
            what: "real 8k, 1500..2100, tone 1737.25",
            sig: real_tones(
                8000.0,
                (8000.0 * len_s) as usize,
                &[(1737.25, 0.5), (1000.0, 0.3), (2600.0, 0.3)],
            ),
            band: (1500.0, 2100.0),
            f: 1737.25,
            a: 0.5,
            sr_out: 1200.0,
            f_out: 237.25,
        },
        Case {
            what: "real 8k, fractional 1500..2100.4",
            sig: real_tones(8000.0, (8000.0 * len_s) as usize, &[(1911.11, 0.5)]),
            band: (1500.0, 2100.4),
            f: 1911.11,
            a: 0.5,
            sr_out: 1202.0,
            f_out: 411.11,
        },
        Case {
            what: "real 44.1k, 10000..13000, tone 12345.678",
            sig: real_tones(
                44100.0,
                (44100.0 * len_s) as usize,
                &[(12345.678, 0.4), (9000.0, 0.4)],
            ),
            band: (10000.0, 13000.0),
            f: 12345.678,
            a: 0.4,
            sr_out: 6000.0,
            f_out: 2345.678,
        },
        Case {
            what: "I/Q 48k, 4000..7000, tone 5123.5",
            sig: iq_tones(
                48000.0,
                (48000.0 * len_s) as usize,
                &[(5123.5, 0.5), (-5123.5, 0.3), (8000.0, 0.3)],
            ),
            band: (4000.0, 7000.0),
            f: 5123.5,
            a: 0.5,
            sr_out: 3000.0,
            f_out: -376.5,
        },
        Case {
            what: "I/Q 48k negative band -4000..-2000, tone -3210.7",
            sig: iq_tones(
                48000.0,
                (48000.0 * len_s) as usize,
                &[(-3210.7, 0.5), (3210.7, 0.5)],
            ),
            band: (-4000.0, -2000.0),
            f: -3210.7,
            a: 0.5,
            sr_out: 2000.0,
            f_out: -210.7,
        },
        Case {
            what: "I/Q 48k band straddling 0, -1000..1000, tone -300.3",
            sig: iq_tones(
                48000.0,
                (48000.0 * len_s) as usize,
                &[(-300.3, 0.5), (1500.0, 0.5)],
            ),
            band: (-1000.0, 1000.0),
            f: -300.3,
            a: 0.5,
            sr_out: 2000.0,
            f_out: -300.3,
        },
        Case {
            what: "I/Q 48k asymmetric -1500..500, tone 123.4",
            sig: iq_tones(48000.0, (48000.0 * len_s) as usize, &[(123.4, 0.5)]),
            band: (-1500.0, 500.0),
            f: 123.4,
            a: 0.5,
            sr_out: 2000.0,
            f_out: 123.4 + 1500.0 - 1000.0,
        },
    ];
    for c in cases {
        let d = apply(&c.sig, c.band).unwrap_or_else(|e| panic!("{}: {e:?}", c.what));
        let y = &d.signal.samples;
        let sr = d.signal.info.sample_rate;
        assert_eq!(sr, c.sr_out, "{}: SR", c.what);
        assert_eq!(d.signal.info.kind, c.sig.info.kind, "{}: kind", c.what);
        let expect_len =
            sa_dsp::resample::resampled_len(c.sig.info.len, c.sig.info.sample_rate, c.sr_out);
        assert_eq!(y.len(), expect_len, "{}: length", c.what);
        let (f, a) = tone(y, sr, c.f_out);
        eprintln!(
            "{}: SR {sr}, tone {f:.6} Hz (want {}, err {:.2e}), amp {a:.5} (want {}), rms {:.5}",
            c.what,
            c.f_out,
            f - c.f_out,
            c.a,
            rms(y)
        );
        assert!(
            (f - c.f_out).abs() < 0.01,
            "{}: tone at {f}, want {}",
            c.what,
            c.f_out
        );
        assert!(
            (a / c.a - 1.0).abs() < 0.01,
            "{}: amplitude {a}, want {}",
            c.what,
            c.a
        );
        // Everything else (out-of-band tones, mirror images) removed: total power = tone's.
        let p_tone = if c.sig.info.kind == SignalKind::Real {
            c.a * c.a / 2.0
        } else {
            c.a * c.a
        };
        let p = rms(y).powi(2);
        assert!(
            (p / p_tone - 1.0).abs() < 0.02,
            "{}: power {p} vs tone {p_tone} (out-of-band leak)",
            c.what
        );
        // The product's Measurement of Freq agrees (target 0.1 Hz).
        let m = measure::measure_freq(
            &d.signal,
            &Selection::default().with_freq(c.f_out - 20.0, c.f_out + 20.0),
            &no_progress,
        )
        .unwrap();
        assert!(
            (m.line.freq - c.f_out).abs() < 0.1,
            "{}: Measurement of Freq {}",
            c.what,
            m.line.freq
        );
        // Back-mapping: original = f_out + f1 (+ SR/2 for I/Q).
        let back = f
            + c.band.0
            + if c.sig.info.kind == SignalKind::Complex {
                sr / 2.0
            } else {
                0.0
            };
        assert!((back - c.f).abs() < 0.01, "{}: back {back}", c.what);
    }
}

/// The band covering the whole spectrum is (almost) a no-op: real 0..sr/2 → same SR, tone
/// in place; I/Q −sr/2..sr/2 → same SR, tone in place. Amplitude kept.
#[test]
fn whole_spectrum_band_is_identity_like() {
    let r = real_tones(8000.0, 32_000, &[(1234.5, 0.5)]);
    let d = apply(&r, (0.0, 4000.0)).unwrap();
    assert_eq!(d.signal.info.sample_rate, 8000.0);
    assert_eq!(d.signal.info.len, 32_000);
    let (f, a) = tone(&d.signal.samples, 8000.0, 1234.5);
    eprintln!("real whole band: {f} {a}");
    assert!(
        (f - 1234.5).abs() < 0.01 && (a - 0.5).abs() < 0.005,
        "{f} {a}"
    );
    // H markers beyond the axis are clamped to it (same result).
    let d2 = apply(&r, (-500.0, 9000.0)).unwrap();
    assert_eq!(d2.signal.info.sample_rate, 8000.0);

    let c = iq_tones(48000.0, 96_000, &[(-7777.7, 0.5), (3000.0, 0.25)]);
    let d = apply(&c, (-24000.0, 24000.0)).unwrap();
    assert_eq!(d.signal.info.sample_rate, 48000.0);
    assert_eq!(d.signal.info.kind, SignalKind::Complex);
    for (ft, at_) in [(-7777.7, 0.5), (3000.0, 0.25)] {
        let (f, a) = tone(&d.signal.samples, 48000.0, ft);
        eprintln!("I/Q whole band: {ft} → {f} {a}");
        assert!(
            (f - ft).abs() < 0.01 && (a / at_ - 1.0).abs() < 0.01,
            "{ft}: {f} {a}"
        );
    }
    // Sample-by-sample (away from the ends): the complex whole-band result ≈ the input
    // (the resampler's passband is 98 % of Nyquist; both tones are well inside).
    let (x, y) = (&c.samples, &d.signal.samples);
    let n = x.len();
    let mut err = 0.0f64;
    for k in n / 10..n - n / 10 {
        err = err.max((at(x, k) - at(y, k)).norm());
    }
    eprintln!("I/Q whole band max |x - y| = {err:.2e}");
    assert!(err < 5e-3, "I/Q whole-band max error {err}");
}

/// Edge cases: no H band, empty band, band too narrow (MIN_BAND_RESULT), a band at the
/// very bottom / top edge of a real signal, a very short record, silence, cancellation.
#[test]
fn edge_cases() {
    let op = Operation::new(OpKind::ShiftResampleBand);
    let r = real_tones(8000.0, 16_000, &[(1000.0, 0.5)]);
    assert!(
        op.check(&r, &Selection::default()).is_err(),
        "needs H markers"
    );
    // Band entirely above Nyquist of a real signal → empty after clamping.
    let e = op.check(&r, &Selection::default().with_freq(5000.0, 6000.0));
    assert!(e.is_err(), "band above Nyquist accepted");
    // Too narrow for a 2 s record (2 Hz → 4..8 samples).
    let e = op
        .check(&r, &Selection::default().with_freq(1000.0, 1002.0))
        .unwrap_err();
    assert!(e.contains("too narrow"), "{e}");
    // Exactly at the limit: 64 samples real (SR 2·16 = 32 Hz over 2 s) is accepted.
    assert!(
        op.check(&r, &Selection::default().with_freq(1000.0, 1016.0))
            .is_ok()
    );
    // Real band at DC (0..300): a tone at 100 Hz lands at 100 Hz, SR 600.
    let lo = real_tones(8000.0, 32_000, &[(100.0, 0.5), (1000.0, 0.5)]);
    let d = apply(&lo, (0.0, 300.0)).unwrap();
    let (f, a) = tone(&d.signal.samples, 600.0, 100.0);
    assert!(
        (f - 100.0).abs() < 0.01 && (a - 0.5).abs() < 0.005,
        "DC band {f} {a}"
    );
    // Real band at Nyquist (3700..4000): tone 3850 → 150 at SR 600.
    let hi = real_tones(8000.0, 32_000, &[(3850.0, 0.5), (3000.0, 0.5)]);
    let d = apply(&hi, (3700.0, 4000.0)).unwrap();
    let (f, a) = tone(&d.signal.samples, 600.0, 150.0);
    assert!(
        (f - 150.0).abs() < 0.01 && (a - 0.5).abs() < 0.005,
        "Nyquist band {f} {a}"
    );
    // Very short record: 256 samples at 8 kHz, band 0..4000 (no narrowing) works and keeps
    // the length; silence stays silence (finite, zero).
    let short = real_tones(8000.0, 256, &[(1000.0, 0.5)]);
    let d = apply(&short, (0.0, 4000.0)).unwrap();
    assert_eq!(d.signal.info.len, 256);
    let z = Signal::new(Samples::from(vec![0.0f32; 48_000]), 48_000.0, "zero");
    let d = apply(&z, (1000.0, 4000.0)).unwrap();
    match &d.signal.samples {
        Samples::Real(v) => assert!(v.iter().all(|s| *s == 0.0), "silence not kept"),
        _ => panic!("kind"),
    }
    // DC-only I/Q with a band away from 0 → (almost) nothing.
    let dc = Signal::new(
        Samples::from(vec![Complex32::new(0.5, 0.0); 48_000]),
        48_000.0,
        "dc",
    );
    let d = apply(&dc, (2000.0, 5000.0)).unwrap();
    assert!(
        rms(&d.signal.samples) < 1e-4,
        "DC leaked: {}",
        rms(&d.signal.samples)
    );
    // Cancellation mid-job.
    let big = iq_tones(48_000.0, 480_000, &[(1000.0, 0.5)]);
    let calls = std::sync::atomic::AtomicUsize::new(0);
    let stop = |p: f32| {
        calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if p > 0.05 {
            std::ops::ControlFlow::Break(())
        } else {
            std::ops::ControlFlow::Continue(())
        }
    };
    let r = op.apply(
        &big,
        &Selection::default().with_freq(0.0, 3000.0),
        &SignalParams::default(),
        &stop,
    );
    assert_eq!(r.unwrap_err(), OpError::Cancelled);
}

/// V markers do not limit the operation (the whole record is processed, as the docs say
/// for "the band fills the axis"); the time base is unchanged: a tone burst starting at
/// 1.000 s starts at 1.000 s of the result.
#[test]
fn time_base_kept() {
    let sr = 8000.0;
    let x: Vec<f32> = (0..32_000)
        .map(|i| {
            if i >= 8000 {
                (0.5 * (TAU * 1800.0 * i as f64 / sr).cos()) as f32
            } else {
                0.0
            }
        })
        .collect();
    let s = Signal::new(Samples::from(x), sr, "burst");
    let d = apply(&s, (1500.0, 2100.0)).unwrap();
    let y = d.signal.samples.as_real().unwrap();
    let sr2 = d.signal.info.sample_rate;
    // First sample above half amplitude.
    let k = y.iter().position(|v| v.abs() > 0.25).unwrap();
    let t = k as f64 / sr2;
    eprintln!("burst onset at {t:.4} s");
    assert!((t - 1.0).abs() < 0.01, "onset {t}");
}

/// Long I/Q record (10 min at 48 kHz, 28.8 M samples): the tone's frequency stays exact
/// (phase of the result against the ideal phasor drifts < 0.05 rad over 10 min, i.e. the
/// frequency error < 1.4e-5 Hz) and the amplitude stays flat start to end.
#[test]
fn long_iq_record_phase_precision() {
    let sr = 48_000.0;
    let len = 600 * 48_000;
    let f0 = 5123.456789;
    let x: Vec<Complex32> = (0..len)
        .map(|i| {
            let z = C64::from_polar(0.5, TAU * (f0 * i as f64 / sr).fract());
            Complex32::new(z.re as f32, z.im as f32)
        })
        .collect();
    let s = Signal::new(Samples::from(x), sr, "long");
    let t0 = std::time::Instant::now();
    let d = apply(&s, (4000.0, 7000.0)).unwrap();
    let el = t0.elapsed();
    drop(s);
    let y = &d.signal.samples;
    let sr2 = d.signal.info.sample_rate;
    assert_eq!(sr2, 3000.0);
    assert_eq!(y.len(), 600 * 3000);
    let f_out = f0 - 4000.0 - 1500.0;
    // Residual phase on 1 s windows at 5 s, 300 s and 595 s.
    let ph = |t: f64| {
        let a = (t * sr2) as usize;
        corr(y, sr2, f_out, a, a + 3000)
    };
    let (c0, c1, c2) = (ph(5.0), ph(300.0), ph(594.0));
    let (p0, p1, p2) = (c0.arg(), c1.arg(), c2.arg());
    let drift = ((c2 * c0.conj()).arg())
        .abs()
        .max(((c1 * c0.conj()).arg()).abs());
    let (f_meas, _) = tone(y, sr2, f_out);
    eprintln!(
        "10 min I/Q: {:.1} s; phase {p0:.5} {p1:.5} {p2:.5} rad, drift {drift:.2e} rad, \
         amplitude {:.5} {:.5} {:.5}, f {f_meas:.8} (want {f_out:.8}, err {:.2e} Hz)",
        el.as_secs_f64(),
        c0.norm(),
        c1.norm(),
        c2.norm(),
        f_meas - f_out
    );
    assert!(drift < 0.05, "phase drift {drift} rad over 10 min");
    assert!(
        (f_meas - f_out).abs() < 1e-4,
        "frequency {f_meas} vs {f_out}"
    );
    for c in [c0, c1, c2] {
        assert!((c.norm() - 0.5).abs() < 0.005, "amplitude {}", c.norm());
    }
}

/// Chain Resample (8 kHz → 48 kHz, up) → Copy: the copy inherits the level band ±4 kHz
/// (levels::level_band_chain over the real records the operations produce), Shift moves
/// it; Shift & resample (fills the axis) does not take it.
#[test]
fn level_band_chain_from_real_records() {
    use sa_analysis::levels::level_band_chain;
    let sig = real_tones(8000.0, 24_000, &[(1800.0, 0.3)]);
    let mut up = Operation::new(OpKind::Resample);
    up.params.sr = Some(48_000.0);
    let d_up = up
        .apply(
            &sig,
            &Selection::default(),
            &SignalParams::default(),
            &no_progress,
        )
        .unwrap();
    let mut copy = Operation::new(OpKind::Copy);
    copy.params = Default::default();
    let d_copy = copy
        .apply(
            &d_up.signal,
            &Selection::default().with_time(10_000, 60_000),
            &d_up.params,
            &no_progress,
        )
        .unwrap();
    assert_eq!(d_copy.signal.info.sample_rate, 48_000.0);
    let chain = level_band_chain([&d_up.record, &d_copy.record]);
    assert_eq!(chain, Some((-4000.0, 4000.0)), "copy of up-sampled record");
    let d_sr = apply(&d_copy.signal, (1500.0, 2100.0)).unwrap();
    assert_eq!(
        level_band_chain([&d_up.record, &d_copy.record, &d_sr.record]),
        None,
        "shift & resample fills the axis"
    );
    // Copy of a down-sampled record: no level band.
    let mut down = Operation::new(OpKind::Resample);
    down.params.sr = Some(4000.0);
    let d_dn = down
        .apply(
            &sig,
            &Selection::default(),
            &SignalParams::default(),
            &no_progress,
        )
        .unwrap();
    assert_eq!(level_band_chain([&d_dn.record]), None);
}

/// Long records with a **fractional** resampling ratio (the polyphase phase accumulates):
/// I/Q 48 kHz → band 4000..7000.5 (SR 3001), real 44.1 kHz → band 1000..3000.3 (SR 4002),
/// 10 min each. The tone frequency stays exact to 1e-4 Hz and the phase drift < 0.05 rad.
#[test]
fn long_records_fractional_ratio() {
    for complex in [true, false] {
        let (sr, band, f0) = if complex {
            (48_000.0, (4000.0, 7000.5), 5123.456789)
        } else {
            (44_100.0, (1000.0, 3000.3), 2222.22222)
        };
        let len = (600.0 * sr) as usize;
        let s = if complex {
            let x: Vec<Complex32> = (0..len)
                .map(|i| {
                    let z = C64::from_polar(0.5, TAU * (f0 * i as f64 / sr).fract());
                    Complex32::new(z.re as f32, z.im as f32)
                })
                .collect();
            Signal::new(Samples::from(x), sr, "long")
        } else {
            let x: Vec<f32> = (0..len)
                .map(|i| (0.5 * (TAU * (f0 * i as f64 / sr).fract()).cos()) as f32)
                .collect();
            Signal::new(Samples::from(x), sr, "long")
        };
        let t0 = std::time::Instant::now();
        let d = apply(&s, band).unwrap();
        let el = t0.elapsed();
        drop(s);
        let y = &d.signal.samples;
        let sr2 = d.signal.info.sample_rate;
        let want_sr = if complex { 3001.0 } else { 4002.0 };
        assert_eq!(sr2, want_sr);
        let f_out = if complex {
            f0 - band.0 - sr2 / 2.0
        } else {
            f0 - band.0
        };
        let w = sr2 as usize;
        let ph = |t: f64| {
            let a = (t * sr2) as usize;
            corr(y, sr2, f_out, a, a + w)
        };
        let (c0, c1, c2) = (ph(5.0), ph(300.0), ph(594.0));
        let drift = ((c2 * c0.conj()).arg())
            .abs()
            .max(((c1 * c0.conj()).arg()).abs());
        let (f_meas, _) = tone(y, sr2, f_out);
        eprintln!(
            "10 min complex {complex}: {:.1} s, SR {sr2}, len {}, drift {drift:.2e} rad, amp \
             {:.5} {:.5} {:.5}, f {f_meas:.8} (want {f_out:.8}, err {:.2e} Hz)",
            el.as_secs_f64(),
            y.len(),
            c0.norm(),
            c1.norm(),
            c2.norm(),
            f_meas - f_out
        );
        assert!(drift < 0.05, "complex {complex}: phase drift {drift} rad");
        assert!(
            (f_meas - f_out).abs() < 1e-4,
            "complex {complex}: {f_meas} vs {f_out}"
        );
        for c in [c0, c1, c2] {
            assert!(
                (c.norm() - 0.5).abs() < 0.005,
                "complex {complex}: amplitude {}",
                c.norm()
            );
        }
    }
}
