//! U-24 tester (GitHub issues #17, #18): the WaveForm RRC filter as the `rrc` operation —
//! golden SNR gain and symbol decisions on RRC-shaped PSK from `sa-gen` at several sample
//! rates / Br / α / SNR, real and I/Q; the parameter checks at their boundaries; replay of the
//! recorded parameters; short signals; the refusal boundary.

use sa_analysis::{OpKind, Operation};
use sa_core::{ParamSource, Samples, Selection, Signal, SignalParams};
use sa_dsp::no_progress;

fn shaped(
    sr: f64,
    br: f64,
    alpha: f64,
    len: usize,
    complex: bool,
    seed: u64,
) -> (Samples, Vec<(f64, f64)>) {
    let p = sa_gen::ShapedParams {
        constellation: if complex {
            sa_gen::Constellation::Qpsk
        } else {
            sa_gen::Constellation::Bpsk
        },
        pulse: sa_gen::Pulse::Rrc { alpha, span: 16 },
        sample_rate: sr,
        carrier: 0.0,
        baud: br,
        len,
        amp: 1.0,
        complex,
        seed,
    };
    let syms = sa_gen::shaped_symbols(&p)
        .into_iter()
        .map(|s| p.constellation.point(s))
        .collect();
    (sa_gen::shaped(&p), syms)
}

fn rrc(br: Option<f64>, alpha: Option<f64>) -> Operation {
    let mut op = Operation::new(OpKind::Rrc);
    op.params.br = br;
    op.params.rrc = alpha;
    op
}

fn run(op: &Operation, x: &Samples, sr: f64) -> Samples {
    op.apply(
        &Signal::new(x.clone(), sr, "x"),
        &Selection::default(),
        &SignalParams::default(),
        &no_progress,
    )
    .unwrap()
    .signal
    .samples
}

fn iq(x: &Samples, i: usize) -> (f64, f64) {
    match x {
        Samples::Real(v) => (f64::from(v[i]), 0.0),
        Samples::Complex(v) => (f64::from(v[i].re), f64::from(v[i].im)),
    }
}

/// Golden: RRC-shaped PSK in white noise (SNR per sample 0 / 10 / 20 dB) through the op: the
/// SNR improves by about 10·log10(SR/Br) (the noise outside the signal's band is removed), and
/// sign decisions at the symbol instants (k + ½)·SR/Br (no time shift) are error-free from
/// 10 dB on. Real BPSK and I/Q QPSK, integer and fractional samples per symbol.
#[test]
fn rrc_op_golden_snr_gain_and_decisions() {
    let cases = [
        (8000.0, 400.0, 0.35),
        (48_000.0, 9600.0, 0.5),
        (22_050.0, 1200.0, 0.25),
        (1e6, 125e3, 0.2),
    ];
    for (sr, br, alpha) in cases {
        let sps: f64 = sr / br;
        let len = (800.0 * sps) as usize;
        for complex in [false, true] {
            let (clean, syms) = shaped(sr, br, alpha, len, complex, 17);
            let op = rrc(Some(br), Some(alpha));
            let yc = run(&op, &clean, sr);
            assert_eq!(yc.len(), len);
            assert_eq!(matches!(yc, Samples::Complex(_)), complex);
            for snr_in in [0.0, 10.0, 20.0] {
                let noisy = sa_gen::add_awgn(&clean, snr_in, 5);
                let yn = run(&op, &noisy, sr);
                let edge = (20.0 * sps) as usize;
                let snr = |s: &Samples, t: &Samples| {
                    let (mut ps, mut pn) = (0.0, 0.0);
                    for i in edge..len - edge {
                        let (a, b) = (iq(s, i), iq(t, i));
                        ps += a.0 * a.0 + a.1 * a.1;
                        pn += (b.0 - a.0).powi(2) + (b.1 - a.1).powi(2);
                    }
                    10.0 * (ps / pn).log10()
                };
                let gain = snr(&yc, &yn) - snr(&clean, &noisy);
                let ideal = 10.0 * sps.log10();
                // Decisions at the symbol instants (linear interpolation for fractional sps).
                let mut errors = 0;
                let mut count = 0;
                for (k, a) in syms.iter().enumerate() {
                    let t = (k as f64 + 0.5) * sps;
                    let i = t.floor() as usize;
                    if i < edge || i + 1 >= len - edge {
                        continue;
                    }
                    let f = t - i as f64;
                    let (p, q) = (iq(&yn, i), iq(&yn, i + 1));
                    let v = (p.0 * (1.0 - f) + q.0 * f, p.1 * (1.0 - f) + q.1 * f);
                    count += 1;
                    if v.0.signum() != a.0.signum() || (complex && v.1.signum() != a.1.signum()) {
                        errors += 1;
                    }
                }
                eprintln!(
                    "U-24 op rrc sr {sr} br {br} α {alpha} {} SNR {snr_in} dB: gain {gain:.2} dB \
                     (10·log10 sps = {ideal:.2}), errors {errors}/{count}",
                    if complex { "I/Q" } else { "real" }
                );
                assert!(gain > ideal - 2.0, "gain {gain:.2} dB < {ideal:.2} − 2");
                if snr_in >= 10.0 {
                    assert_eq!(errors, 0, "decision errors at SNR {snr_in}");
                }
            }
        }
    }
}

/// Parameter checks at their boundaries: Br in (0, SR/2], α in [0.05, 1], non-finite values
/// refused with a message, never a panic.
#[test]
fn rrc_op_check_boundaries() {
    let sr = 8000.0;
    let s = Signal::new(Samples::from(vec![0.1f32; 4000]), sr, "x");
    let none = Selection::default();
    let ok = |br: Option<f64>, a: Option<f64>| rrc(br, a).check(&s, &none);
    assert!(ok(Some(4000.0), Some(0.05)).is_ok(), "Br = SR/2");
    assert!(ok(Some(4000.0), Some(1.0)).is_ok());
    assert!(ok(Some(4000.001), None).is_err());
    assert!(ok(Some(-400.0), None).is_err());
    assert!(ok(Some(f64::NAN), None).is_err());
    assert!(ok(Some(f64::INFINITY), None).is_err());
    assert!(ok(Some(400.0), Some(0.0499)).is_err());
    assert!(ok(Some(400.0), Some(1.0001)).is_err());
    assert!(ok(Some(400.0), Some(f64::NAN)).is_err());
    let e = ok(Some(400.0), Some(-1.0)).unwrap_err();
    assert!(e.contains("0.05"), "{e}");
    // Br and α from the CLI-style parser; unknown / bad values are errors, not panics.
    let parsed = Operation::parse(
        "rrc",
        &[
            ("br".into(), "1200".into()),
            ("alpha".into(), "0.25".into()),
        ],
    )
    .unwrap();
    assert_eq!(
        (parsed.params.br, parsed.params.rrc),
        (Some(1200.0), Some(0.25))
    );
    assert!(Operation::parse("rrc", &[("br".into(), "abc".into())]).is_err());
    // The refusal boundary at other rates: SR/4096 is the lowest Br.
    for sr in [8000.0, 48_000.0, 2.4e6, 100e6] {
        let s = Signal::new(Samples::from(vec![0.0f32; 100]), sr, "x");
        let lo = sr / 4096.0;
        assert!(
            rrc(Some(lo), None).check(&s, &none).is_ok(),
            "sr {sr}: {lo} ok"
        );
        let e = rrc(Some(lo * 0.999), None).check(&s, &none).unwrap_err();
        assert!(
            e.contains("Br too low for this sample rate"),
            "sr {sr}: {e}"
        );
    }
}

/// The recorded parameters replay to the same result (sessions / Redo / `sa op rrc`), and the
/// defaults (document's Br, α 0.5) are what is recorded.
#[test]
fn rrc_op_record_replays_identically() {
    let sr = 44_100.0;
    let (x, _) = shaped(sr, 2400.0, 0.35, 30_000, true, 2);
    let x = sa_gen::add_awgn(&x, 5.0, 8);
    let s = Signal::new(x, sr, "x");
    let mut parent = SignalParams::default();
    parent.set_baud_rate(Some(2400.0), ParamSource::Adp);
    let d = rrc(None, None)
        .apply(&s, &Selection::default(), &parent, &no_progress)
        .unwrap();
    assert_eq!(d.record.params["br"], 2400.0);
    assert_eq!(d.record.params["rrc"], 0.5);
    let args: Vec<(String, String)> = d
        .record
        .params
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.clone(), v.to_string()))
        .collect();
    let again = Operation::parse("rrc", &args).unwrap();
    let d2 = again
        .apply(
            &s,
            &Selection::default(),
            &SignalParams::default(),
            &no_progress,
        )
        .unwrap();
    let (a, b) = (&d.signal.samples, &d2.signal.samples);
    assert_eq!(a.len(), b.len());
    for i in 0..a.len() {
        assert_eq!(iq(a, i), iq(b, i), "sample {i}");
    }
    // A time selection does not restrict the filter: the whole document is filtered (as ▶LPF).
    let d3 = rrc(Some(2400.0), Some(0.5))
        .apply(
            &s,
            &Selection::default().with_time(1000, 2000),
            &SignalParams::default(),
            &no_progress,
        )
        .unwrap();
    assert_eq!(d3.signal.info.len, s.info.len);
}

/// Very short documents (shorter than the filter) and an all-zero one: same length, finite.
#[test]
fn rrc_op_on_short_and_silent_signals() {
    for len in [1usize, 2, 5, 50] {
        let s = Signal::new(Samples::from(vec![1.0f32; len]), 8000.0, "x");
        match rrc(Some(400.0), Some(0.5)).apply(
            &s,
            &Selection::default(),
            &SignalParams::default(),
            &no_progress,
        ) {
            Ok(d) => {
                assert_eq!(d.signal.info.len, len);
                assert!((0..len).all(|i| iq(&d.signal.samples, i).0.is_finite()));
            }
            Err(e) => assert!(!e.to_string().is_empty(), "len {len}"),
        }
    }
    let s = Signal::new(Samples::from(vec![0.0f32; 5000]), 8000.0, "x");
    let y = run(&rrc(Some(400.0), Some(0.1)), &s.samples, 8000.0);
    assert!((0..5000).all(|i| iq(&y, i).0 == 0.0));
}

/// Reviewer's minor finding (reachable from `sa op rrc --param br=1e-300`): a Br so small
/// that SR/Br does not fit a usize overflows in `rrc_fits` (`2 * usize::MAX`) and panics in a
/// debug build instead of the "Br too low" message.
#[test]
#[ignore = "BUG: Operation::check of rrc with br=1e-300 panics (overflow in sa_dsp::fir::rrc_fits) instead of refusing"]
fn rrc_op_tiny_br_is_refused_not_a_panic() {
    let s = Signal::new(Samples::from(vec![0.1f32; 100]), 8000.0, "x");
    let r = std::panic::catch_unwind(|| rrc(Some(1e-300), None).check(&s, &Selection::default()));
    let r = r.expect("check panicked");
    let e = r.unwrap_err();
    assert!(e.contains("Br too low"), "{e}");
}
