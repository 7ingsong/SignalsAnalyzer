//! U-24 (GitHub issues #17, #18): the WaveForm RRC filter as an operation (`rrc`), the same
//! in the app (`▶RRC`), sessions / Redo and `sa op rrc`.

use sa_analysis::{OpKind, Operation};
use sa_core::{ParamSource, Samples, Selection, Signal, SignalParams};
use sa_dsp::no_progress;

const SR: f64 = 8000.0;

fn bpsk(complex: bool) -> Samples {
    sa_gen::shaped(&sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Bpsk,
        pulse: sa_gen::Pulse::Rrc {
            alpha: 0.35,
            span: 16,
        },
        sample_rate: SR,
        carrier: 0.0,
        baud: 400.0,
        len: 32_000,
        amp: 1.0,
        complex,
        seed: 3,
    })
}

fn rrc(br: Option<f64>, alpha: Option<f64>) -> Operation {
    let mut op = Operation::new(OpKind::Rrc);
    op.params.br = br;
    op.params.rrc = alpha;
    op
}

#[test]
fn rrc_op_names_params_and_checks() {
    assert_eq!(OpKind::parse("rrc"), Some(OpKind::Rrc));
    assert_eq!(OpKind::Rrc.name(), "rrc");
    assert_eq!(OpKind::Rrc.label(), "RRC");
    assert!(OpKind::ANALYSIS.contains(&OpKind::Rrc));
    // `br=` and `alpha=` (alias of `rrc=`) as in the CLI.
    let mut op = Operation::new(OpKind::Rrc);
    op.params.set("br", "1200").unwrap();
    op.params.set("alpha", "0.35").unwrap();
    assert_eq!((op.params.br, op.params.rrc), (Some(1200.0), Some(0.35)));
    let s = Signal::new(bpsk(false), SR, "b.wav");
    let none = Selection::default();
    assert!(rrc(Some(400.0), Some(0.5)).check(&s, &none).is_ok());
    // Br above SR/2 (fewer than 2 samples per symbol) and α outside 0.05…1 are refused.
    assert!(rrc(Some(4001.0), None).check(&s, &none).is_err());
    assert!(rrc(Some(0.0), None).check(&s, &none).is_err());
    assert!(rrc(Some(400.0), Some(0.01)).check(&s, &none).is_err());
    assert!(rrc(Some(400.0), Some(1.5)).check(&s, &none).is_err());
    // Without a Br (neither the field nor the document): a clear error.
    let e = rrc(None, None)
        .apply(&s, &none, &SignalParams::default(), &no_progress)
        .unwrap_err();
    assert!(e.to_string().contains("Br"), "{e}");
}

/// The result: same length and rate, `RRC … Bd α …` label, effective Br / α recorded (the
/// document's Br and the default α 0.5 when not given), Br / carrier / Hz scale propagated.
#[test]
fn rrc_op_result_and_propagation() {
    let s = Signal::new(bpsk(false), SR, "b.wav");
    let mut parent = SignalParams::default();
    parent.set_baud_rate(Some(400.0), ParamSource::Adp);
    parent.set_carrier(Some(100.0), ParamSource::Measured);
    parent.hz_scale = true;
    let d = rrc(None, None)
        .apply(&s, &Selection::default(), &parent, &no_progress)
        .unwrap();
    assert_eq!(d.label, "RRC 400 Bd α 0.5");
    assert_eq!(d.signal.info.len, s.info.len);
    assert_eq!(d.signal.info.sample_rate, SR);
    assert_eq!(d.record.name, "rrc");
    assert_eq!(d.record.params["br"], 400.0);
    assert_eq!(d.record.params["rrc"], 0.5);
    assert_eq!(d.params.baud_rate.unwrap().value, 400.0);
    // 100 Hz is inside the pass band (≤ (1 + α)·Br/2 = 300 Hz): kept.
    assert_eq!(d.params.carrier.unwrap().value, 100.0);
    assert!(
        d.params.hz_scale,
        "DC gain 1 keeps the phase detector's Hz scale"
    );
    // A carrier above the band is dropped.
    parent.set_carrier(Some(1000.0), ParamSource::Measured);
    let d = rrc(Some(400.0), Some(0.35))
        .apply(&s, &Selection::default(), &parent, &no_progress)
        .unwrap();
    assert!(d.params.carrier.is_none());
    assert_eq!(d.label, "RRC 400 Bd α 0.35");
}

/// Golden: the matched filter on a noisy RRC BPSK raises the SNR, keeps the symbols where they
/// were (no time shift) and works on I/Q alike.
#[test]
fn rrc_op_golden_snr_and_timing() {
    for complex in [false, true] {
        let clean = bpsk(complex);
        let noisy = sa_gen::add_awgn(&clean, 0.0, 9);
        let op = rrc(Some(400.0), Some(0.35));
        let run = |x: &Samples| {
            op.apply(
                &Signal::new(x.clone(), SR, "x"),
                &Selection::default(),
                &SignalParams::default(),
                &no_progress,
            )
            .unwrap()
            .signal
            .samples
        };
        let (yc, yn) = (run(&clean), run(&noisy));
        let re = |s: &Samples, i: usize| match s {
            Samples::Real(v) => f64::from(v[i]),
            Samples::Complex(v) => f64::from(v[i].re),
        };
        let n = clean.len();
        let snr = |sig: &Samples, tot: &Samples| {
            let (mut ps, mut pn) = (0.0, 0.0);
            for i in 1000..n - 1000 {
                ps += re(sig, i).powi(2);
                pn += (re(tot, i) - re(sig, i)).powi(2);
            }
            10.0 * (ps / pn).log10()
        };
        let gain = snr(&yc, &yn) - snr(&clean, &noisy);
        assert!(gain > 8.0, "complex {complex}: SNR gain {gain:.2} dB");
        // No time shift: the output correlates best with the input at lag 0.
        let xc = |lag: isize| -> f64 {
            (1000..n - 1000)
                .map(|i| re(&clean, i) * re(&yc, (i as isize + lag) as usize))
                .sum()
        };
        let best = (-4..=4).max_by(|a, b| xc(*a).total_cmp(&xc(*b))).unwrap();
        assert_eq!(best, 0, "complex {complex}");
    }
}

/// A Br too low for the sample rate (16 symbols would need more than 65 537 taps, i.e. more
/// than 4096 samples per symbol) is refused, from the field and from the document's Br.
#[test]
fn rrc_op_refuses_a_br_too_low_for_the_sample_rate() {
    let s = Signal::new(bpsk(false), SR, "b.wav");
    let none = Selection::default();
    // 8000 / 4096 = 1.953125 Bd is the lowest Br at 8 kHz.
    assert!(rrc(Some(1.953_125), None).check(&s, &none).is_ok());
    let e = rrc(Some(1.95), None).check(&s, &none).unwrap_err();
    assert!(
        e.contains("Br too low for this sample rate: resample (decimate) first"),
        "{e}"
    );
    let mut parent = SignalParams::default();
    parent.set_baud_rate(Some(1.0), ParamSource::Adp);
    let e = rrc(None, None)
        .apply(&s, &none, &parent, &no_progress)
        .unwrap_err();
    assert!(e.to_string().contains("Br too low"), "{e}");
}
