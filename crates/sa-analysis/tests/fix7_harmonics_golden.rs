//! Golden tests of the X^N carrier (H-1…H-3, user report "fix7"): PSK-2/3/4/8, real and
//! complex (I/Q, also at a negative carrier), N = 2, 3, 4, 8. The carrier is `f_line / N`
//! (no factor 2, no real/complex mix-up), and the Harmonics window's (q) signal is complex
//! with its axis `±sr_w/2` holding the line at `N·(Fc − fc)`, which maps back to Fc.

use sa_analysis::involution::{self, HarmonicsParams};
use sa_analysis::measure;
use sa_core::{Complex32, Samples, Selection, Signal, SignalKind};
use sa_dsp::involution::Normalize;
use sa_dsp::no_progress;
use sa_gen::{Constellation, Pulse, ShapedParams};

const SR: f64 = 8000.0;
const BR: f64 = 600.0;

/// PSK-M (M = 2, 4, 8 shaped by sa-gen; M = 3 rectangular, built here) at `fc`.
fn psk(m: u32, fc: f64, complex: bool) -> Signal {
    let x = if m == 3 {
        // Rectangular PSK-3 at BR, phases 2πk/3 from a fixed LCG.
        let sps = (SR / BR) as usize;
        let mut state = 12345u32;
        let len = 80_000;
        let mut ph = 0.0;
        let z: Vec<Complex32> = (0..len)
            .map(|i| {
                if i % sps == 0 {
                    state = state.wrapping_mul(1_103_515_245).wrapping_add(12345);
                    ph = std::f64::consts::TAU * f64::from((state >> 16) % 3) / 3.0;
                }
                let a = std::f64::consts::TAU * (fc * i as f64 / SR).fract() + ph;
                Complex32::from_polar(0.3, a as f32)
            })
            .collect();
        if complex {
            Samples::from(z)
        } else {
            Samples::from(z.iter().map(|c| c.re).collect::<Vec<f32>>())
        }
    } else {
        let p = ShapedParams {
            constellation: match m {
                2 => Constellation::Bpsk,
                4 => Constellation::Qpsk,
                _ => Constellation::Psk8,
            },
            pulse: Pulse::rrc(0.35),
            sample_rate: SR,
            carrier: fc,
            baud: BR,
            len: 80_000,
            amp: 0.3,
            complex,
            seed: 11,
        };
        sa_gen::shaped(&p)
    };
    Signal::new(sa_gen::add_awgn(&x, 30.0, 12), SR, "psk")
}

#[test]
fn carrier_from_xn_real_and_complex() {
    // (M, N): N a multiple of M (the line exists).
    let cases = [(2, 2), (2, 4), (3, 3), (4, 4), (4, 8), (8, 8)];
    for (m, n) in cases {
        for (complex, fc) in [(false, 1800.37), (true, 1200.37), (true, -1200.37)] {
            let s = psk(m, fc, complex);
            let half = if m == 3 { 900.0 } else { 0.7 * BR };
            let sel = Selection::default().with_freq(fc - half, fc + half);
            let what = format!("PSK-{m} X^{n} complex {complex} Fc {fc}");

            // The analysis (Tools ▸ X^N, `sa harmonics --n`): line at N·Fc.
            let p = HarmonicsParams {
                n,
                ..HarmonicsParams::default()
            };
            let r = involution::harmonics(&s, &sel, &p, &no_progress).unwrap();
            let l = r.line.unwrap_or_else(|| panic!("{what}: no line"));
            assert!(l.clear, "{what}: line not clear {l:?}");
            assert!((l.freq_n - f64::from(n) * fc).abs() < 0.5, "{what}: {l:?}");
            assert!(
                (l.carrier - fc).abs() < 0.05,
                "{what}: carrier {}",
                l.carrier
            );

            // The Harmonics window: (q) relative to a guess 7 Hz below the carrier.
            let guess = fc - 7.0;
            let q = involution::involution_signal(
                &s,
                &sel,
                n,
                guess,
                Normalize::Magnitude,
                &no_progress,
            )
            .unwrap();
            assert_eq!(q.signal.info.kind, SignalKind::Complex, "{what}");
            let sr_w = q.signal.info.sample_rate;
            let full = measure::full_band(&q.signal);
            assert_eq!(full, (-sr_w / 2.0, sr_w / 2.0), "{what}");
            let at = 7.0 * f64::from(n);
            assert!(
                at + BR * f64::from(n) / 2.0 < sr_w / 2.0,
                "{what}: axis {sr_w}"
            );
            let qsel = Selection::default().with_freq(at - 20.0, at + 20.0);
            let mq = measure::measure_freq(&q.signal, &qsel, &no_progress).unwrap();
            assert!(
                (mq.line.freq - at).abs() < 0.2,
                "{what}: (q) line {}",
                mq.line.freq
            );
            let c = q.carrier_of(mq.line.freq);
            assert!((c - fc).abs() < 0.05, "{what}: (q) carrier {c}");
            // The real read-out of the window maps the (q) frequency back.
            assert!((involution::carrier_of_line(guess, n, at) - fc).abs() < 1e-9);
        }
    }
}

/// X^3 of QPSK / BPSK has no line: the odd order added to the automatic search does not
/// change their result.
#[test]
fn auto_with_odd_order() {
    for (m, want) in [(2u32, 2u32), (3, 3), (4, 4)] {
        let s = psk(m, 1800.37, false);
        let half = if m == 3 { 900.0 } else { 0.7 * BR };
        let sel = Selection::default().with_freq(1800.37 - half, 1800.37 + half);
        let a = involution::auto(&s, &sel, &no_progress).unwrap();
        assert_eq!(a.order, Some(want), "PSK-{m}: {:?}", a.orders);
        assert!((a.carrier.unwrap() - 1800.37).abs() < 0.05);
    }
}

/// A strong DC offset of an I/Q record (receiver LO leakage) makes the DC line the strongest
/// line of z² (`(s + d)²` holds `d²`), while the BPSK sits at 600 Hz: the DC line is
/// rejected as an artefact and the BPSK line of the same order is taken (`next_line`).
#[test]
fn dc_offset_line_is_rejected_for_the_next_line() {
    let fc = 600.0;
    let p = ShapedParams {
        constellation: Constellation::Bpsk,
        pulse: Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: fc,
        baud: 300.0,
        len: 80_000,
        amp: 0.3,
        complex: true,
        seed: 31,
    };
    let x = sa_gen::shaped(&p);
    let d = Complex32::new(0.5, 0.2);
    let y: Vec<Complex32> = x.as_complex().unwrap().iter().map(|z| z + d).collect();
    let s = Signal::new(sa_gen::add_awgn(&Samples::from(y), 30.0, 32), SR, "iq");
    let sel = Selection::default().with_freq(-300.0, 1100.0);
    // harmonics() alone picks the DC line at X².
    let p2 = HarmonicsParams {
        n: 2,
        ..HarmonicsParams::default()
    };
    let r = involution::harmonics(&s, &sel, &p2, &no_progress).unwrap();
    let l = r.line.unwrap();
    assert!(l.freq_n.abs() < 1.0, "the DC line is the strongest: {l:?}");
    // auto() rejects it and takes the BPSK line of the same order.
    let a = involution::auto(&s, &sel, &no_progress).unwrap();
    assert_eq!(a.order, Some(2), "{:?}", a.orders);
    assert!((a.carrier.unwrap() - fc).abs() < 0.05, "{:?}", a.carrier);
    assert_eq!(a.orders.len(), 1, "decided at X² (same order)");
    // H-4: the DC offset is a discrete line of the plain spectrum and is subtracted before
    // powering, so the line of X² is the BPSK's (before: the DC line, rejected as an
    // artefact for the next line).
    assert!(
        a.tones.iter().any(|t| t.removed && t.freq.abs() < 1.0),
        "the DC offset is a removed tone: {:?}",
        a.tones
    );
    let l = a.orders[0].line.expect("X² line");
    assert!(l.freq_n.abs() >= 1.0, "X² line not at DC: {l:?}");
    assert!((l.freq_n - 2.0 * fc).abs() < 0.1, "{l:?}");
}

/// I/Q imbalance (1 dB gain, 5° phase) adds a mirror image of the QPSK at −Fc (≈ −25 dB)
/// that overlaps the band; z³ still has no line, so the automatic search (with N = 3) keeps
/// order 4 and the carrier, with and without a known Br.
#[test]
fn auto_keeps_qpsk_with_iq_imbalance() {
    let fc = 400.37;
    let p = ShapedParams {
        constellation: Constellation::Qpsk,
        pulse: Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: fc,
        baud: BR,
        len: 80_000,
        amp: 0.3,
        complex: true,
        seed: 21,
    };
    let x = sa_gen::shaped(&p);
    let (g, phi) = (10f32.powf(1.0 / 20.0), 5f32.to_radians());
    let y: Vec<Complex32> = x
        .as_complex()
        .unwrap()
        .iter()
        .map(|z| Complex32::new(z.re, g * (z.im * phi.cos() + z.re * phi.sin())))
        .collect();
    let s = Signal::new(sa_gen::add_awgn(&Samples::from(y), 30.0, 22), SR, "iq");
    let sel = Selection::default().with_freq(-1100.0, 1100.0);
    for br in [None, Some(BR)] {
        let a = involution::auto_with(&s, &sel, br, &no_progress).unwrap();
        assert_eq!(a.order, Some(4), "Br {br:?}: {:?}", a.orders);
        assert!((a.carrier.unwrap() - fc).abs() < 0.05, "{:?}", a.carrier);
        let o3 = a.orders.iter().find(|o| o.n == 3).expect("N = 3 tried");
        assert!(
            o3.line.is_none_or(|l| !l.clear),
            "false X^3 line {:?}",
            o3.line
        );
    }
}
