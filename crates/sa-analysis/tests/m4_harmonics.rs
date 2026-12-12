//! M4 Involution / Harmonics (H-1…H-3): carrier from the X^N line, sidelines at ±Br, and the
//! suggested n-Ary.

use sa_analysis::involution::{self, HarmonicsParams};
use sa_core::{Selection, Signal};
use sa_dsp::involution::Normalize;
use sa_dsp::no_progress;
use sa_gen::{Constellation, Pulse, ShapedParams};

const SR: f64 = 8000.0;
const FC: f64 = 1800.37;

fn sig(c: Constellation, snr: f64, seed: u64) -> Signal {
    let p = ShapedParams {
        constellation: c,
        pulse: Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: FC,
        baud: 1200.0,
        len: 80_000,
        amp: 0.3,
        complex: false,
        seed,
    };
    Signal::new(
        sa_gen::add_awgn(&sa_gen::shaped(&p), snr, seed + 1),
        SR,
        "h",
    )
}

fn sel() -> Selection {
    Selection::default().with_freq(1000.0, 2600.0)
}

#[test]
fn suggested_n_ary_and_carrier() {
    for (c, want, qam) in [
        (Constellation::Bpsk, 2, false),
        (Constellation::Qpsk, 4, false),
        (Constellation::Psk8, 8, false),
        (Constellation::Qam16, 4, true),
    ] {
        let a = involution::auto(&sig(c, 20.0, 3), &sel(), &no_progress).unwrap();
        assert_eq!(a.n_ary, Some(want), "{c:?}: {a:?}");
        assert_eq!(a.qam_hint, qam, "{c:?}: {a:?}");
        let fc = a.carrier.unwrap();
        // 0.01 Hz / N.
        assert!((fc - FC).abs() < 0.01 / f64::from(want), "{c:?}: {fc}");
        // Lower orders without a clear line were tried first.
        assert!(
            a.orders
                .iter()
                .filter(|o| o.n < want)
                .all(|o| !o.line.is_some_and(|l| l.clear))
        );
        let r = a.result.unwrap();
        let (lo, hi) = r.sidelines.unwrap();
        let l = r.line.unwrap();
        assert!((l.freq_n - f64::from(want) * FC).abs() < 0.01);
        assert!((hi - l.freq_n - 1200.0).abs() < 0.5 && (l.freq_n - lo - 1200.0).abs() < 0.5);
        assert!((r.br.unwrap() - 1200.0).abs() < 0.05, "{:?}", r.br);
    }
}

#[test]
fn fixed_order_spectrum_and_measure_line() {
    let s = sig(Constellation::Qpsk, 20.0, 4);
    let p = HarmonicsParams {
        n: 4,
        ..HarmonicsParams::default()
    };
    let r = involution::harmonics(&s, &sel(), &p, &no_progress).unwrap();
    // The strongest bin of the spectrum (display axis) is at 4·Fc.
    let (k, _) = r
        .spectrum
        .db
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap();
    let f = r.offset_hz + r.spectrum.freq(k);
    assert!((f - 4.0 * FC).abs() < 4.0 * r.spectrum.df, "{f}");
    // H-3: Measurement of Freq in a ±5 Hz range around the line; phase-only normalization.
    for norm in [Normalize::Magnitude, Normalize::Phase, Normalize::None] {
        let l = involution::measure_line(
            &s,
            &sel(),
            4,
            norm,
            (4.0 * FC - 5.0, 4.0 * FC + 5.0),
            &no_progress,
        )
        .unwrap();
        assert!(l.ok && (l.carrier - FC).abs() < 0.0025, "{norm:?}: {l:?}");
    }
    // N = 2 of QPSK has no clear line.
    let r2 =
        involution::harmonics(&s, &sel(), &HarmonicsParams { n: 2, ..p }, &no_progress).unwrap();
    assert!(!r2.line.is_some_and(|l| l.clear), "{:?}", r2.line);
    // Too short / bad band.
    assert!(
        involution::harmonics(
            &s,
            &Selection::default().with_time(0, 100),
            &p,
            &no_progress
        )
        .is_err()
    );
}

/// §13.7: MSK / GMSK show a line pair spaced Br at X² without a centre line — reported as
/// MSK/GMSK/OQPSK-like (carrier = centre, Br = spacing), not as n-Ary 2.
#[test]
fn msk_and_gmsk_are_reported_as_line_pairs() {
    for bt in [None, Some(0.3)] {
        let x = sa_gen::msk(&sa_gen::MskParams {
            sample_rate: SR,
            carrier: FC,
            baud: 1200.0,
            len: 80_000,
            amp: 0.3,
            bt,
            complex: false,
            seed: 4,
        });
        let s = Signal::new(sa_gen::add_awgn(&x, 25.0, 5), SR, "msk");
        let a = involution::auto(&s, &sel(), &no_progress).unwrap();
        assert_eq!(a.n_ary, None, "{bt:?}: {a:?}");
        let p = a.msk_like.expect("line pair");
        assert!((p.carrier - FC).abs() < 0.01, "{bt:?}: {p:?}");
        assert!((p.br - 1200.0).abs() < 0.05, "{bt:?}: {p:?}");
        assert_eq!(a.carrier, Some(p.carrier));
    }
}

/// Round 2 (N3): with the H band clipping the roll-off on one side, or offset and wide (noise
/// fills one side), at the operating-point Es/N0 (BER ≈ 1e-3: QPSK 10, PSK-8 14, PSK-16 20 dB),
/// the carrier line must not be replaced by a sideline (Fc ± Br/N) — the spectral centroid
/// only breaks ties. (A band that cuts into the main lobe — e.g. 1500–2600 Hz for this signal
/// at 990–2610 Hz — really makes the upper sideline the strongest X^N line; that is not
/// tested here.)
#[test]
fn offset_or_clipped_h_band_keeps_the_carrier_line() {
    let mut bad = Vec::new();
    for (c, n, esn0) in [
        (Constellation::Qpsk, 4u32, 10.0),
        (Constellation::Psk8, 8, 14.0),
    ] {
        let snr = esn0 - 10.0 * (SR / 2400.0f64).log10();
        for (name, band) in [
            ("roll-off clipped 1150–2700", (1150.0, 2700.0)),
            ("offset wide 900–3800", (900.0, 3800.0)),
        ] {
            for seed in [5u64, 6] {
                let s = sig(c, snr, seed);
                let w = Selection::default().with_freq(band.0, band.1);
                let r = involution::harmonics(
                    &s,
                    &w,
                    &HarmonicsParams {
                        n,
                        ..HarmonicsParams::default()
                    },
                    &no_progress,
                )
                .unwrap();
                let l = r.line.unwrap();
                let a = involution::auto(&s, &w, &no_progress).unwrap();
                if (l.carrier - FC).abs() > 0.01 / f64::from(n) || a.n_ary != Some(n) {
                    bad.push(format!(
                        "{c:?} {name} seed {seed}: Fc err {:+.3} Hz, auto {:?}",
                        l.carrier - FC,
                        a.n_ary
                    ));
                }
            }
        }
    }
    // PSK-16 (flat comb) at 20 dB with an offset band: the tie-break still finds the carrier.
    for seed in [7u64, 8] {
        let p = ShapedParams {
            constellation: Constellation::Psk8,
            pulse: Pulse::rrc(0.35),
            sample_rate: SR,
            carrier: FC,
            baud: 1200.0,
            len: 96_000,
            amp: 0.3,
            complex: false,
            seed,
        };
        let nsym = sa_gen::shaped_symbol_count(&p);
        let mut rng = sa_gen::Rng::new(seed);
        let pts: Vec<(f64, f64)> = (0..nsym)
            .map(|_| {
                let a = std::f64::consts::TAU * (rng.next_u64() % 16) as f64 / 16.0;
                (a.cos(), a.sin())
            })
            .collect();
        let x = sa_gen::shaped_with(
            &p,
            &sa_gen::ShapedExtra {
                symbols: Some(pts),
                ..Default::default()
            },
        );
        let snr = 20.0 - 10.0 * (SR / 2400.0f64).log10();
        let s = Signal::new(sa_gen::add_awgn(&x, snr, seed + 1), SR, "psk16");
        let w = Selection::default().with_freq(900.0, 3300.0);
        let r = involution::harmonics(
            &s,
            &w,
            &HarmonicsParams {
                n: 16,
                ..HarmonicsParams::default()
            },
            &no_progress,
        )
        .unwrap();
        let l = r.line.unwrap();
        if (l.carrier - FC).abs() > 0.01 / 16.0 {
            bad.push(format!(
                "PSK-16 seed {seed}: Fc err {:+.3} Hz",
                l.carrier - FC
            ));
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}
