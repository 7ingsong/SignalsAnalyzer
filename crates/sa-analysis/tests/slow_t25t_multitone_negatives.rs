//! T-25 / K-4 tester sweep (slow, release): ≈ 120 signals that are NOT a parallel multitone
//! grid — white noise (real / I/Q, 3 rates), continuous-phase MFSK-2…32 with spacing = Br,
//! one-tone-per-symbol grids (K = 1), steady tone sets, CP-OFDM presets, PSK / QAM and the
//! MT-63-like pseudo-OFDM. None may be a confident grid ("noise, a steady tone, a
//! single-tone MFSK and CP-OFDM are never a confident grid"); MFSK and K = 1 are never
//! `Grid` at all.

mod t25_common;

use sa_analysis::multitone::{MultitoneResult, Verdict};
use sa_core::{Samples, Selection};
use t25_common::*;

struct Case {
    tag: String,
    x: Samples,
    sr: f64,
    /// Must not be `Verdict::Grid` (not only not confident).
    no_grid: bool,
}

fn cases() -> Vec<Case> {
    let mut v = Vec::new();
    // White noise.
    for sr in [8000.0, 11025.0, 48000.0] {
        for cplx in [false, true] {
            for seed in 0..4u64 {
                v.push(Case {
                    tag: format!("noise sr {sr} iq {cplx} seed {seed}"),
                    x: sa_gen::white_noise((sr * 4.0) as usize, 0.3, cplx, 100 + seed),
                    sr,
                    no_grid: false,
                });
            }
        }
    }
    // Continuous-phase MFSK, spacing = Br (orthogonal tones, one per symbol).
    for sr in [8000.0, 11025.0] {
        for levels in [2u32, 4, 8, 16, 32] {
            for baud in [31.25, 50.0, 100.0] {
                if levels as f64 * baud > 0.4 * sr {
                    continue;
                }
                let f = sa_gen::fsk(&sa_gen::FskParams {
                    sample_rate: sr,
                    carrier: 1500.0,
                    shift: baud,
                    levels,
                    baud,
                    len: (sr * (300.0 / baud).max(3.0)) as usize,
                    amp: 0.5,
                    complex: false,
                    seed: levels as u64,
                });
                v.push(Case {
                    tag: format!("MFSK-{levels} sr {sr} Br {baud}"),
                    x: sa_gen::add_awgn(&f, 20.0, 7),
                    sr,
                    no_grid: true,
                });
            }
        }
    }
    // One tone per symbol on the orthogonal grid (rect keying, random phases).
    for sr in [8000.0, 11025.0, 48000.0] {
        for n in [8usize, 16, 32] {
            for seed in 0..2u64 {
                let br = 40.0 + 10.0 * seed as f64;
                let mut p = grid(sr, n, 600.0, br, (1, 1), 300.0 / br);
                p.seed = 200 + seed;
                p.complex = seed == 1;
                v.push(Case {
                    tag: format!("K=1 sr {sr} N {n} seed {seed}"),
                    x: samples(&p, Some(20.0)),
                    sr,
                    no_grid: true,
                });
            }
        }
    }
    // Steady tone sets (1…8 tones, some on a common grid, some not).
    let mut rng = sa_gen::Rng::new(5);
    for k in 1..=8usize {
        for grid_like in [false, true] {
            let tones: Vec<(f64, f64, f64)> = (0..k)
                .map(|c| {
                    let f = if grid_like {
                        700.0 + 50.0 * c as f64
                    } else {
                        500.0 + 2500.0 * rng.uniform()
                    };
                    (f, 0.1, std::f64::consts::TAU * rng.uniform())
                })
                .collect();
            let x = sa_gen::multitone(8000.0, 32000, &tones);
            v.push(Case {
                tag: format!("steady {k} tones grid-like {grid_like}"),
                x: sa_gen::add_awgn(&x, 30.0, k as u64),
                sr: 8000.0,
                no_grid: false,
            });
        }
    }
    // CP-OFDM presets at two SNRs.
    let presets = [
        (
            "hf_modem_like 8000",
            sa_gen::OfdmParams::hf_modem_like(8000.0),
        ),
        ("windrm 8000", sa_gen::OfdmParams::windrm(8000.0)),
        ("windrm 12000", sa_gen::OfdmParams::windrm(12000.0)),
        ("mil39 8000", sa_gen::OfdmParams::mil39(8000.0)),
        ("cis12 8000", sa_gen::OfdmParams::cis12(8000.0)),
        ("drm 48000", sa_gen::OfdmParams::drm(48000.0)),
        ("test2", sa_gen::OfdmParams::test2()),
    ];
    for (name, p) in presets {
        let p = p.with_duration(4.0);
        for snr in [15.0, 30.0] {
            v.push(Case {
                tag: format!("CP-OFDM {name} SNR {snr}"),
                x: sa_gen::add_awgn(&sa_gen::ofdm(&p), snr, 9),
                sr: p.sample_rate,
                no_grid: false,
            });
        }
    }
    // PSK / QAM.
    for (c, name) in [
        (sa_gen::Constellation::Bpsk, "BPSK"),
        (sa_gen::Constellation::Qpsk, "QPSK"),
        (sa_gen::Constellation::Psk8, "8PSK"),
        (sa_gen::Constellation::Qam16, "QAM16"),
    ] {
        for (sr, baud, carrier) in [
            (8000.0, 1200.0, 1800.0),
            (11025.0, 600.0, 1500.0),
            (48000.0, 2400.0, 6000.0),
        ] {
            let p = sa_gen::ShapedParams {
                constellation: c,
                pulse: sa_gen::Pulse::rrc(0.35),
                sample_rate: sr,
                carrier,
                baud,
                len: (sr * 3.0) as usize,
                amp: 0.3,
                complex: false,
                seed: 3,
            };
            v.push(Case {
                tag: format!("{name} sr {sr} Br {baud}"),
                x: sa_gen::add_awgn(&sa_gen::shaped(&p), 25.0, 4),
                sr,
                no_grid: false,
            });
        }
    }
    // MT-63-like pseudo-OFDM.
    for secs in [4.0, 8.0] {
        let p = sa_gen::PseudoOfdmParams::mt63_like(secs);
        v.push(Case {
            tag: format!("MT-63-like {secs} s"),
            x: sa_gen::add_awgn(&sa_gen::pseudo_ofdm(&p), 20.0, 2),
            sr: 8000.0,
            no_grid: false,
        });
    }
    v
}

#[test]
fn no_confident_grid_on_non_multitone_signals() {
    let cases = cases();
    eprintln!("{} signals", cases.len());
    assert!(cases.len() >= 100);
    let mut bad = Vec::new();
    let mut verdicts = std::collections::BTreeMap::<String, usize>::new();
    for c in cases {
        let r: MultitoneResult = analyse(c.x, c.sr, Selection::default());
        *verdicts.entry(format!("{:?}", r.verdict)).or_default() += 1;
        eprintln!(
            "{}: {:?} conf {:.2} Br {:.3} N {}",
            c.tag, r.verdict, r.confidence, r.br, r.positions
        );
        if r.confident || (c.no_grid && r.verdict == Verdict::Grid) {
            bad.push(format!(
                "{}: {:?} confidence {:.2} Br {:.3}",
                c.tag, r.verdict, r.confidence, r.br
            ));
        }
    }
    eprintln!("verdicts: {verdicts:?}");
    assert!(bad.is_empty(), "false grids: {bad:#?}");
}
