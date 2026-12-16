//! M4 tester: Involution / Harmonics (H-1, H-3): Fc from the X^N line across SNR (target
//! ≤ 0.01/N Hz), clock sidelines and the Br estimate, and the suggested n-Ary for a matrix of
//! modulations (PSK-2…16, QAM-16/64, MSK, GMSK, FSK-2/4, tone, noise).

mod m4t_common;
use m4t_common::*;
use rayon::prelude::*;
use sa_analysis::involution::{self, HarmonicsParams};
use sa_core::{Selection, Signal};
use sa_dsp::no_progress;

const SR: f64 = 8000.0;
const FC: f64 = 1800.37;
const BR: f64 = 1200.0;

fn sel() -> Selection {
    Selection::default().with_freq(900.0, 2700.0)
}

/// PSK/QAM record of `nsym` symbols at full-band SNR `snr` (sa-gen definition).
fn psk_sig(m: Modu, alpha: f64, snr: f64, nsym: usize, seed: u64) -> Signal {
    let mut sp = Spec::new(m, None, seed);
    sp.fc = FC;
    sp.alpha = Some(alpha);
    sp.nsym = nsym;
    let (s, _) = sp.build();
    Signal::new(sa_gen::add_awgn(&s.samples, snr, seed + 9), SR, "h")
}

#[test]
fn carrier_accuracy_from_xn_line_across_snr() {
    println!(
        "modulation N  SNR(dB)  Es/N0  Fc err (Hz)  target  uncert  line SNR  share  clear  Br est"
    );
    let mut bad = Vec::new();
    for (m, n) in [
        (Modu::BPSK, 2u32),
        (Modu::QPSK, 4),
        (Modu::PSK8, 8),
        (Modu::QAM16, 4),
    ] {
        for snr in [20.0, 10.0, 5.0, 0.0, -5.0] {
            for seed in [1u64, 2] {
                let s = psk_sig(m, 0.35, snr, 12_000, seed);
                let r = involution::harmonics(
                    &s,
                    &sel(),
                    &HarmonicsParams {
                        n,
                        ..HarmonicsParams::default()
                    },
                    &no_progress,
                )
                .unwrap();
                let esn0 = snr + 10.0 * (SR / (2.0 * BR)).log10();
                let target = 0.01 / f64::from(n);
                match r.line {
                    Some(l) => {
                        let err = l.carrier - FC;
                        println!(
                            "{:7} {n:2} {snr:6.1} {esn0:6.1} {err:+11.5} {target:7.4} {:7.4} {:7.1} {:6.3} {:5} {:?}",
                            m.name(),
                            l.uncertainty,
                            l.snr_db,
                            l.share,
                            l.clear,
                            r.br.map(|b| (b * 1000.0).round() / 1000.0)
                        );
                        if l.clear && err.abs() > target {
                            bad.push(format!("{} N {n} SNR {snr} seed {seed}: clear line but Fc err {err:+.5} > {target}", m.name()));
                        }
                        if l.clear && err.abs() > 2.0 * l.uncertainty.max(1e-4) {
                            bad.push(format!(
                                "{} N {n} SNR {snr} seed {seed}: error {err:+.5} outside 2× stated uncertainty {:.5}",
                                m.name(),
                                l.uncertainty
                            ));
                        }
                        if snr >= 10.0 && !l.clear {
                            bad.push(format!("{} N {n} SNR {snr}: no clear line", m.name()));
                        }
                        if let Some(b) = r.br
                            && snr >= 10.0
                            && (b - BR).abs() > 0.12
                        {
                            bad.push(format!(
                                "{} N {n} SNR {snr}: Br {b} (0.01 % = 0.12 Bd)",
                                m.name()
                            ));
                        }
                        if snr >= 10.0 && r.br.is_none() {
                            bad.push(format!("{} N {n} SNR {snr}: no sidelines", m.name()));
                        }
                    }
                    None => {
                        println!("{:7} {n:2} {snr:6.1} {esn0:6.1}   no line", m.name());
                        if snr >= 10.0 {
                            bad.push(format!("{} N {n} SNR {snr}: no line", m.name()));
                        }
                    }
                }
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// Sidelines (Br) for the three roll-offs at 20 dB: weaker for small α.
#[test]
fn sideline_br_vs_rolloff() {
    for alpha in [0.2, 0.35, 1.0] {
        for (m, n) in [(Modu::BPSK, 2u32), (Modu::QPSK, 4), (Modu::PSK8, 8)] {
            let s = psk_sig(m, alpha, 20.0, 12_000, 3);
            let r = involution::harmonics(
                &s,
                &Selection::default().with_freq(400.0, 3600.0),
                &HarmonicsParams {
                    n,
                    ..HarmonicsParams::default()
                },
                &no_progress,
            )
            .unwrap();
            let l = r.line.unwrap();
            println!(
                "{} α {alpha}: Fc err {:+.5} Hz, Br {:?}, sidelines {:?}",
                m.name(),
                l.carrier - FC,
                r.br,
                r.sidelines.map(|(a, b)| (a - l.freq_n, b - l.freq_n))
            );
            let b = r.br.unwrap_or(f64::NAN);
            assert!((b - BR).abs() < 0.12, "{} α {alpha}: Br {b}", m.name());
        }
    }
}

#[derive(Clone, Copy)]
enum Kind {
    Lin(Modu),
    Msk(Option<f64>),
    Fsk(u32),
    Tone,
    Noise,
}

/// The suggested n-Ary matrix (H-1 auto). PSK → its order, QAM → 4 with the QAM hint; for
/// the other classes the suggestion is recorded (no lines → None).
#[test]
fn suggested_n_ary_matrix() {
    let cases: Vec<(&str, Kind)> = vec![
        ("BPSK", Kind::Lin(Modu::BPSK)),
        ("QPSK", Kind::Lin(Modu::QPSK)),
        ("PSK-8", Kind::Lin(Modu::PSK8)),
        ("PSK-16", Kind::Lin(Modu::PSK16)),
        ("QAM-16", Kind::Lin(Modu::QAM16)),
        ("QAM-64", Kind::Lin(Modu::QAM64)),
        ("MSK", Kind::Msk(None)),
        ("GMSK 0.3", Kind::Msk(Some(0.3))),
        ("FSK-2", Kind::Fsk(2)),
        ("FSK-4", Kind::Fsk(4)),
        ("tone", Kind::Tone),
        ("noise", Kind::Noise),
    ];
    println!("input     suggested  QAM hint  carrier err   lines per N (share)");
    let bad: Vec<String> = cases
        .par_iter()
        .flat_map_iter(|&(name, k)| {
            let mut bad = Vec::new();
            let s = match k {
                Kind::Lin(m) => psk_sig(m, 0.35, 25.0, 12_000, 4),
                Kind::Msk(bt) => Signal::new(
                    sa_gen::add_awgn(
                        &sa_gen::msk(&sa_gen::MskParams {
                            sample_rate: SR,
                            carrier: FC,
                            baud: BR,
                            len: 80_000,
                            amp: 0.3,
                            bt,
                            complex: false,
                            seed: 4,
                        }),
                        25.0,
                        5,
                    ),
                    SR,
                    "msk",
                ),
                Kind::Fsk(levels) => Signal::new(
                    sa_gen::add_awgn(
                        &sa_gen::fsk(&sa_gen::FskParams {
                            sample_rate: SR,
                            carrier: FC,
                            shift: 400.0,
                            levels,
                            baud: 300.0,
                            len: 80_000,
                            amp: 0.3,
                            complex: false,
                            seed: 4,
                        }),
                        25.0,
                        5,
                    ),
                    SR,
                    "fsk",
                ),
                Kind::Tone => Signal::new(
                    sa_gen::add_awgn(&sa_gen::tone(SR, 80_000, FC, 0.3, 0.0), 25.0, 5),
                    SR,
                    "tone",
                ),
                Kind::Noise => Signal::new(sa_gen::white_noise(80_000, 0.1, false, 6), SR, "noise"),
            };
            let a = involution::auto(&s, &sel(), &no_progress).unwrap();
            let lines: Vec<String> = a
                .orders
                .iter()
                .map(|o| match o.line {
                    Some(l) => format!("N{}:{}{:.3}", o.n, if l.clear { "*" } else { "" }, l.share),
                    None => format!("N{}:-", o.n),
                })
                .collect();
            println!(
                "{name:9} {:9} {:8} {:>11} {}",
                format!("{:?}", a.n_ary),
                a.qam_hint,
                a.carrier
                    .map(|c| format!("{:+.4}", c - FC))
                    .unwrap_or_default(),
                lines.join(" ")
            );
            let want: Option<(u32, bool)> = match name {
                "BPSK" => Some((2, false)),
                "QPSK" => Some((4, false)),
                "PSK-8" => Some((8, false)),
                // PSK-16: recorded here, asserted in `psk16_line_and_suggestion`.
                "QAM-16" | "QAM-64" => Some((4, true)),
                _ => None,
            };
            if let Some((n, q)) = want {
                if a.n_ary != Some(n) || a.qam_hint != q {
                    bad.push(format!(
                        "{name}: suggested {:?} QAM hint {} (want {n}, {q})",
                        a.n_ary, a.qam_hint
                    ));
                }
                if let Some(c) = a.carrier
                    && (c - FC).abs() > 0.01 / f64::from(n)
                {
                    bad.push(format!("{name}: carrier error {:+.4}", c - FC));
                }
            }
            if name == "noise" && a.n_ary.is_some() {
                bad.push(format!("noise: suggested {:?}", a.n_ary));
            }
            bad
        })
        .collect();
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// §13.7: MSK/GMSK at the 2nd power show two lines at 2·Fc ± Br/2 (spacing Br) — necessary,
/// not sufficient, for the GMSK/OQPSK hypothesis.
#[test]
fn msk_second_power_has_two_lines_spaced_br() {
    for bt in [None, Some(0.3)] {
        let s = Signal::new(
            sa_gen::add_awgn(
                &sa_gen::msk(&sa_gen::MskParams {
                    sample_rate: SR,
                    carrier: FC,
                    baud: BR,
                    len: 80_000,
                    amp: 0.3,
                    bt,
                    complex: false,
                    seed: 8,
                }),
                20.0,
                9,
            ),
            SR,
            "msk",
        );
        let w = Selection::default().with_freq(800.0, 2800.0);
        let lo = involution::measure_line(
            &s,
            &w,
            2,
            Default::default(),
            (2.0 * FC - BR / 2.0 - 20.0, 2.0 * FC - BR / 2.0 + 20.0),
            &no_progress,
        )
        .unwrap();
        let hi = involution::measure_line(
            &s,
            &w,
            2,
            Default::default(),
            (2.0 * FC + BR / 2.0 - 20.0, 2.0 * FC + BR / 2.0 + 20.0),
            &no_progress,
        )
        .unwrap();
        println!(
            "MSK bt {bt:?}: lines at 2Fc{:+.3} / 2Fc{:+.3} Hz (ok {} {}), spacing {:.3}, centre/2 − Fc {:+.4}",
            lo.freq_n - 2.0 * FC,
            hi.freq_n - 2.0 * FC,
            lo.ok,
            hi.ok,
            hi.freq_n - lo.freq_n,
            (hi.freq_n + lo.freq_n) / 4.0 - FC
        );
        assert!(lo.ok && hi.ok);
        assert!((hi.freq_n - lo.freq_n - BR).abs() < 0.05);
        assert!(((hi.freq_n + lo.freq_n) / 4.0 - FC).abs() < 0.01);
    }
}

/// BUG (see report): PSK-16 with RRC α ≤ 0.35 — the strongest X^16 peak is often a clock
/// sideline `16·Fc ± Br`, so the module reports Fc ± Br/16 (± 75 Hz); and the line share
/// (≈ 0.002) is below MIN_LINE_SHARE, so `auto` cannot suggest 16 although it tries N = 16.
#[test]
fn psk16_line_and_suggestion() {
    // One seed per SNR and α (6 signals; the 18-signal seed matrix found nothing more).
    let mut cases = Vec::new();
    for alpha in [0.2, 0.35, 1.0] {
        for (snr, seed) in [(25.0, 1u64), (40.0, 4)] {
            cases.push((alpha, snr, seed));
        }
    }
    let bad: Vec<String> = cases
        .par_iter()
        .flat_map_iter(|&(alpha, snr, seed)| {
            let mut bad = Vec::new();
            let s = psk_sig(Modu::PSK16, alpha, snr, 12_000, seed);
            let w = Selection::default().with_freq(400.0, 3600.0);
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
            let a = involution::auto(&s, &w, &no_progress).unwrap();
            println!(
                "PSK-16 α {alpha} SNR {snr} seed {seed}: X^16 Fc err {:+.4} Hz (ok {}, share {:.4}), auto {:?}",
                l.carrier - FC,
                l.ok,
                l.share,
                a.n_ary
            );
            if (l.carrier - FC).abs() > 0.01 / 16.0 {
                bad.push(format!(
                    "α {alpha} SNR {snr} seed {seed}: X^16 line at Fc{:+.3} Hz",
                    l.carrier - FC
                ));
            }
            if a.n_ary != Some(16) {
                bad.push(format!(
                    "α {alpha} SNR {snr} seed {seed}: auto suggests {:?}",
                    a.n_ary
                ));
            }
            bad
        })
        .collect();
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}
