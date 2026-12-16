//! Tester M6, round 8 — the ADP reliability flag (`am`, `am_triangle`, `reliable`,
//! RELIABLE_AM = 0.5): Am distribution of real OFDM at 6 / 8 / 10 dB (5 presets × SR = Fd and
//! a common SR × 3 seeds) and of non-OFDM inputs at 10 / 20 dB, through Find CT (top
//! candidate) → ADP as the user runs it. Non-OFDM must never be "reliable"; OFDM at 10 dB
//! should be. The distributions are printed (`--nocapture`).

#![allow(clippy::type_complexity)]

use sa_analysis::ofdm::{self, CtParams, OfdmAdpParams};
use sa_core::{Samples, Selection, Signal};
use sa_dsp::no_progress;
use sa_gen::{OfdmModulation, OfdmParams, add_awgn};

fn tandem(sr: f64) -> OfdmParams {
    let mut p = OfdmParams::test2();
    p.fd = 8000.0;
    p.lu = 256;
    p.lg = 59;
    p.channels = 40;
    p.first_bin = 20;
    p.modulation = OfdmModulation::Qpsk;
    p.sample_rate = sr;
    p
}

/// Find CT top candidate → ADP: (CT Am, ADP am, am_triangle, reliable, warnings).
fn adp_of(x: Samples, sr: f64) -> Option<(f64, f64, f64, bool, Vec<String>, String)> {
    let s = Signal::new(x, sr, "x");
    let pr = ofdm::prepare(&s, &Selection::default(), &no_progress).ok()?;
    let r = ofdm::find_ct(&pr.z, pr.sr, &CtParams::default(), &no_progress).ok()?;
    let c = *r.candidates.first()?;
    let mut ap = OfdmAdpParams::new(c.lu, c.lg);
    ap.ls = Some(c.ls as f64);
    ap.band = pr.band;
    let a = ofdm::ofdm_adp(&pr.z, pr.sr, pr.real, &ap, &no_progress).ok()?;
    Some((
        c.am,
        a.am,
        a.am_triangle,
        a.reliable,
        a.warnings.clone(),
        format!("{:?}", a.reliability),
    ))
}

fn q(v: &mut [f64], f: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    v.get(((v.len().max(1) - 1) as f64 * f).round() as usize)
        .copied()
        .unwrap_or(f64::NAN)
}

#[test]
fn am_distribution_and_reliable_flag() {
    let mut fails = Vec::new();
    // OFDM.
    let presets: Vec<(&str, fn(f64) -> OfdmParams, f64)> = vec![
        ("WinDRM", OfdmParams::windrm, 8000.0),
        ("MIL-39", OfdmParams::mil39, 8000.0),
        ("CIS-12", OfdmParams::cis12, 8000.0),
        ("DRM", OfdmParams::drm, 11025.0),
        ("TANDEM", tandem, 7500.0),
    ];
    // 10 / 8 / 6 dB: every assertion holds from 6 dB (3 … 0 dB were only printed).
    for snr in [10.0, 8.0, 6.0] {
        let (mut ams, mut unrel) = (Vec::new(), Vec::new());
        let mut levels: Vec<(String, usize)> = Vec::new();
        for (name, mk, other) in &presets {
            let fd = mk(8000.0).fd;
            for sr in [fd, *other] {
                for seed in 0..3u64 {
                    let mut p = mk(sr).with_duration(20.0);
                    p.seed = 90 + seed;
                    p.offset_hz = 0.2 * p.shift();
                    let x = add_awgn(&sa_gen::ofdm(&p), snr, 190 + seed);
                    let Some((ct_am, am, amt, rel, _, lvl)) = adp_of(x, sr) else {
                        if snr >= 6.0 {
                            fails.push(format!("{name} {sr} {snr} dB s{seed}: ADP failed"));
                        }
                        continue;
                    };
                    ams.push(am);
                    match levels.iter_mut().find(|l| l.0 == lvl) {
                        Some(l) => l.1 += 1,
                        None => levels.push((lvl.clone(), 1)),
                    }
                    if snr >= 6.0 && lvl != "Reliable" {
                        fails.push(format!(
                            "{name}@{sr:.0} {snr} dB s{seed}: {lvl} (am {am:.3})"
                        ));
                    }
                    if !rel {
                        unrel.push(format!(
                            "{name}@{sr:.0} s{seed} (CT Am {ct_am:.3}, am {am:.3}, triangle {amt:.3})"
                        ));
                    }
                }
            }
        }
        let n = ams.len();
        eprintln!(
            "OFDM {snr} dB: n {n} | ADP am min {:.3} p10 {:.3} median {:.3} max {:.3} | unreliable {}/{n} {:?}",
            q(&mut ams, 0.0),
            q(&mut ams, 0.1),
            q(&mut ams, 0.5),
            q(&mut ams, 1.0),
            unrel.len(),
            unrel
        );
        eprintln!("OFDM {snr} dB reliability levels: {levels:?}");
        if snr >= 10.0 && !unrel.is_empty() {
            fails.push(format!("OFDM at {snr} dB flagged unreliable: {unrel:?}"));
        }
    }
    // Non-OFDM.
    let sr = 8000.0;
    let n = 20 * 8000;
    let fsk = |levels: u32, baud: f64, shift: f64, seed: u64| {
        sa_gen::fsk(&sa_gen::FskParams {
            sample_rate: sr,
            carrier: 1500.0,
            shift,
            levels,
            baud,
            len: n,
            amp: 0.5,
            complex: false,
            seed,
        })
    };
    let shaped = |c: sa_gen::Constellation, pulse: sa_gen::Pulse, baud: f64, seed: u64| {
        sa_gen::shaped(&sa_gen::ShapedParams {
            constellation: c,
            pulse,
            sample_rate: sr,
            carrier: 1800.0,
            baud,
            len: n,
            amp: 0.4,
            complex: false,
            seed,
        })
    };
    let rrc = sa_gen::Pulse::Rrc {
        alpha: 0.35,
        span: 12,
    };
    for snr in [20.0, 10.0] {
        let (mut ams, mut rel_list, mut warned) = (Vec::new(), Vec::new(), 0usize);
        let mut levels: Vec<(String, usize)> = Vec::new();
        let mut total = 0usize;
        for seed in [1u64, 2] {
            let mut g = sa_gen::PseudoOfdmParams::mt63_like(20.0);
            g.seed = seed;
            let cases: Vec<(&str, Samples)> = vec![
                ("noise", sa_gen::white_noise(n, 0.3, false, seed)),
                ("tone", sa_gen::tone(sr, n, 1000.0, 0.5, 0.0)),
                ("FSK-2 50", fsk(2, 50.0, 200.0, seed)),
                ("FSK-2 100/850", fsk(2, 100.0, 850.0, seed)),
                ("MFSK-16", fsk(16, 15.625, 15.625, seed)),
                ("MFSK-8 125", fsk(8, 125.0, 125.0, seed)),
                (
                    "BPSK rect 100",
                    shaped(
                        sa_gen::Constellation::Bpsk,
                        sa_gen::Pulse::Rect,
                        100.0,
                        seed,
                    ),
                ),
                (
                    "QPSK rect 200",
                    shaped(
                        sa_gen::Constellation::Qpsk,
                        sa_gen::Pulse::Rect,
                        200.0,
                        seed,
                    ),
                ),
                (
                    "QPSK RRC 1200",
                    shaped(sa_gen::Constellation::Qpsk, rrc, 1200.0, seed),
                ),
                (
                    "QAM16 RRC 2400",
                    shaped(sa_gen::Constellation::Qam16, rrc, 2400.0, seed),
                ),
                ("pseudo MT-63", sa_gen::pseudo_ofdm(&g)),
            ];
            for (name, x) in cases {
                total += 1;
                let Some((ct_am, am, amt, rel, warn, lvl)) =
                    adp_of(add_awgn(&x, snr, 50 + seed), sr)
                else {
                    eprintln!("  {name} s{seed} {snr} dB: no candidate / ADP error (fine)");
                    warned += 1;
                    continue;
                };
                ams.push(am);
                match levels.iter_mut().find(|l| l.0 == lvl) {
                    Some(l) => l.1 += 1,
                    None => levels.push((lvl.clone(), 1)),
                }
                if lvl == "Reliable" {
                    fails.push(format!(
                        "non-OFDM {name} s{seed} {snr} dB: Reliable (am {am:.3})"
                    ));
                }
                if !warn.is_empty() {
                    warned += 1;
                }
                if rel {
                    rel_list.push(format!(
                        "{name} s{seed} (CT Am {ct_am:.3}, am {am:.3}, triangle {amt:.3})"
                    ));
                }
            }
        }
        eprintln!(
            "non-OFDM {snr} dB: n {total} | ADP am median {:.3} p90 {:.3} max {:.3} | reliable {} \
             {:?} | with warning or no result {warned}/{total}",
            q(&mut ams, 0.5),
            q(&mut ams, 0.9),
            q(&mut ams, 1.0),
            rel_list.len(),
            rel_list
        );
        eprintln!("non-OFDM {snr} dB reliability levels: {levels:?}");
        if !rel_list.is_empty() {
            fails.push(format!(
                "non-OFDM at {snr} dB marked reliable: {rel_list:?}"
            ));
        }
        if warned < total {
            fails.push(format!(
                "non-OFDM at {snr} dB: only {warned}/{total} warned"
            ));
        }
    }
    assert!(fails.is_empty(), "\n{}", fails.join("\n"));
}
