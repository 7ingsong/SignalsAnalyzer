//! Tester M6, round 6 — edge cases of the noise-aware modulation classifier (O-34):
//! slow fading (sinusoidal envelope 0.2–1 Hz, 6–20 dB deep; slow Rayleigh), an SNR sweep
//! 0…10 dB (Unknown allowed, never a wrong confident class), DRM 16-QAM at 10 dB on 10 s, and
//! a short CP where the per-channel noise estimate is unavailable (fallback path).
//! Find CT → ADP → Channels as the user runs it; when Find CT misses at low SNR the true
//! lengths are used so the classifier itself is tested. Results are printed (`--nocapture`).

#![allow(clippy::neg_cmp_op_on_partial_ord, clippy::type_complexity)]

use std::f64::consts::TAU;

use sa_analysis::ofdm::channels::ChannelMod;
use sa_analysis::ofdm::{self, CtParams, OfdmAdpParams};
use sa_core::{Complex32, Samples, Selection, Signal};
use sa_dsp::no_progress;
use sa_gen::{OfdmModulation, OfdmParams, Rng, add_awgn};

fn uniform(rng: &mut Rng) -> f64 {
    (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64
}

/// Outcome of one record.
struct Out {
    dominant: Option<ChannelMod>,
    counts: Vec<(ChannelMod, usize)>,
    channels: usize,
    snr_med: f64,
    kurt_med: f64,
    ct_hit: bool,
}

fn med(mut v: Vec<f64>) -> f64 {
    v.retain(|x| !x.is_nan());
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Find CT (true family if in the top 3, else the true lengths) → ADP → Channels.
fn classify(s: &Signal, p: &OfdmParams) -> Out {
    let pr = ofdm::prepare(s, &Selection::default(), &no_progress).unwrap();
    let ls_true = p.ls() as f64 * s.info.sample_rate / p.fd;
    let lu_true = p.lu as f64 * s.info.sample_rate / p.fd;
    let ct = ofdm::find_ct(&pr.z, pr.sr, &CtParams::default(), &no_progress).ok();
    let hit = ct.as_ref().and_then(|r| {
        r.candidates
            .iter()
            .take(3)
            .find(|c| (c.ls as f64 - ls_true).abs() <= 1.5 && (c.lu as f64 - lu_true).abs() <= 1.5)
            .copied()
    });
    let (lu, lg, ls) = match hit {
        Some(c) => (c.lu, c.lg, c.ls as f64),
        None => {
            let l = lu_true.round() as usize;
            (
                l,
                (ls_true.round() as usize).saturating_sub(l).max(1),
                ls_true,
            )
        }
    };
    let mut ap = OfdmAdpParams::new(lu, lg);
    ap.ls = Some(ls);
    ap.band = pr.band;
    let a = ofdm::ofdm_adp(&pr.z, pr.sr, pr.real, &ap, &no_progress).unwrap();
    let cp = ofdm::ChannelParams::from_adp(&a, pr.band);
    let ch = ofdm::analyze_channels(&pr.z, pr.sr, pr.real, &cp, &no_progress).unwrap();
    let mut counts: Vec<(ChannelMod, usize)> = Vec::new();
    for m in &ch.modulation {
        match counts.iter_mut().find(|c| c.0 == m.modulation) {
            Some(c) => c.1 += 1,
            None => counts.push((m.modulation, 1)),
        }
    }
    Out {
        dominant: ch.dominant_modulation(),
        counts,
        channels: ch.channel_bins.len(),
        snr_med: med(ch.modulation.iter().map(|m| m.snr_db).collect()),
        kurt_med: med(ch.modulation.iter().map(|m| m.kurtosis).collect()),
        ct_hit: hit.is_some(),
    }
}

fn with_envelope(x: &Samples, g: &dyn Fn(usize) -> f64) -> Samples {
    match x {
        Samples::Real(v) => v
            .iter()
            .enumerate()
            .map(|(i, &s)| (f64::from(s) * g(i)) as f32)
            .collect::<Vec<f32>>()
            .into(),
        Samples::Complex(v) => v
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let a = g(i) as f32;
                Complex32::new(s.re * a, s.im * a)
            })
            .collect::<Vec<_>>()
            .into(),
    }
}

/// Slow Rayleigh envelope (sum of 16 sinusoids, max Doppler `fd_hz`), unit mean power.
fn rayleigh(n: usize, sr: f64, fd_hz: f64, seed: u64) -> Vec<f64> {
    let mut rng = Rng::new(seed);
    let k = 16;
    let paths: Vec<(f64, f64, f64)> = (0..k)
        .map(|_| {
            (
                fd_hz * (TAU * uniform(&mut rng)).cos(),
                TAU * uniform(&mut rng),
                TAU * uniform(&mut rng),
            )
        })
        .collect();
    let g: Vec<f64> = (0..n)
        .map(|i| {
            let t = i as f64 / sr;
            let (mut re, mut im) = (0.0, 0.0);
            for &(f, a, b) in &paths {
                re += (TAU * f * t + a).cos();
                im += (TAU * f * t + b).cos();
            }
            (re * re + im * im).sqrt() / (k as f64).sqrt()
        })
        .collect();
    let p = g.iter().map(|v| v * v).sum::<f64>() / n as f64;
    g.iter().map(|v| v / p.sqrt()).collect()
}

fn line(tag: &str, o: &Out) {
    eprintln!(
        "{tag}: dominant {:?} | {:?} | ch {} | SNR med {:.1} dB | κ med {:.3} | Find CT {}",
        o.dominant,
        o.counts,
        o.channels,
        o.snr_med,
        o.kurt_med,
        if o.ct_hit {
            "hit"
        } else {
            "MISS (true lengths used)"
        }
    );
}

fn qam_count(o: &Out) -> usize {
    o.counts
        .iter()
        .filter(|c| c.0 == ChannelMod::Qam)
        .map(|c| c.1)
        .sum()
}

/// Slow fading of QPSK / DQPSK presets: never QAM (dominant), at most 10 % QAM channels.
#[test]
fn slow_fading_psk_is_never_qam() {
    let mut fails = Vec::new();
    let ok = [
        ChannelMod::Qpsk,
        ChannelMod::Dqpsk,
        ChannelMod::QpskOrPi4,
        ChannelMod::DqpskOrPi4,
        ChannelMod::Unknown,
    ];
    for (name, mk) in [
        ("MIL-39", OfdmParams::mil39 as fn(f64) -> OfdmParams),
        ("WinDRM", OfdmParams::windrm),
    ] {
        for at_fd in [true, false] {
            let mut p = mk(8000.0).with_duration(20.0);
            if at_fd {
                p.sample_rate = p.fd;
            }
            p.offset_hz = 3.3;
            let sr = p.sample_rate;
            let x0 = sa_gen::ofdm(&p);
            let n = x0.len();
            let mut cases: Vec<(String, Vec<f64>)> = Vec::new();
            for (f, depth) in [
                (0.2, 6.0),
                (0.2, 20.0),
                (1.0, 6.0),
                (1.0, 20.0),
                (0.5, 12.0),
            ] {
                let g: Vec<f64> = (0..n)
                    .map(|i| {
                        let t = i as f64 / sr;
                        10f64.powf(-(depth / 20.0) * (0.5 - 0.5 * (TAU * f * t).cos()))
                    })
                    .collect();
                cases.push((format!("sin {f} Hz {depth} dB"), g));
            }
            for (fd_hz, seed) in [(0.2, 1u64), (0.5, 2), (1.0, 3)] {
                cases.push((
                    format!("Rayleigh fD {fd_hz} Hz"),
                    rayleigh(n, sr, fd_hz, seed),
                ));
            }
            for (cname, g) in &cases {
                for snr in [30.0, 20.0, 10.0] {
                    let x = add_awgn(&with_envelope(&x0, &|i| g[i]), snr, 11);
                    let s = Signal::new(x, sr, "fade");
                    let o = classify(&s, &p);
                    let tag = format!(
                        "{name} {} {cname} {snr} dB",
                        if at_fd { "@Fd" } else { "@8000" }
                    );
                    line(&tag, &o);
                    if o.dominant == Some(ChannelMod::Qam)
                        || !o.dominant.is_none_or(|d| ok.contains(&d))
                    {
                        fails.push(format!("{tag}: dominant {:?}", o.dominant));
                    }
                    let q = qam_count(&o);
                    if q * 10 > o.channels.max(1) {
                        fails.push(format!("{tag}: {q}/{} channels QAM", o.channels));
                    }
                }
            }
        }
    }
    assert!(fails.is_empty(), "\n{}", fails.join("\n"));
}

/// SNR 0…10 dB: the dominant class is the true one or Unknown, never another class.
#[test]
fn snr_sweep_never_wrong_confident_class() {
    let mut fails = Vec::new();
    let mut cases: Vec<(String, OfdmParams, Vec<ChannelMod>)> = vec![
        (
            "WinDRM@Fd".into(),
            {
                let mut p = OfdmParams::windrm(8000.0);
                p.sample_rate = p.fd;
                p
            },
            vec![ChannelMod::Qpsk, ChannelMod::QpskOrPi4],
        ),
        (
            "MIL-39@8000".into(),
            OfdmParams::mil39(8000.0),
            vec![
                ChannelMod::Qpsk,
                ChannelMod::Dqpsk,
                ChannelMod::QpskOrPi4,
                ChannelMod::DqpskOrPi4,
            ],
        ),
        (
            "CIS-12@Fd".into(),
            OfdmParams::cis12(7200.0),
            vec![
                ChannelMod::Qpsk,
                ChannelMod::Dqpsk,
                ChannelMod::QpskOrPi4,
                ChannelMod::DqpskOrPi4,
            ],
        ),
        (
            "DRM@Fd".into(),
            OfdmParams::drm(12000.0),
            vec![ChannelMod::Qam],
        ),
        (
            "test2@Fd".into(),
            OfdmParams::test2(),
            vec![
                ChannelMod::Pi4Dqpsk,
                ChannelMod::QpskOrPi4,
                ChannelMod::DqpskOrPi4,
            ],
        ),
    ];
    for (m, ok) in [
        (OfdmModulation::Bpsk, vec![ChannelMod::Bpsk]),
        (OfdmModulation::Psk8, vec![ChannelMod::Psk8]),
        (OfdmModulation::Qam16, vec![ChannelMod::Qam]),
        (
            OfdmModulation::Dbpsk,
            vec![ChannelMod::Bpsk, ChannelMod::Dbpsk],
        ),
    ] {
        let mut p = OfdmParams::test2();
        p.modulation = m;
        cases.push((format!("test2 {m:?}@Fd"), p, ok));
    }
    for (name, base, ok) in &cases {
        for snr in [10.0, 8.0, 6.0, 4.0, 2.0, 0.0] {
            let mut p = base.clone().with_duration(20.0);
            p.offset_hz = 2.1;
            let s = Signal::new(add_awgn(&sa_gen::ofdm(&p), snr, 21), p.sample_rate, "s");
            let o = classify(&s, &p);
            let tag = format!("{name} {snr} dB");
            line(&tag, &o);
            let fine = o
                .dominant
                .is_none_or(|d| d == ChannelMod::Unknown || ok.contains(&d));
            if !fine {
                fails.push(format!(
                    "{tag}: wrong confident class {:?} ({:?})",
                    o.dominant, o.counts
                ));
            }
            // Per channel: no class outside {true, Unknown, Pilot} on more than 10 %.
            let wrong: usize = o
                .counts
                .iter()
                .filter(|c| {
                    !(ok.contains(&c.0) || c.0 == ChannelMod::Unknown || c.0 == ChannelMod::Pilot)
                })
                .map(|c| c.1)
                .sum();
            if wrong * 10 > o.channels.max(1) {
                fails.push(format!(
                    "{tag}: {wrong}/{} channels with a wrong class ({:?})",
                    o.channels, o.counts
                ));
            }
        }
    }
    assert!(fails.is_empty(), "\n{}", fails.join("\n"));
}

/// DRM 16-QAM at 10 dB on a 10 s record (the developer saw Unknown): QAM expected, Unknown
/// tolerated only if reported; any other class is a failure.
#[test]
fn drm_qam_10db_10s() {
    let mut fails = Vec::new();
    for (sr, dur) in [(12000.0, 10.0), (11025.0, 10.0), (12000.0, 20.0)] {
        for seed in 0..3u64 {
            let mut p = OfdmParams::drm(sr).with_duration(dur);
            p.seed = 40 + seed;
            p.offset_hz = 4.4;
            let s = Signal::new(add_awgn(&sa_gen::ofdm(&p), 10.0, 60 + seed), sr, "drm");
            let o = classify(&s, &p);
            let tag = format!("DRM {sr} {dur} s 10 dB s{seed}");
            line(&tag, &o);
            if !o
                .dominant
                .is_none_or(|d| d == ChannelMod::Qam || d == ChannelMod::Unknown)
            {
                fails.push(format!("{tag}: {:?}", o.dominant));
            }
        }
    }
    assert!(fails.is_empty(), "\n{}", fails.join("\n"));
}

/// Short CP (LG 2 or 1 of LU 128 / 80): the per-channel noise estimate is unavailable, the
/// classifier falls back; with noise it must not call QPSK "QAM" (and SNR/κ are reported as
/// not measurable rather than as a clean channel).
#[test]
fn short_cp_noise_estimate_unavailable() {
    let mut fails = Vec::new();
    for (name, fd, lu, lg, ch, fb) in [
        ("LU128 LG2", 8000.0, 128usize, 2usize, 40usize, 10i64),
        ("LU80 LG1", 6400.0, 80, 1, 30, 5),
        ("LU80 LG3", 6400.0, 80, 3, 30, 5),
    ] {
        for snr in [None, Some(20.0), Some(10.0)] {
            let mut p = OfdmParams::test2();
            p.fd = fd;
            p.sample_rate = fd;
            p.lu = lu;
            p.lg = lg;
            p.channels = ch;
            p.first_bin = fb;
            p.modulation = OfdmModulation::Qpsk;
            p.offset_hz = 1.3;
            let p = p.with_duration(20.0);
            let mut x = sa_gen::ofdm(&p);
            if let Some(v) = snr {
                x = add_awgn(&x, v, 5);
            }
            let s = Signal::new(x, fd, "short");
            let o = classify(&s, &p);
            let tag = format!("{name} {snr:?}");
            line(&tag, &o);
            if !o.dominant.is_none_or(|d| {
                matches!(
                    d,
                    ChannelMod::Qpsk | ChannelMod::QpskOrPi4 | ChannelMod::Unknown
                )
            }) {
                fails.push(format!("{tag}: dominant {:?} ({:?})", o.dominant, o.counts));
            }
            // Per channel (round 7): only QPSK or Unknown, no QAM channel at all.
            let bad: usize = o
                .counts
                .iter()
                .filter(|c| {
                    !matches!(
                        c.0,
                        ChannelMod::Qpsk | ChannelMod::QpskOrPi4 | ChannelMod::Unknown
                    )
                })
                .map(|c| c.1)
                .sum();
            if bad > 0 {
                fails.push(format!(
                    "{tag}: {bad} channels neither QPSK nor Unknown ({:?})",
                    o.counts
                ));
            }
            // A noisy record must not be reported with an infinite channel SNR (n/a is NaN).
            if snr.is_some() && o.snr_med.is_infinite() {
                fails.push(format!(
                    "{tag}: noisy record reported with infinite channel SNR"
                ));
            }
        }
    }
    assert!(fails.is_empty(), "\n{}", fails.join("\n"));
}
