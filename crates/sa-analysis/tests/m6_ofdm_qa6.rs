//! Tester M6, round 7 — occupancy with OCC_MIN_GAP_DB = 4.5 dB (boosted pilots in a tight H
//! band, a 6 dB tilt across the channels, missing channels inside the band) and the
//! classifier under a residual offset of ±U from the CP fallback (QPSK must not become
//! π/4-DQPSK and vice versa). Results are printed (`--nocapture`).

#![allow(clippy::neg_cmp_op_on_partial_ord, clippy::type_complexity)]

use sa_analysis::ofdm::channels::ChannelMod;
use sa_analysis::ofdm::{self, CtParams, OfdmAdpParams};
use sa_core::{Samples, Selection, Signal};
use sa_dsp::no_progress;
use sa_gen::{OfdmModulation, OfdmParams, add_awgn};

struct Run {
    adp_channels: usize,
    adp_bins: (i64, i64),
    ch_bins: Vec<i64>,
    dominant: Option<ChannelMod>,
    counts: Vec<(ChannelMod, usize)>,
    offset: f64,
    unc: f64,
    method: String,
}

/// Find CT (true family in the top 3, else true lengths) → ADP → Channels, optionally with an
/// extra virtual-shift error `d_off` (Hz) added to the ADP offset for the channel analysis.
fn run(s: &Signal, p: &OfdmParams, band: Option<(f64, f64)>, d_off: f64) -> Run {
    let sel = band.map_or(Selection::default(), |(a, b)| {
        Selection::default().with_freq(a, b)
    });
    let pr = ofdm::prepare(s, &sel, &no_progress).unwrap();
    let ls_t = p.ls() as f64 * s.info.sample_rate / p.fd;
    let lu_t = p.lu as f64 * s.info.sample_rate / p.fd;
    let r = ofdm::find_ct(&pr.z, pr.sr, &CtParams::default(), &no_progress).ok();
    let hit = r.and_then(|r| {
        r.candidates
            .iter()
            .take(3)
            .find(|c| (c.ls as f64 - ls_t).abs() <= 1.5 && (c.lu as f64 - lu_t).abs() <= 1.5)
            .copied()
    });
    let (lu, lg, ls) = match hit {
        Some(c) => (c.lu, c.lg, c.ls as f64),
        None => {
            let l = lu_t.round() as usize;
            (l, (ls_t.round() as usize) - l, ls_t)
        }
    };
    let mut ap = OfdmAdpParams::new(lu, lg);
    ap.ls = Some(ls);
    ap.band = pr.band;
    let a = ofdm::ofdm_adp(&pr.z, pr.sr, pr.real, &ap, &no_progress).unwrap();
    let mut cp = ofdm::ChannelParams::from_adp(&a, pr.band);
    cp.offset_hz = a.offset_hz + d_off;
    let ch = ofdm::analyze_channels(&pr.z, pr.sr, pr.real, &cp, &no_progress).unwrap();
    let mut counts: Vec<(ChannelMod, usize)> = Vec::new();
    for m in &ch.modulation {
        match counts.iter_mut().find(|c| c.0 == m.modulation) {
            Some(c) => c.1 += 1,
            None => counts.push((m.modulation, 1)),
        }
    }
    Run {
        adp_channels: a.channels,
        adp_bins: (a.first_bin, a.last_bin),
        ch_bins: ch.channel_bins.clone(),
        dominant: ch.dominant_modulation(),
        counts,
        offset: a.offset_hz,
        unc: a.offset_unc_hz,
        method: a.offset_method.clone(),
    }
}

/// Sum of single-channel OFDM signals with per-channel gains (dB); `None` = channel absent.
/// Same symbol timing (same Fd/LU/LG/SR), independent data per channel.
fn shaped(p: &OfdmParams, gains_db: &[Option<f64>]) -> Samples {
    let n = p.len();
    let mut acc = vec![0.0f64; n];
    let mut acc_c = vec![(0.0f64, 0.0f64); n];
    for (c, g) in gains_db.iter().enumerate() {
        let Some(g) = g else { continue };
        let mut q = p.clone();
        q.channels = 1;
        q.first_bin = p.first_bin + c as i64;
        q.pilots = Vec::new();
        q.seed = p.seed * 1000 + c as u64;
        q.amp = 0.25 / (p.channels as f64).sqrt();
        let a = 10f64.powf(g / 20.0);
        match sa_gen::ofdm(&q) {
            Samples::Real(v) => v
                .iter()
                .zip(acc.iter_mut())
                .for_each(|(x, o)| *o += a * f64::from(*x)),
            Samples::Complex(v) => v.iter().zip(acc_c.iter_mut()).for_each(|(x, o)| {
                o.0 += a * f64::from(x.re);
                o.1 += a * f64::from(x.im);
            }),
        }
    }
    if p.complex {
        acc_c
            .iter()
            .map(|&(re, im)| sa_core::Complex32::new(re as f32, im as f32))
            .collect::<Vec<_>>()
            .into()
    } else {
        acc.iter().map(|&v| v as f32).collect::<Vec<f32>>().into()
    }
}

fn presets() -> Vec<(&'static str, OfdmParams)> {
    vec![
        ("test2@Fd", OfdmParams::test2()),
        ("WinDRM@8000", OfdmParams::windrm(8000.0)),
        ("MIL-39@8000", OfdmParams::mil39(8000.0)),
    ]
}

/// Boosted pilots (+4…+8 dB) in a tight H band (channel span ± ½ Shift): the full channel
/// count, never only the pilots.
#[test]
fn boosted_pilots_tight_band() {
    let mut fails = Vec::new();
    for (name, base) in presets() {
        for boost_db in [4.0, 6.0, 8.0] {
            for snr in [20.0, 10.0] {
                let mut p = base.clone().with_duration(20.0);
                let np = 3usize;
                p.pilots = (0..np)
                    .map(|i| (2 * i + 1) * p.channels / (2 * np))
                    .collect();
                p.pilot_boost = 10f64.powf(boost_db / 20.0);
                p.offset_hz = 0.0;
                let lo = p.channel_freq(0) - 0.5 * p.shift();
                let hi = p.channel_freq(p.channels - 1) + 0.5 * p.shift();
                let s = Signal::new(add_awgn(&sa_gen::ofdm(&p), snr, 3), p.sample_rate, "pil");
                let r = run(&s, &p, Some((lo, hi)), 0.0);
                let tag = format!("{name} pilots +{boost_db} dB {snr} dB band {lo:.0}–{hi:.0}");
                eprintln!(
                    "{tag}: ADP ch {} bins {:?} | Channels {} | dominant {:?} {:?}",
                    r.adp_channels,
                    r.adp_bins,
                    r.ch_bins.len(),
                    r.dominant,
                    r.counts
                );
                if r.adp_channels != p.channels || r.ch_bins.len() != p.channels {
                    fails.push(format!(
                        "{tag}: ADP {} / Channels {} (want {})",
                        r.adp_channels,
                        r.ch_bins.len(),
                        p.channels
                    ));
                }
                if r.ch_bins.len() <= np {
                    fails.push(format!("{tag}: only the pilots counted"));
                }
            }
        }
    }
    assert!(fails.is_empty(), "\n{}", fails.join("\n"));
}

/// A 6 dB (and 9 dB) linear-in-dB tilt across the channels (receiver filter slope), with and
/// without a tight H band: all channels counted.
#[test]
fn tilted_spectrum() {
    let mut fails = Vec::new();
    for (name, base) in presets() {
        for tilt in [6.0, 9.0, -6.0] {
            for snr in [20.0, 10.0] {
                for tight in [false, true] {
                    let mut p = base.clone().with_duration(20.0);
                    p.pilots = Vec::new();
                    let nc = p.channels;
                    let gains: Vec<Option<f64>> = (0..nc)
                        .map(|c| Some(tilt * (c as f64 / (nc - 1) as f64 - 0.5)))
                        .collect();
                    let s =
                        Signal::new(add_awgn(&shaped(&p, &gains), snr, 4), p.sample_rate, "tilt");
                    let band = tight.then(|| {
                        (
                            p.channel_freq(0) - 0.5 * p.shift(),
                            p.channel_freq(nc - 1) + 0.5 * p.shift(),
                        )
                    });
                    let r = run(&s, &p, band, 0.0);
                    let tag = format!(
                        "{name} tilt {tilt:+} dB {snr} dB {}",
                        if tight { "tight H" } else { "full" }
                    );
                    eprintln!(
                        "{tag}: ADP ch {} bins {:?} | Channels {} | dominant {:?}",
                        r.adp_channels,
                        r.adp_bins,
                        r.ch_bins.len(),
                        r.dominant
                    );
                    if r.adp_channels != nc || r.ch_bins.len() != nc {
                        fails.push(format!(
                            "{tag}: ADP {} / Channels {} (want {nc})",
                            r.adp_channels,
                            r.ch_bins.len()
                        ));
                    }
                }
            }
        }
    }
    assert!(fails.is_empty(), "\n{}", fails.join("\n"));
}

/// One or two channels missing inside the band: the count is channels − missing and the
/// missing bins are not listed.
#[test]
fn missing_channels_inside_band() {
    let mut fails = Vec::new();
    for (name, base) in presets() {
        let nc = base.channels;
        for missing in [
            vec![nc / 2],
            vec![nc / 3, 2 * nc / 3],
            vec![nc / 2, nc / 2 + 1],
        ] {
            for snr in [20.0, 10.0] {
                let mut p = base.clone().with_duration(20.0);
                p.pilots = Vec::new();
                let gains: Vec<Option<f64>> = (0..nc)
                    .map(|c| {
                        if missing.contains(&c) {
                            None
                        } else {
                            Some(0.0)
                        }
                    })
                    .collect();
                let s = Signal::new(add_awgn(&shaped(&p, &gains), snr, 5), p.sample_rate, "miss");
                let r = run(&s, &p, None, 0.0);
                let want = nc - missing.len();
                let miss_bins: Vec<i64> = missing.iter().map(|&c| p.first_bin + c as i64).collect();
                let listed: Vec<i64> = miss_bins
                    .iter()
                    .filter(|b| r.ch_bins.contains(b))
                    .copied()
                    .collect();
                let tag = format!("{name} missing {missing:?} {snr} dB");
                eprintln!(
                    "{tag}: ADP ch {} | Channels {} | missing bins {miss_bins:?} listed {listed:?}",
                    r.adp_channels,
                    r.ch_bins.len()
                );
                if r.ch_bins.len() != want || !listed.is_empty() {
                    fails.push(format!(
                        "{tag}: Channels {} (want {want}), missing bins listed {listed:?}",
                        r.ch_bins.len()
                    ));
                }
                if r.adp_channels != want {
                    fails.push(format!(
                        "{tag}: ADP channels {} (want {want})",
                        r.adp_channels
                    ));
                }
            }
        }
    }
    assert!(fails.is_empty(), "\n{}", fails.join("\n"));
}

/// Residual offset of ±U (and ±0.2 Hz) on the virtual shift: QPSK/DQPSK presets never become
/// π/4-DQPSK, π/4-DQPSK never becomes QPSK/DQPSK (Unknown allowed).
#[test]
fn residual_offset_does_not_flip_pi4() {
    let mut fails = Vec::new();
    let psk = [
        ChannelMod::Qpsk,
        ChannelMod::Dqpsk,
        ChannelMod::QpskOrPi4,
        ChannelMod::DqpskOrPi4,
        ChannelMod::Unknown,
        ChannelMod::Pilot,
    ];
    let pi4 = [
        ChannelMod::Pi4Dqpsk,
        ChannelMod::QpskOrPi4,
        ChannelMod::DqpskOrPi4,
        ChannelMod::Unknown,
        ChannelMod::Pilot,
    ];
    let mut cases: Vec<(&str, OfdmParams, &[ChannelMod])> = vec![
        ("MIL-39@8000", OfdmParams::mil39(8000.0), &psk),
        (
            "MIL-39@Fd",
            {
                let mut p = OfdmParams::mil39(8000.0);
                p.sample_rate = p.fd;
                p
            },
            &psk,
        ),
        ("WinDRM@8000", OfdmParams::windrm(8000.0), &psk),
        ("test2@Fd", OfdmParams::test2(), &pi4),
        (
            "test2@8000",
            {
                let mut p = OfdmParams::test2();
                p.sample_rate = 8000.0;
                p
            },
            &pi4,
        ),
    ];
    let mut tandem = OfdmParams::test2();
    tandem.fd = 8000.0;
    tandem.lu = 256;
    tandem.lg = 59;
    tandem.channels = 40;
    tandem.first_bin = 20;
    tandem.modulation = OfdmModulation::Qpsk;
    tandem.sample_rate = 7500.0;
    cases.push(("TANDEM@7500", tandem, &psk));
    for (name, base, ok) in &cases {
        for snr in [20.0, 10.0] {
            let mut p = base.clone().with_duration(20.0);
            p.offset_hz = 5.0;
            let s = Signal::new(add_awgn(&sa_gen::ofdm(&p), snr, 9), p.sample_rate, "res");
            let r0 = run(&s, &p, None, 0.0);
            for d in [r0.unc, -r0.unc, 0.2, -0.2, 2.0 * r0.unc] {
                let r = run(&s, &p, None, d);
                let tag = format!(
                    "{name} {snr} dB δ {d:+.4} Hz (ADP offset {:+.4}, U {:.4}, {})",
                    r0.offset, r0.unc, r0.method
                );
                let wrong: usize = r
                    .counts
                    .iter()
                    .filter(|c| !ok.contains(&c.0))
                    .map(|c| c.1)
                    .sum();
                eprintln!("{tag}: dominant {:?} {:?}", r.dominant, r.counts);
                if !r.dominant.is_none_or(|m| ok.contains(&m)) {
                    fails.push(format!("{tag}: dominant {:?}", r.dominant));
                }
                if wrong * 10 > r.ch_bins.len().max(1) {
                    fails.push(format!("{tag}: {wrong} channels flipped ({:?})", r.counts));
                }
            }
        }
    }
    assert!(fails.is_empty(), "\n{}", fails.join("\n"));
}
