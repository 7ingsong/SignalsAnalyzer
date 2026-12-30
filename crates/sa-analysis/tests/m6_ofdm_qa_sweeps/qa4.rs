//! Tester M6, round 5 — what the user sees after fix round 4 (the fine stage falls back to
//! the CP value more often at SR ≠ Fd without a K snap): Find CT → ADP → Channels on the §14
//! presets (WinDRM, MIL-39, CIS-12, DRM, TANDEM) at SR = Fd and at common rates (8000, 12000
//! / 11025, 16000 Hz), clean / 20 / 10 dB: correct LU/LG/K, channel count, modulation, and an
//! honest offset (fine ≤ 0.1 Hz and ≤ max(2·U, 0.002); CP fallback ≤ 2·U). The offset
//! precision per (SR = / ≠ Fd, SNR) is printed (`--nocapture`).

#![allow(clippy::neg_cmp_op_on_partial_ord, clippy::type_complexity)]

use sa_analysis::ofdm::channels::ChannelMod;
use sa_analysis::ofdm::{self, CtParams, OfdmAdpParams};
use sa_core::{Selection, Signal};
use sa_dsp::no_progress;
use sa_gen::{OfdmModulation, OfdmParams, add_awgn};

fn wrap(x: f64, p: f64) -> f64 {
    let r = x.rem_euclid(p);
    if r > p / 2.0 { r - p } else { r }
}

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

struct Row {
    cts: Vec<(usize, usize, usize)>,
    k: f64,
    kf: Vec<(Option<(u64, u64)>, bool)>,
    ch: Vec<usize>,
    methods: Vec<&'static str>,
    err: f64,
    u_min: f64,
    u_max: f64,
}

impl Default for Row {
    fn default() -> Self {
        Row {
            cts: Vec::new(),
            k: 0.0,
            kf: Vec::new(),
            ch: Vec::new(),
            methods: Vec::new(),
            err: 0.0,
            u_min: f64::INFINITY,
            u_max: 0.0,
        }
    }
}

#[derive(Default)]
struct Stat {
    errs: Vec<f64>,
    us: Vec<f64>,
    fine: usize,
    cp: usize,
}

fn q(v: &mut [f64], f: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    v.get(((v.len().max(1) - 1) as f64 * f).round() as usize)
        .copied()
        .unwrap_or(f64::NAN)
}

#[test]
fn user_view_presets_find_ct_adp_channels() {
    let mut fails = Vec::new();
    // (name, preset at sr, common rates, acceptable dominant modulations)
    let presets: Vec<(&str, fn(f64) -> OfdmParams, Vec<f64>, Vec<ChannelMod>)> = vec![
        (
            "WinDRM",
            OfdmParams::windrm,
            vec![8000.0, 12000.0],
            vec![ChannelMod::Qpsk, ChannelMod::QpskOrPi4],
        ),
        (
            "MIL-39",
            OfdmParams::mil39,
            vec![8000.0, 12000.0],
            vec![
                ChannelMod::Qpsk,
                ChannelMod::Dqpsk,
                ChannelMod::QpskOrPi4,
                ChannelMod::DqpskOrPi4,
            ],
        ),
        (
            "CIS-12",
            OfdmParams::cis12,
            vec![8000.0, 12000.0],
            vec![
                ChannelMod::Qpsk,
                ChannelMod::Dqpsk,
                ChannelMod::QpskOrPi4,
                ChannelMod::DqpskOrPi4,
            ],
        ),
        (
            "DRM",
            OfdmParams::drm,
            vec![11025.0, 16000.0],
            vec![ChannelMod::Qam],
        ),
        (
            "TANDEM",
            tandem,
            vec![7500.0, 12000.0],
            vec![ChannelMod::Qpsk, ChannelMod::QpskOrPi4],
        ),
    ];
    // Stats per (at_fd, snr).
    let mut stats: Vec<((bool, &str), Stat)> = Vec::new();
    for (name, mk, rates, mods) in &presets {
        let fd = mk(8000.0).fd;
        let mut srs = vec![fd];
        srs.extend(rates.iter().copied());
        for sr in srs {
            let at_fd = (sr - fd).abs() < 1e-9 * fd;
            for snr in [None, Some(20.0), Some(10.0)] {
                let mut row = Row::default();
                for seed in 0..3u64 {
                    let mut p = mk(sr).with_duration(20.0);
                    p.seed = 70 + seed;
                    p.offset_hz = (0.37 - 0.29 * seed as f64) * p.shift();
                    let mut x = sa_gen::ofdm(&p);
                    if let Some(sn) = snr {
                        x = add_awgn(&x, sn, 170 + seed);
                    }
                    let s = Signal::new(x, sr, *name);
                    let tag = format!(
                        "{name} SR {sr:.2} ({}) {} s{seed}",
                        if at_fd { "=Fd" } else { "≠Fd" },
                        snr.map_or("clean".to_string(), |v| format!("{v} dB"))
                    );
                    let pr = ofdm::prepare(&s, &Selection::default(), &no_progress).unwrap();
                    // Find CT: the top (maximum Am) candidate, as the user picks it.
                    let r =
                        ofdm::find_ct(&pr.z, pr.sr, &CtParams::default(), &no_progress).unwrap();
                    let c = r.candidates[0];
                    let ls_true = p.ls() as f64 * sr / p.fd;
                    let lu_true = p.lu as f64 * sr / p.fd;
                    if at_fd && (c.lu, c.lg) != (p.lu, p.lg) {
                        fails.push(format!(
                            "{tag}: Find CT {}/{} (want {}/{})",
                            c.lu, c.lg, p.lu, p.lg
                        ));
                        continue;
                    }
                    if (c.ls as f64 - ls_true).abs() > 1.5 || (c.lu as f64 - lu_true).abs() > 1.5 {
                        fails.push(format!(
                            "{tag}: Find CT LU {} LS {} (want ≈{lu_true:.2}/{ls_true:.2})",
                            c.lu, c.ls
                        ));
                        continue;
                    }
                    // ADP.
                    let mut ap = OfdmAdpParams::new(c.lu, c.lg);
                    ap.ls = Some(c.ls as f64);
                    ap.band = pr.band;
                    let a = ofdm::ofdm_adp(&pr.z, pr.sr, pr.real, &ap, &no_progress).unwrap();
                    let br_rel = (a.br - p.br()).abs() / p.br();
                    if !(br_rel <= 1e-5) {
                        fails.push(format!("{tag}: Br rel {br_rel:.1e}"));
                    }
                    if !((a.k - p.k()).abs() <= 2e-3) {
                        fails.push(format!("{tag}: K {:.5} (want {:.5})", a.k, p.k()));
                    }
                    if !((a.lu_frac - lu_true).abs() / lu_true <= 5e-4) {
                        fails.push(format!(
                            "{tag}: LU frac {:.4} (want {lu_true:.4})",
                            a.lu_frac
                        ));
                    }
                    if let Some(k) = a.k_frac
                        && k != ofdm::reduce(p.lg as u64, p.lu as u64)
                    {
                        fails.push(format!(
                            "{tag}: wrong K snap {k:?} (proven {})",
                            a.k_frac_proven
                        ));
                    }
                    if a.k_frac_proven && a.k_frac.is_none() {
                        fails.push(format!("{tag}: k_frac_proven without k_frac"));
                    }
                    if a.channels != p.channels {
                        fails.push(format!(
                            "{tag}: ADP channels {} (want {})",
                            a.channels, p.channels
                        ));
                    }
                    // Honest offset.
                    let e = wrap(a.offset_hz - p.offset_hz, p.shift()).abs();
                    let u = a.offset_unc_hz;
                    let fine = a.offset_method != "CP";
                    if fine {
                        if !(e <= 0.1) || !(e <= (2.0 * u).max(0.002)) {
                            fails.push(format!(
                                "{tag}: confident wrong fine offset err {e:.4} U {u:.4} ({})",
                                a.offset_method
                            ));
                        }
                    } else if !(e <= 2.0 * u) {
                        fails.push(format!("{tag}: CP offset err {e:.4} > 2·U ({u:.4})"));
                    }
                    if !(u > 0.0 && u.is_finite()) {
                        fails.push(format!("{tag}: U {u}"));
                    }
                    row.cts.push((c.lu, c.lg, c.ls));
                    row.k = a.k;
                    row.kf.push((a.k_frac, a.k_frac_proven));
                    row.ch.push(a.channels);
                    row.methods.push(if fine { "fine" } else { "CP" });
                    row.err = row.err.max(e);
                    row.u_max = row.u_max.max(u);
                    row.u_min = row.u_min.min(u);
                    let key = (
                        at_fd,
                        match snr {
                            None => "clean",
                            Some(v) if v > 15.0 => "20 dB",
                            _ => "10 dB",
                        },
                    );
                    let st = match stats.iter_mut().find(|(k, _)| *k == key) {
                        Some((_, s)) => s,
                        None => {
                            stats.push((key, Stat::default()));
                            &mut stats.last_mut().unwrap().1
                        }
                    };
                    st.errs.push(e);
                    st.us.push(u);
                    if fine {
                        st.fine += 1;
                    } else {
                        st.cp += 1;
                    }
                    if seed == 0 || e > 0.05 {
                        eprintln!(
                            "{tag}: CT {}/{}/{} Am {:.3} | Br rel {br_rel:.1e} K {:.5} LU {:.4} \
                             k_frac {:?} ch {} | offset err {e:.4} U {u:.4} ({})",
                            c.lu,
                            c.lg,
                            c.ls,
                            c.am,
                            a.k,
                            a.lu_frac,
                            a.k_frac,
                            a.channels,
                            a.offset_method
                        );
                    }
                    // Channels with the ADP values (what double-click opens).
                    let cp = ofdm::ChannelParams::from_adp(&a, pr.band);
                    let ch =
                        ofdm::analyze_channels(&pr.z, pr.sr, pr.real, &cp, &no_progress).unwrap();
                    if ch.channel_bins.len() != p.channels {
                        fails.push(format!(
                            "{tag}: Channels {} (want {})",
                            ch.channel_bins.len(),
                            p.channels
                        ));
                    }
                    let dm = ch.dominant_modulation();
                    if !dm.is_some_and(|d| mods.contains(&d)) {
                        fails.push(format!("{tag}: dominant modulation {dm:?}"));
                    }
                    if *name == "WinDRM" && ch.pilots.len() != 3 {
                        fails.push(format!("{tag}: {} pilots (want 3)", ch.pilots.len()));
                    }
                    if *name == "DRM" && ch.service != Some((15, (15 - ch_first(&ch, &p)) % 15)) {
                        // Logged only: the service-symbol phase depends on the first analysed
                        // symbol; existence is what matters.
                        if ch.service.is_none() {
                            fails.push(format!("{tag}: DRM service symbols not found"));
                        }
                    }
                }
                let fines = row.methods.iter().filter(|m| **m == "fine").count();
                eprintln!(
                    "TABLE | {name:<6} | {sr:>9.2} {} | {:<5} | CT LU/LG/LS {:?} | K {:.5} | \
                     k_frac/proven {:?} | ch {:?} (want {}) | fine {fines}/{} CP {} | max err \
                     {:.4} Hz | U {:.4}…{:.4} Hz",
                    if at_fd { "=Fd" } else { "≠Fd" },
                    snr.map_or("clean".to_string(), |v| format!("{v} dB")),
                    row.cts,
                    row.k,
                    row.kf,
                    row.ch,
                    mk(sr).channels,
                    row.methods.len(),
                    row.methods.len() - fines,
                    row.err,
                    row.u_min,
                    row.u_max
                );
            }
        }
    }
    for ((at_fd, snr), st) in &mut stats {
        let n = st.errs.len();
        let (med, p95, max) = (
            q(&mut st.errs, 0.5),
            q(&mut st.errs, 0.95),
            q(&mut st.errs, 1.0),
        );
        let (umed, umax) = (q(&mut st.us, 0.5), q(&mut st.us, 1.0));
        eprintln!(
            "OFFSET PRECISION {} {snr}: n {n} | err median {med:.4} p95 {p95:.4} max {max:.4} Hz | \
             U median {umed:.4} max {umax:.4} Hz | fine {} CP {}",
            if *at_fd { "SR = Fd" } else { "SR ≠ Fd" },
            st.fine,
            st.cp
        );
    }
    assert!(fails.is_empty(), "\n{}", fails.join("\n"));
}

/// Index offset of the first analysed DRM symbol (only used to log the service phase).
fn ch_first(ch: &ofdm::ChannelAnalysis, p: &OfdmParams) -> usize {
    let ls = p.ls() as f64 * ch.sr / p.fd;
    ((ch.symbol_starts.first().copied().unwrap_or(0.0)) / ls).floor() as usize % 15
}
