//! M6 OFDM golden tests on the synthetic equivalents of the REQUIREMENTS §14 reference
//! signals: Find CT (O-1…O-5), ADP (O-10, O-11), Calculator K and Resample to Fd (O-20…O-23),
//! channel analysis (O-30…O-36) and pseudo-OFDM (O-35).

use sa_analysis::ofdm::channels::{ChannelMod, PilotModel, angle_clusters};
use sa_analysis::ofdm::{self, CtParams, KListParams, OfdmAdpParams, Prepared};
use sa_analysis::{OpKind, Operation};
use sa_core::{Selection, Signal, SignalParams};
use sa_dsp::no_progress;
use sa_gen::{OfdmParams, add_awgn};

fn signal(p: &OfdmParams, snr: Option<f64>) -> Signal {
    let mut x = sa_gen::ofdm(p);
    if let Some(s) = snr {
        x = add_awgn(&x, s, 77);
    }
    Signal::new(x, p.sample_rate, "ofdm")
}

fn prep(s: &Signal) -> Prepared {
    ofdm::prepare(s, &Selection::default(), &no_progress).unwrap()
}

fn find(pr: &Prepared) -> ofdm::CtResult {
    ofdm::find_ct(&pr.z, pr.sr, &CtParams::default(), &no_progress).unwrap()
}

fn adp(pr: &Prepared, lu: usize, lg: usize, ls: f64) -> ofdm::OfdmAdpResult {
    let mut p = OfdmAdpParams::new(lu, lg);
    p.ls = Some(ls);
    p.band = pr.band;
    ofdm::ofdm_adp(&pr.z, pr.sr, pr.real, &p, &no_progress).unwrap()
}

/// The top Find CT candidate (or one of the top 3) has the K of the reference.
fn assert_family(r: &ofdm::CtResult, k: f64, tol: f64, what: &str) -> ofdm::CtCandidate {
    let c = r
        .candidates
        .iter()
        .take(3)
        .find(|c| (c.k - k).abs() <= tol)
        .unwrap_or_else(|| panic!("{what}: K {k} not in the top 3: {:?}", &r.candidates[..3]));
    *c
}

#[test]
fn windrm_like_full_workflow() {
    // Recorded at 8000 Hz (SR ≠ Fd = 8061.58).
    let p = OfdmParams::windrm(8000.0).with_duration(20.0);
    let s = signal(&p, None);
    let pr = prep(&s);
    let t = std::time::Instant::now();
    let r = find(&pr);
    eprintln!("WinDRM Find CT: {:?}", t.elapsed());
    let c = r.candidates[0];
    // LU ≈ 172·8000/8061.58 = 170.7, LS ≈ 213.4.
    assert!(
        (170..=171).contains(&c.lu) && (213..=214).contains(&c.ls),
        "{c:?}"
    );
    assert!((c.k - 0.25).abs() < 0.01, "{c:?}");
    let a = adp(&pr, c.lu, c.lg, c.ls as f64);
    let rel = (a.br - p.br()).abs() / p.br();
    assert!(rel < 1e-5, "Br {} vs {} ({rel:e})", a.br, p.br());
    // Calculator K: K = 1/4 (WinDRM) at Fd = 215·Br first.
    let kl = ofdm::k_list(&KListParams {
        sr: 8000.0,
        br: a.br,
        shift: Some(a.shift),
        k: None,
        tolerance: 0.003,
    })
    .unwrap();
    let e = &kl.entries[0];
    assert_eq!((e.ls, e.lu, e.lg), (215, 172, 43), "{:?}", &kl.entries[..3]);
    assert!(e.magic.as_deref().unwrap_or("").contains("WinDRM"));
    // Resample to Fd and repeat: exact LU/LG, channels, Br agrees.
    let fd = ofdm::kcalc::fd_for(a.br, e.ls);
    let mut op = Operation::new(OpKind::Resample);
    op.params.sr = Some(fd);
    let d = op
        .apply(
            &s,
            &Selection::default(),
            &SignalParams::default(),
            &no_progress,
        )
        .unwrap();
    let pr2 = prep(&d.signal);
    let r2 = find(&pr2);
    let c2 = r2.candidates[0];
    assert_eq!(
        (c2.lu, c2.lg, c2.ls),
        (172, 43, 215),
        "{:?}",
        &r2.candidates[..3]
    );
    let a2 = adp(&pr2, 172, 43, 215.0);
    let change = ofdm::kcalc::br_change(a.br, a2.br);
    assert!(
        change < 5e-6,
        "Br before {} after {} ({change:e})",
        a.br,
        a2.br
    );
    assert!((a2.br - p.br()).abs() / p.br() < 1e-5);
    assert_eq!(a2.channels, 51);
    assert_eq!(a2.first_bin, 7);
    assert!(
        a2.offset_hz.abs() < 2e-3 * a2.shift,
        "offset {}",
        a2.offset_hz
    );
    eprintln!(
        "WinDRM: Br {:.6} (rel {:.2e}), after Fd {:.6} (change {:.2e}), Shift {:.4}",
        a.br, rel, a2.br, change, a2.shift
    );
}

#[test]
fn mil39_like() {
    let p = OfdmParams::mil39(8000.0).with_duration(20.0);
    let pr = prep(&signal(&p, None));
    let r = find(&pr);
    let c = assert_family(&r, 17.0 / 64.0, 0.01, "MIL-39");
    let a = adp(&pr, c.lu, c.lg, c.ls as f64);
    let rel = (a.br - p.br()).abs() / p.br();
    assert!(rel < 1e-5, "Br {} vs {} ({rel:e})", a.br, p.br());
    assert!((a.k - 17.0 / 64.0).abs() < 2e-3, "K {}", a.k);
    let kl = ofdm::k_list(&KListParams {
        sr: 8000.0,
        br: a.br,
        shift: Some(a.shift),
        k: None,
        tolerance: 0.003,
    })
    .unwrap();
    let hit = kl
        .entries
        .iter()
        .take(5)
        .find(|e| e.k_frac == (17, 64))
        .expect("17/64 in the top 5");
    assert_eq!(hit.magic.as_deref(), Some("MIL-188-110B-39"));
}

#[test]
fn cis12_like_20db() {
    // At Fd: exact lengths; 20 dB SNR (full band).
    let mut p = OfdmParams::cis12(7200.0).with_duration(20.0);
    p.offset_hz = 23.0;
    let pr = prep(&signal(&p, Some(20.0)));
    let r = find(&pr);
    let c = r.candidates[0];
    assert_eq!((c.lu, c.lg), (36, 24), "{:?}", &r.candidates[..3]);
    let a = adp(&pr, 36, 24, 60.0);
    let rel = (a.br - 120.0).abs() / 120.0;
    assert!(rel < 1e-4, "Br {} ({rel:e})", a.br);
    assert!((a.offset_hz - 23.0).abs() < 2e-3 * 200.0, "{}", a.offset_hz);
    assert_eq!(a.channels, 12);
}

#[test]
fn drm_like_pilots_and_qam() {
    let p = OfdmParams::drm(12000.0).with_duration(12.0);
    let pr = prep(&signal(&p, Some(30.0)));
    let r = find(&pr);
    let c = r.candidates[0];
    assert_eq!((c.lu, c.lg), (288, 32), "{:?}", &r.candidates[..3]);
    assert!((c.k - 1.0 / 9.0).abs() < 1e-12);
    let a = adp(&pr, 288, 32, 320.0);
    assert!((a.br - 37.5).abs() / 37.5 < 1e-5, "{}", a.br);
    assert_eq!(a.channels, 101);
    let mut cp = ofdm::ChannelParams::new(288, 32, a.ls, a.timing);
    cp.offset_hz = a.offset_hz;
    let ch = ofdm::analyze_channels(&pr.z, pr.sr, true, &cp, &no_progress).unwrap();
    let pilots: Vec<i64> = ch.pilots.iter().map(|p| p.bin).collect();
    assert_eq!(pilots, vec![39, 72, 105]);
    assert_eq!(ch.service, Some((15, 0)));
    assert_eq!(ch.model, PilotModel::C);
    assert_eq!(ch.dominant_modulation(), Some(ChannelMod::Qam));
}

#[test]
fn test2_like_pi4_dqpsk() {
    let p = OfdmParams::test2().with_duration(10.0);
    let pr = prep(&signal(&p, Some(25.0)));
    let r = find(&pr);
    let c = r.candidates[0];
    assert_eq!((c.lu, c.lg, c.ls), (80, 16, 96));
    let a = adp(&pr, 80, 16, 96.0);
    assert!((a.br - p.br()).abs() / p.br() < 1e-5);
    assert_eq!(a.channels, 30);
    assert!((a.shift - 80.0).abs() < 0.05);
    // ADP's lattice resolved m with an exact K: the rotation per symbol is known.
    assert_eq!(a.symbol_rotation, Some(0.0));
    let cp = ofdm::ChannelParams::from_adp(&a, pr.band);
    let ch = ofdm::analyze_channels(&pr.z, pr.sr, true, &cp, &no_progress).unwrap();
    assert_eq!(ch.channel_bins.len(), 30);
    assert_eq!(ch.dominant_modulation(), Some(ChannelMod::Pi4Dqpsk));
    for b in [5, 20, 34] {
        assert_eq!(
            angle_clusters(&ch.constellation(b, true, 1, 0, None)),
            4,
            "bin {b}"
        );
    }
    assert_eq!(ch.model, PilotModel::A);
}

#[test]
fn pseudo_ofdm_mt63_like() {
    let g = sa_gen::PseudoOfdmParams::mt63_like(20.0);
    let s = Signal::new(sa_gen::pseudo_ofdm(&g), 8000.0, "mt63");
    let r = ofdm::pseudo_ofdm(
        &s,
        &Selection::default().with_freq(300.0, 1700.0),
        &ofdm::pseudo::PseudoParams {
            min_br: Some(3.0),
            max_br: Some(40.0),
            ..Default::default()
        },
        &no_progress,
    )
    .unwrap();
    assert!((r.spacing_hz - 15.625).abs() < 0.3, "{r:?}");
    assert!((r.br.unwrap() - 10.0).abs() < 0.05);
    assert!(r.channels_counted.abs_diff(64) <= 1);
}

/// Performance of Find CT (O-1 target 4–6 s on 10–30 s at 8 kHz): 30 s WinDRM-like.
#[test]
fn find_ct_performance() {
    let p = OfdmParams::windrm(8000.0).with_duration(30.0);
    let pr = prep(&signal(&p, Some(15.0)));
    let t = std::time::Instant::now();
    let r = find(&pr);
    let dt = t.elapsed();
    eprintln!(
        "Find CT 30 s @ 8 kHz, Br 10–250: {dt:?}, {} pairs, exhaustive {}",
        r.evaluated, r.exhaustive
    );
    assert!((r.candidates[0].k - 0.25).abs() < 0.01);
    // Generous bound for debug builds / CI machines.
    assert!(dt.as_secs_f64() < 60.0);
}

/// 20 dB SNR, SR ≠ Fd: ADP Br within 0.01 % (O-10).
#[test]
fn windrm_like_20db_br() {
    let p = OfdmParams::windrm(8000.0).with_duration(20.0);
    let pr = prep(&signal(&p, Some(20.0)));
    let r = find(&pr);
    let c = assert_family(&r, 0.25, 0.01, "WinDRM 20 dB");
    let a = adp(&pr, c.lu, c.lg, c.ls as f64);
    let rel = (a.br - p.br()).abs() / p.br();
    assert!(rel < 1e-4, "Br {} ({rel:e})", a.br);
}

/// Long symbols (LS 5120, Br 1.5625 Bd) over a wide LS range: the periodogram-pruned path
/// (O-2: LS up to 32000).
#[test]
fn long_symbols_pruned_search() {
    let mut p = OfdmParams::test2();
    p.fd = 8000.0;
    p.lu = 4096;
    p.lg = 1024;
    p.channels = 400;
    p.first_bin = 300;
    p.complex = true;
    p.sample_rate = 8000.0;
    let p = p.with_duration(40.0);
    let pr = prep(&signal(&p, Some(20.0)));
    let t = std::time::Instant::now();
    let r = ofdm::find_ct(
        &pr.z,
        pr.sr,
        &CtParams {
            min_br: 0.5,
            max_br: 5.0,
            symbols: 40,
            ..Default::default()
        },
        &no_progress,
    )
    .unwrap();
    eprintln!(
        "long symbols: {:?}, exhaustive {}",
        t.elapsed(),
        r.exhaustive
    );
    let c = r.candidates[0];
    assert_eq!(
        (c.lu, c.lg),
        (4096, 1024),
        "{:?}",
        &r.candidates[..3.min(r.candidates.len())]
    );
    assert!(!r.exhaustive);
}
