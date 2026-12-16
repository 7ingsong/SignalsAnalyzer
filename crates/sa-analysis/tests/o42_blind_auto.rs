//! O-42 (GitHub #35): blind Auto for data-only OFDM signals and the Equalised constellation,
//! on synthetic signals (sa-gen OFDM, test2 geometry: 30 channels, Br 66.67 Bd, 10 s = 666
//! symbols).

use sa_analysis::ofdm::{
    ChannelAnalysis, ChannelParams, OfdmAdpParams, analyze_channels, channels::PilotSync, ofdm_adp,
};
use sa_core::{Complex32, Samples};
use sa_gen::{OfdmModulation, OfdmParams, add_awgn};

fn analytic(s: &Samples, sr: f64) -> Vec<Complex32> {
    sa_dsp::detect::analytic(s, sr, None, None, &sa_dsp::no_progress).unwrap()
}

/// A test2-like signal of `modulation` (no pilots unless given), `secs` long at `sr`, offset
/// `offset` Hz, AWGN at `snr` dB.
fn signal(
    modulation: OfdmModulation,
    sr: f64,
    offset: f64,
    snr: f64,
    pilots: &[usize],
) -> (OfdmParams, Vec<Complex32>) {
    let mut p = OfdmParams::test2().with_duration(10.0);
    p.modulation = modulation;
    p.sample_rate = sr;
    p.offset_hz = offset;
    p.pilots = pilots.to_vec();
    p.seed = 7;
    let x = add_awgn(&sa_gen::ofdm(&p), snr, 11);
    (p.clone(), analytic(&x, sr))
}

/// ADP, then the channels with ADP's parameters, the virtual shift moved by `extra` Hz (a
/// residual offset beyond ADP's).
fn channels(z: &[Complex32], sr: f64, extra: f64) -> ChannelAnalysis {
    // LU / LG at this SR (Fd 6400: 80 / 16).
    let (lu, lg) = (
        (80.0 * sr / 6400.0).round() as usize,
        (16.0 * sr / 6400.0).round() as usize,
    );
    let r = ofdm_adp(
        z,
        sr,
        true,
        &OfdmAdpParams::new(lu, lg),
        &sa_dsp::no_progress,
    )
    .unwrap();
    let mut c = ChannelParams::from_adp(&r, None);
    c.offset_hz += extra;
    analyze_channels(z, sr, true, &c, &sa_dsp::no_progress).unwrap()
}

fn apply(z: &[Complex32], a: &ChannelAnalysis, s: &PilotSync) -> ChannelAnalysis {
    let mut q = a.params;
    q.offset_hz = s.offset_hz;
    q.ls = s.ls;
    q.rotation = s.rotation;
    analyze_channels(z, a.sr, true, &q, &sa_dsp::no_progress).unwrap()
}

/// (static EVM before, after blind Auto) and the blind result.
fn blind_case(z: &[Complex32], sr: f64, extra: f64) -> (f64, f64, ChannelAnalysis) {
    let a = channels(z, sr, extra);
    assert!(a.pilots.is_empty(), "pilots {:?}", a.pilots);
    assert!(a.auto_correct().is_none());
    let before = a.evm_report(None).expect("evm").static_db;
    let s = a.blind_correct().expect("blind");
    eprintln!(
        "blind: M {} residual {:+.4} Hz, LS {:.5} → {:.5}, coherence {:.2}, {} channels",
        s.m, s.sync.residual_hz, a.params.ls, s.sync.ls, s.coherence, s.channels
    );
    let b = apply(z, &a, &s.sync);
    let after = b.evm_report(None).expect("evm").static_db;
    (before, after, b)
}

/// 16-QAM without pilots, SR = Fd, residual offsets 0.01…0.05 Hz beyond ADP's: after blind
/// Auto the whole-record EVM is ≤ −28 dB (35 dB SNR) and within 3 dB of the pilot Auto on
/// the same signal with pilots.
#[test]
fn qam16_blind_auto_fixes_the_rotation() {
    let (_, z) = signal(OfdmModulation::Qam16, 6400.0, 3.3, 35.0, &[]);
    for extra in [0.0, 0.01, 0.03, 0.05] {
        let (before, after, b) = blind_case(&z, 6400.0, extra);
        eprintln!("16-QAM SR = Fd, +{extra} Hz: static EVM {before:.1} → {after:.1} dB");
        assert!(after <= -28.0, "+{extra}: {after:.1} dB");
        assert!(after < before - 3.0, "+{extra}: {before:.1} → {after:.1}");
        // A second blind Auto finds (almost) nothing left.
        let s2 = b.blind_correct().unwrap();
        assert!(s2.sync.residual_hz.abs() < 2e-3, "{}", s2.sync.residual_hz);
    }
}

/// SR ≠ Fd (fractional LS, 8000 Hz for Fd 6400): the LS error is part of the rotation.
#[test]
fn qam16_blind_auto_sr_not_fd() {
    let (_, z) = signal(OfdmModulation::Qam16, 8000.0, 3.3, 35.0, &[]);
    let (before, after, _) = blind_case(&z, 8000.0, 0.03);
    eprintln!("16-QAM SR 8000, +0.03 Hz: static EVM {before:.1} → {after:.1} dB");
    assert!(after <= -28.0, "{after:.1} dB");
}

/// The pilot Auto on the same 16-QAM with 4 fixed pilots: the reference level (and the pilot
/// path is unchanged: Auto still uses the pilots).
#[test]
fn qam16_pilot_auto_reference_level() {
    let (_, z) = signal(OfdmModulation::Qam16, 8000.0, 3.3, 35.0, &[0, 10, 20, 29]);
    let a = channels(&z, 8000.0, 0.03);
    assert!(a.pilots.len() >= 2, "{:?}", a.pilots);
    let before = a.evm_report(None).unwrap().static_db;
    let s = a.auto_correct().expect("pilot auto");
    let b = apply(&z, &a, &s);
    let after = b.evm_report(None).unwrap().static_db;
    eprintln!("16-QAM with pilots, +0.03 Hz: static EVM {before:.1} → {after:.1} dB (pilot Auto)");
    let bl = a.blind_correct().expect("blind");
    let c = apply(&z, &a, &bl.sync);
    let blind = c.evm_report(None).unwrap().static_db;
    eprintln!("  the same with blind Auto: {blind:.1} dB");
    assert!(after <= -28.0);
    assert!(
        blind <= after + 3.0,
        "blind {blind:.1} vs pilots {after:.1}"
    );
}

/// QPSK and BPSK without pilots.
#[test]
fn qpsk_and_bpsk_blind_auto() {
    for (m, name) in [
        (OfdmModulation::Qpsk, "QPSK"),
        (OfdmModulation::Bpsk, "BPSK"),
    ] {
        let (_, z) = signal(m, 8000.0, 3.3, 25.0, &[]);
        let (before, after, b) = blind_case(&z, 8000.0, 0.04);
        eprintln!("{name} +0.04 Hz: static EVM {before:.1} → {after:.1} dB");
        assert!(after <= -20.0, "{name}: {after:.1}");
        assert!(after < before - 3.0, "{name}: {before:.1} → {after:.1}");
        let s2 = b.blind_correct().unwrap();
        assert!(
            s2.sync.residual_hz.abs() < 2e-3,
            "{name}: {}",
            s2.sync.residual_hz
        );
    }
}

/// O-41: the blind correction does not depend on the analysed start (the phase origin stays):
/// the same offset, LS and rotation (modulo the π/2 of the 4th power) from the start of the
/// search and from 37 symbols later.
#[test]
fn blind_auto_is_independent_of_the_analysed_start() {
    let (_, z) = signal(OfdmModulation::Qam16, 8000.0, 3.3, 35.0, &[]);
    let a = channels(&z, 8000.0, 0.03);
    let mut q = a.params;
    q.first_sample = a.symbol_starts[37] - q.backoff - 1.0;
    let b = analyze_channels(&z, 8000.0, true, &q, &sa_dsp::no_progress).unwrap();
    assert_eq!(b.first_symbol, 37);
    let (sa, sb) = (a.blind_correct().unwrap(), b.blind_correct().unwrap());
    eprintln!(
        "from 0: {:+.5} Hz rot {:.4}; from 37: {:+.5} Hz rot {:.4}",
        sa.sync.residual_hz, sa.sync.rotation, sb.sync.residual_hz, sb.sync.rotation
    );
    assert!((sa.sync.residual_hz - sb.sync.residual_hz).abs() < 1.5e-3);
    assert!((sa.sync.ls - sb.sync.ls).abs() < 2e-3);
    let d = (sa.sync.rotation - sb.sync.rotation).rem_euclid(std::f64::consts::FRAC_PI_2);
    let d = d.min(std::f64::consts::FRAC_PI_2 - d);
    assert!(d < 0.05, "rotation differs by {d:.3} rad");
}

/// Slow flat fading (amplitude 0.35…1.65, period 3.1 s; phase wandering ±1 rad, period
/// 4.3 s) on 16-QAM without pilots: blind Auto alone cannot make the absolute constellation
/// clean (static EVM about −10 dB), the Equalised display does (about −30 dB; the fading's
/// own SNR loss in the troughs limits it to about −32 dB). Without fading the Equalised EVM
/// stays within 1 dB of the static one.
#[test]
fn equalised_display_removes_fading() {
    let (p, _) = signal(OfdmModulation::Qam16, 8000.0, 3.3, 35.0, &[]);
    let x = sa_gen::ofdm(&p);
    let sr = p.sample_rate;
    let Samples::Real(v) = &x else {
        panic!("real expected")
    };
    let faded: Vec<f32> = v
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let t = i as f64 / sr;
            let a = 1.0 + 0.65 * (std::f64::consts::TAU * t / 3.1).sin();
            (f64::from(*s) * a) as f32
        })
        .collect();
    // Phase wander ±1 rad (period 4.3 s: up to ±0.23 Hz), on the analytic signal.
    let mut z = analytic(&add_awgn(&faded.into(), 35.0, 3), sr);
    for (i, s) in z.iter_mut().enumerate() {
        let t = i as f64 / sr;
        let ph = (std::f64::consts::TAU * t / 4.3).sin();
        *s *= Complex32::from_polar(1.0, ph as f32);
    }
    let (_, _, b) = blind_case(&z, sr, 0.0);
    let r = b.evm_report(None).unwrap();
    eprintln!(
        "fading: static {:.1} dB, equalised {:.1} dB ({} channels, {})",
        r.static_db,
        r.equalised_db,
        r.channels,
        r.reference.label()
    );
    assert_eq!(r.reference, sa_analysis::ofdm::channels::EqReference::Qam16);
    assert!(r.equalised_db <= -27.0, "{:.1}", r.equalised_db);
    assert!(r.equalised_db < r.static_db - 10.0);
    // The Equalised points of a channel sit on the axis-aligned 16-QAM grid.
    let pts = b.equalised_constellation(15, 1, 0, None);
    assert_eq!(pts.len(), b.nsym);
    let s = 10f32.sqrt();
    let near = pts
        .iter()
        .filter(|p| {
            let q = |x: f32| ((x * s + 4.0) / 2.0).floor() * 2.0 - 3.0;
            let (qr, qi) = (q(p.re).clamp(-3.0, 3.0), q(p.im).clamp(-3.0, 3.0));
            (p.re * s - qr).abs() < 0.4 && (p.im * s - qi).abs() < 0.4
        })
        .count();
    assert!(near * 10 >= pts.len() * 9, "{near} of {}", pts.len());
    // No fading: the running gain costs (almost) nothing.
    let (_, z) = signal(OfdmModulation::Qam16, 8000.0, 3.3, 35.0, &[]);
    let (_, _, b) = blind_case(&z, sr, 0.0);
    let r = b.evm_report(None).unwrap();
    eprintln!(
        "no fading: static {:.1} dB, equalised {:.1} dB",
        r.static_db, r.equalised_db
    );
    assert!(r.equalised_db <= r.static_db + 1.0);
}

/// With pilots, the Equalised display rests on the pilot track and also improves a faded
/// record; the pilot channel itself is equalised on one point.
#[test]
fn equalised_with_pilots() {
    let (p, _) = signal(OfdmModulation::Qam16, 6400.0, 3.3, 35.0, &[0, 10, 20, 29]);
    let x = sa_gen::ofdm(&p);
    let Samples::Real(v) = &x else {
        panic!("real expected")
    };
    let faded: Vec<f32> = v
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let t = i as f64 / 6400.0;
            (f64::from(*s) * (1.0 + 0.6 * (std::f64::consts::TAU * t / 2.7).sin())) as f32
        })
        .collect();
    let z = analytic(&add_awgn(&faded.into(), 35.0, 3), 6400.0);
    let a = channels(&z, 6400.0, 0.0);
    assert!(a.track.is_some());
    let s = a.auto_correct().unwrap();
    let b = apply(&z, &a, &s);
    let r = b.evm_report(None).unwrap();
    eprintln!(
        "pilots + fading: static {:.1} dB, equalised {:.1} dB",
        r.static_db, r.equalised_db
    );
    assert!(r.equalised_db <= -25.0 && r.equalised_db < r.static_db - 6.0);
    let pb = b.pilots[0].bin;
    let q = b.equalised_channel(pb).unwrap();
    assert_eq!(q.reference, sa_analysis::ofdm::channels::EqReference::Pilot);
    assert!(q.evm_db(None).unwrap() < -25.0);
}
