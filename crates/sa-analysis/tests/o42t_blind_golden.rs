//! Tester's O-42 (GitHub #35) golden and edge tests of blind Auto
//! (`ChannelAnalysis::blind_correct`, `blind_sync_channel`) and the Equalised constellation
//! (`equalised_channel`, `channel_evm`, `evm_report`) on synthetic OFDM (sa-gen, test2
//! geometry: Fd 6400 Hz, LU 80 / LG 16, K = 1/5, 30 channels on bins 5…34, Br 66.67 Bd,
//! 10 s = 666 symbols) with a known ground truth: the generator's offset, LS = 96 at SR = Fd,
//! the constellation (QPSK, 16-QAM, 64-QAM) and the formation model (A, or model B's
//! continuous carriers `X·e^{j2π·K·b·k}`).
//!
//! Targets from REQUIREMENTS O-42: residual within 2·10⁻³ Hz, LS within 10⁻³ samples,
//! whole-record EVM ≤ −28 dB at 35 dB SNR; LS corrected only for a step ≤ 0.01 samples per
//! symbol (else LS unchanged and the offset is the centre bin's rotation); refusal on noise
//! (guard max(0.03, 1.1/√B) over the 3rd power's coherence, so a CW tone does not pass);
//! the result independent of the analysed start; Equalised within 1 dB of static without
//! fading.

use std::f64::consts::{FRAC_PI_2, TAU};

use sa_analysis::ofdm::channels::{BlindSync, EqReference, FormationModel};
use sa_analysis::ofdm::{
    ChannelAnalysis, ChannelParams, OfdmAdpParams, analyze_channels, ofdm_adp,
};
use sa_core::{Complex32, Samples};
use sa_dsp::fir::C64;
use sa_gen::{OfdmModulation, OfdmParams, Rng, add_awgn};

#[derive(Debug, Clone, Copy, PartialEq)]
enum Cst {
    Qpsk,
    Qam16,
    Qam64,
}

/// A synthetic OFDM record and its ground truth.
#[derive(Debug, Clone)]
struct Spec {
    cst: Cst,
    model_b: bool,
    sr: f64,
    offset: f64,
    snr: f64,
    pilots: Vec<usize>,
    symbols: usize,
    channels: usize,
    seed: u64,
}

impl Spec {
    fn new(cst: Cst) -> Spec {
        Spec {
            cst,
            model_b: false,
            sr: 6400.0,
            offset: 0.0,
            snr: 35.0,
            pilots: Vec::new(),
            symbols: 666,
            channels: 30,
            seed: 7,
        }
    }

    fn params(&self) -> OfdmParams {
        let mut p = OfdmParams::test2();
        p.modulation = match self.cst {
            Cst::Qpsk => OfdmModulation::Qpsk,
            _ => OfdmModulation::Qam16,
        };
        p.sample_rate = self.sr;
        p.offset_hz = self.offset;
        p.pilots = self.pilots.clone();
        p.symbols = self.symbols;
        p.channels = self.channels;
        p.seed = self.seed;
        p
    }

    /// The transmitted values: sa-gen's (QPSK / 16-QAM, pilots), 64-QAM on the data
    /// channels, model B's continuous-carrier turn on every channel.
    fn data(&self) -> Vec<Vec<C64>> {
        let p = self.params();
        let mut d = sa_gen::ofdm_data(&p);
        if self.cst == Cst::Qam64 {
            let mut rng = Rng::new(self.seed ^ 0x64);
            let s = 42f64.sqrt();
            for row in &mut d {
                for (c, v) in row.iter_mut().enumerate() {
                    if !p.pilots.contains(&c) {
                        let l = |r: u64| (2 * (r % 8) as i64 - 7) as f64 / s;
                        *v = C64::new(l(rng.next_u64()), l(rng.next_u64()));
                    }
                }
            }
        }
        if self.model_b {
            for (k, row) in d.iter_mut().enumerate() {
                for (c, v) in row.iter_mut().enumerate() {
                    let b = (p.first_bin + c as i64) as f64;
                    *v *= C64::from_polar(1.0, (TAU * p.k() * b * k as f64).rem_euclid(TAU));
                }
            }
        }
        d
    }

    fn clean(&self) -> Samples {
        sa_gen::ofdm_with_data(&self.params(), &self.data())
    }

    fn analytic(&self) -> Vec<Complex32> {
        analytic(&add_awgn(&self.clean(), self.snr, self.seed + 100), self.sr)
    }
}

fn analytic(s: &Samples, sr: f64) -> Vec<Complex32> {
    sa_dsp::detect::analytic(s, sr, None, None, &sa_dsp::no_progress).unwrap()
}

/// Channels at SR = Fd with the exact grid: the virtual shift `err` Hz off the truth, LS
/// `ls_err` samples off 96, the window 8 samples into the CP (drifts up to ±8 samples stay
/// clean).
fn exact(z: &[Complex32], s: &Spec, err: f64, ls_err: f64) -> ChannelAnalysis {
    let p = s.params();
    assert_eq!(s.sr, p.fd);
    let mut c = ChannelParams::new(p.lu, p.lg, p.ls() as f64 + ls_err, p.lg as f64);
    c.backoff = 8.0;
    c.offset_hz = s.offset + err;
    c.symbol_rotation = Some(0.0);
    analyze_channels(z, s.sr, true, &c, &sa_dsp::no_progress).unwrap()
}

/// ADP, then the channels with ADP's parameters, the shift moved by `extra` Hz.
fn via_adp(z: &[Complex32], sr: f64, extra: f64) -> ChannelAnalysis {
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

/// The analysis again with the correction `s` (the formation model of `a` kept when it was
/// set by hand: the re-analysis decides it from the data again).
fn apply(z: &[Complex32], a: &ChannelAnalysis, s: &BlindSync) -> ChannelAnalysis {
    let mut q = a.params;
    q.offset_hz = s.sync.offset_hz;
    q.ls = s.sync.ls;
    q.rotation = s.sync.rotation;
    let mut b = analyze_channels(z, a.sr, true, &q, &sa_dsp::no_progress).unwrap();
    if b.formation == FormationModel::Undetermined {
        b.formation = a.formation;
    }
    b
}

fn static_evm(a: &ChannelAnalysis) -> f64 {
    a.evm_report(None).expect("evm").static_db
}

/// Distance of two angles modulo `period`.
fn dmod(x: f64, y: f64, period: f64) -> f64 {
    let d = (x - y).rem_euclid(period);
    d.min(period - d)
}

/// Mean bin of the blind channels (the reference of the centre-bin rotation).
fn centre_bin(a: &ChannelAnalysis) -> f64 {
    let b: Vec<i64> = a
        .channel_bins
        .iter()
        .copied()
        .filter(|b| !a.pilots.iter().any(|p| p.bin == *b) && a.dc_carrier != Some(*b))
        .collect();
    b.iter().sum::<i64>() as f64 / b.len() as f64
}

/// Golden matrix at SR = Fd: QPSK, 16-QAM and 64-QAM, model A and model B, residual offsets
/// on both sides: the offset back on the truth within 2·10⁻³ Hz, LS within 10⁻³, M = 4, the
/// whole-record EVM ≤ −28 dB after the correction, and a second blind Auto finds nothing.
fn golden(cst: Cst, model_b: bool) {
    let mut s = Spec::new(cst);
    s.model_b = model_b;
    s.offset = 1.7;
    let z = s.analytic();
    for err in [0.021, -0.047] {
        let mut a = exact(&z, &s, err, 0.0);
        let what = format!("{cst:?} model B {model_b}, err {err:+}");
        assert!(a.pilots.is_empty(), "{what}: {:?}", a.pilots);
        let want = if model_b {
            FormationModel::B
        } else {
            FormationModel::A
        };
        if cst == Cst::Qam64 {
            // O-34's formation test (4th power of the relative values) cannot decide 64-QAM:
            // without model B's turn known, the data's 4th power is incoherent and blind Auto
            // must refuse rather than guess; with the model set it works.
            assert_eq!(a.formation, FormationModel::Undetermined, "{what}");
            if model_b {
                assert!(
                    a.blind_correct().is_none(),
                    "{what}: accepted without the model"
                );
            }
            // Clone before mutating (the clone's O-42 cache starts empty).
            a = a.clone();
            a.formation = want;
        } else {
            assert_eq!(a.formation, want, "{what}");
        }
        let before = static_evm(&a);
        let bs = a.blind_correct().expect("blind");
        let b = apply(&z, &a, &bs);
        let after = static_evm(&b);
        let r = b.evm_report(None).unwrap();
        eprintln!(
            "{what}: M {} offset {:+.5} (truth {:+.5}, off {:+.2e}) LS {:.5} coherence {:.2} \
             EVM {before:.1} → {after:.1} dB, equalised {:.1} dB ({})",
            bs.m,
            bs.sync.offset_hz,
            s.offset,
            bs.sync.offset_hz - s.offset,
            bs.sync.ls,
            bs.coherence,
            r.equalised_db,
            r.reference.label()
        );
        assert_eq!(bs.m, 4, "{what}");
        assert!(
            (bs.sync.offset_hz - s.offset).abs() < 2e-3,
            "{what}: {}",
            bs.sync.offset_hz
        );
        assert!((bs.sync.residual_hz + err).abs() < 2e-3, "{what}");
        assert!(
            (bs.sync.ls - 96.0).abs() < 1e-3,
            "{what}: LS {}",
            bs.sync.ls
        );
        assert!(bs.sync.warning.is_none(), "{what}: {:?}", bs.sync.warning);
        assert!(after <= -28.0, "{what}: {after:.1} dB");
        assert!(after < before - 3.0, "{what}: {before:.1} → {after:.1}");
        // Equalised close to static without fading (the 1 dB of the requirement is checked
        // in `equalised_within_1db_of_static_without_fading`, 64-QAM in
        // `qam64_equalised_within_1db_of_static`), and the right reference.
        if cst != Cst::Qam64 {
            assert!(r.equalised_db <= r.static_db + 1.5, "{what}: {r:?}");
        }
        let want = match cst {
            Cst::Qpsk => EqReference::Qpsk,
            Cst::Qam16 => EqReference::Qam16,
            Cst::Qam64 => EqReference::Qam64,
        };
        assert_eq!(r.reference, want, "{what}");
        let s2 = b.blind_correct().expect("second blind");
        assert!(s2.sync.residual_hz.abs() < 2e-3, "{what}: {:?}", s2.sync);
        assert!((s2.sync.ls - b.params.ls).abs() < 1e-3, "{what}");
    }
}

#[test]
fn golden_qpsk_model_a() {
    golden(Cst::Qpsk, false);
}

#[test]
fn golden_qpsk_model_b() {
    golden(Cst::Qpsk, true);
}

#[test]
fn golden_qam16_model_a() {
    golden(Cst::Qam16, false);
}

#[test]
fn golden_qam16_model_b() {
    golden(Cst::Qam16, true);
}

#[test]
fn golden_qam64_model_a() {
    golden(Cst::Qam64, false);
}

#[test]
fn golden_qam64_model_b() {
    golden(Cst::Qam64, true);
}

/// SR ≠ Fd (8000 Hz: fractional LU / LS from ADP), 64-QAM and model-B 16-QAM: after blind
/// Auto the EVM ≤ −28 dB and a second blind Auto finds < 2·10⁻³ Hz.
#[test]
fn golden_sr_not_fd() {
    for (cst, model_b) in [(Cst::Qam64, false), (Cst::Qam16, true)] {
        let mut s = Spec::new(cst);
        s.sr = 8000.0;
        s.offset = 3.3;
        s.model_b = model_b;
        let z = s.analytic();
        let a = via_adp(&z, s.sr, 0.035);
        let what = format!("{cst:?} model B {model_b} SR 8000");
        let before = static_evm(&a);
        let bs = a.blind_correct().expect("blind");
        let b = apply(&z, &a, &bs);
        let after = static_evm(&b);
        eprintln!(
            "{what}: offset {:+.5} (truth {:+.5}) LS {:.5} (ADP {:.5}) EVM {before:.1} → \
             {after:.1} dB",
            bs.sync.offset_hz, s.offset, bs.sync.ls, a.params.ls
        );
        assert!(after <= -28.0, "{what}: {after:.1}");
        assert!(
            dmod(bs.sync.offset_hz, s.offset, a.shift) < 3e-3,
            "{what}: {}",
            bs.sync.offset_hz
        );
        let s2 = b.blind_correct().expect("second");
        assert!(s2.sync.residual_hz.abs() < 2e-3, "{what}: {:?}", s2.sync);
    }
}

/// The alias limit: the coarse step is unambiguous for |Δ| < Br/(4M) (QPSK: 4.17 Hz). Measured:
/// the excess guard (raw M-th powers summed over blocks of 8 symbols) already refuses from
/// about Br/(8M)·0.75 on (QPSK beyond 1.2 Hz, 16-QAM beyond 0.8 Hz at 35 dB), so offsets near
/// and beyond the alias limit are refused rather than aliased; any accepted result is the
/// truth or an alias `Δ − k·Br/(2M)`, never anything else.
#[test]
fn alias_limit_qpsk_and_qam16() {
    for cst in [Cst::Qpsk, Cst::Qam16] {
        let mut s = Spec::new(cst);
        s.offset = 1.7;
        let z = s.analytic();
        let br = 6400.0 / 96.0;
        let lim = br / 16.0;
        for err in [0.3, -0.8, 1.2, -1.6, 2.5, 3.5, -4.0, 4.6, -5.5, 7.0] {
            let a = exact(&z, &s, err, 0.0);
            let r = a.blind_correct();
            let (ex, th) = a.blind_excess(4);
            match &r {
                None => eprintln!(
                    "{cst:?} Δ {:+.2} Hz: refused (excess {ex:.3}, threshold {th:.3})",
                    -err
                ),
                Some(bs) => eprintln!(
                    "{cst:?} Δ {:+.2} Hz: residual {:+.4} Hz, coherence {:.3} (excess {ex:.3})",
                    -err, bs.sync.residual_hz, bs.coherence
                ),
            }
            let truth = -err;
            if let Some(bs) = &r {
                let alias = (bs.sync.residual_hz - truth) / (br / 8.0);
                assert!(
                    (alias - alias.round()).abs() * br / 8.0 < 0.02,
                    "{cst:?} Δ {truth}: residual {} is neither the truth nor an alias",
                    bs.sync.residual_hz
                );
                if truth.abs() < lim {
                    assert!(
                        (bs.sync.residual_hz - truth).abs() < 2e-3,
                        "{cst:?} Δ {truth} inside the limit: {}",
                        bs.sync.residual_hz
                    );
                }
            }
            // Accepted well inside the guard's reach (blocks of 8 symbols: the raw M-th power
            // turns by 8·M·Δ/Br cycles per block) …
            let reach = if cst == Cst::Qpsk { 1.2 } else { 0.8 };
            if truth.abs() <= reach {
                assert!(r.is_some(), "{cst:?} Δ {truth}: refused");
            }
            // … refused at and beyond the first null of the block sum (Br/(8M) = 2.08 Hz),
            // the alias limit Br/(4M) = 4.17 Hz included and beyond it.
            if truth.abs() >= br / 32.0 {
                assert!(r.is_none(), "{cst:?} Δ {truth}: {r:?}");
            }
        }
    }
}

/// LS drift below the 0.01 bound (−0.004, −0.008, +0.004 samples per symbol) is corrected to
/// within 10⁻³; above it (−0.012, −0.015) LS stays unchanged, a warning says so and the offset
/// is the centre bin's rotation `Δ + ε·b̄/LU·SR/LS`.
#[test]
fn ls_drift_bound() {
    let mut s = Spec::new(Cst::Qam16);
    s.offset = 1.7;
    let z = s.analytic();
    for eps in [-0.004, -0.008, 0.004, -0.012, -0.015] {
        let a = exact(&z, &s, 0.02, eps);
        let bs = a.blind_correct().expect("blind");
        eprintln!(
            "ε {eps:+}: LS {:.5} residual {:+.5} warning {:?}",
            bs.sync.ls, bs.sync.residual_hz, bs.sync.warning
        );
        if eps.abs() <= 0.01 {
            assert!(
                (bs.sync.ls - 96.0).abs() < 1e-3,
                "ε {eps}: LS {}",
                bs.sync.ls
            );
            assert!((bs.sync.offset_hz - s.offset).abs() < 2e-3, "ε {eps}");
            assert!(bs.sync.warning.is_none(), "ε {eps}");
            let b = apply(&z, &a, &bs);
            assert!(static_evm(&b) <= -28.0, "ε {eps}: {}", static_evm(&b));
        } else {
            assert_eq!(bs.sync.ls, a.params.ls, "ε {eps}: LS must stay");
            let w = bs.sync.warning.as_deref().unwrap_or_default();
            assert!(w.contains("LS unchanged"), "ε {eps}: {w}");
            let bc = centre_bin(&a);
            let want = -0.02 + eps * bc / 80.0 * a.sr / a.params.ls;
            assert!(
                (bs.sync.residual_hz - want).abs() < 3e-3,
                "ε {eps}: residual {} vs centre-bin rotation {want}",
                bs.sync.residual_hz
            );
        }
    }
    // No drift: the slope stays below 3σ, LS is returned exactly as given.
    for seed in [7u64, 8, 9] {
        let mut s = Spec::new(Cst::Qam16);
        s.seed = seed;
        let z = s.analytic();
        let a = exact(&z, &s, 0.01, 0.0);
        let bs = a.blind_correct().expect("blind");
        assert_eq!(
            bs.sync.ls, a.params.ls,
            "seed {seed}: LS moved without a drift"
        );
    }
}

/// O-41: blind Auto does not depend on where the analysis starts (first_sample), for model B
/// 16-QAM, QPSK and 64-QAM: the same offset, LS and rotation (mod π/2), and applying either
/// result gives the same values on the common symbols.
///
/// 20 s records (1332 symbols): the rotation at the phase origin is the fitted line
/// extrapolated back over the skipped symbols, so its noise grows with `from` / the record
/// length. Measured worst rotation difference over 16 seeds from 1 / 37 / 100 / 251: 64-QAM
/// on 666 symbols 0.004 / 0.011 / 0.023 / 0.073 rad (beyond the 0.05 limit), on 1332 symbols
/// 0.003 / 0.004 / 0.008 / 0.018 rad; 16-QAM on 666 symbols up to 0.046 rad.
#[test]
fn independent_of_first_sample() {
    // (64-QAM without an LS error: with one, see `qam64_small_ls_drift`.)
    for (cst, model_b, ls_err) in [
        (Cst::Qam16, true, -0.004),
        (Cst::Qpsk, false, -0.004),
        (Cst::Qam64, false, 0.0),
    ] {
        let mut s = Spec::new(cst);
        s.model_b = model_b;
        s.offset = 1.7;
        s.symbols = 1332;
        let z = s.analytic();
        let a = exact(&z, &s, -0.033, ls_err);
        let sa = a.blind_correct().expect("blind");
        let fa = apply(&z, &a, &sa);
        for from in [1usize, 37, 251] {
            let mut q = a.params;
            q.first_sample = a.symbol_starts[from] - q.backoff - 1.0;
            let b = analyze_channels(&z, s.sr, true, &q, &sa_dsp::no_progress).unwrap();
            assert_eq!(b.first_symbol, from as i64);
            let sb = b.blind_correct().expect("blind");
            let what = format!("{cst:?} model B {model_b} from {from}");
            eprintln!(
                "{what}: {:+.5} / {:+.5} Hz, LS {:.5} / {:.5}, rot {:.4} / {:.4}",
                sa.sync.residual_hz,
                sb.sync.residual_hz,
                sa.sync.ls,
                sb.sync.ls,
                sa.sync.rotation,
                sb.sync.rotation
            );
            assert!(
                (sa.sync.residual_hz - sb.sync.residual_hz).abs() < 1.5e-3,
                "{what}"
            );
            assert!((sa.sync.ls - sb.sync.ls).abs() < 1e-3, "{what}");
            assert!(
                dmod(sa.sync.rotation, sb.sync.rotation, FRAC_PI_2) < 0.05,
                "{what}"
            );
            let fb = apply(&z, &b, &sb);
            assert!(static_evm(&fb) <= -28.0, "{what}");
            // The same corrected constellation (mod the 4-fold symmetry) on a common symbol.
            let bin = fa.channel_bins[12];
            let k = 300 - from;
            let (va, vb) = (fa.value(300, bin).unwrap(), fb.value(k, bin).unwrap());
            let d = dmod(f64::from(va.arg()), f64::from(vb.arg()), FRAC_PI_2);
            assert!(d < 0.08, "{what}: phase {} vs {}", va.arg(), vb.arg());
        }
    }
}

/// Small layouts and short records: fewer than 32 symbols → no blind Auto; fewer than 16 → no
/// channel sync; a clean signal on few channels (4 × 200) is still accepted and right.
#[test]
fn few_channels_and_few_symbols() {
    let mut s = Spec::new(Cst::Qpsk);
    s.offset = 1.7;
    s.channels = 4;
    s.symbols = 200;
    let z = s.analytic();
    let a = exact(&z, &s, 0.04, 0.0);
    assert_eq!(a.channel_bins.len(), 4, "{:?}", a.channel_bins);
    let bs = a.blind_correct().expect("4 × 200 QPSK");
    eprintln!("4 × 200 QPSK: residual {:+.5}", bs.sync.residual_hz);
    assert!((bs.sync.residual_hz + 0.04).abs() < 3e-3);
    let one = a
        .blind_sync_channel(a.channel_bins[1])
        .expect("channel sync");
    assert!((one.sync.residual_hz + 0.04).abs() < 0.02, "{:?}", one.sync);
    for (n, blind, channel) in [(31usize, false, true), (32, true, true), (15, false, false)] {
        let mut q = a.params;
        q.max_symbols = n;
        let b = analyze_channels(&z, s.sr, true, &q, &sa_dsp::no_progress).unwrap();
        assert_eq!(b.nsym, n);
        assert_eq!(b.blind_correct().is_some(), blind, "{n} symbols");
        let c = b.blind_sync_channel(b.channel_bins[1]);
        assert_eq!(c.is_some(), channel, "{n} symbols: {c:?}");
        // The EVM read-out works on short records (or says nothing) without a panic.
        let _ = b.evm_report(None);
        let _ = b.channel_evm(b.channel_bins[1], true, Some((0, n)));
    }
}

/// Noise only (no OFDM at all) analysed on the test2 grid: no blind Auto, (almost) no channel
/// sync; on a short noise record too.
#[test]
fn noise_is_refused() {
    let s = Spec::new(Cst::Qam16);
    let p = s.params();
    let n = p.len();
    let mut rng = Rng::new(42);
    let x: Vec<f32> = (0..n).map(|_| (0.2 * rng.gaussian()) as f32).collect();
    let z = analytic(&Samples::Real(x.into()), s.sr);
    let mut c = ChannelParams::new(80, 16, 96.0, 16.0);
    c.bins = Some((5, 34));
    c.symbol_rotation = Some(0.0);
    let a = analyze_channels(&z, s.sr, true, &c, &sa_dsp::no_progress).unwrap();
    let (ex, th) = (a.blind_excess(4), a.blind_m());
    eprintln!(
        "noise: {} channels × {} symbols, excess(4) {:?}, M {th:?}",
        a.channel_bins.len(),
        a.nsym,
        ex
    );
    assert!(a.blind_correct().is_none(), "noise accepted");
    if !a.channel_bins.is_empty() {
        let acc = a
            .channel_bins
            .iter()
            .filter(|&&b| a.blind_sync_channel(b).is_some())
            .count();
        assert!(acc <= 1, "{acc} noise channels synced");
    }
    let mut q = c;
    q.max_symbols = 40;
    let b = analyze_channels(&z, s.sr, true, &q, &sa_dsp::no_progress).unwrap();
    assert!(b.blind_correct().is_none(), "short noise accepted");
}

/// Low SNR: a 16-QAM at 3 dB is either refused or right (never a wrong correction).
#[test]
fn low_snr_refuses_or_is_right() {
    for snr in [10.0, 3.0, -3.0] {
        let mut s = Spec::new(Cst::Qam16);
        s.snr = snr;
        s.offset = 1.7;
        let z = s.analytic();
        let a = exact(&z, &s, 0.03, 0.0);
        let r = a.blind_correct();
        eprintln!(
            "16-QAM {snr} dB: excess {:?}: {:?}",
            a.blind_excess(4),
            r.as_ref().map(|b| b.sync.residual_hz)
        );
        if let Some(b) = r {
            assert!(
                (b.sync.residual_hz + 0.03).abs() < 5e-3,
                "{snr} dB: {}",
                b.sync.residual_hz
            );
        }
    }
}

/// A strong CW tone among the channels (off the bin grid, so it is not a pilot) on data
/// channels without a coherent 4th power (complex Gaussian values): the 3rd-power reference
/// cancels the tone's own coherence, blind Auto refuses. On a 16-QAM signal the tone does not
/// pull the correction off.
#[test]
fn cw_tone_among_channels() {
    let s = Spec::new(Cst::Qam16);
    let p = s.params();
    let mut rng = Rng::new(9);
    let gauss: Vec<Vec<C64>> = (0..p.symbols)
        .map(|_| {
            (0..p.channels)
                .map(|_| C64::new(rng.gaussian(), rng.gaussian()) * std::f64::consts::FRAC_1_SQRT_2)
                .collect()
        })
        .collect();
    let tone = |x: Samples, amp: f64| -> Samples {
        let Samples::Real(v) = x else { panic!() };
        let rms = (v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>() / v.len() as f64).sqrt();
        // A channel's RMS is rms/√30: the tone `amp` times that, at bin 17.3.
        let a = amp * rms / 30f64.sqrt() * 2f64.sqrt();
        let f = 17.3 * 80.0;
        v.iter()
            .enumerate()
            .map(|(i, x)| x + (a * (TAU * f * i as f64 / 6400.0).cos()) as f32)
            .collect::<Vec<f32>>()
            .into()
    };
    let x = tone(sa_gen::ofdm_with_data(&p, &gauss), 4.0);
    let z = analytic(&add_awgn(&x, 35.0, 5), s.sr);
    let a = exact(&z, &s, 0.0, 0.0);
    eprintln!(
        "Gaussian data + CW: pilots {:?}, M {:?}, excess(4) {:?}, excess(2) {:?}",
        a.pilots.iter().map(|p| p.bin).collect::<Vec<_>>(),
        a.blind_m(),
        a.blind_excess(4),
        a.blind_excess(2)
    );
    assert!(a.blind_correct().is_none(), "CW tone passed the guard");
    // 16-QAM with the tone: the correction stays right.
    let x = tone(s.clean(), 2.0);
    let mut s1 = s.clone();
    s1.offset = 0.0;
    let z = analytic(&add_awgn(&x, 35.0, 5), s.sr);
    let a = exact(&z, &s1, 0.03, 0.0);
    let bs = a.blind_correct().expect("16-QAM + CW");
    eprintln!("16-QAM + CW: residual {:+.5}", bs.sync.residual_hz);
    assert!((bs.sync.residual_hz + 0.03).abs() < 2e-3, "{:?}", bs.sync);
}

/// The record of `s` through slow flat fading: amplitude 0.35…1.65 (period 3.1 s) and, with
/// `wander`, a phase wander of ±1 rad (period 4.3 s).
fn faded(s: &Spec, wander: bool) -> Vec<Complex32> {
    let Samples::Real(v) = s.clean() else {
        panic!("real expected")
    };
    let f: Vec<f32> = v
        .iter()
        .enumerate()
        .map(|(i, x)| {
            let t = i as f64 / s.sr;
            (f64::from(*x) * (1.0 + 0.65 * (TAU * t / 3.1).sin())) as f32
        })
        .collect();
    let mut z = analytic(&add_awgn(&f.into(), s.snr, 3), s.sr);
    if wander {
        for (i, x) in z.iter_mut().enumerate() {
            let t = i as f64 / s.sr;
            *x *= Complex32::from_polar(1.0, (TAU * t / 4.3).sin() as f32);
        }
    }
    z
}

/// Fading on 16-QAM with 4 fixed pilots: blind Auto stays close to the pilot Auto. Amplitude
/// fading only: both on the truth (2·10⁻³ Hz) and LS within 10⁻³. With the ±1 rad phase
/// wander (no single true offset: each method fits its own line through the wander; the
/// blind fit weights blocks by their amplitude) the two offsets agree within 0.03 Hz, the
/// static EVM within 1 dB and the Equalised EVM within 1 dB. The same data without pilots
/// (blind track instead of the pilot track) equalises to within 3 dB of the pilot-tracked
/// one, below −27 dB, at least 10 dB under its static EVM.
#[test]
fn fading_blind_close_to_pilots() {
    let mut sp = Spec::new(Cst::Qam16);
    sp.offset = 1.7;
    sp.pilots = vec![0, 10, 20, 29];
    let mut eq_pilots = 0.0;
    for wander in [false, true] {
        let z = faded(&sp, wander);
        let a = exact(&z, &sp, 0.03, 0.0);
        assert!(a.pilots.len() >= 2, "{:?}", a.pilots);
        let pilot = a.auto_correct().expect("pilot auto");
        let blind = a.blind_correct().expect("blind");
        let mut q = a.params;
        (q.offset_hz, q.ls, q.rotation) = (pilot.offset_hz, pilot.ls, pilot.rotation);
        let ap = analyze_channels(&z, sp.sr, true, &q, &sa_dsp::no_progress).unwrap();
        let ab = apply(&z, &a, &blind);
        let (rp, rb) = (ap.evm_report(None).unwrap(), ab.evm_report(None).unwrap());
        eprintln!(
            "fading (wander {wander}) + pilots: pilot {:+.5} Hz LS {:.5} static {:.1} eq {:.1}; \
             blind {:+.5} Hz LS {:.5} static {:.1} eq {:.1}",
            pilot.offset_hz,
            pilot.ls,
            rp.static_db,
            rp.equalised_db,
            blind.sync.offset_hz,
            blind.sync.ls,
            rb.static_db,
            rb.equalised_db
        );
        if wander {
            assert!((pilot.offset_hz - blind.sync.offset_hz).abs() < 0.03);
            eq_pilots = rp.equalised_db;
        } else {
            assert!((pilot.offset_hz - sp.offset).abs() < 2e-3, "{pilot:?}");
            assert!((blind.sync.offset_hz - sp.offset).abs() < 2e-3, "{blind:?}");
        }
        assert!((pilot.ls - blind.sync.ls).abs() < 1e-3);
        assert!((rp.static_db - rb.static_db).abs() < 1.0);
        assert!((rp.equalised_db - rb.equalised_db).abs() < 1.0);
        assert!(rp.equalised_db <= -27.0);
    }
    // The same data without pilots: the blind track instead of the pilot track.
    let mut sn = sp.clone();
    sn.pilots.clear();
    let z = faded(&sn, true);
    let a = exact(&z, &sn, 0.03, 0.0);
    assert!(a.pilots.is_empty());
    let b = apply(&z, &a, &a.blind_correct().expect("blind"));
    let rn = b.evm_report(None).unwrap();
    eprintln!(
        "fading, no pilots: static {:.1} eq {:.1}",
        rn.static_db, rn.equalised_db
    );
    assert!(rn.equalised_db <= -27.0, "{rn:?}");
    assert!(
        (rn.equalised_db - eq_pilots).abs() < 3.0,
        "{rn:?} vs {eq_pilots}"
    );
    assert!(rn.equalised_db < rn.static_db - 10.0, "{rn:?}");
}

/// REQUIREMENTS O-42: "without fading the equalised EVM is within 1 dB of the plain one" — the
/// worst gap over `cases` (constellation, SNR) × (SR = Fd seeds 7 and 21, SR = 8000 seed 7).
fn equalised_gap(cases: &[(Cst, f64)]) -> (f64, String) {
    let mut worst = (f64::NEG_INFINITY, String::new());
    for &(cst, snr) in cases {
        for (sr, seed) in [(6400.0, 7u64), (6400.0, 21), (8000.0, 7)] {
            let mut s = Spec::new(cst);
            (s.sr, s.seed, s.snr, s.offset) = (sr, seed, snr, 1.7);
            let z = s.analytic();
            let a = if sr == 6400.0 {
                exact(&z, &s, 0.0, 0.0)
            } else {
                via_adp(&z, sr, 0.0)
            };
            let mut a = a;
            if a.formation == FormationModel::Undetermined {
                a.formation = FormationModel::A;
            }
            let b = apply(&z, &a, &a.blind_correct().expect("blind"));
            let r = b.evm_report(None).unwrap();
            let gap = r.equalised_db - r.static_db;
            let what = format!("{cst:?} {snr} dB SR {sr} seed {seed}");
            eprintln!(
                "{what}: static {:.2} equalised {:.2} (gap {gap:+.2} dB)",
                r.static_db, r.equalised_db
            );
            if gap > worst.0 {
                worst = (gap, what);
            }
        }
    }
    worst
}

/// 16-QAM at 35 dB and QPSK at 25 dB: Equalised within 1 dB of static.
#[test]
fn equalised_within_1db_of_static_without_fading() {
    let worst = equalised_gap(&[(Cst::Qam16, 35.0), (Cst::Qpsk, 25.0)]);
    assert!(worst.0 <= 1.0, "worst gap {:+.2} dB ({})", worst.0, worst.1);
}

/// 64-QAM at 35 dB (the Equalised reference is 64-QAM by fit): Equalised within 1 dB of
/// static.
#[test]
fn qam64_equalised_within_1db_of_static() {
    let worst = equalised_gap(&[(Cst::Qam64, 35.0)]);
    assert!(worst.0 <= 1.0, "worst gap {:+.2} dB ({})", worst.0, worst.1);
}

/// 64-QAM with a timing drift well inside the blind bound (LS 0.004 samples per symbol off,
/// 2.7 samples over the record): blind Auto corrects LS to within 10⁻³ and the offset to the
/// truth within 2·10⁻³ Hz (or, if the slope stays under 3σ, leaves LS and reports the
/// centre bin's rotation), and the EVM after it is ≤ −28 dB; three seeds.
#[test]
fn qam64_small_ls_drift() {
    let mut bad = Vec::new();
    for seed in [7u64, 21, 33] {
        let mut s = Spec::new(Cst::Qam64);
        (s.seed, s.offset) = (seed, 1.7);
        let z = s.analytic();
        let a = exact(&z, &s, -0.033, -0.004);
        let Some(bs) = a.blind_correct() else {
            bad.push(format!("seed {seed}: refused"));
            continue;
        };
        let b = apply(&z, &a, &bs);
        let after = static_evm(&b);
        let corrected = (bs.sync.ls - 96.0).abs() < 1e-3;
        let want = if corrected {
            0.033
        } else {
            0.033 - 0.004 * centre_bin(&a) / 80.0 * a.sr / a.params.ls
        };
        eprintln!(
            "64-QAM seed {seed}, LS −0.004: residual {:+.5} (want {want:+.5}) LS {:.5} \
             coherence {:.3} EVM after {after:.1} dB",
            bs.sync.residual_hz, bs.sync.ls, bs.coherence
        );
        if (bs.sync.residual_hz - want).abs() > 2e-3 || after > -28.0 {
            bad.push(format!(
                "seed {seed}: residual {:+.4} (want {want:+.4}), LS {:.5}, EVM {after:.1} dB",
                bs.sync.residual_hz, bs.sync.ls
            ));
        }
    }
    assert!(bad.is_empty(), "{bad:#?}");
}

/// EVM over First…Last: the channel read-out over a sub-range equals the sums of the kept
/// equalised points; the range clamps at the record's end, an empty range gives None, and
/// computing ranges does not recompute the running gain.
#[test]
fn channel_evm_ranges_and_cache() {
    let mut s = Spec::new(Cst::Qam16);
    s.offset = 1.7;
    let z = s.analytic();
    let a = exact(&z, &s, 0.0, 0.0);
    let b = apply(&z, &a, &a.blind_correct().unwrap());
    let bin = b.channel_bins[7];
    let q = b.equalised_channel(bin).unwrap();
    let runs = b.eq_cache_runs();
    for (f, l) in [(0, b.nsym), (10, 50), (600, 10_000), (b.nsym - 1, b.nsym)] {
        let e = b.channel_evm(bin, true, Some((f, l))).unwrap();
        assert_eq!(Some(e), q.evm_db(Some((f, l))), "{f}…{l}");
        let st = b.channel_evm(bin, false, Some((f, l))).unwrap();
        assert!(e.is_finite() && st.is_finite());
    }
    assert_eq!(b.channel_evm(bin, true, Some((20, 20))), None);
    assert_eq!(b.channel_evm(bin, false, Some((5000, 6000))), None);
    assert_eq!(b.eq_cache_runs(), runs, "ranges recomputed the gain");
    // A bin without values.
    assert!(b.equalised_channel(1000).is_none());
    assert_eq!(b.channel_evm(1000, true, None), None);
    // The equalised points sit where the decisions are (whole record).
    assert!(q.evm_db(None).unwrap() <= -28.0);
    assert_eq!(q.points.len(), b.nsym);
    // A clone starts with an empty cache, computes the same.
    let c = b.clone();
    assert_eq!(c.eq_cache_runs(), (0, 0));
    assert_eq!(*c.equalised_channel(bin).unwrap(), *q);
}

/// Model B with a timing drift: the continuous carriers' phases carry no drift (the known
/// turn 2π·K·b per symbol, computed from the LS in use, absorbs it), so blind Auto leaves LS
/// as given, finds the offset, and the constellations get clean (2.7 samples of drift over
/// the record stay inside the CP).
#[test]
fn model_b_ls_drift_leaves_ls() {
    let mut s = Spec::new(Cst::Qam16);
    s.model_b = true;
    s.offset = 1.7;
    let z = s.analytic();
    let a = exact(&z, &s, 0.025, -0.006);
    assert_eq!(a.formation, FormationModel::B);
    let bs = a.blind_correct().expect("blind");
    eprintln!(
        "model B, LS −0.006: LS {:.5} offset {:+.5}",
        bs.sync.ls, bs.sync.offset_hz
    );
    assert!((bs.sync.ls - a.params.ls).abs() < 1e-3, "{}", bs.sync.ls);
    assert!((bs.sync.offset_hz - s.offset).abs() < 2e-3);
    assert!(static_evm(&apply(&z, &a, &bs)) <= -28.0);
}

/// Found by `slow_o42t_blind_sweep`: 16-QAM at 25 dB with an LS error of −0.0079 samples per
/// symbol (inside the blind bound) — LS is corrected but the offset lands 0.023 Hz off (one
/// 2π slip of the 4th power's common phase over the record: Br/(4·666) = 0.025 Hz), the EVM
/// after it −11.9 dB. Expected: the offset within 3·10⁻³ Hz (or a refusal), EVM ≤ −22 dB.
#[test]
fn qam16_25db_ls_drift_slip() {
    let mut p = OfdmParams::test2().with_duration(10.0);
    p.modulation = OfdmModulation::Qam16;
    p.seed = 506;
    p.offset_hz = 1.3;
    let x = add_awgn(&sa_gen::ofdm(&p), 25.0, 507);
    let z = analytic(&x, p.sample_rate);
    let mut q = ChannelParams::new(80, 16, 96.0 - 0.007_896, 16.0);
    q.backoff = 8.0;
    q.offset_hz = 1.3 - 0.036_1;
    q.symbol_rotation = Some(0.0);
    let a = analyze_channels(&z, 6400.0, true, &q, &sa_dsp::no_progress).unwrap();
    let before = static_evm(&a);
    let Some(bs) = a.blind_correct() else {
        return;
    };
    let after = static_evm(&apply(&z, &a, &bs));
    eprintln!(
        "16-QAM 25 dB LS −0.0079: offset {:+.5} (truth 1.3) LS {:.5} EVM {before:.1} → \
         {after:.1} dB",
        bs.sync.offset_hz, bs.sync.ls
    );
    assert!(
        (bs.sync.offset_hz - 1.3).abs() < 3e-3 && after <= -22.0,
        "offset {:+.5} Hz (truth 1.3), EVM {before:.1} → {after:.1} dB",
        bs.sync.offset_hz
    );
}

/// The practical limit of the residual offset, measured in units of the first estimate
/// ±Br/(12·M) for 16-QAM and ±Br/(20·M) for 64-QAM (test2: 1.389 Hz and 0.833 Hz); the docs
/// now state about 0.65 of these, ±Br/(18·M) and ±Br/(28·M). Measured edge over 12 seeds ×
/// both signs (35 dB, no drift):
///
/// | fraction of the limit | 0.6 | 0.65 | 0.7 | 0.75 | 0.8 | 0.9 |
/// |---|---|---|---|---|---|---|
/// | 16-QAM accepted of 24 | 24 | 24 | 23 | 18 | 7 | 0 |
/// | 64-QAM accepted of 24 | 24 | 24 | 24 | 22 | 22 | 17 |
///
/// so "accepted below the limit" holds to about 0.65 of it; this pins 0.6. Above the limit
/// (1.2…5×, 4 seeds, both signs) blind Auto refuses or finds the truth — never a wrong lock —
/// except on the M-th power's own exact aliases `k·Br/M` (16.67 Hz here: data turned by a
/// multiple of π/2 per symbol is the same 4-fold constellation), which no blind method can
/// tell apart and which ADP's offset excludes; those are checked to be exact (residual ≈ 0).
#[test]
fn practical_offset_limits() {
    let br = 6400.0 / 96.0;
    for (cst, lim) in [(Cst::Qam16, br / 48.0), (Cst::Qam64, br / 80.0)] {
        for seed in [1u64, 4, 9, 12] {
            let mut s = Spec::new(cst);
            (s.seed, s.offset) = (seed, 1.7);
            let z = s.analytic();
            for f in [0.3, 0.6, 1.2, 1.5, 2.0, 3.0, 5.0] {
                for sign in [1.0, -1.0] {
                    let d = sign * f * lim;
                    let what = format!("{cst:?} seed {seed} Δ {d:+.3} Hz ({f}× the limit)");
                    let r = exact(&z, &s, -d, 0.0).blind_correct();
                    if f < 1.0 {
                        let b = r.unwrap_or_else(|| panic!("{what}: refused below the limit"));
                        assert!(
                            (b.sync.residual_hz - d).abs() < 2e-3,
                            "{what}: {:?}",
                            b.sync
                        );
                    } else if let Some(b) = r {
                        assert!(
                            (b.sync.residual_hz - d).abs() < 2e-3,
                            "{what}: wrong lock {:+.4} Hz",
                            b.sync.residual_hz
                        );
                    }
                }
            }
        }
        // The exact alias Br/M: indistinguishable (the 4th power does not see it).
        let mut s = Spec::new(cst);
        s.offset = 1.7;
        let z = s.analytic();
        if let Some(b) = exact(&z, &s, -br / 4.0, 0.0).blind_correct() {
            assert!(
                b.sync.residual_hz.abs() < 2e-3,
                "{cst:?} at Br/M: {:?}",
                b.sync
            );
        }
    }
}
