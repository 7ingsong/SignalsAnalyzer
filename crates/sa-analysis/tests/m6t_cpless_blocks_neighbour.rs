//! Tester's goldens for O-10 / O-11 (ADP Br and offset on records with blocks that hold no CP
//! triangle) and O-30 / O-31 (channel count with a signal beside the OFDM block), on `sa gen`
//! OFDM signals with known ground truth.
//!
//! - ADP over §14-like presets of several K = LG/LU (1/16, 1/9, 1/4, 17/64, 2/3), at SR = Fd
//!   and SR ≠ Fd, at 30 / 12 / 6 dB SNR: plain, with a CP-less tone-comb trailer and with a
//!   CP-less tone-comb preamble. Br within 0.001 % (O-10 OFDM target), the offset within its
//!   stated uncertainty, the comb blocks left out with the warning and Br not moved by them.
//! - Edge cases: a silent / noise trailer, a comb in the middle of the record, a record that is
//!   mostly comb, a weak comb, too few OFDM blocks (all kept), a comb alone, I/Q.
//! - Channels: a band without this signal's CP (band noise or another OFDM of other LU)
//!   beside the 73 channels of the HF-modem-like preset, above or below, adjacent or after a
//!   gap, at −15…−3 dB per bin re the channels: still 73 channels (bins 9…81), in ADP and in
//!   the channel analysis from it; one at 0 dB or stronger (+3 / +6 dB) takes none of the
//!   block's channels away; a multipath record without a neighbour keeps its span (bins 9…81).
//! - A few seeds of the neighbour sweep (`slow_o30_neighbour_sweep.rs` runs 10): no channel of
//!   the block is lost to a band at or above its level (flat, ramped, after a rolled-off
//!   edge), which may be counted with it; a band 6 dB under it is left out wholly.

mod m6t_neighbour_common;

use std::f64::consts::TAU;

use rustfft::FftPlanner;
use rustfft::num_complex::Complex64;
use sa_analysis::ofdm::{self, ChannelParams, OfdmAdpParams, OfdmAdpResult};
use sa_core::{Samples, Selection, Signal};
use sa_dsp::no_progress;
use sa_gen::{OfdmParams, add_awgn};

const WARN: &str = "hold no CP triangle";

fn real(s: Samples) -> Vec<f32> {
    match s {
        Samples::Real(v) => v.to_vec(),
        Samples::Complex(_) => unreachable!("real expected"),
    }
}

fn rms(x: &[f32]) -> f64 {
    (x.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / x.len().max(1) as f64).sqrt()
}

/// Steady phase-continuous tones without a CP on every other channel bin of `p` (bins of the
/// grid `Shift`, plus the record's offset), `secs` seconds at RMS `level`, at `p.sample_rate`.
fn comb(p: &OfdmParams, secs: f64, level: f64) -> Vec<f32> {
    let sr = p.sample_rate;
    let n = (secs * sr) as usize;
    let freqs: Vec<f64> = (0..p.channels)
        .step_by(2)
        .map(|c| p.channel_freq(c) + p.offset_hz)
        .collect();
    let a = level * (2.0 / freqs.len() as f64).sqrt();
    (0..n)
        .map(|i| {
            let t = i as f64 / sr;
            freqs
                .iter()
                .enumerate()
                .map(|(j, f)| a * (TAU * f * t + 0.7 * (j * j) as f64).cos())
                .sum::<f64>() as f32
        })
        .collect()
}

/// ADP of the real record `x` of `p` (LU / LG / LS known at the record's rate) after noise at
/// `snr` dB.
fn adp_x(p: &OfdmParams, x: Vec<f32>, snr: f64, seed: u64) -> OfdmAdpResult {
    let x = add_awgn(&Samples::Real(x.into()), snr, seed);
    adp_s(p, Signal::new(x, p.sample_rate, "t"))
}

fn adp_s(p: &OfdmParams, s: Signal) -> OfdmAdpResult {
    let pr = ofdm::prepare(&s, &Selection::default(), &no_progress).unwrap();
    let sc = p.sample_rate / p.fd;
    let mut a = OfdmAdpParams::new(
        (p.lu as f64 * sc).round() as usize,
        (p.lg as f64 * sc).round() as usize,
    );
    a.ls = Some(p.ls() as f64 * sc);
    a.band = pr.band;
    ofdm::ofdm_adp(&pr.z, pr.sr, pr.real, &a, &no_progress).unwrap()
}

/// (blocks left out, blocks) from the warning; (0, 0) without it.
fn left_out(r: &OfdmAdpResult) -> (usize, usize) {
    r.warnings
        .iter()
        .find(|w| w.contains(WARN))
        .and_then(|w| {
            let mut it = w.split_whitespace();
            let n: usize = it.next()?.parse().ok()?;
            let m: usize = it.nth(1)?.parse().ok()?;
            Some((n, m))
        })
        .unwrap_or((0, 0))
}

/// Offset error modulo the bin spacing (the offset is known modulo Shift: bin numbering).
fn off_err(r: &OfdmAdpResult, p: &OfdmParams) -> f64 {
    let e = r.offset_hz - p.offset_hz;
    e - p.shift() * (e / p.shift()).round()
}

/// The presets of the sweep: (tag, params). Durations hold ≥ 12 blocks of 25 symbols.
fn presets() -> Vec<(&'static str, OfdmParams)> {
    let mut hf = OfdmParams::hf_modem_like(9600.0).with_duration(14.0);
    hf.burst = None;
    hf.offset_hz = 3.3;
    let mut k16 = hf.clone();
    k16.lg = 16;
    let k16 = k16.with_duration(12.0);
    let mut drm = OfdmParams::drm(12000.0).with_duration(12.0);
    drm.offset_hz = -7.1;
    let mut mil = OfdmParams::mil39(8000.0).with_duration(10.0);
    mil.offset_hz = 11.0;
    let mut cis = OfdmParams::cis12(8000.0).with_duration(4.0);
    cis.offset_hz = 23.0;
    vec![
        ("HF K=1/4 SR=Fd", hf),
        ("K=1/16 SR=Fd", k16),
        ("DRM K=1/9 SR=Fd", drm),
        ("MIL39 K=17/64 SR≠Fd", mil),
        ("CIS12 K=2/3 SR≠Fd", cis),
    ]
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Variant {
    Plain,
    Trailer,
    Preamble,
}

fn record(p: &OfdmParams, v: Variant) -> Vec<f32> {
    let x = real(sa_gen::ofdm(p));
    let secs = p.symbols as f64 / p.br();
    let c = comb(p, (0.25 * secs).max(1.0), 2.0 * rms(&x));
    match v {
        Variant::Plain => x,
        Variant::Trailer => [x, c].concat(),
        Variant::Preamble => [c, x].concat(),
    }
}

/// The sweep (5 presets × 3 SNRs × 3 variants): Br within 0.001 % and within 3σ (σ the stated
/// 1σ, at least 1e-7 relative), the offset within its k = 2 uncertainty (and 0.2 Hz), the comb
/// blocks left out (≥ 1, warning) only when there is a comb, and the comb moves Br and the
/// offset by no more than the combined uncertainties (2σ of Br, at least 2e-6 relative; the
/// k = 2 offset uncertainties, at least 0.05 Hz).
#[test]
fn adp_br_offset_with_and_without_cp_less_comb() {
    let mut fails = Vec::new();
    for (tag, p) in presets() {
        for snr in [30.0, 12.0, 6.0] {
            let mut plain: Option<OfdmAdpResult> = None;
            for v in [Variant::Plain, Variant::Trailer, Variant::Preamble] {
                let r = adp_x(&p, record(&p, v), snr, 11);
                let rel = r.br / p.br() - 1.0;
                let oe = off_err(&r, &p);
                let (out, all) = left_out(&r);
                eprintln!(
                    "{tag:22} {snr:4} dB {v:?}: Br {:.7} (want {:.7}, rel {rel:+.2e}, ±{:.1e}), \
                     offset err {oe:+.4} ± {:.4} Hz, left out {out}/{all}, {}",
                    r.br,
                    p.br(),
                    r.br_uncertainty / p.br(),
                    r.offset_unc_hz,
                    r.offset_method
                );
                let mut check = |ok: bool, what: String| {
                    if !ok {
                        fails.push(format!("{tag} {snr} dB {v:?}: {what}"));
                    }
                };
                check(rel.abs() <= 1e-5, format!("Br rel error {rel:e} > 1e-5"));
                check(
                    (r.br - p.br()).abs() <= 3.0 * r.br_uncertainty.max(1e-7 * p.br()),
                    format!("Br {} outside 3σ = {:e}", r.br, 3.0 * r.br_uncertainty),
                );
                check(
                    oe.abs() <= r.offset_unc_hz.max(0.01) && oe.abs() <= 0.2,
                    format!("offset err {oe} vs ± {}", r.offset_unc_hz),
                );
                match v {
                    Variant::Plain => {
                        check(
                            out == 0,
                            format!("{out}/{all} blocks left out: {:?}", r.warnings),
                        );
                        plain = Some(r);
                    }
                    _ => {
                        check(out >= 1, format!("no block left out: {:?}", r.warnings));
                        let r0 = plain.as_ref().unwrap();
                        // Without the fix a CP-less comb moved Br by ≈ 6e-4 relative.
                        let d = r.br / r0.br - 1.0;
                        let sd = 2.0 * r.br_uncertainty.hypot(r0.br_uncertainty) / p.br();
                        check(
                            d.abs() <= sd.max(2e-6),
                            format!("comb moved Br by {d:e} relative (2σ {sd:e})"),
                        );
                        let doff = r.offset_hz - r0.offset_hz;
                        let so = r.offset_unc_hz.hypot(r0.offset_unc_hz);
                        check(
                            doff.abs() <= so.max(0.05),
                            format!("comb moved the offset {doff} Hz (± {so})"),
                        );
                        check(
                            r.channels == r0.channels && r.first_bin == r0.first_bin,
                            format!(
                                "channels {} ({}…) vs plain {} ({}…)",
                                r.channels, r.first_bin, r0.channels, r0.first_bin
                            ),
                        );
                    }
                }
            }
        }
    }
    assert!(
        fails.is_empty(),
        "{} failures:\n{}",
        fails.len(),
        fails.join("\n")
    );
}

fn hf(secs: f64, seed: u64) -> OfdmParams {
    let mut p = OfdmParams::hf_modem_like(9600.0).with_duration(secs);
    p.burst = None;
    p.seed = seed;
    p.offset_hz = 2.2;
    p
}

fn assert_golden(tag: &str, r: &OfdmAdpResult, p: &OfdmParams) {
    let rel = r.br / p.br() - 1.0;
    let oe = off_err(r, p);
    eprintln!(
        "{tag}: Br {:.7} rel {rel:+.2e} ± {:.1e}, offset err {oe:+.4} ± {:.4}, left out {:?}, \
         channels {} ({}…{}), {:?}",
        r.br,
        r.br_uncertainty / p.br(),
        r.offset_unc_hz,
        left_out(r),
        r.channels,
        r.first_bin,
        r.last_bin,
        r.warnings
    );
    assert!(rel.abs() <= 1e-5, "{tag}: Br {} rel {rel:e}", r.br);
    assert!(
        oe.abs() <= r.offset_unc_hz.max(0.01) && oe.abs() <= 0.2,
        "{tag}: offset err {oe} vs ± {}",
        r.offset_unc_hz
    );
    assert_eq!(
        (r.channels, r.first_bin, r.last_bin),
        (73, 9, 81),
        "{tag}: channels"
    );
}

/// Silence after the burst (Am ≈ 0) and noise after the burst (contrast of noise) are left out.
#[test]
fn silent_and_noise_trailers_are_left_out() {
    let p = hf(12.0, 2);
    let x = real(sa_gen::ofdm(&p));
    let n = (4.0 * p.sample_rate) as usize;
    // Silence: the AWGN added by `adp_x` is then the whole trailer (noise after the burst).
    for (tag, tail) in [
        ("silent trailer", vec![0f32; n]),
        (
            "loud noise trailer",
            real(sa_gen::white_noise(n, rms(&x), false, 9)),
        ),
    ] {
        let r = adp_x(&p, [x.clone(), tail].concat(), 20.0, 3);
        assert_golden(tag, &r, &p);
        assert!(left_out(&r).0 >= 1, "{tag}: {:?}", r.warnings);
    }
}

/// A comb in the middle of the record (the timing of the OFDM on both sides the same): the
/// blocks over it are left out and the line still unwraps across the gap.
#[test]
fn comb_in_the_middle_keeps_br() {
    let p = hf(18.0, 4);
    let mut x = real(sa_gen::ofdm(&p));
    let c = comb(&p, 3.0, 1.5 * rms(&x));
    let a = (7.0 * p.sample_rate) as usize;
    x[a..a + c.len()].copy_from_slice(&c);
    for snr in [25.0, 8.0] {
        let r = adp_x(&p, x.clone(), snr, 5);
        assert_golden(&format!("comb in the middle, {snr} dB"), &r, &p);
        assert!(left_out(&r).0 >= 3, "{:?}", r.warnings);
    }
}

/// A record mostly of comb (6 s OFDM, 14 s comb: the median contrast is the comb's) and a weak
/// comb (−10 dB re the OFDM): the comb is left out, Br and the offset as without it.
#[test]
fn majority_comb_and_weak_comb() {
    let p = hf(6.0, 6);
    let x = real(sa_gen::ofdm(&p));
    let lvl = rms(&x);
    for (tag, c) in [
        ("14 s comb after 6 s OFDM", comb(&p, 14.0, lvl)),
        ("weak comb (−10 dB)", comb(&p, 4.0, lvl * 10f64.powf(-0.5))),
    ] {
        let r = adp_x(&p, [x.clone(), c].concat(), 25.0, 7);
        assert_golden(tag, &r, &p);
        assert!(left_out(&r).0 >= 1, "{tag}: {:?}", r.warnings);
    }
}

/// Fewer than 3 blocks with a triangle (2 blocks of OFDM before 10 s of comb): every block is
/// kept (O-10), no panic, a finite result and no "left out" warning.
#[test]
fn too_few_triangle_blocks_keeps_all() {
    let mut p = hf(1.0, 8);
    p.symbols = 50;
    let x = real(sa_gen::ofdm(&p));
    let c = comb(&p, 10.0, rms(&x));
    let r = adp_x(&p, [x, c].concat(), 25.0, 9);
    eprintln!(
        "2 OFDM blocks + comb: Br {:.6} ± {:.1e}, offset {:+.3}, {:?}",
        r.br, r.br_uncertainty, r.offset_hz, r.warnings
    );
    assert!(r.br.is_finite() && r.offset_hz.is_finite());
    assert_eq!(left_out(&r), (0, 0), "{:?}", r.warnings);
}

/// A comb alone (no OFDM at all): ADP returns without a panic, not reliable.
#[test]
fn comb_alone_does_not_panic() {
    let p = hf(8.0, 1);
    let c = comb(&p, 8.0, 0.2);
    let r = adp_x(&p, c, 30.0, 1);
    eprintln!(
        "comb alone: Br {} reliability {:?} am {:.3}, {:?}",
        r.br, r.reliability, r.am, r.warnings
    );
    assert!(r.br.is_finite());
}

/// I/Q record (negative bins) with a CP-less complex comb trailer: Br and the offset as without
/// the trailer.
#[test]
fn iq_record_with_comb_trailer() {
    let mut p = OfdmParams::test2().with_duration(10.0);
    p.complex = true;
    p.first_bin = -15;
    p.offset_hz = -4.4;
    let Samples::Complex(z) = sa_gen::ofdm(&p) else {
        unreachable!()
    };
    let mut z = z.to_vec();
    let lvl = (z.iter().map(|v| v.norm_sqr() as f64).sum::<f64>() / z.len() as f64).sqrt();
    let freqs: Vec<f64> = (0..p.channels)
        .step_by(2)
        .map(|c| p.channel_freq(c) + p.offset_hz)
        .collect();
    let a = 1.5 * lvl / (freqs.len() as f64).sqrt();
    let n0 = z.len();
    let plain = z.clone();
    for i in 0..(3.0 * p.sample_rate) as usize {
        let t = i as f64 / p.sample_rate;
        let v: Complex64 = freqs
            .iter()
            .enumerate()
            .map(|(j, f)| Complex64::from_polar(a, TAU * f * t + 0.9 * (j * j) as f64))
            .sum();
        z.push(sa_core::Complex32::new(v.re as f32, v.im as f32));
    }
    assert!(z.len() > n0);
    let run = |v: Vec<sa_core::Complex32>| {
        let s = add_awgn(&Samples::Complex(v.into()), 20.0, 4);
        adp_s(&p, Signal::new(s, p.sample_rate, "iq"))
    };
    let r0 = run(plain);
    let r1 = run(z);
    for (tag, r) in [("I/Q plain", &r0), ("I/Q + comb", &r1)] {
        let rel = r.br / p.br() - 1.0;
        let oe = off_err(r, &p);
        eprintln!(
            "{tag}: Br rel {rel:+.2e}, offset err {oe:+.4} ± {:.4}, channels {} ({}…{}), {:?}",
            r.offset_unc_hz, r.channels, r.first_bin, r.last_bin, r.warnings
        );
        assert!(rel.abs() <= 1e-5, "{tag}: {rel:e}");
        assert!(oe.abs() <= r.offset_unc_hz.max(0.01), "{tag}: {oe}");
        assert_eq!((r.channels, r.first_bin), (30, -15), "{tag}");
    }
    assert!(left_out(&r1).0 >= 1, "{:?}", r1.warnings);
    assert_eq!(left_out(&r0).0, 0, "{:?}", r0.warnings);
}

// ---- O-30 / O-31: a signal beside the block ----

/// Real band noise over `[lo_hz, hi_hz]` (flat), `n` samples, unit RMS before scaling.
fn band_noise(n: usize, sr: f64, lo_hz: f64, hi_hz: f64, seed: u64) -> Vec<f64> {
    let w = real(sa_gen::white_noise(n, 1.0, false, seed));
    let mut spec: Vec<Complex64> = w
        .iter()
        .map(|v| Complex64::new(f64::from(*v), 0.0))
        .collect();
    let mut planner = FftPlanner::<f64>::new();
    planner.plan_fft_forward(n).process(&mut spec);
    for (i, v) in spec.iter_mut().enumerate() {
        let f = i.min(n - i) as f64 * sr / n as f64;
        if !(lo_hz..=hi_hz).contains(&f) {
            *v = Complex64::new(0.0, 0.0);
        }
    }
    planner.plan_fft_inverse(n).process(&mut spec);
    let b: Vec<f64> = spec.iter().map(|v| v.re).collect();
    let r = (b.iter().map(|v| v * v).sum::<f64>() / n as f64).sqrt();
    b.into_iter().map(|v| v / r).collect()
}

/// Another OFDM (LU 128 / LG 40 at 9600 Hz: Shift 75 Hz, its CP at a lag other than 256) on
/// `nch` channels from `first_hz`, unit RMS, `n` samples.
fn other_ofdm(n: usize, first_hz: f64, nch: usize) -> Vec<f64> {
    let mut q = OfdmParams::test2();
    (q.fd, q.sample_rate, q.lu, q.lg) = (9600.0, 9600.0, 128, 40);
    q.first_bin = (first_hz / q.shift()).round() as i64;
    q.channels = nch;
    q.symbols = n / q.ls() + 2;
    q.seed = 99;
    let x = real(sa_gen::ofdm(&q));
    let r = rms(&x[..n]);
    x[..n].iter().map(|v| f64::from(*v) / r).collect()
}

#[derive(Clone, Copy, Debug)]
enum Neighbour {
    /// Band noise over bins `(lo, hi)` of the 37.5 Hz grid.
    Noise(i64, i64),
    /// Another OFDM over bins `(lo, hi)` of the 37.5 Hz grid.
    Ofdm(i64, i64),
}

/// The HF-modem-like record (73 channels, bins 9…81, offset 0) with `nb` beside it at
/// `rel_db` per bin re the channels' per-bin power, then noise at `snr` dB.
fn with_neighbour(nb: Neighbour, rel_db: f64, snr: f64, seed: u64) -> (OfdmParams, Signal) {
    let mut p = OfdmParams::hf_modem_like(9600.0).with_duration(10.0);
    p.burst = None;
    p.seed = seed;
    let x = real(sa_gen::ofdm(&p));
    let n = x.len();
    let px = rms(&x).powi(2);
    let sh = p.shift();
    let (band, nbins) = match nb {
        Neighbour::Noise(lo, hi) => (
            band_noise(
                n,
                p.sample_rate,
                (lo as f64 - 0.5) * sh,
                (hi as f64 + 0.5) * sh,
                seed,
            ),
            (hi - lo + 1) as f64,
        ),
        Neighbour::Ofdm(lo, hi) => {
            // Its channels of 75 Hz cover the 37.5 Hz bins lo…hi.
            let nch = ((hi - lo + 1) as f64 * sh / 75.0).round() as usize;
            (other_ofdm(n, lo as f64 * sh, nch), (hi - lo + 1) as f64)
        }
    };
    let g = (px / 73.0 * nbins * 10f64.powf(rel_db / 10.0)).sqrt();
    let mixed: Vec<f32> = x
        .iter()
        .zip(&band)
        .map(|(a, b)| (f64::from(*a) + g * b) as f32)
        .collect();
    let y = add_awgn(&Samples::Real(mixed.into()), snr, seed + 100);
    (p, Signal::new(y, 9600.0, "nb"))
}

/// The channel span of ADP and of the channel analysis from it (the workflow ADP → Channels).
fn spans(p: &OfdmParams, s: &Signal) -> ((usize, i64, i64), (usize, i64, i64), OfdmAdpResult) {
    let r = adp_s(p, s.clone());
    let pr = ofdm::prepare(s, &Selection::default(), &no_progress).unwrap();
    let c = ChannelParams::from_adp(&r, pr.band);
    let a = ofdm::analyze_channels(&pr.z, pr.sr, pr.real, &c, &no_progress).unwrap();
    let b = &a.channel_bins;
    (
        (r.channels, r.first_bin, r.last_bin),
        (b.len(), *b.first().unwrap_or(&0), *b.last().unwrap_or(&0)),
        r,
    )
}

/// A band without this signal's CP beside the block (above / below, adjacent / after a gap of
/// 3 bins, band noise / another OFDM) at −15…0 dB per bin re the channels, at 20 and 10 dB SNR:
/// 73 channels (bins 9…81) in ADP and in the channel analysis.
#[test]
fn neighbour_without_cp_does_not_extend_the_block() {
    neighbour_cases(&[
        (
            "noise above, adjacent",
            Neighbour::Noise(82, 94),
            &[-15.0, -6.0, -3.0],
        ),
        (
            "noise above, gap 3",
            Neighbour::Noise(85, 97),
            &[-15.0, -6.0, -3.0],
        ),
        (
            "noise below, adjacent",
            Neighbour::Noise(2, 8),
            &[-15.0, -6.0, -3.0],
        ),
        (
            "other OFDM above, adjacent",
            Neighbour::Ofdm(82, 97),
            &[-15.0, -6.0, -3.0],
        ),
    ]);
}

/// A band at the channels' level (0 dB per bin: band noise directly above, after a gap of 3
/// bins, below, another OFDM above) takes no channel of the block away; it may be counted with
/// the block (O-30: only a band clearly under the block's edge level is removed). The top
/// channel (the fixed pilot on bin 81) takes the neighbour's leakage into its CP noise test.
#[test]
fn equal_level_adjacent_neighbour_keeps_the_top_channel() {
    let mut fails = Vec::new();
    for (tag, nb) in [
        ("noise above, adjacent", Neighbour::Noise(82, 94)),
        ("noise above, gap 3", Neighbour::Noise(85, 97)),
        ("noise below, adjacent", Neighbour::Noise(2, 8)),
        ("other OFDM above, adjacent", Neighbour::Ofdm(82, 97)),
    ] {
        for snr in [20.0, 10.0] {
            let (p, s) = with_neighbour(nb, 0.0, snr, 21);
            let r = adp_s(&p, s.clone());
            let pr = ofdm::prepare(&s, &Selection::default(), &no_progress).unwrap();
            let c = ChannelParams::from_adp(&r, pr.band);
            let a = ofdm::analyze_channels(&pr.z, pr.sr, pr.real, &c, &no_progress).unwrap();
            let lost: Vec<i64> = (9..=81).filter(|b| !a.channel_bins.contains(b)).collect();
            eprintln!(
                "{tag} 0 dB, SNR {snr}: adp ({}, {}…{}), channels {}, lost {lost:?}",
                r.channels,
                r.first_bin,
                r.last_bin,
                a.channel_bins.len()
            );
            if !lost.is_empty() || r.first_bin > 9 || r.last_bin < 81 || r.channels < 73 {
                fails.push(format!(
                    "{tag} SNR {snr}: lost {lost:?}, adp {}",
                    r.channels
                ));
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

type Case<'a> = (&'a str, Neighbour, &'a [f64]);

fn neighbour_cases(cases: &[Case<'_>]) {
    let mut fails = Vec::new();
    for &(tag, nb, rels) in cases {
        for &rel in rels {
            for snr in [20.0, 10.0] {
                let (p, s) = with_neighbour(nb, rel, snr, 21);
                let (ad, ch, r) = spans(&p, &s);
                eprintln!(
                    "{tag:28} {rel:+5} dB, SNR {snr}: adp {ad:?}, channels {ch:?}, Br {:.6}, \
                     offset {:+.3}",
                    r.br, r.offset_hz
                );
                for (what, v) in [("adp", ad), ("channels", ch)] {
                    if v != (73, 9, 81) {
                        fails.push(format!("{tag} {rel:+} dB SNR {snr} {what}: {v:?}"));
                    }
                }
                if (r.br / p.br() - 1.0).abs() > 1e-5 {
                    fails.push(format!("{tag} {rel:+} dB SNR {snr}: Br {}", r.br));
                }
            }
        }
    }
    assert!(
        fails.is_empty(),
        "{} failures:\n{}",
        fails.len(),
        fails.join("\n")
    );
}

/// A neighbour stronger than the channels (+3 / +6 dB per bin, adjacent above or below): the
/// neighbour may or may not be counted (the rule's wording does not cover it), but none of the
/// block's own 73 channels (bins 9…81) may be lost.
#[test]
fn strong_neighbour_keeps_every_channel_of_the_block() {
    let mut fails = Vec::new();
    for (tag, nb) in [
        ("noise above", Neighbour::Noise(82, 94)),
        ("noise below", Neighbour::Noise(2, 8)),
    ] {
        for rel in [3.0, 6.0] {
            let (p, s) = with_neighbour(nb, rel, 20.0, 23);
            let (ad, ch, _) = spans(&p, &s);
            eprintln!("{tag} {rel:+} dB: adp {ad:?}, channels {ch:?}");
            for (what, (n, lo, hi)) in [("adp", ad), ("channels", ch)] {
                if !(lo <= 9 && hi >= 81 && n as i64 >= 73) {
                    fails.push(format!("{tag} {rel:+} dB {what}: {n} ({lo}…{hi})"));
                }
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// Multipath (an echo beyond the CP: ISI, the whole block fails the CP noise test) without a
/// neighbour: the foreign-band rule removes no edge channel — the span stays bins 9…81 and ADP
/// and the channel analysis agree within a bin. (Channels in the deep notches of the echo,
/// 6.7 / 11 dB, drop out of the count: 61 / 47 of 73, the same before this change.)
#[test]
fn multipath_block_keeps_its_span() {
    let mut fails = Vec::new();
    for (delay, g) in [(9e-3, 0.5), (12e-3, 0.7)] {
        let mut p = OfdmParams::hf_modem_like(9600.0).with_duration(10.0);
        p.burst = None;
        p.echoes = vec![(delay, g, 0.2)];
        let y = add_awgn(&sa_gen::ofdm(&p), 20.0, 31);
        let s = Signal::new(y, 9600.0, "mp");
        let (ad, ch, r) = spans(&p, &s);
        eprintln!(
            "echo {delay} s × {g}: adp {ad:?}, channels {ch:?}, Br {:.6}",
            r.br
        );
        if (ad.1, ad.2, ch.1, ch.2) != (9, 81, 9, 81) || ad.0.abs_diff(ch.0) > 1 || ad.0 < 40 {
            fails.push(format!("echo {delay} s × {g}: adp {ad:?}, channels {ch:?}"));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// O-30 / O-31, a few seeds of `slow_o30_neighbour_sweep.rs`: no channel of the block is lost
/// to a band beside it — flat +6 / +9 dB on all sides at 20 and 10 dB SNR (counted wholly or
/// left out wholly), the block's outer 4 channels rolled off by 3 dB with a band at the
/// channels' level or +9 dB on both sides, a ramped +12 dB band after a 2 dB roll-off (the
/// reviewer's cases that lost channels with the earlier rules).
#[test]
fn neighbour_never_takes_a_block_channel() {
    use m6t_neighbour_common::{Expect, SIDES, Side, sweep};
    let mut fails = sweep(
        &SIDES,
        &[6.0, 9.0],
        &[0.0],
        &[false],
        &[20.0, 10.0],
        &[1, 2],
        Expect::Whole,
    );
    fails.extend(sweep(
        &[Side::Both],
        &[0.0, 9.0],
        &[3.0],
        &[false],
        &[20.0],
        &[1, 2],
        Expect::Keep,
    ));
    fails.extend(sweep(
        &[Side::Above],
        &[12.0],
        &[2.0],
        &[true],
        &[20.0],
        &[1, 2],
        Expect::Keep,
    ));
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// O-30 / O-31: a band clearly under the block (−6 dB) is left out wholly, also after a
/// rolled-off edge (3 dB over the outer 4 channels) and with ramped edges.
#[test]
fn weak_neighbour_is_out_also_after_a_rolled_off_edge() {
    use m6t_neighbour_common::{Expect, Side, sweep};
    let fails = sweep(
        &[Side::Both],
        &[-6.0],
        &[3.0],
        &[false, true],
        &[20.0],
        &[1, 2],
        Expect::Out,
    );
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}
