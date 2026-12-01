//! Tester M6 — OFDM module QA against REQUIREMENTS §10 (O-1…O-36), §13.6, §14 and GEN-1.
//!
//! Golden tests on the synthetic §14 signals (WinDRM, MIL-188-110B-39, CIS-12, DRM, test2 and
//! custom TANDEM / CIS-45 K) at clean / 20 dB / 10 dB SNR and SR = Fd vs SR ≠ Fd; ADP Br,
//! Shift, K, offset and channel-count accuracy against the generator's ground truth; List of K
//! and the Resample-to-Fd workflow (O-20…O-23); channel analysis (modulation ID, pilots,
//! Each/Start+, virtual shift, sync to pilot); edge cases (short fragments, non-OFDM inputs,
//! bad parameters, LS near 32000, extreme SR, odd LU, I/Q, inverted / shifted spectrum,
//! clipping, cancellation); runtime of Find CT; `SignalParams.ofdm` propagation.
//!
//! Every golden test prints its measured accuracy (`--nocapture`).

// `!(err <= tol)` on purpose: a NaN measurement must fail.
#![allow(clippy::neg_cmp_op_on_partial_ord, clippy::needless_range_loop)]

use std::f64::consts::TAU;
use std::ops::ControlFlow;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use sa_analysis::ofdm::channels::{ChannelMod, PilotModel, angle_clusters};
use sa_analysis::ofdm::{self, CtParams, KListParams, MAGIC_K, OfdmAdpParams, Prepared, kcalc};
use sa_analysis::{OpError, OpKind, Operation};
use sa_core::{OfdmInfo, Samples, Selection, Signal, SignalParams};
use sa_dsp::no_progress;
use sa_gen::{OfdmModulation, OfdmParams, add_awgn};

// ---------------------------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------------------------

fn signal(p: &OfdmParams, snr: Option<f64>, seed: u64) -> Signal {
    let mut x = sa_gen::ofdm(p);
    if let Some(s) = snr {
        x = add_awgn(&x, s, seed);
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

fn wrap(x: f64, p: f64) -> f64 {
    let r = x.rem_euclid(p);
    if r > p / 2.0 { r - p } else { r }
}

fn apply(kind: OpKind, s: &Signal, f: impl FnOnce(&mut Operation)) -> Signal {
    let mut op = Operation::new(kind);
    f(&mut op);
    op.apply(
        s,
        &Selection::default(),
        &SignalParams::default(),
        &no_progress,
    )
    .unwrap()
    .signal
}

fn resample(s: &Signal, sr: f64) -> Signal {
    apply(OpKind::Resample, s, |op| op.params.sr = Some(sr))
}

/// Ground truth of a preset at its output rate.
#[derive(Debug, Clone, Copy)]
struct Truth {
    br: f64,
    shift: f64,
    k: f64,
    channels: usize,
    offset: f64,
    /// Integer LU / LG at Fd.
    lu: usize,
    lg: usize,
    at_fd: bool,
}

fn truth(p: &OfdmParams) -> Truth {
    Truth {
        br: p.br(),
        shift: p.shift(),
        k: p.k(),
        channels: p.channels,
        offset: wrap(p.offset_hz, p.shift()),
        lu: p.lu,
        lg: p.lg,
        at_fd: (p.fd - p.sample_rate).abs() < 1e-9 * p.fd,
    }
}

/// Measured row of one golden run.
#[derive(Debug, Clone, Copy)]
#[allow(dead_code)]
struct Row {
    top_lu: usize,
    top_lg: usize,
    top_k: f64,
    top_am: f64,
    br_rel: f64,
    shift_rel: f64,
    k_err: f64,
    offset_err: f64,
    channels: usize,
}

/// Find CT (top candidate = maximum Am, §13.6) → ADP; returns measurements and appends
/// requirement violations to `fails`.
fn golden(name: &str, p: &OfdmParams, snr: Option<f64>, fails: &mut Vec<String>) -> Row {
    let t = truth(p);
    let s = signal(p, snr, 101);
    let pr = prep(&s);
    let r = find(&pr);
    let tag = format!(
        "{name} SR {:.2} ({}) SNR {}",
        p.sample_rate,
        if t.at_fd { "=Fd" } else { "≠Fd" },
        snr.map_or("clean".into(), |v| format!("{v} dB"))
    );
    if r.candidates.is_empty() {
        fails.push(format!("{tag}: no Find CT candidate"));
        return Row {
            top_lu: 0,
            top_lg: 0,
            top_k: 0.0,
            top_am: 0.0,
            br_rel: f64::NAN,
            shift_rel: f64::NAN,
            k_err: f64::NAN,
            offset_err: f64::NAN,
            channels: 0,
        };
    }
    let c = r.candidates[0];
    // O-1/O-3: the maximum-Am triangle is the OFDM one.
    let ls_exp = p.ls() as f64 * p.sample_rate / p.fd;
    let lu_exp = p.lu as f64 * p.sample_rate / p.fd;
    if t.at_fd {
        if (c.lu, c.lg) != (t.lu, t.lg) {
            fails.push(format!(
                "{tag}: top candidate LU/LG {}/{} (want {}/{}); top3 {:?}",
                c.lu,
                c.lg,
                t.lu,
                t.lg,
                r.candidates
                    .iter()
                    .take(3)
                    .map(|c| (c.lu, c.lg, c.am))
                    .collect::<Vec<_>>()
            ));
        }
    } else if (c.ls as f64 - ls_exp).abs() > 1.01 || (c.lu as f64 - lu_exp).abs() > 1.01 {
        fails.push(format!(
            "{tag}: top candidate LU {} LS {} (want ≈{lu_exp:.2}/{ls_exp:.2}); top3 {:?}",
            c.lu,
            c.ls,
            r.candidates
                .iter()
                .take(3)
                .map(|c| (c.lu, c.lg, c.ls, c.am))
                .collect::<Vec<_>>()
        ));
    }
    // Use the right family for ADP even if the top candidate failed (to keep measuring).
    let cc = r
        .candidates
        .iter()
        .take(5)
        .find(|c| (c.ls as f64 - ls_exp).abs() <= 1.01 && (c.lu as f64 - lu_exp).abs() <= 1.01)
        .copied()
        .unwrap_or(c);
    let a = adp(&pr, cc.lu, cc.lg, cc.ls as f64);
    let row = Row {
        top_lu: c.lu,
        top_lg: c.lg,
        top_k: c.k,
        top_am: c.am,
        br_rel: (a.br - t.br).abs() / t.br,
        shift_rel: (a.shift - t.shift).abs() / t.shift,
        k_err: (a.k - t.k).abs(),
        offset_err: wrap(a.offset_hz - t.offset, t.shift).abs(),
        channels: a.channels,
    };
    eprintln!(
        "{tag}: top LU {} LG {} LS {} Am {:.3} | ADP Br {:.6} (rel {:.2e}) Shift {:.4} (rel \
         {:.2e}) K {:.5} (err {:.1e}) offset {:+.4} (truth {:+.4}, err {:.4} Hz) channels {}",
        c.lu,
        c.lg,
        c.ls,
        c.am,
        a.br,
        row.br_rel,
        a.shift,
        row.shift_rel,
        a.k,
        row.k_err,
        a.offset_hz,
        t.offset,
        row.offset_err,
        a.channels
    );
    // O-10 Br ≤ 0.001 %.
    if !(row.br_rel <= 1e-5) {
        fails.push(format!(
            "{tag}: ADP Br rel error {:.2e} > 1e-5 (0.001 %)",
            row.br_rel
        ));
    }
    if !(row.k_err <= 2e-3) {
        fails.push(format!(
            "{tag}: ADP K {} vs {} (err {:.1e})",
            a.k, t.k, row.k_err
        ));
    }
    if !(row.shift_rel <= 1e-3) {
        fails.push(format!("{tag}: ADP Shift rel error {:.2e}", row.shift_rel));
    }
    // Frequency offset (lead decision A, round 3): the fine-stage value within 0.1 Hz
    // (Measurement-of-frequency target) and within max(2·U, 0.002 Hz); a CP-fallback value
    // (fine lattice not resolvable) within 2·U, U = k = 2 uncertainty.
    let u = a.offset_unc_hz;
    let ok = if a.offset_method != "CP" {
        row.offset_err <= 0.1 && row.offset_err <= (2.0 * u).max(0.002)
    } else {
        row.offset_err <= 2.0 * u
    };
    if !ok {
        fails.push(format!(
            "{tag}: ADP offset {:+.4} vs {:+.4} (err {:.4} Hz, U {u:.4}, {})",
            a.offset_hz, t.offset, row.offset_err, a.offset_method
        ));
    }
    if a.channels != t.channels {
        fails.push(format!(
            "{tag}: ADP channels {} (want {})",
            a.channels, t.channels
        ));
    }
    row
}

fn check(fails: Vec<String>) {
    assert!(fails.is_empty(), "\n{}", fails.join("\n"));
}

// ---------------------------------------------------------------------------------------------
// Golden matrix: §14 presets × SR (= Fd, ≠ Fd) × SNR (clean, 20, 10 dB)  — O-1, O-3, O-10, O-11
// ---------------------------------------------------------------------------------------------

fn matrix(name: &str, mk: impl Fn(f64) -> OfdmParams, fd: f64, other_sr: f64, offset: f64) {
    let mut fails = Vec::new();
    for sr in [fd, other_sr] {
        for snr in [None, Some(20.0), Some(10.0)] {
            let mut p = mk(sr).with_duration(20.0);
            p.offset_hz = offset;
            golden(name, &p, snr, &mut fails);
        }
    }
    check(fails);
}

#[test]
fn golden_windrm_matrix() {
    let fd = OfdmParams::windrm(8000.0).fd;
    matrix("WinDRM", OfdmParams::windrm, fd, 8000.0, 7.3);
}

#[test]
fn golden_mil39_matrix() {
    let fd = OfdmParams::mil39(8000.0).fd;
    matrix("MIL-39", OfdmParams::mil39, fd, 8000.0, -4.1);
}

#[test]
fn golden_cis12_matrix() {
    matrix("CIS-12", OfdmParams::cis12, 7200.0, 8000.0, 22.0018);
}

#[test]
fn golden_drm_matrix() {
    matrix("DRM", OfdmParams::drm, 12000.0, 11025.0, 3.3);
}

#[test]
fn golden_test2_matrix() {
    matrix(
        "test2",
        |sr| {
            let mut p = OfdmParams::test2();
            p.sample_rate = sr;
            p
        },
        6400.0,
        8000.0,
        -9.5,
    );
}

/// TANDEM (K 59/256) and CIS-45 (K 7/8): custom parameters, magic K recognized (O-21) both in
/// Find CT at Fd and in the List of K at SR ≠ Fd.
#[test]
fn golden_tandem_and_cis45_magic_k() {
    let mut fails = Vec::new();
    let mut tandem = OfdmParams::test2();
    tandem.fd = 8000.0;
    tandem.lu = 256;
    tandem.lg = 59;
    tandem.channels = 40;
    tandem.first_bin = 20;
    tandem.modulation = OfdmModulation::Qpsk;
    let mut cis45 = OfdmParams::test2();
    cis45.fd = 9600.0;
    cis45.lu = 128;
    cis45.lg = 112;
    cis45.channels = 36;
    cis45.first_bin = 6;
    cis45.modulation = OfdmModulation::Dqpsk;
    for (name, base, sr_other, magic) in [
        ("TANDEM", tandem, 7500.0, "TANDEM"),
        ("CIS-45", cis45, 8000.0, "CIS-45"),
    ] {
        // At Fd: exact LU/LG and the magic name.
        let mut p = base.clone();
        p.sample_rate = p.fd;
        let p = p.with_duration(20.0);
        golden(name, &p, Some(20.0), &mut fails);
        let name_at_fd = kcalc::magic_name(p.lg, p.lu);
        if !name_at_fd.as_deref().unwrap_or("").contains(magic) {
            fails.push(format!("{name}: magic_name {name_at_fd:?}"));
        }
        // At SR ≠ Fd: List of K brings the K back with the magic name in the top 3.
        let mut q = base.clone();
        q.sample_rate = sr_other;
        let q = q.with_duration(20.0);
        golden(name, &q, Some(20.0), &mut fails);
        let pr = prep(&signal(&q, Some(20.0), 5));
        let r = find(&pr);
        let ls_exp = q.ls() as f64 * sr_other / q.fd;
        let Some(c) = r
            .candidates
            .iter()
            .find(|c| (c.ls as f64 - ls_exp).abs() <= 1.01)
        else {
            fails.push(format!(
                "{name} @ {sr_other}: no candidate near LS {ls_exp:.2}"
            ));
            continue;
        };
        let a = adp(&pr, c.lu, c.lg, c.ls as f64);
        let kl = ofdm::k_list(&KListParams {
            sr: sr_other,
            br: a.br,
            shift: Some(a.shift),
            k: None,
            tolerance: 0.003,
        })
        .unwrap();
        let pos = kl
            .entries
            .iter()
            .position(|e| e.magic.as_deref().unwrap_or("").contains(magic));
        eprintln!(
            "{name} @ {sr_other}: K-list top {:?}, magic at {pos:?}",
            kl.entries
                .iter()
                .take(3)
                .map(|e| (e.ls, e.lu, e.lg, e.sr_new))
                .collect::<Vec<_>>()
        );
        let top = &kl.entries[0];
        if top.k_frac != ofdm::reduce(q.lg as u64, q.lu as u64)
            || !top.magic.as_deref().unwrap_or("").contains(magic)
        {
            fails.push(format!("{name}: top K-list entry {top:?}"));
        }
        if !kl
            .entries
            .iter()
            .any(|e| (e.ls, e.lu, e.lg) == (q.ls(), q.lu, q.lg))
        {
            fails.push(format!("{name}: true Fd entry missing"));
        }
        let _ = pos;
    }
    check(fails);
}

/// O-21: the Magic K reference table holds the entries required by REQUIREMENTS §10.3.
#[test]
fn magic_k_table_contents() {
    for (name, num, den) in [
        ("WinDRM", 1, 4),
        ("DRM", 1, 9),
        ("CIS-12", 2, 3),
        ("MIL-188-110B-39", 17, 64),
        ("TANDEM", 59, 256),
        ("CIS-45", 7, 8),
        ("3/8", 3, 8),
    ] {
        assert!(
            MAGIC_K
                .iter()
                .any(|m| m.name.contains(name) && (m.num, m.den) == (num, den)),
            "{name} {num}/{den} missing from MAGIC_K"
        );
    }
    // §14 reference lengths map onto the table.
    assert!(kcalc::magic_name(43, 172).unwrap().contains("WinDRM"));
    assert!(kcalc::magic_name(32, 288).unwrap().contains("DRM"));
    assert!(kcalc::magic_name(24, 36).unwrap().contains("CIS-12"));
    assert!(
        kcalc::magic_name(34, 128)
            .unwrap()
            .contains("MIL-188-110B-39")
    );
    assert!(kcalc::magic_name(16, 80).is_none());
    assert!(!kcalc::magic_near(0.2305, 0.001).is_empty());
}

// ---------------------------------------------------------------------------------------------
// Offsets: complex vs real, inverted / shifted spectrum, unlimited virtual shift — O-11, O-33
// ---------------------------------------------------------------------------------------------

/// Complex I/Q input with channels on both sides of DC and a negative offset.
#[test]
fn complex_iq_two_sided_offset() {
    let mut fails = Vec::new();
    for (sr, snr) in [
        (8000.0, None),
        (8000.0, Some(20.0)),
        (8061.58296, Some(10.0)),
    ] {
        let mut p = OfdmParams::windrm(sr);
        p.complex = true;
        p.first_bin = -25;
        p.offset_hz = -11.7;
        let p = p.with_duration(20.0);
        let row = golden("WinDRM I/Q", &p, snr, &mut fails);
        // Complex records, clean: ≤ 0.01 % of Shift (module doc claim).
        if snr.is_none() && row.offset_err > 1e-4 * p.shift() {
            fails.push(format!(
                "I/Q SR {sr}: offset error {:.4} Hz > 0.01 % Shift",
                row.offset_err
            ));
        }
    }
    check(fails);
}

/// Real record vs the same record as I/Q: ADP offsets agree within 0.1 Hz.
#[test]
fn real_vs_complex_offset_agree() {
    let mut p = OfdmParams::cis12(8000.0).with_duration(20.0);
    p.offset_hz = 37.25;
    let real = prep(&signal(&p, Some(20.0), 3));
    p.complex = true;
    let cplx = prep(&signal(&p, Some(20.0), 3));
    let mut out = Vec::new();
    for pr in [&real, &cplx] {
        let r = find(pr);
        let c = r.candidates[0];
        out.push(adp(pr, c.lu, c.lg, c.ls as f64));
    }
    let want = wrap(37.25, 200.0);
    eprintln!(
        "CIS-12 @ 8000 offset: real {:+.4} complex {:+.4} (truth {want:+.4})",
        out[0].offset_hz, out[1].offset_hz
    );
    assert!(
        (out[0].offset_hz - want).abs() < 0.1,
        "real {}",
        out[0].offset_hz
    );
    assert!(
        (out[1].offset_hz - want).abs() < 0.1,
        "complex {}",
        out[1].offset_hz
    );
    assert_eq!(out[0].channels, 12);
    assert_eq!(out[1].channels, 12);
}

/// Inverted spectrum (T-17): CP structure and Br survive, channels mirror, the offset becomes
/// `wrap(−offset)` (test2 at Fd: SR/2 = 40·Shift), π/4-DQPSK stays π/4-DQPSK.
#[test]
fn inverted_spectrum() {
    let mut p = OfdmParams::test2().with_duration(10.0);
    p.offset_hz = 9.0;
    let s = signal(&p, Some(25.0), 8);
    let inv = apply(OpKind::Invert, &s, |_| {});
    let pr = prep(&inv);
    let r = find(&pr);
    let c = r.candidates[0];
    assert_eq!((c.lu, c.lg), (80, 16), "{:?}", &r.candidates[..3]);
    let a = adp(&pr, 80, 16, 96.0);
    eprintln!(
        "inverted: Br {:.6} offset {:+.4} channels {} bins {}..{}",
        a.br, a.offset_hz, a.channels, a.first_bin, a.last_bin
    );
    assert!((a.br - p.br()).abs() / p.br() < 1e-5);
    assert!(
        (a.offset_hz - wrap(-9.0, 80.0)).abs() < 0.1,
        "{}",
        a.offset_hz
    );
    assert_eq!(a.channels, 30);
    assert_eq!((a.first_bin, a.last_bin), (6, 35));
    let cp = ofdm::ChannelParams::from_adp(&a, pr.band);
    let ch = ofdm::analyze_channels(&pr.z, pr.sr, pr.real, &cp, &no_progress).unwrap();
    // Carrier off grid (offset −9 Hz): π/4-DQPSK or the combined class, never QPSK/DQPSK.
    let dm = ch.dominant_modulation();
    assert!(
        matches!(
            dm,
            Some(ChannelMod::Pi4Dqpsk | ChannelMod::QpskOrPi4 | ChannelMod::DqpskOrPi4)
        ),
        "{dm:?}"
    );
}

/// Shift (T-20) by +300 Hz: offset becomes wrap(offset + 300) and channels move by 300/Shift
/// (rounded) bins.
#[test]
fn shifted_spectrum() {
    let mut p = OfdmParams::test2().with_duration(10.0);
    p.offset_hz = 4.0;
    let s = signal(&p, Some(25.0), 9);
    let sh = apply(OpKind::Shift, &s, |op| op.params.hz = Some(300.0));
    let pr = prep(&sh);
    let r = find(&pr);
    assert_eq!((r.candidates[0].lu, r.candidates[0].lg), (80, 16));
    let a = adp(&pr, 80, 16, 96.0);
    let want = wrap(304.0, 80.0);
    eprintln!(
        "shift +300: offset {:+.4} (want {want:+.4}), bins {}..{}",
        a.offset_hz, a.first_bin, a.last_bin
    );
    assert!((a.offset_hz - want).abs() < 0.1);
    assert_eq!(a.channels, 30);
    assert_eq!(a.first_bin, 5 + 4);
}

/// O-33 the virtual shift has no limits: an offset of 2.66·Shift. ADP can only report it modulo
/// Shift; the absolute constellations stand still at the true (unwrapped) virtual shift and
/// rotate at the wrapped one; the relative ones have 4 points either way.
#[test]
fn virtual_shift_unlimited() {
    let mut p = OfdmParams::test2().with_duration(10.0);
    p.modulation = OfdmModulation::Qpsk;
    p.offset_hz = 213.0;
    let s = signal(&p, Some(25.0), 10);
    let pr = prep(&s);
    let a = adp(&pr, 80, 16, 96.0);
    assert!(
        (a.offset_hz - wrap(213.0, 80.0)).abs() < 0.1,
        "{}",
        a.offset_hz
    );
    let run = |off: f64| {
        let mut cp = ofdm::ChannelParams::new(80, 16, a.ls, a.timing);
        cp.offset_hz = off;
        ofdm::analyze_channels(&pr.z, pr.sr, pr.real, &cp, &no_progress).unwrap()
    };
    let full = run(213.0);
    assert_eq!(
        full.channel_bins.first(),
        Some(&5),
        "{:?}",
        full.channel_bins
    );
    assert_eq!(full.channel_bins.len(), 30);
    let b = 15;
    assert_eq!(angle_clusters(&full.constellation(b, false, 1, 0, None)), 4);
    let wrapped = run(a.offset_hz);
    assert_eq!(wrapped.channel_bins.first(), Some(&8));
    assert_eq!(
        angle_clusters(&wrapped.constellation(b + 3, true, 1, 0, None)),
        4
    );
    // Zero virtual shift: absolute points rotate (not 4 clean clusters).
    let none = run(0.0);
    let bb = none.channel_bins[10];
    assert_ne!(
        angle_clusters(&none.constellation(bb, false, 1, 0, None)),
        4
    );
}

// ---------------------------------------------------------------------------------------------
// Calculator K, Resample to Fd, repeat (O-20…O-23, §13.6)
// ---------------------------------------------------------------------------------------------

/// List of K for every §14 preset recorded at SR ≠ Fd (O-20/O-21): every entry has even LU,
/// SRnew in [SR, 2·SR], `SRnew/LS = Br` and `SRnew/LU ≈ Shift`; the best entry has the true K
/// (reduced fraction) with the Magic-K hint; the true Fd (or 2·Fd when Fd < SR) is in the list.
/// (Several SRnew are equally exact — e.g. CIS-12 at n = 70, 80, … — and the lowest is ranked
/// first, so the top entry is not necessarily the modem's own Fd.) Then O-23 / §13.6: resample to
/// the top entry's Fd = LS·Br and repeat Find CT + ADP: integer LU/LG equal to the entry, Br
/// change < 0.0005 %, the channel count unchanged.
#[test]
fn k_list_and_resample_to_fd_workflow() {
    let mut fails = Vec::new();
    let presets: Vec<(&str, OfdmParams, f64)> = vec![
        ("WinDRM", OfdmParams::windrm(8000.0), 8000.0),
        ("MIL-39", OfdmParams::mil39(8000.0), 8000.0),
        ("CIS-12", OfdmParams::cis12(8000.0), 8000.0),
        ("DRM", OfdmParams::drm(11025.0), 11025.0),
        (
            "test2",
            {
                let mut p = OfdmParams::test2();
                p.sample_rate = 8000.0;
                p
            },
            8000.0,
        ),
    ];
    for (name, p, sr) in presets {
        let mut p = p.with_duration(20.0);
        p.offset_hz = 3.0;
        let s = signal(&p, Some(20.0), 21);
        let pr = prep(&s);
        let r = find(&pr);
        let c = r.candidates[0];
        let a = adp(&pr, c.lu, c.lg, c.ls as f64);
        let kl = ofdm::k_list(&KListParams {
            sr,
            br: a.br,
            shift: Some(a.shift),
            k: None,
            tolerance: 0.003,
        })
        .unwrap();
        let mult = if p.fd >= sr { 1 } else { 2 };
        let want = (mult * p.ls(), mult * p.lu, mult * p.lg);
        let k_true = ofdm::reduce(p.lg as u64, p.lu as u64);
        let pos = kl.entries.iter().position(|e| (e.ls, e.lu, e.lg) == want);
        eprintln!(
            "{name}: List of K ({} entries, {} considered, {} odd, {} implausible) true Fd entry \
             {want:?} at {pos:?}; top3 {:?}",
            kl.entries.len(),
            kl.considered,
            kl.removed_odd,
            kl.removed_implausible,
            kl.entries
                .iter()
                .take(3)
                .map(|e| (e.ls, e.lu, e.lg, e.k_frac, e.magic.clone()))
                .collect::<Vec<_>>()
        );
        for e in &kl.entries {
            if e.lu % 2 == 1
                || e.sr_new < sr * (1.0 - 1e-9)
                || e.sr_new > 2.0 * sr * (1.0 + 1e-9)
                || (e.sr_new / e.ls as f64 - a.br).abs() > 1e-9 * a.br
            {
                fails.push(format!("{name}: bad entry {e:?}"));
                break;
            }
        }
        if pos.is_none() {
            fails.push(format!("{name}: the true {want:?} is not in the list"));
        }
        let Some(e) = kl.entries.first().cloned() else {
            fails.push(format!("{name}: empty list"));
            continue;
        };
        if e.k_frac != k_true {
            fails.push(format!("{name}: top K {:?} (want {k_true:?})", e.k_frac));
        }
        if (e.shift_new - a.shift).abs() > 0.003 * a.shift {
            fails.push(format!("{name}: top Shift {} vs {}", e.shift_new, a.shift));
        }
        if name != "test2" && e.magic.is_none() {
            fails.push(format!("{name}: no Magic K hint on {e:?}"));
        }
        // O-23 Resample to Fd = LS·Br and repeat.
        let fd = kcalc::fd_for(a.br, e.ls);
        let fd_true = p.br() * e.ls as f64;
        let d = resample(&s, fd);
        let pr2 = prep(&d);
        let r2 = find(&pr2);
        let c2 = r2.candidates[0];
        if (c2.lu, c2.lg, c2.ls) != (e.lu, e.lg, e.ls) {
            fails.push(format!(
                "{name}: after resample to {fd:.4} Find CT {}/{}/{} (want {}/{}/{}); top3 {:?}",
                c2.lu,
                c2.lg,
                c2.ls,
                e.lu,
                e.lg,
                e.ls,
                r2.candidates
                    .iter()
                    .take(3)
                    .map(|c| (c.lu, c.lg, c.am))
                    .collect::<Vec<_>>()
            ));
            continue;
        }
        let a2 = adp(&pr2, c2.lu, c2.lg, c2.ls as f64);
        let change = kcalc::br_change(a.br, a2.br);
        eprintln!(
            "{name}: Fd {fd:.6} (true {fd_true:.6}, rel {:.1e}); Br before {:.6} after {:.6} \
             (change {:.2e} = {:.6} %), truth rel {:.2e}, ADP LU frac {:.4}, channels {}, \
             offset {:+.4}",
            (fd - fd_true).abs() / fd_true,
            a.br,
            a2.br,
            change,
            change * 100.0,
            (a2.br - p.br()).abs() / p.br(),
            a2.lu_frac,
            a2.channels,
            a2.offset_hz
        );
        if change >= 5e-6 {
            fails.push(format!("{name}: Br change {change:.2e} ≥ 0.0005 %"));
        }
        if (a2.lu_frac - e.lu as f64).abs() > 0.05 {
            fails.push(format!(
                "{name}: LU frac {} at Fd (want {})",
                a2.lu_frac, e.lu
            ));
        }
        if a2.channels != p.channels {
            fails.push(format!(
                "{name}: channels at Fd {} {} (want {})",
                fd, a2.channels, p.channels
            ));
        }
    }
    check(fails);
}

/// O-20 sort by K, O-22 calculator: CIS-12 (Shift 200, Br 120) yields LU 36 / LG 24 integer
/// with the CIS-12 hint; inconsistent inputs give fractional LG; LU only even in [N, 3N].
#[test]
fn calculator_and_sort_by_k() {
    let v = kcalc::lu_lg_pairs(200.0, Some(120.0), None, 12);
    assert!(v.iter().all(|p| p.lu % 2 == 0 && (12..=36).contains(&p.lu)));
    let p36 = v.iter().find(|p| p.lu == 36).expect("LU 36");
    assert!(!p36.fractional && (p36.lg - 24.0).abs() < 1e-9 && (p36.fd - 7200.0).abs() < 1e-9);
    assert!(p36.magic.as_deref().unwrap_or("").contains("CIS-12"));
    let bad = kcalc::lu_lg_pairs(200.0, Some(121.3), None, 12);
    assert!(bad.iter().find(|p| p.lu == 36).unwrap().fractional);
    // With K instead of Br.
    // (LU runs from N to 3N; WinDRM's LU 172 needs N ≥ 58 — with its 51 channels 3N = 153.)
    let byk = kcalc::lu_lg_pairs(46.875, None, Some(0.25), 60);
    assert!(
        byk.iter()
            .any(|p| p.lu == 172 && (p.lg - 43.0).abs() < 1e-9)
    );
    assert!(
        kcalc::lu_lg_pairs(46.875, None, Some(0.25), 51)
            .iter()
            .all(|p| p.lu <= 153)
    );
    // Fd and Br change.
    assert!((kcalc::fd_for(37.495728, 215) - 8061.58152).abs() < 1e-4);
    assert!(kcalc::br_change(100.0, 100.0004) < 5e-6);
    // Sort by K.
    let mut kl = ofdm::k_list(&KListParams {
        sr: 8000.0,
        br: 37.495728,
        shift: Some(46.8697),
        k: None,
        tolerance: 0.003,
    })
    .unwrap();
    kcalc::sort_by_k(&mut kl.entries);
    assert!(kl.entries.windows(2).all(|w| w[0].k <= w[1].k));
    // Bad inputs.
    for bad in [
        KListParams {
            sr: 8000.0,
            br: 0.0,
            shift: Some(46.0),
            k: None,
            tolerance: 0.003,
        },
        KListParams {
            sr: 8000.0,
            br: 37.5,
            shift: None,
            k: None,
            tolerance: 0.003,
        },
        KListParams {
            sr: 8000.0,
            br: 50.0,
            shift: Some(40.0),
            k: None,
            tolerance: 0.003,
        },
    ] {
        assert!(ofdm::k_list(&bad).is_err(), "{bad:?}");
    }
}

// ---------------------------------------------------------------------------------------------
// Find CT details: O-2 bounds, O-3 ordering, O-4 triangle map, O-5 stability
// ---------------------------------------------------------------------------------------------

#[test]
fn find_ct_parameters_and_ordering() {
    let p = OfdmParams::test2().with_duration(10.0);
    let pr = prep(&signal(&p, Some(20.0), 4));
    // LS range in samples instead of Br.
    let r = ofdm::find_ct(
        &pr.z,
        pr.sr,
        &CtParams {
            ls_range: Some((90, 100)),
            ..Default::default()
        },
        &no_progress,
    )
    .unwrap();
    assert_eq!((r.candidates[0].lu, r.candidates[0].lg), (80, 16));
    assert_eq!(r.ls_range, (90, 100));
    // Results sorted by Am, Br/Shift/K consistent.
    let r = find(&pr);
    assert!(r.candidates.windows(2).all(|w| w[0].am >= w[1].am));
    for c in &r.candidates {
        assert_eq!(c.ls, c.lu + c.lg);
        assert!((c.br - pr.sr / c.ls as f64).abs() < 1e-9);
        assert!((c.shift - pr.sr / c.lu as f64).abs() < 1e-9);
        assert!((c.k - c.lg as f64 / c.lu as f64).abs() < 1e-12);
        assert!(c.am.is_finite() && c.am >= 0.0);
    }
    let c = r.candidates[0];
    eprintln!(
        "test2 20 dB: Am {:.3}, next {:.3}",
        c.am, r.candidates[1].am
    );
    assert!(c.am > 0.8 && r.candidates[1].am < 0.5 * c.am);
    // Few symbols flagged (O-2), < 2 refused.
    let few = ofdm::find_ct(
        &pr.z,
        pr.sr,
        &CtParams {
            symbols: 20,
            ..Default::default()
        },
        &no_progress,
    )
    .unwrap();
    assert!(!few.warnings.is_empty());
    assert!(
        CtParams {
            symbols: 39,
            ..Default::default()
        }
        .few_symbols()
    );
    assert!(!CtParams::default().few_symbols());
    assert_eq!(CtParams::default().symbols, 40);
    assert!(matches!(
        ofdm::find_ct(
            &pr.z,
            pr.sr,
            &CtParams {
                symbols: 1,
                ..Default::default()
            },
            &no_progress
        ),
        Err(OpError::Invalid(_))
    ));
    // Start in the middle of the record: same triangle.
    let mid = ofdm::find_ct(
        &pr.z,
        pr.sr,
        &CtParams {
            start: 20_000,
            ..Default::default()
        },
        &no_progress,
    )
    .unwrap();
    assert_eq!((mid.candidates[0].lu, mid.candidates[0].lg), (80, 16));
}

#[test]
fn min_br_above_max_br_and_ls_limits() {
    let p = OfdmParams::test2().with_duration(4.0);
    let pr = prep(&signal(&p, None, 1));
    for (a, b) in [(250.0, 10.0), (50.0, 50.0), (-5.0, 100.0), (0.0, 100.0)] {
        let r = ofdm::find_ct(
            &pr.z,
            pr.sr,
            &CtParams {
                min_br: a,
                max_br: b,
                ..Default::default()
            },
            &no_progress,
        );
        assert!(
            matches!(r, Err(OpError::Invalid(_))),
            "MinBr {a} MaxBr {b}: {r:?}"
        );
    }
    for (a, b) in [(f64::NAN, 100.0), (10.0, f64::INFINITY)] {
        // Must not panic.
        let _ = ofdm::find_ct(
            &pr.z,
            pr.sr,
            &CtParams {
                min_br: a,
                max_br: b,
                ..Default::default()
            },
            &no_progress,
        );
    }
    // LS clamp to 32000.
    let c = CtParams {
        ls_range: Some((100, 40_000)),
        ..Default::default()
    };
    assert_eq!(c.ls_bounds(8000.0).unwrap(), (100, ofdm::MAX_LS));
    assert_eq!(ofdm::MAX_LS, 32000);
    // 100 MHz with the default Br range: LS ≥ 400 000 > 32000 → a clear error.
    assert!(CtParams::default().ls_bounds(100e6).is_err());
}

/// O-4 / O-5: triangle map positive at the apex, rising left side, apex stable when stepping by
/// symbols and when changing the number of symbols; also at SR ≠ Fd with fractional LS.
#[test]
fn triangle_map_and_stability() {
    for (name, p) in [
        ("test2", OfdmParams::test2().with_duration(10.0)),
        (
            "WinDRM@8000",
            OfdmParams::windrm(8000.0).with_duration(20.0),
        ),
    ] {
        let pr = prep(&signal(&p, Some(20.0), 6));
        let r = find(&pr);
        let c = r.candidates[0];
        let a = adp(&pr, c.lu, c.lg, c.ls as f64);
        let m = ofdm::triangle_map(&pr.z, c.lu, c.lg, a.ls, 0, 40).unwrap();
        let ap = m.apex.round() as usize % m.values.len();
        let n = m.values.len();
        let at = |i: isize| m.values[(i.rem_euclid(n as isize)) as usize];
        let vmax = m.values.iter().copied().fold(f32::MIN, f32::max);
        assert!(at(ap as isize) > 0.9 * vmax, "{name}: apex not at the max");
        assert!(at(ap as isize) > 0.0);
        // Rising left side: half way up at apex − LG/2.
        let half = at(ap as isize - (c.lg / 2) as isize);
        assert!(
            half > 0.25 * vmax && half < 0.75 * vmax,
            "{name}: left side {half} vs {vmax}"
        );
        // Stepping and number of symbols (O-5).
        let st = ofdm::ct::stability(&pr.z, c.lu, c.lg, a.ls, 0, 40).unwrap();
        eprintln!(
            "{name}: stability spread {:.3}, score {:.3}",
            st.spread, st.score
        );
        assert!(st.stable, "{name}: {st:?}");
        let m20 = ofdm::triangle_map(&pr.z, c.lu, c.lg, a.ls, 0, 20).unwrap();
        let d = wrap(m20.apex - m.apex, a.ls).abs();
        assert!(d <= 1.0, "{name}: apex moved {d} with 20 symbols");
        // Not even one symbol.
        assert!(ofdm::triangle_map(&pr.z[..50], c.lu, c.lg, a.ls, 0, 40).is_none());
    }
}

// ---------------------------------------------------------------------------------------------
// Channel analysis — O-30…O-36
// ---------------------------------------------------------------------------------------------

fn channels_of(p: &OfdmParams, snr: Option<f64>) -> (Prepared, ofdm::ChannelAnalysis) {
    let s = signal(p, snr, 31);
    let pr = prep(&s);
    let a = adp(&pr, p.lu, p.lg, p.ls() as f64);
    // As the app does: the ADP values incl. the symbol rotation (decided where resolvable).
    let cp = ofdm::ChannelParams::from_adp(&a, pr.band);
    let ch = ofdm::analyze_channels(&pr.z, pr.sr, pr.real, &cp, &no_progress).unwrap();
    (pr, ch)
}

/// O-34 modulation identification per channel for every generator modulation, at Fd, 20 dB,
/// with a frequency offset removed by the ADP virtual shift.
#[test]
fn modulation_identification_per_channel() {
    let mut fails = Vec::new();
    for (m, ok, rel_points) in [
        (OfdmModulation::Bpsk, &[ChannelMod::Bpsk][..], 2),
        (
            OfdmModulation::Qpsk,
            &[ChannelMod::Qpsk, ChannelMod::QpskOrPi4][..],
            4,
        ),
        (OfdmModulation::Psk8, &[ChannelMod::Psk8][..], 8),
        (OfdmModulation::Qam16, &[ChannelMod::Qam][..], 0),
        // Differential BPSK/QPSK from phase 0 look like absolute BPSK/QPSK.
        (
            OfdmModulation::Dbpsk,
            &[ChannelMod::Dbpsk, ChannelMod::Bpsk][..],
            2,
        ),
        (
            OfdmModulation::Dqpsk,
            &[
                ChannelMod::Dqpsk,
                ChannelMod::Qpsk,
                ChannelMod::QpskOrPi4,
                ChannelMod::DqpskOrPi4,
            ][..],
            4,
        ),
        (
            OfdmModulation::Pi4Dqpsk,
            &[
                ChannelMod::Pi4Dqpsk,
                ChannelMod::QpskOrPi4,
                ChannelMod::DqpskOrPi4,
            ][..],
            4,
        ),
    ] {
        let mut p = OfdmParams::test2().with_duration(10.0);
        p.modulation = m;
        p.offset_hz = 13.0;
        let (_, ch) = channels_of(&p, Some(20.0));
        let dom = ch.dominant_modulation();
        let agree = ch
            .modulation
            .iter()
            .filter(|c| ok.contains(&c.modulation))
            .count();
        eprintln!(
            "{m:?}: dominant {dom:?}, {agree}/{} channels agree, model {:?}",
            ch.modulation.len(),
            ch.model
        );
        if !dom.is_some_and(|d| ok.contains(&d)) {
            fails.push(format!("{m:?}: dominant {dom:?}"));
        }
        if agree * 10 < ch.modulation.len() * 9 {
            fails.push(format!("{m:?}: only {agree}/{} agree", ch.modulation.len()));
        }
        if rel_points > 0 {
            let b = ch.channel_bins[ch.channel_bins.len() / 2];
            let got = angle_clusters(&ch.constellation(b, true, 1, 0, None));
            if got != rel_points {
                fails.push(format!(
                    "{m:?}: relative clusters {got} (want {rel_points})"
                ));
            }
        }
        if ch.channel_bins.len() != 30 {
            fails.push(format!("{m:?}: {} channels", ch.channel_bins.len()));
        }
    }
    check(fails);
}

/// O-30/O-34/O-36 pilots: WinDRM at Fd (pilots 8/25/42 → bins 15/32/49), model B, matrix rows of
/// the pilots brighter; also after the §13.6 workflow from an 8000 Hz record.
#[test]
fn pilots_windrm_at_fd_and_after_resample() {
    let mut p = OfdmParams::windrm(8000.0).with_duration(20.0);
    p.sample_rate = p.fd;
    p.offset_hz = 5.5;
    let (_, ch) = channels_of(&p, Some(20.0));
    let bins: Vec<i64> = ch.pilots.iter().map(|q| q.bin).collect();
    eprintln!(
        "WinDRM @Fd pilots {bins:?}, boosts {:?}, model {:?}, dominant {:?}",
        ch.pilots.iter().map(|q| q.boost_db).collect::<Vec<_>>(),
        ch.model,
        ch.dominant_modulation()
    );
    assert_eq!(bins, vec![15, 32, 49]);
    assert_eq!(ch.model, PilotModel::B);
    // Offset 5.5 Hz (off grid): QPSK or the combined class.
    let dm = ch.dominant_modulation();
    assert!(
        matches!(dm, Some(ChannelMod::Qpsk | ChannelMod::QpskOrPi4)),
        "{dm:?}"
    );
    for q in &ch.pilots {
        assert!((q.boost_db - 3.0).abs() < 1.0, "boost {}", q.boost_db);
    }
    let m = ch.matrix(ofdm::channels::MatrixKind::Amplitude);
    assert_eq!(m.len(), ch.nbins * ch.nsym);
    let row_mean = |b: i64| {
        let j = (b - ch.bin_lo) as usize;
        m[j * ch.nsym..(j + 1) * ch.nsym]
            .iter()
            .map(|&v| f64::from(v))
            .sum::<f64>()
            / ch.nsym as f64
    };
    assert!(row_mean(32) > row_mean(30) + 1.5);
    // Sync to pilot (O-33) with a wrong virtual shift (+0.4 Hz off): residual ≈ −0.4 Hz.
    let s = signal(&p, Some(20.0), 31);
    let pr = prep(&s);
    let a = adp(&pr, 172, 43, 215.0);
    let mut cp = ofdm::ChannelParams::from_adp(&a, pr.band);
    cp.offset_hz = a.offset_hz + 0.4;
    let off = ofdm::analyze_channels(&pr.z, pr.sr, pr.real, &cp, &no_progress).unwrap();
    let sy = off.sync_to_pilot(32).unwrap();
    eprintln!(
        "sync to pilot: residual {:+.4} Hz, new offset {:+.4} (truth 5.5)",
        sy.residual_hz, sy.offset_hz
    );
    assert!((sy.offset_hz - 5.5).abs() < 0.05, "{sy:?}");
    let au = off.auto_correct().unwrap();
    assert!((au.offset_hz - 5.5).abs() < 0.05, "{au:?}");
    assert!((au.ls - 215.0).abs() < 0.01, "{au:?}");
    // After the workflow from 8000 Hz.
    let q = OfdmParams::windrm(8000.0).with_duration(20.0);
    let s = signal(&q, Some(20.0), 32);
    let pr = prep(&s);
    let c = find(&pr).candidates[0];
    let a = adp(&pr, c.lu, c.lg, c.ls as f64);
    let d = resample(&s, kcalc::fd_for(a.br, 215));
    let pr2 = prep(&d);
    let a2 = adp(&pr2, 172, 43, 215.0);
    let cp = ofdm::ChannelParams::from_adp(&a2, pr2.band);
    let ch2 = ofdm::analyze_channels(&pr2.z, pr2.sr, pr2.real, &cp, &no_progress).unwrap();
    let bins2: Vec<i64> = ch2.pilots.iter().map(|q| q.bin).collect();
    eprintln!("WinDRM 8000→Fd pilots {bins2:?}, model {:?}", ch2.model);
    assert_eq!(bins2, vec![15, 32, 49]);
    assert_eq!(ch2.dominant_modulation(), Some(ChannelMod::Qpsk));
}

/// O-32 Each / Start+: service symbols every 8 symbols; the selection starts 3 symbols into the
/// record, so they appear at Start+ = 5; with Each = 8, Start+ = 5 a data channel collapses to
/// one point, other Start+ do not.
#[test]
fn each_start_plus_service_symbols() {
    let mut p = OfdmParams::test2().with_duration(10.0);
    p.modulation = OfdmModulation::Qpsk;
    p.sync_every = 8;
    let s = signal(&p, Some(25.0), 41);
    let sel = Selection::default().with_time(3 * 96, s.info.len);
    let pr = ofdm::prepare(&s, &sel, &no_progress).unwrap();
    let a = adp(&pr, 80, 16, 96.0);
    // The generator has no offset: virtual shift 0 (the truth) to test Each / Start+ itself.
    let mut cp = ofdm::ChannelParams::new(80, 16, a.ls, a.timing);
    cp.offset_hz = 0.0;
    let ch = ofdm::analyze_channels(&pr.z, pr.sr, pr.real, &cp, &no_progress).unwrap();
    eprintln!(
        "service {:?}, timing {:.2}, first start {:?}, model {:?}, ADP offset {:+.4} (truth 0)",
        ch.service,
        a.timing,
        ch.symbol_starts.first(),
        ch.model,
        a.offset_hz
    );
    // Generator symbol index of analysis symbol 0.
    let first = ((ch.symbol_starts[0] + 3.0 * 96.0 - 16.0) / 96.0).round() as usize;
    let want_s = (8 - first % 8) % 8;
    assert_eq!(ch.service, Some((8, want_s)));
    assert_eq!(ch.model, PilotModel::C);
    let b = 12;
    assert_eq!(
        angle_clusters(&ch.constellation(b, false, 8, want_s, None)),
        1
    );
    assert_ne!(
        angle_clusters(&ch.constellation(b, false, 8, (want_s + 1) % 8, None)),
        1
    );
    // Each = 1 / Start+ ignored; Each = 0 treated as 1; Start+ ≥ Each wraps.
    assert_eq!(
        ch.constellation(b, false, 1, 0, None).len(),
        ch.nsym,
        "Each = 1 shows every symbol"
    );
    assert_eq!(ch.constellation(b, false, 0, 0, None).len(), ch.nsym);
    assert_eq!(
        ch.constellation(b, false, 8, want_s + 8, None),
        ch.constellation(b, false, 8, want_s, None)
    );
    // Unknown bin → empty.
    assert!(ch.constellation(1000, false, 1, 0, None).is_empty());
    // Symbol spectrum (O-30): LU bins, channels above the floor.
    let sp = ofdm::channels::symbol_spectrum(&pr.z, &ch, 3);
    assert_eq!(sp.len(), 80);
    let floor = sp[40 - 30]; // bin −30: empty
    let chan = sp[40 + 12];
    assert!(chan > floor + 20.0, "channel {chan} floor {floor}");
}

/// O-32 with the default virtual shift of the CLI / app (the ADP offset) on a real record: the
/// service symbols must still collapse to one point over the analysed record.
#[test]
fn each_start_plus_with_adp_offset() {
    let mut p = OfdmParams::test2().with_duration(10.0);
    p.modulation = OfdmModulation::Qpsk;
    p.sync_every = 8;
    let s = signal(&p, Some(25.0), 41);
    let pr = prep(&s);
    let a = adp(&pr, 80, 16, 96.0);
    let cp = ofdm::ChannelParams::from_adp(&a, pr.band);
    let ch = ofdm::analyze_channels(&pr.z, pr.sr, pr.real, &cp, &no_progress).unwrap();
    let (n, st) = ch.service.expect("service symbols");
    let pts = ch.constellation(12, false, n, st, None);
    let coh = {
        let m: f64 = pts.iter().map(|v| f64::from(v.re)).sum::<f64>();
        let q: f64 = pts.iter().map(|v| f64::from(v.im)).sum::<f64>();
        (m * m + q * q).sqrt() / pts.len() as f64
    };
    eprintln!(
        "ADP offset {:+.4} Hz (truth 0) over {} symbols: service-point coherence {coh:.3}",
        a.offset_hz, ch.nsym
    );
    assert_eq!(
        angle_clusters(&pts),
        1,
        "service points smeared by the offset error"
    );
}

/// DRM: Each = 15 / Start+ = 0 collapses a data channel (service symbol).
#[test]
fn drm_each_15() {
    let p = OfdmParams::drm(12000.0).with_duration(12.0);
    let (_, ch) = channels_of(&p, Some(30.0));
    assert_eq!(ch.service, Some((15, 0)));
    assert_eq!(angle_clusters(&ch.constellation(25, false, 15, 0, None)), 1);
    assert_ne!(angle_clusters(&ch.constellation(25, false, 15, 7, None)), 1);
}

// ---------------------------------------------------------------------------------------------
// Edge cases
// ---------------------------------------------------------------------------------------------

#[test]
fn very_short_fragments() {
    let p = OfdmParams::test2().with_duration(2.0);
    let s = signal(&p, None, 1);
    // < 2 symbols (LS 96): clean error, no panic.
    let mut bad_am = Vec::new();
    for n in [0usize, 1, 10, 96, 150, 191] {
        let sel = Selection::default().with_time(1000, 1000 + n);
        match ofdm::prepare(&s, &sel, &no_progress) {
            Err(_) => {}
            Ok(pr) => {
                let r = ofdm::find_ct(&pr.z, pr.sr, &CtParams::default(), &no_progress);
                // Am is documented as normalized 0…1.
                if let Ok(r) = &r {
                    let ams: Vec<f64> = r.candidates.iter().map(|c| c.am).collect();
                    bad_am.extend(
                        ams.iter()
                            .filter(|a| !a.is_finite() || **a > 1.0 + 1e-6)
                            .map(|a| format!("{n} samples: Am {a:.3}")),
                    );
                }
                let mut ap = OfdmAdpParams::new(80, 16);
                ap.ls = Some(96.0);
                let a = ofdm::ofdm_adp(&pr.z, pr.sr, pr.real, &ap, &no_progress);
                assert!(a.is_err() || a.unwrap().br.is_finite(), "{n}");
                let cp = ofdm::ChannelParams::new(80, 16, 96.0, 16.0);
                if let Ok(ch) = ofdm::analyze_channels(&pr.z, pr.sr, pr.real, &cp, &no_progress) {
                    // Must not panic on the accessors either.
                    let _ = ch.symbol_db(0);
                    let _ = ch.matrix(ofdm::channels::MatrixKind::Phase);
                    let _ = ch.dominant_modulation();
                }
            }
        }
    }
    assert!(bad_am.is_empty(), "Am outside 0…1: {bad_am:?}");
}

/// Three symbols (288 samples) are enough for 2 summed symbols + LU: Find CT with symbols = 2
/// should still find LU/LG 80/16 (the short-fragment LS shrink must not exclude LS = 96).
#[test]
fn three_symbol_fragment_finds_ls() {
    let p = OfdmParams::test2().with_duration(2.0);
    let s = signal(&p, None, 1);
    let sel = Selection::default().with_time(960, 960 + 288);
    let pr = ofdm::prepare(&s, &sel, &no_progress).unwrap();
    let r = ofdm::find_ct(
        &pr.z,
        pr.sr,
        &CtParams {
            symbols: 2,
            ..Default::default()
        },
        &no_progress,
    )
    .unwrap();
    eprintln!(
        "288 samples: LS range {:?}, warnings {:?}, top {:?}",
        r.ls_range,
        r.warnings,
        r.candidates.first().map(|c| (c.lu, c.lg, c.am))
    );
    let c = r.candidates.first().expect("a candidate");
    assert_eq!((c.lu, c.lg), (80, 16));
}

/// Non-OFDM inputs: noise, a single tone, FSK-2, silence, DC — no panic, no confident triangle
/// (Am of a real CP triangle at 20 dB is > 0.9; noise ≈ 1/√(K·LG)).
#[test]
fn no_ofdm_inputs() {
    let sr = 8000.0;
    let n = 10 * 8000;
    let cases: Vec<(&str, Samples)> = vec![
        ("noise", sa_gen::white_noise(n, 0.3, false, 3)),
        ("tone 1000 Hz", sa_gen::tone(sr, n, 1000.0, 0.5, 0.0)),
        (
            "tone 1000 Hz + noise 20 dB",
            add_awgn(&sa_gen::tone(sr, n, 1000.0, 0.5, 0.0), 20.0, 4),
        ),
        (
            "FSK-2 50 Bd shift 200",
            sa_gen::fsk(&sa_gen::FskParams {
                sample_rate: sr,
                carrier: 1500.0,
                shift: 200.0,
                levels: 2,
                baud: 50.0,
                len: n,
                amp: 0.5,
                complex: false,
                seed: 5,
            }),
        ),
        ("silence", Samples::Real(vec![0.0f32; n].into())),
        ("DC", Samples::Real(vec![0.5f32; n].into())),
    ];
    let mut fails = Vec::new();
    for (name, x) in cases {
        let s = Signal::new(x, sr, name);
        let pr = prep(&s);
        let r = ofdm::find_ct(&pr.z, pr.sr, &CtParams::default(), &no_progress);
        match r {
            Err(e) => eprintln!("{name}: error {e}"),
            Ok(r) => {
                let top = r.candidates.first().map(|c| (c.lu, c.lg, c.am));
                eprintln!("{name}: {} candidates, top {top:?}", r.candidates.len());
                if r.candidates.iter().any(|c| !c.am.is_finite()) {
                    fails.push(format!("{name}: non-finite Am"));
                }
                if let Some((lu, lg, am)) = top
                    && am > 0.5
                {
                    fails.push(format!(
                        "{name}: confident false triangle LU {lu} LG {lg} Am {am:.3}"
                    ));
                }
            }
        }
    }
    check(fails);
}

/// Hard limiting (T-13) keeps the CP structure of a real record.
#[test]
fn clipped_signal() {
    let p = OfdmParams::test2().with_duration(10.0);
    let s = signal(&p, Some(20.0), 12);
    let lim = apply(OpKind::Limiter, &s, |_| {});
    let pr = prep(&lim);
    let r = find(&pr);
    assert_eq!((r.candidates[0].lu, r.candidates[0].lg), (80, 16));
    let a = adp(&pr, 80, 16, 96.0);
    eprintln!(
        "clipped: Br {:.6} Am {:.3} channels {}",
        a.br, a.am, a.channels
    );
    assert!((a.br - p.br()).abs() / p.br() < 1e-5);
}

/// Odd FFT size (LU 75) — Find CT and channel analysis handle odd LU (only the K list drops it).
#[test]
fn odd_lu() {
    let mut p = OfdmParams::test2();
    p.lu = 75;
    p.lg = 21;
    p.fd = 6000.0;
    p.sample_rate = 6000.0;
    p.first_bin = 5;
    p.channels = 25;
    p.modulation = OfdmModulation::Qpsk;
    let p = p.with_duration(10.0);
    let mut fails = Vec::new();
    golden("odd LU 75/21", &p, Some(20.0), &mut fails);
    let (pr, ch) = channels_of(&p, Some(20.0));
    {
        let mut ap = OfdmAdpParams::new(p.lu, p.lg);
        ap.ls = Some(p.ls() as f64);
        ap.band = pr.band;
        let a = ofdm::ofdm_adp(&pr.z, pr.sr, pr.real, &ap, &no_progress).unwrap();
        eprintln!(
            "odd LU ADP: symbol_rotation {:?}, k_frac {:?} proven {}, offset {:+.4} ({}), \
             passed to Channels {:?}",
            a.symbol_rotation,
            a.k_frac,
            a.k_frac_proven,
            a.offset_hz,
            a.offset_method,
            ch.params.symbol_rotation
        );
    }
    if ch.channel_bins.len() != 25 {
        fails.push(format!("odd LU: {} channels", ch.channel_bins.len()));
    }
    // Lead decision: K = 7/25 is not provable at 20 dB, so the per-symbol rotation is unknown
    // and the combined class is the honest answer. With a known rotation, plain QPSK is required.
    let ok = match ch.params.symbol_rotation {
        Some(_) => ch.dominant_modulation() == Some(ChannelMod::Qpsk),
        None => matches!(
            ch.dominant_modulation(),
            Some(ChannelMod::Qpsk | ChannelMod::QpskOrPi4)
        ),
    };
    if !ok {
        fails.push(format!("odd LU: {:?}", ch.dominant_modulation()));
    }
    check(fails);
}

/// Extreme SR: 100 MHz record (Fd = SR, LU 1024 / LG 256, Br 78 125 Bd) with a matching Br range,
/// and 48 kHz WinDRM with the default range (LS range wide).
#[test]
fn extreme_sample_rates() {
    let mut p = OfdmParams::test2();
    p.fd = 100e6;
    p.sample_rate = 100e6;
    p.lu = 1024;
    p.lg = 256;
    p.first_bin = 100;
    p.channels = 600;
    p.modulation = OfdmModulation::Qpsk;
    p.complex = true;
    p.symbols = 80;
    let pr = prep(&signal(&p, Some(20.0), 13));
    let r = ofdm::find_ct(
        &pr.z,
        pr.sr,
        &CtParams {
            min_br: 20_000.0,
            max_br: 200_000.0,
            ..Default::default()
        },
        &no_progress,
    )
    .unwrap();
    assert_eq!((r.candidates[0].lu, r.candidates[0].lg), (1024, 256));
    let a = adp(&pr, 1024, 256, 1280.0);
    eprintln!(
        "100 MHz: Br {:.3} (rel {:.2e}), channels {}",
        a.br,
        (a.br - p.br()).abs() / p.br(),
        a.channels
    );
    assert!((a.br - p.br()).abs() / p.br() < 1e-5);
    assert_eq!(a.channels, 600);

    let q = OfdmParams::windrm(48000.0).with_duration(20.0);
    let pr = prep(&signal(&q, Some(20.0), 14));
    let t = Instant::now();
    let r = find(&pr);
    eprintln!(
        "48 kHz WinDRM: {:?}, exhaustive {}, top {:?}",
        t.elapsed(),
        r.exhaustive,
        r.candidates.first().map(|c| (c.lu, c.lg, c.ls, c.am))
    );
    let c = r.candidates[0];
    let ls_exp = 215.0 * 48000.0 / q.fd;
    assert!((c.ls as f64 - ls_exp).abs() <= 1.01, "{c:?}");
    let a = adp(&pr, c.lu, c.lg, c.ls as f64);
    assert!((a.br - q.br()).abs() / q.br() < 1e-5, "Br {}", a.br);
}

/// LS near the O-2 limit of 32000 samples (LU 25600 / LG 6400 at 8 kHz, Br 0.25 Bd).
#[test]
fn ls_near_32000() {
    let mut p = OfdmParams::test2();
    p.fd = 8000.0;
    p.sample_rate = 8000.0;
    p.lu = 25600;
    p.lg = 6400;
    p.first_bin = 1600;
    p.channels = 1000;
    p.modulation = OfdmModulation::Qpsk;
    p.complex = true;
    p.symbols = 14;
    let pr = prep(&signal(&p, Some(20.0), 15));
    let t = Instant::now();
    let r = ofdm::find_ct(
        &pr.z,
        pr.sr,
        &CtParams {
            min_br: 0.2,
            max_br: 2.0,
            symbols: 12,
            ..Default::default()
        },
        &no_progress,
    )
    .unwrap();
    eprintln!(
        "LS 32000: {:?}, exhaustive {}, top {:?}",
        t.elapsed(),
        r.exhaustive,
        r.candidates.first().map(|c| (c.lu, c.lg, c.ls, c.am))
    );
    let c = r.candidates.first().expect("candidate");
    assert_eq!((c.lu, c.lg, c.ls), (25600, 6400, 32000));
}

/// Cancellation (O-1 "can be stopped at any moment"): Break at the first progress call and
/// mid-job; Find CT, ADP and channel analysis return `Cancelled` promptly.
#[test]
fn cancellation_mid_job() {
    let p = OfdmParams::windrm(8000.0).with_duration(30.0);
    let pr = prep(&signal(&p, Some(15.0), 16));
    for after in [0usize, 3, 10] {
        let calls = AtomicUsize::new(0);
        let cb = |_f: f32| {
            if calls.fetch_add(1, Ordering::Relaxed) >= after {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        };
        let t = Instant::now();
        let r = ofdm::find_ct(&pr.z, pr.sr, &CtParams::default(), &cb);
        eprintln!(
            "Find CT cancel after {after}: {:?} in {:?}",
            r.as_ref().err(),
            t.elapsed()
        );
        assert!(matches!(r, Err(OpError::Cancelled)), "after {after}: {r:?}");
        let calls = AtomicUsize::new(0);
        let cb = |_f: f32| {
            if calls.fetch_add(1, Ordering::Relaxed) >= after {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        };
        let mut ap = OfdmAdpParams::new(171, 43);
        ap.ls = Some(213.0);
        let a = ofdm::ofdm_adp(&pr.z, pr.sr, pr.real, &ap, &cb);
        assert!(
            matches!(a, Err(OpError::Cancelled)),
            "ADP after {after}: {a:?}"
        );
        let calls = AtomicUsize::new(0);
        let cb = |_f: f32| {
            if calls.fetch_add(1, Ordering::Relaxed) >= after {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        };
        let cp = ofdm::ChannelParams::new(171, 43, 213.4, 43.0);
        let ch = ofdm::analyze_channels(&pr.z, pr.sr, pr.real, &cp, &cb);
        if after == 0 {
            assert!(
                matches!(ch, Err(OpError::Cancelled)),
                "channels: {:?}",
                ch.err()
            );
        }
    }
    // prepare() also honours cancellation.
    let s = signal(&p, None, 1);
    let r = ofdm::prepare(&s, &Selection::default(), &|_| ControlFlow::Break(()));
    assert!(matches!(r, Err(OpError::Cancelled)), "{:?}", r.err());
}

/// ADP parameter edges: LU/LG invalid, block below MIN_BLOCK clamped, too few symbols.
#[test]
fn adp_parameter_edges() {
    let p = OfdmParams::test2().with_duration(10.0);
    let pr = prep(&signal(&p, Some(20.0), 17));
    for (lu, lg) in [(0, 16), (1, 16), (80, 0)] {
        let r = ofdm::ofdm_adp(
            &pr.z,
            pr.sr,
            pr.real,
            &OfdmAdpParams::new(lu, lg),
            &no_progress,
        );
        assert!(matches!(r, Err(OpError::Invalid(_))), "{lu}/{lg}");
    }
    let mut ap = OfdmAdpParams::new(80, 16);
    ap.block = 2;
    let r = ofdm::ofdm_adp(&pr.z, pr.sr, pr.real, &ap, &no_progress).unwrap();
    assert!(
        r.block_symbols >= ofdm::adp::MIN_BLOCK,
        "{}",
        r.block_symbols
    );
    assert!((r.br - p.br()).abs() / p.br() < 1e-5);
    // Block sizes 20 and 30 (O-10 "20–30, configurable").
    for b in [20, 30] {
        let mut ap = OfdmAdpParams::new(80, 16);
        ap.block = b;
        let r = ofdm::ofdm_adp(&pr.z, pr.sr, pr.real, &ap, &no_progress).unwrap();
        assert_eq!(r.block_symbols, b);
        assert!((r.br - p.br()).abs() / p.br() < 1e-5, "block {b}: {}", r.br);
        assert!(!r.iterations.is_empty() && r.iterations.len() <= 3);
    }
    // 10 symbols only.
    let short = &pr.z[..96 * 10];
    let r = ofdm::ofdm_adp(
        short,
        pr.sr,
        pr.real,
        &OfdmAdpParams::new(80, 16),
        &no_progress,
    );
    eprintln!(
        "ADP on 10 symbols: {:?}",
        r.as_ref().map(|r| (r.br, r.warnings.clone()))
    );
    if let Ok(r) = r {
        assert!(r.br.is_finite() && (r.br - p.br()).abs() / p.br() < 1e-3);
    }
    // Wrong LU (not the OFDM one): no panic, low Am.
    let r = ofdm::ofdm_adp(
        &pr.z,
        pr.sr,
        pr.real,
        &OfdmAdpParams::new(50, 10),
        &no_progress,
    );
    if let Ok(r) = r {
        eprintln!(
            "ADP wrong LU 50/10: Am {:.3}, moved {}",
            r.am, r.recheck_moved
        );
        assert!(r.am < 0.5);
    }
}

// The O-1 runtime check lives in `m6t_perf.rs` (its own test binary, no parallel load).

// ---------------------------------------------------------------------------------------------
// SignalParams.ofdm propagation through operations
// ---------------------------------------------------------------------------------------------

#[test]
fn signal_params_ofdm_propagation() {
    let p = OfdmParams::test2().with_duration(2.0);
    let s = signal(&p, None, 1);
    let parent = SignalParams {
        ofdm: Some(OfdmInfo {
            lu: 80,
            lg: 16,
            sr: 6400.0,
            channels: Some(30),
            offset_hz: Some(2.5),
        }),
        ..Default::default()
    };
    let run = |kind: OpKind, f: &dyn Fn(&mut Operation), sel: Selection| {
        let mut op = Operation::new(kind);
        f(&mut op);
        op.apply(&s, &sel, &parent, &no_progress).unwrap()
    };
    let band = Selection::default().with_freq(300.0, 3000.0);
    // Kept as is.
    for (kind, sel) in [
        (OpKind::Copy, Selection::default().with_time(0, 6400)),
        (OpKind::Filter, band),
    ] {
        let d = run(kind, &|_| {}, sel);
        assert_eq!(d.params.ofdm, parent.ofdm, "{kind:?}");
    }
    // Resample: tagged with the old SR → not valid at the new one.
    let d = run(
        OpKind::Resample,
        &|op| op.params.sr = Some(8000.0),
        Selection::default(),
    );
    let o = d.params.ofdm.expect("kept, tagged");
    assert!(!o.valid_at(d.signal.info.sample_rate));
    assert!(o.valid_at(6400.0));
    // Shift: offset dropped, LU/LG kept.
    let d = run(
        OpKind::Shift,
        &|op| op.params.hz = Some(100.0),
        Selection::default(),
    );
    let o = d.params.ofdm.expect("kept");
    assert_eq!((o.lu, o.lg, o.offset_hz), (80, 16, None));
    assert!(o.valid_at(d.signal.info.sample_rate));
    // Invert: offset dropped.
    let d = run(OpKind::Invert, &|_| {}, Selection::default());
    assert_eq!(d.params.ofdm.map(|o| o.offset_hz), Some(None));
    // Envelope / ACF: not OFDM any more.
    let d = run(OpKind::Envelope, &|_| {}, Selection::default());
    assert_eq!(d.params.ofdm, None);
    // ShiftDown of a band: if the rate changes, the LU/LG tag must not validate.
    let d = run(OpKind::ShiftDown, &|_| {}, band);
    if let Some(o) = d.params.ofdm {
        assert_eq!(o.offset_hz, None);
        eprintln!(
            "ShiftDown: SR {} → valid_at {}",
            d.signal.info.sample_rate,
            o.valid_at(d.signal.info.sample_rate)
        );
    }
    // Round-trip of the metadata in JSON.
    let j = serde_json::to_string(&parent).unwrap();
    let back: SignalParams = serde_json::from_str(&j).unwrap();
    assert_eq!(back.ofdm, parent.ofdm);
}

// ---------------------------------------------------------------------------------------------
// Pseudo-OFDM (O-35) and the generator (GEN-1)
// ---------------------------------------------------------------------------------------------

#[test]
fn pseudo_ofdm_formula_and_no_triangle() {
    let mut fails = Vec::new();
    for (tones, spacing, baud, snr) in [
        (64usize, 15.625, 10.0, None),
        (64, 15.625, 10.0, Some(15.0)),
        (16, 100.0, 40.0, Some(20.0)),
    ] {
        let g = sa_gen::PseudoOfdmParams {
            tones,
            spacing,
            baud,
            first_freq: 500.0,
            ..sa_gen::PseudoOfdmParams::mt63_like(20.0)
        };
        let mut x = sa_gen::pseudo_ofdm(&g);
        if let Some(sn) = snr {
            x = add_awgn(&x, sn, 19);
        }
        let s = Signal::new(x, 8000.0, "pseudo");
        let hi = 500.0 + (tones - 1) as f64 * spacing;
        let r = ofdm::pseudo_ofdm(
            &s,
            &Selection::default().with_freq(300.0, hi + 300.0),
            &ofdm::pseudo::PseudoParams {
                min_br: Some(3.0),
                max_br: Some(100.0),
                ..Default::default()
            },
            &no_progress,
        )
        .unwrap();
        eprintln!(
            "pseudo {tones}×{spacing} Hz @ {baud} Bd {snr:?}: dF {:.4}, Br {:?}, BW {:.1}, N \
             formula {:?}, counted {}",
            r.spacing_hz, r.br, r.bandwidth_hz, r.channels_formula, r.channels_counted
        );
        if (r.spacing_hz - spacing).abs() > 0.02 * spacing {
            fails.push(format!("{tones}: dF {}", r.spacing_hz));
        }
        if !r.br.is_some_and(|b| (b - baud).abs() < 0.01 * baud) {
            fails.push(format!("{tones}: Br {:?}", r.br));
        }
        if r.channels_counted.abs_diff(tones) > 1 {
            fails.push(format!("{tones}: counted {}", r.channels_counted));
        }
        if !r
            .channels_formula
            .is_some_and(|n| (n - tones as f64).abs() <= 2.0)
        {
            fails.push(format!("{tones}: formula {:?}", r.channels_formula));
        }
        // No CP → no confident triangle.
        let pr = prep(&s);
        if let Ok(ct) = ofdm::find_ct(&pr.z, pr.sr, &CtParams::default(), &no_progress)
            && let Some(c) = ct.candidates.first()
            && c.am > 0.5
        {
            fails.push(format!(
                "pseudo {tones}: false CP triangle LU {} LG {} Am {:.3}",
                c.lu, c.lg, c.am
            ));
        }
    }
    check(fails);
}

/// GEN-1: OFDM generator ground truth — the FFT of the useful part at Fd recovers the
/// transmitted values for every modulation; the offset moves the spectrum; real output has the
/// requested RMS; SR ≠ Fd output length.
#[test]
fn generator_ground_truth() {
    for m in [
        OfdmModulation::Bpsk,
        OfdmModulation::Qpsk,
        OfdmModulation::Psk8,
        OfdmModulation::Qam16,
        OfdmModulation::Dbpsk,
        OfdmModulation::Dqpsk,
        OfdmModulation::Pi4Dqpsk,
    ] {
        let mut p = OfdmParams::test2();
        p.modulation = m;
        p.complex = true;
        p.symbols = 8;
        p.pilots = vec![3];
        p.pilot_boost = 2.0;
        let Samples::Complex(x) = sa_gen::ofdm(&p) else {
            panic!()
        };
        let data = sa_gen::ofdm_data(&p);
        assert_eq!(x.len(), 8 * 96);
        // Gain from symbol 0, channel 0.
        let dft = |k: usize, c: usize| {
            let b = (p.first_bin + c as i64) as f64;
            let mut acc = num_c(0.0, 0.0);
            for i in 0..80 {
                let v = x[k * 96 + 16 + i];
                let w = num_c(0.0, -TAU * b * i as f64 / 80.0).exp();
                acc += num_c(f64::from(v.re), f64::from(v.im)) * w;
            }
            acc
        };
        let g = dft(0, 0) / data[0][0];
        for k in 0..8 {
            for c in [0usize, 3, 7, 29] {
                let got = dft(k, c) / g;
                assert!((got - data[k][c]).norm() < 1e-4, "{m:?} k {k} c {c}");
            }
            assert_eq!(data[k][3], num_c(2.0, 0.0));
        }
    }
    // Real output RMS and length at SR ≠ Fd.
    let mut p = OfdmParams::windrm(8000.0).with_duration(5.0);
    p.amp = 0.3;
    let Samples::Real(v) = sa_gen::ofdm(&p) else {
        panic!()
    };
    assert_eq!(v.len(), p.len());
    let rms = (v.iter().map(|&s| f64::from(s).powi(2)).sum::<f64>() / v.len() as f64).sqrt();
    assert!((rms - 0.3).abs() < 0.03, "rms {rms}");
    assert!(p.len() == (p.symbols as f64 * 215.0 * 8000.0 / p.fd).floor() as usize);
}

fn num_c(re: f64, im: f64) -> sa_dsp::fir::C64 {
    sa_dsp::fir::C64::new(re, im)
}

/// O-11 channel count must not depend on how empty the rest of the band is: MIL-39 recorded at
/// 8000 Hz and resampled to the valid formation rate 2·Fd = 14028.64 Hz (LS 324, LU 256, LG 68,
/// the second entry of the List of K) still has 39 channels; WinDRM at Fd, noiseless, has 51.
#[test]
fn channel_count_with_very_low_floor() {
    let mut fails = Vec::new();
    let p = OfdmParams::mil39(8000.0).with_duration(20.0);
    let s = signal(&p, Some(20.0), 21);
    let d = resample(&s, 2.0 * p.fd);
    let pr = prep(&d);
    let a = adp(&pr, 256, 68, 324.0);
    eprintln!(
        "MIL-39 8000 → 2·Fd: channels {} bins {}..{} (want 39, bins 10..48)",
        a.channels, a.first_bin, a.last_bin
    );
    if a.channels != 39 {
        fails.push(format!("MIL-39 at 2·Fd: {} channels", a.channels));
    }
    let cp = ofdm::ChannelParams::from_adp(&a, pr.band);
    let ch = ofdm::analyze_channels(&pr.z, pr.sr, pr.real, &cp, &no_progress).unwrap();
    eprintln!(
        "  occupancy floor {:.1} dB level {:.1} dB, channels {}",
        ch.occupancy.floor_db,
        ch.occupancy.level_db,
        ch.channel_bins.len()
    );
    let mut q = OfdmParams::windrm(8000.0).with_duration(20.0);
    q.sample_rate = q.fd;
    let pr = prep(&signal(&q, None, 1));
    let a = adp(&pr, 172, 43, 215.0);
    eprintln!(
        "WinDRM at Fd, clean, no offset: channels {} bins {}..{}",
        a.channels, a.first_bin, a.last_bin
    );
    if a.channels != 51 {
        fails.push(format!("WinDRM at Fd clean: {} channels", a.channels));
    }
    check(fails);
}
