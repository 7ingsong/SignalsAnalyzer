//! Tester: golden HF-modem-like OFDM bursts (`sa_gen::OfdmParams::hf_modem_like`) with known
//! numerology — Δf 37.5 Hz, LU 256, LG 64, K = 1/4 at Fd 9600 Hz, 73 QPSK channels on bins
//! 9…81, a fixed pilot on the top bin, scattered pilots on the other odd bins with a cycle of
//! 3 symbols — against O-10 (ADP on a whole burst), O-11 (offset, sign, uncertainty k = 2),
//! O-30 (channel count by level), O-34 (pilots, modulation) and O-36 (pilot track, the fixed
//! pilot vs track cross-check and its warning).
//!
//! The offset sweep over every m (0, ±1, ±2) and SNR 10…30 dB lives in
//! `slow_m6t_hf_modem_sweep.rs`; here one or two signals per property.

use sa_analysis::ofdm::channels::{ChannelMod, PilotModel};
use sa_analysis::ofdm::{
    self, ChannelAnalysis, CtParams, OfdmAdpParams, OfdmReliability, Prepared,
};
use sa_core::{Samples, Selection, Signal};
use sa_dsp::no_progress;
use sa_gen::{OfdmParams, add_awgn};

const SHIFT: f64 = 37.5;
/// The disagreement warning of O-36.
const DISAGREE: &str = "the fixed pilot and the pilot track differ by";

/// A two-path HF channel: an echo 1.5 ms late at −6 dB (notches of the channel at about
/// −6 dB, so the in-band levels ripple by ≈ 9.5 dB).
fn two_path() -> Vec<(f64, f64, f64)> {
    vec![(1.5e-3, 0.35, 0.35)]
}

fn burst(secs: f64, offset: f64, seed: u64) -> OfdmParams {
    let mut p = OfdmParams::hf_modem_like(9600.0).with_duration(secs);
    p.echoes = two_path();
    p.offset_hz = offset;
    p.seed = seed;
    p.amp = 0.2;
    p
}

fn prep_samples(x: Samples, sr: f64, sel: &Selection) -> Prepared {
    let s = Signal::new(x, sr, "burst");
    ofdm::prepare(&s, sel, &no_progress).unwrap()
}

fn prep(p: &OfdmParams, snr: f64, seed: u64) -> Prepared {
    prep_samples(
        add_awgn(&sa_gen::ofdm(p), snr, seed),
        p.sample_rate,
        &Selection::default(),
    )
}

struct Run {
    ct: ofdm::CtCandidate,
    adp: ofdm::OfdmAdpResult,
    ch: ChannelAnalysis,
}

/// Find CT → ADP → Channels, as the app / `sa ofdm channels` without --lu/--lg.
fn run(pr: &Prepared) -> Run {
    let r = ofdm::find_ct(&pr.z, pr.sr, &CtParams::default(), &no_progress).unwrap();
    let ct = r.candidates[0];
    let mut p = OfdmAdpParams::new(ct.lu, ct.lg);
    p.ls = Some(ct.ls_frac);
    p.band = pr.band;
    let adp = ofdm::ofdm_adp(&pr.z, pr.sr, pr.real, &p, &no_progress).unwrap();
    let cp = ofdm::ChannelParams::from_adp(&adp, pr.band);
    let ch = ofdm::analyze_channels(&pr.z, pr.sr, pr.real, &cp, &no_progress).unwrap();
    Run { ct, adp, ch }
}

/// [`run`] that tolerates no structure found (short selections): `None` then.
fn try_run(pr: &Prepared) -> Option<Run> {
    let r = ofdm::find_ct(&pr.z, pr.sr, &CtParams::default(), &no_progress).ok()?;
    let ct = *r.candidates.first()?;
    let mut p = OfdmAdpParams::new(ct.lu, ct.lg);
    p.ls = Some(ct.ls_frac);
    p.band = pr.band;
    let adp = ofdm::ofdm_adp(&pr.z, pr.sr, pr.real, &p, &no_progress).ok()?;
    let cp = ofdm::ChannelParams::from_adp(&adp, pr.band);
    let ch = ofdm::analyze_channels(&pr.z, pr.sr, pr.real, &cp, &no_progress).ok()?;
    Some(Run { ct, adp, ch })
}

/// `x` wrapped into `[−p/2, p/2)`.
fn wrap(x: f64, p: f64) -> f64 {
    (x + p / 2.0).rem_euclid(p) - p / 2.0
}

/// Whole bins between the true and the reported offset (the channel grid's m).
fn grid_m(truth: f64, reported: f64) -> i64 {
    ((truth - reported) / SHIFT).round() as i64
}

struct Expect {
    /// True offset (Hz).
    offset: f64,
    /// Fixed pilot transmitted.
    fixed: bool,
    /// Scattered pilots transmitted (and the record long enough for them).
    scattered: bool,
    /// The fixed-pilot-vs-track warning is warranted.
    warn: Option<bool>,
}

/// Every golden assertion for one burst; returns |offset error| for the report.
fn check(tag: &str, r: &Run, e: &Expect) -> f64 {
    let (ct, adp, ch) = (&r.ct, &r.adp, &r.ch);
    let sr = ch.sr;
    // Find CT / ADP: LU and LG at the formation rate, Br within 0.001 % (OFDM target).
    let lu_at_sr = 256.0 * sr / 9600.0;
    assert!(
        (ct.lu as f64 - lu_at_sr).abs() <= 1.0,
        "{tag}: Find CT {ct:?}"
    );
    assert!(
        (adp.shift - SHIFT).abs() < 0.01,
        "{tag}: Shift {} ({adp:?})",
        adp.shift
    );
    assert!(
        (adp.br - 30.0).abs() <= 1e-5 * 30.0,
        "{tag}: Br {} (err {:.2e})",
        adp.br,
        (adp.br - 30.0) / 30.0
    );
    assert!(
        (adp.k - 0.25).abs() < 0.01,
        "{tag}: K {} ({:?})",
        adp.k,
        adp.k_frac
    );
    assert_eq!(adp.reliability, OfdmReliability::Reliable, "{tag}: {adp:?}");
    assert!(!adp.recheck_moved, "{tag}: {:?}", adp.warnings);
    // O-11: offset modulo the grid, within its own uncertainty (k = 2).
    let m = grid_m(e.offset, adp.offset_hz);
    let err = e.offset - adp.offset_hz - m as f64 * SHIFT;
    assert!(
        err.abs() <= adp.offset_unc_hz && err.abs() < 0.05,
        "{tag}: offset {:+.4} ± {:.4} ({}), truth {} (m {m}), err {err:+.4}",
        adp.offset_hz,
        adp.offset_unc_hz,
        adp.offset_method,
        e.offset
    );
    // O-30: 73 channels (±1) starting at bin 9 + m.
    let n = ch.channel_bins.len() as i64;
    assert!(
        (n - 73).abs() <= 1,
        "{tag}: {n} channels {:?} (level {} floor {})",
        ch.channel_bins,
        ch.occupancy.level_db,
        ch.occupancy.floor_db
    );
    assert!(
        (ch.occupancy.first_bin - (9 + m)).abs() <= 1
            && (ch.occupancy.last_bin - (81 + m)).abs() <= 1,
        "{tag}: bins {}…{} for m {m}",
        ch.occupancy.first_bin,
        ch.occupancy.last_bin
    );
    assert!(
        (adp.channels as i64 - 73).abs() <= 1,
        "{tag}: ADP channels {}",
        adp.channels
    );
    // O-34: pilots.
    let fixed: Vec<i64> = ch.pilots.iter().map(|p| p.bin).collect();
    if e.fixed {
        assert_eq!(fixed, vec![81 + m], "{tag}: fixed pilots");
    } else {
        assert!(fixed.is_empty(), "{tag}: false fixed pilots {fixed:?}");
    }
    if e.scattered {
        let s = ch
            .scattered
            .as_ref()
            .unwrap_or_else(|| panic!("{tag}: scattered pilots not found"));
        assert_eq!(s.cycle, 3, "{tag}: {s:?}");
        assert!(s.carriers.len() >= 30, "{tag}: {s:?}");
        // The transmitted pilots are on the odd nominal bins (9 + m … 79 + m step 2).
        assert!(
            s.carriers
                .iter()
                .all(|c| (c.0 - m).rem_euclid(2) == 1 && c.0 - m <= 79),
            "{tag}: carriers off the pilot grid {s:?}"
        );
        assert_eq!(ch.model, PilotModel::C, "{tag}");
    } else {
        assert!(
            ch.scattered.is_none(),
            "{tag}: false scattered {:?}",
            ch.scattered
        );
    }
    // Modulation: QPSK.
    assert_eq!(
        ch.dominant_modulation(),
        Some(ChannelMod::Qpsk),
        "{tag}: {:?}",
        ch.modulation
            .iter()
            .map(|m| (m.bin, m.modulation, m.tracked))
            .collect::<Vec<_>>()
    );
    // O-36: the warning only when warranted.
    let warned = adp.warnings.iter().any(|w| w.contains(DISAGREE));
    if let Some(w) = e.warn {
        assert_eq!(warned, w, "{tag}: warning {:?}", adp.warnings);
    }
    // The pilot track with a fixed pilot: its mean is the offset — modulo the grid rotation
    // K·Br = 7.5 Hz when m is not known (the CLI / app then anchor it at the ADP offset).
    if e.fixed {
        let t = ch.pilot_frequency_track().expect("pilot track");
        let mean = t.mean_hz + ch.params.offset_hz;
        let period = if t.rotation_known { SHIFT } else { 7.5 };
        assert!(
            (wrap(mean - adp.offset_hz, period)).abs() < 0.05,
            "{tag}: track mean {mean} vs ADP {} (rotation known {})",
            adp.offset_hz,
            t.rotation_known
        );
    }
    eprintln!(
        "{tag}: offset {:+.4} ± {:.4} ({}), err {err:+.4}, ch {n}, Br err {:.1e}",
        adp.offset_hz,
        adp.offset_unc_hz,
        adp.offset_method,
        (adp.br - 30.0) / 30.0
    );
    err.abs()
}

/// Runs every case of a loop, collecting the failures (one failing case does not hide the
/// others); panics with all of them at the end.
fn all_cases<T>(cases: impl IntoIterator<Item = T>, f: impl Fn(&T)) {
    let mut fails = Vec::new();
    for c in cases {
        if let Err(e) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(&c))) {
            let msg = e
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_default();
            fails.push(msg);
        }
    }
    assert!(
        fails.is_empty(),
        "{} failing case(s):\n{}",
        fails.len(),
        fails.join("\n")
    );
}

fn steady(offset: f64) -> Expect {
    Expect {
        offset,
        fixed: true,
        scattered: true,
        warn: Some(false),
    }
}

/// m = 0 / ±1 / +2 at 20 dB through two paths (one representative per m; the full grid of
/// offsets × SNR is the slow sweep).
#[test]
fn golden_offsets_every_m() {
    all_cases(
        [(0.0, 1u64), (-1.0, 2), (38.5, 3), (-20.0, 4), (76.0, 5)],
        |&(off, seed)| {
            let p = burst(16.0, off, seed);
            let r = run(&prep(&p, 20.0, 100 + seed));
            check(&format!("offset {off}"), &r, &steady(off));
        },
    );
}

/// The SNR ends: 10 dB (full-band, about 12.4 dB in the channels) and 30 dB.
#[test]
fn golden_snr_ends() {
    for (snr, seed) in [(10.0, 11u64), (30.0, 12)] {
        let p = burst(20.0, 1.0, seed);
        let r = run(&prep(&p, snr, 200 + seed));
        check(&format!("{snr} dB"), &r, &steady(1.0));
    }
}

/// Slow ionospheric wander of the offset (±0.5 Hz, period 10 s, whole periods over the
/// record so the mean is the nominal offset): the mean offset stands and the track shows the
/// swing; the fixed pilot and the track still agree on the mean (no warning).
#[test]
fn golden_wander() {
    for (off, seed) in [(-1.0, 21u64), (38.5, 22)] {
        let mut p = burst(30.0, off, seed);
        p.wander = (0.5, 10.0);
        let r = run(&prep(&p, 18.0, 300 + seed));
        let mut e = steady(off);
        e.warn = None; // reported below
        check(&format!("wander {off}"), &r, &e);
        let t = r.ch.pilot_frequency_track().unwrap();
        assert!(t.max_hz - t.min_hz > 0.5, "wander {off}: {t:?}");
        assert!(
            !r.adp.warnings.iter().any(|w| w.contains(DISAGREE)),
            "wander {off}: the mean of a drifting offset agrees; {:?}",
            r.adp.warnings
        );
    }
}

/// The fixed pilot with an amplitude fade of its own (−16 dB at the bottom, period 6 s; its
/// phase is untouched, as for a selective fade of the band edge): built from two renderings
/// of the same burst, with and without the pilot (same data, same scale). The offset must
/// stay right and no disagreement be reported (both estimates are right).
#[test]
fn faded_fixed_pilot_amplitude() {
    let p = burst(20.0, 1.0, 31);
    let x = faded_pilot(&p, |t| {
        0.16 + 0.84 * 0.5 * (1.0 + (std::f64::consts::TAU * t / 6.0).cos())
    });
    let pr = prep_samples(add_awgn(&x, 18.0, 331), 9600.0, &Selection::default());
    let r = run(&pr);
    let e = Expect {
        offset: 1.0,
        fixed: true,
        scattered: true,
        warn: Some(false),
    };
    check("faded pilot (amplitude)", &r, &e);
}

/// A fixed pilot fading through zero (gain cos(2πt/9): sign flips, i.e. phase jumps of π at
/// the nulls, the pilot's coherence over the record broken): the offset still within its
/// uncertainty of the truth, whatever the pilot detection says.
#[test]
fn faded_fixed_pilot_through_nulls() {
    let p = burst(24.0, -1.0, 32);
    let x = faded_pilot(&p, |t| (std::f64::consts::TAU * t / 9.0).cos());
    let pr = prep_samples(add_awgn(&x, 18.0, 332), 9600.0, &Selection::default());
    let r = run(&pr);
    let a = &r.adp;
    let err = wrap(a.offset_hz + 1.0, SHIFT);
    eprintln!(
        "nulls: {:+.4} ± {:.4} ({}), pilots {:?}, warnings {:?}",
        a.offset_hz,
        a.offset_unc_hz,
        a.offset_method,
        r.ch.pilots
            .iter()
            .map(|p| (p.bin, p.coherence))
            .collect::<Vec<_>>(),
        a.warnings
    );
    assert!(
        err.abs() <= a.offset_unc_hz && err.abs() < 0.05,
        "nulls: {:+.4} ± {:.4} ({}), err {err:+.4}",
        a.offset_hz,
        a.offset_unc_hz,
        a.offset_method
    );
    assert_eq!(r.ch.dominant_modulation(), Some(ChannelMod::Qpsk));
    assert!((r.ch.channel_bins.len() as i64 - 73).abs() <= 1);
}

/// `p` with its fixed pilot multiplied by `g(t)`: `B + g·(A − B)`, A the burst, B the same
/// burst without the pilot (amplitude rescaled so the data have the same scale; the tone and
/// BPSK preamble carry the same power in both).
fn faded_pilot(p: &OfdmParams, g: impl Fn(f64) -> f64) -> Samples {
    let a = sa_gen::ofdm(p);
    let mut q = p.clone();
    q.pilot_boost = 0.0;
    q.amp = p.amp * (72.0f64 / 73.0).sqrt();
    let b = sa_gen::ofdm(&q);
    let (Samples::Real(a), Samples::Real(b)) = (a, b) else {
        panic!("real expected")
    };
    let sr = p.sample_rate;
    a.iter()
        .zip(b.iter())
        .enumerate()
        .map(|(i, (&a, &b))| b + (g(i as f64 / sr) as f32) * (a - b))
        .collect::<Vec<f32>>()
        .into()
}

/// The fixed pilot's own value rotating (0.3 Hz: a disagreeing pilot) at other offsets than
/// the developer's (+1 Hz): m = −1 and m = 1. Warning, the uncertainty covers both values,
/// and the value kept is the true offset (the track agrees with the CP value).
#[test]
fn disagreeing_pilot_other_m() {
    for (off, seed) in [(-20.0, 41u64), (38.5, 42)] {
        let mut p = burst(20.0, off, seed);
        p.pilot_rotation = std::f64::consts::TAU * 0.3 / 30.0;
        let r = run(&prep(&p, 18.0, 400 + seed));
        let a = &r.adp;
        let m = grid_m(off, a.offset_hz);
        let truth = off - m as f64 * SHIFT;
        // The fine stage unresolved (O-11: the CP value is output): neither the pilot nor the
        // track is used, so no warning is due; the CP value must cover the truth.
        if a.offset_method == "CP" {
            assert!(
                (a.offset_hz - truth).abs() <= a.offset_unc_hz,
                "{off}: CP {:+.4} ± {:.4} vs {truth}",
                a.offset_hz,
                a.offset_unc_hz
            );
            eprintln!(
                "{off}: CP value {:+.4} ± {:.4}, no fine stage",
                a.offset_hz, a.offset_unc_hz
            );
            continue;
        }
        assert!(
            a.warnings.iter().any(|w| w.contains(DISAGREE)),
            "{off}: no warning {:?}",
            a.warnings
        );
        for want in [truth, truth + 0.3] {
            assert!(
                (a.offset_hz - want).abs() <= a.offset_unc_hz,
                "{off}: {:+.4} ± {:.4} does not cover {want} ({})",
                a.offset_hz,
                a.offset_unc_hz,
                a.offset_method
            );
        }
        assert!(
            (a.offset_hz - truth).abs() < 0.05,
            "{off}: kept the pilot, {:+.4} ({})",
            a.offset_hz,
            a.offset_method
        );
    }
}

/// A tiny pilot rotation (0.004 Hz, below the 0.01 Hz floor and the estimates'
/// uncertainty): no warning, a tight uncertainty.
#[test]
fn tiny_pilot_rotation_no_warning() {
    let mut p = burst(20.0, 1.0, 51);
    p.pilot_rotation = std::f64::consts::TAU * 0.004 / 30.0;
    let r = run(&prep(&p, 25.0, 451));
    let e = steady(1.0);
    check("tiny rotation", &r, &e);
    assert!(r.adp.offset_unc_hz < 0.03, "± {}", r.adp.offset_unc_hz);
}

/// Scattered pilots only (no fixed pilot): the M-th power estimate stands with a tight
/// uncertainty for m = 0, ±1, also under wander; no disagreement warning.
#[test]
fn scattered_only_tight_uncertainty() {
    for (off, wander, seed) in [(0.0, 0.0, 61u64), (-1.0, 0.0, 62), (38.5, 0.3, 63)] {
        let mut p = burst(20.0, off, seed);
        p.pilots.clear();
        p.wander = (wander, 10.0);
        let r = run(&prep(&p, 20.0, 500 + seed));
        let e = Expect {
            offset: off,
            fixed: false,
            scattered: true,
            warn: Some(false),
        };
        check(&format!("scattered only {off}"), &r, &e);
        // Under wander the M-th power's own (block) uncertainty grows with the drift.
        assert!(
            wander > 0.0 || r.adp.offset_unc_hz < 0.02,
            "scattered only {off}: ± {} ({})",
            r.adp.offset_unc_hz,
            r.adp.offset_method
        );
    }
}

/// Other record forms of the same burst: I/Q (complex) output, and a recording at 8000 Hz
/// and 12000 Hz (SR ≠ Fd: LU 213.3 / 320 samples).
#[test]
fn golden_iq_and_other_sample_rates() {
    let mut p = burst(16.0, 1.0, 71);
    p.complex = true;
    let r = run(&prep(&p, 20.0, 601));
    check("I/Q", &r, &steady(1.0));
    for (sr, seed) in [(8000.0, 72u64), (12000.0, 73)] {
        let mut p = OfdmParams::hf_modem_like(sr).with_duration(16.0);
        p.echoes = two_path();
        p.offset_hz = -1.0;
        p.seed = seed;
        p.amp = 0.2;
        let r = run(&prep(&p, 20.0, 600 + seed));
        check(&format!("SR {sr}"), &r, &steady(-1.0));
    }
}

/// O-34 edge case: very short selections of the burst (≤ 2 s: under 24 pilot symbols per
/// carrier at a cycle of 3) never report scattered pilots — neither the true cycle nor a
/// false one; a selection touching the record's end is valid.
#[test]
fn short_selections_no_false_scattered() {
    let p = burst(16.0, 1.0, 81);
    let x = add_awgn(&sa_gen::ofdm(&p), 20.0, 701);
    let n = x.len();
    for (a_s, len_s) in [(3.0, 0.6), (5.0, 1.0), (8.0, 1.5), (10.0, 2.0)] {
        let a = (a_s * 9600.0) as usize;
        let b = a + (len_s * 9600.0) as usize;
        let pr = prep_samples(x.clone(), 9600.0, &Selection::default().with_time(a, b));
        let Some(r) = try_run(&pr) else {
            eprintln!("{len_s} s at {a_s} s: no OFDM structure found");
            continue;
        };
        eprintln!(
            "{len_s} s at {a_s} s: LU {} LG {}, {} symbols, scattered {:?}",
            r.adp.lu, r.adp.lg, r.ch.nsym, r.ch.scattered
        );
        assert!(
            r.ch.scattered.is_none(),
            "{len_s} s at {a_s} s: {:?} ({} symbols)",
            r.ch.scattered,
            r.ch.nsym
        );
    }
    // The last 1.2 s (the odd-only tail included).
    let pr = prep_samples(
        x.clone(),
        9600.0,
        &Selection::default().with_time(n - 11520, n),
    );
    if let Some(r) = try_run(&pr) {
        assert!(r.ch.scattered.is_none(), "tail: {:?}", r.ch.scattered);
    }
    // Pilot-free QPSK with the modem's numerology, 2.5 s and 4 s, several seeds: no scattered
    // pilots by chance (coherence threshold vs the number of tests).
    for secs in [2.5, 4.0] {
        for seed in 0..4u64 {
            let mut p = burst(secs, 0.7, 90 + seed);
            p.pilots.clear();
            p.scattered.clear();
            p.burst = None;
            let r = run(&prep(&p, 25.0, 800 + seed));
            assert!(
                r.ch.scattered.is_none(),
                "pilot-free {secs} s seed {seed}: {:?}",
                r.ch.scattered
            );
            assert!(
                r.ch.pilots.is_empty(),
                "pilot-free {secs} s: {:?}",
                r.ch.pilots
            );
        }
    }
}

// ---- Focused repros of the bugs found (see the module docs of each) ----

/// BUG (O-30): an isolated noise bin far below the channel level, apart from the block, is
/// counted as a channel. Offset 0, seed 1, 20 dB, two paths: channels "bins 4…81" — bin 4
/// (150 Hz) is 18 dB under the channels' median, 6 dB over the floor, 4 bins away from the
/// block (bins 5…8 are empty). O-30: a short run ≥ 3 dB under the median apart from the
/// block is not a channel.
#[test]
fn bug_isolated_noise_bin_counted_as_channel() {
    let p = burst(16.0, 0.0, 1);
    let r = run(&prep(&p, 20.0, 101));
    let outside: Vec<i64> =
        r.ch.channel_bins
            .iter()
            .copied()
            .filter(|&b| !(9..=81).contains(&b))
            .collect();
    assert!(
        outside.is_empty(),
        "bins outside the block 9…81 counted as channels: {outside:?} (levels {:?}, floor {}, level {})",
        outside
            .iter()
            .map(|&b| r.ch.occupancy.power_db[(b - r.ch.occupancy.bin0) as usize])
            .collect::<Vec<_>>(),
        r.ch.occupancy.floor_db,
        r.ch.occupancy.level_db
    );
}

/// BUG (O-11/O-36): the fixed-pilot (M = 1) fine estimate is biased by the symbol-length
/// (Br) error of ADP — a band-edge pilot (bin 81, 3037.5 Hz) turns by the timing drift — and
/// its uncertainty does not include it. A steady burst (no pilot rotation): the values'
/// estimate misses the truth by more than its own uncertainty; with the exact LS (320) the
/// same estimate is right. Consequence: unwarranted "differ by" warnings on steady signals.
#[test]
fn bug_fixed_pilot_estimate_biased_by_br_error() {
    all_cases([(52u64, 452u64), (51, 451)], |&(seed, nseed)| {
        let p = burst(20.0, 1.0, seed);
        let pr = prep(&p, 25.0, nseed);
        let r = run(&pr);
        let cp = ofdm::ChannelParams::from_adp(&r.adp, pr.band);
        let ch = ofdm::analyze_channels(&pr.z, pr.sr, pr.real, &cp, &no_progress).unwrap();
        let (o, _) = ch.fine_offset_with_alt().unwrap();
        let err = o.residual_hz + cp.offset_hz - 1.0;
        assert!(
            err.abs() <= o.uncertainty_hz,
            "seed {seed}: fixed-pilot estimate err {err:+.4} > its ± {:.4} (Br err {:.2e}); \
             ADP warnings {:?}",
            o.uncertainty_hz,
            (r.adp.br - 30.0) / 30.0,
            r.adp.warnings
        );
        assert!(
            !r.adp.warnings.iter().any(|w| w.contains(DISAGREE)),
            "seed {seed}: steady signal, unwarranted {:?}",
            r.adp.warnings
        );
    });
}

/// BUG (O-34/O-36): scattered pilots only, the channels whole bins off the grid (m ≠ 0) and
/// any slow wander of the offset (even ±0.1 Hz): QPSK data is identified as π/4-DQPSK
/// (m = ±1) or DQPSK / unknown (m = 2) on the pilot-tracked values. The same signal without
/// wander, at m = 0, or with the fixed pilot is QPSK.
#[test]
fn bug_scattered_only_off_grid_wander_modulation() {
    all_cases(
        [(38.5, 0.1, 63u64), (-36.5, 0.3, 63), (76.0, 0.3, 63)],
        |&(off, w, seed)| {
            let mut p = burst(20.0, off, seed);
            p.pilots.clear();
            p.wander = (w, 10.0);
            let r = run(&prep(&p, 20.0, 500 + seed));
            assert_eq!(
                r.ch.dominant_modulation(),
                Some(ChannelMod::Qpsk),
                "offset {off}, wander ±{w} Hz: {:?}",
                r.ch.modulation
                    .iter()
                    .take(4)
                    .map(|m| (m.bin, m.modulation, m.tracked))
                    .collect::<Vec<_>>()
            );
        },
    );
}
