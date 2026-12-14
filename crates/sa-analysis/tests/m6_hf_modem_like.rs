//! M6 golden tests on an HF-modem-like OFDM burst (from a public modem description, see
//! `sa_gen::OfdmParams::hf_modem_like`): 73 QPSK carriers on bins 9…81, Δf 37.5 Hz, K = 1/4, a
//! fixed pilot on bin 81 and scattered pilots on the other odd bins (cycle 3), a preamble
//! (tone, single-carrier BPSK, even-only and odd-only symbols) and an odd-only tail, through a
//! 3-path channel with a frequency offset and noise.
//!
//! O-10 (ADP verdict on the whole burst), O-11 (offset and its sign), O-30 (channel count),
//! O-34 (pilots, modulation), O-36 (pilot tracking).

use sa_analysis::ofdm::channels::{ChannelMod, PilotModel};
use sa_analysis::ofdm::{
    self, ChannelAnalysis, CtParams, OfdmAdpParams, OfdmReliability, Prepared,
};
use sa_core::{Selection, Signal};
use sa_dsp::no_progress;
use sa_gen::{OfdmModulation, OfdmParams, add_awgn};

/// Echoes of the test channel: 1.2 ms at −9 dB, 4.5 ms at −15 dB (delays below the 6.7 ms
/// guard interval, but longer than the part of it the CP noise windows leave free; the
/// notches of the channel stay above −7 dB).
const ECHOES: [(f64, f64, f64); 2] = [(1.2e-3, 0.3, 0.2), (4.5e-3, -0.12, 0.12)];

/// The burst: `secs` seconds at SR 9600 Hz, formation rate `fd`, offset `offset` Hz.
fn burst(fd: f64, secs: f64, offset: f64, seed: u64) -> OfdmParams {
    let mut p = OfdmParams::hf_modem_like(9600.0).with_duration(secs);
    p.fd = fd;
    p.echoes = ECHOES.to_vec();
    p.offset_hz = offset;
    p.seed = seed;
    p.amp = 0.2;
    p
}

fn prep(p: &OfdmParams, snr: f64, seed: u64) -> Prepared {
    let x = add_awgn(&sa_gen::ofdm(p), snr, seed);
    let s = Signal::new(x, p.sample_rate, "burst");
    ofdm::prepare(&s, &Selection::default(), &no_progress).unwrap()
}

struct Run {
    ct: ofdm::CtCandidate,
    adp: ofdm::OfdmAdpResult,
    ch: ChannelAnalysis,
}

/// Find CT → ADP → channels, as `sa ofdm channels` without --lu/--lg.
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

/// The full check of a burst with offset `offset` (see the module docs).
fn check(tag: &str, run: &Run, fd: f64, offset: f64) {
    let (ct, adp, ch) = (&run.ct, &run.adp, &run.ch);
    // Find CT and ADP: LU / LG, Br.
    assert_eq!((ct.lu, ct.lg), (256, 64), "{tag}: {ct:?}");
    assert_eq!((adp.lu, adp.lg), (256, 64), "{tag}: {adp:?}");
    let br = fd / 320.0;
    assert!(
        (adp.br - br).abs() < 2e-5 * br,
        "{tag}: Br {} vs {br}",
        adp.br
    );
    // O-10: a whole burst (preamble included) is a reliable OFDM structure, without a
    // spurious LU recheck.
    assert_eq!(adp.reliability, OfdmReliability::Reliable, "{tag}: {adp:?}");
    assert!(adp.am >= 0.5, "{tag}: Am {}", adp.am);
    assert!(!adp.recheck_moved, "{tag}: {:?}", adp.warnings);
    assert!(
        !adp.warnings.iter().any(|w| w.contains("recheck")),
        "{tag}: {:?}",
        adp.warnings
    );
    // O-11: the offset with its sign (the channels sit `offset` Hz above the grid).
    assert!(
        (adp.offset_hz - offset).abs() < 0.05,
        "{tag}: offset {} ({}) vs {offset}",
        adp.offset_hz,
        adp.offset_method
    );
    // O-30: 73 channels, bins 9…81.
    assert_eq!(ch.channel_bins.len(), 73, "{tag}: {:?}", ch.channel_bins);
    assert_eq!(
        (ch.occupancy.first_bin, ch.occupancy.last_bin),
        (9, 81),
        "{tag}"
    );
    assert_eq!(adp.channels, 73, "{tag}: ADP channels");
    // The floor is the noise of the empty bins, well below the channels.
    assert!(
        ch.occupancy.level_db - ch.occupancy.floor_db > 10.0,
        "{tag}: level {} floor {}",
        ch.occupancy.level_db,
        ch.occupancy.floor_db
    );
    // O-34: the fixed pilot on bin 81, scattered pilots on the odd bins with a cycle of 3,
    // three interleaved sets.
    let fixed: Vec<i64> = ch.pilots.iter().map(|p| p.bin).collect();
    assert_eq!(fixed, vec![81], "{tag}: fixed pilots");
    let s = ch
        .scattered
        .as_ref()
        .unwrap_or_else(|| panic!("{tag}: no scattered pilots"));
    assert_eq!(s.cycle, 3, "{tag}: {s:?}");
    assert!(s.carriers.len() >= 33, "{tag}: {s:?}");
    assert!(s.carriers.iter().all(|c| c.0 % 2 == 1), "{tag}: {s:?}");
    for w in s.carriers.windows(2) {
        if w[1].0 - w[0].0 == 2 {
            assert_eq!(w[1].1, (w[0].1 + 1) % 3, "{tag}: sets {s:?}");
        }
    }
    assert_eq!(ch.model, PilotModel::C, "{tag}");
    // Modulation: QPSK, judged against the pilots.
    assert_eq!(
        ch.dominant_modulation(),
        Some(ChannelMod::Qpsk),
        "{tag}: {:?}",
        ch.modulation
            .iter()
            .map(|m| (m.bin, m.modulation, m.abs_coh[2]))
            .collect::<Vec<_>>()
    );
    // O-36: the pilot track's mean agrees with the offset.
    let t = ch.pilot_frequency_track().expect("pilot track");
    assert!(
        (t.mean_hz + ch.params.offset_hz - offset).abs() < 0.05,
        "{tag}: track {t:?}"
    );
}

/// At SR = Fd, offset +1 Hz, 15 dB.
#[test]
fn hf_modem_like_burst_at_fd() {
    let p = burst(9600.0, 24.0, 1.0, 3);
    let pr = prep(&p, 15.0, 11);
    check("Fd, +1 Hz", &run(&pr), 9600.0, 1.0);
}

/// The transmitter's clock 60 ppm fast (SR ≠ Fd), offset −1.1 Hz (the other sign), 12 dB.
#[test]
fn hf_modem_like_burst_clock_error_negative_offset() {
    let fd = 9600.0 * (1.0 + 60e-6);
    let p = burst(fd, 24.0, -1.1, 5);
    let pr = prep(&p, 12.0, 12);
    check("SR ≠ Fd, −1.1 Hz", &run(&pr), fd, -1.1);
}

/// Leading silence before the burst (the user's V fragment starts early): ADP still finds the
/// OFDM structure and its offset.
#[test]
fn hf_modem_like_burst_after_silence() {
    let p = burst(9600.0, 20.0, 0.8, 7);
    let x = sa_gen::ofdm(&p);
    let sa_core::Samples::Real(v) = x else {
        panic!("real expected")
    };
    let mut y = vec![0.0f32; 9600];
    y.extend_from_slice(&v);
    y.extend(std::iter::repeat_n(0.0, 4800));
    let x = add_awgn(&y.into(), 15.0, 13);
    let s = Signal::new(x, 9600.0, "burst");
    let pr = ofdm::prepare(&s, &Selection::default(), &no_progress).unwrap();
    let r = run(&pr);
    assert!(r.adp.recheck_start > 0, "{:?}", r.adp);
    check("after silence", &r, 9600.0, 0.8);
}

/// A drifting offset (±0.3 Hz over 16 s, like ionospheric Doppler): the pilots are still found
/// (from symbol to symbol), the mean offset is right and the track shows the drift.
#[test]
fn hf_modem_like_burst_with_wandering_offset() {
    let mut p = burst(9600.0, 32.0, 0.5, 9);
    p.wander = (0.3, 16.0);
    let pr = prep(&p, 15.0, 14);
    let r = run(&pr);
    // Mean of 0.5 + 0.3·sin(2πt/16) over the analysed symbols (whole periods: ≈ 0.5).
    check("wander", &r, 9600.0, 0.5);
    let t = r.ch.pilot_frequency_track().unwrap();
    assert!(t.max_hz - t.min_hz > 0.4, "{t:?}");
}

/// Edge cases: data channels without pilots (no pilots found, no scattered pilots), fixed
/// pilot only, 16-QAM with the same pilots (never QPSK), noise alone (no scattered pilots).
#[test]
fn hf_modem_like_edge_cases() {
    // No pilots at all.
    let mut p = burst(9600.0, 16.0, 0.0, 21);
    p.pilots.clear();
    p.scattered.clear();
    let r = run(&prep(&p, 15.0, 15));
    assert!(r.ch.pilots.is_empty(), "{:?}", r.ch.pilots);
    assert!(r.ch.scattered.is_none(), "{:?}", r.ch.scattered);
    assert_eq!(r.ch.channel_bins.len(), 73);
    // Fixed pilot only.
    let mut p = burst(9600.0, 16.0, 0.6, 22);
    p.scattered.clear();
    let r = run(&prep(&p, 15.0, 16));
    assert_eq!(
        r.ch.pilots.iter().map(|p| p.bin).collect::<Vec<_>>(),
        vec![81]
    );
    assert!(r.ch.scattered.is_none(), "{:?}", r.ch.scattered);
    assert!((r.adp.offset_hz - 0.6).abs() < 0.05, "{}", r.adp.offset_hz);
    assert_eq!(r.ch.dominant_modulation(), Some(ChannelMod::Qpsk));
    // 16-QAM data with the same pilots: never QPSK.
    let mut p = burst(9600.0, 24.0, 0.3, 23);
    p.modulation = OfdmModulation::Qam16;
    let r = run(&prep(&p, 25.0, 17));
    assert_eq!(r.ch.scattered.as_ref().map(|s| s.cycle), Some(3));
    assert_ne!(r.ch.dominant_modulation(), Some(ChannelMod::Qpsk));
    // Noise alone, analysed with the modem's parameters: no pilots of either kind.
    let x = sa_gen::white_noise(9600 * 12, 0.1, false, 31);
    let s = Signal::new(x, 9600.0, "noise");
    let pr = ofdm::prepare(&s, &Selection::default(), &no_progress).unwrap();
    let mut cp = ofdm::ChannelParams::new(256, 64, 320.0, 64.0);
    cp.bins = Some((5, 90));
    let ch = ofdm::analyze_channels(&pr.z, pr.sr, pr.real, &cp, &no_progress).unwrap();
    assert!(ch.pilots.is_empty(), "{:?}", ch.pilots);
    assert!(ch.scattered.is_none(), "{:?}", ch.scattered);
}

/// O-11: the fixed pilot disagrees with the pilot track (here a pilot whose own value turns
/// by 0.3 Hz; on air, a faded band-edge pilot or a drifting offset): ADP keeps the estimate
/// the CP value supports (the track of the 37 pilot carriers), warns, and its uncertainty
/// covers both values.
#[test]
fn disagreeing_fixed_pilot_is_covered() {
    let mut p = burst(9600.0, 24.0, 1.0, 31);
    let br = p.fd / 320.0;
    p.pilot_rotation = std::f64::consts::TAU * 0.3 / br;
    let r = run(&prep(&p, 15.0, 32));
    let a = &r.adp;
    assert!(
        a.warnings
            .iter()
            .any(|w| w.contains("the fixed pilot and the pilot track differ by")),
        "{:?}",
        a.warnings
    );
    for want in [1.0, 1.3] {
        assert!(
            (a.offset_hz - want).abs() <= a.offset_unc_hz,
            "{} ± {} does not cover {want} ({})",
            a.offset_hz,
            a.offset_unc_hz,
            a.offset_method
        );
    }
    assert!((a.offset_hz - 1.0).abs() < 0.05, "{a:?}");
}

/// `x` wrapped into `[−p/2, p/2)`.
fn wrap(x: f64, p: f64) -> f64 {
    (x + p / 2.0).rem_euclid(p) - p / 2.0
}

/// O-34: short selections of pilot-free modems (≈ 70 symbols) give no scattered pilots by
/// chance (the coherence threshold grows with the number of tests and few pilot symbols;
/// a structure of several carriers on a regular grid is required).
#[test]
fn short_pilot_free_fragments_have_no_scattered_pilots() {
    for (name, p0, secs) in [
        ("MIL-39", OfdmParams::mil39(8000.0), 1.7),
        ("test2", OfdmParams::test2(), 1.1),
        ("DRM-like", OfdmParams::drm(12000.0), 2.0),
    ] {
        for seed in 0..4u64 {
            let mut p = p0.clone().with_duration(secs);
            p.offset_hz = 1.3;
            p.seed = 40 + seed;
            let r = run(&prep(&p, 20.0, 50 + seed));
            assert!(
                r.ch.scattered.is_none(),
                "{name} seed {seed}: {:?}",
                r.ch.scattered
            );
        }
    }
}

/// O-11/O-36 with the channels whole bins off the modem's grid (m ≠ 0, a rotation 2π·m·K
/// per symbol): a DRM-like QPSK with continuous pilots, a wandering offset and an echo, moved
/// by 47 Hz (m = 1, K = 1/9). The pilot track leaves the grid rotation out (its mean is
/// the ADP offset) and the tracked values do not lose it twice: QPSK, not π/4-DQPSK.
#[test]
fn pilot_track_and_modulation_off_the_grid() {
    let mut p = OfdmParams::drm(12000.0).with_duration(15.0);
    p.modulation = OfdmModulation::Qpsk;
    p.sync_every = 0;
    p.wander = (0.3, 10.0);
    p.echoes = vec![(1.0e-3, 0.3, 0.2)];
    p.offset_hz = 47.0;
    let r = run(&prep(&p, 20.0, 61));
    let e = wrap(r.adp.offset_hz - 47.0, p.shift());
    assert!(e.abs() < 0.05, "offset {} ({e})", r.adp.offset_hz);
    assert_eq!(
        r.ch.dominant_modulation(),
        Some(ChannelMod::Qpsk),
        "{:?}",
        r.ch.modulation
            .iter()
            .map(|m| (m.bin, m.modulation, m.tracked))
            .collect::<Vec<_>>()
    );
    let t = r.ch.pilot_frequency_track().expect("pilot track");
    assert!(t.rotation_known, "{t:?}");
    assert!(
        (t.mean_hz + r.ch.params.offset_hz - r.adp.offset_hz).abs() < 0.05,
        "track {t:?} vs ADP {}",
        r.adp.offset_hz
    );
}

/// A steady DRM-like record (continuous pilots, no drift): the fixed pilots and the track
/// agree, no disagreement warning.
#[test]
fn steady_pilots_no_disagreement_warning() {
    let mut p = OfdmParams::drm(12000.0).with_duration(12.0);
    p.offset_hz = 1.3;
    let r = run(&prep(&p, 20.0, 81));
    assert!(
        !r.adp.warnings.iter().any(|w| w.contains("differ by")),
        "{:?}",
        r.adp.warnings
    );
    assert!((r.adp.offset_hz - 1.3).abs() < 0.02, "{}", r.adp.offset_hz);
}

/// O-11 with scattered pilots only and the channels whole bins off the grid (K = 1/4, m = −2,
/// −1, +1: a rotation of π, ∓π/2 per symbol, beyond what the increments over a cycle of 3
/// symbols resolve): the offset stays right and its uncertainty covers the error.
#[test]
fn scattered_only_offset_off_the_grid() {
    for (off, seed) in [(76.0, 71u64), (38.5, 72), (-20.0, 73)] {
        let mut p = burst(9600.0, 20.0, off, seed);
        p.pilots.clear();
        let r = run(&prep(&p, 15.0, seed + 10));
        let e = wrap(r.adp.offset_hz - off, p.shift());
        assert!(
            e.abs() < 0.05 && e.abs() <= r.adp.offset_unc_hz.max(0.01),
            "offset {off}: {} ± {} ({}), err {e}",
            r.adp.offset_hz,
            r.adp.offset_unc_hz,
            r.adp.offset_method
        );
        // The data's M-th power estimate stands with its own uncertainty (an aliasing
        // scattered-pilot track does not widen it).
        assert!(
            r.adp.offset_unc_hz < 0.02,
            "offset {off}: ± {} ({})",
            r.adp.offset_unc_hz,
            r.adp.offset_method
        );
        assert!(
            !r.adp.warnings.iter().any(|w| w.contains("differ by")),
            "{:?}",
            r.adp.warnings
        );
    }
}

/// O-34/O-36: scattered pilots alone, a wandering offset, π/4-DQPSK data, the channels on
/// the grid (m = 0) or one bin off (m = 1, the grid rotation recovered from the pilots and
/// the data): still π/4-DQPSK (the rotation of the 4th power by π every symbol is not taken
/// for a grid rotation); the same signal with QPSK data one bin off stays QPSK.
#[test]
fn scattered_only_pi4dqpsk_with_wander() {
    for (off, modulation, want, seed) in [
        (1.0, OfdmModulation::Pi4Dqpsk, ChannelMod::Pi4Dqpsk, 76u64),
        (38.5, OfdmModulation::Pi4Dqpsk, ChannelMod::Pi4Dqpsk, 77),
        (38.5, OfdmModulation::Qpsk, ChannelMod::Qpsk, 78),
    ] {
        let mut p = burst(9600.0, 20.0, off, seed);
        p.pilots.clear();
        p.modulation = modulation;
        p.wander = (0.3, 10.0);
        let r = run(&prep(&p, 20.0, seed + 400));
        assert_eq!(
            r.ch.dominant_modulation(),
            Some(want),
            "offset {off}, {modulation:?}: {:?}",
            r.ch.modulation
                .iter()
                .take(4)
                .map(|m| (m.bin, m.modulation, m.tracked))
                .collect::<Vec<_>>()
        );
    }
}
