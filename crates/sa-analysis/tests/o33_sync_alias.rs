//! O-33 / O-36: Sync to pilot and Auto on an HF-modem-like OFDM (sa-gen `hf_modem_like`: 73
//! QPSK channels on bins 9…81, a fixed pilot on bin 81, scattered pilots on the odd bins with
//! cycle 3, Br 30 Bd, K = 1/4) with a true offset of +0.8 Hz: a data channel syncs to the
//! nearest pilot, an incoherent bin changes nothing, and with ADP's offset as the reference the
//! pilots' rotation (known only modulo Br, the two pilot models 7.5 Hz apart) comes back to the
//! true offset from any alias.

use sa_analysis::ofdm::channels::{SyncSource, alias_bound, pilot_sync_threshold};
use sa_analysis::ofdm::{
    self, ChannelAnalysis, ChannelParams, OfdmAdpParams, Prepared, analyze_channels, ofdm_adp,
};
use sa_core::{Selection, Signal};
use sa_dsp::no_progress;
use sa_gen::{OfdmParams, add_awgn};

const TRUE_OFFSET: f64 = 0.8;

/// The HF-modem-like signal without a preamble, 16 s, offset +0.8 Hz, 25 dB SNR.
fn prepared() -> Prepared {
    let mut p = OfdmParams::hf_modem_like(9600.0).with_duration(16.0);
    p.burst = None;
    p.offset_hz = TRUE_OFFSET;
    p.amp = 0.2;
    p.seed = 5;
    let x = add_awgn(&sa_gen::ofdm(&p), 25.0, 17);
    let s = Signal::new(x, 9600.0, "hf");
    ofdm::prepare(&s, &Selection::default(), &no_progress).unwrap()
}

/// The channels at the generator's grid (LU 256, LG 64, LS 320, timing 64) and virtual shift
/// `offset`.
fn at(pr: &Prepared, offset: f64) -> ChannelAnalysis {
    let mut cp = ChannelParams::new(256, 64, 320.0, 64.0);
    cp.band = pr.band;
    cp.offset_hz = offset;
    analyze_channels(&pr.z, pr.sr, pr.real, &cp, &no_progress).unwrap()
}

/// ADP-like reference: 0.15 Hz off the truth (as the record's 0.945 against 0.796).
const REFERENCE: f64 = TRUE_OFFSET + 0.15;

#[test]
fn alias_bound_is_five_percent_or_three_sigma() {
    assert!((alias_bound(0.0, 37.5) - 1.875).abs() < 1e-12);
    assert!((alias_bound(f64::NAN, 37.5) - 1.875).abs() < 1e-12);
    assert!((alias_bound(1.0, 37.5) - 3.0).abs() < 1e-12);
    // 479 symbols: about 0.19; never below 0.1.
    let t = pilot_sync_threshold(479);
    assert!((0.17..0.21).contains(&t), "{t}");
    assert!((pilot_sync_threshold(1_000_000) - 0.1).abs() < 1e-12);
}

/// Sync on a data channel (a plain data bin or a scattered pilot carrier, coherent every third
/// symbol: its peak lies Br/3 = 10 Hz off) goes to the fixed pilot; the result is the
/// pilot's, and a second Sync leaves a residual of about 0.
#[test]
fn sync_on_a_data_bin_uses_the_pilot() {
    let pr = prepared();
    let a = at(&pr, REFERENCE);
    assert_eq!(a.channel_bins.len(), 73, "{:?}", a.channel_bins);
    assert_eq!(a.pilots.iter().map(|p| p.bin).collect::<Vec<_>>(), [81]);
    assert_eq!(a.sync_source(81), SyncSource::Pilot(81));
    for b in [33, 35, 40, 50] {
        assert_eq!(
            a.sync_source(b),
            SyncSource::NearestPilot { pilot: 81 },
            "bin {b}"
        );
    }
    // A plain data bin is not coherent as a pilot: no correction from it.
    assert!(a.sync_to_pilot_near(40, Some(REFERENCE)).is_none());
    assert!(a.bin_coherence(40).unwrap() < pilot_sync_threshold(a.nsym));
    // The scattered carrier is coherent at Br/3: the reason a data bin must not sync itself.
    let s = a
        .sync_to_pilot(33)
        .expect("bin 33 is coherent every third symbol");
    assert!(
        (s.offset_hz - TRUE_OFFSET).abs() > 1.0,
        "bin 33 would sync to {}",
        s.offset_hz
    );
    let s = a.sync_to_pilot_near(81, Some(REFERENCE)).unwrap();
    assert!(
        (s.offset_hz - TRUE_OFFSET).abs() < 0.05,
        "pilot sync {}",
        s.offset_hz
    );
    let b = at(&pr, s.offset_hz);
    let s2 = b.sync_to_pilot_near(81, Some(REFERENCE)).unwrap();
    assert!(
        s2.residual_hz.abs() < 0.01,
        "second sync {}",
        s2.residual_hz
    );
}

/// From shifts ±2.5, ±5, ±7.5, ±15 Hz and the video's −9.19 / −6.70 / 16.23 Hz off the truth
/// the pilot (still in bin 81) gives the true offset with the reference: the alias nearest it,
/// at once within the bound, and after one more Auto (as pressing it again) within 0.05 Hz
/// — 0.1 Hz at exactly 15 Hz = Br/2 below, where the pilot's rotation sits at ±π and leaks
/// into bin 82 (taken as a second pilot): the two-pilot fit leaves an LS error of about 0.009
/// samples (0.08 Hz on bin 81) that a second Auto with one pilot keeps. Sync to the pilot gives
/// the same.
#[test]
fn auto_from_aliases_returns_to_the_true_offset() {
    let pr = prepared();
    let mut offs: Vec<f64> = [2.5, 5.0, 7.5, 15.0]
        .iter()
        .flat_map(|d| [TRUE_OFFSET + d, TRUE_OFFSET - d])
        .collect();
    offs.extend([-9.19, -6.70, 16.23]);
    for o in offs {
        let a = at(&pr, o);
        // 15 Hz off, the pilot leaks into bin 82 too (detected as a second pilot).
        assert!(a.pilots.iter().any(|p| p.bin == 81), "pilot at {o}");
        let s = a.auto_correct_near(Some(REFERENCE)).expect("auto");
        assert!(
            (s.offset_hz - REFERENCE).abs() <= alias_bound(0.0, a.shift),
            "auto from {o:+.2}: {:+.4} ({:?})",
            s.offset_hz,
            s.warning
        );
        let mut q = a.params;
        q.offset_hz = s.offset_hz;
        q.ls = s.ls;
        let b = analyze_channels(&pr.z, pr.sr, pr.real, &q, &no_progress).unwrap();
        let s2 = b.auto_correct_near(Some(REFERENCE)).expect("auto again");
        let tol = if (o - TRUE_OFFSET).abs() > 14.9 {
            0.1
        } else {
            0.05
        };
        assert!(
            (s2.offset_hz - TRUE_OFFSET).abs() < tol,
            "auto from {o:+.2}: {:+.4} then {:+.4}",
            s.offset_hz,
            s2.offset_hz
        );
        let y = a.sync_to_pilot_near(81, Some(REFERENCE)).expect("sync");
        assert!(
            (y.offset_hz - TRUE_OFFSET).abs() < 0.15,
            "sync from {o:+.2}: {:+.4}",
            y.offset_hz
        );
    }
}

/// Without a reference the smallest residual wins: from 7.5 Hz below the truth the model-B
/// branch is a stable lock (the false lock of the video); the reference resolves it.
#[test]
fn model_b_alias_is_resolved_by_the_reference() {
    let pr = prepared();
    let o = TRUE_OFFSET - 7.5;
    let a = at(&pr, o);
    let plain = a.auto_correct().unwrap();
    let near = a.auto_correct_near(Some(REFERENCE)).unwrap();
    eprintln!(
        "from {o:+.2}: plain {:+.4}, near {:+.4}",
        plain.offset_hz, near.offset_hz
    );
    assert!((near.offset_hz - TRUE_OFFSET).abs() < 0.05);
    // The plain correction stays on the model-B branch, which the guard refuses.
    assert!(
        (plain.offset_hz - o).abs() < 0.05,
        "plain {:+.4}",
        plain.offset_hz
    );
    assert!((plain.offset_hz - REFERENCE).abs() > alias_bound(0.0, a.shift));
}

/// ADP's own offset as the reference: Sync / Auto at ADP's shift land within the bound.
#[test]
fn adp_reference_on_the_generated_signal() {
    let pr = prepared();
    let r = ofdm_adp(
        &pr.z,
        pr.sr,
        pr.real,
        &OfdmAdpParams::new(256, 64),
        &no_progress,
    )
    .unwrap();
    let bound = alias_bound(r.offset_unc_hz, 37.5);
    assert!(
        (r.offset_hz - TRUE_OFFSET).abs() < bound,
        "ADP {} ± {}",
        r.offset_hz,
        r.offset_unc_hz
    );
    let mut cp = ChannelParams::from_adp(&r, pr.band);
    cp.offset_hz = r.offset_hz - 7.5;
    let a = analyze_channels(&pr.z, pr.sr, pr.real, &cp, &no_progress).unwrap();
    let s = a.auto_correct_near(Some(r.offset_hz)).unwrap();
    assert!(
        (s.offset_hz - TRUE_OFFSET).abs() < 0.05,
        "{:+.4}",
        s.offset_hz
    );
}

/// A weak coherent tone beside the channels (bin 82 of the channel grid, 5 Hz beyond it: a
/// neighbour transmission) is a bin of its own for Sync to pilot: it syncs to its own
/// rotation, which lies 5 Hz from the reference (beyond the bound: not an alias of the pilot,
/// the caller applies it with a note).
#[test]
fn off_grid_tone_syncs_to_itself() {
    let (a, s) = tone_sync(5.0);
    assert!((s.offset_hz - REFERENCE).abs() > alias_bound(0.0, a.shift));
}

/// A tone up to ±spacing/2 (18.75 Hz) from its bin's centre, beyond ±Br/2 = 15 Hz: the alias
/// on the side of the stronger neighbour, not the one 30 Hz away (+17 Hz read −13 Hz).
#[test]
fn off_grid_tone_beyond_half_br() {
    for d in [17.0, -16.0, 13.0, -13.0] {
        tone_sync(d);
    }
}

/// The HF signal with a weak tone `d` Hz from bin 82 (true offset included), analysed at the
/// reference; Sync to the tone in bin 82 must give the tone's offset within 0.05 Hz.
fn tone_sync(d: f64) -> (ChannelAnalysis, sa_analysis::ofdm::channels::PilotSync) {
    let (a, s) = tone_sync_amp(d, 0.0015).expect("coherent tone");
    assert!(
        (s.offset_hz - (TRUE_OFFSET + d)).abs() < 0.05,
        "tone {d:+} Hz: sync {:+.4}",
        s.offset_hz
    );
    assert_eq!(s.warning, None, "tone {d:+} Hz: the side is clear");
    (a, s)
}

/// As [`tone_sync`] with tone amplitude `amp`: the analysis and the Sync (`None`: the tone is
/// not coherent enough for a Sync).
fn tone_sync_amp(
    d: f64,
    amp: f64,
) -> Option<(ChannelAnalysis, sa_analysis::ofdm::channels::PilotSync)> {
    let mut p = OfdmParams::hf_modem_like(9600.0).with_duration(16.0);
    p.burst = None;
    p.offset_hz = TRUE_OFFSET;
    p.amp = 0.2;
    p.seed = 5;
    let mut x = sa_gen::ofdm(&p);
    let f = 82.0 * 37.5 + TRUE_OFFSET + d;
    if let sa_core::Samples::Real(v) = &mut x {
        let v = std::sync::Arc::make_mut(v);
        for (n, y) in v.iter_mut().enumerate() {
            *y += (amp * (std::f64::consts::TAU * f * n as f64 / 9600.0).cos()) as f32;
        }
    } else {
        panic!("real output expected");
    }
    let x = add_awgn(&x, 25.0, 17);
    let pr = ofdm::prepare(
        &Signal::new(x, 9600.0, "hf"),
        &Selection::default(),
        &no_progress,
    )
    .unwrap();
    let a = at(&pr, REFERENCE);
    eprintln!(
        "stored {}…{}, channels {:?}…{:?}",
        a.bin_lo,
        a.bin_lo + a.nbins as i64 - 1,
        a.channel_bins.first(),
        a.channel_bins.last()
    );
    // Weak (about 27 dB below a channel, near the noise of a bin): not a channel, not a pilot — a tone of its own.
    assert!(
        a.channel_bins.binary_search(&82).is_err(),
        "{:?}",
        a.channel_bins
    );
    assert!(!a.is_pilot_like(82));
    assert_eq!(a.sync_source(82), SyncSource::Tone(82));
    let s = a.sync_to_tone(82)?;
    Some((a, s))
}

/// A weak tone at +12 Hz in bin 82 (the aliases +12 and −18 Hz both lie within
/// ±spacing/2; bin 81 is the pilot, so only bin 83 can tell the side): the right alias, or the
/// plain residual (the one within ±Br/2) with a note naming the other — never a confident
/// wrong side. Amplitudes below the coherence threshold are skipped; at least one runs.
#[test]
fn weak_tone_beside_the_pilot_never_takes_a_wrong_side() {
    let mut ran = 0;
    for amp in [0.0006, 0.0004, 0.0003] {
        let Some((_, s)) = tone_sync_amp(12.0, amp) else {
            eprintln!("amp {amp}: not coherent");
            continue;
        };
        ran += 1;
        eprintln!("amp {amp}: {:+.4} {:?}", s.offset_hz, s.warning);
        assert!(
            (s.offset_hz - (TRUE_OFFSET + 12.0)).abs() < 0.1,
            "amp {amp}: {:+.4}",
            s.offset_hz
        );
        if let Some(w) = s.warning {
            assert!(w.contains("uncertain") && w.contains("may be -18."), "{w}");
        }
    }
    assert!(ran >= 1, "no amplitude was coherent");
}
