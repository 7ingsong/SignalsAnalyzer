//! Tester's O-33 / O-36 / O-42 goldens of Sync to pilot and Auto with the alias guard
//! (REQUIREMENTS O-33: SyncSource, alias bound around ADP's offset or a typed reference,
//! restart from the reference beyond the bound; O-42 blind Auto / Sync without pilots) on the
//! HF-modem-like OFDM of sa-gen at a true offset of +0.8 Hz (73 QPSK channels, bins 9…81,
//! Br 30 Bd, Shift 37.5 Hz, K = 1/4) in four pilot layouts (fixed pilot + scattered pilots,
//! fixed pilot only, two fixed pilots, no pilots).
//!
//! Fast suite: a reduced set of starting shifts / SNRs; the full grid (−30…+30 Hz in 1.25 Hz
//! steps × layouts × 10 / 20 / 30 dB) is in `slow_o33t_grid.rs` (shared code in
//! `o33t_common`).

mod o33t_common;

use o33t_common::*;
use sa_analysis::ofdm::channels::{SyncSource, alias_bound, pilot_sync_threshold};
use sa_analysis::ofdm::{ChannelParams, analyze_channels};
use sa_core::Selection;
use sa_dsp::no_progress;

/// Run the guarded Auto from every start of `starts`; assert the final shift within `tol` of
/// the truth, the channel set and pilots unchanged, and the restart exactly when the start
/// lies beyond the bound. Returns the largest error.
fn auto_from(rec: &Rec, layout: Layout, starts: &[f64], rf: Ref, tol: f64, what: &str) -> f64 {
    let mut worst = 0.0f64;
    for &o in starts {
        let r = guarded_auto(rec, o, rf);
        assert_eq!(
            r.restarted,
            rf.beyond(o),
            "{what}: start {o:+.2}: restart iff beyond the bound"
        );
        let Fix::Applied(f) = r.fix else {
            panic!("{what}: start {o:+.2}: {:?}", r.fix);
        };
        let e = (f - TRUE_OFFSET).abs();
        worst = worst.max(e);
        assert!(
            e < tol,
            "{what}: start {o:+.2}: Auto gave {f:+.4} (truth {TRUE_OFFSET:+.2}, tol {tol})"
        );
        assert_layout(&r.a, layout, &format!("{what}: start {o:+.2}"));
    }
    eprintln!(
        "{what}: worst |Auto − truth| = {worst:.4} Hz over {} starts",
        starts.len()
    );
    worst
}

/// HF layout at 20 dB, ADP's reference: Auto from the reduced grid (incl. the exact aliases
/// ±7.5 / ±15 / ±30 Hz and the video's 15.43 / 22.89 Hz) always ends at the truth.
#[test]
fn auto_reduced_grid_hf() {
    let rec = Rec::new(&Spec::new(Layout::Hf, 20.0));
    let rf = rec.adp_ref();
    eprintln!(
        "ADP {:+.4} ± {:.4}, bound {:.3}",
        rf.hz, rec.adp.offset_unc_hz, rf.bound
    );
    assert!((rf.hz - TRUE_OFFSET).abs() < rf.bound, "ADP {:+.4}", rf.hz);
    auto_from(
        &rec,
        Layout::Hf,
        &reduced_grid(),
        rf,
        auto_tol(Layout::Hf, 20.0),
        "hf 20 dB",
    );
}

/// The other layouts (fixed pilot only, two fixed pilots, no pilots: blind) at 20 dB.
#[test]
fn auto_other_layouts() {
    // Not 0.5…1.875 Hz off ADP's on the blind layout: see `blind_auto_within_the_bound`.
    let starts: Vec<f64> = [
        -30.0,
        -7.5,
        -0.25,
        0.0,
        15.0,
        16.23 - TRUE_OFFSET,
        23.69 - TRUE_OFFSET,
    ]
    .iter()
    .map(|d| TRUE_OFFSET + d)
    .collect();
    for layout in [Layout::FixedOnly, Layout::TwoPilots, Layout::Blind] {
        let rec = Rec::new(&Spec::new(layout, 20.0));
        let rf = rec.adp_ref();
        let a = rec.at_adp();
        assert_layout(&a, layout, &format!("{layout:?} at ADP"));
        assert_eq!(auto_is_blind(&a), layout == Layout::Blind);
        auto_from(
            &rec,
            layout,
            &starts,
            rf,
            auto_tol(layout, 20.0),
            &format!("{layout:?} 20 dB"),
        );
    }
}

/// 10 and 30 dB on the HF and blind layouts from the model-B alias and the video's 16.23 Hz.
#[test]
fn auto_at_10_and_30_db() {
    let starts = [TRUE_OFFSET - 7.5, 16.23, TRUE_OFFSET];
    for layout in [Layout::Hf, Layout::Blind] {
        for snr in [10.0, 30.0] {
            let rec = Rec::new(&Spec::new(layout, snr));
            let rf = rec.adp_ref();
            auto_from(
                &rec,
                layout,
                &starts,
                rf,
                auto_tol(layout, snr),
                &format!("{layout:?} {snr} dB"),
            );
        }
    }
}

/// Auto pressed again after it landed: the shift moves by less than 0.01 Hz (no drift, no
/// alias hopping).
#[test]
fn auto_twice_is_stable() {
    for layout in [Layout::Hf, Layout::TwoPilots, Layout::Blind] {
        let rec = Rec::new(&Spec::new(layout, 20.0));
        let rf = rec.adp_ref();
        let r1 = guarded_auto(&rec, TRUE_OFFSET - 7.5, rf);
        let Fix::Applied(f1) = r1.fix else {
            panic!("{layout:?}: {:?}", r1.fix)
        };
        let r2 = guarded_auto_from(&rec, r1.a, rf);
        assert!(!r2.restarted);
        let Fix::Applied(f2) = r2.fix else {
            panic!("{layout:?}: second {:?}", r2.fix)
        };
        eprintln!("{layout:?}: Auto {f1:+.4} then {f2:+.4}");
        assert!((f2 - f1).abs() < 0.01, "{layout:?}: {f1:+.4} then {f2:+.4}");
    }
}

/// Sync on every stored bin of the HF layout at ADP's shift: every data channel (plain or a
/// scattered pilot carrier) syncs to the fixed pilot in bin 81, the pilot to itself, all to
/// the truth with the channel set unchanged after the re-analysis; a bin outside the channels
/// (noise) changes nothing.
#[test]
fn sync_on_every_bin_hf() {
    sync_every_bin(Layout::Hf, 20.0, 0.05);
}

/// Two fixed pilots (bins 9 and 81): a data channel syncs to the nearer one (the lower on a
/// tie), every result at the truth.
#[test]
fn sync_on_every_bin_two_pilots() {
    sync_every_bin(Layout::TwoPilots, 20.0, 0.05);
}

/// No pilots: a data channel syncs blind from its M-th power (O-42), at the truth.
#[test]
fn sync_on_every_bin_blind() {
    sync_every_bin(Layout::Blind, 20.0, 0.15);
}

fn sync_every_bin(layout: Layout, snr: f64, tol: f64) {
    let rec = Rec::new(&Spec::new(layout, snr));
    let rf = rec.adp_ref();
    let a = rec.at_adp();
    assert_layout(&a, layout, "at ADP");
    let pilots = layout.pilot_bins();
    let lo = a.bin_lo;
    let hi = a.bin_lo + a.nbins as i64 - 1;
    let mut checked: Vec<f64> = Vec::new();
    let mut worst = 0.0f64;
    let mut applied = 0;
    for b in lo..=hi {
        let (src, fix) = guarded_sync(&a, b, Some(rf));
        let in_channels = (FIRST_BIN..=LAST_BIN).contains(&b);
        let want = if pilots.contains(&b) {
            SyncSource::Pilot(b)
        } else if !in_channels {
            SyncSource::Tone(b)
        } else if pilots.is_empty() {
            SyncSource::Blind
        } else {
            let p = *pilots.iter().min_by_key(|p| ((*p - b).abs(), **p)).unwrap();
            SyncSource::NearestPilot { pilot: p }
        };
        assert_eq!(src, want, "{layout:?}: bin {b}");
        match fix {
            Fix::Applied(f) => {
                assert!(in_channels, "{layout:?}: noise bin {b} synced to {f:+.4}");
                applied += 1;
                let e = (f - TRUE_OFFSET).abs();
                worst = worst.max(e);
                assert!(e < tol, "{layout:?}: Sync on bin {b} gave {f:+.4}");
                // The re-analysis keeps the layout (once per distinct result).
                if !checked.iter().any(|c| (c - f).abs() < 1e-3) {
                    checked.push(f);
                    let s = match src {
                        SyncSource::Blind => a.blind_sync_channel(b).unwrap().sync,
                        SyncSource::NearestPilot { pilot } => {
                            a.sync_to_pilot_near(pilot, Some(rf.hz)).unwrap()
                        }
                        _ => a.sync_to_pilot_near(b, Some(rf.hz)).unwrap(),
                    };
                    let a2 = rec.apply(&a, s.offset_hz, a.params.ls, s.rotation);
                    assert_layout(&a2, layout, &format!("after Sync on bin {b}"));
                }
            }
            Fix::Refused(f) => panic!("{layout:?}: Sync on bin {b} refused ({f:+.4})"),
            Fix::Nothing => assert!(
                !in_channels,
                "{layout:?}: Sync on channel bin {b} gave nothing"
            ),
        }
    }
    eprintln!(
        "{layout:?} {snr} dB: {applied} bins synced, worst |Sync − truth| = {worst:.4} Hz, \
         stored {lo}…{hi}"
    );
    assert_eq!(applied, (LAST_BIN - FIRST_BIN + 1) as usize);
}

/// Sync from the shifts of the video (−9.19, −6.70, +16.23 Hz) and the model-B alias (7.5 Hz
/// below): a data bin (plain 40, scattered carrier 33) goes to the pilot and to the truth,
/// within the bound of ADP's.
#[test]
fn sync_on_data_bins_from_alias_shifts() {
    let rec = Rec::new(&Spec::new(Layout::Hf, 20.0));
    let rf = rec.adp_ref();
    for o in [-9.19, -6.70, 16.23, TRUE_OFFSET - 7.5] {
        let a = rec.at(o);
        for b in [40, 33] {
            let (src, fix) = guarded_sync(&a, b, Some(rf));
            assert_eq!(
                src,
                SyncSource::NearestPilot { pilot: 81 },
                "from {o}: bin {b}"
            );
            let Fix::Applied(f) = fix else {
                panic!("from {o:+.2}: bin {b}: {fix:?}")
            };
            assert!(
                (f - TRUE_OFFSET).abs() < 0.15,
                "from {o:+.2}: bin {b}: {f:+.4}"
            );
        }
    }
}

/// Sync twice on the pilot: the second residual is ≈ 0 (< 0.005 Hz).
#[test]
fn sync_twice_leaves_no_residual() {
    for layout in [Layout::Hf, Layout::FixedOnly, Layout::TwoPilots] {
        let rec = Rec::new(&Spec::new(layout, 20.0));
        let rf = rec.adp_ref();
        let a = rec.at(TRUE_OFFSET + 1.0);
        let s = a.sync_to_pilot_near(81, Some(rf.hz)).unwrap();
        let b = rec.apply(&a, s.offset_hz, a.params.ls, s.rotation);
        let s2 = b.sync_to_pilot_near(81, Some(rf.hz)).unwrap();
        eprintln!(
            "{layout:?}: sync {:+.4}, second residual {:+.5}",
            s.offset_hz, s2.residual_hz
        );
        assert!(
            s2.residual_hz.abs() < 0.005,
            "{layout:?}: {}",
            s2.residual_hz
        );
    }
}

/// ADP deliberately biased by +7.5 Hz (the model-B branch): with ADP's reference the guard
/// cannot help (Auto locks 7.5 Hz off: what the typed reference is for); a typed correct
/// shift as the reference brings Auto back to the truth from every start, restarting at the
/// typed shift (with ADP's LS) when beyond its bound, and Sync on a data bin as well.
#[test]
fn biased_adp_with_a_typed_reference() {
    let mut rec = Rec::new(&Spec::new(Layout::Hf, 20.0));
    rec.adp.offset_hz += 7.5;
    let adp = rec.adp_ref();
    let r = guarded_auto(&rec, TRUE_OFFSET + 7.5, adp);
    match r.fix {
        Fix::Applied(f) => assert!(
            (f - TRUE_OFFSET).abs() > 5.0,
            "biased ADP: Auto at {f:+.4} — the guard would need the truth"
        ),
        f => eprintln!("biased ADP: {f:?}"),
    }
    // A typed shift 0.3 Hz off the truth (the user's estimate).
    let typed = Ref::typed(TRUE_OFFSET + 0.3);
    assert!((typed.bound - 1.875).abs() < 1e-12);
    let starts: Vec<f64> = [-30.0, -15.0, -7.5, 0.0, 1.0, 7.5, 16.23, 30.0]
        .iter()
        .map(|d| TRUE_OFFSET + d)
        .collect();
    auto_from(&rec, Layout::Hf, &starts, typed, 0.08, "typed reference");
    let a = rec.at(TRUE_OFFSET + 7.5);
    let (_, fix) = guarded_sync(&a, 40, Some(typed));
    let Fix::Applied(f) = fix else {
        panic!("{fix:?}")
    };
    assert!((f - TRUE_OFFSET).abs() < 0.15, "{f:+.4}");
}

/// A reference half a symbol rate off the truth: the pilot's aliases lie 15 Hz from it, so
/// Sync / Auto are refused (the shift stays).
#[test]
fn refused_when_every_alias_is_beyond_the_bound() {
    let rec = Rec::new(&Spec::new(Layout::Hf, 20.0));
    let rf = Ref::typed(TRUE_OFFSET + 15.0);
    let a = rec.at(TRUE_OFFSET);
    let (_, fix) = guarded_sync(&a, 81, Some(rf));
    assert!(matches!(fix, Fix::Refused(_)), "{fix:?}");
    let (_, fix) = guarded_sync(&a, 40, Some(rf));
    assert!(matches!(fix, Fix::Refused(_)), "{fix:?}");
}

/// No reference (no ADP result): Sync on the pilot takes the smallest residual — from a shift
/// within ±Br/2 of the truth that is the truth; from the model-B alias Auto stays there.
#[test]
fn no_reference_takes_the_smallest_residual() {
    let rec = Rec::new(&Spec::new(Layout::Hf, 20.0));
    let a = rec.at(TRUE_OFFSET + 4.0);
    let (_, fix) = guarded_sync(&a, 40, None);
    let Fix::Applied(f) = fix else {
        panic!("{fix:?}")
    };
    assert!((f - TRUE_OFFSET).abs() < 0.1, "{f:+.4}");
    let a = rec.at(TRUE_OFFSET - 7.5);
    let s = a.auto_correct_near(None).unwrap();
    assert!(
        (s.offset_hz - (TRUE_OFFSET - 7.5)).abs() < 0.1,
        "{:+.4}",
        s.offset_hz
    );
}

/// The DC carrier (a weak coherent centre carrier of a wide span, MIL-39-like) is pilot-like:
/// Sync on it syncs to itself, at the truth.
#[test]
fn dc_carrier_syncs_to_itself() {
    let mut p = sa_gen::OfdmParams::mil39(8000.0).with_duration(6.0);
    p.sample_rate = p.fd;
    p.pilots = vec![19];
    p.pilot_boost = 0.25;
    p.offset_hz = 0.6;
    let x = sa_gen::add_awgn(&sa_gen::ofdm(&p), 30.0, 3);
    let s = sa_core::Signal::new(x, p.fd, "mil39");
    let pr = sa_analysis::ofdm::prepare(&s, &Selection::default(), &no_progress).unwrap();
    let mut cp = ChannelParams::new(p.lu, p.lg, p.ls() as f64, p.lg as f64);
    cp.band = pr.band;
    cp.offset_hz = 0.6 + 0.3;
    let a = analyze_channels(&pr.z, pr.sr, pr.real, &cp, &no_progress).unwrap();
    let mid = p.first_bin + 19;
    assert_eq!(a.dc_carrier, Some(mid), "{:?}", a.pilots);
    assert_eq!(a.sync_source(mid), SyncSource::Pilot(mid));
    assert!(a.is_pilot_like(mid));
    let rf = Ref {
        hz: 0.6 + 0.3,
        bound: alias_bound(0.0, a.shift),
        typed: true,
    };
    let (_, fix) = guarded_sync(&a, mid, Some(rf));
    let Fix::Applied(f) = fix else {
        panic!("{fix:?}")
    };
    assert!((f - 0.6).abs() < 0.05, "{f:+.4}");
}

/// Off-grid tones (a weak coherent tone `d` Hz from bin 82's centre, outside the channels)
/// at several offsets within ±spacing/2, incl. near ±Br/2 = ±15 Hz: Sync on bin 82 takes the
/// tone's own offset (not guarded), and the side is clear at this level.
#[test]
fn off_grid_tones_across_the_bin() {
    let rf_spec = Spec::new(Layout::Hf, 25.0);
    let mut worst = 0.0f64;
    // Not +14.8 / +15.2 Hz: see `tone_beside_the_pilot_near_half_br`.
    for d in [
        -17.5, -15.2, -14.8, -12.0, -5.0, 0.5, 5.0, 12.0, 14.5, 15.5, 17.5,
    ] {
        let f = 82.0 * SPACING + TRUE_OFFSET + d;
        let pr = rf_spec.prepared(Some((f, 0.0015)));
        let mut cp = ChannelParams::new(256, 64, 320.0, 64.0);
        cp.band = pr.band;
        cp.offset_hz = TRUE_OFFSET + 0.15;
        let a = analyze_channels(&pr.z, pr.sr, pr.real, &cp, &no_progress).unwrap();
        assert!(
            a.channel_bins.binary_search(&82).is_err(),
            "{d}: {:?}",
            a.channel_bins
        );
        let rf = Ref::typed(TRUE_OFFSET + 0.15);
        let (src, fix) = guarded_sync(&a, 82, Some(rf));
        assert_eq!(src, SyncSource::Tone(82), "{d}");
        let Fix::Applied(got) = fix else {
            panic!("tone {d:+}: {fix:?}")
        };
        let s = a.sync_to_tone(82).unwrap();
        let e = (got - (TRUE_OFFSET + d)).abs();
        eprintln!(
            "tone {d:+5.1} Hz: sync {got:+.4} (err {e:.4}) warning {:?}",
            s.warning
        );
        worst = worst.max(e);
        assert!(e < 0.05, "tone {d:+} Hz: sync {got:+.4} ({:?})", s.warning);
        assert_eq!(s.warning, None, "tone {d:+}: the side is clear");
        assert!(s.residual_hz.abs() <= SPACING / 2.0);
    }
    eprintln!("off-grid tones: worst {worst:.4} Hz");
}

/// A weak tone in the uncertain zone: the plain residual (within ±Br/2) with a note naming
/// the other alias (one Br away); never a residual beyond ±spacing/2.
#[test]
fn weak_tone_in_the_uncertain_zone() {
    let spec = Spec::new(Layout::Hf, 25.0);
    let mut uncertain = 0;
    for d in [-12.0, 11.0, 13.0] {
        let f = 82.0 * SPACING + TRUE_OFFSET + d;
        let pr = spec.prepared(Some((f, 0.0006)));
        let mut cp = ChannelParams::new(256, 64, 320.0, 64.0);
        cp.band = pr.band;
        cp.offset_hz = TRUE_OFFSET;
        let a = analyze_channels(&pr.z, pr.sr, pr.real, &cp, &no_progress).unwrap();
        let Some(s) = a.sync_to_tone(82) else {
            eprintln!("tone {d:+}: not coherent at this level");
            continue;
        };
        eprintln!("weak tone {d:+}: {:+.4} {:?}", s.residual_hz, s.warning);
        assert!(s.residual_hz.abs() <= SPACING / 2.0);
        match &s.warning {
            Some(w) => {
                uncertain += 1;
                assert!(s.residual_hz.abs() <= BR / 2.0 + 1e-9, "{}", s.residual_hz);
                let other = if s.residual_hz > 0.0 {
                    s.residual_hz - BR
                } else {
                    s.residual_hz + BR
                };
                assert!(w.contains("uncertain"), "{w}");
                assert!(
                    w.contains(&format!("{other:+.2}")),
                    "{w} (other {other:+.2})"
                );
                // Either alias is the tone's.
                assert!(
                    (s.offset_hz - (TRUE_OFFSET + d)).abs() < 0.1
                        || (s.offset_hz - (TRUE_OFFSET + d) - (other - s.residual_hz)).abs() < 0.1,
                    "{d}: {:+.4}",
                    s.offset_hz
                );
            }
            None => assert!(
                (s.offset_hz - (TRUE_OFFSET + d)).abs() < 0.1,
                "{d}: {:+.4}",
                s.offset_hz
            ),
        }
    }
    eprintln!("uncertain side: {uncertain} of 3");
    assert!(uncertain >= 1, "no tone in the uncertain zone");
}

/// Very short selections (3, 8, 20 symbols): no panic; with fewer than 4 values nothing is
/// synced; Auto / Sync on the pilot never move the shift beyond the bound of the reference.
#[test]
fn very_short_selections() {
    let spec = Spec::new(Layout::Hf, 25.0);
    for nsym in [3usize, 8, 20] {
        let len = 320 * nsym + 64;
        let sel = Selection::default().with_time(9600, 9600 + len);
        let pr = spec.prepared_sel(None, &sel);
        let mut cp = ChannelParams::new(256, 64, 320.0, 64.0);
        cp.band = pr.band;
        cp.offset_hz = TRUE_OFFSET + 0.15;
        let Ok(a) = analyze_channels(&pr.z, pr.sr, pr.real, &cp, &no_progress) else {
            eprintln!("{nsym} symbols: no analysis");
            continue;
        };
        let rf = Ref::typed(TRUE_OFFSET + 0.15);
        eprintln!(
            "{nsym} symbols: nsym {}, {} channels, pilots {:?}, threshold {:.2}",
            a.nsym,
            a.channel_bins.len(),
            a.pilots.iter().map(|p| p.bin).collect::<Vec<_>>(),
            pilot_sync_threshold(a.nsym)
        );
        for b in a.bin_lo..a.bin_lo + a.nbins as i64 {
            let (_, fix) = guarded_sync(&a, b, Some(rf));
            if let Fix::Applied(f) = fix
                && !matches!(a.sync_source(b), SyncSource::Tone(_))
            {
                assert!(!rf.beyond(f), "{nsym} symbols: bin {b}: {f:+.4}");
            }
            if a.nsym < 4 {
                assert_eq!(fix, Fix::Nothing, "{nsym} symbols: bin {b}");
            }
        }
        let s = if auto_is_blind(&a) {
            a.blind_correct().map(|b| b.sync)
        } else {
            a.auto_correct_near(Some(rf.hz))
        };
        eprintln!("{nsym} symbols: auto {:?}", s.map(|s| s.offset_hz));
    }
}

/// Sync on bins outside the stored bins (DC, negative, far above, the i64 extremes): no
/// panic, no change, no coherence.
#[test]
fn sync_outside_the_stored_bins() {
    let rec = Rec::new(&Spec::new(Layout::Hf, 20.0));
    let a = rec.at_adp();
    let rf = rec.adp_ref();
    let hi = a.bin_lo + a.nbins as i64 - 1;
    for b in [0, -1, -40, a.bin_lo - 1, hi + 1, 500, i64::MAX, i64::MIN] {
        let (src, fix) = guarded_sync(&a, b, Some(rf));
        assert_eq!(src, SyncSource::Tone(b), "bin {b}");
        assert_eq!(fix, Fix::Nothing, "bin {b}");
        assert_eq!(a.bin_coherence(b), None, "bin {b}");
        assert!(a.sync_to_pilot_near(b, Some(rf.hz)).is_none());
        assert!(a.blind_sync_channel(b).is_none());
    }
}

/// Blind layout: Auto (blind) from a shift within the alias bound of ADP's (±1.875 Hz) but
/// beyond the blind pull-in (about ±Br/(18·M) = ±0.42 Hz for QPSK) neither restarts from ADP's
/// shift (only beyond the bound) nor corrects: it refuses ("run Find CT / ADP or correct the
/// offset coarsely first") although ADP's offset is known — from 2 Hz off it works (restart).
#[test]
#[ignore = "bug: Auto (blind) from 0.5…1.875 Hz off ADP's (inside the alias bound) is refused; no restart from ADP's shift"]
fn blind_auto_within_the_bound() {
    let rec = Rec::new(&Spec::new(Layout::Blind, 20.0));
    let rf = rec.adp_ref();
    let mut bad = Vec::new();
    for d in [-1.75, -1.25, -0.75, 0.75, 1.25, 1.75] {
        let o = rf.hz + d;
        let r = guarded_auto(&rec, o, rf);
        let ok = matches!(r.fix, Fix::Applied(f) if (f - TRUE_OFFSET).abs() < 0.1);
        eprintln!(
            "blind from ADP {d:+}: {:?} restarted {}",
            r.fix, r.restarted
        );
        if !ok {
            bad.push((d, r.fix));
        }
    }
    // Control: beyond the bound the restart makes it work.
    let r = guarded_auto(&rec, rf.hz + 2.5, rf);
    assert!(matches!(r.fix, Fix::Applied(f) if (f - TRUE_OFFSET).abs() < 0.1));
    assert!(bad.is_empty(), "Auto (blind) failed from {bad:?}");
}

/// The rule of an off-grid tone's side: the right alias, or a note that the side is uncertain
/// naming the other — never a confident wrong side 30 Hz off.
fn tone_side_ok(bin: i64, d: f64) -> Result<(), String> {
    let spec = Spec::new(Layout::Hf, 25.0);
    let f = bin as f64 * SPACING + TRUE_OFFSET + d;
    let pr = spec.prepared(Some((f, 0.0015)));
    let mut cp = ChannelParams::new(256, 64, 320.0, 64.0);
    cp.band = pr.band;
    cp.offset_hz = TRUE_OFFSET + 0.15;
    let a = analyze_channels(&pr.z, pr.sr, pr.real, &cp, &no_progress).unwrap();
    assert_eq!(a.sync_source(bin), SyncSource::Tone(bin));
    let s = a.sync_to_tone(bin).expect("coherent tone");
    let e = s.offset_hz - (TRUE_OFFSET + d);
    eprintln!(
        "bin {bin} tone {d:+}: residual {:+.3} (err {e:+.3}) {:?}",
        s.residual_hz, s.warning
    );
    if e.abs() < 0.05 || s.warning.is_some() {
        Ok(())
    } else {
        Err(format!(
            "bin {bin}, tone {d:+} Hz: synced {:+.4} Hz ({e:+.2} Hz off) without a note",
            s.offset_hz
        ))
    }
}

/// A tone in bin 82 beside the fixed pilot (bin 81) within ±0.3 Hz of +Br/2: its rotation
/// per symbol then equals the pilot's (the pilot's K·b turn differs by a quarter turn, the
/// tone's residual by half a turn), the pilot's leakage swamps bin 81's measure and the lower
/// alias is taken confidently: +14.8 Hz reads −15.2 Hz, +15.2 Hz reads −14.8 Hz, no note
/// (any amplitude 0.0015…0.003, seeds 5 and 6).
#[test]
#[ignore = "bug: tone beside the fixed pilot near +Br/2 synced to the wrong alias (30 Hz off) without the uncertain note"]
fn tone_beside_the_pilot_near_half_br() {
    let bad: Vec<String> = [14.8, 15.2]
        .iter()
        .filter_map(|&d| tone_side_ok(82, d).err())
        .collect();
    assert!(bad.is_empty(), "{bad:#?}");
}

/// A tone in the last stored bin (83: its upper neighbour is not stored) more than Br/2 from
/// the centre: the side cannot be told, so REQUIREMENTS O-33 wants the plain residual with
/// the note naming the other alias; the plain residual comes without a note (+17 Hz reads
/// −13 Hz silently: the case the requirement names).
#[test]
#[ignore = "bug: tone in the edge stored bin beyond ±Br/2 synced to the wrong alias without the uncertain note"]
fn tone_in_the_edge_bin_beyond_half_br() {
    let bad: Vec<String> = [-18.0, -16.0, 15.2, 17.0]
        .iter()
        .filter_map(|&d| tone_side_ok(83, d).err())
        .collect();
    assert!(bad.is_empty(), "{bad:#?}");
}

/// The rule holds for the tones the side test can decide (bin 8 below the channels and bin
/// 83 within ±Br/2, bin 82 away from the pilot's rate).
#[test]
fn tone_side_rule_where_it_holds() {
    for (bin, d) in [
        (8, -18.0),
        (8, -15.2),
        (8, 15.2),
        (8, 18.0),
        (83, -14.8),
        (83, 10.0),
        (83, 14.8),
        (82, -16.0),
        (82, 16.0),
    ] {
        tone_side_ok(bin, d).unwrap();
    }
}
