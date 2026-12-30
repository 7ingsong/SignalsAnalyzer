//! Tester's O-33 / O-36 / O-42 slow sweep (release): Auto with the alias guard from every
//! starting shift of the full grid (truth −30…+30 Hz in 1.25 Hz steps, 49 starts) on the four
//! pilot layouts of `o33t_common` (fixed pilot + scattered, fixed only, two fixed pilots, no
//! pilots) at 10 / 20 / 30 dB, plus the grid with ADP biased by 7.5 Hz and a typed reference,
//! and Sync on every stored bin at 10 / 30 dB. The fast suite runs a reduced set
//! (`o33t_sync_auto.rs`).
//!
//! Blind layout: the starts within the alias bound of ADP's but beyond the blind pull-in
//! (|start − ADP| > 0.45 Hz) are left out — Auto (blind) refuses there without a restart
//! (reported bug, `o33t_sync_auto::blind_auto_within_the_bound`).

mod o33t_common;

use o33t_common::*;
use sa_analysis::ofdm::channels::SyncSource;

#[test]
fn auto_full_grid_all_layouts_and_snrs() {
    let mut fails = Vec::new();
    let mut summary = Vec::new();
    for layout in Layout::ALL {
        for snr in [10.0, 20.0, 30.0] {
            let rec = Rec::new(&Spec::new(layout, snr));
            let rf = rec.adp_ref();
            let tol = auto_tol(layout, snr);
            let mut worst = 0.0f64;
            let mut n = 0;
            for o in full_grid() {
                if layout == Layout::Blind && !rf.beyond(o) && (o - rf.hz).abs() > 0.45 {
                    continue;
                }
                n += 1;
                let r = guarded_auto(&rec, o, rf);
                let what = format!("{layout:?} {snr} dB from {o:+.2}");
                if r.restarted != rf.beyond(o) {
                    fails.push(format!("{what}: restart {}", r.restarted));
                }
                match r.fix {
                    Fix::Applied(f) => {
                        let e = (f - TRUE_OFFSET).abs();
                        worst = worst.max(e);
                        if e >= tol {
                            fails.push(format!("{what}: {f:+.4}"));
                        }
                        let bins: Vec<i64> = (FIRST_BIN..=LAST_BIN).collect();
                        let pilots: Vec<i64> = r.a.pilots.iter().map(|p| p.bin).collect();
                        if r.a.channel_bins != bins || pilots != layout.pilot_bins() {
                            fails.push(format!(
                                "{what}: layout {} channels, pilots {pilots:?}",
                                r.a.channel_bins.len()
                            ));
                        }
                    }
                    f => fails.push(format!("{what}: {f:?}")),
                }
            }
            summary.push(format!(
                "{layout:?} {snr} dB: ADP {:+.4} (bound {:.3}), {n} starts, worst {worst:.4} Hz",
                rf.hz, rf.bound
            ));
        }
    }
    for s in &summary {
        eprintln!("{s}");
    }
    assert!(
        fails.is_empty(),
        "{} failures:\n{}",
        fails.len(),
        fails.join("\n")
    );
}

/// ADP biased by +7.5 Hz (wrong branch), a typed shift 0.3 Hz off the truth as the reference:
/// Auto from every start of the grid ends at the truth (HF and two-pilot layouts, 20 dB).
#[test]
fn typed_reference_full_grid() {
    let mut fails = Vec::new();
    for layout in [Layout::Hf, Layout::TwoPilots] {
        let mut rec = Rec::new(&Spec::new(layout, 20.0));
        rec.adp.offset_hz += 7.5;
        let rf = Ref::typed(TRUE_OFFSET + 0.3);
        let mut worst = 0.0f64;
        for o in full_grid() {
            let r = guarded_auto(&rec, o, rf);
            match r.fix {
                Fix::Applied(f) if (f - TRUE_OFFSET).abs() < 0.08 => {
                    worst = worst.max((f - TRUE_OFFSET).abs())
                }
                f => fails.push(format!("{layout:?} from {o:+.2}: {f:?}")),
            }
        }
        eprintln!("{layout:?} typed reference: worst {worst:.4} Hz");
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// Sync on every stored bin at 10 and 30 dB, every layout: the channel bins sync (to the
/// nearest pilot, the pilot itself, or blind) at the truth; the noise bins outside change
/// nothing.
#[test]
fn sync_every_bin_all_layouts_10_30_db() {
    let mut fails = Vec::new();
    for layout in Layout::ALL {
        for snr in [10.0, 30.0] {
            let rec = Rec::new(&Spec::new(layout, snr));
            let rf = rec.adp_ref();
            let a = rec.at_adp();
            let tol = if layout == Layout::Blind {
                0.2
            } else if snr < 15.0 {
                0.1
            } else {
                0.05
            };
            let mut worst = 0.0f64;
            for b in a.bin_lo..a.bin_lo + a.nbins as i64 {
                let inside = (FIRST_BIN..=LAST_BIN).contains(&b);
                let (src, fix) = guarded_sync(&a, b, Some(rf));
                let what = format!("{layout:?} {snr} dB bin {b} ({src:?})");
                match (inside, fix) {
                    (true, Fix::Applied(f)) => {
                        worst = worst.max((f - TRUE_OFFSET).abs());
                        if (f - TRUE_OFFSET).abs() >= tol {
                            fails.push(format!("{what}: {f:+.4}"));
                        }
                    }
                    (false, Fix::Nothing) => {}
                    (false, Fix::Applied(f)) if matches!(src, SyncSource::Tone(_)) => {
                        // A noise bin passing the coherence threshold by chance (≈ 10⁻³).
                        eprintln!("{what}: noise synced to {f:+.4}");
                    }
                    (_, f) => fails.push(format!("{what}: {f:?}")),
                }
            }
            eprintln!("{layout:?} {snr} dB: Sync worst {worst:.4} Hz");
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}
