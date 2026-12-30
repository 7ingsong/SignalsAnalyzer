//! O-30/O-31 (ANgazu's HFDVL segments, LU 256 / LG 64, 73 channels): the channel count of
//! `sa ofdm adp` and `sa ofdm channels` on the whole record. One record has a weaker band
//! without the OFDM's CP structure right above the block (13 bins, 3…15 dB under the channels,
//! fading over the record); it extended the block to 84 channels (bins 9…94), where SA ends it
//! at the pilot on bin 81.
//!
//! O-10/O-11: Br and the offset of `sa ofdm adp` on the whole segments against references
//! measured from the raw records (the fixed pilot on bin 81 over the whole record, the end
//! section's tone comb, ADP over the data symbols only).
//!
//! The recordings are not in the repository: set `SA_TEST_HFDVL_SEGS` to their paths
//! (separated like `PATH`; for the second test the four segments in the issue's order) and
//! run with `--ignored`.

use std::process::Command;

fn sa(args: &[&str]) -> String {
    let o = Command::new(env!("CARGO_BIN_EXE_sa"))
        .args(args)
        .stdin(std::process::Stdio::null())
        .output()
        .expect("failed to run sa");
    assert!(
        o.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    String::from_utf8(o.stdout).unwrap()
}

#[test]
#[ignore = "needs the HFDVL segments: SA_TEST_HFDVL_SEGS=<paths>"]
fn hfdvl_segments_have_73_channels() {
    let Some(paths) = std::env::var_os("SA_TEST_HFDVL_SEGS") else {
        eprintln!("SA_TEST_HFDVL_SEGS not set: skipped");
        return;
    };
    let paths: Vec<_> = std::env::split_paths(&paths).collect();
    assert!(!paths.is_empty());
    for p in &paths {
        let path = p.to_str().unwrap();
        let common = [path, "--lu", "256", "--lg", "64", "--json"];
        let adp: serde_json::Value =
            serde_json::from_str(&sa(&[&["ofdm", "adp"][..], &common].concat())).unwrap();
        let ch: serde_json::Value =
            serde_json::from_str(&sa(&[&["ofdm", "channels"][..], &common].concat())).unwrap();
        let adp_span = (
            adp["channels"].as_i64().unwrap(),
            adp["first_bin"].as_i64().unwrap(),
            adp["last_bin"].as_i64().unwrap(),
        );
        let bins: Vec<i64> = ch["channel_bins"]
            .as_array()
            .expect("channel_bins")
            .iter()
            .map(|b| b.as_i64().unwrap())
            .collect();
        let ch_span = (bins.len() as i64, bins[0], *bins.last().unwrap());
        for (what, (n, first, last)) in [("adp", adp_span), ("channels", ch_span)] {
            // 73 contiguous channels (bins 9…81, or 8…80 when the record sits half a bin off).
            assert_eq!(
                (n, last - first),
                (73, 72),
                "{path} {what}: {n} channels, bins {first}…{last}"
            );
            assert!((8..=9).contains(&first), "{path} {what}: first bin {first}");
        }
    }
}

/// References per segment (the issue's order), measured outside `sa` from the raw records:
/// `(offset ref, its σ, bin of the ref, data-only fragment, Br ref and its σ)`. The offset ref
/// is the frequency of the given bin minus bin × 37.5 Hz: the fixed pilot on bin 81 (its
/// per-symbol rotation over the whole record, resolved with the CP value; σ from 30-symbol
/// blocks), for the third segment (no fixed pilot) the end section's tone comb at its centre
/// bin 44. The Br ref is the end section's tone spacing / 1.25 where its halves agree (the
/// fourth segment only; the others' end sections are not locked to the data symbols' clock:
/// 15σ off on the first).
type Ref = (f64, f64, i64, &'static str, Option<(f64, f64)>);
const REFS: [Ref; 4] = [
    (0.632, 0.12, 81, "0:17.8", None),
    (17.584, 0.05, 44, "1.4:6.5", None),
    (1.087, 0.05, 81, "0:19.8", Some((29.99982, 7e-5))),
    (1.096, 0.10, 81, "0:18.9", None),
];

fn adp(path: &str, t: Option<&str>) -> serde_json::Value {
    let mut args = vec!["ofdm", "adp", path, "--lu", "256", "--lg", "64", "--json"];
    if let Some(t) = t {
        args.extend(["--t", t]);
    }
    serde_json::from_str(&sa(&args)).unwrap()
}

#[test]
#[ignore = "needs the HFDVL segments: SA_TEST_HFDVL_SEGS=<paths>"]
fn hfdvl_segments_br_and_offset_within_their_uncertainty() {
    let Some(paths) = std::env::var_os("SA_TEST_HFDVL_SEGS") else {
        eprintln!("SA_TEST_HFDVL_SEGS not set: skipped");
        return;
    };
    let paths: Vec<_> = std::env::split_paths(&paths).collect();
    assert_eq!(paths.len(), 4, "the four segments in the issue's order");
    for (p, &(off_ref, off_sigma, bin, data, br_ref)) in paths.iter().zip(&REFS) {
        let path = p.to_str().unwrap();
        let v = adp(path, None);
        let f = |k: &str| v[k].as_f64().unwrap_or_else(|| panic!("{k}"));
        let (br, br_unc, off, off_unc, shift) = (
            f("br"),
            f("br_uncertainty"),
            f("offset_hz"),
            f("offset_unc_hz"),
            f("shift"),
        );
        // The offset at the reference's bin on the 37.5 Hz grid.
        let at = off + bin as f64 * (shift - 37.5);
        eprintln!(
            "{path}: Br {br:.6} ± {br_unc:.2e}, offset at bin {bin} {at:+.4} ± {off_unc:.4} \
             (ref {off_ref:+.4} ± {off_sigma})"
        );
        assert!(
            (at - off_ref).abs() <= off_unc + 2.0 * off_sigma,
            "{path}: offset {at} ± {off_unc} vs {off_ref} ± {off_sigma}"
        );
        // ADP over the data symbols only agrees within 2 combined σ.
        let d = adp(path, Some(data));
        let (br_d, unc_d) = (
            d["br"].as_f64().unwrap(),
            d["br_uncertainty"].as_f64().unwrap(),
        );
        assert!(
            (br - br_d).abs() <= 2.0 * br_unc.hypot(unc_d),
            "{path}: Br {br} ± {br_unc} vs the data symbols' {br_d} ± {unc_d}"
        );
        if let Some((r, s)) = br_ref {
            assert!(
                (br - r).abs() <= 2.0 * br_unc.hypot(s),
                "{path}: Br {br} ± {br_unc} vs {r} ± {s}"
            );
        }
    }
}
