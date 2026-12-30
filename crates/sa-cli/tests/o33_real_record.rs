//! O-33 / O-36 checks on a user's off-air record that is not part of the repository: every
//! test is `#[ignore]` and passes vacuously unless `SA_TEST_HFDVL` names the file — an HF OFDM
//! modem record at 9600 Hz (LU 256 / LG 64, Br 30 Bd, 73 QPSK channels on bins 9…81, a fixed
//! pilot on bin 81, scattered pilots every 6 bins with cycle 3).
//!
//! Run: `SA_TEST_HFDVL=… cargo test -j 4 -p sa-cli --test o33_real_record -- --ignored`

use std::process::Command;

/// `sa ofdm channels --json` on the first section with `extra`; `None` (skip) without the file.
fn channels(t: &str, f: &str, extra: &[&str]) -> Option<serde_json::Value> {
    let Ok(path) = std::env::var("SA_TEST_HFDVL") else {
        eprintln!("SA_TEST_HFDVL not set - skipped");
        return None;
    };
    let mut args = vec![
        "ofdm", "channels", &path, "--t", t, "--f", f, "--lu", "256", "--lg", "64", "--json",
    ];
    args.extend_from_slice(extra);
    let out = Command::new(env!("CARGO_BIN_EXE_sa"))
        .args(&args)
        .output()
        .expect("failed to run sa");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    Some(serde_json::from_slice(&out.stdout).expect("JSON"))
}

const T1: &str = "143.197:159.197";
const F1: &str = "183.48:3178.30";

fn layout(v: &serde_json::Value) -> (usize, Vec<i64>) {
    (
        v["channel_bins"].as_array().unwrap().len(),
        v["pilots"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p["bin"].as_i64().unwrap())
            .collect(),
    )
}

/// Sync on the data bins of the tester's video (33, 35, 40, 50: they sent the shift to −9.19,
/// −11.70, +14.98 and −4.21 Hz) syncs to the pilot in bin 81: the shift lands where Auto does,
/// with 73 channels and the pilot.
#[test]
#[ignore = "needs SA_TEST_HFDVL"]
fn sync_on_data_bins_matches_auto() {
    let Some(auto) = channels(T1, F1, &["--auto"]) else {
        return;
    };
    let want = auto["params"]["offset_hz"].as_f64().unwrap();
    eprintln!("auto: {want:+.4} Hz");
    for b in ["33", "35", "40", "50"] {
        let v = channels(T1, F1, &["--offset=0.9452", "--sync", b]).unwrap();
        let s = &v["sync"];
        eprintln!("sync {b}: {s}");
        assert_eq!(s["synced_bin"], 81, "{s}");
        assert_eq!(s["applied"], true, "{s}");
        let got = v["params"]["offset_hz"].as_f64().unwrap();
        assert!((got - want).abs() < 0.02, "bin {b}: {got} vs {want}");
        assert_eq!(layout(&v), (73, vec![81]));
    }
}

/// Auto from the video's shifts (−9.19, −6.70: the model-B lock, +16.23, +23.69 Hz: the pilot
/// lost, 74 channels) comes back to the same offset, 73 channels and the pilot.
#[test]
#[ignore = "needs SA_TEST_HFDVL"]
fn auto_from_the_video_shifts_returns() {
    let Some(auto) = channels(T1, F1, &["--auto"]) else {
        return;
    };
    let want = auto["params"]["offset_hz"].as_f64().unwrap();
    for o in ["-9.19", "-6.70", "16.23", "23.69"] {
        let a = format!("--offset={o}");
        let v = channels(T1, F1, &[&a, "--auto"]).unwrap();
        let got = v["params"]["offset_hz"].as_f64().unwrap();
        eprintln!("auto from {o}: {got:+.4} Hz, {:?}", layout(&v));
        assert!((got - want).abs() < 0.02, "from {o}: {got} vs {want}");
        assert_eq!(layout(&v), (73, vec![81]));
    }
}

/// The second section (with the sweep preamble): Sync on bin 40 from +14.98 Hz comes back to
/// the pilot's offset, not +16.23 Hz.
#[test]
#[ignore = "needs SA_TEST_HFDVL"]
fn second_section_sync_from_an_alias() {
    let (t, f) = ("367:380", "171:3225");
    let Some(auto) = channels(t, f, &["--auto"]) else {
        return;
    };
    let want = auto["params"]["offset_hz"].as_f64().unwrap();
    let v = channels(t, f, &["--offset=14.98", "--sync", "40"]).unwrap();
    let got = v["params"]["offset_hz"].as_f64().unwrap();
    eprintln!("second section: auto {want:+.4}, sync 40 from +14.98: {got:+.4}");
    assert!((got - want).abs() < 0.05, "{got} vs {want}");
}
