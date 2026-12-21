//! Tester's O-33 / O-36 sweep on a user's off-air record that is not part of the repository
//! (HF OFDM modem at 9600 Hz: LU 256 / LG 64, Br 30 Bd, 73 QPSK channels on bins 9…81, a
//! fixed pilot on bin 81, scattered pilots): `#[ignore]`, and vacuous unless `SA_TEST_HFDVL`
//! names the file. Auto from every start of a −30…+30 Hz grid (2.5 Hz steps) around Auto's
//! own result comes back to it with 73 channels and the pilot; Sync on every channel bin
//! lands there too.
//!
//! Run: `SA_TEST_HFDVL=… cargo test -j 4 -p sa-cli --test o33t_real_record -- --ignored`

use std::process::Command;

const T1: &str = "143.197:159.197";
const F1: &str = "183.48:3178.30";

fn channels(path: &str, extra: &[&str]) -> serde_json::Value {
    let mut args = vec![
        "ofdm", "channels", path, "--t", T1, "--f", F1, "--lu", "256", "--lg", "64", "--json",
    ];
    args.extend_from_slice(extra);
    let out = Command::new(env!("CARGO_BIN_EXE_sa"))
        .args(&args)
        .output()
        .expect("failed to run sa");
    assert!(
        out.status.success(),
        "{extra:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).expect("JSON")
}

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

fn offset(v: &serde_json::Value) -> f64 {
    v["params"]["offset_hz"].as_f64().unwrap()
}

#[test]
#[ignore = "needs SA_TEST_HFDVL"]
fn auto_grid_and_sync_every_bin() {
    let Ok(path) = std::env::var("SA_TEST_HFDVL") else {
        eprintln!("SA_TEST_HFDVL not set - skipped");
        return;
    };
    let auto = channels(&path, &["--auto"]);
    let want = offset(&auto);
    assert_eq!(layout(&auto), (73, vec![81]));
    eprintln!("auto from ADP's: {want:+.4} Hz");
    let mut fails = Vec::new();
    let mut worst = 0.0f64;
    for i in -12..=12 {
        let o = want + 2.5 * i as f64;
        let a = format!("--offset={o:.4}");
        let v = channels(&path, &[&a, "--auto"]);
        let got = offset(&v);
        worst = worst.max((got - want).abs());
        if (got - want).abs() >= 0.03 || layout(&v) != (73, vec![81]) {
            fails.push(format!("auto from {o:+.2}: {got:+.4} {:?}", layout(&v)));
        }
    }
    eprintln!("auto grid: worst {worst:.4} Hz");
    let mut worst = 0.0f64;
    for b in 9..=81 {
        let bs = b.to_string();
        let v = channels(&path, &["--sync", &bs]);
        let s = &v["sync"];
        let got = offset(&v);
        worst = worst.max((got - want).abs());
        if s["applied"] != true || s["synced_bin"] != 81 || (got - want).abs() >= 0.03 {
            fails.push(format!("sync {b}: {got:+.4} {s}"));
        }
    }
    eprintln!("sync on every channel bin: worst {worst:.4} Hz");
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}
