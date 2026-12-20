//! O-43 (GitHub #34, ANgazu's HF modem record and segments, LU 256 / LG 64, 73 channels):
//! `sa ofdm channels --equalised --json` finds the scattered pilots' lattice — odd tones,
//! every 6 bins in a symbol, shifting by 2 bins per symbol, cycle 3 symbols, at the data
//! level — and equalises with their channel estimate. On the record the data symbols of the
//! pilot carriers are partly coherent (≥ 0.5), so the per-carrier test finds nothing and the
//! pooled lattice search does; the top tone (a pilot in every symbol) is a fixed pilot.
//!
//! The recordings are not in the repository: set `SA_TEST_HFDVL` to the record's path and/or
//! `SA_TEST_HFDVL_SEGS` to the segments' paths (separated like `PATH`) and run with
//! `--ignored`.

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

/// The lattice of `v` (a `channels --json` result): checks the pattern and returns the
/// carriers.
fn check_lattice(tag: &str, v: &serde_json::Value) -> Vec<(i64, i64)> {
    let s = &v["scattered"];
    assert_eq!(s["cycle"], 3, "{tag}: {s}");
    let l = &s["lattice"];
    assert_eq!(l["carrier_step"], 2, "{tag}: {s}");
    assert_eq!(l["spacing"], 6, "{tag}: {s}");
    assert_eq!(l["shift"].as_i64().unwrap().abs(), 2, "{tag}: {s}");
    assert!(s["boost_db"].as_f64().unwrap().abs() < 1.0, "{tag}: {s}");
    let carriers: Vec<(i64, i64)> = s["carriers"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| (c[0].as_i64().unwrap(), c[1].as_i64().unwrap()))
        .collect();
    assert!(carriers.len() >= 34, "{tag}: {} carriers", carriers.len());
    assert!(
        v["pilot_channel"]["half"].is_u64(),
        "{tag}: {}",
        v["pilot_channel"]
    );
    assert!(
        v["evm"]["equalised_db"].as_f64().unwrap() < -3.0,
        "{tag}: {}",
        v["evm"]
    );
    carriers
}

#[test]
#[ignore = "needs the HFDVL recording: SA_TEST_HFDVL=<path>"]
fn hfdvl_record_scattered_lattice() {
    let Ok(path) = std::env::var("SA_TEST_HFDVL") else {
        eprintln!("SA_TEST_HFDVL not set: skipped");
        return;
    };
    let v: serde_json::Value = serde_json::from_str(&sa(&[
        "ofdm",
        "channels",
        &path,
        "--t",
        "14.5:24.0",
        "--lu",
        "256",
        "--lg",
        "64",
        "--equalised",
        "--json",
    ]))
    .unwrap();
    let carriers = check_lattice("record", &v);
    assert_eq!(v["scattered"]["pooled"], true, "{}", v["scattered"]);
    // The record sits half a bin off: the odd tones on the even bins 8…78, the top tone on
    // bin 80 a fixed pilot.
    assert!(
        carriers.iter().all(|c| c.0 % 2 == 0 && c.0 < 80),
        "{carriers:?}"
    );
    let fixed: Vec<i64> = v["pilots"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p["bin"].as_i64().unwrap())
        .collect();
    assert_eq!(fixed, vec![80]);
    // The text names the pattern.
    let t = sa(&[
        "ofdm",
        "channels",
        &path,
        "--t",
        "14.5:24.0",
        "--lu",
        "256",
        "--lg",
        "64",
        "--equalised",
    ]);
    assert!(
        t.contains("Scattered pilot pattern: every 6 bins, shift +2 bins per symbol, cycle 3"),
        "{t}"
    );
    assert!(t.contains("scattered pilots' channel estimate"), "{t}");
}

#[test]
#[ignore = "needs the HFDVL segments: SA_TEST_HFDVL_SEGS=<paths>"]
fn hfdvl_segments_scattered_lattice() {
    let Some(paths) = std::env::var_os("SA_TEST_HFDVL_SEGS") else {
        eprintln!("SA_TEST_HFDVL_SEGS not set: skipped");
        return;
    };
    for p in std::env::split_paths(&paths) {
        let path = p.to_str().unwrap();
        let v: serde_json::Value = serde_json::from_str(&sa(&[
            "ofdm",
            "channels",
            path,
            "--lu",
            "256",
            "--lg",
            "64",
            "--equalised",
            "--json",
        ]))
        .unwrap();
        let carriers = check_lattice(path, &v);
        let parity = carriers[0].0.rem_euclid(2);
        assert!(
            carriers.iter().all(|c| c.0.rem_euclid(2) == parity),
            "{path}: {carriers:?}"
        );
    }
}
