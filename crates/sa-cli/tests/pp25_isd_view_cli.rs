//! GitHub #25 (P-36…P-39): `sa isd-view` — the live upper graph of PhasePlane from the CLI:
//! AM gives BR from the clock line, X^N gives the carrier F / N.

use std::process::Command;

fn run(args: &[&str]) -> String {
    let o = Command::new(env!("CARGO_BIN_EXE_sa"))
        .args(args)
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
fn isd_view_gives_br_and_carrier() {
    let d = std::env::temp_dir().join(format!("sa-pp25-cli-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    let f = d.join("bpsk.wav").to_str().unwrap().to_string();
    run(&[
        "gen", "bpsk", "--pulse", "rrc", "--freq", "1830", "--baud", "1200", "--dur", "6", "--amp",
        "0.3", "--snr", "25", "--format", "f32", "-o", &f,
    ]);
    let json = |args: &[&str]| -> serde_json::Value {
        let mut a = vec!["isd-view", f.as_str(), "--json"];
        a.extend_from_slice(args);
        serde_json::from_str(&run(&a)).unwrap()
    };
    // AM: a click near the clock line gives BR within one bin.
    let v = json(&["--mode", "am", "--click", "1210", "--tol", "30"]);
    let df = v["df"].as_f64().unwrap();
    let br = v["br"].as_f64().unwrap();
    assert!((br - 1200.0).abs() <= df, "BR {br} (df {df})");
    // X^2 from a carrier 40 Hz off: the strongest line gives the carrier within df / 2.
    let v = json(&[
        "--mode",
        "xn",
        "--n",
        "2",
        "--carrier",
        "1790",
        "--start",
        "2",
    ]);
    let df = v["df"].as_f64().unwrap();
    let c = v["carrier"].as_f64().unwrap();
    assert!((c - 1830.0).abs() <= df / 2.0, "carrier {c} (df {df})");
    assert_eq!(v["window_s"][0].as_f64().unwrap(), 2.0);
    // Text output.
    let t = run(&[
        "isd-view",
        &f,
        "--mode",
        "xn",
        "--n",
        "2",
        "--carrier",
        "1830",
    ]);
    assert!(
        t.contains("X^2, centre 3660.000 Hz") && t.contains("Carrier 18"),
        "{t}"
    );
    let _ = std::fs::remove_dir_all(&d);
}
