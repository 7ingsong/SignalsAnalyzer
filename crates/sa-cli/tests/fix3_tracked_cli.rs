//! CLI parity of the PhasePlane's tracked Carrier / BR (SA: the fields follow the carrier PLL
//! and the clock loop while the demodulator runs): `sa demod psk` reports the entered and the
//! final tracked values, in text and in JSON. The tracked BR is the app's field after the run
//! (`stats.tracked_br`, the clock's running mean after its pull-in, P-13); the "final … Br"
//! line keeps the whole run's mean strobe rate (`stats.final_br`).

use std::process::Command;

fn ok(args: &[&str]) -> String {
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
fn demod_reports_tracked_carrier_and_br() {
    let d = std::env::temp_dir().join(format!("sa-fix3-cli-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    let q = d.join("q.wav").to_str().unwrap().to_string();
    ok(&[
        "gen", "qpsk", "--pulse", "rrc", "--freq", "1800", "--baud", "1200", "--dur", "10",
        "--amp", "0.3", "--snr", "20", "--format", "f32", "-o", &q,
    ]);
    // Entered: carrier 37.3 Hz low, BR 0.3 % high.
    let args = [
        "demod", "psk", &q, "--fc", "1762.7", "--br", "1203.6", "--n-ary", "4", "--pll", "fast",
    ];
    let t = ok(&args);
    assert!(
        t.contains("tracked: Carrier 1762.70 -> 1800.")
            || t.contains("tracked: Carrier 1762.70 -> 1799."),
        "{t}"
    );
    assert!(
        t.contains("BR 1203.60 -> 1200.") || t.contains("BR 1203.60 -> 1199."),
        "{t}"
    );
    let mut j = args.to_vec();
    j.push("--json");
    let v: serde_json::Value = serde_json::from_str(&ok(&j)).unwrap();
    let tr = &v["tracked"];
    assert_eq!(tr["entered_carrier_hz"].as_f64(), Some(1762.7));
    assert_eq!(tr["entered_br"].as_f64(), Some(1203.6));
    let fc = tr["carrier_hz"].as_f64().unwrap();
    let br = tr["br"].as_f64().unwrap();
    assert!((fc - 1800.0).abs() < 0.3, "{tr}");
    assert!((br - 1200.0).abs() < 0.05, "{tr}");
    assert!((tr["carrier_delta_hz"].as_f64().unwrap() - (fc - 1762.7)).abs() < 1e-9);
    assert!((tr["br_delta_ppm"].as_f64().unwrap() - (br / 1203.6 - 1.0) * 1e6).abs() < 1e-6);
    // The same values as the stats: the tracked BR, not the whole run's mean (which includes
    // the pull-in from 0.3 % off and so differs).
    assert_eq!(v["stats"]["final_carrier_hz"].as_f64(), Some(fc));
    assert_eq!(v["stats"]["tracked_br"].as_f64(), Some(br));
    let mean = v["stats"]["final_br"].as_f64().unwrap();
    assert_ne!(mean, br, "{}", v["stats"]);
    assert!((mean - 1200.0).abs() < 0.5, "{}", v["stats"]);
    // Text: the tracked line shows the tracked BR, the final line the run's mean.
    assert!(t.contains(&format!("-> {br:.2} Bd")), "{t}");
    assert!(t.contains(&format!("Br {mean:.6} Bd")), "{t}");
    let _ = std::fs::remove_dir_all(&d);
}
