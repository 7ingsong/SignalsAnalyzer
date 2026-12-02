//! fix6: CLI parity of PhasePlane `Auto` ×N then `Start` with Corr-ON — `sa demod psk --isd …`
//! runs single corrector steps and demodulates the corrected signal (Carrier / BR reported in
//! the document's units).

use std::process::Command;

fn run(args: &[&str]) -> (String, String) {
    let o = Command::new(env!("CARGO_BIN_EXE_sa"))
        .args(args)
        .output()
        .expect("failed to run sa");
    assert!(
        o.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    (
        String::from_utf8(o.stdout).unwrap(),
        String::from_utf8(o.stderr).unwrap(),
    )
}

fn mer(out: &str) -> f64 {
    let v: serde_json::Value = serde_json::from_str(out).unwrap();
    v["stats"]["mer_db"].as_f64().unwrap()
}

#[test]
fn demod_with_isd_uses_the_corrected_signal() {
    let d = std::env::temp_dir().join(format!("sa-fix6-cli-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    let q = d.join("mp.wav").to_str().unwrap().to_string();
    run(&[
        "gen",
        "qpsk",
        "--pulse",
        "rrc",
        "--freq",
        "1800",
        "--baud",
        "1200",
        "--dur",
        "10",
        "--amp",
        "0.3",
        "--snr",
        "25",
        "--multipath",
        "--format",
        "f32",
        "-o",
        &q,
    ]);
    let base = [
        "demod", "psk", &q, "--fc", "1800", "--br", "1200", "--n-ary", "4", "--json",
    ];
    let (plain, _) = run(&base);
    let mut a = base.to_vec();
    a.extend(["--isd", "mode=am", "--isd", "steps=3", "--isd", "blocks=10"]);
    let (corr, err) = run(&a);
    assert!(err.contains("ISD step 3 (AM)"), "{err}");
    assert!(err.contains("Corr-ON"), "{err}");
    let (m0, m1) = (mer(&plain), mer(&corr));
    assert!(m1 > m0 + 6.0, "MER {m0} → {m1}");
    let v: serde_json::Value = serde_json::from_str(&corr).unwrap();
    let fc = v["tracked"]["carrier_hz"].as_f64().unwrap();
    assert!((fc - 1800.0).abs() < 1.0, "carrier {fc}");
    // Bad keys are refused with the list of keys.
    let o = Command::new(env!("CARGO_BIN_EXE_sa"))
        .args([&base[..], &["--isd", "foo=1"]].concat())
        .output()
        .unwrap();
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("unknown --isd key"));
    let _ = std::fs::remove_dir_all(&d);
}
