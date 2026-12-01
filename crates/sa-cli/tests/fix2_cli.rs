//! fix2: CLI parity of the FSK input check (an I/Q file is not demodulated as its I
//! component) and of the double half-wave detector (`sa op double_half_wave`).

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn sa(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_sa"))
        .args(args)
        .stdin(std::process::Stdio::null())
        .output()
        .expect("failed to run sa")
}

fn ok(args: &[&str]) -> String {
    let o = sa(args);
    assert!(
        o.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    String::from_utf8(o.stdout).unwrap()
}

fn fails(args: &[&str]) -> String {
    let o = sa(args);
    let err = String::from_utf8_lossy(&o.stderr).into_owned();
    assert!(!o.status.success(), "{args:?} unexpectedly succeeded");
    assert!(!err.contains("panicked"), "{args:?} panicked:\n{err}");
    err
}

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-fix2-cli-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn p(d: &Path, n: &str) -> String {
    d.join(n).to_str().unwrap().to_string()
}

#[test]
fn fsk_demod_refuses_iq_and_double_half_wave_op() {
    let d = dir("a");
    let (iq, real, pd, du) = (
        p(&d, "iq.wav"),
        p(&d, "r.wav"),
        p(&d, "pd.wav"),
        p(&d, "du.wav"),
    );
    ok(&[
        "gen",
        "fsk",
        "--sr",
        "8000",
        "--freq",
        "300",
        "--baud",
        "100",
        "--shift",
        "400",
        "--dur",
        "4",
        "--complex",
        "--format",
        "f32",
        "-o",
        &iq,
    ]);
    let err = fails(&[
        "demod", "fsk2", &iq, "--iq", "--br", "100", "--lo", "100", "--hi", "500",
    ]);
    assert!(
        err.contains("not a phase-detector output") && err.contains("Phase detector"),
        "{err}"
    );
    let err = fails(&["count-freqs", &iq, "--iq", "--lo", "100", "--hi", "500"]);
    assert!(err.contains("not a phase-detector output"), "{err}");
    // The double half-wave detector: real detector output only.
    let err = fails(&["op", "double_half_wave", &iq, "--iq", "-o", &du]);
    assert!(err.contains("real signal"), "{err}");
    ok(&[
        "gen", "fsk", "--sr", "8000", "--freq", "1500", "--baud", "100", "--shift", "400", "--dur",
        "4", "--snr", "25", "--format", "f32", "-o", &real,
    ]);
    ok(&["op", "phase-detector", &real, "--f", "1100:1900", "-o", &pd]);
    let text = ok(&["op", "dhw", &pd, "-o", &du]);
    assert!(text.contains("double_half_wave"), "{text}");
    let m = ok(&["measure", "freq", &du, "--f", "80:120", "--json"]);
    let v: serde_json::Value = serde_json::from_str(&m).unwrap();
    let f = v["line"]["freq"]
        .as_f64()
        .or(v["freq"].as_f64())
        .expect("freq");
    assert!((f - 100.0).abs() < 0.1, "clock line at 100 Hz: {m}");
    std::fs::remove_dir_all(&d).unwrap();
}
