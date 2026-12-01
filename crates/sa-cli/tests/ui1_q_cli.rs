//! UI-1: `sa harmonics --q-carrier / --q-line / --q-out` — the Harmonics window's (q) signal
//! and its Measurement of Freq from the command line.

use std::path::PathBuf;
use std::process::{Command, Output};

fn sa(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_sa"))
        .args(args)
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

fn dir() -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-ui1-q-cli-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn q_carrier_line_and_out() {
    let d = dir();
    let p = |n: &str| d.join(n).to_str().unwrap().to_string();
    let (src, out) = (p("q.wav"), p("qq.wav"));
    ok(&[
        "gen", "qpsk", "--pulse", "rrc", "--freq", "1800", "--baud", "1200", "--dur", "5", "--amp",
        "0.3", "--snr", "25", "--format", "f32", "-o", &src,
    ]);
    // Carrier guess 10 Hz low: the X^4 line is at 4·10 = 40 Hz of (q).
    let t = ok(&[
        "harmonics",
        &src,
        "--n",
        "4",
        "--f",
        "1000:2600",
        "--q-carrier",
        "1790",
        "--q-line",
        "10:70",
        "--q-out",
        &out,
        "--json",
    ]);
    let v: serde_json::Value = serde_json::from_str(&t).unwrap();
    assert_eq!(v["n"], 4);
    assert_eq!(v["carrier"], 1790.0);
    let fq = v["line"]["freq_q"].as_f64().unwrap();
    let fc = v["line"]["carrier"].as_f64().unwrap();
    assert!((fq - 40.0).abs() < 0.1, "{fq}");
    assert!((fc - 1800.0).abs() < 0.02, "{fc}");
    // The (q) signal was written: a stereo (I/Q) float WAV.
    let wav = sa_io::WavFile::open(&out).unwrap();
    assert_eq!(wav.format().channels, 2);
    // Text output.
    let t = ok(&[
        "harmonics",
        &src,
        "--n",
        "4",
        "--f",
        "1000:2600",
        "--q-carrier",
        "1790",
        "--q-line",
        "10:70",
    ]);
    assert!(t.contains("relative to 1790 Hz"), "{t}");
    assert!(t.contains("→ carrier 1800.0"), "{t}");
    // A bad carrier is an error.
    let o = sa(&["harmonics", &src, "--q-carrier", "nan"]);
    assert!(!o.status.success());
    let _ = std::fs::remove_dir_all(&d);
}
