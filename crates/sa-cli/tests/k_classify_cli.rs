//! K-3: `sa classify` — text report (top line, parameters, ranked list, automatic selection),
//! `--json` (full result with the feature vector), explicit markers, I/Q input, exit codes.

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

struct Dir(PathBuf);

impl Dir {
    fn new(tag: &str) -> Dir {
        let d = std::env::temp_dir().join(format!("sa-k-cli-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        Dir(d)
    }
    fn file(&self, name: &str) -> String {
        self.0.join(name).to_str().unwrap().to_string()
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn text_report_of_fsk2() {
    let d = Dir::new("fsk");
    let f = d.file("f.wav");
    ok(&[
        "gen", "fsk", "--levels", "2", "--sr", "11025", "--freq", "1800", "--baud", "75",
        "--shift", "170", "--dur", "8", "--snr", "15", "--format", "f32", "-o", &f,
    ]);
    let out = ok(&["classify", &f]);
    let first = out.lines().next().unwrap();
    assert!(first.starts_with("Class: FSK-2 ("), "{out}");
    assert!(out.contains("(auto)"), "{out}");
    assert!(out.contains("Ranked:"), "{out}");
    assert!(out.contains("Br: 75.0"), "{out}");
    assert!(out.contains("shift 17"), "{out}");
    assert!(out.contains("occupied bandwidth"), "{out}");
    assert!(out.contains("Timings:"), "{out}");
}

#[test]
fn json_has_features_and_ranked() {
    let d = Dir::new("json");
    let f = d.file("p.wav");
    ok(&[
        "gen", "psk", "--order", "2", "--sr", "8000", "--freq", "1800", "--baud", "1200",
        "--pulse", "rrc", "--dur", "8", "--snr", "25", "--format", "f32", "-o", &f,
    ]);
    let out = ok(&["classify", &f, "--json", "--t", "1:7", "--f", "1000:2600"]);
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["class"], "psk", "{out}");
    assert_eq!(v["label"], "BPSK", "{out}");
    assert!(v["features"]["kurtosis"].is_number());
    assert!(v["features"]["snr_db"].is_number());
    assert!(v["ranked"].as_array().unwrap().len() >= 2);
    assert_eq!(v["selection"]["band_auto"], false);
    assert_eq!(v["selection"]["segment_auto"], false);
    assert_eq!(v["selection"]["band"][0], 1000.0);
    let br = v["params"]["br"].as_f64().unwrap();
    assert!((br - 1200.0).abs() < 2.0, "{out}");
    assert!(
        v["timings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|t| t["stage"] == "total")
    );
}

#[test]
fn iq_input() {
    let d = Dir::new("iq");
    let f = d.file("q.wav");
    ok(&[
        "gen",
        "msk",
        "--sr",
        "48000",
        "--freq",
        "2000",
        "--baud",
        "2400",
        "--dur",
        "5",
        "--snr",
        "25",
        "--complex",
        "--format",
        "f32",
        "-o",
        &f,
    ]);
    let out = ok(&["classify", &f, "--iq", "--json"]);
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["features"]["iq"], true, "{out}");
    assert_eq!(v["class"], "msk", "{out}");
}

#[test]
fn failures_exit_1() {
    let d = Dir::new("fail");
    let f = d.file("short.wav");
    ok(&[
        "gen", "tone", "--sr", "8000", "--dur", "0.01", "--format", "f32", "-o", &f,
    ]);
    let o = sa(&["classify", &f]);
    assert_eq!(o.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&o.stderr).contains("too short"));
    let o = sa(&["classify", &d.file("missing.wav")]);
    assert_eq!(o.status.code(), Some(1));
    let o = sa(&["classify", &f, "--max-segment", "0"]);
    assert_eq!(o.status.code(), Some(1));
}

/// An explicit --t that is empty or lies entirely past the end of the file is an error
/// (exit 1 with the reason), not a request for the automatic segment.
#[test]
fn empty_or_past_end_t_exits_1() {
    let d = Dir::new("tpast");
    let f = d.file("t.wav");
    ok(&[
        "gen", "tone", "--sr", "8000", "--dur", "3", "--freq", "1000", "--format", "f32", "-o", &f,
    ]);
    for t in ["5:9", "3:4", "1:1", "2.5:2.5"] {
        let o = sa(&["classify", &f, "--t", t]);
        assert_eq!(o.status.code(), Some(1), "--t {t}");
        let e = String::from_utf8_lossy(&o.stderr);
        assert!(
            e.contains("empty or lies past the end of the signal"),
            "--t {t}: {e}"
        );
    }
    // Partly past the end is clamped and analysed.
    ok(&["classify", &f, "--t", "2:9"]);
}

#[test]
fn listed_in_help() {
    let out = ok(&["--help"]);
    assert!(out.contains("classify"), "{out}");
}
