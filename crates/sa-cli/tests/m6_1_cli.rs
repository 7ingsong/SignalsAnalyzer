//! M6.1 — CLI: `sa ofdm adp --assume-k`, the reliability message and the combined-class hint.

use std::path::PathBuf;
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

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-m6-1-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn adp_assume_k() {
    let d = dir("assume");
    let src = d.join("mil39.wav");
    let src = src.to_str().unwrap();
    ok(&[
        "gen", "ofdm", "--preset", "mil39", "--at-fd", "--dur", "20", "--snr", "40", "-o", src,
    ]);
    // Assumed Magic K 17/64 (40 dB: it tightens the offset): shown in the method and as its
    // own line; JSON carries it.
    let t = ok(&[
        "ofdm",
        "adp",
        src,
        "--lu",
        "128",
        "--lg",
        "34",
        "--assume-k",
        "17/64",
    ]);
    assert!(t.contains("assuming K = 17/64"), "{t}");
    assert!(t.contains("Assumed K = 17/64"), "{t}");
    assert!(t.contains("coarse (CP, unconditional)"), "{t}");
    let j = ok(&[
        "ofdm",
        "adp",
        src,
        "--lu",
        "128",
        "--lg",
        "34",
        "--assume-k",
        "17/64",
        "--json",
    ]);
    let v: serde_json::Value = serde_json::from_str(&j).unwrap();
    assert_eq!(v["assumed_k"], serde_json::json!([17, 64]));
    assert_eq!(v["assumed_no_gain"], serde_json::Value::Null);
    assert_eq!(v["reliability"], serde_json::json!("Reliable"));
    // At 20 dB the competitors' spread leaves 17/64 no more precise than CP: the CP value
    // stays the headline and the note says so (once, not repeated as a warning).
    let src20 = d.join("mil39_20.wav");
    let src20 = src20.to_str().unwrap();
    ok(&[
        "gen", "ofdm", "--preset", "mil39", "--at-fd", "--dur", "20", "--snr", "20", "-o", src20,
    ]);
    let args = [
        "ofdm",
        "adp",
        src20,
        "--lu",
        "128",
        "--lg",
        "34",
        "--assume-k",
        "17/64",
    ];
    let t = ok(&args);
    assert!(
        t.contains("Assumed K not used: assuming K = 17/64 adds no precision at this SNR"),
        "{t}"
    );
    assert!(t.contains("(k = 2, CP)"), "{t}");
    assert!(!t.contains("warning: assuming K"), "{t}");
    let mut ja = args.to_vec();
    ja.push("--json");
    let v: serde_json::Value = serde_json::from_str(&ok(&ja)).unwrap();
    assert_eq!(v["assumed_k"], serde_json::Value::Null);
    assert_eq!(v["offset_method"], serde_json::json!("CP"));
    assert!(
        v["assumed_no_gain"]
            .as_str()
            .unwrap()
            .contains("adds no precision"),
        "{v}"
    );
    // An inconsistent K is refused with a warning.
    let t = ok(&[
        "ofdm",
        "adp",
        src,
        "--lu",
        "128",
        "--lg",
        "34",
        "--assume-k",
        "1/3",
    ]);
    assert!(t.contains("assumed K = 1/3 refused"), "{t}");
    assert!(!t.contains("assuming K"), "{t}");
    // Malformed fractions fail to parse.
    for bad in ["0/5", "17", "a/b"] {
        let o = sa(&[
            "ofdm",
            "adp",
            src,
            "--lu",
            "128",
            "--lg",
            "34",
            "--assume-k",
            bad,
        ]);
        assert!(!o.status.success(), "--assume-k {bad} accepted");
    }
}

#[test]
fn reliability_message_and_hint() {
    let d = dir("rel");
    // Noise: "No OFDM structure found" first, before the numbers.
    let n = d.join("noise.wav");
    let n = n.to_str().unwrap();
    ok(&["gen", "noise", "--dur", "10", "--amp", "0.2", "-o", n]);
    let t = ok(&["ofdm", "adp", n, "--lu", "128", "--lg", "32"]);
    assert!(
        t.lines()
            .next()
            .unwrap()
            .starts_with("warning: No OFDM structure found (Am"),
        "{t}"
    );
    let t = ok(&["ofdm", "channels", n, "--lu", "128", "--lg", "32"]);
    assert!(t.contains("warning: No OFDM structure found"), "{t}");
    // MIL-39 at 8000 Hz (K not proven, the rotation per symbol unknown): the combined class
    // and its hint.
    let m = d.join("mil39.wav");
    let m = m.to_str().unwrap();
    ok(&[
        "gen", "ofdm", "--preset", "mil39", "--sr", "8000", "--dur", "20", "--snr", "20", "-o", m,
    ]);
    let t = ok(&["ofdm", "channels", m, "--lu", "146", "--lg", "39"]);
    assert!(t.contains("QPSK / π/4-DQPSK"), "{t}");
    assert!(
        t.contains("hint: Rotation per symbol unknown: widen the H band, use a longer fragment, or assume K"),
        "{t}"
    );
}
