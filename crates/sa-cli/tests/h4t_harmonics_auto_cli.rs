//! H-4 tester: `sa harmonics --auto` (the automatic n-Ary / carrier suggestion) from the
//! command line: the text and JSON output (n-Ary, carrier, confidence, rejected lines with
//! their rule, tones removed, reasons), the `--br` option, exit codes and error handling.
//! Every input is made with `sa gen` (no recordings).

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
        "{args:?}: exit {:?}: {}",
        o.status.code(),
        String::from_utf8_lossy(&o.stderr)
    );
    String::from_utf8(o.stdout).unwrap()
}

fn fails(args: &[&str]) -> String {
    let o = sa(args);
    let err = String::from_utf8_lossy(&o.stderr).to_string();
    assert!(!o.status.success(), "{args:?} should fail");
    assert_ne!(o.status.code(), Some(0));
    assert!(o.status.code().is_some(), "{args:?}: killed by a signal");
    assert!(!err.contains("panicked"), "{args:?} panicked: {err}");
    assert!(!err.trim().is_empty(), "{args:?}: no error message");
    err
}

fn json(args: &[&str]) -> serde_json::Value {
    let t = ok(args);
    serde_json::from_str(&t).unwrap_or_else(|e| panic!("{args:?}: {e}: {t}"))
}

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-h4t-cli-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn make_wav(d: &std::path::Path, name: &str, args: &[&str]) -> String {
    let p = d.join(name).to_str().unwrap().to_string();
    let mut a = vec!["gen"];
    a.extend(args);
    a.extend(["-o", &p]);
    ok(&a);
    p
}

/// The reproduced H-4 report: 8-PSK at 1800 Hz, 2400 Bd, 11025 Hz, 20 dB. Text: n-Ary 8 at
/// 1800 Hz (not "n-Ary 2, carrier 1200"), a confidence line, the X² clock line at Br listed
/// as rejected with its rule; JSON: the same fields, typed. The input file is not modified.
#[test]
fn psk8_text_and_json() {
    let d = dir("psk8");
    let w = make_wav(
        &d,
        "psk8.wav",
        &[
            "psk8", "--sr", "11025", "--freq", "1800", "--baud", "2400", "--dur", "6", "--snr",
            "20",
        ],
    );
    let before = std::fs::read(&w).unwrap();
    let t = ok(&["harmonics", &w, "--auto", "--f", "300:3300"]);
    eprintln!("{t}");
    assert!(t.contains("Suggested n-Ary 8, carrier 1800.0"), "{t}");
    assert!(!t.contains("Suggested n-Ary 2"), "{t}");
    assert!(t.contains("Confidence: medium"), "{t}");
    assert!(
        t.lines()
            .any(|l| l.contains("X^2: line 2400.") && l.contains("rejected: clock line 1·Br")),
        "{t}"
    );
    for n in [2, 3, 4, 6, 8] {
        assert!(t.contains(&format!("X^{n}:")), "X^{n} listed: {t}");
    }

    let v = json(&["harmonics", &w, "--auto", "--f", "300:3300", "--json"]);
    for k in [
        "n_ary",
        "order",
        "carrier",
        "qam_hint",
        "msk_like",
        "orders",
        "br",
        "sidelines",
        "advice",
        "confidence",
        "rejected",
        "tones",
        "reasons",
    ] {
        assert!(v.get(k).is_some(), "JSON field {k}: {v}");
    }
    assert_eq!(v["n_ary"], 8);
    assert_eq!(v["order"], 8);
    let fc = v["carrier"].as_f64().unwrap();
    assert!((fc - 1800.0).abs() < 0.1, "{fc}");
    assert_eq!(v["confidence"], "medium");
    assert_eq!(v["qam_hint"], false);
    assert!(v["msk_like"].is_null());
    // Orders tried up to the chosen one, each with its N.
    let orders: Vec<u64> = v["orders"]
        .as_array()
        .unwrap()
        .iter()
        .map(|o| o["n"].as_u64().unwrap())
        .collect();
    assert_eq!(orders, [2, 3, 4, 6, 8], "{v}");
    // Rejected lines: tagged rules; the X² line at Br is a clock line k = 1.
    let rej = v["rejected"].as_array().unwrap();
    assert!(!rej.is_empty());
    for r in rej {
        assert!(
            r["n"].is_u64() && r["freq_n"].is_f64() && r["carrier"].is_f64(),
            "{r}"
        );
        assert!(r["reason"]["rule"].is_string(), "{r}");
    }
    assert!(
        rej.iter().any(|r| r["n"] == 2
            && r["reason"]["rule"] == "clock_line"
            && r["reason"]["k"] == 1
            && (r["freq_n"].as_f64().unwrap() - 2400.0).abs() < 1.0),
        "{v}"
    );
    // The reasons repeat the rejected lines as text.
    let reasons = v["reasons"].as_array().unwrap();
    assert_eq!(reasons.len(), rej.len(), "{v}");
    // The source file is never modified.
    assert_eq!(std::fs::read(&w).unwrap(), before);

    // With --br the same suggestion (BPSK and QPSK too: high).
    let v = json(&[
        "harmonics",
        &w,
        "--auto",
        "--f",
        "300:3300",
        "--br",
        "2400",
        "--json",
    ]);
    assert_eq!(v["n_ary"], 8, "{v}");
    assert!((v["carrier"].as_f64().unwrap() - 1800.0).abs() < 0.1);
    let _ = std::fs::remove_dir_all(&d);
}

/// BPSK and QPSK at non-round carriers: the right n-Ary with "Confidence: high"; with a CW tone
/// the tone is reported as removed (text and JSON `tones[].removed`).
#[test]
fn bpsk_qpsk_high_and_tone_removed() {
    let d = dir("bq");
    for (kind, m, fc) in [("bpsk", 2, "1517.3"), ("qpsk", 4, "1733.3")] {
        let w = make_wav(
            &d,
            &format!("{kind}.wav"),
            &[
                kind, "--pulse", "rrc", "--sr", "11025", "--freq", fc, "--baud", "1200", "--dur",
                "4", "--snr", "25",
            ],
        );
        let t = ok(&["harmonics", &w, "--auto", "--f", "500:3000"]);
        eprintln!("{kind}: {t}");
        let line = t
            .lines()
            .find(|l| l.starts_with(&format!("Suggested n-Ary {m}, carrier ")))
            .unwrap_or_else(|| panic!("{kind}: {t}"));
        let got: f64 = line
            .trim_start_matches(&format!("Suggested n-Ary {m}, carrier "))
            .trim_end_matches(" Hz")
            .parse()
            .unwrap();
        let want: f64 = fc.parse().unwrap();
        assert!((got - want).abs() < 0.1, "{kind}: {line}");
        assert!(t.contains("Confidence: high"), "{kind}: {t}");
    }
    let w = make_wav(
        &d,
        "psk8tone.wav",
        &[
            "psk8",
            "--sr",
            "11025",
            "--freq",
            "1800",
            "--baud",
            "2400",
            "--dur",
            "6",
            "--snr",
            "20",
            "--add-tone",
            "1597:0.3",
        ],
    );
    let t = ok(&["harmonics", &w, "--auto", "--f", "300:3300"]);
    assert!(t.contains("Suggested n-Ary 8, carrier 1800.0"), "{t}");
    assert!(
        t.contains("Tone at 1597.000 Hz in the plain spectrum") && t.contains("removed"),
        "{t}"
    );
    let v = json(&["harmonics", &w, "--auto", "--f", "300:3300", "--json"]);
    let tones = v["tones"].as_array().unwrap();
    assert!(
        tones
            .iter()
            .any(|x| x["removed"] == true && (x["freq"].as_f64().unwrap() - 1597.0).abs() < 0.05),
        "{v}"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// No suggestion (white noise, a noisy CW tone): exit 0, "No clear line …", no confidence
/// line; JSON `n_ary`, `carrier`, `confidence` null and the reason first.
#[test]
fn no_suggestion_exits_zero_with_a_reason() {
    let d = dir("none");
    let noise = make_wav(&d, "noise.wav", &["noise", "--sr", "8000", "--dur", "3"]);
    let tone = make_wav(
        &d,
        "tone.wav",
        &[
            "tone", "--sr", "11025", "--freq", "1597", "--dur", "3", "--snr", "20",
        ],
    );
    for w in [&noise, &tone] {
        let t = ok(&["harmonics", w, "--auto"]);
        eprintln!("{t}");
        assert!(t.contains("No clear line for N = 2…16"), "{t}");
        assert!(!t.contains("Suggested n-Ary"), "{t}");
        assert!(!t.contains("Confidence:"), "{t}");
        let v = json(&["harmonics", w, "--auto", "--json"]);
        assert!(v["n_ary"].is_null(), "{v}");
        assert!(v["confidence"].is_null(), "{v}");
        assert!(v["order"].is_null(), "{v}");
        let first = v["reasons"][0].as_str().unwrap();
        assert!(first.starts_with("No "), "{v}");
        // With a Br given: still none, still exit 0.
        let v = json(&["harmonics", w, "--auto", "--br", "1200", "--json"]);
        assert!(v["n_ary"].is_null(), "{v}");
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// I/Q (stereo) PSK at 0 Hz: `--iq` gives the n-Ary at 0 Hz.
#[test]
fn iq_record_at_zero_hz() {
    let d = dir("iq");
    let w = make_wav(
        &d,
        "iq.wav",
        &[
            "psk",
            "--order",
            "4",
            "--pulse",
            "rrc",
            "--complex",
            "--sr",
            "9600",
            "--freq",
            "0",
            "--baud",
            "1200",
            "--dur",
            "4",
            "--snr",
            "25",
        ],
    );
    let v = json(&["harmonics", &w, "--iq", "--auto", "--json"]);
    assert_eq!(v["n_ary"], 4, "{v}");
    assert!(v["carrier"].as_f64().unwrap().abs() < 0.1, "{v}");
    let _ = std::fs::remove_dir_all(&d);
}

/// Errors: a bad `--br` (below 1 Bd, negative, NaN, not a number), a missing file, a malformed
/// WAV, an empty file, a reversed / empty time selection: non-zero exit with a message, no
/// panic. A `--br` that is fine but wrong (another signal's) still exits 0.
#[test]
fn errors_and_exit_codes() {
    let d = dir("err");
    let w = make_wav(
        &d,
        "q.wav",
        &[
            "qpsk", "--sr", "8000", "--freq", "1717", "--baud", "1200", "--dur", "2", "--snr", "20",
        ],
    );
    for br in ["0.5", "0", "-1200", "NaN", "abc", "inf"] {
        let e = fails(&["harmonics", &w, "--auto", "--br", br]);
        eprintln!("--br {br}: {e}");
    }
    let e = fails(&["harmonics", &w, "--auto", "--br", "0.5"]);
    assert!(e.contains("--br must be at least"), "{e}");
    // A wrong but valid Br: a result, exit 0.
    let t = ok(&["harmonics", &w, "--auto", "--br", "777"]);
    assert!(
        t.contains("Suggested n-Ary") || t.contains("No clear line"),
        "{t}"
    );

    let missing = d.join("missing.wav");
    fails(&["harmonics", missing.to_str().unwrap(), "--auto"]);
    let bad = d.join("bad.wav");
    std::fs::write(&bad, b"RIFF\x10\x00\x00\x00WAVEfmt garbage garbage garbage").unwrap();
    fails(&["harmonics", bad.to_str().unwrap(), "--auto"]);
    let empty = d.join("empty.wav");
    std::fs::write(&empty, b"").unwrap();
    fails(&["harmonics", empty.to_str().unwrap(), "--auto"]);
    // A time selection of nothing / outside the record: an error, not a panic.
    for t in ["1.0:1.0", "5:6"] {
        let o = sa(&["harmonics", &w, "--auto", "--t", t]);
        let err = String::from_utf8_lossy(&o.stderr);
        eprintln!("--t {t}: exit {:?} {err}", o.status.code());
        assert!(!err.contains("panicked"), "--t {t}: {err}");
        assert!(o.status.code().is_some());
    }
    // A very short selection (a few samples): exit 0 or an error, never a panic or NaN.
    let o = sa(&["harmonics", &w, "--auto", "--t", "0.5:0.501", "--json"]);
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(!err.contains("panicked"), "{err}");
    if o.status.success() {
        let out = String::from_utf8_lossy(&o.stdout);
        assert!(!out.contains("NaN"), "{out}");
        let _: serde_json::Value = serde_json::from_str(&out).unwrap();
    }
    let _ = std::fs::remove_dir_all(&d);
}
