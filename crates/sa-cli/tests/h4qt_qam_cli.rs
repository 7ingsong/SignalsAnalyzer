//! H-4 tester (QAM-hint part): `sa harmonics --auto [--json]`: the "probably QAM" note, the
//! JSON fields `qam_hint`, `qam_line`, `qam_evidence` and their agreement with the text
//! output, the reasons, `--br` (right and wrong), I/Q input and exit codes. Every input is
//! made with `sa gen`.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::Value;

/// `E|y|⁴` threshold of the QAM evidence (`involution::QAM_K4_MIN`).
const K4_MIN: f64 = 1.25;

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
    assert!(o.status.code().is_some(), "{args:?}: killed by a signal");
    assert!(!err.contains("panicked"), "{args:?} panicked: {err}");
    assert!(!err.trim().is_empty(), "{args:?}: no error message");
    err
}

fn json(args: &[&str]) -> Value {
    let t = ok(args);
    serde_json::from_str(&t).unwrap_or_else(|e| panic!("{args:?}: {e}: {t}"))
}

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-h4qt-cli-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn make_wav(d: &Path, name: &str, args: &[&str]) -> String {
    let p = d.join(name).to_str().unwrap().to_string();
    let mut a = vec!["gen"];
    a.extend(args);
    a.extend(["-o", &p]);
    ok(&a);
    p
}

/// The JSON and the text output of the same run agree; the QAM fields are consistent.
/// Returns (json, text).
fn both(extra: &[&str]) -> (Value, String) {
    let mut a = vec!["harmonics"];
    a.extend(extra);
    a.push("--auto");
    let t = ok(&a);
    a.push("--json");
    let v = json(&a);
    let what = format!("{extra:?}\n{t}\n{v:#}");
    // The fields exist with their types.
    for k in ["qam_hint", "qam_line"] {
        assert!(v[k].is_boolean(), "{k} missing: {what}");
    }
    assert!(
        v.get("qam_evidence").is_some(),
        "qam_evidence missing: {what}"
    );
    let hint = v["qam_hint"].as_bool().unwrap();
    let line = v["qam_line"].as_bool().unwrap();
    let ev = &v["qam_evidence"];
    if ev.is_null() {
        assert!(!hint, "hint without evidence: {what}");
    } else {
        assert!(line, "evidence without a QAM line: {what}");
        for k in ["carrier", "br", "k4", "llr"] {
            assert!(ev[k].is_f64(), "qam_evidence.{k}: {what}");
        }
        assert!(ev["symbols"].is_u64(), "qam_evidence.symbols: {what}");
        let k4 = ev["k4"].as_f64().unwrap();
        let llr = ev["llr"].as_f64().unwrap();
        assert_eq!(hint, k4 >= K4_MIN && llr > 0.0, "hint vs evidence: {what}");
        // Equalized at the suggested carrier.
        let c = v["carrier"].as_f64().unwrap();
        assert!((ev["carrier"].as_f64().unwrap() - c).abs() < 1e-6, "{what}");
        // The text reason quotes the evidence.
        let line_txt = format!("E|y|^4 {k4:.2}, QAM vs QPSK fit {llr:+.3}/symbol");
        assert!(t.contains(&line_txt), "text lacks '{line_txt}': {what}");
        assert!(
            t.contains(&format!("{} symbols", ev["symbols"].as_u64().unwrap())),
            "{what}"
        );
    }
    if !line {
        assert!(ev.is_null(), "{what}");
    }
    // Text: the note follows qam_hint.
    let note = t.contains("probably QAM");
    assert_eq!(note, hint, "text note vs qam_hint: {what}");
    match (hint, v["order"].as_u64()) {
        (true, Some(12)) => assert!(t.contains("(first line at X^12: probably QAM)"), "{what}"),
        (true, _) => assert!(t.contains("(weak line: probably QAM)"), "{what}"),
        _ => {}
    }
    // n-Ary and carrier in the text.
    match v["n_ary"].as_u64() {
        Some(n) => {
            let c = v["carrier"].as_f64().unwrap();
            assert!(t.contains(&format!("Suggested n-Ary {n}")), "{what}");
            assert!(t.contains(&format!("carrier {c:.6} Hz")), "{what}");
        }
        None => assert!(!t.contains("Suggested n-Ary"), "{what}"),
    }
    // Reasons: the JSON's are the text's.
    for r in v["reasons"].as_array().unwrap() {
        assert!(
            t.contains(r.as_str().unwrap()),
            "reason missing in text: {r}: {what}"
        );
    }
    (v, t)
}

/// QAM-16 and QAM-64 (RRC, 11025 Hz, 1200 Bd, 1733 Hz, 20 dB, 4 s): n-Ary 4 "(weak line:
/// probably QAM)" (or the X^12 note), qam_line and qam_hint true, the evidence at Br ≈ 1200,
/// with and without --br. The input file is not modified.
#[test]
fn qam_gets_the_note_text_and_json() {
    let d = dir("qam");
    for order in ["16", "64"] {
        let w = make_wav(
            &d,
            &format!("qam{order}.wav"),
            &[
                "qam", "--order", order, "--pulse", "rrc", "--sr", "11025", "--freq", "1733",
                "--baud", "1200", "--dur", "4", "--amp", "0.3", "--snr", "20",
            ],
        );
        let before = std::fs::read(&w).unwrap();
        for br in [None, Some("1200")] {
            let mut a = vec![w.as_str(), "--f", "650:2820"];
            if let Some(b) = br {
                a.extend(["--br", b]);
            }
            let (v, t) = both(&a);
            eprintln!("QAM-{order} --br {br:?}:\n{t}");
            assert_eq!(v["n_ary"], 4, "{t}");
            assert!((v["carrier"].as_f64().unwrap() - 1733.0).abs() < 0.5, "{t}");
            assert_eq!(v["qam_line"], true, "{t}");
            assert_eq!(v["qam_hint"], true, "{t}");
            assert!((v["qam_evidence"]["br"].as_f64().unwrap() - 1200.0).abs() < 1.0);
            assert!(t.contains("QAM-like"), "{t}");
        }
        assert_eq!(std::fs::read(&w).unwrap(), before, "input modified");
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// QPSK through the sa-gen `--multipath` channel (11025 Hz, 1200 Bd, 1733 Hz, 20 dB): the
/// weak X⁴ line sets qam_line but the evidence is not QAM-like: no note in the text, the
/// reason "not QAM-like", qam_hint false; also with a wrong --br (600 / 2400).
#[test]
fn qpsk_multipath_has_qam_line_but_no_note() {
    let d = dir("qpsk");
    let w = make_wav(
        &d,
        "qpsk.wav",
        &[
            "psk",
            "--order",
            "4",
            "--pulse",
            "rrc",
            "--sr",
            "11025",
            "--freq",
            "1733",
            "--baud",
            "1200",
            "--dur",
            "4",
            "--amp",
            "0.3",
            "--snr",
            "20",
            "--multipath",
        ],
    );
    for br in [None, Some("1200"), Some("600"), Some("2400")] {
        let mut a = vec![w.as_str(), "--f", "650:2820"];
        if let Some(b) = br {
            a.extend(["--br", b]);
        }
        let (v, t) = both(&a);
        eprintln!("QPSK multipath --br {br:?}:\n{t}");
        assert_eq!(v["qam_hint"], false, "{t}");
        assert!(!t.contains("probably QAM"), "{t}");
        if br.is_none() || br == Some("1200") {
            assert_eq!(v["n_ary"], 4, "{t}");
            assert_eq!(v["qam_line"], true, "{t}");
            assert!(!v["qam_evidence"].is_null(), "{t}");
            assert!(t.contains("not QAM-like"), "{t}");
        }
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// BPSK and 8-PSK (clean, 20 dB): no QAM line, qam_evidence null, no note.
#[test]
fn psk_has_no_qam_fields_set() {
    let d = dir("psk");
    for order in ["2", "8"] {
        let w = make_wav(
            &d,
            &format!("psk{order}.wav"),
            &[
                "psk", "--order", order, "--pulse", "rrc", "--sr", "11025", "--freq", "1800",
                "--baud", "1200", "--dur", "4", "--amp", "0.3", "--snr", "20",
            ],
        );
        let (v, t) = both(&[w.as_str(), "--f", "700:2900"]);
        eprintln!("PSK-{order}:\n{t}");
        assert_eq!(v["n_ary"].as_u64(), Some(order.parse().unwrap()), "{t}");
        assert_eq!(v["qam_line"], false, "{t}");
        assert_eq!(v["qam_hint"], false, "{t}");
        assert!(v["qam_evidence"].is_null(), "{t}");
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// PSK-12 (first line at X^12, constant modulus): qam_line true, evidence with k4 below
/// 1.25, no note, confidence low, the X^12 reason.
#[test]
fn psk12_x12_without_evidence_is_low() {
    let d = dir("psk12");
    let w = make_wav(
        &d,
        "psk12.wav",
        &[
            "psk", "--order", "12", "--pulse", "rrc", "--sr", "8000", "--freq", "1817", "--baud",
            "1200", "--dur", "4", "--amp", "0.3", "--snr", "30",
        ],
    );
    let (v, t) = both(&[w.as_str()]);
    eprintln!("PSK-12:\n{t}");
    assert_eq!(v["order"], 12, "{t}");
    assert_eq!(v["qam_line"], true, "{t}");
    assert_eq!(v["qam_hint"], false, "{t}");
    assert!(v["qam_evidence"]["k4"].as_f64().unwrap() < K4_MIN, "{t}");
    assert!(t.contains("Confidence: low"), "{t}");
    assert!(t.contains("X^12 alone does not fix the n-Ary"), "{t}");
    let _ = std::fs::remove_dir_all(&d);
}

/// I/Q (stereo WAV, `--iq`): QAM-16 at +1733 Hz gets the note; QPSK through multipath none.
#[test]
fn iq_input() {
    let d = dir("iq");
    let q = make_wav(
        &d,
        "qam_iq.wav",
        &[
            "qam",
            "--order",
            "16",
            "--pulse",
            "rrc",
            "--sr",
            "11025",
            "--freq",
            "1733",
            "--baud",
            "1200",
            "--dur",
            "4",
            "--amp",
            "0.3",
            "--snr",
            "20",
            "--complex",
        ],
    );
    let p = make_wav(
        &d,
        "qpsk_iq.wav",
        &[
            "psk",
            "--order",
            "4",
            "--pulse",
            "rrc",
            "--sr",
            "11025",
            "--freq",
            "1733",
            "--baud",
            "1200",
            "--dur",
            "4",
            "--amp",
            "0.3",
            "--snr",
            "20",
            "--complex",
            "--multipath",
        ],
    );
    let (v, t) = both(&[q.as_str(), "--iq", "--f", "650:2820"]);
    eprintln!("QAM-16 I/Q:\n{t}");
    assert_eq!(v["n_ary"], 4, "{t}");
    assert_eq!(v["qam_hint"], true, "{t}");
    let (v, t) = both(&[p.as_str(), "--iq", "--f", "650:2820"]);
    eprintln!("QPSK I/Q multipath:\n{t}");
    assert_eq!(v["qam_hint"], false, "{t}");
    let _ = std::fs::remove_dir_all(&d);
}

/// Noise only and a short QAM-16 (0.1 s): exit 0, no note, qam_evidence null. Bad input:
/// a missing file, a bad --br, an empty WAV fail with a message (no panic).
#[test]
fn edge_inputs_and_exit_codes() {
    let d = dir("edge");
    let n = make_wav(&d, "noise.wav", &["noise", "--sr", "11025", "--dur", "2"]);
    let (v, t) = both(&[n.as_str()]);
    eprintln!("noise:\n{t}");
    assert!(v["n_ary"].is_null(), "{t}");
    assert_eq!(v["qam_line"], false);
    assert!(v["qam_evidence"].is_null());
    let s = make_wav(
        &d,
        "short.wav",
        &[
            "qam", "--order", "16", "--pulse", "rrc", "--sr", "11025", "--freq", "1733", "--baud",
            "1200", "--dur", "0.1", "--amp", "0.3", "--snr", "20",
        ],
    );
    let (v, t) = both(&[s.as_str(), "--f", "650:2820"]);
    eprintln!("short QAM-16:\n{t}");
    assert_eq!(v["qam_hint"], false, "{t}");
    // Errors.
    fails(&[
        "harmonics",
        d.join("missing.wav").to_str().unwrap(),
        "--auto",
        "--json",
    ]);
    for br in ["0", "-1200", "nan", "abc"] {
        fails(&["harmonics", &s, "--auto", "--json", "--br", br]);
    }
    let empty = d.join("empty.wav");
    std::fs::write(&empty, b"").unwrap();
    fails(&["harmonics", empty.to_str().unwrap(), "--auto", "--json"]);
    let _ = std::fs::remove_dir_all(&d);
}
