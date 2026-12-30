//! Tester, K-1 / K-3 / K-4 / H-4 workflow: `sa gen` → `sa classify` (text and `--json`) on
//! the classifier's known-issue cases.
//!
//! * a rect PSK-8 at 4 samples per symbol (2400 Bd at 9600 Hz): the symbols demodulated at
//!   X^N's line (`tools.line_order`: Br and carrier of the line, r₈ well above r₄) keep it a
//!   PSK-8 reading, never a confident QPSK; the ranked list names PSK-8 and, as the modulus is
//!   not constant at 4 samples per symbol, the QAM alternative; the text report lists the same
//!   alternatives and the `symbol_order` stage;
//! * a QAM-32 (1200 Bd, 25 dB) and a QAM-64 (rect, 2400 Bd at 9600 Hz, 35 dB): no confident
//!   PSK, the ranked list has alternatives;
//! * the source file is never modified.

use std::path::PathBuf;
use std::process::{Command, Output};

use serde_json::Value;

const GUESS_CAP: f64 = 0.45;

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

struct Dir(PathBuf);

impl Dir {
    fn new(tag: &str) -> Dir {
        let d = std::env::temp_dir().join(format!("sa-k8t-cli-{tag}-{}", std::process::id()));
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

/// `sa gen` `spec` into `f` (float WAV).
fn gen_wav(spec: &str, f: &str) {
    let mut a: Vec<&str> = vec!["gen"];
    a.extend(spec.split_whitespace());
    a.extend(["--format", "f32", "-o", f]);
    ok(&a);
}

/// The ranked list: ordered best first, confidences in [0, 1], the first is the class.
fn ranked(v: &Value) -> Vec<(String, String, f64)> {
    let what = format!("{v:#}");
    let r = v["ranked"].as_array().expect("ranked");
    assert!(!r.is_empty(), "{what}");
    assert_eq!(r[0]["label"], v["label"], "{what}");
    let mut prev = f64::INFINITY;
    r.iter()
        .map(|x| {
            let c = x["confidence"].as_f64().unwrap();
            assert!((0.0..=1.0).contains(&c), "{what}");
            assert!(c <= prev + 1e-9, "not ordered: {what}");
            prev = c;
            (
                x["class"].as_str().unwrap().to_string(),
                x["label"].as_str().unwrap().to_string(),
                c,
            )
        })
        .collect()
}

/// The text report's ranked labels (`  1. Label (0.30)` lines).
fn text_ranked(text: &str) -> Vec<String> {
    let after = text
        .split("Ranked:")
        .nth(1)
        .unwrap_or_else(|| panic!("{text}"));
    after
        .lines()
        .take_while(|l| l.is_empty() || l.starts_with(' '))
        .filter_map(|l| {
            let t = l.trim_start();
            let (n, rest) = t.split_once(". ")?;
            n.parse::<usize>().ok()?;
            Some(rest.rsplit_once(" (")?.0.to_string())
        })
        .collect()
}

#[test]
fn psk8_at_4_sps_lists_psk8_and_qam_never_a_confident_qpsk() {
    let d = Dir::new("psk8");
    let f = d.file("psk8_4sps.wav");
    gen_wav(
        "psk --order 8 --sr 9600 --freq 2400 --baud 2400 --pulse rect --dur 4 --snr 30 \
         --seed 82003",
        &f,
    );
    let before = std::fs::read(&f).unwrap();
    let out = ok(&["classify", &f, "--json"]);
    let v: Value = serde_json::from_str(&out).unwrap_or_else(|e| panic!("{e}: {out}"));
    let what = format!("{v:#}");
    let r = ranked(&v);
    for (class, label, c) in &r {
        assert!(
            *c <= GUESS_CAP + 1e-9 || label == "PSK-8" || class == "unknown",
            "confident {label} {c}: {what}"
        );
    }
    assert!(r.iter().any(|x| x.1 == "PSK-8"), "{what}");
    assert!(r.iter().any(|x| x.0 == "qam"), "{what}");
    // The line's symbols: at the line's Br and carrier, 8-fold without 4-fold.
    let lo = &v["tools"]["line_order"];
    assert!(lo.is_object(), "line_order missing: {what}");
    assert!((lo["br"].as_f64().unwrap() - 2400.0).abs() < 2.4, "{lo}");
    assert!(
        (lo["carrier"].as_f64().unwrap() - 2400.0).abs() < 0.03 * 2400.0,
        "{lo}"
    );
    let m = |k: u64| {
        lo["reading"]["moments"]
            .as_array()
            .unwrap()
            .iter()
            .find(|x| x["m"] == k)
            .and_then(|x| x["r"].as_f64())
            .unwrap_or_else(|| panic!("no r{k}: {lo}"))
    };
    let (r4, r8) = (m(4), m(8));
    assert!(r8 >= 0.35 && r4 <= 0.4 * r8, "r4 {r4} r8 {r8}");
    // The text report: the same top line, PSK-8 and QAM listed, the symbol order stage timed.
    let text = ok(&["classify", &f]);
    let first = text.lines().next().unwrap();
    assert!(
        first.starts_with(&format!("Class: {} (", v["label"].as_str().unwrap())),
        "{text}"
    );
    let labels = text_ranked(&text);
    assert_eq!(labels.len(), r.len(), "{text}");
    assert!(labels.iter().any(|l| l == "PSK-8"), "{text}");
    assert!(labels.iter().any(|l| l == "QAM"), "{text}");
    assert!(text.contains("symbol_order"), "{text}");
    assert_eq!(std::fs::read(&f).unwrap(), before, "source file modified");
}

#[test]
fn qam32_and_qam64_are_no_confident_psk_with_alternatives() {
    let d = Dir::new("qam");
    for (i, spec) in [
        "qam --order 32 --sr 8000 --freq 1800 --baud 1200 --pulse rrc --alpha 0.25 --dur 4 \
         --snr 25 --seed 81007",
        "qam --order 64 --sr 9600 --freq 2400 --baud 2400 --pulse rect --dur 4 --snr 35 \
         --seed 81046",
    ]
    .iter()
    .enumerate()
    {
        let f = d.file(&format!("qam{i}.wav"));
        gen_wav(spec, &f);
        let before = std::fs::read(&f).unwrap();
        let out = ok(&["classify", &f, "--json"]);
        let v: Value = serde_json::from_str(&out).unwrap_or_else(|e| panic!("{e}: {out}"));
        let what = format!("{spec}: {v:#}");
        let r = ranked(&v);
        assert!(r.len() >= 2, "no alternatives: {what}");
        for (class, label, c) in &r {
            assert!(
                *c <= GUESS_CAP + 1e-9 || class == "qam" || class == "unknown",
                "confident {label} {c}: {what}"
            );
        }
        let text = ok(&["classify", &f]);
        let labels = text_ranked(&text);
        assert!(labels.len() >= 2, "{spec}: {text}");
        assert_eq!(std::fs::read(&f).unwrap(), before, "source file modified");
    }
}
