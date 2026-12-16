//! Tester, K-2 / K-3: `sa classify` — the JSON shape (every key, the class keys, the ADP
//! detector by its UI name), a `--t` longer than `--max-segment` (cut, `segment_auto = true`,
//! "(auto)" in the text and the "longer than … s" note), a `--t` within the cap (kept as
//! given), noise only (an answer, exit 0), the 256-sample limit, all-NaN data, `--t` at and
//! beyond the end of the file, and the source file left untouched.

use std::path::PathBuf;
use std::process::{Command, Output};

use serde_json::Value;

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

fn json(args: &[&str]) -> Value {
    let mut a = vec!["classify"];
    a.extend_from_slice(args);
    a.push("--json");
    let out = ok(&a);
    serde_json::from_str(&out).unwrap_or_else(|e| panic!("{args:?}: {e}: {out}"))
}

struct Dir(PathBuf);

impl Dir {
    fn new(tag: &str) -> Dir {
        let d = std::env::temp_dir().join(format!("sa-kt-cli-{tag}-{}", std::process::id()));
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

fn gen_wav(spec: &str, out: &str) {
    let mut a: Vec<&str> = vec!["gen"];
    a.extend(spec.split_whitespace());
    a.extend(["--format", "f32", "-o", out]);
    ok(&a);
}

const CLASS_KEYS: [&str; 13] = [
    "noise",
    "cw",
    "analog",
    "fsk2",
    "mfsk",
    "msk",
    "psk",
    "qam",
    "ofdm",
    "multitone",
    "pulsed",
    "noise_like",
    "unknown",
];

fn keys(v: &Value) -> Vec<String> {
    let mut k: Vec<String> = v
        .as_object()
        .unwrap_or_else(|| panic!("not an object: {v}"))
        .keys()
        .cloned()
        .collect();
    k.sort();
    k
}

fn sorted(k: &[&str]) -> Vec<String> {
    let mut v: Vec<String> = k.iter().map(|s| s.to_string()).collect();
    v.sort();
    v
}

fn pair(v: &Value) -> (f64, f64) {
    let a = v.as_array().unwrap_or_else(|| panic!("not a pair: {v}"));
    assert_eq!(a.len(), 2, "{v}");
    (a[0].as_f64().unwrap(), a[1].as_f64().unwrap())
}

/// Checks the K-3 JSON shape of one result.
fn check_shape(v: &Value) {
    assert_eq!(
        keys(v),
        sorted(&[
            "class",
            "label",
            "confidence",
            "params",
            "ranked",
            "selection",
            "features",
            "tools",
            "timings",
            "warnings",
        ]),
        "{v:#}"
    );
    let class = v["class"].as_str().unwrap();
    assert!(CLASS_KEYS.contains(&class), "{class}");
    let conf = v["confidence"].as_f64().unwrap();
    assert!((0.0..=1.0).contains(&conf), "{conf}");
    // The top of the ranked list is the answer.
    let ranked = v["ranked"].as_array().unwrap();
    assert!(!ranked.is_empty());
    assert_eq!(ranked[0]["class"], v["class"], "{v:#}");
    assert_eq!(ranked[0]["label"], v["label"], "{v:#}");
    assert_eq!(ranked[0]["confidence"], v["confidence"], "{v:#}");
    let mut seen = Vec::new();
    for r in ranked {
        assert_eq!(
            keys(r),
            sorted(&["class", "label", "confidence", "support", "evidence"]),
            "{r:#}"
        );
        let c = r["class"].as_str().unwrap();
        assert!(CLASS_KEYS.contains(&c), "{c}");
        assert!(!seen.contains(&c), "{c} twice: {v:#}");
        seen.push(c);
        for k in ["confidence", "support"] {
            let x = r[k].as_f64().unwrap();
            assert!((0.0..=1.0).contains(&x), "{r:#}");
        }
        assert!(
            r["evidence"]
                .as_array()
                .unwrap()
                .iter()
                .all(Value::is_string)
        );
        assert!(!r["label"].as_str().unwrap().is_empty());
    }
    assert!(seen.contains(&"unknown"), "unknown is always listed: {v:#}");
    // Selection.
    let s = &v["selection"];
    assert_eq!(
        keys(s),
        sorted(&[
            "range",
            "time_s",
            "band",
            "band_auto",
            "segment_auto",
            "notes"
        ]),
        "{s:#}"
    );
    let (a, b) = pair(&s["range"]);
    assert!(b > a && a >= 0.0, "{s:#}");
    let (t0, t1) = pair(&s["time_s"]);
    assert!(t1 > t0, "{s:#}");
    let (lo, hi) = pair(&s["band"]);
    assert!(hi > lo, "{s:#}");
    assert!(s["band_auto"].is_boolean() && s["segment_auto"].is_boolean());
    assert!(s["notes"].as_array().unwrap().iter().all(Value::is_string));
    // Parameters.
    let p = &v["params"];
    for k in [
        "br",
        "br_confidence",
        "br_source",
        "carrier",
        "tones",
        "tone_count",
        "spacing_hz",
        "shift_hz",
        "h",
        "n_ary",
        "ofdm",
        "prf_hz",
        "chirp_rate_hz_s",
    ] {
        assert!(p.get(k).is_some(), "params.{k} missing: {p:#}");
    }
    assert!(p["tones"].is_array());
    // Features: the feature vector.
    let f = &v["features"];
    for k in [
        "duration_s",
        "sample_rate",
        "iq",
        "nonfinite",
        "band",
        "floor_db",
        "snr_db",
        "occupied",
        "active_band",
        "flatness",
        "lines",
        "kurtosis",
        "kurtosis_corrected",
        "duty",
        "level_std_db",
        "chirp_share",
    ] {
        assert!(f.get(k).is_some(), "features.{k} missing: {f:#}");
    }
    // Tools: each is null or an object; ADP's detector by its UI name.
    let t = &v["tools"];
    for k in ["adp", "harmonics", "aof", "find_ct", "pseudo"] {
        assert!(
            t.get(k).is_some_and(|x| x.is_null() || x.is_object()),
            "tools.{k}: {t:#}"
        );
    }
    assert!(t["skipped"].is_array());
    if let Some(a) = t["adp"].as_object() {
        let d = &a["detector"];
        assert!(
            d.is_null()
                || ["Envelope", "MFSK clock", "X² line pair"].contains(&d.as_str().unwrap()),
            "ADP detector {d}"
        );
        if a["br"].is_null() {
            assert!(d.is_null(), "no Br but a detector: {d}");
        }
    }
    // Timings.
    let tm = v["timings"].as_array().unwrap();
    assert!(tm.iter().any(|x| x["stage"] == "total"), "{tm:?}");
    assert!(
        tm.iter()
            .all(|x| x["stage"].is_string() && x["ms"].as_f64().is_some_and(|m| m >= 0.0))
    );
    assert!(v["warnings"].is_array());
}

/// The JSON shape holds for several classes (PSK, FSK-2, MSK, OFDM, noise, CW).
#[test]
fn json_shape_over_classes() {
    let d = Dir::new("shape");
    for (i, spec) in [
        "psk --order 4 --sr 8000 --freq 1800 --baud 1200 --pulse rrc --dur 6 --snr 20",
        "fsk --levels 2 --sr 11025 --freq 1800 --baud 75 --shift 170 --dur 6 --snr 15",
        "msk --sr 11025 --freq 1800 --baud 1200 --dur 6 --snr 20",
        "ofdm --preset test2 --sr 8000 --dur 6 --snr 20",
        "noise --sr 8000 --dur 4",
        "tone --sr 8000 --freq 1000 --dur 4 --snr 20",
    ]
    .iter()
    .enumerate()
    {
        let f = d.file(&format!("s{i}.wav"));
        gen_wav(spec, &f);
        let v = json(&[&f]);
        check_shape(&v);
        // The top line of the text report agrees with the JSON.
        let text = ok(&["classify", &f]);
        let first = text.lines().next().unwrap();
        let want = format!(
            "Class: {} ({:.2})",
            v["label"].as_str().unwrap(),
            v["confidence"].as_f64().unwrap()
        );
        assert_eq!(first, want, "{spec}");
    }
}

/// K-2 / K-3: a `--t` longer than `--max-segment` is cut to its most active stretch; the
/// selection is then automatic (`segment_auto`, "(auto)") and the note says why.
#[test]
fn cut_t_is_marked_auto_with_the_note() {
    let d = Dir::new("cut");
    let f = d.file("p.wav");
    gen_wav(
        "psk --order 2 --sr 8000 --freq 1800 --baud 600 --pulse rrc --dur 25 --snr 20",
        &f,
    );
    let v = json(&[&f, "--t", "2:24", "--max-segment", "10"]);
    check_shape(&v);
    let s = &v["selection"];
    assert_eq!(s["segment_auto"], true, "{s:#}");
    assert_eq!(s["band_auto"], true, "{s:#}");
    let (t0, t1) = pair(&s["time_s"]);
    assert!(t0 >= 2.0 - 1e-6 && t1 <= 24.0 + 1e-6, "{s:#}");
    assert!(t1 - t0 <= 10.5 && t1 - t0 >= 9.0, "{s:#}");
    let (a, b) = pair(&s["range"]);
    assert!(((a / 8000.0) - t0).abs() < 1e-3 && ((b / 8000.0) - t1).abs() < 1e-3);
    let notes: Vec<&str> = s["notes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| n.as_str().unwrap())
        .collect();
    let note = notes
        .iter()
        .find(|n| n.contains("longer than"))
        .unwrap_or_else(|| panic!("no 'longer than' note: {notes:?}"));
    assert!(
        note.contains("2.000–24.000 s") && note.contains("longer than 10 s"),
        "{note}"
    );
    assert!(
        note.contains(&format!("{t0:.3}–{t1:.3} s")),
        "the note names the stretch analysed {t0:.3}–{t1:.3}: {note}"
    );
    assert_eq!(v["class"], "psk", "{v:#}");
    // Text: "(auto)" right after the time span, and the note.
    let text = ok(&["classify", &f, "--t", "2:24", "--max-segment", "10"]);
    let sel = text
        .lines()
        .find(|l| l.starts_with("Selection:"))
        .unwrap_or_else(|| panic!("{text}"));
    assert!(
        sel.starts_with(&format!("Selection: {t0:.3}–{t1:.3} s (auto), band")),
        "{sel}"
    );
    assert!(text.contains("longer than 10 s"), "{text}");
    // With the band given too, only the segment is automatic.
    let v = json(&[&f, "--t", "2:24", "--max-segment", "10", "--f", "1000:2600"]);
    assert_eq!(v["selection"]["segment_auto"], true);
    assert_eq!(v["selection"]["band_auto"], false);
    let text = ok(&[
        "classify",
        &f,
        "--t",
        "2:24",
        "--max-segment",
        "10",
        "--f",
        "1000:2600",
    ]);
    let sel = text.lines().find(|l| l.starts_with("Selection:")).unwrap();
    assert_eq!(sel.matches("(auto)").count(), 1, "{sel}");
    assert!(sel.contains("s (auto), band 1000.00–2600.00 Hz"), "{sel}");
}

/// A `--t` within the cap (also exactly at it) is analysed as given: no "(auto)", no note.
#[test]
fn t_within_the_cap_is_kept() {
    let d = Dir::new("keep");
    let f = d.file("p.wav");
    gen_wav(
        "psk --order 2 --sr 8000 --freq 1800 --baud 600 --pulse rrc --dur 14 --snr 20",
        &f,
    );
    for (t, max) in [("2:12", "10"), ("2:11", "10"), ("1:13", "30")] {
        let v = json(&[&f, "--t", t, "--max-segment", max, "--f", "1000:2600"]);
        let s = &v["selection"];
        assert_eq!(s["segment_auto"], false, "{t}: {s:#}");
        let (a, b) = t.split_once(':').unwrap();
        let (a, b): (f64, f64) = (a.parse().unwrap(), b.parse().unwrap());
        let (t0, t1) = pair(&s["time_s"]);
        assert!((t0 - a).abs() < 1e-3 && (t1 - b).abs() < 1e-3, "{t}: {s:#}");
        assert!(
            !s["notes"]
                .as_array()
                .unwrap()
                .iter()
                .any(|n| n.as_str().unwrap().contains("longer than")),
            "{t}: {s:#}"
        );
        let text = ok(&[
            "classify",
            &f,
            "--t",
            t,
            "--max-segment",
            max,
            "--f",
            "1000:2600",
        ]);
        assert!(!text.contains("(auto)"), "{t}: {text}");
    }
}

/// `--max-segment` below one second: a `--t` longer than it is cut too (the documented
/// rule "a --t longer than --max-segment is cut").
#[test]
fn sub_second_max_segment_cuts_t() {
    let d = Dir::new("subsec");
    let f = d.file("p.wav");
    gen_wav(
        "psk --order 2 --sr 8000 --freq 1800 --baud 600 --pulse rrc --dur 4 --snr 20",
        &f,
    );
    let v = json(&[&f, "--t", "1:1.8", "--max-segment", "0.5"]);
    let s = &v["selection"];
    let (t0, t1) = pair(&s["time_s"]);
    assert!(
        t1 - t0 <= 0.55,
        "a 0.8 s --t with --max-segment 0.5 analysed {:.3} s: {s:#}",
        t1 - t0
    );
    assert_eq!(s["segment_auto"], true, "{s:#}");
}

/// Noise only is an answer (exit 0): noise, noise-like or unknown, and no class above the
/// guess cap.
#[test]
fn noise_only_is_an_answer() {
    let d = Dir::new("noise");
    // One file: I/Q noise at 48 kHz (real noise at 8000 / 48000 Hz is classified in
    // `slow_k_classify_golden.rs` and `k_smoke.rs`).
    for (i, spec) in ["noise --sr 48000 --dur 4 --seed 3 --complex"]
        .iter()
        .enumerate()
    {
        let f = d.file(&format!("n{i}.wav"));
        gen_wav(spec, &f);
        let v = json(&[&f]);
        check_shape(&v);
        let c = v["class"].as_str().unwrap();
        assert!(
            ["noise", "noise_like", "unknown"].contains(&c),
            "{spec}: {v:#}"
        );
        for r in v["ranked"].as_array().unwrap() {
            if !["noise", "noise_like", "unknown"].contains(&r["class"].as_str().unwrap()) {
                assert!(
                    r["confidence"].as_f64().unwrap() <= 0.45 + 1e-9,
                    "{spec}: {r:#}"
                );
            }
        }
        assert!(v["params"]["br"].is_null(), "{spec}: {v:#}");
    }
}

/// The 256-sample limit: 256 samples classify, 255 fail with exit 1; a `--t` shorter than 256
/// samples in a long file fails too.
#[test]
fn very_short_input() {
    let d = Dir::new("short");
    let f256 = d.file("t256.wav");
    gen_wav("tone --sr 8000 --dur 0.032 --freq 1000 --snr 20", &f256);
    let v = json(&[&f256]);
    check_shape(&v);
    assert_eq!(v["selection"]["range"][1].as_f64(), Some(256.0), "{v:#}");
    assert!(
        v["warnings"].as_array().is_some_and(|w| !w.is_empty()),
        "a 32 ms fragment deserves a warning: {v:#}"
    );
    let f255 = d.file("t255.wav");
    gen_wav("tone --sr 8000 --dur 0.031875 --freq 1000 --snr 20", &f255);
    let o = sa(&["classify", &f255]);
    assert_eq!(o.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&o.stderr).contains("too short"));
    let long = d.file("long.wav");
    gen_wav("tone --sr 8000 --dur 3 --freq 1000 --snr 20", &long);
    let o = sa(&["classify", &long, "--t", "1:1.03"]);
    assert_eq!(o.status.code(), Some(1), "240 samples");
    assert!(String::from_utf8_lossy(&o.stderr).contains("too short"));
    // A --t touching the end of the file, and one running past it (clamped).
    let v = json(&[&long, "--t", "2:3"]);
    assert_eq!(v["selection"]["range"][1].as_f64(), Some(24000.0));
    assert_eq!(v["selection"]["segment_auto"], false);
    let v = json(&[&long, "--t", "2:99"]);
    assert_eq!(v["selection"]["range"][1].as_f64(), Some(24000.0));
    assert_eq!(v["class"], "cw", "{v:#}");
    // A --t before the start (negative) is clamped at 0.
    let v = json(&[&long, "--t", "-5:1"]);
    assert_eq!(v["selection"]["range"][0].as_f64(), Some(0.0));
}

/// All samples non-finite: exit 1 (K-3). Some non-finite samples: counted, a warning.
#[test]
fn non_finite_data() {
    let d = Dir::new("nan");
    let f = d.file("nan_8000.f32");
    let mut bytes = Vec::new();
    for _ in 0..8000 {
        bytes.extend_from_slice(&f32::NAN.to_le_bytes());
    }
    std::fs::write(&f, &bytes).unwrap();
    let o = sa(&["classify", &f, "--raw", "--type", "f32", "--raw-sr", "8000"]);
    assert_eq!(
        o.status.code(),
        Some(1),
        "{}",
        String::from_utf8_lossy(&o.stdout)
    );
    // A tone with a few NaN.
    let g = d.file("part_8000.f32");
    let mut bytes = Vec::new();
    for i in 0..16000 {
        let x = if i % 1000 == 7 {
            f32::NAN
        } else {
            (0.5 * (std::f64::consts::TAU * 1000.0 * i as f64 / 8000.0).sin()) as f32
        };
        bytes.extend_from_slice(&x.to_le_bytes());
    }
    std::fs::write(&g, &bytes).unwrap();
    let v = json(&[&g, "--raw", "--type", "f32", "--raw-sr", "8000"]);
    check_shape(&v);
    assert!(
        v["features"]["nonfinite"].as_u64().is_some_and(|n| n > 0),
        "{v:#}"
    );
    assert!(
        v["warnings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|w| w.as_str().unwrap().contains("non-finite")),
        "{v:#}"
    );
}

/// Digital silence through the CLI: valid JSON (NaN features as null), exit 0.
#[test]
fn digital_silence_json() {
    let d = Dir::new("silence");
    let f = d.file("z_8000.f32");
    std::fs::write(&f, vec![0u8; 4 * 16000]).unwrap();
    let v = json(&[&f, "--raw", "--type", "f32", "--raw-sr", "8000"]);
    check_shape(&v);
    assert!(v["features"]["kurtosis"].is_null(), "{v:#}");
    assert!(
        ["noise", "unknown"].contains(&v["class"].as_str().unwrap()),
        "{v:#}"
    );
}

/// The source file is never modified.
#[test]
fn source_file_untouched() {
    let d = Dir::new("ro");
    let f = d.file("p.wav");
    gen_wav(
        "fsk --levels 2 --sr 8000 --freq 1500 --baud 75 --shift 170 --dur 4 --snr 15",
        &f,
    );
    let before = std::fs::read(&f).unwrap();
    let m0 = std::fs::metadata(&f).unwrap().modified().unwrap();
    ok(&["classify", &f]);
    ok(&["classify", &f, "--json", "--t", "0:3", "--f", "1200:1800"]);
    assert_eq!(std::fs::read(&f).unwrap(), before);
    assert_eq!(std::fs::metadata(&f).unwrap().modified().unwrap(), m0);
    let names: Vec<_> = std::fs::read_dir(&d.0).unwrap().collect();
    assert_eq!(names.len(), 1, "no side files: {names:?}");
}

/// Bad arguments fail with exit 1 or a usage error, never a panic.
#[test]
fn bad_arguments_fail_cleanly() {
    let d = Dir::new("bad");
    let f = d.file("p.wav");
    gen_wav("tone --sr 8000 --dur 2 --freq 1000", &f);
    for args in [
        vec!["classify", &f, "--max-segment", "-3"],
        vec!["classify", &f, "--max-segment", "nan"],
        vec!["classify", &f, "--t", "abc"],
        vec!["classify", &f, "--f", "1:2:3"],
    ] {
        let o = sa(&args);
        assert!(!o.status.success(), "{args:?}");
        let err = String::from_utf8_lossy(&o.stderr);
        assert!(!err.contains("panicked"), "{args:?}: {err}");
    }
    // A band outside the Nyquist range: an error or a report, never a panic.
    let o = sa(&["classify", &f, "--f", "5000:6000"]);
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(!err.contains("panicked"), "{err}");
    assert!(matches!(o.status.code(), Some(0 | 1)), "{err}");
}
