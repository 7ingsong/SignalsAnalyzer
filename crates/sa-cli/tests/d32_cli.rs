//! D-32: consistent exit codes of every `--json` command on failure, Count freqs marker
//! snapping through the CLI, the adaptive AOF quality, and `sa count-freqs --from-aof`.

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

fn json(args: &[&str]) -> serde_json::Value {
    serde_json::from_str(&ok(args)).expect("json")
}

/// The command fails (non-zero exit, a message on stderr); JSON printed on stdout, if any,
/// does not claim success.
fn fails(args: &[&str]) -> String {
    let o = sa(args);
    let err = String::from_utf8_lossy(&o.stderr).to_string();
    let out = String::from_utf8_lossy(&o.stdout).to_string();
    assert!(!o.status.success(), "{args:?} exited 0: {out}");
    assert_eq!(o.status.code(), Some(1), "{args:?}: {err}");
    assert!(err.contains("Error"), "{args:?}: {err}");
    if let Ok(v) = serde_json::from_str::<serde_json::Value>(&out) {
        assert_ne!(v["ok"], true, "{args:?}: {v}");
    }
    err
}

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-d32-cli-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn p(d: &Path, n: &str) -> String {
    d.join(n).to_str().unwrap().to_string()
}

/// 8-MFSK, 100 Bd, tones 1650…2350 Hz (spacing 100 Hz) and its phase-detector output.
fn mfsk8(d: &Path) -> (String, String) {
    let (w, pdf) = (p(d, "m8.wav"), p(d, "m8_pd.wav"));
    ok(&[
        "gen", "fsk", "--sr", "8000", "--freq", "2000", "--baud", "100", "--levels", "8",
        "--shift", "100", "--dur", "8", "--snr", "25", "--format", "f32", "-o", &w,
    ]);
    ok(&[
        "op",
        "phase-detector",
        &w,
        "--f",
        "1500:2500",
        "br=100",
        "-o",
        &pdf,
    ]);
    (w, pdf)
}

/// Every command with `--json` exits 1 on a failure, as without `--json` (D-32: Count freqs
/// printed `"ok": false` and exited 0).
#[test]
fn json_commands_exit_non_zero_on_failure() {
    let d = dir("exit");
    let (w, pdf) = mfsk8(&d);
    let missing = p(&d, "missing.wav");
    let bits = p(&d, "b.txt");
    std::fs::write(&bits, "0101100111000110").unwrap();
    // Count freqs: the failure of the analysis itself, text and JSON alike.
    for fmt in [&[][..], &["--json"][..], &["--format", "json"][..]] {
        let mut args = vec!["count-freqs", &pdf, "--lo", "1700", "--hi", "1700"];
        args.extend_from_slice(fmt);
        let e = fails(&args);
        assert!(e.contains("too close"), "{e}");
    }
    let o = sa(&[
        "count-freqs",
        &pdf,
        "--lo",
        "1600",
        "--hi",
        "2350",
        "--json",
    ]);
    let v: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(o.status.code(), Some(1));
    assert_eq!(v["ok"], false);
    assert!(
        v["error"].as_str().unwrap().contains("not on a line"),
        "{v}"
    );
    assert_eq!(v["markers_given"][0], 1600.0);
    // Every other --json command: a failure after the arguments were parsed.
    let cases: Vec<Vec<&str>> = vec![
        vec!["measure", "freq", &missing, "--json"],
        vec!["measure", "adp", &missing, "--json"],
        vec!["measure", "spectrum", &missing, "--json"],
        vec!["measure", "freq", &w, "--f", "5000:6000", "--json"],
        vec!["harmonics", &missing, "--json"],
        vec!["demod", "psk", &w, "--br", "100", "--json"],
        vec!["demod", "fsk2", &pdf, "--br", "100", "--json"],
        vec![
            "demod", "mfsk", &pdf, "--br", "100", "--lo", "1650", "--json",
        ],
        vec!["aof", &w, "--f", "5000:6000", "--json"],
        vec![
            "aof",
            &w,
            "--f",
            "1500:2500",
            "--min-quality",
            "2",
            "--json",
        ],
        vec![
            "count-freqs",
            &pdf,
            "--from-aof",
            "--f",
            "1500:2500",
            "--json",
        ],
        vec!["count-freqs", &missing, "--lo", "1", "--hi", "2", "--json"],
        vec!["fsk-params", &w, "--br", "100", "--json"],
        vec!["bits", "search", &bits, "--json"],
        vec!["bits", "view", &missing, "--json"],
        vec!["ofdm", "find-ct", &missing, "--json"],
        vec!["ofdm", "adp", &w, "--json"],
        vec!["ofdm", "k-list", &missing, "--br", "50", "--json"],
        vec!["ofdm", "calc", "--shift", "50", "--json"],
        vec!["ofdm", "channels", &w, "--json"],
        vec!["ofdm", "pseudo", &missing, "--json"],
        vec!["session", "info", &missing, "--json"],
    ];
    for c in &cases {
        let e = fails(c);
        println!("{c:?}: {}", e.trim());
    }
}

/// Count freqs snaps markers a few Hz off the lines and reports the snapped values (text and
/// JSON); a marker far from every line fails with the marker, its value and the nearest line.
#[test]
fn count_freqs_snaps_markers() {
    let d = dir("snap");
    let (_, pdf) = mfsk8(&d);
    let exact = json(&[
        "count-freqs",
        &pdf,
        "--lo",
        "1650",
        "--hi",
        "2350",
        "--json",
    ]);
    assert_eq!(exact["grid"], 8, "{exact}");
    // 7 Hz off each extreme line (7 % of the spacing).
    let v = json(&[
        "count-freqs",
        &pdf,
        "--lo",
        "1643",
        "--hi",
        "2357",
        "--json",
    ]);
    assert_eq!(v["ok"], true);
    assert_eq!(v["grid"], 8, "{v}");
    assert_eq!(v["markers_given"], serde_json::json!([1643.0, 2357.0]));
    for k in 0..2 {
        let s = v["markers"][k].as_f64().unwrap();
        let e = exact["markers"][k].as_f64().unwrap();
        assert!((s - e).abs() < 1.0, "{v}");
    }
    let t = ok(&["count-freqs", &pdf, "--lo", "1643", "--hi", "2357"]);
    assert!(t.contains("grid of 8 frequencies"), "{t}");
    assert!(t.contains("markers snapped to the lines"), "{t}");
    assert!(t.contains("(given 1643.0000 / 2357.0000)"), "{t}");
    // Half a step below the lowest line.
    let e = fails(&["count-freqs", &pdf, "--lo", "1600", "--hi", "2350"]);
    assert!(e.contains("marker 1 (1600.00)"), "{e}");
    assert!(e.contains("nearest line 16"), "{e}");
}

/// `sa aof`: the adaptive quality is the default and is reported; `--min-quality` is fixed.
#[test]
fn aof_reports_the_quality_used() {
    let d = dir("aof");
    let (w, _) = mfsk8(&d);
    let v = json(&["aof", &w, "--f", "1500:2500", "--br", "100", "--json"]);
    assert_eq!(v["auto_quality"], true, "{v}");
    assert_eq!(v["min_quality"], 0.8);
    assert_eq!(v["quality"]["requested"], 0.8);
    assert_eq!(v["tones"]["grid"]["n"], 8, "{v}");
    let f = json(&[
        "aof",
        &w,
        "--f",
        "1500:2500",
        "--br",
        "100",
        "--min-quality",
        "0.95",
        "--json",
    ]);
    assert_eq!(f["auto_quality"], false);
    assert_eq!(f["min_quality"], 0.95);
    let t = ok(&["aof", &w, "--f", "1500:2500", "--br", "100"]);
    assert!(t.contains("Quality: q ≥ 0.80 (auto;"), "{t}");
}

/// `sa count-freqs --from-aof`: AOF → extreme tones → phase detector → Count freqs, one report.
#[test]
fn count_freqs_from_aof() {
    let d = dir("from-aof");
    let (w, pdf) = mfsk8(&d);
    let t = ok(&[
        "count-freqs",
        &w,
        "--from-aof",
        "--f",
        "1500:2500",
        "--br",
        "100",
    ]);
    println!("{t}");
    assert!(t.contains("Histogram: 8 frequencies, spacing 100.0"), "{t}");
    assert!(
        t.contains("Phase detector 1500.00–2500.00 Hz, Br 100.000 Bd → LPF"),
        "{t}"
    );
    assert!(t.contains("Markers from AOF's extreme tones: 16"), "{t}");
    assert!(t.contains("Count freqs: grid of 8 frequencies"), "{t}");
    let v = json(&[
        "count-freqs",
        &w,
        "--from-aof",
        "--f",
        "1500:2500",
        "--br",
        "100",
        "--json",
    ]);
    assert_eq!(v["ok"], true);
    assert_eq!(v["aof"]["tones"]["grid"]["n"], 8, "{v}");
    assert_eq!(v["count_freqs"]["grid"], 8, "{v}");
    let step = v["count_freqs"]["step"].as_f64().unwrap();
    assert!((step - 100.0).abs() < 0.5, "{step}");
    assert_eq!(v["phase_detector"]["br"], 100.0);
    // Without Br (none in the file): the LPF from an upper bound of Br, AOF's minimum element
    // (measured again with a shorter block when the default 2 ms block limits it).
    let t = ok(&["count-freqs", &w, "--from-aof", "--f", "1500:2500"]);
    assert!(t.contains("Br ≤ "), "{t}");
    assert!(t.contains("(AOF minimum element, L "), "{t}");
    assert!(t.contains("grid of 8 frequencies"), "{t}");
    let v = json(&[
        "count-freqs",
        &w,
        "--from-aof",
        "--f",
        "1500:2500",
        "--json",
    ]);
    let ub = v["phase_detector"]["lpf_br_upper_bound"].as_f64().unwrap();
    // 100 Bd: the bound is above Br but not by the 2 ms block's ≈ 400 Bd.
    assert!((95.0..200.0).contains(&ub), "{v}");
    assert_eq!(v["phase_detector"]["br"], serde_json::Value::Null);
    // FSK-2: two tones are no grid.
    let f2 = p(&d, "f2.wav");
    ok(&[
        "gen", "fsk", "--sr", "8000", "--freq", "1800", "--baud", "100", "--levels", "2",
        "--shift", "300", "--dur", "6", "--snr", "25", "--format", "f32", "-o", &f2,
    ]);
    let t = ok(&["count-freqs", &f2, "--from-aof", "--f", "1500:2100"]);
    assert!(t.contains("FSK-2, shift 30"), "{t}");
    assert!(!t.contains("Count freqs: grid"), "{t}");
    let v = json(&[
        "count-freqs",
        &f2,
        "--from-aof",
        "--f",
        "1500:2100",
        "--json",
    ]);
    assert_eq!(v["ok"], true);
    assert!(
        (v["fsk2"]["shift"].as_f64().unwrap() - 300.0).abs() < 2.0,
        "{v}"
    );
    assert_eq!(v["count_freqs"], serde_json::Value::Null);
    // CSV: the grid table.
    let c = ok(&[
        "count-freqs",
        &w,
        "--from-aof",
        "--f",
        "1500:2500",
        "--br",
        "100",
        "--format",
        "csv",
    ]);
    assert_eq!(c.lines().count(), 9, "{c}");
    // Misuse: a phase-detector output, no band, markers together with --from-aof.
    let e = fails(&["count-freqs", &pdf, "--from-aof", "--f", "1500:2500"]);
    assert!(e.contains("already a phase-detector output"), "{e}");
    let o = sa(&["count-freqs", &w, "--from-aof"]);
    assert!(!o.status.success());
    let o = sa(&[
        "count-freqs",
        &w,
        "--from-aof",
        "--f",
        "1500:2500",
        "--lo",
        "1650",
    ]);
    assert!(!o.status.success());
    let o = sa(&["count-freqs", &pdf]);
    assert!(!o.status.success());
}
