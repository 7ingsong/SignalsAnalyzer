//! T-25 `sa multitone` and `sa gen multitone` end to end (all inputs from `sa gen`): the text
//! report with both histograms, `--json` (tone histogram included, #31), `--matrix` CSV
//! (on/off and levels), the output guard, bad options, and noise.

use std::path::{Path, PathBuf};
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

fn fails(args: &[&str]) -> String {
    let o = sa(args);
    assert!(!o.status.success(), "{args:?} should fail");
    String::from_utf8_lossy(&o.stderr).into_owned()
}

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-t25-cli-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn p(d: &Path, n: &str) -> String {
    d.join(n).to_str().unwrap().to_string()
}

/// 66 positions from 420 Hz at 11025/234 Bd, 6…9 on per symbol, 25 dB.
fn gen_grid(d: &Path) -> String {
    let f = p(d, "mt.wav");
    ok(&[
        "gen",
        "multitone",
        "--sr",
        "11025",
        "--freq",
        "420",
        "--baud",
        &(11025.0 / 234.0).to_string(),
        "--tones",
        "66",
        "--active",
        "6:9",
        "--dur",
        "6",
        "--snr",
        "25",
        "--format",
        "f32",
        "-o",
        &f,
    ]);
    f
}

#[test]
fn text_json_and_matrix() {
    let d = dir("main");
    let f = gen_grid(&d);
    let txt = ok(&["multitone", &f]);
    assert!(
        txt.contains("Verdict: Parallel multitone grid (confident)"),
        "{txt}"
    );
    assert!(txt.contains("Tone histogram"), "{txt}");
    assert!(txt.contains("Tones per symbol"), "{txt}");
    // JSON: T, Br, N, the tone histogram.
    let v: serde_json::Value = serde_json::from_str(&ok(&["multitone", &f, "--json"])).unwrap();
    let br = v["br"].as_f64().unwrap();
    assert!((br / (11025.0 / 234.0) - 1.0).abs() < 2e-4, "Br {br}");
    assert_eq!(v["positions"].as_u64(), Some(66));
    assert_eq!(v["confident"].as_bool(), Some(true));
    let freqs = v["tone_freqs"].as_array().unwrap();
    let counts = v["tone_counts"].as_array().unwrap();
    assert_eq!(freqs.len(), counts.len());
    assert!(
        (freqs[0].as_f64().unwrap() - 420.0).abs() < 1.0,
        "{}",
        freqs[0]
    );
    let k_med = v["k_median"].as_u64().unwrap();
    assert!((6..=9).contains(&k_med), "{k_med}");
    assert_eq!(v["verdict"].as_str(), Some("grid"));
    // Matrix CSV: header symbol,time_s,<freqs>; 1/0 cells; 6…9 ones per row mostly.
    let m = p(&d, "m.csv");
    ok(&["multitone", &f, "--matrix", &m]);
    let csv = std::fs::read_to_string(&m).unwrap();
    let mut lines = csv.lines();
    let head = lines.next().unwrap();
    assert!(head.starts_with("symbol,time_s,"), "{head}");
    assert_eq!(head.split(',').count(), 2 + freqs.len());
    let rows: Vec<&str> = lines.collect();
    assert!(rows.len() > 250, "{}", rows.len());
    let good = rows
        .iter()
        .filter(|r| {
            let ones = r.split(',').skip(2).filter(|c| c.trim() == "1").count();
            (6..=9).contains(&ones)
        })
        .count();
    assert!(
        good as f64 >= 0.98 * rows.len() as f64,
        "{good} of {}",
        rows.len()
    );
    // Levels: dB numbers.
    let ml = p(&d, "l.csv");
    ok(&["multitone", &f, "--matrix", &ml, "--levels"]);
    let csv = std::fs::read_to_string(&ml).unwrap();
    let row = csv.lines().nth(1).unwrap();
    assert!(
        row.split(',')
            .skip(2)
            .all(|c| c.trim().parse::<f64>().is_ok_and(|x| x < 20.0)),
        "{row}"
    );
    // The output guard: the matrix may not overwrite the input.
    let e = fails(&["multitone", &f, "--matrix", &f]);
    assert!(!e.is_empty());
    assert!(std::fs::metadata(&f).unwrap().len() > 1000);
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn ranges_selection_and_errors() {
    let d = dir("ranges");
    let f = gen_grid(&d);
    // V × H selection and a Br range.
    let v: serde_json::Value = serde_json::from_str(&ok(&[
        "multitone",
        &f,
        "--t",
        "1:5",
        "--f",
        "380:3560",
        "--br-min",
        "30",
        "--br-max",
        "80",
        "--json",
    ]))
    .unwrap();
    assert!((v["br"].as_f64().unwrap() / (11025.0 / 234.0) - 1.0).abs() < 5e-4);
    assert_eq!(v["band_auto"].as_bool(), Some(false));
    // A T range in ms works too.
    let txt = ok(&["multitone", &f, "--t-min", "10", "--t-max", "40"]);
    assert!(txt.contains("Parallel multitone grid"), "{txt}");
    // Bad ranges and conflicting options.
    fails(&["multitone", &f, "--t-min", "40", "--t-max", "10"]);
    fails(&["multitone", &f, "--br-min", "30", "--t-max", "40"]);
    fails(&["multitone", &f, "--levels"]);
    fails(&["multitone", &f, "--t", "100:200"]);
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn noise_is_not_a_grid() {
    let d = dir("noise");
    let f = p(&d, "n.wav");
    ok(&["gen", "noise", "--sr", "8000", "--dur", "4", "-o", &f]);
    let v: serde_json::Value = serde_json::from_str(&ok(&["multitone", &f, "--json"])).unwrap();
    assert_eq!(v["confident"].as_bool(), Some(false));
    assert_ne!(v["verdict"].as_str(), Some("grid"));
    let _ = std::fs::remove_dir_all(&d);
}
