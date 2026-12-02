//! M7 E-4: `sa … --format csv` prints the result tables the app's "Export CSV…" writes
//! (`sa_analysis::export`): a header row, `.` decimal point, numbers that read back exactly to
//! the JSON values. One scheme on every command that prints a table.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use sa_analysis::export::Table;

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

fn csv(args: &[&str]) -> Table {
    let text = ok(args);
    assert!(text.ends_with('\n'), "{text}");
    let t = Table::from_csv(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    // Same bytes back (the CSV is canonical).
    assert_eq!(t.to_csv(), text);
    t
}

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-m7a-csv-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn p(d: &Path, n: &str) -> String {
    d.join(n).to_str().unwrap().to_string()
}

#[test]
fn measure_tables_match_json() {
    let d = dir("measure");
    let w = p(&d, "q.wav");
    ok(&[
        "gen",
        "qpsk",
        "--sr",
        "8000",
        "--freq",
        "1800",
        "--baud",
        "600",
        "--dur",
        "4",
        "--snr",
        "30",
        "--add-tone",
        "3000:0.2",
        "--format",
        "f32",
        "-o",
        &w,
    ]);
    // Measurement of Freq: one row, the same number as --json.
    let f = csv(&["measure", "freq", &w, "--f", "2900:3100", "--format", "csv"]);
    let j = json(&[
        "measure",
        "freq",
        &w,
        "--f",
        "2900:3100",
        "--format",
        "json",
    ]);
    assert_eq!(f.rows.len(), 1);
    assert_eq!(f.num(0, "freq_hz"), j["line"]["freq"].as_f64());
    assert!((f.num(0, "freq_hz").unwrap() - 3000.0).abs() < 0.01);
    // ADP: the candidates, best first, with the best one marked.
    let a = csv(&["measure", "adp", &w, "--f", "1200:2400", "--format", "csv"]);
    let j = json(&["measure", "adp", &w, "--f", "1200:2400", "--json"]);
    let cands = j["candidates"].as_array().unwrap();
    assert_eq!(a.rows.len(), cands.len());
    assert_eq!(a.num(0, "br_bd"), cands[0]["br"].as_f64());
    assert_eq!(a.get(0, "best"), Some("1"));
    assert!((a.num(0, "br_bd").unwrap() - 600.0).abs() < 0.5);
    // Spectrum peaks; --csv FILE still writes the whole spectrum.
    let s = p(&d, "s.csv");
    let pk = csv(&[
        "measure", "spectrum", &w, "--peaks", "3", "--format", "csv", "--csv", &s,
    ]);
    assert_eq!(pk.header[..3], ["rank", "freq_hz", "level_db"]);
    assert!(pk.rows.len() <= 3 && !pk.rows.is_empty());
    assert!(
        (0..pk.rows.len()).any(|i| (pk.num(i, "freq_hz").unwrap() - 3000.0).abs() < 2.0),
        "{}",
        pk.to_csv()
    );
    let full = std::fs::read_to_string(&s).unwrap();
    assert!(full.starts_with("freq_hz,level_db\n"));
}

#[test]
fn aof_and_count_freqs_tables() {
    let d = dir("fsk");
    let w = p(&d, "f.wav");
    ok(&[
        "gen", "fsk", "--sr", "8000", "--freq", "1700", "--baud", "100", "--levels", "4",
        "--shift", "200", "--dur", "4", "--snr", "25", "--format", "f32", "-o", &w,
    ]);
    let args = [
        "aof",
        &w,
        "--f",
        "1200:2200",
        "--t",
        "0.5:3.5",
        "--br",
        "100",
    ];
    let pts = csv(&[&args[..], &["--format", "csv"]].concat());
    assert_eq!(pts.header, ["t_s", "f_hz", "q", "good"]);
    assert!(pts.rows.len() > 100);
    let tones = csv(&[&args[..], &["--format", "csv", "--table", "tones"]].concat());
    let j = json(&[&args[..], &["--json"]].concat());
    let jt = j["tones"]["tones"].as_array().unwrap();
    assert_eq!(tones.rows.len(), jt.len());
    assert_eq!(tones.num(0, "tone_hz"), jt[0].as_f64());
    let hist = csv(&[&args[..], &["--format", "csv", "--table", "histogram"]].concat());
    assert_eq!(hist.header, ["f_lo_hz", "f_hi_hz", "f_hz", "count"]);
    // The --csv points file is the same table.
    let file = p(&d, "pts.csv");
    ok(&[&args[..], &["--csv", &file]].concat());
    assert_eq!(std::fs::read_to_string(&file).unwrap(), pts.to_csv());
    // Count freqs on the phase detector's output: the grid, one row per line.
    let pd = p(&d, "pd.wav");
    ok(&[
        "op",
        "phase-detector",
        &w,
        "--f",
        "1200:2200",
        "br=100",
        "-o",
        &pd,
    ]);
    let g = csv(&[
        "count-freqs",
        &pd,
        "--lo",
        "1400",
        "--hi",
        "2000",
        "--t",
        "0.5:3.5",
        "--format",
        "csv",
    ]);
    let j = json(&[
        "count-freqs",
        &pd,
        "--lo",
        "1400",
        "--hi",
        "2000",
        "--t",
        "0.5:3.5",
        "--json",
    ]);
    let n = j["grid"].as_u64().unwrap() as usize;
    assert_eq!(g.rows.len(), n);
    assert_eq!(g.num(0, "grid_n"), Some(n as f64));
    assert!(g.col("line_hz").is_some(), "Hz scale from the metadata");
    assert_eq!(g.num(0, "step_hz"), j["step"].as_f64());
}

#[test]
fn ofdm_tables_and_unsupported_csv() {
    let d = dir("ofdm");
    let w = p(&d, "o.wav");
    ok(&[
        "gen", "ofdm", "--preset", "windrm", "--sr", "8000", "--dur", "8", "--snr", "30",
        "--format", "f32", "-o", &w,
    ]);
    let ct = csv(&[
        "ofdm", "find-ct", &w, "--f", "200:2900", "--top", "5", "--format", "csv",
    ]);
    let j = json(&["ofdm", "find-ct", &w, "--f", "200:2900", "--format", "json"]);
    let c0 = &j["candidates"][0];
    assert!(!ct.rows.is_empty() && ct.rows.len() <= 5);
    assert_eq!(ct.num(0, "lu"), c0["lu"].as_f64());
    assert_eq!(ct.num(0, "lg"), c0["lg"].as_f64());
    assert_eq!(ct.num(0, "am"), c0["am"].as_f64());
    let (lu, lg) = (c0["lu"].to_string(), c0["lg"].to_string());
    let ch = csv(&[
        "ofdm", "channels", &w, "--f", "200:2900", "--lu", &lu, "--lg", &lg, "--format", "csv",
    ]);
    assert_eq!(ch.header[..3], ["bin", "freq_hz", "level_db"]);
    assert!(ch.rows.len() > 10, "{}", ch.to_csv());
    // Commands without a table refuse CSV with a clear message.
    let o = sa(&["ofdm", "pseudo", &w, "--f", "200:2900", "--format", "csv"]);
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("find-ct"));
}

/// G-2: `--csv` / `--matrix` files never overwrite the source; the command fails before
/// writing and the source keeps its bytes.
#[test]
fn csv_outputs_never_overwrite_the_source() {
    let d = dir("g2");
    let w = p(&d, "f.wav");
    ok(&[
        "gen", "fsk", "--sr", "8000", "--freq", "1700", "--baud", "100", "--levels", "2",
        "--shift", "200", "--dur", "2", "--format", "f32", "-o", &w,
    ]);
    let before = std::fs::read(&w).unwrap();
    // The same file through another spelling of the path.
    let alias = d.join(".").join("f.wav");
    let alias = alias.to_str().unwrap();
    for args in [
        vec!["aof", &w, "--f", "1400:2000", "--csv", &w],
        vec!["measure", "spectrum", &w, "--csv", alias],
    ] {
        let o = sa(&args);
        assert!(!o.status.success(), "{args:?}");
        assert!(
            String::from_utf8_lossy(&o.stderr).contains("refusing to overwrite"),
            "{args:?}"
        );
        assert_eq!(std::fs::read(&w).unwrap(), before, "{args:?}");
    }
    let o = p(&d, "o.wav");
    ok(&[
        "gen", "ofdm", "--preset", "windrm", "--sr", "8000", "--dur", "3", "--format", "f32", "-o",
        &o,
    ]);
    let before = std::fs::read(&o).unwrap();
    let r = sa(&[
        "ofdm", "channels", &o, "--lu", "171", "--lg", "42", "--matrix", &o,
    ]);
    assert!(!r.status.success());
    assert!(String::from_utf8_lossy(&r.stderr).contains("refusing to overwrite"));
    assert_eq!(std::fs::read(&o).unwrap(), before);
}
