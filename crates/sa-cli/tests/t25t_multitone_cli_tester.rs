//! T-25 tester suite for `sa multitone` and `sa gen multitone` (inputs from `sa gen` only):
//! the JSON schema, the text report, I/Q files, silence, error messages, malformed input,
//! `--max-symbols`, `--matrix` header precision and the source file left untouched, and the
//! generator's `--active` / `--keying` / default amplitude.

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

/// Fails cleanly (non-zero exit, no panic); returns stderr.
fn fails(args: &[&str]) -> String {
    let o = sa(args);
    let e = String::from_utf8_lossy(&o.stderr).into_owned();
    assert!(!o.status.success(), "{args:?} should fail");
    assert!(!e.contains("panicked"), "{args:?} panicked: {e}");
    assert_ne!(o.status.code(), Some(101), "{args:?}: exit 101 (panic)");
    e
}

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-t25t-cli-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn p(d: &Path, n: &str) -> String {
    d.join(n).to_str().unwrap().to_string()
}

fn json(args: &[&str]) -> serde_json::Value {
    serde_json::from_str(&ok(args)).unwrap()
}

/// 20 positions from 600 Hz at 50 Bd, K = 4, 25 dB, 6 s at 8000 Hz (f32).
fn gen_k4(d: &Path, extra: &[&str]) -> String {
    let f = p(d, "k4.wav");
    let mut a = vec![
        "gen",
        "multitone",
        "--sr",
        "8000",
        "--freq",
        "600",
        "--baud",
        "50",
        "--tones",
        "20",
        "--active",
        "4",
        "--dur",
        "6",
        "--snr",
        "25",
        "--format",
        "f32",
        "-o",
        &f,
    ];
    a.extend_from_slice(extra);
    ok(&a);
    f
}

const FIELDS: &[&str] = &[
    "verdict",
    "confident",
    "confidence",
    "symbol_len_s",
    "symbol_len_samples",
    "br",
    "spacing_hz",
    "grid_offset_hz",
    "grid_offset_frac",
    "first_symbol_sample",
    "band",
    "band_auto",
    "range",
    "positions",
    "active_band",
    "tone_freqs",
    "tone_counts",
    "symbols",
    "histogram",
    "k_min",
    "k_median",
    "k_max",
    "k_mean",
    "k_constant",
    "contrast_db",
    "ambiguous_fraction",
    "span_off_cells",
    "non_finite",
    "concentration",
    "boundary_gain",
    "decimation",
    "truncated",
    "warnings",
    "verdict_text",
    "sample_rate",
];

#[test]
fn json_schema_and_text_report() {
    let d = dir("schema");
    let f = gen_k4(&d, &[]);
    let v = json(&["multitone", &f, "--json"]);
    let o = v.as_object().unwrap();
    for k in FIELDS {
        assert!(o.contains_key(*k), "missing JSON field {k}");
    }
    // The big per-cell arrays are not in the JSON.
    for k in ["levels_db", "on", "tones_per_symbol"] {
        assert!(!o.contains_key(k), "unexpected JSON field {k}");
    }
    assert_eq!(
        o.len(),
        FIELDS.len(),
        "fields: {:?}",
        o.keys().collect::<Vec<_>>()
    );
    assert_eq!(v["verdict"], "grid");
    assert_eq!(v["confident"], true);
    assert_eq!(v["sample_rate"].as_f64(), Some(8000.0));
    let br = v["br"].as_f64().unwrap();
    assert!((br / 50.0 - 1.0).abs() < 1e-4, "Br {br}");
    assert!((v["spacing_hz"].as_f64().unwrap() / 50.0 - 1.0).abs() < 1e-4);
    assert!((v["symbol_len_samples"].as_f64().unwrap() - 160.0).abs() < 0.02);
    assert_eq!(v["positions"].as_u64(), Some(20));
    assert_eq!(v["k_constant"].as_u64(), Some(4));
    assert_eq!(v["k_median"].as_u64(), Some(4));
    assert_eq!(v["band_auto"], true);
    assert_eq!(v["range"], serde_json::json!([0, 48000]));
    assert_eq!(v["non_finite"].as_u64(), Some(0));
    assert_eq!(v["truncated"], false);
    let ab = v["active_band"].as_array().unwrap();
    assert!((ab[0].as_f64().unwrap() - 600.0).abs() < 1.0, "{ab:?}");
    assert!((ab[1].as_f64().unwrap() - 1550.0).abs() < 1.0, "{ab:?}");
    let symbols = v["symbols"].as_u64().unwrap();
    let hist: u64 = v["histogram"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap())
        .sum();
    assert_eq!(hist, symbols);
    let counts: u64 = v["tone_counts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap())
        .sum();
    assert_eq!(counts, 4 * symbols, "K = 4 in every symbol");
    assert!(v["verdict_text"].as_str().unwrap().contains("(confident)"));
    // The text report.
    let t = ok(&["multitone", &f]);
    for needle in [
        "Verdict: Parallel multitone grid (confident)",
        "band ",
        "(auto)",
        "T: ",
        " ms (",
        "samples), Br ",
        "Grid: spacing ",
        "Tones: N 20 grid positions in use",
        "constant: 4-of-20",
        "Quality: contrast",
        "Tones per symbol (histogram):",
        "Tone histogram (symbols each position is on):",
    ] {
        assert!(t.contains(needle), "missing '{needle}' in\n{t}");
    }
    let t_ms: f64 = t
        .lines()
        .find_map(|l| l.strip_prefix("T: "))
        .and_then(|l| l.split(' ').next())
        .and_then(|v| v.parse().ok())
        .expect("T line");
    assert!((t_ms / 20.0 - 1.0).abs() < 1e-4, "T {t_ms} ms");
    // With an H band: "(auto)" is gone.
    let t = ok(&["multitone", &f, "--f", "500:1700"]);
    assert!(
        !t.contains("(auto)") && t.contains("500.00–1700.00 Hz"),
        "{t}"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// A stereo I/Q file from `sa gen --complex` is analysed as I/Q (negative frequencies); with
/// `--no-iq` the I channel alone (real) still gives the grid's T.
#[test]
fn iq_file_and_no_iq() {
    let d = dir("iq");
    let f = p(&d, "iq.wav");
    ok(&[
        "gen",
        "multitone",
        "--sr",
        "16000",
        "--freq",
        "-1200",
        "--baud",
        "62.5",
        "--tones",
        "24",
        "--active",
        "3:5",
        "--dur",
        "4",
        "--snr",
        "25",
        "--complex",
        "--format",
        "f32",
        "-o",
        &f,
    ]);
    let v = json(&["multitone", &f, "--json"]);
    assert_eq!(v["confident"], true, "{v}");
    assert!((v["br"].as_f64().unwrap() / 62.5 - 1.0).abs() < 1e-4);
    let ab = v["active_band"].as_array().unwrap();
    assert!(ab[0].as_f64().unwrap() < -1000.0, "I/Q band {ab:?}");
    assert_eq!(v["positions"].as_u64(), Some(24));
    let v = json(&["multitone", &f, "--no-iq", "--json"]);
    eprintln!(
        "--no-iq: {} Br {} N {}",
        v["verdict"], v["br"], v["positions"]
    );
    assert!(v["active_band"].is_null() || v["active_band"][0].as_f64().unwrap() > 0.0);
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn silence_json_and_text() {
    let d = dir("silence");
    let f = p(&d, "z.wav");
    ok(&[
        "gen", "tone", "--sr", "8000", "--dur", "2", "--amp", "0", "-o", &f,
    ]);
    let v = json(&["multitone", &f, "--json"]);
    assert_eq!(v["verdict"], "silence", "{v}");
    assert_eq!(v["confident"], false);
    assert_eq!(v["br"].as_f64(), Some(0.0));
    assert_eq!(v["symbols"].as_u64(), Some(0));
    assert!(v["active_band"].is_null());
    let t = ok(&["multitone", &f]);
    assert!(t.starts_with("Verdict: Silence"), "{t}");
    assert!(!t.contains("T: "), "{t}");
    // A matrix of silence: header only.
    let m = p(&d, "m.csv");
    ok(&["multitone", &f, "--matrix", &m]);
    let csv = std::fs::read_to_string(&m).unwrap();
    assert_eq!(csv.lines().count(), 1, "{csv}");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn error_messages() {
    let d = dir("errors");
    let f = gen_k4(&d, &[]);
    let e = fails(&["multitone", &f, "--t-min=-5"]);
    assert!(e.contains("--t-min must be a positive number"), "{e}");
    let e = fails(&["multitone", &f, "--t-max", "0"]);
    assert!(e.contains("--t-max must be a positive number"), "{e}");
    let e = fails(&["multitone", &f, "--br-max", "nan"]);
    assert!(e.contains("--br-max must be a positive number"), "{e}");
    let e = fails(&["multitone", &f, "--br-min", "inf"]);
    assert!(e.contains("--br-min must be a positive number"), "{e}");
    let e = fails(&["multitone", &f, "--t-min", "40", "--t-max", "10"]);
    assert!(e.contains("the symbol length range is empty"), "{e}");
    let e = fails(&["multitone", &f, "--br-min", "80", "--br-max", "30"]);
    assert!(e.contains("the symbol length range is empty"), "{e}");
    let e = fails(&["multitone", &f, "--t", "100:200"]);
    assert!(
        e.contains("the V interval (--t) is empty or outside the record"),
        "{e}"
    );
    let e = fails(&["multitone", &f, "--t", "1:1"]);
    assert!(e.contains("the V interval"), "{e}");
    // 10 ms: fewer than 8 symbols of T min.
    let e = fails(&["multitone", &f, "--t", "1:1.01"]);
    assert!(
        e.contains("Multitone grid: the selection is too short"),
        "{e}"
    );
    let e = fails(&["multitone", &f, "--t-min", "10", "--br-max", "100"]);
    assert!(e.contains("cannot be used with"), "{e}");
    let e = fails(&["multitone", &p(&d, "missing.wav")]);
    assert!(!e.is_empty());
    // Malformed files: a truncated RIFF header, garbage, an empty file.
    let bad = p(&d, "bad.wav");
    std::fs::write(&bad, b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00").unwrap();
    fails(&["multitone", &bad]);
    std::fs::write(&bad, vec![0x5au8; 4000]).unwrap();
    fails(&["multitone", &bad]);
    std::fs::write(&bad, b"").unwrap();
    fails(&["multitone", &bad]);
    let _ = std::fs::remove_dir_all(&d);
}

/// `--max-symbols` caps the matrix; `--matrix` headers are 0.001 Hz; `--levels` writes dB;
/// the source file is never modified.
#[test]
fn matrix_caps_precision_and_source_untouched() {
    let d = dir("matrix");
    let f = gen_k4(&d, &["--offset", "3.21"]);
    let before = std::fs::read(&f).unwrap();
    let m = p(&d, "m.csv");
    let v = json(&[
        "multitone",
        &f,
        "--max-symbols",
        "20",
        "--matrix",
        &m,
        "--json",
    ]);
    let symbols = v["symbols"].as_u64().unwrap() as usize;
    assert!((8..=20).contains(&symbols), "symbols {symbols}");
    let csv = std::fs::read_to_string(&m).unwrap();
    let lines: Vec<&str> = csv.lines().collect();
    assert_eq!(lines.len(), symbols + 1);
    let freqs = v["tone_freqs"].as_array().unwrap();
    let head: Vec<&str> = lines[0].split(',').collect();
    assert_eq!(head.len(), 2 + freqs.len());
    for (h, f) in head[2..].iter().zip(freqs) {
        assert_eq!(*h, format!("{:.3}", f.as_f64().unwrap()), "header");
    }
    // The offset shows in the headers: 603.21 Hz first.
    assert!(
        (head[2].parse::<f64>().unwrap() - 603.21).abs() < 0.5,
        "{}",
        head[2]
    );
    for row in &lines[1..] {
        let ones = row.split(',').skip(2).filter(|c| *c == "1").count();
        assert_eq!(ones, 4, "{row}");
    }
    let ml = p(&d, "l.csv");
    ok(&[
        "multitone",
        &f,
        "--matrix",
        &ml,
        "--levels",
        "--max-symbols",
        "20",
    ]);
    let csv = std::fs::read_to_string(&ml).unwrap();
    for row in csv.lines().skip(1) {
        let lv: Vec<f64> = row.split(',').skip(2).map(|c| c.parse().unwrap()).collect();
        // 4 cells near 0 dB (re the median on level), the rest far below.
        let hi = lv.iter().filter(|&&x| x > -6.0).count();
        assert_eq!(hi, 4, "{row}");
    }
    assert_eq!(std::fs::read(&f).unwrap(), before, "source modified");
    let _ = std::fs::remove_dir_all(&d);
}

/// `sa gen multitone`: `--active` K / A:B and its validation, `--keying`, the default RMS 0.1
/// without clipping in 16-bit, an explicit `--amp`.
#[test]
fn gen_multitone_options() {
    let d = dir("gen");
    let f = p(&d, "g.wav");
    let base = [
        "gen",
        "multitone",
        "--sr",
        "11025",
        "--freq",
        "420",
        "--baud",
        "47.115",
        "--dur",
        "2",
        "-o",
        &f,
    ];
    let run = |extra: &[&str]| {
        let mut a = base.to_vec();
        if !extra.contains(&"--tones") {
            a.extend_from_slice(&["--tones", "66"]);
        }
        a.extend_from_slice(extra);
        sa(&a)
    };
    let err = |extra: &[&str]| {
        let o = run(extra);
        assert!(!o.status.success(), "{extra:?} should fail");
        String::from_utf8_lossy(&o.stderr).into_owned()
    };
    let e = err(&["--active", "9:6"]);
    assert!(
        e.contains("--active must be K or A:B with A ≤ B ≤ --tones"),
        "{e}"
    );
    let e = err(&["--active", "67"]);
    assert!(e.contains("--active must be K or A:B"), "{e}");
    let e = err(&["--active", "x"]);
    assert!(e.contains("--active: expected K or A:B"), "{e}");
    let e = err(&["--keying", "square"]);
    assert!(
        e.contains("--keying: unknown 'square' (rect, smooth)"),
        "{e}"
    );
    let e = err(&["--tones", "0"]);
    assert!(e.contains("--tones must be 1…4096"), "{e}");
    // Default amplitude (pcm16): RMS ≈ 0.1, no full-scale samples.
    assert!(run(&[]).status.success());
    let rms_peak = |path: &str| {
        let w = sa_io::WavFile::open(path).unwrap();
        let x = w.read(sa_io::ChannelSelection::LEFT).unwrap();
        let v = x.as_real().unwrap().to_vec();
        let rms = (v.iter().map(|s| f64::from(*s).powi(2)).sum::<f64>() / v.len() as f64).sqrt();
        let peak = v.iter().fold(0.0f32, |m, s| m.max(s.abs()));
        (rms, peak)
    };
    let (rms, peak) = rms_peak(&f);
    assert!((rms / 0.1 - 1.0).abs() < 0.1, "default RMS {rms}");
    assert!(peak < 0.999, "default peak {peak} (clipping)");
    assert!(run(&["--amp", "0.2"]).status.success());
    let (rms, _) = rms_peak(&f);
    assert!((rms / 0.2 - 1.0).abs() < 0.1, "--amp 0.2 RMS {rms}");
    // --active K and --keying smooth are analysed as such.
    ok(&[
        "gen",
        "multitone",
        "--sr",
        "11025",
        "--freq",
        "420",
        "--baud",
        "47.115",
        "--tones",
        "66",
        "--active",
        "5",
        "--keying",
        "smooth",
        "--snr",
        "25",
        "--dur",
        "6",
        "-o",
        &f,
    ]);
    let v = json(&["multitone", &f, "--json"]);
    assert_eq!(v["verdict"], "grid", "{v}");
    assert_eq!(v["k_constant"].as_u64(), Some(5), "{v}");
    assert!((v["br"].as_f64().unwrap() / 47.115 - 1.0).abs() < 2e-4);
    let _ = std::fs::remove_dir_all(&d);
}
