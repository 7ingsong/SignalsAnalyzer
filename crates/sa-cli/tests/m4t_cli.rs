//! M4 tester: CLI workflows (§13.2, §13.5, §13.7) and error handling of `sa harmonics`,
//! `sa demod psk|qam`, `sa op isd-correct` and `sa gen pi4-dqpsk/--oqpsk/--doppler/--multipath`.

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

fn fails(args: &[&str]) -> String {
    let o = sa(args);
    let err = String::from_utf8_lossy(&o.stderr).to_string();
    assert!(!o.status.success(), "{args:?} should fail");
    assert!(!err.contains("panicked"), "{args:?} panicked: {err}");
    err
}

fn json(args: &[&str]) -> serde_json::Value {
    serde_json::from_str(&ok(args)).unwrap()
}

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-m4t-cli-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn p(d: &Path, n: &str) -> String {
    d.join(n).to_str().unwrap().to_string()
}

#[test]
fn pi4_dqpsk_differential_bits_and_symbols() {
    let d = dir("pi4");
    let w = p(&d, "pi4.wav");
    ok(&[
        "gen",
        "pi4-dqpsk",
        "--pulse",
        "rrc",
        "--freq",
        "1800",
        "--baud",
        "1200",
        "--dur",
        "4",
        "--amp",
        "0.3",
        "--snr",
        "25",
        "--format",
        "f32",
        "-o",
        &w,
    ]);
    let v = json(&[
        "demod", "psk", &w, "--fc", "1803", "--br", "1200", "--n-ary", "8", "--json",
    ]);
    assert_eq!(v["stats"]["carrier_locked"], true, "{v}");
    // Differential bits in 0/1: every 3-bit label is that of an odd step (1, 3, 5, 7):
    // Gray(1)=001, Gray(3)=010, Gray(5)=111, Gray(7)=100.
    let b = p(&d, "b.txt");
    ok(&[
        "demod",
        "psk",
        &w,
        "--fc",
        "1803",
        "--br",
        "1200",
        "--n-ary",
        "8",
        "--differential",
        "--bits",
        &b,
        "--bits-format",
        "bin",
    ]);
    let t = std::fs::read(&b).unwrap();
    assert_eq!(t.len() % 3, 0);
    let labels: Vec<&[u8]> = t.chunks(3).skip(200).collect();
    let odd = labels
        .iter()
        .filter(|l| matches!(**l, b"001" | b"010" | b"111" | b"100"))
        .count();
    assert_eq!(
        odd,
        labels.len(),
        "non-odd steps in π/4-DQPSK differential bits"
    );
    // Same stream as HEX and bytes.
    let h = p(&d, "b.hex");
    let y = p(&d, "b.bin");
    ok(&[
        "demod",
        "psk",
        &w,
        "--fc",
        "1803",
        "--br",
        "1200",
        "--n-ary",
        "8",
        "--differential",
        "--bits",
        &h,
        "--bits-format",
        "hex",
    ]);
    ok(&[
        "demod",
        "psk",
        &w,
        "--fc",
        "1803",
        "--br",
        "1200",
        "--n-ary",
        "8",
        "--differential",
        "--bits",
        &y,
        "--bits-format",
        "bytes",
    ]);
    let hex: Vec<u8> = std::fs::read_to_string(&h)
        .unwrap()
        .split('x')
        .map(|s| u8::from_str_radix(s, 16).unwrap())
        .collect();
    let bytes = std::fs::read(&y).unwrap();
    assert_eq!(hex, bytes);
    let packed: Vec<u8> = t
        .chunks(8)
        .map(|c| {
            c.iter()
                .enumerate()
                .fold(0u8, |a, (i, &ch)| a | ((ch - b'0') << (7 - i)))
        })
        .collect();
    assert_eq!(packed, bytes);
    let _ = std::fs::remove_dir_all(&d);
}

/// BUG (see report): `--differential --bits-format symbols` writes the absolute symbol
/// indices, not the differential ones (for π/4-DQPSK the differential symbols are the odd
/// steps 1/3/5/7; the absolute ones use all 8 characters).
#[test]
fn differential_symbols_format_uses_phase_steps() {
    let d = dir("pi4sym");
    let w = p(&d, "pi4.wav");
    ok(&[
        "gen",
        "pi4-dqpsk",
        "--pulse",
        "rrc",
        "--freq",
        "1800",
        "--baud",
        "1200",
        "--dur",
        "2",
        "--amp",
        "0.3",
        "--snr",
        "25",
        "--format",
        "f32",
        "-o",
        &w,
    ]);
    let s = p(&d, "s.txt");
    ok(&[
        "demod",
        "psk",
        &w,
        "--fc",
        "1800",
        "--br",
        "1200",
        "--n-ary",
        "8",
        "--differential",
        "--bits",
        &s,
        "--bits-format",
        "symbols",
    ]);
    let t = std::fs::read(&s).unwrap();
    let even = t
        .iter()
        .skip(200)
        .filter(|&&c| matches!(c, b'0' | b'2' | b'4' | b'6'))
        .count();
    println!(
        "differential symbols: {} of {} are even steps",
        even,
        t.len() - 200
    );
    assert_eq!(
        even,
        0,
        "differential symbols contain even steps: {:?}",
        String::from_utf8_lossy(&t[200..260])
    );
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn oqpsk_auto_doppler_and_iq() {
    let d = dir("oq");
    let (oq, dop, iq) = (p(&d, "oq.wav"), p(&d, "dop.wav"), p(&d, "iq.wav"));
    ok(&[
        "gen", "qpsk", "--pulse", "rrc", "--oqpsk", "--freq", "1800", "--baud", "1200", "--dur",
        "5", "--amp", "0.3", "--snr", "20", "--format", "f32", "-o", &oq,
    ]);
    let v = json(&[
        "demod", "psk", &oq, "--fc", "1800", "--br", "1200", "--offset", "auto", "--json",
    ]);
    assert_eq!(v["offset"], true, "{v}");
    assert!(
        v["offset_detection"]["confidence"].as_f64().unwrap() > 0.5,
        "{v}"
    );
    let t = ok(&[
        "demod", "psk", &oq, "--fc", "1800", "--br", "1200", "--offset", "auto",
    ]);
    println!("{t}");
    // P-22: the user sees the detection and its confidence in the text output.
    assert!(
        t.to_lowercase().contains("oqpsk") || t.to_lowercase().contains("offset"),
        "{t}"
    );
    // Doppler 5 Hz/s at 300 Bd: Fast follows, Slow does not.
    ok(&[
        "gen",
        "psk8",
        "--pulse",
        "rrc",
        "--doppler",
        "5",
        "--freq",
        "1800",
        "--baud",
        "300",
        "--dur",
        "6",
        "--amp",
        "0.3",
        "--snr",
        "25",
        "--format",
        "f32",
        "-o",
        &dop,
    ]);
    let f = json(&[
        "demod", "psk", &dop, "--fc", "1800", "--br", "300", "--n-ary", "8", "--pll", "fast",
        "--json",
    ]);
    let s = json(&[
        "demod", "psk", &dop, "--fc", "1800", "--br", "300", "--n-ary", "8", "--pll", "slow",
        "--json",
    ]);
    println!("Doppler fast: {} / slow: {}", f["stats"], s["stats"]);
    assert_eq!(f["stats"]["carrier_locked"], true);
    assert_eq!(s["stats"]["carrier_locked"], false);
    // Stereo I/Q QAM-16 at a negative carrier.
    ok(&[
        "gen",
        "qam16",
        "--complex",
        "--pulse",
        "rrc",
        "--freq",
        "-1000",
        "--baud",
        "1200",
        "--dur",
        "4",
        "--amp",
        "0.3",
        "--snr",
        "25",
        "--format",
        "f32",
        "-o",
        &iq,
    ]);
    let v = json(&[
        "demod", "qam", &iq, "--iq", "--fc", "-1000", "--br", "1200", "--json",
    ]);
    assert_eq!(v["stats"]["carrier_locked"], true, "{v}");
    assert!(v["stats"]["mer_db"].as_f64().unwrap() > 25.0, "{v}");
    let _ = std::fs::remove_dir_all(&d);
}

/// §13.2 chain on the CLI: Harmonics X^4 → carrier → demod (before) → ISD X^N degree 4 →
/// demod of the corrected document (after); the source file is unchanged.
#[test]
fn qam16_multipath_workflow() {
    let d = dir("wf");
    let (mp, eq) = (p(&d, "mp.wav"), p(&d, "eq.wav"));
    ok(&[
        "gen",
        "qam16",
        "--pulse",
        "rrc",
        "--multipath",
        "--freq",
        "1800.4",
        "--baud",
        "1200",
        "--dur",
        "10",
        "--amp",
        "0.3",
        "--snr",
        "25",
        "--format",
        "f32",
        "-o",
        &mp,
    ]);
    let src = std::fs::read(&mp).unwrap();
    let h = json(&["harmonics", &mp, "--n", "4", "--f", "900:2700", "--json"]);
    let fc = h["line"]["carrier"].as_f64().unwrap();
    assert!((fc - 1800.4).abs() < 0.01, "{h}");
    let fcs = format!("{fc}");
    let before = json(&["demod", "qam", &mp, "--fc", &fcs, "--br", "1200", "--json"]);
    let carrier = format!("carrier={fc}");
    let t = ok(&[
        "op",
        "isd-correct",
        &mp,
        "-o",
        &eq,
        "mode=xn",
        "degree=4",
        "br=1200",
        &carrier,
        "constellation=qam16",
    ]);
    println!("{t}");
    let after = json(&[
        "demod",
        "qam",
        &eq,
        "--iq",
        "--fc",
        "0",
        "--br",
        "1200",
        "--rrc",
        "off",
        "--no-clock",
        "--json",
    ]);
    let (b, a) = (
        before["stats"]["mer_db"].as_f64().unwrap(),
        after["stats"]["mer_db"].as_f64().unwrap(),
    );
    println!("QAM-16 multipath: MER before {b:.2} dB → after {a:.2} dB");
    assert!(a > b + 10.0, "{b} → {a}");
    assert_eq!(std::fs::read(&mp).unwrap(), src, "source modified");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn bad_parameters_fail_gracefully() {
    let d = dir("bad");
    let (w, noise, short) = (p(&d, "q.wav"), p(&d, "n.wav"), p(&d, "s.wav"));
    ok(&[
        "gen", "qpsk", "--pulse", "rrc", "--freq", "1800", "--baud", "1200", "--dur", "2", "--amp",
        "0.3", "-o", &w,
    ]);
    ok(&["gen", "noise", "--dur", "2", "--amp", "0.1", "-o", &noise]);
    ok(&[
        "gen", "qpsk", "--freq", "1800", "--baud", "1200", "--dur", "0.005", "-o", &short,
    ]);
    for args in [
        vec![
            "demod", "psk", &w, "--fc", "1800", "--br", "1200", "--n-ary", "33",
        ],
        vec![
            "demod", "psk", &w, "--fc", "1800", "--br", "1200", "--n-ary", "0",
        ],
        vec!["demod", "psk", &w, "--fc", "1800", "--br", "0"],
        vec!["demod", "psk", &w, "--fc", "1800", "--br", "-5"],
        vec!["demod", "psk", &w, "--fc", "1800", "--br", "5000"],
        vec![
            "demod", "psk", &w, "--fc", "1800", "--br", "1200", "--rrc", "1.5",
        ],
        vec![
            "demod", "psk", &w, "--fc", "1800", "--br", "1200", "--rrc", "abc",
        ],
        vec![
            "demod", "psk", &w, "--fc", "1800", "--br", "1200", "--offset", "maybe",
        ],
        vec![
            "demod",
            "psk",
            &w,
            "--fc",
            "1800",
            "--br",
            "1200",
            "--bits-format",
            "morse",
        ],
        vec![
            "demod",
            "psk",
            &w,
            "--fc",
            "1800",
            "--br",
            "1200",
            "--t",
            "0.5:0.501",
        ],
        vec!["demod", "psk", &short, "--fc", "1800", "--br", "1200"],
        vec![
            "demod", "psk", &w, "--fc", "1800", "--br", "1200", "--bits", &w,
        ],
        vec![
            "demod",
            "psk",
            "/nonexistent/x.wav",
            "--fc",
            "1800",
            "--br",
            "1200",
        ],
        vec!["harmonics", &short, "--n", "4"],
        vec!["harmonics", "/nonexistent/x.wav", "--n", "4"],
        vec![
            "op",
            "isd-correct",
            &w,
            "-o",
            &p(&d, "o.wav"),
            "mode=warp",
            "br=1200",
            "carrier=1800",
        ],
        vec![
            "op",
            "isd-correct",
            &short,
            "-o",
            &p(&d, "o.wav"),
            "br=1200",
            "carrier=1800",
        ],
    ] {
        let e = fails(&args);
        println!("{:?} → {}", &args[..2], e.lines().last().unwrap_or(""));
    }
    // Noise: runs, reports NOT locked.
    let t = ok(&["demod", "psk", &noise, "--fc", "1800", "--br", "1200"]);
    assert!(
        t.contains("carrier NOT locked") && t.contains("clock NOT locked"),
        "{t}"
    );
    // Harmonics N = 0 / 1 do not panic.
    for n in ["0", "1"] {
        let o = sa(&["harmonics", &w, "--n", n]);
        assert!(!String::from_utf8_lossy(&o.stderr).contains("panicked"));
    }
    let _ = std::fs::remove_dir_all(&d);
}
