//! D-30a/d/e: `sa bits view` period range, candidate table (text and JSON), Hex / Text views,
//! Order and bit slip, on a synthetic async ITA-2 stream (7.5 bits per character).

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

fn dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa_d30_{name}_{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Async ITA-2 (start 0, 5 random data bits, 1.5 stop bits) sampled once per bit, with idle
/// marks between bursts of about 40 characters.
fn async_ita2(chars: usize, seed: u64) -> String {
    let mut r = sa_gen::Rng::new(seed);
    let mut half = Vec::new();
    for k in 0..chars {
        if k % 40 == 39 {
            half.extend(std::iter::repeat_n(1u8, 1 + (r.next_u64() % 120) as usize));
        }
        half.extend([0, 0]);
        for _ in 0..5 {
            let b = (r.next_u64() & 1) as u8;
            half.extend([b, b]);
        }
        half.extend([1, 1, 1]);
    }
    half.iter()
        .skip(1)
        .step_by(2)
        .map(|&b| if b == 1 { '1' } else { '0' })
        .collect()
}

#[test]
fn d30_period_candidates_and_views() {
    let d = dir("view");
    let f = d.join("baudot.txt");
    std::fs::write(&f, async_ita2(800, 11)).unwrap();
    let fs = f.to_str().unwrap();
    let t = ok(&["bits", "view", fs, "--rows", "4"]);
    assert!(t.contains("Suggested row widths: 15 ("), "{t}");
    // Fundamentals only on that line (multiples in the table).
    let line = t.lines().find(|l| l.starts_with("Suggested")).unwrap();
    assert!(!line.contains(" 30 ("), "{line}");
    assert!(t.contains("Period candidates (2…"), "{t}");
    let row15 = t
        .lines()
        .find(|l| l.trim_start().starts_with("15 "))
        .unwrap_or_default();
    assert!(row15.contains("100 %"), "{t}");
    assert!(
        t.lines()
            .any(|l| l.trim_start().starts_with("30 ") && l.ends_with("×2 of 15")),
        "{t}"
    );
    // The raster rows are 15 bits wide.
    assert!(t.lines().any(|l| l.starts_with("      15 ")), "{t}");
    // JSON: range, relative, agreement, multiple_of.
    let v: serde_json::Value = serde_json::from_str(&ok(&["bits", "view", fs, "--json"])).unwrap();
    assert_eq!(v["min_period"], 2);
    let len = v["bits"].as_u64().unwrap();
    assert_eq!(v["max_period"].as_u64().unwrap(), len / 8);
    let p = &v["periods"];
    assert_eq!(p[0]["period"], 15, "{v}");
    assert!((p[0]["relative"].as_f64().unwrap() - 100.0).abs() < 1e-9);
    assert!(p[0]["agreement"].as_f64().unwrap() > 60.0, "{v}");
    assert!(p[0]["multiple_of"].is_null());
    assert!(
        p.as_array()
            .unwrap()
            .iter()
            .any(|c| c["period"] == 30 && c["multiple_of"] == 15),
        "{v}"
    );
    // Range: 20…40 gives 30 first; --level 90 keeps only the best.
    let v: serde_json::Value = serde_json::from_str(&ok(&[
        "bits",
        "view",
        fs,
        "--min-period",
        "20",
        "--max-period",
        "40",
        "--json",
    ]))
    .unwrap();
    assert_eq!(v["periods"][0]["period"], 30, "{v}");
    let v: serde_json::Value =
        serde_json::from_str(&ok(&["bits", "view", fs, "--level", "90", "--json"])).unwrap();
    assert!(
        v["periods"]
            .as_array()
            .unwrap()
            .iter()
            .all(|c| c["relative"].as_f64().unwrap() >= 90.0),
        "{v}"
    );
    // Old flag still works: --max-period alone.
    ok(&["bits", "view", fs, "--max-period", "100", "--rows", "1"]);
    assert!(
        !sa(&[
            "bits",
            "view",
            fs,
            "--min-period",
            "50",
            "--max-period",
            "10"
        ])
        .status
        .success()
    );
    assert!(!sa(&["bits", "view", fs, "--show", "pdf"]).status.success());
    assert!(!sa(&["bits", "view", fs, "--code", "6"]).status.success());
    std::fs::remove_dir_all(&d).ok();
}

#[test]
fn d30_hex_text_order_slip() {
    let d = dir("hex");
    let f = d.join("ascii.txt");
    // "Hi" repeated, 16 bits per row; slip 8 starts at "i".
    let bits: String = "0100100001101001".repeat(20);
    std::fs::write(&f, &bits).unwrap();
    let fs = f.to_str().unwrap();
    let base = ["bits", "view", fs, "--width", "16", "--rows", "2"];
    let t = ok(&[&base[..], &["--show", "text"]].concat());
    assert!(
        t.contains("       0 Hi\n") && t.contains("      16 Hi\n"),
        "{t}"
    );
    let t = ok(&[&base[..], &["--show", "hex"]].concat());
    assert!(t.contains("       0 48 69\n"), "{t}");
    let t = ok(&[&base[..], &["--show", "hex", "--reverse"]].concat());
    assert!(t.contains("       0 12 96\n"), "{t}");
    let t = ok(&[&base[..], &["--show", "hex", "--offset", "8"]].concat());
    assert!(t.contains("       8 69 48\n"), "{t}");
    // A sync word under Order: the brackets enclose the displayed (reversed) group.
    let t = ok(&[&base[..], &["--reverse", "--pattern", "0x48"]].concat());
    assert!(t.contains("       0 [00010010]10010110\n"), "{t}");
    // Bits view with Order: the first byte reversed.
    let t = ok(&[&base[..], &["--reverse"]].concat());
    assert!(t.contains("       0 0001001010010110\n"), "{t}");
    std::fs::remove_dir_all(&d).ok();
}
