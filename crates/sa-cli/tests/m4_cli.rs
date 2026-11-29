//! M4 CLI parity: `sa harmonics`, `sa demod psk|qam` (bits in all formats) and
//! `sa op isd-correct` with positional KEY=VALUE parameters.

use std::path::PathBuf;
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

fn dir() -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-m4-cli-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn harmonics_demod_and_isd() {
    let d = dir();
    let p = |n: &str| d.join(n).to_str().unwrap().to_string();
    let (q, bits, mp, eq) = (p("q.wav"), p("bits.txt"), p("mp.wav"), p("eq.wav"));
    ok(&[
        "gen", "qpsk", "--pulse", "rrc", "--freq", "1800", "--baud", "1200", "--dur", "5", "--amp",
        "0.3", "--snr", "20", "--format", "f32", "-o", &q,
    ]);
    let before = std::fs::read(&q).unwrap();
    // Harmonics: automatic n-Ary and a fixed order with JSON.
    let t = ok(&["harmonics", &q, "--auto", "--f", "1000:2600"]);
    assert!(t.contains("Suggested n-Ary 4"), "{t}");
    let t = ok(&["harmonics", &q, "--n", "4", "--f", "1000:2600", "--json"]);
    let v: serde_json::Value = serde_json::from_str(&t).unwrap();
    let fc = v["line"]["carrier"].as_f64().unwrap();
    assert!((fc - 1800.0).abs() < 0.01, "{fc}");
    assert!((v["br"].as_f64().unwrap() - 1200.0).abs() < 0.1);
    // Demodulation with a 10 Hz carrier error and the bit stream in every format.
    let t = ok(&[
        "demod",
        "psk",
        &q,
        "--fc",
        "1810",
        "--br",
        "1200",
        "--n-ary",
        "4",
        "--bits",
        &bits,
        "--bits-format",
        "hex",
        "--differential",
    ]);
    assert!(
        t.contains("carrier locked") && t.contains("clock locked"),
        "{t}"
    );
    let hex = std::fs::read_to_string(&bits).unwrap();
    assert!(
        hex.split('x')
            .all(|b| b.len() == 2 && u8::from_str_radix(b, 16).is_ok()),
        "{hex:.80}"
    );
    for (fmt, check) in [("bin", 0u8), ("bytes", 1), ("symbols", 2)] {
        ok(&[
            "demod",
            "psk",
            &q,
            "--fc",
            "1800",
            "--br",
            "1200",
            "--bits",
            &bits,
            "--bits-format",
            fmt,
        ]);
        let b = std::fs::read(&bits).unwrap();
        match check {
            0 => assert!(b.iter().all(|&c| c == b'0' || c == b'1') && b.len() > 10_000),
            1 => assert!(b.len() > 1000 && b.len() < 2000),
            _ => assert!(b.iter().all(|&c| (b'0'..=b'3').contains(&c))),
        }
    }
    let t = ok(&["demod", "psk", &q, "--fc", "1800", "--br", "1200", "--json"]);
    let v: serde_json::Value = serde_json::from_str(&t).unwrap();
    assert!(v["stats"]["mer_db"].as_f64().unwrap() > 23.0, "{t}");
    assert_eq!(v["stats"]["carrier_locked"], true);
    // QAM and bad options.
    assert!(
        !sa(&[
            "demod", "qam", &q, "--fc", "1800", "--br", "1200", "--qam", "8"
        ])
        .status
        .success()
    );
    assert!(
        !sa(&[
            "demod", "psk", &q, "--fc", "1800", "--br", "1200", "--pll", "warp"
        ])
        .status
        .success()
    );
    // ISD corrector on multipath QAM-16.
    ok(&[
        "gen",
        "qam16",
        "--pulse",
        "rrc",
        "--freq",
        "1800",
        "--baud",
        "1200",
        "--dur",
        "8",
        "--amp",
        "0.3",
        "--snr",
        "25",
        "--multipath",
        "--format",
        "f32",
        "-o",
        &mp,
    ]);
    let t = ok(&[
        "op",
        "isd-correct",
        &mp,
        "-o",
        &eq,
        "mode=am",
        "br=1200",
        "carrier=1800",
        "constellation=qam16",
        "taps=21",
    ]);
    assert!(t.starts_with("ISD corrector AM (21 taps)"), "{t}");
    let t = ok(&[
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
    let v: serde_json::Value = serde_json::from_str(&t).unwrap();
    assert!(v["stats"]["mer_db"].as_f64().unwrap() > 20.0, "{t}");
    // Missing Br is explained.
    let o = sa(&["op", "isd-correct", &mp, "-o", &p("x.wav"), "mode=am"]);
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("Br"));
    // The source is never modified.
    assert_eq!(std::fs::read(&q).unwrap(), before);
    let _ = std::fs::remove_dir_all(&d);
}
