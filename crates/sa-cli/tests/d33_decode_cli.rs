//! D-33: `sa bits decode` (asynchronous ITA-2 / ASCII decoder) on generated streams: text
//! and JSON output, explicit setups, `--auto`, counted errors, bad options; and an
//! `#[ignore]`d check on an off-air bit file named by `SA_TEST_BAUDOT_BITS` (not part of the
//! repository; run with `-- --ignored`).

use std::path::PathBuf;
use std::process::{Command, Output};

use sa_analysis::fsk::async_decode::{
    AsyncCode, AsyncParams, Parity, StopBits, encode, ita2_encode,
};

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

fn write_bits(name: &str, bits: &[u8]) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa_d33_{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let p = d.join(name);
    let s: String = bits
        .iter()
        .map(|&b| if b == 1 { '1' } else { '0' })
        .collect();
    std::fs::write(&p, s).unwrap();
    p
}

const TEXT: &str = "ZCZC 12345 RYRY\nTHE QUICK BROWN FOX 0123456789 (?) +/=\nNNNN\n";

#[test]
fn d33_decode_ita2_text_and_json() {
    let p = AsyncParams::default();
    let bits = encode(&ita2_encode(TEXT), &p, &[0, 0, 4]);
    let f = write_bits("ita2.txt", &bits);
    let path = f.to_str().unwrap();
    let out = ok(&["bits", "decode", path]);
    assert!(out.contains("ITA-2 5N1.5:"), "{out}");
    assert!(out.contains("0 errors (0.0 %"), "{out}");
    assert!(out.contains(TEXT), "{out}");
    let j: serde_json::Value =
        serde_json::from_str(&ok(&["bits", "decode", path, "--json"])).unwrap();
    assert_eq!(j["text"], TEXT);
    assert_eq!(j["errors"], 0);
    assert_eq!(j["setup"], "ITA-2 5N1.5");
    let chars = j["chars"].as_array().unwrap();
    assert_eq!(chars.len(), j["characters"].as_u64().unwrap() as usize);
    for c in chars {
        assert_eq!(bits[c["start"].as_u64().unwrap() as usize], 0);
    }
    // A differentially encoded copy decodes with --differential.
    let mut prev = 0u8;
    let diff: Vec<u8> = bits
        .iter()
        .map(|&b| {
            prev ^= b;
            prev
        })
        .collect();
    let fd = write_bits("ita2_diff.txt", &diff);
    let out = ok(&["bits", "decode", fd.to_str().unwrap(), "--differential"]);
    assert!(out.contains(TEXT) && out.contains("0 errors"), "{out}");
    // Positions listing.
    let out = ok(&["bits", "decode", path, "--positions", "--stop", "1"]);
    assert!(
        out.lines().any(|l| l.trim_start().starts_with("4  11111")),
        "{out}"
    );
}

#[test]
fn d33_decode_ascii_inverted_and_auto() {
    let p = AsyncParams {
        code: AsyncCode::Ascii7,
        parity: Parity::Even,
        stop: StopBits::One,
        invert: true,
        ..AsyncParams::default()
    };
    let text = "Hello world, 7E1 inverted.\r\nSecond line\r\n";
    let vals: Vec<u32> = text.bytes().map(u32::from).collect();
    let bits = encode(&vals, &p, &[0, 0, 0, 6]);
    let f = write_bits("ascii.txt", &bits);
    let path = f.to_str().unwrap();
    let want = "Hello world, 7E1 inverted.\nSecond line\n";
    let out = ok(&[
        "bits", "decode", path, "--code", "ascii7", "--parity", "even", "--stop", "1", "--invert",
    ]);
    assert!(out.contains(want), "{out}");
    let out = ok(&["bits", "decode", path, "--auto"]);
    assert!(out.contains("Auto (first"), "{out}");
    assert!(out.contains("ASCII 7E1 inverted: "), "{out}");
    assert!(out.contains(want), "{out}");
    let j: serde_json::Value =
        serde_json::from_str(&ok(&["bits", "decode", path, "--auto", "--json"])).unwrap();
    assert_eq!(j["auto"]["candidates"][0]["setup"], "ASCII 7E1 inverted");
    assert_eq!(j["params"]["parity"], "Even");
    // Wrong polarity: errors are counted, not fatal.
    let j: serde_json::Value = serde_json::from_str(&ok(&[
        "bits", "decode", path, "--code", "ascii7", "--parity", "even", "--stop", "1", "--json",
    ]))
    .unwrap();
    assert!(j["error_rate"].as_f64().unwrap() > 10.0, "{j}");
}

#[test]
fn d33_decode_bad_options() {
    let f = write_bits("bad.txt", &[1, 0, 1]);
    let path = f.to_str().unwrap();
    for args in [
        &["--code", "ebcdic"][..],
        &["--stop", "3"],
        &["--parity", "x"],
        &["--figures", "de"],
    ] {
        let mut a = vec!["bits", "decode", path];
        a.extend_from_slice(args);
        let o = sa(&a);
        assert!(!o.status.success(), "{args:?}");
    }
    // Nothing to detect in an all-mark stream.
    let f = write_bits("mark.txt", &[1; 200]);
    let o = sa(&["bits", "decode", f.to_str().unwrap(), "--auto"]);
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("no asynchronous character"));
}

/// Off-air ITA-2 FSK (50 Bd, 1.5 stop bits) demodulated to one bit per symbol: auto-detect
/// picks ITA-2 5N1.5 and the text is mostly error free.
#[test]
#[ignore = "needs SA_TEST_BAUDOT_BITS"]
fn d33_real_baudot_bits() {
    let Ok(path) = std::env::var("SA_TEST_BAUDOT_BITS") else {
        eprintln!("SA_TEST_BAUDOT_BITS not set - skipped");
        return;
    };
    let j: serde_json::Value =
        serde_json::from_str(&ok(&["bits", "decode", &path, "--auto", "--json"])).unwrap();
    assert_eq!(j["setup"], "ITA-2 5N1.5", "{}", j["auto"]);
    assert!(
        j["error_rate"].as_f64().unwrap() < 5.0,
        "{}",
        j["error_rate"]
    );
}
