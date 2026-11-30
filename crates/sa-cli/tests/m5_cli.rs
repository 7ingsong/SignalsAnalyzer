//! M5: CLI parity — the §13.4 FSK/MFSK chain end to end, `sa aof`, `sa count-freqs`,
//! `sa demod fsk2|mfsk`, `sa fsk-params`, `sa bits view|search`, C4FM dibits.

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
    serde_json::from_str(&ok(args)).unwrap()
}

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-m5-cli-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn p(d: &Path, n: &str) -> String {
    d.join(n).to_str().unwrap().to_string()
}

/// §13.4: copy → shift band down → resample → ADP → phase detector → WF LPF → Count freqs →
/// MFSK demodulator → bits.
#[test]
fn chain_13_4_mfsk8() {
    let d = dir("chain");
    let (w, c1, c2, c3, c4, c5, b) = (
        p(&d, "m.wav"),
        p(&d, "c1.wav"),
        p(&d, "c2.wav"),
        p(&d, "c3.wav"),
        p(&d, "c4.wav"),
        p(&d, "c5.wav"),
        p(&d, "b.txt"),
    );
    ok(&[
        "gen", "fsk", "--sr", "48000", "--freq", "9000", "--baud", "100", "--levels", "8",
        "--shift", "100", "--dur", "12", "--snr", "20", "--format", "f32", "-o", &w,
    ]);
    ok(&["op", "copy", &w, "--t", "1:11", "-o", &c1]);
    ok(&["op", "shift_down", &c1, "--f", "8500:9500", "-o", &c2]);
    ok(&["op", "resample", &c2, "--sr", "4000", "-o", &c3]);
    let adp = json(&["measure", "adp", &c3, "--f", "0:1200", "--json"]);
    let br = adp["best"]["br"].as_f64().unwrap();
    assert!((br - 100.0).abs() < 0.05, "{adp}");
    ok(&[
        "op",
        "phase-detector",
        &c3,
        "--f",
        "0:1200",
        &format!("br={br}"),
        "-o",
        &c4,
    ]);
    ok(&["op", "lpf", &c4, "--param", "fc=200", "-o", &c5]);
    // Tones after Shift band down: 8650…9350 Hz → 200…900 Hz.
    let cf = json(&["count-freqs", &c5, "--lo", "200", "--hi", "900", "--json"]);
    assert_eq!(cf["grid"], 8, "{cf}");
    assert_eq!(cf["hz_scale"], true);
    assert!((cf["step"].as_f64().unwrap() - 100.0).abs() < 0.5, "{cf}");
    // Br and the Hz scale travel with the files (metadata).
    let dm = json(&[
        "demod",
        "mfsk",
        &c5,
        "--levels",
        "8",
        "--lo",
        "200",
        "--hi",
        "900",
        "--bits",
        &b,
        "--bits-format",
        "symbols",
        "--json",
    ]);
    assert!(dm["symbols"].as_u64().unwrap() > 900, "{dm}");
    assert_eq!(dm["ambiguous"].as_f64().unwrap(), 0.0, "{dm}");
    let text = std::fs::read_to_string(&b).unwrap();
    assert!(text.len() > 900 && text.bytes().all(|c| (b'0'..=b'7').contains(&c)));
}

#[test]
fn aof_fsk_params_and_c4fm() {
    let d = dir("aof");
    let w = p(&d, "bul.wav");
    ok(&[
        "gen", "fsk", "--sr", "8000", "--freq", "1700", "--baud", "240.18", "--levels", "8",
        "--shift", "242", "--dur", "5", "--snr", "20", "--format", "f32", "-o", &w,
    ]);
    let a = json(&[
        "aof", &w, "--f", "750:2650", "--t", "0.5:4.5", "--br", "240.18", "--json",
    ]);
    assert_eq!(a["tones"]["tones"].as_array().unwrap().len(), 8, "{a}");
    assert!(
        (a["tones"]["spacing"].as_f64().unwrap() - 242.0).abs() < 1.0,
        "{a}"
    );
    // GMSK BT 0.3: h and B·T.
    let g = p(&d, "g.wav");
    let gp = p(&d, "gp.wav");
    ok(&[
        "gen", "gmsk", "--sr", "8000", "--freq", "2000", "--baud", "500", "--bt", "0.3", "--dur",
        "4", "--snr", "30", "--format", "f32", "-o", &g,
    ]);
    ok(&[
        "op",
        "phase-detector",
        &g,
        "--f",
        "1100:2900",
        "br=500",
        "-o",
        &gp,
    ]);
    let s = json(&["fsk-params", &gp, "--json"]);
    assert!((s["h"].as_f64().unwrap() - 0.5).abs() < 0.02, "{s}");
    assert!((s["bt"].as_f64().unwrap() - 0.3).abs() < 0.05, "{s}");
    // C4FM: MFSK-4 with the APCO-25 map. The level display shows point samples (the true
    // levels) whatever the decision window.
    let c = p(&d, "c.wav");
    let cp = p(&d, "cp.wav");
    let bits = p(&d, "c.txt");
    ok(&[
        "gen", "c4fm", "--sr", "48000", "--freq", "12000", "--dur", "1", "--snr", "30", "--format",
        "f32", "-o", &c,
    ]);
    ok(&[
        "op",
        "phase-detector",
        &c,
        "--f",
        "6000:18000",
        "br=4800",
        "-o",
        &cp,
    ]);
    let m = json(&[
        "demod", "mfsk", &cp, "--levels", "4", "--lo", "10200", "--hi", "13800", "--map", "apco25",
        "--bits", &bits, "--json",
    ]);
    assert_eq!(m["ambiguous"].as_f64().unwrap(), 0.0, "{m}");
    for l in m["level_stats"].as_array().unwrap() {
        let (line, mean) = (l["line"].as_f64().unwrap(), l["mean"].as_f64().unwrap());
        assert!((line - mean).abs() < 60.0, "{l}");
    }
    let t = std::fs::read_to_string(&bits).unwrap();
    assert_eq!(t.len(), 2 * m["symbols"].as_u64().unwrap() as usize);
}

#[test]
fn bits_view_and_search() {
    let d = dir("bits");
    let f = p(&d, "frames.txt");
    // 30 frames of 100 bits: sync word 0x7E5A then pseudo-random payload.
    let mut s = String::new();
    let mut r = 17u64;
    for _ in 0..30 {
        s.push_str("0111111001011010");
        for _ in 0..84 {
            r = r.wrapping_mul(6364136223846793005).wrapping_add(1);
            s.push(if (r >> 40) & 1 == 1 { '1' } else { '0' });
        }
    }
    std::fs::write(&f, &s).unwrap();
    let v = json(&["bits", "view", &f, "--json"]);
    assert_eq!(v["periods"][0]["period"], 100, "{v}");
    let m = json(&["bits", "search", &f, "--pattern", "0x7E5A", "--json"]);
    let sp = m["match_spacing"].as_array().unwrap();
    assert!(sp.len() >= 29 && sp.iter().filter(|x| x.as_u64() == Some(100)).count() >= 28);
    let out = ok(&[
        "bits",
        "view",
        &f,
        "--width",
        "100",
        "--rows",
        "3",
        "--pattern",
        "0x7E5A",
    ]);
    assert!(out.contains("[0111111001011010]"), "{out}");
    assert!(sa(&["bits", "search", &f]).status.code() != Some(0));
}

/// D-4 via the CLI: --rectify needs --rect-centre (raw domain); the folded levels of C4FM
/// are 600 / 1800 Hz.
#[test]
fn c4fm_double_half_wave_cli() {
    let d = dir("rect");
    let (c, cp) = (p(&d, "c.wav"), p(&d, "cp.wav"));
    ok(&[
        "gen", "c4fm", "--sr", "48000", "--freq", "12000", "--dur", "1", "--snr", "30", "--format",
        "f32", "-o", &c,
    ]);
    ok(&[
        "op",
        "phase-detector",
        &c,
        "--f",
        "6000:18000",
        "br=4800",
        "-o",
        &cp,
    ]);
    let o = sa(&[
        "demod",
        "fsk2",
        &cp,
        "--lo",
        "600",
        "--hi",
        "1800",
        "--rectify",
    ]);
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("--rect-centre"));
    let m = json(&[
        "demod",
        "fsk2",
        &cp,
        "--lo",
        "600",
        "--hi",
        "1800",
        "--rectify",
        "--rect-centre",
        "12000",
        "--json",
    ]);
    let st = m["level_stats"].as_array().unwrap();
    for (l, want) in st.iter().zip([600.0, 1800.0]) {
        let mean = l["mean"].as_f64().unwrap();
        assert!((mean - want).abs() < 60.0, "{l}");
        assert!(l["count"].as_u64().unwrap() > 1000);
    }
    assert_eq!(m["timing"]["locked"], true, "{m}");
}
