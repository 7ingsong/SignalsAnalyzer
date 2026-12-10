//! Tester M5 — CLI: §13.4 chain on MFSK-8 at 6 kHz in a 48 kHz record with the decoded
//! symbols compared against the generator's source symbols; Count freqs errors; D-14 maps;
//! hz_scale metadata through `sa op`; source files never modified.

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
    let d = std::env::temp_dir().join(format!("sa-m5t-cli-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn p(d: &Path, n: &str) -> String {
    d.join(n).to_str().unwrap().to_string()
}

fn hash(path: &str) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    std::fs::read(path).unwrap().hash(&mut h);
    h.finish()
}

/// Symbols (code map text) vs source: best alignment offset and SER.
fn ser_text(text: &str, src: &[u32], max_off: usize) -> (f64, usize) {
    let dec: Vec<u32> = text.bytes().map(|c| u32::from(c - b'0')).collect();
    let mut best = (f64::INFINITY, 0usize);
    for off in 0..max_off {
        let n = dec.len().min(src.len().saturating_sub(off));
        if n < 100 {
            continue;
        }
        let e = (0..n).filter(|&i| dec[i] != src[off + i]).count();
        let r = e as f64 / n as f64;
        if r < best.0 {
            best = (r, off);
        }
    }
    best
}

#[test]
fn chain_13_4_mfsk8_at_6k_symbols_equal_source() {
    let d = dir("chain");
    let (w, c1, c2, c3, c4, b) = (
        p(&d, "m.wav"),
        p(&d, "c1.wav"),
        p(&d, "c2.wav"),
        p(&d, "c3.wav"),
        p(&d, "c4.wav"),
        p(&d, "b.txt"),
    );
    // Full-band SNR 8 dB at 48 kHz ≈ 21 dB in the 1.2 kHz band.
    ok(&[
        "gen", "fsk", "--sr", "48000", "--freq", "6000", "--baud", "125", "--levels", "8",
        "--shift", "125", "--dur", "16", "--snr", "8", "--seed", "5", "--format", "f32", "-o", &w,
    ]);
    let h0 = hash(&w);
    let src = sa_gen::fsk_symbols(&sa_gen::FskParams {
        sample_rate: 48_000.0,
        carrier: 6000.0,
        shift: 125.0,
        levels: 8,
        baud: 125.0,
        len: 16 * 48_000,
        amp: 0.5,
        complex: false,
        seed: 5,
    });
    ok(&["op", "copy", &w, "--t", "1:15", "-o", &c1]);
    ok(&["op", "shift_down", &c1, "--f", "5400:6600", "-o", &c2]);
    ok(&["op", "resample", &c2, "--sr", "4000", "-o", &c3]);
    // After Shift band down: f − 5400 + 5 % of 1200 (guard 60 Hz).
    let lo_t = 6000.0 - 3.5 * 125.0 - 5400.0 + 60.0;
    let hi_t = 6000.0 + 3.5 * 125.0 - 5400.0 + 60.0;
    let adp = json(&["measure", "adp", &c3, "--f", "0:1300", "--json"]);
    let br = adp["best"]["br"].as_f64().unwrap();
    println!("ADP Br {br}");
    assert!((br - 125.0).abs() < 0.0125, "{adp}");
    ok(&[
        "op",
        "phase-detector",
        &c3,
        "--f",
        "0:1300",
        &format!("br={br}"),
        "-o",
        &c4,
    ]);
    let cf = json(&[
        "count-freqs",
        &c4,
        "--lo",
        &format!("{}", lo_t + 2.0),
        "--hi",
        &format!("{}", hi_t - 2.0),
        "--json",
    ]);
    println!("count-freqs: {cf}");
    assert_eq!(cf["grid"], 8, "{cf}");
    assert_eq!(cf["hz_scale"], true);
    let m = cf["markers"].as_array().unwrap();
    let (lo, hi) = (m[0].as_f64().unwrap(), m[1].as_f64().unwrap());
    let dm = json(&[
        "demod",
        "mfsk",
        &c4,
        "--levels",
        "8",
        "--lo",
        &lo.to_string(),
        "--hi",
        &hi.to_string(),
        "--bits",
        &b,
        "--bits-format",
        "symbols",
        "--json",
    ]);
    let text = std::fs::read_to_string(&b).unwrap();
    let (e, off) = ser_text(&text, &src, 140);
    println!(
        "CLI chain: {} symbols, SER {e} at source offset {off} (copy starts at symbol 125), timing {}",
        text.len(),
        dm["timing"]
    );
    assert_eq!(e, 0.0);
    assert!((125..=126).contains(&off), "{off}");
    assert_eq!(hash(&w), h0, "source modified");
}

#[test]
fn count_freqs_cli_errors_and_hz_scale_metadata() {
    let d = dir("cf");
    let (w, pdf, cp, sh) = (
        p(&d, "f.wav"),
        p(&d, "pd.wav"),
        p(&d, "cp.wav"),
        p(&d, "sh.wav"),
    );
    ok(&[
        "gen", "fsk", "--sr", "8000", "--freq", "2000", "--baud", "100", "--levels", "4",
        "--shift", "200", "--dur", "6", "--snr", "25", "--format", "f32", "-o", &w,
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
    let good = json(&[
        "count-freqs",
        &pdf,
        "--lo",
        "1700",
        "--hi",
        "2300",
        "--json",
    ]);
    assert_eq!(good["grid"], 4);
    // Errors (SA messages): exit code ≠ 0 in every mode; with --json the JSON (ok:false) is
    // still printed on stdout (D-32).
    let json_any = |args: &[&str]| -> (bool, serde_json::Value) {
        let o = sa(args);
        let v = serde_json::from_slice(&o.stdout).unwrap();
        (o.status.success(), v)
    };
    for (lo, hi, needle) in [
        ("1700", "1700", "too close"),
        // 0.45 step from the 1700 line (1750, a quarter step, now snaps to it: the line just
        // outside the window is found by the wider second try, D-32).
        ("1790", "2300", "not on a line"),
        ("1700", "1900", "fewer than 4"),
    ] {
        let o = sa(&["count-freqs", &pdf, "--lo", lo, "--hi", hi]);
        let err = String::from_utf8_lossy(&o.stderr).to_string();
        println!(
            "count-freqs {lo}:{hi} → exit {:?}: {}",
            o.status.code(),
            err.trim()
        );
        assert!(!o.status.success());
        assert!(err.contains(needle), "{err}");
        let (success, j) = json_any(&["count-freqs", &pdf, "--lo", lo, "--hi", hi, "--json"]);
        assert!(!success, "{j}");
        assert_eq!(j["ok"], false);
    }
    // hz_scale travels through Copy (metadata), not through Shift.
    ok(&["op", "copy", &pdf, "--t", "1:5", "-o", &cp]);
    let c = json(&["count-freqs", &cp, "--lo", "1700", "--hi", "2300", "--json"]);
    assert_eq!(c["hz_scale"], true, "{c}");
    ok(&["op", "shift", &pdf, "--hz", "10", "-o", &sh]);
    let (success, s) = json_any(&["count-freqs", &sh, "--lo", "1700", "--hi", "2300", "--json"]);
    assert_eq!(success, s["ok"] == true, "{s}");
    println!("after Shift +10 Hz of the PD output: {s}");
    // Shifting the "keying voltage" destroys its levels (the DC of ≈ 2 kHz becomes a 10 Hz
    // oscillation): no grid, and if one were found it must not be labelled Hz.
    assert!(s["ok"] == false || s["hz_scale"] == false, "{s}");
    // fsk-params refuses a non-Hz file.
    let o = sa(&["fsk-params", &w, "--br", "100"]);
    assert!(!o.status.success());
}

/// D-14: the APCO preset and a custom map string on C4FM through the CLI; inversion flag.
#[test]
fn c4fm_cli_maps() {
    let d = dir("c4fm");
    let (c, cp, b1, b2, b3) = (
        p(&d, "c.wav"),
        p(&d, "cp.wav"),
        p(&d, "a.txt"),
        p(&d, "b.txt"),
        p(&d, "c.txt"),
    );
    ok(&[
        "gen", "c4fm", "--sr", "48000", "--freq", "12000", "--dur", "1", "--snr", "35", "--seed",
        "3", "--format", "f32", "-o", &c,
    ]);
    let (_, dibits) = sa_gen::c4fm(48_000.0, 12_000.0, 48_000, 0.5, 3);
    ok(&[
        "op",
        "phase-detector",
        &c,
        "--f",
        "8000:16000",
        "br=4800",
        "-o",
        &cp,
    ]);
    let base = [
        "demod", "mfsk", &cp, "--levels", "4", "--lo", "10200", "--hi", "13800",
    ];
    let run = |extra: &[&str], out: &str| {
        let mut a: Vec<&str> = base.to_vec();
        a.extend_from_slice(extra);
        a.extend_from_slice(&["--bits", out]);
        ok(&a);
        std::fs::read_to_string(out).unwrap()
    };
    let t_apco = run(&["--map", "apco25"], &b1);
    let t_custom = run(&["--map", "0:11,1:10,2:00,3:01"], &b2);
    assert_eq!(t_apco, t_custom, "preset = the same map typed as custom");
    let t_req = run(&["--map", "0:10,1:00,2:01,3:11"], &b3);
    // Align the APCO output with the source dibits.
    let src: String = dibits
        .iter()
        .map(|d| format!("{}{}", d >> 1, d & 1))
        .collect();
    let find = |t: &str| {
        (0..40)
            .map(|o| {
                let n = (t.len() / 2 - 2).min(src.len() / 2 - o);
                let e = (0..n)
                    .filter(|&i| t[2 * i..2 * i + 2] != src[2 * (o + i)..2 * (o + i) + 2])
                    .count();
                (e, o, n)
            })
            .min()
            .unwrap()
    };
    let (ea, oa, n) = find(&t_apco);
    let (er, _, _) = find(&t_req);
    println!(
        "CLI C4FM: APCO preset {ea}/{n} dibit errors (offset {oa}); D-14 example map: {er}/{n}"
    );
    assert_eq!(ea, 0);
}
