//! Tester M6 — CLI: the §13.6 OFDM chain through the `sa` binary
//! (gen → [copy → shift_down] → find-ct → adp → k-list → resample to Fd → find-ct → adp →
//! channels), I/Q input, graceful failures, and the source file never modified.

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
    let s = ok(args);
    serde_json::from_str(&s).unwrap_or_else(|e| panic!("{args:?}: {e}\n{s}"))
}

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-m6t-cli-{tag}-{}", std::process::id()));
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

fn f(v: &serde_json::Value) -> f64 {
    v.as_f64().unwrap_or_else(|| panic!("not a number: {v}"))
}

const MIL39_BR: f64 = 43.298284;

/// §13.6 on MIL-188-110B-39 recorded at 8000 Hz (Fd = 7014.32 Hz), 20 dB SNR.
#[test]
fn ofdm_chain_mil39_8000() {
    let d = dir("mil39");
    let src = p(&d, "src.wav");
    ok(&[
        "gen", "ofdm", "--preset", "mil39", "--sr", "8000", "--dur", "20", "--snr", "20", "--amp",
        "0.3", "--offset", "-4.1", "--format", "f32", "-o", &src,
    ]);
    let h0 = hash(&src);
    // Find CT: LS ≈ 162·8000/Fd = 184.77, LU ≈ 145.99.
    let v = json(&["ofdm", "find-ct", &src, "--json"]);
    let c = &v["candidates"][0];
    let (lu, lg, ls) = (
        c["lu"].as_u64().unwrap(),
        c["lg"].as_u64().unwrap(),
        c["ls"].as_u64().unwrap(),
    );
    eprintln!(
        "find-ct: LU {lu} LG {lg} LS {ls}, Am {}, {} s",
        c["am"], v["elapsed_s"]
    );
    assert!(
        (184..=186).contains(&ls) && (145..=147).contains(&lu),
        "{c}"
    );
    let stability = v["stability"].clone();
    // ADP.
    let (lus, lgs, lss) = (lu.to_string(), lg.to_string(), ls.to_string());
    let a = json(&[
        "ofdm", "adp", &src, "--lu", &lus, "--lg", &lgs, "--ls", &lss, "--json",
    ]);
    let br = f(&a["br"]);
    let shift = f(&a["shift"]);
    let rel = (br - MIL39_BR).abs() / MIL39_BR;
    eprintln!(
        "adp: Br {br:.6} (rel {rel:.2e}), Shift {shift:.4}, K {}, offset {}, channels {}",
        a["k"], a["offset_hz"], a["channels"]
    );
    assert!(rel < 1e-5, "Br {br}");
    assert_eq!(a["channels"], 39);
    assert!((f(&a["k"]) - 17.0 / 64.0).abs() < 2e-3);
    // List of K: K 17/64 with the MIL hint first.
    let brs = format!("{br}");
    let shs = format!("{shift}");
    let k = json(&[
        "ofdm", "k-list", &src, "--br", &brs, "--shift", &shs, "--json",
    ]);
    let e0 = &k["entries"][0];
    eprintln!("k-list top: {e0}");
    assert_eq!(e0["k_frac"], serde_json::json!([17, 64]));
    assert!(
        e0["magic"]
            .as_str()
            .unwrap_or("")
            .contains("MIL-188-110B-39")
    );
    // Resample to the top Fd and repeat (inside k-list).
    let fd_wav = p(&d, "fd.wav");
    let r = json(&[
        "ofdm",
        "k-list",
        &src,
        "--br",
        &brs,
        "--shift",
        &shs,
        "--resample",
        "1",
        "-o",
        &fd_wav,
        "--json",
    ]);
    let rs = &r["resampled"];
    eprintln!(
        "resampled: Fd {}, Find CT {}/{}, br_change {}",
        rs["fd"], rs["find_ct"]["lu"], rs["find_ct"]["lg"], rs["br_change"]
    );
    assert_eq!(rs["find_ct"]["lu"], e0["lu"]);
    assert_eq!(rs["find_ct"]["lg"], e0["lg"]);
    assert!(f(&rs["br_change"]) < 5e-6);
    assert!(Path::new(&fd_wav).exists());
    // Repeat by hand on the saved file: integer LU/LG.
    let v2 = json(&["ofdm", "find-ct", &fd_wav, "--json"]);
    let c2 = &v2["candidates"][0];
    assert_eq!((&c2["lu"], &c2["lg"]), (&e0["lu"], &e0["lg"]), "{c2}");
    let (lu2, lg2) = (c2["lu"].to_string(), c2["lg"].to_string());
    let a2 = json(&["ofdm", "adp", &fd_wav, "--lu", &lu2, "--lg", &lg2, "--json"]);
    let change = (f(&a2["br"]) - br).abs() / br;
    eprintln!(
        "adp at Fd: Br {} change {change:.2e}, channels {}",
        a2["br"], a2["channels"]
    );
    assert!(change < 5e-6);
    assert_eq!(a2["channels"], 39);
    assert!((f(&a2["lu_frac"]) - c2["lu"].as_f64().unwrap()).abs() < 0.05);
    // Channels: MIL-39 is DQPSK (from phase 0 → QPSK-looking absolute points), no pilots.
    let ch = json(&[
        "ofdm",
        "channels",
        &fd_wav,
        "--lu",
        &lu2,
        "--lg",
        &lg2,
        "--bin",
        "20",
        "--relative",
        "--json",
    ]);
    eprintln!(
        "channels: {} bins, dominant {}, model {}, rel clusters {}",
        ch["channel_bins"].as_array().unwrap().len(),
        ch["dominant_modulation"],
        ch["model"],
        ch["constellation"]["clusters"]
    );
    assert_eq!(ch["channel_bins"].as_array().unwrap().len(), 39);
    let dm = ch["dominant_modulation"].as_str().unwrap();
    // Carrier off grid (offset −4.1 Hz): QPSK/DQPSK or the combined class, never π/4-DQPSK.
    assert!(
        matches!(dm, "Qpsk" | "Dqpsk" | "QpskOrPi4" | "DqpskOrPi4"),
        "{dm}"
    );
    assert_eq!(ch["model"], "A");
    assert_eq!(ch["constellation"]["clusters"], 4);
    // Text outputs.
    let t = ok(&["ofdm", "find-ct", &src, "--by-k", "--top", "5"]);
    assert!(t.contains("Find CT:") && t.contains("Stability"), "{t}");
    let t = ok(&["ofdm", "calc", "--shift", &shs, "--br", &brs, "--n", "39"]);
    assert!(t.contains("LU"), "{t}");
    // The source is never modified.
    assert_eq!(hash(&src), h0);
    let _ = std::fs::remove_dir_all(&d);
    // O-5: the correct triangle of a record at SR ≠ Fd must be reported stable (the CLI checks
    // it with the integer LS of the candidate, so it drifts by (LS − LS_true) per symbol).
    assert_eq!(
        stability["stable"], true,
        "stability of the right triangle: {stability}"
    );
}

/// §13.6 front part: copy a V fragment, shift the band down (op shift_down), then Find CT on the
/// result still finds the K of CIS-12 and ADP the 12 channels.
#[test]
fn ofdm_chain_copy_shift_down() {
    let d = dir("cis12");
    let src = p(&d, "src.wav");
    ok(&[
        "gen", "ofdm", "--preset", "cis12", "--sr", "8000", "--dur", "25", "--snr", "25",
        "--format", "f32", "-o", &src,
    ]);
    let h0 = hash(&src);
    let cp = p(&d, "copy.wav");
    ok(&["op", "copy", &src, "--t", "2:22", "-o", &cp]);
    let sd = p(&d, "sd.wav");
    let o = sa(&["op", "shift_down", &cp, "--f", "500:3300", "-o", &sd]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let v = json(&["ofdm", "find-ct", &sd, "--json"]);
    let c = &v["candidates"][0];
    eprintln!("after copy+shift_down: {c}");
    let k = f(&c["k"]);
    assert!((k - 2.0 / 3.0).abs() < 0.03, "{c}");
    let a = json(&[
        "ofdm",
        "adp",
        &sd,
        "--lu",
        &c["lu"].to_string(),
        "--lg",
        &c["lg"].to_string(),
        "--ls",
        &c["ls"].to_string(),
        "--json",
    ]);
    eprintln!(
        "adp: Br {} channels {} SR {}",
        a["br"], a["channels"], a["sr"]
    );
    assert!((f(&a["br"]) - 120.0).abs() / 120.0 < 1e-5);
    assert_eq!(a["channels"], 12);
    assert_eq!(hash(&src), h0);
    let _ = std::fs::remove_dir_all(&d);
}

/// I/Q (stereo WAV, --iq) input with channels on both sides of DC.
#[test]
fn ofdm_iq_input() {
    let d = dir("iq");
    let src = p(&d, "iq.wav");
    ok(&[
        "gen",
        "ofdm",
        "--preset",
        "windrm",
        "--sr",
        "8000",
        "--dur",
        "15",
        "--complex",
        "--first-bin",
        "-25",
        "--offset",
        "-11.7",
        "--snr",
        "20",
        "--format",
        "f32",
        "-o",
        &src,
    ]);
    let v = json(&["ofdm", "find-ct", &src, "--iq", "--json"]);
    let c = &v["candidates"][0];
    assert!((f(&c["k"]) - 0.25).abs() < 0.01, "{c}");
    let a = json(&[
        "ofdm",
        "adp",
        &src,
        "--iq",
        "--lu",
        &c["lu"].to_string(),
        "--lg",
        &c["lg"].to_string(),
        "--ls",
        &c["ls"].to_string(),
        "--json",
    ]);
    eprintln!(
        "I/Q: Br {} offset {} channels {} bins {}..{}",
        a["br"], a["offset_hz"], a["channels"], a["first_bin"], a["last_bin"]
    );
    assert!((f(&a["br"]) - 37.495728).abs() / 37.495728 < 1e-5);
    assert!((f(&a["offset_hz"]) + 11.7).abs() < 0.1);
    assert_eq!(a["channels"], 51);
    assert!(f(&a["first_bin"]) < 0.0 && f(&a["last_bin"]) > 0.0);
    let _ = std::fs::remove_dir_all(&d);
}

/// Graceful failures: non-zero exit, a message, no panic.
#[test]
fn ofdm_cli_errors() {
    let d = dir("err");
    let src = p(&d, "t2.wav");
    ok(&[
        "gen", "ofdm", "--preset", "test2", "--sr", "6400", "--dur", "3", "--format", "f32", "-o",
        &src,
    ]);
    let short = p(&d, "short.wav");
    ok(&[
        "gen", "ofdm", "--preset", "test2", "--sr", "6400", "--dur", "0.01", "--format", "f32",
        "-o", &short,
    ]);
    let junk = p(&d, "junk.wav");
    std::fs::write(&junk, b"RIFF\x10\x00\x00\x00WAVEfmt garbage").unwrap();
    let bad: &[&[&str]] = &[
        &[
            "ofdm", "find-ct", &src, "--min-br", "300", "--max-br", "100",
        ],
        &["ofdm", "find-ct", &src, "--symbols", "1"],
        &["ofdm", "find-ct", &junk],
        &["ofdm", "find-ct", "/nonexistent/x.wav"],
        &["ofdm", "adp", &src, "--lu", "0", "--lg", "16"],
        &["ofdm", "k-list", &src, "--br", "0", "--shift", "80"],
        &[
            "ofdm",
            "k-list",
            &src,
            "--br",
            "66.67",
            "--shift",
            "80",
            "--resample",
            "999",
        ],
        &["ofdm", "calc", "--shift", "80"],
        &["ofdm", "channels", &src, "--lu", "2", "--lg", "1"],
        &["gen", "ofdm", "--preset", "bogus", "-o", &p(&d, "x.wav")],
        &[
            "gen",
            "ofdm",
            "--modulation",
            "qam1024",
            "-o",
            &p(&d, "x.wav"),
        ],
    ];
    for args in bad {
        let o = sa(args);
        let err = String::from_utf8_lossy(&o.stderr);
        eprintln!(
            "{args:?} → {:?}: {}",
            o.status.code(),
            err.lines().next().unwrap_or("")
        );
        assert!(!o.status.success(), "{args:?} should fail");
        assert!(!err.contains("panicked"), "{args:?} panicked: {err}");
        assert!(!err.trim().is_empty(), "{args:?}: no message");
    }
    // One symbol only (96 samples): an error, or no candidate with Am above 1 (Am is
    // documented as normalized 0…1).
    let o = sa(&["ofdm", "find-ct", &short, "--json"]);
    if o.status.success() {
        let v: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
        let ams: Vec<f64> = v["candidates"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| f(&c["am"]))
            .collect();
        eprintln!("1-symbol file: {} candidates, Am {ams:?}", ams.len());
        assert!(
            ams.iter().all(|&a| a <= 1.0 + 1e-6),
            "Am > 1 on a 1-symbol file: {ams:?}"
        );
    }
    // Noise only: success, either no triangle or a weak one.
    let noise = p(&d, "noise.wav");
    ok(&[
        "gen", "noise", "--sr", "8000", "--dur", "5", "--amp", "0.2", "--format", "f32", "-o",
        &noise,
    ]);
    let o = sa(&["ofdm", "find-ct", &noise]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    // Each = 0 / Start+ beyond Each do not crash.
    let o = sa(&[
        "ofdm",
        "channels",
        &src,
        "--lu",
        "80",
        "--lg",
        "16",
        "--bin",
        "10",
        "--each",
        "0",
        "--start-plus",
        "7",
    ]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let _ = std::fs::remove_dir_all(&d);
}

/// M6.1: `--assume-k` with malformed values (graceful failure, no panic), and the JSON fields
/// `reliability`, `assumed_k`, `rotation_assumed` of `adp` (accepted, refused, absent) and
/// the reliability of `channels`.
#[test]
fn assume_k_cli_and_json_fields() {
    let d = dir("assumek");
    let src = p(&d, "mil.wav");
    ok(&[
        "gen", "ofdm", "--preset", "mil39", "--at-fd", "--dur", "20", "--snr", "20", "--offset",
        "3.1", "--format", "f32", "-o", &src,
    ]);
    let base = ["ofdm", "adp", src.as_str(), "--lu", "128", "--lg", "34"];
    for bad in [
        "",
        "abc",
        "17",
        "17/",
        "/64",
        "17/0",
        "0/64",
        "-1/4",
        "1/-4",
        "1.5/4",
        "1/4/5",
        "99999999999999999999/1",
        "1/4x",
    ] {
        let mut a: Vec<&str> = base.to_vec();
        a.push("--assume-k");
        a.push(bad);
        let o = sa(&a);
        let err = String::from_utf8_lossy(&o.stderr);
        eprintln!(
            "--assume-k {bad:?} → exit {:?}: {}",
            o.status.code(),
            err.lines().next().unwrap_or("")
        );
        assert!(!o.status.success(), "--assume-k {bad:?} accepted");
        assert!(!err.contains("panicked"), "{bad:?}: {err}");
    }
    // M6.1 round 3 contract. 40 dB: the assumed K tightens U → used (`assumed_k` set,
    // method "assuming K"). 20 dB: no gain → CP headline, `assumed_k` null,
    // `assumed_no_gain` set, text "Assumed K not used: …".
    let hi = p(&d, "mil40.wav");
    ok(&[
        "gen", "ofdm", "--preset", "mil39", "--at-fd", "--dur", "20", "--snr", "40", "--offset",
        "3.1", "--format", "f32", "-o", &hi,
    ]);
    let run = |file: &str, k: Option<&str>| -> serde_json::Value {
        let mut a: Vec<&str> = vec!["ofdm", "adp", file, "--lu", "128", "--lg", "34"];
        if let Some(k) = k {
            a.push("--assume-k");
            a.push(k);
        }
        a.push("--json");
        json(&a)
    };
    let show = |what: &str, v: &serde_json::Value| {
        eprintln!(
            "adp {what}: reliability {} assumed_k {} no_gain {} rotation_assumed {} method {} \
             offset {} ± {} (CP ± {})",
            v["reliability"],
            v["assumed_k"],
            v["assumed_no_gain"],
            v["rotation_assumed"],
            v["offset_method"],
            v["offset_hz"],
            v["offset_unc_hz"],
            v["offset_coarse_unc_hz"]
        );
        for key in [
            "reliability",
            "assumed_k",
            "assumed_no_gain",
            "rotation_assumed",
        ] {
            assert!(v.get(key).is_some(), "{what}: no {key} field");
        }
        assert_eq!(v["reliability"], "Reliable", "{what}");
    };
    // 40 dB, correct K: used.
    let used = run(&hi, Some("17/64"));
    show("40 dB 17/64", &used);
    assert_eq!(used["assumed_k"], serde_json::json!([17, 64]));
    assert!(used["assumed_no_gain"].is_null());
    assert!(used["rotation_assumed"].is_boolean());
    assert!(
        used["offset_method"]
            .as_str()
            .unwrap()
            .contains("assuming K")
    );
    assert!((f(&used["offset_hz"]) - 3.1).abs() < 0.01);
    assert!(f(&used["offset_unc_hz"]) <= f(&used["offset_coarse_unc_hz"]));
    // Unreduced and spaced forms give the same K.
    assert_eq!(
        run(&hi, Some("34/128"))["assumed_k"],
        serde_json::json!([17, 64])
    );
    assert_eq!(
        run(&hi, Some("17 / 64"))["assumed_k"],
        serde_json::json!([17, 64])
    );
    // 20 dB, correct K: no gain → CP headline.
    let nogain = run(&src, Some("17/64"));
    let none = run(&src, None);
    show("20 dB 17/64", &nogain);
    show("20 dB none", &none);
    assert!(nogain["assumed_k"].is_null(), "{}", nogain["assumed_k"]);
    assert_eq!(nogain["offset_method"], "CP");
    assert_eq!(nogain["rotation_assumed"], false);
    assert!(nogain["symbol_rotation"].is_null());
    let msg = nogain["assumed_no_gain"].as_str().unwrap_or("");
    assert!(msg.contains("adds no precision"), "{msg}");
    assert_eq!(
        nogain["offset_hz"], none["offset_hz"],
        "CP headline = no assumption"
    );
    let t = ok(&[
        "ofdm",
        "adp",
        &src,
        "--lu",
        "128",
        "--lg",
        "34",
        "--assume-k",
        "17/64",
    ]);
    assert!(t.contains("Assumed K not used"), "{t}");
    let t40 = ok(&[
        "ofdm",
        "adp",
        &hi,
        "--lu",
        "128",
        "--lg",
        "34",
        "--assume-k",
        "17/64",
    ]);
    assert!(!t40.contains("Assumed K not used"), "{t40}");
    // Wrong K (far): refused at both SNRs, never used.
    for file in [&src, &hi] {
        let refd = run(file, Some("1/4"));
        show("1/4", &refd);
        assert!(refd["assumed_k"].is_null() && refd["assumed_no_gain"].is_null());
        assert_eq!(refd["rotation_assumed"], false);
        assert!(
            refd["warnings"].to_string().contains("refused"),
            "{}",
            refd["warnings"]
        );
    }
    assert!(none["assumed_k"].is_null() && none["assumed_no_gain"].is_null());
    // Channels: reliability present.
    let ch = json(&[
        "ofdm",
        "channels",
        &hi,
        "--lu",
        "128",
        "--lg",
        "34",
        "--assume-k",
        "17/64",
        "--json",
    ]);
    eprintln!(
        "channels 40 dB 17/64: reliability {} dominant {} params.symbol_rotation {}",
        ch["reliability"], ch["dominant_modulation"], ch["params"]["symbol_rotation"]
    );
    assert!(ch.get("reliability").is_some());
    let _ = std::fs::remove_dir_all(&d);
}
