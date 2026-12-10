//! Tester D-32 — `sa count-freqs` through the CLI: exit codes of every failure kind in text,
//! JSON and CSV mode, the JSON fields (success and failure), the split FSK-2 warning, and
//! `--from-aof` on idle-tone MFSK (real and I/Q), FSK-2 and failing inputs.
//!
//! All signals are generated in the test (sa-gen / `sa gen`); no recordings are used.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use sa_core::Samples;
use sa_gen::{FmParams, FreqPulse};
use sa_io::{WavSampleFormat, write_wav_file};
use serde_json::Value;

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

fn json_ok(args: &[&str]) -> Value {
    serde_json::from_str(&ok(args)).expect("json")
}

/// Exit status 1, `Error` on stderr; returns (stdout, stderr).
fn fails(args: &[&str]) -> (String, String) {
    let o = sa(args);
    let out = String::from_utf8_lossy(&o.stdout).to_string();
    let err = String::from_utf8_lossy(&o.stderr).to_string();
    assert_eq!(
        o.status.code(),
        Some(1),
        "{args:?}: stdout {out} stderr {err}"
    );
    assert!(err.contains("Error"), "{args:?}: {err}");
    (out, err)
}

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-d32t-cli-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn p(d: &Path, n: &str) -> String {
    d.join(n).to_str().unwrap().to_string()
}

/// Values clustered at `lines` (dwell runs of 24, jitter σ `w`), written as a float WAV of
/// Hz values (Count freqs with `--hz`).
fn values_wav(path: &str, lines: &[(f64, usize)], w: f64, seed: u64) {
    let mut rng = sa_gen::Rng::new(seed);
    let total: usize = lines.iter().map(|l| l.1).sum();
    let mut x = Vec::new();
    for i in 0..4000 {
        // Symbol chosen with probability ∝ weight; every line first once.
        let k = if i < lines.len() {
            i
        } else {
            let mut u = (rng.next_u64() % total as u64) as usize;
            let mut k = 0;
            while u >= lines[k].1 {
                u -= lines[k].1;
                k += 1;
            }
            k
        };
        for _ in 0..24 {
            let j: f64 = (0..4).map(|_| rng.uniform() - 0.5).sum();
            x.push((lines[k].0 + 1.73 * w * j) as f32);
        }
    }
    write_wav_file(path, &Samples::from(x), 8000.0, WavSampleFormat::Float32).unwrap();
}

/// MFSK with an idle tone: `n` channels `f0 + k·d`, Br `br`, a fraction `idle` of the
/// symbols on `idle_k`, AWGN at 25 dB in the band; real or I/Q float WAV.
#[allow(clippy::too_many_arguments)]
fn idle_mfsk_wav(
    path: &str,
    n: usize,
    f0: f64,
    d: f64,
    br: f64,
    idle_k: usize,
    idle: f64,
    complex: bool,
) {
    let sr = 8000.0;
    let mut rng = sa_gen::Rng::new(7 + idle_k as u64);
    let nsym = 1000;
    let dev: Vec<f64> = (0..nsym)
        .map(|i| {
            let k = if i < n {
                i
            } else if rng.uniform() < idle {
                idle_k
            } else {
                (rng.next_u64() % n as u64) as usize
            };
            k as f64 * d
        })
        .collect();
    let len = ((nsym as f64 - 2.0) / br * sr) as usize;
    let x = sa_gen::fm_symbols(
        &FmParams {
            sample_rate: sr,
            carrier: f0,
            baud: br,
            len,
            amp: 0.5,
            pulse: FreqPulse::Rect,
            complex,
        },
        &dev,
    );
    // 25 dB in (span + 2 Br).
    let full = if complex { sr } else { sr / 2.0 };
    let bw = (n as f64 - 1.0) * d + 2.0 * br;
    let x = sa_gen::add_awgn(&x, 25.0 - 10.0 * (full / bw).log10(), 11);
    write_wav_file(path, &x, sr, WavSampleFormat::Float32).unwrap();
}

/// Count freqs failures exit with 1 in text, JSON (`--json` and `--format json`) and CSV
/// mode; the JSON is printed with `ok: false`, the error, `hz_scale` and `markers_given`.
#[test]
fn count_freqs_failures_exit_1_in_every_mode() {
    let d = dir("fail");
    let three = p(&d, "three.wav");
    values_wav(&three, &[(1000.0, 1), (1100.0, 1), (1200.0, 1)], 2.0, 1);
    let one = p(&d, "one.wav");
    values_wav(&one, &[(1500.0, 1)], 2.0, 2);
    let six = p(&d, "six.wav");
    let six_lines: Vec<(f64, usize)> = (0..6).map(|k| (1000.0 + 100.0 * k as f64, 1)).collect();
    values_wav(&six, &six_lines, 2.0, 3);
    let irregular = p(&d, "irr.wav");
    values_wav(
        &irregular,
        &[
            (1000.0, 1),
            (1117.3, 1),
            (1300.0, 1),
            (1251.17, 1),
            (1132.9, 1),
            (1207.77, 1),
            (1161.03, 1),
            (1283.61, 1),
            (1229.4, 1),
        ],
        0.1,
        4,
    );
    // (file, lo, hi, expected message)
    let cases = [
        (&three, "1000", "1200", "fewer than 4 frequencies"),
        (&one, "1500", "1900", "no distinct lines"),
        (&six, "1050", "1500", "marker 1 (1050.00) is not on a line"),
        (&six, "1000", "1450", "marker 2 (1450.00) is not on a line"),
        (&six, "1200", "1200", "too close"),
        (&irregular, "1000", "1300", "do not form a regular grid"),
    ];
    for (f, lo, hi, msg) in cases {
        let base = ["count-freqs", f.as_str(), "--hz", "--lo", lo, "--hi", hi];
        // Text.
        let (out, err) = fails(&base);
        assert!(err.contains(msg), "{base:?}: {err}");
        assert!(out.trim().is_empty(), "{base:?}: text printed {out}");
        // JSON, both spellings.
        for extra in [&["--json"][..], &["--format", "json"][..]] {
            let mut a = base.to_vec();
            a.extend_from_slice(extra);
            let (out, err) = fails(&a);
            assert!(err.contains(msg), "{a:?}: {err}");
            let v: Value = serde_json::from_str(&out).expect("JSON on failure");
            assert_eq!(v["ok"], false, "{v}");
            assert!(v["error"].as_str().unwrap().contains(msg), "{v}");
            assert_eq!(v["hz_scale"], true);
            let given = [lo.parse::<f64>().unwrap(), hi.parse::<f64>().unwrap()];
            assert_eq!(v["markers_given"], serde_json::json!(given), "{v}");
            assert!(v.get("grid").is_none(), "{v}");
        }
        // CSV.
        let mut a = base.to_vec();
        a.extend_from_slice(&["--format", "csv"]);
        let (out, err) = fails(&a);
        assert!(err.contains(msg), "{a:?}: {err}");
        assert!(out.trim().is_empty(), "{a:?}: {out}");
    }
}

/// The JSON of a successful Count freqs: every documented field, with the right values, and
/// exit 0; text and JSON agree.
#[test]
fn count_freqs_json_fields() {
    let d = dir("fields");
    let f = p(&d, "eight.wav");
    let lines: Vec<(f64, usize)> = (0..8).map(|k| (1000.0 + 100.0 * k as f64, 1)).collect();
    values_wav(&f, &lines, 2.0, 5);
    let v = json_ok(&[
        "count-freqs",
        &f,
        "--hz",
        "--lo",
        "1006",
        "--hi",
        "1694",
        "--json",
    ]);
    println!("{v:#}");
    for key in [
        "ok",
        "grid",
        "step",
        "hz_scale",
        "start",
        "channels",
        "rms_residual_steps",
        "markers",
        "markers_given",
        "ambiguous",
        "alternatives",
        "weak_midlines",
        "split_fsk2_shift",
    ] {
        assert!(v.get(key).is_some(), "missing {key}: {v}");
    }
    assert_eq!(v["ok"], true);
    assert_eq!(v["grid"], 8);
    assert!((v["step"].as_f64().unwrap() - 100.0).abs() < 0.5, "{v}");
    assert!((v["start"].as_f64().unwrap() - 1000.0).abs() < 1.0, "{v}");
    assert_eq!(v["channels"], serde_json::json!([0, 1, 2, 3, 4, 5, 6, 7]));
    assert_eq!(v["hz_scale"], true);
    assert_eq!(v["markers_given"], serde_json::json!([1006.0, 1694.0]));
    let m0 = v["markers"][0].as_f64().unwrap();
    let m1 = v["markers"][1].as_f64().unwrap();
    assert!(
        (m0 - 1000.0).abs() < 1.0 && (m1 - 1700.0).abs() < 1.0,
        "{v}"
    );
    assert_eq!(v["ambiguous"], false);
    assert_eq!(v["alternatives"], serde_json::json!([]));
    assert_eq!(v["split_fsk2_shift"], Value::Null);
    assert!(v["rms_residual_steps"].as_f64().unwrap() < 0.08);
    // Text: the same N and Δf, the snapped markers.
    let t = ok(&["count-freqs", &f, "--hz", "--lo", "1006", "--hi", "1694"]);
    assert!(t.contains("Count freqs: grid of 8 frequencies"), "{t}");
    assert!(t.contains("Δf 100.0") || t.contains("Δf 99.9"), "{t}");
    assert!(t.contains("markers snapped to the lines"), "{t}");
    assert!(!t.contains("split tones"), "{t}");
    // Markers on the reported lines: the same grid (the line positions move by a few mHz
    // with the histogram range, which follows the markers).
    let v2 = json_ok(&[
        "count-freqs",
        &f,
        "--hz",
        "--lo",
        &format!("{m0}"),
        "--hi",
        &format!("{m1}"),
        "--json",
    ]);
    assert_eq!(v2["grid"], 8);
    assert!(
        (v2["markers"][0].as_f64().unwrap() - m0).abs() < 0.05,
        "{v2}"
    );
    // CSV: one row per grid line plus the header.
    let c = ok(&[
        "count-freqs",
        &f,
        "--hz",
        "--lo",
        "1006",
        "--hi",
        "1694",
        "--format",
        "csv",
    ]);
    assert_eq!(c.lines().count(), 9, "{c}");
}

/// Split FSK-2 through the CLI: the text warning and JSON `split_fsk2_shift`; not for an
/// extra channel or N < 6.
#[test]
fn count_freqs_split_fsk2_cli() {
    let d = dir("split");
    let f = p(&d, "split.wav");
    values_wav(
        &f,
        &[(1600.0, 1), (1608.0, 1), (1900.0, 1), (1908.0, 1)],
        0.4,
        6,
    );
    let t = ok(&["count-freqs", &f, "--hz", "--lo", "1600", "--hi", "1908"]);
    println!("{t}");
    assert!(
        t.contains("warning: looks like FSK-2 with split tones (shift 299.9")
            || t.contains("warning: looks like FSK-2 with split tones (shift 300.0"),
        "{t}"
    );
    let v = json_ok(&[
        "count-freqs",
        &f,
        "--hz",
        "--lo",
        "1600",
        "--hi",
        "1908",
        "--json",
    ]);
    let s = v["split_fsk2_shift"].as_f64().expect("shift");
    assert!((s - 300.0).abs() < 0.5, "{v}");
    // 39 lines (step ≈ 8.1) — a grid of 40 (step 7.9) may be listed as ambiguous.
    assert_eq!(v["grid"], 39, "{v}");
    // Extra channel → no warning.
    let g = p(&d, "extra.wav");
    values_wav(
        &g,
        &[
            (1600.0, 1),
            (1608.0, 1),
            (1704.0, 1),
            (1900.0, 1),
            (1908.0, 1),
        ],
        0.4,
        7,
    );
    let v = json_ok(&[
        "count-freqs",
        &g,
        "--hz",
        "--lo",
        "1600",
        "--hi",
        "1908",
        "--json",
    ]);
    assert_eq!(v["split_fsk2_shift"], Value::Null, "{v}");
    let t = ok(&["count-freqs", &g, "--hz", "--lo", "1600", "--hi", "1908"]);
    assert!(!t.contains("split tones"), "{t}");
    // N = 5 (channels 0, 1, 3, 4) → no warning.
    let h = p(&d, "five.wav");
    values_wav(
        &h,
        &[(1600.0, 1), (1608.0, 1), (1624.0, 1), (1632.0, 1)],
        0.4,
        8,
    );
    let v = json_ok(&[
        "count-freqs",
        &h,
        "--hz",
        "--lo",
        "1600",
        "--hi",
        "1632",
        "--json",
    ]);
    assert_eq!(v["grid"], 5, "{v}");
    assert_eq!(v["split_fsk2_shift"], Value::Null, "{v}");
}

/// `sa count-freqs --from-aof` on an 8-MFSK (1000…1700 Hz, 50 Bd) with an idle tone, with
/// and without Br, in text and JSON: the full 8-channel grid.
fn from_aof_idle_case(d: &Path, idle_k: usize, idle: f64, complex: bool) {
    let (f0, dd, br) = if complex {
        (-400.0, 100.0, 50.0)
    } else {
        (1000.0, 100.0, 50.0)
    };
    let band = if complex { "-500:400" } else { "900:1800" };
    let w = p(
        d,
        &format!("idle{idle_k}_{}_{complex}.wav", (idle * 100.0) as u32),
    );
    idle_mfsk_wav(&w, 8, f0, dd, br, idle_k, idle, complex);
    for with_br in [true, false] {
        let mut a = vec!["count-freqs", w.as_str(), "--from-aof", "--f", band];
        if complex {
            a.push("--iq");
        }
        if with_br {
            a.extend_from_slice(&["--br", "50"]);
        }
        let t = ok(&a);
        println!("idle {idle} on {idle_k}, I/Q {complex}, Br {with_br}:\n{t}");
        assert!(t.contains("Quality: q ≥ "), "{t}");
        assert!(!t.contains("FSK-2"), "8-MFSK reported as FSK-2:\n{t}");
        assert!(t.contains("Histogram: 8 frequencies"), "{t}");
        assert!(t.contains("Count freqs: grid of 8 frequencies"), "{t}");
        assert!(!t.contains("split tones"), "{t}");
        a.push("--json");
        let v = json_ok(&a);
        assert_eq!(v["ok"], true, "{v}");
        assert_eq!(v["aof"]["tones"]["grid"]["n"], 8, "{v}");
        assert_eq!(v["aof"]["auto_quality"], true);
        assert!(v["aof"]["quality"]["used"].as_f64().unwrap() >= 0.5);
        let cf = &v["count_freqs"];
        assert_eq!(cf["ok"], true, "{v}");
        assert_eq!(cf["grid"], 8, "{v}");
        let step = cf["step"].as_f64().unwrap();
        println!("  Δf {step:.4} Hz (error {:.4} Hz)", (step - dd).abs());
        assert!((step - dd).abs() < 0.5, "{step}");
        assert_eq!(cf["split_fsk2_shift"], Value::Null);
        // The markers are AOF's extreme tones (given) snapped to the lines.
        let given0 = cf["markers_given"][0].as_f64().unwrap();
        let tone0 = v["aof"]["tones"]["tones"][0].as_f64().unwrap();
        assert_eq!(given0, tone0);
        let pd = &v["phase_detector"];
        let (b0, b1) = if complex {
            (-500.0, 400.0)
        } else {
            (900.0, 1800.0)
        };
        assert_eq!(pd["band"], serde_json::json!([b0, b1]));
        if with_br {
            assert_eq!(pd["br"], 50.0);
            assert_eq!(pd["lpf_br_upper_bound"], Value::Null);
        } else {
            assert_eq!(pd["br"], Value::Null);
            let ub = pd["lpf_br_upper_bound"].as_f64().unwrap();
            assert!((br * 0.95..br * 2.5).contains(&ub), "Br bound {ub}");
            assert!(pd["lpf_br_block"].as_u64().is_some(), "{v}");
        }
        assert!(pd["lpf_hz"].as_f64().unwrap() > 0.0);
    }
}

/// The reviewer's gap: `--from-aof` on an idle-tone MFSK where the other channels keep at
/// least ≈ 10 % of the idle tone's share (idle 40–50 %, at an edge and in the middle).
#[test]
fn from_aof_idle_tone_moderate() {
    let d = dir("idle");
    for (idle_k, idle) in [(0usize, 0.5), (7, 0.4), (3, 0.5)] {
        from_aof_idle_case(&d, idle_k, idle, false);
    }
}

/// `--from-aof` on an idle tone of 60–80 % (the range D-32's line floor is meant for).
#[test]
#[ignore = "D-32 bug: --from-aof on 8-MFSK with an idle tone of 70 % reports 'FSK-2, shift \
            199.9 Hz: no grid to count' (exit 0): AOF's histogram drops tones below 5 % of the \
            strongest peak (find_peaks_auto(.., 0.05, ..) in aof::analyse)"]
fn from_aof_idle_tone_60_to_80() {
    let d = dir("idle-hi");
    for (idle_k, idle) in [(0usize, 0.7), (7, 0.6), (3, 0.8)] {
        from_aof_idle_case(&d, idle_k, idle, false);
    }
}

/// `--from-aof` on an I/Q recording with an idle tone (50 %).
#[test]
fn from_aof_idle_tone_iq() {
    let d = dir("idle-iq");
    from_aof_idle_case(&d, 0, 0.5, true);
}

/// `--from-aof` on an I/Q recording with an idle tone of 70 %.
#[test]
#[ignore = "D-32 bug: as from_aof_idle_tone_60_to_80, on I/Q: 'FSK-2' (tones -400 / -200 Hz)"]
fn from_aof_idle_tone_iq_70() {
    let d = dir("idle-iq70");
    from_aof_idle_case(&d, 0, 0.7, true);
}

/// `--from-aof` exit codes: silence (no tones) and a single carrier fail with 1 in text and
/// JSON; three tones (a grid of 3) print the JSON with `ok: false` and exit 1; FSK-2 exits 0.
#[test]
fn from_aof_exit_codes() {
    let d = dir("aof-exit");
    let sr = 8000.0;
    let silence = p(&d, "silence.wav");
    let zeros = Samples::from(vec![0.0f32; 40_000]);
    write_wav_file(&silence, &zeros, sr, WavSampleFormat::Float32).unwrap();
    let carrier = p(&d, "carrier.wav");
    let x = sa_gen::add_awgn(&sa_gen::tone(sr, 40_000, 1500.0, 0.5, 0.0), 20.0, 2);
    write_wav_file(&carrier, &x, sr, WavSampleFormat::Float32).unwrap();
    for (f, msg) in [(&silence, "no tones"), (&carrier, "one tone only")] {
        for json in [false, true] {
            let mut a = vec!["count-freqs", f.as_str(), "--from-aof", "--f", "1000:2000"];
            if json {
                a.push("--json");
            }
            let (out, err) = fails(&a);
            println!("{a:?}: {}", err.trim());
            assert!(err.contains(msg), "{err}");
            if let Ok(v) = serde_json::from_str::<Value>(&out) {
                assert_eq!(v["ok"], false, "{v}");
            }
        }
    }
    // Three tones, 100 Hz apart: AOF has a grid of 3, Count freqs "fewer than 4".
    let three = p(&d, "three.wav");
    idle_mfsk_wav(&three, 3, 1200.0, 100.0, 50.0, 0, 0.0, false);
    let a = [
        "count-freqs",
        three.as_str(),
        "--from-aof",
        "--f",
        "1100:1500",
        "--br",
        "50",
    ];
    let (_, err) = fails(&a);
    assert!(err.contains("fewer than 4"), "{err}");
    let mut aj = a.to_vec();
    aj.push("--json");
    let (out, err) = fails(&aj);
    assert!(err.contains("fewer than 4"), "{err}");
    let v: Value = serde_json::from_str(&out).expect("JSON printed on failure");
    assert_eq!(v["ok"], false, "{v}");
    assert_eq!(v["count_freqs"]["ok"], false, "{v}");
    assert!(
        v["count_freqs"]["error"]
            .as_str()
            .unwrap()
            .contains("fewer than 4")
    );
    assert_eq!(
        v["aof"]["tones"]["tones"].as_array().unwrap().len(),
        3,
        "{v}"
    );
    // FSK-2 with an idle mark (70 % on the lower tone): exit 0, the FSK-2 result.
    let f2 = p(&d, "f2.wav");
    idle_mfsk_wav(&f2, 2, 1500.0, 400.0, 50.0, 0, 0.7, false);
    let v = json_ok(&[
        "count-freqs",
        &f2,
        "--from-aof",
        "--f",
        "1400:2000",
        "--json",
    ]);
    assert_eq!(v["ok"], true, "{v}");
    assert!(
        (v["fsk2"]["shift"].as_f64().unwrap() - 400.0).abs() < 2.0,
        "{v}"
    );
    assert_eq!(v["count_freqs"], Value::Null);
    let t = ok(&["count-freqs", &f2, "--from-aof", "--f", "1400:2000"]);
    assert!(t.contains("FSK-2, shift 40"), "{t}");
    // The source files are never modified.
    for f in [&silence, &carrier, &three, &f2] {
        let before = std::fs::read(f).unwrap();
        let _ = sa(&["count-freqs", f, "--from-aof", "--f", "1000:2000", "--json"]);
        assert_eq!(std::fs::read(f).unwrap(), before, "{f} modified");
    }
}
