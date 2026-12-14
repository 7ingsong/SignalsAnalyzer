//! Tester, GitHub #25 stage 2 (P-44): `sa pp-quality` beyond the developer's golden — I/Q
//! input (stereo WAV with `--iq`, RAW cf32), QAM-16, text / JSON agreement, silence (no good
//! segment), the source file left untouched, and failures without panics on bad input
//! (missing / malformed files, bad options, impossible parameters).

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::{Duration, Instant};

fn run(args: &[&str]) -> Output {
    let t0 = Instant::now();
    let o = Command::new(env!("CARGO_BIN_EXE_sa"))
        .args(args)
        .output()
        .expect("failed to run sa");
    assert!(
        t0.elapsed() < Duration::from_secs(60),
        "{args:?}: took {:?}",
        t0.elapsed()
    );
    o
}

fn ok(args: &[&str]) -> String {
    let o = run(args);
    assert!(
        o.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    String::from_utf8(o.stdout).unwrap()
}

/// The command fails cleanly: non-zero exit (not a signal / panic), a message on stderr.
fn fails(args: &[&str]) -> String {
    let o = run(args);
    let err = String::from_utf8_lossy(&o.stderr).to_string();
    assert!(
        !o.status.success(),
        "{args:?} succeeded: {}",
        String::from_utf8_lossy(&o.stdout)
    );
    assert!(o.status.code().is_some(), "{args:?}: killed by a signal");
    assert!(!err.contains("panicked"), "{args:?}: panic: {err}");
    assert!(!err.trim().is_empty(), "{args:?}: no message");
    err
}

fn dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-pp44t-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[allow(clippy::too_many_arguments)]
fn shaped(
    c: sa_gen::Constellation,
    sr: f64,
    br: f64,
    fc: f64,
    len: usize,
    complex: bool,
    seed: u64,
) -> sa_core::Samples {
    sa_gen::shaped(&sa_gen::ShapedParams {
        constellation: c,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: sr,
        carrier: fc,
        baud: br,
        len,
        amp: 0.3,
        complex,
        seed,
    })
}

/// `x` at `clean` dB before `cut`, `noisy` dB after it.
fn halves(x: &sa_core::Samples, cut: usize, clean: f64, noisy: f64) -> sa_core::Samples {
    let a = sa_gen::add_awgn(x, clean, 1);
    let b = sa_gen::add_awgn(x, noisy, 2);
    match (&a, &b) {
        (sa_core::Samples::Real(a), sa_core::Samples::Real(b)) => {
            let v: Vec<f32> = (0..a.len())
                .map(|i| if i < cut { a[i] } else { b[i] })
                .collect();
            sa_core::Samples::Real(v.into())
        }
        (sa_core::Samples::Complex(a), sa_core::Samples::Complex(b)) => {
            let v: Vec<sa_core::Complex32> = (0..a.len())
                .map(|i| if i < cut { a[i] } else { b[i] })
                .collect();
            sa_core::Samples::Complex(v.into())
        }
        _ => unreachable!(),
    }
}

fn write_wav(path: &Path, s: &sa_core::Samples, sr: f64) {
    sa_io::write_wav_file(path, s, sr, sa_io::WavSampleFormat::Float32).unwrap();
}

/// (start_s, end_s, snr_db, locked, floor) rows of the text output.
fn rows(t: &str) -> Vec<(f64, f64, f64, u8, u8)> {
    t.lines()
        .filter(|l| !l.starts_with('#') && !l.starts_with("time_s") && !l.trim().is_empty())
        .map(|l| {
            let c: Vec<&str> = l.split(',').collect();
            assert_eq!(c.len(), 5, "{l}");
            (
                c[0].parse().unwrap(),
                c[1].parse().unwrap(),
                c[2].parse().unwrap(),
                c[3].parse().unwrap(),
                c[4].parse().unwrap(),
            )
        })
        .collect()
}

/// I/Q stereo WAV (`--iq`) of QPSK with a noisy second half; the text rows and the JSON blocks
/// agree (count, times, values to the printed precision, flags); the best segment is the clean
/// half; the source file is not modified.
#[test]
fn iq_wav_text_and_json_agree_and_file_untouched() {
    let d = dir("iq");
    let (sr, len) = (8000.0, 96_000);
    let x = shaped(
        sa_gen::Constellation::Qpsk,
        sr,
        1000.0,
        -600.0,
        len,
        true,
        3,
    );
    let f = d.join("iq.wav");
    write_wav(&f, &halves(&x, len / 2, 25.0, 2.0), sr);
    let before = std::fs::read(&f).unwrap();
    let fs = f.to_str().unwrap();
    let base = [
        "pp-quality",
        fs,
        "--iq",
        "--fc",
        "-600",
        "--br",
        "1000",
        "--n-ary",
        "4",
    ];
    let t = ok(&base);
    let r = rows(&t);
    let j: serde_json::Value =
        serde_json::from_str(&ok(&[&base[..], &["--json"]].concat())).unwrap();
    let blocks = j["blocks"].as_array().unwrap();
    assert_eq!(r.len(), blocks.len(), "{t}");
    for (row, b) in r.iter().zip(blocks) {
        assert!(
            (row.0 - b["start_s"].as_f64().unwrap()).abs() < 1e-4,
            "{row:?} {b}"
        );
        assert!(
            (row.1 - b["end_s"].as_f64().unwrap()).abs() < 1e-4,
            "{row:?} {b}"
        );
        assert!(
            (row.2 - b["snr_db"].as_f64().unwrap()).abs() <= 0.005 + 1e-9,
            "{row:?} {b}"
        );
        assert_eq!(row.3 == 1, b["carrier_locked"].as_bool().unwrap());
        assert_eq!(row.4 == 1, b["floor"].as_bool().unwrap());
    }
    // Contiguous rows covering the file.
    assert_eq!(r[0].0, 0.0);
    assert!((r.last().unwrap().1 - 12.0).abs() < 1e-4);
    assert!(r.windows(2).all(|w| (w[0].1 - w[1].0).abs() < 1e-4));
    // The header names the block count and the range.
    let head = t.lines().next().unwrap();
    assert!(
        head.starts_with(&format!("# PhasePlane quality: {} blocks of", r.len())),
        "{head}"
    );
    // Clean half much better; best = the clean half within one block.
    let mean = |lo: f64, hi: f64| {
        let v: Vec<f64> = r
            .iter()
            .filter(|x| x.0 >= lo && x.1 <= hi)
            .map(|x| x.2)
            .collect();
        v.iter().sum::<f64>() / v.len() as f64
    };
    let (good, bad) = (mean(0.0, 6.0), mean(6.0, 12.0));
    eprintln!("iq wav: clean {good:.1} dB, noisy {bad:.1} dB");
    assert!(good >= bad + 8.0, "{good} {bad}");
    let blk = r.iter().map(|x| x.1 - x.0).fold(0.0, f64::max);
    let (s, e) = (
        j["best"]["start_s"].as_f64().unwrap(),
        j["best"]["end_s"].as_f64().unwrap(),
    );
    assert!(s <= blk + 1e-9 && (e - 6.0).abs() <= blk + 1e-9, "{s} {e}");
    let bi = j["best"]["blocks"].as_array().unwrap();
    assert_eq!(bi.len(), 2);
    assert!(
        (blocks[bi[0].as_u64().unwrap() as usize]["start_s"]
            .as_f64()
            .unwrap()
            - s)
            .abs()
            < 1e-9
    );
    assert!(
        (blocks[bi[1].as_u64().unwrap() as usize]["end_s"]
            .as_f64()
            .unwrap()
            - e)
            .abs()
            < 1e-9
    );
    // The text names the same best segment.
    let line = t
        .lines()
        .find(|l| l.starts_with("# best segment:"))
        .unwrap();
    assert!(
        line.contains(&format!("{s:.4}…{e:.4} s")),
        "{line} vs {s} {e}"
    );
    assert_eq!(j["offset"].as_str(), Some("Off"));
    assert!(
        std::fs::read(&f).unwrap() == before,
        "the source file was modified"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// RAW cf32 I/Q input (`--type cf32 --raw-sr`), with `--offset auto` on plain QPSK (resolved
/// to Off), and QAM-16 on a real WAV at 48 kHz: every block of a clean record reads well.
#[test]
fn raw_cf32_and_qam16() {
    let d = dir("raw");
    let (sr, len) = (8000.0, 48_000);
    let x = shaped(sa_gen::Constellation::Qpsk, sr, 1000.0, 400.0, len, true, 9);
    let y = sa_gen::add_awgn(&x, 22.0, 10);
    let mut bytes = Vec::new();
    for z in y.as_complex().unwrap().iter() {
        bytes.extend_from_slice(&z.re.to_le_bytes());
        bytes.extend_from_slice(&z.im.to_le_bytes());
    }
    let f = d.join("rec.cf32");
    std::fs::write(&f, &bytes).unwrap();
    let j: serde_json::Value = serde_json::from_str(&ok(&[
        "pp-quality",
        f.to_str().unwrap(),
        "--type",
        "cf32",
        "--raw-sr",
        "8000",
        "--fc",
        "400",
        "--br",
        "1000",
        "--n-ary",
        "4",
        "--offset",
        "auto",
        "--json",
    ]))
    .unwrap();
    assert_eq!(j["offset"].as_str(), Some("Off"));
    assert_eq!(j["range_s"][1].as_f64(), Some(6.0));
    let b = j["blocks"].as_array().unwrap();
    assert!(!b.is_empty());
    assert!(
        b.iter().all(|x| x["snr_db"].as_f64().unwrap() > 15.0),
        "{b:?}"
    );

    let (sr, br, len) = (48_000.0, 2400.0, 48_000 * 4);
    let x = shaped(sa_gen::Constellation::Qam16, sr, br, 6000.0, len, false, 11);
    let f = d.join("qam.wav");
    write_wav(&f, &sa_gen::add_awgn(&x, 25.0, 12), sr);
    let j: serde_json::Value = serde_json::from_str(&ok(&[
        "pp-quality",
        f.to_str().unwrap(),
        "--fc",
        "6000",
        "--br",
        "2400",
        "--qam",
        "16",
        "--json",
    ]))
    .unwrap();
    let b = j["blocks"].as_array().unwrap();
    let min = b
        .iter()
        .map(|x| x["snr_db"].as_f64().unwrap())
        .fold(f64::INFINITY, f64::min);
    eprintln!("qam16 48k: {} blocks, min {min:.1} dB", b.len());
    assert!(min > 15.0, "{b:?}");
    assert!(j["best"].is_object());
    let _ = std::fs::remove_dir_all(&d);
}

/// A silent record: success, every row at the floor, "best segment: none" (JSON: null).
#[test]
fn silence_has_no_best_segment() {
    let d = dir("silence");
    let f = d.join("zero.wav");
    write_wav(
        &f,
        &sa_core::Samples::Real(vec![0.0f32; 40_000].into()),
        8000.0,
    );
    let fs = f.to_str().unwrap();
    let base = [
        "pp-quality",
        fs,
        "--fc",
        "1800",
        "--br",
        "1000",
        "--n-ary",
        "2",
    ];
    let t = ok(&base);
    let r = rows(&t);
    assert!(!r.is_empty());
    assert!(
        r.iter().all(|x| x.4 == 1 && x.3 == 0 && x.2 == -10.0),
        "{t}"
    );
    assert!(t.contains("# best segment: none"), "{t}");
    let j: serde_json::Value =
        serde_json::from_str(&ok(&[&base[..], &["--json"]].concat())).unwrap();
    assert!(j["best"].is_null(), "{j}");
    let _ = std::fs::remove_dir_all(&d);
}

/// `--t` subranges and `--drop-db`: the curve covers exactly the interval; `--drop-db 0`
/// gives a best segment inside the default one.
#[test]
fn time_interval_and_drop_db() {
    let d = dir("t");
    let (sr, len) = (8000.0, 80_000);
    let x = shaped(
        sa_gen::Constellation::Bpsk,
        sr,
        1000.0,
        1800.0,
        len,
        false,
        4,
    );
    let f = d.join("b.wav");
    write_wav(&f, &halves(&x, len / 2, 25.0, 3.0), sr);
    let fs = f.to_str().unwrap();
    let base = [
        "pp-quality",
        fs,
        "--fc",
        "1800",
        "--br",
        "1000",
        "--n-ary",
        "2",
        "--json",
    ];
    let j: serde_json::Value =
        serde_json::from_str(&ok(&[&base[..], &["--t", "1.25:7.5"]].concat())).unwrap();
    assert_eq!(j["range_s"][0].as_f64(), Some(1.25));
    assert_eq!(j["range_s"][1].as_f64(), Some(7.5));
    let b = j["blocks"].as_array().unwrap();
    assert_eq!(b[0]["start_s"].as_f64(), Some(1.25));
    assert_eq!(b.last().unwrap()["end_s"].as_f64(), Some(7.5));
    // Reversed interval: the same as the ordered one.
    let jr: serde_json::Value =
        serde_json::from_str(&ok(&[&base[..], &["--t", "7.5:1.25"]].concat())).unwrap();
    assert_eq!(jr["range_s"], j["range_s"]);
    let wide: serde_json::Value = serde_json::from_str(&ok(&base)).unwrap();
    let tight: serde_json::Value =
        serde_json::from_str(&ok(&[&base[..], &["--drop-db", "0"]].concat())).unwrap();
    let span = |v: &serde_json::Value| {
        (
            v["best"]["start_s"].as_f64().unwrap(),
            v["best"]["end_s"].as_f64().unwrap(),
        )
    };
    let (ws, we) = span(&wide);
    let (ts, te) = span(&tight);
    assert!(
        ts >= ws - 1e-9 && te <= we + 1e-9,
        "{ts}..{te} not inside {ws}..{we}"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// Bad input fails cleanly (exit code, message, no panic, no hang): a missing file, an empty
/// file, a truncated / garbage WAV header, an unknown option value, impossible parameters, a
/// fragment shorter than 32 symbols.
#[test]
fn bad_input_fails_cleanly() {
    let d = dir("bad");
    let good = d.join("good.wav");
    let x = shaped(
        sa_gen::Constellation::Bpsk,
        8000.0,
        1000.0,
        1800.0,
        16_000,
        false,
        1,
    );
    write_wav(&good, &x, 8000.0);
    let g = good.to_str().unwrap();
    let missing = d.join("nope.wav");
    let e = fails(&[
        "pp-quality",
        missing.to_str().unwrap(),
        "--fc",
        "1800",
        "--br",
        "1000",
    ]);
    eprintln!("missing: {}", e.trim());

    // Empty, garbage and truncated files.
    let empty = d.join("empty.wav");
    std::fs::write(&empty, b"").unwrap();
    let garbage = d.join("garbage.wav");
    std::fs::write(
        &garbage,
        (0..4000u32)
            .map(|i| (i * 7919 % 251) as u8)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let truncated = d.join("truncated.wav");
    let bytes = std::fs::read(&good).unwrap();
    std::fs::write(&truncated, &bytes[..30]).unwrap();
    let mut lying = bytes.clone();
    // A data chunk that claims far more than the file holds.
    if let Some(p) = lying.windows(4).position(|w| w == b"data") {
        lying[p + 4..p + 8].copy_from_slice(&u32::MAX.to_le_bytes());
    }
    let lying_f = d.join("lying.wav");
    std::fs::write(&lying_f, &lying).unwrap();
    for f in [&empty, &garbage, &truncated] {
        let e = fails(&[
            "pp-quality",
            f.to_str().unwrap(),
            "--fc",
            "1800",
            "--br",
            "1000",
        ]);
        eprintln!("{}: {}", f.display(), e.trim());
    }
    // A data size larger than the file: either refused or read as what is there — never a
    // panic or a hang.
    let o = run(&[
        "pp-quality",
        lying_f.to_str().unwrap(),
        "--fc",
        "1800",
        "--br",
        "1000",
        "--n-ary",
        "2",
    ]);
    assert!(!String::from_utf8_lossy(&o.stderr).contains("panicked"));
    assert!(o.status.code().is_some());

    let base = [
        "pp-quality",
        g,
        "--fc",
        "1800",
        "--br",
        "1000",
        "--n-ary",
        "2",
    ];
    for extra in [
        &["--qam", "8"][..],
        &["--qam", "16", "--pi4-dqpsk"],
        &["--rrc", "abc"],
        &["--pll", "turbo"],
        &["--offset", "sideways"],
        &["--t", "0:0.01"],    // 80 samples = 10 symbols
        &["--t", "1.0:1.031"], // 31 symbols
    ] {
        let e = fails(&[&base[..], extra].concat());
        eprintln!("{extra:?}: {}", e.trim());
    }
    // Impossible demodulator parameters.
    for args in [
        &["pp-quality", g, "--fc", "1800", "--br", "0"][..],
        &["pp-quality", g, "--fc", "1800", "--br", "-1000"],
        &["pp-quality", g, "--fc", "1800", "--br", "NaN"],
        &["pp-quality", g, "--fc", "1800", "--br", "20000"],
        &["pp-quality", g, "--fc", "NaN", "--br", "1000"],
        &["pp-quality", g, "--br", "1000"], // --fc missing
    ] {
        let e = fails(args);
        eprintln!("{args:?}: {}", e.trim());
    }
    assert_eq!(
        std::fs::read(&good).unwrap(),
        bytes,
        "the source file was modified"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// Follow-up (P-44): a `--t` interval that holds no sample of the record — past the end, or
/// empty — is an error for `sa pp-quality` and `sa demod psk` (not the whole file); an
/// interval that overlaps the end is clamped to it; a reversed one is ordered.
#[test]
fn interval_without_samples_is_an_error() {
    let d = dir("tpast");
    let f = d.join("b.wav");
    let x = shaped(
        sa_gen::Constellation::Bpsk,
        8000.0,
        1000.0,
        1800.0,
        16_000,
        false,
        1,
    );
    write_wav(&f, &sa_gen::add_awgn(&x, 25.0, 2), 8000.0);
    let fs = f.to_str().unwrap();
    let q = [
        "pp-quality",
        fs,
        "--fc",
        "1800",
        "--br",
        "1000",
        "--n-ary",
        "2",
    ];
    let dm = [
        "demod", "psk", fs, "--fc", "1800", "--br", "1000", "--n-ary", "2",
    ];
    for base in [&q[..], &dm[..]] {
        for t in ["5:9", "2:3", "9:5", "1:1", "2.0:2.0"] {
            let e = fails(&[base, &["--t", t]].concat());
            assert!(e.contains("holds no sample"), "{} --t {t}: {e}", base[0]);
        }
    }
    // Overlapping the end: clamped.
    let j: serde_json::Value =
        serde_json::from_str(&ok(&[&q[..], &["--t", "1.5:9", "--json"]].concat())).unwrap();
    assert_eq!(j["range_s"][0].as_f64(), Some(1.5));
    assert_eq!(j["range_s"][1].as_f64(), Some(2.0));
    let t = ok(&[&dm[..], &["--t", "0.5:9"]].concat());
    assert!(t.contains("symbols"), "{t}");
    // A reversed interval inside the file works.
    let j: serde_json::Value =
        serde_json::from_str(&ok(&[&q[..], &["--t", "1.9:0.5", "--json"]].concat())).unwrap();
    assert_eq!(j["range_s"][0].as_f64(), Some(0.5));
    let _ = std::fs::remove_dir_all(&d);
}
