//! Tester, E-6 "Save as real" on the command line, beyond the developer's tests: option
//! conflicts and bad values, `--real` on a real input, the output formats (16-bit with the
//! level kept on a hot signal, SigMF `rf32_le`, RAW sidecar), the source file untouched, and
//! the PhasePlane real-input front end with RRC off on classic goldens (unchanged or better
//! than before E-6).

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

fn fails(args: &[&str]) -> String {
    let o = sa(args);
    assert!(!o.status.success(), "{args:?} succeeded");
    String::from_utf8_lossy(&o.stderr).into_owned()
}

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-e6t-cli-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

/// Complex QPSK at baseband, 9600 Hz, 1200 Bd, RRC, 2 s.
fn iq_file(d: &Path) -> PathBuf {
    let p = d.join("iq.wav");
    ok(&[
        "gen",
        "qpsk",
        "--complex",
        "--sr",
        "9600",
        "--freq",
        "0",
        "--baud",
        "1200",
        "--pulse",
        "rrc",
        "--dur",
        "2",
        "--snr",
        "30",
        "--seed",
        "8",
        "--format",
        "f32",
        "-o",
        s(&p),
    ]);
    p
}

/// Mono samples of a WAV file.
fn read_mono(p: &Path) -> (Vec<f32>, u32) {
    let w = sa_io::WavFile::open(p).unwrap();
    assert_eq!(w.format().channels, 1, "{}: mono", p.display());
    let y = w.read_channel_range(0, 0, w.format().frames).unwrap();
    (y, w.format().sample_rate)
}

/// Amplitude of the real tone at `f` (flat-top window over the middle three quarters).
fn amp(y: &[f32], sr: f64, f: f64) -> f64 {
    use std::f64::consts::TAU;
    let n = y.len();
    let (a, b) = (n / 8, n - n / 8);
    let m = (b - a) as f64;
    let c = [
        0.215_578_95,
        0.416_631_58,
        0.277_263_158,
        0.083_578_947,
        0.006_947_368,
    ];
    let (mut re, mut im, mut ws) = (0.0, 0.0, 0.0);
    for (k, v) in y.iter().enumerate().take(b).skip(a) {
        let x = (k - a) as f64 / m;
        let w = c[0] - c[1] * (TAU * x).cos() + c[2] * (2.0 * TAU * x).cos()
            - c[3] * (3.0 * TAU * x).cos()
            + c[4] * (4.0 * TAU * x).cos();
        let ph = TAU * (k as f64 * f / sr).rem_euclid(1.0);
        re += w * f64::from(*v) * ph.cos();
        im -= w * f64::from(*v) * ph.sin();
        ws += w;
    }
    2.0 * re.hypot(im) / ws
}

/// Bad values and option conflicts: refused with a message, exit code non-zero, no output
/// file written.
#[test]
fn option_errors() {
    let d = dir("err");
    let iq = iq_file(&d);
    let out = d.join("o.wav");
    let o = s(&out);
    let i = s(&iq);
    let base = ["op", "copy", i, "--iq", "--real"];
    let run = |extra: &[&str]| {
        let mut a = base.to_vec();
        a.extend_from_slice(extra);
        a.extend_from_slice(&["-o", o]);
        let e = fails(&a);
        assert!(!out.exists(), "{extra:?}: output written");
        e
    };
    assert!(run(&["--real-sr", "0"]).contains("sample rate"));
    assert!(run(&["--real-sr=-8000"]).contains("sample rate"));
    assert!(run(&["--real-sr", "0.5"]).contains("sample rate"));
    assert!(run(&["--real-sr", "nan"]).contains("sample rate"));
    assert!(run(&["--real-sr", "abc"]).contains("--real-sr"));
    assert!(run(&["--real-shift", "inf"]).contains("shift"));
    assert!(run(&["--real-peak", "3"]).contains("peak"));
    assert!(run(&["--real-peak", "-70"]).contains("peak"));
    assert!(run(&["--real-scale", "keep", "--real-peak", "-6"]).contains("--real-peak"));
    assert!(run(&["--real-scale", "loud"]).contains("--real-scale"));
    // The --real-* options need --real.
    for extra in [
        ["--real-sr", "8000"],
        ["--real-scale", "keep"],
        ["--real-peak", "-3"],
    ] {
        let mut a = vec!["op", "copy", i, "--iq"];
        a.extend_from_slice(&extra);
        a.extend_from_slice(&["-o", o]);
        let e = fails(&a);
        assert!(e.contains("--real"), "{extra:?}: {e}");
        assert!(!out.exists());
    }
}

/// A negative rate written as `--real-sr -8000` (with a space) is taken by the argument
/// parser for an option ("unexpected argument '-8'") instead of reaching the rate check,
/// unlike `--real-shift` / `--real-peak`, which accept negative numbers.
#[test]
fn negative_rate_with_a_space_is_reported_as_a_rate_error() {
    let d = dir("negsr");
    let iq = iq_file(&d);
    let out = d.join("o.wav");
    let e = fails(&[
        "op",
        "copy",
        s(&iq),
        "--iq",
        "--real",
        "--real-sr",
        "-8000",
        "-o",
        s(&out),
    ]);
    assert!(!out.exists());
    assert!(
        e.contains("sample rate"),
        "a negative --real-sr is not reported as a bad rate: {e}"
    );
}

/// `--real` on a real input: a Note, the samples written as they are (any --real-* value
/// ignored), the source untouched.
#[test]
fn real_input_is_written_unchanged_with_a_note() {
    let d = dir("realin");
    let r = d.join("r.wav");
    ok(&[
        "gen",
        "tone",
        "--sr",
        "8000",
        "--freq",
        "1000",
        "--dur",
        "1",
        "--format",
        "f32",
        "-o",
        s(&r),
    ]);
    let before = std::fs::read(&r).unwrap();
    let out = d.join("o.wav");
    let t = ok(&[
        "op",
        "copy",
        s(&r),
        "--real",
        "--real-shift",
        "500",
        "--real-sr",
        "16000",
        "-o",
        s(&out),
    ]);
    assert!(t.contains("Note:") && t.contains("already real"), "{t}");
    assert!(!t.contains("Real: shift"), "{t}");
    let (a, sra) = read_mono(&r);
    let (b, srb) = read_mono(&out);
    assert_eq!((sra, srb), (8000, 8000));
    assert_eq!(a, b);
    assert_eq!(std::fs::read(&r).unwrap(), before, "source modified");
}

/// 16-bit WAV with the level kept on a hot I/Q signal (amplitude 1.5): lowered to full scale
/// (the gain printed), no sample at the rails, a clean tone (no clipping harmonics); the
/// source file is not modified.
#[test]
fn pcm16_keep_level_hot_signal_never_clips() {
    let d = dir("hot");
    let iq = d.join("hot_iq.wav");
    let x: Vec<sa_core::Complex32> = (0..16_000)
        .map(|k| {
            let ph = std::f64::consts::TAU * (k as f64 * 300.0 / 8000.0).fract();
            sa_core::Complex32::new((1.5 * ph.cos()) as f32, (1.5 * ph.sin()) as f32)
        })
        .collect();
    let xs: sa_core::Samples = x.into();
    sa_io::write_wav_file_meta(&iq, &xs, 8000.0, sa_io::WavSampleFormat::Float32, None).unwrap();
    let before = std::fs::read(&iq).unwrap();
    for (fmt, name) in [("wav-pcm16", "hot.wav"), ("raw-i16", "hot.raw")] {
        let out = d.join(name);
        let t = ok(&[
            "op",
            "copy",
            s(&iq),
            "--iq",
            "--real",
            "--real-scale",
            "keep",
            "--real-shift",
            "1500",
            "--real-sr",
            "8000",
            "--format",
            fmt,
            "-o",
            s(&out),
        ]);
        // Lowered so that the file's peak (the tone's start and end ring a little above 1.5)
        // is at full scale: about −3.5 … −3.8 dB.
        assert!(
            t.contains("Real: shift 1500 Hz, 8000 Hz, gain -3.") && t.contains("peak -0.00 dBFS"),
            "{t}"
        );
        let y: Vec<f32> = if fmt == "wav-pcm16" {
            let (y, sr) = read_mono(&out);
            assert_eq!(sr, 8000);
            y
        } else {
            std::fs::read(&out)
                .unwrap()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f32::from(i16::from_le_bytes(*c)) / 32768.0)
                .collect()
        };
        let rails = y.iter().filter(|v| v.abs() >= 1.0).count();
        assert_eq!(rails, 0, "{fmt}: samples at −32768");
        let pk = y.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!(pk > 0.999, "{fmt}: peak {pk} (full scale expected)");
        let a1 = amp(&y, 8000.0, 1800.0);
        for h in [2600.0, 1000.0] {
            let ah = amp(&y, 8000.0, h);
            assert!(
                20.0 * (ah / a1).log10() < -80.0,
                "{fmt}: harmonic at {h} Hz {:.1} dB",
                20.0 * (ah / a1).log10()
            );
        }
    }
    assert_eq!(std::fs::read(&iq).unwrap(), before, "source modified");
}

/// SigMF: `rf32_le`, one channel, the output rate, the conversion in `sa:meta` (not I/Q), a
/// data file of 4 bytes per sample; RAW: the sidecar says real (not interleaved I/Q), float32,
/// the output rate, 4 bytes per sample.
#[test]
fn sigmf_and_raw_outputs() {
    let d = dir("fmt");
    let iq = iq_file(&d);
    let meta = d.join("s.sigmf-meta");
    let t = ok(&[
        "op",
        "copy",
        s(&iq),
        "--iq",
        "--real",
        "--real-shift",
        "1800",
        "--real-sr",
        "11025",
        "--format",
        "sigmf",
        "-o",
        s(&meta),
    ]);
    assert!(t.contains("Real: shift 1800 Hz, 11025 Hz"), "{t}");
    let m: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&meta).unwrap()).unwrap();
    let g = &m["global"];
    assert_eq!(g["core:datatype"], "rf32_le");
    assert_eq!(g["core:sample_rate"].as_f64(), Some(11025.0));
    assert_eq!(g["core:num_channels"].as_u64(), Some(1));
    assert!(
        g["core:version"]
            .as_str()
            .is_some_and(|v| v.starts_with('1'))
    );
    assert!(m["captures"].is_array() && m["annotations"].is_array());
    assert_eq!(m["captures"][0]["core:sample_start"].as_u64(), Some(0));
    let sm = &g["sa:meta"];
    assert_eq!(sm["op"]["name"], "save_real");
    assert_eq!(sm["op"]["params"]["sr_out"].as_f64(), Some(11025.0));
    assert_eq!(sm["op"]["params"]["sr_in"].as_f64(), Some(9600.0));
    assert_eq!(sm["op"]["params"]["shift_hz"].as_f64(), Some(1800.0));
    assert!(sm["iq"].as_bool() != Some(true), "sa:meta says I/Q");
    let data = d.join("s.sigmf-data");
    let n = std::fs::metadata(&data).unwrap().len();
    assert_eq!(n % 4, 0);
    let want = 2.0 * 11025.0;
    assert!(
        (n as f64 / 4.0 - want).abs() <= 2.0,
        "{} samples, want {want} (4 bytes each, mono)",
        n / 4
    );
    // The data is the real signal: a finite f32 stream with its band at 1800 ± 810 Hz.
    let y: Vec<f32> = std::fs::read(&data)
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    assert!(y.iter().all(|v| v.is_finite()));
    let pk = y.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(
        (20.0 * f64::from(pk).log10() + 1.0).abs() < 0.05,
        "peak {pk}"
    );

    for (fmt, ty, bytes) in [("raw-f32", "f32", 4u64), ("raw-i16", "i16", 2)] {
        let raw = d.join(format!("r_{ty}.raw"));
        ok(&[
            "op",
            "copy",
            s(&iq),
            "--iq",
            "--real",
            "--real-shift",
            "2000",
            "--real-sr",
            "8000",
            "--format",
            fmt,
            "-o",
            s(&raw),
        ]);
        let side = raw.with_extension("raw.json");
        let j: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&side).unwrap()).unwrap();
        assert_eq!(j["iq"].as_bool(), Some(false), "{fmt}: {j}");
        assert_eq!(j["sample_type"], ty, "{fmt}");
        assert_eq!(j["sample_rate"].as_f64(), Some(8000.0), "{fmt}");
        assert_eq!(j["meta"]["op"]["name"], "save_real", "{fmt}");
        assert!(j["meta"]["iq"].as_bool() != Some(true), "{fmt}");
        let g = sa_io::guess_raw_format(&raw);
        assert!(!g.interleaved_iq, "{fmt}: read back as interleaved I/Q");
        let n = std::fs::metadata(&raw).unwrap().len();
        assert!(
            ((n / bytes) as f64 - 16000.0).abs() <= 2.0,
            "{fmt}: {} samples",
            n / bytes
        );
    }
}

/// MER (dB) of `sa demod psk FILE --rrc off …`.
fn mer(file: &Path, fc: &str, br: &str, n: &str) -> f64 {
    let t = ok(&[
        "demod",
        "psk",
        s(file),
        "--rrc",
        "off",
        "--fc",
        fc,
        "--br",
        br,
        "--n-ary",
        n,
        "--json",
    ]);
    let v: serde_json::Value = serde_json::from_str(&t).unwrap();
    v["stats"]["mer_db"].as_f64().unwrap()
}

/// The real-input front end with RRC off (narrowed only when the −2·Fc image enters its
/// pass band) on classic goldens from the reviewer's comparison: before E-6 (main, 3df07b3)
/// → after. BPSK 600 Bd rect at 1000 Hz: 18.58 → 18.58 (unchanged, wide filter kept);
/// PSK-8 RRC 1200 Bd at 1800 Hz: 14.90 → 17.15; BPSK 800 Bd rect at 1000 Hz, 48 kHz:
/// 6.77 → 17.95; QPSK rect 1000 Bd at 1500 Hz: 18.40 → 21.24. Asserted: never below the
/// old value, within 0.3 dB of the new one.
#[test]
fn rrc_off_real_front_end_goldens() {
    let d = dir("fe");
    // (kind, sr, fc, Br, pulse, n-Ary, MER before E-6, MER after)
    type Golden<'a> = (
        &'a str,
        &'a str,
        &'a str,
        &'a str,
        &'a str,
        &'a str,
        f64,
        f64,
    );
    let cases: [Golden<'static>; 4] = [
        ("bpsk", "8000", "1000", "600", "rect", "2", 18.58, 18.58),
        ("psk8", "8000", "1800", "1200", "rrc", "8", 14.90, 17.15),
        ("bpsk", "48000", "1000", "800", "rect", "2", 6.77, 17.95),
        ("qpsk", "8000", "1500", "1000", "rect", "4", 18.40, 21.24),
    ];
    let mut report = Vec::new();
    for (k, (kind, sr, fc, br, pulse, n, old, new)) in cases.into_iter().enumerate() {
        let f = d.join(format!("c{k}.wav"));
        ok(&[
            "gen",
            kind,
            "--sr",
            sr,
            "--freq",
            fc,
            "--baud",
            br,
            "--pulse",
            pulse,
            "--dur",
            "4",
            "--snr",
            "30",
            "--amp",
            "0.4",
            "--seed",
            "5",
            "-o",
            s(&f),
        ]);
        let m = mer(&f, fc, br, n);
        report.push(format!(
            "{kind} {pulse} {br} Bd @ {fc} Hz / {sr}: {m:.2} dB (old {old}, new {new})"
        ));
        assert!(m >= old - 0.05, "{}", report.last().unwrap());
        assert!((m - new).abs() <= 0.3, "{}", report.last().unwrap());
    }
    eprintln!("{}", report.join("\n"));
}
