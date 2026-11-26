//! Workflow tests for the `sa` binary: `sa gen` every kind → `sa info` reports the right SR,
//! duration, channel count (kind) and format; error paths exit cleanly (no panics); `sa info`
//! never modifies its input (G-2).

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use sa_io::{ChannelSelection, WavFile};

fn sa(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_sa"))
        .args(args)
        .output()
        .expect("failed to run sa")
}

fn ok(args: &[&str]) -> String {
    let o = sa(args);
    let out = String::from_utf8_lossy(&o.stdout).into_owned();
    assert!(
        o.status.success(),
        "sa {args:?} failed ({:?}):\n{}\n{}",
        o.status,
        out,
        String::from_utf8_lossy(&o.stderr)
    );
    out
}

/// Runs a command that must fail gracefully: non-zero exit, but not a panic (exit code 101).
fn fails(args: &[&str]) -> String {
    let o = sa(args);
    let err = String::from_utf8_lossy(&o.stderr).into_owned();
    assert!(!o.status.success(), "sa {args:?} unexpectedly succeeded");
    assert_ne!(o.status.code(), Some(101), "sa {args:?} panicked:\n{err}");
    assert!(!err.contains("panicked"), "sa {args:?} panicked:\n{err}");
    err
}

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-cli-it-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn line<'a>(text: &'a str, prefix: &str) -> &'a str {
    text.lines()
        .find_map(|l| l.strip_prefix(prefix))
        .unwrap_or_else(|| panic!("no '{prefix}' line in:\n{text}"))
}

#[test]
fn gen_every_kind_then_info() {
    let d = dir("kinds");
    struct Case {
        kind: &'static str,
        complex: bool,
        format: &'static str,
        sr: &'static str,
        dur: &'static str,
        extra: &'static [&'static str],
        frames: u64,
    }
    let cases = [
        Case {
            kind: "tone",
            complex: false,
            format: "pcm16",
            sr: "8000",
            dur: "1",
            extra: &["--freq", "1234.567"],
            frames: 8000,
        },
        Case {
            kind: "tone",
            complex: true,
            format: "f32",
            sr: "48000",
            dur: "0.25",
            extra: &["--freq", "-5000"],
            frames: 12000,
        },
        Case {
            kind: "noise",
            complex: false,
            format: "f32",
            sr: "11025",
            dur: "2",
            extra: &["--amp", "0.1"],
            frames: 22050,
        },
        Case {
            kind: "noise",
            complex: true,
            format: "pcm16",
            sr: "96000",
            dur: "0.5",
            extra: &["--amp", "0.1", "--seed", "7"],
            frames: 48000,
        },
        Case {
            kind: "bpsk",
            complex: false,
            format: "pcm16",
            sr: "9600",
            dur: "3",
            extra: &["--freq", "1800", "--baud", "1200.5", "--snr", "15"],
            frames: 28800,
        },
        Case {
            kind: "bpsk",
            complex: true,
            format: "f32",
            sr: "2400000",
            dur: "0.01",
            extra: &["--freq", "-100000", "--baud", "250000"],
            frames: 24000,
        },
        Case {
            kind: "qpsk",
            complex: false,
            format: "f32",
            sr: "8000",
            dur: "1.5",
            extra: &["--freq", "1700", "--baud", "2400"],
            frames: 12000,
        },
        Case {
            kind: "qpsk",
            complex: true,
            format: "pcm16",
            sr: "44100",
            dur: "1",
            extra: &["--freq", "300", "--baud", "1234.5", "--snr=-3"],
            frames: 44100,
        },
    ];
    for (i, c) in cases.iter().enumerate() {
        let p = d.join(format!("{i}_{}.wav", c.kind));
        let mut args = vec![
            "gen",
            c.kind,
            "--sr",
            c.sr,
            "--dur",
            c.dur,
            "--format",
            c.format,
            "-o",
            s(&p),
        ];
        if c.complex {
            args.push("--complex");
        }
        args.extend_from_slice(c.extra);
        let out = ok(&args);
        assert!(
            out.contains(&format!("Wrote {} samples", c.frames)),
            "{out}"
        );
        assert!(!d.join(format!("{i}_{}.wav.partial", c.kind)).exists());

        let info = ok(&["info", s(&p)]);
        let ctx = format!("case {i} ({} complex={}):\n{info}", c.kind, c.complex);
        assert_eq!(
            line(&info, "Sample rate: "),
            format!("{} Hz", c.sr),
            "{ctx}"
        );
        assert_eq!(line(&info, "Frames: "), c.frames.to_string(), "{ctx}");
        let sr: f64 = c.sr.parse().unwrap();
        assert_eq!(
            line(&info, "Duration: "),
            format!("{:.6} s", c.frames as f64 / sr),
            "{ctx}"
        );
        assert_eq!(
            line(&info, "Channels: "),
            if c.complex { "2" } else { "1" },
            "{ctx}"
        );
        let want_fmt = if c.format == "f32" {
            "IEEE float 32-bit"
        } else {
            "PCM 16-bit"
        };
        assert_eq!(line(&info, "Format: "), want_fmt, "{ctx}");
        assert!(info.contains("channel L: peak"), "{ctx}");
        assert_eq!(info.contains("channel R: peak"), c.complex, "{ctx}");

        // Cross-check the file contents through sa-io.
        let w = WavFile::open(&p).unwrap();
        let sel = if c.complex {
            ChannelSelection::IQ
        } else {
            ChannelSelection::LEFT
        };
        let sig = w.read_signal(sel).unwrap();
        assert_eq!(sig.info.len as u64, c.frames);
        if c.kind == "noise" {
            // RMS 0.1 total (complex: 0.1/√2 per component).
            let p = sa_gen::power(&sig.samples).sqrt();
            assert!((p - 0.1).abs() < 0.003, "{ctx}: noise RMS {p}");
        }
    }
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn gen_f32_tone_matches_library_exactly() {
    let d = dir("exact");
    let p = d.join("t.wav");
    ok(&[
        "gen",
        "tone",
        "--sr",
        "44100",
        "--freq",
        "1234.5",
        "--amp",
        "0.8",
        "--dur",
        "2.5",
        "--format",
        "f32",
        "-o",
        s(&p),
    ]);
    let got = WavFile::open(&p)
        .unwrap()
        .read(ChannelSelection::LEFT)
        .unwrap();
    assert_eq!(got, sa_gen::tone(44100.0, 110_250, 1234.5, 0.8, 0.0));

    let p = d.join("c.wav");
    ok(&[
        "gen",
        "tone",
        "--complex",
        "--sr",
        "8000",
        "--freq",
        "-1000.25",
        "--dur",
        "1",
        "--format",
        "f32",
        "-o",
        s(&p),
    ]);
    let got = WavFile::open(&p)
        .unwrap()
        .read(ChannelSelection::IQ)
        .unwrap();
    assert_eq!(got, sa_gen::complex_tone(8000.0, 8000, -1000.25, 0.5));

    // Same seed → identical file; different seed → different file.
    let a = d.join("a.wav");
    let b = d.join("b.wav");
    let c = d.join("c2.wav");
    for (path, seed) in [(&a, "3"), (&b, "3"), (&c, "4")] {
        ok(&[
            "gen",
            "qpsk",
            "--complex",
            "--snr",
            "10",
            "--seed",
            seed,
            "--dur",
            "0.2",
            "-o",
            s(path),
        ]);
    }
    assert_eq!(std::fs::read(&a).unwrap(), std::fs::read(&b).unwrap());
    assert_ne!(std::fs::read(&a).unwrap(), std::fs::read(&c).unwrap());
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn gen_edge_parameters() {
    let d = dir("edge");
    // Zero duration → valid empty WAV.
    let p = d.join("empty.wav");
    ok(&["gen", "tone", "--dur", "0", "-o", s(&p)]);
    let info = ok(&["info", s(&p)]);
    assert_eq!(line(&info, "Frames: "), "0");
    assert_eq!(line(&info, "Duration: "), "0.000000 s");

    // High sample rate (100 MS/s I/Q).
    let p = d.join("hi.wav");
    ok(&[
        "gen",
        "noise",
        "--complex",
        "--sr",
        "100000000",
        "--dur",
        "0.001",
        "-o",
        s(&p),
    ]);
    let info = ok(&["info", s(&p)]);
    assert_eq!(line(&info, "Sample rate: "), "100000000 Hz");
    assert_eq!(line(&info, "Frames: "), "100000");

    // Overwrite an existing output file.
    let p = d.join("over.wav");
    ok(&["gen", "tone", "--dur", "1", "-o", s(&p)]);
    ok(&["gen", "tone", "--dur", "0.5", "-o", s(&p)]);
    assert_eq!(line(&ok(&["info", s(&p)]), "Frames: "), "4000");

    // Invalid parameters fail with a message, never a panic.
    let out = d.join("x.wav");
    for args in [
        vec!["gen", "tone", "--sr", "0", "-o", s(&out)],
        vec!["gen", "tone", "--sr", "-8000", "-o", s(&out)],
        vec!["gen", "tone", "--sr", "nan", "-o", s(&out)],
        vec!["gen", "tone", "--dur", "-1", "-o", s(&out)],
        vec!["gen", "bpsk", "--baud", "0", "-o", s(&out)],
        vec!["gen", "qpsk", "--baud", "-5", "-o", s(&out)],
        vec!["gen", "bogus", "-o", s(&out)],
        vec!["gen", "fsk", "--baud", "0", "-o", s(&out)],
        vec!["gen", "tone"],
        vec!["gen", "tone", "-o", "/nonexistent-dir-sa/x.wav"],
    ] {
        fails(&args);
    }
    assert!(!out.exists(), "failed gen must not leave an output file");
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn gen_accepts_negative_snr_as_separate_argument() {
    // Low/negative SNR test signals are routine (§14); `--snr -10` must parse like
    // `--freq -500` does.
    let d = dir("negsnr");
    let p = d.join("n.wav");
    ok(&["gen", "bpsk", "--snr", "-10", "--dur", "0.1", "-o", s(&p)]);
    assert!(p.exists());
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn gen_very_high_sample_rate_does_not_panic() {
    // WAV byte rate = SR × block_align overflows u32 above ~536 MS/s for stereo f32. The CLI
    // must either write a valid file or fail with an error message — not panic.
    let d = dir("hisr");
    for (sr, fmt) in [
        ("600000000", "f32"),
        ("1100000000", "pcm16"),
        ("4294967295", "f32"),
    ] {
        let p = d.join(format!("{sr}_{fmt}.wav"));
        let o = sa(&[
            "gen",
            "tone",
            "--complex",
            "--sr",
            sr,
            "--dur",
            "0",
            "--format",
            fmt,
            "-o",
            s(&p),
        ]);
        let err = String::from_utf8_lossy(&o.stderr);
        assert_ne!(
            o.status.code(),
            Some(101),
            "sa gen --sr {sr} --format {fmt} panicked:\n{err}"
        );
        if o.status.success() {
            let info = ok(&["info", s(&p)]);
            assert_eq!(line(&info, "Sample rate: "), format!("{sr} Hz"));
        }
    }
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn info_error_paths_and_compressed() {
    let d = dir("info");
    let e = fails(&["info", s(&d.join("missing.wav"))]);
    assert!(e.contains("missing.wav"), "{e}");

    let junk = d.join("junk.wav");
    std::fs::write(&junk, b"this is not a wav file at all").unwrap();
    fails(&["info", s(&junk)]);
    let empty = d.join("empty.wav");
    std::fs::write(&empty, b"").unwrap();
    fails(&["info", s(&empty)]);
    // ...but the same files open as RAW (F-3).
    let out = ok(&["info", s(&junk), "--raw"]);
    assert_eq!(line(&out, "Samples: "), "14"); // 29 bytes / 2
    let out = ok(&["info", s(&empty), "--type", "f32", "--iq"]);
    assert_eq!(line(&out, "Samples: "), "0");

    // F-2: compressed WAV → codec name in info, statistics unavailable, exit 0.
    for (tag, name) in [
        (6u16, "A-law"),
        (7, "law"),
        (0x11, "IMA ADPCM"),
        (0x55, "MPEG Layer 3"),
        (0x7777, "Unknown"),
    ] {
        let mut b = b"RIFF\0\0\0\0WAVEfmt \x10\0\0\0".to_vec();
        b.extend_from_slice(&tag.to_le_bytes());
        b.extend_from_slice(&1u16.to_le_bytes());
        b.extend_from_slice(&8000u32.to_le_bytes());
        b.extend_from_slice(&8000u32.to_le_bytes());
        b.extend_from_slice(&1u16.to_le_bytes());
        b.extend_from_slice(&8u16.to_le_bytes());
        b.extend_from_slice(b"data\x40\x1f\0\0");
        b.extend_from_slice(&[0xD5; 8000]);
        let p = d.join(format!("c{tag:x}.wav"));
        std::fs::write(&p, &b).unwrap();
        let out = ok(&["info", s(&p)]);
        assert!(line(&out, "Codec: ").contains(name), "{out}");
        assert!(out.contains("Statistics: not available"), "{out}");
        assert_eq!(line(&out, "Duration: "), "1.000000 s");
    }

    // Bad RAW options.
    fails(&["info", s(&junk), "--type", "i12"]);
    fails(&["info", s(&junk), "--raw", "--raw-sr", "0"]);
    fails(&["info", s(&junk), "--raw", "--raw-sr", "-1"]);
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn info_raw_formats() {
    let d = dir("raw");
    let p = d.join("x.cs16");
    // 3 I/Q pairs of big-endian i16 + 1 stray byte.
    let mut b = Vec::new();
    for v in [16384i16, -16384, 8192, -8192, 0, 32767] {
        b.extend_from_slice(&v.to_be_bytes());
    }
    b.push(0xAA);
    std::fs::write(&p, &b).unwrap();
    let out = ok(&[
        "info",
        s(&p),
        "--type",
        "i16",
        "--endian",
        "big",
        "--iq",
        "--raw-sr",
        "2400000",
    ]);
    assert_eq!(line(&out, "Format: "), "RAW i16 BE I/Q");
    assert_eq!(line(&out, "Sample rate: "), "2400000 Hz");
    assert_eq!(line(&out, "Samples: "), "3");
    assert_eq!(line(&out, "File size: "), "13 bytes");
    assert_eq!(line(&out, "Duration: "), format!("{:.6} s", 3.0 / 2.4e6));
    assert!(out.contains("data I: peak 0.500000"), "{out}");
    assert!(out.contains("data Q: peak 0.999969"), "{out}");
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn info_does_not_modify_source() {
    let d = dir("g2");
    let p = d.join("src.wav");
    ok(&["gen", "qpsk", "--complex", "--dur", "1", "-o", s(&p)]);
    let mut perms = std::fs::metadata(&p).unwrap().permissions();
    perms.set_readonly(true);
    std::fs::set_permissions(&p, perms).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(20));
    let before = (
        std::fs::read(&p).unwrap(),
        std::fs::metadata(&p).unwrap().modified().unwrap(),
    );
    ok(&["info", s(&p)]);
    ok(&["info", s(&p), "--type", "u8", "--iq"]);
    let after = (
        std::fs::read(&p).unwrap(),
        std::fs::metadata(&p).unwrap().modified().unwrap(),
    );
    assert!(before == after, "sa info modified its input");
    let mut perms = std::fs::metadata(&p).unwrap().permissions();
    #[allow(clippy::permissions_set_readonly_false)]
    perms.set_readonly(false);
    std::fs::set_permissions(&p, perms).unwrap();
    std::fs::remove_dir_all(&d).unwrap();
}
