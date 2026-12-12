//! QA of the raw-file detection / SDR name hints in `sa` (F-3, F-9): synthetic I/Q written as
//! cf32 / cs16 / cu8 with the rate only in the file name, opened by `sa info` and `sa op copy`
//! without any --raw flag; samples compared; odd / empty / broken files fail gracefully; the
//! source is never modified (G-2).

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use sa_core::Samples;
use sa_io::{ChannelSelection, Endianness, RawFile, SampleType, WavFile};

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

fn fails(args: &[&str]) -> String {
    let o = sa(args);
    let err = String::from_utf8_lossy(&o.stderr).into_owned();
    assert!(!o.status.success(), "sa {args:?} unexpectedly succeeded");
    assert_ne!(o.status.code(), Some(101), "sa {args:?} panicked:\n{err}");
    assert!(!err.contains("panicked"), "sa {args:?} panicked:\n{err}");
    err
}

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-uxfix-raw-{tag}-{}", std::process::id()));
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

fn complex(x: &Samples) -> Vec<sa_core::Complex32> {
    match x {
        Samples::Complex(c) => c.to_vec(),
        Samples::Real(_) => panic!("expected complex"),
    }
}

/// cf32 / cs16 / cu8 with the rate in the name: detected without flags, samples equal to
/// the source within the quantization step.
#[test]
fn round_trip_cf32_cs16_cu8_by_name() {
    let d = dir("rt");
    let sr = 50_000.0;
    let n = 20_000;
    let x = sa_gen::add_awgn(&sa_gen::complex_tone(sr, n, -3_100.0, 0.5), 25.0, 9);
    for (ext, t, step) in [
        ("cf32", SampleType::F32, 1e-7f32),
        ("cs16", SampleType::I16, 1.0 / 32768.0),
        ("cu8", SampleType::U8, 1.0 / 128.0),
    ] {
        let p = d.join(format!(
            "1762883761.528TS_20251111175601_50000SPS_9081000HZ.{ext}"
        ));
        let mut f = std::fs::File::create(&p).unwrap();
        sa_io::write_raw(&mut f, &x, t, Endianness::Little).unwrap();
        drop(f);
        let before = std::fs::read(&p).unwrap();

        // Library: guessed format from the name.
        let fmt = sa_io::guess_raw_format(&p);
        assert_eq!(fmt.sample_type, t, "{ext}");
        assert!(fmt.interleaved_iq, "{ext}");
        assert_eq!(fmt.sample_rate, sr, "{ext}");
        let sig = RawFile::open(&p, fmt).unwrap().read_signal().unwrap();
        assert_eq!(sig.info.sample_rate, sr);
        let (a, b) = (complex(&x), complex(&sig.samples));
        assert_eq!(a.len(), b.len(), "{ext}");
        let err = a
            .iter()
            .zip(&b)
            .map(|(u, v)| (u.re - v.re).abs().max((u.im - v.im).abs()))
            .fold(0.0f32, f32::max);
        assert!(
            err <= step * 0.51 + 1e-7,
            "{ext}: max err {err} > step {step}"
        );

        // CLI: `sa info` with no flags.
        let text = ok(&["info", s(&p)]);
        assert_eq!(line(&text, "Sample rate: "), "50000 Hz", "{text}");
        assert_eq!(line(&text, "Samples: "), n.to_string(), "{text}");
        assert_eq!(line(&text, "Kind: "), "complex (I/Q)", "{text}");
        assert_eq!(
            line(&text, "Centre frequency (file name): "),
            "9081000 Hz",
            "{text}"
        );
        // --raw-sr overrides the name.
        let text = ok(&["info", s(&p), "--raw-sr", "12345"]);
        assert_eq!(line(&text, "Sample rate: "), "12345 Hz", "{text}");

        // CLI: op copy of the whole file → WAV I/Q equal to what sa-io decoded.
        let out = d.join(format!("copy-{ext}.wav"));
        ok(&["op", "copy", s(&p), "--t", "0:0.4", "-o", s(&out)]);
        let w = WavFile::open(&out).unwrap();
        assert_eq!(w.format().sample_rate as f64, sr);
        let got = w.read_signal(ChannelSelection::IQ).unwrap();
        let g = complex(&got.samples);
        assert_eq!(g.len(), b.len(), "{ext}");
        let err = g
            .iter()
            .zip(&b)
            .map(|(u, v)| (u.re - v.re).abs().max((u.im - v.im).abs()))
            .fold(0.0f32, f32::max);
        // The WAV writer may quantize; allow the 16-bit step.
        assert!(err <= 1.0 / 32768.0 + 1e-6, "{ext}: copy err {err}");

        assert_eq!(std::fs::read(&p).unwrap(), before, "{ext}: source modified");
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// gqrx name: rate and type from the fields.
#[test]
fn gqrx_name_info() {
    let d = dir("gqrx");
    let p = d.join("gqrx_20250101_120000_145000000_2400000_fc.raw");
    let x = sa_gen::complex_tone(2.4e6, 4096, 100e3, 0.3);
    let mut f = std::fs::File::create(&p).unwrap();
    sa_io::write_raw(&mut f, &x, SampleType::F32, Endianness::Little).unwrap();
    drop(f);
    let text = ok(&["info", s(&p)]);
    assert_eq!(line(&text, "Sample rate: "), "2400000 Hz", "{text}");
    assert_eq!(line(&text, "Samples: "), "4096", "{text}");
    assert!(line(&text, "Format: ").contains("f32"), "{text}");
    let _ = std::fs::remove_dir_all(&d);
}

/// Missing RIFF with an unknown extension → "not a sound file" error with the options hint
/// (raw only by extension or explicit --raw / --type); partial trailing frame ignored; empty
/// files and broken WAVs fail (or report 0 samples) without a panic.
#[test]
fn odd_empty_and_broken_files() {
    let d = dir("odd");
    // No RIFF, unknown extension: not a sound file (F-12), the error names the options.
    let p = d.join("capture.xyz");
    std::fs::write(&p, [0u8; 101]).unwrap();
    let err = fails(&["info", s(&p)]);
    assert!(err.contains("not a sound file"), "{err}");
    assert!(err.contains("--raw"), "{err}");
    // Explicit --raw reads it as i16 real 8000 Hz (101 bytes → 50 samples).
    let text = ok(&["info", s(&p), "--raw"]);
    assert!(line(&text, "Format: ").starts_with("RAW"), "{text}");
    assert_eq!(line(&text, "Samples: "), "50", "{text}");
    let text = ok(&["info", s(&p), "--type", "cs8"]);
    assert_eq!(line(&text, "Kind: "), "complex (I/Q)", "{text}");
    assert_eq!(line(&text, "Samples: "), "50", "{text}");
    // No extension at all: same error + hint.
    let p = d.join("capture");
    std::fs::write(&p, [0u8; 64]).unwrap();
    let err = fails(&["info", s(&p)]);
    assert!(err.contains("--raw"), "{err}");
    // Odd size cf32: 3 full frames + 5 bytes.
    let p = d.join("odd_48000SPS.cf32");
    std::fs::write(&p, [0u8; 29]).unwrap();
    let text = ok(&["info", s(&p)]);
    assert_eq!(line(&text, "Samples: "), "3", "{text}");
    // Empty raw file.
    let e = d.join("empty_48000SPS.cs16");
    std::fs::write(&e, b"").unwrap();
    let o = sa(&["info", s(&e)]);
    assert_ne!(o.status.code(), Some(101), "panicked");
    assert!(!String::from_utf8_lossy(&o.stderr).contains("panicked"));
    // Broken .wav → WAV error.
    let b = d.join("broken.wav");
    std::fs::write(&b, [7u8; 64]).unwrap();
    let err = fails(&["info", s(&b)]);
    assert!(!err.is_empty());
    // Empty .wav.
    let b = d.join("empty.wav");
    std::fs::write(&b, b"").unwrap();
    fails(&["info", s(&b)]);
    // Nonexistent raw file.
    fails(&["info", s(&d.join("missing.cf32"))]);
    // Invalid --raw-sr.
    let p = d.join("x_48000SPS.cf32");
    std::fs::write(&p, [0u8; 64]).unwrap();
    fails(&["info", s(&p), "--raw-sr", "0"]);
    fails(&["info", s(&p), "--raw-sr", "-5"]);
    fails(&["info", s(&p), "--type", "zz"]);
    let _ = std::fs::remove_dir_all(&d);
}
