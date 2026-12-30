//! F-12 tester suite (GitHub issue #19) for `sa`: every data option on every kind of file.
//!
//! * Not a sound file (text, empty, tiny, random binary, AVI) and a damaged WAV header
//!   (truncated RIFF, bad `fmt `): every command fails with exit code 1 and a message naming
//!   the options; any single RAW option (`--raw`, `--type`, `--iq`, `--raw-sr`, `--endian`,
//!   `--data-start`, `--prescale`, `--raw-channels`, `--raw-channel`) opens it as raw.
//! * A valid WAV (any extension) is never read as raw by `--iq`, `--raw-sr` or `--endian`.
//! * Raw extension, sidecar, file name with the type and the rate, SigMF: open without
//!   options. Files are generated in temp dirs; the source file is never modified.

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

/// Runs `args`, expects exit code 1 (never a panic / usage error) and returns stderr.
fn fails(args: &[&str]) -> String {
    let o = sa(args);
    let err = String::from_utf8_lossy(&o.stderr).into_owned();
    assert_eq!(
        o.status.code(),
        Some(1),
        "sa {args:?}: expected exit code 1:\nstdout {}\nstderr {err}",
        String::from_utf8_lossy(&o.stdout)
    );
    assert!(!err.contains("panicked"), "{err}");
    err
}

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-f12t-cli-{tag}-{}", std::process::id()));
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

fn write(d: &Path, name: &str, bytes: &[u8]) -> PathBuf {
    let p = d.join(name);
    std::fs::write(&p, bytes).unwrap();
    p
}

/// Deterministic pseudo-random bytes, never starting with "RIFF".
fn random_bytes(n: usize) -> Vec<u8> {
    let mut s: u32 = 0x1234_5679;
    let mut v: Vec<u8> = (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s >> 24) as u8
        })
        .collect();
    if v.len() >= 4 && &v[..4] == b"RIFF" {
        v[0] = 0;
    }
    v
}

/// A valid 16-bit mono WAV, 11025 Hz, 100 frames (44-byte header + 200 bytes).
fn wav_bytes(d: &Path) -> Vec<u8> {
    let p = d.join("tmp-src.wav");
    let x = sa_core::Samples::Real(vec![0.25f32; 100].into());
    sa_io::write_wav_file(&p, &x, 11_025.0, sa_io::WavSampleFormat::Pcm16).unwrap();
    let b = std::fs::read(&p).unwrap();
    std::fs::remove_file(&p).unwrap();
    b
}

/// The "please set / use options" error with the CLI's option names.
fn assert_options_message(err: &str, what: &str) {
    assert!(err.contains(what), "'{what}' missing: {err}");
    for flag in [
        "--type",
        "--raw-sr",
        "--data-start",
        "--raw-channels",
        "--endian",
        "--raw",
    ] {
        assert!(err.contains(flag), "{flag} missing: {err}");
    }
}

/// Each single data option, and the i16 sample count it gives for a file of `len` bytes
/// (SA's default type i16, 8000 Hz).
fn single_options(len: usize) -> Vec<(Vec<&'static str>, usize, f64)> {
    vec![
        (vec!["--raw"], len / 2, 8000.0),
        (vec!["--type", "u8"], len, 8000.0),
        (vec!["--type", "f32"], len / 4, 8000.0),
        (vec!["--type", "cs16"], len / 4, 8000.0),
        (vec!["--iq"], len / 4, 8000.0),
        (vec!["--raw-sr", "16000"], len / 2, 16_000.0),
        (vec!["--endian", "big"], len / 2, 8000.0),
        (vec!["--data-start", "2"], len.saturating_sub(2) / 2, 8000.0),
        (vec!["--prescale", "2"], len / 2, 8000.0),
        (vec!["--raw-channels", "2"], len / 4, 8000.0),
        (vec!["--raw-channel", "1"], len / 2, 8000.0),
    ]
}

/// Not-a-sound-file kinds: (name, bytes, expected message).
fn not_sound_files(d: &Path) -> Vec<(PathBuf, &'static str)> {
    let good = wav_bytes(d);
    let mut bad_fmt = good.clone();
    bad_fmt[32..34].copy_from_slice(&0u16.to_le_bytes()); // block align 0
    vec![
        (
            write(d, "notes.txt", b"Plain text.\nNot samples.\n"),
            "not a sound file",
        ),
        (write(d, "empty.txt", b""), "not a sound file"),
        (write(d, "tiny", b"abc"), "not a sound file"),
        (write(d, "tiny43.log", &[9u8; 43]), "not a sound file"),
        (
            write(d, "blob.xyz", &random_bytes(1000)),
            "not a sound file",
        ),
        (
            write(d, "clip.avi", b"RIFF\x10\x00\x00\x00AVI LIST0000junk"),
            "not a sound file",
        ),
        (write(d, "cut.wav", &good[..30]), "damaged WAV header"),
        (write(d, "hdr.wav", &good[..12]), "damaged WAV header"),
        (write(d, "badfmt.wav", &bad_fmt), "damaged WAV header"),
        // A raw extension does not hide a damaged header.
        (write(d, "cut.raw", &good[..30]), "damaged WAV header"),
        (write(d, "badfmt.dat", &bad_fmt), "damaged WAV header"),
    ]
}

#[test]
fn not_sound_files_fail_without_options_and_open_with_any_single_option() {
    let d = dir("matrix");
    for (p, what) in not_sound_files(&d) {
        let before = std::fs::read(&p).unwrap();
        let err = fails(&["info", s(&p)]);
        assert_options_message(&err, what);
        let len = before.len();
        for (opt, samples, sr) in single_options(len) {
            let mut args = vec!["info", s(&p)];
            args.extend(opt.iter().copied());
            let text = ok(&args);
            assert!(text.contains("Format: RAW"), "{args:?}:\n{text}");
            assert_eq!(
                line(&text, "Samples: "),
                samples.to_string(),
                "{args:?}:\n{text}"
            );
            assert_eq!(
                line(&text, "Sample rate: "),
                format!("{sr} Hz"),
                "{args:?}:\n{text}"
            );
        }
        // The source is never modified, no sidecar is written.
        assert_eq!(std::fs::read(&p).unwrap(), before, "{}", p.display());
        assert!(!sa_io::sidecar_path(&p).exists());
    }
    // A damaged header under an SDR extension: refused; an option opens it with the
    // extension's type (cs16: 4 bytes an I/Q sample).
    let good = wav_bytes(&d);
    let p = write(&d, "cut.cs16", &good[..30]);
    assert_options_message(&fails(&["info", s(&p)]), "damaged WAV header");
    let text = ok(&["info", s(&p), "--raw-sr", "16000"]);
    assert_eq!(line(&text, "Kind: "), "complex (I/Q)", "{text}");
    assert_eq!(line(&text, "Samples: "), "7", "{text}");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn every_file_command_refuses_a_not_sound_file_and_writes_nothing() {
    let d = dir("cmds");
    let p = write(&d, "blob.xyz", &random_bytes(4000));
    let cut = write(&d, "cut.wav", &wav_bytes(&d)[..30]);
    let out_wav = d.join("out.wav");
    let out_png = d.join("out.png");
    for (file, what) in [(&p, "not a sound file"), (&cut, "damaged WAV header")] {
        let f = s(file);
        let cmds: Vec<Vec<&str>> = vec![
            vec!["info", f],
            vec!["op", "invert", f, "-o", s(&out_wav)],
            vec!["sonogram", f, "-o", s(&out_png)],
            vec!["measure", "freq", f],
            vec!["measure", "adp", f],
            vec!["measure", "spectrum", f],
            vec!["harmonics", f],
            vec!["fsk-params", f, "--br", "100"],
            vec!["ofdm", "find-ct", f],
        ];
        for args in cmds {
            let err = fails(&args);
            assert_options_message(&err, what);
            assert!(!out_wav.exists() && !out_png.exists(), "{args:?} wrote");
        }
    }
    // With an option the same commands run.
    ok(&[
        "op",
        "invert",
        s(&p),
        "-o",
        s(&out_wav),
        "--raw-sr",
        "16000",
    ]);
    let text = ok(&["info", s(&out_wav)]);
    assert_eq!(line(&text, "Sample rate: "), "16000 Hz", "{text}");
    assert_eq!(line(&text, "Frames: "), "2000", "{text}");
    ok(&["sonogram", s(&p), "-o", s(&out_png), "--type", "u8"]);
    assert!(out_png.exists());
    ok(&["measure", "freq", s(&p), "--raw-sr", "8000"]);
    ok(&["info", s(&cut), "--raw-sr", "8000"]);
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn preview_shows_the_guess_of_a_not_sound_file() {
    let d = dir("preview");
    let p = write(&d, "blob.xyz", &random_bytes(768));
    let text = ok(&["preview", s(&p)]);
    assert!(
        line(&text, "Detected: ").starts_with("Not a sound file, 768 bytes; preview guess"),
        "{text}"
    );
    assert!(text.contains("  Not a sound file\n"), "{text}");
    assert!(text.contains("  Data size = 768\n"), "{text}");
    let cut = write(&d, "cut.wav", &wav_bytes(&d)[..30]);
    let text = ok(&["preview", s(&cut)]);
    assert!(
        line(&text, "Detected: ").starts_with("Damaged WAV header, 30 bytes"),
        "{text}"
    );
    // Empty file: the preview does not fail.
    let e = write(&d, "empty.txt", b"");
    let text = ok(&["preview", s(&e)]);
    assert!(text.contains("Not a sound file"), "{text}");
    let _ = std::fs::remove_dir_all(&d);
}

/// A valid WAV (header 11025 Hz, mono, 100 frames) is read by its header with `--iq`,
/// `--raw-sr`, `--endian` alone, whatever its extension: those options never make it raw.
#[test]
fn valid_wav_is_not_forced_to_raw_by_non_forcing_options() {
    let d = dir("wav");
    let good = wav_bytes(&d);
    for name in ["ok.wav", "ok.txt", "ok"] {
        let p = write(&d, name, &good);
        let text = ok(&["info", s(&p)]);
        assert_eq!(line(&text, "Sample rate: "), "11025 Hz", "{name}:\n{text}");
        assert_eq!(line(&text, "Frames: "), "100", "{name}:\n{text}");
        for opt in [
            vec!["--iq"],
            vec!["--raw-sr", "16000"],
            vec!["--endian", "big"],
        ] {
            let mut args = vec!["info", s(&p)];
            args.extend(opt.iter().copied());
            let text = ok(&args);
            assert!(!text.contains("Format: RAW"), "{args:?}:\n{text}");
            assert_eq!(
                line(&text, "Sample rate: "),
                "11025 Hz",
                "{args:?}:\n{text}"
            );
            assert_eq!(line(&text, "Kind: "), "real", "{args:?}:\n{text}");
        }
        // Forcing options read the header's data region as raw (never a byte-0 guess).
        let text = ok(&["info", s(&p), "--raw"]);
        assert!(line(&text, "Format: ").contains("@44"), "{text}");
        assert_eq!(line(&text, "Samples: "), "100", "{text}");
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// The same with a raw extension: a valid WAV named `.raw` opens by its header (as in the
/// explorer, "by content whatever the extension"), and `--iq` / `--raw-sr` / `--endian` alone
/// must not reinterpret it.
#[test]
fn valid_wav_with_a_raw_extension_is_not_forced_to_raw_by_non_forcing_options() {
    let d = dir("wavraw");
    let good = wav_bytes(&d);
    for name in ["ok.raw", "ok.cs16"] {
        let p = write(&d, name, &good);
        // Without options: the header's rate and data region.
        let text = ok(&["info", s(&p)]);
        assert_eq!(line(&text, "Sample rate: "), "11025 Hz", "{name}:\n{text}");
        for opt in [
            vec!["--iq"],
            vec!["--raw-sr", "16000"],
            vec!["--endian", "big"],
        ] {
            let mut args = vec!["info", s(&p)];
            args.extend(opt.iter().copied());
            let text = ok(&args);
            assert_eq!(
                line(&text, "Sample rate: "),
                "11025 Hz",
                "{args:?}:\n{text}"
            );
            assert_eq!(line(&text, "Kind: "), "real", "{args:?}:\n{text}");
            assert!(!line(&text, "Format: ").contains("BE"), "{args:?}:\n{text}");
        }
    }
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn known_formats_open_without_options_and_take_the_options_as_overrides() {
    let d = dir("known");
    let bytes = random_bytes(4000);
    // Raw extension: SA's default i16 8000 Hz, the extension's type for SDR extensions.
    for (name, samples, kind) in [
        ("rec.raw", 2000, "real"),
        ("rec.bin", 2000, "real"),
        ("rec.cs16", 1000, "complex (I/Q)"),
        ("rec.cu8", 2000, "complex (I/Q)"),
        ("rec.cf32", 500, "complex (I/Q)"),
        ("REC.RAW", 2000, "real"),
    ] {
        let p = write(&d, name, &bytes);
        let text = ok(&["info", s(&p)]);
        assert_eq!(line(&text, "Samples: "), samples.to_string(), "{name}");
        assert_eq!(line(&text, "Kind: "), kind, "{name}");
        // Options override the extension's guess.
        let text = ok(&["info", s(&p), "--raw-sr", "16000"]);
        assert_eq!(line(&text, "Sample rate: "), "16000 Hz", "{name}");
    }
    // Sidecar: its format, options on top.
    let p = write(&d, "export.dump", &bytes);
    let fmt = sa_io::RawFormat {
        sample_type: sa_io::SampleType::U8,
        sample_rate: 22_050.0,
        ..Default::default()
    };
    sa_io::write_sidecar(&p, &fmt).unwrap();
    let text = ok(&["info", s(&p)]);
    assert_eq!(line(&text, "Sample rate: "), "22050 Hz", "{text}");
    assert_eq!(line(&text, "Samples: "), "4000", "{text}");
    let text = ok(&["info", s(&p), "--raw-sr", "44100"]);
    assert_eq!(line(&text, "Sample rate: "), "44100 Hz", "{text}");
    assert_eq!(line(&text, "Samples: "), "4000", "{text}");
    let text = ok(&["info", s(&p), "--data-start", "100"]);
    assert_eq!(line(&text, "Sample rate: "), "22050 Hz", "{text}");
    assert_eq!(line(&text, "Samples: "), "3900", "{text}");
    // A broken sidecar: not a sound file again.
    let p2 = write(&d, "broken.dump", &bytes);
    std::fs::write(sa_io::sidecar_path(&p2), b"{ not json").unwrap();
    assert_options_message(&fails(&["info", s(&p2)]), "not a sound file");
    ok(&["info", s(&p2), "--raw"]);
    // File name with the type and the rate.
    for (name, sr, samples) in [
        ("rec_48000SPS.f32", "48000 Hz", 1000),
        ("rec_250ksps.u8", "250000 Hz", 4000),
        (
            "gqrx_20250101_120000_145000000_2400000_fc.log",
            "2400000 Hz",
            500,
        ),
    ] {
        let p = write(&d, name, &bytes);
        let text = ok(&["info", s(&p)]);
        assert_eq!(line(&text, "Sample rate: "), sr, "{name}:\n{text}");
        assert_eq!(line(&text, "Samples: "), samples.to_string(), "{name}");
    }
    // Only one of them: not a sound file; one option is enough.
    for name in ["rec_48000SPS.txt", "rec.f32", "rec_14485kHz.i16"] {
        let p = write(&d, name, &bytes);
        assert_options_message(&fails(&["info", s(&p)]), "not a sound file");
        ok(&["info", s(&p), "--endian", "little"]);
    }
    // The rate from the name stays when only --type is given.
    let p = d.join("rec_48000SPS.txt");
    let text = ok(&["info", s(&p), "--type", "u8"]);
    assert_eq!(line(&text, "Sample rate: "), "48000 Hz", "{text}");
    assert_eq!(line(&text, "Samples: "), "4000", "{text}");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn sigmf_opens_by_metadata_without_options() {
    let d = dir("sigmf");
    let x: Vec<sa_core::Complex32> = (0..64)
        .map(|i| sa_core::Complex32::new((i as f32 * 0.1).cos(), (i as f32 * 0.1).sin()))
        .collect();
    let meta = sa_io::sigmf::write_sigmf(
        &d.join("rec.sigmf-meta"),
        &sa_core::Samples::Complex(x.into()),
        96_000.0,
        &Default::default(),
    )
    .unwrap();
    let data = d.join("rec.sigmf-data");
    for p in [&meta, &data] {
        let text = ok(&["info", s(p)]);
        assert_eq!(line(&text, "Sample rate: "), "96000 Hz", "{text}");
        // --raw-sr / --iq / --endian alone do not turn it into a not-a-sound-file case.
        ok(&["info", s(p), "--raw-sr", "8000"]);
        ok(&["info", s(p), "--iq"]);
    }
    // Forcing data on the .sigmf-data reads its bytes (cf32 by the metadata).
    let text = ok(&["info", s(&data), "--raw"]);
    assert!(text.contains("Format: RAW"), "{text}");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn missing_file_is_an_io_error_not_a_not_sound_file() {
    let d = dir("missing");
    let p = d.join("nope.txt");
    let err = fails(&["info", s(&p)]);
    assert!(!err.contains("not a sound file"), "{err}");
    let err = fails(&["info", s(&p), "--raw-sr", "8000"]);
    assert!(!err.contains("panicked"), "{err}");
    // A directory is not a sound file either, and does not hang.
    let err = fails(&["info", s(&d)]);
    assert!(!err.contains("panicked"), "{err}");
    let _ = std::fs::remove_dir_all(&d);
}
