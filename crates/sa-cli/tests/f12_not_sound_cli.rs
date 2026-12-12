//! F-12 (issue #19) in `sa`: a file that is not a sound file (no WAV header and no known
//! format, or a damaged WAV header) is refused with the options that give its format and a
//! non-zero exit code; with those options it opens as before. Files whose format is known
//! (raw extension, sidecar, file name with the type and the rate) open without them.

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

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-f12-{tag}-{}", std::process::id()));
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

const TEXT: &[u8] = b"Plain text, not samples.\nSecond line of the text file.\n";

#[test]
fn text_file_is_refused_with_the_options_and_opens_with_them() {
    let d = dir("text");
    let p = d.join("notes.txt");
    std::fs::write(&p, TEXT).unwrap();
    for cmd in ["info", "op"] {
        let mut args = vec![cmd];
        if cmd == "op" {
            args.extend(["copy"]);
        }
        args.push(s(&p));
        let out = d.join("out.wav");
        if cmd == "op" {
            args.extend(["-o", s(&out)]);
        }
        let o = sa(&args);
        let err = String::from_utf8_lossy(&o.stderr);
        assert!(!o.status.success(), "{args:?} succeeded");
        assert_eq!(o.status.code(), Some(1), "{err}");
        assert!(err.contains("not a sound file"), "{err}");
        for flag in [
            "--type",
            "--raw-sr",
            "--data-start",
            "--raw-channels",
            "(Use options)",
        ] {
            assert!(err.contains(flag), "{flag} missing: {err}");
        }
        assert!(!out.exists(), "nothing written");
    }
    // With the options: opens (i16 by --type, 16 kHz by --raw-sr).
    let text = ok(&["info", s(&p), "--type", "i16", "--raw-sr", "16000"]);
    assert_eq!(line(&text, "Sample rate: "), "16000 Hz", "{text}");
    assert_eq!(
        line(&text, "Samples: "),
        (TEXT.len() / 2).to_string(),
        "{text}"
    );
    // The rate alone is the user's option too (type: SA's default i16).
    let text = ok(&["info", s(&p), "--raw-sr", "8000"]);
    assert_eq!(line(&text, "Sample rate: "), "8000 Hz", "{text}");
    // --data-start alone (implies --raw).
    let text = ok(&["info", s(&p), "--data-start", "2"]);
    assert_eq!(
        line(&text, "Samples: "),
        ((TEXT.len() - 2) / 2).to_string(),
        "{text}"
    );
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn damaged_wav_header_is_not_a_sound_file() {
    let d = dir("damaged");
    let p = d.join("broken.wav");
    std::fs::write(&p, b"RIFF\x10\x00\x00\x00WAVEjunkjunkjunkjunk").unwrap();
    let o = sa(&["info", s(&p)]);
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(!o.status.success());
    assert!(err.contains("damaged WAV header"), "{err}");
    assert!(err.contains("--type"), "{err}");
    // Any RAW option is the user's format, also those that do not force --raw.
    let text = ok(&["info", s(&p), "--raw-sr", "8000"]);
    assert_eq!(line(&text, "Sample rate: "), "8000 Hz", "{text}");
    ok(&["info", s(&p), "--iq"]);
    // A raw extension does not hide a damaged header.
    let r = d.join("broken.raw");
    std::fs::copy(&p, &r).unwrap();
    let o = sa(&["info", s(&r)]);
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("damaged WAV header"));
    ok(&["info", s(&r), "--raw-sr", "8000"]);
    // Another RIFF type (AVI) is not a sound file.
    let a = d.join("clip.avi");
    std::fs::write(&a, b"RIFF\x10\x00\x00\x00AVI LIST0000junk").unwrap();
    let o = sa(&["info", s(&a)]);
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("not a sound file"));
    // A valid WAV is not read as data by --raw-sr / --iq alone.
    let w = d.join("ok.wav");
    let x = sa_core::Samples::Real(vec![0.1f32; 100].into());
    sa_io::write_wav_file(&w, &x, 11025.0, sa_io::WavSampleFormat::Pcm16).unwrap();
    let text = ok(&["info", s(&w), "--raw-sr", "8000"]);
    assert_eq!(line(&text, "Sample rate: "), "11025 Hz", "{text}");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn known_formats_open_without_options() {
    let d = dir("known");
    // Raw extension (SA's default type and rate).
    let p = d.join("capture.raw");
    std::fs::write(&p, [0u8; 64]).unwrap();
    let text = ok(&["info", s(&p)]);
    assert_eq!(line(&text, "Samples: "), "32", "{text}");
    // Sidecar on a non-raw extension.
    let p = d.join("export.txt");
    std::fs::write(&p, [0u8; 64]).unwrap();
    let fmt = sa_io::RawFormat {
        sample_type: sa_io::SampleType::F32,
        sample_rate: 12_000.0,
        ..Default::default()
    };
    sa_io::write_sidecar(&p, &fmt).unwrap();
    let text = ok(&["info", s(&p)]);
    assert_eq!(line(&text, "Sample rate: "), "12000 Hz", "{text}");
    assert_eq!(line(&text, "Samples: "), "16", "{text}");
    // File name with the type and the rate (gqrx `fc`).
    let p = d.join("gqrx_20250101_120000_145000000_2400000_fc.dump");
    std::fs::write(&p, [0u8; 64]).unwrap();
    let text = ok(&["info", s(&p)]);
    assert_eq!(line(&text, "Sample rate: "), "2400000 Hz", "{text}");
    // Only the rate in the name: not a sound file.
    let p = d.join("rec_48000SPS.txt");
    std::fs::write(&p, [0u8; 64]).unwrap();
    let o = sa(&["info", s(&p)]);
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("not a sound file"));
    let _ = std::fs::remove_dir_all(&d);
}
