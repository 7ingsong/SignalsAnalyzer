//! U-7 CLI parity: `--start` / `--duration` (seconds) read only a segment of the input of
//! `sa info`, `sa sonogram` and `sa op` (WAV, raw, SigMF). `sa op copy` of a segment equals the
//! same slice of the full file; a segment past the end and bad values are errors.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use sa_core::Samples;
use sa_io::{ChannelSelection, WavFile};

fn sa(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_sa"))
        .args(args)
        .stdin(std::process::Stdio::null())
        .output()
        .expect("failed to run sa")
}

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-u7-cli-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn stdout(o: &Output) -> String {
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    String::from_utf8_lossy(&o.stdout).into_owned()
}

/// 4 s of a ramp at 8 kHz: every sample is distinct, so a wrong offset is visible.
fn ramp() -> Samples {
    (0..32_000)
        .map(|i| (i as f32 / 32_000.0) - 0.5)
        .collect::<Vec<_>>()
        .into()
}

#[test]
fn op_copy_of_a_segment_is_the_slice_for_every_format() {
    let d = dir("op");
    let x = ramp();
    let wav = d.join("r.wav");
    sa_io::write_wav_file(&wav, &x, 8000.0, sa_io::WavSampleFormat::Float32).unwrap();
    let raw = d.join("r_8000SPS.f32");
    let mut b = Vec::new();
    sa_io::write_raw(
        &mut b,
        &x,
        sa_io::SampleType::F32,
        sa_io::Endianness::Little,
    )
    .unwrap();
    std::fs::write(&raw, &b).unwrap();
    let meta = sa_io::sigmf::write_sigmf(
        &d.join("r"),
        &x,
        8000.0,
        &sa_io::sigmf::WriteOptions::default(),
    )
    .unwrap();
    let want = &x.as_real().unwrap()[12_000..20_000];
    for (i, input) in [&wav, &raw, &meta].into_iter().enumerate() {
        let out = d.join(format!("seg{i}.wav"));
        let mut args = vec![
            "op",
            "copy",
            s(input),
            "--start",
            "1.5",
            "--duration",
            "1",
            "--t",
            "0:1",
            "-o",
            s(&out),
        ];
        if i == 1 {
            args.extend(["--type", "f32", "--raw-sr", "8000"]);
        }
        stdout(&sa(&args));
        let got = WavFile::open(&out)
            .unwrap()
            .read(ChannelSelection::LEFT)
            .unwrap();
        assert_eq!(got.as_real().unwrap(), want, "{}", input.display());
    }
    // To the end of the file without --duration.
    let out = d.join("tail.wav");
    stdout(&sa(&[
        "op",
        "copy",
        s(&wav),
        "--start",
        "3.5",
        "--t",
        "0:0.5",
        "-o",
        s(&out),
    ]));
    let got = WavFile::open(&out)
        .unwrap()
        .read(ChannelSelection::LEFT)
        .unwrap();
    assert_eq!(got.as_real().unwrap(), &x.as_real().unwrap()[28_000..]);
    // Errors: past the end, negative start, zero duration.
    for bad in [
        vec!["--start", "10"],
        vec!["--start", "-1"],
        vec!["--duration", "0"],
    ] {
        let mut args = vec!["op", "copy", s(&wav), "--t", "0:0.5", "-o", s(&out)];
        args.extend(bad.iter().copied());
        let o = sa(&args);
        assert!(!o.status.success(), "{bad:?} must fail");
    }
    let o = sa(&[
        "op",
        "copy",
        s(&wav),
        "--start",
        "10",
        "--t",
        "0:0.5",
        "-o",
        s(&out),
    ]);
    assert!(
        String::from_utf8_lossy(&o.stderr).contains("after the end"),
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn info_and_sonogram_of_a_segment() {
    let d = dir("info");
    let wav = d.join("r.wav");
    sa_io::write_wav_file(&wav, &ramp(), 8000.0, sa_io::WavSampleFormat::Float32).unwrap();
    let t = stdout(&sa(&["info", s(&wav), "--start", "1", "--duration", "2"]));
    assert!(t.contains("Segment: 00:00:01.000 + 00:00:02.000"), "{t}");
    assert!(
        t.contains("Segment samples: 8000 … 24000 (16000 samples"),
        "{t}"
    );
    assert!(t.contains("Statistics (segment):"), "{t}");
    // Peak of the ramp in [1 s, 3 s): |8000/32000 − 0.5| = 0.25.
    assert!(t.contains("peak 0.250000"), "{t}");
    let full = stdout(&sa(&["info", s(&wav)]));
    assert!(full.contains("peak 0.500000"), "{full}");
    let png = d.join("seg.png");
    stdout(&sa(&[
        "sonogram",
        s(&wav),
        "--start",
        "1",
        "--duration",
        "1",
        "--fft",
        "256",
        "-o",
        s(&png),
    ]));
    assert!(png.exists());
    let _ = std::fs::remove_dir_all(&d);
}
