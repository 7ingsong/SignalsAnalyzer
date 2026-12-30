//! S-10 (GitHub #45): `sa sonogram --scale psd` and `--avg K`.
//!
//! * PSD: the automatic Top of white noise, in dB/Hz, stays put when SizeFFT or WinF change
//!   (SA's scale moves by 3 dB per SizeFFT doubling); the PSD picture is the dBFS picture with
//!   Top shifted by the PSD constant, byte for byte (the whole band, DC and Nyquist included:
//!   as the app, the picture leaves out the one-row DC / Nyquist correction).
//! * Avg: `--avg 1` is the default, byte for byte; `--avg 4` reports its time span; values
//!   other than 1, 2, 4, 8 are refused.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use sa_io::{WavSampleFormat, write_wav_file};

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
        "sa {args:?} failed: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn fails(args: &[&str]) -> String {
    let o = sa(args);
    let err = String::from_utf8_lossy(&o.stderr).into_owned();
    assert!(!o.status.success(), "sa {args:?} unexpectedly succeeded");
    assert!(!err.contains("panicked"), "sa {args:?} panicked:\n{err}");
    err
}

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-s10-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

/// "Top X <unit> (auto)…" → X.
fn top_of(report: &str, unit: &str) -> f32 {
    let line = report
        .lines()
        .find(|l| l.trim_start().starts_with("Top "))
        .unwrap_or_else(|| panic!("no Top line in {report}"));
    assert!(line.contains(unit), "{line}");
    line.trim_start()["Top ".len()..]
        .split_whitespace()
        .next()
        .unwrap()
        .parse()
        .unwrap()
}

fn noise_wav(d: &Path) -> PathBuf {
    let wav = d.join("noise.wav");
    let x = sa_gen::white_noise(8000 * 8, 0.05, false, 9);
    write_wav_file(&wav, &x, 8000.0, WavSampleFormat::Float32).unwrap();
    wav
}

#[test]
fn psd_auto_top_does_not_follow_sizefft_or_winf() {
    let d = dir("top");
    let wav = noise_wav(&d);
    let png = d.join("o.png");
    let run = |fft: &str, win: &str, scale: &str| {
        ok(&[
            "sonogram",
            s(&wav),
            "--fft",
            fft,
            // No max-pooling of columns or bins (it lifts the floor of a picture).
            "--hop",
            fft,
            "--max-height",
            "4096",
            "--win",
            win,
            "--scale",
            scale,
            "-o",
            s(&png),
        ])
    };
    let unit = "dB/Hz";
    let a = top_of(&run("256", "kaiser", "psd"), unit);
    let b = top_of(&run("4096", "kaiser", "psd"), unit);
    let c = top_of(&run("1024", "rect", "psd"), unit);
    assert!((a - b).abs() < 1.0, "PSD Top {a} vs {b}");
    assert!((a - c).abs() < 1.0, "PSD Top {a} vs {c}");
    // Noise σ = 0.05 at 8 kHz: 2σ²/fs = −62.0 dB/Hz; Top = the floor + 35…45 dB.
    assert!((-30.0..-15.0).contains(&a), "{a}");
    // SA's scale moves with SizeFFT (12 dB from 256 to 4096).
    let sa_a = top_of(&run("256", "kaiser", "sa"), "dB (SA)");
    let sa_b = top_of(&run("4096", "kaiser", "sa"), "dB (SA)");
    assert!(sa_a - sa_b > 6.0, "SA Top {sa_a} vs {sa_b}");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn psd_picture_is_dbfs_with_a_shifted_top() {
    let d = dir("png");
    let wav = d.join("tone.wav");
    let x = sa_gen::add_awgn(&sa_gen::tone(8000.0, 8000 * 4, 1234.0, 0.3, 0.0), 10.0, 2);
    write_wav_file(&wav, &x, 8000.0, WavSampleFormat::Float32).unwrap();
    let p = sa_dsp::StftParams {
        fft_size: 1024,
        hop: 256,
        window: sa_dsp::WindowKind::Hann,
        avg: 1,
    };
    let off = sa_dsp::level::psd_offset_db(&p, sa_core::SignalKind::Real, 8000.0) as f32;
    let (a, b) = (d.join("psd.png"), d.join("dbfs.png"));
    let top_psd = -40.0f32;
    let common = [
        "--fft", "1024", "--hop", "256", "--win", "hann", "--image", "60",
    ];
    let mut args = vec!["sonogram", s(&wav)];
    args.extend(common);
    let t1 = top_psd.to_string();
    let mut psd = args.clone();
    psd.extend(["--scale", "psd", "--top", &t1, "-o", s(&a)]);
    let r = ok(&psd);
    assert!(r.contains("Top -40.0 dB/Hz, Image 60.0 dB"), "{r}");
    let t2 = (top_psd - off).to_string();
    let mut dbfs = args.clone();
    dbfs.extend(["--scale", "dbfs", "--top", &t2, "-o", s(&b)]);
    ok(&dbfs);
    assert_eq!(std::fs::read(&a).unwrap(), std::fs::read(&b).unwrap());
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn avg_flag() {
    let d = dir("avg");
    let wav = noise_wav(&d);
    let (a, b) = (d.join("a.png"), d.join("b.png"));
    let base = ["sonogram", s(&wav), "--fft", "1024", "--hop", "256"];
    let mut one = base.to_vec();
    one.extend(["--avg", "1", "-o", s(&a)]);
    let r = ok(&one);
    assert!(!r.contains("Avg"), "{r}");
    let mut dflt = base.to_vec();
    dflt.extend(["-o", s(&b)]);
    ok(&dflt);
    assert_eq!(std::fs::read(&a).unwrap(), std::fs::read(&b).unwrap());
    let mut four = base.to_vec();
    four.extend(["--avg", "4", "-o", s(&a)]);
    let r = ok(&four);
    assert!(r.contains("Avg 4 = 2560 samples = 320.0 ms"), "{r}");
    assert_ne!(std::fs::read(&a).unwrap(), std::fs::read(&b).unwrap());
    // With PSD too.
    let mut both = base.to_vec();
    both.extend(["--avg", "8", "--scale", "psd", "-o", s(&a)]);
    let r = ok(&both);
    assert!(r.contains("dB/Hz"), "{r}");
    for bad in ["3", "0", "16", "x"] {
        let mut v = base.to_vec();
        v.extend(["--avg", bad, "-o", s(&a)]);
        let e = fails(&v);
        assert!(e.contains("avg") || e.contains("Avg"), "{e}");
    }
    let mut v = base.to_vec();
    v.extend(["--scale", "foo", "-o", s(&a)]);
    assert!(fails(&v).contains("psd"));
    let _ = std::fs::remove_dir_all(&d);
}
