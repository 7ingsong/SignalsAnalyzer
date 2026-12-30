//! Tester's tests of S-10 (GitHub #45) on `sa sonogram --scale psd` / `--avg K`:
//!
//! * I/Q input: the automatic Top in dB/Hz sits on the two-sided floor σ²/fs and moves by
//!   exactly 10·log10(fs₂/fs₁) between the same samples at 8 kHz and 2 MHz (SA's Top does not
//!   move); real vs I/Q floors (one-sided 2σ²/fs);
//! * `--avg 1` is the default byte for byte (SA, PSD, ALC, I/Q);
//! * `--scale psd --alc` is the dBFS ALC picture (no SA "+1" compression);
//! * invalid `--avg` values fail without a panic; `--scale PSD` (upper case) works;
//! * tiny records (shorter than N/2, shorter than N) with Avg 8 and PSD;
//! * the report's Avg span for I/Q at 48 kHz; the source file is never modified.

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
    let d = std::env::temp_dir().join(format!("sa-s10t-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

/// "Top X <unit>…" → X, checking the unit.
fn top_of(report: &str, unit: &str) -> f64 {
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

/// Run `sa sonogram wav <args> -o png` with no pooling (hop = fft, a tall picture).
fn sono(wav: &Path, png: &Path, extra: &[&str]) -> String {
    let mut v = vec!["sonogram", s(wav), "--max-height", "4096"];
    v.extend_from_slice(extra);
    v.extend(["-o", s(png)]);
    ok(&v)
}

#[test]
fn iq_psd_top_follows_the_sample_rate_and_sa_top_does_not() {
    let d = dir("iqrate");
    let sigma = 0.05f64;
    let x = sa_gen::white_noise(1 << 16, sigma, true, 31);
    let (a, b) = (d.join("a.wav"), d.join("b.wav"));
    write_wav_file(&a, &x, 8000.0, WavSampleFormat::Float32).unwrap();
    write_wav_file(&b, &x, 2.0e6, WavSampleFormat::Float32).unwrap();
    let png = d.join("o.png");
    let common = ["--iq", "--fft", "1024", "--hop", "1024", "--win", "hann"];
    let mut psd = common.to_vec();
    psd.extend(["--scale", "psd"]);
    let ta = top_of(&sono(&a, &png, &psd), "dB/Hz");
    let tb = top_of(&sono(&b, &png, &psd), "dB/Hz");
    let shift = 10.0 * (2.0e6f64 / 8000.0).log10();
    println!("I/Q PSD Top: 8 kHz {ta:.2}, 2 MHz {tb:.2} dB/Hz (shift {shift:.2})");
    assert!(
        (ta - tb - shift).abs() < 0.11,
        "PSD Top {ta} vs {tb}: want a {shift:.2} dB shift"
    );
    // The two-sided floor σ²/fs = −65.1 dB/Hz at 8 kHz; the plain rule puts Top 35…45 dB over it.
    let floor = 10.0 * (sigma * sigma / 8000.0).log10();
    assert!(
        (floor + 33.0..floor + 46.0).contains(&ta),
        "Top {ta} vs floor {floor:.1}"
    );
    let mut sa_args = common.to_vec();
    sa_args.extend(["--scale", "sa"]);
    let sa_a = top_of(&sono(&a, &png, &sa_args), "dB (SA)");
    let sa_b = top_of(&sono(&b, &png, &sa_args), "dB (SA)");
    assert_eq!(sa_a, sa_b, "SA's Top does not depend on fs");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn real_and_iq_floors_one_sided_vs_two_sided() {
    // The same σ: a real record's one-sided floor is 3 dB over the I/Q record's two-sided one.
    let d = dir("kinds");
    let sigma = 0.05f64;
    let (r, q) = (d.join("r.wav"), d.join("q.wav"));
    write_wav_file(
        &r,
        &sa_gen::white_noise(1 << 16, sigma, false, 41),
        8000.0,
        WavSampleFormat::Float32,
    )
    .unwrap();
    write_wav_file(
        &q,
        &sa_gen::white_noise(1 << 16, sigma, true, 42),
        8000.0,
        WavSampleFormat::Float32,
    )
    .unwrap();
    let png = d.join("o.png");
    let args = [
        "--fft", "1024", "--hop", "1024", "--scale", "psd", "--avg", "4",
    ];
    let tr = top_of(&sono(&r, &png, &args), "dB/Hz");
    let mut qa = args.to_vec();
    qa.push("--iq");
    let tq = top_of(&sono(&q, &png, &qa), "dB/Hz");
    println!("PSD Top real {tr:.2}, I/Q {tq:.2} dB/Hz");
    assert!((tr - tq - 3.01).abs() < 1.0, "real {tr} vs I/Q {tq}");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn avg_1_is_the_default_byte_for_byte_in_every_mode() {
    let d = dir("avg1");
    let wav = d.join("t.wav");
    let x = sa_gen::add_awgn(&sa_gen::tone(8000.0, 8000 * 3, 1500.0, 0.3, 0.0), 5.0, 1);
    write_wav_file(&wav, &x, 8000.0, WavSampleFormat::Float32).unwrap();
    let iq = d.join("q.wav");
    let xq = sa_gen::add_awgn(&sa_gen::complex_tone(8000.0, 8000 * 3, -700.0, 0.3), 5.0, 2);
    write_wav_file(&iq, &xq, 8000.0, WavSampleFormat::Float32).unwrap();
    let (a, b) = (d.join("a.png"), d.join("b.png"));
    for (file, extra) in [
        (&wav, vec!["--scale", "sa"]),
        (&wav, vec!["--scale", "psd"]),
        (&wav, vec!["--scale", "psd", "--alc"]),
        (
            &wav,
            vec!["--scale", "psd", "--top", "-30", "--image", "40"],
        ),
        (&wav, vec!["--hres"]),
        (&iq, vec!["--iq", "--scale", "psd"]),
    ] {
        let mut one = vec!["--fft", "512", "--hop", "128"];
        one.extend(extra.iter().copied());
        let dflt = one.clone();
        one.extend(["--avg", "1"]);
        let ra = sono(file, &a, &one);
        let rb = sono(file, &b, &dflt);
        assert_eq!(ra, rb.replace(s(&b), s(&a)), "{extra:?}: reports differ");
        assert_eq!(
            std::fs::read(&a).unwrap(),
            std::fs::read(&b).unwrap(),
            "{extra:?}: --avg 1 differs from the default"
        );
    }
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn psd_alc_is_the_dbfs_alc_picture() {
    let d = dir("alc");
    let wav = d.join("t.wav");
    let x = sa_gen::add_awgn(&sa_gen::tone(8000.0, 8000 * 3, 900.0, 0.3, 0.0), 0.0, 3);
    write_wav_file(&wav, &x, 8000.0, WavSampleFormat::Float32).unwrap();
    let (a, b) = (d.join("a.png"), d.join("b.png"));
    for avg in ["1", "4"] {
        let base = [
            "--fft", "512", "--hop", "256", "--alc", "--image", "50", "--avg", avg,
        ];
        let mut p = base.to_vec();
        p.extend(["--scale", "psd"]);
        sono(&wav, &a, &p);
        let mut q = base.to_vec();
        q.extend(["--scale", "dbfs"]);
        sono(&wav, &b, &q);
        assert_eq!(
            std::fs::read(&a).unwrap(),
            std::fs::read(&b).unwrap(),
            "Avg {avg}: PSD ALC is not the dBFS ALC"
        );
        // And not SA's ALC (with its +1 compression).
        let mut r = base.to_vec();
        r.extend(["--scale", "sa"]);
        sono(&wav, &b, &r);
        assert_ne!(std::fs::read(&a).unwrap(), std::fs::read(&b).unwrap());
    }
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn invalid_avg_values_and_scale_case() {
    let d = dir("bad");
    let wav = d.join("t.wav");
    write_wav_file(
        &wav,
        &sa_gen::white_noise(8000, 0.1, false, 4),
        8000.0,
        WavSampleFormat::Float32,
    )
    .unwrap();
    let png = d.join("o.png");
    for bad in [
        "-1",
        "2.5",
        "",
        "9",
        "1024",
        "+",
        "0x2",
        "18446744073709551617",
    ] {
        // `--avg=V`, so clap takes "-1" as the value, not as an option.
        let opt = format!("--avg={bad}");
        let e = fails(&["sonogram", s(&wav), &opt, "-o", s(&png)]);
        assert!(
            e.to_lowercase().contains("avg"),
            "--avg {bad:?}: error does not name the option: {e}"
        );
    }
    assert!(!png.exists(), "a refused run wrote a picture");
    // Upper / mixed case scale names.
    for name in ["PSD", "Psd", "SA"] {
        let r = sono(&wav, &png, &["--scale", name, "--avg", "2"]);
        let unit = if name.eq_ignore_ascii_case("psd") {
            "dB/Hz"
        } else {
            "dB (SA)"
        };
        top_of(&r, unit);
    }
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn tiny_records_with_avg_8_and_psd() {
    let d = dir("tiny");
    let png = d.join("o.png");
    for (len, iq) in [
        (1usize, false),
        (50, false),
        (300, false),
        (700, true),
        (1023, false),
    ] {
        let wav = d.join(format!("t{len}.wav"));
        let x = if iq {
            sa_gen::complex_tone(8000.0, len, 1000.0, 0.5)
        } else {
            sa_gen::tone(8000.0, len, 1000.0, 0.5, 0.0)
        };
        write_wav_file(&wav, &x, 8000.0, WavSampleFormat::Float32).unwrap();
        for avg in ["2", "8"] {
            let _ = std::fs::remove_file(&png);
            let mut args = vec![
                "sonogram",
                s(&wav),
                "--fft",
                "1024",
                "--scale",
                "psd",
                "--avg",
                avg,
            ];
            if iq {
                args.push("--iq");
            }
            args.extend(["-o", s(&png)]);
            let o = sa(&args);
            let err = String::from_utf8_lossy(&o.stderr);
            assert!(!err.contains("panicked"), "len {len} Avg {avg}: {err}");
            assert!(o.status.success(), "len {len} Avg {avg}: {err}");
            assert!(png.exists(), "len {len} Avg {avg}: no picture");
            let r = String::from_utf8_lossy(&o.stdout);
            assert!(r.contains(&format!("Avg {avg} = ")), "{r}");
        }
    }
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn avg_span_report_for_iq_at_48k_and_source_untouched() {
    let d = dir("span");
    let wav = d.join("q.wav");
    let x = sa_gen::white_noise(48_000, 0.1, true, 5);
    write_wav_file(&wav, &x, 48_000.0, WavSampleFormat::Pcm16).unwrap();
    let before = std::fs::read(&wav).unwrap();
    let mtime = std::fs::metadata(&wav).unwrap().modified().unwrap();
    let png = d.join("o.png");
    for (avg, want) in [
        ("2", "Avg 2 = 1536 samples = 32.0 ms"),
        ("4", "Avg 4 = 2560 samples = 53.3 ms"),
        ("8", "Avg 8 = 4608 samples = 96.0 ms"),
    ] {
        let r = sono(
            &wav,
            &png,
            &["--iq", "--fft", "1024", "--avg", avg, "--scale", "psd"],
        );
        assert!(r.contains(want), "{r}");
    }
    assert_eq!(std::fs::read(&wav).unwrap(), before, "source modified");
    assert_eq!(std::fs::metadata(&wav).unwrap().modified().unwrap(), mtime);
    let _ = std::fs::remove_dir_all(&d);
}
