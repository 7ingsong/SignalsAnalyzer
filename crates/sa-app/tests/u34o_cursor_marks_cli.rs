//! U-34 follow-up, the real binary: `--cursor-marks normal|large`.
//!
//! * An unknown value exits with code 2 and names the choices, before any window opens (runs
//!   everywhere).
//! * Screenshot mode with `--cursor-marks large` / `LARGE` / `normal` and without the flag
//!   (needs a display / GPU, so `#[ignore]`d; run with
//!   `cargo test -p sa-app --test u34o_cursor_marks_cli -- --ignored`): in the PNG the H
//!   markers' ▶ are counted by their colour — the Large ones cover about four times the
//!   Normal area and have an outline in the complementary colour (110, 255, 110), which
//!   Normal does not paint at all. The remembered settings are not touched.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use sa_core::Samples;
use sa_io::{WavSampleFormat, write_wav_file};

/// The sonogram's H marker colour and its complement (the Large outline).
const H_FILL: [u8; 3] = [255, 110, 255];
const H_OUTLINE: [u8; 3] = [110, 255, 110];

fn run_app(args: &[&str], limit: Duration) -> (Option<i32>, String) {
    let t = Instant::now();
    let mut child = Command::new(env!("CARGO_BIN_EXE_signals-analyzer"))
        .args(args)
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn signals-analyzer");
    loop {
        if let Some(status) = child.try_wait().unwrap() {
            let mut err = String::new();
            use std::io::Read;
            child
                .stderr
                .take()
                .unwrap()
                .read_to_string(&mut err)
                .unwrap();
            return (status.code(), err);
        }
        if t.elapsed() > limit {
            let _ = child.kill();
            panic!("signals-analyzer did not exit within {limit:?}: {args:?}");
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-u34o-cli-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn wav(d: &Path) -> PathBuf {
    let sr = 8000.0;
    let v: Vec<f32> = (0..8000 * 4)
        .map(|i| {
            let t = f64::from(i) / sr;
            (0.3 * (std::f64::consts::TAU * 1800.0 * t).sin()) as f32
        })
        .collect();
    let p = d.join("tone.wav");
    write_wav_file(&p, &Samples::from(v), sr, WavSampleFormat::Pcm16).unwrap();
    p
}

/// An unknown `--cursor-marks` value: exit code 2, the message names both choices, no
/// window, no screenshot.
#[test]
fn unknown_cursor_marks_value_exits_with_2() {
    let d = tmp("bad");
    let f = wav(&d);
    let png = d.join("never.png");
    for bad in ["giant", "", "1", "large,normal"] {
        let (code, err) = run_app(
            &[
                "--cursor-marks",
                bad,
                "--screenshot",
                png.to_str().unwrap(),
                f.to_str().unwrap(),
            ],
            Duration::from_secs(30),
        );
        assert_eq!(code, Some(2), "{bad:?}: {err}");
        assert!(
            err.contains("--cursor-marks") && err.contains("normal") && err.contains("large"),
            "{bad:?}: {err}"
        );
        assert!(!err.contains("panicked"), "{err}");
        assert!(!png.exists(), "{bad:?}: no screenshot");
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// Pixels of exactly `c` in the PNG at `p`.
fn count(p: &Path, c: [u8; 3]) -> usize {
    let dec = png::Decoder::new(std::io::BufReader::new(std::fs::File::open(p).unwrap()));
    let mut r = dec.read_info().unwrap();
    let mut buf = vec![0; r.output_buffer_size().unwrap()];
    let info = r.next_frame(&mut buf).unwrap();
    let ch = info.color_type.samples();
    buf[..info.buffer_size()]
        .chunks(ch)
        .filter(|px| px[..3] == c)
        .count()
}

#[test]
#[ignore = "needs a display/GPU; run with --ignored"]
fn screenshot_with_cursor_marks() {
    let d = tmp("shot");
    let f = wav(&d);
    let shoot = |name: &str, flag: Option<&str>| -> (usize, usize) {
        let png = d.join(name);
        let mut args = vec![
            "--screenshot",
            png.to_str().unwrap(),
            "--size",
            "1000x700",
            "--timeout",
            "30",
            "--select-time",
            "1:2",
            "--select-freq",
            "1000:2600",
        ];
        if let Some(v) = flag {
            args.extend(["--cursor-marks", v]);
        }
        args.push(f.to_str().unwrap());
        let (code, err) = run_app(&args, Duration::from_secs(90));
        assert_eq!(code, Some(0), "{name}: {err}");
        assert!(!err.contains("panicked"), "{err}");
        let fill = count(&png, H_FILL);
        let outline = count(&png, H_OUTLINE);
        eprintln!("{name}: ▶ fill colour {fill} px, outline colour {outline} px");
        (fill, outline)
    };
    let (n_fill, n_out) = shoot("normal.png", Some("normal"));
    let (d_fill, d_out) = shoot("default.png", None);
    let (l_fill, l_out) = shoot("large.png", Some("large"));
    let (u_fill, u_out) = shoot("upper.png", Some("LARGE"));
    assert_eq!(n_out, 0, "Normal: no outline");
    assert_eq!(d_out, 0, "default (screenshot mode): Normal");
    assert!(n_fill.abs_diff(d_fill) <= n_fill / 50, "{n_fill} {d_fill}");
    assert!(l_out > 50, "Large: outline painted ({l_out} px)");
    // Two ▶: Normal 5 × 8, Large 10 × 16 (4× the area); the H lines (1 pt each) are the
    // same in both.
    assert!(
        l_fill > n_fill + 100,
        "Large ▶ larger: {l_fill} vs {n_fill}"
    );
    assert!(
        u_fill.abs_diff(l_fill) <= l_fill / 50 && u_out > 50,
        "LARGE"
    );
    let _ = std::fs::remove_dir_all(&d);
}
