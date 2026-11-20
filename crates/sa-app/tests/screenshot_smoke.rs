//! Smoke test of `signals-analyzer --screenshot` (needs a display / GPU, so `#[ignore]`d):
//! run with `cargo test -p sa-app --release --test screenshot_smoke -- --ignored`.
//! Set `SA_TEST_PNG_DIR` to keep the PNGs for visual inspection.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use sa_core::{Complex32, Samples};
use sa_io::{WavSampleFormat, write_wav_file};

fn png_size(bytes: &[u8]) -> (u32, u32) {
    assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n");
    let w = u32::from_be_bytes(bytes[16..20].try_into().unwrap());
    let h = u32::from_be_bytes(bytes[20..24].try_into().unwrap());
    (w, h)
}

fn out_dir() -> PathBuf {
    match std::env::var("SA_TEST_PNG_DIR") {
        Ok(d) => PathBuf::from(d),
        Err(_) => {
            let d = std::env::temp_dir().join(format!("sa-shot-{}", std::process::id()));
            std::fs::create_dir_all(&d).unwrap();
            d
        }
    }
}

/// Run the app with a hard wall-clock limit; returns (success, stderr, elapsed).
fn run_app(args: &[&str], limit: Duration) -> (bool, String, Duration) {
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
            return (status.success(), err, t.elapsed());
        }
        if t.elapsed() > limit {
            let _ = child.kill();
            panic!("signals-analyzer did not exit within {limit:?}: {args:?}");
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

fn shot(name: &str, file: &Path, extra: &[&str], size: (u32, u32)) -> PathBuf {
    let png = out_dir().join(name);
    let _ = std::fs::remove_file(&png);
    let sz = format!("{}x{}", size.0, size.1);
    let mut args = vec![
        "--screenshot",
        png.to_str().unwrap(),
        "--size",
        &sz,
        "--timeout",
        "30",
        file.to_str().unwrap(),
    ];
    args.extend_from_slice(extra);
    let (ok, err, el) = run_app(&args, Duration::from_secs(90));
    eprintln!("{name}: exit ok={ok} in {el:?}; stderr: {}", err.trim());
    assert!(ok, "app failed: {err}");
    assert!(!err.contains("panicked"), "{err}");
    assert!(!err.contains("timeout"), "screenshot timed out: {err}");
    let bytes = std::fs::read(&png).expect("screenshot PNG written");
    assert!(
        bytes.len() > 10_000,
        "suspiciously small PNG ({} bytes)",
        bytes.len()
    );
    let (w, h) = png_size(&bytes);
    // Physical pixels: 1× or 2× (Retina) of the requested logical size, ± window decorations.
    let ok_dim = |got: u32, want: u32| {
        [1u32, 2]
            .iter()
            .any(|&s| (i64::from(got) - i64::from(want * s)).abs() <= 80 * i64::from(s))
    };
    assert!(
        ok_dim(w, size.0) && ok_dim(h, size.1),
        "{name}: {w}x{h} for {size:?}"
    );
    png
}

// sa-app has no dev-dependency on sa-gen: minimal local generators.
fn tone(sr: f64, n: usize, f: f64, a: f64) -> Vec<f32> {
    (0..n)
        .map(|i| (a * (std::f64::consts::TAU * (i as f64 * f / sr).fract()).sin()) as f32)
        .collect()
}

fn ctone(sr: f64, n: usize, f: f64, a: f64) -> Vec<Complex32> {
    (0..n)
        .map(|i| {
            let ph = std::f64::consts::TAU * (i as f64 * f / sr).fract();
            Complex32::new((a * ph.cos()) as f32, (a * ph.sin()) as f32)
        })
        .collect()
}

fn noise(n: usize, rms: f64) -> Vec<f32> {
    let mut s = 0x2545_F491_4F6C_DD1Du64;
    let mut u = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    (0..n)
        .map(|_| (rms * (-2.0 * u().ln()).sqrt() * (std::f64::consts::TAU * u()).cos()) as f32)
        .collect()
}

#[test]
#[ignore = "needs a display/GPU; run with --ignored"]
fn screenshot_real_and_iq() {
    let d = std::env::temp_dir().join(format!("sa-shot-in-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let sr = 8000.0;
    let n = 8000 * 20;
    // Real: QPSK-like tone + noise + a short burst at 12 s.
    let mut v: Vec<f32> = tone(sr, n, 1800.0, 0.3)
        .iter()
        .zip(noise(n, 0.02))
        .map(|(a, b)| a + b)
        .collect();
    for (i, b) in tone(sr, 800, 3000.0, 0.5).iter().enumerate() {
        v[12 * 8000 + i] += b;
    }
    let real = d.join("real.wav");
    write_wav_file(&real, &Samples::from(v), sr, WavSampleFormat::Pcm16).unwrap();
    // I/Q: −1000 Hz strong, +2000 Hz weak.
    let iq: Vec<Complex32> = ctone(sr, n, -1000.0, 0.5)
        .iter()
        .zip(ctone(sr, n, 2000.0, 0.05))
        .map(|(x, y)| x + y)
        .collect();
    let iqf = d.join("iq.wav");
    write_wav_file(&iqf, &Samples::from(iq), sr, WavSampleFormat::Float32).unwrap();

    shot(
        "app_real.png",
        &real,
        &["--select-time", "11.5:13", "--select-freq", "1500:2100"],
        (1200, 800),
    );
    shot(
        "app_iq.png",
        &iqf,
        &[
            "--iq",
            "--fft",
            "512",
            "--hop",
            "128",
            "--palette",
            "viridis",
        ],
        (1000, 700),
    );
    shot(
        "app_real_zoom_alc.png",
        &real,
        &[
            "--alc",
            "--view-time",
            "11:14",
            "--view-freq",
            "1000:3500",
            "--win",
            "hann",
        ],
        (1100, 750),
    );
    let _ = std::fs::remove_dir_all(&d);
}
