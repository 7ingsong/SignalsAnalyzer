//! Tester's tests of the U-35 / S-9 flags of the real binary:
//!
//! * `--vmw-palette` with an unknown name and `--palette` with an unknown name exit with code 2
//!   and a message before any window opens, no screenshot (runs everywhere);
//! * screenshot mode (needs a display / GPU, `#[ignore]`d; run with
//!   `cargo test -p sa-app --test u35t_palette_flags -- --ignored`): `--palette bipolar` paints
//!   the sonogram with the Bipolar LUT (and no SA colours), `--vmw-palette bipolar --open vmw`
//!   paints the VMW raster with it, `--vmw-palette auto` and `AUTO` are accepted, and
//!   `--show menu-options-palette` shows the menu (a different picture, exit 0).

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use sa_core::Samples;
use sa_io::{WavSampleFormat, write_wav_file};
use sa_render::Palette;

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
    let d = std::env::temp_dir().join(format!("sa-u35t-cli-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A signed waveform: a 1800 Hz tone with noise, 4 s at 8 kHz.
fn wav(d: &Path) -> PathBuf {
    let sr = 8000.0;
    let mut seed = 1u32;
    let v: Vec<f32> = (0..8000 * 4)
        .map(|i| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let n = (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5;
            let t = f64::from(i) / sr;
            (0.3 * (std::f64::consts::TAU * 1800.0 * t).sin()) as f32 + 0.05 * n
        })
        .collect();
    let p = d.join("tone.wav");
    write_wav_file(&p, &Samples::from(v), sr, WavSampleFormat::Pcm16).unwrap();
    p
}

#[test]
fn unknown_vmw_palette_exits_with_2() {
    let d = tmp("bad");
    let f = wav(&d);
    let png = d.join("never.png");
    for bad in ["sepia", "", "auto-sa", "bipolar,viridis", "8"] {
        let (code, err) = run_app(
            &[
                "--vmw-palette",
                bad,
                "--screenshot",
                png.to_str().unwrap(),
                f.to_str().unwrap(),
            ],
            Duration::from_secs(30),
        );
        assert_eq!(code, Some(2), "{bad:?}: {err}");
        assert!(err.contains("unknown VMW palette"), "{bad:?}: {err}");
        assert!(!err.contains("panicked"), "{err}");
        assert!(!png.exists(), "{bad:?}: no screenshot");
    }
    // The sonogram flag the same way.
    let (code, err) = run_app(
        &[
            "--palette",
            "sepia",
            "--screenshot",
            png.to_str().unwrap(),
            f.to_str().unwrap(),
        ],
        Duration::from_secs(30),
    );
    assert_eq!(code, Some(2), "{err}");
    assert!(err.contains("unknown palette"), "{err}");
    assert!(!png.exists());
    // An unknown --show still names the new menu among the choices.
    let (code, err) = run_app(
        &[
            "--show",
            "menu-nothing",
            "--screenshot",
            png.to_str().unwrap(),
            f.to_str().unwrap(),
        ],
        Duration::from_secs(30),
    );
    assert_eq!(code, Some(2), "{err}");
    assert!(err.contains("menu-options-palette"), "{err}");
    let _ = std::fs::remove_dir_all(&d);
}

/// RGB pixels of the PNG at `p`.
fn pixels(p: &Path) -> Vec<[u8; 3]> {
    let dec = png::Decoder::new(std::io::BufReader::new(std::fs::File::open(p).unwrap()));
    let mut r = dec.read_info().unwrap();
    let mut buf = vec![0; r.output_buffer_size().unwrap()];
    let info = r.next_frame(&mut buf).unwrap();
    let ch = info.color_type.samples();
    buf[..info.buffer_size()]
        .chunks(ch)
        .map(|px| [px[0], px[1], px[2]])
        .collect()
}

/// Pixels whose colour is in `p`'s LUT and in none of `others`' LUTs.
fn count_lut(px: &[[u8; 3]], p: Palette, others: &[Palette]) -> usize {
    let set = |p: Palette| -> HashSet<[u8; 3]> {
        p.lut_ref().iter().map(|c| [c[0], c[1], c[2]]).collect()
    };
    let mine = set(p);
    let theirs: HashSet<[u8; 3]> = others.iter().flat_map(|&o| set(o)).collect();
    px.iter()
        .filter(|c| mine.contains(*c) && !theirs.contains(*c))
        .count()
}

fn shoot(d: &Path, name: &str, f: &Path, extra: &[&str]) -> Vec<[u8; 3]> {
    let png = d.join(name);
    let mut args = vec![
        "--screenshot",
        png.to_str().unwrap(),
        "--size",
        "1000x700",
        "--timeout",
        "30",
    ];
    args.extend_from_slice(extra);
    args.push(f.to_str().unwrap());
    let (code, err) = run_app(&args, Duration::from_secs(90));
    assert_eq!(code, Some(0), "{name}: {err}");
    assert!(!err.contains("panicked"), "{err}");
    pixels(&png)
}

#[test]
#[ignore = "needs a display/GPU; run with --ignored"]
fn screenshot_palette_flags() {
    let d = tmp("shot");
    let f = wav(&d);
    let others = [Palette::Sa, Palette::SaVmwRed, Palette::SaVmwPhase];
    let sa = shoot(&d, "sa.png", &f, &[]);
    let bi = shoot(&d, "bipolar.png", &f, &["--palette", "bipolar"]);
    let (n_sa, n_bi) = (
        count_lut(&sa, Palette::Bipolar, &others),
        count_lut(&bi, Palette::Bipolar, &others),
    );
    let (s_sa, s_bi) = (
        count_lut(&sa, Palette::Sa, &[Palette::Bipolar]),
        count_lut(&bi, Palette::Sa, &[Palette::Bipolar]),
    );
    eprintln!(
        "sonogram: Bipolar px {n_sa} (default) vs {n_bi} (--palette bipolar); SA px {s_sa} vs {s_bi}"
    );
    assert!(n_bi > 20_000 && n_bi > 10 * n_sa.max(1), "Bipolar sonogram");
    assert!(s_sa > 20_000 && s_bi < s_sa / 10, "SA colours gone");

    // VMW raster: Bipolar by --vmw-palette; auto as SA's rule.
    let vmw = ["--open", "vmw", "--select-time", "1:1.2"];
    let mut a = vmw.to_vec();
    a.extend(["--vmw-palette", "bipolar"]);
    let vb = shoot(&d, "vmw_bipolar.png", &f, &a);
    let mut a = vmw.to_vec();
    a.extend(["--vmw-palette", "AUTO"]);
    let va = shoot(&d, "vmw_auto.png", &f, &a);
    let (b_b, b_a) = (
        count_lut(&vb, Palette::Bipolar, &others),
        count_lut(&va, Palette::Bipolar, &others),
    );
    let red = |px: &[[u8; 3]]| count_lut(px, Palette::SaVmwRed, &[Palette::Bipolar, Palette::Sa]);
    eprintln!(
        "VMW: Bipolar px {b_b} (bipolar) vs {b_a} (auto); SA red px {} vs {}",
        red(&vb),
        red(&va)
    );
    assert!(b_b > 5_000 && b_b > 5 * b_a.max(1), "Bipolar VMW raster");
    assert!(red(&va) > 5_000, "auto: SA red on an amplitude");

    // The menu: exit 0, a different picture.
    let menu = shoot(&d, "menu.png", &f, &["--show", "menu-options-palette"]);
    let diff = menu.iter().zip(&sa).filter(|(a, b)| a != b).count();
    eprintln!("menu: {diff} px differ from the plain shot");
    assert!(diff > 2_000, "the menu is painted");
    let _ = std::fs::remove_dir_all(&d);
}
