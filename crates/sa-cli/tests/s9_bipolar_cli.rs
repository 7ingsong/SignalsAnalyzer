//! S-9 (CLI): `sa sonogram --palette bipolar` renders byte-exact with the library pipeline
//! and the Bipolar LUT; the UI name and aliases are the same palette.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use sa_core::Samples;
use sa_io::{ChannelSelection, WavFile, WavSampleFormat, write_wav_file};

fn sa(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_sa"))
        .args(args)
        .output()
        .expect("failed to run sa")
}

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-s9-cli-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

/// The library pipeline of `sa sonogram --scale dbfs` with the defaults (1024 Kaiser 8, hop
/// 1024, Image 50, Top 0, no ALC, 2048 × 2048 max).
fn expected_png(samples: &Samples, palette: sa_render::Palette) -> Vec<u8> {
    let window = sa_dsp::WindowKind::parse("kaiser", 8.0).unwrap();
    let p = sa_dsp::StftParams {
        avg: 1,
        fft_size: 1024,
        hop: 1024,
        window,
    };
    let stft = sa_dsp::Stft::new(p, samples.kind()).unwrap();
    let cols = stft.n_columns(samples.len());
    let pool = cols.div_ceil(2048).max(1);
    let spec = stft.compute_all(samples, pool);
    let factor = spec.bins.div_ceil(2048).max(1);
    let out_bins = spec.bins.div_ceil(factor);
    let mut data = Vec::new();
    for c in 0..spec.cols {
        for g in spec.column(c).chunks(factor) {
            data.push(g.iter().copied().fold(f32::NEG_INFINITY, f32::max));
        }
    }
    let map = sa_render::LevelMap {
        top_db: 0.0,
        range_db: 50.0,
        alc: false,
    };
    let img = sa_render::render_columns(&data, &spec.peaks, out_bins, &map, palette);
    let mut v = Vec::new();
    img.write_png(&mut v).unwrap();
    v
}

fn render(input: &Path, out: &Path, palette: Option<&str>) -> Vec<u8> {
    let mut args = vec![
        "sonogram",
        s(input),
        "-o",
        s(out),
        "--fft",
        "1024",
        "--hop",
        "1024",
        "--win",
        "kaiser",
        "--image",
        "50",
        "--top",
        "0",
        "--scale",
        "dbfs",
    ];
    if let Some(p) = palette {
        args.extend(["--palette", p]);
    }
    let o = sa(&args);
    assert!(
        o.status.success(),
        "sa {args:?} failed: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    let text = String::from_utf8_lossy(&o.stdout);
    assert!(text.contains("sonogram"), "{text}");
    std::fs::read(out).unwrap()
}

#[test]
fn sonogram_bipolar() {
    let d = dir("render");
    let sr = 8000.0;
    let x = sa_gen::add_awgn(&sa_gen::tone(sr, 8000 * 2, 1200.0, 0.3, 0.0), 20.0, 5);
    let wav = d.join("tone.wav");
    write_wav_file(&wav, &x, sr, WavSampleFormat::Float32).unwrap();
    let samples = WavFile::open(&wav)
        .unwrap()
        .read(ChannelSelection::LEFT)
        .unwrap();
    let out = d.join("bipolar.png");
    let bytes = render(&wav, &out, Some("bipolar"));
    assert!(
        bytes == expected_png(&samples, sa_render::Palette::Bipolar),
        "PNG differs from the library pipeline"
    );
    assert_ne!(bytes, render(&wav, &out, Some("sa")), "Bipolar vs SA");
    for name in ["Bipolar (blue–red)", "BIPOLAR", "blue-red"] {
        assert_eq!(render(&wav, &out, Some(name)), bytes, "'{name}'");
    }
    let _ = std::fs::remove_dir_all(&d);
}
