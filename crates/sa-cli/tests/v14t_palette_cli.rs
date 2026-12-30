//! V-14 tester suite (CLI): `sa sonogram --palette sa-red | sa-violet` renders byte-exact
//! with the library pipeline, the UI names (`"SA red"`, any case) are the same palettes, the
//! three SA palettes give different images, and an unknown name fails cleanly (no panic, no
//! output file). The default stays `sa`.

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
    let d = std::env::temp_dir().join(format!("sa-v14t-cli-{tag}-{}", std::process::id()));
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
fn sonogram_sa_red_and_sa_violet() {
    let d = dir("render");
    let sr = 8000.0;
    let x = sa_gen::add_awgn(&sa_gen::tone(sr, 8000 * 4, 1200.0, 0.3, 0.0), 20.0, 5);
    let wav = d.join("tone.wav");
    write_wav_file(&wav, &x, sr, WavSampleFormat::Float32).unwrap();
    let samples = WavFile::open(&wav)
        .unwrap()
        .read(ChannelSelection::LEFT)
        .unwrap();
    use sa_render::Palette;
    let mut images = Vec::new();
    for (name, pal) in [
        ("sa-red", Palette::SaVmwRed),
        ("sa-violet", Palette::SaVmwPhase),
        ("sa", Palette::Sa),
    ] {
        let out = d.join(format!("{name}.png"));
        let bytes = render(&wav, &out, Some(name));
        assert!(
            bytes == expected_png(&samples, pal),
            "{name}: PNG differs from the library pipeline"
        );
        images.push(bytes);
    }
    assert_ne!(images[0], images[1], "SA red vs SA violet");
    assert_ne!(images[0], images[2], "SA red vs SA");
    assert_ne!(images[1], images[2], "SA violet vs SA");
    // UI names and any case: the same palettes.
    for (name, k) in [
        ("SA red", 0),
        ("SA-RED", 0),
        ("sa_red", 0),
        ("SA violet", 1),
        ("Sa-Violet", 1),
    ] {
        let out = d.join("alias.png");
        assert_eq!(render(&wav, &out, Some(name)), images[k], "'{name}'");
    }
    // The default is still SA.
    let out = d.join("default.png");
    assert_eq!(render(&wav, &out, None), images[2], "default palette");
    // Unknown names: an error naming the palette, no panic, no file.
    for bad in ["sa-purple", "violet", "red", ""] {
        let out = d.join("bad.png");
        let _ = std::fs::remove_file(&out);
        let o = sa(&["sonogram", s(&wav), "-o", s(&out), "--palette", bad]);
        let err = String::from_utf8_lossy(&o.stderr);
        assert!(!o.status.success(), "'{bad}' accepted");
        assert_ne!(o.status.code(), Some(101), "'{bad}' panicked: {err}");
        assert!(!err.contains("panicked"), "'{bad}': {err}");
        assert!(err.contains("unknown palette"), "'{bad}': {err}");
        assert!(!out.exists(), "'{bad}': no output written");
    }
    let _ = std::fs::remove_dir_all(&d);
}
