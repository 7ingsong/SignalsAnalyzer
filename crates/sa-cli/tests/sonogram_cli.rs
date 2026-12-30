//! `sa sonogram` (S-1..S-4, S-6, S-8 palettes): PNG size for real and I/Q inputs and various
//! parameters, byte-exact equality with the library pipeline (STFT → pooling → colormap), and
//! graceful errors. PNGs are also copied to `$SA_TEST_PNG_DIR` (if set) for visual checks.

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
    assert_ne!(o.status.code(), Some(101), "sa {args:?} panicked:\n{err}");
    assert!(!err.contains("panicked"), "sa {args:?} panicked:\n{err}");
    err
}

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-sono-it-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

/// (width, height) from the PNG IHDR.
fn png_size(bytes: &[u8]) -> (u32, u32) {
    assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n");
    assert_eq!(&bytes[12..16], b"IHDR");
    let w = u32::from_be_bytes(bytes[16..20].try_into().unwrap());
    let h = u32::from_be_bytes(bytes[20..24].try_into().unwrap());
    (w, h)
}

fn keep(path: &Path, name: &str) {
    if let Ok(d) = std::env::var("SA_TEST_PNG_DIR") {
        let _ = std::fs::copy(path, Path::new(&d).join(name));
    }
}

struct Opts<'a> {
    fft: usize,
    hop: usize,
    win: &'a str,
    beta: f64,
    image: f32,
    top: f32,
    alc: bool,
    palette: &'a str,
    max_w: usize,
    max_h: usize,
}

/// Expected PNG bytes computed with the library (independent of the CLI code path).
fn expected_png(samples: &Samples, o: &Opts<'_>) -> Vec<u8> {
    let window = sa_dsp::WindowKind::parse(o.win, o.beta).unwrap();
    let p = sa_dsp::StftParams {
        avg: 1,
        fft_size: o.fft,
        hop: o.hop,
        window,
    };
    let stft = sa_dsp::Stft::new(p, samples.kind()).unwrap();
    let cols = stft.n_columns(samples.len());
    let pool = cols.div_ceil(o.max_w.max(1)).max(1);
    let spec = stft.compute_all(samples, pool);
    let factor = spec.bins.div_ceil(o.max_h.max(1)).max(1);
    let out_bins = spec.bins.div_ceil(factor);
    let mut data = Vec::new();
    for c in 0..spec.cols {
        for g in spec.column(c).chunks(factor) {
            data.push(g.iter().copied().fold(f32::NEG_INFINITY, f32::max));
        }
    }
    let map = sa_render::LevelMap {
        top_db: o.top,
        range_db: o.image,
        alc: o.alc,
    };
    let img = sa_render::render_columns(
        &data,
        &spec.peaks,
        out_bins,
        &map,
        sa_render::Palette::parse(o.palette).unwrap(),
    );
    let mut v = Vec::new();
    img.write_png(&mut v).unwrap();
    v
}

fn run_case(input: &Path, iq: bool, samples: &Samples, o: &Opts<'_>, out: &Path) -> (u32, u32) {
    let fft = o.fft.to_string();
    let hop = o.hop.to_string();
    let beta = o.beta.to_string();
    let image = o.image.to_string();
    let top = o.top.to_string();
    let mw = o.max_w.to_string();
    let mh = o.max_h.to_string();
    let mut args = vec![
        "sonogram",
        s(input),
        "-o",
        s(out),
        "--fft",
        &fft,
        "--hop",
        &hop,
        "--win",
        o.win,
        "--beta",
        &beta,
        "--image",
        &image,
        "--top",
        &top,
        "--palette",
        o.palette,
        "--max-width",
        &mw,
        "--max-height",
        &mh,
        // The library pipeline below is the dBFS mapping (`render_columns`).
        "--scale",
        "dbfs",
    ];
    if o.alc {
        args.push("--alc");
    }
    if iq {
        args.push("--iq");
    }
    let text = ok(&args);
    let bytes = std::fs::read(out).unwrap();
    let (w, h) = png_size(&bytes);
    assert!(text.contains(&format!("Wrote {w}x{h} sonogram")), "{text}");
    let expect = expected_png(samples, o);
    assert!(
        bytes == expect,
        "PNG differs from the library pipeline for {args:?}"
    );
    (w, h)
}

#[test]
fn real_and_iq_inputs_match_library_pipeline() {
    let d = dir("pipeline");
    let sr = 8000.0;
    let n = 8000 * 6;
    // Real: tone + noise + a short burst.
    let mut v: Vec<f32> = sa_gen::add_awgn(&sa_gen::tone(sr, n, 1200.0, 0.3, 0.0), 25.0, 1)
        .as_real()
        .unwrap()
        .to_vec();
    let burst = sa_gen::tone(sr, 400, 3000.0, 0.5, 0.0);
    for (i, b) in burst.as_real().unwrap().iter().enumerate() {
        v[20_000 + i] += b;
    }
    let real: Samples = v.into();
    let real_wav = d.join("real.wav");
    write_wav_file(&real_wav, &real, sr, WavSampleFormat::Float32).unwrap();
    // I/Q: tones at −1500 and +2500 Hz.
    let a = sa_gen::complex_tone(sr, n, -1500.0, 0.4);
    let b = sa_gen::complex_tone(sr, n, 2500.0, 0.1);
    let iq: Samples = a
        .as_complex()
        .unwrap()
        .iter()
        .zip(b.as_complex().unwrap())
        .map(|(x, y)| x + y)
        .collect::<Vec<_>>()
        .into();
    let iq_wav = d.join("iq.wav");
    write_wav_file(&iq_wav, &iq, sr, WavSampleFormat::Float32).unwrap();
    // Reload exactly what the CLI sees.
    let real_l = WavFile::open(&real_wav)
        .unwrap()
        .read(ChannelSelection::LEFT)
        .unwrap();
    let iq_l = WavFile::open(&iq_wav)
        .unwrap()
        .read(ChannelSelection::IQ)
        .unwrap();
    assert_eq!(real_l, real);
    assert_eq!(iq_l, iq);

    let cases: Vec<(bool, Opts<'_>, (u32, u32))> = vec![
        // Defaults: 1024 Kaiser 8, 47 columns, 513 bins.
        (
            false,
            Opts {
                fft: 1024,
                hop: 1024,
                win: "kaiser",
                beta: 8.0,
                image: 50.0,
                top: 0.0,
                alc: false,
                palette: "sa",
                max_w: 2048,
                max_h: 2048,
            },
            (47, 513),
        ),
        // Overlap N/4, Hann, viridis, ALC.
        (
            false,
            Opts {
                fft: 256,
                hop: 64,
                win: "hann",
                beta: 8.0,
                image: 60.0,
                top: -10.0,
                alc: true,
                palette: "viridis",
                max_w: 2048,
                max_h: 2048,
            },
            (747, 129),
        ),
        // Column pooling (max width) and bin pooling (max height), flat-top, gray.
        (
            false,
            Opts {
                fft: 2048,
                hop: 16,
                win: "flattop",
                beta: 8.0,
                image: 80.0,
                top: 0.0,
                alc: false,
                palette: "gray",
                max_w: 300,
                max_h: 100,
            },
            (288, 94),
        ),
        // hop > N.
        (
            false,
            Opts {
                fft: 128,
                hop: 500,
                win: "blackman-harris",
                beta: 8.0,
                image: 40.0,
                top: -5.0,
                alc: false,
                palette: "inferno",
                max_w: 2048,
                max_h: 2048,
            },
            (96, 65),
        ),
        // I/Q: N bins, fftshifted.
        (
            true,
            Opts {
                fft: 512,
                hop: 256,
                win: "kaiser",
                beta: 6.0,
                image: 70.0,
                top: 0.0,
                alc: false,
                palette: "sa",
                max_w: 2048,
                max_h: 2048,
            },
            (187, 512),
        ),
        (
            true,
            Opts {
                fft: 16,
                hop: 1,
                win: "rect",
                beta: 8.0,
                image: 50.0,
                top: 0.0,
                alc: true,
                palette: "gray",
                max_w: 1000,
                max_h: 2048,
            },
            (1000, 16),
        ),
        // Max width/height of 1.
        (
            true,
            Opts {
                fft: 64,
                hop: 64,
                win: "hamming",
                beta: 8.0,
                image: 50.0,
                top: 0.0,
                alc: false,
                palette: "sa",
                max_w: 1,
                max_h: 1,
            },
            (1, 1),
        ),
    ];
    for (k, (is_iq, o, size)) in cases.iter().enumerate() {
        let (input, samples) = if *is_iq {
            (&iq_wav, &iq)
        } else {
            (&real_wav, &real)
        };
        let out = d.join(format!("case{k}.png"));
        let got = run_case(input, *is_iq, samples, o, &out);
        assert_eq!(got, *size, "case {k}");
        keep(&out, &format!("cli_case{k}.png"));
    }
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn image_content_sanity() {
    // Grayscale, no ALC: the tone row is white, silent area black, the burst appears only in
    // its columns.
    let d = dir("content");
    let sr = 8000.0;
    let n = 1024;
    let mut v = vec![0.0f32; n * 40];
    let t = sa_gen::tone(sr, n * 40, 1000.0, 1.0, 0.0);
    v.copy_from_slice(t.as_real().unwrap());
    let burst = sa_gen::tone(sr, n, 3000.0, 1.0, 0.0);
    for (i, b) in burst.as_real().unwrap().iter().enumerate() {
        v[n * 25 + i] += b;
    }
    let x: Samples = v.into();
    let wav = d.join("c.wav");
    write_wav_file(&wav, &x, sr, WavSampleFormat::Float32).unwrap();
    let o = Opts {
        fft: 1024,
        hop: 1024,
        win: "hann",
        beta: 8.0,
        image: 50.0,
        top: 0.0,
        alc: false,
        palette: "gray",
        max_w: 2048,
        max_h: 2048,
    };
    let png = d.join("c.png");
    let (w, h) = run_case(&wav, false, &x, &o, &png);
    assert_eq!((w, h), (40, 513));
    // Recompute the image to inspect pixels (byte-equal to the PNG, checked in run_case).
    let stft = sa_dsp::Stft::new(
        sa_dsp::StftParams {
            avg: 1,
            fft_size: 1024,
            hop: 1024,
            window: sa_dsp::WindowKind::Hann,
        },
        sa_core::SignalKind::Real,
    )
    .unwrap();
    let spec = stft.compute_all(&x, 1);
    let img = sa_render::render_columns(
        &spec.data,
        &spec.peaks,
        spec.bins,
        &sa_render::LevelMap::default(),
        sa_render::Palette::Grayscale,
    );
    let px = |c: usize, bin: usize| img.pixels[((img.height - 1 - bin) * img.width + c) * 4];
    for c in 0..40 {
        assert_eq!(px(c, 128), 255, "tone row col {c}");
        assert_eq!(px(c, 450), 0, "silent row col {c}");
        assert_eq!(px(c, 384) == 255, c == 25, "burst row col {c}");
    }
    keep(&png, "cli_content_gray.png");
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn raw_input_and_errors() {
    let d = dir("errors");
    let sr = 8000.0;
    let x = sa_gen::tone(sr, 16_000, 1000.0, 0.5, 0.0);
    let raw = d.join("x.raw");
    let mut f = std::fs::File::create(&raw).unwrap();
    sa_io::write_raw(
        &mut f,
        &x,
        sa_io::SampleType::I16,
        sa_io::Endianness::Little,
    )
    .unwrap();
    drop(f);
    let png = d.join("r.png");
    let text = ok(&[
        "sonogram",
        s(&raw),
        "--raw",
        "--raw-sr",
        "8000",
        "-o",
        s(&png),
        "--fft",
        "256",
        "--hop",
        "256",
    ]);
    assert!(text.contains("Wrote 63x129 sonogram"), "{text}");
    assert_eq!(png_size(&std::fs::read(&png).unwrap()), (63, 129));

    // Empty WAV: error, no panic, no PNG.
    let empty = d.join("empty.wav");
    write_wav_file(
        &empty,
        &Samples::from(Vec::<f32>::new()),
        sr,
        WavSampleFormat::Pcm16,
    )
    .unwrap();
    let e = d.join("e.png");
    let err = fails(&["sonogram", s(&empty), "-o", s(&e)]);
    assert!(err.contains("empty"), "{err}");
    assert!(!e.exists());
    // Bad parameters.
    let wav = d.join("x.wav");
    write_wav_file(&wav, &x, sr, WavSampleFormat::Pcm16).unwrap();
    for bad in [
        vec!["--fft", "1000"],
        vec!["--fft", "8"],
        vec!["--fft", "131072"],
        vec!["--hop", "0"],
        vec!["--win", "triangle"],
        vec!["--palette", "jet"],
        vec!["--image", "abc"],
    ] {
        let mut args = vec!["sonogram", s(&wav), "-o", s(&png)];
        args.extend(bad.iter().copied());
        fails(&args);
    }
    // Missing input, unwritable output, --iq on a mono file, malformed WAV.
    fails(&["sonogram", s(&d.join("nope.wav")), "-o", s(&png)]);
    fails(&["sonogram", s(&wav), "-o", s(&d.join("no_dir/x.png"))]);
    fails(&["sonogram", s(&wav), "--iq", "-o", s(&png)]);
    let junk = d.join("junk.wav");
    std::fs::write(&junk, b"RIFF\x10\x00\x00\x00WAVEjunkjunk").unwrap();
    fails(&["sonogram", s(&junk), "-o", s(&png)]);
    // Negative top and image 0 work.
    ok(&[
        "sonogram",
        "--hop",
        "1024",
        s(&wav),
        "-o",
        s(&png),
        "--top",
        "-30",
        "--image",
        "0",
    ]);
    // Source never modified.
    let before = std::fs::read(&wav).unwrap();
    ok(&["sonogram", "--hop", "1024", s(&wav), "-o", s(&png)]);
    assert_eq!(std::fs::read(&wav).unwrap(), before);
    std::fs::remove_dir_all(&d).unwrap();
}

/// A weak recording (tone at ≈ −54 dBFS over a −100 dBFS-ish floor): without `--top` the CLI
/// uses the app's automatic level (`sa_analysis::levels`, shared code) and the picture is not
/// dark; `--top 0` still overrides it (and is dark).
#[test]
fn weak_recording_auto_level() {
    let d = dir("autolevel");
    let sr = 8000.0;
    let n = 64_000;
    let tone = sa_gen::tone(sr, n, 1000.0, 0.002 * std::f64::consts::SQRT_2, 0.0);
    let noise = sa_gen::white_noise(n, 2e-5, false, 7);
    let x: Vec<f32> = match (&tone, &noise) {
        (Samples::Real(a), Samples::Real(b)) => {
            a.iter().zip(b.iter()).map(|(a, b)| a + b).collect()
        }
        _ => unreachable!(),
    };
    let samples = Samples::from(x);
    let wav = d.join("weak.wav");
    write_wav_file(&wav, &samples, sr, WavSampleFormat::Float32).unwrap();

    // Library pipeline with the automatic level of the whole picture.
    let o = |top: f32| Opts {
        fft: 1024,
        hop: 1024,
        win: "kaiser",
        beta: 8.0,
        image: 50.0,
        top,
        alc: false,
        palette: "sa",
        max_w: 2048,
        max_h: 2048,
    };
    let stft = sa_dsp::Stft::new(
        sa_dsp::StftParams {
            avg: 1,
            fft_size: 1024,
            hop: 1024,
            window: sa_dsp::WindowKind::parse("kaiser", 8.0).unwrap(),
        },
        samples.kind(),
    )
    .unwrap();
    let spec = stft.compute_all(&samples, 1);
    let top = sa_analysis::levels::auto_top_db_values(&spec.data, 50.0).unwrap();
    assert!(top < -30.0 && top > -80.0, "auto top {top}");

    // Share of the picture drawn in the palette's bottom colour ("all dark").
    let bottom = sa_render::Palette::parse("sa").unwrap().lut()[0];
    let dark = |top: f32| {
        let map = sa_render::LevelMap {
            top_db: top,
            range_db: 50.0,
            alc: false,
        };
        let img = sa_render::render_columns(
            &spec.data,
            &spec.peaks,
            spec.bins,
            &map,
            sa_render::Palette::parse("sa").unwrap(),
        );
        let px = img.pixels.chunks(4);
        let n = px.len() as f64;
        px.filter(|p| *p == bottom).count() as f64 / n
    };
    let (auto_dark, zero_dark) = (dark(top), dark(0.0));
    assert!(zero_dark > 0.95, "--top 0 should be all dark: {zero_dark}");
    assert!(auto_dark < 0.2, "auto level still dark: {auto_dark}");

    // CLI without --top: byte-identical to the automatic level, reported as auto.
    let png = d.join("auto.png");
    let text = ok(&[
        "sonogram",
        "--hop",
        "1024",
        s(&wav),
        "-o",
        s(&png),
        "--scale",
        "dbfs",
    ]);
    assert!(text.contains("(auto)"), "{text}");
    assert!(
        std::fs::read(&png).unwrap() == expected_png(&samples, &o(top)),
        "the CLI's automatic level differs from sa_analysis::levels"
    );
    keep(&png, "weak_auto.png");
    // --top overrides.
    let png0 = d.join("top0.png");
    let text = ok(&[
        "sonogram",
        "--hop",
        "1024",
        s(&wav),
        "-o",
        s(&png0),
        "--top",
        "0",
        "--scale",
        "dbfs",
    ]);
    assert!(!text.contains("(auto)"), "{text}");
    assert!(std::fs::read(&png0).unwrap() == expected_png(&samples, &o(0.0)));
    std::fs::remove_dir_all(&d).unwrap();
}

/// The default scale is SA's (`20·log10(|X|/N + 1)`, GitHub issue #4): the PNG equals the
/// library pipeline with `render_columns_scaled` and the automatic `(top, range)` of the
/// colour control; the report names the scale.
#[test]
fn sa_scale_is_the_default() {
    let d = dir("sa_scale");
    let sr = 8000.0;
    let n = 8000 * 2;
    let samples = sa_gen::tone(sr, n, 1000.0, 0.1, 0.0);
    let wav = d.join("tone.wav");
    write_wav_file(&wav, &samples, sr, WavSampleFormat::Float32).unwrap();
    let png = d.join("sa.png");
    let text = ok(&["sonogram", "--hop", "1024", s(&wav), "-o", s(&png)]);
    assert!(text.contains("dB (SA) (auto)"), "{text}");
    let p = sa_dsp::StftParams {
        avg: 1,
        fft_size: 1024,
        hop: 1024,
        window: sa_dsp::WindowKind::parse("kaiser", 8.0).unwrap(),
    };
    let stft = sa_dsp::Stft::new(p, samples.kind()).unwrap();
    let spec = stft.compute_all(&samples, 1);
    let k = sa_dsp::level::sa_level_k(&p, samples.kind()) as f32;
    let vals: Vec<f32> = spec
        .data
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    let st = sa_analysis::levels::stats_sa(sa_analysis::levels::sa_values(vals, k)).unwrap();
    let (top, range) = sa_analysis::levels::auto_levels(&st);
    // The tone (−20 dBFS) reads ≈ 57 dB in SA's scale: Top above it.
    assert!(top > 55.0 && top < 75.0, "top {top}");
    let img = sa_render::render_columns_scaled(
        &spec.data,
        &spec.peaks,
        spec.bins,
        &sa_render::LevelMap {
            top_db: top,
            range_db: range,
            alc: false,
        },
        sa_render::Palette::Sa,
        k,
    );
    let mut v = Vec::new();
    img.write_png(&mut v).unwrap();
    assert!(
        std::fs::read(&png).unwrap() == v,
        "differs from the library pipeline"
    );
    assert!(fails(&["sonogram", s(&wav), "-o", s(&png), "--scale", "x"]).contains("scale"));
    // A negative --top on SA's scale is probably an old dBFS value: a warning, still drawn.
    let o = sa(&[
        "sonogram",
        "--hop",
        "1024",
        s(&wav),
        "-o",
        s(&png),
        "--top",
        "-20",
    ]);
    assert!(o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("--scale dbfs"));
    let o = sa(&[
        "sonogram",
        "--hop",
        "1024",
        s(&wav),
        "-o",
        s(&png),
        "--top",
        "60",
    ]);
    assert!(String::from_utf8_lossy(&o.stderr).is_empty());
    std::fs::remove_dir_all(&d).unwrap();
}
