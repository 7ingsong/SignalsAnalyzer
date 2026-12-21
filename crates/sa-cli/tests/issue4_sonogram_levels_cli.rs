//! QA of GitHub issue #4 in the CLI: `sa sonogram` on SA's level scale by default (PNG
//! byte-equal to an independent library pipeline whose automatic Top / range are computed
//! from an exact sort with the spec's rule), `--scale dbfs`, fixed `--top` / `--image`, the
//! negative-Top warning, unknown scales, digital silence, `--hres` (SA's unsharp mask on the
//! displayed columns), and `sa preview` levels in SA dB.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use sa_core::Samples;
use sa_dsp::level::{dbfs_from_sa_level, sa_level, sa_level_k};
use sa_io::{ChannelSelection, WavFile, WavSampleFormat, write_wav_file};

fn sa(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_sa"))
        .args(args)
        .output()
        .expect("failed to run sa")
}

fn ok(args: &[&str]) -> (String, String) {
    let o = sa(args);
    assert!(
        o.status.success(),
        "sa {args:?} failed: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    (
        String::from_utf8_lossy(&o.stdout).into_owned(),
        String::from_utf8_lossy(&o.stderr).into_owned(),
    )
}

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-issue4-cli-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn spec_rule(median: f32, p995: f32) -> (f32, f32) {
    let top = (p995 + 5.0).max(median + 35.0).min(median + 114.0);
    (top, (top - median + 6.0).clamp(30.0, 120.0))
}

fn exact_stats(mut v: Vec<f32>) -> (f32, f32) {
    v.sort_by(f32::total_cmp);
    let n = v.len();
    let at = |q: f64| v[((q * (n - 1) as f64).round() as usize).min(n - 1)];
    (at(0.5), at(0.995))
}

/// "Top X dB (SA) (auto), Image Y dB" → (X, Y, unit).
fn parse_top(text: &str) -> (f32, f32, String) {
    let line = text
        .lines()
        .find(|l| l.trim_start().starts_with("Top "))
        .unwrap_or_else(|| panic!("no Top line in {text}"));
    let w: Vec<&str> = line.split_whitespace().collect();
    let top: f32 = w[1].parse().unwrap();
    let unit = w[2].trim_end_matches(',').to_string();
    let i = w.iter().position(|x| *x == "Image").unwrap();
    let image: f32 = w[i + 1].parse().unwrap();
    (top, image, unit)
}

fn load(path: &Path) -> Samples {
    WavFile::open(path)
        .unwrap()
        .read(ChannelSelection::LEFT)
        .unwrap()
}

/// The plain picture (no pooling: small inputs) in dBFS, with peaks.
fn plain(samples: &Samples, p: sa_dsp::StftParams) -> (Vec<f32>, Vec<f32>, usize) {
    let stft = sa_dsp::Stft::new(p, samples.kind()).unwrap();
    let spec = stft.compute_all(samples, 1);
    (spec.data, spec.peaks, spec.bins)
}

fn png_of(data: &[f32], peaks: &[f32], bins: usize, top: f32, range: f32, k: f32) -> Vec<u8> {
    let map = sa_render::LevelMap {
        top_db: top,
        range_db: range,
        alc: false,
    };
    let img = sa_render::render_columns_scaled(data, peaks, bins, &map, sa_render::Palette::Sa, k);
    let mut v = Vec::new();
    img.write_png(&mut v).unwrap();
    v
}

fn kaiser8(fft: usize) -> sa_dsp::StftParams {
    sa_dsp::StftParams {
        avg: 1,
        fft_size: fft,
        hop: fft,
        window: sa_dsp::WindowKind::Kaiser { beta: 8.0 },
    }
}

/// Default `sa sonogram`: SA scale, automatic Top and range by the spec rule (exact sort of
/// every value), PNG byte-equal to the library rendering; real and I/Q.
#[test]
fn default_is_sa_scale_with_spec_auto_levels() {
    let d = dir("default");
    let sr = 8000.0;
    let n = 8000 * 3;
    let real = sa_gen::add_awgn(&sa_gen::tone(sr, n, 1000.0, 0.3, 0.0), 30.0, 1);
    let iq = sa_gen::add_awgn(&sa_gen::complex_tone(sr, n, -1500.0, 0.2), 30.0, 2);
    for (name, x) in [("real", real), ("iq", iq)] {
        let wav = d.join(format!("{name}.wav"));
        write_wav_file(&wav, &x, sr, WavSampleFormat::Float32).unwrap();
        let png = d.join(format!("{name}.png"));
        let mut args = vec!["sonogram", "--hop", "1024", s(&wav), "-o", s(&png)];
        if name == "iq" {
            args.push("--iq");
        }
        let (out, _) = ok(&args);
        let (top, image, unit) = parse_top(&out);
        assert_eq!(unit, "dB", "{out}");
        assert!(out.contains("dB (SA) (auto)"), "{out}");

        let x = if name == "iq" {
            let o = WavFile::open(&wav).unwrap();
            o.read(ChannelSelection::IQ).unwrap()
        } else {
            load(&wav)
        };
        let p = kaiser8(1024);
        let k = sa_level_k(&p, x.kind()) as f32;
        let (data, peaks, bins) = plain(&x, p);
        let sav: Vec<f32> = data.iter().map(|&v| sa_level(v, k)).collect();
        let (med, p995) = exact_stats(sav);
        assert!(med > 3.0, "test signal must not be an empty band");
        let (wt, wr) = spec_rule(med, p995);
        println!(
            "{name}: CLI Top {top} Image {image}; spec Top {wt:.2} range {wr:.2} (median {med:.2}, p99.5 {p995:.2})"
        );
        assert!(
            (top - wt).abs() < 0.051 && (image - wr).abs() < 0.051,
            "{out}"
        );
        assert_eq!(
            std::fs::read(&png).unwrap(),
            png_of(&data, &peaks, bins, wt, wr, k),
            "{name}: PNG differs from the SA-scale library rendering"
        );
    }
}

/// `--scale dbfs` keeps the dBFS rule (Image 50 dB); `--top/--image` fix the levels on the
/// chosen scale; a negative Top on SA's scale warns; an unknown scale fails without panicking.
#[test]
fn scale_options_top_image_and_errors() {
    let d = dir("opts");
    let sr = 8000.0;
    let x = sa_gen::add_awgn(&sa_gen::tone(sr, 16000, 1000.0, 0.3, 0.0), 30.0, 3);
    let wav = d.join("x.wav");
    write_wav_file(&wav, &x, sr, WavSampleFormat::Float32).unwrap();
    let x = load(&wav);
    let png = d.join("x.png");
    let (out, _) = ok(&[
        "sonogram",
        "--hop",
        "1024",
        s(&wav),
        "-o",
        s(&png),
        "--scale",
        "dbfs",
    ]);
    let (top, image, unit) = parse_top(&out);
    assert_eq!(unit, "dBFS");
    assert_eq!(image, 50.0);
    let (data, _, _) = plain(&x, kaiser8(1024));
    let want = sa_analysis::levels::auto_top_db_values(&data, 50.0).unwrap();
    assert!((top - want).abs() < 0.051, "{top} vs {want}");
    // On SA's scale the same picture's Top is higher by ≈ 20·log10(k) (k ≈ 7000).
    let (out_sa, _) = ok(&["sonogram", "--hop", "1024", s(&wav), "-o", s(&png)]);
    let (top_sa, _, _) = parse_top(&out_sa);
    assert!(top_sa > top + 60.0, "SA {top_sa} vs dBFS {top}");

    // Fixed levels on SA's scale: PNG = library rendering with those levels.
    let (out, err) = ok(&[
        "sonogram",
        "--hop",
        "1024",
        s(&wav),
        "-o",
        s(&png),
        "--top",
        "60",
        "--image",
        "40",
    ]);
    assert!(out.contains("Top 60.0 dB (SA), Image 40.0 dB"), "{out}");
    assert!(!err.contains("warning"), "{err}");
    let p = kaiser8(1024);
    let k = sa_level_k(&p, x.kind()) as f32;
    let (data, peaks, bins) = plain(&x, p);
    assert!(std::fs::read(&png).unwrap() == png_of(&data, &peaks, bins, 60.0, 40.0, k));
    // A fixed --image with automatic Top: the Image-box rule on SA values.
    let (out, _) = ok(&[
        "sonogram",
        "--hop",
        "1024",
        s(&wav),
        "-o",
        s(&png),
        "--image",
        "45",
    ]);
    let (t45, i45, _) = parse_top(&out);
    assert_eq!(i45, 45.0);
    let st =
        sa_analysis::levels::stats_sa(sa_analysis::levels::sa_values(data.clone(), k)).unwrap();
    assert!(
        (t45 - sa_analysis::levels::auto_top_db(&st, 45.0)).abs() < 0.051,
        "{out}"
    );

    // Negative Top on SA's scale: a warning (it is almost certainly a dBFS value).
    let (_, err) = ok(&[
        "sonogram",
        "--hop",
        "1024",
        s(&wav),
        "-o",
        s(&png),
        "--top",
        "-10",
    ]);
    assert!(
        err.contains("warning") && err.contains("--scale dbfs"),
        "{err}"
    );
    let (_, err) = ok(&[
        "sonogram",
        "--hop",
        "1024",
        s(&wav),
        "-o",
        s(&png),
        "--top",
        "-10",
        "--scale",
        "dbfs",
    ]);
    assert!(!err.contains("warning"), "{err}");

    // Unknown scale: a clean error.
    let o = sa(&[
        "sonogram",
        "--hop",
        "1024",
        s(&wav),
        "-o",
        s(&png),
        "--scale",
        "linear",
    ]);
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(!o.status.success() && o.status.code() != Some(101), "{err}");
    assert!(
        err.contains("unknown scale") && !err.contains("panicked"),
        "{err}"
    );
    // Case-insensitive.
    ok(&[
        "sonogram",
        "--hop",
        "1024",
        s(&wav),
        "-o",
        s(&png),
        "--scale",
        "DBFS",
    ]);
}

/// Digital silence: every pixel the bottom colour, Top 35 dB / range 41 dB (floor 0 dB);
/// with --hres too (no NaN, no panic).
#[test]
fn digital_silence() {
    let d = dir("silence");
    let wav = d.join("z.wav");
    write_wav_file(
        &wav,
        &Samples::Real(vec![0.0f32; 20000].into()),
        8000.0,
        WavSampleFormat::Pcm16,
    )
    .unwrap();
    let png = d.join("z.png");
    let (out, _) = ok(&["sonogram", "--hop", "1024", s(&wav), "-o", s(&png)]);
    let (top, image, _) = parse_top(&out);
    assert_eq!((top, image), (35.0, 41.0), "{out}");
    let x = load(&wav);
    let p = kaiser8(1024);
    let k = sa_level_k(&p, x.kind()) as f32;
    let (data, peaks, bins) = plain(&x, p);
    assert!(std::fs::read(&png).unwrap() == png_of(&data, &peaks, bins, 35.0, 41.0, k));
    let (out, _) = ok(&[
        "sonogram",
        "--hop",
        "1024",
        s(&wav),
        "-o",
        s(&png),
        "--hres",
    ]);
    assert_eq!(parse_top(&out).0, 35.0);
    assert!(std::fs::read(&png).unwrap() == png_of(&data, &peaks, bins, 35.0, 41.0, k));
}

/// `--hres`: levels from the plain picture (same Top / range), every column sharpened with
/// SA's kernel for one pixel per bin (`hres_kernel_px(B, B)` = 35 for 513 bins), PNG equal to
/// the library rendering of the reference.
#[test]
fn hres_uses_plain_levels_and_sa_kernel() {
    let d = dir("hres");
    let sr = 8000.0;
    let x = sa_gen::add_awgn(
        &sa_gen::multitone(sr, 24000, &[(1000.0, 0.3, 0.0), (1200.0, 0.03, 0.0)]),
        35.0,
        5,
    );
    let wav = d.join("h.wav");
    write_wav_file(&wav, &x, sr, WavSampleFormat::Float32).unwrap();
    let x = load(&wav);
    let png = d.join("h.png");
    let (plain_out, _) = ok(&["sonogram", "--hop", "1024", s(&wav), "-o", s(&png)]);
    let (out, _) = ok(&[
        "sonogram",
        "--hop",
        "1024",
        s(&wav),
        "-o",
        s(&png),
        "--hres",
    ]);
    let (top, image, _) = parse_top(&out);
    assert_eq!(
        parse_top(&plain_out).0,
        top,
        "HRes changed the automatic Top"
    );
    assert_eq!(parse_top(&plain_out).1, image);
    let p = kaiser8(1024);
    let k = sa_level_k(&p, x.kind()) as f32;
    let (mut data, peaks, bins) = plain(&x, p);
    // The printed Top / Image are rounded to 0.1 dB: the exact values by the spec rule.
    let sav: Vec<f32> = data.iter().map(|&v| sa_level(v, k)).collect();
    let (med, p995) = exact_stats(sav);
    let (wt, wr) = spec_rule(med, p995);
    assert!(
        (top - wt).abs() < 0.051 && (image - wr).abs() < 0.051,
        "{out}"
    );
    let len =
        sa_dsp::hres::hres_kernel_bins(sa_dsp::hres::hres_kernel_px(bins as f64, bins as f64), 1.0);
    assert_eq!(len, 35);
    let mut scratch = Vec::new();
    for col in data.chunks_mut(bins) {
        for v in col.iter_mut() {
            *v = sa_level(*v, k);
        }
        // The display rule: whole column visible, edges repeated at the spectrum ends.
        sa_dsp::hres::hres_view_column(col, len, 0..bins, &mut scratch);
        for v in col.iter_mut() {
            *v = dbfs_from_sa_level(*v, k);
        }
    }
    assert!(
        std::fs::read(&png).unwrap() == png_of(&data, &peaks, bins, wt, wr, k),
        "HRes PNG differs from the reference"
    );
}

/// `sa preview`: the strongest line in SA dB equals the closed form for a Hann-windowed tone on
/// a bin centre (fft 512: Σw/N = 0.5 → 20·log10(32768·A/4 + 1)); floor / top printed on SA's
/// scale and consistent with the automatic rule (Top ≥ floor + 35 dB).
#[test]
fn preview_prints_sa_levels() {
    let d = dir("preview");
    let sr = 8000.0;
    let amp = 0.5;
    let x = sa_gen::add_awgn(&sa_gen::tone(sr, 8000 * 20, 1000.0, amp, 0.0), 40.0, 6);
    let wav = d.join("p.wav");
    write_wav_file(&wav, &x, sr, WavSampleFormat::Float32).unwrap();
    let png = d.join("p.png");
    let (out, _) = ok(&["preview", s(&wav), "-o", s(&png)]);
    let line = out
        .lines()
        .find(|l| l.starts_with("Strongest line:"))
        .unwrap_or_else(|| panic!("{out}"));
    // "Strongest line: 1000.0 Hz, 72.3 dB (SA dB)"
    let w: Vec<&str> = line.split_whitespace().collect();
    let f: f64 = w[2].parse().unwrap();
    let db: f64 = w[4].parse().unwrap();
    let want = 20.0 * (32768.0 * amp / 4.0 + 1.0f64).log10();
    println!("{line}  (closed form {want:.2})");
    assert!((f - 1000.0).abs() < 0.1, "{line}");
    assert!((db - want).abs() < 0.1, "{line}");
    assert!(line.contains("(SA dB)"));
    let lvl = out
        .lines()
        .find(|l| l.starts_with("Level (SA dB):"))
        .unwrap_or_else(|| panic!("{out}"));
    let nums: Vec<f32> = lvl
        .split(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-'))
        .filter_map(|t| t.parse().ok())
        .collect();
    let (floor, top) = (nums[0], nums[1]);
    println!("{lvl}");
    assert!(floor > 0.0 && top >= floor + 35.0 - 0.05, "{lvl}");
    assert!(top <= db as f32 + 5.0 + 0.05, "{lvl}");
    assert!(std::fs::metadata(&png).unwrap().len() > 100);
}
