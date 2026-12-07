//! U-1 `sa op dc FILE -o OUT` (Remove DC offset) from the command line, on synthetic records
//! (sa-gen tones with a known offset written by the test):
//!
//! * real: the offset is reported in the op record (`dc`), the output has no DC left, the tone
//!   is unchanged, the source file is not modified;
//! * I/Q (`--iq`): I and Q offsets removed separately, reported as `[I, Q]`;
//! * a record with mean exactly 0 comes back bit-identical; the aliases `remove_dc` /
//!   `remove-dc` work.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use sa_core::{Complex32, Samples};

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
        "{args:?}: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    String::from_utf8(o.stdout).unwrap()
}

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-u1-cli-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn p(d: &Path, n: &str) -> String {
    d.join(n).to_str().unwrap().to_string()
}

fn write(path: &str, x: &Samples, sr: f64) {
    sa_io::write_wav_file_meta(path, x, sr, sa_io::WavSampleFormat::Float32, None).unwrap();
}

fn read(path: &str, sel: sa_io::ChannelSelection) -> Samples {
    sa_io::WavFile::open(path)
        .unwrap()
        .read_signal(sel)
        .unwrap()
        .samples
}

/// The `Op: {...}` line of `sa op`.
fn op_record(out: &str) -> serde_json::Value {
    let line = out
        .lines()
        .find_map(|l| l.strip_prefix("Op: "))
        .unwrap_or_else(|| panic!("no Op line: {out}"));
    serde_json::from_str(line).unwrap()
}

fn mean(v: impl Iterator<Item = f32>) -> f64 {
    let (mut s, mut n) = (0.0f64, 0usize);
    for x in v {
        s += f64::from(x);
        n += 1;
    }
    s / n as f64
}

#[test]
fn real_record_offset_removed() {
    let d = dir("real");
    let (src, out) = (p(&d, "dc.wav"), p(&d, "out.wav"));
    let sr = 8000.0;
    let tone = sa_gen::tone(sr, 40_000, 1250.0, 0.4, 0.2);
    let off = -0.0123_f32;
    let x: Samples = tone
        .as_real()
        .unwrap()
        .iter()
        .map(|v| v + off)
        .collect::<Vec<f32>>()
        .into();
    write(&src, &x, sr);
    let before = std::fs::read(&src).unwrap();
    let text = ok(&["op", "dc", &src, "-o", &out]);
    assert!(text.contains("Remove DC offset"), "{text}");
    assert_eq!(std::fs::read(&src).unwrap(), before, "source modified");
    let rec = op_record(&text);
    assert_eq!(rec["name"], "remove_dc");
    let dc = rec["params"]["dc"].as_array().unwrap();
    assert_eq!(dc.len(), 1);
    let dc = dc[0].as_f64().unwrap();
    assert!((dc - f64::from(off)).abs() < 1e-6, "{dc}");
    let y = read(&out, sa_io::ChannelSelection::LEFT);
    let y = y.as_real().unwrap();
    assert_eq!(y.len(), 40_000);
    assert!(mean(y.iter().copied()).abs() < 1e-7);
    let err = y
        .iter()
        .zip(tone.as_real().unwrap())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(err < 1e-6, "tone changed by {err}");
    // Aliases.
    ok(&["op", "remove_dc", &src, "-o", &p(&d, "a.wav")]);
    ok(&["op", "remove-dc", &src, "-o", &p(&d, "b.wav")]);
    assert_eq!(
        std::fs::read(p(&d, "a.wav")).unwrap(),
        std::fs::read(&out).unwrap()
    );
}

#[test]
fn iq_record_offsets_removed_separately() {
    let d = dir("iq");
    let (src, out) = (p(&d, "iq.wav"), p(&d, "out.wav"));
    let sr = 48_000.0;
    let tone = sa_gen::complex_tone(sr, 48_000, -3000.0, 0.5);
    let (oi, oq) = (-0.01_f32, 0.02_f32);
    let x: Samples = tone
        .as_complex()
        .unwrap()
        .iter()
        .map(|c| Complex32::new(c.re + oi, c.im + oq))
        .collect::<Vec<_>>()
        .into();
    write(&src, &x, sr);
    let text = ok(&["op", "dc", &src, "--iq", "-o", &out]);
    let dc = op_record(&text)["params"]["dc"].clone();
    let dc: Vec<f64> = serde_json::from_value(dc).unwrap();
    assert_eq!(dc.len(), 2, "{dc:?}");
    assert!((dc[0] - f64::from(oi)).abs() < 1e-6, "{dc:?}");
    assert!((dc[1] - f64::from(oq)).abs() < 1e-6, "{dc:?}");
    let y = read(&out, sa_io::ChannelSelection::IQ);
    let y = y.as_complex().unwrap();
    assert!(mean(y.iter().map(|c| c.re)).abs() < 1e-7);
    assert!(mean(y.iter().map(|c| c.im)).abs() < 1e-7);
    let err = y
        .iter()
        .zip(tone.as_complex().unwrap())
        .map(|(a, b)| (a - b).norm())
        .fold(0.0f32, f32::max);
    assert!(err < 1e-6, "tone changed by {err}");
}

#[test]
fn zero_mean_record_is_bit_identical() {
    let d = dir("zero");
    let (src, out) = (p(&d, "z.wav"), p(&d, "out.wav"));
    let v: Vec<f32> = (0..8000)
        .map(|k| if k % 2 == 0 { 0.3 } else { -0.3 })
        .collect();
    let x: Samples = v.clone().into();
    write(&src, &x, 8000.0);
    let text = ok(&["op", "dc", &src, "-o", &out]);
    assert_eq!(op_record(&text)["params"]["dc"], serde_json::json!([0.0]));
    let y = read(&out, sa_io::ChannelSelection::LEFT);
    assert_eq!(y.as_real().unwrap(), &v[..]);
}
