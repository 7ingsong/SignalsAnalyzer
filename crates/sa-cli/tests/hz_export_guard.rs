//! E-1 export guard: a phase-detector output (`hz_scale`, values in Hz) is refused in the
//! integer formats (`--format wav-pcm16 | raw-i16`), which would clamp it to ±1; float export
//! keeps working and round-trips the Hz values; normal documents still export to PCM16.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn sa(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_sa"))
        .args(args)
        .stdin(std::process::Stdio::null())
        .output()
        .expect("failed to run sa")
}

fn ok(args: &[&str]) {
    let o = sa(args);
    assert!(
        o.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&o.stderr)
    );
}

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-hzguard-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn p(d: &Path, n: &str) -> String {
    d.join(n).to_str().unwrap().to_string()
}

fn read_left(path: &str) -> Vec<f32> {
    let w = sa_io::WavFile::open(path).unwrap();
    w.read(sa_io::ChannelSelection::LEFT)
        .unwrap()
        .as_real()
        .unwrap()
        .to_vec()
}

#[test]
fn hz_scale_export_refuses_integer_formats() {
    let d = dir("op");
    let src = p(&d, "fsk.wav");
    ok(&[
        "gen", "fsk", "--sr", "8000", "--freq", "2000", "--baud", "100", "--levels", "2",
        "--shift", "400", "--dur", "2", "--snr", "30", "--format", "f32", "-o", &src,
    ]);
    let pd_args = |fmt: &'static str, out: &str| -> Vec<String> {
        [
            "op",
            "phase-detector",
            &src,
            "--f",
            "1500:2500",
            "br=100",
            "--format",
            fmt,
            "-o",
            out,
        ]
        .iter()
        .map(|s| s.to_string())
        .collect()
    };

    // Integer formats: refused with a clear message, no file (nor sidecar) left behind.
    for (fmt, name) in [("wav-pcm16", "pd16.wav"), ("raw-i16", "pd16.raw")] {
        let out = p(&d, name);
        let args = pd_args(fmt, &out);
        let o = sa(&args.iter().map(String::as_str).collect::<Vec<_>>());
        let err = String::from_utf8_lossy(&o.stderr);
        assert!(!o.status.success(), "{fmt}: must fail");
        assert!(
            err.contains("frequency in Hz") && err.contains("32-bit float"),
            "{fmt}: {err}"
        );
        assert!(!Path::new(&out).exists(), "{fmt}: file written");
        assert!(
            !sa_io::sidecar_path(Path::new(&out)).exists(),
            "{fmt}: sidecar written"
        );
    }

    // Float32 WAV works and keeps the Hz values (not clamped to ±1).
    let pd = p(&d, "pd.wav");
    let args = pd_args("wav-f32", &pd);
    ok(&args.iter().map(String::as_str).collect::<Vec<_>>());
    let v = read_left(&pd);
    let peak = v.iter().fold(0f32, |m, x| m.max(x.abs()));
    assert!(peak > 100.0, "PD output should be in Hz, peak {peak}");
    // Float32 RAW works as well and holds the same values.
    let raw = p(&d, "pd.raw");
    let args = pd_args("raw-f32", &raw);
    ok(&args.iter().map(String::as_str).collect::<Vec<_>>());
    let bytes = std::fs::read(&raw).unwrap();
    let r: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    assert_eq!(r, v);

    // hz_scale travels through Copy: its integer export is refused too, float works and
    // round-trips the values of the PD file.
    let o = sa(&[
        "op",
        "copy",
        &pd,
        "--t",
        "0.5:1.5",
        "--format",
        "wav-pcm16",
        "-o",
        &p(&d, "cp16.wav"),
    ]);
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(!o.status.success());
    assert!(err.contains("32-bit float"), "{err}");
    let cp = p(&d, "cp.wav");
    ok(&[
        "op", "copy", &pd, "--t", "0.5:1.5", "--format", "wav-f32", "-o", &cp,
    ]);
    let c = read_left(&cp);
    assert!(!c.is_empty() && c.len() < v.len());
    assert!(
        v.windows(c.len()).any(|w| w == c),
        "Copy changed the Hz values"
    );

    // A normal document still exports to PCM16.
    let n16 = p(&d, "n16.wav");
    ok(&[
        "op",
        "copy",
        &src,
        "--t",
        "0.5:1.5",
        "--format",
        "wav-pcm16",
        "-o",
        &n16,
    ]);
    let w = sa_io::WavFile::open(&n16).unwrap();
    assert_eq!(w.format().short_description(), "PCM 16-bit");
    let _ = std::fs::remove_dir_all(&d);
}
