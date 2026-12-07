//! Tester: E-1 export guard on chains of operations (§13 workflow: PD → LPF / Copy /
//! Resample / Filter → export). `hz_scale` follows the value-preserving operations, so their
//! integer exports are refused; HPF and a band filter away from 0 Hz clear it, so PCM16 works
//! again. A refused export leaves a pre-existing destination (and its sidecar) untouched.
//! The flag also survives a float RAW + sidecar round trip.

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

/// The command must be refused with the Hz message and leave `out` absent.
fn refused(args: &[&str], out: &str) {
    let o = sa(args);
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(!o.status.success(), "{args:?}: must fail");
    assert!(
        err.contains("frequency in Hz") && err.contains("32-bit float"),
        "{args:?}: {err}"
    );
    assert!(!Path::new(out).exists(), "{args:?}: file written");
    assert!(
        !sa_io::sidecar_path(Path::new(out)).exists(),
        "{args:?}: sidecar written"
    );
}

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-hzchain-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn p(d: &Path, n: &str) -> String {
    d.join(n).to_str().unwrap().to_string()
}

fn hz_flag(path: &str) -> bool {
    let w = sa_io::WavFile::open(path).unwrap();
    sa_io::meta_is_hz_scale(w.format().sa_meta.as_deref())
}

/// FSK at 2000 Hz ± 200, phase detector over 1500..2500 Hz → `pd.wav` (float32, in Hz).
fn pd_file(d: &Path) -> String {
    let src = p(d, "fsk.wav");
    ok(&[
        "gen", "fsk", "--sr", "8000", "--freq", "2000", "--baud", "100", "--levels", "2",
        "--shift", "400", "--dur", "2", "--snr", "30", "--format", "f32", "-o", &src,
    ]);
    let pd = p(d, "pd.wav");
    ok(&[
        "op",
        "phase-detector",
        &src,
        "--f",
        "1500:2500",
        "br=100",
        "--format",
        "wav-f32",
        "-o",
        &pd,
    ]);
    assert!(hz_flag(&pd));
    pd
}

#[test]
fn hz_scale_follows_lpf_copy_resample_chain() {
    let d = dir("chain");
    let pd = pd_file(&d);

    // PD → LPF: still in Hz.
    for fmt in ["wav-pcm16", "raw-i16"] {
        let out = p(
            &d,
            &format!("lp16.{}", if fmt == "raw-i16" { "raw" } else { "wav" }),
        );
        refused(
            &[
                "op", "lowpass", &pd, "--param", "fc=300", "--format", fmt, "-o", &out,
            ],
            &out,
        );
    }
    let lp = p(&d, "lp.wav");
    ok(&[
        "op", "lowpass", &pd, "--param", "fc=300", "--format", "wav-f32", "-o", &lp,
    ]);
    assert!(hz_flag(&lp));

    // → Copy → Resample: still in Hz at every step.
    let cp = p(&d, "cp.wav");
    ok(&[
        "op", "copy", &lp, "--t", "0.2:1.8", "--format", "wav-f32", "-o", &cp,
    ]);
    assert!(hz_flag(&cp));
    let rs16 = p(&d, "rs16.wav");
    refused(
        &[
            "op",
            "resample",
            &cp,
            "--sr",
            "4000",
            "--format",
            "wav-pcm16",
            "-o",
            &rs16,
        ],
        &rs16,
    );
    let rs = p(&d, "rs.wav");
    ok(&[
        "op", "resample", &cp, "--sr", "4000", "--format", "wav-f32", "-o", &rs,
    ]);
    assert!(hz_flag(&rs));
    let w = sa_io::WavFile::open(&rs).unwrap();
    let v = w.read(sa_io::ChannelSelection::LEFT).unwrap();
    let v = v.as_real().unwrap();
    // Mid-trace values near the 2000 Hz carrier (not clamped to ±1).
    let mid = v[v.len() / 4..3 * v.len() / 4].iter().sum::<f32>() / (v.len() / 2) as f32;
    assert!(
        (mid - 2000.0).abs() < 100.0,
        "mean of the resampled PD trace {mid} Hz"
    );
    drop(w);
    let c16 = p(&d, "c16.raw");
    refused(
        &[
            "op", "copy", &rs, "--t", "0.1:0.5", "--format", "raw-i16", "-o", &c16,
        ],
        &c16,
    );
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn hpf_and_band_filter_away_from_dc_clear_hz_scale() {
    let d = dir("clear");
    let pd = pd_file(&d);

    // HPF removes the absolute level: no longer Hz, PCM16 allowed.
    let hp = p(&d, "hp16.wav");
    ok(&[
        "op",
        "highpass",
        &pd,
        "--param",
        "fc=20",
        "--format",
        "wav-pcm16",
        "-o",
        &hp,
    ]);
    assert!(!hz_flag(&hp));
    // A real band filter away from 0 Hz drops DC as well.
    let bf = p(&d, "bf16.wav");
    ok(&[
        "op",
        "filter",
        &pd,
        "--f",
        "100:300",
        "--format",
        "wav-pcm16",
        "-o",
        &bf,
    ]);
    assert!(!hz_flag(&bf));
    // A band filter from 0 Hz keeps DC: still Hz, refused.
    let bf0 = p(&d, "bf0_16.wav");
    refused(
        &[
            "op",
            "filter",
            &pd,
            "--f",
            "0:300",
            "--format",
            "wav-pcm16",
            "-o",
            &bf0,
        ],
        &bf0,
    );
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn refusal_leaves_existing_destination_untouched() {
    let d = dir("ow");
    let pd = pd_file(&d);
    for (fmt, name) in [("wav-pcm16", "old.wav"), ("raw-i16", "old.raw")] {
        let out = p(&d, name);
        let side = sa_io::sidecar_path(Path::new(&out));
        let old = format!("previous {name}").into_bytes();
        std::fs::write(&out, &old).unwrap();
        std::fs::write(&side, b"{\"old\":true}").unwrap();
        let o = sa(&[
            "op", "copy", &pd, "--t", "0.5:1.5", "--format", fmt, "-o", &out,
        ]);
        let err = String::from_utf8_lossy(&o.stderr);
        assert!(!o.status.success(), "{fmt}: must fail");
        assert!(err.contains("32-bit float"), "{fmt}: {err}");
        assert_eq!(
            std::fs::read(&out).unwrap(),
            old,
            "{fmt}: destination modified"
        );
        assert_eq!(
            std::fs::read(&side).unwrap(),
            b"{\"old\":true}",
            "{fmt}: sidecar modified"
        );
        assert!(
            !Path::new(&format!("{out}.partial")).exists(),
            "{fmt}: partial left"
        );
    }
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn hz_scale_survives_float_raw_with_sidecar() {
    let d = dir("raw");
    let pd = pd_file(&d);
    let raw = p(&d, "pd.raw");
    ok(&[
        "op", "copy", &pd, "--t", "0.5:1.5", "--format", "raw-f32", "-o", &raw,
    ]);
    assert!(sa_io::sidecar_path(Path::new(&raw)).exists());
    let out = p(&d, "again16.wav");
    refused(
        &[
            "op",
            "copy",
            &raw,
            "--t",
            "0.1:0.5",
            "--format",
            "wav-pcm16",
            "-o",
            &out,
        ],
        &out,
    );
    let _ = std::fs::remove_dir_all(&d);
}
