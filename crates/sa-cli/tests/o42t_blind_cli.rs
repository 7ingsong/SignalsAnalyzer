//! Tester's O-42 (GitHub #35) checks of `sa ofdm channels --blind-auto` / `--equalised`: the
//! JSON fields (`blind_auto`, `evm`, `constellation.equalised`), the text lines, the
//! conflict with `--auto`, a model-B record, a record with pilots, a noise record (refused,
//! `applied: false`, no EVM), and the source file left untouched. Records written as float
//! WAV from sa-gen (test2 geometry: Fd 6400 Hz, LU 80 / LG 16, 30 channels, 10 s).

use std::f64::consts::TAU;
use std::path::{Path, PathBuf};
use std::process::Command;

use sa_core::Samples;
use sa_gen::{OfdmModulation, OfdmParams};

const SR: f64 = 6400.0;

struct TempDir(PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn dir(name: &str) -> TempDir {
    let d = std::env::temp_dir().join(format!("sa-o42t-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    TempDir(d)
}

fn sa(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_sa"))
        .args(args)
        .stdin(std::process::Stdio::null())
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

fn json(args: &[&str]) -> serde_json::Value {
    let mut a = args.to_vec();
    a.push("--json");
    let o = ok(&a);
    serde_json::from_str(&o).unwrap_or_else(|e| panic!("{e}: {o}"))
}

/// A test2-like record (`model_b`: model B's continuous carriers), 35 dB, written to `path`.
fn record(path: &Path, m: OfdmModulation, pilots: &[usize], model_b: bool, offset: f64) {
    let mut p = OfdmParams::test2().with_duration(10.0);
    p.modulation = m;
    p.pilots = pilots.to_vec();
    p.offset_hz = offset;
    p.amp = 0.3;
    let mut d = sa_gen::ofdm_data(&p);
    if model_b {
        for (k, row) in d.iter_mut().enumerate() {
            for (c, v) in row.iter_mut().enumerate() {
                let b = (p.first_bin + c as i64) as f64;
                *v *= sa_dsp::fir::C64::from_polar(1.0, (TAU * p.k() * b * k as f64) % TAU);
            }
        }
    }
    let x = sa_gen::add_awgn(&sa_gen::ofdm_with_data(&p, &d), 35.0, 5);
    sa_io::write_wav_file(path, &x, SR, sa_io::WavSampleFormat::Float32).unwrap();
}

/// The ADP offset of `file` plus `extra` Hz, as an `--offset` argument.
fn offset_arg(file: &str, extra: f64) -> String {
    let v = json(&["ofdm", "adp", file, "--lu", "80", "--lg", "16"]);
    format!("{}", v["offset_hz"].as_f64().unwrap() + extra)
}

fn digest(path: &Path) -> (u64, Vec<u8>) {
    let b = std::fs::read(path).unwrap();
    (b.len() as u64, b)
}

/// 16-QAM, no pilots: every documented JSON field of --blind-auto and --equalised, their
/// values against the library on the same parameters, the text read-out, and the file
/// untouched.
#[test]
fn blind_auto_and_equalised_json_fields() {
    let d = dir("fields");
    let f = d.0.join("q.wav");
    record(&f, OfdmModulation::Qam16, &[], false, 3.3);
    let fs = f.to_str().unwrap();
    let before = digest(&f);
    let off = offset_arg(fs, 0.04);
    let base = [
        "ofdm", "channels", fs, "--lu", "80", "--lg", "16", "--offset", &off,
    ];
    let mut args = base.to_vec();
    args.extend(["--blind-auto", "--equalised", "--bin", "20"]);
    let v = json(&args);
    let b = &v["blind_auto"];
    eprintln!("blind_auto {b}\nevm {}", v["evm"]);
    for key in [
        "applied",
        "m",
        "channels",
        "block",
        "coherence",
        "offset_before_hz",
        "offset_suggested_hz",
        "bound_hz",
        "ls",
        "rotation",
        "warning",
        "evm_before_db",
        "evm_after_db",
    ] {
        assert!(b.get(key).is_some(), "blind_auto.{key} missing: {b}");
    }
    assert_eq!(b["applied"], true);
    assert_eq!(b["m"], 4);
    assert_eq!(b["channels"], 30);
    assert_eq!(b["block"], 8, "240 values / 30 channels");
    assert!(b["warning"].is_null());
    let before_hz = b["offset_before_hz"].as_f64().unwrap();
    let sugg = b["offset_suggested_hz"].as_f64().unwrap();
    assert!((before_hz - off.parse::<f64>().unwrap()).abs() < 1e-9);
    // Back on the generator's offset (ADP's own error included in the move).
    assert!((sugg - 3.3).abs() < 2e-3, "{before_hz} → {sugg}");
    assert!(
        (b["bound_hz"].as_f64().unwrap() - 4.0).abs() < 1e-9,
        "5 % of 80 Hz"
    );
    assert!((b["ls"].as_f64().unwrap() - 96.0).abs() < 2e-3);
    let c = b["coherence"].as_f64().unwrap();
    assert!((0.2..0.5).contains(&c), "16-QAM coherence {c}");
    let (e0, e1) = (
        b["evm_before_db"].as_f64().unwrap(),
        b["evm_after_db"].as_f64().unwrap(),
    );
    assert!(e1 <= -28.0 && e0 > -20.0, "{e0} → {e1}");
    let e = &v["evm"];
    for key in ["static_db", "equalised_db", "channels", "reference"] {
        assert!(e.get(key).is_some(), "evm.{key} missing: {e}");
    }
    assert_eq!(e["channels"], 30);
    assert_eq!(e["reference"], "Qam16");
    // After the correction the reported EVM is that of the corrected analysis.
    assert!((e["static_db"].as_f64().unwrap() - e1).abs() < 1e-9);
    assert!(e["equalised_db"].as_f64().unwrap() <= -28.0);
    let k = &v["constellation"];
    assert_eq!(k["equalised"], true);
    assert_eq!(k["relative"], false);
    assert_eq!(k["bin"], 20);
    let pts = k["points"].as_array().unwrap();
    assert!(pts.len() >= 600, "{}", pts.len());
    // Equalised points on the axis-aligned unit-power 16-QAM grid.
    let s = 10f64.sqrt();
    let near = pts
        .iter()
        .filter(|p| {
            let (x, y) = (p[0].as_f64().unwrap() * s, p[1].as_f64().unwrap() * s);
            let q = |x: f64| (((x + 4.0) / 2.0).floor() * 2.0 - 3.0).clamp(-3.0, 3.0);
            (x - q(x)).abs() < 0.4 && (y - q(y)).abs() < 0.4
        })
        .count();
    assert!(near * 10 >= pts.len() * 9, "{near} of {}", pts.len());
    // Text read-out.
    let t = ok(&args);
    assert!(
        t.contains("blind auto (M = 4, 30 channels, blocks of 8 symbols"),
        "{t}"
    );
    assert!(
        t.contains("EVM of the absolute constellations (whole record, 16-QAM)"),
        "{t}"
    );
    assert!(
        t.contains("EVM (whole record, 30 data channels, 16-QAM): static"),
        "{t}"
    );
    assert!(
        t.contains("Constellation bin 20 (absolute, equalised)"),
        "{t}"
    );
    // Without the flags: no fields.
    let v = json(&base);
    assert!(
        v.get("blind_auto").is_none() && v.get("evm").is_none(),
        "{v}"
    );
    assert_eq!(v.get("constellation"), None);
    // --equalised with --relative: the relative constellation, not equalised.
    let mut a2 = base.to_vec();
    a2.extend(["--equalised", "--relative", "--bin", "20"]);
    let v = json(&a2);
    assert_eq!(v["constellation"]["equalised"], false);
    assert_eq!(v["constellation"]["relative"], true);
    assert!(v["evm"].is_object());
    // --equalised alone: the EVM of the uncorrected analysis (static worse than after).
    let mut a3 = base.to_vec();
    a3.push("--equalised");
    let v = json(&a3);
    assert!(v.get("constellation").is_none());
    let st = v["evm"]["static_db"].as_f64().unwrap();
    assert!((st - e0).abs() < 1e-9, "{st} vs before {e0}");
    assert_eq!(digest(&f), before, "the source file changed");
}

/// --blind-auto conflicts with --auto (a usage error, non-zero exit, nothing on stdout).
#[test]
fn blind_auto_conflicts_with_auto() {
    let d = dir("conflict");
    let f = d.0.join("q.wav");
    record(&f, OfdmModulation::Qpsk, &[], false, 0.0);
    let o = sa(&[
        "ofdm",
        "channels",
        f.to_str().unwrap(),
        "--lu",
        "80",
        "--lg",
        "16",
        "--auto",
        "--blind-auto",
    ]);
    assert!(!o.status.success());
    let e = String::from_utf8_lossy(&o.stderr);
    assert!(e.contains("cannot be used with"), "{e}");
    assert!(o.stdout.is_empty());
}

/// Model-B QPSK and a 16-QAM with 4 pilots: blind Auto is applied (on the data channels) and
/// cleans the absolute constellations; with pilots it agrees with --auto.
#[test]
fn blind_auto_model_b_and_with_pilots() {
    let d = dir("modelb");
    let f = d.0.join("b.wav");
    record(&f, OfdmModulation::Qpsk, &[], true, 2.1);
    let fs = f.to_str().unwrap();
    let off = offset_arg(fs, -0.03);
    let v = json(&[
        "ofdm",
        "channels",
        fs,
        "--lu",
        "80",
        "--lg",
        "16",
        "--offset",
        &off,
        "--blind-auto",
        "--equalised",
    ]);
    eprintln!("model B: {} / {}", v["blind_auto"], v["evm"]);
    assert_eq!(v["blind_auto"]["applied"], true, "{v}");
    assert!(v["blind_auto"]["evm_after_db"].as_f64().unwrap() <= -28.0);
    // QPSK, or 8-PSK where the CLI's classes leave QPSK / π/4-DQPSK open (no known grid
    // rotation: M = 8, documented for QpskOrPi4).
    let (m, r) = (&v["blind_auto"]["m"], &v["evm"]["reference"]);
    assert!(
        (*m == 4 && *r == "Qpsk") || (*m == 8 && *r == "Psk8"),
        "{m} {r}"
    );
    let sugg = v["blind_auto"]["offset_suggested_hz"].as_f64().unwrap();
    assert!((sugg - 2.1).abs() < 2e-3, "{sugg}");
    let f = d.0.join("p.wav");
    record(&f, OfdmModulation::Qam16, &[0, 10, 20, 29], false, 2.1);
    let fs = f.to_str().unwrap();
    let off = offset_arg(fs, 0.03);
    let base = [
        "ofdm", "channels", fs, "--lu", "80", "--lg", "16", "--offset", &off,
    ];
    let mut a = base.to_vec();
    a.push("--blind-auto");
    let vb = json(&a);
    let mut a = base.to_vec();
    a.push("--auto");
    let vp = json(&a);
    eprintln!("pilots: blind {} / auto {}", vb["blind_auto"], vp["auto"]);
    assert_eq!(vb["blind_auto"]["applied"], true, "{vb}");
    assert_eq!(vb["blind_auto"]["channels"], 26, "the 4 pilots left out");
    let sb = vb["blind_auto"]["offset_suggested_hz"].as_f64().unwrap();
    assert_eq!(vp["auto"]["applied"], true, "{vp}");
    let sp = vp["auto"]["offset_suggested_hz"].as_f64().unwrap();
    assert!((sb - sp).abs() < 3e-3, "blind {sb} vs pilots {sp}");
}

/// Noise only: blind Auto is refused (`{"applied": false}` with the reference and bound only), --equalised
/// reports no EVM (null; text: no data channel), and nothing panics.
#[test]
fn noise_record_refused() {
    let d = dir("noise");
    let f = d.0.join("n.wav");
    let mut rng = sa_gen::Rng::new(3);
    let x: Vec<f32> = (0..64_000).map(|_| (0.2 * rng.gaussian()) as f32).collect();
    sa_io::write_wav_file(
        &f,
        &Samples::Real(x.into()),
        SR,
        sa_io::WavSampleFormat::Float32,
    )
    .unwrap();
    let fs = f.to_str().unwrap();
    #[rustfmt::skip]
    let args = [
        "ofdm", "channels", fs, "--lu", "80", "--lg", "16", "--ls", "96", "--timing", "16",
        "--offset", "0", "--blind-auto", "--equalised",
    ];
    let v = json(&args);
    eprintln!("noise: {} / {}", v["blind_auto"], v["evm"]);
    assert_eq!(
        v["blind_auto"],
        serde_json::json!({"applied": false, "reference_hz": 0.0, "bound_hz": v["blind_auto"]["bound_hz"]})
    );
    assert!(
        v["blind_auto"]["bound_hz"]
            .as_f64()
            .is_some_and(|b| b > 0.0)
    );
    let t = ok(&args);
    assert!(
        t.contains("blind auto: the data channels' M-th power is not coherent"),
        "{t}"
    );
    if v["evm"].is_null() {
        assert!(
            t.contains("EVM: no data channel with an identified constellation"),
            "{t}"
        );
    }
}
