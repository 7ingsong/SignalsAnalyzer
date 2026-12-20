//! Tester: D-2 — the FSK dem window lost `Track`, the CLI keeps it. On a Baudot-like FSK-2
//! recording whose true Br is 0.5 % above the entered one (50.25 vs 50 Bd), demodulated from
//! the recording with `--f` (the phase detector first):
//! * `--track`: JSON `timing.mode` "track", `br_tracked` the true Br (≠ the entered one), the
//!   symbols decided cleanly;
//! * without it: mode "phase", `br_tracked` null (the Br is the entered one, not estimated),
//!   the text reports the entered Br, "(not tracked)" and the "eye nearly closed" warning.

use std::path::PathBuf;
use std::process::{Command, Output};

const SR: f64 = 8000.0;
const BR_ENTERED: f64 = 50.0;
const BR_TRUE: f64 = 50.25;

fn sa(args: &[&str]) -> Output {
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

fn json(s: &str) -> serde_json::Value {
    serde_json::from_str(s).unwrap_or_else(|e| panic!("{e}: {s}"))
}

/// FSK-2 recording: carrier 1500 Hz, shift 170 Hz, 50.25 Bd, 20 s, real, 25 dB SNR.
fn write_rec(dir: &std::path::Path) -> String {
    let p = sa_gen::FskParams {
        sample_rate: SR,
        carrier: 1500.0,
        shift: 170.0,
        levels: 2,
        baud: BR_TRUE,
        len: (20.0 * SR) as usize,
        amp: 0.5,
        complex: false,
        seed: 2025,
    };
    let x = sa_gen::fsk(&p);
    let x = sa_gen::add_awgn(&x, 25.0, 7);
    let path = dir.join("baudot_off.wav");
    sa_io::write_wav_file(&path, &x, SR, sa_io::WavSampleFormat::Float32).unwrap();
    path.to_str().unwrap().to_string()
}

fn args<'a>(file: &'a str, extra: &[&'a str]) -> Vec<&'a str> {
    let mut a = vec![
        "demod",
        "fsk2",
        file,
        "--br",
        "50",
        "--f",
        "1300:1700",
        "--lo",
        "1415",
        "--hi",
        "1585",
    ];
    a.extend_from_slice(extra);
    a
}

#[test]
fn cli_track_estimates_br_window_mode_does_not() {
    let d: PathBuf = std::env::temp_dir().join(format!("sa-d2-notrack-cli-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    let rec = write_rec(&d);

    // --track: the true Br is found.
    let v = json(&ok(&args(&rec, &["--track", "--json"])));
    let t = &v["timing"];
    assert_eq!(t["mode"], "track", "{v}");
    let trk = t["br_tracked"].as_f64().expect("br_tracked");
    eprintln!("--track: br_tracked {trk} (true {BR_TRUE}, entered {BR_ENTERED})");
    assert!((trk - BR_ENTERED).abs() > 0.1, "tracked {trk} = entered");
    assert!(
        (trk - BR_TRUE).abs() < 0.0025 * BR_TRUE * 0.1,
        "tracked {trk} vs {BR_TRUE}"
    );
    let amb_track = v["ambiguous"].as_f64().unwrap();
    assert!(amb_track < 0.01, "{v}");

    // Default (the window's mode): phase only at the entered Br, not estimated.
    let v = json(&ok(&args(&rec, &["--json"])));
    let t = &v["timing"];
    assert_eq!(t["mode"], "phase", "{v}");
    assert!(t["br_tracked"].is_null(), "the entered Br is used: {v}");
    assert_eq!(t["locked"], false, "{v}");
    let c = t["eye_contrast"].as_f64().unwrap();
    assert!(c < 0.1, "contrast {c}");
    let amb_phase = v["ambiguous"].as_f64().unwrap();
    assert!(
        amb_phase > 5.0 * amb_track.max(1e-3),
        "{amb_phase} vs {amb_track}"
    );
    let txt = ok(&args(&rec, &[]));
    assert!(txt.contains("at 50 Bd"), "{txt}");
    assert!(txt.contains("(not tracked)"), "{txt}");
    assert!(txt.contains("eye nearly closed"), "{txt}");
    assert!(!txt.contains("tracked Br"), "{txt}");
    let _ = std::fs::remove_dir_all(&d);
}
