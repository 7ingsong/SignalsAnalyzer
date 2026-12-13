//! Tester: `sa isd-view` (P-36…P-39, GitHub #25). The `--json` values equal the GUI's
//! computation (`sa_analysis::isd_view::compute` + `IsdViewSpectrum::pick` on the same
//! samples), on real and I/Q (stereo WAV) input with H / V markers; bad arguments exit with a
//! non-zero code and an error message (no panic).

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use sa_analysis::isd_view::{self, IsdViewParams, ViewMode};
use sa_core::{Selection, Signal};

fn sa(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_sa"))
        .args(args)
        .output()
        .expect("failed to run sa")
}

fn json(args: &[&str]) -> serde_json::Value {
    let o = sa(args);
    assert!(
        o.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    serde_json::from_slice(&o.stdout).expect("JSON")
}

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-pp25t-cli-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn write(
    d: &Path,
    name: &str,
    c: sa_gen::Constellation,
    carrier: f64,
    complex: bool,
) -> (String, Signal) {
    let p = sa_gen::ShapedParams {
        constellation: c,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: 8000.0,
        carrier,
        baud: 1200.0,
        len: 48_000,
        amp: 0.3,
        complex,
        seed: 77,
    };
    let x = sa_gen::add_awgn(&sa_gen::shaped(&p), 22.0, 78);
    let path = d.join(name);
    sa_io::write_wav_file_meta(&path, &x, 8000.0, sa_io::WavSampleFormat::Float32, None).unwrap();
    (
        path.to_str().unwrap().to_string(),
        Signal::new(x, 8000.0, "t"),
    )
}

fn close(a: f64, b: f64, what: &str) {
    assert!(
        (a - b).abs() <= 1e-6 * (1.0 + b.abs()),
        "{what}: CLI {a} vs GUI {b}"
    );
}

/// `--json` equals the GUI's computation: window, range, df, centre, the line and the value
/// a click gives (AM click, X^N click, X^N strongest line), with V and H markers.
#[test]
fn json_matches_the_gui_computation() {
    let d = tmp("gui");
    let (f, sig) = write(&d, "q.wav", sa_gen::Constellation::Qpsk, 1790.0, false);
    // V markers 0.5…5.5 s, H markers 600…3000 Hz, start 1.25 s.
    let sel = Selection::default()
        .with_time(4000, 44_000)
        .with_freq(600.0, 3000.0);
    // AM, click near the clock line.
    let v = json(&[
        "isd-view", &f, "--json", "--mode", "am", "--blocks", "40", "--start", "1.25", "--t",
        "0.5:5.5", "--f", "600:3000", "--click", "1212", "--tol", "30",
    ]);
    let p = IsdViewParams {
        mode: ViewMode::Am,
        blocks: 40,
        start: 10_000,
        carrier: 0.0,
    };
    let g = isd_view::compute(&sig, &sel, &p, &sa_dsp::no_progress).unwrap();
    assert_eq!(v["mode"], "am");
    assert_eq!(v["window"][0].as_u64().unwrap() as usize, g.window.0);
    assert_eq!(v["window"][1].as_u64().unwrap() as usize, g.window.1);
    assert_eq!(v["range"][0].as_u64().unwrap() as usize, 4000);
    assert_eq!(v["range"][1].as_u64().unwrap() as usize, 44_000);
    close(v["df"].as_f64().unwrap(), g.spec.df, "df");
    close(v["centre"].as_f64().unwrap(), 0.0, "centre");
    let gui_br = g.pick(1212.0, 30.0).unwrap();
    close(v["br"].as_f64().unwrap(), gui_br, "AM BR");
    close(v["line"].as_f64().unwrap(), gui_br, "AM line");
    assert!((gui_br - 1200.0).abs() <= g.spec.df, "BR {gui_br}");

    // X^4 click from a carrier 25 Hz off.
    let v = json(&[
        "isd-view",
        &f,
        "--json",
        "--mode",
        "xn",
        "--n",
        "4",
        "--carrier",
        "1765",
        "--blocks",
        "30",
        "--t",
        "0.5:5.5",
        "--f",
        "600:3000",
        "--click",
        "7165",
        "--tol",
        "20",
    ]);
    let p = IsdViewParams {
        mode: ViewMode::Xn(4),
        blocks: 30,
        start: 0,
        carrier: 1765.0,
    };
    let g = isd_view::compute(&sig, &sel, &p, &sa_dsp::no_progress).unwrap();
    assert_eq!(v["mode"], "x^4");
    assert_eq!(
        v["window"][0].as_u64().unwrap() as usize,
        4000,
        "start clamped into V"
    );
    close(v["centre"].as_f64().unwrap(), 4.0 * 1765.0, "centre");
    let gui_c = g.pick(7165.0, 20.0).unwrap();
    close(v["carrier"].as_f64().unwrap(), gui_c, "X^4 carrier");
    close(v["line"].as_f64().unwrap(), 4.0 * gui_c, "X^4 line");
    assert!((gui_c - 1790.0).abs() <= g.spec.df / 4.0, "carrier {gui_c}");

    // X^4 without --click: the strongest line, the same value the GUI's click on it gives.
    let v = json(&[
        "isd-view",
        &f,
        "--json",
        "--n",
        "4",
        "--carrier",
        "1765",
        "--t",
        "0.5:5.5",
    ]);
    let c = v["carrier"].as_f64().unwrap();
    let g = isd_view::compute(
        &sig,
        &Selection::default().with_time(4000, 44_000),
        &p,
        &sa_dsp::no_progress,
    )
    .unwrap();
    let gui = g.pick(4.0 * c, g.spec.df).unwrap();
    close(c, gui, "strongest line");
    let _ = std::fs::remove_dir_all(&d);
}

/// I/Q input (stereo WAV with --iq), negative carrier: the CLI and the GUI agree and the
/// carrier is within df / N; AM gives Br.
#[test]
fn iq_input_negative_carrier() {
    let d = tmp("iq");
    let (f, sig) = write(&d, "iq.wav", sa_gen::Constellation::Bpsk, -1310.0, true);
    let v = json(&[
        "isd-view",
        &f,
        "--iq",
        "--json",
        "--n",
        "2",
        "--carrier",
        "-1290",
        "--click",
        "-2620",
        "--tol",
        "30",
    ]);
    let p = IsdViewParams {
        mode: ViewMode::Xn(2),
        blocks: 30,
        start: 0,
        carrier: -1290.0,
    };
    let g = isd_view::compute(&sig, &Selection::default(), &p, &sa_dsp::no_progress).unwrap();
    assert_eq!(g.spec.kind, sa_core::SignalKind::Complex);
    let gui = g.pick(-2620.0, 30.0).unwrap();
    let c = v["carrier"].as_f64().unwrap();
    close(c, gui, "I/Q carrier");
    assert!((c + 1310.0).abs() <= g.spec.df / 2.0, "carrier {c}");
    let v = json(&["isd-view", &f, "--iq", "--json", "--mode", "am"]);
    let br = v["br"].as_f64().unwrap();
    assert!((br - 1200.0).abs() <= v["df"].as_f64().unwrap(), "BR {br}");
    let _ = std::fs::remove_dir_all(&d);
}

/// AM `--click` on the DC bins gives no BR (`"br": null`, text "no line"), exit 0.
#[test]
fn am_click_at_dc_gives_no_br() {
    let d = tmp("dc");
    let (f, _) = write(&d, "b.wav", sa_gen::Constellation::Bpsk, 1800.0, false);
    let v = json(&[
        "isd-view", &f, "--json", "--mode", "am", "--click", "0", "--tol", "1",
    ]);
    assert!(v["br"].is_null() && v["line"].is_null(), "{v}");
    let o = sa(&["isd-view", &f, "--mode", "am", "--click", "0", "--tol", "1"]);
    assert!(o.status.success());
    assert!(String::from_utf8_lossy(&o.stdout).contains("no line"));
    let _ = std::fs::remove_dir_all(&d);
}

/// Bad arguments and inputs: non-zero exit, a message on stderr, no panic.
#[test]
fn bad_arguments_exit_non_zero() {
    let d = tmp("bad");
    let (f, _) = write(&d, "b.wav", sa_gen::Constellation::Bpsk, 1800.0, false);
    let missing = d.join("missing.wav");
    let missing = missing.to_str().unwrap();
    let junk = d.join("junk.wav");
    std::fs::write(&junk, b"RIFF\x10\x00\x00\x00WAVEjunkjunk").unwrap();
    let junk = junk.to_str().unwrap();
    let cases: Vec<Vec<&str>> = vec![
        vec!["isd-view", &f, "--mode", "fm"],
        vec!["isd-view", &f, "--n", "0"],
        vec!["isd-view", &f, "--n", "65"],
        vec!["isd-view", &f, "--n", "-2"],
        vec!["isd-view", &f, "--blocks", "-1"],
        vec!["isd-view", &f, "--blocks", "abc"],
        vec!["isd-view", &f, "--carrier", "x"],
        vec!["isd-view", &f, "--t", "1"],
        vec!["isd-view", &f, "--f", "a:b"],
        // A V range of 10 samples: too short for the graph.
        vec!["isd-view", &f, "--t", "1:1.00125"],
        vec!["isd-view", missing],
        vec!["isd-view", junk],
        vec!["isd-view"],
    ];
    for a in &cases {
        let o = sa(a);
        let err = String::from_utf8_lossy(&o.stderr);
        assert!(
            !o.status.success(),
            "{a:?} succeeded: {}",
            String::from_utf8_lossy(&o.stdout)
        );
        assert!(!err.contains("panicked"), "{a:?} panicked: {err}");
        assert!(!err.trim().is_empty(), "{a:?}: no message");
    }
    // The source file is not modified.
    let before = std::fs::read(&f).unwrap();
    let _ = sa(&["isd-view", &f, "--n", "4", "--carrier", "1800"]);
    assert_eq!(std::fs::read(&f).unwrap(), before);
    let _ = std::fs::remove_dir_all(&d);
}

/// Edge inputs that are not errors: Blocks 0 / 1000 are clamped to 1 / 200, --start past the
/// end gives the last window, a negative start the first, an all-zero file gives finite JSON.
#[test]
fn edge_inputs_are_clamped() {
    let d = tmp("edge");
    let (f, _) = write(&d, "b.wav", sa_gen::Constellation::Bpsk, 1800.0, false);
    let w = |v: &serde_json::Value| {
        (
            v["window"][0].as_u64().unwrap(),
            v["window"][1].as_u64().unwrap(),
        )
    };
    let v = json(&[
        "isd-view",
        &f,
        "--json",
        "--blocks",
        "0",
        "--carrier",
        "1800",
    ]);
    assert_eq!(w(&v), (0, 512));
    let v = json(&[
        "isd-view",
        &f,
        "--json",
        "--blocks",
        "1000",
        "--carrier",
        "1800",
    ]);
    assert_eq!(w(&v), (0, 48_000), "200 blocks > record: whole record");
    let v = json(&[
        "isd-view",
        &f,
        "--json",
        "--start",
        "100",
        "--carrier",
        "1800",
    ]);
    assert_eq!(w(&v), (48_000 - 15_360, 48_000));
    let v = json(&["isd-view", &f, "--json", "--start=-3", "--carrier", "1800"]);
    assert_eq!(w(&v), (0, 15_360));
    // All zeros.
    let z = d.join("zero.wav");
    sa_io::write_wav_file_meta(
        &z,
        &sa_core::Samples::Real(vec![0.0f32; 8000].into()),
        8000.0,
        sa_io::WavSampleFormat::Pcm16,
        None,
    )
    .unwrap();
    let z = z.to_str().unwrap();
    for mode in ["am", "xn"] {
        let o = sa(&["isd-view", z, "--json", "--mode", mode]);
        assert!(
            o.status.success(),
            "{mode}: {}",
            String::from_utf8_lossy(&o.stderr)
        );
        let v: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
        assert!(v["df"].as_f64().unwrap() > 0.0);
        // A flat spectrum has no line.
        let what = if mode == "am" { "br" } else { "carrier" };
        assert!(
            v["line"].is_null() && v[what].is_null(),
            "all-zero {mode}: {v}"
        );
        let o = sa(&["isd-view", z, "--mode", mode]);
        assert!(o.status.success());
        assert!(
            String::from_utf8_lossy(&o.stdout).contains("no line"),
            "{}",
            String::from_utf8_lossy(&o.stdout)
        );
    }
    let _ = std::fs::remove_dir_all(&d);
}
