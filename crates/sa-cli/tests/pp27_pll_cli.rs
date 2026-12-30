//! GitHub #27 from the CLI: `sa demod … --pll hard` and `--carrier-range HZ`.

use std::process::Command;

fn run(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_sa"))
        .args(args)
        .output()
        .expect("failed to run sa")
}

fn json(args: &[&str]) -> serde_json::Value {
    let o = run(args);
    assert!(
        o.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    serde_json::from_slice(&o.stdout).unwrap()
}

/// QPSK 1000 Bd at 1880 Hz (80 Hz above the carrier the tests enter), 8 kHz, 25 dB.
fn qpsk(d: &std::path::Path) -> std::path::PathBuf {
    let sr = 8000.0;
    let x = sa_gen::shaped(&sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Qpsk,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: sr,
        carrier: 1880.0,
        baud: 1000.0,
        len: 48_000,
        amp: 0.3,
        complex: false,
        seed: 27,
    });
    let f = d.join("qpsk.wav");
    sa_io::write_wav_file(
        &f,
        &sa_gen::add_awgn(&x, 25.0, 28),
        sr,
        sa_io::WavSampleFormat::Float32,
    )
    .unwrap();
    f
}

fn tmp(tag: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("sa-pp27-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn pll_hard_and_the_carrier_range() {
    let d = tmp("cli");
    let f = qpsk(&d);
    let f = f.to_str().unwrap();
    let base = ["demod", "psk", f, "--fc", "1800", "--br", "1000", "--json"];

    // --pll hard: the AFC measures the 80 Hz and Hard locks on it.
    let mut a = base.to_vec();
    a.extend(["--pll", "hard"]);
    let v = json(&a);
    let st = &v["stats"];
    assert!(st["carrier_locked"].as_bool().unwrap(), "{st}");
    let afc = st["afc_offset_hz"].as_f64().unwrap();
    assert!((afc - 80.0).abs() < 1.0, "{afc}");
    let o = run(&[
        "demod", "psk", f, "--fc", "1800", "--br", "1000", "--pll", "hard",
    ]);
    let t = String::from_utf8_lossy(&o.stdout);
    assert!(t.contains("Hard"), "{t}");

    // --carrier-range 30: the 80 Hz is not taken and the carrier stays within ±30 Hz.
    let mut a = base.to_vec();
    a.extend(["--pll", "fast", "--carrier-range", "30"]);
    let v = json(&a);
    let st = &v["stats"];
    assert!(st["afc_offset_hz"].is_null(), "{st}");
    let fin = st["final_carrier_hz"].as_f64().unwrap();
    assert!((fin - 1800.0).abs() <= 30.0 + 1e-6, "{fin}");
    assert!(!st["carrier_locked"].as_bool().unwrap(), "{st}");

    // Bad values: the PLL list names hard; a negative range is refused.
    let o = run(&[
        "demod", "psk", f, "--fc", "1800", "--br", "1000", "--pll", "x",
    ]);
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("hard"));
    let o = run(&[
        "demod",
        "psk",
        f,
        "--fc",
        "1800",
        "--br",
        "1000",
        "--carrier-range=-5",
    ]);
    assert!(!o.status.success());
    let _ = std::fs::remove_dir_all(&d);
}
