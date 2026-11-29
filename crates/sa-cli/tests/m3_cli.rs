//! M3 CLI parity: `sa measure freq|adp|spectrum` and `sa op envelope|mfsk-clock|acf|ccf|
//! correct-br|lowpass|highpass`.

use std::path::PathBuf;
use std::process::{Command, Output};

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

fn dir() -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-m3-cli-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn measure_and_m3_ops() {
    let d = dir();
    let p = |n: &str| d.join(n).to_str().unwrap().to_string();
    let (q, env, out) = (p("q.wav"), p("env.wav"), p("o.wav"));
    ok(&[
        "gen", "qpsk", "--pulse", "rrc", "--sr", "8000", "--freq", "1800", "--baud", "1200",
        "--dur", "4", "--amp", "0.3", "--snr", "20", "--format", "f32", "-o", &q,
    ]);
    let before = std::fs::read(&q).unwrap();
    let t = ok(&["measure", "adp", &q, "--f", "1000:2600"]);
    assert!(
        t.starts_with("ADP: Br = 1199.99") || t.starts_with("ADP: Br = 1200.00"),
        "{t}"
    );
    assert!(t.contains("Candidates:"), "{t}");
    let t = ok(&["measure", "adp", &q, "--f", "1000:2600", "--json"]);
    let v: serde_json::Value = serde_json::from_str(&t).unwrap();
    let br = v["best"]["br"].as_f64().unwrap();
    assert!((br - 1200.0).abs() < 0.12, "{br}");

    let t = ok(&["op", "envelope", &q, "--f", "1000:2600", "-o", &env]);
    assert!(t.contains("Envelope 1000–2600 Hz"), "{t}");
    let t = ok(&["measure", "freq", &env, "--f", "1150:1250", "--json"]);
    let v: serde_json::Value = serde_json::from_str(&t).unwrap();
    let f = v["line"]["freq"].as_f64().unwrap();
    assert!((f - 1200.0).abs() < 0.12, "{f}");
    let t = ok(&["measure", "freq", &env, "--f", "1150:1250"]);
    assert!(
        t.starts_with("Measurement of Freq: 1199.99")
            || t.starts_with("Measurement of Freq: 1200.00"),
        "{t}"
    );

    let csv = p("s.csv");
    let t = ok(&[
        "measure", "spectrum", &env, "--fft", "8192", "--avg", "max", "--peaks", "2", "--f",
        "100:3000", "--csv", &csv,
    ]);
    assert!(t.contains("Spectrum (Max-hold)"), "{t}");
    assert!(
        t.contains("  1. 1200.0") || t.contains("  1. 1199.9"),
        "{t}"
    );
    let c = std::fs::read_to_string(&csv).unwrap();
    assert!(c.starts_with("freq_hz,level_db\n"));
    assert_eq!(c.lines().count(), 1 + 4097);

    for (args, want) in [
        (
            vec!["op", "mfsk-clock", &q, "--f", "1000:2600"],
            "MFSK clock 1000–2600 Hz",
        ),
        (vec!["op", "acf", &q, "--t", "1:2"], "ACF 1–2 s"),
        (vec!["op", "ccf", &q, "--t", "1:1.1"], "CCF of 1–1.1 s"),
        (
            vec![
                "op",
                "correct-br",
                &q,
                "--param",
                "measured=1200",
                "--param",
                "nominal=1250",
            ],
            "Correct Br 1200 → 1250 Bd",
        ),
        (
            vec!["op", "lpf", &q, "--param", "fc=500", "--param", "cycles=2"],
            "LPF 500 Hz ×2",
        ),
        (vec!["op", "hpf", &q, "--param", "fc=30"], "HPF 30 Hz"),
    ] {
        let mut a: Vec<&str> = args.clone();
        a.extend(["-o", &out]);
        let t = ok(&a);
        assert!(t.contains(want), "{args:?}: {t}");
    }
    // Errors are explained.
    let o = sa(&["op", "ccf", &q, "-o", &out]);
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("V markers"));
    let o = sa(&[
        "op",
        "correct-br",
        &q,
        "--param",
        "nominal=1200",
        "-o",
        &out,
    ]);
    assert!(String::from_utf8_lossy(&o.stderr).contains("measured Br"));
    let o = sa(&["measure", "freq", &q, "--f", "5000:6000"]);
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("H band is empty"));
    assert_eq!(std::fs::read(&q).unwrap(), before, "source changed");
    std::fs::remove_dir_all(&d).unwrap();
}
