//! GitHub #27 tester, CLI edges: `sa demod … --pll` names (case, the `quick` alias, unknown)
//! and `--carrier-range` values (NaN, ±inf, negative, text, 0 = auto, huge), on PSK and QAM;
//! the source file is never modified.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn run<S: AsRef<std::ffi::OsStr>>(args: &[S]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_sa"))
        .args(args)
        .output()
        .expect("failed to run sa")
}

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-pp27t-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// `c` at 1000 Bd on 1860 Hz (60 Hz above the entered 1800 Hz), 8 kHz, 25 dB, float WAV.
fn write(d: &Path, c: sa_gen::Constellation, name: &str) -> PathBuf {
    let sr = 8000.0;
    let x = sa_gen::shaped(&sa_gen::ShapedParams {
        constellation: c,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: sr,
        carrier: 1860.0,
        baud: 1000.0,
        len: 40_000,
        amp: 0.3,
        complex: false,
        seed: 271,
    });
    let f = d.join(name);
    sa_io::write_wav_file(
        &f,
        &sa_gen::add_awgn(&x, 25.0, 272),
        sr,
        sa_io::WavSampleFormat::Float32,
    )
    .unwrap();
    f
}

fn ok_json<S: AsRef<std::ffi::OsStr> + std::fmt::Debug>(args: &[S]) -> serde_json::Value {
    let o = run(args);
    assert!(
        o.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    serde_json::from_slice(&o.stdout).unwrap()
}

#[test]
fn pll_names_and_carrier_range_values() {
    let d = tmp("edge");
    let f = write(&d, sa_gen::Constellation::Qpsk, "qpsk.wav");
    let before = std::fs::read(&f).unwrap();
    let fs = f.to_str().unwrap();
    let base = ["demod", "psk", fs, "--fc", "1800", "--br", "1000"];
    let with = |extra: &[&str]| -> Vec<String> {
        base.iter().chain(extra).map(|x| x.to_string()).collect()
    };

    // PLL names: case-insensitive, `quick` = Fast; the text names the speed.
    for (arg, name) in [
        ("HARD", "PLL Hard"),
        ("Hard", "PLL Hard"),
        ("quick", "PLL Fast"),
        ("Fast", "PLL Fast"),
    ] {
        let o = run(&with(&["--pll", arg]));
        let t = String::from_utf8_lossy(&o.stdout);
        assert!(o.status.success() && t.contains(name), "{arg}: {t}");
        assert!(t.contains("carrier locked"), "{arg}: {t}");
    }
    // Unknown / empty: refused, the message lists the speeds.
    for bad in ["x", "", "hardest", "4"] {
        let o = run(&with(&["--pll", bad]));
        let e = String::from_utf8_lossy(&o.stderr);
        assert!(!o.status.success(), "--pll {bad:?} accepted");
        assert!(e.contains("slow, medium, fast, hard"), "{bad:?}: {e}");
    }

    // Bad ranges: refused with a message, no panic, no output document.
    for bad in ["NaN", "nan", "inf", "-inf", "-5", "-0.001"] {
        let o = run(&with(&[&format!("--carrier-range={bad}"), "--json"]));
        let e = String::from_utf8_lossy(&o.stderr);
        assert!(!o.status.success(), "--carrier-range {bad} accepted");
        assert!(!e.contains("panicked"), "{bad}: {e}");
        assert!(e.contains("carrier range"), "{bad}: {e}");
        assert!(o.stdout.is_empty(), "{bad}: output on a refused range");
    }
    let o = run(&with(&["--carrier-range", "abc"]));
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("--carrier-range"));

    // 0 = auto: identical to no option; the AFC takes the 60 Hz and the carrier locks.
    let auto = ok_json(&with(&["--json", "--pll", "hard"]));
    let zero = ok_json(&with(&["--json", "--pll", "hard", "--carrier-range", "0"]));
    assert_eq!(auto["stats"], zero["stats"]);
    let st = &auto["stats"];
    assert!(st["carrier_locked"].as_bool().unwrap(), "{st}");
    assert!(
        (st["afc_offset_hz"].as_f64().unwrap() - 60.0).abs() < 1.0,
        "{st}"
    );
    // A range wider than 60 Hz: the same carrier (known-carrier mode); 1e9 Hz: no limit.
    for r in ["100", "1e9"] {
        let v = ok_json(&with(&["--json", "--pll", "hard", "--carrier-range", r]));
        let st = &v["stats"];
        assert!(st["carrier_locked"].as_bool().unwrap(), "{r}: {st}");
        let fin = st["final_carrier_hz"].as_f64().unwrap();
        assert!((fin - 1860.0).abs() < 3.0, "{r}: {fin}");
    }
    // 20 Hz: the 60 Hz is out of reach; the carrier stays within 1800 ± 20 Hz and the JSON
    // says it is not locked; the tracked delta agrees with the final carrier.
    let v = ok_json(&with(&["--json", "--pll", "slow", "--carrier-range", "20"]));
    let st = &v["stats"];
    let fin = st["final_carrier_hz"].as_f64().unwrap();
    assert!((fin - 1800.0).abs() <= 20.0 + 1e-6, "{fin}");
    assert!(!st["carrier_locked"].as_bool().unwrap(), "{st}");
    let delta = v["tracked"]["carrier_delta_hz"].as_f64().unwrap();
    assert!((delta - (fin - 1800.0)).abs() < 1e-9);

    assert_eq!(
        std::fs::read(&f).unwrap(),
        before,
        "the source file changed"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// QAM-16 with `--pll hard` and a carrier range: the same options work for `sa demod qam`.
#[test]
fn qam_with_hard_and_a_range() {
    let d = tmp("qam");
    let f = write(&d, sa_gen::Constellation::Qam16, "qam.wav");
    let fs = f.to_str().unwrap();
    let base = [
        "demod", "qam", fs, "--fc", "1800", "--br", "1000", "--qam", "16", "--json",
    ];
    let mut a = base.to_vec();
    a.extend(["--pll", "hard"]);
    let v = ok_json(&a);
    let st = &v["stats"];
    assert!(st["carrier_locked"].as_bool().unwrap(), "{st}");
    assert!(
        (st["final_carrier_hz"].as_f64().unwrap() - 1860.0).abs() < 3.0,
        "{st}"
    );
    let mut a = base.to_vec();
    a.extend(["--pll", "hard", "--carrier-range", "30"]);
    let v = ok_json(&a);
    let st = &v["stats"];
    let fin = st["final_carrier_hz"].as_f64().unwrap();
    assert!((fin - 1800.0).abs() <= 30.0 + 1e-6, "{fin}");
    assert!(!st["carrier_locked"].as_bool().unwrap(), "{st}");
    assert!(
        st["afc_offset_hz"].as_f64().is_none_or(|x| x.abs() <= 30.0),
        "{st}"
    );
    let _ = std::fs::remove_dir_all(&d);
}
