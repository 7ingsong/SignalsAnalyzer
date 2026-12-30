//! P-35 stage 1, P-46…P-48: `sa demod … --eq [--eq-taps N] [--eq-mu X]` — the PhasePlane's
//! adaptive equalizer from the CLI: QPSK through the multipath channel
//! `h = [1, 0.4·e^{jπ/3}, 0.2]` locks with it and the MER gain and the converged taps are
//! printed (text and JSON).

use std::process::Command;

fn run(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_sa"))
        .args(args)
        .output()
        .expect("failed to run sa")
}

fn ok(args: &[&str]) -> String {
    let o = run(args);
    assert!(
        o.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    String::from_utf8(o.stdout).unwrap()
}

/// QPSK 1000 Bd at 1800 Hz, 8 kHz, 25 dB, through `h`; returns the WAV path.
fn multipath_qpsk(d: &std::path::Path) -> std::path::PathBuf {
    let sr = 8000.0;
    let a = std::f64::consts::FRAC_PI_3;
    let x = sa_gen::shaped_with(
        &sa_gen::ShapedParams {
            constellation: sa_gen::Constellation::Qpsk,
            pulse: sa_gen::Pulse::rrc(0.35),
            sample_rate: sr,
            carrier: 1800.0,
            baud: 1000.0,
            len: 80_000,
            amp: 0.3,
            complex: false,
            seed: 41,
        },
        &sa_gen::ShapedExtra {
            channel: vec![
                (0.0, (1.0, 0.0)),
                (1.0, (0.4 * a.cos(), 0.4 * a.sin())),
                (2.0, (0.2, 0.0)),
            ],
            ..sa_gen::ShapedExtra::default()
        },
    );
    let f = d.join("multipath.wav");
    sa_io::write_wav_file(
        &f,
        &sa_gen::add_awgn(&x, 25.0, 42),
        sr,
        sa_io::WavSampleFormat::Float32,
    )
    .unwrap();
    f
}

fn tmp(tag: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("sa-pp46-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn eq_prints_the_gain_and_the_taps() {
    let d = tmp("text");
    let f = multipath_qpsk(&d);
    let f = f.to_str().unwrap();
    let base = ["demod", "psk", f, "--fc", "1800", "--br", "1000"];

    // Without --eq: no lock, no equalizer line.
    let t = ok(&base);
    assert!(t.contains("carrier NOT locked"), "{t}");
    assert!(!t.contains("Equalizer"), "{t}");

    // --eq: locked, the gain and 11 taps (k = −5…+5).
    let mut args = base.to_vec();
    args.push("--eq");
    let t = ok(&args);
    assert!(t.contains("carrier locked"), "{t}");
    let line = t
        .lines()
        .find(|l| l.trim_start().starts_with("Equalizer"))
        .unwrap_or_else(|| panic!("{t}"));
    assert!(line.contains("11 taps") && line.contains("LMS"), "{line}");
    let gain: f64 = line
        .split('(')
        .find_map(|p| p.strip_suffix(" dB)").and_then(|v| v.parse().ok()))
        .unwrap_or_else(|| panic!("{line}"));
    assert!(gain > 10.0, "{line}");
    let taps: Vec<&str> = t
        .lines()
        .skip_while(|l| !l.contains("taps (k:"))
        .skip(1)
        .take_while(|l| l.starts_with("    "))
        .collect();
    assert_eq!(taps.len(), 11, "{t}");
    assert!(taps[0].trim_start().starts_with("-5:"), "{t}");
    assert!(taps[10].trim_start().starts_with("+5:"), "{t}");

    // --eq-taps 21 --eq-mu 0.05.
    let mut args = base.to_vec();
    args.extend(["--eq", "--eq-taps", "21", "--eq-mu", "0.05"]);
    let t = ok(&args);
    assert!(t.contains("Equalizer 21 taps, μ 0.05"), "{t}");

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn eq_json() {
    let d = tmp("json");
    let f = multipath_qpsk(&d);
    let f = f.to_str().unwrap();
    let t = ok(&[
        "demod", "psk", f, "--fc", "1800", "--br", "1000", "--eq", "--json",
    ]);
    let v: serde_json::Value = serde_json::from_str(&t).unwrap();
    let e = &v["equalizer"];
    assert_eq!(e["taps_count"], 11);
    assert_eq!(e["mode"], "LMS");
    assert_eq!(e["resets"], 0);
    let (b, a, g) = (
        e["mer_before_db"].as_f64().unwrap(),
        e["mer_after_db"].as_f64().unwrap(),
        e["mer_gain_db"].as_f64().unwrap(),
    );
    assert!(g > 10.0 && (a - b - g).abs() < 1e-9, "{e}");
    let taps = e["taps"].as_array().unwrap();
    assert_eq!(taps.len(), 11);
    assert_eq!(taps[0]["k"], -5);
    // The main tap is the centre one; the next (the channel's first echo inverted) is about
    // 0.4 of it.
    let mag = |k: usize| taps[k]["mag"].as_f64().unwrap();
    assert!((0..11).all(|k| mag(k) <= mag(5)), "{e}");
    let r = mag(6) / mag(5);
    assert!((r - 0.4).abs() < 0.08, "{r}");
    assert!(v["stats"]["carrier_locked"].as_bool().unwrap());

    // Without --eq the field is null.
    let t = ok(&["demod", "psk", f, "--fc", "1800", "--br", "1000", "--json"]);
    let v: serde_json::Value = serde_json::from_str(&t).unwrap();
    assert!(v["equalizer"].is_null());
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn eq_errors_and_warnings() {
    let d = tmp("err");
    let f = multipath_qpsk(&d);
    let f = f.to_str().unwrap();
    let base = ["demod", "psk", f, "--fc", "1800", "--br", "1000"];
    // An even tap count, μ out of range: refused.
    for extra in [
        &["--eq", "--eq-taps", "10"][..],
        &["--eq", "--eq-taps", "65"][..],
        &["--eq", "--eq-mu", "0"][..],
        &["--eq", "--eq-mu", "2"][..],
        // --eq-taps / --eq-mu need --eq.
        &["--eq-taps", "11"][..],
        &["--eq-mu", "0.1"][..],
    ] {
        let mut args = base.to_vec();
        args.extend_from_slice(extra);
        let o = run(&args);
        assert!(!o.status.success(), "{extra:?} accepted");
    }
    // Negative values reach the range check (not clap's "unexpected argument").
    for (extra, msg) in [
        (&["--eq", "--eq-mu", "-0.01"][..], "μ must be in"),
        (&["--eq", "--eq-taps", "-3"][..], "Taps must be odd"),
    ] {
        let mut args = base.to_vec();
        args.extend_from_slice(extra);
        let o = run(&args);
        assert!(!o.status.success(), "{extra:?} accepted");
        let err = String::from_utf8_lossy(&o.stderr);
        assert!(err.contains(msg), "{extra:?}: {err}");
    }
    // n-Ary 1 / OQPSK: runs without the equalizer, with a warning.
    for extra in [&["--n-ary", "1"][..], &["--offset", "on"][..]] {
        let mut args = base.to_vec();
        args.extend_from_slice(extra);
        args.push("--eq");
        let o = run(&args);
        assert!(o.status.success(), "{extra:?}");
        let err = String::from_utf8_lossy(&o.stderr);
        assert!(err.contains("Equalizer off"), "{extra:?}: {err}");
        assert!(!String::from_utf8_lossy(&o.stdout).contains("Equalizer "));
    }
    let _ = std::fs::remove_dir_all(&d);
}
