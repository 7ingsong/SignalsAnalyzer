//! P-11 through the CLI: `sa demod psk` on an I/Q record with Br above Fd/2 (up to 0.8·Fd)
//! locks and reports Br and the carrier in the record's units; a real record with Br above
//! Fd/2 is refused with the reason. The user's off-air record (not in the repository) is
//! checked by an ignored test when `SA_TEST_KARAPUZ_IQ48` names it (a stereo WAV at 48 kHz,
//! loaded as I/Q, holding a QPSK at about 24000.256 Bd near +528 Hz):
//! `SA_TEST_KARAPUZ_IQ48=… cargo test -j 4 -p sa-cli --test p11t_cli -- --ignored`

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn sa(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_sa"))
        .args(args)
        .output()
        .expect("failed to run sa")
}

fn gen_psk(path: &Path, complex: bool, baud: &str, order: &str, alpha: &str) {
    let mut args = vec![
        "gen", "--sr", "48000", "--baud", baud, "--freq", "700", "--pulse", "rrc", "--alpha",
        alpha, "--snr", "25", "--order", order, "--dur", "0.5", "--seed", "11",
    ];
    if complex {
        args.push("--complex");
    }
    let p = path.to_str().unwrap();
    args.extend(["--output", p, "psk"]);
    let o = sa(&args);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
}

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-p11t-cli-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn stats(o: &Output) -> serde_json::Value {
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let j: serde_json::Value = serde_json::from_slice(&o.stdout).expect("JSON");
    j["stats"].clone()
}

#[test]
fn iq_br_above_half_fd_demodulates() {
    let d = dir("iq");
    // 38 000 Bd with α 0.25: (1 + α)·Br = 47 500 Hz, inside the 48 kHz I/Q band.
    for (baud, order, n, alpha) in [
        ("30000", "4", "4", "0.35"),
        ("24000.256", "2", "2", "0.35"),
        ("38000", "4", "4", "0.25"),
    ] {
        let f = d.join(format!("iq_{baud}.wav"));
        gen_psk(&f, true, baud, order, alpha);
        let s = stats(&sa(&[
            "demod",
            "psk",
            "--fc",
            "700",
            "--br",
            baud,
            "--n-ary",
            n,
            "--rrc",
            alpha,
            "--json",
            f.to_str().unwrap(),
        ]));
        let br: f64 = baud.parse().unwrap();
        assert_eq!(s["carrier_locked"], true, "{baud}: {s}");
        assert_eq!(s["clock_locked"], true, "{baud}: {s}");
        assert!(s["mer_db"].as_f64().unwrap() > 20.0, "{baud}: {s}");
        assert!(
            (s["final_br"].as_f64().unwrap() / br - 1.0).abs() < 1e-4,
            "{baud}: {s}"
        );
        assert!(
            (s["final_carrier_hz"].as_f64().unwrap() - 700.0).abs() < 5.0,
            "{baud}: {s}"
        );
        // About Br · 0.5 s symbols (in the record's time).
        let sym = s["symbols"].as_f64().unwrap();
        assert!((sym / (0.5 * br) - 1.0).abs() < 0.01, "{baud}: {s}");
    }
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn limits_are_refused_with_the_reason() {
    let d = dir("limits");
    let iq = d.join("iq.wav");
    gen_psk(&iq, true, "30000", "4", "0.35");
    let o = sa(&[
        "demod",
        "psk",
        "--fc",
        "700",
        "--br",
        "40000",
        iq.to_str().unwrap(),
    ]);
    assert!(!o.status.success());
    let e = String::from_utf8_lossy(&o.stderr);
    assert!(e.contains("38400") && e.contains("I/Q"), "{e}");
    let real = d.join("real.wav");
    gen_psk(&real, false, "12000", "4", "0.35");
    let o = sa(&[
        "demod",
        "psk",
        "--fc",
        "12000",
        "--br",
        "24001",
        real.to_str().unwrap(),
    ]);
    assert!(!o.status.success());
    let e = String::from_utf8_lossy(&o.stderr);
    assert!(
        e.contains("above half the sample rate") && e.contains("real record"),
        "{e}"
    );
    // The RRC op: accepted up to 0.8·Fd on I/Q, with a warning when (1 + α)·Br > Fd.
    let out = d.join("rrc.wav");
    let rrc = |br: &str, alpha: &str| {
        let (b, a) = (format!("br={br}"), format!("alpha={alpha}"));
        sa(&[
            "op",
            "--output",
            out.to_str().unwrap(),
            "rrc",
            iq.to_str().unwrap(),
            &b,
            &a,
        ])
    };
    let o = rrc("38400", "0.5");
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let e = String::from_utf8_lossy(&o.stderr);
    assert!(e.contains("warning") && e.contains("folds"), "{e}");
    let o = rrc("30000", "0.35");
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    assert!(!String::from_utf8_lossy(&o.stderr).contains("folds"));
    let _ = std::fs::remove_dir_all(&d);
}

/// The user's record: QPSK at ≈ 24000.256 Bd with the equalizer locks over 10 s (MER about
/// 12 dB, the same as after I/Q → Real at 96 kHz).
#[test]
#[ignore = "needs SA_TEST_KARAPUZ_IQ48"]
fn real_iq48_record_locks() {
    let Ok(path) = std::env::var("SA_TEST_KARAPUZ_IQ48") else {
        eprintln!("SA_TEST_KARAPUZ_IQ48 not set - skipped");
        return;
    };
    let s = stats(&sa(&[
        "demod",
        "psk",
        "--iq",
        "--fc",
        "527.7",
        "--br",
        "24000.256",
        "--n-ary",
        "4",
        "--eq",
        "--t",
        "100:110",
        "--json",
        &path,
    ]));
    println!("{s}");
    assert_eq!(s["carrier_locked"], true, "{s}");
    assert_eq!(s["clock_locked"], true, "{s}");
    assert!(s["mer_db"].as_f64().unwrap() > 10.0, "{s}");
}
