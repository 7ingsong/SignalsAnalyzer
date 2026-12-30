//! M6 CLI: an HF-modem-like OFDM burst (fixed + scattered pilots, preamble, multipath,
//! offset) through `sa ofdm adp` / `sa ofdm channels` without --lu/--lg: O-10 verdict, O-11
//! offset sign, O-30 channel count, O-34 pilots and modulation, O-36 pilot track.

use std::process::Command;

fn sa(args: &[&str]) -> String {
    let o = Command::new(env!("CARGO_BIN_EXE_sa"))
        .args(args)
        .stdin(std::process::Stdio::null())
        .output()
        .expect("failed to run sa");
    assert!(
        o.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    String::from_utf8(o.stdout).unwrap()
}

#[test]
fn hf_modem_like_burst_cli() {
    let dir = std::env::temp_dir().join(format!("sa-m6-hfmodem-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut p = sa_gen::OfdmParams::hf_modem_like(9600.0).with_duration(20.0);
    p.echoes = vec![(1.2e-3, 0.3, 0.2), (4.5e-3, -0.12, 0.12)];
    p.offset_hz = 1.2;
    p.amp = 0.2;
    let x = sa_gen::add_awgn(&sa_gen::ofdm(&p), 15.0, 5);
    let f = dir.join("burst.wav");
    sa_io::write_wav_file(&f, &x, 9600.0, sa_io::WavSampleFormat::Float32).unwrap();
    let fs = f.to_str().unwrap();

    let o = sa(&["ofdm", "adp", fs]);
    assert!(o.contains("LU 256 LG 64"), "{o}");
    assert!(
        !o.contains("warning: No OFDM") && !o.contains("Weak OFDM"),
        "{o}"
    );
    assert!(!o.contains("recheck: LU"), "{o}");
    assert!(o.contains("Channels 73 (bins 9…81"), "{o}");
    // The sign: the channels sit +1.2 Hz above the grid, the correcting shift is −1.2 Hz.
    let v: serde_json::Value = serde_json::from_str(&sa(&["ofdm", "adp", fs, "--json"])).unwrap();
    let off = v["offset_hz"].as_f64().unwrap();
    assert!((off - 1.2).abs() < 0.05, "{v}");
    // (Parsed: the preamble block left out of ADP moves the value by ≈ 0.01 Hz.)
    let after = |pat: &str| -> f64 {
        o.split(pat)
            .nth(1)
            .and_then(|r| r.split(" Hz").next())
            .and_then(|v| v.parse().ok())
            .unwrap_or_else(|| panic!("{pat}: {o}"))
    };
    assert!((after("Sign: the channels sit ") - 1.2).abs() < 0.05, "{o}");
    assert!((after("Shift Frequency) is ") + 1.2).abs() < 0.05, "{o}");

    let o = sa(&["ofdm", "channels", fs]);
    assert!(o.contains("Channels: 73 (bins 9…81"), "{o}");
    assert!(o.contains("pilots: fixed on bin 81; scattered on"), "{o}");
    assert!(o.contains("cycle 3 symbols"), "{o}");
    assert!(o.contains("Scattered pilots: cycle 3"), "{o}");
    // QPSK; "(coherent, against the pilots)" only when the tracked values decided.
    assert!(o.contains("dominant modulation QPSK"), "{o}");
    let pil: f64 = o
        .split("Offset by the pilots: ")
        .nth(1)
        .and_then(|r| r.split(" Hz").next())
        .and_then(|x| x.parse().ok())
        .unwrap_or_else(|| panic!("{o}"));
    assert!((pil - 1.2).abs() < 0.05, "{o}");
    let v: serde_json::Value =
        serde_json::from_str(&sa(&["ofdm", "channels", fs, "--json"])).unwrap();
    assert_eq!(v["scattered"]["cycle"], 3, "{}", v["scattered"]);
    assert_eq!(v["pilots"][0]["bin"], 81);
    assert_eq!(v["dominant_modulation"], "Qpsk");
    assert!((v["pilot_track"]["mean_hz"].as_f64().unwrap() - 1.2).abs() < 0.05);
    std::fs::remove_dir_all(&dir).ok();
}
