//! Tester: CLI workflow on an HF-modem-like OFDM burst (`OfdmParams::hf_modem_like`, synthetic):
//! find-ct → adp (offset and its sign, O-10/O-11) → shift by the correcting shift (SA's
//! Shift Frequency) → adp again (offset ≈ 0) → channels (O-30 count, O-34 pilots and QPSK,
//! O-36 pilot track); channels whole bins off the grid (m = 1); a short selection (no
//! scattered pilots); 16-bit PCM input; the source file never modified.

use std::path::{Path, PathBuf};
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

fn json(args: &[&str]) -> serde_json::Value {
    let o = sa(args);
    serde_json::from_str(&o).unwrap_or_else(|e| panic!("{args:?}: {e}\n{o}"))
}

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-m6t-hfmodem-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn write_burst(f: &Path, off: f64, secs: f64, seed: u64, fmt: sa_io::WavSampleFormat) {
    let mut p = sa_gen::OfdmParams::hf_modem_like(9600.0).with_duration(secs);
    p.echoes = vec![(1.5e-3, 0.35, 0.35)];
    p.offset_hz = off;
    p.seed = seed;
    p.amp = 0.2;
    let x = sa_gen::add_awgn(&sa_gen::ofdm(&p), 18.0, seed + 7);
    sa_io::write_wav_file(f, &x, 9600.0, fmt).unwrap();
}

fn f64_of(v: &serde_json::Value, k: &str) -> f64 {
    v[k].as_f64().unwrap_or_else(|| panic!("{k} in {v}"))
}

#[test]
fn hf_modem_adp_shift_channels_workflow() {
    let d = dir("wf");
    let f = d.join("burst.wav");
    write_burst(&f, -1.3, 20.0, 3, sa_io::WavSampleFormat::Float32);
    let fs = f.to_str().unwrap();
    let before = std::fs::read(&f).unwrap();

    // Find CT: LU 256 / LG 64 first.
    let o = sa(&["ofdm", "find-ct", fs]);
    assert!(o.contains("256") && o.contains("64"), "{o}");

    // ADP: the channels sit −1.3 Hz off the grid; the correcting shift is +1.3 Hz.
    let o = sa(&["ofdm", "adp", fs]);
    assert!(o.contains("LU 256 LG 64"), "{o}");
    assert!(o.contains("Sign: the channels sit -1.3"), "{o}");
    assert!(o.contains("Shift Frequency) is +1.3"), "{o}");
    assert!(!o.contains("differ by"), "{o}");
    let v = json(&["ofdm", "adp", fs, "--json"]);
    let off = f64_of(&v, "offset_hz");
    let unc = f64_of(&v, "offset_unc_hz");
    assert!((off + 1.3).abs() <= unc && (off + 1.3).abs() < 0.05, "{v}");
    assert_eq!(v["channels"], 73, "{v}");

    // Shift by the correcting shift (−offset): ADP then finds the channels on the grid.
    let g = d.join("shifted.wav");
    let gs = g.to_str().unwrap();
    let corr = format!("{:.4}", -off);
    let o = sa(&["op", "shift", fs, "--hz", &corr, "-o", gs]);
    assert!(o.contains("Shift"), "{o}");
    let v = json(&["ofdm", "adp", gs, "--json"]);
    let off2 = f64_of(&v, "offset_hz");
    let unc2 = f64_of(&v, "offset_unc_hz");
    assert!(
        off2.abs() <= unc2.max(0.01) + (off + 1.3).abs() && off2.abs() < 0.05,
        "after the correcting shift: {off2} ± {unc2}"
    );

    // Channels on the shifted record: 73 on bins 9…81, the pilots and QPSK, the pilot track
    // at ≈ 0 Hz.
    let o = sa(&["ofdm", "channels", gs]);
    assert!(o.contains("Channels: 73 (bins 9…81"), "{o}");
    assert!(o.contains("fixed on bin 81"), "{o}");
    assert!(o.contains("cycle 3 symbols"), "{o}");
    assert!(o.contains("dominant modulation QPSK"), "{o}");
    let v = json(&["ofdm", "channels", gs, "--json"]);
    assert_eq!(v["scattered"]["cycle"], 3, "{}", v["scattered"]);
    assert_eq!(v["pilots"][0]["bin"], 81);
    assert_eq!(v["dominant_modulation"], "Qpsk");
    let t = f64_of(&v["pilot_track"], "mean_hz");
    assert!(t.abs() < 0.05, "track {}", v["pilot_track"]);

    // A short selection (1.5 s, 45 symbols: fewer than 24 pilot symbols per carrier): no
    // scattered pilots, the fixed pilot and the channels still found.
    let v = json(&["ofdm", "channels", fs, "--t", "6:7.5", "--json"]);
    assert!(v["scattered"].is_null(), "{}", v["scattered"]);

    // The source is untouched.
    assert_eq!(
        std::fs::read(&f).unwrap(),
        before,
        "the source file was modified"
    );
    std::fs::remove_dir_all(&d).ok();
}

/// Channels one bin off the modem's grid (38.5 Hz = +1 Hz with m = 1) from a 16-bit PCM WAV:
/// ADP gives +1 Hz, the channels are on bins 10…82, the fixed pilot on bin 82.
#[test]
fn hf_modem_off_grid_pcm16_cli() {
    let d = dir("m1");
    let f = d.join("burst16.wav");
    write_burst(&f, 38.5, 16.0, 9, sa_io::WavSampleFormat::Pcm16);
    let fs = f.to_str().unwrap();
    let v = json(&["ofdm", "adp", fs, "--json"]);
    let off = f64_of(&v, "offset_hz");
    let unc = f64_of(&v, "offset_unc_hz");
    assert!((off - 1.0).abs() <= unc && (off - 1.0).abs() < 0.05, "{v}");
    let o = sa(&["ofdm", "channels", fs]);
    assert!(o.contains("Channels: 73 (bins 10…82"), "{o}");
    assert!(o.contains("fixed on bin 82"), "{o}");
    assert!(o.contains("cycle 3 symbols"), "{o}");
    assert!(o.contains("dominant modulation QPSK"), "{o}");
    std::fs::remove_dir_all(&d).ok();
}
