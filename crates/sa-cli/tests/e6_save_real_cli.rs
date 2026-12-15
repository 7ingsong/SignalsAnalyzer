//! E-6 "Save as real": `sa op … --real` writes an I/Q signal as a standard real file that
//! demodulates to the same symbols as the I/Q, reopens as real, and warns on aliasing.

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
    let d = std::env::temp_dir().join(format!("sa-e6-cli-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Best fraction of equal symbols of `b` against `a` over shifts of ±`max` symbols, compared
/// on the middle of the streams (lock-in at the start and the tails left out).
fn best_match(a: &[u8], b: &[u8], max: usize) -> f64 {
    let n = a.len().min(b.len());
    let (from, to) = (n / 10 + max, n - n / 10 - max);
    let mut best = 0.0f64;
    for s in 0..=2 * max {
        let eq = (from..to).filter(|&i| a[i] == b[i + s - max]).count();
        best = best.max(eq as f64 / (to - from) as f64);
    }
    best
}

/// Test 6: QPSK I/Q at baseband (9600 Hz, 1200 Bd), saved real at shift 1800 / 8000 Hz, then
/// demodulated at fc = 1800 → the same (differentially decoded) symbols as the I/Q.
#[test]
fn real_file_demodulates_like_the_iq() {
    let d = dir();
    let p = |n: &str| d.join(n).to_str().unwrap().to_string();
    let (iq, real, sa_bits, sb_bits) = (p("iq.wav"), p("real.wav"), p("a.txt"), p("b.txt"));
    ok(&[
        "gen",
        "qpsk",
        "--complex",
        "--sr",
        "9600",
        "--freq",
        "0",
        "--baud",
        "1200",
        "--pulse",
        "rrc",
        "--dur",
        "4",
        "--snr",
        "30",
        "--amp",
        "0.4",
        "--seed",
        "3",
        "--format",
        "f32",
        "-o",
        &iq,
    ]);
    let t = ok(&[
        "op",
        "copy",
        &iq,
        "--iq",
        "--real",
        "--real-shift",
        "1800",
        "--real-sr",
        "8000",
        "--format",
        "wav-pcm16",
        "-o",
        &real,
    ]);
    assert!(t.contains("real samples at 8000 Hz"), "{t}");
    assert!(t.contains("\"save_real\""), "{t}");
    assert!(!t.contains("Warning"), "{t}");
    // Reopens as a real (mono) document, not I/Q.
    let w = sa_io::WavFile::open(&real).unwrap();
    assert_eq!(w.format().channels, 1);
    let meta = w.format().sa_meta.clone().expect("saOP metadata");
    let m = sa_core::DocMeta::parse(&meta).unwrap();
    assert!(!m.is_iq());
    assert_eq!(m.op.name, "save_real");
    let demod = |file: &str, extra: &[&str], bits: &str| {
        let mut args = vec![
            "demod",
            "psk",
            file,
            "--br",
            "1200",
            "--n-ary",
            "4",
            "--differential",
            "--bits",
            bits,
            "--bits-format",
            "symbols",
        ];
        args.extend_from_slice(extra);
        ok(&args);
        std::fs::read(bits).unwrap()
    };
    let a = demod(&iq, &["--iq", "--fc", "0"], &sa_bits);
    let b = demod(&real, &["--fc", "1800"], &sb_bits);
    assert!(a.len() > 4000 && b.len() > 4000, "{} {}", a.len(), b.len());
    let m = best_match(&a, &b, 20);
    assert!(m > 0.995, "match {m}");
}

/// The default shift of an ISD corrector output is the carrier it ran at; a shift that folds
/// the band over 0 Hz is warned about; a real result is written as it is.
#[test]
fn defaults_and_warnings() {
    let d = dir();
    let p = |n: &str| d.join(n).to_str().unwrap().to_string();
    let (iq, out) = (p("iq2.wav"), p("o.wav"));
    ok(&[
        "gen",
        "qpsk",
        "--complex",
        "--sr",
        "8000",
        "--freq",
        "0",
        "--baud",
        "1000",
        "--pulse",
        "rrc",
        "--dur",
        "2",
        "--snr",
        "30",
        "--seed",
        "4",
        "--format",
        "f32",
        "-o",
        &iq,
    ]);
    // No source carrier: the band centred at 8000/4.
    let t = ok(&["op", "copy", &iq, "--iq", "--real", "-o", &out]);
    assert!(t.contains("Real: shift 2000 Hz, 8000 Hz"), "{t}");
    assert!(!t.contains("Warning"), "{t}");
    // Shift 300: the ±675 Hz band folds over 0 Hz.
    let t = ok(&[
        "op",
        "copy",
        &iq,
        "--iq",
        "--real",
        "--real-shift",
        "300",
        "-o",
        &out,
    ]);
    assert!(t.contains("Warning: The band folds over 0 Hz"), "{t}");
    // Real input: unchanged.
    let r = p("r.wav");
    ok(&[
        "gen", "tone", "--sr", "8000", "--freq", "1000", "--dur", "1", "--format", "f32", "-o", &r,
    ]);
    let t = ok(&["op", "copy", &r, "--real", "-o", &out]);
    assert!(t.contains("already real"), "{t}");
    // --real-peak with keep is refused, not ignored.
    let o = sa(&[
        "op",
        "copy",
        &iq,
        "--iq",
        "--real",
        "--real-scale",
        "keep",
        "--real-peak",
        "-3",
        "-o",
        &out,
    ]);
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("--real-peak"));
    // --real-shift needs --real.
    assert!(
        !sa(&["op", "copy", &r, "--real-shift", "5", "-o", &out])
            .status
            .success()
    );
}

/// ISD corrector output (real source, 1800 Hz / 1200 Bd at 8 kHz) saved as real with the
/// defaults (shift = the ISD carrier) at 8000 Hz, demodulated with the ISD hints (RRC and
/// clock recovery off) at fc = 1800: MER within 1 dB of the I/Q demodulation (the real
/// front-end keeps its wide low-pass below the −2·Fc image).
#[test]
fn isd_output_saved_real_keeps_its_mer() {
    let d = dir();
    let p = |n: &str| d.join(n).to_str().unwrap().to_string();
    let (q, eq, eqr) = (p("q3.wav"), p("eq3.wav"), p("eqr3.wav"));
    ok(&[
        "gen", "qpsk", "--sr", "8000", "--freq", "1800", "--baud", "1200", "--pulse", "rrc",
        "--dur", "5", "--snr", "35", "--amp", "0.3", "--seed", "5", "--format", "f32", "-o", &q,
    ]);
    ok(&[
        "op",
        "isd-correct",
        &q,
        "-o",
        &eq,
        "mode=am",
        "br=1200",
        "carrier=1800",
        "n_ary=4",
    ]);
    let t = ok(&[
        "op",
        "copy",
        &eq,
        "--iq",
        "--real",
        "--real-sr",
        "8000",
        "-o",
        &eqr,
    ]);
    assert!(t.contains("Real: shift 1800 Hz, 8000 Hz"), "{t}");
    assert!(!t.contains("Warning"), "{t}");
    let mer = |file: &str, extra: &[&str]| {
        let mut args = vec![
            "demod",
            "psk",
            file,
            "--br",
            "1200",
            "--n-ary",
            "4",
            "--rrc",
            "off",
            "--no-clock",
            "--json",
        ];
        args.extend_from_slice(extra);
        let v: serde_json::Value = serde_json::from_str(&ok(&args)).unwrap();
        v["stats"]["mer_db"].as_f64().unwrap()
    };
    let a = mer(&eq, &["--iq", "--fc", "0"]);
    let b = mer(&eqr, &["--fc", "1800"]);
    assert!(a > 25.0, "I/Q MER {a}");
    assert!((a - b).abs() <= 1.0, "I/Q {a:.2} dB, real {b:.2} dB");
}
