//! Tester U-26 — `sa demod fsk2|mfsk --input-filter lpf=F|rrc=BR[,ALPHA]`: parser and range
//! errors (exit 1, a message, no output file), and an end-to-end run on generated WAVs: a
//! noisy MFSK-4 through the phase detector without LPF, demodulated with and without the
//! input filter, against the clean signal's symbols; the label in the text and JSON output;
//! a V fragment (`--t`); the source file is not modified.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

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

fn fails(args: &[&str]) -> String {
    let o = sa(args);
    let err = String::from_utf8_lossy(&o.stderr).to_string();
    assert!(
        !o.status.success(),
        "{args:?} exited 0: {}",
        String::from_utf8_lossy(&o.stdout)
    );
    assert_eq!(o.status.code(), Some(1), "{args:?}: {err}");
    err
}

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-u26t-cli-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn p(d: &Path, n: &str) -> String {
    d.join(n).to_str().unwrap().to_string()
}

/// MFSK-4, 100 Bd, tones 1850/1950/2050/2150 Hz, 6 s, seed 5, `snr` dB (None = clean),
/// through the phase detector without LPF (band 1700…2300 Hz). Returns the pd file.
fn mfsk4_pd(d: &Path, tag: &str, snr: Option<&str>) -> String {
    let (w, pdf) = (p(d, &format!("{tag}.wav")), p(d, &format!("{tag}_pd.wav")));
    let mut a = vec![
        "gen", "fsk", "--sr", "8000", "--freq", "2000", "--baud", "100", "--levels", "4",
        "--shift", "100", "--dur", "6", "--seed", "5", "--format", "f32", "-o", &w,
    ];
    if let Some(s) = snr {
        a.extend(["--snr", s]);
    }
    ok(&a);
    ok(&[
        "op",
        "phase-detector",
        &w,
        "--f",
        "1700:2300",
        "lpf=0",
        "-o",
        &pdf,
    ]);
    pdf
}

/// Demodulate to a symbols file; returns the symbol codes.
fn symbols(pdf: &str, out: &str, extra: &[&str]) -> Vec<u8> {
    let mut a = vec![
        "demod",
        "mfsk",
        pdf,
        "--br",
        "100",
        "--levels",
        "4",
        "--lo",
        "1850",
        "--hi",
        "2150",
        "--bits",
        out,
        "--bits-format",
        "symbols",
    ];
    a.extend_from_slice(extra);
    ok(&a);
    std::fs::read(out)
        .unwrap()
        .into_iter()
        .filter(|c| c.is_ascii_digit())
        .collect()
}

/// Errors against the reference at the best alignment (shift −3…3 symbols).
fn errors(r: &[u8], x: &[u8]) -> (usize, usize) {
    let mut best = (usize::MAX, 0);
    for sh in -3i64..=3 {
        let (mut e, mut n) = (0, 0);
        for (i, &c) in x.iter().enumerate() {
            let j = i as i64 + sh;
            if j < 0 || j as usize >= r.len() {
                continue;
            }
            n += 1;
            if r[j as usize] != c {
                e += 1;
            }
        }
        if n > x.len() / 2 && e < best.0 {
            best = (e, n);
        }
    }
    best
}

#[test]
fn input_filter_end_to_end() {
    let d = dir("e2e");
    let clean = mfsk4_pd(&d, "clean", None);
    let noisy = mfsk4_pd(&d, "noisy", Some("6"));
    let before = std::fs::read(&noisy).unwrap();
    let r = symbols(&clean, &p(&d, "ref.txt"), &[]);
    assert!(r.len() > 500, "{} reference symbols", r.len());
    let s0 = symbols(&noisy, &p(&d, "none.txt"), &[]);
    let s1 = symbols(&noisy, &p(&d, "lpf.txt"), &["--input-filter", "lpf=100"]);
    let s2 = symbols(&noisy, &p(&d, "rrc.txt"), &["--input-filter", "rrc=100,1"]);
    let (e0, n0) = errors(&r, &s0);
    let (e1, n1) = errors(&r, &s1);
    let (e2, n2) = errors(&r, &s2);
    eprintln!("CLI MFSK-4 at 6 dB: errors none {e0}/{n0}, lpf=100 {e1}/{n1}, rrc=100,1 {e2}/{n2}");
    assert!(e0 > 20, "the unfiltered run has errors: {e0}");
    assert!(e1 * 3 < e0, "LPF: {e1} vs {e0}");
    assert!(e2 < e0, "RRC: {e2} vs {e0}");
    // The source is never modified.
    assert_eq!(std::fs::read(&noisy).unwrap(), before);

    // Text and JSON output name the filter.
    let base = [
        "demod", "mfsk", &noisy, "--br", "100", "--levels", "4", "--lo", "1850", "--hi", "2150",
    ];
    let mut a = base.to_vec();
    a.extend(["--input-filter", "lpf=100"]);
    let t = ok(&a);
    assert!(t.contains("  input filter: LPF 100.00 Hz\n"), "{t}");
    let mut a = base.to_vec();
    a.extend(["--input-filter", "RRC=100", "--json"]);
    let v: serde_json::Value = serde_json::from_str(&ok(&a)).unwrap();
    assert_eq!(v["input_filter"], "RRC Br 100.00, α 0.50");
    let mut a = base.to_vec();
    a.push("--json");
    let v: serde_json::Value = serde_json::from_str(&ok(&a)).unwrap();
    assert!(v["input_filter"].is_null(), "{v}");
    let t = ok(&base);
    assert!(!t.contains("input filter"), "{t}");

    // A V fragment (and one touching the end): filtered and demodulated; fewer symbols.
    for t in ["2:4", "4.5:6"] {
        let mut a = base.to_vec();
        a.extend(["--t", t, "--input-filter", " lpf = 100 ", "--json"]);
        let v: serde_json::Value = serde_json::from_str(&ok(&a)).unwrap();
        let n = v["symbols"].as_u64().unwrap();
        assert!((140..=210).contains(&n), "--t {t}: {n} symbols");
        assert_eq!(v["input_filter"], "LPF 100.00 Hz");
    }
    // FSK-2 accepts the option too.
    ok(&[
        "demod",
        "fsk2",
        &noisy,
        "--br",
        "100",
        "--lo",
        "1850",
        "--hi",
        "2150",
        "--input-filter",
        "lpf=150",
    ]);
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn input_filter_errors() {
    let d = dir("err");
    let pdf = mfsk4_pd(&d, "s", Some("20"));
    let out = p(&d, "bits.txt");
    let run = |f: &str| {
        fails(&[
            "demod",
            "mfsk",
            &pdf,
            "--br",
            "100",
            "--levels",
            "4",
            "--lo",
            "1850",
            "--hi",
            "2150",
            "--input-filter",
            f,
            "--bits",
            &out,
        ])
    };
    // Parser errors.
    for (f, want) in [
        ("lpf", "bad --input-filter"),
        ("hpf=100", "bad --input-filter"),
        ("=100", "bad --input-filter"),
        ("", "bad --input-filter"),
        ("lpf=", "bad number"),
        ("lpf=abc", "bad number"),
        ("lpf=100,5", "bad number"),
        ("rrc=", "bad number"),
        ("rrc=x", "bad number"),
        ("rrc=,0.5", "bad number"),
        ("rrc=100,", "bad number"),
        ("rrc=100,y", "bad number"),
        ("rrc=100,0.5,3", "bad number"),
    ] {
        let e = run(f);
        assert!(e.contains(want), "{f:?}: {e}");
    }
    // Range errors (8 kHz): the messages of the window.
    for (f, want) in [
        ("lpf=0.5", "LPF cut-off must be 1 Hz … 0.49·Fd (3920.00 Hz)"),
        ("lpf=0", "LPF cut-off must be"),
        ("lpf=-100", "LPF cut-off must be"),
        ("lpf=3920.5", "LPF cut-off must be"),
        ("lpf=4000", "LPF cut-off must be"),
        ("lpf=nan", "LPF cut-off must be"),
        ("lpf=inf", "LPF cut-off must be"),
        ("rrc=4.9", "RRC Br must be 5 Hz … 0.6·Fd (4800.00 Hz)"),
        ("rrc=4801", "RRC Br must be"),
        ("rrc=NaN", "RRC Br must be"),
        ("rrc=100,0", "roll-off"),
        ("rrc=100,0.04", "roll-off"),
        ("rrc=100,1.01", "roll-off"),
        ("rrc=100,-0.5", "roll-off"),
    ] {
        let e = run(f);
        assert!(e.contains(want), "{f:?}: {e}");
        assert!(e.contains("Input filter"), "{f:?}: {e}");
    }
    assert!(!Path::new(&out).exists(), "no bits written on a failure");
    // Boundary values accepted.
    for f in [
        "lpf=1",
        "lpf=3920",
        "rrc=5",
        "rrc=4800",
        "rrc=100,0.05",
        "rrc=100,1",
    ] {
        ok(&[
            "demod",
            "mfsk",
            &pdf,
            "--br",
            "100",
            "--levels",
            "4",
            "--lo",
            "1850",
            "--hi",
            "2150",
            "--input-filter",
            f,
            "--t",
            "1:3",
        ]);
    }
    // An I/Q file is refused with a message, no panic.
    let iq = p(&d, "iq.wav");
    ok(&[
        "gen",
        "fsk",
        "--sr",
        "8000",
        "--freq",
        "500",
        "--baud",
        "100",
        "--levels",
        "2",
        "--shift",
        "200",
        "--dur",
        "1",
        "--complex",
        "-o",
        &iq,
    ]);
    let o = sa(&[
        "demod",
        "fsk2",
        &iq,
        "--br",
        "100",
        "--lo",
        "400",
        "--hi",
        "600",
        "--input-filter",
        "lpf=100",
    ]);
    assert_eq!(o.status.code(), Some(1));
    let e = String::from_utf8_lossy(&o.stderr);
    assert!(!e.contains("panicked"), "{e}");
    eprintln!("I/Q: {}", e.trim());
    let _ = std::fs::remove_dir_all(&d);
}
