//! Tester, P-56: the X^N degree hint of the ISD corrector in the CLI. `sa op isd-correct`
//! with mode=xn or both and `sa demod --isd` print `warning: X^N has almost no line for
//! QAM-M: use A or B` on stderr (never on stdout) for a QAM degree with almost no line, and
//! nothing for a good degree, AM mode, PSK or π/4-DQPSK. Nothing is blocked: the command
//! still succeeds and writes its output.

use std::path::{Path, PathBuf};
use std::process::Command;

const HINT32: &str = "warning: X^32 has almost no line for QAM-32: use 12 or 16";

fn sa(args: &[&str]) -> (String, String) {
    let o = Command::new(env!("CARGO_BIN_EXE_sa"))
        .args(args)
        .output()
        .expect("failed to run sa");
    let (out, err) = (
        String::from_utf8(o.stdout).unwrap(),
        String::from_utf8(o.stderr).unwrap(),
    );
    assert!(o.status.success(), "{args:?}: {err}");
    (out, err)
}

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-p56t-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn s(p: &Path) -> String {
    p.to_str().unwrap().to_string()
}

/// `kind` (`qam --order 32`, `psk8`, `pi4-dqpsk` …) RRC 1200 Bd at 1800 Hz, 3 s, 25 dB,
/// multipath, f32 WAV.
fn make(d: &Path, name: &str, kind: &[&str]) -> String {
    let f = s(&d.join(format!("{name}.wav")));
    let mut a = vec!["gen"];
    a.extend_from_slice(kind);
    a.extend([
        "--pulse",
        "rrc",
        "--freq",
        "1800",
        "--baud",
        "1200",
        "--dur",
        "3",
        "--amp",
        "0.3",
        "--snr",
        "25",
        "--multipath",
        "--format",
        "f32",
        "-o",
        &f,
    ]);
    sa(&a);
    f
}

/// The `warning: X^…` lines of a stream.
fn hints(t: &str) -> Vec<&str> {
    t.lines()
        .filter(|l| l.starts_with("warning: X^") && l.contains("has almost no line"))
        .collect()
}

#[test]
fn op_isd_correct_warns_on_weak_qam_degrees() {
    let d = dir("op");
    let q32 = make(&d, "q32", &["qam", "--order", "32"]);
    let q16 = make(&d, "q16", &["qam", "--order", "16"]);
    let before = std::fs::read(&q32).unwrap();
    let out = s(&d.join("eq.wav"));
    let op = |file: &str, extra: &[&str]| {
        let mut a = vec![
            "op",
            "isd-correct",
            file,
            "-o",
            &out,
            "br=1200",
            "carrier=1800",
            "steps=2",
            "blocks=5",
            "training=2000",
        ];
        a.extend_from_slice(extra);
        let _ = std::fs::remove_file(&out);
        let r = sa(&a);
        assert!(Path::new(&out).exists(), "{extra:?}: no output written");
        r
    };
    // X^32 on QAM-32: the hint, once, on stderr only; the output is written (not blocked).
    for mode in ["mode=xn", "mode=both"] {
        let (o, e) = op(&q32, &[mode, "constellation=qam32", "degree=32"]);
        assert_eq!(hints(&e), vec![HINT32], "{mode}: {e}");
        assert!(hints(&o).is_empty() && !o.contains("almost no line"), "{o}");
    }
    // The other weak degrees of QAM-32 (shares 0.012 / 0.027 / 0.014).
    for n in ["4", "8", "20"] {
        let (_, e) = op(
            &q32,
            &["mode=xn", "constellation=qam32", &format!("degree={n}")],
        );
        assert_eq!(
            hints(&e),
            vec![format!(
                "warning: X^{n} has almost no line for QAM-32: use 12 or 16"
            )],
            "N = {n}: {e}"
        );
    }
    // xn=1 is X^N as well.
    let (_, e) = op(&q32, &["xn=1", "constellation=qam32", "degree=32"]);
    assert_eq!(hints(&e), vec![HINT32], "xn=1: {e}");
    // Good degrees, AM mode (with or without a degree), no X^N key at all: no hint.
    for extra in [
        &["mode=xn", "constellation=qam32", "degree=12"][..],
        &["mode=xn", "constellation=qam32", "degree=28"][..],
        &["mode=am", "constellation=qam32", "degree=32"][..],
        &["constellation=qam32", "degree=32"][..],
        &["xn=0", "constellation=qam32", "degree=32"][..],
    ] {
        let (_, e) = op(&q32, extra);
        assert!(hints(&e).is_empty(), "{extra:?}: {e}");
    }
    // QAM-16 at a degree that is not a multiple of 4: share 0, hint; at 12: none.
    let (_, e) = op(&q16, &["mode=xn", "constellation=qam16", "degree=6"]);
    assert_eq!(
        hints(&e),
        vec!["warning: X^6 has almost no line for QAM-16: use 12 or 16"],
        "{e}"
    );
    let (_, e) = op(&q16, &["mode=xn", "constellation=qam16", "degree=12"]);
    assert!(hints(&e).is_empty(), "{e}");
    // Without degree= the corrector's default N (4) is the one checked.
    let (_, e) = op(&q32, &["mode=xn", "constellation=qam32"]);
    assert_eq!(
        hints(&e),
        vec!["warning: X^4 has almost no line for QAM-32: use 12 or 16"],
        "{e}"
    );
    // The source is never modified.
    assert_eq!(std::fs::read(&q32).unwrap(), before);
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn op_isd_correct_never_warns_for_psk_or_dqpsk() {
    let d = dir("oppsk");
    let p8 = make(&d, "p8", &["psk8"]);
    let dq = make(&d, "dq", &["pi4-dqpsk"]);
    let out = s(&d.join("eq.wav"));
    for (file, extra) in [
        (&p8, &["constellation=psk", "n_ary=8", "degree=8"][..]),
        (&p8, &["constellation=psk", "n_ary=8", "degree=32"][..]),
        (&p8, &["constellation=psk", "n_ary=8", "degree=5"][..]),
        (&dq, &["constellation=pi4dqpsk", "degree=5"][..]),
        (&dq, &["constellation=pi4dqpsk", "degree=32"][..]),
    ] {
        let mut a = vec![
            "op",
            "isd-correct",
            file.as_str(),
            "-o",
            &out,
            "br=1200",
            "carrier=1800",
            "steps=1",
            "blocks=5",
            "training=2000",
            "mode=xn",
        ];
        a.extend_from_slice(extra);
        let (o, e) = sa(&a);
        assert!(
            hints(&e).is_empty() && !e.contains("almost no line"),
            "{extra:?}: {e}"
        );
        assert!(!o.contains("almost no line"), "{o}");
    }
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn demod_isd_warns_on_weak_qam_degrees() {
    let d = dir("demod");
    let q32 = make(&d, "q32", &["qam", "--order", "32"]);
    let p8 = make(&d, "p8", &["psk8"]);
    let dq = make(&d, "dq", &["pi4-dqpsk"]);
    let demod = |args: &[&str], isd: &[&str]| {
        let mut a: Vec<&str> = args.to_vec();
        a.extend(["--fc", "1800", "--br", "1200"]);
        for kv in ["steps=1", "blocks=5", "training=2000"] {
            a.extend(["--isd", kv]);
        }
        for kv in isd {
            a.extend(["--isd", kv]);
        }
        sa(&a)
    };
    let qam32 = ["demod", "qam", q32.as_str(), "--qam", "32"];
    // X^32 (mode=xn and both): the hint once on stderr; the demodulation still runs.
    for mode in ["mode=xn", "mode=both"] {
        let (o, e) = demod(&qam32, &[mode, "degree=32"]);
        assert_eq!(hints(&e), vec![HINT32], "{mode}: {e}");
        assert!(!o.contains("almost no line"), "{o}");
        assert!(o.contains("MER"), "the demodulation ran: {o}");
    }
    // The --isd default mode is X^N with N = 4: QAM-32 is warned about.
    let (_, e) = demod(&qam32, &[]);
    assert_eq!(
        hints(&e),
        vec!["warning: X^4 has almost no line for QAM-32: use 12 or 16"],
        "{e}"
    );
    // Good degree, AM mode, auto degree: no hint.
    for isd in [
        &["mode=xn", "degree=16"][..],
        &["mode=am", "degree=32"][..],
        &["mode=xn", "auto"][..],
    ] {
        let (_, e) = demod(&qam32, isd);
        assert!(hints(&e).is_empty(), "{isd:?}: {e}");
    }
    // PSK-8 at N = 8 and π/4-DQPSK: never.
    let (_, e) = demod(
        &["demod", "psk", p8.as_str(), "--n-ary", "8"],
        &["mode=xn", "degree=8"],
    );
    assert!(hints(&e).is_empty(), "PSK-8: {e}");
    let (_, e) = demod(
        &["demod", "psk", dq.as_str(), "--pi4-dqpsk"],
        &["mode=xn", "degree=5"],
    );
    assert!(hints(&e).is_empty(), "π/4-DQPSK: {e}");
    let _ = std::fs::remove_dir_all(&d);
}
