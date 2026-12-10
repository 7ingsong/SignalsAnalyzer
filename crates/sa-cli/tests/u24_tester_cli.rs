//! U-24 tester: `sa op rrc --param br=… [--param alpha=…]` writes exactly the library result
//! (real and I/Q), never touches its input, and refuses bad parameters with a message (no
//! panic).

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use sa_analysis::Operation;
use sa_core::{Selection, SignalParams};
use sa_io::{ChannelSelection, WavFile, WavSampleFormat};

fn sa(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_sa"))
        .args(args)
        .output()
        .expect("failed to run sa")
}

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-u24t-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn bpsk(sr: f64, complex: bool) -> sa_core::Samples {
    let p = sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Bpsk,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: sr,
        carrier: 0.0,
        baud: 1200.0,
        len: 20_000,
        amp: 0.5,
        complex,
        seed: 4,
    };
    sa_gen::add_awgn(&sa_gen::shaped(&p), 6.0, 5)
}

#[test]
fn op_rrc_cli_matches_the_library() {
    let d = dir("lib");
    let sr = 22_050.0;
    for complex in [false, true] {
        let input = d.join(if complex { "iq.wav" } else { "re.wav" });
        sa_io::write_wav_file(&input, &bpsk(sr, complex), sr, WavSampleFormat::Float32).unwrap();
        let before = std::fs::read(&input).unwrap();
        let chan = if complex {
            ChannelSelection::IQ
        } else {
            ChannelSelection::Single(0)
        };
        let sig = WavFile::open(&input).unwrap().read_signal(chan).unwrap();
        let out = d.join(format!("out-{complex}.wav"));
        let mut a = vec![
            "op",
            "rrc",
            s(&input),
            "--param",
            "br=1200",
            "--param",
            "alpha=0.35",
            "-o",
            s(&out),
        ];
        if complex {
            a.insert(3, "--iq");
        }
        let o = sa(&a);
        let stdout = String::from_utf8_lossy(&o.stdout);
        assert!(
            o.status.success(),
            "{a:?}: {stdout}\n{}",
            String::from_utf8_lossy(&o.stderr)
        );
        let lib = Operation::parse(
            "rrc",
            &[
                ("br".into(), "1200".into()),
                ("alpha".into(), "0.35".into()),
            ],
        )
        .unwrap()
        .apply(
            &sig,
            &Selection::default(),
            &SignalParams::default(),
            &sa_dsp::no_progress,
        )
        .unwrap();
        let got = WavFile::open(&out).unwrap().read_signal(chan).unwrap();
        assert_eq!(got.samples, lib.signal.samples, "complex {complex}");
        assert!(stdout.contains("RRC 1200 Bd α 0.35"), "{stdout}");
        assert!(stdout.contains("\"name\":\"rrc\""), "{stdout}");
        assert_eq!(std::fs::read(&input).unwrap(), before, "input untouched");
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// Refusals: no Br, Br too low for the rate, Br above SR/2, α out of range: a non-zero exit
/// with a message, no output file, no panic (exit code 101).
#[test]
fn op_rrc_cli_refusals() {
    let d = dir("err");
    let sr = 8000.0;
    let input = d.join("x.wav");
    sa_io::write_wav_file(&input, &bpsk(sr, false), sr, WavSampleFormat::Float32).unwrap();
    for (params, want) in [
        (vec![], "Br"),
        (vec!["--param", "br=1"], "Br too low for this sample rate"),
        (vec!["--param", "br=4001"], "Br"),
        (vec!["--param", "br=400", "--param", "alpha=0.01"], "0.05"),
        (vec!["--param", "br=400", "--param", "alpha=2"], "0.05"),
    ] {
        let out = d.join("o.wav");
        let _ = std::fs::remove_file(&out);
        let mut a = vec!["op", "rrc", s(&input)];
        a.extend(params.iter().copied());
        a.extend(["-o", s(&out)]);
        let o = sa(&a);
        let err = String::from_utf8_lossy(&o.stderr);
        assert!(!o.status.success(), "{a:?} succeeded");
        assert_ne!(o.status.code(), Some(101), "{a:?} panicked: {err}");
        assert!(err.contains(want), "{a:?}: {err}");
        assert!(!out.exists(), "{a:?} wrote an output");
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// Reviewer's minor finding at the CLI: `sa op rrc --param br=1e-300` panics in a debug build
/// (`attempt to multiply with overflow` in `sa_dsp::fir::rrc_fits`) instead of printing "Br too
/// low for this sample rate".
#[test]
#[ignore = "BUG: `sa op rrc --param br=1e-300` panics (overflow in sa_dsp::fir::rrc_fits) in debug builds"]
fn op_rrc_cli_tiny_br_does_not_panic() {
    let d = dir("tiny");
    let input = d.join("x.wav");
    sa_io::write_wav_file(
        &input,
        &bpsk(8000.0, false),
        8000.0,
        WavSampleFormat::Float32,
    )
    .unwrap();
    let out = d.join("o.wav");
    let o = sa(&[
        "op",
        "rrc",
        s(&input),
        "--param",
        "br=1e-300",
        "-o",
        s(&out),
    ]);
    let err = String::from_utf8_lossy(&o.stderr);
    assert_ne!(o.status.code(), Some(101), "panicked: {err}");
    assert!(err.contains("Br too low"), "{err}");
    let _ = std::fs::remove_dir_all(&d);
}
