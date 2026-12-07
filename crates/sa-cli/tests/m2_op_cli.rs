//! M2 tester: `sa op <name>` for every operation writes exactly the library result (E-1 Save
//! As in lossless float WAV / RAW), never touches its input (G-2), and fails gracefully.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use sa_analysis::{OpKind, Operation};
use sa_core::{Samples, Selection, SignalParams};
use sa_io::{ChannelSelection, WavFile, WavSampleFormat};

fn sa(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_sa"))
        .args(args)
        .output()
        .expect("failed to run sa")
}

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-m2-op-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

/// CLI arguments and the equivalent library operation for every op.
fn cases(complex: bool) -> Vec<(OpKind, Vec<String>, Operation, Selection)> {
    let sr = 8000.0;
    let ts = |a: f64, b: f64| ((a * sr).round() as usize, (b * sr).round() as usize);
    let band = if complex {
        (-1500.0, -900.0)
    } else {
        (1500.0, 2100.0)
    };
    let fband = format!("{}:{}", band.0, band.1);
    let mut v = Vec::new();
    for kind in OpKind::ALL {
        if kind.needs().complex && !complex {
            continue;
        }
        let mut args: Vec<String> = Vec::new();
        let mut sel = Selection::default();
        let n = kind.needs();
        if n.time || kind == OpKind::Copy {
            args.extend(["--t".into(), "0.25:0.75".into()]);
            let (a, b) = ts(0.25, 0.75);
            sel = sel.with_time(a, b);
        }
        if n.freq || kind == OpKind::Invert {
            args.extend(["--f".into(), fband.clone()]);
            sel = sel.with_freq(band.0, band.1);
        }
        let mut kv: Vec<(String, String)> = Vec::new();
        match kind {
            OpKind::Resample => {
                args.extend(["--sr".into(), "7014.32".into()]);
                kv.push(("sr".into(), "7014.32".into()));
            }
            OpKind::Shift => {
                args.extend(["--hz".into(), "-123.456".into()]);
                kv.push(("hz".into(), "-123.456".into()));
            }
            OpKind::ShiftDown | OpKind::ShiftDownInverted => {
                args.extend([
                    "--guard".into(),
                    "25".into(),
                    "--transition".into(),
                    "20".into(),
                ]);
                kv.push(("guard".into(), "25".into()));
                kv.push(("transition".into(), "20".into()));
            }
            OpKind::Limiter => {
                args.extend(["--threshold".into(), "0.2".into()]);
                kv.push(("threshold".into(), "0.2".into()));
            }
            OpKind::Derivative => {
                args.extend(["--param".into(), "scale_by_sr=1".into()]);
                kv.push(("scale_by_sr".into(), "1".into()));
            }
            OpKind::RemoveRect => {
                args.extend(["--param".into(), "fade=2.5".into()]);
                kv.push(("fade".into(), "2.5".into()));
            }
            _ => {}
        }
        let op = Operation::parse(kind.name(), &kv).unwrap();
        v.push((kind, args, op, sel));
    }
    v
}

#[test]
fn every_op_cli_output_equals_library_result() {
    let d = dir("all");
    let sr = 8000.0;
    for complex in [false, true] {
        let x = if complex {
            sa_gen::add_awgn(&sa_gen::complex_tone(sr, 16_000, -1200.0, 0.4), 20.0, 4)
        } else {
            sa_gen::add_awgn(
                &sa_gen::multitone(sr, 16_000, &[(1800.0, 0.3, 0.0), (3000.0, 0.2, 0.0)]),
                20.0,
                4,
            )
        };
        let input = d.join(if complex { "iq.wav" } else { "real.wav" });
        sa_io::write_wav_file(&input, &x, sr, WavSampleFormat::Float32).unwrap();
        let before = std::fs::read(&input).unwrap();
        let chan = if complex {
            ChannelSelection::IQ
        } else {
            ChannelSelection::Single(0)
        };
        let sig = WavFile::open(&input).unwrap().read_signal(chan).unwrap();
        for (kind, args, op, sel) in cases(complex) {
            let out = d.join(format!("{}-{}.wav", kind.name(), complex));
            let mut a: Vec<&str> = vec!["op", kind.name(), s(&input)];
            if complex {
                a.push("--iq");
            }
            a.extend(args.iter().map(String::as_str));
            a.extend(["-o", s(&out)]);
            let o = sa(&a);
            let stdout = String::from_utf8_lossy(&o.stdout);
            assert!(
                o.status.success(),
                "sa {a:?}: {}\n{}",
                stdout,
                String::from_utf8_lossy(&o.stderr)
            );
            let lib = op
                .apply(&sig, &sel, &SignalParams::default(), &sa_dsp::no_progress)
                .unwrap();
            let y_kind = lib.signal.info.kind;
            let w = WavFile::open(&out).unwrap();
            let got = w
                .read_signal(if y_kind == sa_core::SignalKind::Complex {
                    ChannelSelection::IQ
                } else {
                    ChannelSelection::Single(0)
                })
                .unwrap();
            assert_eq!(
                got.samples, lib.signal.samples,
                "{kind:?} complex={complex}"
            );
            // The WAV header can only hold an integer rate; the exact value is kept in the
            // `saSR` chunk (E-1, M2 fix round) and the CLI notes it.
            let rate = lib.signal.info.sample_rate;
            assert_eq!(f64::from(w.format().sample_rate), rate.round(), "{kind:?}");
            assert_eq!(got.info.sample_rate, rate, "{kind:?}");
            if rate.fract() != 0.0 {
                assert!(stdout.contains("exact sample rate is 7014.32"), "{stdout}");
            }
            assert!(stdout.contains(&lib.label), "{kind:?}: {stdout}");
            assert!(
                stdout.contains(&format!("\"name\":\"{}\"", kind.name())),
                "{stdout}"
            );
            assert_eq!(
                std::fs::read(&input).unwrap(),
                before,
                "{kind:?} touched the input"
            );
            println!(
                "{kind:?} complex={complex}: OK ({} samples)",
                got.samples.len()
            );
        }
    }
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn op_cli_raw_output_and_errors() {
    let d = dir("raw");
    let sr = 8000.0;
    let x = sa_gen::tone(sr, 8000, 1000.0, 0.4, 0.0);
    let input = d.join("t.wav");
    sa_io::write_wav_file(&input, &x, sr, WavSampleFormat::Float32).unwrap();
    let out = d.join("t.raw");
    let o = sa(&[
        "op",
        "shift",
        s(&input),
        "--hz",
        "-0.01",
        "--format",
        "raw-f32",
        "-o",
        s(&out),
    ]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let bytes = std::fs::read(&out).unwrap();
    let got: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let sig = WavFile::open(&input)
        .unwrap()
        .read_signal(ChannelSelection::Single(0))
        .unwrap();
    let lib = Operation::parse("shift", &[("hz".into(), "-0.01".into())])
        .unwrap()
        .apply(
            &sig,
            &Selection::default(),
            &SignalParams::default(),
            &sa_dsp::no_progress,
        )
        .unwrap();
    assert_eq!(Samples::from(got), lib.signal.samples);
    // Graceful failures (no panic, non-zero exit).
    let bad: &[&[&str]] = &[
        &[
            "op",
            "remove_rect",
            s(&input),
            "--f",
            "1500:2100",
            "-o",
            s(&out),
        ], // no --t
        &["op", "copy", s(&input), "--t", "5:6", "-o", s(&out)], // beyond end
        &["op", "filter", s(&input), "--f", "5000:6000", "-o", s(&out)], // above Nyquist
        &["op", "resample", s(&input), "--sr", "0", "-o", s(&out)],
        &["op", "resample", s(&input), "--sr", "-8000", "-o", s(&out)],
        &["op", "shift", s(&input), "-o", s(&out)], // no --hz
        &["op", "filter", s(&input), "--f", "abc", "-o", s(&out)],
        &[
            "op",
            "filter",
            "/nonexistent/x.wav",
            "--f",
            "1:2",
            "-o",
            s(&out),
        ],
        &[
            "op",
            "shift",
            s(&input),
            "--hz",
            "1",
            "-o",
            "/nonexistent/dir/o.wav",
        ],
    ];
    for a in bad {
        let o = sa(a);
        let err = String::from_utf8_lossy(&o.stderr);
        assert!(!o.status.success(), "{a:?} succeeded");
        assert_ne!(o.status.code(), Some(101), "{a:?} panicked: {err}");
        assert!(!err.contains("panicked"), "{a:?}: {err}");
    }
    let _ = std::fs::remove_dir_all(&d);
}
