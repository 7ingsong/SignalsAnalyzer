//! U-1 tester: `sa op dc` on every source format, from the command line.
//!
//! Each source holds an sa-gen tone (+ noise) plus a known offset, written by the test as WAV
//! PCM 8 (unsigned) / 16 / 24 / 32-bit, WAV float32 / float64, stereo I/Q WAV, RAW i16 / f32 /
//! cs16, SigMF cf32_le and ci16_le. For each:
//!
//! * the offset in the `Op:` line is the exact mean of the decoded samples (as sa-io reads
//!   them) to 1e-12, and the injected offset to the quantisation step;
//! * the output (WAV float32) is `x − mean` sample for sample (one f32 rounding);
//! * the source file is not modified;
//! * running `sa op dc` again on the output gives an offset ≈ 0;
//! * an empty record and a 1-sample record do not fail.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use sa_core::{Complex32, Samples};
use serde_json::{Value, json};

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

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-u1t-cli-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn op_dc(out: &str) -> Vec<f64> {
    let line = out
        .lines()
        .find_map(|l| l.strip_prefix("Op: "))
        .unwrap_or_else(|| panic!("no Op line: {out}"));
    let v: Value = serde_json::from_str(line).unwrap();
    assert_eq!(v["name"], "remove_dc", "{v}");
    serde_json::from_value(v["params"]["dc"].clone()).unwrap()
}

/// Minimal WAV writer: `tag` 1 (PCM) or 3 (float), `bits`, interleaved `data` bytes.
fn wav_bytes(tag: u16, channels: u16, sr: u32, bits: u16, data: &[u8]) -> Vec<u8> {
    let block = channels * bits / 8;
    let mut b = Vec::new();
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
    b.extend_from_slice(b"WAVEfmt ");
    b.extend_from_slice(&16u32.to_le_bytes());
    b.extend_from_slice(&tag.to_le_bytes());
    b.extend_from_slice(&channels.to_le_bytes());
    b.extend_from_slice(&sr.to_le_bytes());
    b.extend_from_slice(&(sr * u32::from(block)).to_le_bytes());
    b.extend_from_slice(&block.to_le_bytes());
    b.extend_from_slice(&bits.to_le_bytes());
    b.extend_from_slice(b"data");
    b.extend_from_slice(&(data.len() as u32).to_le_bytes());
    b.extend_from_slice(data);
    b
}

/// Encode values in [-1, 1) as `fmt` ("u8", "i16", "i24", "i32", "f32", "f64").
fn encode(v: &[f64], fmt: &str) -> Vec<u8> {
    let mut out = Vec::new();
    for &x in v {
        let q = |scale: f64, lo: f64, hi: f64| (x * scale).round().clamp(lo, hi);
        match fmt {
            "u8" => out.push((q(128.0, -128.0, 127.0) + 128.0) as u8),
            "i16" => out.extend_from_slice(&(q(32768.0, -32768.0, 32767.0) as i16).to_le_bytes()),
            "i24" => {
                let i = q(8_388_608.0, -8_388_608.0, 8_388_607.0) as i32;
                out.extend_from_slice(&i.to_le_bytes()[..3]);
            }
            "i32" => out.extend_from_slice(
                &(q(2_147_483_648.0, -2_147_483_648.0, 2_147_483_647.0) as i32).to_le_bytes(),
            ),
            "f32" => out.extend_from_slice(&(x as f32).to_le_bytes()),
            "f64" => out.extend_from_slice(&x.to_le_bytes()),
            _ => unreachable!(),
        }
    }
    out
}

/// Real test values: tone + noise + offset, in f64.
fn real_values(n: usize, sr: f64, off: f64) -> Vec<f64> {
    let t = sa_gen::add_awgn(&sa_gen::tone(sr, n, sr * 0.137, 0.3, 0.2), 20.0, 7);
    t.as_real()
        .unwrap()
        .iter()
        .map(|&v| f64::from(v) + off)
        .collect()
}

/// I/Q test values interleaved (I, Q, I, Q…).
fn iq_values(n: usize, sr: f64, oi: f64, oq: f64) -> Vec<f64> {
    let t = sa_gen::add_awgn(&sa_gen::complex_tone(sr, n, -sr * 0.21, 0.3), 20.0, 8);
    t.as_complex()
        .unwrap()
        .iter()
        .flat_map(|c| [f64::from(c.re) + oi, f64::from(c.im) + oq])
        .collect()
}

fn mean(v: impl Iterator<Item = f32>) -> f64 {
    let (mut s, mut n) = (0.0f64, 0usize);
    for x in v {
        s += f64::from(x);
        n += 1;
    }
    if n == 0 { 0.0 } else { s / n as f64 }
}

/// Ground truth: the means of the generated f64 values before quantisation (`stride` 1 for
/// real, 2 for interleaved I/Q).
fn truth(v: &[f64], stride: usize) -> Vec<f64> {
    (0..stride)
        .map(|k| {
            let c: Vec<f64> = v.iter().skip(k).step_by(stride).copied().collect();
            c.iter().sum::<f64>() / c.len() as f64
        })
        .collect()
}

fn read_out(path: &Path, iq: bool) -> Samples {
    let sel = if iq {
        sa_io::ChannelSelection::IQ
    } else {
        sa_io::ChannelSelection::LEFT
    };
    sa_io::WavFile::open(path)
        .unwrap()
        .read_signal(sel)
        .unwrap()
        .samples
}

/// Run `sa op dc` on `src` (decoded by sa-io as `input`), check the offset, the output, the
/// untouched source and the second pass. `inj`: the true means of the generated values
/// (offset + the tone's and noise's own mean) before quantisation, `q`: the tolerance (the
/// quantisation step).
fn check(d: &Path, tag: &str, src: &Path, extra: &[&str], input: &Samples, inj: &[f64], q: f64) {
    let out = d.join(format!("{tag}_out.wav"));
    let before = std::fs::read(src).unwrap();
    let mut args = vec!["op", "dc", s(src)];
    args.extend_from_slice(extra);
    args.extend_from_slice(&["-o", s(&out)]);
    let dc = op_dc(&ok(&args));
    assert_eq!(
        std::fs::read(src).unwrap(),
        before,
        "{tag}: source modified"
    );
    let iq = matches!(input, Samples::Complex(_));
    let want: Vec<f64> = match input {
        Samples::Real(v) => vec![mean(v.iter().copied())],
        Samples::Complex(c) => vec![mean(c.iter().map(|v| v.re)), mean(c.iter().map(|v| v.im))],
    };
    assert_eq!(dc.len(), want.len(), "{tag}: {dc:?}");
    for k in 0..dc.len() {
        assert!(
            (dc[k] - want[k]).abs() < 1e-12,
            "{tag}: dc {dc:?} vs mean {want:?}"
        );
        assert!(
            (dc[k] - inj[k]).abs() < q,
            "{tag}: dc {dc:?} vs injected {inj:?} (±{q})"
        );
    }
    println!(
        "U-1 {tag}: dc {dc:?}, injected {inj:?}, |dc − exact mean| ≤ {:.2e}",
        dc.iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max)
    );
    let y = read_out(&out, iq);
    assert_eq!(y.len(), input.len(), "{tag}: length");
    match (input, &y) {
        (Samples::Real(x), Samples::Real(y)) => {
            for (a, b) in y.iter().zip(x.iter()) {
                assert_eq!(*a, (f64::from(*b) - dc[0]) as f32, "{tag}: sample");
            }
        }
        (Samples::Complex(x), Samples::Complex(y)) => {
            for (a, b) in y.iter().zip(x.iter()) {
                assert_eq!(a.re, (f64::from(b.re) - dc[0]) as f32, "{tag}: I");
                assert_eq!(a.im, (f64::from(b.im) - dc[1]) as f32, "{tag}: Q");
            }
        }
        _ => panic!("{tag}: kind changed"),
    }
    // Second pass on the result: offset ≈ 0.
    let out2 = d.join(format!("{tag}_out2.wav"));
    let mut args = vec!["op", "dc", s(&out)];
    if iq {
        args.push("--iq");
    }
    args.extend_from_slice(&["-o", s(&out2)]);
    let dc2 = op_dc(&ok(&args));
    assert!(dc2.iter().all(|v| v.abs() < 1e-8), "{tag}: second {dc2:?}");
}

#[test]
fn wav_integer_and_float_formats() {
    let d = dir("wav");
    let sr = 22_050.0;
    let off = -0.0731;
    let v = real_values(30_001, sr, off);
    for (fmt, tag, bits, q) in [
        ("u8", 1u16, 8u16, 1.0 / 128.0),
        ("i16", 1, 16, 1.0 / 32768.0),
        ("i24", 1, 24, 1e-6),
        ("i32", 1, 32, 1e-7),
        ("f32", 3, 32, 1e-7),
        ("f64", 3, 64, 1e-7),
    ] {
        let path = d.join(format!("{fmt}.wav"));
        std::fs::write(&path, wav_bytes(tag, 1, sr as u32, bits, &encode(&v, fmt))).unwrap();
        let input = sa_io::WavFile::open(&path)
            .unwrap()
            .read_signal(sa_io::ChannelSelection::LEFT)
            .unwrap()
            .samples;
        check(
            &d,
            &format!("wav_{fmt}"),
            &path,
            &[],
            &input,
            &truth(&v, 1),
            q,
        );
    }
}

#[test]
fn wav_stereo_iq() {
    let d = dir("wav-iq");
    let sr = 96_000.0;
    let (oi, oq) = (0.0213, -0.0456);
    let v = iq_values(20_000, sr, oi, oq);
    for fmt in ["i16", "f32"] {
        let path = d.join(format!("iq_{fmt}.wav"));
        let (tag, bits) = if fmt == "f32" { (3, 32) } else { (1, 16) };
        std::fs::write(&path, wav_bytes(tag, 2, sr as u32, bits, &encode(&v, fmt))).unwrap();
        let input = sa_io::WavFile::open(&path)
            .unwrap()
            .read_signal(sa_io::ChannelSelection::IQ)
            .unwrap()
            .samples;
        check(
            &d,
            &format!("wav_iq_{fmt}"),
            &path,
            &["--iq"],
            &input,
            &truth(&v, 2),
            1.0 / 32768.0,
        );
    }
}

#[test]
fn raw_formats() {
    let d = dir("raw");
    let sr = 48_000.0;
    let off = 0.0377;
    let v = real_values(25_000, sr, off);
    for (ty, st) in [
        ("i16", sa_io::SampleType::I16),
        ("f32", sa_io::SampleType::F32),
    ] {
        let path = d.join(format!("rec_{ty}.raw"));
        std::fs::write(&path, encode(&v, ty)).unwrap();
        let fmt = sa_io::RawFormat {
            sample_type: st,
            sample_rate: sr,
            ..Default::default()
        };
        let input = sa_io::RawFile::open(&path, fmt).unwrap().read().unwrap();
        check(
            &d,
            &format!("raw_{ty}"),
            &path,
            &["--raw", "--type", ty, "--raw-sr", "48000"],
            &input,
            &truth(&v, 1),
            1.0 / 32768.0,
        );
    }
    // cs16 (interleaved I/Q int16).
    let (oi, oq) = (-0.011, 0.033);
    let v = iq_values(25_000, sr, oi, oq);
    let path = d.join("rec.cs16");
    std::fs::write(&path, encode(&v, "i16")).unwrap();
    let fmt = sa_io::RawFormat {
        sample_type: sa_io::SampleType::I16,
        interleaved_iq: true,
        sample_rate: sr,
        ..Default::default()
    };
    let input = sa_io::RawFile::open(&path, fmt).unwrap().read().unwrap();
    assert!(matches!(input, Samples::Complex(_)));
    check(
        &d,
        "raw_cs16",
        &path,
        &["--type", "cs16", "--raw-sr", "48000"],
        &input,
        &truth(&v, 2),
        1.0 / 32768.0,
    );
}

#[test]
fn sigmf_cf32_and_ci16() {
    let d = dir("sigmf");
    let sr = 2.048e6;
    let (oi, oq) = (0.0123, -0.0234);
    let v = iq_values(40_000, sr, oi, oq);
    for (dt, enc) in [("cf32_le", "f32"), ("ci16_le", "i16")] {
        let meta = d.join(format!("rec_{dt}.sigmf-meta"));
        std::fs::write(
            &meta,
            json!({
                "global": {"core:version": "1.0.0", "core:datatype": dt, "core:sample_rate": sr},
                "captures": [{"core:sample_start": 0, "core:frequency": 433.92e6}],
                "annotations": []
            })
            .to_string(),
        )
        .unwrap();
        let data = d.join(format!("rec_{dt}.sigmf-data"));
        std::fs::write(&data, encode(&v, enc)).unwrap();
        let before_meta = std::fs::read(&meta).unwrap();
        let input = sa_io::sigmf::Recording::open(&meta, 0)
            .unwrap()
            .read_signal(0)
            .unwrap()
            .samples;
        assert!(matches!(input, Samples::Complex(_)));
        check(
            &d,
            &format!("sigmf_{dt}"),
            &meta,
            &[],
            &input,
            &truth(&v, 2),
            1.0 / 32768.0,
        );
        assert_eq!(std::fs::read(&meta).unwrap(), before_meta, "meta modified");
    }
}

/// An empty WAV and a 1-sample WAV: no failure, offset 0 / the sample itself.
#[test]
fn empty_and_one_sample_records() {
    let d = dir("tiny");
    let empty = d.join("empty.wav");
    std::fs::write(&empty, wav_bytes(3, 1, 8000, 32, &[])).unwrap();
    let o = sa(&["op", "dc", s(&empty), "-o", s(&d.join("e_out.wav"))]);
    let err = String::from_utf8_lossy(&o.stderr).to_string();
    println!("U-1 empty WAV: status {:?}, stderr {err}", o.status.code());
    assert!(!err.contains("panicked"), "panic on an empty record: {err}");
    if o.status.success() {
        let dc = op_dc(&String::from_utf8_lossy(&o.stdout));
        assert_eq!(dc, vec![0.0]);
    }
    let one = d.join("one.wav");
    std::fs::write(&one, wav_bytes(3, 1, 8000, 32, &encode(&[0.375], "f32"))).unwrap();
    let out = d.join("one_out.wav");
    let dc = op_dc(&ok(&["op", "dc", s(&one), "-o", s(&out)]));
    assert_eq!(dc, vec![0.375]);
    assert_eq!(read_out(&out, false).as_real().unwrap(), &[0.0]);
    // A 1-sample I/Q record.
    let one_iq = d.join("one_iq.wav");
    std::fs::write(
        &one_iq,
        wav_bytes(3, 2, 8000, 32, &encode(&[0.25, -0.5], "f32")),
    )
    .unwrap();
    let out = d.join("one_iq_out.wav");
    let dc = op_dc(&ok(&["op", "dc", s(&one_iq), "--iq", "-o", s(&out)]));
    assert_eq!(dc, vec![0.25, -0.5]);
    assert_eq!(
        read_out(&out, true).as_complex().unwrap(),
        &[Complex32::new(0.0, 0.0)]
    );
}

/// Near full scale in WAV PCM16: the float output is not clipped (values beyond ±1 kept);
/// the source integer range is fully used.
#[test]
fn full_scale_offset_no_clipping_in_float_output() {
    let d = dir("fs");
    // Mostly −1 (−32768) with every 10th sample at +32767: mean ≈ −0.8.
    let v: Vec<f64> = (0..10_000)
        .map(|k| if k % 10 == 0 { 32767.0 / 32768.0 } else { -1.0 })
        .collect();
    let path = d.join("fs.wav");
    std::fs::write(&path, wav_bytes(1, 1, 8000, 16, &encode(&v, "i16"))).unwrap();
    let out = d.join("fs_out.wav");
    let dc = op_dc(&ok(&["op", "dc", s(&path), "-o", s(&out)]));
    let want = (32767.0 / 32768.0 - 9.0) / 10.0;
    assert!((dc[0] - want).abs() < 1e-12, "{dc:?} vs {want}");
    let y = read_out(&out, false);
    let y = y.as_real().unwrap();
    let peak = y.iter().fold(0.0f32, |m, v| m.max(*v));
    assert!(
        (f64::from(peak) - (32767.0 / 32768.0 - want)).abs() < 1e-6,
        "{peak}"
    );
    assert!(peak > 1.7, "float output clipped at {peak}");
}

/// Workflow through `sa session`: a session whose source was opened with "Remove DC offset",
/// then Filter, then the Remove DC offset operation. `session info` says the DC is removed;
/// `session replay --all` writes the open with the exact mean removed and the chain on top of
/// it, identical to running the operations directly.
#[test]
fn session_replay_open_with_remove_dc() {
    use sa_analysis::{OpKind, Operation};
    use sa_core::{OpRecord, Selection, SignalParams};
    use sa_session::{NodeRecord, OpenSpec, Recipe, Session, SourceRecord};

    let d = dir("session");
    let sr = 8000.0;
    let x = sa_gen::add_awgn(&sa_gen::tone(sr, 16_000, 1500.0, 0.3, 0.0), 30.0, 4);
    let x: Samples = x
        .as_real()
        .unwrap()
        .iter()
        .map(|v| v + 0.2)
        .collect::<Vec<f32>>()
        .into();
    let src = d.join("rec.wav");
    sa_io::write_wav_file_meta(&src, &x, sr, sa_io::WavSampleFormat::Float32, None).unwrap();
    let sel = Selection::default().with_freq(1000.0, 2000.0);
    let filt = Operation::new(OpKind::Filter);
    let dcop = Operation::new(OpKind::RemoveDc);
    let rec = |id: u64, parent: Option<u64>, name: &str, recipe: Recipe| NodeRecord {
        id,
        parent,
        title: format!("doc{id}"),
        op: OpRecord::new(name, json!({})),
        recipe,
        params: SignalParams::default(),
        selection: sel,
        open: true,
        view: Value::Null,
    };
    let mut ses = Session::new();
    ses.sources.push(SourceRecord {
        path: src.clone(),
        open: OpenSpec::wav(sa_io::ChannelSelection::LEFT),
        fingerprint: None,
        segment: None,
    });
    ses.fingerprint_sources();
    ses.nodes = vec![
        rec(
            0,
            None,
            "open_wav",
            Recipe::Open {
                source: 0,
                remove_dc: true,
            },
        ),
        rec(
            1,
            Some(0),
            "filter",
            Recipe::Op {
                operation: filt,
                selection: sel,
                params: SignalParams::default(),
            },
        ),
        rec(
            2,
            Some(1),
            "remove_dc",
            Recipe::Op {
                operation: dcop,
                selection: Selection::default(),
                params: SignalParams::default(),
            },
        ),
    ];
    let file = d.join("s.sasession");
    ses.save(&file).unwrap();
    let info = ok(&["session", "info", s(&file)]);
    assert!(info.contains("DC removed"), "{info}");
    let out = d.join("out");
    let text = ok(&["session", "replay", s(&file), "--out", s(&out), "--all"]);
    println!("{text}");
    let files: Vec<PathBuf> = {
        let mut v: Vec<PathBuf> = std::fs::read_dir(&out)
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        v.sort();
        v
    };
    assert_eq!(files.len(), 3, "{files:?}");
    let open = sa_dsp::dc::remove_dc(&x, &sa_dsp::no_progress).unwrap().0;
    let base = sa_core::Signal::new(open.clone(), sr, "o");
    let f = Operation::new(OpKind::Filter)
        .apply(&base, &sel, &SignalParams::default(), &sa_dsp::no_progress)
        .unwrap()
        .signal;
    let g = sa_dsp::dc::remove_dc(&f.samples, &sa_dsp::no_progress)
        .unwrap()
        .0;
    assert_eq!(read_out(&files[0], false), open, "open with DC removed");
    assert_eq!(read_out(&files[1], false), f.samples, "filter");
    assert_eq!(read_out(&files[2], false), g, "remove_dc op");
    // Without --all the DC-removed open (not a plain copy of the source) is still skipped:
    // document the current behaviour.
    let out2 = d.join("out2");
    ok(&["session", "replay", s(&file), "--out", s(&out2)]);
    let n2 = std::fs::read_dir(&out2).unwrap().count();
    println!("U-1 session replay without --all wrote {n2} files");
    assert_eq!(n2, 2);
}
