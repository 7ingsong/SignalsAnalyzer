//! M7 step 3, E-5 CLI parity: `sa session info FILE` lists the sources (with the fingerprint
//! check) and the operations; `sa session replay FILE --out DIR` re-runs the chain
//! Filter → Shift → Resample from the source and writes signals sample-identical to running
//! the operations directly. Missing / changed sources are errors unless located (`--source
//! N=PATH`), skipped (`--skip N`) or forced (`--force`).

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use sa_analysis::{OpKind, Operation};
use sa_core::{OpRecord, Selection, Signal, SignalParams};
use sa_io::{ChannelSelection, WavFile};
use sa_session::{NodeRecord, OpenSpec, Recipe, Session, SourceRecord};
use serde_json::json;

fn sa(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_sa"))
        .args(args)
        .stdin(std::process::Stdio::null())
        .output()
        .expect("failed to run sa")
}

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-m7b-session-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn write_source(d: &Path) -> PathBuf {
    let x = sa_gen::add_awgn(
        &sa_gen::multitone(8000.0, 16_000, &[(1200.0, 0.3, 0.0), (2100.0, 0.2, 0.0)]),
        30.0,
        11,
    );
    let p = d.join("rec.wav");
    sa_io::write_wav_file_meta(&p, &x, 8000.0, sa_io::WavSampleFormat::Float32, None).unwrap();
    p
}

fn op(kind: OpKind, f: impl FnOnce(&mut Operation)) -> Operation {
    let mut o = Operation::new(kind);
    f(&mut o);
    o
}

fn node(id: u64, parent: Option<u64>, o: Option<Operation>, open: bool) -> NodeRecord {
    let sel = Selection::default().with_freq(900.0, 2400.0);
    NodeRecord {
        id,
        parent,
        title: format!("doc{id}"),
        op: OpRecord::new(o.map_or("open_wav", |o| o.kind.name()), json!({})),
        recipe: match o {
            Some(operation) => Recipe::Op {
                operation,
                selection: sel,
                params: SignalParams::default(),
            },
            None => Recipe::Open {
                source: 0,
                remove_dc: false,
            },
        },
        params: SignalParams::default(),
        selection: sel,
        open,
        view: serde_json::Value::Null,
    }
}

/// Session: source → Filter → Shift (closed) → Resample, with a fingerprint.
fn session(src: &Path) -> (Session, [Operation; 3]) {
    let ops = [
        op(OpKind::Filter, |_| {}),
        op(OpKind::Shift, |o| o.params.hz = Some(-312.25)),
        op(OpKind::Resample, |o| o.params.sr = Some(6400.0)),
    ];
    let mut s = Session::new();
    s.sources.push(SourceRecord {
        path: src.to_path_buf(),
        open: OpenSpec::wav(ChannelSelection::LEFT),
        fingerprint: None,
        segment: None,
    });
    s.fingerprint_sources();
    s.nodes = vec![
        node(0, None, None, true),
        node(1, Some(0), Some(ops[0]), true),
        node(2, Some(1), Some(ops[1]), false),
        node(4, Some(2), Some(ops[2]), true),
    ];
    s.nodes[3]
        .params
        .set_baud_rate(Some(1200.0), sa_core::ParamSource::Manual);
    (s, ops)
}

fn direct(src: &Path, ops: &[Operation; 3]) -> Vec<Signal> {
    let mut s = WavFile::open(src)
        .unwrap()
        .read_signal(ChannelSelection::LEFT)
        .unwrap();
    let sel = Selection::default().with_freq(900.0, 2400.0);
    let mut out = Vec::new();
    for o in ops {
        s = o
            .apply(&s, &sel, &SignalParams::default(), &sa_dsp::no_progress)
            .unwrap()
            .signal;
        out.push(s.clone());
    }
    out
}

fn read(p: &Path) -> Signal {
    WavFile::open(p)
        .unwrap()
        .read_signal(ChannelSelection::LEFT)
        .unwrap()
}

#[test]
fn info_lists_sources_and_ops() {
    let d = dir("info");
    let src = write_source(&d);
    let (s, _) = session(&src);
    let f = d.join("a.sasession");
    s.save(&f).unwrap();
    let o = sa(&["session", "info", f.to_str().unwrap()]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let t = String::from_utf8(o.stdout).unwrap();
    assert!(t.contains("Format version: 1"), "{t}");
    assert!(
        t.contains("rec.wav") && t.contains("WAV, channel L") && t.contains("OK"),
        "{t}"
    );
    assert!(t.contains("#2 <- #1  shift  [closed]"), "{t}");
    assert!(t.contains("#4 <- #2  resample  [open]"), "{t}");
    assert!(t.contains("recipe: resample {\"sr\":6400.0}"), "{t}");
    assert!(t.contains("Br 1200 Bd (manual)"), "{t}");
    // JSON as stored.
    let o = sa(&["session", "info", "--json", f.to_str().unwrap()]);
    let back = Session::parse(&String::from_utf8(o.stdout).unwrap()).unwrap();
    assert_eq!(back, s);
    // Missing source is shown, not an error for `info`.
    std::fs::remove_file(&src).unwrap();
    let t = String::from_utf8(sa(&["session", "info", f.to_str().unwrap()]).stdout).unwrap();
    assert!(t.contains("MISSING"), "{t}");
    // Not a session.
    let bad = d.join("bad.sasession");
    std::fs::write(&bad, "{}").unwrap();
    assert!(
        !sa(&["session", "info", bad.to_str().unwrap()])
            .status
            .success()
    );
}

#[test]
fn replay_writes_sample_identical_signals() {
    let d = dir("replay");
    let src = write_source(&d);
    let (s, ops) = session(&src);
    let f = d.join("a.sasession");
    s.save(&f).unwrap();
    let out = d.join("out");
    let o = sa(&[
        "session",
        "replay",
        f.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
    ]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let want = direct(&src, &ops);
    for (id, name, w) in [
        (1, "filter", &want[0]),
        (2, "shift", &want[1]),
        (4, "resample", &want[2]),
    ] {
        let got = read(&out.join(format!("{id:03}_{name}.wav")));
        assert_eq!(got.samples, w.samples, "#{id} {name}");
        assert_eq!(got.info.sample_rate, w.info.sample_rate);
    }
    // The source copy is only written with --all; the op is in the file's metadata.
    assert!(!out.join("000_open_wav.wav").exists());
    let meta = WavFile::open(out.join("004_resample.wav"))
        .unwrap()
        .format()
        .sa_meta
        .clone()
        .unwrap();
    let m = sa_core::DocMeta::parse(&meta).unwrap();
    assert_eq!(m.op.name, "resample");
    assert_eq!(m.params.baud_rate.unwrap().value, 1200.0);
    // --open-only: the closed Shift is not written (but still computed for Resample).
    let out2 = d.join("out2");
    let o = sa(&[
        "session",
        "replay",
        f.to_str().unwrap(),
        "--out",
        out2.to_str().unwrap(),
        "--open-only",
        "--all",
    ]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    assert!(out2.join("000_open_wav.wav").exists());
    assert!(!out2.join("002_shift.wav").exists());
    assert_eq!(
        read(&out2.join("004_resample.wav")).samples,
        want[2].samples
    );
}

#[test]
fn replay_missing_and_changed_sources() {
    let d = dir("missing");
    let src = write_source(&d);
    let (s, ops) = session(&src);
    let f = d.join("a.sasession");
    s.save(&f).unwrap();
    let want = direct(&src, &ops);
    let out = d.join("out");
    let moved = d.join("moved.wav");
    std::fs::rename(&src, &moved).unwrap();
    // Missing → error naming the source and the way out.
    let o = sa(&[
        "session",
        "replay",
        f.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
    ]);
    assert!(!o.status.success());
    let e = String::from_utf8_lossy(&o.stderr);
    assert!(
        e.contains("MISSING") && e.contains("--source 0=PATH"),
        "{e}"
    );
    // Located.
    let loc = format!("0={}", moved.display());
    let o = sa(&[
        "session",
        "replay",
        f.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
        "--source",
        &loc,
    ]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    assert_eq!(read(&out.join("004_resample.wav")).samples, want[2].samples);
    // Skipped → nothing written, by request: exit 0 with a note.
    let out3 = d.join("out3");
    let o = sa(&[
        "session",
        "replay",
        f.to_str().unwrap(),
        "--out",
        out3.to_str().unwrap(),
        "--skip",
        "0",
    ]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let t = String::from_utf8_lossy(&o.stdout);
    assert!(t.contains("note: 3 document(s) not written"), "{t}");
    assert!(!out3.join("004_resample.wav").exists());
    // A different file at the saved path → refused unless --force.
    let other = sa_gen::multitone(8000.0, 16_000, &[(500.0, 0.3, 0.0)]);
    sa_io::write_wav_file_meta(&src, &other, 8000.0, sa_io::WavSampleFormat::Float32, None)
        .unwrap();
    let o = sa(&[
        "session",
        "replay",
        f.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
    ]);
    assert!(!o.status.success());
    let e = String::from_utf8_lossy(&o.stderr);
    assert!(e.contains("CHANGED") && e.contains("--force"), "{e}");
    let o = sa(&[
        "session",
        "replay",
        f.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
        "--force",
    ]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    assert_ne!(read(&out.join("004_resample.wav")).samples, want[2].samples);
}
