//! M7 GEN-1 / GEN-2 — `sa gen` CLI parity with the Signal Generator dialog: the dialog edits a
//! `sa_gen::GenSpec`; its command line (`GenSpec::to_cli_args`, shown in the dialog) run
//! through the real `sa` binary writes exactly the samples the dialog's Open / Save As produce
//! (`sa_gen::generate`), for every dialog signal kind. New flags: `psk` / `qam` with
//! `--order`, RAW output (`--format raw-f32 | raw-i16`), the settings stored in the file.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use sa_core::Samples;
use sa_gen::{GenKind, GenSpec, OfdmPreset, PulseKind};
use sa_io::{ChannelSelection, RawFile, WavFile};

fn sa(args: &[String]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_sa"))
        .args(args)
        .stdin(std::process::Stdio::null())
        .output()
        .expect("failed to run sa")
}

fn ok(args: &[String]) -> String {
    let o = sa(args);
    assert!(
        o.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    String::from_utf8(o.stdout).unwrap()
}

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-m7-gen-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn read_wav(p: &Path, complex: bool) -> (Samples, f64, Option<String>) {
    let w = WavFile::open(p).unwrap();
    let meta = w.format().sa_meta.clone();
    let sel = if complex {
        ChannelSelection::IQ
    } else {
        ChannelSelection::Single(0)
    };
    let s = w.read_signal(sel).unwrap();
    (s.samples, s.info.sample_rate, meta)
}

/// `sa gen <spec args> --format f32 -o out.wav`.
fn cli_gen(spec: &GenSpec, out: &Path, format: &str) -> String {
    let mut args = vec!["gen".to_string()];
    args.extend(spec.to_cli_args());
    args.extend(["--format".into(), format.into(), "-o".into()]);
    args.push(out.to_str().unwrap().into());
    ok(&args)
}

/// Dialog-like settings for every kind the dialog offers, plus non-default options.
fn dialog_specs() -> Vec<GenSpec> {
    let mut v = Vec::new();
    for k in GenKind::DIALOG {
        let mut s = GenSpec::dialog_default();
        s.set_kind(k);
        s.dur = 0.5;
        s.seed = 11;
        v.push(s);
    }
    let mut s = GenSpec::dialog_default();
    s.order = Some(16);
    s.complex = true;
    s.freq = -612.5;
    s.dur = 0.4;
    s.pulse = PulseKind::Gauss;
    s.bt = 0.5;
    s.add_tone = vec![(1000.0, 0.05)];
    s.snr = Some(-3.0);
    v.push(s);
    let mut s = GenSpec::dialog_default();
    s.set_kind(GenKind::Qam);
    s.order = Some(32);
    s.oqpsk = true;
    s.multipath = true;
    s.doppler = 2.5;
    s.dur = 0.4;
    s.snr = None;
    v.push(s);
    let mut s = GenSpec::dialog_default();
    s.kind = GenKind::Fsk;
    s.levels = 16;
    s.shift = 31.25;
    s.baud = 31.25;
    s.dur = 0.5;
    v.push(s);
    let mut s = GenSpec::dialog_default();
    s.kind = GenKind::Ofdm;
    s.ofdm.preset = OfdmPreset::Drm;
    s.ofdm.fill_from_preset(s.sr);
    s.ofdm.channels = Some(40);
    s.ofdm.pilots = Some(vec![]);
    s.ofdm.offset = 3.75;
    s.dur = 0.6;
    s.complex = true;
    v.push(s);
    let mut s = GenSpec::dialog_default();
    s.kind = GenKind::Ofdm;
    s.ofdm.preset = OfdmPreset::Windrm;
    s.ofdm.fill_from_preset(s.sr);
    s.ofdm.at_fd = true;
    s.dur = 0.6;
    v.push(s);
    v
}

#[test]
fn dialog_settings_and_cli_give_identical_samples() {
    let d = dir("parity");
    for (i, spec) in dialog_specs().iter().enumerate() {
        let g = sa_gen::generate(spec, &sa_gen::no_progress).unwrap();
        let out = d.join(format!("{i}.wav"));
        let o = cli_gen(spec, &out, "f32");
        assert!(o.contains("Wrote"), "{o}");
        let (s, sr, meta) = read_wav(&out, spec.complex);
        assert_eq!(s, g.samples, "{}: {}", spec.title(), spec.cli_line());
        assert!(
            (sr - g.sample_rate).abs() < 1e-9,
            "{sr} vs {}",
            g.sample_rate
        );
        // The settings travel with the file.
        let m = sa_core::DocMeta::parse(&meta.expect("saOP chunk")).unwrap();
        assert_eq!(m.op.name, "generate");
        let back: GenSpec = serde_json::from_value(m.op.params["spec"].clone()).unwrap();
        assert_eq!(back, spec.canonical());
        assert_eq!(m.op.params["cli"].as_str().unwrap(), spec.cli_line());
    }
}

#[test]
fn raw_output_with_sidecar() {
    let d = dir("raw");
    let mut spec = GenSpec::dialog_default();
    spec.complex = true;
    spec.freq = 500.0;
    spec.dur = 0.5;
    let g = sa_gen::generate(&spec, &sa_gen::no_progress).unwrap();
    for (fmt, alias) in [("raw-f32", "cf32"), ("raw-i16", "cs16")] {
        for f in [fmt, alias] {
            let out = d.join(format!("x_{f}.raw"));
            cli_gen(&spec, &out, f);
            let rf = sa_io::guess_raw_format(&out);
            assert!(rf.interleaved_iq && rf.sample_rate == 8000.0, "{rf:?}");
            let s = RawFile::open(&out, rf).unwrap().read_signal().unwrap();
            let (Samples::Complex(a), Samples::Complex(b)) = (&s.samples, &g.samples) else {
                panic!("not I/Q");
            };
            let tol = if fmt == "raw-f32" { 0.0 } else { 1.0 / 32768.0 };
            assert_eq!(a.len(), b.len());
            assert!(
                a.iter()
                    .zip(b.iter())
                    .all(|(x, y)| (x - y).norm() <= tol * 1.5)
            );
            let meta = sa_io::read_sidecar_meta(&out).expect("meta in the sidecar");
            assert!(meta.contains("\"generate\""), "{meta}");
        }
    }
}

#[test]
fn new_kinds_and_flags() {
    let d = dir("new");
    let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<String>>();
    let out = d.join("p16.wav");
    let o = ok(&s(&[
        "gen",
        "psk",
        "--order",
        "16",
        "--baud",
        "600",
        "--freq",
        "1500",
        "--pulse",
        "rrc",
        "--format",
        "f32",
        "-o",
        out.to_str().unwrap(),
    ]));
    assert!(o.contains("Wrote 8000 samples"), "{o}");
    // Same as the spec from the parsed arguments.
    let spec = GenSpec::parse_args(&[
        "psk", "--order", "16", "--baud", "600", "--freq", "1500", "--pulse", "rrc",
    ])
    .unwrap();
    let g = sa_gen::generate(&spec, &sa_gen::no_progress).unwrap();
    assert_eq!(read_wav(&out, false).0, g.samples);
    // QAM-64, and the legacy names equal psk/qam with an order.
    let a = d.join("q64.wav");
    ok(&s(&[
        "gen",
        "qam",
        "--order",
        "64",
        "--format",
        "f32",
        "-o",
        a.to_str().unwrap(),
    ]));
    let b = d.join("qpsk.wav");
    let c = d.join("psk4.wav");
    ok(&s(&[
        "gen",
        "qpsk",
        "--format",
        "f32",
        "-o",
        b.to_str().unwrap(),
    ]));
    ok(&s(&[
        "gen",
        "psk",
        "--format",
        "f32",
        "-o",
        c.to_str().unwrap(),
    ]));
    assert_eq!(read_wav(&b, false).0, read_wav(&c, false).0);
    // Errors name the flag.
    for (args, what) in [
        (s(&["gen", "qam", "--order", "8"]), "--order"),
        (s(&["gen", "psk", "--order", "1"]), "--order"),
        (s(&["gen", "psk", "--baud", "0"]), "--baud"),
        (
            s(&["gen", "tone", "--dur", "100000", "--sr", "1e7"]),
            "too long",
        ),
    ] {
        let mut args = args;
        args.extend(s(&["-o", d.join("e.wav").to_str().unwrap()]));
        let o = sa(&args);
        assert!(!o.status.success(), "{args:?}");
        let e = String::from_utf8_lossy(&o.stderr);
        assert!(e.contains(what), "{args:?}: {e}");
    }
}

#[test]
fn every_cli_kind_is_a_generator_kind() {
    // `sa gen --help` lists the kinds; each parses as a GenKind and back.
    let h = ok(&["gen".to_string(), "--help".to_string()]);
    for k in GenKind::ALL {
        assert!(h.contains(k.name()), "{} missing in --help", k.name());
        assert_eq!(GenKind::parse(k.name()), Some(k));
    }
}

/// A generated I/Q WAV (stereo, metadata `iq`) reopens as I/Q without `--iq`; `--no-iq` loads
/// one channel; Save As of an I/Q operation result is marked too.
#[test]
fn iq_wav_reopens_as_iq() {
    let d = dir("iq");
    let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<String>>();
    let f = d.join("g.wav");
    let fs = f.to_str().unwrap();
    ok(&s(&[
        "gen",
        "qpsk",
        "--complex",
        "--freq",
        "-500",
        "--format",
        "f32",
        "-o",
        fs,
    ]));
    let i = ok(&s(&["info", fs]));
    assert!(i.contains("Kind: complex (I/Q"), "{i}");
    let i = ok(&s(&["info", fs, "--no-iq"]));
    assert!(i.contains("Kind: real"), "{i}");
    let c = d.join("c.wav");
    let o = ok(&s(&[
        "op",
        "shift",
        fs,
        "--hz",
        "100",
        "-o",
        c.to_str().unwrap(),
    ]));
    assert!(o.contains("I/Q samples"), "{o}");
    let o = ok(&s(&[
        "op",
        "shift",
        fs,
        "--hz",
        "100",
        "--no-iq",
        "-o",
        d.join("r.wav").to_str().unwrap(),
    ]));
    assert!(o.contains("real samples"), "{o}");
    // The copy (an I/Q result of `sa op`) is marked I/Q as well.
    let w = WavFile::open(&c).unwrap();
    let m = sa_core::DocMeta::parse(w.format().sa_meta.as_deref().unwrap()).unwrap();
    assert!(m.iq && m.is_iq());
    let i = ok(&s(&["info", c.to_str().unwrap()]));
    assert!(i.contains("Kind: complex (I/Q"), "{i}");
    // A real generated WAV stays real.
    let r = d.join("real.wav");
    ok(&s(&[
        "gen",
        "qpsk",
        "--format",
        "f32",
        "-o",
        r.to_str().unwrap(),
    ]));
    let i = ok(&s(&["info", r.to_str().unwrap()]));
    assert!(i.contains("Kind: real"), "{i}");
}
