//! CLI fixes from an analysis of real recordings with the CLI only (synthetic signals here):
//! `op --t` on whole-record operations (T-3), `op copy` without --t (T-18), `op acf/ccf
//! --peaks` (T-10, T-22), `demod --f` and the MER floor (P-20), `info` junk chunks (F-1),
//! `count-freqs` on FSK-2 (D-22, D-32), `sonogram --f`, the automatic Shear and `-o
//! /dev/null`, `ofdm adp` without --lu/--lg and `ofdm channels --auto` (O-10, O-11, O-36),
//! `ofdm pseudo` plausibility (O-35), `measure spectrum` peaks and occupied bandwidth (SP-1,
//! SP-2), `bits view` suggested widths (D-30).

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use sa_core::Samples;
use sa_io::{WavSampleFormat, write_wav_file};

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
        "sa {args:?} failed: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn fails(args: &[&str]) -> String {
    let o = sa(args);
    let err = String::from_utf8_lossy(&o.stderr).into_owned();
    assert!(!o.status.success(), "sa {args:?} unexpectedly succeeded");
    assert!(!err.contains("panicked"), "sa {args:?} panicked:\n{err}");
    err
}

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-afix-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn wav(d: &Path, name: &str, x: &Samples, sr: f64) -> PathBuf {
    let p = d.join(name);
    write_wav_file(&p, x, sr, WavSampleFormat::Float32).unwrap();
    p
}

fn real(x: &Samples) -> Vec<f32> {
    x.as_real().unwrap().to_vec()
}

/// The number after `key` in `text`.
fn num_after(text: &str, key: &str) -> f64 {
    let i = text
        .find(key)
        .unwrap_or_else(|| panic!("no '{key}' in:\n{text}"))
        + key.len();
    let t: String = text[i..]
        .trim_start()
        .chars()
        .take_while(|c| c.is_ascii_digit() || matches!(c, '.' | '-' | '+'))
        .collect();
    t.parse()
        .unwrap_or_else(|_| panic!("bad number after '{key}': {t}"))
}

/// T-3: `op filter --t A:B` filters the V fragment only (as the detectors), and records it;
/// the same for another whole-record operation (Resample). T-18: `op copy` without --t
/// copies the whole record.
#[test]
fn op_time_fragment_and_copy_default() {
    let d = dir("opt");
    let sr = 8000.0;
    let x = sa_gen::tone(sr, 32_000, 1000.0, 0.5, 0.0);
    let f = wav(&d, "tone.wav", &x, sr);
    let o = d.join("f.wav");
    let t = ok(&[
        "op",
        "filter",
        s(&f),
        "--t",
        "1:2.5",
        "--f",
        "900:1100",
        "-o",
        s(&o),
    ]);
    assert!(t.contains("Wrote 12000 real samples"), "{t}");
    assert!(t.contains("\"time\":[8000,20000]"), "{t}");
    assert!(t.contains("1–2.5 s"), "{t}");
    let t = ok(&[
        "op",
        "resample",
        s(&f),
        "--t",
        "0:1",
        "--sr",
        "4000",
        "-o",
        s(&o),
    ]);
    assert!(t.contains("Wrote 4000 real samples"), "{t}");
    // An empty fragment is an error, not the whole record.
    let e = fails(&[
        "op",
        "filter",
        s(&f),
        "--t",
        "9:10",
        "--f",
        "900:1100",
        "-o",
        s(&o),
    ]);
    assert!(e.contains("--t"), "{e}");
    let t = ok(&["op", "copy", s(&f), "-o", s(&o)]);
    assert!(t.contains("Wrote 32000 real samples"), "{t}");
    // Detectors still cut their fragment themselves.
    let t = ok(&["op", "envelope", s(&f), "--t", "1:2", "-o", s(&o)]);
    assert!(t.contains("Wrote 8000 real samples"), "{t}");
    std::fs::remove_dir_all(&d).ok();
}

/// T-10 / T-22: `--peaks N` lists the lag, the refined lag, 1/lag and the level; `-o
/// /dev/null` writes nothing.
#[test]
fn acf_ccf_peak_list() {
    let d = dir("acf");
    let sr = 8000.0;
    // A 100 Hz tone: period 80 samples.
    let x = sa_gen::tone(sr, 16_000, 100.0, 0.5, 0.0);
    let f = wav(&d, "t.wav", &x, sr);
    let t = ok(&[
        "op",
        "acf",
        s(&f),
        "--param",
        "max_lag=0.05",
        "--peaks",
        "3",
        "-o",
        "/dev/null",
    ]);
    assert!(
        t.contains("ACF peaks (lag, refined lag, 1/lag, level):"),
        "{t}"
    );
    assert!(t.contains("1. 80 samples (10.000 ms)"), "{t}");
    assert!((num_after(&t, "1/lag ") - 100.0).abs() < 0.05, "{t}");
    let t = ok(&[
        "op",
        "ccf",
        s(&f),
        "--t",
        "0.5:0.52",
        "--peaks",
        "2",
        "-o",
        "/dev/null",
    ]);
    assert!(t.contains("CCF peaks"), "{t}");
    assert!(
        t.contains("+80 samples") && t.contains("-80 samples"),
        "{t}"
    );
    let e = fails(&["op", "copy", s(&f), "--peaks", "3", "-o", "/dev/null"]);
    assert!(e.contains("--peaks"), "{e}");
    std::fs::remove_dir_all(&d).ok();
}

/// `demod psk --f` is the same as Filter (on the --t fragment) then demod; `demod fsk2 --f`
/// runs the phase detector of the band first.
#[test]
fn demod_band_option() {
    let d = dir("dmf");
    let sr = 8000.0;
    let n = 8000 * 4;
    let p = sa_gen::PskParams {
        modulation: sa_gen::Psk::Bpsk,
        sample_rate: sr,
        carrier: 1500.0,
        baud: 250.0,
        len: n,
        amp: 0.3,
        complex: false,
        seed: 3,
    };
    let x = real(&sa_gen::psk(&p));
    let tone = real(&sa_gen::tone(sr, n, 3200.0, 0.5, 0.0));
    let y: Vec<f32> = x.iter().zip(&tone).map(|(a, b)| a + b).collect();
    let f = wav(&d, "psk.wav", &Samples::Real(y.into()), sr);
    let filt = d.join("filt.wav");
    ok(&[
        "op",
        "filter",
        s(&f),
        "--t",
        "0.5:3.5",
        "--f",
        "1000:2000",
        "-o",
        s(&filt),
    ]);
    let a = ok(&[
        "demod",
        "psk",
        s(&filt),
        "--fc",
        "1500",
        "--br",
        "250",
        "--n-ary",
        "2",
        "--rrc",
        "off",
    ]);
    let b = ok(&[
        "demod",
        "psk",
        s(&f),
        "--t",
        "0.5:3.5",
        "--f",
        "1000:2000",
        "--fc",
        "1500",
        "--br",
        "250",
        "--n-ary",
        "2",
        "--rrc",
        "off",
    ]);
    let first = |t: &str| t.lines().next().unwrap().to_string();
    assert_eq!(first(&a), first(&b), "{a}\n{b}");
    assert!(b.contains("carrier locked"), "{b}");

    // FSK-2 on the recording with --f: the detector output is demodulated (levels in Hz).
    let fp = sa_gen::FskParams {
        sample_rate: sr,
        carrier: 1500.0,
        shift: 400.0,
        levels: 2,
        baud: 100.0,
        len: n,
        amp: 0.5,
        complex: false,
        seed: 5,
    };
    let f2 = wav(&d, "fsk.wav", &sa_gen::fsk(&fp), sr);
    let pd = d.join("pd.wav");
    ok(&[
        "op",
        "phase-detector",
        s(&f2),
        "--f",
        "1000:2000",
        "br=100",
        "n_ary=2",
        "-o",
        s(&pd),
    ]);
    let dm = ["--br", "100", "--lo", "1300", "--hi", "1700"];
    let mut args = vec!["demod", "fsk2", s(&pd)];
    args.extend(dm);
    let a = ok(&args);
    let mut args = vec!["demod", "fsk2", s(&f2), "--f", "1000:2000"];
    args.extend(dm);
    let o = sa(&args);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    assert!(
        String::from_utf8_lossy(&o.stderr).contains("Phase detector"),
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
    // The same bits and levels as the explicit chain.
    let b = String::from_utf8_lossy(&o.stdout).to_string();
    assert_eq!(a, b);
    assert!(b.contains("400 bits") && b.contains("1700.000:"), "{b}");
    std::fs::remove_dir_all(&d).ok();
}

/// P-20: on noise the decision-free MER estimate sits at its floor — reported as "no
/// constellation found", never as a measured "MER −10.00 dB".
#[test]
fn demod_noise_reports_no_constellation() {
    let d = dir("noise");
    let sr = 8000.0;
    let x = sa_gen::white_noise(8000 * 3, 0.2, false, 9);
    let f = wav(&d, "n.wav", &x, sr);
    let t = ok(&[
        "demod",
        "psk",
        s(&f),
        "--fc",
        "1500",
        "--br",
        "250",
        "--n-ary",
        "2",
        "--f",
        "1200:1800",
    ]);
    assert!(t.contains("no constellation found"), "{t}");
    assert!(!t.contains("MER -10.00 dB"), "{t}");
    std::fs::remove_dir_all(&d).ok();
}

/// F-1: junk after the data chunk is summarized, not listed as hundreds of `????` chunks.
#[test]
fn info_summarizes_trailing_junk() {
    let d = dir("info");
    let x = sa_gen::tone(8000.0, 800, 1000.0, 0.5, 0.0);
    let f = d.join("j.wav");
    sa_io::write_wav_file(&f, &x, 8000.0, WavSampleFormat::Pcm16).unwrap();
    let mut b = std::fs::read(&f).unwrap();
    b.extend((0..4000u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8 | 0x80));
    std::fs::write(&f, b).unwrap();
    let t = ok(&["info", s(&f)]);
    assert!(!t.contains("????"), "{t}");
    assert!(t.contains("unknown/trailing chunk"), "{t}");
    assert!(t.contains("Frames: 800"), "{t}");
    std::fs::remove_dir_all(&d).ok();
}

/// D-32: Count freqs on an FSK-2 discriminator output reports the two levels and the shift
/// instead of failing with "fewer than 4 frequencies"; markers a few Hz off snap.
#[test]
fn count_freqs_fsk2_levels() {
    let d = dir("cf2");
    let sr = 8000.0;
    let fp = sa_gen::FskParams {
        sample_rate: sr,
        carrier: 1500.0,
        shift: 300.0,
        levels: 2,
        baud: 100.0,
        len: 8000 * 6,
        amp: 0.5,
        complex: false,
        seed: 11,
    };
    let f = wav(&d, "fsk.wav", &sa_gen::fsk(&fp), sr);
    let pd = d.join("pd.wav");
    ok(&[
        "op",
        "phase_detector",
        s(&f),
        "--f",
        "1100:1900",
        "br=100",
        "-o",
        s(&pd),
    ]);
    let t = ok(&["count-freqs", s(&pd), "--lo", "1347", "--hi", "1655"]);
    assert!(t.contains("2 levels only") && t.contains("FSK-2"), "{t}");
    let shift = num_after(&t, "shift");
    assert!((shift - 300.0).abs() < 6.0, "{t}");
    assert!(t.contains("markers snapped"), "{t}");
    let j = ok(&[
        "count-freqs",
        s(&pd),
        "--lo",
        "1347",
        "--hi",
        "1655",
        "--json",
    ]);
    let v: serde_json::Value = serde_json::from_str(&j).unwrap();
    assert_eq!(v["ok"], true);
    assert_eq!(v["few_levels"], 2);
    std::fs::remove_dir_all(&d).ok();
}

/// `sonogram --f` draws only the band's rows; without --hop the Shear gives a usable width;
/// `-o /dev/null` reports without writing.
#[test]
fn sonogram_band_auto_hop_and_discard() {
    let d = dir("sono");
    let sr = 8000.0;
    let x = sa_gen::tone(sr, 36_000, 1000.0, 0.5, 0.0);
    let f = wav(&d, "t.wav", &x, sr);
    let png = d.join("s.png");
    let t = ok(&["sonogram", s(&f), "--f", "500:1500", "-o", s(&png)]);
    // 1024-point FFT at 8 kHz: 7.8125 Hz/bin, 500…1500 Hz → bins 64…192 (129 rows).
    assert!(t.contains("x129 sonogram"), "{t}");
    assert!(t.contains("hop 128 auto") || t.contains("auto,"), "{t}");
    let cols = num_after(&t, "sonogram (");
    assert!(cols > 200.0, "{t}");
    let t = ok(&["sonogram", s(&f), "--hop", "1024", "-o", "/dev/null"]);
    assert!(
        t.contains("36 FFT columns") && t.contains("hop 1024,"),
        "{t}"
    );
    let e = fails(&["sonogram", s(&f), "--f", "5000:6000", "-o", s(&png)]);
    assert!(e.contains("no FFT bin"), "{e}");
    // A band holding a single bin (1000 Hz = bin 128) is one row.
    let t = ok(&["sonogram", s(&f), "--f", "998:1002", "-o", "/dev/null"]);
    assert!(t.contains("x1 sonogram"), "{t}");
    let e = fails(&["sonogram", s(&f), "--f", "1001:1003", "-o", "/dev/null"]);
    assert!(e.contains("no FFT bin"), "{e}");
    std::fs::remove_dir_all(&d).ok();
}

/// SP-2: no DC peak first, no sub-peaks of one line; SP-1 occupied bandwidth.
#[test]
fn spectrum_clean_peaks_and_occupied_bandwidth() {
    let d = dir("spec");
    let sr = 8000.0;
    let n = 8000 * 8;
    let tone = real(&sa_gen::tone(sr, n, 1000.0, 0.3, 0.0));
    let noise = real(&sa_gen::white_noise(n, 0.001, false, 2));
    // A DC offset with a slow drift (sub-audio "line").
    let y: Vec<f32> = (0..n)
        .map(|i| {
            let t = i as f32 / sr as f32;
            tone[i] + noise[i] + 0.2 + 0.1 * (std::f32::consts::TAU * 0.5 * t).sin()
        })
        .collect();
    let f = wav(&d, "t.wav", &Samples::Real(y.into()), sr);
    for rank in ["prominence", "level"] {
        let t = ok(&["measure", "spectrum", s(&f), "--rank", rank, "--peaks", "3"]);
        let p1 = num_after(&t, "\n  1. ");
        assert!((p1 - 1000.0).abs() < 1.0, "{rank}: {t}");
        assert!(t.contains("Occupied bandwidth: −3 dB"), "{t}");
        for l in t
            .lines()
            .filter(|l| l.trim_start().starts_with(char::is_numeric))
        {
            let f = num_after(l, ".");
            assert!(f >= 2.0, "DC listed: {t}");
        }
    }
    let j = ok(&["measure", "spectrum", s(&f), "--f", "500:1500", "--json"]);
    let v: serde_json::Value = serde_json::from_str(&j).unwrap();
    let o = &v["occupied_bandwidth"];
    assert!((o["peak_hz"].as_f64().unwrap() - 1000.0).abs() < 1.0, "{j}");
    assert!(o["x3_db"]["bw"].as_f64().unwrap() < 5.0, "{j}");
    std::fs::remove_dir_all(&d).ok();
}

/// D-30: random bits have no suggested width ("none"); a weak width is marked.
#[test]
fn bits_view_none_and_weak() {
    let d = dir("bits");
    let mut r = 0x1234_5678u32;
    let bits: String = (0..4000)
        .map(|_| {
            r ^= r << 13;
            r ^= r >> 17;
            r ^= r << 5;
            if r & 1 == 1 { '1' } else { '0' }
        })
        .collect();
    let f = d.join("b.txt");
    std::fs::write(&f, &bits).unwrap();
    let t = ok(&["bits", "view", s(&f)]);
    assert!(t.contains("Suggested row widths: none"), "{t}");
    // 45-bit frames: only an 8-bit sync repeats (the rest random) — a weak width; the whole
    // frame repeated — a strong one.
    let sync = "10110011";
    let framed: String = bits
        .as_bytes()
        .chunks(37)
        .take(100)
        .map(|c| format!("{sync}{}", std::str::from_utf8(c).unwrap()))
        .collect();
    std::fs::write(&f, &framed).unwrap();
    let t = ok(&["bits", "view", s(&f)]);
    let line = t
        .lines()
        .find(|l| l.contains("Suggested row widths:"))
        .unwrap_or_default();
    assert!(
        line.contains("widths: 45 (") && line.contains(", weak)"),
        "{t}"
    );
    let frame = &bits[..45];
    std::fs::write(&f, frame.repeat(100)).unwrap();
    let t = ok(&["bits", "view", s(&f)]);
    // Fundamentals only (the multiples 90, 135 … are in the candidate table).
    assert!(t.contains("Suggested row widths: 45 (1.00)\n"), "{t}");
    assert!(t.contains("×2 of 45"), "{t}");
    std::fs::remove_dir_all(&d).ok();
}
