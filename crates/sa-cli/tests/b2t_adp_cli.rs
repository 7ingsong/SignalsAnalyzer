//! Tester B-2: `sa measure adp` output (text lines `bursts:`, `strongest periodicity:`,
//! `[kind] note`; JSON keys `kind` / `periodicity` / `activity`; CSV with `kind` as the last
//! column), parity with the library call, `--br-range`, and graceful failures. Signals are
//! generated with `sa-gen` with known parameters and written as float WAV.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use sa_analysis::measure::{self, AdpParams, AdpResult, LineKind};
use sa_core::{Samples, Selection, Signal};
use sa_io::{ChannelSelection, WavFile, WavSampleFormat, write_wav_file};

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

struct Dir(PathBuf);

impl Dir {
    fn new(tag: &str) -> Dir {
        let d = std::env::temp_dir().join(format!("sa-b2t-cli-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        Dir(d)
    }
    fn file(&self, name: &str) -> String {
        self.0.join(name).to_str().unwrap().to_string()
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn write(path: &str, x: &Samples, sr: f64) {
    write_wav_file(path, x, sr, WavSampleFormat::Float32).unwrap();
}

/// The library result on the file as the CLI loads it.
fn lib_adp(path: &str, band: Option<(f64, f64)>, params: &AdpParams) -> AdpResult {
    let sig: Signal = WavFile::open(Path::new(path))
        .unwrap()
        .read_signal(ChannelSelection::Single(0))
        .unwrap();
    let sel = match band {
        Some((lo, hi)) => Selection::default().with_freq(lo, hi),
        None => Selection::default(),
    };
    measure::adp(&sig, &sel, params, &sa_dsp::no_progress).unwrap()
}

fn gate(x: &Samples, sr: f64, period_s: f64, on_s: f64) -> Samples {
    let v = x.as_real().unwrap();
    v.iter()
        .enumerate()
        .map(|(i, &s)| {
            let t = (i as f64 / sr) % period_s;
            let w = if t >= on_s {
                0.0
            } else {
                (t / 2e-4).min((on_s - t) / 2e-4).min(1.0)
            };
            (f64::from(s) * w) as f32
        })
        .collect::<Vec<f32>>()
        .into()
}

fn qpsk(sr: f64, fc: f64, br: f64, secs: f64, seed: u64) -> Samples {
    sa_gen::shaped(&sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Qpsk,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: sr,
        carrier: fc,
        baud: br,
        len: (secs * sr) as usize,
        amp: 0.3,
        complex: false,
        seed,
    })
}

/// Pulse train: 1 ms pulses of a 1500 Hz tone at PRF 150 Hz, 8 s at 11025 Hz, 20 dB.
fn pulse_train(path: &str) -> f64 {
    let sr = 11025.0;
    let tone = sa_gen::tone(sr, (8.0 * sr) as usize, 1500.0, 0.5, 0.0);
    write(
        path,
        &sa_gen::add_awgn(&gate(&tone, sr, 1.0 / 150.0, 1e-3), 20.0, 41),
        sr,
    );
    150.0
}

fn keys(v: &serde_json::Value) -> Vec<String> {
    let mut k: Vec<String> = v.as_object().unwrap().keys().cloned().collect();
    k.sort();
    k
}

const CANDIDATE_KEYS: [&str; 8] = [
    "both",
    "br",
    "detector",
    "kind",
    "prominence_db",
    "score_db",
    "snr_db",
    "uncertainty",
];

const KIND_JSON: [&str; 5] = ["Clock", "BurstFrame", "PulseTrain", "MainsHum", "ToneBeat"];

/// A clean QPSK: `ADP: Br = …` with the true Br, no `bursts:` and no `strongest periodicity:`
/// lines; JSON `periodicity` and `activity` are null; text, JSON and CSV agree with the library.
#[test]
fn clean_qpsk_text_json_csv_and_library_parity() {
    let d = Dir::new("qpsk");
    let f = d.file("q.wav");
    let sr = 8000.0;
    write(
        &f,
        &sa_gen::add_awgn(&qpsk(sr, 1800.0, 1200.0, 4.0, 3), 20.0, 4),
        sr,
    );
    let r = lib_adp(&f, Some((1000.0, 2600.0)), &AdpParams::default());
    let b = r.best.expect("library finds the clock");
    assert!((b.br / 1200.0 - 1.0).abs() < 1e-4, "{}", b.br);
    assert!(r.confidence >= 0.8, "{}", r.confidence);

    let text = ok(&["measure", "adp", &f, "--f", "1000:2600"]);
    let first = text.lines().next().unwrap();
    assert!(
        first.starts_with(&format!("ADP: Br = {:.6} Bd", b.br)),
        "{text}"
    );
    assert!(
        first.contains(&format!("confidence {:.2}", r.confidence)),
        "{text}"
    );
    assert!(!text.contains("strongest periodicity:"), "{text}");
    assert!(!text.contains("bursts:"), "{text}");
    assert!(!text.contains("no clock found"), "{text}");
    // One candidate line per library candidate, a `[kind] note` line for each flagged one.
    let cand_lines = text
        .lines()
        .filter(|l| {
            l.trim_start()
                .split('.')
                .next()
                .is_some_and(|n| n.parse::<usize>().is_ok())
        })
        .count();
    assert_eq!(cand_lines, r.candidates.len(), "{text}");
    let flagged = r
        .candidates
        .iter()
        .filter(|c| c.kind != LineKind::Clock)
        .count();
    assert_eq!(text.matches("     [").count(), flagged, "{text}");

    // JSON: byte-identical to the library result serialised.
    let json = ok(&["measure", "adp", &f, "--f", "1000:2600", "--json"]);
    assert_eq!(
        json.trim_end(),
        serde_json::to_string_pretty(&r).unwrap(),
        "CLI JSON = library"
    );
    let v: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert!(v["periodicity"].is_null() && v["activity"].is_null(), "{v}");
    assert_eq!(keys(&v["best"]), CANDIDATE_KEYS);
    assert_eq!(v["best"]["kind"], "Clock");
    for c in v["candidates"].as_array().unwrap() {
        assert_eq!(keys(c), CANDIDATE_KEYS);
        assert!(KIND_JSON.contains(&c["kind"].as_str().unwrap()), "{c}");
    }
    // `--format json` is the same document.
    assert_eq!(
        ok(&["measure", "adp", &f, "--f", "1000:2600", "--format", "json"]),
        json
    );

    // CSV: the library's table, kind the last column.
    let csv = ok(&["measure", "adp", &f, "--f", "1000:2600", "--format", "csv"]);
    assert_eq!(csv, sa_analysis::export::adp_table(&r).to_csv());
    let t = sa_analysis::export::Table::from_csv(&csv).unwrap();
    assert_eq!(
        t.header,
        [
            "rank",
            "br_bd",
            "score_db",
            "prominence_db",
            "snr_db",
            "uncertainty_bd",
            "detector",
            "both_detectors",
            "best",
            "confidence",
            "kind"
        ]
    );
    assert_eq!(t.rows.len(), r.candidates.len());
    assert_eq!(t.get(0, "kind"), Some("clock"));
    let best_rows: Vec<usize> = (0..t.rows.len())
        .filter(|&i| t.get(i, "best") != Some("") && t.get(i, "confidence") != Some(""))
        .collect();
    assert_eq!(best_rows, [0], "{csv}");
    assert!((t.num(0, "br_bd").unwrap() / 1200.0 - 1.0).abs() < 1e-4);
    assert!((t.num(0, "confidence").unwrap() - r.confidence).abs() < 1e-9);
    for (i, c) in r.candidates.iter().enumerate() {
        assert_eq!(t.get(i, "kind"), Some(c.kind.name()), "{csv}");
    }
}

/// A pulse train: `ADP: no clock found`, `strongest periodicity:` with the PRF and the pulse
/// train note, a `bursts:` line with the duty and pulse length, `[pulse train PRF]` on the
/// flagged candidates; exit status 0. JSON: `best` null, `periodicity.kind` = `PulseTrain`,
/// `activity` with its 4 keys. CSV: no `best` row, kinds as in the library.
#[test]
fn pulse_train_no_clock_lines() {
    let d = Dir::new("pulse");
    let f = d.file("p.wav");
    let prf = pulse_train(&f);
    let r = lib_adp(&f, None, &AdpParams::default());
    assert!(r.best.is_none(), "library: no clock");
    let p = r.periodicity.expect("library: a periodicity");
    assert_eq!(p.kind, LineKind::PulseTrain);
    let k = (p.br / prf).round().max(1.0);
    assert!((p.br / (k * prf) - 1.0).abs() < 1e-3, "{}", p.br);

    let text = ok(&["measure", "adp", &f]);
    println!("{text}");
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines[0], "ADP: no clock found (enter Br manually)");
    let sp = lines
        .iter()
        .find(|l| l.trim_start().starts_with("strongest periodicity:"))
        .unwrap_or_else(|| panic!("{text}"));
    assert!(sp.contains(&format!("{:.6} Hz", p.br)), "{sp}");
    assert!(
        sp.contains(&format!("period {:.3} ms", 1000.0 / p.br)),
        "{sp}"
    );
    assert!(
        sp.ends_with("probably the PRF of a pulse train, not Br"),
        "{sp}"
    );
    let act = r.activity.as_ref().expect("library: activity");
    // Ground truth: 1 ms pulses every 1/150 s → duty 0.15. The on/off blocks are
    // max(1 ms, 10/B) = 1.81 ms here, so a pulse spans up to 2 blocks: measured 3.6 ms and
    // 38 % (a coarse read-out); still under the 5 ms of a pulse and off most of the time.
    assert!(act.duty > 0.1 && act.duty < 0.5, "duty {}", act.duty);
    assert!(
        act.median_on_s >= 0.9e-3 && act.median_on_s < 5e-3,
        "pulse {}",
        act.median_on_s
    );
    assert!(
        (act.runs as f64 / (8.0 * prf) - 1.0).abs() < 0.05,
        "runs {}",
        act.runs
    );
    let bl = lines
        .iter()
        .find(|l| l.trim_start().starts_with("bursts:"))
        .unwrap_or_else(|| panic!("{text}"));
    assert!(
        bl.contains(&format!("on {:.0} % of the time", 100.0 * act.duty)),
        "{bl}"
    );
    assert!(
        bl.contains(&format!("typical burst {:.1} ms", 1000.0 * act.median_on_s)),
        "{bl}"
    );
    assert!(bl.contains(&format!("({} on-runs", act.runs)), "{bl}");
    for c in &r.candidates {
        if c.kind == LineKind::PulseTrain {
            assert!(
                text.contains("     [pulse train PRF] probably the PRF of a pulse train, not Br"),
                "{text}"
            );
        }
    }

    let json = ok(&["measure", "adp", &f, "--json"]);
    assert_eq!(json.trim_end(), serde_json::to_string_pretty(&r).unwrap());
    let v: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert!(v["best"].is_null(), "{v}");
    assert_eq!(v["confidence"], 0.0);
    assert_eq!(v["periodicity"]["kind"], "PulseTrain");
    assert_eq!(keys(&v["periodicity"]), CANDIDATE_KEYS);
    assert_eq!(
        keys(&v["activity"]),
        ["contrast_db", "duty", "median_on_s", "runs"]
    );
    assert_eq!(v["activity"]["runs"].as_u64().unwrap() as usize, act.runs);

    let csv = ok(&["measure", "adp", &f, "--format", "csv"]);
    assert_eq!(csv, sa_analysis::export::adp_table(&r).to_csv());
    let t = sa_analysis::export::Table::from_csv(&csv).unwrap();
    assert_eq!(t.header.last().map(String::as_str), Some("kind"));
    for i in 0..t.rows.len() {
        assert_eq!(t.get(i, "confidence"), Some(""), "{csv}");
        assert_ne!(t.get(i, "best"), Some("yes"), "{csv}");
    }
    assert!(
        (0..t.rows.len()).any(|i| t.get(i, "kind") == Some("pulse train PRF")),
        "{csv}"
    );
}

/// Bursty QPSK (1200 Bd, 300 ms every 500 ms): the clock with a `bursts:` line (60 % on,
/// ≈ 300 ms bursts). Library parity of the JSON.
#[test]
fn bursty_qpsk_bursts_line() {
    let d = Dir::new("bursty");
    let f = d.file("b.wav");
    let sr = 8000.0;
    let x = gate(&qpsk(sr, 1800.0, 1200.0, 10.0, 31), sr, 0.5, 0.3);
    write(&f, &sa_gen::add_awgn(&x, 25.0, 32), sr);
    let r = lib_adp(&f, Some((1000.0, 2600.0)), &AdpParams::default());
    let text = ok(&["measure", "adp", &f, "--f", "1000:2600"]);
    println!("{text}");
    let b = r.best.expect("clock inside the bursts");
    assert!((b.br / 1200.0 - 1.0).abs() < 1e-4, "{text}");
    assert!(
        text.starts_with(&format!("ADP: Br = {:.6} Bd", b.br)),
        "{text}"
    );
    let act = r.activity.as_ref().expect("bursty");
    assert!((act.duty - 0.6).abs() < 0.05, "duty {}", act.duty);
    assert!((act.median_on_s - 0.3).abs() < 0.02, "{}", act.median_on_s);
    assert!(
        text.contains(&format!(
            "  bursts: on {:.0} % of the time, typical burst {:.1} ms",
            100.0 * act.duty,
            1000.0 * act.median_on_s
        )),
        "{text}"
    );
    let json = ok(&["measure", "adp", &f, "--f", "1000:2600", "--json"]);
    assert_eq!(json.trim_end(), serde_json::to_string_pretty(&r).unwrap());
}

/// Mains hum on noise: the 50 Hz line is listed with `[mains hum] probably mains hum, not Br`
/// and is never the Br line.
#[test]
fn mains_hum_note_in_text_and_csv() {
    let d = Dir::new("hum");
    let f = d.file("h.wav");
    let sr = 8000.0;
    let n = sa_gen::white_noise((20.0 * sr) as usize, 0.1, false, 51);
    let v = n.as_real().unwrap();
    let x: Vec<f32> = v
        .iter()
        .enumerate()
        .map(|(i, &s)| {
            let t = i as f64 / sr;
            (f64::from(s) * (1.0 + 0.2 * (std::f64::consts::TAU * 50.0 * t).cos())) as f32
        })
        .collect();
    write(&f, &Samples::from(x), sr);
    let text = ok(&["measure", "adp", &f, "--f", "300:3300"]);
    println!("{text}");
    assert!(
        text.contains("     [mains hum] probably mains hum, not Br"),
        "{text}"
    );
    assert!(!text.starts_with("ADP: Br = 50.0"), "{text}");
    let csv = ok(&["measure", "adp", &f, "--f", "300:3300", "--format", "csv"]);
    let t = sa_analysis::export::Table::from_csv(&csv).unwrap();
    let hum: Vec<usize> = (0..t.rows.len())
        .filter(|&i| (t.num(i, "br_bd").unwrap() / 50.0 - 1.0).abs() < 5e-3)
        .collect();
    assert!(!hum.is_empty(), "{csv}");
    for i in hum {
        assert_eq!(t.get(i, "kind"), Some("mains hum"), "{csv}");
        assert_ne!(t.get(i, "best"), Some("yes"), "{csv}");
    }
}

/// `--br-range` around the PRF of the pulse train: the user asserts the rate is there, the
/// PRF is the result as a clock; every candidate lies in the range; the reversed range
/// `HI:LO` is the same; a range above the band fails with exit 1.
#[test]
fn br_range_on_the_cli() {
    let d = Dir::new("range");
    let f = d.file("p.wav");
    let prf = pulse_train(&f);
    let p = AdpParams {
        min_br: Some(100.0),
        max_br: Some(200.0),
        ..AdpParams::default()
    };
    let r = lib_adp(&f, None, &p);
    let b = r.best.expect("the PRF in the user range");
    assert!((b.br / prf - 1.0).abs() < 1e-3, "{}", b.br);
    let json = ok(&["measure", "adp", &f, "--br-range", "100:200", "--json"]);
    assert_eq!(json.trim_end(), serde_json::to_string_pretty(&r).unwrap());
    let rev = ok(&["measure", "adp", &f, "--br-range", "200:100", "--json"]);
    assert_eq!(rev, json, "LO:HI order does not matter");
    let v: serde_json::Value = serde_json::from_str(&json).unwrap();
    for c in v["candidates"].as_array().unwrap() {
        let br = c["br"].as_f64().unwrap();
        assert!((99.0..=201.0).contains(&br), "{br}");
    }
    let o = sa(&["measure", "adp", &f, "--br-range", "9000:9500"]);
    assert!(!o.status.success(), "a range above Nyquist is an error");
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(err.contains("ADP"), "{err}");
    assert!(!err.contains("panicked"), "{err}");
}

/// Edge cases through the CLI: a silent file and a white-noise file give `no clock found` with
/// exit 0; a file too short fails with exit 1 and a message; a file with NaN samples does not
/// panic; the source file is not modified.
#[test]
fn edge_files_fail_gracefully() {
    let d = Dir::new("edge");
    let sr = 8000.0;
    let silent = d.file("silent.wav");
    write(&silent, &Samples::from(vec![0.0f32; 40_000]), sr);
    let before = std::fs::read(&silent).unwrap();
    let text = ok(&["measure", "adp", &silent]);
    assert!(text.starts_with("ADP: no clock found"), "{text}");
    assert!(!text.contains("bursts:"), "{text}");
    assert_eq!(std::fs::read(&silent).unwrap(), before, "source unchanged");
    let v: serde_json::Value =
        serde_json::from_str(&ok(&["measure", "adp", &silent, "--json"])).unwrap();
    assert!(v["best"].is_null() && v["candidates"].as_array().unwrap().is_empty());

    let noise = d.file("noise.wav");
    write(&noise, &sa_gen::white_noise(80_000, 0.1, false, 9), sr);
    let text = ok(&["measure", "adp", &noise]);
    assert!(text.starts_with("ADP: no clock found"), "{text}");

    let short = d.file("short.wav");
    write(&short, &sa_gen::white_noise(200, 0.1, false, 9), sr);
    let o = sa(&["measure", "adp", &short, "--json"]);
    assert!(!o.status.success());
    assert!(o.stdout.is_empty());
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(err.contains("too short"), "{err}");

    let nan = d.file("nan.wav");
    let mut x: Vec<f32> = qpsk(sr, 1800.0, 1200.0, 3.0, 5).as_real().unwrap().to_vec();
    for i in (0..x.len()).step_by(997) {
        x[i] = f32::NAN;
    }
    write(&nan, &Samples::from(x), sr);
    let o = sa(&["measure", "adp", &nan, "--f", "1000:2600", "--json"]);
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(!err.contains("panicked"), "NaN samples: {err}");
    if o.status.success() {
        let s = String::from_utf8_lossy(&o.stdout);
        let v: serde_json::Value = serde_json::from_str(&s).unwrap_or_else(|e| panic!("{e}: {s}"));
        if let Some(c) = v["confidence"].as_f64() {
            assert!((0.0..=1.0).contains(&c), "{s}");
        }
    }
}
