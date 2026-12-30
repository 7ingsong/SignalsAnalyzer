//! Tester, K-3 / K-4 / K-5: `sa classify` after the K-4 fixes. `--json` carries the new X^N
//! fields (the hump object `{carrier, method, firm}`, the band centre the line was measured
//! against, the line and sideline prominences) and the π/4 evidence; the text output is
//! stable (two runs alike but for the timings) and is exactly `ClassifyResult::report()` of
//! the same signal, which the app's Copy gives (K-5).

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use sa_analysis::classify::{self, ClassifyParams};
use sa_core::{Selection, Signal};
use serde_json::Value;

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

fn json(file: &str) -> Value {
    let out = ok(&["classify", file, "--json"]);
    serde_json::from_str(&out).unwrap_or_else(|e| panic!("{file}: {e}: {out}"))
}

struct Dir(PathBuf);

impl Dir {
    fn new(tag: &str) -> Dir {
        let d = std::env::temp_dir().join(format!("sa-k5t-cli-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        Dir(d)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// `sa gen SPEC` in process, written as a float WAV; returns the path and the signal.
fn gen_wav(d: &Path, name: &str, spec: &str) -> (String, Signal) {
    let a: Vec<&str> = spec.split_whitespace().collect();
    let s = sa_gen::GenSpec::parse_args(&a).unwrap();
    let g = sa_gen::generate(&s, &sa_gen::no_progress).unwrap();
    let path = d.join(name);
    sa_io::write_wav_file_meta(
        &path,
        &g.samples,
        g.sample_rate,
        sa_io::WavSampleFormat::Float32,
        None,
    )
    .unwrap();
    (
        path.to_str().unwrap().to_string(),
        Signal::new(g.samples, g.sample_rate, "gen"),
    )
}

fn no_timings(s: &str) -> String {
    s.lines()
        .filter(|l| !l.starts_with("Timings:"))
        .collect::<Vec<_>>()
        .join("\n")
}

const PI4: &str = "pi4-dqpsk --pulse rrc --alpha 0.35 --sr 16000 --dur 5 --freq 3000 --baud 2400 \
                   --snr 25 --seed 7";
const PI4_MP: &str = "pi4-dqpsk --pulse rrc --alpha 0.2 --sr 16000 --freq 4972 --baud 1200 \
                      --dur 5 --snr 25 --seed 26 --multipath";

/// The hump object of a clean RRC π/4-DQPSK: steep edges, firm, the carrier Br/8 from X⁴'s
/// line; the X^N centre / prominences are numbers; the top class's evidence names the line
/// pair and the hump's carrier; no QAM in the list.
#[test]
fn json_hump_object_and_pi4_evidence() {
    let d = Dir::new("pi4");
    let (f, _) = gen_wav(&d.0, "p.wav", PI4);
    let v = json(&f);
    assert_eq!(v["label"], "π/4-DQPSK", "{v:#}");
    let x = &v["tools"]["harmonics"];
    for k in ["centre", "line_db"] {
        assert!(x[k].is_number(), "{k}: {x:#}");
    }
    assert!(x["centre_clock"].is_boolean(), "{x:#}");
    let sides = x["sides_db"].as_array().expect("sides_db pair");
    assert_eq!(sides.len(), 2);
    let h = &x["hump_carrier"];
    let mut keys: Vec<&str> = h
        .as_object()
        .expect("hump_carrier object")
        .keys()
        .map(String::as_str)
        .collect();
    keys.sort_unstable();
    assert_eq!(keys, ["carrier", "firm", "method"], "{h:#}");
    assert_eq!(h["method"], "edges", "{h:#}");
    assert_eq!(h["firm"], true, "{h:#}");
    let hc = h["carrier"].as_f64().unwrap();
    assert!((hc - 3000.0).abs() <= 0.035 * 2400.0, "hump carrier {hc}");
    let line = x["carrier"].as_f64().unwrap();
    assert!(((line - 3000.0).abs() - 300.0).abs() <= 3.0, "line {line}");
    let fc = v["params"]["carrier"].as_f64().unwrap();
    assert!((fc - 3000.0).abs() <= 0.002 * 2400.0, "carrier {fc}");
    let ev: Vec<&str> = v["ranked"][0]["evidence"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e.as_str().unwrap())
        .collect();
    assert!(
        ev.iter()
            .any(|e| e.contains("4·Fc ± Br/2") && e.contains("steep edges")),
        "{ev:?}"
    );
    assert!(
        v["ranked"]
            .as_array()
            .unwrap()
            .iter()
            .all(|r| r["class"] != "qam"),
        "{v:#}"
    );
}

/// π/4-DQPSK through the generator's multipath: a guess (≤ 0.45) and, as a QPSK guess, the
/// π/4-DQPSK reading with its carrier in the evidence. A plain BPSK carries `hump_carrier`
/// too (the hump is measured for every n-Ary since K-4): on its carrier.
#[test]
fn json_pi4_multipath_reading_and_null_hump() {
    let d = Dir::new("pi4mp");
    let (f, _) = gen_wav(&d.0, "p.wav", PI4_MP);
    let v = json(&f);
    let conf = v["confidence"].as_f64().unwrap();
    assert!(conf <= 0.45 + 1e-9, "{v:#}");
    let ev = v["ranked"][0]["evidence"].to_string();
    assert!(
        ev.contains("π/4-DQPSK (carrier 497") || v["label"] == "π/4-DQPSK",
        "{ev}"
    );
    let (f, _) = gen_wav(
        &d.0,
        "b.wav",
        "bpsk --pulse rrc --sr 8000 --dur 5 --freq 1800 --baud 600 --snr 20 --seed 2",
    );
    let v = json(&f);
    assert_eq!(v["label"], "BPSK", "{v:#}");
    let x = &v["tools"]["harmonics"];
    assert!(
        x.as_object().unwrap().contains_key("hump_carrier")
            && (x["hump_carrier"].is_null()
                || (x["hump_carrier"]["carrier"].as_f64().unwrap() - 1800.0).abs() <= 0.06 * 600.0),
        "{x:#}"
    );
}

/// C4FM at 24 kHz: the JSON's MFSK-4 guess with the tones from X⁴'s line (±600 / ±1800 Hz
/// from the carrier) and the comb in the evidence.
#[test]
fn json_c4fm_guess() {
    let d = Dir::new("c4fm");
    let (f, _) = gen_wav(
        &d.0,
        "c.wav",
        "c4fm --sr 24000 --dur 6 --freq 6100 --snr 20 --seed 13",
    );
    let v = json(&f);
    assert_eq!(v["label"], "MFSK-4", "{v:#}");
    assert!(v["confidence"].as_f64().unwrap() <= 0.45 + 1e-9);
    let tones: Vec<f64> = v["params"]["tones"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t.as_f64().unwrap())
        .collect();
    assert_eq!(tones.len(), 4, "{tones:?}");
    for (t, w) in tones.iter().zip([4300.0, 5500.0, 6700.0, 7900.0]) {
        assert!((t - w).abs() <= 10.0, "{tones:?}");
    }
    let ev = v["ranked"].to_string();
    assert!(ev.contains("C4FM") || ev.contains("CPFSK"), "{ev}");
}

/// The text output is stable (two runs alike but for the timings), equals the library's
/// `report()` of the same signal (what the app's Copy gives), has the K-3 layout, and its
/// first line agrees with the JSON.
#[test]
fn text_is_stable_and_is_the_report() {
    let d = Dir::new("text");
    for (name, spec) in [
        ("p.wav", PI4),
        (
            "f.wav",
            "fsk --levels 2 --sr 8000 --dur 6 --freq 1500 --baud 100 --shift 300 --snr 15 --seed 4",
        ),
    ] {
        let (f, sig) = gen_wav(&d.0, name, spec);
        let a = ok(&["classify", &f]);
        let b = ok(&["classify", &f]);
        assert_eq!(no_timings(&a), no_timings(&b), "{spec}");
        let lib = classify::classify(
            &sig,
            &Selection::default(),
            &ClassifyParams::default(),
            &sa_dsp::no_progress,
        )
        .unwrap();
        assert_eq!(no_timings(&a), no_timings(&lib.report()), "{spec}");
        assert!(a.ends_with('\n'));
        let lines: Vec<&str> = a.lines().collect();
        assert!(lines[0].starts_with("Class: "), "{a}");
        assert!(lines[1].starts_with("Selection: ") && lines[1].contains("(auto)"));
        let pos = |p: &str| {
            lines
                .iter()
                .position(|l| l.starts_with(p))
                .unwrap_or_else(|| panic!("no {p}: {a}"))
        };
        assert!(pos("Parameters:") < pos("Ranked:"));
        assert!(pos("Ranked:") < pos("Timings:"));
        assert_eq!(pos("Timings:"), lines.len() - 1);
        let v = json(&f);
        assert_eq!(
            lines[0],
            format!(
                "Class: {} ({:.2})",
                v["label"].as_str().unwrap(),
                v["confidence"].as_f64().unwrap()
            )
        );
    }
}
