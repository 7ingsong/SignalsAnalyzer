//! Tester's O-43 CLI checks: `sa ofdm channels` on generated records with scattered pilots —
//! the JSON fields (`scattered.lattice` {carrier_step, spacing, shift, first_bin},
//! `scattered.boost_db`, `scattered.pooled`, `pilot_channel` {half, loo_db} with
//! `--equalised` only), the text lines (`Scattered pilot pattern: …`, the pilot channel
//! line), a negative shift, the pooled search, the `--bin --equalised` constellation of a
//! pilot carrier without its pilot cells, and a record without scattered pilots (no fields).
//!
//! The real records (ANgazu's HF modem record and its segments) are checked by the
//! `#[ignore]` tests: set `SA_TEST_HFDVL` to the record and / or `SA_TEST_HFDVL_SEGS` to the
//! segments (separated like `PATH`) and run with `--ignored`. On every one the pattern must
//! be found with all 36 pilot carriers of the modem (3 sets × 12), every reported carrier
//! must sit on the lattice at its phase, and the equalised
//! constellation of a pilot carrier must leave out its pilot cells.

use std::path::{Path, PathBuf};
use std::process::Command;

use sa_dsp::fir::C64;

fn sa(args: &[&str]) -> String {
    let o = Command::new(env!("CARGO_BIN_EXE_sa"))
        .args(args)
        .stdin(std::process::Stdio::null())
        .output()
        .expect("failed to run sa");
    assert!(
        o.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    String::from_utf8(o.stdout).unwrap()
}

fn json(args: &[&str]) -> serde_json::Value {
    serde_json::from_str(&sa(args)).unwrap()
}

/// Scattered pilots on cells `(b, k)` with `(b − b0) ≡ 0 (mod step)` and
/// `(b − b0 − shift·k) ≡ 0 (mod step·cycle)`, bins `lo..=hi`; `bias` added to the data
/// symbol after each pilot symbol (the per-carrier test then fails: the pooled search).
struct Lat {
    step: i64,
    cycle: i64,
    shift: i64,
    b0: i64,
    lo: i64,
    hi: i64,
    bias: f64,
}

impl Lat {
    fn is_pilot(&self, b: i64, k: usize) -> bool {
        (self.lo..=self.hi).contains(&b)
            && (b - self.b0).rem_euclid(self.step) == 0
            && (b - self.b0 - self.shift * k as i64).rem_euclid(self.step * self.cycle) == 0
    }
}

/// The HF-modem-like record (73 QPSK channels on bins 9…81, fixed pilot on bin 81, no
/// preamble, 400 symbols) with the scattered pilots of `lat` (none: no scattered pilots),
/// 25 dB, written as a float WAV in `dir`.
fn record(dir: &Path, name: &str, lat: Option<&Lat>) -> PathBuf {
    let mut p = sa_gen::OfdmParams::hf_modem_like(9600.0);
    p.burst = None;
    p.scattered.clear();
    p.symbols = 400;
    p.amp = 0.2;
    p.seed = 7;
    let mut data = sa_gen::ofdm_data(&p);
    if let Some(l) = lat {
        for (k, row) in data.iter_mut().enumerate() {
            for (c, v) in row.iter_mut().enumerate() {
                let b = 9 + c as i64;
                if p.pilots.contains(&c) {
                    continue;
                }
                if l.is_pilot(b, k) {
                    *v = C64::new(1.0, 0.0);
                } else if k > 0 && l.is_pilot(b, k - 1) {
                    *v += C64::new(l.bias, 0.0);
                }
            }
        }
    }
    let x = sa_gen::add_awgn(&sa_gen::ofdm_with_data(&p, &data), 25.0, 3);
    let f = dir.join(name);
    sa_io::write_wav_file(&f, &x, 9600.0, sa_io::WavSampleFormat::Float32).unwrap();
    f
}

fn tmp(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("sa-m6x-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

const GRID: [&str; 10] = [
    "--lu", "256", "--lg", "64", "--ls", "320", "--timing", "64", "--offset", "0",
];

fn channels(f: &str, extra: &[&str]) -> Vec<String> {
    let mut a: Vec<String> = ["ofdm", "channels", f]
        .iter()
        .map(|s| s.to_string())
        .collect();
    a.extend(GRID.iter().map(|s| s.to_string()));
    a.extend(extra.iter().map(|s| s.to_string()));
    a
}

fn run_json(f: &str, extra: &[&str]) -> serde_json::Value {
    let a = channels(f, extra);
    json(&a.iter().map(String::as_str).collect::<Vec<_>>())
}

fn run_text(f: &str, extra: &[&str]) -> String {
    let a = channels(f, extra);
    sa(&a.iter().map(String::as_str).collect::<Vec<_>>())
}

/// The phase of bin `b` in a JSON lattice (`k` in 0…cycle−1 with a pilot of `b`).
fn lattice_phase(l: &serde_json::Value, cycle: i64, b: i64) -> Option<i64> {
    let g = l["carrier_step"].as_i64().unwrap();
    let d = l["spacing"].as_i64().unwrap();
    let s = l["shift"].as_i64().unwrap();
    let f = l["first_bin"].as_i64().unwrap();
    if (b - f).rem_euclid(g) != 0 {
        return None;
    }
    (0..cycle).find(|&k| (b - f - s * k).rem_euclid(d) == 0)
}

/// Every reported carrier sits on the reported lattice at its phase; returns the carriers.
fn carriers_on_lattice(tag: &str, v: &serde_json::Value) -> Vec<(i64, i64)> {
    let s = &v["scattered"];
    let cycle = s["cycle"].as_i64().unwrap();
    let l = &s["lattice"];
    assert!(l.is_object(), "{tag}: no lattice: {s}");
    let carriers: Vec<(i64, i64)> = s["carriers"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| (c[0].as_i64().unwrap(), c[1].as_i64().unwrap()))
        .collect();
    for &(b, ph) in &carriers {
        assert_eq!(
            lattice_phase(l, cycle, b),
            Some(ph),
            "{tag}: carrier {b} phase {ph} off the lattice {l}"
        );
    }
    carriers
}

/// `--bin b --equalised` on a pilot carrier: the constellation has one point per data
/// symbol (`nsym` less the carrier's pilot symbols; the JSON keeps at most 2000 points).
fn check_equalised_bin(tag: &str, f: &str, extra: &[&str], b: i64, phase: i64, cycle: i64) {
    let mut a: Vec<&str> = extra.to_vec();
    let bs = b.to_string();
    a.extend(["--bin", bs.as_str(), "--equalised", "--json"]);
    let v = run_json_any(f, &a);
    let nsym = v["nsym"].as_u64().unwrap() as i64;
    let pilots = (0..nsym).filter(|k| k % cycle == phase).count() as i64;
    let c = &v["constellation"];
    assert_eq!(c["equalised"], true, "{tag}: {c}");
    let n = c["points"].as_array().unwrap().len() as i64;
    assert_eq!(n, (nsym - pilots).min(2000), "{tag}: bin {b}, nsym {nsym}");
}

/// `extra` may carry its own grid (real records): `GRID` only when it does not.
fn run_json_any(f: &str, extra: &[&str]) -> serde_json::Value {
    if extra.contains(&"--lu") {
        let mut a = vec!["ofdm", "channels", f];
        a.extend_from_slice(extra);
        json(&a)
    } else {
        run_json(f, extra)
    }
}

#[test]
fn channels_json_and_text_report_the_lattice() {
    let dir = tmp("json");
    let hf = Lat {
        step: 2,
        cycle: 3,
        shift: 2,
        b0: 9,
        lo: 9,
        hi: 79,
        bias: 0.0,
    };
    let f = record(&dir, "hf.wav", Some(&hf));
    let fs = f.to_str().unwrap();
    let v = run_json(fs, &["--equalised", "--json"]);
    let s = &v["scattered"];
    assert_eq!(s["cycle"], 3, "{s}");
    assert_eq!(
        s["lattice"],
        serde_json::json!({"carrier_step": 2, "spacing": 6, "shift": 2, "first_bin": 9}),
        "{s}"
    );
    assert_eq!(s["pooled"], false, "{s}");
    assert!(s["boost_db"].as_f64().unwrap().abs() < 0.5, "{s}");
    let carriers = carriers_on_lattice("hf", &v);
    assert_eq!(carriers.len(), 36, "{carriers:?}");
    let pc = &v["pilot_channel"];
    assert!(pc["half"].is_u64(), "{pc}");
    assert!(pc["loo_db"].as_f64().is_some_and(f64::is_finite), "{pc}");
    assert!(
        v["evm"]["equalised_db"].as_f64().unwrap() < -20.0,
        "{}",
        v["evm"]
    );
    // Without --equalised: no pilot channel in the JSON.
    let v2 = run_json(fs, &["--json"]);
    assert!(v2.get("pilot_channel").is_none(), "{}", v2["pilot_channel"]);
    assert_eq!(v2["scattered"]["lattice"], s["lattice"]);
    // Text.
    let t = run_text(fs, &["--equalised"]);
    assert!(
        t.contains(
            "Scattered pilot pattern: every 6 bins, shift +2 bins per symbol, cycle 3 symbols \
             (pilot carriers every 2 bins; symbol 0 from bin 9), 36 carriers (bins 9…79), pilots "
        ),
        "{t}"
    );
    assert!(!t.contains("found by the pooled lattice search"), "{t}");
    assert!(
        t.contains("Equalised with the scattered pilots' channel estimate (O-43): pilot values averaged over ±"),
        "{t}"
    );
    let t2 = run_text(fs, &[]);
    assert!(!t2.contains("channel estimate (O-43)"), "{t2}");
    // A pilot carrier's equalised constellation: data symbols only.
    check_equalised_bin("hf", fs, &[], 11, 1, 3);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn channels_negative_shift_pooled_and_none() {
    let dir = tmp("var");
    // Pilots every 3 bins, −3 bins per symbol, cycle 3, from bin 11, pooled search.
    let l = Lat {
        step: 3,
        cycle: 3,
        shift: -3,
        b0: 11,
        lo: 9,
        hi: 80,
        bias: 1.3,
    };
    let f = record(&dir, "neg.wav", Some(&l));
    let fs = f.to_str().unwrap();
    let v = run_json(fs, &["--equalised", "--json"]);
    let s = &v["scattered"];
    assert_eq!(s["pooled"], true, "{s}");
    assert_eq!(s["lattice"]["shift"], -3, "{s}");
    assert_eq!(s["lattice"]["spacing"], 9, "{s}");
    assert_eq!(s["lattice"]["carrier_step"], 3, "{s}");
    let carriers = carriers_on_lattice("neg", &v);
    assert!(carriers.len() >= 20, "{carriers:?}");
    assert!(
        v["pilot_channel"]["half"].is_u64(),
        "{}",
        v["pilot_channel"]
    );
    let t = run_text(fs, &[]);
    assert!(
        t.contains(
            "Scattered pilot pattern: every 9 bins, shift -3 bins per symbol, cycle 3 symbols"
        ),
        "{t}"
    );
    assert!(t.contains(", found by the pooled lattice search"), "{t}");
    // No scattered pilots: null, no pilot channel, no pattern line.
    let f = record(&dir, "none.wav", None);
    let fs = f.to_str().unwrap();
    let v = run_json(fs, &["--equalised", "--json"]);
    assert!(v["scattered"].is_null(), "{}", v["scattered"]);
    assert!(v.get("pilot_channel").is_none(), "{}", v["pilot_channel"]);
    let t = run_text(fs, &["--equalised"]);
    assert!(!t.contains("Scattered pilot pattern"), "{t}");
    assert!(!t.contains("channel estimate (O-43)"), "{t}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// The record, or a segment: the pattern found (cycle 3, every 6 bins, ±2 per symbol, pilot
/// carriers every 2 bins), every carrier on the lattice, the pilot channel reported, the
/// equalised constellation of a pilot carrier in the middle without its pilot cells, and
/// the text line.
fn check_real(tag: &str, f: &str, extra: &[&str]) {
    let mut a = extra.to_vec();
    a.extend(["--equalised", "--json"]);
    let v = run_json_any(f, &a);
    let s = &v["scattered"];
    assert_eq!(s["cycle"], 3, "{tag}: {s}");
    assert_eq!(s["lattice"]["carrier_step"], 2, "{tag}: {s}");
    assert_eq!(s["lattice"]["spacing"], 6, "{tag}: {s}");
    assert_eq!(
        s["lattice"]["shift"].as_i64().unwrap().abs(),
        2,
        "{tag}: {s}"
    );
    let carriers = carriers_on_lattice(tag, &v);
    // The modem document: 3 sets × 12 = 36 pilot carriers, every other bin, none missing
    // inside the span (on the record two in-span carriers, contrast 0.19 and 0.15, fell
    // under the 0.2 marking floor of ac6e425).
    let bins: Vec<i64> = carriers.iter().map(|c| c.0).collect();
    let missing: Vec<i64> = (bins[0]..=bins[bins.len() - 1])
        .step_by(2)
        .filter(|b| !bins.contains(b))
        .collect();
    assert!(
        carriers.len() == 36 && missing.is_empty(),
        "{tag}: {} carriers, missing in the span {missing:?}",
        carriers.len()
    );
    assert!(
        v["pilot_channel"]["half"].is_u64(),
        "{tag}: {}",
        v["pilot_channel"]
    );
    eprintln!(
        "{tag}: {} carriers, pooled {}, boost {:.2} dB, pilot channel {}, EVM {}",
        carriers.len(),
        s["pooled"],
        s["boost_db"].as_f64().unwrap(),
        v["pilot_channel"],
        v["evm"]
    );
    let (b, ph) = carriers[carriers.len() / 2];
    check_equalised_bin(tag, f, extra, b, ph, 3);
    let mut a = vec!["ofdm", "channels", f];
    a.extend_from_slice(extra);
    let t = sa(&a);
    assert!(
        t.contains("Scattered pilot pattern: every 6 bins, shift "),
        "{tag}: {t}"
    );
}

#[test]
#[ignore = "needs the HFDVL recording: SA_TEST_HFDVL=<path>"]
fn real_record_pattern_and_equalised_box() {
    let Ok(path) = std::env::var("SA_TEST_HFDVL") else {
        eprintln!("SA_TEST_HFDVL not set: skipped");
        return;
    };
    check_real(
        "record",
        &path,
        &["--t", "14.5:24.0", "--lu", "256", "--lg", "64"],
    );
}

#[test]
#[ignore = "needs the HFDVL segments: SA_TEST_HFDVL_SEGS=<paths>"]
fn real_segments_pattern_and_equalised_box() {
    let Some(paths) = std::env::var_os("SA_TEST_HFDVL_SEGS") else {
        eprintln!("SA_TEST_HFDVL_SEGS not set: skipped");
        return;
    };
    let mut n = 0;
    for p in std::env::split_paths(&paths) {
        let path = p.to_str().unwrap();
        check_real(
            &format!("segment {n}"),
            path,
            &["--lu", "256", "--lg", "64"],
        );
        n += 1;
    }
    assert!(n > 0, "no segment in SA_TEST_HFDVL_SEGS");
}
