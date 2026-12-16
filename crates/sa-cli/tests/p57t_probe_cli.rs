//! Tester: `sa demod … --eq --probe FILE`, `--learn-probe A:B --save-probe FILE` (P-57,
//! P-59, P-60) — malformed, oversized and non-finite probe files fail cleanly (no panic, no
//! hang), the source record is never overwritten, a probe file on a tiny scale is brought
//! back to unit power, and the CLI's figures are the library's for the same parameters
//! (the PhasePlane window's path, see `sa-app` `pp57_tests`).

use std::process::Command;
use std::time::{Duration, Instant};

use sa_analysis::phaseplane::probe::{S4285_FRAME, s4285_known};
use sa_analysis::phaseplane::{
    self, ConstellationKind, DemodParams, EqParams, EqTraining, ProbeSymbols,
};

const SR: f64 = 8000.0;
const BR: f64 = 2400.0;

fn run(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_sa"))
        .args(args)
        .output()
        .expect("failed to run sa")
}

fn tmp(tag: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("sa-p57t-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn rng(seed: u64) -> impl FnMut() -> u64 {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    }
}

/// `frames` STANAG 4285 frames through `[1, 0.5∠1.2, 0.3∠−2.5]` at 20 dB, 8 kHz real
/// (f32 WAV, so the file holds exactly the samples returned).
fn s4285(d: &std::path::Path, frames: usize) -> (std::path::PathBuf, sa_core::Signal) {
    let mut r = rng(11);
    let known = s4285_known();
    let mut pts = Vec::new();
    for _ in 0..frames {
        let mut f: Vec<u32> = (0..S4285_FRAME).map(|_| (r() % 8) as u32).collect();
        for &(k, v) in &known {
            f[k] = u32::from(v);
        }
        pts.extend(f.iter().map(|&i| sa_gen::Constellation::Psk8.point(i)));
    }
    let p = sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Psk8,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: 1800.0,
        baud: BR,
        len: (pts.len() as f64 * SR / BR) as usize,
        amp: 0.3,
        complex: false,
        seed: 3,
    };
    let x = sa_gen::shaped_with(
        &p,
        &sa_gen::ShapedExtra {
            symbols: Some(pts),
            channel: vec![
                (0.0, (1.0, 0.0)),
                (1.0, (0.5 * 1.2f64.cos(), 0.5 * 1.2f64.sin())),
                (2.0, (0.3 * (-2.5f64).cos(), 0.3 * (-2.5f64).sin())),
            ],
            ..sa_gen::ShapedExtra::default()
        },
    );
    let y = sa_gen::add_awgn(&x, 20.0, 7);
    let f = d.join("s4285.wav");
    sa_io::write_wav_file(&f, &y, SR, sa_io::WavSampleFormat::Float32).unwrap();
    (f, sa_core::Signal::new(y, SR, "s4285"))
}

fn base(f: &str) -> Vec<&str> {
    vec![
        "demod", "psk", f, "--fc", "1800", "--br", "2400", "--n-ary", "8", "--eq",
    ]
}

/// The library's parameters for `base` (what the PhasePlane window demodulates with:
/// RRC 0.35, PLL medium, AFC on, 11 taps).
fn lib_params(training: EqTraining) -> DemodParams {
    DemodParams {
        carrier: 1800.0,
        br: BR,
        n_ary: 8,
        kind: ConstellationKind::Psk,
        trajectory_symbols: 0,
        eq: EqParams {
            enabled: true,
            training,
            ..EqParams::default()
        },
        ..DemodParams::default()
    }
}

/// `n` probe entries, `f(k)` each (raw JSON text).
fn entries(n: usize, f: impl Fn(usize) -> String) -> String {
    (0..n).map(f).collect::<Vec<_>>().join(", ")
}

/// P-59 / P-60: every malformed probe file is refused with a message naming the problem —
/// never a panic, never a hang (a 100 000-symbol file is refused at once).
#[test]
fn malformed_probe_files_fail_cleanly() {
    let d = tmp("bad");
    let (f, _) = s4285(&d, 3);
    let f = f.to_str().unwrap();
    let pt = |k: usize| format!("[{}, 0]", if k.is_multiple_of(3) { 1 } else { -1 });
    let cases: Vec<(&str, String, &str)> = vec![
        ("empty", String::new(), "expected s4285 or a JSON probe"),
        (
            "text",
            "not a probe".into(),
            "expected s4285 or a JSON probe",
        ),
        (
            "truncated",
            format!("{{\"symbols\": [{}", entries(40, pt)),
            "expected s4285 or a JSON probe",
        ),
        (
            "no symbols",
            "{\"name\": \"x\"}".into(),
            "expected s4285 or a JSON probe",
        ),
        (
            "bare array",
            format!("[{}]", entries(40, pt)),
            "expected s4285 or a JSON probe",
        ),
        (
            "one component",
            format!("{{\"symbols\": [{}]}}", entries(40, |_| "[1]".into())),
            "expected s4285 or a JSON probe",
        ),
        (
            "three components",
            format!("{{\"symbols\": [{}]}}", entries(40, |_| "[1, 0, 0]".into())),
            "expected s4285 or a JSON probe",
        ),
        (
            "strings",
            format!(
                "{{\"symbols\": [{}]}}",
                entries(40, |_| "[\"1\", \"0\"]".into())
            ),
            "expected s4285 or a JSON probe",
        ),
        (
            "NaN literal",
            format!("{{\"symbols\": [{}, [NaN, 0]]}}", entries(40, pt)),
            "expected s4285 or a JSON probe",
        ),
        (
            "f32 overflow",
            format!("{{\"symbols\": [{}, [1e39, 0]]}}", entries(40, pt)),
            "number out of range",
        ),
        (
            "all unknown",
            format!("{{\"symbols\": [{}]}}", entries(40, |_| "null".into())),
            "at least 32 known symbols",
        ),
        (
            "too long",
            format!("{{\"symbols\": [{}]}}", entries(257, pt)),
            "at most 256 symbols",
        ),
        (
            "huge",
            format!("{{\"symbols\": [{}]}}", entries(100_000, pt)),
            "at most 256 symbols",
        ),
    ];
    for (name, text, want) in &cases {
        let pf = d.join("probe.json");
        std::fs::write(&pf, text).unwrap();
        let t = Instant::now();
        let o = run(&[&base(f)[..], &["--probe", pf.to_str().unwrap()]].concat());
        let e = String::from_utf8_lossy(&o.stderr);
        assert!(!o.status.success(), "{name}: accepted");
        assert_ne!(o.status.code(), Some(101), "{name}: panicked: {e}");
        assert!(!e.contains("panicked"), "{name}: {e}");
        assert!(e.contains(want), "{name}: {e}");
        assert!(
            t.elapsed() < Duration::from_secs(20),
            "{name}: {:?}",
            t.elapsed()
        );
    }
    // Not a file.
    for p in [d.to_str().unwrap(), "/nonexistent/probe.json"] {
        let o = run(&[&base(f)[..], &["--probe", p]].concat());
        let e = String::from_utf8_lossy(&o.stderr);
        assert!(!o.status.success() && !e.contains("panicked"), "{p}: {e}");
        assert!(e.contains("reading"), "{p}: {e}");
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// P-59: a probe file on another scale (the S4285 symbols at 10⁻³ and at 10³) is brought
/// back to unit power with a warning and trains exactly as the unit-power file.
#[test]
fn probe_file_on_another_scale_is_normalized() {
    let d = tmp("scale");
    let (f, _) = s4285(&d, 12);
    let f = f.to_str().unwrap();
    let mut v: Vec<Option<[f64; 2]>> = vec![None; 224];
    for (k, x) in s4285_known() {
        let a = std::f64::consts::TAU * f64::from(x) / 8.0;
        v[k] = Some([a.cos(), a.sin()]);
    }
    let write = |name: &str, scale: f64| {
        let syms: Vec<serde_json::Value> = v
            .iter()
            .map(|s| {
                s.map_or(serde_json::Value::Null, |[x, y]| {
                    serde_json::json!([x * scale, y * scale])
                })
            })
            .collect();
        let p = d.join(name);
        std::fs::write(&p, serde_json::json!({ "symbols": syms }).to_string()).unwrap();
        p
    };
    let hits = |p: &std::path::Path| {
        let o = run(&[&base(f)[..], &["--probe", p.to_str().unwrap(), "--json"]].concat());
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        let v: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
        (
            v["equalizer"]["probe"].clone(),
            String::from_utf8_lossy(&o.stderr).to_string(),
        )
    };
    let (unit, e) = hits(&write("unit.json", 1.0));
    assert!(!e.contains("mean power"), "{e}");
    assert!(unit["hits"].as_u64().unwrap() >= 10, "{unit}");
    for (name, scale, db) in [
        ("small.json", 1e-3, "-60.0 dB"),
        ("big.json", 1e3, "+60.0 dB"),
    ] {
        let (p, e) = hits(&write(name, scale));
        assert!(
            e.contains(&format!("mean power is {db}: scaled")),
            "{name}: {e}"
        );
        assert_eq!(p["hits"], unit["hits"], "{name}");
        assert_eq!(p["trained"], unit["trained"], "{name}");
        let (a, b) = (
            p["mer_db"].as_f64().unwrap(),
            unit["mer_db"].as_f64().unwrap(),
        );
        assert!((a - b).abs() < 0.01, "{name}: {a} vs {b}");
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// The source record is never overwritten: `--save-probe` onto the input file is refused
/// and the file is unchanged; a probe into a missing directory fails with a message.
#[test]
fn save_probe_never_overwrites_the_record() {
    let d = tmp("save");
    let (f, _) = s4285(&d, 9);
    let before = std::fs::read(&f).unwrap();
    let fs = f.to_str().unwrap();
    let span = format!("{}:{}", 1281.0 / BR, 1361.0 / BR);
    let o = run(&[&base(fs)[..], &["--learn-probe", &span, "--save-probe", fs]].concat());
    let e = String::from_utf8_lossy(&o.stderr);
    assert!(!o.status.success(), "{e}");
    assert!(e.contains("refusing to overwrite the source file"), "{e}");
    assert_eq!(std::fs::read(&f).unwrap(), before);
    let o = run(&[
        &base(fs)[..],
        &[
            "--learn-probe",
            &span,
            "--save-probe",
            "/nonexistent/dir/p.json",
        ],
    ]
    .concat());
    let e = String::from_utf8_lossy(&o.stderr);
    assert!(!o.status.success() && !e.contains("panicked"), "{e}");
    assert!(e.contains("writing"), "{e}");
    assert_eq!(std::fs::read(&f).unwrap(), before);
    let _ = std::fs::remove_dir_all(&d);
}

/// App / CLI parity (P-57 / P-59 / P-60): `sa demod --eq --probe s4285` and `--learn-probe
/// A:B --save-probe` give the library's figures for the same parameters — the PhasePlane
/// window's call with its defaults — and the saved probe is the library's learned probe
/// (selection A:B in samples, rounded, as the window's V markers).
#[test]
fn cli_matches_the_library() {
    let d = tmp("parity");
    let (f, sig) = s4285(&d, 12);
    let fs = f.to_str().unwrap();
    let sel = sa_core::Selection::default();
    let lib = |t: EqTraining| {
        phaseplane::demodulate(&sig, &sel, &lib_params(t), &sa_dsp::no_progress).unwrap()
    };
    let json = |extra: &[&str]| -> serde_json::Value {
        let o = run(&[&base(fs)[..], extra, &["--json"]].concat());
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        serde_json::from_slice(&o.stdout).unwrap()
    };
    let same = |v: &serde_json::Value, r: &phaseplane::DemodResult| {
        let p = r.eq.as_ref().unwrap().probe.as_ref().unwrap();
        let j = &v["equalizer"]["probe"];
        assert_eq!(j["hits"].as_u64().unwrap() as usize, p.hits, "{j}");
        assert_eq!(j["trained"].as_u64().unwrap() as usize, p.trained, "{j}");
        assert!(
            (j["mer_db"].as_f64().unwrap() - p.mer_db).abs() < 1e-9,
            "{j}"
        );
        let last = p.hit_list.last().unwrap();
        assert_eq!(
            j["last_hit"]["symbol"].as_u64().unwrap() as usize,
            last.symbol,
            "{j}"
        );
        assert_eq!(
            v["stats"]["symbols"].as_u64().unwrap() as usize,
            r.stats.symbols
        );
        assert!(
            (v["equalizer"]["mer_after_db"].as_f64().unwrap()
                - r.eq.as_ref().unwrap().mer_after_db)
                .abs()
                < 1e-9
        );
    };
    let v = json(&["--probe", "s4285"]);
    same(&v, &lib(EqTraining::S4285));
    // Learned from the sync of a frame (seconds → samples as the CLI rounds them).
    let blind = lib(EqTraining::None);
    let (t0, t1) = (2305.0 / BR, 2385.0 / BR);
    let pf = d.join("p.json");
    let v = json(&[
        "--learn-probe",
        &format!("{t0}:{t1}"),
        "--save-probe",
        pf.to_str().unwrap(),
    ]);
    let span = ((t0 * SR).round() as usize, (t1 * SR).round() as usize);
    let l = ProbeSymbols::learn(&blind, span, SR).unwrap();
    let saved: ProbeSymbols = serde_json::from_str(&std::fs::read_to_string(&pf).unwrap()).unwrap();
    assert_eq!(saved, *l.probe.symbols());
    let lp = &v["learned_probe"];
    assert_eq!(lp["symbols"].as_u64().unwrap() as usize, l.probe.known());
    assert_eq!(lp["first_symbol"].as_u64().unwrap() as usize, l.first);
    assert_eq!(lp["repeats"].as_u64().unwrap() as usize, l.repeats);
    same(&v, &lib(EqTraining::Probe(l.probe)));
    let _ = std::fs::remove_dir_all(&d);
}
