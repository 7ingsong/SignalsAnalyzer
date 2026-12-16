//! P-57…P-60: `sa demod … --eq --probe s4285|FILE`, `--learn-probe A:B [--save-probe FILE]`
//! — the equalizer's probe training from the CLI on synthetic records: a STANAG-4285-like
//! 8-PSK and a QAM-32 modem with an unpublished 112-symbol BPSK probe, both through
//! `[1, 0.5∠1.2, 0.3∠−2.5]`.

use std::process::Command;

use sa_analysis::phaseplane::probe::{S4285_FRAME, s4285_known};

const SR: f64 = 8000.0;
const BR: f64 = 2400.0;

fn run(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_sa"))
        .args(args)
        .output()
        .expect("failed to run sa")
}

fn ok(args: &[&str]) -> (String, String) {
    let o = run(args);
    assert!(
        o.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    (
        String::from_utf8(o.stdout).unwrap(),
        String::from_utf8(o.stderr).unwrap(),
    )
}

fn tmp(tag: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("sa-p57-{tag}-{}", std::process::id()));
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

/// `points` (RRC 0.35, 2400 Bd at 1800 Hz, 8 kHz real) through the channel at `snr` dB.
fn write(d: &std::path::Path, name: &str, points: &[(f64, f64)], snr: f64) -> std::path::PathBuf {
    let p = sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Psk8,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: 1800.0,
        baud: BR,
        len: (points.len() as f64 * SR / BR) as usize,
        amp: 0.3,
        complex: false,
        seed: 3,
    };
    let n = sa_gen::shaped_symbol_count(&p);
    let x = sa_gen::shaped_with(
        &p,
        &sa_gen::ShapedExtra {
            symbols: Some((0..n).map(|k| points[k % points.len()]).collect()),
            channel: vec![
                (0.0, (1.0, 0.0)),
                (1.0, (0.5 * 1.2f64.cos(), 0.5 * 1.2f64.sin())),
                (2.0, (0.3 * (-2.5f64).cos(), 0.3 * (-2.5f64).sin())),
            ],
            ..sa_gen::ShapedExtra::default()
        },
    );
    let f = d.join(name);
    sa_io::write_wav_file(
        &f,
        &sa_gen::add_awgn(&x, snr, 7),
        SR,
        sa_io::WavSampleFormat::Float32,
    )
    .unwrap();
    f
}

/// 30 STANAG 4285 frames (sync, probes, random data).
fn s4285(d: &std::path::Path) -> std::path::PathBuf {
    let mut r = rng(11);
    let known = s4285_known();
    let mut pts = Vec::new();
    for _ in 0..30 {
        let mut f: Vec<u32> = (0..S4285_FRAME).map(|_| (r() % 8) as u32).collect();
        for &(k, v) in &known {
            f[k] = u32::from(v);
        }
        pts.extend(f.iter().map(|&i| sa_gen::Constellation::Psk8.point(i)));
    }
    write(d, "s4285.wav", &pts, 20.0)
}

#[test]
fn probe_s4285_text_and_json() {
    let d = tmp("s4285");
    let f = s4285(&d);
    let f = f.to_str().unwrap();
    let base = [
        "demod", "psk", f, "--fc", "1800", "--br", "2400", "--n-ary", "8", "--eq",
    ];
    let (t, _) = ok(&[&base[..], &["--probe", "s4285"]].concat());
    assert!(t.contains("Probe STANAG 4285: "), "{t}");
    let (j, _) = ok(&[&base[..], &["--probe", "S4285", "--json"]].concat());
    let v: serde_json::Value = serde_json::from_str(&j).unwrap();
    let p = &v["equalizer"]["probe"];
    assert_eq!(p["name"], "STANAG 4285");
    assert_eq!(p["known"], 128);
    assert_eq!(p["found"], true);
    let hits = p["hits"].as_u64().unwrap();
    assert!((27..=29).contains(&hits), "{p}");
    assert_eq!(p["trained"], hits);
    assert!(p["mer_db"].as_f64().unwrap() > 15.0, "{p}");
    assert_eq!(p["first_hits"].as_array().unwrap().len(), 8);
    assert_eq!(p["last_hit"]["conj"], false);
    assert!(v["learned_probe"].is_null());
    // Without --probe: no probe figures.
    let (j, _) = ok(&[&base[..], &["--json"]].concat());
    let v: serde_json::Value = serde_json::from_str(&j).unwrap();
    assert!(v["equalizer"]["probe"].is_null());
    // QPSK: the training is off with a warning.
    let o = run(&[
        "demod", "psk", f, "--fc", "1800", "--br", "2400", "--n-ary", "4", "--eq", "--probe",
        "s4285",
    ]);
    assert!(o.status.success());
    let e = String::from_utf8_lossy(&o.stderr);
    assert!(
        e.contains("Training off: the STANAG 4285 probe needs PSK n-Ary 8"),
        "{e}"
    );
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn probe_not_found_warns() {
    let d = tmp("none");
    let mut r = rng(5);
    let pts: Vec<(f64, f64)> = (0..20 * 256)
        .map(|_| sa_gen::Constellation::Psk8.point((r() % 8) as u32))
        .collect();
    let f = write(&d, "random.wav", &pts, 20.0);
    let f = f.to_str().unwrap();
    let (t, e) = ok(&[
        "demod", "psk", f, "--fc", "1800", "--br", "2400", "--n-ary", "8", "--eq", "--probe",
        "s4285",
    ]);
    assert!(
        e.contains("warning: Probe STANAG 4285 not found: blind equalizer (CMA → LMS)"),
        "{e}"
    );
    assert!(t.contains("Probe STANAG 4285 not found"), "{t}");
    // Learning from data that never repeats: kept whole, with a warning.
    let (_, e) = ok(&[
        "demod",
        "psk",
        f,
        "--fc",
        "1800",
        "--br",
        "2400",
        "--n-ary",
        "8",
        "--eq",
        "--learn-probe",
        "1.50:1.53",
    ]);
    assert!(e.contains("found 0 more times"), "{e}");
    assert!(
        e.contains(
            "warning: --learn-probe: the selection is not repeated in the record: training \
             only where it occurs"
        ),
        "{e}"
    );
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn learn_save_and_load_a_probe() {
    let d = tmp("learn");
    // QAM-32 frames: 256 data symbols, then the 112-symbol BPSK probe ±(3 + 3j)/√34.
    let mut r = rng(5);
    let signs: Vec<f64> = (0..112)
        .map(|_| if r().is_multiple_of(2) { 1.0 } else { -1.0 })
        .collect();
    let a = 3.0 / 34f64.sqrt();
    let mut pts = Vec::new();
    for _ in 0..30 {
        pts.extend((0..256).map(|_| sa_gen::Constellation::Qam32.point((r() % 32) as u32)));
        pts.extend(signs.iter().map(|&s| (s * a, s * a)));
    }
    let f = write(&d, "qam32.wav", &pts, 26.0);
    let f = f.to_str().unwrap();
    // The probe of frame 24 (transmitted symbols 24·368 + 256 … + 368), inside by 3 symbols.
    let k0 = 24 * 368 + 256;
    let span = format!("{}:{}", (k0 + 3) as f64 / BR, (k0 + 109) as f64 / BR);
    let pf = d.join("probe.json");
    let base = [
        "demod", "qam", f, "--fc", "1800", "--br", "2400", "--qam", "32", "--eq",
    ];
    let (j, e) = ok(&[
        &base[..],
        &[
            "--learn-probe",
            &span,
            "--save-probe",
            pf.to_str().unwrap(),
            "--json",
        ],
    ]
    .concat());
    assert!(e.contains("Learned a probe of "), "{e}");
    let v: serde_json::Value = serde_json::from_str(&j).unwrap();
    let n = v["learned_probe"]["symbols"].as_u64().unwrap();
    assert!((104..=108).contains(&n), "{}", v["learned_probe"]);
    assert_eq!(v["learned_probe"]["noisy"], false);
    let p = &v["equalizer"]["probe"];
    assert_eq!(p["name"], "learned");
    assert!(p["hits"].as_u64().unwrap() >= 28, "{p}");
    // The file loads back and gives the same run.
    let file: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&pf).unwrap()).unwrap();
    let syms = file["symbols"].as_array().unwrap();
    assert_eq!(syms.iter().filter(|s| !s.is_null()).count() as u64, n);
    let (j2, e2) = ok(&[&base[..], &["--probe", pf.to_str().unwrap(), "--json"]].concat());
    assert!(!e2.contains("mean power"), "{e2}");
    let v2: serde_json::Value = serde_json::from_str(&j2).unwrap();
    assert_eq!(v2["equalizer"]["probe"]["hits"], p["hits"]);
    assert_eq!(v2["stats"]["mer_db"], v["stats"]["mer_db"]);
    // The same probe ten times larger: scaled back with a warning, the same hits.
    let big: Vec<serde_json::Value> = syms
        .iter()
        .map(|s| match s.as_array() {
            Some(a) => {
                serde_json::json!([a[0].as_f64().unwrap() * 10.0, a[1].as_f64().unwrap() * 10.0])
            }
            None => serde_json::Value::Null,
        })
        .collect();
    let bf = d.join("big.json");
    std::fs::write(&bf, serde_json::json!({ "symbols": big }).to_string()).unwrap();
    let (j3, e3) = ok(&[&base[..], &["--probe", bf.to_str().unwrap(), "--json"]].concat());
    // The learned points are decisions of the unit-power QAM-32 (this one's power is
    // within 3 dB of 1, so the file above loaded as it is).
    let p0 = syms
        .iter()
        .filter_map(|s| s.as_array())
        .map(|a| a[0].as_f64().unwrap().powi(2) + a[1].as_f64().unwrap().powi(2))
        .sum::<f64>()
        / n as f64;
    let want = format!("mean power is {:+.1} dB: scaled", 20.0 + 10.0 * p0.log10());
    assert!(e3.contains(&want), "{e3} / {want}");
    let v3: serde_json::Value = serde_json::from_str(&j3).unwrap();
    assert_eq!(v3["equalizer"]["probe"]["hits"], p["hits"]);
    // A bad file, a selection without symbols.
    let bad = d.join("bad.json");
    std::fs::write(&bad, "{\"symbols\": [[1, 0]]}").unwrap();
    let o = run(&[&base[..], &["--probe", bad.to_str().unwrap()]].concat());
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("at least 32 known symbols"));
    let o = run(&[&base[..], &["--learn-probe", "100:101"]].concat());
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("--learn-probe"));
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn probe_options_need_eq() {
    for args in [
        vec!["--probe", "s4285"],
        vec!["--learn-probe", "1:2"],
        vec!["--eq", "--save-probe", "x.json"],
        vec!["--eq", "--probe", "s4285", "--learn-probe", "1:2"],
    ] {
        let o = run(&[
            &[
                "demod",
                "psk",
                "nonexistent.wav",
                "--fc",
                "1800",
                "--br",
                "2400",
            ][..],
            &args[..],
        ]
        .concat());
        assert!(!o.status.success());
        let e = String::from_utf8_lossy(&o.stderr);
        assert!(
            e.contains("required") || e.contains("cannot be used"),
            "{args:?}: {e}"
        );
    }
}
