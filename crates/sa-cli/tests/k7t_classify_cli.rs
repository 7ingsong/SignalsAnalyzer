//! Tester, K-3 / K-4: `sa classify --json` on a QAM-16 through slow two-path Rayleigh fading
//! (ambiguous QAM evidence): the JSON carries `tools.harmonics.qam_unsettled` with its figures,
//! the ranked list has a PSK guess and the QAM alternative (no n-Ary on a QAM top answer),
//! is ordered best first with confidences in [0, 1], and the text report agrees.

use std::f64::consts::TAU;
use std::path::PathBuf;
use std::process::{Command, Output};

use sa_core::{Complex32, Samples, Signal};
use serde_json::Value;

const GUESS_CAP: f64 = 0.45;

fn sa(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_sa"))
        .args(args)
        .stdin(std::process::Stdio::null())
        .output()
        .expect("failed to run sa")
}

fn ok(args: &[&str]) -> String {
    let o = sa(args);
    assert!(
        o.status.success(),
        "{args:?}: exit {:?}: {}",
        o.status.code(),
        String::from_utf8_lossy(&o.stderr)
    );
    String::from_utf8(o.stdout).unwrap()
}

struct Dir(PathBuf);

impl Dir {
    fn new(tag: &str) -> Dir {
        let d = std::env::temp_dir().join(format!("sa-k7t-cli-{tag}-{}", std::process::id()));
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

/// Two-path Rayleigh fading (sum of 12 sinusoids per path, Doppler `fd`) on the analytic
/// signal of `s`, path 2 `g2` × path 1 delayed `d` samples; the real part. The same channel as
/// `sa-analysis/tests/k_common::two_path_fading`.
fn two_path_fading(s: &Signal, fd: f64, d: usize, g2: f64, seed: u64) -> Vec<f32> {
    let sr = s.info.sample_rate;
    let z = sa_dsp::detect::analytic(&s.samples, sr, None, None, &sa_dsp::no_progress).unwrap();
    let mut rng = sa_gen::Rng::new(seed);
    let mut path = |amp: f64| {
        let comps: Vec<(f64, f64, f64)> = (0..12)
            .map(|_| {
                (
                    fd * (TAU * rng.uniform()).cos(),
                    TAU * rng.uniform(),
                    TAU * rng.uniform(),
                )
            })
            .collect();
        let k = amp / 12f64.sqrt();
        move |t: f64| {
            comps.iter().fold((0.0, 0.0), |(re, im), &(f, p1, p2)| {
                (
                    re + k * (TAU * f * t + p1).cos(),
                    im + k * (TAU * f * t + p2).cos(),
                )
            })
        }
    };
    let a1 = path(1.0);
    let a2 = path(g2);
    (0..z.len())
        .map(|n| {
            let t = n as f64 / sr;
            let (r1, i1) = a1(t);
            let mut v = Complex32::new(r1 as f32, i1 as f32) * z[n];
            if g2 > 0.0 && n >= d {
                let (r2, i2) = a2(t);
                v += Complex32::new(r2 as f32, i2 as f32) * z[n - d];
            }
            v.re
        })
        .collect()
}

/// The faded QAM-16 of `k7t_classify::qam_through_slow_fading_lists_the_qam_alternative`
/// written as a float WAV.
fn faded_qam_wav(path: &str) {
    let spec = sa_gen::GenSpec::parse_args(&[
        "qam", "--order", "16", "--sr", "8000", "--freq", "1800", "--baud", "1200", "--pulse",
        "rrc", "--alpha", "0.35", "--dur", "6", "--seed", "7618",
    ])
    .unwrap();
    let g = sa_gen::generate(&spec, &sa_gen::no_progress).unwrap();
    let s = Signal::new(g.samples, g.sample_rate, "gen");
    let d = (8000.0f64 / 1200.0 * 0.75).round() as usize;
    let y = two_path_fading(&s, 0.2, d, 0.6, 7618 + 3);
    let noisy = sa_gen::add_awgn(&Samples::Real(y.into()), 14.0, 7618);
    sa_io::write_wav_file(path, &noisy, 8000.0, sa_io::WavSampleFormat::Float32).unwrap();
}

#[test]
fn json_of_ambiguous_qam_lists_the_alternative() {
    let d = Dir::new("qam");
    let f = d.file("qam_faded.wav");
    faded_qam_wav(&f);
    let before = std::fs::read(&f).unwrap();
    let out = ok(&["classify", &f, "--json"]);
    let v: Value = serde_json::from_str(&out).unwrap_or_else(|e| panic!("{e}: {out}"));
    let what = format!("{v:#}");
    // The evidence object.
    let h = &v["tools"]["harmonics"];
    assert_eq!(h["qam_hint"], false, "{what}");
    let e = &h["qam_unsettled"];
    assert!(e.is_object(), "qam_unsettled missing: {what}");
    for k in [
        "carrier",
        "br",
        "symbols",
        "k4",
        "llr",
        "k4_low",
        "k4_spread",
    ] {
        assert!(e[k].is_number(), "qam_unsettled.{k}: {what}");
    }
    let k4 = e["k4"].as_f64().unwrap();
    let low = e["k4_low"].as_f64().unwrap();
    assert!((1.25..=2.2).contains(&k4), "k4 {k4}");
    assert!((1.0..=1.8).contains(&low), "k4_low {low}");
    assert!(e["llr"].as_f64().unwrap() > 0.0, "{what}");
    assert!((e["br"].as_f64().unwrap() - 1200.0).abs() < 12.0, "{what}");
    assert!(
        (e["carrier"].as_f64().unwrap() - 1800.0).abs() < 12.0,
        "{what}"
    );
    // The ranked list: ordered, in [0, 1], the first is the class; a PSK guess and the QAM
    // alternative under it, neither confirmed.
    let ranked = v["ranked"].as_array().expect("ranked");
    assert!(ranked.len() >= 2, "{what}");
    assert_eq!(ranked[0]["class"], v["class"], "{what}");
    assert_eq!(ranked[0]["label"], v["label"], "{what}");
    assert_eq!(ranked[0]["confidence"], v["confidence"], "{what}");
    let mut prev = f64::INFINITY;
    for x in ranked {
        let c = x["confidence"].as_f64().unwrap();
        let s = x["support"].as_f64().unwrap();
        assert!((0.0..=1.0).contains(&c) && (0.0..=1.0).contains(&s), "{x}");
        assert!(c <= prev + 1e-9, "not ordered: {what}");
        prev = c;
        assert!(x["evidence"].is_array(), "{x}");
    }
    let psk = ranked
        .iter()
        .position(|x| x["class"] == "psk")
        .expect("a PSK reading");
    let qam = ranked
        .iter()
        .position(|x| x["class"] == "qam")
        .expect("the QAM alternative");
    assert!(psk < qam, "{what}");
    assert_eq!(ranked[qam]["label"], "QAM", "{what}");
    for i in [psk, qam] {
        assert!(
            ranked[i]["confidence"].as_f64().unwrap() <= GUESS_CAP + 1e-9,
            "{what}"
        );
    }
    assert!(
        ranked[qam]["evidence"]
            .as_array()
            .unwrap()
            .iter()
            .any(|e| e.as_str().unwrap().contains("PSK or QAM is not settled")),
        "{what}"
    );
    if v["class"] == "qam" {
        assert!(v["params"]["n_ary"].is_null(), "{what}");
    }
    // The text report: the same top line, the QAM alternative in the ranked list.
    let text = ok(&["classify", &f]);
    let first = text.lines().next().unwrap();
    assert!(
        first.starts_with(&format!("Class: {} (", v["label"].as_str().unwrap())),
        "{text}"
    );
    let after = text
        .split("Ranked:")
        .nth(1)
        .unwrap_or_else(|| panic!("{text}"));
    assert!(after.contains("QAM"), "{text}");
    // The source file is not touched.
    assert_eq!(std::fs::read(&f).unwrap(), before);
}
