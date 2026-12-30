//! Tester, P-48 (P-35 stage 1): `sa demod … --eq [--eq-taps N] [--eq-mu X]` on records made
//! here (a QAM-16 I/Q record through a min-phase channel applied as an FIR on the samples, a
//! clean BPSK and a π/4-DQPSK one): the text lines and the JSON fields against the run's
//! ground truth (tap count and order, the main tap, gain = after − before, the mode), the
//! limits of the options and their errors, the unavailable modes, a fragment (`--t`), and the
//! input file left untouched.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use sa_core::{Complex32, Samples};

const SR: f64 = 8000.0;

fn run(args: &[&str]) -> Output {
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
        String::from_utf8_lossy(&o.stderr).into_owned(),
    )
}

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-pp46t-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// QAM-16 RRC 0.35, 1000 Bd at 1500 Hz, I/Q (stereo WAV), through
/// `[1, 0.5∠−2.0, 0.2∠0.8]` (symbol-spaced FIR on the samples), 30 dB.
fn qam16_multipath(d: &Path) -> PathBuf {
    let x = sa_gen::shaped(&sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Qam16,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: 1500.0,
        baud: 1000.0,
        len: 96_000,
        amp: 0.3,
        complex: true,
        seed: 61,
    });
    let Samples::Complex(v) = &x else {
        unreachable!()
    };
    let ch = [
        (0usize, Complex32::from_polar(1.0, 0.0)),
        (8, Complex32::from_polar(0.5, -2.0)),
        (16, Complex32::from_polar(0.2, 0.8)),
    ];
    let mut y = vec![Complex32::new(0.0, 0.0); v.len()];
    for (k, g) in ch {
        for n in k..v.len() {
            y[n] += g * v[n - k];
        }
    }
    let f = d.join("qam16_mp_iq.wav");
    sa_io::write_wav_file(
        &f,
        &sa_gen::add_awgn(&Samples::Complex(y.into()), 30.0, 62),
        SR,
        sa_io::WavSampleFormat::Float32,
    )
    .unwrap();
    f
}

/// Clean real BPSK RRC 0.35, 1000 Bd at 1800 Hz, 25 dB, 16-bit.
fn bpsk_clean(d: &Path) -> PathBuf {
    let x = sa_gen::shaped(&sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Bpsk,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: 1800.0,
        baud: 1000.0,
        len: 48_000,
        amp: 0.3,
        complex: false,
        seed: 63,
    });
    let f = d.join("bpsk_clean.wav");
    sa_io::write_wav_file(
        &f,
        &sa_gen::add_awgn(&x, 25.0, 64),
        SR,
        sa_io::WavSampleFormat::Pcm16,
    )
    .unwrap();
    f
}

/// The JSON of `sa demod … --json`.
fn json(args: &[&str]) -> serde_json::Value {
    let (out, _) = ok(args);
    serde_json::from_str(&out).unwrap_or_else(|e| panic!("{e}: {out}"))
}

#[test]
fn qam16_iq_text_and_json() {
    let d = tmp("qam");
    let f = qam16_multipath(&d);
    let before = std::fs::read(&f).unwrap();
    let fs = f.to_str().unwrap();
    let base = [
        "demod", "qam", fs, "--iq", "--qam", "16", "--fc", "1500", "--br", "1000",
    ];

    // Without --eq: not locked, no equalizer line; JSON null.
    let (t, _) = ok(&base);
    assert!(t.contains("carrier NOT locked"), "{t}");
    assert!(!t.contains("Equalizer"), "{t}");
    let mut a = base.to_vec();
    a.push("--json");
    assert!(json(&a)["equalizer"].is_null());

    // --eq --eq-taps 15 --eq-mu 0.03 (text).
    let mut a = base.to_vec();
    a.extend(["--eq", "--eq-taps", "15", "--eq-mu", "0.03"]);
    let (t, _) = ok(&a);
    assert!(t.contains("carrier locked"), "{t}");
    let line = t
        .lines()
        .find(|l| l.trim_start().starts_with("Equalizer"))
        .unwrap_or_else(|| panic!("{t}"));
    assert!(line.contains("Equalizer 15 taps, μ 0.03: LMS"), "{line}");
    assert!(line.contains("(LMS from symbol "), "{line}");
    // "MER b -> a dB (+g dB)": g = a − b to the printed precision.
    let mer = line.split("MER ").nth(1).unwrap();
    let nums: Vec<f64> = mer
        .split(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-' || c == '+'))
        .filter_map(|w| w.parse().ok())
        .collect();
    assert!(nums.len() >= 3, "{line}: {nums:?}");
    let (b, af, g) = (nums[0], nums[1], nums[2]);
    assert!((af - b - g).abs() <= 0.011, "{line}");
    assert!(g > 10.0 && b < 9.0 && af > 18.0, "{line}");
    assert!(!line.contains("reset"), "{line}");
    let taps: Vec<&str> = t
        .lines()
        .skip_while(|l| !l.contains("taps (k: re im |w| deg):"))
        .skip(1)
        .take_while(|l| l.starts_with("    "))
        .collect();
    assert_eq!(taps.len(), 15, "{t}");
    for (i, l) in taps.iter().enumerate() {
        let f: Vec<&str> = l.split_whitespace().collect();
        assert_eq!(f.len(), 5, "{l}");
        let k: i64 = f[0].trim_end_matches(':').parse().unwrap();
        assert_eq!(k, i as i64 - 7, "{l}");
        let (re, im, mag, deg): (f64, f64, f64, f64) = (
            f[1].parse().unwrap(),
            f[2].parse().unwrap(),
            f[3].parse().unwrap(),
            f[4].parse().unwrap(),
        );
        assert!((re.hypot(im) - mag).abs() < 2e-4, "{l}");
        if mag > 0.01 {
            assert!(
                (im.atan2(re).to_degrees() - deg).abs() < 0.5
                    || (im.atan2(re).to_degrees() - deg).abs() > 359.5,
                "{l}"
            );
        }
    }

    // JSON: the same run.
    let mut a = base.to_vec();
    a.extend(["--eq", "--eq-taps", "15", "--eq-mu", "0.03", "--json"]);
    let v = json(&a);
    let e = &v["equalizer"];
    assert_eq!(e["taps_count"], 15, "{e}");
    assert_eq!(e["mu"], 0.03);
    assert_eq!(e["mode"], "LMS");
    assert_eq!(e["resets"], 0);
    assert!(e["last_reset_symbol"].is_null());
    assert!(e["lms_from_symbol"].as_u64().is_some());
    let (b, af, g) = (
        e["mer_before_db"].as_f64().unwrap(),
        e["mer_after_db"].as_f64().unwrap(),
        e["mer_gain_db"].as_f64().unwrap(),
    );
    assert!((af - b - g).abs() < 1e-9 && g > 10.0, "{e}");
    // The text and the JSON describe the same run.
    assert!((af - nums[1]).abs() < 0.006 && (b - nums[0]).abs() < 0.006);
    // MER after ≈ the demodulator's MER.
    let mer_stats = v["stats"]["mer_db"].as_f64().unwrap();
    assert!((af - mer_stats).abs() < 1.0, "{af} vs {mer_stats}");
    assert!(v["stats"]["carrier_locked"].as_bool().unwrap());
    let taps = e["taps"].as_array().unwrap();
    assert_eq!(taps.len(), 15);
    let ks: Vec<i64> = taps.iter().map(|t| t["k"].as_i64().unwrap()).collect();
    assert_eq!(ks, (-7..=7).collect::<Vec<_>>());
    let mag = |k: usize| taps[k]["mag"].as_f64().unwrap();
    // The main tap is the centre one (k = 0); the first echo's inverse follows it at ≈ 0.5.
    assert!((0..15).all(|k| mag(k) <= mag(7)), "{e}");
    let r = mag(8) / mag(7);
    assert!((r - 0.5).abs() < 0.1, "{r}");
    for t in taps {
        let (re, im) = (t["re"].as_f64().unwrap(), t["im"].as_f64().unwrap());
        assert!((re.hypot(im) - t["mag"].as_f64().unwrap()).abs() < 1e-5);
    }
    // The input file is never modified.
    assert_eq!(std::fs::read(&f).unwrap(), before);
    let _ = std::fs::remove_dir_all(&d);
}

/// The limits of `--eq-taps` / `--eq-mu`: 3, 63, μ 1 run; every value outside is an error
/// (non-zero exit, a message naming the option, nothing on stdout); `--eq-*` needs `--eq`.
#[test]
fn option_limits_and_errors() {
    let d = tmp("err");
    let f = bpsk_clean(&d);
    let fs = f.to_str().unwrap();
    let base = [
        "demod", "psk", fs, "--n-ary", "2", "--fc", "1800", "--br", "1000",
    ];
    for (taps, mu) in [("3", "1"), ("63", "0.02"), ("11", "0.0001"), ("5", "1.0")] {
        let mut a = base.to_vec();
        a.extend(["--eq", "--eq-taps", taps, "--eq-mu", mu, "--json"]);
        let v = json(&a);
        assert_eq!(
            v["equalizer"]["taps_count"].as_u64().unwrap().to_string(),
            taps
        );
        assert!(v["equalizer"]["taps"].as_array().unwrap().len() == taps.parse::<usize>().unwrap());
    }
    for extra in [
        &["--eq", "--eq-taps", "0"][..],
        &["--eq", "--eq-taps", "1"][..],
        &["--eq", "--eq-taps", "2"][..],
        &["--eq", "--eq-taps", "12"][..],
        &["--eq", "--eq-taps", "64"][..],
        &["--eq", "--eq-taps", "65"][..],
        &["--eq", "--eq-taps", "-3"][..],
        &["--eq", "--eq-taps", "abc"][..],
        &["--eq", "--eq-taps", "11.0"][..],
        &["--eq", "--eq-mu", "0"][..],
        &["--eq", "--eq-mu", "-0.01"][..],
        &["--eq", "--eq-mu=-0.01"][..],
        &["--eq", "--eq-taps=-3"][..],
        &["--eq", "--eq-mu", "1.0001"][..],
        &["--eq", "--eq-mu", "NaN"][..],
        &["--eq", "--eq-mu", "inf"][..],
        &["--eq", "--eq-mu", "x"][..],
        &["--eq-taps", "11"][..],
        &["--eq-mu", "0.02"][..],
        &["--eq-taps", "11", "--eq-mu", "0.02"][..],
    ] {
        let mut a = base.to_vec();
        a.extend_from_slice(extra);
        let o = run(&a);
        let err = String::from_utf8_lossy(&o.stderr);
        assert!(!o.status.success(), "{extra:?} accepted");
        assert!(o.stdout.is_empty(), "{extra:?} printed a result");
        let has = |p: &str| extra.iter().any(|x| x.starts_with(p));
        let with_eq = extra.contains(&"--eq");
        let named = if with_eq && has("--eq-taps") {
            err.contains("Taps") || err.contains("eq-taps")
        } else if with_eq && has("--eq-mu") {
            err.contains("μ") || err.contains("eq-mu")
        } else {
            err.contains("--eq")
        };
        // Out-of-range numbers (also negative ones, since 580000c) get the range message;
        // non-numbers get clap's "invalid value".
        let bad = extra
            .last()
            .unwrap()
            .trim_start_matches("--eq-mu=")
            .trim_start_matches("--eq-taps=");
        let numeric = if has("--eq-taps") {
            bad.parse::<i64>().is_ok()
        } else {
            bad.parse::<f64>().is_ok()
        };
        let range_msg = !with_eq || !numeric || err.contains("must be");
        assert!(named && range_msg, "{extra:?}: {err}");
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// A clean record: the equalizer costs less than 0.5 dB and ends in LMS; with `--t` on a
/// fragment it runs on the fragment only (fewer symbols, still equalized).
#[test]
fn clean_record_and_fragment() {
    let d = tmp("clean");
    let f = bpsk_clean(&d);
    let fs = f.to_str().unwrap();
    let base = [
        "demod", "psk", fs, "--n-ary", "2", "--fc", "1800", "--br", "1000", "--json",
    ];
    let off = json(&base);
    let mut a = base.to_vec();
    a.push("--eq");
    let on = json(&a);
    let mer = |v: &serde_json::Value| v["stats"]["mer_db"].as_f64().unwrap();
    assert!(mer(&on) > mer(&off) - 0.5, "{} vs {}", mer(&on), mer(&off));
    assert_eq!(on["equalizer"]["mode"], "LMS");
    assert!(on["equalizer"]["mer_gain_db"].as_f64().unwrap().abs() < 0.5);
    assert_eq!(on["stats"]["symbols"], off["stats"]["symbols"]);
    // A fragment of 2 s of the 6 s.
    let mut a = base.to_vec();
    a.extend(["--eq", "--t", "1:3"]);
    let frag = json(&a);
    let n = frag["stats"]["symbols"].as_u64().unwrap();
    assert!((1990..=2010).contains(&n), "{n}");
    assert!(frag["equalizer"].is_object());
    assert!(frag["stats"]["carrier_locked"].as_bool().unwrap());
    let _ = std::fs::remove_dir_all(&d);
}

/// n-Ary 1 and OQPSK: the run goes on without the equalizer, says why once on stderr, the
/// text has no equalizer line and the JSON has `equalizer: null` with the warning in
/// `warnings`. Offset auto on a plain QPSK record and π/4-DQPSK run it.
#[test]
fn unavailable_modes() {
    let d = tmp("na");
    let x = sa_gen::shaped(&sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Qpsk,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: 1800.0,
        baud: 1000.0,
        len: 40_000,
        amp: 0.3,
        complex: false,
        seed: 65,
    });
    let f = d.join("qpsk.wav");
    sa_io::write_wav_file(
        &f,
        &sa_gen::add_awgn(&x, 25.0, 66),
        SR,
        sa_io::WavSampleFormat::Pcm16,
    )
    .unwrap();
    let fs = f.to_str().unwrap();
    let base = ["demod", "psk", fs, "--fc", "1800", "--br", "1000", "--eq"];
    for extra in [&["--n-ary", "1"][..], &["--offset", "on"][..]] {
        let mut a = base.to_vec();
        a.extend_from_slice(extra);
        let (t, err) = ok(&a);
        assert_eq!(err.matches("Equalizer off").count(), 1, "{extra:?}: {err}");
        assert!(!t.contains("Equalizer "), "{extra:?}: {t}");
        a.push("--json");
        let (out, _) = ok(&a);
        let v: serde_json::Value = serde_json::from_str(&out).unwrap();
        assert!(v["equalizer"].is_null(), "{extra:?}");
        let w = v["warnings"].as_array().unwrap();
        assert_eq!(
            w.iter()
                .filter(|w| w.as_str().unwrap().starts_with("Equalizer off"))
                .count(),
            1,
            "{extra:?}: {w:?}"
        );
    }
    for extra in [&["--offset", "auto"][..], &["--pi4-dqpsk"][..]] {
        let mut a = base.to_vec();
        a.extend_from_slice(extra);
        a.push("--json");
        let (out, err) = ok(&a);
        assert!(!err.contains("Equalizer off"), "{extra:?}: {err}");
        let v: serde_json::Value = serde_json::from_str(&out).unwrap();
        assert!(v["equalizer"].is_object(), "{extra:?}");
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// Silence: `--eq` on a record of digital zeros does not crash; the JSON stays valid (the
/// MERs without symbols are null or numbers, never a bare NaN).
#[test]
fn silence_gives_valid_output() {
    let d = tmp("sil");
    let f = d.join("zero.wav");
    sa_io::write_wav_file(
        &f,
        &Samples::Real(vec![0.0f32; 16_000].into()),
        SR,
        sa_io::WavSampleFormat::Pcm16,
    )
    .unwrap();
    let fs = f.to_str().unwrap();
    let (t, _) = ok(&["demod", "psk", fs, "--fc", "1800", "--br", "1000", "--eq"]);
    assert!(t.contains("Equalizer 11 taps"), "{t}");
    let (out, _) = ok(&[
        "demod", "psk", fs, "--fc", "1800", "--br", "1000", "--eq", "--json",
    ]);
    let v: serde_json::Value = serde_json::from_str(&out).unwrap_or_else(|e| panic!("{e}: {out}"));
    let e = &v["equalizer"];
    assert_eq!(e["resets"], 0);
    for k in ["mer_before_db", "mer_after_db", "mer_gain_db"] {
        assert!(e[k].is_null() || e[k].is_f64(), "{k}: {e}");
    }
    let _ = std::fs::remove_dir_all(&d);
}
