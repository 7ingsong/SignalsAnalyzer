//! Tester suite for the OFDM CLI fallbacks of the analyst fixes (O-10, O-11, O-35, O-36):
//! `ofdm adp` / `ofdm channels` without --lu/--lg on a plain WAV (Find CT first, the weak
//! flag, the Am < 0.25 refusal), `channels --auto` bound around a given --offset, and the
//! `ofdm pseudo` plausibility figure. Generated signals only (known LU / LG / Br / offset).

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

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
    let d = std::env::temp_dir().join(format!("sa-m6t-afix-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

/// `sa gen ofdm --preset …` then the same samples rewritten without any Signals Analyzer
/// metadata (no OFDM parameters in the file).
fn plain_ofdm(d: &Path, name: &str, preset: &str, sr: &str, offset: &str, snr: &str) -> PathBuf {
    let g = d.join(format!("{name}_gen.wav"));
    ok(&[
        "gen",
        "ofdm",
        "--preset",
        preset,
        "--sr",
        sr,
        "--dur",
        "8",
        "--amp",
        "0.3",
        "--offset",
        offset,
        "--snr",
        snr,
        "--format",
        "f32",
        "-o",
        s(&g),
    ]);
    let x = WavFile::open(&g)
        .unwrap()
        .read(ChannelSelection::Single(0))
        .unwrap();
    let f = d.join(format!("{name}.wav"));
    write_wav_file(&f, &x, sr.parse().unwrap(), WavSampleFormat::Float32).unwrap();
    std::fs::remove_file(&g).ok();
    f
}

/// test2 (LU 80, LG 16 at 6400 Hz: Br 66.6667 Bd, offset +5 Hz) without --lu/--lg: Find CT
/// is named in the report and ADP's Br / offset meet the O-10 targets (Br ≤ 0.001 %).
/// `--ls 96` restricts Find CT around it; `--lu 80` alone picks LG; an LU no triangle has
/// fails naming the given value. JSON: the note goes to stderr, stdout stays JSON.
#[test]
fn adp_without_lu_lg_golden() {
    let d = dir("adp");
    let f = plain_ofdm(&d, "t2", "test2", "6400", "5", "20");
    let truth = 6400.0 / 96.0;
    for extra in [&[][..], &["--ls", "96"], &["--lu", "80"], &["--lg", "16"]] {
        let mut args = vec!["ofdm", "adp", s(&f), "--json"];
        args.extend_from_slice(extra);
        let o = sa(&args);
        assert!(
            o.status.success(),
            "{extra:?}: {}",
            String::from_utf8_lossy(&o.stderr)
        );
        let err = String::from_utf8_lossy(&o.stderr);
        if extra.is_empty() || extra[0] == "--ls" {
            assert!(
                err.contains("Find CT (no --lu/--lg given): LU 80 LG 16"),
                "{extra:?}: {err}"
            );
        }
        let v: serde_json::Value = serde_json::from_slice(&o.stdout).expect("JSON on stdout");
        let br = v["br"].as_f64().unwrap();
        let rel = (br / truth - 1.0).abs() * 100.0;
        let off = v["offset_hz"].as_f64().unwrap();
        eprintln!("test2 {extra:?}: Br {br:.6} ({rel:.5} %), offset {off:+.4} Hz");
        assert!(rel <= 0.001, "{extra:?}: Br {br} ({rel} %)");
        assert!((off - 5.0).abs() < 0.1, "{extra:?}: offset {off}");
    }
    // Text: the note is the first line.
    let t = ok(&["ofdm", "adp", s(&f)]);
    assert!(
        t.lines()
            .next()
            .unwrap()
            .starts_with("Find CT (no --lu/--lg given): LU 80 LG 16 LS 96 (Am "),
        "{t}"
    );
    assert!(!t.contains("weak triangle"), "{t}");
    let e = fails(&["ofdm", "adp", s(&f), "--lu", "100"]);
    assert!(e.contains("matching the given value"), "{e}");
    std::fs::remove_dir_all(&d).ok();
}

/// Weak triangle (test2 at −3 dB SNR, Am ≈ 0.3): the right LU / LG and the weak flag;
/// noise: refused with Am < 0.25, naming the best LU / LG; with --lu/--lg it still runs.
#[test]
fn adp_weak_and_no_triangle() {
    let d = dir("weak");
    let f = plain_ofdm(&d, "w", "test2", "6400", "5", "-3");
    let t = ok(&["ofdm", "adp", s(&f)]);
    let first = t.lines().next().unwrap();
    assert!(first.contains("LU 80 LG 16"), "{t}");
    assert!(first.contains("weak triangle"), "{t}");
    let i = first.find("(Am ").unwrap() + 4;
    let am: f64 = first[i..i + 5].parse().unwrap();
    assert!((0.25..0.35).contains(&am), "{first}");
    // Noise.
    let n = d.join("n.wav");
    write_wav_file(
        &n,
        &sa_gen::white_noise(8000 * 6, 0.2, false, 17),
        8000.0,
        WavSampleFormat::Float32,
    )
    .unwrap();
    for cmd in ["adp", "channels"] {
        let e = fails(&["ofdm", cmd, s(&n)]);
        assert!(e.contains("Find CT found no OFDM structure"), "{cmd}: {e}");
        assert!(e.contains("< 0.25"), "{cmd}: {e}");
        assert!(e.contains("give --lu and --lg"), "{cmd}: {e}");
    }
    // Forced: runs (the result flagged by ADP itself).
    let o = sa(&["ofdm", "adp", s(&n), "--lu", "80", "--lg", "16"]);
    assert!(!String::from_utf8_lossy(&o.stderr).contains("panicked"));
    std::fs::remove_dir_all(&d).ok();
}

/// O-36 `channels --auto` on a DRM-like signal (pilots; Shift 41.667 Hz, true offset +3 Hz):
/// from ADP's offset the correction is tiny; from a given --offset (ADP ran: no --timing / --ls)
/// the alias nearest ADP's offset is taken — +3 Hz from 3.4 and from −1.5 Hz (O-33: a shift
/// left on an alias comes back; from −1.5 Hz, beyond the bound, after a new analysis at ADP's
/// offset); `--reference offset` makes the given offset the reference; without ADP (--timing
/// and --ls given) the reference is the given offset ± 5 % of the spacing (2.083 Hz), and a
/// correction to +3 Hz from +8 Hz is refused and the given offset kept.
#[test]
fn channels_auto_bound_golden() {
    let d = dir("auto");
    let f = plain_ofdm(&d, "drm", "drm", "12000", "3", "25");
    let run = |extra: &[&str]| {
        let mut args = vec!["ofdm", "channels", s(&f), "--auto", "--json"];
        args.extend_from_slice(extra);
        serde_json::from_str::<serde_json::Value>(&ok(&args)).unwrap()
    };
    let v = run(&[]);
    let a = &v["auto"];
    assert_eq!(a["applied"], true, "{v}");
    assert!(
        (a["offset_suggested_hz"].as_f64().unwrap() - 3.0).abs() < 0.02,
        "{a}"
    );
    assert!(
        (a["offset_before_hz"].as_f64().unwrap() - 3.0).abs() < 0.02,
        "{a}"
    );
    let adp_offset = a["reference_hz"].as_f64().unwrap();
    assert!((adp_offset - 3.0).abs() < 0.02, "{a}");
    let (timing, ls) = (
        v["params"]["timing"].as_f64().unwrap().to_string(),
        v["params"]["ls"].as_f64().unwrap().to_string(),
    );
    for given in ["3.4", "-1.5"] {
        let o = format!("--offset={given}");
        let v = run(&[&o]);
        let a = &v["auto"];
        assert_eq!(a["applied"], true, "{given}: {a}");
        assert!(
            a["bound_hz"].as_f64().unwrap() >= 0.05 * 41.666_667 - 1e-3,
            "{a}"
        );
        assert_eq!(a["reference_hz"].as_f64().unwrap(), adp_offset, "{a}");
        // 3.4 is within the bound of ADP's offset: the correction starts from it; −1.5 is
        // beyond it: the channels are analysed again at ADP's offset first.
        let g = given.parse::<f64>().unwrap();
        if given == "3.4" {
            assert!(
                (a["offset_before_hz"].as_f64().unwrap() - g).abs() < 1e-9,
                "{a}"
            );
            assert!(a["restarted_from_hz"].is_null(), "{a}");
        } else {
            assert_eq!(a["offset_before_hz"].as_f64().unwrap(), adp_offset, "{a}");
            assert_eq!(a["restarted_from_hz"].as_f64().unwrap(), g, "{a}");
        }
        assert!(
            (a["offset_suggested_hz"].as_f64().unwrap() - 3.0).abs() < 0.02,
            "{given}: {a}"
        );
    }
    // --reference offset: the given offset is the reference also when ADP ran.
    let v = run(&["--offset=-1.5", "--reference", "offset"]);
    let a = &v["auto"];
    assert_eq!(a["applied"], false, "{a}");
    assert_eq!(a["reference_hz"].as_f64().unwrap(), -1.5, "{a}");
    assert!(a["restarted_from_hz"].is_null(), "{a}");
    // No ADP: the given offset is the reference.
    let fixed = ["--timing", timing.as_str(), "--ls", ls.as_str()];
    let v = run(&[&fixed[..], &["--offset=3.4"]].concat());
    let a = &v["auto"];
    assert_eq!(a["applied"], true, "{a}");
    assert!(
        (a["bound_hz"].as_f64().unwrap() - 0.05 * 41.666_667).abs() < 1e-3,
        "{a}"
    );
    let v = run(&[&fixed[..], &["--offset=-1.5"]].concat());
    let a = &v["auto"];
    assert_eq!(a["applied"], false, "{a}");
    assert!(
        (a["offset_before_hz"].as_f64().unwrap() + 1.5).abs() < 1e-9,
        "{a}"
    );
    // Text: the refusal names the bound and the kept offset.
    let mut args = vec!["ofdm", "channels", s(&f), "--auto", "--offset=8"];
    args.extend_from_slice(&fixed);
    let t = ok(&args);
    assert!(
        t.contains("refused") && t.contains("kept +8.0000 Hz"),
        "{t}"
    );
    assert!(t.contains("offset +8.0000 Hz"), "{t}");
    // Without pilots (test2): said so, offset unchanged.
    let g = plain_ofdm(&d, "t2", "test2", "6400", "5", "20");
    let t = ok(&["ofdm", "channels", s(&g), "--auto", "--offset=5.5"]);
    assert!(t.contains("auto: no pilots or service symbols"), "{t}");
    assert!(t.contains("offset +5.5000 Hz"), "{t}");
    std::fs::remove_dir_all(&d).ok();
}

/// O-35 `ofdm pseudo`: an MT-63-like comb (32 tones 31.25 Hz apart, 15.625 Bd) is
/// plausible with N 32 and dF / Br within 0.1 %; noise and a CP-OFDM are not plausible; N
/// is never negative.
#[test]
fn pseudo_plausibility_golden() {
    let d = dir("pseudo");
    let po = d.join("po.wav");
    ok(&[
        "gen",
        "pseudo-ofdm",
        "--sr",
        "8000",
        "--dur",
        "10",
        "--tones",
        "32",
        "--shift",
        "31.25",
        "--freq",
        "1000",
        "--baud",
        "15.625",
        "--amp",
        "0.3",
        "--snr",
        "20",
        "--format",
        "f32",
        "-o",
        s(&po),
    ]);
    let j = ok(&["ofdm", "pseudo", s(&po), "--f", "800:2200", "--json"]);
    let v: serde_json::Value = serde_json::from_str(&j).unwrap();
    assert_eq!(v["plausible"], true, "{j}");
    assert_eq!(v["channels_n"], 32, "{j}");
    assert_eq!(v["channels_counted"], 32, "{j}");
    let df = v["spacing_hz"].as_f64().unwrap();
    let br = v["br"].as_f64().unwrap();
    eprintln!("pseudo 32×31.25 Hz: dF {df:.4}, Br {br:.4}");
    assert!((df / 31.25 - 1.0).abs() < 1e-3, "{j}");
    assert!((br / 15.625 - 1.0).abs() < 1e-3, "{j}");
    assert!(v["contrast_db"].as_f64().unwrap() >= 3.0, "{j}");
    assert!(v["warnings"].as_array().unwrap().is_empty(), "{j}");
    let t = ok(&["ofdm", "pseudo", s(&po), "--f", "800:2200"]);
    assert!(t.contains("N = (BW − 2·Br)/dF + 1 = 32 ("), "{t}");
    assert!(t.contains("plausible pseudo-OFDM"), "{t}");
    // Noise: not plausible (or no comb at all).
    let n = d.join("n.wav");
    write_wav_file(
        &n,
        &sa_gen::white_noise(8000 * 6, 0.2, false, 23),
        8000.0,
        WavSampleFormat::Float32,
    )
    .unwrap();
    let o = sa(&["ofdm", "pseudo", s(&n), "--f", "300:3000", "--json"]);
    if o.status.success() {
        let v: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
        assert_eq!(v["plausible"], false, "{v}");
        assert!(v["channels_n"].as_u64().is_none_or(|n| n >= 1), "{v}");
    }
    // CP-OFDM (test2): no Br clock line → not a plausible pseudo-OFDM.
    let g = plain_ofdm(&d, "t2", "test2", "6400", "0", "20");
    let j = ok(&["ofdm", "pseudo", s(&g), "--f", "300:2900", "--json"]);
    let v: serde_json::Value = serde_json::from_str(&j).unwrap();
    assert_eq!(v["plausible"], false, "{j}");
    std::fs::remove_dir_all(&d).ok();
}

/// O-35 on a 3 s fragment of the same 32-tone comb: the comb is real (8 dB contrast), so it
/// should stay plausible with N ≈ 32 tones counted.
#[test]
fn pseudo_plausible_on_a_fragment() {
    let d = dir("pseudo-frag");
    let po = d.join("po.wav");
    ok(&[
        "gen",
        "pseudo-ofdm",
        "--sr",
        "8000",
        "--dur",
        "10",
        "--tones",
        "32",
        "--shift",
        "31.25",
        "--freq",
        "1000",
        "--baud",
        "15.625",
        "--amp",
        "0.3",
        "--snr",
        "20",
        "--format",
        "f32",
        "-o",
        s(&po),
    ]);
    let j = ok(&[
        "ofdm",
        "pseudo",
        s(&po),
        "--f",
        "800:2200",
        "--t",
        "2:5",
        "--json",
    ]);
    let v: serde_json::Value = serde_json::from_str(&j).unwrap();
    let counted = v["channels_counted"].as_u64().unwrap();
    assert!(
        v["plausible"] == true && counted.abs_diff(32) <= 2,
        "a real 32-tone comb, 3 s: counted {counted}, {j}"
    );
    std::fs::remove_dir_all(&d).ok();
}
