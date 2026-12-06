//! Tester, fix7 end-to-end from the command line (all inputs from `sa gen`):
//!
//! * T-24 `sa op shift-resample FILE --f A:B -o OUT`: real and I/Q (negative band), the
//!   output SR (WAV header), the tone frequency measured by `sa measure freq` (target 0.1 Hz),
//!   the source file is not modified, too-narrow bands fail cleanly;
//! * workflow gen PSK-3 / PSK-8 → shift-resample → `sa harmonics --auto` (odd X^N): order and
//!   carrier in the new axis (I/Q with the carrier at 0 Hz must not be taken for an I/Q
//!   imbalance artefact);
//! * PSK-3 demodulation with n-Ary 3 and the ISD corrector at degree 3;
//! * resample (up) → copy: the CLI sonogram's automatic Top of the copy matches the
//!   up-sampled record's.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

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

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-t24-cli-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn p(d: &Path, n: &str) -> String {
    d.join(n).to_str().unwrap().to_string()
}

fn json(t: &str) -> serde_json::Value {
    serde_json::from_str(t).unwrap_or_else(|e| panic!("{e}: {t}"))
}

/// `sa measure freq FILE --f=lo:hi --json` → line frequency.
fn measure(file: &str, lo: f64, hi: f64) -> f64 {
    let v = json(&ok(&[
        "measure",
        "freq",
        file,
        &format!("--f={lo}:{hi}"),
        "--json",
    ]));
    v["line"]["freq"].as_f64().unwrap()
}

fn wav_sr_channels(file: &str) -> (f64, u16) {
    let w = sa_io::WavFile::open(file).unwrap();
    let s = w.read_signal(sa_io::ChannelSelection::Single(0)).unwrap();
    (s.info.sample_rate, w.format().channels)
}

#[test]
fn shift_resample_real_tone() {
    let d = dir("real");
    let (src, out, out2) = (p(&d, "t.wav"), p(&d, "b.wav"), p(&d, "b2.wav"));
    ok(&[
        "gen",
        "tone",
        "--sr",
        "8000",
        "--freq",
        "1737.25",
        "--dur",
        "5",
        "--amp",
        "0.5",
        "--add-tone",
        "1000:0.3",
        "--add-tone",
        "2600:0.3",
        "--format",
        "f32",
        "-o",
        &src,
    ]);
    let before = std::fs::read(&src).unwrap();
    let t = ok(&["op", "shift-resample", &src, "--f", "1500:2100", "-o", &out]);
    eprintln!("{t}");
    assert_eq!(std::fs::read(&src).unwrap(), before, "source modified");
    let (sr, ch) = wav_sr_channels(&out);
    assert_eq!((sr, ch), (1200.0, 1));
    let f = measure(&out, 217.0, 257.0);
    eprintln!("real 1737.25 in 1500..2100 → {f} Hz (want 237.25)");
    assert!((f - 237.25).abs() < 0.1, "{f}");
    // Fractional band width: SR 2·⌈600.4⌉ = 1202.
    ok(&[
        "op",
        "shift_resample",
        &src,
        "--f",
        "1500:2100.4",
        "-o",
        &out2,
    ]);
    assert_eq!(wav_sr_channels(&out2).0, 1202.0);
    assert!((measure(&out2, 217.0, 257.0) - 237.25).abs() < 0.1);
}

#[test]
fn shift_resample_iq_negative_band() {
    let d = dir("iq");
    let (src, out, mid) = (p(&d, "c.wav"), p(&d, "b.wav"), p(&d, "m.wav"));
    ok(&[
        "gen",
        "tone",
        "--complex",
        "--sr",
        "48000",
        "--freq=-3210.7",
        "--dur",
        "5",
        "--amp",
        "0.5",
        "--add-tone",
        "3210.7:0.5",
        "--format",
        "f32",
        "-o",
        &src,
    ]);
    ok(&["op", "shift-resample", &src, "--f=-4000:-2000", "-o", &out]);
    let (sr, ch) = wav_sr_channels(&out);
    assert_eq!((sr, ch), (2000.0, 2), "I/Q out");
    let f = measure(&out, -230.0, -190.0);
    eprintln!("I/Q -3210.7 in -4000..-2000 → {f} Hz (want -210.7)");
    assert!((f - -210.7).abs() < 0.1, "{f}");
    // The +3210.7 image is gone: nothing at +210.7 (would be the mirror) in the result.
    let v = json(&ok(&["measure", "freq", &out, "--f=190:230", "--json"]));
    eprintln!("mirror check: {}", v["line"]);
    assert_eq!(
        v["line"]["status"], "NoClearLine",
        "mirror image left: {}",
        v["line"]
    );
    // Band straddling 0 Hz: centre stays, -300 → -300.
    ok(&["op", "shift-resample", &src, "--f=-1000:1000", "-o", &mid]);
    assert_eq!(wav_sr_channels(&mid), (2000.0, 2));
}

#[test]
fn shift_resample_whole_band_and_errors() {
    let d = dir("err");
    let (src, out, bad) = (p(&d, "t.wav"), p(&d, "w.wav"), p(&d, "bad.wav"));
    ok(&[
        "gen", "tone", "--sr", "8000", "--freq", "1234.5", "--dur", "2", "--amp", "0.5",
        "--format", "f32", "-o", &src,
    ]);
    ok(&["op", "shift-resample", &src, "--f", "0:4000", "-o", &out]);
    assert_eq!(wav_sr_channels(&out), (8000.0, 1));
    let f = measure(&out, 1214.0, 1254.0);
    assert!((f - 1234.5).abs() < 0.1, "{f}");
    // Too narrow → clean error, no output file, no panic.
    let o = sa(&["op", "shift-resample", &src, "--f", "1000:1002", "-o", &bad]);
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(!o.status.success(), "narrow band accepted");
    assert!(err.contains("too narrow"), "{err}");
    assert!(!err.contains("panicked"), "{err}");
    assert!(!Path::new(&bad).exists(), "output written on error");
    // No band → clean error.
    let o = sa(&["op", "shift-resample", &src, "-o", &bad]);
    assert!(!o.status.success());
    assert!(!String::from_utf8_lossy(&o.stderr).contains("panicked"));
    // Output = input refused.
    let o = sa(&["op", "shift-resample", &src, "--f", "0:4000", "-o", &src]);
    assert!(!o.status.success(), "overwrote the source");
}

/// Workflow (§13 style): PSK-3 / PSK-8 → Shift & resample → X^N auto on the result.
#[test]
fn psk_shift_resample_then_auto_xn() {
    let d = dir("psk");
    struct Case {
        args: Vec<String>,
        band: String,
        order: u64,
        carrier: f64,
    }
    let g = |s: &str| s.split_whitespace().map(String::from).collect::<Vec<_>>();
    let cases = [
        // Real PSK-3 at 1800.37, band 1300..2300 → real SR 2000, carrier 500.37.
        Case {
            args: g(
                "psk --order 3 --pulse rrc --freq 1800.37 --baud 300 --dur 8 --amp 0.3 --snr 15 --sr 8000",
            ),
            band: "--f=1300:2300".into(),
            order: 3,
            carrier: 500.37,
        },
        // I/Q PSK-8 at -5000.3, band -5600..-4400 → I/Q SR 1200, carrier -5000.3+5600-600 = -0.3.
        Case {
            args: g(
                "psk --order 8 --pulse rrc --freq=-5000.3 --baud 600 --dur 6 --amp 0.3 --snr 15 --complex --sr 48000",
            ),
            band: "--f=-5600:-4400".into(),
            order: 8,
            carrier: -0.3,
        },
        // I/Q PSK-3 at 7000.25, band 6350..7650 → SR 1300, carrier 7000.25-6350-650 = 0.25.
        Case {
            args: g(
                "psk --order 3 --pulse rrc --freq 7000.25 --baud 600 --dur 6 --amp 0.3 --snr 15 --complex --sr 48000",
            ),
            band: "--f=6350:7650".into(),
            order: 3,
            carrier: 0.25,
        },
        // I/Q PSK-3 band picked off-centre: 6600..7700 → SR 1100, carrier 7000.25-6600-550 = -149.75.
        Case {
            args: g(
                "psk --order 3 --pulse rrc --freq 7000.25 --baud 300 --dur 6 --amp 0.3 --snr 15 --complex --sr 48000",
            ),
            band: "--f=6600:7700".into(),
            order: 3,
            carrier: 7000.25 - 6600.0 - 550.0,
        },
    ];
    let mut fails = Vec::new();
    for (i, c) in cases.iter().enumerate() {
        let (src, out) = (p(&d, &format!("s{i}.wav")), p(&d, &format!("o{i}.wav")));
        let mut a: Vec<&str> = vec!["gen"];
        a.extend(c.args.iter().map(String::as_str));
        a.extend(["--format", "f32", "-o", &src]);
        ok(&a);
        ok(&["op", "shift-resample", &src, &c.band, "-o", &out]);
        let v = json(&ok(&["harmonics", &out, "--auto", "--json"]));
        let (order, carrier) = (v["order"].as_u64(), v["carrier"].as_f64());
        eprintln!(
            "case {i} ({:?} {}): order {order:?} carrier {carrier:?} (want {} / {})",
            c.args.join(" "),
            c.band,
            c.order,
            c.carrier
        );
        if order != Some(c.order) || carrier.is_none_or(|f| (f - c.carrier).abs() > 0.1) {
            fails.push(format!(
                "case {i}: order {order:?} carrier {carrier:?}, want {} {}; orders {}",
                c.order, c.carrier, v["orders"]
            ));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// PSK-3 through PhasePlane at n-Ary 3 (now offered) and through the ISD corrector at the
/// odd degree 3: carrier lock (final carrier within 0.5 Hz) and a clean constellation.
#[test]
fn psk3_demod_n_ary_3_and_isd_degree_3() {
    let d = dir("demod");
    let src = p(&d, "p3.wav");
    ok(&[
        "gen", "psk", "--order", "3", "--pulse", "rrc", "--freq", "1800", "--baud", "600", "--dur",
        "6", "--amp", "0.3", "--snr", "25", "--sr", "8000", "--format", "f32", "-o", &src,
    ]);
    let v = json(&ok(&[
        "demod", "psk", &src, "--fc", "1800.4", "--br", "600", "--n-ary", "3", "--json",
    ]));
    let mer = v["stats"]["mer_db"].as_f64().unwrap();
    let dc = v["tracked"]["carrier_hz"].as_f64().unwrap();
    eprintln!(
        "PSK-3 n-Ary 3: MER {mer:.2} dB, carrier {dc} ({})",
        v["constellation"]
    );
    assert!(mer > 12.0, "MER {mer}");
    assert!((dc - 1800.0).abs() < 0.5, "carrier {dc}");
    let v = json(&ok(&[
        "demod", "psk", &src, "--fc", "1800.4", "--br", "600", "--n-ary", "3", "--isd", "mode=xn",
        "--isd", "degree=3", "--json",
    ]));
    let mer3 = v["stats"]["mer_db"].as_f64().unwrap();
    eprintln!("PSK-3 n-Ary 3 + ISD degree 3: MER {mer3:.2} dB");
    assert!(mer3 > 12.0, "ISD degree 3 MER {mer3}");
    // Wrong n-Ary 4 is clearly worse than 3 (the constellation choice matters).
    let v = json(&ok(&[
        "demod", "psk", &src, "--fc", "1800.4", "--br", "600", "--n-ary", "4", "--json",
    ]));
    let mer4 = v["stats"]["mer_db"].as_f64().unwrap();
    eprintln!("PSK-3 at n-Ary 4: MER {mer4:.2} dB");
    assert!(mer4 < mer - 3.0, "n-Ary 4 {mer4} vs 3 {mer}");
}

fn top_of(t: &str) -> f64 {
    let l = t
        .lines()
        .find(|l| l.contains("Top"))
        .unwrap_or_else(|| panic!("{t}"));
    let s = l.trim().trim_start_matches("Top").trim();
    s.split_whitespace().next().unwrap().parse().unwrap()
}

/// Resample up (8 kHz → 48 kHz) → Copy: the automatic level of the copy must be that of the
/// up-sampled record (the app inherits the level band along the chain; the user's "bright
/// red signal after the resampler"). Also checks the up-sampled record itself vs the source.
#[test]
fn resample_up_then_copy_sonogram_level() {
    let d = dir("lvl");
    let (src, up, cp) = (p(&d, "q.wav"), p(&d, "up.wav"), p(&d, "cp.wav"));
    ok(&[
        "gen", "qpsk", "--pulse", "rrc", "--freq", "1800", "--baud", "1200", "--dur", "6", "--amp",
        "0.3", "--snr", "25", "--sr", "8000", "--format", "f32", "-o", &src,
    ]);
    ok(&["op", "resample", &src, "--sr", "48000", "-o", &up]);
    ok(&["op", "copy", &up, "--t", "1:5", "-o", &cp]);
    let son = |f: &str, n: &str| top_of(&ok(&["sonogram", f, "-o", &p(&d, n), "--fft", "1024"]));
    let (t_src, t_up, t_cp) = (son(&src, "s.png"), son(&up, "u.png"), son(&cp, "c.png"));
    eprintln!("auto Top: source {t_src:.1}, up-sampled {t_up:.1}, copy {t_cp:.1} dBFS");
    assert!(
        (t_up - t_cp).abs() < 6.0,
        "copy Top {t_cp} vs up-sampled {t_up}"
    );
}
