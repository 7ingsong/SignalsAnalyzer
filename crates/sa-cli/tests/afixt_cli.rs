//! Tester suite for the CLI analyst fixes (synthetic signals with known parameters only):
//! `op --t` on whole-record vs. time operations (T-3, T-10, T-18, T-22), `count-freqs` FSK-2
//! vs. 3/4-FSK (D-22, D-32), `measure spectrum` clean peaks and occupied bandwidth (SP-1,
//! SP-2), the automatic sonogram Shear and `--f` crop, `-o /dev/null`, `demod --f` and the
//! MER floor (P-20), the WAV junk-chunk summary (F-1).

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use sa_core::Samples;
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
    assert!(
        !o.status.success(),
        "sa {args:?} unexpectedly succeeded:\n{}",
        String::from_utf8_lossy(&o.stdout)
    );
    assert!(!err.contains("panicked"), "sa {args:?} panicked:\n{err}");
    err
}

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-afixt-{tag}-{}", std::process::id()));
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

fn read_real(p: &Path) -> Vec<f32> {
    let w = WavFile::open(p).unwrap();
    real(&w.read(ChannelSelection::Single(0)).unwrap())
}

fn rms(x: &[f32]) -> f64 {
    (x.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / x.len().max(1) as f64).sqrt()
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

/// 4 s at 8 kHz: a 1000 Hz tone for 0…2 s, then a 2000 Hz tone for 2…4 s (amplitude 0.5).
fn two_halves(sr: f64) -> Samples {
    let a = real(&sa_gen::tone(sr, 16_000, 1000.0, 0.5, 0.0));
    let b = real(&sa_gen::tone(sr, 16_000, 2000.0, 0.5, 0.0));
    Samples::Real(a.into_iter().chain(b).collect::<Vec<_>>().into())
}

// ---------------------------------------------------------------------------------------
// op --t (T-3, T-18): whole-record operations run on the fragment cut first.
// ---------------------------------------------------------------------------------------

/// For each whole-record operation, `op X --t A:B` is exactly `op copy --t A:B` then `op X`
/// (same samples), and the result holds only the fragment's content: the band of the other
/// half of the record is empty.
#[test]
fn op_t_whole_record_ops_equal_copy_then_op() {
    let d = dir("opt");
    let sr = 8000.0;
    let f = wav(&d, "halves.wav", &two_halves(sr), sr);
    let frag = d.join("frag.wav");
    // Odd start sample (8001) so a (−1)ⁿ inversion or a shift phase would show a mismatch.
    let t = "1.000125:1.750125";
    ok(&["op", "copy", s(&f), "--t", t, "-o", s(&frag)]);
    assert_eq!(read_real(&frag).len(), 6000);
    let cases: [(&str, &[&str]); 7] = [
        ("remove_dc", &[]),
        ("filter", &["--f", "900:1100"]),
        ("remove_band", &["--f", "900:1100"]),
        ("invert", &[]),
        ("shift", &["--param", "hz=250"]),
        ("resample", &["--sr", "6000"]),
        ("limiter", &[]),
    ];
    for (name, extra) in cases {
        let a = d.join(format!("{name}_t.wav"));
        let b = d.join(format!("{name}_c.wav"));
        let mut args = vec!["op", name, s(&f), "--t", t];
        args.extend_from_slice(extra);
        args.extend_from_slice(&["-o", s(&a)]);
        let out = ok(&args);
        assert!(out.contains("\"time\":[8001,14001]"), "{name}: {out}");
        assert!(out.contains("1–1.75 s"), "{name}: {out}");
        let mut args = vec!["op", name, s(&frag)];
        args.extend_from_slice(extra);
        args.extend_from_slice(&["-o", s(&b)]);
        ok(&args);
        let (ya, yb) = (read_real(&a), read_real(&b));
        assert_eq!(ya.len(), yb.len(), "{name}");
        let n = if name == "resample" { 4500 } else { 6000 };
        assert_eq!(ya.len(), n, "{name}");
        let dmax = ya
            .iter()
            .zip(&yb)
            .map(|(p, q)| (p - q).abs())
            .fold(0.0f32, f32::max);
        assert!(dmax < 1e-6, "{name}: max diff {dmax}");
    }
    // Golden (Remove DC, T-3): the fragment's own mean is removed, not the record's. A DC
    // of 0.1 in 0…2 s and 0.3 in 2…4 s (record mean 0.2): --t 2.5:3.5 → mean 0.
    let halves = real(&two_halves(sr));
    let dc: Vec<f32> = halves
        .iter()
        .enumerate()
        .map(|(i, v)| v + if i < 16_000 { 0.1 } else { 0.3 })
        .collect();
    let fdc = wav(&d, "dc.wav", &Samples::Real(dc.into()), sr);
    let o = d.join("dc_o.wav");
    ok(&["op", "remove_dc", s(&fdc), "--t", "2.5:3.5", "-o", s(&o)]);
    let y = read_real(&o);
    assert_eq!(y.len(), 8000);
    let mean = y.iter().map(|v| f64::from(*v)).sum::<f64>() / y.len() as f64;
    assert!(mean.abs() < 1e-5, "mean after remove_dc --t: {mean}");
    // Golden: the 2000 Hz band of the 1000 Hz fragment is empty (the whole record would have
    // the 2000 Hz half); the 1000 Hz band keeps the tone (RMS 0.5/√2).
    let o = d.join("o.wav");
    ok(&[
        "op",
        "filter",
        s(&f),
        "--t",
        "0.5:1.5",
        "--f",
        "1900:2100",
        "-o",
        s(&o),
    ]);
    let y = read_real(&o);
    assert_eq!(y.len(), 8000);
    assert!(rms(&y[1000..7000]) < 0.01, "rms {}", rms(&y[1000..7000]));
    ok(&[
        "op",
        "filter",
        s(&f),
        "--t",
        "0.5:1.5",
        "--f",
        "900:1100",
        "-o",
        s(&o),
    ]);
    let r = rms(&read_real(&o)[1000..7000]);
    assert!((r - 0.5 / 2f64.sqrt()).abs() < 0.01, "rms {r}");
    std::fs::remove_dir_all(&d).ok();
}

/// Time operations (uses_time) read the V markers themselves: their result is the
/// fragment's, and the ACF / its peak list see only the fragment. 0…2 s holds 100 Hz
/// (period 80 samples), 2…4 s 125 Hz (period 64).
#[test]
fn op_t_on_time_operations() {
    let d = dir("optime");
    let sr = 8000.0;
    let a = real(&sa_gen::tone(sr, 16_000, 100.0, 0.5, 0.0));
    let b = real(&sa_gen::tone(sr, 16_000, 125.0, 0.5, 0.0));
    let x = Samples::Real(a.into_iter().chain(b).collect::<Vec<_>>().into());
    let f = wav(&d, "x.wav", &x, sr);
    let acf = |t: &str| {
        ok(&[
            "op",
            "acf",
            s(&f),
            "--t",
            t,
            "--param",
            "max_lag=0.03",
            "--peaks",
            "2",
            "-o",
            "/dev/null",
        ])
    };
    let t = acf("0.5:1.5");
    assert!(t.contains("1. 80 samples (10.000 ms)"), "{t}");
    assert!(t.contains("2. 160 samples (20.000 ms)"), "{t}");
    assert!((num_after(&t, "1/lag ") - 100.0).abs() < 0.01, "{t}");
    let t = acf("2.5:3.5");
    assert!(t.contains("1. 64 samples (8.000 ms)"), "{t}");
    assert!((num_after(&t, "1/lag ") - 125.0).abs() < 0.01, "{t}");
    // Inverted --t is the same interval.
    assert_eq!(acf("3.5:2.5"), t);
    // ACF length: max_lag 0.03 s → 241 lags.
    let o = d.join("acf.wav");
    ok(&[
        "op",
        "acf",
        s(&f),
        "--t",
        "2.5:3.5",
        "--param",
        "max_lag=0.03",
        "-o",
        s(&o),
    ]);
    assert_eq!(read_real(&o).len(), 241);
    // Envelope / phase detector: the fragment's length; the detector reads 125 Hz.
    let o = d.join("env.wav");
    ok(&["op", "envelope", s(&f), "--t", "2.25:3", "-o", s(&o)]);
    assert_eq!(read_real(&o).len(), 6000);
    let pd = d.join("pd.wav");
    ok(&[
        "op",
        "phase_detector",
        s(&f),
        "--t",
        "2.5:3.5",
        "--f",
        "50:200",
        "-o",
        s(&pd),
    ]);
    let y = read_real(&pd);
    assert_eq!(y.len(), 8000);
    let mut mid = y[2000..6000].to_vec();
    mid.sort_by(f32::total_cmp);
    let med = f64::from(mid[mid.len() / 2]);
    assert!((med - 125.0).abs() < 1.0, "phase detector median {med}");
    // CCF: lags of the peaks relative to the fragment, ±1 period of 125 Hz (64 samples).
    let t = ok(&[
        "op",
        "ccf",
        s(&f),
        "--t",
        "3:3.02",
        "--peaks",
        "2",
        "-o",
        "/dev/null",
    ]);
    assert!(
        t.contains("+64 samples") && t.contains("-64 samples"),
        "{t}"
    );
    std::fs::remove_dir_all(&d).ok();
}

/// `op acf --peaks 0` lists no peak (not every local maximum of the ACF).
#[test]
fn acf_peaks_zero() {
    let d = dir("peaks0");
    let sr = 8000.0;
    let f = wav(&d, "t.wav", &sa_gen::tone(sr, 32_000, 100.0, 0.5, 0.0), sr);
    let t = ok(&["op", "acf", s(&f), "--peaks", "0", "-o", "/dev/null"]);
    let listed = t.lines().filter(|l| l.contains(" samples (")).count();
    std::fs::remove_dir_all(&d).ok();
    assert_eq!(listed, 0, "--peaks 0 listed {listed} peaks");
}

/// Edge cases of --t: inverted = normal order; partly outside → clamped; before 0 → from
/// 0; empty / wholly outside → an error for every operation (never the whole record).
#[test]
fn op_t_empty_inverted_and_clamped() {
    let d = dir("optedge");
    let sr = 8000.0;
    let f = wav(&d, "x.wav", &two_halves(sr), sr);
    let (a, b) = (d.join("a.wav"), d.join("b.wav"));
    let band = ["--f", "900:1100"];
    let run = |t: &str, o: &Path| {
        let mut args = vec!["op", "filter", s(&f), "--t", t];
        args.extend_from_slice(&band);
        args.extend_from_slice(&["-o", s(o)]);
        ok(&args)
    };
    run("1:2.5", &a);
    run("2.5:1", &b);
    assert_eq!(read_real(&a), read_real(&b));
    // Partly outside: 3…4 s (8000 samples).
    let t = run("3:10", &a);
    assert!(t.contains("Wrote 8000 real samples"), "{t}");
    assert!(t.contains("\"time\":[24000,32000]"), "{t}");
    // Starting before 0: 0…0.5 s.
    let t = run("-1:0.5", &a);
    assert!(t.contains("Wrote 4000 real samples"), "{t}");
    // --t covering the whole record: no cut, the whole record.
    let t = run("0:4", &a);
    assert!(t.contains("Wrote 32000 real samples"), "{t}");
    // Empty / outside: an error naming --t (whole-record operations).
    for t in ["1:1", "5:6"] {
        for op in [
            &["filter", "--f", "900:1100"][..],
            &["invert"],
            &["resample", "--sr", "4000"],
        ] {
            let mut args = vec!["op", op[0], s(&f), "--t", t];
            args.extend_from_slice(&op[1..]);
            args.extend_from_slice(&["-o", s(&a)]);
            let e = fails(&args);
            assert!(e.contains("--t"), "{op:?} --t {t}: {e}");
        }
    }
    std::fs::remove_dir_all(&d).ok();
}

/// Empty / outside --t on the time operations (copy, envelope, ACF): an error too, as for
/// the whole-record operations — not a silent run over the whole record.
#[test]
fn op_t_empty_on_time_operations_is_an_error() {
    let d = dir("opttime-empty");
    let sr = 8000.0;
    let f = wav(&d, "x.wav", &two_halves(sr), sr);
    let o = d.join("o.wav");
    let mut report = Vec::new();
    for op in ["copy", "envelope", "acf", "ccf", "phase_detector"] {
        for t in ["1:1", "5:6"] {
            let mut args = vec!["op", op, s(&f), "--t", t];
            if op == "phase_detector" {
                args.extend_from_slice(&["--f", "900:1100"]);
            }
            args.extend_from_slice(&["-o", s(&o)]);
            let r = sa(&args);
            let err = String::from_utf8_lossy(&r.stderr).to_string();
            assert!(!err.contains("panicked"), "{op} --t {t}: {err}");
            if r.status.success() {
                report.push(format!(
                    "op {op} --t {t}: succeeded: {}",
                    String::from_utf8_lossy(&r.stdout)
                        .lines()
                        .next()
                        .unwrap_or("")
                ));
            }
        }
    }
    assert!(report.is_empty(), "{}", report.join("\n"));
    std::fs::remove_dir_all(&d).ok();
}

/// `-o /dev/null`: computed and reported, nothing written; also with --format sigmf (no
/// `/dev/null.sigmf-*` attempted) and for the sonogram.
#[test]
fn dev_null_discards() {
    let d = dir("null");
    let sr = 8000.0;
    let f = wav(&d, "x.wav", &two_halves(sr), sr);
    let before = std::fs::read(&f).unwrap();
    let t = ok(&["op", "filter", s(&f), "--f", "900:1100", "-o", "/dev/null"]);
    assert!(t.contains("32000 real samples"), "{t}");
    let t = ok(&[
        "op",
        "copy",
        s(&f),
        "--t",
        "1:2",
        "--format",
        "sigmf",
        "-o",
        "/dev/null",
    ]);
    assert!(t.contains("8000 real samples"), "{t}");
    let t = ok(&["sonogram", s(&f), "-o", "/dev/null"]);
    assert!(t.contains("sonogram") && t.contains("/dev/null"), "{t}");
    // The source is untouched and nothing new appeared next to it.
    assert_eq!(std::fs::read(&f).unwrap(), before);
    let names: Vec<_> = std::fs::read_dir(&d)
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    assert_eq!(names.len(), 1, "{names:?}");
    std::fs::remove_dir_all(&d).ok();
}

// ---------------------------------------------------------------------------------------
// count-freqs: FSK-2 levels vs. 3/4-FSK (D-22, D-32).
// ---------------------------------------------------------------------------------------

fn fsk_pd(d: &Path, name: &str, levels: u32, shift: f64, snr: Option<f64>) -> PathBuf {
    let sr = 8000.0;
    let fp = sa_gen::FskParams {
        sample_rate: sr,
        carrier: 1500.0,
        shift,
        levels,
        baud: 100.0,
        len: 8000 * 8,
        amp: 0.5,
        complex: false,
        seed: 21 + u64::from(levels),
    };
    let mut x = sa_gen::fsk(&fp);
    if let Some(snr) = snr {
        x = sa_gen::add_awgn(&x, snr, 7);
    }
    let f = wav(d, &format!("{name}.wav"), &x, sr);
    let pd = d.join(format!("{name}_pd.wav"));
    let half = shift * f64::from(levels) / 2.0 + 300.0;
    let band = format!("{}:{}", 1500.0 - half, 1500.0 + half);
    ok(&[
        "op",
        "phase_detector",
        s(&f),
        "--f",
        &band,
        "--param",
        "br=100",
        "-o",
        s(&pd),
    ]);
    pd
}

/// FSK-2 at several shifts and SNRs: the levels (carrier ± shift/2) and the shift, within
/// 2 % of the shift; JSON `ok`, `few_levels` 2, `levels`.
#[test]
fn count_freqs_fsk2_golden() {
    let d = dir("cf2");
    for (shift, snr) in [(170.0, None), (400.0, Some(20.0)), (850.0, Some(10.0))] {
        let pd = fsk_pd(&d, &format!("f2_{shift}"), 2, shift, snr);
        let (lo, hi) = (1500.0 - shift / 2.0 + 4.0, 1500.0 + shift / 2.0 - 3.0);
        let (lo, hi) = (format!("{lo}"), format!("{hi}"));
        let t = ok(&["count-freqs", s(&pd), "--lo", &lo, "--hi", &hi]);
        assert!(t.contains("2 levels only") && t.contains("FSK-2"), "{t}");
        let got = num_after(&t, "shift");
        assert!(
            (got - shift).abs() < 0.02 * shift,
            "shift {shift} snr {snr:?}: {got}\n{t}"
        );
        let j = ok(&["count-freqs", s(&pd), "--lo", &lo, "--hi", &hi, "--json"]);
        let v: serde_json::Value = serde_json::from_str(&j).unwrap();
        assert_eq!(v["ok"], true, "{j}");
        assert_eq!(v["few_levels"], 2, "{j}");
        let l = v["levels"].as_array().expect("levels");
        assert_eq!(l.len(), 2, "{j}");
        let (l0, l1) = (l[0].as_f64().unwrap(), l[1].as_f64().unwrap());
        assert!((l0 - (1500.0 - shift / 2.0)).abs() < 0.01 * shift, "{j}");
        assert!((l1 - (1500.0 + shift / 2.0)).abs() < 0.01 * shift, "{j}");
        eprintln!("FSK-2 shift {shift} snr {snr:?}: shift {got:.3}, levels {l0:.3} / {l1:.3}");
    }
    std::fs::remove_dir_all(&d).ok();
}

/// 4-FSK with markers on its extreme tones: a normal grid of 4 (not "2 levels"); markers on
/// two neighbouring tones of the 4-FSK: an error (the outer lines veto FSK-2). 3-FSK on its
/// extremes: an error ("fewer than 4"), not FSK-2.
#[test]
fn count_freqs_fsk2_vs_3_and_4_fsk() {
    let d = dir("cf34");
    let shift = 200.0;
    let pd4 = fsk_pd(&d, "f4", 4, shift, Some(25.0));
    // Tones 1200, 1400, 1600, 1800.
    let t = ok(&["count-freqs", s(&pd4), "--lo", "1203", "--hi", "1797"]);
    assert!(!t.contains("2 levels only"), "{t}");
    let j = ok(&[
        "count-freqs",
        s(&pd4),
        "--lo",
        "1203",
        "--hi",
        "1797",
        "--json",
    ]);
    let v: serde_json::Value = serde_json::from_str(&j).unwrap();
    assert_eq!(v["ok"], true, "{j}");
    assert!(v.get("few_levels").is_none_or(|x| x.is_null()), "{j}");
    assert_eq!(v["grid"], 4, "{j}");
    for (lo, hi) in [("1200", "1400"), ("1400", "1600"), ("1600", "1800")] {
        let e = fails(&["count-freqs", s(&pd4), "--lo", lo, "--hi", hi]);
        assert!(!e.contains("FSK-2"), "{lo}:{hi}: {e}");
        let j = sa(&["count-freqs", s(&pd4), "--lo", lo, "--hi", hi, "--json"]);
        assert!(!j.status.success());
        let v: serde_json::Value = serde_json::from_slice(&j.stdout).unwrap();
        assert_eq!(v["ok"], false, "{v}");
    }
    let pd3 = fsk_pd(&d, "f3", 3, shift, Some(25.0));
    // Tones 1300, 1500, 1700.
    for (lo, hi) in [("1302", "1698"), ("1300", "1500"), ("1500", "1700")] {
        let e = fails(&["count-freqs", s(&pd3), "--lo", lo, "--hi", hi]);
        assert!(!e.contains("2 levels only"), "3-FSK {lo}:{hi}: {e}");
    }
    std::fs::remove_dir_all(&d).ok();
}

// ---------------------------------------------------------------------------------------
// measure spectrum: clean peaks (SP-2), occupied bandwidth (SP-1).
// ---------------------------------------------------------------------------------------

/// The peak lines `  N. <freq> Hz …` of a text report.
fn peak_freqs(t: &str) -> Vec<f64> {
    t.lines()
        .skip_while(|l| !l.starts_with("Peaks:"))
        .skip(1)
        .filter(|l| l.trim_start().starts_with(char::is_numeric))
        .map(|l| num_after(l, "."))
        .collect()
}

/// A real signal with a DC offset: DC never listed (rank prominence and level), the tones
/// are. An I/Q signal with a carrier at 0 Hz: the 0 Hz line is listed first.
#[test]
fn spectrum_real_dc_dropped_iq_zero_line_kept() {
    let d = dir("dc");
    let sr = 8000.0;
    let n = 8000 * 6;
    let t1 = real(&sa_gen::tone(sr, n, 700.0, 0.1, 0.0));
    let t2 = real(&sa_gen::tone(sr, n, 1900.0, 0.05, 0.0));
    let y: Vec<f32> = (0..n).map(|i| 0.4 + t1[i] + t2[i]).collect();
    let f = wav(&d, "real.wav", &Samples::Real(y.into()), sr);
    for rank in ["prominence", "level"] {
        let t = ok(&["measure", "spectrum", s(&f), "--rank", rank, "--peaks", "4"]);
        let p = peak_freqs(&t);
        assert!(p.len() >= 2, "{rank}: {t}");
        // The two tones lead (level: the stronger 700 Hz first; prominence: either order).
        let mut two = [p[0], p[1]];
        if rank == "level" {
            assert!((two[0] - 700.0).abs() < 0.5, "{rank}: {t}");
        }
        two.sort_by(f64::total_cmp);
        assert!((two[0] - 700.0).abs() < 0.5, "{rank}: {t}");
        assert!((two[1] - 1900.0).abs() < 0.5, "{rank}: {t}");
        assert!(p.iter().all(|f| *f >= 2.0), "{rank}: DC listed\n{t}");
    }
    // I/Q: a strong carrier at 0 Hz and a weaker line at −1200 Hz.
    let c = sa_gen::complex_tone(sr, n, 0.0, 0.4);
    let e = sa_gen::complex_tone(sr, n, -1200.0, 0.05);
    let z: Vec<_> = c
        .as_complex()
        .unwrap()
        .iter()
        .zip(e.as_complex().unwrap().iter())
        .map(|(a, b)| a + b)
        .collect();
    let fiq = wav(&d, "iq.wav", &Samples::Complex(z.into()), sr);
    for rank in ["prominence", "level"] {
        let t = ok(&[
            "measure",
            "spectrum",
            s(&fiq),
            "--iq",
            "--rank",
            rank,
            "--peaks",
            "3",
        ]);
        let p = peak_freqs(&t);
        assert!(p.len() >= 2, "{rank}: {t}");
        assert!(p[0].abs() < 0.5, "{rank}: 0 Hz line not first\n{t}");
        assert!(p.iter().any(|f| (f + 1200.0).abs() < 0.5), "{rank}: {t}");
    }
    // I/Q JSON: the 0 Hz line is in the peak list.
    let j = ok(&["measure", "spectrum", s(&fiq), "--iq", "--json"]);
    let v: serde_json::Value = serde_json::from_str(&j).unwrap();
    let f0 = v["peaks"][0]["freq_hz"].as_f64().unwrap();
    assert!(f0.abs() < 0.5, "{j}");
    std::fs::remove_dir_all(&d).ok();
}

/// A spectrum without any line (white noise): with prominence ranking the list may be
/// empty and then says so; nothing below 2 Hz or at the Nyquist edge with level ranking.
#[test]
fn spectrum_noise_edges() {
    let d = dir("noise");
    let sr = 8000.0;
    let x = sa_gen::white_noise(8000 * 4, 0.2, false, 5);
    let f = wav(&d, "n.wav", &x, sr);
    let t = ok(&["measure", "spectrum", s(&f), "--peaks", "5"]);
    let p = peak_freqs(&t);
    if p.is_empty() {
        assert!(t.contains("  none"), "{t}");
    }
    let t = ok(&[
        "measure",
        "spectrum",
        s(&f),
        "--rank",
        "level",
        "--peaks",
        "20",
    ]);
    let p = peak_freqs(&t);
    assert!(!p.is_empty(), "{t}");
    assert!(p.iter().all(|f| *f >= 2.0 && *f <= 4000.0 - 2.0), "{t}");
    std::fs::remove_dir_all(&d).ok();
}

/// Occupied bandwidth of band-limited white noise 1000…2000 Hz (a steep Filter): 99 % power,
/// −10 dB and −3 dB widths near 1000 Hz; inside a narrower --f band they stay in the band.
#[test]
fn occupied_bandwidth_of_known_band() {
    let d = dir("obw");
    let sr = 8000.0;
    let x = sa_gen::white_noise(8000 * 16, 0.3, false, 11);
    let f = wav(&d, "n.wav", &x, sr);
    let bl = d.join("bl.wav");
    ok(&["op", "filter", s(&f), "--f", "1000:2000", "-o", s(&bl)]);
    let j = ok(&["measure", "spectrum", s(&bl), "--json"]);
    let v: serde_json::Value = serde_json::from_str(&j).unwrap();
    let o = &v["occupied_bandwidth"];
    let g = |k: &str, e: &str| o[k][e].as_f64().unwrap();
    eprintln!(
        "OBW 1000…2000 Hz noise: −3 dB {:.2} ({:.2}–{:.2}), −10 dB {:.2} ({:.2}–{:.2}), 99 % {:.2} ({:.2}–{:.2})",
        g("x3_db", "bw"),
        g("x3_db", "lo"),
        g("x3_db", "hi"),
        g("x10_db", "bw"),
        g("x10_db", "lo"),
        g("x10_db", "hi"),
        g("p99", "bw"),
        g("p99", "lo"),
        g("p99", "hi")
    );
    for k in ["x3_db", "x10_db", "p99"] {
        assert!((g(k, "lo") - 1000.0).abs() < 30.0, "{k}: {j}");
        assert!((g(k, "hi") - 2000.0).abs() < 30.0, "{k}: {j}");
        assert!((g(k, "bw") - (g(k, "hi") - g(k, "lo"))).abs() < 1e-9, "{k}");
    }
    // Nesting: −3 dB ⊆ −10 dB.
    assert!(g("x10_db", "lo") <= g("x3_db", "lo") && g("x10_db", "hi") >= g("x3_db", "hi"));
    // The peak bin is inside the band.
    let pk = o["peak_hz"].as_f64().unwrap();
    assert!((1000.0..=2000.0).contains(&pk), "{j}");
    // A narrower H band: every edge inside it.
    let j = ok(&["measure", "spectrum", s(&bl), "--f", "1200:1500", "--json"]);
    let v: serde_json::Value = serde_json::from_str(&j).unwrap();
    let o = &v["occupied_bandwidth"];
    for k in ["x3_db", "x10_db", "p99"] {
        let (lo, hi) = (o[k]["lo"].as_f64().unwrap(), o[k]["hi"].as_f64().unwrap());
        assert!(lo >= 1199.0 && hi <= 1501.0 && hi > lo, "{k}: {j}");
    }
    // 99 % of flat noise over the band ≈ the band.
    let p99 = o["p99"]["bw"].as_f64().unwrap();
    assert!((p99 - 300.0).abs() < 10.0, "{j}");
    // Text: the line is printed with the same numbers.
    let t = ok(&["measure", "spectrum", s(&bl), "--f", "1200:1500"]);
    assert!(t.contains("Occupied bandwidth: −3 dB"), "{t}");
    assert!(t.contains("99 % power"), "{t}");
    // A band of fewer than 3 bins: no occupied bandwidth (JSON null), no failure.
    let j = ok(&[
        "measure",
        "spectrum",
        s(&bl),
        "--f",
        "1500:1500.5",
        "--json",
    ]);
    let v: serde_json::Value = serde_json::from_str(&j).unwrap();
    assert!(v["occupied_bandwidth"].is_null(), "{j}");
    std::fs::remove_dir_all(&d).ok();
}

/// Occupied bandwidth of an I/Q signal: band-limited complex noise −500…+1500 Hz (a complex
/// multitone grid) is measured on both sides of 0 Hz.
#[test]
fn occupied_bandwidth_iq() {
    let d = dir("obwiq");
    let sr = 8000.0;
    let n = 8000 * 8;
    let mut z = vec![num_complex_zero(); n];
    for k in 0..400 {
        let fq = -500.0 + 5.0 * f64::from(k);
        let ph = f64::from(k * k) * 0.37;
        for (i, v) in z.iter_mut().enumerate() {
            let a = std::f64::consts::TAU * fq * i as f64 / sr + ph;
            v.re += (0.01 * a.cos()) as f32;
            v.im += (0.01 * a.sin()) as f32;
        }
    }
    let f = wav(&d, "iq.wav", &Samples::Complex(z.into()), sr);
    let j = ok(&["measure", "spectrum", s(&f), "--iq", "--json"]);
    let v: serde_json::Value = serde_json::from_str(&j).unwrap();
    let o = &v["occupied_bandwidth"];
    let (lo, hi) = (
        o["p99"]["lo"].as_f64().unwrap(),
        o["p99"]["hi"].as_f64().unwrap(),
    );
    assert!(
        (lo + 500.0).abs() < 15.0 && (hi - 1495.0).abs() < 15.0,
        "{j}"
    );
    let bw10 = o["x10_db"]["bw"].as_f64().unwrap();
    assert!((bw10 - 1995.0).abs() < 20.0, "{j}");
    std::fs::remove_dir_all(&d).ok();
}

fn num_complex_zero() -> sa_core::Complex32 {
    sa_core::Complex32::new(0.0, 0.0)
}

// ---------------------------------------------------------------------------------------
// sonogram: automatic hop, --f crop.
// ---------------------------------------------------------------------------------------

/// FFT columns as the STFT counts them (independent of the CLI).
fn columns(len: usize, fft: usize, hop: usize) -> usize {
    if len <= fft {
        1
    } else {
        (1 + (len - fft).div_ceil(hop)).min(len.div_ceil(hop))
    }
}

/// The automatic Shear: ⌈len/1024⌉ (or ⌈len/max-width⌉) clamped to SizeFFT/8…SizeFFT; the
/// report's hop and column count match.
#[test]
fn sonogram_auto_hop_columns() {
    let d = dir("hop");
    let sr = 8000.0;
    // (samples, fft, max_width, expected hop)
    let cases: [(usize, usize, Option<usize>, usize); 6] = [
        (36_000, 1024, None, 128),        // short: SizeFFT/8
        (400_000, 1024, None, 391),       // ⌈400000/1024⌉
        (2_000_000, 1024, None, 1024),    // long: SizeFFT
        (400_000, 1024, Some(256), 1024), // ⌈400000/256⌉ = 1563 → SizeFFT
        (400_000, 4096, Some(600), 667),  // ⌈400000/600⌉
        (2000, 64, None, 8),              // tiny: SizeFFT/8
    ];
    for (len, fft, mw, hop) in cases {
        let x = sa_gen::tone(sr, len, 1000.0, 0.3, 0.0);
        let f = wav(&d, &format!("t{len}.wav"), &x, sr);
        let fft_s = fft.to_string();
        let mut args = vec!["sonogram", s(&f), "--fft", &fft_s];
        let mw_s = mw.map(|m| m.to_string());
        if let Some(m) = &mw_s {
            args.extend_from_slice(&["--max-width", m]);
        }
        args.extend_from_slice(&["-o", "/dev/null"]);
        let t = ok(&args);
        let cols = columns(len, fft, hop);
        assert!(
            t.contains(&format!("({cols} FFT columns, hop {hop} auto,")),
            "len {len} fft {fft} mw {mw:?}: expected hop {hop}, {cols} columns\n{t}"
        );
        // Width: the columns max-pooled to at most max-width (default 4096? never above).
        let w = num_after(&t, "Wrote ") as usize;
        let limit = mw.unwrap_or(usize::MAX);
        assert!(w <= limit, "{t}");
        assert_eq!(w, cols.div_ceil(cols.div_ceil(limit.min(1 << 30))), "{t}");
        eprintln!("len {len} fft {fft} max-width {mw:?}: hop {hop}, {cols} columns, {w} px");
    }
    // An explicit --hop is kept and not marked auto.
    let x = sa_gen::tone(sr, 36_000, 1000.0, 0.3, 0.0);
    let f = wav(&d, "e.wav", &x, sr);
    let t = ok(&["sonogram", s(&f), "--hop", "300", "-o", "/dev/null"]);
    assert!(
        t.contains(&format!(
            "({} FFT columns, hop 300,",
            columns(36_000, 1024, 300)
        )),
        "{t}"
    );
    // A record shorter than SizeFFT: one column, no failure.
    let x = sa_gen::tone(sr, 500, 1000.0, 0.3, 0.0);
    let f = wav(&d, "short.wav", &x, sr);
    let t = ok(&["sonogram", s(&f), "-o", "/dev/null"]);
    assert!(t.contains("(1 FFT columns"), "{t}");
    std::fs::remove_dir_all(&d).ok();
}

/// `sonogram --f`: rows of the band (inclusive bins), inverted band = same, I/Q negative
/// band, single-bin band, band between two bins / outside the spectrum → error.
#[test]
fn sonogram_band_crop() {
    let d = dir("crop");
    let sr = 8000.0;
    let x = sa_gen::tone(sr, 36_000, 1000.0, 0.3, 0.0);
    let f = wav(&d, "t.wav", &x, sr);
    // 1024-point FFT at 8 kHz: 7.8125 Hz/bin. 1000…2000 Hz → bins 128…256 (129 rows).
    let a = ok(&["sonogram", s(&f), "--f", "1000:2000", "-o", "/dev/null"]);
    assert!(a.contains("x129 sonogram"), "{a}");
    assert!(a.contains("129 bins of 513, 1000.000…2000.000 Hz"), "{a}");
    let b = ok(&["sonogram", s(&f), "--f", "2000:1000", "-o", "/dev/null"]);
    assert_eq!(a, b);
    // 1001…1999: bins 129…255 (127 rows).
    let t = ok(&["sonogram", s(&f), "--f", "1001:1999", "-o", "/dev/null"]);
    assert!(t.contains("x127 sonogram"), "{t}");
    // Max-pooled to --max-height.
    let t = ok(&[
        "sonogram",
        s(&f),
        "--f",
        "0:4000",
        "--max-height",
        "100",
        "-o",
        "/dev/null",
    ]);
    // 513 bins → factor 6 → 86 rows.
    assert!(t.contains("x86 sonogram"), "{t}");
    // Band partly beyond Nyquist: clipped to the last bin.
    let t = ok(&["sonogram", s(&f), "--f", "3900:9000", "-o", "/dev/null"]);
    // 3906.25 … 4000: bins 500…512 = 13 rows.
    assert!(t.contains("x13 sonogram"), "{t}");
    for band in ["4100:5000", "1001:1003", "-50:-10"] {
        let e = fails(&["sonogram", s(&f), "--f", band, "-o", "/dev/null"]);
        assert!(e.contains("no FFT bin"), "{band}: {e}");
    }
    // I/Q: −1000…−500 Hz → bins 384…448 of 1024 (65 rows).
    let z = sa_gen::complex_tone(sr, 36_000, -700.0, 0.3);
    let fiq = wav(&d, "iq.wav", &z, sr);
    let t = ok(&[
        "sonogram",
        s(&fiq),
        "--iq",
        "--f",
        "-1000:-500",
        "-o",
        "/dev/null",
    ]);
    assert!(t.contains("x65 sonogram"), "{t}");
    assert!(t.contains("-1000.000…-500.000 Hz"), "{t}");
    std::fs::remove_dir_all(&d).ok();
}

// ---------------------------------------------------------------------------------------
// demod --f, MER floor (P-20).
// ---------------------------------------------------------------------------------------

/// BPSK with a strong interferer next to it: `--f` around the BPSK removes the interferer,
/// the constellation is found (MER well above the floor); JSON `mer_floor` false. On noise
/// JSON `mer_floor` is true with `mer_dd_db` finite. --f on a phase-detector file is refused.
#[test]
fn demod_band_and_mer_floor_json() {
    let d = dir("dm");
    let sr = 8000.0;
    let n = 8000 * 4;
    let p = sa_gen::PskParams {
        modulation: sa_gen::Psk::Bpsk,
        sample_rate: sr,
        carrier: 1500.0,
        baud: 250.0,
        len: n,
        amp: 0.2,
        complex: false,
        seed: 13,
    };
    let x = real(&sa_gen::add_awgn(&sa_gen::psk(&p), 25.0, 3));
    let tone = real(&sa_gen::tone(sr, n, 2600.0, 0.8, 0.0));
    let y: Vec<f32> = x.iter().zip(&tone).map(|(a, b)| a + b).collect();
    let f = wav(&d, "psk.wav", &Samples::Real(y.into()), sr);
    let base = ["--fc", "1500", "--br", "250", "--n-ary", "2", "--json"];
    let mut args = vec!["demod", "psk", s(&f), "--f", "1150:1850"];
    args.extend_from_slice(&base);
    let j = ok(&args);
    let v: serde_json::Value = serde_json::from_str(&j).unwrap();
    let mer = v["stats"]["mer_db"].as_f64().unwrap_or(f64::NAN);
    eprintln!("BPSK 25 dB + interferer, --f: MER {mer:.2} dB");
    assert!(mer > 12.0, "{j}");
    assert_eq!(v["stats"]["mer_floor"], false, "{j}");
    // Noise only (band-limited by --f, as in the developer's test): the floor flag.
    let nf = wav(&d, "n.wav", &sa_gen::white_noise(n, 0.2, false, 9), sr);
    let mut args = vec!["demod", "psk", s(&nf), "--f", "1200:1800"];
    args.extend_from_slice(&base);
    let j = ok(&args);
    let v: serde_json::Value = serde_json::from_str(&j).unwrap();
    assert_eq!(v["stats"]["mer_floor"], true, "{j}");
    assert!(
        v["stats"]["mer_dd_db"].as_f64().is_some_and(f64::is_finite),
        "{j}"
    );
    // An empty --f band (no signal) is an error or no constellation, never a panic.
    let r = sa(&[
        "demod",
        "psk",
        s(&f),
        "--f",
        "1500:1500",
        "--fc",
        "1500",
        "--br",
        "250",
    ]);
    assert!(!String::from_utf8_lossy(&r.stderr).contains("panicked"));
    // --f on a phase-detector output is refused (the band is the recording's).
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
        "phase_detector",
        s(&f2),
        "--f",
        "1000:2000",
        "br=100",
        "-o",
        s(&pd),
    ]);
    let e = fails(&[
        "demod",
        "fsk2",
        s(&pd),
        "--f",
        "1000:2000",
        "--br",
        "100",
        "--lo",
        "1300",
        "--hi",
        "1700",
    ]);
    assert!(e.contains("omit --f"), "{e}");
    std::fs::remove_dir_all(&d).ok();
}

/// P-20: white noise has no constellation whatever its random seed — the report must never
/// read as a measured MER. 10 noise records (4 s each, seeds 1…10), BPSK at 1500 Hz / 250 Bd.
#[test]
fn demod_noise_never_reports_a_measured_mer() {
    let d = dir("dmnoise");
    let sr = 8000.0;
    let mut measured = Vec::new();
    for seed in 1..=10u64 {
        let nf = wav(
            &d,
            &format!("n{seed}.wav"),
            &sa_gen::white_noise(8000 * 4, 0.2, false, seed),
            sr,
        );
        let j = ok(&[
            "demod",
            "psk",
            s(&nf),
            "--fc",
            "1500",
            "--br",
            "250",
            "--n-ary",
            "2",
            "--json",
        ]);
        let v: serde_json::Value = serde_json::from_str(&j).unwrap();
        if v["stats"]["mer_floor"] != true {
            measured.push(format!(
                "seed {seed}: MER {:.2} dB, carrier_locked {}",
                v["stats"]["mer_db"].as_f64().unwrap_or(f64::NAN),
                v["stats"]["carrier_locked"]
            ));
        }
    }
    std::fs::remove_dir_all(&d).ok();
    assert!(
        measured.is_empty(),
        "noise reported as a measured MER:\n{}",
        measured.join("\n")
    );
}

// ---------------------------------------------------------------------------------------
// WAV junk-chunk summary (F-1).
// ---------------------------------------------------------------------------------------

/// Known junk after the data chunk: the count and bytes in the summary are exact; a valid
/// FourCC chunk after the data is still listed by name; the samples are unchanged.
#[test]
fn info_junk_chunk_counts() {
    let d = dir("junk");
    let x = sa_gen::tone(8000.0, 800, 1000.0, 0.5, 0.0);
    let f = d.join("j.wav");
    write_wav_file(&f, &x, 8000.0, WavSampleFormat::Pcm16).unwrap();
    let clean = read_real(&f);
    let mut b = std::fs::read(&f).unwrap();
    // A valid "LIST" chunk (8 bytes body), then 5 junk chunks of 8 + 6 bytes, then 3 bytes.
    b.extend_from_slice(b"LIST");
    b.extend_from_slice(&8u32.to_le_bytes());
    b.extend_from_slice(b"INFOabcd");
    for k in 0..5u8 {
        b.extend_from_slice(&[0x90, k, 0xFF, 0x01]);
        b.extend_from_slice(&6u32.to_le_bytes());
        b.extend_from_slice(&[k; 6]);
    }
    b.extend_from_slice(&[7, 7, 7]);
    std::fs::write(&f, &b).unwrap();
    let t = ok(&["info", s(&f)]);
    let line = t.lines().find(|l| l.starts_with("Chunks:")).unwrap_or("");
    assert_eq!(
        line, "Chunks: fmt , data, LIST; 5 unknown/trailing chunks (73 bytes, ignored)",
        "{t}"
    );
    assert!(t.contains("Frames: 800"), "{t}");
    assert_eq!(read_real(&f), clean);
    // No junk: the plain list, no summary.
    let g = d.join("g.wav");
    write_wav_file(&g, &x, 8000.0, WavSampleFormat::Pcm16).unwrap();
    let t = ok(&["info", s(&g)]);
    assert!(!t.contains("unknown/trailing"), "{t}");
    std::fs::remove_dir_all(&d).ok();
}
