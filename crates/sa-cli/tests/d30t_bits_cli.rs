//! Tester D-30a / D-30d / D-30e — `sa bits view` end to end and at its edges.
//!
//! * The analyst's FSK Baudot workflow on synthetic audio: async ITA-2 at 50 Bd with 1.5 stop
//!   bits and idle marks, CP-FSK 170 Hz I/Q (clean and with noise), phase detector → `sa
//!   demod fsk2 --bits` → `sa bits view` suggests 15 first (1 stop bit: 7); the source files
//!   are not modified.
//! * BPSK frames with a 24-bit sync word → `sa demod psk --bits` → `sa bits view` gives the
//!   frame length 200, `sa bits search` the sync word at that spacing.
//! * Edge cases: empty file, 1 bit, `--width` above the length / 0, `--offset` at / past the
//!   end, `--min-period` > `--max-period`, `--max-period 16384` / above on a short stream,
//!   all-zero / all-one / 1010… streams, `--candidates 0`, `--level` out of range.
//! * JSON fields and back-compat (`bits search`, old flags), Text with Code 5 / Order on
//!   framed ITA-2, Hex of a last, shorter row.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use sa_core::Samples;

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
        "{args:?}: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    String::from_utf8(o.stdout).unwrap()
}

fn fails(args: &[&str]) -> String {
    let o = sa(args);
    let err = String::from_utf8_lossy(&o.stderr).to_string();
    assert!(
        !o.status.success(),
        "{args:?} exited 0: {}",
        String::from_utf8_lossy(&o.stdout)
    );
    assert!(!err.contains("panicked"), "{args:?}: {err}");
    err
}

fn json(s: &str) -> serde_json::Value {
    serde_json::from_str(s).unwrap_or_else(|e| panic!("{e}: {s}"))
}

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-d30t-cli-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn p(d: &Path, n: &str) -> String {
    d.join(n).to_str().unwrap().to_string()
}

fn ita2(c: char) -> u32 {
    sa_analysis::fsk::bitview::ITA2_LTRS
        .iter()
        .position(|&l| l == c)
        .unwrap() as u32
}

/// Half-bit levels (1 = mark) of async ITA-2: start, 5 random data bits LSB first, `stop2`
/// half-bits of stop, idle marks of 1…60 bits after every 40th character.
fn async_half_bits(chars: usize, stop2: usize, seed: u64) -> Vec<u8> {
    let mut r = sa_gen::Rng::new(seed);
    let mut half = vec![1u8; 20];
    for k in 0..chars {
        if k % 40 == 39 {
            half.extend(std::iter::repeat_n(
                1u8,
                2 + 2 * (r.next_u64() % 60) as usize,
            ));
        }
        half.extend([0, 0]);
        let v = r.next_u64() & 31;
        for i in 0..5 {
            let b = ((v >> i) & 1) as u8;
            half.extend([b, b]);
        }
        half.extend(std::iter::repeat_n(1u8, stop2));
    }
    half.extend([1u8; 20]);
    half
}

const FSK_SR: f64 = 2000.0;
const BAUD: f64 = 50.0;
const SHIFT: f64 = 170.0;

/// CP-FSK I/Q at 0 Hz (mark +85 Hz, space −85 Hz) keyed by half-bits (100 per second).
fn fsk_iq(half: &[u8]) -> Samples {
    let dev: Vec<f64> = half
        .iter()
        .map(|&b| if b == 1 { SHIFT / 2.0 } else { -SHIFT / 2.0 })
        .collect();
    sa_gen::fm_symbols(
        &sa_gen::FmParams {
            sample_rate: FSK_SR,
            carrier: 0.0,
            baud: 2.0 * BAUD,
            len: (half.len() as f64 * FSK_SR / (2.0 * BAUD)) as usize,
            amp: 0.5,
            pulse: sa_gen::FreqPulse::Rect,
            complex: true,
        },
        &dev,
    )
}

fn write_wav(path: &str, x: &Samples, sr: f64) {
    sa_io::write_wav_file(path, x, sr, sa_io::WavSampleFormat::Float32).unwrap();
}

/// Phase-detector output (Hz) of `x` in ±250 Hz written as a float WAV.
fn write_pd(x: &Samples, path: &str) {
    let y = sa_dsp::discriminator::phase_detector(
        x,
        FSK_SR,
        Some((-250.0, 250.0)),
        None,
        true,
        &sa_dsp::no_progress,
    )
    .unwrap();
    write_wav(path, &Samples::Real(y.into()), FSK_SR);
}

fn first_period(bits_file: &str) -> (Option<u64>, serde_json::Value) {
    let v = json(&ok(&["bits", "view", bits_file, "--json"]));
    (v["periods"][0]["period"].as_u64(), v)
}

/// The FSK Baudot workflow: async ITA-2, 1.5 stop bits, 50 Bd, 170 Hz → phase detector →
/// `demod fsk2 --bits` → `bits view` suggests 15 first, multiples of 15 marked; with noise
/// (5 / −5 dB over the 2 kHz band, ≈ 14 / 4 dB in the signal band) through the CLI's own
/// phase detector (`--f`); 1 stop bit gives 7. The source WAVs are not modified.
#[test]
fn fsk_baudot_audio_to_period_15() {
    let d = dir("fsk");
    let half = async_half_bits(800, 3, 21);
    let iq = fsk_iq(&half);
    let mut report = Vec::new();
    // 1) The analyst's route: a phase-detector WAV, then FSK-2 on it.
    let pd = p(&d, "pd.wav");
    write_pd(&iq, &pd);
    let before = std::fs::read(&pd).unwrap();
    let bits = p(&d, "bits_pd.txt");
    ok(&[
        "demod", "fsk2", &pd, "--br", "50", "--lo", "-85", "--hi", "85", "--bits", &bits,
    ]);
    assert_eq!(std::fs::read(&pd).unwrap(), before, "source modified");
    let (first, v) = first_period(&bits);
    report.push(format!("PD WAV clean: {} bits, first {first:?}", v["bits"]));
    assert_eq!(first, Some(15), "{v}");
    assert!(v["periods"][0]["multiple_of"].is_null());
    let ps = v["periods"].as_array().unwrap();
    assert!(
        ps.iter()
            .filter(|c| c["period"].as_u64().unwrap() % 15 == 0 && c["period"] != 15)
            .all(|c| c["multiple_of"] == 15),
        "{v}"
    );
    let t = ok(&["bits", "view", &bits, "--rows", "3"]);
    assert!(t.contains("Suggested row widths: 15 ("), "{t}");
    // 2) Noisy I/Q through `demod fsk2 --f` (the CLI's phase detector of the band; a
    // plain stereo WAV needs --iq).
    for snr in [5.0, -5.0] {
        let noisy = sa_gen::add_awgn(&iq, snr, 7);
        let f = p(&d, &format!("iq_{snr}.wav"));
        write_wav(&f, &noisy, FSK_SR);
        let before = std::fs::read(&f).unwrap();
        let bits = p(&d, &format!("bits_{snr}.txt"));
        ok(&[
            "demod", "fsk2", &f, "--iq", "--f", "-200:200", "--br", "50", "--lo", "-85", "--hi",
            "85", "--bits", &bits,
        ]);
        assert_eq!(std::fs::read(&f).unwrap(), before, "source modified");
        let (first, v) = first_period(&bits);
        report.push(format!(
            "I/Q SNR {snr} dB (full band): {} bits, first {first:?}, agreement {}",
            v["bits"], v["periods"][0]["agreement"]
        ));
        assert_eq!(first, Some(15), "SNR {snr}: {v}");
    }
    // 3) 1 stop bit: 7 bits per character.
    let iq7 = fsk_iq(&async_half_bits(800, 2, 22));
    let pd7 = p(&d, "pd7.wav");
    write_pd(&iq7, &pd7);
    let bits7 = p(&d, "bits7.txt");
    ok(&[
        "demod", "fsk2", &pd7, "--br", "50", "--lo", "-85", "--hi", "85", "--bits", &bits7,
    ]);
    let (first, v) = first_period(&bits7);
    report.push(format!("1 stop bit: {} bits, first {first:?}", v["bits"]));
    assert_eq!(first, Some(7), "{v}");
    eprintln!("{}", report.join("\n"));
    std::fs::remove_dir_all(&d).ok();
}

/// BPSK frames (24-bit sync word 0x5575F5 + 176 random bits) → `demod psk --bits` →
/// `bits view` gives 200; `bits search` finds the sync word (or its inverse: BPSK phase
/// ambiguity) every 200 bits.
#[test]
fn psk_frames_to_period_200() {
    let d = dir("psk");
    let sr = 8000.0;
    let (fc, br) = (1500.0, 250.0);
    let sync = sa_analysis::fsk::bitview::parse_pattern("0x5575F5").unwrap();
    let mut r = sa_gen::Rng::new(31);
    let mut sym = vec![0u8; 16];
    for _ in 0..40 {
        sym.extend_from_slice(&sync);
        sym.extend((0..176).map(|_| (r.next_u64() & 1) as u8));
    }
    let sps = sr / br;
    let n = (sym.len() as f64 * sps) as usize;
    let x: Vec<f32> = (0..n)
        .map(|i| {
            let k = (i as f64 / sps) as usize;
            let ph = if sym[k] == 1 {
                std::f64::consts::PI
            } else {
                0.0
            };
            (0.4 * (2.0 * std::f64::consts::PI * fc * i as f64 / sr + ph).cos()) as f32
        })
        .collect();
    let f = p(&d, "bpsk.wav");
    write_wav(&f, &Samples::Real(x.into()), sr);
    let bits = p(&d, "bits.txt");
    ok(&[
        "demod", "psk", &f, "--fc", "1500", "--br", "250", "--n-ary", "2", "--rrc", "off",
        "--bits", &bits,
    ]);
    let (first, v) = first_period(&bits);
    eprintln!("BPSK frames: {} bits, first {first:?}", v["bits"]);
    assert_eq!(first, Some(200), "{v}");
    let v = json(&ok(&[
        "bits",
        "search",
        &bits,
        "--pattern",
        "0x5575F5",
        "--inverted",
        "--errors",
        "1",
        "--json",
    ]));
    let m = v["matches"].as_array().unwrap();
    let sp: Vec<u64> = v["match_spacing"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap())
        .collect();
    eprintln!("BPSK sync: {} matches, spacing {sp:?}", m.len());
    assert!(m.len() >= 38, "{v}");
    assert!(sp.iter().filter(|&&s| s == 200).count() >= 36, "{sp:?}");
    std::fs::remove_dir_all(&d).ok();
}

/// Edge cases of `sa bits view`: never a panic, sensible output.
#[test]
fn bits_view_edge_cases() {
    let d = dir("edge");
    let w = |name: &str, s: &str| {
        let f = p(&d, name);
        std::fs::write(&f, s).unwrap();
        f
    };
    // Empty file and 1 bit: header, no candidate, no rows (empty) / one row.
    let e = w("empty.txt", "");
    let t = ok(&["bits", "view", &e]);
    assert!(t.starts_with("0 bits"), "{t}");
    assert!(t.contains("Suggested row widths: none"), "{t}");
    assert_eq!(t.lines().count(), 2, "{t}");
    for show in ["hex", "text"] {
        let t = ok(&["bits", "view", &e, "--show", show]);
        assert_eq!(t.lines().count(), 2, "{show}: {t}");
    }
    let v = json(&ok(&["bits", "view", &e, "--json"]));
    assert_eq!(v["bits"], 0);
    assert_eq!(v["periods"].as_array().unwrap().len(), 0);
    let one = w("one.txt", "1");
    let t = ok(&["bits", "view", &one]);
    assert!(t.ends_with("       0 1\n"), "{t}");
    let t = ok(&["bits", "view", &one, "--show", "hex", "--code", "5"]);
    assert!(t.ends_with("       0 01\n"), "{t}");
    let t = ok(&["bits", "view", &one, "--show", "text", "--code", "5"]);
    assert!(t.ends_with("       0 \n"), "short group left out: {t:?}");
    // Width larger than the stream: one shorter row; width 0 is taken as 1.
    let s = w("s.txt", "0100100001101001");
    let t = ok(&["bits", "view", &s, "--width", "1000"]);
    assert!(t.ends_with("       0 0100100001101001\n"), "{t}");
    let t = ok(&["bits", "view", &s, "--width", "1000", "--show", "text"]);
    assert!(t.ends_with("       0 Hi\n"), "{t}");
    let t = ok(&["bits", "view", &s, "--width", "0", "--rows", "3"]);
    assert!(t.ends_with("       0 0\n       1 1\n       2 0\n"), "{t}");
    // Offset at / past the end: no rows; offset len-1: the last bit.
    for off in ["16", "17", "1000000"] {
        let t = ok(&["bits", "view", &s, "--width", "8", "--offset", off]);
        assert_eq!(t.lines().count(), 2, "offset {off}: {t}");
        let t = ok(&[
            "bits", "view", &s, "--width", "8", "--offset", off, "--show", "hex",
        ]);
        assert_eq!(t.lines().count(), 2, "offset {off}: {t}");
    }
    let t = ok(&["bits", "view", &s, "--width", "8", "--offset", "15"]);
    assert!(t.ends_with("      15 1\n"), "{t}");
    // Hex of a last, shorter row (12 bits, width 8): "48", then "6" in 4 bits of the
    // 8-bit group.
    let t = ok(&[
        "bits", "view", &s, "--width", "8", "--offset", "4", "--show", "hex",
    ]);
    assert!(t.contains("       4 86\n      12 09\n"), "{t}");
    // min > max refused, max < 2 refused; equal min / max accepted.
    let err = fails(&["bits", "view", &s, "--min-period", "9", "--max-period", "8"]);
    assert!(
        err.contains("--max-period must not be below --min-period"),
        "{err}"
    );
    fails(&["bits", "view", &s, "--max-period", "1"]);
    ok(&["bits", "view", &s, "--min-period", "4", "--max-period", "4"]);
    // --max-period 16384 / above on a short periodic stream: searched up to half the stream.
    let tri = w("tri.txt", &"110".repeat(1000));
    for m in ["16384", "100000"] {
        let v = json(&ok(&["bits", "view", &tri, "--max-period", m, "--json"]));
        assert_eq!(v["max_period"], 1500, "{m}: {v}");
        assert_eq!(v["periods"][0]["period"], 3, "{m}");
    }
    // All zero / all one: no candidate, rows of the default width 64.
    for (name, c) in [("zero.txt", "0"), ("ones.txt", "1")] {
        let f = w(name, &c.repeat(5000));
        let t = ok(&["bits", "view", &f, "--rows", "2"]);
        assert!(t.contains("Suggested row widths: none"), "{t}");
        assert!(t.contains(&format!("      64 {}\n", c.repeat(64))), "{t}");
    }
    // 1010…: width 2, agreement 100 %.
    let alt = w("alt.txt", &"10".repeat(3000));
    let v = json(&ok(&["bits", "view", &alt, "--json"]));
    assert_eq!(v["periods"][0]["period"], 2, "{v}");
    assert_eq!(v["periods"][0]["agreement"], 100.0, "{v}");
    let t = ok(&["bits", "view", &alt, "--rows", "2"]);
    assert!(t.ends_with("       0 10\n       2 10\n"), "{t}");
    // --candidates 0 lists one; --level above 100 keeps the best; --level 0 lists every one.
    let v = json(&ok(&["bits", "view", &tri, "--candidates", "0", "--json"]));
    assert_eq!(v["periods"].as_array().unwrap().len(), 1, "{v}");
    let v = json(&ok(&["bits", "view", &tri, "--level", "150", "--json"]));
    assert_eq!(v["periods"][0]["period"], 3);
    assert!(
        v["periods"]
            .as_array()
            .unwrap()
            .iter()
            .all(|c| c["relative"].as_f64().unwrap() >= 99.999),
        "{v}"
    );
    // Missing / unreadable file: an error, no panic.
    let err = fails(&["bits", "view", &p(&d, "missing.txt")]);
    assert!(err.contains("reading"), "{err}");
    fails(&["bits", "view", &s, "--format", "pdf"]);
    std::fs::remove_dir_all(&d).ok();
}

/// D-30e JSON: every documented field with its type, on an async 7.5-bit stream; old
/// flags and `bits search` still work; the bit file is not modified.
#[test]
fn bits_view_json_fields_and_back_compat() {
    let d = dir("json");
    let half = async_half_bits(800, 3, 5);
    let bits: String = half
        .iter()
        .skip(1)
        .step_by(2)
        .map(|&b| if b == 1 { '1' } else { '0' })
        .collect();
    let f = p(&d, "b.txt");
    std::fs::write(&f, &bits).unwrap();
    let before = std::fs::read(&f).unwrap();
    let v = json(&ok(&["bits", "view", &f, "--json", "--candidates", "4"]));
    for k in [
        "bits",
        "format",
        "min_period",
        "max_period",
        "level",
        "periods",
        "matches",
        "match_spacing",
    ] {
        assert!(v.get(k).is_some(), "missing {k}: {v}");
    }
    assert_eq!(v["bits"].as_u64().unwrap() as usize, bits.len());
    assert_eq!(v["format"], "Text");
    assert_eq!(v["level"], 20.0);
    let ps = v["periods"].as_array().unwrap();
    assert!(!ps.is_empty() && ps.len() <= 4, "{v}");
    for c in ps {
        assert!(c["period"].is_u64(), "{c}");
        assert!(c["score"].is_f64() && c["z"].is_f64(), "{c}");
        assert!(c["relative"].is_f64() && c["agreement"].is_f64(), "{c}");
        assert!(c["weak"].is_boolean(), "{c}");
        assert!(
            c["multiple_of"].is_null() || c["multiple_of"].is_u64(),
            "{c}"
        );
        let z = c["z"].as_f64().unwrap();
        let rel = c["relative"].as_f64().unwrap();
        let z0 = ps[0]["z"].as_f64().unwrap();
        assert!((rel - 100.0 * z / z0).abs() < 1e-6, "{c}");
        assert!(rel >= 20.0 - 1e-9);
    }
    assert_eq!(ps[0]["period"], 15);
    // Candidates sorted: a fundamental before its multiples.
    for (i, c) in ps.iter().enumerate() {
        if let Some(q) = c["multiple_of"].as_u64() {
            assert!(
                ps[..i].iter().any(|e| e["period"] == q),
                "multiple listed before its fundamental: {v}"
            );
        }
    }
    // Text: one line per candidate with the same numbers.
    let t = ok(&["bits", "view", &f, "--candidates", "4", "--rows", "0"]);
    assert!(
        t.contains("  period  of best  agreement       z  note\n"),
        "{t}"
    );
    let lines = t
        .lines()
        .skip_while(|l| !l.contains("of best"))
        .skip(1)
        .count();
    assert_eq!(lines, ps.len(), "{t}");
    // Old usage: bits search with --pattern, old flags only.
    let o = ok(&[
        "bits",
        "search",
        &f,
        "--pattern",
        "0111110",
        "--errors",
        "0",
    ]);
    assert!(o.contains(" matches:"), "{o}");
    let err = fails(&["bits", "search", &f]);
    assert!(err.contains("enter --pattern"), "{err}");
    ok(&[
        "bits",
        "view",
        &f,
        "--width",
        "15",
        "--rows",
        "2",
        "--invert",
        "--differential",
    ]);
    // --invert: same candidates.
    let vi = json(&ok(&[
        "bits",
        "view",
        &f,
        "--json",
        "--candidates",
        "4",
        "--invert",
    ]));
    let per = |v: &serde_json::Value| -> Vec<u64> {
        v["periods"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c["period"].as_u64().unwrap())
            .collect()
    };
    assert_eq!(per(&vi), per(&v));
    assert_eq!(std::fs::read(&f).unwrap(), before, "bit file modified");
    std::fs::remove_dir_all(&d).ok();
}

/// D-30d in the CLI: framed ITA-2 (start, 5 data LSB first, stop: 7 bits) shown as Text
/// with Code 5, Order and a slip of 1 at width 7 reads the message; without Order it does
/// not; Hex shows the codes.
#[test]
fn bits_view_text_ita2() {
    let d = dir("ita2");
    let msg = "RYRY CQ CQ DE TEST";
    let mut s = String::new();
    for c in msg.chars() {
        s.push('0');
        let v = ita2(c);
        for i in 0..5 {
            s.push(if (v >> i) & 1 == 1 { '1' } else { '0' });
        }
        s.push('1');
    }
    let f = p(&d, "ita2.txt");
    std::fs::write(&f, &s).unwrap();
    let base = [
        "bits", "view", &f, "--width", "7", "--offset", "1", "--code", "5", "--rows", "100",
    ];
    let t = ok(&[&base[..], &["--show", "text", "--reverse"]].concat());
    let got: String = t
        .lines()
        .filter_map(|l| l.get(9..))
        .filter(|l| l.chars().count() == 1)
        .collect();
    assert_eq!(got, msg, "{t}");
    let t = ok(&[&base[..], &["--show", "text"]].concat());
    let got: String = t
        .lines()
        .filter_map(|l| l.get(9..))
        .filter(|l| l.chars().count() == 1)
        .collect();
    assert_ne!(got, msg, "{t}");
    let t = ok(&[&base[..], &["--show", "hex", "--reverse"]].concat());
    assert!(
        t.contains(&format!("       1 {:02X} 01\n", ita2('R'))),
        "{t}"
    );
    std::fs::remove_dir_all(&d).ok();
}
