//! Tester D-1 / D-2 / U-26 — `sa demod fsk2|mfsk` at about 2 samples per symbol (Br up to
//! 0.6·Fd): a phase-detector output of an I/Q record at 2.00001 and 1.8 samples per symbol is
//! demodulated (JSON timing: tracked Br, locked; the symbols file against the truth); Br
//! exactly 0.6·Fd runs, 0.6·Fd + ε exits 1 with "Demodulation: Br … Bd is above 0.6 × the
//! sample rate: resample up first" and writes no bits file; `--input-filter rrc=` up to 0.6·Fd;
//! `--f` on the I/Q record (the CLI's phase detector, then the dem) at 2 samples per symbol;
//! `--t` fragments touching the record start / end; the source files are not modified.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use sa_core::{Complex32, Samples};

const SR: f64 = 9600.0;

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
    assert_eq!(o.status.code(), Some(1), "{args:?}: {err}");
    err
}

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-d1t-cli-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn p(d: &Path, n: &str) -> String {
    d.join(n).to_str().unwrap().to_string()
}

/// CP-FSK-2 h 1 (tones ±Br/2) I/Q at `sps` samples per symbol and its symbols.
fn iq(sps: f64, n_sym: usize, seed: u64) -> (Vec<Complex32>, f64, Vec<u8>) {
    let br = SR / sps;
    let mut st = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let symbols: Vec<u8> = (0..n_sym)
        .map(|_| {
            st ^= st >> 12;
            st ^= st << 25;
            st ^= st >> 27;
            (st.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 63) as u8
        })
        .collect();
    let dev: Vec<f64> = symbols
        .iter()
        .map(|&s| if s == 1 { br / 2.0 } else { -br / 2.0 })
        .collect();
    let x = sa_gen::fm_symbols(
        &sa_gen::FmParams {
            sample_rate: SR,
            carrier: 0.0,
            baud: br,
            len: (n_sym as f64 * sps) as usize,
            amp: 0.5,
            pulse: sa_gen::FreqPulse::Rect,
            complex: true,
        },
        &dev,
    );
    let Samples::Complex(v) = x else {
        unreachable!()
    };
    (v.to_vec(), br, symbols)
}

/// Phase-detector output (Hz) of the I/Q `x` written as a float WAV.
fn write_pd(x: &[Complex32], path: &str) {
    let b = 0.49 * SR;
    let y = sa_dsp::discriminator::phase_detector(
        &Samples::Complex(x.to_vec().into()),
        SR,
        Some((-b, b)),
        None,
        true,
        &sa_dsp::no_progress,
    )
    .unwrap();
    sa_io::write_wav_file(
        path,
        &Samples::Real(y.into()),
        SR,
        sa_io::WavSampleFormat::Float32,
    )
    .unwrap();
}

fn json(s: &str) -> serde_json::Value {
    serde_json::from_str(s).unwrap_or_else(|e| panic!("{e}: {s}"))
}

/// Symbol codes ('0'/'1') of a symbols file.
fn read_symbols(path: &str) -> Vec<u8> {
    std::fs::read(path)
        .unwrap()
        .into_iter()
        .filter(|c| c.is_ascii_digit())
        .map(|c| c - b'0')
        .collect()
}

/// Errors of `got` against `truth` at the best alignment (shift −3…3), and the count compared.
fn errors(truth: &[u8], got: &[u8]) -> (usize, usize) {
    let mut best = (usize::MAX, 0);
    for sh in -3i64..=3 {
        let (mut e, mut n) = (0, 0);
        for (i, &c) in got.iter().enumerate() {
            let j = i as i64 + sh;
            if j < 2 || j as usize + 2 >= truth.len() {
                continue;
            }
            n += 1;
            if truth[j as usize] != c {
                e += 1;
            }
        }
        if n > got.len() / 2 && e < best.0 {
            best = (e, n);
        }
    }
    best
}

/// `sa demod fsk2` with the Br tracking (`--track`, the timing this suite tests).
fn demod_args<'a>(file: &'a str, br: &'a str, lo: &'a str, hi: &'a str) -> Vec<&'a str> {
    vec![
        "demod", "fsk2", file, "--br", br, "--lo", lo, "--hi", hi, "--track",
    ]
}

/// The phase-detector output at 2.00001 and 1.8 samples per symbol, entered Br exact and
/// +0.05 %: tracked Br within 0.01 %, locked, symbols right (≤ 0.1 % errors); the source WAV
/// is not modified.
#[test]
fn cli_demodulates_two_sps() {
    let d = dir("2sps");
    for sps in [2.000_01, 1.8] {
        let (x, br, truth) = iq(sps, 4000, 3);
        let pd = p(&d, &format!("pd_{sps}.wav"));
        write_pd(&x, &pd);
        let before = std::fs::read(&pd).unwrap();
        let (lo, hi) = (format!("{}", -br / 2.0), format!("{}", br / 2.0));
        for e in [0.0, 5e-4] {
            let brs = format!("{}", br * (1.0 + e));
            let mut a = demod_args(&pd, &brs, &lo, &hi);
            a.push("--json");
            let v = json(&ok(&a));
            let t = &v["timing"];
            let trk = t["br_tracked"].as_f64().unwrap();
            let bits = p(&d, &format!("bits_{sps}_{e}.txt"));
            let mut a = demod_args(&pd, &brs, &lo, &hi);
            a.extend(["--bits", &bits, "--bits-format", "symbols"]);
            let txt = ok(&a);
            let got = read_symbols(&bits);
            let (err, n) = errors(&truth, &got);
            eprintln!(
                "CLI sps {sps} err {e}: tracked {trk:.4} (true {br:.4}), locked {}, symbols {}, errors {err}/{n}",
                t["locked"], v["symbols"]
            );
            assert!(
                ((trk - br) / br).abs() < 1e-4,
                "sps {sps} err {e}: tracked {trk}"
            );
            assert_eq!(t["locked"], true, "sps {sps} err {e}");
            assert!(!txt.contains("clock line weak"), "{txt}");
            assert!(n > 3900 && err * 1000 <= n, "sps {sps}: {err}/{n} errors");
        }
        assert_eq!(std::fs::read(&pd).unwrap(), before, "source modified");
    }
}

/// D-1 limit in the CLI: Br = 0.6·Fd runs (exit 0), 0.6·Fd + 0.01 exits 1 with the exact
/// message and leaves no bits file; the MFSK subcommand the same.
#[test]
fn cli_br_limit() {
    let d = dir("limit");
    let (x, _, _) = iq(1.0 / 0.6, 2000, 4);
    let pd = p(&d, "pd.wav");
    write_pd(&x, &pd);
    let lim = format!("{}", 0.6 * SR);
    ok(&demod_args(&pd, &lim, "-2880", "2880"));
    let bits = p(&d, "bits.txt");
    let mut a = demod_args(&pd, "5760.01", "-2880", "2880");
    a.extend(["--bits", &bits]);
    let err = fails(&a);
    eprintln!("CLI 0.6·Fd + 0.01: {}", err.trim());
    assert!(
        err.contains(
            "Demodulation: Br 5760.01 Bd is above 0.6 × the sample rate: resample up first"
        ),
        "{err}"
    );
    assert!(!Path::new(&bits).exists(), "a bits file was written");
    let err = fails(&[
        "demod", "mfsk", &pd, "--br", "5760.01", "--levels", "4", "--lo", "-2880", "--hi", "2880",
    ]);
    assert!(
        err.contains("above 0.6 × the sample rate: resample up first"),
        "{err}"
    );
}

/// U-26 in the CLI at 1.7 samples per symbol: `rrc=` up to 0.6·Fd runs (α 0.35 and 1) and
/// decides; `rrc=5760.01` is refused with the range.
#[test]
fn cli_rrc_input_filter_near_the_limit() {
    let d = dir("rrc");
    let (x, br, truth) = iq(1.7, 3000, 5);
    let pd = p(&d, "pd.wav");
    write_pd(&x, &pd);
    let (lo, hi, brs) = (
        format!("{}", -br / 2.0),
        format!("{}", br / 2.0),
        format!("{br}"),
    );
    for f in [
        format!("rrc={br},0.35"),
        format!("rrc={br},1"),
        "rrc=5760,1".to_string(),
        "lpf=4704".to_string(),
    ] {
        let bits = p(&d, "bits.txt");
        let mut a = demod_args(&pd, &brs, &lo, &hi);
        a.extend([
            "--input-filter",
            &f,
            "--bits",
            &bits,
            "--bits-format",
            "symbols",
        ]);
        let txt = ok(&a);
        let (err, n) = errors(&truth, &read_symbols(&bits));
        eprintln!("CLI --input-filter {f}: errors {err}/{n}");
        assert!(txt.contains("input filter:"), "{txt}");
        assert!(n > 2900 && err * 10 < n, "{f}: {err}/{n}");
    }
    let err = fails(&{
        let mut a = demod_args(&pd, &brs, &lo, &hi);
        a.extend(["--input-filter", "rrc=5760.01"]);
        a
    });
    assert!(
        err.contains("RRC Br must be 5 Hz … 0.6·Fd (5760.00 Hz)"),
        "{err}"
    );
}

/// `--f` on the I/Q record at 2.00001 samples per symbol: the CLI's phase detector (with --br as
/// its LPF) and then the dem; and `--t` fragments touching the record start and end on the
/// detector output. The I/Q source is not modified.
#[test]
fn cli_iq_band_and_edge_fragments() {
    let d = dir("iq");
    let (x, br, truth) = iq(2.000_01, 4000, 6);
    let iqf = p(&d, "iq.wav");
    sa_io::write_wav_file(
        &iqf,
        &Samples::Complex(x.clone().into()),
        SR,
        sa_io::WavSampleFormat::Float32,
    )
    .unwrap();
    let before = std::fs::read(&iqf).unwrap();
    let (lo, hi, brs) = (
        format!("{}", -br / 2.0),
        format!("{}", br / 2.0),
        format!("{br}"),
    );
    let bits = p(&d, "bits_f.txt");
    let band = format!("{}:{}", -0.49 * SR, 0.49 * SR);
    let mut a = demod_args(&iqf, &brs, &lo, &hi);
    a.extend([
        "--iq",
        "--f",
        &band,
        "--bits",
        &bits,
        "--bits-format",
        "symbols",
        "--json",
    ]);
    let o = sa(&a);
    let stderr = String::from_utf8_lossy(&o.stderr).to_string();
    if o.status.success() {
        let v = json(&String::from_utf8_lossy(&o.stdout));
        let (err, n) = errors(&truth, &read_symbols(&bits));
        eprintln!(
            "CLI --f: tracked {}, locked {}, errors {err}/{n}; stderr: {}",
            v["timing"]["br_tracked"],
            v["timing"]["locked"],
            stderr.trim()
        );
        assert!(n > 3900 && err * 1000 <= n, "--f: {err}/{n}");
    } else {
        panic!("--f at 2 samples per symbol failed: {stderr}");
    }
    assert_eq!(std::fs::read(&iqf).unwrap(), before, "source modified");
    // Fragments touching the start / end of the detector output.
    let pd = p(&d, "pd.wav");
    write_pd(&x, &pd);
    let dur = x.len() as f64 / SR;
    for t in [
        format!("0:{}", dur / 3.0),
        format!("{}:{dur}", 2.0 * dur / 3.0),
        format!("{}:{}", dur / 2.0, dur + 5.0),
    ] {
        let mut a = demod_args(&pd, &brs, &lo, &hi);
        a.extend(["--t", &t, "--json"]);
        let o = sa(&a);
        let stderr = String::from_utf8_lossy(&o.stderr).to_string();
        assert!(o.status.success(), "--t {t}: {stderr}");
        let v = json(&String::from_utf8_lossy(&o.stdout));
        let trk = v["timing"]["br_tracked"].as_f64().unwrap();
        eprintln!(
            "CLI --t {t}: {} symbols, tracked {trk:.4}, locked {}",
            v["symbols"], v["timing"]["locked"]
        );
        assert!(((trk - br) / br).abs() < 1e-4, "--t {t}: {trk}");
        assert_eq!(v["timing"]["locked"], true, "--t {t}");
    }
}

/// D-1: rectangular FSK-2 h 1 at 1.99 samples per symbol (aliased keying, the mirror Fd − Br
/// 1 % away and inside the ±2 % search): the mirror cannot be ruled out — JSON
/// `mirror_ambiguous` true and not locked, the text says "fit alike" (with both rates) and not
/// "clock line weak". A clear case (1.8 samples per symbol, mirror outside the search) has
/// `mirror_ambiguous` false.
#[test]
fn cli_reports_the_mirror_ambiguity() {
    let d = dir("mirror");
    let (x, br, _) = iq(1.99, 4000, 5);
    let pd = p(&d, "pd.wav");
    write_pd(&x, &pd);
    let (lo, hi) = (format!("{}", -br / 2.0), format!("{}", br / 2.0));
    let brs = format!("{br}");
    let mut a = demod_args(&pd, &brs, &lo, &hi);
    a.push("--json");
    let v = json(&ok(&a));
    assert_eq!(v["timing"]["mirror_ambiguous"], true, "{v}");
    assert_eq!(v["timing"]["locked"], false, "{v}");
    let o = sa(&demod_args(&pd, &brs, &lo, &hi));
    assert!(o.status.success());
    let txt = String::from_utf8_lossy(&o.stdout);
    assert!(txt.contains("fit alike"), "{txt}");
    assert!(txt.contains("its mirror Fd - Br"), "{txt}");
    assert!(!txt.contains("clock line weak"), "{txt}");
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(err.contains("fit alike"), "{err}");
    // Outside the search: no ambiguity.
    let (x, br, _) = iq(1.8, 4000, 5);
    let pd = p(&d, "pd18.wav");
    write_pd(&x, &pd);
    let (lo, hi) = (format!("{}", -br / 2.0), format!("{}", br / 2.0));
    let brs = format!("{br}");
    let mut a = demod_args(&pd, &brs, &lo, &hi);
    a.push("--json");
    let v = json(&ok(&a));
    assert_eq!(v["timing"]["mirror_ambiguous"], false, "{v}");
    assert_eq!(v["timing"]["locked"], true, "{v}");
}
