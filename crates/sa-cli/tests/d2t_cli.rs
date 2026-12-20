//! Tester D-2 in the CLI (`sa demod fsk2|mfsk`), beyond `d2_track_cli.rs`:
//! * MFSK-4 default (phase only): JSON `timing.mode` "phase", `br_tracked` null,
//!   `eye_contrast` set and locked, the boundary phase the known one (the record starts `s0`
//!   samples into the symbol grid) within 0.01 symbol, the symbols right;
//! * a Br 0.5 % low on MFSK-4: not corrected (`br_tracked` null, not locked, contrast < 0.1),
//!   the warning on stderr, exit 0; `--track` on the same Br finds the true rate;
//! * `--track` refused with `--no-clock` (as with `--manual-phase`);
//! * `--manual-phase`: mode "manual", `eye_contrast` and `br_tracked` null;
//! * the input filter (`--input-filter lpf=…`) keeps the default phase-only mode;
//! * the source file is never modified.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use sa_core::Samples;

const SR: f64 = 8000.0;
const BR: f64 = 400.0;
const SPS: f64 = SR / BR;
/// The record starts this many samples into the symbol grid.
const S0: usize = 7;
const N_SYM: usize = 3000;

fn sa(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_sa"))
        .args(args)
        .stdin(std::process::Stdio::null())
        .output()
        .expect("failed to run sa")
}

fn ok(args: &[&str]) -> Output {
    let o = sa(args);
    assert!(
        o.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    o
}

fn json(o: &Output) -> serde_json::Value {
    let s = String::from_utf8_lossy(&o.stdout);
    serde_json::from_str(&s).unwrap_or_else(|e| panic!("{e}: {s}"))
}

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-d2t-cli-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn p(d: &Path, n: &str) -> String {
    d.join(n).to_str().unwrap().to_string()
}

/// Phase-detector output (Hz) of rectangular CP-MFSK-4 (levels ±BR/4, ±3·BR/4) at 20 samples
/// per symbol, the first `S0` samples cut off, as a float WAV; returns the symbols.
fn write_mfsk4(path: &str) -> Vec<u32> {
    let mut st = 0xd2_u64.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let syms: Vec<u32> = (0..N_SYM)
        .map(|_| {
            st ^= st >> 12;
            st ^= st << 25;
            st ^= st >> 27;
            (st.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 62) as u32
        })
        .collect();
    let dev: Vec<f64> = syms
        .iter()
        .map(|&s| (f64::from(s) - 1.5) * BR / 2.0)
        .collect();
    let x = sa_gen::fm_symbols(
        &sa_gen::FmParams {
            sample_rate: SR,
            carrier: 0.0,
            baud: BR,
            len: (N_SYM as f64 * SPS) as usize,
            amp: 0.5,
            pulse: sa_gen::FreqPulse::Rect,
            complex: true,
        },
        &dev,
    );
    let b = 0.49 * SR;
    let y = sa_dsp::discriminator::phase_detector(
        &x,
        SR,
        Some((-b, b)),
        None,
        true,
        &sa_dsp::no_progress,
    )
    .unwrap();
    sa_io::write_wav_file(
        path,
        &Samples::Real(y[S0..].to_vec().into()),
        SR,
        sa_io::WavSampleFormat::Float32,
    )
    .unwrap();
    syms
}

fn args<'a>(file: &'a str, br: &'a str, extra: &[&'a str]) -> Vec<&'a str> {
    let mut a = vec![
        "demod", "mfsk", file, "--levels", "4", "--br", br, "--lo", "-300", "--hi", "300",
    ];
    a.extend_from_slice(extra);
    a
}

fn dphase(a: f64, b: f64) -> f64 {
    let d = (a - b).rem_euclid(1.0);
    d.min(1.0 - d)
}

#[test]
fn mfsk_phase_only_golden_and_modes() {
    let d = dir("mfsk");
    let f = p(&d, "pd.wav");
    let truth = write_mfsk4(&f);
    let before = std::fs::read(&f).unwrap();
    let br = format!("{BR}");

    // Default: phase only at the given Br.
    let sym_file = p(&d, "sym.txt");
    let o = ok(&args(
        &f,
        &br,
        &["--json", "--bits", &sym_file, "--bits-format", "symbols"],
    ));
    let v = json(&o);
    let t = &v["timing"];
    assert_eq!(t["mode"], "phase", "{v}");
    assert!(t["br_tracked"].is_null(), "{v}");
    assert_eq!(t["locked"], true, "{v}");
    let ec = t["eye_contrast"].as_f64().unwrap();
    assert!(ec > 0.3, "contrast {ec}");
    let want = (-(S0 as f64) / SPS).rem_euclid(1.0);
    let ph = t["phase"].as_f64().unwrap();
    assert!(dphase(ph, want) < 0.01, "phase {ph} want {want}");
    // The symbols: the first decided symbol is the one whose centre follows the phase.
    let txt = std::fs::read_to_string(&sym_file).unwrap();
    let got: Vec<u32> = txt.chars().filter_map(|c| c.to_digit(10)).collect();
    assert!(got.len() > N_SYM - 10, "{} symbols", got.len());
    // The alignment with the fewest errors (the first instants may be skipped).
    let best = (0..4)
        .map(|k| {
            got.iter()
                .zip(truth.iter().skip(k))
                .filter(|(a, b)| a != b)
                .count()
        })
        .min()
        .unwrap();
    assert!(
        best * 1000 <= got.len(),
        "{best} of {} symbols wrong",
        got.len()
    );

    // 0.5 % low: 15 symbols of drift, not corrected; the warning, exit 0.
    let low = format!("{}", BR * 0.995);
    let o = ok(&args(&f, &low, &["--json"]));
    let v = json(&o);
    assert_eq!(v["timing"]["mode"], "phase");
    assert!(v["timing"]["br_tracked"].is_null(), "{v}");
    assert_eq!(v["timing"]["locked"], false, "{v}");
    let ec = v["timing"]["eye_contrast"].as_f64().unwrap();
    assert!(ec < 0.1, "contrast {ec}");
    let o = ok(&args(&f, &low, &[]));
    assert!(
        String::from_utf8_lossy(&o.stderr).contains("eye nearly closed"),
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
    let txt = String::from_utf8_lossy(&o.stdout);
    assert!(txt.contains("or try --track"), "{txt}");
    // --track on the same Br: the true rate.
    let v = json(&ok(&args(&f, &low, &["--track", "--json"])));
    assert_eq!(v["timing"]["mode"], "track", "{v}");
    let trk = v["timing"]["br_tracked"].as_f64().unwrap();
    assert!((trk - BR).abs() < 1e-4 * BR, "tracked {trk}");
    assert!(v["timing"]["eye_contrast"].is_null(), "{v}");

    // Manual phase: neither contrast nor tracked Br.
    let v = json(&ok(&args(
        &f,
        &br,
        &["--manual-phase", "--clock-phase", "0.5", "--json"],
    )));
    assert_eq!(v["timing"]["mode"], "manual", "{v}");
    assert!(v["timing"]["eye_contrast"].is_null(), "{v}");
    assert!(v["timing"]["br_tracked"].is_null(), "{v}");

    // The input filter keeps the default mode, and the phase.
    let v = json(&ok(&args(
        &f,
        &br,
        &["--input-filter", "lpf=400", "--json"],
    )));
    assert_eq!(v["timing"]["mode"], "phase", "{v}");
    let ph = v["timing"]["phase"].as_f64().unwrap();
    assert!(dphase(ph, want) < 0.02, "LPF: phase {ph} want {want}");

    assert_eq!(std::fs::read(&f).unwrap(), before, "source modified");
}

#[test]
fn track_conflicts_with_no_clock() {
    let d = dir("conf");
    let f = p(&d, "pd.wav");
    write_mfsk4(&f);
    let br = format!("{BR}");
    for extra in [["--track", "--no-clock"], ["--track", "--manual-phase"]] {
        let o = sa(&args(&f, &br, &extra));
        assert!(!o.status.success(), "{extra:?} accepted");
        let err = String::from_utf8_lossy(&o.stderr);
        assert!(err.contains("cannot be used with"), "{extra:?}: {err}");
    }
}
