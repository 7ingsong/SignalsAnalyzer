//! D-2 in the CLI — the timing modes of `sa demod fsk2|mfsk`: the default is SA's auto phase
//! (the best sampling instant at the given Br, not tracked: JSON `timing.mode` "phase",
//! `br_tracked` null, `eye_contrast` set; a Br 0.5 % off is not corrected and the text warns
//! "eye nearly closed"); `--track` tracks the Br (mode "track", `br_tracked` the true Br,
//! the symbols right); `--manual-phase` is mode "manual"; `--track` with `--manual-phase` is
//! refused by the parser.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use sa_core::Samples;

const SR: f64 = 8000.0;
const BR: f64 = 100.0;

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

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-d2-cli-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn p(d: &Path, n: &str) -> String {
    d.join(n).to_str().unwrap().to_string()
}

fn json(s: &str) -> serde_json::Value {
    serde_json::from_str(s).unwrap_or_else(|e| panic!("{e}: {s}"))
}

/// Phase-detector output (Hz) of CP-FSK-2 h 1 (tones ±Br/2) at 80 samples per symbol, 2000
/// symbols, written as a float WAV.
fn write_pd(path: &str) {
    let n_sym = 2000;
    let mut st = 0x5eed_u64.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let dev: Vec<f64> = (0..n_sym)
        .map(|_| {
            st ^= st >> 12;
            st ^= st << 25;
            st ^= st >> 27;
            if st.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 63 == 1 {
                BR / 2.0
            } else {
                -BR / 2.0
            }
        })
        .collect();
    let x = sa_gen::fm_symbols(
        &sa_gen::FmParams {
            sample_rate: SR,
            carrier: 0.0,
            baud: BR,
            len: (n_sym as f64 * SR / BR) as usize,
            amp: 0.5,
            pulse: sa_gen::FreqPulse::Rect,
            complex: true,
        },
        &dev,
    );
    let y = sa_dsp::discriminator::phase_detector(
        &x,
        SR,
        Some((-200.0, 200.0)),
        Some(BR),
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

fn args<'a>(file: &'a str, br: &'a str, extra: &[&'a str]) -> Vec<&'a str> {
    let mut a = vec![
        "demod", "fsk2", file, "--br", br, "--lo", "-50", "--hi", "50",
    ];
    a.extend_from_slice(extra);
    a
}

#[test]
fn cli_timing_modes() {
    let d = dir("modes");
    let pd = p(&d, "pd.wav");
    write_pd(&pd);
    // Default: SA's auto phase at the given Br.
    let v = json(&ok(&args(&pd, "100", &["--json"])));
    let t = &v["timing"];
    assert_eq!(t["mode"], "phase", "{v}");
    assert!(t["br_tracked"].is_null(), "{v}");
    assert_eq!(t["locked"], true, "{v}");
    assert!(t["eye_contrast"].as_f64().unwrap() > 0.3, "{v}");
    let phase_right = v["ambiguous"].as_f64().unwrap();
    assert!(phase_right < 0.01, "{v}");
    let txt = ok(&args(&pd, "100", &[]));
    assert!(
        txt.contains("timing: auto phase") && txt.contains("(not tracked)"),
        "{txt}"
    );
    // A Br 0.5 % off: not corrected (10 symbols of drift over the record): many ambiguous
    // decisions and the warning.
    let v = json(&ok(&args(&pd, "100.5", &["--json"])));
    assert_eq!(v["timing"]["mode"], "phase");
    assert!(v["ambiguous"].as_f64().unwrap() > 0.05, "{v}");
    let o = sa(&args(&pd, "100.5", &[]));
    assert!(o.status.success());
    let txt = String::from_utf8_lossy(&o.stdout);
    assert!(txt.contains("eye nearly closed"), "{txt}");
    // --track: the Br is found.
    let v = json(&ok(&args(&pd, "100.5", &["--track", "--json"])));
    let t = &v["timing"];
    assert_eq!(t["mode"], "track", "{v}");
    let trk = t["br_tracked"].as_f64().unwrap();
    assert!((trk - BR).abs() < 0.01, "tracked {trk}");
    assert!(t["eye_contrast"].is_null(), "{v}");
    assert!(v["ambiguous"].as_f64().unwrap() < 0.01, "{v}");
    let txt = ok(&args(&pd, "100.5", &["--track"]));
    assert!(
        txt.contains("timing: track") && txt.contains("tracked Br"),
        "{txt}"
    );
    // Manual phase.
    let v = json(&ok(&args(
        &pd,
        "100",
        &["--manual-phase", "--clock-phase", "0.0", "--json"],
    )));
    assert_eq!(v["timing"]["mode"], "manual", "{v}");
    assert!(v["timing"]["br_tracked"].is_null(), "{v}");
    // --track with the manual phase: refused.
    let o = sa(&args(&pd, "100", &["--track", "--manual-phase"]));
    assert!(!o.status.success());
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(err.contains("cannot be used with"), "{err}");
}
