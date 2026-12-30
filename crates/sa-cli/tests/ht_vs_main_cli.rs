//! Tester, task H (P-12): "Slow and QAM are unchanged" (CHANGELOG) checked against a build
//! of main. The records (QAM-16 / QAM-64, and PSK with Slow) are written as I/Q WAV files and
//! demodulated with `sa demod … --json` by this branch's `sa` and by the `sa` binary named in
//! `SA_TEST_MAIN_SA` (a release build of main before task H); the statistics must be equal.
//!
//! `SA_TEST_MAIN_SA=/path/to/main/target/release/sa cargo test -p sa-cli --release --test
//! ht_vs_main_cli -- --ignored --nocapture`. Without the variable the test prints "skipped"
//! and passes; it is `#[ignore]`d so the regular suites never run it.
//!
//! BUG found with it (task H, against main 94c96d9): QAM-64 at 2400 Bd through the fading
//! two-path channel (24 kHz, 3 Hz off), Fast with the AFC on, ends at 1798.00 Hz instead of
//! main's 1807.65 Hz (MER 3.22 / 3.25 dB, both unlocked): a line the AFC took now makes the
//! carrier known for QAM too (`SymbolSync::afc_line` → `carrier_known` → Fast skips the wide
//! acquisition), so QAM is not "unchanged".

#[path = "../../sa-analysis/tests/ht_common/mod.rs"]
mod ht_common;

use ht_common::{Case, Mod, build};
use sa_io::{WavSampleFormat, write_wav_file};
use std::path::{Path, PathBuf};
use std::process::Command;

struct Dir(PathBuf);

impl Dir {
    fn new() -> Dir {
        let d = std::env::temp_dir().join(format!("sa_ht_vs_main_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        Dir(d)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// `sa demod` with `args` on `file` by the binary `exe`: the JSON statistics.
fn stats(exe: &Path, file: &Path, args: &[String]) -> serde_json::Value {
    let out = Command::new(exe)
        .arg("demod")
        .args(args)
        .arg(file)
        .args(["--iq", "--json"])
        .output()
        .expect("run sa");
    assert!(
        out.status.success(),
        "{}: {}",
        exe.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).expect("json");
    v["stats"].clone()
}

/// QAM at every speed, AFC on and off, and PSK with Slow: the statistics of this branch equal
/// main's (final carrier within 0.01 Hz, MER within 0.01 dB, the same lock state and AFC; QAM
/// with Fast and the AFC on differs from main by about 1e-8 Hz on a static channel). Static channels (QAM-16 / 64 at 1200…4800 Bd, a 10 Hz carrier error and a 25 Hz
/// error with a 5 Hz/s drift), and a fading two-path channel at a low MER (QAM-64 at
/// 2400 Bd, 24 kHz).
#[test]
#[ignore = "needs SA_TEST_MAIN_SA (a build of main)"]
fn qam_and_slow_are_unchanged_against_main() {
    let Some(main_sa) = std::env::var_os("SA_TEST_MAIN_SA").map(PathBuf::from) else {
        println!("skipped: set SA_TEST_MAIN_SA");
        return;
    };
    let ours = PathBuf::from(env!("CARGO_BIN_EXE_sa"));
    let dir = Dir::new();
    // (modulation, Br, Es/N0, drift, carrier error, fading, sample rate)
    let mut rows = Vec::new();
    for m in [Mod::Qam16, Mod::Qam64] {
        for br in [1200.0, 2400.0, 4800.0] {
            rows.push((m, br, 22.0, 0.0, 10.0, false, 0.0));
            rows.push((m, br, 26.0, 5.0, 25.0, false, 0.0));
        }
        rows.push((m, 2400.0, 24.0, 0.0, 3.0, true, 24_000.0));
    }
    for m in [Mod::Bpsk, Mod::Qpsk, Mod::Psk8] {
        rows.push((m, 2400.0, 12.0, 1.0, 3.0, false, 0.0));
        rows.push((m, 2400.0, 18.0, 0.0, 3.0, true, 0.0));
    }
    let mut fails = Vec::new();
    for (i, &(m, br, esn0, drift, off, fading, sr)) in rows.iter().enumerate() {
        let mut c = Case {
            drift,
            ..Case::new(m, br, esn0, 6.0, 31)
        };
        if sr > 0.0 {
            c.sr = sr;
        }
        if fading {
            c.echo = 0.1;
            c.fd = 0.5;
        }
        let s = build(&c);
        let f = dir.0.join(format!("r{i}.wav"));
        write_wav_file(&f, &s.samples, c.sr, WavSampleFormat::Float32).unwrap();
        let (kind, order) = match m {
            Mod::Qam16 => ("qam", vec!["--qam".to_string(), "16".into()]),
            Mod::Qam64 => ("qam", vec!["--qam".to_string(), "64".into()]),
            _ => ("psk", vec!["--n-ary".to_string(), m.demod().0.to_string()]),
        };
        let speeds: &[&str] = if kind == "qam" {
            &["slow", "medium", "fast", "hard"]
        } else {
            &["slow"]
        };
        for &pll in speeds {
            for afc in [true, false] {
                let mut args = vec![
                    kind.to_string(),
                    "--fc".into(),
                    format!("{}", c.fc + off),
                    "--br".into(),
                    format!("{br}"),
                    "--pll".into(),
                    pll.into(),
                ];
                args.extend(order.iter().cloned());
                if !afc {
                    args.push("--no-afc".into());
                }
                let (a, b) = (stats(&ours, &f, &args), stats(&main_sa, &f, &args));
                let tag = format!(
                    "{} {br} Bd {esn0} dB drift {drift} off {off} fading {fading} {pll} AFC {afc}",
                    m.name()
                );
                println!(
                    "{tag}: ours Fc {} MER {} | main Fc {} MER {}",
                    a["final_carrier_hz"], a["mer_db"], b["final_carrier_hz"], b["mer_db"]
                );
                let near = |k: &str, tol: f64| match (a[k].as_f64(), b[k].as_f64()) {
                    (Some(x), Some(y)) => (x - y).abs() <= tol,
                    _ => a[k] == b[k],
                };
                let same = near("final_carrier_hz", 0.01)
                    && near("mer_db", 0.01)
                    && a["carrier_locked"] == b["carrier_locked"]
                    && a["afc_offset_hz"] == b["afc_offset_hz"];
                if !same {
                    fails.push(format!(
                        "{tag}: ours Fc {} MER {} locked {}, main Fc {} MER {} locked {}",
                        a["final_carrier_hz"],
                        a["mer_db"],
                        a["carrier_locked"],
                        b["final_carrier_hz"],
                        b["mer_db"],
                        b["carrier_locked"]
                    ));
                }
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}
