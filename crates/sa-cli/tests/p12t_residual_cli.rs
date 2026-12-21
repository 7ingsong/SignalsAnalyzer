//! Tester, P-12 follow-up (residual carrier of an M-PSK) through `sa demod psk`:
//! `stats.residual_carrier_share` in the JSON output is a number when the carrier was removed
//! (the library's value for the same parameters) and `null` otherwise, and the text output
//! has the line `residual carrier removed (x % of the symbols' power): MER without it` only
//! then. Records from `p12t_common::Rec` (8 kHz, RRC 0.35, 2400 Bd, 1800 Hz), written as
//! float WAV (stereo I/Q, or mono for the real-valued case).

#[path = "../../sa-analysis/tests/ht_common/mod.rs"]
mod ht_common;
#[path = "../../sa-analysis/tests/p12t_common/mod.rs"]
mod p12t_common;

use ht_common::Mod;
use p12t_common::{Rec, SR};
use sa_analysis::phaseplane::{self, ConstellationKind, DemodParams, PllSpeed};
use sa_core::{Samples, Signal};
use sa_io::{WavSampleFormat, write_wav_file};
use std::path::{Path, PathBuf};
use std::process::Command;

struct Dir(PathBuf);

impl Dir {
    fn new(tag: &str) -> Dir {
        let d = std::env::temp_dir().join(format!("sa_p12tr_{tag}_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        Dir(d)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// `sa demod psk --fc 1800 --br 2400 --n-ary N [--iq] [--json] [extra]` on `file`: stdout.
fn sa(file: &Path, n_ary: u32, iq: bool, json: bool, extra: &[&str]) -> String {
    let mut c = Command::new(env!("CARGO_BIN_EXE_sa"));
    c.args(["demod", "psk", "--fc", "1800", "--br", "2400", "--n-ary"])
        .arg(n_ary.to_string())
        .args(extra)
        .arg(file);
    if iq {
        c.arg("--iq");
    }
    if json {
        c.arg("--json");
    }
    let out = c.output().expect("run sa");
    assert!(
        out.status.success(),
        "sa failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).expect("utf-8")
}

/// The file as the CLI reads it (I/Q or channel 0).
fn load(f: &Path, iq: bool) -> Signal {
    let w = sa_io::wav::WavFile::open(f).unwrap();
    let ch = if iq {
        sa_io::wav::ChannelSelection::IQ
    } else {
        sa_io::wav::ChannelSelection::LEFT
    };
    w.read_signal(ch).unwrap()
}

/// The library's result for the CLI's defaults (`--pll medium`, RRC 0.35, AFC on).
fn library(s: &Signal, n_ary: u32, eq: bool) -> phaseplane::DemodResult {
    let p = DemodParams {
        carrier: 1800.0,
        br: 2400.0,
        n_ary,
        kind: ConstellationKind::Psk,
        rrc: Some(0.35),
        pll: PllSpeed::Medium,
        trajectory_symbols: 0,
        eq: phaseplane::EqParams {
            enabled: eq,
            ..phaseplane::EqParams::default()
        },
        ..DemodParams::default()
    };
    phaseplane::demodulate(s, &sa_core::Selection::default(), &p, &sa_dsp::no_progress)
        .expect("demod")
}

const LINE: &str = "residual carrier removed (";

/// One record: `(tag, modulation, Es/N0, residual share, real-valued, removal expected)`.
type Case = (&'static str, Mod, f64, f64, bool, bool);

/// 8-PSK at Es/N0 14 dB and QPSK at 12 dB with 10 % of the power in a residual carrier, 25 Hz
/// off the entered carrier (I/Q; the 8-PSK also as a real-valued mono file, 3 dB more power
/// so its Es/N0 after the complex mixing is the same): `stats.residual_carrier_share` is a
/// number within 0.04 of 0.10, the library's value, and the text has the line with that
/// share (one decimal); with and without `--eq`. The same 8-PSK without the carrier, and a
/// BPSK with 10 % (a BPSK keeps its carrier): `null` and no line.
#[test]
fn demod_reports_the_residual_carrier_share() {
    let dir = Dir::new("share");
    let cases: [Case; 5] = [
        ("8-PSK 10 %", Mod::Psk8, 14.0, 0.1, false, true),
        ("QPSK 10 %", Mod::Qpsk, 12.0, 0.1, false, true),
        ("8-PSK 10 % real", Mod::Psk8, 17.0, 0.1, true, true),
        ("8-PSK plain", Mod::Psk8, 14.0, 0.0, false, false),
        ("BPSK 10 %", Mod::Bpsk, 10.0, 0.1, false, false),
    ];
    let mut fails = Vec::new();
    for (i, &(tag, m, esn0, resid, real, want)) in cases.iter().enumerate() {
        let mut rec = Rec::new(m, esn0, 5.0, 61 + i as u64);
        rec.resid = resid;
        let s = rec.build(|_| Some(0.0), |_| 25.0);
        let f = dir.0.join(format!("rec{i}.wav"));
        let samples = if real {
            let Samples::Complex(x) = &s.samples else {
                unreachable!()
            };
            let r: Vec<f32> = x.iter().map(|v| v.re * std::f32::consts::SQRT_2).collect();
            Samples::Real(r.into())
        } else {
            s.samples.clone()
        };
        write_wav_file(&f, &samples, SR, WavSampleFormat::Float32).unwrap();
        let sig = load(&f, !real);
        let n_ary = m.demod().0;
        for eq in [false, true] {
            let extra: &[&str] = if eq { &["--eq"] } else { &[] };
            let v: serde_json::Value =
                serde_json::from_str(&sa(&f, n_ary, !real, true, extra)).expect("json");
            let st = &v["stats"];
            let field = st
                .get("residual_carrier_share")
                .unwrap_or_else(|| panic!("{tag}: no residual_carrier_share in {st}"));
            let lib = library(&sig, n_ary, eq).stats.residual_carrier_share;
            let text = sa(&f, n_ary, !real, false, extra);
            let has_line = text.lines().any(|l| l.contains(LINE));
            let report = format!(
                "{tag} eq {eq}: JSON {field}, library {lib:?}, text line {has_line}, MER {}",
                st["mer_db"]
            );
            println!("{report}");
            let ok = if want {
                field.as_f64().is_some_and(|x| {
                    (x - 0.1).abs() <= 0.04 && lib.is_some_and(|l| (l - x).abs() < 1e-9)
                }) && has_line
                    && text.contains(&format!(
                        "{LINE}{:.1} % of the symbols' power): MER without it",
                        100.0 * field.as_f64().unwrap_or(0.0)
                    ))
            } else {
                field.is_null() && lib.is_none() && !has_line
            };
            if !ok {
                fails.push(report);
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}
