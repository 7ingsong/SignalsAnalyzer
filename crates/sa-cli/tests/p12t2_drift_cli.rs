//! Tester, P-12 residual-carrier follow-ups through `sa demod psk --json` on a record whose
//! residual carrier drifts (the AFC's piecewise tone removal): the JSON `stats` fields
//! (`residual_carrier_share`, `afc_offset_hz`, `final_carrier_hz`, `carrier_locked`) and
//! `tracked` are the library's for the same parameters and match the record's truth; the text
//! output names the AFC offset and the removal. Records from `p12t_common::Rec` (8 kHz, RRC
//! 0.35, 2400 Bd, 1800 Hz), written as float stereo I/Q WAV.

#[path = "../../sa-analysis/tests/ht_common/mod.rs"]
mod ht_common;
#[path = "../../sa-analysis/tests/p12t_common/mod.rs"]
mod p12t_common;

use ht_common::Mod;
use p12t_common::{Rec, SR};
use sa_analysis::phaseplane::{self, ConstellationKind, DemodParams, PllSpeed};
use sa_io::{WavSampleFormat, write_wav_file};
use std::path::{Path, PathBuf};
use std::process::Command;

struct Dir(PathBuf);

impl Dir {
    fn new(tag: &str) -> Dir {
        let d = std::env::temp_dir().join(format!("sa_p12t2_{tag}_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        Dir(d)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// `sa demod psk --fc 1800 --br 2400 --n-ary 8 --pll hard --iq [--json] [extra] file`.
fn sa(file: &Path, json: bool, extra: &[&str]) -> String {
    let mut c = Command::new(env!("CARGO_BIN_EXE_sa"));
    c.args([
        "demod", "psk", "--fc", "1800", "--br", "2400", "--n-ary", "8", "--pll", "hard", "--iq",
    ])
    .args(extra)
    .arg(file);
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

fn library(f: &Path, eq: bool) -> phaseplane::DemodResult {
    let s = sa_io::wav::WavFile::open(f)
        .unwrap()
        .read_signal(sa_io::wav::ChannelSelection::IQ)
        .unwrap();
    let p = DemodParams {
        carrier: 1800.0,
        br: 2400.0,
        n_ary: 8,
        kind: ConstellationKind::Psk,
        rrc: Some(0.35),
        pll: PllSpeed::Hard,
        trajectory_symbols: 0,
        eq: phaseplane::EqParams {
            enabled: eq,
            ..phaseplane::EqParams::default()
        },
        ..DemodParams::default()
    };
    phaseplane::demodulate(&s, &sa_core::Selection::default(), &p, &sa_dsp::no_progress)
        .expect("demod")
}

/// 8-PSK at Es/N0 14 dB with 10 % in a residual carrier, 10 Hz off at the start and drifting
/// +5 Hz/s (seed 47) / −5 Hz/s (seed 48), 10 s, `--pll hard`, with and without `--eq`:
/// - JSON `stats.residual_carrier_share` within 0.04 of 0.10, `stats.afc_offset_hz` within
///   2 Hz of the carrier's offset over the AFC's first block (10 Hz ± the drift of ≈ 0.1 s),
///   `stats.carrier_locked` true, `stats.final_carrier_hz` and `tracked.carrier_hz` within
///   Hard's 6 Hz of the carrier at the end (1800 + 10 ± 50 Hz); all equal to the library's;
/// - the text output has `(AFC ±x.xxx Hz)` with the JSON's offset and the removal line.
#[test]
fn demod_json_on_a_drifting_residual_carrier() {
    let dir = Dir::new("drift");
    let mut fails = Vec::new();
    for (rate, seed) in [(5.0, 47u64), (-5.0, 48)] {
        let df = move |t: f64| 10.0 + rate * t;
        let mut rec = Rec::new(Mod::Psk8, 14.0, 10.0, seed);
        rec.resid = 0.1;
        let s = rec.build(|_| Some(0.0), df);
        let f = dir.0.join(format!("drift{seed}.wav"));
        write_wav_file(&f, &s.samples, SR, WavSampleFormat::Float32).unwrap();
        let end = 1800.0 + df(10.0);
        for eq in [false, true] {
            let extra: &[&str] = if eq { &["--eq"] } else { &[] };
            let v: serde_json::Value = serde_json::from_str(&sa(&f, true, extra)).expect("json");
            let st = &v["stats"];
            let lib = library(&f, eq).stats;
            let share = st["residual_carrier_share"].as_f64();
            let afc = st["afc_offset_hz"].as_f64();
            let fin = st["final_carrier_hz"].as_f64();
            let tracked = v["tracked"]["carrier_hz"].as_f64();
            let locked = st["carrier_locked"].as_bool();
            let tag = format!(
                "{rate:+} Hz/s seed {seed} eq {eq}: share {share:?} (lib {:?}), AFC {afc:?} (lib \
                 {:?}), final {fin:?} (lib {}), tracked {tracked:?}, locked {locked:?}, truth at \
                 the end {end}",
                lib.residual_carrier_share, lib.afc_offset_hz, lib.final_carrier_hz
            );
            println!("{tag}");
            let close = |a: Option<f64>, b: Option<f64>| match (a, b) {
                (Some(a), Some(b)) => (a - b).abs() < 1e-9,
                _ => false,
            };
            let ok = share.is_some_and(|x| (x - 0.1).abs() <= 0.04)
                && close(share, lib.residual_carrier_share)
                && afc.is_some_and(|a| (a - 10.0).abs() <= 2.0)
                && close(afc, lib.afc_offset_hz)
                && locked == Some(true)
                && lib.carrier_locked
                && fin.is_some_and(|x| (x - end).abs() <= 6.0)
                && close(fin, Some(lib.final_carrier_hz))
                && close(tracked, fin);
            if !ok {
                fails.push(tag.clone());
            }
            let text = sa(&f, false, extra);
            let want_afc = format!("(AFC {:+.3} Hz)", afc.unwrap_or(f64::NAN));
            let want_res = format!(
                "residual carrier removed ({:.1} % of the symbols' power): MER without it",
                100.0 * share.unwrap_or(f64::NAN)
            );
            if !text.contains(&want_afc) || !text.contains(&want_res) {
                fails.push(format!(
                    "{tag}: text lacks {want_afc} / {want_res}:\n{text}"
                ));
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}
