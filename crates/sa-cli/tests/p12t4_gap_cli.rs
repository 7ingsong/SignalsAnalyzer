//! Tester, P-12 gap follow-ups through `sa demod psk --json` (workflow: a recorded burst,
//! a gap, a burst on a carrier that drifted meanwhile → PhasePlane carrier readout): the JSON
//! `stats.final_carrier_hz`, `tracked.carrier_hz` and `stats.afc_offset_hz` follow burst 2
//! (the AFC's gap check re-measured it) and equal the library's for the same file and
//! parameters; the source file is not modified. Records from `p12t4_common` (8 kHz complex
//! I/Q, RRC 0.35, carrier 1800 Hz, 8-PSK at Es/N0 14 dB, 10 Hz off drifting), written as
//! float stereo I/Q WAV; seed 205 (main ef25da5: AFC at burst 1's line, burst 2 10…33 Hz off).

#[path = "../../sa-analysis/tests/ht_common/mod.rs"]
mod ht_common;
#[path = "../../sa-analysis/tests/p12t4_common/mod.rs"]
mod p12t4_common;

use ht_common::Mod;
use p12t4_common::{FC, GAP_AT, Gap, SR, gap_signal};
use sa_analysis::phaseplane::{self, ConstellationKind, DemodParams, PllSpeed};
use sa_io::{WavSampleFormat, write_wav_file};
use std::path::{Path, PathBuf};
use std::process::Command;

struct Dir(PathBuf);

impl Dir {
    fn new(tag: &str) -> Dir {
        let d = std::env::temp_dir().join(format!("sa_p12t4_{tag}_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        Dir(d)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn sa_json(file: &Path, br: f64, pll: &str) -> serde_json::Value {
    let out = Command::new(env!("CARGO_BIN_EXE_sa"))
        .args(["demod", "psk", "--fc", "1800", "--br"])
        .arg(format!("{br}"))
        .args(["--n-ary", "8", "--pll", pll, "--iq", "--json"])
        .arg(file)
        .output()
        .expect("run sa");
    assert!(
        out.status.success(),
        "sa failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).expect("json")
}

fn library(f: &Path, br: f64, pll: PllSpeed) -> phaseplane::DemodResult {
    let s = sa_io::wav::WavFile::open(f)
        .unwrap()
        .read_signal(sa_io::wav::ChannelSelection::IQ)
        .unwrap();
    let p = DemodParams {
        carrier: FC,
        br,
        n_ary: 8,
        kind: ConstellationKind::Psk,
        rrc: Some(0.35),
        pll,
        trajectory_symbols: 0,
        ..DemodParams::default()
    };
    phaseplane::demodulate(&s, &sa_core::Selection::default(), &p, &sa_dsp::no_progress)
        .expect("demod")
}

/// 8-PSK bursts around a gap of noise, `sa demod psk --json`:
/// - 2400 Bd, a 4 s gap, +3 Hz/s, `--pll hard`;
/// - 1200 Bd, a 2 s gap, +1 Hz/s, `--pll medium`.
///
/// `stats.final_carrier_hz` and `tracked.carrier_hz` within the speed's limit (6 / 3 Hz) of
/// the carrier at the end, `stats.afc_offset_hz` within 3 Hz of burst 2's carrier over the
/// AFC's first block after it (not burst 1's 10 Hz), all equal to the library's; the WAV's
/// bytes are the same after both runs.
#[test]
fn demod_json_follows_burst_2_after_a_gap() {
    let dir = Dir::new("gap");
    let mut fails = Vec::new();
    for (br, gap, rate, pll, name, lim) in [
        (2400.0, 4.0, 3.0, PllSpeed::Hard, "hard", 6.0),
        (1200.0, 2.0, 1.0, PllSpeed::Medium, "medium", 3.0),
    ] {
        let s = gap_signal(Mod::Psk8, 14.0, br, gap, Gap::Noise, rate, 205);
        let f = dir.0.join(format!("gap{br}.wav"));
        write_wav_file(&f, &s.samples, SR, WavSampleFormat::Float32).unwrap();
        let before = std::fs::read(&f).unwrap();
        let df = |t: f64| 10.0 + rate * t;
        let end = s.samples.len() as f64 / SR;
        let truth_end = FC + df(end);
        // The AFC's block after the gap: 2048 symbols from burst 2's start.
        let b2 = GAP_AT + gap;
        let afc_truth = df(b2 + 1024.0 / br);
        let v = sa_json(&f, br, name);
        let st = &v["stats"];
        let fin = st["final_carrier_hz"].as_f64();
        let tracked = v["tracked"]["carrier_hz"].as_f64();
        let afc = st["afc_offset_hz"].as_f64();
        let lib = library(&f, br, pll).stats;
        let tag = format!(
            "{br} Bd gap {gap} s {rate:+} Hz/s {name}: final {fin:?} (lib {}), tracked \
             {tracked:?}, AFC {afc:?} (lib {:?}), truth at the end {truth_end:.2}, burst 2's \
             AFC block {afc_truth:.2}",
            lib.final_carrier_hz, lib.afc_offset_hz
        );
        println!("{tag}");
        let close = |a: Option<f64>, b: Option<f64>| match (a, b) {
            (Some(a), Some(b)) => (a - b).abs() < 1e-9,
            _ => false,
        };
        let ok = fin.is_some_and(|x| (x - truth_end).abs() <= lim)
            && close(fin, Some(lib.final_carrier_hz))
            && close(tracked, fin)
            && afc.is_some_and(|a| (a - afc_truth).abs() <= 3.0)
            && close(afc, lib.afc_offset_hz);
        if !ok {
            fails.push(tag.clone());
        }
        if std::fs::read(&f).unwrap() != before {
            fails.push(format!("{tag}: the source file changed"));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}
