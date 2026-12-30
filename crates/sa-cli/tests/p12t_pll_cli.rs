//! Tester, P-12 PLL follow-ups (burst re-acquisition, the AFC re-check of a long unlock, the
//! S/N-scheduled acquisition gain) through `sa demod`:
//!
//! - `cli_matches_the_library_on_a_burst_record`: app / CLI parity on a burst record (the
//!   PhasePlane window's default PLL is Fast: `--pll fast`; the window's side is
//!   `sa-app` `phaseplane_view/p12t_pll_tests.rs`, which checks the window against the same
//!   library parameters).
//! - `afc_off_and_qam_match_the_base`: the follow-ups touch only PSK with the AFC on (the
//!   re-check is PSK only, the acquisition gain schedule needs the AFC). With the AFC off and
//!   for QAM on records without a level change, this branch's `sa` gives the statistics of the
//!   base build named in `SA_TEST_BASE_SA` (a release build of f83aac9). `#[ignore]`d; run
//!   `SA_TEST_BASE_SA=/path/to/sa cargo test -p sa-cli --release --test p12t_pll_cli --
//!   --ignored --nocapture`. Records with a gap 10…20 dB under the bursts are printed only:
//!   there the fade guard's lasting drop (P-12) changes the equalizer's restarts at any AFC
//!   setting, by design.

#[path = "../../sa-analysis/tests/ht_common/mod.rs"]
mod ht_common;

use ht_common::{Case, Mod, build, bursts};
use sa_analysis::phaseplane::{self, ConstellationKind, DemodParams, PllSpeed};
use sa_io::{WavSampleFormat, write_wav_file};
use std::path::{Path, PathBuf};
use std::process::Command;

struct Dir(PathBuf);

impl Dir {
    fn new(tag: &str) -> Dir {
        let d = std::env::temp_dir().join(format!("sa_p12t_{tag}_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        Dir(d)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// `sa demod` with `args` on the I/Q `file` by the binary `exe`: the JSON output.
fn json(exe: &Path, file: &Path, args: &[String]) -> serde_json::Value {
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
    serde_json::from_slice(&out.stdout).expect("json")
}

/// The I/Q file as the CLI reads it.
fn load_iq(f: &Path) -> sa_core::Signal {
    let w = sa_io::wav::WavFile::open(f).unwrap();
    w.read_signal(sa_io::wav::ChannelSelection::IQ).unwrap()
}

/// App / CLI parity on the P-12 burst record (8-PSK at Es/N0 14 dB, 2 s of noise, burst 1 at
/// the carrier 2…7 s, 8 s of noise, burst 2 100 Hz off 15…20 s), with and without the
/// equalizer: `sa demod psk --fc 1800 --br 2400 --n-ary 8 --pll fast [--eq]` reports the
/// library's statistics for the same parameters (final carrier, MER, AFC offset, lock,
/// symbol count), and burst 2 is followed (the final carrier within Fast's 6 Hz of
/// 1900 Hz).
#[test]
fn cli_matches_the_library_on_a_burst_record() {
    let dir = Dir::new("parity");
    let c = Case::new(Mod::Psk8, 2400.0, 14.0, 20.0, 61);
    let s = bursts(&c, &[(2.0, 7.0, 0.0), (15.0, 20.0, 100.0)]);
    let f = dir.0.join("bursts.wav");
    write_wav_file(&f, &s.samples, c.sr, WavSampleFormat::Float32).unwrap();
    let sig = load_iq(&f);
    let exe = PathBuf::from(env!("CARGO_BIN_EXE_sa"));
    for eq in [false, true] {
        let mut args: Vec<String> = ["psk", "--fc", "1800", "--br", "2400", "--n-ary", "8"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        args.extend(["--pll".into(), "fast".into()]);
        if eq {
            args.push("--eq".into());
        }
        let v = json(&exe, &f, &args);
        let st = &v["stats"];
        let p = DemodParams {
            carrier: 1800.0,
            br: 2400.0,
            n_ary: 8,
            kind: ConstellationKind::Psk,
            rrc: Some(0.35),
            pll: PllSpeed::Fast,
            trajectory_symbols: 0,
            eq: phaseplane::EqParams {
                enabled: eq,
                ..phaseplane::EqParams::default()
            },
            ..DemodParams::default()
        };
        let r = phaseplane::demodulate(
            &sig,
            &sa_core::Selection::default(),
            &p,
            &sa_dsp::no_progress,
        )
        .expect("demod");
        println!(
            "eq {eq}: CLI Fc {} MER {} AFC {} locked {} | library Fc {} MER {} AFC {:?} locked {}",
            st["final_carrier_hz"],
            st["mer_db"],
            st["afc_offset_hz"],
            st["carrier_locked"],
            r.stats.final_carrier_hz,
            r.stats.mer_db,
            r.stats.afc_offset_hz,
            r.stats.carrier_locked
        );
        let num = |k: &str| st[k].as_f64().unwrap_or(f64::NAN);
        assert!(
            (num("final_carrier_hz") - r.stats.final_carrier_hz).abs() < 1e-6,
            "eq {eq}: {st}"
        );
        assert!(
            (num("mer_db") - r.stats.mer_db).abs() < 1e-6,
            "eq {eq}: {st}"
        );
        assert_eq!(
            st["afc_offset_hz"].as_f64(),
            r.stats.afc_offset_hz,
            "eq {eq}"
        );
        assert_eq!(
            st["carrier_locked"].as_bool(),
            Some(r.stats.carrier_locked),
            "eq {eq}"
        );
        assert_eq!(
            st["symbols"].as_u64(),
            Some(r.stats.symbols as u64),
            "eq {eq}"
        );
        assert!(
            (r.stats.final_carrier_hz - 1900.0).abs() <= 6.0,
            "eq {eq}: burst 2 not followed, final {}",
            r.stats.final_carrier_hz
        );
    }
}

/// One record of the base comparison.
struct Row {
    tag: &'static str,
    sig: sa_core::Signal,
    sr: f64,
    /// `sa demod` arguments before `--pll`.
    args: Vec<String>,
    /// Must equal the base (otherwise printed only).
    strict: bool,
}

fn args(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| s.to_string()).collect()
}

/// The AFC off (PSK, every speed, with and without the equalizer) and QAM-16 with the AFC on
/// (every speed): this branch's statistics equal the base's (final carrier within 0.01 Hz,
/// MER within 0.01 dB, the same lock state and AFC offset) on continuous records — a static
/// 8-PSK 8 Hz off, a QPSK with a +60 Hz step (unlocked for seconds: a PSK with the AFC on
/// would be re-checked), a fading 8-PSK, a QAM-16 10 Hz off and one with a +20 Hz step — and
/// on bursts 30 dB over the gaps (a fade: unchanged handling). Bursts 14 dB over the gaps
/// are printed only (the lasting drop of the fade guard, by design).
#[test]
#[ignore = "needs SA_TEST_BASE_SA (a build of the base f83aac9)"]
fn afc_off_and_qam_match_the_base() {
    let Some(base) = std::env::var_os("SA_TEST_BASE_SA").map(PathBuf::from) else {
        println!("skipped: set SA_TEST_BASE_SA");
        return;
    };
    let ours = PathBuf::from(env!("CARGO_BIN_EXE_sa"));
    let dir = Dir::new("base");
    let psk = |n: u32, fc: f64| {
        args(&[
            "psk",
            "--n-ary",
            &n.to_string(),
            "--fc",
            &fc.to_string(),
            "--br",
            "2400",
            "--no-afc",
        ])
    };
    let qam = |fc: f64| {
        args(&[
            "qam",
            "--qam",
            "16",
            "--fc",
            &fc.to_string(),
            "--br",
            "2400",
        ])
    };
    let mut rows = Vec::new();
    {
        let c = Case::new(Mod::Psk8, 2400.0, 14.0, 8.0, 41);
        rows.push(Row {
            tag: "8-PSK 14 dB 8 Hz off",
            sig: build(&c),
            sr: c.sr,
            args: psk(8, 1808.0),
            strict: true,
        });
        let c = Case {
            jump: (3.0, 60.0),
            ..Case::new(Mod::Qpsk, 2400.0, 10.0, 8.0, 42)
        };
        rows.push(Row {
            tag: "QPSK 10 dB +60 Hz step",
            sig: build(&c),
            sr: c.sr,
            args: psk(4, 1800.0),
            strict: true,
        });
        let c = Case {
            echo: 0.1,
            fd: 0.5,
            ..Case::new(Mod::Psk8, 2400.0, 18.0, 8.0, 43)
        };
        rows.push(Row {
            tag: "8-PSK fading 18 dB",
            sig: build(&c),
            sr: c.sr,
            args: psk(8, 1800.0),
            strict: true,
        });
        for (esn0, strict) in [(30.0, true), (14.0, false)] {
            let c = Case::new(Mod::Psk8, 2400.0, esn0, 20.0, 44);
            rows.push(Row {
                tag: if strict {
                    "8-PSK bursts 30 dB over the gaps"
                } else {
                    "8-PSK bursts 14 dB over the gaps"
                },
                sig: bursts(&c, &[(2.0, 7.0, 0.0), (15.0, 20.0, 100.0)]),
                sr: c.sr,
                args: psk(8, 1800.0),
                strict,
            });
        }
        let c = Case::new(Mod::Qam16, 2400.0, 22.0, 8.0, 45);
        rows.push(Row {
            tag: "QAM-16 22 dB 10 Hz off (AFC on)",
            sig: build(&c),
            sr: c.sr,
            args: qam(1810.0),
            strict: true,
        });
        let c = Case {
            jump: (3.0, 20.0),
            ..Case::new(Mod::Qam16, 2400.0, 22.0, 8.0, 46)
        };
        rows.push(Row {
            tag: "QAM-16 22 dB +20 Hz step (AFC on)",
            sig: build(&c),
            sr: c.sr,
            args: qam(1800.0),
            strict: true,
        });
        let c = Case::new(Mod::Qam16, 2400.0, 22.0, 20.0, 47);
        rows.push(Row {
            tag: "QAM-16 bursts 22 dB over the gaps (AFC on)",
            sig: bursts(&c, &[(2.0, 7.0, 0.0), (15.0, 20.0, 100.0)]),
            sr: c.sr,
            args: qam(1800.0),
            strict: false,
        });
    }
    let mut fails = Vec::new();
    for (i, row) in rows.iter().enumerate() {
        let f = dir.0.join(format!("r{i}.wav"));
        write_wav_file(&f, &row.sig.samples, row.sr, WavSampleFormat::Float32).unwrap();
        for pll in ["slow", "medium", "fast", "hard"] {
            for eq in [false, true] {
                let mut a = row.args.clone();
                a.extend(["--pll".into(), pll.into()]);
                if eq {
                    a.push("--eq".into());
                }
                let (x, y) = (json(&ours, &f, &a), json(&base, &f, &a));
                let (x, y) = (&x["stats"], &y["stats"]);
                let near = |k: &str, tol: f64| match (x[k].as_f64(), y[k].as_f64()) {
                    (Some(p), Some(q)) => (p - q).abs() <= tol,
                    _ => x[k] == y[k],
                };
                let same = near("final_carrier_hz", 0.01)
                    && near("mer_db", 0.01)
                    && x["carrier_locked"] == y["carrier_locked"]
                    && x["afc_offset_hz"] == y["afc_offset_hz"];
                let tag = format!("{} {pll} eq {eq}", row.tag);
                println!(
                    "{tag}: ours Fc {} MER {} locked {} AFC {} | base Fc {} MER {} locked {} AFC {}{}",
                    x["final_carrier_hz"],
                    x["mer_db"],
                    x["carrier_locked"],
                    x["afc_offset_hz"],
                    y["final_carrier_hz"],
                    y["mer_db"],
                    y["carrier_locked"],
                    y["afc_offset_hz"],
                    if same { "" } else { "  DIFFERS" }
                );
                if row.strict && !same {
                    fails.push(format!(
                        "{tag}: ours Fc {} MER {}, base Fc {} MER {}",
                        x["final_carrier_hz"], x["mer_db"], y["final_carrier_hz"], y["mer_db"]
                    ));
                }
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}
