//! Tester's tests of O-30 / GitHub #34 through `sa ofdm channels --symbol K`: the JSON
//! per-symbol grid fields (`own_grid`, `offset_hz`, `bins`, `db`) and the text table are the
//! ones the Channels tab shows for the same parameters (the analysis library's
//! `symbol_spectrum_shown` on the same prepared signal, which the window's tests compare
//! with what it draws), at the section boundary, the first / last symbol and beyond it, on a
//! two-section record, a data-only record, a record of 2 symbols and an I/Q record.

use sa_analysis::ofdm::channels::symbol_spectrum_shown;
use sa_analysis::ofdm::{self, ChannelAnalysis, ChannelParams, Prepared};
use sa_core::{Samples, Selection, Signal};
use std::path::PathBuf;
use std::process::Command;

const SR: f64 = 9600.0;

fn sa(args: &[&str]) -> String {
    let o = Command::new(env!("CARGO_BIN_EXE_sa"))
        .args(args)
        .stdin(std::process::Stdio::null())
        .output()
        .expect("failed to run sa");
    assert!(
        o.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    String::from_utf8(o.stdout).unwrap()
}

fn make_ofdm(symbols: usize, offset: f64, seed: u64, complex: bool, first_bin: i64) -> Samples {
    let mut p = sa_gen::OfdmParams::test2();
    (p.fd, p.sample_rate) = (SR, SR);
    (p.lu, p.lg, p.channels, p.first_bin) = (256, 64, 60, first_bin);
    p.modulation = sa_gen::OfdmModulation::Qpsk;
    (p.symbols, p.seed, p.amp, p.offset_hz) = (symbols, seed, 0.2, offset);
    p.complex = complex;
    sa_gen::ofdm(&p)
}

/// `data` symbols at 0 Hz, then `tail` symbols at `off_tail` starting 40 samples early, 20 dB.
fn record(data: usize, tail: usize, off_tail: f64, complex: bool) -> Samples {
    let fb = if complex { -30 } else { 10 };
    let d = make_ofdm(data, 0.0, 1, complex, fb);
    let x = if tail == 0 {
        d
    } else {
        let t = make_ofdm(tail, off_tail, 1001, complex, fb);
        match (d, t) {
            (Samples::Real(d), Samples::Real(t)) => {
                let mut v = d.to_vec();
                v.truncate(v.len() - 40);
                v.extend_from_slice(&t);
                Samples::Real(v.into())
            }
            (Samples::Complex(d), Samples::Complex(t)) => {
                let mut v = d.to_vec();
                v.truncate(v.len() - 40);
                v.extend_from_slice(&t);
                Samples::Complex(v.into())
            }
            _ => unreachable!(),
        }
    };
    sa_gen::add_awgn(&x, 20.0, 8)
}

struct Case {
    _dir: TempDir,
    file: PathBuf,
    pr: Prepared,
    a: ChannelAnalysis,
    /// Stereo WAV of an I/Q record: loaded with `--iq`.
    iq: bool,
}

struct TempDir(PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).ok();
    }
}

const BASE: [&str; 10] = [
    "--lu",
    "256",
    "--lg",
    "64",
    "--ls",
    "320",
    "--timing",
    "64",
    "--backoff",
    "16",
];

/// Writes the record (float WAV: the samples read back exactly) and runs the analysis as the
/// CLI does with `BASE` and `--offset 0`.
fn case(name: &str, x: Samples) -> Case {
    let dir = std::env::temp_dir().join(format!("sa-m6t-o30-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join(format!("{name}.wav"));
    sa_io::write_wav_file(&file, &x, SR, sa_io::WavSampleFormat::Float32).unwrap();
    let iq = matches!(x, Samples::Complex(_));
    let s = Signal::new(x, SR, name);
    let pr = ofdm::prepare(&s, &Selection::default(), &sa_dsp::no_progress).unwrap();
    let mut cp = ChannelParams::new(256, 64, 320.0, 64.0);
    cp.band = pr.band;
    cp.backoff = 16.0;
    let a = ofdm::analyze_channels(&pr.z, pr.sr, pr.real, &cp, &sa_dsp::no_progress).unwrap();
    Case {
        _dir: TempDir(dir),
        file,
        pr,
        a,
        iq,
    }
}

fn run(c: &Case, k: usize, json: bool) -> String {
    let f = c.file.to_str().unwrap();
    let ks = k.to_string();
    let mut args = vec!["ofdm", "channels", f];
    args.extend(BASE);
    args.extend(["--offset", "0", "--symbol", &ks]);
    if json {
        args.push("--json");
    }
    if c.iq {
        args.push("--iq");
    }
    sa(&args)
}

/// The CLI's per-symbol fields equal the library's (the window's) for symbol `k`.
fn compare(c: &Case, k: usize) -> Option<f64> {
    let v: serde_json::Value = serde_json::from_str(&run(c, k, true)).unwrap();
    let s = &v["symbol_spectrum"];
    let kk = k.min(c.a.nsym - 1);
    assert_eq!(s["symbol"].as_u64(), Some(kk as u64), "{k}: clamped symbol");
    let lib = symbol_spectrum_shown(&c.pr.z, &c.a, kk);
    match lib.own_grid {
        None => {
            assert!(s["own_grid"].is_null(), "{k}: {}", s["own_grid"]);
            assert_eq!(s["offset_hz"].as_f64(), Some(0.0), "{k}");
        }
        Some(g) => {
            let o = &s["own_grid"];
            for (name, want) in [
                ("offset_hz", g.offset_hz),
                ("delta_hz", g.delta_hz),
                ("coherence", g.coherence),
                ("timing_shift", g.timing_shift),
            ] {
                let got = o[name]
                    .as_f64()
                    .unwrap_or_else(|| panic!("{k}: {name} in {o}"));
                assert!((got - want).abs() < 1e-9, "{k}: {name} {got} vs {want}");
            }
            assert!((s["offset_hz"].as_f64().unwrap() - g.offset_hz).abs() < 1e-9);
        }
    }
    // The bars: the analysed bins, dB re the strongest of them.
    let bins: Vec<i64> = s["bins"]
        .as_array()
        .unwrap()
        .iter()
        .map(|b| b.as_i64().unwrap())
        .collect();
    let want: Vec<i64> = (c.a.bin_lo..c.a.bin_lo + c.a.nbins as i64).collect();
    assert_eq!(bins, want, "{k}: bins");
    let raw: Vec<f32> = bins.iter().map(|&b| lib.db[(b + 128) as usize]).collect();
    let top = raw.iter().copied().fold(f32::MIN, f32::max);
    for ((b, d), r) in bins.iter().zip(s["db"].as_array().unwrap()).zip(&raw) {
        let d = d.as_f64().unwrap();
        assert!(
            (d - f64::from(r - top)).abs() < 1e-3,
            "{k} bin {b}: {d} vs {}",
            r - top
        );
    }
    // The text: the headline and the Hz column on the shown grid.
    let t = run(c, k, false);
    let off = lib.own_grid.map_or(0.0, |g| g.offset_hz);
    match lib.own_grid {
        None => assert!(
            t.contains(&format!(
                "Spectrum of symbol {kk}: on the channel grid (shift +0.0000 Hz)"
            )),
            "{k}: {t}"
        ),
        Some(g) => assert!(
            t.contains(&format!(
                "Spectrum of symbol {kk}: on its own grid, shift {:+.4} Hz ({:+.2} Hz off",
                g.offset_hz, g.delta_hz
            )),
            "{k}: {t}"
        ),
    }
    let b = bins[bins.len() / 2];
    let row = format!("  {:<5}  {:<10.2}", b, b as f64 * c.a.shift + off);
    assert!(t.contains(&row), "{k}: no row {row:?} in\n{t}");
    lib.own_grid.map(|g| g.delta_hz)
}

/// Two sections (40 data + 20 symbols 16.5 Hz off, 40 samples early): the boundary, first,
/// last and beyond-last symbols agree with the library; the data side on the channel grid,
/// the tail on its own.
#[test]
fn cli_matches_the_window_across_the_boundary() {
    let c = case("two", record(40, 20, 16.5, false));
    let n = c.a.nsym;
    // The last symbol's FFT window no longer fits (the record is 40 samples short).
    assert_eq!(n, 59);
    for k in [0, 1, 38, 39] {
        assert_eq!(compare(&c, k), None, "data symbol {k}");
    }
    for k in [40, 41, 50, n - 1, n + 10] {
        let d = compare(&c, k).unwrap_or_else(|| panic!("tail symbol {k}"));
        assert!((d - 16.5).abs() < 1.0, "{k}: {d}");
    }
}

/// A data-only record: no symbol switches, the CLI agrees.
#[test]
fn cli_data_only_record() {
    let c = case("data", record(40, 0, 0.0, false));
    for k in [0, 20, c.a.nsym - 1] {
        assert_eq!(compare(&c, k), None, "{k}");
    }
}

/// A record of 2 analysed symbols (2 data symbols and a tail symbol cut short): no panic, no
/// switch, the CLI agrees.
#[test]
fn cli_two_symbol_record() {
    let c = case("short", record(2, 1, 16.5, false));
    assert_eq!(c.a.nsym, 2);
    for k in [0, 1, 5] {
        assert_eq!(compare(&c, k), None, "{k}");
    }
}

/// An I/Q record (channels on negative bins) with the tail −0.3 bin off.
#[test]
fn cli_complex_record() {
    let c = case("iq", record(40, 20, -11.25, true));
    assert!(!c.pr.real);
    assert_eq!(compare(&c, 39), None);
    for k in [40, 55] {
        let d = compare(&c, k).unwrap_or_else(|| panic!("tail symbol {k}"));
        assert!((d + 11.25).abs() < 1.0, "{k}: {d}");
    }
}
