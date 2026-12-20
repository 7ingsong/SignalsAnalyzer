//! Tester D-1 / D-2 / D-3 (second CLI suite) — `sa demod fsk2|mfsk` above Fd/2 on the
//! phase-detector output of an I/Q record:
//! * Br exactly Fd/2 and Fd/2 · 1.001, entered exact and ±0.5 %: tracked within 0.01 %, locked
//!   (or, just above Fd/2 with the entered Br nearer the mirror Fd − Br, the documented
//!   mirror-ambiguous follow with its warning), symbols right.
//! * MFSK-4 at 2.5 and 1.8 samples per symbol, MFSK-8 at 2.0: symbols file against the truth.
//! * `--manual-phase --clock-phase` with the auto phase found by `--json`: the same symbols.
//! * Mirror ambiguous with auto phase: the warning; with `--manual-phase`: none.
//! * `--json` with a Br above 0.6·Fd: exit 1, the message, no JSON on stdout.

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

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-d1tx-cli-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn p(d: &Path, n: &str) -> String {
    d.join(n).to_str().unwrap().to_string()
}

/// Rectangular CP-FSK, `levels` tones spaced `h`·Br, I/Q at `sps` samples per symbol: the
/// samples, the Br, the symbols and the extreme deviations (Hz).
fn iq(
    levels: u32,
    h: f64,
    sps: f64,
    n_sym: usize,
    seed: u64,
) -> (Vec<Complex32>, f64, Vec<u8>, (f64, f64)) {
    let br = SR / sps;
    let mut st = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let symbols: Vec<u8> = (0..n_sym)
        .map(|_| {
            st ^= st >> 12;
            st ^= st << 25;
            st ^= st >> 27;
            (st.wrapping_mul(0x2545_F491_4F6C_DD1D) % levels as u64) as u8
        })
        .collect();
    let dev_of = |s: u8| (s as f64 - (levels - 1) as f64 / 2.0) * h * br;
    let dev: Vec<f64> = symbols.iter().map(|&s| dev_of(s)).collect();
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
    (
        v.to_vec(),
        br,
        symbols,
        (dev_of(0), dev_of(levels as u8 - 1)),
    )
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

/// `demod KIND FILE --br BR --levels N --lo LO --hi HI` plus `extra`.
fn args<'a>(
    kind: &'a str,
    file: &'a str,
    br: &'a str,
    levels: &'a str,
    lo: &'a str,
    hi: &'a str,
    extra: &[&'a str],
) -> Vec<&'a str> {
    let mut a = vec!["demod", kind, file, "--br", br, "--lo", lo, "--hi", hi];
    if kind == "mfsk" {
        a.extend(["--levels", levels]);
    }
    // The Br tracking (`--track`, the timing this suite tests) unless the phase is manual.
    if !extra.contains(&"--manual-phase") {
        a.push("--track");
    }
    a.extend_from_slice(extra);
    a
}

/// JSON timing and symbol errors of one run (`extra` added to both runs).
fn run(
    kind: &str,
    pd: &str,
    br: f64,
    levels: u32,
    m: (f64, f64),
    bits: &str,
    extra: &[&str],
) -> (serde_json::Value, Vec<u8>, String) {
    let (brs, ls, lo, hi) = (
        format!("{br}"),
        format!("{levels}"),
        format!("{}", m.0),
        format!("{}", m.1),
    );
    let mut e1 = extra.to_vec();
    e1.push("--json");
    let v = json(&ok(&args(kind, pd, &brs, &ls, &lo, &hi, &e1)));
    let mut e2 = extra.to_vec();
    e2.extend(["--bits", bits, "--bits-format", "symbols"]);
    let txt = ok(&args(kind, pd, &brs, &ls, &lo, &hi, &e2));
    (v, read_symbols(bits), txt)
}

/// FSK-2 h 1 at Br = Fd/2 and Fd/2 · 1.001, entered exact and ±0.5 %.
#[test]
fn cli_half_rate_br_off_half_percent() {
    let d = dir("half");
    for sps in [2.0, 2.0 / 1.001] {
        let (x, br, truth, m) = iq(2, 1.0, sps, 4000, 31);
        let pd = p(&d, &format!("pd_{sps:.4}.wav"));
        write_pd(&x, &pd);
        let before = std::fs::read(&pd).unwrap();
        for e in [0.0, 5e-3, -5e-3] {
            let bits = p(&d, &format!("b_{sps:.4}_{e}.txt"));
            let (v, got, txt) = run("fsk2", &pd, br * (1.0 + e), 2, m, &bits, &[]);
            let t = &v["timing"];
            let trk = t["br_tracked"].as_f64().unwrap();
            let (err, n) = errors(&truth, &got);
            eprintln!(
                "CLI sps {sps:.5} err {e:+}: tracked {trk:.4} (true {br:.4}, mirror {:.4}), locked {}, mirror ambiguous {}, errors {err}/{n}",
                SR - br,
                t["locked"],
                t["mirror_ambiguous"]
            );
            let mirror = SR - br;
            let entered = br * (1.0 + e);
            if t["mirror_ambiguous"] == true
                && (entered - mirror).abs() < (entered - br).abs()
                && ((trk - mirror) / mirror).abs() < 1e-4
            {
                // Documented: following the line nearer the entered Br, with the warning.
                assert_eq!(t["locked"], false);
                assert!(txt.contains("fit alike"), "{txt}");
                continue;
            }
            assert!(((trk - br) / br).abs() < 1e-4, "sps {sps} err {e}: {trk}");
            assert!(
                t["locked"] == true || t["mirror_ambiguous"] == true,
                "sps {sps} err {e}: {t}"
            );
            assert!(n > 3900 && err * 1000 <= n, "sps {sps} err {e}: {err}/{n}");
        }
        assert_eq!(std::fs::read(&pd).unwrap(), before, "source modified");
    }
}

/// MFSK-4 h 0.3 at 2.5 and 1.8 samples per symbol and MFSK-8 h 0.1 at 2.0: tracked within
/// 0.01 %, locked, symbols right (≤ 0.1 %; MFSK-4 at 1.8 samples per symbol is aliased at
/// the record's rate: ≤ 15 %, the reduced matrix of `d1tx_edges.rs` checks it against the ×4
/// record).
#[test]
fn cli_mfsk_above_half_rate() {
    let d = dir("mfsk");
    for (levels, h, sps, max_err) in [
        (4u32, 0.3, 2.5, 0.001),
        (4, 0.3, 1.8, 0.15),
        (8, 0.1, 2.0, 0.001),
    ] {
        let (x, br, truth, m) = iq(levels, h, sps, 4000, 41);
        let pd = p(&d, &format!("pd_{levels}_{sps}.wav"));
        write_pd(&x, &pd);
        let bits = p(&d, &format!("b_{levels}_{sps}.txt"));
        let (v, got, _) = run("mfsk", &pd, br * 1.002, levels, m, &bits, &[]);
        let t = &v["timing"];
        let trk = t["br_tracked"].as_f64().unwrap();
        let (err, n) = errors(&truth, &got);
        eprintln!(
            "CLI MFSK-{levels} sps {sps}: tracked {trk:.4} (true {br:.4}), locked {}, errors {err}/{n}",
            t["locked"]
        );
        assert!(
            ((trk - br) / br).abs() < 1e-4,
            "MFSK-{levels} sps {sps}: {trk}"
        );
        assert_eq!(t["locked"], true, "MFSK-{levels} sps {sps}");
        assert!(
            n > 3900 && err as f64 <= max_err * n as f64,
            "MFSK-{levels} sps {sps}: {err}/{n}"
        );
    }
}

/// D-2 in the CLI above Fd/2: the auto phase of `--json` given back with `--manual-phase
/// --clock-phase` (at the true Br) decides the same symbols; on a mirror-ambiguous record the
/// manual run has no warning.
#[test]
fn cli_manual_phase_above_half_rate() {
    let d = dir("manual");
    for sps in [1.8, 1.99] {
        let (x, br, truth, m) = iq(2, 1.0, sps, 4000, 51);
        let pd = p(&d, &format!("pd_{sps}.wav"));
        write_pd(&x, &pd);
        let bits = p(&d, &format!("auto_{sps}.txt"));
        let (v, auto_syms, txt) = run("fsk2", &pd, br, 2, m, &bits, &[]);
        let ph = v["timing"]["phase"].as_f64().unwrap().rem_euclid(1.0);
        let amb = v["timing"]["mirror_ambiguous"] == true;
        eprintln!(
            "CLI sps {sps}: auto phase {ph:.4}, locked {}, mirror ambiguous {amb}",
            v["timing"]["locked"]
        );
        assert_eq!(amb, txt.contains("fit alike"), "{txt}");
        let phs = format!("{ph}");
        let bits = p(&d, &format!("man_{sps}.txt"));
        let (v2, man_syms, txt2) = run(
            "fsk2",
            &pd,
            br,
            2,
            m,
            &bits,
            &["--manual-phase", "--clock-phase", &phs],
        );
        assert_eq!(v2["timing"]["mirror_ambiguous"], false, "{v2}");
        assert!(
            !txt2.contains("fit alike") && !txt2.contains("clock line weak"),
            "{txt2}"
        );
        let (err, n) = errors(&truth, &man_syms);
        let diff = auto_syms
            .iter()
            .zip(&man_syms)
            .filter(|(a, b)| a != b)
            .count();
        eprintln!(
            "CLI sps {sps} manual: errors {err}/{n}, differs from auto in {diff} of {}",
            man_syms.len()
        );
        assert!(n > 3900 && err * 1000 <= n, "sps {sps}: {err}/{n}");
        assert!(diff * 1000 <= man_syms.len(), "sps {sps}: {diff} differ");
    }
}

/// `--json` with a Br above 0.6·Fd: exit 1, the message on stderr, nothing on stdout.
#[test]
fn cli_json_refusal_above_limit() {
    let d = dir("json");
    let (x, _, _, _) = iq(2, 1.0, 2.0, 1000, 61);
    let pd = p(&d, "pd.wav");
    write_pd(&x, &pd);
    for kind in ["fsk2", "mfsk"] {
        let o = sa(&args(kind, &pd, "5770", "4", "-2400", "2400", &["--json"]));
        let err = String::from_utf8_lossy(&o.stderr);
        assert_eq!(o.status.code(), Some(1), "{kind}: {err}");
        assert!(
            err.contains("Br 5770 Bd is above 0.6 × the sample rate: resample up first"),
            "{kind}: {err}"
        );
        assert!(
            o.stdout.is_empty(),
            "{kind}: stdout {:?}",
            String::from_utf8_lossy(&o.stdout)
        );
    }
}
