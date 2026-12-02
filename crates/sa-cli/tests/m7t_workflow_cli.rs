//! Tester M7 (GEN-1, GEN-2) — the user's scenario through the `sa` binary, file to file, as
//! the command line shown in the Signal Generator dialog would be used:
//!
//! `sa gen gmsk --bt 0.3 --baud 12000 --sr 48000 --complex --snr 20` → `sa op
//! phase-detector --f -9000:9000 br=12000` → `sa fsk-params --json` (h ≈ 0.5, B·T ≈ 0.3) →
//! `sa demod fsk2 --lo/--hi from fsk-params --bits` → BER against the generator's bits.
//! Then PSK-8 → `sa demod psk --n-ary 8 --differential --bits` (differential bits do not
//! depend on the carrier PLL's ambiguity) → BER. Source files are not modified.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use sa_analysis::phaseplane::{Constellation, ConstellationKind, bits};
use sa_gen::Rng;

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

fn json(args: &[&str]) -> serde_json::Value {
    let s = ok(args);
    serde_json::from_str(&s).unwrap_or_else(|e| panic!("{args:?}: {e}: {s}"))
}

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-m7t-wf-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn p(d: &Path, n: &str) -> String {
    d.join(n).to_str().unwrap().to_string()
}

fn read_bits(path: &str) -> Vec<u8> {
    std::fs::read_to_string(path)
        .unwrap()
        .bytes()
        .filter_map(|b| match b {
            b'0' => Some(0),
            b'1' => Some(1),
            _ => None,
        })
        .collect()
}

/// Best alignment of `got` inside `src` (got[i] ↔ src[i + off], `off` a multiple of
/// `step` in `0..max_off`), optionally inverted. Returns (errors, compared, off, inverted).
fn align(
    got: &[u8],
    src: &[u8],
    step: usize,
    max_off: usize,
    try_inv: bool,
) -> (usize, usize, usize, bool) {
    let mut best = (usize::MAX, 0, 0, false);
    for inv in [false, true] {
        if inv && !try_inv {
            continue;
        }
        for off in (0..max_off).step_by(step) {
            let n = got.len().min(src.len().saturating_sub(off));
            // Ignore the first and last 8 symbols (filter / lock edges).
            let (a, b) = (8 * step, n.saturating_sub(8 * step));
            if b <= a {
                continue;
            }
            let e = (a..b)
                .filter(|&i| (got[i] ^ u8::from(inv)) != src[i + off])
                .count();
            if e < best.0 {
                best = (e, b - a, off, inv);
            }
        }
    }
    best
}

fn hash(path: &str) -> u64 {
    let b = std::fs::read(path).unwrap();
    b.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| {
        (h ^ u64::from(x)).wrapping_mul(0x100_0000_01b3)
    })
}

#[test]
fn gmsk_cli_chain_gen_pd_fsk_params_fsk2_bits() {
    let d = dir("gmsk");
    let (w, pd, b) = (p(&d, "gmsk.wav"), p(&d, "pd.wav"), p(&d, "bits.txt"));
    let seed = 4242u64;
    ok(&[
        "gen",
        "gmsk",
        "--bt",
        "0.3",
        "--baud",
        "12000",
        "--sr",
        "48000",
        "--freq",
        "0",
        "--complex",
        "--snr",
        "20",
        "--amp",
        "0.3",
        "--dur",
        "3",
        "--seed",
        "4242",
        "--format",
        "f32",
        "-o",
        &w,
    ]);
    let h0 = hash(&w);
    // `sa info` shows the generator's settings were stored (GEN-2: the op of the document).
    let info = ok(&["info", &w]);
    println!("{info}");
    ok(&[
        "op",
        "phase-detector",
        &w,
        "--iq",
        "--f",
        "-9000:9000",
        "br=12000",
        "-o",
        &pd,
    ]);
    let fp = json(&["fsk-params", &pd, "--json"]);
    let h = fp["h"].as_f64().unwrap();
    let bt = fp["bt"].as_f64();
    let (centre, dev) = (
        fp["centre_hz"].as_f64().unwrap(),
        fp["deviation_hz"].as_f64().unwrap(),
    );
    println!("fsk-params: {} (h {h:.4}, BT {bt:?})", fp["label"]);
    assert!((h - 0.5).abs() < 0.03, "h {h}");
    let bt = bt.expect("not Gaussian");
    assert!((bt - 0.3).abs() < 0.045, "B·T {bt}");
    let lo = format!("{}", centre - dev);
    let hi = format!("{}", centre + dev);
    ok(&["demod", "fsk2", &pd, "--lo", &lo, "--hi", &hi, "--bits", &b]);
    let got = read_bits(&b);
    let mut rng = Rng::new(seed);
    let src: Vec<u8> = (0..3 * 12000 + 2)
        .map(|_| (rng.next_u64() & 1) as u8)
        .collect();
    let (e, n, off, inv) = align(&got, &src, 1, 8, true);
    let ber = e as f64 / n.max(1) as f64;
    println!(
        "CLI GMSK: {} bits out, BER {ber:.2e} ({e}/{n}), offset {off}, inverted {inv}",
        got.len()
    );
    assert!(n > 35_000, "{n} bits compared");
    assert!(ber < 1e-3, "BER {ber}");
    assert_eq!(hash(&w), h0, "source modified");
}

#[test]
fn psk8_cli_chain_differential_bits() {
    let d = dir("psk8");
    let (w, b) = (p(&d, "p8.wav"), p(&d, "bits.txt"));
    ok(&[
        "gen", "psk", "--order", "8", "--pulse", "rrc", "--alpha", "0.35", "--baud", "1200",
        "--freq", "1800", "--sr", "8000", "--snr", "20", "--dur", "8", "--seed", "77", "--format",
        "pcm16", "-o", &w,
    ]);
    let h0 = hash(&w);
    ok(&[
        "demod",
        "psk",
        &w,
        "--n-ary",
        "8",
        "--fc",
        "1800",
        "--br",
        "1200",
        "--rrc",
        "0.35",
        "--differential",
        "--bits",
        &b,
    ]);
    let got = read_bits(&b);
    // Source: the generator's PSK-8 indices (Rng(seed) % 8, point e^{jπk/4} = PhasePlane
    // PSK-8 index k), differential Gray bits as the demodulator writes them.
    let c = Constellation::new(ConstellationKind::Psk, 8);
    let mut rng = Rng::new(77);
    let idx: Vec<u32> = (0..8 * 1200 + 2)
        .map(|_| (rng.next_u64() % 8) as u32)
        .collect();
    let src = bits::symbol_bits(&idx, &c, true);
    let (e, n, off, _) = align(&got, &src, 3, 3 * 12, false);
    let ber = e as f64 / n.max(1) as f64;
    println!(
        "CLI PSK-8 differential: {} bits out, BER {ber:.2e} ({e}/{n}), offset {} symbols",
        got.len(),
        off / 3
    );
    assert!(n > 25_000, "{n} bits compared");
    assert!(ber < 1e-3, "BER {ber}");
    assert_eq!(hash(&w), h0, "source modified");
}
