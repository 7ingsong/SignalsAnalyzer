//! Tester, P-11 / P-14 through the CLI on I/Q records with Br above Fd/2 (the upsampled
//! front-end), beyond `p11t_cli.rs`: QAM-16 and 8-PSK, the equalizer, the ISD corrector
//! (`--isd auto`), a V fragment (`--t`: range, symbols and the bit stream in the record's
//! units), `sa pp-quality` (block times in record seconds; real records refused above Fd/2),
//! the fold warning of `sa demod` when (1 + α)·Br > Fd, and the source file left untouched.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const SR: f64 = 48_000.0;

fn sa(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_sa"))
        .args(args)
        .output()
        .expect("failed to run sa")
}

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-p11x-cli-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A complex shaped signal at 48 kHz: `kind` psk / qam, `order`, Br `baud`, carrier `freq`.
fn gen_iq(path: &Path, kind: &str, order: &str, baud: &str, freq: &str, alpha: &str, dur: &str) {
    let p = path.to_str().unwrap();
    let o = sa(&[
        "gen",
        "--sr",
        "48000",
        "--baud",
        baud,
        "--freq",
        freq,
        "--pulse",
        "rrc",
        "--alpha",
        alpha,
        "--snr",
        "26",
        "--order",
        order,
        "--dur",
        dur,
        "--seed",
        "17",
        "--complex",
        "--output",
        p,
        kind,
    ]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
}

fn json(o: &Output) -> serde_json::Value {
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    serde_json::from_slice(&o.stdout).expect("JSON")
}

fn locked(j: &serde_json::Value, tag: &str, min_mer: f64) {
    let s = &j["stats"];
    assert_eq!(s["carrier_locked"], true, "{tag}: {s}");
    assert_eq!(s["clock_locked"], true, "{tag}: {s}");
    assert!(s["mer_db"].as_f64().unwrap() > min_mer, "{tag}: {s}");
}

/// QAM-16 and 8-PSK at 30 000 Bd, the equalizer and the ISD corrector at 30 000 Bd: all lock
/// with the MER of the generated Es/N0 (≈ 28 dB) within a few dB; Br and the carrier in
/// the record's units.
#[test]
fn qam_psk8_eq_and_isd_on_iq_above_half_fd() {
    let d = dir("mods");
    let q = d.join("qam16.wav");
    gen_iq(&q, "qam", "16", "30000", "-1200", "0.35", "0.5");
    let j = json(&sa(&[
        "demod",
        "qam",
        "--qam",
        "16",
        "--fc",
        "-1200",
        "--br",
        "30000",
        "--json",
        q.to_str().unwrap(),
    ]));
    locked(&j, "QAM-16", 23.0);
    let s = &j["stats"];
    assert!(
        (s["final_br"].as_f64().unwrap() / 30_000.0 - 1.0).abs() < 1e-4,
        "{s}"
    );
    assert!(
        (s["final_carrier_hz"].as_f64().unwrap() + 1200.0).abs() < 10.0,
        "{s}"
    );
    let p8 = d.join("psk8.wav");
    gen_iq(&p8, "psk", "8", "30000", "900", "0.35", "0.5");
    let f = p8.to_str().unwrap();
    for extra in [
        &[][..],
        &["--eq"][..],
        &["--isd", "auto", "--isd", "steps=2"][..],
    ] {
        let mut args = vec![
            "demod", "psk", "--n-ary", "8", "--fc", "900", "--br", "30000", "--json",
        ];
        args.extend_from_slice(extra);
        args.push(f);
        let j = json(&sa(&args));
        locked(&j, &format!("8-PSK {extra:?}"), 22.0);
        if extra.first() == Some(&"--eq") {
            assert!(!j["equalizer"].is_null(), "the equalizer report");
        }
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// `--t A:B` at 38 000 Bd (α 0.2, L = 4): the range is [A·Fd, B·Fd) in record samples, the
/// symbols about (B − A)·Br, the bit stream two bits per symbol; the same stretch is decoded
/// as in the whole-file run (the segment's bits appear in the whole run's bits at about
/// A·Br symbols). The source file is not modified.
#[test]
fn fragment_and_bits_in_record_units() {
    let d = dir("frag");
    let f = d.join("qpsk38k.wav");
    gen_iq(&f, "psk", "4", "38000", "500", "0.2", "1.0");
    let before = std::fs::read(&f).unwrap();
    let fs = f.to_str().unwrap();
    let (bits_all, bits_seg) = (d.join("all.txt"), d.join("seg.txt"));
    let ja = json(&sa(&[
        "demod",
        "psk",
        "--fc",
        "500",
        "--br",
        "38000",
        "--rrc",
        "0.2",
        "--json",
        "--bits",
        bits_all.to_str().unwrap(),
        fs,
    ]));
    locked(&ja, "whole", 22.0);
    let js = json(&sa(&[
        "demod",
        "psk",
        "--fc",
        "500",
        "--br",
        "38000",
        "--rrc",
        "0.2",
        "--t",
        "0.25:0.75",
        "--json",
        "--bits",
        bits_seg.to_str().unwrap(),
        fs,
    ]));
    locked(&js, "fragment", 22.0);
    let r = &js["range"];
    assert_eq!(
        (r[0].as_u64().unwrap(), r[1].as_u64().unwrap()),
        ((0.25 * SR) as u64, (0.75 * SR) as u64),
        "{js}"
    );
    let n = js["stats"]["symbols"].as_f64().unwrap();
    assert!((n - 0.5 * 38_000.0).abs() <= 3.0, "{n} symbols");
    let read = |p: &Path| -> Vec<u8> {
        std::fs::read_to_string(p)
            .unwrap()
            .bytes()
            .filter(|b| *b == b'0' || *b == b'1')
            .collect()
    };
    let (all, seg) = (read(&bits_all), read(&bits_seg));
    assert_eq!(seg.len() as f64, 2.0 * n, "two bits per symbol");
    // The segment's bits 2000..4000 (after its acquisition) are found in the whole run's
    // bits near 2·(0.25·Br + 1000), up to the QPSK phase ambiguity of the two runs (the
    // same stream, its complement — 180° — or one of the two 90° Gray rotations).
    let probe = &seg[2000..4000];
    let centre = 2 * (0.25 * 38_000.0) as usize + 2000;
    let found = (centre - 40..centre + 40).step_by(2).find(|&k| {
        let w = &all[k..k + 2000];
        let same = w.iter().zip(probe).filter(|(a, b)| a == b).count();
        same >= 1990 || same <= 10 || {
            // ±90°: I/Q swapped with one rail inverted.
            let pairs = |s: &[u8]| s.chunks(2).map(|c| (c[0], c[1])).collect::<Vec<_>>();
            let (pw, pp) = (pairs(w), pairs(probe));
            let rot = |f: &dyn Fn((u8, u8)) -> (u8, u8)| {
                pw.iter().zip(&pp).filter(|(a, b)| f(**a) == **b).count() >= 995
            };
            rot(&|(a, b)| (b, a ^ 1)) || rot(&|(a, b)| (b ^ 1, a))
        }
    });
    assert!(
        found.is_some(),
        "the fragment's bits are not the whole run's near {centre}"
    );
    assert_eq!(
        std::fs::read(&f).unwrap(),
        before,
        "the source file was modified"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// `sa pp-quality` at 30 000 Bd on I/Q: 256-symbol blocks of 256/Br s in record seconds,
/// covering `--t` without gaps, every block locked near the generated S/N; a real record above
/// Fd/2 is refused with the reason.
#[test]
fn pp_quality_on_iq_above_half_fd() {
    let d = dir("ppq");
    let f = d.join("q30.wav");
    gen_iq(&f, "psk", "4", "30000", "700", "0.35", "1.0");
    let j = json(&sa(&[
        "pp-quality",
        "--fc",
        "700",
        "--br",
        "30000",
        "--block-symbols",
        "256",
        "--t",
        "0.2:0.6",
        "--json",
        f.to_str().unwrap(),
    ]));
    let blocks = j["blocks"].as_array().unwrap();
    assert!(blocks.len() >= 40, "{} blocks", blocks.len());
    let t = |b: &serde_json::Value, k: &str| b[k].as_f64().unwrap();
    assert!((t(&blocks[0], "start_s") - 0.2).abs() < 1e-9);
    assert!((t(blocks.last().unwrap(), "end_s") - 0.6).abs() < 1e-9);
    for (i, b) in blocks.iter().enumerate() {
        let dur = t(b, "end_s") - t(b, "start_s");
        assert!((dur * 30_000.0 - 256.0).abs() < 8.0, "block {i}: {dur} s");
        if i > 0 {
            assert!((t(&blocks[i - 1], "end_s") - t(b, "start_s")).abs() < 1e-12);
        }
        assert_eq!(b["carrier_locked"], true, "block {i}: {b}");
        assert!(t(b, "snr_db") > 20.0, "block {i}: {b}");
    }
    let real = d.join("real.wav");
    let o = sa(&[
        "gen",
        "--sr",
        "48000",
        "--baud",
        "12000",
        "--freq",
        "12000",
        "--pulse",
        "rrc",
        "--alpha",
        "0.35",
        "--order",
        "4",
        "--dur",
        "0.5",
        "--output",
        real.to_str().unwrap(),
        "psk",
    ]);
    assert!(o.status.success());
    let o = sa(&[
        "pp-quality",
        "--fc",
        "12000",
        "--br",
        "30000",
        real.to_str().unwrap(),
    ]);
    assert!(!o.status.success());
    let e = String::from_utf8_lossy(&o.stderr);
    assert!(e.contains("real record"), "{e}");
    let _ = std::fs::remove_dir_all(&d);
}

/// The demodulator's band warning: RRC 0.35 at 38 000 Bd on I/Q ((1 + α)·Br = 51 300 Hz >
/// 48 kHz) demodulates with the warning (JSON `warnings`); α 0.2 (45 600 Hz) has none.
#[test]
fn demod_band_warning() {
    let d = dir("warn");
    let f = d.join("q38.wav");
    gen_iq(&f, "psk", "4", "38000", "300", "0.2", "0.5");
    let run = |alpha: &str| {
        json(&sa(&[
            "demod",
            "psk",
            "--fc",
            "300",
            "--br",
            "38000",
            "--rrc",
            alpha,
            "--json",
            f.to_str().unwrap(),
        ]))
    };
    let w = run("0.35");
    let ws = w["warnings"].to_string();
    assert!(ws.contains("occupied band"), "{ws}");
    let ok = run("0.2");
    assert!(
        !ok["warnings"].to_string().contains("occupied band"),
        "{ok}"
    );
    locked(&ok, "α 0.2", 22.0);
    let _ = std::fs::remove_dir_all(&d);
}
