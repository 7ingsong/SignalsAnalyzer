//! Tester, K-4 (0.15 follow-up): `sa classify --json` carries the order measured on the
//! equalized symbols (`tools.symbols`: the reading with `moments`, `radial_kurtosis`,
//! `qam_like`, `clear`, the frame fold, the window and the STANAG 4285 probe count) and the new
//! X^N fields (`line_share`, `side_pair`, `clock_pair`), on synthetic serial-tone records
//! whose frames repeat an 80-symbol BPSK sync (2400 Bd, 1800 Hz, 8000 Hz, RRC 0.35); the text
//! report names the QAM-like reading. A plain PSK has no `tools.symbols` (null).

use std::path::{Path, PathBuf};
use std::process::Command;

use sa_core::Samples;
use sa_gen::Constellation;
use serde_json::Value;

const SR: f64 = 8000.0;
const BR: f64 = 2400.0;

struct Dir(PathBuf);

impl Dir {
    fn new(tag: &str) -> Dir {
        let d = std::env::temp_dir().join(format!("sa-k6t-cli-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        Dir(d)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn rng(seed: u64) -> impl FnMut() -> u64 {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    }
}

/// 120 frames of 176 random `data` symbols then a fixed 80-symbol BPSK sync, at 20 / 25 dB,
/// written as a float WAV.
fn framed_wav(d: &Path, name: &str, data: Constellation, snr: f64) -> String {
    let mut r = rng(5);
    let sync: Vec<(f64, f64)> = (0..80)
        .map(|_| Constellation::Bpsk.point((r() % 2) as u32))
        .collect();
    let mut pts = Vec::new();
    for _ in 0..120 {
        pts.extend((0..176).map(|_| data.point((r() % u64::from(data.order())) as u32)));
        pts.extend(sync.iter().copied());
    }
    let p = sa_gen::ShapedParams {
        constellation: data,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: 1800.0,
        baud: BR,
        len: (pts.len() as f64 * SR / BR).round() as usize,
        amp: 0.3,
        complex: false,
        seed: 3,
    };
    let x = sa_gen::shaped_with(
        &p,
        &sa_gen::ShapedExtra {
            symbols: Some(pts),
            ..sa_gen::ShapedExtra::default()
        },
    );
    let x = sa_gen::add_awgn(&x, snr, 7);
    write(d, name, &x, SR)
}

fn write(d: &Path, name: &str, x: &Samples, sr: f64) -> String {
    let path = d.join(name);
    sa_io::write_wav_file_meta(&path, x, sr, sa_io::WavSampleFormat::Float32, None).unwrap();
    path.to_str().unwrap().to_string()
}

fn sa(args: &[&str]) -> String {
    let o = Command::new(env!("CARGO_BIN_EXE_sa"))
        .args(args)
        .output()
        .expect("failed to run sa");
    assert!(
        o.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    String::from_utf8(o.stdout).unwrap()
}

fn json(file: &str) -> Value {
    let out = sa(&["classify", file, "--json"]);
    serde_json::from_str(&out).unwrap_or_else(|e| panic!("{file}: {e}: {out}"))
}

/// The `tools.symbols` object and its reading's fields, typed.
fn check_symbols(j: &Value, what: &str) -> Value {
    let so = &j["tools"]["symbols"];
    assert!(so.is_object(), "{what}: no tools.symbols: {}", j["tools"]);
    for k in [
        "br",
        "carrier",
        "mer_db",
        "final_carrier_hz",
        "window_start_s",
        "window_end_s",
    ] {
        assert!(so[k].is_f64(), "{what}: symbols.{k}: {so}");
    }
    for k in ["windows", "s4285_hits", "s4285_frames"] {
        assert!(so[k].is_u64(), "{what}: symbols.{k}: {so}");
    }
    assert!(so["s4285"].is_boolean(), "{what}: {so}");
    let rd = &so["reading"];
    assert!(rd["radial_kurtosis"].is_f64(), "{what}: {rd}");
    assert!(rd["qam_like"].is_boolean(), "{what}: {rd}");
    assert!(rd["clear"].is_boolean(), "{what}: {rd}");
    assert!(rd["symbols"].is_u64(), "{what}: {rd}");
    assert!(rd["periodic_positions"].is_u64(), "{what}: {rd}");
    assert!(
        rd["order"].is_null() || rd["order"].is_u64(),
        "{what}: {rd}"
    );
    let ms: Vec<u64> = rd["moments"]
        .as_array()
        .unwrap_or_else(|| panic!("{what}: moments: {rd}"))
        .iter()
        .map(|m| {
            let r = m["r"].as_f64().expect("r");
            assert!((0.0..=1.0).contains(&r), "{what}: {m}");
            m["m"].as_u64().expect("m")
        })
        .collect();
    assert_eq!(ms, [2, 4, 8], "{what}: {rd}");
    // The new X^N fields.
    let xn = &j["tools"]["harmonics"];
    assert!(xn["line_share"].is_f64(), "{what}: line_share: {xn}");
    assert!(xn["side_pair"].is_object(), "{what}: side_pair: {xn}");
    for k in ["spacing", "lower_db", "upper_db", "line_db"] {
        assert!(xn["side_pair"][k].is_f64(), "{what}: side_pair.{k}: {xn}");
    }
    assert!(
        xn["clock_pair"].is_null() || xn["clock_pair"].is_object(),
        "{what}: {xn}"
    );
    so.clone()
}

/// 16-QAM under the sync: `qam_like` true, the kurtosis below 2.5, no clear order, no n-Ary;
/// the text report says "QAM-like". QPSK under the sync: `qam_like` false, the kurtosis 2.5 or
/// more, a clear order 4, label QPSK. A plain QPSK (sa gen psk): `tools.symbols` null.
#[test]
fn classify_json_carries_the_symbol_order() {
    let d = Dir::new("symbols");
    let qam = framed_wav(&d.0, "qam16_sync.wav", Constellation::Qam16, 25.0);
    let j = json(&qam);
    let so = check_symbols(&j, "16-QAM");
    let rd = &so["reading"];
    assert_eq!(rd["qam_like"], true, "16-QAM: {rd}");
    assert!(
        rd["radial_kurtosis"].as_f64().unwrap() < 2.5,
        "16-QAM: {rd}"
    );
    assert_eq!(rd["clear"], false, "16-QAM: {rd}");
    assert!(j["params"]["n_ary"].is_null(), "16-QAM: {}", j["params"]);
    assert!(
        j["confidence"].as_f64().unwrap() <= 0.45 + 1e-9,
        "16-QAM: {}",
        j["ranked"]
    );
    let text = sa(&["classify", &qam]);
    assert!(text.contains("QAM-like"), "16-QAM text:\n{text}");

    let qpsk = framed_wav(&d.0, "qpsk_sync.wav", Constellation::Qpsk, 20.0);
    let j = json(&qpsk);
    let so = check_symbols(&j, "QPSK");
    let rd = &so["reading"];
    assert_eq!(rd["qam_like"], false, "QPSK: {rd}");
    assert!(rd["radial_kurtosis"].as_f64().unwrap() >= 2.5, "QPSK: {rd}");
    assert_eq!(rd["clear"], true, "QPSK: {rd}");
    assert_eq!(rd["order"], 4, "QPSK: {rd}");
    assert_eq!(rd["frame_symbols"], 256, "QPSK: {rd}");
    assert_eq!(j["label"], "QPSK", "QPSK: {}", j["ranked"]);
    assert_eq!(j["params"]["n_ary"], 4, "QPSK: {}", j["params"]);
    assert_eq!(so["s4285"], false, "QPSK: {so}");

    let g = sa_gen::GenSpec::parse_args(&[
        "psk", "--order", "4", "--sr", "8000", "--dur", "8", "--freq", "1800", "--baud", "1200",
        "--pulse", "rrc", "--snr", "20", "--seed", "4",
    ])
    .unwrap();
    let g = sa_gen::generate(&g, &sa_gen::no_progress).unwrap();
    let plain = write(&d.0, "qpsk_plain.wav", &g.samples, g.sample_rate);
    let j = json(&plain);
    assert!(
        j["tools"]["symbols"].is_null(),
        "plain QPSK: {}",
        j["tools"]
    );
    assert_eq!(j["label"], "QPSK", "plain QPSK: {}", j["ranked"]);
}
