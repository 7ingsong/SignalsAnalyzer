//! Tester M3: `sa measure … --json` schema and parity with the library calls.

use std::path::PathBuf;
use std::process::Command;

use sa_analysis::measure;
use sa_core::Selection;
use sa_io::{ChannelSelection, WavFile};

fn ok(args: &[&str]) -> String {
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

fn dir() -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-m3t-cli-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// serde_json's default parser is not exactly round-trip for f64 (last ulp).
fn close(a: Option<f64>, b: f64) {
    let a = a.expect("number");
    assert!((a - b).abs() <= 1e-12 * b.abs().max(1.0), "{a} vs {b}");
}

fn keys(v: &serde_json::Value) -> Vec<String> {
    let mut k: Vec<String> = v.as_object().unwrap().keys().cloned().collect();
    k.sort();
    k
}

#[test]
fn measure_json_schema_and_library_parity() {
    let d = dir();
    let q = d.join("q.wav").to_str().unwrap().to_string();
    ok(&[
        "gen", "qpsk", "--pulse", "rrc", "--sr", "8000", "--freq", "1800", "--baud", "1200",
        "--dur", "3", "--amp", "0.3", "--snr", "20", "--format", "f32", "-o", &q,
    ]);
    let sig = WavFile::open(&q)
        .unwrap()
        .read_signal(ChannelSelection::Single(0))
        .unwrap();
    let sr = sig.info.sample_rate;
    let sel = Selection::default()
        .with_time((0.5 * sr).round() as usize, (2.5 * sr).round() as usize)
        .with_freq(1000.0, 2600.0);

    // measure freq
    let v: serde_json::Value = serde_json::from_str(&ok(&[
        "measure",
        "freq",
        &q,
        "--t",
        "0.5:2.5",
        "--f",
        "1000:2600",
        "--json",
    ]))
    .unwrap();
    assert_eq!(keys(&v), ["band", "line", "range"]);
    assert_eq!(
        keys(&v["line"]),
        [
            "amp",
            "decimation",
            "duration_s",
            "freq",
            "noise_bw_hz",
            "samples_used",
            "snr_db",
            "status",
            "uncertainty_hz",
            "window"
        ]
    );
    let m = measure::measure_freq(&sig, &sel, &sa_dsp::no_progress).unwrap();
    close(v["line"]["freq"].as_f64(), m.line.freq);
    close(v["line"]["snr_db"].as_f64(), m.line.snr_db);
    assert_eq!(v["range"], serde_json::json!([m.range.0, m.range.1]));
    assert_eq!(v["band"], serde_json::json!([1000.0, 2600.0]));

    // measure adp
    let v: serde_json::Value = serde_json::from_str(&ok(&[
        "measure",
        "adp",
        &q,
        "--t",
        "0.5:2.5",
        "--f",
        "1000:2600",
        "--json",
    ]))
    .unwrap();
    assert_eq!(
        keys(&v),
        [
            "activity",
            "band",
            "best",
            "candidates",
            "carriers_removed",
            "confidence",
            "periodicity",
            "range"
        ]
    );
    assert_eq!(
        keys(&v["best"]),
        [
            "both",
            "br",
            "detector",
            "kind",
            "prominence_db",
            "score_db",
            "snr_db",
            "uncertainty"
        ]
    );
    let r = measure::adp(
        &sig,
        &sel,
        &measure::AdpParams::default(),
        &sa_dsp::no_progress,
    )
    .unwrap();
    close(v["best"]["br"].as_f64(), r.best.unwrap().br);
    close(v["confidence"].as_f64(), r.confidence);
    assert_eq!(
        v["candidates"].as_array().unwrap().len(),
        r.candidates.len()
    );
    assert!(matches!(
        v["best"]["detector"].as_str(),
        Some("Envelope" | "MfskClock")
    ));
    // --br-range restricts the search.
    let v2: serde_json::Value = serde_json::from_str(&ok(&[
        "measure",
        "adp",
        &q,
        "--f",
        "1000:2600",
        "--br-range",
        "1500:3000",
        "--json",
    ]))
    .unwrap();
    for c in v2["candidates"].as_array().unwrap() {
        let b = c["br"].as_f64().unwrap();
        assert!((1490.0..=3010.0).contains(&b), "{b}");
    }

    // measure spectrum
    let v: serde_json::Value = serde_json::from_str(&ok(&[
        "measure",
        "spectrum",
        &q,
        "--fft",
        "4096",
        "--zero-pad",
        "2",
        "--peaks",
        "3",
        "--f",
        "1000:2600",
        "--json",
    ]))
    .unwrap();
    assert_eq!(
        keys(&v),
        [
            "averaging",
            "df_hz",
            "enbw_hz",
            "fft_len",
            "occupied_bandwidth",
            "peaks",
            "ranking",
            "seg_len",
            "segments"
        ]
    );
    let p = sa_dsp::spectrum::WelchParams {
        fft_size: 4096,
        zero_pad: 2,
        ..Default::default()
    };
    let s = measure::spectrum(&sig, &Selection::default(), &p, &sa_dsp::no_progress).unwrap();
    assert_eq!(v["fft_len"].as_u64().unwrap() as usize, s.fft_len);
    assert_eq!(v["segments"].as_u64().unwrap() as usize, s.segments);
    close(v["df_hz"].as_f64(), s.df);
    // The CLI's cleaned list (no DC / edge junk, no sub-peaks): SP-2.
    let pk = s.clean_peaks(
        3,
        Some((1000.0, 2600.0)),
        sa_dsp::spectrum::PeakRanking::Prominence,
    );
    let jp = v["peaks"].as_array().unwrap();
    assert_eq!(jp.len(), pk.len());
    for (a, b) in jp.iter().zip(&pk) {
        assert_eq!(keys(a), ["freq_hz", "level_db", "prominence_db"]);
        close(a["freq_hz"].as_f64(), b.freq);
        close(a["level_db"].as_f64(), b.level_db);
    }
    // Errors: JSON mode does not print a partial document to stdout.
    let o = Command::new(env!("CARGO_BIN_EXE_sa"))
        .args(["measure", "adp", &q, "--t", "0:0.01", "--json"])
        .output()
        .unwrap();
    assert!(!o.status.success());
    assert!(
        o.stdout.is_empty(),
        "{}",
        String::from_utf8_lossy(&o.stdout)
    );
    std::fs::remove_dir_all(&d).unwrap();
}
