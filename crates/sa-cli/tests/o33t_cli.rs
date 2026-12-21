//! Tester's CLI checks of O-33 / O-36 / O-42 (`sa ofdm channels --sync BIN`, `--auto`,
//! `--blind-auto`, `--reference adp|offset`): JSON fields, the alias guard, the restart from
//! ADP's offset, refusals that keep the offset, off-grid tones, bins outside the stored bins,
//! exit codes and bad arguments. Generated HF-modem-like OFDM (sa-gen: 9600 Hz, LU 256 /
//! LG 64, Br 30 Bd, 73 QPSK channels on bins 9…81, fixed pilot on bin 81, scattered pilots)
//! at a true offset of +0.8 Hz, written as plain float WAVs (no SA metadata; --lu / --lg
//! given).

use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::OnceLock;

use sa_core::Samples;
use sa_gen::{OfdmParams, add_awgn};
use sa_io::{WavSampleFormat, write_wav_file};
use serde_json::Value;

const TRUE_OFFSET: f64 = 0.8;

fn sa(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_sa"))
        .args(args)
        .output()
        .expect("failed to run sa")
}

fn ok(args: &[&str]) -> String {
    let o = sa(args);
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(o.status.success(), "sa {args:?} failed: {err}");
    assert!(!err.contains("panicked"), "{err}");
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn fails(args: &[&str]) -> String {
    let o = sa(args);
    let err = String::from_utf8_lossy(&o.stderr).into_owned();
    assert!(!o.status.success(), "sa {args:?} unexpectedly succeeded");
    assert!(!err.contains("panicked"), "sa {args:?} panicked:\n{err}");
    err
}

fn dir() -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-o33t-cli-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Write the HF-modem-like record: `layout` 0 = fixed + scattered pilots, 1 = no pilots;
/// optional tone `(Hz, amplitude)`.
fn write(name: &str, blind: bool, tone: Option<(f64, f64)>) -> String {
    let mut p = OfdmParams::hf_modem_like(9600.0).with_duration(12.0);
    p.burst = None;
    p.offset_hz = TRUE_OFFSET;
    p.amp = 0.2;
    p.seed = 5;
    if blind {
        p.pilots.clear();
        p.scattered.clear();
    }
    let mut x = sa_gen::ofdm(&p);
    if let (Some((f, a)), Samples::Real(v)) = (tone, &mut x) {
        let v = std::sync::Arc::make_mut(v);
        for (n, y) in v.iter_mut().enumerate() {
            *y += (a * (std::f64::consts::TAU * f * n as f64 / 9600.0).cos()) as f32;
        }
    }
    let x = add_awgn(&x, 25.0, 105);
    let f = dir().join(name);
    write_wav_file(&f, &x, 9600.0, WavSampleFormat::Float32).unwrap();
    f.to_str().unwrap().to_string()
}

fn hf() -> &'static str {
    static F: OnceLock<String> = OnceLock::new();
    F.get_or_init(|| write("hf.wav", false, None))
}

fn blind() -> &'static str {
    static F: OnceLock<String> = OnceLock::new();
    F.get_or_init(|| write("blind.wav", true, None))
}

/// The HF record with a weak tone 5 Hz above bin 83 (off the channels' grid).
fn tone() -> &'static str {
    static F: OnceLock<String> = OnceLock::new();
    F.get_or_init(|| {
        write(
            "tone.wav",
            false,
            Some((83.0 * 37.5 + TRUE_OFFSET + 5.0, 0.0015)),
        )
    })
}

fn json(file: &str, extra: &[&str]) -> Value {
    let mut args = vec![
        "ofdm", "channels", file, "--lu", "256", "--lg", "64", "--json",
    ];
    args.extend_from_slice(extra);
    serde_json::from_str(&ok(&args)).expect("JSON")
}

fn text(file: &str, extra: &[&str]) -> String {
    let mut args = vec!["ofdm", "channels", file, "--lu", "256", "--lg", "64"];
    args.extend_from_slice(extra);
    ok(&args)
}

fn f(v: &Value) -> f64 {
    v.as_f64().unwrap_or_else(|| panic!("not a number: {v}"))
}

fn final_offset(v: &Value) -> f64 {
    f(&v["params"]["offset_hz"])
}

fn layout(v: &Value) -> (usize, Vec<i64>) {
    (
        v["channel_bins"].as_array().unwrap().len(),
        v["pilots"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p["bin"].as_i64().unwrap())
            .collect(),
    )
}

/// `--sync` on data bins (plain 40, scattered carrier 33) and on the pilot: the JSON names the
/// pilot synced to, the reference (ADP's) and the bound (≥ 5 % of the spacing), applied, and
/// the final shift is the truth with the channel set unchanged.
#[test]
fn sync_json_fields() {
    for (b, want_bin) in [(40, 81), (33, 81), (81, 81), (9, 81)] {
        let bs = b.to_string();
        let v = json(hf(), &["--sync", &bs]);
        let s = &v["sync"];
        assert_eq!(s["bin"], b, "{s}");
        assert_eq!(s["synced_bin"], want_bin, "{s}");
        assert_eq!(s["blind"], false, "{s}");
        assert_eq!(s["off_grid"], false, "{s}");
        assert_eq!(s["applied"], true, "{s}");
        assert!(s.get("warning").is_some(), "{s}");
        assert!(f(&s["bound_hz"]) >= 1.875 - 1e-9, "{s}");
        let r = f(&s["reference_hz"]);
        assert!((r - TRUE_OFFSET).abs() < 0.1, "ADP's {r}");
        let got = f(&s["offset_suggested_hz"]);
        assert!((got - TRUE_OFFSET).abs() < 0.05, "bin {b}: {got:+.4}");
        assert_eq!(final_offset(&v), got);
        assert_eq!(f(&s["offset_before_hz"]), r, "starts at ADP's: {s}");
        assert_eq!(layout(&v), (73, vec![81]), "bin {b}");
    }
    let t = text(hf(), &["--sync", "40"]);
    assert!(
        t.contains("sync: bin 40 is a data channel: synced to the pilot in bin 81"),
        "{t}"
    );
    assert!(t.contains("sync: frequency correction"), "{t}");
}

/// From the video's shifts the data bins sync to the pilot and to the truth.
#[test]
fn sync_from_alias_offsets() {
    for o in ["-9.19", "-6.70", "16.23"] {
        let off = format!("--offset={o}");
        let v = json(hf(), &[&off, "--sync", "35"]);
        let s = &v["sync"];
        assert_eq!(s["applied"], true, "{o}: {s}");
        assert_eq!(s["synced_bin"], 81, "{o}: {s}");
        assert!(
            (final_offset(&v) - TRUE_OFFSET).abs() < 0.15,
            "{o}: {}",
            final_offset(&v)
        );
    }
}

/// No pilots: `--sync` on a data channel is blind (O-42), at the truth.
#[test]
fn sync_blind() {
    let v = json(blind(), &["--sync", "40"]);
    let s = &v["sync"];
    assert_eq!(s["blind"], true, "{s}");
    assert_eq!(s["synced_bin"], 40, "{s}");
    assert_eq!(s["applied"], true, "{s}");
    assert!((final_offset(&v) - TRUE_OFFSET).abs() < 0.1, "{s}");
    let t = text(blind(), &["--sync", "40"]);
    assert!(t.contains("sync (blind): frequency correction"), "{t}");
}

/// A refused Sync keeps the given offset: with `--reference offset` half a symbol rate off
/// the truth every alias of the pilot lies 15 Hz from the reference.
#[test]
fn sync_refused_keeps_the_offset() {
    let v = json(
        hf(),
        &["--offset=15.8", "--reference", "offset", "--sync", "81"],
    );
    let s = &v["sync"];
    assert_eq!(s["applied"], false, "{s}");
    assert_eq!(f(&s["reference_hz"]), 15.8, "{s}");
    assert!((f(&s["bound_hz"]) - 1.875).abs() < 1e-9, "{s}");
    assert_eq!(final_offset(&v), 15.8, "state changed: {s}");
    let t = text(
        hf(),
        &["--offset=15.8", "--reference", "offset", "--sync", "81"],
    );
    assert!(
        t.contains("refused") && t.contains("kept +15.8000 Hz"),
        "{t}"
    );
}

/// Bins that cannot be synced: a noise bin inside the stored bins (not coherent: the
/// coherence reported), bins outside the stored bins (DC, far above, the i64 extremes): not
/// applied, the offset unchanged, exit 0.
#[test]
fn sync_on_bins_that_cannot_sync() {
    let v = json(hf(), &["--sync", "83"]);
    let s = &v["sync"];
    assert_eq!(s["applied"], false, "{s}");
    assert!(f(&s["coherence"]) < 0.3, "{s}");
    let adp = final_offset(&v);
    assert!((adp - TRUE_OFFSET).abs() < 0.1);
    let t = text(hf(), &["--sync", "83"]);
    assert!(
        t.contains("is not coherent") && t.contains("offset unchanged"),
        "{t}"
    );
    for b in [
        "0",
        "500",
        "-3",
        "9223372036854775807",
        "-9223372036854775808",
    ] {
        let v = json(hf(), &["--sync", b]);
        let s = &v["sync"];
        assert_eq!(s["applied"], false, "{b}: {s}");
        assert!(s["coherence"].is_null(), "{b}: {s}");
        assert_eq!(final_offset(&v), adp, "{b}");
        let t = text(hf(), &["--sync", b]);
        assert!(t.contains("outside the stored bins"), "{b}: {t}");
    }
}

/// A coherent tone 5 Hz above bin 83 (off the channels' grid) syncs to itself, not guarded:
/// applied with `off_grid`, its offset beyond the bound, and a note in the text.
#[test]
fn sync_off_grid_tone() {
    let v = json(tone(), &["--sync", "83"]);
    let s = &v["sync"];
    assert_eq!(s["off_grid"], true, "{s}");
    assert_eq!(s["applied"], true, "{s}");
    let got = final_offset(&v);
    assert!((got - (TRUE_OFFSET + 5.0)).abs() < 0.05, "{got:+.4}");
    assert!((got - f(&s["reference_hz"])).abs() > f(&s["bound_hz"]));
    let t = text(tone(), &["--sync", "83"]);
    assert!(t.contains("this tone is not on the channels' grid"), "{t}");
}

/// `--auto` from a given offset beyond the bound analyses again at ADP's first
/// (`restarted_from_hz`), then lands on the truth with the layout of the truth; within the
/// bound it starts from the given offset (no restart).
#[test]
fn auto_restart_json() {
    for o in [-29.2, -6.7, -1.2, 8.3, 16.23, 23.69, 30.8] {
        let off = format!("--offset={o}");
        let v = json(hf(), &[&off, "--auto"]);
        let a = &v["auto"];
        let r = f(&a["reference_hz"]);
        let bound = f(&a["bound_hz"]);
        assert_eq!(a["applied"], true, "{o}: {a}");
        if (o - r).abs() > bound {
            assert_eq!(f(&a["restarted_from_hz"]), o, "{o}: {a}");
            assert_eq!(f(&a["offset_before_hz"]), r, "{o}: {a}");
        } else {
            assert!(a["restarted_from_hz"].is_null(), "{o}: {a}");
            assert_eq!(f(&a["offset_before_hz"]), o, "{o}: {a}");
        }
        assert!(
            (final_offset(&v) - TRUE_OFFSET).abs() < 0.05,
            "{o}: {}",
            final_offset(&v)
        );
        assert_eq!(layout(&v), (73, vec![81]), "{o}");
    }
    let t = text(hf(), &["--offset=-6.7", "--auto"]);
    assert!(t.contains("analysed again at ADP's offset"), "{t}");
}

/// `--blind-auto` from far off ADP's restarts there and lands on the truth; JSON fields.
#[test]
fn blind_auto_restart_json() {
    for o in [-6.7, 16.23] {
        let off = format!("--offset={o}");
        let v = json(blind(), &[&off, "--blind-auto"]);
        let b = &v["blind_auto"];
        assert_eq!(b["applied"], true, "{o}: {b}");
        assert_eq!(f(&b["restarted_from_hz"]), o, "{b}");
        assert!(f(&b["bound_hz"]) >= 1.875 - 1e-9, "{b}");
        assert!(b["reference_hz"].is_number(), "{b}");
        assert_eq!(b["m"], 4, "{b}");
        assert!(
            (final_offset(&v) - TRUE_OFFSET).abs() < 0.05,
            "{o}: {}",
            final_offset(&v)
        );
    }
}

/// Same gap as `o33t_sync_auto::blind_auto_within_the_bound` through the CLI: 1.25 Hz off
/// ADP's (within its bound) `--blind-auto` neither restarts nor corrects.
#[test]
fn blind_auto_within_the_bound() {
    let v = json(blind(), &["--offset=2.05", "--blind-auto"]);
    let b = &v["blind_auto"];
    assert_eq!(b["applied"], true, "{b}");
    assert!((final_offset(&v) - TRUE_OFFSET).abs() < 0.05, "{v}");
}

/// `--reference offset`: the given offset is the reference (± 5 % of the spacing) also when
/// ADP ran; no restart (the reference is the start). At 8.3 Hz (the model-B branch 7.5 Hz
/// above the truth) the user's reference is obeyed.
#[test]
fn reference_offset() {
    let v = json(hf(), &["--offset=0.9", "--reference", "offset", "--auto"]);
    let a = &v["auto"];
    assert_eq!(f(&a["reference_hz"]), 0.9, "{a}");
    assert!((f(&a["bound_hz"]) - 1.875).abs() < 1e-9, "{a}");
    assert_eq!(a["applied"], true, "{a}");
    assert!((final_offset(&v) - TRUE_OFFSET).abs() < 0.05, "{a}");
    let v = json(hf(), &["--offset=8.3", "--reference", "offset", "--auto"]);
    let a = &v["auto"];
    assert_eq!(f(&a["reference_hz"]), 8.3, "{a}");
    assert!(a["restarted_from_hz"].is_null(), "{a}");
    let got = final_offset(&v);
    assert!((got - 8.3).abs() <= 1.875, "{a}");
    // The --sync reference too.
    let v = json(
        hf(),
        &["--offset=0.9", "--reference", "adp", "--sync", "40"],
    );
    assert!((f(&v["sync"]["reference_hz"]) - TRUE_OFFSET).abs() < 0.1);
    let v = json(
        hf(),
        &["--offset=0.9", "--reference", "offset", "--sync", "40"],
    );
    assert_eq!(f(&v["sync"]["reference_hz"]), 0.9);
}

/// Bad arguments fail with a message (exit ≠ 0, no panic).
#[test]
fn bad_arguments() {
    let base = |extra: &[&str]| {
        let mut a = vec!["ofdm", "channels", hf(), "--lu", "256", "--lg", "64"];
        a.extend_from_slice(extra);
        a.iter().map(|s| s.to_string()).collect::<Vec<_>>()
    };
    for extra in [
        vec!["--reference", "offset", "--auto"],
        vec!["--reference", "typed", "--offset=1", "--auto"],
        vec!["--sync", "40", "--auto"],
        vec!["--sync", "40", "--blind-auto"],
        vec!["--auto", "--blind-auto"],
        vec!["--sync", "abc"],
        vec!["--sync"],
        vec!["--sync", "1.5"],
    ] {
        let a = base(&extra);
        let a: Vec<&str> = a.iter().map(String::as_str).collect();
        let e = fails(&a);
        assert!(!e.trim().is_empty(), "{extra:?}: no message");
        eprintln!("{extra:?}: {}", e.lines().next().unwrap_or(""));
    }
    // A missing file.
    fails(&["ofdm", "channels", "/nonexistent/o33t.wav", "--sync", "40"]);
}

/// The record without pilots at `snr` dB.
fn blind_at(snr: f64) -> String {
    let mut p = OfdmParams::hf_modem_like(9600.0).with_duration(12.0);
    p.burst = None;
    p.offset_hz = TRUE_OFFSET;
    p.amp = 0.2;
    p.seed = 5;
    p.pilots.clear();
    p.scattered.clear();
    let x = add_awgn(&sa_gen::ofdm(&p), snr, 106);
    let f = dir().join(format!("blind-{snr}.wav"));
    write_wav_file(&f, &x, 9600.0, WavSampleFormat::Float32).unwrap();
    f.to_str().unwrap().to_string()
}

/// O-42: a blind Auto that fails also after its retry at ADP's offset (0 dB: ADP works, the
/// data's 4th power is not above noise) keeps the given offset as the final one and says where
/// it retried; from within the blind pull-in of ADP's (±Br/(18·M) ≈ 0.42 Hz) there is no retry.
#[test]
fn failed_blind_retry_keeps_the_offset() {
    let f = blind_at(0.0);
    let v = json(&f, &["--offset=2.0", "--blind-auto"]);
    let b = &v["blind_auto"];
    assert_eq!(b["applied"], false, "{b}");
    assert_eq!(final_offset(&v), 2.0, "{v}");
    let r = f64_of(&b["reference_hz"]);
    assert_eq!(f64_of(&b["retried_at_hz"]), r, "{b}");
    assert!(b["restarted_from_hz"].is_null(), "{b}");
    let t = text(&f, &["--offset=2.0", "--blind-auto"]);
    assert!(
        t.contains("no lock at ADP's offset either: kept +2.0000 Hz"),
        "{t}"
    );
    // Within the pull-in: no retry.
    let near = format!("--offset={}", r + 0.3);
    let v = json(&f, &[near.as_str(), "--blind-auto"]);
    let b = &v["blind_auto"];
    assert_eq!(b["applied"], false, "{b}");
    assert!(b["retried_at_hz"].is_null(), "{b}");
    assert!((final_offset(&v) - (r + 0.3)).abs() < 1e-9, "{v}");
}

fn f64_of(v: &Value) -> f64 {
    v.as_f64().unwrap_or_else(|| panic!("not a number: {v}"))
}
