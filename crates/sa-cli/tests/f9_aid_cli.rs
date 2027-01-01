//! F-9 through the `sa` CLI: native Aaronia `.aid` recordings (unofficial layout), on the
//! trimmed fixtures of `crates/sa-io/tests/data`: info, preview, sonogram, segments, the
//! `--raw-sr` override, `--join-parts`, and the raw escape hatch.

use std::path::{Path, PathBuf};
use std::process::Command;

fn sa(args: &[&str]) -> (bool, String, String) {
    let o = Command::new(env!("CARGO_BIN_EXE_sa"))
        .args(args)
        .stdin(std::process::Stdio::null())
        .output()
        .expect("failed to run sa");
    (
        o.status.success(),
        String::from_utf8_lossy(&o.stdout).into_owned(),
        String::from_utf8_lossy(&o.stderr).into_owned(),
    )
}

fn ok(args: &[&str]) -> String {
    let (good, out, err) = sa(args);
    assert!(good, "sa {}: {out}{err}", args.join(" "));
    out
}

fn fixture(n: u32) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../sa-io/tests/data")
        .join(format!("aaronia_part000{n}.aid"))
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

#[test]
fn info_of_an_aid_part() {
    let p = fixture(1);
    let t = ok(&["info", s(&p)]);
    assert!(t.contains("Format: Aaronia .aid, 24 bit I/Q"), "{t}");
    assert!(t.contains("Kind: complex (I/Q)"), "{t}");
    assert!(t.contains("Sample rate: 10000000 Hz"), "{t}");
    assert!(t.contains(&format!("Samples: {}", 24 * 1011)), "{t}");
    assert!(
        t.contains("Recorder: Aaronia .aid (reverse-engineered layout)"),
        "{t}"
    );
    assert!(t.contains("Centre frequency: 789.884542 MHz"), "{t}");
    assert!(t.contains("derived from the header timer"), "{t}");
    assert!(t.contains("Gaps: 0 gaps"), "{t}");
    assert!(
        t.contains("Part: part 2 of 2, contiguous with the previous part"),
        "{t}"
    );
    assert!(
        t.contains("data I: peak") && t.contains("data Q: peak"),
        "{t}"
    );
}

#[test]
fn raw_sr_wins_and_join_parts() {
    let p = fixture(0);
    let t = ok(&["info", s(&p), "--raw-sr", "5000000"]);
    assert!(t.contains("Sample rate: 5000000 Hz"), "{t}");
    assert!(t.contains("set by the user"), "{t}");
    let t = ok(&["info", s(&p), "--join-parts"]);
    assert!(t.contains(&format!("Samples: {}", 48 * 1011)), "{t}");
    assert!(
        t.contains("Joined parts: 2 files read as one signal"),
        "{t}"
    );
    assert!(t.contains("Sample rate: 10000000 Hz"), "{t}");
}

#[test]
fn segment_info_and_preview() {
    let p = fixture(0);
    let t = ok(&["info", s(&p), "--start", "0.0001", "--duration", "0.0005"]);
    assert!(t.contains("Format: Aaronia .aid, 24 bit I/Q"), "{t}");
    assert!(
        t.contains("Segment samples: 1000 … 6000 (5000 samples"),
        "{t}"
    );
    let png = std::env::temp_dir().join(format!("sa-f9-aid-{}.png", std::process::id()));
    let t = ok(&[
        "preview",
        s(&p),
        "--columns",
        "16",
        "--fft",
        "256",
        "-o",
        s(&png),
    ]);
    assert!(
        t.contains("Detected: Aaronia .aid (unofficial layout)"),
        "{t}"
    );
    assert!(t.contains("Frames: 24264"), "{t}");
    assert!(t.contains("complex I/Q") && t.contains("Wrote"), "{t}");
    assert!(png.metadata().unwrap().len() > 100);
    let _ = std::fs::remove_file(&png);
}

#[test]
fn sonogram_reads_the_recording() {
    let png = std::env::temp_dir().join(format!("sa-f9-aid-sono-{}.png", std::process::id()));
    let t = ok(&["sonogram", s(&fixture(1)), "--fft", "256", "-o", s(&png)]);
    assert!(t.contains("sonogram"), "{t}");
    let _ = std::fs::remove_file(&png);
}

#[test]
fn raw_forces_plain_data() {
    // --raw is the escape hatch: the bytes as they are (i32 I/Q), the headers included.
    let t = ok(&["info", s(&fixture(1)), "--raw"]);
    assert!(t.contains("RAW i32"), "{t}");
    assert!(!t.contains("Recorder:"), "{t}");
}

#[test]
fn a_broken_aid_is_an_error_not_a_panic() {
    let d = std::env::temp_dir().join(format!("sa-f9-aid-bad-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let bytes = std::fs::read(fixture(1)).unwrap();
    let p = d.join("cut.aid");
    std::fs::write(&p, &bytes[..100]).unwrap(); // header start only
    let (good, _, err) = sa(&["info", s(&p)]);
    // Detected by magic, but no complete block: a clear error or a plain-data fallback.
    assert!(good || !err.is_empty());
    let q = d.join("garbage.aid");
    std::fs::write(&q, vec![7u8; 20_000]).unwrap();
    let (_, _, err) = sa(&["info", s(&q)]);
    assert!(!err.contains("panicked"), "{err}");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn centre_zero_is_shown_as_not_set() {
    let d = std::env::temp_dir().join(format!("sa-f9-aid-c0-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let mut b = std::fs::read(fixture(1)).unwrap();
    for blk in b.chunks_mut(8192) {
        blk[52..56].fill(0); // word 13
    }
    let p = d.join("c0.aid");
    std::fs::write(&p, b).unwrap();
    let t = ok(&["info", s(&p)]);
    assert!(t.contains("Centre frequency: not set"), "{t}");
    let _ = std::fs::remove_dir_all(&d);
}
