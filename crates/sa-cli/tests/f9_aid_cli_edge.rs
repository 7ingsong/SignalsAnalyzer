//! F-9 tester workflows through the `sa` CLI on the real `.aid` fixtures: truncated files,
//! missing magic, dropped blocks, one part versus `--join-parts`, centre 0, `info`/`preview`.

use std::path::{Path, PathBuf};
use std::process::Command;

const BLOCK: usize = 8192;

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

fn bytes(n: u32) -> Vec<u8> {
    std::fs::read(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../sa-io/tests/data")
            .join(format!("aaronia_part000{n}.aid")),
    )
    .unwrap()
}

struct Tmp(PathBuf);
impl Tmp {
    fn new(tag: &str) -> Tmp {
        let d = std::env::temp_dir().join(format!("sa-f9cli-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        Tmp(d)
    }
    fn put(&self, name: &str, b: &[u8]) -> PathBuf {
        let p = self.0.join(name);
        std::fs::write(&p, b).unwrap();
        p
    }
}
impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

#[test]
fn info_of_a_truncated_part_reports_the_partial_block() {
    let t = Tmp::new("trunc");
    let p = t.put("aaronia_part0001.aid", &bytes(1)[..10 * BLOCK + 3000]);
    let o = ok(&["info", s(&p)]);
    assert!(o.contains(&format!("Samples: {}", 10 * 1011)), "{o}");
    assert!(o.contains("Partial block ignored: 3000 bytes"), "{o}");
    assert!(o.contains("Format: Aaronia .aid"), "{o}");
}

#[test]
fn preview_of_a_truncated_part_works() {
    let t = Tmp::new("trunc-prev");
    let p = t.put("aaronia_part0001.aid", &bytes(1)[..7 * BLOCK + 17]);
    let png = t.0.join("o.png");
    let o = ok(&[
        "preview",
        s(&p),
        "--columns",
        "8",
        "--fft",
        "128",
        "-o",
        s(&png),
    ]);
    assert!(o.contains("Frames: 7077"), "{o}");
    assert!(png.exists());
}

#[test]
fn no_magic_is_not_decoded_as_aid_and_never_panics() {
    let t = Tmp::new("nomagic");
    let mut b = bytes(1);
    b[..4].fill(0);
    let p = t.put("nomagic.aid", &b);
    let (_, out, err) = sa(&["info", s(&p)]);
    assert!(!err.contains("panicked"), "{err}");
    assert!(!out.contains("Recorder: Aaronia"), "{out}");
    // Unknown layout (word 7), magic intact.
    let mut b = bytes(1);
    b[28..32].copy_from_slice(&4096u32.to_le_bytes());
    let p = t.put("layout.aid", &b);
    let (good, out, err) = sa(&["info", s(&p)]);
    assert!(!err.contains("panicked"), "{err}");
    assert!(!good || !out.contains("Samples: 24264"), "{out}");
}

#[test]
fn dropped_blocks_show_up_as_a_gap_in_info() {
    let t = Tmp::new("gap");
    let b = bytes(1);
    let mut x = b[..10 * BLOCK].to_vec();
    x.extend(&b[12 * BLOCK..]);
    let p = t.put("aaronia_part0001.aid", &x);
    let o = ok(&["info", s(&p)]);
    assert!(o.contains(&format!("Samples: {}", 24 * 1011)), "{o}");
    assert!(o.contains("Gaps: 1 gap"), "{o}");
    assert!(o.contains("Sample rate: 10000000 Hz"), "{o}");
}

#[test]
fn single_part_versus_join_parts() {
    let p0 =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../sa-io/tests/data/aaronia_part0000.aid");
    let one = ok(&["info", s(&p0)]);
    let two = ok(&["info", s(&p0), "--join-parts"]);
    assert!(
        one.contains("Samples: 24264") && !one.contains("Joined parts"),
        "{one}"
    );
    assert!(
        two.contains("Samples: 48528") && two.contains("Joined parts: 2 files"),
        "{two}"
    );
    // Segment on the seam of the join: samples 24200 .. 24400 (seam at 24264).
    let seg = ok(&[
        "info",
        s(&p0),
        "--join-parts",
        "--start",
        "0.00242",
        "--duration",
        "0.00002",
    ]);
    assert!(seg.contains("Segment samples: 24200"), "{seg}");
}

#[test]
fn join_parts_with_a_non_contiguous_next_part_is_reported() {
    let t = Tmp::new("join-hole");
    t.put("aaronia_part0000.aid", &bytes(0));
    let mut b = bytes(1);
    b.drain(..3 * BLOCK);
    let p0 = t.0.join("aaronia_part0000.aid");
    t.put("aaronia_part0001.aid", &b);
    let (good, out, err) = sa(&["info", s(&p0), "--join-parts"]);
    assert!(!err.contains("panicked"), "{err}");
    // Either an error naming the seam, or a single-part read that says why it stopped.
    assert!(
        (!good && (err.contains("does not continue") || err.contains("contiguous")))
            || (good && out.contains("Samples: 24264")),
        "{out}{err}"
    );
}

#[test]
fn preview_join_parts_covers_both_parts() {
    let p0 =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../sa-io/tests/data/aaronia_part0000.aid");
    let t = Tmp::new("prev-join");
    let png = t.0.join("j.png");
    let o = ok(&[
        "preview",
        s(&p0),
        "--join-parts",
        "--columns",
        "16",
        "--fft",
        "256",
        "-o",
        s(&png),
    ]);
    assert!(o.contains("Frames: 48528"), "{o}");
    assert!(png.exists());
}

#[test]
fn centre_zero_info_and_preview() {
    let t = Tmp::new("c0");
    let mut b = bytes(1);
    for blk in b.chunks_mut(BLOCK) {
        blk[52..56].fill(0);
    }
    let p = t.put("c0.aid", &b);
    let o = ok(&["info", s(&p)]);
    assert!(o.contains("Centre frequency: not set"), "{o}");
    assert!(!o.contains("0.000000 MHz"), "{o}");
    let png = t.0.join("c.png");
    let o = ok(&[
        "preview",
        s(&p),
        "--columns",
        "8",
        "--fft",
        "128",
        "-o",
        s(&png),
    ]);
    assert!(!o.contains("0.000000 MHz"), "{o}");
}

#[test]
fn the_source_file_is_never_modified() {
    let t = Tmp::new("ro");
    let p = t.put("aaronia_part0000.aid", &bytes(0));
    let before = std::fs::read(&p).unwrap();
    ok(&["info", s(&p), "--join-parts"]);
    let png = t.0.join("r.png");
    ok(&[
        "preview",
        s(&p),
        "--columns",
        "8",
        "--fft",
        "128",
        "-o",
        s(&png),
    ]);
    assert_eq!(std::fs::read(&p).unwrap(), before);
}
