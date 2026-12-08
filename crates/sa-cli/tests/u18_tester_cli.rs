//! U-18 tester suite, CLI: without `--start` / `--duration` the CLI reads a file over
//! [`sa_io::LARGE_FILE_BYTES`] whole (no segment, no note about one): `sa info` on a sparse
//! raw cf32 file of 300 MB + 8 bytes reports all its frames and the statistics of the whole
//! file (the only non-zero frame is the last one). Unix only (sparse file).

#![cfg(unix)]

use std::io::{Seek, SeekFrom, Write};
use std::process::{Command, Output};

fn sa(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_sa"))
        .args(args)
        .stdin(std::process::Stdio::null())
        .output()
        .expect("failed to run sa")
}

#[test]
fn info_reads_a_large_raw_file_whole() {
    let d = std::env::temp_dir().join(format!("sa-u18-tcli-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    let p = d.join("big.cf32");
    let frames: u64 = 37_500_001;
    {
        let mut f = std::fs::File::create(&p).unwrap();
        f.set_len(frames * 8).unwrap();
        f.seek(SeekFrom::Start((frames - 1) * 8)).unwrap();
        f.write_all(&0.5f32.to_le_bytes()).unwrap();
        f.write_all(&(-0.25f32).to_le_bytes()).unwrap();
    }
    assert!(frames * 8 > sa_io::LARGE_FILE_BYTES);
    let o = sa(&[
        "info",
        p.to_str().unwrap(),
        "--type",
        "cf32",
        "--raw-sr",
        "8000",
    ]);
    let err = String::from_utf8_lossy(&o.stderr).into_owned();
    assert!(o.status.success(), "stderr: {err}");
    let t = String::from_utf8_lossy(&o.stdout).into_owned();
    assert!(t.contains(&format!("Samples: {frames}")), "{t}");
    assert!(t.contains("Duration: 4687.500125 s"), "{t}");
    assert!(!t.contains("Segment"), "no segment: {t}");
    assert!(!err.contains("note:"), "no segment note: {err}");
    // Peak of the whole file = the last frame (I 0.5, Q 0.25), RMS over all frames.
    assert!(t.contains("peak 0.500000"), "{t}");
    assert!(t.contains("peak 0.250000"), "{t}");
    let rms_i = (0.25f64 / frames as f64).sqrt();
    assert!(t.contains(&format!("RMS {rms_i:.6}")), "{t}");
    let _ = std::fs::remove_dir_all(&d);
}
