//! `sa sonogram --hres` (SA 6.1.2.0 HRes): CLI parity of the sonogram's HRes checkbox — the
//! same STFT engine with HRes on gives a different picture of the same size.

use std::process::Command;

fn ok(args: &[&str]) {
    let o = Command::new(env!("CARGO_BIN_EXE_sa"))
        .args(args)
        .output()
        .expect("failed to run sa");
    assert!(
        o.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&o.stderr)
    );
}

#[test]
fn sonogram_hres_flag() {
    let d = std::env::temp_dir().join(format!("sa-hres-cli-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    let w = d.join("t.wav").to_str().unwrap().to_string();
    ok(&[
        "gen", "tone", "--freq", "1200", "--dur", "3", "--amp", "0.05", "--snr", "10", "--format",
        "f32", "-o", &w,
    ]);
    let a = d.join("plain.png");
    let b = d.join("hres.png");
    ok(&[
        "sonogram",
        &w,
        "--fft",
        "1024",
        "--hop",
        "256",
        "-o",
        a.to_str().unwrap(),
    ]);
    ok(&[
        "sonogram",
        &w,
        "--fft",
        "1024",
        "--hop",
        "256",
        "--hres",
        "-o",
        b.to_str().unwrap(),
    ]);
    let (pa, pb) = (std::fs::read(&a).unwrap(), std::fs::read(&b).unwrap());
    assert_eq!(&pa[16..24], &pb[16..24], "same PNG size");
    assert_ne!(pa, pb, "HRes changes the picture");
    let _ = std::fs::remove_dir_all(&d);
}
