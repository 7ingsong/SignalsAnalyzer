//! Tester M7 (GEN-1, GEN-2) — malformed generator settings that must be rejected by
//! `GenSpec::validate` / `GenSpec::parse_args` (and so by `sa gen`, the app's dialog and
//! `--generate`) with an error, instead of a panic, a hang, an out-of-memory or NaN samples.
//!
//! These tests FAIL on the M7 step-1 code (reported to the developer); each `sa` run is
//! killed after a timeout so a hang fails the test instead of the suite.

use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use sa_core::Samples;
use sa_gen::{GenError, GenSpec, generate, no_progress};

/// Run `sa gen <args> -o <tmp>`; returns (exit code or None if killed, stderr, seconds).
fn sa_gen_timed(args: &[&str], limit: Duration) -> (Option<i32>, String, f64) {
    let d = std::env::temp_dir().join(format!("sa-m7t-bugs-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let out = d.join("x.wav");
    let t = Instant::now();
    let mut child = Command::new(env!("CARGO_BIN_EXE_sa"))
        .arg("gen")
        .args(args)
        .args(["-o", out.to_str().unwrap()])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    loop {
        if let Some(st) = child.try_wait().unwrap() {
            let mut e = String::new();
            use std::io::Read;
            child.stderr.take().unwrap().read_to_string(&mut e).ok();
            return (st.code(), e, t.elapsed().as_secs_f64());
        }
        if t.elapsed() > limit {
            let _ = child.kill();
            let _ = child.wait();
            return (
                None,
                "killed after the time limit".into(),
                t.elapsed().as_secs_f64(),
            );
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn absurd_values_give_a_clean_error_quickly() {
    let mut bad = Vec::new();
    for args in [
        // Panics: index out of bounds (sa-gen lib.rs fsk_impl, ofdm.rs pseudo_ofdm_impl),
        // capacity overflow (OFDM with a huge Fd).
        &["fsk", "--baud", "1e300"][..],
        &["pseudo-ofdm", "--baud", "1e300"],
        &["ofdm", "--fd", "1e300"],
        // Hangs (> 20 s, not cancellable: the work is before / inside one sample).
        &["bpsk", "--baud", "1e300"],
        &["pseudo-ofdm", "--tones", "100000000", "--dur", "0.01"],
        &["ofdm", "--channels", "100000000", "--dur", "0.1"],
    ] {
        let (code, err, secs) = sa_gen_timed(args, Duration::from_secs(5));
        let first = err.lines().find(|l| !l.trim().is_empty()).unwrap_or("");
        println!("{args:?}: exit {code:?} in {secs:.1} s: {first}");
        if code != Some(1) {
            bad.push(format!(
                "{args:?}: exit {code:?} after {secs:.1} s: {first}"
            ));
        }
    }
    assert!(bad.is_empty(), "not a clean error:\n{}", bad.join("\n"));
}

fn all_finite(x: &Samples) -> bool {
    match x {
        Samples::Real(v) => v.iter().all(|a| a.is_finite()),
        Samples::Complex(v) => v.iter().all(|a| a.is_finite()),
    }
}

#[test]
fn non_finite_parameters_are_rejected_not_written_as_nan() {
    let mut bad = Vec::new();
    for args in [
        &["fsk", "--shift", "nan"][..],
        &["fsk", "--shift", "inf"],
        &["gfsk", "--h", "nan"],
        &["qpsk", "--doppler", "nan"],
        &["ofdm", "--offset", "nan"],
        &["pseudo-ofdm", "--shift", "nan"],
    ] {
        let mut s = GenSpec::parse_args(args).unwrap();
        s.dur = 0.1;
        match generate(&s, &no_progress) {
            Err(GenError::Invalid(_)) => {}
            Err(e) => bad.push(format!("{args:?}: {e:?}")),
            Ok(g) => bad.push(format!(
                "{args:?}: accepted, finite samples: {}",
                all_finite(&g.samples)
            )),
        }
    }
    assert!(bad.is_empty(), "accepted:\n{}", bad.join("\n"));
}

#[test]
fn parse_args_does_not_truncate_or_ignore_values() {
    let mut bad = Vec::new();
    // `--order` / `--levels` are parsed as u64 and cast to u32: 2³² + 4 becomes 4.
    if let Ok(s) = GenSpec::parse_args(&["psk", "--order", "4294967300"]) {
        bad.push(format!("--order 4294967300 accepted as {:?}", s.order));
    }
    if let Ok(s) = GenSpec::parse_args(&["fsk", "--levels", "4294967298"]) {
        bad.push(format!("--levels 4294967298 accepted as {}", s.levels));
    }
    // A switch given a value: `--complex=false` turns I/Q on.
    if let Ok(s) = GenSpec::parse_args(&["qpsk", "--complex=false"]) {
        if s.complex {
            bad.push("--complex=false gave complex = true".into());
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}
