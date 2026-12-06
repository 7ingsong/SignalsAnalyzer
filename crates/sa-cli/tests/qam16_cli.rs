//! CLI parity of the QAM-16 workflow (SA article item101): `sa harmonics --br` lists the
//! carrier candidates with their sidelines and the band centre, `sa harmonics --auto` tries
//! N = 12, `sa demod qam` prints the "try the ISD corrector" hint while not locked, and
//! `--isd auto` tries the degrees 4 / 8 / 12 and locks.

use std::process::Command;

fn run(args: &[&str]) -> (String, String) {
    let o = Command::new(env!("CARGO_BIN_EXE_sa"))
        .args(args)
        .output()
        .expect("failed to run sa");
    assert!(
        o.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    (
        String::from_utf8(o.stdout).unwrap(),
        String::from_utf8(o.stderr).unwrap(),
    )
}

/// QAM-16, Br = Fc = 1336 at 8 kHz, 11 s, the generator's multipath channel, 20 dB.
fn qam16_file(tag: &str) -> (std::path::PathBuf, String) {
    let d = std::env::temp_dir().join(format!("sa-qam16-cli-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    let q = d.join("qam16.wav").to_str().unwrap().to_string();
    run(&[
        "gen",
        "qam16",
        "--pulse",
        "rrc",
        "--freq",
        "1336",
        "--baud",
        "1336",
        "--dur",
        "11",
        "--amp",
        "0.3",
        "--snr",
        "20",
        "--multipath",
        "--format",
        "f32",
        "-o",
        &q,
    ]);
    (d, q)
}

#[test]
fn harmonics_candidates_and_auto_orders() {
    let (d, q) = qam16_file("h");
    let (out, _) = run(&[
        "harmonics",
        &q,
        "--n",
        "4",
        "--f",
        "400:2300",
        "--br",
        "1336",
        "--json",
    ]);
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    let c = v["candidates"].as_array().unwrap();
    let carrier = c
        .iter()
        .find(|c| (c["carrier"].as_f64().unwrap() - 1336.0).abs() < 0.05)
        .unwrap_or_else(|| panic!("no 1336 candidate: {c:?}"));
    assert_eq!(carrier["at_centre"], true);
    assert!(carrier["side_db"].as_array().is_some());
    assert_eq!(v["br_used"].as_f64(), Some(1336.0));
    // Text output: the candidate list with the tags.
    let (txt, _) = run(&[
        "harmonics",
        &q,
        "--n",
        "4",
        "--f",
        "400:2300",
        "--br",
        "1336",
    ]);
    assert!(txt.contains("X^4 lines (strongest first"), "{txt}");
    assert!(txt.contains("band centre"), "{txt}");
    // --auto: the JSON lists every tried order with its candidates; 12 is among the orders.
    let (out, _) = run(&[
        "harmonics",
        &q,
        "--auto",
        "--f",
        "400:2300",
        "--br",
        "1336",
        "--json",
    ]);
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["n_ary"], 4);
    assert_eq!(v["qam_hint"], true);
    assert!(v["orders"][0]["candidates"].is_array());
    let (help, _) = run(&["harmonics", "--help"]);
    assert!(help.contains("2, 3, 4, 6, 8, 12, 16"), "{help}");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn demod_hint_and_isd_auto() {
    let (d, q) = qam16_file("d");
    let base = [
        "demod", "qam", &q, "--fc", "1336", "--br", "1336", "--qam", "16",
    ];
    let (plain, _) = run(&base);
    assert!(plain.contains("carrier NOT locked"), "{plain}");
    assert!(
        plain.contains("Not locked: try the ISD corrector"),
        "{plain}"
    );
    let mut a = base.to_vec();
    a.extend(["--isd", "mode=xn", "--isd", "auto", "--json"]);
    let (out, err) = run(&a);
    assert!(err.contains("ISD auto") && err.contains("X^12"), "{err}");
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["stats"]["carrier_locked"], true, "{out}");
    assert!(v["stats"]["mer_db"].as_f64().unwrap() > 15.0, "{out}");
    // degree=auto is the same; AM-only mode refuses it.
    let mut b = base.to_vec();
    b.extend(["--isd", "degree=auto", "--isd", "steps=3"]);
    let (out, _) = run(&b);
    assert!(out.contains("carrier locked"), "{out}");
    assert!(!out.contains("try the ISD corrector"), "{out}");
    let o = Command::new(env!("CARGO_BIN_EXE_sa"))
        .args(base)
        .args(["--isd", "mode=am", "--isd", "auto"])
        .output()
        .unwrap();
    assert!(!o.status.success());
    let _ = std::fs::remove_dir_all(&d);
}
