//! K-4 checks on the user's off-air records, which are not part of the repository: every
//! test is `#[ignore]` and passes vacuously unless its environment variable names a file.
//!
//! * `SA_TEST_S4285`: a STANAG 4285 record (8-PSK at 2400 Bd, 9.375 Hz frames).
//! * `SA_TEST_BAUDOT`: an ITA-2 FSK record at 50 Bd (1.5 stop bits, shift 450 Hz).
//! * `SA_TEST_FAX_FM`: an FM facsimile record.
//! * `SA_TEST_PSK8_X4`: a PSK-8 record whose X⁸ line comes with X⁴ lines that read it as a
//!   QPSK whose carrier line the channel notched (its symbols: r₈ above 0.9, r₄ under 0.05).
//!
//! Run: `SA_TEST_S4285=… cargo test -j 4 -p sa-cli --test k4_real_records -- --ignored`

use std::process::Command;

const CAP: f64 = 0.45;

/// `sa classify --json` of the file named by `var`; `None` (skip) when it is unset.
fn classify(var: &str) -> Option<serde_json::Value> {
    let Ok(path) = std::env::var(var) else {
        eprintln!("{var} not set - skipped");
        return None;
    };
    let out = Command::new(env!("CARGO_BIN_EXE_sa"))
        .args(["classify", "--json", &path])
        .output()
        .expect("failed to run sa");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    Some(serde_json::from_slice(&out.stdout).expect("JSON"))
}

fn conf(j: &serde_json::Value) -> f64 {
    j["confidence"].as_f64().unwrap()
}

/// An 8-PSK whose envelope clock locks on a frame-comb line (1387.5 Bd = 148 × 9.375 Hz):
/// a PSK-8 or a guess, never that Br.
#[test]
#[ignore = "needs SA_TEST_S4285"]
fn stanag_4285_is_no_confident_bpsk_at_a_frame_line() {
    let Some(j) = classify("SA_TEST_S4285") else {
        return;
    };
    assert!(conf(&j) <= CAP || j["label"] == "PSK-8", "{}", j["ranked"]);
    if let Some(br) = j["params"]["br"].as_f64() {
        assert!((br - 1387.5).abs() > 5.0, "Br {br}");
    }
}

/// K-4 (0.15): the X² line of its 80-symbol BPSK sync is no BPSK — the order measured on the
/// equalized symbols makes it a PSK-8 (n-Ary 8, the STANAG 4285 probe found), with the carrier
/// and Br 2400.
#[test]
#[ignore = "needs SA_TEST_S4285"]
fn stanag_4285_is_psk8_with_its_br_and_carrier() {
    let Some(j) = classify("SA_TEST_S4285") else {
        return;
    };
    assert_eq!(j["label"], "PSK-8", "{}", j["ranked"]);
    assert_eq!(j["params"]["n_ary"], 8, "{}", j["params"]);
    let ev = j["ranked"][0]["evidence"].to_string();
    assert!(ev.contains("the data are PSK-8"), "{ev}");
    assert!(ev.contains("STANAG 4285 probe found"), "{ev}");
    assert!(
        j["ranked"]
            .as_array()
            .unwrap()
            .iter()
            .all(|r| r["label"] != "BPSK")
    );
    let fc = j["params"]["carrier"].as_f64().expect("a carrier");
    assert!((fc - 1817.5).abs() < 5.0, "carrier {fc}");
    if let Some(br) = j["params"]["br"].as_f64() {
        assert!((br - 2400.0).abs() < 2.4, "Br {br}");
    }
}

/// An ITA-2 at 50 Bd on which ADP locks at 300 Bd: no confident FSK at that Br, and the
/// evidence names the keying rate.
#[test]
#[ignore = "needs SA_TEST_BAUDOT"]
fn ita2_at_a_harmonic_br_is_a_guess_naming_the_rate() {
    let Some(j) = classify("SA_TEST_BAUDOT") else {
        return;
    };
    if let Some(br) = j["params"]["br"].as_f64()
        && (br - 50.0).abs() > 1.0
    {
        assert!(conf(&j) <= CAP, "Br {br}: {}", j["ranked"]);
    }
    let fsk = j["ranked"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["class"] == "fsk2")
        .expect("an FSK-2 reading");
    assert!(
        fsk["evidence"]
            .as_array()
            .unwrap()
            .iter()
            .any(|e| e.as_str().unwrap().contains("keying at about 50.0 Bd")),
        "{fsk}"
    );
    // The harmonic is no measured Br: an FSK-2 / MFSK / MSK top reports neither Br nor h.
    if ["fsk2", "mfsk", "msk"].contains(&j["ranked"][0]["class"].as_str().unwrap_or("")) {
        assert!(j["params"]["br"].is_null(), "{}", j["params"]);
        assert!(j["params"]["h"].is_null(), "{}", j["params"]);
    }
}

/// An FM facsimile: never a confident PSK / QAM.
#[test]
#[ignore = "needs SA_TEST_FAX_FM"]
fn fax_fm_is_no_confident_psk() {
    let Some(j) = classify("SA_TEST_FAX_FM") else {
        return;
    };
    for r in j["ranked"].as_array().unwrap() {
        if r["class"] == "psk" || r["class"] == "qam" {
            assert!(r["confidence"].as_f64().unwrap() <= CAP, "{r}");
        }
    }
}

/// K-4 (0.15): an FM facsimile at 120 lines per minute is a confirmed analog FM (its frequency
/// track repeats every 0.5 s), not an FSK-2.
#[test]
#[ignore = "needs SA_TEST_FAX_FM"]
fn fax_fm_is_a_confirmed_analog_fm() {
    let Some(j) = classify("SA_TEST_FAX_FM") else {
        return;
    };
    assert_eq!(j["label"], "Analog FM (fax-like)", "{}", j["ranked"]);
    assert!(conf(&j) > CAP, "{}", j["ranked"]);
    assert!(
        j["ranked"][0]["evidence"]
            .as_array()
            .unwrap()
            .iter()
            .any(|e| e.as_str().unwrap().contains("120 lines per minute")),
        "{}",
        j["ranked"][0]
    );
}

/// K-1 / K-4: a PSK-8 whose X⁴ lines read it as a notched QPSK, but whose symbols at the
/// line's Br and carrier have the clear 8-fold symmetry without the 4-fold one: PSK-8 (a
/// guess, the two disagree), never a QPSK anywhere in the list.
#[test]
#[ignore = "needs SA_TEST_PSK8_X4"]
fn psk8_with_x4_lines_is_no_qpsk() {
    let Some(j) = classify("SA_TEST_PSK8_X4") else {
        return;
    };
    assert_eq!(j["label"], "PSK-8", "{}", j["ranked"]);
    assert!(
        j["ranked"]
            .as_array()
            .unwrap()
            .iter()
            .all(|r| r["label"] != "QPSK"),
        "{}",
        j["ranked"]
    );
    let ev = j["ranked"][0]["evidence"].to_string();
    assert!(ev.contains("the 8-fold symmetry without the"), "{ev}");
}
