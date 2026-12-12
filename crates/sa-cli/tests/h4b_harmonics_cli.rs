//! H-4 / H-2, second round: `sa harmonics` output. `--n N --br X` lists the sidelines at the
//! given Br and says so in the table header; `--auto` prints the MSK/GMSK/OQPSK-like and FSK-like
//! results, tags only the suggested line as such (rejected lines with their rule) and ends
//! with a one-line verdict. Every input is made with `sa gen` (no recordings).

use std::path::PathBuf;
use std::process::Command;

fn ok(args: &[&str]) -> String {
    let o = Command::new(env!("CARGO_BIN_EXE_sa"))
        .args(args)
        .stdin(std::process::Stdio::null())
        .output()
        .expect("failed to run sa");
    assert!(
        o.status.success(),
        "{args:?}: exit {:?}: {}",
        o.status.code(),
        String::from_utf8_lossy(&o.stderr)
    );
    String::from_utf8(o.stdout).unwrap()
}

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-h4b-cli-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn make_wav(d: &std::path::Path, name: &str, args: &[&str]) -> String {
    let p = d.join(name).to_str().unwrap().to_string();
    let mut a = vec!["gen"];
    a.extend(args);
    a.extend(["-o", &p]);
    ok(&a);
    p
}

/// `--n 8 --br 2400` on an 8-PSK: the header names the given Br (not a measured spacing),
/// the line is listed with its band centre; a Br the signal has no clock feature at is still
/// the one the sidelines are listed at, and the header says the signal does not confirm it.
#[test]
fn given_br_is_shown_in_the_table_header() {
    let d = dir("given");
    let w = make_wav(
        &d,
        "psk8.wav",
        &[
            "psk8", "--sr", "11025", "--freq", "1801.2", "--baud", "2400", "--pulse", "rrc",
            "--dur", "4", "--snr", "25",
        ],
    );
    let t = ok(&[
        "harmonics",
        &w,
        "--n",
        "8",
        "--br",
        "2400",
        "--f",
        "250:3500",
    ]);
    assert!(t.contains("Br 2400.000 given"), "{t}");
    assert!(!t.contains("Br 2400.000 given (no clock"), "{t}");
    assert!(t.contains("band centre"), "{t}");
    let t = ok(&[
        "harmonics",
        &w,
        "--n",
        "8",
        "--br",
        "1000",
        "--f",
        "250:3500",
    ]);
    assert!(
        t.contains("Br 1000.000 given (not confirmed as the symbol clock)"),
        "{t}"
    );
    assert!(
        t.contains(
            "not confirmed as the symbol clock (a clock feature at Br/2 too, or none at Br)"
        ),
        "{t}"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// `--auto` on MSK: the MSK/GMSK/OQPSK-like verdict with the centre carrier, the pair printed as a
/// pair (not "X^2: line … → Fc" of one tone), Br from the pair, a final verdict line, no
/// "Suggested n-Ary". On FSK with h = 1: FSK-like with the two tones.
#[test]
fn msk_and_fsk_verdicts() {
    let d = dir("mskfsk");
    let msk = make_wav(
        &d,
        "msk.wav",
        &[
            "msk", "--sr", "11025", "--freq", "1812.06", "--baud", "1200", "--dur", "4", "--snr",
            "15",
        ],
    );
    let t = ok(&["harmonics", &msk, "--auto", "--f", "1000:2600"]);
    assert!(!t.contains("Suggested n-Ary"), "{t}");
    assert!(t.contains("line pair"), "{t}");
    assert!(t.contains("MSK/GMSK/OQPSK-like"), "{t}");
    assert!(t.contains("(spacing of the line pair)"), "{t}");
    let last = t.lines().last().unwrap_or_default();
    assert!(last.starts_with("Verdict: MSK/GMSK/OQPSK-like"), "{t}");
    assert!(last.contains("(bit rate; OQPSK symbol rate Br/2)"), "{t}");
    let fsk = make_wav(
        &d,
        "fsk.wav",
        &[
            "fsk", "--sr", "11025", "--freq", "2501", "--baud", "800", "--shift", "800", "--dur",
            "4", "--snr", "25",
        ],
    );
    let t = ok(&["harmonics", &fsk, "--auto", "--f", "1300:3700"]);
    assert!(!t.contains("Suggested n-Ary"), "{t}");
    assert!(t.contains("rejected: FSK tones"), "{t}");
    let last = t.lines().last().unwrap_or_default();
    assert!(last.starts_with("Verdict: FSK-like"), "{t}");
    let v: serde_json::Value = serde_json::from_str(&ok(&[
        "harmonics",
        &fsk,
        "--auto",
        "--f",
        "1300:3700",
        "--json",
    ]))
    .unwrap();
    assert!(v["fsk_like"].is_array(), "{v}");
    assert!(v["n_ary"].is_null(), "{v}");
    let _ = std::fs::remove_dir_all(&d);
}

/// `--auto` on QPSK: only the suggestion is tagged "suggested"; another order's own line is
/// printed as "not taken" or "no clear line", never "chosen"; the verdict line repeats the
/// suggestion.
#[test]
fn only_the_suggestion_is_tagged() {
    let d = dir("tags");
    let w = make_wav(
        &d,
        "qpsk.wav",
        &[
            "psk", "--order", "4", "--sr", "11025", "--freq", "1717.3", "--baud", "1200",
            "--pulse", "rrc", "--dur", "4", "--snr", "25",
        ],
    );
    let t = ok(&["harmonics", &w, "--auto", "--f", "700:2700"]);
    assert!(t.contains("Suggested n-Ary 4"), "{t}");
    assert!(!t.contains("chosen"), "{t}");
    assert_eq!(t.matches("suggested").count(), 1, "{t}");
    let last = t.lines().last().unwrap_or_default();
    assert!(last.starts_with("Verdict: n-Ary 4, carrier 1717.3"), "{t}");
    let _ = std::fs::remove_dir_all(&d);
}

/// The line tagged `suggested` is the suggestion's line (its Fc is the suggested carrier),
/// also when hum lines under the band are removed before powering.
#[test]
fn the_suggested_tag_is_on_the_suggested_line() {
    let d = dir("sugg");
    let hum: Vec<String> = (0..7).map(|k| format!("{}:0.06", 484 + 100 * k)).collect();
    let mut psk8 = vec![
        "psk", "--order", "8", "--sr", "8000", "--freq", "1800", "--baud", "1200", "--pulse",
        "rrc", "--dur", "4", "--amp", "0.3", "--snr", "20",
    ];
    for h in &hum {
        psk8.extend(["--add-tone", h.as_str()]);
    }
    let qpsk = [
        "psk", "--order", "4", "--sr", "11025", "--freq", "1717.3", "--baud", "1200", "--pulse",
        "rrc", "--dur", "4", "--snr", "25",
    ];
    for (name, args) in [("hum8.wav", &psk8[..]), ("qpsk.wav", &qpsk[..])] {
        let w = make_wav(&d, name, args);
        let t = ok(&["harmonics", &w, "--auto"]);
        let carrier: f64 = t
            .lines()
            .find_map(|l| l.strip_prefix("Suggested n-Ary "))
            .and_then(|l| l.split("carrier ").nth(1))
            .and_then(|l| l.split_whitespace().next())
            .and_then(|v| v.parse().ok())
            .unwrap_or_else(|| panic!("no suggestion: {t}"));
        let tagged: Vec<f64> = t
            .lines()
            .filter(|l| l.contains("suggested"))
            .filter_map(|l| l.split("→ Fc").nth(1))
            .filter_map(|l| l.split_whitespace().next())
            .filter_map(|v| v.parse().ok())
            .collect();
        assert_eq!(tagged.len(), 1, "{name}: {t}");
        assert!((tagged[0] - carrier).abs() < 0.05, "{name}: {t}");
    }
    let _ = std::fs::remove_dir_all(&d);
}
