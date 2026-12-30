//! H-4 / H-2 tester suite: `sa harmonics --auto` text and `--json` output agree, and the
//! `[suggested]` tag sits on the suggested line only. Every input is made with `sa gen` from
//! known parameters (no recordings); each check compares against the generator's carrier /
//! Br / tones with explicit tolerances (n-Ary carrier 0.1 Hz, MSK carrier 0.5 Hz and Br 1 %,
//! FSK tones 1 Hz).

use std::path::{Path, PathBuf};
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
    let d = std::env::temp_dir().join(format!("sa-h4bt-cli-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn make_wav(d: &Path, name: &str, args: &[&str]) -> String {
    let p = d.join(name).to_str().unwrap().to_string();
    let mut a = vec!["gen"];
    a.extend(args);
    a.extend(["-o", &p]);
    ok(&a);
    p
}

/// The tags of a table line `… [a, b, c]`.
fn tags(line: &str) -> Vec<&str> {
    line.rfind("  [")
        .and_then(|i| line[i + 3..].strip_suffix(']'))
        .map(|t| t.split(", ").collect())
        .unwrap_or_default()
}

/// `→ Fc <value>` of a table line.
fn fc_of(line: &str) -> Option<f64> {
    line.split("→ Fc")
        .nth(1)?
        .split_whitespace()
        .next()?
        .parse()
        .ok()
}

enum Want {
    NAry(u32, f64),
    Qam(f64),
    Msk(f64, f64),
    Fsk(f64, f64),
    Nothing,
}

/// For each signal: the text verdict line equals the JSON `verdict`; the suggested n-Ary /
/// carrier agree between the two and with the generator; exactly one line carries the
/// `suggested` tag when there is an n-Ary (its Fc the suggested carrier), none otherwise; MSK
/// / FSK / QAM / noise give their verdicts in both outputs.
#[test]
fn text_and_json_agree_and_the_suggested_tag_is_on_the_carrier_line() {
    let d = dir("agree");
    let cases: Vec<(&str, Vec<&str>, Option<&str>, Want)> = vec![
        (
            "qpsk.wav",
            vec![
                "psk", "--order", "4", "--sr", "11025", "--freq", "1717.3", "--baud", "1200",
                "--pulse", "rrc", "--dur", "4", "--snr", "25", "--seed", "3",
            ],
            Some("700:2700"),
            Want::NAry(4, 1717.3),
        ),
        (
            "psk8.wav",
            vec![
                "psk", "--order", "8", "--sr", "8000", "--freq", "1800", "--baud", "1200",
                "--pulse", "rrc", "--dur", "4", "--snr", "20", "--seed", "4",
            ],
            None,
            Want::NAry(8, 1800.0),
        ),
        (
            "bpsk_rect.wav",
            vec![
                "psk", "--order", "2", "--sr", "8000", "--freq", "1517.3", "--baud", "600",
                "--pulse", "rect", "--dur", "4", "--snr", "10", "--seed", "5",
            ],
            Some("1000:2000"),
            Want::NAry(2, 1517.3),
        ),
        (
            "qam16.wav",
            vec![
                "qam16", "--sr", "8000", "--freq", "1800", "--baud", "1200", "--pulse", "rrc",
                "--dur", "4", "--snr", "25", "--seed", "3",
            ],
            Some("840:2760"),
            Want::Qam(1800.0),
        ),
        (
            "msk.wav",
            vec![
                "msk", "--sr", "8000", "--freq", "1711.3", "--baud", "1200", "--dur", "4", "--snr",
                "10", "--seed", "5",
            ],
            None,
            Want::Msk(1711.3, 1200.0),
        ),
        (
            "gmsk.wav",
            vec![
                "gmsk", "--bt", "0.3", "--sr", "48000", "--freq", "6011.7", "--baud", "300",
                "--dur", "4", "--snr", "20", "--seed", "5",
            ],
            None,
            Want::Msk(6011.7, 300.0),
        ),
        (
            "fsk.wav",
            vec![
                "fsk", "--sr", "8000", "--freq", "1811.3", "--baud", "300", "--shift", "600",
                "--dur", "4", "--snr", "10", "--seed", "7",
            ],
            None,
            Want::Fsk(1511.3, 2111.3),
        ),
        (
            "noise.wav",
            vec!["noise", "--sr", "8000", "--dur", "4", "--seed", "17"],
            None,
            Want::Nothing,
        ),
    ];
    let mut bad = Vec::new();
    for (name, spec, band, want) in &cases {
        let w = make_wav(&d, name, spec);
        let mut a = vec!["harmonics", w.as_str(), "--auto"];
        if let Some(b) = band {
            a.extend(["--f", b]);
        }
        let text = ok(&a);
        a.push("--json");
        let v: serde_json::Value = serde_json::from_str(&ok(&a)).unwrap();
        let mut errs: Vec<String> = Vec::new();
        let verdict = v["verdict"].as_str().unwrap_or_default();
        let last = text.lines().last().unwrap_or_default();
        if last != format!("Verdict: {verdict}") {
            errs.push(format!("last line {last:?} != JSON verdict {verdict:?}"));
        }
        let tagged: Vec<&str> = text
            .lines()
            .filter(|l| tags(l).contains(&"suggested"))
            .collect();
        let suggested_line = text.lines().find(|l| l.starts_with("Suggested n-Ary "));
        let n_ary = v["n_ary"].as_u64();
        let carrier = v["carrier"].as_f64();
        match (n_ary, suggested_line) {
            (Some(n), Some(l)) => {
                if !l.starts_with(&format!("Suggested n-Ary {n}")) {
                    errs.push(format!("JSON n_ary {n} vs {l:?}"));
                }
                let c: Option<f64> = l
                    .split("carrier ")
                    .nth(1)
                    .and_then(|x| x.split_whitespace().next())
                    .and_then(|x| x.parse().ok());
                if c.zip(carrier).is_none_or(|(a, b)| (a - b).abs() > 1e-5) {
                    errs.push(format!("text carrier {c:?} vs JSON {carrier:?}"));
                }
                if tagged.len() != 1 {
                    errs.push(format!("{} lines tagged suggested", tagged.len()));
                } else if fc_of(tagged[0])
                    .zip(carrier)
                    .is_none_or(|(a, b)| (a - b).abs() > 0.05)
                {
                    errs.push(format!(
                        "tagged line {:?} vs carrier {carrier:?}",
                        tagged[0]
                    ));
                }
                if !verdict.starts_with(&format!("n-Ary {n}")) {
                    errs.push(format!("verdict {verdict:?}"));
                }
            }
            (None, None) => {
                if !tagged.is_empty() {
                    errs.push(format!("no n-Ary but tagged: {tagged:?}"));
                }
            }
            (n, l) => errs.push(format!("JSON n_ary {n:?} vs text {l:?}")),
        }
        match *want {
            Want::NAry(m, fc) => {
                if n_ary != Some(u64::from(m)) || carrier.is_none_or(|c| (c - fc).abs() > 0.1) {
                    errs.push(format!("want n-Ary {m} at {fc}"));
                }
            }
            Want::Qam(fc) => {
                if n_ary != Some(4) || carrier.is_none_or(|c| (c - fc).abs() > 0.1) {
                    errs.push(format!("want n-Ary 4 at {fc}"));
                }
                if v["qam_hint"] != serde_json::Value::Bool(true)
                    || !verdict.contains("probably QAM")
                {
                    errs.push("want the QAM hint".into());
                }
            }
            Want::Msk(fc, br) => {
                let p = &v["msk_like"];
                let (c, b) = (p["carrier"].as_f64(), p["br"].as_f64());
                if c.is_none_or(|c| (c - fc).abs() > 0.5)
                    || b.is_none_or(|b| (b - br).abs() > 0.01 * br)
                {
                    errs.push(format!("want MSK-like at {fc}, Br {br}: {p}"));
                }
                if v["result_br"]["source"]["kind"] != "line_pair" {
                    errs.push(format!("result_br {}", v["result_br"]));
                }
                if !verdict.starts_with("MSK/GMSK/OQPSK-like") || !text.contains("line pair") {
                    errs.push("want the MSK verdict".into());
                }
            }
            Want::Fsk(f1, f2) => {
                let t = &v["fsk_like"];
                let (a, b) = (t[0].as_f64(), t[1].as_f64());
                if a.is_none_or(|a| (a - f1).abs() > 1.0) || b.is_none_or(|b| (b - f2).abs() > 1.0)
                {
                    errs.push(format!("want FSK-like {f1} / {f2}: {t}"));
                }
                if !verdict.starts_with("FSK-like") || !text.contains("rejected: FSK tones") {
                    errs.push("want the FSK verdict and the rejected midpoint".into());
                }
            }
            Want::Nothing => {
                if !verdict.starts_with("No n-Ary")
                    || !v["msk_like"].is_null()
                    || !v["fsk_like"].is_null()
                {
                    errs.push("want no n-Ary".into());
                }
            }
        }
        eprintln!("{name}: {verdict}");
        if !errs.is_empty() {
            bad.push(format!("{name}: {}\n{text}", errs.join("; ")));
        }
    }
    let _ = std::fs::remove_dir_all(&d);
    assert!(bad.is_empty(), "{}", bad.join("\n\n"));
}

/// `--br`: a Br the signal's clock confirms is the result's Br (`result_br.source.kind` =
/// `given`, the given value); twice the Br or an unrelated value is not (the suggestion stays
/// n-Ary 4 at the carrier); `--n 4 --br X` names an unconfirmed Br "not confirmed as the
/// symbol clock" in the table header, a confirmed one plainly. The WAV is not modified.
#[test]
fn given_br_is_confirmed_or_not() {
    let d = dir("givenbr");
    let w = make_wav(
        &d,
        "qpsk.wav",
        &[
            "psk", "--order", "4", "--sr", "8000", "--freq", "1800", "--baud", "1200", "--pulse",
            "rrc", "--dur", "4", "--snr", "20", "--seed", "9",
        ],
    );
    let before = std::fs::read(&w).unwrap();
    for (br, confirmed) in [("1200", true), ("2400", false), ("937", false)] {
        let v: serde_json::Value =
            serde_json::from_str(&ok(&["harmonics", &w, "--auto", "--br", br, "--json"])).unwrap();
        let what = format!("--br {br}: {}", v["result_br"]);
        assert_eq!(v["n_ary"].as_u64(), Some(4), "{what}");
        assert!(
            v["carrier"]
                .as_f64()
                .is_some_and(|c| (c - 1800.0).abs() < 0.1),
            "{what}"
        );
        let given = v["result_br"]["source"]["kind"] == "given";
        assert_eq!(given, confirmed, "{what}");
        if confirmed {
            assert!(
                v["result_br"]["br"]
                    .as_f64()
                    .is_some_and(|b| (b - 1200.0).abs() < 0.12),
                "{what}"
            );
        }
        let t = ok(&["harmonics", &w, "--n", "4", "--br", br]);
        let unconfirmed = t.contains(&format!(
            "Br {br}.000 given (not confirmed as the symbol clock)"
        ));
        assert_eq!(unconfirmed, !confirmed, "--n 4 --br {br}:\n{t}");
        if confirmed {
            assert!(t.contains("Br 1200.000 given"), "{t}");
        }
    }
    assert_eq!(
        std::fs::read(&w).unwrap(),
        before,
        "the source WAV was modified"
    );
    let _ = std::fs::remove_dir_all(&d);
}
