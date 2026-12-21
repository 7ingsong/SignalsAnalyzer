//! Tester D-33: `sa bits decode` — every option on generated streams (US figures, unshift on
//! space, MSB first, mark / space parity, 2 stop bits, differential with Auto), the three
//! input formats, the JSON fields (text indices in characters), `--positions` with error
//! marks, `--auto` failing on streams without characters, bad arguments, and the bit file
//! left unchanged.

use std::path::PathBuf;
use std::process::{Command, Output};

use sa_analysis::fsk::async_decode::{
    AsyncCode, AsyncParams, Figures, Parity, StopBits, encode, ita2_encode,
};

fn sa(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_sa"))
        .args(args)
        .stdin(std::process::Stdio::null())
        .output()
        .expect("failed to run sa")
}

fn ok(args: &[&str]) -> String {
    let o = sa(args);
    assert!(
        o.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    String::from_utf8(o.stdout).unwrap()
}

fn json(args: &[&str]) -> serde_json::Value {
    let mut a = args.to_vec();
    a.push("--json");
    serde_json::from_str(&ok(&a)).unwrap()
}

fn dir() -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa_d33t_{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn write_raw(name: &str, data: &[u8]) -> String {
    let p = dir().join(name);
    std::fs::write(&p, data).unwrap();
    p.to_str().unwrap().to_string()
}

fn write_bits(name: &str, bits: &[u8]) -> String {
    let s: String = bits
        .iter()
        .map(|&b| if b == 1 { '1' } else { '0' })
        .collect();
    write_raw(name, s.as_bytes())
}

/// Bits packed MSB first, padded with mark.
fn pack(bits: &[u8]) -> Vec<u8> {
    bits.chunks(8)
        .map(|c| (0..8).fold(0u8, |v, k| (v << 1) | c.get(k).copied().unwrap_or(1)))
        .collect()
}

fn decode_args<'a>(path: &'a str, extra: &[&'a str]) -> Vec<&'a str> {
    let mut a = vec!["bits", "decode", path];
    a.extend_from_slice(extra);
    a
}

/// ITA-2 options: US figures, unshift on space, MSB first, 1 / 2 stop bits, inverted.
#[test]
fn d33t_cli_ita2_options() {
    // FIGS D(US $) F(!) space G(&) — LTRS A.
    let codes = [27u32, 9, 13, 4, 26, 31, 3];
    let p = ita2_us(StopBits::Two);
    let f = write_bits("us.txt", &encode(&codes, &p, &[]));
    let j = json(&decode_args(&f, &["--figures", "us", "--stop", "2"]));
    assert_eq!(j["text"], "$! &A");
    assert_eq!(j["setup"], "ITA-2 5N2");
    assert_eq!(j["params"]["figures"], "UsTty");
    let j = json(&decode_args(
        &f,
        &["--figures", "US-TTY", "--stop", "2", "--unshift-on-space"],
    ));
    assert_eq!(j["text"], "$! GA");
    assert_eq!(j["params"]["unshift_on_space"], true);
    // International figures: D = WRU, F and G national.
    let j = json(&decode_args(&f, &["--stop", "2"]));
    assert_eq!(j["text"], "<WRU>· ·A");
    // MSB first, inverted, 1 stop bit.
    let p = AsyncParams {
        msb_first: true,
        invert: true,
        ..ita2_us(StopBits::One)
    };
    let text = "CQ CQ 599 DE TEST\n";
    let f = write_bits("msb.txt", &encode(&ita2_encode(text), &p, &[0, 2]));
    let out = ok(&decode_args(
        &f,
        &["--msb-first", "--invert", "--stop", "1"],
    ));
    assert!(out.contains("ITA-2 5N1 inverted MSB first: "), "{out}");
    assert!(out.contains(text) && out.contains(" 0 errors"), "{out}");
    // Auto keeps --msb-first.
    let j = json(&decode_args(&f, &["--auto", "--msb-first"]));
    assert_eq!(j["setup"], "ITA-2 5N1 inverted MSB first");
    assert_eq!(j["text"], text);
    assert_eq!(j["auto"]["candidates"][0]["setup"], j["setup"]);
}

fn ita2_us(stop: StopBits) -> AsyncParams {
    AsyncParams {
        stop,
        figures: Figures::UsTty,
        ..AsyncParams::default()
    }
}

/// ASCII: 7 bits mark / space parity, 8 bits even with 2 stop bits; `--code` aliases.
#[test]
fn d33t_cli_ascii_parities() {
    let text = "Hello, CLI 0123456789!\r\n";
    let vals: Vec<u32> = text.bytes().map(u32::from).collect();
    for (code, parity, stop, args) in [
        (
            AsyncCode::Ascii7,
            Parity::Mark,
            StopBits::One,
            &["--code", "ascii7", "--parity", "mark", "--stop", "1"][..],
        ),
        (
            AsyncCode::Ascii7,
            Parity::Space,
            StopBits::One,
            &["--code", "7", "--parity", "s", "--stop", "1"],
        ),
        (
            AsyncCode::Ascii8,
            Parity::Even,
            StopBits::Two,
            &["--code", "ASCII-8", "--parity", "E", "--stop", "2"],
        ),
        (
            AsyncCode::Ascii8,
            Parity::None,
            StopBits::OneHalf,
            &["--code", "ascii", "--stop", "1,5"],
        ),
    ] {
        let p = AsyncParams {
            code,
            parity,
            stop,
            ..AsyncParams::default()
        };
        let f = write_bits(
            &format!("a{}.txt", p.label().replace(' ', "_")),
            &encode(&vals, &p, &[1, 0]),
        );
        let j = json(&decode_args(&f, args));
        assert_eq!(j["setup"], p.label(), "{args:?}");
        assert_eq!(j["text"], "Hello, CLI 0123456789!\n", "{args:?}");
        assert_eq!(j["errors"], 0, "{args:?}");
        assert_eq!(j["characters"], vals.len(), "{args:?}");
    }
}

/// The same stream as 0/1 text, HEX and bytes decodes to the same text (`--format` and the
/// guess).
#[test]
fn d33t_cli_input_formats() {
    let p = AsyncParams::default();
    let text = "RYRY 12345 THE QUICK BROWN FOX\n";
    let bits = encode(&ita2_encode(text), &p, &[]);
    let packed = pack(&bits);
    let hex: String = packed
        .iter()
        .map(|b| format!("{b:02X}"))
        .collect::<Vec<_>>()
        .join("x");
    let ft = write_bits("f.txt", &bits);
    let fh = write_raw("f.hex", hex.as_bytes());
    let fb = write_raw("f.bin", &packed);
    for (f, fmt, guessed) in [
        (&ft, "text", "Text"),
        (&fh, "hex", "Hex"),
        (&fb, "bytes", "Bytes"),
    ] {
        let j = json(&decode_args(f, &[]));
        assert_eq!(j["format"], guessed, "{f}");
        assert_eq!(j["text"], text, "{f}");
        let j = json(&decode_args(f, &["--format", fmt]));
        assert_eq!(j["text"], text, "{f}");
    }
    // Bad --format.
    let o = sa(&decode_args(&ft, &["--format", "wav"]));
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("bad --format"));
}

/// JSON: every documented field; text indices count characters (`<BEL>`, `·`, `�`,
/// Latin-1), so `chars[i].text_start / text_len` index the text as characters.
#[test]
fn d33t_cli_json_fields_and_char_indices() {
    let p = AsyncParams {
        code: AsyncCode::Ascii8,
        parity: Parity::Even,
        stop: StopBits::One,
        ..AsyncParams::default()
    };
    let vals = [0x41u32, 0x07, 0xE9, 0x01, 0x42, 0x43, 0x44];
    let mut bits = encode(&vals, &p, &[]);
    // Parity error in the 'C' (frame 5: 4 idle + 5 × 11 bits, parity at +9).
    bits[4 + 5 * 11 + 9] ^= 1;
    let f = write_bits("json.txt", &bits);
    let j = json(&decode_args(
        &f,
        &["--code", "ascii8", "--parity", "even", "--stop", "1"],
    ));
    for k in [
        "bits",
        "format",
        "setup",
        "params",
        "characters",
        "errors",
        "framing_errors",
        "parity_errors",
        "error_rate",
        "mean_stop",
        "text",
        "chars",
        "auto",
    ] {
        assert!(j.get(k).is_some(), "missing {k}: {j}");
    }
    assert!(j["auto"].is_null());
    assert_eq!(j["bits"], bits.len());
    assert_eq!(j["text"], "A<BEL>é·B\u{FFFD}D");
    assert_eq!(
        (j["parity_errors"].as_u64(), j["framing_errors"].as_u64()),
        (Some(1), Some(0))
    );
    assert!((j["error_rate"].as_f64().unwrap() - 100.0 / 7.0).abs() < 1e-9);
    assert!((j["mean_stop"].as_f64().unwrap() - 1.0).abs() < 1e-9);
    let text: Vec<char> = j["text"].as_str().unwrap().chars().collect();
    let chars = j["chars"].as_array().unwrap();
    assert_eq!(chars.len(), 7);
    let pieces: Vec<String> = chars
        .iter()
        .map(|c| {
            let a = c["text_start"].as_u64().unwrap() as usize;
            let n = c["text_len"].as_u64().unwrap() as usize;
            text[a..a + n].iter().collect()
        })
        .collect();
    assert_eq!(pieces, ["A", "<BEL>", "é", "·", "B", "\u{FFFD}", "D"]);
    assert_eq!(chars[5]["error"], "Parity");
    assert!(chars[4]["error"].is_null());
    assert_eq!(chars[2]["value"], 0xE9);
    for (i, c) in chars.iter().enumerate() {
        assert_eq!(c["start"], 4 + 11 * i);
        assert_eq!(c["bits"], 11);
    }
    // --auto adds the ranking (at most 10 candidates) with the documented fields.
    let j = json(&decode_args(&f, &["--auto"]));
    let cands = j["auto"]["candidates"].as_array().unwrap();
    assert!(!cands.is_empty() && cands.len() <= 10);
    for c in cands {
        for k in [
            "setup",
            "params",
            "frames",
            "framing_errors",
            "framing_rate",
            "errors",
            "error_rate",
        ] {
            assert!(c.get(k).is_some(), "candidate without {k}");
        }
    }
    assert_eq!(j["auto"]["bits_used"], bits.len());
}

/// `--positions`: one line per character with its start bit, data bits (code width) and
/// escaped text, error frames marked; the text mode prints the summary first.
#[test]
fn d33t_cli_positions() {
    let p = AsyncParams {
        stop: StopBits::One,
        ..AsyncParams::default()
    };
    // LTRS A CR LF B; the B's stop bit flipped.
    let mut bits = encode(&[31, 3, 8, 2, 25], &p, &[]);
    bits[4 + 4 * 7 + 6] ^= 1;
    let f = write_bits("pos.txt", &bits);
    let out = ok(&decode_args(&f, &["--stop", "1", "--positions"]));
    let lines: Vec<&str> = out.lines().collect();
    assert!(
        lines[0].contains(&format!("{} bits (Text)", bits.len())),
        "{out}"
    );
    assert!(
        lines[1].starts_with("ITA-2 5N1: 5 characters, 1 errors"),
        "{out}"
    );
    assert_eq!(lines[2], "---");
    let rows: Vec<Vec<&str>> = lines[3..]
        .iter()
        .map(|l| l.split_whitespace().collect())
        .collect();
    assert_eq!(rows.len(), 5, "{out}");
    assert_eq!(rows[0], ["4", "11111"]);
    assert_eq!(rows[1], ["11", "00011", "A"]);
    assert_eq!(rows[2], ["18", "01000", "\\n"]);
    assert_eq!(rows[3], ["25", "00010"], "collapsed LF: no text");
    assert_eq!(rows[4][0], "32");
    assert!(lines[7].ends_with("  framing error"), "{out}");
    // Without --positions the text follows the separator.
    let out = ok(&decode_args(&f, &["--stop", "1"]));
    assert!(out.ends_with("---\nA\n\u{FFFD}\n"), "{out:?}");
}

/// `--auto` fails (non-zero exit, a message) when nothing frames; without `--auto` the
/// same streams decode to nothing and succeed.
#[test]
fn d33t_cli_auto_nothing_frames() {
    for (name, data) in [
        ("empty.txt", Vec::new()),
        ("zeros.txt", vec![b'0'; 500]),
        ("ones.txt", vec![b'1'; 500]),
        ("short.txt", b"110100".to_vec()),
    ] {
        let f = write_raw(name, &data);
        let o = sa(&decode_args(&f, &["--auto"]));
        assert!(!o.status.success(), "{name}");
        let err = String::from_utf8_lossy(&o.stderr);
        assert!(
            err.contains("no asynchronous character found"),
            "{name}: {err}"
        );
        assert!(!err.contains("panicked"), "{name}: {err}");
        let o = sa(&decode_args(&f, &["--auto", "--json"]));
        assert!(!o.status.success(), "{name} json");
        let j = json(&decode_args(&f, &[]));
        assert_eq!(j["characters"], 0, "{name}");
        assert_eq!(j["text"], "", "{name}");
        assert!(j["mean_stop"].is_null());
    }
}

/// Bad arguments: a missing file, unknown option, values out of the documented sets, a
/// missing FILE. No panic, non-zero exit, a message naming the problem.
#[test]
fn d33t_cli_bad_arguments() {
    let f = write_bits("ok.txt", &[1, 1, 0, 1, 1]);
    let missing = dir().join("does_not_exist.txt");
    let missing = missing.to_str().unwrap();
    for (args, msg) in [
        (vec!["bits", "decode", missing], "reading"),
        (vec!["bits", "decode"], "FILE"),
        (decode_args(&f, &["--stop", "1.25"]), "bad --stop"),
        (decode_args(&f, &["--stop", ""]), "bad --stop"),
        (decode_args(&f, &["--code", ""]), "bad --code"),
        (decode_args(&f, &["--code", "ascii9"]), "bad --code"),
        (decode_args(&f, &["--parity", "evenodd"]), "bad --parity"),
        (decode_args(&f, &["--figures", "cyrillic"]), "bad --figures"),
        (decode_args(&f, &["--baud", "50"]), "--baud"),
    ] {
        let o = sa(&args);
        let err = String::from_utf8_lossy(&o.stderr);
        assert!(!o.status.success(), "{args:?}");
        assert!(err.contains(msg), "{args:?}: {err}");
        assert!(!err.contains("panicked"), "{args:?}: {err}");
    }
}

/// `--differential` with `--auto`, and the bit file is never written.
#[test]
fn d33t_cli_differential_auto_and_source_unchanged() {
    let p = AsyncParams {
        code: AsyncCode::Ascii7,
        parity: Parity::Odd,
        stop: StopBits::One,
        ..AsyncParams::default()
    };
    let text = "Differential 7O1 stream.\r\n".repeat(10);
    let bits = encode(&text.bytes().map(u32::from).collect::<Vec<_>>(), &p, &[]);
    let mut prev = 0u8;
    let diff: Vec<u8> = bits
        .iter()
        .map(|&b| {
            prev ^= b;
            prev
        })
        .collect();
    let f = write_bits("diff.txt", &diff);
    let before = std::fs::read(&f).unwrap();
    let mtime = std::fs::metadata(&f).unwrap().modified().unwrap();
    let j = json(&decode_args(&f, &["--differential", "--auto"]));
    assert_eq!(j["setup"], "ASCII 7O1");
    assert_eq!(j["text"], text.replace("\r\n", "\n"));
    // Without --differential the stream is not the text.
    let j = json(&decode_args(
        &f,
        &["--code", "ascii7", "--parity", "odd", "--stop", "1"],
    ));
    assert_ne!(j["text"], text.replace("\r\n", "\n"));
    let _ = ok(&decode_args(&f, &["--differential", "--positions"]));
    assert_eq!(std::fs::read(&f).unwrap(), before);
    assert_eq!(std::fs::metadata(&f).unwrap().modified().unwrap(), mtime);
}
