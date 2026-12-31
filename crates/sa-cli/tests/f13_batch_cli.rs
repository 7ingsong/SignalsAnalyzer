//! `sa batch`: one read-only operation over many recordings, one row per file. Directory scan,
//! ordering, extension filter, SigMF twin dedup, the info columns of WAV / auxi / SigMF /
//! `.aid` fixtures, error rows and exit status, CSV quoting, JSON shape, `--op classify`,
//! `--jobs`, `-o`.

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

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../sa-io/tests/data")
        .join(name)
}

fn tmp(tag: &str) -> PathBuf {
    let base = std::env::var_os("SA_TEST_TMP")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let d = base.join(format!("sa-f13-cli-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn tone(p: &Path, freq: &str) {
    ok(&[
        "gen",
        "tone",
        "--freq",
        freq,
        "--sr",
        "8000",
        "--dur",
        "0.5",
        "-o",
        s(p),
    ]);
}

/// `<dir>/<name>.sigmf-meta` + `.sigmf-data`: 100 cf32_le samples at 48 kHz, centre 7.1 MHz.
fn sigmf_pair(dir: &Path, name: &str) -> PathBuf {
    let meta = serde_json::json!({
        "global": {"core:datatype": "cf32_le", "core:sample_rate": 48000.0, "core:version": "1.0.0"},
        "captures": [{"core:sample_start": 0, "core:frequency": 7.1e6,
                      "core:datetime": "2026-01-02T03:04:05Z"}],
        "annotations": []
    });
    let m = dir.join(format!("{name}.sigmf-meta"));
    std::fs::write(&m, meta.to_string()).unwrap();
    std::fs::write(dir.join(format!("{name}.sigmf-data")), vec![0u8; 100 * 8]).unwrap();
    m
}

/// One CSV record per line (RFC 4180 quoting; no embedded newlines in these tests).
fn csv_split(line: &str) -> Vec<String> {
    let (mut out, mut cur, mut quoted) = (Vec::new(), String::new(), false);
    let mut it = line.chars().peekable();
    while let Some(c) = it.next() {
        match (c, quoted) {
            ('"', true) if it.peek() == Some(&'"') => {
                cur.push('"');
                it.next();
            }
            ('"', _) => quoted = !quoted,
            (',', false) => out.push(std::mem::take(&mut cur)),
            _ => cur.push(c),
        }
    }
    out.push(cur);
    out
}

/// Header and rows of CSV output.
fn csv_rows(t: &str) -> (Vec<String>, Vec<Vec<String>>) {
    let mut l = t.lines();
    let h = csv_split(l.next().unwrap());
    (h, l.map(csv_split).collect())
}

fn col(h: &[String], name: &str) -> usize {
    h.iter().position(|c| c == name).unwrap()
}

fn names(rows: &[Vec<String>]) -> Vec<String> {
    rows.iter()
        .map(|r| {
            Path::new(&r[0])
                .file_name()
                .unwrap()
                .to_string_lossy()
                .into_owned()
        })
        .collect()
}

#[test]
fn directory_scan_order_filter_and_twin_dedup() {
    let d = tmp("scan");
    std::fs::create_dir_all(d.join("sub")).unwrap();
    tone(&d.join("b.wav"), "700");
    tone(&d.join("a.wav"), "800");
    tone(&d.join("sub").join("c.wav"), "900");
    sigmf_pair(&d, "m");
    std::fs::write(d.join("notes.txt"), "x").unwrap();
    std::fs::write(d.join("._junk.wav"), "x").unwrap();

    let (h, r) = csv_rows(&ok(&["batch", s(&d), "--format", "csv"]));
    assert_eq!(h[0], "file");
    assert_eq!(names(&r), ["a.wav", "b.wav", "m.sigmf-meta"]);

    let (_, r) = csv_rows(&ok(&["batch", s(&d), "-r", "--format", "csv"]));
    assert_eq!(names(&r), ["a.wav", "b.wav", "m.sigmf-meta", "c.wav"]);

    let (_, r) = csv_rows(&ok(&["batch", s(&d), "--ext", "wav", "--format", "csv"]));
    assert_eq!(names(&r), ["a.wav", "b.wav"]);

    // The data twin, named or found, is the same recording as its meta file.
    let (_, r) = csv_rows(&ok(&[
        "batch",
        s(&d),
        "--ext",
        "sigmf-data,sigmf-meta",
        "--format",
        "csv",
    ]));
    assert_eq!(names(&r), ["m.sigmf-meta"]);
    let data = d.join("m.sigmf-data");
    let (_, r) = csv_rows(&ok(&[
        "batch",
        s(&data),
        s(&d.join("m.sigmf-meta")),
        "--format",
        "csv",
    ]));
    assert_eq!(r.len(), 1);
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn info_columns_of_wav_auxi_sigmf_aid() {
    let d = tmp("cols");
    let w = d.join("t.wav");
    tone(&w, "700");
    ok(&[
        "gen",
        "psk",
        "--complex",
        "--sr",
        "8000",
        "--dur",
        "0.5",
        "-o",
        s(&d.join("iq.wav")),
    ]);
    let meta = sigmf_pair(&d, "m");
    let rf64 = fixture("sdrconsole_rtl_4500kHz_250k.rf64.wav");
    let aid = fixture("aaronia_part0001.aid");
    let out = ok(&[
        "batch",
        s(&w),
        s(&d.join("iq.wav")),
        s(&meta),
        s(&rf64),
        s(&aid),
        "--format",
        "csv",
    ]);
    let (h, rows) = csv_rows(&out);
    assert_eq!(
        h.join(","),
        "file,format,kind,channels,sample_rate_hz,centre_hz,samples,duration_s,size_bytes,start_utc,error"
    );
    let get = |name: &str, c: &str| -> String {
        let r = rows.iter().find(|r| r[0].ends_with(name)).unwrap();
        r[col(&h, c)].clone()
    };
    // Rows are sorted by path, whatever the argument order.
    let mut sorted = rows.iter().map(|r| r[0].clone()).collect::<Vec<_>>();
    let o = sorted.clone();
    sorted.sort();
    assert_eq!(o, sorted);

    assert_eq!(get("t.wav", "kind"), "real");
    assert_eq!(get("t.wav", "sample_rate_hz"), "8000");
    assert_eq!(get("t.wav", "samples"), "4000");
    assert_eq!(get("t.wav", "duration_s"), "0.500000");
    assert_eq!(get("t.wav", "centre_hz"), "");
    assert_eq!(get("t.wav", "error"), "");
    assert_eq!(
        get("t.wav", "size_bytes"),
        std::fs::metadata(&w).unwrap().len().to_string()
    );

    assert_eq!(get("iq.wav", "kind"), "complex");

    assert_eq!(get("m.sigmf-meta", "kind"), "complex");
    assert_eq!(get("m.sigmf-meta", "sample_rate_hz"), "48000");
    assert_eq!(get("m.sigmf-meta", "centre_hz"), "7100000");
    assert_eq!(get("m.sigmf-meta", "samples"), "100");
    assert_eq!(get("m.sigmf-meta", "size_bytes"), "800");
    assert_eq!(get("m.sigmf-meta", "start_utc"), "2026-01-02T03:04:05Z");
    assert!(get("m.sigmf-meta", "format").starts_with("SigMF"));

    let n = "sdrconsole_rtl_4500kHz_250k.rf64.wav";
    assert_eq!(get(n, "sample_rate_hz"), "250000");
    assert_eq!(get(n, "samples"), "25000");
    assert_eq!(get(n, "channels"), "2");
    assert_eq!(get("m.sigmf-meta", "channels"), "");
    assert_eq!(get(n, "centre_hz"), "4500000");
    assert_eq!(get(n, "start_utc"), "2026-12-11T20:44:33Z");
    assert_eq!(get(n, "duration_s"), "0.100000");

    assert_eq!(get("aaronia_part0001.aid", "kind"), "complex");
    assert_eq!(get("aaronia_part0001.aid", "sample_rate_hz"), "10000000");
    assert_eq!(
        get("aaronia_part0001.aid", "samples"),
        (24 * 1011).to_string()
    );
    assert_eq!(get("aaronia_part0001.aid", "centre_hz"), "789884542");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn aid_parts_are_rows_unless_really_joined() {
    let d = tmp("aid");
    let put = |dir: &Path, from: u32, to: u32| {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::copy(
            fixture(&format!("aaronia_part{from:04}.aid")),
            dir.join(format!("aaronia_part{to:04}.aid")),
        )
        .unwrap();
    };
    // Contiguous parts 0 and 1: every part is a row, or one row joined.
    let c = d.join("contig");
    put(&c, 0, 0);
    put(&c, 1, 1);
    let (h, r) = csv_rows(&ok(&["batch", s(&c), "--format", "csv"]));
    assert_eq!(names(&r), ["aaronia_part0000.aid", "aaronia_part0001.aid"]);
    let single = r[0][col(&h, "samples")].clone();
    let (h, r) = csv_rows(&ok(&["batch", s(&c), "--join-parts", "--format", "csv"]));
    assert_eq!(names(&r), ["aaronia_part0000.aid"]);
    assert_eq!(r[0][col(&h, "samples")], "48528");
    assert_ne!(single, "48528");
    // A relative spelling of the directory still matches the joined part files.
    let (_, r) = csv_rows(&ok(&[
        "batch",
        s(&c.join(".").join("aaronia_part0000.aid")),
        s(&c.join("..").join("contig").join("aaronia_part0001.aid")),
        "--join-parts",
        "--format",
        "csv",
    ]));
    assert_eq!(r.len(), 1);

    // Numbers 0 and 2: not following parts.
    let g = d.join("gap");
    put(&g, 0, 0);
    put(&g, 1, 2);
    let (_, r) = csv_rows(&ok(&["batch", s(&g), "--join-parts", "--format", "csv"]));
    assert_eq!(r.len(), 2);
    // Consecutive numbers but the timer does not continue (the same part twice): not joined.
    let t = d.join("timer");
    put(&t, 1, 0);
    put(&t, 1, 1);
    let (_, r) = csv_rows(&ok(&["batch", s(&t), "--join-parts", "--format", "csv"]));
    assert_eq!(r.len(), 2, "a part that is not joined must stay a row");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn sigmf_archive_raw_file_and_mono_iq() {
    let d = tmp("more");
    // A .sigmf archive (tar) with one recording.
    let a = d.join("arc");
    std::fs::create_dir_all(&a).unwrap();
    sigmf_pair(&a, "rec");
    let ar = d.join("one.sigmf");
    let st = Command::new("tar")
        .current_dir(&a)
        .args(["-cf", s(&ar), "rec.sigmf-meta", "rec.sigmf-data"])
        .status();
    if st.is_ok_and(|x| x.success()) {
        let (h, r) = csv_rows(&ok(&["batch", s(&ar), "--format", "csv"]));
        assert_eq!(r[0][col(&h, "samples")], "100");
        assert_eq!(r[0][col(&h, "kind")], "complex");
    }
    // A raw file: only with a data option, rate and kind from the options.
    let raw = d.join("x.cf32");
    std::fs::write(&raw, vec![0u8; 8 * 500]).unwrap();
    let dd = d.join("rawdir");
    std::fs::create_dir_all(&dd).unwrap();
    std::fs::copy(&raw, dd.join("x.cf32")).unwrap();
    let (_, r) = csv_rows(&ok(&["batch", s(&dd), "--format", "csv"]));
    assert!(r.is_empty());
    let (h, r) = csv_rows(&ok(&[
        "batch",
        s(&dd),
        "--type",
        "cf32",
        "--raw-sr",
        "48000",
        "--format",
        "csv",
    ]));
    assert_eq!(names(&r), ["x.cf32"]);
    assert_eq!(r[0][col(&h, "kind")], "complex");
    assert_eq!(r[0][col(&h, "sample_rate_hz")], "48000");
    assert_eq!(r[0][col(&h, "samples")], "500");
    assert_eq!(r[0][col(&h, "size_bytes")], "4000");
    // With --type the named .sigmf-data is read as raw, not replaced by its meta file.
    let data = d.join("arc").join("rec.sigmf-data");
    let (h, r) = csv_rows(&ok(&[
        "batch",
        s(&data),
        "--type",
        "cf32",
        "--raw-sr",
        "1000",
        "--format",
        "csv",
    ]));
    assert_eq!(names(&r), ["rec.sigmf-data"]);
    assert_eq!(r[0][col(&h, "sample_rate_hz")], "1000");
    // --iq on a mono WAV is an error row.
    let w = d.join("mono.wav");
    tone(&w, "700");
    let (good, out, _) = sa(&["batch", s(&w), "--iq", "--format", "csv"]);
    assert!(!good);
    assert!(out.contains("at least 2 channels"), "{out}");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_huge_sparse_file_is_summarised_without_reading_it() {
    let d = tmp("sparse");
    let f = d.join("big.cf32");
    // 20 MS/s cf32, 100 s: 16 GB of nothing.
    std::fs::File::create(&f)
        .unwrap()
        .set_len(16_000_000_000)
        .unwrap();
    let t = std::time::Instant::now();
    let (h, r) = csv_rows(&ok(&[
        "batch",
        s(&f),
        "--type",
        "cf32",
        "--raw-sr",
        "20000000",
        "--format",
        "csv",
    ]));
    assert_eq!(r[0][col(&h, "samples")], "2000000000");
    assert_eq!(r[0][col(&h, "duration_s")], "100.000000");
    assert!(t.elapsed().as_secs() < 20);
    let _ = std::fs::remove_dir_all(&d);
}

#[cfg(unix)]
#[test]
fn unreadable_directory_is_an_error_row() {
    use std::os::unix::fs::PermissionsExt;
    let d = tmp("perm");
    tone(&d.join("a.wav"), "700");
    let sub = d.join("locked");
    std::fs::create_dir_all(&sub).unwrap();
    std::fs::set_permissions(&sub, std::fs::Permissions::from_mode(0o000)).unwrap();
    // Root can read anything: then there is nothing to test.
    if std::fs::read_dir(&sub).is_err() {
        let (good, out, err) = sa(&["batch", s(&d), "-r", "--format", "csv"]);
        assert!(!good);
        assert!(
            out.contains("a.wav") && out.contains("reading directory"),
            "{out}"
        );
        assert!(err.contains("2 files, 1 failed"), "{err}");
    }
    std::fs::set_permissions(&sub, std::fs::Permissions::from_mode(0o755)).unwrap();
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn classify_failure_keeps_the_info_columns() {
    let d = tmp("keep");
    // Too short to classify (fewer than 256 samples).
    let f = d.join("short.wav");
    ok(&[
        "gen",
        "tone",
        "--freq",
        "700",
        "--sr",
        "8000",
        "--dur",
        "0.01",
        "-o",
        s(&f),
    ]);
    let (good, out, _) = sa(&["batch", s(&f), "--op", "classify", "--format", "csv"]);
    assert!(!good);
    let (h, r) = csv_rows(&out);
    assert_eq!(r[0][col(&h, "sample_rate_hz")], "8000");
    assert_eq!(r[0][col(&h, "class")], "");
    assert!(!r[0][col(&h, "error")].is_empty(), "{out}");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn broken_file_gives_error_row_and_exit_status() {
    let d = tmp("bad");
    tone(&d.join("a.wav"), "700");
    std::fs::write(d.join("b.wav"), "this is not a sound file").unwrap();
    tone(&d.join("c.wav"), "900");
    let (good, out, err) = sa(&["batch", s(&d), "--format", "csv"]);
    assert!(!good, "a failed file must make the exit status non-zero");
    assert!(err.contains("3 files, 1 failed"), "{err}");
    assert!(
        !out.contains("files,"),
        "summary must not be in the table: {out}"
    );
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines.len(), 4, "{out}");
    assert!(
        lines[1].ends_with(",") && lines[1].contains("a.wav"),
        "{out}"
    );
    assert!(
        lines[2].contains("b.wav") && lines[2].contains("not a sound file"),
        "{out}"
    );
    assert!(
        lines[3].contains("c.wav") && lines[3].contains(",8000,"),
        "{out}"
    );

    // --fail-fast stops after the first failure.
    let (good, out, err) = sa(&["batch", s(&d), "--format", "csv", "--fail-fast"]);
    assert!(!good);
    assert_eq!(out.lines().count(), 3, "{out}");
    assert!(err.contains("2 files, 1 failed"), "{err}");

    // A missing file is a row too.
    let (good, out, _) = sa(&["batch", s(&d.join("nope.wav")), "--format", "json"]);
    assert!(!good);
    assert!(
        out.contains("\"error\": \"") && out.contains("nope.wav"),
        "{out}"
    );
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn csv_quotes_a_path_with_a_comma() {
    let d = tmp("csv");
    // Windows file names cannot hold a double quote; the quote doubling is also unit-tested.
    let name = if cfg!(windows) {
        "a,b x.wav"
    } else {
        "a,b \"x\".wav"
    };
    let f = d.join(name);
    tone(&f, "700");
    let out = ok(&["batch", s(&f), "--format", "csv"]);
    let row = out.lines().nth(1).unwrap();
    let want = format!("\"{}\",", s(&f).replace('"', "\"\""));
    assert!(row.starts_with(&want), "{row}");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn json_is_an_array_of_objects() {
    let d = tmp("json");
    tone(&d.join("a.wav"), "700");
    std::fs::write(d.join("z.wav"), "junk").unwrap();
    let (_, out, _) = sa(&["batch", s(&d), "--format", "json"]);
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    let a = v.as_array().unwrap();
    assert_eq!(a.len(), 2);
    assert_eq!(a[0]["sample_rate_hz"], 8000.0);
    assert_eq!(a[0]["samples"], 4000);
    assert_eq!(a[0]["kind"], "real");
    assert!(a[0]["centre_hz"].is_null());
    assert!(a[0]["error"].is_null());
    assert!(a[1]["error"].as_str().unwrap().contains("not a sound file"));
    assert!(a[1]["samples"].is_null());
    let keys: Vec<&String> = a[0].as_object().unwrap().keys().collect();
    assert_eq!(keys.len(), 11);
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn table_is_aligned_and_output_goes_to_a_file() {
    let d = tmp("tab");
    tone(&d.join("a.wav"), "700");
    tone(&d.join("long_name.wav"), "700");
    let t = ok(&["batch", s(&d)]);
    let l: Vec<&str> = t.lines().collect();
    assert_eq!(l.len(), 3);
    assert!(l[0].starts_with("file"), "{t}");
    let at = l[0].find("format").unwrap();
    assert_eq!(
        l[1].find("PCM").or(l[1].find("pcm")),
        l[2].find("PCM").or(l[2].find("pcm"))
    );
    assert!(at > 0);
    let o = d.join("out").join("res.txt");
    std::fs::create_dir_all(o.parent().unwrap()).unwrap();
    let stdout = ok(&["batch", s(&d), "-o", s(&o)]);
    assert!(stdout.is_empty(), "{stdout}");
    assert_eq!(std::fs::read_to_string(&o).unwrap(), t);
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn classify_op_gives_class_and_confidence() {
    let d = tmp("cls");
    let f = d.join("fsk.wav");
    ok(&[
        "gen",
        "fsk",
        "--levels",
        "2",
        "--sr",
        "11025",
        "--freq",
        "1800",
        "--baud",
        "75",
        "--shift",
        "170",
        "--dur",
        "4",
        "--snr",
        "20",
        "--format",
        "f32",
        "-o",
        s(&f),
    ]);
    let g = d.join("tone.wav");
    tone(&g, "700");
    let out = ok(&["batch", s(&d), "--op", "classify", "--format", "csv"]);
    let (h, rows) = csv_rows(&out);
    assert_eq!(h[h.len() - 1], "error");
    assert_eq!(rows.len(), 2);
    let r = rows.iter().find(|r| r[0].ends_with("fsk.wav")).unwrap();
    assert_eq!(r[col(&h, "class")], "FSK-2", "{out}");
    let c: f64 = r[col(&h, "confidence")].parse().unwrap();
    assert!((0.0..=1.0).contains(&c) && c > 0.3, "{out}");
    assert_eq!(r[col(&h, "sample_rate_hz")], "11025");
    let br: f64 = r[col(&h, "br_baud")].parse().unwrap();
    assert!((br - 75.0).abs() < 1.0, "{out}");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn jobs_do_not_change_the_output() {
    let d = tmp("jobs");
    for (i, f) in ["500", "600", "700", "800"].iter().enumerate() {
        tone(&d.join(format!("t{i}.wav")), f);
    }
    std::fs::write(d.join("t9.wav"), "junk").unwrap();
    let one = sa(&["batch", s(&d), "--format", "csv", "--jobs", "1"]);
    let two = sa(&["batch", s(&d), "--format", "csv", "--jobs", "2"]);
    assert_eq!(one.1, two.1);
    assert!(!one.0 && !two.0);

    let c1 = ok(&[
        "batch",
        s(&d.join("t0.wav")),
        s(&d.join("t1.wav")),
        "--op",
        "classify",
    ]);
    let c2 = ok(&[
        "batch",
        s(&d.join("t0.wav")),
        s(&d.join("t1.wav")),
        "--op",
        "classify",
        "-j",
        "2",
    ]);
    assert_eq!(c1, c2);
    let (good, _, err) = sa(&["batch", s(&d), "--jobs", "0"]);
    assert!(!good);
    assert!(err.contains("--jobs"), "{err}");
    let _ = std::fs::remove_dir_all(&d);
}
