//! F-11 tester suite: SigMF reading and writing at the `sa-io` level.
//!
//! * golden decode of every `core:datatype` (`c`/`r` × `f64 f32 i32 i16 i8 u32 u16 u8`,
//!   `_le` / `_be`) against the encoded values (error ≤ one quantisation step);
//! * big- vs little-endian equivalence; opening the `.sigmf-data` = opening the `.sigmf-meta`;
//! * multi-channel recordings (2, 3, 8, 9 I/Q, 16 real; 0 / 17 refused; 9 I/Q refused by Use
//!   options);
//! * `.sigmf` archives with two recordings made by the system `tar` (ustar, pax, gnutar),
//!   long member names, truncated / damaged archives;
//! * non-conforming datasets (`core:dataset`), `core:trailing_bytes`, `captures` with
//!   `core:header_bytes`;
//! * malformed metadata fuzz (truncations, byte mutations, JSON value mutations — never a
//!   panic), annotation edge values;
//! * write → read round trip (`write_sigmf`), the source files never modified.
//!
//! Temporary files go to `$SA_TEST_TMP` when set, else the system temp directory.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::process::Command;

use sa_core::{Complex32, Samples};
use sa_io::sigmf::{self, Datatype, Meta, Recording, WriteOptions};
use sa_io::{DataOptions, Endianness, Error, FileProbe, ProbeKind, ReadPlan, SampleType};
use serde_json::{Value, json};

// ---------------------------------------------------------------------------------------------
// Helpers.

fn tmp(tag: &str) -> PathBuf {
    let base = std::env::var_os("SA_TEST_TMP")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let d = base.join(format!("sa-f11-io-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

const TYPES: [SampleType; 8] = [
    SampleType::F64,
    SampleType::F32,
    SampleType::I32,
    SampleType::I16,
    SampleType::I8,
    SampleType::U32,
    SampleType::U16,
    SampleType::U8,
];

/// Encode one value in `[-1, 1)` exactly as the reader scales it back (integers ×2^(n-1),
/// unsigned offset binary).
fn enc1(t: SampleType, e: Endianness, v: f64, out: &mut Vec<u8>) {
    let big = e == Endianness::Big;
    macro_rules! put {
        ($x:expr) => {{
            let x = $x;
            if big {
                out.extend_from_slice(&x.to_be_bytes())
            } else {
                out.extend_from_slice(&x.to_le_bytes())
            }
        }};
    }
    match t {
        SampleType::F64 => put!(v),
        SampleType::F32 => put!(v as f32),
        SampleType::I32 => put!(
            (v * 2_147_483_648.0)
                .round()
                .clamp(-2_147_483_648.0, 2_147_483_647.0) as i32
        ),
        SampleType::I16 => put!((v * 32768.0).round().clamp(-32768.0, 32767.0) as i16),
        SampleType::I8 => out.push((v * 128.0).round().clamp(-128.0, 127.0) as i8 as u8),
        SampleType::U32 => put!(
            (v * 2_147_483_648.0 + 2_147_483_648.0)
                .round()
                .clamp(0.0, 4_294_967_295.0) as u32
        ),
        SampleType::U16 => put!((v * 32768.0 + 32768.0).round().clamp(0.0, 65535.0) as u16),
        SampleType::U8 => out.push((v * 128.0 + 128.0).round().clamp(0.0, 255.0) as u8),
        _ => unreachable!("not a SigMF type"),
    }
}

/// Largest decode error expected for `t` (half a quantisation step, plus f32 rounding).
fn tol(t: SampleType) -> f32 {
    match t {
        SampleType::F64 | SampleType::F32 => 1e-7,
        SampleType::I32 | SampleType::U32 => 1e-7,
        SampleType::I16 | SampleType::U16 => 0.5 / 32768.0 + 1e-7,
        _ => 0.5 / 128.0 + 1e-7,
    }
}

/// Tone of `n` frames: channel `c` is `amp_c · e^{j 2π f_c t}` (complex) or `amp_c cos`.
fn tone(n: usize, sr: f64, f: f64, amp: f64, ph: f64) -> Vec<(f64, f64)> {
    (0..n)
        .map(|k| {
            let w = 2.0 * std::f64::consts::PI * f * k as f64 / sr + ph;
            (amp * w.cos(), amp * w.sin())
        })
        .collect()
}

/// Interleaved data of `chans` channels (`chans[c][k]` = (I, Q)).
fn encode(t: SampleType, e: Endianness, complex: bool, chans: &[Vec<(f64, f64)>]) -> Vec<u8> {
    let n = chans[0].len();
    let mut out = Vec::new();
    for k in 0..n {
        for ch in chans {
            enc1(t, e, ch[k].0, &mut out);
            if complex {
                enc1(t, e, ch[k].1, &mut out);
            }
        }
    }
    out
}

fn dt_name(t: SampleType, e: Endianness, complex: bool) -> String {
    Datatype {
        sample_type: t,
        endianness: e,
        complex,
    }
    .name()
}

/// Metadata text with `global` extras (JSON object members) and captures / annotations.
fn meta_text(
    datatype: &str,
    sr: f64,
    global_extra: Value,
    captures: Value,
    annotations: Value,
) -> String {
    let mut g = json!({
        "core:datatype": datatype,
        "core:sample_rate": sr,
        "core:version": "1.2.0",
    });
    if let Value::Object(m) = global_extra {
        for (k, v) in m {
            g[k] = v;
        }
    }
    json!({"global": g, "captures": captures, "annotations": annotations}).to_string()
}

/// Write a pair `<dir>/<name>.sigmf-meta` + `.sigmf-data`; returns the meta path.
fn write_pair(dir: &Path, name: &str, meta: &str, data: &[u8]) -> PathBuf {
    let m = dir.join(format!("{name}.sigmf-meta"));
    std::fs::write(&m, meta).unwrap();
    std::fs::write(dir.join(format!("{name}.sigmf-data")), data).unwrap();
    m
}

fn as_pairs(s: &Samples) -> Vec<(f32, f32)> {
    match s {
        Samples::Real(v) => v.iter().map(|&x| (x, 0.0)).collect(),
        Samples::Complex(v) => v.iter().map(|z| (z.re, z.im)).collect(),
    }
}

/// Max |decoded − expected| over I (and Q for complex).
fn max_err(got: &Samples, want: &[(f64, f64)], complex: bool) -> f32 {
    let g = as_pairs(got);
    assert_eq!(g.len(), want.len(), "length");
    g.iter()
        .zip(want)
        .map(|(a, b)| {
            let ei = (f64::from(a.0) - b.0).abs();
            let eq = if complex {
                (f64::from(a.1) - b.1).abs()
            } else {
                0.0
            };
            ei.max(eq) as f32
        })
        .fold(0.0, f32::max)
}

fn file_hash(p: &Path) -> (u64, u64) {
    let b = std::fs::read(p).unwrap();
    let mut h = DefaultHasher::new();
    b.hash(&mut h);
    (b.len() as u64, h.finish())
}

/// Tiny deterministic PRNG (xorshift64*).
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}

// ---------------------------------------------------------------------------------------------
// Datatypes.

/// Every datatype, complex and real, both byte orders: the decoded tone equals the encoded
/// one within half a quantisation step; rate, kind, length, centre frequency from the meta.
#[test]
fn golden_every_datatype_decodes_the_tone() {
    let d = tmp("types");
    let (sr, n, f0, amp) = (48_000.0, 4096, 1234.5, 0.5);
    let want = tone(n, sr, f0, amp, 0.3);
    let mut checked = 0;
    for complex in [true, false] {
        for t in TYPES {
            for e in [Endianness::Little, Endianness::Big] {
                if t.bytes() == 1 && e == Endianness::Big {
                    continue;
                }
                let name = dt_name(t, e, complex);
                let data = encode(t, e, complex, std::slice::from_ref(&want));
                let meta = meta_text(
                    &name,
                    sr,
                    json!({}),
                    json!([{"core:sample_start": 0, "core:frequency": 433.92e6}]),
                    json!([]),
                );
                let m = write_pair(&d, &name, &meta, &data);
                let r = Recording::open(&m, 0).unwrap_or_else(|e| panic!("{name}: {e}"));
                assert_eq!(r.meta.datatype.name(), name);
                assert_eq!(r.frames(), n as u64, "{name}");
                assert_eq!(r.meta.centre_frequency(), Some(433.92e6));
                let s = r.read_signal(0).unwrap();
                assert_eq!(s.info.sample_rate, sr, "{name}");
                assert_eq!(s.samples.len(), n, "{name}");
                assert_eq!(matches!(s.samples, Samples::Complex(_)), complex, "{name}");
                let err = max_err(&s.samples, &want, complex);
                assert!(err <= tol(t), "{name}: max error {err} > {}", tol(t));
                assert!(
                    s.info.source_format.as_deref().unwrap().contains(&name),
                    "{name}: {:?}",
                    s.info.source_format
                );
                checked += 1;
            }
        }
    }
    assert_eq!(checked, 2 * (6 * 2 + 2));
}

/// Same values written `_le` and `_be` decode to bit-identical samples; 8-bit types with a
/// (tolerated) suffix equal those without.
#[test]
fn big_and_little_endian_are_equivalent() {
    let d = tmp("endian");
    let want = tone(1000, 8000.0, 700.0, 0.9, 0.0);
    for complex in [true, false] {
        for t in TYPES {
            let mut read = Vec::new();
            for e in [Endianness::Little, Endianness::Big] {
                let name = dt_name(t, e, complex);
                let file = format!("{name}_{e:?}");
                let data = encode(t, e, complex, std::slice::from_ref(&want));
                let label = if t.bytes() == 1 {
                    // `cu8_be`: suffix tolerated on 8-bit types.
                    format!("{name}{}", if e == Endianness::Big { "_be" } else { "_le" })
                } else {
                    name.clone()
                };
                let meta = meta_text(
                    &label,
                    8000.0,
                    json!({}),
                    json!([{"core:sample_start": 0}]),
                    json!([]),
                );
                let m = write_pair(&d, &file, &meta, &data);
                read.push(
                    Recording::open(&m, 0)
                        .unwrap()
                        .read_signal(0)
                        .unwrap()
                        .samples,
                );
            }
            assert_eq!(read[0], read[1], "{t:?} complex={complex}");
        }
    }
}

/// Opening the `.sigmf-data` opens the pair (same recording, same samples).
#[test]
fn data_file_opens_the_pair() {
    let d = tmp("datafile");
    let want = tone(512, 1e6, 12_345.0, 0.25, 0.0);
    let data = encode(
        SampleType::I16,
        Endianness::Little,
        true,
        std::slice::from_ref(&want),
    );
    let m = write_pair(
        &d,
        "p",
        &meta_text(
            "ci16_le",
            1e6,
            json!({}),
            json!([{"core:sample_start": 0, "core:frequency": 1e9}]),
            json!([]),
        ),
        &data,
    );
    let dp = d.join("p.sigmf-data");
    assert!(sigmf::is_sigmf(&dp));
    let a = Recording::open(&m, 0).unwrap();
    let b = Recording::open(&dp, 0).unwrap();
    assert_eq!(a.meta, b.meta);
    assert_eq!(
        a.read_signal(0).unwrap().samples,
        b.read_signal(0).unwrap().samples
    );
    // Case-insensitive extensions.
    let up = d.join("Q.SIGMF-META");
    std::fs::copy(&m, &up).unwrap();
    std::fs::copy(&dp, d.join("Q.sigmf-data")).unwrap();
    let r = Recording::open(&up, 0);
    // Either opens (data found) or fails with a clear message, never a panic.
    if let Err(e) = r {
        assert!(
            e.to_string().contains("not found") || e.to_string().contains("SigMF"),
            "{e}"
        );
    }
    // A pair is not an archive: recording 2 does not exist.
    assert!(Recording::open(&m, 1).is_err());
    // Data without metadata: not SigMF (read with Use options).
    std::fs::write(d.join("lonely.sigmf-data"), [0u8; 8]).unwrap();
    assert!(!sigmf::is_sigmf(&d.join("lonely.sigmf-data")));
}

/// Datatype strings: case and surrounding blanks tolerated, everything else refused with
/// a message naming core:datatype.
#[test]
fn datatype_edge_strings() {
    for ok in ["CF32_LE", " ci16_le ", "ru8", "cu8_le", "ri8_be", "Rf64_Be"] {
        Datatype::parse(ok).unwrap_or_else(|e| panic!("{ok}: {e}"));
    }
    for bad in [
        "",
        "_",
        "_le",
        "c_le",
        "cf32_",
        "cf32_LEX",
        "cf32le",
        "ci16",
        "ri24_le",
        "cf16_le",
        "zf32_le",
        "cf32_le_le",
        "ç",
        "c\u{0}f32_le",
        "cf32_le\n_be",
    ] {
        let r = catch_unwind(|| Datatype::parse(bad));
        let e = r
            .unwrap_or_else(|_| panic!("panic on {bad:?}"))
            .unwrap_err();
        assert!(e.to_string().contains("core:datatype"), "{bad:?}: {e}");
    }
}

// ---------------------------------------------------------------------------------------------
// Multi-channel.

fn multi(dir: &Path, n_ch: usize, complex: bool) -> (PathBuf, Vec<Vec<(f64, f64)>>) {
    let chans: Vec<Vec<(f64, f64)>> = (0..n_ch)
        .map(|c| {
            tone(
                800,
                16_000.0,
                300.0 + 250.0 * c as f64,
                0.1 + 0.05 * c as f64,
                c as f64,
            )
        })
        .collect();
    let data = encode(SampleType::I16, Endianness::Big, complex, &chans);
    let name = format!("mc{n_ch}{}", if complex { "c" } else { "r" });
    let m = write_pair(
        dir,
        &name,
        &meta_text(
            if complex { "ci16_be" } else { "ri16_be" },
            16_000.0,
            json!({"core:num_channels": n_ch}),
            json!([{"core:sample_start": 0}]),
            json!([]),
        ),
        &data,
    );
    (m, chans)
}

/// 2, 3, 8, 9 I/Q channels and 16 real: every channel decodes its own tone; past the last
/// channel is an error. 9 I/Q channels cannot be described by Use options (18 values per
/// frame) and are refused there, 8 can.
#[test]
fn multi_channel_recordings() {
    let d = tmp("multi");
    for (n, complex) in [
        (2, true),
        (3, true),
        (8, true),
        (9, true),
        (16, false),
        (3, false),
    ] {
        let (m, chans) = multi(&d, n, complex);
        let r = Recording::open(&m, 0).unwrap();
        assert_eq!(usize::from(r.meta.num_channels), n);
        assert_eq!(r.frames(), 800);
        for (c, want) in chans.iter().enumerate() {
            let s = r.read_signal(c as u16).unwrap();
            let err = max_err(&s.samples, want, complex);
            assert!(err <= tol(SampleType::I16), "{n} ch, channel {c}: {err}");
            assert!(
                s.info
                    .source_format
                    .as_deref()
                    .unwrap()
                    .contains(&format!("ch {}/{n}", c + 1)),
                "{:?}",
                s.info.source_format
            );
        }
        match r.read_signal(n as u16) {
            Err(Error::ChannelOutOfRange { channel, channels }) => {
                assert_eq!((usize::from(channel), usize::from(channels)), (n, n));
            }
            other => panic!("{n} ch: channel {n} read: {other:?}"),
        }
        let uo = DataOptions::from_format(&r.format(0));
        if complex && n * 2 > 16 {
            let e = uo.unwrap_err().to_string();
            assert!(e.contains("16"), "{e}");
        } else {
            let o = uo.unwrap();
            // Use options read the same layout back for every channel.
            for c in 0..n as u16 {
                let f = DataOptions::from_format(&r.format(c)).unwrap().to_format();
                assert_eq!(
                    (f.channels, f.channel, f.interleaved_iq),
                    (n as u16, c, complex)
                );
            }
            assert_eq!(o.to_format().frame_bytes(), r.meta.frame_bytes());
        }
    }
    // 0 and 17 channels: refused by the metadata check.
    for bad in [0, 17, 1000] {
        let m = write_pair(
            &d,
            &format!("bad{bad}"),
            &meta_text(
                "ci16_le",
                1000.0,
                json!({"core:num_channels": bad}),
                json!([]),
                json!([]),
            ),
            &[0u8; 64],
        );
        let e = Recording::open(&m, 0).unwrap_err().to_string();
        assert!(e.contains("core:num_channels"), "{bad}: {e}");
    }
    // Data that is a whole number of samples but not of frames (3 channels): refused.
    let m = write_pair(
        &d,
        "partial",
        &meta_text(
            "ci16_le",
            1000.0,
            json!({"core:num_channels": 3}),
            json!([]),
            json!([]),
        ),
        &[0u8; 12 * 5 + 4],
    );
    let e = Recording::open(&m, 0).unwrap_err().to_string();
    assert!(
        e.contains("not a multiple") && e.contains("3 channels"),
        "{e}"
    );
}

// ---------------------------------------------------------------------------------------------
// Archives.

/// `tar --format=<fmt>` of `members` (paths relative to `root`), or `None` when the system
/// tar does not support the format.
fn make_tar(root: &Path, out: &Path, fmt: &str, members: &[&str]) -> Option<()> {
    let o = Command::new("tar")
        .env("COPYFILE_DISABLE", "1")
        .arg(format!("--format={fmt}"))
        .arg("-cf")
        .arg(out)
        .arg("-C")
        .arg(root)
        .args(members)
        .output()
        .ok()?;
    if !o.status.success() {
        eprintln!("tar --format={fmt}: {}", String::from_utf8_lossy(&o.stderr));
        return None;
    }
    Some(())
}

/// Two recordings in `<root>/<dir>/`: `a` (ci16_le, 2 ch) and `b` (rf32_be).
/// Channel samples, (I, Q) per sample.
type Chan = Vec<(f64, f64)>;

fn archive_sources(root: &Path, dir: &str) -> (Chan, Chan, Vec<String>) {
    let sub = root.join(dir);
    std::fs::create_dir_all(&sub).unwrap();
    let a0 = tone(1000, 2e6, 50_000.0, 0.3, 0.0);
    let a1 = tone(1000, 2e6, -70_000.0, 0.2, 1.0);
    let b = tone(333, 44_100.0, 1_000.0, 0.7, 0.0);
    write_pair(
        &sub,
        "a",
        &meta_text(
            "ci16_le",
            2e6,
            json!({"core:num_channels": 2, "core:description": "first"}),
            json!([{"core:sample_start": 0, "core:frequency": 8428.19e6}]),
            json!([{"core:sample_start": 10, "core:sample_count": 20, "core:label": "burst"}]),
        ),
        &encode(SampleType::I16, Endianness::Little, true, &[a0.clone(), a1]),
    );
    write_pair(
        &sub,
        "b",
        &meta_text(
            "rf32_be",
            44_100.0,
            json!({}),
            json!([{"core:sample_start": 0}]),
            json!([]),
        ),
        &encode(
            SampleType::F32,
            Endianness::Big,
            false,
            std::slice::from_ref(&b),
        ),
    );
    let members = vec![
        format!("{dir}/a.sigmf-meta"),
        format!("{dir}/a.sigmf-data"),
        format!("{dir}/b.sigmf-meta"),
        format!("{dir}/b.sigmf-data"),
    ];
    (a0, b, members)
}

fn check_archive(ar: &Path, a0: &[(f64, f64)], b: &[(f64, f64)], tag: &str) {
    let r0 = Recording::open(ar, 0).unwrap_or_else(|e| panic!("{tag}: {e}"));
    assert_eq!(r0.name, "a", "{tag}");
    assert_eq!(
        r0.archive_names,
        vec!["a".to_string(), "b".to_string()],
        "{tag}"
    );
    assert!(r0.is_archive());
    assert_eq!(r0.meta.num_channels, 2);
    assert_eq!(r0.meta.centre_frequency(), Some(8428.19e6));
    assert_eq!(r0.frames(), 1000);
    let s = r0.read_signal(0).unwrap();
    assert!(
        max_err(&s.samples, a0, true) <= tol(SampleType::I16),
        "{tag}"
    );
    let info = r0.info_lines(10);
    assert!(
        info.iter()
            .any(|(k, v)| k == "Other recordings" && v == "b"),
        "{tag}: {info:?}"
    );
    assert!(
        info.iter()
            .any(|(k, v)| k == "Recording" && v.contains("1 of 2")),
        "{info:?}"
    );
    let r1 = Recording::open(ar, 1).unwrap();
    assert_eq!(r1.name, "b");
    assert_eq!(r1.meta.sample_rate, 44_100.0);
    let s = r1.read_signal(0).unwrap();
    assert!(max_err(&s.samples, b, false) <= 1e-6, "{tag}");
    assert_eq!(s.info.sample_rate, 44_100.0);
    // Probe (explorer preview) and the strided reader agree with the recording.
    let p = FileProbe::probe_sigmf(ar, 1).unwrap();
    assert!(matches!(p.kind, ProbeKind::Sigmf(_)));
    let fmt = p.default_format().unwrap();
    let rd = sa_io::read_strided(p.data_path(), &fmt, &ReadPlan::default(), &|| false).unwrap();
    assert_eq!(rd.total_frames, 333, "{tag}");
    assert!(rd.whole);
    // Recording 3 does not exist.
    let e = Recording::open(ar, 2).unwrap_err().to_string();
    assert!(e.contains("recording 3") && e.contains("2"), "{e}");
}

/// Archives written by the system tar in ustar, pax and GNU formats, with a short and a
/// long (> 100 bytes, needs the ustar prefix / pax path / GNU long name) directory name.
#[test]
fn archives_from_system_tar() {
    let d = tmp("tar");
    let long = format!("{}_recording_dir", "x".repeat(110));
    let mut done = 0;
    for dir in ["rec", long.as_str()] {
        let (a0, b, members) = archive_sources(&d, dir);
        let m: Vec<&str> = members.iter().map(String::as_str).collect();
        for fmt in ["ustar", "pax", "gnutar", "gnu"] {
            let ar = d.join(format!("{fmt}_{}.sigmf", dir.len()));
            if make_tar(&d, &ar, fmt, &m).is_none() {
                continue;
            }
            let before = file_hash(&ar);
            check_archive(&ar, &a0, &b, &format!("{fmt} dir {}", dir.len()));
            assert_eq!(file_hash(&ar), before, "archive modified");
            done += 1;
        }
    }
    assert!(done >= 4, "the system tar made only {done} archives");
}

/// Damaged archives fail with an error, never a panic: truncated at every 512-byte boundary
/// and at random points, flipped header bytes, an archive with metadata and no data.
#[test]
fn damaged_archives_fail_cleanly() {
    let d = tmp("tarbad");
    let (_, _, members) = archive_sources(&d, "rec");
    let m: Vec<&str> = members.iter().map(String::as_str).collect();
    let ar = d.join("ok.sigmf");
    if make_tar(&d, &ar, "pax", &m).is_none() {
        eprintln!("no tar: skipped");
        return;
    }
    let bytes = std::fs::read(&ar).unwrap();
    let bad = d.join("bad.sigmf");
    let mut rng = Rng(0x5157_4D46);
    let mut cuts: Vec<usize> = (0..bytes.len()).step_by(512).collect();
    cuts.extend((0..200).map(|_| rng.below(bytes.len())));
    for cut in cuts {
        std::fs::write(&bad, &bytes[..cut]).unwrap();
        let r = catch_unwind(|| {
            for i in 0..2 {
                if let Ok(r) = Recording::open(&bad, i) {
                    let _ = r.read_signal(0);
                }
            }
        });
        assert!(r.is_ok(), "panic on an archive cut at {cut}");
    }
    let mut ok_after_mutation = 0;
    for i in 0..1500 {
        let mut b = bytes.clone();
        for _ in 0..1 + rng.below(4) {
            let hdr = rng.below(bytes.len() / 512) * 512;
            let pos = if i % 2 == 0 {
                hdr + rng.below(512)
            } else {
                rng.below(bytes.len())
            };
            b[pos] = rng.next() as u8;
        }
        std::fs::write(&bad, &b).unwrap();
        let r = catch_unwind(|| {
            let mut ok = 0;
            for i in 0..3 {
                if let Ok(r) = Recording::open(&bad, i) {
                    let _ = r.info_lines(5);
                    if r.read_signal(0).is_ok() {
                        ok += 1;
                    }
                }
            }
            ok
        });
        ok_after_mutation += r.unwrap_or_else(|_| panic!("panic on mutation {i}"));
    }
    eprintln!("mutated archives still read: {ok_after_mutation} recordings");
    // Metadata without its data member: no recording.
    let ar2 = d.join("nodata.sigmf");
    if make_tar(&d, &ar2, "ustar", &["rec/a.sigmf-meta", "rec/b.sigmf-data"]).is_some() {
        let e = Recording::open(&ar2, 0).unwrap_err().to_string();
        assert!(e.contains("no recording"), "{e}");
    }
    // Not a tar at all.
    std::fs::write(&bad, b"{\"global\": {}}").unwrap();
    assert!(Recording::open(&bad, 0).is_err());
    std::fs::write(&bad, vec![0x41u8; 2048]).unwrap();
    let e = Recording::open(&bad, 0).unwrap_err().to_string();
    assert!(e.contains("tar"), "{e}");
    std::fs::write(&bad, []).unwrap();
    assert!(Recording::open(&bad, 0).is_err());
}

// ---------------------------------------------------------------------------------------------
// Non-conforming datasets, trailing bytes, header bytes.

/// `core:dataset` names the data file; the first capture's header bytes and the trailing
/// bytes are skipped; `companion_paths` lists the dataset for the overwrite guard.
#[test]
fn non_conforming_dataset() {
    let d = tmp("ncd");
    let want = tone(300, 96_000.0, 5_000.0, 0.6, 0.0);
    let mut data = vec![0xAAu8; 17];
    data.extend(encode(
        SampleType::U8,
        Endianness::Little,
        true,
        std::slice::from_ref(&want),
    ));
    data.extend([0x55u8; 9]);
    std::fs::write(d.join("capture.bin"), &data).unwrap();
    let meta = meta_text(
        "cu8",
        96_000.0,
        json!({"core:dataset": "capture.bin", "core:trailing_bytes": 9}),
        json!([{"core:sample_start": 0, "core:header_bytes": 17, "core:frequency": 137.1e6}]),
        json!([]),
    );
    let m = d.join("ncd.sigmf-meta");
    std::fs::write(&m, &meta).unwrap();
    let r = Recording::open(&m, 0).unwrap();
    assert_eq!(r.data_path, d.join("capture.bin"));
    assert_eq!(r.data_start, 17);
    assert_eq!(r.frames(), 300);
    let s = r.read_signal(0).unwrap();
    assert!(max_err(&s.samples, &want, true) <= tol(SampleType::U8));
    let comp = sigmf::companion_paths(&m);
    assert!(comp.contains(&d.join("capture.bin")), "{comp:?}");
    assert!(comp.contains(&d.join("ncd.sigmf-data")), "{comp:?}");
    // Missing dataset: clear error.
    std::fs::write(&m, meta.replace("capture.bin", "missing.bin")).unwrap();
    let e = Recording::open(&m, 0).unwrap_err().to_string();
    assert!(e.contains("not found") && e.contains("missing.bin"), "{e}");
    // metadata_only: no samples.
    std::fs::write(
        &m,
        meta_text(
            "cu8",
            1.0,
            json!({"core:metadata_only": true}),
            json!([]),
            json!([]),
        ),
    )
    .unwrap();
    let e = Recording::open(&m, 0).unwrap_err().to_string();
    assert!(e.contains("metadata only"), "{e}");
}

/// `core:trailing_bytes`: left out of the samples; more trailing bytes than data is an error.
#[test]
fn trailing_bytes() {
    let d = tmp("trail");
    let want = tone(100, 8000.0, 1000.0, 0.5, 0.0);
    let mut data = encode(
        SampleType::F32,
        Endianness::Little,
        false,
        std::slice::from_ref(&want),
    );
    data.extend([0xFFu8; 6]); // 6 bytes: not a whole f32 sample.
    for (tb, ok) in [
        (6u64, true),
        (0, false),
        (5, false),
        (406, true),
        (407, false),
        (u64::MAX, false),
    ] {
        let m = write_pair(
            &d,
            &format!("t{tb}"),
            &meta_text(
                "rf32_le",
                8000.0,
                json!({"core:trailing_bytes": tb}),
                json!([{"core:sample_start": 0}]),
                json!([]),
            ),
            &data,
        );
        let r = catch_unwind(|| Recording::open(&m, 0))
            .unwrap_or_else(|_| panic!("panic, trailing {tb}"));
        assert_eq!(r.is_ok(), ok, "trailing {tb}: {r:?}");
        if let Ok(r) = r {
            let s = r.read_signal(0).unwrap();
            if tb == 6 {
                assert!(max_err(&s.samples, &want, false) <= 1e-7);
            } else {
                assert_eq!(s.samples.len(), 0);
            }
        }
    }
}

/// Three captures with header bytes in front of each: the samples are the concatenated
/// segments (no header bytes decoded); the info lists the captures with their frequencies.
#[test]
fn captures_with_header_bytes() {
    let d = tmp("hdr");
    let segs = [
        tone(100, 10_000.0, 500.0, 0.5, 0.0),
        tone(60, 10_000.0, 900.0, 0.4, 0.0),
        tone(40, 10_000.0, 1500.0, 0.3, 0.0),
    ];
    let hdrs = [8usize, 12, 4];
    let mut data = Vec::new();
    let mut all = Vec::new();
    for (s, &h) in segs.iter().zip(&hdrs) {
        data.extend(vec![0x7Fu8; h]); // i16 0x7F7F ≈ +0.996: would show as a spike.
        data.extend(encode(
            SampleType::I16,
            Endianness::Little,
            true,
            std::slice::from_ref(s),
        ));
        all.extend(s.iter().copied());
    }
    data.extend([0u8; 4]);
    let caps = json!([
        {"core:sample_start": 0, "core:header_bytes": 8, "core:frequency": 100e6, "core:datetime": "2026-01-01T00:00:00Z"},
        {"core:sample_start": 100, "core:header_bytes": 12, "core:frequency": 101e6},
        {"core:sample_start": 160, "core:header_bytes": 4, "core:frequency": 102e6},
    ]);
    let m = write_pair(
        &d,
        "h",
        &meta_text(
            "ci16_le",
            10_000.0,
            json!({"core:trailing_bytes": 4}),
            caps.clone(),
            json!([]),
        ),
        &data,
    );
    let r = Recording::open(&m, 0).unwrap();
    assert_eq!(r.frames(), 200);
    let s = r.read_signal(0).unwrap();
    assert!(
        max_err(&s.samples, &all, true) <= tol(SampleType::I16),
        "header bytes decoded as samples"
    );
    assert_eq!(s.info.len, 200);
    let info = r.info_lines(10);
    assert!(
        info.iter().any(|(k, v)| k == "Captures" && v == "3"),
        "{info:?}"
    );
    assert!(
        info.iter()
            .any(|(k, v)| k == "Capture 3" && v.contains("102 MHz")),
        "{info:?}"
    );
    assert!(
        info.iter()
            .any(|(k, v)| k == "Date/time" && v.starts_with("2026")),
        "{info:?}"
    );
    // Captures listed out of order are sorted.
    let mut rev = caps.as_array().unwrap().clone();
    rev.reverse();
    let m2 = write_pair(
        &d,
        "h2",
        &meta_text(
            "ci16_le",
            10_000.0,
            json!({"core:trailing_bytes": 4}),
            Value::Array(rev),
            json!([]),
        ),
        &data,
    );
    assert_eq!(
        Recording::open(&m2, 0)
            .unwrap()
            .read_signal(0)
            .unwrap()
            .samples,
        s.samples
    );
    // A capture starting past the data: an error, no panic.
    let mut bad = caps.clone();
    bad[2]["core:sample_start"] = json!(5000);
    let m3 = write_pair(
        &d,
        "h3",
        &meta_text(
            "ci16_le",
            10_000.0,
            json!({"core:trailing_bytes": 4}),
            bad,
            json!([]),
        ),
        &data,
    );
    let e = Recording::open(&m3, 0).unwrap_err().to_string();
    assert!(e.contains("captures do not fit"), "{e}");
    // Huge header_bytes: an error, no overflow.
    let mut bad = caps.clone();
    bad[1]["core:header_bytes"] = json!(u64::MAX);
    let m4 = write_pair(
        &d,
        "h4",
        &meta_text("ci16_le", 10_000.0, json!({}), bad, json!([])),
        &data,
    );
    assert!(catch_unwind(|| Recording::open(&m4, 0)).unwrap().is_err());
    // Cancellation mid-read of a segmented recording.
    let r = Recording::open(&m, 0).unwrap();
    let e = r
        .read_signal_with_progress(0, &mut |_| std::ops::ControlFlow::Break(()))
        .unwrap_err();
    assert!(matches!(e, Error::Cancelled), "{e:?}");
}

// ---------------------------------------------------------------------------------------------
// Malformed metadata fuzz.

fn valid_meta() -> String {
    serde_json::to_string_pretty(&json!({
        "global": {
            "core:datatype": "ci16_le",
            "core:sample_rate": 2000000,
            "core:version": "1.0.0",
            "core:num_channels": 1,
            "core:offset": 7,
            "core:trailing_bytes": 0,
            "core:description": "fuzz base",
            "core:extensions": [{"name": "vrt", "version": "1.0.0", "optional": true}],
            "vrt:rx_gain": 60,
            "tracker:doppler": {"a": [1, 2, 3]},
            "sa:meta": {"op": {"name": "copy", "params": {}}, "params": {}}
        },
        "captures": [
            {"core:sample_start": 0, "core:frequency": 8428190000.0, "core:datetime": "2026-05-26T12:08:46Z", "core:header_bytes": 0},
            {"core:sample_start": 4, "core:frequency": 8428190001.5}
        ],
        "annotations": [
            {"core:sample_start": 1, "core:sample_count": 3, "core:freq_lower_edge": 8428180000.0,
             "core:freq_upper_edge": 8428200000.0, "core:label": "carrier", "core:comment": "c"}
        ]
    }))
    .unwrap()
}

/// Everything a document open does with a recording, under `catch_unwind`.
fn exercise(meta_path: &Path) -> Result<(), String> {
    catch_unwind(AssertUnwindSafe(|| {
        let _ = FileProbe::probe(meta_path).map(|p| {
            let _ = p.format_line();
            let _ = p.express_lines();
        });
        if let Ok(r) = Recording::open(meta_path, 0) {
            let _ = r.info_lines(usize::MAX);
            let _ = r.extension_lines();
            let _ = r.duration_secs();
            let _ = r.short_description(0);
            for a in &r.meta.annotations {
                let _ = r.annotation_text(a);
            }
            let _ = r.read_signal(0);
            let _ = DataOptions::from_format(&r.format(0));
        }
        let _ = sigmf::companion_paths(meta_path);
    }))
    .map_err(|p| {
        p.downcast_ref::<String>()
            .cloned()
            .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_default()
    })
}

/// Truncations at every byte, random byte mutations and JSON value mutations of a valid
/// metadata file: opening is an error or a recording, never a panic.
#[test]
fn malformed_meta_fuzz_never_panics() {
    let d = tmp("fuzz");
    let base = valid_meta();
    // 8 frames of ci16_le.
    std::fs::write(d.join("f.sigmf-data"), [1u8; 32]).unwrap();
    let mp = d.join("f.sigmf-meta");
    std::fs::write(&mp, &base).unwrap();
    let r = Recording::open(&mp, 0).unwrap();
    assert_eq!(r.frames(), 8);
    let mut panics = Vec::new();
    let mut cases = 0;
    let mut opened = 0;
    let mut run = |text: &[u8], what: String, opened: &mut usize| {
        std::fs::write(&mp, text).unwrap();
        cases += 1;
        if Recording::open(&mp, 0).is_ok() {
            *opened += 1;
        }
        if let Err(p) = exercise(&mp) {
            panics.push(format!("{what}: {p}"));
        }
    };
    // 1. Every truncation.
    let bytes = base.as_bytes();
    for cut in 0..bytes.len() {
        run(&bytes[..cut], format!("cut {cut}"), &mut opened);
    }
    // 2. Random byte mutations (1–4 bytes).
    let mut rng = Rng(0xF11_5EED);
    let interesting = b"{}[]\":,-0123456789eE.nt\\\x00\xff ";
    for i in 0..2000 {
        let mut b = bytes.to_vec();
        for _ in 0..1 + rng.below(4) {
            let p = rng.below(b.len());
            match rng.below(3) {
                0 => b[p] = interesting[rng.below(interesting.len())],
                1 => {
                    b.remove(p);
                }
                _ => b.insert(p, interesting[rng.below(interesting.len())]),
            }
        }
        run(&b, format!("mutation {i}"), &mut opened);
    }
    // 3. JSON value mutations: every key of global / captures / annotations set to odd values.
    let odd: Vec<Value> = vec![
        Value::Null,
        json!(true),
        json!(-1),
        json!(0),
        json!(1.5),
        json!(-0.0),
        json!(1e308),
        json!(-1e308),
        json!(u64::MAX),
        json!(i64::MIN),
        json!(18446744073709551615.0),
        json!(1.8e19),
        json!(""),
        json!("x"),
        json!("ç✓\u{0}"),
        json!([]),
        json!([1, 2]),
        json!({}),
        json!({"a": {"b": [null]}}),
        json!(4.9e-324),
    ];
    let v: Value = serde_json::from_str(&base).unwrap();
    let mut paths: Vec<(String, Option<usize>, String)> = Vec::new();
    for k in v["global"].as_object().unwrap().keys() {
        paths.push(("global".into(), None, k.clone()));
    }
    for sect in ["captures", "annotations"] {
        for (i, o) in v[sect].as_array().unwrap().iter().enumerate() {
            for k in o.as_object().unwrap().keys() {
                paths.push((sect.into(), Some(i), k.clone()));
            }
        }
    }
    for (sect, i, k) in &paths {
        for o in &odd {
            let mut m = v.clone();
            match i {
                None => m[sect.as_str()][k.as_str()] = o.clone(),
                Some(i) => m[sect.as_str()][*i][k.as_str()] = o.clone(),
            }
            run(
                m.to_string().as_bytes(),
                format!("{sect}[{i:?}].{k} = {o}"),
                &mut opened,
            );
        }
    }
    // 4. Whole sections replaced / removed.
    for sect in ["global", "captures", "annotations"] {
        for o in odd
            .iter()
            .chain([&json!([{}]), &json!([null]), &json!([[]])])
        {
            let mut m = v.clone();
            m[sect] = o.clone();
            run(
                m.to_string().as_bytes(),
                format!("{sect} = {o}"),
                &mut opened,
            );
        }
        let mut m = v.clone();
        m.as_object_mut().unwrap().remove(sect);
        run(m.to_string().as_bytes(), format!("no {sect}"), &mut opened);
    }
    // 5. Non-JSON / non-object roots, deep nesting, invalid UTF-8.
    for t in [
        "".to_string(),
        "null".into(),
        "[]".into(),
        "42".into(),
        "\"global\"".into(),
        format!("{}{}", "[".repeat(10_000), "]".repeat(10_000)),
        format!(
            "{{\"global\": {}1{}}}",
            "{\"a\":".repeat(5000),
            "}".repeat(5000)
        ),
    ] {
        run(
            t.as_bytes(),
            format!("root {}", &t[..t.len().min(20)]),
            &mut opened,
        );
    }
    run(b"\xff\xfe{\"global\":{}}", "bad utf-8".into(), &mut opened);
    assert!(
        panics.is_empty(),
        "{} panics of {cases} cases:\n{}",
        panics.len(),
        panics.join("\n")
    );
    eprintln!("fuzz: {cases} cases, {opened} opened, 0 panics");
    assert!(cases > 3000, "{cases}");
}

/// Messages for the malformed cases named in F-11.
#[test]
fn malformed_meta_messages() {
    let cases: &[(&str, &str)] = &[
        (
            r#"{"global": {"core:sample_rate": 1}}"#,
            "core:datatype is missing",
        ),
        (
            r#"{"global": {"core:datatype": 5, "core:sample_rate": 1}}"#,
            "must be a string",
        ),
        (
            r#"{"global": {"core:datatype": "cf128_le", "core:sample_rate": 1}}"#,
            "unknown sample type",
        ),
        (
            r#"{"global": {"core:datatype": "cf32_le"}}"#,
            "core:sample_rate is missing",
        ),
        (
            r#"{"global": {"core:datatype": "cf32_le", "core:sample_rate": 0}}"#,
            "positive",
        ),
        (
            r#"{"global": {"core:datatype": "cf32_le", "core:sample_rate": 1}, "captures": {}}"#,
            "must be an array",
        ),
        (
            r#"{"global": {"core:datatype": "cf32_le", "core:sample_rate": 1}, "annotations": [1]}"#,
            "annotations[0]",
        ),
        (
            r#"{"global": {"core:datatype": "cf32_le", "core:sample_rate": 1}, "captures": [{"core:sample_start": -1}]}"#,
            "non-negative integer",
        ),
        (
            r#"{"global": {"core:datatype": "cf32_le", "core:sample_rate": 1}, "captures": [{"core:sample_start": 1.5}]}"#,
            "non-negative integer",
        ),
        (
            r#"{"global": {"core:datatype": "cf32_le", "core:sample_rate": 1}, "captures": [{"core:frequency": "x"}]}"#,
            "must be a number",
        ),
        (r#"{"global": []}"#, "global"),
    ];
    for (t, want) in cases {
        let e = Meta::parse(t).unwrap_err().to_string();
        assert!(e.contains(want), "{t}: {e}");
    }
    // Accepted with notes: no version, unknown major version, no captures.
    let m =
        Meta::parse(r#"{"global": {"core:datatype": "cf32_le", "core:sample_rate": 1}}"#).unwrap();
    assert!(
        m.notes.iter().any(|n| n.contains("core:version")),
        "{:?}",
        m.notes
    );
    assert!(
        m.notes.iter().any(|n| n.contains("captures")),
        "{:?}",
        m.notes
    );
    let m = Meta::parse(r#"{"global": {"core:datatype": "cf32_le", "core:sample_rate": 1, "core:version": "2.0.0"}, "captures": []}"#).unwrap();
    assert!(m.notes.iter().any(|n| n.contains("2.0.0")), "{:?}", m.notes);
    // Spec versions 1.0.0 and 1.2.0: no notes.
    for v in ["1.0.0", "1.2.0", "1.2.5"] {
        let m = Meta::parse(&meta_text(
            "cf32_le",
            1.0,
            json!({"core:version": v}),
            json!([]),
            json!([]),
        ))
        .unwrap();
        assert!(m.notes.is_empty(), "{v}: {:?}", m.notes);
    }
    // Integer written as float (`1000.0`) is accepted for integer fields.
    let m = Meta::parse(&meta_text(
        "cf32_le",
        1.0,
        json!({"core:num_channels": 2.0}),
        json!([{"core:sample_start": 0.0}]),
        json!([]),
    ))
    .unwrap();
    assert_eq!(m.num_channels, 2);
}

// ---------------------------------------------------------------------------------------------
// Annotations.

/// Edge values in annotations: extreme sample positions and counts, extreme / one-sided /
/// inverted frequency edges, odd labels, many annotations — the info text never panics and
/// the list is capped.
#[test]
fn annotation_edge_values() {
    let d = tmp("ann");
    let anns = json!([
        {"core:sample_start": u64::MAX, "core:sample_count": u64::MAX, "core:label": "max"},
        {"core:sample_start": 0, "core:sample_count": 0},
        {"core:sample_start": 3},
        {"core:sample_start": 1, "core:freq_lower_edge": -1e308, "core:freq_upper_edge": 1e308},
        {"core:sample_start": 2, "core:freq_lower_edge": 8428.2e6},
        {"core:sample_start": 2, "core:freq_lower_edge": 8428.3e6, "core:freq_upper_edge": 8428.1e6},
        {"core:sample_start": 4, "core:label": "multi\nline \"quoted\" ✓", "core:comment": ""},
        {"core:sample_start": 5, "core:label": 42, "core:comment": {"x": 1}},
        {"core:sample_start": 6, "core:freq_lower_edge": 8428190000.25, "core:freq_upper_edge": 8428190000.75}
    ]);
    let m = write_pair(
        &d,
        "a",
        &meta_text(
            "cf32_le",
            2e6,
            json!({}),
            json!([{"core:sample_start": 0, "core:frequency": 8428.19e6}]),
            anns,
        ),
        &[0u8; 80],
    );
    let r = Recording::open(&m, 0).unwrap();
    assert_eq!(r.meta.annotations.len(), 9);
    // Sorted by start.
    assert!(
        r.meta
            .annotations
            .windows(2)
            .all(|w| w[0].sample_start <= w[1].sample_start)
    );
    let texts: Vec<String> = r
        .meta
        .annotations
        .iter()
        .map(|a| r.annotation_text(a))
        .collect();
    let all = texts.join("\n");
    assert!(all.contains("\"max\""), "{all}");
    assert!(all.contains("from 0.000002 s"), "{all}");
    // Band relative to the centre.
    assert!(all.contains("0.25 … 0.75 Hz from the centre"), "{all}");
    assert!(all.contains("110000 … -90000 Hz from the centre"), "{all}");
    let info = r.info_lines(3);
    assert!(
        info.iter().any(|(k, v)| k == "Annotations" && v == "9"),
        "{info:?}"
    );
    assert!(info.iter().any(|(_, v)| v == "… 6 more"), "{info:?}");
    // Many annotations (100 000) open quickly and list capped.
    let many: Vec<Value> = (0..100_000u64)
        .map(|i| json!({"core:sample_start": (i * 7919) % 20, "core:sample_count": 1, "core:label": format!("a{i}")}))
        .collect();
    let m = write_pair(
        &d,
        "many",
        &meta_text(
            "cf32_le",
            2e6,
            json!({}),
            json!([{"core:sample_start": 0}]),
            Value::Array(many),
        ),
        &[0u8; 160],
    );
    let t0 = std::time::Instant::now();
    let r = Recording::open(&m, 0).unwrap();
    let info = r.info_lines(50);
    assert!(t0.elapsed().as_secs_f64() < 10.0);
    assert_eq!(
        info.iter()
            .filter(|(k, _)| k.starts_with("Annotation "))
            .count(),
        50
    );
    // Negative / fractional / non-numeric annotation positions no longer fail the file
    // (F-11): they are repaired or the annotation is dropped, with a note. (Before: errors.)
    for (bad, kept) in [(json!(-1), true), (json!(0.5), true), (json!("3"), false)] {
        let m = write_pair(
            &d,
            "neg",
            &meta_text(
                "cf32_le",
                1.0,
                json!({}),
                json!([]),
                json!([{"core:sample_start": bad}]),
            ),
            &[0u8; 8],
        );
        let r = Recording::open(&m, 0).unwrap_or_else(|e| panic!("{bad}: {e}"));
        assert_eq!(r.meta.annotations.len(), usize::from(kept), "{bad}");
        assert!(
            r.meta.notes.iter().any(|n| n.starts_with("annotation 1: ")),
            "{bad}: {:?}",
            r.meta.notes
        );
    }
}

/// Extension keys of `global` and of the first capture are listed; `sa:meta` is kept as the
/// document metadata, not as an extension.
#[test]
fn extension_keys_and_sa_meta() {
    let d = tmp("ext");
    let m = write_pair(
        &d,
        "e",
        &meta_text(
            "ri8",
            1000.0,
            json!({"vrt:rx_gain": 60, "tracker:doppler": [1.5, 2], "sa:meta": {"op": {"name": "shift", "params": {"hz": -5}}}, "core:unknown_future": 1}),
            json!([{"core:sample_start": 0, "vrt:frac_frequency": 0.25}]),
            json!([]),
        ),
        &[0u8; 4],
    );
    let r = Recording::open(&m, 0).unwrap();
    let ext = r.extension_lines();
    assert!(
        ext.contains(&("vrt:rx_gain".into(), "60".into())),
        "{ext:?}"
    );
    assert!(
        ext.contains(&("tracker:doppler".into(), "[1.5,2]".into())),
        "{ext:?}"
    );
    assert!(
        ext.contains(&("captures[0] vrt:frac_frequency".into(), "0.25".into())),
        "{ext:?}"
    );
    assert!(!ext.iter().any(|(k, _)| k == "sa:meta"), "{ext:?}");
    let sa = r.meta.sa_meta.as_deref().unwrap();
    let v: Value = serde_json::from_str(sa).unwrap();
    assert_eq!(v["op"]["name"], "shift");
}

// ---------------------------------------------------------------------------------------------
// Writing.

/// `write_sigmf` → `Recording::open`: bit-exact samples (cf32_le / rf32_le), rate (also
/// fractional), version 1.2.0, recorder, centre frequency, date, description, `sa:meta`
/// declared as an extension namespace.
#[test]
fn write_read_round_trip() {
    let d = tmp("write");
    let iq: Vec<Complex32> = (0..1000)
        .map(|k| Complex32::new((k as f32 * 0.01).sin(), -(k as f32 * 0.013).cos() * 0.5))
        .collect();
    let real: Vec<f32> = (0..777)
        .map(|k| ((k * 37) % 101) as f32 / 50.0 - 1.0)
        .collect();
    let sa_meta = r#"{"writer":"t","op":{"name":"copy","params":{"a":1}},"params":{}}"#;
    for (name, samples, sr) in [
        ("iq", Samples::from(iq), 48_000.123_456),
        ("re", Samples::from(real), 11_025.0),
    ] {
        let out = d.join(name);
        let opts = WriteOptions {
            frequency: Some(8428.19e6),
            datetime: Some("2026-05-26T12:08:46Z"),
            description: Some("round trip ✓"),
            sa_meta: Some(sa_meta),
        };
        let mp = sigmf::write_sigmf(&out, &samples, sr, &opts).unwrap();
        assert_eq!(mp, d.join(format!("{name}.sigmf-meta")));
        let r = Recording::open(&mp, 0).unwrap();
        let complex = matches!(samples, Samples::Complex(_));
        assert_eq!(
            r.meta.datatype.name(),
            if complex { "cf32_le" } else { "rf32_le" }
        );
        assert_eq!(r.meta.sample_rate, sr);
        assert_eq!(r.meta.version.as_deref(), Some("1.2.0"));
        assert_eq!(r.meta.recorder.as_deref(), Some("Signals Analyzer"));
        assert_eq!(r.meta.centre_frequency(), Some(8428.19e6));
        assert_eq!(r.meta.description.as_deref(), Some("round trip ✓"));
        assert_eq!(
            r.meta.captures[0].datetime.as_deref(),
            Some("2026-05-26T12:08:46Z")
        );
        assert!(r.meta.notes.is_empty(), "{:?}", r.meta.notes);
        let back: Value = serde_json::from_str(r.meta.sa_meta.as_deref().unwrap()).unwrap();
        assert_eq!(back, serde_json::from_str::<Value>(sa_meta).unwrap());
        let raw: Value = serde_json::from_str(&std::fs::read_to_string(&mp).unwrap()).unwrap();
        let exts = raw["global"]["core:extensions"].as_array().unwrap();
        assert!(exts.iter().any(|e| e["name"] == "sa"), "{raw}");
        assert_eq!(
            r.read_signal(0).unwrap().samples,
            samples,
            "{name}: not bit-exact"
        );
    }
    // Output names: a SigMF extension is replaced, anything else gets the extensions appended.
    for (given, want) in [
        ("x.sigmf-meta", "x"),
        ("x.sigmf-data", "x"),
        ("x.sigmf", "x"),
        ("rec_2.00Msps", "rec_2.00Msps"),
        ("y.wav", "y.wav"),
    ] {
        let (m, dd) = sigmf::output_paths(&d.join(given));
        assert_eq!(m, d.join(format!("{want}.sigmf-meta")), "{given}");
        assert_eq!(dd, d.join(format!("{want}.sigmf-data")), "{given}");
    }
    // Invalid rate refused before anything is written; invalid sa_meta / NaN frequency dropped.
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let p = d.join(format!("bad{bad}"));
        assert!(
            sigmf::write_sigmf(
                &p,
                &Samples::from(vec![0f32; 4]),
                bad,
                &WriteOptions::default()
            )
            .is_err()
        );
        assert!(!sigmf::output_paths(&p).0.exists(), "{bad}: meta written");
    }
    let opts = WriteOptions {
        frequency: Some(f64::NAN),
        sa_meta: Some("not json"),
        ..Default::default()
    };
    let mp = sigmf::write_sigmf(
        &d.join("odd"),
        &Samples::from(vec![0.5f32; 4]),
        8000.0,
        &opts,
    )
    .unwrap();
    let r = Recording::open(&mp, 0).unwrap();
    assert_eq!(r.meta.centre_frequency(), None);
    assert_eq!(r.meta.sa_meta, None);
    // Empty signal round-trips as an empty recording.
    let mp = sigmf::write_sigmf(
        &d.join("empty"),
        &Samples::from(Vec::<f32>::new()),
        8000.0,
        &WriteOptions::default(),
    )
    .unwrap();
    let r = Recording::open(&mp, 0).unwrap();
    assert_eq!(r.frames(), 0);
    assert_eq!(r.read_signal(0).unwrap().samples.len(), 0);
}

/// Reading never modifies the source files (G-2): pair, NCD and archive.
#[test]
fn source_files_unchanged() {
    let d = tmp("unchanged");
    let (_, _, members) = archive_sources(&d, "rec");
    let mut files: Vec<PathBuf> = members.iter().map(|m| d.join(m)).collect();
    let ar = d.join("u.sigmf");
    let m: Vec<&str> = members.iter().map(String::as_str).collect();
    if make_tar(&d, &ar, "ustar", &m).is_some() {
        files.push(ar.clone());
    }
    let before: Vec<_> = files
        .iter()
        .map(|f| {
            (
                file_hash(f),
                std::fs::metadata(f).unwrap().modified().unwrap(),
            )
        })
        .collect();
    for f in &files {
        if sigmf::is_sigmf(f) {
            for i in 0..2 {
                if let Ok(r) = Recording::open(f, i) {
                    for c in 0..r.meta.num_channels {
                        r.read_signal(c).unwrap();
                    }
                }
            }
            let _ = FileProbe::probe(f);
        }
    }
    let after: Vec<_> = files
        .iter()
        .map(|f| {
            (
                file_hash(f),
                std::fs::metadata(f).unwrap().modified().unwrap(),
            )
        })
        .collect();
    assert_eq!(before, after);
}

/// Edge sizes: an empty data file is a recording of 0 samples; a data size that is not a
/// whole number of samples is refused with the size in the message.
#[test]
fn empty_and_odd_sized_data() {
    let d = tmp("sizes");
    let m = write_pair(
        &d,
        "z",
        &meta_text("cf64_be", 1e8, json!({}), json!([]), json!([])),
        &[],
    );
    let r = Recording::open(&m, 0).unwrap();
    assert_eq!(r.frames(), 0);
    assert_eq!(r.duration_secs(), 0.0);
    assert_eq!(r.read_signal(0).unwrap().samples.len(), 0);
    let p = FileProbe::probe(&m).unwrap();
    assert!(matches!(p.kind, ProbeKind::Sigmf(_)));
    for len in [1usize, 15, 17] {
        let m = write_pair(
            &d,
            &format!("o{len}"),
            &meta_text("cf64_be", 1e8, json!({}), json!([]), json!([])),
            &vec![0u8; len],
        );
        let e = Recording::open(&m, 0).unwrap_err().to_string();
        assert!(
            e.contains(&format!("data size {len} bytes")) && e.contains("16"),
            "{e}"
        );
        // The .sigmf-data with broken metadata still probes as data (explorer), the meta not.
        let p = FileProbe::probe(&d.join(format!("o{len}.sigmf-data"))).unwrap();
        assert!(matches!(p.kind, ProbeKind::Data { .. }));
        assert!(
            p.note.as_deref().unwrap_or("").contains("read as data"),
            "{:?}",
            p.note
        );
        assert!(FileProbe::probe(&m).is_err());
    }
    // Extreme rates.
    for sr in [1e-3, 8000.0, 100e6, 20e9] {
        let m = write_pair(
            &d,
            "sr",
            &meta_text("ri16_le", sr, json!({}), json!([]), json!([])),
            &[0u8; 20],
        );
        let r = Recording::open(&m, 0).unwrap();
        assert_eq!(r.read_signal(0).unwrap().info.sample_rate, sr);
        assert!((r.duration_secs() - 10.0 / sr).abs() < 1e-9 * (10.0 / sr));
    }
}
