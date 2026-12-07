//! U-7 tester suite, CLI: `sa info --start --duration` reports the statistics of exactly the
//! samples of the segment (compared with the statistics of the same slice of a full read, for
//! a 3-channel WAV, big-endian cs16 raw, a fractional-rate WAV and a 2-channel complex SigMF
//! with headers between captures); seconds map to the nearest frame; `--duration` alone, a
//! duration past the end; and the error cases (past the end, exactly at the end, negative,
//! zero, NaN / infinite, not a number, an undecodable codec) fail cleanly without a panic.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use sa_core::{Complex32, Samples};
use sa_io::sigmf::{self, Recording};
use sa_io::{ChannelSelection, RawFile, RawFormat, SampleType, WavFile};

fn sa(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_sa"))
        .args(args)
        .stdin(std::process::Stdio::null())
        .output()
        .expect("failed to run sa")
}

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-u7-tcli-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn ok(o: &Output) -> String {
    assert!(
        o.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    String::from_utf8_lossy(&o.stdout).into_owned()
}

/// Fails, with a message on stderr and no panic.
fn fails(o: &Output, what: &str) -> String {
    let e = String::from_utf8_lossy(&o.stderr).into_owned();
    assert!(
        !o.status.success(),
        "{what} must fail; stdout {}",
        String::from_utf8_lossy(&o.stdout)
    );
    assert!(!e.contains("panicked"), "{what}: panic: {e}");
    assert!(!e.trim().is_empty(), "{what}: no message");
    e
}

/// Deterministic values in [-1, 1).
fn noise(n: usize, seed: u64) -> Vec<f32> {
    let mut x = seed | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ((x >> 40) as f32 / (1u64 << 24) as f32) * 1.8 - 0.9
        })
        .collect()
}

/// The `peak … RMS …` lines of the "Statistics (segment):" section, as `(peak, rms)` text.
fn stat_lines(text: &str) -> Vec<(String, String)> {
    let sec = text
        .split("Statistics (segment):")
        .nth(1)
        .unwrap_or_else(|| panic!("no segment statistics in\n{text}"));
    sec.lines()
        .filter(|l| l.contains("peak") && l.contains("RMS"))
        .map(|l| {
            let w: Vec<&str> = l.split_whitespace().collect();
            let p = w.iter().position(|x| *x == "peak").unwrap();
            let r = w.iter().position(|x| *x == "RMS").unwrap();
            (w[p + 1].to_string(), w[r + 1].to_string())
        })
        .collect()
}

/// Peak / RMS (6 decimals, as `sa info` prints them) of every component of `x`.
fn want_stats(x: &Samples) -> Vec<(String, String)> {
    x.component_stats()
        .iter()
        .map(|c| (format!("{:.6}", c.peak), format!("{:.6}", c.rms)))
        .collect()
}

fn slice(s: &Samples, a: usize, b: usize) -> Samples {
    match s {
        Samples::Real(v) => Samples::Real(v[a..b].to_vec().into()),
        Samples::Complex(v) => Samples::Complex(v[a..b].to_vec().into()),
    }
}

/// A 3-channel 16-bit WAV: the statistics of every channel are those of the slice, and they
/// differ from the whole file's (the test would notice a whole-file read).
#[test]
fn info_segment_statistics_wav_three_channels() {
    let d = dir("wav3");
    let frames = 48_000usize;
    let p = d.join("three.wav");
    let v = noise(frames * 3, 7);
    let mut data = Vec::new();
    for (i, &x) in v.iter().enumerate() {
        // Channel 2 is louder after 3 s: a segment before that has a smaller peak.
        let g = if i % 3 == 2 && i / 3 >= 24_000 {
            1.0
        } else {
            0.3
        };
        data.extend(((x * g * 32767.0) as i16).to_le_bytes());
    }
    let mut f = b"RIFF".to_vec();
    f.extend((4 + 24 + 8 + data.len() as u32).to_le_bytes());
    f.extend(b"WAVEfmt ");
    f.extend(16u32.to_le_bytes());
    f.extend(1u16.to_le_bytes()); // PCM
    f.extend(3u16.to_le_bytes());
    f.extend(8000u32.to_le_bytes());
    f.extend((8000u32 * 6).to_le_bytes());
    f.extend(6u16.to_le_bytes());
    f.extend(16u16.to_le_bytes());
    f.extend(b"data");
    f.extend((data.len() as u32).to_le_bytes());
    f.extend(&data);
    std::fs::write(&p, &f).unwrap();
    let wav = WavFile::open(&p).unwrap();
    // Start 0.1251 s → round(1000.8) = 1001; duration 1.5 s → 12 000 frames.
    let t = ok(&sa(&[
        "info",
        s(&p),
        "--start",
        "0.1251",
        "--duration",
        "1.5",
    ]));
    assert!(
        t.contains("Segment samples: 1001 … 13001 (12000 samples"),
        "{t}"
    );
    assert!(t.contains("Segment: 00:00:00.125 + 00:00:01.500"), "{t}");
    assert!(t.contains("File: 48000 samples"), "{t}");
    let mut want = Vec::new();
    for c in 0..3u16 {
        let full = wav.read(ChannelSelection::Single(c)).unwrap();
        want.extend(want_stats(&slice(&full, 1001, 13_001)));
    }
    assert_eq!(stat_lines(&t), want, "{t}");
    let whole = wav.read(ChannelSelection::Single(2)).unwrap();
    assert_ne!(
        want[2],
        want_stats(&whole)[0],
        "the segment must differ from the file"
    );
    // `--duration` alone: from 0; a duration past the end: to the end.
    let t = ok(&sa(&["info", s(&p), "--duration", "0.5"]));
    assert!(t.contains("Segment samples: 0 … 4000 (4000 samples"), "{t}");
    let t = ok(&sa(&[
        "info",
        s(&p),
        "--start",
        "5.9995",
        "--duration",
        "100",
    ]));
    assert!(
        t.contains("Segment samples: 47996 … 48000 (4 samples"),
        "{t}"
    );
    let full = wav.read(ChannelSelection::Single(0)).unwrap();
    assert_eq!(
        stat_lines(&t)[0],
        want_stats(&slice(&full, 47_996, 48_000))[0]
    );
    // The last frame alone.
    let t = ok(&sa(&["info", s(&p), "--start", "5.999875"]));
    assert!(
        t.contains("Segment samples: 47999 … 48000 (1 samples"),
        "{t}"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// Big-endian cs16 raw with a data start: I and Q statistics of the segment.
#[test]
fn info_segment_statistics_raw_cs16_be() {
    let d = dir("raw");
    let frames = 100_003usize;
    let v = noise(frames * 2, 11);
    let mut b = vec![0u8; 5];
    for x in &v {
        b.extend(((x * 32767.0) as i16).to_be_bytes());
    }
    let p = d.join("x.bin");
    std::fs::write(&p, &b).unwrap();
    let args = [
        "--type",
        "cs16",
        "--endian",
        "big",
        "--data-start",
        "5",
        "--raw-sr",
        "1000",
    ];
    let mut a = vec!["info", s(&p), "--start", "33.333", "--duration", "40.001"];
    a.extend(args);
    let t = ok(&sa(&a));
    assert!(
        t.contains("Segment samples: 33333 … 73334 (40001 samples"),
        "{t}"
    );
    let r = RawFile::open(
        &p,
        RawFormat {
            sample_type: SampleType::I16,
            endianness: sa_io::Endianness::Big,
            interleaved_iq: true,
            sample_rate: 1000.0,
            data_start: 5,
            ..RawFormat::default()
        },
    )
    .unwrap();
    let full = r.read_signal().unwrap().samples;
    assert_eq!(
        stat_lines(&t),
        want_stats(&slice(&full, 33_333, 73_334)),
        "{t}"
    );
    assert_eq!(stat_lines(&t).len(), 2, "I and Q");
    let _ = std::fs::remove_dir_all(&d);
}

/// A fractional-rate WAV (`saSR`, as written after Resample): seconds use the exact rate.
#[test]
fn info_segment_fractional_rate() {
    let d = dir("frac");
    let sr = 8061.58;
    let x: Samples = noise(40_000, 3).into();
    let p = d.join("f.wav");
    sa_io::write_wav_file(&p, &x, sr, sa_io::WavSampleFormat::Float32).unwrap();
    assert_eq!(
        WavFile::open(&p).unwrap().format().exact_sample_rate,
        Some(sr)
    );
    let t = ok(&sa(&["info", s(&p), "--start", "1", "--duration", "2"]));
    // round(8061.58) = 8062; round(16123.16) = 16123.
    assert!(
        t.contains("Segment samples: 8062 … 24185 (16123 samples"),
        "{t}"
    );
    assert!(t.contains("Sample rate: 8061.58 Hz"), "{t}");
    assert_eq!(stat_lines(&t), want_stats(&slice(&x, 8062, 24_185)), "{t}");
    let _ = std::fs::remove_dir_all(&d);
}

/// SigMF with two complex channels and headers between captures: both channels' segment
/// statistics; a segment across a capture boundary.
#[test]
fn info_segment_statistics_sigmf_captures() {
    let d = dir("sigmf");
    let meta = d.join("c.sigmf-meta");
    std::fs::write(
        &meta,
        r#"{"global": {"core:datatype": "ci16_le", "core:sample_rate": 1000,
                       "core:num_channels": 2, "core:version": "1.0.0"},
            "captures": [{"core:sample_start": 0, "core:header_bytes": 4},
                         {"core:sample_start": 3000, "core:header_bytes": 6}]}"#,
    )
    .unwrap();
    let frames = 5000usize;
    let v = noise(frames * 4, 19);
    let enc = |r: &[f32]| -> Vec<u8> {
        r.iter()
            .flat_map(|x| ((x * 32767.0) as i16).to_le_bytes())
            .collect()
    };
    let mut b = vec![0xAAu8; 4];
    b.extend(enc(&v[..3000 * 4]));
    b.extend([0xAAu8; 6]);
    b.extend(enc(&v[3000 * 4..]));
    std::fs::write(meta.with_extension(sigmf::DATA_EXT), &b).unwrap();
    let t = ok(&sa(&[
        "info",
        s(&meta),
        "--start",
        "2.5",
        "--duration",
        "1",
    ]));
    assert!(
        t.contains("Segment samples: 2500 … 3500 (1000 samples"),
        "{t}"
    );
    let r = Recording::open(&meta, 0).unwrap();
    let mut want = Vec::new();
    for c in 0..2 {
        let full = r.read_signal(c).unwrap().samples;
        want.extend(want_stats(&slice(&full, 2500, 3500)));
        // Independent check of one value: the oracle of channel c at frame 3000 (after the
        // 6 header bytes).
        let z = full.as_complex().unwrap()[3000];
        let q = |x: f32| f32::from((x * 32767.0) as i16) / 32768.0;
        let k = 3000 * 4 + 2 * c as usize;
        assert_eq!(z, Complex32::new(q(v[k]), q(v[k + 1])));
    }
    assert_eq!(stat_lines(&t), want, "{t}");
    let _ = std::fs::remove_dir_all(&d);
}

/// Error cases of `--start` / `--duration` on info, op and sonogram: a clear message, no
/// panic, no output file.
#[test]
fn segment_errors() {
    let d = dir("err");
    let x: Samples = noise(8000, 1).into();
    let p = d.join("one.wav");
    sa_io::write_wav_file(&p, &x, 8000.0, sa_io::WavSampleFormat::Pcm16).unwrap();
    let ps = s(&p);
    let bad: &[(&[&str], &str)] = &[
        (&["--start", "1"], "after the end"), // exactly at the end (1 s = 8000 frames)
        (&["--start", "1.5"], "after the end"),
        (&["--start", "1e30"], "after the end"),
        (&["--start=-1"], "--start"),
        (&["--start", "NaN"], "--start"),
        (&["--start", "inf"], "--start"),
        (&["--duration", "0"], "--duration"),
        (&["--duration=-2"], "--duration"),
        (&["--duration", "NaN"], "--duration"),
        (&["--duration", "inf"], "--duration"),
        (&["--start", "abc"], "invalid value"),
        (&["--start", "-1"], "error"),
    ];
    for (args, msg) in bad {
        let mut a = vec!["info", ps];
        a.extend(*args);
        let e = fails(&sa(&a), &format!("info {args:?}"));
        assert!(e.contains(msg), "info {args:?}: {e}");
        let out = d.join("o.wav");
        let mut a = vec!["op", "copy", ps, "--t", "0:0.1", "-o", s(&out)];
        a.extend(*args);
        fails(&sa(&a), &format!("op {args:?}"));
        assert!(!out.exists(), "op {args:?} wrote a file");
        let png = d.join("o.png");
        let mut a = vec!["sonogram", ps, "-o", s(&png), "--fft", "64"];
        a.extend(*args);
        fails(&sa(&a), &format!("sonogram {args:?}"));
        assert!(!png.exists(), "sonogram {args:?} wrote a file");
    }
    // A tiny duration is one sample, not an error.
    let t = ok(&sa(&["info", ps, "--start", "0.5", "--duration", "1e-9"]));
    assert!(t.contains("Segment samples: 4000 … 4001 (1 samples"), "{t}");
    // An undecodable codec (µ-law): an error, no panic.
    let mut mu = Vec::new();
    let fmt: Vec<u8> = [7u16.to_le_bytes(), 1u16.to_le_bytes()]
        .concat()
        .into_iter()
        .chain(8000u32.to_le_bytes())
        .chain(8000u32.to_le_bytes())
        .chain(1u16.to_le_bytes())
        .chain(8u16.to_le_bytes())
        .collect();
    mu.extend(b"RIFF");
    mu.extend((4 + 8 + 16 + 8 + 100u32).to_le_bytes());
    mu.extend(b"WAVEfmt ");
    mu.extend(16u32.to_le_bytes());
    mu.extend(&fmt);
    mu.extend(b"data");
    mu.extend(100u32.to_le_bytes());
    mu.extend([0x55u8; 100]);
    let pm = d.join("mu.wav");
    std::fs::write(&pm, &mu).unwrap();
    fails(&sa(&["info", s(&pm), "--start", "0.001"]), "µ-law segment");
    // The source files are untouched.
    assert_eq!(
        WavFile::open(&p)
            .unwrap()
            .read(ChannelSelection::LEFT)
            .unwrap()
            .len(),
        8000
    );
    let _ = std::fs::remove_dir_all(&d);
}
