//! F-12 tester suite (GitHub issue #19): which files `FileProbe` calls "Not a sound file" /
//! "Damaged WAV header" and which open without Use options. Edge cases: text, empty, tiny
//! and random-binary files; truncated RIFF and RIFF with a bad `fmt `; AVI; a valid WAV under
//! a raw extension; sidecars (also broken); file names with the type and / or the rate;
//! SigMF. All files are generated in a temp dir.

use std::path::{Path, PathBuf};

use sa_core::{Complex32, Samples};
use sa_io::{
    FileProbe, GuessSource, ProbeKind, RawFormat, ReadPlan, SampleType, WavSampleFormat,
    read_strided, write_sidecar, write_wav_file,
};

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-f12t-io-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn write(d: &Path, name: &str, bytes: &[u8]) -> PathBuf {
    let p = d.join(name);
    std::fs::write(&p, bytes).unwrap();
    p
}

fn probe(p: &Path) -> FileProbe {
    FileProbe::probe(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

/// A valid 16-bit mono WAV, 11025 Hz, 100 frames (44-byte header).
fn wav_bytes(d: &Path) -> Vec<u8> {
    let p = d.join("tmp-src.wav");
    write_wav_file(
        &p,
        &Samples::Real(vec![0.25f32; 100].into()),
        11_025.0,
        WavSampleFormat::Pcm16,
    )
    .unwrap();
    let b = std::fs::read(&p).unwrap();
    std::fs::remove_file(&p).unwrap();
    b
}

/// Deterministic pseudo-random bytes (xorshift), never starting with "RIFF".
fn random_bytes(n: usize) -> Vec<u8> {
    let mut s: u32 = 0x9e37_79b9;
    let mut v: Vec<u8> = (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s >> 24) as u8
        })
        .collect();
    if v.len() >= 4 && &v[..4] == b"RIFF" {
        v[0] = 0;
    }
    v
}

/// Checks shared by every "not a sound file" probe: SA's info lines, the guess for the
/// preview, a note, and no panic in the descriptions.
fn assert_not_sound(pr: &FileProbe, label: &str) {
    let name = pr.path.display().to_string();
    assert!(!pr.format_confirmed(), "{name}: confirmed");
    assert!(!pr.opens_by_header(), "{name}");
    assert!(!pr.is_wav(), "{name}");
    assert_eq!(pr.not_sound_label(), Some(label), "{name}");
    let lines = pr.express_lines();
    assert_eq!(lines[0], label, "{name}: {lines:?}");
    assert_eq!(lines[1], format!("Data size = {}", pr.file_len), "{name}");
    assert!(lines[2].starts_with("Preview guess: "), "{name}: {lines:?}");
    let fl = pr.format_line();
    assert!(fl.starts_with(label), "{name}: {fl}");
    assert!(fl.contains("preview guess"), "{name}: {fl}");
    assert!(
        pr.note
            .as_deref()
            .is_some_and(|n| n.contains("set / use options")),
        "{name}: {:?}",
        pr.note
    );
    // The guess still exists for the preview.
    assert!(pr.default_format().is_some(), "{name}");
    assert!(matches!(
        pr.kind,
        ProbeKind::Data {
            confirmed: false,
            ..
        }
    ));
}

fn damaged(pr: &FileProbe) -> bool {
    matches!(
        pr.kind,
        ProbeKind::Data {
            damaged_wav: true,
            ..
        }
    )
}

#[test]
fn text_empty_tiny_and_random_files_are_not_sound_files() {
    let d = dir("kinds");
    let text = write(&d, "notes.txt", b"line one\nline two\n");
    let empty = write(&d, "empty.txt", b"");
    let empty_noext = write(&d, "empty", b"");
    let tiny1 = write(&d, "one", b"x");
    let tiny43 = write(&d, "tiny.log", &[7u8; 43]);
    let rnd = write(&d, "blob.xyz", &random_bytes(4096));
    let rnd_noext = write(&d, "blob", &random_bytes(1001));
    // "RIF" (shorter than the signature) is not a RIFF.
    let rif = write(&d, "rif.wav", b"RIF");
    for p in [
        &text,
        &empty,
        &empty_noext,
        &tiny1,
        &tiny43,
        &rnd,
        &rnd_noext,
        &rif,
    ] {
        let pr = probe(p);
        assert_not_sound(&pr, "Not a sound file");
        assert!(!damaged(&pr), "{}", p.display());
        assert_eq!(pr.file_len, std::fs::metadata(p).unwrap().len());
        // SA's default guess (i16, 8000 Hz) and its source.
        let ProbeKind::Data {
            guess,
            type_source,
            rate_source,
            ..
        } = pr.kind
        else {
            unreachable!()
        };
        assert_eq!(guess, RawFormat::default(), "{}", p.display());
        assert_eq!(
            (type_source, rate_source),
            (GuessSource::Default, GuessSource::Default)
        );
    }
    // The preview guess of an empty / one-byte file reads nothing, without an error.
    for p in [&empty, &tiny1] {
        let pr = probe(p);
        let r = read_strided(
            p,
            &pr.default_format().unwrap(),
            &ReadPlan::default(),
            &|| false,
        )
        .unwrap();
        assert_eq!(r.total_frames, 0);
        assert!(r.chunks.is_empty());
    }
    // A 4097-byte random file previews 2048 i16 frames (the odd byte is ignored).
    let odd = write(&d, "odd.xyz", &random_bytes(4097));
    let pr = probe(&odd);
    let r = read_strided(
        &odd,
        &pr.default_format().unwrap(),
        &ReadPlan::default(),
        &|| false,
    )
    .unwrap();
    assert_eq!(r.total_frames, 2048);
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn random_binary_with_a_raw_extension_is_confirmed() {
    let d = dir("rawext");
    let bytes = random_bytes(512);
    for ext in [
        "raw",
        "iq",
        "bin",
        "dat",
        "pcm",
        "cf32",
        "cs16",
        "cs8",
        "cu8",
        "sigmf-data",
        // Extensions are case-insensitive.
        "RAW",
        "Cs16",
    ] {
        let p = write(&d, &format!("rec.{ext}"), &bytes);
        let pr = probe(&p);
        assert!(pr.format_confirmed(), ".{ext}");
        assert_eq!(pr.not_sound_label(), None, ".{ext}");
        assert_eq!(pr.express_lines()[0], "Data (no WAV header)", ".{ext}");
        assert!(!pr.format_line().contains("Not a sound file"), ".{ext}");
    }
    // The I/Q kind of an SDR extension is in the guess.
    let p = d.join("rec.cu8");
    let g = probe(&p).default_format().unwrap();
    assert_eq!((g.sample_type, g.interleaved_iq), (SampleType::U8, true));
    // An empty file with a raw extension is still confirmed (0 samples, no question).
    let p = write(&d, "empty.raw", b"");
    assert!(probe(&p).format_confirmed());
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn truncated_and_bad_fmt_riff_is_a_damaged_wav_header() {
    let d = dir("damaged");
    let good = wav_bytes(&d);
    assert_eq!(good.len(), 44 + 200);
    let mut cases: Vec<(&str, Vec<u8>)> = vec![
        // Header only: "RIFF....WAVE" and nothing else (no fmt, no data).
        ("hdr12", good[..12].to_vec()),
        // Cut inside the fmt chunk (fmt shorter than 16 bytes, no data chunk).
        ("cut30", good[..30].to_vec()),
        // fmt complete, cut before the data chunk.
        ("cut36", good[..36].to_vec()),
    ];
    let mut set = |name: &'static str, off: usize, val: &[u8]| {
        let mut b = good.clone();
        b[off..off + val.len()].copy_from_slice(val);
        cases.push((name, b));
    };
    // fmt fields: channels @22, sample rate @24, block align @32.
    set("ch0", 22, &0u16.to_le_bytes());
    set("sr0", 24, &0u32.to_le_bytes());
    set("ba0", 32, &0u16.to_le_bytes());
    set("ba3", 32, &3u16.to_le_bytes());
    // fmt chunk declared 8 bytes long (too short).
    set("fmt8", 16, &8u32.to_le_bytes());
    // The fmt id itself is garbled: no fmt chunk at all.
    set("nofmt", 12, b"fmX ");
    for (name, bytes) in &cases {
        for ext in ["wav", "raw", "cs16", "txt"] {
            let p = write(&d, &format!("{name}.{ext}"), bytes);
            let pr = probe(&p);
            assert_not_sound(&pr, "Damaged WAV header");
            assert!(damaged(&pr), "{name}.{ext}");
            assert!(
                pr.note
                    .as_deref()
                    .unwrap()
                    .starts_with("Damaged WAV header"),
                "{name}.{ext}: {:?}",
                pr.note
            );
        }
    }
    // A Save As sidecar does not confirm a damaged header either.
    let p = d.join("ch0.txt");
    write_sidecar(
        &p,
        &RawFormat {
            sample_type: SampleType::F32,
            sample_rate: 12_000.0,
            ..RawFormat::default()
        },
    )
    .unwrap();
    let pr = probe(&p);
    assert!(!pr.format_confirmed());
    assert_eq!(pr.not_sound_label(), Some("Damaged WAV header"));
    // A data chunk shorter than declared is a truncated WAV, not a damaged header: it opens.
    let p = write(&d, "short_data.wav", &good[..100]);
    let pr = probe(&p);
    assert!(pr.is_wav() && pr.format_confirmed(), "{:?}", pr.kind);
    assert!(
        pr.format_line().contains("truncated"),
        "{}",
        pr.format_line()
    );
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn riff_of_another_type_is_not_a_sound_file() {
    let d = dir("avi");
    let avi = b"RIFF\x1c\x00\x00\x00AVI LIST\x04\x00\x00\x00hdrlJUNK\x04\x00\x00\x00abcd";
    for (name, bytes) in [
        ("clip.avi", &avi[..]),
        ("clip.wav", &avi[..]),
        ("clip.raw", &avi[..]),
        (
            "song.mid",
            &b"RIFF\x0c\x00\x00\x00RMIDdata\x00\x00\x00\x00"[..],
        ),
        (
            "pic.webp",
            &b"RIFF\x0c\x00\x00\x00WEBPVP8 \x00\x00\x00\x00"[..],
        ),
        // "RIFF" signature only, too short for a type.
        ("sig.wav", &b"RIFF"[..]),
        ("sig8.wav", &b"RIFF\x00\x00\x00\x00"[..]),
    ] {
        let p = write(&d, name, bytes);
        let pr = probe(&p);
        assert_not_sound(&pr, "Not a sound file");
        assert!(
            !damaged(&pr),
            "{name}: a RIFF of another type is not 'damaged'"
        );
    }
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn valid_wav_opens_by_its_header_under_any_extension() {
    let d = dir("wav");
    let good = wav_bytes(&d);
    for name in [
        "ok.wav", "ok.raw", "ok.cs16", "ok.txt", "ok", "ok.cf32", "ok.RAW",
    ] {
        let p = write(&d, name, &good);
        let pr = probe(&p);
        assert!(pr.is_wav(), "{name}: {:?}", pr.kind);
        assert!(pr.format_confirmed(), "{name}");
        assert!(pr.opens_by_header(), "{name}");
        assert_eq!(pr.not_sound_label(), None, "{name}");
        assert_eq!(pr.express_lines()[0], "Wave tag = 1", "{name}");
        let f = pr.default_format().unwrap();
        assert_eq!((f.data_start, f.sample_rate), (44, 11_025.0), "{name}");
        // forced_data_format describes the header, not a byte-0 guess.
        let (ff, wav) = sa_io::forced_data_format(&p).unwrap();
        assert!(wav, "{name}");
        assert_eq!(ff.data_start, 44, "{name}");
    }
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn sidecar_described_files_are_confirmed_and_broken_sidecars_are_not() {
    let d = dir("sidecar");
    let fmt = RawFormat {
        sample_type: SampleType::I16,
        interleaved_iq: true,
        sample_rate: 250_000.0,
        endianness: sa_io::Endianness::Big,
        ..RawFormat::default()
    };
    for name in ["export.txt", "export", "export.dump", "export.mp4"] {
        let p = write(&d, name, &random_bytes(808));
        write_sidecar(&p, &fmt).unwrap();
        let pr = probe(&p);
        assert!(pr.format_confirmed(), "{name}");
        assert_eq!(pr.not_sound_label(), None, "{name}");
        assert_eq!(pr.default_format(), Some(fmt), "{name}");
        let ProbeKind::Data {
            type_source,
            rate_source,
            ..
        } = pr.kind
        else {
            panic!("{name}: {:?}", pr.kind)
        };
        assert_eq!(
            (type_source, rate_source),
            (GuessSource::Sidecar, GuessSource::Sidecar)
        );
        assert!(pr.note.as_deref().unwrap().contains("sidecar"), "{name}");
        let lines = pr.express_lines();
        assert_eq!(lines[0], "Data (no WAV header)");
        assert!(lines[1].contains("(sidecar)"), "{lines:?}");
    }
    // A sidecar that is not valid JSON is ignored: the file is not a sound file again.
    let p = write(&d, "bad.txt", &random_bytes(64));
    let sc = sa_io::sidecar_path(&p);
    std::fs::write(&sc, b"{ this is not json").unwrap();
    let pr = probe(&p);
    assert_not_sound(&pr, "Not a sound file");
    // An empty sidecar too.
    std::fs::write(&sc, b"").unwrap();
    assert!(!probe(&p).format_confirmed());
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn file_name_needs_both_the_type_and_the_rate() {
    let d = dir("names");
    let bytes = random_bytes(256);
    // (name, confirmed, rate from the name)
    let cases: &[(&str, bool, Option<f64>)] = &[
        // Type from the extension (sample-type names) + rate from the name.
        ("rec_48000SPS.f32", true, Some(48_000.0)),
        ("rec_2.4Msps.i16", true, Some(2.4e6)),
        ("rec_250ksps.u8", true, Some(250_000.0)),
        // gqrx: type (fc) and rate from the name, whatever the extension.
        (
            "gqrx_20250101_120000_145000000_2400000_fc.txt",
            true,
            Some(2.4e6),
        ),
        (
            "gqrx_20250101_120000_145000000_2400000_fc",
            true,
            Some(2.4e6),
        ),
        // Type only.
        ("rec.f32", false, None),
        ("rec_14485kHz.i16", false, None),
        // Rate only.
        ("rec_48000SPS.txt", false, Some(48_000.0)),
        ("rec_48000SPS", false, Some(48_000.0)),
        // A centre frequency is not a rate.
        ("rec_10845000HZ.txt", false, None),
        // gqrx-like name without the fc field: not a gqrx name, nothing known.
        ("gqrx_20250101_120000_145000000_2400000.log", false, None),
    ];
    for (name, confirmed, rate) in cases {
        let p = write(&d, name, &bytes);
        let pr = probe(&p);
        assert_eq!(pr.format_confirmed(), *confirmed, "{name}: {:?}", pr.kind);
        if *confirmed {
            assert_eq!(pr.not_sound_label(), None, "{name}");
            assert!(pr.note.as_deref().unwrap().contains("file name"), "{name}");
        } else {
            assert_not_sound(&pr, "Not a sound file");
        }
        if let Some(r) = rate {
            assert_eq!(pr.default_format().unwrap().sample_rate, *r, "{name}");
        }
    }
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn sigmf_opens_by_its_metadata() {
    let d = dir("sigmf");
    let x: Vec<Complex32> = (0..64).map(|i| Complex32::new(i as f32, 0.0)).collect();
    let meta = sa_io::sigmf::write_sigmf(
        &d.join("rec.sigmf-meta"),
        &Samples::Complex(x.into()),
        96_000.0,
        &Default::default(),
    )
    .unwrap();
    let data = d.join("rec.sigmf-data");
    for p in [&meta, &data] {
        let pr = probe(p);
        assert!(matches!(pr.kind, ProbeKind::Sigmf(_)), "{}", p.display());
        assert!(pr.format_confirmed() && pr.opens_by_header());
        assert_eq!(pr.not_sound_label(), None);
        assert_eq!(pr.default_format().unwrap().sample_rate, 96_000.0);
        assert_eq!(pr.data_path(), data.as_path());
    }
    // Broken metadata: the .sigmf-data is still a raw extension (confirmed data with a note).
    std::fs::write(&meta, b"{ not json").unwrap();
    let pr = probe(&data);
    assert!(matches!(pr.kind, ProbeKind::Data { .. }));
    assert!(pr.format_confirmed());
    assert!(pr.note.is_some());
    // The metadata itself is an error, never a sound file guess.
    assert!(FileProbe::probe(&meta).is_err());
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn probing_never_modifies_the_file() {
    let d = dir("ro");
    let good = wav_bytes(&d);
    let files = [
        write(&d, "notes.txt", b"text"),
        write(&d, "cut.wav", &good[..30]),
        write(&d, "ok.raw", &good),
        write(&d, "blob.xyz", &random_bytes(300)),
    ];
    for p in &files {
        let before = std::fs::read(p).unwrap();
        let mtime = std::fs::metadata(p).unwrap().modified().unwrap();
        let _ = FileProbe::probe(p);
        let _ = sa_io::forced_data_format(p);
        assert_eq!(std::fs::read(p).unwrap(), before, "{}", p.display());
        assert_eq!(std::fs::metadata(p).unwrap().modified().unwrap(), mtime);
        // No sidecar was created.
        assert!(!sa_io::sidecar_path(p).exists(), "{}", p.display());
    }
    let _ = std::fs::remove_dir_all(&d);
}
