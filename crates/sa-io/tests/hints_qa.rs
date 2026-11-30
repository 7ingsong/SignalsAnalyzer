//! QA for raw-file detection and SDR file-name hints (F-3, F-9): name styles, extensions,
//! RIFF detection, odd / empty files, malformed names (no panics).

use std::path::{Path, PathBuf};

use proptest::prelude::*;
use sa_io::{
    RawFile, RawFormat, RawHints, SampleType, WavFile, guess_raw_format, has_raw_extension,
    has_riff_header, looks_raw, not_wav_hint, parse_raw_kind,
};

fn h(name: &str) -> RawHints {
    RawHints::from_path(Path::new(name))
}

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-hints-qa-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn sample_rate_tokens() {
    assert_eq!(h("x_48000SPS.cf32").sample_rate, Some(48000.0));
    assert_eq!(h("x_48000sps.cf32").sample_rate, Some(48000.0));
    assert_eq!(h("capture_2.4Msps_100MHz.cu8").sample_rate, Some(2.4e6));
    assert_eq!(h("capture_2.4MSPS_x.cu8").sample_rate, Some(2.4e6));
    assert_eq!(h("rec_250ksps.cs16").sample_rate, Some(250e3));
    assert_eq!(h("rec_250kSPS.cs16").sample_rate, Some(250e3));
}

#[test]
fn centre_frequency_tokens() {
    assert_eq!(h("x_10845000HZ.cf32").center_hz, Some(10_845_000.0));
    assert_eq!(h("x_14485kHz.cf32").center_hz, Some(14_485_000.0));
    assert_eq!(h("x_14485KHZ.cf32").center_hz, Some(14_485_000.0));
    assert_eq!(h("x_100MHz.cf32").center_hz, Some(100e6));
    assert_eq!(h("x_1.2GHz.cf32").center_hz, Some(1.2e9));
    assert_eq!(h("x_7.1MHz_y.cf32").center_hz, Some(7.1e6));
}

/// Rate / frequency token directly followed by the extension: the decimal point must not be
/// mistaken for the extension separator ("2.4Msps.cu8" → 2.4 MS/s, not 4 MS/s).
#[test]
fn fractional_token_followed_by_extension() {
    assert_eq!(h("capture_2.4Msps.cu8").sample_rate, Some(2.4e6));
    assert_eq!(h("capture_14.485MHz.cf32").center_hz, Some(14.485e6));
}

#[test]
fn real_recording_names() {
    let n = "1762883761.528TS_20251111175601_50000SPS_9081000HZ.cf32_2.cf32";
    let x = h(n);
    assert_eq!(x.sample_rate, Some(50000.0));
    assert_eq!(x.center_hz, Some(9_081_000.0));
    assert_eq!(x.sample_type, Some(SampleType::F32));
    assert_eq!(x.interleaved_iq, Some(true));
    let x = h("SDRuno_20251021_071515Z_14485kHz.wav_10845000HZ_48000SPS.cf32");
    assert_eq!(x.sample_rate, Some(48000.0));
    assert_eq!(x.center_hz, Some(10_845_000.0));
    // SDR# / HDSDR (WAV files, only the frequency is hinted).
    let x = h("SDRSharp_20200101_120000Z_14070000Hz_IQ.wav");
    assert_eq!((x.center_hz, x.sample_rate), (Some(14_070_000.0), None));
    let x = h("HDSDR_20200101_120000Z_7100kHz_RF.wav");
    assert_eq!(x.center_hz, Some(7_100_000.0));
    // gqrx.
    let x = h("gqrx_20250101_120000_145000000_2400000_fc.raw");
    assert_eq!(x.center_hz, Some(145e6));
    assert_eq!(x.sample_rate, Some(2.4e6));
    assert_eq!(x.sample_type, Some(SampleType::F32));
    assert_eq!(x.interleaved_iq, Some(true));
    // A full path does not leak directory tokens.
    let x = h("/data/96000SPS_dir/plain.bin");
    assert_eq!(x.sample_rate, None);
    // Date / time tokens alone give nothing.
    assert!(h("rec_20251111_175601.raw").is_empty());
}

#[test]
fn malformed_gqrx_names() {
    // Too few fields / non-numeric fields: no panic, no garbage.
    let x = h("gqrx_20250101_120000.raw");
    assert_eq!((x.center_hz, x.sample_rate), (None, None));
    let x = h("gqrx_a_b_c_d_fc.raw");
    assert_eq!((x.center_hz, x.sample_rate), (None, None));
    let x = h("gqrx_20250101_120000_0_0_fc.raw");
    assert_eq!((x.center_hz, x.sample_rate), (None, None));
}

#[test]
fn extensions() {
    let cases: [(&str, Option<(SampleType, bool)>); 14] = [
        ("a.cf32", Some((SampleType::F32, true))),
        ("a.fc32", Some((SampleType::F32, true))),
        ("a.cf64", Some((SampleType::F64, true))),
        ("a.cs16", Some((SampleType::I16, true))),
        ("a.sc16", Some((SampleType::I16, true))),
        ("a.cs8", Some((SampleType::I8, true))),
        ("a.sc8", Some((SampleType::I8, true))),
        ("a.cu8", Some((SampleType::U8, true))),
        ("a.raw", None),
        ("a.iq", None),
        ("a.bin", None),
        ("a.dat", None),
        ("a.pcm", None),
        ("a.sigmf-data", None),
    ];
    for (name, kind) in cases {
        let p = Path::new(name);
        assert!(has_raw_extension(p), "{name}");
        assert!(looks_raw(p), "{name}");
        let x = RawHints::from_path(p);
        assert_eq!(x.sample_type.zip(x.interleaved_iq), kind, "{name}");
        // Upper-case extensions too.
        let up = name.to_ascii_uppercase();
        assert!(has_raw_extension(Path::new(&up)), "{up}");
    }
    for name in ["a.wav", "a.WAV", "a.mp3", "a", "a.cf32.wav"] {
        assert!(!has_raw_extension(Path::new(name)), "{name}");
    }
    assert_eq!(parse_raw_kind("cu8"), Some((SampleType::U8, true)));
    assert_eq!(parse_raw_kind(" F64 "), Some((SampleType::F64, false)));
    assert_eq!(parse_raw_kind(""), None);
}

#[test]
fn detection_by_header() {
    let d = dir("riff");
    // Unknown extension, no RIFF: not auto-raw (only raw extensions or explicit --raw);
    // opened as WAV, it fails and the error should suggest Open As Data / --raw.
    let noriff = d.join("capture.xyz");
    std::fs::write(&noriff, [1u8; 100]).unwrap();
    assert!(!has_riff_header(&noriff));
    assert!(!looks_raw(&noriff));
    assert!(not_wav_hint(&noriff));
    assert!(WavFile::open(&noriff).is_err());
    // No extension at all, no RIFF: same.
    let noext = d.join("capture");
    std::fs::write(&noext, [1u8; 100]).unwrap();
    assert!(!looks_raw(&noext));
    assert!(not_wav_hint(&noext));
    assert!(WavFile::open(&noext).is_err());
    // RF64 / BW64 headers count as WAV.
    for sig in [b"RIFF", b"RF64", b"BW64"] {
        let p = d.join("hdr.xyz");
        let mut b = sig.to_vec();
        b.extend_from_slice(&[0u8; 40]);
        std::fs::write(&p, b).unwrap();
        assert!(has_riff_header(&p));
        assert!(!looks_raw(&p));
        assert!(!not_wav_hint(&p));
    }
    // A file shorter than 4 bytes / empty: no RIFF, no panic.
    let tiny = d.join("tiny.xyz");
    std::fs::write(&tiny, b"RI").unwrap();
    assert!(!has_riff_header(&tiny));
    assert!(!looks_raw(&tiny));
    assert!(not_wav_hint(&tiny));
    let empty = d.join("empty.xyz");
    std::fs::write(&empty, b"").unwrap();
    assert!(!has_riff_header(&empty));
    // A directory is not raw and gets no hint.
    assert!(!looks_raw(&d));
    assert!(!not_wav_hint(&d));
    // Broken .wav stays a WAV and fails with an error, not a panic.
    let broken = d.join("broken.wav");
    std::fs::write(&broken, [7u8; 64]).unwrap();
    assert!(!looks_raw(&broken));
    assert!(not_wav_hint(&broken));
    assert!(WavFile::open(&broken).is_err());
    let empty_wav = d.join("empty.wav");
    std::fs::write(&empty_wav, b"").unwrap();
    assert!(!looks_raw(&empty_wav));
    assert!(WavFile::open(&empty_wav).is_err());
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn odd_and_empty_raw_files() {
    let d = dir("odd");
    // cf32: 8 bytes per frame. 8*3 + 5 bytes → 3 frames, the partial one ignored.
    let p = d.join("odd_48000SPS.cf32");
    let mut bytes = Vec::new();
    for v in [0.5f32, -0.5, 0.25, -0.25, 1.0, -1.0] {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes.extend_from_slice(&[1, 2, 3, 4, 5]);
    std::fs::write(&p, &bytes).unwrap();
    let f = RawFile::open(&p, guess_raw_format(&p)).unwrap();
    assert_eq!(f.frames(), 3);
    let s = f.read_signal().unwrap();
    assert_eq!(s.samples.len(), 3);
    assert_eq!(s.info.sample_rate, 48000.0);
    // Empty raw file: 0 frames, no panic.
    let e = d.join("empty_48000SPS.cs16");
    std::fs::write(&e, b"").unwrap();
    if let Ok(f) = RawFile::open(&e, guess_raw_format(&e)) {
        assert_eq!(f.frames(), 0);
        let _ = f.read_signal();
    }
    // Shorter than one frame.
    let one = d.join("one.cs16");
    std::fs::write(&one, [1u8, 2, 3]).unwrap();
    let f = RawFile::open(&one, guess_raw_format(&one)).unwrap();
    assert_eq!(f.frames(), 0);
    let _ = f.read_signal();
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn defaults_when_no_hints() {
    let f = guess_raw_format(Path::new("/nonexistent/plain.bin"));
    assert_eq!(f, RawFormat::default());
}

proptest! {
    /// Arbitrary names never panic and never yield a non-positive / non-finite rate.
    #[test]
    fn arbitrary_names_do_not_panic(name in "[A-Za-z0-9_.\\- ]{0,60}") {
        let x = RawHints::from_path(Path::new(&name));
        if let Some(sr) = x.sample_rate { prop_assert!(sr.is_finite() && sr > 0.0); }
        if let Some(c) = x.center_hz { prop_assert!(c.is_finite() && c > 0.0); }
        let _ = x.describe();
    }

    /// `<n>SPS` round-trips for integer rates in any position of the name.
    #[test]
    fn integer_rate_round_trip(sr in 1u32..200_000_000, pre in "[a-z]{1,8}", ext in prop::sample::select(vec!["cf32", "cs16", "cu8", "raw"])) {
        let name = format!("{pre}_{sr}SPS_{pre}.{ext}");
        prop_assert_eq!(h(&name).sample_rate, Some(f64::from(sr)));
        let name = format!("{pre}_{sr}SPS.{ext}");
        prop_assert_eq!(h(&name).sample_rate, Some(f64::from(sr)));
    }
}
