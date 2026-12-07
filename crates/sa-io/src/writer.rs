//! WAV and RAW writers (Save As, E-1; `sa-gen` output).
//!
//! Real signals are written mono, complex signals as stereo (L = I, R = Q).

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use sa_core::Samples;

use crate::error::{Error, Result};
use crate::sample::{Endianness, SampleType};
use crate::wav::{TAG_IEEE_FLOAT, TAG_PCM};

/// Sample format of a written WAV file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WavSampleFormat {
    /// 16-bit signed PCM (values clamped to `[-1, 1)`).
    #[default]
    Pcm16,
    /// 32-bit IEEE float (lossless for `f32` samples).
    Float32,
}

impl WavSampleFormat {
    /// Sample encoding of the `data` chunk.
    pub fn sample_type(self) -> SampleType {
        match self {
            WavSampleFormat::Pcm16 => SampleType::I16,
            WavSampleFormat::Float32 => SampleType::F32,
        }
    }
}

/// Message of [`Error::HzScaleInteger`]: a trace in Hz cannot be stored as integers.
pub const HZ_SCALE_INTEGER_MSG: &str = "This trace holds frequency in Hz (phase-detector \
     output); an integer format would clip it to ±1. Save it as 32-bit float.";

/// `true` if `sample_type` is an integer encoding (normalised to `[-1, 1)` on writing).
pub fn is_integer(sample_type: SampleType) -> bool {
    !matches!(sample_type, SampleType::F32 | SampleType::F64)
}

/// `true` if the Signals Analyzer metadata `meta` (a [`sa_core::DocMeta`] JSON) marks the
/// samples as frequencies in Hz ([`sa_core::SignalParams::hz_scale`], phase-detector output).
/// Other or missing metadata: `false`.
pub fn meta_is_hz_scale(meta: Option<&str>) -> bool {
    meta.and_then(sa_core::DocMeta::parse)
        .is_some_and(|m| m.params.hz_scale)
}

/// Refuse to store an `hz_scale` document (values in Hz, e.g. ±1800) in an integer format:
/// integer encodings clamp to `[-1, 1)`, which would silently turn the trace into garbage.
/// Float formats are always allowed. Called by the WAV writers here and by every RAW writer
/// (CLI `sa op` / `sa gen`, the app's Save As) before a file is created.
///
/// # Errors
/// [`Error::HzScaleInteger`] if `meta` marks an `hz_scale` document and `sample_type` is an
/// integer type.
pub fn check_hz_scale_format(meta: Option<&str>, sample_type: SampleType) -> Result<()> {
    if is_integer(sample_type) && meta_is_hz_scale(meta) {
        return Err(Error::HzScaleInteger);
    }
    Ok(())
}

fn interleaved(samples: &Samples) -> Box<dyn Iterator<Item = f32> + '_> {
    match samples {
        Samples::Real(s) => Box::new(s.iter().copied()),
        Samples::Complex(s) => Box::new(s.iter().flat_map(|c| [c.re, c.im])),
    }
}

/// Write `samples` as WAV to `w`.
///
/// The WAV header stores an integer sample rate, so `sample_rate` is rounded. A fractional SR
/// (e.g. 8061.58 Hz after Resample) is additionally written exactly as an `saSR` chunk
/// (8-byte little-endian `f64`) after `fmt `; [`crate::WavFile`] prefers it when present, other
/// programs ignore the unknown chunk. Integer rates give the plain 44-byte header.
///
/// # Errors
/// [`Error::InvalidParameter`] if the rounded SR is < 1 or > `u32::MAX`, if the byte rate
/// (SR × channels × bytes per sample) does not fit the 32-bit header field, or if the data
/// exceeds 4 GiB.
pub fn write_wav<W: Write>(
    w: &mut W,
    samples: &Samples,
    sample_rate: f64,
    format: WavSampleFormat,
) -> Result<()> {
    write_wav_meta(w, samples, sample_rate, format, None)
}

/// [`write_wav`] with an optional Signals Analyzer metadata chunk `saOP` (UTF-8 JSON, e.g. the
/// operation record and signal parameters of the document; padded to an even length). Other
/// programs ignore the unknown chunk; [`crate::WavFormat::sa_meta`] reads it back.
///
/// # Errors
/// As [`write_wav`]; and [`Error::HzScaleInteger`] if `meta` marks an `hz_scale` document
/// (values in Hz) and `format` is an integer format ([`check_hz_scale_format`]).
pub fn write_wav_meta<W: Write>(
    w: &mut W,
    samples: &Samples,
    sample_rate: f64,
    format: WavSampleFormat,
    meta: Option<&str>,
) -> Result<()> {
    check_hz_scale_format(meta, format.sample_type())?;
    let sr = sample_rate.round();
    if !(sr >= 1.0 && sr <= f64::from(u32::MAX)) {
        return Err(Error::InvalidParameter(format!(
            "sample rate {sample_rate} cannot be stored in a WAV header"
        )));
    }
    let sr = sr as u32;
    let channels: u16 = match samples {
        Samples::Real(_) => 1,
        Samples::Complex(_) => 2,
    };
    let t = format.sample_type();
    let tag = match format {
        WavSampleFormat::Pcm16 => TAG_PCM,
        WavSampleFormat::Float32 => TAG_IEEE_FLOAT,
    };
    let bytes_per_sample = t.bytes() as u16;
    let block_align = channels * bytes_per_sample;
    // The `fmt ` byte-rate field is a u32: SR × block_align must fit (e.g. stereo f32 limits
    // the SR to ~536 MS/s). Larger rates are rejected rather than written with a wrong field.
    let byte_rate = u32::try_from(u64::from(sr) * u64::from(block_align)).map_err(|_| {
        Error::InvalidParameter(format!(
            "sample rate {sr} Hz is too high for a WAV header with {channels} channel(s) of \
             {bytes_per_sample} bytes (byte rate exceeds 4 GiB/s)"
        ))
    })?;
    let data_len = samples.len() as u64 * u64::from(block_align);
    let exact = sample_rate.fract() != 0.0;
    let sr_chunk: u64 = if exact { 16 } else { 0 };
    // Metadata larger than MAX_SA_META is not written (it would be ignored on reading).
    let meta = meta
        .map(str::as_bytes)
        .filter(|m| m.len() <= crate::wav::MAX_SA_META)
        .unwrap_or(&[]);
    let meta_chunk: u64 = if meta.is_empty() {
        0
    } else {
        8 + meta.len() as u64 + (meta.len() as u64 & 1)
    };
    // fmt (16 + 8) + [saSR (8 + 8)] + [saOP] + data header (8) + "WAVE" (4)
    let riff_len = 4 + 24 + sr_chunk + meta_chunk + 8 + data_len + (data_len & 1);
    if riff_len > u64::from(u32::MAX) {
        return Err(Error::InvalidParameter(
            "signal too large for a WAV file (> 4 GiB)".into(),
        ));
    }

    let mut header = Vec::with_capacity(44);
    header.extend_from_slice(b"RIFF");
    header.extend_from_slice(&(riff_len as u32).to_le_bytes());
    header.extend_from_slice(b"WAVEfmt ");
    header.extend_from_slice(&16u32.to_le_bytes());
    header.extend_from_slice(&tag.to_le_bytes());
    header.extend_from_slice(&channels.to_le_bytes());
    header.extend_from_slice(&sr.to_le_bytes());
    header.extend_from_slice(&byte_rate.to_le_bytes());
    header.extend_from_slice(&block_align.to_le_bytes());
    header.extend_from_slice(&(bytes_per_sample * 8).to_le_bytes());
    if exact {
        header.extend_from_slice(b"saSR");
        header.extend_from_slice(&8u32.to_le_bytes());
        header.extend_from_slice(&sample_rate.to_le_bytes());
    }
    if !meta.is_empty() {
        header.extend_from_slice(b"saOP");
        header.extend_from_slice(&(meta.len() as u32).to_le_bytes());
        header.extend_from_slice(meta);
        if meta.len() & 1 == 1 {
            header.push(0);
        }
    }
    header.extend_from_slice(b"data");
    header.extend_from_slice(&(data_len as u32).to_le_bytes());
    w.write_all(&header)?;
    write_raw(w, samples, t, Endianness::Little)?;
    if data_len & 1 == 1 {
        w.write_all(&[0])?;
    }
    Ok(())
}

/// Write `samples` as WAV to a new file at `path` (created or truncated).
///
/// The file is written to a temporary sibling first and renamed into place, so a failed write
/// never leaves a half-written file at `path`.
pub fn write_wav_file(
    path: impl AsRef<Path>,
    samples: &Samples,
    sample_rate: f64,
    format: WavSampleFormat,
) -> Result<()> {
    write_wav_file_meta(path, samples, sample_rate, format, None)
}

/// [`write_wav_file`] with the optional `saOP` metadata chunk of [`write_wav_meta`].
pub fn write_wav_file_meta(
    path: impl AsRef<Path>,
    samples: &Samples,
    sample_rate: f64,
    format: WavSampleFormat,
    meta: Option<&str>,
) -> Result<()> {
    let path = path.as_ref();
    // Refuse before any file is created.
    check_hz_scale_format(meta, format.sample_type())?;
    let mut tmp_name = path.file_name().unwrap_or_default().to_os_string();
    tmp_name.push(".partial");
    let tmp = path.with_file_name(tmp_name);
    let result = (|| {
        let mut w = BufWriter::new(File::create(&tmp)?);
        write_wav_meta(&mut w, samples, sample_rate, format, meta)?;
        w.into_inner().map_err(|e| e.into_error())?.sync_all()?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}

/// Absolute, symlink-resolved form of `p`; for a file that does not exist yet, its parent
/// directory is resolved and the file name appended.
fn resolved(p: &Path) -> Option<std::path::PathBuf> {
    if let Ok(c) = std::fs::canonicalize(p) {
        return Some(c);
    }
    let name = p.file_name()?;
    let parent = match p.parent() {
        Some(d) if !d.as_os_str().is_empty() => d.to_path_buf(),
        _ => std::env::current_dir().ok()?,
    };
    Some(std::fs::canonicalize(parent).ok()?.join(name))
}

/// `true` if `a` and `b` name the same file. Used to refuse overwriting a source file (G-2).
///
/// When both exist, file identity is compared (device + inode on Unix, volume serial + file
/// index on Windows, via the `same-file` crate), so hard links and different spellings on
/// case-insensitive file systems are detected. Otherwise the resolved paths (`..`, symlinks,
/// relative paths) are compared.
pub fn same_file(a: &Path, b: &Path) -> bool {
    if a.exists()
        && b.exists()
        && let Ok(same) = same_file::is_same_file(a, b)
    {
        return same;
    }
    match (resolved(a), resolved(b)) {
        (Some(x), Some(y)) => x == y,
        _ => a == b,
    }
}

/// Write `samples` as a headerless stream (complex: interleaved I, Q).
pub fn write_raw<W: Write>(
    w: &mut W,
    samples: &Samples,
    sample_type: SampleType,
    endianness: Endianness,
) -> Result<()> {
    let mut buf = Vec::with_capacity(64 * 1024);
    for v in interleaved(samples) {
        sample_type.encode(v, endianness, &mut buf);
        if buf.len() >= 60 * 1024 {
            w.write_all(&buf)?;
            buf.clear();
        }
    }
    w.write_all(&buf)?;
    Ok(())
}

#[cfg(test)]
mod tests {

    #[test]
    fn sa_meta_chunk_round_trip() {
        let dir = std::env::temp_dir().join(format!("sa-io-meta-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let x: Samples = vec![0.1f32, -0.2, 0.3].into();
        for meta in [r#"{"op":{"name":"x","params":{}}}"#, r#"{"a":1}"#] {
            let p = dir.join("m.wav");
            write_wav_file_meta(&p, &x, 8061.5, WavSampleFormat::Float32, Some(meta)).unwrap();
            let w = crate::WavFile::open(&p).unwrap();
            assert_eq!(w.format().chunks, vec!["fmt ", "saSR", "saOP", "data"]);
            assert_eq!(w.format().sa_meta.as_deref(), Some(meta));
            assert_eq!(w.format().exact_sample_rate, Some(8061.5));
            assert_eq!(
                w.read_signal(crate::ChannelSelection::LEFT)
                    .unwrap()
                    .samples,
                x
            );
        }
        // RAW sidecar.
        let r = dir.join("m.raw");
        std::fs::write(&r, [0u8; 8]).unwrap();
        let fmt = crate::RawFormat::default();
        crate::write_sidecar_meta(&r, &fmt, Some(r#"{"k":[1,2]}"#)).unwrap();
        assert_eq!(crate::read_sidecar(&r), Some(fmt));
        assert_eq!(
            crate::read_sidecar_meta(&r).as_deref(),
            Some(r#"{"k":[1,2]}"#)
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    use super::*;
    use crate::raw::{RawFormat, decode_raw};
    use crate::wav::{ChannelSelection, WavFile};
    use sa_core::Complex32;

    fn ramp() -> Vec<f32> {
        (0..101).map(|i| (i as f32 / 50.0) - 1.0).collect()
    }

    #[test]
    fn round_trip_real_float32_exact() {
        let s: Samples = ramp().into();
        let mut buf = Vec::new();
        write_wav(&mut buf, &s, 44100.0, WavSampleFormat::Float32).unwrap();
        let w = WavFile::from_bytes(buf).unwrap();
        assert_eq!(w.format().sample_rate, 44100);
        assert_eq!(w.format().channels, 1);
        assert_eq!(w.read(ChannelSelection::LEFT).unwrap(), s);
    }

    #[test]
    fn same_file_detection() {
        let dir = std::env::temp_dir().join(format!("sa-io-same-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        let a = dir.join("a.wav");
        std::fs::write(&a, b"x").unwrap();
        assert!(same_file(&a, &dir.join("sub/../a.wav")));
        assert!(!same_file(&a, &dir.join("b.wav")));
        assert!(same_file(&dir.join("new.wav"), &dir.join("sub/../new.wav")));
        // Hard link: different path, same file.
        let link = dir.join("sub/link.wav");
        std::fs::hard_link(&a, &link).unwrap();
        assert!(same_file(&a, &link));
        // Different case: the same file only on a case-insensitive file system.
        let upper = dir.join("A.WAV");
        if upper.exists() {
            assert!(same_file(&a, &upper), "case-insensitive FS");
        } else {
            assert!(!same_file(&a, &upper), "case-sensitive FS");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn fractional_sample_rate_survives() {
        let s: Samples = ramp().into();
        let mut buf = Vec::new();
        write_wav(&mut buf, &s, 7014.32, WavSampleFormat::Float32).unwrap();
        let w = WavFile::from_bytes(buf).unwrap();
        assert_eq!(w.format().sample_rate, 7014);
        assert_eq!(w.format().exact_sample_rate, Some(7014.32));
        assert_eq!(w.format().chunks, vec!["fmt ", "saSR", "data"]);
        let sig = w.read_signal(ChannelSelection::LEFT).unwrap();
        assert_eq!(sig.info.sample_rate, 7014.32);
        assert_eq!(sig.samples, s);
        // Integer rates: no extra chunk.
        let mut buf = Vec::new();
        write_wav(&mut buf, &s, 8000.0, WavSampleFormat::Float32).unwrap();
        let w = WavFile::from_bytes(buf).unwrap();
        assert_eq!(w.format().exact_sample_rate, None);
        assert_eq!(w.format().chunks, vec!["fmt ", "data"]);
    }

    #[test]
    fn round_trip_real_pcm16() {
        let s: Samples = ramp().into();
        let mut buf = Vec::new();
        write_wav(&mut buf, &s, 8000.0, WavSampleFormat::Pcm16).unwrap();
        // 101 samples * 2 bytes: even, no pad.
        assert_eq!(buf.len(), 44 + 202);
        let w = WavFile::from_bytes(buf).unwrap();
        assert_eq!(w.format().short_description(), "PCM 16-bit");
        let back = w.read(ChannelSelection::LEFT).unwrap();
        for (a, b) in ramp().iter().zip(back.as_real().unwrap()) {
            assert!((a - b).abs() <= 1.0 / 32768.0 + 1e-7, "{a} vs {b}");
        }
    }

    #[test]
    fn round_trip_complex_stereo() {
        let v: Vec<Complex32> = (0..10)
            .map(|i| Complex32::new(i as f32 * 0.1, -0.05 * i as f32))
            .collect();
        let s: Samples = v.clone().into();
        for fmt in [WavSampleFormat::Pcm16, WavSampleFormat::Float32] {
            let mut buf = Vec::new();
            write_wav(&mut buf, &s, 48000.0, fmt).unwrap();
            let w = WavFile::from_bytes(buf).unwrap();
            assert_eq!(w.format().channels, 2);
            let back = w.read(ChannelSelection::IQ).unwrap();
            for (a, b) in v.iter().zip(back.as_complex().unwrap()) {
                assert!((a - b).norm() < 1e-4);
            }
        }
    }

    #[test]
    fn odd_data_is_padded_and_readable() {
        // Not reachable with 16/32-bit samples, but the pad logic must not break parsing:
        // an empty signal produces a valid empty file.
        let mut buf = Vec::new();
        write_wav(
            &mut buf,
            &Samples::from(Vec::<f32>::new()),
            8000.0,
            WavSampleFormat::Pcm16,
        )
        .unwrap();
        let w = WavFile::from_bytes(buf).unwrap();
        assert_eq!(w.format().frames, 0);
    }

    #[test]
    fn invalid_sample_rates() {
        let s: Samples = vec![0.0f32].into();
        for sr in [0.0, -5.0, f64::NAN, 1e12] {
            assert!(write_wav(&mut Vec::new(), &s, sr, WavSampleFormat::Pcm16).is_err());
        }
    }

    #[test]
    fn byte_rate_overflow_is_an_error() {
        let iq: Samples = vec![Complex32::new(0.1, 0.2); 2].into();
        // Stereo f32: block align 8 → max SR = u32::MAX / 8.
        let max = f64::from(u32::MAX / 8);
        assert!(write_wav(&mut Vec::new(), &iq, max, WavSampleFormat::Float32).is_ok());
        let err = write_wav(&mut Vec::new(), &iq, max + 1.0, WavSampleFormat::Float32).unwrap_err();
        assert!(matches!(err, Error::InvalidParameter(_)), "{err}");
        // Mono PCM16 at u32::MAX also overflows (block align 2).
        let re: Samples = vec![0.0f32].into();
        assert!(
            write_wav(
                &mut Vec::new(),
                &re,
                f64::from(u32::MAX),
                WavSampleFormat::Pcm16
            )
            .is_err()
        );
    }

    #[test]
    fn raw_round_trip() {
        let v: Vec<Complex32> = (0..5)
            .map(|i| Complex32::new(0.1 * i as f32, -0.1))
            .collect();
        let s: Samples = v.into();
        let mut buf = Vec::new();
        write_raw(&mut buf, &s, SampleType::F32, Endianness::Big).unwrap();
        let fmt = RawFormat {
            sample_type: SampleType::F32,
            endianness: Endianness::Big,
            interleaved_iq: true,
            sample_rate: 1.0,
            ..RawFormat::default()
        };
        assert_eq!(decode_raw(&buf, &fmt).unwrap(), s);
    }

    fn hz_meta(hz_scale: bool) -> String {
        let mut m = sa_core::DocMeta {
            writer: "test".into(),
            op: sa_core::OpRecord::new("phase_detector", serde_json::json!({})),
            params: sa_core::SignalParams::default(),
            hints: sa_core::DemodHints::default(),
            iq: false,
            level_band: None,
        };
        m.params.hz_scale = hz_scale;
        m.to_json()
    }

    /// An `hz_scale` trace (values in Hz) is refused in every integer format, before any file
    /// is created; float32 WAV keeps the values exactly; normal documents still go to PCM16.
    #[test]
    fn hz_scale_refuses_integer_formats() {
        let hz: Vec<f32> = (0..64).map(|i| -1800.0 + 57.25 * i as f32).collect();
        let s: Samples = hz.clone().into();
        let meta = hz_meta(true);
        assert!(meta_is_hz_scale(Some(&meta)));
        assert!(!meta_is_hz_scale(Some(&hz_meta(false))));
        assert!(!meta_is_hz_scale(None));
        assert!(!meta_is_hz_scale(Some("not json")));

        // In memory: PCM16 refused, nothing written.
        let mut buf = Vec::new();
        let err =
            write_wav_meta(&mut buf, &s, 8000.0, WavSampleFormat::Pcm16, Some(&meta)).unwrap_err();
        assert!(matches!(err, Error::HzScaleInteger), "{err}");
        assert!(err.to_string().contains("32-bit float"), "{err}");
        assert!(buf.is_empty());
        // Every integer RAW type is refused; float types are allowed.
        for t in SampleType::ALL {
            let r = check_hz_scale_format(Some(&meta), t);
            assert_eq!(r.is_err(), is_integer(t), "{t:?}");
            assert!(check_hz_scale_format(Some(&hz_meta(false)), t).is_ok());
            assert!(check_hz_scale_format(None, t).is_ok());
        }

        let dir = std::env::temp_dir().join(format!("sa-io-hz-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // File: refused without leaving a file or a partial behind.
        let p = dir.join("pd16.wav");
        assert!(matches!(
            write_wav_file_meta(&p, &s, 8000.0, WavSampleFormat::Pcm16, Some(&meta)),
            Err(Error::HzScaleInteger)
        ));
        assert!(!p.exists());
        assert!(!dir.join("pd16.wav.partial").exists());
        // Float32 round-trips the Hz values exactly, with the metadata.
        let p = dir.join("pd.wav");
        write_wav_file_meta(&p, &s, 8000.0, WavSampleFormat::Float32, Some(&meta)).unwrap();
        let w = WavFile::open(&p).unwrap();
        assert_eq!(w.read(ChannelSelection::LEFT).unwrap(), s);
        assert!(meta_is_hz_scale(w.format().sa_meta.as_deref()));
        drop(w);
        // A normal document still exports to PCM16.
        let p = dir.join("normal.wav");
        let n: Samples = ramp().into();
        write_wav_file_meta(
            &p,
            &n,
            8000.0,
            WavSampleFormat::Pcm16,
            Some(&hz_meta(false)),
        )
        .unwrap();
        let w = WavFile::open(&p).unwrap();
        assert_eq!(w.format().short_description(), "PCM 16-bit");
        drop(w);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn write_file_atomically() {
        let dir = std::env::temp_dir().join(format!("sa-io-writer-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("out.wav");
        let s: Samples = ramp().into();
        write_wav_file(&p, &s, 8000.0, WavSampleFormat::Float32).unwrap();
        assert!(!dir.join("out.wav.partial").exists());
        let w = WavFile::open(&p).unwrap();
        assert_eq!(w.read(ChannelSelection::LEFT).unwrap(), s);
        assert_eq!(w.path(), Some(p.as_path()));
        drop(w);
        // Failure leaves no partial file behind.
        assert!(write_wav_file(&p, &s, 0.0, WavSampleFormat::Pcm16).is_err());
        assert!(!dir.join("out.wav.partial").exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
