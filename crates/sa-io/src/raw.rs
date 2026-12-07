//! "Open As Data" (F-3): any file as a headerless stream of samples.

use std::ops::ControlFlow;
use std::path::{Path, PathBuf};

use sa_core::{Samples, Signal, SignalInfo};

use crate::error::{Error, Result};
use crate::sample::{Endianness, SampleType};
use crate::segment::{Extent, Segment};
use crate::source::SourceBytes;

/// Most interleaved channels of a headerless stream / multi-channel WAV read as data (SA's
/// loader: "maximum quantity of channels from which it is possible to select any is 16").
pub const MAX_CHANNELS: u16 = 16;

/// Interpretation of a headerless sample stream (F-3; SA's "Use options" of the Open file
/// explorer: Bits, Channels, Data start, Freq rate, pre-scaler).
///
/// A frame is `channels` interleaved channels; each channel is one value of `sample_type`, or
/// an I/Q pair with `interleaved_iq`. Only `channel` is decoded.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RawFormat {
    /// Encoding of each sample value.
    pub sample_type: SampleType,
    /// Byte order of multi-byte samples.
    pub endianness: Endianness,
    /// `true` if values are interleaved I, Q, I, Q... (complex signal).
    pub interleaved_iq: bool,
    /// Sample rate in Hz.
    pub sample_rate: f64,
    /// SA "Data start": bytes skipped at the start of the file (a header of an unknown
    /// format, or a misaligned I/Q record). Default 0.
    pub data_start: u64,
    /// Bytes of sample data after `data_start`; `None` reads to the end of the file (a WAV's
    /// `data` chunk length when prefilled from its header, so trailing chunks are skipped).
    pub data_len: Option<u64>,
    /// Interleaved channels per frame, `1..=MAX_CHANNELS`.
    pub channels: u16,
    /// Channel to read, 0-based, `< channels`.
    pub channel: u16,
    /// SA pre-scaler: every value is multiplied by this factor at loading (default 1). Lifts
    /// weak records or brings strong interference down to the normal level.
    pub prescale: f32,
}

impl Default for RawFormat {
    /// SA's classic "Open as data": int16 little-endian, real, 8000 Hz, from the first byte.
    fn default() -> Self {
        RawFormat {
            sample_type: SampleType::I16,
            endianness: Endianness::Little,
            interleaved_iq: false,
            sample_rate: 8000.0,
            data_start: 0,
            data_len: None,
            channels: 1,
            channel: 0,
            prescale: 1.0,
        }
    }
}

impl RawFormat {
    /// Bytes of one channel in a frame (one value, or an I/Q pair).
    pub fn channel_bytes(&self) -> usize {
        self.sample_type.bytes() * if self.interleaved_iq { 2 } else { 1 }
    }

    /// Bytes per frame (all channels).
    pub fn frame_bytes(&self) -> usize {
        self.channel_bytes() * usize::from(self.channels.max(1))
    }

    /// Byte range `[start, end)` of the sample data in a file of `file_len` bytes
    /// (`data_start` / `data_len` clamped to the file).
    pub fn data_region(&self, file_len: u64) -> (u64, u64) {
        let s = self.data_start.min(file_len);
        let e = match self.data_len {
            Some(l) => s.saturating_add(l).min(file_len),
            None => file_len,
        };
        (s, e)
    }

    /// Complete frames in a file of `file_len` bytes.
    pub fn frames_in(&self, file_len: u64) -> u64 {
        let (s, e) = self.data_region(file_len);
        (e - s) / self.frame_bytes() as u64
    }

    /// Short description, e.g. `"RAW i16 LE I/Q"`, `"RAW i24 BE ch 2/4 @68 ×4"`.
    pub fn short_description(&self) -> String {
        let mut parts = vec!["RAW".to_string(), self.sample_type.to_string()];
        if self.sample_type.bytes() > 1 {
            parts.push(match self.endianness {
                Endianness::Little => "LE".into(),
                Endianness::Big => "BE".into(),
            });
        }
        if self.interleaved_iq {
            parts.push("I/Q".into());
        }
        if self.channels > 1 {
            parts.push(format!("ch {}/{}", self.channel + 1, self.channels));
        }
        if self.data_start > 0 {
            parts.push(format!("@{}", self.data_start));
        }
        if self.prescale != 1.0 {
            parts.push(format!("×{}", self.prescale));
        }
        parts.join(" ")
    }

    /// Check the parameters (positive rate, 1–16 channels, channel in range, positive
    /// pre-scaler).
    pub fn validate(&self) -> Result<()> {
        if !(self.sample_rate.is_finite() && self.sample_rate > 0.0) {
            return Err(Error::InvalidParameter(format!(
                "sample rate must be a positive number, got {}",
                self.sample_rate
            )));
        }
        if !(1..=MAX_CHANNELS).contains(&self.channels) {
            return Err(Error::InvalidParameter(format!(
                "channels must be 1…{MAX_CHANNELS}, got {}",
                self.channels
            )));
        }
        if self.channel >= self.channels {
            return Err(Error::InvalidParameter(format!(
                "channel {} does not exist ({} channels)",
                self.channel + 1,
                self.channels
            )));
        }
        if !(self.prescale.is_finite() && self.prescale > 0.0) {
            return Err(Error::InvalidParameter(format!(
                "pre-scaler must be a positive number, got {}",
                self.prescale
            )));
        }
        Ok(())
    }
}

/// Decode a whole buffer of sample data with the given format (`data_start` / `data_len`
/// are not applied: `bytes` is the data). A trailing partial frame is ignored.
pub fn decode_raw(bytes: &[u8], fmt: &RawFormat) -> Result<Samples> {
    decode_raw_with_progress(bytes, fmt, &mut |_| ControlFlow::Continue(()))
}

/// [`decode_raw`] with block-wise progress: parallel blocks into a single allocation
/// (`crate::decode`).
fn decode_raw_with_progress(
    bytes: &[u8],
    fmt: &RawFormat,
    progress: &mut dyn FnMut(f32) -> ControlFlow<()>,
) -> Result<Samples> {
    fmt.validate()?;
    crate::decode::decode(bytes, fmt, progress)
}

/// A file opened read-only for "Open As Data".
#[derive(Debug)]
pub struct RawFile {
    bytes: SourceBytes,
    format: RawFormat,
    path: PathBuf,
    /// Byte range of the sample data (`data_start` / `data_len` clamped to the file).
    region: (usize, usize),
}

impl RawFile {
    /// Map `path` read-only and interpret it with `format`.
    pub fn open(path: impl AsRef<Path>, format: RawFormat) -> Result<RawFile> {
        format.validate()?;
        let path = path.as_ref();
        let bytes = SourceBytes::open(path)?;
        let (s, e) = format.data_region(bytes.bytes().len() as u64);
        Ok(RawFile {
            bytes,
            format,
            path: path.to_path_buf(),
            region: (s as usize, e as usize),
        })
    }

    /// The format in use.
    pub fn format(&self) -> &RawFormat {
        &self.format
    }

    /// File size in bytes.
    pub fn file_len(&self) -> usize {
        self.bytes.bytes().len()
    }

    fn data(&self) -> &[u8] {
        &self.bytes.bytes()[self.region.0..self.region.1]
    }

    /// Bytes of the frames of `seg` (clamped to the file).
    pub(crate) fn segment_bytes(&self, seg: Segment) -> &[u8] {
        let seg = seg.clamp(self.frames());
        let fb = self.format.frame_bytes();
        &self.data()[seg.start as usize * fb..seg.end() as usize * fb]
    }

    /// Number of complete frames.
    pub fn frames(&self) -> u64 {
        (self.data().len() / self.format.frame_bytes()) as u64
    }

    /// Decode frames `[start, start + len)` (clamped to the file).
    pub fn read_range(&self, start: u64, len: u64) -> Result<Samples> {
        let frames = self.frames();
        let s = start.min(frames);
        let e = s.saturating_add(len).min(frames);
        let fb = self.format.frame_bytes();
        decode_raw(&self.data()[s as usize * fb..e as usize * fb], &self.format)
    }

    /// Decode the whole file.
    ///
    /// TODO(F-8): lazy/tiled decoding for multi-gigabyte files (build on `read_range`).
    pub fn read(&self) -> Result<Samples> {
        decode_raw(self.data(), &self.format)
    }

    /// Decode into a [`Signal`] with metadata filled in.
    pub fn read_signal(&self) -> Result<Signal> {
        self.read_signal_with_progress(&mut |_| ControlFlow::Continue(()))
    }

    /// Like [`RawFile::read_signal`] with block-wise progress; `Break` aborts with
    /// [`Error::Cancelled`].
    pub fn read_signal_with_progress(
        &self,
        progress: &mut dyn FnMut(f32) -> ControlFlow<()>,
    ) -> Result<Signal> {
        self.read_segment_with_progress(None, progress)
    }

    /// The sample data: frames, frame size and rate (U-7).
    pub fn extent(&self) -> Extent {
        Extent {
            frames: self.frames(),
            frame_bytes: self.format.frame_bytes() as u64,
            decoded_frame_bytes: if self.format.interleaved_iq { 8 } else { 4 },
            sample_rate: self.format.sample_rate,
        }
    }

    /// Like [`RawFile::read_signal_with_progress`], reading only the frames of `segment`
    /// (clamped to the file; `None`: all) straight from their position in the file (U-7).
    pub fn read_segment_with_progress(
        &self,
        segment: Option<Segment>,
        progress: &mut dyn FnMut(f32) -> ControlFlow<()>,
    ) -> Result<Signal> {
        let data = match segment {
            Some(seg) => self.segment_bytes(seg),
            None => self.data(),
        };
        let samples = decode_raw_with_progress(data, &self.format, progress)?;
        let name = self
            .path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        Ok(Signal {
            info: SignalInfo {
                sample_rate: self.format.sample_rate,
                len: samples.len(),
                kind: samples.kind(),
                source: name,
                source_path: Some(self.path.clone()),
                source_format: Some(self.format.short_description()),
            },
            samples,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sa_core::Complex32;

    #[test]
    fn real_i16_be() {
        let fmt = RawFormat {
            endianness: Endianness::Big,
            ..RawFormat::default()
        };
        let s = decode_raw(&[0x40, 0x00, 0xC0, 0x00, 0x7F], &fmt).unwrap();
        assert_eq!(s.as_real().unwrap(), &[0.5, -0.5]);
        assert_eq!(fmt.short_description(), "RAW i16 BE");
    }

    #[test]
    fn iq_u8_like_rtl_sdr() {
        let fmt = RawFormat {
            sample_type: SampleType::U8,
            interleaved_iq: true,
            sample_rate: 2.4e6,
            ..RawFormat::default()
        };
        let s = decode_raw(&[128, 0, 192, 64, 1], &fmt).unwrap();
        assert_eq!(
            s.as_complex().unwrap(),
            &[Complex32::new(0.0, -1.0), Complex32::new(0.5, -0.5)]
        );
        assert_eq!(fmt.short_description(), "RAW u8 I/Q");
    }

    #[test]
    fn all_types_decode() {
        for t in SampleType::ALL {
            let fmt = RawFormat {
                sample_type: t,
                ..RawFormat::default()
            };
            let mut bytes = Vec::new();
            t.encode(0.5, Endianness::Little, &mut bytes);
            let s = decode_raw(&bytes, &fmt).unwrap();
            assert!((s.as_real().unwrap()[0] - 0.5).abs() < 0.01, "{t}");
        }
    }

    #[test]
    fn data_start_len_channels_prescale() {
        let dir = std::env::temp_dir().join(format!("sa-io-raw-opts-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("x.dat");
        // 3-byte header, 2 frames of 3 channels of cs8 I/Q pairs, 2 trailing bytes.
        let mut bytes = vec![9u8, 9, 9];
        for f in 0..2i8 {
            for ch in 0..3i8 {
                bytes.extend_from_slice(&[(ch * 10 + f) as u8, (-(ch * 10 + f)) as u8]);
            }
        }
        bytes.extend_from_slice(&[7, 7]);
        std::fs::write(&p, &bytes).unwrap();
        let fmt = RawFormat {
            sample_type: SampleType::I8,
            interleaved_iq: true,
            data_start: 3,
            data_len: Some(12),
            channels: 3,
            channel: 1,
            prescale: 2.0,
            ..RawFormat::default()
        };
        assert_eq!(fmt.frame_bytes(), 6);
        assert_eq!(fmt.short_description(), "RAW i8 I/Q ch 2/3 @3 ×2");
        let f = RawFile::open(&p, fmt).unwrap();
        assert_eq!(f.frames(), 2);
        let v = f.read().unwrap();
        let v = v.as_complex().unwrap();
        assert_eq!(v[0], Complex32::new(20.0 / 128.0, -20.0 / 128.0));
        assert_eq!(v[1], Complex32::new(22.0 / 128.0, -22.0 / 128.0));
        assert_eq!(f.read_range(1, 9).unwrap().as_complex().unwrap(), &v[1..]);
        // Data start past the end: empty, not an error.
        let far = RawFormat {
            data_start: 1000,
            ..fmt
        };
        assert!(RawFile::open(&p, far).unwrap().read().unwrap().is_empty());
        // Invalid channel / channels / pre-scaler.
        for bad in [
            RawFormat { channel: 3, ..fmt },
            RawFormat {
                channels: 0,
                channel: 0,
                ..fmt
            },
            RawFormat {
                channels: 17,
                ..fmt
            },
            RawFormat {
                prescale: 0.0,
                ..fmt
            },
            RawFormat {
                prescale: f32::NAN,
                ..fmt
            },
        ] {
            assert!(RawFile::open(&p, bad).is_err(), "{bad:?}");
        }
        drop(f); // Windows cannot delete a file with a live mapping.
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn invalid_sample_rate() {
        for sr in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let fmt = RawFormat {
                sample_rate: sr,
                ..RawFormat::default()
            };
            assert!(decode_raw(&[0, 0], &fmt).is_err());
        }
    }

    #[test]
    fn open_file_read_only() {
        let dir = std::env::temp_dir().join(format!("sa-io-raw-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("x.cf32");
        let mut bytes = Vec::new();
        for v in [0.1f32, 0.2, 0.3, 0.4] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(&p, &bytes).unwrap();
        let mut perms = std::fs::metadata(&p).unwrap().permissions();
        perms.set_readonly(true);
        std::fs::set_permissions(&p, perms).unwrap();
        let fmt = RawFormat {
            sample_type: SampleType::F32,
            interleaved_iq: true,
            sample_rate: 1e6,
            ..RawFormat::default()
        };
        let f = RawFile::open(&p, fmt).unwrap();
        assert_eq!(f.frames(), 2);
        assert_eq!(
            f.read_range(1, 5).unwrap().as_complex().unwrap(),
            &[Complex32::new(0.3, 0.4)]
        );
        assert!(f.read_range(9, 1).unwrap().is_empty());
        let sig = f.read_signal().unwrap();
        assert_eq!(sig.info.len, 2);
        assert_eq!(sig.info.source, "x.cf32");
        drop(f);
        assert_eq!(std::fs::read(&p).unwrap(), bytes, "source unchanged");

        let empty = dir.join("empty.raw");
        std::fs::write(&empty, []).unwrap();
        assert!(
            RawFile::open(&empty, RawFormat::default())
                .unwrap()
                .read()
                .unwrap()
                .is_empty()
        );
        let mut perms = std::fs::metadata(&p).unwrap().permissions();
        #[allow(clippy::permissions_set_readonly_false)]
        perms.set_readonly(false);
        std::fs::set_permissions(&p, perms).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

/// Path of the sidecar that describes a RAW file: `<file>.json` (e.g. `rec.raw.json`).
pub fn sidecar_path(path: &Path) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(".json");
    path.with_file_name(name)
}

/// Text of a sidecar for `fmt`: `{"sample_rate": …, "sample_type": "f32", "iq": …,
/// "endianness": "little"}` — the exact `f64` sample rate is kept.
pub fn sidecar_json(fmt: &RawFormat) -> String {
    format!(
        "{{\n  \"sample_rate\": {:?},\n  \"sample_type\": \"{}\",\n  \"iq\": {},\n  \"endianness\": \"{}\"\n}}\n",
        fmt.sample_rate,
        fmt.sample_type.name(),
        fmt.interleaved_iq,
        match fmt.endianness {
            Endianness::Little => "little",
            Endianness::Big => "big",
        }
    )
}

/// Write the sidecar of the RAW file at `path` (Save As, E-1).
pub fn write_sidecar(path: &Path, fmt: &RawFormat) -> Result<()> {
    std::fs::write(sidecar_path(path), sidecar_json(fmt))?;
    Ok(())
}

/// [`write_sidecar`] with Signals Analyzer document metadata under `"meta"` (the same JSON as
/// the `saOP` WAV chunk).
pub fn write_sidecar_meta(path: &Path, fmt: &RawFormat, meta: Option<&str>) -> Result<()> {
    let mut text = sidecar_json(fmt);
    if let Some(m) = meta.filter(|m| {
        m.len() <= crate::wav::MAX_SA_META && serde_json::from_str::<serde_json::Value>(m).is_ok()
    }) {
        let end = text.rfind('}').unwrap_or(text.len());
        text = format!("{},\n  \"meta\": {m}\n}}\n", text[..end].trim_end());
    }
    std::fs::write(sidecar_path(path), text)?;
    Ok(())
}

/// The `"meta"` object of the sidecar of `path` as JSON text, if any.
pub fn read_sidecar_meta(path: &Path) -> Option<String> {
    let p = sidecar_path(path);
    // Sidecar format fields + at most MAX_SA_META of metadata.
    if std::fs::metadata(&p).ok()?.len() > (crate::wav::MAX_SA_META + 4096) as u64 {
        return None;
    }
    let text = std::fs::read_to_string(p).ok()?;
    let v: serde_json::Value = serde_json::from_str(&text).ok()?;
    v.get("meta").map(|m| m.to_string())
}

/// Read the sidecar of the RAW file at `path`, if it exists and is valid (Open As Data
/// prefills its dialog from it).
pub fn read_sidecar(path: &Path) -> Option<RawFormat> {
    let text = std::fs::read_to_string(sidecar_path(path)).ok()?;
    let v: serde_json::Value = serde_json::from_str(&text).ok()?;
    let sample_rate = v.get("sample_rate")?.as_f64()?;
    let sample_type = SampleType::parse(v.get("sample_type")?.as_str()?)?;
    let interleaved_iq = v.get("iq").and_then(|b| b.as_bool()).unwrap_or(false);
    let endianness = match v.get("endianness").and_then(|e| e.as_str()) {
        Some("big") => Endianness::Big,
        _ => Endianness::Little,
    };
    let fmt = RawFormat {
        sample_type,
        endianness,
        interleaved_iq,
        sample_rate,
        ..RawFormat::default()
    };
    (sample_rate.is_finite() && sample_rate > 0.0).then_some(fmt)
}

#[cfg(test)]
mod sidecar_tests {
    use super::*;

    #[test]
    fn sidecar_round_trip() {
        let dir = std::env::temp_dir().join(format!("sa-io-sidecar-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("x.raw");
        let fmt = RawFormat {
            sample_type: SampleType::F32,
            endianness: Endianness::Little,
            interleaved_iq: true,
            sample_rate: 7014.32,
            ..RawFormat::default()
        };
        assert!(read_sidecar(&p).is_none());
        write_sidecar(&p, &fmt).unwrap();
        assert_eq!(sidecar_path(&p), dir.join("x.raw.json"));
        assert_eq!(read_sidecar(&p), Some(fmt));
        std::fs::write(sidecar_path(&p), "{bad").unwrap();
        assert!(read_sidecar(&p).is_none());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
