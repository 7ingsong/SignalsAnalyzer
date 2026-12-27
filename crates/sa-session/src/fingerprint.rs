//! Source-file fingerprints (E-5): size, modification time and hashes of the first and last
//! MiB. A session refers to its sources by absolute path; the fingerprint tells whether the
//! file found there is still the recording the session was made on.
//!
//! The verdict is decided by the *content* (size + both hashes). A different modification
//! time alone (a copy made without preserving times, a `touch`) is reported but does not count
//! as a different file.

use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use sa_core::Samples;
use sa_io::Segment;
use serde::{Deserialize, Serialize};

use crate::OpenSpec;

/// Bytes hashed at each end of the file.
pub const HASH_SPAN: u64 = 1 << 20;
/// Frames of a segment's samples hashed at each end of the segment (U-7): 2^17. A change
/// inside a longer segment but outside its first and last 2^17 frames is not noticed (like a
/// change between the first and last MiB of the file).
pub const SEGMENT_SPAN: u64 = 1 << 17;

/// Fingerprint of a source file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Fingerprint {
    /// File size in bytes.
    pub size: u64,
    /// Modification time, nanoseconds since the Unix epoch (if the file system reports it).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mtime_ns: Option<u64>,
    /// FNV-1a 64 of the first `min(size, HASH_SPAN)` bytes, 16 hex digits.
    pub head: String,
    /// FNV-1a 64 of the last `min(size, HASH_SPAN)` bytes, 16 hex digits.
    pub tail: String,
    /// A source opened as a segment (U-7): FNV-1a 64 of the segment's length and of the
    /// decoded samples of its first and last [`SEGMENT_SPAN`] frames, 16 hex digits — a
    /// changed segment in the middle of a multi-gigabyte file is noticed although the head
    /// and tail of the file are the same.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub segment: Option<String>,
}

/// FNV-1a, 64 bit (stable across platforms and Rust versions, unlike `DefaultHasher`).
fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

impl Fingerprint {
    /// Fingerprint of the source at `path` (reads at most 2 MiB per file). A SigMF pair
    /// (`.sigmf-meta` / `.sigmf-data`, F-11) is all of its files — metadata, samples and a
    /// `core:dataset` file — combined: sizes summed, hashes of the per-file hashes, the latest
    /// modification time; changing the samples of a session's `.sigmf-meta` source is
    /// noticed.
    pub fn of(path: &Path) -> std::io::Result<Fingerprint> {
        let ext = path
            .extension()
            .map(|e| e.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();
        if ext != sa_io::sigmf::META_EXT && ext != sa_io::sigmf::DATA_EXT {
            return Self::of_file(path);
        }
        let own = Self::of_file(path)?;
        let files: Vec<_> = sa_io::sigmf::companion_paths(path)
            .into_iter()
            .filter(|p| p.is_file())
            .collect();
        if files.len() < 2 {
            return Ok(own);
        }
        let parts = files
            .iter()
            .map(|p| Self::of_file(p))
            .collect::<std::io::Result<Vec<_>>>()?;
        Ok(Self::combine(&parts))
    }

    /// One fingerprint of several files: sizes summed, hashes of the per-file hashes, the
    /// latest modification time.
    fn combine(parts: &[Fingerprint]) -> Fingerprint {
        let join = |f: &dyn Fn(&Fingerprint) -> &str| {
            let s: String = parts.iter().map(f).collect::<Vec<_>>().join(":");
            format!("{:016x}", fnv1a(s.as_bytes()))
        };
        Fingerprint {
            size: parts.iter().map(|p| p.size).sum(),
            mtime_ns: parts.iter().filter_map(|p| p.mtime_ns).max(),
            head: join(&|p| p.head.as_str()),
            tail: join(&|p| p.tail.as_str()),
            segment: None,
        }
    }

    /// Fingerprint of a source read as `open` and, if given, only its `segment` (U-7): the
    /// file's fingerprint ([`Fingerprint::of`]) and the hash of the segment's samples (reads
    /// at most 2 × [`SEGMENT_SPAN`] frames more).
    pub fn of_source(
        path: &Path,
        open: &OpenSpec,
        segment: Option<Segment>,
    ) -> std::io::Result<Fingerprint> {
        let mut fp = Self::of(path)?;
        // An Aaronia .aid read with its following parts joined (F-9): every part file counts,
        // so a changed later part is noticed (the part files that follow by number, whether or
        // not they turn out contiguous).
        if let OpenSpec::Aid {
            join_parts: true, ..
        } = open
        {
            let files = sa_io::aid::following_parts(path);
            if files.len() > 1 {
                let parts = files
                    .iter()
                    .map(|p| Self::of_file(p))
                    .collect::<std::io::Result<Vec<_>>>()?;
                fp = Self::combine(&parts);
            }
        }
        if let Some(seg) = segment {
            fp.segment = Some(segment_hash(path, open, seg).map_err(std::io::Error::other)?);
        }
        Ok(fp)
    }

    /// Fingerprint of one file.
    fn of_file(path: &Path) -> std::io::Result<Fingerprint> {
        let mut f = std::fs::File::open(path)?;
        let meta = f.metadata()?;
        let size = meta.len();
        let mtime_ns = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .and_then(|d| u64::try_from(d.as_nanos()).ok());
        let span = size.min(HASH_SPAN);
        let mut buf = vec![0u8; span as usize];
        f.read_exact(&mut buf)?;
        let head = fnv1a(&buf);
        f.seek(SeekFrom::Start(size - span))?;
        f.read_exact(&mut buf)?;
        let tail = fnv1a(&buf);
        Ok(Fingerprint {
            size,
            mtime_ns,
            head: format!("{head:016x}"),
            tail: format!("{tail:016x}"),
            segment: None,
        })
    }

    /// Differences of `now` from this (saved) fingerprint, in words; empty if the same.
    /// See [`Fingerprint::content_matches`] for what counts.
    pub fn differences(&self, now: &Fingerprint) -> Vec<String> {
        let mut d = Vec::new();
        if self.size != now.size {
            d.push(format!("size {} → {} bytes", self.size, now.size));
        }
        if self.head != now.head {
            d.push("first MiB differs".to_string());
        }
        if self.tail != now.tail {
            d.push("last MiB differs".to_string());
        }
        if !self.segment_matches(now) {
            d.push("samples of the segment differ".to_string());
        }
        if let (Some(a), Some(b)) = (self.mtime_ns, now.mtime_ns)
            && a != b
        {
            d.push("modification time differs".to_string());
        }
        d
    }

    /// `true` if size and both hashes are equal (the modification time is not compared).
    pub fn content_matches(&self, now: &Fingerprint) -> bool {
        self.size == now.size
            && self.head == now.head
            && self.tail == now.tail
            && self.segment_matches(now)
    }

    /// The segment hashes are equal, or one of them is missing (nothing to compare).
    fn segment_matches(&self, now: &Fingerprint) -> bool {
        match (&self.segment, &now.segment) {
            (Some(a), Some(b)) => a == b,
            _ => true,
        }
    }
}

/// Hash of a segment: its length (clamped to the file) and the samples of its first and
/// last [`SEGMENT_SPAN`] frames.
fn segment_hash(path: &Path, open: &OpenSpec, seg: Segment) -> Result<String, String> {
    let ext = crate::replay::source_extent(path, open)?;
    let seg = seg.clamp(ext.frames);
    let go = &|_| std::ops::ControlFlow::Continue(());
    let head = Segment::new(seg.start, seg.len.min(SEGMENT_SPAN));
    let tail_len = seg.len.min(SEGMENT_SPAN);
    let tail = Segment::new(seg.end() - tail_len, tail_len);
    let mut bytes = seg.len.to_le_bytes().to_vec();
    for part in [head, tail] {
        let s = crate::replay::open_source_segment(path, open, Some(part), go)?;
        match &s.samples {
            Samples::Real(v) => v
                .iter()
                .for_each(|x| bytes.extend(x.to_bits().to_le_bytes())),
            Samples::Complex(v) => v.iter().for_each(|z| {
                bytes.extend(z.re.to_bits().to_le_bytes());
                bytes.extend(z.im.to_bits().to_le_bytes());
            }),
        }
    }
    Ok(format!("{:016x}", fnv1a(&bytes)))
}

/// State of a session's source file at its saved path (or a located one).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SourceStatus {
    /// Present, same content and modification time.
    Ok,
    /// Present, same content; only the modification time differs (informational).
    TimeChanged,
    /// The session has no fingerprint of it (nothing to compare).
    Unverified,
    /// No file at the path.
    Missing,
    /// The file cannot be read (permissions, a directory…).
    Unreadable(String),
    /// A different file: size or content differ (the differences in words).
    Changed(Vec<String>),
}

impl SourceStatus {
    /// Check the file at `path` against the saved fingerprint `saved`.
    pub fn check(path: &Path, saved: Option<&Fingerprint>) -> SourceStatus {
        Self::check_with(path, saved, || Fingerprint::of(path))
    }

    /// Like [`SourceStatus::check`] for a source read as `open` and, if given, only its
    /// `segment` (U-7: the samples of the segment are compared too).
    pub fn check_source(
        path: &Path,
        open: &OpenSpec,
        segment: Option<Segment>,
        saved: Option<&Fingerprint>,
    ) -> SourceStatus {
        Self::check_with(path, saved, || Fingerprint::of_source(path, open, segment))
    }

    fn check_with(
        path: &Path,
        saved: Option<&Fingerprint>,
        now: impl FnOnce() -> std::io::Result<Fingerprint>,
    ) -> SourceStatus {
        if !path.exists() {
            return SourceStatus::Missing;
        }
        let now = match now() {
            Ok(f) => f,
            Err(e) => return SourceStatus::Unreadable(e.to_string()),
        };
        match saved {
            None => SourceStatus::Unverified,
            Some(s) if s.content_matches(&now) => {
                if s.differences(&now).is_empty() {
                    SourceStatus::Ok
                } else {
                    SourceStatus::TimeChanged
                }
            }
            Some(s) => SourceStatus::Changed(s.differences(&now)),
        }
    }

    /// `true` if the user must decide (Locate…, Skip, Open anyway): missing, unreadable or
    /// changed.
    pub fn needs_attention(&self) -> bool {
        matches!(
            self,
            SourceStatus::Missing | SourceStatus::Unreadable(_) | SourceStatus::Changed(_)
        )
    }

    /// Short description for dialogs and `sa session info`.
    pub fn describe(&self) -> String {
        match self {
            SourceStatus::Ok => "OK".into(),
            SourceStatus::TimeChanged => "OK (modification time differs, content same)".into(),
            SourceStatus::Unverified => "present (no fingerprint to compare)".into(),
            SourceStatus::Missing => "MISSING".into(),
            SourceStatus::Unreadable(e) => format!("UNREADABLE: {e}"),
            SourceStatus::Changed(d) => format!("CHANGED: {}", d.join(", ")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("sa-session-fp-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d.join(name)
    }

    #[test]
    fn fnv_reference_values() {
        // Published FNV-1a 64 test vectors.
        assert_eq!(fnv1a(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a(b"a"), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(fnv1a(b"foobar"), 0x8594_4171_f739_67e8);
    }

    #[test]
    fn detects_size_head_tail_and_time_changes() {
        let p = tmp("a.bin");
        // 3 MiB: head and tail spans do not overlap; the middle is not hashed.
        let mut data = vec![7u8; 3 << 20];
        std::fs::write(&p, &data).unwrap();
        let fp = Fingerprint::of(&p).unwrap();
        assert_eq!(fp.size, 3 << 20);
        assert_eq!(SourceStatus::check(&p, Some(&fp)), SourceStatus::Ok);
        // A change in the middle is not seen (only the ends are hashed, by design).
        data[(3 << 20) / 2] = 1;
        std::fs::write(&p, &data).unwrap();
        let st = SourceStatus::check(&p, Some(&fp));
        assert!(!st.needs_attention(), "{st:?}");
        // A change in the last MiB is.
        data[(3 << 20) - 10] = 1;
        std::fs::write(&p, &data).unwrap();
        match SourceStatus::check(&p, Some(&fp)) {
            SourceStatus::Changed(d) => {
                assert!(d.iter().any(|s| s.contains("last MiB")), "{d:?}");
                assert!(!d.iter().any(|s| s.contains("first MiB")), "{d:?}");
            }
            s => panic!("{s:?}"),
        }
        // Size.
        std::fs::write(&p, &data[..1000]).unwrap();
        match SourceStatus::check(&p, Some(&fp)) {
            SourceStatus::Changed(d) => assert!(d[0].starts_with("size"), "{d:?}"),
            s => panic!("{s:?}"),
        }
        // Same content, other time: not a different file.
        let small = Fingerprint::of(&p).unwrap();
        let mut older = small.clone();
        older.mtime_ns = older.mtime_ns.map(|t| t - 1_000_000_000);
        assert_eq!(
            SourceStatus::check(&p, Some(&older)),
            SourceStatus::TimeChanged
        );
        assert!(!SourceStatus::TimeChanged.needs_attention());
        assert_eq!(SourceStatus::check(&p, None), SourceStatus::Unverified);
        let _ = std::fs::remove_file(&p);
        assert_eq!(SourceStatus::check(&p, Some(&fp)), SourceStatus::Missing);
        assert!(SourceStatus::Missing.needs_attention());
    }

    #[test]
    fn small_and_empty_files() {
        let p = tmp("small.bin");
        std::fs::write(&p, b"hello").unwrap();
        let fp = Fingerprint::of(&p).unwrap();
        assert_eq!(fp.head, fp.tail, "whole file in both spans");
        std::fs::write(&p, b"hellO").unwrap();
        assert!(SourceStatus::check(&p, Some(&fp)).needs_attention());
        std::fs::write(&p, b"").unwrap();
        let e = Fingerprint::of(&p).unwrap();
        assert_eq!((e.size, e.head.len()), (0, 16));
        let _ = std::fs::remove_file(&p);
    }

    /// An `.aid` source read with its parts joined is fingerprinted over every part file; one
    /// read alone over the first only.
    #[test]
    fn aid_joined_fingerprint_covers_all_parts() {
        let data =
            std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../sa-io/tests/data"));
        let d = tmp("aid-fp");
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        for n in ["aaronia_part0000.aid", "aaronia_part0001.aid"] {
            std::fs::copy(data.join(n), d.join(n)).unwrap();
        }
        let p0 = d.join("aaronia_part0000.aid");
        let one = OpenSpec::Aid {
            join_parts: false,
            sample_rate: None,
        };
        let joined = OpenSpec::Aid {
            join_parts: true,
            sample_rate: None,
        };
        let a1 = Fingerprint::of_source(&p0, &one, None).unwrap();
        let aj = Fingerprint::of_source(&p0, &joined, None).unwrap();
        assert_eq!(aj.size, 2 * a1.size);
        // Change the second part: only the joined fingerprint notices.
        let p1 = d.join("aaronia_part0001.aid");
        let mut b = std::fs::read(&p1).unwrap();
        let k = b.len() - 100;
        b[k] ^= 0xFF;
        std::fs::write(&p1, b).unwrap();
        assert!(
            Fingerprint::of_source(&p0, &one, None)
                .unwrap()
                .content_matches(&a1)
        );
        assert!(
            !Fingerprint::of_source(&p0, &joined, None)
                .unwrap()
                .content_matches(&aj)
        );
        let _ = std::fs::remove_dir_all(&d);
    }
}
