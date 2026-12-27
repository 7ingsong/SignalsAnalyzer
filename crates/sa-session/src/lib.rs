//! `sa-session` — sessions of the Signals Analyzer (E-5) and the replayable operation graph
//! (X-3), without any UI.
//!
//! A session file (`.sasession`, JSON with a `version` field) stores **no samples**:
//!
//! * the source files ([`SourceRecord`]): absolute path, how they were opened ([`OpenSpec`]:
//!   WAV channel selection, or the RAW data format of Use options) and a [`Fingerprint`];
//! * the document graph ([`NodeRecord`]): per document its parent, its `OpRecord`, the
//!   [`Recipe`] that recomputes it (open a source, apply an operation to the parent with the
//!   parent's selection and parameters at that time, generate, demo), its current
//!   `SignalParams` (Br, carrier…) and V/H markers, and whether its window is open (closed
//!   nodes stay in the history);
//! * the view state of the windows (opaque JSON written by the application: sonogram, WF/VMW,
//!   PhasePlane, FSK, OFDM… settings, zoom, placement in the MDI) and the shared Br/Sc.
//!
//! [`replay`] recomputes the documents from the sources (cancellable, with progress); the
//! application runs it as a job, `sa session replay` from the command line.

pub mod fingerprint;
pub mod replay;

use std::path::{Path, PathBuf};

use sa_analysis::Operation;
use sa_core::{OpRecord, Selection, SignalParams};
use sa_io::{ChannelSelection, Endianness, RawFormat, SampleType, Segment};
use serde::{Deserialize, Serialize};

pub use fingerprint::{Fingerprint, SourceStatus};
pub use replay::{
    ReplayOutput, ReplayedNode, SourceChoice, open_source, open_source_segment, replay, replay_each,
};

/// `format` field of a session file.
pub const FORMAT: &str = "signals-analyzer-session";
/// Current version of the session format. Readers accept this and older versions.
pub const VERSION: u32 = 1;
/// File extension of session files.
pub const EXTENSION: &str = "sasession";
/// `OpRecord::name` of File ▸ Demo… documents.
pub const DEMO_OP: &str = "demo";

/// Errors of reading / writing a session.
#[derive(Debug, thiserror::Error)]
pub enum SessionError {
    /// File system error.
    #[error("{0}")]
    Io(#[from] std::io::Error),
    /// Not a session file, or a broken one.
    #[error("not a Signals Analyzer session: {0}")]
    Format(String),
    /// Written by a newer program.
    #[error("session version {0} is newer than this program supports ({VERSION})")]
    Version(u32),
    /// The target is one of the session's source files (G-2: sources are never modified).
    #[error("refusing to overwrite a source file: {0}")]
    WouldOverwriteSource(PathBuf),
}

/// How a source file was opened.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum OpenSpec {
    /// By its WAV header, with a channel selection (F-4): one channel, or two as I/Q.
    Wav {
        /// Channel read as a real signal (0 = L); ignored with `iq`.
        #[serde(default)]
        channel: u16,
        /// Channels used as I and Q.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        iq: Option<[u16; 2]>,
    },
    /// As headerless data with SA's Use options (F-3): the full [`RawFormat`].
    Raw {
        /// `u8`, `i8`, `i16`, `i24`, `i32`, `f32`, `f64`.
        sample_type: String,
        /// `little` / `big`.
        endianness: String,
        /// Values are interleaved I, Q.
        interleaved_iq: bool,
        /// Sample rate, Hz.
        sample_rate: f64,
        /// Data start, bytes.
        data_start: u64,
        /// Bytes of data after `data_start` (`None`: to the end).
        #[serde(default)]
        data_len: Option<u64>,
        /// Interleaved channels per frame.
        channels: u16,
        /// Channel read.
        channel: u16,
        /// Pre-scaler.
        prescale: f32,
    },
    /// By its SigMF metadata (F-11): recording `recording` of an archive (0 for a pair),
    /// channel `channel` (0-based).
    Sigmf {
        #[serde(default)]
        recording: usize,
        #[serde(default)]
        channel: u16,
    },
    /// As an Aaronia `.aid` recording (F-9; unofficial layout): optionally with the
    /// contiguous following part files joined, optionally with the sample rate given by the
    /// user instead of the one derived from the header timer.
    Aid {
        /// Read the contiguous parts after this file as one signal.
        #[serde(default)]
        join_parts: bool,
        /// Sample rate override, Hz.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sample_rate: Option<f64>,
    },
}

/// A decoded [`OpenSpec`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum OpenHow {
    /// WAV with this channel selection.
    Wav(ChannelSelection),
    /// Headerless data in this format.
    Raw(RawFormat),
    /// A SigMF recording: (recording index, channel).
    Sigmf { recording: usize, channel: u16 },
    /// An Aaronia `.aid` recording: (join parts, sample rate override).
    Aid {
        join_parts: bool,
        sample_rate: Option<f64>,
    },
}

impl OpenSpec {
    /// Spec of a WAV opened with `sel`.
    pub fn wav(sel: ChannelSelection) -> OpenSpec {
        match sel {
            ChannelSelection::Single(c) => OpenSpec::Wav {
                channel: c,
                iq: None,
            },
            ChannelSelection::Iq { i, q } => OpenSpec::Wav {
                channel: 0,
                iq: Some([i, q]),
            },
        }
    }

    /// Spec of a file opened as data with `f`.
    pub fn raw(f: &RawFormat) -> OpenSpec {
        OpenSpec::Raw {
            sample_type: f.sample_type.name().to_string(),
            endianness: match f.endianness {
                Endianness::Little => "little",
                Endianness::Big => "big",
            }
            .to_string(),
            interleaved_iq: f.interleaved_iq,
            sample_rate: f.sample_rate,
            data_start: f.data_start,
            data_len: f.data_len,
            channels: f.channels,
            channel: f.channel,
            prescale: f.prescale,
        }
    }

    /// Decode; an unknown sample type or byte order is an error.
    pub fn how(&self) -> Result<OpenHow, String> {
        Ok(match self {
            OpenSpec::Wav { channel, iq } => OpenHow::Wav(match iq {
                Some([i, q]) => ChannelSelection::Iq { i: *i, q: *q },
                None => ChannelSelection::Single(*channel),
            }),
            OpenSpec::Raw {
                sample_type,
                endianness,
                interleaved_iq,
                sample_rate,
                data_start,
                data_len,
                channels,
                channel,
                prescale,
            } => OpenHow::Raw(RawFormat {
                sample_type: SampleType::parse(sample_type)
                    .ok_or_else(|| format!("unknown sample type '{sample_type}'"))?,
                endianness: match endianness.as_str() {
                    "little" => Endianness::Little,
                    "big" => Endianness::Big,
                    e => return Err(format!("unknown byte order '{e}'")),
                },
                interleaved_iq: *interleaved_iq,
                sample_rate: *sample_rate,
                data_start: *data_start,
                data_len: *data_len,
                channels: *channels,
                channel: *channel,
                prescale: *prescale,
            }),
            OpenSpec::Sigmf { recording, channel } => OpenHow::Sigmf {
                recording: *recording,
                channel: *channel,
            },
            OpenSpec::Aid {
                join_parts,
                sample_rate,
            } => OpenHow::Aid {
                join_parts: *join_parts,
                sample_rate: *sample_rate,
            },
        })
    }

    /// Short description, e.g. `"WAV, channel L"`, `"data f32 LE I/Q, 48000 Hz"`.
    pub fn describe(&self) -> String {
        match self.how() {
            Ok(OpenHow::Wav(sel)) => format!("WAV, {}", sel.describe()),
            Ok(OpenHow::Raw(f)) => format!(
                "data {} {}{}, {} Hz{}",
                f.sample_type.name(),
                if f.endianness == Endianness::Little {
                    "LE"
                } else {
                    "BE"
                },
                if f.interleaved_iq { " I/Q" } else { "" },
                f.sample_rate,
                if f.data_start > 0 {
                    format!(", data start {}", f.data_start)
                } else {
                    String::new()
                }
            ),
            Ok(OpenHow::Sigmf { recording, channel }) => {
                let mut s = "SigMF".to_string();
                if recording > 0 {
                    s.push_str(&format!(", recording {}", recording + 1));
                }
                if channel > 0 {
                    s.push_str(&format!(", channel {}", channel + 1));
                }
                s
            }
            Ok(OpenHow::Aid {
                join_parts,
                sample_rate,
            }) => {
                let mut s = "Aaronia .aid".to_string();
                if join_parts {
                    s.push_str(", parts joined");
                }
                if let Some(r) = sample_rate {
                    s.push_str(&format!(", {r} Hz"));
                }
                s
            }
            Err(e) => format!("invalid ({e})"),
        }
    }
}

/// A source file of the session.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SourceRecord {
    /// Absolute path.
    pub path: PathBuf,
    /// How it was opened.
    pub open: OpenSpec,
    /// Fingerprint when the session was saved.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fingerprint: Option<Fingerprint>,
    /// Only this segment of a large file was opened (U-7): frames `[start, start + len)`;
    /// `None`: the whole file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub segment: Option<Segment>,
}

impl SourceRecord {
    /// `true` if it is the file `path` opened with `open` and `segment`.
    pub fn is(&self, path: &Path, open: &OpenSpec, segment: Option<Segment>) -> bool {
        self.path == path && &self.open == open && self.segment == segment
    }

    /// Short description of how it is read: [`OpenSpec::describe`] and the segment.
    pub fn describe(&self) -> String {
        let mut s = self.open.describe();
        if let Some(seg) = self.segment {
            s.push_str(&format!(", segment of samples {}…{}", seg.start, seg.end()));
        }
        s
    }

    /// Fingerprint of the file as this source reads it (with its segment).
    pub fn fingerprint_now(&self, path: &Path) -> std::io::Result<Fingerprint> {
        Fingerprint::of_source(path, &self.open, self.segment)
    }

    /// Status of the file at `path` (the saved one or a located one) against the saved
    /// fingerprint.
    pub fn check_at(&self, path: &Path) -> SourceStatus {
        SourceStatus::check_source(path, &self.open, self.segment, self.fingerprint.as_ref())
    }
}

/// How a document is recomputed.
// One per document (a few hundred at most): the size difference of the variants does not
// matter, and unboxed fields keep the JSON and the pattern matches simple.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Recipe {
    /// Read source `source` (index into [`Session::sources`]).
    Open {
        /// Source index.
        source: usize,
        /// The exact mean was removed after reading ("Remove DC offset" of the Open file
        /// dialog, U-1).
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        remove_dc: bool,
    },
    /// Apply `operation` to the parent document with the parent's selection and parameters at
    /// the time the operation ran.
    Op {
        /// The operation and its parameters.
        operation: Operation,
        /// The parent's V/H markers then.
        selection: Selection,
        /// The parent's parameters then (some operations read Br / carrier).
        params: SignalParams,
    },
    /// File ▸ Generate signal… (GEN-1).
    Generate {
        /// The generator settings.
        spec: Box<sa_gen::GenSpec>,
    },
    /// File ▸ Demo….
    Demo {
        /// [`sa_gen::demo::DemoKind::label`].
        name: String,
    },
    /// Cannot be recomputed from the record (e.g. an interactive ISD corrector session).
    Unavailable {
        /// Why, for the user.
        reason: String,
    },
}

impl Recipe {
    /// Short description for listings.
    pub fn describe(&self) -> String {
        match self {
            Recipe::Open {
                source,
                remove_dc: false,
            } => format!("open source {source}"),
            Recipe::Open {
                source,
                remove_dc: true,
            } => format!("open source {source}, DC removed"),
            Recipe::Op { operation, .. } => {
                let p = serde_json::to_string(&operation.params).unwrap_or_default();
                format!("{} {p}", operation.kind.name())
            }
            Recipe::Generate { spec } => format!("generate ({})", spec.cli_line()),
            Recipe::Demo { name } => format!("demo ({name})"),
            Recipe::Unavailable { reason } => format!("not replayable: {reason}"),
        }
    }

    /// `true` if replaying needs the parent document.
    pub fn needs_parent(&self) -> bool {
        matches!(self, Recipe::Op { .. })
    }
}

/// One document of the session's graph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NodeRecord {
    /// Id of the document when the session was saved (ids are renumbered on open).
    pub id: u64,
    /// Parent document (provenance).
    #[serde(default)]
    pub parent: Option<u64>,
    /// Window title.
    pub title: String,
    /// The operation record (`op + params` with the effective selection, G-3).
    pub op: OpRecord,
    /// How to recompute the samples.
    pub recipe: Recipe,
    /// Current parameters (Br, carrier, n-Ary… with their sources, G-5).
    #[serde(default)]
    pub params: SignalParams,
    /// Current V/H markers.
    #[serde(default)]
    pub selection: Selection,
    /// The window is open; `false`: closed, kept in the history (X-3), not opened again.
    #[serde(default = "yes")]
    pub open: bool,
    /// View state of the document window (application-defined JSON).
    #[serde(default, skip_serializing_if = "serde_json::Value::is_null")]
    pub view: serde_json::Value,
}

/// Depth of every node in the parent graph (0 for a root, or a node whose parent is not in
/// the graph), in linear time: each node is walked once (white → on the path → done).
/// `Err(id)` names a node on a parent cycle.
pub(crate) fn depths(
    nodes: impl Iterator<Item = (u64, Option<u64>)>,
) -> Result<std::collections::HashMap<u64, usize>, u64> {
    use std::collections::HashMap;
    let parent: HashMap<u64, Option<u64>> = nodes.collect();
    let mut depth: HashMap<u64, usize> = HashMap::with_capacity(parent.len());
    let mut on_path: std::collections::HashSet<u64> = Default::default();
    for &start in parent.keys() {
        if depth.contains_key(&start) {
            continue;
        }
        // Walk up until a node with a known depth, a root, or the path itself (cycle).
        let mut path = Vec::new();
        let mut cur = Some(start);
        let mut base = 0usize;
        while let Some(id) = cur {
            if let Some(&d) = depth.get(&id) {
                base = d + 1;
                break;
            }
            if !on_path.insert(id) {
                return Err(id);
            }
            path.push(id);
            cur = parent
                .get(&id)
                .copied()
                .flatten()
                .filter(|p| parent.contains_key(p));
        }
        // Assign from the top of the path down.
        for (k, id) in path.iter().rev().enumerate() {
            depth.insert(*id, base + k);
            on_path.remove(id);
        }
    }
    Ok(depth)
}

fn yes() -> bool {
    true
}

/// Placement of a window in the MDI area, relative to the area's top-left corner (points).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Placement {
    /// `[x, y, width, height]` of the restored (normal) rectangle.
    pub rect: [f32; 4],
    /// Maximized.
    #[serde(default)]
    pub maximized: bool,
    /// Collapsed to its title bar.
    #[serde(default)]
    pub collapsed: bool,
    /// Floating in its own OS window (G-10): `[x, y, width, height]` of that window in screen
    /// points (outer position, inner size); `rect` stays the docked rectangle it returns to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub floating: Option<[f32; 4]>,
}

/// A module window (PhasePlane, Spectrum, FSK dem, OFDM, …) on a document.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WindowRecord {
    /// Window kind (`"phaseplane"`, `"spectrum"`, `"harmonics"`, `"aof"`, `"fsk"`, `"bits"`,
    /// `"ofdm"`).
    pub kind: String,
    /// Document id (as in [`NodeRecord::id`]).
    pub doc: u64,
    /// Placement in the MDI area.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub placement: Option<Placement>,
    /// Window settings (application-defined JSON).
    #[serde(default)]
    pub state: serde_json::Value,
}

/// SA's session-wide last measurements (Info overlay).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SharedValues {
    /// Last Br.
    pub br: f64,
    /// Br was measured or entered (else `br` is SA's default 33.33).
    pub br_set: bool,
    /// Last carrier of the Harmonics window.
    #[serde(default)]
    pub sc: Option<f64>,
}

impl Default for SharedValues {
    fn default() -> Self {
        SharedValues {
            br: 33.33,
            br_set: false,
            sc: None,
        }
    }
}

/// A saved session.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Session {
    /// [`FORMAT`].
    pub format: String,
    /// Format version ([`VERSION`] when written by this program).
    pub version: u32,
    /// Program that wrote the file.
    #[serde(default)]
    pub writer: String,
    /// Source files.
    #[serde(default)]
    pub sources: Vec<SourceRecord>,
    /// Documents, parents before children.
    #[serde(default)]
    pub nodes: Vec<NodeRecord>,
    /// Module windows.
    #[serde(default)]
    pub windows: Vec<WindowRecord>,
    /// Br / Sc.
    #[serde(default)]
    pub shared: SharedValues,
    /// Active document.
    #[serde(default)]
    pub active: Option<u64>,
    /// Application-wide UI settings (application-defined JSON).
    #[serde(default, skip_serializing_if = "serde_json::Value::is_null")]
    pub ui: serde_json::Value,
}

impl Default for Session {
    fn default() -> Self {
        Session::new()
    }
}

impl Session {
    /// Empty session of the current version.
    pub fn new() -> Session {
        Session {
            format: FORMAT.to_string(),
            version: VERSION,
            writer: format!("Signals Analyzer {}", env!("CARGO_PKG_VERSION")),
            sources: Vec::new(),
            nodes: Vec::new(),
            windows: Vec::new(),
            shared: SharedValues::default(),
            active: None,
            ui: serde_json::Value::Null,
        }
    }

    /// Parse session JSON (checks `format` and `version` and the internal references).
    pub fn parse(text: &str) -> Result<Session, SessionError> {
        let v: serde_json::Value =
            serde_json::from_str(text).map_err(|e| SessionError::Format(e.to_string()))?;
        if v.get("format").and_then(|f| f.as_str()) != Some(FORMAT) {
            return Err(SessionError::Format(format!("no \"format\": \"{FORMAT}\"")));
        }
        let version = v
            .get("version")
            .and_then(|f| f.as_u64())
            .ok_or_else(|| SessionError::Format("no \"version\"".into()))?;
        if version > u64::from(VERSION) {
            return Err(SessionError::Version(version as u32));
        }
        let s: Session =
            serde_json::from_value(v).map_err(|e| SessionError::Format(e.to_string()))?;
        s.validate().map_err(SessionError::Format)?;
        Ok(s)
    }

    /// Internal consistency: unique node ids, source indices in range, parents of operations
    /// present in the session, no parent cycles.
    pub fn validate(&self) -> Result<(), String> {
        let mut ids = std::collections::HashSet::new();
        for n in &self.nodes {
            if !ids.insert(n.id) {
                return Err(format!("duplicate document id {}", n.id));
            }
        }
        if let Err(id) = depths(self.nodes.iter().map(|n| (n.id, n.parent))) {
            return Err(format!("document {id} is its own ancestor"));
        }
        for n in &self.nodes {
            match &n.recipe {
                Recipe::Open { source, .. } if *source >= self.sources.len() => {
                    return Err(format!("document {}: no source {source}", n.id));
                }
                Recipe::Op { .. } if n.parent.is_none_or(|p| !ids.contains(&p)) => {
                    return Err(format!(
                        "document {}: its parent is not in the session",
                        n.id
                    ));
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Pretty JSON.
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_default()
    }

    /// Read a session file. Relative source paths (a hand-edited or moved session) are taken
    /// relative to the session file's directory. A rooted path without a drive (`/data/a.wav`,
    /// `\data\a.wav`) is not relative to the session: on Windows it means the current drive's
    /// root (`Path::is_relative` is true for it there), so it is kept as written.
    pub fn load(path: &Path) -> Result<Session, SessionError> {
        let mut s = Session::parse(&std::fs::read_to_string(path)?)?;
        let dir = path.parent().unwrap_or(Path::new("."));
        for src in &mut s.sources {
            if src.path.is_relative() && !src.path.has_root() {
                src.path = dir.join(&src.path);
            }
        }
        Ok(s)
    }

    /// Write the session to `path` (through a temporary file, so a failed write never leaves
    /// a half-written session). Never over one of its own source files (G-2).
    pub fn save(&self, path: &Path) -> Result<(), SessionError> {
        if let Some(s) = self
            .sources
            .iter()
            .find(|s| sa_io::same_file(path, &s.path))
        {
            return Err(SessionError::WouldOverwriteSource(s.path.clone()));
        }
        // A fresh temporary next to the target (never an existing file), renamed over it.
        use std::io::Write;
        let dir = path.parent().unwrap_or(Path::new("."));
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "session".into());
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let mut attempt = 0u32;
        let (tmp, mut file) = loop {
            let tmp = dir.join(format!(
                ".{name}.{}.{stamp}.{attempt}.tmp",
                std::process::id()
            ));
            if let Some(s) = self
                .sources
                .iter()
                .find(|s| sa_io::same_file(&tmp, &s.path))
            {
                return Err(SessionError::WouldOverwriteSource(s.path.clone()));
            }
            match std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp)
            {
                Ok(f) => break (tmp, f),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && attempt < 100 => {
                    attempt += 1;
                }
                Err(e) => return Err(e.into()),
            }
        };
        let written = file
            .write_all(self.to_json().as_bytes())
            .and_then(|()| file.sync_all());
        drop(file);
        written
            .and_then(|()| std::fs::rename(&tmp, path))
            .inspect_err(|_| {
                let _ = std::fs::remove_file(&tmp);
            })?;
        Ok(())
    }

    /// Compute the fingerprints of the sources that have none (reads ≤ 2 MiB per file).
    /// Unreadable files keep `None` and are reported.
    pub fn fingerprint_sources(&mut self) -> Vec<(PathBuf, String)> {
        let mut errs = Vec::new();
        for s in &mut self.sources {
            if s.fingerprint.is_none() {
                match s.fingerprint_now(&s.path) {
                    Ok(f) => s.fingerprint = Some(f),
                    Err(e) => errs.push((s.path.clone(), e.to_string())),
                }
            }
        }
        errs
    }

    /// Status of every source at its saved path.
    pub fn check_sources(&self) -> Vec<SourceStatus> {
        self.sources.iter().map(|s| s.check_at(&s.path)).collect()
    }

    /// Node by (saved) id.
    pub fn node(&self, id: u64) -> Option<&NodeRecord> {
        self.nodes.iter().find(|n| n.id == id)
    }

    /// The open documents (windows to restore).
    pub fn open_ids(&self) -> Vec<u64> {
        self.nodes.iter().filter(|n| n.open).map(|n| n.id).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sa_analysis::OpKind;
    use serde_json::json;

    fn sample() -> Session {
        let mut s = Session::new();
        s.sources.push(SourceRecord {
            path: "/data/a.wav".into(),
            open: OpenSpec::wav(ChannelSelection::IQ),
            fingerprint: None,
            segment: None,
        });
        s.sources.push(SourceRecord {
            path: "/data/b.cf32".into(),
            open: OpenSpec::raw(&RawFormat {
                sample_type: SampleType::F32,
                interleaved_iq: true,
                sample_rate: 48000.0,
                data_start: 12,
                prescale: 2.0,
                ..RawFormat::default()
            }),
            fingerprint: None,
            segment: None,
        });
        s.nodes.push(NodeRecord {
            id: 0,
            parent: None,
            title: "a.wav".into(),
            op: OpRecord::new("open_wav", json!({"path": "/data/a.wav"})),
            recipe: Recipe::Open {
                source: 0,
                remove_dc: false,
            },
            params: SignalParams::default(),
            selection: Selection::default().with_freq(100.0, 200.0),
            open: true,
            view: json!({"fft": 2048}),
        });
        let mut op = Operation::new(OpKind::Shift);
        op.params.hz = Some(-150.5);
        s.nodes.push(NodeRecord {
            id: 3,
            parent: Some(0),
            title: "a.wav(s_-150.5)".into(),
            op: OpRecord::new("shift", json!({"hz": -150.5})),
            recipe: Recipe::Op {
                operation: op,
                selection: Selection::default().with_freq(100.0, 200.0),
                params: SignalParams::default(),
            },
            params: SignalParams::default(),
            selection: Selection::default().with_time(10, 20),
            open: false,
            view: serde_json::Value::Null,
        });
        s
    }

    #[test]
    fn aid_spec_round_trip() {
        let spec = OpenSpec::Aid {
            join_parts: true,
            sample_rate: Some(2.5e6),
        };
        let back: OpenSpec = serde_json::from_str(&serde_json::to_string(&spec).unwrap()).unwrap();
        assert_eq!(back, spec);
        assert_eq!(
            spec.how(),
            Ok(OpenHow::Aid {
                join_parts: true,
                sample_rate: Some(2.5e6)
            })
        );
        assert_eq!(spec.describe(), "Aaronia .aid, parts joined, 2500000 Hz");
        let min: OpenSpec = serde_json::from_str(r#"{"kind": "aid"}"#).unwrap();
        assert_eq!(
            min,
            OpenSpec::Aid {
                join_parts: false,
                sample_rate: None
            }
        );
    }

    #[test]
    fn json_round_trip_and_version_checks() {
        let s = sample();
        let text = s.to_json();
        assert!(text.contains("\"version\": 1"), "{text}");
        assert!(text.contains("\"format\": \"signals-analyzer-session\""));
        let back = Session::parse(&text).unwrap();
        assert_eq!(back, s);
        assert_eq!(back.open_ids(), vec![0]);
        // Newer version → refused with a clear message; other JSON → not a session.
        let newer = text.replace("\"version\": 1", "\"version\": 99");
        assert!(matches!(
            Session::parse(&newer),
            Err(SessionError::Version(99))
        ));
        assert!(matches!(
            Session::parse("{\"a\":1}"),
            Err(SessionError::Format(_))
        ));
        assert!(Session::parse("not json").is_err());
        // Broken references.
        let mut bad = s.clone();
        bad.nodes[0].recipe = Recipe::Open {
            source: 7,
            remove_dc: false,
        };
        assert!(Session::parse(&bad.to_json()).is_err());
        let mut bad = s.clone();
        bad.nodes.remove(0);
        assert!(Session::parse(&bad.to_json()).is_err(), "op without parent");
        // Parent cycle 0 → 3 → 0.
        let mut bad = s;
        bad.nodes[0].parent = Some(3);
        let e = Session::parse(&bad.to_json()).unwrap_err().to_string();
        assert!(e.contains("own ancestor"), "{e}");
    }

    /// Follow-up 4: depths in one pass; a long chain is linear, a cycle is named.
    #[test]
    fn depths_linear_and_cycles() {
        let d = depths([(0, None), (1, Some(0)), (2, Some(1)), (3, Some(9))].into_iter()).unwrap();
        assert_eq!((d[&0], d[&1], d[&2], d[&3]), (0, 1, 2, 0));
        let n = 200_000u64;
        let chain = (0..n).map(|i| (i, i.checked_sub(1)));
        let t = std::time::Instant::now();
        let d = depths(chain).unwrap();
        assert_eq!(d[&(n - 1)], (n - 1) as usize);
        assert!(
            t.elapsed() < std::time::Duration::from_secs(2),
            "{:?}",
            t.elapsed()
        );
        let e = depths([(0, Some(2)), (1, Some(0)), (2, Some(1)), (3, None)].into_iter());
        assert!(matches!(e, Err(0..=2)), "{e:?}");
        assert_eq!(depths([(7, Some(7))].into_iter()), Err(7));
    }

    #[test]
    fn relative_sources_resolve_against_the_session_dir() {
        let dir = std::env::temp_dir().join(format!("sa-session-rel-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        let mut s = sample();
        s.sources[0].path = PathBuf::from("rec/a.wav");
        let f = dir.join("sub").join("r.sasession");
        std::fs::write(&f, s.to_json()).unwrap();
        let back = Session::load(&f).unwrap();
        assert_eq!(back.sources[0].path, dir.join("sub").join("rec/a.wav"));
        assert_eq!(back.sources[1].path, PathBuf::from("/data/b.cf32"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn open_specs_round_trip() {
        for sel in [
            ChannelSelection::LEFT,
            ChannelSelection::RIGHT,
            ChannelSelection::IQ,
            ChannelSelection::Iq { i: 1, q: 0 },
        ] {
            assert_eq!(OpenSpec::wav(sel).how(), Ok(OpenHow::Wav(sel)));
        }
        let f = RawFormat {
            sample_type: SampleType::I24,
            endianness: Endianness::Big,
            interleaved_iq: false,
            sample_rate: 11025.5,
            data_start: 44,
            data_len: Some(1000),
            channels: 3,
            channel: 2,
            prescale: 0.5,
        };
        let spec = OpenSpec::raw(&f);
        assert_eq!(spec.how(), Ok(OpenHow::Raw(f)));
        let back: OpenSpec = serde_json::from_str(&serde_json::to_string(&spec).unwrap()).unwrap();
        assert_eq!(back, spec);
        assert!(spec.describe().contains("i24 BE"), "{}", spec.describe());
        let bad = OpenSpec::Raw {
            sample_type: "q7".into(),
            endianness: "little".into(),
            interleaved_iq: false,
            sample_rate: 1.0,
            data_start: 0,
            data_len: None,
            channels: 1,
            channel: 0,
            prescale: 1.0,
        };
        assert!(bad.how().is_err());
        // SigMF: recording / channel default to 0 (older-style minimal JSON).
        let spec = OpenSpec::Sigmf {
            recording: 1,
            channel: 2,
        };
        let back: OpenSpec = serde_json::from_str(&serde_json::to_string(&spec).unwrap()).unwrap();
        assert_eq!(back, spec);
        assert_eq!(
            spec.how(),
            Ok(OpenHow::Sigmf {
                recording: 1,
                channel: 2
            })
        );
        assert_eq!(spec.describe(), "SigMF, recording 2, channel 3");
        let min: OpenSpec = serde_json::from_str(r#"{"kind": "sigmf"}"#).unwrap();
        assert_eq!(
            min,
            OpenSpec::Sigmf {
                recording: 0,
                channel: 0
            }
        );
    }

    #[test]
    fn save_refuses_to_overwrite_a_source() {
        let dir = std::env::temp_dir().join(format!("sa-session-save-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let src = dir.join("src.wav");
        std::fs::write(&src, b"data").unwrap();
        let mut s = sample();
        s.sources[0].path = src.clone();
        assert!(matches!(
            s.save(&src),
            Err(SessionError::WouldOverwriteSource(_))
        ));
        assert_eq!(std::fs::read(&src).unwrap(), b"data");
        let out = dir.join("x.sasession");
        s.save(&out).unwrap();
        assert_eq!(Session::load(&out).unwrap(), s);
        let leftovers: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(leftovers.is_empty(), "{leftovers:?}");
        // Saving again over the session works (rename over an existing file).
        s.save(&out).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
