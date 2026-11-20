//! Background file loading through `sa-jobs` (the UI thread never decodes).

use std::ops::ControlFlow;
use std::path::PathBuf;

use sa_core::{OpRecord, Signal};
use sa_io::{ChannelSelection, Endianness, RawFile, RawFormat, WavFile, WavFormat};
use sa_jobs::{Cancelled, JobContext};
use serde_json::json;

use crate::overview::{self, Overview};

/// How to decode a file.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LoadSource {
    /// WAV with a channel selection.
    Wav(ChannelSelection),
    /// Headerless samples ("Open As Data").
    Raw(RawFormat),
}

/// Result of a background job.
#[derive(Debug)]
pub enum JobResult {
    /// WAV header parsed; the UI decides which channel(s) to load.
    Probed { path: PathBuf, format: WavFormat },
    /// Signal decoded.
    Loaded(Box<Loaded>),
}

/// A decoded signal ready to become a document.
#[derive(Debug)]
pub struct Loaded {
    pub signal: Signal,
    pub overview: Overview,
    pub op: OpRecord,
    pub title: String,
    /// Extra lines for the info panel (codec, chunks, ...).
    pub details: Vec<(String, String)>,
}

/// Value of a finished job; `Err` is a user-facing error message.
pub type JobValue = Result<JobResult, String>;

/// Return type of a job closure: `Err(Cancelled)` on cancellation.
pub type JobBody = Result<JobValue, Cancelled>;

/// Parse a WAV header.
pub fn probe(path: PathBuf, _ctx: &JobContext) -> JobBody {
    Ok(WavFile::open(&path)
        .map(|w| JobResult::Probed {
            path: path.clone(),
            format: w.format().clone(),
        })
        .map_err(|e| format!("{}: {e}", path.display())))
}

/// Decode a file and compute its overview.
pub fn load(path: PathBuf, source: LoadSource, ctx: &JobContext) -> JobBody {
    // Decoding is ~90 % of the work; the overview the rest.
    let mut progress = |f: f32| {
        ctx.set_progress(0.9 * f);
        if ctx.is_cancelled() {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    };
    let res = match source {
        LoadSource::Wav(sel) => WavFile::open(&path).and_then(|w| {
            let f = w.format();
            let details = vec![
                (
                    "Codec".to_string(),
                    format!("{} (format tag 0x{:04X})", f.codec, f.raw_format_tag),
                ),
                ("Channels in file".into(), f.channels.to_string()),
                ("Bits per sample".into(), f.bits_per_sample.to_string()),
                ("Chunks".into(), f.chunks.join(", ")),
            ];
            let sig = w.read_signal_with_progress(sel, &mut progress)?;
            let sel_json = match sel {
                ChannelSelection::Single(c) => json!({"channel": c}),
                ChannelSelection::Iq { i, q } => json!({"iq": [i, q]}),
            };
            Ok((
                sig,
                OpRecord::new("open_wav", json!({"path": path, "selection": sel_json})),
                details,
            ))
        }),
        LoadSource::Raw(fmt) => RawFile::open(&path, fmt).and_then(|r| {
            let details = vec![("File size".to_string(), format!("{} bytes", r.file_len()))];
            let sig = r.read_signal_with_progress(&mut progress)?;
            Ok((
                sig,
                OpRecord::new(
                    "open_raw",
                    json!({
                        "path": path,
                        "sample_type": fmt.sample_type.name(),
                        "endianness": match fmt.endianness {
                            Endianness::Little => "little",
                            Endianness::Big => "big",
                        },
                        "interleaved_iq": fmt.interleaved_iq,
                        "sample_rate": fmt.sample_rate,
                    }),
                ),
                details,
            ))
        }),
    };
    let (signal, op, details) = match res {
        Ok(v) => v,
        Err(sa_io::Error::Cancelled) => return Err(Cancelled),
        Err(e) => return Ok(Err(format!("{}: {e}", path.display()))),
    };
    ctx.check()?;
    let overview = overview::compute(
        &signal.samples,
        signal.info.sample_rate,
        overview::DEFAULT_BUCKETS,
    );
    let title = signal.info.source.clone();
    Ok(Ok(JobResult::Loaded(Box::new(Loaded {
        signal,
        overview,
        op,
        title,
        details,
    }))))
}
