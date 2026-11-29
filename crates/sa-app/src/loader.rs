//! Background file loading through `sa-jobs` (the UI thread never decodes).

use std::ops::ControlFlow;
use std::path::PathBuf;

use sa_analysis::measure::{self, AdpParams, AdpResult, FreqMeasurement};
use sa_analysis::ops::TITLE_SEP;
use sa_analysis::{OpError, OpKind, Operation};
use sa_core::{DocId, OpRecord, Samples, Selection, Signal, SignalParams};
use sa_dsp::spectrum::{
    DEFAULT_MIN_PROMINENCE_DB, PeakRanking, PowerSpectrum, SpectralPeak, WelchParams,
};
use sa_io::{
    ChannelSelection, Endianness, RawFile, RawFormat, SampleType, WavFile, WavFormat,
    WavSampleFormat,
};
use sa_jobs::{Cancelled, JobContext};
use serde_json::json;

use crate::overview::{self, Overview};
use crate::plot_util::Pyramid;

/// Which view a new document window opens with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OpenAs {
    /// The sonogram (default).
    #[default]
    Sonogram,
    /// The WaveForm view (results of WF functions, G-3).
    Wave,
    /// The ACF (lag) view.
    Lag,
}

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
    /// Signal decoded, or produced by an operation (`Loaded::parent` set).
    Loaded(Box<Loaded>),
    /// A file was written (Save As).
    Saved(PathBuf),
    /// Playback buffer ready (mono, at the device rate). `generation` identifies the
    /// request (stale results are dropped); `truncated` if it was cut to 10 minutes.
    Audio {
        doc: DocId,
        generation: u64,
        buf: Vec<f32>,
        truncated: bool,
        device: crate::audio::DeviceConfig,
    },
    /// A spectrum for the Spectrum window `win` (request number `request`) with its peak lists
    /// ranked by prominence and by level.
    Spectrum {
        win: u64,
        request: u64,
        spec: PowerSpectrum,
        peaks: SpectrumPeaks,
    },
    /// Measurement of Freq of document `doc`.
    Measured { doc: DocId, m: FreqMeasurement },
    /// ADP of document `doc`.
    Adp { doc: DocId, r: AdpResult },
    /// CCF of the fragment `frag` of document `doc` (overlay of its WF window).
    Ccf {
        doc: DocId,
        frag: (usize, usize),
        values: std::sync::Arc<[f32]>,
        pyr: Pyramid,
    },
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
    /// Parent document for results of operations (G-3).
    pub parent: Option<DocId>,
    /// Signal parameters (G-5), propagated from the parent.
    pub params: SignalParams,
    /// Initial view of the window.
    pub open_as: OpenAs,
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
        parent: None,
        params: SignalParams::default(),
        open_as: OpenAs::Sonogram,
    }))))
}

/// Progress callback for `sa-dsp` that forwards to a job (scaled to `[0, scale]`) and
/// requests cancellation when the job is stopped.
fn job_progress(ctx: &JobContext, scale: f32) -> impl Fn(f32) -> ControlFlow<()> + Sync + '_ {
    move |f| {
        ctx.set_progress(scale * f);
        if ctx.is_cancelled() {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    }
}

/// Input of an operation job: a snapshot of the parent document (samples are shared, never
/// copied or modified).
#[derive(Debug, Clone)]
pub struct OpInput {
    pub parent: DocId,
    pub parent_title: String,
    pub signal: Signal,
    pub selection: Selection,
    pub params: SignalParams,
    /// View of the result window (ACF results always open as the lag view).
    pub open_as: OpenAs,
}

/// Run a signal-preparation operation in the background (G-3, G-6).
pub fn run_op(op: Operation, input: OpInput, ctx: &JobContext) -> JobBody {
    let progress = job_progress(ctx, 0.95);
    let d = match op.apply(&input.signal, &input.selection, &input.params, &progress) {
        Ok(d) => d,
        Err(OpError::Cancelled) => return Err(Cancelled),
        Err(OpError::Invalid(m)) => return Ok(Err(format!("{}: {m}", op.kind.label()))),
    };
    ctx.check()?;
    let overview = overview::compute(
        &d.signal.samples,
        d.signal.info.sample_rate,
        overview::DEFAULT_BUCKETS,
    );
    let details = vec![
        ("Operation".to_string(), d.record.name.clone()),
        ("Parameters".to_string(), d.record.params.to_string()),
        ("Derived from".to_string(), input.parent_title.clone()),
    ];
    Ok(Ok(JobResult::Loaded(Box::new(Loaded {
        title: format!("{}{TITLE_SEP}{}", input.parent_title, d.label),
        signal: d.signal,
        overview,
        op: d.record,
        details,
        parent: Some(input.parent),
        params: d.params,
        open_as: if op.kind == OpKind::Acf {
            OpenAs::Lag
        } else {
            input.open_as
        },
    }))))
}

fn op_err(what: &str, e: OpError) -> Result<JobValue, Cancelled> {
    match e {
        OpError::Cancelled => Err(Cancelled),
        OpError::Invalid(m) => Ok(Err(format!("{what}: {m}"))),
    }
}

/// Peak lists of a spectrum, computed in the job (they scan the whole spectrum).
#[derive(Debug, Clone, Default)]
pub struct SpectrumPeaks {
    /// By prominence (at least the default minimum prominence).
    pub prominence: Vec<SpectralPeak>,
    /// By level (all local maxima).
    pub level: Vec<SpectralPeak>,
}

/// Longest peak list kept per ranking.
pub const MAX_PEAKS: usize = 50;

/// SP-1 spectrum of a selection for a Spectrum window, with its peak lists in the H band.
pub fn run_spectrum(
    win: u64,
    request: u64,
    signal: Signal,
    sel: Selection,
    params: WelchParams,
    ctx: &JobContext,
) -> JobBody {
    let progress = job_progress(ctx, 0.9);
    let spec = match measure::spectrum(&signal, &sel, &params, &progress) {
        Ok(s) => s,
        Err(e) => return op_err("Spectrum", e),
    };
    ctx.check()?;
    let peaks = SpectrumPeaks {
        prominence: spec.peaks_by(
            MAX_PEAKS,
            sel.freq,
            None,
            PeakRanking::Prominence,
            DEFAULT_MIN_PROMINENCE_DB,
        ),
        level: spec.peaks_by(
            MAX_PEAKS,
            sel.freq,
            None,
            PeakRanking::Level,
            f64::NEG_INFINITY,
        ),
    };
    Ok(Ok(JobResult::Spectrum {
        win,
        request,
        spec,
        peaks,
    }))
}

/// C-3 Measurement of Freq.
pub fn run_measure(doc: DocId, signal: Signal, sel: Selection, ctx: &JobContext) -> JobBody {
    let progress = job_progress(ctx, 1.0);
    match measure::measure_freq(&signal, &sel, &progress) {
        Ok(m) => Ok(Ok(JobResult::Measured { doc, m })),
        Err(e) => op_err("Measurement of Freq", e),
    }
}

/// B-2 ADP.
pub fn run_adp(doc: DocId, signal: Signal, sel: Selection, ctx: &JobContext) -> JobBody {
    let progress = job_progress(ctx, 1.0);
    match measure::adp(&signal, &sel, &AdpParams::default(), &progress) {
        Ok(r) => Ok(Ok(JobResult::Adp { doc, r })),
        Err(e) => op_err("ADP", e),
    }
}

/// T-22 CCF for the WF overlay (W-7): the registry operation, plus a min/max pyramid.
pub fn run_ccf(doc: DocId, signal: Signal, sel: Selection, ctx: &JobContext) -> JobBody {
    let progress = job_progress(ctx, 0.95);
    let op = Operation::new(OpKind::Ccf);
    let d = match op.apply(&signal, &sel, &SignalParams::default(), &progress) {
        Ok(d) => d,
        Err(e) => return op_err("CCF", e),
    };
    ctx.check()?;
    let frag = sel
        .time_clamped(signal.info.len)
        .unwrap_or((0, signal.info.len));
    // The CCF is always real; keep its shared buffer (no copy).
    let values: std::sync::Arc<[f32]> = match d.signal.samples {
        sa_core::Samples::Real(v) => v,
        sa_core::Samples::Complex(_) => std::sync::Arc::from(Vec::new()),
    };
    let pyr = Pyramid::build(values.len(), |i| values[i]);
    Ok(Ok(JobResult::Ccf {
        doc,
        frag,
        values,
        pyr,
    }))
}

/// File formats of Save As (E-1, C-1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SaveFormat {
    /// WAV 32-bit float (lossless).
    #[default]
    WavF32,
    /// WAV 16-bit PCM.
    WavPcm16,
    /// RAW little-endian float32.
    RawF32,
    /// RAW little-endian int16.
    RawI16,
}

impl SaveFormat {
    pub const ALL: [SaveFormat; 4] = [
        SaveFormat::WavF32,
        SaveFormat::WavPcm16,
        SaveFormat::RawF32,
        SaveFormat::RawI16,
    ];

    pub fn label(self) -> &'static str {
        match self {
            SaveFormat::WavF32 => "WAV, 32-bit float",
            SaveFormat::WavPcm16 => "WAV, 16-bit PCM",
            SaveFormat::RawF32 => "RAW, 32-bit float (little-endian)",
            SaveFormat::RawI16 => "RAW, 16-bit signed (little-endian)",
        }
    }

    pub fn extension(self) -> &'static str {
        match self {
            SaveFormat::WavF32 | SaveFormat::WavPcm16 => "wav",
            SaveFormat::RawF32 | SaveFormat::RawI16 => "raw",
        }
    }
}

/// Write a signal (E-1): real → mono, I/Q → stereo WAV (L = I, R = Q) / interleaved RAW.
pub fn save(
    path: PathBuf,
    samples: Samples,
    sample_rate: f64,
    format: SaveFormat,
    ctx: &JobContext,
) -> JobBody {
    ctx.check()?;
    let r = match format {
        SaveFormat::WavF32 => {
            sa_io::write_wav_file(&path, &samples, sample_rate, WavSampleFormat::Float32)
        }
        SaveFormat::WavPcm16 => {
            sa_io::write_wav_file(&path, &samples, sample_rate, WavSampleFormat::Pcm16)
        }
        SaveFormat::RawF32 | SaveFormat::RawI16 => (|| {
            use std::io::Write;
            let t = if format == SaveFormat::RawF32 {
                SampleType::F32
            } else {
                SampleType::I16
            };
            let mut w = std::io::BufWriter::new(std::fs::File::create(&path)?);
            sa_io::write_raw(&mut w, &samples, t, Endianness::Little)?;
            w.flush()?;
            // Sidecar with the exact SR and format; Open As Data prefills from it.
            sa_io::write_sidecar(
                &path,
                &RawFormat {
                    sample_type: t,
                    endianness: Endianness::Little,
                    interleaved_iq: matches!(samples, Samples::Complex(_)),
                    sample_rate,
                },
            )
        })(),
    };
    Ok(r.map(|()| JobResult::Saved(path.clone()))
        .map_err(|e| format!("{}: {e}", path.display())))
}

/// Prepare the playback buffer (T-2): query the output device, then resample.
pub fn prepare_audio(
    doc: DocId,
    generation: u64,
    samples: Samples,
    range: (usize, usize),
    sample_rate: f64,
    ctx: &JobContext,
) -> JobBody {
    let device = match crate::audio::device_config() {
        Ok(d) => d,
        Err(e) => return Ok(Err(format!("Play: {e}"))),
    };
    ctx.check()?;
    let progress = job_progress(ctx, 1.0);
    let (buf, truncated) =
        crate::audio::prepare(&samples, range, sample_rate, device.rate(), &progress)
            .map_err(|_| Cancelled)?;
    Ok(Ok(JobResult::Audio {
        doc,
        generation,
        buf,
        truncated,
        device,
    }))
}
