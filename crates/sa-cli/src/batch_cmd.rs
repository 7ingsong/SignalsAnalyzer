//! `sa batch`: one read-only operation over many recordings, one table row per file.
//!
//! `--op info` reads only headers and metadata (never the samples), so it is cheap on multi-GB
//! recordings. `--op classify` loads at most the first `--duration` seconds of each file
//! (default: twice `--max-segment`, at least 60 s) so memory stays bounded, then runs the
//! auto-classifier (K-1…K-4) on it. Errors are per file: they go into the `error` column and
//! never stop the batch (unless `--fail-fast`), but the exit status is then non-zero.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use anyhow::{Context, Result, bail};
use clap::{Args, ValueEnum};
use sa_analysis::classify::{self, ClassifyParams};
use sa_io::{ChannelSelection, RawFile};

use crate::{
    RawArgs, SegArgs, cli_selection, load_signal, op_error, open_aid, open_sigmf, open_wav,
    parse_pair, raw_format, wav_is_iq,
};

/// The operation run on every file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum BatchOp {
    /// Format, kind, rate, centre, length (headers only, no samples are read).
    Info,
    /// `info` plus the auto-classifier's class, confidence and key parameters.
    Classify,
}

/// Output format of the table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum BatchFormat {
    /// Aligned plain-text columns.
    Table,
    /// RFC 4180 CSV (LF line ends).
    Csv,
    /// JSON array of objects, one per file.
    Json,
}

#[derive(Debug, Args)]
pub struct BatchArgs {
    /// Files and/or directories. A directory contributes the files with a known extension
    /// (.wav, .sigmf-meta, .sigmf, .aid; with a data option such as --type or --raw also the raw
    /// extensions .cf32, .cs16, .iq, .raw…), sorted by path. Files named here are always used.
    #[arg(required = true, value_name = "PATH")]
    paths: Vec<PathBuf>,
    /// Descend into sub-directories.
    #[arg(short, long)]
    recursive: bool,
    /// Extensions picked from directories, comma separated, without the dot (replaces the
    /// default list), e.g. `--ext wav,aid`. A `.sigmf-data` is replaced by its `.sigmf-meta`.
    #[arg(long, value_delimiter = ',', value_name = "EXT,...")]
    ext: Vec<String>,
    /// Operation run on each file.
    #[arg(long, value_enum, default_value_t = BatchOp::Info)]
    op: BatchOp,
    /// Output format.
    #[arg(long, value_enum, default_value_t = BatchFormat::Table)]
    format: BatchFormat,
    /// Write the result here instead of stdout.
    #[arg(short, long, value_name = "FILE")]
    output: Option<PathBuf>,
    /// Files processed at the same time (classify is CPU heavy; the output order does not
    /// depend on it). Memory grows with N: classify holds up to ~600 MB of samples per file.
    #[arg(short, long, default_value_t = 1, value_name = "N")]
    jobs: usize,
    /// Stop at the first file that fails (default: keep going and report it in its row).
    #[arg(long)]
    fail_fast: bool,
    #[command(flatten)]
    raw: RawArgs,
    /// classify: segment read from each file (default: the first 2 x --max-segment seconds,
    /// at least 60 s; `--start` / `--duration` as in `sa classify`). Ignored by info.
    #[command(flatten)]
    seg: SegArgs,
    /// classify: WAV channel to load (0 = L) or SigMF channel; ignored with --iq.
    #[arg(long, default_value_t = 0)]
    channel: u16,
    /// classify: V markers, time interval A:B in seconds of the loaded segment.
    #[arg(long = "t", value_name = "A:B", value_parser = parse_pair, allow_hyphen_values = true)]
    time: Option<(f64, f64)>,
    /// classify: H markers, frequency band LO:HI in Hz.
    #[arg(long = "f", value_name = "LO:HI", value_parser = parse_pair, allow_hyphen_values = true)]
    freq: Option<(f64, f64)>,
    /// classify: longest segment analysed, s.
    #[arg(long = "max-segment", value_name = "SECONDS", default_value_t = 30.0)]
    max_segment: f64,
}

/// What the headers of a recording say.
#[derive(Debug, Clone, PartialEq)]
struct FileSummary {
    format: String,
    complex: bool,
    /// Channels of a WAV (empty for other formats).
    channels: Option<u16>,
    /// The exact rate the signal is loaded with (as `sa classify` sees it).
    sample_rate: f64,
    centre_hz: Option<f64>,
    frames: u64,
    /// Bytes of one frame in memory once decoded (4 real, 8 complex).
    decoded_frame_bytes: u64,
    /// Size on disk of the file holding the samples.
    size_bytes: u64,
    start_utc: Option<String>,
}

/// One table cell.
#[derive(Debug, Clone, PartialEq)]
enum Cell {
    Empty,
    Text(String),
    Int(u64),
    /// Shortest exact decimal.
    Float(f64),
    /// Fixed number of decimals.
    Fixed(f64, usize),
}

impl Cell {
    fn is_number(&self) -> bool {
        matches!(self, Cell::Int(_) | Cell::Float(_) | Cell::Fixed(..))
    }

    fn opt_float(v: Option<f64>) -> Cell {
        v.filter(|x| x.is_finite()).map_or(Cell::Empty, Cell::Float)
    }

    fn text(&self) -> String {
        match self {
            Cell::Empty => String::new(),
            Cell::Text(s) => s.clone(),
            Cell::Int(n) => n.to_string(),
            Cell::Float(x) if x.is_finite() => x.to_string(),
            Cell::Fixed(x, d) if x.is_finite() => format!("{x:.d$}"),
            Cell::Float(_) | Cell::Fixed(..) => String::new(),
        }
    }

    fn json(&self) -> String {
        match self {
            Cell::Empty => "null".into(),
            Cell::Text(s) => serde_json::to_string(s).unwrap_or_else(|_| "null".into()),
            _ => {
                let t = self.text();
                if t.is_empty() { "null".into() } else { t }
            }
        }
    }
}

struct Row {
    cells: Vec<Cell>,
    failed: bool,
}

const INFO_COLUMNS: [&str; 11] = [
    "file",
    "format",
    "kind",
    "channels",
    "sample_rate_hz",
    "centre_hz",
    "samples",
    "duration_s",
    "size_bytes",
    "start_utc",
    "error",
];

/// Columns of `--op classify`: the info columns (without `error`), the result, `error`.
const CLASSIFY_EXTRA: [&str; 5] = ["class", "confidence", "br_baud", "carrier_hz", "n_ary"];

fn columns(op: BatchOp) -> Vec<&'static str> {
    let mut v: Vec<&'static str> = INFO_COLUMNS[..INFO_COLUMNS.len() - 1].to_vec();
    if op == BatchOp::Classify {
        v.extend(CLASSIFY_EXTRA);
    }
    v.push("error");
    v
}

pub fn run(a: &BatchArgs, out: &mut impl Write) -> Result<()> {
    if a.jobs == 0 {
        bail!("--jobs must be at least 1");
    }
    if a.op == BatchOp::Classify && !(a.max_segment.is_finite() && a.max_segment > 0.0) {
        bail!("--max-segment must be a positive number of seconds");
    }
    let files = collect_files(a);
    if files.is_empty() {
        eprintln!("note: no files found");
    }
    let rows = process_all(a, &files);
    let failed = rows.iter().filter(|r| r.failed).count();
    // Columns 2 and 3 are `kind` and `channels` (see INFO_COLUMNS).
    let stereo_real = rows
        .iter()
        .filter(|r| {
            !r.failed
                && r.cells.get(2) == Some(&Cell::Text("real".into()))
                && r.cells.get(3) == Some(&Cell::Int(2))
        })
        .count();
    if stereo_real > 0 {
        eprintln!(
            "note: {stereo_real} stereo WAV file(s) are read as real (left channel only): \
             nothing in them says I/Q. Add --iq if L and R are I and Q."
        );
    }
    let text = render(a.format, &columns(a.op), &rows);
    match &a.output {
        Some(p) => std::fs::write(p, text).with_context(|| format!("writing {}", p.display()))?,
        None => out.write_all(text.as_bytes())?,
    }
    eprintln!("{} files, {failed} failed", rows.len());
    if failed > 0 {
        bail!("{failed} of {} files failed", rows.len());
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Discovery

fn extension(p: &Path) -> String {
    p.extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default()
}

/// A file of the batch; `scan_error` is set for a directory or entry that could not be read
/// (it becomes an error row, the batch goes on).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Entry {
    path: PathBuf,
    scan_error: Option<String>,
}

impl Entry {
    fn file(path: PathBuf) -> Entry {
        Entry {
            path,
            scan_error: None,
        }
    }
}

/// Files of the batch, sorted by path, without duplicates.
fn collect_files(a: &BatchArgs) -> Vec<Entry> {
    let exts: Vec<String> = if a.ext.is_empty() {
        let mut v: Vec<String> = ["wav", "sigmf-meta", "sigmf", "aid"]
            .map(String::from)
            .to_vec();
        if a.raw.any_data_option() {
            v.extend(
                [
                    "raw", "iq", "cf32", "cf64", "cs16", "cs8", "cu8", "bin", "u8", "i8", "i16",
                    "f32",
                ]
                .map(String::from),
            );
        }
        v
    } else {
        a.ext
            .iter()
            .map(|e| e.trim().trim_start_matches('.').to_ascii_lowercase())
            .collect()
    };
    let mut files = Vec::new();
    for p in &a.paths {
        if p.is_dir() {
            walk(p, a.recursive, &exts, &mut files);
        } else {
            files.push(Entry::file(p.clone()));
        }
    }
    // A `.sigmf-data` is its `.sigmf-meta` (one row per recording, not two), unless data
    // options say it is read as raw samples.
    if !a.raw.forced_raw() {
        for f in &mut files {
            if f.scan_error.is_none() && extension(&f.path) == "sigmf-data" {
                let meta = f.path.with_extension("sigmf-meta");
                if meta.is_file() {
                    f.path = meta;
                }
            }
        }
    }
    files.sort();
    files.dedup();
    if a.raw.join_parts {
        // The parts that are really joined to an earlier part of the batch are read as part
        // of it: not rows of their own. What is joined is what opening says (contiguity
        // checked); a file that does not open stays a row with its error.
        let canon = |p: &Path| p.canonicalize().unwrap_or_else(|_| p.to_path_buf());
        let mut joined = std::collections::HashSet::new();
        for f in files.iter().filter(|f| f.scan_error.is_none()) {
            if a.raw.is_aid(&f.path)
                && let Ok(af) = open_aid(&f.path, &a.raw)
            {
                joined.extend(af.info().files.iter().skip(1).map(|p| canon(p)));
            }
        }
        files.retain(|f| f.scan_error.is_some() || !joined.contains(&canon(&f.path)));
    }
    files
}

fn walk(dir: &Path, recursive: bool, exts: &[String], out: &mut Vec<Entry>) {
    let fail = |out: &mut Vec<Entry>, p: &Path, what: &str, e: std::io::Error| {
        out.push(Entry {
            path: p.to_path_buf(),
            scan_error: Some(format!("{what} {}: {e}", p.display())),
        });
    };
    let rd = match std::fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(e) => return fail(out, dir, "reading directory", e),
    };
    for e in rd {
        let e = match e {
            Ok(e) => e,
            Err(e) => {
                fail(out, dir, "reading directory", e);
                continue;
            }
        };
        let p = e.path();
        let name = e.file_name().to_string_lossy().into_owned();
        // `._x.wav`: macOS AppleDouble companions, not recordings.
        if name.starts_with("._") {
            continue;
        }
        match e.file_type() {
            Err(err) => fail(out, &p, "reading", err),
            Ok(ft) if ft.is_dir() => {
                if recursive {
                    walk(&p, recursive, exts, out);
                }
            }
            Ok(_) => {
                if p.is_file() && exts.contains(&extension(&p)) {
                    out.push(Entry::file(p));
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Running

fn process_all(a: &BatchArgs, files: &[Entry]) -> Vec<Row> {
    let n = files.len();
    let results: Mutex<Vec<Option<Row>>> = Mutex::new((0..n).map(|_| None).collect());
    let next = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    let work = || {
        while !stop.load(Ordering::Relaxed) {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= n {
                break;
            }
            let row = process_file(a, &files[i]);
            if row.failed && a.fail_fast {
                stop.store(true, Ordering::Relaxed);
            }
            results.lock().unwrap_or_else(|e| e.into_inner())[i] = Some(row);
        }
    };
    // Always on worker threads (also for one job): the analyses need more stack than the
    // main thread's, and a stack overflow cannot be caught.
    std::thread::scope(|s| {
        for _ in 0..a.jobs.min(n) {
            std::thread::Builder::new()
                .stack_size(32 << 20)
                .spawn_scoped(s, work)
                .expect("spawn worker");
        }
    });
    let mut rows = Vec::new();
    for r in results.into_inner().unwrap_or_else(|e| e.into_inner()) {
        let Some(r) = r else { break };
        let failed = r.failed;
        rows.push(r);
        if failed && a.fail_fast {
            break;
        }
    }
    rows
}

fn process_file(a: &BatchArgs, entry: &Entry) -> Row {
    let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| process_cells(a, entry)))
        .unwrap_or_else(|_| Outcome::fail(a.op, "internal error (panic) while processing"));
    let mut cells = vec![Cell::Text(entry.path.display().to_string())];
    cells.extend(out.cells);
    let failed = out.error.is_some();
    cells.push(out.error.map_or(Cell::Empty, |e| Cell::Text(one_line(&e))));
    Row { cells, failed }
}

fn one_line(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The cells between `file` and `error`, and the error.
struct Outcome {
    cells: Vec<Cell>,
    error: Option<String>,
}

impl Outcome {
    fn fail(op: BatchOp, msg: &str) -> Outcome {
        Outcome {
            cells: vec![Cell::Empty; columns(op).len() - 2],
            error: Some(msg.to_string()),
        }
    }
}

fn process_cells(a: &BatchArgs, entry: &Entry) -> Outcome {
    if let Some(e) = &entry.scan_error {
        return Outcome::fail(a.op, e);
    }
    let file = &entry.path;
    let s = match summarize(file, &a.raw) {
        Ok(s) => s,
        Err(e) => return Outcome::fail(a.op, &format!("{e:#}")),
    };
    let mut cells = vec![
        Cell::Text(s.format.clone()),
        Cell::Text(if s.complex { "complex" } else { "real" }.into()),
        s.channels.map_or(Cell::Empty, |c| Cell::Int(c.into())),
        Cell::Float(s.sample_rate),
        Cell::opt_float(s.centre_hz),
        Cell::Int(s.frames),
        Cell::Fixed(s.frames as f64 / s.sample_rate, 6),
        Cell::Int(s.size_bytes),
        s.start_utc.clone().map_or(Cell::Empty, Cell::Text),
    ];
    let mut error = None;
    if a.op == BatchOp::Classify {
        match classify_cells(a, file, &s) {
            Ok(c) => cells.extend(c),
            Err(e) => {
                // The info columns stay; only the classify columns are empty.
                cells.resize(cells.len() + CLASSIFY_EXTRA.len(), Cell::Empty);
                error = Some(format!("{e:#}"));
            }
        }
    }
    Outcome { cells, error }
}

/// Seconds read from each file by `classify` when the user gave no `--duration`: twice
/// `--max-segment` (at least 60 s), but never more than what decodes into
/// [`sa_io::DECODED_BUDGET_BYTES`] at the file's rate and sample size.
fn default_read_secs(max_segment: f64, s: &FileSummary) -> f64 {
    let wanted = (2.0 * max_segment).max(60.0);
    let fits = sa_io::DECODED_BUDGET_BYTES as f64 / (s.sample_rate * s.decoded_frame_bytes as f64);
    wanted.min(fits)
}

fn classify_cells(a: &BatchArgs, file: &Path, sum: &FileSummary) -> Result<Vec<Cell>> {
    let mut seg = a.seg;
    if seg.duration.is_none() {
        seg.duration = Some(default_read_secs(a.max_segment, sum));
    }
    let raw = a.raw.with_segment(&seg);
    let sig = load_signal(&file.to_path_buf(), &raw, a.channel)?;
    let sel = cli_selection(sig.info.sample_rate, a.time, a.freq);
    let p = ClassifyParams {
        max_segment_s: a.max_segment,
    };
    let r = classify::classify(&sig, &sel, &p, &sa_dsp::no_progress)
        .map_err(|e| op_error("Classify", e))?;
    Ok(vec![
        Cell::Text(r.label.clone()),
        Cell::Fixed(r.confidence, 3),
        Cell::opt_float(r.params.br),
        Cell::opt_float(r.params.carrier),
        r.params.n_ary.map_or(Cell::Empty, |n| Cell::Int(n.into())),
    ])
}

/// What the headers of `file` say, read the way `sa classify` / `sa info` open it (SigMF, `.aid`,
/// raw data, else WAV), without reading the samples.
fn summarize(file: &Path, r: &RawArgs) -> Result<FileSummary> {
    let size = |p: &Path| std::fs::metadata(p).map_or(0, |m| m.len());
    if r.is_sigmf(file) {
        let rec = open_sigmf(file, r)?;
        let m = &rec.meta;
        return Ok(FileSummary {
            format: format!("SigMF {}", m.datatype),
            complex: m.datatype.complex,
            channels: None,
            sample_rate: rec.extent().sample_rate,
            centre_hz: m.centre_frequency(),
            frames: rec.frames(),
            decoded_frame_bytes: rec.extent().decoded_frame_bytes,
            size_bytes: size(&rec.data_path),
            start_utc: m.captures.first().and_then(|c| c.datetime.clone()),
        });
    }
    if r.is_aid(file) {
        let f = open_aid(file, r)?;
        let i = f.info();
        return Ok(FileSummary {
            format: "Aaronia .aid, 24 bit I/Q".into(),
            complex: true,
            channels: None,
            sample_rate: i.sample_rate,
            centre_hz: i.center_hz,
            frames: i.frames,
            decoded_frame_bytes: f.extent().decoded_frame_bytes,
            size_bytes: i.file_len,
            start_utc: None,
        });
    }
    if r.is_raw(file) {
        let fmt = raw_format(file, r)?;
        let f = RawFile::open(file, fmt).with_context(|| format!("opening {}", file.display()))?;
        return Ok(FileSummary {
            format: fmt.short_description(),
            complex: fmt.interleaved_iq,
            channels: None,
            sample_rate: fmt.sample_rate,
            decoded_frame_bytes: f.extent().decoded_frame_bytes,
            centre_hz: sa_io::RawHints::from_path(file).center_hz,
            frames: f.frames(),
            size_bytes: f.file_len() as u64,
            start_utc: None,
        });
    }
    let w = open_wav(file)?;
    let f = w.format();
    let complex = r.iq || (!r.no_iq && wav_is_iq(&w));
    if complex && f.channels < 2 {
        bail!(
            "I/Q needs a file with at least 2 channels, this one has {}",
            f.channels
        );
    }
    let sel = if complex {
        ChannelSelection::IQ
    } else {
        ChannelSelection::Single(0)
    };
    let e = w.extent(sel);
    Ok(FileSummary {
        format: f.short_description(),
        complex,
        channels: Some(f.channels),
        sample_rate: e.sample_rate,
        centre_hz: f.center_hz().filter(|c| *c > 0.0),
        frames: e.frames,
        decoded_frame_bytes: e.decoded_frame_bytes,
        size_bytes: size(file),
        start_utc: f.start_utc().map(String::from),
    })
}

// ---------------------------------------------------------------------------------------------
// Output

fn render(fmt: BatchFormat, cols: &[&str], rows: &[Row]) -> String {
    match fmt {
        BatchFormat::Table => render_table(cols, rows),
        BatchFormat::Csv => render_csv(cols, rows),
        BatchFormat::Json => render_json(cols, rows),
    }
}

fn render_table(cols: &[&str], rows: &[Row]) -> String {
    let flat = |s: String| s.replace(char::is_control, " ");
    let text: Vec<Vec<String>> = rows
        .iter()
        .map(|r| r.cells.iter().map(|c| flat(c.text())).collect())
        .collect();
    let mut width: Vec<usize> = cols.iter().map(|c| c.chars().count()).collect();
    let mut right = vec![false; cols.len()];
    for (j, w) in width.iter_mut().enumerate() {
        let mut numeric = false;
        let mut other = false;
        for (r, t) in rows.iter().zip(&text) {
            *w = (*w).max(t[j].chars().count());
            match &r.cells[j] {
                Cell::Empty => {}
                c if c.is_number() => numeric = true,
                _ => other = true,
            }
        }
        right[j] = numeric && !other;
    }
    let line = |cells: &[String]| {
        let mut s = String::new();
        for (j, c) in cells.iter().enumerate() {
            let pad = " ".repeat(width[j].saturating_sub(c.chars().count()));
            if j > 0 {
                s.push_str("  ");
            }
            if right[j] {
                s.push_str(&pad);
                s.push_str(c);
            } else {
                s.push_str(c);
                s.push_str(&pad);
            }
        }
        let mut s = s.trim_end().to_string();
        s.push('\n');
        s
    };
    let head: Vec<String> = cols.iter().map(|c| c.to_string()).collect();
    let mut out = line(&head);
    for t in &text {
        out.push_str(&line(t));
    }
    out
}

fn csv_field(s: &str) -> String {
    if s.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

fn render_csv(cols: &[&str], rows: &[Row]) -> String {
    let mut out = cols.join(",");
    out.push('\n');
    for r in rows {
        let f: Vec<String> = r.cells.iter().map(|c| csv_field(&c.text())).collect();
        out.push_str(&f.join(","));
        out.push('\n');
    }
    out
}

fn render_json(cols: &[&str], rows: &[Row]) -> String {
    let objs: Vec<String> = rows
        .iter()
        .map(|r| {
            let f: Vec<String> = cols
                .iter()
                .zip(&r.cells)
                .map(|(k, c)| format!("\"{k}\": {}", c.json()))
                .collect();
            format!("  {{{}}}", f.join(", "))
        })
        .collect();
    if objs.is_empty() {
        "[]\n".into()
    } else {
        format!("[\n{}\n]\n", objs.join(",\n"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csv_quotes_commas_and_quotes() {
        assert_eq!(csv_field("a,b"), "\"a,b\"");
        assert_eq!(csv_field("a\"b"), "\"a\"\"b\"");
        assert_eq!(csv_field("plain"), "plain");
    }

    #[test]
    fn cells_render() {
        assert_eq!(Cell::Float(48000.0).text(), "48000");
        assert_eq!(Cell::Fixed(1.5, 3).text(), "1.500");
        assert_eq!(Cell::Float(f64::NAN).json(), "null");
        assert_eq!(Cell::Text("a\"b".into()).json(), "\"a\\\"b\"");
    }

    #[test]
    fn table_aligns_by_char_count() {
        let rows = vec![Row {
            cells: vec![Cell::Text("é".into()), Cell::Int(5)],
            failed: false,
        }];
        let t = render_table(&["file_name", "n"], &rows);
        let l: Vec<&str> = t.lines().collect();
        assert_eq!(l[0], "file_name  n");
        assert_eq!(l[1], "é          5");
    }

    #[test]
    fn json_escapes_control_characters() {
        let c = Cell::Text("bad \u{1} \"x\" \\ \n".into());
        let v: serde_json::Value = serde_json::from_str(&c.json()).unwrap();
        assert_eq!(v, "bad \u{1} \"x\" \\ \n");
        let rows = vec![Row {
            cells: vec![Cell::Text("f".into()), Cell::Float(f64::NAN)],
            failed: false,
        }];
        let v: serde_json::Value =
            serde_json::from_str(&render_json(&["file", "x"], &rows)).unwrap();
        assert!(v[0]["x"].is_null());
        assert_eq!(render_json(&["a"], &[]), "[]\n");
    }

    #[test]
    fn failed_outcome_has_the_column_count() {
        for op in [BatchOp::Info, BatchOp::Classify] {
            let o = Outcome::fail(op, "boom");
            assert_eq!(o.cells.len() + 2, columns(op).len());
            assert_eq!(o.error.as_deref(), Some("boom"));
        }
        assert_eq!(one_line("a\n  b\tc"), "a b c");
    }

    #[test]
    fn classify_read_length_stays_inside_the_decoded_budget() {
        let s = |rate: f64, bytes: u64| FileSummary {
            format: String::new(),
            complex: bytes == 8,
            channels: None,
            sample_rate: rate,
            centre_hz: None,
            frames: 1,
            decoded_frame_bytes: bytes,
            size_bytes: 0,
            start_utc: None,
        };
        // 20 MS/s complex: 3.75 s fit in 600 MB, not 60 s.
        let d = default_read_secs(30.0, &s(20e6, 8));
        assert!((d - 3.75).abs() < 1e-9, "{d}");
        assert!(d * 20e6 * 8.0 <= sa_io::DECODED_BUDGET_BYTES as f64);
        // A slow audio file: the 60 s default.
        assert_eq!(default_read_secs(30.0, &s(8000.0, 4)), 60.0);
        assert_eq!(default_read_secs(100.0, &s(8000.0, 4)), 200.0);
    }
}
